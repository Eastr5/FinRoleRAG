"""Step 13: template-based question generation from cross-checked guarantee events.

Only events from filings where two independent extractions agree are used (events_verified.json).
Aggregation questions additionally require every filing of that company inside the window to be such a filing.
Equivalent evidence paragraphs for an event must come from its source filing.

Types
  多期挑选      one filing among many similar ones for the same guaranteed party
  跨期汇总      list creditors and amounts for one guaranteed party across a 2-4 month window
  跨期求和      total amount for one guaranteed party across filings (same currency)
  同行不同分行  two filings, same bank brand, different branches and parties
  担保方非上市公司  who is the guarantor when it is a subsidiary
  债权人非银行  creditor is a customer / supplier, not a bank
  简单计算      two explicit amounts in one filing; the answer needs a sum (tests over-refusal)

Usage: python -I -X utf8 s13_generate_questions.py <work_dir> [n_per_type...]
Output: work/questions_v2.json
Env (batch runs): GEN_TAG=_b2 reads events_verified_b2.json and writes questions_b2.json;
                  QPREFIX sets the qid prefix (default V); ONLY_CODES=a.json keeps companies whose code is a key there.
                  ONLY_TYPES=跨期汇总,跨期求和 generates only those types; QOUT=name.json overrides the output file;
                  CAP (per company, default 10) and N_OVERRIDE=跨期汇总=30,跨期求和=12 change the counts.
                  AGG_RULE=party: an aggregation window only needs the in-window filings that mention the guaranteed
                  party to be complete (filings both models agree have no new/extended guarantee also count);
                  the default (strict) needs every guarantee filing of the company in the window to be complete.
"""
import collections as C
import json
import os
import random
import re
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from guarantee_questions import review_questions
from guarantee_names import usable_alias, without_trailing_gloss

WORK = sys.argv[1]
rng = random.Random(42)
n = lambda s: re.sub(r"\s+", "", str(s)).replace("(", "（").replace(")", "）")
SUFFIX = re.compile(r"(股份有限公司|有限责任公司|有限公司|集团有限公司)$")

TAG = os.environ.get("GEN_TAG", "")
QPREFIX = os.environ.get("QPREFIX", "V")
ONLY = set(json.load(open(os.environ["ONLY_CODES"], encoding="utf-8"))) if os.environ.get("ONLY_CODES") else None
ONLY_TYPES = set(os.environ["ONLY_TYPES"].split(",")) if os.environ.get("ONLY_TYPES") else None
AGG_RULE = os.environ.get("AGG_RULE", "strict")
ver = json.load(open(f"{WORK}/events_verified{TAG}.json", encoding="utf-8"))
events, complete = ver["events"], set(ver["complete_filings"])
agreed_empty = set(ver.get("agreed_empty_filings", []))
for i, e in enumerate(events):                       # ids index events_verified.json (before any filtering)
    e["eid"] = f"e{i:03d}"
# counter-guarantee structures (guarantee company in the middle) are mis-assigned by extraction -> manual only
EXCLUDED = [e for e in events if re.search(r"反担保", e["原文"] + e["金额"] + e["反担保方"]) and e["反担保方"] not in ("未说明", "无")
            or "反担保" in e["金额"] or re.search(r"为其提供担保，公司为.{0,20}提供反担保", re.sub(r"\s+", "", e["原文"]))]
ALL_EVENTS = events                                  # completeness checks must still see excluded events
events = [e for e in events if e not in EXCLUDED and (ONLY is None or e["code"] in ONLY)]
docs = {d["doc_id"]: d for d in json.load(open(f"{WORK}/doc_meta.json", encoding="utf-8"))
        if ONLY is None or d["code"] in ONLY}
chunks = json.load(open(f"{WORK}/chunks.json", encoding="utf-8"))
doc_text = C.defaultdict(str)                         # filing text (normalized) for party-mention checks
filing_chunks = C.defaultdict(list)
for c in chunks:
    doc_text[c["doc_id"]] += n(c["text"])
    filing_chunks[c["doc_id"]].append(c)
alias = json.load(open(f"{WORK}/alias_table.json", encoding="utf-8"))

# ---------- names ----------
def short_of(e, full):
    """filing-level short name for a canonical full name, else company-level, else the full name."""
    raw = next((without_trailing_gloss(e[f]) for f in ("被担保方", "担保方", "债权人")
                if e.get(f + "_canon") == full), without_trailing_gloss(full))
    forms = {n(s) for s in (full, raw) if usable_alias(s)}
    for table in (alias["by_filing"].get(e["doc_id"], {}), alias["by_company"].get(e["code"], {})):
        for sh, fu in table.items():
            if n(fu) in forms and sh not in ("公司", "本公司"):
                return sh
    return raw

def name_variants(e, field):
    full = e[field + "_canon"]
    raw = without_trailing_gloss(n(e[field]))
    out = {full, raw, short_of(e, full), SUFFIX.sub("", full), SUFFIX.sub("", raw)}
    for table in (alias["by_filing"].get(e["doc_id"], {}), alias["by_company"].get(e["code"], {})):
        for sh, fu in table.items():
            if sh not in ("公司", "本公司") and (n(fu) in (full, raw) or n(sh) == raw):
                out.update((sh, fu))
    listed = alias["by_company"].get(e["code"], {}).get("公司", "")
    if listed and n(listed) == full:
        out.add(e["company"])                               # 证券简称, e.g. 四川长虹 / 博世科
    if field == "债权人":
        out |= {re.sub(r"(分行|支行)$", "", f) for f in set(out) | bank_forms(full)} | bank_forms(full)
    return sorted({x for x in out if usable_alias(x) and x != "未说明" and len(x) >= 2}, key=len, reverse=True)

def party_label(e):
    """display name for the guaranteed party; the listed company itself is named explicitly."""
    listed = alias["by_company"].get(e["code"], {}).get("公司", "")
    if listed and n(listed) == e["被担保方_canon"]:
        return f"{e['company']}（上市公司本身）"
    return short_of(e, e["被担保方_canon"])

def is_listed(e):
    listed = alias["by_company"].get(e["code"], {}).get("公司", "")
    return bool(listed) and (n(listed) in e["担保方_canon"] or e["company"] in e["担保方"])

# ---------- amounts ----------
AMT = re.compile(r"(\d[\d,]*\.?\d*)\s*(亿|万)?\s*(元人民币|元|美元|欧元|英镑|港元|港币)?")
def parse_amount(s):
    s = n(s)
    m = AMT.search(s)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    unit = {"亿": 1e8, "万": 1e4, None: 1}[m.group(2)]
    named = re.findall(r"美元|欧元|英镑|港元|港币|日元", s)      # currency may precede the number: "美元 3,000万元"
    if len(set(named)) > 1:
        return None
    cur = named[0] if named else (m.group(3) or ("元" if "人民币" in s else None))
    cur = {"元人民币": "元", "港币": "港元"}.get(cur, cur)
    return (cur, v * unit) if cur else None

def amount_regexes(s):
    """regex alternatives for the first amount: as written, and in 万 / 亿 forms."""
    m = AMT.search(n(s))
    if not m:
        return []
    raw = m.group(1)
    alts = {re.escape(raw).replace(",", ",?").replace("\\,", ",?")}
    p = parse_amount(s)
    if p:
        wan = p[1] / 1e4
        for v in (wan, p[1] / 1e8, p[1]):
            if v >= 1 and abs(v - round(v, 2)) < 1e-9:
                txt = f"{v:,.2f}".rstrip("0").rstrip(".")
                alts.add(re.escape(txt).replace(",", ",?").replace("\\,", ",?"))
    return sorted(alts)

def fmt_wan(cur, v):
    w = v / 1e4
    return f"{w:,.2f}".rstrip("0").rstrip(".") + "万" + cur

# ---------- evidence ----------
def amount_tokens(s):
    m = AMT.search(n(s))
    return {m.group(1).replace(",", "")} if m else set()

def bank_forms(name):
    """surface forms a filing (or a reader) may use for a creditor: full, without 股份有限公司/中国, branch short."""
    x = n(name)
    forms = {x, x.replace("股份有限公司", "").replace("有限公司", "").replace("有限责任公司", "")}
    forms |= {f[2:] for f in list(forms) if f.startswith("中国") and len(f) > 6}
    return {f for f in forms if len(f) >= 4}

def evidence(e):
    names = name_variants(e, "被担保方")
    amts = amount_tokens(e["金额"])
    anchor = bank_forms(e["债权人"]) if e["债权人_canon"] != "未说明" else set(name_variants(e, "担保方"))
    anchor |= {sh for sh, fu in alias["by_filing"].get(e["doc_id"], {}).items() if n(fu) == e["债权人_canon"]}
    quote = n(e["原文"])
    hit = []
    for c in filing_chunks[e["doc_id"]]:
        t = n(c["text"])
        t_nc = t.replace(",", "")
        if (any(x in t for x in names) and (not amts or any(a in t_nc for a in amts))
                and (any(a in t for a in anchor) or (quote and quote in t))):
            hit.append(c["chunk_id"])
    return hit

def role_rel(e):
    return {"担保方": name_variants(e, "担保方") or ["未说明"],
            "被担保方": name_variants(e, "被担保方") or ["未说明"],
            "债权人": name_variants(e, "债权人") or ["未说明"],
            "反担保方": ["*"]}                              # not targeted by extraction -> not scored

ABBR = {"中国工商银行": "工行", "中国农业银行": "农行", "中国银行": "中行", "中国建设银行": "建行", "交通银行": "交行",
        "招商银行": "招行", "中信银行": "中信", "浦东发展银行": "浦发", "民生银行": "民生", "光大银行": "光大"}
def creditor_kp(e):
    v = name_variants(e, "债权人")
    forms = set(v) | {SUFFIX.sub("", x) for x in v} | set().union(*[bank_forms(x) for x in v] or [set()])
    forms |= {f[:4] for f in list(forms) if len(f) >= 4 and not f.startswith("中国")}
    forms |= {f[2:6] for f in list(forms) if f.startswith("中国") and len(f) >= 6}
    forms |= {ab for full, ab in ABBR.items() if any(full in f for f in v)}
    return [re.escape(x) for x in sorted(forms, key=len, reverse=True)]

def span(m1, m2):
    return f"2024年{m1}月" if m1 == m2 else f"2024年{m1}月至{m2}月"

def mmdd(d):
    y, m, dd = d.split("-")
    return f"{int(y)}年{int(m)}月{int(dd)}日"

# ---------- grouping ----------
by_doc = C.defaultdict(list)
for e in events:
    by_doc[e["doc_id"]].append(e)
company_docs = C.defaultdict(list)
for did, d in docs.items():
    company_docs[d["code"]].append(did)

# events whose guarantor cannot be determined from the text ("公司（含子公司）") -> keep as examples, exclude from scoring
AMBIGUOUS = {("600282_2024-12-17_1222036488", "湖南复星合力新材料有限公司"): "原文写“公司”签署，而公司定义为“含子公司”，担保方无法唯一确定"}

Q, used = [], set()
per_company = C.Counter()
CAP = int(os.environ.get("CAP", "10"))                 # max questions per company
def add(qtype, question, answer, key_points, evs, rels=None, scenario="", extra=None):
    if ONLY_TYPES and qtype not in ONLY_TYPES:
        return False
    if per_company[evs[0]["company"]] >= CAP:
        return False
    hops = [{"event": e["eid"], "doc_date": e["date"], "gold_chunks": evidence(e)} for e in evs]
    if any(not h["gold_chunks"] for h in hops):
        return False
    per_company[evs[0]["company"]] += 1
    q = {"qid": f"{QPREFIX}{len(Q)+1:03d}", "type": qtype, "scenario": scenario, "question": question, "answer": answer,
         "key_points": key_points, "hops": hops, "source_events": [e["eid"] for e in evs]}
    if rels:
        q["gold_relations"] = rels
    if extra:
        q.update(extra)
    for ev in evs:
        why = AMBIGUOUS.get((ev["doc_id"], ev["被担保方_canon"]))
        if why:
            q["exclude_reason"] = why
    Q.append(q)
    used.update(e["eid"] for e in evs)
    return True

def fresh(pool):
    rng.shuffle(pool)
    return [x for x in pool if not (set(x if isinstance(x, list) else [x]) & set())]

N = dict(多期挑选=14, 跨期汇总=10, 跨期求和=6, 同行不同分行=6, 担保方非上市公司=8, 债权人非银行=8, 简单计算=8)
for kv in filter(None, os.environ.get("N_OVERRIDE", "").split(",")):    # e.g. N_OVERRIDE=跨期汇总=30,跨期求和=12
    k, v = kv.split("=")
    N[k] = int(v)

# 1) 多期挑选: party has new/extended guarantees in >=3 filings; target filing has exactly one event for it
party_docs = C.defaultdict(set)
for e in events:
    party_docs[(e["code"], e["被担保方_canon"])].add(e["doc_id"])
pool = [e for e in events if len(party_docs[(e["code"], e["被担保方_canon"])]) >= 3
        and sum(x["被担保方_canon"] == e["被担保方_canon"] for x in by_doc[e["doc_id"]]) == 1
        and e["债权人_canon"] != "未说明" and amount_regexes(e["金额"])]
rng.shuffle(pool)
k = 0
for e in pool:
    if k >= N["多期挑选"] or e["eid"] in used:
        continue
    party = party_label(e)
    q = f"{e['company']}{mmdd(e['date'])}披露的担保进展公告中，为{party}提供的那笔担保，债权人是谁？担保金额是多少？"
    a = f"债权人为{e['债权人']}，担保金额{e['金额']}；担保方为{short_of(e, e['担保方_canon'])}。"
    if add("多期挑选", q, a, [creditor_kp(e), amount_regexes(e["金额"])], [e], [role_rel(e)], "授信审批",
           {"distractor_filings": len(party_docs[(e["code"], e["被担保方_canon"])]) - 1}):
        k += 1

# 2) 跨期汇总 / 3) 跨期求和: same party, 2-4 events across >=2 filings within <=4 months; all company filings in window complete
def month(d):
    return int(d[5:7])
windows = []
for (code, party), dids in party_docs.items():
    evs = sorted([e for e in events if e["code"] == code and e["被担保方_canon"] == party], key=lambda x: x["date"])
    for i in range(len(evs)):
        for j in range(i + 1, min(i + 4, len(evs))):
            win = evs[i:j + 1]
            m1, m2 = month(win[0]["date"]), month(win[-1]["date"])
            if m2 - m1 > 3 or len({x["doc_id"] for x in win}) < 2:
                continue
            in_window = [did for did in company_docs[code]
                         if m1 <= month(docs[did]["date"]) <= m2 and "担保" in docs[did]["title"]]
            if AGG_RULE == "party":
                names = [n(x) for x in name_variants(win[0], "被担保方")]
                in_window = [did for did in in_window if any(x in doc_text[did] for x in names)]
                ok = complete | agreed_empty
            else:
                ok = complete
            if not all(did in ok for did in in_window):
                continue
            # the window must contain every event of this party in those months (including excluded ones)
            all_in = [e for e in ALL_EVENTS if e["code"] == code and e["被担保方_canon"] == party
                      and m1 <= month(e["date"]) <= m2]
            if len(all_in) != len(win):
                continue
            windows.append((code, party, m1, m2, win))
print(f"aggregation windows ({AGG_RULE}):", len(windows), C.Counter(docs[w[4][0]["doc_id"]]["company"] for w in windows).most_common())
rng.shuffle(windows)
k = 0
for code, party, m1, m2, win in windows:
    if k >= N["跨期汇总"] or any(e["eid"] in used for e in win) or any(e["债权人_canon"] == "未说明" for e in win):
        continue
    e0 = win[0]
    pname = party_label(e0)
    q = (f"{e0['company']}在{span(m1, m2)}披露的担保进展公告中，为{pname}提供的担保（不含额度预计）"
         f"分别涉及哪些债权人？金额各是多少？")
    a = "；".join(f"{mmdd(e['date'])}公告：债权人{e['债权人']}，金额{e['金额']}" for e in win) + "。"
    kps = [creditor_kp(e) for e in win] + [amount_regexes(e["金额"]) for e in win]
    if add("跨期汇总", q, a, kps, win, [role_rel(e) for e in win], "风险排查",
           {"event_amounts": [e["金额"] for e in win]}):
        k += 1
k = 0
for code, party, m1, m2, win in windows:
    if k >= N["跨期求和"] or any(e["eid"] in used for e in win):
        continue
    amts = [parse_amount(e["金额"]) for e in win]
    if any(a is None for a in amts) or len({a[0] for a in amts}) != 1:
        continue
    cur, total = amts[0][0], sum(a[1] for a in amts)
    e0 = win[0]
    pname = party_label(e0)
    q = (f"{e0['company']}在{span(m1, m2)}披露的担保进展公告中，为{pname}提供的担保（不含额度预计）"
         f"合计金额是多少？")
    a = f"合计{fmt_wan(cur, total)}（" + "＋".join(e["金额"] for e in win) + "）。"
    if add("跨期求和", q, a, [amount_regexes(fmt_wan(cur, total))], win, None, "风险排查",
           {"answer_value": {"currency": cur, "value": total}}):
        k += 1

# 4) 同行不同分行: two complete filings, same bank brand, different branch and different guaranteed party
BRAND = re.compile(r"^(中国[一-龥]{2,4}银行|[一-龥]{2,4}银行)")
brand_ev = C.defaultdict(list)
all_lenders = C.defaultdict(list)
for e in ALL_EVENTS:
    all_lenders[e["doc_id"]].append(n(e["债权人"]))
for e in events:
    m = BRAND.match(n(e["债权人"]))
    if m:
        brand_ev[(e["code"], m.group(1))].append(e)
pairs = []
for (code, brand), evs in brand_ev.items():
    for i in range(len(evs)):
        for j in range(i + 1, len(evs)):
            x, y = evs[i], evs[j]
            if (x["doc_id"] != y["doc_id"] and n(x["债权人"]) != n(y["债权人"]) and x["被担保方_canon"] != y["被担保方_canon"]
                    and sum(brand in lenders for lenders in all_lenders[x["doc_id"]] + all_lenders[y["doc_id"]]) == 2):
                pairs.append((brand, x, y))
rng.shuffle(pairs)
k = 0
for brand, x, y in pairs:
    if k >= N["同行不同分行"] or x["eid"] in used or y["eid"] in used:
        continue
    x, y = sorted([x, y], key=lambda e: e["date"])
    q = (f"{x['company']}{mmdd(x['date'])}和{mmdd(y['date'])}披露的两份担保公告中，与{brand}签订的担保"
         f"分别是为谁、在{brand}哪家分支机构、金额多少？")
    a = "；".join(f"{mmdd(e['date'])}公告：为{short_of(e, e['被担保方_canon'])}，债权人{e['债权人']}，金额{e['金额']}"
                 for e in (x, y)) + "。"
    kps = [[re.escape(v) for v in name_variants(e, "被担保方")] for e in (x, y)] + [creditor_kp(e) for e in (x, y)]
    if add("同行不同分行", q, a, kps, [x, y], [role_rel(x), role_rel(y)], "授信审批"):
        k += 1

# 5) 担保方非上市公司
pool = [e for e in events if not is_listed(e) and e["担保方_canon"] != "未说明" and e["债权人_canon"] != "未说明"
        and sum(z["被担保方_canon"] == e["被担保方_canon"] for z in by_doc[e["doc_id"]]) == 1]
rng.shuffle(pool)
k = 0
for e in pool:
    if k >= N["担保方非上市公司"] or e["eid"] in used:
        continue
    q = (f"{e['company']}{mmdd(e['date'])}披露的担保公告中，为{short_of(e, e['被担保方_canon'])}"
         f"在{e['债权人']}的业务提供担保的是哪家公司？担保金额多少？")
    a = f"担保方是{e['担保方']}（不是{e['company']}本身），担保金额{e['金额']}。"
    if add("担保方非上市公司", q, a, [[re.escape(v) for v in name_variants(e, "担保方")], amount_regexes(e["金额"])],
           [e], [role_rel(e)], "授信审批"):
        k += 1

# 6) 债权人非银行
pool = [e for e in events if e["债权人_canon"] != "未说明" and not re.search(r"银行|金融|信托|保理|租赁", e["债权人"])
        and sum(z["被担保方_canon"] == e["被担保方_canon"] for z in by_doc[e["doc_id"]]) == 1]
rng.shuffle(pool)
k = 0
for e in pool:
    if k >= N["债权人非银行"] or e["eid"] in used:
        continue
    q = (f"{e['company']}{mmdd(e['date'])}披露的担保公告中，为{short_of(e, e['被担保方_canon'])}提供的担保，"
         f"债权人是谁？担保金额多少？")
    a = f"债权人为{e['债权人']}（非银行机构），担保金额{e['金额']}；担保方为{short_of(e, e['担保方_canon'])}。"
    if add("债权人非银行", q, a, [creditor_kp(e), amount_regexes(e["金额"])], [e], [role_rel(e)], "风险排查"):
        k += 1

# 7) 简单计算: two events in one complete filing, same currency, different parties
pool = []
for did, evs in by_doc.items():
    for i in range(len(evs)):
        for j in range(i + 1, len(evs)):
            x, y = evs[i], evs[j]
            ax, ay = parse_amount(x["金额"]), parse_amount(y["金额"])
            if ax and ay and ax[0] == ay[0] and x["被担保方_canon"] != y["被担保方_canon"] \
                    and sum(z["被担保方_canon"] in (x["被担保方_canon"], y["被担保方_canon"]) for z in evs) == 2:
                pool.append((x, y, ax[0], ax[1] + ay[1]))
rng.shuffle(pool)
k = 0
for x, y, cur, total in pool:
    if k >= N["简单计算"] or x["eid"] in used or y["eid"] in used:
        continue
    px, py = short_of(x, x["被担保方_canon"]), short_of(y, y["被担保方_canon"])
    q = f"{x['company']}{mmdd(x['date'])}披露的担保公告中，为{px}和为{py}提供的担保金额合计是多少？"
    a = f"合计{fmt_wan(cur, total)}（{px}{x['金额']}＋{py}{y['金额']}）。"
    if add("简单计算", q, a, [amount_regexes(fmt_wan(cur, total))], [x, y], None, "风险排查",
           {"answer_value": {"currency": cur, "value": total}}):
        k += 1

print("excluded counter-guarantee events:", len(EXCLUDED))
review_questions(Path(WORK), Q)
json.dump(Q, open(f"{WORK}/" + (os.environ.get("QOUT") or (f"questions{TAG}.json" if TAG else "questions_v2.json")), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("questions", len(Q), C.Counter(q["type"] for q in Q))
print("companies", C.Counter(docs[ALL_EVENTS[int(q["source_events"][0][1:])]["doc_id"]]["company"] for q in Q))
print("hops per question", C.Counter(len(q["hops"]) for q in Q))
print("gold chunks per hop (median)", sorted(len(h["gold_chunks"]) for q in Q for h in q["hops"])[len([1 for q in Q for h in q["hops"]]) // 2])
for t in N:
    for q in [q for q in Q if q["type"] == t][:1]:
        print(f"\n[{t}] {q['question']}\n   答: {q['answer'][:160]}")
