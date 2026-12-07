"""Step 12: cross-check two independent extractions per filing (new / extended guarantees only).
An event key = (guaranteed party, amount numbers). A filing is 'complete' when both models list the same keys.
Output: work/events_verified.json, or the file named by the optional 4th argument (events of model 1 from 'complete' filings)."""
import sys, json, re, collections as C
WORK = sys.argv[1]
n = lambda s: re.sub(r"\s+", "", str(s))
def nums(s):
    out = []
    for x in re.findall(r"\d[\d,]*\.?\d*", str(s)):
        v = x.replace(",", "")
        if len(v.split(".")[0]) >= 2:                      # skip footnote-like single digits
            out.append(str(float(v)))
    return tuple(sorted(set(out)))
CN_DIGIT = {c: i for i, c in enumerate("零壹贰叁肆伍陆柒捌玖")} | {c: i for i, c in enumerate("〇一二三四五六七八九")} | {"两": 2}
CN_UNIT = {"拾": 10, "十": 10, "佰": 100, "百": 100, "仟": 1000, "千": 1000}
def cn_number(s):
    """壹亿伍仟万 -> 150000000; returns None if s is not a well-formed Chinese numeral."""
    total, section, digit = 0, 0, 0
    for ch in s:
        if ch in CN_DIGIT:
            digit = CN_DIGIT[ch]
        elif ch in CN_UNIT:
            section += (digit or 1) * CN_UNIT[ch]; digit = 0
        elif ch in ("万", "亿"):
            big = 10_000 if ch == "万" else 100_000_000
            total = (total + section + digit) * big if ch == "亿" else total + (section + digit) * big
            section, digit = 0, 0
        else:
            return None
    return total + section + digit
def amount_values(s):
    """every amount in the field converted to a plain number (万/亿 applied, Chinese numerals parsed)."""
    s = re.sub(r"\s+", "", str(s))
    out = set()
    for x, unit in re.findall(r"(\d[\d,]*\.?\d*)(亿|万)?", s):
        v = float(x.replace(",", "")) * {"亿": 1e8, "万": 1e4, "": 1}[unit]
        if v >= 10:
            out.add(round(v, 2))
    for x in re.findall(r"[零〇壹贰叁肆伍陆柒捌玖拾佰仟万亿一二两三四五六七八九十百千]{2,}(?=元|圆|美元|欧元|港元|英镑)", s):
        v = cn_number(x)
        if v:
            out.add(round(float(v), 2))
    return out
def events(model):
    F = json.load(open(f"{WORK}/facts_{model}.json", encoding="utf-8"))
    by = C.defaultdict(list)
    for f in F:
        if f["事项类型"] in ("新签", "展期变更"):
            by[f["doc_id"]].append(f)
    return by
M1 = sys.argv[2] if len(sys.argv) > 2 else "deepseek-v4-flash"
M2 = sys.argv[3] if len(sys.argv) > 3 else "deepseek-v4-pro"
A, B = events(M1), events(M2)
print("compare", M1, "vs", M2)
docs = json.load(open(f"{WORK}/doc_meta.json", encoding="utf-8"))
def party(f):
    return re.sub(r"\s+", "", re.sub(r"（[^）]*）|\([^)]*\)", "", f["被担保方_canon"])).lower()
def party_variants(f):
    """the name outside brackets plus each piece inside them, e.g. 德国阳光（Sungrow Deutschland GmbH，全资子公司）
    -> {德国阳光, sungrowdeutschlandgmbh}; models differ in which form they put first."""
    raw = re.sub(r"\s+", "", f["被担保方_canon"]).replace("(", "（").replace(")", "）")
    out = {party(f)}
    for inner in re.findall(r"（([^）]*)）", raw):
        # only name-like pieces; generic descriptors such as 全资子公司 / 控股子公司 would merge different parties
        out |= {p.lower() for p in re.split(r"[，,、；;]", inner)
                if len(re.findall(r"[A-Za-z]", p)) >= 4 or re.search(r"(有限公司|有限责任公司|株式会社)$", p)}
    return {v for v in out if v}
def name_match(px, py):
    return px == py or (min(len(px), len(py)) >= 4 and (px in py or py in px))
def same(x, y):
    if not any(name_match(px, py) for px in party_variants(x) for py in party_variants(y)):
        return False
    nx, ny = set(nums(x["金额"])), set(nums(y["金额"]))
    # same amount written differently (万 vs 元, Chinese numerals) also counts; '未说明' on one side still does not
    return (not nx and not ny) or bool(nx & ny) or bool(amount_values(x["金额"]) & amount_values(y["金额"]))
def pair_up(a, b):
    """greedy 1:1 matching; returns unmatched from a and b"""
    b_left = list(b)
    a_left = []
    for x in a:
        j = next((i for i, y in enumerate(b_left) if same(x, y)), None)
        if j is None:
            a_left.append(x)
        else:
            b_left.pop(j)
    return a_left, b_left
complete, partial, empty, stats = [], [], [], C.Counter()
for d in docs:
    a, b = A.get(d["doc_id"], []), B.get(d["doc_id"], [])
    if not a and not b:
        stats["两模型都无新签/展期"] += 1; empty.append(d["doc_id"]); continue
    ua, ub = pair_up(a, b)
    if not ua and not ub:
        stats["一致"] += 1; complete.append(d["doc_id"])
    else:
        stats["不一致"] += 1
        partial.append((d["doc_id"], d["company"], len(a), len(b),
                        [(party(x)[:24], x["金额"][:30]) for x in ua][:2], [(party(y)[:24], y["金额"][:30]) for y in ub][:2]))
print(stats)
print("不一致示例:")
for p in partial[:8]: print("  ", p)
verified = [dict(f, filing_complete=True) for did in complete for f in A[did]]
json.dump({"complete_filings": complete, "agreed_empty_filings": empty, "events": verified}, open(f"{WORK}/" + (sys.argv[4] if len(sys.argv) > 4 else "events_verified.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("verified events", len(verified), "in", len(complete), "filings;", C.Counter(f["company"] for f in verified))
