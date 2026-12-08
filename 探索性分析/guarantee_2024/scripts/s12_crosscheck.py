"""Step 12: cross-check two independent extractions per filing (new / extended guarantees only).
An event key includes the guaranteed party and currency-qualified amounts. A filing is 'complete' when both models agree.
Output: work/events_verified.json, or the file named by the optional 4th argument (events of model 1 from 'complete' filings)."""
import sys, json, re, collections as C
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from guarantee_amounts import same_amount
from guarantee_names import normalized, usable_alias, without_trailing_gloss

WORK = sys.argv[1]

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
    return normalized(without_trailing_gloss(f["被担保方_canon"]))
def party_variants(f):
    """the name outside brackets plus each piece inside them, e.g. 德国阳光（Sungrow Deutschland GmbH，全资子公司）
    -> {德国阳光, sungrowdeutschlandgmbh}; models differ in which form they put first."""
    out = set()
    for name in (f["被担保方_canon"], f["被担保方"]):
        raw = normalized(name)
        out.add(normalized(without_trailing_gloss(name)))
        # Name-like trailing glosses can be aliases. An internal jurisdiction, e.g. (HONG KONG), cannot.
        match = re.search(r"\(([^()]*)\)$", raw)
        if match:
            out.update(part for part in re.split(r"[、;]|,(?!limited\b|ltd\b)", match[1])
                       if re.search(r"[a-z]{4,}|(?:有限公司|有限责任公司|株式会社)$", part))
    return {v for v in out if usable_alias(v) and v != "未说明"}
def name_match(px, py):
    return px == py or (min(len(px), len(py)) >= 4 and (px in py or py in px))
def same(x, y):
    if not any(name_match(px, py) for px in party_variants(x) for py in party_variants(y)):
        return False
    return same_amount(x["金额"], y["金额"])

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
