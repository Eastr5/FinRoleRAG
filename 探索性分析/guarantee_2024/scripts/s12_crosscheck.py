"""Step 12: cross-check two independent extractions per filing (new / extended guarantees only).
An event key = (guaranteed party, amount numbers). A filing is 'complete' when both models list the same keys.
Output: work/events_verified.json (events from 'complete' filings, flash version with pro agreement)."""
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
    return re.sub(r"（[^）]*）|\([^)]*\)", "", f["被担保方_canon"]).lower()
def same(x, y):
    px, py = party(x), party(y)
    if not (px == py or (min(len(px), len(py)) >= 4 and (px in py or py in px))):
        return False
    nx, ny = set(nums(x["金额"])), set(nums(y["金额"]))
    return (not nx and not ny) or bool(nx & ny)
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
complete, partial, stats = [], [], C.Counter()
for d in docs:
    a, b = A.get(d["doc_id"], []), B.get(d["doc_id"], [])
    if not a and not b:
        stats["两模型都无新签/展期"] += 1; continue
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
json.dump({"complete_filings": complete, "events": verified}, open(f"{WORK}/events_verified.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("verified events", len(verified), "in", len(complete), "filings;", C.Counter(f["company"] for f in verified))
