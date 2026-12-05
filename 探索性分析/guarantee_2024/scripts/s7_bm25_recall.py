"""Step 7: retrieval-only check (no API keys): BM25 per-hop recall, global vs company-scoped."""
import sys, json
sys.path.insert(0, sys.argv[3])                       # repo root, to reuse finrolerag.query.hybrid_store
from finrolerag.query.hybrid_store import BilingualBM25
qs = json.load(open(sys.argv[1], encoding="utf-8")); chunks = json.load(open(sys.argv[2], encoding="utf-8"))
COMPANY = {c["company"]: c["code"] for c in chunks}
def run(field, scoped, k):
    bm = BilingualBM25(); bm.build([c[field] for c in chunks])
    res = {}
    for q in qs:
        cand = list(range(len(chunks)))
        if scoped:
            code = next((v for name, v in COMPANY.items() if name in q["question"]), None)
            if code:                                  # no listed-company name in question -> stay global
                cand = [i for i in cand if chunks[i]["code"] == code]
        top = [chunks[i]["chunk_id"] for _, i in sorted(bm.score_candidates(q["question"], cand), reverse=True)[:k]]
        hop_hit = [any(g in top for g in h["gold_chunks"]) for h in q["hops"]]
        res[q["qid"]] = (hop_hit, top)
    return res
rows = []
for field in ["text", "text_with_header"]:
    for scoped in [False, True]:
        for k in [5, 10]:
            r = run(field, scoped, k)
            hops = [h for v in r.values() for h in v[0]]
            chain = [all(v[0]) for v in r.values()]
            multi = [all(r[q["qid"]][0]) for q in qs if len(q["hops"]) > 1]
            rows.append((field, "公司限定" if scoped else "全库", k, sum(hops), len(hops), sum(chain), len(chain), sum(multi), len(multi)))
            if field == "text_with_header" and scoped and k == 5:
                detail = r
print("字段 | 范围 | k | 每跳召回 | 整链找齐 | 其中多跳题整链")
for f, s, k, h, H, c, C, m, M in rows:
    print(f"{f} | {s} | {k} | {h}/{H} | {c}/{C} | {m}/{M}")
print("\n[带公告头 + 公司限定 + top5] 逐题每跳命中:")
for q in qs: print(" ", q["qid"], q["type"], detail[q["qid"]][0])
