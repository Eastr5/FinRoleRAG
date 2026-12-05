"""Step 6: resolve each question's evidence specs to gold chunk ids; sanity-check key points vs answer."""
import sys, json, re, collections
qs = json.load(open(sys.argv[1], encoding="utf-8")); chunks = json.load(open(sys.argv[2], encoding="utf-8"))
n = lambda s: re.sub(r"\s+", "", s)
ok = True
for q in qs:
    hops = []
    for ev in q["evidence"]:
        hit = [c["chunk_id"] for c in chunks if c["code"] == ev["code"] and c["date"] == ev["date"]
               and all(n(p) in n(c["text"]) for p in ev["phrases"])]
        if not hit:
            ok = False; print("MISSING", q["qid"], ev)
        hops.append({"doc_date": ev["date"], "gold_chunks": hit})
    q["hops"] = hops
    q["gold_docs"] = sorted({h for hop in hops for h in {c.rsplit("_c", 1)[0] for c in hop["gold_chunks"]}})
    for kp in q["key_points"]:
        if not any(re.search(p, q["answer"]) for p in kp):
            ok = False; print("KEYPOINT-not-in-answer", q["qid"], kp)
json.dump(qs, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("all ok" if ok else "ISSUES")
print(collections.Counter(q["type"] for q in qs))
print("docs per question", collections.Counter(len(q["gold_docs"]) for q in qs))
for q in qs: print(q["qid"], len(q["gold_docs"]), [len(h["gold_chunks"]) for h in q["hops"]])
