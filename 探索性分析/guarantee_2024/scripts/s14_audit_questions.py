"""Step 14: audit generated questions.
(1) every source event: guaranteed party + amount appear in its filing text
(2) aggregation questions: any in-window filing that mentions the party but contributed no event -> flag
Writes work/audit_v2.md for manual review."""
import sys, json, re, collections as C
WORK = sys.argv[1]
import os
TAG = os.environ.get("GEN_TAG", "")                      # e.g. _b2 -> questions_b2.json / events_verified_b2.json / audit_b2.md
n = lambda s: re.sub(r"\s+", "", str(s)).replace("(", "（").replace(")", "）")
Q = json.load(open(f"{WORK}/" + (os.environ.get("QOUT") or (f"questions{TAG}.json" if TAG else "questions_v2.json")), encoding="utf-8"))
ver = json.load(open(f"{WORK}/events_verified{TAG}.json", encoding="utf-8"))
E = {f"e{i:03d}": e for i, e in enumerate(ver["events"])}
T = {d["doc_id"]: n(d["text"]) for d in json.load(open(f"{WORK}/docs_text.json", encoding="utf-8"))}
meta = {d["doc_id"]: d for d in json.load(open(f"{WORK}/doc_meta.json", encoding="utf-8"))}
M2 = sys.argv[2] if len(sys.argv) > 2 else "deepseek-v4-pro"
# extractions searched for possibly missed events; must cover the filings being audited
AUDIT_MODELS = os.environ.get("AUDIT_MODELS", f"deepseek-v4-flash,{M2}").split(",")
RAW = [f for m in AUDIT_MODELS for f in json.load(open(f"{WORK}/facts_{m}.json", encoding="utf-8"))]
def extracted_new(did, names):
    return [f for f in RAW if f["doc_id"] == did and f["事项类型"] in ("新签", "展期变更")
            and any(x in n(f["被担保方"]) or x in f.get("被担保方_canon", "") for x in names)]
AMT = re.compile(r"(\d[\d,]*\.?\d*)")
bad, flags, lines = [], [], []
for q in Q:
    lines.append(f"\n## {q['qid']} [{q['type']}]\n问：{q['question']}\n答：{q['answer']}")
    for eid in q["source_events"]:
        e = E[eid]
        t = T[e["doc_id"]].replace(",", "")
        party_ok = any(x in T[e["doc_id"]] for x in {e["被担保方_canon"], re.sub(r"（[^）]*）", "", n(e["被担保方"]))})
        m = AMT.search(n(e["金额"]))
        amt_ok = (m.group(1).replace(",", "") in t) if m else False
        if not (party_ok and amt_ok):
            bad.append((q["qid"], eid, party_ok, amt_ok))
        lines.append(f"  - 依据 {e['doc_id']}：{e['原文'][:140]}")
    if q["type"] in ("跨期汇总", "跨期求和"):
        e0 = E[q["source_events"][0]]
        months = {int(E[x]["date"][5:7]) for x in q["source_events"]}
        m1, m2 = min(months), max(months)
        src_docs = {E[x]["doc_id"] for x in q["source_events"]}
        names = {e0["被担保方_canon"], re.sub(r"（[^）]*）", "", n(e0["被担保方"]))}
        for did, d in meta.items():
            if d["code"] == e0["code"] and m1 <= int(d["date"][5:7]) <= m2 and did not in src_docs \
                    and any(x in T[did] for x in names):
                hit = extracted_new(did, names)
                kind = "疑似漏项" if hit else "仅提及"
                flags.append((q["qid"], did, kind))
                lines.append(f"  ! 窗口内另一份公告也提到该被担保方（{kind}）：{did} {d['title']}")
open(f"{WORK}/" + (os.environ.get("QOUT", "").replace("questions", "audit").replace(".json", ".md") or (f"audit{TAG}.md" if TAG else "audit_v2.md")), "w", encoding="utf-8").write("\n".join(lines))
print("(1) 主体或金额在原文中找不到:", bad if bad else "无")
print("(2) 汇总题窗口内其他公告提到该被担保方:", len(flags), C.Counter(f[2] for f in flags))
for f in flags:
    if f[2] == "疑似漏项": print("   ", f)
