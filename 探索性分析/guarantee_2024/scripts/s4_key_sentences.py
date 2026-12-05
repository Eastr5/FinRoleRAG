"""Step 4: pull candidate guarantee-fact sentences per doc for annotation."""
import sys, json, re
docs = json.load(open(sys.argv[1], encoding="utf-8"))
out = open(sys.argv[2], "w", encoding="utf-8")
PAT = re.compile(r"(提供.{0,12}(保证|担保)|签(署|订)了?《|债权人|反担保|担保余额|担保额度|持股比例|资产负债率)")
for d in sorted(docs, key=lambda x: (x["code"], x["date"])):
    t = d["text"].replace("\n", "")
    sents = re.split(r"(?<=[。；])", t)
    keep = [s.strip() for s in sents if PAT.search(s) and len(s) < 400]
    out.write(f"\n### {d['doc_id']} | {d['company']} | {d['date']} | {d['title']} | {len(d['text'])}字\n")
    for s in keep[:14]:
        out.write("  - " + s + "\n")
out.close()
