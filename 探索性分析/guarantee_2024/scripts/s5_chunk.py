"""Step 5: sentence-window chunking (~450 chars, 1-sentence overlap) with announcement header."""
import sys, json, re
docs = json.load(open(sys.argv[1], encoding="utf-8"))
TARGET = 450
chunks = []
for d in docs:
    t = re.sub(r"\n(?=[^\n]{0,3}\n)", "", d["text"])      # drop very short broken lines
    t = re.sub(r"\s*\n\s*", "", t)                          # PDF hard wraps -> join
    sents = [s for s in re.split(r"(?<=[。；！？])", t) if s.strip()]
    buf, idx = [], 0
    def flush(buf, idx):
        body = "".join(buf)
        header = f"【公告来源：{d['company']}（{d['code']}）｜披露日期：{d['date']}｜标题：{d['title']}｜第{idx+1}段】"
        chunks.append(dict(chunk_id=f"{d['doc_id']}_c{idx:02d}", doc_id=d["doc_id"], code=d["code"],
                           company=d["company"], date=d["date"], title=d["title"], text=body,
                           text_with_header=header + body))
    sents2 = []
    for s in sents:                                         # hard-split long table runs
        sents2 += [s[i:i+600] for i in range(0, len(s), 600)] if len(s) > 900 else [s]
    for s in sents2:
        buf.append(s)
        if sum(map(len, buf)) >= TARGET:
            flush(buf, idx); idx += 1; buf = [buf[-1]] if len(buf[-1]) < 200 else []
    if buf and (idx == 0 or sum(map(len, buf)) > 60):
        flush(buf, idx)
json.dump(chunks, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
L = sorted(len(c["text"]) for c in chunks)
print("chunks", len(chunks), "median", L[len(L)//2], "max", L[-1], "per doc", round(len(chunks)/len(docs), 1))
