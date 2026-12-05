"""Step 3: PDF -> plain text (pdfplumber) + light cleanup."""
import sys, json, re, pathlib, collections
import pdfplumber
pdf_dir, meta_path, out_path = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
meta = json.load(open(meta_path, encoding="utf-8"))
docs = []
for m in meta:
    with pdfplumber.open(pdf_dir / m["pdf"]) as p:
        pages = [(pg.extract_text() or "") for pg in p.pages]
    text = "\n".join(pages)
    text = re.sub(r"[ \t\u3000]+", " ", text)
    docs.append({**m, "n_pages": len(pages), "text": text})
json.dump(docs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
L = sorted(len(d["text"]) for d in docs)
print("docs", len(docs), "chars median", L[len(L)//2], "max", L[-1], "total", sum(L))
def kind(t):
    if "进展" in t: return "进展"
    if "额度" in t or "预计" in t: return "额度/预计"
    if "反担保" in t: return "反担保"
    if "关联" in t: return "关联担保"
    if "提供担保" in t: return "提供担保"
    return "其他"
print(collections.Counter(kind(d["title"]) for d in docs))
print(collections.Counter(d["company"] for d in docs))
for t, c in collections.Counter(re.sub(r"\d{4}年(度)?|\d+", "#", d["title"]) for d in docs).most_common(30): print(c, t)
