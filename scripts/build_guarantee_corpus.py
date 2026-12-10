"""Package the 2024 guarantee pilot as the workbench's third corpus.

Reads the pilot's work files (rebuilt by its s2/s3/s5 scripts) and writes:
  data/guarantee_2024/chunks.json          chunks in the workbench schema; chunk ids match the benchmark
  data/guarantee_2024/documents.json.gz    cleaned filing bodies with the span of every chunk, for source pages
  data/guarantee_2024/questions.json       copy of guarantee_bench_v1.json (184 questions)
  data/guarantee_2024/borrower_aliases.json    names from the filings mapped to issuer codes

Usage: python -X utf8 scripts/build_guarantee_corpus.py [pilot_work_dir] [out_dir]
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finrolerag.guarantees import company_aliases

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "探索性分析/guarantee_2024/work"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/guarantee_2024"
FULL_NAME = re.compile(r"([一-龥]{2,30}股份有限公司)董事会")
# words a PDF line join can glue in front of the signature
NAME_NOISE = re.compile(r"^(?:特此公告|被担保人基本情况|担保人基本情况)+")
# companies whose filings carry no "XX股份有限公司董事会" signature in the extracted text
FULL_NAME_OVERRIDES = {"301039": "中集车辆（集团）股份有限公司"}


def body_of(text: str) -> str:
    """The cleaned filing text that the pilot chunker (s5_chunk.py) cuts chunks from."""
    t = re.sub(r"\n(?=[^\n]{0,3}\n)", "", text)
    return re.sub(r"\s*\n\s*", "", t)


def exchange(code: str) -> str:
    return {"6": "SH", "0": "SZ", "3": "SZ"}.get(code[0], "BJ") + code


def category(title: str) -> str:
    if "反担保" in title:
        return "反担保"
    if "进展" in title:
        return "担保进展"
    if "额度" in title or "预计" in title:
        return "担保额度预计"
    return "担保"


def main():
    meta = {d["doc_id"]: d for d in json.loads((WORK / "doc_meta.json").read_text(encoding="utf-8"))}
    texts = {d["doc_id"]: d["text"] for d in json.loads((WORK / "docs_text.json").read_text(encoding="utf-8"))}
    pilot = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))

    # Full company name: the "XX股份有限公司董事会" signature that most of a company's filings end with.
    signatures = defaultdict(Counter)
    for doc_id, text in texts.items():
        for name in FULL_NAME.findall(re.sub(r"\s+", "", text)):
            signatures[meta[doc_id]["code"]][NAME_NOISE.sub("", name)] += 1
    full_names = {code: c.most_common(1)[0][0] for code, c in signatures.items()} | FULL_NAME_OVERRIDES

    by_doc = defaultdict(list)
    for c in pilot:
        by_doc[c["doc_id"]].append(c)

    chunks, documents, unplaced = [], {}, 0
    for doc_id, parts in by_doc.items():
        m = meta[doc_id]
        body = body_of(texts[doc_id])
        spans, cursor = {}, 0
        for c in parts:
            start = body.find(c["text"], cursor)
            if start < 0:
                unplaced += 1
                continue
            spans[c["chunk_id"]] = [start, start + len(c["text"])]
            cursor = start + 1
        documents[doc_id] = {"title": m["title"], "company": m["company"], "date": m["date"],
                             "url": m.get("url", ""), "body": body, "spans": spans}
        stock = exchange(m["code"])
        full = full_names.get(m["code"], m["company"])
        for k, c in enumerate(parts):
            chunks.append({
                "chunk_id": c["chunk_id"],
                "doc_id": doc_id,
                "text": c["text"],
                "metadata": {
                    "doc_id": doc_id,
                    "stock_code": stock,
                    "company_short": m["company"],
                    "company_full": full,
                    "announce_date": m["date"],
                    "title": m["title"],
                    "event_category": category(m["title"]),
                    "chunk_index": k,
                    "total_chunks": len(parts),
                    "doc_entities": [m["company"], full, stock, m["code"]],
                    "doc_source": "guarantee_2024",
                    "language": "zh",
                },
            })

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"documents": len(documents), "chunks": len(chunks), "companies": len({c["metadata"]["stock_code"] for c in chunks}),
             "source": "巨潮资讯网 2024 年担保相关公告，探索性分析/guarantee_2024"}
    (OUT / "chunks.json").write_text(json.dumps({"stats": stats, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    with gzip.open(OUT / "documents.json.gz", "wt", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False)
    bench = WORK / "guarantee_bench_v1.json"
    (OUT / "questions.json").write_bytes(bench.read_bytes())
    aliases = company_aliases(json.loads((WORK / "alias_table.json").read_text(encoding="utf-8")))
    (OUT / "borrower_aliases.json").write_bytes(json.dumps(
        {name: sorted(codes) for name, codes in aliases.items()}, ensure_ascii=False).encode("utf-8"))
    print(stats, "| chunks not placed in their filing body:", unplaced)
    missing = sorted(code for code in {m["code"] for m in meta.values()} if code not in full_names)
    if missing:
        print("no full-name signature for:", missing)


if __name__ == "__main__":
    main()
