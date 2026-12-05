"""Index the source contracts used by Chunk Corpus v2 for offline reading."""

import argparse
import gzip
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def title_key(title):
    return "".join(c for c in title.casefold() if c.isalnum())


def compact(text):
    return "".join(text.split())


def locate(text, pieces):
    """Map whitespace-insensitive matches back to the unmodified document."""
    offsets = [i for i, c in enumerate(text) if not c.isspace()]
    body = compact(text)
    spans, end = [], 0
    for piece in pieces:
        start = body.find(piece, end)
        if start < 0:
            return []
        end = start + len(piece)
        spans.append([offsets[start], offsets[end - 1] + 1])
    return spans


def build(chunks, cuad, nli):
    contracts = {}
    for item in cuad["data"]:
        title = item["title"]
        contracts[title] = "\n\n".join(p["context"] for p in item["paragraphs"])
    nda_texts = {doc["id"]: compact(doc["text"]) for doc in nli}
    documents, references = {}, {}
    for chunk in chunks:
        meta = chunk["metadata"]
        if meta["corpus_tier"] != "external_real_clause":
            continue
        excerpt = chunk["text"]
        pieces = [
            p for s in re.split(r"<omitted>", excerpt, flags=re.IGNORECASE) if (p := compact(s))
        ]
        if not pieces:
            continue
        candidates = []
        if meta["doc_source"] == "cuad_real":
            # The corpus builder kept at most 100 characters of the original filename.
            titles = [t for t in contracts if title_key(t[:100]) == title_key(meta["doc_id"])]
            if len(titles) == 1:
                title = titles[0]
                candidates.append(("cuad/" + title, title, contracts[title], ""))
        elif meta["doc_source"] == "contract_nli_real":
            # An identical clause can appear in more than one published agreement.
            for doc in nli:
                if pieces[0] in nda_texts[doc["id"]]:
                    candidates.append(
                        (f"nli/{doc['id']}", doc["file_name"].strip(), doc["text"], doc["url"])
                    )
        matches = []
        for key, title, body, url in candidates:
            spans = locate(body, pieces)
            if not spans:
                continue
            documents[key] = {"title": title, "text": body, "url": url}
            matches.append({"document": key, "spans": spans})
        if matches:
            references[chunk["chunk_id"]] = {
                "collection": meta["doc_source"],
                "doc_id": meta["doc_id"],
                "sha256": hashlib.sha256(excerpt.encode()).hexdigest(),
                "matches": matches,
            }
    return {"documents": documents, "chunks": references}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad-json", required=True, type=Path, help="Official CUAD_v1.json")
    parser.add_argument(
        "--contract-nli-zip", required=True, type=Path, help="Official ContractNLI release"
    )
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "data/chunk_corpus_v2")
    args = parser.parse_args()
    chunks = json.loads((args.corpus_dir / "chunks_v2.json").read_text("utf-8"))["chunks"]
    cuad = json.loads(args.cuad_json.read_text("utf-8"))
    with zipfile.ZipFile(args.contract_nli_zip) as archive:
        nli = [
            d
            for split in ("train", "dev", "test")
            for d in json.loads(archive.read(f"contract-nli/{split}.json"))["documents"]
        ]
    data = build(chunks, cuad, nli)
    target = args.corpus_dir / "source_documents.json.gz"
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    # An empty header filename and fixed timestamp keep the archive reproducible.
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with (
            temp_path.open("wb") as out,
            gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz,
        ):
            gz.write(payload)
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{len(data['documents'])} source documents for {len(data['chunks'])} clauses")


if __name__ == "__main__":
    main()
