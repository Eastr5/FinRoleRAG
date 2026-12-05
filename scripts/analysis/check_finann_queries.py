"""Offline paired query-variation test over the entire RealFinAnn corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finrolerag.eval.finann import retrieval_slices
from finrolerag.query.filings import VARIANTS, FilingBM25, issuer_holdout, vary_question
from finrolerag.tracking.cache import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/phase6_real_finann/query_generalization.json"
    )
    parser.add_argument(
        "--details", type=Path, help="Optional per-query text, actual hits and candidate count"
    )
    args = parser.parse_args()
    data = ROOT / "data/real_finann_bench"
    chunks = json.loads((data / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    questions = json.loads((data / "questions.json").read_text(encoding="utf-8"))["questions"]
    index = FilingBM25(chunks)
    methods, details = {}, []
    for variant in VARIANTS:
        queries = [vary_question(q, variant) for q in questions]
        hits, sizes = {}, {}
        for q in queries:
            result, sizes[q["id"]] = index.search(q["question"])
            hits[q["id"]] = [c["chunk_id"] for c in result]
        methods[variant], rows = retrieval_slices(queries, chunks, hits, sizes)
        details.extend(rows)
    issuers = {q["gold_fields"]["stock_code"] for q in questions}
    write_json(
        args.output,
        {
            "retriever": "metadata_filter_raw_bm25",
            "source_questions": len(questions),
            "issuers": len(issuers),
            "holdout_issuers": sum(issuer_holdout(s) for s in issuers),
            "no_date_target": "original filing recovery under missing date",
            "variants": methods,
        },
    )
    if args.details:
        write_json(args.details, details)
    for variant, slices in methods.items():
        print(variant, slices["all"])


if __name__ == "__main__":
    main()
