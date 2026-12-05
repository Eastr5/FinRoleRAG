"""Rescore saved RealFinAnn predictions offline against canonical questions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finrolerag.eval.finann import score_methods
from finrolerag.query.filings import VARIANTS, vary_question
from finrolerag.tracking.cache import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/phase6_real_finann")
    parser.add_argument("--query-variant", choices=VARIANTS)
    args = parser.parse_args()
    folder = ROOT / "data/real_finann_bench"
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    source = json.loads((folder / "questions.json").read_text(encoding="utf-8"))["questions"]
    manifest = args.run_dir / "run_manifest.json"
    variant = args.query_variant or (
        json.loads(manifest.read_text(encoding="utf-8"))["variant"] if manifest.exists() else "original"
    )
    questions = [vary_question(q, variant) for q in source]
    methods = {
        file.stem.removeprefix("results_"): json.loads(file.read_text(encoding="utf-8"))
        for file in sorted(args.run_dir.glob("results_*.json"))
    }
    if not methods:
        parser.error(f"No results_*.json found in {args.run_dir}")
    report = score_methods(methods, chunks, questions)
    write_json(args.run_dir / "field_eval.json", report)
    for method, slices in report["summary"].items():
        print(method, slices["all_150"], "repurchase", slices["repurchase_control_25"])


if __name__ == "__main__":
    main()
