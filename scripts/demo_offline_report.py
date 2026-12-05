"""从仓库内的公告与合同逐题记录离线复算检索指标。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finrolerag.eval.fed_retrieval import update_fed_metrics
from finrolerag.eval.finann import score_methods
from finrolerag.tracking.tracker import configure_utf8_output


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    configure_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-cases", action="store_true", help="仅显示指标")
    args = parser.parse_args()

    data = ROOT / "data/real_finann_bench"
    runs = ROOT / "results"
    chunks = read_json(data / "chunks.json")["chunks"]
    questions = read_json(data / "questions.json")["questions"]
    filings = {
        path.stem.removeprefix("results_"): read_json(path)
        for path in sorted((runs / "phase6_real_finann").glob("results_*.json"))
    }
    scores = score_methods(filings, chunks, questions)
    print(f"公告检索（{len(questions)} 题）")
    for method, slices in scores["summary"].items():
        s = slices["all_150"]
        print(f"  {method}: 文档 R@1 {s['doc_recall_at_1']:.1%}, 证据 R@1 {s['ev_recall_at_1']:.1%}")

    folder = runs / "phase5_in_corpus_rerank/2026-12-02_475_in_corpus_deepseek_v4flash"
    records = {
        method: read_json(folder / f"results_{method}.json")["results"]
        for method in ("standard_hybrid_rerank", "entity_scoped_hybrid_rerank")
    }
    scoped = records["entity_scoped_hybrid_rerank"]
    named_ids = {r["id"] for r in scoped if r["has_query_entities"]}
    overall, named = {"count": len(scoped)}, {"count": len(named_ids)}
    update_fed_metrics(overall, named, records, named_ids)
    print(f"合同检索（{len(scoped)} 题，其中 {len(named_ids)} 题含具名主体）")
    for method in records:
        print(f"  {method}: 全集 R@5 {overall[method]['recall@5']:.2%}, 具名主体 R@5 {named[method]['recall@5']:.2%}")

    if not args.no_cases:
        case_id = "realfinann_freeze_017"
        q = next(q for q in questions if q["id"] == case_id)
        print(f"\n{q['question']}\n标注证据段 {', '.join(q['gold_evidence_chunk_ids'])}")
        for method, rows in filings.items():
            row = next(r for r in rows if r["id"] == case_id)
            first = row["retrieved"][0]["chunk_id"]
            print(f"  {method} [{first}] {row['prediction']}")


if __name__ == "__main__":
    main()
