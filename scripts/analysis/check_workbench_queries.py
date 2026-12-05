"""Check local workbench citations and clarification choices against labeled filings."""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finrolerag.query.filings import VARIANTS, vary_question
from finrolerag.workbench.engine import run
from finrolerag.workbench.retrieval import Library


def score(question: dict, result: dict) -> dict[str, int]:
    status, gold_doc = result["status"], question["gold_doc_id"]
    metrics = {status: 1}
    if status == "clarify":
        metrics["gold_doc_offered"] = int(any(o["doc_id"] == gold_doc for o in result["options"]))
    if status != "completed":
        return metrics

    sources = {s["ref"]: s for s in result["sources"]}
    cited = []
    for paragraph in result["paragraphs"]:
        for citation in paragraph["citations"]:
            source = sources[citation["ref"]]
            if not citation["quote"] or citation["quote"] not in source["text"]:
                raise ValueError(f"Invalid quotation for {question['id']}")
            cited.append(source)
    metrics["only_gold_doc_cited"] = int(
        bool(cited) and all(s["doc_id"] == gold_doc for s in cited)
    )
    metrics["gold_evidence_cited"] = int(
        any(s["chunk_id"] in question["gold_evidence_chunk_ids"] for s in cited)
    )
    return metrics


async def main() -> None:
    data = ROOT / "data"
    questions = json.loads((data / "real_finann_bench/questions.json").read_text("utf-8"))[
        "questions"
    ]
    library = Library(data, ROOT / "results/runs/workbench")
    for variant in VARIANTS:
        counts = Counter()
        for question in questions:
            text = vary_question(question, variant)["question"]
            async for event in run(library, text):
                if event["type"] == "result":
                    counts.update(score(question, event["result"]))
                    break
            else:
                raise ValueError(f"No final result for {question['id']} ({variant})")
        print(json.dumps({"variant": variant, "queries": len(questions), **counts}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
