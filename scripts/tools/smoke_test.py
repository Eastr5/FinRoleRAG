"""Quick smoke test for closed-book evaluation."""
import asyncio
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from finrolerag.config.paths import load_env
load_env()
from finrolerag.methods.ours.retrieval import load_all_datasets
from finrolerag.pipeline.runner import run_method, SimpleVectorStore
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.eval import get_scorer


async def main():
    # Load 3 questions
    questions = load_all_datasets(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "mini_finrole_eval_enhanced"),
        include_omnieval=True
    )[:3]
    print(f"Loaded {len(questions)} questions")

    # Build shared corpus
    corpus = defaultdict(list)
    for q in questions:
        ctx = q.get("context", "")
        qid = q.get("id", "")
        if ctx:
            corpus[ctx].append(qid)
    print(f"Corpus: {len(corpus)} unique contexts")

    # Build vector store (keyword-only for speed)
    vs = SimpleVectorStore()
    for ctx, qids in corpus.items():
        vs.contexts.append(ctx)
        vs.source_question_ids.append(set(qids))
        vs.embeddings.append(None)

    # Test naive closed-book
    for q in questions:
        qid = q.get("id", "")
        print(f"Testing {qid}...")
        try:
            result = await run_method(
                    "naive", q["question"], q.get("context", ""),
                    preferred_model="yy_glm", closed_book=True,
                    exclude_question_id=qid, vector_store=vs
                )
            answer = post_process_answer(result, q.get("golden_answer", ""))
            scorer = get_scorer("char_f1")
            scores = scorer(answer, q.get("golden_answer", ""))
            f1 = scores.get("f1", 0.0)
            print(f"  F1={f1:.4f} Answer={answer[:80]}")
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {str(e)[:100]}")

    print("\nDone!")


if __name__ == "__main__":
    asyncio.run(main())
