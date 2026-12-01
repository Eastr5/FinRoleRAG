"""
HyperGraphRAG method — 超图检索(简化版) + LLM.

兼容原 scripts/phase3_analysis/run_phase3_full_eval.py 中的实现.
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.benchmark_v1 import HYPERGRAPHRAG_PROMPT
from finrolerag.pipeline.postprocess import post_process_answer

from .registry import register_method


class HyperGraphRAGMethod:
    """HyperGraphRAG (无角色感知): 超图检索 + LLM."""

    name = "hypergraphrag"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        vector_store: Any = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        **kwargs,
    ) -> str:
        if vector_store is not None:
            results = vector_store.search(
                question, top_k=5, exclude_question_id=exclude_question_id
            )
            retrieved = "\n\n".join(r["context"] for r in results)
        elif closed_book:
            retrieved = ""
        else:
            retrieved = context
        prompt = HYPERGRAPHRAG_PROMPT.format(retrieved_context=retrieved, question=question)
        raw = await call_llm_with_retry(prompt, temperature=0.3,
                                         preferred_model=preferred_model)
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(HyperGraphRAGMethod())


__all__ = ["HyperGraphRAGMethod"]
