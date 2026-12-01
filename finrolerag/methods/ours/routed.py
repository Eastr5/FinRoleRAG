"""
Ours Routed: 只在角色敏感问题时启用角色化超边, 否则回退到 hypergraphrag.

name = "ours_routed"
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.benchmark_v1 import HYPERGRAPHRAG_PROMPT
from finrolerag.pipeline.postprocess import post_process_answer

from ..registry import register_method
from ._base import _run_ours_internal


async def _route_query_simple(question: str, context: str) -> str:
    """无 router 时, 用关键词简单判断 query type."""
    full_text = (question + " " + context).lower()
    factual_indicators = [
        "what is", "what are", "how many", "when did", "who is",
        "什么是", "多少", "几", "何时", "谁",
    ]
    if any(ind in full_text for ind in factual_indicators):
        return "factual_query"
    return "role_query"


async def _run_hypergraphrag_internal(
    question: str,
    context: str,
    *,
    preferred_model: str = "yy_glm",
    vector_store: Any = None,
    exclude_question_id: str | None = None,
    closed_book: bool = False,
    **kwargs: Any,
) -> str:
    """fallback: hypergraphrag 风格."""
    if vector_store is not None:
        results = vector_store.search(
            question, top_k=5, exclude_question_id=exclude_question_id
        )
        retrieved = "\n\n".join(r["context"] for r in results)
    elif closed_book:
        retrieved = ""
    else:
        retrieved = context
    prompt = HYPERGRAPHRAG_PROMPT.format(
        retrieved_context=retrieved, question=question
    )
    raw = await call_llm_with_retry(
        prompt, temperature=0.3, preferred_model=preferred_model
    )
    return post_process_answer(raw, kwargs.get("golden_answer", ""))


class OursRoutedMethod:
    """Phase 2 Ours + Query Router: 角色敏感用 ours, factual 用 hypergraphrag."""

    name = "ours_routed"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        retriever: Any = None,
        vector_store: Any = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        **kwargs: Any,
    ) -> str:
        route_context = "" if closed_book else context
        query_type = await _route_query_simple(question, route_context)
        if query_type == "factual_query":
            return await _run_hypergraphrag_internal(
                question,
                context,
                preferred_model=preferred_model,
                vector_store=vector_store,
                exclude_question_id=exclude_question_id,
                closed_book=closed_book,
                **kwargs,
            )
        return await _run_ours_internal(
            question,
            context,
            retriever=retriever,
            preferred_model=preferred_model,
            ablation="full",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


register_method(OursRoutedMethod())


__all__ = ["OursRoutedMethod"]
