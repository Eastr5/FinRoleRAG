"""
Standard RAG method — 需要先构建 SimpleVectorStore.

设计取舍: 不强制注入 vector_store, 而是让 caller 在调用时通过
`vector_store` kwarg 传入 (见 pipeline.runner). 如此 Method 自身保持无状态.
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.benchmark_v1 import STANDARD_PROMPT
from finrolerag.pipeline.postprocess import post_process_answer

from .registry import register_method


class StandardMethod:
    """Standard RAG: 向量检索 + LLM."""

    name = "standard"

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
                question, top_k=3, exclude_question_id=exclude_question_id
            )
            retrieved = "\n\n".join(r["context"] for r in results)
        elif closed_book:
            retrieved = ""
        else:
            retrieved = context[:1500] if len(context) > 1500 else context
        prompt = STANDARD_PROMPT.format(retrieved_context=retrieved, question=question)
        raw = await call_llm_with_retry(prompt, temperature=0.3,
                                         preferred_model=preferred_model)
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(StandardMethod())


__all__ = ["StandardMethod"]
