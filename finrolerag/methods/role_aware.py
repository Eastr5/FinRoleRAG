"""
Role-Aware RAG method — Phase 1 浅层角色感知.
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.benchmark_v1 import ROLE_AWARE_PROMPT
from finrolerag.pipeline.postprocess import post_process_answer

from .registry import register_method


class RoleAwareMethod:
    """Phase 1 Role-Aware: 浅层角色感知检索 + LLM."""

    name = "role_aware"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        vector_store: Any = None,
        role_keywords: list[str] | None = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        **kwargs,
    ) -> str:
        role_keywords = role_keywords or []
        if vector_store is not None:
            results = vector_store.search(
                question, top_k=5, exclude_question_id=exclude_question_id
            )
            boosted = []
            for r in results:
                boost = sum(0.1 for role in role_keywords
                            if role.lower() in r["context"].lower())
                boosted.append({**r, "boosted_score": r["score"] + boost})
            boosted.sort(key=lambda x: x["boosted_score"], reverse=True)
            retrieved = "\n\n".join(r["context"] for r in boosted[:3])
        elif closed_book:
            retrieved = ""
        else:
            retrieved = context
        prompt = ROLE_AWARE_PROMPT.format(retrieved_context=retrieved, question=question)
        raw = await call_llm_with_retry(prompt, temperature=0.3,
                                         preferred_model=preferred_model)
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(RoleAwareMethod())


__all__ = ["RoleAwareMethod"]
