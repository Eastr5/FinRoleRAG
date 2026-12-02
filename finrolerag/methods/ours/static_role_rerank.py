"""Ours Static-Role + Cross-Encoder Rerank.

Controlled extension of `ours_static_role`:
1. Coarse recall (Top-20) from RoleAwareRetriever (excluding current question in closed-book)
2. Cross-Encoder Rerank via SiliconFlow BAAI/bge-reranker-v2-m3 (Top-20 -> Top-5)
3. Static-role field pruning (keep entity + role + right_or_obligation; drop noisy dynamic fields)
4. Role-aware generation & post-processing.

name = "ours_static_role_rerank"
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.prompts.role_hyperedge import ROLE_AWARE_RETRIEVAL_PROMPT_V3
from finrolerag.query.reranker import rerank_results

from ..registry import register_method
from ._base import _build_fallback_prompt, _format_roles_info, ablate_to_static_role


class OursStaticRoleRerankMethod:
    """RoleAware coarse recall -> Cross-Encoder Rerank -> Static-Role pruning."""

    name = "ours_static_role_rerank"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        retriever: Any = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        recall_k: int = 20,
        top_k: int = 5,
        rerank_method: str = "siliconflow",
        strict_rerank: bool = True,
        **kwargs: Any,
    ) -> str:
        if retriever is None:
            prompt = _build_fallback_prompt(question, "" if closed_book else context, closed_book=closed_book)
            raw = await call_llm_with_retry(
                prompt,
                temperature=0.3,
                preferred_model=preferred_model,
            )
            return post_process_answer(raw, kwargs.get("golden_answer", ""))

        search_context = "" if closed_book else context
        candidates = retriever.search(
            question,
            search_context,
            top_k=recall_k,
            exclude_question_id=exclude_question_id,
        )

        if not candidates:
            prompt = _build_fallback_prompt(question, "" if closed_book else context, closed_book=closed_book)
            raw = await call_llm_with_retry(
                prompt,
                temperature=0.3,
                preferred_model=preferred_model,
            )
            return post_process_answer(raw, kwargs.get("golden_answer", ""))

        reranked = await rerank_results(
            question,
            candidates,
            top_k=top_k,
            method=rerank_method,
            preferred_model=preferred_model,
            raise_on_error=strict_rerank,
        )
        # Apply static-role pruning on deepcopied rerank output
        reranked = ablate_to_static_role(reranked)

        formatted_hyperedges = retriever.format_hyperedges_for_prompt(reranked)
        roles_info = _format_roles_info(reranked)
        prompt = ROLE_AWARE_RETRIEVAL_PROMPT_V3.format(
            question=question,
            roles_info=roles_info,
            hyperedges=formatted_hyperedges[:2000],
        )
        raw = await call_llm_with_retry(
            prompt,
            temperature=0.3,
            preferred_model=preferred_model,
        )
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(OursStaticRoleRerankMethod())


__all__ = ["OursStaticRoleRerankMethod"]
