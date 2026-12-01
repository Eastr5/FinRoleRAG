"""
Ours Directional Routed: 方向内化 + Query Router (factual -> hypergraphrag, else directional ours).

name = "ours_directional_routed"
"""
from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal
from .directional import OursDirectionalMethod
from .retrieval import RoleAwareRetriever
from .routed import _route_query_simple, _run_hypergraphrag_internal


class OursDirectionalRoutedMethod:
    """Phase 2 Ours + 方向内化 + Query Router."""

    name = "ours_directional_routed"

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
        d_ret = OursDirectionalMethod._get_directional_retriever(retriever)
        return await _run_ours_internal(
            question,
            context,
            retriever=d_ret,
            preferred_model=preferred_model,
            ablation="full",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


register_method(OursDirectionalRoutedMethod())


__all__ = ["OursDirectionalRoutedMethod"]
