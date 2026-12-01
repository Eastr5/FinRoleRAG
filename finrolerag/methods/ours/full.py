"""
Ours (完整 Role-Relation-Aware).

name = "ours"
"""

from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal


class OursFullMethod:
    """Phase 2 Ours: 完整 Role-Relation-Aware 方法 (5 维评分 + 图遍历 + 方向)."""

    name = "ours"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        retriever: Any = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        **kwargs: Any,
    ) -> str:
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


register_method(OursFullMethod())


__all__ = ["OursFullMethod"]
