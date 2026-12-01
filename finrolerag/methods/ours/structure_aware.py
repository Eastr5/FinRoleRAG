"""
Ours with structure-aware hyperedge retrieval (HyperGraphPro-inspired).

使用 Entity Distinctiveness + Hyperedge Re-scoring 替代手调权重融合.

name = "ours_structure_aware"
"""

from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal


class OursStructureAwareMethod:
    """Ours + HyperGraphPro 式结构感知检索: entity distinctiveness + re-scoring."""

    name = "ours_structure_aware"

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
            use_structure_aware=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


register_method(OursStructureAwareMethod())


__all__ = ["OursStructureAwareMethod"]
