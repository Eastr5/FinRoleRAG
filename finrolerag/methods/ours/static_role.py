"""
Ours Static-Role: 退化为 Phase 1 等效 (只保留 entity + role).

name = "ours_static_role"
"""

from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal


class OursStaticRoleMethod:
    """Phase 1 等效: 只用静态角色标签, 去掉 action/condition/counterparty/transition."""

    name = "ours_static_role"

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
            ablation="static_role",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


register_method(OursStaticRoleMethod())


__all__ = ["OursStaticRoleMethod"]
