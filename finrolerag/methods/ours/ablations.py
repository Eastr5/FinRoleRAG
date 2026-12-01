"""
Ours 的 5 个消融方法:

- OursNoRoleMethod:        name = "ours_no_role"
- OursNoActionMethod:      name = "ours_no_action"
- OursNoConditionMethod:   name = "ours_no_condition"
- OursNoTransitionMethod:  name = "ours_no_transition"
- OursNoGraphMethod:       name = "ours_no_graph"
"""

from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal


class OursNoRoleMethod:
    """去掉角色匹配评分."""

    name = "ours_no_role"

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
            ablation="no_role",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


class OursNoActionMethod:
    """去掉动作匹配评分."""

    name = "ours_no_action"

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
            ablation="no_action",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


class OursNoConditionMethod:
    """去掉条件匹配评分."""

    name = "ours_no_condition"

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
            ablation="no_condition",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


class OursNoTransitionMethod:
    """去掉角色转换信息."""

    name = "ours_no_transition"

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
            ablation="no_transition",
            use_graph=True,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


class OursNoGraphMethod:
    """去掉图遍历 (use_graph=False)."""

    name = "ours_no_graph"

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
            use_graph=False,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )


register_method(OursNoRoleMethod())
register_method(OursNoActionMethod())
register_method(OursNoConditionMethod())
register_method(OursNoTransitionMethod())
register_method(OursNoGraphMethod())


__all__ = [
    "OursNoRoleMethod",
    "OursNoActionMethod",
    "OursNoConditionMethod",
    "OursNoTransitionMethod",
    "OursNoGraphMethod",
]
