"""
Ours Directional: 用 use_direction=True 的 retriever 跑 full ablation.

name = "ours_directional"
"""
from __future__ import annotations

from typing import Any

from ..registry import register_method
from ._base import _run_ours_internal
from .retrieval import RoleAwareRetriever


class OursDirectionalMethod:
    """Phase 2 Ours + 方向内化 (use_direction=True)."""

    name = "ours_directional"

    # 共享单例: 所有方法调用复用同一个 directional_retriever (避免重复构建索引)
    _shared_directional_retriever: RoleAwareRetriever | None = None

    @classmethod
    def _get_directional_retriever(cls, template: RoleAwareRetriever | None) -> RoleAwareRetriever | None:
        """懒加载一个 use_direction=True 的 retriever, 复用 template 的 hyperedges + graph."""
        if cls._shared_directional_retriever is not None:
            return cls._shared_directional_retriever
        if template is None:
            return None
        d_ret = RoleAwareRetriever(
            hyperedges=template.hyperedges,
            graph=template.graph,
            use_semantic=template.use_semantic,
            use_graph=True,
            use_direction=True,
        )
        if template.use_semantic:
            d_ret.init_semantic_index()
        cls._shared_directional_retriever = d_ret
        return d_ret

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
        d_ret = self._get_directional_retriever(retriever)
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


register_method(OursDirectionalMethod())


__all__ = ["OursDirectionalMethod"]
