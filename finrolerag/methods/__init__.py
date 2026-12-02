"""Retrieval / generation methods registry (Protocol + registry).

支持的 Method:
- 基础: naive / standard / hypergraphrag / role_aware
- ours/ (项目主推): ours / ours_static_role / ours_routed
- ours/ 消融: ours_no_role / ours_no_action / ours_no_condition / ours_no_transition / ours_no_graph

调用方:
    from finrolerag.methods import get_method, list_methods, register_method, resolve_method_set
    method = get_method("naive")
    answer = await method(question, context, ...)
"""
from __future__ import annotations

# 触发各方法模块的 @register_method 副作用
from . import (  # noqa: F401
    hybrid_rerank,
    hypergraphrag,
    naive,
    role_aware,
    standard,
)
from . import ours  # noqa: F401  (触发 ours/ 子包内 full/static_role/routed/ablations 的 register)
from .base import Method
from .registry import (
    METHOD_REGISTRY,
    get_method,
    list_methods,
    register_method,
    resolve_method_set,
)

__all__ = [
    "METHOD_REGISTRY",
    "Method",
    "get_method",
    "list_methods",
    "register_method",
    "resolve_method_set",
]
