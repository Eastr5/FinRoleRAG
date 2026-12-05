"""Retrieval / generation methods registry (Protocol + registry).

通用对照方法包括 naive、standard、role_aware 和 standard_hybrid_rerank。

调用方:
    from finrolerag.methods import get_method, list_methods, register_method, resolve_method_set
    method = get_method("naive")
    answer = await method(question, context, ...)
"""
from __future__ import annotations

# 触发各方法模块的 @register_method 副作用
from . import (  # noqa: F401
    hybrid_rerank,
    naive,
    role_aware,
    standard,
)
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
