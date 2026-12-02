"""
Method registry.

调用方:
    from finrolerag.methods import METHOD_REGISTRY, get_method, register_method
    method = get_method("naive")
    answer = await method(question, context)
"""

from __future__ import annotations

from typing import Any

from .base import Method

_REGISTRY: dict[str, Method] = {}


def register_method(method: Method) -> Method:
    """Register a method instance by `method.name`."""
    if not isinstance(method, Method):
        raise TypeError(f"Object {method!r} does not satisfy Method Protocol")
    _REGISTRY[method.name] = method
    return method


def get_method(name: str) -> Method:
    """Look up a registered method by name; raise KeyError if missing."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown method: {name!r}. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_methods() -> list[str]:
    """Return sorted list of registered method names."""
    return sorted(_REGISTRY)


def resolve_method_set(preset: str) -> list[str]:
    """
    根据 preset 解析方法集合. 支持:
    - "all": 全部已注册方法
    - "baselines": naive / standard / hypergraphrag / role_aware / ours
    - "ablation": ours + 6 个消融
    - 单个方法名: [name]
    """
    if preset == "all":
        return list_methods()
    if preset == "baselines":
        return [m for m in ("naive", "standard", "hypergraphrag", "role_aware", "ours")
                if m in _REGISTRY]
    if preset == "ablation":
        return [m for m in (
            "ours", "ours_static_role", "ours_no_role", "ours_no_action",
            "ours_no_condition", "ours_no_transition", "ours_no_graph",
            "ours_structure_aware",
        ) if m in _REGISTRY]
    if preset == "hybrid_bench":
        return [m for m in (
            "standard", "standard_hybrid_rerank",
            "ours_static_role", "ours_static_role_rerank",
        ) if m in _REGISTRY]
    if preset in _REGISTRY:
        return [preset]
    raise KeyError(f"Unknown preset: {preset!r}")


METHOD_REGISTRY: dict[str, Method] = _REGISTRY


__all__ = [
    "METHOD_REGISTRY",
    "Method",
    "get_method",
    "list_methods",
    "register_method",
    "resolve_method_set",
]


def __getattr__(name: str) -> Any:  # pragma: no cover
    if name == "METHOD_REGISTRY":
        return _REGISTRY
    raise AttributeError(name)
