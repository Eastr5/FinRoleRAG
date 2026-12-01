"""
Scorer registry.

调用方:
    from finrolerag.eval import SCORER_REGISTRY, get_scorer
    scorer = get_scorer("char_f1")
    scores = scorer(answer, golden)
"""

from __future__ import annotations

from typing import Any

from .base import Scorer

_REGISTRY: dict[str, Scorer] = {}


def register_scorer(scorer: Scorer) -> Scorer:
    """Register a scorer instance by `scorer.name`."""
    if not isinstance(scorer, Scorer):
        raise TypeError(f"Object {scorer!r} does not satisfy Scorer Protocol")
    _REGISTRY[scorer.name] = scorer
    return scorer


def get_scorer(name: str) -> Scorer:
    """Look up a registered scorer by name; raise KeyError if missing."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown scorer: {name!r}. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_scorers() -> list[str]:
    """Return sorted list of registered scorer names."""
    return sorted(_REGISTRY)


# 兼容旧 API
SCORER_REGISTRY: dict[str, Scorer] = _REGISTRY


__all__ = ["Scorer", "SCORER_REGISTRY", "get_scorer", "list_scorers", "register_scorer"]


def __getattr__(name: str) -> Any:  # pragma: no cover
    if name == "SCORER_REGISTRY":
        return _REGISTRY
    raise AttributeError(name)
