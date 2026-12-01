"""
Scorer Protocol — 评分器抽象.

任何 Scorer 只需实现 `__call__(answer, golden, **kwargs) -> dict[str, float]`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Scorer(Protocol):
    """Abstract base for any scoring strategy."""

    name: str

    def __call__(
        self,
        answer: str,
        golden: str,
        *,
        question: str | None = None,
        context: str | None = None,
    ) -> dict[str, float]:
        """Return a flat dict of metric -> float (>=0, ideally <=1)."""
        ...


__all__ = ["Scorer"]
