"""
Scorer Protocol — 评分器抽象.

评分器可以同步或异步返回指标和标签。
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any, Protocol, runtime_checkable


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
    ) -> dict[str, Any] | Awaitable[dict[str, Any]]:
        """Return numeric metrics and optional labels, directly or asynchronously."""
        ...


__all__ = ["Scorer"]
