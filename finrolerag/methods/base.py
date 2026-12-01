"""
Method Protocol — 检索/生成方法抽象.

任何 Method 只需实现 `__call__(question, context, **kwargs) -> str`.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Method(Protocol):
    """Abstract base for retrieval/generation methods."""

    name: str

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        **kwargs: Any,
    ) -> str:
        """Run the method and return the answer string."""
        ...


__all__ = ["Method"]
