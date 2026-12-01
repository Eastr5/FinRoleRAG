"""Scorer registry: 评分器集中管理.

支持的 scorer:
- char_f1: 字符级 F1 / EM / Recall / Precision
- llm_judge: LLM-as-Judge
- semantic: Embedding 语义相似度
"""

from __future__ import annotations

# 导入各 scorer 触发 @register 副作用
from . import char_f1, llm_judge, semantic  # noqa: F401
from .base import Scorer
from .registry import (
    SCORER_REGISTRY,
    get_scorer,
    list_scorers,
    register_scorer,
)

__all__ = [
    "SCORER_REGISTRY",
    "Scorer",
    "get_scorer",
    "list_scorers",
    "register_scorer",
]
