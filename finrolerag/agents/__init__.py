"""Agent 包入口 — 9th sub-package.

按现有工程范式 (8 sub-package → 9 sub-package):
    1 个新 Agent = 1 个 .py + module-level register_agent(MyAgent()).

import 副作用: 加载子模块 → 触发 register_agent().
"""
from __future__ import annotations

# 触发子模块 register (顺序无关, 每个 module 自带 register)
from . import verify  # noqa: F401
from . import diversity  # noqa: F401
from . import llm_enhance  # noqa: F401
from . import pipeline  # noqa: F401

from .base import Agent
from .registry import (
    AGENT_REGISTRY,
    register_agent,
    get_agent,
    list_agents,
)

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AGENT_REGISTRY",
    "register_agent",
    "get_agent",
    "list_agents",
    "__version__",
]
