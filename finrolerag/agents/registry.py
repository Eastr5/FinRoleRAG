"""Agent registry — 沿用 methods/eval 的 Protocol + registry 范式.

入口: register_agent / get_agent / list_agents
"""
from __future__ import annotations

from typing import Any, Dict, List

from .base import Agent

AGENT_REGISTRY: Dict[str, Agent] = {}


def register_agent(agent: Agent) -> None:
    """把 Agent 实例注册到 AGENT_REGISTRY. 名字重复则报错.

    Usage (在每个 agent 文件底部):
        >>> class VerifyAgent:
        ...     name = "verify"
        ...     description = "..."
        ...     def run(self, payload, **kwargs): ...
        >>> register_agent(VerifyAgent())
    """
    if agent.name in AGENT_REGISTRY:
        raise ValueError(
            f"agent {agent.name!r} already registered; "
            f"existing type={type(AGENT_REGISTRY[agent.name]).__name__}, "
            f"new type={type(agent).__name__}"
        )
    AGENT_REGISTRY[agent.name] = agent


def get_agent(name: str) -> Agent:
    if name not in AGENT_REGISTRY:
        raise KeyError(
            f"agent {name!r} not registered; available: {list_agents()}"
        )
    return AGENT_REGISTRY[name]


def list_agents() -> List[str]:
    return sorted(AGENT_REGISTRY.keys())


__all__ = [
    "AGENT_REGISTRY",
    "register_agent",
    "get_agent",
    "list_agents",
]
