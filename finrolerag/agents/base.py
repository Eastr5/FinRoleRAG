"""Agent Protocol 定义 — 工程范式 (9th sub-package).

所有扩展机制（扩题 / 数据增强 / 题目改写 / 等等）的统一协议.

与 methods/ 的对应:
    methods/ 解决 "怎么生成答案"  → Protocol = Method     → 注册器 = METHOD_REGISTRY
    agents/  解决 "怎么增强数据"  → Protocol = Agent      → 注册器 = AGENT_REGISTRY

按本工程范式: 1 个新 Agent = 1 个 .py + register_agent(MyAgent()).
"""
from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


@runtime_checkable
class Agent(Protocol):
    """所有 Agent 的统一协议 (duck-typed).

    Attributes:
        name:        短横线分隔的英文短语，全局唯一. e.g. "verify", "diversity_check"
        description: 一句话用途说明
    """

    name: str
    description: str

    def run(self, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """执行 Agent, 返回结果 dict.

        标准 payload keys (按本工程范式约束):
            input_dir:        str   数据集目录
            output_dir:       str   增强后数据输出目录
            quality_report:   str   verifier 报告路径
            diversity_report: str   diversity_checker 报告路径
            enhance_report:   str   llm_enhancer 报告路径
            max_candidates:   int   每个数据文件最多增强多少题
            concurrency:      int   LLM 调用并发数
            model:            str   LLM 模型名 (e.g. "yy_glm")

        Returns:
            {"status": "ok" | "skipped" | "failed", "summary": {...}, ...}
        """
        ...


__all__ = ["Agent"]
