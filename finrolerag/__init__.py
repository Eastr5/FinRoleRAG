"""
FinRoleRAG 源码主包.

按职责分层的 sub-package:
- config: 纯数据配置（无 IO 副作用）
- llm: LLM 客户端
- tracking: 实验追踪 + bootstrap
- prompts: prompt 模板（数据而非逻辑）
- methods: 检索/生成方法注册中心（Protocol + registry）
- eval: 评分注册中心（Scorer Protocol）
- pipeline: runner + postprocess
- utils: text / io / json 通用工具
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
