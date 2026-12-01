"""查询分解器.

从 src/_legacy_query_decomposer.py 迁移而来.
prompt 常量 QUERY_DECOMPOSITION_PROMPT 复用 finrolerag.prompts.decomposer.
"""

from __future__ import annotations

import re
from typing import List

from finrolerag.prompts.decomposer import QUERY_DECOMPOSITION_PROMPT


# ============================================================
# 查询分解器
# ============================================================

async def decompose_query(question: str, context: str = "",
                          preferred_model: str = "yy_glm",
                          max_sub_queries: int = 3) -> List[str]:
    """将复杂问题分解为子问题."""
    try:
        from finrolerag.llm.client import call_llm_with_retry

        prompt = QUERY_DECOMPOSITION_PROMPT.format(question=question)
        response = await call_llm_with_retry(prompt, temperature=0.3,
                                             preferred_model=preferred_model)

        sub_queries = _parse_sub_queries(response)

        if not sub_queries:
            return [question]

        return sub_queries[:max_sub_queries]

    except Exception:
        return [question]


def _parse_sub_queries(response: str) -> List[str]:
    """解析 LLM 返回的子问题列表."""
    from finrolerag.utils import parse_json_response

    result = parse_json_response(response)
    if isinstance(result, list):
        return [str(q).strip() for q in result if str(q).strip()]

    lines = response.split("\n")
    sub_queries = []
    for line in lines:
        line = line.strip()
        line = re.sub(r'^\d+[\.\)]\s*', '', line)
        line = re.sub(r'^[-*]\s*', '', line)
        line = line.strip('"\'')
        if line and len(line) > 5:
            sub_queries.append(line)
    return sub_queries


__all__ = [
    "QUERY_DECOMPOSITION_PROMPT",
    "decompose_query",
    "_parse_sub_queries",
]
