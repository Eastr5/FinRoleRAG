"""LLM-based 重排器.

从 src/_legacy_reranker.py 迁移而来.
prompt 常量 RERANK_PROMPT 复用 finrolerag.prompts.reranker.
"""

from __future__ import annotations

import asyncio
import re
from typing import Dict, List, Tuple

from finrolerag.prompts.reranker import RERANK_PROMPT


async def llm_rerank_single(question: str, snippet: str,
                            preferred_model: str = "yy_glm") -> float:
    """用 LLM 对单条检索结果打分."""
    try:
        from finrolerag.llm.client import call_llm_with_retry

        prompt = RERANK_PROMPT.format(question=question, snippet=snippet[:500])
        response = await call_llm_with_retry(prompt, temperature=0.1,
                                             preferred_model=preferred_model)
        response = response.strip()
        match = re.search(r'(\d+)', response)
        if match:
            score = int(match.group(1))
            return min(10.0, max(0.0, float(score))) / 10.0
        return 0.3
    except Exception:
        return 0.3


async def llm_rerank(question: str, results: List[Dict],
                     top_k: int = 5,
                     preferred_model: str = "yy_glm",
                     concurrency: int = 10) -> List[Dict]:
    """LLM 重排: 对检索结果逐一打分后重排."""
    if not results:
        return results

    semaphore = asyncio.Semaphore(concurrency)

    async def score_one(result: Dict) -> Tuple[Dict, float]:
        async with semaphore:
            he = result.get("hyperedge", {})
            snippet_parts = []
            for key in ["entity", "role", "action", "right_or_obligation",
                        "condition", "counterparty", "domain"]:
                val = he.get(key, "")
                if val:
                    snippet_parts.append(f"{key}: {val}")
            transition = he.get("role_transition")
            if transition and isinstance(transition, dict):
                snippet_parts.append(
                    f"transition: {transition.get('from', '')} -> {transition.get('to', '')} "
                    f"(trigger: {transition.get('trigger', '')})")
            source = he.get("source_text", "")
            if source:
                snippet_parts.append(f"source: {source[:200]}")

            snippet = " | ".join(snippet_parts)
            rerank_score = await llm_rerank_single(question, snippet, preferred_model)
            return result, rerank_score

    tasks = [score_one(r) for r in results]
    scored = await asyncio.gather(*tasks)
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked = []
    for result, rerank_score in scored[:top_k]:
        result["rerank_score"] = rerank_score
        result["original_score"] = result.get("score", 0.0)
        result["score"] = rerank_score
        reranked.append(result)

    return reranked


async def rerank_results(question: str, results: List[Dict],
                         top_k: int = 5,
                         method: str = "llm",
                         preferred_model: str = "yy_glm",
                         concurrency: int = 10) -> List[Dict]:
    """统一重排接口."""
    if method == "llm":
        return await llm_rerank(question, results, top_k,
                                preferred_model, concurrency)
    else:
        raise ValueError(f"Unknown rerank method: {method}")


__all__ = [
    "RERANK_PROMPT",
    "llm_rerank_single",
    "llm_rerank",
    "rerank_results",
]
