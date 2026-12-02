"""检索结果重排器: 支持 Cross-Encoder API (SiliconFlow BGE-Reranker-v2-M3) 与 LLM 重排.

支持两类输入条目:
1. Chunk 文本结果 (`{"context" / "text": ..., "metadata": ...}`)
2. Role Hyperedge 结果 (`{"hyperedge": {...}}`)
"""

from __future__ import annotations

import asyncio
import copy
import re
import time
from typing import Any, Dict, List, Tuple

import requests

from finrolerag.config.llm import get_rerank_config
from finrolerag.prompts.reranker import RERANK_PROMPT

_RERANK_SESSION = requests.Session()


def _extract_rerank_document_text(result: Dict[str, Any]) -> str:
    """将 chunk 或 role hyperedge 结果统一序列化为重排器可读文本."""
    if "hyperedge" in result and isinstance(result["hyperedge"], dict):
        he = result["hyperedge"]
        parts: list[str] = []
        for key in (
            "entity", "role", "action", "right_or_obligation",
            "condition", "counterparty", "domain",
        ):
            val = he.get(key, "")
            if val:
                parts.append(f"{key}: {val}")
        transition = he.get("role_transition")
        if transition and isinstance(transition, dict):
            parts.append(
                f"transition: {transition.get('from', '')} -> {transition.get('to', '')} "
                f"(trigger: {transition.get('trigger', '')})"
            )
        source = he.get("source_text", "")
        if source:
            parts.append(f"source: {source[:240]}")
        return " | ".join(parts)

    text = result.get("context") or result.get("text") or ""
    meta = result.get("metadata") or {}
    prefix_parts = [
        str(meta[k]) for k in ("domain", "clause_type", "section_path") if meta.get(k)
    ]
    if prefix_parts:
        return f"[{' | '.join(prefix_parts)}] {text[:1200]}"
    return text[:1200]


def _call_siliconflow_rerank_sync(
    question: str,
    documents: list[str],
    *,
    top_n: int,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """同步调用硅基流动 / OpenAI-compatible `/rerank` 接口."""
    cfg = get_rerank_config()
    eff_key = api_key or cfg["api_key"]
    eff_base = (base_url or cfg["base_url"]).rstrip("/")
    eff_model = model or cfg["model"]

    if not eff_key:
        raise RuntimeError("Missing RERANK_API_KEY / SILICONFLOW_API_KEY for cross-encoder rerank")

    endpoint = f"{eff_base}/rerank"
    payload = {
        "model": eff_model,
        "query": question[:1000],
        "documents": documents,
        "top_n": min(top_n, len(documents)),
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {eff_key}",
        "Content-Type": "application/json",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = _RERANK_SESSION.post(endpoint, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                return list(data.get("results", []))
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(
                f"Rerank API error {resp.status_code}: {resp.text[:240]}"
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < max_retries and "402" not in str(exc) and "401" not in str(exc):
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Rerank API failed after retries: {last_exc}")


async def siliconflow_rerank(
    question: str,
    results: List[Dict[str, Any]],
    top_k: int = 5,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
    raise_on_error: bool = False,
) -> List[Dict[str, Any]]:
    """使用 Cross-Encoder API (默认硅基流动 BAAI/bge-reranker-v2-m3) 批量重排候选结果.

    单次 HTTP 请求即可重排全部 Top-20 候选, 比逐条 LLM 打分快 10-20x 且贴合生产标准.
    """
    if not results:
        return []

    documents = [_extract_rerank_document_text(r) for r in results]
    try:
        api_results = await asyncio.to_thread(
            _call_siliconflow_rerank_sync,
            question,
            documents,
            top_n=top_k,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )
    except Exception:
        if raise_on_error:
            raise
        # Graceful fallback preserving original order when explicitly allowed
        fallback: list[dict[str, Any]] = []
        for r in results[:top_k]:
            item = copy.deepcopy(r)
            item["rerank_fallback"] = True
            fallback.append(item)
        return fallback

    reranked: list[dict[str, Any]] = []
    for entry in api_results[:top_k]:
        idx = int(entry["index"])
        if not (0 <= idx < len(results)):
            continue
        score = float(entry.get("relevance_score", 0.0))
        item = copy.deepcopy(results[idx])
        item["original_score"] = item.get("score", 0.0)
        item["rerank_score"] = score
        item["score"] = score
        item["rerank_fallback"] = False
        reranked.append(item)

    return reranked


async def llm_rerank_single(
    question: str,
    snippet: str,
    preferred_model: str = "yy_glm",
) -> float:
    """用 LLM 对单条检索结果打分."""
    try:
        from finrolerag.llm.client import call_llm_with_retry

        prompt = RERANK_PROMPT.format(question=question, snippet=snippet[:500])
        response = await call_llm_with_retry(
            prompt,
            temperature=0.1,
            preferred_model=preferred_model,
        )
        response = response.strip()
        match = re.search(r"(\d+)", response)
        if match:
            score = int(match.group(1))
            return min(10.0, max(0.0, float(score))) / 10.0
        return 0.3
    except Exception:  # noqa: BLE001
        return 0.3


async def llm_rerank(
    question: str,
    results: List[Dict],
    top_k: int = 5,
    preferred_model: str = "yy_glm",
    concurrency: int = 10,
) -> List[Dict]:
    """LLM 重排: 对检索结果逐一打分后重排."""
    if not results:
        return results

    semaphore = asyncio.Semaphore(concurrency)

    async def score_one(result: Dict) -> Tuple[Dict, float]:
        async with semaphore:
            snippet = _extract_rerank_document_text(result)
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


async def rerank_results(
    question: str,
    results: List[Dict],
    top_k: int = 5,
    method: str = "siliconflow",
    preferred_model: str = "yy_glm",
    concurrency: int = 10,
    raise_on_error: bool = False,
) -> List[Dict]:
    """统一重排接口 (支持 siliconflow / cross_encoder / llm)."""
    if method in ("siliconflow", "cross_encoder"):
        return await siliconflow_rerank(
            question,
            results,
            top_k=top_k,
            raise_on_error=raise_on_error,
        )
    if method == "llm":
        return await llm_rerank(
            question,
            results,
            top_k,
            preferred_model,
            concurrency,
        )
    raise ValueError(f"Unknown rerank method: {method}")


__all__ = [
    "RERANK_PROMPT",
    "llm_rerank_single",
    "llm_rerank",
    "siliconflow_rerank",
    "rerank_results",
]
