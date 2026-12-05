"""
语义相似度评分 — 使用 embedding 计算答案相似度.

兼容单条/批量 embedding, 兼容阿里百炼和硅基流动 API.

注: 此模块 import 时有 `openai.api_key` 的副作用, 但不会立刻发请求.
调用 `get_embedding` / `get_embeddings_batch` 才会发请求.
"""

from __future__ import annotations

import asyncio
from typing import Any

from finrolerag.config.llm import (
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    get_embedding_config,
)

import numpy as np
import openai

_CLIENT_CACHE: dict[tuple[str, str], openai.OpenAI] = {}
_EMBEDDING_CACHE: dict[tuple[str, str, str], list[float]] = {}


def _get_embedding_client():
    """延迟创建并复用 OpenAI embedding 客户端 (连接池 + 显式超时, 避免单次挂起)."""
    cfg = get_embedding_config()
    key = (cfg["base_url"], cfg["api_key"])
    client = _CLIENT_CACHE.get(key)
    if client is None:
        client = openai.OpenAI(
            api_key=cfg["api_key"],
            base_url=cfg["base_url"],
            timeout=25.0,
            max_retries=2,
        )
        _CLIENT_CACHE[key] = client
    return client


def get_embedding(text: str) -> list[float]:
    """获取文本的 embedding 向量 (带内存缓存, 同一问题跨方法复用)."""
    cfg = get_embedding_config()
    model = cfg["model"]
    snippet = text[:8192]
    cache_key = (cfg["base_url"], model, snippet)
    cached = _EMBEDDING_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        client = _get_embedding_client()
        response = client.embeddings.create(
            model=model,
            input=snippet,
        )
        vec = list(response.data[0].embedding)
        _EMBEDDING_CACHE[cache_key] = vec
        return vec
    except Exception as exc:  # noqa: BLE001
        print(f"Error getting embedding: {exc}")
        return [0.0] * EMBEDDING_DIM


def get_embeddings_batch(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """批量获取 embedding 向量 (兼容硅基流动与阿里百炼, 自动写入内存缓存)."""
    all_embeddings: list[list[float]] = []
    client = _get_embedding_client()
    cfg = get_embedding_config()
    model = cfg["model"]
    base_url = cfg["base_url"]

    # 检查未命中项, 批量请求后按原顺序回填
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    results: list[list[float] | None] = [None] * len(texts)

    for idx, t in enumerate(texts):
        snippet = t[:8192]
        cached = _EMBEDDING_CACHE.get((base_url, model, snippet))
        if cached is not None:
            results[idx] = cached
        else:
            missing_indices.append(idx)
            missing_texts.append(snippet)

    for i in range(0, len(missing_texts), batch_size):
        batch = missing_texts[i : i + batch_size]
        batch_indices = missing_indices[i : i + batch_size]
        try:
            response = client.embeddings.create(
                model=model,
                input=batch,
            )
            ordered = sorted(response.data, key=lambda x: x.index)
            for local_idx, item in zip(batch_indices, ordered):
                vec = list(item.embedding)
                results[local_idx] = vec
                _EMBEDDING_CACHE[(base_url, model, texts[local_idx][:8192])] = vec
        except Exception as exc:  # noqa: BLE001
            print(f"Error in batch embedding ({i}-{i+len(batch)}): {exc}")
            for local_idx, text in zip(batch_indices, batch):
                try:
                    resp = client.embeddings.create(model=model, input=text)
                    vec = list(resp.data[0].embedding)
                    results[local_idx] = vec
                    _EMBEDDING_CACHE[(base_url, model, text)] = vec
                except Exception:  # noqa: BLE001
                    results[local_idx] = [0.0] * EMBEDDING_DIM

    for r in results:
        all_embeddings.append(r if r is not None else [0.0] * EMBEDDING_DIM)
    return all_embeddings


async def aget_embedding(text: str) -> list[float]:
    """异步获取 embedding 向量."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, get_embedding, text)


async def aget_embeddings_batch(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """异步批量获取 embedding 向量."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, get_embeddings_batch, texts, batch_size)


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """计算余弦相似度."""
    a1 = np.array(v1)
    a2 = np.array(v2)
    norm1 = float(np.linalg.norm(a1))
    norm2 = float(np.linalg.norm(a2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(a1, a2) / (norm1 * norm2))


def compute_semantic_similarity(answer: str, golden: str) -> float:
    """计算两个答案的语义相似度 (0-1)."""
    if not answer or not golden:
        return 0.0
    answer_emb = get_embedding(answer)
    golden_emb = get_embedding(golden)
    similarity = cosine_similarity(answer_emb, golden_emb)
    # 将 [-1, 1] 映射到 [0, 1]
    similarity = (similarity + 1) / 2
    return max(0.0, min(1.0, similarity))


class SemanticScorer:
    """Embedding 语义相似度 Scorer."""

    name = "semantic"

    def __call__(
        self,
        answer: str,
        golden: str,
        *,
        question: str | None = None,
        context: str | None = None,
    ) -> dict[str, float]:
        return {"semantic_similarity": compute_semantic_similarity(answer, golden)}


from .registry import register_scorer

register_scorer(SemanticScorer())


__all__ = [
    "SemanticScorer",
    "aget_embedding",
    "aget_embeddings_batch",
    "compute_semantic_similarity",
    "cosine_similarity",
    "get_embedding",
    "get_embeddings_batch",
]


if __name__ == "__main__":  # pragma: no cover
    test_cases = [
        ("The capital of France is Paris.", "Paris is the capital of France."),
        ("Machine learning is a subset of AI.", "AI includes machine learning."),
        ("The sky is blue.", "Grass is green."),
    ]
    print("Testing semantic similarity...")
    for ans1, ans2 in test_cases:
        sim = compute_semantic_similarity(ans1, ans2)
        print(f"\n'{ans1[:40]}...' vs '{ans2[:40]}...'  sim={sim:.3f}")
