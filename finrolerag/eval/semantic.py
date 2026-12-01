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
)

import numpy as np
import openai


def _get_embedding_client():
    """延迟创建 OpenAI embedding 客户端, 确保环境变量已加载."""
    import os
    api_key = os.environ.get("EMBEDDING_API_KEY", "") or EMBEDDING_API_KEY
    base_url = os.environ.get("EMBEDDING_BASE_URL", "") or EMBEDDING_BASE_URL
    return openai.OpenAI(api_key=api_key, base_url=base_url)


def get_embedding(text: str) -> list[float]:
    """获取文本的 embedding 向量."""
    try:
        client = _get_embedding_client()
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text[:8192],
        )
        return list(response.data[0].embedding)
    except Exception as exc:  # noqa: BLE001
        print(f"Error getting embedding: {exc}")
        return [0.0] * EMBEDDING_DIM


def get_embeddings_batch(texts: list[str], batch_size: int = 6) -> list[list[float]]:
    """批量获取 embedding 向量 (阿里百炼 API 限制 batch_size<=10)."""
    all_embeddings: list[list[float]] = []
    client = _get_embedding_client()

    for i in range(0, len(texts), batch_size):
        batch = [t[:8192] for t in texts[i:i + batch_size]]
        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=batch,
            )
            all_embeddings.extend(item.embedding for item in response.data)
        except Exception as exc:  # noqa: BLE001
            print(f"Error in batch embedding ({i}-{i+len(batch)}): {exc}")
            for text in batch:
                try:
                    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
                    all_embeddings.append(resp.data[0].embedding)
                except Exception:  # noqa: BLE001
                    all_embeddings.append([0.0] * EMBEDDING_DIM)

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
