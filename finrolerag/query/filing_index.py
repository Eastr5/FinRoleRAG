"""Document headers, embedding cache and retrieval index shared by the filing benchmark and workbench."""

from __future__ import annotations

import datetime as dt_mod
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from finrolerag.config.llm import get_embedding_config
from finrolerag.query.hybrid_store import BilingualBM25
from finrolerag.tracking.cache import code_fingerprint, fingerprint, public_model

EMBEDDING_VERSION = code_fingerprint(Path(__file__).resolve().parents[1] / "eval/semantic.py")


def enrich_chunk_text(chunk: Dict[str, Any]) -> str:
    """Format chunk with ingestion-time document-level metadata header."""
    m = chunk["metadata"]
    header = (
        f"【公告来源：{m['company_full']}（简称：{m['company_short']}，代码：{m['stock_code']}）"
        f" | 公告日期：{m['announce_date']} | 类别：{m['event_category']}"
        f" | 第{m['chunk_index'] + 1}/{m['total_chunks']}段】"
    )
    return f"{header}\n{chunk['text']}"


def date_similarity(q_date: Optional[str], doc_date: str) -> float:
    if not q_date or not doc_date:
        return 0.0
    if q_date == doc_date:
        return 1.0
    try:
        d1 = dt_mod.date.fromisoformat(q_date)
        d2 = dt_mod.date.fromisoformat(doc_date)
        diff = abs((d1 - d2).days)
        if diff <= 3:
            return 0.45
        if diff <= 10:
            return 0.15
    except ValueError:
        pass
    return 0.0


def cached_embeddings(
    texts: List[str], cache_path: Path, label: str, embed_batch, config=None
) -> np.ndarray:
    config = config or get_embedding_config()
    key = fingerprint(EMBEDDING_VERSION, public_model(config), texts)
    cache_path = cache_path.with_name(f"{cache_path.stem}_{key}.npy")
    if cache_path.exists():
        arr = np.load(cache_path, allow_pickle=False)
        if (
            arr.ndim == 2
            and arr.shape[0] == len(texts)
            and np.isfinite(arr).all()
            and np.all(np.linalg.norm(arr, axis=1) > 0)
        ):
            print(f"[cache] Loaded {label} embeddings: {arr.shape}")
            return arr
    print(f"[embed] Computing {label} embeddings for {len(texts)} items with {config['model']}...")
    t0 = time.time()
    all_vecs: List[List[float]] = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vecs = embed_batch(batch)
        all_vecs.extend(vecs)
        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(texts):
            print(
                f"  [{label}] {min(i + batch_size, len(texts))}/{len(texts)} ({time.time() - t0:.1f}s)"
            )
    arr = np.asarray(all_vecs, dtype=np.float32)
    # L2 normalize for fast dot-product cosine
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if len(arr) != len(texts) or not np.isfinite(arr).all() or (norms == 0).any():
        raise ValueError(f"Incomplete or zero embeddings for {label}; retry the embedding service.")
    arr = arr / norms
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".npy", dir=cache_path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.save(temp_path, arr)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"[embed] Saved {cache_path.name}: {arr.shape} in {time.time() - t0:.1f}s")
    return arr


class SimpleHybridIndex:
    """Bilingual BM25 + normalized dense cosine + RRF over a fixed chunk list."""

    def __init__(self, texts: List[str], embeddings: Optional[np.ndarray] = None) -> None:
        self.texts = texts
        self.embeddings = embeddings
        self.bm25 = BilingualBM25()
        self.bm25.build(texts)

    def search_rrf(
        self,
        query: str,
        q_emb: Optional[np.ndarray],
        top_k: int = 20,
        candidate_indices: Optional[List[int]] = None,
        rrf_k: int = 60,
    ) -> List[Tuple[int, float]]:
        if candidate_indices is None:
            cand = list(range(len(self.texts)))
        else:
            cand = candidate_indices
        if not cand:
            return []

        # BM25 ranking
        bm25_scored = self.bm25.score_candidates(query, cand)
        if self.embeddings is None or q_emb is None:
            return [(idx, score) for score, idx in bm25_scored[:top_k] if score > 0]
        bm25_ranks = {idx: rank + 1 for rank, (_, idx) in enumerate(bm25_scored)}

        # Dense cosine ranking
        cand_arr = np.asarray(cand, dtype=np.int64)
        sims = self.embeddings[cand_arr] @ q_emb
        order = np.argsort(-sims)
        vec_ranks = {int(cand_arr[pos]): rank + 1 for rank, pos in enumerate(order)}

        fused: List[Tuple[int, float]] = []
        for idx in cand:
            r_b = bm25_ranks.get(idx, len(cand) + 1)
            r_v = vec_ranks.get(idx, len(cand) + 1)
            score = 0.5 / (rrf_k + r_b) + 0.5 / (rrf_k + r_v)
            fused.append((idx, score))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:top_k]
