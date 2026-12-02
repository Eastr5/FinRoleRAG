"""Hybrid Chunk Store: Metadata Pre-Filtering + Bilingual BM25 + Dense Vector + RRF.

Supports Chunk Corpus v2 (`data/chunk_corpus_v2/chunks_v2.json` + optional
`chunks_v2_embeddings.npy`), while also exposing a `SimpleVectorStore`-compatible
`.search()` interface.

Zero external tokenizer/BM25 dependencies: implements Okapi BM25 with CJK
unigram+bigram and English word tokenization in pure Python, plus vectorized
NumPy cosine similarity and Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")

_EN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "for", "on", "at", "by", "with",
        "from", "as", "is", "are", "was", "were", "be", "been", "being", "it",
        "its", "that", "this", "these", "those", "and", "or", "if", "then",
        "than", "such", "any", "all", "into", "under", "upon", "per",
    }
)


def detect_query_language(text: str) -> str:
    """Detect whether a query is primarily Chinese ('zh') or English ('en')."""
    if not text:
        return "en"
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if cjk_count >= 2 else "en"


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize Chinese + English financial/legal text for BM25.

    - English: lowercased alphanumeric words (drops very common stopwords, keeps
      numbers & abbreviations like '5000', 'cuad', 'nda').
    - Chinese: CJK bigrams + unigrams so entity/role terms like '保证人', '出质人',
      '连带责任', '中信银行' match cleanly without requiring external jieba.
    """
    if not text:
        return []
    tokens: list[str] = []
    lower = text.lower()
    for w in _WORD_RE.findall(lower):
        if len(w) >= 2 and w not in _EN_STOPWORDS:
            tokens.append(w)
    for span in _CJK_SPAN_RE.findall(text):
        n = len(span)
        for ch in span:
            tokens.append(ch)
        for i in range(n - 1):
            tokens.append(span[i : i + 2])
    return tokens


class BilingualBM25:
    """Lightweight Okapi BM25 index over bilingual financial/contract chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.n_docs: int = 0

    def build(self, documents: list[str]) -> None:
        self.doc_freqs.clear()
        self.doc_term_freqs = []
        self.doc_lens = []
        self.n_docs = len(documents)
        total_len = 0

        for doc in documents:
            toks = tokenize_bilingual(doc)
            tf = Counter(toks)
            self.doc_term_freqs.append(tf)
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_dl = (total_len / self.n_docs) if self.n_docs > 0 else 0.0

    def score_candidates(self, query: str, candidate_indices: list[int]) -> list[tuple[float, int]]:
        if self.n_docs == 0 or not candidate_indices:
            return []
        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return [(0.0, idx) for idx in candidate_indices]

        # Precompute IDF for query terms
        unique_q = list(dict.fromkeys(q_tokens))
        idfs: dict[str, float] = {}
        for term in unique_q:
            df = self.doc_freqs.get(term, 0)
            if df > 0:
                idfs[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
        if not idfs:
            return [(0.0, idx) for idx in candidate_indices]

        avg_dl = self.avg_dl or 1.0
        k1 = self.k1
        b = self.b
        scored: list[tuple[float, int]] = []

        for idx in candidate_indices:
            tf_map = self.doc_term_freqs[idx]
            dl = self.doc_lens[idx]
            norm = k1 * (1.0 - b + b * (dl / avg_dl))
            s = 0.0
            for term, idf in idfs.items():
                tf = tf_map.get(term, 0)
                if tf > 0:
                    s += idf * ((tf * (k1 + 1.0)) / (tf + norm))
            scored.append((s, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    *,
    weights: list[float] | None = None,
    rrf_k: int = 60,
) -> list[tuple[float, int]]:
    """Fuse multiple ranked document index lists using weighted Reciprocal Rank Fusion."""
    if not ranked_lists:
        return []
    w_list = weights if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[int, float] = {}
    for w, ranked in zip(w_list, ranked_lists):
        if w <= 0.0:
            continue
        for rank_0, doc_idx in enumerate(ranked):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + w / (rrf_k + rank_0 + 1)
    fused = [(score, idx) for idx, score in scores.items()]
    fused.sort(key=lambda x: x[0], reverse=True)
    return fused


def format_chunk_for_prompt(result: dict[str, Any]) -> str:
    """Format a retrieved chunk with compact positioning metadata for LLM grounding."""
    text = result.get("context") or result.get("text") or ""
    meta = result.get("metadata") or {}
    chunk_id = result.get("chunk_id") or ""
    lang = meta.get("language") or detect_query_language(text)
    if lang == "zh":
        domain_zh = {
            "guarantee": "担保",
            "pledge": "质押",
            "factoring": "保理",
            "leasing": "租赁",
            "letter_of_credit": "信用证",
            "loan": "贷款",
            "supply_trade": "买卖",
            "securities": "证券",
            "insurance": "保险",
            "control": "控制权",
            "banking": "银行",
        }.get(str(meta.get("domain", "")), str(meta.get("domain", "")))
        parts = [p for p in (chunk_id, meta.get("doc_source"), domain_zh) if p]
        if parts:
            return f"[条款{' | '.join(str(p) for p in parts)}] {text}"
        return text
    parts = [p for p in (chunk_id, meta.get("doc_source"), meta.get("domain"), meta.get("clause_type")) if p]
    if parts:
        header = " | ".join(str(p) for p in parts)
        return f"[{header}] {text}"
    return text


class HybridChunkStore:
    """Chunk Corpus v2 retrieval store with Metadata Filter + BM25 + Vector + RRF."""

    def __init__(self, chunks: list[dict[str, Any]] | None = None, embeddings: np.ndarray | None = None) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.contexts: list[str] = []
        self.source_question_ids: list[set[str]] = []
        self.metadata_list: list[dict[str, Any]] = []
        self._bm25 = BilingualBM25()
        self._norm_embeddings: np.ndarray | None = None
        self._has_embedding: bool = False

        if chunks is not None:
            self.load_from_chunks(chunks, embeddings=embeddings)

    def load_from_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray | list[list[float]] | None = None,
    ) -> None:
        self.chunks = chunks
        self.contexts = [c.get("text", "") for c in chunks]
        self.source_question_ids = [set(c.get("source_question_ids", [])) for c in chunks]
        self.metadata_list = [dict(c.get("metadata", {})) for c in chunks]

        # Build BM25 over text + non-leakage positioning terms (parties, domain, clause_type)
        searchable_docs: list[str] = []
        for c in chunks:
            meta = c.get("metadata", {})
            parties = " ".join(meta.get("parties_mentioned", []))
            extra = f"{meta.get('domain', '')} {meta.get('clause_type', '')} {parties}"
            searchable_docs.append(f"{c.get('text', '')} {extra}".strip())
        self._bm25.build(searchable_docs)

        if embeddings is not None:
            self.set_embeddings(embeddings)

    def set_embeddings(self, embeddings: np.ndarray | list[list[float]]) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(self.chunks):
            raise ValueError(
                f"Embeddings shape {arr.shape} does not match chunk count {len(self.chunks)}"
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        self._norm_embeddings = arr / safe_norms
        self._has_embedding = bool(np.any(norms > 1e-12))

    @classmethod
    def from_files(
        cls,
        chunks_path: str | Path,
        embeddings_path: str | Path | None = None,
    ) -> HybridChunkStore:
        chunks_file = Path(chunks_path)
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        chunks = payload["chunks"] if isinstance(payload, dict) else payload

        embeddings: np.ndarray | None = None
        if embeddings_path is not None:
            emb_file = Path(embeddings_path)
            if emb_file.exists():
                if emb_file.suffix == ".npy":
                    embeddings = np.load(str(emb_file))
                else:
                    emb_data = json.loads(emb_file.read_text(encoding="utf-8"))
                    embeddings = np.asarray(emb_data["embeddings"], dtype=np.float32)

        return cls(chunks=chunks, embeddings=embeddings)

    def _filter_candidates(
        self,
        *,
        exclude_question_id: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[int]:
        indices: list[int] = []
        for i in range(len(self.chunks)):
            if exclude_question_id is not None and exclude_question_id in self.source_question_ids[i]:
                continue
            if metadata_filters:
                meta = self.metadata_list[i]
                matched = True
                for key, expected in metadata_filters.items():
                    if expected is None:
                        continue
                    actual = meta.get(key)
                    if isinstance(expected, (list, tuple, set)):
                        if actual not in expected:
                            matched = False
                            break
                    elif actual != expected:
                        matched = False
                        break
                if not matched:
                    continue
            indices.append(i)
        return indices

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = 20,
        exclude_question_id: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
        auto_filter_language: bool = True,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
        query_embedding: list[float] | np.ndarray | None = None,
        use_vector: bool = True,
    ) -> list[dict[str, Any]]:
        """Run Metadata Pre-Filter + BM25 + Dense Vector + RRF fusion."""
        effective_filters = dict(metadata_filters or {})
        if auto_filter_language and "language" not in effective_filters:
            effective_filters["language"] = detect_query_language(query)

        candidates = self._filter_candidates(
            exclude_question_id=exclude_question_id,
            metadata_filters=effective_filters,
        )
        # Fallback: relax language filter if too few candidates matched
        if len(candidates) < top_k and auto_filter_language and "language" in effective_filters:
            relaxed = {k: v for k, v in effective_filters.items() if k != "language"}
            candidates = self._filter_candidates(
                exclude_question_id=exclude_question_id,
                metadata_filters=relaxed or None,
            )

        if not candidates:
            return []

        pool_k = min(len(candidates), max(top_k * 3, 50))

        # 1. BM25 lexical recall
        bm25_scored = self._bm25.score_candidates(query, candidates)
        bm25_top = bm25_scored[:pool_k]
        bm25_score_map = {idx: score for score, idx in bm25_top}
        bm25_rank_list = [idx for _, idx in bm25_top]

        # 2. Vector semantic recall
        vec_score_map: dict[int, float] = {}
        vec_rank_list: list[int] = []
        if use_vector and self._has_embedding and self._norm_embeddings is not None:
            q_vec: np.ndarray | None = None
            if query_embedding is not None:
                q_vec = np.asarray(query_embedding, dtype=np.float32)
            else:
                try:
                    from finrolerag.eval.semantic import get_embedding

                    raw_emb = get_embedding(query[:2000])
                    if raw_emb and any(x != 0.0 for x in raw_emb[:10]):
                        q_vec = np.asarray(raw_emb, dtype=np.float32)
                except Exception:  # noqa: BLE001
                    q_vec = None

            if q_vec is not None:
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 1e-12:
                    q_unit = q_vec / q_norm
                    cand_arr = np.asarray(candidates, dtype=np.int64)
                    sims = self._norm_embeddings[cand_arr] @ q_unit
                    order = np.argsort(-sims)[:pool_k]
                    for pos in order:
                        idx = int(cand_arr[pos])
                        sim = float(sims[pos])
                        vec_rank_list.append(idx)
                        vec_score_map[idx] = sim

        # 3. RRF Fusion (supports pure vector, pure BM25, or hybrid RRF)
        if vec_rank_list and bm25_weight <= 0.0:
            fused = [(vec_score_map[idx], idx) for idx in vec_rank_list]
            recall_mode = "vector_only"
        elif vec_rank_list:
            fused = reciprocal_rank_fusion(
                [bm25_rank_list, vec_rank_list],
                weights=[bm25_weight, vector_weight],
                rrf_k=rrf_k,
            )
            recall_mode = "hybrid_bm25_vector_rrf"
        else:
            fused = [(bm25_score_map[idx], idx) for idx in bm25_rank_list]
            recall_mode = "bm25_only"

        results: list[dict[str, Any]] = []
        for fused_score, idx in fused[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.get("chunk_id", f"chunk_{idx}"),
                    "context": chunk.get("text", ""),
                    "text": chunk.get("text", ""),
                    "metadata": self.metadata_list[idx],
                    "score": float(fused_score),
                    "bm25_score": float(bm25_score_map.get(idx, 0.0)),
                    "vector_score": float(vec_score_map.get(idx, 0.0)),
                    "recall_mode": recall_mode,
                    "index": idx,
                }
            )
        return results

    def search(
        self,
        query: str,
        top_k: int = 3,
        exclude_question_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Drop-in compatible interface with SimpleVectorStore.search() (pure dense vector baseline)."""
        return self.search_hybrid(
            query,
            top_k=top_k,
            exclude_question_id=exclude_question_id,
            auto_filter_language=False,
            bm25_weight=0.0,
            vector_weight=1.0,
        )


__all__ = [
    "BilingualBM25",
    "HybridChunkStore",
    "detect_query_language",
    "format_chunk_for_prompt",
    "reciprocal_rank_fusion",
    "tokenize_bilingual",
]
