"""用于公告和合同查询的路由、分解、混合召回与文本重排工具。"""

from __future__ import annotations

from .decomposer import QUERY_DECOMPOSITION_PROMPT, decompose_query
from .hybrid_store import (
    BilingualBM25,
    HybridChunkStore,
    detect_query_language,
    format_chunk_for_prompt,
    reciprocal_rank_fusion,
    tokenize_bilingual,
)
from .reranker import (
    RERANK_PROMPT,
    llm_rerank,
    llm_rerank_single,
    rerank_results,
    siliconflow_rerank,
)
from .router import QUERY_ROUTING_PROMPT, route_by_keywords, route_by_llm, route_query

__all__ = [
    "QUERY_ROUTING_PROMPT",
    "route_by_keywords",
    "route_by_llm",
    "route_query",
    "QUERY_DECOMPOSITION_PROMPT",
    "decompose_query",
    "RERANK_PROMPT",
    "llm_rerank",
    "llm_rerank_single",
    "siliconflow_rerank",
    "rerank_results",
    "BilingualBM25",
    "HybridChunkStore",
    "detect_query_language",
    "format_chunk_for_prompt",
    "reciprocal_rank_fusion",
    "tokenize_bilingual",
]
