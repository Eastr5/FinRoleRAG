"""查询增强子包 (router / decomposer / reranker).

从旧 src/_legacy_{query_router,query_decomposer,reranker}.py 迁移而来.

职责: Phase 3 风格的查询级增强 —
- router:     查询复杂度路由 (role / factual / multi-hop)
- decomposer: 多跳问题分解为子问题
- reranker:   LLM 对检索结果重排

注: prompt 常量保留在 finrolerag.prompts.{router,decomposer,reranker},
本子包仅提供运行时逻辑 (调用 LLM 的函数).

统一 run_eval.py 默认走 registry (ours/ours_routed 自带路由), 不直接 wire 这些函数;
保留它们是为了对照实验仍可复用 (--use-router/--use-reranker 等价能力不丢失).
"""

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
