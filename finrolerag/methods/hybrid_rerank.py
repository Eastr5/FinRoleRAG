"""Standard Hybrid + Cross-Encoder Rerank RAG baseline.

Pipeline:
1. Metadata Pre-Filter (language isolation) + Bilingual BM25 & Dense Vector RRF (Top-20)
2. Cross-Encoder Rerank via SiliconFlow BAAI/bge-reranker-v2-m3 (Top-20 -> Top-5)
3. Positioning-tagged context assembly (`[chunk_id | doc_source | domain | clause_type]`)
4. Constrained single-sentence generation & post-processing.

name = "standard_hybrid_rerank"
"""

from __future__ import annotations

from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.prompts.benchmark_v1 import STANDARD_PROMPT
from finrolerag.query.hybrid_store import format_chunk_for_prompt
from finrolerag.query.reranker import rerank_results

from .registry import register_method


class StandardHybridRerankMethod:
    """Modern industry-standard RAG baseline: Metadata + BM25/Vector RRF + Cross-Encoder Rerank."""

    name = "standard_hybrid_rerank"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        vector_store: Any = None,
        exclude_question_id: str | None = None,
        closed_book: bool = False,
        recall_k: int = 20,
        top_k: int = 5,
        rerank_method: str = "siliconflow",
        strict_rerank: bool = True,
        **kwargs: Any,
    ) -> str:
        if vector_store is not None:
            if hasattr(vector_store, "search_hybrid"):
                candidates = vector_store.search_hybrid(
                    question,
                    top_k=recall_k,
                    exclude_question_id=exclude_question_id,
                    auto_filter_language=True,
                )
            else:
                candidates = vector_store.search(
                    question,
                    top_k=recall_k,
                    exclude_question_id=exclude_question_id,
                )

            if candidates:
                reranked = await rerank_results(
                    question,
                    candidates,
                    top_k=top_k,
                    method=rerank_method,
                    preferred_model=preferred_model,
                    raise_on_error=strict_rerank,
                )
                retrieved = "\n\n".join(format_chunk_for_prompt(r) for r in reranked)
            else:
                retrieved = ""
        elif closed_book:
            retrieved = ""
        else:
            retrieved = context[:1500] if len(context) > 1500 else context

        prompt = STANDARD_PROMPT.format(retrieved_context=retrieved, question=question)
        raw = await call_llm_with_retry(
            prompt,
            temperature=0.3,
            preferred_model=preferred_model,
        )
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(StandardHybridRerankMethod())


__all__ = ["StandardHybridRerankMethod"]
