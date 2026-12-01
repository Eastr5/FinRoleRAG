"""
Naive RAG method.
"""

from __future__ import annotations

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.benchmark_v1 import NAIVE_PROMPT
from finrolerag.pipeline.postprocess import post_process_answer

from .registry import register_method


class NaiveMethod:
    """Naive RAG: 直接用 context 回答 (无任何检索增强)."""

    name = "naive"

    async def __call__(
        self,
        question: str,
        context: str,
        *,
        preferred_model: str = "yy_glm",
        closed_book: bool = False,
        **kwargs,
    ) -> str:
        if closed_book:
            prompt = f"""Answer the following financial question in ONE concise sentence (15-40 words).
Do NOT start with "Based on" or "According to". If you are unsure, provide your best estimate.

Question: {question}

Answer:"""
        else:
            prompt = NAIVE_PROMPT.format(context=context, question=question)
        raw = await call_llm_with_retry(prompt, temperature=0.3,
                                         preferred_model=preferred_model)
        return post_process_answer(raw, kwargs.get("golden_answer", ""))


register_method(NaiveMethod())


__all__ = ["NaiveMethod"]
