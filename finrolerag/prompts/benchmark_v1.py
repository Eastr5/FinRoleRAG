"""
Benchmark v1 baseline method prompts.

来源: 原 scripts/run_benchmark_v1_eval.py 与 scripts/phase3_analysis/run_phase3_full_eval.py
中的内联 prompt 字符串, 集中为数据.
"""

from __future__ import annotations

NAIVE_PROMPT = """Based on the following context, answer the question in ONE concise sentence (15-40 words).
Do NOT start with "Based on" or "According to".

Context:
{context}

Question: {question}

Answer:"""


STANDARD_PROMPT = """Based on the following context, answer the question concisely in ONE sentence (15-40 words).
Do NOT start with "Based on" or "According to".
Always answer in the SAME language as the Question (use Chinese for Chinese questions, English for English questions).

Context:
{retrieved_context}

Question: {question}

Answer:"""


HYPERGRAPHRAG_PROMPT = """You are a financial knowledge graph reasoning expert.
Answer the question based on the relationships in the context.
Answer in ONE concise sentence (15-40 words). Do NOT start with "Based on" or "According to".

Context (may contain multiple entities and relationships):
{retrieved_context}

Question: {question}

Answer:"""


ROLE_AWARE_PROMPT = """You are a financial role-aware question answering expert.
Pay special attention to the roles of entities.
Answer in ONE concise sentence (15-40 words). Do NOT start with "Based on" or "According to".

Context:
{retrieved_context}

Question: {question}

Identify the roles (e.g., lender, borrower, guarantor) and answer precisely.

Answer:"""
