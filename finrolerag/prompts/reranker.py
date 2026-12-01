"""Prompt for LLM-based reranking."""

from __future__ import annotations

RERANK_PROMPT = """You are a relevance judge. Given a question and a knowledge snippet, rate how relevant the snippet is to answering the question.

Question: {question}

Snippet: {snippet}

Rate relevance on a scale of 0-10:
- 10: Directly answers the question with exact information
- 7-9: Highly relevant, contains key information needed
- 4-6: Partially relevant, contains some useful information
- 1-3: Marginally related, mostly irrelevant
- 0: Completely irrelevant

Output ONLY a single integer score (0-10). No explanation."""
