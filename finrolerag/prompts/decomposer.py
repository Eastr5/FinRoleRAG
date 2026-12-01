"""Prompt for query decomposition (multi-hop)."""

from __future__ import annotations

QUERY_DECOMPOSITION_PROMPT = """Decompose the following question into 2-3 simpler sub-questions that can be answered independently.

Rules:
1. Each sub-question should focus on ONE aspect of the original question
2. Sub-questions should together cover all information needed to answer the original
3. Keep sub-questions concise and specific
4. Output as a JSON array of strings

Original question: {question}

Output format: ["sub-question 1", "sub-question 2", ...]

Output:"""
