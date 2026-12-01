"""Prompt for query routing (router)."""

from __future__ import annotations

QUERY_ROUTING_PROMPT = """Classify the following question into exactly one category:

1. "role_query" - Questions about specific roles, rights, obligations, or role relationships (e.g., guarantor's obligation, borrower's rights, lessor's duties)
2. "factual_query" - Simple factual questions that don't involve specific roles (e.g., what is X, when did Y happen, how much is Z)
3. "multi_hop_query" - Questions requiring multi-step reasoning across multiple facts or entities (e.g., "after X happens, what rights does Y have?", "what is the relationship between A and B through C?")

Question: {question}

Output ONLY the category name (role_query, factual_query, or multi_hop_query). No explanation."""
