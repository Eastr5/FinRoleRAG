"""LLM-as-Judge prompt."""

from __future__ import annotations

LLM_JUDGE_PROMPT = """You are an expert judge for question answering evaluation.

Question: {question}

Golden Answer: {golden_answer}

Predicted Answer: {predicted_answer}

Rate the predicted answer on two dimensions:

1. CORRECTNESS: How semantically equivalent is the predicted answer to the golden answer?
   - "Exact": Semantically equivalent, all key information present
   - "Partial": Contains key information but incomplete or has minor errors
   - "Related": Topically related but missing key information or has significant errors
   - "Wrong": Not related or completely incorrect

2. FAITHFULNESS: Is the predicted answer supported by factual evidence (not hallucinated)?
   - "Faithful": All claims are grounded in evidence
   - "Partially_faithful": Some claims are grounded, others may be hallucinated
   - "Unfaithful": Claims appear to be hallucinated without evidence

Output as JSON:
{{"correctness": "Exact|Partial|Related|Wrong", "faithfulness": "Faithful|Partially_faithful|Unfaithful", "reason": "brief explanation"}}

Output:"""


CORRECTNESS_SCORES = {
    "exact": 1.0,
    "partial": 0.7,
    "related": 0.3,
    "wrong": 0.0,
}

FAITHFULNESS_SCORES = {
    "faithful": 1.0,
    "partially_faithful": 0.5,
    "unfaithful": 0.0,
}
