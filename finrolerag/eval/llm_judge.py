"""
LLM-as-Judge 评分器 — 用 LLM 判断预测答案与 golden answer 的语义等价性.

4 级评分:
- Exact (1.0): 语义完全等价
- Partial (0.7): 包含关键信息但不完整
- Related (0.3): 相关但缺少关键信息或有错误
- Wrong (0.0): 不相关或完全错误

同时评估 Faithfulness (答案是否被检索证据支持).

兼容原 src/scoring_llm_judge.py 接口.
"""

from __future__ import annotations

import asyncio
from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts import llm_judge as llm_judge_prompts
from finrolerag.utils.io import parse_json_response

from .registry import register_scorer


class LLMJudgeScorer:
    """LLM-as-Judge 评分器, 异步接口."""

    name = "llm_judge"

    def __init__(self, preferred_model: str = "yy_glm") -> None:
        self.preferred_model = preferred_model

    async def __call__(
        self,
        answer: str,
        golden: str,
        *,
        question: str | None = None,
        context: str | None = None,
    ) -> dict[str, float]:
        return await llm_judge_single(
            question=question or "",
            golden_answer=golden,
            predicted_answer=answer,
            preferred_model=self.preferred_model,
        )

    def __call_sync__(
        self,
        answer: str,
        golden: str,
        *,
        question: str | None = None,
        context: str | None = None,
    ) -> dict[str, float]:
        return asyncio.run(self.__call__(
            answer, golden, question=question, context=context,
        ))


async def llm_judge_single(
    question: str,
    golden_answer: str,
    predicted_answer: str,
    preferred_model: str = "yy_glm",
) -> dict[str, Any]:
    """
    用 LLM 评判单条答案.

    Returns:
        {
            "correctness": "Exact|Partial|Related|Wrong",
            "correctness_score": float,
            "faithfulness": "Faithful|Partially_faithful|Unfaithful",
            "faithfulness_score": float,
            "reason": str,
        }
    """
    try:
        prompt = llm_judge_prompts.LLM_JUDGE_PROMPT.format(
            question=question,
            golden_answer=golden_answer,
            predicted_answer=predicted_answer,
        )

        response = await call_llm_with_retry(
            prompt, temperature=0.1, preferred_model=preferred_model,
        )
        result = _parse_judge_response(response)
        correctness = str(result.get("correctness", "wrong")).lower()
        faithfulness = str(result.get("faithfulness", "unfaithful")).lower()

        return {
            "correctness": correctness,
            "correctness_score": llm_judge_prompts.CORRECTNESS_SCORES.get(correctness, 0.0),
            "faithfulness": faithfulness,
            "faithfulness_score": llm_judge_prompts.FAITHFULNESS_SCORES.get(faithfulness, 0.0),
            "reason": str(result.get("reason", "")),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "correctness": "wrong",
            "correctness_score": 0.0,
            "faithfulness": "unfaithful",
            "faithfulness_score": 0.0,
            "reason": f"judge_error: {str(exc)[:100]}",
        }


def _parse_judge_response(response: str) -> dict:
    """解析 LLM 返回的评判结果."""
    result = parse_json_response(response)
    if isinstance(result, dict):
        return result

    correctness = "wrong"
    faithfulness = "unfaithful"
    text_lower = response.lower()
    for level in ("exact", "partial", "related", "wrong"):
        if level in text_lower:
            correctness = level
            break
    for level in ("faithful", "partially_faithful", "unfaithful"):
        if level in text_lower:
            faithfulness = level
            break
    return {"correctness": correctness, "faithfulness": faithfulness, "reason": ""}


async def llm_judge_batch(
    results: list[dict],
    preferred_model: str = "yy_glm",
    concurrency: int = 10,
) -> tuple[list[dict], dict]:
    """
    批量 LLM-as-Judge 评估.

    Args:
        results: 评测结果列表, 每项含 question, golden_answer, answer
        preferred_model: LLM 模型
        concurrency: 并发数

    Returns:
        (judged_results, summary)
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def judge_one(result: dict) -> dict:
        async with semaphore:
            judge_result = await llm_judge_single(
                question=result.get("question", ""),
                golden_answer=result.get("golden_answer", ""),
                predicted_answer=result.get("answer", ""),
                preferred_model=preferred_model,
            )
            result["judge_scores"] = judge_result
            return result

    judged = await asyncio.gather(*(judge_one(r) for r in results))

    correctness_scores = [r["judge_scores"]["correctness_score"] for r in judged]
    faithfulness_scores = [r["judge_scores"]["faithfulness_score"] for r in judged]

    correctness_dist = {"exact": 0, "partial": 0, "related": 0, "wrong": 0}
    for r in judged:
        level = r["judge_scores"]["correctness"]
        correctness_dist[level] = correctness_dist.get(level, 0) + 1

    summary = {
        "avg_correctness_score": (
            sum(correctness_scores) / len(correctness_scores) if correctness_scores else 0.0
        ),
        "avg_faithfulness_score": (
            sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0
        ),
        "correctness_distribution": correctness_dist,
        "total_judged": len(judged),
    }

    return list(judged), summary


# 注册默认实例 (单 default model 评分)
register_scorer(LLMJudgeScorer())


__all__ = ["LLMJudgeScorer", "llm_judge_batch", "llm_judge_single"]
