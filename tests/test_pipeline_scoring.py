import asyncio
from unittest.mock import AsyncMock

from finrolerag.eval import SCORER_REGISTRY, llm_judge
from finrolerag.pipeline import score_results, score_results_async


def test_scores_are_grouped_without_changing_single_method_reports():
    a = {"method": "naive", "answer": "甲", "gold_answer": "甲", "subtype": "loan"}
    b = {"method": "standard", "answer": "乙", "golden_answer": "甲"}
    combined = score_results([a, b])
    assert combined["total_questions"] == 2
    assert combined["by_method"]["naive"] == score_results([a])
    assert combined["by_method"]["naive"]["subtype_f1"] == {"loan": 1.0}
    assert combined["by_method"]["standard"]["avg_f1"] == 0
    assert score_results([])["avg_f1"] == 0


def test_registered_async_judge_uses_its_own_metrics(monkeypatch):
    judge = AsyncMock(return_value={"correctness_score": 0.7, "faithfulness_score": 1.0, "reason": "partial"})
    monkeypatch.setattr(llm_judge, "llm_judge_single", judge)
    rows = [{"method": "standard", "question": "谁还款？", "gold_answer": "甲", "answer": "乙"}]
    sync_report = score_results(rows, "llm_judge")
    assert sync_report["avg_correctness_score"] == 0.7
    assert sync_report["avg_faithfulness_score"] == 1 and "avg_f1" not in sync_report
    assert judge.await_args.kwargs["question"] == "谁还款？"
    assert asyncio.run(score_results_async(rows, "llm_judge")) == sync_report


def test_boolean_scores_are_kept_on_rows_and_excluded_from_averages(monkeypatch):
    def scorer(answer, gold, **kwargs):
        return {"reviewed": bool(answer), "f1": 0.5 if answer else False, "count": len(answer)}

    monkeypatch.setitem(SCORER_REGISTRY, "flagged", scorer)
    report = score_results([{"answer": "A"}, {"answer": ""}], "flagged")
    assert report["results"][1]["scores"]["reviewed"] is False
    assert "avg_reviewed" not in report and report["avg_count"] == 0.5
    assert report["avg_f1"] == 0.5
    for key in ("subtype_f1", "source_f1", "question_type_f1"):
        assert report[key] == {"unknown": 0.5}
