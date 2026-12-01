"""
Char-level F1 / EM / Recall / Precision 评分器.

注意: 所有指标统一使用字符级比较, 确保 F1 = 2*P*R/(P+R) 数学一致.
"""

from __future__ import annotations

from finrolerag.utils.text import char_overlap, normalize_text

from .registry import register_scorer


class CharF1Scorer:
    """字符级 F1 / EM / Recall / Precision. 兼容原 src/scoring.py 接口."""

    name = "char_f1"

    def __call__(
        self,
        answer: str,
        golden: str,
        *,
        question: str | None = None,
        context: str | None = None,
    ) -> dict[str, float]:
        return compute_all_scores(answer, golden)


def compute_f1(answer: str, golden: str) -> float:
    common_count, ans_len, gold_len = char_overlap(answer, golden)
    if common_count == 0:
        return 0.0
    precision = common_count / ans_len
    recall = common_count / gold_len
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_em(answer: str, golden: str) -> float:
    return 1.0 if normalize_text(answer) == normalize_text(golden) else 0.0


def compute_recall(answer: str, golden: str) -> float:
    common_count, _, gold_len = char_overlap(answer, golden)
    if gold_len == 0:
        return 0.0
    return common_count / gold_len


def compute_precision(answer: str, golden: str) -> float:
    common_count, ans_len, _ = char_overlap(answer, golden)
    return common_count / ans_len if ans_len > 0 else 0.0


def compute_all_scores(answer: str, golden: str) -> dict[str, float]:
    """计算所有评分指标. F1 = 2*P*R/(P+R) 数学一致."""
    return {
        "f1": compute_f1(answer, golden),
        "em": compute_em(answer, golden),
        "recall": compute_recall(answer, golden),
        "precision": compute_precision(answer, golden),
    }


# 注册到 registry
_CHAR_F1 = CharF1Scorer()
register_scorer(_CHAR_F1)


if __name__ == "__main__":  # pragma: no cover
    test_cases = [
        ("The company is Apple Inc.", "Apple Inc. is the company"),
        ("担保人代偿后获得代位权", "担保人代偿后可向主债务人追偿"),
        ("Yes", "Yes"),
        ("No", "Yes"),
        ("", "Answer"),
    ]
    print("Testing scoring functions (F1 = 2*P*R/(P+R) consistency):")
    for ans, gold in test_cases:
        scores = compute_all_scores(ans, gold)
        p, r, f1 = scores["precision"], scores["recall"], scores["f1"]
        expected = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        consistent = abs(f1 - expected) < 1e-10
        print(f"\n  Answer: {ans!r}")
        print(f"  Golden: {gold!r}")
        print(f"  P={p:.4f} R={r:.4f} F1={f1:.4f} consistent={consistent}")
