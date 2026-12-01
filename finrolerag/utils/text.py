"""
文本处理工具.
"""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """标准化文本: 小写、去标点、去多余空格."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(text.split())
    return text.strip()


def char_overlap(answer: str, golden: str) -> tuple[int, int, int]:
    """
    计算字符级重叠统计.

    Returns:
        (common_count, ans_len, gold_len)
    """
    ans_chars = list(answer.lower())
    gold_chars = list(golden.lower())

    if not ans_chars or not gold_chars:
        return 0, len(ans_chars), len(gold_chars)

    ans_char_set = set(ans_chars)
    gold_char_set = set(gold_chars)
    common_chars = ans_char_set & gold_char_set
    common_count = sum(min(ans_chars.count(c), gold_chars.count(c)) for c in common_chars)

    return common_count, len(ans_chars), len(gold_chars)
