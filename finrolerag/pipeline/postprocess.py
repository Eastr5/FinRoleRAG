"""
统一答案后处理 (合并自 scripts/run_benchmark_v1_eval.py::post_process_answer 与
scripts/phase3_analysis/run_phase3_full_eval.py::post_process_answer).

功能:
- 去掉前导词 ("Based on..."、"According to..." 等)
- 提取 Answer: 后的核心答案
- 删 Entities/Relationships 等模板头
- 删 markdown (**、__)
- 保留所有作答句、数字和单位
"""

from __future__ import annotations

import re

_LEADING_PHRASES: tuple[str, ...] = (
    "Based on the context, ",
    "Based on the provided information, ",
    "Based on the provided context, ",
    "Based on the information, ",
    "Based on the retrieved information, ",
    "According to the context, ",
    "According to the provided information, ",
    "According to the retrieved information, ",
    "The answer is: ",
    "Answer: ",
    "A: ",
    "答: ",
    "答案:",
    "In this case, ",
    "In this scenario, ",
    "In this situation, ",
    "As stated in the context, ",
    "As mentioned, ",
    "From the context, ",
    "From the information provided, ",
)

_TEMPLATE_PREFIXES: tuple[str, ...] = (
    "entities:",
    "entity:",
    "relationships:",
    "relationship:",
    "key entities",
    "key entities and relationships",
    "attribute:",
    "attributes:",
    "**entities",
    "**relationship",
    "**relationships",
    "analysis:",
    "key role:",
    "action:",
    "condition:",
    "domain:",
    "core answer:",
)


def post_process_answer(answer: str, golden_answer: str = "", method: str = "") -> str:
    """
    答案后处理 (统一版本).

    Args:
        answer: 原始 LLM 输出
        golden_answer: 旧调用者的兼容参数，清洗结果独立于参考答案
        method: 方法名 (保留位, 用于方法特化处理, 当前未使用)

    Returns:
        清理后的答案字符串
    """
    if not answer:
        return ""

    text = answer.strip()

    # 1. 移除前导词
    for phrase in _LEADING_PHRASES:
        if text.startswith(phrase):
            text = text[len(phrase) :].strip()
            break

    # 2. 提取 Answer: 后的核心答案 (在两套实现里都有, 兼容保留)
    answer_splits = re.split(r"(?is)(?:\*\*?\s*)?(?:answer|答案)\s*[:：]\s*", text)
    if len(answer_splits) > 1:
        text = answer_splits[-1].strip()

    # 3. 提取 Core Answer: 后的核心答案 (兼容 phase3 旧逻辑)
    if "Core Answer:" in text:
        core_part = text.split("Core Answer:")[1]
        for tag in ("Key Role:", "Action:", "Condition:", "Domain:"):
            if tag in core_part:
                core_part = core_part.split(tag)[0]
        text = core_part.strip().lstrip(":").strip()

    # 4. 删模板头
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = line.lower().lstrip("-* ").strip()
        if any(normalized.startswith(prefix) for prefix in _TEMPLATE_PREFIXES):
            continue
        cleaned_lines.append(line)
    if cleaned_lines:
        text = " ".join(cleaned_lines)

    # 5. 删 markdown (**、__)
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"__+", "", text)

    # 6. 合并空白
    text = re.sub(r"\s+", " ", text).strip()

    # 7. 去掉数字开头的列表标记
    if text and text[0].isdigit() and len(text) > 2:
        if text[1:3] in (". ", ") "):
            text = text[3:].strip()

    return text


__all__ = ["post_process_answer"]
