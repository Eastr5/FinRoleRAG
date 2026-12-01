"""
Case-Level Failure Taxonomy 分析脚本
分析角色化方法在 OmniEval / non-role 问题上的失败模式。

当前版本目标:
1. 把笼统的 "other" 尽量拆细，服务于论文中的 failure analysis
2. 聚焦 OmniEval + non-role 样本，而不是把所有 non-role 问题混在一起
3. 输出更可解释的 case-level 分类理由

失败模式分类:
1. generation_failure: 明显生成异常、身份泄漏、报错或空答案
2. retrieval_abstention: 由于检索偏移/信息不匹配，模型直接表示无法回答
3. prompt_role_forcing: 问题本身不需要角色推理，但答案被 prompt 强行拉向角色/超边叙事
4. over_roleification: 引入了 golden answer 中没有的角色关系或角色义务表述
5. numeric_detail_missing: 方向大致对，但缺失关键数字/阈值/比例
6. unsupported_extra_detail: 加入了 golden 中没有的额外条件、数字或细节
7. partial_but_incomplete: 基本相关但缺少决定性组成部分
8. other: 其他原因
"""

import os
import sys
import json
import re
import argparse
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from datetime import datetime

# 项目根 (用于定位 data/results 等路径)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

from finrolerag.eval.char_f1 import compute_all_scores


# ============================================================
# 失败模式分类规则
# ============================================================

ROLE_KEYWORDS = [
    "guarantor", "borrower", "lender", "pledgor", "pledgee",
    "lessor", "lessee", "factor", "supplier", "debtor",
    "担保人", "保证人", "借款人", "贷款人", "出质人", "质权人",
    "出租人", "承租人", "保理商", "供应商", "债务人",
    "obligation", "right", "duty", "subrogat",
    "义务", "权利", "责任", "代位", "追偿",
]

ROLE_REASONING_PATTERNS = [
    r"作为.*(?:应当|应该|需要|必须)",
    r"因为.*角色",
    r"根据.*关系",
    r"由于.*地位",
    r"as .*(?:must|should|shall|ought)",
    r"based on the (?:role|relationship|position)",
]

PROMPT_TRACE_PATTERNS = [
    r"根据检索到的信息",
    r"根据提供的信息",
    r"根据提供的检索信息",
    r"根据现有信息",
    r"提供的(?:检索)?信息",
    r"超边",
    r"hyperedge",
    r"retrieved information",
    r"provided context",
]

ABSTENTION_PATTERNS = [
    r"无法回答",
    r"不能回答",
    r"未包含",
    r"没有关于",
    r"无相关",
    r"does not contain",
    r"cannot answer",
    r"unable to answer",
    r"not contain",
    r"no .* information",
]

GENERATION_FAILURE_PATTERNS = [
    r"^\s*$",
    r"\[error",
    r"我是\s*[a-z0-9\-\._]+",
    r"i am\s+[a-z0-9\-\._]+",
    r"glm-",
    r"gpt-",
    r"claude",
]


def extract_numbers(text: str) -> List[str]:
    """提取文本中的数字、百分比和金额片段"""
    return re.findall(r"\d+(?:\.\d+)?%?|\d+(?:\.\d+)?(?:万亿|亿元|亿|万|元|港元|美元)", text)


def count_role_keywords(text: str) -> int:
    text_lower = text.lower()
    return sum(1 for kw in ROLE_KEYWORDS if kw.lower() in text_lower)


def matches_any(text: str, patterns: List[str]) -> bool:
    text_lower = text.lower()
    return any(re.search(pattern, text_lower) for pattern in patterns)


def classify_failure(
    question: str,
    ours_answer: str,
    baseline_answer: str,
    golden_answer: str,
    ours_f1: float,
    baseline_f1: float,
) -> Tuple[str, str]:
    """
    对单个失败案例进行分类，并返回简短理由

    Returns:
        (failure_type, rationale)
    """
    ours_lower = ours_answer.lower()
    golden_lower = golden_answer.lower()
    question_lower = question.lower()

    ours_role_count = count_role_keywords(ours_answer)
    golden_role_count = count_role_keywords(golden_answer)
    question_role_count = count_role_keywords(question)

    golden_numbers = set(extract_numbers(golden_answer))
    ours_numbers = set(extract_numbers(ours_answer))

    # 1. generation_failure
    if matches_any(ours_answer, GENERATION_FAILURE_PATTERNS):
        return "generation_failure", "答案存在明显生成异常或身份泄漏"

    # 2. retrieval_abstention
    if matches_any(ours_answer, ABSTENTION_PATTERNS):
        return "retrieval_abstention", "答案明确表示无法回答或信息不匹配"

    # 3. prompt_role_forcing
    has_prompt_trace = matches_any(ours_answer, PROMPT_TRACE_PATTERNS)
    has_role_reasoning = matches_any(ours_answer, ROLE_REASONING_PATTERNS)
    if question_role_count == 0 and (has_prompt_trace or has_role_reasoning):
        return "prompt_role_forcing", "问题不需要角色推理，但答案暴露了检索/角色化叙事痕迹"

    # 4. over_roleification
    if question_role_count == 0 and ours_role_count > golden_role_count + 1:
        return "over_roleification", "答案引入了 golden 中不存在的角色关系或义务表述"

    # 5. numeric_detail_missing
    if golden_numbers and not ours_numbers:
        return "numeric_detail_missing", "golden 含关键数字，但答案未给出对应数字"
    if golden_numbers and len(ours_numbers) < len(golden_numbers) and baseline_f1 > ours_f1:
        return "numeric_detail_missing", "答案方向相关，但遗漏了部分关键数字或阈值"

    # 6. unsupported_extra_detail
    extra_numbers = ours_numbers - golden_numbers
    if extra_numbers:
        return "unsupported_extra_detail", f"答案加入了 golden 中没有的额外数字/阈值: {sorted(extra_numbers)}"
    if ("或" in ours_answer or "or" in ours_lower) and ("或" not in golden_answer and "or" not in golden_lower):
        return "unsupported_extra_detail", "答案加入了 golden 中未出现的额外条件或分支"

    # 7. partial_but_incomplete
    if ours_f1 >= 0.45 and baseline_f1 > ours_f1:
        return "partial_but_incomplete", "答案总体相关，但缺少决定性信息，导致低于 baseline"

    # 8. other
    return "other", "暂未命中更具体的规则，需人工复核"


def compute_f1(answer: str, golden: str) -> float:
    """计算F1分数"""
    scores = compute_all_scores(answer, golden)
    return scores["f1"]


# ============================================================
# 主分析逻辑
# ============================================================

def analyze_failures(
    ours_results_path: str,
    baseline_results_path: str = None,
    output_path: str = None,
    top_k: int = 30,
):
    """
    分析 ours 方法在 OmniEval / non-role 问题上的失败案例

    Args:
        ours_results_path: ours 方法的结果JSON路径
        baseline_results_path: baseline (naive/hypergraphrag) 结果JSON路径
        output_path: 输出报告路径
        top_k: 分析最差的top_k个案例
    """
    # 1. 加载 ours 结果
    with open(ours_results_path, 'r', encoding='utf-8') as f:
        ours_data = json.load(f)

    ours_results = ours_data.get("results", [])
    target_name = ours_data.get("method") or os.path.splitext(os.path.basename(ours_results_path))[0]

    # 2. 加载 baseline 结果 (可选)
    baseline_results = {}
    baseline_name = "baseline"
    if baseline_results_path and os.path.exists(baseline_results_path):
        with open(baseline_results_path, 'r', encoding='utf-8') as f:
            baseline_data = json.load(f)
        baseline_name = baseline_data.get("method") or os.path.splitext(os.path.basename(baseline_results_path))[0]
        for r in baseline_data.get("results", []):
            baseline_results[r.get("id", "")] = r

    # 3. 筛选 OmniEval 和 non-role 问题
    target_results = []
    for r in ours_results:
        is_omnieval = r.get("source_dataset") == "omnieval"
        is_non_role = not r.get("hidden_labels", {}).get("role_sensitive", False)
        if is_omnieval and is_non_role:
            target_results.append(r)

    # 如果 OmniEval + non-role 问题太少，扩展到所有 non-role 问题
    if len(target_results) < 10:
        print(f"OmniEval + non-role 问题仅 {len(target_results)} 个，扩展到所有 non-role 问题...")
        target_results = []
        for r in ours_results:
            is_non_role = not r.get("hidden_labels", {}).get("role_sensitive", False)
            if is_non_role:
                target_results.append(r)

    print(f"目标问题数: {len(target_results)} (OmniEval + non-role)")

    if not target_results:
        print("没有找到目标问题，尝试从所有问题中分析...")
        target_results = ours_results

    # 4. 计算每个问题的 F1 差值
    failures = []
    for r in target_results:
        qid = r.get("id", "")
        question = r.get("question", "")
        ours_answer = r.get("answer", "")
        golden = r.get("golden_answer", "")
        ours_f1 = r.get("scores", {}).get("f1", compute_f1(ours_answer, golden))

        baseline_f1 = 0.0
        baseline_answer = ""
        if qid in baseline_results:
            br = baseline_results[qid]
            baseline_answer = br.get("answer", "")
            baseline_f1 = br.get("scores", {}).get("f1", compute_f1(baseline_answer, golden))

        f1_diff = ours_f1 - baseline_f1

        # 分类失败模式
        failure_type, rationale = classify_failure(
            question, ours_answer, baseline_answer, golden,
            ours_f1=ours_f1,
            baseline_f1=baseline_f1,
        )

        failures.append({
            "id": qid,
            "question": question,
            "golden_answer": golden,
            "ours_answer": ours_answer,
            "baseline_answer": baseline_answer,
            "ours_f1": ours_f1,
            "baseline_f1": baseline_f1,
            "f1_diff": f1_diff,
            "failure_type": failure_type,
            "failure_rationale": rationale,
            "source_dataset": r.get("source_dataset", ""),
            "is_role_sensitive": r.get("hidden_labels", {}).get("role_sensitive", False),
        })

    # 5. 按 F1 差值排序 (最差在前)
    failures.sort(key=lambda x: x["f1_diff"])

    # 6. 统计
    type_counts = Counter(f["failure_type"] for f in failures)
    type_f1_diff = defaultdict(list)
    for f in failures:
        type_f1_diff[f["failure_type"]].append(f["f1_diff"])

    avg_f1_diff_by_type = {
        t: sum(diffs) / len(diffs) for t, diffs in type_f1_diff.items()
    }

    # 7. 生成报告
    lines = []
    lines.append(f"# Failure Taxonomy: {target_name} vs {baseline_name} on OmniEval / Non-Role Questions\n")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**分析问题数**: {len(failures)}")
    lines.append(f"**目标方法**: {target_name}")
    lines.append(f"**目标结果**: {ours_results_path}")
    if baseline_results_path:
        lines.append(f"**对照方法**: {baseline_name}")
        lines.append(f"**对照结果**: {baseline_results_path}")
    lines.append("")

    # 总体统计
    lines.append("## 一、总体统计\n")
    avg_ours_f1 = sum(f["ours_f1"] for f in failures) / len(failures) if failures else 0
    avg_baseline_f1 = sum(f["baseline_f1"] for f in failures) / len(failures) if failures else 0
    avg_diff = sum(f["f1_diff"] for f in failures) / len(failures) if failures else 0

    lines.append(f"| 指标 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 分析问题数 | {len(failures)} |")
    lines.append(f"| {target_name} 平均F1 | {avg_ours_f1:.4f} |")
    lines.append(f"| {baseline_name} 平均F1 | {avg_baseline_f1:.4f} |")
    lines.append(f"| 平均F1差值 | {avg_diff:.4f} |")
    lines.append(f"| {target_name} 更差的问题数 | {sum(1 for f in failures if f['f1_diff'] < 0)} |")
    lines.append(f"| {target_name} 更好的问题数 | {sum(1 for f in failures if f['f1_diff'] > 0)} |")
    lines.append("")

    # 失败模式分布
    lines.append("## 二、失败模式分布\n")
    lines.append("| 失败模式 | 数量 | 占比 | 平均F1差值 |")
    lines.append("|----------|------|------|-----------|")
    for ftype, count in type_counts.most_common():
        pct = count / len(failures) * 100
        avg_diff = avg_f1_diff_by_type.get(ftype, 0)
        lines.append(f"| {ftype} | {count} | {pct:.1f}% | {avg_diff:.4f} |")
    lines.append("")

    # 失败模式说明
    lines.append("## 三、失败模式说明\n")
    lines.append("- **generation_failure**: 明显生成异常、身份泄漏、报错或空答案")
    lines.append("- **retrieval_abstention**: 因检索偏移或信息不匹配，模型直接表示无法回答")
    lines.append("- **prompt_role_forcing**: 问题本身不需要角色推理，但答案暴露了角色化 prompt 痕迹")
    lines.append("- **over_roleification**: 答案引入了 golden 中不存在的角色关系或义务表述")
    lines.append("- **numeric_detail_missing**: 答案方向相关，但缺失关键数字、阈值或比例")
    lines.append("- **unsupported_extra_detail**: 答案加入了 golden 中没有的额外数字、条件或分支")
    lines.append("- **partial_but_incomplete**: 基本相关，但缺少决定性组成部分")
    lines.append("- **other**: 其他原因")
    lines.append("")

    # Top-K 最差案例
    lines.append(f"## 四、Top-{top_k} 最差案例\n")
    for i, f in enumerate(failures[:top_k]):
        lines.append(f"### Case {i+1}: {f['id']} ({f['failure_type']})\n")
        lines.append(f"- **数据集**: {f['source_dataset']}")
        lines.append(f"- **角色敏感**: {'是' if f['is_role_sensitive'] else '否'}")
        lines.append(f"- **{target_name} F1**: {f['ours_f1']:.4f}, **{baseline_name} F1**: {f['baseline_f1']:.4f}, **差值**: {f['f1_diff']:.4f}")
        lines.append(f"- **分类理由**: {f['failure_rationale']}")
        lines.append(f"- **问题**: {f['question']}")
        lines.append(f"- **Golden**: {f['golden_answer']}")
        lines.append(f"- **{target_name}**: {f['ours_answer']}")
        if f['baseline_answer']:
            lines.append(f"- **{baseline_name}**: {f['baseline_answer']}")
        lines.append("")

    # 按数据集分组统计
    lines.append("## 五、按数据集分组\n")
    ds_groups = defaultdict(list)
    for f in failures:
        ds_groups[f["source_dataset"]].append(f)

    lines.append(f"| 数据集 | 问题数 | {target_name} F1 | {baseline_name} F1 | F1差值 | abstention | role_forcing | over_role | numeric_missing | extra_detail | partial | generation | other |")
    lines.append("|--------|--------|---------|-------------|--------|------------|---------------|-----------|-----------------|--------------|---------|------------|-------|")
    for ds, items in sorted(ds_groups.items()):
        ds_ours_f1 = sum(f["ours_f1"] for f in items) / len(items)
        ds_baseline_f1 = sum(f["baseline_f1"] for f in items) / len(items)
        ds_diff = sum(f["f1_diff"] for f in items) / len(items)
        ds_types = Counter(f["failure_type"] for f in items)
        lines.append(f"| {ds} | {len(items)} | {ds_ours_f1:.4f} | {ds_baseline_f1:.4f} | {ds_diff:.4f} | "
                     f"{ds_types.get('retrieval_abstention', 0)} | {ds_types.get('prompt_role_forcing', 0)} | "
                     f"{ds_types.get('over_roleification', 0)} | {ds_types.get('numeric_detail_missing', 0)} | "
                     f"{ds_types.get('unsupported_extra_detail', 0)} | {ds_types.get('partial_but_incomplete', 0)} | "
                     f"{ds_types.get('generation_failure', 0)} | "
                     f"{ds_types.get('other', 0)} |")
    lines.append("")

    # 结论
    lines.append("## 六、结论与建议\n")
    dominant_type = type_counts.most_common(1)[0][0] if type_counts else "unknown"
    lines.append(f"- **主要失败模式**: {dominant_type} ({type_counts.get(dominant_type, 0)}/{len(failures)})")
    lines.append(f"- **建议 1**: 如果主要失败集中在 `retrieval_abstention` 或 `prompt_role_forcing`，")
    lines.append(f"  应优先强化 query router，把 non-role 问题回退到普通检索路径。")
    lines.append(f"- **建议 2**: 如果主要失败集中在 `numeric_detail_missing`，")
    lines.append(f"  说明答案生成虽方向相关，但对关键数字与阈值提取不稳定，应单独分析数值题。")
    lines.append(f"- **建议 3**: 如果 `unsupported_extra_detail` 占比高，")
    lines.append(f"  说明当前角色化信息或提示词让模型产生了多余细节，需收紧 prompt 或后处理。")

    report = "\n".join(lines)

    # 保存
    if output_path is None:
        output_path = os.path.join(project_root, "results", "phase_3", "failure_taxonomy.md")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n[OK] Failure taxonomy 报告保存到: {output_path}")

    # 同时保存详细JSON
    json_path = output_path.replace(".md", ".json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "total_failures": len(failures),
                "type_counts": dict(type_counts),
                "avg_f1_diff_by_type": avg_f1_diff_by_type,
            },
            "failures": failures,
        }, f, ensure_ascii=False, indent=2)
    print(f"[OK] 详细JSON保存到: {json_path}")

    return failures, type_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Failure Taxonomy 分析")
    parser.add_argument("--ours-results", type=str, required=True,
                        help="ours 方法的结果JSON路径")
    parser.add_argument("--baseline-results", type=str, default=None,
                        help="baseline 方法的结果JSON路径")
    parser.add_argument("--output", type=str, default=None,
                        help="输出报告路径")
    parser.add_argument("--top-k", type=int, default=30,
                        help="分析最差的top_k个案例")

    args = parser.parse_args()
    analyze_failures(args.ours_results, args.baseline_results, args.output, args.top_k)
