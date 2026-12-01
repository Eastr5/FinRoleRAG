"""
Case-level Win / Tie / Loss 对比脚本

用于比较两个 Phase 3 结果文件，在整体和关键分组上统计：
1. win / tie / loss 数量
2. 平均 F1 差值
3. 代表性赢/输案例
"""

import os
import json
import argparse
from collections import defaultdict
from datetime import datetime


def load_results(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    method = data.get("method") or os.path.splitext(os.path.basename(path))[0]
    results = {item["id"]: item for item in data.get("results", [])}
    return method, results


def get_f1(item):
    return item.get("scores", {}).get("f1", 0.0)


def judge_outcome(diff: float, tie_threshold: float) -> str:
    if diff > tie_threshold:
        return "win"
    if diff < -tie_threshold:
        return "loss"
    return "tie"


def build_groups(item):
    hidden = item.get("hidden_labels", {})
    groups = {
        "overall": True,
        "role_sensitive": hidden.get("role_sensitive", False),
        "non_role": not hidden.get("role_sensitive", False),
        f"dataset:{item.get('source_dataset', 'unknown')}": True,
    }

    if hidden.get("right_obligation") == "right":
        groups["right"] = True
    if hidden.get("right_obligation") == "obligation":
        groups["obligation"] = True
    if hidden.get("condition_trigger", False):
        groups["condition_trigger"] = True
    if hidden.get("role_direction"):
        groups["role_transition"] = True
    return groups


def analyze(target_path: str, baseline_path: str, output_path: str = None, tie_threshold: float = 0.02):
    target_name, target_results = load_results(target_path)
    baseline_name, baseline_results = load_results(baseline_path)

    common_ids = [qid for qid in target_results if qid in baseline_results]
    comparisons = []
    group_stats = defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0, "diffs": []})

    for qid in common_ids:
        t = target_results[qid]
        b = baseline_results[qid]
        target_f1 = get_f1(t)
        baseline_f1 = get_f1(b)
        diff = target_f1 - baseline_f1
        outcome = judge_outcome(diff, tie_threshold)

        row = {
            "id": qid,
            "question": t.get("question", ""),
            "source_dataset": t.get("source_dataset", "unknown"),
            "target_f1": target_f1,
            "baseline_f1": baseline_f1,
            "f1_diff": diff,
            "outcome": outcome,
            "target_answer": t.get("answer", ""),
            "baseline_answer": b.get("answer", ""),
            "golden_answer": t.get("golden_answer", ""),
            "hidden_labels": t.get("hidden_labels", {}),
        }
        comparisons.append(row)

        for group_name, enabled in build_groups(t).items():
            if not enabled:
                continue
            group_stats[group_name][outcome] += 1
            group_stats[group_name]["diffs"].append(diff)

    comparisons.sort(key=lambda x: x["f1_diff"], reverse=True)

    summary = {}
    for group_name, stats in group_stats.items():
        diffs = stats["diffs"]
        summary[group_name] = {
            "win": stats["win"],
            "tie": stats["tie"],
            "loss": stats["loss"],
            "avg_f1_diff": sum(diffs) / len(diffs) if diffs else 0.0,
            "count": len(diffs),
        }

    lines = []
    lines.append(f"# Win / Tie / Loss: {target_name} vs {baseline_name}\n")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**目标方法**: {target_name}")
    lines.append(f"**对照方法**: {baseline_name}")
    lines.append(f"**Tie 阈值**: |F1差值| <= {tie_threshold:.2f}\n")

    lines.append("## 一、总体统计\n")
    lines.append("| 分组 | 样本数 | Win | Tie | Loss | 平均F1差值 |")
    lines.append("|------|--------|-----|-----|------|------------|")
    preferred_order = [
        "overall", "role_sensitive", "non_role", "right", "obligation",
        "condition_trigger", "role_transition",
        "dataset:cuad", "dataset:fr2kg", "dataset:omnieval", "dataset:selfbuilt",
    ]
    seen = set()
    for group_name in preferred_order + sorted(k for k in summary if k not in preferred_order):
        if group_name not in summary or group_name in seen:
            continue
        seen.add(group_name)
        item = summary[group_name]
        lines.append(
            f"| {group_name} | {item['count']} | {item['win']} | {item['tie']} | "
            f"{item['loss']} | {item['avg_f1_diff']:.4f} |"
        )

    top_wins = [c for c in comparisons if c["outcome"] == "win"][:10]
    top_losses = sorted([c for c in comparisons if c["outcome"] == "loss"], key=lambda x: x["f1_diff"])[:10]

    lines.append("\n## 二、Top Wins\n")
    for i, item in enumerate(top_wins, start=1):
        lines.append(f"### Win {i}: {item['id']}\n")
        lines.append(f"- **数据集**: {item['source_dataset']}")
        lines.append(f"- **差值**: {item['f1_diff']:.4f}")
        lines.append(f"- **问题**: {item['question']}")
        lines.append(f"- **{target_name}**: {item['target_answer']}")
        lines.append(f"- **{baseline_name}**: {item['baseline_answer']}")
        lines.append(f"- **Golden**: {item['golden_answer']}\n")

    lines.append("## 三、Top Losses\n")
    for i, item in enumerate(top_losses, start=1):
        lines.append(f"### Loss {i}: {item['id']}\n")
        lines.append(f"- **数据集**: {item['source_dataset']}")
        lines.append(f"- **差值**: {item['f1_diff']:.4f}")
        lines.append(f"- **问题**: {item['question']}")
        lines.append(f"- **{target_name}**: {item['target_answer']}")
        lines.append(f"- **{baseline_name}**: {item['baseline_answer']}")
        lines.append(f"- **Golden**: {item['golden_answer']}\n")

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(target_path),
            f"win_tie_loss_{target_name}_vs_{baseline_name}.md",
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    json_path = output_path.replace(".md", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "target_name": target_name,
                    "baseline_name": baseline_name,
                    "tie_threshold": tie_threshold,
                    "question_count": len(common_ids),
                },
                "summary": summary,
                "comparisons": comparisons,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[OK] Win/Tie/Loss 报告保存到: {output_path}")
    print(f"[OK] 详细JSON保存到: {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Win/Tie/Loss 对比分析")
    parser.add_argument("--target-results", required=True, help="目标方法结果 JSON")
    parser.add_argument("--baseline-results", required=True, help="对照方法结果 JSON")
    parser.add_argument("--output", default=None, help="输出 Markdown 路径")
    parser.add_argument("--tie-threshold", type=float, default=0.02, help="判定 tie 的 F1 差值阈值")
    args = parser.parse_args()

    analyze(
        target_path=args.target_results,
        baseline_path=args.baseline_results,
        output_path=args.output,
        tie_threshold=args.tie_threshold,
    )
