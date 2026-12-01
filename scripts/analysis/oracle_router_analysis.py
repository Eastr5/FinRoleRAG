#!/usr/bin/env python
"""Oracle Router 上界分析 (P1.5)

零 API 成本，纯离线拼接。
逻辑：对每题，若 role_sensitive=True 取 ours 分数，否则取 naive 分数，
      得到 oracle router 的理论上界 F1。

用法：
    python scripts/phase3_analysis/oracle_router_analysis.py

产出：
    results/phase3/oracle_router_analysis.json
    results/phase3/oracle_router_analysis.md
"""

import json
import sys
import os
from pathlib import Path
from collections import defaultdict

# bootstrap
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "phase3"
MAIN_RUN_DIR = RESULTS_DIR / "2026-06-10_main_541q_yy_glm"


def load_results(method: str) -> dict:
    """加载某方法的逐题结果。"""
    path = MAIN_RUN_DIR / f"{method}.json"
    if not path.exists():
        print(f"[ERROR] {path} not found")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 60)
    print("Oracle Router 上界分析 (P1.5)")
    print("=" * 60)

    # 1. 加载 naive 和 ours 的逐题结果
    naive_data = load_results("naive")
    ours_data = load_results("ours")

    naive_by_id = {r["id"]: r for r in naive_data["results"]}
    ours_by_id = {r["id"]: r for r in ours_data["results"]}

    # 确保题目对齐
    common_ids = set(naive_by_id.keys()) & set(ours_by_id.keys())
    print(f"naive 题数: {len(naive_by_id)}, ours 题数: {len(ours_by_id)}, 共同题数: {len(common_ids)}")

    if len(common_ids) == 0:
        print("[ERROR] 没有共同题目，无法分析")
        sys.exit(1)

    # 2. Oracle Router: role_sensitive=True → ours, False → naive
    oracle_scores = []
    naive_scores = []
    ours_scores = []

    # 分组统计
    groups = defaultdict(lambda: {"oracle": [], "naive": [], "ours": []})

    for qid in sorted(common_ids):
        nr = naive_by_id[qid]
        orr = ours_by_id[qid]

        n_f1 = nr["scores"]["f1"]
        o_f1 = orr["scores"]["f1"]

        hl = nr.get("hidden_labels", {})
        role_sensitive = hl.get("role_sensitive", False)
        source = nr.get("source_dataset", "unknown")

        # Oracle 路由决策
        if role_sensitive:
            oracle_f1 = o_f1
            oracle_choice = "ours"
        else:
            oracle_f1 = n_f1
            oracle_choice = "naive"

        oracle_scores.append(oracle_f1)
        naive_scores.append(n_f1)
        ours_scores.append(o_f1)

        # 分组
        group_key = "role_sensitive" if role_sensitive else "non_role"
        groups[group_key]["oracle"].append(oracle_f1)
        groups[group_key]["naive"].append(n_f1)
        groups[group_key]["ours"].append(o_f1)

        # 数据集分组
        ds_key = f"dataset:{source}"
        groups[ds_key]["oracle"].append(oracle_f1)
        groups[ds_key]["naive"].append(n_f1)
        groups[ds_key]["ours"].append(o_f1)

    # 3. 计算聚合指标
    def avg(lst):
        return sum(lst) / len(lst) if lst else 0.0

    overall = {
        "naive_f1": avg(naive_scores),
        "ours_f1": avg(ours_scores),
        "oracle_f1": avg(oracle_scores),
        "oracle_over_naive": avg(oracle_scores) - avg(naive_scores),
        "oracle_over_ours": avg(oracle_scores) - avg(ours_scores),
        "total_questions": len(common_ids),
    }

    print(f"\n{'='*60}")
    print("Oracle Router 上界分析结果 (541 题)")
    print(f"{'='*60}")
    print(f"{'Method':<25} {'F1':>10}")
    print(f"{'-'*35}")
    print(f"{'naive':<25} {overall['naive_f1']:>10.4f}")
    print(f"{'ours (full)':<25} {overall['ours_f1']:>10.4f}")
    print(f"{'oracle router (upper)':<25} {overall['oracle_f1']:>10.4f}")
    print(f"{'-'*35}")
    print(f"{'oracle - naive':<25} {overall['oracle_over_naive']:>+10.4f}")
    print(f"{'oracle - ours':<25} {overall['oracle_over_ours']:>+10.4f}")

    # 分组表
    print(f"\n{'='*60}")
    print("分组分解")
    print(f"{'='*60}")
    print(f"{'Group':<25} {'Count':>6} {'naive':>8} {'ours':>8} {'oracle':>8} {'Δ(oracle-naive)':>16}")
    print(f"{'-'*73}")

    group_results = {}
    for gname in ["role_sensitive", "non_role", "dataset:cuad", "dataset:fr2kg", "dataset:omnieval", "dataset:selfbuilt"]:
        if gname not in groups:
            continue
        g = groups[gname]
        n = len(g["naive"])
        n_f1 = avg(g["naive"])
        o_f1 = avg(g["ours"])
        ora_f1 = avg(g["oracle"])
        delta = ora_f1 - n_f1
        print(f"{gname:<25} {n:>6} {n_f1:>8.4f} {o_f1:>8.4f} {ora_f1:>8.4f} {delta:>+16.4f}")
        group_results[gname] = {
            "count": n,
            "naive_f1": n_f1,
            "ours_f1": o_f1,
            "oracle_f1": ora_f1,
            "delta_oracle_naive": delta,
        }

    # 4. 逐题路由决策详情（前 10 条示例）
    per_question = []
    for qid in sorted(common_ids):
        nr = naive_by_id[qid]
        orr = ours_by_id[qid]
        hl = nr.get("hidden_labels", {})
        role_sensitive = hl.get("role_sensitive", False)
        oracle_choice = "ours" if role_sensitive else "naive"
        per_question.append({
            "id": qid,
            "role_sensitive": role_sensitive,
            "source_dataset": nr.get("source_dataset", ""),
            "naive_f1": nr["scores"]["f1"],
            "ours_f1": orr["scores"]["f1"],
            "oracle_choice": oracle_choice,
            "oracle_f1": orr["scores"]["f1"] if role_sensitive else nr["scores"]["f1"],
        })

    # 5. 保存 JSON
    output_json = RESULTS_DIR / "oracle_router_analysis.json"
    output_data = {
        "overall": overall,
        "groups": group_results,
        "per_question": per_question,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] {output_json}")

    # 6. 保存 Markdown 报告
    output_md = RESULTS_DIR / "oracle_router_analysis.md"
    with open(output_md, "w", encoding="utf-8") as f:
        f.write("# Oracle Router 上界分析\n\n")
        f.write("> 数据来源: `results/phase3/2026-06-10_main_541q_yy_glm/`\n")
        f.write("> 分析日期: 2026-06-11\n")
        f.write("> 零 API 成本，纯离线拼接\n\n")

        f.write("## 核心结果\n\n")
        f.write("| Method | F1 |\n")
        f.write("|--------|----|\n")
        f.write(f"| naive | {overall['naive_f1']:.4f} |\n")
        f.write(f"| ours (full) | {overall['ours_f1']:.4f} |\n")
        f.write(f"| **oracle router (upper bound)** | **{overall['oracle_f1']:.4f}** |\n\n")

        f.write(f"- oracle - naive = {overall['oracle_over_naive']:+.4f}\n")
        f.write(f"- oracle - ours = {overall['oracle_over_ours']:+.4f}\n\n")

        f.write("## 分组分解\n\n")
        f.write("| Group | Count | naive F1 | ours F1 | oracle F1 | Δ(oracle-naive) |\n")
        f.write("|-------|-------|----------|---------|-----------|----------------|\n")
        for gname, g in group_results.items():
            f.write(f"| {gname} | {g['count']} | {g['naive_f1']:.4f} | {g['ours_f1']:.4f} | {g['oracle_f1']:.4f} | {g['delta_oracle_naive']:+.4f} |\n")

        f.write("\n## 解读\n\n")
        f.write('1. Oracle router 代表"完美路由"的理论上界: 角色题走 ours, 非角色题走 naive.\n')
        f.write("2. oracle F1 与 naive F1 的差距 = 选择性启用角色结构可带来的最大收益。\n")
        f.write("3. 实际 router 的 F1 应介于 ours 和 oracle 之间；与 oracle 的差距 = router 改进空间。\n")
        f.write("4. 若 oracle F1 仍低于 naive，说明角色结构在角色题上的增益不足以弥补其在非角色题上的损失。\n\n")

        f.write("## 论文用法\n\n")
        f.write("此表直接进入论文 Router Analysis 章节，作为三行表：\n\n")
        f.write("| Router | F1 | Role-Sens F1 | Non-Role F1 |\n")
        f.write("|--------|----|----|----|\n")
        f.write(f"| no router (naive) | {overall['naive_f1']:.4f} | {group_results.get('role_sensitive',{}).get('naive_f1',0):.4f} | {group_results.get('non_role',{}).get('naive_f1',0):.4f} |\n")
        f.write(f"| oracle router | {overall['oracle_f1']:.4f} | {group_results.get('role_sensitive',{}).get('oracle_f1',0):.4f} | {group_results.get('non_role',{}).get('oracle_f1',0):.4f} |\n")
        f.write(f"| actual router (ours_routed) | 待P1重跑 | — | — |\n")

    print(f"[SAVED] {output_md}")
    print("\nOracle Router 分析完成。")


if __name__ == "__main__":
    main()
