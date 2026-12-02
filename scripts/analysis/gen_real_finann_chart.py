#!/usr/bin/env python3
"""Generate clean 300-DPI 3-way ablation chart for RealFinAnn-RAG (ChFinAnn)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_PATH = PROJECT_ROOT / "results" / "phase6_real_finann" / "multimetric_eval.json"
OUT_PATH = PROJECT_ROOT / "assets" / "fig5_real_finann_ablation.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))["summary"]
    m1 = data["standard_hybrid_rerank"]
    m2 = data["header_enriched_hybrid_rerank"]
    m3 = data["doc_scoped_dual_channel_rerank"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    c1, c2, c3 = "#94A3B8", "#3B82F6", "#0F766E"
    w = 0.25

    # Panel A: Retrieval Precision across Slices (Doc Recall@1 & Evidence Recall@1)
    labels_a = [
        "全集公告\nDoc R@1",
        "全集证据段\nEv R@1",
        "证据段排序\nMRR@5",
        "司法冻结\nDoc R@1",
        "股份回购\nDoc R@1",
    ]
    v1_a = [
        m1["all_150"]["doc_recall_at_1"] * 100,
        m1["all_150"]["ev_recall_at_1"] * 100,
        m1["all_150"]["ev_mrr_at_5"] * 100,
        m1["freeze_35"]["doc_recall_at_1"] * 100,
        m1["repurchase_control_25"]["doc_recall_at_1"] * 100,
    ]
    v2_a = [
        m2["all_150"]["doc_recall_at_1"] * 100,
        m2["all_150"]["ev_recall_at_1"] * 100,
        m2["all_150"]["ev_mrr_at_5"] * 100,
        m2["freeze_35"]["doc_recall_at_1"] * 100,
        m2["repurchase_control_25"]["doc_recall_at_1"] * 100,
    ]
    v3_a = [
        m3["all_150"]["doc_recall_at_1"] * 100,
        m3["all_150"]["ev_recall_at_1"] * 100,
        m3["all_150"]["ev_mrr_at_5"] * 100,
        m3["freeze_35"]["doc_recall_at_1"] * 100,
        m3["repurchase_control_25"]["doc_recall_at_1"] * 100,
    ]

    x = np.arange(len(labels_a))
    b1 = ax1.bar(x - w, v1_a, w, label="① 工业强基线（原始切块）", color=c1, edgecolor="none")
    b2 = ax1.bar(x, v2_a, w, label="② + 文档级元数据回填", color=c2, edgecolor="none")
    b3 = ax1.bar(x + w, v3_a, w, label="③ + 双通道主体日期隔离", color=c3, edgecolor="none")

    for bars, col in ((b1, "#475569"), (b2, "#1D4ED8"), (b3, "#0F766E")):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if abs(h - 100.0) < 0.05 else f"{h:.1f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.3,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if col == "#0F766E" else "normal",
                color=col,
            )

    ax1.set_title("检索精准度三步消融（400 份真实 A 股公告 / 1,198 切块）", fontsize=11, fontweight="bold", pad=12, color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=9, color="#1E293B")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("得分（% / MRR×100）", fontsize=9.5, color="#334155")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: End-to-End Generation Accuracy (DeepSeek-V4-Flash, Top-5)
    labels_b = [
        "核心角色主体\n准确率 (125题)",
        "司法冻结法院\n准确率 (35题)",
        "全集股数/金额\n准确率 (150题)",
        "回购金额/股数\n准确率 (25题)",
        "BGE-M3\n语义相似度",
    ]
    v1_b = [
        m1["role_125"]["role_entity_acc"] * 100,
        m1["freeze_35"]["role_entity_acc"] * 100,
        m1["all_150"]["numeric_acc"] * 100,
        m1["repurchase_control_25"]["numeric_acc"] * 100,
        m1["all_150"]["bge_semantic_sim"] * 100,
    ]
    v2_b = [
        m2["role_125"]["role_entity_acc"] * 100,
        m2["freeze_35"]["role_entity_acc"] * 100,
        m2["all_150"]["numeric_acc"] * 100,
        m2["repurchase_control_25"]["numeric_acc"] * 100,
        m2["all_150"]["bge_semantic_sim"] * 100,
    ]
    v3_b = [
        m3["role_125"]["role_entity_acc"] * 100,
        m3["freeze_35"]["role_entity_acc"] * 100,
        m3["all_150"]["numeric_acc"] * 100,
        m3["repurchase_control_25"]["numeric_acc"] * 100,
        m3["all_150"]["bge_semantic_sim"] * 100,
    ]

    x2 = np.arange(len(labels_b))
    b1b = ax2.bar(x2 - w, v1_b, w, color=c1, edgecolor="none")
    b2b = ax2.bar(x2, v2_b, w, color=c2, edgecolor="none")
    b3b = ax2.bar(x2 + w, v3_b, w, color=c3, edgecolor="none")

    for bars, col in ((b1b, "#475569"), (b2b, "#1D4ED8"), (b3b, "#0F766E")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if col == "#0F766E" else "normal",
                color=col,
            )

    ax2.set_title("端到端生成准确率（DeepSeek-V4-Flash，同 Top-5 预算）", fontsize=11, fontweight="bold", pad=12, color="#0F172A")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=8.8, color="#1E293B")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("得分（%）", fontsize=9.5, color="#334155")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=False,
        fontsize=9.8,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
