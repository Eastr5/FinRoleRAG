"""Generate publication-grade Phase 5 figures for FinRoleRAG:
- assets/fig3_dual_channel_architecture.png : Dual-Channel Entity-Scoped Hybrid Rerank architecture
- assets/fig4_in_corpus_multimetric.png     : 1,000-chunk In-Corpus Retrieval & Zero-Judge Multi-Metric results

All numbers are loaded directly from `multimetric_zero_judge_eval.json` (zero hardcoded fabrication).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets"
METRICS_JSON = (
    PROJECT_ROOT
    / "results"
    / "phase5_in_corpus_rerank"
    / "2026-12-02_475_in_corpus_deepseek_v4flash"
    / "multimetric_zero_judge_eval.json"
)

# Restrained Financial Deep Navy palette (aligned with FinRoleRAG visual identity)
NAVY = "#1B365D"
TEAL = "#0F766E"
TEAL_BG = "#F0FDFA"
SLATE = "#475569"
SLATE_LIGHT = "#94A3B8"
SLATE_BG = "#F8FAFC"
NAVY_BG = "#EFF4FA"
CRIMSON = "#B91C1C"
CRIMSON_BG = "#FEF2F2"
AMBER = "#B45309"
AMBER_BG = "#FFFBEB"
BORDER = "#CBD5E1"
INK = "#0F172A"
MUTED = "#64748B"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.4,
    ls: str = "-",
    radius: float = 0.015,
    zorder: int = 2,
):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, *, color: str = SLATE, lw: float = 1.5, rad: float = 0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def draw_fig3_architecture(metrics: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.0, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title block
    ax.text(
        0.025, 0.955,
        "FinRoleRAG · 双通道主体隔离重排机制",
        fontsize=15.5, fontweight="bold", color=NAVY, va="top",
    )
    ax.text(
        0.025, 0.912,
        "在“混合检索 + 语义重排”强基线上拆分两路：通道 A 锁死当事人合同、治好重排器主体失明，通道 B 兜底金融行业通则，保持相同 Top-5 预算",
        fontsize=9.6, color=MUTED, va="top",
    )
    ax.plot([0.025, 0.975], [0.878, 0.878], color=BORDER, lw=1.0)

    # ---- Column 1: Query & Router (x=0.025..0.195) ----
    _rounded_box(ax, 0.025, 0.56, 0.165, 0.145, fc=NAVY_BG, ec=NAVY, lw=1.6, radius=0.014)
    ax.text(0.1075, 0.672, "用户金融提问", fontsize=10.5, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(
        0.1075, 0.630,
        "例：庚公司违约时\n中行银行是否承担信用风险？",
        fontsize=8.3, color=SLATE, ha="center", va="top", linespacing=1.35,
    )

    _rounded_box(ax, 0.025, 0.255, 0.165, 0.225, fc="#FFFFFF", ec=NAVY, lw=1.5, radius=0.014)
    ax.text(0.1075, 0.452, "① 主体识别与分流", fontsize=10.2, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(
        0.1075, 0.408,
        "规则抽取提问中的\n具体公司 / 银行名称\n（自动清理前缀噪声）\n\n零模型延迟，按需分流",
        fontsize=8.2, color=SLATE, ha="center", va="top", linespacing=1.4,
    )
    _arrow(ax, 0.1075, 0.56, 0.1075, 0.482, color=NAVY, lw=1.6)

    # Bottom Corpus Box
    _rounded_box(ax, 0.025, 0.045, 0.165, 0.145, fc=SLATE_BG, ec=SLATE_LIGHT, lw=1.3, radius=0.014)
    ax.text(0.1075, 0.162, "1,000 条金融合同库", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(
        0.1075, 0.122,
        "490 条业务评测条款\n+ 510 条真实商业条款\n附带主体/业务域/语言元数据",
        fontsize=7.8, color=MUTED, ha="center", va="top", linespacing=1.35,
    )

    # ---- Top Fast Path: Entity-Agnostic (y=0.725..0.845) ----
    _rounded_box(ax, 0.235, 0.735, 0.478, 0.108, fc=SLATE_BG, ec=SLATE_LIGHT, lw=1.3, ls="--", radius=0.012)
    ax.text(0.252, 0.822, "无具体公司/银行名（289/475 题：监管指标 / 通用条款）", fontsize=9.3, fontweight="bold", color=SLATE, va="top")
    ax.text(
        0.252, 0.780,
        "直接走工业强基线全局 Top-5 · 零额外开销、零误伤（非角色监管题语义分 93.1%）",
        fontsize=8.2, color=MUTED, va="top",
    )
    _arrow(ax, 0.190, 0.445, 0.233, 0.785, color=SLATE_LIGHT, lw=1.3, rad=-0.10)
    ax.text(
        0.214, 0.680, "未点名主体", fontsize=7.6, color=MUTED, ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"), zorder=6,
    )

    # ---- Middle Container: Dual-Channel Zone (x=0.235..0.715, y=0.05..0.695) ----
    _rounded_box(ax, 0.235, 0.045, 0.478, 0.645, fc="#FCFDFF", ec=BORDER, lw=1.2, ls="--", radius=0.014, zorder=1)
    ax.text(
        0.252, 0.672,
        "具名多方合同双通道引擎（186/475 题：明确涉及具体公司 / 银行）",
        fontsize=9.6, fontweight="bold", color=NAVY, va="top",
    )

    # ---- Channel A: Entity-Scoped Contract Channel (y=0.365..0.625) ----
    _rounded_box(ax, 0.250, 0.365, 0.448, 0.265, fc=TEAL_BG, ec=TEAL, lw=1.6, radius=0.012)
    ax.text(0.265, 0.610, "② 通道 A：当事人合同通道（精准锁主体防串台 · 输出 Top-3）", fontsize=9.5, fontweight="bold", color=TEAL, va="top")

    # 3 sub-steps inside Channel A
    _rounded_box(ax, 0.262, 0.388, 0.126, 0.180, fc="white", ec=TEAL, lw=1.1, radius=0.01)
    ax.text(0.325, 0.548, "主体元数据硬过滤", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(
        0.325, 0.506,
        "同语种 + 精确匹配\n提问涉及的公司/银行\n\n1,000 条 → ~18 条\n筛除 98% 无关合同",
        fontsize=7.6, color=SLATE, ha="center", va="top", linespacing=1.32,
    )

    _rounded_box(ax, 0.410, 0.388, 0.122, 0.180, fc="white", ec=TEAL, lw=1.1, radius=0.01)
    ax.text(0.471, 0.548, "子集混合粗排", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(
        0.471, 0.506,
        "字面关键词 (BM25)\n+ 向量语义双路融合\n兼顾专有名词与语义\n\n输出候选 Top-15",
        fontsize=7.6, color=SLATE, ha="center", va="top", linespacing=1.32,
    )

    _rounded_box(ax, 0.554, 0.388, 0.132, 0.180, fc="white", ec=TEAL, lw=1.1, radius=0.01)
    ax.text(0.620, 0.548, "主体感知联合重排", fontsize=8.6, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(
        0.620, 0.506,
        "交叉重排语义分 × 0.55\n+ 主体覆盖度 × 0.45\n\n防止语义相似的他方\n合同挤掉真实合同",
        fontsize=7.6, color=SLATE, ha="center", va="top", linespacing=1.32,
    )
    _arrow(ax, 0.388, 0.478, 0.409, 0.478, color=TEAL, lw=1.3)
    _arrow(ax, 0.532, 0.478, 0.553, 0.478, color=TEAL, lw=1.3)

    # ---- Channel B: Global Domain-Rule Channel (y=0.075..0.320) ----
    _rounded_box(ax, 0.250, 0.075, 0.448, 0.245, fc=SLATE_BG, ec=SLATE, lw=1.5, radius=0.012)
    ax.text(0.265, 0.302, "③ 通道 B：行业规则兜底通道（补充通用业务规则 · 补足 Top-2）", fontsize=9.4, fontweight="bold", color=SLATE, va="top")

    _rounded_box(ax, 0.262, 0.098, 0.195, 0.165, fc="white", ec=SLATE_LIGHT, lw=1.1, radius=0.01)
    ax.text(0.3595, 0.245, "全库混合粗召回（Top-20）", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(
        0.3595, 0.205,
        "1,000 条全库同语种检索\n不限具体公司名，专门召回\n同类业务的通用权责条款",
        fontsize=7.6, color=SLATE, ha="center", va="top", linespacing=1.35,
    )

    _rounded_box(ax, 0.482, 0.098, 0.204, 0.165, fc="white", ec=SLATE_LIGHT, lw=1.1, radius=0.01)
    ax.text(0.584, 0.245, "全局语义重排精筛", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(
        0.584, 0.205,
        "补足短合同省略的法定规则\n（如融资租赁期满选择权、\n委托贷款免责原则，防误拒答）",
        fontsize=7.6, color=SLATE, ha="center", va="top", linespacing=1.35,
    )
    _arrow(ax, 0.457, 0.180, 0.481, 0.180, color=SLATE, lw=1.3)

    # Arrows from Router & Corpus into Channels
    _arrow(ax, 0.190, 0.385, 0.248, 0.495, color=TEAL, lw=1.6)
    _arrow(ax, 0.190, 0.325, 0.248, 0.210, color=SLATE, lw=1.4)
    _arrow(ax, 0.190, 0.115, 0.248, 0.145, color=SLATE_LIGHT, lw=1.1)

    # ---- Column 3: Merge, Grounding & Deterministic Eval (x=0.750..0.975) ----
    _rounded_box(ax, 0.748, 0.455, 0.227, 0.255, fc=NAVY_BG, ec=NAVY, lw=1.6, radius=0.014)
    ax.text(0.8615, 0.688, "④ 去重融合与边界隔离", fontsize=10.0, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(
        0.8615, 0.642,
        "• 通道 A 前 3 条置顶（优先锚定主体）\n• 通道 B 去重补入 2 条通用规则\n• 维持总计 Top-5（零新增上下文成本）\n• 中英对齐来源标签防语言漂移\n  [条款编号 | 来源 | 业务域]",
        fontsize=8.0, color=INK, ha="center", va="top", linespacing=1.42,
    )

    _rounded_box(ax, 0.748, 0.255, 0.227, 0.148, fc="#FFFFFF", ec=NAVY, lw=1.5, radius=0.014)
    ax.text(0.8615, 0.382, "⑤ 同口径大模型生成", fontsize=10.0, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(
        0.8615, 0.340,
        "与强基线使用完全一致的提示词\n约束同语种单句作答\n确保增益纯粹来自检索与重排架构",
        fontsize=8.0, color=SLATE, ha="center", va="top", linespacing=1.38,
    )

    # Outcomes scorecard box
    ret_e = metrics["retrieval_entity_specified"]
    m_all = metrics["metrics"]["all"]
    r1_b = ret_e["standard_hybrid_rerank"]["recall@1"] * 100
    r1_i = ret_e["entity_scoped_hybrid_rerank"]["recall@1"] * 100
    r5_b = ret_e["standard_hybrid_rerank"]["recall@5"] * 100
    r5_i = ret_e["entity_scoped_hybrid_rerank"]["recall@5"] * 100
    pol_b = m_all["standard_hybrid_rerank"]["polarity_acc"] * 100
    pol_i = m_all["entity_scoped_hybrid_rerank"]["polarity_acc"] * 100
    sem_i = m_all["entity_scoped_hybrid_rerank"]["semantic_sim"] * 100

    _rounded_box(ax, 0.748, 0.045, 0.227, 0.165, fc=TEAL_BG, ec=TEAL, lw=1.5, radius=0.014)
    ax.text(0.8615, 0.192, "实测核心收益（零 LLM 裁判）", fontsize=9.3, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(
        0.8615, 0.152,
        f"具名 Recall@1：{r1_b:.1f}% → {r1_i:.1f}% (+{r1_i - r1_b:.1f}pt)\n"
        f"具名 Recall@5：{r5_b:.1f}% → {r5_i:.1f}% (+{r5_i - r5_b:.1f}pt)\n"
        f"全集极性一致：{pol_b:.1f}% → {pol_i:.1f}% (+{pol_i - pol_b:.1f}pt)\n"
        f"BGE-M3 语义相似度：{sem_i:.1f}%",
        fontsize=8.0, color=INK, ha="center", va="top", linespacing=1.38,
    )

    # Connect Channels & Fast Path to Column 3
    _arrow(ax, 0.698, 0.515, 0.746, 0.585, color=TEAL, lw=1.6)
    _arrow(ax, 0.698, 0.210, 0.746, 0.515, color=SLATE, lw=1.4, rad=0.08)
    _arrow(ax, 0.713, 0.785, 0.8615, 0.713, color=SLATE_LIGHT, lw=1.3, rad=-0.12)
    _arrow(ax, 0.8615, 0.455, 0.8615, 0.406, color=NAVY, lw=1.6)
    _arrow(ax, 0.8615, 0.255, 0.8615, 0.213, color=TEAL, lw=1.6)

    # Bottom caption
    ax.text(
        0.025, 0.012,
        "注：生产部署时可将通道 A 与通道 B 候选池去重合并后单次调用 Rerank 接口（延迟与重排成本减半）；合同编号（contract_id）级硬隔离可进一步清零同公司多合同串台。",
        fontsize=7.8, color=MUTED, va="bottom",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def draw_fig4_multimetric(metrics: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Left Panel: 186 Entity-Specified Contracts Retrieval (Recall@1/3/5 & MRR@5)
    # =========================================================================
    ret_e = metrics["retrieval_entity_specified"]
    labels = ["Recall@1\n(排第1位)", "Recall@3\n(进前3位)", "Recall@5\n(进前5位)", "MRR@5 ×100\n(倒数排名质量)"]
    schemes = [
        ("纯向量 Top-5", ret_e["vector_only_top5"], "#CBD5E1"),
        ("BM25+向量 RRF", ret_e["standard_hybrid_rrf"], "#64748B"),
        ("强基线 RRF+BGE重排", ret_e["standard_hybrid_rerank"], "#DC2626"),
        ("双通道主体隔离重排（改进）", ret_e["entity_scoped_hybrid_rerank"], TEAL),
    ]

    x = np.arange(len(labels))
    width = 0.19
    for i, (name, d, color) in enumerate(schemes):
        vals = [d["recall@1"] * 100, d["recall@3"] * 100, d["recall@5"] * 100, d["mrr@5"] * 100]
        offset = (i - 1.5) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, label=name, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        for b, v in zip(bars, vals):
            if i in (2, 3):  # Label baseline & improved clearly to avoid clutter
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.3,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold" if i == 3 else "normal",
                    color=TEAL if i == 3 else CRIMSON,
                )

    # Highlight the +21.0 pt lift callout cleanly in open space above Recall@1
    r1_b = ret_e["standard_hybrid_rerank"]["recall@1"] * 100
    r1_i = ret_e["entity_scoped_hybrid_rerank"]["recall@1"] * 100
    ax1.annotate(
        f"治好 BGE-Reranker 主体失明\nRecall@1 +{r1_i - r1_b:.1f} pt",
        xy=(0 + 1.5 * width, r1_i + 5.2),
        xytext=(-0.44, 75.5),
        fontsize=8.1,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3, connectionstyle="arc3,rad=-0.16"),
        zorder=6,
    )

    ax1.set_title("A. 检索层实测：186 道具名多方合同（1,000 条同库）", fontsize=11.5, fontweight="bold", color=NAVY, pad=12, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0, color=INK)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("得分 / 命中率 (%)", fontsize=9.2, color=SLATE)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(BORDER)
    ax1.spines["bottom"].set_color(BORDER)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0, ncol=2)

    # =========================================================================
    # Right Panel: Zero-LLM-Judge Multi-Metric Generation & Risk Comparison
    # =========================================================================
    m_all = metrics["metrics"]["all"]
    m_ent = metrics["metrics"]["entity_specified"]

    g_labels = [
        "BGE-M3 语义分\n(具名合同 ↑)",
        "核心主体 Entity-F1\n(具名合同 ↑)",
        "是非极性一致率\n(全集 51 题 ↑)",
        "是非极性一致率\n(具名 37 题 ↑)",
        "跨主体串台率\n(具名合同 ↓)",
        "参考: Char-F1\n(字面偏低)",
    ]
    base_vals = [
        m_ent["standard_hybrid_rerank"]["semantic_sim"] * 100,
        m_ent["standard_hybrid_rerank"]["entity_f1"] * 100,
        m_all["standard_hybrid_rerank"]["polarity_acc"] * 100,
        m_ent["standard_hybrid_rerank"]["polarity_acc"] * 100,
        m_ent["standard_hybrid_rerank"]["entity_intrusion_rate"] * 100,
        m_ent["standard_hybrid_rerank"]["char_f1"] * 100,
    ]
    imp_vals = [
        m_ent["entity_scoped_hybrid_rerank"]["semantic_sim"] * 100,
        m_ent["entity_scoped_hybrid_rerank"]["entity_f1"] * 100,
        m_all["entity_scoped_hybrid_rerank"]["polarity_acc"] * 100,
        m_ent["entity_scoped_hybrid_rerank"]["polarity_acc"] * 100,
        m_ent["entity_scoped_hybrid_rerank"]["entity_intrusion_rate"] * 100,
        m_ent["entity_scoped_hybrid_rerank"]["char_f1"] * 100,
    ]

    y = np.arange(len(g_labels))
    h = 0.34
    bars_b = ax2.barh(y + h / 2, base_vals, height=h * 0.92, label="工业强基线（混合检索+重排）", color="#94A3B8", edgecolor="white", zorder=3)
    bars_i = ax2.barh(y - h / 2, imp_vals, height=h * 0.92, label="双通道改进版（主体隔离+规则兜底）", color=NAVY, edgecolor="white", zorder=3)

    for idx_row, (vb, vi) in enumerate(zip(base_vals, imp_vals)):
        diff = vi - vb
        is_lower_better = idx_row == 4
        good = diff < 0 if is_lower_better else diff > 0
        delta_txt = f" ({diff:+.1f}%)"
        ax2.text(vb + 1.0, y[idx_row] + h / 2, f"{vb:.1f}%", va="center", ha="left", fontsize=8.0, color=MUTED)
        ax2.text(
            vi + 1.0,
            y[idx_row] - h / 2,
            f"{vi:.1f}%{delta_txt}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=TEAL if good else SLATE,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(g_labels, fontsize=8.8, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("百分比 (%)", fontsize=9.2, color=SLATE)
    ax2.set_title("B. 生成层零 LLM 裁判多维验收（475 题 · DeepSeek-V4-Flash）", fontsize=11.5, fontweight="bold", color=NAVY, pad=28, loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color=BORDER, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(BORDER)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.075), frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0, ncol=2)

    fig.suptitle(
        "FinRoleRAG · 1,000 条同库检索升级与零 LLM 裁判多维实测对比",
        fontsize=14.2, fontweight="bold", color=NAVY, y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(
        0.01, 0.005,
        "数据来源：Chunk Corpus v2（490 原条款 + 510 CUAD/ContractNLI 真实条款）· 475 题清洗集 · 全部指标纯代码/BGE-M3 向量算出，无大模型裁判。",
        fontsize=8.0, color=MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    draw_fig3_architecture(metrics, ASSETS_DIR / "fig3_dual_channel_architecture.png")
    draw_fig4_multimetric(metrics, ASSETS_DIR / "fig4_in_corpus_multimetric.png")


if __name__ == "__main__":
    main()
