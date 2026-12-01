"""零 API 成本离线复现与验货脚本.

直接读取仓库内已落盘的数据集、Phase 4 闭卷逐题结果与跨模型方向判定标签，
离线重算全部核心指标并展示真实金融角色混淆案例，无需配置任何 LLM API Key。

用法:
    python scripts/demo_offline_report.py
    python scripts/demo_offline_report.py --no-cases
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finrolerag.tracking.tracker import configure_utf8_output

PHASE4_DIR = ROOT / "results" / "phase4_closedbook"
PRIMARY_RUN = PHASE4_DIR / "2026-06-13_541_all_deepseek_v4pro"
VAL_DIR = PHASE4_DIR / "validation"
XFAM_DIR = VAL_DIR / "xfam_labels"


def count_dataset(folder: Path) -> tuple[int, dict[str, int]]:
    per_file: dict[str, int] = {}
    total = 0
    for p in sorted(folder.glob("*.json")):
        if "schema" in p.name:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            key = p.name.split("_")[0]
            per_file[key] = len(data)
            total += len(data)
    return total, per_file


def cohen_kappa_binary(labels_a: dict[str, str], labels_b: dict[str, str], positive: str = "confused") -> tuple[float, float, int]:
    common = sorted(set(labels_a) & set(labels_b))
    n = len(common)
    a = [1 if labels_a[q] == positive else 0 for q in common]
    b = [1 if labels_b[q] == positive else 0 for q in common]
    tp = sum(x == 1 and y == 1 for x, y in zip(a, b))
    tn = sum(x == 0 and y == 0 for x, y in zip(a, b))
    fp = sum(x == 1 and y == 0 for x, y in zip(a, b))
    fn = sum(x == 0 and y == 1 for x, y in zip(a, b))
    po = (tp + tn) / n
    pa1 = (tp + fp) / n
    pb1 = (tp + fn) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    kappa = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else 0.0
    return po, kappa, n


def paired_bootstrap(
    a: dict[str, float],
    b: dict[str, float],
    n_boot: int = 2000,
    seed: int = 20260613,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    common = sorted(set(a) & set(b))
    diff = np.array([a[q] - b[q] for q in common])
    n = len(diff)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    obs = float(diff.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
    return obs, float(lo), float(hi), p


def print_dataset_summary() -> set[str]:
    print("=" * 74)
    print("1. 数据集与角色超图资产核验")
    print("=" * 74)
    n_enh, d_enh = count_dataset(ROOT / "data" / "mini_finrole_eval_enhanced")
    n_cln, d_cln = count_dataset(ROOT / "data" / "mini_finrole_eval_cleaned")
    he = json.loads((ROOT / "data" / "role_hyperedges" / "role_hyperedges.json").read_text(encoding="utf-8"))
    rg = json.loads((ROOT / "data" / "role_hyperedges" / "role_graph.json").read_text(encoding="utf-8"))
    print(f"  全量闭卷评测集 (enhanced): {n_enh} 题  {d_enh}")
    print(f"  审计净化数据集 (cleaned) : {n_cln} 题  {d_cln}  (剔除 {n_enh - n_cln} 题角色错 golden)")
    print(f"  预构建角色超边 / 角色图  : {len(he.get('hyperedges', []))} 条超边, {len(rg.get('nodes', []))} 个节点")

    cleaned_ids: set[str] = set()
    for p in (ROOT / "data" / "mini_finrole_eval_cleaned").glob("*.json"):
        for item in json.loads(p.read_text(encoding="utf-8")):
            cleaned_ids.add(item["id"])
    return cleaned_ids


def print_closedbook_significance() -> dict[str, dict[str, dict]]:
    print("\n" + "=" * 74)
    print("2. 闭卷主实验 (DeepSeek-V4-pro, 541 题 x 14 方法) 与 Paired Bootstrap")
    print("=" * 74)
    per_q_f1: dict[str, dict[str, float]] = {}
    full_records: dict[str, dict[str, dict]] = {}
    for fp in sorted(glob.glob(str(PRIMARY_RUN / "results_phase4_*.json"))):
        method = Path(fp).name.replace("results_phase4_", "").replace(".json", "")
        payload = json.loads(Path(fp).read_text(encoding="utf-8"))
        recs = payload.get("results", [])
        per_q_f1[method] = {r["id"]: r["scores"]["f1"] for r in recs if "scores" in r and "f1" in r["scores"]}
        full_records[method] = {r["id"]: r for r in recs}

    ranked = []
    for m, vals in per_q_f1.items():
        recs = full_records[m].values()
        r_vals = [r["scores"]["f1"] for r in recs if (r.get("hidden_labels") or {}).get("role_sensitive")]
        nr_vals = [r["scores"]["f1"] for r in recs if not (r.get("hidden_labels") or {}).get("role_sensitive")]
        ranked.append((m, float(np.mean(list(vals.values()))), float(np.mean(r_vals)), float(np.mean(nr_vals)), len(vals)))
    ranked.sort(key=lambda x: -x[1])
    print(f"  {'Rank':<5}{'Method':<26}{'Overall':>9}{'Role(491)':>11}{'NonRole(50)':>13}{'N':>6}")
    print("  " + "-" * 64)
    for idx, (m, f1, rf1, nrf1, n) in enumerate(ranked, 1):
        print(f"  {idx:<5}{m:<26}{f1:>9.4f}{rf1:>11.4f}{nrf1:>13.4f}{n:>6}")

    print("\n  Paired Bootstrap 关键对照 (2000 次重采样, 95% CI):")
    pairs = [
        ("ours_static_role", "naive"),
        ("ours_static_role", "hypergraphrag"),
        ("ours_static_role", "ours"),
        ("ours_routed", "ours"),
        ("ours", "naive"),
        ("hypergraphrag", "naive"),
    ]
    print(f"  {'A vs B':<36}{'Delta F1':>10}{'95% CI':>20}{'p':>8}  结论")
    print("  " + "-" * 80)
    for a, b in pairs:
        obs, lo, hi, p = paired_bootstrap(per_q_f1[a], per_q_f1[b])
        verdict = "显著 (p<0.05)" if (lo > 0 or hi < 0) else "不显著"
        print(f"  {a + ' vs ' + b:<36}{obs:>+10.4f}  [{lo:+.4f}, {hi:+.4f}]{p:>8.3f}  {verdict}")
    return full_records


def print_cross_family_confusion(cleaned_ids: set[str]) -> None:
    print("\n" + "=" * 74)
    print("3. 跨三模型家族方向混淆率 (Context-grounded Direction Judge)")
    print("=" * 74)
    methods = ["naive", "ours_static_role", "ours", "ours_directional", "hypergraphrag"]
    families = ["deepseek", "qwen", "gemma"]

    header = f"  {'Method':<20}" + "".join(f"{fam.upper() + ' (全/净)':>18}" for fam in families)
    print(header)
    print("  " + "-" * 74)
    for m in methods:
        row = f"  {m:<20}"
        for fam in families:
            p = XFAM_DIR / f"{fam}_{m}.json"
            labels = json.loads(p.read_text(encoding="utf-8"))
            all_n = len(labels)
            all_c = sum(v == "confused" for v in labels.values())
            cln_vals = [v for qid, v in labels.items() if qid in cleaned_ids]
            cln_n = len(cln_vals)
            cln_c = sum(v == "confused" for v in cln_vals)
            cell = f"{100 * all_c / all_n:.1f}% / {100 * cln_c / cln_n:.1f}%"
            row += f"{cell:>18}"
        print(row)

    ds_j = json.loads((VAL_DIR / "judge_labels_deepseek-v4-pro.json").read_text(encoding="utf-8"))
    qw_j = json.loads((VAL_DIR / "judge_labels_qwen-plus.json").read_text(encoding="utf-8"))
    po, kappa, n = cohen_kappa_binary(ds_j, qw_j)
    print(f"\n  跨模型 Judge 一致性 (DeepSeek vs Qwen, n={n}, confused 二分类):")
    print(f"  一致率 = {100 * po:.1f}%, Cohen's kappa = {kappa:.2f} (Substantial)")

    gs = json.loads((VAL_DIR / "golden_screen.json").read_text(encoding="utf-8"))
    verdicts = Counter(item.get("verdict", "unknown") for item in gs)
    print(f"  Golden 自动数据审计 (n={len(gs)}): {dict(verdicts)}")


def print_case_studies(full_records: dict[str, dict[str, dict]]) -> None:
    print("\n" + "=" * 74)
    print("4. 真实金融场景案例对照 (节选自 2026-06-13_541_all_deepseek_v4pro)")
    print("=" * 74)
    cases = [
        (
            "fr2kg_banking_cn012",
            "信用证独立付款 — 图检索张冠李戴 + char-F1 对方向失明",
            ["ours_static_role", "hypergraphrag"],
        ),
        (
            "fr2kg_guarantee_cn016",
            "保证代偿追偿 — HyperGraphRAG 跨合同主体串台",
            ["ours_static_role", "hypergraphrag"],
        ),
        (
            "omnieval_multihop_011",
            "保险偿付能力指标 — Over-roleification（非角色题被强套债务模板）",
            ["ours_routed", "ours"],
        ),
    ]
    for qid, title, methods in cases:
        sample = full_records[methods[0]][qid]
        print(f"\n[{qid}] {title}")
        print(f"  问题  : {sample['question']}")
        print(f"  背景  : {sample['context']}")
        print(f"  参考  : {sample['golden_answer']}")
        for m in methods:
            r = full_records[m][qid]
            print(f"  {m:<16} (F1={r['scores']['f1']:.3f}): {r['answer']}")


def main() -> None:
    configure_utf8_output()
    parser = argparse.ArgumentParser(description="FinRoleRAG 零成本离线复现报告")
    parser.add_argument("--no-cases", action="store_true", help="跳过案例打印，仅输出数值核验表")
    args = parser.parse_args()

    cleaned_ids = print_dataset_summary()
    full_records = print_closedbook_significance()
    print_cross_family_confusion(cleaned_ids)
    if not args.no_cases:
        print_case_studies(full_records)
    print("\n[OK] 全部核心指标已从仓库内落盘结果离线复算完成。")


if __name__ == "__main__":
    main()
