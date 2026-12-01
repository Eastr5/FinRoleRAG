"""Phase4 闭卷结果: 完整主表 + paired bootstrap 显著性检验.

零 LLM 调用, 纯离线分析已落盘的逐题结果。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

RESULT_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    "results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro"
N_BOOT = 2000
RNG = np.random.default_rng(20260613)


def load_per_q() -> dict[str, dict[str, float]]:
    """{method: {qid: f1}}"""
    out: dict[str, dict[str, float]] = {}
    for f in glob.glob(os.path.join(RESULT_DIR, "results_phase4_*.json")):
        m = os.path.basename(f).replace("results_phase4_", "").replace(".json", "")
        r = json.load(open(f, encoding="utf-8"))
        per = {}
        for x in r.get("results", []):
            qid = x.get("id")
            sc = x.get("scores") or {}
            if qid is not None and "f1" in sc:
                per[qid] = sc["f1"]
        out[m] = per
    return out


def paired_bootstrap(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, float, float]:
    """返回 (mean_diff a-b, ci_low, ci_high, p_two_sided)。配对: 共同 qid。"""
    common = sorted(set(a) & set(b))
    da = np.array([a[q] for q in common])
    db = np.array([b[q] for q in common])
    diff = da - db
    n = len(diff)
    boots = np.array([diff[RNG.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    obs = diff.mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # 双侧 p: bootstrap 分布越过 0 的比例 ×2
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return obs, lo, hi, min(p, 1.0)


def main() -> None:
    data = load_per_q()
    # 完整主表 (均值)
    table = []
    for m, per in data.items():
        vals = np.array(list(per.values()))
        table.append((m, vals.mean(), len(vals)))
    table.sort(key=lambda x: -x[1])
    print(f"=== 完整主表 ({len(table)} 方法, {RESULT_DIR}) ===")
    print(f"{'method':<26}{'F1':>8}{'n':>6}")
    for m, f1, n in table:
        print(f"{m:<26}{f1:>8.4f}{n:>6}")

    print(f"\n=== Paired bootstrap ({N_BOOT} 重采样, 95% CI) ===")
    print("正=前者更高; CI 不含 0 => 显著(p<0.05)\n")
    pairs = [
        ("ours_static_role", "naive"),
        ("ours_static_role", "ours"),
        ("ours_static_role", "hypergraphrag"),
        ("ours_no_role", "ours"),
        ("ours", "naive"),
        ("hypergraphrag", "naive"),
        ("ours_routed", "ours"),
        ("ours_static_role", "ours_no_role"),
        ("ours_static_role", "ours_routed"),
    ]
    print(f"{'对比 (A vs B)':<40}{'ΔF1':>9}{'95%CI':>20}{'p':>8}  判定")
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        obs, lo, hi, p = paired_bootstrap(data[a], data[b])
        sig = "显著" if (lo > 0 or hi < 0) else "不显著(噪声)"
        print(f"{a+' vs '+b:<40}{obs:>+9.4f}  [{lo:+.4f},{hi:+.4f}]{p:>8.3f}  {sig}")


if __name__ == "__main__":
    main()
