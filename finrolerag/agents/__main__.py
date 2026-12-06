"""CLI 入口: python -m finrolerag.agents [--mode MODE | --apply] [args]

三种模式 (与源 extension_agent/run_agent.py 行为一致):
    check        — 只跑 verify + diversity_check (零 LLM 成本, 推荐)
    enhance_dry  — + llm_enhance dry_run (生成 prompt 不调 LLM)
    enhance_apply — + llm_enhance apply (实际改写, 会消耗 API 配额)
"""
from __future__ import annotations

import argparse
import json
import time

from finrolerag.agents import list_agents
from finrolerag.agents.pipeline import run_apply, run_check, run_dry
from finrolerag.config.paths import load_env


def main() -> int:
    parser = argparse.ArgumentParser(
        description="扩题 Agent — 质量验证 / 多样性检查 / LLM 增强",
    )
    parser.add_argument(
        "--mode", choices=["check", "enhance_dry", "enhance_apply"],
        help="check=只跑验证（默认）, enhance_dry=干跑 LLM, enhance_apply=实际调 LLM",
    )
    parser.add_argument("--input-dir", default="data/mini_finrole_eval")
    parser.add_argument("--output-dir", default="data/mini_finrole_eval_enhanced")
    parser.add_argument("--quality-report", default="results/runs/agent_reports/quality_report.json")
    parser.add_argument("--diversity-report", default="results/runs/agent_reports/diversity_report.json")
    parser.add_argument("--enhance-dry-report", default="results/runs/agent_reports/enhance_dry_report.json")
    parser.add_argument("--enhance-apply-report", default="results/runs/agent_reports/enhance_apply_report.json")
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--apply", action="store_true",
                        help="enhance_apply 模式下实际调 LLM (与 --mode enhance_apply 等价)")
    args = parser.parse_args()
    if args.apply and args.mode not in (None, "enhance_apply"):
        parser.error("--apply 与 --mode check / enhance_dry 不能同时使用")
    args.mode = args.mode or ("enhance_apply" if args.apply else "check")

    print("=" * 60)
    print("finrolerag.agents v0.1.0")
    print(f"  registered agents: {list_agents()}")
    print(f"  mode:    {args.mode}")
    print(f"  input:   {args.input_dir}")
    print(f"  max_q:   {args.max_candidates}")
    print("=" * 60)

    payload = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "quality_report": args.quality_report,
        "diversity_report": args.diversity_report,
        "enhance_report": (
            args.enhance_apply_report if args.mode == "enhance_apply" else args.enhance_dry_report
        ),
        "max_candidates": args.max_candidates,
        "concurrency": args.concurrency,
        "model": args.model,
        "apply": args.apply or args.mode == "enhance_apply",
    }

    t0 = time.time()
    if args.mode == "check":
        result = run_check(payload)
    elif args.mode == "enhance_dry":
        result = run_dry(payload)
    else:
        load_env()
        result = run_apply(payload)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s, status={result.get('status')}")
    check = result.get("check", result)
    stage = result.get("enhance") or check.get("verify", check)
    if check.get("diversity", {}).get("status") == "failed":
        stage = check["diversity"]
    print(f"Summary: {json.dumps(stage.get('summary', stage.get('error')), ensure_ascii=False)}")
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
