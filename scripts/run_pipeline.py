"""FinRoleRAG 统一实验编排入口.

将 diagnose / eval / ablation 阶段统一转发至 `scripts/run_eval.py`，
支持闭卷（closed-book，默认）与开卷（open-book）评测设定、实验追踪与断点续跑。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.tracking.tracker import ExperimentTracker, configure_utf8_output


def run_step(label: str, command: list[str]) -> None:
    print(f"\n{'=' * 72}")
    print(label)
    print(" ".join(command))
    print(f"{'=' * 72}")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def build_eval_command(
    setting: str,
    methods: str,
    dataset: str,
    max_questions: int | None,
    model: str,
    concurrency: int,
    output_dir: str | None,
    run_dir: str | None,
    run_name: str | None,
    resume: bool,
) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_eval.py"),
        "--setting",
        setting,
        "--methods",
        methods,
        "--dataset",
        dataset,
        "--preferred-model",
        model,
        "--concurrency",
        str(concurrency),
    ]
    if max_questions is not None:
        command.extend(["--max-questions", str(max_questions)])
    if output_dir:
        command.extend(["--output-dir", output_dir])
    if run_dir:
        command.extend(["--run-dir", run_dir])
    if run_name:
        command.extend(["--run-name", run_name])
    if resume:
        command.append("--resume")
    return command


def main() -> None:
    configure_utf8_output()
    parser = argparse.ArgumentParser(
        description="FinRoleRAG 统一实验入口：支持闭卷/开卷基线对比与消融评测。"
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    for stage_name, help_text, default_methods in (
        ("diagnose", "运行基线诊断对比 (naive / standard / hypergraphrag)", "baselines"),
        ("eval", "运行主评测实验 (支持单方法 / baselines / all)", "all"),
        ("ablation", "运行结构组件消融实验", "ablation"),
    ):
        sub = subparsers.add_parser(stage_name, help=help_text)
        sub.add_argument("--setting", default="closed-book", choices=["closed-book", "open-book"])
        sub.add_argument("--dataset", default="all", choices=["cuad", "fr2kg", "omnieval", "selfbuilt", "all"])
        sub.add_argument("--methods", default=default_methods, help="方法名或 preset (baselines / ablation / all)")
        sub.add_argument("--max-questions", type=int, default=None)
        sub.add_argument("--model", default="deepseek-v4-pro")
        sub.add_argument("--concurrency", type=int, default=10)
        sub.add_argument("--output-dir", default=None)
        sub.add_argument("--run-dir", default=None)
        sub.add_argument("--run-name", default=None)
        sub.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    tracker = ExperimentTracker.create(
        PROJECT_ROOT,
        stage=f"{args.stage}_{args.setting}",
        dataset=args.dataset,
        method_tag=args.methods,
        model=args.model,
        run_name=args.run_name,
        run_dir=args.run_dir,
        command=sys.argv,
        extra_config={"entrypoint": "run_pipeline.py", "setting": args.setting},
    )
    resolved_output_dir = args.output_dir or str(tracker.artifacts_dir)

    cmd = build_eval_command(
        setting=args.setting,
        methods=args.methods,
        dataset=args.dataset,
        max_questions=args.max_questions,
        model=args.model,
        concurrency=args.concurrency,
        output_dir=resolved_output_dir,
        run_dir=str(tracker.run_dir),
        run_name=args.run_name,
        resume=args.resume,
    )
    run_step(f"[{args.stage} | {args.setting}] methods={args.methods} model={args.model}", cmd)


if __name__ == "__main__":
    main()
