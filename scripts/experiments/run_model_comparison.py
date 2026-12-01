"""
模型对比测试脚本
从每个数据集抽样少量问题，用不同模型回答，计算 F1 对比

用法:
    python scripts/run_model_comparison.py --models p7_glm51 p7_qwen35 p7_gemma4 --samples 5
    python scripts/run_model_comparison.py --quick   # 仅连通性测试
"""

import os
import sys
import json
import asyncio
import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict

from finrolerag.tracking.bootstrap import resolve_project_root

project_root = str(resolve_project_root(__file__, levels_up=2))

from finrolerag.config import ALL_CHAT_MODELS, P7_CHAT_MODELS, YY_CHAT_MODELS, get_llm_config
from finrolerag.tracking.tracker import ExperimentTracker, configure_utf8_output
from finrolerag.eval.char_f1 import compute_f1, compute_recall, compute_precision
from finrolerag.utils import load_dataset


# ============================================================
# 连通性测试
# ============================================================

async def test_model_connectivity(model_name: str) -> Dict:
    """测试单个模型的连通性"""
    cfg = get_llm_config(model_name)
    import httpx

    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Hi, reply with OK"}],
        "temperature": 0.1,
        "stream": False,
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{cfg['base_url']}/chat/completions",
                headers=headers,
                json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return {"model": model_name, "ok": bool(content.strip()), "response": content[:80], "error": None}
    except Exception as e:
        return {"model": model_name, "ok": False, "response": "", "error": str(e)[:120]}


async def quick_connectivity_test():
    """快速连通性测试: 逐一测试所有模型"""
    print("=" * 70)
    print("模型连通性测试")
    print("=" * 70)

    for model_name, desc in ALL_CHAT_MODELS.items():
        print(f"\n  Testing {model_name} ({desc})...")
        result = await test_model_connectivity(model_name)
        if result["ok"]:
            print(f"    OK  -> {result['response']}")
        else:
            print(f"    FAIL -> {result['error']}")

    print("\n" + "=" * 70)


# ============================================================
# 评测 Prompt
# ============================================================

NAIVE_QA_PROMPT = """Answer the following question based on the context.

Context: {context}

Question: {question}

Answer in ONE concise sentence (20-50 words). Start directly with the answer.

Answer:"""


# ============================================================
# LLM 调用 (仅非流式, 最稳定)
# ============================================================

async def call_llm_safe(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.2
) -> str:
    """
    非流式调用 — 对所有模型最稳定
    p7_qwen35 等模型在流式模式下容易断连, 统一用非流式
    """
    import httpx

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("choices", [{}])[0].get("message", {}).get("content", "")


async def call_with_retry(
    prompt: str,
    model_name: str,
    temperature: float = 0.2,
    max_retries: int = 3,
) -> str:
    """带重试的非流式调用"""
    cfg = get_llm_config(model_name)

    for attempt in range(max_retries):
        try:
            content = await call_llm_safe(
                cfg["base_url"], cfg["api_key"], model_name,
                prompt, temperature
            )
            if content and content.strip():
                return content
            print(f"    [WARN] {model_name} empty response, retry {attempt+1}/{max_retries}")
        except Exception as e:
            print(f"    [RETRY] {model_name} attempt {attempt+1}: {str(e)[:80]}")

        if attempt < max_retries - 1:
            wait = 2.0 * (2 ** attempt)
            await asyncio.sleep(wait)

    raise RuntimeError(f"Model {model_name} failed after {max_retries} attempts")


# ============================================================
# 评测核心
# ============================================================

async def evaluate_one_question(
    question_data: Dict,
    model_name: str,
) -> Dict:
    """用指定模型回答单个问题 (不使用 semaphore, 由外层顺序控制)"""
    q = question_data["question"]
    ctx = question_data.get("context", "")
    golden = question_data.get("golden_answer", "")
    q_id = question_data.get("id", "")

    prompt = NAIVE_QA_PROMPT.format(context=ctx, question=q)

    start_time = time.time()
    try:
        answer = await call_with_retry(prompt, model_name, temperature=0.2)
        elapsed = time.time() - start_time
        success = True
    except Exception as e:
        answer = f"[ERROR: {e}]"
        elapsed = time.time() - start_time
        success = False

    f1 = compute_f1(answer, golden) if success else 0.0
    recall = compute_recall(answer, golden) if success else 0.0
    precision = compute_precision(answer, golden) if success else 0.0

    return {
        "id": q_id,
        "model": model_name,
        "question": q,
        "golden_answer": golden,
        "model_answer": answer[:200],
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "elapsed_sec": round(elapsed, 2),
        "success": success,
        "role_sensitive": question_data.get("hidden_labels", {}).get("role_sensitive", False),
        "source": question_data.get("_source_dataset", "unknown"),
    }


async def run_comparison(
    models: List[str],
    samples_per_dataset: int = 5,
    max_concurrent: int = 2,
    datasets: List[str] = None,
) -> Dict:
    """
    运行模型对比
    使用信号量控制并发, 避免连接断开
    """
    if datasets is None:
        datasets = ["selfbuilt", "cuad", "fr2kg"]

    data_dir = os.path.join(project_root, "data", "mini_finrole_eval")
    sem = asyncio.Semaphore(max_concurrent)

    # 加载并抽样
    all_questions = []
    for ds_name in datasets:
        qs = load_dataset(ds_name, data_dir)
        for q in qs:
            q["_source_dataset"] = ds_name
        sampled = qs[:samples_per_dataset]
        all_questions.extend(sampled)
        print(f"  {ds_name}: {len(sampled)}/{len(qs)} questions sampled")

    total = len(all_questions) * len(models)
    print(f"\n  Total test pairs: {len(all_questions)} questions x {len(models)} models = {total}")

    # 对每个模型逐一运行 (模型间顺序, 问题间并发)
    results = []
    for model_name in models:
        if model_name not in ALL_CHAT_MODELS:
            print(f"  [SKIP] Unknown model: {model_name}")
            continue

        print(f"\n  Testing model: {model_name} ({ALL_CHAT_MODELS[model_name]})")

        async def eval_one(q):
            async with sem:
                return await evaluate_one_question(q, model_name)

        tasks = [eval_one(q) for q in all_questions]
        model_results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理异常
        clean_results = []
        for r in model_results:
            if isinstance(r, Exception):
                clean_results.append({
                    "id": "?", "model": model_name, "question": "",
                    "golden_answer": "", "model_answer": f"[EXCEPTION: {r}]",
                    "f1": 0, "recall": 0, "precision": 0,
                    "elapsed_sec": 0, "success": False,
                    "role_sensitive": False, "source": "unknown"
                })
            else:
                clean_results.append(r)
        results.extend(clean_results)

        # 打印即时汇总
        successful = [r for r in clean_results if r["success"]]
        if successful:
            avg_f1 = sum(r["f1"] for r in successful) / len(successful)
            avg_time = sum(r["elapsed_sec"] for r in successful) / len(successful)
            print(f"    -> Avg F1: {avg_f1:.4f}, Avg Time: {avg_time:.2f}s, Success: {len(successful)}/{len(clean_results)}")
        else:
            print(f"    -> ALL FAILED!")

    return {"results": results, "timestamp": datetime.now().isoformat()}


def print_report(comparison_data: Dict):
    """打印对比报告"""
    results = comparison_data["results"]

    print("\n" + "=" * 80)
    print("模型对比报告")
    print("=" * 80)

    # 按模型分组
    model_stats = {}
    for r in results:
        m = r["model"]
        if m not in model_stats:
            model_stats[m] = {"f1_list": [], "recall_list": [], "prec_list": [], "time_list": [], "success": 0, "total": 0}
        model_stats[m]["total"] += 1
        if r["success"]:
            model_stats[m]["success"] += 1
            model_stats[m]["f1_list"].append(r["f1"])
            model_stats[m]["recall_list"].append(r["recall"])
            model_stats[m]["prec_list"].append(r["precision"])
            model_stats[m]["time_list"].append(r["elapsed_sec"])

    # 按角色敏感分组
    role_stats = {}
    for r in results:
        m = r["model"]
        key = (m, r["role_sensitive"])
        if key not in role_stats:
            role_stats[key] = {"f1_list": [], "success": 0}
        if r["success"]:
            role_stats[key]["success"] += 1
            role_stats[key]["f1_list"].append(r["f1"])

    # 总体对比表
    print(f"\n{'Model':<15} {'F1':>8} {'Recall':>8} {'Precision':>10} {'AvgTime':>8} {'Success':>8}")
    print("-" * 65)

    sorted_models = sorted(model_stats.keys(),
                           key=lambda m: -sum(model_stats[m]["f1_list"]) / max(1, len(model_stats[m]["f1_list"])))

    for m in sorted_models:
        s = model_stats[m]
        n = max(1, len(s["f1_list"]))
        avg_f1 = sum(s["f1_list"]) / n
        avg_recall = sum(s["recall_list"]) / n
        avg_prec = sum(s["prec_list"]) / n
        avg_time = sum(s["time_list"]) / max(1, len(s["time_list"]))
        print(f"{m:<15} {avg_f1:>8.4f} {avg_recall:>8.4f} {avg_prec:>10.4f} {avg_time:>7.2f}s {s['success']:>3}/{s['total']}")

    # 角色敏感 vs 非角色敏感
    print(f"\n{'Model':<15} {'RoleF1':>10} {'NonRoleF1':>12}")
    print("-" * 40)
    for m in sorted_models:
        role_f1s = role_stats.get((m, True), {}).get("f1_list", [])
        nonrole_f1s = role_stats.get((m, False), {}).get("f1_list", [])
        role_avg = sum(role_f1s) / max(1, len(role_f1s)) if role_f1s else 0
        nonrole_avg = sum(nonrole_f1s) / max(1, len(nonrole_f1s)) if nonrole_f1s else 0
        print(f"{m:<15} {role_avg:>10.4f} {nonrole_avg:>12.4f}")

    # 按数据集分组
    print(f"\n{'Model':<15} {'selfbuilt':>12} {'cuad':>8} {'fr2kg':>8}")
    print("-" * 48)
    ds_stats = {}
    for r in results:
        m = r["model"]
        ds = r["source"]
        key = (m, ds)
        if key not in ds_stats:
            ds_stats[key] = {"f1_list": []}
        if r["success"]:
            ds_stats[key]["f1_list"].append(r["f1"])

    for m in sorted_models:
        sb_f1s = ds_stats.get((m, "selfbuilt"), {}).get("f1_list", [])
        cu_f1s = ds_stats.get((m, "cuad"), {}).get("f1_list", [])
        fr_f1s = ds_stats.get((m, "fr2kg"), {}).get("f1_list", [])
        sb = sum(sb_f1s) / max(1, len(sb_f1s)) if sb_f1s else 0
        cu = sum(cu_f1s) / max(1, len(cu_f1s)) if cu_f1s else 0
        fr = sum(fr_f1s) / max(1, len(fr_f1s)) if fr_f1s else 0
        print(f"{m:<15} {sb:>12.4f} {cu:>8.4f} {fr:>8.4f}")

    print("\n" + "=" * 80)
    print("推荐: 选择 RoleF1 和总F1 综合最优的模型用于后续实验")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="模型对比测试")
    parser.add_argument(
        "--models", nargs="+",
        default=["p7_glm51", "p7_qwen35", "p7_gemma4"],
        help="要对比的模型列表"
    )
    parser.add_argument("--samples", type=int, default=5, help="每个数据集抽样数")
    parser.add_argument("--concurrency", type=int, default=2, help="最大并发请求数")
    parser.add_argument("--datasets", nargs="+", default=["selfbuilt", "cuad", "fr2kg"])
    parser.add_argument("--output", type=str, default=None, help="结果保存路径")
    parser.add_argument("--quick", action="store_true", help="仅运行连通性测试")
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    configure_utf8_output()
    tracker = ExperimentTracker.create(
        project_root,
        stage="model_comparison",
        dataset="_".join(args.datasets),
        method_tag="naive_prompt_model_sweep",
        model="multi_model",
        run_name=args.run_name,
        run_dir=args.run_dir,
        command=sys.argv,
        extra_config={
            "script": "scripts/run_model_comparison.py",
            "models": args.models,
            "samples_per_dataset": args.samples,
            "concurrency": args.concurrency,
            "quick": args.quick,
        },
    )
    if args.output is None:
        args.output = str(tracker.artifact_path("results_model_comparison.json"))

    # 快速连通性测试
    if args.quick:
        asyncio.run(quick_connectivity_test())
        tracker.finalize("completed", {"mode": "quick_connectivity_test"})
        return

    if args.resume and os.path.exists(args.output):
        print(f"\n✓ 检测到现有结果，跳过重跑: {args.output}")
        tracker.save_checkpoint("resume_skipped_existing_artifact", {"output_path": args.output})
        tracker.finalize("completed", {"output_path": args.output, "skipped": True})
        return

    print("=" * 80)
    print("FinRoleRAG 模型对比测试")
    print(f"Models: {args.models}")
    print(f"Samples/dataset: {args.samples}")
    print(f"Datasets: {args.datasets}")
    print("=" * 80)

    # 先做连通性测试
    print("\n[Pre-check] 测试模型连通性...")
    available_models = []
    for model_name in args.models:
        if model_name not in ALL_CHAT_MODELS:
            print(f"  [SKIP] Unknown model: {model_name}")
            continue
        result = asyncio.run(test_model_connectivity(model_name))
        if result["ok"]:
            print(f"  OK   {model_name}")
            available_models.append(model_name)
        else:
            print(f"  FAIL {model_name}: {result['error']}")
    print(f"\n  可用模型: {available_models}")

    if not available_models:
        print("  没有可用模型, 退出")
        tracker.finalize("failed", {"reason": "no_available_models"})
        return
    tracker.save_checkpoint("connectivity_checked", {"available_models": available_models})

    comparison_data = asyncio.run(run_comparison(
        models=available_models,
        samples_per_dataset=args.samples,
        max_concurrent=args.concurrency,
        datasets=args.datasets,
    ))
    tracker.save_checkpoint(
        "comparison_completed",
        {
            "available_models": available_models,
            "result_rows": len(comparison_data.get("results", [])),
        },
    )

    # 打印报告
    print_report(comparison_data)

    # 保存结果
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {args.output}")
    tracker.finalize(
        "completed",
        {
            "output_path": args.output,
            "available_models": available_models,
            "result_rows": len(comparison_data.get("results", [])),
        },
    )


if __name__ == "__main__":
    main()
