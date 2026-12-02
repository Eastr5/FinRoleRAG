from __future__ import annotations

"""
统一评测入口 (合并 phase1/phase2/phase3/phase4/benchmark_v1 五个旧入口).

设计:
- 全部走 finrolerag.methods 注册表 (run_method) + finrolerag.eval 评分器.
- --setting open-book | closed-book 区分两种检索协议:
    open-book  : Phase 3 行为. 向量库 = 全部唯一 context, 检索注入本题 context.
    closed-book: Phase 4 行为. 构建共享语料库 (context 去重 -> source qids),
                 检索时排除本题 context (exclude_question_id),
                 答题不注入本题 gold context (closed_book=True),
                 naive 退化为无检索盲答.
- --methods 支持 preset (all/baselines/ablation) 或单方法名 (resolve_method_set).

旧入口 -> 新命令对照见模块末尾 EQUIVALENCE 注释.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from finrolerag.config.paths import load_env
from finrolerag.eval import get_scorer
from finrolerag.methods import list_methods, resolve_method_set
from finrolerag.methods.ours.retrieval import (
    RoleAwareRetriever,
    load_all_datasets,
    load_dataset,
    load_graph,
    load_hyperedges,
)
from finrolerag.pipeline import (
    SimpleVectorStore,
    post_process_answer,
    run_method,
)
from finrolerag.tracking.bootstrap import resolve_project_root
from finrolerag.tracking.tracker import ExperimentTracker, configure_utf8_output

PROJECT_ROOT = str(resolve_project_root(__file__, levels_up=1))

# 加载 .env (DASHSCOPE_API_KEY / LLM_BASE_URL 等)
load_env()


# ============================================================
# 共享语料库 (闭卷协议)
# ============================================================

def _build_shared_corpus(questions: list[dict[str, Any]]) -> dict[str, list[str]]:
    """构建共享语料库: context -> [source_question_ids]. 相同 context 合并来源 ID."""
    context_to_ids: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        ctx = q.get("context", "")
        qid = q.get("id", "")
        if ctx:
            context_to_ids[ctx].append(qid)
    return context_to_ids


# ============================================================
# 向量库构建 (两种协议各一套)
# ============================================================

async def _build_vector_store_open_book(
    questions: list[dict[str, Any]],
    *,
    no_semantic: bool,
) -> SimpleVectorStore:
    """开卷向量库: 全部唯一 context, 不排除本题."""
    vector_store = SimpleVectorStore()
    contexts = list({q.get("context", "") for q in questions if q.get("context")})
    print(f"  ✓ 发现 {len(contexts)} 个唯一context")
    if no_semantic:
        for ctx in contexts:
            vector_store.contexts.append(ctx)
            vector_store.embeddings.append(None)
        print(f"  ✓ 向量存储构建完成 (keyword-only, 跳过 embedding)")
    else:
        for i, ctx in enumerate(contexts):
            await vector_store.add(ctx)
            if (i + 1) % 20 == 0:
                print(f"    已处理 {i+1}/{len(contexts)}")
        print(f"  ✓ 向量存储构建完成")
    return vector_store


def _build_vector_store_closed_book(
    questions: list[dict[str, Any]],
    *,
    no_semantic: bool,
    output_dir: str,
) -> SimpleVectorStore:
    """闭卷向量库: 共享语料库 (context 去重 + source qids), 优先用预构建 embedding."""
    corpus = _build_shared_corpus(questions)
    print(f"  ✓ 共享语料库: {len(corpus)} 个唯一 context (来自 {len(questions)} 题)")

    vector_store = SimpleVectorStore()

    prebuilt_path = os.path.join(
        PROJECT_ROOT, "data", "shared_corpus", "shared_corpus_with_embeddings.json"
    )
    if os.path.exists(prebuilt_path) and not no_semantic:
        print(f"  加载预构建 embedding: {prebuilt_path}")
        with open(prebuilt_path, "r", encoding="utf-8") as f:
            prebuilt = json.load(f)
        prebuilt_map = {ctx: emb for ctx, emb in zip(prebuilt["contexts"], prebuilt["embeddings"])}
        for ctx, qids in corpus.items():
            vector_store.contexts.append(ctx)
            vector_store.source_question_ids.append(set(qids))
            emb = prebuilt_map.get(ctx)
            if emb and any(x != 0.0 for x in emb[:10]):
                vector_store.embeddings.append(emb)
                vector_store._has_embedding = True
            else:
                vector_store.embeddings.append(None)
        valid = sum(1 for e in vector_store.embeddings if e is not None)
        print(f"  ✓ 向量存储构建完成 (预构建 embedding: {valid}/{len(corpus)})")
    elif no_semantic:
        for ctx, qids in corpus.items():
            vector_store.contexts.append(ctx)
            vector_store.source_question_ids.append(set(qids))
            vector_store.embeddings.append(None)
        print(f"  ✓ 向量存储构建完成 (keyword-only, 跳过 embedding)")
    else:
        from finrolerag.eval.semantic import get_embeddings_batch

        contexts_list = list(corpus.keys())
        qids_list = list(corpus.values())
        print(f"  批量构建 embedding ({len(contexts_list)} 个 context)...")
        batch_size = 6  # DashScope API 限制
        all_embeddings = get_embeddings_batch(contexts_list, batch_size=batch_size)
        for i, (ctx, qids) in enumerate(zip(contexts_list, qids_list)):
            vector_store.contexts.append(ctx)
            vector_store.source_question_ids.append(set(qids))
            emb = all_embeddings[i]
            if any(x != 0.0 for x in emb[:10]):
                vector_store.embeddings.append(emb)
                vector_store._has_embedding = True
            else:
                vector_store.embeddings.append(None)
        valid = sum(1 for e in vector_store.embeddings if e is not None)
        print(f"  ✓ 向量存储构建完成 (embedding: {valid}/{len(contexts_list)})")

    # 保存语料库统计
    corpus_stats = {
        "total_questions": len(questions),
        "unique_contexts": len(corpus),
        "avg_contexts_per_question": 1.0,
        "contexts_with_multiple_questions": sum(1 for qids in corpus.values() if len(qids) > 1),
    }
    stats_path = os.path.join(output_dir, "corpus_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(corpus_stats, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 语料库统计保存到: {stats_path}")
    return vector_store


def _build_retriever(*, no_semantic: bool) -> RoleAwareRetriever | None:
    """构建角色感知检索器 (ours 系列). 超边文件不存在则返回 None."""
    hyperedges_path = os.path.join(PROJECT_ROOT, "data", "role_hyperedges", "role_hyperedges.json")
    graph_path = os.path.join(PROJECT_ROOT, "data", "role_hyperedges", "role_graph.json")
    if not os.path.exists(hyperedges_path):
        print(f"  ✗ 超边文件不存在: {hyperedges_path}")
        return None
    hyperedges = load_hyperedges(hyperedges_path)
    print(f"  ✓ 加载 {len(hyperedges)} 个超边")
    graph = None
    if os.path.exists(graph_path):
        graph = load_graph(graph_path)
        print(f"  ✓ 加载图: {len(graph.get('nodes', []))} 节点")
    retriever = RoleAwareRetriever(hyperedges, graph, use_semantic=not no_semantic, use_graph=True)
    if not no_semantic:
        print(f"  ✓ 初始化语义索引 (可能需要几分钟)...")
        retriever.init_semantic_index()
    print(f"  ✓ 检索器初始化完成 (semantic={'on' if not no_semantic else 'off'})")
    return retriever


# ============================================================
# 评分 (open / closed 共用; 与 phase3/phase4 一致)
# ============================================================

def _score_results(results: list[dict[str, Any]], *, setting: str) -> dict[str, Any]:
    scorer = get_scorer("char_f1")
    scored: list[dict[str, Any]] = []
    for r in results:
        scores = scorer(r.get("answer", ""), r.get("golden_answer", ""))
        r["scores"] = scores
        scored.append(r)

    def _avg(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    f1s = [r["scores"].get("f1", 0.0) for r in scored]
    ems = [r["scores"].get("em", 0.0) for r in scored]
    recalls = [r["scores"].get("recall", 0.0) for r in scored]
    precisions = [r["scores"].get("precision", 0.0) for r in scored]

    def _filt(pred) -> list[float]:
        return [r["scores"].get("f1", 0.0) for r in scored if pred(r)]

    role_sensitive_f1s = _filt(lambda r: r.get("hidden_labels", {}).get("role_sensitive", False))
    non_role_f1s = _filt(lambda r: not r.get("hidden_labels", {}).get("role_sensitive", False))
    right_f1s = _filt(lambda r: r.get("hidden_labels", {}).get("right_obligation") == "right")
    obligation_f1s = _filt(lambda r: r.get("hidden_labels", {}).get("right_obligation") == "obligation")
    condition_f1s = _filt(lambda r: r.get("hidden_labels", {}).get("condition_trigger", False))
    transition_f1s = _filt(lambda r: r.get("hidden_labels", {}).get("role_direction", ""))
    chinese_f1s = _filt(lambda r: r.get("source_dataset") in ("fr2kg", "omnieval", "selfbuilt"))
    english_f1s = _filt(lambda r: r.get("source_dataset") == "cuad")

    dataset_f1s: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        dataset_f1s[r.get("source_dataset", "unknown")].append(r["scores"].get("f1", 0.0))

    return {
        "method": results[0].get("method", "unknown") if results else "unknown",
        "setting": setting,
        "total_questions": len(scored),
        "avg_f1": _avg(f1s),
        "avg_em": _avg(ems),
        "avg_recall": _avg(recalls),
        "avg_precision": _avg(precisions),
        "role_sensitive_f1": _avg(role_sensitive_f1s),
        "non_role_f1": _avg(non_role_f1s),
        "right_f1": _avg(right_f1s),
        "obligation_f1": _avg(obligation_f1s),
        "condition_trigger_f1": _avg(condition_f1s),
        "role_direction_f1": _avg(transition_f1s),
        "chinese_f1": _avg(chinese_f1s),
        "english_f1": _avg(english_f1s),
        "dataset_f1": {ds: _avg(vals) for ds, vals in dataset_f1s.items()},
        "results": scored,
    }


# ============================================================
# 报告
# ============================================================

def _generate_report(
    comparison: dict[str, Any],
    all_results: dict[str, Any],
    args: argparse.Namespace,
    report_path: str,
) -> None:
    is_closed = args.setting == "closed-book"
    title = "闭卷检索对比报告" if is_closed else "开卷对比报告"
    lines: list[str] = []
    lines.append(f"# {title}\n")
    lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**评测设定**: {args.setting}")
    lines.append(f"**模型**: {args.preferred_model}\n")
    if is_closed:
        lines.append("> 闭卷设定: 所有方法答题时不注入本题 gold context, 必须从共享语料库检索.")
        lines.append("> naive 退化为无检索盲答 (纯参数知识).\n")

    lines.append("## 一、总体对比\n")
    lines.append("| Method | F1 | Recall | Precision | Role-Sensitive F1 | Non-Role F1 | CN F1 | EN F1 |")
    lines.append("|--------|-----|--------|-----------|-------------------|-------------|-------|-------|")
    for method, c in sorted(comparison.items(), key=lambda x: x[1]["f1"], reverse=True):
        lines.append(
            f"| {method} | {c['f1']:.4f} | {c['recall']:.4f} | {c['precision']:.4f} | "
            f"{c['role_sensitive_f1']:.4f} | {c['non_role_f1']:.4f} | "
            f"{c['chinese_f1']:.4f} | {c['english_f1']:.4f} |"
        )

    lines.append("\n## 二、各数据集F1\n")
    all_datasets: set[str] = set()
    for c in comparison.values():
        all_datasets.update(c.get("dataset_f1", {}).keys())
    all_datasets_sorted = sorted(all_datasets)
    lines.append("| Method | " + " | ".join(all_datasets_sorted) + " |")
    lines.append("|--------|" + "|".join(["--------"] * len(all_datasets_sorted)) + "|")
    for method, c in sorted(comparison.items(), key=lambda x: x[1]["f1"], reverse=True):
        ds_f1s = c.get("dataset_f1", {})
        lines.append(
            f"| {method} | "
            + " | ".join(f"{ds_f1s.get(ds, 0):.4f}" for ds in all_datasets_sorted)
            + " |"
        )

    if not is_closed:
        lines.append("\n## 三、分组分析\n")
        lines.append("| Method | Right F1 | Obligation F1 | Condition F1 |")
        lines.append("|--------|----------|---------------|--------------|")
        for method, c in sorted(comparison.items(), key=lambda x: x[1]["f1"], reverse=True):
            lines.append(
                f"| {method} | {c.get('right_f1', 0):.4f} | {c.get('obligation_f1', 0):.4f} | "
                f"{c.get('condition_trigger_f1', 0):.4f} |"
            )

    ablation_methods = [m for m in comparison if m.startswith("ours")]
    if len(ablation_methods) > 1:
        lines.append("\n## 消融实验\n")
        lines.append("| 配置 | F1 | vs Full |")
        lines.append("|------|-----|---------|")
        full_f1 = comparison.get("ours", {}).get("f1", 0)
        for method in (
            "ours", "ours_static_role", "ours_no_role", "ours_no_action",
            "ours_no_condition", "ours_no_transition", "ours_no_graph",
        ):
            if method in comparison:
                f1 = comparison[method]["f1"]
                diff = f1 - full_f1
                sign = "+" if diff >= 0 else ""
                lines.append(f"| {method} | {f1:.4f} | {sign}{diff:.4f} |")

    lines.append(f"\n---\n*报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}*")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# argparse
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FinRoleRAG 统一评测入口 (open-book / closed-book)"
    )
    parser.add_argument(
        "--setting", type=str, default="open-book",
        choices=["open-book", "closed-book"],
        help="open-book=Phase3 开卷; closed-book=Phase4 闭卷(共享语料库+排除本题context)",
    )
    parser.add_argument(
        "--methods", type=str, default="all",
        help=f"方法名/preset (all/baselines/ablation/<method_name>). "
             f"可选: {sorted(set(list_methods()) | {'all', 'baselines', 'ablation'})}",
    )
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument(
        "--dataset", type=str, default="all",
        choices=["cuad", "fr2kg", "omnieval", "selfbuilt", "all"],
    )
    parser.add_argument("--preferred-model", type=str, default="yy_glm")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="并发数. 默认: open-book=20, closed-book=5")
    parser.add_argument("--request-timeout", type=int, default=None,
                        help="单题超时秒数 (仅 open-book 串行模式使用). 默认 45")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None,
                        help="data/ 下的数据目录名. 默认 open-book=mini_finrole_eval, "
                             "closed-book=mini_finrole_eval_enhanced; 也可用 env FINR_DATA_DIR 覆盖")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-semantic", action="store_true",
                        help="禁用语义检索(仅关键词), 避免远程 Embedding 限流")
    parser.add_argument(
        "--corpus-v2",
        action="store_true",
        help="使用 Chunk Corpus v2 (1,000 条带定位元数据 chunk + BM25/Vector RRF 混合检索)",
    )
    return parser


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """填充随 setting 变化的默认值. 抽出来方便冒烟测试不发请求地验证分支."""
    is_closed = args.setting == "closed-book"
    if args.concurrency is None:
        args.concurrency = 5 if is_closed else 20
    if args.request_timeout is None:
        args.request_timeout = 120 if is_closed else 45
    if args.data_dir is None:
        default_dir = "mini_finrole_eval_enhanced" if is_closed else "mini_finrole_eval"
        args.data_dir = os.environ.get("FINR_DATA_DIR", default_dir)
    return args


def _load_questions(args: argparse.Namespace) -> list[dict[str, Any]]:
    data_dir = os.path.join(PROJECT_ROOT, "data", args.data_dir)
    if args.dataset == "all":
        questions = load_all_datasets(data_dir, include_omnieval=True)
    else:
        questions = load_dataset(args.dataset, data_dir)
    if args.max_questions:
        questions = questions[: args.max_questions]
    return questions


# ============================================================
# 主流程
# ============================================================

async def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    args = resolve_args(args)
    is_closed = args.setting == "closed-book"

    valid_choices = set(list_methods()) | {"all", "baselines", "ablation", "hybrid_bench"}
    if "," in args.methods:
        # 逗号分隔的方法子集 (如 "naive,ours,ours_static_role")
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        bad = [m for m in methods if m not in set(list_methods())]
        if bad:
            raise ValueError(f"--methods 含未知方法 {bad}, 可选: {sorted(list_methods())}")
    elif args.methods not in valid_choices:
        raise ValueError(f"--methods {args.methods!r} not in {sorted(valid_choices)}")
    else:
        methods = resolve_method_set(args.methods)

    stage = "closed_book_eval" if is_closed else "open_book_eval"
    # 方法子集 (逗号列表) 会让 run 目录名过长 (Windows MAX_PATH 260 崩溃),
    # 用短标签 subsetN 代替全名拼接。
    method_tag = args.methods if "," not in args.methods else f"subset{len(methods)}"
    tracker = ExperimentTracker.create(
        PROJECT_ROOT,
        stage=stage,
        dataset=args.dataset,
        method_tag=method_tag,
        model=args.preferred_model,
        run_name=args.run_name,
        run_dir=args.run_dir,
        command=sys.argv,
        extra_config={
            "script": "scripts/run_eval.py",
            "setting": args.setting,
            "concurrency": args.concurrency,
            "max_questions": args.max_questions,
            "data_dir": args.data_dir,
        },
    )

    if args.output_dir is None:
        args.output_dir = str(tracker.artifacts_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    tracker.save_checkpoint("methods_resolved", {"methods": methods, "output_dir": args.output_dir})

    print("=" * 60)
    print(f"FinRoleRAG 统一评测 (setting={args.setting})")
    print(f"Methods: {methods}")
    print(f"Model: {args.preferred_model}")
    print(f"Concurrency: {args.concurrency}")
    print("=" * 60)

    # 1. 数据
    print(f"\n[1/4] 加载数据集: {args.dataset} (data/{args.data_dir})")
    questions = _load_questions(args)
    print(f"  ✓ 加载 {len(questions)} 个问题")
    tracker.save_checkpoint("dataset_loaded", {"dataset": args.dataset, "question_count": len(questions)})

    # 2. 向量库 / 混合检索库
    vs_methods = (
        "standard", "standard_hybrid_rerank", "hypergraphrag",
        "role_aware", "ours_routed",
    )
    if is_closed:
        needs_vs = any(m in methods for m in (*vs_methods, "naive"))
    else:
        needs_vs = any(m in methods for m in vs_methods)
    vector_store: Any = None
    if needs_vs:
        if getattr(args, "corpus_v2", False) or "standard_hybrid_rerank" in methods:
            from finrolerag.query.hybrid_store import HybridChunkStore

            chunks_v2_path = os.path.join(PROJECT_ROOT, "data", "chunk_corpus_v2", "chunks_v2.json")
            emb_v2_path = os.path.join(PROJECT_ROOT, "data", "chunk_corpus_v2", "chunks_v2_embeddings.npy")
            print(f"\n[2/4] 加载 Chunk Corpus v2 混合检索库 ({chunks_v2_path})...")
            vector_store = HybridChunkStore.from_files(
                chunks_v2_path,
                embeddings_path=None if args.no_semantic else emb_v2_path,
            )
            print(
                f"  ✓ HybridChunkStore 加载完成: {len(vector_store.chunks)} chunks, "
                f"vector={'on' if vector_store._has_embedding else 'off (BM25-only)'}"
            )
            if not args.no_semantic and vector_store._has_embedding:
                from finrolerag.eval.semantic import get_embeddings_batch

                q_texts = list({q["question"] for q in questions if q.get("question")})
                print(f"  预热 {len(q_texts)} 条查询向量缓存 (batch_size=32)...")
                get_embeddings_batch(q_texts, batch_size=32)
                print("  ✓ 查询向量缓存预热完成")
        else:
            print(f"\n[2/4] 构建向量存储 ({'闭卷共享语料库' if is_closed else '开卷唯一context'})...")
            if is_closed:
                vector_store = _build_vector_store_closed_book(
                    questions, no_semantic=args.no_semantic, output_dir=args.output_dir
                )
            else:
                vector_store = await _build_vector_store_open_book(
                    questions, no_semantic=args.no_semantic
                )
    else:
        print(f"\n[2/4] 跳过向量存储构建")

    # 3. 检索器
    needs_retriever = any(m.startswith("ours") for m in methods)
    retriever: RoleAwareRetriever | None = None
    if needs_retriever:
        print(f"\n[3/4] 构建角色感知检索器...")
        retriever = _build_retriever(no_semantic=args.no_semantic)
        if retriever is None:
            methods = [m for m in methods if not m.startswith("ours")]
            print(f"  调整方法列表: {methods}")
    else:
        print(f"\n[3/4] 跳过检索器构建")

    # 4. 评测
    print(f"\n[4/4] 运行评测 ({args.setting})")
    all_results: dict[str, dict[str, Any]] = {}
    for method in methods:
        print(f"\n{'=' * 60}\n评测方法: {method} ({args.setting})\n{'=' * 60}")
        output_filename = f"results_{method}.json"
        output_path = os.path.join(args.output_dir, output_filename)
        if args.resume and os.path.exists(output_path):
            print(f"  ✓ 检测到现有结果, 跳过: {output_path}")
            with open(output_path, "r", encoding="utf-8") as handle:
                all_results[method] = json.load(handle)
            continue

        start_time = time.time()
        results = await _eval_method(
            method, questions, args,
            vector_store=vector_store, retriever=retriever, is_closed=is_closed,
        )
        elapsed = time.time() - start_time
        print(f"  ✓ 评测完成, 耗时 {elapsed:.2f}秒")

        scored = _score_results(results, setting=args.setting)
        scored["eval_config"] = {
            "method": method,
            "setting": args.setting,
            "preferred_model": args.preferred_model,
            "concurrency": args.concurrency,
            "elapsed_seconds": elapsed,
        }
        print(
            f"\n  结果: F1={scored['avg_f1']:.4f}, EM={scored['avg_em']:.4f}, "
            f"Recall={scored['avg_recall']:.4f}, Precision={scored['avg_precision']:.4f}"
        )
        print(f"  角色敏感F1={scored['role_sensitive_f1']:.4f}, 非角色F1={scored['non_role_f1']:.4f}")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(scored, f, ensure_ascii=False, indent=2)
        print(f"  ✓ 保存到: {output_path}")
        tracker.save_checkpoint(
            f"method_{method}_completed",
            {"output_path": output_path, "avg_f1": scored["avg_f1"], "total_questions": scored["total_questions"]},
        )
        all_results[method] = scored

    # 5. 对比报告
    comparison = {
        method: {
            "f1": s["avg_f1"], "em": s["avg_em"], "recall": s["avg_recall"],
            "precision": s["avg_precision"],
            "role_sensitive_f1": s.get("role_sensitive_f1", 0.0),
            "non_role_f1": s.get("non_role_f1", 0.0),
            "right_f1": s.get("right_f1", 0.0),
            "obligation_f1": s.get("obligation_f1", 0.0),
            "condition_trigger_f1": s.get("condition_trigger_f1", 0.0),
            "chinese_f1": s.get("chinese_f1", 0.0),
            "english_f1": s.get("english_f1", 0.0),
            "dataset_f1": s.get("dataset_f1", {}),
        }
        for method, s in all_results.items()
    }
    comparison_path = os.path.join(args.output_dir, "comparison.json")
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    report_path = os.path.join(args.output_dir, "report_comparison.md")
    _generate_report(comparison, all_results, args, report_path)
    print(f"\n✓ 对比结果: {comparison_path}")
    print(f"✓ 报告: {report_path}")

    tracker.finalize(
        "completed",
        {"method_count": len(all_results), "comparison_path": comparison_path, "report_path": report_path},
    )
    return all_results


async def _eval_method(
    method: str,
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    vector_store: SimpleVectorStore | None,
    retriever: RoleAwareRetriever | None,
    is_closed: bool,
) -> list[dict[str, Any]]:
    """跑单个方法. 闭卷: 分批并发; 开卷: 串行 (避免 Windows asyncio 死锁, 与 phase3 一致)."""

    async def process_one(idx: int, q: dict[str, Any]) -> dict[str, Any]:
        question = q["question"]
        context = q.get("context", "")
        hidden_labels = q.get("hidden_labels", {})
        question_id = q.get("id", "")
        roles = hidden_labels.get("roles", [])
        answer = ""
        run_kwargs: dict[str, Any] = dict(
            preferred_model=args.preferred_model,
            vector_store=vector_store,
            retriever=retriever,
            role_keywords=roles if method == "role_aware" else None,
            golden_answer=q.get("golden_answer", ""),
        )
        if is_closed:
            run_kwargs["closed_book"] = True
            run_kwargs["exclude_question_id"] = question_id
        try:
            if is_closed:
                raw_answer = await run_method(method, question, context, **run_kwargs)
            else:
                raw_answer = await asyncio.wait_for(
                    run_method(method, question, context, **run_kwargs),
                    timeout=args.request_timeout,
                )
            answer = post_process_answer(raw_answer, q.get("golden_answer", ""), method=method)
        except Exception as exc:  # noqa: BLE001
            answer = f"[ERROR: {type(exc).__name__}: {str(exc)[:160]}]"
        return {
            "_idx": idx,
            "id": question_id,
            "question": question,
            "context": context[:200],
            "golden_answer": q.get("golden_answer", ""),
            "method": method,
            "answer": answer,
            "hidden_labels": hidden_labels,
            "source_dataset": q.get("_source_dataset", "unknown"),
        }

    total = len(questions)
    print_interval = max(1, total // 10)
    results_with_idx: list[dict[str, Any]] = []

    if is_closed:
        # 分批并发 (批内并发, 批间串行)
        batch_size = args.concurrency
        done = 0
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_tasks = [
                process_one(batch_start + j, q)
                for j, q in enumerate(questions[batch_start:batch_end])
            ]
            results_with_idx.extend(await asyncio.gather(*batch_tasks))
            done = batch_end
            if done % print_interval == 0 or done == total:
                print(f"  Completed {done}/{total}")
    else:
        # 串行 (phase3: 避免 Windows asyncio.gather + to_thread 死锁)
        for i, q in enumerate(questions):
            results_with_idx.append(await process_one(i, q))
            if (i + 1) % print_interval == 0 or (i + 1) == total:
                print(f"  Completed {i+1}/{total}")

    results_with_idx.sort(key=lambda r: r["_idx"])
    return [{k: v for k, v in r.items() if k != "_idx"} for r in results_with_idx]


def main() -> None:
    configure_utf8_output()
    args = build_parser().parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()


# ============================================================
# EQUIVALENCE — 旧入口 -> run_eval.py 命令对照
# ============================================================
#
# Phase 1 baselines (run_phase1_full_eval.py --method naive):
#   python scripts/run_eval.py --setting open-book --methods naive
#   # 旧脚本是内联4方法; 现统一走 registry 的 naive/standard/hypergraphrag/role_aware.
#   # 跑全部 baseline:  --methods baselines
#
# Phase 3 open-book (run_phase3_full_eval.py --method all):
#   python scripts/run_eval.py --setting open-book --methods all
#   # 消融:  --methods ablation ;  单方法:  --methods ours
#   # 541 题:  FINR_DATA_DIR=mini_finrole_eval_enhanced (或 --data-dir mini_finrole_eval_enhanced)
#
# Phase 4 closed-book (run_closedbook_eval.py --method all):
#   python scripts/run_eval.py --setting closed-book --methods all
#   # 默认 data-dir=mini_finrole_eval_enhanced, concurrency=5 (与旧脚本一致).
#
# Benchmark v1 (run_benchmark_v1_eval.py --method ours --dataset-file <path>):
#   # benchmark_v1 用的是独立 JSON 文件 + question_type/subtype 分组.
#   # 通用对比改用:  python scripts/run_eval.py --setting open-book --methods ours
#   # (若仍需 benchmark_v1 的 pilot_set 专用分组报告, 见 git 历史的 run_benchmark_v1_eval.py)
#
# Phase 2 (run_phase2_eval.py --use-router --use-reranker):
#   # ours / ours_routed 已自带路由; 默认 runner 不再单独 wire router/reranker/decomposer.
#   # 这些函数已迁到 finrolerag.query, 对照实验可直接 import 复用.
