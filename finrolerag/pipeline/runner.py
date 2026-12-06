"""
Pipeline 编排: runner.py.

提供:
- run_method: 同步单问题入口
- run_methods: 按 preset 跑一组问题
- SimpleVectorStore: 简单向量存储 (迁自 scripts/phase3_analysis/run_phase3_full_eval.py)

注入约定:
- caller 通过 kwargs 传 vector_store, runner 透传给 Method
- 用 `pipeline/runner.py` 这一层做并发/重试/heartbeat 等
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any

from finrolerag.methods.registry import get_method, resolve_method_set
from finrolerag.utils.io import load_all_datasets


class SimpleVectorStore:
    """
    基于 embedding 的向量检索, embedding 不可用时 fallback 到关键词匹配.
    (迁自 scripts/phase3_analysis/run_phase3_full_eval.py)
    """

    def __init__(self) -> None:
        self.contexts: list[str] = []
        self.embeddings: list[Any] = []
        self.source_question_ids: list[set[str]] = []
        self._has_embedding: bool = False

    async def add(self, context: str) -> None:
        self.contexts.append(context)
        self.source_question_ids.append(set())
        try:
            from finrolerag.eval.semantic import get_embedding  # type: ignore

            embedding = get_embedding(context[:2000])
            if any(x != 0.0 for x in embedding[:10]):
                self.embeddings.append(embedding)
                self._has_embedding = True
                return
        except Exception:  # noqa: BLE001
            pass
        self.embeddings.append(None)

    async def add_with_ids(self, context: str, question_ids: set[str]) -> None:
        """Add context with source question ID tracking (for closed-book exclusion)."""
        self.contexts.append(context)
        self.source_question_ids.append(question_ids)
        try:
            from finrolerag.eval.semantic import get_embedding  # type: ignore

            embedding = get_embedding(context[:2000])
            if any(x != 0.0 for x in embedding[:10]):
                self.embeddings.append(embedding)
                self._has_embedding = True
                return
        except Exception:  # noqa: BLE001
            pass
        self.embeddings.append(None)

    def search(
        self,
        query: str,
        top_k: int = 3,
        exclude_question_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._has_embedding:
            try:
                from finrolerag.eval.semantic import (  # type: ignore
                    cosine_similarity,
                    get_embedding,
                )

                query_emb = get_embedding(query[:2000])
                scores: list[tuple[float, int]] = []
                for i, ctx_emb in enumerate(self.embeddings):
                    if ctx_emb is not None:
                        score = cosine_similarity(query_emb, ctx_emb)
                    else:
                        score = 0.0
                    scores.append((score, i))
                scores.sort(reverse=True)
                results = []
                for score, idx in scores:
                    if len(results) >= top_k:
                        break
                    if (
                        exclude_question_id is not None
                        and idx < len(self.source_question_ids)
                        and exclude_question_id in self.source_question_ids[idx]
                    ):
                        continue
                    results.append(
                        {
                            "context": self.contexts[idx],
                            "score": float(score),
                            "index": idx,
                        }
                    )
                return results
            except Exception:  # noqa: BLE001
                pass

        # Fallback: 关键词匹配
        query_lower = query.lower()
        query_words = set(re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+", query_lower))
        kw_scores: list[tuple[int, int]] = []
        for i, ctx in enumerate(self.contexts):
            ctx_lower = ctx.lower()
            ctx_words = set(re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+", ctx_lower))
            overlap = len(query_words & ctx_words)
            kw_scores.append((overlap, i))
        kw_scores.sort(reverse=True)
        results = []
        for score, idx in kw_scores:
            if len(results) >= top_k:
                break
            if (
                exclude_question_id is not None
                and idx < len(self.source_question_ids)
                and exclude_question_id in self.source_question_ids[idx]
            ):
                continue
            results.append(
                {
                    "context": self.contexts[idx],
                    "score": float(score),
                    "index": idx,
                }
            )
        return results


async def run_method(
    method_name: str,
    question: str,
    context: str,
    *,
    preferred_model: str = "yy_glm",
    vector_store: Any | None = None,
    role_keywords: list[str] | None = None,
    exclude_question_id: str | None = None,
    closed_book: bool = False,
    **kwargs: Any,
) -> str:
    """
    同步单问题入口: 根据 method_name 查找 Method 并调用.

    Args:
        method_name: 注册的方法名，例如 "standard"
        question: 原始问题
        context: 上下文
        preferred_model: 首选模型
        vector_store: 注入到 method 的向量存储 (可选)
        role_keywords: 注入到 role_aware 的角色关键词 (可选)
        exclude_question_id: 排除该问题 ID 对应的上下文 (closed-book 用)
        closed_book: 闭卷模式, naive 不用上下文, 其他方法排除金标上下文
        **kwargs: 透传给 Method 的其他参数 (如 golden_answer)
    """
    method = get_method(method_name)
    extra: dict[str, Any] = {"preferred_model": preferred_model}
    if vector_store is not None:
        extra["vector_store"] = vector_store
    if role_keywords is not None:
        extra["role_keywords"] = role_keywords
    if exclude_question_id is not None:
        extra["exclude_question_id"] = exclude_question_id
    if closed_book:
        extra["closed_book"] = True
    extra.update(kwargs)
    return await method(question, context, **extra)


async def run_methods(
    preset: str,
    questions: list[dict[str, Any]],
    *,
    preferred_model: str = "yy_glm",
    vector_store: Any | None = None,
    concurrency: int = 20,
    request_timeout: int = 45,
) -> list[dict[str, Any]]:
    """
    按 preset 解析方法集合, 逐方法跑所有问题, 返回每题的 {id, method, answer, ...} 列表.

    Args:
        preset: "all" / "baselines" / "hybrid_bench" / 单个方法名
        questions: list[dict], 每项至少含 id/question/context/golden_answer
        preferred_model: 首选模型
        vector_store: 共享向量存储 (可选)
        concurrency: 并发数
        request_timeout: 单题超时 (秒)

    Returns:
        list of {id, question, context, gold_answer, method, answer, error?}
    """
    method_names = resolve_method_set(preset)
    semaphore = asyncio.Semaphore(concurrency)
    progress: dict[str, int] = {"completed": 0, "total": 0}
    all_results: list[dict[str, Any]] = []

    for method_name in method_names:
        progress["total"] = len(questions)
        progress["completed"] = 0

        async def heartbeat() -> None:
            while progress["completed"] < progress["total"]:
                await asyncio.sleep(5)
                print(
                    f"[{method_name}] completed={progress['completed']}/{progress['total']}",
                    flush=True,
                )

        async def process_one(index: int, sample: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                error_message = None
                answer = ""
                try:
                    raw_answer = await asyncio.wait_for(
                        run_method(
                            method_name,
                            sample["question"],
                            sample.get("context", ""),
                            preferred_model=preferred_model,
                            vector_store=vector_store,
                            role_keywords=(
                                sample.get("hidden_labels", {}).get("roles")
                                if method_name == "role_aware"
                                else None
                            ),
                            golden_answer=sample.get("golden_answer", ""),
                        ),
                        timeout=request_timeout,
                    )
                    from finrolerag.pipeline.postprocess import post_process_answer

                    answer = post_process_answer(
                        raw_answer,
                        sample.get("golden_answer", ""),
                        method=method_name,
                    )
                except Exception as exc:  # noqa: BLE001
                    error_message = f"{type(exc).__name__}: {str(exc)[:160]}"
                finally:
                    progress["completed"] += 1
                result: dict[str, Any] = {
                    "id": sample.get("id"),
                    "question": sample.get("question"),
                    "context": sample.get("context", ""),
                    "gold_answer": sample.get("golden_answer", ""),
                    "method": method_name,
                    "answer": answer,
                }
                if "hidden_labels" in sample:
                    result["hidden_labels"] = sample["hidden_labels"]
                if "source_dataset" in sample:
                    result["source_dataset"] = sample["source_dataset"]
                if "subtype" in sample:
                    result["subtype"] = sample["subtype"]
                if "question_type" in sample:
                    result["question_type"] = sample["question_type"]
                if error_message is not None:
                    result["error"] = error_message
                return result

        heartbeat_task = asyncio.create_task(heartbeat())
        start_time = time.time()
        try:
            results = await asyncio.gather(
                *(process_one(i, q) for i, q in enumerate(questions))
            )
        finally:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
        elapsed = time.time() - start_time
        print(f"[{method_name}] done {len(results)} questions in {elapsed:.1f}s", flush=True)
        all_results.extend(results)
    return all_results


def _method_report(method, rows, scorer_name):
    metrics = defaultdict(list)
    breakdowns = {field: defaultdict(list) for field in ("subtype", "source_dataset", "question_type")}
    for row in rows:
        for key, value in row["scores"].items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metrics[key].append(value)
            if key == "f1":
                for field, groups in breakdowns.items():
                    groups[row.get(field, "unknown")].append(value)

    report = {"method": method, "total_questions": len(rows), "results": rows}
    if scorer_name == "char_f1" or "f1" in metrics:
        for field, output in (("subtype", "subtype_f1"), ("source_dataset", "source_f1"),
                              ("question_type", "question_type_f1")):
            report[output] = {group: mean(values) for group, values in breakdowns[field].items()}
    if not rows and scorer_name == "char_f1":
        report.update(avg_f1=0.0, avg_em=0.0, avg_recall=0.0, avg_precision=0.0)
    report.update({f"avg_{key}": mean(values) for key, values in metrics.items()})
    return report


async def score_results_async(
    results: list[dict[str, Any]], scorer_name: str = "char_f1"
) -> dict[str, Any]:
    """Score each row against its reference, grouping mixed-method inputs by method."""
    from finrolerag.eval import get_scorer

    scorer = get_scorer(scorer_name)
    row_scores = []
    for item in results:
        scores = scorer(
            item.get("answer", ""), item.get("gold_answer", item.get("golden_answer", "")),
            question=item.get("question"), context=item.get("context"),
        )
        row_scores.append(await scores if inspect.isawaitable(scores) else scores)

    groups = defaultdict(list)
    for item, scores in zip(results, row_scores):
        item["scores"] = scores
        groups[item.get("method", "unknown")].append(item)
    if len(groups) <= 1:
        return _method_report(next(iter(groups), "unknown"), results, scorer_name)
    by_method = {method: _method_report(method, rows, scorer_name) for method, rows in groups.items()}
    return {"total_questions": len(results), "by_method": by_method, "results": results}


def score_results(results: list[dict[str, Any]], scorer_name: str = "char_f1") -> dict[str, Any]:
    """Return the single-method report or a by_method mapping. Async callers can await score_results_async."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(score_results_async(results, scorer_name))
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(asyncio.run, score_results_async(results, scorer_name)).result()


__all__ = [
    "SimpleVectorStore",
    "run_method",
    "run_methods",
    "score_results",
    "score_results_async",
    "load_all_datasets",
]
