"""LLM 增强器 (Verify+LLM) — 改写低质量题目, 默认 dry_run, 需 --apply 实际调用.

设计要点:
    - 使用标准包导入 `from finrolerag.llm.client import call_llm_with_retry`
    - 3 个 prompt 模板集中于 `finrolerag.prompts.llm_enhance`
    - 封装为 `LLMEnhanceAgent` 并接入 agent registry
    - dry_run 模式是默认, 必须 `payload["apply"]=True` 才实际调用 LLM
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.llm_enhance import (
    DIVERSIFY_ENTITY_PROMPT,
    NATURAL_REWRITE_PROMPT,
    REPHRASE_NATURAL_PROMPT,
)
from finrolerag.config.agents import TEMPLATE_PATTERN
from finrolerag.tracking.cache import write_json

from .base import Agent
from .registry import register_agent


# ============================================================
# 数据结构
# ============================================================

@dataclass
class EnhanceTask:
    qid: str
    reason: str
    current_question: str
    current_context: str
    current_answer: str
    hidden_labels: Dict
    prompt: str = ""
    rewritten: Optional[Dict] = None
    status: str = "pending"  # pending | rewritten | skipped | failed
    error: str = ""


@dataclass
class EnhanceReport:
    total: int = 0
    rewritten: int = 0
    skipped: int = 0
    failed: int = 0
    tasks: List[EnhanceTask] = field(default_factory=list)
    stats_by_reason: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "total": self.total,
            "rewritten": self.rewritten,
            "skipped": self.skipped,
            "failed": self.failed,
            "stats_by_reason": self.stats_by_reason,
            "tasks": [
                {
                    "qid": t.qid,
                    "reason": t.reason,
                    "status": t.status,
                    "error": t.error,
                    "has_rewritten": t.rewritten is not None,
                }
                for t in self.tasks
            ],
        }


# ============================================================
# 候选题目筛选
# ============================================================

def select_candidates_from_verification(
    questions: List[Dict],
    verification_issues: List[Dict],
    max_candidates: int = 50,
) -> List[Tuple[Dict, str]]:
    """根据 verifier 结果, 选出需要 LLM 增强的候选题目."""
    issues_by_qid: Dict[str, List[Dict]] = {}
    for issue in verification_issues:
        issues_by_qid.setdefault(issue["qid"], []).append(issue)
    candidates = []
    for q in questions:
        qid = q.get("id", "")
        if qid not in issues_by_qid:
            continue
        for issue in issues_by_qid[qid]:
            cat = issue["category"]
            if cat == "template_artifact":
                candidates.append((q, "template_artifact"))
                break
            elif cat in ("too_short", "too_long"):
                candidates.append((q, cat))
                break
        if len(candidates) >= max_candidates:
            break
    return candidates


def select_candidates_from_diversity(
    questions: List[Dict],
    diversity_report: Dict,
    max_candidates: int = 50,
) -> List[Tuple[Dict, str]]:
    """根据 diversity_checker 结果, 选出低多样性题目."""
    low_div_domains = set(diversity_report.get("low_diversity_domains", []))
    template_overuse_buckets = {x["bucket"] for x in diversity_report.get("template_overuse", [])}
    entity_overuse_buckets = {x["bucket"] for x in diversity_report.get("entity_overuse", [])}
    candidates = []
    for q in questions:
        bucket = f"{q.get('source')}/{q.get('domain')}"
        if bucket in low_div_domains:
            candidates.append((q, "low_diversity_domain"))
        elif bucket in template_overuse_buckets:
            candidates.append((q, "template_overuse"))
        elif bucket in entity_overuse_buckets:
            candidates.append((q, "entity_overuse"))
        if len(candidates) >= max_candidates:
            break
    return candidates


# ============================================================
# Prompt + LLM 调用
# ============================================================

def _detect_language(text: str) -> str:
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_chars = len(re.findall(r"[A-Za-z]", text))
    return "zh" if cn_chars > en_chars else "en"


def build_prompt(task: EnhanceTask) -> str:
    """根据 reason 选择合适的 prompt 模板."""
    if task.reason in ("template_artifact", "too_short", "too_long"):
        tmpl = NATURAL_REWRITE_PROMPT
    elif task.reason in ("template_overuse", "low_diversity_domain"):
        tmpl = DIVERSIFY_ENTITY_PROMPT
    else:
        tmpl = REPHRASE_NATURAL_PROMPT
    return tmpl.format(
        context=task.current_context,
        question=task.current_question,
        answer=task.current_answer,
    )


def _parse_rewrite_response(text: str) -> Optional[Dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    for k in ("context", "question", "golden_answer"):
        if k not in data or not isinstance(data[k], str) or not data[k].strip():
            return None
    return data


async def _rewrite_one(task: EnhanceTask, dry_run: bool, model: str) -> EnhanceTask:
    task.prompt = build_prompt(task)
    if dry_run:
        return task  # status 仍为 pending
    try:
        resp = await call_llm_with_retry(
            task.prompt,
            temperature=0.4,
            preferred_model=model,
        )
        parsed = _parse_rewrite_response(resp)
        if parsed is None:
            task.status = "failed"
            task.error = "无法解析 LLM 响应为 JSON"
            return task
        if len(parsed["question"]) < 5 or len(parsed["context"]) < 20:
            task.status = "failed"
            task.error = "改写后长度异常 (question<5 或 context<20)"
            return task
        if TEMPLATE_PATTERN.search(parsed["context"] + parsed["question"] + parsed["golden_answer"]):
            task.status = "failed"
            task.error = "改写后仍残留模板占位符"
            return task
        task.rewritten = parsed
        task.status = "rewritten"
    except Exception as e:
        task.status = "failed"
        task.error = f"{type(e).__name__}: {str(e)[:120]}"
    return task


async def _rewrite_batch(tasks: List[EnhanceTask], dry_run: bool, model: str, concurrency: int):
    sem = asyncio.Semaphore(concurrency)

    async def _run(t: EnhanceTask):
        async with sem:
            return await _rewrite_one(t, dry_run, model)

    await asyncio.gather(*[_run(t) for t in tasks])


def merge_rewrites(
    questions: List[Dict],
    tasks: List[EnhanceTask],
) -> Tuple[List[Dict], List[EnhanceTask]]:
    by_qid = {t.qid: t for t in tasks if t.status == "rewritten"}
    new_questions = []
    for q in questions:
        qid = q.get("id", "")
        if qid in by_qid:
            r = by_qid[qid].rewritten
            new_q = dict(q)
            new_q["context"] = r["context"]
            new_q["question"] = r["question"]
            new_q["golden_answer"] = r["golden_answer"]
            new_questions.append(new_q)
        else:
            new_questions.append(q)
    return new_questions, [t for t in tasks if t.status == "rewritten"]


# ============================================================
# Agent protocol 包装
# ============================================================

class LLMEnhanceAgent:
    """LLM 增强 Agent — 改写低质量题目, 默认 dry_run 模式.

    payload["apply"] = False → 只构造 prompt, 不调 LLM (零成本)
    payload["apply"] = True  → 实际调用 LLM 改写, 写新数据集
    """

    name = "llm_enhance"
    description = "LLM 改写低质量题目: 模板痕迹/实体多样性/自然化 (默认 dry_run)"

    def run(self, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        input_dir: str = payload["input_dir"]
        output_dir: str = payload.get("output_dir", "data/mini_finrole_eval_enhanced")
        quality_report_path: str = payload.get("quality_report", "results/phase3/quality_report.json")
        diversity_report_path: str = payload.get("diversity_report", "results/phase3/diversity_report.json")
        enhance_report_path: str = payload.get("enhance_report", "results/phase3/enhance_dry_report.json")
        max_candidates: int = int(payload.get("max_candidates", 30))
        concurrency: int = int(payload.get("concurrency", 2))
        model: str = payload.get("model", "yy_glm")
        apply: bool = bool(payload.get("apply", False))

        if not os.path.isdir(input_dir):
            return {"status": "failed", "error": f"input dir not found: {input_dir}"}
        if not os.path.exists(quality_report_path):
            return {"status": "failed", "error": f"quality report not found: {quality_report_path}"}
        if not os.path.exists(diversity_report_path):
            return {"status": "failed", "error": f"diversity report not found: {diversity_report_path}"}

        with open(quality_report_path, "r", encoding="utf-8") as f:
            quality = json.load(f)
        with open(diversity_report_path, "r", encoding="utf-8") as f:
            diversity = json.load(f)

        all_issues: List[Dict] = []
        for fn_report in quality.values():
            for issue in fn_report.get("issues", []):
                all_issues.append(issue)
        merged_diversity: Dict[str, List] = {
            "low_diversity_domains": [],
            "template_overuse": [],
            "entity_overuse": [],
        }
        for fn_report in diversity.values():
            for k in merged_diversity.keys():
                merged_diversity[k].extend(fn_report.get(k, []))

        all_results: Dict[str, Any] = {}
        datasets = {}
        for fn in sorted(os.listdir(input_dir)):
            if not fn.endswith(".json") or "schema" in fn:
                continue
            path = os.path.join(input_dir, fn)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue

            cands_v = select_candidates_from_verification(data, all_issues, max_candidates // 2)
            cands_d = select_candidates_from_diversity(data, merged_diversity, max_candidates // 2)
            seen = set()
            unique: List[Tuple[Dict, str]] = []
            for q, reason in cands_v + cands_d:
                if q["id"] not in seen:
                    unique.append((q, reason))
                    seen.add(q["id"])

            tasks: List[EnhanceTask] = []
            for q, reason in unique:
                t = EnhanceTask(
                    qid=q["id"], reason=reason,
                    current_question=q.get("question", ""),
                    current_context=q.get("context", ""),
                    current_answer=q.get("golden_answer", ""),
                    hidden_labels=q.get("hidden_labels", {}),
                )
                t.prompt = build_prompt(t)
                tasks.append(t)

            by_reason = Counter(t.reason for t in tasks)
            if not apply:
                all_results[fn] = {
                    "total_candidates": len(tasks),
                    "by_reason": dict(by_reason),
                    "dry_run": True,
                    "sample_prompts": [
                        {"qid": t.qid, "reason": t.reason, "prompt_head": t.prompt[:200] + "..."}
                        for t in tasks[:2]
                    ],
                }
                print(f"[AGENT/llm_enhance/dry] {fn}: {len(tasks)} candidates ({dict(by_reason)})")
                continue

            # 实际执行
            if tasks:
                asyncio.run(_rewrite_batch(tasks, dry_run=False, model=model, concurrency=concurrency))
            datasets[fn], _ = merge_rewrites(data, tasks)
            all_results[fn] = {
                "total": len(tasks),
                "rewritten": sum(1 for t in tasks if t.status == "rewritten"),
                "failed": sum(1 for t in tasks if t.status == "failed"),
                "by_reason": dict(by_reason),
                "failures": [
                    {"qid": t.qid, "reason": t.reason, "error": t.error}
                    for t in tasks if t.status == "failed"
                ][:5],
            }
            print(f"[AGENT/llm_enhance/apply] {fn}: "
                  f"rewritten={all_results[fn]['rewritten']}/{all_results[fn]['total']}, "
                  f"failed={all_results[fn]['failed']}")

        write_json(Path(enhance_report_path), all_results)
        failed = sum(r.get("failed", 0) for r in all_results.values())
        if not failed:
            for filename, questions in datasets.items():
                write_json(Path(output_dir) / filename, questions)

        return {
            "status": "failed" if failed else "ok",
            "mode": "apply" if apply else "dry_run",
            "summary": {
                "files": len(all_results),
                "failed": failed,
                "rewritten": sum(r.get("rewritten", 0) for r in all_results.values()),
                "total_candidates": sum(r.get("total_candidates", r.get("total", 0)) for r in all_results.values()),
            },
            "output": enhance_report_path,
        }


register_agent(LLMEnhanceAgent())


__all__ = [
    "EnhanceTask",
    "EnhanceReport",
    "select_candidates_from_verification",
    "select_candidates_from_diversity",
    "build_prompt",
    "merge_rewrites",
    "LLMEnhanceAgent",
]
