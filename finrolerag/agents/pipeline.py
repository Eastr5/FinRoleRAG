"""Agent 流水线编排 — 串联 verify → diversity_check → llm_enhance.

提供 3 个公开函数:
    run_check(payload)   只跑 verify + diversity_check (零 LLM)
    run_dry(payload)     + llm_enhance dry_run (只生成 prompt)
    run_apply(payload)   + llm_enhance apply (实际改写)
"""
from __future__ import annotations

import os
from typing import Any, Dict

from .base import Agent
from .registry import get_agent, list_agents, register_agent

# 触发 verify / diversity / llm_enhance 注册
from . import verify  # noqa: F401
from . import diversity  # noqa: F401
from . import llm_enhance  # noqa: F401


# ============================================================
# 流水线
# ============================================================

def _normalize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """补全 payload 缺省值, 统一字段."""
    return {
        "input_dir": payload["input_dir"],
        "output_dir": payload.get("output_dir", "data/mini_finrole_eval_enhanced"),
        "quality_report": payload.get("quality_report", "results/phase3/quality_report.json"),
        "diversity_report": payload.get("diversity_report", "results/phase3/diversity_report.json"),
        "enhance_report": payload.get("enhance_report", "results/phase3/enhance_dry_report.json"),
        "max_candidates": int(payload.get("max_candidates", 30)),
        "concurrency": int(payload.get("concurrency", 2)),
        "model": payload.get("model", "yy_glm"),
        "apply": bool(payload.get("apply", False)),
    }


def run_check(payload: Dict[str, Any]) -> Dict[str, Any]:
    """步骤 1: 只跑 verify + diversity_check (零 LLM 成本)."""
    payload = _normalize_payload(payload)
    print("=" * 60)
    print("[1/2] Verifier + Diversity Checker")
    print("=" * 60)
    v = get_agent("verify").run(payload)
    if v.get("status") != "ok":
        return {"status": "failed", "stage": "verify", "verify": v}
    d = get_agent("diversity_check").run(payload)
    return {"status": d["status"], "verify": v, "diversity": d}


def run_dry(payload: Dict[str, Any]) -> Dict[str, Any]:
    """步骤 2: + llm_enhance dry_run."""
    payload = _normalize_payload({**payload, "apply": False})
    print("=" * 60)
    print("[2/2] LLM Enhancer (DRY RUN, 不消耗 API)")
    print("=" * 60)
    c = run_check(payload)
    if c.get("status") != "ok":
        return {"status": "failed", "stage": "check", "check": c}
    e = get_agent("llm_enhance").run({**payload, "apply": False})
    return {"status": e["status"], "check": c, "enhance": e}


def run_apply(payload: Dict[str, Any]) -> Dict[str, Any]:
    """步骤 3: + llm_enhance apply (实际调 LLM 改写)."""
    payload = _normalize_payload({**payload, "apply": True})
    print("=" * 60)
    print(f"[3/2] LLM Enhancer (APPLY, model={payload['model']}, concurrency={payload['concurrency']})")
    print("=" * 60)
    c = run_check(payload)
    if c.get("status") != "ok":
        return {"status": "failed", "stage": "check", "check": c}
    e = get_agent("llm_enhance").run(payload)
    return {"status": e["status"], "check": c, "enhance": e}


# ============================================================
# Agent protocol 包装
# ============================================================

class ExtensionAgentPipeline:
    """扩题流水线 Agent — 串联 verify / diversity / llm_enhance 三步."""

    name = "extension_pipeline"
    description = "扩题流水线: verify → diversity_check → llm_enhance (默认 dry_run)"

    def run(self, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        mode = kwargs.get("mode", payload.get("mode", "check"))
        if mode == "check":
            return run_check(payload)
        elif mode == "enhance_dry":
            return run_dry(payload)
        elif mode == "enhance_apply":
            return run_apply(payload)
        else:
            return {"status": "failed", "error": f"unknown mode: {mode}"}


register_agent(ExtensionAgentPipeline())


__all__ = [
    "run_check",
    "run_dry",
    "run_apply",
    "ExtensionAgentPipeline",
    "list_agents",
]
