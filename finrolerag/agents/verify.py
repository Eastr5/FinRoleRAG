"""VerifyAgent — 质量验证器 (纯规则, 零 LLM 调用).

职责: 检查数据集每道题:
    - schema 合规性 (必填字段 / hidden_labels 子字段)
    - 长度规则 (context / question / golden_answer)
    - id 唯一性
    - 模板痕迹 (残留 {xxx} 占位符)
    - domain 合法性
    - 角色一致性 (role_sensitive=false 时 roles/right_obligation 应为空)

与原脚本差异:
    - 硬编码移到 finrolerag.config.agents
    - 路径由 caller 传入 (不读 sys.argv)
    - 包装为 Agent protocol, 注册到 AGENT_REGISTRY
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from finrolerag.config.agents import (
    LENGTH_RULES,
    REQUIRED_FIELDS,
    REQUIRED_LABELS,
    TEMPLATE_PATTERN,
    VALID_DOMAINS,
    VALID_RIGHT_OBLIGATION,
)

from .base import Agent
from .registry import register_agent


# ============================================================
# 数据结构 (来自源 verifier.py)
# ============================================================

@dataclass
class Issue:
    qid: str
    severity: str  # "error" | "warning" | "info"
    category: str
    message: str


@dataclass
class VerificationReport:
    total: int = 0
    passed: int = 0
    errors: int = 0
    warnings: int = 0
    issues: List[Issue] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def add(self, issue: Issue) -> None:
        self.issues.append(issue)
        if issue.severity == "error":
            self.errors += 1
        elif issue.severity == "warning":
            self.warnings += 1

    def to_dict(self) -> Dict:
        return {
            "total": self.total,
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "issues_by_category": dict(Counter(i.category for i in self.issues)),
            "issues": [
                {"qid": i.qid, "severity": i.severity, "category": i.category, "message": i.message}
                for i in self.issues
            ],
            "stats": self.stats,
        }


# ============================================================
# 核心逻辑 (从源 verifier.py 翻译)
# ============================================================

def _verify_one(q: Dict, qid: str, report: VerificationReport) -> None:
    """检查单道题."""
    # 必填字段
    for field_name in REQUIRED_FIELDS:
        if field_name not in q:
            report.add(Issue(qid, "error", "missing_field", f"缺少必填字段: {field_name}"))
            return  # 后续检查依赖此字段

    labels = q.get("hidden_labels", {})
    if not isinstance(labels, dict):
        report.add(Issue(qid, "error", "invalid_labels", "hidden_labels 必须为 dict"))
        return
    for lf in REQUIRED_LABELS:
        if lf not in labels:
            report.add(Issue(qid, "error", "missing_label", f"缺少 hidden_labels.{lf}"))

    # 长度
    for field_name, (lo, hi) in LENGTH_RULES.items():
        val = q.get(field_name, "")
        n = len(val) if val else 0
        if n < lo:
            report.add(Issue(qid, "warning", "too_short", f"{field_name} 长度 {n} < {lo}"))
        elif n > hi:
            report.add(Issue(qid, "warning", "too_long", f"{field_name} 长度 {n} > {hi}"))

    # domain 合法性
    source = q.get("source")
    domain = q.get("domain")
    if source in VALID_DOMAINS and domain not in VALID_DOMAINS[source]:
        report.add(Issue(qid, "warning", "invalid_domain",
                         f"domain={domain} 不在 source={source} 的合法域中"))

    # right_obligation 合法值
    ro = labels.get("right_obligation")
    if ro and ro not in VALID_RIGHT_OBLIGATION:
        report.add(Issue(qid, "error", "invalid_ro", f"right_obligation={ro} 不合法"))

    # 模板痕迹
    for field_name in ["context", "question", "golden_answer"]:
        val = q.get(field_name, "")
        if val and TEMPLATE_PATTERN.search(val):
            report.add(Issue(qid, "error", "template_artifact",
                             f"{field_name} 残留模板占位符: {TEMPLATE_PATTERN.search(val).group()}"))

    # role_sensitive 一致性
    if labels.get("role_sensitive") is False:
        if labels.get("roles") and len(labels.get("roles", [])) > 0:
            report.add(Issue(qid, "warning", "role_inconsistency",
                             "role_sensitive=false 但 roles 非空"))
        if labels.get("right_obligation") not in (None, "none"):
            report.add(Issue(qid, "warning", "ro_inconsistency",
                             "role_sensitive=false 但 right_obligation 不为 none"))

    # id 格式
    if not re.match(r"^(cuad|fr2kg|omnieval|selfbuilt)_[a-z_]+_?[a-z]*\d+$", qid):
        report.add(Issue(qid, "info", "id_format", f"id 格式可能不规范: {qid}"))


def _compute_stats(questions: List[Dict], duplicate_ids: Dict) -> Dict:
    """计算数据集统计."""
    stats = {
        "by_source": dict(Counter(q.get("source", "unknown") for q in questions)),
        "by_domain": dict(Counter(q.get("domain", "unknown") for q in questions)),
        "role_sensitive": dict(Counter(
            q.get("hidden_labels", {}).get("role_sensitive") for q in questions
        )),
        "right_obligation": dict(Counter(
            q.get("hidden_labels", {}).get("right_obligation") for q in questions
        )),
        "condition_trigger": dict(Counter(
            q.get("hidden_labels", {}).get("condition_trigger") for q in questions
        )),
        "duplicate_ids": len(duplicate_ids),
    }
    for field_name in ["context", "question", "golden_answer"]:
        lens = [len(q.get(field_name, "")) for q in questions if q.get(field_name)]
        if lens:
            stats[f"len_{field_name}"] = {
                "min": min(lens),
                "max": max(lens),
                "avg": sum(lens) // len(lens),
            }
    stats["unique_ids"] = len(set(q.get("id", "") for q in questions))
    return stats


def verify_dataset(questions: List[Dict]) -> VerificationReport:
    """验证整个数据集. (与源 verifier.verify_dataset 同形)."""
    report = VerificationReport()
    report.total = len(questions)
    id_counts = Counter(q.get("id", "") for q in questions)
    duplicate_ids = {i: c for i, c in id_counts.items() if c > 1}
    for q in questions:
        qid = q.get("id", "<missing>")
        _verify_one(q, qid, report)
        if qid in duplicate_ids:
            report.add(Issue(qid, "error", "duplicate_id",
                             f"id {qid} 出现 {duplicate_ids[qid]} 次"))
    report.passed = report.total - report.errors
    report.stats = _compute_stats(questions, duplicate_ids)
    return report


# ============================================================
# Agent protocol 包装
# ============================================================

class VerifyAgent:
    """质量验证 Agent — 纯规则, 不消耗 API 配额."""

    name = "verify"
    description = "数据集质量验证: 必填字段/长度/id唯一性/模板痕迹/domain 合法性/角色一致性"

    def run(self, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        input_dir: str = payload["input_dir"]
        quality_out: str = payload.get("quality_report", "results/phase3/quality_report.json")
        quality_reports: Dict[str, Any] = {}
        if not os.path.isdir(input_dir):
            return {"status": "failed", "error": f"input dir not found: {input_dir}"}
        for fn in sorted(os.listdir(input_dir)):
            if not fn.endswith(".json") or "schema" in fn:
                continue
            path = os.path.join(input_dir, fn)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue
            qr = verify_dataset(data)
            quality_reports[fn] = qr.to_dict()
            print(f"[AGENT/verify] {fn}: total={qr.total}, "
                  f"errors={qr.errors}, warnings={qr.warnings}, passed={qr.passed}")
        os.makedirs(os.path.dirname(quality_out), exist_ok=True)
        with open(quality_out, "w", encoding="utf-8") as f:
            json.dump(quality_reports, f, ensure_ascii=False, indent=2)
        return {
            "status": "ok",
            "summary": {
                "files": len(quality_reports),
                "total_questions": sum(r["total"] for r in quality_reports.values()),
                "total_errors": sum(r["errors"] for r in quality_reports.values()),
                "total_warnings": sum(r["warnings"] for r in quality_reports.values()),
            },
            "output": quality_out,
        }


register_agent(VerifyAgent())


__all__ = [
    "Issue",
    "VerificationReport",
    "verify_dataset",
    "VerifyAgent",
]
