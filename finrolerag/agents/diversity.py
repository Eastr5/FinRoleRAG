"""DiversityCheckAgent — 多样性检查器 (纯规则, 零 LLM 调用).

职责: 按 (source, domain) 分桶, 检查:
    1. 角色组合多样性
    2. 实体使用频次 (中文公司名 / 英文角色)
    3. 模板句式重复率
    4. role_direction / right_obligation / condition_trigger 分布

判定低多样性的标准 (与源脚本同):
    - 角色组合 ≤ 2 种, 且题量 > 10
    - 模板使用率 > 30%
    - 实体使用率 > 30%
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List

from finrolerag.config.agents import (
    CN_BANK_RE,
    CN_COMPANY_RE,
    EN_ROLES,
)

from .base import Agent
from .registry import register_agent


# ============================================================
# 数据结构
# ============================================================

@dataclass
class DiversityReport:
    total: int = 0
    domain_stats: Dict[str, Any] = field(default_factory=dict)
    low_diversity_domains: List[str] = field(default_factory=list)
    template_overuse: List[Dict] = field(default_factory=list)
    entity_overuse: List[Dict] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "total": self.total,
            "domain_stats": self.domain_stats,
            "low_diversity_domains": self.low_diversity_domains,
            "template_overuse": self.template_overuse,
            "entity_overuse": self.entity_overuse,
            "recommendations": self.recommendations,
        }


# ============================================================
# 核心逻辑
# ============================================================

def _bucket_diversity(qs: List[Dict]) -> Dict:
    """计算单个 bucket 的多样性统计."""
    role_combos = []
    for q in qs:
        roles = tuple(sorted(q.get("hidden_labels", {}).get("roles", [])))
        if roles:
            role_combos.append(roles)
    role_combo_counts = Counter(role_combos)

    entity_counter = Counter()
    for q in qs:
        ctx = q.get("context", "")
        for m in CN_COMPANY_RE.findall(ctx):
            entity_counter[m] += 1
        for role in EN_ROLES:
            if role in ctx:
                entity_counter[role] += 1

    template_counter = Counter()
    for q in qs:
        q_text = q.get("question", "")
        template = _normalize_question(q_text)
        template_counter[template] += 1

    rd_counter = Counter(q.get("hidden_labels", {}).get("role_direction", "") for q in qs)
    ro_counter = Counter(q.get("hidden_labels", {}).get("right_obligation") for q in qs)
    ct_counter = Counter(q.get("hidden_labels", {}).get("condition_trigger") for q in qs)

    top_entities = entity_counter.most_common(5)
    top_template = template_counter.most_common(1)
    return {
        "total": len(qs),
        "role_combo_count": len(role_combo_counts),
        "top_role_combos": role_combo_counts.most_common(3),
        "entity_count": len(entity_counter),
        "top_entities": top_entities,
        "top_entity_count": top_entities[0][1] if top_entities else 0,
        "template_count": len(template_counter),
        "top_template": top_template[0][0] if top_template else "",
        "top_template_count": top_template[0][1] if top_template else 0,
        "role_direction_count": len(rd_counter),
        "top_role_directions": rd_counter.most_common(3),
        "right_obligation_dist": dict(ro_counter),
        "condition_trigger_dist": dict(ct_counter),
    }


def _normalize_question(q: str) -> str:
    """规范化问题文本用于模板匹配."""
    q = CN_COMPANY_RE.sub("{公司}", q)
    q = CN_BANK_RE.sub("{银行}", q)
    q = re.sub(r"\d+", "{N}", q)
    for role in EN_ROLES:
        q = q.replace(role, "{Role}")
    return q[:80]


def check_diversity(questions: List[Dict]) -> DiversityReport:
    """检查数据集多样性."""
    report = DiversityReport()
    report.total = len(questions)

    by_bucket = defaultdict(list)
    for q in questions:
        key = (q.get("source"), q.get("domain"))
        by_bucket[key].append(q)

    for (source, domain), qs in by_bucket.items():
        stats = _bucket_diversity(qs)
        key = f"{source}/{domain}"
        report.domain_stats[key] = stats

        if stats["role_combo_count"] <= 2 and len(qs) > 10:
            report.low_diversity_domains.append(key)
            report.recommendations.append(
                f"{key}: role 组合仅 {stats['role_combo_count']} 种, 建议扩展更多角色组合"
            )
        if stats["top_entity_count"] > stats["total"] * 0.3:
            report.entity_overuse.append({
                "bucket": key,
                "top_entities": stats["top_entities"][:5],
                "top_count": stats["top_entity_count"],
                "total": stats["total"],
            })
            report.recommendations.append(
                f"{key}: 实体 {stats['top_entities'][:3]} 出现 {stats['top_entity_count']} 次, "
                f"占 {stats['top_entity_count']/stats['total']*100:.1f}%, 建议增加实体多样性"
            )
        if stats["top_template_count"] > stats["total"] * 0.3:
            report.template_overuse.append({
                "bucket": key,
                "top_template": stats["top_template"][:80] + "...",
                "count": stats["top_template_count"],
                "total": stats["total"],
            })
            report.recommendations.append(
                f"{key}: 模板 '{stats['top_template'][:30]}...' 出现 {stats['top_template_count']} 次, 建议扩展句式"
            )
    return report


# ============================================================
# Agent protocol 包装
# ============================================================

class DiversityCheckAgent:
    """多样性检查 Agent — 纯规则, 不消耗 API 配额."""

    name = "diversity_check"
    description = "数据集多样性检查: 角色组合 / 实体频次 / 模板句式 / 标签分布"

    def run(self, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        input_dir: str = payload["input_dir"]
        diversity_out: str = payload.get(
            "diversity_report", "results/phase3/diversity_report.json"
        )
        diversity_reports: Dict[str, Any] = {}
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
            dr = check_diversity(data)
            diversity_reports[fn] = dr.to_dict()
            print(f"[AGENT/diversity] {fn}: low_div={len(dr.low_diversity_domains)}, "
                  f"tpl_overuse={len(dr.template_overuse)}, "
                  f"ent_overuse={len(dr.entity_overuse)}")
        os.makedirs(os.path.dirname(diversity_out), exist_ok=True)
        with open(diversity_out, "w", encoding="utf-8") as f_out:
            json.dump(diversity_reports, f_out, ensure_ascii=False, indent=2)
        return {
            "status": "ok",
            "summary": {
                "files": len(diversity_reports),
                "total_questions": sum(r["total"] for r in diversity_reports.values()),
                "low_diversity_domains": sum(
                    len(r["low_diversity_domains"]) for r in diversity_reports.values()
                ),
                "entity_overuse": sum(
                    len(r["entity_overuse"]) for r in diversity_reports.values()
                ),
                "template_overuse": sum(
                    len(r["template_overuse"]) for r in diversity_reports.values()
                ),
            },
            "output": diversity_out,
        }


register_agent(DiversityCheckAgent())


__all__ = [
    "DiversityReport",
    "check_diversity",
    "DiversityCheckAgent",
]
