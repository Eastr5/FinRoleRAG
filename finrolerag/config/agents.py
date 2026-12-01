"""Agent 模块配置.

集中管理数据质检与多样性检查规则:
- 数据 schema 必填字段 / hidden_labels 子字段
- 长度规则 (Mini-FinRoleEval 设计为短答题场景)
- 各 source 允许的 domain 集合
- right_obligation 合法值
- 模板痕迹正则
- 中文公司名 / 英文角色名 (多样性检查器用)
"""
from __future__ import annotations

import re
from typing import Dict, FrozenSet, List, Tuple

# ============================================================
# 题目 schema
# ============================================================

REQUIRED_FIELDS: List[str] = [
    "id", "domain", "source", "context", "question", "golden_answer", "hidden_labels",
]

REQUIRED_LABELS: List[str] = [
    "role_sensitive", "right_obligation", "condition_trigger", "roles",
]

# Mini-FinRoleEval 设计为短答题场景
LENGTH_RULES: Dict[str, Tuple[int, int]] = {
    "context":       (15, 1500),  # 最短 15 字
    "question":      (8,  500),
    "golden_answer": (5,  800),
}

VALID_DOMAINS: Dict[str, FrozenSet[str]] = {
    "cuad":     frozenset({"contract"}),
    "fr2kg":    frozenset({
        "guarantee", "factoring", "leasing", "control", "banking", "securities", "insurance",
    }),
    "omnieval": frozenset({
        "general", "banking_regulation", "monetary_policy", "securities_law",
        "insurance_regulation", "stock_market", "macroeconomics", "financial_institutions",
    }),
    "selfbuilt": frozenset({
        "guarantee", "factoring", "leasing", "control", "banking", "securities", "insurance",
    }),
}

VALID_RIGHT_OBLIGATION: FrozenSet[str] = frozenset({"right", "obligation", "both", "none"})

# 模板痕迹: 形如 {xxx} 的占位符未替换
TEMPLATE_PATTERN = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


# ============================================================
# 多样性检查器用 — 实体识别
# ============================================================

# 中文公司名: "甲公司" / "乙公司" / "丙公司" / ...
CN_COMPANY_RE = re.compile(r"[甲乙丙丁戊己庚辛壬癸]公司")

# 中文银行: 工商 / 建设 / 中国 / 农业 / 招商 / 浦发 / 中信 / 光大 / 平安
CN_BANK_RE = re.compile(
    r"[工建中农招浦中信光平]行|[工建中农招浦中信光大]行"
)

# 英文角色 (金融场景常用)
EN_ROLES: List[str] = [
    "Lender", "Borrower", "Guarantor", "Seller", "Buyer", "Factor",
    "Lessor", "Lessee", "Licensor", "Licensee", "Investor", "Company", "Agent",
]


# ============================================================
# Agent 流水线默认值
# ============================================================

DEFAULT_MAX_CANDIDATES: int = 30
DEFAULT_CONCURRENCY: int = 2
DEFAULT_MODEL: str = "yy_glm"


__all__ = [
    "REQUIRED_FIELDS",
    "REQUIRED_LABELS",
    "LENGTH_RULES",
    "VALID_DOMAINS",
    "VALID_RIGHT_OBLIGATION",
    "TEMPLATE_PATTERN",
    "CN_COMPANY_RE",
    "CN_BANK_RE",
    "EN_ROLES",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_CONCURRENCY",
    "DEFAULT_MODEL",
]
