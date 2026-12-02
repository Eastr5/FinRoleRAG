"""
RoleAwareRetriever (迁移自 scripts/phase2_role_structured/role_aware_retrieval.py).

集成数据加载工具 (原 scripts/phase2_role_structured/utils.py) — 旧 utils.py 在原仓库不存在,
这里用 build_role_graph.py 中的 load_hyperedges, 并新建 load_graph 工具.

检索策略:
1. 关键词匹配 (5 维加权评分)
2. 语义相似度 (embedding 向量检索)
3. 图遍历多跳 (role_graph 遍历)
4. 自适应权重 (根据问题类型动态调整)
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from typing import Any

import math

import numpy as np

# ============================================================
# 数据加载工具 (替代 phase2_role_structured/utils.py)
# ============================================================


def load_hyperedges(filepath: str) -> list[dict[str, Any]]:
    """加载超边数据."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("hyperedges", [])


def load_graph(filepath: str) -> dict[str, Any]:
    """加载角色关系图."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(dataset_name: str, data_dir: str) -> list[dict[str, Any]]:
    """加载单个数据集 (cuad / fr2kg / omnieval / selfbuilt)."""
    import os
    candidates = [
        f"{dataset_name}_contract_role_qa.json",
        f"{dataset_name}_financial_relation_qa.json",
        f"{dataset_name}_multihop_control_qa.json",
        f"{dataset_name}_guarantee_factoring_leasing_qa.json",
    ]
    for cand in candidates:
        path = os.path.join(data_dir, cand)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    item["_source_dataset"] = dataset_name
                return data
    return []


def load_all_datasets(
    data_dir: str, include_omnieval: bool = True
) -> list[dict[str, Any]]:
    """加载所有数据集."""
    datasets = ["cuad", "fr2kg", "selfbuilt"]
    if include_omnieval:
        datasets.append("omnieval")
    all_questions: list[dict[str, Any]] = []
    for ds in datasets:
        all_questions.extend(load_dataset(ds, data_dir))
    return all_questions


def parse_json_response(response: str) -> Any:
    """从 LLM 响应中提取 JSON 对象 (容错)."""
    if not response:
        return None
    text = response.strip()
    # 尝试直接解析
    try:
        return json.loads(text)
    except Exception:
        pass
    # 尝试提取 ```json ... ``` 块
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # 尝试提取第一个 {...} 块
    m = re.search(r"\{[\s\S]+\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # 尝试提取第一个 [...] 块
    m = re.search(r"\[[\s\S]+\]", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


# ============================================================
# RoleAwareRetriever
# ============================================================

ROLE_ALIAS_MAP: dict[str, list[str]] = {
    "lender": ["lender", "贷款人", "债权人", "银行", "creditor"],
    "borrower": ["borrower", "借款人", "债务人", "debtor"],
    "guarantor": ["guarantor", "保证人", "担保人"],
    "subrogee": ["subrogee", "代位权人"],
    "pledgor": ["pledgor", "出质人", "抵押人", "mortgagor"],
    "pledgee": ["pledgee", "质权人", "抵押权人", "mortgagee", "secured party"],
    "factor": ["factor", "保理商", "export factor", "import factor"],
    "supplier": ["supplier", "供应商", "卖方", "seller"],
    "debtor_party": ["debtor", "买方", "进口商", "importer"],
    "lessor": ["lessor", "出租人"],
    "lessee": ["lessee", "承租人"],
    "shareholder": ["shareholder", "股东", "controlling shareholder", "actual controller"],
    "investor": ["investor", "投资者", "投资人"],
    "insurer": ["insurer", "保险人", "保险公司"],
    "insured": ["insured", "被保险人"],
    "beneficiary": ["beneficiary", "受益人"],
}


class RoleAwareRetriever:
    """
    角色感知检索器 (优化版).

    检索策略:
    1. 关键词匹配 (5 维加权评分)
    2. 语义相似度 (embedding 向量检索)
    3. 图遍历多跳 (role_graph 遍历)
    4. 自适应权重 (根据问题类型动态调整)
    """

    def __init__(
        self,
        hyperedges: list[dict[str, Any]],
        graph: dict[str, Any] | None = None,
        use_semantic: bool = True,
        use_graph: bool = True,
        use_direction: bool = False,
        use_structure_aware: bool = False,
        structure_alpha: float = 0.5,
    ) -> None:
        self.hyperedges = hyperedges
        self.graph = graph or {}
        self.use_semantic = use_semantic
        self.use_graph = use_graph
        self.use_direction = use_direction
        self.use_structure_aware = use_structure_aware
        self._structure_alpha = structure_alpha

        # 索引
        self.entity_index: dict[str, list[int]] = defaultdict(list)
        self.role_index: dict[str, list[int]] = defaultdict(list)
        self.action_index: dict[str, list[int]] = defaultdict(list)
        self.domain_index: dict[str, list[int]] = defaultdict(list)
        self.direction_index: dict[str, list[int]] = defaultdict(list)
        self.he_id_to_idx: dict[str, int] = {}
        self.entity_to_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.transition_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._directional_info: list[dict[str, Any]] = []

        for i, he in enumerate(hyperedges):
            entity = he.get("entity", "").lower()
            role = he.get("role", "").lower()
            action = he.get("action", "").lower()
            domain = he.get("domain", "").lower()
            he_id = he.get("hyperedge_id", "")
            direction_info = self._build_directional_info(he)
            self._directional_info.append(direction_info)

            if entity:
                self.entity_index[entity].append(i)
            if role:
                self.role_index[role].append(i)
            if action:
                for keyword in self._extract_keywords(action):
                    self.action_index[keyword].append(i)
            if domain:
                self.domain_index[domain].append(i)
            for signature in direction_info["signatures"]:
                self.direction_index[signature].append(i)
            if he_id:
                self.he_id_to_idx[he_id] = i

        self._build_graph_indices()

        # 预计算超边关键词
        self._hyperedge_keywords: list[set[str]] = []
        for he in hyperedges:
            action = he.get("action", "").lower()
            self._hyperedge_keywords.append(self._extract_keywords(action))

        # 语义检索: embedding 缓存 (延迟初始化)
        self._hyperedge_embeddings: list[list[float]] | None = None
        self._hyperedge_texts: list[str] | None = None

        # 预计算实体全局频率 (用于 HyperGraphPro 式 entity distinctiveness)
        self._entity_global_freq: dict[str, int] = defaultdict(int)
        for he in hyperedges:
            entity = he.get("entity", "").lower()
            if entity:
                self._entity_global_freq[entity] += 1
            counterparty = he.get("counterparty", "").lower()
            if counterparty:
                self._entity_global_freq[counterparty] += 1

    def _build_graph_indices(self) -> None:
        """从 role_graph 构建快速查询索引."""
        if not self.graph:
            return
        for edge in self.graph.get("edges", []):
            src = edge.get("source", "")
            tgt = edge.get("target", "")
            if src:
                self.entity_to_edges[src.lower()].append(edge)
            if tgt:
                self.entity_to_edges[tgt.lower()].append(edge)
        for t in self.graph.get("transition_paths", []):
            entity = t.get("entity", "")
            if entity:
                self.transition_by_entity[entity.lower()].append(t)

    def _extract_keywords(self, text: str) -> set[str]:
        """从文本提取关键词."""
        text = re.sub(r"[^\w\s\u4e00-\u9fff]", " ", text)
        words: set[str] = set()
        for w in text.split():
            if len(w) >= 2:
                words.add(w.lower())
        chinese_chars = re.findall(r"[\u4e00-\u9fff]+", text)
        for chars in chinese_chars:
            for i in range(len(chars) - 1):
                words.add(chars[i : i + 2])
        return words

    def _normalize_role(self, text: str) -> str:
        """将角色别名归一化为统一角色名."""
        text_lower = (text or "").lower()
        for canonical, aliases in ROLE_ALIAS_MAP.items():
            if canonical in text_lower:
                return canonical
            for alias in aliases:
                if alias.lower() in text_lower:
                    return canonical
        return text_lower.strip()

    def _infer_roles_from_text(self, text: str) -> set[str]:
        """从自由文本中提取可能出现的角色."""
        text_lower = (text or "").lower()
        roles: set[str] = set()
        for canonical, aliases in ROLE_ALIAS_MAP.items():
            if canonical in text_lower:
                roles.add(canonical)
                continue
            for alias in aliases:
                if alias.lower() in text_lower:
                    roles.add(canonical)
                    break
        return roles

    def _infer_relation_label(self, hyperedge: dict[str, Any]) -> str:
        """从动作/权利义务中抽取粗粒度方向关系标签."""
        action = hyperedge.get("action", "").lower()
        right_or_obligation = hyperedge.get("right_or_obligation", "").lower()
        transition = str(hyperedge.get("role_transition", "")).lower()

        if any(k in action for k in ["claim", "追偿", "主张", "enforce"]):
            return "claim"
        if any(k in action for k in ["pay", "repay", "代偿", "偿还", "付款"]):
            return "payment"
        if any(k in action for k in ["collect", "收款", "receive"]):
            return "collection"
        if any(k in action for k in ["deliver", "交付", "return", "归还"]):
            return "delivery"
        if any(k in action for k in ["transfer", "转让", "assign"]):
            return "transfer"
        if any(k in action for k in ["lease", "租赁", "use", "使用"]):
            return "lease"
        if any(k in transition for k in ["subrogee", "代位"]):
            return "transition"
        if right_or_obligation:
            return right_or_obligation
        return "related_to"

    def _build_directional_info(self, hyperedge: dict[str, Any]) -> dict[str, Any]:
        """为超边构造 source_role -> target_role : relation 形式的方向信息."""
        source_role = self._normalize_role(hyperedge.get("role", ""))
        target_roles = self._infer_roles_from_text(hyperedge.get("counterparty", ""))
        transition = hyperedge.get("role_transition")
        relation_label = self._infer_relation_label(hyperedge)

        if isinstance(transition, dict) and transition.get("to"):
            target_roles.add(self._normalize_role(transition.get("to", "")))

        target_roles.discard("")
        target_roles.discard(source_role)

        signatures: list[str] = []
        if target_roles:
            for target_role in sorted(target_roles):
                signatures.append(f"{source_role}->{target_role}:{relation_label}")
        else:
            signatures.append(f"{source_role}:{relation_label}")

        return {
            "source_role": source_role,
            "target_roles": sorted(target_roles),
            "relation_label": relation_label,
            "signatures": signatures,
        }

    # ============================================================
    # 语义检索
    # ============================================================

    def _get_hyperedge_texts(self) -> list[str]:
        """为每个超边构建用于 embedding 的文本."""
        if self._hyperedge_texts is not None:
            return self._hyperedge_texts

        self._hyperedge_texts = []
        for i, he in enumerate(self.hyperedges):
            parts = [
                he.get("entity", ""),
                he.get("role", ""),
                he.get("action", ""),
                he.get("right_or_obligation", ""),
                he.get("condition", ""),
                he.get("counterparty", ""),
                he.get("domain", ""),
            ]
            transition = he.get("role_transition")
            if transition and isinstance(transition, dict):
                parts.append(transition.get("from", ""))
                parts.append(transition.get("to", ""))
                parts.append(transition.get("trigger", ""))
            if self.use_direction and i < len(self._directional_info):
                direction_info = self._directional_info[i]
                parts.append(direction_info.get("source_role", ""))
                parts.extend(direction_info.get("target_roles", []))
                parts.append(direction_info.get("relation_label", ""))
            source_text = he.get("source_text", "")
            if source_text:
                parts.append(source_text[:200])

            text = " ".join(p for p in parts if p)
            self._hyperedge_texts.append(text)

        return self._hyperedge_texts

    def _build_embeddings(self) -> None:
        """构建超边 embedding 矩阵 (延迟初始化)."""
        if self._hyperedge_embeddings is not None:
            return
        try:
            from finrolerag.eval.semantic import get_embeddings_batch  # type: ignore

            texts = self._get_hyperedge_texts()
            self._hyperedge_embeddings = get_embeddings_batch(texts, batch_size=32)
            emb_matrix = np.array(self._hyperedge_embeddings, dtype=np.float32)
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._emb_matrix = emb_matrix / norms
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] Failed to build embeddings: {exc}")
            print("  Falling back to keyword-only retrieval")
            self._hyperedge_embeddings = None
            self.use_semantic = False

    def _semantic_search(
        self, query: str, top_k: int = 20
    ) -> list[tuple[int, float]]:
        """语义检索: 返回 [(hyperedge_idx, similarity_score), ...]."""
        if not self.use_semantic or self._hyperedge_embeddings is None:
            return []
        try:
            from finrolerag.eval.semantic import get_embedding  # type: ignore

            query_emb = np.array(get_embedding(query), dtype=np.float32)
            query_norm = float(np.linalg.norm(query_emb))
            if query_norm == 0:
                return []
            query_emb = query_emb / query_norm

            similarities = self._emb_matrix @ query_emb
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [
                (int(idx), float(similarities[idx]))
                for idx in top_indices
                if similarities[idx] > 0.1
            ]
        except Exception:  # noqa: BLE001
            return []

    # ============================================================
    # 图遍历多跳
    # ============================================================

    def graph_traverse(
        self, start_entities: set[str], max_hops: int = 2
    ) -> list[dict[str, Any]]:
        """从起始实体出发, 沿角色关系图遍历获取相关超边."""
        if not self.graph or not self.entity_to_edges:
            return []

        visited: set[str] = set(e.lower() for e in start_entities)
        current_entities = set(visited)
        related_hyperedge_indices: set[int] = set()

        for _ in range(max_hops):
            next_entities: set[str] = set()
            for entity in current_entities:
                edges = self.entity_to_edges.get(entity, [])
                for edge in edges:
                    src = edge.get("source", "").lower()
                    tgt = edge.get("target", "").lower()
                    neighbor = tgt if src == entity else src
                    if neighbor and neighbor not in visited:
                        next_entities.add(neighbor)
                    he_id = edge.get("hyperedge_id", "")
                    if he_id and he_id in self.he_id_to_idx:
                        related_hyperedge_indices.add(self.he_id_to_idx[he_id])
            visited.update(next_entities)
            current_entities = next_entities
            if not current_entities:
                break

        return [
            self.hyperedges[i]
            for i in related_hyperedge_indices
            if i < len(self.hyperedges)
        ]

    def find_transitions(self, entities: set[str]) -> list[dict[str, Any]]:
        """查找实体相关的角色转换路径."""
        if not self.transition_by_entity:
            return []
        transitions: list[dict[str, Any]] = []
        for entity in entities:
            entity_lower = entity.lower()
            for t in self.transition_by_entity.get(entity_lower, []):
                transitions.append(t)
        return transitions

    # ============================================================
    # LLM Query 理解
    # ============================================================

    async def llm_extract_query_info(
        self, question: str, context: str = ""
    ) -> dict[str, Any]:
        """用 LLM 从问题中提取结构化查询信息."""
        try:
            from finrolerag.llm.client import call_llm_with_retry  # type: ignore
            from finrolerag.prompts.role_hyperedge import (  # type: ignore
                QUERY_UNDERSTANDING_PROMPT,
            )

            prompt = QUERY_UNDERSTANDING_PROMPT.format(question=question)
            response = await call_llm_with_retry(
                prompt, temperature=0.1, preferred_model="yy_glm"
            )
            result = parse_json_response(response)
            if result and isinstance(result, dict):
                return {
                    "entities": set(result.get("entities", [])),
                    "roles": set(r.lower() for r in result.get("roles", [])),
                    "actions": set(a.lower() for a in result.get("actions", [])),
                    "conditions": set(c.lower() for c in result.get("conditions", [])),
                    "domains": set(d.lower() for d in result.get("domains", [])),
                    "query_type": result.get("query_type", "single_hop"),
                    "key_relations": result.get("key_relations", []),
                }
        except Exception:  # noqa: BLE001
            pass
        return self.extract_query_info(question, context)

    # ============================================================
    # 关键词提取 (fallback)
    # ============================================================

    def extract_query_info(
        self, question: str, context: str = ""
    ) -> dict[str, Any]:
        """从问题中提取查询信息 (关键词匹配版)."""
        question_lower = question.lower()
        context_lower = context.lower() if context else ""
        full_text = question_lower + " " + context_lower

        info: dict[str, Any] = {
            "entities": set(),
            "roles": set(),
            "actions": set(),
            "conditions": set(),
            "domains": set(),
            "key_relations": [],
            "query_type": "single_hop",
        }

        for entity in self.entity_index.keys():
            if entity in full_text:
                info["entities"].add(entity)

        role_keywords: dict[str, list[str]] = {
            "lender": ["lender", "贷款人", "债权人", "银行"],
            "borrower": ["borrower", "借款人", "债务人"],
            "guarantor": ["guarantor", "保证人", "担保人"],
            "subrogee": ["subrogee", "代位权人"],
            "pledgor": ["pledgor", "出质人", "抵押人"],
            "pledgee": ["pledgee", "质权人", "抵押权人"],
            "factor": ["factor", "保理商"],
            "supplier": ["supplier", "供应商", "卖方"],
            "debtor": ["debtor", "买方", "债务人"],
            "lessor": ["lessor", "出租人"],
            "lessee": ["lessee", "承租人"],
            "parent_company": ["parent", "母公司"],
            "subsidiary": ["subsidiary", "子公司"],
            "shareholder": ["shareholder", "股东"],
            "investor": ["investor", "投资者", "投资人"],
            "bank": ["bank", "银行"],
            "insurer": ["insurer", "保险人", "保险公司"],
            "policyholder": ["policyholder", "投保人"],
            "insured": ["insured", "被保险人"],
            "beneficiary": ["beneficiary", "受益人"],
        }
        for role, keywords in role_keywords.items():
            for kw in keywords:
                if kw in full_text:
                    info["roles"].add(role)
                    break

        for action_kw in self.action_index.keys():
            if action_kw in full_text:
                info["actions"].add(action_kw)

        condition_keywords = [
            "if", "when", "after", "before", "若", "如果", "当", "条件", "触发",
            "违约", "到期", "逾期", "default",
        ]
        for kw in condition_keywords:
            if kw in full_text:
                info["conditions"].add(kw)

        domain_keywords: dict[str, list[str]] = {
            "guarantee": ["guarantee", "保证", "担保"],
            "factoring": ["factoring", "保理"],
            "leasing": ["lease", "leasing", "租赁"],
            "control": ["control", "控股", "母公司", "子公司"],
            "securities": ["securities", "债券", "股票", "证券"],
            "banking": ["banking", "bank", "信用证", "保函"],
            "insurance": ["insurance", "保险"],
        }
        for dom, keywords in domain_keywords.items():
            for kw in keywords:
                if kw in full_text:
                    info["domains"].add(dom)

        if "lender" in info["roles"] and "borrower" in info["roles"]:
            info["key_relations"].append("lender-borrower")
        if "guarantor" in info["roles"] and "lender" in info["roles"]:
            info["key_relations"].append("guarantor-lender")
        if "lessor" in info["roles"] and "lessee" in info["roles"]:
            info["key_relations"].append("lessor-lessee")
        if "factor" in info["roles"] and "supplier" in info["roles"]:
            info["key_relations"].append("factor-supplier")

        multi_hop_indicators = [
            "之后", "然后", "after", "then", "接着", "下一步", "谁", "whom", "which",
        ]
        transition_indicators = ["变成", "转换", "become", "transform", "代位", "subrogat"]
        if any(ind in full_text for ind in multi_hop_indicators):
            info["query_type"] = "multi_hop"
        elif any(ind in full_text for ind in transition_indicators):
            info["query_type"] = "role_transition"
        return info

    # ============================================================
    # 自适应评分权重
    # ============================================================

    def _get_adaptive_weights(self, query_info: dict[str, Any]) -> dict[str, float]:
        """根据问题类型动态调整评分权重."""
        query_type = query_info.get("query_type", "single_hop")
        has_conditions = len(query_info.get("conditions", set())) > 0
        has_roles = len(query_info.get("roles", set())) > 0

        weights: dict[str, float] = {
            "entity": 0.30,
            "role": 0.25,
            "action": 0.20,
            "condition": 0.15,
            "domain": 0.10,
        }
        if self.use_direction:
            weights = {
                "entity": 0.25,
                "role": 0.20,
                "action": 0.18,
                "condition": 0.12,
                "domain": 0.10,
                "direction": 0.15,
            }
        if query_type == "role_transition":
            weights = (
                {
                    "entity": 0.20,
                    "role": 0.25,
                    "action": 0.12,
                    "condition": 0.23,
                    "domain": 0.10,
                    "direction": 0.20,
                }
                if self.use_direction
                else {
                    "entity": 0.20,
                    "role": 0.30,
                    "action": 0.15,
                    "condition": 0.25,
                    "domain": 0.10,
                }
            )
        elif query_type == "multi_hop":
            weights = (
                {
                    "entity": 0.18,
                    "role": 0.25,
                    "action": 0.12,
                    "condition": 0.15,
                    "domain": 0.12,
                    "direction": 0.18,
                }
                if self.use_direction
                else {
                    "entity": 0.20,
                    "role": 0.30,
                    "action": 0.15,
                    "condition": 0.20,
                    "domain": 0.15,
                }
            )
        elif has_conditions:
            weights = (
                {
                    "entity": 0.22,
                    "role": 0.20,
                    "action": 0.13,
                    "condition": 0.22,
                    "domain": 0.08,
                    "direction": 0.15,
                }
                if self.use_direction
                else {
                    "entity": 0.25,
                    "role": 0.25,
                    "action": 0.15,
                    "condition": 0.25,
                    "domain": 0.10,
                }
            )
        elif has_roles:
            weights = (
                {
                    "entity": 0.22,
                    "role": 0.28,
                    "action": 0.15,
                    "condition": 0.08,
                    "domain": 0.07,
                    "direction": 0.20,
                }
                if self.use_direction
                else {
                    "entity": 0.25,
                    "role": 0.35,
                    "action": 0.20,
                    "condition": 0.10,
                    "domain": 0.10,
                }
            )
        return weights

    def _score_direction_match(
        self, idx: int, query_info: dict[str, Any]
    ) -> float:
        """基于 source_role -> target_role : relation 的方向匹配评分."""
        if not self.use_direction or not (0 <= idx < len(self._directional_info)):
            return 0.0
        direction_info = self._directional_info[idx]
        query_roles = set(query_info.get("roles", set()))
        query_actions = set(query_info.get("actions", set()))
        query_type = query_info.get("query_type", "single_hop")

        source_role = direction_info.get("source_role", "")
        target_roles = set(direction_info.get("target_roles", []))
        relation_label = direction_info.get("relation_label", "")

        score = 0.0
        if source_role and source_role in query_roles:
            score += 0.6
        if target_roles and (target_roles & query_roles):
            score += 0.3
        if relation_label:
            relation_keywords = self._extract_keywords(relation_label)
            if relation_keywords & query_actions:
                score += 0.1
        if query_type == "role_transition" and relation_label == "transition":
            score += 0.2
        return min(1.0, score)

    def score_hyperedge(
        self,
        hyperedge: dict[str, Any],
        query_info: dict[str, Any],
        weights: dict[str, float] | None = None,
        idx: int = -1,
    ) -> float:
        """计算超边对查询的匹配分数 (支持自适应权重)."""
        if weights is None:
            weights = self._get_adaptive_weights(query_info)

        score = 0.0
        entity = hyperedge.get("entity", "").lower()
        role = hyperedge.get("role", "").lower()
        action = hyperedge.get("action", "").lower()
        condition = hyperedge.get("condition", "").lower()
        domain = hyperedge.get("domain", "").lower()

        if entity in query_info["entities"]:
            score += weights["entity"]
        elif any(e in entity for e in query_info["entities"]):
            score += weights["entity"] * 0.5

        if role in query_info["roles"]:
            score += weights["role"]

        action_keywords = (
            self._hyperedge_keywords[idx]
            if 0 <= idx < len(self._hyperedge_keywords)
            else self._extract_keywords(action)
        )
        common_actions = action_keywords & query_info["actions"]
        if common_actions:
            score += weights["action"] * min(1.0, len(common_actions) / 2)

        if condition and any(c in condition for c in query_info["conditions"]):
            score += weights["condition"]

        if domain in query_info["domains"]:
            score += weights["domain"]

        if self.use_direction and "direction" in weights:
            direction_match = self._score_direction_match(idx, query_info)
            if direction_match > 0:
                score += weights["direction"] * direction_match
        return score

    # ============================================================
    # 结构感知检索 (HyperGraphPro-inspired)
    # ============================================================

    def _compute_entity_distinctiveness(
        self, query_entities: set[str]
    ) -> dict[str, float]:
        """HyperGraphPro 式实体区分度 (公式 7).

        I_t(v) = log(1 + |query_related_edges(v)| / |global_edges(v)|)

        query_related_edges(v): 包含实体 v 且与查询实体有交集的超边数
        global_edges(v): 包含实体 v 的超边总数
        """
        # 1. 找与查询实体有交集的超边集合 E(q_t)
        query_related_he_indices: set[int] = set()
        for entity in query_entities:
            if entity in self.entity_index:
                query_related_he_indices.update(self.entity_index[entity])

        # 2. 对每个实体计算区分度
        distinctiveness: dict[str, float] = {}
        for entity, global_count in self._entity_global_freq.items():
            if global_count == 0:
                continue
            # 该实体在 query-related 超边中出现的次数
            query_count = 0
            for idx in query_related_he_indices:
                he = self.hyperedges[idx]
                if he.get("entity", "").lower() == entity or he.get("counterparty", "").lower() == entity:
                    query_count += 1
            distinctiveness[entity] = math.log(1 + query_count / global_count)
        return distinctiveness

    def _rescore_with_structure(
        self,
        candidate_indices: set[int],
        keyword_scores: dict[int, float],
        semantic_scores: dict[int, float],
        graph_hyperedge_indices: set[int],
        query_info: dict[str, Any],
    ) -> dict[int, float]:
        """HyperGraphPro 式超边重排序 (公式 8).

        score(e) = alpha * semantic_sim + (1-alpha) * entity_distinctiveness_avg
        再与 keyword_score 加权融合, 并加入 graph_boost.
        """
        query_entities = query_info.get("entities", set())
        entity_dist = self._compute_entity_distinctiveness(query_entities)

        # 1. 先算每个候选的原始实体区分度 (超边内实体区分度均值)
        raw_dist: dict[int, float] = {}
        for idx in candidate_indices:
            he = self.hyperedges[idx]
            he_entities: list[str] = []
            entity = he.get("entity", "").lower()
            if entity:
                he_entities.append(entity)
            counterparty = he.get("counterparty", "").lower()
            if counterparty:
                he_entities.append(counterparty)
            if he_entities:
                raw_dist[idx] = sum(entity_dist.get(e, 0.0) for e in he_entities) / len(he_entities)
            else:
                raw_dist[idx] = 0.0

        # 2. min-max 归一化区分度到 [0,1] (修复尺度不匹配: 原始 I(v)∈[0,0.69] 与语义[0,1]不同量纲)
        _vals = list(raw_dist.values())
        _dmin, _dmax = (min(_vals), max(_vals)) if _vals else (0.0, 0.0)
        _span = _dmax - _dmin

        # 3. 融合: 保留经消融验证的主信号 (0.4*keyword + 0.6*semantic),
        #    区分度作归一化后的小幅 nudge (0.15), 不再削弱语义这一扛把子信号。
        final_scores: dict[int, float] = {}
        for idx in candidate_indices:
            kw_score = keyword_scores.get(idx, 0.0)
            sem_score = max(0.0, min(1.0, semantic_scores.get(idx, 0.0)))
            dist_norm = (raw_dist[idx] - _dmin) / _span if _span > 1e-9 else 0.0
            graph_boost = 0.1 if idx in graph_hyperedge_indices else 0.0
            final_scores[idx] = 0.4 * kw_score + 0.6 * sem_score + 0.15 * dist_norm + graph_boost

        return final_scores

    # ============================================================
    # 综合检索
    # ============================================================

    def search(
        self,
        question: str,
        context: str = "",
        top_k: int = 3,
        query_info: dict[str, Any] | None = None,
        exclude_question_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """综合检索: 关键词 + 语义 + 图遍历."""
        if query_info is None:
            query_info = self.extract_query_info(question, context)
        weights = self._get_adaptive_weights(query_info)

        keyword_scores: dict[int, float] = {}
        for i, he in enumerate(self.hyperedges):
            score = self.score_hyperedge(he, query_info, weights)
            if score > 0:
                keyword_scores[i] = score

        semantic_scores: dict[int, float] = {}
        if self.use_semantic and self._hyperedge_embeddings is not None:
            sem_results = self._semantic_search(question, top_k=len(self.hyperedges))
            for idx, sim in sem_results:
                semantic_scores[idx] = sim

        graph_hyperedge_indices: set[int] = set()
        if self.use_graph and query_info.get("entities"):
            graph_hes = self.graph_traverse(query_info["entities"], max_hops=2)
            for ghe in graph_hes:
                he_id = ghe.get("hyperedge_id", "")
                if he_id in self.he_id_to_idx:
                    graph_hyperedge_indices.add(self.he_id_to_idx[he_id])
                else:
                    g_entity = ghe.get("entity", "").lower()
                    g_role = ghe.get("role", "").lower()
                    for i, he in enumerate(self.hyperedges):
                        if (
                            he.get("entity", "").lower() == g_entity
                            and he.get("role", "").lower() == g_role
                        ):
                            graph_hyperedge_indices.add(i)
                            break

        all_candidate_indices = (
            set(keyword_scores.keys()) | set(semantic_scores.keys()) | graph_hyperedge_indices
        )

        # 结构感知融合 vs 原始手调融合
        if self.use_structure_aware:
            final_scores = self._rescore_with_structure(
                all_candidate_indices, keyword_scores, semantic_scores,
                graph_hyperedge_indices, query_info,
            )
        else:
            final_scores: dict[int, float] = {}
            for idx in all_candidate_indices:
                kw_score = keyword_scores.get(idx, 0.0)
                sem_score = semantic_scores.get(idx, 0.0)
                graph_boost = 0.1 if idx in graph_hyperedge_indices else 0.0
                if self.use_semantic and semantic_scores:
                    sem_normalized = max(0.0, min(1.0, sem_score))
                    final_score = 0.4 * kw_score + 0.6 * sem_normalized + graph_boost
                else:
                    final_score = kw_score + graph_boost
                final_scores[idx] = final_score

        sorted_indices = sorted(
            final_scores.keys(), key=lambda x: final_scores[x], reverse=True
        )
        results: list[dict[str, Any]] = []
        for idx in sorted_indices:
            if len(results) >= top_k:
                break
            he = self.hyperedges[idx]
            # Closed-book: skip hyperedges whose source_question_id matches
            if exclude_question_id is not None:
                he_source = he.get("source_question_id", "")
                if he_source and he_source == exclude_question_id:
                    continue
            results.append(
                {
                    "hyperedge": he,
                    "score": final_scores[idx],
                    "keyword_score": keyword_scores.get(idx, 0.0),
                    "semantic_score": semantic_scores.get(idx, 0.0),
                    "from_graph_traverse": idx in graph_hyperedge_indices,
                    "matched_entities": list(
                        query_info["entities"] & {he.get("entity", "").lower()}
                    ),
                    "matched_roles": list(
                        query_info["roles"] & {he.get("role", "").lower()}
                    ),
                    "query_info": {
                        "entities": list(query_info["entities"]),
                        "roles": list(query_info["roles"]),
                        "actions": list(query_info["actions"])[:5],
                        "conditions": list(query_info["conditions"]),
                        "domains": list(query_info["domains"]),
                        "key_relations": query_info["key_relations"],
                        "query_type": query_info.get("query_type", "single_hop"),
                    },
                }
            )
        return results

    async def asearch(
        self, question: str, context: str = "", top_k: int = 3
    ) -> list[dict[str, Any]]:
        """异步检索: 使用 LLM Query 理解."""
        query_info = await self.llm_extract_query_info(question, context)
        return self.search(question, context, top_k, query_info=query_info)

    def format_hyperedges_for_prompt(self, results: list[dict[str, Any]]) -> str:
        """将检索结果格式化为 prompt."""
        if not results:
            return "No relevant role-relation hyperedges found."

        formatted: list[str] = []
        for i, r in enumerate(results):
            he = r["hyperedge"]
            score = r["score"]
            source_parts: list[str] = []
            if r.get("from_graph_traverse"):
                source_parts.append("[graph]")
            if r.get("semantic_score", 0) > 0:
                source_parts.append("[semantic]")
            source_tag = " ".join(source_parts) if source_parts else "[keyword]"

            formatted.append(
                f"\nHyperedge {i+1} (score: {score:.2f}, {source_tag}):\n"
                f"- Entity: {he.get('entity', 'N/A')}\n"
                f"- Role: {he.get('role', 'N/A')}\n"
                f"- Action: {he.get('action', 'N/A')}\n"
                f"- Right/Obligation: {he.get('right_or_obligation', 'N/A')}\n"
                f"- Condition: {he.get('condition', 'N/A') or 'None'}\n"
                f"- Counterparty: {he.get('counterparty', 'N/A') or 'None'}\n"
                f"- Domain: {he.get('domain', 'N/A')}\n"
                f"- Source: {he.get('source_text', 'N/A')[:200]}\n"
            )
            if self.use_direction and i < len(results):
                he_id = he.get("hyperedge_id", "")
                direction_info = (
                    self._directional_info[self.he_id_to_idx[he_id]]
                    if he_id in self.he_id_to_idx
                    else None
                )
                if direction_info:
                    target_roles = (
                        "/".join(direction_info.get("target_roles", []))
                        or "unknown_target"
                    )
                    formatted.append(
                        f"- Direction: {direction_info.get('source_role', 'unknown')} -> "
                        f"{target_roles} : {direction_info.get('relation_label', 'related_to')}\n"
                    )
            if he.get("role_transition"):
                t = he["role_transition"]
                if isinstance(t, dict):
                    formatted.append(
                        f"- Role Transition: {t.get('from', '')} -> "
                        f"{t.get('to', '')} (trigger: {t.get('trigger', '')})\n"
                    )
                    if t.get("rights"):
                        formatted.append(f"- New Rights: {t.get('rights')}\n")
                else:
                    formatted.append(f"- Role Transition: {t}\n")
        return "\n".join(formatted)

    def init_semantic_index(self) -> None:
        """初始化语义索引 (需在 search 前调用一次)."""
        if self.use_semantic:
            self._build_embeddings()


__all__ = [
    "RoleAwareRetriever",
    "load_hyperedges",
    "load_graph",
    "load_dataset",
    "load_all_datasets",
    "parse_json_response",
]
