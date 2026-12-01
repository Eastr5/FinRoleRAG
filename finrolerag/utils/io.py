"""
通用 IO 与 JSON 工具.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def parse_json_response(response: str) -> dict | list | None:
    """
    解析 LLM 返回的 JSON 响应.

    支持 markdown 代码块包裹、纯 JSON、嵌入式 JSON 等多种格式.
    """
    response = (response or "").strip()

    if "```json" in response:
        start = response.find("```json") + 7
        end = response.find("```", start)
        if end > start:
            response = response[start:end].strip()
    elif "```" in response:
        start = response.find("```") + 3
        end = response.find("```", start)
        if end > start:
            response = response[start:end].strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass

    start = response.find("[")
    end = response.rfind("]") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(response[start:end])
        except json.JSONDecodeError:
            pass

    start = response.find("{")
    end = response.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(response[start:end])
        except json.JSONDecodeError:
            pass

    return None


def load_hyperedges(filepath: str | Path) -> list[dict]:
    """加载超边数据."""
    with Path(filepath).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("hyperedges", [])


def load_graph(filepath: str | Path) -> dict:
    """加载角色关系图."""
    with Path(filepath).open("r", encoding="utf-8") as f:
        return json.load(f)


# 兼容旧签名: 第二个参数是 data_dir (str|Path)
def load_dataset(dataset_name: str, data_dir: str | Path) -> list[dict]:
    """加载指定数据集."""
    filename_map = {
        "cuad": "cuad_contract_role_qa.json",
        "fr2kg": "fr2kg_financial_relation_qa.json",
        "omnieval": "omnieval_multihop_control_qa.json",
        "selfbuilt": "selfbuilt_guarantee_factoring_leasing_qa.json",
    }
    filepath = os.path.join(str(data_dir), filename_map.get(dataset_name, f"{dataset_name}.json"))
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_datasets(data_dir: str | Path, include_omnieval: bool = True) -> list[dict]:
    """加载所有数据集."""
    datasets = ["cuad", "fr2kg", "selfbuilt"]
    if include_omnieval:
        datasets = ["cuad", "fr2kg", "omnieval", "selfbuilt"]

    all_questions: list[dict] = []
    for ds_name in datasets:
        questions = load_dataset(ds_name, data_dir)
        for q in questions:
            q["_source_dataset"] = ds_name
        all_questions.extend(questions)
    return all_questions


def map_domain(dataset_id: str) -> str:
    """根据数据集 ID 映射 domain."""
    domain_map = {
        "cuad_guarantee": "guarantee",
        "cuad_loan": "loan",
        "cuad_factoring": "factoring",
        "cuad_lease": "leasing",
        "cuad_investment": "control",
        "fr2kg_guarantee": "guarantee",
        "fr2kg_factoring": "factoring",
        "fr2kg_leasing": "leasing",
        "fr2kg_control": "control",
        "fr2kg_securities": "securities",
        "fr2kg_banking": "banking",
        "fr2kg_insurance": "insurance",
        "selfbuilt_guarantee": "guarantee",
        "selfbuilt_factoring": "factoring",
        "selfbuilt_leasing": "leasing",
        "selfbuilt_control": "control",
        "selfbuilt_innovation": "general",
    }
    for prefix, dom in domain_map.items():
        if dataset_id.startswith(prefix):
            return dom
    return "general"
