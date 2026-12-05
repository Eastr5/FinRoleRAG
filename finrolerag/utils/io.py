"""
通用 IO 与 JSON 工具.
"""

from __future__ import annotations

import json
from pathlib import Path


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


def load_dataset(dataset_name: str, data_dir: str | Path) -> list[dict]:
    """按历史评测约定读取合同题目并附上来源。"""
    for suffix in ("_contract_role_qa", "_financial_relation_qa", "_multihop_control_qa",
                   "_guarantee_factoring_leasing_qa", ""):
        path = Path(data_dir) / f"{dataset_name}{suffix}.json"
        if path.is_file():
            with path.open(encoding="utf-8") as source:
                payload = json.load(source)
            questions = payload["questions"] if isinstance(payload, dict) else payload
            for question in questions:
                question["_source_dataset"] = dataset_name
            return questions
    return []


def load_all_datasets(data_dir: str | Path, include_omnieval: bool = True) -> list[dict]:
    """按评测落盘顺序加载题目，保持子集和断点的题号对齐。"""
    datasets = ["cuad", "fr2kg", "selfbuilt"]
    if include_omnieval:
        datasets.append("omnieval")
    return [q for name in datasets for q in load_dataset(name, data_dir)]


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
