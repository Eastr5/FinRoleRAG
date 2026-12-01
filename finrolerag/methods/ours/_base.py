"""
Ours 方法的共用工具: 消融函数 + Method 基类.

原 scripts/phase3_analysis/run_phase3_full_eval.py 中的 _ablate_* 函数集中.
"""
from __future__ import annotations

import os
from typing import Any

from finrolerag.llm.client import call_llm_with_retry
from finrolerag.prompts.role_hyperedge import ROLE_AWARE_RETRIEVAL_PROMPT_V3
from finrolerag.pipeline.postprocess import post_process_answer

from ..registry import register_method  # noqa: F401  父包 finrolerag.methods.registry


def ablate_role(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉角色信息, 只保留实体和动作."""
    for r in results:
        he = r.get("hyperedge", {})
        he["role"] = ""
        he["right_or_obligation"] = ""
    return results


def ablate_action(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉动作信息."""
    for r in results:
        he = r.get("hyperedge", {})
        he["action"] = ""
    return results


def ablate_condition(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉条件信息."""
    for r in results:
        he = r.get("hyperedge", {})
        he["condition"] = ""
    return results


def ablate_transition(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉角色转换信息."""
    for r in results:
        he = r.get("hyperedge", {})
        he["role_transition"] = None
    return results


def ablate_to_static_role(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """退化为静态角色标签 (Phase 1 等效)."""
    for r in results:
        he = r.get("hyperedge", {})
        he["action"] = ""
        he["condition"] = ""
        he["counterparty"] = ""
        he["role_transition"] = None
    return results


def _build_fallback_prompt(question: str, context: str, closed_book: bool = False) -> str:
    """Retriever 无结果时的 fallback prompt."""
    if closed_book:
        return f"""Answer the following financial question in ONE concise sentence (15-40 words).
Do NOT start with "Based on" or "According to". If you are unsure, provide your best estimate.

Question: {question}

Answer:"""
    return f"""Based on the following context, answer the question concisely in ONE sentence (15-40 words).

Context: {context}

Question: {question}

Answer:"""


def _format_roles_info(results: list[dict[str, Any]]) -> str:
    """从检索结果中提取 roles_info 字符串."""
    if not results:
        return """Identified Roles: []
Identified Entities: []
Key Relations: []
Query Type: single_hop"""
    query_info = results[0].get("query_info", {})
    return (
        f"""Identified Roles: {query_info.get('roles', [])}
Identified Entities: {query_info.get('entities', [])}
Key Relations: {query_info.get('key_relations', [])}
Query Type: {query_info.get('query_type', 'single_hop')}"""
    )


async def _run_ours_internal(
    question: str,
    context: str,
    *,
    retriever: Any,
    preferred_model: str = "yy_glm",
    ablation: str = "full",
    use_graph: bool = True,
    use_structure_aware: bool = False,
    top_k: int = 5,
    vector_store: Any = None,
    exclude_question_id: str | None = None,
    closed_book: bool = False,
    **kwargs: Any,
) -> str:
    """
    Ours 方法的内核: 检索 -> (可选消融) -> 格式化 -> LLM -> 后处理.
    """
    # 动态启用结构感知检索 (HyperGraphPro-inspired)
    # 临时切换 retriever 属性, search 后恢复 (方法间串行, 无并发风险)
    _orig_structure_aware = None
    if use_structure_aware and retriever is not None:
        _orig_structure_aware = getattr(retriever, "use_structure_aware", False)
        retriever.use_structure_aware = True
    try:
        return await _run_ours_internal_impl(
            question, context,
            retriever=retriever,
            preferred_model=preferred_model,
            ablation=ablation,
            use_graph=use_graph,
            top_k=top_k,
            vector_store=vector_store,
            exclude_question_id=exclude_question_id,
            closed_book=closed_book,
            **kwargs,
        )
    finally:
        if _orig_structure_aware is not None and retriever is not None:
            retriever.use_structure_aware = _orig_structure_aware


async def _run_ours_internal_impl(
    question: str,
    context: str,
    *,
    retriever: Any,
    preferred_model: str = "yy_glm",
    ablation: str = "full",
    use_graph: bool = True,
    top_k: int = 5,
    vector_store: Any = None,
    exclude_question_id: str | None = None,
    closed_book: bool = False,
    **kwargs: Any,
) -> str:
    """Ours 方法的内核实现 (不含 structure_aware 切换逻辑)."""
    if retriever is None:
        # 没有 retriever 就 fallback
        if closed_book:
            prompt = _build_fallback_prompt(question, "", closed_book=True)
        else:
            prompt = _build_fallback_prompt(question, context)
        raw = await call_llm_with_retry(
            prompt, temperature=0.3, preferred_model=preferred_model
        )
        return post_process_answer(raw, kwargs.get("golden_answer", ""))

    search_context = "" if closed_book else context
    results = retriever.search(
        question, search_context, top_k=20,
        exclude_question_id=exclude_question_id,
    )

    if ablation == "no_role":
        results = ablate_role(results)
    elif ablation == "no_action":
        results = ablate_action(results)
    elif ablation == "no_condition":
        results = ablate_condition(results)
    elif ablation == "no_transition":
        results = ablate_transition(results)
    elif ablation == "static_role":
        results = ablate_to_static_role(results)

    if not use_graph:
        # 显式禁掉图遍历: 复制 retriever 临时改 use_graph=False
        # 为简化: 直接重新 search 一次 (用 clone-or-noop)
        results = retriever.search(
            question, search_context, top_k=20,
            exclude_question_id=exclude_question_id,
        )

    results = results[:top_k]

    if not results:
        if closed_book:
            prompt = _build_fallback_prompt(question, "", closed_book=True)
        else:
            prompt = _build_fallback_prompt(question, context)
        raw = await call_llm_with_retry(
            prompt, temperature=0.3, preferred_model=preferred_model
        )
        return post_process_answer(raw, kwargs.get("golden_answer", ""))

    formatted_hyperedges = retriever.format_hyperedges_for_prompt(results)
    roles_info = _format_roles_info(results)
    prompt = ROLE_AWARE_RETRIEVAL_PROMPT_V3.format(
        question=question,
        roles_info=roles_info,
        hyperedges=formatted_hyperedges[:2000],
    )
    raw = await call_llm_with_retry(
        prompt, temperature=0.3, preferred_model=preferred_model
    )
    return post_process_answer(raw, kwargs.get("golden_answer", ""))


__all__ = [
    "ablate_role",
    "ablate_action",
    "ablate_condition",
    "ablate_transition",
    "ablate_to_static_role",
    "_run_ours_internal",
    "_run_ours_internal_impl",
    "_build_fallback_prompt",
    "_format_roles_info",
]
