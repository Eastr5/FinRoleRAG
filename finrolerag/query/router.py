"""查询复杂度路由器.

从 src/_legacy_query_router.py 迁移而来.
prompt 常量 QUERY_ROUTING_PROMPT 复用 finrolerag.prompts.router.
"""

from __future__ import annotations

from typing import Dict

from finrolerag.prompts.router import QUERY_ROUTING_PROMPT


# ============================================================
# 关键词路由 (快速, 无LLM调用)
# ============================================================

def route_by_keywords(question: str, context: str = "") -> Dict:
    """
    基于关键词的快速路由 (无需 LLM 调用)

    Returns:
        {"query_type": "role_query"|"factual_query"|"multi_hop_query",
         "confidence": float,
         "reason": str}
    """
    text = (question + " " + context).lower()

    role_keywords = [
        "guarantor", "borrower", "lender", "pledgor", "pledgee",
        "lessor", "lessee", "factor", "supplier", "debtor",
        "担保人", "保证人", "借款人", "贷款人", "出质人", "质权人",
        "出租人", "承租人", "保理商", "供应商", "债务人",
        "obligation", "right", "duty", "responsibility",
        "义务", "权利", "责任", "代位", "追偿",
        "subrogat", "indemnif",
    ]

    multi_hop_keywords = [
        "after", "then", "next", "through", "via", "between",
        "之后", "然后", "接着", "通过", "之间", "下一步",
        "become", "transform", "convert",
        "变成", "转换", "转变",
    ]

    role_score = sum(1 for kw in role_keywords if kw in text)
    multi_hop_score = sum(1 for kw in multi_hop_keywords if kw in text)

    if role_score >= 2 and multi_hop_score >= 1:
        return {
            "query_type": "multi_hop_query",
            "confidence": 0.8,
            "reason": f"role_keywords={role_score}, multi_hop_keywords={multi_hop_score}"
        }
    elif role_score >= 1 and multi_hop_score >= 1:
        return {
            "query_type": "multi_hop_query",
            "confidence": 0.6,
            "reason": f"role_keywords={role_score}, multi_hop_keywords={multi_hop_score}"
        }
    elif role_score >= 2:
        return {
            "query_type": "role_query",
            "confidence": 0.8,
            "reason": f"role_keywords={role_score}"
        }
    elif role_score >= 1:
        return {
            "query_type": "role_query",
            "confidence": 0.6,
            "reason": f"role_keywords={role_score}"
        }
    elif multi_hop_score >= 1:
        return {
            "query_type": "multi_hop_query",
            "confidence": 0.5,
            "reason": f"multi_hop_keywords={multi_hop_score}"
        }
    else:
        return {
            "query_type": "factual_query",
            "confidence": 0.7,
            "reason": "no role or multi-hop keywords detected"
        }


# ============================================================
# LLM 路由 (精确, 需LLM调用)
# ============================================================

async def route_by_llm(question: str, context: str = "",
                       preferred_model: str = "yy_glm") -> Dict:
    """基于 LLM 的精确路由."""
    try:
        from finrolerag.llm.client import call_llm_with_retry

        prompt = QUERY_ROUTING_PROMPT.format(question=question)
        response = await call_llm_with_retry(prompt, temperature=0.1,
                                             preferred_model=preferred_model)
        response = response.strip().lower()

        if "role_query" in response:
            query_type = "role_query"
        elif "multi_hop_query" in response:
            query_type = "multi_hop_query"
        elif "factual_query" in response:
            query_type = "factual_query"
        else:
            return route_by_keywords(question, context)

        return {
            "query_type": query_type,
            "confidence": 0.9,
            "reason": "llm_classified"
        }
    except Exception as e:
        kw_result = route_by_keywords(question, context)
        kw_result["reason"] += f" (llm_fallback: {str(e)[:50]})"
        return kw_result


# ============================================================
# 统一路由接口
# ============================================================

async def route_query(question: str, context: str = "",
                      method: str = "auto",
                      preferred_model: str = "yy_glm") -> Dict:
    """统一路由接口."""
    if method == "keyword":
        return route_by_keywords(question, context)
    elif method == "llm":
        return await route_by_llm(question, context, preferred_model)
    elif method == "auto":
        kw_result = route_by_keywords(question, context)
        if kw_result["confidence"] < 0.6:
            llm_result = await route_by_llm(question, context, preferred_model)
            return llm_result
        return kw_result
    else:
        raise ValueError(f"Unknown routing method: {method}")


__all__ = [
    "QUERY_ROUTING_PROMPT",
    "route_by_keywords",
    "route_by_llm",
    "route_query",
]
