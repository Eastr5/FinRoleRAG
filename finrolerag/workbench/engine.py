"""Route, clarify, retrieve and answer while streaming observable tool results."""

from __future__ import annotations

import asyncio
import json
from time import perf_counter

from requests import RequestException

from finrolerag.config.subject_settings import subject_settings
from finrolerag.guarantees import (
    FORMAT,
    PROMPT,
    grounded_borrowers,
    needs_subject_model,
    rule_borrowers,
)
from finrolerag.llm.client import call_llm_completion
from finrolerag.query.contracts import entity_match_count

from .reader import compose
from .retrieval import FILING_BOOKS, NAMES, capabilities, filing_event, search_text


async def guarantee_subject(book, question, effective, parsed, document, mode):
    names = rule_borrowers(effective, book.borrower_aliases)
    if names and book.known_borrowers(names):
        return names, "题面规则"
    if mode != "online" or document in book.docs or not needs_subject_model(question):
        return [], "保留原范围"
    config = subject_settings()
    if not config.ready or not (parsed["stock_codes"] or parsed["orgs"] or book.names_in_question(question)):
        return [], "保留原范围"
    # If the issuer/date already identifies one filing, a borrower cannot refine the filing selection.
    scope = await asyncio.to_thread(book.scope, effective, parsed, document)
    if scope.status == "insufficient" or (scope.status == "ready" and
            len({book.rows[i]["doc_id"] for i in scope.indices}) <= 1):
        return [], "保留原范围"
    try:
        raw = await call_llm_completion(config.base_url, config.api_key, config.model,
                                        PROMPT + json.dumps(question, ensure_ascii=False), 0.0,
                                        response_format=FORMAT, allow_redirects=False)
        names = grounded_borrowers(question, json.loads(raw)["borrowers"])
    except (RequestException, ValueError, TypeError, KeyError, IndexError, RuntimeError):
        return [], f"{config.model} 调用失败，保留原范围"
    if names and book.known_borrowers(names):
        return names, config.model
    return [], f"{config.model} 未锁定主体，保留原范围"


async def run(library, question, corpus="auto", mode="local", previous="", document=""):
    started = perf_counter()
    clocks = {}

    def step(key, title, state, summary="", **details):
        now = perf_counter()
        if state == "running":
            clocks[key] = now
        return {
            "type": "step",
            "id": key,
            "title": title,
            "state": state,
            "summary": summary,
            "ms": round((now - clocks.get(key, now)) * 1000),
            "details": details,
        }

    providers = capabilities() if mode == "online" else {}
    result = {
        "question": question,
        "effective": question,
        "mode": mode,
        "corpus": corpus,
        "sources": [],
        "document": "",
        "paragraphs": [],
        "options": [],
        "notice": "",
        "method": "",
        "status": "completed",
    }

    def finish():
        return {
            "type": "result",
            "result": {**result, "elapsed_ms": round((perf_counter() - started) * 1000)},
        }

    yield step("route", "解析问题", "running")
    name, effective, parsed = library.resolve(question, corpus, previous, document)
    result.update(corpus=name or corpus, effective=effective)
    if name == "guarantees":
        book = library.books[name]
        borrowers, parsed["subject_method"] = await guarantee_subject(book, question, effective, parsed, document, mode)
        book.set_borrowers(parsed, borrowers)
    yield step(
        "route",
        "解析问题",
        "done",
        NAMES.get(name, "需要补充信息"),
        parsed=parsed,
        effective=effective,
    )
    yield step("scope", "定位语料", "running")
    if not name:
        yield step("scope", "定位语料", "done", "待指定查询范围")
        result.update(
            status="clarify", notice="请选择要查询的公告或合同，并补充公司、日期或条款主题。"
        )
        yield finish()
        return
    book = library.books[name]
    event = (
        filing_event(question, include_role=False)
        if previous and document and name in FILING_BOOKS else None
    )
    scope = await asyncio.to_thread(book.scope, effective, parsed, document, event)
    result["document"] = scope.document
    pool = scope.indices
    yield step(
        "scope",
        "定位语料",
        "done",
        f"主体范围 {len(pool)} 段 · 全库 {len(book.rows):,} 段",
        scoped=len(pool),
        total=len(book.rows),
        documents=len({book.rows[i]["metadata"]["doc_id"] for i in pool}),
    )
    if scope.status != "ready":
        result.update(status=scope.status, notice=scope.notice, options=scope.options)
        yield finish()
        return

    yield step(
        "recall",
        "双通道召回",
        "running",
        "准备语料向量并计算查询向量" if providers.get("embedding") else "正在检索本地索引",
    )
    lookup = search_text(effective) if book.catalog else effective
    vec = await asyncio.to_thread(book.query_vector, lookup) if providers.get("embedding") else None
    local, global_hits = await asyncio.to_thread(book.candidates, lookup, parsed, pool, vec)

    def candidates(rows):
        return [
            {
                "chunk_id": r["chunk_id"],
                "title": book.source(r["index"])["title"],
                "score": round(r["score"], 4),
            }
            for r in rows
        ]

    retrieval = "BM25 + 向量 RRF" if vec is not None else "BM25"
    yield step(
        "recall",
        "双通道召回",
        "done",
        retrieval,
        A=candidates(local),
        B=candidates(global_hits),
        embedding=providers.get("embedding"),
        query=lookup,
    )
    yield step("merge", "排序与合并", "running")
    sources = await book.rank(effective, parsed, local, global_hits, providers.get("reranker"))
    result["sources"] = sources
    yield step(
        "merge",
        "排序与合并",
        "done",
        f"去重后 {len(sources)} 段",
        ranking=providers.get("reranker") or "本地检索排序",
        selected=[
            {"ref": s["ref"], "chunk_id": s["chunk_id"], "channel": s["channel"]} for s in sources
        ],
    )
    yield step("answer", "回答与引用", "running")
    eligible = {s["ref"] for s in sources}
    if pool:
        targets = {e.lower() for e in parsed.get("entities", [])}
        scoped_chunks = {
            book.rows[i]["chunk_id"]
            for i in pool
            if not targets or entity_match_count(book.rows[i], targets) == len(targets)
        }
        eligible = {s["ref"] for s in sources if s["chunk_id"] in scoped_chunks}
    paragraphs, method, notice = await compose(
        effective, sources, eligible, providers.get("reader")
    )
    if sources and not eligible and parsed.get("entities"):
        notice = "召回的条款仅匹配部分主体，缺少能同时核对所问各方的证据。"
    result.update(
        paragraphs=paragraphs,
        method=method,
        notice=notice or ("" if paragraphs else "当前语料中没有足够相关的证据。"),
        status="completed" if paragraphs else "insufficient",
    )
    citations = [c["ref"] for p in paragraphs for c in p["citations"]]
    yield step("answer", "回答与引用", "done", method, citations=citations)
    yield finish()
