"""Read-only corpus indexes and single-query search tools for the workbench."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np

from finrolerag.config.llm import (
    LLM_MODEL_NAME,
    clean_api_key,
    get_embedding_config,
    get_llm_config,
    get_rerank_config,
    is_no_auth_endpoint,
)
from finrolerag.config.subject_settings import subject_settings
from finrolerag.eval.semantic import get_embeddings_batch
from finrolerag.guarantees import normalized
from finrolerag.query.channels import merge_channels
from finrolerag.query.contracts import (
    entity_match_count,
    entity_scoped_recall,
    extract_concrete_entities,
)
from finrolerag.query.filing_index import (
    SimpleHybridIndex,
    cached_embeddings,
    date_similarity,
    enrich_chunk_text,
)
from finrolerag.query.filings import (
    FilingCatalog,
    filing_event,
    filing_events,
    without_query_dates,
)
from finrolerag.query.hybrid_store import HybridChunkStore, detect_query_language
from finrolerag.query.reranker import siliconflow_rerank

from .sources import origin, source_label

NAMES = {"filings": "上市公告", "contracts": "合同条款", "guarantees": "担保公告"}
# Corpora of listed-company filings share company/date parsing, scoping and filing source pages.
FILING_BOOKS = {"filings", "guarantees"}
GUARANTEE_TERMS = re.compile(r"担保|保证|债权人|授信|2024")
FILING_TERMS = re.compile(r"公告|披露|股票代码|回购|轮候冻结|股东|上市公司|股票|股权质押")
CONTRACT_TERMS = re.compile(
    r"合同|条款|担保|贷款|债权|债务|出租|承租|租赁|受托|违约|保证|保理|追偿|代偿|保密|信用证|质押|出质|"
    r"\b(?:contract|clause|loan|borrower|lender|guarant\w*|lease|assign\w*|obligation|agreement|confidential\w*|nda|indemn\w*)\b",
    re.IGNORECASE,
)
BROWSE = re.compile(r"有哪些|列出|列举|汇总|对比|各期|历次|概览")
SAME_DAY = re.compile(r"同一?天|同日|当天|当日")


def search_text(question):
    terms = []
    if "回购" in question and re.search(r"金额|多少股|股数|数量", question):
        terms.extend(["累计回购", "回购股份数量", "回购总金额", "支付的总金额"])
    if re.search(r"质权|质押给|哪家银行", question):
        terms.extend(["质押给", "质权人", "本次质押的具体情况"])
    return " ".join([question, *terms])


def configured(cfg: dict) -> bool:
    return bool(cfg["base_url"] and clean_api_key(cfg["api_key"]))


def capabilities():
    model = os.environ.get("LLM_MODEL_NAME") or LLM_MODEL_NAME
    reader = get_llm_config(model)
    local_reader = is_no_auth_endpoint(reader["base_url"])
    reranker, embedding = get_rerank_config(), get_embedding_config()
    models = {
        "reader": model if configured(reader) or local_reader else None,
        "reranker": reranker["model"] if configured(reranker) else None,
        "embedding": embedding["model"] if configured(embedding) else None,
    }
    subjects = subject_settings()
    if subjects.ready:
        models["subject"] = subjects.model
    return models


@dataclass
class Scope:
    indices: list[int] = field(default_factory=list)
    options: list[dict] = field(default_factory=list)
    status: str = "ready"
    notice: str = ""
    document: str = ""


class Corpus:
    def __init__(self, name: str, path: Path, cache: Path):
        self.name, self.cache = name, cache
        self.data = path.resolve().parents[1]
        self.rows = json.loads(path.read_text(encoding="utf-8"))["chunks"]
        self.by_id = {c["chunk_id"]: i for i, c in enumerate(self.rows)}
        self.docs = defaultdict(list)
        for i, c in enumerate(self.rows):
            self.docs[c["metadata"]["doc_id"]].append(i)
        self.positions = {
            idx: pos for indices in self.docs.values() for pos, idx in enumerate(indices)
        }
        self.catalog = FilingCatalog(self.rows) if name in FILING_BOOKS else None
        self.borrower_aliases = {}
        if name == "guarantees":
            aliases = path.with_name("borrower_aliases.json")
            if aliases.is_file():
                self.borrower_aliases = json.loads(aliases.read_text(encoding="utf-8"))
            self.bodies = [normalized(c["text"]) for c in self.rows]
        if self.catalog:
            self.texts = [enrich_chunk_text(c) for c in self.rows]
            self.index = SimpleHybridIndex(self.texts)
        else:
            self.texts = [c["text"] for c in self.rows]
            self.index = HybridChunkStore(self.rows)
        self.vectors_ready = False
        self.vector_lock = Lock()

    def query_vector(self, question):
        # A disconnected request can leave its indexing thread running.
        # Keep that worker in charge of the build until the index is ready.
        with self.vector_lock:
            if not self.vectors_ready:
                vectors = cached_embeddings(
                    self.texts,
                    self.cache / f"{self.name}.npy",
                    self.name,
                    get_embeddings_batch,
                )
                if self.catalog:
                    self.index.embeddings = vectors
                else:
                    self.index.set_embeddings(vectors)
                self.vectors_ready = True
        vec = np.asarray(get_embeddings_batch([question])[0], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm <= 0:
            raise RuntimeError("Query embedding unavailable")
        return vec / norm

    def source(self, i):
        c = self.rows[i]
        m = c["metadata"]
        return {
            "chunk_id": c["chunk_id"],
            "doc_id": m["doc_id"],
            "text": c["text"],
            "title": m.get("title") or m.get("section_path") or m["doc_id"],
            "issuer": m.get("company_short", ""),
            "date": m.get("announce_date", ""),
            "stock": m.get("stock_code", ""),
            "kind": m.get("event_category") or m.get("domain", ""),
            "source_label": source_label(m),
            "section": m.get("chunk_index", self.positions[i]) + 1,
            "total": m.get("total_chunks", len(self.docs[m["doc_id"]])),
        }

    def document(self, chunk_id, document=None):
        i = self.by_id[chunk_id]
        source = self.source(i)
        parts = [self.source(j) for j in self.docs[source["doc_id"]]]
        return {
            "title": source["title"],
            "doc_id": source["doc_id"],
            "selected": chunk_id,
            "parts": parts,
            "origin": origin(self.data, self.rows[i], parts, document),
        }

    def filing_options(self, pool):
        docs = {self.rows[i]["doc_id"] for i in pool}
        return [
            {
                "doc_id": doc,
                "date": self.rows[self.docs[doc][0]]["metadata"]["announce_date"],
                "label": self.rows[self.docs[doc][0]]["metadata"]["title"],
            }
            for doc in sorted(docs, reverse=True)
        ]

    def names_in_question(self, question):
        text = normalized(question)
        return any(name in text for name in self.borrower_aliases)

    def known_borrowers(self, names):
        return all(name in self.borrower_aliases or any(name in body for body in self.bodies)
                   for name in map(normalized, names))

    def set_borrowers(self, parsed, borrowers):
        parsed["borrowers"] = borrowers
        if borrowers and not parsed["stock_codes"]:
            owners = [set(self.borrower_aliases.get(normalized(name), ())) for name in borrowers]
            codes = set.intersection(*owners)
            if len(codes) == 1:
                parsed["stock_codes"] = sorted(self.catalog.codes.get(codes.pop(), ()))

    def borrower_filings(self, indices, borrowers):
        # A coordinated question needs evidence for each name before narrowing its filing options.
        matches = [{self.rows[i]["doc_id"] for i in indices if name in self.bodies[i]}
                   for name in map(normalized, borrowers)]
        if matches and all(matches):
            docs = set.union(*matches)
            return [i for i in indices if self.rows[i]["doc_id"] in docs]
        return indices

    def scope(self, question, parsed, document, followup_event=None):
        if not self.catalog:
            targets = {e.lower() for e in parsed["entities"]}
            if not targets and not CONTRACT_TERMS.search(question):
                return Scope(
                    status="clarify", notice="请补充合同主体或条款主题，例如贷款、租赁或保密义务。"
                )
            indices = [
                i
                for i, c in enumerate(self.rows)
                if c["metadata"]["language"] == parsed["language"]
                and entity_match_count(c, targets)
            ]
            if targets and not indices:
                return Scope(
                    status="insufficient",
                    notice="库中没有找到与这些主体匹配的条款，请核对主体名称。",
                )
            return Scope(indices=indices)

        borrowers = parsed.get("borrowers", []) if self.name == "guarantees" else []
        indices = self.catalog.scope(parsed)
        browse = bool(BROWSE.search(question))
        if not indices:
            if (
                not browse
                or parsed["stock_codes"]
                or parsed["orgs"]
                or re.search(r"(?<!\d)\d{6}(?!\d)", question)
            ):
                return Scope(
                    status="clarify",
                    notice="请补充库内上市公司的简称或六位股票代码，以便定位公告。",
                )
            if parsed["date"]:
                indices = list(range(len(self.rows)))
        if parsed["date"]:
            indices = [
                i for i in indices if self.rows[i]["metadata"]["announce_date"] == parsed["date"]
            ]
            if not indices:
                return Scope(
                    status="insufficient", notice="库中没有找到指定披露日期的公告。请核对日期。"
                )
        if borrowers and document not in self.docs:
            indices = self.borrower_filings(indices, borrowers)
        options = self.filing_options(indices)
        # A follow-up about a role (e.g. 质权人) can concern either a pledge or its release.
        if followup_event == "" and any(o["doc_id"] == document for o in options):
            return Scope(indices=list(self.docs[document]), document=document)
        intent = followup_event or filing_event(question)
        if intent and (not browse or (document and followup_event)):
            matches = [o for o in options if intent in filing_events(o["label"])]
            if matches:
                options = matches
                ids = {o["doc_id"] for o in matches}
                indices = [i for i in indices if self.rows[i]["doc_id"] in ids]
            elif document and followup_event:
                return Scope(status="insufficient", notice=f"当前范围内没有找到{intent}公告。")
        if document and any(o["doc_id"] == document for o in options):
            return Scope(indices=list(self.docs[document]), document=document)
        if len(options) > 1 and not browse:
            return Scope(
                indices, options, "clarify", "找到了多份公告。请选择本次要核对的披露文件。"
            )
        active = options[0]["doc_id"] if document and len(options) == 1 else ""
        return Scope(indices=indices, document=active)

    def candidates(self, question, parsed, pool, vec):
        if self.catalog:

            def search(indices, limit):
                return [
                    {
                        "index": i,
                        "chunk_id": self.rows[i]["chunk_id"],
                        "context": self.texts[i],
                        "score": s,
                    }
                    for i, s in self.index.search_rrf(
                        question, vec, top_k=limit, candidate_indices=indices
                    )
                ]

            return search(pool, 20), search(None, 20)
        global_hits = self.index.search_hybrid(
            question, top_k=20, query_embedding=vec, use_vector=vec is not None
        )
        local_hits = []
        if parsed["entities"]:
            local_hits, _ = entity_scoped_recall(self.index, question, vec, recall_k=15)
            local_hits = [r for r in local_hits if r.get("entity_hits")]
        return local_hits, [r for r in global_hits if vec is not None or r["bm25_score"] > 0]

    async def rank(self, question, parsed, local, global_hits, reranker):
        if reranker:

            async def rerank(hits):
                return await siliconflow_rerank(
                    question, hits, top_k=len(hits), raise_on_error=True
                )

            local, global_hits = await asyncio.gather(rerank(local), rerank(global_hits))
            # Use the same entity coverage and date signals as the benchmark.
            for r in local:
                sc = r["rerank_score"]
                if self.catalog:
                    m = self.rows[r["index"]]["metadata"]
                    orgs, day = parsed["orgs"], parsed["date"]
                    cov = (
                        sum(o in self.texts[r["index"]] for o in orgs) / len(orgs) if orgs else 1.0
                    )
                    r["score"] = (
                        0.45 * sc + 0.35 * date_similarity(day, m["announce_date"]) + 0.20 * cov
                        if day
                        else 0.65 * sc + 0.35 * cov
                    )
                else:
                    r["score"] = 0.55 * sc + 0.45 * r["entity_coverage"]
            local.sort(key=lambda r: r["score"], reverse=True)
        chosen = merge_channels(local, global_hits)
        return [
            {
                **self.source(r["index"]),
                "ref": f"E{n}",
                "channel": ch,
                "score": round(r["score"], 4),
            }
            for n, (r, ch) in enumerate(chosen, 1)
        ]


class Library:
    def __init__(self, data: Path, cache: Path):
        self.books = {
            k: Corpus(k, data / file, cache)
            for k, file in (
                ("filings", "real_finann_bench/chunks.json"),
                ("contracts", "chunk_corpus_v2/chunks_v2.json"),
            )
        }
        # The 2024 guarantee filings are optional so other checkouts keep working without them.
        guarantees = data / "guarantee_2024/chunks.json"
        if guarantees.is_file():
            self.books["guarantees"] = Corpus("guarantees", guarantees, cache)

    def route(self, question):
        if "guarantees" in self.books and self.books["guarantees"].catalog.parse(question)["stock_codes"]:
            # 美年健康 is in both filing corpora: 2018 pledge filings vs 2024 guarantee filings.
            in_filings = self.books["filings"].catalog.parse(question)["stock_codes"]
            if not in_filings or GUARANTEE_TERMS.search(question):
                return "guarantees"
        catalog = self.books["filings"].catalog
        guarantee = self.books.get("guarantees")
        if (guarantee and not catalog.parse(question)["stock_codes"]
                and re.search(r"担保|保函|保证", question) and guarantee.names_in_question(question)):
            return "guarantees"
        if catalog.parse(question)["stock_codes"] or FILING_TERMS.search(question):
            return "filings"
        if CONTRACT_TERMS.search(question) or extract_concrete_entities(question):
            return "contracts"
        return None

    def resolve(self, question, requested, previous, document=""):
        old_route = self.route(previous) if previous else None
        name = requested if requested in NAMES else (self.route(question) or old_route)
        if (
            requested not in NAMES
            and old_route in FILING_BOOKS
            and old_route in self.books
            and document in self.books[old_route].docs
            and SAME_DAY.search(question)
            and filing_event(question)
            and "合同" not in question
        ):
            name = old_route
        if not name or name not in self.books:
            return None, question, {}
        prior = previous if old_route in (name, None) else ""
        if name in FILING_BOOKS:
            book = self.books[name]
            catalog = book.catalog
            parsed = catalog.parse(question)
            if prior:
                old = catalog.parse(prior)
                if document in book.docs and SAME_DAY.search(question):
                    anchor_date = book.rows[book.docs[document][0]]["metadata"]["announce_date"]
                    if not parsed["date"]:
                        question = f"{question}（{anchor_date}）"
                        parsed = catalog.parse(question)
                only_date = parsed["date"] and re.fullmatch(
                    r"[\s\d年月日./，。？?那一份的号-]+", question
                )
                only_issuer = question.strip(" 。？?") in parsed["companies"] or re.fullmatch(
                    r"(?:SH|SZ|BJ)?\d{6}(?:\.(?:SH|SZ|BJ))?", question, re.IGNORECASE
                )
                if only_date:
                    question = f"{without_query_dates(prior)}（{parsed['date']}）"
                elif only_issuer and not old["stock_codes"]:
                    question = f"{prior}（{question}）"
                elif not parsed["stock_codes"]:
                    context = old["stock_codes"][:]
                    if old["date"] and not parsed["date"]:
                        context.append(old["date"])
                    prior_event = filing_event(prior)
                    if prior_event and not filing_event(question):
                        context.append(prior_event)
                    if context:
                        question = f"{question}（{' '.join(context)}）"
                parsed = catalog.parse(question)
            return name, question, parsed

        entities = sorted(extract_concrete_entities(question))
        if prior and not entities:
            entities = sorted(extract_concrete_entities(prior))
            context = entities or [term.group() for term in CONTRACT_TERMS.finditer(prior)][:2]
            if context:
                question = f"{question} ({', '.join(context)})"
        return name, question, {"entities": entities, "language": detect_query_language(question)}
