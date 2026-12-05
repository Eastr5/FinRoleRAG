"""Contract entity recognition and entity-scoped candidate retrieval."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from finrolerag.query.hybrid_store import HybridChunkStore, detect_query_language

_CN_ENTITY_RE = re.compile(
    r"(?:[A-Z甲乙丙丁戊己庚辛壬癸]公司|[A-Z甲乙丙丁]银行|"
    r"(?:中信|招商|工商|建设|农业|中国|交通|兴业|浦发|民生|光大|平安|华夏|广发|邮储|农行|建行|工行|中行)银行|"
    r"[\u4e00-\u9fff]{2,10}(?:有限公司|股份有限公司|集团|保理公司|租赁公司))"
)
_EN_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3}\s+"
    r"(?:Corp\.?|Corporation|Inc\.?|LLC|Ltd\.?|Limited|Bank|Company|Co\.?|Group|Holdings|Partners)|"
    r"(?:Party\s+[A-Z]|Company\s+[A-Z]|Bank\s+[A-Z]))\b"
)

_CN_PREFIX_STOP_RE = re.compile(
    r"^(?:.*?(?:要求|未提及|提及|因为|因此|关于|针对|对于|根据|按照|依据|作为|属于|并非|不是|"
    r"同时由|破产时|转让后|保理中|租赁中|担保中|贷款中|合同中|协议中|条款中|"
    r"仅|但|由|向|对|为|与|及|和|或|在|从|被|将|把|让|使|令|的|中|若|如|当|则|且|并|后|时))+"
)


def _clean_cn_entity(ent: str) -> str:
    """Trim leading Chinese clause/verb prefixes captured before a company suffix."""
    cleaned = _CN_PREFIX_STOP_RE.sub("", ent).strip()
    return cleaned if len(cleaned) >= 4 else ent


def extract_concrete_entities(text: str) -> set[str]:
    """Extract concrete company/bank names (excluding generic role nouns & clause prefixes)."""
    generic_ignore = {
        "the company",
        "the bank",
        "the lender",
        "the borrower",
        "the guarantor",
        "receiving party",
        "disclosing party",
        "third party",
    }
    found: set[str] = set()
    for regex in (_CN_ENTITY_RE, _EN_ENTITY_RE):
        for m in regex.finditer(text or ""):
            raw = m.group(0).strip(" ,.;:()\"'")
            ent = _clean_cn_entity(raw) if regex is _CN_ENTITY_RE else raw
            if len(ent) >= 2 and ent.lower() not in generic_ignore:
                found.add(ent)
    return found


def entity_match_count(chunk: dict[str, Any], q_entities_low: set[str]) -> int:
    if not q_entities_low:
        return 0
    text_low = (chunk.get("context") or chunk.get("text") or "").lower()
    parties_low = " ".join(chunk.get("metadata", {}).get("parties_mentioned", [])).lower()
    hay = f"{text_low} {parties_low}"
    return sum(1 for e in q_entities_low if e in hay)


def entity_scoped_recall(
    store: HybridChunkStore,
    question: str,
    q_emb: list[float] | None,
    *,
    recall_k: int = 20,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Entity-Scoped Metadata Pre-Filter + Bilingual BM25/Vector RRF."""
    q_ents = sorted(extract_concrete_entities(question))
    q_ents_low = {e.lower() for e in q_ents}
    q_lang = detect_query_language(question)

    # First run full-pool hybrid RRF (top_k=60) to get dense+BM25 scores
    base_pool = store.search_hybrid(
        question,
        top_k=60,
        exclude_question_id=None,
        auto_filter_language=True,
        bm25_weight=0.5,
        vector_weight=0.5,
        query_embedding=q_emb,
        use_vector=q_emb is not None,
    )
    if not q_ents_low:
        return base_pool[:recall_k], []

    # Scan all same-language chunks for exact entity metadata/text hits
    matched_indices: list[tuple[int, int]] = []
    for idx, c in enumerate(store.chunks):
        if c["metadata"].get("language") != q_lang:
            continue
        hits = entity_match_count(c, q_ents_low)
        if hits > 0:
            matched_indices.append((hits, idx))

    if not matched_indices:
        return base_pool[:recall_k], q_ents

    max_hits = max(h for h, _ in matched_indices)
    # Build entity-scoped pool: prioritize max_hits chunks, then partial hits
    # Score scoped indices using BM25 + vector cosine over just the scoped subset
    scoped_all = [idx for _, idx in matched_indices]
    bm25_scores = dict((idx, sc) for sc, idx in store._bm25.score_candidates(question, scoped_all))

    vec_scores: dict[int, float] = {}
    if store._norm_embeddings is not None and q_emb is not None:
        q_vec = np.asarray(q_emb, dtype=np.float32)
        q_unit = q_vec / (float(np.linalg.norm(q_vec)) or 1.0)
        arr_idx = np.asarray(scoped_all, dtype=np.int64)
        sims = store._norm_embeddings[arr_idx] @ q_unit
        for idx, sim in zip(scoped_all, sims):
            vec_scores[int(idx)] = float(sim)

    bm25_ranked = [idx for idx, _ in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)]
    vec_ranked = [idx for idx, _ in sorted(vec_scores.items(), key=lambda x: x[1], reverse=True)]
    bm25_pos = {idx: r for r, idx in enumerate(bm25_ranked)}
    vec_pos = {idx: r for r, idx in enumerate(vec_ranked)}

    scored_scoped: list[tuple[int, float, int]] = []
    for hits, idx in matched_indices:
        rrf_sc = 0.5 / (60 + bm25_pos.get(idx, 999) + 1) + 0.5 / (60 + vec_pos.get(idx, 999) + 1)
        # Prefer max_hits tier first, ranked by RRF within tier
        tier = 1 if hits == max_hits else 0
        scored_scoped.append((tier, hits + rrf_sc * 10.0, idx))
    scored_scoped.sort(key=lambda x: (x[0], x[1]), reverse=True)

    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    for _, sc, idx in scored_scoped[:recall_k]:
        seen.add(idx)
        c = store.chunks[idx]
        candidates.append(
            {
                "chunk_id": c["chunk_id"],
                "context": c["text"],
                "text": c["text"],
                "metadata": c["metadata"],
                "score": float(sc),
                "entity_hits": entity_match_count(c, q_ents_low),
                "entity_coverage": entity_match_count(c, q_ents_low) / len(q_ents_low),
                "index": idx,
            }
        )
    # Pad up to recall_k with base RRF if scoped pool < recall_k
    for r in base_pool:
        if len(candidates) >= recall_k:
            break
        if r["index"] not in seen:
            seen.add(r["index"])
            item = dict(r)
            item["entity_hits"] = 0
            item["entity_coverage"] = 0.0
            candidates.append(item)

    return candidates, q_ents
