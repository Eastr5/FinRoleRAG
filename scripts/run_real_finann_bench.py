#!/usr/bin/env python3
"""Real Chinese Financial Long-Announcement RAG Benchmark (ChFinAnn-RAG).

Runs a controlled 3-way production RAG ablation over 1,198 real Chinese A-share
listed company announcement chunks (400 filings from EMNLP 2019 ChFinAnn, 150
unambiguous real multi-party role & control questions, 100% with same-company
multi-date sibling filings in-corpus):

  1. standard_hybrid_rerank (Baseline):
     Raw chunks + Bilingual BM25/BGE-M3 RRF (Top-20) -> BGE-Reranker-v2-M3 (Top-5).
  2. header_enriched_hybrid_rerank (Ablation — Doc-Level Metadata Propagation ONLY):
     Prepends ingestion-time announcement header (company full/short name, stock code,
     disclosure date, category) to every chunk before indexing/reranking/prompting,
     using the exact same global RRF (Top-20) -> BGE-Reranker-v2-M3 (Top-5).
  3. doc_scoped_dual_channel_rerank (Full Upgrade — Metadata Propagation + Dual-Channel):
     - Channel A (Scoped Top-3): parses company/org & disclosure date strictly from
       the query text -> scopes the 1,198-chunk pool via propagated document metadata
       -> scores with 0.50*rerank + 0.30*date_match + 0.20*entity_match -> Top-3.
     - Channel B (Global Fallback Top-2): deduplicated top-2 from global enriched
       hybrid rerank so the context stays at Top-5 and degrades gracefully.

All 3 methods use the exact same Top-5 context budget, STANDARD_PROMPT, and LLM.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt_mod
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.config.paths import load_env
from finrolerag.eval.semantic import get_embeddings_batch
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.prompts.benchmark_v1 import STANDARD_PROMPT
from finrolerag.query.hybrid_store import BilingualBM25
from finrolerag.query.reranker import _call_siliconflow_rerank_sync

BENCH_DIR = PROJECT_ROOT / "data" / "real_finann_bench"
OUT_DIR = PROJECT_ROOT / "results" / "phase6_real_finann"

_CN_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_ORG_RE = re.compile(
    r"([\u4e00-\u9fa5]{2,26}(?:集团股份有限公司|股份有限公司|有限责任公司|集团有限公司|有限公司|合伙企业|证券|银行|信托|人民法院|法院))"
)
_REFUSAL_RE = re.compile(
    r"(未提及|未涉及|没有提及|未提供|无法确定|无法回答|无相关信息|无法从.*获取|所给.*未|未披露|没有提供)"
)


def enrich_chunk_text(chunk: Dict[str, Any]) -> str:
    """Format chunk with ingestion-time document-level metadata header."""
    m = chunk["metadata"]
    header = (
        f"【公告来源：{m['company_full']}（简称：{m['company_short']}，代码：{m['stock_code']}）"
        f" | 公告日期：{m['announce_date']} | 类别：{m['event_category']}"
        f" | 第{m['chunk_index'] + 1}/{m['total_chunks']}段】"
    )
    return f"{header}\n{chunk['text']}"


def parse_query_date(question: str) -> Optional[str]:
    m = _CN_DATE_RE.search(question)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m2 = _ISO_DATE_RE.search(question)
    if m2:
        return f"{int(m2.group(1)):04d}-{int(m2.group(2)):02d}-{int(m2.group(3)):02d}"
    return None


def date_similarity(q_date: Optional[str], doc_date: str) -> float:
    if not q_date or not doc_date:
        return 0.0
    if q_date == doc_date:
        return 1.0
    try:
        d1 = dt_mod.date.fromisoformat(q_date)
        d2 = dt_mod.date.fromisoformat(doc_date)
        diff = abs((d1 - d2).days)
        if diff <= 3:
            return 0.45
        if diff <= 10:
            return 0.15
    except ValueError:
        pass
    return 0.0


def build_corpus_company_vocab(chunks: List[Dict[str, Any]]) -> Tuple[Set[str], Set[str]]:
    """Build ingestion-time company/stock vocabulary strictly from chunk metadata (like bank ECIF)."""
    shorts: Set[str] = set()
    fulls: Set[str] = set()
    for c in chunks:
        m = c["metadata"]
        if m.get("company_short"):
            shorts.add(m["company_short"])
        if m.get("company_full"):
            fulls.add(m["company_full"])
    return shorts, fulls


def parse_query_entities(
    question: str,
    known_shorts: Set[str],
    known_fulls: Set[str],
) -> Dict[str, Any]:
    """Extract company & org mentions strictly from question text + ingested company dictionary."""
    matched_companies: List[str] = []
    # Match longest first to prevent partial overlap
    for name in sorted(known_fulls | known_shorts, key=len, reverse=True):
        if len(name) >= 2 and name in question:
            matched_companies.append(name)

    org_mentions: List[str] = []
    for m in _ORG_RE.findall(question):
        cleaned = re.sub(r"^(?:在|由|向|对|将|与|和|股东|关于)+", "", m)
        if len(cleaned) >= 4 and cleaned not in org_mentions:
            org_mentions.append(cleaned)

    return {
        "companies": matched_companies,
        "orgs": org_mentions,
        "date": parse_query_date(question),
    }


def load_or_compute_embeddings(texts: List[str], cache_path: Path, label: str) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            print(f"[cache] Loaded {label} embeddings: {arr.shape}")
            return arr
    print(f"[embed] Computing {label} embeddings for {len(texts)} items via SiliconFlow BAAI/bge-m3...")
    t0 = time.time()
    all_vecs: List[List[float]] = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vecs = get_embeddings_batch(batch)
        all_vecs.extend(vecs)
        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(texts):
            print(f"  [{label}] {min(i + batch_size, len(texts))}/{len(texts)} ({time.time() - t0:.1f}s)")
    arr = np.asarray(all_vecs, dtype=np.float32)
    # L2 normalize for fast dot-product cosine
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    arr = arr / norms
    np.save(cache_path, arr)
    print(f"[embed] Saved {cache_path.name}: {arr.shape} in {time.time() - t0:.1f}s")
    return arr


class SimpleHybridIndex:
    """Bilingual BM25 + normalized dense cosine + RRF over a fixed chunk list."""

    def __init__(self, texts: List[str], embeddings: np.ndarray) -> None:
        self.texts = texts
        self.embeddings = embeddings
        self.bm25 = BilingualBM25()
        self.bm25.build(texts)

    def search_rrf(
        self,
        query: str,
        q_emb: np.ndarray,
        top_k: int = 20,
        candidate_indices: Optional[List[int]] = None,
        rrf_k: int = 60,
    ) -> List[Tuple[int, float]]:
        if candidate_indices is None:
            cand = list(range(len(self.texts)))
        else:
            cand = candidate_indices
        if not cand:
            return []

        # BM25 ranking
        bm25_scored = self.bm25.score_candidates(query, cand)
        bm25_ranks = {idx: rank + 1 for rank, (_, idx) in enumerate(bm25_scored)}

        # Dense cosine ranking
        cand_arr = np.asarray(cand, dtype=np.int64)
        sims = self.embeddings[cand_arr] @ q_emb
        order = np.argsort(-sims)
        vec_ranks = {int(cand_arr[pos]): rank + 1 for rank, pos in enumerate(order)}

        fused: List[Tuple[int, float]] = []
        for idx in cand:
            r_b = bm25_ranks.get(idx, len(cand) + 1)
            r_v = vec_ranks.get(idx, len(cand) + 1)
            score = 0.5 / (rrf_k + r_b) + 0.5 / (rrf_k + r_v)
            fused.append((idx, score))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:top_k]


def rerank_candidates(
    query: str,
    indices: List[int],
    texts: List[str],
    top_n: int,
) -> List[Tuple[int, float]]:
    if not indices:
        return []
    docs = [texts[i][:1000] for i in indices]
    last_err: Optional[Exception] = None
    for attempt in range(6):
        try:
            res = _call_siliconflow_rerank_sync(query, docs, top_n=min(top_n, len(docs)))
            out: List[Tuple[int, float]] = []
            for item in res:
                local_idx = int(item["index"])
                score = float(item.get("relevance_score", 0.0))
                out.append((indices[local_idx], score))
            return out
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if "429" in str(exc) or "TPM" in str(exc) or "rate" in str(exc).lower():
                wait_s = min(30.0, 4.0 * (attempt + 1))
                time.sleep(wait_s)
            else:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Rerank failed after retries: {last_err}")


def retrieve_all_methods(
    chunks: List[Dict[str, Any]],
    raw_texts: List[str],
    enriched_texts: List[str],
    raw_embs: np.ndarray,
    enriched_embs: np.ndarray,
    questions: List[Dict[str, Any]],
    q_embs: np.ndarray,
    cache_path: Path,
    workers: int = 8,
) -> Dict[str, Dict[str, Any]]:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(questions):
            print(f"[cache] Loaded retrieval+rerank cache for {len(cached)} questions.")
            return cached

    raw_index = SimpleHybridIndex(raw_texts, raw_embs)
    enr_index = SimpleHybridIndex(enriched_texts, enriched_embs)
    known_shorts, known_fulls = build_corpus_company_vocab(chunks)

    print(f"[retrieve] Running 3-way hybrid retrieval + BGE-Reranker-v2-M3 on {len(questions)} questions...")
    t0 = time.time()

    def _process_one(q_idx: int) -> Tuple[str, Dict[str, Any]]:
        q = questions[q_idx]
        qid = q["id"]
        q_text = q["question"]
        q_vec = q_embs[q_idx]

        # 1) standard_hybrid_rerank (raw chunks, global RRF Top-20 -> BGE-Reranker Top-5)
        raw_rrf = raw_index.search_rrf(q_text, q_vec, top_k=20)
        raw_reranked = rerank_candidates(q_text, [i for i, _ in raw_rrf], raw_texts, top_n=5)

        # 2) header_enriched_hybrid_rerank (doc-header enriched chunks, global RRF Top-20 -> BGE-Reranker Top-5)
        enr_rrf = enr_index.search_rrf(q_text, q_vec, top_k=20)
        enr_reranked = rerank_candidates(q_text, [i for i, _ in enr_rrf], enriched_texts, top_n=5)

        # 3) doc_scoped_dual_channel_rerank (Channel A: Entity+Date Metadata Scoped Top-3 + Channel B: Global Top-2)
        parsed = parse_query_entities(q_text, known_shorts, known_fulls)
        q_companies = set(parsed["companies"])
        q_orgs = parsed["orgs"]
        q_date = parsed["date"]

        scoped_indices: List[int] = []
        if q_companies:
            for idx, c in enumerate(chunks):
                m = c["metadata"]
                if m["company_short"] in q_companies or m["company_full"] in q_companies:
                    scoped_indices.append(idx)
        elif q_orgs:
            for idx, c in enumerate(chunks):
                ents = set(c["metadata"].get("doc_entities", []))
                if any(o in ents or o in c["text"] for o in q_orgs):
                    scoped_indices.append(idx)

        channel_a_selected: List[Tuple[int, float, str]] = []
        scoped_pool_size = len(scoped_indices)

        if scoped_indices:
            # If scoped pool > 20, pre-rank with RRF inside scoped pool
            if len(scoped_indices) > 20:
                scoped_rrf = enr_index.search_rrf(q_text, q_vec, top_k=20, candidate_indices=scoped_indices)
                scoped_for_rerank = [i for i, _ in scoped_rrf]
            else:
                scoped_for_rerank = scoped_indices

            scoped_reranked = rerank_candidates(
                q_text, scoped_for_rerank, enriched_texts, top_n=len(scoped_for_rerank)
            )

            # Combine rerank score + date match + org entity match
            fused_a: List[Tuple[int, float]] = []
            for idx, rr_sc in scoped_reranked:
                m = chunks[idx]["metadata"]
                d_sim = date_similarity(q_date, m["announce_date"])
                if q_orgs:
                    hay = enriched_texts[idx]
                    ent_hit = sum(1 for o in q_orgs if o in hay) / len(q_orgs)
                else:
                    ent_hit = 1.0
                # Normalize rerank score (already sigmoid 0..1 from BGE-Reranker-v2-M3)
                rr_norm = max(0.0, min(1.0, rr_sc))
                if q_date:
                    combo = 0.45 * rr_norm + 0.35 * d_sim + 0.20 * ent_hit
                else:
                    combo = 0.65 * rr_norm + 0.35 * ent_hit
                fused_a.append((idx, combo))
            fused_a.sort(key=lambda x: x[1], reverse=True)
            for idx, sc in fused_a[:3]:
                channel_a_selected.append((idx, sc, "A"))

        # Channel B: Global fallback Top-2 (or fill up to 5 total)
        dual_final: List[Tuple[int, float, str]] = list(channel_a_selected)
        seen_idx = {i for i, _, _ in dual_final}
        for idx, rr_sc in enr_reranked:
            if len(dual_final) >= 5:
                break
            if idx not in seen_idx:
                dual_final.append((idx, rr_sc, "B"))
                seen_idx.add(idx)

        return qid, {
            "parsed_query": parsed,
            "scoped_pool_size": scoped_pool_size,
            "standard_hybrid_rerank": [
                {"idx": i, "chunk_id": chunks[i]["chunk_id"], "doc_id": chunks[i]["doc_id"], "score": round(s, 5), "channel": "G"}
                for i, s in raw_reranked
            ],
            "header_enriched_hybrid_rerank": [
                {"idx": i, "chunk_id": chunks[i]["chunk_id"], "doc_id": chunks[i]["doc_id"], "score": round(s, 5), "channel": "G"}
                for i, s in enr_reranked
            ],
            "doc_scoped_dual_channel_rerank": [
                {"idx": i, "chunk_id": chunks[i]["chunk_id"], "doc_id": chunks[i]["doc_id"], "score": round(s, 5), "channel": ch}
                for i, s, ch in dual_final
            ],
        }

    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, i) for i in range(len(questions))]
        done = 0
        for fut in as_completed(futs):
            qid, rec = fut.result()
            results[qid] = rec
            done += 1
            if done % 25 == 0 or done == len(questions):
                print(f"  [retrieve] {done}/{len(questions)} ({time.time() - t0:.1f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


async def run_llm_for_method(
    method_name: str,
    questions: List[Dict[str, Any]],
    retrieval_map: Dict[str, Dict[str, Any]],
    raw_texts: List[str],
    enriched_texts: List[str],
    model: str,
    concurrency: int,
    out_file: Path,
) -> List[Dict[str, Any]]:
    if out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if len(existing) == len(questions) and all(r.get("prediction") for r in existing):
            print(f"[cache] Loaded LLM outputs for {method_name}: {len(existing)} rows")
            return existing

    sem = asyncio.Semaphore(concurrency)
    use_enriched = method_name != "standard_hybrid_rerank"
    texts_src = enriched_texts if use_enriched else raw_texts

    print(f"[llm] Generating {len(questions)} answers for {method_name} via {model} (concurrency={concurrency})...")
    t0 = time.time()
    completed = 0

    async def _call_one(q: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal completed
        qid = q["id"]
        hits = retrieval_map[qid][method_name]
        ctx_parts = []
        for rank, h in enumerate(hits, 1):
            body = texts_src[h["idx"]]
            if use_enriched:
                ctx_parts.append(f"[{rank}] {body}")
            else:
                ctx_parts.append(f"[{rank}] [{h['chunk_id']}]\n{body}")
        retrieved_context = "\n\n".join(ctx_parts)
        prompt = STANDARD_PROMPT.format(retrieved_context=retrieved_context, question=q["question"])

        err_msg = None
        async with sem:
            try:
                raw_ans = await call_llm_with_retry(
                    prompt,
                    temperature=0.0,
                    preferred_model=model,
                )
                pred = post_process_answer(raw_ans, q.get("answer", ""), method=method_name)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {str(exc)[:140]}"
                pred = ""
        completed += 1
        if completed % 30 == 0 or completed == len(questions):
            print(f"  [{method_name}] {completed}/{len(questions)} ({time.time() - t0:.1f}s)")

        return {
            "id": qid,
            "category": q["category"],
            "event_type": q["event_type"],
            "question": q["question"],
            "answer": q["answer"],
            "prediction": pred,
            "gold_doc_id": q["gold_doc_id"],
            "gold_evidence_chunk_ids": q["gold_evidence_chunk_ids"],
            "gold_fields": q["gold_fields"],
            "retrieved": hits,
            "error": err_msg,
        }

    tasks = [_call_one(q) for q in questions]
    rows = await asyncio.gather(*tasks)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    errs = sum(1 for r in rows if r.get("error"))
    print(f"[llm] Finished {method_name} in {time.time() - t0:.1f}s (errors={errs})")
    return rows


# ---------------------------------------------------------------------------
# Deterministic Gold-Role-Grounded Multi-Metric Evaluation
# ---------------------------------------------------------------------------

def _normalize_org(name: str) -> str:
    s = re.sub(r"\s+", "", name or "")
    return s


def _org_core_alias(name: str) -> str:
    """Strip common corporate suffixes to check core institutional match."""
    s = _normalize_org(name)
    for suf in (
        "股份有限公司", "有限责任公司", "集团有限公司", "有限公司", "有限合伙",
        "（有限合伙）", "(有限合伙)", "股份公司",
    ):
        s = s.replace(suf, "")
    return s


def match_role_entity(pred: str, gold_entity: str) -> bool:
    """Check whether prediction accurately names the gold target role entity."""
    if not gold_entity:
        return True
    p = _normalize_org(pred)
    g = _normalize_org(gold_entity)
    if g in p:
        return True
    core = _org_core_alias(g)
    if len(core) >= 3 and core in p:
        return True
    # Bank branch tolerance: e.g. "上海浦东发展银行股份有限公司杭州西湖支行" -> "浦发银行杭州西湖支行" or branch name + bank keyword
    m_branch = re.search(r"([\u4e00-\u9fa5]{2,10}(?:分行|支行|营业部))", g)
    if m_branch and m_branch.group(1) in p:
        return True
    # Court short name tolerance: e.g. "广东省广州市越秀区人民法院" -> "广州市越秀区人民法院" / "越秀区人民法院"
    m_court = re.search(r"([\u4e00-\u9fa5]{2,10}(?:中级人民法院|高级人民法院|人民法院))", g)
    if m_court and m_court.group(1) in p:
        return True
    return False


def parse_cn_number(text: str) -> List[float]:
    """Extract numeric values (converting 万/亿 units to raw floats) from Chinese financial text."""
    s = text.replace(",", "").replace("，", "").replace(" ", "")
    vals: List[float] = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(亿|万)?", s):
        v = float(m.group(1))
        unit = m.group(2)
        if unit == "亿":
            v *= 1e8
        elif unit == "万":
            v *= 1e4
        vals.append(v)
    return vals


def match_numeric(pred: str, gold_num_str: str) -> bool:
    gold_vals = parse_cn_number(gold_num_str)
    if not gold_vals:
        return False
    g_val = gold_vals[0]
    if g_val <= 0:
        return False
    pred_vals = parse_cn_number(pred)
    for pv in pred_vals:
        # Allow 0.5% rounding tolerance (e.g. 152999169股 vs 15300万股 or 1.53亿股)
        if abs(pv - g_val) / g_val <= 0.005:
            return True
    return False


def detect_cross_filing_intrusion(
    pred: str,
    gold_doc_text: str,
    gold_fields: Dict[str, Any],
    all_corpus_orgs: Set[str],
) -> Tuple[bool, List[str]]:
    """Detect whether prediction mentions a financial institution/court/company NOT in the target filing."""
    if _REFUSAL_RE.search(pred):
        return False, []
    found_orgs = _ORG_RE.findall(pred)
    gold_hay = _normalize_org(gold_doc_text) + " " + _normalize_org(str(gold_fields))
    intrusions: List[str] = []
    for raw_o in found_orgs:
        o = re.sub(r"^(?:在|由|向|对|将|与|和|为|是|给|股东|质权人|机构|公司|冻结)+", "", raw_o)
        if len(o) < 4:
            continue
        # Skip generic references
        if o in ("股份有限公司", "有限责任公司", "集团有限公司", "人民法院", "金融机构"):
            continue
        core = _org_core_alias(o)
        if _normalize_org(o) in gold_hay or (len(core) >= 4 and core in gold_hay):
            continue
        # Confirm it is an actual intruder entity (either in corpus org vocab or a concrete bank/broker/court/company)
        if o in all_corpus_orgs or any(k in o for k in ("银行", "证券", "信托", "法院", "有限")):
            intrusions.append(o)
    return bool(intrusions), intrusions


def evaluate_all_methods(
    methods_rows: Dict[str, List[Dict[str, Any]]],
    chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    # Build doc_id -> full doc text and corpus org vocabulary
    doc_texts: Dict[str, str] = {}
    all_orgs: Set[str] = set()
    for c in chunks:
        did = c["doc_id"]
        doc_texts[did] = doc_texts.get(did, "") + "\n" + c["text"]
        for e in c["metadata"].get("doc_entities", []):
            if len(e) >= 4:
                all_orgs.add(e)

    # Compute BGE-M3 semantic similarity between prediction and reference answer in batches
    print("[eval] Computing BGE-M3 semantic similarity for predictions vs reference answers...")
    ref_answers = [r["answer"] for r in next(iter(methods_rows.values()))]
    ref_embs_list: List[List[float]] = []
    for i in range(0, len(ref_answers), 32):
        ref_embs_list.extend(get_embeddings_batch(ref_answers[i : i + 32]))
    ref_embs = np.asarray(ref_embs_list, dtype=np.float32)
    ref_embs /= np.maximum(np.linalg.norm(ref_embs, axis=1, keepdims=True), 1e-9)

    summary: Dict[str, Any] = {}
    per_question_eval: Dict[str, List[Dict[str, Any]]] = {}

    for m_name, rows in methods_rows.items():
        preds = [r["prediction"] or "" for r in rows]
        pred_embs_list: List[List[float]] = []
        for i in range(0, len(preds), 32):
            pred_embs_list.extend(get_embeddings_batch(preds[i : i + 32]))
        pred_embs = np.asarray(pred_embs_list, dtype=np.float32)
        pred_embs /= np.maximum(np.linalg.norm(pred_embs, axis=1, keepdims=True), 1e-9)
        sem_sims = np.sum(pred_embs * ref_embs, axis=1).tolist()

        eval_items = []
        for idx, r in enumerate(rows):
            hits = r["retrieved"]
            gold_doc = r["gold_doc_id"]
            gold_ev_set = set(r["gold_evidence_chunk_ids"])

            doc_ids = [h["doc_id"] for h in hits]
            cids = [h["chunk_id"] for h in hits]

            doc_r1 = int(len(doc_ids) >= 1 and doc_ids[0] == gold_doc)
            doc_r3 = int(gold_doc in doc_ids[:3])
            doc_r5 = int(gold_doc in doc_ids[:5])
            doc_mrr = 0.0
            for rk, d in enumerate(doc_ids[:5], 1):
                if d == gold_doc:
                    doc_mrr = 1.0 / rk
                    break

            ev_r1 = int(len(cids) >= 1 and cids[0] in gold_ev_set)
            ev_r3 = int(any(c in gold_ev_set for c in cids[:3]))
            ev_r5 = int(any(c in gold_ev_set for c in cids[:5]))
            ev_mrr = 0.0
            for rk, c in enumerate(cids[:5], 1):
                if c in gold_ev_set:
                    ev_mrr = 1.0 / rk
                    break

            gf = r["gold_fields"]
            is_role_q = bool(gf.get("target_role_entity"))
            ent_hit = match_role_entity(r["prediction"], gf.get("target_role_entity", "")) if is_role_q else None
            num_hit = match_numeric(r["prediction"], gf.get("target_numeric", ""))
            intruded, intr_list = detect_cross_filing_intrusion(
                r["prediction"], doc_texts.get(gold_doc, ""), gf, all_orgs
            )
            refused = bool(_REFUSAL_RE.search(r["prediction"]))

            eval_items.append({
                "id": r["id"],
                "category": r["category"],
                "event_type": r["event_type"],
                "doc_r1": doc_r1,
                "doc_r3": doc_r3,
                "doc_r5": doc_r5,
                "doc_mrr5": doc_mrr,
                "ev_r1": ev_r1,
                "ev_r3": ev_r3,
                "ev_r5": ev_r5,
                "ev_mrr5": ev_mrr,
                "is_role_q": is_role_q,
                "role_entity_hit": ent_hit,
                "numeric_hit": num_hit,
                "exact_both_hit": bool((ent_hit is not False) and num_hit and not intruded),
                "intruded": intruded,
                "intrusions": intr_list,
                "refused": refused,
                "bge_sem": float(sem_sims[idx]),
            })

        per_question_eval[m_name] = eval_items

        def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(subset)
            if n == 0:
                return {"n": 0}
            role_sub = [x for x in subset if x["is_role_q"]]
            return {
                "n": n,
                "doc_recall_at_1": round(sum(x["doc_r1"] for x in subset) / n, 4),
                "doc_recall_at_3": round(sum(x["doc_r3"] for x in subset) / n, 4),
                "doc_recall_at_5": round(sum(x["doc_r5"] for x in subset) / n, 4),
                "doc_mrr_at_5": round(sum(x["doc_mrr5"] for x in subset) / n, 4),
                "ev_recall_at_1": round(sum(x["ev_r1"] for x in subset) / n, 4),
                "ev_recall_at_3": round(sum(x["ev_r3"] for x in subset) / n, 4),
                "ev_recall_at_5": round(sum(x["ev_r5"] for x in subset) / n, 4),
                "ev_mrr_at_5": round(sum(x["ev_mrr5"] for x in subset) / n, 4),
                "role_entity_acc": round(
                    sum(1 for x in role_sub if x["role_entity_hit"]) / len(role_sub), 4
                ) if role_sub else None,
                "numeric_acc": round(sum(1 for x in subset if x["numeric_hit"]) / n, 4),
                "exact_both_acc": round(sum(1 for x in subset if x["exact_both_hit"]) / n, 4),
                "intrusion_rate": round(sum(1 for x in subset if x["intruded"]) / n, 4),
                "refusal_rate": round(sum(1 for x in subset if x["refused"]) / n, 4),
                "bge_semantic_sim": round(sum(x["bge_sem"] for x in subset) / n, 4),
            }

        summary[m_name] = {
            "all_150": _agg(eval_items),
            "role_125": _agg([x for x in eval_items if x["is_role_q"]]),
            "pledge_forward_60": _agg([x for x in eval_items if x["category"] == "pledge_ask_pledgee"]),
            "pledge_reverse_30": _agg([x for x in eval_items if x["category"] == "pledge_ask_pledger"]),
            "freeze_35": _agg([x for x in eval_items if x["category"] == "freeze_ask_court"]),
            "repurchase_control_25": _agg([x for x in eval_items if x["category"] == "repurchase_control"]),
        }

    return {"summary": summary, "per_question": per_question_eval}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--rerank-workers", type=int, default=8)
    args = parser.parse_args()

    load_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks_data = json.loads((BENCH_DIR / "chunks.json").read_text(encoding="utf-8"))
    questions_data = json.loads((BENCH_DIR / "questions.json").read_text(encoding="utf-8"))
    chunks = chunks_data["chunks"]
    questions = questions_data["questions"]

    raw_texts = [c["text"] for c in chunks]
    enriched_texts = [enrich_chunk_text(c) for c in chunks]
    q_texts = [q["question"] for q in questions]

    raw_embs = load_or_compute_embeddings(raw_texts, BENCH_DIR / "embeddings_raw.npy", "raw_chunks")
    enr_embs = load_or_compute_embeddings(enriched_texts, BENCH_DIR / "embeddings_enriched.npy", "enriched_chunks")
    q_embs = load_or_compute_embeddings(q_texts, BENCH_DIR / "embeddings_queries.npy", "queries")

    retrieval_map = retrieve_all_methods(
        chunks=chunks,
        raw_texts=raw_texts,
        enriched_texts=enriched_texts,
        raw_embs=raw_embs,
        enriched_embs=enr_embs,
        questions=questions,
        q_embs=q_embs,
        cache_path=OUT_DIR / "retrieval_rerank_cache.json",
        workers=args.rerank_workers,
    )

    methods = [
        "standard_hybrid_rerank",
        "header_enriched_hybrid_rerank",
        "doc_scoped_dual_channel_rerank",
    ]

    async def _run_all() -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for m in methods:
            out[m] = await run_llm_for_method(
                method_name=m,
                questions=questions,
                retrieval_map=retrieval_map,
                raw_texts=raw_texts,
                enriched_texts=enriched_texts,
                model=args.model,
                concurrency=args.concurrency,
                out_file=OUT_DIR / f"results_{m}.json",
            )
        return out

    methods_rows = asyncio.run(_run_all())
    eval_report = evaluate_all_methods(methods_rows, chunks)
    (OUT_DIR / "multimetric_eval.json").write_text(
        json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n================ REAL FINANN-RAG 3-WAY SUMMARY (ALL 150) ================")
    for m in methods:
        s = eval_report["summary"][m]["all_150"]
        r = eval_report["summary"][m]["role_125"]
        print(
            f"{m:34s} | DocR@1={s['doc_recall_at_1']*100:5.1f}% EvR@1={s['ev_recall_at_1']*100:5.1f}% "
            f"EvR@5={s['ev_recall_at_5']*100:5.1f}% MRR={s['ev_mrr_at_5']:.3f} | "
            f"RoleEnt={r['role_entity_acc']*100:5.1f}% Num={s['numeric_acc']*100:5.1f}% "
            f"Both={s['exact_both_acc']*100:5.1f}% Intr={s['intrusion_rate']*100:4.1f}% "
            f"Refuse={s['refusal_rate']*100:4.1f}% BGE={s['bge_semantic_sim']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
