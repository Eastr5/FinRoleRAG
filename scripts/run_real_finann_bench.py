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
       -> scores with 0.45*rerank + 0.35*date_match + 0.20*entity_match -> Top-3.
     - Channel B (Global Fallback Top-2): deduplicated top-2 from global enriched
       hybrid rerank so the context stays at Top-5 and degrades gracefully.

All 3 methods use the exact same Top-5 context budget, STANDARD_PROMPT, and LLM.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt_mod
import json
import hashlib
import os
from tempfile import NamedTemporaryFile
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.config.paths import load_env
from finrolerag.config.llm import get_llm_config, get_embedding_config, get_rerank_config
from finrolerag.eval.finann import field_slices, retrieval_slices, score_methods
from finrolerag.query.filings import FilingCatalog, VARIANTS, vary_question
from finrolerag.tracking.cache import code_fingerprint, fingerprint, public_model, write_json
from finrolerag.eval.semantic import get_embeddings_batch
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.prompts.benchmark_v1 import STANDARD_PROMPT
from finrolerag.query.hybrid_store import BilingualBM25
from finrolerag.query.reranker import _call_siliconflow_rerank_sync

BENCH_DIR = PROJECT_ROOT / "data" / "real_finann_bench"
OUT_DIR = PROJECT_ROOT / "results" / "phase6_real_finann"

METHODS = ("standard_hybrid_rerank", "header_enriched_hybrid_rerank", "doc_scoped_dual_channel_rerank")
RUN_ROOT = PROJECT_ROOT / "results" / "runs" / "real_finann"
RETRIEVER_VERSION = code_fingerprint(
    Path(__file__), PROJECT_ROOT / "finrolerag/query/filings.py",
    PROJECT_ROOT / "finrolerag/query/hybrid_store.py", PROJECT_ROOT / "finrolerag/query/reranker.py",
)
READER_VERSION = code_fingerprint(PROJECT_ROOT / "finrolerag/llm/client.py", PROJECT_ROOT / "finrolerag/config/llm.py")
EMBEDDING_VERSION = code_fingerprint(PROJECT_ROOT / "finrolerag/eval/semantic.py")


def enrich_chunk_text(chunk: Dict[str, Any]) -> str:
    """Format chunk with ingestion-time document-level metadata header."""
    m = chunk["metadata"]
    header = (
        f"【公告来源：{m['company_full']}（简称：{m['company_short']}，代码：{m['stock_code']}）"
        f" | 公告日期：{m['announce_date']} | 类别：{m['event_category']}"
        f" | 第{m['chunk_index'] + 1}/{m['total_chunks']}段】"
    )
    return f"{header}\n{chunk['text']}"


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


def load_or_compute_embeddings(texts: List[str], cache_path: Path, label: str) -> np.ndarray:
    key = fingerprint(EMBEDDING_VERSION, public_model(get_embedding_config()), texts)
    cache_path = cache_path.with_name(f"{cache_path.stem}_{key}.npy")
    if cache_path.exists():
        arr = np.load(cache_path, allow_pickle=False)
        if arr.ndim == 2 and arr.shape[0] == len(texts) and np.isfinite(arr).all() and np.all(np.linalg.norm(arr, axis=1) > 0):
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
    if len(arr) != len(texts) or not np.isfinite(arr).all() or (norms == 0).any():
        raise ValueError(f"Incomplete or zero embeddings for {label}; retry the embedding service.")
    arr = arr / norms
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".npy", dir=cache_path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.save(temp_path, arr)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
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
    key = fingerprint(RETRIEVER_VERSION, public_model(get_rerank_config()),
                      chunks, raw_texts, enriched_texts, [(q["id"], q["question"]) for q in questions],
                      [hashlib.sha256(v.tobytes()).hexdigest() for v in (raw_embs, enriched_embs, q_embs)])
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == key:
            return cached["results"]

    raw_index = SimpleHybridIndex(raw_texts, raw_embs)
    enr_index = SimpleHybridIndex(enriched_texts, enriched_embs)
    catalog = FilingCatalog(chunks)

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
        parsed = catalog.parse(q_text)
        q_orgs = parsed["orgs"]
        q_date = parsed["date"]

        scoped_indices = catalog.scope(parsed)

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

    write_json(cache_path, {"fingerprint": key, "results": results})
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
    saved = {}
    if out_file.exists():
        saved = {row["id"]: row for row in json.loads(out_file.read_text(encoding="utf-8"))}
    reader = public_model(get_llm_config(model))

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

        key = fingerprint(READER_VERSION, reader, os.getenv("DEEPSEEK_THINKING"), 0.0, q, hits, prompt)
        old = saved.get(qid, {})
        if old.get("input_fingerprint") == key and old.get("raw_prediction") and not old.get("error"):
            return {**old, "prediction": post_process_answer(old["raw_prediction"])}
        raw_ans = None
        err_msg = None
        async with sem:
            try:
                raw_ans = await call_llm_with_retry(
                    prompt,
                    temperature=0.0,
                    preferred_model=model, allow_fallback=False,
                )
                pred = post_process_answer(raw_ans)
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
            "raw_prediction": raw_ans,
            "model": model,
            "input_fingerprint": key,
            "gold_doc_id": q["gold_doc_id"],
            "gold_evidence_chunk_ids": q["gold_evidence_chunk_ids"],
            "gold_fields": q["gold_fields"],
            "retrieved": hits,
            "error": err_msg,
        }

    tasks = [_call_one(q) for q in questions]
    rows = await asyncio.gather(*tasks)
    write_json(out_file, rows)
    errs = sum(1 for r in rows if r.get("error"))
    print(f"[llm] Finished {method_name} in {time.time() - t0:.1f}s (errors={errs})")
    return rows


def add_semantic_scores(report: dict, methods_rows: dict) -> None:
    """Compute cosine on the same ID-aligned predictions as field scoring."""
    for method, rows in methods_rows.items():
        ref = np.asarray(get_embeddings_batch([r["answer"] for r in rows]))
        pred = np.asarray(get_embeddings_batch([r["prediction"] or " " for r in rows]))
        norms = np.linalg.norm(ref, axis=1) * np.linalg.norm(pred, axis=1)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Semantic scoring received invalid embeddings")
        scores = np.sum(ref * pred, axis=1) / norms
        for row, score in zip(report["per_question"][method], scores):
            row["bge_sem"] = float(score)
        report["summary"][method] = field_slices(report["per_question"][method])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--rerank-workers", type=int, default=8)
    parser.add_argument("--query-variant", choices=VARIANTS, default="original")
    parser.add_argument("--output-dir", type=Path, default=RUN_ROOT, help="Parent for fingerprinted runs")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip reader and semantic API calls")
    args = parser.parse_args()

    load_env()

    chunks_data = json.loads((BENCH_DIR / "chunks.json").read_text(encoding="utf-8"))
    questions_data = json.loads((BENCH_DIR / "questions.json").read_text(encoding="utf-8"))
    chunks = chunks_data["chunks"]
    questions = [vary_question(q, args.query_variant) for q in questions_data["questions"]]
    run_key = fingerprint(RETRIEVER_VERSION, READER_VERSION, EMBEDDING_VERSION,
                          code_fingerprint(PROJECT_ROOT / "finrolerag/pipeline/postprocess.py", PROJECT_ROOT / "finrolerag/eval/finann.py"),
                          chunks, questions, STANDARD_PROMPT,
                          public_model(get_llm_config(args.model)), os.getenv("DEEPSEEK_THINKING"),
                          public_model(get_embedding_config()), public_model(get_rerank_config()))
    out_dir = args.output_dir / args.query_variant / run_key[:20]
    cache_dir = args.output_dir / "embeddings"
    print(f"Run directory: {out_dir}")
    write_json(out_dir / "run_manifest.json", {"fingerprint": run_key, "variant": args.query_variant,
               "reader": args.model, "embedding": get_embedding_config()["model"],
               "reranker": get_rerank_config()["model"], "questions": len(questions)})

    raw_texts = [c["text"] for c in chunks]
    enriched_texts = [enrich_chunk_text(c) for c in chunks]
    q_texts = [q["question"] for q in questions]

    raw_embs = load_or_compute_embeddings(raw_texts, cache_dir / "embeddings_raw.npy", "raw_chunks")
    enr_embs = load_or_compute_embeddings(enriched_texts, cache_dir / "embeddings_enriched.npy", "enriched_chunks")
    q_embs = load_or_compute_embeddings(q_texts, cache_dir / "embeddings_queries.npy", "queries")

    retrieval_map = retrieve_all_methods(
        chunks=chunks,
        raw_texts=raw_texts,
        enriched_texts=enriched_texts,
        raw_embs=raw_embs,
        enriched_embs=enr_embs,
        questions=questions,
        q_embs=q_embs,
        cache_path=out_dir / "retrieval_rerank_cache.json",
        workers=args.rerank_workers,
    )

    summary = {}
    for method in METHODS:
        hits = {qid: [h["chunk_id"] for h in rec[method]] for qid, rec in retrieval_map.items()}
        summary[method], _ = retrieval_slices(questions, chunks, hits)
    write_json(out_dir / "retrieval_eval.json", summary)
    if args.retrieval_only:
        return

    async def _run_all() -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for m in METHODS:
            out[m] = await run_llm_for_method(
                method_name=m,
                questions=questions,
                retrieval_map=retrieval_map,
                raw_texts=raw_texts,
                enriched_texts=enriched_texts,
                model=args.model,
                concurrency=args.concurrency,
                out_file=out_dir / f"results_{m}.json",
            )
        return out

    methods_rows = asyncio.run(_run_all())
    report = score_methods(methods_rows, chunks, questions)
    write_json(out_dir / "field_eval.json", report)
    add_semantic_scores(report, methods_rows)
    write_json(out_dir / "multimetric_eval.json", report)
    for method, slices in report["summary"].items():
        print(method, slices["all_150"])


if __name__ == "__main__":
    main()
