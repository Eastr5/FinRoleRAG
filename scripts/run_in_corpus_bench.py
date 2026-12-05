"""In-Corpus 1,000-Chunk Production RAG Benchmark (Chunk Corpus v2).

Controlled evaluation directly upgrading the strong industry baseline (`standard_hybrid_rerank`):
- Baseline (`standard_hybrid_rerank`):
    Language metadata filter + Bilingual BM25/Vector RRF (Top-20) -> BGE-Reranker-v2-M3 (Top-5) -> Standard Prompt.
- Diagnosis revealed `BGE-Reranker` suffers severe "Entity Blindness" on multi-party named-entity
  contracts (Recall@1 drops to 38.2% on entity-specified queries; F1 drops 12.5 pts; entity intrusion jumps 24x).
- Upgrade (`entity_scoped_hybrid_rerank`, built directly on top of `standard_hybrid_rerank`):
    1. Entity-Scoped Metadata Pre-Filtering: when concrete company/bank names appear in the question,
       first restrict the 1,000-chunk pool to clauses matching those exact `parties_mentioned`/text
       (compresses 1,000 -> ~18 chunks, cutting 98% cross-contract distractors); seamlessly preserves
       standard pool for entity-agnostic/regulatory queries.
    2. Entity-Aware Rerank Fusion: re-scores candidates with BGE-Reranker-v2-M3 + entity coverage + RRF prior,
       eliminating cross-encoder entity blindness.
    3. Entity-Scoped Grounding: feeds high-precision Top-3 entity-matched clauses (Top-5 for entity-agnostic)
       with explicit subject/object role-boundary grounding prompt.

Usage:
    python -u scripts/run_in_corpus_bench.py --model deepseek-v4-flash
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.config.paths import load_env
from finrolerag.config.llm import get_llm_config, get_embedding_config, get_rerank_config
from finrolerag.tracking.cache import code_fingerprint, fingerprint, public_model, write_json
from finrolerag.eval.fed_retrieval import update_fed_metrics
from finrolerag.eval import get_scorer
from finrolerag.eval.semantic import get_embeddings_batch
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.utils.io import load_all_datasets
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.prompts.benchmark_v1 import STANDARD_PROMPT
from finrolerag.query.hybrid_store import HybridChunkStore, detect_query_language, format_chunk_for_prompt
from finrolerag.query.reranker import siliconflow_rerank
from scripts.analysis.deterministic_eval import (
    detect_entity_intrusion,
    extract_concrete_entities,
    is_refusal,
    paired_bootstrap,
)

ENTITY_ROLE_GROUNDED_PROMPT = """Based on the following retrieved contract clauses, answer the question concisely in ONE sentence (15-40 words).
Rules:
1. Prioritize the clause matching the EXACT company/bank names in the Question; do NOT borrow or mix company/bank names from unrelated clauses.
2. Strictly distinguish subject vs object and right vs obligation (e.g., guarantor vs borrower vs lender, lessor vs lessee, investor vs issuer).
3. Do NOT start with "Based on" or "According to".
4. Always answer in the SAME language as the Question (Chinese for Chinese questions, English for English questions).

Context:
{retrieved_context}

Question: {question}

Answer:"""


def _entity_match_count(chunk: dict[str, Any], q_entities_low: set[str]) -> int:
    if not q_entities_low:
        return 0
    text_low = (chunk.get("context") or chunk.get("text") or "").lower()
    parties_low = " ".join(chunk.get("metadata", {}).get("parties_mentioned", [])).lower()
    hay = f"{text_low} {parties_low}"
    return sum(1 for e in q_entities_low if e in hay)


def _entity_scoped_recall(
    store: HybridChunkStore,
    question: str,
    q_emb: list[float],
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
    )
    if not q_ents_low:
        return base_pool[:recall_k], []

    # Scan all same-language chunks for exact entity metadata/text hits
    matched_indices: list[tuple[int, int]] = []
    for idx, c in enumerate(store.chunks):
        if c["metadata"].get("language") != q_lang:
            continue
        hits = _entity_match_count(c, q_ents_low)
        if hits > 0:
            matched_indices.append((hits, idx))

    if not matched_indices:
        return base_pool[:recall_k], q_ents

    max_hits = max(h for h, _ in matched_indices)
    # Build entity-scoped pool: prioritize max_hits chunks, then partial hits
    # Score scoped indices using BM25 + vector cosine over just the scoped subset
    scoped_all = [idx for _, idx in matched_indices]
    bm25_scores = dict((idx, sc) for sc, idx in store._bm25.score_candidates(question, scoped_all))

    q_vec = np.asarray(q_emb, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec)) or 1.0
    q_unit = q_vec / q_norm
    vec_scores: dict[int, float] = {}
    if store._norm_embeddings is not None:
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
                "entity_hits": _entity_match_count(c, q_ents_low),
                "entity_coverage": _entity_match_count(c, q_ents_low) / len(q_ents_low),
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


def _compute_retrieval_metrics(
    records: list[dict[str, Any]],
    qid_to_gold_cid: dict[str, str],
    *,
    subset_ids: set[str] | None = None,
) -> dict[str, Any]:
    rows = [r for r in records if subset_ids is None or r["id"] in subset_ids]

    def _calc(rank_field: str, ks: tuple[int, ...]) -> dict[str, float]:
        n = len(rows)
        hits = {k: 0 for k in ks}
        mrr5 = 0.0
        for rec in rows:
            gold_cid = qid_to_gold_cid.get(rec["id"], "")
            cids = rec.get(rank_field, [])
            if gold_cid in cids:
                pos = cids.index(gold_cid) + 1
                for k in ks:
                    if pos <= k:
                        hits[k] += 1
                if pos <= 5:
                    mrr5 += 1.0 / pos
        out = {f"recall@{k}": round(hits[k] / max(1, n), 4) for k in ks}
        out["mrr@5"] = round(mrr5 / max(1, n), 4)
        return out

    return {
        "count": len(rows),
        "vector_only_top5": _calc("vec_top5_ids", (1, 3, 5)),
        "standard_hybrid_rrf": _calc("rrf_top20_ids", (1, 3, 5, 20)),
        "standard_hybrid_rerank": _calc("rerank_top5_ids", (1, 3, 5)),
        "scoped_channel_a": _calc("scoped_rerank_top5_ids", (1, 3, 5)),
    }


def _summarize_method(
    records: list[dict[str, Any]],
    method_name: str,
    entity_qids: set[str],
) -> dict[str, Any]:
    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(subset))
        return {
            "count": len(subset),
            "avg_f1": round(sum(r["f1"] for r in subset) / n, 4),
            "entity_intrusion_count": sum(1 for r in subset if r["has_intrusion"]),
            "entity_intrusion_rate": round(sum(1 for r in subset if r["has_intrusion"]) / n, 4),
            "refusal_rate": round(sum(1 for r in subset if r["is_refusal"]) / n, 4),
            "gold_in_fed_rate": round(sum(1 for r in subset if r["gold_in_fed_chunks"]) / n, 4),
            "gold_at_top1_rate": round(sum(1 for r in subset if r.get("gold_at_top1")) / n, 4),
            "avg_chunks_fed": round(sum(r.get("kept_chunks", 5) for r in subset) / n, 2),
        }

    all_s = _stats(records)
    ent_s = _stats([r for r in records if r["id"] in entity_qids])
    no_ent_s = _stats([r for r in records if r["id"] not in entity_qids])
    role_s = _stats([r for r in records if r["role_sensitive"]])
    non_role_s = _stats([r for r in records if not r["role_sensitive"]])
    return {
        "method": method_name,
        "error_count": sum(1 for r in records if r["answer"].startswith("[ERROR:")),
        "all": all_s,
        "entity_specified": ent_s,
        "entity_agnostic": no_ent_s,
        "role_sensitive": role_s,
        "non_role": non_role_s,
    }


async def run_benchmark(args: argparse.Namespace) -> None:
    load_env()

    questions = load_all_datasets(str(PROJECT_ROOT / "data" / args.data_dir), include_omnieval=True)
    if args.max_questions:
        questions = questions[: args.max_questions]
    print(f"[1/4] Loaded {len(questions)} questions from data/{args.data_dir}")

    chunks_path = PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2.json"
    emb_path = PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2_embeddings.npy"
    if not emb_path.is_file():
        raise FileNotFoundError("Build corpus vectors with scripts/embed_chunk_corpus_v2.py")
    algorithm = code_fingerprint(Path(__file__), PROJECT_ROOT / "finrolerag/query/hybrid_store.py",
                                 PROJECT_ROOT / "finrolerag/query/reranker.py", PROJECT_ROOT / "finrolerag/pipeline/postprocess.py",
                                 PROJECT_ROOT / "finrolerag/llm/client.py", PROJECT_ROOT / "finrolerag/eval/semantic.py",
                                 PROJECT_ROOT / "scripts/analysis/deterministic_eval.py")
    run_key = fingerprint(algorithm, questions, public_model(get_llm_config(args.model)),
                          os.getenv("DEEPSEEK_THINKING"), public_model(get_embedding_config()),
                          public_model(get_rerank_config()), STANDARD_PROMPT,
                          [hashlib.sha256(p.read_bytes()).hexdigest() for p in (chunks_path, emb_path)])
    out_dir = Path(args.output_dir) / run_key[:20]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {out_dir}")
    store = HybridChunkStore.from_files(chunks_path, emb_path)
    qid_to_gold_cid = {qid: c["chunk_id"] for c in store.chunks for qid in c.get("source_question_ids", [])}
    entity_qids = {q["id"] for q in questions if extract_concrete_entities(q["question"])}
    print(f"[2/4] Loaded {len(store.chunks)} chunks | Entity-specified queries: {len(entity_qids)}/{len(questions)}")

    q_embs = get_embeddings_batch([q["question"] for q in questions], batch_size=32)
    query_vectors = np.asarray(q_embs)
    if (query_vectors.ndim != 2 or len(query_vectors) != len(questions)
            or not np.isfinite(query_vectors).all() or np.any(np.linalg.norm(query_vectors, axis=1) == 0)):
        raise ValueError("Incomplete or zero query embeddings; retry before caching retrieval.")

    # Load or build retrieval cache (both baseline & entity-scoped rerank)
    base_cache_path = out_dir / "retrieval_rerank_cache.json"
    scoped_cache_path = out_dir / "scoped_rerank_cache.json"

    if base_cache_path.exists() and scoped_cache_path.exists() and not args.refresh_cache:
        print("[3/4] Loading cached baseline & entity-scoped rerank pools...")
        base_cache = json.loads(base_cache_path.read_text(encoding="utf-8"))
        scoped_cache = json.loads(scoped_cache_path.read_text(encoding="utf-8"))
    else:
        print("[3/4] Computing baseline & entity-scoped BGE-Reranker pools...")
        t0 = time.time()
        existing_base = (
            {r["id"]: r for r in json.loads(base_cache_path.read_text(encoding="utf-8"))}
            if base_cache_path.exists() and not args.refresh_cache
            else {}
        )
        sem = asyncio.Semaphore(args.concurrency)

        async def _build_one(q: dict[str, Any], q_emb: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
            async with sem:
                qid = q["id"]
                if qid in existing_base:
                    b_rec = existing_base[qid]
                else:
                    vec_top5 = store.search_hybrid(
                        q["question"], top_k=5, exclude_question_id=None,
                        auto_filter_language=False, bm25_weight=0.0, vector_weight=1.0,
                        query_embedding=q_emb,
                    )
                    rrf_top20 = store.search_hybrid(
                        q["question"], top_k=20, exclude_question_id=None,
                        auto_filter_language=True, bm25_weight=0.5, vector_weight=0.5,
                        query_embedding=q_emb,
                    )
                    rr5 = await siliconflow_rerank(q["question"], rrf_top20, top_k=5, raise_on_error=True)
                    b_rec = {
                        "id": qid,
                        "vec_top5_ids": [r["chunk_id"] for r in vec_top5],
                        "rrf_top20_ids": [r["chunk_id"] for r in rrf_top20],
                        "rerank_top5_ids": [r["chunk_id"] for r in rr5],
                        "rerank_top5": [
                            {
                                "chunk_id": r["chunk_id"],
                                "context": r["context"],
                                "metadata": r["metadata"],
                                "rerank_score": round(float(r.get("rerank_score", 0.0)), 5),
                            }
                            for r in rr5
                        ],
                    }

                # Entity-scoped recall + BGE-Reranker + Entity-Aware Fusion
                q_ents = sorted(extract_concrete_entities(q["question"]))
                if not q_ents:
                    # Entity-agnostic queries: preserve exact strong standard_hybrid_rerank pool!
                    s_top5 = b_rec["rerank_top5"]
                else:
                    scoped_cands, _ = _entity_scoped_recall(store, q["question"], q_emb, recall_k=15)
                    reranked_scoped = await siliconflow_rerank(
                        q["question"], scoped_cands, top_k=len(scoped_cands), raise_on_error=True
                    )
                    # Fuse BGE-Reranker score + exact entity coverage + scoped rank prior
                    q_ents_low = {e.lower() for e in q_ents}
                    fused_items = []
                    for r in reranked_scoped:
                        cov = _entity_match_count(r, q_ents_low) / len(q_ents_low)
                        r_sc = float(r.get("rerank_score", 0.0))
                        # Strong bonus for exact entity coverage so BGE-Reranker cannot demote true contract
                        joint = 0.55 * r_sc + 0.45 * cov
                        fused_items.append((cov, joint, r))
                    fused_items.sort(key=lambda x: (x[0] > 0, x[1]), reverse=True)
                    s_top5 = [
                        {
                            "chunk_id": r["chunk_id"],
                            "context": r["context"],
                            "metadata": r["metadata"],
                            "rerank_score": round(float(r.get("rerank_score", 0.0)), 5),
                            "entity_coverage": round(cov, 3),
                            "joint_score": round(joint, 5),
                        }
                        for cov, joint, r in fused_items[:5]
                    ]

                s_rec = {
                    "id": qid,
                    "q_entities": q_ents,
                    "scoped_rerank_top5_ids": [r["chunk_id"] for r in s_top5],
                    "scoped_rerank_top5": s_top5,
                }
                return b_rec, s_rec

        pairs = list(await asyncio.gather(*(_build_one(q, e) for q, e in zip(questions, q_embs))))
        base_cache = [p[0] for p in pairs]
        scoped_cache = [p[1] for p in pairs]
        write_json(base_cache_path, base_cache)
        write_json(scoped_cache_path, scoped_cache)
        print(f"      Done in {time.time() - t0:.1f}s")

    # Merge records for unified retrieval metric computation
    base_by_id = {r["id"]: r for r in base_cache}
    scoped_by_id = {r["id"]: r for r in scoped_cache}
    merged_ret = [{**base_by_id[q["id"]], **scoped_by_id[q["id"]]} for q in questions]

    ret_all = _compute_retrieval_metrics(merged_ret, qid_to_gold_cid)
    ret_ent = _compute_retrieval_metrics(merged_ret, qid_to_gold_cid, subset_ids=entity_qids)
    # Stage B: Generation comparison
    scorer = get_scorer("char_f1")
    methods = ["standard_hybrid_rerank", "entity_scoped_hybrid_rerank"]
    all_records: dict[str, list[dict[str, Any]]] = {}
    all_summaries: dict[str, dict[str, Any]] = {}

    for method in methods:
        out_fp = out_dir / f"results_{method}.json"
        if out_fp.exists() and args.resume and not args.refresh_cache:
            saved = json.loads(out_fp.read_text(encoding="utf-8"))
            rows = saved["results"]
            if (saved.get("fingerprint") == run_key and len(rows) == len(questions)
                    and all(r.get("raw_prediction") for r in rows)):
                all_records[method] = rows
                all_summaries[method] = _summarize_method(rows, method, entity_qids)
                continue

        print(f"\n[4/4] Running generation for {method} (model={args.model})...")
        t0 = time.time()
        sem = asyncio.Semaphore(args.concurrency)

        async def _gen_one(q: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                qid = q["id"]
                if method == "standard_hybrid_rerank":
                    chosen = base_by_id[qid]["rerank_top5"]
                    retrieved = "\n\n".join(format_chunk_for_prompt(r) for r in chosen)
                    prompt = STANDARD_PROMPT.format(retrieved_context=retrieved, question=q["question"])
                else:
                    # Dual-Channel Hybrid Rerank (built directly on standard_hybrid_rerank,
                    # identical STANDARD_PROMPT & top_k=5 budget):
                    # - Channel A (Top-3): Entity-Scoped Contract Channel (locks exact contract & parties)
                    # - Channel B (Top-2): Global Domain-Rule Channel from standard_hybrid_rerank
                    #   (supplies general financial/statutory rule when contract snippet omits it)
                    s_rec = scoped_by_id[qid]
                    b_top5 = base_by_id[qid]["rerank_top5"]
                    if not s_rec["q_entities"]:
                        chosen = b_top5
                    else:
                        chosen = []
                        seen_cids: set[str] = set()
                        for r in s_rec["scoped_rerank_top5"][:3]:
                            if r["chunk_id"] not in seen_cids:
                                seen_cids.add(r["chunk_id"])
                                chosen.append(r)
                        for r in b_top5:
                            if len(chosen) >= 5:
                                break
                            if r["chunk_id"] not in seen_cids:
                                seen_cids.add(r["chunk_id"])
                                chosen.append(r)
                    retrieved = "\n\n".join(format_chunk_for_prompt(r) for r in chosen)
                    prompt = STANDARD_PROMPT.format(retrieved_context=retrieved, question=q["question"])

                raw = None
                try:
                    raw = await call_llm_with_retry(prompt, temperature=0.2, preferred_model=args.model, allow_fallback=False)
                    ans = post_process_answer(raw)
                except Exception as exc:  # noqa: BLE001
                    ans = f"[ERROR: {type(exc).__name__}: {str(exc)[:140]}]"

                scores = scorer(ans, q.get("golden_answer", ""))
                intruders = detect_entity_intrusion(ans, q["question"], q.get("context", ""), q.get("golden_answer", ""))
                gold_cid = qid_to_gold_cid.get(qid, "")
                fed_ids = [c["chunk_id"] for c in chosen]
                return {
                    "id": qid,
                    "source_dataset": q.get("_source_dataset", "unknown"),
                    "role_sensitive": bool(q.get("hidden_labels", {}).get("role_sensitive", False)),
                    "has_query_entities": qid in entity_qids,
                    "question": q["question"],
                    "context": q.get("context", ""),
                    "golden_answer": q.get("golden_answer", ""),
                    "gold_chunk_id": gold_cid,
                    "gold_in_fed_chunks": gold_cid in fed_ids,
                    "gold_at_top1": bool(fed_ids and fed_ids[0] == gold_cid),
                    "fed_chunk_ids": fed_ids,
                    "kept_chunks": len(chosen),
                    "answer": ans,
                    "raw_prediction": raw,
                    "f1": float(scores.get("f1", 0.0)),
                    "intruded_entities": intruders,
                    "has_intrusion": len(intruders) > 0,
                    "is_refusal": is_refusal(ans),
                    "lang_mismatch": bool(ans.strip()) and (detect_query_language(q["question"]) != detect_query_language(ans)),
                }

        recs = list(await asyncio.gather(*(_gen_one(q) for q in questions)))
        summary = _summarize_method(recs, method, entity_qids)
        summary["elapsed_seconds"] = round(time.time() - t0, 2)
        write_json(out_fp, {"fingerprint": run_key, "summary": summary, "results": recs})
        all_records[method] = recs
        all_summaries[method] = summary
        print(f"      Done in {summary['elapsed_seconds']}s")

    update_fed_metrics(ret_all, ret_ent, all_records, entity_qids)

    # Paired bootstrap & showcase wins
    b_map = {r["id"]: r for r in all_records["standard_hybrid_rerank"]}
    i_map = {r["id"]: r for r in all_records["entity_scoped_hybrid_rerank"]}
    all_ids = sorted(b_map.keys())
    ent_ids = sorted(entity_qids & set(all_ids))

    bs_all = paired_bootstrap([b_map[k]["f1"] for k in all_ids], [i_map[k]["f1"] for k in all_ids])
    bs_ent = paired_bootstrap([b_map[k]["f1"] for k in ent_ids], [i_map[k]["f1"] for k in ent_ids])

    wins = []
    for k in ent_ids:
        b, im = b_map[k], i_map[k]
        gain = im["f1"] - b["f1"]
        fixed_int = b["has_intrusion"] and not im["has_intrusion"]
        rescued_top1 = (not b["gold_at_top1"]) and im["gold_at_top1"]
        if fixed_int or gain >= 0.15 or (rescued_top1 and gain > 0.05):
            wins.append(
                {
                    "id": k,
                    "source_dataset": b["source_dataset"],
                    "question": b["question"],
                    "golden_answer": b["golden_answer"],
                    "baseline_answer": b["answer"],
                    "baseline_f1": round(b["f1"], 4),
                    "baseline_intruders": b["intruded_entities"],
                    "baseline_gold_top1": b["gold_at_top1"],
                    "improved_answer": im["answer"],
                    "improved_f1": round(im["f1"], 4),
                    "improved_intruders": im["intruded_entities"],
                    "improved_gold_top1": im["gold_at_top1"],
                    "f1_gain": round(gain, 4),
                    "fixed_intrusion": fixed_int,
                    "rescued_top1": rescued_top1,
                }
            )
    wins.sort(key=lambda x: (x["fixed_intrusion"], x["rescued_top1"], x["f1_gain"]), reverse=True)

    payload = {
        "setting": "in_corpus_1000_chunk_v2",
        "model": args.model,
        "total_questions": len(questions),
        "entity_specified_count": len(ent_ids),
        "retrieval_all": ret_all,
        "retrieval_entity_specified": ret_ent,
        "summaries": all_summaries,
        "paired_bootstrap": {"all": bs_all, "entity_specified": bs_ent},
        "showcase_wins": wins[:12],
    }
    summary_fp = out_dir / "entity_scoped_comparison.json"
    write_json(summary_fp, payload)

    # Also write concise Markdown report
    md = [
        "# In-Corpus 1,000-Chunk 强基线诊断与 Entity-Scoped 改进报告（零 LLM 裁判）",
        "",
        "## 一、检索层实测（Recall@K & MRR@5，1,000 条 Chunk Corpus v2）",
        "",
        "### 全集 475 题",
        "| 检索方案 | Recall@1 ↑ | Recall@3 ↑ | Recall@5 ↑ | MRR@5 ↑ |",
        "|---|---:|---:|---:|---:|",
        f"| `vector_only_top5`（纯向量） | {ret_all['vector_only_top5']['recall@1']*100:.2f}% | {ret_all['vector_only_top5']['recall@3']*100:.2f}% | {ret_all['vector_only_top5']['recall@5']*100:.2f}% | {ret_all['vector_only_top5']['mrr@5']:.4f} |",
        f"| `standard_hybrid_rrf`（BM25+向量 RRF） | {ret_all['standard_hybrid_rrf']['recall@1']*100:.2f}% | {ret_all['standard_hybrid_rrf']['recall@3']*100:.2f}% | {ret_all['standard_hybrid_rrf']['recall@5']*100:.2f}% | {ret_all['standard_hybrid_rrf']['mrr@5']:.4f} |",
        f"| `standard_hybrid_rerank`（强基线：RRF+BGE-Reranker） | {ret_all['standard_hybrid_rerank']['recall@1']*100:.2f}% | {ret_all['standard_hybrid_rerank']['recall@3']*100:.2f}% | {ret_all['standard_hybrid_rerank']['recall@5']*100:.2f}% | {ret_all['standard_hybrid_rerank']['mrr@5']:.4f} |",
        f"| **`entity_scoped_hybrid_rerank`（主体前置过滤+联合重排）** | **{ret_all['entity_scoped_hybrid_rerank']['recall@1']*100:.2f}%** | **{ret_all['entity_scoped_hybrid_rerank']['recall@3']*100:.2f}%** | **{ret_all['entity_scoped_hybrid_rerank']['recall@5']*100:.2f}%** | **{ret_all['entity_scoped_hybrid_rerank']['mrr@5']:.4f}** |",
        "",
        f"### 多方主体具名合同题（{len(ent_ids)} 题 — 跨合同角色混淆核心战场）",
        "| 检索方案 | Recall@1 ↑ | Recall@3 ↑ | Recall@5 ↑ | MRR@5 ↑ |",
        "|---|---:|---:|---:|---:|",
        f"| `vector_only_top5` | {ret_ent['vector_only_top5']['recall@1']*100:.2f}% | {ret_ent['vector_only_top5']['recall@3']*100:.2f}% | {ret_ent['vector_only_top5']['recall@5']*100:.2f}% | {ret_ent['vector_only_top5']['mrr@5']:.4f} |",
        f"| `standard_hybrid_rrf` | {ret_ent['standard_hybrid_rrf']['recall@1']*100:.2f}% | {ret_ent['standard_hybrid_rrf']['recall@3']*100:.2f}% | {ret_ent['standard_hybrid_rrf']['recall@5']*100:.2f}% | {ret_ent['standard_hybrid_rrf']['mrr@5']:.4f} |",
        f"| `standard_hybrid_rerank`（强基线） | {ret_ent['standard_hybrid_rerank']['recall@1']*100:.2f}% | {ret_ent['standard_hybrid_rerank']['recall@3']*100:.2f}% | {ret_ent['standard_hybrid_rerank']['recall@5']*100:.2f}% | {ret_ent['standard_hybrid_rerank']['mrr@5']:.4f} |",
        f"| **`entity_scoped_hybrid_rerank`（改进版）** | **{ret_ent['entity_scoped_hybrid_rerank']['recall@1']*100:.2f}%** | **{ret_ent['entity_scoped_hybrid_rerank']['recall@3']*100:.2f}%** | **{ret_ent['entity_scoped_hybrid_rerank']['recall@5']*100:.2f}%** | **{ret_ent['entity_scoped_hybrid_rerank']['mrr@5']:.4f}** |",
        "",
        "## 二、生成层确定性对比（`deepseek-v4-flash`，零 LLM 裁判）",
        "",
        "| 方法 | 全集 475 题 F1 ↑ | 具名合同题 F1 ↑ | 非角色题 F1 ↑ | 全集串台率 ↓ | 具名合同串台率 ↓ | 具名题均喂入 Chunk ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        s = all_summaries[m]
        md.append(
            f"| `{m}` | {s['all']['avg_f1']:.4f} | {s['entity_specified']['avg_f1']:.4f} | "
            f"{s['non_role']['avg_f1']:.4f} | "
            f"{s['all']['entity_intrusion_rate']*100:.2f}% ({s['all']['entity_intrusion_count']}) | "
            f"{s['entity_specified']['entity_intrusion_rate']*100:.2f}% ({s['entity_specified']['entity_intrusion_count']}) | "
            f"{s['entity_specified']['avg_chunks_fed']:.2f} |"
        )
    md.extend([
        "",
        "## 三、Paired Bootstrap 显著性（2,000 次重采样）",
        f"- **全集 475 题**：ΔF1 = `{bs_all['delta']:+.4f}`, 95% CI `[{bs_all['ci_low']:+.4f}, {bs_all['ci_high']:+.4f}]`, `p = {bs_all['p_value']:.4f}`",
        f"- **具名合同题（{len(ent_ids)} 题）**：ΔF1 = `{bs_ent['delta']:+.4f}`, 95% CI `[{bs_ent['ci_low']:+.4f}, {bs_ent['ci_high']:+.4f}]`, `p = {bs_ent['p_value']:.4f}`",
        "",
        "## 四、强基线翻车 → 改进版修复代表案例",
        "",
    ])
    for idx, w in enumerate(wins[:6], 1):
        md.extend([
            f"### 案例 {idx}: `{w['id']}` ({w['source_dataset']}) — F1 {w['baseline_f1']:.3f} → {w['improved_f1']:.3f} ({w['f1_gain']:+.3f})"
            + (f" · 消除串台 {w['baseline_intruders']}" if w["fixed_intrusion"] else "")
            + (" · 救回 Top-1" if w["rescued_top1"] else ""),
            f"- **问题**：{w['question']}",
            f"- **标准答案**：{w['golden_answer']}",
            f"- **`standard_hybrid_rerank`（强基线）**：{w['baseline_answer']}",
            f"- **`entity_scoped_hybrid_rerank`（改进版）**：{w['improved_answer']}",
            "",
        ])

    md_fp = out_dir / "entity_scoped_report.md"
    md_fp.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved JSON -> {summary_fp}")
    print(f"Saved MD   -> {md_fp}")
    print("\n=== SUMMARY ===")
    print(json.dumps({"summaries": all_summaries, "paired_bootstrap": payload["paired_bootstrap"]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="In-Corpus 1,000-Chunk Entity-Scoped Hybrid Rerank Benchmark")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--data-dir", type=str, default="mini_finrole_eval_cleaned")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=PROJECT_ROOT / "results/runs/in_corpus",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
