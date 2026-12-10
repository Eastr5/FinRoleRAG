"""Step 15: retrieval-architecture comparison on all pilot question sets (G + V + M).

Variants (same embeddings, BM25, reranker):
  A_base      RRF top-20 -> rerank -> top-5
  B_k10       RRF top-20 -> rerank -> top-10
  C_doccap    RRF top-20 -> rerank -> top-5 with at most 2 chunks per filing
  D_scope     parse company + disclosure date / month window from the question, restrict candidates, then as A
  E_scope_cov D's scope; rerank all scoped candidates, take the best chunk of every filing first, then fill, max 8
  F_dual      dual channel: 3 from the scoped channel + 2 from the global channel (A), deduplicated, total 5
  G_dual_cov  E's coverage list capped at 6 + 2 from the global channel, total <= 8
  H_party_cov restrict by borrower; balance filings for cross-filing questions, keep paragraph rank for one filing
  I_party_dual adds up to 2 global hits for cross-filing comparisons, or prior issuer evidence for a dated background question

Stage 1 (default): retrieval only -> per-hop recall and full-chain recall by question type.
With --bm25, both retrieval stages keep local lexical order, with a separate run directory.
Stage 2 (--answer N): answer with the reader (reasoning on by default) N times per variant, score as s9.

Usage: python -X utf8 s15_arch_compare.py <work_dir> <repo_root> [model] [--answer N] [--variants A_base,D_scope]
Env: QSETS=questions_agg.json limits the question files; retrieval is computed only for questions missing from
     the cache, and new retrieval/answer artifacts are written under work/runs/ (separate from the frozen runs).
"""
from __future__ import annotations

import argparse
import asyncio
import collections as C
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finrolerag.config.llm import get_embedding_config, get_llm_config, get_model_extra_params, get_rerank_config
from finrolerag.config.paths import load_env
from finrolerag.eval.semantic import get_embeddings_batch
from finrolerag.query.filing_index import SimpleHybridIndex, cached_embeddings
from finrolerag.query.reranker import _call_siliconflow_rerank_sync
from finrolerag.tracking.cache import code_fingerprint, fingerprint, public_model, write_json

import guarantee_scoring as scoring
from guarantee_names import normalized
from guarantee_questions import load_set
from guarantee_scope import BACKGROUND_FIELD, CROSS_FILING, background_query, company_aliases, parse_scope, rule_borrowers, select_evidence
from guarantee_subjects import extract_subjects, extractor_key, grounded_borrowers

VARIANTS = ["A_base", "B_k10", "C_doccap", "D_scope", "E_scope_cov", "F_dual", "G_dual_cov", "H_party_cov", "I_party_dual"]


def load_questions(work):
    qs = []
    default = "guarantee_bench_v1.json"
    if not (work / default).exists():
        files = ["questions.json", "questions_v2.json", "questions_v3.json", "questions_b2.json",
                 "questions_agg.json", "questions_b3.json"]
        default = ",".join(f for f in files if (work / f).exists())
    files = os.environ.get("QSETS", default)
    if not files:
        raise FileNotFoundError(f"No guarantee question sets in {work}")
    for f in map(str.strip, files.split(",")):
        for q in load_set(work, f):
            if not q.get("exclude_reason"):
                q.setdefault("set", f)
                qs.append(q)
    return qs


def rerank(query, idx, texts, top_n):
    if not idx:
        return []
    out = []
    for s in range(0, len(idx), 60):                      # reranker request size limit
        part = idx[s:s + 60]
        res = _call_siliconflow_rerank_sync(query, [texts[i][:1000] for i in part], top_n=len(part))
        out += [(part[int(r["index"])], float(r.get("relevance_score", 0.0))) for r in res]
    return sorted(out, key=lambda x: -x[1])[:top_n]


def lexical_order(query, idx, texts, top_n):
    return [(i, 0.0) for i in idx[:top_n]]  # search_rrf already sorted the BM25 candidates


def merge(first, second, total):
    out = list(first)
    for i in second:
        if len(out) >= total:
            break
        if i not in out:
            out.append(i)
    return out


def party_evidence(text, qv, index, chunks, texts, scope, borrowers, scoped_rank, across, rank):
    if not scope:
        return []
    if not borrowers:
        return select_evidence(scoped_rank, chunks, 8, across)
    ranked = scoped_rank
    mentions = {normalized(party): set() for party in borrowers}
    for i in scope:
        body = normalized(chunks[i]["text"])
        for party, indices in mentions.items():
            if party in body:
                indices.add(i)
    if all(mentions.values()):
        matching = set.union(*mentions.values())
        if across:
            candidates = [i for i in scope if i in matching]
        else:
            # Adjacent paragraphs in the same filing may use a pronoun or omit the borrower altogether.
            docs = {chunks[i]["doc_id"] for i in matching}
            candidates = [i for i in scope if chunks[i]["doc_id"] in docs]
        if candidates != scope:
            hits = index.search_rrf(text, qv, top_k=40, candidate_indices=candidates)
            ranked = rank(text, [i for i, _ in hits], texts, 40)
    return select_evidence(ranked, chunks, 8, across)


def retrieve(q, qv, index, chunks, texts, companies, aliases, filing_aliases=None, rank=None, borrowers=None):
    rank = rank or rerank
    rrf = [i for i, _ in index.search_rrf(q["question"], qv, top_k=20)]
    rr = rank(q["question"], rrf, texts, 20)
    out = {"A_base": [i for i, _ in rr[:5]], "B_k10": [i for i, _ in rr[:10]]}
    cap, per = [], C.Counter()
    for i, _ in rr:
        if per[chunks[i]["doc_id"]] < 2:
            cap.append(i); per[chunks[i]["doc_id"]] += 1
        if len(cap) == 5:
            break
    out["C_doccap"] = cap
    if borrowers is None:
        borrowers = rule_borrowers(q["question"], aliases)
    code, dates = parse_scope(q, chunks, companies, aliases, borrowers)
    scope = [i for i, c in enumerate(chunks) if (code is None or c["code"] == code) and (dates is None or c["date"] in dates)]
    if code is None:
        for v in ("D_scope", "E_scope_cov", "F_dual", "G_dual_cov", "H_party_cov", "I_party_dual"):
            out[v] = out["A_base"]
        return out, {"code": None, "n_filings": None, "borrowers": borrowers}
    srrf = [i for i, _ in index.search_rrf(q["question"], qv, top_k=40, candidate_indices=scope)]
    srr = rank(q["question"], srrf, texts, 40)
    out["D_scope"] = [i for i, _ in srr[:5]]
    cov = select_evidence(srr, chunks, 8, across_filings=True)
    out["E_scope_cov"] = cov
    out["F_dual"] = merge(out["D_scope"][:3], out["A_base"], 5)
    out["G_dual_cov"] = merge(cov[:6], out["A_base"], len(cov[:6]) + 2)
    text = q["question"]
    across = bool(CROSS_FILING.search(text))
    h = party_evidence(text, qv, index, chunks, texts, scope, borrowers, srr, across, rank)
    filings = {chunks[i]["doc_id"] for i in scope}
    supplement = out["A_base"] if across else []
    if dates and len(dates) == 1 and BACKGROUND_FIELD.search(text):
        anchor = next(iter(dates))
        prior = [i for i, c in enumerate(chunks) if c["code"] == code and c["date"] < anchor]
        if prior:
            expanded = background_query(text, chunks[scope[0]]["company"], filings, filing_aliases or {})
            hits = index.search_rrf(expanded, qv, top_k=20, candidate_indices=prior)
            supplement = [i for i, _ in rank(expanded, [i for i, _ in hits], texts, 2)]
    out["H_party_cov"] = h
    # Keep both remaining H paragraphs if supplementation cannot fill the two slots.
    out["I_party_dual"] = merge(merge(h[:6], supplement, len(h[:6]) + 2), h[6:], 8)
    return out, {"code": code, "n_filings": len(filings), "borrowers": borrowers,
                 "dates": sorted(dates) if dates is not None else None}


def hop_hits(q, ids):
    return [bool(set(ids).intersection(h["gold_chunks"])) for h in q["hops"]]


def group(q):
    if q["qid"].startswith("M"):
        return "多方结构(M)"
    return q["type"]


async def answer_all(qs, retrieved, by_id, reps, variants, model, cache_path, reader_key):
    from finrolerag.llm.client import call_llm_with_retry
    sem = asyncio.Semaphore(int(os.environ.get("SEM", "4")))

    done, failed = [0], [0]
    # resume cache: one line per finished call, keyed by prompt hash + repetition, so an interrupted run
    # loses nothing and a changed prompt (different retrieval or library) is never served from cache
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["key"]] = rec["raw"]

    async def ask(p, r, cache_f):
        key = fingerprint(reader_key, p, r)
        if key in cache:
            return cache[key]
        async with sem:
            try:
                out = await call_llm_with_retry(p, temperature=0.0, preferred_model=model, allow_fallback=False)
            except Exception as exc:  # noqa: BLE001  not cached, so a rerun retries it
                failed[0] += 1
                print(f"[failed] {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                return ""
        cache_f.write(json.dumps({"key": key, "raw": out}, ensure_ascii=False) + "\n")
        cache_f.flush()
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"[progress] {done[0]} new calls ({len(jobs)} total, {len(cache)} cached at start)", flush=True)
        return out
    jobs = []
    for q in qs:
        for v in variants:
            ctx = scoring.fmt([by_id[i] for i in retrieved[q["qid"]][v]])
            p = scoring.PROMPT_CTX.replace("{context}", ctx).replace("{question}", q["question"])
            jobs += [(q, v, r, p) for r in range(reps)]
    prompts = list(dict.fromkeys((p, r) for _, _, r, p in jobs))
    with cache_path.open("a", encoding="utf-8") as cache_f:
        raws = await asyncio.gather(*(ask(p, r, cache_f) for p, r in prompts))
    if failed[0]:
        raise RuntimeError(f"{failed[0]} reader calls failed; successful responses have been cached")
    recs = []
    responses = dict(zip(prompts, raws))
    for q, v, r, prompt in jobs:
        obj = scoring.parse_json(responses[prompt, r])
        rec = {"qid": q["qid"], "group": group(q), "variant": v, "rep": r, "answer": obj["answer"],
               "relations": obj["relations"], "input_hash": fingerprint(q["question"], retrieved[q["qid"]][v])}
        rec.update(scoring.score_answer(q, obj["answer"], obj["relations"]))
        recs.append(rec)
    return recs


def retrieve_questions(qs, chunks, alias_table, work, run, bm25=False, party_model=None, subject_archive=None):
    cache = run / "arch_retrieval.json"
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    retrieved, scopes, questions = (saved.get(k, {}) for k in ("retrieved", "scopes", "questions"))
    missing = [q for q in qs if questions.get(q["qid"]) != q["question"] or q["qid"] not in retrieved]
    if missing:
        texts = [c["text_with_header"] for c in chunks]
        companies = {c["company"]: c["code"] for c in chunks}
        aliases = company_aliases(alias_table)
        embs, vectors, rank = None, [None] * len(missing), lexical_order
        if not bm25:
            embs = cached_embeddings(texts, work / "emb_header_bge_m3.npy", "chunks", get_embeddings_batch)
            qv = np.asarray(get_embeddings_batch([q["question"] for q in missing]), dtype=np.float32)
            norms = np.linalg.norm(qv, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Missing query embeddings; retry the embedding service")
            vectors, rank = qv / norms, rerank
        index = SimpleHybridIndex(texts, embs)
        extracted = {}
        if subject_archive is not None:
            for q in missing:
                qid, text = q["qid"], q["question"]
                if subject_archive["questions"].get(qid) != text:
                    raise ValueError(f"Missing or changed question in subject predictions: {qid}")
                extracted[text] = grounded_borrowers(text, subject_archive["scopes"][qid]["borrowers"])
        elif party_model:
            extracted = asyncio.run(extract_subjects([q["question"] for q in missing], party_model, work / "runs"))
        for q, vector in zip(missing, vectors):
            hits, scope = retrieve(q, vector, index, chunks, texts, companies, aliases, alias_table.get("by_filing"),
                                   rank, extracted.get(q["question"]))
            qid = q["qid"]
            retrieved[qid] = {v: [chunks[i]["chunk_id"] for i in ids] for v, ids in hits.items()}
            scopes[qid], questions[qid] = scope, q["question"]
        write_json(cache, {"retrieved": retrieved, "scopes": scopes, "questions": questions})
    return retrieved, scopes


def retrieval_key(chunks, aliases, bm25=False, party_model=None, subject_archive=None):
    scripts = Path(__file__).resolve().parent
    package = scripts.parents[2] / "finrolerag"
    version = code_fingerprint(Path(__file__), package / "guarantees.py", scripts / "guarantee_scope.py", scripts / "guarantee_names.py",
                               package / "query/filing_index.py", package / "query/hybrid_store.py",
                               package / "query/reranker.py", package / "eval/semantic.py")
    if party_model:
        version = fingerprint(version, extractor_key(party_model), code_fingerprint(scripts / "guarantee_subjects.py"))
    if subject_archive is not None:
        version = fingerprint(version, subject_archive["questions"], subject_archive["scopes"],
                              code_fingerprint(scripts / "guarantee_subjects.py"))
    if bm25:
        return "bm25-" + fingerprint(chunks, aliases, version)
    return fingerprint(chunks, aliases, version, public_model(get_embedding_config()), public_model(get_rerank_config()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("model", nargs="?", default="deepseek-v4.1-flash")
    parser.add_argument("--answer", type=int, default=0)
    parser.add_argument("--bm25", action="store_true", help="use local BM25 in both retrieval stages")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--party-model", choices=("mistral-small-2603", "mistral-small-latest", "deepseek-v4-1-flash-1017"),
                        help="extract named guaranteed parties from each question with Mistral")
    source.add_argument("--party-predictions", type=Path, help="replay saved question-level predictions offline")
    parser.add_argument("--subject-output", type=Path, help="save question-level borrower predictions for offline review")
    parser.add_argument("--variants", type=lambda x: x.split(","), default=VARIANTS)
    args = parser.parse_args()
    load_env(args.repo / ".env")
    os.environ.setdefault("DEEPSEEK_THINKING", "enabled")
    qs = load_questions(args.work)
    chunks = json.loads((args.work / "chunks.json").read_text(encoding="utf-8"))
    alias_table = json.loads((args.work / "alias_table.json").read_text(encoding="utf-8"))
    archive = json.loads(args.party_predictions.read_text(encoding="utf-8")) if args.party_predictions else None
    run = args.work / "runs" / retrieval_key(chunks, alias_table, args.bm25, args.party_model, archive)
    retrieved, scopes = retrieve_questions(qs, chunks, alias_table, args.work, run, args.bm25, args.party_model, archive)
    print(f"Retrieval: {(run / 'arch_retrieval.json').resolve()}")
    if args.subject_output:
        metadata = ({"extractor": args.party_model, "extractor_fingerprint": extractor_key(args.party_model)}
                    if args.party_model else {"extractor": "rules"})
        if archive is not None:
            metadata = {k: archive[k] for k in ("extractor", "extractor_fingerprint") if k in archive}
        write_json(args.subject_output, {**metadata, "run": run.name, "questions": {q["qid"]: q["question"] for q in qs},
                   "scopes": {q["qid"]: {"borrowers": scopes[q["qid"]]["borrowers"]} for q in qs}})
    # ---- retrieval table ----
    print(f"questions {len(qs)}  scope parsed for {sum(scopes[q['qid']]['code'] is not None for q in qs)}")
    groups = sorted({group(q) for q in qs})
    print("整链找齐（题）| " + " | ".join(VARIANTS) + " | 平均段数")
    for g in groups + ["合计"]:
        sub = [q for q in qs if g == "合计" or group(q) == g]
        cells = [f"{sum(all(hop_hits(q, retrieved[q['qid']][v])) for q in sub)}/{len(sub)}" for v in VARIANTS]
        print(f"{g} | " + " | ".join(cells))
    sizes = {v: round(float(np.mean([len(retrieved[q["qid"]][v]) for q in qs])), 1) for v in VARIANTS}
    print("平均送入段数:", sizes)

    if args.answer:
        reader = fingerprint(public_model(get_llm_config(args.model)), get_model_extra_params(args.model), 0.0)
        out = run / f"arch_answers_{args.model}_{reader[:12]}.json"
        by_id = {c["chunk_id"]: c for c in chunks}
        recs = asyncio.run(answer_all(qs, retrieved, by_id, args.answer, args.variants, args.model,
                                      run / f"s15_cache_{args.model}.jsonl", reader))
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        print(f"Answers: {out.resolve()}")
        new_keys = {(x["qid"], x["variant"]) for x in recs}
        in_run = {q["qid"]: q for q in qs}
        keep = []
        for r in old:
            qid, variant = r["qid"], r["variant"]
            if (qid, variant) in new_keys:
                continue
            if qid in in_run:
                q = in_run[qid]
                if r["input_hash"] != fingerprint(q["question"], retrieved[qid][variant]):
                    continue
                r.pop("event_hit", None)
                r.pop("role", None)
                r.update(scoring.score_answer(q, r["answer"], r["relations"]))
            keep.append(r)
        write_json(out, keep + recs)
        allrec = [r for r in keep + recs if r["qid"] in in_run]
        vs = [v for v in VARIANTS if any(r["variant"] == v for r in allrec)]
        print("\n全对（题·次）| " + " | ".join(vs))
        for g in groups + ["合计"]:
            cells = []
            for v in vs:
                rs = [r for r in allrec if r["variant"] == v and (g == "合计" or r["group"] == g)]
                cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}")
            print(f"{g} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
