"""Step 15: retrieval-architecture comparison on all pilot question sets (G + V + M).

Variants (same embeddings, BM25, reranker):
  A_base      RRF top-20 -> rerank -> top-5
  B_k10       RRF top-20 -> rerank -> top-10
  C_doccap    RRF top-20 -> rerank -> top-5 with at most 2 chunks per filing
  D_scope     parse company + disclosure date / month window from the question, restrict candidates, then as A
  E_scope_cov D's scope; rerank all scoped candidates, take the best chunk of every filing first, then fill, max 8
  F_dual      dual channel: 3 from the scoped channel + 2 from the global channel (A), deduplicated, total 5
  G_dual_cov  E's coverage list capped at 6 + 2 from the global channel, total <= 8
  H_party_cov D's scope further restricted to chunks that mention the guaranteed party named in the question,
              best chunk of every filing first, max 8
  I_party_dual H capped at 6 + 2 from the global channel, total <= 8

Stage 1 (default): retrieval only -> per-hop recall and full-chain recall by question type.
Stage 2 (--answer N): answer with the reader (reasoning on by default) N times per variant, score as s9.

Usage: python -X utf8 s15_arch_compare.py <work_dir> <repo_root> [model] [--answer N] [--variants A_base,D_scope]
Env: QSETS=questions_agg.json limits the question files; retrieval is computed only for questions missing from
     the cache, and answers are merged into arch_answers_<model>.json by (qid, variant).
"""
from __future__ import annotations

import asyncio
import collections as C
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

WORK, REPO = Path(sys.argv[1]), Path(sys.argv[2])
MODEL = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "deepseek-v4.1-flash"
ANSWER = int(sys.argv[sys.argv.index("--answer") + 1]) if "--answer" in sys.argv else 0
ONLY = sys.argv[sys.argv.index("--variants") + 1].split(",") if "--variants" in sys.argv else None
os.environ.setdefault("DEEPSEEK_THINKING", "enabled")

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
from finrolerag.config.paths import load_env  # noqa: E402

load_env(REPO / ".env")
from finrolerag.eval.semantic import get_embeddings_batch  # noqa: E402
from finrolerag.query.filing_index import SimpleHybridIndex, cached_embeddings  # noqa: E402
from finrolerag.query.reranker import _call_siliconflow_rerank_sync  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], str(WORK), str(REPO), MODEL]
import s9_role_eval as S9  # noqa: E402  (prompt, parsing and scoring helpers)
sys.argv = _argv

VARIANTS = ["A_base", "B_k10", "C_doccap", "D_scope", "E_scope_cov", "F_dual", "G_dual_cov", "H_party_cov", "I_party_dual"]


def load_questions():
    qs = []
    files = os.environ.get("QSETS", "questions.json,questions_v2.json,questions_v3.json,questions_b2.json,questions_agg.json")
    for f in files.split(","):
        if not (WORK / f).exists():
            continue
        for q in json.loads((WORK / f).read_text(encoding="utf-8")):
            if not q.get("exclude_reason"):
                q["set"] = f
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


def parse_scope(q, chunks, companies):
    """company code + allowed disclosure dates parsed from the question text (None = no restriction)."""
    text = q["question"]
    code = next((c for name, c in sorted(companies.items(), key=lambda x: -len(x[0])) if name in text), None)
    if not code:
        return None, None
    dates = sorted({c["date"] for c in chunks if c["code"] == code})
    m = re.search(r"2024年(\d{1,2})月(?:至(\d{1,2})月)?(?!\d{0,2}日)", text)
    days = re.findall(r"2024年(\d{1,2})月(\d{1,2})日", text)
    if days:
        wanted = {f"2024-{int(a):02d}-{int(b):02d}" for a, b in days}
        hit = [d for d in dates if d in wanted]
        if hit:                                            # only treat as disclosure dates if such filings exist
            return code, set(hit)
    if m and not days:
        m1, m2 = int(m.group(1)), int(m.group(2) or m.group(1))
        return code, {d for d in dates if m1 <= int(d[5:7]) <= m2}
    return code, None


def merge(first, second, total):
    out = list(first)
    for i in second:
        if len(out) >= total:
            break
        if i not in out:
            out.append(i)
    return out


def party_of(question):
    m = re.search(r"为(.{2,40}?)(?:提供|新签|在[^，。]{2,30}的业务)", question)
    return re.sub(r"（上市公司本身）", "", m.group(1)) if m else None


def coverage(ranked, chunks, cap):
    first, seen = [], set()
    for i, _ in ranked:
        if chunks[i]["doc_id"] not in seen:
            first.append(i); seen.add(chunks[i]["doc_id"])
    out = first[:cap]
    for i, _ in ranked:
        if len(out) >= cap:
            break
        if i not in out:
            out.append(i)
    return out


def party_variants(q, qv, index, chunks, texts, scope, base):
    party = party_of(q["question"])
    norm = lambda t: re.sub(r"\s+", "", t)
    pscope = [i for i in scope if party and norm(party) in norm(chunks[i]["text"])] if party else []
    if not pscope:
        return None
    prrf = [i for i, _ in index.search_rrf(q["question"], qv, top_k=40, candidate_indices=pscope)]
    prr = rerank(q["question"], prrf, texts, 40)
    h = coverage(prr, chunks, 8)
    return h, merge(h[:6], base, len(h[:6]) + 2)


def retrieve(q, qv, index, chunks, texts, companies):
    rrf = [i for i, _ in index.search_rrf(q["question"], qv, top_k=20)]
    rr = rerank(q["question"], rrf, texts, 20)
    out = {"A_base": [i for i, _ in rr[:5]], "B_k10": [i for i, _ in rr[:10]]}
    cap, per = [], C.Counter()
    for i, _ in rr:
        if per[chunks[i]["doc_id"]] < 2:
            cap.append(i); per[chunks[i]["doc_id"]] += 1
        if len(cap) == 5:
            break
    out["C_doccap"] = cap
    code, dates = parse_scope(q, chunks, companies)
    scope = [i for i, c in enumerate(chunks) if (code is None or c["code"] == code) and (dates is None or c["date"] in dates)]
    if code is None:
        for v in ("D_scope", "E_scope_cov", "F_dual", "G_dual_cov", "H_party_cov", "I_party_dual"):
            out[v] = out["A_base"]
        return out, {"code": None, "n_filings": None}
    srrf = [i for i, _ in index.search_rrf(q["question"], qv, top_k=40, candidate_indices=scope)]
    srr = rerank(q["question"], srrf, texts, 40)
    out["D_scope"] = [i for i, _ in srr[:5]]
    first, seen = [], set()
    for i, _ in srr:                                       # best chunk of every filing first
        if chunks[i]["doc_id"] not in seen:
            first.append(i); seen.add(chunks[i]["doc_id"])
    cov = first[:8]
    for i, _ in srr:
        if len(cov) >= 8:
            break
        if i not in cov:
            cov.append(i)
    out["E_scope_cov"] = cov
    out["F_dual"] = merge(out["D_scope"][:3], out["A_base"], 5)
    out["G_dual_cov"] = merge(cov[:6], out["A_base"], len(cov[:6]) + 2)
    pv = party_variants(q, qv, index, chunks, texts, scope, out["A_base"])
    out["H_party_cov"], out["I_party_dual"] = pv if pv else (out["E_scope_cov"], out["G_dual_cov"])
    return out, {"code": code, "n_filings": len({chunks[i]["doc_id"] for i in scope}),
                 "dates": sorted(dates) if dates else None}


CHUNK_IDS = None


def hop_hits(q, ids):
    s = {CHUNK_IDS[i] for i in ids}
    return [bool(s & set(h["gold_chunks"])) for h in q["hops"]]


def group(q):
    if q["qid"].startswith("M"):
        return "多方结构(M)"
    return q["type"]


async def answer_all(qs, retrieved, chunks, reps):
    from finrolerag.llm.client import call_llm_with_retry
    sem = asyncio.Semaphore(int(os.environ.get("SEM", "4")))

    done, failed = [0], [0]
    # resume cache: one line per finished call, keyed by prompt hash + repetition, so an interrupted run
    # loses nothing and a changed prompt (different retrieval or library) is never served from cache
    cache_path = WORK / f"s15_cache_{MODEL}.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["key"]] = rec["raw"]
    cache_f = open(cache_path, "a", encoding="utf-8")

    async def ask(p, r):
        key = hashlib.sha1(p.encode("utf-8")).hexdigest() + f"|{r}"
        if key in cache:
            return cache[key]
        async with sem:
            try:
                out = await call_llm_with_retry(p, temperature=0.0, preferred_model=MODEL)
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
        for v in (ONLY or VARIANTS):
            ctx = S9.fmt([chunks[i] for i in retrieved[q["qid"]][v]])
            p = S9.PROMPT_CTX.replace("{context}", ctx).replace("{question}", q["question"])
            jobs += [(q, v, r, p) for r in range(reps)]
    raws = await asyncio.gather(*(ask(j[3], j[2]) for j in jobs))
    if failed[0]:
        print(f"[warn] {failed[0]} calls failed and were scored as empty answers; rerun to retry them", flush=True)
    recs = []
    for (q, v, r, _), raw in zip(jobs, raws):
        obj = S9.parse_json(raw)
        rec = {"qid": q["qid"], "group": group(q), "variant": v, "rep": r, "answer": obj["answer"],
               "relations": obj["relations"], "key_hit": S9.key_hit(obj["answer"], q["key_points"])}
        if q.get("gold_relations"):
            rec["role"] = S9.score_relations(q["gold_relations"], obj["relations"])
        rec["ok"] = rec["key_hit"][0] == rec["key_hit"][1] and (
            "role" not in rec or rec["role"]["field_correct"] == rec["role"]["field_total"])
        recs.append(rec)
    return recs


def add_party_variants(qs, retrieved, scopes, chunks, texts):
    """extend a cached retrieval file with H/I without recomputing A-E."""
    embs = cached_embeddings(texts, WORK / "emb_header_bge_m3.npy", "chunks", get_embeddings_batch)
    qv = np.asarray(get_embeddings_batch([q["question"] for q in qs]), dtype=np.float32)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True)
    index = SimpleHybridIndex(texts, embs)
    for q, v in zip(qs, qv):
        r, sc = retrieved[q["qid"]], scopes[q["qid"]]
        if sc["code"] is None:
            r["H_party_cov"] = r["I_party_dual"] = r["A_base"]
            continue
        dates = set(sc["dates"]) if sc.get("dates") else None
        scope = [i for i, c in enumerate(chunks) if c["code"] == sc["code"] and (dates is None or c["date"] in dates)]
        g = merge(r["E_scope_cov"][:6], r["A_base"], len(r["E_scope_cov"][:6]) + 2)
        pv = party_variants(q, v, index, chunks, texts, scope, r["A_base"])
        r["H_party_cov"], r["I_party_dual"] = pv if pv else (r["E_scope_cov"], g)


def main():
    qs = load_questions()
    chunks = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    texts = [c["text_with_header"] for c in chunks]
    global CHUNK_IDS
    CHUNK_IDS = [c["chunk_id"] for c in chunks]
    companies = {c["company"]: c["code"] for c in chunks}
    cache = WORK / "arch_retrieval.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        retrieved, scopes = saved["retrieved"], saved["scopes"]
        missing = [q for q in qs if q["qid"] not in retrieved]
        if missing:                                        # new questions: retrieve only those
            embs = cached_embeddings(texts, WORK / "emb_header_bge_m3.npy", "chunks", get_embeddings_batch)
            qv = np.asarray(get_embeddings_batch([q["question"] for q in missing]), dtype=np.float32)
            qv /= np.linalg.norm(qv, axis=1, keepdims=True)
            index = SimpleHybridIndex(texts, embs)
            for q, v in zip(missing, qv):
                retrieved[q["qid"]], scopes[q["qid"]] = retrieve(q, v, index, chunks, texts, companies)
            cache.write_text(json.dumps({"retrieved": retrieved, "scopes": scopes}, ensure_ascii=False), encoding="utf-8")
            print(f"retrieved {len(missing)} new questions", flush=True)
        if any("H_party_cov" not in r for r in retrieved.values()):
            add_party_variants(qs, retrieved, scopes, chunks, texts)
            cache.write_text(json.dumps({"retrieved": retrieved, "scopes": scopes}, ensure_ascii=False), encoding="utf-8")
        for r in retrieved.values():
            r["F_dual"] = merge(r["D_scope"][:3], r["A_base"], 5)
            r["G_dual_cov"] = merge(r["E_scope_cov"][:6], r["A_base"], len(r["E_scope_cov"][:6]) + 2)
    else:
        embs = cached_embeddings(texts, WORK / "emb_header_bge_m3.npy", "chunks", get_embeddings_batch)
        qv = np.asarray(get_embeddings_batch([q["question"] for q in qs]), dtype=np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        index = SimpleHybridIndex(texts, embs)
        retrieved, scopes = {}, {}
        for q, v in zip(qs, qv):
            retrieved[q["qid"]], scopes[q["qid"]] = retrieve(q, v, index, chunks, texts, companies)
        cache.write_text(json.dumps({"retrieved": retrieved, "scopes": scopes}, ensure_ascii=False), encoding="utf-8")

    # ---- retrieval table ----
    print(f"questions {len(qs)}  scope parsed for {sum(s['code'] is not None for s in scopes.values())}")
    groups = sorted({group(q) for q in qs})
    print("整链找齐（题）| " + " | ".join(VARIANTS) + " | 平均段数")
    for g in groups + ["合计"]:
        sub = [q for q in qs if g == "合计" or group(q) == g]
        cells = [f"{sum(all(hop_hits(q, retrieved[q['qid']][v])) for q in sub)}/{len(sub)}" for v in VARIANTS]
        print(f"{g} | " + " | ".join(cells))
    sizes = {v: round(float(np.mean([len(retrieved[q["qid"]][v]) for q in qs])), 1) for v in VARIANTS}
    print("平均送入段数:", sizes)

    if ANSWER:
        recs = asyncio.run(answer_all(qs, retrieved, chunks, ANSWER))
        out = WORK / f"arch_answers_{MODEL}.json"
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        new_keys = {(x["qid"], x["variant"]) for x in recs}
        keep = [r for r in old if (r["qid"], r["variant"]) not in new_keys]
        out.write_text(json.dumps(keep + recs, ensure_ascii=False, indent=1), encoding="utf-8")
        in_run = {q["qid"] for q in qs}                    # the table covers this run's questions only
        allrec = [r for r in keep + recs if r["qid"] in in_run]
        vs =[v for v in VARIANTS if any(r["variant"] == v for r in allrec)]
        print("\n全对（题·次）| " + " | ".join(vs))
        for g in groups + ["合计"]:
            cells = []
            for v in vs:
                rs = [r for r in allrec if r["variant"] == v and (g == "合计" or r["group"] == g)]
                cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}")
            print(f"{g} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
