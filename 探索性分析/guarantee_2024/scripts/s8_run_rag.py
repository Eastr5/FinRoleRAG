"""Step 8: run three conditions on the pilot questions.

closed_book : no context
baseline    : header-enriched chunks -> BM25 + bge-m3 RRF (top20) -> bge-reranker (top5) -> LLM
oracle      : all gold evidence chunks -> LLM

Usage: python -X utf8 s8_run_rag.py <work_dir> <repo_root> [model]
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

WORK, REPO = Path(sys.argv[1]), Path(sys.argv[2])
MODEL = sys.argv[3] if len(sys.argv) > 3 else "deepseek-v4-flash"
QFILE = os.environ.get("QFILE", "questions.json")   # e.g. questions_v2.json
TAG = os.environ.get("TAG", "")                       # suffix for output files, e.g. _v2
sys.path.insert(0, str(REPO))

from finrolerag.config.paths import load_env  # noqa: E402

load_env(REPO / ".env")
from finrolerag.llm.client import call_llm_with_retry  # noqa: E402
from finrolerag.eval.semantic import get_embeddings_batch  # noqa: E402
from finrolerag.query.filing_index import SimpleHybridIndex, cached_embeddings  # noqa: E402
from finrolerag.query.reranker import _call_siliconflow_rerank_sync  # noqa: E402


def rerank_candidates(query, indices, texts, top_n):
    res = _call_siliconflow_rerank_sync(query, [texts[i][:1000] for i in indices], top_n=min(top_n, len(indices)))
    return [(indices[int(r["index"])], float(r.get("relevance_score", 0.0))) for r in res]

PROMPT_CTX = """你是上市公司担保业务的分析助手。只根据下面给出的公告段落回答问题。
要求：回答完整但简洁（不超过120字）；涉及担保方、被担保方、债权人等角色时要写清楚谁对谁；涉及金额和日期时照原文写；
如果段落中找不到答案，回答“材料不足”。

公告段落：
{context}

问题：{question}
回答："""

PROMPT_CLOSED = """你是上市公司担保业务的分析助手。请直接回答下面的问题（不超过120字）。如果不知道，回答“不知道”。

问题：{question}
回答："""


def fmt(chunks):
    return "\n\n".join(f"[{i+1}] {c['text_with_header']}" for i, c in enumerate(chunks))


def score(answer: str, key_points) -> tuple[int, int]:
    hit = sum(any(re.search(p, answer) for p in kp) for kp in key_points)
    return hit, len(key_points)


async def main():
    qs = json.loads((WORK / QFILE).read_text(encoding="utf-8"))
    chunks = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    by_id = {c["chunk_id"]: c for c in chunks}
    texts = [c["text_with_header"] for c in chunks]

    embs = cached_embeddings(texts, WORK / "emb_header_bge_m3.npy", "chunks", get_embeddings_batch)
    qv = np.asarray(get_embeddings_batch([q["question"] for q in qs]), dtype=np.float32)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True)
    index = SimpleHybridIndex(texts, embs)

    retrieved = {}
    for q, v in zip(qs, qv):
        cand = [i for i, _ in index.search_rrf(q["question"], v, top_k=20)]
        top = [i for i, _ in rerank_candidates(q["question"], cand, texts, top_n=5)]
        retrieved[q["qid"]] = {"rrf20": [chunks[i]["chunk_id"] for i in cand],
                               "top5": [chunks[i]["chunk_id"] for i in top]}

    sem = asyncio.Semaphore(8)

    async def ask(prompt):
        async with sem:
            return (await call_llm_with_retry(prompt, temperature=0.0, preferred_model=MODEL)).strip()

    jobs = {}
    for q in qs:
        gold_ids = list(dict.fromkeys(g for h in q["hops"] for g in h["gold_chunks"]))
        jobs[(q["qid"], "closed_book")] = PROMPT_CLOSED.format(question=q["question"])
        jobs[(q["qid"], "baseline")] = PROMPT_CTX.format(
            context=fmt([by_id[c] for c in retrieved[q["qid"]]["top5"]]), question=q["question"])
        jobs[(q["qid"], "oracle")] = PROMPT_CTX.format(
            context=fmt([by_id[c] for c in gold_ids]), question=q["question"])
    keys = list(jobs)
    answers = dict(zip(keys, await asyncio.gather(*(ask(jobs[k]) for k in keys))))

    out = []
    for q in qs:
        top5 = retrieved[q["qid"]]["top5"]
        hop_hit = [any(g in top5 for g in h["gold_chunks"]) for h in q["hops"]]
        rec = {"qid": q["qid"], "type": q["type"], "question": q["question"], "gold": q["answer"],
               "baseline_top5": top5, "baseline_hop_hit": hop_hit,
               "rrf20_hop_hit": [any(g in retrieved[q["qid"]]["rrf20"] for g in h["gold_chunks"]) for h in q["hops"]]}
        for cond in ["closed_book", "baseline", "oracle"]:
            a = answers[(q["qid"], cond)]
            role_err = any(re.search(p, a) for p in q.get("role_errors", []))
            rec[cond] = {"answer": a, "key_hit": score(a, q["key_points"]), "role_error": role_err}
        out.append(rec)
    (WORK / f"run_{MODEL}{TAG}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"model={MODEL}")
    for cond in ["closed_book", "baseline", "oracle"]:
        full = sum(r[cond]["key_hit"][0] == r[cond]["key_hit"][1] for r in out)
        pts = sum(r[cond]["key_hit"][0] for r in out), sum(r[cond]["key_hit"][1] for r in out)
        rerr = sum(r[cond]["role_error"] for r in out)
        print(f"{cond:12s} 全部要点命中 {full}/{len(out)}  要点 {pts[0]}/{pts[1]}  规则检出角色错误 {rerr}")
    hops = [h for r in out for h in r["baseline_hop_hit"]]
    print(f"baseline 每跳召回(top5) {sum(hops)}/{len(hops)}  整链 {sum(all(r['baseline_hop_hit']) for r in out)}/{len(out)}")
    hops20 = [h for r in out for h in r["rrf20_hop_hit"]]
    print(f"RRF top20 每跳召回 {sum(hops20)}/{len(hops20)}")


asyncio.run(main())
