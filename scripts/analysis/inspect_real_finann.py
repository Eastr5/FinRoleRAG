#!/usr/bin/env python3
"""Audit RealFinAnn-RAG 3-way evaluation results and extract verified showcase cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT_DIR = Path("results/phase6_real_finann")
BENCH_DIR = Path("data/real_finann_bench")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT_DIR)
    run_dir = parser.parse_args().run_dir
    ev = json.loads((run_dir / "field_eval.json").read_text(encoding="utf-8"))
    r_std = {r["id"]: r for r in json.loads((run_dir / "results_standard_hybrid_rerank.json").read_text(encoding="utf-8"))}
    r_enr = {r["id"]: r for r in json.loads((run_dir / "results_header_enriched_hybrid_rerank.json").read_text(encoding="utf-8"))}
    r_dual = {r["id"]: r for r in json.loads((run_dir / "results_doc_scoped_dual_channel_rerank.json").read_text(encoding="utf-8"))}
    chunks = {c["chunk_id"]: c for c in json.loads((BENCH_DIR / "chunks.json").read_text(encoding="utf-8"))["chunks"]}

    methods = [
        "standard_hybrid_rerank",
        "header_enriched_hybrid_rerank",
        "doc_scoped_dual_channel_rerank",
    ]

    print("=== Sub-category breakdown ===")
    for cat in ["all_150", "role_125", "pledge_forward_60", "pledge_reverse_30", "freeze_35", "repurchase_control_25"]:
        print(f"-- {cat} --")
        for m in methods:
            s = ev["summary"][m][cat]
            re_acc = f"{s['role_entity_acc']*100:5.1f}%" if s["role_entity_acc"] is not None else "  N/A "
            print(
                f"  {m:32s}: DocR1={s['doc_recall_at_1']*100:5.1f}% EvR1={s['ev_recall_at_1']*100:5.1f}% "
                f"EvR5={s['ev_recall_at_5']*100:5.1f}% MRR={s['ev_mrr_at_5']:.3f} | "
                f"Role={re_acc} Num={s['numeric_acc']*100:5.1f}% Intr={s['intrusion_rate']*100:4.1f}%"
            )

    print("\n=== Audit dual-channel flagged intrusions ===")
    c = 0
    for item in ev["per_question"]["doc_scoped_dual_channel_rerank"]:
        if item["intruded"]:
            qid = item["id"]
            print(f"  {qid} | intrusions={item['intrusions']}")
            print(f"    Q   : {r_dual[qid]['question']}")
            print(f"    Pred: {r_dual[qid]['prediction']}")
            print(f"    Gold: {r_dual[qid]['answer']}")
            c += 1
            if c >= 8:
                break

    print("\n=== Audit 8 dual-channel numeric misses (where EvR1==1) ===")
    c = 0
    for item in ev["per_question"]["doc_scoped_dual_channel_rerank"]:
        if item["ev_r1"] == 1 and not item["numeric_hit"]:
            qid = item["id"]
            print(f"  {qid} | Gold: {r_dual[qid]['answer']}")
            print(f"    Pred: {r_dual[qid]['prediction']}")
            c += 1
            if c >= 8:
                break

    print("\n=== High-Contrast Real A-Share Showcase Cases ===")
    ev_std = {x["id"]: x for x in ev["per_question"]["standard_hybrid_rerank"]}
    ev_enr = {x["id"]: x for x in ev["per_question"]["header_enriched_hybrid_rerank"]}
    ev_dual = {x["id"]: x for x in ev["per_question"]["doc_scoped_dual_channel_rerank"]}

    cands = []
    for qid in r_std:
        s0, s1, s2 = ev_std[qid], ev_enr[qid], ev_dual[qid]
        if s2["role_entity_hit"] is not False and (
            s0["role_entity_hit"] is False
            or s0["refused"]
            or (s0["doc_r1"] == 0 and s1["doc_r1"] == 0 and s2["doc_r1"] == 1 and s2["numeric_hit"])
            or (s0["doc_r1"] == 0 and not s0["numeric_hit"] and s2["numeric_hit"] and qid.startswith("realfinann_repurchase"))
        ):
            cands.append(qid)
    print(f"Total high-contrast candidates: {len(cands)} -> {cands}")

    for qid in cands[:12]:
        q0, q1, q2 = r_std[qid], r_enr[qid], r_dual[qid]
        s0, s1, s2 = ev_std[qid], ev_enr[qid], ev_dual[qid]
        print(f"\n==================== {qid} ({q0['category']}) ====================")
        print("Q   :", q0["question"])
        print("Gold:", q0["answer"])
        print(f"DocR1: std={s0['doc_r1']} enr={s1['doc_r1']} dual={s2['doc_r1']} | Role: std={s0['role_entity_hit']} enr={s1['role_entity_hit']} dual={s2['role_entity_hit']} | Num: std={s0['numeric_hit']} enr={s1['numeric_hit']} dual={s2['numeric_hit']}")
        print("-- Baseline Top-3 Chunks --")
        for rk, h in enumerate(q0["retrieved"][:3], 1):
            c = chunks[h["chunk_id"]]
            m = c["metadata"]
            txt = c["text"][:130].replace("\n", " ")
            print(f"  #{rk} [{m['company_short']} {m['announce_date']} {m['event_category']} p{m['chunk_index']+1}/{m['total_chunks']}] {txt}")
        print("  Std Pred:", q0["prediction"])
        h1 = q1["retrieved"][0]
        m1 = chunks[h1["chunk_id"]]["metadata"]
        print(f"-- Ablation (Header Enriched) #1 [{m1['company_short']} {m1['announce_date']} p{m1['chunk_index']+1}/{m1['total_chunks']}] --")
        print("  Enr Pred:", q1["prediction"])
        print("-- Dual-Channel Top-3 Chunks --")
        for rk, h in enumerate(q2["retrieved"][:3], 1):
            c = chunks[h["chunk_id"]]
            m = c["metadata"]
            txt = c["text"][:130].replace("\n", " ")
            print(f"  #{rk} ({h['channel']}) [{m['company_short']} {m['announce_date']} {m['event_category']} p{m['chunk_index']+1}/{m['total_chunks']}] {txt}")
        print("  Dual Pred:", q2["prediction"])


if __name__ == "__main__":
    main()
