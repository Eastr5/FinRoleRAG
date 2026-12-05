"""Multi-Metric Zero-LLM-Judge Scorer for In-Corpus 1,000-Chunk Benchmark.

Re-scores saved answers from `standard_hybrid_rerank` vs `entity_scoped_hybrid_rerank`
without re-running generation, using industry-standard deterministic + semantic metrics:
1. Retrieval layer: Recall@1 / @3 / @5, MRR@5
2. Entity-F1 & Entity Exact Match (concrete company/bank entity accuracy — fixes Char-F1 blindness)
3. Polarity Match (Yes/No & right/obligation affirmative vs negative consistency)
4. BGE-M3 Semantic Similarity (cosine similarity via SiliconFlow BAAI/bge-m3, no LLM judge)
5. Cross-Contract Entity Intrusion Rate & Refusal Rate
6. Char-F1 (retained strictly as reference to contrast why surface overlap misleads)

Usage:
    python scripts/analysis/score_in_corpus_multimetric.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.eval.fed_retrieval import update_fed_metrics
from finrolerag.tracking.cache import write_json
from finrolerag.config.paths import load_env
from finrolerag.eval.semantic import get_embeddings_batch
from scripts.analysis.deterministic_eval import (
    detect_entity_intrusion,
    extract_concrete_entities,
    paired_bootstrap,
)

# Yes/No polarity patterns (Chinese & English)
_ZH_NEG_HEAD = re.compile(
    r"^(?:不|不是|不能|不可以|不可|无需|不需要|不承担|无权|不得|否|没有|不会|免除|不免除)"
)
_ZH_POS_HEAD = re.compile(
    r"^(?:是|可以|能|能够|有权|需要|承担|应当|必须|会|仍需|仍然需要|有效|成立|免除)"
)
_EN_NEG_HEAD = re.compile(r"^(?:no\b|not\b|cannot\b|never\b|neither\b)", re.IGNORECASE)
_EN_POS_HEAD = re.compile(r"^(?:yes\b)", re.IGNORECASE)

_ZH_POLAR_Q = re.compile(r"(?:是否|能否|能不能|可否|有没有|是不是|需不需要|应不应该|可不可以|会不会)")
_EN_POLAR_Q = re.compile(r"^(?:is|are|can|could|does|do|did|will|would|should|must|may)\b", re.IGNORECASE)


def detect_polarity(text: str) -> str | None:
    """Deterministically detect affirmative ('pos') or negative ('neg') polarity of an answer."""
    s = (text or "").strip().lstrip("“\"'（( ")
    if not s:
        return None
    # Explicit English Yes/No lead
    if _EN_NEG_HEAD.search(s):
        return "neg"
    if _EN_POS_HEAD.search(s):
        return "pos"
    # Explicit Chinese lead
    if s.startswith(("不承担", "不能", "不可以", "不可", "无权", "不得", "无需", "不需要", "不是", "否。", "否，", "不会", "没有义务", "不负")):
        return "neg"
    if s.startswith(("是的", "可以", "能够", "有权", "需要", "仍需", "应当", "必须", "是。", "是，", "承担", "能。", "能，", "有效")):
        return "pos"
    # Mid-sentence decisive cues for answers that didn't start with 是/否
    low = s.lower()
    if any(k in s for k in ("不承担信用风险", "不承担责任", "不承担保证", "不能向", "无权向", "无权要求", "不得向", "无需承担")):
        return "neg"
    if any(k in s for k in ("承担信用风险", "可以向", "有权向", "有权要求", "可直接", "仍需向", "需要承担", "应当承担", "不免除")):
        return "pos"
    if any(k in low for k in ("cannot ", "may not ", "not allowed", "not entitled", "not liable", "no right", "does not ")):
        return "neg"
    if any(k in low for k in ("is allowed", "is entitled", "can proceed", "can demand", "must pay", "is liable", "is required")):
        return "pos"
    return None


def compute_entity_metrics(answer: str, golden: str) -> dict[str, float] | None:
    """Compute Entity Precision / Recall / F1 / Exact Match over concrete company/bank entities."""
    gold_ents = {e.lower() for e in extract_concrete_entities(golden)}
    if not gold_ents:
        return None
    ans_ents = {e.lower() for e in extract_concrete_entities(answer)}
    if not ans_ents:
        return {"entity_p": 0.0, "entity_r": 0.0, "entity_f1": 0.0, "entity_em": 0.0}

    # Substring-aware matching (e.g., "中信银行" matches "中信银行北京分行")
    matched_gold = 0
    for ge in gold_ents:
        if any(ge == ae or ge in ae or ae in ge for ae in ans_ents):
            matched_gold += 1
    matched_ans = 0
    for ae in ans_ents:
        if any(ae == ge or ae in ge or ge in ae for ge in gold_ents):
            matched_ans += 1

    p = matched_ans / len(ans_ents)
    r = matched_gold / len(gold_ents)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    em = 1.0 if (matched_gold == len(gold_ents) and matched_ans == len(ans_ents)) else 0.0
    return {"entity_p": p, "entity_r": r, "entity_f1": f1, "entity_em": em}


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.sum(a_norm * b_norm, axis=1)


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "results/phase5_in_corpus_rerank/2026-12-02_475_in_corpus_deepseek_v4flash")
    parser.add_argument("--retrieval-only", action="store_true", help="Recompute final-context metrics without API calls")
    args = parser.parse_args()
    res_dir = args.run_dir
    comp = json.loads((res_dir / "entity_scoped_comparison.json").read_text(encoding="utf-8"))
    base_rows = json.loads((res_dir / "results_standard_hybrid_rerank.json").read_text(encoding="utf-8"))["results"]
    imp_rows = json.loads((res_dir / "results_entity_scoped_hybrid_rerank.json").read_text(encoding="utf-8"))["results"]

    base_map = {r["id"]: r for r in base_rows}
    imp_map = {r["id"]: r for r in imp_rows}
    ids = sorted(set(base_map) & set(imp_map))
    entity_qids = {qid for qid in ids if imp_map[qid].get("has_query_entities")}

    records = {"standard_hybrid_rerank": base_rows, "entity_scoped_hybrid_rerank": imp_rows}
    if set(base_map) != set(imp_map):
        raise ValueError("Method rows must have identical question IDs")
    for part in ("retrieval_all", "retrieval_entity_specified"):
        # Earlier reports called the channel-A ranking the final ranking.
        if "scoped_channel_a" not in comp[part]:
            comp[part]["scoped_channel_a"] = comp[part]["entity_scoped_hybrid_rerank"]
    update_fed_metrics(comp["retrieval_all"], comp["retrieval_entity_specified"], records, entity_qids)
    if args.retrieval_only:
        write_json(res_dir / "entity_scoped_comparison.json", comp)
        path = res_dir / "multimetric_zero_judge_eval.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            for field in ("retrieval_all", "retrieval_entity_specified"):
                result[field] = comp[field]
            write_json(path, result)
        print(json.dumps(comp["retrieval_entity_specified"], indent=2))
        return

    # 1. Batch compute BGE-M3 embeddings for gold, baseline answers, improved answers
    print(f"Computing BGE-M3 semantic similarity for {len(ids)} questions (3 texts each)...")
    gold_texts = [base_map[k]["golden_answer"] for k in ids]
    base_texts = [base_map[k]["answer"] for k in ids]
    imp_texts = [imp_map[k]["answer"] for k in ids]

    unique_texts = list(dict.fromkeys(gold_texts + base_texts + imp_texts))
    unique_embs = get_embeddings_batch(unique_texts, batch_size=32)
    emb_lookup = {t: np.asarray(e, dtype=np.float32) for t, e in zip(unique_texts, unique_embs)}

    gold_mat = np.stack([emb_lookup[t] for t in gold_texts])
    base_mat = np.stack([emb_lookup[t] for t in base_texts])
    imp_mat = np.stack([emb_lookup[t] for t in imp_texts])

    base_sims = cosine_sim_matrix(base_mat, gold_mat)
    imp_sims = cosine_sim_matrix(imp_mat, gold_mat)

    # 2. Score Entity-F1, Polarity Match, Semantic Similarity, Entity Intrusion per question
    per_q: list[dict[str, Any]] = []
    for idx, qid in enumerate(ids):
        b = base_map[qid]
        im = imp_map[qid]
        q_txt = b["question"]
        gold = b["golden_answer"]
        ctx = b["context"]

        b_ent = compute_entity_metrics(b["answer"], gold)
        i_ent = compute_entity_metrics(im["answer"], gold)

        is_polar_q = bool(_ZH_POLAR_Q.search(q_txt) or _EN_POLAR_Q.search(q_txt.strip()))
        gold_pol = detect_polarity(gold) if is_polar_q else None
        b_pol = detect_polarity(b["answer"]) if gold_pol else None
        i_pol = detect_polarity(im["answer"]) if gold_pol else None

        b_int = detect_entity_intrusion(b["answer"], q_txt, ctx, gold)
        i_int = detect_entity_intrusion(im["answer"], q_txt, ctx, gold)

        per_q.append(
            {
                "id": qid,
                "source_dataset": b["source_dataset"],
                "role_sensitive": b["role_sensitive"],
                "entity_specified": qid in entity_qids,
                "question": q_txt,
                "golden_answer": gold,
                "baseline_answer": b["answer"],
                "improved_answer": im["answer"],
                "base_char_f1": round(float(b["f1"]), 4),
                "imp_char_f1": round(float(im["f1"]), 4),
                "base_sem_sim": round(float(base_sims[idx]), 4),
                "imp_sem_sim": round(float(imp_sims[idx]), 4),
                "base_entity_f1": round(b_ent["entity_f1"], 4) if b_ent else None,
                "imp_entity_f1": round(i_ent["entity_f1"], 4) if i_ent else None,
                "base_entity_em": round(b_ent["entity_em"], 4) if b_ent else None,
                "imp_entity_em": round(i_ent["entity_em"], 4) if i_ent else None,
                "polar_gold": gold_pol,
                "base_polar_ok": (b_pol == gold_pol) if (gold_pol and b_pol) else (False if gold_pol else None),
                "imp_polar_ok": (i_pol == gold_pol) if (gold_pol and i_pol) else (False if gold_pol else None),
                "base_intruders": b_int,
                "imp_intruders": i_int,
                "base_gold_top1": bool(b["fed_chunk_ids"] and b["fed_chunk_ids"][0] == b["gold_chunk_id"]),
                "imp_gold_top1": bool(im["fed_chunk_ids"] and im["fed_chunk_ids"][0] == im["gold_chunk_id"]),
            }
        )

    def _agg(subset: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
        n = max(1, len(subset))
        ent_rows = [r for r in subset if r[f"{prefix}_entity_f1"] is not None]
        pol_rows = [r for r in subset if r["polar_gold"] is not None]
        return {
            "count": len(subset),
            "semantic_sim": round(sum(r[f"{prefix}_sem_sim"] for r in subset) / n, 4),
            "char_f1": round(sum(r[f"{prefix}_char_f1"] for r in subset) / n, 4),
            "entity_eval_count": len(ent_rows),
            "entity_f1": round(sum(r[f"{prefix}_entity_f1"] for r in ent_rows) / max(1, len(ent_rows)), 4),
            "entity_em": round(sum(r[f"{prefix}_entity_em"] for r in ent_rows) / max(1, len(ent_rows)), 4),
            "polarity_eval_count": len(pol_rows),
            "polarity_acc": round(sum(1 for r in pol_rows if r[f"{prefix}_polar_ok"]) / max(1, len(pol_rows)), 4),
            "entity_intrusion_count": sum(1 for r in subset if r[f"{prefix}_intruders"]),
            "entity_intrusion_rate": round(sum(1 for r in subset if r[f"{prefix}_intruders"]) / n, 4),
            "recall_at_1": round(sum(1 for r in subset if r[f"{prefix}_gold_top1"]) / n, 4),
        }

    ent_subset = [r for r in per_q if r["entity_specified"]]
    no_ent_subset = [r for r in per_q if not r["entity_specified"]]
    non_role_subset = [r for r in per_q if not r["role_sensitive"]]

    # Paired bootstrap on Entity-F1, Semantic Similarity, and Polarity Match
    ent_scored_all = [r for r in per_q if r["base_entity_f1"] is not None]
    ent_scored_spec = [r for r in ent_subset if r["base_entity_f1"] is not None]
    pol_scored_all = [r for r in per_q if r["polar_gold"] is not None]

    boot = {
        "all_semantic_sim": paired_bootstrap([r["base_sem_sim"] for r in per_q], [r["imp_sem_sim"] for r in per_q]),
        "ent_spec_semantic_sim": paired_bootstrap([r["base_sem_sim"] for r in ent_subset], [r["imp_sem_sim"] for r in ent_subset]),
        "all_entity_f1": paired_bootstrap([r["base_entity_f1"] for r in ent_scored_all], [r["imp_entity_f1"] for r in ent_scored_all]),
        "ent_spec_entity_f1": paired_bootstrap([r["base_entity_f1"] for r in ent_scored_spec], [r["imp_entity_f1"] for r in ent_scored_spec]),
        "all_entity_em": paired_bootstrap([r["base_entity_em"] for r in ent_scored_all], [r["imp_entity_em"] for r in ent_scored_all]),
        "ent_spec_entity_em": paired_bootstrap([r["base_entity_em"] for r in ent_scored_spec], [r["imp_entity_em"] for r in ent_scored_spec]),
        "all_polarity_acc": paired_bootstrap([1.0 if r["base_polar_ok"] else 0.0 for r in pol_scored_all], [1.0 if r["imp_polar_ok"] else 0.0 for r in pol_scored_all]),
    }

    # Mine killer showcase cases (especially where Entity-F1 / Polarity jumped dramatically OR Char-F1 lied!)
    showcase = []
    for r in ent_subset:
        ef_gain = (r["imp_entity_f1"] or 0.0) - (r["base_entity_f1"] or 0.0)
        sem_gain = r["imp_sem_sim"] - r["base_sem_sim"]
        pol_fix = (r["polar_gold"] is not None) and (not r["base_polar_ok"]) and bool(r["imp_polar_ok"])
        int_fix = bool(r["base_intruders"]) and not bool(r["imp_intruders"])
        if ef_gain >= 0.3 or pol_fix or (int_fix and sem_gain >= 0.04):
            showcase.append({**r, "entity_f1_gain": round(ef_gain, 4), "sem_sim_gain": round(sem_gain, 4), "pol_fix": pol_fix, "int_fix": int_fix})
    showcase.sort(key=lambda x: (x["pol_fix"], x["entity_f1_gain"], x["sem_sim_gain"]), reverse=True)

    output = {
        "retrieval_all": comp["retrieval_all"],
        "retrieval_entity_specified": comp["retrieval_entity_specified"],
        "metrics": {
            "all": {
                "standard_hybrid_rerank": _agg(per_q, "base"),
                "entity_scoped_hybrid_rerank": _agg(per_q, "imp"),
            },
            "entity_specified": {
                "standard_hybrid_rerank": _agg(ent_subset, "base"),
                "entity_scoped_hybrid_rerank": _agg(ent_subset, "imp"),
            },
            "entity_agnostic": {
                "standard_hybrid_rerank": _agg(no_ent_subset, "base"),
                "entity_scoped_hybrid_rerank": _agg(no_ent_subset, "imp"),
            },
            "non_role": {
                "standard_hybrid_rerank": _agg(non_role_subset, "base"),
                "entity_scoped_hybrid_rerank": _agg(non_role_subset, "imp"),
            },
        },
        "paired_bootstrap": boot,
        "showcase_cases": showcase[:10],
    }

    out_fp = res_dir / "multimetric_zero_judge_eval.json"
    out_fp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_fp}")
    print(json.dumps({"metrics": output["metrics"], "paired_bootstrap": boot}, ensure_ascii=False, indent=2))
    print(f"\nTop 6 Showcase Cases ({len(showcase)} total):")
    for i, c in enumerate(showcase[:6], 1):
        print(f"  {i}. {c['id']} | EntF1 {c['base_entity_f1']}->{c['imp_entity_f1']} | SemSim {c['base_sem_sim']}->{c['imp_sem_sim']} | CharF1 {c['base_char_f1']}->{c['imp_char_f1']} | pol_fix={c['pol_fix']}")


if __name__ == "__main__":
    main()
