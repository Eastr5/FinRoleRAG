"""Deterministic RAG Evaluation Suite (Zero LLM-as-a-Judge).

Industry-aligned two-layer evaluation inspired by Promptfoo / DeepEval / RAGAS retrieval decoupling:
1. Retrieval-layer diagnostics (100% deterministic):
   - Cross-language contamination rate
   - External distractor intrusion rate (CUAD_v1 / ContractNLI)
   - Domain Hit@K & Domain Precision@K
2. Generation-layer hard assertions (100% deterministic):
   - Entity Intrusion Rate (answer introduces concrete bank/company names absent from question/context/gold)
   - Refusal Rate (overall + false-refusal on Non-Role factual control)
   - Char-F1 breakdown (Overall / Role-Sensitive / Non-Role / ZH / EN / per-dataset)
   - Paired Bootstrap significance (2,000 resamples)
3. Disagreement & Showcase Case Miner:
   - Extracts clean win cases (where Hybrid+Rerank or Static-Role+Rerank fixed entity intrusion / refusal / F1 drop)
   - Exports a compact Markdown human-audit table (default 25 cases) to avoid black-box judge bias.

Usage:
    python scripts/analysis/deterministic_eval.py \
        --results-dir results/phase5_hybrid_rerank/2026-12-02_475_hybrid_bench_deepseek_v4flash
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.methods.ours.retrieval import load_all_datasets
from finrolerag.query.hybrid_store import HybridChunkStore, detect_query_language

# Named-entity patterns for deterministic cross-contract entity intrusion detection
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

_REFUSAL_RE = re.compile(
    r"(?:无法确定|无法判断|无法回答|信息不足|未提供|没有提供|未提及|缺乏相关|无从得知|"
    r"cannot\s+(?:be\s+)?determin|insufficient\s+information|not\s+(?:explicitly\s+)?(?:provided|mentioned|specified|stated)|"
    r"no\s+information\s+(?:provided|available)|unable\s+to\s+(?:determine|answer))",
    re.IGNORECASE,
)

# Domain inference matching build_chunk_corpus_v2.py (strictly non-label)
_DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("guarantee", ("担保", "保证", "连带责任", "反担保", "guarant", "surety")),
    ("pledge", ("质押", "抵押", "出质", "质权", "pledg", "mortgag", "collateral", "lien")),
    ("factoring", ("保理", "应收账款", "factoring", "receivable")),
    ("leasing", ("融资租赁", "出租人", "承租人", "租赁", "lessor", "lessee", "lease")),
    ("letter_of_credit", ("信用证", "开证行", "受益人", "letter of credit", "issuing bank")),
    ("loan", ("贷款", "借款", "授信", "银团", "放款", "lender", "borrower", "loan", "credit facility")),
    ("supply_trade", ("买卖合同", "供应", "采购", "买方", "卖方", "buyer", "seller", "supplier")),
]


def infer_question_domain(q: dict[str, Any]) -> str:
    text = f"{q.get('context', '')} {q.get('question', '')}".lower()
    for dom, kws in _DOMAIN_RULES:
        if any(kw in text for kw in kws):
            return dom
    return (q.get("domain") or "general").strip().lower()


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
        "the company", "the bank", "the lender", "the borrower", "the guarantor",
        "receiving party", "disclosing party", "third party",
    }
    found: set[str] = set()
    for regex in (_CN_ENTITY_RE, _EN_ENTITY_RE):
        for m in regex.finditer(text or ""):
            raw = m.group(0).strip(" ,.;:()\"'")
            ent = _clean_cn_entity(raw) if regex is _CN_ENTITY_RE else raw
            if len(ent) >= 2 and ent.lower() not in generic_ignore:
                found.add(ent)
    return found


def detect_entity_intrusion(
    answer: str,
    question: str,
    context: str,
    golden_answer: str,
) -> list[str]:
    """Return list of concrete company/bank names appearing in answer but absent from Q/context/gold."""
    ans_ents = extract_concrete_entities(answer)
    if not ans_ents:
        return []
    allowed_blob = f"{question}\n{context}\n{golden_answer}".lower()
    allowed_ents = extract_concrete_entities(f"{question}\n{context}\n{golden_answer}")
    allowed_clean = {e.lower() for e in allowed_ents}

    intruders: list[str] = []
    seen: set[str] = set()
    for ent in sorted(ans_ents):
        low = ent.lower()
        if low in seen:
            continue
        if low in allowed_blob:
            continue
        if any(ae and (ae in low or low in ae) for ae in allowed_clean):
            continue
        seen.add(low)
        intruders.append(ent)
    return intruders


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer or ""))


def paired_bootstrap(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test for mean(B) - mean(A)."""
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    n = len(scores_a)
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    obs = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(s)
        if s >= 0:
            ge_zero += 1
        if s <= 0:
            le_zero += 1
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_resamples)]
    ci_hi = boot_means[int(0.975 * n_resamples)]
    p_two = 2.0 * min(ge_zero, le_zero) / n_resamples
    return {
        "delta": obs,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_value": min(1.0, p_two),
    }


def evaluate_retrieval_layer(
    questions: list[dict[str, Any]],
    *,
    chunks_path: Path,
    embeddings_path: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    """Deterministic retrieval diagnostics comparing Vector-Only vs Metadata+BM25+Vector RRF."""
    from finrolerag.config.paths import load_env
    from finrolerag.eval.semantic import get_embeddings_batch

    load_env()
    store = HybridChunkStore.from_files(chunks_path, embeddings_path)
    q_texts = [q["question"] for q in questions]
    q_embs = get_embeddings_batch(q_texts, batch_size=32)

    modes = {
        "vector_only_top3": {"top_k": 3, "auto_filter_language": False, "bm25_weight": 0.0, "vector_weight": 1.0},
        "vector_only_top5": {"top_k": top_k, "auto_filter_language": False, "bm25_weight": 0.0, "vector_weight": 1.0},
        "hybrid_meta_bm25_vec_rrf_top5": {"top_k": top_k, "auto_filter_language": True, "bm25_weight": 0.5, "vector_weight": 0.5},
        "hybrid_meta_bm25_vec_rrf_top20": {"top_k": 20, "auto_filter_language": True, "bm25_weight": 0.5, "vector_weight": 0.5},
    }

    summary: dict[str, Any] = {}
    for mode_name, cfg in modes.items():
        total_chunks = 0
        cross_lang = 0
        ext_distractor = 0
        domain_hits = 0
        domain_prec_sum = 0.0
        zh_cross_lang = 0
        zh_total = 0

        for q, q_emb in zip(questions, q_embs):
            q_lang = detect_query_language(q["question"])
            q_dom = infer_question_domain(q)
            res = store.search_hybrid(
                q["question"],
                top_k=cfg["top_k"],
                exclude_question_id=q["id"],
                auto_filter_language=cfg["auto_filter_language"],
                bm25_weight=cfg["bm25_weight"],
                vector_weight=cfg["vector_weight"],
                query_embedding=q_emb,
                use_vector=True,
            )
            if not res:
                continue
            hit = False
            dom_match = 0
            for r in res:
                meta = r.get("metadata", {})
                total_chunks += 1
                if meta.get("language") != q_lang:
                    cross_lang += 1
                    if q_lang == "zh":
                        zh_cross_lang += 1
                if q_lang == "zh":
                    zh_total += 1
                if meta.get("corpus_tier") == "external_real_clause":
                    ext_distractor += 1
                if meta.get("domain") == q_dom:
                    hit = True
                    dom_match += 1
            if hit:
                domain_hits += 1
            domain_prec_sum += dom_match / len(res)

        n = len(questions)
        summary[mode_name] = {
            "top_k": cfg["top_k"],
            "cross_lang_rate": round(cross_lang / max(1, total_chunks), 4),
            "zh_cross_lang_rate": round(zh_cross_lang / max(1, zh_total), 4),
            "ext_distractor_rate": round(ext_distractor / max(1, total_chunks), 4),
            "domain_hit_rate": round(domain_hits / max(1, n), 4),
            "domain_precision": round(domain_prec_sum / max(1, n), 4),
        }
    return summary


def evaluate_generation_layer(
    results_dir: Path,
    questions_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    """Run deterministic hard assertions on all method result files in results_dir."""
    method_metrics: dict[str, Any] = {}
    per_method_records: dict[str, dict[str, dict[str, Any]]] = {}

    for fp in sorted(results_dir.glob("results_*.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        method = data.get("method") or fp.stem.replace("results_", "")
        rows = data.get("results", [])

        total = len(rows)
        errors = 0
        intrusions = 0
        role_intrusions = 0
        role_total = 0
        non_role_total = 0
        refusals = 0
        non_role_refusals = 0
        role_refusals = 0
        lang_mismatches = 0

        f1_all: list[float] = []
        f1_role: list[float] = []
        f1_non_role: list[float] = []
        f1_zh: list[float] = []
        f1_en: list[float] = []
        by_ds: dict[str, list[float]] = defaultdict(list)

        rec_map: dict[str, dict[str, Any]] = {}
        for r in rows:
            qid = r["id"]
            full_q = questions_by_id.get(qid, {})
            full_ctx = full_q.get("context") or r.get("context", "")
            ans = r.get("answer", "")
            gold = r.get("golden_answer", "")
            f1 = float(r.get("scores", {}).get("f1", 0.0))
            is_role = bool(r.get("hidden_labels", {}).get("role_sensitive", False))
            ds = r.get("source_dataset", "unknown")

            if ans.startswith("[ERROR:"):
                errors += 1

            intruded_ents = detect_entity_intrusion(ans, r.get("question", ""), full_ctx, gold)
            has_intrusion = len(intruded_ents) > 0
            refused = is_refusal(ans)
            q_lang = detect_query_language(r.get("question", ""))
            ans_lang = detect_query_language(ans)
            lang_mismatch = bool(ans.strip()) and (q_lang != ans_lang)

            if has_intrusion:
                intrusions += 1
            if refused:
                refusals += 1
            if lang_mismatch:
                lang_mismatches += 1

            f1_all.append(f1)
            by_ds[ds].append(f1)
            if ds == "cuad":
                f1_en.append(f1)
            else:
                f1_zh.append(f1)

            if is_role:
                role_total += 1
                f1_role.append(f1)
                if has_intrusion:
                    role_intrusions += 1
                if refused:
                    role_refusals += 1
            else:
                non_role_total += 1
                f1_non_role.append(f1)
                if refused:
                    non_role_refusals += 1

            rec_map[qid] = {
                "id": qid,
                "source_dataset": ds,
                "role_sensitive": is_role,
                "question": r.get("question", ""),
                "context": full_ctx,
                "golden_answer": gold,
                "answer": ans,
                "f1": f1,
                "intruded_entities": intruded_ents,
                "has_intrusion": has_intrusion,
                "is_refusal": refused,
            }

        per_method_records[method] = rec_map
        avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
        method_metrics[method] = {
            "total": total,
            "error_count": errors,
            "error_rate": round(errors / max(1, total), 4),
            "avg_f1": avg(f1_all),
            "role_sensitive_f1": avg(f1_role),
            "non_role_f1": avg(f1_non_role),
            "zh_f1": avg(f1_zh),
            "en_f1": avg(f1_en),
            "dataset_f1": {k: avg(v) for k, v in sorted(by_ds.items())},
            "entity_intrusion_count": intrusions,
            "entity_intrusion_rate": round(intrusions / max(1, total), 4),
            "role_entity_intrusion_rate": round(role_intrusions / max(1, role_total), 4),
            "refusal_count": refusals,
            "refusal_rate": round(refusals / max(1, total), 4),
            "role_refusal_rate": round(role_refusals / max(1, role_total), 4),
            "non_role_refusal_rate": round(non_role_refusals / max(1, non_role_total), 4),
            "lang_mismatch_count": lang_mismatches,
            "lang_mismatch_rate": round(lang_mismatches / max(1, total), 4),
        }

    return method_metrics, per_method_records


def build_showcase_and_audit(
    per_method_records: dict[str, dict[str, dict[str, Any]]],
    *,
    base_method: str = "standard",
    target_method: str = "standard_hybrid_rerank",
    alt_method: str = "ours_static_role_rerank",
    audit_limit: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine top showcase wins and high-disagreement human-audit samples."""
    if base_method not in per_method_records or target_method not in per_method_records:
        return [], []

    base_map = per_method_records[base_method]
    targ_map = per_method_records[target_method]
    alt_map = per_method_records.get(alt_method, {})

    common_ids = sorted(set(base_map) & set(targ_map))
    wins: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for qid in common_ids:
        b = base_map[qid]
        t = targ_map[qid]
        a = alt_map.get(qid)

        f1_gain = t["f1"] - b["f1"]
        fixed_intrusion = b["has_intrusion"] and not t["has_intrusion"]
        fixed_refusal = b["is_refusal"] and not t["is_refusal"]

        row = {
            "id": qid,
            "source_dataset": b["source_dataset"],
            "role_sensitive": b["role_sensitive"],
            "question": b["question"],
            "context": b["context"],
            "golden_answer": b["golden_answer"],
            "base_answer": b["answer"],
            "base_f1": round(b["f1"], 4),
            "base_intruders": b["intruded_entities"],
            "base_refusal": b["is_refusal"],
            "target_answer": t["answer"],
            "target_f1": round(t["f1"], 4),
            "target_intruders": t["intruded_entities"],
            "target_refusal": t["is_refusal"],
            "f1_gain": round(f1_gain, 4),
            "fixed_intrusion": fixed_intrusion,
            "fixed_refusal": fixed_refusal,
            "alt_answer": a["answer"] if a else "",
            "alt_f1": round(a["f1"], 4) if a else 0.0,
        }
        if fixed_intrusion or fixed_refusal or f1_gain >= 0.15:
            wins.append(row)
        if abs(f1_gain) >= 0.15 or (b["has_intrusion"] != t["has_intrusion"]) or (b["is_refusal"] != t["is_refusal"]):
            disagreements.append(row)

    wins.sort(key=lambda x: (x["fixed_intrusion"], x["fixed_refusal"], x["f1_gain"]), reverse=True)
    disagreements.sort(key=lambda x: (x["fixed_intrusion"] or bool(x["target_intruders"]), abs(x["f1_gain"])), reverse=True)
    return wins[:12], disagreements[:audit_limit]


def render_markdown_report(
    retrieval_stats: dict[str, Any],
    gen_stats: dict[str, Any],
    bootstrap_stats: dict[str, Any],
    wins: list[dict[str, Any]],
    audit_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# FinRoleRAG Chunk Corpus v2 确定性验收报告（Zero LLM-as-a-Judge）",
        "",
        "> 本报告全部指标均为**100% 确定性代码计算**（检索层指标 + 生成层硬断言 + Paired Bootstrap 2000 次重采样），不依赖大模型主观裁判。",
        "",
        "## 一、检索层确定性诊断（Chunk Corpus v2，1,000 条语料，475 题闭卷）",
        "",
        "| 检索模式 | Top-K | 跨语言污染率 ↓ | 中文题跨语言污染 ↓ | 外部干扰条款占比 | 同领域命中率 (Domain Hit@K) ↑ | 同领域精确率 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, s in retrieval_stats.items():
        lines.append(
            f"| `{mode}` | {s['top_k']} | {s['cross_lang_rate']*100:.2f}% | "
            f"{s['zh_cross_lang_rate']*100:.2f}% | {s['ext_distractor_rate']*100:.2f}% | "
            f"{s['domain_hit_rate']*100:.2f}% | {s['domain_precision']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 二、生成层硬断言与 F1 对比（475 题清洗集，闭卷）",
        "",
        "| 方法 | 总 F1 ↑ | 角色题 F1 ↑ | 非角色题 F1 ↑ | 中文 F1 | 英文 F1 | 跨主体串台率 ↓ | 语言漂移率 ↓ | 总拒答率 ↓ | 非角色误拒答 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m, s in gen_stats.items():
        lines.append(
            f"| `{m}` | {s['avg_f1']:.4f} | {s['role_sensitive_f1']:.4f} | {s['non_role_f1']:.4f} | "
            f"{s['zh_f1']:.4f} | {s['en_f1']:.4f} | "
            f"{s['entity_intrusion_rate']*100:.2f}% ({s['entity_intrusion_count']}) | "
            f"{s['lang_mismatch_rate']*100:.2f}% ({s['lang_mismatch_count']}) | "
            f"{s['refusal_rate']*100:.2f}% ({s['refusal_count']}) | "
            f"{s['non_role_refusal_rate']*100:.2f}% |"
        )

    if bootstrap_stats:
        lines.extend([
            "",
            "## 三、Paired Bootstrap 显著性检验（2,000 次重采样）",
            "",
            "| 对比组 (B vs A) | ΔF1 | 95% CI | 双侧 p-value |",
            "|---|---:|---|---:|",
        ])
        for pair_name, bs in bootstrap_stats.items():
            lines.append(
                f"| `{pair_name}` | {bs['delta']:+.4f} | [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}] | {bs['p_value']:.4f} |"
            )

    if wins:
        lines.extend([
            "",
            "## 四、高价值正面改进案例（供 README / 面试展示）",
            "",
        ])
        for i, w in enumerate(wins[:6], 1):
            tags = []
            if w["fixed_intrusion"]:
                tags.append(f"消除串台实体 {w['base_intruders']}")
            if w["fixed_refusal"]:
                tags.append("消除误拒答")
            tags.append(f"F1 {w['base_f1']:.3f} → {w['target_f1']:.3f} ({w['f1_gain']:+.3f})")
            lines.extend([
                f"### 案例 {i}: `{w['id']}` ({w['source_dataset']}) — {' · '.join(tags)}",
                f"- **问题**：{w['question']}",
                f"- **标准答案**：{w['golden_answer']}",
                f"- **`standard`（纯向量）**：{w['base_answer']}",
                f"- **`standard_hybrid_rerank`（混合召回+重排）**：{w['target_answer']}",
            ])
            if w["alt_answer"]:
                lines.append(f"- **`ours_static_role_rerank`（极简角色+重排）**：{w['alt_answer']} (F1={w['alt_f1']:.3f})")
            lines.append("")

    if audit_rows:
        lines.extend([
            "",
            f"## 五、分歧样本人工快速抽检表（Top {len(audit_rows)} 题，供 5 分钟肉眼复核）",
            "",
            "| # | QID | 域 | ΔF1 | `standard` 异常 | `hybrid_rerank` 异常 | 人工判定（留空勾选） |",
            "|---:|---|---|---:|---|---|---|",
        ])
        for i, row in enumerate(audit_rows, 1):
            b_flag = ",".join(
                [*(["串台:" + "/".join(row["base_intruders"])] if row["base_intruders"] else []), *(["拒答"] if row["base_refusal"] else [])]
            ) or "—"
            t_flag = ",".join(
                [*(["串台:" + "/".join(row["target_intruders"])] if row["target_intruders"] else []), *(["拒答"] if row["target_refusal"] else [])]
            ) or "—"
            lines.append(
                f"| {i} | `{row['id']}` | {row['source_dataset']} | {row['f1_gain']:+.3f} | {b_flag} | {t_flag} | [ ] 混合胜 / [ ] 纯向量胜 / [ ] 平 |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic RAG Evaluation (Zero LLM Judge)")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "mini_finrole_eval_cleaned",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2.json",
    )
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2_embeddings.npy",
    )
    parser.add_argument("--skip-retrieval", action="store_true")
    args = parser.parse_args()

    questions = load_all_datasets(str(args.data_dir), include_omnieval=True)
    questions_by_id = {q["id"]: q for q in questions}

    retrieval_stats: dict[str, Any] = {}
    if not args.skip_retrieval and args.chunks_path.exists() and args.embeddings_path.exists():
        retrieval_stats = evaluate_retrieval_layer(
            questions,
            chunks_path=args.chunks_path,
            embeddings_path=args.embeddings_path,
        )

    gen_stats, per_method_records = evaluate_generation_layer(args.results_dir, questions_by_id)

    bootstrap_stats: dict[str, Any] = {}
    pairs = [
        ("standard_hybrid_rerank vs standard", "standard", "standard_hybrid_rerank"),
        ("ours_static_role_rerank vs ours_static_role", "ours_static_role", "ours_static_role_rerank"),
        ("ours_static_role_rerank vs standard_hybrid_rerank", "standard_hybrid_rerank", "ours_static_role_rerank"),
        ("ours_static_role vs standard", "standard", "ours_static_role"),
    ]
    for label, m_a, m_b in pairs:
        if m_a in per_method_records and m_b in per_method_records:
            common = sorted(set(per_method_records[m_a]) & set(per_method_records[m_b]))
            sa = [per_method_records[m_a][q]["f1"] for q in common]
            sb = [per_method_records[m_b][q]["f1"] for q in common]
            bootstrap_stats[label] = paired_bootstrap(sa, sb)

    wins, audit_rows = build_showcase_and_audit(per_method_records)

    out_json = args.results_dir / "deterministic_eval.json"
    out_md = args.results_dir / "deterministic_eval_report.md"
    payload = {
        "retrieval_layer": retrieval_stats,
        "generation_layer": gen_stats,
        "paired_bootstrap": bootstrap_stats,
        "showcase_wins": wins,
        "human_audit_sample": audit_rows,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(
        render_markdown_report(retrieval_stats, gen_stats, bootstrap_stats, wins, audit_rows),
        encoding="utf-8",
    )
    print(f"Saved deterministic report: {out_md}")
    print(json.dumps({"retrieval_layer": retrieval_stats, "generation_layer": gen_stats, "paired_bootstrap": bootstrap_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
