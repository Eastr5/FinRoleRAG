"""Deterministic, unit- and role-aware scoring for ChFinAnn announcement QA."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from typing import Any

from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.query.filings import issuer_holdout

_REFUSAL_RE = re.compile(
    r"(未提及|未涉及|没有提及|未提供|无法确定|无法回答|无相关信息|无法从.*获取|所给.*未|未披露|没有提供)"
)
_ALIAS_DEF_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9]{4,28})[（(]\s*(?:以下简称|简称)[：:为]?\s*[“\"'《]?([\u4e00-\u9fa5A-Za-z0-9]{2,12})[”\"'》]?\s*[）)]"
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _strip_org_suffix(name: str) -> str:
    s = _norm(name)
    for suf in (
        "集团股份有限公司",
        "股份有限公司",
        "有限责任公司",
        "集团有限公司",
        "有限公司",
        "股份公司",
        "有限合伙企业",
        "（有限合伙）",
        "(有限合伙)",
    ):
        if s.endswith(suf) and len(s) > len(suf) + 1:
            s = s[: -len(suf)]
            break
    return s


def _extract_filing_aliases(doc_text: str, gold_entity: str) -> set[str]:
    """Extract official '以下简称' aliases defined for gold_entity inside the target filing."""
    aliases: set[str] = set()
    g = _norm(gold_entity)
    g_core = _strip_org_suffix(g)
    for full_m, alias_m in _ALIAS_DEF_RE.findall(doc_text):
        fm = _norm(full_m)
        am = _norm(alias_m)
        if not am or len(am) < 2:
            continue
        if g in fm or fm in g or (len(g_core) >= 3 and g_core in fm):
            aliases.add(am)
    return aliases


def build_clean_org_vocab(chunks: list[dict[str, Any]]) -> list[str]:
    """Build a clean, sorted (longest-first) list of concrete real organizations across the 400 filings."""
    orgs: set[str] = set()
    generic = {
        "股份有限公司",
        "有限责任公司",
        "集团有限公司",
        "有限公司",
        "人民法院",
        "中级人民法院",
        "高级人民法院",
        "中国证券登记结算有限责任公司",
        "中国证券登记结算有限责任公司深圳分公司",
        "中国证券登记结算有限责任公司上海分公司",
        "深圳证券交易所",
        "上海证券交易所",
        "中国证监会",
        "中国证券监督管理委员会",
    }
    for c in chunks:
        m = c["metadata"]
        if m.get("company_full"):
            orgs.add(_norm(m["company_full"]))
        for e in m.get("doc_entities", []):
            en = _norm(e)
            if 4 <= len(en) <= 24 and en not in generic:
                # Reject sentence fragments containing verbs/punctuation/particles
                if any(
                    bad in en
                    for bad in (
                        "的是",
                        "本次",
                        "质押",
                        "解除",
                        "冻结",
                        "公告",
                        "股份",
                        "质权人",
                        "股东",
                        "通知",
                        "收到",
                        "办理",
                        "如下",
                        "详见",
                    )
                ):
                    # Allow legitimate names containing 股份有限公司
                    if not en.endswith("股份有限公司") or any(
                        bad in en.replace("股份有限公司", "")
                        for bad in (
                            "的是",
                            "本次",
                            "质押",
                            "解除",
                            "冻结",
                            "公告",
                            "质权人",
                            "股东",
                            "通知",
                            "收到",
                        )
                    ):
                        continue
                orgs.add(en)
    return sorted(orgs, key=lambda org: (-len(org), org))


def detect_intrusion_clean(
    pred: str,
    question: str,
    gold_doc_text: str,
    corpus_orgs: list[str],
) -> tuple[bool, list[str]]:
    """Flag intrusion ONLY if prediction mentions a concrete corpus org NOT in target filing or question."""
    if not pred or _REFUSAL_RE.search(pred):
        return False, []
    p = _norm(pred)
    allowed_hay = _norm(gold_doc_text) + " " + _norm(question)
    intruders: list[str] = []
    matched_spans: list[str] = []

    for org in corpus_orgs:
        if org not in p:
            continue
        # Skip if subsumed by an already-checked longer org
        if any(org in prev for prev in matched_spans):
            continue
        matched_spans.append(org)
        if org in allowed_hay:
            continue
        core = _strip_org_suffix(org)
        if len(core) >= 4 and core in allowed_hay:
            continue
        intruders.append(org)
    return bool(intruders), intruders


# Commas count as thousands separators only inside a well-formed number.
_QUANTITY = re.compile(
    r"(?<![\d.+\-−])(?<!\d,)(?<!\d，)([+\-−]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(亿|万|千)?\s*(?:人民币)?(股|元)(?![/／每]股)"
)
_SCALE = {"亿": 100000000, "万": 10000, "千": 1000, None: 1}
_ROLE_LABELS = {
    "pledge_ask_pledgee": r"质权(?:人|机构)|质押权人|质押权利人|质押方金融机构",
    "pledge_ask_pledger": r"出质(?:股东|人|方)|质押(?:股东|人)|质押申请人",
    "freeze_ask_court": r"法院|司法机构|冻结机关|冻结(?:的)?机构",
}
_SLICES = {
    "pledge_forward_60": "pledge_ask_pledgee",
    "pledge_reverse_30": "pledge_ask_pledger",
    "freeze_35": "freeze_ask_court",
    "repurchase_control_25": "repurchase_control",
}


def quantities(text: str, unit: str) -> set[Decimal]:
    values = set()
    for m in _QUANTITY.finditer(text):
        if m[3] != unit or re.search(
            r"(?:每股(?:价格|支付)?|单价|股价)(?:为|是)?\s*$|(?:不是|并非|不等于|至|到|～)\s*$",
            text[: m.start()],
        ):
            continue
        number = m[1].replace(",", "").replace("，", "").replace("−", "-")
        values.add(Decimal(number) * _SCALE[m[2]])
    return values


def match_quantity(prediction: str, reference: str, unit: str) -> bool:
    expected = quantities(reference, unit)
    return len(expected) == 1 and quantities(prediction, unit) == expected


def role_status(prediction: str, category: str, gold: str, filing: str) -> str:
    """Confirm explicit roles, directed verbs or a standalone short answer; otherwise abstain."""
    if not gold:
        return "not_applicable"
    if _REFUSAL_RE.search(prediction):
        return "unresolved"
    aliases = {_norm(gold)} | (_extract_filing_aliases(filing, gold) - {"公司", "本公司", "集团", "银行"})
    core = _strip_org_suffix(gold)
    if len(core) >= 3:
        aliases.add(core)
    name = "(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + ")"
    label = "(?:" + _ROLE_LABELS[category] + ")"
    opposite = {
        "pledge_ask_pledgee": _ROLE_LABELS["pledge_ask_pledger"],
        "pledge_ask_pledger": _ROLE_LABELS["pledge_ask_pledgee"],
        "freeze_ask_court": r"被冻结人|被执行人|申请人|股东",
    }[category]

    def assigned(label_pattern: str, clause: str) -> bool:
        marker = "(?:" + label_pattern + ")"
        return bool(
            re.search(marker + r"(?:[（(][^）)]{1,12}[）)])?(?:为|是|系|[:：])(?:控股股东)?" + name, clause)
            or re.search(name + r"(?:先生|女士|公司)?(?:为|是|系|作为)" + marker, clause)
        )

    confirmed = False
    clauses = re.split(r"[，,。；;、\n]", _norm(prediction))
    has_explicit_role = any(re.search(label + r"(?:为|是|系|[:：])", c) for c in clauses)
    for position, clause in enumerate(clauses):
        if not re.search(name, clause):
            continue
        if assigned(opposite, clause) or re.search(
            r"(?:不是|并非|并不是)(?:" + name + "|" + label + ")", clause
        ):
            return "contradicted"
        if assigned(label, clause):
            confirmed = True
        if (
            position == 0
            and not has_explicit_role
            and re.fullmatch(r"(?:是|为)?" + name + r"(?:先生|女士)?", clause)
        ):
            confirmed = True
        if category == "freeze_ask_court" and re.search(name + r"(?:对|依法|轮候|冻结|查封|裁定)", clause):
            confirmed = True
        if category.startswith("pledge_"):
            agent = "质押" in clause and bool(
                re.search(name + r"(?:先生|女士)?(?:向|把|将|于.{0,15}(?:向|解除质押给))", clause)
            )
            recipient = "质押" in clause and bool(re.search(r"(?:向|质押给|质押予|质押至)" + name, clause))
            if (agent and category.endswith("pledgee")) or (recipient and category.endswith("pledger")):
                return "contradicted"
            confirmed |= agent if category.endswith("pledger") else recipient
    return "confirmed" if confirmed else "unresolved"


def rank_metrics(ids: list[str], gold: set[str], prefix: str) -> dict:
    rank = next((i for i, value in enumerate(ids[:5], 1) if value in gold), 0)
    return {
        **{f"{prefix}_r{k}": int(0 < rank <= k) for k in (1, 3, 5)},
        f"{prefix}_mrr5": 1 / rank if rank else 0.0,
    }


def retrieval_slices(
    questions: list[dict], chunks: list[dict], hits: dict[str, list[str]], pool_sizes=None
) -> tuple[dict, list[dict]]:
    """Evaluate the actual ranked chunk IDs on paired questions and issuer/date slices."""
    same_day = defaultdict(set)
    chunk_docs = {}
    for c in chunks:
        m = c["metadata"]
        same_day[m["stock_code"], m["announce_date"]].add(c["doc_id"])
        chunk_docs[c["chunk_id"]] = c["doc_id"]
    rows = []
    for q in questions:
        fields = q["gold_fields"]
        ids = hits[q["id"]]
        row = {
            "source_id": q.get("source_id", q["id"]),
            "variant": q.get("variant", "original"),
            "question": q["question"],
            "hits": ids,
            "gold_doc_id": q["gold_doc_id"],
            "gold_evidence_chunk_ids": q["gold_evidence_chunk_ids"],
            "holdout": issuer_holdout(fields["stock_code"]),
            "same_day_multiple": len(same_day[fields["stock_code"], fields["announce_date"]]) > 1,
            **rank_metrics([chunk_docs[i] for i in ids], {q["gold_doc_id"]}, "doc"),
            **rank_metrics(ids, set(q["gold_evidence_chunk_ids"]), "ev"),
        }
        if pool_sizes is not None:
            row["pool_docs"] = pool_sizes[q["id"]]
        rows.append(row)

    def summary(subset):
        keys = ("doc_r1", "doc_r5", "ev_r1", "ev_r5", "ev_mrr5")
        out = {
            "n": len(subset),
            **{k: round(sum(r[k] for r in subset) / len(subset), 4) if subset else None for k in keys},
        }
        if pool_sizes is not None:
            out["single_candidate_doc"] = sum(r["pool_docs"] == 1 for r in subset)
        return out

    return {
        "all": summary(rows),
        "issuer_holdout": summary([r for r in rows if r["holdout"]]),
        "same_day_multiple": summary([r for r in rows if r["same_day_multiple"]]),
    }, rows


def _aggregate(rows: list[dict]) -> dict:
    def mean(key: str):
        values = [r[key] for r in rows if r[key] is not None]
        return round(sum(values) / len(values), 4) if values else None

    metrics = {"n": len(rows)}
    for prefix in ("doc", "ev"):
        for k in (1, 3, 5):
            metrics[f"{prefix}_recall_at_{k}"] = mean(f"{prefix}_r{k}")
        metrics[f"{prefix}_mrr_at_5"] = mean(f"{prefix}_mrr5")
    for name, key in {
        "shares_acc": "shares_hit",
        "amount_acc": "amount_hit",
        "numeric_acc": "numeric_hit",
        "role_entity_acc": "role_entity_hit",
        "all_fields_acc": "all_fields_hit",
        "intrusion_rate": "intruded",
        "refusal_rate": "refused",
    }.items():
        metrics[name] = mean(key)
    metrics["role_unresolved"] = sum(r["role_status"] == "unresolved" for r in rows)
    if rows and "bge_sem" in rows[0]:
        metrics["bge_semantic_sim"] = mean("bge_sem")
    return metrics


def field_slices(rows: list[dict]) -> dict:
    return {
        "all_150": _aggregate(rows),
        "role_125": _aggregate([x for x in rows if x["role_entity_hit"] is not None]),
        **{k: _aggregate([x for x in rows if x["category"] == cat]) for k, cat in _SLICES.items()},
    }


def score_methods(methods: dict, chunks: list[dict], questions: list[dict]) -> dict:
    """Use canonical questions for gold and the final ordered hits for retrieval."""
    by_id = {q["id"]: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError("Duplicate question IDs")
    documents = defaultdict(list)
    chunk_docs = {}
    for c in chunks:
        documents[c["doc_id"]].append(c["text"])
        chunk_docs[c["chunk_id"]] = c["doc_id"]
    filings = {k: "\n".join(v) for k, v in documents.items()}
    vocab = build_clean_org_vocab(chunks)
    summary, details = {}, {}
    for method, predictions in methods.items():
        if len(predictions) != len(by_id) or {r["id"] for r in predictions} != set(by_id):
            raise ValueError(f"Prediction IDs do not match the question set: {method}")
        scored = []
        for row in predictions:
            q = by_id[row["id"]]
            if row["question"] != q["question"]:
                raise ValueError(f"Question text changed: {q['id']}")
            fields = q["gold_fields"]
            doc = q["gold_doc_id"]
            hits = [h["chunk_id"] for h in row["retrieved"]]
            raw = row.get("raw_prediction")
            pred = post_process_answer(raw) if isinstance(raw, str) else (row["prediction"] or "")
            role = role_status(pred, q["category"], fields["target_role_entity"], filings[doc])
            shares = match_quantity(pred, fields["target_numeric"], "股")
            amount = (
                match_quantity(pred, fields["target_amount"], "元") if fields.get("target_amount") else None
            )
            intruded, intrusions = detect_intrusion_clean(pred, q["question"], filings[doc], vocab)
            numeric = shares and amount is not False
            scored.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "event_type": q["event_type"],
                    **rank_metrics([chunk_docs[c] for c in hits], {doc}, "doc"),
                    **rank_metrics(hits, set(q["gold_evidence_chunk_ids"]), "ev"),
                    "role_status": role,
                    "role_entity_hit": None if role == "not_applicable" else role == "confirmed",
                    "shares_hit": shares,
                    "amount_hit": amount,
                    "numeric_hit": numeric,
                    "all_fields_hit": numeric and role in ("confirmed", "not_applicable"),
                    "intruded": intruded,
                    "intrusions": intrusions,
                    "refused": bool(_REFUSAL_RE.search(pred)),
                }
            )
        details[method] = scored
        summary[method] = field_slices(scored)
    return {
        "scoring": "unit_exact_role_v2",
        "summary": summary,
        "per_question": details,
        "raw_predictions_available": {
            m: sum(isinstance(r.get("raw_prediction"), str) for r in rows) for m, rows in methods.items()
        },
    }
