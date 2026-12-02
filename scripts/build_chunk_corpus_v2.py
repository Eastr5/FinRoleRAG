"""Build Chunk Corpus v2: 490 benchmark contexts enriched with positioning metadata
+ ~510 real commercial contract clauses from CUAD & ContractNLI (~1,000 chunks total).

Strict anti-leakage guarantee:
- NEVER reads `hidden_labels` (`role_sensitive`, `role_direction`, `right_obligation`, `roles`).
- All metadata fields (`doc_source`, `doc_id`, `domain`, `language`, `clause_type`,
  `section_path`, `effective_date`, `parties_mentioned`) are derived purely from
  document/source attributes and deterministic text extraction.

Usage:
    python scripts/build_chunk_corpus_v2.py \
        --cuad-csv path/to/cuad_master_clauses.csv \
        --contract-nli-zip path/to/contract_nli.zip \
        --output-dir data/chunk_corpus_v2
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# High-value CUAD clause categories where multi-party rights/obligations & role direction matter
CUAD_TARGET_CLAUSES: list[tuple[str, str]] = [
    ("Anti-Assignment", "anti_assignment"),
    ("Cap On Liability", "cap_on_liability"),
    ("Uncapped Liability", "uncapped_liability"),
    ("Audit Rights", "audit_rights"),
    ("Change Of Control", "change_of_control"),
    ("Third Party Beneficiary", "third_party_beneficiary"),
    ("Termination For Convenience", "termination_for_convenience"),
    ("Liquidated Damages", "liquidated_damages"),
    ("Insurance", "insurance_obligation"),
    ("Minimum Commitment", "minimum_commitment"),
    ("Revenue/Profit Sharing", "revenue_profit_sharing"),
    ("Rofr/Rofo/Rofn", "rofr_rofo_rofn"),
    ("Covenant Not To Sue", "covenant_not_to_sue"),
    ("Post-Termination Services", "post_termination_services"),
    ("Non-Transferable License", "non_transferable_license"),
]

# Deterministic text-based domain & clause_type inference (zero hidden_labels usage)
_DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("guarantee", ("担保", "保证", "连带责任", "反担保", "guarant", "surety")),
    ("pledge", ("质押", "抵押", "出质", "质权", "pledg", "mortgag", "collateral", "lien")),
    ("factoring", ("保理", "应收账款", "factoring", "receivable")),
    ("leasing", ("融资租赁", "出租人", "承租人", "租赁", "lessor", "lessee", "lease")),
    ("letter_of_credit", ("信用证", "开证行", "受益人", "letter of credit", "issuing bank")),
    ("loan", ("贷款", "借款", "授信", "银团", "放款", "lender", "borrower", "loan", "credit facility")),
    ("supply_trade", ("买卖合同", "供应", "采购", "买方", "卖方", "buyer", "seller", "supplier")),
    ("nda_confidentiality", ("保密", "confidential", "non-disclosure", "disclosing party", "receiving party")),
]

_CN_PARTY_RE = re.compile(
    r"(?:[A-Z甲乙丙丁戊己庚辛壬癸]公司|[A-Z甲乙丙丁]银行|"
    r"[\u4e00-\u9fff]{2,14}(?:有限公司|股份有限公司|集团|银行|保理公司|租赁公司|证券|保险|基金|信托|分行|支行))"
)
_EN_PARTY_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,4}\s+"
    r"(?:Corp\.?|Corporation|Inc\.?|LLC|Ltd\.?|Limited|Bank|Company|Co\.?|LP|LLP|Group|Holdings|Trust|Partners)|"
    r"(?:Party\s+[A-Z]|Company\s+[A-Z]|Bank\s+[A-Z]|Receiving Party|Disclosing Party|Recipient|Discloser|"
    r"Licensor|Licensee|Guarantor|Borrower|Lender|Lessor|Lessee|Pledgor|Pledgee))\b"
)


def detect_language(text: str) -> str:
    """Detect whether text is primarily Chinese ('zh') or English ('en')."""
    if not text:
        return "en"
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if cjk_count >= max(4, int(len(text) * 0.12)) else "en"


def infer_domain(text: str, raw_domain: str = "") -> str:
    """Infer financial/contract domain deterministically from text and non-label domain field."""
    lower = text.lower()
    for domain, keywords in _DOMAIN_RULES:
        if any(kw in lower for kw in keywords):
            return domain
    cleaned = (raw_domain or "").strip().lower()
    if cleaned and cleaned not in ("unknown", ""):
        return cleaned
    return "general"


def infer_clause_type(text: str, domain: str, doc_source: str) -> str:
    """Infer clause type from explicit text prefix or domain (zero label leakage)."""
    prefix_match = re.match(r"^\s*([\u4e00-\u9fffA-Za-z]{2,12})\s*[:：]", text)
    if prefix_match:
        prefix = prefix_match.group(1).strip()
        prefix_map = {
            "担保协议": "guarantee_clause",
            "连带保证": "joint_guarantee_clause",
            "一般保证": "general_guarantee_clause",
            "质押合同": "pledge_clause",
            "抵押合同": "mortgage_clause",
            "保理合同": "factoring_clause",
            "融资租赁": "financial_leasing_clause",
            "信用证": "letter_of_credit_clause",
            "借款合同": "loan_clause",
            "贷款合同": "loan_clause",
        }
        if prefix in prefix_map:
            return prefix_map[prefix]
    if doc_source == "omnieval":
        return "financial_fact_or_regulation"
    return f"{domain}_clause"


def extract_parties(text: str, max_parties: int = 8) -> list[str]:
    """Deterministically extract entity/party mentions from chunk text."""
    seen: set[str] = set()
    parties: list[str] = []
    for regex in (_CN_PARTY_RE, _EN_PARTY_RE):
        for m in regex.finditer(text):
            val = m.group(0).strip(" ,.;:()\"'")
            if len(val) < 2:
                continue
            key = val.lower()
            if key not in seen:
                seen.add(key)
                parties.append(val)
                if len(parties) >= max_parties:
                    return parties
    return parties


def parse_cuad_list_cell(raw_cell: str) -> list[str]:
    """Parse CUAD master_clauses.csv python-list string cells safely."""
    s = (raw_cell or "").strip()
    if not s or s == "[]":
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:  # noqa: BLE001
        pass
    return [s]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_benchmark_chunks(data_dir: Path) -> list[dict[str, Any]]:
    """Build Chunk v2 records from the existing 490 unique benchmark contexts."""
    dataset_files = [
        ("cuad", "cuad_contract_role_qa.json"),
        ("fr2kg", "fr2kg_financial_relation_qa.json"),
        ("selfbuilt", "selfbuilt_guarantee_factoring_leasing_qa.json"),
        ("omnieval", "omnieval_multihop_control_qa.json"),
    ]
    ctx_to_meta: dict[str, dict[str, Any]] = {}
    ctx_order: list[str] = []

    for ds_name, filename in dataset_files:
        fp = data_dir / filename
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        qs = raw.get("questions", raw) if isinstance(raw, dict) else raw
        for q in qs:
            ctx = (q.get("context") or "").strip()
            if not ctx:
                continue
            qid = q.get("id", "")
            if ctx not in ctx_to_meta:
                ctx_order.append(ctx)
                ctx_to_meta[ctx] = {
                    "doc_source": ds_name,
                    "raw_domain": q.get("domain", ""),
                    "source_question_ids": [],
                }
            if qid and qid not in ctx_to_meta[ctx]["source_question_ids"]:
                ctx_to_meta[ctx]["source_question_ids"].append(qid)

    chunks: list[dict[str, Any]] = []
    per_source_idx: Counter[str] = Counter()

    for ctx in ctx_order:
        info = ctx_to_meta[ctx]
        ds = info["doc_source"]
        per_source_idx[ds] += 1
        idx = per_source_idx[ds]
        lang = detect_language(ctx)
        domain = infer_domain(ctx, info["raw_domain"])
        clause_type = infer_clause_type(ctx, domain, ds)
        first_qid = info["source_question_ids"][0] if info["source_question_ids"] else f"{ds}_{idx:03d}"
        section_path = f"{ds.upper()} > {domain} > {clause_type}"

        chunks.append(
            {
                "chunk_id": f"bench_{ds}_{idx:03d}",
                "text": ctx,
                "source_question_ids": info["source_question_ids"],
                "metadata": {
                    "corpus_tier": "benchmark_pool",
                    "doc_source": ds,
                    "doc_id": f"bench_doc_{first_qid}",
                    "domain": domain,
                    "language": lang,
                    "clause_type": clause_type,
                    "section_path": section_path,
                    "effective_date": "",
                    "parties_mentioned": extract_parties(ctx),
                },
            }
        )
    return chunks


def load_cuad_real_chunks(
    cuad_csv: Path,
    *,
    target_count: int = 350,
    existing_texts: set[str],
) -> list[dict[str, Any]]:
    """Sample real commercial contract clauses from CUAD master_clauses.csv."""
    csv.field_size_limit(10_000_000)
    with cuad_csv.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    # Collect candidates per clause category for balanced domain coverage
    per_clause_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = {hashlib.md5(t.encode("utf-8")).hexdigest() for t in existing_texts}

    for row in rows:
        filename = (row.get("Filename") or "").strip()
        doc_id = Path(filename).stem if filename else "cuad_contract"
        effective_date = (row.get("Effective Date-Answer") or row.get("Agreement Date-Answer") or "").strip()
        raw_parties = parse_cuad_list_cell(row.get("Parties-Answer", ""))
        parties_clean = [normalize_ws(p) for p in raw_parties if 2 <= len(normalize_ws(p)) <= 80][:6]

        for col_name, clause_slug in CUAD_TARGET_CLAUSES:
            excerpts = parse_cuad_list_cell(row.get(col_name, ""))
            for ex in excerpts:
                text = normalize_ws(ex)
                if not (90 <= len(text) <= 680):
                    continue
                h = hashlib.md5(text.lower().encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                parties = parties_clean if parties_clean else extract_parties(text)
                per_clause_candidates[clause_slug].append(
                    {
                        "text": text,
                        "doc_id": doc_id[:100],
                        "clause_type": clause_slug,
                        "col_name": col_name,
                        "effective_date": effective_date[:32],
                        "parties_mentioned": parties,
                    }
                )

    # Round-robin across clause types for deterministic balanced sampling
    selected: list[dict[str, Any]] = []
    slug_order = [slug for _, slug in CUAD_TARGET_CLAUSES]
    pointers = {slug: 0 for slug in slug_order}
    while len(selected) < target_count:
        progressed = False
        for slug in slug_order:
            cands = per_clause_candidates[slug]
            ptr = pointers[slug]
            if ptr < len(cands):
                selected.append(cands[ptr])
                pointers[slug] = ptr + 1
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break

    chunks: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, 1):
        domain = infer_domain(item["text"], "commercial_contract")
        chunks.append(
            {
                "chunk_id": f"cuad_real_{idx:03d}",
                "text": item["text"],
                "source_question_ids": [],
                "metadata": {
                    "corpus_tier": "external_real_clause",
                    "doc_source": "cuad_real",
                    "doc_id": item["doc_id"],
                    "domain": domain,
                    "language": "en",
                    "clause_type": item["clause_type"],
                    "section_path": f"CUAD_v1 > {item['col_name']}",
                    "effective_date": item["effective_date"],
                    "parties_mentioned": item["parties_mentioned"],
                },
            }
        )
    return chunks


def load_contract_nli_chunks(
    cnli_zip: Path,
    *,
    target_count: int = 160,
    existing_texts: set[str],
) -> list[dict[str, Any]]:
    """Sample deduplicated real NDA clauses from ContractNLI contract_nli.zip."""
    seen_hashes: set[str] = {hashlib.md5(t.lower().encode("utf-8")).hexdigest() for t in existing_texts}
    candidates: list[dict[str, Any]] = []

    with zipfile.ZipFile(cnli_zip) as zf:
        jsonl_name = next(n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX"))
        raw_lines = zf.read(jsonl_name).decode("utf-8").splitlines()

    role_markers = ("receiving party", "disclosing party", "recipient", "discloser", "third party", "affiliate", "obligation", "shall not")

    for line in raw_lines:
        obj = json.loads(line)
        premise = normalize_ws(obj.get("premise", ""))
        if not (100 <= len(premise) <= 680):
            continue
        low = premise.lower()
        if not any(m in low for m in role_markers):
            continue
        h = hashlib.md5(low.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        # Extract authentic section number if present at start (e.g., "2.3 Provided that...")
        sec_m = re.match(r"^(\d+(?:\.\d+)*|[a-z]\)|\(\d+\))\s+", premise)
        sec_label = f"Section {sec_m.group(1)}" if sec_m else "NDA Clause"
        doc_hash = hashlib.md5(premise[:80].encode("utf-8")).hexdigest()[:8]

        candidates.append(
            {
                "text": premise,
                "doc_id": f"contractnli_nda_{doc_hash}",
                "section_path": f"ContractNLI > {sec_label}",
                "parties_mentioned": extract_parties(premise),
            }
        )
        if len(candidates) >= target_count:
            break

    chunks: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates, 1):
        chunks.append(
            {
                "chunk_id": f"cnli_real_{idx:03d}",
                "text": item["text"],
                "source_question_ids": [],
                "metadata": {
                    "corpus_tier": "external_real_clause",
                    "doc_source": "contract_nli_real",
                    "doc_id": item["doc_id"],
                    "domain": "nda_confidentiality",
                    "language": "en",
                    "clause_type": "confidentiality_role_clause",
                    "section_path": item["section_path"],
                    "effective_date": "",
                    "parties_mentioned": item["parties_mentioned"],
                },
            }
        )
    return chunks


def build_corpus_v2(
    *,
    benchmark_dir: Path,
    cuad_csv: Path,
    cnli_zip: Path,
    output_dir: Path,
    cuad_count: int = 350,
    cnli_count: int = 160,
) -> dict[str, Any]:
    bench_chunks = load_benchmark_chunks(benchmark_dir)
    existing_texts = {c["text"] for c in bench_chunks}

    cuad_chunks = load_cuad_real_chunks(cuad_csv, target_count=cuad_count, existing_texts=existing_texts)
    existing_texts.update(c["text"] for c in cuad_chunks)

    cnli_chunks = load_contract_nli_chunks(cnli_zip, target_count=cnli_count, existing_texts=existing_texts)

    all_chunks = bench_chunks + cuad_chunks + cnli_chunks
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": "chunk_corpus_v2",
        "description": (
            "Structured Chunk Corpus v2: 490 benchmark contexts enriched with zero-leakage "
            "positioning metadata + real commercial contract clauses from CUAD v1 and ContractNLI."
        ),
        "total_chunks": len(all_chunks),
        "chunks": all_chunks,
    }
    chunks_path = output_dir / "chunks_v2.json"
    chunks_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute corpus statistics
    stats = {
        "schema_version": "chunk_corpus_v2",
        "total_chunks": len(all_chunks),
        "by_tier": dict(Counter(c["metadata"]["corpus_tier"] for c in all_chunks)),
        "by_doc_source": dict(Counter(c["metadata"]["doc_source"] for c in all_chunks)),
        "by_language": dict(Counter(c["metadata"]["language"] for c in all_chunks)),
        "by_domain": dict(Counter(c["metadata"]["domain"] for c in all_chunks)),
        "top_clause_types": dict(Counter(c["metadata"]["clause_type"] for c in all_chunks).most_common(20)),
        "with_parties_mentioned": sum(1 for c in all_chunks if c["metadata"]["parties_mentioned"]),
        "with_effective_date": sum(1 for c in all_chunks if c["metadata"]["effective_date"]),
        "avg_char_len": round(sum(len(c["text"]) for c in all_chunks) / max(1, len(all_chunks)), 1),
    }
    stats_path = output_dir / "corpus_v2_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FinRoleRAG Chunk Corpus v2")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "mini_finrole_eval_enhanced",
    )
    parser.add_argument("--cuad-csv", type=Path, required=True)
    parser.add_argument("--contract-nli-zip", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "chunk_corpus_v2",
    )
    parser.add_argument("--cuad-count", type=int, default=350)
    parser.add_argument("--cnli-count", type=int, default=160)
    args = parser.parse_args()

    stats = build_corpus_v2(
        benchmark_dir=args.benchmark_dir,
        cuad_csv=args.cuad_csv,
        cnli_zip=args.contract_nli_zip,
        output_dir=args.output_dir,
        cuad_count=args.cuad_count,
        cnli_count=args.cnli_count,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
