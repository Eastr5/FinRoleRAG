#!/usr/bin/env python3
"""Build a realistic Chinese financial long-announcement RAG benchmark from ChFinAnn.

Constructs a ~1,000-chunk corpus of real A-share listed company disclosures
(EquityPledge / EquityFreeze / EquityRepurchase) from EMNLP 2019 ChFinAnn
(Data/test.json), with:
  1. Realistic sentence-boundary chunking (350-550 chars, 1-sentence overlap)
     leaving raw body chunks unmodified (preserving real cross-paragraph
     coreference like "本公司"/"控股股东").
  2. Zero-leakage ingestion-time metadata parsed strictly from raw header lines
     and filing dates (never touching gold event dictionaries).
  3. 150 unambiguous real multi-party financial role questions grounded in
     official human-annotated ChFinAnn event records, plus same-company
     multi-date sibling filings as realistic hard distractors.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "real_finann_bench"

_SHORT_NAME_RE = re.compile(
    r"(?:证券简称|股票简称|公司简称)[：:]\s*([\u4e00-\u9fa5A-Za-z0-9\*]{2,8}?)"
    r"(?=\s|公告|编号|证券|股票|代码|，|,|。|；|;|$)"
)
_FULL_NAME_RE = re.compile(
    r"([\u4e00-\u9fa5]{2,22}(?:集团股份有限公司|股份有限公司|有限责任公司|集团有限公司))"
)
_ORG_ENTITY_RE = re.compile(
    r"([\u4e00-\u9fa5]{2,24}(?:股份有限公司|有限责任公司|有限公司|证券|银行|信托|法院|人民法院|合伙企业|基金))"
)


def parse_raw_header(doc_id: str, sentences: List[str]) -> Dict[str, str]:
    """Extract ingestion-time metadata strictly from raw filing ID and header lines."""
    parts = doc_id.split("_")
    stock_code = parts[0] if len(parts) >= 2 else ""
    ann_date = parts[1] if len(parts) >= 2 else ""
    header = " ".join(sentences[:5])

    m_short = _SHORT_NAME_RE.search(header)
    m_full = _FULL_NAME_RE.search(header)
    short_name = m_short.group(1).strip() if m_short else ""
    # Handle A+B concatenated short names like "鹏起科技鹏起B股"
    if "B股" in short_name and len(short_name) > 4:
        short_name = re.sub(r"[\u4e00-\u9fa5A-Za-z0-9]{1,4}B股$", "", short_name)
    full_name = m_full.group(1).strip() if m_full else ""

    title = ""
    for s in sentences[:4]:
        st = s.strip()
        if "公告" in st and "本公司及董事会" not in st and "证券代码" not in st and len(st) <= 80:
            title = st
            break
    if not title and len(sentences) > 1:
        title = sentences[1].strip()[:80]

    # Infer broad event category strictly from title text (zero label leakage)
    if "冻结" in title:
        event_cat = "股权冻结"
    elif "质押" in title:
        event_cat = "股权质押"
    elif "回购" in title:
        event_cat = "股份回购"
    elif "增持" in title or "减持" in title:
        event_cat = "股东增减持"
    else:
        event_cat = "其他公告"

    return {
        "doc_id": doc_id,
        "stock_code": stock_code,
        "company_short": short_name,
        "company_full": full_name,
        "announce_date": ann_date,
        "title": title,
        "event_category": event_cat,
    }


def extract_doc_entities_from_raw(text: str, header_meta: Dict[str, str]) -> List[str]:
    """Generic regex entity extraction from raw text at ingestion time (no gold labels)."""
    found: List[str] = []
    seen = set()

    def _add(val: str) -> None:
        v = val.strip()
        if len(v) >= 2 and v not in seen:
            seen.add(v)
            found.append(v)

    if header_meta.get("company_short"):
        _add(header_meta["company_short"])
    if header_meta.get("company_full"):
        _add(header_meta["company_full"])
    if header_meta.get("stock_code"):
        _add(header_meta["stock_code"])
        digits = re.sub(r"\D", "", header_meta["stock_code"])
        if len(digits) == 6:
            _add(digits)

    for m in _ORG_ENTITY_RE.findall(text):
        # Trim common leading noise verbs/particles
        cleaned = re.sub(r"^(?:关于|收到|获悉|近日|本公司|公司|与|向|将|被|在|由|经|对|根据|及其|及|和|的)+", "", m)
        if 3 <= len(cleaned) <= 28:
            _add(cleaned)
    return found[:30]


def chunk_sentences(
    sentences: List[str],
    target_chars: int = 420,
    max_chars: int = 560,
    overlap_sents: int = 1,
) -> List[str]:
    """Split a long announcement into realistic chunks along sentence boundaries."""
    clean_sents = [s.strip() for s in sentences if s and s.strip()]
    if not clean_sents:
        return []

    chunks: List[str] = []
    i = 0
    n = len(clean_sents)
    while i < n:
        buf: List[str] = []
        length = 0
        j = i
        while j < n:
            s = clean_sents[j]
            if buf and length + len(s) > max_chars:
                break
            buf.append(s)
            length += len(s)
            j += 1
            if length >= target_chars:
                break
        chunks.append("\n".join(buf))
        if j >= n:
            break
        # Advance with 1-sentence overlap while guaranteeing progress
        next_i = max(i + 1, j - overlap_sents)
        i = next_i
    return chunks


def format_cn_date(iso_date: str) -> str:
    m = re.match(r"(\d{4})-0?(\d{1,2})-0?(\d{1,2})", iso_date)
    if not m:
        return iso_date
    return f"{m.group(1)}年{int(m.group(2))}月{int(m.group(3))}日"


def build_benchmark(zip_path: Path, out_dir: Path, seed: int = 42, target_chunks: int = 1000) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        raw_docs = json.loads(zf.read("Data/test.json").decode("utf-8"))

    # Index all valid docs (>= 550 chars, clean header)
    parsed_docs: Dict[str, Dict[str, Any]] = {}
    by_stock: Dict[str, List[str]] = collections.defaultdict(list)

    for did, obj in raw_docs:
        sents = obj.get("sentences", [])
        full_text = "\n".join(s.strip() for s in sents if s and s.strip())
        if len(full_text) < 550 or len(full_text) > 4800:
            continue
        meta = parse_raw_header(did, sents)
        if not (meta["company_short"] and meta["company_full"] and meta["announce_date"]):
            continue
        # Reject awkward/broken short names
        if len(meta["company_short"]) < 2 or "公告" in meta["company_short"]:
            continue
        parsed_docs[did] = {
            "doc_id": did,
            "sentences": sents,
            "full_text": full_text,
            "header_meta": meta,
            "events": obj.get("recguid_eventname_eventdict_list", []),
        }
        by_stock[meta["stock_code"]].append(did)

    # Filter unambiguous target candidates
    pledge_cands: List[Dict[str, Any]] = []
    freeze_cands: List[Dict[str, Any]] = []
    repurchase_cands: List[Dict[str, Any]] = []

    for did, doc in parsed_docs.items():
        evs = doc["events"]
        ft = doc["full_text"]
        title = doc["header_meta"]["title"]
        sc = doc["header_meta"]["stock_code"]
        sibling_cnt = len(by_stock[sc])

        ep = [e[2] for e in evs if e[1] == "EquityPledge"]
        ef = [e[2] for e in evs if e[1] == "EquityFreeze"]
        er = [e[2] for e in evs if e[1] == "EquityRepurchase"]

        # Only pick documents whose chunking yields >= 2 chunks (true multi-chunk long docs!)
        test_chunks = chunk_sentences(doc["sentences"])
        if len(test_chunks) < 2:
            continue

        if len(ep) == 1:
            ev = ep[0]
            pledger = (ev.get("Pledger") or "").strip()
            pledgee = (ev.get("Pledgee") or "").strip()
            shares = (ev.get("PledgedShares") or "").strip()
            if (
                pledger
                and pledgee
                and shares
                and len(pledgee) >= 4
                and pledger in ft
                and pledgee in ft
                and shares in ft
                and pledger != pledgee
            ):
                is_release = bool(ev.get("ReleasedDate")) or (
                    "解除质押" in title
                    and "再质押" not in title
                    and "补充质押" not in title
                    and "及质押" not in title
                    and "续质押" not in title
                )
                is_pure_pledge = (not ev.get("ReleasedDate")) and ("解除" not in title)
                if is_pure_pledge or is_release:
                    has_bank = "银行" in pledgee
                    pledge_cands.append({
                        "doc_id": did,
                        "action": "release" if is_release else "pledge",
                        "event": ev,
                        "has_bank": has_bank,
                        "sibling_cnt": sibling_cnt,
                        "n_chunks": len(test_chunks),
                    })

        if len(ef) == 1:
            ev = ef[0]
            holder = (ev.get("EquityHolder") or "").strip()
            court = (ev.get("LegalInstitution") or "").strip()
            shares = (ev.get("FrozeShares") or "").strip()
            if (
                holder
                and court
                and shares
                and len(court) >= 4
                and holder in ft
                and court in ft
                and shares in ft
                and "解除" not in title
                and not ev.get("UnfrozeDate")
            ):
                freeze_cands.append({
                    "doc_id": did,
                    "event": ev,
                    "sibling_cnt": sibling_cnt,
                    "n_chunks": len(test_chunks),
                })

        if len(er) == 1:
            ev = er[0]
            shares = (ev.get("RepurchasedShares") or "").strip()
            amount = (ev.get("RepurchaseAmount") or "").strip()
            if shares and amount and shares in ft and amount in ft:
                repurchase_cands.append({
                    "doc_id": did,
                    "event": ev,
                    "sibling_cnt": sibling_cnt,
                    "n_chunks": len(test_chunks),
                })

    # Prioritize multi-filing stocks and bank pledgees while keeping stock diversity (max 2 target Qs per stock)
    rng.shuffle(pledge_cands)
    pledge_cands.sort(key=lambda x: (x["sibling_cnt"] >= 2, x["has_bank"], x["n_chunks"] >= 3), reverse=True)
    rng.shuffle(freeze_cands)
    freeze_cands.sort(key=lambda x: (x["sibling_cnt"] >= 2, x["n_chunks"] >= 3), reverse=True)
    rng.shuffle(repurchase_cands)
    repurchase_cands.sort(key=lambda x: (x["sibling_cnt"] >= 2, x["n_chunks"] >= 3), reverse=True)

    def pick_diverse(cands: List[Dict[str, Any]], limit: int, max_per_stock: int = 2) -> List[Dict[str, Any]]:
        picked = []
        used_stock = collections.Counter()
        used_doc = set()
        for c in cands:
            sc = parsed_docs[c["doc_id"]]["header_meta"]["stock_code"]
            if c["doc_id"] in used_doc or used_stock[sc] >= max_per_stock:
                continue
            picked.append(c)
            used_stock[sc] += 1
            used_doc.add(c["doc_id"])
            if len(picked) >= limit:
                break
        return picked

    sel_pledge = pick_diverse(pledge_cands, 90, max_per_stock=2)
    sel_freeze = pick_diverse(freeze_cands, 35, max_per_stock=2)
    sel_repurchase = pick_diverse(repurchase_cands, 25, max_per_stock=2)

    # Assemble corpus documents:
    # 1) All 150 target documents
    # 2) Same-company sibling filings (up to 3 per stock) to create realistic multi-date / multi-bank collisions
    # 3) Additional random real filings until total chunks >= target_chunks
    selected_doc_ids: List[str] = []
    seen_docs = set()

    def _add_doc(did: str) -> None:
        if did not in seen_docs and did in parsed_docs:
            seen_docs.add(did)
            selected_doc_ids.append(did)

    for grp in (sel_pledge, sel_freeze, sel_repurchase):
        for item in grp:
            _add_doc(item["doc_id"])

    # Add same-company sibling filings (different dates/events of the exact same listed companies!)
    target_stocks = sorted({parsed_docs[d]["header_meta"]["stock_code"] for d in selected_doc_ids})
    sibling_added = 0
    for sc in target_stocks:
        sibs = [d for d in by_stock[sc] if d not in seen_docs]
        rng.shuffle(sibs)
        for sd in sibs[:3]:
            _add_doc(sd)
            sibling_added += 1

    # Materialize chunks for current docs and top up to ~target_chunks with other pledge/freeze filings
    chunks: List[Dict[str, Any]] = []
    doc_to_chunks: Dict[str, List[Dict[str, Any]]] = {}

    def _materialize_doc(did: str) -> int:
        doc = parsed_docs[did]
        meta = doc["header_meta"]
        doc_ents = extract_doc_entities_from_raw(doc["full_text"], meta)
        raw_slices = chunk_sentences(doc["sentences"])
        created = []
        for idx, sl in enumerate(raw_slices):
            cid = f"finann_{did}_c{idx:02d}"
            c_obj = {
                "chunk_id": cid,
                "doc_id": did,
                "text": sl,
                "metadata": {
                    "doc_id": did,
                    "stock_code": meta["stock_code"],
                    "company_short": meta["company_short"],
                    "company_full": meta["company_full"],
                    "announce_date": meta["announce_date"],
                    "title": meta["title"],
                    "event_category": meta["event_category"],
                    "chunk_index": idx,
                    "total_chunks": len(raw_slices),
                    "doc_entities": doc_ents,
                    "language": "zh",
                },
            }
            chunks.append(c_obj)
            created.append(c_obj)
        doc_to_chunks[did] = created
        return len(created)

    for did in selected_doc_ids:
        _materialize_doc(did)

    # Top up to target_chunks with additional real filings (preferring EquityPledge/EquityFreeze for realistic density)
    remaining_dids = [d for d in parsed_docs if d not in seen_docs]
    rng.shuffle(remaining_dids)
    remaining_dids.sort(
        key=lambda d: parsed_docs[d]["header_meta"]["event_category"] in ("股权质押", "股权冻结"),
        reverse=True,
    )
    for did in remaining_dids:
        if len(chunks) >= target_chunks:
            break
        _add_doc(did)
        _materialize_doc(did)

    # Build 150 unambiguous questions with verified evidence chunk IDs
    questions: List[Dict[str, Any]] = []

    def _find_evidence_chunks(did: str, must_terms: List[str]) -> List[str]:
        c_list = doc_to_chunks[did]
        exact = [c["chunk_id"] for c in c_list if all(t in c["text"] for t in must_terms if t)]
        if exact:
            return exact
        # Union of chunks covering any required evidence term
        union = [c["chunk_id"] for c in c_list if any(t in c["text"] for t in must_terms if t)]
        return union or [c["chunk_id"] for c in c_list]

    # 1) EquityPledge: 60 forward (ask Pledgee + shares), 30 reverse (ask Pledger + shares)
    for idx, item in enumerate(sel_pledge):
        did = item["doc_id"]
        doc = parsed_docs[did]
        meta = doc["header_meta"]
        ev = item["event"]
        cn_date = format_cn_date(meta["announce_date"])
        act_cn = "解除质押" if item["action"] == "release" else "股份质押"
        act_verb = "解除质押" if item["action"] == "release" else "质押"
        pledger = ev["Pledger"].strip()
        pledgee = ev["Pledgee"].strip()
        shares = ev["PledgedShares"].strip()

        if idx < 60:
            q_type = "pledge_ask_pledgee"
            q_text = (
                f"在{meta['company_short']}{cn_date}披露的{act_cn}公告中，"
                f"股东{pledger}本次{act_verb}对应的质权人（金融机构）是哪家？涉及多少股？"
            )
            answer = f"质权人为{pledgee}，涉及股数为{shares}。"
            target_entity = pledgee
            given_entity = pledger
            ev_chunks = _find_evidence_chunks(did, [pledgee, shares])
        else:
            q_type = "pledge_ask_pledger"
            q_text = (
                f"在{meta['company_short']}{cn_date}披露的{act_cn}公告中，"
                f"向{pledgee}办理本次股份{act_verb}的出质股东（质押人）是谁？涉及多少股？"
            )
            answer = f"出质股东（质押人）为{pledger}，涉及股数为{shares}。"
            target_entity = pledger
            given_entity = pledgee
            ev_chunks = _find_evidence_chunks(did, [pledger, shares])

        questions.append({
            "id": f"realfinann_pledge_{idx + 1:03d}",
            "category": q_type,
            "event_type": "EquityPledge",
            "action": item["action"],
            "question": q_text,
            "answer": answer,
            "gold_doc_id": did,
            "gold_evidence_chunk_ids": ev_chunks,
            "gold_fields": {
                "company_short": meta["company_short"],
                "company_full": meta["company_full"],
                "stock_code": meta["stock_code"],
                "announce_date": meta["announce_date"],
                "target_role_entity": target_entity,
                "given_role_entity": given_entity,
                "target_numeric": shares,
                "pledger": pledger,
                "pledgee": pledgee,
            },
            "same_stock_docs_in_corpus": sum(
                1 for d in selected_doc_ids if parsed_docs[d]["header_meta"]["stock_code"] == meta["stock_code"]
            ),
        })

    # 2) EquityFreeze: 35 questions (ask LegalInstitution + FrozeShares)
    for idx, item in enumerate(sel_freeze):
        did = item["doc_id"]
        doc = parsed_docs[did]
        meta = doc["header_meta"]
        ev = item["event"]
        cn_date = format_cn_date(meta["announce_date"])
        holder = ev["EquityHolder"].strip()
        court = ev["LegalInstitution"].strip()
        shares = ev["FrozeShares"].strip()

        q_text = (
            f"在{meta['company_short']}{cn_date}披露的股权冻结公告中，"
            f"对股东{holder}所持股份实施司法冻结的法院/司法机构是哪家？冻结了多少股？"
        )
        answer = f"实施司法冻结的机构为{court}，冻结股数为{shares}。"
        ev_chunks = _find_evidence_chunks(did, [court, shares])

        questions.append({
            "id": f"realfinann_freeze_{idx + 1:03d}",
            "category": "freeze_ask_court",
            "event_type": "EquityFreeze",
            "action": "freeze",
            "question": q_text,
            "answer": answer,
            "gold_doc_id": did,
            "gold_evidence_chunk_ids": ev_chunks,
            "gold_fields": {
                "company_short": meta["company_short"],
                "company_full": meta["company_full"],
                "stock_code": meta["stock_code"],
                "announce_date": meta["announce_date"],
                "target_role_entity": court,
                "given_role_entity": holder,
                "target_numeric": shares,
                "equity_holder": holder,
                "legal_institution": court,
            },
            "same_stock_docs_in_corpus": sum(
                1 for d in selected_doc_ids if parsed_docs[d]["header_meta"]["stock_code"] == meta["stock_code"]
            ),
        })

    # 3) EquityRepurchase: 25 control questions (no counterparty role)
    for idx, item in enumerate(sel_repurchase):
        did = item["doc_id"]
        doc = parsed_docs[did]
        meta = doc["header_meta"]
        ev = item["event"]
        cn_date = format_cn_date(meta["announce_date"])
        shares = ev["RepurchasedShares"].strip()
        amount = ev["RepurchaseAmount"].strip()

        q_text = (
            f"在{meta['company_short']}{cn_date}披露的股份回购公告中，"
            f"公司回购的股份数量是多少？支付总金额是多少？"
        )
        answer = f"公司回购股份数量为{shares}，支付总金额为{amount}。"
        ev_chunks = _find_evidence_chunks(did, [shares, amount])

        questions.append({
            "id": f"realfinann_repurchase_{idx + 1:03d}",
            "category": "repurchase_control",
            "event_type": "EquityRepurchase",
            "action": "repurchase",
            "question": q_text,
            "answer": answer,
            "gold_doc_id": did,
            "gold_evidence_chunk_ids": ev_chunks,
            "gold_fields": {
                "company_short": meta["company_short"],
                "company_full": meta["company_full"],
                "stock_code": meta["stock_code"],
                "announce_date": meta["announce_date"],
                "target_role_entity": "",
                "given_role_entity": meta["company_full"],
                "target_numeric": shares,
                "target_amount": amount,
            },
            "same_stock_docs_in_corpus": sum(
                1 for d in selected_doc_ids if parsed_docs[d]["header_meta"]["stock_code"] == meta["stock_code"]
            ),
        })

    # Check how often the target evidence chunk lacks company_short/announce_date in raw text (true cross-chunk coreference!)
    missing_short_in_ev = 0
    missing_date_in_ev = 0
    for q in questions:
        ev_cids = set(q["gold_evidence_chunk_ids"])
        ev_texts = [c["text"] for c in doc_to_chunks[q["gold_doc_id"]] if c["chunk_id"] in ev_cids]
        sn = q["gold_fields"]["company_short"]
        fn = q["gold_fields"]["company_full"]
        dt = q["gold_fields"]["announce_date"]
        if all((sn not in t and fn not in t) for t in ev_texts):
            missing_short_in_ev += 1
        if all((dt not in t and format_cn_date(dt) not in t) for t in ev_texts):
            missing_date_in_ev += 1

    stats = {
        "source": "ChFinAnn (EMNLP 2019 Doc2EDAG, Data/test.json — real Chinese A-share listed company announcements)",
        "seed": seed,
        "total_docs": len(selected_doc_ids),
        "same_company_sibling_docs_added": sibling_added,
        "total_chunks": len(chunks),
        "avg_chunk_chars": round(sum(len(c["text"]) for c in chunks) / max(len(chunks), 1), 1),
        "avg_chunks_per_doc": round(len(chunks) / max(len(selected_doc_ids), 1), 2),
        "total_questions": len(questions),
        "question_breakdown": dict(collections.Counter(q["category"] for q in questions)),
        "questions_with_same_stock_distractors": sum(1 for q in questions if q["same_stock_docs_in_corpus"] >= 2),
        "evidence_chunks_missing_company_name_in_raw_text": missing_short_in_ev,
        "evidence_chunks_missing_announce_date_in_raw_text": missing_date_in_ev,
        "doc_category_breakdown": dict(
            collections.Counter(parsed_docs[d]["header_meta"]["event_category"] for d in selected_doc_ids)
        ),
    }

    (out_dir / "chunks.json").write_text(
        json.dumps({"stats": stats, "chunks": chunks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "questions.json").write_text(
        json.dumps({"stats": stats, "questions": questions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== Built RealFinAnn-RAG Benchmark ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path(r"C:\Users\张世昌\.gemini\antigravity\brain\1ae8a0ff-461d-4b55-8d99-6269a4a294b5\scratch\Doc2EDAG_Data.zip"),
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-chunks", type=int, default=1000)
    args = parser.parse_args()
    build_benchmark(args.zip_path, args.out_dir, args.seed, args.target_chunks)


if __name__ == "__main__":
    main()
