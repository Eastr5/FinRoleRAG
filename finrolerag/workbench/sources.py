"""Resolve display-only source material without exposing evaluation annotations to retrieval."""

import gzip
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from finrolerag.query.contracts import extract_concrete_entities

SAMPLES = {
    "selfbuilt": ("自建评测样例", "selfbuilt_guarantee_factoring_leasing_qa.json"),
    "cuad": ("CUAD 评测样例", "cuad_contract_role_qa.json"),
    "fr2kg": ("FR2KG 评测样例", "fr2kg_financial_relation_qa.json"),
    "omnieval": ("OmniEval 评测样例", "omnieval_multihop_control_qa.json"),
}
EXTERNAL = {"cuad_real": "CUAD v1", "contract_nli_real": "ContractNLI"}
GUARANTEE = "guarantee_2024"


class UnknownSourceDocument(LookupError):
    """A contract requested by the reader is outside the matched source set."""


def source_label(meta):
    source = meta.get("doc_source")
    if source == GUARANTEE:
        return "担保公告"
    if source in SAMPLES:
        return SAMPLES[source][0]
    return EXTERNAL.get(source, "上市公告" if meta.get("announce_date") else "合同语料")


def segments(text, spans):
    """Split on Python offsets so browser UTF-16 indexing cannot shift a highlight."""
    result, end = [], 0
    for start, stop in spans:
        if start > end:
            result.append({"text": text[end:start], "hit": False})
        result.append({"text": text[start:stop], "hit": True})
        end = stop
    if end < len(text):
        result.append({"text": text[end:], "hit": False})
    return result


def filing_body(parts, selected):
    body, previous, match = "", "", []
    for part in sorted(parts, key=lambda p: p["section"]):
        text = part["text"]
        first = text.partition("\n")[0]
        # The filing builder carries one sentence forward unless the previous
        # chunk consisted of just one (already over-length) sentence.
        if "\n" in previous and first == previous.rpartition("\n")[2]:
            start = len(body) - len(first)
            body += text[len(first) :]
        else:
            if body:
                body += "\n"
            start = len(body)
            body += text
        if part["chunk_id"] == selected:
            match = [(start, start + len(text))]
        previous = text
    return segments(body, match)


@lru_cache(maxsize=12)
def sample_contexts(path: Path):
    rows = json.loads(path.read_text("utf-8"))
    if isinstance(rows, dict):
        rows = rows["questions"]
    return {r["id"]: r["context"] for r in rows if r.get("id") and r.get("context")}


@lru_cache(maxsize=2)
def source_bundle(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def loan_roles(text):
    if "委托贷款" not in text:
        return []
    names = sorted(extract_concrete_entities(text), key=len, reverse=True)
    if not names:
        return []
    party = "(?:" + "|".join(map(re.escape, names)) + ")"
    match = re.search(rf"({party})受({party})(?:的)?委托[，,\s]*向({party})发放委托贷款", text)
    if not match:
        return []
    bank, principal, borrower = match.groups()
    return [
        {"role": role, "name": name}
        for role, name in (("委托方", principal), ("受托放款银行", bank), ("借款方", borrower))
    ]


def origin(data, chunk, parts, document=None):
    meta, text = chunk["metadata"], chunk["text"]
    collection = meta.get("doc_source")
    result = {
        "label": source_label(meta),
        "kind": "excerpt",
        "title": meta.get("section_path") or meta["doc_id"],
        "record": meta["doc_id"],
        "note": "当前仅能核对入库片段。",
        "choices": [],
        "links": [],
        "roles": [],
        "segments": [{"text": text, "hit": True}],
    }
    if collection == GUARANTEE:
        return guarantee_origin(data, chunk, result)
    if meta.get("announce_date"):
        result.update(
            kind="document",
            title=meta.get("title") or meta["doc_id"],
            record=f"ChFinAnn · Data/test.json · {meta['doc_id']}",
            note="按公告顺序显示 ChFinAnn 收录的正文，合并了相邻切块的重叠句。",
            segments=filing_body(parts, chunk["chunk_id"]),
        )
        identifier = re.fullmatch(r"(?:SH|SZ|BJ)\d{6}_(\d{4}-\d{2}-\d{2})_(\d+)", meta["doc_id"])
        if identifier:
            day, number = identifier.groups()
            result["links"].append(
                {
                    "label": "巨潮资讯 · 公告 PDF",
                    "url": f"https://static.cninfo.com.cn/finalpage/{day}/{number}.PDF",
                }
            )
        return result

    if collection in SAMPLES:
        filename = SAMPLES[collection][1]
        path = data / "mini_finrole_eval_enhanced" / filename
        if path.is_file():
            contexts = sample_contexts(path)
            for qid in chunk.get("source_question_ids", []):
                context = contexts.get(qid, "")
                if context.strip() != text:
                    continue
                start = context.index(text)
                roles = loan_roles(context)
                note = "下文是这条评测样例的完整上下文。"
                if (
                    roles
                    and re.fullmatch(r"[^。]+委托贷款。?", context.strip())
                    and any(re.fullmatch(r"[甲乙丙丁戊己庚辛壬癸]公司", r["name"]) for r in roles)
                ):
                    note = "样例使用公司代称，源记录未附真实名称对照。"
                result.update(
                    kind="context",
                    title="委托贷款的三方关系" if roles else f"{source_label(meta)} · {qid}",
                    roles=roles,
                    record=f"mini_finrole_eval_enhanced/{filename} · {qid} · context",
                    note=note,
                    segments=segments(context, [(start, start + len(text))]),
                )
                break
        return result

    path = data / "chunk_corpus_v2/source_documents.json.gz"
    if collection not in EXTERNAL or not path.is_file():
        return result
    bundle = source_bundle(path)
    entry = bundle["chunks"].get(chunk["chunk_id"])
    if not entry or (
        entry.get("collection") != collection
        or entry.get("doc_id") != meta["doc_id"]
        or entry["sha256"] != hashlib.sha256(text.encode()).hexdigest()
    ):
        return result
    matches = entry["matches"]
    docs = bundle["documents"]
    if len(matches) > 1:
        result["choices"] = [
            {"id": m["document"], "title": docs[m["document"]]["title"]} for m in matches
        ]
        result["note"] = (
            "同一段文字出现在多份合同中。选择一份可核对该处原文，入库记录无法确定唯一来源。"
        )
        if not document:
            result["kind"] = "ambiguous"
            return result
    selected = next((m for m in matches if not document or m["document"] == document), None)
    if selected is None:
        raise UnknownSourceDocument(document)
    record = docs[selected["document"]]
    if len(matches) == 1:
        result["note"] = "下文为数据集收录的合同全文。"
    if len(selected["spans"]) > 1:
        result["note"] += " 摘录中的省略部分已在正文展开，高亮标出实际入库的文字。"
    result.update(
        kind="document",
        title=record["title"],
        record=f"{EXTERNAL[collection]} · {selected['document']}",
        selected_document=selected["document"],
        segments=segments(record["text"], selected["spans"]),
    )
    if urlsplit(record["url"] or "").scheme in {"http", "https"}:
        result["links"].append({"label": "发布机构原件", "url": record["url"]})
    return result


def guarantee_origin(data, chunk, result):
    """2024 guarantee filings: the cleaned body the chunks were cut from, with the chunk highlighted."""
    path = data / "guarantee_2024/documents.json.gz"
    meta = chunk["metadata"]
    doc = source_bundle(path).get(meta["doc_id"]) if path.is_file() else None
    span = doc["spans"].get(chunk["chunk_id"]) if doc else None
    if not span:
        return result
    result.update(
        kind="document",
        title=doc["title"],
        record=f"巨潮资讯 · {meta['doc_id']}",
        note="显示由公告 PDF 提取并合并断行后的正文；表格按提取顺序排列，各列可能交错。",
        segments=segments(doc["body"], [tuple(span)]),
    )
    if urlsplit(doc["url"] or "").scheme in {"http", "https"}:
        result["links"].append({"label": "巨潮资讯 · 公告原文", "url": doc["url"]})
    return result

