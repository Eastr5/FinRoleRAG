"""Step 16: freeze the guarantee benchmark and report its metrics offline.

build   merge the six question files (usable questions only) into work/guarantee_bench_v1.json.
        Each question carries its source file, how it was made, the company batch, a coarse
        type group, and the source events resolved from the verified-event file it came from,
        so the benchmark does not depend on event ids.
report / rescore  recompute retrieval and answer metrics from stored runs (no API calls) and write
        work/bench_report.md. Defaults to the 30-company run:
        work/arch_retrieval.json + work/arch_answers_claude-haiku-5-5.json
        The default report also refreshes the score panel in the adjacent H_architecture.html, if present.

Usage: python -X utf8 s16_bench.py <work_dir> build
       python -X utf8 s16_bench.py <work_dir> report [retrieval.json] [answers.json]
The compact chunk index resolves the archived positions without downloading the corpus.
"""
from __future__ import annotations

import argparse
import collections as C
import hashlib
import json
import sys
from pathlib import Path

from guarantee_questions import read_json, review_questions
from guarantee_scoring import score_answer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finrolerag.tracking.cache import fingerprint

# question file -> (how it was made, verified-event file its source_events index into)
SOURCES = {
    "questions.json": ("人工出题（第 1 轮）", None),
    "questions_v2.json": ("模板出题，DeepSeek-v4-flash + Qwen 交叉核验（第 3 轮）", "events_verified.json"),
    "questions_v3.json": ("人工出题：多方结构（第 5 轮）", None),
    "questions_b2.json": ("模板出题，Haiku 5.5 + GPT-6.2-sol 交叉核验（第 7 轮）", "events_verified_b2.json"),
    "questions_agg.json": ("模板出题，放宽窗口规则的跨期汇总（第 8 轮）", "events_verified_b2.json"),
    "questions_b3.json": ("模板出题，Haiku 5.5 + GPT-6.2-sol 交叉核验（第 8 轮）", "events_verified_b3.json"),
}
EVENT_FIELDS = ["doc_id", "date", "事项类型", "担保方", "被担保方", "债权人", "金额", "担保方式", "原文"]
# The six v1 sources reference these ordered event lists by position (e.g. e056).
EVENT_SNAPSHOTS = {
    "events_verified.json": (246, "5d8dcf6838a6e30994d55217bb96bcb89c17d519dcd640bdae1a570fc33f7242"),
    "events_verified_b2.json": (403, "da89926b2b15f44ab7c3b9408350322c2f3e22ca95160be0360184ae26b5da03"),
    "events_verified_b3.json": (835, "dd09c905bf06ace751be4fd0f217a6ea4f831b767c7c35ba04ce19f33e926958"),
}
VARIANTS = ["A_base", "B_k10", "C_doccap", "D_scope", "E_scope_cov", "F_dual", "G_dual_cov", "H_party_cov", "I_party_dual"]


def batch_of(work, code: str) -> int:
    for b, f in ((2, "companies_batch2.json"), (3, "companies_batch3.json")):
        if code in json.loads((work / f).read_text(encoding="utf-8")):
            return b
    return 1


def type_group(q: dict, set_name: str) -> str:
    if set_name == "questions_v3.json":
        return "多方结构"
    if q["type"] in ("跨期汇总", "跨期求和", "跨公告汇总", "跨公告时间线", "跨公告多跳"):
        return "跨公告"
    if q["type"] in ("角色方向", "角色转换", "同名串笔", "额度调剂"):
        return "角色与结构"
    return "单公告"


def subject_report(bench, labels, saved, alias_table):
    from guarantee_names import normalized
    from guarantee_scope import company_aliases, rule_borrowers
    aliases = company_aliases(alias_table)
    by_id = {row["qid"]: row for row in labels}
    slices = {"s9": [q for q in bench if q["set"] == "questions.json"],
              "batch3": [q for q in bench if q["batch"] == 3]}
    if len(by_id) != len(labels) or set(by_id) != {q["qid"] for rows in slices.values() for q in rows}:
        raise ValueError("Borrower labels must cover every s9 and batch-3 question exactly once")
    result = {}
    for group, questions in slices.items():
        metrics = {method: {"exact": 0, "questions": len(questions), "errors": []} for method in ("rule", "candidate")}
        for q in questions:
            qid, text = q["qid"], q["question"]
            if by_id[qid]["question"] != text or saved["questions"].get(qid) != text:
                raise ValueError(f"Missing or changed borrower question: {qid}")
            gold = {normalized(name) for name in by_id[qid]["borrowers"]}
            candidates = saved["scopes"].get(qid, {}).get("borrowers")
            if not isinstance(candidates, list) or any(not isinstance(name, str) for name in candidates):
                raise ValueError(f"Missing borrower prediction: {qid}")
            for method, names in (("rule", rule_borrowers(text, aliases)), ("candidate", candidates)):
                got = {normalized(name) for name in names}
                if got == gold:
                    metrics[method]["exact"] += 1
                else:
                    metrics[method]["errors"].append({"qid": qid, "missing": sorted(gold - got), "extra": sorted(got - gold)})
        result[group] = metrics
    return result


def build(work):
    meta = {d["doc_id"]: d for d in json.loads((work / "doc_meta.json").read_text(encoding="utf-8"))}
    snapshots = {}
    for name, (length, digest) in EVENT_SNAPSHOTS.items():
        rows = read_json(work / name)["events"]
        if fingerprint([[e.get(k) for k in EVENT_FIELDS] for e in rows[:length]]) != digest:
            raise ValueError(f"{name} differs from the ordered snapshot used by v1 question event indices")
        snapshots[name] = rows
    bench, seen = [], set()
    for f, (origin, ev_file) in SOURCES.items():
        events = snapshots.get(ev_file)
        for q in json.loads((work / f).read_text(encoding="utf-8")):
            if q.get("exclude_reason"):
                continue
            assert q["qid"] not in seen, q["qid"]
            seen.add(q["qid"])
            docs = sorted({c.rsplit("_c", 1)[0] for h in q["hops"] for c in h["gold_chunks"]})
            codes = sorted({meta[d]["code"] for d in docs})
            item = {
                "qid": q["qid"], "set": f, "origin": origin, "batch": max(batch_of(work, c) for c in codes),
                "companies": sorted({meta[d]["company"] for d in docs}),
                "type": q["type"], "type_group": type_group(q, f), "scenario": q.get("scenario", ""),
                "question": q["question"], "answer": q["answer"], "key_points": q["key_points"],
                "hops": q["hops"], "gold_docs": docs,
            }
            for k in ("gold_relations", "answer_value", "event_amounts", "amount_creditors", "distractor_filings", "manual_fix"):
                if k in q:
                    item[k] = q[k]
            if events is not None and q.get("source_events"):
                sources = {eid: {k: events[int(eid[1:])].get(k) for k in EVENT_FIELDS} for eid in q["source_events"]}
                if set(sources) != {h["event"] for h in q["hops"]}:
                    raise ValueError(f"{q['qid']}: hops differ from the frozen source events")
                for hop in q["hops"]:
                    event = sources[hop["event"]]
                    evidence_docs = {cid.rsplit("_c", 1)[0] for cid in hop["gold_chunks"]}
                    if event["date"] != hop["doc_date"] or evidence_docs != {event["doc_id"]}:
                        raise ValueError(f"{q['qid']}: evidence for {hop['event']} must come from {event['doc_id']}")
                item["source_events"] = list(sources.values())
                if q["type"] == "跨期汇总":
                    item["event_amounts"] = [e["金额"] for e in item["source_events"]]
            bench.append(item)
    review_questions(work, bench)
    path = work / "guarantee_bench_v1.json"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(bench, handle, ensure_ascii=False, indent=1)
    print(f"{len(bench)} questions -> {path.name}")
    for key in ("set", "batch", "type_group"):
        print(f"  by {key}:", dict(C.Counter(q[key] for q in bench)))


def load_retrieval(work, path, legacy_chunks=None):
    payload = read_json(path)
    retrieved = payload["retrieved"]
    ids = [i for row in retrieved.values() for indices in row.values() for i in indices]
    if all(isinstance(i, str) for i in ids):
        return payload
    manifest_path = work / "arch_chunk_index.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest in manifest.get("retrieval_sha256", {}).values():
        chunk_ids = [f"{doc}_c{i:02d}" for doc, count in manifest["filing_chunk_counts"] for i in range(count)]
    elif legacy_chunks is not None:
        chunk_ids = [c["chunk_id"] for c in read_json(legacy_chunks)]
    else:
        raise ValueError("Unrecognized positional retrieval file; supply its original --legacy-chunks path")
    if not all(type(i) is int and 0 <= i < len(chunk_ids) for i in ids):
        raise ValueError("Invalid positional chunk index")
    payload["retrieved"] = {qid: {v: [chunk_ids[i] for i in indices] for v, indices in row.items()}
                            for qid, row in retrieved.items()}
    return payload


def rescore(bench, saved, records, expected_variants=None, repeats=None):
    by_q = {q["qid"]: q for q in bench}
    variants = expected_variants or [v for v in VARIANTS if any(r["variant"] == v for r in records)]
    repetitions = set(range(repeats)) if repeats is not None else {r["rep"] for r in records}
    expected = {(qid, v, r) for qid in by_q for v in variants for r in repetitions}
    actual = {(r["qid"], r["variant"], r["rep"]) for r in records}
    if not repetitions or not expected or actual != expected or len(actual) != len(records):
        raise ValueError("Missing, duplicate or unexpected question/variant/repetition in the saved answers")
    results = []
    for r in records:
        q = by_q[r["qid"]]
        hits = saved["retrieved"][q["qid"]][r["variant"]]
        if saved.get("questions", {}).get(q["qid"], q["question"]) != q["question"]:
            raise ValueError(f"Question changed since retrieval: {q['qid']}")
        if "input_hash" in r and r["input_hash"] != fingerprint(q["question"], hits):
            raise ValueError(f"Answer belongs to different retrieval: {q['qid']} {r['variant']}")
        results.append({"qid": r["qid"], "variant": r["variant"], "rep": r["rep"],
                        **score_answer(q, r["answer"], r["relations"])})
    return variants, results


def update_score_panel(page, rows):
    labels = {"A_base": "A · 全库基线", "B_k10": "B · 全库前十段", "D_scope": "D · 公司与时间",
              "H_party_cov": "H · 锁定被担保方", "I_party_dual": "I · 补充全库段落"}
    numerator, denominator = rows["H_party_cov"][0].split("/")
    panel = [
        '<div class="score-pair" aria-label="方案 H 在同一批历史回答上的两次评分">',
        '<div><span>第 8 轮原评分</span><strong>437<small>/552</small></strong></div>',
        f'<div><span>现行内容评分</span><strong>{numerator}<small>/{denominator}</small></strong></div></div>',
        '<table class="metrics"><caption>五种检索方案的历史回答重评</caption><thead><tr>',
        '<th scope="col">方案</th><th scope="col">全部题·次</th><th scope="col">跨公告题·次</th>'
        '<th scope="col">证据链找齐</th></tr></thead><tbody>',
    ]
    for v, (total, cross, recall) in rows.items():
        attr = ' class="selected"' if v == "H_party_cov" else ''
        panel.append(f'<tr{attr}><th scope="row">{labels[v]}</th><td>{total}</td><td>{cross}</td><td>{recall}</td></tr>')
    panel.append('</tbody></table>')
    html = page.read_text(encoding="utf-8")
    start, end = "<!-- frozen-scores -->", "<!-- /frozen-scores -->"
    before, old = html.split(start)
    _, after = old.split(end)
    updated = before + start + "\n" + "\n".join(panel) + "\n" + end + after
    if updated != html:
        with page.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(updated)


def report(work, ret_path, ans_path, output, legacy_chunks=None, frozen=False):
    bench = read_json(work / "guarantee_bench_v1.json")
    saved = load_retrieval(work, ret_path, legacy_chunks)
    retrieved = saved["retrieved"]
    variants, answers = rescore(bench, saved, read_json(ans_path),
                                ["A_base", "B_k10", "D_scope", "H_party_cov", "I_party_dual"] if frozen else None,
                                3 if frozen else None)

    def found(q, v):
        got = set(retrieved[q["qid"]][v])
        return all(got & set(h["gold_chunks"]) for h in q["hops"])

    def correct(qs, v):
        qids = {q["qid"] for q in qs}
        runs = [r for r in answers if r["variant"] == v and r["qid"] in qids]
        return f"{sum(r['ok'] for r in runs)}/{len(runs)}"

    def table(title, key, unit):
        groups = sorted({q[key] for q in bench}, key=str) + ["合计"]
        lines = [f"### {title}", "", f"| {key} | 题数 | " + " | ".join(variants) + " |",
                 "|---|---:|" + "---:|" * len(variants)]
        for g in groups:
            qs = [q for q in bench if g == "合计" or q[key] == g]
            cells = []
            for v in variants:
                if unit == "retrieval":
                    cells.append(str(sum(found(q, v) for q in qs)))
                else:
                    cells.append(correct(qs, v))
            lines.append(f"| {g} | {len(qs)} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    out = [f"# 担保评测集 v1 指标（{len(bench)} 题）", "",
           f"检索来自 `{ret_path.name}`，作答来自 `{ans_path.name}`。内容全对要求答全要点，并在有角色标注时完整匹配关系列表。同一检索方案对同一题的重复作答共用证据。引用格式与字数另在 s9 原始输出中检查。", "",
           "## 检索：整条证据链找齐的题数", "",
           table("按题型大类", "type_group", "retrieval"), table("按公司批次", "batch", "retrieval"),
           "## 作答：全对的题·次", "",
           table("按题型大类", "type_group", "answer"), table("按公司批次", "batch", "answer"),
           table("按题型", "type", "answer")]
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(out))
    page = work.parent / "H_architecture.html"
    if frozen and page.is_file() and output.resolve() == (work / "bench_report.md").resolve():
        cross = [q for q in bench if q["type_group"] == "跨公告"]
        rows = {v: (correct(bench, v), correct(cross, v), f"{sum(found(q, v) for q in bench)}/{len(bench)}")
                for v in variants}
        update_score_panel(page, rows)
    print("\n".join(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("command", nargs="?", choices=("build", "report", "rescore", "independence", "subjects"), default="report")
    parser.add_argument("retrieval", nargs="?")
    parser.add_argument("answers", nargs="?")
    parser.add_argument("--legacy-chunks", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.work)
    elif args.command in ("independence", "subjects"):
        from finrolerag.tracking.cache import write_json
        questions = read_json(args.work / "guarantee_bench_v1.json")
        if args.command == "independence":
            from guarantee_independence import independence_report
            audit = independence_report(questions)
        else:
            predictions = read_json(args.work / (args.retrieval or "borrowers_mistral-small-2603.json"))
            audit = subject_report(questions, read_json(args.work / "borrower_labels.json"), predictions,
                                   read_json(args.work / "alias_table.json"))
        if args.output:
            write_json(args.output, audit)
        else:
            print(json.dumps(audit, indent=2, ensure_ascii=False))
    else:
        ret = args.work / (args.retrieval or "arch_retrieval.json")
        ans = args.work / (args.answers or "arch_answers_claude-haiku-5-5.json")
        report(args.work, ret, ans, args.output or (ans.parent / "bench_report.md"), args.legacy_chunks,
               frozen=args.retrieval is None and args.answers is None)
