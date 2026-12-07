"""Step 16: freeze the guarantee benchmark and report its metrics offline.

build   merge the six question files (usable questions only) into work/guarantee_bench_v1.json.
        Each question carries its source file, how it was made, the company batch, a coarse
        type group, and the source events resolved from the verified-event file it came from,
        so the benchmark does not depend on event ids.
report  recompute retrieval and answer metrics from stored runs (no API calls) and write
        work/bench_report.md. Defaults to the 30-company run:
        work/arch_retrieval.json + work/arch_answers_claude-haiku-5-5.json

Usage: python -X utf8 s16_bench.py <work_dir> build
       python -X utf8 s16_bench.py <work_dir> report [retrieval.json] [answers.json]
Gold chunk ids refer to work/chunks.json (rebuilt by s3/s5; ids are stable across batches).
"""
from __future__ import annotations

import collections as C
import json
import sys
from pathlib import Path

WORK = Path(sys.argv[1])
CMD = sys.argv[2] if len(sys.argv) > 2 else "report"
BENCH = WORK / "guarantee_bench_v1.json"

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
VARIANTS = ["A_base", "B_k10", "D_scope", "H_party_cov", "I_party_dual"]


def batch_of(code: str) -> int:
    for b, f in ((2, "companies_batch2.json"), (3, "companies_batch3.json")):
        if code in json.loads((WORK / f).read_text(encoding="utf-8")):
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


def build():
    meta = {d["doc_id"]: d for d in json.loads((WORK / "doc_meta.json").read_text(encoding="utf-8"))}
    bench, seen = [], set()
    for f, (origin, ev_file) in SOURCES.items():
        events = json.loads((WORK / ev_file).read_text(encoding="utf-8"))["events"] if ev_file else None
        for q in json.loads((WORK / f).read_text(encoding="utf-8")):
            if q.get("exclude_reason"):
                continue
            assert q["qid"] not in seen, q["qid"]
            seen.add(q["qid"])
            docs = sorted({c.rsplit("_c", 1)[0] for h in q["hops"] for c in h["gold_chunks"]})
            codes = sorted({meta[d]["code"] for d in docs})
            item = {
                "qid": q["qid"], "set": f, "origin": origin, "batch": max(batch_of(c) for c in codes),
                "companies": sorted({meta[d]["company"] for d in docs}),
                "type": q["type"], "type_group": type_group(q, f), "scenario": q.get("scenario", ""),
                "question": q["question"], "answer": q["answer"], "key_points": q["key_points"],
                "hops": q["hops"], "gold_docs": docs,
            }
            for k in ("gold_relations", "answer_value", "distractor_filings", "manual_fix"):
                if k in q:
                    item[k] = q[k]
            if events is not None and q.get("source_events"):
                item["source_events"] = [{k: events[int(e[1:])].get(k) for k in EVENT_FIELDS}
                                         for e in q["source_events"]]
            bench.append(item)
    BENCH.write_text(json.dumps(bench, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(bench)} questions -> {BENCH.name}")
    for key in ("set", "batch", "type_group"):
        print(f"  by {key}:", dict(C.Counter(q[key] for q in bench)))


def report(ret_path: Path, ans_path: Path):
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    chunk_ids = [c["chunk_id"] for c in json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))]
    retrieved = json.loads(ret_path.read_text(encoding="utf-8"))["retrieved"]
    answers = json.loads(ans_path.read_text(encoding="utf-8"))
    by_q = {q["qid"]: q for q in bench}
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in answers)]
    missing = [q["qid"] for q in bench if q["qid"] not in retrieved]
    if missing:
        sys.exit(f"retrieval file lacks {len(missing)} benchmark questions, e.g. {missing[:5]}")

    def found(q, v):
        got = {chunk_ids[i] for i in retrieved[q["qid"]][v]}
        return all(got & set(h["gold_chunks"]) for h in q["hops"])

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
                    rs = [r for r in answers if r["variant"] == v and r["qid"] in by_q
                          and (g == "合计" or by_q[r["qid"]][key] == g)]
                    cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}")
            lines.append(f"| {g} | {len(qs)} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    out = [f"# 担保评测集 v1 指标（{len(bench)} 题）", "",
           f"检索：`{ret_path.name}`；作答：`{ans_path.name}`。由 `s16_bench.py report` 离线生成，不调用模型。", "",
           "## 检索：整条证据链找齐的题数", "",
           table("按题型大类", "type_group", "retrieval"), table("按公司批次", "batch", "retrieval"),
           "## 作答：全对的题·次", "",
           table("按题型大类", "type_group", "answer"), table("按公司批次", "batch", "answer"),
           table("按题型", "type", "answer")]
    (WORK / "bench_report.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    if CMD == "build":
        build()
    else:
        ret = WORK / (sys.argv[3] if len(sys.argv) > 3 else "arch_retrieval.json")
        ans = WORK / (sys.argv[4] if len(sys.argv) > 4 else "arch_answers_claude-haiku-5-5.json")
        report(ret, ans)
