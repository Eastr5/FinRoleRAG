"""Step 9: role-field evaluation with structured output, repeated runs.

The reader returns JSON: a short answer plus every guarantee relation it states
(guarantor / guaranteed party / creditor / counter-guarantor, with cited paragraphs).
Fields not stated in the material must be "未说明".

Scoring per answer
  key points      : regex hits on the free-text answer (as in s8)
  field accuracy  : maximum matched fields under a one-to-one alignment
  reversal        : a predicted relation whose guarantor/guaranteed are the gold pair swapped
  fabricated      : gold says the field is unstated, but the answer names an entity

Contexts are reused from s8 (baseline top-5 stored in run_<model>.json).
Usage: python -X utf8 s9_role_eval.py <work_dir> <repo_root> [model] [repeats]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from guarantee_questions import load_set, read_json
from guarantee_scoring import FIELDS, PROMPT_CTX, PROMPT_CLOSED, U, UNSTATED, fmt, parse_json, score_answer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from finrolerag.tracking.cache import write_json

CONDITIONS = ("closed_book", "baseline", "oracle")


def context_ids(q, baseline):
    gold = list(dict.fromkeys(cid for hop in q["hops"] for cid in hop["gold_chunks"]))
    return {"baseline": baseline.get(q["qid"], {}).get("baseline_top5"), "oracle": gold}


def score_record(q, rec, context):
    raw = rec.get("raw")
    shape = wording = cited = None
    if isinstance(raw, str):
        rec.update(parse_json(raw))
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        shape = (isinstance(obj, dict) and isinstance(obj.get("answer"), str) and bool(obj["answer"].strip())
                 and isinstance(obj.get("relations"), list))
        if shape:
            for row in obj["relations"]:
                if not (isinstance(row, dict) and all(isinstance(row.get(f), str) and row[f].strip() for f in FIELDS)
                        and isinstance(row.get("依据段落"), list)):
                    shape = False
                    break
        if shape:
            # “无反担保” can be stated explicitly in a filing. Unknown fields use the requested literal.
            ambiguous = UNSTATED - {"无", "无反担保", "不适用"}
            wording = (len(obj["answer"].strip()) <= 120 and
                       all(row[f].strip().casefold() not in ambiguous or row[f].strip() == U
                           for row in obj["relations"] for f in FIELDS))
        if rec["cond"] != "closed_book" and rec["relations"] and context is not None:
            cited = all(isinstance(refs, list) and refs and
                        all(type(i) is int and 1 <= i <= len(context) for i in refs)
                        for refs in (row.get("依据段落") for row in rec["relations"]))
    rec.pop("role", None)
    rec.pop("event_hit", None)
    rec.update(score_answer(q, rec["answer"], rec["relations"]))
    rec["schema_ok"], rec["wording_ok"], rec["citations_in_range"] = shape, wording, cited
    checks = [rec["ok"], shape, wording]
    if rec["cond"] != "closed_book" and rec["relations"]:
        checks.append(cited)
    rec["protocol_ok"] = False if False in checks else (None if None in checks else True)


def validate_runs(qs, records, repeats):
    qids = [q["qid"] for q in qs]
    expected = {(qid, cond, rep) for qid in qids for cond in CONDITIONS for rep in range(repeats)}
    keys = [(r["qid"], r["cond"], r["rep"]) for r in records]
    if (repeats < 1 or not expected or len(qids) != len(set(qids)) or any(type(rep) is not int for _, _, rep in keys)
            or len(keys) != len(set(keys)) or set(keys) != expected):
        raise ValueError("Missing, duplicate or unexpected question/condition/repetition in s9 results")


async def main(args):
    sys.path.insert(0, str(args.repo))
    from finrolerag.config.paths import load_env
    load_env(args.repo / ".env")
    from finrolerag.llm.client import call_llm_with_retry
    qs = [q for q in load_set(args.work, args.qfile) if not q.get("exclude_reason")]
    by_id = {c["chunk_id"]: c for c in json.loads((args.work / "chunks.json").read_text(encoding="utf-8"))}
    prev = {r["qid"]: r for r in json.loads((args.work / f"run_{args.model}{args.tag}.json").read_text(encoding="utf-8"))}

    prompts = {}
    for q in qs:
        gold_ids = context_ids(q, prev)["oracle"]
        prompts[(q["qid"], "closed_book")] = PROMPT_CLOSED.replace("{question}", q["question"])
        prompts[(q["qid"], "baseline")] = PROMPT_CTX.replace(
            "{context}", fmt([by_id[c] for c in prev[q["qid"]]["baseline_top5"]])).replace("{question}", q["question"])
        prompts[(q["qid"], "oracle")] = PROMPT_CTX.replace(
            "{context}", fmt([by_id[c] for c in gold_ids])).replace("{question}", q["question"])

    sem = asyncio.Semaphore(int(os.environ.get("SEM", "8")))

    async def ask(p):
        async with sem:
            return await call_llm_with_retry(p, temperature=0.0, preferred_model=args.model)

    keys = [(qid, cond, rep) for (qid, cond) in prompts for rep in range(args.repeats)]
    raws = await asyncio.gather(*(ask(prompts[(qid, cond)]) for qid, cond, _ in keys))

    records = []
    qmap = {q["qid"]: q for q in qs}
    for (qid, cond, rep), raw in zip(keys, raws):
        q = qmap[qid]
        rec = {"qid": qid, "question": q["question"], "type": q["type"], "cond": cond, "rep": rep, "raw": raw,
               "context_ids": context_ids(q, prev).get(cond)}
        score_record(q, rec, rec["context_ids"])
        records.append(rec)
    validate_runs(qs, records, args.repeats)
    write_json(args.output or (args.work / f"role_eval_{args.model}{args.tag}.json"), records)
    summarize(qs, records, args)


def rescore(args):
    qs = load_set(args.work, args.qfile)
    qmap = {q["qid"]: q for q in qs if not q.get("exclude_reason")}
    excluded = {q["qid"] for q in qs if q.get("exclude_reason")}
    path = args.work / f"role_eval_{args.model}{args.tag}.json"
    baseline_path = args.work / f"run_{args.model}{args.tag}.json"
    baseline = ({r["qid"]: r for r in json.loads(baseline_path.read_text(encoding="utf-8"))}
                if baseline_path.exists() else {})
    original = {q["qid"]: q for q in read_json(args.work / args.qfile)}
    records = [r for r in json.loads(path.read_text(encoding="utf-8")) if r["qid"] not in excluded]
    validate_runs(qmap.values(), records, args.repeats)
    for rec in records:
        q = qmap[rec["qid"]]
        qid = q["qid"]
        if rec.get("question", q["question"]) != q["question"]:
            raise ValueError(f"Saved answer belongs to a different question: {qid}")
        if "context_ids" in rec:
            context = rec["context_ids"]
        elif baseline.get(qid, {}).get("question") == q["question"]:
            context = context_ids(original[qid], baseline).get(rec["cond"])
        else:
            context = None
        score_record(q, rec, context)
    write_json(args.output or path, records)
    summarize(qs, records, args)


def summarize(qs, records, args):
    excluded = {q["qid"] for q in qs if q.get("exclude_reason")}
    qs = [q for q in qs if q["qid"] not in excluded]
    records = [r for r in records if r["qid"] not in excluded]
    if excluded:
        print("excluded:", sorted(excluded))

    print(f"model={args.model} repeats={args.repeats}")
    print("条件 | 要点全中(题·次) | 角色字段准确 | 关系列表全对(题·次) | 反转 | 编造 | 多报关系 | JSON合规 | 字数与缺省词合规 | 引文序号有效 | 自动协议项通过")
    for cond in CONDITIONS:
        rs = [r for r in records if r["cond"] == cond]
        kp_full = sum(r["key_hit"][0] == r["key_hit"][1] for r in rs)
        role = [r["role"] for r in rs if "role" in r]
        fc, ft = sum(x["field_correct"] for x in role), sum(x["field_total"] for x in role)
        allok = sum(x["exact"] for x in role)
        checks = []
        for field in ("schema_ok", "wording_ok", "citations_in_range", "protocol_ok"):
            eligible = [r[field] for r in rs if r[field] is not None]
            checks.append(f"{sum(eligible)}/{len(eligible)}" if eligible else "—")
        print(f"{cond} | {kp_full}/{len(rs)} | {fc}/{ft} | {allok}/{len(role)} | "
              f"{sum(x['reversal'] for x in role)} | {sum(x['fabricated'] for x in role)} | "
              f"{sum(x['extra_relations'] for x in role)} | " + " | ".join(checks))
    print("\n逐题角色字段（baseline / oracle，各次运行）:")
    for q in qs:
        if not q.get("gold_relations"):
            continue
        line = []
        for cond in ["baseline", "oracle"]:
            rs = [r["role"] for r in records if r["qid"] == q["qid"] and r["cond"] == cond]
            line.append(cond + " " + " ".join(f"{x['field_correct']}/{x['field_total']}"
                                              + ("R" if x["reversal"] else "") + ("F" if x["fabricated"] else "") for x in rs))
        print(f"  {q['qid']} {q['type']}: " + " | ".join(line))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", nargs="?", type=Path, default=Path("work"))
    parser.add_argument("repo", nargs="?", type=Path, default=Path("../.."))
    parser.add_argument("model", nargs="?", default="deepseek-v4-flash")
    parser.add_argument("repeats", nargs="?", type=int, default=3)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--output", type=Path, help="write the scored copy here, preserving the archived input")
    args = parser.parse_args()
    args.qfile = os.environ.get("QFILE", "questions.json")
    args.tag = os.environ.get("TAG", "")
    if args.rescore:
        rescore(args)
    else:
        asyncio.run(main(args))
