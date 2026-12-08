"""Step 9: role-field evaluation with structured output, repeated runs.

The reader returns JSON: a short answer plus every guarantee relation it states
(guarantor / guaranteed party / creditor / counter-guarantor, with cited paragraphs).
Fields not stated in the material must be "未说明".

Scoring per answer
  key points      : regex hits on the free-text answer (as in s8)
  field accuracy  : relation fields matched to gold entities (gold relations aligned greedily)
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

from guarantee_questions import load_set
from guarantee_scoring import PROMPT_CTX, PROMPT_CLOSED, fmt, parse_json, score_answer


async def main(args):
    sys.path.insert(0, str(args.repo))
    from finrolerag.config.paths import load_env
    load_env(args.repo / ".env")
    from finrolerag.llm.client import call_llm_with_retry
    qs = load_set(args.work, args.qfile)
    by_id = {c["chunk_id"]: c for c in json.loads((args.work / "chunks.json").read_text(encoding="utf-8"))}
    prev = {r["qid"]: r for r in json.loads((args.work / f"run_{args.model}{args.tag}.json").read_text(encoding="utf-8"))}

    prompts = {}
    for q in qs:
        gold_ids = list(dict.fromkeys(g for h in q["hops"] for g in h["gold_chunks"]))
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
        obj = parse_json(raw)
        rec = {"qid": qid, "type": q["type"], "cond": cond, "rep": rep, "raw": raw,
               "answer": obj["answer"], "relations": obj["relations"]}
        rec.update(score_answer(q, obj["answer"], obj["relations"]))
        records.append(rec)
    (args.work / f"role_eval_{args.model}{args.tag}.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(qs, records, args)


def rescore(args):
    qs = load_set(args.work, args.qfile)
    qmap = {q["qid"]: q for q in qs}
    path = args.work / f"role_eval_{args.model}{args.tag}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    for rec in records:
        q = qmap[rec["qid"]]
        rec.pop("role", None)
        rec.update(score_answer(q, rec["answer"], rec["relations"]))
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(qs, records, args)


def summarize(qs, records, args):
    excluded = {q["qid"] for q in qs if q.get("exclude_reason")}
    qs = [q for q in qs if q["qid"] not in excluded]
    records = [r for r in records if r["qid"] not in excluded]
    if excluded:
        print("excluded:", sorted(excluded))

    print(f"model={args.model} repeats={args.repeats}")
    print("条件 | 要点全中(题·次) | 角色字段准确 | 角色题全对(题·次) | 反转 | 编造 | 多报关系")
    for cond in ["closed_book", "baseline", "oracle"]:
        rs = [r for r in records if r["cond"] == cond]
        kp_full = sum(r["key_hit"][0] == r["key_hit"][1] for r in rs)
        role = [r["role"] for r in rs if "role" in r]
        fc, ft = sum(x["field_correct"] for x in role), sum(x["field_total"] for x in role)
        allok = sum(x["field_correct"] == x["field_total"] and not x["reversal"] and not x["fabricated"] for x in role)
        print(f"{cond} | {kp_full}/{len(rs)} | {fc}/{ft} ({fc/ft:.0%}) | {allok}/{len(role)} | "
              f"{sum(x['reversal'] for x in role)} | {sum(x['fabricated'] for x in role)} | "
              f"{sum(x['extra_relations'] for x in role)}")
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
    args = parser.parse_args()
    args.qfile = os.environ.get("QFILE", "questions.json")
    args.tag = os.environ.get("TAG", "")
    if args.rescore:
        rescore(args)
    else:
        asyncio.run(main(args))
