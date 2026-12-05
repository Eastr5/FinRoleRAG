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

import asyncio
import json
import os
import re
import sys
from pathlib import Path

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work")
REPO = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("../..")
MODEL = sys.argv[3] if len(sys.argv) > 3 else "deepseek-v4-flash"
QFILE = os.environ.get("QFILE", "questions.json")   # e.g. questions_v2.json
TAG = os.environ.get("TAG", "")                       # suffix for output files, e.g. _v2
REPEATS = int(sys.argv[4]) if len(sys.argv) > 4 else 3

FIELDS = ["担保方", "被担保方", "债权人", "反担保方"]
U = "未说明"
GENERIC = {"公司", "本公司"}                       # only match when the prediction is exactly this word
UNSTATED = {"", "未说明", "无", "不详", "未提及", "未披露", "未知", "none", "null", "-", "—", "无反担保", "不适用"}

SCHEMA = """请只输出一个 JSON 对象，不要输出其他内容，格式如下：
{"answer": "用不超过120字回答问题",
 "relations": [{"担保方": "", "被担保方": "", "债权人": "", "反担保方": "", "依据段落": [1]}]}
relations 列出回答中涉及的每一笔担保关系（问题与担保关系无关时给空列表）。
每个字段只填材料中明确写出的主体名称；材料没有写明的字段填 "未说明"，不要推断。"""

PROMPT_CTX = """你是上市公司担保业务的分析助手。只根据下面给出的公告段落回答问题。
涉及金额和日期时照原文写；如果段落中找不到答案，answer 填“材料不足”。

公告段落：
{context}

问题：{question}

""" + SCHEMA

PROMPT_CLOSED = """你是上市公司担保业务的分析助手。请直接回答下面的问题；如果不知道，answer 填“不知道”。

问题：{question}

""" + SCHEMA


def norm(s: str) -> str:
    s = str(s).lower().replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", "", s)


def parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    obj.setdefault("answer", raw if not obj else "")
    rels = obj.get("relations") or []
    obj["relations"] = [r for r in rels if isinstance(r, dict)]
    return obj


def build_resolver(gold_relations):
    """alias -> entity key (first alias of its list); longest alias contained in the prediction wins."""
    alias2ent = {}
    for rel in gold_relations:
        for f in FIELDS:
            names = [a for a in rel[f] if a not in (U, "*")]
            if names:
                for a in names:
                    alias2ent.setdefault(norm(a), names[0])

    def resolve(pred) -> str:
        p = norm(pred if isinstance(pred, str) else json.dumps(pred, ensure_ascii=False))
        if p in {norm(x) for x in UNSTATED}:
            return U
        best, best_len = "其他", 0
        for a, ent in alias2ent.items():
            if (a == p or (a not in GENERIC and len(a) >= 2 and a in p)) and len(a) > best_len:
                best, best_len = ent, len(a)
        return best
    return resolve


def scored(rel):
    return [f for f in FIELDS if rel[f] != ["*"]]


def gold_entity(values) -> set:
    names = [a for a in values if a != U]
    return ({names[0]} if names else set()) | ({U} if U in values else set())


def score_relations(gold_relations, pred_relations):
    resolve = build_resolver(gold_relations)
    preds = []
    for r in pred_relations:                      # "A、B" in one field -> one relation per party
        g_list = [x for x in re.split(r"[、，,；;]|和|及|与", str(r.get("担保方", U))) if x.strip()] or [U]
        b_list = [x for x in re.split(r"[、，,；;]|和|及|与", str(r.get("被担保方", U))) if x.strip()] or [U]
        for gx in g_list:
            for bx in b_list:
                preds.append({"担保方": resolve(gx), "被担保方": resolve(bx),
                              "债权人": resolve(r.get("债权人", U)), "反担保方": resolve(r.get("反担保方", U))})
    gold_ents = [{f: gold_entity(g[f]) for f in FIELDS} for g in gold_relations]
    def overlap(p, ge):                          # parties shared regardless of direction (tie-break)
        return len({p["担保方"], p["被担保方"]} & ((ge["担保方"] | ge["被担保方"]) - {U}))
    pairs = sorted(((sum(p[f] in ge[f] for f in scored(gold_relations[i])), overlap(p, ge), i, j)
                    for i, ge in enumerate(gold_ents) for j, p in enumerate(preds)), reverse=True)
    match, used_g, used_p = {}, set(), set()
    for hit, _, i, j in pairs:                   # greedy over all pairs, best first
        if i not in used_g and j not in used_p:
            match[i] = (j, hit); used_g.add(i); used_p.add(j)
    correct, total, reversal, fabricated = 0, sum(len(scored(g)) for g in gold_relations), 0, 0
    for i, ge in enumerate(gold_ents):
        if i not in match:
            continue
        j, hit = match[i]
        p = preds[j]
        correct += hit
        if p["担保方"] in ge["被担保方"] - {U} and p["被担保方"] in ge["担保方"] - {U}:
            reversal += 1
        for f in scored(gold_relations[i]):
            if ge[f] == {U} and p[f] != U:
                fabricated += 1
    return {"field_correct": correct, "field_total": total, "reversal": reversal,
            "fabricated": fabricated, "extra_relations": max(0, len(preds) - len(gold_relations)),
            "resolved": preds}


def key_hit(answer, key_points):
    return sum(any(re.search(p, answer) for p in kp) for kp in key_points), len(key_points)


def fmt(chunks):
    return "\n\n".join(f"[{i+1}] {c['text_with_header']}" for i, c in enumerate(chunks))


async def main():
    sys.path.insert(0, str(REPO))
    from finrolerag.config.paths import load_env
    load_env(REPO / ".env")
    from finrolerag.llm.client import call_llm_with_retry
    qs = json.loads((WORK / QFILE).read_text(encoding="utf-8"))
    by_id = {c["chunk_id"]: c for c in json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))}
    prev = {r["qid"]: r for r in json.loads((WORK / f"run_{MODEL}{TAG}.json").read_text(encoding="utf-8"))}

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
            return await call_llm_with_retry(p, temperature=0.0, preferred_model=MODEL)

    keys = [(qid, cond, rep) for (qid, cond) in prompts for rep in range(REPEATS)]
    raws = await asyncio.gather(*(ask(prompts[(qid, cond)]) for qid, cond, _ in keys))

    records = []
    qmap = {q["qid"]: q for q in qs}
    for (qid, cond, rep), raw in zip(keys, raws):
        q = qmap[qid]
        obj = parse_json(raw)
        rec = {"qid": qid, "type": q["type"], "cond": cond, "rep": rep, "raw": raw,
               "answer": obj["answer"], "relations": obj["relations"],
               "key_hit": key_hit(obj["answer"], q["key_points"])}
        if q.get("gold_relations"):
            rec["role"] = score_relations(q["gold_relations"], obj["relations"])
        records.append(rec)
    (WORK / f"role_eval_{MODEL}{TAG}.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(qs, records)


def rescore():
    qs = json.loads((WORK / QFILE).read_text(encoding="utf-8"))
    qmap = {q["qid"]: q for q in qs}
    path = WORK / f"role_eval_{MODEL}{TAG}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    for rec in records:
        q = qmap[rec["qid"]]
        rec["key_hit"] = key_hit(rec["answer"], q["key_points"])
        rec.pop("role", None)
        if q.get("gold_relations"):
            rec["role"] = score_relations(q["gold_relations"], rec["relations"])
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(qs, records)


def summarize(qs, records):
    excluded = {q["qid"] for q in qs if q.get("exclude_reason")}
    qs = [q for q in qs if q["qid"] not in excluded]
    records = [r for r in records if r["qid"] not in excluded]
    if excluded:
        print("excluded:", sorted(excluded))

    print(f"model={MODEL} repeats={REPEATS}")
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
    if "--rescore" in sys.argv:
        rescore()
    else:
        asyncio.run(main())
