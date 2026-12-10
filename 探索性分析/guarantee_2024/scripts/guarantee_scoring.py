"""Reader prompts and offline scoring shared by the guarantee pilot."""
import json
import re

from guarantee_amounts import money_mentions, normalize_money_units
from guarantee_names import normalized, usable_alias

FIELDS = ["担保方", "被担保方", "债权人", "反担保方"]
U = "未说明"
MISSING_FIELD = "缺少字段"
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


def parse_json(raw: str) -> dict:
    # Read archived fenced JSON as well. Free prose is not an answer field.
    text = raw.strip()
    fence = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.S | re.I)
    try:
        obj = json.loads(fence[1] if fence else text)
    except json.JSONDecodeError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    answer, rels = obj.get("answer"), obj.get("relations")
    return {"answer": answer if isinstance(answer, str) else "",
            "relations": [r for r in rels if isinstance(r, dict)] if isinstance(rels, list) else []}


def build_resolver(gold_relations):
    """Resolve the longest unambiguous alias; protect separators inside known legal names."""
    alias2ent = {}
    for rel in gold_relations:
        for f in FIELDS:
            names = [a for a in rel[f] if a != U and usable_alias(a)]
            if names:
                for a in names:
                    alias2ent.setdefault(normalized(a), set()).add(names[0])
    aliases = sorted(alias2ent, key=len, reverse=True)
    separators = set("、,;和及与")
    # A matched name consumes its internal comma, 和 or parentheses before a list separator is considered.
    tokens = re.compile("|".join([re.escape(a) for a in aliases] + [r"[、,;和及与]"]))

    def resolve(pred) -> str:
        if not isinstance(pred, str) or not pred.strip():
            return MISSING_FIELD
        p = normalized(pred)
        if p in UNSTATED:
            return U
        for a in aliases:
            if a == p or (a not in GENERIC and len(a) >= 2 and a in p):
                entities = alias2ent[a]
                return next(iter(entities)) if len(entities) == 1 else "其他"
        return "其他"

    def parties(value):
        if isinstance(value, list):
            return list(dict.fromkeys(entity for item in value for entity in parties(item))) or [MISSING_FIELD]
        if not isinstance(value, str) or not value.strip():
            return [MISSING_FIELD]
        p = normalized(value)
        start, parts = 0, []
        for token in tokens.finditer(p):
            if token.group() in separators:
                if start < token.start():
                    parts.append(resolve(p[start:token.start()]))
                start = token.end()
        if start < len(p):
            parts.append(resolve(p[start:]))
        return list(dict.fromkeys(parts)) or [MISSING_FIELD]

    return resolve, parties


def scored(rel):
    return [f for f in FIELDS if rel[f] != ["*"]]


def gold_entity(values) -> set:
    names = [a for a in values if a != U]
    return ({names[0]} if names else set()) | ({U} if U in values else set())


def score_relations(gold_relations, pred_relations):
    resolve, parties = build_resolver(gold_relations)
    preds = []
    for r in pred_relations:                      # "A、B" in one field -> one relation per party
        guarantors, borrowers = parties(r.get("担保方")), parties(r.get("被担保方"))
        if len(guarantors) > 1 and len(borrowers) > 1:
            # The row does not say which lender-side pair corresponds to which borrower.
            guarantors = borrowers = [MISSING_FIELD]
        for gx in guarantors:
            for bx in borrowers:
                preds.append({"担保方": gx, "被担保方": bx,
                              "债权人": resolve(r.get("债权人")), "反担保方": resolve(r.get("反担保方"))})
    gold_ents = [{f: gold_entity(g[f]) for f in FIELDS} for g in gold_relations]
    def overlap(p, ge):                          # parties shared regardless of direction (tie-break)
        return len({p["担保方"], p["被担保方"]} & ((ge["担保方"] | ge["被担保方"]) - {U}))
    # With up to four annotated rows per question, maximize correct fields over every one-to-one alignment.
    # Ties prefer agreement on the two parties independent of direction, so reversals stay attributable.
    states = {0: (0, 0, ())}
    for j, p in enumerate(preds):
        updated = states.copy()
        for mask, (points, ties, pairs) in states.items():
            for i, ge in enumerate(gold_ents):
                if mask & (1 << i):
                    continue
                key = mask | (1 << i)
                hit = sum(p[f] in ge[f] for f in scored(gold_relations[i]))
                candidate = (points + hit, ties + overlap(p, ge), pairs + ((i, j),))
                if key not in updated or candidate[:2] > updated[key][:2]:
                    updated[key] = candidate
        states = updated
    _, (_, _, match) = max(states.items(), key=lambda item: (len(item[1][2]), item[1][:2]))
    correct, total, reversal, fabricated = 0, sum(len(scored(g)) for g in gold_relations), 0, 0
    for i, j in match:
        ge, p = gold_ents[i], preds[j]
        correct += sum(p[f] in ge[f] for f in scored(gold_relations[i]))
        if (p["担保方"] != p["被担保方"] and p["担保方"] in ge["被担保方"] - {U}
                and p["被担保方"] in ge["担保方"] - {U}):
            reversal += 1
        for f in scored(gold_relations[i]):
            if ge[f] == {U} and p[f] not in (U, MISSING_FIELD):
                fabricated += 1
    extra = max(0, len(preds) - len(gold_relations))
    return {"field_correct": correct, "field_total": total, "reversal": reversal,
            "fabricated": fabricated, "extra_relations": extra,
            "exact": len(preds) == len(gold_relations) and correct == total and not reversal and not fabricated,
            "resolved": preds}


def key_hit(answer, key_points):
    compact = re.sub(r"\s+", "", normalize_money_units(answer))
    return sum(any(re.search(p, answer, re.I) or re.search(p, compact, re.I) for p in kp)
               for kp in key_points), len(key_points)


def event_amount_hits(q, answer):
    """Match one creditor/amount observation to at most one event. Repeated amounts need repeated evidence."""
    amounts = [next(money_mentions(raw), None) for raw in q["event_amounts"]]
    aliases = {}
    creditors = q.get("amount_creditors", q["key_points"][:len(amounts)])
    for i, patterns in enumerate(creditors):
        for pattern in patterns:  # the generator uses escaped literal creditor aliases
            name = normalized(re.sub(r"\\(.)", r"\1", pattern))
            if name not in {"银行股份", "银行", "股份有限公司"} and usable_alias(name):
                aliases.setdefault(name, set()).add(i)
    # An abbreviation shared by different branches does not identify either transaction.
    aliases = {alias: ids for alias, ids in aliases.items() if len({creditors[i][0] for i in ids}) == 1}
    if not aliases:
        return 0, len(amounts)
    mention = re.compile("|".join(map(re.escape, sorted(aliases, key=len, reverse=True))))
    matched, previous = set(), set()
    for clause in re.split(r"[；;。\n①②③④]", answer):
        text = normalized(clause)
        # A restatement in another unit is part of the same observation.
        text = re.sub(r"\((?:即|折合|约合|相当于)[^()]*\)", "", text)
        mentions = list(mention.finditer(text))
        names = [aliases[m.group()] for m in mentions]
        values = list(money_mentions(text))
        if not names:
            observations = [(previous, value) for value in values]
        elif all(s == names[0] for s in names):
            observations = [(names[0], value) for value in values]
        elif len(names) == len(values):
            observations = zip(names, values)  # includes “甲、乙分别为 X、Y”
        else:
            observations = []
            for i, m in enumerate(mentions):
                end = mentions[i + 1].start() if i + 1 < len(names) else len(text)
                observations.extend((names[i], v) for v in money_mentions(text[m.end():end]))
        if names:
            previous = names[-1]
        for candidates, value in observations:
            i = next((i for i in sorted(candidates - matched) if amounts[i] == value), None)
            if i is not None:
                matched.add(i)
    return len(matched), len(amounts)


def score_answer(q, answer, relations):
    result = {}
    points = q["key_points"]
    if q.get("event_amounts"):
        paired, expected = event_amount_hits(q, answer)
        result["event_hit"] = (paired, expected)
        # Each pair replaces the old independent name/number checks. Keep any extra reviewed criteria.
        other_points = points if "amount_creditors" in q else points[2 * expected:]
        hit, total = key_hit(answer, other_points)
        hit, total = hit + paired, total + expected
    else:
        hit, total = key_hit(answer, points)
    result["key_hit"] = (hit, total)
    ok = hit == total
    if "gold_relations" in q:
        role = score_relations(q["gold_relations"], relations)
        result["role"] = role
        ok = ok and role["exact"]
    result["ok"] = ok
    return result


def fmt(chunks):
    return "\n\n".join(f"[{i+1}] {c['text_with_header']}" for i, c in enumerate(chunks))
