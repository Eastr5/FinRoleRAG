"""Apply reviewed corrections only to the same question and source filings."""
import json
import re

from guarantee_names import normalized


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def review_questions(work, questions):
    path = work / "bench_errata.json"
    corrections = {item["question"]: item for item in read_json(path).values()} if path.exists() else {}
    for q in questions:
        change = corrections.get(q["question"])
        if change:
            docs = {c.rsplit("_c", 1)[0] for hop in q["hops"] for c in hop["gold_chunks"]}
            if docs == set(change["source_docs"]):
                q.update({k: v for k, v in change.items() if k not in ("question", "source_docs")})
        # An issuer and its regional subsidiary can share the string left after deleting a qualifier.
        # Keep the issuer's actual short name, e.g. 晶科能源, distinct from 晶科能源（肥东）有限公司.
        relations = q.get("gold_relations", [])
        names = [aliases for row in relations for aliases in row.values()]
        for aliases in names:
            match = re.fullmatch(r"(.+)\([^()]+\)(股份有限公司|有限责任公司|有限公司)", normalized(aliases[0]))
            if match and any(match[1] in map(normalized, other) and other[0] != aliases[0] for other in names):
                bare = {match[1], match[1] + match[2]}
                aliases[:] = [a for a in aliases if normalized(a) not in bare]
    return questions


def load_set(work, filename):
    qs = read_json(work / filename)
    if filename == "guarantee_bench_v1.json":
        return qs
    review_questions(work, qs)
    # Older question files stored event indices; the frozen benchmark embeds the verified amounts.
    bench = work / "guarantee_bench_v1.json"
    if bench.exists():
        by_text = {q["question"]: q for q in read_json(bench)}
        for q in qs:
            frozen = by_text.get(q["question"], {})
            if q.get("hops") == frozen.get("hops") and frozen.get("event_amounts"):
                q.setdefault("event_amounts", frozen["event_amounts"])
    return qs
