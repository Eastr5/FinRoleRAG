"""Audit reuse of evidence in the archived s9 experiment and the frozen guarantee benchmark."""
from collections import Counter, defaultdict
from itertools import combinations

from guarantee_names import normalized

LEVELS = ("question", "issuer", "filing", "chunk", "annotated_event")


def evidence(q):
    docs = set(q["gold_docs"])
    events = {tuple(normalized(e.get(k, "")) for k in
                    ("doc_id", "date", "事项类型", "担保方", "被担保方", "债权人", "金额", "担保方式", "原文"))
              for e in q.get("source_events", [])}
    return {"question": {normalized(q["question"])}, "issuer": {d.split("_", 1)[0] for d in docs},
            "filing": docs, "chunk": {c for h in q["hops"] for c in h["gold_chunks"]}, "annotated_event": events}


def independence_report(questions):
    by_id = {q["qid"]: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError("Duplicate question id in benchmark")
    keys = {qid: evidence(q) for qid, q in by_id.items()}
    s9 = sorted(qid for qid, q in by_id.items() if q["set"] == "questions.json")
    third = sorted(qid for qid, q in by_id.items() if q["batch"] == 3)
    earlier = sorted(set(by_id) - set(third))

    def compare(left, right):
        result = {}
        for field in LEVELS:
            a = set().union(*(keys[q][field] for q in left))
            b = set().union(*(keys[q][field] for q in right))
            result[field] = {"shared": len(a & b), "left_questions": sum(bool(keys[q][field] & b) for q in left),
                             "right_questions": sum(bool(keys[q][field] & a) for q in right)}
        return result

    def within(ids):
        pairs = Counter()
        involved = defaultdict(set)
        clusters = [{q} for q in ids]
        for a, b in combinations(ids, 2):
            for field in keys[a]:
                if keys[a][field] & keys[b][field]:
                    pairs[field] += 1
                    involved[field].update((a, b))
            if keys[a]["filing"] & keys[b]["filing"]:
                joined = [c for c in clusters if a in c or b in c]
                if len(joined) == 2:
                    clusters.remove(joined[1])
                    joined[0].update(joined[1])
        return {"questions": len(ids), "pairs_sharing": {field: pairs[field] for field in LEVELS},
                "questions_sharing": {field: len(involved[field]) for field in LEVELS},
                "distinct": {field: len(set().union(*(keys[q][field] for q in ids))) for field in LEVELS},
                "with_annotated_events": sum(bool(keys[q]["annotated_event"]) for q in ids),
                "filing_components": sorted(sorted(c) for c in clusters)}

    return {
        "s9": within(s9), "all": within(sorted(by_id)),
        "s9_vs_later": compare(s9, sorted(set(by_id) - set(s9))),
        "batch3_vs_earlier": compare(third, earlier),
        "batch3_qids": third, "earlier_qids": earlier,
        "shared_batch_question_types": sorted({by_id[q]["type"] for q in third} & {by_id[q]["type"] for q in earlier}),
        "questions_with_annotated_events": sum(bool(k["annotated_event"]) for k in keys.values()),
    }
