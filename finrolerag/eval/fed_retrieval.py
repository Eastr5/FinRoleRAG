"""Retrieval metrics from the exact passages delivered to the reader."""

from __future__ import annotations


def fed_metrics(rows: list[dict]) -> dict:
    ranks = []
    for row in rows:
        ids = row["fed_chunk_ids"][:5]
        gold = row["gold_chunk_id"]
        ranks.append(ids.index(gold) + 1 if gold in ids else 0)
    n = len(ranks)
    return {
        **{f"recall@{k}": round(sum(0 < rank <= k for rank in ranks) / max(1, n), 4) for k in (1, 3, 5)},
        "mrr@5": round(sum(1 / rank for rank in ranks if rank) / max(1, n), 4),
    }


def update_fed_metrics(overall: dict, named: dict, records: dict, named_ids: set[str]) -> None:
    for method, rows in records.items():
        if len(rows) != overall["count"] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Incomplete records for {method}")
        subset = [r for r in rows if r["id"] in named_ids]
        if len(subset) != named["count"]:
            raise ValueError(f"Incomplete named records for {method}")
        overall[method] = fed_metrics(rows)
        named[method] = fed_metrics(subset)
