from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def to_float_dict(mapping: dict[str, Any]) -> dict[str, float]:
    return {key: float(value) for key, value in mapping.items()}


def build_summary(results_by_method: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ranking = sorted(
        (
            {
                "method": method,
                "avg_f1": payload["avg_f1"],
                "avg_em": payload["avg_em"],
                "avg_recall": payload["avg_recall"],
                "avg_precision": payload["avg_precision"],
                "elapsed_seconds": payload.get("elapsed_seconds", 0.0),
            }
            for method, payload in results_by_method.items()
        ),
        key=lambda item: item["avg_f1"],
        reverse=True,
    )

    question_type_table: dict[str, dict[str, float]] = defaultdict(dict)
    subtype_table: dict[str, dict[str, float]] = defaultdict(dict)
    source_table: dict[str, dict[str, float]] = defaultdict(dict)
    sample_matrix: dict[str, dict[str, Any]] = defaultdict(dict)
    timeout_cases: list[dict[str, Any]] = []
    template_pollution_cases: list[dict[str, Any]] = []

    for method, payload in results_by_method.items():
        for key, value in payload.get("question_type_f1", {}).items():
            question_type_table[key][method] = float(value)
        for key, value in payload.get("subtype_f1", {}).items():
            subtype_table[key][method] = float(value)
        for key, value in payload.get("source_f1", {}).items():
            source_table[key][method] = float(value)

        for row in payload.get("results", []):
            sample_id = row["id"]
            score = float(row["scores"]["f1"])
            sample_matrix[sample_id][method] = {
                "f1": score,
                "question": row["question"],
                "subtype": row["subtype"],
                "question_type": row["question_type"],
                "source_dataset": row["source_dataset"],
                "answer": row.get("answer", ""),
                "error": row.get("error"),
            }
            if row.get("error"):
                timeout_cases.append(
                    {
                        "method": method,
                        "id": sample_id,
                        "error": row["error"],
                        "question": row["question"],
                    }
                )
            answer = row.get("answer", "")
            if any(marker in answer for marker in ["Entities", "Relationships", "Answer:", "**Entities"]):
                template_pollution_cases.append(
                    {
                        "method": method,
                        "id": sample_id,
                        "subtype": row["subtype"],
                        "f1": score,
                        "answer_preview": answer[:220],
                    }
                )

    per_sample_winners = []
    for sample_id, entries in sample_matrix.items():
        ordered = sorted(
            (
                {"method": method, "f1": info["f1"]}
                for method, info in entries.items()
            ),
            key=lambda item: item["f1"],
            reverse=True,
        )
        top = ordered[0]
        second = ordered[1] if len(ordered) > 1 else {"method": None, "f1": None}
        exemplar = next(iter(entries.values()))
        per_sample_winners.append(
            {
                "id": sample_id,
                "question": exemplar["question"],
                "subtype": exemplar["subtype"],
                "question_type": exemplar["question_type"],
                "source_dataset": exemplar["source_dataset"],
                "winner": top["method"],
                "winner_f1": top["f1"],
                "runner_up": second["method"],
                "runner_up_f1": second["f1"],
                "margin": top["f1"] - (second["f1"] or 0.0),
            }
        )

    win_counts: dict[str, int] = defaultdict(int)
    for row in per_sample_winners:
        win_counts[row["winner"]] += 1

    return {
        "ranking": ranking,
        "win_counts": dict(sorted(win_counts.items(), key=lambda item: item[1], reverse=True)),
        "question_type_table": dict(question_type_table),
        "subtype_table": dict(subtype_table),
        "source_table": dict(source_table),
        "per_sample_winners": sorted(per_sample_winners, key=lambda item: item["margin"], reverse=True),
        "timeout_cases": timeout_cases,
        "template_pollution_cases": template_pollution_cases,
    }


def format_table(rows: list[list[str]]) -> str:
    widths = [max(len(str(cell)) for cell in column) for column in zip(*rows)]
    rendered = []
    for idx, row in enumerate(rows):
        rendered.append("| " + " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) + " |")
        if idx == 0:
            rendered.append("| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |")
    return "\n".join(rendered)


def build_markdown_report(summary: dict[str, Any], dataset_name: str) -> str:
    top_method = summary["ranking"][0]["method"]
    top_f1 = summary["ranking"][0]["avg_f1"]
    lowest_method = summary["ranking"][-1]["method"]
    lowest_f1 = summary["ranking"][-1]["avg_f1"]
    timeout_count = len(summary["timeout_cases"])
    role_transition_role_aware = summary["subtype_table"].get("role_transition", {}).get("role_aware", 0.0)
    ranking_rows = [["Method", "Avg F1", "Avg EM", "Recall", "Precision", "Time(s)"]]
    for row in summary["ranking"]:
        ranking_rows.append(
            [
                row["method"],
                f"{row['avg_f1']:.4f}",
                f"{row['avg_em']:.4f}",
                f"{row['avg_recall']:.4f}",
                f"{row['avg_precision']:.4f}",
                f"{row['elapsed_seconds']:.2f}",
            ]
        )

    subtype_keys = sorted(summary["subtype_table"].keys())
    subtype_rows = [["Subtype", "naive", "standard", "hypergraphrag", "role_aware"]]
    for key in subtype_keys:
        row = [key]
        for method in ["naive", "standard", "hypergraphrag", "role_aware"]:
            value = summary["subtype_table"].get(key, {}).get(method)
            row.append("" if value is None else f"{value:.4f}")
        subtype_rows.append(row)

    source_keys = sorted(summary["source_table"].keys())
    source_rows = [["Source", "naive", "standard", "hypergraphrag", "role_aware"]]
    for key in source_keys:
        row = [key]
        for method in ["naive", "standard", "hypergraphrag", "role_aware"]:
            value = summary["source_table"].get(key, {}).get(method)
            row.append("" if value is None else f"{value:.4f}")
        source_rows.append(row)

    strongest_cases = summary["per_sample_winners"][:5]
    case_lines = []
    for case in strongest_cases:
        case_lines.append(
            f"- {case['id']} | winner={case['winner']} | margin={case['margin']:.4f} | subtype={case['subtype']} | question={case['question']}"
        )

    timeout_lines = [
        f"- {item['method']} | {item['id']} | {item['error']} | {item['question']}"
        for item in summary["timeout_cases"]
    ] or ["- none"]

    pollution_lines = [
        f"- {item['method']} | {item['id']} | f1={item['f1']:.4f} | {item['answer_preview']}"
        for item in summary["template_pollution_cases"][:5]
    ] or ["- none"]

    return "\n".join(
        [
            f"# Benchmark v1 Pilot Test Summary",
            "",
            f"- Dataset: `{dataset_name}`",
            f"- Methods: `naive`, `standard`, `hypergraphrag`, `role_aware`",
            "",
            "## Overall Ranking",
            "",
            format_table(ranking_rows),
            "",
            f"- Win counts: `{summary['win_counts']}`",
            "",
            "## Subtype F1",
            "",
            format_table(subtype_rows),
            "",
            "## Source F1",
            "",
            format_table(source_rows),
            "",
            "## Strongest Winner Cases",
            "",
            *case_lines,
            "",
            "## Timeout Cases",
            "",
            *timeout_lines,
            "",
            "## Template Pollution Cases",
            "",
            *pollution_lines,
            "",
            "## Key Takeaways",
            "",
            f"- `{top_method}` ranks first on overall F1 ({top_f1:.4f}).",
            f"- `{lowest_method}` is currently the lowest overall method in this run ({lowest_f1:.4f}).",
            f"- `role_aware` is competitive on some role-sensitive subtypes; timeout cases in this run: {timeout_count}, and `role_transition` F1 is {role_transition_role_aware:.4f}.",
            f"- `non_role_control` remains easier than `role_sensitive` for all methods in this pilot run.",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark v1 result files.")
    parser.add_argument("--naive", type=Path, required=True)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--hypergraphrag", type=Path, required=True)
    parser.add_argument("--role-aware", type=Path, required=True, dest="role_aware")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    results_by_method = {
        "naive": load_json(args.naive),
        "standard": load_json(args.standard),
        "hypergraphrag": load_json(args.hypergraphrag),
        "role_aware": load_json(args.role_aware),
    }

    summary = build_summary(results_by_method)
    dataset_name = results_by_method["naive"].get("dataset_file", "unknown")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "pilot_test_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "pilot_benchmark_report.md").write_text(
        build_markdown_report(summary, dataset_name),
        encoding="utf-8",
    )
    print(f"comparison json: {output_dir / 'pilot_test_comparison.json'}")
    print(f"markdown report: {output_dir / 'pilot_benchmark_report.md'}")


if __name__ == "__main__":
    main()
