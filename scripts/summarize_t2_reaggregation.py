#!/usr/bin/env python3
"""Summarize T=2 re-aggregation summaries into CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "logs" / "reagg-t2-r1"
DEFAULT_OUTPUT_DIR = ROOT / "logs" / "reagg-t2-r1"

LABELS = {
    "910037": ("Qwen-1.5B", "LoRA only"),
    "910038": ("Qwen-1.5B", "LoRA + Pruning"),
    "5452": ("Qwen-1.5B", "LoRA + Scaling"),
    "910061": ("Qwen-1.5B", "Full"),
    "910216": ("Qwen-7B", "LoRA only"),
    "910217": ("Qwen-7B", "LoRA + Pruning"),
    "910218": ("Qwen-7B", "LoRA + Scaling"),
    "910219": ("Qwen-7B", "Full"),
    "910280": ("Llama-8B", "LoRA only"),
    "910281": ("Llama-8B", "LoRA + Pruning"),
    "910282": ("Llama-8B", "LoRA + Scaling"),
    "910283": ("Llama-8B", "Full"),
}

MODEL_ORDER = {"Qwen-1.5B": 0, "Qwen-7B": 1, "Llama-8B": 2}
METHOD_ORDER = {"LoRA only": 0, "LoRA + Pruning": 1, "LoRA + Scaling": 2, "Full": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_DIR / "t2-r1-ablation-summary.csv"))
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_DIR / "t2-r1-ablation-summary.md"))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def build_rows(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("*-summary.json")):
        summary = load_json(path)
        source_job_id = str(summary.get("source_job_id", ""))
        model, method = LABELS.get(source_job_id, ("Unknown", "Unknown"))
        n = summary.get("n")
        coverage = summary.get("metric_coverage_n")
        metric_scope = summary.get("metric_scope")
        if not metric_scope:
            metric_scope = "full" if n is not None and coverage == n else "existing_aggregation_subset"
        rows.append(
            {
                "source_job_id": source_job_id,
                "model": model,
                "method": method,
                "summary_path": str(path),
                "output_jsonl": summary.get("output_jsonl"),
                "n": n,
                "metric_scope": metric_scope,
                "metric_coverage_n": coverage,
                "selected_round1": (summary.get("selected_counts") or {}).get("round1", 0),
                "selected_round2": (summary.get("selected_counts") or {}).get("round2", 0),
                "existing_aggregation": (summary.get("aggregation_source_counts") or {}).get("existing_round_aggregation", 0),
                "generated_aggregation": (summary.get("aggregation_source_counts") or {}).get("generated_text_aggregator", 0),
                "missing_generation": summary.get("missing_generation_count"),
                "gold_mismatch": summary.get("gold_mismatch_count"),
                "missing_question": summary.get("missing_question_count"),
                "em": summary.get("reagg_em"),
                "precision": summary.get("reagg_precision"),
                "recall": summary.get("reagg_recall"),
                "f1": summary.get("reagg_f1"),
                "source_em": summary.get("source_em"),
                "source_f1": summary.get("source_f1"),
                "delta_vs_source_f1": summary.get("delta_vs_source_f1"),
            }
        )
    rows.sort(key=lambda r: (MODEL_ORDER.get(str(r["model"]), 99), METHOD_ORDER.get(str(r["method"]), 99)))
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# T=2 Mechanism-Compatible Re-aggregation Summary",
        "",
        "| Model | Variant | n | Metric scope | R1/R2 selected | Existing/Generated agg | EM | Precision | Recall | F1 | Source F1 | ΔF1 | Source |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        selected = f"{row['selected_round1']}/{row['selected_round2']}"
        agg = f"{row['existing_aggregation']}/{row['generated_aggregation']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["method"]),
                    str(row["n"]),
                    str(row["metric_scope"]),
                    selected,
                    agg,
                    fmt(row["em"]),
                    fmt(row["precision"]),
                    fmt(row["recall"]),
                    fmt(row["f1"]),
                    fmt(row["source_f1"]),
                    fmt(row["delta_vs_source_f1"]),
                    f"`{row['source_job_id']}`",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    rows = build_rows(input_dir)
    write_csv(rows, Path(args.output_csv).resolve())
    write_md(rows, Path(args.output_md).resolve())
    print(json.dumps({"rows": len(rows), "input_dir": str(input_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
