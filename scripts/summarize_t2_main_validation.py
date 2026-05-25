#!/usr/bin/env python3
"""Summarize T=2 main-table historical re-aggregation validation.

This script reads completed mechanism-compatible T=2 re-aggregation outputs and
compares them with the corresponding true T=2 LaM-RAG jobs. It does not call a
model; it only checks provenance, selection agreement, answer-set agreement, and
metric deltas.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import normalize_answer  # noqa: E402


MATERIALS_DIR = ROOT / "experiments" / "active" / "materials"
DATE_PREFIX = "2026-05-10"


SPECS = [
    {
        "dataset": "RAMDocs",
        "model": "Qwen-1.5B",
        "source_job": "910061",
        "true_t2_job": "910556",
        "reagg_jsonl": "logs/reagg-t2-r1/910061-ramdocs-qwen1p5b-full.jsonl",
        "summary_json": "logs/reagg-t2-r1/910061-ramdocs-qwen1p5b-full-summary.json",
        "true_jsonl": "logs/910556-main-t2-lam-r2-s42-ramdocs-qwen1p5b.jsonl",
    },
    {
        "dataset": "RAMDocs",
        "model": "Qwen-7B",
        "source_job": "910219",
        "true_t2_job": "910557",
        "reagg_jsonl": "logs/reagg-t2-r1/910219-ramdocs-qwen7b-full.jsonl",
        "summary_json": "logs/reagg-t2-r1/910219-ramdocs-qwen7b-full-summary.json",
        "true_jsonl": "logs/910557-main-t2-lam-r2-s42-ramdocs-qwen7b.jsonl",
    },
    {
        "dataset": "RAMDocs",
        "model": "Llama-8B",
        "source_job": "910283",
        "true_t2_job": "910568",
        "reagg_jsonl": "logs/reagg-t2-r1/910283-ramdocs-llama8b-full.jsonl",
        "summary_json": "logs/reagg-t2-r1/910283-ramdocs-llama8b-full-summary.json",
        "true_jsonl": "logs/910568-main-t2-lam-r2-s42-ramdocs-llama8b.jsonl",
    },
    {
        "dataset": "AmbigDocs",
        "model": "Qwen-1.5B",
        "source_job": "910064",
        "true_t2_job": "910559",
        "reagg_jsonl": "logs/reagg-t2-r7/910064-ambigdocs-qwen1p5b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910064-ambigdocs-qwen1p5b-full-summary.json",
        "true_jsonl": "logs/910559-main-t2-lam-r2-s42-ambigdocs-qwen1p5b.jsonl",
    },
    {
        "dataset": "AmbigDocs",
        "model": "Qwen-7B",
        "source_job": "910223",
        "true_t2_job": "910560",
        "reagg_jsonl": "logs/reagg-t2-r7/910223-ambigdocs-qwen7b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910223-ambigdocs-qwen7b-full-summary.json",
        "true_jsonl": "logs/910560-main-t2-lam-r2-s42-ambigdocs-qwen7b.jsonl",
    },
    {
        "dataset": "AmbigDocs",
        "model": "Llama-8B",
        "source_job": "910287",
        "true_t2_job": "910569",
        "reagg_jsonl": "logs/reagg-t2-r7/910287-ambigdocs-llama8b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910287-ambigdocs-llama8b-full-summary.json",
        "true_jsonl": "logs/910569-main-t2-lam-r2-s42-ambigdocs-llama8b.jsonl",
    },
    {
        "dataset": "FaithEval-both",
        "model": "Qwen-1.5B",
        "source_job": "910067",
        "true_t2_job": "910562",
        "reagg_jsonl": "logs/reagg-t2-r7/910067-faitheval-both-qwen1p5b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910067-faitheval-both-qwen1p5b-full-summary.json",
        "true_jsonl": "logs/910562-main-t2-lam-r2-s42-faitheval-both-qwen1p5b.jsonl",
    },
    {
        "dataset": "FaithEval-both",
        "model": "Qwen-7B",
        "source_job": "910276",
        "true_t2_job": "910567",
        "reagg_jsonl": "logs/reagg-t2-r7/910276-faitheval-both-qwen7b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910276-faitheval-both-qwen7b-full-summary.json",
        "true_jsonl": "logs/910567-main-t2-lam-r2-s42-faitheval-both-qwen7b.jsonl",
    },
    {
        "dataset": "FaithEval-both",
        "model": "Llama-8B",
        "source_job": "910291",
        "true_t2_job": "910566",
        "reagg_jsonl": "logs/reagg-t2-r7/910291-faitheval-both-llama8b-full.jsonl",
        "summary_json": "logs/reagg-t2-r7/910291-faitheval-both-llama8b-full-summary.json",
        "true_jsonl": "logs/910566-main-t2-lam-r2-s42-faitheval-both-llama8b.jsonl",
    },
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def answer_set(record: dict[str, Any]) -> set[str]:
    answers = record.get("final_answers") or record.get("pred_answers") or []
    return {normalize_answer(str(answer)) for answer in answers if str(answer).strip()}


def pct_mean(rows: list[dict[str, Any]], key: str) -> float:
    return 100.0 * mean(float(row.get(key, 0.0)) for row in rows)


def f1_values(by_index: dict[Any, dict[str, Any]], indices: list[Any]) -> list[float]:
    return [float(by_index[idx].get("f1", 0.0)) for idx in indices]


def build_row(spec: dict[str, str]) -> dict[str, Any]:
    reagg_path = ROOT / spec["reagg_jsonl"]
    true_path = ROOT / spec["true_jsonl"]
    summary_path = ROOT / spec["summary_json"]
    missing = [str(path) for path in (reagg_path, true_path, summary_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing validation input(s): " + ", ".join(missing))

    reagg_rows = read_jsonl(reagg_path)
    true_rows = read_jsonl(true_path)
    summary = read_json(summary_path)

    reagg_by_idx = {row.get("index", i): row for i, row in enumerate(reagg_rows)}
    true_by_idx = {row.get("index", i): row for i, row in enumerate(true_rows)}
    common = sorted(set(reagg_by_idx) & set(true_by_idx))
    if not common:
        raise ValueError(f"No common indices for {spec['source_job']} -> {spec['true_t2_job']}")

    selection_match = sum(
        1
        for idx in common
        if reagg_by_idx[idx].get("final_answer_round") == true_by_idx[idx].get("final_answer_round")
    )
    answer_match = sum(1 for idx in common if answer_set(reagg_by_idx[idx]) == answer_set(true_by_idx[idx]))
    reagg_f1 = pct_mean([reagg_by_idx[idx] for idx in common], "f1")
    true_f1 = pct_mean([true_by_idx[idx] for idx in common], "f1")
    reagg_em = pct_mean([reagg_by_idx[idx] for idx in common], "em")
    true_em = pct_mean([true_by_idx[idx] for idx in common], "em")
    reagg_precision = pct_mean([reagg_by_idx[idx] for idx in common], "precision")
    true_precision = pct_mean([true_by_idx[idx] for idx in common], "precision")
    reagg_recall = pct_mean([reagg_by_idx[idx] for idx in common], "recall")
    true_recall = pct_mean([true_by_idx[idx] for idx in common], "recall")
    selected_counts = Counter((row.get("reaggregation") or {}).get("selected_round") for row in reagg_rows)
    agg_counts = Counter((row.get("reaggregation") or {}).get("aggregation_source") for row in reagg_rows)

    return {
        "dataset": spec["dataset"],
        "model": spec["model"],
        "source_job": spec["source_job"],
        "true_t2_job": spec["true_t2_job"],
        "n": len(reagg_rows),
        "common_n": len(common),
        "metric_coverage_n": summary.get("metric_coverage_n"),
        "gold_mismatch_count": summary.get("gold_mismatch_count"),
        "missing_question_count": summary.get("missing_question_count"),
        "missing_generation_count": summary.get("missing_generation_count"),
        "selected_round1": selected_counts.get("round1", 0),
        "selected_round2": selected_counts.get("round2", 0),
        "existing_aggregation": agg_counts.get("existing_round_aggregation", 0),
        "generated_aggregation": agg_counts.get("generated_text_aggregator", 0),
        "selection_match_rate": 100.0 * selection_match / len(common),
        "answer_set_match_rate": 100.0 * answer_match / len(common),
        "true_t2_em": true_em,
        "reagg_em": reagg_em,
        "delta_em": reagg_em - true_em,
        "true_t2_precision": true_precision,
        "reagg_precision": reagg_precision,
        "delta_precision": reagg_precision - true_precision,
        "true_t2_recall": true_recall,
        "reagg_recall": reagg_recall,
        "delta_recall": reagg_recall - true_recall,
        "true_t2_f1": true_f1,
        "reagg_f1": reagg_f1,
        "delta_f1": reagg_f1 - true_f1,
        "source_t3_f1": summary.get("source_f1"),
        "summary_json": spec["summary_json"],
        "reagg_jsonl": spec["reagg_jsonl"],
        "true_jsonl": spec["true_jsonl"],
    }


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# T=2 Main-Table Historical Re-aggregation Validation",
        "",
        "本文件由 `scripts/summarize_t2_main_validation.py` 生成，只读取已完成 JSONL 与 summary，不调用模型。",
        "",
        "| Dataset | Model | Source T=3 | True T=2 | n | R1/R2 selected | Existing/Generated agg | Selection match | Answer-set match | True F1 | Reagg F1 | ΔF1 | Integrity |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        integrity = (
            f"coverage {row['metric_coverage_n']}/{row['n']}; "
            f"gold mismatch {row['gold_mismatch_count']}; "
            f"missing gen {row['missing_generation_count']}"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["model"],
                    f"`{row['source_job']}`",
                    f"`{row['true_t2_job']}`",
                    str(row["n"]),
                    f"{row['selected_round1']}/{row['selected_round2']}",
                    f"{row['existing_aggregation']}/{row['generated_aggregation']}",
                    fmt(row["selection_match_rate"]),
                    fmt(row["answer_set_match_rate"]),
                    fmt(row["true_t2_f1"]),
                    fmt(row["reagg_f1"]),
                    f"{row['delta_f1']:+.2f}",
                    integrity,
                ]
            )
            + " |"
        )
    mean_abs_delta = mean(abs(float(row["delta_f1"])) for row in rows)
    worst = max(rows, key=lambda row: abs(float(row["delta_f1"])))
    full_integrity = all(
        int(row["metric_coverage_n"]) == int(row["n"])
        and int(row["gold_mismatch_count"]) == 0
        and int(row["missing_question_count"]) == 0
        and int(row["missing_generation_count"]) == 0
        for row in rows
    )
    lines += [
        "",
        "## 汇总结论",
        "",
        f"- 9 个 validation cell 的平均绝对 F1 偏差为 `{mean_abs_delta:.2f}`。",
        f"- 最大 F1 偏差来自 `{worst['dataset']} / {worst['model']}`：`{worst['delta_f1']:+.2f}`。",
        f"- 完整性检查：{'通过' if full_integrity else '需要复核'}。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    MATERIALS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [build_row(spec) for spec in SPECS]
    dataset_order = {"RAMDocs": 0, "AmbigDocs": 1, "FaithEval-both": 2}
    model_order = {"Qwen-1.5B": 0, "Qwen-7B": 1, "Llama-8B": 2}
    rows.sort(key=lambda row: (dataset_order[row["dataset"]], model_order[row["model"]]))
    write_csv(MATERIALS_DIR / f"{DATE_PREFIX}-t2-r7-main-validation.csv", rows)
    write_md(MATERIALS_DIR / f"{DATE_PREFIX}-t2-r7-main-validation.md", rows)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "output_csv": str(MATERIALS_DIR / f"{DATE_PREFIX}-t2-r7-main-validation.csv"),
                "output_md": str(MATERIALS_DIR / f"{DATE_PREFIX}-t2-r7-main-validation.md"),
                "mean_abs_delta_f1": mean(abs(float(row["delta_f1"])) for row in rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
