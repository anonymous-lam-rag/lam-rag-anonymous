#!/usr/bin/env python3
"""Mechanism-compatible T=2 re-aggregation from saved round outputs.

The script reuses historical round1/round2 agent outputs and applies the
current T=2 final-source rule:

  if round2 survivor answer set == round1 survivor answer set -> aggregate round1
  otherwise -> aggregate round2

It can run in audit/select-only mode without loading a model, or in aggregate
mode where missing final aggregations are generated with the target backbone.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import (  # noqa: E402
    em_score,
    em_score_single,
    get_model,
    infer_dataset_name,
    normalize_answer,
    prf1_scores,
    prf1_scores_single,
    use_single_answer_branch,
)


def _load_lam_module():
    path = ROOT / "LaM-refine.py"
    spec = importlib.util.spec_from_file_location("lam_refine_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def _safe_job_id(path: Path) -> str:
    return path.name.split(".", 1)[0].split("-", 1)[0]


def _answer_set(answers: list[Any]) -> set[str]:
    return {normalize_answer(str(a)) for a in (answers or []) if str(a).strip()}


def _metric(pred: list[str], gold: list[str], dataset_name: str, answer_mode: str) -> dict[str, float | int]:
    if use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode):
        pred_one = pred[0] if pred else ""
        em = em_score_single(pred_one, gold, dataset_name=dataset_name)
        precision, recall, f1 = prf1_scores_single(pred_one, gold, dataset_name=dataset_name)
    else:
        em = em_score(pred, gold, dataset_name)
        precision, recall, f1 = prf1_scores(pred, gold, dataset_name)
    return {
        "em": int(em),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _mean_metric(rows: list[dict[str, Any]], prefix: str = "") -> dict[str, float]:
    usable = [r for r in rows if all(k in r for k in ("em", "precision", "recall", "f1"))]
    if not usable:
        return {f"{prefix}em": 0.0, f"{prefix}precision": 0.0, f"{prefix}recall": 0.0, f"{prefix}f1": 0.0}
    return {
        f"{prefix}em": 100.0 * mean(float(r["em"]) for r in usable),
        f"{prefix}precision": 100.0 * mean(float(r["precision"]) for r in usable),
        f"{prefix}recall": 100.0 * mean(float(r["recall"]) for r in usable),
        f"{prefix}f1": 100.0 * mean(float(r["f1"]) for r in usable),
    }


def _hash_agent_outputs(outputs: list[Any]) -> str:
    payload = json.dumps(outputs or [], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _coerce_gold(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value)]


def _dataset_item(dataset_rows: list[dict[str, Any]] | None, index: Any) -> dict[str, Any]:
    if dataset_rows is None:
        return {}
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return {}
    if idx < 0 or idx >= len(dataset_rows):
        return {}
    return dataset_rows[idx]


def _question_from(record: dict[str, Any], dataset_row: dict[str, Any]) -> str:
    for key in ("question", "query"):
        if record.get(key):
            return str(record[key])
        if dataset_row.get(key):
            return str(dataset_row[key])
    return ""


def _gold_from(record: dict[str, Any], dataset_row: dict[str, Any]) -> list[str]:
    gold = _coerce_gold(record.get("gold_answers"))
    if gold:
        return gold
    return _coerce_gold(dataset_row.get("gold_answers"))


def _gold_consistent(record: dict[str, Any], dataset_row: dict[str, Any]) -> bool | None:
    if not dataset_row:
        return None
    rec_gold = _coerce_gold(record.get("gold_answers"))
    data_gold = _coerce_gold(dataset_row.get("gold_answers"))
    if not rec_gold or not data_gold:
        return None
    return _answer_set(rec_gold) == _answer_set(data_gold)


def _select_round(record: dict[str, Any], decision_scope: str, stop_mode: str) -> tuple[str, str]:
    r1 = record.get("round1") or {}
    r2 = record.get("round2") or {}
    if not isinstance(r1, dict) or not isinstance(r2, dict):
        raise ValueError("record must contain round1 and round2 dictionaries")

    suffix = "_all" if decision_scope == "pre_prune" else ""
    prev_answers = r1.get(f"answers{suffix}") or []
    curr_answers = r2.get(f"answers{suffix}") or []

    if stop_mode in {"agent_answers_set", "cluster"}:
        prev_set = _answer_set(prev_answers)
        curr_set = _answer_set(curr_answers)
        converged = bool(curr_set) and prev_set == curr_set
    else:
        if len(prev_answers) == len(curr_answers):
            converged = True
            for prev, curr in zip(prev_answers, curr_answers):
                a = normalize_answer(str(prev))
                b = normalize_answer(str(curr))
                if (a in b) or (b in a):
                    continue
                converged = False
                break
        else:
            prev_set = _answer_set(prev_answers)
            curr_set = _answer_set(curr_answers)
            converged = bool(curr_set) and prev_set == curr_set

    if converged:
        return "round1", "converged_pre"
    return "round2", "max_rounds"


def _parse_with_lam(lam, aggregation: str, dataset_name: str, answer_mode: str) -> list[str]:
    answers = lam.parse_aggregator_answers(aggregation or "", dataset_name, answer_mode=answer_mode)
    return [str(x) for x in (answers or [])]


def _reference_summary(
    rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if reference_rows is None:
        return {}
    ref_by_index = {r.get("index", i): r for i, r in enumerate(reference_rows)}
    matched = 0
    selection_match = 0
    f1_deltas: list[float] = []
    em_deltas: list[float] = []
    for i, row in enumerate(rows):
        idx = row.get("index", i)
        ref = ref_by_index.get(idx)
        if ref is None:
            continue
        matched += 1
        if row.get("final_answer_round") == ref.get("final_answer_round"):
            selection_match += 1
        if "f1" in row and ref.get("f1") is not None:
            f1_deltas.append(float(row["f1"]) - float(ref["f1"]))
        if "em" in row and ref.get("em") is not None:
            em_deltas.append(float(row["em"]) - float(ref["em"]))
    return {
        "reference_n": len(reference_rows),
        "reference_matched_n": matched,
        "reference_selection_match_n": selection_match,
        "reference_selection_match_rate": (selection_match / matched) if matched else None,
        "reference_mean_delta_f1": (100.0 * mean(f1_deltas)) if f1_deltas else None,
        "reference_mean_delta_em": (100.0 * mean(em_deltas)) if em_deltas else None,
    }


def _source_metric_payload(record: dict[str, Any]) -> dict[str, float | None]:
    return {
        "source_em": record.get("em"),
        "source_precision": record.get("precision"),
        "source_recall": record.get("recall"),
        "source_f1": record.get("f1"),
    }


def _clear_final_payload(out: dict[str, Any]) -> None:
    for key in (
        "em",
        "precision",
        "recall",
        "f1",
        "final_aggregation",
        "final_answers",
        "pred_answers",
        "final_answer_round",
        "final_round",
        "final_source",
        "stop_reason",
        "stop_round",
    ):
        out.pop(key, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--audit-csv", default=None)
    parser.add_argument("--reference-jsonl", default=None)
    parser.add_argument("--mode", choices=("select-only", "aggregate"), default="select-only")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--answer-mode", default="auto")
    parser.add_argument("--decision-scope", choices=("post_prune", "pre_prune"), default="post_prune")
    parser.add_argument("--stop-mode", default="agent_answers_set")
    parser.add_argument("--max-new-tokens-agg", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reuse-existing-aggregation", action="store_true", default=True)
    parser.add_argument("--no-reuse-existing-aggregation", dest="reuse_existing_aggregation", action="store_false")
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_jsonl = Path(args.source_jsonl).resolve()
    data_path = Path(args.data_path).resolve()
    output_jsonl = Path(args.output_jsonl).resolve()
    summary_json = Path(args.summary_json).resolve()
    audit_csv = Path(args.audit_csv).resolve() if args.audit_csv else None
    reference_jsonl = Path(args.reference_jsonl).resolve() if args.reference_jsonl else None

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    if audit_csv:
        audit_csv.parent.mkdir(parents=True, exist_ok=True)

    source_rows = _read_jsonl(source_jsonl)
    dataset_rows = _read_jsonl(data_path)
    reference_rows = _read_jsonl(reference_jsonl) if reference_jsonl else None
    if args.limit > 0:
        source_rows = source_rows[: args.limit]

    dataset_name = args.dataset_name or infer_dataset_name(str(data_path)) or infer_dataset_name(str(source_jsonl)) or "RAMDocs"
    lam = _load_lam_module()

    model = tokenizer = generation_config = None
    if args.mode == "aggregate":
        if not args.model_name:
            raise SystemExit("--model-name is required in aggregate mode")
        model, tokenizer, generation_config = get_model(
            args.model_name,
            max_new_tokens=args.max_new_tokens_agg,
            dtype=args.dtype,
        )
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

    out_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    aggregation_source_counts: dict[str, int] = {}
    missing_generation = 0
    gold_mismatch = 0
    missing_question = 0

    with output_jsonl.open("w", encoding="utf-8") as out_f:
        for local_i, record in enumerate(source_rows):
            idx = record.get("index", local_i)
            dataset_row = _dataset_item(dataset_rows, idx)
            question = _question_from(record, dataset_row)
            gold = _gold_from(record, dataset_row)
            gold_ok = _gold_consistent(record, dataset_row)
            if gold_ok is False:
                gold_mismatch += 1
            if not question:
                missing_question += 1

            source_metric_payload = _source_metric_payload(record)
            selected_round, selection_reason = _select_round(
                record,
                decision_scope=args.decision_scope,
                stop_mode=args.stop_mode,
            )
            selected_counts[selected_round] = selected_counts.get(selected_round, 0) + 1

            round_rec = record.get(selected_round) or {}
            agent_outputs = round_rec.get("agent_outputs_text") or []
            existing_aggregation = str(round_rec.get("aggregation") or "")
            aggregation_source = "missing"
            aggregation = ""
            final_answers: list[str] = []

            if args.reuse_existing_aggregation and existing_aggregation:
                aggregation = existing_aggregation
                aggregation_source = "existing_round_aggregation"
                final_answers = _parse_with_lam(lam, aggregation, dataset_name, args.answer_mode)
            elif args.mode == "aggregate":
                if not agent_outputs:
                    raise ValueError(f"Missing {selected_round}.agent_outputs_text at source index {idx}")
                aggregation = lam.aggregate_responses(
                    question,
                    [str(x) for x in agent_outputs],
                    model,
                    tokenizer,
                    generation_config,
                    joined_text=None,
                    injected=False,
                    conflict_prompt=False,
                    max_new_tokens=args.max_new_tokens_agg,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    dataset_name=dataset_name,
                    answer_mode=args.answer_mode,
                )
                aggregation_source = "generated_text_aggregator"
                final_answers = _parse_with_lam(lam, aggregation, dataset_name, args.answer_mode)
            else:
                missing_generation += 1

            aggregation_source_counts[aggregation_source] = aggregation_source_counts.get(aggregation_source, 0) + 1

            out = copy.deepcopy(record)
            out["question"] = question
            out["gold_answers"] = gold
            out["source_jsonl"] = str(source_jsonl)
            out["source_job_id"] = _safe_job_id(source_jsonl)
            out["source_index"] = idx
            out["source_final_answer_round"] = record.get("final_answer_round")
            out["source_stop_reason"] = record.get("stop_reason")
            out.update(source_metric_payload)
            out["reaggregation_mode"] = "t2_mechanism_text_agg"
            out["reaggregation"] = {
                "source_jsonl": str(source_jsonl),
                "source_job_id": _safe_job_id(source_jsonl),
                "source_index": idx,
                "data_path": str(data_path),
                "dataset_name": dataset_name,
                "decision_scope": args.decision_scope,
                "stop_mode": args.stop_mode,
                "selected_round": selected_round,
                "selection_reason": selection_reason,
                "aggregation_source": aggregation_source,
                "agent_outputs_hash": _hash_agent_outputs(agent_outputs),
                "agent_outputs_count": len(agent_outputs),
                "existing_aggregation_available": bool(existing_aggregation),
                "gold_consistent_with_dataset": gold_ok,
                "question_from_dataset": bool(dataset_row.get("question")) and not record.get("question"),
                "model_name": args.model_name,
                "dtype": args.dtype,
                "do_sample": bool(args.do_sample),
                "max_new_tokens_agg": int(args.max_new_tokens_agg),
                "final_metric_available": False,
            }

            if aggregation:
                out.setdefault(selected_round, {})
                if isinstance(out[selected_round], dict):
                    out[selected_round]["aggregation"] = aggregation
                out["final_aggregation"] = aggregation
                out["final_answers"] = final_answers
                out["pred_answers"] = final_answers
                out["final_answer_round"] = selected_round
                out["final_round"] = selected_round
                out["final_source"] = "prev" if selected_round == "round1" else "curr"
                out["stop_reason"] = selection_reason
                out["stop_round"] = "round2"
                metric = _metric(final_answers, gold, dataset_name, args.answer_mode)
                out.update(metric)
                out["reaggregation"]["final_metric_available"] = True
            else:
                _clear_final_payload(out)

            out_rows.append(out)
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")

            audit_rows.append(
                {
                    "source_job_id": _safe_job_id(source_jsonl),
                    "source_index": idx,
                    "selected_round": selected_round,
                    "selection_reason": selection_reason,
                    "source_final_answer_round": record.get("final_answer_round"),
                    "source_stop_reason": record.get("stop_reason"),
                    "aggregation_source": aggregation_source,
                    "existing_aggregation_available": bool(existing_aggregation),
                    "agent_outputs_count": len(agent_outputs),
                    "gold_consistent_with_dataset": gold_ok,
                    "question_available": bool(question),
                    "final_metric_available": bool(aggregation),
                    "em": out.get("em"),
                    "precision": out.get("precision"),
                    "recall": out.get("recall"),
                    "f1": out.get("f1"),
                }
            )

    if audit_csv:
        fieldnames = list(audit_rows[0].keys()) if audit_rows else []
        with audit_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(audit_rows)

    metric_rows = [r for r in out_rows if "f1" in r]
    source_metric_rows = [
        {
            "em": r.get("em", 0),
            "precision": r.get("precision", 0.0),
            "recall": r.get("recall", 0.0),
            "f1": r.get("f1", 0.0),
        }
        for r in source_rows
    ]
    summary = {
        "source_jsonl": str(source_jsonl),
        "source_job_id": _safe_job_id(source_jsonl),
        "data_path": str(data_path),
        "output_jsonl": str(output_jsonl),
        "audit_csv": str(audit_csv) if audit_csv else None,
        "mode": args.mode,
        "dataset_name": dataset_name,
        "model_name": args.model_name,
        "dtype": args.dtype,
        "n": len(out_rows),
        "selected_counts": selected_counts,
        "aggregation_source_counts": aggregation_source_counts,
        "missing_generation_count": missing_generation,
        "gold_mismatch_count": gold_mismatch,
        "missing_question_count": missing_question,
        "metric_coverage_n": len(metric_rows),
        "metric_scope": "full" if len(metric_rows) == len(out_rows) else "existing_aggregation_subset",
        "source_metric_coverage_n": len(source_metric_rows),
        **_mean_metric(metric_rows, prefix="reagg_"),
        **_mean_metric(source_metric_rows, prefix="source_"),
        **_reference_summary(out_rows, reference_rows),
    }
    if metric_rows and len(metric_rows) == len(out_rows):
        summary.update(
            {
                "delta_vs_source_em": summary["reagg_em"] - summary["source_em"],
                "delta_vs_source_precision": summary["reagg_precision"] - summary["source_precision"],
                "delta_vs_source_recall": summary["reagg_recall"] - summary["source_recall"],
                "delta_vs_source_f1": summary["reagg_f1"] - summary["source_f1"],
            }
        )
    elif metric_rows:
        summary.update(
            {
                "delta_vs_source_em": None,
                "delta_vs_source_precision": None,
                "delta_vs_source_recall": None,
                "delta_vs_source_f1": None,
                "delta_note": "Re-aggregation metrics cover only records with an existing selected-round aggregation; run aggregate mode for full deltas.",
            }
        )

    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
