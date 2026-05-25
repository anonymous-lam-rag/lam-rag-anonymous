#!/usr/bin/env python3
"""Evaluate a prediction JSONL produced by LAM-RAG/baseline scripts."""

import argparse
import json
from pathlib import Path

from utils import _coerce_gold_answers, em_score, prf1_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Prediction JSONL path.")
    parser.add_argument("--out", default=None, help="Optional metrics JSON path.")
    args = parser.parse_args()

    rows = []
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    total_em = 0.0
    total_p = 0.0
    total_r = 0.0
    total_f1 = 0.0
    counted = 0

    for row in rows:
        gold = _coerce_gold_answers(row.get("gold_answers", []))
        pred = row.get("final_answers")
        if pred is None:
            pred = row.get("pred_answers", row.get("answers", []))
        if isinstance(pred, str):
            pred = [pred]

        total_em += em_score(pred, gold)
        p, r, f1 = prf1_scores(pred, gold)
        total_p += p
        total_r += r
        total_f1 += f1
        counted += 1

    metrics = {
        "count": counted,
        "em": total_em / counted if counted else 0.0,
        "precision": total_p / counted if counted else 0.0,
        "recall": total_r / counted if counted else 0.0,
        "f1": total_f1 / counted if counted else 0.0,
    }

    print(json.dumps(metrics, indent=2, sort_keys=True))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
