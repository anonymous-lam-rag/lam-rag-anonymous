#!/usr/bin/env python3
"""Paired bootstrap significance test from two JSONL result files.

Usage:
    python scripts/bootstrap_significance_from_jsonl.py \
        --file_a logs/910036-sstab-main-lam-full-s42-ramdocs-qwen1p5b.jsonl \
        --file_b logs/910035-sstab-main-madam-s42-ramdocs-qwen1p5b.jsonl \
        --metric f1 \
        --n_bootstrap 10000 \
        --label_a "LaM(full)" --label_b "MADAM-RAG"

Pairs examples by index (row order). Computes delta = A - B per example,
then uses paired bootstrap resampling to produce a 95% CI on the mean delta.
"""

import argparse
import json
import numpy as np
import sys


def load_metric(path: str, metric: str):
    """Load per-example metric values from a JSONL file."""
    values = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            val = rec.get(metric)
            if val is None:
                raise KeyError(f"Metric '{metric}' not found in {path}. "
                               f"Available keys: {list(rec.keys())}")
            values.append(float(val))
    return np.array(values)


def paired_bootstrap(a: np.ndarray, b: np.ndarray,
                     n_bootstrap: int = 10000, seed: int = 0,
                     alpha: float = 0.05):
    """Paired bootstrap test.  Returns dict with delta, CI, p-value estimate."""
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    n = len(a)
    delta = a - b  # per-example deltas
    observed_mean = delta.mean()

    rng = np.random.RandomState(seed)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = delta[idx].mean()

    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))

    # Two-sided p-value: fraction of bootstrap samples on the opposite side of 0
    if observed_mean >= 0:
        p_val = (boot_means <= 0).mean()
    else:
        p_val = (boot_means >= 0).mean()
    # Multiply by 2 for two-sided, cap at 1.0
    p_val = min(float(p_val) * 2, 1.0)

    ci_crosses_zero = (lo <= 0 <= hi)

    return {
        "n_examples": int(n),
        "observed_mean_delta": float(observed_mean),
        "bootstrap_mean": float(boot_means.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_crosses_zero": bool(ci_crosses_zero),
        "p_value_approx": float(p_val),
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file_a", required=True, help="JSONL for method A (treatment)")
    parser.add_argument("--file_b", required=True, help="JSONL for method B (baseline)")
    parser.add_argument("--metric", default="f1", help="Metric key in JSONL (default: f1)")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--label_a", default="A")
    parser.add_argument("--label_b", default="B")
    args = parser.parse_args()

    a = load_metric(args.file_a, args.metric)
    b = load_metric(args.file_b, args.metric)

    result = paired_bootstrap(a, b, args.n_bootstrap, args.seed, args.alpha)

    print(f"Comparison: {args.label_a} vs {args.label_b}")
    print(f"  Metric: {args.metric}")
    print(f"  N examples: {result['n_examples']}")
    print(f"  Mean {args.label_a}: {a.mean():.6f}")
    print(f"  Mean {args.label_b}: {b.mean():.6f}")
    print(f"  Observed Δ ({args.label_a} - {args.label_b}): {result['observed_mean_delta']:+.6f}")
    ci_pct = int((1 - args.alpha) * 100)
    print(f"  {ci_pct}% Bootstrap CI: [{result['ci_lo']:+.6f}, {result['ci_hi']:+.6f}]")
    print(f"  CI crosses zero: {result['ci_crosses_zero']}")
    print(f"  Approx p-value (two-sided): {result['p_value_approx']:.4f}")

    # Output JSON for machine consumption
    result["label_a"] = args.label_a
    result["label_b"] = args.label_b
    result["metric"] = args.metric
    result["mean_a"] = float(a.mean())
    result["mean_b"] = float(b.mean())
    result["file_a"] = args.file_a
    result["file_b"] = args.file_b
    print(f"\nJSON: {json.dumps(result)}")


if __name__ == "__main__":
    main()
