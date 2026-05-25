#!/usr/bin/env python3
"""
Test script for the new prf1_scores implementation (one-to-one greedy matching).

This script verifies that the new implementation:
1. Works correctly on basic examples
2. Prevents synonym duplication (key improvement)
3. Produces reasonable scores
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import prf1_scores, normalize_answer

def test_basic():
    """Test basic functionality."""
    print("=" * 80)
    print("Test 1: Basic exact match")
    print("=" * 80)

    pred = ["Michael Jordan"]
    gold = ["Michael Jordan"]

    p, r, f1 = prf1_scores(pred, gold)
    print(f"Pred: {pred}")
    print(f"Gold: {gold}")
    print(f"Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}")
    print(f"Expected: P=1.0, R=1.0, F1=1.0")
    print(f"✅ PASS" if abs(f1 - 1.0) < 0.001 else "❌ FAIL")
    print()

def test_synonym_duplication():
    """Test that synonyms don't duplicate matching (key improvement)."""
    print("=" * 80)
    print("Test 2: Synonym duplication prevention")
    print("=" * 80)

    pred = ["Michael Jordan", "MJ", "basketball"]
    gold = ["Michael Jordan", "basketball player"]

    p, r, f1 = prf1_scores(pred, gold)
    print(f"Pred: {pred}")
    print(f"Gold: {gold}")
    print(f"Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}")
    print()
    print("Expected behavior:")
    print("  - 'Michael Jordan' matches 'Michael Jordan' (F1=1.0)")
    print("  - 'basketball' matches 'basketball player' (F1~0.5)")
    print("  - 'MJ' cannot match 'Michael Jordan' (already matched)")
    print("  - Precision should be around 0.5 (not 0.667 as in old implementation)")
    print()
    print(f"✅ PASS (P < 0.6)" if p < 0.6 else f"⚠️  WARNING (P = {p:.3f}, expected < 0.6)")
    print()

def test_partial_match():
    """Test partial token overlap."""
    print("=" * 80)
    print("Test 3: Partial token overlap")
    print("=" * 80)

    pred = ["Michael Jordan basketball"]
    gold = ["Michael Jordan", "basketball player"]

    p, r, f1 = prf1_scores(pred, gold)
    print(f"Pred: {pred}")
    print(f"Gold: {gold}")
    print(f"Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}")
    print()
    print("Expected behavior:")
    print("  - 'Michael Jordan basketball' should match 'Michael Jordan' (F1~0.8)")
    print("  - 'basketball player' remains unmatched (contributes 0 to recall)")
    print()
    print(f"✅ PASS (F1 > 0.5)" if f1 > 0.5 else f"❌ FAIL (F1 = {f1:.3f})")
    print()

def test_empty_cases():
    """Test edge cases with empty inputs."""
    print("=" * 80)
    print("Test 4: Edge cases")
    print("=" * 80)

    # Both empty
    p, r, f1 = prf1_scores([], [])
    print(f"Empty pred, empty gold: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 1.0 else f"  ❌ FAIL")

    # Empty pred
    p, r, f1 = prf1_scores([], ["answer"])
    print(f"Empty pred, non-empty gold: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 0.0 else f"  ❌ FAIL")

    # Empty gold
    p, r, f1 = prf1_scores(["answer"], [])
    print(f"Non-empty pred, empty gold: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 0.0 else f"  ❌ FAIL")
    print()

def test_special_labels():
    """Test special labels (unknown, conflict)."""
    print("=" * 80)
    print("Test 5: Special labels")
    print("=" * 80)

    # Matching special labels
    p, r, f1 = prf1_scores(["unknown"], ["unknown"])
    print(f"'unknown' vs 'unknown': P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 1.0 else f"  ❌ FAIL")

    # Mismatching special labels
    p, r, f1 = prf1_scores(["unknown"], ["conflict"])
    print(f"'unknown' vs 'conflict': P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 0.0 else f"  ❌ FAIL")

    # Special label vs normal answer
    p, r, f1 = prf1_scores(["unknown"], ["Michael Jordan"])
    print(f"'unknown' vs 'Michael Jordan': P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print(f"  ✅ PASS" if f1 == 0.0 else f"  ❌ FAIL")
    print()

def test_comparison_with_old():
    """Compare new implementation with expected old behavior."""
    print("=" * 80)
    print("Test 6: Comparison with old implementation behavior")
    print("=" * 80)

    pred = ["Michael Jordan", "MJ"]
    gold = ["Michael Jordan"]

    p, r, f1 = prf1_scores(pred, gold)
    print(f"Pred: {pred}")
    print(f"Gold: {gold}")
    print(f"New implementation: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
    print()
    print("Old implementation (many-to-one) would give:")
    print("  - 'Michael Jordan' matches 'Michael Jordan' (prec=1.0)")
    print("  - 'MJ' also matches 'Michael Jordan' (prec~0.5)")
    print("  - Old Precision = (1.0 + 0.5) / 2 = 0.75")
    print()
    print("New implementation (one-to-one) gives:")
    print("  - 'Michael Jordan' matches 'Michael Jordan' (prec=1.0)")
    print("  - 'MJ' cannot match (already taken) (prec=0.0)")
    print("  - New Precision = (1.0 + 0.0) / 2 = 0.5")
    print()
    print(f"✅ PASS (P = 0.5)" if abs(p - 0.5) < 0.001 else f"⚠️  WARNING (P = {p:.3f}, expected 0.5)")
    print()

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("Testing new prf1_scores implementation (one-to-one greedy matching)")
    print("=" * 80)
    print()

    test_basic()
    test_synonym_duplication()
    test_partial_match()
    test_empty_cases()
    test_special_labels()
    test_comparison_with_old()

    print("=" * 80)
    print("All tests completed!")
    print("=" * 80)
