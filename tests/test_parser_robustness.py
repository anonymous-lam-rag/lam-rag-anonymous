#!/usr/bin/env python3
"""Regression tests for the test-only conservative parser variant."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.parser_variant_diagnostics import parse_answer_multi_conservative


def test_structured_list_still_works():
    text = 'All Correct Answers: ["1963", "1956"]. Explanation: two people.'
    assert parse_answer_multi_conservative(text) == ["1963", "1956"]


def test_unquoted_numeric_comma_is_one_answer():
    text = "All Correct Answers: [3,559]. Explanation: census population."
    assert parse_answer_multi_conservative(text) == ["3,559"]


def test_answer_sentence_inside_explanation_is_extracted():
    text = (
        "Explanation: The documents discuss several sports. "
        "Therefore, the answer is Australian rules football."
    )
    assert parse_answer_multi_conservative(text) == ["Australian rules football"]


def test_plain_explanation_is_not_scored_as_answer():
    text = (
        "Explanation: The provided documents do not contain enough information "
        "to determine the answer."
    )
    assert parse_answer_multi_conservative(text) == []


def test_non_bracketed_all_correct_answers():
    text = "All Correct Answers: unknown. Explanation: no document supports it."
    assert parse_answer_multi_conservative(text) == ["unknown"]


def test_numeric_comma_in_answer_prefix_is_not_split():
    text = "Answer: 3,559 people. Explanation: census population."
    assert parse_answer_multi_conservative(text) == ["3,559 people"]


def test_comma_separated_answer_sentence_splits_safely():
    text = "The correct answers are 1963, 1956. Explanation: two entities."
    assert parse_answer_multi_conservative(text) == ["1963", "1956"]


def test_prompt_echo_without_answer_marker_is_rejected():
    text = (
        "Question: Who created Da Real World?\n"
        "Document 1: unrelated text.\n"
        "Explanation: not enough information."
    )
    assert parse_answer_multi_conservative(text) == []


if __name__ == "__main__":
    test_structured_list_still_works()
    test_unquoted_numeric_comma_is_one_answer()
    test_answer_sentence_inside_explanation_is_extracted()
    test_plain_explanation_is_not_scored_as_answer()
    test_non_bracketed_all_correct_answers()
    test_numeric_comma_in_answer_prefix_is_not_split()
    test_comma_separated_answer_sentence_splits_safely()
    test_prompt_echo_without_answer_marker_is_rejected()
    print("parser robustness tests passed")
