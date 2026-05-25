#!/usr/bin/env python3
"""Test-only parser variants for output-format diagnostics.

This script intentionally does not patch utils.parse_answer_multi(). It is for
offline fairness audits such as parser-control re-scoring of completed logs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import prf1_scores


def _clean_answers(answers: List[str], max_answers: int = 10) -> List[str]:
    cleaned = []
    seen = set()
    for ans in answers:
        ans = str(ans).strip()
        if not ans or ans in seen:
            continue
        seen.add(ans)
        cleaned.append(ans)
        if len(cleaned) >= max_answers:
            break
    return cleaned


def _split_answer_expl(resp: str) -> tuple[str, str]:
    lower_resp = resp.lower()
    ans_idx = lower_resp.find("answer:")
    expl_idx = lower_resp.find("explanation:")
    if ans_idx == -1:
        return resp.strip(), ""

    ans_start = ans_idx + len("answer:")
    if expl_idx != -1:
        if expl_idx > ans_idx:
            return resp[ans_start:expl_idx].strip(), resp[expl_idx + len("explanation:"):].strip()
        return resp[ans_start:].strip(), resp[expl_idx + len("explanation:"):ans_idx].strip()
    return resp[ans_start:].strip(), ""


def _split_loose_answer_items(text: str) -> List[str]:
    # Split on comma+space so numeric commas like 3,559 stay intact.
    parts = re.split(r",\s+|;\s+|\n+", text or "")
    return [p.strip(" '\"\n. ") for p in parts if p.strip(" '\"\n. ")]


def _strip_answer_tail(text: str) -> str:
    span = str(text or "").strip()
    span = re.split(
        r"\b(?:Explanation|Reasoning|Rationale|Because|Question|Document\s*\d+)\s*:",
        span,
        maxsplit=1,
        flags=re.I | re.S,
    )[0].strip()
    span = re.split(r"\n\s*(?:Explanation|Reasoning|Rationale)\b", span, maxsplit=1, flags=re.I)[0].strip()
    return span.strip(" \t\r\n\"'`")


def _parse_loose_answer_span(span: str) -> List[str]:
    span = _strip_answer_tail(span)
    if not span:
        return []

    low = span.lower().strip().rstrip(" .!?\n\t\r\"'`")
    if low in {"conflict", "unknown", "noanswer"}:
        return ["unknown" if low == "noanswer" else low]

    m = re.search(r"\[(.*?)\]", span, flags=re.S)
    if m:
        inside = m.group(1).strip()
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\s+\w+)?", inside):
            return _clean_answers([inside])
        try:
            values = json.loads("[" + inside + "]")
            return _clean_answers([str(x).strip() for x in values])
        except (json.JSONDecodeError, ValueError):
            return _clean_answers(_split_loose_answer_items(inside))

    return _clean_answers(_split_loose_answer_items(span))


def _extract_natural_language_answers(text: str) -> List[str]:
    patterns = [
        r"All\s*Correct\s*Answers?\s*:\s*(.+?)(?:\n|$|\.\s*(?:Explanation|Reasoning|Rationale)\s*:)",
        r"(?:the\s+)?(?:final\s+)?(?:correct\s+)?answers?\s+(?:are|is|should\s+be|would\s+be)\s+(.+?)(?:\n|$|\.\s*(?:Explanation|Reasoning|Rationale)\s*:)",
        r"(?:therefore|thus|so|hence)[,\s]+(?:the\s+)?(?:final\s+)?(?:correct\s+)?answers?\s+(?:are|is|should\s+be|would\s+be)\s+(.+?)(?:\n|$|\.)",
        r"(?:the\s+)?most\s+appropriate\s+response\s+is\s*:?\s*(.+?)(?:\n|$|\.)",
    ]
    for pat in patterns:
        m = re.search(pat, text or "", flags=re.I | re.S)
        if not m:
            continue
        answers = _parse_loose_answer_span(m.group(1))
        if answers:
            return answers
    return []


def _has_prompt_or_explanation_marker(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:Explanation|Reasoning|Rationale|Question|Document\s*\d+|All\s+Correct\s+Answers|provided\s+documents|reference\s+documents)\s*:",
            text or "",
            flags=re.I,
        )
    )


def parse_answer_multi_conservative(text: str) -> List[str]:
    """Conservative multi-answer parser used only for diagnostics."""
    if not text:
        return []

    txt = str(text).strip()
    low = txt.lower().strip().rstrip(" .!?\n\t\r\"'`")
    if low in {"conflict", "unknown"}:
        return [low]

    try:
        m = re.search(r'\{[^{}]*"answers"\s*:\s*\[[^\]]*\][^{}]*\}', txt, flags=re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("answers"), list):
                return _clean_answers([str(a).strip() for a in obj["answers"] if isinstance(a, str)])
    except json.JSONDecodeError:
        pass

    m = re.search(r"All\s*Correct\s*Answers\s*:\s*\[(.*?)\]", txt, flags=re.I | re.S)
    if m:
        return _parse_loose_answer_span("[" + m.group(1) + "]")

    try:
        m = re.search(r"\[(.*?)\]", txt, flags=re.S)
        if m:
            return _parse_loose_answer_span("[" + m.group(1) + "]")
    except ValueError:
        pass

    answers = _extract_natural_language_answers(txt)
    if answers:
        return answers

    m = re.search(r"Answer\s*:\s*([^\n\.]+)", txt, flags=re.I)
    if m:
        answers = _parse_loose_answer_span(m.group(1))
        if answers:
            return answers

    ans, _ = _split_answer_expl(txt)
    if ans and not re.match(r"\s*(?:Explanation|Reasoning|Rationale)\s*:", ans, flags=re.I):
        if not _has_prompt_or_explanation_marker(ans):
            return [ans]

    if not _has_prompt_or_explanation_marker(txt) and len(txt.split()) <= 30:
        answers = _split_loose_answer_items(txt)
        if answers:
            return _clean_answers(answers)

    return []


def _raw_generation(record: Dict[str, Any]) -> str:
    return (
        record.get("final_aggregation")
        or record.get("response")
        or record.get("final_response")
        or record.get("answer")
        or record.get("records", {}).get("final_aggregation")
        or ""
    )


def evaluate_log(path: Path) -> Dict[str, float]:
    total = {"n": 0, "old_f1": 0.0, "new_f1": 0.0, "changed": 0, "better": 0, "worse": 0}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            gold = rec.get("gold_answers") or []
            old = rec.get("pred_answers") or rec.get("final_answers") or []
            new = parse_answer_multi_conservative(_raw_generation(rec))
            old_f1 = prf1_scores(old, gold)[2]
            new_f1 = prf1_scores(new, gold)[2]
            total["n"] += 1
            total["old_f1"] += old_f1
            total["new_f1"] += new_f1
            if new != old:
                total["changed"] += 1
                if new_f1 > old_f1:
                    total["better"] += 1
                elif new_f1 < old_f1:
                    total["worse"] += 1

    n = max(1, int(total["n"]))
    return {
        "n": total["n"],
        "old_f1": 100.0 * total["old_f1"] / n,
        "new_f1": 100.0 * total["new_f1"] / n,
        "changed": 100.0 * total["changed"] / n,
        "better": 100.0 * total["better"] / n,
        "worse": 100.0 * total["worse"] / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline parser-control diagnostics.")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()

    print("| log | n | old F1 | conservative F1 | changed | better/worse |")
    print("|---|---:|---:|---:|---:|---:|")
    for path in args.logs:
        metrics = evaluate_log(path)
        print(
            f"| {path} | {int(metrics['n'])} | {metrics['old_f1']:.1f} | "
            f"{metrics['new_f1']:.1f} | {metrics['changed']:.1f} | "
            f"{metrics['better']:.1f}/{metrics['worse']:.1f} |"
        )


if __name__ == "__main__":
    main()
