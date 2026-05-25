# -*- coding: utf-8 -*-
"""
DRAG Baseline — Answer-Stage Debate Only
(Hu et al., ACL 2025, "Debate Helps Robust RAG")

Architecture (per question):
  - Proponent Agent: answers from retrieved documents
  - Opponent Agent: answers from own parametric knowledge
  - Multi-round debate: each agent sees the other's response and revises
  - Moderator (Judge): determines final answer after each round

We skip Query Debate because our setup uses curated pre-retrieved documents,
making query refinement orthogonal. This isolates the comparison to
evidence integration strategies under matched retrieval conditions.

Total LLM calls per question: 3 * max_rounds
  (proponent + opponent + moderator per round)

Adapted from: https://github.com/HuXiangkun/DRAG
"""

import argparse
import os
import re
import gc
import json
import time
import sys
import torch
import string
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, set_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    normalize_answer, em_score, prf1_scores,
    em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi,
    is_single_answer_dataset, is_conflict_dataset, infer_dataset_name,
    _get_job_id, _sanitize_filename_component, _get_job_name,
    _print_meta_block, _detect_gpu_name, _coerce_gold_answers,
    get_fewshot_prompt,
    resolve_dtype, get_primary_device, clear_device_cache, synchronize_device,
    init_efficiency_tracker, update_efficiency_generation,
    finalize_efficiency_tracker, reset_peak_memory_stats,
)


def _get_out_base_name() -> str:
    return f"{_get_job_id()}-{_get_job_name()}"


def call_llm_messages(
    messages: List[Dict[str, str]],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 256,
) -> str:
    """Call LLM with a messages list (system + user + assistant history)."""
    t0 = time.perf_counter()
    output = generator(
        messages,
        max_new_tokens=max_new_tokens,
        top_p=None,
        do_sample=False,
    )
    text = output[0]["generated_text"][-1]["content"].strip()
    prompt_text = " ".join(m["content"] for m in messages)
    update_efficiency_generation(
        efficiency_tracker,
        tokenizer,
        prompt_text=prompt_text,
        response_text=text,
        elapsed_seconds=(time.perf_counter() - t0),
    )
    return text


# ---------------------
# Document formatting
# ---------------------
def format_documents_for_drag(documents: List[str]) -> str:
    """Format documents in DRAG style."""
    parts = []
    for idx, doc in enumerate(documents):
        parts.append(f"Doc {idx+1}: {doc}")
    return "\n".join(parts)


# ---------------------
# System messages (adapted from DRAG source drag.py L192-244)
# ---------------------
def get_proponent_system_message(documents: List[str], is_multi_answer: bool = True) -> Dict[str, str]:
    """Proponent: answers based on retrieved documents."""
    docs_formatted = format_documents_for_drag(documents)
    if is_multi_answer:
        content = (
            f"Answer the question based on the given documents. "
            f"If there are multiple valid answers due to ambiguity (e.g., different entities with the same name), "
            f"provide all correct answers. "
            f"Explain your answer, and always put the answer after 'The answer is: ', "
            f"e.g.'The answer is: answer.' or 'The answer is: answer1, answer2.', at the end of your response.\n"
            f"The following are given documents.\n{docs_formatted}"
        )
    else:
        content = (
            f"Answer the question based on the given documents. "
            f"Explain your answer, and always put the answer after 'The answer is: ', "
            f"e.g.'The answer is: answer.', at the end of your response.\n"
            f"The following are given documents.\n{docs_formatted}"
        )
    return {"role": "system", "content": content}


def get_opponent_system_message(is_multi_answer: bool = True) -> Dict[str, str]:
    """Opponent: answers based on own parametric knowledge (no documents)."""
    if is_multi_answer:
        content = (
            "Answer the question based on your own knowledge. "
            "If there are multiple valid answers due to ambiguity (e.g., different entities with the same name), "
            "provide all correct answers. "
            "Explain your answer, and always put the answer after 'The answer is: ', "
            "e.g.'The answer is: answer.' or 'The answer is: answer1, answer2.', at the end of your response."
        )
    else:
        content = (
            "Answer the question based on your own knowledge. "
            "Explain your answer, and always put the answer after 'The answer is: ', "
            "e.g.'The answer is: answer.', at the end of your response."
        )
    return {"role": "system", "content": content}


def get_debate_user_message(
    question: str,
    other_agent_response: str,
    other_agent_name: str,
    is_multi_answer: bool = True,
) -> Dict[str, str]:
    """Debate message: show the other agent's response as advice."""
    if is_multi_answer:
        format_hint = (
            "If there are multiple valid answers, provide all correct answers. "
            "Explain your answer, and always put the answer after 'The answer is: ', "
            "e.g.'The answer is: answer.' or 'The answer is: answer1, answer2.', at the end of your response."
        )
    else:
        format_hint = (
            "Explain your answer, and always put the answer after 'The answer is: ', "
            "e.g.'The answer is: answer.', at the end of your response."
        )

    content = (
        f"I will give the answers and arguments to this question from another agent. "
        f"Use their solution as additional advice; note that they may be wrong. "
        f"{format_hint}\n"
        f"Question: {question}\n"
        f"Other agent's response:\n"
        f"{other_agent_name}: {other_agent_response}"
    )
    return {"role": "user", "content": content}


def get_moderator_message(
    question: str,
    documents: List[str],
    proponent_response: str,
    opponent_response: str,
    is_multi_answer: bool = True,
) -> List[Dict[str, str]]:
    """Moderator evaluates both agents' responses and picks final answer."""
    docs_formatted = format_documents_for_drag(documents)

    if is_multi_answer:
        system_content = (
            "You are a moderator in a debate competition. "
            "Your task is to determine the correct final answer(s) based on the arguments presented by debaters. "
            "If the debaters present multiple valid answers (e.g., due to the question being ambiguous about different entities), "
            "include all correct answers. Discard answers that appear to be based on misinformation. "
            "Please follow the format: \"All Correct Answers: []. Explanation: {}\"\n\n"
            "The following are examples:\n"
            "Question: In which year was Michael Jordan born?\n"
            "Agents responses:\n"
            "Proponent Agent (document-based): The documents mention two different Michael Jordans. "
            "Michael Jeffrey Jordan the basketball player was born February 17, 1963. "
            "Michael Irwin Jordan the scientist was born February 25, 1956. "
            "One document claims 1998 but this contradicts the well-known fact. The answer is: 1963, 1956.\n"
            "Opponent Agent (knowledge-based): Michael Jordan the basketball player was born in 1963. "
            "There is also Michael I. Jordan, a professor at UC Berkeley, born in 1956. The answer is: 1963, 1956.\n"
            'All Correct Answers: ["1963", "1956"]. Explanation: Both agents agree on 1963 (basketball player) and 1956 (scientist). '
            "The 1998 claim from one document is misinformation and should be discarded."
        )
    else:
        system_content = (
            "You are a moderator in a debate competition. "
            "Your task is to determine the correct final answer based on the arguments presented by debaters. "
            "Output only the final answer with no explanations or additional text."
        )

    user_content = (
        f"Question: {question}\n"
        f"{docs_formatted}\n"
        f"Agents responses:\n"
        f"Proponent Agent (document-based): {proponent_response}\n"
        f"Opponent Agent (knowledge-based): {opponent_response}"
    )

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


# ---------------------
# DRAG Answer-Stage Debate Pipeline
# ---------------------
def drag_answer_debate(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 256,
    max_rounds: int = 3,
    max_new_tokens_moderator: int = 512,
    is_multi_answer: bool = True,
) -> Dict[str, Any]:
    """
    DRAG answer-stage debate (adapted from drag.py answer_stage_debate).

    Each round:
      1. Proponent generates/updates answer (from documents)
      2. Opponent generates/updates answer (from own knowledge)
      3. Moderator judges and produces final answer

    Returns dict with final_response, round details, etc.
    """
    # Initialize message histories
    proponent_messages: List[Dict[str, str]] = []
    opponent_messages: List[Dict[str, str]] = []
    round_details = []
    num_llm_calls = 0

    for rnd in range(max_rounds):
        if rnd == 0:
            # --- Round 0: Initial answers ---
            # Proponent: answer from documents
            proponent_messages = [
                get_proponent_system_message(documents, is_multi_answer),
                {"role": "user", "content": f"Question: {query}\n"},
            ]
            proponent_output = call_llm_messages(
                proponent_messages, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency_tracker,
                max_new_tokens=max_new_tokens,
            )
            proponent_messages.append({"role": "assistant", "content": proponent_output})
            num_llm_calls += 1

            # Opponent: answer from own knowledge
            opponent_messages = [
                get_opponent_system_message(is_multi_answer),
                {"role": "user", "content": f"Question: {query}\n"},
            ]
            opponent_output = call_llm_messages(
                opponent_messages, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency_tracker,
                max_new_tokens=max_new_tokens,
            )
            opponent_messages.append({"role": "assistant", "content": opponent_output})
            num_llm_calls += 1

        else:
            # --- Round 1+: Debate with cross-agent feedback ---
            # Both agents see each other's PREVIOUS round response (fair, matches original DRAG)
            prev_proponent_output = proponent_output
            prev_opponent_output = opponent_output

            # Proponent sees opponent's previous-round response
            debate_msg_pro = get_debate_user_message(
                query, prev_opponent_output, "Opponent Agent", is_multi_answer,
            )
            proponent_messages.append(debate_msg_pro)
            proponent_output = call_llm_messages(
                proponent_messages, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency_tracker,
                max_new_tokens=max_new_tokens,
            )
            proponent_messages.append({"role": "assistant", "content": proponent_output})
            num_llm_calls += 1

            # Opponent sees proponent's previous-round response (NOT current round)
            debate_msg_opp = get_debate_user_message(
                query, prev_proponent_output, "Proponent Agent", is_multi_answer,
            )
            opponent_messages.append(debate_msg_opp)
            opponent_output = call_llm_messages(
                opponent_messages, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency_tracker,
                max_new_tokens=max_new_tokens,
            )
            opponent_messages.append({"role": "assistant", "content": opponent_output})
            num_llm_calls += 1

        # --- Moderator judges this round ---
        moderator_messages = get_moderator_message(
            query, documents, proponent_output, opponent_output, is_multi_answer,
        )
        moderator_output = call_llm_messages(
            moderator_messages, generator,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=max_new_tokens_moderator,
        )
        num_llm_calls += 1

        round_details.append({
            "round": rnd,
            "proponent": proponent_output,
            "opponent": opponent_output,
            "moderator": moderator_output,
        })

    return {
        "final_response": moderator_output,
        "round_details": round_details,
        "num_llm_calls": num_llm_calls,
        "num_rounds": max_rounds,
    }


def main():
    parser = argparse.ArgumentParser(description="DRAG Baseline (Answer-Stage Debate)")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=256,
                        help="Max new tokens per agent call (default: 256)")
    parser.add_argument("--max_new_tokens_moderator", type=int, default=512,
                        help="Max new tokens for moderator (default: 512)")
    parser.add_argument("--num_rounds", type=int, default=3,
                        help="Max debate rounds (default: 3)")
    parser.add_argument("--log_dir", type=str, default="logs")

    args = parser.parse_args()
    set_seed(args.seed)

    hf_token = os.getenv("HF_TOKEN", None)
    out_base = _get_out_base_name()
    os.makedirs(args.log_dir, exist_ok=True)
    output_path = os.path.join(args.log_dir, f"{out_base}.jsonl")
    gpu_name = _detect_gpu_name()

    dataset_name = infer_dataset_name(args.data_path)
    if dataset_name is None:
        dataset_name = os.path.basename(args.data_path)

    is_single_ans = is_single_answer_dataset(dataset_name)

    _print_meta_block(
        "RUN META (START) - DRAG Baseline (Answer-Stage Debate)",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": dataset_name,
            "is_single_answer": is_single_ans,
            "model_name": args.model_name,
            "gpu_name": gpu_name,
            "log_dir": args.log_dir,
            "output_jsonl": output_path,
            "num_rounds": args.num_rounds,
            "args": vars(args),
        }
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line.strip()) for line in f if line.strip()]

    # Load model
    torch_dtype = resolve_dtype(args.dtype)
    target_device = get_primary_device()
    model_load_kwargs = dict(
        torch_dtype=torch_dtype,
        cache_dir=args.cache_dir,
        token=hf_token,
        trust_remote_code=True,
    )
    if target_device.type == "cuda":
        model_load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_load_kwargs)
    if target_device.type != "cuda":
        model = model.to(target_device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, cache_dir=args.cache_dir, token=hf_token,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id

    pipeline_kwargs = dict(
        task="text-generation", model=model, tokenizer=tokenizer, trust_remote_code=True,
    )
    if target_device.type != "cuda":
        pipeline_kwargs["device"] = target_device
    generator = pipeline(**pipeline_kwargs)

    total_em, counted = 0, 0
    total_precision, total_recall, total_f1 = 0.0, 0.0, 0.0

    with open(output_path, "w", encoding="utf-8") as out:
        for i in tqdm(range(len(all_data)), desc="Running DRAG Baseline", file=sys.stdout):
            entry = all_data[i]
            query = entry.get("question", "")

            documents = entry.get("documents", [])
            if documents and isinstance(documents[0], dict) and "text" in documents[0]:
                docs_text = [d.get("text", "") for d in documents]
            else:
                docs_text = [str(d) for d in documents]

            efficiency = init_efficiency_tracker()
            reset_peak_memory_stats()
            sample_t0 = time.perf_counter()

            result = drag_answer_debate(
                query, docs_text, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens=args.max_new_tokens,
                max_rounds=args.num_rounds,
                max_new_tokens_moderator=args.max_new_tokens_moderator,
                is_multi_answer=not is_single_ans,
            )

            response = result["final_response"]
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "num_llm_calls": result["num_llm_calls"],
                    "num_rounds": result["num_rounds"],
                },
            )

            if is_single_ans:
                pred_answer_str = parse_answer_single(response, dataset_name)
                pred_answers = [pred_answer_str] if pred_answer_str else []
            else:
                pred_answers = parse_answer_multi(response, dataset_name)

            gold_answers = _coerce_gold_answers(entry)

            if is_single_ans and gold_answers:
                em = em_score_single(pred_answer_str if pred_answer_str else "", gold_answers, dataset_name)
                precision, recall, f1 = prf1_scores_single(pred_answer_str if pred_answer_str else "", gold_answers, dataset_name)
            elif gold_answers:
                em = em_score(pred_answers, gold_answers, dataset_name)
                precision, recall, f1 = prf1_scores(pred_answers, gold_answers, dataset_name)
            else:
                em = precision = recall = f1 = None

            if em is not None:
                total_em += int(em)
                total_precision += float(precision)
                total_recall += float(recall)
                total_f1 += float(f1)
                counted += 1

            rec_out = {
                "index": i,
                "question": query,
                "documents": documents,
                "pred_answers": pred_answers,
                "gold_answers": gold_answers,
                "em": em,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "model_name": args.model_name,
                "gpu_name": gpu_name,
                "run_prefix": out_base,
                "method": "drag",
                "num_documents": len(docs_text),
                "response": response,
                "round_details": result["round_details"],
                "num_llm_calls": result["num_llm_calls"],
                "efficiency": efficiency,
            }
            out.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            out.flush()

            if (i + 1) % 10 == 0:
                gc.collect()
                clear_device_cache()

    em_percent = (total_em / counted * 100.0) if counted else None
    precision_avg = (total_precision / counted * 100.0) if counted else None
    recall_avg = (total_recall / counted * 100.0) if counted else None
    f1_avg = (total_f1 / counted * 100.0) if counted else None

    _print_meta_block(
        "RUN META (END) - DRAG Baseline (Answer-Stage Debate)",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "output_jsonl": output_path,
            "counted": counted,
            "total_em": total_em,
            "em_percent": em_percent,
            "precision_percent": precision_avg,
            "recall_percent": recall_avg,
            "f1_percent": f1_avg,
            "total_cases": len(all_data),
        }
    )

    if counted:
        print(f"[EM] {total_em}/{counted} = {total_em / counted * 100:.2f}%")
        print(f"[Precision] {total_precision / counted * 100:.2f}%")
        print(f"[Recall] {total_recall / counted * 100:.2f}%")
        print(f"[F1] {total_f1 / counted * 100:.2f}%")
    else:
        print("[EM] counted=0 (no gold answers available?)")
    print(f"[JSONL Output] {output_path}", flush=True)

    try:
        del model
        del tokenizer
    except Exception:
        pass
    gc.collect()
    synchronize_device()
    clear_device_cache()


if __name__ == "__main__":
    main()
