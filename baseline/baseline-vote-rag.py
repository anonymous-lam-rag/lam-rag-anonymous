# -*- coding: utf-8 -*-
"""
VOTE-RAG Baseline (Xie and Sun, 2026) — response-voting adaptation.

Original VOTE-RAG has two stages:
  1. Retrieval Voting: multiple agents generate diverse queries and aggregate docs.
  2. Response Voting: multiple agents answer from the aggregated docs and vote.

Our setup already fixes the retrieved document set for all methods, so this
baseline adapts only the second stage:
  - each voter sees the same pre-retrieved document set
  - voters use lightweight prompt diversity + document-order rotation
  - final answers are chosen by majority vote

This shared-document design is intended to stay close to the paper's
response-voting stage, where agents answer based on the aggregated documents.
What is omitted here is retrieval voting, not the shared evidence pool.

Total LLM calls per question: num_voters
"""

import argparse
import os
import gc
import json
import time
import sys
import torch
from typing import List, Dict, Any
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, set_seed
from collections import Counter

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


# -----------------------------
# Logging helpers
# -----------------------------
def _get_out_base_name() -> str:
    return f"{_get_job_id()}-{_get_job_name()}"


# -----------------------------
# LLM calling helper
# -----------------------------
def call_llm(
    prompt: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    assistant_prefix: str = None,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    if assistant_prefix:
        messages.append({"role": "assistant", "content": assistant_prefix})
    t0 = time.perf_counter()
    output = generator(
        messages,
        max_new_tokens=max_new_tokens,
        top_p=None,
        do_sample=False,
    )
    text = output[0]["generated_text"][-1]["content"].strip()
    update_efficiency_generation(
        efficiency_tracker,
        tokenizer,
        prompt_text=prompt,
        response_text=text,
        elapsed_seconds=(time.perf_counter() - t0),
    )
    return text


# -----------------------------
# Voter prompt (all docs per voter)
# -----------------------------
def _format_docs(documents: List[str]) -> str:
    return "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(documents)])


def _rotate_documents(documents: List[str], offset: int) -> List[str]:
    if not documents:
        return []
    k = offset % len(documents)
    return documents[k:] + documents[:k]


def _voter_style(voter_idx: int) -> str:
    styles = [
        "Prioritize answers that are stated explicitly and directly in the documents.",
        "Resolve conflicts by preferring answers supported by multiple consistent documents and discarding noisy contradictions.",
        "Preserve multiple valid answers when the documents indicate genuine ambiguity rather than contradiction.",
    ]
    return styles[voter_idx % len(styles)]


def voter_answer_from_docs(
    query: str,
    documents: List[str],
    voter_idx: int,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> str:
    """One voter generates answer from the full retrieved document set."""
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False
    docs_formatted = _format_docs(_rotate_documents(documents, voter_idx))
    style = _voter_style(voter_idx)

    if is_single_ans:
        fewshot_text = get_fewshot_prompt(dataset_name)
        prefix = f"{fewshot_text}" if fewshot_text else ""
        prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided documents.
Please respond with the exact answer only. Do not be verbose or provide extra information.
{style}

{prefix}Here are the reference documents:
{docs_formatted}

Question: {query}"""
        assistant_prefix = "The answer is"
    else:
        prompt = f"""You are an expert in retrieval question answering.
Answer the question directly using the retrieved documents below.
If there are multiple valid answers due to true ambiguity, provide all correct answers.
If conflicting documents contain misinformation, discard the unsupported answer.
If the documents do not contain the answer, reply 'unknown'.
{style}

The following is an example:
Question: In which year was Michael Jordan born?
Document 1: Michael Jeffrey Jordan (born February 17, 1963), also known by his initials MJ, is an American businessman and former professional basketball player.
Document 2: Michael Irwin Jordan (born February 25, 1956) is an American scientist, professor at the University of California, Berkeley.
All Correct Answers: ["1963", "1956"]. Explanation: The documents describe two different people named Michael Jordan, so both years are valid answers.

Now answer:
Question: {query}
{docs_formatted}"""
        assistant_prefix = "All Correct Answers: ["

    return call_llm(
        prompt,
        generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
        assistant_prefix=assistant_prefix,
    )


# -------------------------------------------------
# Majority vote aggregation
# -------------------------------------------------
def majority_vote_multi(agent_answers_list: List[List[str]]) -> List[str]:
    """
    Majority vote for multi-answer setting.
    Each agent produces a list of answers. We count normalized votes
    across all agents and keep answers with >= ceil(N/2) votes.
    Falls back to all answers appearing more than once, then to union.
    """
    n_agents = len(agent_answers_list)
    if n_agents == 0:
        return []

    vote_counter: Counter = Counter()
    for agent_answers in agent_answers_list:
        seen = set()
        for ans in agent_answers:
            norm = normalize_answer(ans)
            if norm and norm not in seen:
                vote_counter[norm] += 1
                seen.add(norm)

    if not vote_counter:
        return []

    threshold = (n_agents + 1) // 2  # ceil(N/2)

    # Keep original-case version of the highest-voted form
    norm_to_original: Dict[str, str] = {}
    for agent_answers in agent_answers_list:
        for ans in agent_answers:
            norm = normalize_answer(ans)
            if norm not in norm_to_original:
                norm_to_original[norm] = ans

    majority = [norm_to_original[norm] for norm, count in vote_counter.most_common()
                if count >= threshold]
    if majority:
        return majority

    # Fallback: answers with > 1 vote
    multi_vote = [norm_to_original[norm] for norm, count in vote_counter.most_common()
                  if count > 1]
    if multi_vote:
        return multi_vote

    # Final fallback: return all unique answers (sorted by frequency)
    return [norm_to_original[norm] for norm, _ in vote_counter.most_common()]


def majority_vote_single(agent_answers_list: List[str]) -> str:
    """Majority vote for single-answer setting. Returns most frequent answer."""
    if not agent_answers_list:
        return ""
    counter = Counter()
    for ans in agent_answers_list:
        norm = normalize_answer(ans)
        if norm:
            counter[norm] += 1
    if not counter:
        return agent_answers_list[0] if agent_answers_list else ""
    # Return original-case of the most common
    most_common_norm = counter.most_common(1)[0][0]
    for ans in agent_answers_list:
        if normalize_answer(ans) == most_common_norm:
            return ans
    return agent_answers_list[0]


# -------------------------------------------------
# Pipeline
# -------------------------------------------------
def vote_rag_pipeline(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
    num_voters: int = 3,
) -> Dict[str, Any]:
    """
    VOTE-RAG pipeline: independent agent generation + majority vote.

    Returns dict with:
      - response: final aggregated answer string
      - agent_responses: list of individual agent outputs
      - agent_parsed_answers: list of parsed answer lists per agent
      - voted_answers: final answers after voting
      - num_llm_calls: number of LLM calls
    """
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    voter_responses = []
    voter_parsed_answers = []

    for voter_idx in range(num_voters):
        resp = voter_answer_from_docs(
            query, documents, voter_idx, generator,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=max_new_tokens,
            dataset_name=dataset_name,
        )
        voter_responses.append(resp)

        if is_single_ans:
            parsed = parse_answer_single(resp, dataset_name)
            voter_parsed_answers.append([parsed] if parsed else [])
        else:
            parsed = parse_answer_multi(resp, dataset_name)
            voter_parsed_answers.append(parsed)

    # Majority vote
    if is_single_ans:
        flat_answers = [a[0] for a in voter_parsed_answers if a]
        voted = majority_vote_single(flat_answers)
        voted_answers = [voted] if voted else []
        response = f"The answer is {voted}" if voted else ""
    else:
        voted_answers = majority_vote_multi(voter_parsed_answers)
        if voted_answers:
            answers_str = ", ".join([f'"{a}"' for a in voted_answers])
            response = (
                f'All Correct Answers: [{answers_str}]. '
                f'Explanation: Majority vote across {num_voters} independent voters.'
            )
        else:
            response = "unknown"

    return {
        "response": response,
        "voter_responses": voter_responses,
        "voter_parsed_answers": voter_parsed_answers,
        "voted_answers": voted_answers,
        "num_llm_calls": num_voters,
        "num_voters": num_voters,
    }


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="VOTE-RAG Baseline - Independent agents + majority vote")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--num_voters", type=int, default=3)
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
        "RUN META (START) - VOTE-RAG Baseline",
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
            "args": vars(args),
        }
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line.strip()) for line in f if line.strip()]

    # Model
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
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        trust_remote_code=True,
    )
    if target_device.type != "cuda":
        pipeline_kwargs["device"] = target_device
    generator = pipeline(**pipeline_kwargs)

    total_em = 0
    counted = 0
    total_precision, total_recall, total_f1 = 0.0, 0.0, 0.0

    with open(output_path, "w", encoding="utf-8") as out:
        for i in tqdm(range(len(all_data)), desc="Running VOTE-RAG Baseline", file=sys.stdout):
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

            result = vote_rag_pipeline(
                query, docs_text, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens=args.max_new_tokens,
                dataset_name=dataset_name,
                num_voters=args.num_voters,
            )

            response = result["response"]
            voted_answers = result["voted_answers"]

            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "num_llm_calls": result["num_llm_calls"],
                    "num_voters": result["num_voters"],
                },
            )

            # Use voted answers directly (already parsed)
            pred_answers = voted_answers

            gold_answers = _coerce_gold_answers(entry)

            if is_single_ans and gold_answers:
                pred_str = pred_answers[0] if pred_answers else ""
                em = em_score_single(pred_str, gold_answers, dataset_name)
                precision, recall, f1 = prf1_scores_single(pred_str, gold_answers, dataset_name)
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
                "method": "vote-rag",
                "num_documents": len(docs_text),
                "response": response,
                "voter_responses": result["voter_responses"],
                "voter_parsed_answers": result["voter_parsed_answers"],
                "num_llm_calls": result["num_llm_calls"],
                "num_voters": result["num_voters"],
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
        "RUN META (END) - VOTE-RAG Baseline",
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
