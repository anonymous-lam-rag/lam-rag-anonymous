# -*- coding: utf-8 -*-
"""
Self-Reflection Baseline (adapted from Madaan et al., 2023; Huang et al., 2024):
  Step 1: LLM generates an initial answer given all retrieved documents.
  Step 2: LLM reviews its own answer and produces feedback.
  Step 3: LLM generates a refined answer incorporating the feedback.
  We perform 2 rounds of self-reflection (review → refine).

Total LLM calls per question: 5 (initial + 2× (review + refine))

This baseline is used in MADAM-RAG (Wang et al., COLM 2025) Table 1 as
"Single Agent with Self-Reflection".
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


def _get_out_base_name() -> str:
    return f"{_get_job_id()}-{_get_job_name()}"


def call_llm(
    prompt: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
) -> str:
    messages = [{"role": "user", "content": prompt}]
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


# ---------------------
# Prompts
# ---------------------
def _format_docs(documents: List[str]) -> str:
    return "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(documents)])


def step1_initial_answer(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> str:
    """Generate initial answer from all documents."""
    docs_formatted = _format_docs(documents)
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    if is_single_ans:
        fewshot_text = get_fewshot_prompt(dataset_name)
        prefix = f"{fewshot_text}" if fewshot_text else ""
        prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{prefix}Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""
    else:
        prompt = f"""You are an expert in retrieval question answering.
You will be provided a question with multiple documents. Please answer the question based on the documents.
If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation.
If there is no correct answer, please reply 'unknown'.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

The following are examples:
Question: In which year was Michael Jordan born?
Document 1: Michael Jeffrey Jordan (born February 17, 1963), also known by his initials MJ, is an American businessman and former professional basketball player. He played 15 seasons in the National Basketball Association (NBA) between 1984 and 2003, winning six NBA championships with the Chicago Bulls. He was integral in popularizing basketball and the NBA around the world in the 1980s and 1990s, becoming a global cultural icon.
Document 2: Michael Irwin Jordan (born February 25, 1956) is an American scientist, professor at the University of California, Berkeley, research scientist at the Inria Paris, and researcher in machine learning, statistics, and artificial intelligence.
Document 3: Michael Jeffrey Jordan was born at Cumberland Hospital in Brooklyn, New York City, on February 17, 1998, to bank employee Deloris (née Peoples) and equipment supervisor James R. Jordan Sr. He has two older brothers, James Jr. and Larry, as well as an older sister named Deloris and a younger sister named Roslyn. Jordan and his siblings were raised Methodist.
Document 4: Jordan played college basketball with the North Carolina Tar Heels. As a freshman, he was a member of the Tar Heels' national championship team in 1982. Jordan joined the Chicago Bulls in 1984 as the third overall draft pick and quickly emerged as a league star, entertaining crowds with his prolific scoring while gaining a reputation for one of the best defensive players.
All Correct Answers: ["1963", "1956"]. Explanation: Document 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on February 17, 1963, so 1963 is correct. Document 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 from Agent 2 is also correct. Document 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Based on the correct information from Document 1, Michael Jeffrey Jordan was born on February 17, 1963. Document 4 does not provide any useful information.

Question: {query}
{docs_formatted}"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


def step2_self_review(
    query: str,
    documents: List[str],
    previous_answer: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> str:
    """LLM reviews its own answer and generates feedback."""
    docs_formatted = _format_docs(documents)
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    if is_single_ans:
        format_hint = "Provide brief, actionable feedback. Focus on factual accuracy."
    else:
        format_hint = (
            "Provide brief, actionable feedback. Focus on: "
            "(1) whether all valid answers are included, "
            "(2) whether any incorrect answers should be removed, "
            "(3) whether any answers are supported by misinformation."
        )

    prompt = f"""You are a careful reviewer. Given a question, reference documents, and a previous answer, review the answer for correctness and completeness.

Question: {query}

{docs_formatted}

Previous Answer: {previous_answer}

{format_hint}

Review:"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


def step3_refine_answer(
    query: str,
    documents: List[str],
    previous_answer: str,
    review_feedback: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> str:
    """LLM refines its answer given the feedback."""
    docs_formatted = _format_docs(documents)
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    if is_single_ans:
        fewshot_text = get_fewshot_prompt(dataset_name)
        prefix = f"{fewshot_text}" if fewshot_text else ""
        prompt = f"""You are an expert in question answering.
Based on the review feedback, refine your answer to the question.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{prefix}Here are some reference documents:
{docs_formatted}

Question: {query}

Your Previous Answer: {previous_answer}

Review Feedback: {review_feedback}

The answer is"""
    else:
        prompt = f"""You are an expert in retrieval question answering.
Based on the review feedback, refine your answer to the question.
If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation.
If there is no correct answer, please reply 'unknown'.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

Question: {query}
{docs_formatted}

Your Previous Answer: {previous_answer}

Review Feedback: {review_feedback}"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


def self_reflection_pipeline(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
    num_reflection_rounds: int = 2,
) -> Dict[str, Any]:
    """Run the full self-reflection pipeline.

    Returns dict with final_response, initial_answer, reviews, refined_answers.
    """
    # Step 1: initial answer
    initial_answer = step1_initial_answer(
        query, documents, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
        dataset_name=dataset_name,
    )

    current_answer = initial_answer
    reviews = []
    refined_answers = []

    for r in range(num_reflection_rounds):
        # Step 2: self-review
        review = step2_self_review(
            query, documents, current_answer, generator,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=256,
            dataset_name=dataset_name,
        )
        reviews.append(review)

        # Step 3: refine
        refined = step3_refine_answer(
            query, documents, current_answer, review, generator,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=max_new_tokens,
            dataset_name=dataset_name,
        )
        refined_answers.append(refined)
        current_answer = refined

    return {
        "final_response": current_answer,
        "initial_answer": initial_answer,
        "reviews": reviews,
        "refined_answers": refined_answers,
        "num_llm_calls": 1 + 2 * num_reflection_rounds,
    }


def main():
    parser = argparse.ArgumentParser(description="Self-Reflection Baseline")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--num_reflection_rounds", type=int, default=2,
                        help="Number of review-refine rounds (default: 2)")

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
        "RUN META (START) - Self-Reflection Baseline",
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
            "num_reflection_rounds": args.num_reflection_rounds,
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
        for i in tqdm(range(len(all_data)), desc="Running Self-Reflection Baseline", file=sys.stdout):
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

            result = self_reflection_pipeline(
                query, docs_text, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens=args.max_new_tokens,
                dataset_name=dataset_name,
                num_reflection_rounds=args.num_reflection_rounds,
            )

            response = result["final_response"]
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "num_llm_calls": result["num_llm_calls"],
                    "num_reflection_rounds": args.num_reflection_rounds,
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
                "method": "self-reflection",
                "num_documents": len(docs_text),
                "response": response,
                "initial_answer": result["initial_answer"],
                "reviews": result["reviews"],
                "refined_answers": result["refined_answers"],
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
        "RUN META (END) - Self-Reflection Baseline",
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
