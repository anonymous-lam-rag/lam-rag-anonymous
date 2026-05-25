# -*- coding: utf-8 -*-
"""
Standard RAG Baseline:
- Single-agent RAG with all retrieved documents
- All documents are concatenated into a single context
- No multi-agent debate or aggregation
- Uses the same evaluation metrics (EM, Precision, Recall, F1) as MADAM-origin
- Compatible with Slurm logging and output format

Note: This script follows the same structure as madam-origin-refine.py for consistency.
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

# Add path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    normalize_answer, em_score, prf1_scores,
    em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi,
    is_single_answer_dataset, is_conflict_dataset, infer_dataset_name,
    resolve_answer_mode, use_single_answer_branch,
    _get_job_id, _sanitize_filename_component, _get_job_name,
    _print_meta_block, _detect_gpu_name, _coerce_gold_answers,
    get_fewshot_prompt,
    resolve_dtype, get_primary_device, clear_device_cache, synchronize_device,
    init_efficiency_tracker, update_efficiency_generation,
    finalize_efficiency_tracker, reset_peak_memory_stats,
)

# No external prompt loader - using hard-coded prompts


# -----------------------------
# Slurm-aligned logging helpers
# -----------------------------
def _get_out_base_name() -> str:
    """
    Align with #SBATCH -o logs/%j-%x.out => <job_id>-<job_name>
    """
    return f"{_get_job_id()}-{_get_job_name()}"


# -----------------------------
# Text utilities & evaluation
# -----------------------------
# Note: normalize_answer, em_score, _token_f1, prf1_scores are now imported from utils.py


# -----------------------------
# LLM calling helpers
# -----------------------------
def call_llm(
    prompt: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": bool(do_sample),
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        if top_k is not None:
            gen_kwargs["top_k"] = int(top_k)
    else:
        gen_kwargs["top_p"] = None
    t0 = time.perf_counter()
    output = generator(messages, **gen_kwargs)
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
# Prompts
# -----------------------------
def standard_rag(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    conflict_prompt: bool = False,
    dataset_name: str = None,
    answer_mode: str = "auto",
) -> str:
    """
    Standard RAG: single call with all retrieved documents concatenated.
    Uses dataset-specific prompts based on answer type.

    Args:
        query: The question to answer
        documents: List of document strings
        generator: The LLM generator
        max_new_tokens: Maximum tokens to generate
        conflict_prompt: Whether to use conflict-specific prompt
        dataset_name: Dataset name for dataset-specific prompts
    """
    # Format documents as list
    docs_formatted = "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(documents)])

    # Determine if this is a single-answer dataset
    is_single_ans = use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode)

    # Hard-coded prompts
    if conflict_prompt:
        prompt = f"""You are an expert question answering system.

Please respond with the exact answer only based on the provided documents. Do not be verbose or provide extra information.
If there is conflict information or multiple incompatible answers in the documents, respond 'conflict'.
If the documents do not provide enough information to answer, respond 'unknown'.

Rules:
- Output MUST be exactly one line containing ONLY ONE of:
  1) conflict
  2) unknown
  3) the single best-supported answer string
- Do NOT output quotes, JSON, lists, or explanations.

Question: {query}

{docs_formatted}

Answer:"""
    elif is_single_ans:
        # Single-answer datasets: Use DyPRAG-style prompt with few-shot
        fewshot_text = get_fewshot_prompt(dataset_name)
        if fewshot_text:
            prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{fewshot_text}Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""
        else:
            prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information.
Please respond with the exact answer only. Do not be verbose or provide extra information.

Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""
    else:
        # Multi-answer datasets: Keep current prompt with few-shot example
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
        prompt,
        generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Standard RAG Baseline - Single-agent with all retrieved documents")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--cache_dir", type=str, default=None, help="HuggingFace cache directory.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument(
        "--answer_mode",
        type=str,
        default="auto",
        choices=["auto", "single", "multi"],
        help="Explicitly choose single-answer or multi-answer prompt/parsing/eval branch.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable sampling decoding instead of greedy decoding.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--log_dir", type=str, default="logs")
    args = parser.parse_args()
    set_seed(args.seed)

    hf_token = os.getenv("HF_TOKEN", None)

    # ---- output jsonl path (Slurm-aligned) ----
    out_base = _get_out_base_name()
    os.makedirs(args.log_dir, exist_ok=True)
    output_path = os.path.join(args.log_dir, f"{out_base}.jsonl")

    gpu_name = _detect_gpu_name()

    # Infer dataset name from data path
    dataset_name = infer_dataset_name(args.data_path)
    if dataset_name is None:
        dataset_name = os.path.basename(args.data_path)
    effective_answer_mode = resolve_answer_mode(args.answer_mode, dataset_name)

    data_path_base = os.path.basename(args.data_path)
    conflict_prompt = is_conflict_dataset(data_path_base)
    is_single_ans = (effective_answer_mode == "single")

    _print_meta_block(
        "RUN META (START) - Standard RAG Baseline",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": dataset_name,
            "answer_mode": args.answer_mode,
            "effective_answer_mode": effective_answer_mode,
            "conflict_prompt": conflict_prompt,
            "is_single_answer": is_single_ans,
            "model_name": args.model_name,
            "gpu_name": gpu_name,
            "log_dir": args.log_dir,
            "output_jsonl": output_path,
            "args": vars(args),
        }
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    # dataset
    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line.strip()) for line in f if line.strip()]

    # model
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
        args.model_name,
        cache_dir=args.cache_dir,
        token=hf_token,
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
        for i in tqdm(range(len(all_data)), desc="Running Standard RAG Baseline", file=sys.stdout):
            entry = all_data[i]
            query = entry.get("question", "")

            # Extract documents
            documents = entry.get("documents", [])
            if documents and isinstance(documents[0], dict) and "text" in documents[0]:
                docs_text = [d.get("text", "") for d in documents]
            else:
                docs_text = [str(d) for d in documents]

            # Standard RAG: single call with all documents
            efficiency = init_efficiency_tracker()
            reset_peak_memory_stats()
            sample_t0 = time.perf_counter()
            response = standard_rag(
                query,
                docs_text,
                generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                conflict_prompt=conflict_prompt,
                dataset_name=dataset_name,
                answer_mode=args.answer_mode,
            )
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "avg_rounds": 1.0,
                    "round3_ratio": 0.0,
                },
            )

            # Parse answer based on dataset type
            if is_single_ans:
                pred_answer_str = parse_answer_single(response, dataset_name)
                pred_answers = [pred_answer_str] if pred_answer_str else []
            else:
                pred_answers = parse_answer_multi(response, dataset_name)

            gold_answers = _coerce_gold_answers(entry)

            # Evaluate based on dataset type
            if is_single_ans and gold_answers:
                # Single-answer evaluation
                em = em_score_single(pred_answer_str if pred_answer_str else "", gold_answers, dataset_name)
                precision, recall, f1 = prf1_scores_single(pred_answer_str if pred_answer_str else "", gold_answers, dataset_name)
            elif gold_answers:
                # Multi-answer evaluation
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

            # attach eval + meta for this sample
            # Note: documents are preserved for compatibility with MADAM-origin output format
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
                "method": "standard-rag",
                "num_documents": len(docs_text),
                "response": response,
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
        "RUN META (END) - Standard RAG Baseline",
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
