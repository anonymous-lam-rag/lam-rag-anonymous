# -*- coding: utf-8 -*-
"""
No RAG Baseline:
- Direct question answering without any retrieved documents
- Model answers based on its internal knowledge only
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

# No external prompt loader - using hard-coded prompts

# Add path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    normalize_answer, em_score, prf1_scores,
    em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi,
    is_single_answer_dataset, is_conflict_dataset, infer_dataset_name,
    _get_job_id, _sanitize_filename_component, _get_job_name,
    _print_meta_block, _detect_gpu_name, _coerce_gold_answers,
    get_fewshot_prompt, FEWSHOT_EXAMPLES,
    resolve_dtype, get_primary_device, clear_device_cache, synchronize_device
)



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
def call_llm(prompt: str, generator, max_new_tokens: int = 512) -> str:
    messages = [{"role": "user", "content": prompt}]
    output = generator(
        messages,
        max_new_tokens=max_new_tokens,
        top_p=None,
        do_sample=False,
    )
    return output[0]["generated_text"][-1]["content"].strip()


# -----------------------------
# Prompts
# -----------------------------
def direct_qa(
    query: str,
    generator,
    *,
    max_new_tokens: int = 512,
    conflict_prompt: bool = False,
    dataset_name: str = None,
) -> str:
    """
    Direct question answering without any retrieved documents.
    The model answers based on its internal knowledge only.

    Args:
        query: The question to answer
        generator: The LLM generator
        max_new_tokens: Maximum tokens to generate
        conflict_prompt: Whether to use conflict-specific prompt
        dataset_name: Dataset name for dataset-specific prompts
    """
    # Determine if this is a single-answer dataset
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    # Hard-coded prompts
    if conflict_prompt:
        prompt = f"""You are an expert question answering system.

Please respond with the exact answer only. Do not be verbose or provide extra information.
If your internal knowledge contains conflicting or multiple incompatible answers, respond 'conflict'.
If you do not have enough knowledge to answer, respond 'unknown'.

Rules:
- Output MUST be exactly one line containing ONLY ONE of:
  1) conflict
  2) unknown
  3) the single best-supported answer string
- Do NOT output quotes, JSON, lists, or explanations
- Do NOT provide reasoning, context, or additional information
- Output ONLY the single word: 'conflict', 'unknown', or the answer

Question: {query}

Answer:"""
    elif is_single_ans:
        # Single-answer datasets: Use DyPRAG-style prompt with few-shot examples
        fewshot_text = get_fewshot_prompt(dataset_name)
        if fewshot_text:
            prompt = f"""You are an expert in question answering.
Please respond with the exact answer only. Do not be verbose or provide extra information.
{fewshot_text}Now answer the following question:

Question: {query}

The answer is"""
        else:
            prompt = f"""You are an expert in question answering.
Please respond with the exact answer only. Do not be verbose or provide extra information.

Question: {query}

The answer is"""
    else:
        # Multi-answer datasets: Simplified prompt
        prompt = f"""You are an expert in question answering.
Please respond with the exact answer only. Do not be verbose or provide extra information.
If there are multiple correct answers, please list them all.

Question: {query}

Answer:"""

    return call_llm(prompt, generator, max_new_tokens=max_new_tokens)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="No RAG Baseline - Direct QA without retrieved documents")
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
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

    data_path_base = os.path.basename(args.data_path)
    conflict_prompt = is_conflict_dataset(data_path_base)
    is_single_ans = is_single_answer_dataset(dataset_name)

    _print_meta_block(
        "RUN META (START) - No RAG Baseline",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": dataset_name,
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
        for i in tqdm(range(len(all_data)), desc="Running No RAG Baseline", file=sys.stdout):
            entry = all_data[i]
            query = entry.get("question", "")

            # Direct QA without any documents
            response = direct_qa(
                query,
                generator,
                max_new_tokens=args.max_new_tokens,
                conflict_prompt=conflict_prompt,
                dataset_name=dataset_name,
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
            documents = entry.get("documents", [])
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
                "method": "no-rag",
                "response": response,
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
        "RUN META (END) - No RAG Baseline",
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
