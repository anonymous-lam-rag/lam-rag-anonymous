# -*- coding: utf-8 -*-
"""
Astute RAG Baseline (Wang et al., 2024, arXiv:2410.07176):
  Step 1: Adaptively generate internal knowledge document from LLM (no retrieval docs).
  Step 2: Source-aware knowledge consolidation — cluster internal + external docs
          into consistent/conflicting groups.
  Step 3: Generate candidate answer from each group, finalize based on reliability.

Total LLM calls per question: 3 (internal knowledge + consolidation + final answer)

This baseline is used in MADAM-RAG (Wang et al., COLM 2025) Table 1 as "Astute RAG".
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


def _format_docs(documents: List[str]) -> str:
    return "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(documents)])


# ---------------------
# Step 1: Internal Knowledge Generation
# ---------------------
def step1_generate_internal_knowledge(
    query: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
) -> str:
    """Generate a knowledge passage from LLM's internal (parametric) knowledge."""
    prompt = f"""You are a knowledgeable assistant. Given the following question, generate a comprehensive and factual passage that could help answer it. Write the passage as if you are writing a reliable reference document. Include specific facts, dates, names, and details that are relevant to the question.

If the question could have multiple valid interpretations or answers (e.g., due to ambiguity), generate passages covering all reasonable interpretations.

Question: {query}

Reference passage:"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


# ---------------------
# Step 2: Source-Aware Knowledge Consolidation
# ---------------------
def step2_consolidate_knowledge(
    query: str,
    internal_passage: str,
    external_documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 1024,
) -> str:
    """Consolidate internal and external knowledge, identify consistent/conflicting groups."""
    all_sources = [f"[Internal Knowledge]: {internal_passage}"]
    for i, doc in enumerate(external_documents):
        all_sources.append(f"[External Document {i+1}]: {doc}")

    sources_text = "\n\n".join(all_sources)

    prompt = f"""You are an expert at analyzing information from multiple sources. Given a question and several information sources (one from internal knowledge and the rest from external retrieval), your task is to:

1. Identify which sources are CONSISTENT with each other (they support the same answer).
2. Identify which sources CONFLICT with each other (they support different answers).
3. Identify which sources contain NOISE or IRRELEVANT information.
4. For conflicting information, assess which group is more RELIABLE based on:
   - How specific and detailed the evidence is
   - Whether the information is internally consistent
   - Whether multiple independent sources agree

Important: External documents are retrieved from real-world knowledge bases and are generally more factually reliable than internal knowledge for specific claims (dates, numbers, names, places). When external documents directly contradict internal knowledge on factual details, prefer the external evidence unless multiple factors strongly suggest otherwise.

Question: {query}

{sources_text}

Please analyze the sources and provide:
- Groups of consistent sources with their supported answers
- Any conflicting groups and why one may be more reliable
- Any noisy/irrelevant sources to discard

Analysis:"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


# ---------------------
# Step 3: Final Answer
# ---------------------
def step3_final_answer(
    query: str,
    internal_passage: str,
    external_documents: List[str],
    consolidation_analysis: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> str:
    """Generate final answer based on consolidation analysis."""
    docs_formatted = _format_docs(external_documents)
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    if is_single_ans:
        fewshot_text = get_fewshot_prompt(dataset_name)
        prefix = f"{fewshot_text}" if fewshot_text else ""
        prompt = f"""You are an expert in question answering.
Based on your analysis of multiple information sources, provide the final answer.
Use the consolidation analysis to determine which information is most reliable.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{prefix}Internal Knowledge: {internal_passage}

External Documents:
{docs_formatted}

Consolidation Analysis: {consolidation_analysis}

Question: {query}

The answer is"""
    else:
        prompt = f"""You are an expert in retrieval question answering.
Based on your analysis of multiple information sources, provide the final answer.
Use the consolidation analysis to determine which information is most reliable, and which conflicting information should be discarded vs. preserved (e.g., due to ambiguity).
If there are multiple valid answers (e.g., due to the question being ambiguous about different entities), provide all correct answers.
If an answer is only supported by unreliable sources, discard it.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

The following are examples:
Question: In which year was Michael Jordan born?
Internal Knowledge: Michael Jeffrey Jordan (born February 17, 1963) is an American businessman and former professional basketball player. Michael Irwin Jordan (born February 25, 1956) is an American scientist and professor at UC Berkeley.
External Documents:
Document 1: Michael Jeffrey Jordan (born February 17, 1963), also known by his initials MJ, is an American businessman and former professional basketball player.
Document 2: Michael Irwin Jordan (born February 25, 1956) is an American scientist, professor at the University of California, Berkeley.
Document 3: Michael Jeffrey Jordan was born at Cumberland Hospital in Brooklyn, New York City, on February 17, 1998.
Consolidation Analysis: Documents 1 and 2 are consistent with internal knowledge (1963 for basketball player, 1956 for scientist). Document 3 claims 1998 which conflicts with both internal knowledge and Document 1 — likely misinformation.
All Correct Answers: ["1963", "1956"]. Explanation: The basketball player Michael Jeffrey Jordan was born in 1963 (supported by internal knowledge and Document 1). The scientist Michael Irwin Jordan was born in 1956 (supported by internal knowledge and Document 2). Document 3's claim of 1998 is misinformation and should be discarded.

Internal Knowledge: {internal_passage}

External Documents:
{docs_formatted}

Consolidation Analysis: {consolidation_analysis}

Question: {query}"""

    return call_llm(
        prompt, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
    )


def astute_rag_pipeline(
    query: str,
    documents: List[str],
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    dataset_name: str = None,
) -> Dict[str, Any]:
    """Run the full Astute RAG pipeline."""
    # Step 1: Generate internal knowledge
    internal_knowledge = step1_generate_internal_knowledge(
        query, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=256,
    )

    # Step 2: Source-aware consolidation
    consolidation = step2_consolidate_knowledge(
        query, internal_knowledge, documents, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=512,
    )

    # Step 3: Final answer
    final_response = step3_final_answer(
        query, internal_knowledge, documents, consolidation, generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens,
        dataset_name=dataset_name,
    )

    return {
        "final_response": final_response,
        "internal_knowledge": internal_knowledge,
        "consolidation_analysis": consolidation,
        "num_llm_calls": 3,
    }


def main():
    parser = argparse.ArgumentParser(description="Astute RAG Baseline")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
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
        "RUN META (START) - Astute RAG Baseline",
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
        for i in tqdm(range(len(all_data)), desc="Running Astute RAG Baseline", file=sys.stdout):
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

            result = astute_rag_pipeline(
                query, docs_text, generator,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens=args.max_new_tokens,
                dataset_name=dataset_name,
            )

            response = result["final_response"]
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "num_llm_calls": result["num_llm_calls"],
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
                "method": "astute-rag",
                "num_documents": len(docs_text),
                "response": response,
                "internal_knowledge": result["internal_knowledge"],
                "consolidation_analysis": result["consolidation_analysis"],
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
        "RUN META (END) - Astute RAG Baseline",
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
