# -*- coding: utf-8 -*-
"""
DyPRAG Single-Round Baseline:
- 将多个文档分别转换为 LoRA delta 后平均合并
- 单轮回答（非多轮辩论）
- 两个变体：
  - dyprag: 仅使用 LoRA 注入，不给文档文本
  - dyprag-combine: LoRA 注入 + 文档文本（信息上界）

参考: LaM-refine.py 中的 text_to_delta() 和 messages_to_avg_delta()
"""

import argparse
import os
import re
import gc
import json
import time
import torch
import string
from typing import List, Dict, Any
from tqdm import tqdm
from transformers import set_seed
from collections import Counter
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    get_model, delta_inject, delta_remove, resolve_dtype,
    normalize_answer, em_score, prf1_scores,
    em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi,
    is_single_answer_dataset, is_conflict_dataset, infer_dataset_name,
    resolve_answer_mode, use_single_answer_branch,
    _get_job_id, _sanitize_filename_component, _get_job_name,
    _print_meta_block, _detect_gpu_name, _coerce_gold_answers,
    _to_gen_cfg_dict, get_fewshot_prompt,
    clear_device_cache, synchronize_device,
    init_efficiency_tracker, update_efficiency_generation,
    update_efficiency_phase, finalize_efficiency_tracker,
    reset_peak_memory_stats,
)
from projector import ParameterTranslator
from peft import LoraConfig, get_peft_model

# No external prompt loader - using hard-coded prompts


# -----------------------------
# PEFT wrapper (aligned with LaM-refine.py)
# -----------------------------
def _peft_wrap(model, lora_rank):
    """
    Wrap model with PEFT LoRA configuration.
    This is necessary for delta_inject to work correctly with projector outputs.
    """
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=['down_proj', 'gate_proj', 'up_proj'],
        inference_mode=True,
        r=lora_rank,
        lora_alpha=32,
        lora_dropout=0.0,
    )
    wrapped = get_peft_model(model, peft_cfg)
    wrapped.eval()
    return wrapped


# -----------------------------
# Slurm-aligned logging helpers
# -----------------------------
def _get_out_base_name() -> str:
    return f"{_get_job_id()}-{_get_job_name()}"


# -----------------------------
# Text utilities & evaluation
# -----------------------------
# Note: normalize_answer, em_score, _token_f1, prf1_scores are now imported from utils.py


# -----------------------------
# LLM calling helpers
# -----------------------------
def call_llm_chat(
    messages,
    model,
    tokenizer,
    generation_config,
    *,
    efficiency_tracker=None,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
):
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(prompt, return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    gen_cfg = _to_gen_cfg_dict(generation_config)
    gen_cfg.update(dict(
        do_sample=bool(do_sample),
        num_beams=1, max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        pad_token_id=getattr(tokenizer, "pad_token_id", getattr(tokenizer, "eos_token_id", None)),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
    ))
    if do_sample:
        gen_cfg["temperature"] = float(temperature)
        gen_cfg["top_p"] = float(top_p)
        if top_k is not None:
            gen_cfg["top_k"] = int(top_k)
    else:
        gen_cfg.update(dict(temperature=None, top_p=None, top_k=None))

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_cfg)

    seq = out.sequences[0]
    cut = inputs["input_ids"].shape[1]
    gen_ids = seq[cut:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    update_efficiency_generation(
        efficiency_tracker,
        tokenizer,
        prompt_text=prompt,
        response_text=text,
        elapsed_seconds=(time.perf_counter() - t0),
    )
    return text


# -----------------------------
# DyPRAG Projector & Delta functions
# -----------------------------
def build_projector(
    model,
    projector_path: str,
    inference_epoch: int,
    lora_rank: int,
    projector_p: int,
    projector_dtype: torch.dtype = torch.float32,
) -> ParameterTranslator:
    """Build and load the ParameterTranslator (projector)."""
    modules = ["down_proj", "up_proj", "gate_proj"]
    layers = list(range(model.config.num_hidden_layers))
    dev = next(model.parameters()).device
    projector = ParameterTranslator(
        modules, layers,
        model.config.hidden_size,
        model.config.intermediate_size,
        lora_rank,
        projector_p,
        dtype=projector_dtype,
    ).to(dev)

    ckpt = os.path.join(projector_path, f"epoch_{max(inference_epoch - 1, 0)}.pt")
    try:
        state = torch.load(ckpt, map_location=dev, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=dev)
    projector.load_state_dict(state.get("model_state_dict", state))
    projector.eval()
    return projector


def text_to_delta(text: str, model, tokenizer, projector: ParameterTranslator, max_len: int = 1500):
    """Convert a single text to LoRA delta using the projector."""
    tokens = tokenizer(
        text, padding=True, truncation=True, return_tensors="pt", max_length=max_len
    )
    dev = next(model.parameters()).device
    tokens = {k: v.to(dev) for k, v in tokens.items()}
    with torch.no_grad():
        out = model(tokens["input_ids"], attention_mask=tokens.get("attention_mask", None), output_hidden_states=True)
        input_embed = out.hidden_states[-1][:, -1, :]
        if hasattr(projector, "dtype") and projector.dtype is not None:
            input_embed = input_embed.to(dtype=projector.dtype)
        deltas = projector(input_embed)
    return deltas


def documents_to_avg_delta(
    documents: List[str],
    model,
    tokenizer,
    projector: ParameterTranslator,
    max_len: int = 1500,
) -> Dict[str, torch.Tensor]:
    """
    Convert multiple documents to LoRA deltas and average them.

    This is the core DyPRAG single-round operation:
    1. Convert each document to a LoRA delta
    2. Average all deltas into a single combined delta

    Args:
        documents: List of document strings
        model: The language model
        tokenizer: The model tokenizer
        projector: ParameterTranslator for text -> delta conversion
        max_len: Maximum token length for each document

    Returns:
        Averaged delta dictionary with lora_A/lora_B weights
    """
    dev = next(model.parameters()).device
    all_deltas = []

    for doc in documents:
        tokens = tokenizer(doc, padding=True, truncation=True, return_tensors="pt", max_length=max_len)
        tokens = {k: v.to(dev) for k, v in tokens.items()}
        with torch.no_grad():
            out = model(tokens["input_ids"], attention_mask=tokens.get("attention_mask", None), output_hidden_states=True)
            input_embeds = out.hidden_states[-1][:, -1, :]
            if hasattr(projector, "dtype") and projector.dtype is not None:
                input_embeds = input_embeds.to(dtype=projector.dtype)
            delta = projector(input_embeds)
        all_deltas.append(delta)

    # Average all deltas
    common_keys = set(all_deltas[0].keys())
    for d in all_deltas[1:]:
        common_keys &= set(d.keys())
    merged = {k: torch.stack([d[k] for d in all_deltas], dim=0).mean(dim=0) for k in common_keys}
    return merged


# -----------------------------
# DyPRAG Single-Round Inference
# -----------------------------
def dyprag_inference(
    query: str,
    documents: List[str],
    model,
    tokenizer,
    generation_config,
    projector: ParameterTranslator,
    *,
    efficiency_tracker=None,
    combine: bool = False,  # If True, also show document text (dyprag-combine)
    conflict_prompt: bool = False,  # If True, use conflict-specific prompt
    max_new_tokens: int = 512,
    max_doc_len: int = 1500,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    dataset_name: str = "",
    answer_mode: str = "auto",
) -> str:
    """
    DyPRAG single-round inference.

    Args:
        query: The question to answer
        documents: List of document strings
        model, tokenizer, generation_config: LLM components
        projector: ParameterTranslator for text -> delta conversion
        combine: If True, also include document text in prompt (dyprag-combine mode)
        max_new_tokens: Maximum tokens to generate
        max_doc_len: Maximum token length for each document
        dataset_name: Dataset filename for prompt selection

    Returns:
        Model response string
    """
    # Step 1: Convert documents to averaged LoRA delta
    t_delta = time.perf_counter()
    doc_delta = documents_to_avg_delta(documents, model, tokenizer, projector, max_len=max_doc_len)
    update_efficiency_phase(efficiency_tracker, "text2lora_seconds", time.perf_counter() - t_delta)

    # Step 2: Inject the delta into the model
    t_inject = time.perf_counter()
    delta_inject(model, doc_delta)
    update_efficiency_phase(efficiency_tracker, "delta_inject_seconds", time.perf_counter() - t_inject)

    try:
        # Step 3: Generate answer with delta injected
        # Prompts aligned with LaM-refine and standard RAG for consistency

        docs_formatted = "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(documents)])

        # Determine if this is a single-answer dataset
        is_single_ans = use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode)

        # Conflict prompt: strict single-answer format (no few-shot, no explanation)
        if conflict_prompt:
            prompt = f"""You are an expert question answering system.

Please respond with the exact answer only based on the provided information and your own knowledge. Do not be verbose or provide extra information.
If there is conflict information or multiple incompatible answers supported by the provided information, respond 'conflict'.
If the provided information does not provide enough information to answer, respond 'unknown'.

Rules:
- Output MUST be exactly one line containing ONLY ONE of:
  1) conflict
  2) unknown
  3) the single best-supported answer string
- Do NOT output quotes, JSON, lists, or explanations.

Question: {query}"""

            if combine:
                prompt += f"\n\n{docs_formatted}"

            prompt += "\nAnswer:"

        # Single-answer datasets: Use DyPRAG-style prompt with few-shot
        elif is_single_ans:
            fewshot_text = get_fewshot_prompt(dataset_name)

            if combine:
                # dyprag-combine: show documents + few-shot
                if fewshot_text:
                    prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information and your own knowledge.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{fewshot_text}Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""
                else:
                    prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information and your own knowledge.
Please respond with the exact answer only. Do not be verbose or provide extra information.

Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""
            else:
                # dyprag: LoRA-only injection (no document text shown)
                if fewshot_text:
                    prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information and your own knowledge.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{fewshot_text}Question: {query}

The answer is"""
                else:
                    prompt = f"""You are an expert in question answering.
Please answer the following question based on the provided information and your own knowledge.
Please respond with the exact answer only. Do not be verbose or provide extra information.

Question: {query}

The answer is"""

        # Multi-answer datasets: Keep current prompt
        elif combine:
            # dyprag-combine: show documents + few-shot examples
            # Aligned with LaM-refine aggregator combine mode (L721-730)
            # Few-shot example from standard RAG (Michael Jordan)
            fewshot_example = """The following are examples:
Question: In which year was Michael Jordan born?
Document 1: Michael Jeffrey Jordan (born February 17, 1963), also known by his initials MJ, is an American businessman and former professional basketball player. He played 15 seasons in the National Basketball Association (NBA) between 1984 and 2003, winning six NBA championships with the Chicago Bulls.
Document 2: Michael Irwin Jordan (born February 25, 1956) is an American scientist, professor at the University of California, Berkeley, research scientist at the Inria Paris, and researcher in machine learning, statistics, and artificial intelligence.
Document 3: Michael Jeffrey Jordan was born at Cumberland Hospital in Brooklyn, New York City, on February 17, 1998, to bank employee Deloris (née Peoples) and equipment supervisor James R. Jordan Sr.
Document 4: Jordan played college basketball with the North Carolina Tar Heels. As a freshman, he was a member of the Tar Heels' national championship team in 1982.
All Correct Answers: ["1963", "1956"]. Explanation: Document 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on February 17, 1963, so 1963 is correct. Document 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 is also correct. Document 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Document 4 does not provide any useful information.

"""
            prompt = f"""You are an expert in retrieval question answering.

You will be provided a question with multiple documents. Please answer the question by referring to the provided information and your own knowledge.
If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation.
If there is no correct answer, please reply 'unknown'.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

{fewshot_example}
Question: {query}

{docs_formatted}"""
        else:
            # dyprag: LoRA-only injection (no document text shown)
            # Aligned with LaM-refine aggregator non-combine mode (L708-717)
            prompt = f"""You are an expert question answering system.

Please answer the following question based on the provided information and your own knowledge.
If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation.
If there is no correct answer, please reply 'unknown'.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

Question: {query}"""

        messages = [{"role": "user", "content": prompt}]
        response = call_llm_chat(
            messages,
            model,
            tokenizer,
            generation_config,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    finally:
        # Step 4: Always remove the delta after generation
        t_remove = time.perf_counter()
        delta_remove(model, doc_delta)
        update_efficiency_phase(efficiency_tracker, "delta_remove_seconds", time.perf_counter() - t_remove)
        del doc_delta
        clear_device_cache()
        gc.collect()

    return response


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="DyPRAG Single-Round Baseline")
    parser.add_argument("--model_name", type=str, required=True)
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

    # dtype controls
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--projector_dtype", type=str, default="fp32", choices=["bf16", "fp32"])

    # DyPRAG projector parameters
    parser.add_argument("--projector_path", type=str, required=True,
                        help="Directory containing projector ckpts named epoch_{k}.pt")
    parser.add_argument("--inference_epoch", type=int, default=1)
    parser.add_argument("--lora_rank", type=int, default=2)
    parser.add_argument("--projector_p", type=int, default=32)

    # DyPRAG variant
    parser.add_argument("--combine", action="store_true",
                        help="If set, use dyprag-combine mode (LoRA + document text)")
    parser.add_argument("--max_doc_len", type=int, default=1500,
                        help="Maximum token length for each document when converting to delta")

    args = parser.parse_args()
    set_seed(args.seed)

    # Output paths
    out_base = _get_out_base_name()
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    output_path = os.path.join(log_dir, f"{out_base}.jsonl")

    # Build run tag
    variant = "dyprag-combine" if args.combine else "dyprag"
    # Backward-compat fields consumed by scripts/update_index.py
    args.message_transport = variant
    args.agent_context = "history"
    run_prefix = out_base
    out_tag = f"{variant}_rank{args.lora_rank}_p{args.projector_p}"

    gpu_name = _detect_gpu_name()
    dataset_name = os.path.basename(args.data_path)
    conflict_prompt = ("conflict" in dataset_name.lower())

    # Infer dataset type for answer parsing and scoring
    inferred_dataset = infer_dataset_name(dataset_name)
    effective_answer_mode = resolve_answer_mode(args.answer_mode, inferred_dataset)
    is_single_ans = (effective_answer_mode == "single")

    # Print meta block
    _print_meta_block(
        "RUN META (START) - DyPRAG Single-Round Baseline",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": dataset_name,
            "inferred_dataset": inferred_dataset,
            "answer_mode": args.answer_mode,
            "effective_answer_mode": effective_answer_mode,
            "is_single_answer": is_single_ans,
            "variant": variant,
            "conflict_prompt": conflict_prompt,
            "model_name": args.model_name,
            "dtype": args.dtype,
            "projector_dtype": args.projector_dtype,
            "lora_rank": args.lora_rank,
            "projector_p": args.projector_p,
            "projector_path": args.projector_path,
            "inference_epoch": args.inference_epoch,
            "gpu_name": gpu_name,
            "out_base": out_base,
            "output_jsonl": output_path,
            "out_tag_full": out_tag,
            "args": vars(args),
        }
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    # Load data
    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line) for line in f]

    # Load model
    model, tokenizer, generation_config = get_model(
        args.model_name,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
    )

    # CRITICAL: Wrap model with PEFT to match projector training structure
    # Without this, delta_inject will fail with AttributeError on Qwen2Model
    model = _peft_wrap(model, args.lora_rank)

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load projector
    proj_dtype = resolve_dtype(args.projector_dtype)
    projector = build_projector(
        model,
        args.projector_path,
        args.inference_epoch,
        args.lora_rank,
        args.projector_p,
        projector_dtype=proj_dtype,
    )

    # Evaluation
    total_em, counted = 0, 0
    total_precision, total_recall, total_f1 = 0.0, 0.0, 0.0

    with open(output_path, "w", encoding="utf-8") as out:
        for idx in tqdm(range(len(all_data)), desc=f"Running {variant}", file=sys.stdout):
            ex = all_data[idx]
            query = ex["question"]

            # Extract documents
            raw_docs = ex.get("documents", [])
            if raw_docs and isinstance(raw_docs[0], dict) and "text" in raw_docs[0]:
                documents = [d.get("text", "") for d in raw_docs]
            else:
                documents = [str(d) for d in raw_docs]

            # DyPRAG inference
            efficiency = init_efficiency_tracker()
            reset_peak_memory_stats()
            sample_t0 = time.perf_counter()
            response = dyprag_inference(
                query,
                documents,
                model,
                tokenizer,
                generation_config,
                projector,
                efficiency_tracker=efficiency,
                combine=args.combine,
                conflict_prompt=conflict_prompt,
                max_new_tokens=args.max_new_tokens,
                max_doc_len=args.max_doc_len,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                dataset_name=inferred_dataset,
                answer_mode=args.answer_mode,
            )
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(documents),
                    "avg_rounds": 1.0,
                    "round3_ratio": 0.0,
                },
            )

            # Parse answer based on dataset type
            if is_single_ans:
                pred_answer_str = parse_answer_single(response)
                pred_answers = [pred_answer_str] if pred_answer_str else []
            else:
                pred_answers = parse_answer_multi(response)

            gold_answers = _coerce_gold_answers(ex)

            # Score based on dataset type
            em = None
            precision = recall = f1 = None
            if gold_answers is not None:
                if is_single_ans:
                    em = em_score_single(pred_answer_str if pred_answer_str else "", gold_answers)
                    precision, recall, f1 = prf1_scores_single(pred_answer_str if pred_answer_str else "", gold_answers)
                else:
                    em = em_score(pred_answers, gold_answers, inferred_dataset)
                    precision, recall, f1 = prf1_scores(pred_answers, gold_answers, inferred_dataset)

            if em is not None:
                total_em += int(em)
                total_precision += float(precision)
                total_recall += float(recall)
                total_f1 += float(f1)
                counted += 1

            # Record
            rec_out = {
                "index": idx,
                "question": query,
                "documents": raw_docs,
                "pred_answers": pred_answers,
                "gold_answers": gold_answers,
                "final_answers": pred_answers,
                "final_aggregation": response,
                "em": em,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "model_name": args.model_name,
                "gpu_name": gpu_name,
                "run_prefix": run_prefix,
                "out_tag_full": out_tag,
                "method": variant,
                "variant": variant,
                "lora_rank": args.lora_rank,
                "projector_p": args.projector_p,
                "num_documents": len(documents),
                "response": response,
                "efficiency": efficiency,
            }

            out.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            out.flush()

            if (idx + 1) % 10 == 0:
                gc.collect()
                clear_device_cache()

    em_percent = (total_em / counted * 100.0) if counted else None
    precision_avg = (total_precision / counted * 100.0) if counted else None
    recall_avg = (total_recall / counted * 100.0) if counted else None
    f1_avg = (total_f1 / counted * 100.0) if counted else None

    _print_meta_block(
        "RUN META (END) - DyPRAG Single-Round Baseline",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "variant": variant,
            "output_jsonl": output_path,
            "dtype": args.dtype,
            "projector_dtype": args.projector_dtype,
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

    # Cleanup
    try:
        del model
        del tokenizer
        del projector
    except Exception:
        pass
    gc.collect()
    synchronize_device()
    clear_device_cache()


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
