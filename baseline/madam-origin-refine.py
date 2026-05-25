# -*- coding: utf-8 -*-
"""
MADAM-origin (baseline) refined against LaM-refine:
- agent_context switch: pass aggregator summary / history / both / none to agents in later rounds
- EM scoring (set exact match after normalization) + end-of-run EM report
- log naming aligned with Slurm stdout pattern logs/%x-%j.out:
    jsonl -> logs/<job_name>-<job_id>.jsonl
- run meta printed to stdout (so it lands in the Slurm log .out)

Note: This script keeps the original "pipeline" calling style; it does NOT include DyPRAG/LoRA message transport.
"""

import argparse
import os
import re
import gc
import json
import time
import torch
import string
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, set_seed
from collections import Counter

# Add path to import utils
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    normalize_answer, em_score, prf1_scores,
    em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi,
    is_single_answer_dataset, is_conflict_dataset, infer_dataset_name,
    resolve_answer_mode, use_single_answer_branch,
    _get_job_id, _sanitize_filename_component, _get_job_name,
    _print_meta_block, _detect_gpu_name, _coerce_gold_answers,
    _split_answer_expl, _clean_answers, get_fewshot_prompt,
    resolve_dtype, get_primary_device, clear_device_cache, synchronize_device,
    init_efficiency_tracker, update_efficiency_generation,
    finalize_efficiency_tracker, reset_peak_memory_stats,
)


# -----------------------------
# Slurm-aligned logging helpers
# -----------------------------
# Note: _get_job_id, _sanitize_filename_component, _get_job_name, _get_out_base_name,
#       _print_meta_block, _detect_gpu_name are now imported from utils.py

def _get_out_base_name() -> str:
    """
    Align with #SBATCH -o logs/%j-%x.out => <job_id>-<job_name>
    """
    return f"{_get_job_id()}-{_get_job_name()}"


# -----------------------------
# Text utilities & evaluation
# -----------------------------
# Note: normalize_answer, em_score, _token_f1, prf1_scores, _split_answer_expl, _clean_answers are now imported from utils.py


def parse_aggregator_answers(agg_text: str) -> List[str]:
    """
    [DEPRECATED] Legacy aggregator answer parser.
    Use parse_answer_single() or parse_answer_multi() from utils.py instead.

    Kept for backward compatibility only.

    Parse aggregator output in multiple formats:
    1. JSON: {"answers": ["a", "b"]}
    2. List format: All Correct Answers: ["a", "b"]
    3. Simple format: Answer: xxx
    4. Agent format: Answer: xxx. Explanation: yyy
    """
    if not agg_text:
        return []
    txt = agg_text.strip()
    low = txt.lower().strip()
    low = low.rstrip(" .!?\n\t\r\"'`")

    if low in {"conflict", "unknown"}:
        return [low]
    try:
        m = re.search(r'\{[^{}]*"answers"\s*:\s*\[[^\]]*\][^{}]*\}', agg_text, flags=re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answers" in obj and isinstance(obj["answers"], list):
                answers = [str(a).strip() for a in obj["answers"] if isinstance(a, str)]
                return _clean_answers(answers)
    except json.JSONDecodeError:
        pass

    m = re.search(r'All\s*Correct\s*Answers\s*:\s*\[(.*?)\]', agg_text, flags=re.I | re.S)
    if m:
        inside = m.group(1)
        try:
            answers = [str(x).strip() for x in json.loads("[" + inside + "]")]
            return _clean_answers(answers)
        except json.JSONDecodeError:
            answers = [p.strip(" '\"\n. ") for p in inside.split(",") if p.strip()]
            return _clean_answers(answers)

    m = re.search(r'Answer\s*:\s*([^\n\.]+)', agg_text, flags=re.I)
    if m:
        answer = m.group(1).strip()
        if answer:
            return [answer]

    return []


# Note: em_score, prf1_scores are now imported from utils.py

# -----------------------------
# LLM calling helpers
# -----------------------------
def call_llm(
    prompt: str,
    generator,
    max_new_tokens: int = 512,
    *,
    tokenizer=None,
    efficiency_tracker=None,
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
    # chat-style pipeline output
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
def agent_response(
    query: str,
    document: str,
    generator,
    *,
    agg_summary: str = "",
    history: str = "",
    max_new_tokens: int = 512,
    tokenizer=None,
    efficiency_tracker=None,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    dataset_name: str = None,
    answer_mode: str = "auto",
):
    # Add few-shot examples for single-answer datasets only
    from utils import get_fewshot_prompt

    fewshot_text = ""
    is_single_ans = use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode)

    # Disable Agent few-shot for single-answer datasets (verified harmful in stage 3)
    # if is_single_ans and dataset_name:
    #     fewshot_text = get_fewshot_prompt(dataset_name)
    #     if fewshot_text:
    #         fewshot_text = fewshot_text + "\n"

    if agg_summary and history:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

Aggregator summary from the previous round:
{agg_summary}

Additionally, here are other agents' previous responses as context:
{history}

Please reconsider your answer accordingly. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    elif agg_summary:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

The following is the aggregator-generated summary from the previous round:
{agg_summary}

Please reconsider your answer accordingly. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    elif history:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

The following responses are from other agents as additional information.
{history}

Answer the question based on the document and other agents' response. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    else:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

Answer the question based only on this document. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""

    return call_llm(
        prompt,
        generator,
        max_new_tokens=max_new_tokens,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )


def aggregate_responses(
    query: str,
    responses: List[str],
    generator,
    *,
    max_new_tokens: int = 512,
    tokenizer=None,
    efficiency_tracker=None,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    conflict_prompt: bool = False,
    dataset_name: str = None,
    answer_mode: str = "auto",
) -> str:
    joined = "\n".join([f"Agent {i+1}: {r}" for i, r in enumerate(responses)])

    # Determine if this is a single-answer dataset
    is_single_ans = use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode)

    if conflict_prompt:
        prompt = f"""You are an expert in retrieval question answering.

Please respond with the exact answer only. Do not be verbose or provide extra information.
If there is conflict information or multiple incompatible answers supported by the agents/documents, the answer should be 'conflict'.
If the agents/documents do not provide enough information to answer, the answer should be 'unknown'.

Rules:
- Output MUST be exactly one line containing ONLY ONE of:
  1) conflict
  2) unknown
  3) the single best-supported answer string
- Do NOT output quotes, JSON, lists, or explanations.

Question: {query}

Agent responses:
{joined}

Answer:"""
    elif is_single_ans:
        # Single-answer datasets: Use HotpotQA few-shot + complete aggregation example
        from utils import get_fewshot_prompt
        fewshot_text = get_fewshot_prompt(dataset_name)

        # Add a complete multi-agent aggregation example with agent explanations
        aggregation_example = """
Example of aggregating agent responses:
Question: In which year was Michael Jordan born?
Agent responses:
Agent 1: Answer: 1963. Explanation: The document clearly states that Michael Jeffrey Jordan was born on February 17, 1963.
Agent 2: Answer: 1998. Explanation: According to the document provided, Michael Jeffrey Jordan was born on February 17, 1998.
Agent 3: Answer: Unknown. Explanation: The provided document does not include information about his birth year.

The answer is 1963. Explanation: Agent 1 provides the correct answer based on the document about basketball player Michael Jeffrey Jordan, who was born on February 17, 1963. Agent 2 provides an incorrect birth year of 1998, which contradicts the well-known fact. Agent 3 does not provide useful information.
"""

        prompt = f"""You are an aggregator reading answers from multiple agents.
Please answer the following question based on the provided information.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{fewshot_text}

{aggregation_example}

Question: {query}
Agent responses:
{joined}

The answer is"""
    else:
        # Multi-answer datasets: Keep current prompt with full Michael Jordan example
        prompt = f"""You are an aggregator reading answers from multiple agents.

If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation. If there is no correct answer, please reply 'unknown'.
Please follow the format: 'All Correct Answers: []. Explanation: {{}}.'

The following are examples:
Question: In which year was Michael Jordan born?
Agent responses:
Agent 1: Answer: 1963. Explanation: The document clearly states that Michael Jeffrey Jordan was born on February 17, 1963.
Agent 2: Answer: 1956. Explanation: The document states that Michael Irwin Jordan was born on February 25, 1956. However, it's important to note that this document seems to be about a different Michael Jordan, who is an American scientist, not the basketball player. The other agents' responses do not align with the information provided in the document.
Agent 3: Answer: 1998. Explanation: The According to the document provided, Michael Jeffrey Jordan was born on February 17, 1998.
Agent 4: Answer: Unknown. Explanation: The provided document focuses on Jordan's college and early professional career, mentioning his college championship in 1982 and his entry into the NBA in 1984, but it does not include information about his birth year.
All Correct Answers: ["1963", "1956"]. Explanation: Agent 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on Februray 17, 1963, so 1963 is correct. Agent 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 from Agent 2 is also correct. Agent 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Based on the correct information from Agent 1, Michael Jeffrey Jordan was born on February 17, 1963. Agent 4 does not provide any useful information.

Question: {query}
Agent responses:
{joined}"""
    return call_llm(
        prompt,
        generator,
        max_new_tokens=max_new_tokens,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )


# -----------------------------
# Multi-agent debate
# -----------------------------
def multi_agent_debate(
    query: str,
    documents: List[str],
    generator,
    *,
    num_rounds: int = 3,
    agent_context: str = "history",   # "aggregator" | "history" | "both" | "none"
    max_new_tokens_agent: int = 128,
    max_new_tokens_agg: int = 128,
    tokenizer=None,
    efficiency_tracker=None,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    conflict_prompt: bool = False,
    dataset_name: str = None,
    answer_mode: str = "auto",
) -> Dict[str, Any]:
    if agent_context not in ("aggregator", "history", "both", "none"):
        raise ValueError(f"agent_context must be one of aggregator/history/both/none, got {agent_context}")

    records: Dict[str, Any] = {}
    num_agents = len(documents)
    agent_outputs: List[str] = []

    # Round 1
    records["round1"] = {"answers": [], "explanations": []}
    for doc in documents:
        resp = agent_response(
            query,
            doc,
            generator,
            max_new_tokens=max_new_tokens_agent,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            dataset_name=dataset_name,
            answer_mode=answer_mode,
        )
        ans, expl = _split_answer_expl(resp)
        records["round1"]["answers"].append(ans)
        records["round1"]["explanations"].append(expl)
        agent_outputs.append(resp)

    records["round1"]["aggregation"] = aggregate_responses(
        query, agent_outputs, generator, max_new_tokens=max_new_tokens_agg,
        tokenizer=tokenizer, efficiency_tracker=efficiency_tracker,
        do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k,
        conflict_prompt=conflict_prompt, dataset_name=dataset_name, answer_mode=answer_mode,
    )

    # Additional rounds
    final_aggregation: Optional[str] = None
    prev_agg = records["round1"]["aggregation"]

    for t in range(1, num_rounds):
        round_key = f"round{t+1}"
        prev_round_key = f"round{t}"

        records[round_key] = {"answers": [], "explanations": []}
        new_outputs: List[str] = []

        for i, doc in enumerate(documents):
            history = ""
            if agent_context in ("history", "both"):
                history = "\n".join([f"Agent {j+1}: {agent_outputs[j]}" for j in range(num_agents) if j != i])

            agg_summary = prev_agg if agent_context in ("aggregator", "both") else ""

            resp = agent_response(
                query,
                doc,
                generator,
                agg_summary=agg_summary,
                history=history,
                max_new_tokens=max_new_tokens_agent,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency_tracker,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                dataset_name=dataset_name,
                answer_mode=answer_mode,
            )

            ans, expl = _split_answer_expl(resp)
            records[round_key]["answers"].append(ans)
            records[round_key]["explanations"].append(expl)
            new_outputs.append(resp)

        # convergence check (original MADAM-origin logic)
        pred_now = [normalize_answer(a) for a in records[round_key]["answers"]]
        pred_prev = [normalize_answer(a) for a in records[prev_round_key]["answers"]]
        assert len(pred_now) == len(pred_prev) == num_agents

        converged = True
        for k in range(num_agents):
            if pred_now[k] in pred_prev[k] or pred_prev[k] in pred_now[k]:
                continue
            converged = False
            break

        if converged:
            # use previous aggregation (round t) as final
            final_aggregation = records[prev_round_key]["aggregation"]
            break

        # update state + aggregate this round
        agent_outputs = new_outputs
        records[round_key]["aggregation"] = aggregate_responses(
            query, agent_outputs, generator, max_new_tokens=max_new_tokens_agg,
            tokenizer=tokenizer, efficiency_tracker=efficiency_tracker,
            do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k,
            conflict_prompt=conflict_prompt, dataset_name=dataset_name, answer_mode=answer_mode,
        )
        final_aggregation = records[round_key]["aggregation"]
        prev_agg = records[round_key]["aggregation"]

    # if never entered loop or only 1 round
    if final_aggregation is None:
        final_aggregation = records["round1"]["aggregation"]

    records["final_aggregation"] = final_aggregation
    return records


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp32"],
        help="Model loading dtype. Use bf16 on modern GPUs; fp32 for maximum numerical fidelity (slower / more memory).",
    )
    parser.add_argument("--cache_dir", type=str, default=None, help="Optional. HuggingFace cache directory. If omitted, uses the default HF cache (~/.cache/huggingface).")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument(
        "--answer_mode",
        type=str,
        default="auto",
        choices=["auto", "single", "multi"],
        help="Explicitly choose single-answer or multi-answer prompt/parsing/eval branch.",
    )
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    # new: agent context switch (aggregator/history/both/none)
    parser.add_argument(
        "--agent_context",
        type=str,
        default="history",
        choices=["aggregator", "history", "both", "none"],
        help="What to pass to agents from previous round(s): aggregator summary, history, both, or none."
    )

    # generation knobs
    parser.add_argument("--max_new_tokens_agent", type=int, default=512)
    parser.add_argument("--max_new_tokens_agg", type=int, default=512)
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable sampling decoding instead of greedy decoding.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=None)

    # output
    parser.add_argument("--log_dir", type=str, default="logs")

    args = parser.parse_args()
    set_seed(args.seed)

    hf_token = os.getenv("HF_TOKEN", None)

    # ---- output jsonl path (Slurm-aligned) ----
    out_base = _get_out_base_name()
    os.makedirs(args.log_dir, exist_ok=True)
    output_path = os.path.join(args.log_dir, f"{out_base}.jsonl")

    gpu_name = _detect_gpu_name()
    # Infer dataset type
    inferred_dataset = infer_dataset_name(args.data_path)
    effective_answer_mode = resolve_answer_mode(args.answer_mode, inferred_dataset)
    is_single_ans = (effective_answer_mode == "single")
    # auto conflict prompt based on dataset filename
    dataset_name = os.path.basename(args.data_path)
    conflict_prompt = ("conflict" in dataset_name.lower())

    _print_meta_block(
        "RUN META (START)",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": inferred_dataset,
            "answer_mode": args.answer_mode,
            "effective_answer_mode": effective_answer_mode,
            "is_single_answer_dataset": is_single_ans,
            "conflict_prompt": conflict_prompt,
            "model_name": args.model_name,
            "num_rounds": args.num_rounds,
            "agent_context": args.agent_context,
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
    # model (no quantization; dtype configurable)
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
        for i in tqdm(range(len(all_data)), desc="Running MADAM-origin (refined)", file=sys.stdout):
            entry = all_data[i]
            documents = entry.get("documents", [])
            if documents and isinstance(documents[0], dict) and "text" in documents[0]:
                docs_text = [d.get("text", "") for d in documents]
            else:
                docs_text = [str(d) for d in documents]

            efficiency = init_efficiency_tracker()
            reset_peak_memory_stats()
            sample_t0 = time.perf_counter()
            rec = multi_agent_debate(
                entry.get("question", ""),
                docs_text,
                generator,
                num_rounds=args.num_rounds,
                agent_context=args.agent_context,
                max_new_tokens_agent=args.max_new_tokens_agent,
                max_new_tokens_agg=args.max_new_tokens_agg,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                conflict_prompt=conflict_prompt,
                dataset_name=inferred_dataset,
                answer_mode=args.answer_mode,
            )
            used_rounds = len([k for k in rec.keys() if re.fullmatch(r"round\d+", k)])
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "avg_rounds": float(used_rounds),
                    "round3_ratio": 1.0 if "round3" in rec else 0.0,
                },
            )

            # Use dataset-specific parsing
            if is_single_ans:
                pred_answer_str = parse_answer_single(rec.get("final_aggregation", ""))
                pred_answers = [pred_answer_str] if pred_answer_str else []
            else:
                pred_answers = parse_answer_multi(rec.get("final_aggregation", ""))

            gold_answers = _coerce_gold_answers(entry)

            # Use dataset-specific scoring
            if is_single_ans:
                em = em_score_single(pred_answer_str if pred_answer_str else "", gold_answers) if gold_answers else None
                precision = recall = f1 = None
                if gold_answers is not None:
                    precision, recall, f1 = prf1_scores_single(pred_answer_str if pred_answer_str else "", gold_answers)
            else:
                em = em_score(pred_answers, gold_answers, inferred_dataset) if gold_answers else None
                precision = recall = f1 = None
                if gold_answers is not None:
                    precision, recall, f1 = prf1_scores(pred_answers, gold_answers, inferred_dataset)

            if em is not None:
                total_em += int(em)
                total_precision += float(precision)
                total_recall += float(recall)
                total_f1 += float(f1)
                counted += 1

            # attach eval + meta for this sample
            rec_out = {
                "index": i,
                "question": entry.get("question", ""),
                "pred_answers": pred_answers,
                "gold_answers": gold_answers,
                "em": em,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "agent_context": args.agent_context,
                "num_rounds": args.num_rounds,
                "model_name": args.model_name,
                "gpu_name": gpu_name,
                "run_prefix": out_base,
                "records": rec,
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
        "RUN META (END)",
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
