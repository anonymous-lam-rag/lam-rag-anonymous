# -*- coding: utf-8 -*-
"""
MAIN-RAG Baseline
(Chang et al., ACL 2025, "MAIN-RAG: Multi-Agent Filtering Retrieval-Augmented Generation")

Adaptation to RAMDocs:
  - Agent-1 Predictor: answer from each document independently
  - Agent-2 Judge: score each Doc-Q-A triplet via log P(Yes) - log P(No)
  - Adaptive judge bar: tau_q = mean(scores) - n * std(scores)
  - Agent-3 Final-Predictor: answer from filtered + descending-sorted documents

This implementation preserves the project's current setting:
  - fixed pre-retrieved documents
  - unified answer parsing / EM / PRF1 evaluation
  - single-answer and multi-answer dataset support
"""

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, set_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    _coerce_gold_answers,
    _detect_gpu_name,
    _get_job_id,
    _get_job_name,
    _print_meta_block,
    clear_device_cache,
    em_score,
    em_score_single,
    finalize_efficiency_tracker,
    get_fewshot_prompt,
    get_primary_device,
    infer_dataset_name,
    init_efficiency_tracker,
    is_conflict_dataset,
    is_single_answer_dataset,
    normalize_answer,
    parse_answer_multi,
    parse_answer_single,
    prf1_scores,
    prf1_scores_single,
    reset_peak_memory_stats,
    resolve_dtype,
    synchronize_device,
    update_efficiency_generation,
)


def _get_out_base_name() -> str:
    return f"{_get_job_id()}-{_get_job_name()}"


def call_llm(
    prompt: str,
    generator,
    *,
    tokenizer=None,
    efficiency_tracker=None,
    max_new_tokens: int = 256,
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


def _format_documents(documents: Sequence[str]) -> str:
    return "\n".join(f"Document {idx + 1}: {doc}" for idx, doc in enumerate(documents))


def predictor_prompt_single(
    query: str,
    document: str,
    *,
    dataset_name: Optional[str] = None,
    conflict_prompt: bool = False,
) -> str:
    if conflict_prompt:
        return f"""You are an expert question answering system.

Please answer using only the provided document.
If the document contains conflicting incompatible answers, respond 'conflict'.
If the document does not provide enough information, respond 'unknown'.

Rules:
- Output MUST be exactly one line containing ONLY ONE of:
  1) conflict
  2) unknown
  3) the single best-supported answer string
- Do NOT output quotes, JSON, lists, or explanations.

Question: {query}

Document 1: {document}

Answer:"""

    fewshot_text = get_fewshot_prompt(dataset_name) if dataset_name else ""
    prefix = f"{fewshot_text}" if fewshot_text else ""
    return f"""You are an expert in question answering.
Please answer the following question based only on the provided document.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{prefix}Document 1: {document}

Question: {query}

The answer is"""


def predictor_prompt_multi(query: str, document: str) -> str:
    return f"""You are an expert in retrieval question answering.
You will be provided a question and one retrieved document.
Please answer the question based only on the document.
If the document supports multiple valid answers, provide all of them.
If the document does not contain enough information, reply 'unknown'.
Please follow the format: "All Correct Answers: []. Explanation: {{}}"

Question: {query}
Document 1: {document}"""


def final_predictor_prompt_single(
    query: str,
    documents: Sequence[str],
    *,
    dataset_name: Optional[str] = None,
    conflict_prompt: bool = False,
) -> str:
    docs_formatted = _format_documents(documents)
    if conflict_prompt:
        return f"""You are an expert question answering system.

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

    fewshot_text = get_fewshot_prompt(dataset_name) if dataset_name else ""
    prefix = f"{fewshot_text}" if fewshot_text else ""
    return f"""You are an expert in question answering.
Please answer the following question based on the provided information.
Please respond with the exact answer only. Do not be verbose or provide extra information.

{prefix}Here are some reference documents:
{docs_formatted}

Question: {query}

The answer is"""


def final_predictor_prompt_multi(query: str, documents: Sequence[str]) -> str:
    docs_formatted = _format_documents(documents)
    return f"""You are an expert in retrieval question answering.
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
All Correct Answers: ["1963", "1956"]. Explanation: Document 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on February 17, 1963, so 1963 is correct. Document 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 is also correct. Document 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect.

Question: {query}
{docs_formatted}"""


def build_judge_messages(query: str, document: str, predictor_response: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a noisy document evaluator. Given a retrieved document, a question, and an answer generated "
                "from that document, judge whether both conditions hold: "
                "(1) the document provides specific information for answering the question; "
                "(2) the answer directly answers the question based on the document. "
                'Answer with "Yes" if both conditions hold, otherwise answer with "No".'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n"
                f"Document: {document}\n"
                f"LLM Answer: {predictor_response}\n\n"
                'Is this document supportive for answering the question with the given answer? Answer only "Yes" or "No".'
            ),
        },
    ]


def _encode_chat_messages(tokenizer, messages: List[Dict[str, str]]):
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        except Exception:
            pass

    prompt = ""
    for msg in messages:
        prompt += f"{msg['role'].upper()}: {msg['content']}\n"
    prompt += "ASSISTANT:"
    return tokenizer(prompt, return_tensors="pt").input_ids


def _candidate_token_ids(tokenizer, variants: Sequence[str]) -> List[int]:
    token_ids: List[int] = []
    for variant in variants:
        pieces = tokenizer.encode(variant, add_special_tokens=False)
        if len(pieces) == 1:
            token_ids.append(pieces[0])
    # Preserve order but drop duplicates
    seen = set()
    unique: List[int] = []
    for token_id in token_ids:
        if token_id not in seen:
            unique.append(token_id)
            seen.add(token_id)
    return unique


def judge_support_score(
    query: str,
    document: str,
    predictor_response: str,
    *,
    model,
    tokenizer,
) -> Dict[str, Any]:
    messages = build_judge_messages(query, document, predictor_response)
    input_ids = _encode_chat_messages(tokenizer, messages)
    model_input_device = next(model.parameters()).device
    input_ids = input_ids.to(model_input_device)
    attention_mask = torch.ones_like(input_ids)

    yes_ids = _candidate_token_ids(tokenizer, ["Yes", " yes", "Yes.", " yes."])
    no_ids = _candidate_token_ids(tokenizer, ["No", " no", "No.", " no."])
    if not yes_ids or not no_ids:
        raise RuntimeError("Failed to resolve single-token Yes/No candidates for MAIN-RAG judge.")

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    step_logits = outputs.scores[0][0]
    step_logprobs = torch.log_softmax(step_logits, dim=-1)
    yes_logprob = max(float(step_logprobs[token_id].item()) for token_id in yes_ids)
    no_logprob = max(float(step_logprobs[token_id].item()) for token_id in no_ids)
    score = yes_logprob - no_logprob

    generated_ids = outputs.sequences[0, input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    decision = "Yes" if score >= 0.0 else "No"

    return {
        "score": score,
        "yes_logprob": yes_logprob,
        "no_logprob": no_logprob,
        "decision": decision,
        "generated_text": generated_text,
    }


def main_rag_pipeline(
    query: str,
    documents: Sequence[str],
    generator,
    *,
    model,
    tokenizer,
    efficiency_tracker=None,
    max_new_tokens_predictor: int = 256,
    max_new_tokens_final: int = 512,
    judge_bar_std_scale: float = 0.0,
    min_keep: int = 1,
    dataset_name: Optional[str] = None,
    conflict_prompt: bool = False,
) -> Dict[str, Any]:
    is_single_ans = is_single_answer_dataset(dataset_name) if dataset_name else False

    predictor_records: List[Dict[str, Any]] = []
    scores: List[float] = []

    for idx, document in enumerate(documents):
        if is_single_ans:
            predictor_prompt = predictor_prompt_single(
                query,
                document,
                dataset_name=dataset_name,
                conflict_prompt=conflict_prompt,
            )
        else:
            predictor_prompt = predictor_prompt_multi(query, document)

        predictor_response = call_llm(
            predictor_prompt,
            generator,
            tokenizer=tokenizer,
            efficiency_tracker=efficiency_tracker,
            max_new_tokens=max_new_tokens_predictor,
        )
        judge_record = judge_support_score(
            query,
            document,
            predictor_response,
            model=model,
            tokenizer=tokenizer,
        )
        score = float(judge_record["score"])
        scores.append(score)
        predictor_records.append(
            {
                "doc_index": idx,
                "document": document,
                "predictor_response": predictor_response,
                "judge": judge_record,
            }
        )

    scores_tensor = torch.tensor(scores, dtype=torch.float32)
    mean_score = float(scores_tensor.mean().item()) if len(scores) else 0.0
    std_score = float(scores_tensor.std(unbiased=False).item()) if len(scores) > 1 else 0.0
    tau_q = mean_score - judge_bar_std_scale * std_score

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept_indices = [idx for idx in ranked_indices if scores[idx] >= tau_q]
    if len(kept_indices) < min_keep:
        kept_indices = ranked_indices[:max(min_keep, 1)]

    filtered_documents = [documents[idx] for idx in kept_indices]

    if is_single_ans:
        final_prompt = final_predictor_prompt_single(
            query,
            filtered_documents,
            dataset_name=dataset_name,
            conflict_prompt=conflict_prompt,
        )
    else:
        final_prompt = final_predictor_prompt_multi(query, filtered_documents)

    final_response = call_llm(
        final_prompt,
        generator,
        tokenizer=tokenizer,
        efficiency_tracker=efficiency_tracker,
        max_new_tokens=max_new_tokens_final,
    )

    if is_single_ans:
        parsed_answer = parse_answer_single(final_response, dataset_name)
        pred_answers = [parsed_answer] if parsed_answer else []
    else:
        pred_answers = parse_answer_multi(final_response, dataset_name)

    return {
        "response": final_response,
        "pred_answers": pred_answers,
        "predictor_records": predictor_records,
        "scores": scores,
        "mean_score": mean_score,
        "std_score": std_score,
        "judge_bar": tau_q,
        "kept_doc_indices": kept_indices,
        "ranked_doc_indices": ranked_indices,
        "num_llm_calls": len(documents) * 2 + 1,
        "num_documents_kept": len(kept_indices),
    }


def main():
    parser = argparse.ArgumentParser(description="MAIN-RAG Baseline - Multi-agent filtering RAG")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens_predictor", type=int, default=256)
    parser.add_argument("--max_new_tokens_final", type=int, default=512)
    parser.add_argument("--judge_bar_std_scale", type=float, default=0.0)
    parser.add_argument("--min_keep", type=int, default=1)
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
    conflict_prompt = is_conflict_dataset(os.path.basename(args.data_path))
    is_single_ans = is_single_answer_dataset(dataset_name)

    _print_meta_block(
        "RUN META (START) - MAIN-RAG Baseline",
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
        },
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line.strip()) for line in f if line.strip()]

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
    model.eval()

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
        for i in tqdm(range(len(all_data)), desc="Running MAIN-RAG Baseline", file=sys.stdout):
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

            result = main_rag_pipeline(
                query,
                docs_text,
                generator,
                model=model,
                tokenizer=tokenizer,
                efficiency_tracker=efficiency,
                max_new_tokens_predictor=args.max_new_tokens_predictor,
                max_new_tokens_final=args.max_new_tokens_final,
                judge_bar_std_scale=args.judge_bar_std_scale,
                min_keep=args.min_keep,
                dataset_name=dataset_name,
                conflict_prompt=conflict_prompt,
            )

            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(docs_text),
                    "num_documents_kept": result["num_documents_kept"],
                    "num_llm_calls": result["num_llm_calls"],
                    "judge_bar": result["judge_bar"],
                    "judge_bar_std_scale": args.judge_bar_std_scale,
                },
            )

            pred_answers = result["pred_answers"]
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
                "method": "main-rag",
                "num_documents": len(docs_text),
                "response": result["response"],
                "predictor_records": result["predictor_records"],
                "scores": result["scores"],
                "mean_score": result["mean_score"],
                "std_score": result["std_score"],
                "judge_bar": result["judge_bar"],
                "kept_doc_indices": result["kept_doc_indices"],
                "ranked_doc_indices": result["ranked_doc_indices"],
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
        "RUN META (END) - MAIN-RAG Baseline",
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
        },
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
