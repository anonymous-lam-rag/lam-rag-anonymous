# -*- coding: utf-8 -*-
"""
MADAM-RAG with DyPRAG-style LoRA-as-message (delta inject/remove)
+ New architecture flags (more explicit than message_transport/agent_context):
    - Agent_receive: what agents receive each round from previous agents' HISTORY
        * text    : history text only (visible in prompt)
        * lora    : history LoRA only (injected; no history text in prompt)
        * combine : history text + history LoRA
    - Final_Agg_receive: what the FINAL aggregator receives from agents' outputs
        * text    : agents' output texts only
        * lora    : LoRA distilled from agents' outputs only (no texts)
        * combine : texts + LoRA
- This file is history-only (no agent_context=aggregator/both/none). Legacy variants are kept in LaM-refine-withagg.py.
+ per-round timing & GPU model logging
+ DEBUG 日志（标注 agents->aggregator / aggregator->agents 的通信路径）
+ 本次运行唯一前缀到输出文件名（避免相同参数的不同运行互相覆盖）
- 移除断点续跑逻辑（每次运行都会完整评测数据集并覆盖输出）
+ 可选“参数知识代理”（param agent）：用模型自身参数生成一篇伪文档作为额外 agent
+ history + DyPRAG 模式下的置信度抑制与增强（现在支持 score=confidence 或 reliability）：
    - 低分 agent 的 LoRA delta 在下一轮被缩放（<1）
    - 高分 agent 的 LoRA delta 在下一轮被放大（>1）
+ 首轮文档 LoRA 注入控制（--first_inject）：
    - 0：首轮只用文档文本，不注入 LoRA
    - 1：首轮仅注入文档 LoRA，不给文档文本（LoRA-only）
    - 2：首轮既注入文档 LoRA，也给文档文本（LoRA+text）
+ 连续映射 / round-aware scaling / 动态活跃 agents / aggregator&cluster 停止判据
+ 新增 scale_mode=no：显式关闭基于分数的缩放（所有 scale=1）
+ 新增 stop_mode=agent_answers_set：基于答案集合稳定性收敛（与 prune_mode 解耦）

【改动：统一 agents 剪枝与 LoRA 缩放】
- 原先 agents 剪枝与 history+DyPRAG(缩放) 分离实现
- 现在统一为 “LoRA 缩放池（lora_pool）”：
    mask_i ∈ {0,1}  : 是否永久屏蔽（剪枝）
    scale_i > 0     : LoRA delta 缩放系数
    weight_i = mask_i * scale_i : 注入权重（用于 LoRA delta 平均）
  - 剪枝：mask=0 的 agent 永久移出 active_indices
  - 缩放：对保留 agent 计算 scale（step/continuous/no）
  - 注入：history->agents 使用上一轮 lora_pool 的 survivor_weights 作为 scales

【改动：final 逻辑简化并对齐 1449】
- 去掉 prev/curr 选项，仅保留 final_mode:
    agg  : 最终输出使用 aggregator 的聚合答案（仅在最后做一次聚合）
    sets : 最终输出使用 agents 的答案集合（去重/过滤 unknown）
- stop_mode 仅基于 agents 的答案收敛/聚类稳定性（本文件不再支持 stop_mode=aggregator）

【兼容：旧表格字段】
- 本文件移除了 --message_transport/--agent_context 两个入参，但会根据
  (agent_receive, final_agg_receive) 生成兼容的 message_transport，并将 agent_context 固定为 history，
  以便 scripts/update_index.py 的旧字段继续可用。

===========================================================
用户需求改动（已实现）：
1) meta 信息不再写单独 jsonl；统一打印到 Slurm out（stdout）中，并用多行缩进/分段显示。
2) answer 等记录的 jsonl 输出从 cache/ 改到 logs/；
   文件名与 #SBATCH -o logs/%x-%j.out 一致（仅后缀改为 .jsonl）。
===========================================================

【新增：dtype / projector_dtype】
- --dtype: 控制主模型权重 dtype（透传给 utils.get_model）
- --projector_dtype: 控制 ParameterTranslator 的 dtype
- 并在 text_to_delta / messages_to_avg_delta 中将 projector 输入 embedding cast 到 projector.dtype，避免混合 dtype 问题

===========================================================
【本次补丁：固化每轮 agent 输出文本到 records，消灭隐式依赖】
- records[roundK]["agent_outputs_text"]      : post_prune 输出文本（与 answers 对齐）
- records[roundK]["agent_outputs_text_all"]  : pre_prune 输出文本（与 answers_all 对齐）
- 所有聚合 / 回溯补聚合 / history 注入 / history_str 构造均优先只读 records
===========================================================
"""

import argparse
import os
import re
import gc
import json
import time
import torch
import string
import math
import sys
import random
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer, set_seed
from utils import (
    get_model, delta_inject, delta_remove, resolve_dtype, normalize_answer,
    em_score, prf1_scores, em_score_single, prf1_scores_single,
    parse_answer_single, parse_answer_multi, is_single_answer_dataset,
    resolve_answer_mode, use_single_answer_branch,
    _split_answer_expl, _clean_answers, _coerce_gold_answers,
    clear_device_cache, synchronize_device, get_primary_device_name,
    init_efficiency_tracker, update_efficiency_generation,
    update_efficiency_phase, finalize_efficiency_tracker,
    reset_peak_memory_stats,
)
from projector import ParameterTranslator
from peft import LoraConfig, get_peft_model
from collections import Counter


def _get_job_id() -> str:
    """
    只用 job id 作为文件名标识。
    若不在 slurm 环境，则退化为时间戳+pid，保证不为空。
    """
    job = os.getenv("SLURM_JOB_ID") or os.getenv("JOB_ID")
    if job:
        return str(job)
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


def _sanitize_filename_component(s: str) -> str:
    if s is None:
        return "job"
    s = str(s).strip()
    if not s:
        return "job"
    s = s.replace(os.sep, "_").replace("/", "_").replace("\\", "_").replace(" ", "_")
    s = re.sub(r"[^0-9A-Za-z._\-]+", "_", s)
    return s or "job"


def _get_job_name() -> str:
    """
    Slurm: %x -> SLURM_JOB_NAME
    fallback: JOB_NAME or script basename
    """
    name = os.getenv("SLURM_JOB_NAME") or os.getenv("JOB_NAME")
    if not name:
        try:
            name = os.path.splitext(os.path.basename(__file__))[0]
        except Exception:
            name = "job"
    return _sanitize_filename_component(name)


def _get_out_base_name() -> str:
    """
    与 #SBATCH -o logs/%j-%x.out 对齐的 base 名称：<job_id>-<job_name>
    """
    return f"{_get_job_id()}-{_get_job_name()}"


def _legacy_message_transport(agent_receive: str, final_agg_receive: str) -> str:
    """
    Backward-compat mapping for old experiment tables/filters.
    """
    ar = str(agent_receive)
    fr = str(final_agg_receive)
    if (ar, fr) == ("text", "text"):
        return "text"
    if (ar, fr) == ("lora", "text"):
        return "dyprag"
    if (ar, fr) == ("combine", "text"):
        return "dyprag-combine"
    if (ar, fr) == ("lora", "lora"):
        return "full-dyprag"
    if (ar, fr) == ("combine", "combine"):
        return "full-dyprag-combine"
    return f"ARecv-{ar}_FARecv-{fr}"


def _print_meta_block(title: str, kv: Dict[str, Any], *, width: int = 88):
    sep = "=" * width
    print("\n" + sep)
    print(title)
    print("-" * width)
    for k, v in kv.items():
        if isinstance(v, (dict, list)):
            dumped = json.dumps(v, ensure_ascii=False, indent=2)
            print(f"{k}:")
            for line in dumped.splitlines():
                print(f"  {line}")
        else:
            print(f"{k}: {v}")
    print(sep + "\n", flush=True)


# -----------------------------
# LoRA 高层注入辅助
# -----------------------------
LAYER_ID_RE = re.compile(r"\.layers\.(\d+)\.")


def keep_top_layer_deltas(deltas, num_layers: int, keep_last_k: int):
    if deltas is None:
        return None
    if num_layers is None:
        return deltas
    if keep_last_k <= 0 or keep_last_k >= num_layers:
        return deltas

    threshold = num_layers - keep_last_k
    new_deltas = {}
    for key, value in deltas.items():
        m = LAYER_ID_RE.search(key)
        if m:
            layer_id = int(m.group(1))
            if layer_id >= threshold:
                new_deltas[key] = value
            else:
                continue
        else:
            new_deltas[key] = value
    return new_deltas


# -----------------------------
# Simple timestamp logger
# -----------------------------
def _ts():
    return time.strftime("[%Y-%m-%d %H:%M:%S]")


def _log(debug_on: bool, *parts):
    if debug_on:
        print(_ts(), *parts, flush=True)


def _peft_wrap(model, args):
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=['down_proj', 'gate_proj', 'up_proj'],
        inference_mode=True,
        r=args.lora_rank,
        lora_alpha=32,
        lora_dropout=0.0,
    )
    wrapped = get_peft_model(model, peft_cfg)
    wrapped.eval()
    return wrapped


def _detect_gpu_name() -> str:
    return get_primary_device_name()


# -----------------------------
# Text utilities & evaluation
# -----------------------------
# Note: normalize_answer, em_score, _token_f1, prf1_scores are now imported from utils.py


# Note: _split_answer_expl and _clean_answers are now imported from utils.py


# Note: parse_aggregator_answers, em_score, _token_f1, prf1_scores are now imported from utils.py
# Use parse_answer_single() for single-answer datasets and parse_answer_multi() for multi-answer datasets


def parse_aggregator_answers(agg_text: str, dataset_name: str = None, answer_mode: str = "auto"):
    """
    Wrapper function for backward compatibility.
    Routes to appropriate parser based on dataset type.

    For single-answer datasets: returns list with single answer
    For multi-answer datasets: returns list of answers
    """
    is_single_ans = use_single_answer_branch(dataset_name=dataset_name, answer_mode=answer_mode)

    if is_single_ans:
        # Single-answer dataset: parse and return as list
        answer = parse_answer_single(agg_text, dataset_name)
        return [answer] if answer else []
    else:
        # Multi-answer dataset: parse and return list
        return parse_answer_multi(agg_text, dataset_name)


def answers_to_answer_set(answers: List[str]) -> List[str]:
    cleaned = []
    for a in (answers or []):
        if a is None:
            continue
        s = str(a).strip()
        if s:
            cleaned.append(s)

    if not cleaned:
        return ["unknown"]

    def _is_unknown(x: str) -> bool:
        nx = normalize_answer(x)
        return nx in {"unknown", "i dont know", "i dontknow", "dont know", "dontknow", "n/a", "na"}

    has_non_unknown = any(not _is_unknown(x) for x in cleaned)

    seen = set()
    out = []
    for x in cleaned:
        if has_non_unknown and _is_unknown(x):
            continue
        nx = normalize_answer(x)
        if not nx:
            continue
        if nx not in seen:
            seen.add(nx)
            out.append(x)

    return out if out else ["unknown"]


def format_final_aggregation_from_set(answer_list: List[str]) -> str:
    return json.dumps({"answers": answer_list}, ensure_ascii=False)


def _is_unknown_answer(x: str) -> bool:
    nx = normalize_answer(x or "")
    return nx in {"unknown", "i dont know", "i dontknow", "dont know", "dontknow", "n/a", "na"}


class SemanticSupportScorer:
    """Lightweight local embedding scorer for answer-document support."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        threshold: float = 0.55,
        max_sentences: int = 24,
        max_length: int = 256,
        pooling: str = "mean",
        query_instruction: str = "",
        query_format: str = "answer",
        score_mode: str = "mapped",
    ):
        self.model_path = str(model_path)
        self.device = torch.device(device)
        self.threshold = float(threshold)
        self.max_sentences = int(max_sentences)
        self.max_length = int(max_length)
        if pooling not in {"mean", "cls"}:
            raise ValueError(f"semantic pooling must be 'mean' or 'cls', got {pooling}")
        if score_mode not in {"mapped", "raw", "binary"}:
            raise ValueError(
                "semantic support score mode must be one of 'mapped', 'raw', 'binary', "
                f"got {score_mode}"
            )
        if query_format not in {"answer", "question_answer"}:
            raise ValueError(
                "semantic support query format must be 'answer' or 'question_answer', "
                f"got {query_format}"
            )
        self.pooling = pooling
        self.query_instruction = str(query_instruction or "")
        self.query_format = query_format
        self.score_mode = score_mode
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device)
        self.model.eval()
        self._cache: Dict[Tuple[str, str], torch.Tensor] = {}

    @staticmethod
    def split_sentences(text: str, max_sentences: int) -> List[str]:
        parts = re.split(r"(?<=[.!?。！？])\s+|\n+", text or "")
        out = [p.strip() for p in parts if p and p.strip()]
        if not out and text:
            out = [str(text).strip()]
        return out[:max(1, int(max_sentences))]

    def _format_text(self, text: str, role: str) -> str:
        text = str(text or "").strip()
        if role == "query" and self.query_instruction:
            return self.query_instruction + text
        return text

    def encode_many(self, texts: List[str], *, role: str = "passage") -> torch.Tensor:
        normalized = [str(text or "").strip() for text in texts]
        results: List[Optional[torch.Tensor]] = [None] * len(normalized)
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        for idx, text in enumerate(normalized):
            formatted = self._format_text(text, role)
            key = (role, formatted)
            cached = self._cache.get(key)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(formatted)

        if missing_texts:
            inputs = self.tokenizer(
                missing_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self.model(**inputs)
                hidden = out.last_hidden_state
                if self.pooling == "cls":
                    emb = hidden[:, 0]
                else:
                    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1).detach().cpu()
            for local_idx, original_idx in enumerate(missing_indices):
                formatted = missing_texts[local_idx]
                item = emb[local_idx]
                if len(self._cache) > 20000:
                    self._cache.clear()
                self._cache[(role, formatted)] = item
                results[original_idx] = item

        return torch.stack([item for item in results if item is not None], dim=0)

    def encode(self, text: str, *, role: str = "passage") -> torch.Tensor:
        return self.encode_many([text], role=role)[0]

    def map_similarity(self, similarity: float) -> float:
        if self.score_mode == "raw":
            return float(max(0.0, min(1.0, similarity)))
        if self.score_mode == "binary":
            return 1.0 if similarity >= self.threshold else 0.0
        # Default: preserve the original threshold-to-zero mapping.
        if self.threshold >= 1.0:
            return 1.0 if similarity >= self.threshold else 0.0
        return float(max(0.0, min(1.0, (similarity - self.threshold) / (1.0 - self.threshold))))

    def build_query_text(self, answer: str, question: Optional[str] = None) -> str:
        answer = str(answer or "").strip()
        question = str(question or "").strip()
        if self.query_format == "question_answer" and question:
            return f"Question: {question}\nAnswer: {answer}"
        return answer

    def score(self, answer: str, document: str, *, question: Optional[str] = None) -> float:
        answer = str(answer or "").strip()
        if not answer or not document:
            return 0.0
        sentences = self.split_sentences(document, self.max_sentences)
        if not sentences:
            return 0.0
        answer_emb = self.encode(self.build_query_text(answer, question), role="query")
        sent_embs = self.encode_many(sentences, role="passage")
        scores = torch.matmul(sent_embs, answer_emb)
        best = float(scores.max().item())
        return self.map_similarity(best)


def compute_support_score(
    answer: str,
    document: str,
    support_mode: str = "substring",
    semantic_scorer: Optional[SemanticSupportScorer] = None,
    question: Optional[str] = None,
) -> float:
    if support_mode == "none":
        return 1.0
    if _is_unknown_answer(answer):
        return 0.0

    a = normalize_answer(answer)
    d = normalize_answer(document)
    if not a or not d:
        return 0.0
    substring_support = 1.0 if a in d else 0.0
    if support_mode == "substring":
        return substring_support
    if support_mode in {"embedding", "hybrid"}:
        semantic_support = 0.0
        if semantic_scorer is not None:
            semantic_support = semantic_scorer.score(answer, document, question=question)
        if support_mode == "embedding":
            return float(semantic_support)
        return float(max(substring_support, semantic_support))
    raise ValueError(f"Unsupported support_mode: {support_mode}")


def compute_reliability(conf: float, support: float, beta: float = 0.7) -> float:
    beta = float(max(0.0, min(1.0, beta)))
    return float(conf) * ((1.0 - beta) + beta * float(support))


# -----------------------------
# LLM calling helpers
# -----------------------------
def _to_gen_cfg_dict(generation_config):
    if generation_config is None:
        return {}
    if isinstance(generation_config, dict):
        return dict(generation_config)
    if hasattr(generation_config, "to_dict"):
        return generation_config.to_dict()
    return {}


def _build_token_char_spans(gen_ids, tokenizer):
    pieces = []
    spans = []
    pos = 0
    for tid in gen_ids:
        piece = tokenizer.decode(
            [int(tid)],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        pieces.append(piece)
        spans.append((pos, pos + len(piece)))
        pos += len(piece)
    text = "".join(pieces)
    return text, spans


def _select_answer_token_indices(gen_ids, tokenizer) -> List[int]:
    if gen_ids is None or len(gen_ids) == 0:
        return []

    text, spans = _build_token_char_spans(gen_ids, tokenizer)
    low = text.lower()

    a = low.find("answer")
    if a < 0:
        return list(range(len(gen_ids)))

    a2 = low.find("answer:")
    if a2 >= 0:
        start = a2 + len("answer:")
    else:
        start = a + len("answer")

    while start < len(text) and text[start].isspace():
        start += 1

    e = low.find("explanation")
    if e < 0:
        e = len(text)

    if e <= start:
        return list(range(len(gen_ids)))

    picked = []
    for i, (s, t) in enumerate(spans):
        if t <= start:
            continue
        if s >= e:
            break
        picked.append(i)

    return picked if picked else list(range(len(gen_ids)))


def call_llm_chat(
    messages,
    model,
    tokenizer,
    generation_config,
    max_new_tokens: int = 512,
    return_confidence: bool = False,
    confidence_scope: str = "all",  # "all" | "answer"
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    efficiency_tracker=None,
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
        gen_cfg["temperature"] = float(temperature) if temperature is not None else 0.7
        if top_p is not None:
            gen_cfg["top_p"] = float(top_p)
        if top_k is not None:
            gen_cfg["top_k"] = int(top_k)
    else:
        gen_cfg.update(dict(temperature=None, top_p=None, top_k=None))
    if return_confidence:
        gen_cfg["output_scores"] = True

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

    if not return_confidence:
        return text

    scores = getattr(out, "scores", None)
    if scores is None or len(scores) == 0 or len(gen_ids) == 0:
        return text, 0.0

    token_logprobs = []
    for step_idx, step_scores in enumerate(scores):
        log_probs = step_scores.log_softmax(dim=-1)
        token_id = gen_ids[step_idx]
        token_logprobs.append(log_probs[0, token_id])

    if not token_logprobs:
        return text, 0.0

    if confidence_scope == "answer":
        idxs = _select_answer_token_indices(gen_ids, tokenizer)
    else:
        idxs = list(range(len(gen_ids)))

    idxs = [i for i in idxs if 0 <= i < len(token_logprobs)]
    if not idxs:
        idxs = list(range(len(token_logprobs)))

    mean_logprob = torch.stack([token_logprobs[i] for i in idxs]).mean().item()
    confidence = float(torch.exp(torch.tensor(mean_logprob)).item())
    return text, confidence


# -----------------------------
# Prompts
# -----------------------------
def agent_response(
    query: str,
    document: str,
    model,
    tokenizer,
    generation_config,
    history: str = "",
    agg_summary: str = "",
    injected: bool = False,
    return_confidence: bool = False,
    confidence_scope: str = "all",
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    max_new_tokens: int = 128,
    dataset_name: str = None,
    answer_mode: str = "auto",
    efficiency_tracker=None,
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

    inject_hint = ""
    if injected:
        inject_hint = (
            "\nNote: Some information (e.g., from previous rounds or documents) has been "
            "integrated into your internal state for THIS question via an internal compressed "
            "parameter channel. You should use this internal signal together with any visible "
            "context when answering, but do NOT assume specific details that are not supported "
            "by either the internal signal, the visible context, or the question itself.\n"
        )

    if agg_summary and history:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

Aggregator summary from the previous round:
{agg_summary}

Additionally, here are other agents' previous responses as context:
{history}
{inject_hint}
Please reconsider your answer accordingly. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    elif agg_summary:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

The following is the aggregator-generated summary from the previous round:
{agg_summary}
{inject_hint}
Please reconsider your answer accordingly. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    elif history:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}

The following responses are from other agents as additional information.
{history}
{inject_hint}
Answer the question based on the document and other agents' response. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""
    else:
        prompt = f"""You are an agent reading a document to answer a question.

{fewshot_text}Question: {query}
Document: {document}
{inject_hint}
Answer the question based only on this document (and any internal signal that may have been integrated into your parameters for this question). Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.'"""

    messages = [{"role": "user", "content": prompt}]
    return call_llm_chat(
        messages,
        model,
        tokenizer,
        generation_config,
        return_confidence=return_confidence,
        confidence_scope=confidence_scope,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        efficiency_tracker=efficiency_tracker,
    )


def aggregate_responses(
    query: str,
    responses: List[str],
    model,
    tokenizer,
    generation_config,
    joined_text: str | None = None,
    injected: bool = False,
    conflict_prompt: bool = False,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    dataset_name: str = None,
    answer_mode: str = "auto",
    efficiency_tracker=None,
):
    if joined_text is None:
        joined = "\n".join([f"Agent {i+1}: {r}" for i, r in enumerate(responses)])
        body = f"Agent responses:\n{joined}\n"
    elif joined_text == "":
        if injected:
            body = (
                "The other agents' responses have been integrated into your internal state "
                "for THIS question via an internal compressed parameter channel. "
                "You cannot see their raw texts, but you should treat this internal signal as "
                "additional, question-specific knowledge distilled from their answers. "
                "Do NOT assume any specific content that is not supported by this internal signal "
                "or by the question itself. \n"
              
            )
        else:
            body = "Agent responses are not explicitly visible in text for this question.\n"
    else:
        if injected:
            body = (
                f"Agent responses:\n{joined_text}\n\n"
                "In addition, a compressed representation of these responses has been integrated "
                "into your internal state via an internal parameter channel. "
                "Use both the explicit texts and this internal signal when deciding which answers "
                "are correct, but do NOT hallucinate details not supported by either.\n"
            )
        else:
            body = f"Agent responses:\n{joined_text}\n"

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

{body}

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
{body}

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
{body}
"""
    messages = [{"role": "user", "content": prompt}]
    return call_llm_chat(
        messages,
        model,
        tokenizer,
        generation_config,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        efficiency_tracker=efficiency_tracker,
    )


# -----------------------------
# Param-knowledge agent
# -----------------------------
def build_param_knowledge_document(
    question: str,
    model,
    tokenizer,
    generation_config,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    efficiency_tracker=None,
) -> str:
    prompt = (
        "Generate a document that provides accurate and relevant information to answer the given question. "
        "If the information is unclear or uncertain, explicitly state 'I don't know' to avoid any hallucinations.\n\n"
        f"Question: {question}\n"
        "Document:"
    )
    messages = [{"role": "user", "content": prompt}]
    return call_llm_chat(
        messages,
        model,
        tokenizer,
        generation_config,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        efficiency_tracker=efficiency_tracker,
    )


# -----------------------------
# DyPRAG projector & delta messages
# -----------------------------
def build_projector(
    model,
    projector_path: str,
    inference_epoch: int,
    lora_rank: int,
    projector_p: int,
    projector_dtype: torch.dtype = torch.float32,
) -> ParameterTranslator:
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


def messages_to_avg_delta(
    msg_list,
    model,
    tokenizer,
    projector,
    max_len: int = 1500,
    scales: List[float] | None = None,
    zero_delta: bool = False,
):
    dev = next(model.parameters()).device
    all_deltas = []

    if scales is not None and len(scales) != len(msg_list):
        raise ValueError(f"len(scales)={len(scales)} must equal len(msg_list)={len(msg_list)}")

    for idx, msg in enumerate(msg_list):
        tokens = tokenizer(msg, padding=True, truncation=True, return_tensors="pt", max_length=max_len)
        tokens = {k: v.to(dev) for k, v in tokens.items()}
        with torch.no_grad():
            out = model(tokens["input_ids"], attention_mask=tokens.get("attention_mask", None), output_hidden_states=True)
            input_embeds = out.hidden_states[-1][:, -1, :]
            if hasattr(projector, "dtype") and projector.dtype is not None:
                input_embeds = input_embeds.to(dtype=projector.dtype)
            outputs = projector(input_embeds)

        if scales is not None:
            s = float(scales[idx])
            if s != 1.0:
                for k in outputs.keys():
                    outputs[k] = outputs[k] * s
        if zero_delta:
            for k in outputs.keys():
                outputs[k] = torch.zeros_like(outputs[k])

        all_deltas.append(outputs)

    common_keys = set(all_deltas[0].keys())
    for d in all_deltas[1:]:
        common_keys &= set(d.keys())
    merged = {k: torch.stack([d[k] for d in all_deltas], dim=0).mean(dim=0) for k in common_keys}
    return merged


def _delta_control_messages(
    msg_list: List[str],
    mode: str,
    *,
    query: str,
    seed: int,
    round_index: int,
    direction: str,
    sample_index: int | None = None,
    cross_sample_messages: List[str] | None = None,
) -> tuple[List[str], Dict[str, Any], bool]:
    """Prepare message text for LoRA control experiments.

    The controls perturb only the LoRA message channel. Visible text prompts and
    reliability/pruning decisions stay unchanged.
    """
    mode = str(mode or "none")
    n = len(msg_list)
    meta: Dict[str, Any] = {
        "mode": mode,
        "direction": direction,
        "round_index": int(round_index),
        "sample_index": sample_index,
        "n_msgs": n,
        "applied": False,
    }
    if mode == "none":
        return list(msg_list), meta, False
    if mode == "zero":
        meta["applied"] = True
        return list(msg_list), meta, True

    rng_key = f"{seed}|{sample_index}|{round_index}|{direction}|{query}"
    rng = random.Random(rng_key)

    if mode == "shuffle_agent":
        order = list(range(n))
        if n > 1:
            rng.shuffle(order)
            if order == list(range(n)):
                order = order[1:] + order[:1]
        meta["order"] = order
        meta["applied"] = True
        return [msg_list[i] for i in order], meta, False

    if mode == "shuffle_question":
        if cross_sample_messages:
            source = list(cross_sample_messages)
            if not source:
                source = list(msg_list)
            out = [source[i % len(source)] for i in range(n)]
            meta["source"] = "cross_sample"
        else:
            out = list(msg_list)
            meta["source"] = "fallback_self_first_sample"
        meta["applied"] = True
        return out, meta, False

    if mode == "random":
        random_texts = [
            (
                "Random LoRA control message. "
                f"seed={seed}; sample={sample_index}; round={round_index}; "
                f"direction={direction}; message={i}; nonce={rng.getrandbits(64):016x}."
            )
            for i in range(n)
        ]
        meta["applied"] = True
        return random_texts, meta, False

    raise ValueError(
        "delta_control_mode must be one of 'none', 'random', "
        "'shuffle_question', 'shuffle_agent', or 'zero'"
    )


# -----------------------------
# Confidence-based scaling helpers
# -----------------------------
def _compute_conf_scales(
    confidences: List[float],
    low_conf_ratio: float,
    low_conf_scale: float,
    high_conf_ratio: float,
    high_conf_scale: float,
) -> List[float]:
    n = len(confidences)
    if n == 0:
        return []

    low_r = max(0.0, min(float(low_conf_ratio), 1.0))
    high_r = max(0.0, min(float(high_conf_ratio), 1.0))
    low_s = float(low_conf_scale)
    high_s = float(high_conf_scale)

    scales = [1.0] * n
    if (low_r <= 0.0 or low_s >= 1.0) and (high_r <= 0.0 or high_s <= 1.0):
        return scales

    indices = list(range(n))
    indices.sort(key=lambda i: confidences[i])

    low_k = int(n * low_r)
    low_idx_set = set(indices[:low_k]) if (low_k > 0 and low_s < 1.0) else set()

    high_k = int(n * high_r)
    high_idx_set = set(indices[-high_k:]) if (high_k > 0 and high_s > 1.0) else set()

    for i in range(n):
        s = 1.0
        if i in low_idx_set:
            s *= low_s
        if i in high_idx_set:
            s *= high_s
        scales[i] = s

    return scales


def _compute_conf_scales_continuous(
    confidences: List[float],
    s_min: float,
    s_max: float,
    temperature: float,
) -> List[float]:
    n = len(confidences)
    if n == 0:
        return []
    s_min = max(float(s_min), 1e-4)
    s_max = max(float(s_max), s_min)

    c_min = min(confidences)
    c_max = max(confidences)
    if c_max <= c_min:
        return [1.0] * n

    temp = float(temperature)
    scales = []
    for c in confidences:
        x = (c - c_min) / (c_max - c_min)
        t = 1.0 / (1.0 + math.exp(-temp * (x - 0.5)))
        s = s_min + (s_max - s_min) * t
        scales.append(float(s))
    return scales


def _compute_conf_scales_mad_continuous(
    confidences: List[float],
    s_min: float,
    s_max: float,
    mad_temperature: float,
    mad_eps_scale: float = 1e-6,
    mad_eps_den: float = 1e-6,
) -> List[float]:
    """
    MAD-based robust normalization for continuous scaling.

    Formula:
        z_i = (c_i - median) / (MAD + eps)
        t_i = σ(z_i / τ)
        s_i = s_min + (s_max - s_min) * t_i

    Args:
        confidences: List of confidence scores
        s_min: Minimum scale value
        s_max: Maximum scale value
        mad_temperature: Temperature τ for sigmoid (smaller = steeper)
        mad_eps_scale: Degeneracy threshold: if MAD <= mad_eps_scale, disable scaling (all 1.0).
        mad_eps_den: Denominator epsilon: z = (c - median) / (MAD + mad_eps_den).

    Returns:
        List of scale values
    """
    n = len(confidences)
    if n == 0:
        return []

    s_min = max(float(s_min), 1e-4)
    s_max = max(float(s_max), s_min)

    import statistics

    vals = [float(x) for x in confidences]
    med = statistics.median(vals)
    abs_dev = [abs(x - med) for x in vals]
    mad = statistics.median(abs_dev)

    eps_scale = float(mad_eps_scale)
    eps_den = float(mad_eps_den)
    if eps_scale < 0 or eps_den < 0:
        raise ValueError(
            f"mad_eps_scale/mad_eps_den must be >= 0, got mad_eps_scale={mad_eps_scale}, mad_eps_den={mad_eps_den}"
        )

    # If MAD is too small, all values are nearly identical -> return all 1.0 (no scaling)
    if mad <= eps_scale:
        return [1.0] * n

    tau = float(mad_temperature)
    if tau <= 0:
        raise ValueError(f"mad_temperature must be > 0, got {mad_temperature}")
    scales = []
    for c in vals:
        # Robust z-score: how many MADs away from median
        z = (c - med) / (mad + eps_den)
        # Stable sigmoid with temperature control.
        # Use tanh-form to avoid math.exp overflow when |z/tau| is huge.
        x = z / tau
        t = 0.5 * (math.tanh(0.5 * x) + 1.0)
        s = s_min + (s_max - s_min) * t
        scales.append(float(s))
    return scales


def _compute_lora_pool(
    confidences: List[float],
    *,
    enable_prune: bool,
    prune_mode: str,          # "no" | "frac" | "mad"
    mad_lambda: float,
    mad_eps_prune: float,
    prune_frac: float,
    prune_min: int,
    enable_scale: bool,
    scale_mode: str,          # "no" | "step" | "continuous" | "mad-continuous"
    mad_eps_scale: float,
    mad_eps_den: float,
    t_round: int,
    num_rounds: int,
    low_conf_ratio: float,
    low_conf_scale: float,
    high_conf_ratio: float,
    high_conf_scale: float,
    round_aware_scaling: bool,
    continuous_s_min: float,
    continuous_s_max: float,
    continuous_temperature: float,
    mad_temperature: float = 1.0,  # temperature for mad-continuous scaling
    scale_mad_gate_tau: float = 0.0,
) -> Dict[str, Any]:
    n = len(confidences)
    if n == 0:
        return {"mask": [], "scale": [], "weight": [], "keep_pos": []}

    # ---- 1) mask / prune ----
    mask = [1] * n
    if enable_prune and prune_mode != "no":
        if prune_mode == "frac":
            frac = max(0.0, min(float(prune_frac), 1.0))
            k = int(n * frac)
            k = max(int(prune_min), k)
            k = max(1, min(n, k))

            sorted_pos = sorted(range(n), key=lambda i: confidences[i], reverse=True)
            keep = set(sorted_pos[:k])
            mask = [1 if i in keep else 0 for i in range(n)]
        else:  # mad
            import statistics
            vals = [float(x) for x in confidences]
            med = statistics.median(vals)
            abs_dev = [abs(x - med) for x in vals]
            mad = statistics.median(abs_dev)

            if mad <= float(mad_eps_prune):
                keep_pos = list(range(n))
            else:
                thr = med - float(mad_lambda) * mad
                keep_pos = [i for i, x in enumerate(vals) if x >= thr]

            min_keep = max(1, int(prune_min))
            if len(keep_pos) < min_keep:
                top = sorted(range(n), key=lambda i: vals[i], reverse=True)[:min_keep]
                keep_pos = top

            keep = set(keep_pos)
            mask = [1 if i in keep else 0 for i in range(n)]

    keep_pos = [i for i, m in enumerate(mask) if m == 1]
    if not keep_pos:
        best = max(range(n), key=lambda i: confidences[i])
        mask[best] = 1
        keep_pos = [best]

    # ---- 2) scale ----
    scale = [1.0] * n
    scale_gate_applied = False
    scale_gate_mad = None
    if enable_scale and scale_mode != "no":
        kept_conf = [confidences[i] for i in keep_pos]
        gate_tau = float(scale_mad_gate_tau)
        if gate_tau < 0:
            raise ValueError(f"scale_mad_gate_tau must be >= 0, got {scale_mad_gate_tau}")

        kept_scales = None
        if gate_tau > 0:
            import statistics

            kept_vals = [float(x) for x in kept_conf]
            kept_med = statistics.median(kept_vals)
            kept_abs_dev = [abs(x - kept_med) for x in kept_vals]
            scale_gate_mad = float(statistics.median(kept_abs_dev))
            if scale_gate_mad <= gate_tau:
                scale_gate_applied = True
                kept_scales = [1.0] * len(keep_pos)

        if kept_scales is None:
            if scale_mode == "continuous":
                if round_aware_scaling and num_rounds > 1:
                    progress = float(t_round) / float(num_rounds - 1)
                    progress = max(0.0, min(1.0, progress))
                    s_min_eff = 1.0 - progress * (1.0 - float(continuous_s_min))
                    s_max_eff = 1.0 + progress * (float(continuous_s_max) - 1.0)
                else:
                    s_min_eff = continuous_s_min
                    s_max_eff = continuous_s_max

                kept_scales = _compute_conf_scales_continuous(
                    kept_conf, s_min_eff, s_max_eff, continuous_temperature
                )
            elif scale_mode == "mad-continuous":
                if round_aware_scaling and num_rounds > 1:
                    progress = float(t_round) / float(num_rounds - 1)
                    progress = max(0.0, min(1.0, progress))
                    s_min_eff = 1.0 - progress * (1.0 - float(continuous_s_min))
                    s_max_eff = 1.0 + progress * (float(continuous_s_max) - 1.0)
                else:
                    s_min_eff = continuous_s_min
                    s_max_eff = continuous_s_max

                kept_scales = _compute_conf_scales_mad_continuous(
                    kept_conf,
                    s_min_eff,
                    s_max_eff,
                    mad_temperature,
                    mad_eps_scale=mad_eps_scale,
                    mad_eps_den=mad_eps_den,
                )
            else:  # step
                eff_low = low_conf_scale
                eff_high = high_conf_scale
                if round_aware_scaling and num_rounds > 1:
                    progress = float(t_round) / float(num_rounds - 1)
                    progress = max(0.0, min(1.0, progress))
                    eff_low = 1.0 - progress * (1.0 - float(low_conf_scale))
                    eff_high = 1.0 + progress * (float(high_conf_scale) - 1.0)

                kept_scales = _compute_conf_scales(
                    kept_conf,
                    low_conf_ratio,
                    eff_low,
                    high_conf_ratio,
                    eff_high,
                )

        for local_j, global_i in enumerate(keep_pos):
            scale[global_i] = float(kept_scales[local_j])

    # ---- 3) weight ----
    weight = [float(mask[i]) * float(scale[i]) for i in range(n)]
    return {
        "mask": mask,
        "scale": scale,
        "weight": weight,
        "keep_pos": keep_pos,
        "scale_gate_applied": scale_gate_applied,
        "scale_gate_mad": scale_gate_mad,
        "scale_mad_gate_tau": float(scale_mad_gate_tau),
    }


# answer cluster helpers (for cluster-based stopping)
def _build_answer_clusters(answers: List[str]) -> Dict[str, int]:
    clusters: Dict[str, int] = {}
    for a in answers:
        key = normalize_answer(a)
        if not key:
            continue
        clusters[key] = clusters.get(key, 0) + 1
    return clusters


def _build_answer_clusters_with_members(
    answers: List[str],
    supports: List[float],
    scores: List[float],
    reliabilities: List[float],
    agent_outputs: List[str],
    agent_indices: List[int],
    member_weights: List[float] | None = None,
) -> List[Dict[str, Any]]:
    n = len(answers)
    if not (
        len(supports) == len(scores) == len(reliabilities) == len(agent_outputs) == len(agent_indices) == n
    ):
        raise ValueError("cluster member inputs must have the same length")
    if member_weights is not None and len(member_weights) != n:
        raise ValueError("member_weights must have the same length as answers")

    clusters: Dict[str, Dict[str, Any]] = {}
    for pos, answer in enumerate(answers):
        key = normalize_answer(answer)
        if not key:
            continue

        info = clusters.setdefault(
            key,
            {
                "cluster_key": key,
                "member_positions": [],
                "member_agent_indices": [],
                "member_outputs": [],
                "member_supports": [],
                "member_reliabilities": [],
                "member_scores": [],
                "member_weights": [],
            },
        )
        info["member_positions"].append(pos)
        info["member_agent_indices"].append(int(agent_indices[pos]))
        info["member_outputs"].append(agent_outputs[pos])
        info["member_supports"].append(float(supports[pos]))
        info["member_reliabilities"].append(float(reliabilities[pos]))
        info["member_scores"].append(float(scores[pos]))
        info["member_weights"].append(
            float(member_weights[pos]) if member_weights is not None else 1.0
        )

    cluster_list: List[Dict[str, Any]] = []
    for _, info in clusters.items():
        member_positions = list(info["member_positions"])
        rep_local = max(
            range(len(member_positions)),
            key=lambda j: (
                float(info["member_supports"][j]),
                float(info["member_reliabilities"][j]),
                float(info["member_scores"][j]),
                -int(info["member_positions"][j]),
            ),
        )
        rep_pos = int(info["member_positions"][rep_local])
        info["cluster_size"] = len(member_positions)
        info["cluster_support_max"] = float(max(info["member_supports"]))
        info["cluster_support_mean"] = float(sum(info["member_supports"]) / len(info["member_supports"]))
        info["cluster_reliability_mean"] = float(
            sum(info["member_reliabilities"]) / len(info["member_reliabilities"])
        )
        info["cluster_score_mean"] = float(sum(info["member_scores"]) / len(info["member_scores"]))
        info["cluster_weight_mean"] = float(sum(info["member_weights"]) / len(info["member_weights"]))
        info["representative_pos"] = rep_pos
        info["representative_agent_index"] = int(info["member_agent_indices"][rep_local])
        info["representative_output"] = info["member_outputs"][rep_local]
        cluster_list.append(info)

    cluster_list.sort(
        key=lambda x: (
            float(x["cluster_support_max"]),
            float(x["cluster_reliability_mean"]),
            float(x["cluster_score_mean"]),
            int(x["cluster_size"]),
        ),
        reverse=True,
    )
    return cluster_list


def _select_supported_clusters(
    clusters: List[Dict[str, Any]],
    *,
    support_threshold: float,
    min_supported_clusters: int,
    min_cluster_size: int,
) -> Dict[str, Any]:
    support_threshold = float(support_threshold)
    min_supported_clusters = max(1, int(min_supported_clusters))
    min_cluster_size = max(1, int(min_cluster_size))

    supported = [
        cluster
        for cluster in clusters
        if float(cluster.get("cluster_support_max", 0.0)) >= support_threshold
        and int(cluster.get("cluster_size", 0)) >= min_cluster_size
    ]
    supported.sort(
        key=lambda x: (
            float(x["cluster_support_max"]),
            float(x["cluster_reliability_mean"]),
            float(x["cluster_score_mean"]),
            int(x["cluster_size"]),
        ),
        reverse=True,
    )

    return {
        "supported_clusters": supported,
        "supported_cluster_keys": [c["cluster_key"] for c in supported],
        "applied": len(supported) >= min_supported_clusters,
        "reason": (
            "ok" if len(supported) >= min_supported_clusters else "insufficient_supported_clusters"
        ),
        "min_cluster_size": min_cluster_size,
    }


def _build_cluster_delta_bank(
    clusters: List[Dict[str, Any]],
    model,
    tokenizer,
    projector,
    *,
    within_scale_mode: str,
    high_layer_only: bool,
    num_layers: int | None,
    high_layer_k: int,
) -> Dict[str, Dict[str, Any]]:
    if within_scale_mode not in ("uniform", "weight"):
        raise ValueError(
            f"cluster_route_within_scale_mode must be 'uniform' or 'weight', got {within_scale_mode}"
        )

    bank: Dict[str, Dict[str, Any]] = {}
    for cluster in clusters:
        member_outputs = list(cluster["member_outputs"])
        member_scales = None
        if within_scale_mode == "weight":
            member_scales = [float(x) for x in cluster["member_weights"]]

        delta = messages_to_avg_delta(
            member_outputs,
            model,
            tokenizer,
            projector,
            scales=member_scales,
        )
        if high_layer_only and num_layers is not None:
            delta = keep_top_layer_deltas(delta, num_layers, high_layer_k)

        bank[cluster["cluster_key"]] = {
            "delta": delta,
            "summary": {
                "cluster_key": cluster["cluster_key"],
                "cluster_size": int(cluster["cluster_size"]),
                "cluster_support_max": float(cluster["cluster_support_max"]),
                "cluster_support_mean": float(cluster["cluster_support_mean"]),
                "cluster_reliability_mean": float(cluster["cluster_reliability_mean"]),
                "cluster_score_mean": float(cluster["cluster_score_mean"]),
                "cluster_weight_mean": float(cluster["cluster_weight_mean"]),
                "member_positions": list(cluster["member_positions"]),
                "member_agent_indices": list(cluster["member_agent_indices"]),
                "representative_pos": int(cluster["representative_pos"]),
                "representative_agent_index": int(cluster["representative_agent_index"]),
            },
        }
    return bank


def _route_cluster_to_agent(
    *,
    agent_pos: int,
    agent_answer: str,
    supported_clusters: List[Dict[str, Any]],
    route_mode: str,
    contrast_gamma: float,
    fallback_mode: str,
) -> Dict[str, Any]:
    if route_mode not in ("self_only", "self_contrast"):
        raise ValueError(
            f"cluster_route_mode must be 'self_only' or 'self_contrast', got {route_mode}"
        )
    if fallback_mode not in ("top1", "top2"):
        raise ValueError(
            f"cluster_route_fallback_mode must be 'top1' or 'top2', got {fallback_mode}"
        )

    contrast_gamma = float(contrast_gamma)
    self_key = normalize_answer(agent_answer)
    cluster_by_key = {cluster["cluster_key"]: cluster for cluster in supported_clusters}
    top_cluster = supported_clusters[0] if supported_clusters else None
    self_cluster = cluster_by_key.get(self_key)

    def _single(cluster_key: str, reason: str) -> Dict[str, Any]:
        return {
            "agent_pos": int(agent_pos),
            "self_cluster_key": self_key,
            "route_type": "single",
            "reason": reason,
            "components": [{"cluster_key": cluster_key, "coef": 1.0}],
            "selected_cluster_keys": [cluster_key],
        }

    if top_cluster is None:
        return {
            "agent_pos": int(agent_pos),
            "self_cluster_key": self_key,
            "route_type": "none",
            "reason": "no_supported_cluster",
            "components": [],
            "selected_cluster_keys": [],
        }

    if route_mode == "self_only":
        if self_cluster is not None:
            return _single(self_cluster["cluster_key"], "self_supported")
        return _single(top_cluster["cluster_key"], "fallback_top_supported")

    if self_cluster is not None:
        contrast_cluster = next(
            (cluster for cluster in supported_clusters if cluster["cluster_key"] != self_cluster["cluster_key"]),
            None,
        )
        if contrast_cluster is None or contrast_gamma <= 0.0:
            return _single(self_cluster["cluster_key"], "self_supported_no_contrast")

        components = []
        if (1.0 - contrast_gamma) > 0.0:
            components.append(
                {"cluster_key": self_cluster["cluster_key"], "coef": float(1.0 - contrast_gamma)}
            )
        if contrast_gamma > 0.0:
            components.append(
                {"cluster_key": contrast_cluster["cluster_key"], "coef": float(contrast_gamma)}
            )
        return {
            "agent_pos": int(agent_pos),
            "self_cluster_key": self_key,
            "route_type": "mix",
            "reason": "self_plus_contrast",
            "components": components,
            "selected_cluster_keys": [x["cluster_key"] for x in components],
        }

    top2 = supported_clusters[1] if len(supported_clusters) > 1 else None
    if fallback_mode == "top1" or top2 is None or contrast_gamma <= 0.0:
        return _single(top_cluster["cluster_key"], "fallback_top_supported")

    components = []
    if (1.0 - contrast_gamma) > 0.0:
        components.append({"cluster_key": top_cluster["cluster_key"], "coef": float(1.0 - contrast_gamma)})
    if contrast_gamma > 0.0:
        components.append({"cluster_key": top2["cluster_key"], "coef": float(contrast_gamma)})
    return {
        "agent_pos": int(agent_pos),
        "self_cluster_key": self_key,
        "route_type": "mix",
        "reason": "fallback_top2_supported",
        "components": components,
        "selected_cluster_keys": [x["cluster_key"] for x in components],
    }


def _combine_cluster_route_delta(
    route_components: List[Dict[str, Any]],
    delta_bank: Dict[str, Dict[str, Any]],
) -> Dict[str, torch.Tensor] | None:
    if not route_components:
        return None

    common_keys = None
    for comp in route_components:
        cluster_key = comp["cluster_key"]
        cluster_delta = delta_bank[cluster_key]["delta"]
        cluster_keys = set(cluster_delta.keys())
        common_keys = cluster_keys if common_keys is None else (common_keys & cluster_keys)

    if not common_keys:
        return None

    merged: Dict[str, torch.Tensor] = {}
    for key in common_keys:
        acc = None
        for comp in route_components:
            coef = float(comp["coef"])
            if coef == 0.0:
                continue
            part = delta_bank[comp["cluster_key"]]["delta"][key] * coef
            acc = part if acc is None else (acc + part)
        if acc is not None:
            merged[key] = acc
    return merged or None


def _clusters_stable(prev_clusters: Dict[str, int], curr_clusters: Dict[str, int], tol: float) -> bool:
    if not prev_clusters or not curr_clusters:
        return False
    if set(prev_clusters.keys()) != set(curr_clusters.keys()):
        return False

    tol = float(max(tol, 0.0))
    prev_total = sum(prev_clusters.values())
    curr_total = sum(curr_clusters.values())
    if prev_total == 0 or curr_total == 0:
        return False

    for k in prev_clusters.keys():
        p_prev = prev_clusters[k] / prev_total
        p_curr = curr_clusters[k] / curr_total
        if abs(p_prev - p_curr) > tol:
            return False
    return True


def _apply_answer_cluster_flow_control(
    pool: Dict[str, Any],
    answers: List[str],
    supports: List[float],
    scores: List[float],
    reliabilities: List[float],
    *,
    enabled: bool,
    support_threshold: float,
    scale_shrink: float,
    min_supported_clusters: int,
) -> Dict[str, Any]:
    if not enabled:
        return pool

    n = len(answers)
    if n == 0 or len(pool.get("mask", [])) != n or len(pool.get("scale", [])) != n:
        return pool

    support_threshold = float(support_threshold)
    scale_shrink = float(scale_shrink)
    min_supported_clusters = max(1, int(min_supported_clusters))

    if scale_shrink < 0.0 or scale_shrink > 1.0:
        raise ValueError(
            f"answer_cluster_scale_shrink must be in [0, 1], got {scale_shrink}"
        )

    clusters: Dict[str, Dict[str, Any]] = {}
    for i, answer in enumerate(answers):
        key = normalize_answer(answer)
        if not key:
            continue
        info = clusters.setdefault(
            key,
            {"positions": [], "max_support": 0.0},
        )
        info["positions"].append(i)
        info["max_support"] = max(float(info["max_support"]), float(supports[i]))

    supported_clusters = {
        key: info
        for key, info in clusters.items()
        if float(info["max_support"]) >= support_threshold
    }
    if len(supported_clusters) < min_supported_clusters:
        pool["answer_cluster_flow_control"] = {
            "applied": False,
            "reason": "insufficient_supported_clusters",
            "supported_cluster_keys": sorted(supported_clusters.keys()),
            "rescued_positions": [],
            "scaled_positions": [],
            "support_threshold": support_threshold,
            "scale_shrink": scale_shrink,
            "min_supported_clusters": min_supported_clusters,
        }
        return pool

    mask = list(pool["mask"])
    scale = list(pool["scale"])
    rescued_positions: List[int] = []
    scaled_positions: List[int] = []

    # Preserve one high-quality representative for each supported answer cluster.
    for key, info in supported_clusters.items():
        cluster_positions = info["positions"]
        best_pos = max(
            cluster_positions,
            key=lambda i: (
                float(supports[i]),
                float(reliabilities[i]),
                float(scores[i]),
                int(mask[i]),
                -i,
            ),
        )
        if mask[best_pos] == 0:
            mask[best_pos] = 1
            rescued_positions.append(best_pos)

    # When multiple supported answers coexist, shrink scaling toward 1.0 instead of
    # pushing supported clusters apart as if they were noise-only conflicts.
    for key, info in supported_clusters.items():
        for pos in info["positions"]:
            if mask[pos] != 1:
                continue
            old_scale = float(scale[pos])
            new_scale = (1.0 - scale_shrink) * old_scale + scale_shrink * 1.0
            if abs(new_scale - old_scale) > 1e-9:
                scale[pos] = float(new_scale)
                scaled_positions.append(pos)

    keep_pos = [i for i, m in enumerate(mask) if int(m) == 1]
    weight = [float(mask[i]) * float(scale[i]) for i in range(n)]

    pool["mask"] = mask
    pool["scale"] = scale
    pool["keep_pos"] = keep_pos
    pool["weight"] = weight
    pool["answer_cluster_flow_control"] = {
        "applied": True,
        "supported_cluster_keys": sorted(supported_clusters.keys()),
        "rescued_positions": rescued_positions,
        "scaled_positions": scaled_positions,
        "support_threshold": support_threshold,
        "scale_shrink": scale_shrink,
        "min_supported_clusters": min_supported_clusters,
    }
    return pool


# -----------------------------
# Multi-agent debate
# -----------------------------
def multi_agent_debate(
    query: str,
    documents: List[str],
    model,
    tokenizer,
    generation_config,
    conflict_prompt: bool = False,
    num_rounds: int = 3,
    agent_receive: str = "lora",        # text | lora | combine
    final_agg_receive: str = "text",    # text | lora | combine
    projector: ParameterTranslator = None,
    efficiency_tracker=None,
    debug: bool = False,
    use_param_agent: bool = False,
    low_conf_ratio: float = 0.5,
    low_conf_scale: float = 0.5,
    high_conf_ratio: float = 0.0,
    high_conf_scale: float = 1.0,
    first_inject: int = 0,
    scale_mode: str = "step",
    round_aware_scaling: bool = False,
    continuous_s_min: float = 0.3,
    continuous_s_max: float = 1.5,
    continuous_temperature: float = 5.0,
    mad_temperature: float = 1.0,  # temperature for mad-continuous scaling
    prune_frac: float = 1.0,
    prune_min: int = 1,
    stop_mode: str = "agent_answers",
    cluster_stable_tol: float = 0.1,
    high_layer_only: bool = False,
    high_layer_k: int = 4,
    final_mode: str = "agg",  # "agg" | "sets"
    sort_agents_by_conf: bool = False,
    decision_scope: str = "post_prune",  # 'post_prune' | 'pre_prune'

    # confidence scope & score mode
    confidence_scope: str = "all",        # "all" | "answer"
    score_mode: str = "confidence",       # "confidence" | "reliability"
    support_mode: str = "substring",      # "none" | "substring"
    reliability_beta: float = 0.7,
    semantic_scorer: Optional[SemanticSupportScorer] = None,

    # pruning mode
    prune_mode: str = "no",               # "no" | "frac" | "mad"
    mad_lambda: float = 2.5,
    mad_eps_prune: float = 1e-6,
    mad_eps_scale: float = 1e-6,
    mad_eps_den: float = 1e-6,
    scale_mad_gate_tau: float = 0.0,
    answer_cluster_flow_control: bool = False,
    answer_cluster_support_threshold: float = 0.5,
    answer_cluster_scale_shrink: float = 1.0,
    answer_cluster_min_supported_clusters: int = 2,
    cluster_routed_history: bool = False,
    cluster_route_mode: str = "self_contrast",
    cluster_route_support_threshold: float = 0.5,
    cluster_route_min_supported_clusters: int = 2,
    cluster_route_min_cluster_size: int = 1,
    cluster_route_within_scale_mode: str = "weight",
    cluster_route_contrast_gamma: float = 0.25,
    cluster_route_fallback_mode: str = "top2",
    delta_control_mode: str = "none",
    delta_control_seed: int = 42,
    delta_control_sample_index: int | None = None,
    delta_control_cross_sample_messages: List[str] | None = None,

    # max_new_tokens for agents and aggregator
    max_new_tokens_agent: int = 128,
    max_new_tokens_agg: int = 128,
    do_sample: bool = False,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,

    # dataset name for dataset-specific prompt
    dataset_name: str = None,
    answer_mode: str = "auto",
):
    if first_inject not in (0, 1, 2):
        raise ValueError(f"first_inject must be 0, 1 or 2, got {first_inject}")
    if agent_receive not in ("text", "lora", "combine"):
        raise ValueError("agent_receive must be one of 'text', 'lora', 'combine'")
    if final_agg_receive not in ("text", "lora", "combine"):
        raise ValueError("final_agg_receive must be one of 'text', 'lora', 'combine'")
    if scale_mode not in ("no", "step", "continuous", "mad-continuous"):
        raise ValueError(f"scale_mode must be 'no', 'step', 'continuous' or 'mad-continuous', got {scale_mode}")
    if stop_mode not in ("agent_answers", "agent_answers_set", "cluster"):
        raise ValueError(
            "stop_mode must be one of 'agent_answers', 'agent_answers_set', 'cluster', "
            f"got {stop_mode}"
        )
    if final_mode not in ("agg", "sets"):
        raise ValueError("final_mode must be 'agg' or 'sets'")
    if decision_scope not in ("post_prune", "pre_prune"):
        raise ValueError("decision_scope must be 'post_prune' or 'pre_prune'")
    if confidence_scope not in ("all", "answer"):
        raise ValueError("confidence_scope must be 'all' or 'answer'")
    if score_mode not in ("confidence", "reliability"):
        raise ValueError("score_mode must be 'confidence' or 'reliability'")
    if support_mode not in ("none", "substring", "embedding", "hybrid"):
        raise ValueError("support_mode must be one of 'none', 'substring', 'embedding', 'hybrid'")
    if delta_control_mode not in ("none", "random", "shuffle_question", "shuffle_agent", "zero"):
        raise ValueError(
            "delta_control_mode must be one of 'none', 'random', "
            "'shuffle_question', 'shuffle_agent', or 'zero'"
        )
    if support_mode in {"embedding", "hybrid"} and semantic_scorer is None:
        raise ValueError(f"support_mode={support_mode} requires a semantic_scorer")
    if prune_mode not in ("no", "frac", "mad"):
        raise ValueError("prune_mode must be 'no', 'frac' or 'mad'")
    if float(mad_eps_prune) < 0 or float(mad_eps_scale) < 0 or float(mad_eps_den) < 0:
        raise ValueError(
            "mad_eps_prune/mad_eps_scale/mad_eps_den must be >= 0, got "
            f"{mad_eps_prune}, {mad_eps_scale}, {mad_eps_den}"
        )
    if float(scale_mad_gate_tau) < 0:
        raise ValueError(f"scale_mad_gate_tau must be >= 0, got {scale_mad_gate_tau}")
    if float(answer_cluster_support_threshold) < 0:
        raise ValueError(
            "answer_cluster_support_threshold must be >= 0, got "
            f"{answer_cluster_support_threshold}"
        )
    if not (0.0 <= float(answer_cluster_scale_shrink) <= 1.0):
        raise ValueError(
            "answer_cluster_scale_shrink must be in [0, 1], got "
            f"{answer_cluster_scale_shrink}"
        )
    if int(answer_cluster_min_supported_clusters) < 1:
        raise ValueError(
            "answer_cluster_min_supported_clusters must be >= 1, got "
            f"{answer_cluster_min_supported_clusters}"
        )
    if cluster_route_mode not in ("self_only", "self_contrast"):
        raise ValueError(
            "cluster_route_mode must be 'self_only' or 'self_contrast', got "
            f"{cluster_route_mode}"
        )
    if float(cluster_route_support_threshold) < 0:
        raise ValueError(
            "cluster_route_support_threshold must be >= 0, got "
            f"{cluster_route_support_threshold}"
        )
    if int(cluster_route_min_supported_clusters) < 1:
        raise ValueError(
            "cluster_route_min_supported_clusters must be >= 1, got "
            f"{cluster_route_min_supported_clusters}"
        )
    if int(cluster_route_min_cluster_size) < 1:
        raise ValueError(
            "cluster_route_min_cluster_size must be >= 1, got "
            f"{cluster_route_min_cluster_size}"
        )
    if cluster_route_within_scale_mode not in ("uniform", "weight"):
        raise ValueError(
            "cluster_route_within_scale_mode must be 'uniform' or 'weight', got "
            f"{cluster_route_within_scale_mode}"
        )
    if not (0.0 <= float(cluster_route_contrast_gamma) <= 1.0):
        raise ValueError(
            "cluster_route_contrast_gamma must be in [0, 1], got "
            f"{cluster_route_contrast_gamma}"
        )
    if cluster_route_fallback_mode not in ("top1", "top2"):
        raise ValueError(
            "cluster_route_fallback_mode must be 'top1' or 'top2', got "
            f"{cluster_route_fallback_mode}"
        )

    use_post_prune = (decision_scope == "post_prune")
    enable_prune = (prune_mode != "no")

    records = {}
    records["decision_scope"] = decision_scope
    records["agent_receive"] = agent_receive
    records["final_agg_receive"] = final_agg_receive
    records["confidence_scope"] = confidence_scope
    records["score_mode"] = score_mode
    records["support_mode"] = support_mode
    records["reliability_beta"] = float(reliability_beta)
    records["delta_control"] = {
        "mode": delta_control_mode,
        "seed": int(delta_control_seed),
        "sample_index": delta_control_sample_index,
    }
    records["semantic_support"] = (
        {
            "enabled": True,
            "model_path": semantic_scorer.model_path,
            "threshold": float(semantic_scorer.threshold),
            "max_sentences": int(semantic_scorer.max_sentences),
            "max_length": int(semantic_scorer.max_length),
            "pooling": semantic_scorer.pooling,
            "query_instruction": semantic_scorer.query_instruction,
            "query_format": semantic_scorer.query_format,
            "score_mode": semantic_scorer.score_mode,
            "device": str(semantic_scorer.device),
        }
        if semantic_scorer is not None
        else {"enabled": False}
    )
    records["generation"] = {
        "do_sample": bool(do_sample),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }
    records["prune_mode"] = prune_mode
    records["prune_frac"] = float(prune_frac)
    records["prune_min"] = int(prune_min)
    records["mad_lambda"] = float(mad_lambda)
    records["mad_eps_prune"] = float(mad_eps_prune)
    records["mad_eps_scale"] = float(mad_eps_scale)
    records["mad_eps_den"] = float(mad_eps_den)
    records["scale_mad_gate_tau"] = float(scale_mad_gate_tau)
    records["answer_cluster_flow_control"] = bool(answer_cluster_flow_control)
    records["answer_cluster_support_threshold"] = float(answer_cluster_support_threshold)
    records["answer_cluster_scale_shrink"] = float(answer_cluster_scale_shrink)
    records["answer_cluster_min_supported_clusters"] = int(answer_cluster_min_supported_clusters)
    records["cluster_routed_history"] = bool(cluster_routed_history)
    records["cluster_route_mode"] = cluster_route_mode
    records["cluster_route_support_threshold"] = float(cluster_route_support_threshold)
    records["cluster_route_min_supported_clusters"] = int(cluster_route_min_supported_clusters)
    records["cluster_route_min_cluster_size"] = int(cluster_route_min_cluster_size)
    records["cluster_route_within_scale_mode"] = cluster_route_within_scale_mode
    records["cluster_route_contrast_gamma"] = float(cluster_route_contrast_gamma)
    records["cluster_route_fallback_mode"] = cluster_route_fallback_mode
    records["final_mode"] = final_mode

    records["stop_reason"] = None
    records["stop_round"] = None
    records["final_source"] = None  # "prev" | "curr"
    records["final_round"] = None   # "roundK"

    agent_outputs: List[str] = []
    agent_confidences: List[float] = []
    round_times = {}
    comm_debug = {"rounds": []}

    prev_history_weights: List[float] | None = None
    num_layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)

    documents = list(documents)
    if use_param_agent:
        param_doc = build_param_knowledge_document(
            question=query,
            model=model,
            tokenizer=tokenizer,
            generation_config=generation_config,
            max_new_tokens=max_new_tokens_agent,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            efficiency_tracker=efficiency_tracker,
        )
        param_agent_index = len(documents)
        documents.append(param_doc)
        records["param_agent"] = {
            "enabled": True,
            "index": param_agent_index,
            "document": param_doc,
        }
    else:
        records["param_agent"] = {"enabled": False, "index": None, "document": None}

    num_docs = len(documents)
    active_indices = list(range(num_docs))

    agent_recv_text = agent_receive in ("text", "combine")
    agent_recv_lora = agent_receive in ("lora", "combine")
    use_final_agg = (final_mode == "agg")
    agg_recv_text = use_final_agg and (final_agg_receive in ("text", "combine"))
    agg_recv_lora = use_final_agg and (final_agg_receive in ("lora", "combine"))

    need_conf_scores = (
        enable_prune
        or sort_agents_by_conf
        or (score_mode == "reliability")
        or (agent_recv_lora and (scale_mode != "no"))
    )

    if (first_inject != 0 or agent_recv_lora or agg_recv_lora) and projector is None:
        raise ValueError(
            "projector is required when first_inject!=0 or when agent_receive/final_agg_receive includes 'lora'."
        )

    # ---------------- Round 1 ----------------
    t0 = time.perf_counter()
    records["round1"] = {
        "answers": [],
        "explanations": [],
        "first_inject_mode": first_inject,
        "conf_raw": [],
        "support": [],
        "reliability": [],
        "scores": [],
    }
    records["round1"]["agent_indices"] = active_indices.copy()

    agent_outputs = []
    agent_confidences = []

    for doc_idx in active_indices:
        doc = documents[doc_idx]

        injected_first = False
        doc_delta = None

        if first_inject in (1, 2):
            phase_t0 = time.perf_counter()
            doc_delta = text_to_delta(doc, model, tokenizer, projector)
            update_efficiency_phase(
                efficiency_tracker,
                "text2lora_seconds",
                time.perf_counter() - phase_t0,
            )
            if high_layer_only and num_layers is not None:
                doc_delta = keep_top_layer_deltas(doc_delta, num_layers, high_layer_k)

            phase_t0 = time.perf_counter()
            delta_inject(model, doc_delta)
            update_efficiency_phase(
                efficiency_tracker,
                "delta_inject_seconds",
                time.perf_counter() - phase_t0,
            )
            injected_first = True
            _log(debug, f"[round1][agent {doc_idx}] first_inject={first_inject} injected=True")

        doc_for_prompt = "" if (first_inject == 1) else doc

        conf_raw = None
        try:
            if need_conf_scores:
                        response, conf_raw = agent_response(
                            query, doc_for_prompt, model, tokenizer, generation_config,
                            injected=injected_first,
                            return_confidence=True,
                            confidence_scope=confidence_scope,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens_agent,
                            dataset_name=dataset_name,
                            answer_mode=answer_mode,
                            efficiency_tracker=efficiency_tracker,
                        )
            else:
                        response = agent_response(
                            query, doc_for_prompt, model, tokenizer, generation_config,
                            injected=injected_first,
                            return_confidence=False,
                            confidence_scope=confidence_scope,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens_agent,
                            dataset_name=dataset_name,
                            answer_mode=answer_mode,
                            efficiency_tracker=efficiency_tracker,
                        )
        finally:
            if injected_first and doc_delta is not None:
                try:
                    phase_t0 = time.perf_counter()
                    delta_remove(model, doc_delta)
                    update_efficiency_phase(
                        efficiency_tracker,
                        "delta_remove_seconds",
                        time.perf_counter() - phase_t0,
                    )
                except Exception as e:
                    _log(debug, f"[round1][agent {doc_idx}] doc-delta removal failed: {e}")
                del doc_delta
                clear_device_cache()
                gc.collect()

        answer, explanation = _split_answer_expl(response)
        records["round1"]["answers"].append(answer)
        records["round1"]["explanations"].append(explanation)
        agent_outputs.append(response)

        if need_conf_scores:
            conf_raw_f = float(conf_raw) if conf_raw is not None else 0.0
            support = compute_support_score(
                answer,
                doc,
                support_mode=support_mode,
                semantic_scorer=semantic_scorer,
                question=query,
            )
            rel = compute_reliability(conf_raw_f, support, beta=reliability_beta)
            score = rel if score_mode == "reliability" else conf_raw_f

            agent_confidences.append(float(score))
            records["round1"]["conf_raw"].append(conf_raw_f)
            records["round1"]["support"].append(float(support))
            records["round1"]["reliability"].append(float(rel))
            records["round1"]["scores"].append(float(score))

    records["round1"]["agent_indices_all"] = records["round1"]["agent_indices"].copy()
    records["round1"]["answers_all"] = records["round1"]["answers"].copy()
    records["round1"]["explanations_all"] = records["round1"]["explanations"].copy()
    records["round1"]["conf_raw_all"] = records["round1"]["conf_raw"].copy()
    records["round1"]["support_all"] = records["round1"]["support"].copy()
    records["round1"]["reliability_all"] = records["round1"]["reliability"].copy()
    records["round1"]["scores_all"] = records["round1"]["scores"].copy()

    agent_outputs_all = agent_outputs.copy()
    agent_confidences_all = agent_confidences.copy() if need_conf_scores else None
    active_indices_all = active_indices.copy()

    if need_conf_scores and agent_confidences:
        pool_r1 = _compute_lora_pool(
            agent_confidences,
            enable_prune=enable_prune,
            prune_mode=prune_mode,
            mad_lambda=mad_lambda,
            mad_eps_prune=mad_eps_prune,
            prune_frac=prune_frac,
            prune_min=prune_min,
            enable_scale=bool(agent_recv_lora),
            scale_mode=scale_mode,
            mad_eps_scale=mad_eps_scale,
            mad_eps_den=mad_eps_den,
            t_round=1,
            num_rounds=num_rounds,
            low_conf_ratio=low_conf_ratio,
            low_conf_scale=low_conf_scale,
            high_conf_ratio=high_conf_ratio,
            high_conf_scale=high_conf_scale,
            round_aware_scaling=round_aware_scaling,
            continuous_s_min=continuous_s_min,
            continuous_s_max=continuous_s_max,
            continuous_temperature=continuous_temperature,
            mad_temperature=mad_temperature,
            scale_mad_gate_tau=scale_mad_gate_tau,
        )
        pool_r1 = _apply_answer_cluster_flow_control(
            pool_r1,
            records["round1"]["answers"],
            records["round1"]["support"],
            records["round1"]["scores"],
            records["round1"]["reliability"],
            enabled=answer_cluster_flow_control,
            support_threshold=answer_cluster_support_threshold,
            scale_shrink=answer_cluster_scale_shrink,
            min_supported_clusters=answer_cluster_min_supported_clusters,
        )
        records["round1"]["lora_pool"] = pool_r1
        acfc_r1 = pool_r1.get("answer_cluster_flow_control", {})
        if acfc_r1.get("applied"):
            _log(
                debug,
                f"[round1] answer-cluster flow control applied | "
                f"clusters={acfc_r1.get('supported_cluster_keys', [])} | "
                f"rescued={acfc_r1.get('rescued_positions', [])} | "
                f"scaled={acfc_r1.get('scaled_positions', [])}"
            )

        keep_pos = pool_r1["keep_pos"]

        if enable_prune and keep_pos and len(keep_pos) < len(active_indices):
            _log(debug, f"[round1] lora_pool prune (immediate): {len(active_indices)} -> {len(keep_pos)}")
            active_indices = [active_indices[i] for i in keep_pos]
            agent_outputs = [agent_outputs[i] for i in keep_pos]
            agent_confidences = [agent_confidences[i] for i in keep_pos]
            records["round1"]["answers"] = [records["round1"]["answers"][i] for i in keep_pos]
            records["round1"]["explanations"] = [records["round1"]["explanations"][i] for i in keep_pos]
            records["round1"]["conf_raw"] = [records["round1"]["conf_raw"][i] for i in keep_pos]
            records["round1"]["support"] = [records["round1"]["support"][i] for i in keep_pos]
            records["round1"]["reliability"] = [records["round1"]["reliability"][i] for i in keep_pos]
            records["round1"]["scores"] = [records["round1"]["scores"][i] for i in keep_pos]

        if sort_agents_by_conf:
            if agent_confidences_all is not None and len(agent_confidences_all) == len(agent_outputs_all):
                order_all = sorted(range(len(agent_confidences_all)), key=lambda i: agent_confidences_all[i], reverse=True)
                active_indices_all = [active_indices_all[i] for i in order_all]
                agent_outputs_all = [agent_outputs_all[i] for i in order_all]
                agent_confidences_all = [agent_confidences_all[i] for i in order_all]
                records["round1"]["agent_indices_all"] = active_indices_all.copy()
                records["round1"]["answers_all"] = [records["round1"]["answers_all"][i] for i in order_all]
                records["round1"]["explanations_all"] = [records["round1"]["explanations_all"][i] for i in order_all]
                records["round1"]["conf_raw_all"] = [records["round1"]["conf_raw_all"][i] for i in order_all]
                records["round1"]["support_all"] = [records["round1"]["support_all"][i] for i in order_all]
                records["round1"]["reliability_all"] = [records["round1"]["reliability_all"][i] for i in order_all]
                records["round1"]["scores_all"] = [records["round1"]["scores_all"][i] for i in order_all]

            if agent_confidences is not None and len(agent_confidences) == len(agent_outputs):
                order_curr = sorted(range(len(agent_confidences)), key=lambda i: agent_confidences[i], reverse=True)
                active_indices = [active_indices[i] for i in order_curr]
                agent_outputs = [agent_outputs[i] for i in order_curr]
                agent_confidences = [agent_confidences[i] for i in order_curr]
                records["round1"]["answers"] = [records["round1"]["answers"][i] for i in order_curr]
                records["round1"]["explanations"] = [records["round1"]["explanations"][i] for i in order_curr]
                records["round1"]["conf_raw"] = [records["round1"]["conf_raw"][i] for i in order_curr]
                records["round1"]["support"] = [records["round1"]["support"][i] for i in order_curr]
                records["round1"]["reliability"] = [records["round1"]["reliability"][i] for i in order_curr]
                records["round1"]["scores"] = [records["round1"]["scores"][i] for i in order_curr]
                if keep_pos is not None and len(keep_pos) == len(order_curr):
                    keep_pos = [keep_pos[i] for i in order_curr]

        records["round1"]["active_indices_after_prune"] = active_indices.copy()

        if agent_recv_lora:
            prev_history_weights = [pool_r1["weight"][i] for i in keep_pos]
        else:
            prev_history_weights = None
    else:
        records["round1"]["active_indices_after_prune"] = active_indices.copy()
        prev_history_weights = None

    # [NEW] 固化 round1 agent 输出文本（post_prune 与 pre_prune 两套视图）
    records["round1"]["agent_outputs_text"] = agent_outputs.copy()
    records["round1"]["agent_outputs_text_all"] = agent_outputs_all.copy()

    # No per-round aggregation in this history-only variant (aggregation happens only once at the end if needed).
    records["round1"]["aggregation"] = ""
    round_times["round1"] = float(f"{(time.perf_counter() - t0):.6f}")

    # ---------------- Additional rounds ----------------
    for t in range(1, num_rounds):
        if not active_indices:
            _log(debug, f"[round>={t+1}] no active agents, stop.")
            records["stop_reason"] = "no_active_agents"
            records["stop_round"] = f"round{t+1}"
            records["final_source"] = "curr"
            records["final_round"] = f"round{t}" if t >= 1 else "round1"
            break

        t_start = time.perf_counter()
        round_key = f"round{t+1}"
        prev_round_key = f"round{t}"

        records[round_key] = {
            "answers": [],
            "explanations": [],
            "conf_raw": [],
            "support": [],
            "reliability": [],
            "scores": [],
        }
        records[round_key]["agent_indices"] = active_indices.copy()

        new_outputs: List[str] = []
        new_confidences: List[float] = []

        injected = False
        deltas = None
        cluster_delta_bank = None
        routed_delta_cache: Dict[Any, Dict[str, torch.Tensor] | None] = {}

        # ----- history -> agents injection (LoRA) -----
        agg2agent_mode = "none"
        num_agents = len(active_indices)
        hist_text_count = 0
        history_injection: Dict[str, Any] = {
            "mode": "none",
            "cluster_routed_requested": bool(cluster_routed_history),
            "cluster_routed_applied": False,
            "route_mode": cluster_route_mode,
            "support_threshold": float(cluster_route_support_threshold),
            "min_supported_clusters": int(cluster_route_min_supported_clusters),
            "min_cluster_size": int(cluster_route_min_cluster_size),
            "within_scale_mode": cluster_route_within_scale_mode,
            "contrast_gamma": float(cluster_route_contrast_gamma),
            "fallback_mode": cluster_route_fallback_mode,
            "weights": None,
            "supported_cluster_keys": [],
            "cluster_bank": [],
            "routes": [],
            "fallback_reason": None,
        }
        records[round_key]["history_injection"] = history_injection

        # [NEW] history 注入的消息文本优先从 records 取，避免隐式依赖全局变量时序
        prev_round_outputs = records.get(prev_round_key, {}).get("agent_outputs_text", None)
        if prev_round_outputs is None:
            prev_round_outputs = agent_outputs  # 兜底（理论上不会走到）

        scales = prev_history_weights
        if scales is None:
            scales = [1.0] * len(prev_round_outputs)

        records.setdefault(prev_round_key, {})
        records[prev_round_key]["history_inject_weights"] = list(scales)
        history_injection["weights"] = list(scales)

        try:
            if agent_recv_lora:
                if cluster_routed_history:
                    try:
                        prev_round_answers = records.get(prev_round_key, {}).get("answers", [])
                        prev_round_support = records.get(prev_round_key, {}).get("support", [])
                        prev_round_scores = records.get(prev_round_key, {}).get("scores", [])
                        prev_round_reliabilities = records.get(prev_round_key, {}).get("reliability", [])
                        prev_round_agent_indices = records.get(prev_round_key, {}).get(
                            "active_indices_after_prune",
                            records.get(prev_round_key, {}).get("agent_indices", []),
                        )

                        if not (
                            len(prev_round_answers)
                            == len(prev_round_support)
                            == len(prev_round_scores)
                            == len(prev_round_reliabilities)
                            == len(prev_round_outputs)
                            == len(prev_round_agent_indices)
                            == len(scales)
                        ):
                            history_injection["fallback_reason"] = "length_mismatch"
                        else:
                            cluster_infos = _build_answer_clusters_with_members(
                                prev_round_answers,
                                prev_round_support,
                                prev_round_scores,
                                prev_round_reliabilities,
                                prev_round_outputs,
                                prev_round_agent_indices,
                                member_weights=scales,
                            )
                            selection = _select_supported_clusters(
                                cluster_infos,
                                support_threshold=cluster_route_support_threshold,
                                min_supported_clusters=cluster_route_min_supported_clusters,
                                min_cluster_size=cluster_route_min_cluster_size,
                            )
                            history_injection["supported_cluster_keys"] = list(
                                selection["supported_cluster_keys"]
                            )

                            if selection["applied"]:
                                phase_t0 = time.perf_counter()
                                cluster_delta_bank = _build_cluster_delta_bank(
                                    selection["supported_clusters"],
                                    model,
                                    tokenizer,
                                    projector,
                                    within_scale_mode=cluster_route_within_scale_mode,
                                    high_layer_only=high_layer_only,
                                    num_layers=num_layers,
                                    high_layer_k=high_layer_k,
                                )
                                update_efficiency_phase(
                                    efficiency_tracker,
                                    "text2lora_seconds",
                                    time.perf_counter() - phase_t0,
                                )
                                history_injection["cluster_bank"] = [
                                    cluster_delta_bank[key]["summary"]
                                    for key in history_injection["supported_cluster_keys"]
                                    if key in cluster_delta_bank
                                ]
                                history_injection["cluster_routed_applied"] = True
                                history_injection["mode"] = "cluster_routed"
                                agg2agent_mode = "history_cluster_routed"
                            else:
                                history_injection["fallback_reason"] = selection["reason"]
                    except Exception as cluster_err:
                        history_injection["fallback_reason"] = f"cluster_build_failed:{cluster_err}"
                        cluster_delta_bank = None
                        _log(debug, f"[history->agents] cluster routing build failed: {cluster_err}")

                if not history_injection["cluster_routed_applied"]:
                    phase_t0 = time.perf_counter()
                    delta_msgs, control_meta, zero_delta = _delta_control_messages(
                        prev_round_outputs,
                        delta_control_mode,
                        query=query,
                        seed=delta_control_seed,
                        round_index=t + 1,
                        direction="history->agents",
                        sample_index=delta_control_sample_index,
                        cross_sample_messages=delta_control_cross_sample_messages,
                    )
                    history_injection["delta_control"] = control_meta
                    deltas = messages_to_avg_delta(
                        delta_msgs,
                        model,
                        tokenizer,
                        projector,
                        scales=scales,
                        zero_delta=zero_delta,
                    )
                    update_efficiency_phase(
                        efficiency_tracker,
                        "text2lora_seconds",
                        time.perf_counter() - phase_t0,
                    )
                    if high_layer_only and num_layers is not None:
                        deltas = keep_top_layer_deltas(deltas, num_layers, high_layer_k)

                    phase_t0 = time.perf_counter()
                    delta_inject(model, deltas)
                    update_efficiency_phase(
                        efficiency_tracker,
                        "delta_inject_seconds",
                        time.perf_counter() - phase_t0,
                    )
                    injected = True
                    agg2agent_mode = "history"
                    history_injection["mode"] = "pooled"
        except Exception as e:
            _log(debug, f"[history->agents] inject FAILED mode={agg2agent_mode} err={e}")
            deltas = None
            cluster_delta_bank = None
            injected = False
            history_injection["mode"] = "failed"
            history_injection["fallback_reason"] = str(e)
        else:
            _log(
                debug,
                f"[history->agents] inject={bool(injected or history_injection['cluster_routed_applied'])} "
                f"mode={agg2agent_mode}"
            )

        # ----- agents generate this round -----
        try:
            for pos, doc_idx in enumerate(active_indices):
                doc = documents[doc_idx]
                agent_injected = injected
                agent_delta = None

                history_str = ""
                if agent_recv_text:
                    # [NEW] history_str 的上一轮文本也优先从 records 取
                    prev_agent_outputs = records.get(prev_round_key, {}).get("agent_outputs_text", None)
                    if prev_agent_outputs is None:
                        prev_agent_outputs = agent_outputs  # 兜底
                    pieces = [f"Agent {j+1}: {prev_agent_outputs[j]}" for j in range(num_agents) if j != pos]
                    history_str = "\n".join(pieces)
                hist_text_for_prompt = history_str if agent_recv_text else ""
                if hist_text_for_prompt:
                    hist_text_count += 1

                route_record = None
                if agent_recv_lora and history_injection["cluster_routed_applied"] and cluster_delta_bank is not None:
                    route_record = _route_cluster_to_agent(
                        agent_pos=pos,
                        agent_answer=records.get(prev_round_key, {}).get("answers", [""])[pos],
                        supported_clusters=[
                            {
                                "cluster_key": key,
                                **cluster_delta_bank[key]["summary"],
                            }
                            for key in history_injection["supported_cluster_keys"]
                            if key in cluster_delta_bank
                        ],
                        route_mode=cluster_route_mode,
                        contrast_gamma=cluster_route_contrast_gamma,
                        fallback_mode=cluster_route_fallback_mode,
                    )
                    route_sig = tuple(
                        (str(comp["cluster_key"]), round(float(comp["coef"]), 8))
                        for comp in route_record["components"]
                    )
                    if route_sig not in routed_delta_cache:
                        routed_delta_cache[route_sig] = _combine_cluster_route_delta(
                            route_record["components"],
                            cluster_delta_bank,
                        )
                    agent_delta = routed_delta_cache[route_sig]
                    if agent_delta is not None:
                        phase_t0 = time.perf_counter()
                        delta_inject(model, agent_delta)
                        update_efficiency_phase(
                            efficiency_tracker,
                            "delta_inject_seconds",
                            time.perf_counter() - phase_t0,
                        )
                        agent_injected = True
                    history_injection["routes"].append(
                        {
                            "agent_pos": int(pos),
                            "agent_index": int(doc_idx),
                            "used_injection": bool(agent_delta is not None),
                            **route_record,
                        }
                    )

                conf_raw = None
                try:
                    if need_conf_scores:
                        resp, conf_raw = agent_response(
                            query,
                            doc,
                            model,
                            tokenizer,
                            generation_config,
                            agg_summary="",
                            history=hist_text_for_prompt,
                            injected=agent_injected,
                            return_confidence=True,
                            confidence_scope=confidence_scope,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens_agent,
                            dataset_name=dataset_name,
                            answer_mode=answer_mode,
                            efficiency_tracker=efficiency_tracker,
                        )
                    else:
                        resp = agent_response(
                            query,
                            doc,
                            model,
                            tokenizer,
                            generation_config,
                            agg_summary="",
                            history=hist_text_for_prompt,
                            injected=agent_injected,
                            return_confidence=False,
                            confidence_scope=confidence_scope,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens_agent,
                            dataset_name=dataset_name,
                            answer_mode=answer_mode,
                            efficiency_tracker=efficiency_tracker,
                        )
                finally:
                    if agent_delta is not None:
                        try:
                            phase_t0 = time.perf_counter()
                            delta_remove(model, agent_delta)
                            update_efficiency_phase(
                                efficiency_tracker,
                                "delta_remove_seconds",
                                time.perf_counter() - phase_t0,
                            )
                            clear_device_cache()
                            gc.collect()
                        except Exception as e:
                            _log(debug, f"[history->agents] routed delta removal failed: {e}")

                answer, explanation = _split_answer_expl(resp)
                records[round_key]["answers"].append(answer)
                records[round_key]["explanations"].append(explanation)
                new_outputs.append(resp)

                if need_conf_scores:
                    conf_raw_f = float(conf_raw) if conf_raw is not None else 0.0
                    support = compute_support_score(
                        answer,
                        doc,
                        support_mode=support_mode,
                        semantic_scorer=semantic_scorer,
                        question=query,
                    )
                    rel = compute_reliability(conf_raw_f, support, beta=reliability_beta)
                    score = rel if score_mode == "reliability" else conf_raw_f

                    new_confidences.append(float(score))
                    records[round_key]["conf_raw"].append(conf_raw_f)
                    records[round_key]["support"].append(float(support))
                    records[round_key]["reliability"].append(float(rel))
                    records[round_key]["scores"].append(float(score))

        finally:
            # remove deltas (aggregator -> agents)
            if injected and deltas is not None:
                try:
                    phase_t0 = time.perf_counter()
                    delta_remove(model, deltas)
                    update_efficiency_phase(
                        efficiency_tracker,
                        "delta_remove_seconds",
                        time.perf_counter() - phase_t0,
                    )
                    del deltas
                    clear_device_cache()
                    gc.collect()
                except Exception as e:
                    _log(debug, f"[history->agents] delta removal failed: {e}")

        comm_debug["rounds"].append({
            "round": round_key,
            "direction": "history->agents",
            "mode": agg2agent_mode,
            "agent_receive": agent_receive,
            "agents_n": num_agents,
            "text_in_prompt": {
                "history_count": hist_text_count
            },
            "cluster_routed": bool(history_injection["cluster_routed_applied"]),
            "supported_cluster_keys": list(history_injection["supported_cluster_keys"]),
            "inject": bool(injected or history_injection["cluster_routed_applied"]),
        })

        # 保存 all 版本（prune 前）
        records[round_key]["agent_indices_all"] = records[round_key]["agent_indices"].copy()
        records[round_key]["answers_all"] = records[round_key]["answers"].copy()
        records[round_key]["explanations_all"] = records[round_key]["explanations"].copy()
        records[round_key]["conf_raw_all"] = records[round_key]["conf_raw"].copy()
        records[round_key]["support_all"] = records[round_key]["support"].copy()
        records[round_key]["reliability_all"] = records[round_key]["reliability"].copy()
        records[round_key]["scores_all"] = records[round_key]["scores"].copy()

        new_outputs_all = new_outputs.copy()
        new_confidences_all = new_confidences.copy() if need_conf_scores else None
        active_indices_all = active_indices.copy()

        # ---- lora_pool & prune ----
        if need_conf_scores and new_confidences:
            pool_curr = _compute_lora_pool(
                new_confidences,
                enable_prune=enable_prune,
                prune_mode=prune_mode,
                mad_lambda=mad_lambda,
                mad_eps_prune=mad_eps_prune,
                prune_frac=prune_frac,
                prune_min=prune_min,
                enable_scale=bool(agent_recv_lora),
                scale_mode=scale_mode,
                mad_eps_scale=mad_eps_scale,
                mad_eps_den=mad_eps_den,
                t_round=t + 1,
                num_rounds=num_rounds,
                low_conf_ratio=low_conf_ratio,
                low_conf_scale=low_conf_scale,
                high_conf_ratio=high_conf_ratio,
                high_conf_scale=high_conf_scale,
                round_aware_scaling=round_aware_scaling,
                continuous_s_min=continuous_s_min,
                continuous_s_max=continuous_s_max,
                continuous_temperature=continuous_temperature,
                mad_temperature=mad_temperature,
                scale_mad_gate_tau=scale_mad_gate_tau,
            )
            pool_curr = _apply_answer_cluster_flow_control(
                pool_curr,
                records[round_key]["answers"],
                records[round_key]["support"],
                records[round_key]["scores"],
                records[round_key]["reliability"],
                enabled=answer_cluster_flow_control,
                support_threshold=answer_cluster_support_threshold,
                scale_shrink=answer_cluster_scale_shrink,
                min_supported_clusters=answer_cluster_min_supported_clusters,
            )
            records[round_key]["lora_pool"] = pool_curr
            acfc_curr = pool_curr.get("answer_cluster_flow_control", {})
            if acfc_curr.get("applied"):
                _log(
                    debug,
                    f"[{round_key}] answer-cluster flow control applied | "
                    f"clusters={acfc_curr.get('supported_cluster_keys', [])} | "
                    f"rescued={acfc_curr.get('rescued_positions', [])} | "
                    f"scaled={acfc_curr.get('scaled_positions', [])}"
                )

            keep_pos = pool_curr["keep_pos"]

            if enable_prune and keep_pos and len(keep_pos) < len(active_indices):
                _log(debug, f"[{round_key}] lora_pool prune (immediate): {len(active_indices)} -> {len(keep_pos)}")
                active_indices = [active_indices[i] for i in keep_pos]
                new_outputs = [new_outputs[i] for i in keep_pos]
                new_confidences = [new_confidences[i] for i in keep_pos]
                records[round_key]["answers"] = [records[round_key]["answers"][i] for i in keep_pos]
                records[round_key]["explanations"] = [records[round_key]["explanations"][i] for i in keep_pos]
                records[round_key]["conf_raw"] = [records[round_key]["conf_raw"][i] for i in keep_pos]
                records[round_key]["support"] = [records[round_key]["support"][i] for i in keep_pos]
                records[round_key]["reliability"] = [records[round_key]["reliability"][i] for i in keep_pos]
                records[round_key]["scores"] = [records[round_key]["scores"][i] for i in keep_pos]

            if sort_agents_by_conf:
                if new_confidences_all is not None and len(new_confidences_all) == len(new_outputs_all):
                    order_all = sorted(range(len(new_confidences_all)), key=lambda i: new_confidences_all[i], reverse=True)
                    active_indices_all = [active_indices_all[i] for i in order_all]
                    new_outputs_all = [new_outputs_all[i] for i in order_all]
                    new_confidences_all = [new_confidences_all[i] for i in order_all]
                    records[round_key]["agent_indices_all"] = active_indices_all.copy()
                    records[round_key]["answers_all"] = [records[round_key]["answers_all"][i] for i in order_all]
                    records[round_key]["explanations_all"] = [records[round_key]["explanations_all"][i] for i in order_all]
                    records[round_key]["conf_raw_all"] = [records[round_key]["conf_raw_all"][i] for i in order_all]
                    records[round_key]["support_all"] = [records[round_key]["support_all"][i] for i in order_all]
                    records[round_key]["reliability_all"] = [records[round_key]["reliability_all"][i] for i in order_all]
                    records[round_key]["scores_all"] = [records[round_key]["scores_all"][i] for i in order_all]

                if new_confidences is not None and len(new_confidences) == len(new_outputs):
                    order_curr = sorted(range(len(new_confidences)), key=lambda i: new_confidences[i], reverse=True)
                    active_indices = [active_indices[i] for i in order_curr]
                    new_outputs = [new_outputs[i] for i in order_curr]
                    new_confidences = [new_confidences[i] for i in order_curr]
                    records[round_key]["answers"] = [records[round_key]["answers"][i] for i in order_curr]
                    records[round_key]["explanations"] = [records[round_key]["explanations"][i] for i in order_curr]
                    records[round_key]["conf_raw"] = [records[round_key]["conf_raw"][i] for i in order_curr]
                    records[round_key]["support"] = [records[round_key]["support"][i] for i in order_curr]
                    records[round_key]["reliability"] = [records[round_key]["reliability"][i] for i in order_curr]
                    records[round_key]["scores"] = [records[round_key]["scores"][i] for i in order_curr]
                    if keep_pos is not None and len(keep_pos) == len(order_curr):
                        keep_pos = [keep_pos[i] for i in order_curr]

            records[round_key]["active_indices_after_prune"] = active_indices.copy()

            if agent_recv_lora:
                prev_history_weights = [pool_curr["weight"][i] for i in keep_pos]
            else:
                prev_history_weights = None
        else:
            records[round_key]["active_indices_after_prune"] = active_indices.copy()
            prev_history_weights = None

        if need_conf_scores:
            records[round_key]["confidences"] = new_confidences  # 兼容字段：其实是 score

        # [NEW] 固化本轮 agent 输出文本（post_prune 与 pre_prune 两套视图）
        records[round_key]["agent_outputs_text"] = new_outputs.copy()
        records[round_key]["agent_outputs_text_all"] = new_outputs_all.copy()

        # ====== pre-aggregation convergence check ======
        prev_answers = records[prev_round_key]["answers"] if use_post_prune else records[prev_round_key]["answers_all"]
        curr_answers = records[round_key]["answers"]      if use_post_prune else records[round_key]["answers_all"]

        converged_pre = False
        if stop_mode == "cluster":
            prev_clusters = _build_answer_clusters(prev_answers)
            curr_clusters = _build_answer_clusters(curr_answers)
            converged_pre = _clusters_stable(prev_clusters, curr_clusters, cluster_stable_tol)
        elif stop_mode == "agent_answers_set":
            prev_set = {normalize_answer(a) for a in prev_answers if a.strip()}
            curr_set = {normalize_answer(a) for a in curr_answers if a.strip()}
            converged_pre = (prev_set == curr_set and len(curr_set) > 0)
        else:  # agent_answers
            if len(prev_answers) == len(curr_answers) and not enable_prune:
                flag = True
                for k in range(len(curr_answers)):
                    a = normalize_answer(curr_answers[k])
                    b = normalize_answer(prev_answers[k])
                    if (a in b) or (b in a):
                        continue
                    flag = False
                    break
                converged_pre = flag
            else:
                prev_set = {normalize_answer(a) for a in prev_answers if a.strip()}
                curr_set = {normalize_answer(a) for a in curr_answers if a.strip()}
                converged_pre = (prev_set == curr_set and len(curr_set) > 0)

        if converged_pre:
            round_times[round_key] = float(f"{(time.perf_counter() - t_start):.6f}")
            _log(
                debug,
                f"[round={round_key}] converged_pre | time={round_times[round_key]:.2f}s "
                f"| stop_mode={stop_mode} | final_mode={final_mode} | decision_scope={decision_scope}"
            )
            records["stop_reason"] = "converged_pre"
            records["stop_round"] = round_key
            records["final_source"] = "prev"
            records["final_round"] = prev_round_key
            break

        # [FIX] 将全局变量更新移动到这里（收敛判断之后，进入下一轮之前）
        agent_outputs = new_outputs
        agent_confidences = new_confidences if need_conf_scores else []
        agent_outputs_all = new_outputs_all
        agent_confidences_all = new_confidences_all if need_conf_scores else None

        records[round_key]["aggregation"] = ""
        round_times[round_key] = float(f"{(time.perf_counter() - t_start):.6f}")
        _log(debug, f"[round={round_key}] continue | time={round_times[round_key]:.2f}s")

    # ---------------- Final answer selection ----------------
    all_round_keys = sorted([k for k in records.keys() if k.startswith("round")],
                            key=lambda rk: int(rk.replace("round", "")))
    curr_round_key = all_round_keys[-1] if all_round_keys else "round1"
    prev_round_key = all_round_keys[-2] if len(all_round_keys) >= 2 else curr_round_key

    if records.get("stop_reason") is None:
        records["stop_reason"] = "max_rounds"
        records["stop_round"] = curr_round_key

    if records.get("final_round") is None:
        if records.get("stop_reason") == "converged_pre":
            records["final_source"] = "prev"
            records["final_round"] = prev_round_key
        else:
            records["final_source"] = "curr"
            records["final_round"] = curr_round_key

    fa_round = records["final_round"]

    if final_mode == "agg":
        agg_inputs = (
            records.get(fa_round, {}).get("agent_outputs_text", None)
            if use_post_prune
            else records.get(fa_round, {}).get("agent_outputs_text_all", None)
        )
        if agg_inputs is None:
            agg_inputs = agent_outputs if use_post_prune else agent_outputs_all  # 兜底

        injected = False
        aggr_deltas = None

        if final_agg_receive == "text":
            joined_text = None
        elif final_agg_receive == "lora":
            joined_text = ""
        else:  # combine
            joined_text = "\n".join([f"Agent {i+1}: {r}" for i, r in enumerate(agg_inputs)])

        comm_item = {
            "round": fa_round,
            "direction": "agents->aggregator",
            "final": True,
            "final_agg_receive": final_agg_receive,
            "n_msgs": len(agg_inputs),
            "inject": False,
            "inject_error": None,
            "joined_text_len": (len(joined_text) if isinstance(joined_text, str) else -1),
            "decision_scope": decision_scope,
        }

        try:
            if agg_recv_lora:
                try:
                    phase_t0 = time.perf_counter()
                    delta_msgs, control_meta, zero_delta = _delta_control_messages(
                        agg_inputs,
                        delta_control_mode,
                        query=query,
                        seed=delta_control_seed,
                        round_index=int(str(fa_round).replace("round", "") or 0),
                        direction="agents->aggregator",
                        sample_index=delta_control_sample_index,
                        cross_sample_messages=delta_control_cross_sample_messages,
                    )
                    comm_item["delta_control"] = control_meta
                    aggr_deltas = messages_to_avg_delta(
                        delta_msgs,
                        model,
                        tokenizer,
                        projector,
                        zero_delta=zero_delta,
                    )
                    update_efficiency_phase(
                        efficiency_tracker,
                        "text2lora_seconds",
                        time.perf_counter() - phase_t0,
                    )
                    if high_layer_only and num_layers is not None:
                        aggr_deltas = keep_top_layer_deltas(aggr_deltas, num_layers, high_layer_k)

                    phase_t0 = time.perf_counter()
                    delta_inject(model, aggr_deltas)
                    update_efficiency_phase(
                        efficiency_tracker,
                        "delta_inject_seconds",
                        time.perf_counter() - phase_t0,
                    )
                    injected = True
                    comm_item["inject"] = True
                    _log(debug, f"[final][agents->aggregator] injected=True")
                except Exception as e:
                    comm_item["inject_error"] = str(e)
                    _log(debug, f"[final][agents->aggregator] injected=False error={e}")

            final_aggregation = aggregate_responses(
                query, agg_inputs, model, tokenizer, generation_config,
                joined_text=joined_text,
                injected=injected,
                conflict_prompt=conflict_prompt,
                max_new_tokens=max_new_tokens_agg,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                dataset_name=dataset_name,
                answer_mode=answer_mode,
                efficiency_tracker=efficiency_tracker,
            )
        finally:
            if injected and aggr_deltas is not None:
                try:
                    phase_t0 = time.perf_counter()
                    delta_remove(model, aggr_deltas)
                    update_efficiency_phase(
                        efficiency_tracker,
                        "delta_remove_seconds",
                        time.perf_counter() - phase_t0,
                    )
                except Exception as e:
                    _log(debug, f"[final][agents->aggregator] delta removal failed: {e}")
                del aggr_deltas
                clear_device_cache()
                gc.collect()

        records.setdefault(fa_round, {})
        records[fa_round]["aggregation"] = final_aggregation
        comm_debug["rounds"].append(comm_item)
        final_answers = parse_aggregator_answers(
            final_aggregation or "",
            dataset_name,
            answer_mode=answer_mode,
        )
    else:  # sets
        fa_answers = records.get(fa_round, {}).get("answers", [])
        if not use_post_prune:
            fa_answers = records.get(fa_round, {}).get("answers_all", fa_answers)
        final_answers = answers_to_answer_set(fa_answers)
        final_aggregation = format_final_aggregation_from_set(final_answers)

    records["final_aggregation"] = final_aggregation
    records["final_answers"] = final_answers
    records["final_answer_round"] = fa_round
    records["round_time_seconds"] = round_times
    records["comm_debug"] = comm_debug
    return records


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, help="Model name or local path (compatible with utils.get_model).")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    # dtype controls
    parser.add_argument(
        "--dtype", type=str, default="fp32",
        help="Model weight dtype. Supported: fp32/float32, bf16/bfloat16."
    )
    parser.add_argument(
        "--projector_dtype", type=str, default="fp32",
        help="Projector(ParameterTranslator) dtype. Supported: fp32/float32, bf16/bfloat16."
    )

    # Agent_receive / Final_Agg_receive (history-only in this file)
    parser.add_argument("--agent_receive", type=str, default="lora",
                        choices=["text", "lora", "combine"],
                        help="What agents receive each round from previous agents' HISTORY.")
    parser.add_argument("--final_agg_receive", type=str, default="text",
                        choices=["text", "lora", "combine"],
                        help="What the FINAL aggregator receives from agents' outputs.")
    parser.add_argument(
        "--delta_control_mode",
        type=str,
        default="none",
        choices=["none", "random", "shuffle_question", "shuffle_agent", "zero"],
        help=(
            "Perturb only LoRA message deltas for control experiments. "
            "none keeps normal behavior; random uses unconditioned random text; "
            "shuffle_question uses previous-sample messages; shuffle_agent shuffles "
            "messages within the current question; zero injects zero deltas."
        ),
    )

    # DyPRAG projector (required when agent_receive/final_agg_receive includes 'lora', or first_inject!=0)
    parser.add_argument("--projector_path", type=str, help="Dir containing projector ckpts named epoch_{k}.pt")
    parser.add_argument("--inference_epoch", type=int, default=1, help="Use epoch_{inference_epoch-1}.pt")
    parser.add_argument("--lora_rank", type=int, default=2)
    parser.add_argument("--projector_p", type=int, default=32)

    # generation
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_new_tokens_agent", type=int, default=128)
    parser.add_argument("--max_new_tokens_agg", type=int, default=512)
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable sampling decoding instead of greedy decoding.")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature used when --do_sample is set.")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Nucleus sampling top-p used when --do_sample is set.")
    parser.add_argument("--top_k", type=int, default=None,
                        help="Optional top-k sampling cutoff used when --do_sample is set.")

    # debug logs
    parser.add_argument("--debug", action="store_true", help="print detailed comm-path logs")

    # 是否启用“参数知识代理”
    parser.add_argument("--use_param_agent", action="store_true",
                        help="Add an extra agent that uses the model's own parametric knowledge (no external documents).")

    # 低/高分缩放相关超参（仅 history + DyPRAG 模式下生效；分数=conf 或 reliability）
    parser.add_argument("--low_conf_ratio", type=float, default=0.5,
                        help="Fraction (0-1) treated as low-score agents in history scaling.")
    parser.add_argument("--low_conf_scale", type=float, default=0.5,
                        help="Scale factor (<1) applied to LoRA delta of low-score agents.")
    parser.add_argument("--high_conf_ratio", type=float, default=0.0,
                        help="Fraction (0-1) treated as high-score agents in history scaling.")
    parser.add_argument("--high_conf_scale", type=float, default=1.0,
                        help="Scale factor (>1) applied to LoRA delta of high-score agents.")

    # 首轮文档 LoRA 注入模式
    parser.add_argument("--first_inject", type=int, default=0, choices=[0, 1, 2],
                        help="0=no injection, 1=inject doc LoRA only (no doc text), 2=inject doc LoRA + doc text.")

    # 缩放模式 & round-aware scaling
    parser.add_argument("--scale_mode", type=str, default="step",
                        choices=["no", "step", "continuous", "mad-continuous"])
    parser.add_argument("--round_aware_scaling", action="store_true",
                        help="If set, make LoRA scaling more aggressive in later rounds.")
    parser.add_argument("--continuous_s_min", type=float, default=0.3)
    parser.add_argument("--continuous_s_max", type=float, default=1.5)
    parser.add_argument("--continuous_temperature", type=float, default=5.0)
    parser.add_argument("--mad_temperature", type=float, default=1.0,
                        help="Temperature for mad-continuous scaling (smaller = steeper sigmoid).")

    # agents 剪枝参数
    parser.add_argument("--prune_frac", type=float, default=1.0,
                        help="Fraction (0-1] of agents to keep active each round when prune_mode='frac'.")
    parser.add_argument("--prune_min", type=int, default=1,
                        help="Minimum number of active agents per round (both frac and mad).")

    # 可选：分数排序
    parser.add_argument("--sort_agents_by_conf", action="store_true",
                        help="If set, reorder agents by score (descending) each round.")

    # 停止判据
    parser.add_argument("--stop_mode", type=str, default="agent_answers",
                        choices=["agent_answers", "agent_answers_set", "cluster"])
    parser.add_argument("--cluster_stable_tol", type=float, default=0.1)

    # 仅高层注入相关 CLI 参数
    parser.add_argument("--high_layer_only", action="store_true",
                        help="If set, only inject LoRA messages into the top-K transformer layers.")
    parser.add_argument("--high_layer_k", type=int, default=4)

    # 最终输出模式（简化后仅保留 agg/sets）
    parser.add_argument("--final_mode", type=str, default="agg",
                        choices=["agg", "sets"],
                        help="Final output mode: 'agg' uses aggregator; 'sets' uses agents answer set.")

    # decision_scope
    parser.add_argument("--decision_scope", type=str, default="post_prune",
                        choices=["post_prune", "pre_prune"])

    # confidence scope / score mode / reliability
    parser.add_argument("--confidence_scope", type=str, default="all",
                        choices=["all", "answer"],
                        help="Compute confidence over 'all' generated tokens or only the 'answer' span.")
    parser.add_argument("--score_mode", type=str, default="confidence",
                        choices=["confidence", "reliability"],
                        help="Use confidence or reliability as the score for pruning/sorting/scaling.")
    parser.add_argument("--support_mode", type=str, default="substring",
                        choices=["none", "substring", "embedding", "hybrid"],
                        help="Support score mode used in reliability computation.")
    parser.add_argument("--reliability_beta", type=float, default=0.7,
                        help="Beta in reliability = conf * ((1-beta)+beta*support).")
    parser.add_argument("--semantic_support_model", type=str,
                        default=None,
                        help="Local encoder path for support_mode=embedding/hybrid.")
    parser.add_argument("--semantic_support_device", type=str, default="cpu",
                        help="Device for semantic support encoder: cpu, cuda, npu, or auto.")
    parser.add_argument("--semantic_support_threshold", type=float, default=0.55,
                        help="Cosine threshold mapped to zero support for embedding/hybrid support.")
    parser.add_argument("--semantic_support_max_sentences", type=int, default=24,
                        help="Maximum document sentences scored for embedding/hybrid support.")
    parser.add_argument("--semantic_support_max_length", type=int, default=256,
                        help="Maximum encoder token length for embedding/hybrid support.")
    parser.add_argument("--semantic_support_pooling", type=str, default="mean",
                        choices=["mean", "cls"],
                        help="Pooling used by the semantic support encoder.")
    parser.add_argument("--semantic_support_query_instruction", type=str, default="",
                        help="Optional instruction prepended to short answer queries only.")
    parser.add_argument("--semantic_support_query_format", type=str, default="answer",
                        choices=["answer", "question_answer"],
                        help="Text used as the semantic support query.")
    parser.add_argument("--semantic_support_score_mode", type=str, default="mapped",
                        choices=["mapped", "raw", "binary"],
                        help="How to convert best cosine similarity to a support score.")

    # prune mode
    parser.add_argument("--prune_mode", type=str, default="no",
                        choices=["no", "frac", "mad"],
                        help="Pruning mode: 'no' disables pruning, 'frac' keeps top-k, 'mad' uses MAD outlier pruning.")
    parser.add_argument("--mad_lambda", type=float, default=2.5,
                        help="MAD threshold: keep score >= median - mad_lambda*MAD.")
    # Legacy: if split eps args are not set, they fall back to this value.
    parser.add_argument("--mad_eps", type=float, default=1e-6,
                        help="Legacy MAD epsilon fallback for mad_eps_prune/mad_eps_scale/mad_eps_den.")
    parser.add_argument("--mad_eps_prune", type=float, default=None,
                        help="Pruning (prune_mode=mad) degeneracy threshold: if MAD <= mad_eps_prune, keep all.")
    parser.add_argument("--mad_eps_scale", type=float, default=None,
                        help="Scaling (scale_mode=mad-continuous) degeneracy threshold: if MAD <= mad_eps_scale, disable scaling.")
    parser.add_argument("--mad_eps_den", type=float, default=None,
                        help="Scaling denominator epsilon: z=(c-median)/(MAD+mad_eps_den).")
    parser.add_argument("--scale_mad_gate_tau", type=float, default=0.0,
                        help="Optional survivor-level MAD gate for scaling: if MAD(scores_kept) <= tau after pruning, disable scaling for that round.")
    parser.add_argument("--answer_cluster_flow_control", action="store_true",
                        help="If set, preserve one representative per supported answer cluster and shrink scaling toward 1.0 when multiple supported clusters coexist.")
    parser.add_argument("--answer_cluster_support_threshold", type=float, default=0.5,
                        help="Minimum support score for treating an answer cluster as supported in answer-cluster flow control.")
    parser.add_argument("--answer_cluster_scale_shrink", type=float, default=1.0,
                        help="Shrink factor toward scale=1.0 for supported clusters when answer-cluster flow control triggers (0=no shrink, 1=full shrink).")
    parser.add_argument("--answer_cluster_min_supported_clusters", type=int, default=2,
                        help="Minimum number of supported answer clusters required to trigger answer-cluster flow control.")
    parser.add_argument("--cluster_routed_history", action="store_true",
                        help="If set, route history LoRA to each receiving agent via supported answer clusters instead of a single pooled history delta.")
    parser.add_argument("--cluster_route_mode", type=str, default="self_contrast",
                        choices=["self_only", "self_contrast"],
                        help="Routing rule used when cluster_routed_history is enabled.")
    parser.add_argument("--cluster_route_support_threshold", type=float, default=0.5,
                        help="Minimum cluster max-support required to keep a cluster in routed history injection.")
    parser.add_argument("--cluster_route_min_supported_clusters", type=int, default=2,
                        help="Minimum number of supported clusters required before routed history replaces pooled history.")
    parser.add_argument("--cluster_route_min_cluster_size", type=int, default=1,
                        help="Minimum cluster size required before a supported cluster can participate in routed history injection.")
    parser.add_argument("--cluster_route_within_scale_mode", type=str, default="weight",
                        choices=["uniform", "weight"],
                        help="How to build each cluster delta: uniform average or reusing lora_pool weights within the cluster.")
    parser.add_argument("--cluster_route_contrast_gamma", type=float, default=0.25,
                        help="Contrast mixture weight for self_contrast routing.")
    parser.add_argument("--cluster_route_fallback_mode", type=str, default="top2",
                        choices=["top1", "top2"],
                        help="Fallback routing when self cluster is unsupported under self_contrast.")

    # dataset name for dataset-specific prompt and evaluation
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Dataset name for dataset-specific prompt and evaluation (e.g., 'PopQA', 'RAMDocs'). "
                             "If not specified, will be inferred from data_path.")
    parser.add_argument(
        "--answer_mode",
        type=str,
        default="auto",
        choices=["auto", "single", "multi"],
        help="Explicitly choose single-answer or multi-answer prompt/parsing/eval branch.",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    # Infer dataset name if not specified
    from utils import infer_dataset_name
    if args.dataset_name is None:
        args.dataset_name = infer_dataset_name(args.data_path)
        print(f"[INFO] Inferred dataset name: {args.dataset_name}")
    if args.dataset_name is None:
        args.dataset_name = os.path.basename(args.data_path)
    dataset_name = args.dataset_name
    effective_answer_mode = resolve_answer_mode(args.answer_mode, dataset_name)

    # Resolve split MAD eps parameters (defaults to legacy --mad_eps).
    if args.mad_eps_prune is None:
        args.mad_eps_prune = args.mad_eps
    if args.mad_eps_scale is None:
        args.mad_eps_scale = args.mad_eps
    if args.mad_eps_den is None:
        args.mad_eps_den = args.mad_eps

    # Backward-compat fields consumed by scripts/update_index.py
    # (old CSV expects message_transport/agent_context)
    if not hasattr(args, "agent_context"):
        args.agent_context = "history"
    if not hasattr(args, "message_transport"):
        args.message_transport = _legacy_message_transport(args.agent_receive, args.final_agg_receive)

    out_base = _get_out_base_name()
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    output_path = os.path.join(log_dir, f"{out_base}.jsonl")

    run_prefix = out_base

    out_tag = f"ARecv-{args.agent_receive}_FARecv-{args.final_agg_receive}"
    if args.use_param_agent:
        out_tag += "_withParamAgent"
    if args.agent_receive in ("lora", "combine"):
        out_tag += f"_LC{args.low_conf_ratio:.2f}_LS{args.low_conf_scale:.2f}"
        out_tag += f"_HC{args.high_conf_ratio:.2f}_HS{args.high_conf_scale:.2f}"
    if args.first_inject != 0:
        out_tag += f"_FI{args.first_inject}"
    if args.scale_mode != "step":
        out_tag += f"_SCM-{args.scale_mode}"
    if args.delta_control_mode != "none":
        out_tag += f"_DC-{args.delta_control_mode}"
    if args.round_aware_scaling:
        out_tag += "_RA"
    if args.prune_mode != "no":
        out_tag += f"_PM-{args.prune_mode}"
        if args.prune_mode == "frac":
            out_tag += f"_PF{args.prune_frac:.2f}"
        if args.prune_mode == "mad":
            out_tag += f"_MADL{args.mad_lambda:.2f}"
    if args.scale_mad_gate_tau > 0:
        out_tag += f"_SG{args.scale_mad_gate_tau:.3f}"
    if args.answer_cluster_flow_control:
        out_tag += "_ACFC"
        out_tag += f"_ACT{args.answer_cluster_support_threshold:.2f}"
        out_tag += f"_ACS{args.answer_cluster_scale_shrink:.2f}"
        out_tag += f"_ACN{args.answer_cluster_min_supported_clusters}"
    if args.cluster_routed_history:
        out_tag += "_CRH"
        out_tag += f"_CRM-{args.cluster_route_mode}"
        out_tag += f"_CRT{args.cluster_route_support_threshold:.2f}"
        out_tag += f"_CRN{args.cluster_route_min_supported_clusters}"
        if args.cluster_route_min_cluster_size > 1:
            out_tag += f"_CRS{args.cluster_route_min_cluster_size}"
        out_tag += f"_CRW-{args.cluster_route_within_scale_mode}"
        if args.cluster_route_mode == "self_contrast":
            out_tag += f"_CRG{args.cluster_route_contrast_gamma:.2f}"
            if args.cluster_route_fallback_mode != "top2":
                out_tag += f"_CRF-{args.cluster_route_fallback_mode}"
        elif args.cluster_route_fallback_mode != "top2":
            out_tag += f"_CRF-{args.cluster_route_fallback_mode}"
    if args.sort_agents_by_conf:
        out_tag += "_SORT"
    if args.stop_mode != "agent_answers":
        out_tag += f"_STOP-{args.stop_mode}"
        if args.stop_mode == "cluster":
            out_tag += f"_CT{args.cluster_stable_tol:.2f}"
    if args.high_layer_only:
        out_tag += f"_HL{args.high_layer_k}"
    out_tag += f"_FINAL-{args.final_mode}"
    out_tag += f"_DS-{args.decision_scope}"
    if args.confidence_scope != "all":
        out_tag += f"_CS-{args.confidence_scope}"
    if args.score_mode != "confidence":
        out_tag += f"_SM-{args.score_mode}_B{args.reliability_beta:.2f}"
        out_tag += f"_SUP-{args.support_mode}"

    # Conflict prompt detection based on data_path (keep dataset_name for evaluation)
    data_path_base = os.path.basename(args.data_path)
    conflict_prompt = ("conflict" in data_path_base.lower())

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line) for line in f]

    model, tokenizer, generation_config = get_model(
        args.model_name,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
    )
    model = _peft_wrap(model, args)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    semantic_scorer = None
    if args.support_mode in {"embedding", "hybrid"}:
        support_device = args.semantic_support_device
        if support_device == "auto":
            primary_name = str(get_primary_device_name()).lower()
            support_device = "cuda" if "cuda" in primary_name else ("npu" if "npu" in primary_name else "cpu")
        semantic_scorer = SemanticSupportScorer(
            args.semantic_support_model,
            device=support_device,
            threshold=args.semantic_support_threshold,
            max_sentences=args.semantic_support_max_sentences,
            max_length=args.semantic_support_max_length,
            pooling=args.semantic_support_pooling,
            query_instruction=args.semantic_support_query_instruction,
            query_format=args.semantic_support_query_format,
            score_mode=args.semantic_support_score_mode,
        )

    projector = None
    need_projector = (
        (args.agent_receive in ("lora", "combine"))
        or ((args.final_mode == "agg") and (args.final_agg_receive in ("lora", "combine")))
        or (args.first_inject != 0)
    )
    if need_projector:
        if not args.projector_path:
            raise ValueError(
                "--projector_path is required when agent_receive/final_agg_receive includes 'lora' or first_inject!=0"
            )
        proj_dtype = resolve_dtype(args.projector_dtype)
        projector = build_projector(
            model,
            args.projector_path,
            args.inference_epoch,
            args.lora_rank,
            args.projector_p,
            projector_dtype=proj_dtype,
        )

    gpu_name = _detect_gpu_name()

    is_single_answer = (effective_answer_mode == "single")

    _print_meta_block(
        "RUN META (START)",
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job_name": _get_job_name(),
            "job_id": _get_job_id(),
            "workdir": os.getcwd(),
            "data_path": args.data_path,
            "dataset_name": dataset_name,
            "answer_mode": args.answer_mode,
            "effective_answer_mode": effective_answer_mode,
            "is_single_answer_dataset": is_single_answer,
            "conflict_prompt": conflict_prompt,
            "model_name": args.model_name,
            "dtype": args.dtype,
            "projector_dtype": args.projector_dtype,
            "num_rounds": args.num_rounds,
            "gpu_name": gpu_name,
            "out_base": out_base,
            "output_jsonl": output_path,
            "out_tag_full": out_tag,
            "args": vars(args),
        }
    )
    print(f"[JSONL Output] {output_path}", flush=True)

    total_em, counted = 0, 0
    total_precision, total_recall, total_f1 = 0.0, 0.0, 0.0
    reached_round3 = 0
    prev_sample_delta_messages: List[str] | None = None

    with open(output_path, "w", encoding="utf-8") as out:
        for idx in tqdm(range(len(all_data)), desc="MADAM-RAG (DyPRAG)", file=sys.stdout):
            ex = all_data[idx]
            query = ex["question"]

            raw_docs = ex.get("documents", [])
            if raw_docs and isinstance(raw_docs[0], dict) and "text" in raw_docs[0]:
                documents = [d.get("text", "") for d in raw_docs]
            else:
                documents = raw_docs

            efficiency = init_efficiency_tracker()
            reset_peak_memory_stats()
            sample_t0 = time.perf_counter()
            rec = multi_agent_debate(
                query, documents,
                model, tokenizer, generation_config,
                conflict_prompt=conflict_prompt,
                num_rounds=args.num_rounds,
                agent_receive=args.agent_receive,
                final_agg_receive=args.final_agg_receive,
                projector=projector,
                efficiency_tracker=efficiency,
                debug=args.debug,
                use_param_agent=args.use_param_agent,
                low_conf_ratio=args.low_conf_ratio,
                low_conf_scale=args.low_conf_scale,
                high_conf_ratio=args.high_conf_ratio,
                high_conf_scale=args.high_conf_scale,
                first_inject=args.first_inject,
                scale_mode=args.scale_mode,
                round_aware_scaling=args.round_aware_scaling,
                continuous_s_min=args.continuous_s_min,
                continuous_s_max=args.continuous_s_max,
                continuous_temperature=args.continuous_temperature,
                mad_temperature=args.mad_temperature,
                prune_frac=args.prune_frac,
                prune_min=args.prune_min,
                stop_mode=args.stop_mode,
                cluster_stable_tol=args.cluster_stable_tol,
                high_layer_only=args.high_layer_only,
                high_layer_k=args.high_layer_k,
                final_mode=args.final_mode,
                decision_scope=args.decision_scope,
                sort_agents_by_conf=args.sort_agents_by_conf,

                confidence_scope=args.confidence_scope,
                score_mode=args.score_mode,
                support_mode=args.support_mode,
                reliability_beta=args.reliability_beta,
                semantic_scorer=semantic_scorer,

                prune_mode=args.prune_mode,
                mad_lambda=args.mad_lambda,
                mad_eps_prune=args.mad_eps_prune,
                mad_eps_scale=args.mad_eps_scale,
                mad_eps_den=args.mad_eps_den,
                scale_mad_gate_tau=args.scale_mad_gate_tau,
                answer_cluster_flow_control=args.answer_cluster_flow_control,
                answer_cluster_support_threshold=args.answer_cluster_support_threshold,
                answer_cluster_scale_shrink=args.answer_cluster_scale_shrink,
                answer_cluster_min_supported_clusters=args.answer_cluster_min_supported_clusters,
                cluster_routed_history=args.cluster_routed_history,
                cluster_route_mode=args.cluster_route_mode,
                cluster_route_support_threshold=args.cluster_route_support_threshold,
                cluster_route_min_supported_clusters=args.cluster_route_min_supported_clusters,
                cluster_route_min_cluster_size=args.cluster_route_min_cluster_size,
                cluster_route_within_scale_mode=args.cluster_route_within_scale_mode,
                cluster_route_contrast_gamma=args.cluster_route_contrast_gamma,
                cluster_route_fallback_mode=args.cluster_route_fallback_mode,
                delta_control_mode=args.delta_control_mode,
                delta_control_seed=args.seed,
                delta_control_sample_index=idx,
                delta_control_cross_sample_messages=prev_sample_delta_messages,

                max_new_tokens_agent=args.max_new_tokens_agent,
                max_new_tokens_agg=args.max_new_tokens_agg,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,

                dataset_name=dataset_name,
                answer_mode=args.answer_mode,
            )
            used_rounds = len([k for k in rec.keys() if re.fullmatch(r"round\d+", k)])
            efficiency = finalize_efficiency_tracker(
                efficiency,
                latency_e2e_seconds=(time.perf_counter() - sample_t0),
                extra={
                    "num_documents": len(documents),
                    "avg_rounds": float(used_rounds),
                    "round3_ratio": 1.0 if "round3" in rec else 0.0,
                },
            )

            if "round3" in rec:
                reached_round3 += 1

            pred = rec.get("final_answers") or parse_aggregator_answers(
                rec.get("final_aggregation", ""),
                dataset_name,
                answer_mode=args.answer_mode,
            )
            gold = _coerce_gold_answers(ex)

            is_single_answer = (effective_answer_mode == "single")
            em = precision = recall = f1 = None
            if gold is not None:
                if is_single_answer:
                    if isinstance(pred, list):
                        pred_answer = pred[0] if pred else ""
                    else:
                        pred_answer = str(pred)
                    em = em_score_single(pred_answer, gold, dataset_name)
                    precision, recall, f1 = prf1_scores_single(pred_answer, gold, dataset_name)
                else:
                    em = em_score(pred, gold, dataset_name)
                    precision, recall, f1 = prf1_scores(pred, gold, dataset_name)
            if em is not None:
                total_em += em
                total_precision += float(precision)
                total_recall += float(recall)
                total_f1 += float(f1)
                counted += 1

            rec["pred_answers"] = pred
            rec["gold_answers"] = gold
            rec["em"] = em
            rec["precision"] = precision
            rec["recall"] = recall
            rec["f1"] = f1
            rec["index"] = idx
            rec["gpu_name"] = gpu_name
            rec["run_prefix"] = run_prefix
            rec["out_tag_full"] = out_tag
            rec["dtype"] = args.dtype
            rec["projector_dtype"] = args.projector_dtype
            rec["efficiency"] = efficiency
            if args.delta_control_mode != "none":
                final_round_key = rec.get("final_round") or rec.get("final_answer_round") or f"round{args.num_rounds}"
                prev_sample_delta_messages = list(
                    rec.get(final_round_key, {}).get("agent_outputs_text_all")
                    or rec.get(final_round_key, {}).get("agent_outputs_text")
                    or []
                )

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

            if (idx + 1) % 10 == 0:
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
            "dtype": args.dtype,
            "projector_dtype": args.projector_dtype,
            "counted": counted,
            "total_em": total_em,
            "em_percent": em_percent,
            "precision_percent": precision_avg,
            "recall_percent": recall_avg,
            "f1_percent": f1_avg,
            "round3_cases": reached_round3,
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
    print(f"[Round3] {reached_round3}/{len(all_data)} cases reached round3 (did not stop by round2).")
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
    torch.set_grad_enabled(False)
    main()
