# Adopted from PRAG: https://github.com/oneal2000/PRAG
# Add our implementaion of DyPRAG
import os
import re
import json
import time
from pathlib import Path
import torch
import string
import numpy as np
import torch.nn as nn
from collections import Counter
from typing import List, Union, Tuple, Dict, Any, Optional
from transformers import AutoTokenizer
from models.modeling_qwen2 import Qwen2ForCausalLM
from models.modeling_llama import LlamaForCausalLM

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None
# from root_dir_path import ROOT_DIR
# from prompt_template import get_prompt

# DATA_ROOT_DIR = os.path.join(ROOT_DIR, "data_aug")

# ============================================================================
# UNUSED: Legacy BaseDataset class from PRAG
# Kept for reference but not used in current codebase
# ============================================================================
# class BaseDataset:
#     @classmethod
#     def normalize_answer(cls, s):
#         def remove_articles(text):
#             return re.sub(r'\b(a|an|the)\b', ' ', text)
#         def white_space_fix(text):
#             return ' '.join(text.split())
#         def remove_punc(text):
#             exclude = set(string.punctuation)
#             return ''.join(ch for ch in text if ch not in exclude)
#         def lower(text):
#             return text.lower()
#         return white_space_fix(remove_articles(remove_punc(lower(s))))
#
#     @classmethod
#     def exact_match_score(
#         cls,
#         prediction: str,
#         ground_truth: Union[str, List[str]],
#         ground_truth_id: Union[str, List[str]] = None
#     ):
#         ground_truths = {ground_truth} if isinstance(ground_truth, str) else set(ground_truth)
#         if ground_truth_id and isinstance(ground_truth_id, str):
#             ground_truths.update(cls.get_all_alias(ground_truth_id))
#
#         correct = np.max([int(cls.normalize_answer(prediction) == cls.normalize_answer(gt)) for gt in ground_truths])
#         return {'correct': correct, 'incorrect': 1 - correct}
#
#     @classmethod
#     def f1_score(
#         cls,
#         prediction: str,
#         ground_truth: Union[str, List[str]],
#         ground_truth_id: Union[str, List[str]] = None
#     ):
#         ground_truths = {ground_truth} if isinstance(ground_truth, str) else set(ground_truth)
#         if ground_truth_id and isinstance(ground_truth_id, str):
#             ground_truths.update(cls.get_all_alias(ground_truth_id))
#
#         final_metric = {'f1': 0, 'precision': 0, 'recall': 0}
#         for ground_truth in ground_truths:
#             normalized_prediction = cls.normalize_answer(prediction)
#             normalized_ground_truth = cls.normalize_answer(ground_truth)
#             if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
#                 continue
#             if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
#                 continue
#             prediction_tokens = normalized_prediction.split()
#             ground_truth_tokens = normalized_ground_truth.split()
#             common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
#             num_same = sum(common.values())
#             if num_same == 0:
#                 continue
#
#             precision = 1.0 * num_same / len(prediction_tokens)
#             recall = 1.0 * num_same / len(ground_truth_tokens)
#             f1 = (2 * precision * recall) / (precision + recall)
#             for k in ['f1', 'precision', 'recall']:
#                 final_metric[k] = max(eval(k), final_metric[k])
#         return final_metric

# ============================================================================
# UNUSED: Legacy data loading functions from PRAG
# Kept for reference but not used in current codebase
# ============================================================================
# def load_ragtruth(data_name, data_type):
#     data_dir = os.path.join(ROOT_DIR, "data", data_name, "source_info.jsonl")
#     data_list = []
#     with open(data_dir, "r") as f:
#         for line in f:
#             data = json.loads(line)
#             if data["task_type"] == data_type:
#                 data_list.append(data)
#     return data_list
#
#
# def load_data(data_name, data_type, model_name, data_dir=None):
#     solve_dataset = []
#     if data_dir is None:
#         data_dir = DATA_ROOT_DIR
#     print(f"Load data_dir: {data_dir}")
#     input_dir = os.path.join(data_dir, data_name, model_name)
#     print(f"Loading data from {input_dir}")
#     files = [f for f in os.listdir(input_dir)]
#
#     if len(files) > 1: # more types in dataset
#         if data_type == "total": # merge all types to total
#             all_data = {}
#             for filename in files:
#                 with open(os.path.join(input_dir, filename), "r") as fin:
#                     all_data[filename] = json.load(fin)
#             total_data = []
#             idx = {filename: 0 for filename in files}
#             for data in all_data["total.json"]:
#                 typ = data["type"] + ".json"
#                 if idx[typ] == len(all_data[typ]):
#                     break
#                 aim_data = all_data[typ][idx[typ]]
#                 assert aim_data["question"] == data["question"]
#                 idx[typ] += 1
#                 total_data.append(aim_data)
#             return [["total.json", total_data]]
#         for filename in files:
#             if filename != "total.json":
#                 with open(os.path.join(input_dir, filename), "r") as fin:
#                     solve_dataset.append((filename, json.load(fin)))
#         if data_type is None:
#             return solve_dataset
#         else:
#             data_type = data_type + ".json"
#             if data_type not in [v[0] for v in solve_dataset]:
#                 raise ValueError(f"Invalid {data_type} in Dataset {data_name}")
#             tmp = []
#             for filename, dataset in solve_dataset:
#                 if filename == data_type:
#                     tmp.append((filename, dataset))
#             return tmp
#     else:
#         with open(os.path.join(input_dir, "total.json"), "r") as fin:
#             solve_dataset.append(("total.json", json.load(fin)))
#         return solve_dataset


def get_model_path(model_name):
    models_dir = Path(__file__).resolve().parent.parent / "models"
    return str(models_dir / model_name)

def get_attributes(x: nn.Module, attributes: str):
    """
    gets a list of period-separated attributes
    i.e get_attributes(model, 'transformer.encoder.layer')
        should return the same as model.transformer.encoder.layer
    """
    for attr in attributes.split("."):
        x = getattr(x, attr)
    return x

def get_model_class(model_name):
    """
    Get the modified model class based on model name
    """
    model_classes = {
        'llama': LlamaForCausalLM,
        'qwen': Qwen2ForCausalLM,
    }
    for prefix, model_class in model_classes.items():
        if prefix in model_name.lower():
            return model_class
    raise ValueError(f"Invalid model name: {model_name}")


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and bool(torch.npu.is_available())


def get_primary_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_npu_available():
        return torch.device("npu")
    return torch.device("cpu")


def _is_bf16_supported_on_active_device() -> bool:
    if torch.cuda.is_available():
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    if is_npu_available():
        if hasattr(torch.npu, "is_bf16_supported"):
            try:
                return bool(torch.npu.is_bf16_supported())
            except Exception:
                pass
        try:
            probe = torch.ones(1, device="npu")
            _ = probe.to(torch.bfloat16)
            return True
        except Exception:
            return False
    return False


def clear_device_cache():
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return
    if is_npu_available() and hasattr(torch.npu, "empty_cache"):
        try:
            torch.npu.empty_cache()
        except Exception:
            pass


def synchronize_device():
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return
    if is_npu_available() and hasattr(torch.npu, "synchronize"):
        try:
            torch.npu.synchronize()
        except Exception:
            pass


def reset_peak_memory_stats():
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return
    if is_npu_available() and hasattr(torch.npu, "reset_peak_memory_stats"):
        try:
            torch.npu.reset_peak_memory_stats()
        except Exception:
            pass


def get_peak_memory_gb() -> Optional[float]:
    if torch.cuda.is_available():
        try:
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        except Exception:
            return None
    if is_npu_available() and hasattr(torch.npu, "max_memory_allocated"):
        try:
            return float(torch.npu.max_memory_allocated() / (1024 ** 3))
        except Exception:
            return None
    return None


def count_text_tokens(tokenizer, text: Optional[str]) -> int:
    if tokenizer is None or text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    try:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded.get("input_ids", encoded)
        return int(len(ids))
    except Exception:
        try:
            return int(len(tokenizer.encode(text, add_special_tokens=False)))
        except Exception:
            return 0


def init_efficiency_tracker() -> Dict[str, Any]:
    return {
        "prompt_tokens_total": 0,
        "completion_tokens_total": 0,
        "tokens_total": 0,
        "model_calls": 0,
        "generation_calls": 0,
        "generation_time_seconds": 0.0,
        "latency_e2e_seconds": None,
        "overhead_time_seconds": None,
        "peak_memory_gb": None,
        "phase_time_seconds": {},
    }


def update_efficiency_generation(
    tracker: Optional[Dict[str, Any]],
    tokenizer,
    *,
    prompt_text: str,
    response_text: str,
    elapsed_seconds: float,
):
    if tracker is None:
        return
    prompt_tokens = count_text_tokens(tokenizer, prompt_text)
    completion_tokens = count_text_tokens(tokenizer, response_text)
    tracker["prompt_tokens_total"] += int(prompt_tokens)
    tracker["completion_tokens_total"] += int(completion_tokens)
    tracker["tokens_total"] = int(tracker["prompt_tokens_total"] + tracker["completion_tokens_total"])
    tracker["model_calls"] += 1
    tracker["generation_calls"] += 1
    tracker["generation_time_seconds"] += float(elapsed_seconds)
    update_efficiency_peak_memory(tracker)


def update_efficiency_phase(
    tracker: Optional[Dict[str, Any]],
    phase_name: str,
    elapsed_seconds: float,
):
    if tracker is None:
        return
    phase = tracker.setdefault("phase_time_seconds", {})
    phase[phase_name] = float(phase.get(phase_name, 0.0) + float(elapsed_seconds))
    update_efficiency_peak_memory(tracker)


def update_efficiency_peak_memory(tracker: Optional[Dict[str, Any]]):
    if tracker is None:
        return
    peak = get_peak_memory_gb()
    if peak is None:
        return
    prev = tracker.get("peak_memory_gb")
    tracker["peak_memory_gb"] = float(max(prev, peak) if prev is not None else peak)


def finalize_efficiency_tracker(
    tracker: Optional[Dict[str, Any]],
    *,
    latency_e2e_seconds: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    tracker = dict(tracker or {})
    if "phase_time_seconds" not in tracker:
        tracker["phase_time_seconds"] = {}

    if latency_e2e_seconds is not None:
        tracker["latency_e2e_seconds"] = float(latency_e2e_seconds)

    gen_time = float(tracker.get("generation_time_seconds", 0.0))
    e2e = tracker.get("latency_e2e_seconds")
    if e2e is not None:
        tracker["overhead_time_seconds"] = float(max(float(e2e) - gen_time, 0.0))
    else:
        tracker["overhead_time_seconds"] = None

    model_calls = int(tracker.get("model_calls", 0))
    if model_calls > 0:
        tracker["avg_prompt_tokens_per_call"] = float(tracker.get("prompt_tokens_total", 0) / model_calls)
        tracker["avg_completion_tokens_per_call"] = float(tracker.get("completion_tokens_total", 0) / model_calls)
    else:
        tracker["avg_prompt_tokens_per_call"] = 0.0
        tracker["avg_completion_tokens_per_call"] = 0.0

    if extra:
        tracker.update(extra)
    return tracker


def get_primary_device_name() -> str:
    if torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "cuda"
    if is_npu_available():
        if hasattr(torch.npu, "get_device_name"):
            try:
                return str(torch.npu.get_device_name(0))
            except Exception:
                pass
        return "npu"
    return "cpu"


def parse_dtype(dtype: str) -> torch.dtype:
    """Parse user-facing dtype strings into torch dtypes.

    Supported values: fp32/float32, bf16/bfloat16.
    """
    if dtype is None:
        return torch.float32
    d = str(dtype).strip().lower()
    if d in {"fp32", "float32", "f32"}:
        return torch.float32
    if d in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype}. Use fp32 or bf16.")


def resolve_dtype(dtype: str) -> torch.dtype:
    """Resolve dtype string to a torch dtype, with best-effort HW capability checks."""
    torch_dtype = parse_dtype(dtype)
    if torch_dtype is torch.bfloat16:
        if not _is_bf16_supported_on_active_device():
            print("[WARN] bf16 requested but unsupported on current device; falling back to fp32.")
            torch_dtype = torch.float32
    return torch_dtype


def get_model(model_name, max_new_tokens=20, dtype: str = "fp32"):
    model_path = get_model_path(model_name)
    model_class = get_model_class(model_name)
    torch_dtype = resolve_dtype(dtype)
    target_device = get_primary_device()
    load_kwargs = dict(
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        #attn_implementation="flash_attention_2"
    )
    if target_device.type == "cuda":
        load_kwargs["device_map"] = "auto"

    model = model_class.from_pretrained(model_path, **load_kwargs)
    if target_device.type != "cuda":
        model = model.to(target_device)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    generation_config = dict(
        num_beams=1, 
        do_sample=False,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        
    )
    return model, tokenizer, generation_config

# -------------------------------- for augmentation ----------------------------------------

def model_generate(prompt, model, tokenizer, generation_config):
    messages = [{
        'role': 'user', 
        'content': prompt,
    }]
    input_ids = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True
    )
    input_len = len(input_ids)
    input_ids = torch.tensor(input_ids).unsqueeze(0).to(model.device)
    output = model.generate(
        input_ids, 
        attention_mask = torch.ones(input_ids.shape).to(model.device),
        **generation_config
    )
    output = output.sequences[0][input_len:]
    text = tokenizer.decode(output, skip_special_tokens=True)
    return text

# ------------------------------------------------------------------------------------

# ============================================================================
# UNUSED: Legacy utility functions from PRAG
# Kept for reference but not used in current codebase
# ============================================================================
# def read_complete(filepath):
#     try:
#         with open(filepath, "r") as fin:
#             data = json.load(fin)
#         return data, len(data)
#     except:
#         return [], 0
#
#
# def evaluate(pred, ground_truth, with_cot=False):
#     if not with_cot:
#         pred = pred.strip()
#         stop_list = [".", "\n", ","]
#         for stop in stop_list:
#             end_pos = pred.find(stop)
#             if end_pos != -1:
#                 pred = pred[:end_pos].strip()
#     else:
#         if "the answer is" in pred:
#             pred = pred[pred.find("the answer is") + len("the answer is"):]
#         pred = pred.strip()
#         stop_list = [".", "\n", ","]
#         for stop in stop_list:
#             end_pos = pred.find(stop)
#             if end_pos != -1:
#                 pred = pred[:end_pos].strip()
#
#     em = BaseDataset.exact_match_score(
#         prediction=pred,
#         ground_truth=ground_truth,
#     )["correct"]
#     f1_score = BaseDataset.f1_score(
#         prediction=pred,
#         ground_truth=ground_truth,
#     )
#     f1, prec, recall = f1_score["f1"], f1_score["precision"], f1_score["recall"]
#     return {
#         "eval_predict": pred,
#         "em": str(em),
#         "f1": str(f1),
#         "prec": str(prec),
#         "recall": str(recall),
#     }
#
#
# def predict(model, tokenizer, generation_config, question, with_cot, passages = None):
#     model.eval()
#     input_ids = get_prompt(
#         tokenizer,
#         question,
#         passages = passages,
#         with_cot = with_cot)
#     input_len = len(input_ids)
#     input_ids = torch.tensor(input_ids).unsqueeze(0).to(model.device)
#     with torch.no_grad():
#         output = model.generate(
#             input_ids,
#             attention_mask = torch.ones(input_ids.shape).to(model.device),
#             **generation_config)
#     output = output.sequences[0][input_len:]
#     text = tokenizer.decode(output, skip_special_tokens=True)
#     return text


# -------------------------------- for DyPRAG Injection----------------------------------------
def delta_inject(model, adapter_weights):
    """
    Injects delta weights into the model's layers.
    
    Args:
        model: The model to inject deltas into.
        adapter_weights: A dictionary containing the delta weights.
    """
    modules = sorted(set(".".join(k.split(".")[:-2]) for k in adapter_weights.keys()))

    # Best-effort atomic injection: if a later module fails (shape mismatch / bad path),
    # roll back any deltas we already set to avoid leaking partial deltas into later calls.
    touched = []  # list of (module_obj, had_delta, old_delta)
    try:
        for module in modules:
            m = get_attributes(model, module)
            had_delta = hasattr(m, "delta")
            old_delta = getattr(m, "delta", None) if had_delta else None

            lora_A = adapter_weights[module + ".lora_A.weight"]
            lora_B = adapter_weights[module + ".lora_B.weight"]
            # Calculate delta in fp32 for stability, then cast to the target module's weight dtype.
            delta = lora_B.to(torch.float32) @ lora_A.to(torch.float32)
            if hasattr(m, "weight") and m.weight is not None:
                target_dtype = m.weight.dtype
                target_device = m.weight.device
            else:
                target_dtype = torch.float32
                target_device = delta.device

            setattr(m, "delta", delta.to(device=target_device, dtype=target_dtype))
            touched.append((m, had_delta, old_delta))
    except Exception:
        for m, had_delta, old_delta in reversed(touched):
            try:
                if had_delta:
                    setattr(m, "delta", old_delta)
                else:
                    if hasattr(m, "delta"):
                        delattr(m, "delta")
            except Exception:
                pass
        raise
                
def delta_remove(model, adapter_weights):
    """
    Removes delta weights from the model's layers.

    Args:
        model: The model to remove deltas from.
        adapter_weights: A dictionary containing the delta weights.
    """
    modules = set(".".join(k.split(".")[:-2]) for k in adapter_weights.keys())
    for module in modules:
        try:
            m = get_attributes(model, module)
        except Exception:
            # Best-effort cleanup: if the model structure doesn't match the adapter keys,
            # we don't want cleanup to mask the original error.
            continue
        if hasattr(m, "delta"):
            delattr(m, "delta")

def get_attributes(x: nn.Module, attributes: str):
    """
    gets a list of period-separated attributes
    i.e get_attributes(model, 'transformer.encoder.layer')
        should return the same as model.transformer.encoder.layer
    """
    for attr in attributes.split("."):
        x = getattr(x, attr)
    return x


# -------------------------------- Unified Evaluation Functions ----------------------------------------

def normalize_answer(s):
    """Normalize answer string by removing articles, punctuation, and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_score(pred_answers, gold_answers, dataset_name=None):
    """
    Compute Exact Match score for multi-answer datasets.

    For single-answer datasets, use em_score_single() instead.

    Args:
        pred_answers: List of predicted answers
        gold_answers: List of gold answers
        dataset_name: Optional dataset name (kept for backward compatibility, not used)

    Returns:
        1 if exact match (P == G), 0 otherwise

    Logic:
        Uses exact set equality (P == G) for multi-answer questions.
    """
    P = {normalize_answer(x) for x in (pred_answers or [])}
    G = {normalize_answer(x) for x in (gold_answers or [])}

    # Multi-answer datasets use exact set equality
    return int(P == G)


def _token_f1(pred: str, gold: str):
    """Compute token-level F1 between two strings."""
    np_ = normalize_answer(pred or "")
    ng_ = normalize_answer(gold or "")

    special = {"conflict", "unknown"}
    if np_ in special or ng_ in special:
        if np_ == ng_:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    pred_toks = np_.split()
    gold_toks = ng_.split()
    if len(pred_toks) == 0 and len(gold_toks) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_toks) == 0 or len(gold_toks) == 0:
        return 0.0, 0.0, 0.0

    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


def prf1_scores(pred_answers, gold_answers, dataset_name=None):
    """
    Compute Precision, Recall, F1 scores for multi-answer datasets using one-to-one greedy matching.

    For single-answer datasets, use prf1_scores_single() instead.

    Algorithm:
    1. Compute token-level F1 for all (pred, gold) pairs
    2. Sort pairs by F1 in descending order
    3. Greedily select highest F1 pairs, ensuring each pred and gold is matched at most once
    4. Precision = average token-precision of matched preds
    5. Recall = average token-recall of matched golds
    6. F1 = 2 × P × R / (P + R)

    Advantages:
    - Prevents synonyms from repeatedly matching the same gold
    - More strict and fair
    - Approximates Hungarian matching (globally optimal)

    Args:
        pred_answers: List of predicted answers
        gold_answers: List of gold answers
        dataset_name: Optional dataset name (kept for backward compatibility, not used)

    Returns:
        Tuple of (precision, recall, f1)

    Note:
        This implementation uses one-to-one greedy matching, which is more strict than
        the many-to-one matching used by some benchmarks (e.g., SQuAD, HotpotQA).
        See experiments/active/2026-01-23-multi-answer-f1-scoring-issues.md for details.
    """
    P_raw = [str(x).strip() for x in (pred_answers or []) if str(x).strip()]
    G_raw = [str(x).strip() for x in (gold_answers or []) if str(x).strip()]

    def uniq(seq):
        seen = set()
        out = []
        for s in seq:
            k = normalize_answer(s)
            if k and k not in seen:
                seen.add(k)
                out.append(s)
        return out

    P = uniq(P_raw)
    G = uniq(G_raw)

    if not P and not G:
        return 1.0, 1.0, 1.0
    if not P and G:
        return 0.0, 0.0, 0.0
    if P and not G:
        return 0.0, 0.0, 0.0

    # Build all candidate pairs with their scores
    pairs = []
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            prec, rec, f1 = _token_f1(p, g)
            if f1 > 0.0:
                pairs.append((f1, prec, rec, i, j))

    # Greedy one-to-one matching by highest F1
    pairs.sort(reverse=True, key=lambda x: x[0])
    matched_pred = set()
    matched_gold = set()

    pred_prec = [0.0] * len(P)  # Unmatched preds contribute 0 precision
    gold_rec = [0.0] * len(G)   # Unmatched golds contribute 0 recall

    for f1, prec, rec, i, j in pairs:
        if i in matched_pred or j in matched_gold:
            continue
        matched_pred.add(i)
        matched_gold.add(j)
        pred_prec[i] = prec
        gold_rec[j] = rec

    precision = sum(pred_prec) / len(P)
    recall = sum(gold_rec) / len(G)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


# ============================================================================
# Dataset Classification Functions (Phase 0 - Step 0.1)
# ============================================================================

def is_single_answer_dataset(dataset_name: str) -> bool:
    """
    判断是否为单答案数据集

    Args:
        dataset_name: 数据集名称（如 "PopQA", "RAMDocs"）

    Returns:
        True 如果是单答案数据集，False 否则
    """
    if dataset_name is None:
        return False
    dataset_lower = dataset_name.lower()
    # Keep the QACC >=2-answer subsets on the multi-answer branch.
    if "qacc" in dataset_lower and "multianswer2plus" in dataset_lower:
        return False
    return any(x in dataset_lower for x in ["popqa", "hotpotqa", "2wikimultihopqa", "triviaqa", "qacc"])


ANSWER_MODE_CHOICES = ("auto", "single", "multi")


def resolve_answer_mode(answer_mode: Optional[str] = "auto", dataset_name: str = None) -> str:
    """
    Resolve the answer branch selection.

    - auto: infer from dataset_name for backward compatibility
    - single: force single-answer branch
    - multi: force multi-answer branch
    """
    mode = str(answer_mode or "auto").strip().lower()
    if mode not in ANSWER_MODE_CHOICES:
        raise ValueError(f"answer_mode must be one of {ANSWER_MODE_CHOICES}, got {answer_mode!r}")
    if mode == "auto":
        return "single" if is_single_answer_dataset(dataset_name) else "multi"
    return mode


def use_single_answer_branch(dataset_name: str = None, answer_mode: Optional[str] = "auto") -> bool:
    return resolve_answer_mode(answer_mode=answer_mode, dataset_name=dataset_name) == "single"


def is_conflict_dataset(dataset_name: str) -> bool:
    """
    判断是否为冲突检测数据集

    Args:
        dataset_name: 数据集名称

    Returns:
        True 如果是冲突检测数据集，False 否则
    """
    if dataset_name is None:
        return False
    return "conflict" in dataset_name.lower()


# ============================================================================
# Dataset Name Inference (Phase 0 - Step 0.4)
# ============================================================================

def infer_dataset_name(data_path: str) -> str:
    """
    从数据路径推断数据集名称

    Args:
        data_path: 数据文件路径

    Returns:
        数据集名称（如 "PopQA", "RAMDocs"）或 None
    """
    if not data_path:
        return None

    # IMPORTANT: infer from filename, not full path, to avoid accidentally matching
    # the repository directory name (e.g., ".../RAMDocs/...") for every dataset.
    path_lower = os.path.basename(data_path).lower()
    if "popqa" in path_lower:
        return "PopQA"
    elif "triviaqa" in path_lower:
        return "TriviaQA"
    elif "hotpotqa" in path_lower:
        return "HotpotQA"
    elif "2wikimultihopqa" in path_lower:
        return "2WikiMultiHopQA"
    elif "qacc" in path_lower:
        return "QACC"
    elif "ambigdocs" in path_lower:
        return "Ambigdocs"
    elif "faitheval" in path_lower:
        return "FaithEval"
    elif "conflict" in path_lower:
        return "Conflict"
    elif "ramdocs" in path_lower:
        return "RAMDocs"
    else:
        return None


# ============================================================================
# Single-Answer Scoring Functions (Phase 0 - Step 0.3)
# Using DyPRAG's max-matching approach for single-answer datasets
# ============================================================================

def em_score_single(pred_answer: str, gold_answers: List[str], dataset_name: str = None) -> int:
    """
    单答案精确匹配得分（使用 DyPRAG 的最大匹配方式）

    对于单答案数据集，预测答案只要匹配任意一个标准答案即可算作正确。
    这与 DyPRAG 项目的 exact_match_score 方法一致。

    Args:
        pred_answer: 预测的单个答案
        gold_answers: 标准答案列表
        dataset_name: 数据集名称（保留用于未来扩展）

    Returns:
        1 如果匹配任意一个标准答案，0 否则
    """
    pred_norm = normalize_answer(pred_answer)
    for gold in gold_answers:
        if pred_norm == normalize_answer(gold):
            return 1
    return 0


def prf1_scores_single(pred_answer: str, gold_answers: List[str], dataset_name: str = None) -> Tuple[float, float, float]:
    """
    单答案 PRF1 得分（使用 DyPRAG 的最大匹配方式）

    对于单答案数据集，计算预测答案与所有标准答案的 token-level F1，
    然后取最大值。这与 DyPRAG 项目的 f1_score 方法一致。

    Args:
        pred_answer: 预测的单个答案
        gold_answers: 标准答案列表
        dataset_name: 数据集名称（保留用于未来扩展）

    Returns:
        (precision, recall, f1) 元组
    """
    pred_norm = normalize_answer(pred_answer)

    # 特殊值处理
    if pred_norm in ['yes', 'no', 'noanswer', 'unknown', 'conflict']:
        for gold in gold_answers:
            if pred_norm == normalize_answer(gold):
                return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    # 对所有标准答案取最大 F1
    best_precision = 0.0
    best_recall = 0.0
    best_f1 = 0.0

    for gold in gold_answers:
        gold_norm = normalize_answer(gold)

        # 特殊值处理
        if gold_norm in ['yes', 'no', 'noanswer']:
            if pred_norm != gold_norm:
                continue

        # Token-level F1
        pred_tokens = pred_norm.split()
        gold_tokens = gold_norm.split()

        if not pred_tokens or not gold_tokens:
            continue

        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            continue

        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_precision = precision
            best_recall = recall

    return best_precision, best_recall, best_f1


# ============================================================================
# Answer Parsing Functions (Phase 0 - Step 0.2)
# ============================================================================

def _split_answer_expl(resp: str) -> Tuple[str, str]:
    """
    Split agent response into answer and explanation parts.

    Handles formats like:
    - "Answer: xxx. Explanation: yyy"
    - "Explanation: yyy. Answer: xxx"
    - "Answer: xxx" (no explanation)
    - Plain text (treated as answer)

    Args:
        resp: Agent response text

    Returns:
        Tuple of (answer, explanation)
    """
    lower_resp = resp.lower()

    ans_idx = lower_resp.find("answer:")
    expl_idx = lower_resp.find("explanation:")

    ans = ""
    expl = ""

    if ans_idx == -1:
        ans = resp.strip()
        return ans, ""

    ans_start = ans_idx + len("answer:")

    if expl_idx != -1:
        if expl_idx > ans_idx:
            ans = resp[ans_start:expl_idx].strip()
            expl = resp[expl_idx + len("explanation:"):].strip()
        else:
            expl = resp[expl_idx + len("explanation:"):ans_idx].strip()
            ans = resp[ans_start:].strip()
    else:
        ans = resp[ans_start:].strip()

    return ans, expl


def _clean_answers(answers: List[str], max_answers: int = 10) -> List[str]:
    """
    Clean answer list by removing empty strings, deduplicating, and limiting count.

    Args:
        answers: List of answer strings
        max_answers: Maximum number of answers to keep (default: 10)

    Returns:
        Cleaned list of answers
    """
    cleaned = []
    seen = set()

    for ans in answers:
        ans = ans.strip()
        if not ans:
            continue
        if ans in seen:
            continue
        seen.add(ans)
        cleaned.append(ans)
        if len(cleaned) >= max_answers:
            break

    return cleaned


# ============================================================================
# Unified Answer Parsing Functions (Recommended)
# ============================================================================

def parse_answer_single(text: str, dataset_name: str = None) -> str:
    """
    Unified single-answer parser supporting all formats.

    Combines functionality from parse_baseline_answer_single and
    parse_aggregator_answers_single to support maximum format coverage.

    Supported formats:
    1. "the answer is xxx" prefix (baseline style)
    2. Punctuation truncation: "xxx." → "xxx" (baseline style)
    3. "Answer: xxx" format (aggregator style)
    4. "Answer: xxx. Explanation: yyy" format (aggregator style)
    5. Special values: conflict, unknown (aggregator style)
    6. Plain text fallback

    Args:
        text: Model output text
        dataset_name: Optional dataset name (for future extensions)

    Returns:
        Single answer string
    """
    if not text:
        return ""

    resp = text.strip()
    low = resp.lower().strip().rstrip(" .!?\n\t\r\"'`")

    # Handle special values (aggregator style)
    if low in {"conflict", "unknown"}:
        return low

    # Try "Answer: xxx" format first (aggregator style)
    m = re.search(r'Answer\s*:\s*([^\n\.]+)', resp, flags=re.I)
    if m:
        answer = m.group(1).strip()
        if answer:
            return answer

    # Handle "the answer is" prefix (baseline style)
    if "the answer is" in low:
        resp = resp[low.find("the answer is") + len("the answer is"):].strip()

    # Truncate at first punctuation (baseline style)
    stop_list = [".", "\n", ","]
    for stop in stop_list:
        end_pos = resp.find(stop)
        if end_pos != -1:
            resp = resp[:end_pos].strip()
            break

    # If we still have content, return it
    if resp:
        return resp

    # Final fallback: use _split_answer_expl (aggregator style)
    ans, _ = _split_answer_expl(text)
    return ans if ans else ""


def parse_answer_multi(text: str, dataset_name: str = None) -> List[str]:
    """
    Unified multi-answer parser supporting all formats.

    Based on parse_aggregator_answers_multi with maximum format coverage.

    Supported formats:
    1. JSON: {"answers": ["a", "b"]}
    2. List format: All Correct Answers: ["a", "b"]
    3. Simple list: ["a", "b"]
    4. Simple format: Answer: xxx
    5. Agent format: Answer: xxx. Explanation: yyy
    6. Special values: conflict, unknown
    7. Comma-separated fallback

    Args:
        text: Model output text
        dataset_name: Optional dataset name (for future extensions)

    Returns:
        List of answer strings
    """
    if not text:
        return []

    txt = str(text).strip()
    low = txt.lower().strip().rstrip(" .!?\n\t\r\"'`")

    # Handle special values
    if low in {"conflict", "unknown"}:
        return [low]

    # Try JSON format: {"answers": ["a", "b"]}
    try:
        m = re.search(r'\{[^{}]*"answers"\s*:\s*\[[^\]]*\][^{}]*\}', text, flags=re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answers" in obj and isinstance(obj["answers"], list):
                answers = [str(a).strip() for a in obj["answers"] if isinstance(a, str)]
                return _clean_answers(answers)
    except json.JSONDecodeError:
        pass

    # Try list format: All Correct Answers: ["a", "b"]
    m = re.search(r'All\s*Correct\s*Answers\s*:\s*\[(.*?)\]', text, flags=re.I | re.S)
    if m:
        inside = m.group(1)
        try:
            answers = [str(x).strip() for x in json.loads("[" + inside + "]")]
            return _clean_answers(answers)
        except json.JSONDecodeError:
            answers = [p.strip(" '\"\n. ") for p in inside.split(",") if p.strip()]
            return _clean_answers(answers)

    # Try simple list format: ["a", "b"]
    try:
        m = re.search(r'\[(.*?)\]', text, flags=re.S)
        if m:
            inside = m.group(1)
            answers = [str(x).strip() for x in json.loads("[" + inside + "]")]
            return _clean_answers(answers)
    except (json.JSONDecodeError, ValueError):
        pass

    # Try simple format: Answer: xxx
    m = re.search(r'Answer\s*:\s*([^\n\.]+)', text, flags=re.I)
    if m:
        answer = m.group(1).strip()
        if answer:
            # Check if it contains comma-separated answers
            if "," in answer:
                answers = [a.strip() for a in answer.split(",") if a.strip()]
                return _clean_answers(answers)
            return [answer]

    # Try agent format: Answer: xxx. Explanation: yyy
    ans, _ = _split_answer_expl(text)
    if ans:
        return [ans]

    # Final fallback: comma-separated
    answers = [a.strip() for a in text.split(",") if a.strip()]
    if answers:
        return _clean_answers(answers)

    return []


# ============================================================================
# Legacy Answer Parsing Functions (For backward compatibility)
# These functions are kept for compatibility but parse_answer_single/multi
# are recommended for new code.
# ============================================================================

def parse_baseline_answer_single(response: str) -> str:
    """
    Parse single answer from baseline method response.

    For single-answer datasets (PopQA, HotpotQA, 2WikiMultiHopQA):
    - Extract first answer before punctuation (., \n, ,)
    - Handle "the answer is" prefix if present

    Args:
        response: Model response text

    Returns:
        Single answer string
    """
    resp = response.strip()

    # Handle "the answer is" prefix
    lower_resp = resp.lower()
    if "the answer is" in lower_resp:
        resp = resp[lower_resp.find("the answer is") + len("the answer is"):].strip()

    # Truncate at first punctuation
    stop_list = [".", "\n", ","]
    for stop in stop_list:
        end_pos = resp.find(stop)
        if end_pos != -1:
            resp = resp[:end_pos].strip()
            break

    return resp


def parse_baseline_answer_multi(response: str) -> List[str]:
    """
    Parse multiple answers from baseline method response.

    For multi-answer datasets (RAMDocs, Ambigdocs, FaithEval):
    - Try JSON format: {"answers": ["a", "b"]}
    - Try list format: ["a", "b"]
    - Fallback: split by comma

    Args:
        response: Model response text

    Returns:
        List of answer strings
    """
    import json
    import re

    resp = response.strip()

    # Try JSON format with "answers" key
    try:
        m = re.search(r'\{[^{}]*"answers"\s*:\s*\[[^\]]*\][^{}]*\}', resp, flags=re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answers" in obj and isinstance(obj["answers"], list):
                answers = [str(a).strip() for a in obj["answers"] if isinstance(a, str)]
                return _clean_answers(answers)
    except json.JSONDecodeError:
        pass

    # Try list format: ["a", "b"]
    try:
        m = re.search(r'\[(.*?)\]', resp, flags=re.S)
        if m:
            inside = m.group(1)
            answers = [str(x).strip() for x in json.loads("[" + inside + "]")]
            return _clean_answers(answers)
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: split by comma
    answers = [a.strip() for a in resp.split(",") if a.strip()]
    return _clean_answers(answers)


def parse_aggregator_answers_single(agg_text: str) -> str:
    """
    Parse single answer from aggregator output (for single-answer datasets).

    Handles formats:
    - "Answer: xxx"
    - "Answer: xxx. Explanation: yyy"
    - Plain text

    Args:
        agg_text: Aggregator output text

    Returns:
        Single answer string
    """
    if not agg_text:
        return ""

    txt = str(agg_text).strip()
    low = txt.lower().strip()
    low = low.rstrip(" .!?\n\t\r\"'`")

    # Handle special values
    if low in {"conflict", "unknown"}:
        return low

    # Try "Answer: xxx" format
    m = re.search(r'Answer\s*:\s*([^\n\.]+)', txt, flags=re.I)
    if m:
        answer = m.group(1).strip()
        if answer:
            return answer

    # Fallback: use _split_answer_expl
    ans, _ = _split_answer_expl(txt)
    return ans if ans else ""


def parse_aggregator_answers_multi(agg_text: str) -> List[str]:
    """
    Parse multiple answers from aggregator output (for multi-answer datasets).

    Handles formats:
    1. JSON: {"answers": ["a", "b"]}
    2. List format: All Correct Answers: ["a", "b"]
    3. Simple format: Answer: xxx
    4. Agent format: Answer: xxx. Explanation: yyy

    Args:
        agg_text: Aggregator output text

    Returns:
        List of answer strings
    """
    import json
    import re

    if not agg_text:
        return []

    txt = str(agg_text).strip()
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

    ans, _ = _split_answer_expl(agg_text)
    if ans:
        return [ans]

    return []


# ============================================================================
# General Utility Functions (Phase 0 - Step 0.5)
# ============================================================================

def _get_job_id() -> str:
    """
    Get Slurm job ID or fallback to timestamp+pid.

    Returns:
        Job ID string (never empty)
    """
    job = os.getenv("SLURM_JOB_ID") or os.getenv("JOB_ID")
    if job:
        return str(job)
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


def _sanitize_filename_component(s: str) -> str:
    """
    Sanitize a string for use in filenames.

    Args:
        s: String to sanitize

    Returns:
        Sanitized string safe for filenames
    """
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
    Get Slurm job name or fallback to script basename.

    Returns:
        Sanitized job name
    """
    name = os.getenv("SLURM_JOB_NAME") or os.getenv("JOB_NAME")
    if not name:
        try:
            name = os.path.splitext(os.path.basename(__file__))[0]
        except Exception:
            name = "job"
    return _sanitize_filename_component(name)


def _print_meta_block(title: str, kv: Dict[str, Any], *, width: int = 88):
    """
    Print a formatted metadata block.

    Args:
        title: Block title
        kv: Key-value pairs to print
        width: Block width (default: 88)
    """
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


def _detect_gpu_name() -> str:
    """
    Detect GPU name or return 'cpu'.

    Returns:
        GPU name string or 'cpu'
    """
    return get_primary_device_name()


def _to_gen_cfg_dict(generation_config):
    """
    Convert generation config to dictionary.

    Args:
        generation_config: GenerationConfig object or dict

    Returns:
        Dictionary representation
    """
    if generation_config is None:
        return {}
    if isinstance(generation_config, dict):
        return dict(generation_config)
    if hasattr(generation_config, "to_dict"):
        return generation_config.to_dict()
    return {}


def parse_answer(text: str) -> List[str]:
    """
    Parse model output in multiple formats (general-purpose parser).

    DEPRECATED: This function is kept for backward compatibility.
    Use parse_answer_multi() for new code.

    This is now an alias for parse_answer_multi().

    Args:
        text: Model output text

    Returns:
        List of answer strings
    """
    return parse_answer_multi(text)


def _coerce_gold_answers(entry: Dict[str, Any]) -> List[str]:
    """
    Extract gold answers from entry using common field names.

    Tries: acceptable_answers, gold_answers, answers, answer

    Args:
        entry: Data entry dictionary

    Returns:
        List of gold answer strings
    """
    gold = entry.get("acceptable_answers", None)
    if gold is not None:
        if isinstance(gold, list):
            vals = [str(x) for x in gold if str(x).strip()]
            if vals:
                return vals
        else:
            val = str(gold).strip()
            if val:
                return [val]

    gold = entry.get("gold_answers", None)
    if gold is None:
        gold = entry.get("answers", None)
    if gold is None:
        gold = entry.get("answer", None)

    if gold is None:
        return []
    if isinstance(gold, list):
        return [str(x) for x in gold]
    return [str(gold)]


# ============================================================================
# Few-shot Examples (from DyPRAG)
# ============================================================================

FEWSHOT_EXAMPLES = {
    "hotpotqa": [
        {"question": "Jeremy Theobald and Christopher Nolan share what profession?", "answer": "Jeremy Theobald is an actor and producer. Christopher Nolan is a director, producer, and screenwriter. Therefore, they both share the profession of being a producer. So the answer is producer."},
        {"question": "What film directed by Brian Patrick Butler was inspired by a film directed by F.W. Murnau?", "answer": "Brian Patrick Butler directed the film The Phantom Hour. The Phantom Hour was inspired by the films such as Nosferatu and The Cabinet of Dr. Caligari. Of these Nosferatu was directed by F.W. Murnau. So the answer is The Phantom Hour.."},
        {"question": "How many episodes were in the South Korean television series in which Ryu Hye-young played Bo-ra?", "answer": "The South Korean television series in which Ryu Hye-young played Bo-ra is Reply 1988. The number of episodes Reply 1988 has is 20. So the answer is 20."},
    ],
    "2wikimultihopqa": [
        {"question": "When did the director of film Hypocrite (Film) die?", "answer": "The film Hypocrite was directed by Miguel Morayta. Miguel Morayta died on 19 June 2013. So the answer is 19 June 2013."},
        {"question": "Are both Kurram Garhi and Trojkrsti located in the same country?", "answer": "Kurram Garhi is located in the country of Pakistan. Trojkrsti is located in the country of Republic of Macedonia. Thus, they are not in the same country. So the answer is no."},
        {"question": "Do director of film Coolie No. 1 (1995 Film) and director of film The Sensational Trial have the same nationality?", "answer": "Coolie No. 1 (1995 film) was directed by David Dhawan. The Sensational Trial was directed by Karl Freund. David Dhawan's nationality is India. Karl Freund's nationality is Germany. Thus, they do not have the same nationality. So the answer is no."},
    ],
}


def get_fewshot_prompt(dataset_name: str) -> str:
    """
    Get few-shot examples for single-answer datasets.

    Note: Only HotpotQA and 2WikiMultiHopQA have few-shot examples from DyPRAG.
    PopQA does not have few-shot examples in the original DyPRAG project.

    Args:
        dataset_name: Dataset name

    Returns:
        Formatted few-shot prompt string, or empty string if no examples available
    """
    if not dataset_name:
        return ""

    dataset_lower = dataset_name.lower()
    examples = None

    if "hotpotqa" in dataset_lower:
        examples = FEWSHOT_EXAMPLES["hotpotqa"]
    elif "2wikimultihopqa" in dataset_lower or "2wiki" in dataset_lower:
        examples = FEWSHOT_EXAMPLES["2wikimultihopqa"]
    # Note: PopQA does not have few-shot examples in DyPRAG

    if not examples:
        return ""

    # Format few-shot examples
    fewshot_text = "Here are some examples about how to answer the questions.\n\n"
    for ex in examples:
        fewshot_text += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"

    return fewshot_text
