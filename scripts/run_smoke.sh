#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-}"
PROJECTOR_PATH="${PROJECTOR_PATH:-}"
DATA_PATH="${DATA_PATH:-data/examples/ramdocs_smoke.jsonl}"

if [[ -z "${MODEL_NAME}" ]]; then
  echo "Set MODEL_NAME to a HuggingFace model id or local model path." >&2
  exit 2
fi

if [[ -z "${PROJECTOR_PATH}" ]]; then
  echo "Set PROJECTOR_PATH to a directory containing epoch_*.pt projector checkpoints." >&2
  exit 2
fi

python LaM-refine.py \
  --model_name "${MODEL_NAME}" \
  --projector_path "${PROJECTOR_PATH}" \
  --data_path "${DATA_PATH}" \
  --dataset_name RAMDocs \
  --answer_mode multi \
  --num_rounds 2 \
  --agent_receive lora \
  --final_agg_receive text \
  --final_mode agg \
  --decision_scope post_prune \
  --dtype fp32 \
  --projector_dtype fp32 \
  --confidence_scope answer \
  --score_mode reliability \
  --support_mode substring \
  --reliability_beta 0.5 \
  --prune_mode mad \
  --mad_lambda 3.0 \
  --scale_mode continuous \
  --continuous_s_min 0.0 \
  --continuous_s_max 1.5 \
  --continuous_temperature 4.0 \
  --high_layer_only \
  --high_layer_k 4 \
  --seed 42
