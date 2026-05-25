#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-}"
DATA_PATH="${DATA_PATH:-data/examples/ramdocs_smoke.jsonl}"

if [[ -z "${MODEL_NAME}" ]]; then
  echo "Set MODEL_NAME to a HuggingFace model id or local model path." >&2
  exit 2
fi

python baseline/madam-origin-refine.py \
  --model_name "${MODEL_NAME}" \
  --data_path "${DATA_PATH}" \
  --dataset_name RAMDocs \
  --answer_mode multi \
  --num_rounds 3 \
  --agent_context history \
  --final_mode agg \
  --seed 42
