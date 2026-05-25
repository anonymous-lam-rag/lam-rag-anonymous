# LAM-RAG Anonymous Artifact

This repository is an anonymized code artifact for double-blind review. It
contains the inference implementation, matched-evidence baselines, smoke data,
and evaluation utilities for LAM-RAG: LoRA-message communication for
multi-document retrieval-augmented generation.

## Repository Layout

- `LaM-refine.py`: main LAM-RAG inference entry point.
- `projector.py`: Text2LoRA / ParameterTranslator implementation.
- `utils.py`: model loading, transient LoRA injection/removal, answer parsing,
  metrics, and efficiency accounting.
- `models/`: modified Qwen2 and Llama model definitions that read transient
  LoRA-message deltas inside MLP layers.
- `baseline/`: matched-evidence baseline adapters used in the paper.
- `configs/`: lightweight setting snapshots for main, ablation, control, and
  efficiency experiments.
- `data/examples/`: small smoke-test JSONL files.
- `data/eval/`: processed evaluation splits used by the paper when their
  redistribution is permitted.
- `scripts/`: smoke-test wrappers and evaluation helpers.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

Large backbone model weights are not redistributed. Set `MODEL_NAME` to a
HuggingFace model identifier or local model path. LAM-RAG runs with LoRA-message
transport also require a frozen Text2LoRA projector directory containing
`epoch_*.pt` files.

For Qwen2.5-1.5B reproduction, the expected projector directory is:

```bash
export PROJECTOR_PATH=checkpoints/qwen2.5-1.5b-instruct_hidden32
```

The `epoch_0.pt` projector checkpoint is a large binary artifact and should be
shared through Git LFS, a GitHub Release, OpenReview supplementary upload, or a
venue-approved anonymous artifact link rather than ordinary git history.
The current scripts use a 1-based `--inference_epoch` argument, so
`--inference_epoch 1` loads `epoch_0.pt`.
Use `checksums.sha256` to verify the processed evaluation splits and the
separately shared Qwen2.5-1.5B projector artifact.

## Quick Smoke Test

```bash
export MODEL_NAME=/path/to/qwen-or-llama-instruct
export PROJECTOR_PATH=/path/to/text2lora-projector
bash scripts/run_smoke.sh
```

The script writes predictions to `logs/<run-id>.jsonl`. Evaluate a prediction
file with:

```bash
python scripts/evaluate_predictions.py --pred logs/<run-id>.jsonl
```

For a text-only recurrent baseline that does not require a projector:

```bash
export MODEL_NAME=/path/to/qwen-or-llama-instruct
bash scripts/run_text_baseline_smoke.sh
```

## Main Reproduction Notes

The paper uses a matched-evidence protocol: all methods consume the same
provided document set, and comparisons target answer reconciliation and
communication rather than retrieval quality. The most important LAM-RAG
settings are recorded in `configs/main/`; flow-control and LoRA-message control
variants are summarized in `configs/ablation/` and `configs/controls/`.

The main LAM-RAG setting uses:

- two rounds;
- history LoRA messages for recurrent agent communication;
- textual final aggregation;
- reliability-based scoring with substring support;
- MAD pruning and continuous soft scaling;
- transient high-layer LoRA-message injection.

## Data And Checkpoints

The included `data/examples/*.jsonl` files are smoke data. The processed
evaluation splits in `data/eval/` correspond to the paper's matched-evidence
evaluation setup:

- `RAMDocs_test.jsonl` (500 examples)
- `Ambigdocs_test_1000.jsonl` (1,000 examples)
- `FaithEval_inconsistent_madamrag_sample1000_both.jsonl` (1,000 examples)

Full benchmark data and any raw source files should be prepared according to
each dataset's license and access policy. Backbone weights are not
redistributed. Projector checkpoints can be supplied separately through the
review system or a venue-approved anonymous artifact link.
Checksums for the included splits and the expected Qwen2.5-1.5B projector file
are recorded in `checksums.sha256`.

## Anonymity Note

This artifact intentionally removes author names, local experiment logs, paper
drafts, workspace memory, and repository history from the research workspace.
For review, prefer sharing an Anonymous GitHub link generated from this clean
repository rather than a direct personal GitHub URL.
