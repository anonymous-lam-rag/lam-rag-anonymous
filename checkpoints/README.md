# Checkpoints

Backbone model weights are not redistributed in this anonymous artifact.
Pass a HuggingFace model identifier or local path with `--model_name`.

LAM-RAG runs with LoRA-message transport require a frozen Text2LoRA projector
directory containing files named `epoch_0.pt`, `epoch_1.pt`, and so on. Pass
that directory with `--projector_path` and select the epoch with
`--inference_epoch`.

For Qwen2.5-1.5B reproduction, use:

```bash
--projector_path checkpoints/qwen2.5-1.5b-instruct_hidden32 --inference_epoch 1
```

The expected checkpoint file is:

```text
checkpoints/qwen2.5-1.5b-instruct_hidden32/epoch_0.pt
```

The scripts use a 1-based `--inference_epoch` argument:
`--inference_epoch 1` loads `epoch_0.pt`.

This file is a large binary artifact. Do not add it to ordinary git history.
Use Git LFS, a GitHub Release, OpenReview supplementary upload, or a
venue-approved anonymous artifact link.
Its SHA256 checksum is recorded in `../checksums.sha256`.
