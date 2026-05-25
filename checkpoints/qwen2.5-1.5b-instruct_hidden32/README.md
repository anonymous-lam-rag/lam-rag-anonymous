# Qwen2.5-1.5B Text2LoRA Projector

Expected file:

```text
epoch_0.pt
```

This projector is used with:

```bash
--projector_path checkpoints/qwen2.5-1.5b-instruct_hidden32 --inference_epoch 1
```

The scripts use a 1-based `--inference_epoch` argument:
`--inference_epoch 1` loads `epoch_0.pt`.

The binary checkpoint is tracked with Git LFS. Use a Git LFS-enabled clone or
run `git lfs pull` after cloning.
Its SHA256 checksum is recorded in `../../checksums.sha256`.
