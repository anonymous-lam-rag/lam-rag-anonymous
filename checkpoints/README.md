# Checkpoints

Backbone model weights are not redistributed in this anonymous artifact.
Pass a HuggingFace model identifier or local path with `--model_name`.

LAM-RAG runs with LoRA-message transport require a frozen Text2LoRA projector
directory containing files named `epoch_0.pt`, `epoch_1.pt`, and so on. Pass
that directory with `--projector_path` and select the epoch with
`--inference_epoch`.

For review, projector checkpoints can be supplied separately through the
submission system or a venue-approved anonymous artifact link.
