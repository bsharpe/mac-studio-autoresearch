# Model Symlink Contract

Every model used by this repository must be symlinked at `./models/<model-name>`
relative to the repository root.

Required initial model:
- `./models/qwen3-coder-30b-a3b-4bit` -> local checkpoint directory for `Qwen3-Coder-30B-A3B-Instruct` (MLX 4-bit affine, `group_size=64`, 8-bit router gates)

Optional speculative draft model (auto-enabled by `studio serve` when symlinked):
- `./models/qwen3-0.6b-4bit` -> local checkpoint directory for `Qwen3-0.6B` (MLX 4-bit affine, `group_size=64`, dense 28-layer `hidden=1024`, same 151,936 Qwen3 tokenizer)

Example setup:
```bash
ln -sfn "$HOME/.cache/huggingface/hub/models--rao-studios--Qwen3-Coder-30B-A3B-Instruct-mlx-4bit/snapshots/<sha>" \
  models/qwen3-coder-30b-a3b-4bit
# Optional: enable universal draft-model speculative decoding
ln -sfn "$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/<sha>" \
  models/qwen3-0.6b-4bit
```

Do not copy, modify, or commit checkpoint contents. All `models/*` entries except
this README are ignored by Git.
