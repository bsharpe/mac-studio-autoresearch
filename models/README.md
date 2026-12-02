# Model Symlink Contract

Every model used by this repository must be symlinked at `./models/<model-name>`
relative to the repository root.

Required initial model:
- `./models/qwen3-coder-30b-a3b-4bit` -> local checkpoint directory for `Qwen3-Coder-30B-A3B-Instruct` (MLX 4-bit affine, `group_size=64`, 8-bit router gates)

Example setup:
```bash
ln -sfn "$HOME/.cache/huggingface/hub/models--rao-studios--Qwen3-Coder-30B-A3B-Instruct-mlx-4bit/snapshots/<sha>" \
  models/qwen3-coder-30b-a3b-4bit
```

Do not copy, modify, or commit checkpoint contents. All `models/*` entries except
this README are ignored by Git.
