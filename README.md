# Mac Studio (`Mac16,9`) Autoresearch LLM Inference Engine

A single-machine, zero-config **Rust + custom Metal 4** LLM inference engine and autonomous optimization harness for **Apple M4 Max (Mac Studio `Mac16,9`, 64 GiB unified memory @ 546 GB/s)**, modeled on [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).

## Target Hardware & Model Contract

- **Machine:** Mac Studio (`Mac16,9`), Apple M4 Max (16 CPU / 40 GPU cores, `applegpu_g16s`), 64 GiB unified memory @ 546 GB/s, macOS 27.2.1 (Metal 4 API).
- **Initial Target Model:** `./models/qwen3-coder-30b-a3b-4bit` (`Qwen3-Coder-30B-A3B-Instruct`, 4-bit MLX affine `group_size=64`, 8-bit router gates, stacked 3D `switch_mlp` experts).
- **Context & KV Policy:** 128k minimum floor / 256k max context with **strict unquantized 16-bit (FP16/BF16) KV cache**.
- **Reference Baseline & Oracle:** Local `.venv` running `mlx-lm 0.32.2` / `mlx 0.32.5`.

## Measured Baseline (`mlx-lm 0.32.2` on `Mac16,9`)

See [results/baseline-mlx-lm.md](results/baseline-mlx-lm.md) and [results/baseline-mlx-lm.json](results/baseline-mlx-lm.json).

| Benchmark | `mlx-lm 0.32.2` | Theoretical Roofline (546 GB/s) |
| :--- | ---: | ---: |
| Cold Load | `2.906 s` (16.00 GiB) | `< 1.0 s` (`mmap` zero-copy) |
| Single-Stream Short Decode (256 tok) | **`137.0 tok/s`** (`247.6 ms` TTFT) | `~317 tok/s` (~1.72 GB active/tok) |
| 32k Context Cold Prefill | `692.9 tok/s` (`47.3 s`) | Compute-bound (`simdgroup_matrix`) |
| 32k Warm-Prefix TTFT (29 delta tok) | `288.7 ms` | `< 50 ms` |
| 32k Context Decode | **`59.2 tok/s`** | `~110.5 tok/s` (~4.94 GB/tok) |
| Concurrent `C=4` (4k prefix, 256 tok × 4) | **`183.2 tok/s`** (`45.8 tok/s/stream`) | Batched MoE + shared prefix KV |
| Coding Correctness | `PASS (6/6)` | `PASS (100%)` |

## Workspace Layout

- [AGENTS.md](AGENTS.md) — Hardware contract, precision invariants, Metal 4 direction, and autoresearch rules.
- `crates/studio-metal/` — Native Metal 4 runtime FFI (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4CounterHeap`, `MTLResidencySet`) + offline `.metal` -> `.metallib` build pipeline.
- `crates/studio-model/` — Strict `./models/*` symlink validator, `Qwen3Moe` config parser, zero-copy `mmap` safetensors shard & MLX quantization schema loader, and FP16 KV memory budget verifier.
- `crates/studio-cli/` — `studio` CLI (`probe`, `inspect-model`, `bench-metal`, and future `serve`).
- `benchmarks/mlx_baseline.py` — Repeatable `mlx-lm` baseline benchmark suite.
- `evals/logit_oracle.py` — Deterministic MLX logit-parity & layer-checkpoint golden fixture generator.
- `scripts/run_test_cycle.sh` — Bounded (≤300s) build/test/Metal-probe/receipt harness.

## Quick Start

```bash
# Run bounded autoresearch test cycle (<= 300s, publishes results/latest.md + results/cycle-*.json)
./scripts/run_test_cycle.sh

# Probe Metal 4 GPU + bandwidth + inline MTL4CounterHeap timestamps
cargo run --release -p studio-cli -- probe

# Validate ./models/qwen3-coder-30b-a3b-4bit symlink, shards, and 128k/256k FP16 KV budget
cargo run --release -p studio-cli -- inspect-model

# Re-run mlx-lm baseline
.venv/bin/python benchmarks/mlx_baseline.py
```
