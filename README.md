# Mac Studio (`Mac16,9`) Autoresearch LLM Inference Engine

A single-machine, zero-config **Rust + custom Metal 4** LLM inference engine and autonomous optimization harness for **Apple M4 Max (Mac Studio `Mac16,9`, 64 GiB unified memory @ 546 GB/s)**, modeled on [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).

## Target Hardware & Model Contract

- **Machine:** Mac Studio (`Mac16,9`), Apple M4 Max (16 CPU / 40 GPU cores, `applegpu_g16s`), 64 GiB unified memory @ 546 GB/s, macOS 27.2.1 (Metal 4 API).
- **Initial Target Model:** `./models/qwen3-coder-30b-a3b-4bit` (`Qwen3-Coder-30B-A3B-Instruct`, 4-bit MLX affine `group_size=64`, 8-bit router gates, stacked 3D `switch_mlp` experts).
- **Context & KV Policy:** 128k minimum floor / 256k max context with **strict unquantized 16-bit (FP16/BF16) KV cache**.
- **Reference Baseline & Oracle:** Local `.venv` running `mlx-lm 0.32.2` / `mlx 0.32.5`.

## Measured Results (`studio serve` Custom Metal 4 vs `mlx-lm 0.32.2` on `Mac16,9`)

See [results/serve-bench.md](results/serve-bench.md), [results/serve-bench.json](results/serve-bench.json), [results/latest.md](results/latest.md), and [results/baseline-mlx-lm.md](results/baseline-mlx-lm.md).

| Benchmark | Custom Metal 4 (`studio`) | `mlx-lm 0.32.2` Baseline | Speedup |
| :--- | ---: | ---: | ---: |
| **Engine Cold Load (16 GiB + 12 GiB 128k KV)** | **`1.451 s`** (`2.126 s` HTTP ready) | `2.906 s` | **2.00x / 1.37x** |
| **Single-Stream Short Decode (engine / live SSE, 256 tok)** | **`201.3 tok/s`** / **`190.6 tok/s`** (`90.5 ms` TTFT) | `137.0 tok/s` (`247.6 ms` TTFT) | **1.47x / 1.39x** |
| **32k Context Warm-Prefix TTFT (delta 29 tok)** | **`217.0 ms`** (`32,768` cached) | `288.7 ms` | **1.33x** |
| **32k Context Decode (strict unquantized BF16 KV)** | **`65.1 tok/s`** | `59.2 tok/s` | **1.10x** |
| **Concurrent `C=4` (4k warm shared prefix, 256×4 SSE)** | **`190.3 tok/s`** (`47.6`/stream, `99.6%` cache hit) | `183.2 tok/s` (`45.8`/stream) | **1.04x** |
| **Concurrent `C=4` (4k cold arrival, 256×4 SSE)** | **`194.2 tok/s`** (`12,288` cached) | `183.2 tok/s` | **1.06x** |
| **32k Context Cold Prefill** | `279.7 tok/s` (`102.6 s`) | `692.9 tok/s` (`47.3 s`) | `0.40x` |
| **Golden Logit Parity (`C=1` / `C=3` Paged Batch)** | **`44/44`** (`cos=0.9993`) / **`33/33`** (`cos=0.9990`) | Reference Oracle | **100%** |
| **Coding Correctness (6 live exec unit tests)** | **`PASS (6/6)`** | `PASS (6/6)` | **100%** |
| **Multi-Turn Coding-Agent Tool Calling (SSE)** | **`PASS`** (`delta.tool_calls` + prefix cache hit) | — | **Verified** |

## Serving & Coding-Agent Capabilities

- **OpenAI-Compatible HTTP/SSE Server (`studio serve`):**
  - `GET /health` — hardware contract, KV policy, block pool & prefix cache stats
  - `GET /v1/models` — served model metadata
  - `POST /v1/chat/completions` — streaming SSE (`stream: true`, `stream_options.include_usage`) & non-streaming, OpenAI `tools` / `tool_calls`, `prompt_tokens_details.cached_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`, graceful disconnect cancellation
  - `POST /v1/completions` — raw prompt completions (streaming & non-streaming)
- **Native Qwen3-Coder Tokenizer, Chat Template & Tool Parser (`crates/studio-serve`):**
  - Loads `./models/qwen3-coder-30b-a3b-4bit/tokenizer.json` directly with UTF-8-safe incremental decoding
  - Exact Qwen3-Coder `chat_template.jinja` rendering (`<tools>`, `<tool_call>`, `<tool_response>`)
  - Non-streaming and streaming XML/JSON tool-call parser with JSON Schema parameter type coercion (handles both `<tool_call><function=...>` and bare `<function=...>`)
- **Strict 16-Bit Paged BF16 KV Cache + O(1) Prefix Caching:**
  - `BLOCK_SIZE = 16` paged strict-unquantized `bfloat16` KV pool (`8,192` blocks = `131,072` token floor, up to `262,144`)
  - Collision-free chained-hash O(1) prefix tree sharing identical KV blocks zero-copy across concurrent coding agents, with leaf-first LRU eviction
- **Continuous-Batching Metal 4 GPU Scheduler:**
  - Interleaves 128-token `simdgroup_matrix` chunked prefill with active decode steps, dispatches `C=1` through the `>200 tok/s` single-token fast path, and batches `C>=2` concurrent sequences via grouped MoE + paged GQA FlashDecoding

## Workspace Layout

- [AGENTS.md](AGENTS.md) — Hardware contract, precision invariants, Metal 4 direction, and autoresearch rules.
- `crates/studio-metal/` — Native Metal 4 runtime FFI (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4CounterHeap`, `MTLResidencySet`), strict-16-bit paged BF16 KV engine, single-stream & `simdgroup_matrix` batched prefill/decode/MoE `.metal` kernels.
- `crates/studio-model/` — Strict `./models/*` symlink validator, `Qwen3Moe` config parser, zero-copy `mmap` safetensors shard & MLX quantization schema loader, and FP16 KV memory budget verifier.
- `crates/studio-serve/` — Qwen3-Coder tokenizer, `chat_template.jinja` renderer, streaming/non-streaming tool-call parser, token sampler, O(1) prefix-cached paged KV block manager, continuous-batching GPU scheduler, and `axum` OpenAI HTTP/SSE server.
- `crates/studio-cli/` — `studio` CLI (`serve`, `generate`, `bench`, `parity`, `profile`, `probe`, `inspect-model`).
- `benchmarks/studio_serve_bench.py` — End-to-end live `studio serve` benchmark & coding-agent verification suite.
- `benchmarks/mlx_baseline.py` — Repeatable `mlx-lm` baseline benchmark suite.
- `evals/logit_oracle.py` — Deterministic MLX logit-parity & layer-checkpoint golden fixture generator.
- `scripts/run_test_cycle.sh` — Bounded (≤300s) build/test/Metal-probe/parity/bench receipt harness.

## Quick Start

```bash
# Start OpenAI-compatible HTTP/SSE server (strict 128k unquantized BF16 KV)
cargo run --release -p studio-cli -- serve --port 8080

# Interactive CLI streaming generation
cargo run --release -p studio-cli -- generate --prompt "Write a Rust fn fib(n: u64) -> u64" --max-tokens 128

# Run full live serving & coding-agent benchmark suite (writes results/serve-bench.{json,md})
.venv/bin/python benchmarks/studio_serve_bench.py

# Run bounded autoresearch test cycle (<= 300s, publishes results/latest.md + results/cycle-*.json)
./scripts/run_test_cycle.sh

# Verify single-stream (44/44) and paged batched (33/33) golden logit parity
cargo run --release -p studio-cli -- parity
cargo run --release -p studio-cli -- parity --batch

# Profile per-kernel MTL4CounterHeap GPU timings (single-stream or batched)
cargo run --release -p studio-cli -- profile
cargo run --release -p studio-cli -- profile --batch
```
