# mac-studio-autoresearch

Autoresearched Rust + Metal 4 LLM inference engine for Apple Silicon Macs
(M3/M4/M5+ with Metal 4 and sufficient GPU working-set memory; tuned and
benchmarked on an Apple Mac Studio `Mac16,9`, M4 Max 64 GiB), modeled on
[`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch).
**Zero hardware configuration files, no fallback backends—enforces Metal 4+,
Apple GPU Family 9+, and GPU working-set fit directly at runtime.**

The goal is useful local inference, not a model zoo: pick models worth running,
implement hardware-specialized Metal 4 kernels and serving infrastructure, and
improve them through repeatable, bounded experiments. Optimize both
**single-stream latency** for interactive work and **concurrent throughput** for
coding agents—without sacrificing correctness, numerical quality, 16-bit KV
precision, or OpenAI API compatibility.

## Quickstart

Clone, build, and let `studio recommend` inspect **your** Mac's unified memory and Metal working set (works on any Apple Silicon Mac, 16–512 GiB):

```bash
git clone https://github.com/bsharpe/mac-studio-autoresearch.git
cd mac-studio-autoresearch
cargo build --release
./target/release/studio recommend
```

Example output (on a 64 GiB M4 Max Mac Studio):

```text
Mac Model Recommender (strict 16-bit unquantized BF16 KV math)
================================================================
  Host:       Mac16,9 | Apple M4 Max (Apple M4 Max)
  Memory:     64.0 GiB unified | 51.84 GiB GPU working set | -4.0 GiB OS reserve => 47.84 GiB usable
  Bandwidth:  ~546 GB/s est. | Target context: 128k tokens | Metal 4: yes | Apple9+: yes

Top Pick: Qwen3-Coder-30B-A3B-Instruct (4-bit MLX) [studio serve (Metal 4)]
  Memory:     16.00 GiB weights + 12.00 GiB BF16 KV @ 128k + 0.13 GiB scratch = 28.13 GiB (19.71 GiB headroom)
  Speed:      ~207.5 tok/s single-stream decode (measured) | Max BF16 context: 256k
  HF Repo:    rao-studios/Qwen3-Coder-30B-A3B-Instruct-mlx-4bit
  Run:        ./target/release/studio serve --port 8080 --max-seq-len 131072

FIT    MODEL                          QUANT      WEIGHTS   KV@TGT   TOTAL MAX_CTX   EST_TPS  RUNTIME
----------------------------------------------------------------------------------------------------------------
FIT    Qwen3-Coder-30B-A3B-Instruct   4-bit MLX    16.0G    12.0G   28.1G    256k      208*  studio serve (Metal 4)
FIT    Qwen3-Coder-30B-A3B-Instruct   8-bit MLX    32.5G    12.0G   45.0G    158k       ~72  mlx-lm
FIT    Qwen3-14B                      4-bit MLX     8.4G    20.0G   28.7G    128k       ~41  mlx-lm
SHORT  Qwen3-Next-80B-A3B-Instruct    4-bit MLX    45.0G     3.0G   48.8G     89k      ~123  mlx-lm
SHORT  Qwen3-32B                      4-bit MLX    18.5G    32.0G   51.0G    115k       ~19  mlx-lm
```

*(Also supports `--ram-gb <N>`, `--context 32k|128k|256k`, `--task coding|general|all`, `--hf-search [query]`, and `--json`.)*

Then serve the top pick:

```bash
# On any Metal 4 + Apple GPU Family 9+ Mac (M3/M4/M5+, >= 32 GiB unified memory):
# symlink the checkpoint once, then serve (`--max-seq-len` defaults to 128k when it fits,
# or auto-sizes down to fit 32–36 GiB GPU working sets with strict 16-bit BF16 KV)
mkdir -p models && ln -s "$(hf download rao-studios/Qwen3-Coder-30B-A3B-Instruct-mlx-4bit --quiet)" models/qwen3-coder-30b-a3b-4bit
./target/release/studio serve --port 8080

# On smaller-memory or M1/M2 Macs: run the exact `mlx_lm.server` command printed under `Run:`
```

Test the live OpenAI endpoint from another terminal:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-coder-30b-a3b-4bit","messages":[{"role":"user","content":"Write a Rust ring buffer."}],"temperature":0,"max_tokens":256}'
```

## Measured Performance (`studio serve` vs `mlx-lm` on M4 Max)

### Qwen3-Coder-30B-A3B-Instruct

Measured head-to-head on this exact Apple Mac Studio (`Mac16,9`, M4 Max 40-core
GPU, 64 GiB unified memory @ 546 GB/s) running
`Qwen3-Coder-30B-A3B-Instruct` (4-bit MLX affine `group_size=64`, 8-bit router
gates, **strict unquantized 16-bit `bfloat16` KV cache**, `131,072` context floor)
against the local `mlx-lm 0.32.2` / `mlx 0.32.5` baseline
([results/serve-bench.md](results/serve-bench.md),
[results/latest.md](results/latest.md),
[paired attention benchmarks](results/attention-ab.json),
[results/baseline-mlx-lm.md](results/baseline-mlx-lm.md)):

| Metric | `studio` (`Metal 4`) | `mlx-lm 0.32.2` | `studio` vs `mlx-lm` |
| --- | ---: | ---: | --- |
| **Cold Load (16 GiB + 12 GiB 128k KV)** | **0.974 s** (`1.078–1.278 s` HTTP ready) | 2.906 s | **2.98× / 2.27–2.70× faster** |
| **Single-Stream Decode (engine, 256 tok)** | **207.5–212.4 tok/s** (`356–365 GB/s` effective GPU bandwidth) | 137.0 tok/s | **1.51–1.55× faster** |
| **Single-Stream Decode (live SSE, greedy)** | **204.0 tok/s** (pipelined GPU-chained greedy) | 137.0 tok/s | **1.49× faster** |
| **Single-Stream Decode (live SSE, sampled)** | **199.9 tok/s** (GPU-chained `temp=0.7, top_p=0.8, top_k=20, rep=1.05`) | 137.0 tok/s | **1.46× faster** |
| **Single-Stream Code-Edit (live SSE, PLD)** | **418.5 tok/s** (lossless 6-gram speculation, 700 tok exact Rust edit) | 137.0 tok/s | **3.05× faster** |
| **Short-Context TTFT (live SSE)** | **54.4–84.8 ms** | 247.6 ms | **2.92–4.55× lower latency** |
| **32k Warm-Prefix TTFT (delta 29 tok)** | **128.4 ms** (`32,768` cached) | 288.7 ms | **2.25× lower latency** |
| **32k Context Decode (128 tok, BF16 KV)** | **76.5–78.4 tok/s** | 59.2 tok/s | **1.29–1.32× faster** |
| **Concurrent `C=4` (4k warm shared, 256×4)** | **229.5 tok/s** (`57.4`/stream, `99.6%` hit) | 183.2 tok/s (`45.8`/stream) | **1.25× faster** |
| **Concurrent `C=4` (4k cold arrival, 256×4)** | **232.3 tok/s** (`7.26 s` wall, `12,288` cached) | 183.2 tok/s | **1.27× faster** |
| **32k Context Cold Prefill** | **623.0 tok/s** (`52.6 s`, zero cached tokens) | **692.9 tok/s** (`47.3 s`) | 0.90× |
| **Golden Logit Parity (`C=1` / `C=3` paged)** | **44/44** (`cos=0.9993`) / **33/33** (`cos=0.9993`) | Reference Oracle | **100% exact** |
| **Coding Correctness (live exec unit tests)** | **PASS (6/6)** | PASS (6/6) | **100% pass** |
| **Multi-Turn Coding-Agent SSE Tool Calling** | **PASS** (`delta.tool_calls`, Turn 2 `95.5 ms` warm TTFT) | — | **Verified E2E** |

Compared with commit `265fa21`, the Metal 4 GPU weight-packing, prefill, MoE, router, batched-decode, GPU-chained sampling, prefix-tokenization, and lossless PLD speculative-decoding optimizations cut **128k cold load to `0.974 s`** (`2.98×` faster than `mlx-lm`), increased live **32k cold prefill by +98.0%** (`314.6 → 623.0 tok/s`, `104.1 s → 52.6 s`), cut **32k warm-prefix TTFT by 36.7%** (`202.8 → 128.4 ms`), raised **single-stream live SSE decode to `204.0 tok/s` greedy / `199.9 tok/s` sampled / `418.5 tok/s` (`3.05×` `mlx-lm`) on lossless Rust code edits**, and raised **concurrent `C=4` throughput by +20.2%** (`190.9 → 229.5 tok/s` warm; `194.0 → 232.3 tok/s` cold with `31.7%` lower wall time). Earlier attention A/B measurements are retained in [results/attention-ab.json](results/attention-ab.json).

### Qwen4-35B-A3B

Measured head-to-head on the same `Mac16,9` M4 Max running
`mlx-community/Qwen4-35B-A3B-4bit-text` (40 hybrid layers: 30 Gated DeltaNet +
10 sparse top-512 full-attention layers, 4-stream Hyper-Connections, Layer-1 PLE
n-gram hashing, 256 experts with `top_k=8` + shared expert, **strict unquantized
16-bit `bfloat16` KV cache** at `20 KiB/tok` + `3.125 KiB/tok` BF16 indexer
cache, `18.39 GiB` wired GPU arena + `10.73 GiB` external `mmap` PLE tables)
against `mlx-lm` PR #2140 (`0.32.3.dev27+g7b35ab571` / `mlx 0.32.5`)
([results/qwen4-latest.md](results/qwen4-latest.md),
[results/baseline-qwen4-mlx-lm.md](results/baseline-qwen4-mlx-lm.md)):

| Metric | `studio` (`Metal 4`) | `mlx-lm` PR #2140 | `studio` vs `mlx-lm` |
| --- | ---: | ---: | --- |
| **Cold Load (`18.39 GiB` wired GPU + `10.73 GiB` mmap PLE vs `29.12 GiB` GPU)** | **0.911–0.941 s** (`1.26–2.27 s` HTTP ready) | 5.211 s (`29.12 GiB` GPU) | **5.54–5.72× faster** (`10.73 GiB` less wired GPU RAM) |
| **Single-Stream Short Decode (engine, 256 tok)** | **138.8–139.1 tok/s** (`0.0 tok/s` host gap, GPU-chained 2-CB pipeline) | 74.9 tok/s | **1.85–1.86× faster** |
| **32k Context Decode (engine, 256 tok, BF16 KV)** | **135.5 tok/s** (`0.0 tok/s` host gap) | 65.8 tok/s | **2.06× faster** |
| **32k Warm-Prefix TTFT (delta 29–30 tok)** | **86.7 ms** | 122.0 ms | **1.41× lower latency** |
| **32k Context Cold Prefill** | **1,417.0 tok/s** (`23.1 s`, pure-FP32 SGMM for router parity) | **1,561.7 tok/s** (`21.0 s`, BF16 MMA) | 0.91×* |
| **Concurrent `C=4` (4k shared prefix, 256×4, engine)** | **212.5–215.3 tok/s** (`210.1–212.2 tok/s` @ 32k) | 166.6 tok/s | **1.28–1.29× faster** |
| **Concurrent `C=4` (4k shared prefix, 256×4, live SSE)** | **174.3 tok/s** E2E / **198.9 tok/s** decode-phase | 166.6 tok/s | **1.05–1.19× faster** |
| **Concurrent `C=8` (4k / 32k, engine)** | **291.5–293.1 tok/s** / **285.5–289.3 tok/s** | — | **Scaled to `C=8`** |
| **Warm-Prefix `HybridPrefixCache` (live SSE, 3k–6.8k ctx)** | **82.7–89.4 ms** warm TTFT (vs `2.35–5.58 s` cold), byte-identical greedy | — | **O(1) snapshot + KV hit** |
| **Golden Logit Parity (`C=1` / `C=5` sparse paged)** | **60/60** (`cos=0.99961`, `Prefill-vs-Decode cos=1.000000`) / **35/35** (`cos=0.99920`) | Reference Oracle | **100% pass** |
| **Coding Correctness (live `studio serve`, 6 unit tests)** | **PASS (6/6)** (non-streaming & SSE) | PASS (6/6) | **100% pass** |
| **Reasoning (`<think>`) & XML Tool Calling (live SSE)** | **PASS** (`reasoning_content` + `delta.tool_calls`) | — | **Verified E2E** |

*\*Pure-FP32 `simdgroup_float8x8` SGMM is kept for Qwen4 prefill because 7-bit BF16 MMA failed Prefill-vs-Decode parity (`cos=0.956`) due to Qwen4's 256-expert router sensitivity — logged in [results/rejected-optimizations.md](results/rejected-optimizations.md).*

## Systems & Architecture Decisions

- **Zero-config capability-gated Metal 4 engine**: Verifies **Metal 4+**
  (`newMTL4CommandQueue`), **Apple GPU Family 9+** (`MTLGPUFamilyApple9`,
  Apple M3/M4/M5+ required for native `bfloat16` `simdgroup_matrix` kernels), and
  **GPU working-set memory fit** (`recommendedMaxWorkingSetSize`) at runtime—no
  hardcoded Mac model ID, no device selectors, no fallback backends, and no
  tuning config files. Shader workgroup sizes, `simdgroup_matrix` tiles, and
  memory layouts are tuned directly for Apple9+ / M4 Max unified memory.
- **0.97-second engine boot / 1.08–1.28-second HTTP server ready (vs 2.91 s for `mlx-lm`)**:
  Zero-copy `mmap` (`MAP_SHARED`) of MLX safetensors shards wrapped directly via
  `newBufferWithBytesNoCopy`, followed by a single barrier-free Metal 4 GPU
  packing command buffer (`~455 GB/s`, packing 16 GiB into a 256B-aligned
  `WeightArena` asynchronously while 47 inference PSOs compile in parallel on
  CPU), backed by one pre-committed `MTLResidencySet` attached to
  `MTL4CommandQueue` and offline `.metal` → `.metallib` compilation. On
  32–36 GiB Macs whose GPU working set is tighter than 33 GiB, the engine
  automatically switches to a staged shard-by-shard GPU packer (plus
  page-aligned sub-slices for cross-shard tensors + `madvise(MADV_DONTNEED)`)
  that caps peak boot GPU residency at `~20 GiB`.
- **Native Metal 4 explicit execution**: Built directly on macOS 27.2.1 Metal 4
  (`MTL4CommandQueue`, `MTL4CommandAllocator` reset per step with zero heap
  churn, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`
  GPU-address binding, explicit `barrierAfterEncoderStages`, and inline
  `MTL4CounterHeap` per-kernel GPU timestamps).
- **212.4 tok/s short-context `C=1` decode**: Progressed from `73.2 tok/s`
  on the first 48-layer forward pass to `212.4 tok/s` (`66.9%` of peak
  546 GB/s across full 48-layer MoE execution; `lm_head` hitting `516 GB/s`)
  through:
  - zero-`x_tg`-SRAM unit-stride 512B `uint4` loads across QKV, `o_proj`,
    `moe_gate_up`, and `lm_head`,
  - packed `bfloat2` scale+bias (`sb2`) metadata eliminating half the per-group
    metadata loads,
  - fused QK-norm + RoPE + paged KV append, 128-TG zero-SRAM 8-bit router with
    zero-`exp` top-k, 1024-TG parallel MoE down projection, and 2-stage GPU
    argmax,
  - 1024-thread head-major GQA for short context and zero-SRAM, zero-barrier
    2-Q-head/simdgroup Split-KV FlashDecoding (`num_splits <= 60`, exact
    `6.00` TGs/core on 40 M4 Max cores) for long context (`76.2–78.4 tok/s` @ 32k),
  - double-buffered Metal 4 command-buffer submission overlapping CPU/GPU work.
- **Hardware `simdgroup_matrix` batched prefill (`B=1..1024`) & pipelined concurrent `C=4..16` decode**:
  - Q-in-register bank-conflict-free `BK=48` (`12.75 KiB` `KVs[48][136]`,
    `2` TGs/core overlap) native `bfloat16` `simdgroup_matrix` prefill
    FlashAttention with GPU-inline RoPE, `128`-bit `uint4` K/V staging, 4-way
    interleaved `O[i..i+3]` PV accumulation, and Split-KV (`128.4 ms` warm TTFT
    @ 32k; `623.0 tok/s` cold 32k prefill at `B=1024`),
  - zero-barrier `BK=64` native `bfloat16` `simdgroup_matrix` 4-stream batched
    Split-KV FlashDecoding paired with double-buffered GPU-chained `C>=2`
    pipelining (`229.5–232.3 tok/s` @ `C=4` 4k shared prefix),
  - zero-K-barrier Split-K=4 `BM=8, BN=8, BK=64` FP16 SGMM for small-batch
    `qkv_proj`/`o_proj` (`B <= 8`), fused 32-TG post-attention RMSNorm + 8-bit
    router (`B <= 8`), 16-row/TG `act4`-reused batched MoE down (`B < 16`),
    load-balanced `BM=32, BN=64, BK=32` (`2×4` FP16 SGMM, direct register
    epilogue) grouped MoE for `B >= 128`, FP16 SGMM 8-bit router (`B >= 64`),
    and 256-thread SRAM atomic histogram routing plus fused single-TG
    top-k+bucketing (`B <= 16`).
- **Lossless speculative decoding (6-gram PLD + optional dense `Qwen3-0.6B` Metal 4 draft model)**:
  - Always-on O(1) direct-mapped 6-gram Prompt/Output Lookup Drafter (`PLD`,
    adaptive `K = 15 → 31 → 63` verified in one Metal 4 pass) delivering
    **`418.5 tok/s` (`3.05×` `mlx-lm`)** on real Rust code editing with zero
    overhead on non-matching prose and 100% bit-exact greedy equivalence,
  - Optional native Metal 4 dense `Qwen3-0.6B` draft engine (auto-enabled with
    zero overhead when absent if symlinked at `./models/qwen3-0.6b-4bit`;
    strict 16-bit BF16 KV cache, GPU-chained `K`-token draft generation).
- **Strict 16-bit unquantized paged BF16 KV cache + O(1) prefix sharing**:
  `BLOCK_SIZE = 16` paged `bfloat16` KV pool (`8,192` blocks = `131,072` token
  minimum floor; `262,144` max) managed by `PrefixKvManager` with collision-free
  chained-hash O(1) prefix matching, zero-copy refcounted block sharing across
  concurrent coding agents (`99.6%` cache hit on `C=4` 4k shared prefixes), and
  leaf-first LRU eviction. **KV cache is never silently quantized.**
- **Continuous-batching scheduler & OpenAI SSE server (`crates/studio-serve`)**:
  Dedicated GPU OS thread running `1024`-token pure-prefill chunks (dropping to
  `128`-token chunks when interleaving with active decodes), dispatching both
  greedy **and** sampled (`temperature`/`top_p`/`top_k`/`repetition_penalty`)
  `C=1` streams onto a double-buffered GPU-chained pipelined decode loop
  (`204.0 tok/s` greedy / `199.9 tok/s` sampled live SSE), `C>=2` streams onto
  double-buffered pipelined batched decode, paired with an exact prefix
  tokenization LRU cache (`-27 ms` on 32k warm turns), O(1) UTF-8 incremental
  `StreamDecoder`, `axum` OpenAI HTTP/SSE server
  (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`), native
  Qwen3-Coder `chat_template.jinja` renderer, streaming XML/JSON tool-call
  parser with JSON Schema parameter coercion, and automatic client-disconnect
  cancellation.
- **Symlink-only model contract**: Fixed relative symlinks (`./models/{name}`),
  no Hugging Face cache scanning, no startup downloads, and no `--model-dir` or
  environment overrides.

## Scope

- **Rust + native Metal 4**, running on any Apple Silicon Mac with Metal 4+,
  Apple GPU Family 9+ (M3/M4/M5+), and enough GPU working-set memory (tuned on
  Apple M4 Max `applegpu_g16s`, 40 GPU cores, 64 GiB unified memory).
- **Strict 16-bit KV precision & 128k context floor**: preserve full unquantized
  `bfloat16` KV cache at `131,072`–`262,144` context while pushing unified memory
  bandwidth toward the 546 GB/s hardware roofline.
- **Real coding-agent workloads**: long shared prefixes, multi-turn tool calls
  (`delta.tool_calls`), streaming SSE, live executable code correctness, and
  concurrent requests (`C=4..8`).
- **Evidence-driven autoresearch**: bounded `<= 300s` test cycles
  (`./scripts/run_test_cycle.sh`), `44/44` single-stream and `33/33` paged-batch
  golden logit parity gates against MLX, inline `MTL4CounterHeap` profiling, and
  retained JSON/Markdown receipts in [results/](results/).

## Supported models

The workspace natively supports two specialized Metal 4 engines in `./target/release/studio` via `--model <name>` (defaulting to Qwen3-Coder unchanged):

1. **`Qwen3-Coder-30B-A3B-Instruct`** (`models/qwen3-coder-30b-a3b-4bit`, default): 4-bit MLX affine `group_size=64`, 8-bit router gates, 48 layers, 32 Q heads / 4 KV heads, `head_dim=128`, `hidden_size=2048`, 128 experts (`top_k=8`, `moe_intermediate_size=768`), QK-norm, `rope_theta=10_000_000`, `131,072`–`262,144` strict BF16 KV (`96 KiB/tok`), PLD + optional `Qwen3-0.6B` speculative decoding.
2. **`Qwen4-35B-A3B`** (`models/qwen4-35b-a3b-4bit`): 4-bit MLX affine `group_size=64`, BF16 router gates, 40 hybrid layers (30 Gated DeltaNet + 10 sparse top-512 full-attention layers, `16 Q / 2 KV heads`, `head_dim=256`, `partial_rotary_factor=0.25`), 4-stream Hyper-Connections, Layer-1 PLE n-gram hashing (`10.73 GiB` external `mmap` tables kept outside the `18.39 GiB` wired GPU arena), 256 experts (`top_k=8`, width `512`) + shared expert, `131,072`–`1,048,576` strict BF16 KV (`20 KiB/tok` + `3.125 KiB/tok` BF16 indexer) + `HybridPrefixCache` LRU recurrent snapshots.

Workspace crates:
- `crates/studio-metal/` — Objective-C / Metal 4 FFI runtime, offline `.metal` → `.metallib` build pipeline, paged BF16 KV engines (`qwen3_*` & `qwen4_*`), single-stream and `simdgroup_matrix` batched prefill/decode/MoE/DeltaNet/QSA-indexer kernels.
- `crates/studio-model/` — Strict `./models/*` symlink validator, `Qwen3Moe` & `Qwen4Moe` config parsers, zero-copy `mmap` safetensors shard & MLX quantization schema loaders, external `mmap` PLE n-gram gatherer, and strict 16-bit KV memory budget verifiers.
- `crates/studio-serve/` — Model-driven tokenizer (`ModelTokenizer`), `chat_template.jinja` renderers (Qwen3-Coder + Qwen4 reasoning/tools), streaming & non-streaming `<think>` + XML/JSON tool-call parser, O(1) prefix-cached paged KV manager (`PrefixKvManager`) + `HybridPrefixCache` (16-token KV pages + recurrent snapshot LRU pool), continuous-batching GPU scheduler, and `axum` OpenAI HTTP/SSE server.
- `crates/studio-cli/` — `studio` binary (`serve`, `generate`, `recommend`, `bench`, `parity`, `profile`, `probe`, `inspect-model`) with `--model <name>` selection.

Hardware contract, precision invariants, and autoresearch rules are documented
in [AGENTS.md](AGENTS.md). See [results/](results/) for recorded benchmark and
cycle receipts.

## Hardware and prerequisites

`studio` runs natively on **any Apple Silicon Mac** that satisfies three runtime capability checks (no hardcoded Mac model ID):

| Requirement | Runtime Check | Notes |
| --- | --- | --- |
| **Apple Silicon Unified Memory** | `device.hasUnifiedMemory` | Zero-copy unified CPU/GPU arena |
| **Metal 4+ API** | `[device newMTL4CommandQueue]` | Requires macOS 26/27+ with Metal 4 (`MTL4*`, `MTLResidencySet`) |
| **Apple GPU Family 9+** | `[device supportsFamily:MTLGPUFamilyApple9]` | Apple **M3 / M4 / M5+** (cumulative in Metal; required for native `bfloat16` `simdgroup_matrix` kernels; M1/M2 lack Apple9) |
| **GPU Working-Set Fit** | `weights + BF16 KV + scratch <= device.recommendedMaxWorkingSetSize` | `Qwen3-Coder-30B-A3B` needs `~28.25 GiB` @ 128k BF16 KV (**48 GiB+ Mac**), or `~19–25 GiB` @ 32k–104k BF16 KV (**32–36 GiB M3/M4/M5 MacBook Air/Pro**; auto-sized if `--max-seq-len` omitted, with automatic ~20 GiB staged GPU boot packing) |
| **Toolchain** | Rust (edition 2024), `xcrun metal`, `xcrun metallib` | Compiles `.metal` shaders offline at build time |

Reference machine used for all benchmark measurements in this repo: **Apple Mac Studio (`Mac16,9`)**, M4 Max (16 CPU cores, 40 GPU cores `applegpu_g16s`), 64 GiB unified memory @ 546 GB/s (`recommendedMaxWorkingSetSize ≈ 51.84 GiB`, max single buffer `~38.88 GiB`), macOS 27.2.1 (`26B131`), Rust `1.100.0`, reference oracle `.venv` (`mlx-lm 0.32.2` / `mlx 0.32.5`).

Hardware selection and tuning belong in engine code, not user configuration. Do
not introduce GPU selectors, hardware profiles, fallback backends, or runtime
tuning configs.

## Memory and KV budget (`Qwen3-Coder-30B-A3B-Instruct`)

The 16.00 GiB checkpoint and full unquantized 16-bit `bfloat16` paged KV cache
fit comfortably inside the 51.84 GiB M4 Max GPU working set with zero KV
quantization and ample headroom for 256k context expansion:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Apple M4 Max Unified Memory — 64.00 GiB @ 546 GB/s (51.84 GiB GPU budget)  │
│  ├─ Packed Model Weight Arena (mmap → MTLBuffer, 4 shards) ...... 16.00 GiB│
│  │    └─ 48 layers × Q4 weights + packed bfloat2 sb2 + 8-bit routers       │
│  ├─ Paged Strict-16-Bit BF16 KV Pool (128k floor: 8,192 × 16) ... 12.00 GiB│
│  │    └─ [48 layers, 4 KV heads, 8,192 blocks, 16 tok, 128 dim, K+V]       │
│  │    └─ 96 KiB / token (24.00 GiB @ 256k max context: 16,384 blocks)      │
│  ├─ Metal 4 Single-Stream + Batched Scratch & Page Tables ....... ~0.14 GiB│
│  │    └─ B=1024 prefill/MoE scratch, Split-KV buffers, C=16 logits/tables  │
│  ├─ Remaining GPU Working-Set Headroom .......................... ~23.7 GiB│
│  └─ macOS System & Page-Cache Headroom .......................... ~12.2 GiB│
└────────────────────────────────────────────────────────────────────────────┘
```

| Pool | Capacity | Measured / Budget | Code |
| --- | --- | --- | --- |
| **Model Weights (4-bit MLX + 8-bit router)** | 1,351 tensors across 4 shards | `16.00 GiB` (~`1.72 GB` active/tok) | `studio-model`, `loader.rs` |
| **Paged BF16 KV Pool (128k floor)** | `131,072` tokens (`8,192` × 16-tok blocks) | `12.00 GiB` (`96 KiB/tok`, strict BF16) | `qwen3_engine.m`, `kv_cache.rs` |
| **Paged BF16 KV Pool (256k max)** | `262,144` tokens (`16,384` × 16-tok blocks) | `24.00 GiB` (`--max-seq-len 262144`) | `studio-model::MAX_CONTEXT_SUPPORTED` |
| **O(1) Prefix Cache** | Full block pool (`PrefixKvManager`) | Zero-copy refcounted sharing + leaf-first LRU | `crates/studio-serve/src/kv_cache.rs` |
| **Metal 4 Scratch & Residency** | 67 pre-resident `MTLAllocation`s | `~144 MiB` (`B<=1024`, `C<=16`), zero per-step alloc | `qwen3_engine.m` |

## Models: symlinks only

Every checkpoint must be exposed through **`./models/{name}`**, relative to the
repository root. Run `studio` commands from the repository root. Each entry is a
symlink to an existing checkpoint directory containing its weights, tokenizer,
and metadata. Do not copy weights into the repository.

For a fresh checkout and the current provider:

```bash
# Manual download only; prints the checkpoint directory and reuses cached files.
checkpoint="$(hf download rao-studios/Qwen3-Coder-30B-A3B-Instruct-mlx-4bit --quiet)"
mkdir -p models
ln -s "$checkpoint" models/qwen3-coder-30b-a3b-4bit

# Qwen4-35B-A3B (text checkpoint, saves 0.83 GiB vs VLM build):
# q4_ckpt="$(hf download mlx-community/Qwen4-35B-A3B-4bit-text --quiet)"
# ln -s "$q4_ckpt" models/qwen4-35b-a3b-4bit

# Optional: enable universal draft-model speculative decoding (Qwen3 only)
# draft="$(hf download mlx-community/Qwen3-0.6B-4bit --quiet)"
# ln -s "$draft" models/qwen3-0.6b-4bit
```

If `hf` is not installed, use `uvx hf download` instead
([Hugging Face CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli)).
For an already-downloaded checkpoint, point `checkpoint` to its existing
snapshot directory. Missing, broken, or non-symlink entries fail fast and loudly
instead of scanning caches or downloading at startup.

Providers must use their fixed `models/{name}` entry: **no model-path flags,
configuration files, environment overrides, cache scanning, or automatic
downloads**. `--model-dir` is explicitly rejected. All of `models/*` (except
`models/README.md`) is excluded from Git.

## Build and use

Build the full release workspace (Rust crates + Objective-C Metal 4 bridge +
offline `.metallib` shaders):

```bash
cargo build --release
```

Start the OpenAI-compatible HTTP/SSE server (default `127.0.0.1:8080`, strict
16-bit BF16 KV defaulting to `131,072` context on 48 GiB+ Macs or auto-sizing
to GPU working-set memory on 32–36 GiB Macs):

```bash
./target/release/studio serve --port 8080
# Or with 256k max context for Qwen3 (24 GiB unquantized BF16 KV pool):
./target/release/studio serve --port 8080 --max-seq-len 262144
# Or serve Qwen4-35B-A3B with 512k context and 24 recurrent prefix-cache snapshot slots:
./target/release/studio serve --model qwen4-35b-a3b-4bit --port 8088 --max-seq-len 524288 --snapshot-slots 24
```

Query the live server with any OpenAI-compatible client or coding agent:

```bash
curl -s http://127.0.0.1:8080/health | jq
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-coder-30b-a3b-4bit",
    "messages": [{"role": "user", "content": "Write a concise Rust ring buffer."}],
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Supported HTTP endpoints:
- `GET /health` — hardware contract, KV policy, paged block pool, and prefix cache stats
- `GET /v1/models` — served model metadata
- `POST /v1/chat/completions` — streaming SSE & non-streaming, OpenAI `tools` / `delta.tool_calls`, `prompt_tokens_details.cached_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`, and automatic client-disconnect cancellation
- `POST /v1/completions` — raw prompt completions (streaming & non-streaming)

### CLI & Verification Commands

| Command | Purpose |
| --- | --- |
| `./target/release/studio serve [--model <name>] [--host 127.0.0.1] [--port 8080] [--max-seq-len 131072] [--snapshot-slots 24]` | Start the continuous-batching OpenAI HTTP/SSE server (up to `262144` ctx for Qwen3, up to `1048576` ctx for Qwen4) |
| `./target/release/studio generate [--model <name>] --prompt "..." [--max-tokens 256] [--temperature 0.0]` | Interactive single-stream CLI generation |
| `./target/release/studio recommend [--ram-gb N] [--context 128k] [--task coding\|general\|all] [--hf-search [query]] [--json]` | Detect any Apple Silicon Mac's unified RAM & Metal working-set limit and recommend the best model with strict 16-bit BF16 KV math (labeling native `studio serve` vs `mlx-lm`) |
| `./scripts/run_test_cycle.sh` | Bounded (`<= 300s`) Qwen3 build, unit test, Metal 4 probe, `44/44` parity, and `128k`-KV decode receipt harness (`results/latest.md` + `results/cycle-*.json`) |
| `./scripts/run_qwen4_cycle.sh` | Bounded (`<= 300s`) Qwen4 build, unit test, Metal 4 probe, schema inspect, `60/60` parity, and `128k`-KV decode receipt harness (`results/qwen4-latest.md` + `results/qwen4-cycle-*.json`) |
| `.venv/bin/python benchmarks/studio_serve_bench.py` | Full 6-part live `studio serve` benchmark & coding-agent verification suite (`results/serve-bench.{json,md}`) |
| `./target/release/studio parity [--model <name>] [--batch]` | Verify golden logit parity (`44/44` / `33/33` for Qwen3; `60/60` / `35/35` for Qwen4) against MLX |
| `./target/release/studio profile [--model <name>] [--batch]` | Inspect per-kernel `MTL4CounterHeap` GPU timestamps & bandwidth breakdown |
| `./target/release/studio bench [--model <name>] [--tokens 256] [--max-seq-len 131072] [--32k]` | Measure raw single-stream Metal 4 decode TPS & roofline bandwidth |
| `./target/release/studio probe` | Verify Metal 4+, Apple GPU Family 9+, GPU working set, Metal 4 compute, and streaming memory bandwidth |
| `./target/release/studio inspect-model [--model <name>]` | Validate `./models/{name}` symlink, shard layout, and strict 16-bit BF16 KV budget |
| `.venv/bin/python benchmarks/mlx_baseline.py` | Re-run the Qwen3 `mlx-lm 0.32.2` reference baseline (`results/baseline-mlx-lm.{json,md}`) |
| `.venv-qwen4/bin/python benchmarks/qwen4_mlx_baseline.py` | Re-run the Qwen4 `mlx-lm` PR #2140 reference baseline (`results/baseline-qwen4-mlx-lm.{json,md}`) |
