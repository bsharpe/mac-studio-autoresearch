# Baseline Receipt: Qwen4-35B-A3B (`mlx-lm` PR #2140) on Mac Studio (`Mac16,9`)

- **Timestamp (UTC):** `2026-12-11T17:19:34.424586+00:00`
- **Engine:** `mlx-lm 0.32.3.dev27+g7b35ab571` (PR #2140 `qwen4_exp`) / `mlx 0.32.5`
- **GPU:** `Apple M4 Max` (`applegpu_g16s`), 64.0 GiB unified memory (max recommended working set: 51.84 GiB, `iogpu.wired_limit_mb=0`)
- **Model:** `models/qwen4-35b-a3b-4bit` (`a273992c21ffb7ce7fdfd67c360a6497d5bb364f`)
- **KV Cache Dtype:** `mlx.core.bfloat16` (unquantized; indexer cache: `mlx.core.bfloat16`)

| Benchmark | Metric | Measured Value |
| :--- | :--- | ---: |
| **Cold Load** | Load + materialize weights | **5.211 s** (29.12 GiB active) |
| **Single-Stream (Short)** | Decode TPS (256 tok, greedy) | **74.9 tok/s** |
| **Single-Stream (Short)** | TTFT (72 prompt tok) | **159.4 ms** |
| **32k Context** | Cold Prefill TPS (32768 tok) | **1561.7 tok/s** (20985 ms) |
| **32k Context** | Warm-Prefix TTFT (30 delta tok) | **122.0 ms** |
| **32k Context** | Decode TPS @ 32k KV | **65.8 tok/s** (peak 30.12 GiB) |
| **Concurrent (`C=4`, 4k)** | Aggregate Decode TPS | **166.6 tok/s** (41.7 tok/s/stream) |
| **Concurrent (`C=4`, 4k)** | Prefill TPS (16k total tok) | **1514.9 tok/s** (peak 38.24 GiB) |
| **Coding Correctness** | Unit tests executed on generated code | **PASS (6/6)** |
