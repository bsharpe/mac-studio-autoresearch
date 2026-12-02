# Baseline Receipt: `mlx-lm` on Mac Studio (`Mac16,9`)

- **Timestamp (UTC):** `2026-12-02T18:51:29.620763+00:00`
- **Engine:** `mlx-lm 0.32.2` / `mlx 0.32.5`
- **GPU:** `Apple M4 Max` (`applegpu_g16s`), 64.0 GiB unified memory (max recommended working set: 51.84 GiB, `iogpu.wired_limit_mb=0`)
- **Model:** `models/qwen3-coder-30b-a3b-4bit` (`604160511eb5f82a34195958438deb4a3005153e`)
- **KV Cache Dtype:** `mlx.core.bfloat16` (unquantized)

| Benchmark | Metric | Measured Value |
| :--- | :--- | ---: |
| **Cold Load** | Load + materialize weights | **2.906 s** (16.00 GiB active) |
| **Single-Stream (Short)** | Decode TPS (256 tok, greedy) | **137.0 tok/s** |
| **Single-Stream (Short)** | TTFT (57 prompt tok) | **247.6 ms** |
| **32k Context** | Cold Prefill TPS (32768 tok) | **692.9 tok/s** (47292 ms) |
| **32k Context** | Warm-Prefix TTFT (29 delta tok) | **288.7 ms** |
| **32k Context** | Decode TPS @ 32k KV | **59.2 tok/s** (peak 19.09 GiB) |
| **Concurrent (`C=4`, 4k)** | Aggregate Decode TPS | **183.2 tok/s** (45.8 tok/s/stream) |
| **Concurrent (`C=4`, 4k)** | Prefill TPS (16k total tok) | **1549.1 tok/s** (peak 20.22 GiB) |
| **Coding Correctness** | Unit tests executed on generated code | **PASS (6/6)** |
