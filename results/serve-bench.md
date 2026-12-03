# Live Serving & Coding-Agent Benchmark Receipt (`studio serve` vs `mlx-lm 0.32.2`)

- **Timestamp (UTC):** `2026-12-03T04:03:58.535903+00:00`
- **Hardware:** `Mac16,9` (Apple M4 Max, 64 GiB @ 546 GB/s)
- **Model:** `qwen3-coder-30b-a3b-4bit` (`604160511eb5f82a34195958438deb4a3005153e`)
- **KV Cache:** `bfloat16 (strict 16-bit unquantized)` @ `131072` context floor (paged 16-tok blocks + O(1) prefix cache)

| Benchmark | `studio serve` (Custom Metal 4) | `mlx-lm 0.32.2` Baseline | Speedup |
| :--- | ---: | ---: | ---: |
| **Server Cold Boot (16 GiB + 12 GiB 128k KV)** | **`1.712 s`** | `2.906 s` | **1.70x** |
| **Single-Stream Short Decode (SSE, 256 tok)** | **`190.4 tok/s`** (TTFT `80.2 ms`) | `137.0 tok/s` (TTFT `247.6 ms`) | **1.39x** |
| **32k Context Cold Prefill** | **`544.0 tok/s`** (`60.2 s`) | `692.9 tok/s` (`47.3 s`) | **0.79x** |
| **32k Warm-Prefix TTFT (delta `29` tok)** | **`152.2 ms`** (`32768` cached) | `288.7 ms` | **1.90x** |
| **32k Context Decode (128 tok)** | **`76.2 tok/s`** | `59.2 tok/s` | **1.29x** |
| **Concurrent `C=4` (4k warm shared prefix, 256×4)** | **`217.9 tok/s`** (`54.5`/stream, `99.6%` hit) | `183.2 tok/s` (`45.8`/stream) | **1.19x** |
| **Concurrent `C=4` (4k cold arrival, 256×4)** | **`216.0 tok/s`** (`12288` cached) | `183.2 tok/s` | **1.18x** |
| **Coding Correctness (6 live exec unit tests)** | **`PASS (6/6)`** | `PASS (6/6)` | **100%** |
| **Multi-Turn Coding-Agent Tool Calling (SSE)** | **`PASS`** (`fn=read_file`, Turn 2 `95.9 ms`, `336` cached) | — | **Verified** |
