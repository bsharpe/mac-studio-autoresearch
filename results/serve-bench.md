# Live Serving & Coding-Agent Benchmark Receipt (`studio serve` vs `mlx-lm 0.32.2`)

- **Timestamp (UTC):** `2026-12-03T12:13:48.297361+00:00`
- **Hardware:** `Mac16,9` (Apple M4 Max, 64 GiB @ 546 GB/s)
- **Model:** `qwen3-coder-30b-a3b-4bit` (`604160511eb5f82a34195958438deb4a3005153e`)
- **KV Cache:** `bfloat16 (strict 16-bit unquantized)` @ `131072` context floor (paged 16-tok blocks + O(1) prefix cache)

| Benchmark | `studio serve` (Custom Metal 4) | `mlx-lm 0.32.2` Baseline | Speedup |
| :--- | ---: | ---: | ---: |
| **Server Cold Boot (16 GiB + 12 GiB 128k KV)** | **`1.682 s`** | `2.906 s` | **1.73x** |
| **Single-Stream Short Decode (SSE, 256 tok)** | **`200.0 tok/s`** (TTFT `79.7 ms`) | `137.0 tok/s` (TTFT `247.6 ms`) | **1.46x** |
| **32k Context Cold Prefill** | **`583.8 tok/s`** (`56.1 s`) | `692.9 tok/s` (`47.3 s`) | **0.84x** |
| **32k Warm-Prefix TTFT (delta `29` tok)** | **`151.6 ms`** (`32768` cached) | `288.7 ms` | **1.90x** |
| **32k Context Decode (128 tok)** | **`77.9 tok/s`** | `59.2 tok/s` | **1.32x** |
| **Concurrent `C=4` (4k warm shared prefix, 256×4)** | **`222.1 tok/s`** (`55.5`/stream, `99.6%` hit) | `183.2 tok/s` (`45.8`/stream) | **1.21x** |
| **Concurrent `C=4` (4k cold arrival, 256×4)** | **`226.3 tok/s`** (`12288` cached) | `183.2 tok/s` | **1.24x** |
| **Coding Correctness (6 live exec unit tests)** | **`PASS (6/6)`** | `PASS (6/6)` | **100%** |
| **Multi-Turn Coding-Agent Tool Calling (SSE)** | **`PASS`** (`fn=read_file`, Turn 2 `99.7 ms`, `336` cached) | — | **Verified** |
