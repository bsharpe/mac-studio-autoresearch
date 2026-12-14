# Latest Qwen4 Autoresearch Cycle Receipt

- **Timestamp:** `20261211-123630`
- **Status:** `PASS` (exit `0`, elapsed `13s / 300s`)
- **Real Model Executed:** `true` (`Qwen4-35B-A3B` 4-bit MLX, strict 16-bit `bfloat16` KV @ 128k, `20 KiB/tok`)
- **Hardware:** `Mac16,9` (`iogpu.wired_limit_mb=0`)
- **Git Revision:** `5b9c16d` (dirty=`true`)
- **Model Symlink:** `models/qwen4-35b-a3b-4bit` -> `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`
- **Receipt JSON:** `results/qwen4-cycle-20261211-123630.json`

| Stage | Status |
| :--- | :--- |
| Build (`cargo build --release`) | `pass` |
| Unit Tests (`cargo test --release`) | `pass` |
| Metal 4 Probe (`studio probe`) | `pass` |
| Qwen4 Schema Inspect (`studio inspect-model --model qwen4-35b-a3b-4bit`) | `pass` |
| Golden Logit Parity (`studio parity --model qwen4-35b-a3b-4bit`) | `pass` |
| Real 128k-KV Decode Bench (`studio bench --model qwen4-35b-a3b-4bit`) | `pass` |

## Qwen4 Measurements
| Metric | Value |
| :--- | ---: |
| **Wired GPU Active Weights / PLE n-gram mmap** | `18.39 GiB` / `10.73 GiB` |
| **Cold Load (18.39 GiB arena + 128k 16-bit KV)** | **`0.941 s`** |
| **Single-Stream Decode TPS (wall, 256 tok)** | **`138.8 tok/s`** |
| **Single-Stream Decode TPS (GPU)** | **`138.8 tok/s`** (`281.9 GB/s`, `51.6%` of 546 GB/s) |
| **Golden Top-1 Exact Match / Min Cosine** | **`60/60`** (`cos=0.99961`) |
| **Metal 4 Streaming Bandwidth (256 MiB × 8)** | `502.1 GB/s` |
