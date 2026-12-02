# Latest Autoresearch Cycle Receipt

- **Timestamp:** `20261202-133641`
- **Status:** `PASS` (exit `0`, elapsed `11s / 300s`)
- **Real Model Executed:** `true` (`Qwen3-Coder-30B-A3B-Instruct` 4-bit MLX, strict 16-bit `bfloat16` KV @ 128k)
- **Hardware:** `Mac16,9` (`iogpu.wired_limit_mb=0`)
- **Git Revision:** `f8b14f3` (dirty=`true`)
- **Model Symlink:** `models/qwen3-coder-30b-a3b-4bit` -> `604160511eb5f82a34195958438deb4a3005153e`
- **Receipt JSON:** `results/cycle-20261202-133641.json`

| Stage | Status |
| :--- | :--- |
| Build (`cargo build --release`) | `pass` |
| Unit Tests (`cargo test --release`) | `pass` |
| Metal 4 Probe (`studio probe`) | `pass` |
| Golden Logit Parity (`studio parity`) | `pass` |
| Real 128k-KV Decode Bench (`studio bench`) | `pass` |

## Real Model Measurements vs `mlx-lm` Baseline
| Metric | Custom Metal 4 | `mlx-lm 0.32.2` Baseline |
| :--- | ---: | ---: |
| **Cold Load (16 GiB weights + 12 GiB 128k KV)** | **`1.062 s`** | `2.906 s` |
| **Single-Stream Decode TPS (wall, 256 tok)** | **`172.4 tok/s`** | `137.0 tok/s` |
| **Single-Stream Decode TPS (GPU)** | **`172.4 tok/s`** (`296.1 GB/s`, `54.2%` of 546 GB/s) | — |
| **Golden Top-1 Exact Match / Min Cosine** | **`44/44`** (`cos=0.999302`) | Reference Oracle |
| **Metal 4 Streaming Bandwidth (256 MiB × 8)** | `451.9 GB/s` | 546 GB/s Peak |
