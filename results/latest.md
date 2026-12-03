# Latest Autoresearch Cycle Receipt

- **Timestamp:** `20261203-065134`
- **Status:** `PASS` (exit `0`, elapsed `12s / 300s`)
- **Real Model Executed:** `true` (`Qwen3-Coder-30B-A3B-Instruct` 4-bit MLX, strict 16-bit `bfloat16` KV @ 128k)
- **Hardware:** `Mac16,9` (`iogpu.wired_limit_mb=0`)
- **Git Revision:** `c4b3a23` (dirty=`true`)
- **Model Symlink:** `models/qwen3-coder-30b-a3b-4bit` -> `604160511eb5f82a34195958438deb4a3005153e`
- **Receipt JSON:** `results/cycle-20261203-065134.json`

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
| **Cold Load (16 GiB weights + 12 GiB 128k KV)** | **`0.974 s`** | `2.906 s` |
| **Single-Stream Decode TPS (wall, 256 tok)** | **`207.5 tok/s`** | `137.0 tok/s` |
| **Single-Stream Decode TPS (GPU)** | **`207.5 tok/s`** (`356.3 GB/s`, `65.3%` of 546 GB/s) | — |
| **Golden Top-1 Exact Match / Min Cosine** | **`44/44`** (`cos=0.999348`) | Reference Oracle |
| **Metal 4 Streaming Bandwidth (256 MiB × 8)** | `460 GB/s` | 546 GB/s Peak |
