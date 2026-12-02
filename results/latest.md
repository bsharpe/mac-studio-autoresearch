# Latest Autoresearch Cycle Receipt

- **Timestamp:** `20261202-115730`
- **Status:** `PASS` (exit `0`, elapsed `4s / 300s`)
- **Hardware:** `Mac16,9` (`iogpu.wired_limit_mb=0`)
- **Git Revision:** `uncommitted` (dirty=`true`)
- **Model Symlink:** `models/qwen3-coder-30b-a3b-4bit` -> `604160511eb5f82a34195958438deb4a3005153e`
- **Receipt JSON:** `results/cycle-20261202-115730.json`

| Stage | Status |
| :--- | :--- |
| Build (`cargo build --release`) | `pass` |
| Unit Tests (`cargo test --release`) | `pass` |
| Metal 4 Probe (`studio probe`) | `pass` |
| Model Contract (`studio inspect-model`) | `pass` |

## Key Measurements
- **Metal 4 Streaming Bandwidth (256 MiB × 8):** `410.2 GB/s` (546 GB/s theoretical peak)
- **Metal 4 MLX-4bit GEMV (4096×2048):** `164.3 GB/s` (max abs err `0.0000012718586219762074`)
- **Zero-Copy Safetensors `mmap` + Header Verify:** `1.03 ms` (`1351` tensors across 4 shards)
