#!/usr/bin/env python3
"""
Baseline benchmark for Qwen4-35B-A3B (4-bit MLX, text path) on Mac Studio (Mac16,9).

Targets ml-explore/mlx-lm PR #2140 (`mlx_lm.models.qwen4_exp`) against the
repo-contract symlink `./models/qwen4-35b-a3b-4bit` (recommended checkpoint:
`mlx-community/Qwen4-35B-A3B-4bit-text`).

Matches the `results/baseline-mlx-lm.json` schema and measures:
  1. Cold model load time (mlx_lm.load + materialize)
  2. Single-stream short-context TTFT & decode TPS (greedy, 256 tokens)
  3. 32k-token context: cold prefill TPS, warm-prefix TTFT, and 32k decode TPS
  4. Concurrent C=4 throughput via batch_generate (4k shared prefix + 4 queries, 256 tokens each)
  5. Real coding correctness check (executes generated Python code against 6 unit tests)

Outputs structured JSON + Markdown receipts in results/baseline-qwen4-mlx-lm.{json,md}.
Run in a dedicated oracle venv containing mlx-lm PR #2140 (do NOT modify `.venv`).
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
from mlx_lm.models import cache as cache_mod
from mlx_lm.sample_utils import make_sampler


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "qwen4-35b-a3b-4bit"
RESULTS_DIR = ROOT / "results"


def sysctl_val(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return "unknown"


def make_synthetic_repo_prefix(tokenizer: Any, target_tokens: int) -> str:
    """Deterministic synthetic Rust/Python codebase context sized to target_tokens."""
    block = (
        "// File: crates/engine/src/module_{idx:04d}.rs\n"
        "pub struct PagedKvBlock_{idx:04d} {{\n"
        "    pub block_id: u32,\n"
        "    pub ref_count: u32,\n"
        "    pub prefix_hash: u64,\n"
        "    pub token_count: u16,\n"
        "    pub layer_stride_bytes: usize,\n"
        "}}\n\n"
        "impl PagedKvBlock_{idx:04d} {{\n"
        "    pub fn capacity_bytes(&self, kv_heads: usize, head_dim: usize) -> usize {{\n"
        "        // Strict 16-bit KV: 2 bytes * 2 (K+V) * kv_heads * head_dim * token_count\n"
        "        (self.token_count as usize) * kv_heads * head_dim * 4\n"
        "    }}\n"
        "    pub fn can_evict(&self) -> bool {{\n"
        "        self.ref_count == 0 && self.prefix_hash != 0\n"
        "    }}\n"
        "}}\n\n"
    )
    chunks: list[str] = [
        "You are a systems engineer reviewing a Rust + Metal 4 inference engine repository.\n"
        "Here are the relevant source files from the workspace:\n\n"
    ]
    idx = 0
    while len(chunks) < 5000:
        chunks.append(block.format(idx=idx))
        idx += 1
        if idx % 20 == 0:
            joined = "".join(chunks)
            toks = tokenizer.encode(joined)
            if len(toks) >= target_tokens:
                return tokenizer.decode(toks[:target_tokens])
    joined = "".join(chunks)
    return tokenizer.decode(tokenizer.encode(joined)[:target_tokens])


def apply_qwen4_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Apply Qwen4 chat template, explicitly setting enable_thinking when supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def run_single_stream(
    model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    prompt_cache: list[Any] | None = None,
) -> dict[str, Any]:
    sampler = make_sampler(temp=0.0)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_resp = None
    chunks: list[str] = []
    gen_tokens = 0

    for resp in mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt=prompt_tokens,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=prompt_cache,
    ):
        if first_tok_t is None:
            first_tok_t = time.perf_counter()
        chunks.append(resp.text)
        gen_tokens = resp.generation_tokens
        last_resp = resp

    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else None
    total_s = t_end - t0

    return {
        "prompt_tokens": int(last_resp.prompt_tokens) if last_resp else len(prompt_tokens),
        "generation_tokens": int(gen_tokens),
        "prompt_tps": float(last_resp.prompt_tps) if last_resp else 0.0,
        "generation_tps": float(last_resp.generation_tps) if last_resp else 0.0,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "wall_s": round(total_s, 3),
        "peak_memory_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "text": "".join(chunks),
    }


def inspect_qwen4_kv_cache(model: Any, prompt_cache: list[Any]) -> tuple[str, str, int]:
    """Read KV dtype, indexer dtype, and KV offset from Qwen4's first full-attention CacheList."""
    fa_idx = getattr(model.model, "first_attention", 3)
    entry = prompt_cache[fa_idx]
    # mlx_lm/models/qwen4_exp/model.py:100 stores CacheList(KVCache(), KVCache())
    attn_kv = entry[0] if hasattr(entry, "__getitem__") else entry
    idx_kv = entry[1] if hasattr(entry, "__getitem__") else None
    kv_dtype = (
        str(attn_kv.keys.dtype)
        if getattr(attn_kv, "keys", None) is not None
        else "unknown"
    )
    idx_dtype = (
        str(idx_kv.keys.dtype)
        if idx_kv is not None and getattr(idx_kv, "keys", None) is not None
        else "unknown"
    )
    kv_offset = int(attn_kv.offset) if hasattr(attn_kv, "offset") else -1
    return kv_dtype, idx_dtype, kv_offset


def verify_coding_correctness(model: Any, tokenizer: Any) -> dict[str, Any]:
    prompt = apply_qwen4_chat_template(
        tokenizer,
        [
            {
                "role": "system",
                "content": "You are an expert Python programmer. Return only clean Python code inside a single ```python``` fenced block with no extra commentary.",
            },
            {
                "role": "user",
                "content": (
                    "Implement two functions in Python:\n"
                    "1. `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`: "
                    "merges overlapping or touching closed intervals [a, b] and returns them sorted by start.\n"
                    "2. `kahn_toposort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None`: "
                    "returns the lexicographically smallest topological ordering of nodes 0..num_nodes-1 "
                    "for directed edges (u, v), or None if a cycle exists."
                ),
            },
        ],
        enable_thinking=False,
    )
    prompt_tokens = tokenizer.encode(prompt)
    res = run_single_stream(model, tokenizer, prompt_tokens, max_tokens=512)
    text = re.sub(r"<think>.*?</think>", "", res["text"], flags=re.DOTALL).strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    code = m.group(1) if m else text

    ns: dict[str, Any] = {}
    passed = 0
    total = 0
    error = None
    try:
        exec(code, ns, ns)
        merge_intervals = ns["merge_intervals"]
        kahn_toposort = ns["kahn_toposort"]

        tests = [
            lambda: merge_intervals([]) == [],
            lambda: merge_intervals([(5, 6), (1, 3), (2, 4)]) == [(1, 4), (5, 6)],
            lambda: merge_intervals([(1, 2), (2, 3), (5, 8), (6, 7)]) == [(1, 3), (5, 8)],
            lambda: kahn_toposort(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3],
            lambda: kahn_toposort(4, [(2, 1), (3, 1), (1, 0)]) == [2, 3, 1, 0],
            lambda: kahn_toposort(3, [(0, 1), (1, 2), (2, 0)]) is None,
        ]
        total = len(tests)
        for fn in tests:
            if fn():
                passed += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return {
        "passed": passed,
        "total": total,
        "ok": (passed == total and total > 0 and error is None),
        "error": error,
        "generation_tps": res["generation_tps"],
        "generation_tokens": res["generation_tokens"],
        "ttft_ms": res["ttft_ms"],
    }


def main() -> int:
    if not MODEL_PATH.is_symlink() or not MODEL_PATH.exists():
        print(
            f"ERROR: Missing model symlink at {MODEL_PATH} "
            "(create symlink to mlx-community/Qwen4-35B-A3B-4bit-text).",
            file=sys.stderr,
        )
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dev_info = mx.device_info()

    print(f"[1/5] Loading Qwen4 model from {MODEL_PATH} ...")
    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(MODEL_PATH))
    if not hasattr(model, "model") or not hasattr(model.model, "hyper_connection_mixer"):
        print(
            "ERROR: Loaded model is not Qwen4 (`mlx_lm.models.qwen4_exp`). "
            "Install mlx-lm from ml-explore/mlx-lm PR #2140 in a separate oracle venv.",
            file=sys.stderr,
        )
        return 1
    mx.eval(model.parameters())
    cold_load_s = round(time.perf_counter() - t_load0, 3)
    active_mem_after_load_gib = round(mx.get_active_memory() / (1024**3), 3)
    print(f"      Loaded in {cold_load_s:.3f}s (active GPU mem: {active_mem_after_load_gib:.2f} GiB)")

    # Short warmup (JIT / Metal pipeline compile)
    warmup_toks = tokenizer.encode("Hello")
    _ = run_single_stream(model, tokenizer, warmup_toks, max_tokens=8)

    # 2. Single-stream short-context decode
    print("[2/5] Measuring single-stream short-context decode (256 tokens, greedy) ...")
    short_prompt = apply_qwen4_chat_template(
        tokenizer,
        [
            {"role": "system", "content": "You are a systems programming expert."},
            {
                "role": "user",
                "content": "Explain how Metal 4 command buffers and simdgroup_matrix multiply-accumulate work on Apple M4 Max GPUs for 4-bit quantized GEMV and GEMM kernels.",
            },
        ],
        enable_thinking=False,
    )
    short_toks = tokenizer.encode(short_prompt)
    short_res = run_single_stream(model, tokenizer, short_toks, max_tokens=256)
    print(
        f"      prompt={short_res['prompt_tokens']} tok, gen={short_res['generation_tokens']} tok, "
        f"TTFT={short_res['ttft_ms']} ms, prefill={short_res['prompt_tps']:.1f} tok/s, "
        f"decode={short_res['generation_tps']:.1f} tok/s, peak={short_res['peak_memory_gib']:.2f} GiB"
    )

    # 3. 32k context cold prefill + warm-prefix TTFT + 32k decode
    print("[3/5] Measuring 32k context prefill + warm-prefix TTFT + decode ...")
    prefix_32k_text = make_synthetic_repo_prefix(tokenizer, target_tokens=32768)
    prefix_32k_toks = tokenizer.encode(prefix_32k_text)
    kv_cache = cache_mod.make_prompt_cache(model)

    cold_32k = run_single_stream(
        model, tokenizer, prefix_32k_toks, max_tokens=1, prompt_cache=kv_cache
    )
    kv_dtype, idx_dtype, kv_offset = inspect_qwen4_kv_cache(model, kv_cache)
    print(
        f"      32k cold prefill: {cold_32k['prompt_tokens']} tok @ {cold_32k['prompt_tps']:.1f} tok/s "
        f"(TTFT={cold_32k['ttft_ms']} ms, kv_dtype={kv_dtype}, idx_dtype={idx_dtype}, "
        f"kv_offset={kv_offset}, peak={cold_32k['peak_memory_gib']:.2f} GiB)"
    )

    followup_toks = tokenizer.encode(
        "\n\nQuestion: Summarize the memory layout of PagedKvBlock and how eviction works in 10 concise bullet points.\nAnswer:"
    )
    warm_32k = run_single_stream(
        model, tokenizer, followup_toks, max_tokens=128, prompt_cache=kv_cache
    )
    print(
        f"      32k warm turn: delta={warm_32k['prompt_tokens']} tok, warm TTFT={warm_32k['ttft_ms']} ms, "
        f"decode@32k={warm_32k['generation_tps']:.1f} tok/s, peak={warm_32k['peak_memory_gib']:.2f} GiB"
    )
    del kv_cache
    mx.clear_cache()

    # 4. Concurrent C=4 batch_generate (4k shared prefix + 4 distinct coding prompts)
    print("[4/5] Measuring C=4 concurrent throughput (4k prefix, 256 tokens x 4) ...")
    prefix_4k_text = make_synthetic_repo_prefix(tokenizer, target_tokens=4096)
    queries = [
        "Write a Rust unit test checking PagedKvBlock eviction behavior.",
        "Suggest three cache-locality improvements for PagedKvBlock.",
        "How should ref_count overflow be guarded in Rust for PagedKvBlock?",
        "Write a Metal compute kernel signature to copy FP16 KV blocks by block_id.",
    ]
    batch_prompts = [
        tokenizer.encode(prefix_4k_text + f"\n\nTask: {q}\nResponse:")
        for q in queries
    ]
    mx.reset_peak_memory()
    t_b0 = time.perf_counter()
    batch_resp = mlx_lm.batch_generate(
        model,
        tokenizer,
        prompts=batch_prompts,
        max_tokens=256,
        verbose=False,
    )
    t_b1 = time.perf_counter()
    bstats = batch_resp.stats
    c4_res = {
        "concurrency": 4,
        "prompt_tokens_total": int(bstats.prompt_tokens),
        "generation_tokens_total": int(bstats.generation_tokens),
        "prompt_tps": round(float(bstats.prompt_tps), 2),
        "generation_tps_aggregate": round(float(bstats.generation_tps), 2),
        "generation_tps_per_stream": round(float(bstats.generation_tps) / 4.0, 2),
        "wall_s": round(t_b1 - t_b0, 3),
        "peak_memory_gib": round(float(bstats.peak_memory), 3),
    }
    print(
        f"      C=4: agg_decode={c4_res['generation_tps_aggregate']:.1f} tok/s "
        f"({c4_res['generation_tps_per_stream']:.1f} tok/s/stream), "
        f"prompt={c4_res['prompt_tps']:.1f} tok/s, peak={c4_res['peak_memory_gib']:.2f} GiB"
    )
    mx.clear_cache()

    # 5. Real coding correctness test
    print("[5/5] Running real coding correctness check ...")
    code_res = verify_coding_correctness(model, tokenizer)
    print(
        f"      Coding check: {'PASS' if code_res['ok'] else 'FAIL'} "
        f"({code_res['passed']}/{code_res['total']}, error={code_res['error']})"
    )

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "is_real_model": True,
        "kv_precision": "bf16",
        "engine": "mlx-lm",
        "versions": {
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "python": platform.python_version(),
        },
        "hardware": {
            "model": sysctl_val("hw.model"),
            "device_name": dev_info.get("device_name"),
            "architecture": dev_info.get("architecture"),
            "memory_gib": round(dev_info.get("memory_size", 0) / (1024**3), 2),
            "max_recommended_working_set_gib": round(
                dev_info.get("max_recommended_working_set_size", 0) / (1024**3), 2
            ),
            "iogpu_wired_limit_mb": sysctl_val("iogpu.wired_limit_mb"),
        },
        "model": {
            "symlink": "models/qwen4-35b-a3b-4bit",
            "snapshot": Path(os.readlink(MODEL_PATH)).name,
        },
        "cold_load": {
            "load_s": cold_load_s,
            "active_memory_gib": active_mem_after_load_gib,
        },
        "single_stream_short": {k: v for k, v in short_res.items() if k != "text"},
        "context_32k": {
            "kv_dtype": kv_dtype,
            "indexer_kv_dtype": idx_dtype,
            "kv_offset_after_prefill": kv_offset,
            "cold_prefill": {k: v for k, v in cold_32k.items() if k != "text"},
            "warm_turn": {k: v for k, v in warm_32k.items() if k != "text"},
        },
        "concurrent_c4_4k": c4_res,
        "coding_correctness": code_res,
    }

    json_path = RESULTS_DIR / "baseline-qwen4-mlx-lm.json"
    md_path = RESULTS_DIR / "baseline-qwen4-mlx-lm.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    md = f"""# Baseline Receipt: Qwen4-35B-A3B (`mlx-lm` PR #2140) on Mac Studio (`{report['hardware']['model']}`)

- **Timestamp (UTC):** `{report['timestamp_utc']}`
- **Engine:** `mlx-lm {report['versions']['mlx_lm']}` (PR #2140 `qwen4_exp`) / `mlx {report['versions']['mlx']}`
- **GPU:** `{report['hardware']['device_name']}` (`{report['hardware']['architecture']}`), {report['hardware']['memory_gib']} GiB unified memory (max recommended working set: {report['hardware']['max_recommended_working_set_gib']} GiB, `iogpu.wired_limit_mb={report['hardware']['iogpu_wired_limit_mb']}`)
- **Model:** `{report['model']['symlink']}` (`{report['model']['snapshot']}`)
- **KV Cache Dtype:** `{kv_dtype}` (unquantized; indexer cache: `{idx_dtype}`)

| Benchmark | Metric | Measured Value |
| :--- | :--- | ---: |
| **Cold Load** | Load + materialize weights | **{cold_load_s:.3f} s** ({active_mem_after_load_gib:.2f} GiB active) |
| **Single-Stream (Short)** | Decode TPS (256 tok, greedy) | **{short_res['generation_tps']:.1f} tok/s** |
| **Single-Stream (Short)** | TTFT ({short_res['prompt_tokens']} prompt tok) | **{short_res['ttft_ms']:.1f} ms** |
| **32k Context** | Cold Prefill TPS ({cold_32k['prompt_tokens']} tok) | **{cold_32k['prompt_tps']:.1f} tok/s** ({cold_32k['ttft_ms']:.0f} ms) |
| **32k Context** | Warm-Prefix TTFT ({warm_32k['prompt_tokens']} delta tok) | **{warm_32k['ttft_ms']:.1f} ms** |
| **32k Context** | Decode TPS @ 32k KV | **{warm_32k['generation_tps']:.1f} tok/s** (peak {warm_32k['peak_memory_gib']:.2f} GiB) |
| **Concurrent (`C=4`, 4k)** | Aggregate Decode TPS | **{c4_res['generation_tps_aggregate']:.1f} tok/s** ({c4_res['generation_tps_per_stream']:.1f} tok/s/stream) |
| **Concurrent (`C=4`, 4k)** | Prefill TPS (16k total tok) | **{c4_res['prompt_tps']:.1f} tok/s** (peak {c4_res['peak_memory_gib']:.2f} GiB) |
| **Coding Correctness** | Unit tests executed on generated code | **{'PASS' if code_res['ok'] else 'FAIL'} ({code_res['passed']}/{code_res['total']})** |
"""
    md_path.write_text(md)
    print(f"\nWrote {json_path} and {md_path}")
    return 0 if code_res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
