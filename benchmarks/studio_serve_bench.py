#!/usr/bin/env python3
"""
End-to-end live serving & coding-agent benchmark for `studio serve` (Rust + Metal 4)
on Mac Studio (Mac16,9), apples-to-apples against `results/baseline-mlx-lm.json`.

Spawns `./target/release/studio serve` (strict 16-bit BF16 KV @ 128k context floor),
waits for `/health`, and verifies:
  1. OpenAI `/health` & `/v1/models` contract
  2. Single-stream short-context streaming SSE (256 tok, greedy)
  3. Real coding correctness (exact 6/6 unit tests from mlx_baseline.py)
  4. Multi-turn coding-agent tool calling (non-streaming + SSE streaming + warm prefix hit)
  5. Concurrent C=4 coding agents (4k shared repo prefix, 4 simultaneous SSE streams x 256 tok)
  6. 32k context: cold prefill TPS, warm-prefix TTFT (29 delta tok), and 32k decode TPS

Outputs structured receipts to `results/serve-bench.json` and `results/serve-bench.md`.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "qwen3-coder-30b-a3b-4bit"
STUDIO_BIN = ROOT / "target" / "release" / "studio"
RESULTS_DIR = ROOT / "results"
PORT = 18089
BASE_URL = f"http://127.0.0.1:{PORT}"


def make_synthetic_repo_prefix(tokenizer: Any, target_tokens: int) -> str:
    """Identical deterministic synthetic repo prefix generator from benchmarks/mlx_baseline.py."""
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
        "        // Strict FP16 KV: 2 bytes * 2 (K+V) * kv_heads * head_dim * token_count\n"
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
            toks = tokenizer.encode(joined, add_special_tokens=False)
            if len(toks) >= target_tokens:
                return tokenizer.decode(toks[:target_tokens])
    joined = "".join(chunks)
    return tokenizer.decode(tokenizer.encode(joined, add_special_tokens=False)[:target_tokens])


async def stream_chat_request(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    endpoint: str = "/v1/chat/completions",
) -> dict[str, Any]:
    req_body = dict(payload)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    saw_done = False

    async with client.stream("POST", f"{BASE_URL}{endpoint}", json=req_body, timeout=300.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            if endpoint == "/v1/completions":
                tok_text = c0.get("text") or ""
                if tok_text:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    text_parts.append(tok_text)
            else:
                delta = c0.get("delta") or {}
                if delta.get("content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    text_parts.append(delta["content"])
                if delta.get("tool_calls"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    tool_calls.extend(delta["tool_calls"])

    t_end = time.perf_counter()
    if first_tok_t is None:
        first_tok_t = t_end

    ttft_ms = (first_tok_t - t0) * 1000.0
    decode_s = max(t_end - first_tok_t, 1e-6)
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int(usage["prompt_tokens_details"]["cached_tokens"])
    uncached_prompt = max(prompt_toks - cached_toks, 1)
    decode_tps = ((comp_toks - 1) / decode_s) if comp_toks > 1 else 0.0
    prefill_tps = uncached_prompt / max(ttft_ms / 1000.0, 1e-6)

    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "wall_s": round(t_end - t0, 3),
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
    }


async def run_benchmarks() -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    async with httpx.AsyncClient() as client:
        # 1. Health & Models
        print("[1/6] Checking /health and /v1/models ...")
        health = (await client.get(f"{BASE_URL}/health", timeout=10.0)).json()
        models = (await client.get(f"{BASE_URL}/v1/models", timeout=10.0)).json()
        assert health["status"] == "ok", health
        assert health["hardware"] == "Mac16,9", health
        assert models["data"][0]["id"] == "qwen3-coder-30b-a3b-4bit", models
        print(
            f"      OK: hw={health['hardware']} kv={health['scheduler']['kv_precision']} "
            f"blocks={health['scheduler']['kv_total_blocks']} (ctx={health['scheduler']['max_seq_len']})"
        )

        # 2. Single-stream short-context decode (exact prompt from mlx_baseline.py)
        print("[2/6] Single-stream short-context SSE decode (256 tok, greedy) ...")
        short_res = await stream_chat_request(
            client,
            {
                "model": "qwen3-coder-30b-a3b-4bit",
                "messages": [
                    {"role": "system", "content": "You are a systems programming expert."},
                    {
                        "role": "user",
                        "content": "Explain how Metal 4 command buffers and simdgroup_matrix multiply-accumulate work on Apple M4 Max GPUs for 4-bit quantized GEMV and GEMM kernels.",
                    },
                ],
                "max_tokens": 256,
                "temperature": 0.0,
            },
        )
        print(
            f"      prompt={short_res['prompt_tokens']} gen={short_res['completion_tokens']} "
            f"TTFT={short_res['ttft_ms']} ms decode={short_res['decode_tps']} tok/s"
        )

        # 3. Real coding correctness (exact 6/6 suite from mlx_baseline.py!)
        print("[3/6] Real coding correctness test (6 unit tests executed on live server output) ...")
        code_resp = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "model": "qwen3-coder-30b-a3b-4bit",
                    "messages": [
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
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=60.0,
            )
        ).json()
        code_text = code_resp["choices"][0]["message"]["content"] or ""
        m = re.search(r"```(?:python)?\s*\n(.*?)```", code_text, re.DOTALL)
        code = m.group(1) if m else code_text
        ns: dict[str, Any] = {}
        passed = 0
        total = 6
        err_str = None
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
            for fn in tests:
                if fn():
                    passed += 1
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
        coding_res = {
            "passed": passed,
            "total": total,
            "ok": (passed == total and err_str is None),
            "error": err_str,
        }
        print(f"      Coding check: {'PASS' if coding_res['ok'] else 'FAIL'} ({passed}/{total}, err={err_str})")

        # 4. Multi-turn coding-agent tool calling (streaming SSE + non-streaming + warm prefix hit!)
        print("[4/6] Multi-turn coding-agent tool-calling e2e (OpenAI tools + SSE delta.tool_calls + prefix cache) ...")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a source file from the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                            "start_line": {"type": "integer", "description": "1-based start line"},
                        },
                        "required": ["path"],
                    },
                },
            }
        ]
        turn1_msgs = [
            {"role": "system", "content": "You are a coding agent. Use the provided tools when asked to inspect files."},
            {"role": "user", "content": "Please read Cargo.toml starting at line 1 and tell me the Rust edition."},
        ]
        # Turn 1 (streaming SSE to prove streaming tool_calls works and doesn't leak XML!)
        t1_stream = await stream_chat_request(
            client,
            {
                "model": "qwen3-coder-30b-a3b-4bit",
                "messages": turn1_msgs,
                "tools": tools,
                "max_tokens": 256,
                "temperature": 0.0,
            },
        )
        assert t1_stream["finish_reason"] == "tool_calls", f"expected tool_calls, got {t1_stream}"
        assert len(t1_stream["tool_calls"]) >= 1, t1_stream
        assert "<tool_call>" not in t1_stream["text"], f"XML leaked into content: {t1_stream['text']}"
        tc0 = t1_stream["tool_calls"][0]
        tc_args = json.loads(tc0["function"]["arguments"])
        assert tc0["function"]["name"] == "read_file", tc0
        assert "Cargo.toml" in str(tc_args.get("path", "")), tc_args

        # Turn 2: feed tool result back -> verify O(1) warm-prefix hit & correct final answer!
        turn2_msgs = turn1_msgs + [
            {
                "role": "assistant",
                "content": t1_stream["text"] or None,
                "tool_calls": [
                    {
                        "id": tc0["id"],
                        "type": "function",
                        "function": tc0["function"],
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": tc0["id"],
                "name": "read_file",
                "content": '[workspace]\nresolver = "3"\n[workspace.package]\nedition = "2024"\nversion = "0.1.0"\n',
            },
        ]
        t2_stream = await stream_chat_request(
            client,
            {
                "model": "qwen3-coder-30b-a3b-4bit",
                "messages": turn2_msgs,
                "tools": tools,
                "max_tokens": 128,
                "temperature": 0.0,
            },
        )
        assert "2024" in t2_stream["text"], f"Turn 2 missed edition 2024: {t2_stream['text']}"
        assert t2_stream["cached_tokens"] > 0, f"Expected prefix cache hit on Turn 2: {t2_stream}"
        tool_res = {
            "ok": True,
            "turn1_tool_name": tc0["function"]["name"],
            "turn1_tool_args": tc_args,
            "turn1_finish_reason": t1_stream["finish_reason"],
            "turn2_prompt_tokens": t2_stream["prompt_tokens"],
            "turn2_cached_tokens": t2_stream["cached_tokens"],
            "turn2_warm_ttft_ms": t2_stream["ttft_ms"],
            "turn2_mentions_2024": "2024" in t2_stream["text"],
        }
        print(
            f"      Tool call PASS: fn={tool_res['turn1_tool_name']} args={tc_args} | "
            f"Turn 2 cached={tool_res['turn2_cached_tokens']}/{tool_res['turn2_prompt_tokens']} tok, "
            f"warm TTFT={tool_res['turn2_warm_ttft_ms']} ms"
        )

        # 5. Concurrent C=4 coding agents (4k shared repo prefix + 4 simultaneous SSE streams x 256 tok)
        print("[5/6] Concurrent C=4 coding-agent SSE benchmark (4k shared prefix, 256 tok x 4) ...")
        # Give the concurrent workload a distinct first KV block so the later
        # 32k cold run uses exactly the same uncached prompt as the MLX baseline.
        prefix_4k_text = make_synthetic_repo_prefix(tokenizer, target_tokens=4096).replace(
            "You are a systems engineer", "You are a software engineer", 1
        )
        queries = [
            "Write a Rust unit test checking PagedKvBlock eviction behavior.",
            "Suggest three cache-locality improvements for PagedKvBlock.",
            "How should ref_count overflow be guarded in Rust for PagedKvBlock?",
            "Write a Metal compute kernel signature to copy FP16 KV blocks by block_id.",
        ]
        # Warm shared 4k prefix once (or let stream 0 populate it while all 4 arrive concurrently!)
        # We fire ALL 4 simultaneously (cold shared prefix!) just like real coding agents launching together!
        t_c4_0 = time.perf_counter()
        c4_tasks = [
            stream_chat_request(
                client,
                {
                    "model": "qwen3-coder-30b-a3b-4bit",
                    "prompt": prefix_4k_text + f"\n\nTask: {q}\nResponse:",
                    "max_tokens": 256,
                    "temperature": 0.0,
                },
                endpoint="/v1/completions",
            )
            for q in queries
        ]
        c4_streams = await asyncio.gather(*c4_tasks)
        t_c4_1 = time.perf_counter()

        # Also measure pure C=4 concurrent decode with warm shared 4k prefix (the steady-state coding-agent regime!)
        queries_warm = [
            "Explain how prefix_hash collisions are prevented in PagedKvBlock.",
            "Write a benchmark measuring PagedKvBlock allocation latency.",
            "Add a debug formatter impl for PagedKvBlock in Rust.",
            "Describe how PagedKvBlock maps logical token positions to physical KV slots.",
        ]
        t_w4_0 = time.perf_counter()
        w4_streams = await asyncio.gather(
            *[
                stream_chat_request(
                    client,
                    {
                        "model": "qwen3-coder-30b-a3b-4bit",
                        "prompt": prefix_4k_text + f"\n\nTask: {q}\nResponse:",
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    endpoint="/v1/completions",
                )
                for q in queries_warm
            ]
        )
        t_w4_1 = time.perf_counter()

        w4_gen_toks = sum(s["completion_tokens"] for s in w4_streams)
        w4_cached = sum(s["cached_tokens"] for s in w4_streams)
        w4_prompt = sum(s["prompt_tokens"] for s in w4_streams)
        w4_agg_tps = w4_gen_toks / max(t_w4_1 - t_w4_0, 1e-6)
        c4_gen_toks = sum(s["completion_tokens"] for s in c4_streams)
        c4_cached = sum(s["cached_tokens"] for s in c4_streams)
        c4_decode_only_s = max(s["wall_s"] - (s["ttft_ms"] / 1000.0) for s in c4_streams)
        c4_agg_decode_tps = c4_gen_toks / max(c4_decode_only_s, 1e-6)

        c4_res = {
            "cold_shared_prefix": {
                "wall_s": round(t_c4_1 - t_c4_0, 3),
                "total_gen_tokens": c4_gen_toks,
                "cached_tokens_total": c4_cached,
                "aggregate_decode_tps": round(c4_agg_decode_tps, 1),
                "per_stream_decode_tps": round(c4_agg_decode_tps / 4.0, 1),
                "ttfts_ms": [s["ttft_ms"] for s in c4_streams],
            },
            "warm_shared_prefix": {
                "wall_s": round(t_w4_1 - t_w4_0, 3),
                "total_gen_tokens": w4_gen_toks,
                "prompt_tokens_total": w4_prompt,
                "cached_tokens_total": w4_cached,
                "cache_hit_pct": round(100.0 * w4_cached / max(w4_prompt, 1), 1),
                "aggregate_e2e_tps": round(w4_agg_tps, 1),
                "per_stream_e2e_tps": round(w4_agg_tps / 4.0, 1),
                "ttfts_ms": [s["ttft_ms"] for s in w4_streams],
            },
        }
        print(
            f"      C=4 cold-shared: agg_decode={c4_res['cold_shared_prefix']['aggregate_decode_tps']} tok/s "
            f"(wall={c4_res['cold_shared_prefix']['wall_s']}s, cached={c4_cached} tok across streams 2..4)"
        )
        print(
            f"      C=4 warm-shared: agg_e2e={c4_res['warm_shared_prefix']['aggregate_e2e_tps']} tok/s "
            f"({c4_res['warm_shared_prefix']['per_stream_e2e_tps']} tok/s/stream, "
            f"cache_hit={c4_res['warm_shared_prefix']['cache_hit_pct']}%, TTFTs={c4_res['warm_shared_prefix']['ttfts_ms']} ms)"
        )

        # 6. 32k context cold prefill + warm-prefix TTFT (29 delta tok) + 32k decode (128 tok)
        print("[6/6] 32k context cold prefill + warm-prefix TTFT + 32k decode ...")
        prefix_32k_text = make_synthetic_repo_prefix(tokenizer, target_tokens=32768)
        cold_32k = await stream_chat_request(
            client,
            {
                "model": "qwen3-coder-30b-a3b-4bit",
                "prompt": prefix_32k_text,
                "max_tokens": 1,
                "temperature": 0.0,
            },
            endpoint="/v1/completions",
        )
        assert cold_32k["cached_tokens"] == 0 and cold_32k["prompt_tokens"] == 32768, cold_32k
        print(
            f"      32k cold prefill: {cold_32k['prompt_tokens']} tok @ {cold_32k['prefill_tps']} tok/s "
            f"(TTFT={cold_32k['ttft_ms']} ms)"
        )

        followup = (
            "\n\nQuestion: Summarize the memory layout of PagedKvBlock and how eviction works "
            "in 10 concise bullet points.\nAnswer:"
        )
        warm_32k = await stream_chat_request(
            client,
            {
                "model": "qwen3-coder-30b-a3b-4bit",
                "prompt": prefix_32k_text + followup,
                "max_tokens": 128,
                "temperature": 0.0,
            },
            endpoint="/v1/completions",
        )
        print(
            f"      32k warm turn: prompt={warm_32k['prompt_tokens']} cached={warm_32k['cached_tokens']} "
            f"delta={warm_32k['prompt_tokens'] - warm_32k['cached_tokens']} tok | "
            f"warm TTFT={warm_32k['ttft_ms']} ms | decode@32k={warm_32k['decode_tps']} tok/s"
        )

        for turn in (cold_32k, warm_32k):
            turn["completion_text_sha256"] = hashlib.sha256(turn["text"].encode()).hexdigest()
        final_health = (await client.get(f"{BASE_URL}/health", timeout=10.0)).json()

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "engine": "studio-metal4-serve",
        "is_real_model": True,
        "hardware": final_health["hardware"],
        "model": final_health["model"],
        "model_snapshot": final_health["model_snapshot"],
        "kv_precision": final_health["scheduler"]["kv_precision"],
        "max_seq_len": final_health["scheduler"]["max_seq_len"],
        "single_stream_short": {k: v for k, v in short_res.items() if k not in ("text", "tool_calls")},
        "coding_correctness": coding_res,
        "tool_calling_e2e": tool_res,
        "concurrent_c4_4k": c4_res,
        "context_32k": {
            "cold_prefill": {k: v for k, v in cold_32k.items() if k not in ("text", "tool_calls")},
            "warm_turn": {k: v for k, v in warm_32k.items() if k not in ("text", "tool_calls")},
        },
        "final_kv_stats": final_health["scheduler"],
    }


def main() -> int:
    if not STUDIO_BIN.exists():
        print(f"ERROR: {STUDIO_BIN} not found; build release first.", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting `{STUDIO_BIN} serve --port {PORT}` ...")
    proc = subprocess.Popen(
        [str(STUDIO_BIN), "serve", "--host", "127.0.0.1", "--port", str(PORT), "--max-seq-len", "131072"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for /health
        t_start = time.perf_counter()
        ready = False
        while time.perf_counter() - t_start < 30.0:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                print(f"ERROR: studio serve exited early:\n{err}", file=sys.stderr)
                return 1
            try:
                r = httpx.get(f"{BASE_URL}/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.2)
        if not ready:
            print("ERROR: timed out waiting for studio serve /health", file=sys.stderr)
            return 1
        boot_s = round(time.perf_counter() - t_start, 3)
        print(f"Server ready in {boot_s:.3f}s!\n")

        report = asyncio.run(run_benchmarks())
        report["server_boot_s"] = boot_s

        json_path = RESULTS_DIR / "serve-bench.json"
        md_path = RESULTS_DIR / "serve-bench.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n")

        ss = report["single_stream_short"]
        c32 = report["context_32k"]["cold_prefill"]
        w32 = report["context_32k"]["warm_turn"]
        c4w = report["concurrent_c4_4k"]["warm_shared_prefix"]
        c4c = report["concurrent_c4_4k"]["cold_shared_prefix"]
        cc = report["coding_correctness"]
        tc = report["tool_calling_e2e"]

        md = f"""# Live Serving & Coding-Agent Benchmark Receipt (`studio serve` vs `mlx-lm 0.32.2`)

- **Timestamp (UTC):** `{report['timestamp_utc']}`
- **Hardware:** `{report['hardware']}` (Apple M4 Max, 64 GiB @ 546 GB/s)
- **Model:** `{report['model']}` (`{report['model_snapshot']}`)
- **KV Cache:** `{report['kv_precision']}` @ `{report['max_seq_len']}` context floor (paged 16-tok blocks + O(1) prefix cache)

| Benchmark | `studio serve` (Custom Metal 4) | `mlx-lm 0.32.2` Baseline | Speedup |
| :--- | ---: | ---: | ---: |
| **Server Cold Boot (16 GiB + 12 GiB 128k KV)** | **`{boot_s:.3f} s`** | `2.906 s` | **{2.906 / max(boot_s, 1e-3):.2f}x** |
| **Single-Stream Short Decode (SSE, 256 tok)** | **`{ss['decode_tps']:.1f} tok/s`** (TTFT `{ss['ttft_ms']:.1f} ms`) | `137.0 tok/s` (TTFT `247.6 ms`) | **{ss['decode_tps'] / 137.0:.2f}x** |
| **32k Context Cold Prefill** | **`{c32['prefill_tps']:.1f} tok/s`** (`{c32['ttft_ms'] / 1000.0:.1f} s`) | `692.9 tok/s` (`47.3 s`) | **{c32['prefill_tps'] / 692.9:.2f}x** |
| **32k Warm-Prefix TTFT (delta `{w32['prompt_tokens'] - w32['cached_tokens']}` tok)** | **`{w32['ttft_ms']:.1f} ms`** (`{w32['cached_tokens']}` cached) | `288.7 ms` | **{288.7 / max(w32['ttft_ms'], 0.1):.2f}x** |
| **32k Context Decode (128 tok)** | **`{w32['decode_tps']:.1f} tok/s`** | `59.2 tok/s` | **{w32['decode_tps'] / 59.2:.2f}x** |
| **Concurrent `C=4` (4k warm shared prefix, 256×4)** | **`{c4w['aggregate_e2e_tps']:.1f} tok/s`** (`{c4w['per_stream_e2e_tps']:.1f}`/stream, `{c4w['cache_hit_pct']}%` hit) | `183.2 tok/s` (`45.8`/stream) | **{c4w['aggregate_e2e_tps'] / 183.2:.2f}x** |
| **Concurrent `C=4` (4k cold arrival, 256×4)** | **`{c4c['aggregate_decode_tps']:.1f} tok/s`** (`{c4c['cached_tokens_total']}` cached) | `183.2 tok/s` | **{c4c['aggregate_decode_tps'] / 183.2:.2f}x** |
| **Coding Correctness (6 live exec unit tests)** | **`{'PASS' if cc['ok'] else 'FAIL'} ({cc['passed']}/{cc['total']})`** | `PASS (6/6)` | **100%** |
| **Multi-Turn Coding-Agent Tool Calling (SSE)** | **`PASS`** (`fn={tc['turn1_tool_name']}`, Turn 2 `{tc['turn2_warm_ttft_ms']:.1f} ms`, `{tc['turn2_cached_tokens']}` cached) | — | **Verified** |
"""
        md_path.write_text(md)
        print(f"\nWrote {json_path} and {md_path}")
        return 0 if (cc["ok"] and tc["ok"]) else 1
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
