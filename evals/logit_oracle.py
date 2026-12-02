#!/usr/bin/env python3
"""
Reference logit-parity oracle for Qwen3-Coder-30B-A3B-Instruct (4-bit MLX).

Generates deterministic golden fixtures (token IDs, top-K logits, greedy decode
continuations, and per-layer hidden state checkpoints) using mlx-lm against
./models/qwen3-coder-30b-a3b-4bit.

Rust tests load evals/golden_qwen3_coder_30b_a3b_4bit.json to verify strict
numerical parity without re-running Python on every autoresearch cycle.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
from mlx_lm.models import cache as cache_mod
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "qwen3-coder-30b-a3b-4bit"
DEFAULT_OUT = ROOT / "evals" / "golden_qwen3_coder_30b_a3b_4bit.json"

PROMPTS = [
    {
        "id": "systems_metal4",
        "text": "Explain how Apple M4 Max unified memory accelerates quantized MoE decode.",
        "decode_steps": 16,
    },
    {
        "id": "coding_rust",
        "text": "Write a Rust function `fn fib(n: u64) -> u64` using iterative state:\n```rust\n",
        "decode_steps": 16,
    },
    {
        "id": "math_exact",
        "text": "Compute 17 * 29 + 13 step by step. Answer:",
        "decode_steps": 12,
    },
]


def topk_summary(logits_1d: mx.array, k: int = 16) -> dict[str, Any]:
    vals_np = np.array(logits_1d.astype(mx.float32), copy=False)
    top_idx = np.argpartition(vals_np, -k)[-k:]
    top_idx = top_idx[np.argsort(-vals_np[top_idx])]
    return {
        "argmax_id": int(top_idx[0]),
        "argmax_logit": round(float(vals_np[top_idx[0]]), 5),
        "topk_ids": [int(i) for i in top_idx],
        "topk_logits": [round(float(vals_np[i]), 5) for i in top_idx],
        "l2_norm": round(float(np.linalg.norm(vals_np)), 4),
    }


def trace_prompt(model: Any, tokenizer: Any, spec: dict[str, Any]) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(spec["text"])
    kv_cache = cache_mod.make_prompt_cache(model)

    # Prefill step
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(inp, cache=kv_cache)
    mx.eval(logits)
    last_logits = logits[0, -1, :]
    prefill_summary = topk_summary(last_logits, k=16)

    # Greedy decode steps
    generated_ids: list[int] = [prefill_summary["argmax_id"]]
    step_traces: list[dict[str, Any]] = [
        {"step": 0, "phase": "prefill_last", **prefill_summary}
    ]

    next_id = prefill_summary["argmax_id"]
    for step in range(1, spec["decode_steps"]):
        step_inp = mx.array([[next_id]], dtype=mx.int32)
        step_logits = model(step_inp, cache=kv_cache)
        mx.eval(step_logits)
        summary = topk_summary(step_logits[0, -1, :], k=16)
        next_id = summary["argmax_id"]
        generated_ids.append(next_id)
        step_traces.append({"step": step, "phase": "decode", **summary})

    # Layer-by-layer hidden-state checkpoints on the first prompt token sequence
    # (helps bisect any divergence in our Metal 4 kernels down to the exact layer)
    layer_checkpoints: list[dict[str, Any]] = []
    inner = model.model
    h = inner.embed_tokens(mx.array([prompt_ids], dtype=mx.int32))
    mx.eval(h)
    h_last = np.array(h[0, -1, :].astype(mx.float32), copy=False)
    layer_checkpoints.append(
        {
            "stage": "embed_tokens",
            "last_tok_l2": round(float(np.linalg.norm(h_last)), 5),
            "last_tok_head8": [round(float(x), 5) for x in h_last[:8]],
        }
    )

    from mlx_lm.models.base import create_attention_mask

    mask = create_attention_mask(h, None)
    probe_layers = {0, 1, 11, 23, 35, 47}
    for layer_idx, layer in enumerate(inner.layers):
        h = layer(h, mask, cache=None)
        if layer_idx in probe_layers:
            mx.eval(h)
            hl = np.array(h[0, -1, :].astype(mx.float32), copy=False)
            layer_checkpoints.append(
                {
                    "stage": f"layer_{layer_idx}",
                    "last_tok_l2": round(float(np.linalg.norm(hl)), 5),
                    "last_tok_head8": [round(float(x), 5) for x in hl[:8]],
                }
            )
    h = inner.norm(h)
    mx.eval(h)
    hl = np.array(h[0, -1, :].astype(mx.float32), copy=False)
    layer_checkpoints.append(
        {
            "stage": "final_norm",
            "last_tok_l2": round(float(np.linalg.norm(hl)), 5),
            "last_tok_head8": [round(float(x), 5) for x in hl[:8]],
        }
    )

    del kv_cache
    mx.clear_cache()

    return {
        "id": spec["id"],
        "prompt_text": spec["text"],
        "prompt_ids": [int(x) for x in prompt_ids],
        "generated_ids": generated_ids,
        "generated_text": tokenizer.decode(generated_ids),
        "steps": step_traces,
        "layer_checkpoints": layer_checkpoints,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MLX reference logit oracle fixtures.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not MODEL_PATH.is_symlink() or not MODEL_PATH.exists():
        print(f"ERROR: Missing model symlink at {MODEL_PATH}", file=sys.stderr)
        return 1

    print(f"Loading reference model from {MODEL_PATH} ...")
    model, tokenizer = mlx_lm.load(str(MODEL_PATH))
    mx.eval(model.parameters())

    cases = []
    for spec in PROMPTS:
        print(f"Tracing oracle case '{spec['id']}' ...")
        cases.append(trace_prompt(model, tokenizer, spec))

    fixture = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "oracle_engine": f"mlx-lm {mlx_lm.__version__} / mlx {mx.__version__}",
        "model_symlink": "models/qwen3-coder-30b-a3b-4bit",
        "model_snapshot": Path(os.readlink(MODEL_PATH)).name,
        "parity_thresholds": {
            "greedy_top1_exact_match_min_rate": 1.0,
            "logit_max_abs_err_fp16": 0.15,
            "logit_cosine_similarity_min": 0.9995,
        },
        "cases": cases,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"Wrote golden oracle fixture to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
