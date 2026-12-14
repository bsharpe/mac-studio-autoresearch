#!/usr/bin/env python3
"""
Reference logit-parity oracle for Qwen4-35B-A3B (4-bit MLX, text path).

Targets ml-explore/mlx-lm PR #2140 (`mlx_lm.models.qwen4_exp`) against the
repo-contract symlink `./models/qwen4-35b-a3b-4bit` (recommended checkpoint:
`mlx-community/Qwen4-35B-A3B-4bit-text`) using **FP32 activations + strict BF16
KV cache + BF16 QSA indexer cache** (eliminating Qwen4's chaotic BF16 activation
rounding where stock BF16 `mlx-lm` diverges by >4.6 logits between its own
prefill and token-by-token paths, while enforcing strict 16-bit BF16 KV &
indexer cache parity).

Emits `evals/golden_qwen4_35b_a3b_4bit.json` containing:
  - Prompt token IDs, greedy continuations, and per-step top-16 logits
  - Per-layer hidden-state checkpoints (embed, PLE layer 1, all 40 layers, final
    hyper-connection mixer; no separate final norm)
  - Per-layer MoE router top-8 expert IDs and normalized weights
  - Per-full-attention-layer QSA indexer selected complete block sets (both on
    prefill and on single-token decode), exercised by a >2048-token prompt
  - A mid-prompt `<|endoftext|>` (248044) case exercising PLE n-gram EOS reset

Run in a dedicated oracle venv containing mlx-lm PR #2140 (do NOT modify the
project `.venv` used by the Qwen3 baseline).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models import cache as cache_mod
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "qwen4-35b-a3b-4bit"
DEFAULT_OUT = ROOT / "evals" / "golden_qwen4_35b_a3b_4bit.json"

SHORT_PROMPTS = [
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
    {
        "id": "ple_eos_reset",
        "text": "First document summary.<|endoftext|>Second document starts fresh here. Next token:",
        "decode_steps": 8,
    },
]


def make_sparse_prompt(tokenizer: Any, target_tokens: int = 2400) -> str:
    """Deterministic >2048-token coding context to exercise QSA top-512 sparse selection."""
    block = (
        "// File: crates/studio-metal/src/block_{idx:04d}.rs\n"
        "pub struct SparseBlock_{idx:04d} {{\n"
        "    pub page_id: u32,\n"
        "    pub block_offset: u32,\n"
        "    pub head_dim: u16,\n"
        "    pub compress_ratio: u16,\n"
        "}}\n\n"
        "impl SparseBlock_{idx:04d} {{\n"
        "    pub fn kv_bytes(&self) -> usize {{\n"
        "        // Strict 16-bit KV: 10 full layers * 2 kv_heads * 256 dim * 2(K+V) * 2B\n"
        "        (self.compress_ratio as usize) * 20480\n"
        "    }}\n"
        "}}\n\n"
    )
    chunks = [
        "Review the following Rust Metal 4 sparse-attention blocks carefully.\n\n"
    ]
    idx = 0
    while idx < 500:
        chunks.append(block.format(idx=idx))
        idx += 1
        if idx % 10 == 0:
            joined = "".join(chunks)
            toks = tokenizer.encode(joined)
            if len(toks) >= target_tokens:
                body = tokenizer.decode(toks[: target_tokens - 24])
                return (
                    body
                    + "\n\nQuestion: What is the constant per-token KV byte size in `kv_bytes`?\nAnswer:"
                )
    joined = "".join(chunks)
    return (
        tokenizer.decode(tokenizer.encode(joined)[: target_tokens - 24])
        + "\n\nQuestion: What is the constant per-token KV byte size in `kv_bytes`?\nAnswer:"
    )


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


def _extract_selected_blocks(
    selection: tuple[mx.array, mx.array] | None,
    compress_ratio: int,
    block_topk: int,
) -> dict[str, Any]:
    """Decode QSAIndexer.__call__ return value `(tok, valid)` on the last query row."""
    if selection is None:
        return {"is_sparse": False, "selected_blocks": []}
    tok, valid = selection
    mx.eval(tok, valid)
    tok_last = np.array(tok[0, -1], copy=False)
    valid_last = np.array(valid[0, -1], copy=False)
    # First `k * r` positions correspond to the `k` picked complete blocks; the final
    # `r` positions are the query's own incomplete tail block.
    n_slots = min(block_topk, (tok_last.shape[0] // compress_ratio) - 1)
    picked_tok = tok_last[: n_slots * compress_ratio : compress_ratio]
    picked_valid = valid_last[: n_slots * compress_ratio : compress_ratio]
    blocks = sorted(
        int(t // compress_ratio)
        for t, v in zip(picked_tok.tolist(), picked_valid.tolist())
        if v
    )
    tail_tok = tok_last[n_slots * compress_ratio :]
    tail_valid = valid_last[n_slots * compress_ratio :]
    tail_positions = [
        int(t) for t, v in zip(tail_tok.tolist(), tail_valid.tolist()) if v
    ]
    return {
        "is_sparse": True,
        "selected_block_count": len(blocks),
        "selected_blocks": blocks,
        "tail_positions": tail_positions,
    }


class BF16KVCache(cache_mod.KVCache):
    """Strict 16-bit BF16 KV cache for FP32-activation reference runs.

    Every K/V entry is rounded to BF16 on append (matching the engine's strict
    BF16 paged KV cache), then promoted losslessly to FP32 so both dense SDPA
    and sparse indexed_attention accumulate in FP32 without mixed-dtype errors.
    """

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        k_bf = keys.astype(mx.bfloat16).astype(mx.float32)
        v_bf = values.astype(mx.bfloat16).astype(mx.float32)
        return super().update_and_fetch(k_bf, v_bf)


def make_fp32_act_bf16_kv_cache(model: Any) -> list[Any]:
    """Build per-layer caches with strict BF16 KV cache and native BF16 indexer cache."""
    caches: list[Any] = []
    for layer in model.model.layers:
        if layer.layer_type == "full_attention":
            # cache[0]: strict BF16 attention KV; cache[1]: native BF16 QSA indexer cache.
            caches.append(cache_mod.CacheList(BF16KVCache(), cache_mod.KVCache()))
        else:
            caches.append(cache_mod.ArraysCache(2 if layer.ple is None else 4))
    return caches


def _dequant_q4_fp32(emb_mod: Any, indices: mx.array) -> mx.array:
    """Exact affine FP32 dequantization `q * float32(scale) + float32(bias)`
    matching `q4_embed_tile4_q4` and Rust `dequant_q4_row_128`."""
    w = emb_mod.weight[indices]
    sc = emb_mod.scales[indices].astype(mx.float32)
    bi = emb_mod.biases[indices].astype(mx.float32)
    return mx.dequantize(
        w,
        sc,
        bi,
        group_size=emb_mod.group_size,
        bits=emb_mod.bits,
        mode=emb_mod.mode,
    )


@contextmanager
def fp32_act_bf16_indexer_context(model: Any):
    """Run Qwen4 with true FP32 activations (including exact FP32 dequantization
    of `embed_tokens` and PLE n-gram tables) while keeping QSAIndexer's Q/K
    projection outputs and caches in strict BF16 (with FP32 scoring, matching
    `qwen4_indexer.metal`)."""
    patched: list[tuple[Any, str, Any]] = []

    # 1. Exact FP32 dequantization for `embed_tokens` (matches `q4_embed_tile4_q4`).
    et = model.model.embed_tokens
    orig_et_call = type(et).__call__

    def wrapped_et_call(self, x):
        if self is et:
            return _dequant_q4_fp32(self, x)
        return orig_et_call(self, x)

    type(et).__call__ = wrapped_et_call
    patched.append((type(et), "__call__", orig_et_call))

    # 2. Exact FP32 dequantization for PLE n-gram tables (matches Rust `dequant_q4_row_128`).
    ple_layers = [
        layer.ple for layer in model.model.layers if getattr(layer, "ple", None) is not None
    ]
    if ple_layers:
        from mlx_lm.models.qwen4_exp.layers import _keep_last

        ngram_cls = type(ple_layers[0].ple_embedding)
        orig_ngram_call = ngram_cls.__call__

        def wrapped_ngram_call(self, ids, cache=None):
            n, eos = self.ngram_size, self.eos_token_id
            if cache is not None and cache[3] is not None:
                prev = cache[3] ^ eos
            else:
                prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            history = mx.concatenate([prev, ids], axis=1)
            if cache is not None:
                cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed = tokens[0] * self._mults[0]
            rows = []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s - 1) * self.heads_per_ngram
                rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
            rows = mx.concatenate(rows, axis=-1)
            return mx.concatenate(
                [_dequant_q4_fp32(table, rows[..., h]) for h, table in enumerate(self.ngram_embedding)],
                axis=-1,
            )

        ngram_cls.__call__ = wrapped_ngram_call
        patched.append((ngram_cls, "__call__", orig_ngram_call))

    # 3. Cast QSAIndexer.index_qk_proj output to BF16 so raw_k, pooled block_keys,
    #    q_layernorm, k_layernorm, and RoPE all run in strict BF16 cache precision
    #    while QSAIndexer.__call__ scores q @ k_pool^T in FP32.
    full_layers = [
        layer
        for layer in model.model.layers
        if getattr(layer, "layer_type", None) == "full_attention"
    ]
    for layer in full_layers:
        indexer = layer.self_attn.indexer
        orig_proj = indexer.index_qk_proj

        def make_bf16_proj(proj_mod):
            return lambda x: proj_mod(x).astype(mx.bfloat16)

        indexer.index_qk_proj = make_bf16_proj(orig_proj)
        patched.append((indexer, "index_qk_proj", orig_proj))

    try:
        yield
    finally:
        for obj, attr, orig in reversed(patched):
            setattr(obj, attr, orig)


@contextmanager
def capture_qsa_selections(model: Any):
    """Non-invasively record exact `(tok, valid)` returned by each full layer's QSAIndexer."""
    full_layers = [
        (i, layer)
        for i, layer in enumerate(model.model.layers)
        if getattr(layer, "layer_type", None) == "full_attention"
    ]
    if not full_layers:
        yield {}
        return

    indexer_cls = type(full_layers[0][1].self_attn.indexer)
    orig_call = indexer_cls.__call__
    indexer_to_layer = {id(layer.self_attn.indexer): i for i, layer in full_layers}
    records: dict[int, dict[str, Any]] = {}

    def wrapped_call(self, x, cache=None):
        selection = orig_call(self, x, cache=cache)
        layer_idx = indexer_to_layer.get(id(self))
        if layer_idx is not None:
            records[layer_idx] = _extract_selected_blocks(
                selection, self.compress_ratio, self.block_topk
            )
        return selection

    indexer_cls.__call__ = wrapped_call
    try:
        yield records
    finally:
        indexer_cls.__call__ = orig_call


def _router_topk_last(mlp: Any, x_last: mx.array) -> dict[str, Any]:
    """Read-only exact router top-k matching mlx_lm/models/qwen4_exp/layers.py:501-505."""
    logits = mlp.gate(x_last.astype(mx.float32))
    idx = mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., : mlp.top_k]
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    mx.eval(idx, w)
    ids_np = np.array(idx[0, 0], copy=False)
    w_np = np.array(w[0, 0].astype(mx.float32), copy=False)
    order = np.argsort(-w_np)
    return {
        "topk_ids": [int(ids_np[j]) for j in order],
        "topk_weights": [round(float(w_np[j]), 6) for j in order],
    }


def _vec_summary(vec_1d: mx.array) -> dict[str, Any]:
    arr = np.array(vec_1d.astype(mx.float32), copy=False)
    return {
        "last_tok_l2": round(float(np.linalg.norm(arr)), 5),
        "last_tok_head8": [round(float(x), 5) for x in arr[:8]],
    }


def trace_step_layers(
    model: Any,
    ids: mx.array,
    layer_caches: list[Any],
) -> tuple[mx.array, list[dict[str, Any]], dict[str, Any]]:
    """Run one forward pass step-by-step, recording per-layer checkpoints, router top-k, and QSA blocks."""
    inner = model.model
    checkpoints: list[dict[str, Any]] = []
    router_traces: dict[str, Any] = {}

    h_embed = inner.embed_tokens(ids).astype(mx.float32)
    mx.eval(h_embed)
    checkpoints.append({"stage": "embed_tokens", **_vec_summary(h_embed[0, -1, :])})

    attn_cache = layer_caches[inner.first_attention]
    mask = create_attention_mask(
        h_embed, cache=attn_cache[0] if attn_cache is not None else None
    )
    conv_mask = create_ssm_mask(h_embed, cache=layer_caches[inner.first_linear])

    h = mx.tile(h_embed, (1, 1, inner.hc))
    with capture_qsa_selections(model) as qsa_records:
        for layer_idx, (layer, c) in enumerate(zip(inner.layers, layer_caches, strict=True)):
            if layer.ple is not None:
                h = h + layer.ple(h, ids, cache=c, mask=conv_mask)
                mx.eval(h)
                checkpoints.append(
                    {"stage": f"layer_{layer_idx}_post_ple", **_vec_summary(h[0, -1, :])}
                )

            x_attn, inject_attn = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                branch = layer.linear_attn(x_attn, conv_mask, c)
            else:
                branch = layer.self_attn(x_attn, mask, c)
            h = h + (branch[..., None, :] * inject_attn[..., None]).reshape(*branch.shape[:-1], -1)

            x_mlp, inject_mlp = layer.mlp_hyper_connection(h)
            router_traces[str(layer_idx)] = _router_topk_last(layer.mlp, x_mlp[:, -1:, :])
            branch_mlp = layer.mlp(x_mlp)
            h = h + (branch_mlp[..., None, :] * inject_mlp[..., None]).reshape(*branch_mlp.shape[:-1], -1)

            mx.eval(h)
            entry: dict[str, Any] = {
                "stage": f"layer_{layer_idx}",
                "layer_type": layer.layer_type,
                **_vec_summary(h[0, -1, :]),
            }
            if layer_idx in qsa_records:
                entry["indexer"] = qsa_records[layer_idx]
            checkpoints.append(entry)

    out = inner.hyper_connection_mixer(h)
    mx.eval(out)
    checkpoints.append({"stage": "final_hc_mixer", **_vec_summary(out[0, -1, :])})

    logits = (
        inner.embed_tokens.as_linear(out)
        if model.args.text.tie_word_embeddings
        else model.lm_head(out)
    )
    mx.eval(logits)
    return logits, checkpoints, router_traces


def trace_prompt(
    model: Any,
    tokenizer: Any,
    spec: dict[str, Any],
    *,
    trace_decode_step1: bool = False,
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(spec["text"])
    layer_caches = make_fp32_act_bf16_kv_cache(model)

    # Prefill with full per-layer traces (checkpoints, router top-8, QSA blocks)
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits, prefill_checkpoints, prefill_router = trace_step_layers(
        model, inp, layer_caches
    )
    prefill_summary = topk_summary(logits[0, -1, :], k=16)

    generated_ids: list[int] = [prefill_summary["argmax_id"]]
    step_traces: list[dict[str, Any]] = [
        {"step": 0, "phase": "prefill_last", **prefill_summary}
    ]
    decode_step1_trace: dict[str, Any] | None = None

    next_id = prefill_summary["argmax_id"]
    for step in range(1, spec["decode_steps"]):
        step_inp = mx.array([[next_id]], dtype=mx.int32)
        if step == 1 and trace_decode_step1:
            step_logits, d1_ckpts, d1_router = trace_step_layers(
                model, step_inp, layer_caches
            )
            decode_step1_trace = {
                "input_token_id": int(next_id),
                "layer_checkpoints": d1_ckpts,
                "router_topk": d1_router,
            }
        else:
            step_emb = model.model.embed_tokens(step_inp).astype(mx.float32)
            step_logits = model(step_inp, cache=layer_caches, input_embeddings=step_emb)
            mx.eval(step_logits)
        summary = topk_summary(step_logits[0, -1, :], k=16)
        next_id = summary["argmax_id"]
        generated_ids.append(next_id)
        step_traces.append({"step": step, "phase": "decode", **summary})

    del layer_caches
    mx.clear_cache()

    result: dict[str, Any] = {
        "id": spec["id"],
        "prompt_text": spec["text"] if len(spec["text"]) <= 512 else spec["text"][:256] + " ... " + spec["text"][-256:],
        "prompt_token_count": len(prompt_ids),
        "prompt_ids": [int(x) for x in prompt_ids],
        "generated_ids": generated_ids,
        "generated_text": tokenizer.decode(generated_ids),
        "steps": step_traces,
        "layer_checkpoints": prefill_checkpoints,
        "router_topk": prefill_router,
    }
    if decode_step1_trace is not None:
        result["decode_step1_trace"] = decode_step1_trace
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Qwen4-35B-A3B MLX reference logit/router/indexer oracle fixtures."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--sparse-tokens",
        type=int,
        default=2400,
        help="Target token count (>2048) for the sparse-selection golden case.",
    )
    parser.add_argument(
        "--sparse-decode-steps",
        type=int,
        default=8,
        help="Greedy decode steps for the sparse-selection golden case.",
    )
    args = parser.parse_args()

    if not MODEL_PATH.is_symlink() or not MODEL_PATH.exists():
        print(
            f"ERROR: Missing model symlink at {MODEL_PATH} "
            "(create symlink to mlx-community/Qwen4-35B-A3B-4bit-text).",
            file=sys.stderr,
        )
        return 1

    print(f"Loading Qwen4 reference model from {MODEL_PATH} ...")
    model, tokenizer = mlx_lm.load(str(MODEL_PATH))
    if not hasattr(model, "model") or not hasattr(model.model, "hyper_connection_mixer"):
        print(
            "ERROR: Loaded model is not Qwen4 (`mlx_lm.models.qwen4_exp`). "
            "Install mlx-lm from ml-explore/mlx-lm PR #2140 in a separate oracle venv.",
            file=sys.stderr,
        )
        return 1
    mx.eval(model.parameters())

    sparse_text = make_sparse_prompt(tokenizer, target_tokens=max(args.sparse_tokens, 2112))
    prompts = [
        *SHORT_PROMPTS,
        {
            "id": f"sparse_context_{args.sparse_tokens}",
            "text": sparse_text,
            "decode_steps": args.sparse_decode_steps,
            "trace_decode_step1": True,
        },
    ]

    cases = []
    with fp32_act_bf16_indexer_context(model):
        for spec in prompts:
            print(f"Tracing oracle case '{spec['id']}' ...")
            cases.append(
                trace_prompt(
                    model,
                    tokenizer,
                    spec,
                    trace_decode_step1=bool(spec.get("trace_decode_step1", False)),
                )
            )

    # Verify sparse selection actually activated on the long case
    sparse_case = cases[-1]
    full_indexer_entries = [
        c["indexer"]
        for c in sparse_case["layer_checkpoints"]
        if "indexer" in c and c["indexer"].get("is_sparse")
    ]
    if not full_indexer_entries:
        print(
            "ERROR: Long sparse golden case did not trigger QSA sparse selection "
            f"(prompt_token_count={sparse_case['prompt_token_count']}).",
            file=sys.stderr,
        )
        return 1

    fixture = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "oracle_engine": f"mlx-lm {mlx_lm.__version__} (PR #2140 qwen4_exp) / mlx {mx.__version__}",
        "model_symlink": "models/qwen4-35b-a3b-4bit",
        "model_snapshot": Path(os.readlink(MODEL_PATH)).name,
        "is_real_model": True,
        "activation_precision": "fp32",
        "kv_precision": "bf16",
        "indexer_precision": "bf16",
        "parity_thresholds": {
            "greedy_top1_exact_match_min_rate": 1.0,
            "logit_max_abs_err_fp16": 0.15,
            "logit_cosine_similarity_min": 0.9995,
            "indexer_selected_blocks_exact_match": True,
        },
        "cases": cases,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"Wrote Qwen4 golden oracle fixture to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
