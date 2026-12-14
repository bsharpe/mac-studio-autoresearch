# Qwen4-35B-A3B port: brief for the implementing agent

Written 2026-12-11 from a scoping pass on the reference Mac (`Mac16,9`, M4 Max, 64 GiB). No port code
exists yet. Read `AGENTS.md` first; its loop rules, parity gate and KV policy apply to this work.

## Goal

Add Qwen4-35B-A3B (text path only) as a second native model for `studio`, alongside the existing
Qwen3-Coder-30B-A3B engine, without regressing the Qwen3 engine or its gates.

**Done means:** `studio serve` runs Qwen4 greedy decode with golden top-1 parity against the reference
implementation, 16-bit KV, at least 128k context, behind the existing OpenAI-compatible server.

**Not in scope:** the vision tower, the multi-token-prediction head (not present in the target build),
and any change to Qwen3 kernels beyond shared-code refactors that keep its receipts identical.

## Status of what is in this brief

| Kind | Items |
| :--- | :--- |
| Verified by reading checkpoint headers & sampled bytes | every tensor name, dtype, shape and byte count in `docs/qwen4/tensors.tsv` and `mlx-community/Qwen4-35B-A3B-4bit-text` (0 diffs across all 2,271 non-vision tensors); `docs/qwen4/config.json`; `tokenizer_config.json`; `chat_template.jinja`; `generation_config.json`; RMSNorm `1 + w` folding verified directly on sampled BF16 norm weights |
| Verified by reading reference source (`ml-explore/mlx-lm` PR #2140 SHA `7b35ab57` & `mlx-vlm==0.8.4`) | hyper-connections (260-row `input_mix_weight_down` split & no final norm), RMSNorm folding, Gated DeltaNet recurrence & FP32 state layout, MoE top-8 renormalization & shared expert gate, QSA indexer (BF16 cache, `rotary_dim=64`, FP32 scoring, sparse gather), per-head interleaved `q_proj` `[16, 2, 256]`, text-only M-RoPE collapse, n-gram hashing (`seed=1234`, exact multipliers, `eos=248044`, 16 prime tables), PLE block, chat template & tool format |
| Arithmetic, not yet measured on Qwen4 weights | memory and decode-speed estimates in "Budgets" |
| Never run | the Qwen4 weights themselves (blocked on ~35 GiB free disk to download `mlx-community/Qwen4-35B-A3B-4bit-text`) |

## Blockers to clear first

1. **Disk.** The data volume had 14 GiB free; the checkpoint is 29.95 GiB. Do not delete anything to
   make room. Ask the owner to free about 35 GiB.
2. **`AGENTS.md` is single-model.** Its target model, KV-per-token figure (96 KiB), golden file and
   baseline table are all Qwen3-Coder. Adding a second target is the owner's decision; raise it before
   editing that file.
3. **Oracle runtime.** The project `.venv` has `mlx-lm 0.32.2`, which has no Qwen4 model. Both
   `mlx-community/Qwen4-35B-A3B-4bit-text` and `-4bit` were converted by **`ml-explore/mlx-lm` PR
   #2140/#2141** (commit `7b35ab57`, `mlx_lm.models.qwen4_exp`), NOT `mlx-vlm 0.8.4` (which expects
   un-folded `1+w` norms, separate `block_inject_weight`, 128 equal `shards.*`, and 8-bit `mlp.gate`
   and cannot load these checkpoints directly). Use a separate oracle venv installed from
   `git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2140/head` with `mlx 0.32.5`; do not
   upgrade the project `.venv` (the Qwen3 baseline depends on it).

## Sources

- **Recommended checkpoint:** **`mlx-community/Qwen4-35B-A3B-4bit-text`** on Hugging Face (7
  safetensors shards, 2,271 tensors, `29.115 GiB`). Verified via HTTP range header inspection:
  - Keeps the exact nested `config.json` schema (`model_type: "qwen4_moe"`, nested `text_config`;
    only `vision_config` is omitted; `language_model_only` remains `false`).
  - Zero diffs (exact name, dtype, shape, byte count) on all 2,271 text tensors against
    `docs/qwen4/tensors.tsv`, saving `0.83 GiB` (333 unused `model.vision_tower.*` tensors) vs
    `mlx-community/Qwen4-35B-A3B-4bit` (`29.95 GiB`, 2,604 tensors).
  - `tokenizer_config.json`, `chat_template.jinja`, and `generation_config.json` are byte-identical
    between `-4bit-text` and `-4bit`.
  - Per the repo contract the model must be a symlink at `./models/{name}` (loader makes
    `vision_config` optional and ignores `model.vision_tower.*` so either build loads cleanly).
- **Schema dump:** `docs/qwen4/tensors.tsv` (name, dtype, shape, bytes) and `docs/qwen4/config.json`.
  These were read with HTTP range requests on the safetensors headers, so no weights were downloaded.
- **Reference implementation:** `ml-explore/mlx-lm` PR #2140 (`mlx_lm/models/qwen4_exp/{config,checkpoint,layers,model}.py`,
  `mlx_lm/layers/recurrent.py`, `mlx_lm/kernels/sparse_attention.py`, pinned at SHA `7b35ab57`),
  cross-checked against `mlx-vlm==0.8.4` (`mlx_vlm/models/qwen4_exp/{language,qsa_kernel,ple_storage}.py`,
  `qwen3_5/{language,gated_delta}.py`, `qwen3_5_moe/language.py`, `rope_utils.py`). Pin the oracle
  commit/version in the golden file.

## Architecture

Values are from `text_config`.

| | Qwen3-Coder-30B (existing engine) | Qwen4-35B-A3B |
| :--- | :--- | :--- |
| Layers | 48, all full attention | 40; `layer_types` repeats linear, linear, linear, full |
| Hidden size | 2048 | 2048, carried as 4 streams (8192) |
| Full attention | 32 Q / 4 KV heads, dim 128 | 16 Q / 2 KV heads, dim 256, in 10 layers |
| Linear attention | none | Gated DeltaNet in 30 layers: 16 key heads x 128, 32 value heads x 128, conv kernel 4 |
| MoE | 128 experts, top-8, width 768 | 256 experts, top-8, width 512, plus one shared expert (width 512) |
| Router | 8-bit quantized | unquantized BF16 `[256, 2048]` |
| Vocab | 151,936 | 248,320 (EOS ids 248046 and 248044) |
| Position | RoPE, theta 1e7, all dims | theta 1e7, `partial_rotary_factor` 0.25, mrope sections 11/11/10 |
| Max positions | 262,144 | 1,048,576 |
| Quantization | affine 4-bit, group 64 | same |

### Tensor layout

Quantized linears follow the existing format: `weight` is `U32 [rows, cols/8]`, `scales` and
`biases` are `BF16 [rows, cols/64]`.

- **Every layer**
  - `attn_hyper_connection` and `mlp_hyper_connection`, each with `hc_norm.weight [8192]`,
    `input_mix_weight_down` (260 x 8192) and `input_mix_weight_up` (8192 x 256).
  - `mlp.gate.weight BF16 [256, 2048]`.
  - `mlp.switch_mlp.{gate_proj,up_proj}` (256 x 512 x 2048) and `down_proj` (256 x 2048 x 512).
  - `mlp.shared_expert.{gate_proj,up_proj,down_proj}` and `mlp.shared_expert_gate` (1 x 2048).
- **Linear layers:** `linear_attn.in_proj_qkv` (8192 x 2048), `in_proj_z` (4096 x 2048),
  `in_proj_a` and `in_proj_b` (32 x 2048), `out_proj` (2048 x 4096),
  `conv1d.weight BF16 [8192, 4, 1]`, `A_log [32]`, `dt_bias [32]`, `norm.weight [128]`.
- **Full layers:** `self_attn.q_proj` (8192 x 2048), `k_proj` and `v_proj` (512 x 2048),
  `o_proj` (2048 x 4096), `q_norm` and `k_norm` `[256]`, `indexer.index_qk_proj` (640 x 2048),
  `indexer.{q,k}_layernorm [128]`.
- **Layer 1 only** (`ple_layer_ids: [2]` means the layer whose index + 1 is 2):
  `ple.key_proj` (8192 x 2048), `ple.value_proj` (2048 x 2048), `ple.norm_{key,query,conv} [8192]`,
  `ple.conv1d.weight [8192, 4, 1]`, and 16 tables `ple.ple_embedding.ngram_embedding.{0..15}`, each
  about 10M rows x 128 dims, 4-bit. Together the tables are 10.74 GiB.
- **Model level:** `embed_tokens` and `lm_head` (248320 x 2048, not tied), `hyper_connection_mixer`
  (down is 256 x 8192 here, with no gate rows).
- **Ignore:** `model.vision_tower.*` (333 tensors, 0.83 GiB).

All five layout and reference questions have been resolved and verified against source and checkpoint bytes:

1. **260-row `input_mix_weight_down`:** Rows `0..255` are the low-rank down projection
   (`hc_lowrank=256`) and rows `256..259` are the merged `block_inject_weight` (`hc_count=4`,
   streams `0..3`), row-concatenated along `axis=-2` (`checkpoint.py:63-73,167-170`). Quantization
   is strictly along `in_features=8192` (`group_size=64`, 128 groups/row), so rows `0..255` and
   `256..259` share zero quantization groups. Final `hyper_connection_mixer` has 256 rows and feeds
   `lm_head` directly with **no separate final norm**.
2. **N-gram tables & PLE storage:** In `mlx-community/Qwen4-35B-A3B-4bit[-text]`, `mlx-lm` PR #2140
   already split the 128 equal HF shards into 16 per-head tables
   `model.layers.1.ple.ple_embedding.ngram_embedding.{0..15}.{weight,scales,biases}` (4-bit affine,
   `group_size=64`, 72 B/row) with prime row counts `[10000019, 10000079, 10000103, 10000121,
   10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261,
   10000271, 10000303, 10000339]`. Head `h` (`0..7` bigram, `8..15` trigram) directly indexes
   table `h` at `row = hash % prime[h]`. CPU mmap gather reads 1 row/head (`1,152 B/tok`) directly
   from the safetensors shards with no manifest or repacking.
3. **Interleaved M-RoPE on text-only inputs:** Confirmed (`rope_utils.py:512-517,664-670,1138-1141`,
   `mlx_lm/.../layers.py:187-192,334-336`): `(pos, pos, pos)` collapses **identically** to standard
   partial NeoX (half-split) RoPE on dims `0..63` (`theta = 1e7`, no frequency permutation). Both
   full attention (`head_dim=256`, dims `64..255` pass-through) and the QSA indexer
   (`indexer_head_dim=128`, dims `64..127` pass-through) use `rotary_dim = int(256 * 0.25) = 64`.
4. **Indexer cache dtype:** Confirmed **BF16** for both raw keys (`[128]`/tok) and pooled block
   keys (`[128]`/4-tok block) (`~3.2 KiB/tok` = `~400 MiB` @ 128k). Mean pooling over 4 raw keys is
   computed in FP32, cast back to BF16 before `k_layernorm` + partial RoPE (`pos = block_idx * 4`),
   and cached in BF16; scoring casts `q` and pooled `block_keys` to FP32.
5. **Chat template, thinking tags, and tool format:** Verified from `tokenizer_config.json`,
   `chat_template.jinja`, and `generation_config.json`:
   - Generation EOS IDs: `[248046 (<|im_end|>), 248044 (<|endoftext|>)]`; control tokens:
     `248045=<|im_start|>`, `248058/248059=<tool_call>/</tool_call>`, `248068/248069=<think>/</think>`.
   - Always emits a leading synthetic system turn first:
     `<|im_start|>system\nReasoning effort is set to {effort}.` (`effort` in `xhigh|high|low|off`,
     default `high`; `enable_thinking=false` -> `off`), optionally followed by `# Tools` + `<tools>`
     JSON schema block + `<|im_end|>\n`.
   - User/system (`developer`->`system`) turns use `<|im_start|>{role}\n{content}<|im_end|>\n`;
     `tool` turns use `<|im_start|>tool\n{content}\n<|im_end|>\n` (no `<tool_response>` wrapper);
     assistant prompt ends with `<|im_start|>assistant\n<think>` (or `<think></think>` when `off`).
   - Output parses `<think>...</think>` into `reasoning_content` and XML tool calls
     (`<tool_call>\n<function={name}>\n<parameter={key}>\n{val}\n</parameter>\n</function>\n</tool_call>`)
     matching Qwen3-Coder's XML format.

## Algorithms

Formulas are verified against `mlx-lm` PR #2140 (`qwen4_exp`) and `mlx-vlm==0.8.4`. Where the
reference computes in FP32, match that.

### RMSNorm

**CRITICAL (`1 + weight` is ALREADY folded in checkpoint weights):** `mlx-lm` PR #2140's converter
folded `1.0 + w` into all 8 originally zero-centered norms (`hc_norm`, `q_norm`, `k_norm`,
`q_layernorm`, `k_layernorm`, `norm_key`, `norm_query`, `norm_conv`), confirmed directly by sampling
BF16 weights from `mlx-community/Qwen4-35B-A3B-4bit[-text]` (all centered around `+0.85..+1.30`,
final `hc_norm` `+3.37`). Therefore **ALL RMSNorms use plain `y = x * rsqrt(mean(x^2) + 1e-6) * weight`
in FP32 (DO NOT add `1 + weight`)**. Hyper-connection and PLE norms are grouped: the 8192 vector is
normalised as 4 independent groups of 2048. The DeltaNet output norm is `rms_norm(y, weight, 1e-6)`
over `dv=128` times `sigmoid(gate)` in FP32.

### Hyper-connections

The residual `H` is 4 streams of 2048, initialised by tiling the token embedding 4 times.

Before a block:

1. `n = group_rmsnorm(H, hc_norm.weight, group=2048, eps=1e-6)` (`[8192]`)
2. `d = input_mix_weight_down(n)` (`[260]`; `[256]` in final mixer)
3. `m = silu(d[0..256] / 4)`, 256 wide
4. `g = sigmoid(input_mix_weight_up(m))`, 8192 wide
5. block input `x = mean over the 4 streams of (g * n)`, 2048 wide
6. injection gates `w[s] = 2 * sigmoid(d[256 + s] / 4)`, one scalar per stream `s in 0..3`

After the block with output `b` (2048): `H[s] = H[s] + w[s] * b` for each stream `s`. Note the
update adds to the un-normalised `H`.

After the last layer the final mixer applies steps 1 to 5 only (256-row `down`), and its 2048-dim
output feeds `lm_head` directly with **no separate final norm** (verified in `model.py:30-31,56,79`
and `language.py:1598,1742,2045-2055`).

Each layer applies this twice: once around attention (linear or full), once around the MoE.

### MoE

Unquantized BF16 router `gate.weight [256, 2048]` evaluated in FP32, softmax over all 256 logits in
FP32, top-8 (`num_experts_per_tok=8`), **renormalized** (`norm_topk_prob=True`, equivalent to
`softmax(top8_logits)` in FP32). 256 experts of width 512, plus one shared expert (width 512) whose
output is scaled by `sigmoid(shared_expert_gate(x))` (`shared_expert_gate` is 4-bit `[1, 2048]`) and
added: `out = sum_{e in top8}(w_e * expert_e(x)) + sigmoid(shared_expert_gate(x)) * shared_expert(x)`.

### Linear attention (Gated DeltaNet)

Verified against `mlx_lm/layers/recurrent.py` and `mlx_vlm/models/qwen3_5/{language,gated_delta}.py`:

- Projections (BF16): `mixed_qkv` (`8192`), `z` (`4096` -> `[32, 128]`), `a` (`32`), `b` (`32`).
- Depthwise causal `conv1d` (`C=8192, K=4`, 3-token pre-conv `mixed_qkv` BF16 state, weight
  `[8192, 4, 1]` BF16 with `k=0` oldest `t-3` .. `k=3` newest `t`), accumulated in FP32 -> BF16 ->
  **`silu` applied AFTER conv1d and BEFORE split/norm**.
- Split `conv_out` into `q [16, 128]`, `k [16, 128]`, `v [32, 128]`. Head mapping: `hk = hv / 2`.
- L2 norm (FP32 internal, BF16 out): `q = q * rsqrt(sum(q^2) + 1e-6) * (128^-0.5)`,
  `k = k * rsqrt(sum(k^2) + 1e-6)` (`eps=1e-6` added to **sum**, i.e., `rms_eps = 1e-6 / 128`).
- Gates (FP32 `[32]`): `g = exp(-exp(float(A_log)) * softplus(float(a) + float(dt_bias)))`,
  `beta = sigmoid(float(b))`.
- Recurrent state `S[Hv=32, Dv=128, Dk=128]` in **FP32** (`2 MiB`/layer, `60 MiB`/seq, init 0). Per
  step `t` in FP32:
  1. `S[hv, dv, dk] *= g[hv]`
  2. `kv_mem = sum_{dk}(S[hv, dv, dk] * k[hk, dk])`
  3. `delta = (v[hv, dv] - kv_mem) * beta[hv]`
  4. `S[hv, dv, dk] += k[hk, dk] * delta`
  5. `y[hv, dv] = sum_{dk}(S[hv, dv, dk] * q[hk, dk])` (reads post-update `S`) -> cast to BF16.
- Output goes through `RMSNormGated`: `rms_norm(y, linear_attn.norm.weight, 1e-6)` over `dv=128`
  multiplied in FP32 by **`sigmoid(float(z))`** (`output_gate_type="sigmoid"`, NOT SiLU) -> BF16 ->
  `out_proj [2048, 4096]`.

### Full attention with sparse selection

Per full layer (indices `3, 7, 11, ..., 39`):

1. `index_qk_proj(x)` (`[640]`) gives 4 indexer queries (`[4, 128]`) and 1 indexer key (`[128]`).
   Raw keys are cached in **BF16**.
2. Complete 4-token blocks are mean-pooled in **FP32**, cast back to **BF16**, normalised
   (`k_layernorm`), and rotated with partial NeoX RoPE (**`rotary_dim = 64`**, dims `0..63`, NOT 32)
   at `pos = block_idx * 4`. Pooled block keys are cached in **BF16**.
3. Queries undergo `q_layernorm` (BF16) and partial NeoX RoPE (`rotary_dim = 64`) at query `pos`.
4. When complete blocks `(pos + 1) // 4 <= 512`, skip sparse gather and run dense causal attention.
5. Otherwise score in **FP32** (compile without `-ffast-math`):
   `score[b] = sum_{h=0..3}(max(dot_f32(q[h], block_keys[b]), 0.0f)) / sqrt(128.0f)` for
   `0 <= b < (pos + 1) // 4`, else `-inf`. Take the top-512 blocks via `argpartition`.
6. Attend (scale `256^-0.5 = 0.0625`, GQA 16 Q / 2 KV, `kv_head = q_head / 8`) to the `512 * 4 = 2048`
   tokens of the selected blocks plus the incomplete tail `[((pos + 1) // 4) * 4 .. pos]` (`0..3`
   tokens, max 2,051 tokens).
7. **`q_proj` (`[8192]`) is per-head interleaved `[16, 2, 256]`**: for each head `h in 0..15`,
   `Q[h] = q_proj[h*512 .. h*512+255]` and `gate[h] = q_proj[h*512+256 .. h*512+511]`. `q_norm` and
   `k_norm` are plain RMSNorm over 256; partial RoPE applies to dims `0..63`. Attention output is
   multiplied elementwise by `sigmoid(gate)` before `o_proj [2048, 4096]`.

### N-gram embedding and PLE block (layer 1)

Runs before layer 1's attention hyper-connection: `H = H + ple(H, input_ids)`.

- **Hashing.** Keep the previous 2 raw token IDs, initialised to **`eos = text_config.eos_token_id =
  248044`** (`<|endoftext|>`, NOT `248046`). For each token `h[i]` in `[prev, input_ids]`:
  `t0 = h[i]`, `t1 = h[i-1]`, `t2 = (248044 if t1 == 248044 else h[i-2])`. With `seed = 1234`
  (default), `ple_layer_index = 0`, `vocab_size = 248320`, exact `int64` multipliers are
  `[23703573157769, 20109073645365, 8052911324071]`. `h_bi = (t0*m0) XOR (t1*m1)` feeds heads `0..7`;
  `h_tri = h_bi XOR (t2*m2)` feeds heads `8..15`. Head `h` directly indexes table
  `ngram_embedding.{h}` at row `hash mod prime[h]`. Concatenate 16 rows of 128 to get `e` (2048).
- **Gate.** `keys = group_rmsnorm(key_proj(e), norm_key, 2048)` as `[4, 2048]`;
  `queries = group_rmsnorm(H, norm_query, 2048)` as `[4, 2048]`; per stream
  `g = dot_f32(keys, queries) / sqrt(2048)`, then `g = sign(g) * sqrt(max(|g|, 1e-6))`;
  `gated[s] = sigmoid(g[s]) * value_proj(e)`.
- **Conv.** `out = gated + silu(conv1d(group_rmsnorm(gated, norm_conv, 2048)))`, depthwise, kernel
  4, dilation 3, 9-token BF16 state of `normed` (init 0), weight `[8192, 4, 1]` (`k=0` multiplies
  `t-9` .. `k=3` multiplies `t`).

## What the existing engine offers

Code map: `crates/studio-metal/shaders/qwen3_moe.metal` (kernels), `objc/qwen3_engine.m` (encode and
dispatch), `src/qwen3.rs` (FFI), `crates/studio-cli/src/loader.rs` (mmap, GPU pack),
`crates/studio-model` (config and schema validation), `crates/studio-serve` (scheduler, paged KV,
prefix cache, sampler, server).

- **Reusable with new shapes:** 4-bit GEMV/GEMM kernels, the GPU weight packer, MoE gate/up/down
  kernels, top-k, argmax and sampling.
- **Reusable for the 10 full layers after re-tiling:** the split-KV decode and prefill attention
  kernels (head dim 256, 2 KV heads, sparse block gather, output gate).
- **N-gram tables vs `WeightArena` (`crates/studio-cli/src/loader.rs`, `crates/studio-metal/objc/qwen3_engine.m`):**
  Today's loader packs every weight into one wired `WeightArena` `MTLBuffer` and falls back to slow
  staged packing when `arena + shards + 1 GiB > 51.84 GiB`. Packing Qwen4's `29.11 GiB` text weights
  (`18.39 GiB` active weights + `10.73 GiB` n-gram tables) into `WeightArena` would trigger staged boot
  (`29.1 + 30.0 > 51.84 GiB`) and pin `10.73 GiB` of wired GPU RAM for 16 rows (~1.15 KiB) per
  token. Keep the 16 n-gram tables outside `WeightArena`: inspect `ple_storage.py`, and prefer CPU-side
  gather directly from the `mmap`'d shards into a small 2048-element staging buffer, cutting wired GPU
  weights to `18.39 GiB`.
- **`studio-serve` and `studio-cli` are Qwen3-coupled (not drop-in reusable):**
  - `crates/studio-serve/src/scheduler.rs` directly owns `Qwen3Metal4Engine`, `PrefixKvManager`,
    `PromptLookupDrafter`, and `Qwen3DraftEngine`. Introduce an engine abstraction and **disable
    speculative decoding (PLD and draft) for Qwen4 in v1** (rejecting draft tokens requires rolling
    back DeltaNet SSM states, 30 conv1d windows, and PLE conv + token-history state).
  - `crates/studio-serve/src/tokenizer.rs` hard-codes the Qwen3 symlink and unconditionally inserts
    Qwen3 EOS IDs (`151_643`, `151_645`), which would falsely stop Qwen4 (`vocab_size = 248,320`, EOS
    `248046`/`248044`). Make tokenizer path and EOS IDs model-driven.
  - `crates/studio-serve/src/server.rs`, `chat_template.rs`, and `tool_parser.rs` hard-code
    `SERVED_MODEL_ID`, Qwen3-Coder's chat template, and XML `<function=...>` tool parsing.
  - `crates/studio-cli/src/main.rs` has no `--model <name>` flag (selecting a `./models/{name}`
    symlink), and `scripts/run_test_cycle.sh` hard-codes `models/qwen3-coder-30b-a3b-4bit`.
- **Shader compilation (`crates/studio-metal/build.rs`):** All shaders compile with `-O3 -ffast-math`.
  Compile precision-sensitive Qwen4 shaders (at least the indexer scoring kernel) without
  `-ffast-math` during Phases 2-3 until exact block-set parity passes, then A/B `-ffast-math`.
- **Hard-coded today:** `studio-model` rejects any `model_type` other than `qwen3_moe`; shapes such
  as 5120-row QKV, 128 experts and 96 KiB KV per token are compiled into kernels and constants.
- **Precedent for a second engine:** the Qwen3-0.6B draft model has its own `qwen3_draft.{h,m,metal}`
  and `draft.rs`. Follow that pattern (new `qwen4_*` files) instead of threading Qwen4 through the
  Qwen3 kernels.

## Plan

Each phase ends with a gate. Do not start the next phase on a failed gate.

**Phase 0: oracle and baseline** (needs the disk blocker cleared)
- Inspected `Qwen4-35B-A3B-4bit-text` headers, `tokenizer_config.json`, `chat_template.jinja`, and
  `generation_config.json` (verified 0 diffs vs `docs/qwen4/tensors.tsv` on all 2,271 text tensors).
- Download `mlx-community/Qwen4-35B-A3B-4bit-text`, symlink it at `./models/qwen4-35b-a3b-4bit`,
  and run it with **`mlx-lm` PR #2140** (`git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2140/head`,
  SHA `7b35ab57`) in a separate oracle venv.
- Run `evals/qwen4_oracle.py` to emit `evals/golden_qwen4_35b_a3b_4bit.json` (greedy tokens, top-16
  logits, per-layer hidden checkpoints, router top-8 per layer, indexer selected blocks on full
  layers, a mid-prompt EOS `248044` PLE reset case, and a `>2,048`-token sparse-selection case).
- Run `benchmarks/qwen4_mlx_baseline.py` to record `results/baseline-qwen4-mlx-lm.{json,md}` in the
  same format as `results/baseline-mlx-lm.json`, including a 32k-context decode run.
- Gate: golden file is reproducible across two oracle runs; baseline receipt written.

**Phase 1: loader and schema**
- Config parsing and tensor-schema validation for `qwen4_moe`, text tensors only; resolve the five
  questions above.
- Keep the 16 n-gram tables outside `WeightArena` (`18.39 GiB` wired arena + `mmap` n-gram tables).
- Define `--model <name>` CLI selection and a Qwen4 cycle runner (keeping `scripts/run_test_cycle.sh` for Qwen3 unchanged).
- Gate: `studio inspect-model` reports the Qwen4 checkpoint and fails loudly on a wrong schema.

**Phase 2: short-context single-stream decode**
- Embedding, hyper-connections, MoE (256 experts, BF16 router, shared expert), DeltaNet decode step
  with conv state, full attention with dense fallback only, final mixer, `lm_head`.
- The n-gram/PLE block is required here too: it feeds layer 1, so parity cannot pass without it;
  match PLE EOS-reset semantics and verify M-RoPE text permutation.
- Compile Qwen4 kernels without `-ffast-math` initially (or isolate scoring/norm) to eliminate compiler
  reassociation during parity bring-up.
- Build layer by layer against the oracle traces.
- Gate: golden top-1 100% on cases under 2,048 tokens, within the cosine and logit-error bounds in
  `AGENTS.md`.

**Phase 3: sparse selection**
- Indexer cache (matching reference dtype), pooled block keys, FP32 scoring, top-512 selection, gathered attention.
- Note that `KV_BLOCK_SIZE = 16` in `crates/studio-serve/src/kv_cache.rs` is an exact multiple of
  `indexer_compress_ratio = 4` (4 complete indexer blocks per KV page).
- Gate: selected block sets match the oracle exactly on the long golden case; top-1 parity holds.

**Phase 4: prefill**
- Projections batch as today; verify multi-turn EOS-reset handling in PLE prefill.
- Do not write a naive per-token DeltaNet state scan over DRAM (`60 MiB * 2 * 32k ≈ 4 TB` at 32k).
  Because one `128x128` FP32 head state (`64 KiB`) exceeds M4 Max's `32 KiB` threadgroup SRAM, tile each
  head state along the V dimension (e.g. `128x16` = `8 KiB`/TG, 256 TGs/layer across 40 cores) to keep
  `S` resident across a chunk of tokens, or use the chunkwise parallel WY formulation (Phase 4 or Phase 6).
- Gate: prefill-then-decode matches token-by-token decode on golden cases.

**Phase 5: prefix cache, batching, and serving**
- Wire `studio-serve` (engine abstraction, model-driven tokenizer/EOS/chat template/tool parser/model ID,
  speculative decoding disabled for Qwen4).
- A prefix snapshot must capture all four per-sequence recurrent state components: (1) 30x DeltaNet SSM
  states (`60 MiB`), (2) 30x DeltaNet 3-token conv1d windows, (3) 1x PLE 9-token dilated conv1d window,
  and (4) 1x PLE last-2-token IDs.
- Candidate v1 design to confirm with the owner: a small fixed LRU pool of `16-32` full recurrent
  snapshots (`~1-2 GiB` total) captured at prompt-end / every `2048-4096` tokens, paired with standard
  16-token paged KV + indexer blocks for the 10 full layers, then multi-stream decode.
- Gate: warm-prefix and `C>1` outputs equal cold single-stream outputs.

**Phase 6: tuning**
- Only now run the autoresearch loop for speed.

## Budgets (arithmetic, to be replaced by measurements)

- **KV:** 10 layers x 2 heads x 256 dims x (K+V) x 2 bytes = 20,480 bytes per token. 128k context is
  about 2.5 GiB; 1M is about 19.5 GiB.
- **Indexer cache:** one 128-dim BF16 raw key per token per full layer (`2,560 B/tok`), plus one
  128-dim BF16 pooled key per 4 tokens (`640 B/tok`) = **`3,200 B/tok` (`3.125 KiB/tok`, `400.0 MiB`
  at 128k)**.
- **Recurrent state:** about 2 MiB per linear layer, about 60 MiB per sequence, plus conv windows.
- **Working set:** `29.11 GiB` of text weights splits into `18.39 GiB` active weights + `10.73 GiB`
  n-gram tables (touched 16 rows per token). Keeping n-gram tables out of `WeightArena` brings wired
  GPU weights to `~18.4 GiB`, leaving ample headroom within the `51.84 GiB` working set for `2.5 GiB`
  128k KV + indexer cache + `1-2 GiB` snapshot pool + `C=8` active recurrent states (`480 MiB`). 1M
  context does not leave room for much else.
- **Decode bandwidth:** `~2.03 GB` moved per token: `~1.90 GB` active weights (`566 MB` experts,
  `570 MB` linear_attn, `286 MB` `lm_head`, `194 MB` hyper-connections, `161 MB` full_attn+indexer,
  `71 MB` shared expert, `42 MB` router, `12 MB` PLE projections) **plus `126 MB/tok` (`120 MiB/tok`)
  to read and write the 30 FP32 DeltaNet states**. Combined with extra dispatches over Qwen3's `~290`
  dispatches (`~1.05 ms` host/dispatch gap), expect **`~150-185 tok/s`** short decode after fusion
  rather than `~200 tok/s`. At 32k context, Qwen4 should **substantially beat Qwen3's `59.2 tok/s`**
  because sparse top-512 caps full-attention KV reads at `2,048` tokens (`~40 MB/tok` vs Qwen3's
  `3.22 GB/tok`).

## Risks

- **Discrete choices amplify rounding.** Indexer block selection and expert routing are both top-k.
  The reference notes these paths are "batch-shape sensitive" and runs batched prefill one row at a
  time to keep results consistent. `-ffast-math` in `build.rs` is also a parity risk for cut-off
  blocks. Match reference precision (FP32 scoring) and operation order before optimising, and expect
  the Qwen3 tie-break allowance to be needed more often.
- **Prefix cache does not carry over.** The current scheme shares 16-token KV blocks; DeltaNet state
  is 60 MiB per snapshot (plus conv windows and PLE history). Snapshots must be sparse, with replay from
  the nearest one. This is a design task, not a port.
- **Batched prefill gains less.** 30 of 40 layers have a sequential recurrence; use a V-tiled
  SRAM/register scan or the chunkwise parallel WY formulation to avoid O(T) DRAM state round-trips.
- **Hyper-connection cost.** Two 8192-wide low-rank projections per block, 80 per token, are new
  dispatches. The Qwen3 engine's remaining single-stream overhead is already per-dispatch; fuse these
  with neighbouring kernels early.
- **Reference instability.** `qwen4_exp` may change. Pin the version and record it in the golden file.

## Rules of engagement

- Follow `AGENTS.md`: `./scripts/run_test_cycle.sh` for every iteration, one hypothesis per cycle,
  receipts for everything, correctness before speed, and read and update
  `results/rejected-optimizations.md`. Its "Empirical Rules" section also covers measurement pitfalls
  (profile timestamp overhead, session drift) that apply to Qwen4 work.
- Model paths: symlinks under `./models/` only; no `--model-dir`, no env-var overrides, no downloads
  at startup.
- KV stays unquantized 16-bit. The reference offers a quantized KV cache class; do not port it.
- The Qwen3 cycle must keep passing unchanged after every Qwen4 change.
- Stop and ask the owner about: freeing disk, checkpoint variant (`-4bit` vs `-4bit-text`), n-gram
  storage strategy, `--model` CLI UX, editing `AGENTS.md`, upgrading the project `.venv`, and the
  prefix-cache snapshot design.
