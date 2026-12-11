#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Precision-Critical Indexer & Exact Top-512 Selection Shaders
// COMPILED WITH -O3 -fno-fast-math (NO fast-math reassociation!)
//
// Verified against mlx-lm PR #2140 (`qwen4_exp/layers.py` + `qsa_kernel.py`):
//   - ALL RMSNorm weights already have `1 + w` folded in checkpoint -> plain `w`!
//   - Indexer rotary_dim = 64 (dims 0..63, NeoX half-split, inv_freq = theta^(-2d/64))
//   - Indexer cache dtype = BF16 for BOTH raw_k [10, max_seq, 128] and pool_k [10, max_seq/4, 128]
//     (~3.125 KiB/tok = 400 MiB @ 128k context!)
//   - Order: mean-pool 4 raw_k in FP32 -> cast BF16 -> k_layernorm -> cast BF16 -> RoPE(pos=blk*4) -> BF16
//   - Scoring in strict FP32: sum_{h=0..3} max(dot_f32(q[h], k_pool[b]), 0.0f) / sqrt(128.0f)
//   - Paged KV alignment: 1 KV page (16 tok) = 4 complete indexer blocks (4 tok each)
// ============================================================================

constant uint Q4_IDX_HEADS = 4;
constant uint Q4_IDX_DIM = 128;
constant uint Q4_KV_PAGE_SHIFT = 4;
constant uint Q4_KV_PAGE_MASK = 15u;

struct Q4IndexerUpdateParams {
    uint pos;
    uint full_layer_idx;     // 0..9
    uint max_seq_len;        // aligned to 16
    uint rope_dim;           // 64
    float rms_eps;           // 1e-6
    float rope_theta;        // 1e7
};

// Plain RMSNorm over 128 dims (checkpoint weights already have 1+w folded!)
inline float4 idx_rmsnorm_128(float4 v, float4 w, float eps) {
    float sq = simd_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
    return (v * inv_rms) * w;
}

// Partial NeoX half-split RoPE on dims 0..rope_dim-1 (rope_dim = 64 -> 32 pairs (lane, lane+32))
inline void idx_apply_partial_rope_128(
    threadgroup float* buf,
    uint pos,
    uint rope_dim,
    float rope_theta,
    uint lane)
{
    uint half_r = rope_dim >> 1; // 32
    if (lane < half_r) {
        float exponent = -2.0f * float(lane) / float(rope_dim);
        float inv_freq = pow(rope_theta, exponent);
        float angle = float(pos) * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float x0 = buf[lane];
        float x1 = buf[lane + half_r];
        buf[lane]          = x0 * c - x1 * s;
        buf[lane + half_r] = x1 * c + x0 * s;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// ----------------------------------------------------------------------------
// 1. Single-token Indexer Query Prep + BF16 Raw Key Append + 4-Token Block Pool
//    Dispatch: 5 threadgroups (0..3 = Q heads, 4 = K append + block pool), 32 threads/TG.
// ----------------------------------------------------------------------------
kernel void q4_indexer_update_c1(
    device const float* idx_qk [[buffer(0)]],        // [640] = 4x128 Q + 128 K
    device const bfloat* q_norm_w [[buffer(1)]],     // [128]
    device const bfloat* k_norm_w [[buffer(2)]],     // [128]
    device const uint* page_table [[buffer(3)]],     // [num_pages]
    device bfloat* idx_q_rot_out [[buffer(4)]],      // [4, 128] BF16
    device bfloat* idx_raw_k_cache [[buffer(5)]],    // [10, max_seq_len, 128] BF16
    device bfloat* idx_pool_k_cache [[buffer(6)]],   // [10, max_seq_len / 4, 128] BF16
    constant Q4IndexerUpdateParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float tmp[128];

    if (tgid < Q4_IDX_HEADS) {
        device const float4* q4 = (device const float4*)(idx_qk + tgid * Q4_IDX_DIM);
        device const bfloat4* w4 = (device const bfloat4*)q_norm_w;
        float4 q_bf = float4(bfloat4(q4[lane]));
        float4 v = float4(bfloat4(idx_rmsnorm_128(q_bf, float4(w4[lane]), p.rms_eps)));
        uint base = lane * 4u;
        tmp[base + 0u] = v.x; tmp[base + 1u] = v.y;
        tmp[base + 2u] = v.z; tmp[base + 3u] = v.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        idx_apply_partial_rope_128(tmp, p.pos, p.rope_dim, p.rope_theta, lane);

        device bfloat* dst = idx_q_rot_out + tgid * Q4_IDX_DIM;
        *(device bfloat4*)(dst + base) = bfloat4(float4(tmp[base + 0u], tmp[base + 1u], tmp[base + 2u], tmp[base + 3u]));
        return;
    }

    // tgid == 4: append BF16 raw key and, if completing a 4-token block, mean-pool + norm + RoPE!
    uint page_idx = p.pos >> Q4_KV_PAGE_SHIFT;
    uint phys_page = page_table[page_idx];
    uint tok_in_page = p.pos & Q4_KV_PAGE_MASK;
    ulong phys_tok = ((ulong)phys_page << Q4_KV_PAGE_SHIFT) | (ulong)tok_in_page;
    ulong raw_layer_base = (ulong)p.full_layer_idx * (ulong)p.max_seq_len * (ulong)Q4_IDX_DIM;

    device const float4* k4_in = (device const float4*)(idx_qk + Q4_IDX_HEADS * Q4_IDX_DIM);
    bfloat4 kv_bf = bfloat4(k4_in[lane]);
    *(device bfloat4*)(idx_raw_k_cache + raw_layer_base + phys_tok * (ulong)Q4_IDX_DIM + lane * 4u) = kv_bf;

    if ((p.pos & 3u) == 3u) {
        ulong block_tok0 = phys_tok - 3ul;
        float4 k0 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 0ul) * (ulong)Q4_IDX_DIM + lane * 4u));
        float4 k1 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 1ul) * (ulong)Q4_IDX_DIM + lane * 4u));
        float4 k2 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 2ul) * (ulong)Q4_IDX_DIM + lane * 4u));
        float4 k3 = float4(kv_bf);
        // Mean-pool in FP32 -> cast to BF16 -> k_layernorm -> cast to BF16 -> RoPE(pos=blk*4) -> BF16
        float4 mean_k = float4(bfloat4(((k0 + k1) + (k2 + k3)) * 0.25f));

        device const bfloat4* kw4 = (device const bfloat4*)k_norm_w;
        float4 normed = float4(bfloat4(idx_rmsnorm_128(mean_k, float4(kw4[lane]), p.rms_eps)));
        uint base = lane * 4u;
        tmp[base + 0u] = normed.x; tmp[base + 1u] = normed.y;
        tmp[base + 2u] = normed.z; tmp[base + 3u] = normed.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint block_pos0 = p.pos & ~3u;
        idx_apply_partial_rope_128(tmp, block_pos0, p.rope_dim, p.rope_theta, lane);

        uint sub_blk = (p.pos >> 2) & 3u;
        ulong phys_blk = ((ulong)phys_page << 2) | (ulong)sub_blk;
        ulong max_blocks = (ulong)(p.max_seq_len >> 2);
        ulong pool_layer_base = (ulong)p.full_layer_idx * max_blocks * (ulong)Q4_IDX_DIM;
        *(device bfloat4*)(idx_pool_k_cache + pool_layer_base + phys_blk * (ulong)Q4_IDX_DIM + base) =
            bfloat4(float4(tmp[base + 0u], tmp[base + 1u], tmp[base + 2u], tmp[base + 3u]));
    }
}

// ----------------------------------------------------------------------------
// 1b. Batched Indexer Query Prep + Raw Key Append (Pass 1) & Block Pool (Pass 2)
// ----------------------------------------------------------------------------
struct Q4BatchIndexerUpdateParams {
    uint batch_size;
    uint full_layer_idx;
    uint max_seq_len;
    uint page_table_stride;
    uint rope_dim;       // 64
    uint qkv_idx_stride; // 9856
    float rms_eps;
    float rope_theta;
};

// Grid: (5, batch_size, 1), threadsPerThreadgroup = 32
kernel void q4_batch_indexer_prep_and_raw_append(
    device const float* batch_qkv_idx [[buffer(0)]],   // [B, 9856], index_qk at +9216
    device const bfloat* q_norm_w [[buffer(1)]],       // [128]
    device const uint* positions [[buffer(2)]],        // [B]
    device const uint* seq_ids [[buffer(3)]],          // [B]
    device const uint* seq_page_tables [[buffer(4)]],  // [num_seqs, stride]
    device bfloat* batch_idx_q_rot [[buffer(5)]],      // [B, 4, 128] BF16
    device bfloat* idx_raw_k_cache [[buffer(6)]],      // [10, max_seq_len, 128] BF16
    constant Q4BatchIndexerUpdateParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint kind = tgid.x;
    uint b = tgid.y;
    if (b >= p.batch_size) return;

    device const float* idx_qk = batch_qkv_idx + (ulong)b * (ulong)p.qkv_idx_stride + 9216ul;
    uint pos = positions[b];

    if (kind < Q4_IDX_HEADS) {
        threadgroup float tmp[128];
        device const float4* q4 = (device const float4*)(idx_qk + kind * Q4_IDX_DIM);
        device const bfloat4* w4 = (device const bfloat4*)q_norm_w;
        float4 q_bf = float4(bfloat4(q4[lane]));
        float4 v = float4(bfloat4(idx_rmsnorm_128(q_bf, float4(w4[lane]), p.rms_eps)));
        uint base = lane * 4u;
        tmp[base + 0u] = v.x; tmp[base + 1u] = v.y;
        tmp[base + 2u] = v.z; tmp[base + 3u] = v.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        idx_apply_partial_rope_128(tmp, pos, p.rope_dim, p.rope_theta, lane);

        device bfloat* dst = batch_idx_q_rot + ((ulong)b * (ulong)Q4_IDX_HEADS + (ulong)kind) * (ulong)Q4_IDX_DIM;
        *(device bfloat4*)(dst + base) = bfloat4(float4(tmp[base + 0u], tmp[base + 1u], tmp[base + 2u], tmp[base + 3u]));
        return;
    }

    uint sid = seq_ids[b];
    device const uint* pt = seq_page_tables + (ulong)sid * (ulong)p.page_table_stride;
    uint phys_page = pt[pos >> Q4_KV_PAGE_SHIFT];
    ulong phys_tok = ((ulong)phys_page << Q4_KV_PAGE_SHIFT) | (ulong)(pos & Q4_KV_PAGE_MASK);
    ulong raw_layer_base = (ulong)p.full_layer_idx * (ulong)p.max_seq_len * (ulong)Q4_IDX_DIM;

    device const float4* k4_in = (device const float4*)(idx_qk + Q4_IDX_HEADS * Q4_IDX_DIM);
    *(device bfloat4*)(idx_raw_k_cache + raw_layer_base + phys_tok * (ulong)Q4_IDX_DIM + lane * 4u) = bfloat4(k4_in[lane]);
}

// Pass 2: Pool every block completed by token `b` where (positions[b] & 3) == 3.
// Grid: (batch_size, 1, 1), threadsPerThreadgroup = 32
kernel void q4_batch_indexer_pool_blocks(
    device const bfloat* k_norm_w [[buffer(0)]],
    device const uint* positions [[buffer(1)]],
    device const uint* seq_ids [[buffer(2)]],
    device const uint* seq_page_tables [[buffer(3)]],
    device const bfloat* idx_raw_k_cache [[buffer(4)]],
    device bfloat* idx_pool_k_cache [[buffer(5)]],
    constant Q4BatchIndexerUpdateParams& p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (b >= p.batch_size) return;
    uint pos = positions[b];
    if ((pos & 3u) != 3u) return;

    uint sid = seq_ids[b];
    device const uint* pt = seq_page_tables + (ulong)sid * (ulong)p.page_table_stride;
    uint phys_page = pt[pos >> Q4_KV_PAGE_SHIFT];
    ulong phys_tok = ((ulong)phys_page << Q4_KV_PAGE_SHIFT) | (ulong)(pos & Q4_KV_PAGE_MASK);
    ulong block_tok0 = phys_tok - 3ul;
    ulong raw_layer_base = (ulong)p.full_layer_idx * (ulong)p.max_seq_len * (ulong)Q4_IDX_DIM;

    float4 k0 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 0ul) * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 k1 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 1ul) * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 k2 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 2ul) * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 k3 = float4(*(device const bfloat4*)(idx_raw_k_cache + raw_layer_base + (block_tok0 + 3ul) * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 mean_k = float4(bfloat4(((k0 + k1) + (k2 + k3)) * 0.25f));

    threadgroup float tmp[128];
    device const bfloat4* kw4 = (device const bfloat4*)k_norm_w;
    float4 normed = float4(bfloat4(idx_rmsnorm_128(mean_k, float4(kw4[lane]), p.rms_eps)));
    uint base = lane * 4u;
    tmp[base + 0u] = normed.x; tmp[base + 1u] = normed.y;
    tmp[base + 2u] = normed.z; tmp[base + 3u] = normed.w;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint block_pos0 = pos & ~3u;
    idx_apply_partial_rope_128(tmp, block_pos0, p.rope_dim, p.rope_theta, lane);

    uint sub_blk = (pos >> 2) & 3u;
    ulong phys_blk = ((ulong)phys_page << 2) | (ulong)sub_blk;
    ulong max_blocks = (ulong)(p.max_seq_len >> 2);
    ulong pool_layer_base = (ulong)p.full_layer_idx * max_blocks * (ulong)Q4_IDX_DIM;
    *(device bfloat4*)(idx_pool_k_cache + pool_layer_base + phys_blk * (ulong)Q4_IDX_DIM + base) =
        bfloat4(float4(tmp[base + 0u], tmp[base + 1u], tmp[base + 2u], tmp[base + 3u]));
}

// ----------------------------------------------------------------------------
// 2. Exact FP32 Indexer Block Scoring over BF16 Cached Keys/Queries (NO -ffast-math!)
//    score[b] = (sum_{h=0..3} max(0.0f, dot_f32(q[h], k_pool[b]))) / sqrt(128.0f)
//    Dispatch: grid = (ceil(max_blocks / 4), batch_size, 1), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
struct Q4IndexerScoreParams {
    uint score_stride;       // stride between batch rows in `out_scores`
    uint full_layer_idx;     // 0..9
    uint max_seq_len;
    uint batch_size;
    uint page_table_stride;
    float inv_sqrt_dim;      // 1.0f / sqrt(128.0f)
};

kernel void q4_indexer_score_blocks(
    device const bfloat* idx_q_rot [[buffer(0)]],       // [B, 4, 128] BF16
    device const bfloat* idx_pool_k_cache [[buffer(1)]],// [10, max_seq_len / 4, 128] BF16
    device const uint* page_tables [[buffer(2)]],       // [num_seqs, stride]
    device const uint* seq_ids [[buffer(3)]],           // [B]
    device const uint* num_blocks_per_tok [[buffer(4)]],// [B] = (pos + 1) / 4
    device float* out_scores [[buffer(5)]],             // [B, score_stride]
    constant Q4IndexerScoreParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b_tok = tgid.y;
    if (b_tok >= p.batch_size) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint blk = tgid.x * 4u + sid;
    uint n_blks = num_blocks_per_tok[b_tok];
    if (blk >= n_blks) return;

    uint seq_id = seq_ids[b_tok];
    device const uint* pt = page_tables + (ulong)seq_id * (ulong)p.page_table_stride;
    uint phys_page = pt[blk >> 2];
    ulong phys_blk = ((ulong)phys_page << 2) | (ulong)(blk & 3u);
    ulong max_blocks = (ulong)(p.max_seq_len >> 2);
    ulong pool_layer_base = (ulong)p.full_layer_idx * max_blocks * (ulong)Q4_IDX_DIM;

    float4 k4 = float4(*(device const bfloat4*)(idx_pool_k_cache + pool_layer_base + phys_blk * (ulong)Q4_IDX_DIM + lane * 4u));

    device const bfloat* q_base = idx_q_rot + (ulong)b_tok * (ulong)(Q4_IDX_HEADS * Q4_IDX_DIM);
    float4 q0 = float4(*(device const bfloat4*)(q_base + 0ul * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 q1 = float4(*(device const bfloat4*)(q_base + 1ul * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 q2 = float4(*(device const bfloat4*)(q_base + 2ul * (ulong)Q4_IDX_DIM + lane * 4u));
    float4 q3 = float4(*(device const bfloat4*)(q_base + 3ul * (ulong)Q4_IDX_DIM + lane * 4u));

    float d0 = simd_sum((q0.x * k4.x + q0.y * k4.y) + (q0.z * k4.z + q0.w * k4.w));
    float d1 = simd_sum((q1.x * k4.x + q1.y * k4.y) + (q1.z * k4.z + q1.w * k4.w));
    float d2 = simd_sum((q2.x * k4.x + q2.y * k4.y) + (q2.z * k4.z + q2.w * k4.w));
    float d3 = simd_sum((q3.x * k4.x + q3.y * k4.y) + (q3.z * k4.z + q3.w * k4.w));

    if (lane == 0u) {
        float s = (max(0.0f, d0) + max(0.0f, d1)) + (max(0.0f, d2) + max(0.0f, d3));
        out_scores[(ulong)b_tok * (ulong)p.score_stride + (ulong)blk] = s * p.inv_sqrt_dim;
    }
}

// ----------------------------------------------------------------------------
// 3. Exact Deterministic Top-512 Radix Selection (NO -ffast-math!)
//    Emits exact top-512 block IDs in strictly ascending block-ID order (matching qsa_kernel.py:307)
//    with deterministic lowest-index-first tie-breaking.
//    Dispatch: grid = (batch_size, 1, 1), threadsPerThreadgroup = 256.
// ----------------------------------------------------------------------------
inline uint float_to_sortable_u32(float f) {
    uint bits = as_type<uint>(f);
    uint mask = -int(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}

struct Q4TopkSelectParams {
    uint score_stride;
    uint top_k; // 512
};

kernel void q4_indexer_topk_select(
    device const float* scores [[buffer(0)]],            // [B, score_stride]
    device const uint* num_blocks_per_tok [[buffer(1)]], // [B]
    device uint* out_selected_blocks [[buffer(2)]],      // [B, top_k]
    constant Q4TopkSelectParams& p [[buffer(3)]],
    uint b_tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n = num_blocks_per_tok[b_tok];
    uint k = p.top_k;
    device uint* dst = out_selected_blocks + (ulong)b_tok * (ulong)k;

    if (n <= k) {
        for (uint i = tid; i < n; i += 256u) {
            dst[i] = i;
        }
        return;
    }

    device const float* row_scores = scores + (ulong)b_tok * (ulong)p.score_stride;

    threadgroup atomic_uint hist[256];
    threadgroup uint shared_prefix;
    threadgroup uint shared_rem;
    threadgroup uint tg_chunk_eq[8];
    threadgroup uint tg_chunk_take[8];
    threadgroup uint tg_base_out;
    threadgroup uint tg_base_eq;

    if (tid == 0u) {
        shared_prefix = 0u;
        shared_rem = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        uint prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        uint cur_prefix = shared_prefix;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n; i += 256u) {
            uint key = float_to_sortable_u32(row_scores[i]);
            if ((key & prefix_mask) == cur_prefix) {
                uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = shared_rem;
            uint chosen_b = 0u;
            uint acc = 0u;
            for (int b = 255; b >= 0; --b) {
                uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem) {
                    chosen_b = uint(b);
                    shared_rem = rem - acc;
                    shared_prefix = cur_prefix | (chosen_b << shift);
                    break;
                }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh_key = shared_prefix;
    uint need_eq = shared_rem;

    if (tid == 0u) {
        tg_base_out = 0u;
        tg_base_eq = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;
    uint lane = tid & 31u;

    for (uint chunk = 0u; chunk < n; chunk += 256u) {
        uint idx = chunk + tid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (idx < n) {
            uint key = float_to_sortable_u32(row_scores[idx]);
            is_gt = (key > thresh_key) ? 1u : 0u;
            is_eq = (key == thresh_key) ? 1u : 0u;
        }

        uint sg_eq_excl = simd_prefix_exclusive_sum(is_eq);
        if (lane == 31u) {
            tg_chunk_eq[sid] = sg_eq_excl + is_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_eq_off = 0u;
        for (uint s = 0u; s < sid; ++s) {
            sg_eq_off += tg_chunk_eq[s];
        }

        uint cur_base_eq = tg_base_eq;
        uint cur_base_out = tg_base_out;
        uint eq_rank_global = cur_base_eq + sg_eq_off + sg_eq_excl;
        uint take_eq = (is_eq != 0u && eq_rank_global < need_eq) ? 1u : 0u;
        uint take = (is_gt != 0u || take_eq != 0u) ? 1u : 0u;

        uint sg_take_excl = simd_prefix_exclusive_sum(take);
        if (lane == 31u) {
            tg_chunk_take[sid] = sg_take_excl + take;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_take_off = 0u;
        for (uint s = 0u; s < sid; ++s) {
            sg_take_off += tg_chunk_take[s];
        }

        if (take != 0u) {
            uint out_pos = cur_base_out + sg_take_off + sg_take_excl;
            if (out_pos < k) {
                dst[out_pos] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint chunk_taken = 0u;
            uint chunk_eqs = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                chunk_taken += tg_chunk_take[s];
                chunk_eqs += tg_chunk_eq[s];
            }
            tg_base_out = cur_base_out + chunk_taken;
            tg_base_eq = cur_base_eq + chunk_eqs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
