#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen3-Coder-30B-A3B (MLX 4-bit group_size=64 + 8-bit router, BF16 scales/KV)
// Specialized for Apple M4 Max (40 GPU cores, SIMD width = 32, hidden = 2048).
// ============================================================================

constant uint Q3_HIDDEN = 2048;
constant uint Q3_Q_HEADS = 32;
constant uint Q3_KV_HEADS = 4;
constant uint Q3_HEAD_DIM = 128;
constant uint Q3_GQA_RATIO = 8;
constant uint Q3_NUM_EXPERTS = 128;
constant uint Q3_TOP_K = 8;
constant uint Q3_MOE_INTER = 768;

// ----------------------------------------------------------------------------
// 1. 4-bit affine embedding lookup: dequantize row `token_id` -> h[2048] (f32)
//    2048 cols = 256 u32 words = 32 groups of 64.
//    Dispatch: 1 threadgroup of 256 threads (1 thread per u32 word = 8 floats).
// ----------------------------------------------------------------------------
kernel void q3_embed_q4(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device float* out_h [[buffer(3)]],
    constant uint& token_id [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= 256u) return;
    uint grp = tid >> 3; // 8 words per group of 64
    uint packed = weights_u32[(ulong)token_id * 256ul + tid];
    float s = float(scales[(ulong)token_id * 32ul + grp]);
    float b = float(biases[(ulong)token_id * 32ul + grp]);

    uint base = tid << 3;
    out_h[base + 0] = fma(float((packed >>  0) & 0xFu), s, b);
    out_h[base + 1] = fma(float((packed >>  4) & 0xFu), s, b);
    out_h[base + 2] = fma(float((packed >>  8) & 0xFu), s, b);
    out_h[base + 3] = fma(float((packed >> 12) & 0xFu), s, b);
    out_h[base + 4] = fma(float((packed >> 16) & 0xFu), s, b);
    out_h[base + 5] = fma(float((packed >> 20) & 0xFu), s, b);
    out_h[base + 6] = fma(float((packed >> 24) & 0xFu), s, b);
    out_h[base + 7] = fma(float((packed >> 28) & 0xFu), s, b);
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (hidden=2048, BF16 weights, FP32 accumulation, eps=1e-6)
//    Dispatch: 1 threadgroup of 256 threads (each thread handles 8 elements).
// ----------------------------------------------------------------------------
struct RmsNormParams {
    uint dim;
    float eps;
};

kernel void q3_rmsnorm_f32_bf16(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    float sum_sq = 0.0f;
    for (uint i = tid; i < params.dim; i += tg_size) {
        float v = x[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sums[32];
    uint lane = tid & 31u;
    uint sid = tid >> 5;
    if (lane == 0u) tg_sums[sid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    uint num_simds = (tg_size + 31u) >> 5;
    if (tid < 32u) {
        float v = (tid < num_simds) ? tg_sums[tid] : 0.0f;
        total = simd_sum(v);
        if (tid == 0u) tg_sums[0] = rsqrt(total / float(params.dim) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_sums[0];
    for (uint i = tid; i < params.dim; i += tg_size) {
        out[i] = x[i] * inv_rms * float(weight[i]);
    }
}

// ----------------------------------------------------------------------------
// 3. Optimized M4 Max 4-bit affine GEMV (in_cols multiple of 2048, i.e. 2048 or 4096)
//    1 simdgroup (32 lanes) processes 4 output rows simultaneously, reusing x in registers!
//    For in_cols=2048: each lane owns EXACTLY 1 group (64 weights = 2x uint4 loads)!
//    For in_cols=4096: each lane owns EXACTLY 2 groups (128 weights = 4x uint4 loads)!
//    Dispatch: threadgroups = ceil(out_rows / 16), threadsPerThreadgroup = 128 (4 simdgroups).
// ----------------------------------------------------------------------------
struct GemvQ4Params {
    uint out_rows;
    uint in_cols;
    uint add_residual; // 0 = overwrite y, 1 = y += dot
};

inline float dot_u32_q4_group8(uint4 w0, uint4 w1, float s, float b, const thread float* xv) {
    float acc = 0.0f;
    // Unpack 8 u32 words (64 nibbles) with fma(q, s, b)
    uint words[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    for (uint k = 0; k < 8u; ++k) {
        uint p = words[k];
        uint base = k << 3;
        float4 x0 = float4(xv[base + 0], xv[base + 1], xv[base + 2], xv[base + 3]);
        float4 x1 = float4(xv[base + 4], xv[base + 5], xv[base + 6], xv[base + 7]);
        float4 q0 = float4(float((p >>  0) & 0xFu), float((p >>  4) & 0xFu),
                           float((p >>  8) & 0xFu), float((p >> 12) & 0xFu));
        float4 q1 = float4(float((p >> 16) & 0xFu), float((p >> 20) & 0xFu),
                           float((p >> 24) & 0xFu), float((p >> 28) & 0xFu));
        // Rearranged: dot(q*s + b, x) = s * dot(q, x) + b * sum(x) -> saves 8 FMAs per word!
        float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        float qx = dot(q0, x0) + dot(q1, x1);
        acc = fma(s, qx, fma(b, sx, acc));
    }
    return acc;
}

kernel void q3_gemv_q4_k2048_4096(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GemvQ4Params& params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;       // 0..3
    uint lane = tid & 31u;     // 0..31
    uint row_base = (tgid * 4u + sid) * 4u;
    if (row_base >= params.out_rows) return;

    uint num_groups = params.in_cols >> 6; // 32 or 64
    uint u4_per_row = params.in_cols >> 5; // 64 (for 2048) or 128 (for 4096)
    uint groups_per_lane = num_groups >> 5; // 1 (for 2048) or 2 (for 4096)

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g_iter = 0; g_iter < groups_per_lane; ++g_iter) {
        uint grp = g_iter * 32u + lane;
        uint x_base = grp << 6; // * 64
        float xv[64];
        // Load 64 x floats once into registers for all 4 rows
        device const float4* x4 = (device const float4*)(x + x_base);
        for (uint j = 0; j < 16u; ++j) {
            float4 v = x4[j];
            xv[j * 4 + 0] = v.x;
            xv[j * 4 + 1] = v.y;
            xv[j * 4 + 2] = v.z;
            xv[j * 4 + 3] = v.w;
        }

        uint u4_off = grp << 1; // 2 uint4s = 8 u32s = 64 nibbles per group

        // Row 0
        {
            ulong r = row_base;
            uint4 w0 = weights_u32x4[r * u4_per_row + u4_off + 0];
            uint4 w1 = weights_u32x4[r * u4_per_row + u4_off + 1];
            float s = float(scales[r * num_groups + grp]);
            float b = float(biases[r * num_groups + grp]);
            acc0 += dot_u32_q4_group8(w0, w1, s, b, xv);
        }
        if (row_base + 1u < params.out_rows) {
            ulong r = row_base + 1u;
            uint4 w0 = weights_u32x4[r * u4_per_row + u4_off + 0];
            uint4 w1 = weights_u32x4[r * u4_per_row + u4_off + 1];
            float s = float(scales[r * num_groups + grp]);
            float b = float(biases[r * num_groups + grp]);
            acc1 += dot_u32_q4_group8(w0, w1, s, b, xv);
        }
        if (row_base + 2u < params.out_rows) {
            ulong r = row_base + 2u;
            uint4 w0 = weights_u32x4[r * u4_per_row + u4_off + 0];
            uint4 w1 = weights_u32x4[r * u4_per_row + u4_off + 1];
            float s = float(scales[r * num_groups + grp]);
            float b = float(biases[r * num_groups + grp]);
            acc2 += dot_u32_q4_group8(w0, w1, s, b, xv);
        }
        if (row_base + 3u < params.out_rows) {
            ulong r = row_base + 3u;
            uint4 w0 = weights_u32x4[r * u4_per_row + u4_off + 0];
            uint4 w1 = weights_u32x4[r * u4_per_row + u4_off + 1];
            float s = float(scales[r * num_groups + grp]);
            float b = float(biases[r * num_groups + grp]);
            acc3 += dot_u32_q4_group8(w0, w1, s, b, xv);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        if (params.add_residual != 0u) {
            y[row_base + 0u] += acc0;
            if (row_base + 1u < params.out_rows) y[row_base + 1u] += acc1;
            if (row_base + 2u < params.out_rows) y[row_base + 2u] += acc2;
            if (row_base + 3u < params.out_rows) y[row_base + 3u] += acc3;
        } else {
            y[row_base + 0u] = acc0;
            if (row_base + 1u < params.out_rows) y[row_base + 1u] = acc1;
            if (row_base + 2u < params.out_rows) y[row_base + 2u] = acc2;
            if (row_base + 3u < params.out_rows) y[row_base + 3u] = acc3;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Fused QK-Norm + NeoX Half-Split RoPE + BF16 KV Cache Append
//    Dispatch: 36 threadgroups (0..31 = Q heads, 32..35 = K+V heads), 128 threads/TG.
//    Each thread handles 1 element of head_dim=128; RoPE pairs (tid, tid+64).
// ----------------------------------------------------------------------------
struct QkRopeKvParams {
    uint pos;
    uint layer_idx;
    uint max_seq_len;
    float rms_eps;
    float rope_theta;
};

kernel void q3_qk_norm_rope_kv_append(
    device float* q_buf [[buffer(0)]],         // [32 * 128]
    device float* k_buf [[buffer(1)]],         // [4 * 128]
    device const float* v_buf [[buffer(2)]],   // [4 * 128]
    device const bfloat* q_norm_w [[buffer(3)]], // [128]
    device const bfloat* k_norm_w [[buffer(4)]], // [128]
    device bfloat* k_cache [[buffer(5)]],      // [48, max_seq_len, 4, 128]
    device bfloat* v_cache [[buffer(6)]],      // [48, max_seq_len, 4, 128]
    constant QkRopeKvParams& params [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float head_tmp[128];
    threadgroup float tg_sums[4];

    bool is_q = (tgid < Q3_Q_HEADS);
    uint head_idx = is_q ? tgid : (tgid - Q3_Q_HEADS);
    device float* target = is_q ? (q_buf + head_idx * Q3_HEAD_DIM) : (k_buf + head_idx * Q3_HEAD_DIM);
    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;

    float val = target[tid];
    float sq = simd_sum(val * val);
    uint lane = tid & 31u;
    uint sid = tid >> 5;
    if (lane == 0u) tg_sums[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = tg_sums[0] + tg_sums[1] + tg_sums[2] + tg_sums[3];
    float inv_rms = rsqrt(total_sq / 128.0f + params.rms_eps);
    head_tmp[tid] = val * inv_rms * float(norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX half-split RoPE (traditional=False): pair (i, i + 64)
    uint half_dim = 64u;
    uint i = tid & 63u;
    float exponent = -2.0f * float(i) / 128.0f;
    float inv_freq = pow(params.rope_theta, exponent);
    float angle = float(params.pos) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    float x0 = head_tmp[i];
    float x1 = head_tmp[i + half_dim];
    float rotated = (tid < half_dim) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        target[tid] = rotated;
    } else {
        target[tid] = rotated;
        ulong kv_base = ((((ulong)params.layer_idx * (ulong)params.max_seq_len) + (ulong)params.pos)
                         * (ulong)Q3_KV_HEADS + (ulong)head_idx) * (ulong)Q3_HEAD_DIM;
        k_cache[kv_base + tid] = bfloat(rotated);
        v_cache[kv_base + tid] = bfloat(v_buf[head_idx * Q3_HEAD_DIM + tid]);
    }
}

// ----------------------------------------------------------------------------
// 5. GQA Decode Attention (Online Softmax FlashDecoding across 8 simdgroups)
//    32 Q heads, 4 KV heads (ratio=8), head_dim=128, strict 16-bit BF16 KV cache.
//    Dispatch: 32 threadgroups (1 per Q head), 256 threads/TG (8 simdgroups).
//    Each simdgroup owns strided sequence positions t = sid, sid+8, ...
//    Each lane in a simdgroup owns 4 elements of head_dim (32 * 4 = 128)!
// ----------------------------------------------------------------------------
struct AttnParams {
    uint seq_len;     // pos + 1
    uint layer_idx;
    uint max_seq_len;
    float scale;      // 1 / sqrt(128)
};

kernel void q3_gqa_decode_attn(
    device const float* q_buf [[buffer(0)]],   // [32, 128]
    device const bfloat* k_cache [[buffer(1)]], // [48, max_seq_len, 4, 128]
    device const bfloat* v_cache [[buffer(2)]], // [48, max_seq_len, 4, 128]
    device float* attn_out [[buffer(3)]],      // [32, 128]
    constant AttnParams& params [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;   // 0..7 (8 simdgroups split seq_len)
    uint lane = tid & 31u; // 0..31 (each lane holds 4 dims: lane*4 .. lane*4+3)
    uint kvh = qh / Q3_GQA_RATIO;

    // Load query head into registers (4 floats per lane)
    uint q_off = qh * Q3_HEAD_DIM + lane * 4u;
    float4 q4 = float4(q_buf[q_off + 0], q_buf[q_off + 1], q_buf[q_off + 2], q_buf[q_off + 3]) * params.scale;

    ulong layer_kv_base = (ulong)params.layer_idx * (ulong)params.max_seq_len * (ulong)(Q3_KV_HEADS * Q3_HEAD_DIM);
    ulong head_kv_offset = (ulong)kvh * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u);
    ulong tok_stride = (ulong)(Q3_KV_HEADS * Q3_HEAD_DIM);

    float m_local = -INFINITY;
    float l_local = 0.0f;
    float4 o_local = float4(0.0f);

    for (uint t = sid; t < params.seq_len; t += 8u) {
        ulong kv_idx = layer_kv_base + (ulong)t * tok_stride + head_kv_offset;
        float4 k4 = float4(float(k_cache[kv_idx + 0]), float(k_cache[kv_idx + 1]),
                           float(k_cache[kv_idx + 2]), float(k_cache[kv_idx + 3]));
        float score = simd_sum(dot(q4, k4));

        float m_new = max(m_local, score);
        float alpha = (m_local == -INFINITY) ? 0.0f : exp(m_local - m_new);
        float p = exp(score - m_new);

        float4 v4 = float4(float(v_cache[kv_idx + 0]), float(v_cache[kv_idx + 1]),
                           float(v_cache[kv_idx + 2]), float(v_cache[kv_idx + 3]));

        o_local = o_local * alpha + v4 * p;
        l_local = l_local * alpha + p;
        m_local = m_new;
    }

    // Merge the 8 simdgroups via threadgroup memory (exact online softmax merge)
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float sg_o[8][128];

    if (lane == 0u) {
        sg_m[sid] = m_local;
        sg_l[sid] = l_local;
    }
    sg_o[sid][lane * 4u + 0u] = o_local.x;
    sg_o[sid][lane * 4u + 1u] = o_local.y;
    sg_o[sid][lane * 4u + 2u] = o_local.z;
    sg_o[sid][lane * 4u + 3u] = o_local.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float m_global = -INFINITY;
        for (uint s = 0; s < 8u; ++s) {
            m_global = max(m_global, sg_m[s]);
        }
        float l_global = 0.0f;
        float o_global = 0.0f;
        for (uint s = 0; s < 8u; ++s) {
            if (sg_l[s] > 0.0f) {
                float w = exp(sg_m[s] - m_global);
                l_global += sg_l[s] * w;
                o_global += sg_o[s][tid] * w;
            }
        }
        attn_out[qh * Q3_HEAD_DIM + tid] = o_global / l_global;
    }
}

// ----------------------------------------------------------------------------
// 6. Fused 8-bit MLX Router GEMV + FP32 Softmax + Top-8 Selection + Renorm
//    gate.weight: [128, 512] U32 (4x uint8 per u32, LSB-first), scales/biases [128, 32] BF16
//    Dispatch: 1 threadgroup of 128 threads (1 thread per expert? No: 4 simdgroups = 128 threads,
//    each simdgroup handles 32 experts sequentially with 1 lane = 1 group of 64 = 16 u32 words!).
// ----------------------------------------------------------------------------
kernel void q3_moe_router_q8_topk8(
    device const uint4* gate_w_u32x4 [[buffer(0)]], // [128, 128] uint4 (512 u32 / 4 = 128 uint4/row)
    device const bfloat* gate_scales [[buffer(1)]], // [128, 32]
    device const bfloat* gate_biases [[buffer(2)]], // [128, 32]
    device const float* h_norm [[buffer(3)]],       // [2048]
    device uint* topk_ids [[buffer(4)]],            // [8]
    device float* topk_weights [[buffer(5)]],       // [8]
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u; // 0..31 -> group `lane` (64 weights = 16 u32s = 4 uint4s!)

    // Cache this lane's 64 elements of h_norm in registers!
    float xv[64];
    device const float4* x4 = (device const float4*)(h_norm + (lane << 6));
    for (uint j = 0; j < 16u; ++j) {
        float4 v = x4[j];
        xv[j * 4 + 0] = v.x;
        xv[j * 4 + 1] = v.y;
        xv[j * 4 + 2] = v.z;
        xv[j * 4 + 3] = v.w;
    }
    float sx_total = 0.0f;
    for (uint j = 0; j < 64u; ++j) sx_total += xv[j];

    threadgroup float logits[128];

    // Each of the 4 simdgroups evaluates 32 experts (4 * 32 = 128)
    for (uint e_off = 0; e_off < 32u; ++e_off) {
        uint e = sid * 32u + e_off;
        ulong row_u4 = (ulong)e * 128ul + (ulong)(lane << 2); // 4 uint4s per group
        float s = float(gate_scales[e * 32u + lane]);
        float b = float(gate_biases[e * 32u + lane]);

        float qx = 0.0f;
        for (uint c = 0; c < 4u; ++c) {
            uint4 w = gate_w_u32x4[row_u4 + c];
            uint words[4] = { w.x, w.y, w.z, w.w };
            uint base_c = c << 4; // * 16 floats per uint4
            for (uint k = 0; k < 4u; ++k) {
                uint p = words[k];
                uint idx = base_c + (k << 2);
                float4 q = float4(float((p >>  0) & 0xFFu), float((p >>  8) & 0xFFu),
                                  float((p >> 16) & 0xFFu), float((p >> 24) & 0xFFu));
                float4 xq = float4(xv[idx + 0], xv[idx + 1], xv[idx + 2], xv[idx + 3]);
                qx += dot(q, xq);
            }
        }
        float val = fma(s, qx, b * sx_total);
        float sum = simd_sum(val);
        if (lane == 0u) {
            logits[e] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single thread performs exact FP32 softmax + top-8 selection + renorm (128 items -> <1 us)
    if (tid == 0u) {
        float max_v = -INFINITY;
        for (uint e = 0; e < Q3_NUM_EXPERTS; ++e) {
            max_v = max(max_v, logits[e]);
        }
        float exp_sum = 0.0f;
        for (uint e = 0; e < Q3_NUM_EXPERTS; ++e) {
            float ex = exp(logits[e] - max_v);
            logits[e] = ex;
            exp_sum += ex;
        }
        float inv_sum = 1.0f / exp_sum;
        for (uint e = 0; e < Q3_NUM_EXPERTS; ++e) {
            logits[e] *= inv_sum;
        }

        // Exact Top-8 selection (descending probability)
        uint sel_id[8];
        float sel_p[8];
        float topk_sum = 0.0f;
        for (uint k = 0; k < Q3_TOP_K; ++k) {
            uint best_e = 0u;
            float best_p = -1.0f;
            for (uint e = 0; e < Q3_NUM_EXPERTS; ++e) {
                if (logits[e] > best_p) {
                    best_p = logits[e];
                    best_e = e;
                }
            }
            sel_id[k] = best_e;
            sel_p[k] = best_p;
            topk_sum += best_p;
            logits[best_e] = -2.0f; // mask out
        }

        // norm_topk_prob = true
        float inv_topk = 1.0f / topk_sum;
        for (uint k = 0; k < Q3_TOP_K; ++k) {
            topk_ids[k] = sel_id[k];
            topk_weights[k] = sel_p[k] * inv_topk;
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Fused MoE SwitchGLU Gate + Up + SiLU (4-bit, hidden=2048 -> inter=768)
//    Reads topk_ids[slot] on GPU!
//    Dispatch: grid = (768 / 8 = 96, 8 experts, 1), threadsPerThreadgroup = 128 (4 simdgroups, 2 rows/sg).
// ----------------------------------------------------------------------------
kernel void q3_moe_gate_up_swiglu_q4(
    device const uint4* gate_w_u32x4 [[buffer(0)]],   // [128, 768, 64] uint4
    device const bfloat* gate_scales [[buffer(1)]],   // [128, 768, 32]
    device const bfloat* gate_biases [[buffer(2)]],   // [128, 768, 32]
    device const uint4* up_w_u32x4 [[buffer(3)]],     // [128, 768, 64] uint4
    device const bfloat* up_scales [[buffer(4)]],     // [128, 768, 32]
    device const bfloat* up_biases [[buffer(5)]],     // [128, 768, 32]
    device const float* h_norm [[buffer(6)]],         // [2048]
    device const uint* topk_ids [[buffer(7)]],        // [8]
    device float* moe_act [[buffer(8)]],              // [8, 768]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u; // group = lane (0..31)
    uint slot = tgid.y;
    uint row_base = (tgid.x * 4u + sid) * 2u;
    if (row_base >= Q3_MOE_INTER) return;

    uint expert = topk_ids[slot];
    ulong expert_row_offset = (ulong)expert * (ulong)Q3_MOE_INTER;

    // Load lane's 64 floats of h_norm into registers once for both gate & up across 2 rows!
    float xv[64];
    device const float4* x4 = (device const float4*)(h_norm + (lane << 6));
    for (uint j = 0; j < 16u; ++j) {
        float4 v = x4[j];
        xv[j * 4 + 0] = v.x;
        xv[j * 4 + 1] = v.y;
        xv[j * 4 + 2] = v.z;
        xv[j * 4 + 3] = v.w;
    }

    uint u4_off = lane << 1;

    for (uint dr = 0; dr < 2u; ++dr) {
        uint row = row_base + dr;
        ulong r = expert_row_offset + (ulong)row;
        ulong w_base = r * 64ul + (ulong)u4_off;
        ulong sb_idx = r * 32ul + (ulong)lane;

        float g_part = dot_u32_q4_group8(
            gate_w_u32x4[w_base + 0], gate_w_u32x4[w_base + 1],
            float(gate_scales[sb_idx]), float(gate_biases[sb_idx]), xv);
        float u_part = dot_u32_q4_group8(
            up_w_u32x4[w_base + 0], up_w_u32x4[w_base + 1],
            float(up_scales[sb_idx]), float(up_biases[sb_idx]), xv);

        float g = simd_sum(g_part);
        float u = simd_sum(u_part);
        if (lane == 0u) {
            float silu_g = g / (1.0f + exp(-g));
            moe_act[slot * Q3_MOE_INTER + row] = silu_g * u;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Fused MoE Down Projection + Weighted Sum across Top-8 Experts + Residual Add
//    down_proj: [128, 2048, 96] U32 = [128, 2048, 24] uint4, scales/biases [128, 2048, 12] BF16.
//    in_cols = 768 = 12 groups of 64.
//    1 simdgroup (32 lanes) computes 1 output row across all 8 experts:
//      Only lanes 0..11 do group work? Better: lanes 0..23 each handle 1 uint4 (32 weights = half a group)!
//      Wait: 24 lanes -> 75% SIMD util. Even cleaner: 1 simdgroup processes 4 rows or we split
//      (8 experts * 12 groups = 96 groups) across 32 lanes -> EXACTLY 3 GROUPS PER LANE!!
//    OH!! 8 experts * 12 groups = 96 groups = 32 lanes * 3 groups/lane -> 100% SIMD UTILIZATION!!
//    Dispatch: grid = (2048 / 4 = 512), threadsPerThreadgroup = 128 (4 simdgroups, 1 row/sg).
// ----------------------------------------------------------------------------
kernel void q3_moe_down_weighted_add_q4(
    device const uint4* down_w_u32x4 [[buffer(0)]],  // [128, 2048, 24] uint4
    device const bfloat* down_scales [[buffer(1)]],  // [128, 2048, 12]
    device const bfloat* down_biases [[buffer(2)]],  // [128, 2048, 12]
    device const float* moe_act [[buffer(3)]],       // [8, 768]
    device const uint* topk_ids [[buffer(4)]],       // [8]
    device const float* topk_weights [[buffer(5)]],  // [8]
    device float* h [[buffer(6)]],                   // [2048] (in-place residual add)
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid * 4u + sid;
    if (row >= Q3_HIDDEN) return;

    float acc = 0.0f;
    // 96 total (slot, group) pairs = 3 iterations * 32 lanes -> 100% lane occupancy!
    for (uint iter = 0; iter < 3u; ++iter) {
        uint pair_idx = iter * 32u + lane; // 0..95
        uint slot = pair_idx / 12u;        // 0..7
        uint grp = pair_idx - slot * 12u;  // 0..11

        uint expert = topk_ids[slot];
        float w_expert = topk_weights[slot];

        ulong r = (ulong)expert * (ulong)Q3_HIDDEN + (ulong)row;
        ulong w_base = r * 24ul + (ulong)(grp << 1);
        ulong sb_idx = r * 12ul + (ulong)grp;

        uint4 w0 = down_w_u32x4[w_base + 0];
        uint4 w1 = down_w_u32x4[w_base + 1];
        float s = float(down_scales[sb_idx]);
        float b = float(down_biases[sb_idx]);

        float xv[64];
        device const float4* x4 = (device const float4*)(moe_act + slot * Q3_MOE_INTER + (grp << 6));
        for (uint j = 0; j < 16u; ++j) {
            float4 v = x4[j];
            xv[j * 4 + 0] = v.x;
            xv[j * 4 + 1] = v.y;
            xv[j * 4 + 2] = v.z;
            xv[j * 4 + 3] = v.w;
        }

        acc = fma(w_expert, dot_u32_q4_group8(w0, w1, s, b, xv), acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        h[row] += total;
    }
}

// ----------------------------------------------------------------------------
// 9. Greedy Argmax over Vocab (151,936 logits) in 1 threadgroup of 256 threads
// ----------------------------------------------------------------------------
kernel void q3_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_token_id [[buffer(1)]],
    constant uint& vocab_size [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < vocab_size; i += tg_size) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    tg_val[tid] = best_v;
    tg_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (tg_val[tid + stride] > tg_val[tid]) {
                tg_val[tid] = tg_val[tid + stride];
                tg_idx[tid] = tg_idx[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_token_id[0] = tg_idx[0];
    }
}

// ----------------------------------------------------------------------------
// 10. Debug / Parity checkpoint copy: copies h[2048] -> trace_buf[slot * 2048]
// ----------------------------------------------------------------------------
kernel void q3_copy_trace_slot(
    device const float* h [[buffer(0)]],
    device float* trace_buf [[buffer(1)]],
    constant uint& slot [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint base = slot * Q3_HIDDEN;
    for (uint i = tid; i < Q3_HIDDEN; i += 256u) {
        trace_buf[base + i] = h[i];
    }
}
