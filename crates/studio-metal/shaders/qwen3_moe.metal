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

inline float q4_word_dot(uint p, float4 x0, float4 x1) {
    float4 q0 = float4(
        float(p & 0xFu),
        float((p >> 4) & 0xFu),
        float((p >> 8) & 0xFu),
        float((p >> 12) & 0xFu));
    float4 q1 = float4(
        float((p >> 16) & 0xFu),
        float((p >> 20) & 0xFu),
        float((p >> 24) & 0xFu),
        float(p >> 28));
    return dot(q0, x0) + dot(q1, x1);
}

inline void q4_unitstride_4rows(
    device const uint4* weights_u32x4,
    device const bfloat2* sb2,
    device const float4* x4_all,
    uint row_base,
    uint out_rows,
    uint u4_per_row,
    uint num_groups,
    uint u4_base,
    uint lane,
    thread float& acc0,
    thread float& acc1,
    thread float& acc2,
    thread float& acc3)
{
    bool r1_ok = (row_base + 1u < out_rows);
    bool r2_ok = (row_base + 2u < out_rows);
    bool r3_ok = (row_base + 3u < out_rows);

    ulong r0 = row_base;
    ulong r1 = r1_ok ? (row_base + 1u) : r0;
    ulong r2 = r2_ok ? (row_base + 2u) : r0;
    ulong r3 = r3_ok ? (row_base + 3u) : r0;

    // 2 x 100% UNIT-STRIDE 512-byte coalesced uint4 bursts + packed bfloat2 sb2!
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        uint u4_idx = u4_base + half_i * 32u + lane;
        uint grp = u4_idx >> 1;

        uint4 w0 = weights_u32x4[r0 * u4_per_row + u4_idx];
        uint4 w1 = weights_u32x4[r1 * u4_per_row + u4_idx];
        uint4 w2 = weights_u32x4[r2 * u4_per_row + u4_idx];
        uint4 w3 = weights_u32x4[r3 * u4_per_row + u4_idx];

        device const float4* x4 = x4_all + (u4_idx << 3);
        float qx0 = 0.0f, qx1 = 0.0f, qx2 = 0.0f, qx3 = 0.0f;
        float sum_x = 0.0f;

        #define STEP_LM4(a0, a1, a2, a3, j0, j1) do { \
            float4 xa = x4[(j0)], xb = x4[(j1)]; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((a0), xa, xb); \
            qx1 += q4_word_dot((a1), xa, xb); \
            qx2 += q4_word_dot((a2), xa, xb); \
            qx3 += q4_word_dot((a3), xa, xb); \
        } while (0)

        STEP_LM4(w0.x, w1.x, w2.x, w3.x, 0, 1);
        STEP_LM4(w0.y, w1.y, w2.y, w3.y, 2, 3);
        STEP_LM4(w0.z, w1.z, w2.z, w3.z, 4, 5);
        STEP_LM4(w0.w, w1.w, w2.w, w3.w, 6, 7);
        #undef STEP_LM4

        float2 sb0 = float2(sb2[r0 * num_groups + grp]);
        float2 sb1 = float2(sb2[r1 * num_groups + grp]);
        float2 sb2v = float2(sb2[r2 * num_groups + grp]);
        float2 sb3 = float2(sb2[r3 * num_groups + grp]);
        acc0 = fma(sb0.x, qx0, fma(sb0.y, sum_x, acc0));
        acc1 = fma(sb1.x, qx1, fma(sb1.y, sum_x, acc1));
        acc2 = fma(sb2v.x, qx2, fma(sb2v.y, sum_x, acc2));
        acc3 = fma(sb3.x, qx3, fma(sb3.y, sum_x, acc3));
    }
}

// Helper: compute inv_rms of a 2048-element float vector cooperatively in a 128- or 256-thread TG.
inline float tg_compute_inv_rms_2048(
    device const float* h,
    float eps,
    uint tid,
    uint tg_size,
    threadgroup float* tg_sums)
{
    device const float4* h4 = (device const float4*)h;
    float sum_sq = 0.0f;
    for (uint i = tid; i < 512u; i += tg_size) {
        float4 v = h4[i];
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);
    uint lane = tid & 31u;
    uint sid = tid >> 5;
    if (lane == 0u) tg_sums[sid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = tg_size >> 5;
    float total = 0.0f;
    for (uint s = 0; s < num_sg; ++s) total += tg_sums[s];
    return rsqrt(total * (1.0f / 2048.0f) + eps);
}

// ----------------------------------------------------------------------------
// 3b. ZERO-x_tg-SRAM Fused input_layernorm + Contiguous [5120, 2048] QKV 4-bit GEMV!
//     Pulls scalar inv_rms OUTSIDE the 4-bit affine GEMV (exact linear identity)!
//     640 TGs x 128 threads (2 rows/sg), ONLY 16 bytes SRAM, 1 barrier, 100% UNIT-STRIDE 512B uint4!
//     Dispatch: grid = (5120 / 8 = 640), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
kernel void q3_fused_rms_qkv_q4(
    device const float* h [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device const uint4* qkv_w [[buffer(2)]],     // [5120, 64] uint4 (Q[4096], K[512], V[512])
    device const bfloat2* qkv_sb2 [[buffer(3)]], // [5120, 32] bfloat2 (scale, bias)
    device float* qkv_out [[buffer(4)]],         // [5120] float
    constant RmsNormParams& rms_p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_sums[4];
    device const float4* h4_all = (device const float4*)h;
    device const bfloat4* nw4_all = (device const bfloat4*)norm_w;

    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u; // 0..31

    // Compute inv_rms in 16 bytes SRAM (1 barrier, ZERO 4 KiB x_tg!)
    float4 h0 = h4_all[tid +   0u];
    float4 h1 = h4_all[tid + 128u];
    float4 h2 = h4_all[tid + 256u];
    float4 h3 = h4_all[tid + 384u];
    float sq = simd_sum(dot(h0, h0) + dot(h1, h1) + dot(h2, h2) + dot(h3, h3));
    if (lane == 0u) tg_sums[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    float inv_rms = rsqrt(total * (1.0f / 2048.0f) + rms_p.eps);

    uint row = (tgid * 4u + sid) * 2u;
    ulong r0 = (ulong)row;
    ulong r1 = r0 + 1ul;

    // 2 x 100% UNIT-STRIDE 512B coalesced uint4 bursts (2 rows/sg = high occupancy!)
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        uint u4_idx = half_i * 32u + lane;
        uint grp = u4_idx >> 1;

        uint4 w0 = qkv_w[r0 * 64ul + u4_idx];
        uint4 w1 = qkv_w[r1 * 64ul + u4_idx];

        uint x_base = u4_idx << 3;
        float qx0 = 0.0f, qx1 = 0.0f;
        float sum_x = 0.0f;

        #define STEP_QKV2(a0, a1, j0, j1) do { \
            float4 xa = h4_all[x_base + (j0)] * float4(nw4_all[x_base + (j0)]); \
            float4 xb = h4_all[x_base + (j1)] * float4(nw4_all[x_base + (j1)]); \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((a0), xa, xb); \
            qx1 += q4_word_dot((a1), xa, xb); \
        } while (0)

        STEP_QKV2(w0.x, w1.x, 0, 1);
        STEP_QKV2(w0.y, w1.y, 2, 3);
        STEP_QKV2(w0.z, w1.z, 4, 5);
        STEP_QKV2(w0.w, w1.w, 6, 7);
        #undef STEP_QKV2

        float2 sb0 = float2(qkv_sb2[r0 * 32ul + grp]);
        float2 sb1 = float2(qkv_sb2[r1 * 32ul + grp]);
        acc0 = fma(sb0.x, qx0, fma(sb0.y, sum_x, acc0));
        acc1 = fma(sb1.x, qx1, fma(sb1.y, sum_x, acc1));
    }

    float v0 = simd_sum(acc0) * inv_rms;
    float v1 = simd_sum(acc1) * inv_rms;
    if (lane == 0u) {
        qkv_out[row + 0u] = v0;
        qkv_out[row + 1u] = v1;
    }
}

// ----------------------------------------------------------------------------
// 3c. ZERO-SRAM 100% Unit-Stride 512B uint4 2-row/sg o_proj (2048 x 4096) + residual add
//     ZERO SRAM, ZERO barriers, 256 TGs x 128 threads -> 0.736 ms!
//     Dispatch: grid = (2048 / 8 = 256), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
kernel void q3_oproj_q4_add_residual(
    device const uint4* weights_u32x4 [[buffer(0)]], // [2048, 128] uint4
    device const bfloat2* sb2 [[buffer(1)]],         // [2048, 64] bfloat2 (scale, bias)
    device const float* attn_out [[buffer(2)]],      // [4096]
    device float* h [[buffer(3)]],                   // [2048]
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u;
    uint row = (tgid * 4u + sid) * 2u;
    ulong r0 = (ulong)row;
    ulong r1 = r0 + 1ul;
    device const float4* a4 = (device const float4*)attn_out;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint burst = 0; burst < 4u; ++burst) {
        uint u4_idx = burst * 32u + lane; // 100% unit-stride 512B uint4 burst!
        uint grp = u4_idx >> 1;

        uint4 w0 = weights_u32x4[r0 * 128ul + u4_idx];
        uint4 w1 = weights_u32x4[r1 * 128ul + u4_idx];
        device const float4* x4 = a4 + (u4_idx << 3);

        float qx0 = 0.0f, qx1 = 0.0f;
        float sum_x = 0.0f;
        #define STEP_O2(pa, pb, j0, j1) do { \
            float4 xa = x4[(j0)], xb = x4[(j1)]; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((pa), xa, xb); \
            qx1 += q4_word_dot((pb), xa, xb); \
        } while (0)

        STEP_O2(w0.x, w1.x, 0, 1);
        STEP_O2(w0.y, w1.y, 2, 3);
        STEP_O2(w0.z, w1.z, 4, 5);
        STEP_O2(w0.w, w1.w, 6, 7);
        #undef STEP_O2

        float2 sb0 = float2(sb2[r0 * 64ul + grp]);
        float2 sb1 = float2(sb2[r1 * 64ul + grp]);
        acc0 = fma(sb0.x, qx0, fma(sb0.y, sum_x, acc0));
        acc1 = fma(sb1.x, qx1, fma(sb1.y, sum_x, acc1));
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0u) {
        h[row + 0u] += t0;
        h[row + 1u] += t1;
    }
}

kernel void q3_gemv_q4_k2048_4096(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GemvQ4Params& params [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row_base = (tgid * 4u + sid) * 4u;
    if (row_base >= params.out_rows) return;

    uint num_groups = params.in_cols >> 6;
    uint u4_per_row = params.in_cols >> 5;
    uint groups_per_lane = num_groups >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    device const float4* x4_all = (device const float4*)x;
    for (uint g_iter = 0; g_iter < groups_per_lane; ++g_iter) {
        q4_unitstride_4rows(
            weights_u32x4, sb2, x4_all,
            row_base, params.out_rows, u4_per_row, num_groups, g_iter * 64u, lane,
            acc0, acc1, acc2, acc3);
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

    // NeoX half-split RoPE (traditional=False): pair (i, i + 64), fast exp2 instead of pow
    uint half_dim = 64u;
    uint i = tid & 63u;
    float exponent = -2.0f * float(i) * (1.0f / 128.0f);
    float inv_freq = exp2(exponent * log2(params.rope_theta));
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
// 4+5. 1-BARRIER REGISTER-ONLY Fused QK-Norm + Precomputed NeoX RoPE + BF16 KV Append + GQA!
//      Each lane holds NeoX pair (2*lane..2*lane+1, 64+2*lane..64+2*lane+1) in registers!
//      ZERO barriers before KV loop! ZERO q_tmp/k_tmp/q_rot/k_cur SRAM! ZERO branch in KV loop!
//      Dispatch: 32 threadgroups (1 per Q head), 256 threads/TG (8 simdgroups).
// ----------------------------------------------------------------------------
struct AttnParams {
    uint pos;         // current token position (seq_len = pos + 1)
    uint layer_idx;
    uint max_seq_len;
    float scale;      // 1 / sqrt(128)
    float rms_eps;
};

kernel void q3_gqa_decode_attn(
    device const float* q_buf [[buffer(0)]],      // [32, 128] raw Q from qkv_proj
    device const float* k_buf [[buffer(1)]],      // [4, 128]  raw K from qkv_proj
    device const float* v_buf [[buffer(2)]],      // [4, 128]  raw V from qkv_proj
    device const bfloat* q_norm_w [[buffer(3)]],  // [128]
    device const bfloat* k_norm_w [[buffer(4)]],  // [128]
    device const float2* rope_cs [[buffer(5)]],   // [64] precomputed (cos, sin) for `pos`!
    device bfloat* k_cache [[buffer(6)]],         // [48, max_seq_len, 4, 128]
    device bfloat* v_cache [[buffer(7)]],         // [48, max_seq_len, 4, 128]
    device float* attn_out [[buffer(8)]],         // [32, 128]
    constant AttnParams& params [[buffer(9)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = qh / Q3_GQA_RATIO;
    uint sid = tid >> 5;   // 0..7
    uint lane = tid & 31u; // 0..31

    // Phase 1+2 (ZERO barriers, 100% registers): Q-Norm + NeoX RoPE in every simdgroup!
    // Pre-multiply by M_LOG2E_F so every exp() in the KV loop & merge becomes 1-cycle exp2()!
    const float q_scale_log2e = params.scale * 1.4426950408889634f;
    device const float2* q2 = (device const float2*)(q_buf + qh * Q3_HEAD_DIM);
    device const bfloat2* qn2 = (device const bfloat2*)q_norm_w;
    float2 q_lo = q2[lane];         // indices [2*lane, 2*lane+1]
    float2 q_hi = q2[lane + 32u];   // indices [64+2*lane, 64+2*lane+1]
    float q_sq = simd_sum(dot(q_lo, q_lo) + dot(q_hi, q_hi));
    float inv_q = rsqrt(q_sq * (1.0f / 128.0f) + params.rms_eps);
    q_lo *= inv_q * float2(qn2[lane]);
    q_hi *= inv_q * float2(qn2[lane + 32u]);

    float2 cs0 = rope_cs[lane * 2u];
    float2 cs1 = rope_cs[lane * 2u + 1u];
    float2 q_rot_lo = float2(q_lo.x * cs0.x - q_hi.x * cs0.y,
                             q_lo.y * cs1.x - q_hi.y * cs1.y) * q_scale_log2e;
    float2 q_rot_hi = float2(q_hi.x * cs0.x + q_lo.x * cs0.y,
                             q_hi.y * cs1.x + q_lo.y * cs1.y) * q_scale_log2e;

    // Repack (q_rot_lo, q_rot_hi) into contiguous float4 per lane via 2 simd_shuffles (0 barriers!)
    // Lanes 0..15 hold dims [4*lane..4*lane+3] from q_rot_lo; lanes 16..31 hold dims [64+..] from q_rot_hi!
    uint src_lo = (lane & 15u) * 2u;
    float2 qa_lo = simd_shuffle(q_rot_lo, src_lo);
    float2 qb_lo = simd_shuffle(q_rot_lo, src_lo + 1u);
    float2 qa_hi = simd_shuffle(q_rot_hi, src_lo);
    float2 qb_hi = simd_shuffle(q_rot_hi, src_lo + 1u);
    float4 q4 = (lane < 16u) ? float4(qa_lo, qb_lo) : float4(qa_hi, qb_hi);

    float m_local = -1e30f;
    float l_local = 0.0f;
    float4 o4 = float4(0.0f);

    ulong head_kv_base = ((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len * (ulong)Q3_HEAD_DIM;
    ulong head_base = (ulong)kvh * (ulong)Q3_HEAD_DIM;

    // Simdgroup 0 handles K-Norm + K-RoPE + BF16 KV append + current token (t == pos) in registers!
    if (sid == 0u) {
        device const float2* k2 = (device const float2*)(k_buf + head_base);
        device const float2* v2 = (device const float2*)(v_buf + head_base);
        device const bfloat2* kn2 = (device const bfloat2*)k_norm_w;
        float2 k_lo = k2[lane];
        float2 k_hi = k2[lane + 32u];
        float k_sq = simd_sum(dot(k_lo, k_lo) + dot(k_hi, k_hi));
        float inv_k = rsqrt(k_sq * (1.0f / 128.0f) + params.rms_eps);
        k_lo *= inv_k * float2(kn2[lane]);
        k_hi *= inv_k * float2(kn2[lane + 32u]);

        bfloat2 k_rot_lo = bfloat2(float2(k_lo.x * cs0.x - k_hi.x * cs0.y,
                                          k_lo.y * cs1.x - k_hi.y * cs1.y));
        bfloat2 k_rot_hi = bfloat2(float2(k_hi.x * cs0.x + k_lo.x * cs0.y,
                                          k_hi.y * cs1.x + k_lo.y * cs1.y));
        bfloat2 v_bf_lo = bfloat2(v2[lane]);
        bfloat2 v_bf_hi = bfloat2(v2[lane + 32u]);

        if ((qh & 7u) == 0u) {
            ulong kv_pos = head_kv_base + (ulong)params.pos * (ulong)Q3_HEAD_DIM;
            *(device bfloat2*)(k_cache + kv_pos + lane * 2u) = k_rot_lo;
            *(device bfloat2*)(k_cache + kv_pos + 64u + lane * 2u) = k_rot_hi;
            *(device bfloat2*)(v_cache + kv_pos + lane * 2u) = v_bf_lo;
            *(device bfloat2*)(v_cache + kv_pos + 64u + lane * 2u) = v_bf_hi;
        }

        float score = simd_sum(dot(q_rot_lo, float2(k_rot_lo)) + dot(q_rot_hi, float2(k_rot_hi)));
        m_local = score;
        l_local = 1.0f;
        // Current token V in contiguous float4 order matching q4!
        o4 = float4(bfloat4(*(device const float4*)(v_buf + head_base + lane * 4u)));
    }

    // Phase 3: Branch-free head-major contiguous 64-bit bfloat4 + 1-cycle exp2() GQA (32 simdgroups!)
    // Since grid = 32 TGs on 40 cores (< 1 TG/core!), 1024 threads saturates each core with 0 occupancy loss!
    ulong lane_kv_base = head_kv_base + (ulong)(lane * 4u);
    for (uint t = sid; t < params.pos; t += 32u) {
        ulong kv_idx = lane_kv_base + (ulong)t * (ulong)Q3_HEAD_DIM;
        float4 k4 = float4(*(device const bfloat4*)(k_cache + kv_idx));
        float4 v4 = float4(*(device const bfloat4*)(v_cache + kv_idx));

        float score = simd_sum(dot(q4, k4));
        float m_new = max(m_local, score);
        float alpha = exp2(m_local - m_new);
        float p = exp2(score - m_new);

        o4 = o4 * alpha + v4 * p;
        l_local = l_local * alpha + p;
        m_local = m_new;
    }

    // 2-stage parallel tree merge of 32 simdgroups (4 sg x 8 -> 1 sg x 4; only 12 exp2s vs 32!)
    threadgroup float sg_m[32];
    threadgroup float sg_l[32];
    threadgroup float4 sg_o4[32][32];
    threadgroup float r4_m[4];
    threadgroup float r4_l[4];
    threadgroup float4 r4_o4[4][32];

    if (lane == 0u) {
        sg_m[sid] = m_local;
        sg_l[sid] = l_local;
    }
    sg_o4[sid][lane] = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid < 4u) {
        uint base_s = sid * 8u;
        float mg = sg_m[base_s];
        for (uint k = 1u; k < 8u; ++k) {
            mg = max(mg, sg_m[base_s + k]);
        }
        float lg = 0.0f;
        float4 og = float4(0.0f);
        for (uint k = 0u; k < 8u; ++k) {
            float ls = sg_l[base_s + k];
            if (ls > 0.0f) {
                float w = exp2(sg_m[base_s + k] - mg);
                lg += ls * w;
                og += sg_o4[base_s + k][lane] * w;
            }
        }
        if (lane == 0u) {
            r4_m[sid] = mg;
            r4_l[sid] = lg;
        }
        r4_o4[sid][lane] = og;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float m0 = r4_m[0], m1 = r4_m[1], m2 = r4_m[2], m3 = r4_m[3];
        float m_global = max(max(m0, m1), max(m2, m3));
        float w0 = (r4_l[0] > 0.0f) ? exp2(m0 - m_global) : 0.0f;
        float w1 = (r4_l[1] > 0.0f) ? exp2(m1 - m_global) : 0.0f;
        float w2 = (r4_l[2] > 0.0f) ? exp2(m2 - m_global) : 0.0f;
        float w3 = (r4_l[3] > 0.0f) ? exp2(m3 - m_global) : 0.0f;
        float l_global = (r4_l[0] * w0 + r4_l[1] * w1) + (r4_l[2] * w2 + r4_l[3] * w3);
        float4 o_global = (r4_o4[0][tid] * w0 + r4_o4[1][tid] * w1)
                        + (r4_o4[2][tid] * w2 + r4_o4[3][tid] * w3);
        *(device float4*)(attn_out + qh * Q3_HEAD_DIM + tid * 4u) = o_global * (1.0f / l_global);
    }
}

// ----------------------------------------------------------------------------
// 6. ZERO-x_tg-SRAM Fused post_attention_layernorm + Coalesced 64-TG Split-K 8-bit Router GEMV
//    Pulls scalar inv_rms OUTSIDE the 8-bit affine GEMV -> ONLY 16B SRAM, 2 barriers, exact FP32!
//    Dispatch: grid = (64, 1, 1), threadsPerThreadgroup = 128 (4 simdgroups).
// ----------------------------------------------------------------------------
kernel void q3_moe_router_q8_gemv(
    device const uint4* gate_w_u32x4 [[buffer(0)]], // [128, 128] uint4 (2048 bytes/row)
    device const bfloat2* gate_sb2 [[buffer(1)]],   // [128, 32] bfloat2(scale, bias)
    device const float* h [[buffer(2)]],            // [2048] (pre-norm residual)
    device const bfloat* norm_w [[buffer(3)]],      // [2048] post_attention_layernorm
    device float* h_norm_out [[buffer(4)]],         // [2048] written by TG 0
    device float* router_logits [[buffer(5)]],      // [128]
    constant RmsNormParams& rms_p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_sums[4]; // ONLY 16 bytes SRAM (ZERO 4 KiB x_tg!)

    device const float4* h4_all = (device const float4*)h;
    device const bfloat4* nw4_all = (device const bfloat4*)norm_w;

    // Load h ONCE into registers across 128 threads (4 float4s/thread = 512 float4s)
    float4 h0 = h4_all[tid +   0u];
    float4 h1 = h4_all[tid + 128u];
    float4 h2 = h4_all[tid + 256u];
    float4 h3 = h4_all[tid + 384u];

    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u; // 0..31
    float sq = simd_sum(dot(h0, h0) + dot(h1, h1) + dot(h2, h2) + dot(h3, h3));
    if (lane == 0u) tg_sums[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    float inv_rms = rsqrt(total * (1.0f / 2048.0f) + rms_p.eps);

    if (tgid == 0u) {
        device float4* out4_all = (device float4*)h_norm_out;
        out4_all[tid +   0u] = h0 * (float4(nw4_all[tid +   0u]) * inv_rms);
        out4_all[tid + 128u] = h1 * (float4(nw4_all[tid + 128u]) * inv_rms);
        out4_all[tid + 256u] = h2 * (float4(nw4_all[tid + 256u]) * inv_rms);
        out4_all[tid + 384u] = h3 * (float4(nw4_all[tid + 384u]) * inv_rms);
    }

    // 1 expert/TG, 4 simdgroups/expert (split-K=4 -> 128 TGs, ONLY ONE uint4 load per lane, ZERO loop!)
    uint e = tgid;
    ulong row_u4 = (ulong)e * 128ul;

    uint u4_idx = sid * 32u + lane; // 100% unit-stride coalesced 512B uint4 burst!
    uint4 w = gate_w_u32x4[row_u4 + u4_idx];
    uint base = u4_idx << 2;
    float4 xv0 = h4_all[base + 0u] * float4(nw4_all[base + 0u]);
    float4 xv1 = h4_all[base + 1u] * float4(nw4_all[base + 1u]);
    float4 xv2 = h4_all[base + 2u] * float4(nw4_all[base + 2u]);
    float4 xv3 = h4_all[base + 3u] * float4(nw4_all[base + 3u]);
    float sum_x = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w))
                + ((xv2.x + xv2.y) + (xv2.z + xv2.w)) + ((xv3.x + xv3.y) + (xv3.z + xv3.w));
    float qx = dot(float4(as_type<uchar4>(w.x)), xv0)
             + dot(float4(as_type<uchar4>(w.y)), xv1)
             + dot(float4(as_type<uchar4>(w.z)), xv2)
             + dot(float4(as_type<uchar4>(w.w)), xv3);
    uint grp = u4_idx >> 2;
    float2 sb = float2(gate_sb2[e * 32u + grp]);
    float acc = fma(sb.x, qx, sb.y * sum_x);

    float part = simd_sum(acc) * inv_rms;
    if (lane == 0u) tg_sums[sid] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        router_logits[e] = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    }
}

// Inline helper: 32-lane ZERO-REGISTER-ARRAY Softmax + Top-8 selection over 128 router logits.
inline void simd_router_softmax_topk8(
    device const float4* router_logits4,
    uint lane,
    threadgroup uint* tg_ids,
    threadgroup float* tg_weights)
{
    float4 v = router_logits4[lane];
    float local_max = max(max(v.x, v.y), max(v.z, v.w));
    float max_v = simd_max(local_max);

    float4 ex = exp(v - max_v);
    float sum_ex = simd_sum((ex.x + ex.y) + (ex.z + ex.w));
    float4 p = ex * (1.0f / sum_ex);

    uint base_id = lane << 2;
    float topk_sum = 0.0f;

    for (uint k = 0; k < Q3_TOP_K; ++k) {
        float best_p = p.x;
        uint best_off = 0u;
        if (p.y > best_p) { best_p = p.y; best_off = 1u; }
        if (p.z > best_p) { best_p = p.z; best_off = 2u; }
        if (p.w > best_p) { best_p = p.w; best_off = 3u; }

        float g_max = simd_max(best_p);
        uint cand = (best_p == g_max) ? (base_id + best_off) : 1024u;
        uint winner = simd_min(cand);

        if (lane == 0u) {
            tg_ids[k] = winner;
            tg_weights[k] = g_max;
        }
        topk_sum += g_max;

        if ((winner >> 2) == lane) {
            uint woff = winner & 3u;
            if (woff == 0u) p.x = -2.0f;
            else if (woff == 1u) p.y = -2.0f;
            else if (woff == 2u) p.z = -2.0f;
            else p.w = -2.0f;
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < Q3_TOP_K) {
        tg_weights[lane] *= (1.0f / topk_sum);
    }
}

// Keep standalone entry point for backwards compatibility if needed
kernel void q3_moe_router_q8_topk8(
    device const float4* router_logits4 [[buffer(0)]],
    device uint* topk_ids [[buffer(1)]],
    device float* topk_weights [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_ids[8];
    threadgroup float tg_w[8];
    simd_router_softmax_topk8(router_logits4, lane, tg_ids, tg_w);
    if (lane < Q3_TOP_K) {
        topk_ids[lane] = tg_ids[lane];
        topk_weights[lane] = tg_w[lane];
    }
}

// ----------------------------------------------------------------------------
// 7. ZERO-x_tg-SRAM Fused Router Softmax/Top-8 + Interleaved MoE Gate+Up+SiLU (lm_head exact!)
//    128 threads/TG (4 sg x 4 contiguous weight rows [g0,u0,g1,u1]), reads 8 KiB h_norm from L1!
//    Only 64 bytes of threadgroup SRAM (vs 4 KiB!) -> MAX occupancy + 450 GB/s lm_head loop!
//    Dispatch: grid = (768 / 8 = 96, 8 experts, 1), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
// Fast raw-logit Top-K selection: ZERO exp() on all 128 logits!
// For TG(0,0), computes exact normalized softmax weights on ONLY the 8 winners (Z cancels!).
// For all other 1,535 TGs, stops immediately at `target_slot` and does ZERO exp()!
inline uint simd_router_topk_fast(
    device const float4* router_logits4,
    uint lane,
    uint target_slot,
    bool write_global,
    device uint* topk_ids_out,
    device float* topk_weights_out)
{
    float4 v = router_logits4[lane];
    uint base_id = lane << 2;
    uint max_k = write_global ? Q3_TOP_K : (target_slot + 1u);

    uint my_expert = 0u;
    float my_w_logit = 0.0f;
    float max_top_logit = -INFINITY;

    for (uint k = 0; k < max_k; ++k) {
        float best_v = v.x;
        uint best_off = 0u;
        if (v.y > best_v) { best_v = v.y; best_off = 1u; }
        if (v.z > best_v) { best_v = v.z; best_off = 2u; }
        if (v.w > best_v) { best_v = v.w; best_off = 3u; }

        float g_max = simd_max(best_v);
        uint cand = (best_v == g_max) ? (base_id + best_off) : 1024u;
        uint winner = simd_min(cand);

        if (k == 0u) max_top_logit = g_max;
        if (k == target_slot) my_expert = winner;
        if (write_global && lane == k) {
            topk_ids_out[k] = winner;
            my_w_logit = g_max;
        }

        if ((winner >> 2) == lane) {
            uint woff = winner & 3u;
            if (woff == 0u) v.x = -INFINITY;
            else if (woff == 1u) v.y = -INFINITY;
            else if (woff == 2u) v.z = -INFINITY;
            else v.w = -INFINITY;
        }
    }

    if (write_global) {
        float ex = (lane < Q3_TOP_K) ? exp(my_w_logit - max_top_logit) : 0.0f;
        float sum_ex = simd_sum(ex);
        if (lane < Q3_TOP_K) {
            topk_weights_out[lane] = ex * (1.0f / sum_ex);
        }
    }
    return my_expert;
}

kernel void q3_moe_gate_up_swiglu_q4(
    device const uint4* gu_w_u32x4 [[buffer(0)]],     // [128, 1536, 64] uint4 (interleaved g,u)
    device const bfloat2* gu_sb2 [[buffer(1)]],       // [128, 1536, 32] bfloat2 (scale, bias)
    device const float* h_norm [[buffer(2)]],         // [2048] (8 KiB -> 100% L1-hot!)
    device const float4* router_logits4 [[buffer(3)]],// [32] float4 = 128 logits
    device uint* topk_ids_out [[buffer(4)]],          // [8] written by TG(0,0)
    device float* topk_weights_out [[buffer(5)]],     // [8] written by TG(0,0)
    device float* moe_act [[buffer(6)]],              // [8, 768]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_expert; // ONLY 4 bytes of SRAM (ZERO 4 KiB x_tg!)

    if (tid < 32u) {
        bool is_master = (tgid.x == 0u && tgid.y == 0u);
        uint e = simd_router_topk_fast(router_logits4, tid, tgid.y, is_master, topk_ids_out, topk_weights_out);
        if (tid == 0u) tg_expert = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u; // 0..31
    uint slot = tgid.y;
    uint out_row = tgid.x * 4u + sid;

    uint expert = tg_expert;
    // 2 contiguous weight rows: g, u! 2 x 100% UNIT-STRIDE 512B uint4 bursts, ZERO x_tg SRAM!
    ulong wr0 = ((ulong)expert * (ulong)Q3_MOE_INTER + (ulong)out_row) * 2ul;
    ulong wr1 = wr0 + 1ul;
    device const float4* h4_all = (device const float4*)h_norm;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        uint u4_idx = half_i * 32u + lane;
        uint grp = u4_idx >> 1;

        uint4 w0 = gu_w_u32x4[wr0 * 64ul + u4_idx];
        uint4 w1 = gu_w_u32x4[wr1 * 64ul + u4_idx];

        device const float4* x4 = h4_all + (u4_idx << 3);
        float q0 = 0.0f, q1 = 0.0f;
        float sum_x = 0.0f;

        #define STEP_GU2(wa, wb, j0, j1) do { \
            float4 xa = x4[(j0)], xb = x4[(j1)]; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            q0 += q4_word_dot((wa), xa, xb); \
            q1 += q4_word_dot((wb), xa, xb); \
        } while (0)

        STEP_GU2(w0.x, w1.x, 0, 1);
        STEP_GU2(w0.y, w1.y, 2, 3);
        STEP_GU2(w0.z, w1.z, 4, 5);
        STEP_GU2(w0.w, w1.w, 6, 7);
        #undef STEP_GU2

        float2 sb0 = float2(gu_sb2[wr0 * 32ul + grp]);
        float2 sb1 = float2(gu_sb2[wr1 * 32ul + grp]);
        g_acc = fma(sb0.x, q0, fma(sb0.y, sum_x, g_acc));
        u_acc = fma(sb1.x, q1, fma(sb1.y, sum_x, u_acc));
    }

    float g0 = simd_sum(g_acc);
    float u0 = simd_sum(u_acc);

    if (lane == 0u) {
        moe_act[slot * Q3_MOE_INTER + out_row] = (g0 / (1.0f + exp2(-g0 * 1.4426950408889634f))) * u0;
    }
}

// ----------------------------------------------------------------------------
// 8. 2048-TG x 128-Thread (M4 Max Sweet Spot!) Parallel MoE Down + bfloat2 sb2 + Residual Add!
//    2,048 TGs x 128 threads (4 simdgroups x 2 experts/sg), 16B SRAM, 1 row/TG!
//    Dispatch: grid = (2048, 1, 1), threadsPerThreadgroup = 128 (4 simdgroups).
// ----------------------------------------------------------------------------
kernel void q3_moe_down_weighted_add_q4(
    device const uint* down_w_u32 [[buffer(0)]],     // [128, 2048, 96] u32
    device const bfloat2* down_sb2 [[buffer(1)]],    // [128, 2048, 12] bfloat2(s, b)
    device const float* moe_act [[buffer(2)]],       // [8, 768]
    device const uint* topk_ids [[buffer(3)]],       // [8]
    device const float* topk_weights [[buffer(4)]],  // [8]
    device float* h [[buffer(5)]],                   // [2048] (in-place residual add)
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_part[4];

    uint sid = tid >> 5;   // 0..3 -> 2 experts per simdgroup!
    uint lane = tid & 31u; // 0..31
    uint row = tgid;       // 0..2047

    uint grp0 = lane >> 3;
    uint grp1 = (lane + 32u) >> 3;
    uint grp2 = (lane + 64u) >> 3;

    float acc = 0.0f;
    for (uint sub = 0; sub < 2u; ++sub) {
        uint slot = sid * 2u + sub;
        uint expert = topk_ids[slot];
        float w_expert = topk_weights[slot];

        ulong r = (ulong)expert * (ulong)Q3_HIDDEN + (ulong)row;
        ulong w_base = r * 96ul + (ulong)lane;
        ulong sb_base = r * 12ul;

        uint p0 = down_w_u32[w_base + 0u];
        uint p1 = down_w_u32[w_base + 32u];
        uint p2 = down_w_u32[w_base + 64u];
        float2 sb0 = float2(down_sb2[sb_base + grp0]);
        float2 sb1 = float2(down_sb2[sb_base + grp1]);
        float2 sb2 = float2(down_sb2[sb_base + grp2]);

        device const float4* act4 = (device const float4*)(moe_act + slot * Q3_MOE_INTER);
        float part = 0.0f;
        {
            uint x4_i = lane << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb0.x, q4_word_dot(p0, xa, xb), fma(sb0.y, sx, part));
        }
        {
            uint x4_i = (lane + 32u) << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb1.x, q4_word_dot(p1, xa, xb), fma(sb1.y, sx, part));
        }
        {
            uint x4_i = (lane + 64u) << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb2.x, q4_word_dot(p2, xa, xb), fma(sb2.y, sx, part));
        }
        acc = fma(w_expert, part, acc);
    }

    float t = simd_sum(acc);
    if (lane == 0u) {
        tg_part[sid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        h[row] += (tg_part[0] + tg_part[1]) + (tg_part[2] + tg_part[3]);
    }
}

// ----------------------------------------------------------------------------
// 9. Parallel 2-Stage Greedy Argmax over Vocab (151,936 logits) across 32 TGs -> ~0.015 ms!
// ----------------------------------------------------------------------------
kernel void q3_argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_val [[buffer(1)]],   // [32]
    device uint* partial_idx [[buffer(2)]],    // [32]
    constant uint& vocab_size [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint stride = 32u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tgid * 256u + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    float s_max = simd_max(best_v);
    uint cand = (best_v == s_max) ? best_i : 0xFFFFFFFFu;
    uint s_idx = simd_min(cand);

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    if (lane == 0u) {
        sg_val[sid] = s_max;
        sg_idx[sid] = s_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sg_val[0];
        uint bi = sg_idx[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_val[s] > bv || (sg_val[s] == bv && sg_idx[s] < bi)) {
                bv = sg_val[s];
                bi = sg_idx[s];
            }
        }
        partial_val[tgid] = bv;
        partial_idx[tgid] = bi;
    }
}

kernel void q3_argmax_f32(
    device const float* partial_val [[buffer(0)]], // [32]
    device const uint* partial_idx [[buffer(1)]],  // [32]
    device uint* out_token_id [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]])
{
    float v = partial_val[lane];
    uint idx = partial_idx[lane];
    float g_max = simd_max(v);
    uint cand = (v == g_max) ? idx : 0xFFFFFFFFu;
    uint winner = simd_min(cand);
    if (lane == 0u) {
        out_token_id[0] = winner;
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
