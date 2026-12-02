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

inline void q4_group8_4rows(
    device const uint4* weights_u32x4,
    device const bfloat* scales,
    device const bfloat* biases,
    device const float4* x4_grp,
    uint row_base,
    uint out_rows,
    uint u4_per_row,
    uint num_groups,
    uint grp,
    thread float& acc0,
    thread float& acc1,
    thread float& acc2,
    thread float& acc3)
{
    uint u4_off = grp << 1;
    bool r1_ok = (row_base + 1u < out_rows);
    bool r2_ok = (row_base + 2u < out_rows);
    bool r3_ok = (row_base + 3u < out_rows);

    ulong r0 = row_base;
    ulong r1 = r1_ok ? (row_base + 1u) : r0;
    ulong r2 = r2_ok ? (row_base + 2u) : r0;
    ulong r3 = r3_ok ? (row_base + 3u) : r0;

    // First half of group (32 weights = 4 u32 words = 1 uint4 per row)
    uint4 w0a = weights_u32x4[r0 * u4_per_row + u4_off];
    uint4 w1a = weights_u32x4[r1 * u4_per_row + u4_off];
    uint4 w2a = weights_u32x4[r2 * u4_per_row + u4_off];
    uint4 w3a = weights_u32x4[r3 * u4_per_row + u4_off];

    float qx0 = 0.0f, qx1 = 0.0f, qx2 = 0.0f, qx3 = 0.0f;
    float sum_x = 0.0f;

    #define STEP_LM4(w0, w1, w2, w3, j0, j1) do { \
        float4 xa = x4_grp[(j0)], xb = x4_grp[(j1)]; \
        sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
        qx0 += q4_word_dot((w0), xa, xb); \
        qx1 += q4_word_dot((w1), xa, xb); \
        qx2 += q4_word_dot((w2), xa, xb); \
        qx3 += q4_word_dot((w3), xa, xb); \
    } while (0)

    STEP_LM4(w0a.x, w1a.x, w2a.x, w3a.x, 0, 1);
    STEP_LM4(w0a.y, w1a.y, w2a.y, w3a.y, 2, 3);
    STEP_LM4(w0a.z, w1a.z, w2a.z, w3a.z, 4, 5);
    STEP_LM4(w0a.w, w1a.w, w2a.w, w3a.w, 6, 7);

    // Second half of group (32 weights = 4 u32 words = 1 uint4 per row)
    uint4 w0b = weights_u32x4[r0 * u4_per_row + u4_off + 1];
    uint4 w1b = weights_u32x4[r1 * u4_per_row + u4_off + 1];
    uint4 w2b = weights_u32x4[r2 * u4_per_row + u4_off + 1];
    uint4 w3b = weights_u32x4[r3 * u4_per_row + u4_off + 1];

    STEP_LM4(w0b.x, w1b.x, w2b.x, w3b.x, 8, 9);
    STEP_LM4(w0b.y, w1b.y, w2b.y, w3b.y, 10, 11);
    STEP_LM4(w0b.z, w1b.z, w2b.z, w3b.z, 12, 13);
    STEP_LM4(w0b.w, w1b.w, w2b.w, w3b.w, 14, 15);
    #undef STEP_LM4

    acc0 = fma(float(scales[r0 * num_groups + grp]), qx0, fma(float(biases[r0 * num_groups + grp]), sum_x, acc0));
    acc1 = fma(float(scales[r1 * num_groups + grp]), qx1, fma(float(biases[r1 * num_groups + grp]), sum_x, acc1));
    acc2 = fma(float(scales[r2 * num_groups + grp]), qx2, fma(float(biases[r2 * num_groups + grp]), sum_x, acc2));
    acc3 = fma(float(scales[r3 * num_groups + grp]), qx3, fma(float(biases[r3 * num_groups + grp]), sum_x, acc3));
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
// 3b. Fused input_layernorm + Q/K/V 4-bit GEMV (256 threads = 8 sg x 2 rows = 16 rows/TG)
//     Amortizes inv_rms + 4 KiB half4 SRAM x_tg across 8 simdgroups -> 320 TGs!
//     Dispatch: grid = (5120 / 16 = 320), threadsPerThreadgroup = 256.
// ----------------------------------------------------------------------------
kernel void q3_fused_rms_qkv_q4(
    device const float* h [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device const uint4* q_w [[buffer(2)]],
    device const bfloat* q_s [[buffer(3)]],
    device const bfloat* q_b [[buffer(4)]],
    device const uint4* k_w [[buffer(5)]],
    device const bfloat* k_s [[buffer(6)]],
    device const bfloat* k_b [[buffer(7)]],
    device const uint4* v_w [[buffer(8)]],
    device const bfloat* v_s [[buffer(9)]],
    device const bfloat* v_b [[buffer(10)]],
    device float* q_out [[buffer(11)]],
    device float* k_out [[buffer(12)]],
    device float* v_out [[buffer(13)]],
    constant RmsNormParams& rms_p [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_sums[8];
    threadgroup half4 x_tg[512]; // 2048 halfs = 4 KiB SRAM

    float inv_rms = tg_compute_inv_rms_2048(h, rms_p.eps, tid, 256u, tg_sums);

    device const float4* h4_all = (device const float4*)h;
    device const bfloat4* nw4_all = (device const bfloat4*)norm_w;
    for (uint i = tid; i < 512u; i += 256u) {
        x_tg[i] = half4(h4_all[i] * (float4(nw4_all[i]) * inv_rms));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;   // 0..7
    uint lane = tid & 31u; // group = lane (0..31)
    uint g_row = (tgid * 8u + sid) * 2u;

    device const uint4* w_ptr;
    device const bfloat* s_ptr;
    device const bfloat* b_ptr;
    device float* y_ptr;
    uint local_row;

    if (g_row < 4096u) {
        w_ptr = q_w; s_ptr = q_s; b_ptr = q_b; y_ptr = q_out; local_row = g_row;
    } else if (g_row < 4608u) {
        w_ptr = k_w; s_ptr = k_s; b_ptr = k_b; y_ptr = k_out; local_row = g_row - 4096u;
    } else {
        w_ptr = v_w; s_ptr = v_s; b_ptr = v_b; y_ptr = v_out; local_row = g_row - 4608u;
    }

    uint u4_off = lane << 1;
    ulong r0 = (ulong)local_row;
    ulong r1 = r0 + 1ul;
    uint4 w0a = w_ptr[r0 * 64ul + u4_off];
    uint4 w1a = w_ptr[r1 * 64ul + u4_off];

    threadgroup const half4* x4 = x_tg + (lane << 4);

    float qx0 = 0.0f, qx1 = 0.0f;
    float sum_x = 0.0f;

    #define STEP_QKV2(wa, wb, j0, j1) do { \
        float4 xa = float4(x4[(j0)]); float4 xb = float4(x4[(j1)]); \
        sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
        qx0 += q4_word_dot((wa), xa, xb); \
        qx1 += q4_word_dot((wb), xa, xb); \
    } while (0)

    STEP_QKV2(w0a.x, w1a.x,  0,  1);
    STEP_QKV2(w0a.y, w1a.y,  2,  3);
    STEP_QKV2(w0a.z, w1a.z,  4,  5);
    STEP_QKV2(w0a.w, w1a.w,  6,  7);

    uint4 w0b = w_ptr[r0 * 64ul + u4_off + 1];
    uint4 w1b = w_ptr[r1 * 64ul + u4_off + 1];

    STEP_QKV2(w0b.x, w1b.x,  8,  9);
    STEP_QKV2(w0b.y, w1b.y, 10, 11);
    STEP_QKV2(w0b.z, w1b.z, 12, 13);
    STEP_QKV2(w0b.w, w1b.w, 14, 15);
    #undef STEP_QKV2

    ulong sb0 = r0 * 32ul + lane;
    ulong sb1 = r1 * 32ul + lane;
    float v0 = simd_sum(fma(float(s_ptr[sb0]), qx0, float(b_ptr[sb0]) * sum_x));
    float v1 = simd_sum(fma(float(s_ptr[sb1]), qx1, float(b_ptr[sb1]) * sum_x));
    if (lane == 0u) {
        y_ptr[local_row + 0u] = v0;
        y_ptr[local_row + 1u] = v1;
    }
}

// ----------------------------------------------------------------------------
// 3c. High-occupancy 2-row/simdgroup 4-bit GEMV for o_proj (2048 x 4096) + residual add
//     Stages attn_out (softmax-weighted V, bounded range) into 8 KiB half4 SRAM!
//     Dispatch: grid = (2048 / 8 = 256), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
kernel void q3_oproj_q4_add_residual(
    device const uint4* weights_u32x4 [[buffer(0)]], // [2048, 128] uint4
    device const bfloat* scales [[buffer(1)]],       // [2048, 64]
    device const bfloat* biases [[buffer(2)]],       // [2048, 64]
    device const float* attn_out [[buffer(3)]],      // [4096]
    device float* h [[buffer(4)]],                   // [2048]
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 x_tg[1024]; // 4096 halfs = 8 KiB SRAM (10-bit mantissa)
    device const float4* a4 = (device const float4*)attn_out;
    for (uint i = tid; i < 1024u; i += 128u) {
        x_tg[i] = half4(a4[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u;
    uint row = (tgid * 4u + sid) * 2u;
    if (row >= Q3_HIDDEN) return;

    ulong r0 = (ulong)row;
    ulong r1 = r0 + 1ul;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g_iter = 0; g_iter < 2u; ++g_iter) {
        uint grp = g_iter * 32u + lane;
        uint u4_off = grp << 1;
        uint4 w0a = weights_u32x4[r0 * 128ul + u4_off];
        uint4 w1a = weights_u32x4[r1 * 128ul + u4_off];
        threadgroup const half4* x4 = x_tg + (grp << 4);

        float qx0 = 0.0f, qx1 = 0.0f;
        float sum_x = 0.0f;
        #define STEP_O2(wa, wb, j0, j1) do { \
            float4 xa = float4(x4[(j0)]); float4 xb = float4(x4[(j1)]); \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((wa), xa, xb); \
            qx1 += q4_word_dot((wb), xa, xb); \
        } while (0)

        STEP_O2(w0a.x, w1a.x,  0,  1);
        STEP_O2(w0a.y, w1a.y,  2,  3);
        STEP_O2(w0a.z, w1a.z,  4,  5);
        STEP_O2(w0a.w, w1a.w,  6,  7);

        uint4 w0b = weights_u32x4[r0 * 128ul + u4_off + 1];
        uint4 w1b = weights_u32x4[r1 * 128ul + u4_off + 1];

        STEP_O2(w0b.x, w1b.x,  8,  9);
        STEP_O2(w0b.y, w1b.y, 10, 11);
        STEP_O2(w0b.z, w1b.z, 12, 13);
        STEP_O2(w0b.w, w1b.w, 14, 15);
        #undef STEP_O2

        ulong sb0 = r0 * 64ul + grp;
        ulong sb1 = r1 * 64ul + grp;
        acc0 = fma(float(scales[sb0]), qx0, fma(float(biases[sb0]), sum_x, acc0));
        acc1 = fma(float(scales[sb1]), qx1, fma(float(biases[sb1]), sum_x, acc1));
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
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GemvQ4Params& params [[buffer(5)]],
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

    for (uint g_iter = 0; g_iter < groups_per_lane; ++g_iter) {
        uint grp = g_iter * 32u + lane;
        device const float4* x4_grp = (device const float4*)(x + (grp << 6));
        q4_group8_4rows(
            weights_u32x4, scales, biases, x4_grp,
            row_base, params.out_rows, u4_per_row, num_groups, grp,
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
// 4+5. FUSED QK-Norm + Precomputed NeoX RoPE + BF16 KV Append + GQA Decode Attention!
//      Eliminates 48 standalone qk_rope_kv dispatches + 48 barriers + GPU exp2/cos/sin!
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

    threadgroup float q_tmp[128];
    threadgroup float k_tmp[128];
    threadgroup float q_rot[128];
    threadgroup bfloat k_cur[128];
    threadgroup float rms_sums[8]; // 0..3 for Q, 4..7 for K

    // Phase 1: QK-Norm in parallel (threads 0..127 do Q, threads 128..255 do K -> 1 barrier!)
    uint d = tid & 127u;
    float raw = (tid < 128u) ? q_buf[qh * Q3_HEAD_DIM + d] : k_buf[kvh * Q3_HEAD_DIM + d];
    float sq = simd_sum(raw * raw);
    if (lane == 0u) rms_sums[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float inv_q = rsqrt((rms_sums[0] + rms_sums[1] + rms_sums[2] + rms_sums[3]) * (1.0f / 128.0f) + params.rms_eps);
        q_tmp[d] = raw * inv_q * float(q_norm_w[d]);
    } else {
        float inv_k = rsqrt((rms_sums[4] + rms_sums[5] + rms_sums[6] + rms_sums[7]) * (1.0f / 128.0f) + params.rms_eps);
        k_tmp[d] = raw * inv_k * float(k_norm_w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Precomputed NeoX half-split RoPE + BF16 KV cache append
    uint i = d & 63u;
    float2 cs = rope_cs[i];
    if (tid < 128u) {
        float x0 = q_tmp[i];
        float x1 = q_tmp[i + 64u];
        q_rot[d] = (d < 64u) ? (x0 * cs.x - x1 * cs.y) : (x1 * cs.x + x0 * cs.y);
    } else {
        float x0 = k_tmp[i];
        float x1 = k_tmp[i + 64u];
        bfloat k_bf = bfloat((d < 64u) ? (x0 * cs.x - x1 * cs.y) : (x1 * cs.x + x0 * cs.y));
        k_cur[d] = k_bf;
        if ((qh & 7u) == 0u) {
            ulong kv_base = ((((ulong)params.layer_idx * (ulong)params.max_seq_len) + (ulong)params.pos)
                             * (ulong)Q3_KV_HEADS + (ulong)kvh) * (ulong)Q3_HEAD_DIM;
            k_cache[kv_base + d] = k_bf;
            v_cache[kv_base + d] = bfloat(v_buf[kvh * Q3_HEAD_DIM + d]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Online-softmax GQA attention over t = 0..=pos across 8 simdgroups
    float4 q4 = *(threadgroup const float4*)(q_rot + lane * 4u) * params.scale;

    ulong layer_kv_base = (ulong)params.layer_idx * (ulong)params.max_seq_len * (ulong)(Q3_KV_HEADS * Q3_HEAD_DIM);
    ulong head_kv_offset = (ulong)kvh * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u);
    ulong tok_stride = (ulong)(Q3_KV_HEADS * Q3_HEAD_DIM);

    float m_local = -INFINITY;
    float l_local = 0.0f;
    float4 o_local = float4(0.0f);

    uint seq_len = params.pos + 1u;
    for (uint t = sid; t < seq_len; t += 8u) {
        float4 k4, v4;
        if (t < params.pos) {
            ulong kv_idx = layer_kv_base + (ulong)t * tok_stride + head_kv_offset;
            k4 = float4(*(device const bfloat4*)(k_cache + kv_idx));
            v4 = float4(*(device const bfloat4*)(v_cache + kv_idx));
        } else {
            k4 = float4(*(threadgroup const bfloat4*)(k_cur + lane * 4u));
            v4 = float4(bfloat4(*(device const float4*)(v_buf + kvh * Q3_HEAD_DIM + lane * 4u)));
        }
        float score = simd_sum(dot(q4, k4));

        float m_new = max(m_local, score);
        float alpha = (m_local == -INFINITY) ? 0.0f : exp(m_local - m_new);
        float p = exp(score - m_new);

        o_local = o_local * alpha + v4 * p;
        l_local = l_local * alpha + p;
        m_local = m_new;
    }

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

    if (tid < Q3_HEAD_DIM) {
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
// 6. Fused post_attention_layernorm + Parallel 8-bit MLX Router GEMV (32 TGs)
//    Uses 128-bit uint4 coalesced loads + as_type<uchar4> hardware byte unpack!
//    TG 0 writes h_norm[2048]; Top-8 selection is fused directly into moe_gate_up!
//    Dispatch: grid = (32, 1, 1), threadsPerThreadgroup = 128 (4 simdgroups).
// ----------------------------------------------------------------------------
kernel void q3_moe_router_q8_gemv(
    device const uint4* gate_w_u32x4 [[buffer(0)]], // [128, 128] uint4 (2048 bytes/row)
    device const bfloat* gate_scales [[buffer(1)]], // [128, 32]
    device const bfloat* gate_biases [[buffer(2)]], // [128, 32]
    device const float* h [[buffer(3)]],            // [2048] (pre-norm residual)
    device const bfloat* norm_w [[buffer(4)]],      // [2048] post_attention_layernorm
    device float* h_norm_out [[buffer(5)]],         // [2048] written by TG 0
    device float* router_logits [[buffer(6)]],      // [128]
    constant RmsNormParams& rms_p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_sums[4];
    threadgroup half4 x_tg[512]; // 4 KiB SRAM
    float inv_rms = tg_compute_inv_rms_2048(h, rms_p.eps, tid, 128u, tg_sums);

    device const float4* h4_all = (device const float4*)h;
    device const bfloat4* nw4_all = (device const bfloat4*)norm_w;
    device float4* out4_all = (device float4*)h_norm_out;
    for (uint i = tid; i < 512u; i += 128u) {
        float4 normed = h4_all[i] * (float4(nw4_all[i]) * inv_rms);
        x_tg[i] = half4(normed);
        if (tgid == 0u) {
            out4_all[i] = normed;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;   // 0..3
    uint lane = tid & 31u; // 0..31 -> group `lane` (64 weights = 4 uint4s)
    uint e = tgid * 4u + sid;
    if (e >= Q3_NUM_EXPERTS) return;

    ulong row_u4 = (ulong)e * 128ul + (ulong)(lane << 2);
    threadgroup const half4* x4 = x_tg + (lane << 4);

    float qx = 0.0f;
    float sum_x = 0.0f;
    for (uint c = 0; c < 4u; ++c) {
        uint4 w = gate_w_u32x4[row_u4 + c];
        uint base = c << 2;
        float4 xv0 = float4(x4[base + 0]);
        float4 xv1 = float4(x4[base + 1]);
        float4 xv2 = float4(x4[base + 2]);
        float4 xv3 = float4(x4[base + 3]);
        sum_x += ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w))
               + ((xv2.x + xv2.y) + (xv2.z + xv2.w)) + ((xv3.x + xv3.y) + (xv3.z + xv3.w));
        qx += dot(float4(as_type<uchar4>(w.x)), xv0)
            + dot(float4(as_type<uchar4>(w.y)), xv1)
            + dot(float4(as_type<uchar4>(w.z)), xv2)
            + dot(float4(as_type<uchar4>(w.w)), xv3);
    }

    float s = float(gate_scales[e * 32u + lane]);
    float b = float(gate_biases[e * 32u + lane]);
    float sum = simd_sum(fma(s, qx, b * sum_x));
    if (lane == 0u) {
        router_logits[e] = sum;
    }
}

// Inline helper: 32-lane zero-barrier Softmax + Top-8 selection over 128 router logits.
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
    uint sel_id[8];
    float sel_p[8];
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

        sel_id[k] = winner;
        sel_p[k] = g_max;
        topk_sum += g_max;

        if ((winner >> 2) == lane) {
            uint woff = winner & 3u;
            if (woff == 0u) p.x = -2.0f;
            else if (woff == 1u) p.y = -2.0f;
            else if (woff == 2u) p.z = -2.0f;
            else p.w = -2.0f;
        }
    }

    if (lane < Q3_TOP_K) {
        float inv_topk = 1.0f / topk_sum;
        tg_ids[lane] = sel_id[lane];
        tg_weights[lane] = sel_p[lane] * inv_topk;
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
// 7. Fused Router Softmax/Top-8 + MoE SwitchGLU Gate + Up + SiLU (4-bit)
//    256 threads/TG (8 sg x 1 output row = 2 weight rows/sg) + 4 KiB half4 SRAM
//    Dispatch: grid = (768 / 8 = 96, 8 experts, 1), threadsPerThreadgroup = 256.
// ----------------------------------------------------------------------------
kernel void q3_moe_gate_up_swiglu_q4(
    device const uint4* gate_w_u32x4 [[buffer(0)]],   // [128, 768, 64] uint4
    device const bfloat* gate_scales [[buffer(1)]],   // [128, 768, 32]
    device const bfloat* gate_biases [[buffer(2)]],   // [128, 768, 32]
    device const uint4* up_w_u32x4 [[buffer(3)]],     // [128, 768, 64] uint4
    device const bfloat* up_scales [[buffer(4)]],     // [128, 768, 32]
    device const bfloat* up_biases [[buffer(5)]],     // [128, 768, 32]
    device const float* h_norm [[buffer(6)]],         // [2048]
    device const float4* router_logits4 [[buffer(7)]],// [32] float4 = 128 logits
    device uint* topk_ids_out [[buffer(8)]],          // [8] written by TG(0,0)
    device float* topk_weights_out [[buffer(9)]],     // [8] written by TG(0,0)
    device float* moe_act [[buffer(10)]],             // [8, 768]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half4 x_tg[512];
    threadgroup uint tg_topk_ids[8];
    threadgroup float tg_topk_w[8];

    device const float4* h4 = (device const float4*)h_norm;
    for (uint i = tid; i < 512u; i += 256u) {
        x_tg[i] = half4(h4[i]);
    }
    if (tid < 32u) {
        simd_router_softmax_topk8(router_logits4, tid, tg_topk_ids, tg_topk_w);
        if (tgid.x == 0u && tgid.y == 0u && tid < Q3_TOP_K) {
            topk_ids_out[tid] = tg_topk_ids[tid];
            topk_weights_out[tid] = tg_topk_w[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;   // 0..7
    uint lane = tid & 31u; // group = lane (0..31)
    uint slot = tgid.y;
    uint row = tgid.x * 8u + sid;
    if (row >= Q3_MOE_INTER) return;

    uint expert = tg_topk_ids[slot];
    ulong r = (ulong)expert * (ulong)Q3_MOE_INTER + (ulong)row;
    uint u4_off = lane << 1;

    threadgroup const half4* x4 = x_tg + (lane << 4);

    uint4 ga = gate_w_u32x4[r * 64ul + u4_off];
    uint4 ua = up_w_u32x4[r * 64ul + u4_off];

    float qg = 0.0f, qu = 0.0f;
    float sum_x = 0.0f;

    #define STEP_GU(gw, uw, j0, j1) do { \
        float4 xa = float4(x4[(j0)]); float4 xb = float4(x4[(j1)]); \
        sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
        qg += q4_word_dot((gw), xa, xb); \
        qu += q4_word_dot((uw), xa, xb); \
    } while (0)

    STEP_GU(ga.x, ua.x,  0,  1);
    STEP_GU(ga.y, ua.y,  2,  3);
    STEP_GU(ga.z, ua.z,  4,  5);
    STEP_GU(ga.w, ua.w,  6,  7);

    uint4 gb = gate_w_u32x4[r * 64ul + u4_off + 1];
    uint4 ub = up_w_u32x4[r * 64ul + u4_off + 1];

    STEP_GU(gb.x, ub.x,  8,  9);
    STEP_GU(gb.y, ub.y, 10, 11);
    STEP_GU(gb.z, ub.z, 12, 13);
    STEP_GU(gb.w, ub.w, 14, 15);
    #undef STEP_GU

    ulong sb = r * 32ul + lane;
    float g = simd_sum(fma(float(gate_scales[sb]), qg, float(gate_biases[sb]) * sum_x));
    float u = simd_sum(fma(float(up_scales[sb]), qu, float(up_biases[sb]) * sum_x));

    if (lane == 0u) {
        moe_act[slot * Q3_MOE_INTER + row] = (g / (1.0f + exp(-g))) * u;
    }
}

// ----------------------------------------------------------------------------
// 8. Coalesced MoE Down Projection + Weighted Sum across Top-8 Experts + Residual Add
//    128 threads/TG (4 simdgroups x 1 row) -> 512 TGs, 3 coalesced 128B bursts per row!
//    Dispatch: grid = (2048 / 4 = 512), threadsPerThreadgroup = 128.
// ----------------------------------------------------------------------------
kernel void q3_moe_down_weighted_add_q4(
    device const uint* down_w_u32 [[buffer(0)]],     // [128, 2048, 96] u32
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

    uint grp0 = lane >> 3;
    uint grp1 = (lane + 32u) >> 3;
    uint grp2 = (lane + 64u) >> 3;

    float acc = 0.0f;
    for (uint slot = 0; slot < Q3_TOP_K; ++slot) {
        uint expert = topk_ids[slot];
        float w_expert = topk_weights[slot];

        ulong r = (ulong)expert * (ulong)Q3_HIDDEN + (ulong)row;
        ulong w_base = r * 96ul + (ulong)lane;
        ulong sb_base = r * 12ul;

        uint p0 = down_w_u32[w_base + 0u];
        uint p1 = down_w_u32[w_base + 32u];
        uint p2 = down_w_u32[w_base + 64u];

        device const float4* act4 = (device const float4*)(moe_act + slot * Q3_MOE_INTER);

        float part = 0.0f;
        {
            uint x4_i = lane << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1];
            float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            part = fma(float(down_scales[sb_base + grp0]), q4_word_dot(p0, xa, xb),
                       fma(float(down_biases[sb_base + grp0]), sx, part));
        }
        {
            uint x4_i = (lane + 32u) << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1];
            float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            part = fma(float(down_scales[sb_base + grp1]), q4_word_dot(p1, xa, xb),
                       fma(float(down_biases[sb_base + grp1]), sx, part));
        }
        {
            uint x4_i = (lane + 64u) << 1;
            float4 xa = act4[x4_i], xb = act4[x4_i + 1];
            float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            part = fma(float(down_scales[sb_base + grp2]), q4_word_dot(p2, xa, xb),
                       fma(float(down_biases[sb_base + grp2]), sx, part));
        }

        acc = fma(w_expert, part, acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        h[row] += total;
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
