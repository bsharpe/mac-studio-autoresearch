#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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
constant uint Q3_KV_BLOCK_SIZE = 16;
constant uint Q3_KV_BLOCK_SHIFT = 4;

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
    uint num_splits;  // used by split-KV attention when pos >= 512
};

kernel void q3_gqa_decode_attn(
    device const float* q_buf [[buffer(0)]],      // [32, 128] raw Q from qkv_proj
    device const float* k_buf [[buffer(1)]],      // [4, 128]  raw K from qkv_proj
    device const float* v_buf [[buffer(2)]],      // [4, 128]  raw V from qkv_proj
    device const bfloat* q_norm_w [[buffer(3)]],  // [128]
    device const bfloat* k_norm_w [[buffer(4)]],  // [128]
    device const float2* rope_cs [[buffer(5)]],   // [64] precomputed (cos, sin) for `pos`!
    device bfloat* k_cache [[buffer(6)]],         // [48, 4, num_blocks, 16, 128]
    device bfloat* v_cache [[buffer(7)]],         // [48, 4, num_blocks, 16, 128]
    device float* attn_out [[buffer(8)]],         // [32, 128]
    constant AttnParams& params [[buffer(9)]],
    device const uint* page_table [[buffer(10)]], // [num_blocks] physical block IDs
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = qh / Q3_GQA_RATIO;
    uint sid = tid >> 5;   // 0..31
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

    // Simdgroup 0 handles K-Norm + K-RoPE + Paged BF16 KV append + current token (t == pos) in registers!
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
            uint cur_blk = page_table[params.pos >> Q3_KV_BLOCK_SHIFT];
            ulong phys_slot = ((ulong)cur_blk << Q3_KV_BLOCK_SHIFT) | (ulong)(params.pos & (Q3_KV_BLOCK_SIZE - 1u));
            ulong kv_pos = head_kv_base + phys_slot * (ulong)Q3_HEAD_DIM;
            *(device bfloat2*)(k_cache + kv_pos + lane * 2u) = k_rot_lo;
            *(device bfloat2*)(k_cache + kv_pos + 64u + lane * 2u) = k_rot_hi;
            *(device bfloat2*)(v_cache + kv_pos + lane * 2u) = v_bf_lo;
            *(device bfloat2*)(v_cache + kv_pos + 64u + lane * 2u) = v_bf_hi;
        }

        float score = simd_sum(dot(q_rot_lo, float2(k_rot_lo)) + dot(q_rot_hi, float2(k_rot_hi)));
        m_local = score;
        l_local = 1.0f;
        o4 = float4(bfloat4(*(device const float4*)(v_buf + head_base + lane * 4u)));
    }

    // Phase 3: Paged head-major contiguous 64-bit bfloat4 + 1-cycle exp2() GQA (32 simdgroups!)
    ulong lane_kv_base = head_kv_base + (ulong)(lane * 4u);
    for (uint t = sid; t < params.pos; t += 32u) {
        uint blk = page_table[t >> Q3_KV_BLOCK_SHIFT];
        ulong phys_slot = ((ulong)blk << Q3_KV_BLOCK_SHIFT) | (ulong)(t & (Q3_KV_BLOCK_SIZE - 1u));
        ulong kv_idx = lane_kv_base + phys_slot * (ulong)Q3_HEAD_DIM;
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
// 4b+5b. GQA-Grouped Split-KV Paged FlashDecoding for Long Context (pos >= 512)!
//        Grid: (4 KV heads, num_splits <= 32, 1), threadsPerThreadgroup = 256 (8 simdgroups).
//        Each TG loads K,V tiles of 8 tokens into 4 KiB SRAM ONCE and scores ALL 8 Q heads
//        sharing that KV head -> 8x DRAM KV bandwidth reduction at 32k context!
// ----------------------------------------------------------------------------
kernel void q3_gqa_decode_splitkv(
    device const float* q_buf [[buffer(0)]],      // [32, 128]
    device const float* k_buf [[buffer(1)]],      // [4, 128]
    device const float* v_buf [[buffer(2)]],      // [4, 128]
    device const bfloat* q_norm_w [[buffer(3)]],  // [128]
    device const bfloat* k_norm_w [[buffer(4)]],  // [128]
    device const float2* rope_cs [[buffer(5)]],   // [64]
    device bfloat* k_cache [[buffer(6)]],         // [48, 4, num_blocks, 16, 128]
    device bfloat* v_cache [[buffer(7)]],         // [48, 4, num_blocks, 16, 128]
    device const uint* page_table [[buffer(8)]],  // [num_blocks]
    device float* split_m [[buffer(9)]],          // [32, 32]
    device float* split_l [[buffer(10)]],         // [32, 32]
    device float* split_o [[buffer(11)]],         // [32, 32, 128]
    constant AttnParams& params [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;       // 0..3
    uint split_idx = tgid.y; // 0..num_splits-1
    uint sid = tid >> 5;     // 0..7 -> Q head offset inside GQA group!
    uint lane = tid & 31u;   // 0..31
    uint qh = kvh * Q3_GQA_RATIO + sid;

    threadgroup bfloat4 tg_k[16][32]; // 4 KiB
    threadgroup bfloat4 tg_v[16][32]; // 4 KiB

    const float q_scale_log2e = params.scale * 1.4426950408889634f;
    device const float2* q2 = (device const float2*)(q_buf + qh * Q3_HEAD_DIM);
    device const bfloat2* qn2 = (device const bfloat2*)q_norm_w;
    float2 q_lo = q2[lane];
    float2 q_hi = q2[lane + 32u];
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

    uint src_lo = (lane & 15u) * 2u;
    float2 qa_lo = simd_shuffle(q_rot_lo, src_lo);
    float2 qb_lo = simd_shuffle(q_rot_lo, src_lo + 1u);
    float2 qa_hi = simd_shuffle(q_rot_hi, src_lo);
    float2 qb_hi = simd_shuffle(q_rot_hi, src_lo + 1u);
    float4 q4 = (lane < 16u) ? float4(qa_lo, qb_lo) : float4(qa_hi, qb_hi);

    ulong head_kv_base = ((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len * (ulong)Q3_HEAD_DIM;
    ulong head_base = (ulong)kvh * (ulong)Q3_HEAD_DIM;

    float m_local = -1e30f;
    float l_local = 0.0f;
    float4 o4 = float4(0.0f);

    // Split 0 appends current K[pos], V[pos] and scores t == pos for all 8 Q heads!
    if (split_idx == 0u) {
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

            uint cur_blk = page_table[params.pos >> Q3_KV_BLOCK_SHIFT];
            ulong phys_slot = ((ulong)cur_blk << Q3_KV_BLOCK_SHIFT) | (ulong)(params.pos & (Q3_KV_BLOCK_SIZE - 1u));
            ulong kv_pos = head_kv_base + phys_slot * (ulong)Q3_HEAD_DIM;
            *(device bfloat2*)(k_cache + kv_pos + lane * 2u) = k_rot_lo;
            *(device bfloat2*)(k_cache + kv_pos + 64u + lane * 2u) = k_rot_hi;
            *(device bfloat2*)(v_cache + kv_pos + lane * 2u) = v_bf_lo;
            *(device bfloat2*)(v_cache + kv_pos + 64u + lane * 2u) = v_bf_hi;

            // Pack into contiguous bfloat4 in tg_k[0] and tg_v[0] for all 8 Q heads!
            float2 ka_lo = simd_shuffle(float2(k_rot_lo), src_lo);
            float2 kb_lo = simd_shuffle(float2(k_rot_lo), src_lo + 1u);
            float2 ka_hi = simd_shuffle(float2(k_rot_hi), src_lo);
            float2 kb_hi = simd_shuffle(float2(k_rot_hi), src_lo + 1u);
            tg_k[0][lane] = bfloat4((lane < 16u) ? float4(ka_lo, kb_lo) : float4(ka_hi, kb_hi));
            tg_v[0][lane] = bfloat4(*(device const float4*)(v_buf + head_base + lane * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 k4_cur = float4(tg_k[0][lane]);
        float4 v4_cur = float4(tg_v[0][lane]);
        m_local = simd_sum(dot(q4, k4_cur));
        l_local = 1.0f;
        o4 = v4_cur;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Align Split-KV to 16-token KV block boundaries!
    uint full_blocks = params.pos >> Q3_KV_BLOCK_SHIFT;
    uint tail_tokens = params.pos & (Q3_KV_BLOCK_SIZE - 1u);
    uint blocks_per_split = (full_blocks + params.num_splits - 1u) / params.num_splits;
    uint blk_start = split_idx * blocks_per_split;
    uint blk_end = min(full_blocks, blk_start + blocks_per_split);
    ulong lane_kv_base = head_kv_base + (ulong)(lane * 4u);

    for (uint bi = blk_start; bi < blk_end; ++bi) {
        uint phys_blk = page_table[bi];
        ulong blk_base = lane_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;
        ulong idx0 = blk_base + (ulong)sid * (ulong)Q3_HEAD_DIM;
        ulong idx1 = blk_base + (ulong)(sid + 8u) * (ulong)Q3_HEAD_DIM;
        tg_k[sid][lane]      = *(device const bfloat4*)(k_cache + idx0);
        tg_v[sid][lane]      = *(device const bfloat4*)(v_cache + idx0);
        tg_k[sid + 8u][lane] = *(device const bfloat4*)(k_cache + idx1);
        tg_v[sid + 8u][lane] = *(device const bfloat4*)(v_cache + idx1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            float4 k4 = float4(tg_k[j][lane]);
            float4 v4 = float4(tg_v[j][lane]);
            float score = simd_sum(dot(q4, k4));
            float m_new = max(m_local, score);
            float alpha = exp2(m_local - m_new);
            float p = exp2(score - m_new);
            o4 = o4 * alpha + v4 * p;
            l_local = l_local * alpha + p;
            m_local = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split_idx == 0u && tail_tokens > 0u) {
        uint phys_blk = page_table[full_blocks];
        ulong blk_base = lane_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;
        if (sid < tail_tokens) {
            ulong idx0 = blk_base + (ulong)sid * (ulong)Q3_HEAD_DIM;
            tg_k[sid][lane] = *(device const bfloat4*)(k_cache + idx0);
            tg_v[sid][lane] = *(device const bfloat4*)(v_cache + idx0);
        }
        if (sid + 8u < tail_tokens) {
            ulong idx1 = blk_base + (ulong)(sid + 8u) * (ulong)Q3_HEAD_DIM;
            tg_k[sid + 8u][lane] = *(device const bfloat4*)(k_cache + idx1);
            tg_v[sid + 8u][lane] = *(device const bfloat4*)(v_cache + idx1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < tail_tokens; ++j) {
            float4 k4 = float4(tg_k[j][lane]);
            float4 v4 = float4(tg_v[j][lane]);
            float score = simd_sum(dot(q4, k4));
            float m_new = max(m_local, score);
            float alpha = exp2(m_local - m_new);
            float p = exp2(score - m_new);
            o4 = o4 * alpha + v4 * p;
            l_local = l_local * alpha + p;
            m_local = m_new;
        }
    }

    uint out_idx = qh * 32u + split_idx;
    if (lane == 0u) {
        split_m[out_idx] = m_local;
        split_l[out_idx] = l_local;
    }
    *(device float4*)(split_o + out_idx * Q3_HEAD_DIM + lane * 4u) = o4;
}

kernel void q3_gqa_decode_splitkv_reduce(
    device const float* split_m [[buffer(0)]],   // [32, 32]
    device const float* split_l [[buffer(1)]],   // [32, 32]
    device const float* split_o [[buffer(2)]],   // [32, 32, 128]
    device float* attn_out [[buffer(3)]],        // [32, 128]
    constant AttnParams& params [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint base = qh * 32u;
    float m_global = -1e30f;
    for (uint s = 0u; s < params.num_splits; ++s) {
        if (split_l[base + s] > 0.0f) {
            m_global = max(m_global, split_m[base + s]);
        }
    }
    float l_global = 0.0f;
    float4 o_global = float4(0.0f);
    for (uint s = 0u; s < params.num_splits; ++s) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float w = exp2(split_m[base + s] - m_global);
            l_global += ls * w;
            o_global += *(device const float4*)(split_o + (base + s) * Q3_HEAD_DIM + lane * 4u) * w;
        }
    }
    *(device float4*)(attn_out + qh * Q3_HEAD_DIM + lane * 4u) = o_global * (1.0f / l_global);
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

// ============================================================================
// 11. BATCHED METAL 4 KERNELS (Chunked Prefill B=1..128 & Concurrent Decode C=1..16)
//     Every linear & MoE weight matrix is loaded ONCE per 8-token register tile!
//     All paged KV operations use strict 16-bit bfloat16 [48, 4, num_blocks, 16, 128].
// ============================================================================

struct BatchGemmQ4Params {
    uint out_rows;
    uint in_cols;
    uint batch_size;
    uint add_residual; // 0 = overwrite y, 1 = y += out
    uint y_stride;     // stride in floats between tokens in y (e.g. out_rows)
};

struct BatchQkRopeParams {
    uint layer_idx;
    uint max_seq_len;
    uint batch_size;
    uint max_blocks_per_seq;
    float scale;
    float rms_eps;
};

struct BatchAttnParams {
    uint layer_idx;
    uint max_seq_len;
    uint batch_size;
    uint max_blocks_per_seq;
    uint num_splits;
    uint is_single_seq_prefill;
};

// 11a. Batched 4-bit affine embedding lookup: Grid = (B, 1, 1), threads = 256
kernel void q3_batch_embed_q4(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const uint* token_ids [[buffer(3)]],
    device float* out_h [[buffer(4)]], // [B, 2048]
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= 256u) return;
    uint token_id = token_ids[b];
    uint grp = tid >> 3;
    uint packed = weights_u32[(ulong)token_id * 256ul + tid];
    float s = float(scales[(ulong)token_id * 32ul + grp]);
    float bi = float(biases[(ulong)token_id * 32ul + grp]);

    device float* dst = out_h + (ulong)b * (ulong)Q3_HIDDEN + (tid << 3);
    dst[0] = fma(float((packed >>  0) & 0xFu), s, bi);
    dst[1] = fma(float((packed >>  4) & 0xFu), s, bi);
    dst[2] = fma(float((packed >>  8) & 0xFu), s, bi);
    dst[3] = fma(float((packed >> 12) & 0xFu), s, bi);
    dst[4] = fma(float((packed >> 16) & 0xFu), s, bi);
    dst[5] = fma(float((packed >> 20) & 0xFu), s, bi);
    dst[6] = fma(float((packed >> 24) & 0xFu), s, bi);
    dst[7] = fma(float((packed >> 28) & 0xFu), s, bi);
}

// 11b. Batched RMSNorm: Grid = (B, 1, 1), threads = 256
kernel void q3_batch_rmsnorm_f32_bf16(
    device const float* x [[buffer(0)]],      // [B, 2048]
    device const bfloat* weight [[buffer(1)]],// [2048]
    device float* out [[buffer(2)]],          // [B, 2048]
    constant RmsNormParams& params [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const float* xb = x + (ulong)b * (ulong)params.dim;
    device float* ob = out + (ulong)b * (ulong)params.dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < params.dim; i += 256u) {
        float v = xb[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sums[8];
    uint lane = tid & 31u;
    uint sid = tid >> 5;
    if (lane == 0u) tg_sums[sid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float v = (tid < 8u) ? tg_sums[tid] : 0.0f;
        float total = simd_sum(v);
        if (tid == 0u) tg_sums[0] = rsqrt(total / float(params.dim) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_sums[0];
    for (uint i = tid; i < params.dim; i += 256u) {
        ob[i] = xb[i] * inv_rms * float(weight[i]);
    }
}

// 11b2. Indexed Final RMSNorm for selected logit tokens: Grid = (num_logits, 1, 1), threads = 256
kernel void q3_batch_final_rmsnorm_indexed(
    device const float* x [[buffer(0)]],          // [B, 2048]
    device const bfloat* weight [[buffer(1)]],    // [2048]
    device const uint* logit_indices [[buffer(2)]],// [num_logits]
    device float* out [[buffer(3)]],              // [num_logits, 2048]
    constant RmsNormParams& params [[buffer(4)]],
    uint j [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = logit_indices[j];
    device const float* xb = x + (ulong)b * (ulong)params.dim;
    device float* ob = out + (ulong)j * (ulong)params.dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < params.dim; i += 256u) {
        float v = xb[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sums[8];
    uint lane = tid & 31u;
    uint sid = tid >> 5;
    if (lane == 0u) tg_sums[sid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float v = (tid < 8u) ? tg_sums[tid] : 0.0f;
        float total = simd_sum(v);
        if (tid == 0u) tg_sums[0] = rsqrt(total / float(params.dim) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_sums[0];
    for (uint i = tid; i < params.dim; i += 256u) {
        ob[i] = xb[i] * inv_rms * float(weight[i]);
    }
}

// 11c. LOW-REGISTER High-Occupancy 4-Bit Affine Batched GEMM (1 row/sg x 4 tokens/tile!)
//      Half the register pressure of 2-row/sg -> MAX occupancy for C=2..8 concurrent decode!
//      Grid: (ceil(out_rows / 4), ceil(B / 4), 1), threadsPerThreadgroup = 128 (4 simdgroups).
kernel void q3_batch_gemm_q4(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],  // [B, in_cols]
    device float* y [[buffer(3)]],        // [B, y_stride]
    constant BatchGemmQ4Params& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.x * 4u + sid;
    if (row >= params.out_rows) return;
    ulong r0 = (ulong)row;

    uint b_base = tgid.y * 4u;
    uint n_tok = min(4u, params.batch_size - b_base);
    uint u4_per_row = params.in_cols >> 5;
    uint num_groups = params.in_cols >> 6;
    uint num_bursts = u4_per_row >> 5;
    ulong x_stride4 = (ulong)(params.in_cols >> 2);

    device const float4* xb0 = (device const float4*)x + (ulong)(b_base + 0u) * x_stride4;
    device const float4* xb1 = (device const float4*)x + (ulong)(b_base + min(1u, n_tok - 1u)) * x_stride4;
    device const float4* xb2 = (device const float4*)x + (ulong)(b_base + min(2u, n_tok - 1u)) * x_stride4;
    device const float4* xb3 = (device const float4*)x + (ulong)(b_base + min(3u, n_tok - 1u)) * x_stride4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint burst = 0u; burst < num_bursts; ++burst) {
        uint u4_idx = burst * 32u + lane;
        uint grp = u4_idx >> 1;

        uint4 w = weights_u32x4[r0 * u4_per_row + u4_idx];
        float2 sb = float2(sb2[r0 * num_groups + grp]);
        uint x_off = u4_idx << 3;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        #define STEP_1R4T(pw, j0, j1) do { \
            uint _a = (pw); \
            float4 _qa = float4(float(_a & 0xFu), float((_a >> 4) & 0xFu), float((_a >> 8) & 0xFu), float((_a >> 12) & 0xFu)); \
            float4 _qb = float4(float((_a >> 16) & 0xFu), float((_a >> 20) & 0xFu), float((_a >> 24) & 0xFu), float(_a >> 28)); \
            { float4 xa = xb0[x_off + (j0)], xb = xb0[x_off + (j1)]; \
              s0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
              q0 += dot(_qa, xa) + dot(_qb, xb); } \
            if (n_tok > 1u) { float4 xa = xb1[x_off + (j0)], xb = xb1[x_off + (j1)]; \
              s1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
              q1 += dot(_qa, xa) + dot(_qb, xb); } \
            if (n_tok > 2u) { float4 xa = xb2[x_off + (j0)], xb = xb2[x_off + (j1)]; \
              s2 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
              q2 += dot(_qa, xa) + dot(_qb, xb); } \
            if (n_tok > 3u) { float4 xa = xb3[x_off + (j0)], xb = xb3[x_off + (j1)]; \
              s3 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
              q3 += dot(_qa, xa) + dot(_qb, xb); } \
        } while (0)

        STEP_1R4T(w.x, 0, 1);
        STEP_1R4T(w.y, 2, 3);
        STEP_1R4T(w.z, 4, 5);
        STEP_1R4T(w.w, 6, 7);
        #undef STEP_1R4T

        a0 = fma(sb.x, q0, fma(sb.y, s0, a0));
        if (n_tok > 1u) a1 = fma(sb.x, q1, fma(sb.y, s1, a1));
        if (n_tok > 2u) a2 = fma(sb.x, q2, fma(sb.y, s2, a2));
        if (n_tok > 3u) a3 = fma(sb.x, q3, fma(sb.y, s3, a3));
    }

    #define STORE_1R(idx, val) do { \
        float _v = simd_sum((val)); \
        if (lane == 0u) { \
            ulong y_off = (ulong)(b_base + (idx)) * (ulong)params.y_stride + r0; \
            if (params.add_residual != 0u) y[y_off] += _v; else y[y_off] = _v; \
        } \
    } while (0)

    STORE_1R(0u, a0);
    if (n_tok > 1u) STORE_1R(1u, a1);
    if (n_tok > 2u) STORE_1R(2u, a2);
    if (n_tok > 3u) STORE_1R(3u, a3);
    #undef STORE_1R
}

// 11c2. M4 Max Hardware simdgroup_matrix 4-Bit Affine GEMM (BM=32, BN=32, BK=32)!
//       54 TFLOPS FP16->FP32 matrix multiply-accumulate for prefill B >= 8!
//       Grid: (ceil(out_rows / 32), ceil(B / 32), 1), threadsPerThreadgroup = 128 (4 simdgroups = 2x2 of 16x16).
kernel void q3_batch_gemm_q4_sgmm(
    device const uint* weights_u32 [[buffer(0)]], // [out_rows, in_cols / 8]
    device const bfloat2* sb2 [[buffer(1)]],      // [out_rows, in_cols / 64]
    device const float* x [[buffer(2)]],          // [B, in_cols]
    device float* y [[buffer(3)]],                // [B, y_stride]
    constant BatchGemmQ4Params& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 32u;
    uint b_base = tgid.y * 32u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 16u;

    threadgroup half As[32][40];
    threadgroup half Bs[32][40];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wn = tid >> 2;
    uint wk = tid & 3u;
    uint am = wn;
    uint ak = wk << 3;

    uint w_words_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    uint gr = min(row_base + wn, params.out_rows - 1u);
    bool b_in_bounds = (b_base + am < params.batch_size);
    device const float* x_row = x + (ulong)(b_in_bounds ? (b_base + am) : 0u) * (ulong)params.in_cols;

    for (uint k_base = 0u; k_base < params.in_cols; k_base += 32u) {
        if (b_in_bounds) {
            float4 v0 = *(device const float4*)(x_row + k_base + ak);
            float4 v1 = *(device const float4*)(x_row + k_base + ak + 4u);
            As[am][ak + 0u] = half(v0.x); As[am][ak + 1u] = half(v0.y);
            As[am][ak + 2u] = half(v0.z); As[am][ak + 3u] = half(v0.w);
            As[am][ak + 4u] = half(v1.x); As[am][ak + 5u] = half(v1.y);
            As[am][ak + 6u] = half(v1.z); As[am][ak + 7u] = half(v1.w);
        } else {
            for (uint i = 0u; i < 8u; ++i) As[am][ak + i] = half(0.0h);
        }

        uint p = weights_u32[(ulong)gr * (ulong)w_words_per_row + (ulong)(k_base >> 3) + (ulong)wk];
        float2 sb = float2(sb2[(ulong)gr * (ulong)num_groups + (ulong)(k_base >> 6)]);
        float s = sb.x, bi = sb.y;
        Bs[wn][ak + 0u] = half(fma(float((p >>  0) & 0xFu), s, bi));
        Bs[wn][ak + 1u] = half(fma(float((p >>  4) & 0xFu), s, bi));
        Bs[wn][ak + 2u] = half(fma(float((p >>  8) & 0xFu), s, bi));
        Bs[wn][ak + 3u] = half(fma(float((p >> 12) & 0xFu), s, bi));
        Bs[wn][ak + 4u] = half(fma(float((p >> 16) & 0xFu), s, bi));
        Bs[wn][ak + 5u] = half(fma(float((p >> 20) & 0xFu), s, bi));
        Bs[wn][ak + 6u] = half(fma(float((p >> 24) & 0xFu), s, bi));
        Bs[wn][ak + 7u] = half(fma(float((p >> 28) & 0xFu), s, bi));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][ks], 40, ulong2(0, 0), false);
            simdgroup_load(a1, &As[sg_m + 8u][ks], 40, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n + 0u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8u][ks], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][32];
    simdgroup_store(acc00, &Cs[sg_m + 0u][sg_n + 0u], 32, ulong2(0, 0), false);
    simdgroup_store(acc01, &Cs[sg_m + 0u][sg_n + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(acc10, &Cs[sg_m + 8u][sg_n + 0u], 32, ulong2(0, 0), false);
    simdgroup_store(acc11, &Cs[sg_m + 8u][sg_n + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 5;
        uint ln = idx & 31u;
        uint gm = b_base + lm;
        uint gn = row_base + ln;
        if (gm < params.batch_size && gn < params.out_rows) {
            ulong y_off = (ulong)gm * (ulong)params.y_stride + (ulong)gn;
            if (params.add_residual != 0u) y[y_off] += Cs[lm][ln];
            else y[y_off] = Cs[lm][ln];
        }
    }
}

// 11c3. M4 Max Hardware simdgroup_matrix 4-Bit GEMM for Small Batches B=2..8 (BM=8, BN=32, BK=64)!
//       BK=64 = 1 full Q4 group -> uint2 coalesced loads, HALF barriers, HALF sb2 loads, ONLY 5.7 KiB SRAM!
//       Grid: (ceil(out_rows / 32), ceil(B / 8), 1), threadsPerThreadgroup = 128 (4 simdgroups = 1x4 of 8x8).
kernel void q3_batch_gemm_q4_sgmm_m8(
    device const uint2* weights_u32x2 [[buffer(0)]], // [out_rows, in_cols / 16] uint2
    device const bfloat2* sb2 [[buffer(1)]],         // [out_rows, in_cols / 64]
    device const float* x [[buffer(2)]],             // [B, in_cols]
    device float* y [[buffer(3)]],                   // [B, y_stride]
    constant BatchGemmQ4Params& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 32u;
    uint b_base = tgid.y * 8u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint sg_n = sid * 8u;

    threadgroup half As[8][72];   // 1.15 KiB (64 + 8 pad)
    threadgroup half Bs[32][72];  // 4.61 KiB (64 + 8 pad)

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wn = tid >> 2;           // 0..31 (row inside BN=32)
    uint wk = tid & 3u;           // 0..3  (4 uint2s = 8 u32s = 64 weights!)
    uint bk = wk << 4;            // 0, 16, 32, 48

    // All 128 threads load As[8][64] (8 tokens x 16 float4s = 128 threads = EXACTLY 1 float4/thread!)
    uint am = tid >> 4;           // 0..7
    uint a_col = (tid & 15u) << 2;// 0, 4, .., 60
    bool b_in_bounds = (b_base + am < params.batch_size);
    device const float* x_row = x + (ulong)(b_in_bounds ? (b_base + am) : 0u) * (ulong)params.in_cols;

    uint u2_per_row = params.in_cols >> 4;
    uint num_groups = params.in_cols >> 6;
    uint gr = min(row_base + wn, params.out_rows - 1u);

    for (uint k_base = 0u; k_base < params.in_cols; k_base += 64u) {
        if (b_in_bounds) {
            float4 v = *(device const float4*)(x_row + k_base + a_col);
            As[am][a_col + 0u] = half(v.x); As[am][a_col + 1u] = half(v.y);
            As[am][a_col + 2u] = half(v.z); As[am][a_col + 3u] = half(v.w);
        } else {
            As[am][a_col + 0u] = 0.0h; As[am][a_col + 1u] = 0.0h;
            As[am][a_col + 2u] = 0.0h; As[am][a_col + 3u] = 0.0h;
        }

        uint2 p2 = weights_u32x2[(ulong)gr * (ulong)u2_per_row + (ulong)(k_base >> 4) + (ulong)wk];
        float2 sb = float2(sb2[(ulong)gr * (ulong)num_groups + (ulong)(k_base >> 6)]);
        float s = sb.x, bi = sb.y;
        uint p0 = p2.x, p1 = p2.y;
        Bs[wn][bk +  0u] = half(fma(float((p0 >>  0) & 0xFu), s, bi));
        Bs[wn][bk +  1u] = half(fma(float((p0 >>  4) & 0xFu), s, bi));
        Bs[wn][bk +  2u] = half(fma(float((p0 >>  8) & 0xFu), s, bi));
        Bs[wn][bk +  3u] = half(fma(float((p0 >> 12) & 0xFu), s, bi));
        Bs[wn][bk +  4u] = half(fma(float((p0 >> 16) & 0xFu), s, bi));
        Bs[wn][bk +  5u] = half(fma(float((p0 >> 20) & 0xFu), s, bi));
        Bs[wn][bk +  6u] = half(fma(float((p0 >> 24) & 0xFu), s, bi));
        Bs[wn][bk +  7u] = half(fma(float((p0 >> 28) & 0xFu), s, bi));
        Bs[wn][bk +  8u] = half(fma(float((p1 >>  0) & 0xFu), s, bi));
        Bs[wn][bk +  9u] = half(fma(float((p1 >>  4) & 0xFu), s, bi));
        Bs[wn][bk + 10u] = half(fma(float((p1 >>  8) & 0xFu), s, bi));
        Bs[wn][bk + 11u] = half(fma(float((p1 >> 12) & 0xFu), s, bi));
        Bs[wn][bk + 12u] = half(fma(float((p1 >> 16) & 0xFu), s, bi));
        Bs[wn][bk + 13u] = half(fma(float((p1 >> 20) & 0xFu), s, bi));
        Bs[wn][bk + 14u] = half(fma(float((p1 >> 24) & 0xFu), s, bi));
        Bs[wn][bk + 15u] = half(fma(float((p1 >> 28) & 0xFu), s, bi));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, &As[0][ks], 72, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n][ks], 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[8][32];
    simdgroup_store(acc, &Cs[0][sg_n], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint lm = idx >> 5;
        uint ln = idx & 31u;
        uint gm = b_base + lm;
        uint gn = row_base + ln;
        if (gm < params.batch_size && gn < params.out_rows) {
            ulong y_off = (ulong)gm * (ulong)params.y_stride + (ulong)gn;
            if (params.add_residual != 0u) y[y_off] += Cs[lm][ln];
            else y[y_off] = Cs[lm][ln];
        }
    }
}

// 11d. Batched Register-Only QK-Norm + Precomputed NeoX RoPE + Paged BF16 KV Append!
//      Also writes pre-scaled half Q into contiguous [4 KV heads, B, 8 Q heads, 128] for zero-Qs-SRAM FlashAttention!
kernel void q3_batch_qk_rope_kv_append(
    device float* batch_qkv [[buffer(0)]],        // [B, 5120] (Q[4096], K[512], V[512])
    device const bfloat* q_norm_w [[buffer(1)]],  // [128]
    device const bfloat* k_norm_w [[buffer(2)]],  // [128]
    device const float2* batch_rope_cs [[buffer(3)]], // [B, 64] (cos, sin)
    device const uint* positions [[buffer(4)]],   // [B]
    device const uint* seq_ids [[buffer(5)]],     // [B]
    device const uint* seq_page_tables [[buffer(6)]], // [max_seqs, max_blocks_per_seq]
    device bfloat* k_cache [[buffer(7)]],         // [48, 4, num_blocks, 16, 128]
    device bfloat* v_cache [[buffer(8)]],         // [48, 4, num_blocks, 16, 128]
    constant BatchQkRopeParams& params [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint head = tgid.x;
    uint b = tgid.y;
    device float* qkv = batch_qkv + (ulong)b * 5120ul;
    device const float2* rope_cs = batch_rope_cs + (ulong)b * 64ul;
    float2 cs0 = rope_cs[lane * 2u];
    float2 cs1 = rope_cs[lane * 2u + 1u];

    if (head < Q3_Q_HEADS) {
        const float q_scale_log2e = params.scale * 1.4426950408889634f;
        device float2* q2 = (device float2*)(qkv + head * Q3_HEAD_DIM);
        device const bfloat2* qn2 = (device const bfloat2*)q_norm_w;
        float2 q_lo = q2[lane];
        float2 q_hi = q2[lane + 32u];
        float q_sq = simd_sum(dot(q_lo, q_lo) + dot(q_hi, q_hi));
        float inv_q = rsqrt(q_sq * (1.0f / 128.0f) + params.rms_eps);
        q_lo *= inv_q * float2(qn2[lane]);
        q_hi *= inv_q * float2(qn2[lane + 32u]);

        float2 r_lo = float2(q_lo.x * cs0.x - q_hi.x * cs0.y,
                             q_lo.y * cs1.x - q_hi.y * cs1.y) * q_scale_log2e;
        float2 r_hi = float2(q_hi.x * cs0.x + q_lo.x * cs0.y,
                             q_hi.y * cs1.x + q_lo.y * cs1.y) * q_scale_log2e;
        q2[lane]       = r_lo;
        q2[lane + 32u] = r_hi;
    } else {
        uint kvh = head - Q3_Q_HEADS;
        device const float2* k2 = (device const float2*)(qkv + 4096ul + kvh * Q3_HEAD_DIM);
        device const float2* v2 = (device const float2*)(qkv + 4608ul + kvh * Q3_HEAD_DIM);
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

        uint pos = positions[b];
        uint seq_id = seq_ids[b];
        device const uint* pt = seq_page_tables + (ulong)seq_id * (ulong)params.max_blocks_per_seq;
        uint blk = pt[pos >> Q3_KV_BLOCK_SHIFT];
        ulong phys_slot = ((ulong)blk << Q3_KV_BLOCK_SHIFT) | (ulong)(pos & (Q3_KV_BLOCK_SIZE - 1u));
        ulong kv_pos = (((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len + phys_slot) * (ulong)Q3_HEAD_DIM;

        *(device bfloat2*)(k_cache + kv_pos + lane * 2u) = k_rot_lo;
        *(device bfloat2*)(k_cache + kv_pos + 64u + lane * 2u) = k_rot_hi;
        *(device bfloat2*)(v_cache + kv_pos + lane * 2u) = v_bf_lo;
        *(device bfloat2*)(v_cache + kv_pos + 64u + lane * 2u) = v_bf_hi;
    }
}

// 11e. GQA-GROUPED 4-Token-Tiled Causal Paged FlashAttention + Optional Split-KV!
//      Grid: (4 KV heads, ceil(B / 4), num_splits), threadsPerThreadgroup = 256 (8 simdgroups = ALL 8 Q HEADS!).
//      Loads each 16-token KV block ONCE into 8 KiB SRAM and scores 8 Q heads x 4 query tokens = 32 Q vectors!
kernel void q3_batch_prefill_gqa_attn(
    device const float* batch_qkv [[buffer(0)]],      // [B, 5120]
    device const uint* positions [[buffer(1)]],       // [B]
    device const uint* seq_page_table [[buffer(2)]],  // [max_blocks]
    device const bfloat* k_cache [[buffer(3)]],       // [48, 4, num_blocks, 16, 128]
    device const bfloat* v_cache [[buffer(4)]],       // [48, 4, num_blocks, 16, 128]
    device float* batch_attn_out [[buffer(5)]],       // [B, 4096]
    device float* split_m [[buffer(6)]],              // [B, 32, 16]
    device float* split_l [[buffer(7)]],              // [B, 32, 16]
    device float* split_o [[buffer(8)]],              // [B, 32, 16, 128]
    constant BatchAttnParams& params [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;
    uint b_base = tgid.y * 4u;
    uint split_idx = tgid.z;
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint qh = kvh * Q3_GQA_RATIO + sid;
    uint n_tok = min(4u, params.batch_size - b_base);

    uint pos0 = positions[b_base + 0u];
    uint pos1 = (n_tok > 1u) ? positions[b_base + 1u] : pos0;
    uint pos2 = (n_tok > 2u) ? positions[b_base + 2u] : pos0;
    uint pos3 = (n_tok > 3u) ? positions[b_base + 3u] : pos0;
    uint tile_max_pos = max(max(pos0, pos1), max(pos2, pos3));
    uint total_kv = tile_max_pos + 1u;

    ulong q_off = (ulong)(qh * Q3_HEAD_DIM + lane * 4u);
    float4 q0 = *(device const float4*)(batch_qkv + (ulong)(b_base + 0u) * 5120ul + q_off);
    float4 q1 = (n_tok > 1u) ? *(device const float4*)(batch_qkv + (ulong)(b_base + 1u) * 5120ul + q_off) : float4(0.0f);
    float4 q2 = (n_tok > 2u) ? *(device const float4*)(batch_qkv + (ulong)(b_base + 2u) * 5120ul + q_off) : float4(0.0f);
    float4 q3 = (n_tok > 3u) ? *(device const float4*)(batch_qkv + (ulong)(b_base + 3u) * 5120ul + q_off) : float4(0.0f);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    threadgroup bfloat4 tg_k[16][32];
    threadgroup bfloat4 tg_v[16][32];

    uint total_blocks = (total_kv + Q3_KV_BLOCK_SIZE - 1u) >> Q3_KV_BLOCK_SHIFT;
    uint blocks_per_split = (total_blocks + params.num_splits - 1u) / params.num_splits;
    uint blk_start = split_idx * blocks_per_split;
    uint blk_end = min(total_blocks, blk_start + blocks_per_split);

    ulong lane_kv_base = ((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u);

    #define UPDATE_Q(qv, mv, lv, ov) do { \
        float _s = simd_sum(dot((qv), k4)); \
        float _mn = max((mv), _s); \
        float _al = exp2((mv) - _mn); \
        float _p = exp2(_s - _mn); \
        (ov) = (ov) * _al + v4 * _p; \
        (lv) = (lv) * _al + _p; \
        (mv) = _mn; \
    } while (0)

    for (uint bi = blk_start; bi < blk_end; ++bi) {
        uint phys_blk = seq_page_table[bi];
        uint kv_t0 = bi << Q3_KV_BLOCK_SHIFT;
        uint n_in_blk = min((uint)Q3_KV_BLOCK_SIZE, total_kv - kv_t0);
        ulong blk_base = lane_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;

        if (sid < n_in_blk) {
            ulong idx0 = blk_base + (ulong)sid * (ulong)Q3_HEAD_DIM;
            tg_k[sid][lane] = *(device const bfloat4*)(k_cache + idx0);
            tg_v[sid][lane] = *(device const bfloat4*)(v_cache + idx0);
        }
        if (sid + 8u < n_in_blk) {
            ulong idx1 = blk_base + (ulong)(sid + 8u) * (ulong)Q3_HEAD_DIM;
            tg_k[sid + 8u][lane] = *(device const bfloat4*)(k_cache + idx1);
            tg_v[sid + 8u][lane] = *(device const bfloat4*)(v_cache + idx1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kv_t0 + 15u <= pos0 && n_in_blk == 16u) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                float4 k4 = float4(tg_k[j][lane]);
                float4 v4 = float4(tg_v[j][lane]);
                UPDATE_Q(q0, m0, l0, o0);
                if (n_tok > 1u) UPDATE_Q(q1, m1, l1, o1);
                if (n_tok > 2u) UPDATE_Q(q2, m2, l2, o2);
                if (n_tok > 3u) UPDATE_Q(q3, m3, l3, o3);
            }
        } else {
            for (uint j = 0u; j < n_in_blk; ++j) {
                uint t_kv = kv_t0 + j;
                float4 k4 = float4(tg_k[j][lane]);
                float4 v4 = float4(tg_v[j][lane]);
                if (t_kv <= pos0) UPDATE_Q(q0, m0, l0, o0);
                if (n_tok > 1u && t_kv <= pos1) UPDATE_Q(q1, m1, l1, o1);
                if (n_tok > 2u && t_kv <= pos2) UPDATE_Q(q2, m2, l2, o2);
                if (n_tok > 3u && t_kv <= pos3) UPDATE_Q(q3, m3, l3, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef UPDATE_Q

    if (params.num_splits == 1u) {
        *(device float4*)(batch_attn_out + (ulong)(b_base + 0u) * 4096ul + q_off) = o0 * (1.0f / l0);
        if (n_tok > 1u) *(device float4*)(batch_attn_out + (ulong)(b_base + 1u) * 4096ul + q_off) = o1 * (1.0f / l1);
        if (n_tok > 2u) *(device float4*)(batch_attn_out + (ulong)(b_base + 2u) * 4096ul + q_off) = o2 * (1.0f / l2);
        if (n_tok > 3u) *(device float4*)(batch_attn_out + (ulong)(b_base + 3u) * 4096ul + q_off) = o3 * (1.0f / l3);
    } else {
        #define STORE_SPLIT(ti, mv, lv, ov) do { \
            uint _idx = ((b_base + (ti)) * 32u + qh) * 16u + split_idx; \
            if (lane == 0u) { split_m[_idx] = (mv); split_l[_idx] = (lv); } \
            *(device float4*)(split_o + (ulong)_idx * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u)) = (ov); \
        } while (0)
        STORE_SPLIT(0u, m0, l0, o0);
        if (n_tok > 1u) STORE_SPLIT(1u, m1, l1, o1);
        if (n_tok > 2u) STORE_SPLIT(2u, m2, l2, o2);
        if (n_tok > 3u) STORE_SPLIT(3u, m3, l3, o3);
        #undef STORE_SPLIT
    }
}

// 11e2. 2-BARRIER 31 KiB SRAM Hardware simdgroup_matrix GQA FlashAttention (TQ=8 x 8 Q heads = 64 Q rows/TG!)
//       Loads K[16][128] AND V[16][128] together in ONE coalesced pass -> ONLY 2 barriers per 16 KV tokens!
//       Qs[64][128] in SRAM + register-resident O[16] + ZERO sc[16] spill!
//       Grid: (4 KV heads, ceil(B / 8), num_splits), threads = 256.
kernel void q3_batch_prefill_gqa_sgmm(
    device const float* batch_qkv [[buffer(0)]],      // [B, 5120]
    device const uint* positions [[buffer(1)]],       // [B]
    device const uint* seq_page_table [[buffer(2)]],  // [max_blocks]
    device const bfloat* k_cache [[buffer(3)]],       // [48, 4, num_blocks, 16, 128]
    device const bfloat* v_cache [[buffer(4)]],       // [48, 4, num_blocks, 16, 128]
    device float* batch_attn_out [[buffer(5)]],       // [B, 4096]
    device float* split_m [[buffer(6)]],              // [B, 32, 16]
    device float* split_l [[buffer(7)]],              // [B, 32, 16]
    device float* split_o [[buffer(8)]],              // [B, 32, 16, 128]
    constant BatchAttnParams& params [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;
    uint b_base = tgid.y * 8u;
    uint split_idx = tgid.z;
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint n_tok = min(8u, params.batch_size - b_base);
    bool tok_valid = (sid < n_tok);
    uint my_pos = tok_valid ? positions[b_base + sid] : 0u;
    uint tile_max_pos = positions[b_base + n_tok - 1u];
    uint total_kv = tile_max_pos + 1u;

    // 27.75 KiB SRAM with +8 bank-conflict-free padding on BOTH Qs and KVs!
    threadgroup half  Qs[64][136];    // 17.4 KiB
    threadgroup half  KVs[16][136];   //  4.35 KiB (reused K then V)
    threadgroup float Ss[8][8][16];   //  4.00 KiB
    threadgroup half  Ps[8][8][16];   //  2.00 KiB
    threadgroup float m_cur[64];
    threadgroup float l_cur[64];

    for (uint idx = tid; idx < 2048u; idx += 256u) {
        uint row64 = idx >> 5;
        uint col4 = (idx & 31u) << 2;
        uint ti = row64 >> 3;
        uint q_sub = row64 & 7u;
        if (ti < n_tok) {
            uint qh = kvh * Q3_GQA_RATIO + q_sub;
            float4 qv = *(device const float4*)(batch_qkv + (ulong)(b_base + ti) * 5120ul + (ulong)(qh * Q3_HEAD_DIM + col4));
            Qs[row64][col4 + 0u] = half(qv.x); Qs[row64][col4 + 1u] = half(qv.y);
            Qs[row64][col4 + 2u] = half(qv.z); Qs[row64][col4 + 3u] = half(qv.w);
        } else {
            Qs[row64][col4 + 0u] = 0.0h; Qs[row64][col4 + 1u] = 0.0h;
            Qs[row64][col4 + 2u] = 0.0h; Qs[row64][col4 + 3u] = 0.0h;
        }
    }
    if (tid < 64u) {
        m_cur[tid] = -1e30f;
        l_cur[tid] = 0.0f;
    }

    simdgroup_float8x8 O[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_blocks = (total_kv + Q3_KV_BLOCK_SIZE - 1u) >> Q3_KV_BLOCK_SHIFT;
    uint blocks_per_split = (total_blocks + params.num_splits - 1u) / params.num_splits;
    uint blk_start = split_idx * blocks_per_split;
    uint blk_end = min(total_blocks, blk_start + blocks_per_split);

    ulong head_kv_base = ((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len * (ulong)Q3_HEAD_DIM;
    uint q_row_base = sid * 8u;

    for (uint bi = blk_start; bi < blk_end; ++bi) {
        uint phys_blk = seq_page_table[bi];
        uint kv_t0 = bi << Q3_KV_BLOCK_SHIFT;
        uint n_in_blk = min((uint)Q3_KV_BLOCK_SIZE, total_kv - kv_t0);
        ulong blk_base = head_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;

        for (uint idx = tid; idx < 512u; idx += 256u) {
            uint row16 = idx >> 5;
            uint col4 = (idx & 31u) << 2;
            if (row16 < n_in_blk) {
                float4 kv = float4(*(device const bfloat4*)(k_cache + blk_base + (ulong)row16 * 128ul + col4));
                KVs[row16][col4 + 0u] = half(kv.x); KVs[row16][col4 + 1u] = half(kv.y);
                KVs[row16][col4 + 2u] = half(kv.z); KVs[row16][col4 + 3u] = half(kv.w);
            } else {
                KVs[row16][col4 + 0u] = 0.0h; KVs[row16][col4 + 1u] = 0.0h;
                KVs[row16][col4 + 2u] = 0.0h; KVs[row16][col4 + 3u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_active = false;
        bool need_rescale = false;
        if (tok_valid && kv_t0 <= my_pos) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 8u) {
                simdgroup_half8x8 qm, k0, k1;
                simdgroup_load(qm, &Qs[q_row_base][d], 136, ulong2(0, 0), false);
                simdgroup_load(k0, &KVs[0][d], 136, ulong2(0, 0), true);
                simdgroup_load(k1, &KVs[8][d], 136, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qm, k0, s0);
                simdgroup_multiply_accumulate(s1, qm, k1, s1);
            }
            simdgroup_store(s0, &Ss[sid][0][0], 16, ulong2(0, 0), false);
            simdgroup_store(s1, &Ss[sid][0][8], 16, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float al_me = 1.0f;
            if (lane < 8u) {
                uint r = lane;
                uint g_idx = q_row_base + r;
                uint valid_c = min(n_in_blk, my_pos + 1u - kv_t0);
                float m_blk = -1e30f;
                for (uint c = 0u; c < valid_c; ++c) {
                    m_blk = max(m_blk, Ss[sid][r][c]);
                }
                float m_old = m_cur[g_idx];
                float m_new = max(m_old, m_blk);
                al_me = (l_cur[g_idx] > 0.0f) ? exp2(m_old - m_new) : 0.0f;
                float l_blk = 0.0f;
                for (uint c = 0u; c < 16u; ++c) {
                    float p = (c < valid_c) ? exp2(Ss[sid][r][c] - m_new) : 0.0f;
                    l_blk += p;
                    Ps[sid][r][c] = half(p);
                }
                m_cur[g_idx] = m_new;
                l_cur[g_idx] = l_cur[g_idx] * al_me + l_blk;
                for (uint c = 0u; c < 8u; ++c) {
                    Ss[sid][r][c] = (c == r) ? al_me : 0.0f;
                }
            }
            any_active = true;
            need_rescale = simd_any(lane < 8u && al_me != 1.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 512u; idx += 256u) {
            uint row16 = idx >> 5;
            uint col4 = (idx & 31u) << 2;
            if (row16 < n_in_blk) {
                float4 vv = float4(*(device const bfloat4*)(v_cache + blk_base + (ulong)row16 * 128ul + col4));
                KVs[row16][col4 + 0u] = half(vv.x); KVs[row16][col4 + 1u] = half(vv.y);
                KVs[row16][col4 + 2u] = half(vv.z); KVs[row16][col4 + 3u] = half(vv.w);
            } else {
                KVs[row16][col4 + 0u] = 0.0h; KVs[row16][col4 + 1u] = 0.0h;
                KVs[row16][col4 + 2u] = 0.0h; KVs[row16][col4 + 3u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_active) {
            if (need_rescale) {
                simdgroup_float8x8 d_mat;
                simdgroup_load(d_mat, &Ss[sid][0][0], 16, ulong2(0, 0), false);
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    simdgroup_multiply(O[i], d_mat, O[i]);
                }
            }
            simdgroup_half8x8 p0, p1;
            simdgroup_load(p0, &Ps[sid][0][0], 16, ulong2(0, 0), false);
            simdgroup_load(p1, &Ps[sid][0][8], 16, ulong2(0, 0), false);
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint d = i * 8u;
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, &KVs[0][d], 136, ulong2(0, 0), false);
                simdgroup_load(v1, &KVs[8][d], 136, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O[i], p0, v0, O[i]);
                simdgroup_multiply_accumulate(O[i], p1, v1, O[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilogue
    if (tok_valid) {
        if (params.num_splits > 1u && lane < 8u) {
            uint qh = kvh * Q3_GQA_RATIO + lane;
            uint out_idx = ((b_base + sid) * 32u + qh) * 16u + split_idx;
            split_m[out_idx] = m_cur[q_row_base + lane];
            split_l[out_idx] = l_cur[q_row_base + lane];
        }
        uint r_lane = lane >> 2;
        uint c_lane = (lane & 3u) << 2;
        uint qh = kvh * Q3_GQA_RATIO + r_lane;
        float inv_l = (params.num_splits == 1u) ? (1.0f / l_cur[q_row_base + r_lane]) : 1.0f;

        for (uint p = 0u; p < 8u; ++p) {
            simdgroup_store(O[p * 2u + 0u], &Ss[sid][0][0], 16, ulong2(0, 0), false);
            simdgroup_store(O[p * 2u + 1u], &Ss[sid][0][8], 16, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float4 ov = float4(Ss[sid][r_lane][c_lane + 0u], Ss[sid][r_lane][c_lane + 1u],
                               Ss[sid][r_lane][c_lane + 2u], Ss[sid][r_lane][c_lane + 3u]) * inv_l;
            uint d_out = p * 16u + c_lane;
            if (params.num_splits == 1u) {
                *(device float4*)(batch_attn_out + (ulong)(b_base + sid) * 4096ul + (ulong)(qh * Q3_HEAD_DIM + d_out)) = ov;
            } else {
                uint out_idx = ((b_base + sid) * 32u + qh) * 16u + split_idx;
                *(device float4*)(split_o + (ulong)out_idx * (ulong)Q3_HEAD_DIM + (ulong)d_out) = ov;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 11f. Block-Aligned 16-Token Unrolled Multi-Sequence GQA-Grouped Split-KV Paged FlashDecoding!
//      Grid: (4 KV heads, num_splits <= 16, B), threadsPerThreadgroup = 256 (8 simdgroups = 8 Q heads!).
kernel void q3_batch_decode_gqa_splitkv(
    device const float* batch_qkv [[buffer(0)]],      // [B, 5120]
    device const uint* positions [[buffer(1)]],       // [B]
    device const uint* seq_ids [[buffer(2)]],         // [B]
    device const uint* seq_page_tables [[buffer(3)]], // [max_seqs, max_blocks_per_seq]
    device const bfloat* k_cache [[buffer(4)]],       // [48, 4, num_blocks, 16, 128]
    device const bfloat* v_cache [[buffer(5)]],       // [48, 4, num_blocks, 16, 128]
    device float* split_m [[buffer(6)]],              // [B, 32, 16]
    device float* split_l [[buffer(7)]],              // [B, 32, 16]
    device float* split_o [[buffer(8)]],              // [B, 32, 16, 128]
    constant BatchAttnParams& params [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;
    uint split_idx = tgid.y;
    uint b = tgid.z;
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint qh = kvh * Q3_GQA_RATIO + sid;

    uint pos = positions[b];
    uint total_kv = pos + 1u;
    uint seq_id = seq_ids[b];
    device const uint* pt = seq_page_tables + (ulong)seq_id * (ulong)params.max_blocks_per_seq;

    float4 q4 = *(device const float4*)(batch_qkv + (ulong)b * 5120ul + (ulong)(qh * Q3_HEAD_DIM + lane * 4u));

    threadgroup bfloat4 tg_k[16][32];
    threadgroup bfloat4 tg_v[16][32];

    uint full_blocks = total_kv >> Q3_KV_BLOCK_SHIFT;
    uint tail_tokens = total_kv & (Q3_KV_BLOCK_SIZE - 1u);
    uint blocks_per_split = (full_blocks + params.num_splits - 1u) / params.num_splits;
    uint blk_start = split_idx * blocks_per_split;
    uint blk_end = min(full_blocks, blk_start + blocks_per_split);

    ulong lane_kv_base = ((ulong)params.layer_idx * (ulong)Q3_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u);

    float m_local = -1e30f;
    float l_local = 0.0f;
    float4 o4 = float4(0.0f);

    for (uint bi = blk_start; bi < blk_end; ++bi) {
        uint phys_blk = pt[bi];
        ulong blk_base = lane_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;
        ulong idx0 = blk_base + (ulong)sid * (ulong)Q3_HEAD_DIM;
        ulong idx1 = blk_base + (ulong)(sid + 8u) * (ulong)Q3_HEAD_DIM;
        tg_k[sid][lane]      = *(device const bfloat4*)(k_cache + idx0);
        tg_v[sid][lane]      = *(device const bfloat4*)(v_cache + idx0);
        tg_k[sid + 8u][lane] = *(device const bfloat4*)(k_cache + idx1);
        tg_v[sid + 8u][lane] = *(device const bfloat4*)(v_cache + idx1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            float4 k4 = float4(tg_k[j][lane]);
            float4 v4 = float4(tg_v[j][lane]);
            float score = simd_sum(dot(q4, k4));
            float m_new = max(m_local, score);
            float alpha = exp2(m_local - m_new);
            float p = exp2(score - m_new);
            o4 = o4 * alpha + v4 * p;
            l_local = l_local * alpha + p;
            m_local = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split_idx == 0u && tail_tokens > 0u) {
        uint phys_blk = pt[full_blocks];
        ulong blk_base = lane_kv_base + ((ulong)phys_blk << Q3_KV_BLOCK_SHIFT) * (ulong)Q3_HEAD_DIM;
        if (sid < tail_tokens) {
            ulong idx0 = blk_base + (ulong)sid * (ulong)Q3_HEAD_DIM;
            tg_k[sid][lane] = *(device const bfloat4*)(k_cache + idx0);
            tg_v[sid][lane] = *(device const bfloat4*)(v_cache + idx0);
        }
        if (sid + 8u < tail_tokens) {
            ulong idx1 = blk_base + (ulong)(sid + 8u) * (ulong)Q3_HEAD_DIM;
            tg_k[sid + 8u][lane] = *(device const bfloat4*)(k_cache + idx1);
            tg_v[sid + 8u][lane] = *(device const bfloat4*)(v_cache + idx1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < tail_tokens; ++j) {
            float4 k4 = float4(tg_k[j][lane]);
            float4 v4 = float4(tg_v[j][lane]);
            float score = simd_sum(dot(q4, k4));
            float m_new = max(m_local, score);
            float alpha = exp2(m_local - m_new);
            float p = exp2(score - m_new);
            o4 = o4 * alpha + v4 * p;
            l_local = l_local * alpha + p;
            m_local = m_new;
        }
    }

    uint out_idx = (b * 32u + qh) * 16u + split_idx;
    if (lane == 0u) {
        split_m[out_idx] = m_local;
        split_l[out_idx] = l_local;
    }
    *(device float4*)(split_o + (ulong)out_idx * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u)) = o4;
}

kernel void q3_batch_decode_gqa_reduce(
    device const float* split_m [[buffer(0)]],   // [B, 32, 16]
    device const float* split_l [[buffer(1)]],   // [B, 32, 16]
    device const float* split_o [[buffer(2)]],   // [B, 32, 16, 128]
    device float* batch_attn_out [[buffer(3)]],  // [B, 4096]
    constant BatchAttnParams& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint b = tgid.y;
    uint base = (b * 32u + qh) * 16u;

    float m_global = -1e30f;
    for (uint s = 0u; s < params.num_splits; ++s) {
        if (split_l[base + s] > 0.0f) {
            m_global = max(m_global, split_m[base + s]);
        }
    }
    float l_global = 0.0f;
    float4 o_global = float4(0.0f);
    for (uint s = 0u; s < params.num_splits; ++s) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float w = exp2(split_m[base + s] - m_global);
            l_global += ls * w;
            o_global += *(device const float4*)(split_o + (ulong)(base + s) * (ulong)Q3_HEAD_DIM + (ulong)(lane * 4u)) * w;
        }
    }
    *(device float4*)(batch_attn_out + (ulong)b * 4096ul + (ulong)(qh * Q3_HEAD_DIM + lane * 4u)) = o_global * (1.0f / l_global);
}

// 11g. Batched 8-bit Router GEMM (reads 8-bit router weights ONCE per 8-token tile!)
//      Grid: (128 experts, ceil(B / 8), 1), threadsPerThreadgroup = 128 (4 simdgroups split-K=4).
kernel void q3_batch_router_q8(
    device const uint4* gate_w_u32x4 [[buffer(0)]], // [128, 128] uint4
    device const bfloat2* gate_sb2 [[buffer(1)]],   // [128, 32] bfloat2
    device const float* batch_h_norm [[buffer(2)]], // [B, 2048]
    device float* batch_router_logits [[buffer(3)]],// [B, 128]
    constant uint& batch_size [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    uint b_base = tgid.y * 8u;
    uint n_tok = min(8u, batch_size - b_base);
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    uint u4_idx = sid * 32u + lane;
    uint4 w = gate_w_u32x4[(ulong)e * 128ul + u4_idx];
    float4 fw0 = float4(as_type<uchar4>(w.x));
    float4 fw1 = float4(as_type<uchar4>(w.y));
    float4 fw2 = float4(as_type<uchar4>(w.z));
    float4 fw3 = float4(as_type<uchar4>(w.w));
    float2 sb = float2(gate_sb2[e * 32u + (u4_idx >> 2)]);

    uint base = u4_idx << 2;
    device const float4* h4_base = (device const float4*)batch_h_norm + (ulong)b_base * 512ul;

    threadgroup float tg_parts[8][4];
    for (uint t = 0u; t < n_tok; ++t) {
        device const float4* x4 = h4_base + (ulong)t * 512ul + base;
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
        float sum_x = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w))
                    + ((xv2.x + xv2.y) + (xv2.z + xv2.w)) + ((xv3.x + xv3.y) + (xv3.z + xv3.w));
        float qx = dot(fw0, xv0) + dot(fw1, xv1) + dot(fw2, xv2) + dot(fw3, xv3);
        float part = simd_sum(fma(sb.x, qx, sb.y * sum_x));
        if (lane == 0u) tg_parts[t][sid] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_tok) {
        batch_router_logits[(ulong)(b_base + tid) * 128ul + e] =
            (tg_parts[tid][0] + tg_parts[tid][1]) + (tg_parts[tid][2] + tg_parts[tid][3]);
    }
}

// 11h. Batched Top-8 Selection: Grid = (B, 1, 1), threads = 32 (exact parity with C=1!)
kernel void q3_batch_router_topk8(
    device const float4* batch_router_logits4 [[buffer(0)]], // [B, 32] float4
    device uint* batch_topk_ids [[buffer(1)]],               // [B, 8]
    device float* batch_topk_weights [[buffer(2)]],          // [B, 8]
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    simd_router_topk_fast(
        batch_router_logits4 + (ulong)b * 32ul,
        lane,
        0u,
        true,
        batch_topk_ids + (ulong)b * 8ul,
        batch_topk_weights + (ulong)b * 8ul);
}

// 11i. Deterministic Zero-Atomic Expert Bucket Sort + Compact Active Expert List!
//      Grid = (1, 1, 1), threads = 128 (1 per expert!)
//      Writes active_experts[0..num_active-1] and active_experts[128] = num_active!
kernel void q3_batch_route_bucket(
    device const uint* batch_topk_ids [[buffer(0)]],      // [B * 8]
    device const float* batch_topk_weights [[buffer(1)]], // [B * 8]
    device uint* expert_counts [[buffer(2)]],             // [128]
    device uint* expert_offsets [[buffer(3)]],            // [129]
    device uint* sorted_tok [[buffer(4)]],                // [B * 8]
    device uint* sorted_slot [[buffer(5)]],               // [B * 8]
    device float* sorted_weight [[buffer(6)]],            // [B * 8]
    constant uint& batch_size [[buffer(7)]],
    device uint* active_experts [[buffer(8)]],            // [129]: [0..num_active-1], [128]=num_active
    uint e [[thread_index_in_threadgroup]])
{
    uint total = batch_size * Q3_TOP_K;
    uint count = 0u;
    for (uint i = 0u; i < total; ++i) {
        if (batch_topk_ids[i] == e) count += 1u;
    }
    expert_counts[e] = count;

    uint sid = e >> 5;
    uint lane = e & 31u;

    // Exclusive prefix sum of `count` -> `expert_offsets`
    uint sg_excl = simd_prefix_exclusive_sum(count);
    uint sg_tot = simd_sum(count);
    threadgroup uint sg_totals[4];
    if (lane == 0u) sg_totals[sid] = sg_tot;

    // Exclusive prefix sum of `is_active` -> compact `active_experts` list!
    uint is_act = (count > 0u) ? 1u : 0u;
    uint act_excl = simd_prefix_exclusive_sum(is_act);
    uint act_tot = simd_sum(is_act);
    threadgroup uint act_totals[4];
    if (lane == 0u) act_totals[sid] = act_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = sg_excl;
    uint act_idx = act_excl;
    for (uint s = 0u; s < sid; ++s) {
        base += sg_totals[s];
        act_idx += act_totals[s];
    }
    expert_offsets[e] = base;
    if (e == 127u) {
        expert_offsets[128] = total;
        active_experts[128] = act_idx + is_act;
    }
    if (is_act != 0u) {
        active_experts[act_idx] = e;
    }

    uint cur = base;
    for (uint i = 0u; i < total; ++i) {
        if (batch_topk_ids[i] == e) {
            sorted_tok[cur] = i >> 3;
            sorted_slot[cur] = i & 7u;
            sorted_weight[cur] = batch_topk_weights[i];
            cur += 1u;
        }
    }
}

// 11j. Grouped Batched MoE Gate+Up+SiLU (count==1 fast path @ 483 GB/s + low-reg multi-token!)
//      Grid: (768 / 4 = 192, min(128, B*8), 1), threadsPerThreadgroup = 128 (4 simdgroups = 4 rows).
kernel void q3_batch_moe_gate_up_q4(
    device const uint4* gu_w_u32x4 [[buffer(0)]], // [128, 1536, 64] uint4
    device const bfloat2* gu_sb2 [[buffer(1)]],   // [128, 1536, 32] bfloat2
    device const float* batch_h_norm [[buffer(2)]],// [B, 2048]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device float* batch_moe_act [[buffer(6)]],    // [B * 8, 768] (ordered by sorted_idx!)
    device const uint* active_experts [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_active = active_experts[128];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint out_row = tgid.x * 4u + sid;

    ulong wr0 = ((ulong)expert * (ulong)Q3_MOE_INTER + (ulong)out_row) * 2ul;
    ulong wr1 = wr0 + 1ul;
    device const float4* h4_all = (device const float4*)batch_h_norm;

    if (count == 1u) {
        device const float4* x0 = h4_all + (ulong)sorted_tok[base_idx] * 512ul;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint u4_idx = half_i * 32u + lane;
            uint grp = u4_idx >> 1;
            uint4 w0 = gu_w_u32x4[wr0 * 64ul + u4_idx];
            uint4 w1 = gu_w_u32x4[wr1 * 64ul + u4_idx];
            device const float4* x4 = x0 + (u4_idx << 3);
            float q0 = 0.0f, q1 = 0.0f, sum_x = 0.0f;
            #define GU1_STEP(wa, wb, j0, j1) do { \
                float4 xa = x4[(j0)], xb = x4[(j1)]; \
                sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
                q0 += q4_word_dot((wa), xa, xb); \
                q1 += q4_word_dot((wb), xa, xb); \
            } while (0)
            GU1_STEP(w0.x, w1.x, 0, 1);
            GU1_STEP(w0.y, w1.y, 2, 3);
            GU1_STEP(w0.z, w1.z, 4, 5);
            GU1_STEP(w0.w, w1.w, 6, 7);
            #undef GU1_STEP
            float2 sb0 = float2(gu_sb2[wr0 * 32ul + grp]);
            float2 sb1 = float2(gu_sb2[wr1 * 32ul + grp]);
            g_acc = fma(sb0.x, q0, fma(sb0.y, sum_x, g_acc));
            u_acc = fma(sb1.x, q1, fma(sb1.y, sum_x, u_acc));
        }
        float g0 = simd_sum(g_acc);
        float u0 = simd_sum(u_acc);
        if (lane == 0u) {
            batch_moe_act[(ulong)base_idx * (ulong)Q3_MOE_INTER + out_row] =
                (g0 / (1.0f + exp2(-g0 * 1.4426950408889634f))) * u0;
        }
        return;
    }

    for (uint c0 = 0u; c0 < count; c0 += 2u) {
        uint n_tok = min(2u, count - c0);
        device const float4* x0 = h4_all + (ulong)sorted_tok[base_idx + c0 + 0u] * 512ul;
        device const float4* x1 = h4_all + (ulong)sorted_tok[base_idx + c0 + min(1u, n_tok - 1u)] * 512ul;

        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint u4_idx = half_i * 32u + lane;
            uint grp = u4_idx >> 1;
            uint4 w0 = gu_w_u32x4[wr0 * 64ul + u4_idx];
            uint4 w1 = gu_w_u32x4[wr1 * 64ul + u4_idx];
            uint x_off = u4_idx << 3;
            float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f, s0 = 0.0f, s1 = 0.0f;
            #define GU2_STEP(pa, pb, j0, j1) do { \
                float4 xa = x0[x_off + (j0)], xb = x0[x_off + (j1)]; \
                s0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
                q00 += q4_word_dot((pa), xa, xb); q10 += q4_word_dot((pb), xa, xb); \
                if (n_tok > 1u) { \
                    float4 ya = x1[x_off + (j0)], yb = x1[x_off + (j1)]; \
                    s1 += ((ya.x + ya.y) + (ya.z + ya.w)) + ((yb.x + yb.y) + (yb.z + yb.w)); \
                    q01 += q4_word_dot((pa), ya, yb); q11 += q4_word_dot((pb), ya, yb); \
                } \
            } while (0)
            GU2_STEP(w0.x, w1.x, 0, 1);
            GU2_STEP(w0.y, w1.y, 2, 3);
            GU2_STEP(w0.z, w1.z, 4, 5);
            GU2_STEP(w0.w, w1.w, 6, 7);
            #undef GU2_STEP
            float2 sb0 = float2(gu_sb2[wr0 * 32ul + grp]);
            float2 sb1 = float2(gu_sb2[wr1 * 32ul + grp]);
            g0 = fma(sb0.x, q00, fma(sb0.y, s0, g0));
            u0 = fma(sb1.x, q10, fma(sb1.y, s0, u0));
            if (n_tok > 1u) {
                g1 = fma(sb0.x, q01, fma(sb0.y, s1, g1));
                u1 = fma(sb1.x, q11, fma(sb1.y, s1, u1));
            }
        }
        float rg0 = simd_sum(g0), ru0 = simd_sum(u0);
        if (lane == 0u) {
            batch_moe_act[(ulong)(base_idx + c0 + 0u) * (ulong)Q3_MOE_INTER + out_row] =
                (rg0 / (1.0f + exp2(-rg0 * 1.4426950408889634f))) * ru0;
        }
        if (n_tok > 1u) {
            float rg1 = simd_sum(g1), ru1 = simd_sum(u1);
            if (lane == 0u) {
                batch_moe_act[(ulong)(base_idx + c0 + 1u) * (ulong)Q3_MOE_INTER + out_row] =
                    (rg1 / (1.0f + exp2(-rg1 * 1.4426950408889634f))) * ru1;
            }
        }
    }
}

// 11j2. BK=64 BM=8 Hardware simdgroup_matrix MoE Gate+Up+SiLU for Prefill (B >= 16)!
//       1 full Q4 group/iter (uint2 coalesced loads, HALF barriers, HALF sb2 loads, ZERO zero-padded rows!)
//       Grid: (768 / 16 = 48, min(128, B*8), 1), threadsPerThreadgroup = 128 (4 simdgroups = 1x4 of 8x8).
kernel void q3_batch_moe_gate_up_sgmm(
    device const uint2* gu_w_u32x2 [[buffer(0)]],   // [128, 1536, 128] uint2
    device const bfloat2* gu_sb2 [[buffer(1)]],     // [128, 1536, 32] bfloat2
    device const float* batch_h_norm [[buffer(2)]], // [B, 2048]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device float* batch_moe_act [[buffer(6)]],      // [B * 8, 768]
    device const uint* active_experts [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_active = active_experts[128];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];

    uint out_row_base = tgid.x * 16u;
    ulong w_row_base = ((ulong)expert * (ulong)Q3_MOE_INTER + (ulong)out_row_base) * 2ul;

    uint sid = tid >> 5;
    uint sg_n = sid * 8u;

    threadgroup half As[8][72];
    threadgroup half Bs[32][72];
    threadgroup float Cs[8][32];

    uint wn = tid >> 2;           // 0..31
    uint wk = tid & 3u;           // 0..3
    uint bk = wk << 4;            // 0, 16, 32, 48
    uint am = tid >> 4;           // 0..7
    uint a_col = (tid & 15u) << 2;// 0, 4, .., 60

    for (uint c0 = 0u; c0 < count; c0 += 8u) {
        uint n_tok = min(8u, count - c0);
        uint tok_id = (am < n_tok) ? sorted_tok[base_idx + c0 + am] : 0u;
        device const float* x_row = batch_h_norm + (ulong)tok_id * (ulong)Q3_HIDDEN;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k_base = 0u; k_base < Q3_HIDDEN; k_base += 64u) {
            if (am < n_tok) {
                float4 v = *(device const float4*)(x_row + k_base + a_col);
                As[am][a_col + 0u] = half(v.x); As[am][a_col + 1u] = half(v.y);
                As[am][a_col + 2u] = half(v.z); As[am][a_col + 3u] = half(v.w);
            } else {
                As[am][a_col + 0u] = 0.0h; As[am][a_col + 1u] = 0.0h;
                As[am][a_col + 2u] = 0.0h; As[am][a_col + 3u] = 0.0h;
            }

            ulong wr = w_row_base + (ulong)wn;
            uint2 p2 = gu_w_u32x2[wr * 128ul + (ulong)(k_base >> 4) + (ulong)wk];
            float2 sb = float2(gu_sb2[wr * 32ul + (ulong)(k_base >> 6)]);
            float s = sb.x, bi = sb.y;
            uint p0 = p2.x, p1 = p2.y;
            Bs[wn][bk +  0u] = half(fma(float((p0 >>  0) & 0xFu), s, bi));
            Bs[wn][bk +  1u] = half(fma(float((p0 >>  4) & 0xFu), s, bi));
            Bs[wn][bk +  2u] = half(fma(float((p0 >>  8) & 0xFu), s, bi));
            Bs[wn][bk +  3u] = half(fma(float((p0 >> 12) & 0xFu), s, bi));
            Bs[wn][bk +  4u] = half(fma(float((p0 >> 16) & 0xFu), s, bi));
            Bs[wn][bk +  5u] = half(fma(float((p0 >> 20) & 0xFu), s, bi));
            Bs[wn][bk +  6u] = half(fma(float((p0 >> 24) & 0xFu), s, bi));
            Bs[wn][bk +  7u] = half(fma(float((p0 >> 28) & 0xFu), s, bi));
            Bs[wn][bk +  8u] = half(fma(float((p1 >>  0) & 0xFu), s, bi));
            Bs[wn][bk +  9u] = half(fma(float((p1 >>  4) & 0xFu), s, bi));
            Bs[wn][bk + 10u] = half(fma(float((p1 >>  8) & 0xFu), s, bi));
            Bs[wn][bk + 11u] = half(fma(float((p1 >> 12) & 0xFu), s, bi));
            Bs[wn][bk + 12u] = half(fma(float((p1 >> 16) & 0xFu), s, bi));
            Bs[wn][bk + 13u] = half(fma(float((p1 >> 20) & 0xFu), s, bi));
            Bs[wn][bk + 14u] = half(fma(float((p1 >> 24) & 0xFu), s, bi));
            Bs[wn][bk + 15u] = half(fma(float((p1 >> 28) & 0xFu), s, bi));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, b0;
                simdgroup_load(a0, &As[0][ks], 72, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n][ks], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a0, b0, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &Cs[0][sg_n], 32, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < n_tok * 16u) {
            uint lm = tid >> 4;
            uint lr = tid & 15u;
            float g = Cs[lm][lr * 2u + 0u];
            float u = Cs[lm][lr * 2u + 1u];
            batch_moe_act[(ulong)(base_idx + c0 + lm) * (ulong)Q3_MOE_INTER + (out_row_base + lr)] =
                (g / (1.0f + exp2(-g * 1.4426950408889634f))) * u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11k. Low-Register Grouped Batched MoE Down (on-the-fly unpack -> 2x occupancy for C=2..8!)
//      Grid: (2048 / 4 = 512, min(128, B*8), 1), threadsPerThreadgroup = 128.
kernel void q3_batch_moe_down_q4(
    device const uint* down_w_u32 [[buffer(0)]],   // [128, 2048, 96] u32
    device const bfloat2* down_sb2 [[buffer(1)]],  // [128, 2048, 12] bfloat2
    device const float* batch_moe_act [[buffer(2)]],// [B * 8, 768]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device const uint* sorted_slot [[buffer(6)]],
    device const float* sorted_weight [[buffer(7)]],
    device float* batch_moe_out [[buffer(8)]],     // [B, 8, 2048]
    device const uint* active_experts [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_active = active_experts[128];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.x * 4u + sid;

    ulong r = (ulong)expert * (ulong)Q3_HIDDEN + (ulong)row;
    ulong w_base = r * 96ul + (ulong)lane;
    ulong sb_base = r * 12ul;

    uint p0 = down_w_u32[w_base + 0u];
    uint p1 = down_w_u32[w_base + 32u];
    uint p2 = down_w_u32[w_base + 64u];
    float2 sb0 = float2(down_sb2[sb_base + (lane >> 3)]);
    float2 sb1 = float2(down_sb2[sb_base + ((lane + 32u) >> 3)]);
    float2 sb2 = float2(down_sb2[sb_base + ((lane + 64u) >> 3)]);

    uint x4_0 = lane << 1;
    uint x4_1 = (lane + 32u) << 1;
    uint x4_2 = (lane + 64u) << 1;

    for (uint c = 0u; c < count; ++c) {
        uint sidx = base_idx + c;
        device const float4* act4 = (device const float4*)(batch_moe_act + (ulong)sidx * (ulong)Q3_MOE_INTER);
        float part = 0.0f;
        {
            float4 xa = act4[x4_0], xb = act4[x4_0 + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb0.x, q4_word_dot(p0, xa, xb), fma(sb0.y, sx, part));
        }
        {
            float4 xa = act4[x4_1], xb = act4[x4_1 + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb1.x, q4_word_dot(p1, xa, xb), fma(sb1.y, sx, part));
        }
        {
            float4 xa = act4[x4_2], xb = act4[x4_2 + 1u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            part = fma(sb2.x, q4_word_dot(p2, xa, xb), fma(sb2.y, sx, part));
        }
        float total = simd_sum(part);
        if (lane == 0u) {
            uint tok = sorted_tok[sidx];
            uint slot = sorted_slot[sidx];
            float w_exp = sorted_weight[sidx];
            batch_moe_out[((ulong)tok * 8ul + (ulong)slot) * (ulong)Q3_HIDDEN + (ulong)row] = total * w_exp;
        }
    }
}

// 11k2. BK=64 BM=8 Hardware simdgroup_matrix MoE Down for Prefill (B >= 16)!
//       12 K-steps of 64 (uint2 coalesced loads, HALF barriers, HALF sb2 loads, 1 acc/sg!)
//       Grid: (2048 / 32 = 64, min(128, B*8), 1), threadsPerThreadgroup = 128.
kernel void q3_batch_moe_down_sgmm(
    device const uint2* down_w_u32x2 [[buffer(0)]], // [128, 2048, 48] uint2
    device const bfloat2* down_sb2 [[buffer(1)]],   // [128, 2048, 12] bfloat2
    device const float* batch_moe_act [[buffer(2)]],// [B * 8, 768]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device const uint* sorted_slot [[buffer(6)]],
    device const float* sorted_weight [[buffer(7)]],
    device float* batch_moe_out [[buffer(8)]],      // [B, 8, 2048]
    device const uint* active_experts [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_active = active_experts[128];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];

    uint row_base = tgid.x * 32u;
    ulong r_base = (ulong)expert * (ulong)Q3_HIDDEN + (ulong)row_base;

    uint sid = tid >> 5;
    uint sg_n = sid * 8u;

    threadgroup half As[8][72];
    threadgroup half Bs[32][72];
    threadgroup float Cs[8][32];

    uint wn = tid >> 2;
    uint wk = tid & 3u;
    uint bk = wk << 4;
    uint am = tid >> 4;
    uint a_col = (tid & 15u) << 2;

    for (uint c0 = 0u; c0 < count; c0 += 8u) {
        uint n_tok = min(8u, count - c0);
        device const float* act_row = batch_moe_act + (ulong)(base_idx + c0 + (am < n_tok ? am : 0u)) * (ulong)Q3_MOE_INTER;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k_base = 0u; k_base < Q3_MOE_INTER; k_base += 64u) {
            if (am < n_tok) {
                float4 v = *(device const float4*)(act_row + k_base + a_col);
                As[am][a_col + 0u] = half(v.x); As[am][a_col + 1u] = half(v.y);
                As[am][a_col + 2u] = half(v.z); As[am][a_col + 3u] = half(v.w);
            } else {
                As[am][a_col + 0u] = 0.0h; As[am][a_col + 1u] = 0.0h;
                As[am][a_col + 2u] = 0.0h; As[am][a_col + 3u] = 0.0h;
            }

            ulong wr = r_base + (ulong)wn;
            uint2 p2 = down_w_u32x2[wr * 48ul + (ulong)(k_base >> 4) + (ulong)wk];
            float2 sb = float2(down_sb2[wr * 12ul + (ulong)(k_base >> 6)]);
            float s = sb.x, bi = sb.y;
            uint p0 = p2.x, p1 = p2.y;
            Bs[wn][bk +  0u] = half(fma(float((p0 >>  0) & 0xFu), s, bi));
            Bs[wn][bk +  1u] = half(fma(float((p0 >>  4) & 0xFu), s, bi));
            Bs[wn][bk +  2u] = half(fma(float((p0 >>  8) & 0xFu), s, bi));
            Bs[wn][bk +  3u] = half(fma(float((p0 >> 12) & 0xFu), s, bi));
            Bs[wn][bk +  4u] = half(fma(float((p0 >> 16) & 0xFu), s, bi));
            Bs[wn][bk +  5u] = half(fma(float((p0 >> 20) & 0xFu), s, bi));
            Bs[wn][bk +  6u] = half(fma(float((p0 >> 24) & 0xFu), s, bi));
            Bs[wn][bk +  7u] = half(fma(float((p0 >> 28) & 0xFu), s, bi));
            Bs[wn][bk +  8u] = half(fma(float((p1 >>  0) & 0xFu), s, bi));
            Bs[wn][bk +  9u] = half(fma(float((p1 >>  4) & 0xFu), s, bi));
            Bs[wn][bk + 10u] = half(fma(float((p1 >>  8) & 0xFu), s, bi));
            Bs[wn][bk + 11u] = half(fma(float((p1 >> 12) & 0xFu), s, bi));
            Bs[wn][bk + 12u] = half(fma(float((p1 >> 16) & 0xFu), s, bi));
            Bs[wn][bk + 13u] = half(fma(float((p1 >> 20) & 0xFu), s, bi));
            Bs[wn][bk + 14u] = half(fma(float((p1 >> 24) & 0xFu), s, bi));
            Bs[wn][bk + 15u] = half(fma(float((p1 >> 28) & 0xFu), s, bi));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, b0;
                simdgroup_load(a0, &As[0][ks], 72, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n][ks], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a0, b0, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &Cs[0][sg_n], 32, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < n_tok * 32u; idx += 128u) {
            uint lm = idx >> 5;
            uint ln = idx & 31u;
            uint sidx = base_idx + c0 + lm;
            uint tok = sorted_tok[sidx];
            uint slot = sorted_slot[sidx];
            float w_exp = sorted_weight[sidx];
            batch_moe_out[((ulong)tok * 8ul + (ulong)slot) * (ulong)Q3_HIDDEN + (ulong)(row_base + ln)] =
                Cs[lm][ln] * w_exp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11l. Deterministic MoE Residual Reduce: Grid = (B, 1, 1), threads = 256
kernel void q3_batch_moe_reduce(
    device const float* batch_moe_out [[buffer(0)]], // [B, 8, 2048]
    device float* batch_h [[buffer(1)]],             // [B, 2048]
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const float* src = batch_moe_out + (ulong)b * 8ul * (ulong)Q3_HIDDEN;
    device float* dst = batch_h + (ulong)b * (ulong)Q3_HIDDEN;
    for (uint i = tid; i < Q3_HIDDEN; i += 256u) {
        float acc = src[0u * Q3_HIDDEN + i] + src[1u * Q3_HIDDEN + i]
                  + src[2u * Q3_HIDDEN + i] + src[3u * Q3_HIDDEN + i]
                  + src[4u * Q3_HIDDEN + i] + src[5u * Q3_HIDDEN + i]
                  + src[6u * Q3_HIDDEN + i] + src[7u * Q3_HIDDEN + i];
        dst[i] += acc;
    }
}

// 11m. Batched 2-Stage Parallel Argmax:
//      Stage 1: Grid = (32, num_logits, 1), threads = 256
//      Stage 2: Grid = (1, num_logits, 1), threads = 32
kernel void q3_batch_argmax_stage1(
    device const float* batch_logits [[buffer(0)]], // [num_logits, vocab_size]
    device float* partial_val [[buffer(1)]],        // [num_logits, 32]
    device uint* partial_idx [[buffer(2)]],         // [num_logits, 32]
    constant uint& vocab_size [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint j = tgid.y;
    device const float* logits = batch_logits + (ulong)j * (ulong)vocab_size;
    uint stride = 32u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tgid.x * 256u + tid; i < vocab_size; i += stride) {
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
        partial_val[j * 32u + tgid.x] = bv;
        partial_idx[j * 32u + tgid.x] = bi;
    }
}

kernel void q3_batch_argmax_f32(
    device const float* partial_val [[buffer(0)]], // [num_logits, 32]
    device const uint* partial_idx [[buffer(1)]],  // [num_logits, 32]
    device uint* out_token_ids [[buffer(2)]],      // [num_logits]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint j = tgid.y;
    float v = partial_val[j * 32u + lane];
    uint idx = partial_idx[j * 32u + lane];
    float g_max = simd_max(v);
    uint cand = (v == g_max) ? idx : 0xFFFFFFFFu;
    uint winner = simd_min(cand);
    if (lane == 0u) {
        out_token_ids[j] = winner;
    }
}
