#include <metal_stdlib>
using namespace metal;

// =================================================================================================
// Dense Qwen3-0.6B (MLX 4-bit affine, group_size=64, strict 16-bit BF16 KV) Metal 4 Draft Kernels
// Exclusively tuned for Apple M4 Max (Mac16,9):
//   L=28, H=1024, I=3072, Q=16, KV=8 (GQA=2), D=128, V=151936 (~340 MiB active -> <1.0 ms/tok!)
// =================================================================================================

constant uint QD_HIDDEN    = 1024u;
constant uint QD_Q_HEADS   = 16u;
constant uint QD_KV_HEADS  = 8u;
constant uint QD_GQA_RATIO = 2u;
constant uint QD_HEAD_DIM  = 128u;
constant uint QD_INTER     = 3072u;

struct QdGemvParams {
    uint out_rows;
    uint in_cols;
    uint add_residual;
    float rms_eps;
};

struct QdQkRopeParams {
    uint pos;
    uint layer_idx;
    uint max_seq_len;
    float scale;
    float rms_eps;
};

struct QdAttnParams {
    uint pos;
    uint layer_idx;
    uint max_seq_len;
    uint num_splits;
};

inline float qd_h4_dot2(half4 w0, half4 x0, half4 w1, half4 x1) {
    return float(dot(w0, x0)) + float(dot(w1, x1));
}

// 1. 4-bit Embedding Lookup (H=1024, 128 u32/row -> 1 threadgroup of 128 threads).
//    Supports GPU-chained token ID (read from token_id_buf[0]) when use_gpu_tok != 0.
kernel void qd_embed_q4(
    device const uint* weights_u32 [[buffer(0)]],   // [151936, 128] u32
    device const bfloat* scales [[buffer(1)]],      // [151936, 16] bf16
    device const bfloat* biases [[buffer(2)]],      // [151936, 16] bf16
    device float* out_h [[buffer(3)]],              // [1024] f32
    device const uint* gpu_tok_buf [[buffer(4)]],   // [1] u32 (chained from prev argmax)
    constant uint2& tok_cfg [[buffer(5)]],          // (cpu_tok_id, use_gpu_tok)
    uint tid [[thread_index_in_threadgroup]])
{
    uint tok = (tok_cfg.y != 0u) ? gpu_tok_buf[0] : tok_cfg.x;
    uint w = weights_u32[(ulong)tok * 128ul + (ulong)tid];
    uint grp = tid >> 3; // 0..15 (8 u32 = 64 elements per group)
    float s = float(scales[(ulong)tok * 16ul + (ulong)grp]);
    float b = float(biases[(ulong)tok * 16ul + (ulong)grp]);
    float4 v0 = fma(float4(float((w >>  0) & 0xFu), float((w >>  4) & 0xFu),
                           float((w >>  8) & 0xFu), float((w >> 12) & 0xFu)), s, b);
    float4 v1 = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                           float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), s, b);
    *(device float4*)(out_h + tid * 8u)      = v0;
    *(device float4*)(out_h + tid * 8u + 4u) = v1;
}

// 2. Fused Input RMSNorm (H=1024) + Contiguous QKV 4-bit GEMV ([4096, 1024])!
//    8 rows/TG (2 rows/simdgroup), 128 threads, ZERO K-loop (exact 1 uint4 = 32 weights per lane!).
//    Grid = (4096 / 8 = 512, 1, 1), threads = 128.
kernel void qd_fused_rms_qkv_q4(
    device const uint4* weights_u32x4 [[buffer(0)]], // [4096, 32] uint4
    device const bfloat2* sb2 [[buffer(1)]],         // [4096, 16] bfloat2
    device const float* h_in [[buffer(2)]],          // [1024] f32
    device const bfloat* norm_w [[buffer(3)]],       // [1024] bf16
    device float* qkv_out [[buffer(4)]],             // [4096] f32 (Q[2048], K[1024], V[1024])
    constant QdGemvParams& params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    threadgroup half4 Xs[256]; // 1024 halfs = 2 KiB
    threadgroup float sg_sq[4];

    float4 x0 = *(device const float4*)(h_in + (tid * 2u) * 4u);
    float4 x1 = *(device const float4*)(h_in + (tid * 2u + 1u) * 4u);
    float sq = simd_sum(dot(x0, x0) + dot(x1, x1));
    if (lane == 0u) sg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 1024.0f) + params.rms_eps);
    float4 w0 = float4(*(device const bfloat4*)(norm_w + (tid * 2u) * 4u));
    float4 w1 = float4(*(device const bfloat4*)(norm_w + (tid * 2u + 1u) * 4u));
    Xs[tid * 2u]      = half4(x0 * inv * w0);
    Xs[tid * 2u + 1u] = half4(x1 * inv * w1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half4 ax0 = Xs[lane * 8u + 0u], ax1 = Xs[lane * 8u + 1u];
    half4 ax2 = Xs[lane * 8u + 2u], ax3 = Xs[lane * 8u + 3u];
    half4 ax4 = Xs[lane * 8u + 4u], ax5 = Xs[lane * 8u + 5u];
    half4 ax6 = Xs[lane * 8u + 6u], ax7 = Xs[lane * 8u + 7u];

    uint grp = lane >> 1; // 0..15 (2 lanes = 64 weights = 1 Q4 group)
    uint row_base = tgid * 8u + sid * 2u;

    #define QD_DEQ_DOT(row_idx, acc_out) do { \
        uint4 pw = weights_u32x4[(ulong)(row_idx) * 32ul + (ulong)lane]; \
        float2 sb = float2(sb2[(ulong)(row_idx) * 16ul + (ulong)grp]); \
        half sh = half(sb.x), bh = half(sb.y); \
        float _a = 0.0f; \
        { uint p = pw.x; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax0, d1, ax1); } \
        { uint p = pw.y; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax2, d1, ax3); } \
        { uint p = pw.z; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax4, d1, ax5); } \
        { uint p = pw.w; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax6, d1, ax7); } \
        (acc_out) = simd_sum(_a); \
    } while (0)

    float r0, r1;
    QD_DEQ_DOT(row_base + 0u, r0);
    QD_DEQ_DOT(row_base + 1u, r1);
    if (lane == 0u) {
        qkv_out[row_base + 0u] = r0;
        qkv_out[row_base + 1u] = r1;
    }
    #undef QD_DEQ_DOT
}

// 3. Register-Only QK-Norm + NeoX RoPE + BF16 KV Append (16 Q heads + 8 KV heads = 24 TGs x 32 threads!)
kernel void qd_qk_norm_rope_kv_append(
    device float* qkv [[buffer(0)]],                 // [4096]: Q[2048], K[1024], V[1024]
    device const bfloat* q_norm_w [[buffer(1)]],     // [128]
    device const bfloat* k_norm_w [[buffer(2)]],     // [128]
    device const float* rope_inv_freq [[buffer(3)]], // [64]
    device bfloat* k_cache [[buffer(4)]],            // [28, 8, max_seq_len, 128]
    device bfloat* v_cache [[buffer(5)]],            // [28, 8, max_seq_len, 128]
    constant QdQkRopeParams& params [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    float pos_f = float(params.pos);
    float a0 = pos_f * rope_inv_freq[lane * 2u];
    float a1 = pos_f * rope_inv_freq[lane * 2u + 1u];
    float2 cs0 = float2(precise::cos(a0), precise::sin(a0));
    float2 cs1 = float2(precise::cos(a1), precise::sin(a1));

    if (head < QD_Q_HEADS) {
        const float q_scale_log2e = params.scale * 1.4426950408889634f;
        device float2* q2 = (device float2*)(qkv + head * QD_HEAD_DIM);
        device const bfloat2* qn2 = (device const bfloat2*)q_norm_w;
        float2 q_lo = q2[lane];
        float2 q_hi = q2[lane + 32u];
        float q_sq = simd_sum(dot(q_lo, q_lo) + dot(q_hi, q_hi));
        float inv_q = rsqrt(q_sq * (1.0f / 128.0f) + params.rms_eps);
        q_lo *= inv_q * float2(qn2[lane]);
        q_hi *= inv_q * float2(qn2[lane + 32u]);

        q2[lane]       = float2(q_lo.x * cs0.x - q_hi.x * cs0.y, q_lo.y * cs1.x - q_hi.y * cs1.y) * q_scale_log2e;
        q2[lane + 32u] = float2(q_hi.x * cs0.x + q_lo.x * cs0.y, q_hi.y * cs1.x + q_lo.y * cs1.y) * q_scale_log2e;
    } else {
        uint kvh = head - QD_Q_HEADS;
        device const float2* k2 = (device const float2*)(qkv + 2048u + kvh * QD_HEAD_DIM);
        device const float2* v2 = (device const float2*)(qkv + 3072u + kvh * QD_HEAD_DIM);
        device const bfloat2* kn2 = (device const bfloat2*)k_norm_w;
        float2 k_lo = k2[lane];
        float2 k_hi = k2[lane + 32u];
        float k_sq = simd_sum(dot(k_lo, k_lo) + dot(k_hi, k_hi));
        float inv_k = rsqrt(k_sq * (1.0f / 128.0f) + params.rms_eps);
        k_lo *= inv_k * float2(kn2[lane]);
        k_hi *= inv_k * float2(kn2[lane + 32u]);

        bfloat2 k_rot_lo = bfloat2(float2(k_lo.x * cs0.x - k_hi.x * cs0.y, k_lo.y * cs1.x - k_hi.y * cs1.y));
        bfloat2 k_rot_hi = bfloat2(float2(k_hi.x * cs0.x + k_lo.x * cs0.y, k_hi.y * cs1.x + k_lo.y * cs1.y));
        ulong kv_pos = (((ulong)params.layer_idx * (ulong)QD_KV_HEADS + (ulong)kvh)
                       * (ulong)params.max_seq_len + (ulong)params.pos) * (ulong)QD_HEAD_DIM;

        *(device bfloat2*)(k_cache + kv_pos + lane * 2u)       = k_rot_lo;
        *(device bfloat2*)(k_cache + kv_pos + 64u + lane * 2u) = k_rot_hi;
        *(device bfloat2*)(v_cache + kv_pos + lane * 2u)       = bfloat2(v2[lane]);
        *(device bfloat2*)(v_cache + kv_pos + 64u + lane * 2u) = bfloat2(v2[lane + 32u]);
    }
}

// 4. Split-KV GQA Decode Attention over strict 16-bit BF16 KV cache (16 Q heads, 8 KV heads, GQA=2).
//    Grid = (16, num_splits, 1), threads = 32 (1 simdgroup/head, 4 dims/lane -> zero SRAM, zero barriers!).
kernel void qd_gqa_decode_splitkv(
    device const float* qkv [[buffer(0)]],       // [4096] (pre-scaled Q in [0..2048])
    device const bfloat* k_cache [[buffer(1)]],  // [28, 8, max_seq_len, 128]
    device const bfloat* v_cache [[buffer(2)]],  // [28, 8, max_seq_len, 128]
    device float* attn_out [[buffer(3)]],        // [2048] (written directly when num_splits == 1!)
    device float* split_m [[buffer(4)]],         // [16, 32]
    device float* split_l [[buffer(5)]],         // [16, 32]
    device float* split_o [[buffer(6)]],         // [16, 32, 128]
    constant QdAttnParams& params [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint split_idx = tgid.y;
    uint kvh = qh / QD_GQA_RATIO;
    uint total_kv = params.pos + 1u;

    uint per_split = (total_kv + params.num_splits - 1u) / params.num_splits;
    uint t_start = split_idx * per_split;
    uint t_end = min(total_kv, t_start + per_split);

    float4 q4 = *(device const float4*)(qkv + qh * QD_HEAD_DIM + lane * 4u);
    ulong head_base = ((ulong)params.layer_idx * (ulong)QD_KV_HEADS + (ulong)kvh)
                    * (ulong)params.max_seq_len * (ulong)QD_HEAD_DIM + (ulong)(lane * 4u);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float4 o4 = float4(0.0f);

    for (uint t = t_start; t < t_end; ++t) {
        ulong off = head_base + (ulong)t * (ulong)QD_HEAD_DIM;
        float4 k4 = float4(*(device const bfloat4*)(k_cache + off));
        float4 v4 = float4(*(device const bfloat4*)(v_cache + off));
        float s = simd_sum(dot(q4, k4));
        float m_new = max(m_val, s);
        float al = (l_val > 0.0f) ? exp2(m_val - m_new) : 0.0f;
        float p = exp2(s - m_new);
        o4 = o4 * al + v4 * p;
        l_val = l_val * al + p;
        m_val = m_new;
    }

    if (params.num_splits == 1u) {
        *(device float4*)(attn_out + qh * QD_HEAD_DIM + lane * 4u) = o4 * (1.0f / l_val);
    } else {
        uint idx = qh * 32u + split_idx;
        if (lane == 0u) {
            split_m[idx] = m_val;
            split_l[idx] = l_val;
        }
        *(device float4*)(split_o + (ulong)idx * (ulong)QD_HEAD_DIM + (ulong)(lane * 4u)) = o4;
    }
}

kernel void qd_gqa_decode_splitkv_reduce(
    device const float* split_m [[buffer(0)]],
    device const float* split_l [[buffer(1)]],
    device const float* split_o [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant QdAttnParams& params [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint base = qh * 32u;
    float m_max = -1e30f;
    for (uint s = 0u; s < params.num_splits; ++s) {
        if (split_l[base + s] > 0.0f) m_max = max(m_max, split_m[base + s]);
    }
    float l_sum = 0.0f;
    float4 o4 = float4(0.0f);
    for (uint s = 0u; s < params.num_splits; ++s) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float w = exp2(split_m[base + s] - m_max);
            l_sum += ls * w;
            o4 += *(device const float4*)(split_o + (ulong)(base + s) * (ulong)QD_HEAD_DIM + (ulong)(lane * 4u)) * w;
        }
    }
    *(device float4*)(attn_out + qh * QD_HEAD_DIM + lane * 4u) = o4 * (1.0f / l_sum);
}

// 5. High-Bandwidth 8-Row/TG 4-bit GEMV for o_proj ([1024, 2048]), down_proj ([1024, 3072]), and lm_head ([151936, 1024])!
//    Grid = (ceil(out_rows / 8), 1, 1), threads = 128 (4 simdgroups x 2 rows/sg).
kernel void qd_gemv_q4(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant QdGemvParams& params [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint num_bursts = params.in_cols >> 10; // 1 (1024), 2 (2048), or 3 (3072)
    uint u4_per_row = params.in_cols >> 5;
    uint num_groups = params.in_cols >> 6;

    uint row0 = tgid * 8u + sid * 2u;
    uint row1 = row0 + 1u;
    bool ok0 = (row0 < params.out_rows);
    bool ok1 = (row1 < params.out_rows);

    threadgroup half4 Xs[256]; // 1024 halfs = 2 KiB per burst -> maximum occupancy!

    float a0 = 0.0f, a1 = 0.0f;
    for (uint burst = 0u; burst < num_bursts; ++burst) {
        uint k_base = burst * 1024u;
        Xs[tid * 2u]      = half4(*(device const float4*)(x + k_base + (tid * 2u) * 4u));
        Xs[tid * 2u + 1u] = half4(*(device const float4*)(x + k_base + (tid * 2u + 1u) * 4u));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 ax0 = Xs[lane * 8u + 0u], ax1 = Xs[lane * 8u + 1u];
        half4 ax2 = Xs[lane * 8u + 2u], ax3 = Xs[lane * 8u + 3u];
        half4 ax4 = Xs[lane * 8u + 4u], ax5 = Xs[lane * 8u + 5u];
        half4 ax6 = Xs[lane * 8u + 6u], ax7 = Xs[lane * 8u + 7u];

        uint u4_idx = burst * 32u + lane;
        uint grp = u4_idx >> 1;

        #define QD_GEMV_ROW(r_ok, r_idx, acc_v) do { \
            if (r_ok) { \
                uint4 pw = weights_u32x4[(ulong)(r_idx) * (ulong)u4_per_row + (ulong)u4_idx]; \
                float2 sb = float2(sb2[(ulong)(r_idx) * (ulong)num_groups + (ulong)grp]); \
                half sh = half(sb.x), bh = half(sb.y); \
                { uint p = pw.x; \
                  half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
                  half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
                  (acc_v) += qd_h4_dot2(d0, ax0, d1, ax1); } \
                { uint p = pw.y; \
                  half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
                  half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
                  (acc_v) += qd_h4_dot2(d0, ax2, d1, ax3); } \
                { uint p = pw.z; \
                  half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
                  half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
                  (acc_v) += qd_h4_dot2(d0, ax4, d1, ax5); } \
                { uint p = pw.w; \
                  half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
                  half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
                  (acc_v) += qd_h4_dot2(d0, ax6, d1, ax7); } \
            } \
        } while (0)

        QD_GEMV_ROW(ok0, row0, a0);
        QD_GEMV_ROW(ok1, row1, a1);
        #undef QD_GEMV_ROW

        if (burst + 1u < num_bursts) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ok0) {
        float v = simd_sum(a0);
        if (lane == 0u) {
            if (params.add_residual != 0u) y[row0] += v; else y[row0] = v;
        }
    }
    if (ok1) {
        float v = simd_sum(a1);
        if (lane == 0u) {
            if (params.add_residual != 0u) y[row1] += v; else y[row1] = v;
        }
    }
}

// 6. Fused Post-Attn RMSNorm (H=1024) + Interleaved Gate+Up ([3072, 2, 1024]) + SwiGLU!
//    Grid = (3072 / 4 = 768, 1, 1), threads = 128 (4 simdgroups = 4 MLP channels/TG, ZERO K-loop!).
kernel void qd_fused_rms_gate_up_swiglu_q4(
    device const uint4* gu_w_u32x4 [[buffer(0)]], // [3072, 2, 32] uint4
    device const bfloat2* gu_sb2 [[buffer(1)]],   // [3072, 2, 16] bfloat2
    device const float* h_in [[buffer(2)]],       // [1024] f32
    device const bfloat* norm_w [[buffer(3)]],    // [1024] bf16
    device float* mlp_act [[buffer(4)]],          // [3072] f32
    constant QdGemvParams& params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    threadgroup half4 Xs[256];
    threadgroup float sg_sq[4];

    float4 x0 = *(device const float4*)(h_in + (tid * 2u) * 4u);
    float4 x1 = *(device const float4*)(h_in + (tid * 2u + 1u) * 4u);
    float sq = simd_sum(dot(x0, x0) + dot(x1, x1));
    if (lane == 0u) sg_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 1024.0f) + params.rms_eps);
    float4 w0 = float4(*(device const bfloat4*)(norm_w + (tid * 2u) * 4u));
    float4 w1 = float4(*(device const bfloat4*)(norm_w + (tid * 2u + 1u) * 4u));
    Xs[tid * 2u]      = half4(x0 * inv * w0);
    Xs[tid * 2u + 1u] = half4(x1 * inv * w1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half4 ax0 = Xs[lane * 8u + 0u], ax1 = Xs[lane * 8u + 1u];
    half4 ax2 = Xs[lane * 8u + 2u], ax3 = Xs[lane * 8u + 3u];
    half4 ax4 = Xs[lane * 8u + 4u], ax5 = Xs[lane * 8u + 5u];
    half4 ax6 = Xs[lane * 8u + 6u], ax7 = Xs[lane * 8u + 7u];

    uint ch = tgid * 4u + sid;
    uint grp = lane >> 1;
    ulong g_row = (ulong)ch * 2ul;
    ulong u_row = g_row + 1ul;

    #define QD_GU_DOT(row_idx, acc_out) do { \
        uint4 pw = gu_w_u32x4[(row_idx) * 32ul + (ulong)lane]; \
        float2 sb = float2(gu_sb2[(row_idx) * 16ul + (ulong)grp]); \
        half sh = half(sb.x), bh = half(sb.y); \
        float _a = 0.0f; \
        { uint p = pw.x; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax0, d1, ax1); } \
        { uint p = pw.y; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax2, d1, ax3); } \
        { uint p = pw.z; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax4, d1, ax5); } \
        { uint p = pw.w; \
          half4 d0 = fma(half4(half((p>>0)&15u), half((p>>4)&15u), half((p>>8)&15u), half((p>>12)&15u)), sh, bh); \
          half4 d1 = fma(half4(half((p>>16)&15u), half((p>>20)&15u), half((p>>24)&15u), half((p>>28)&15u)), sh, bh); \
          _a += qd_h4_dot2(d0, ax6, d1, ax7); } \
        (acc_out) = simd_sum(_a); \
    } while (0)

    float g_val, u_val;
    QD_GU_DOT(g_row, g_val);
    QD_GU_DOT(u_row, u_val);
    if (lane == 0u) {
        mlp_act[ch] = (g_val / (1.0f + exp2(-g_val * 1.4426950408889634f))) * u_val;
    }
    #undef QD_GU_DOT
}
