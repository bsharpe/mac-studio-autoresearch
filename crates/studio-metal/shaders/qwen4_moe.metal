#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Metal 4 Kernels (MLX 4-bit group_size=64 + BF16 router/KV)
// Tuned for Apple M4 Max (applegpu_g16s, 40 GPU cores, 546 GB/s):
//   - Rule #1: Threadgroup SRAM <= 7.5 KiB for BM=32 SGMM (BK=32)
//   - Rule #2: Wave saturation >= 40 cores (BN=32 for B<256, BN=64 for B>=256)
//   - Rule #3: Cooperative KVs SRAM staging for prefill; direct loads for C=2..16 decode
//   - Rule #4: Scalar bfloat4 Split-KV for C=1 decode; 32-lane full-row bfloat2 MoE down
//   - Rule #7: Batched decode Split-KV <= 30 splits
//   - Rule #8: half As/Bs SRAM staging for B<=8 SGMM (m8_n8_sk4)
//   - Rule #10: Aggressive kernel fusion to minimize C=1 dispatch count
// ============================================================================

constant uint Q4_HIDDEN = 2048;
constant uint Q4_HC_DIM = 8192;
constant uint Q4_FULL_Q_HEADS = 16;
constant uint Q4_FULL_KV_HEADS = 2;
constant uint Q4_FULL_HEAD_DIM = 256;
constant uint Q4_TOP_K = 8;
constant uint Q4_MOE_INTER = 512;
constant uint Q4_KV_BLOCK_SIZE = 16;
constant uint Q4_KV_BLOCK_SHIFT = 4;

inline float q4_silu(float x) {
    return x / (1.0f + exp2(-x * 1.4426950408889634f));
}

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp2(-x * 1.4426950408889634f));
}

inline float q4_softplus(float x) {
    // Numerically stable softplus(x) = log(1 + exp(x))
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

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

// ============================================================================
// SECTION A: 4-BIT EMBEDDING (TILES 4 STREAMS) & HYPER-CONNECTIONS
// ============================================================================

// A1. C=1 4-bit Embedding Lookup -> Tile 4 streams H[4, 2048]
//     Grid: (1, 1, 1), threadsPerThreadgroup = 256.
kernel void q4_embed_tile4_q4(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device float* out_h4 [[buffer(3)]], // [4 * 2048]
    constant uint& token_id [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= 256u) return;
    uint grp = tid >> 3;
    uint packed = weights_u32[(ulong)token_id * 256ul + tid];
    float s = float(scales[(ulong)token_id * 32ul + grp]);
    float b = float(biases[(ulong)token_id * 32ul + grp]);

    float4 v0 = float4(
        fma(float((packed >>  0) & 0xFu), s, b),
        fma(float((packed >>  4) & 0xFu), s, b),
        fma(float((packed >>  8) & 0xFu), s, b),
        fma(float((packed >> 12) & 0xFu), s, b));
    float4 v1 = float4(
        fma(float((packed >> 16) & 0xFu), s, b),
        fma(float((packed >> 20) & 0xFu), s, b),
        fma(float((packed >> 24) & 0xFu), s, b),
        fma(float((packed >> 28) & 0xFu), s, b));

    uint base4 = tid << 1;
    device float4* dst4 = (device float4*)out_h4;
    #pragma unroll
    for (uint st = 0u; st < 4u; ++st) {
        dst4[st * 512u + base4 + 0u] = v0;
        dst4[st * 512u + base4 + 1u] = v1;
    }
}

// A1b. Batched 4-bit Embedding Lookup -> Tile 4 streams batch_H[B, 4, 2048]
//      Grid: (B, 1, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_embed_tile4_q4(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const uint* token_ids [[buffer(3)]],
    device float* out_h4 [[buffer(4)]], // [B, 4, 2048]
    uint b_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= 256u) return;
    uint tok = token_ids[b_idx];
    uint grp = tid >> 3;
    uint packed = weights_u32[(ulong)tok * 256ul + tid];
    float s = float(scales[(ulong)tok * 32ul + grp]);
    float b = float(biases[(ulong)tok * 32ul + grp]);

    float4 v0 = float4(
        fma(float((packed >>  0) & 0xFu), s, b),
        fma(float((packed >>  4) & 0xFu), s, b),
        fma(float((packed >>  8) & 0xFu), s, b),
        fma(float((packed >> 12) & 0xFu), s, b));
    float4 v1 = float4(
        fma(float((packed >> 16) & 0xFu), s, b),
        fma(float((packed >> 20) & 0xFu), s, b),
        fma(float((packed >> 24) & 0xFu), s, b),
        fma(float((packed >> 28) & 0xFu), s, b));

    ulong tok_off4 = (ulong)b_idx * 2048ul;
    uint base4 = tid << 1;
    device float4* dst4 = (device float4*)out_h4 + tok_off4;
    #pragma unroll
    for (uint st = 0u; st < 4u; ++st) {
        dst4[st * 512u + base4 + 0u] = v0;
        dst4[st * 512u + base4 + 1u] = v1;
    }
}

// A2. C=1 Fused Group-RMSNorm(H[4, 2048]) + 260/256-row Mix-Down + SiLU(/4) + Inject Sigmoid!
//     Writes normalized `n_out[8192]` from TG 0 (32 KiB, L1/L2 hot for mix_up).
//     Each simdgroup computes 1 output row over K=8192 (4 streams x 2048 = 256 uint4s = 8 bursts).
//     Pulls per-stream `inv_rms[s]` OUTSIDE the 4-bit dot product (exact linear identity!).
//     Grid: (ceil(out_rows / 4), 1, 1) = 65 TGs (layer) or 64 TGs (final mixer), 128 threads/TG.
struct Q4HcDownParams {
    uint out_rows;          // 260 (layer) or 256 (final mixer)
    uint inject_row_offset; // 256 if inject rows are [256..260], 0 if [0..4] (verified w/ ref-scout)
    uint has_inject;        // 1 for layer HC, 0 for final mixer
    float rms_eps;
};

// A2. C=1 Fused Group-RMSNorm + HC Mix-Down (1 row/TG = 260 TGs = 6.5 waves on 40 cores!)
//     Each simdgroup `sid` (0..3) owns stream `sid` (2048 cols): computes inv_rms in register,
//     dot-products its stream's 64 uint4s (2 bursts), and TGs 0..3 each write 1 stream of n_out.
//     Grid: (out_rows, 1, 1), threadsPerThreadgroup = 128.
kernel void q4_hc_norm_down_c1(
    device const float* h4_in [[buffer(0)]],        // [8192]
    device const bfloat* hc_norm_w [[buffer(1)]],   // [8192] plain folded RMSNorm weight
    device const uint4* down_w [[buffer(2)]],       // [out_rows, 256] uint4
    device const bfloat2* down_sb2 [[buffer(3)]],   // [out_rows, 128] bfloat2
    device float* n_out [[buffer(4)]],              // [8192] written in parallel by TGs 0..3
    device float* m_out [[buffer(5)]],              // [256] silu(down/4)
    device float* inject_w_out [[buffer(6)]],       // [4] 2*sigmoid(inject/4)
    constant Q4HcDownParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;   // 0..3 = stream index!
    uint lane = tid & 31u; // 0..31

    device const float4* h4_all = (device const float4*)h4_in;
    device const bfloat4* nw4_all = (device const bfloat4*)hc_norm_w;

    // Each simdgroup `sid` computes inv_rms for stream `sid` (512 float4s = 16 per lane)
    uint st_base4 = sid * 512u;
    float sq = 0.0f;
    for (uint i = lane; i < 512u; i += 32u) {
        float4 v = h4_all[st_base4 + i];
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    float inv_rms = rsqrt(sq * (1.0f / 2048.0f) + p.rms_eps);

    // Parallelize n_out write across TGs 0..3 (1 stream per TG -> zero single-TG straggler!)
    if (row == sid) {
        device float4* n4_out = (device float4*)n_out;
        for (uint i = lane; i < 512u; i += 32u) {
            float4 v = h4_all[st_base4 + i];
            float4 w = float4(nw4_all[st_base4 + i]);
            n4_out[st_base4 + i] = v * (inv_rms * w);
        }
    }

    ulong w_row_base = (ulong)row * 256ul + (ulong)sid * 64ul;
    ulong sb_row_base = (ulong)row * 128ul + (ulong)sid * 32ul;

    float st_acc = 0.0f;
    #pragma unroll
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint u4_local = half_i * 32u + lane;
        uint u4_idx = sid * 64u + u4_local;
        uint grp = u4_local >> 1;
        uint4 wv = down_w[w_row_base + (ulong)u4_local];
        uint x_base = u4_idx << 3;
        float qx = 0.0f;
        float sum_x = 0.0f;
        #define HC_DSTEP(pw, j0, j1) do { \
            float4 xa = h4_all[x_base + (j0)] * float4(nw4_all[x_base + (j0)]); \
            float4 xb = h4_all[x_base + (j1)] * float4(nw4_all[x_base + (j1)]); \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx += q4_word_dot((pw), xa, xb); \
        } while (0)
        HC_DSTEP(wv.x, 0, 1);
        HC_DSTEP(wv.y, 2, 3);
        HC_DSTEP(wv.z, 4, 5);
        HC_DSTEP(wv.w, 6, 7);
        #undef HC_DSTEP
        float2 sb = float2(down_sb2[sb_row_base + (ulong)grp]);
        st_acc = fma(sb.x, qx, fma(sb.y, sum_x, st_acc));
    }

    threadgroup float tg_st[4];
    float st_val = simd_sum(st_acc) * inv_rms;
    if (lane == 0u) tg_st[sid] = st_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float val = (tg_st[0] + tg_st[1]) + (tg_st[2] + tg_st[3]);
        if (p.has_inject != 0u && row >= p.inject_row_offset && row < p.inject_row_offset + 4u) {
            inject_w_out[row - p.inject_row_offset] = 2.0f * q4_sigmoid(val * 0.25f);
        } else {
            uint m_idx = (p.has_inject != 0u && p.inject_row_offset == 0u) ? (row - 4u) : row;
            m_out[m_idx] = q4_silu(val * 0.25f);
        }
    }
}

// A3. C=1 Fused Mix-Up (8192 x 256) + Sigmoid + 4-Stream Mean -> x[2048]
//     2 channels/SG (8 rows/SG = 256 TGs = 6.4 waves on 40 cores), prefetches all 4 streams for MLP!
//     Grid: (2048 / 8 = 256, 1, 1), threadsPerThreadgroup = 128 (4 simdgroups).
kernel void q4_hc_up_mix_c1(
    device const uint* up_w_u32 [[buffer(0)]],    // [8192, 32] u32
    device const bfloat2* up_sb2 [[buffer(1)]],   // [8192, 4] bfloat2
    device const float* m_in [[buffer(2)]],       // [256]
    device const float* n_in [[buffer(3)]],       // [8192]
    device float* x_out [[buffer(4)]],            // [2048]
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint c0 = (tgid * 4u + sid) * 2u;
    uint c1 = c0 + 1u;

    // Load m[lane*8 .. lane*8+7] ONCE into registers, reused across 2 channels x 4 streams = 8 rows!
    device const float4* m4 = (device const float4*)m_in;
    float4 ma = m4[lane * 2u + 0u];
    float4 mb = m4[lane * 2u + 1u];
    float sum_m = ((ma.x + ma.y) + (ma.z + ma.w)) + ((mb.x + mb.y) + (mb.z + mb.w));
    uint grp = lane >> 3; // 0..3

    ulong r0_0 = (ulong)(0u * Q4_HIDDEN + c0), r1_0 = (ulong)(0u * Q4_HIDDEN + c1);
    ulong r0_1 = (ulong)(1u * Q4_HIDDEN + c0), r1_1 = (ulong)(1u * Q4_HIDDEN + c1);
    ulong r0_2 = (ulong)(2u * Q4_HIDDEN + c0), r1_2 = (ulong)(2u * Q4_HIDDEN + c1);
    ulong r0_3 = (ulong)(3u * Q4_HIDDEN + c0), r1_3 = (ulong)(3u * Q4_HIDDEN + c1);

    // Issue all 8 weight loads in parallel to maximize DRAM MLP!
    uint pw0_0 = up_w_u32[r0_0 * 32ul + (ulong)lane];
    uint pw1_0 = up_w_u32[r1_0 * 32ul + (ulong)lane];
    uint pw0_1 = up_w_u32[r0_1 * 32ul + (ulong)lane];
    uint pw1_1 = up_w_u32[r1_1 * 32ul + (ulong)lane];
    uint pw0_2 = up_w_u32[r0_2 * 32ul + (ulong)lane];
    uint pw1_2 = up_w_u32[r1_2 * 32ul + (ulong)lane];
    uint pw0_3 = up_w_u32[r0_3 * 32ul + (ulong)lane];
    uint pw1_3 = up_w_u32[r1_3 * 32ul + (ulong)lane];

    float2 sb0_0 = float2(up_sb2[r0_0 * 4ul + (ulong)grp]);
    float2 sb1_0 = float2(up_sb2[r1_0 * 4ul + (ulong)grp]);
    float2 sb0_1 = float2(up_sb2[r0_1 * 4ul + (ulong)grp]);
    float2 sb1_1 = float2(up_sb2[r1_1 * 4ul + (ulong)grp]);
    float2 sb0_2 = float2(up_sb2[r0_2 * 4ul + (ulong)grp]);
    float2 sb1_2 = float2(up_sb2[r1_2 * 4ul + (ulong)grp]);
    float2 sb0_3 = float2(up_sb2[r0_3 * 4ul + (ulong)grp]);
    float2 sb1_3 = float2(up_sb2[r1_3 * 4ul + (ulong)grp]);

    float g0_0 = simd_sum(fma(sb0_0.x, q4_word_dot(pw0_0, ma, mb), sb0_0.y * sum_m));
    float g1_0 = simd_sum(fma(sb1_0.x, q4_word_dot(pw1_0, ma, mb), sb1_0.y * sum_m));
    float g0_1 = simd_sum(fma(sb0_1.x, q4_word_dot(pw0_1, ma, mb), sb0_1.y * sum_m));
    float g1_1 = simd_sum(fma(sb1_1.x, q4_word_dot(pw1_1, ma, mb), sb1_1.y * sum_m));
    float g0_2 = simd_sum(fma(sb0_2.x, q4_word_dot(pw0_2, ma, mb), sb0_2.y * sum_m));
    float g1_2 = simd_sum(fma(sb1_2.x, q4_word_dot(pw1_2, ma, mb), sb1_2.y * sum_m));
    float g0_3 = simd_sum(fma(sb0_3.x, q4_word_dot(pw0_3, ma, mb), sb0_3.y * sum_m));
    float g1_3 = simd_sum(fma(sb1_3.x, q4_word_dot(pw1_3, ma, mb), sb1_3.y * sum_m));

    if (lane == 0u) {
        float x0 = q4_sigmoid(g0_0) * n_in[r0_0] + q4_sigmoid(g0_1) * n_in[r0_1]
                 + q4_sigmoid(g0_2) * n_in[r0_2] + q4_sigmoid(g0_3) * n_in[r0_3];
        float x1 = q4_sigmoid(g1_0) * n_in[r1_0] + q4_sigmoid(g1_1) * n_in[r1_1]
                 + q4_sigmoid(g1_2) * n_in[r1_2] + q4_sigmoid(g1_3) * n_in[r1_3];
        x_out[c0] = x0 * 0.25f;
        x_out[c1] = x1 * 0.25f;
    }
}

// A4. Batched Group-RMSNorm (B tokens x 4 streams x 2048)
//     Grid: (4, B, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_group_rmsnorm(
    device const float* h4_in [[buffer(0)]],      // [B, 8192]
    device const bfloat* norm_w [[buffer(1)]],    // [8192] plain folded RMSNorm weight
    device float* n_out [[buffer(2)]],            // [B, 8192]
    constant float& rms_eps [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint st = tgid.x;
    uint b = tgid.y;
    ulong off4 = (ulong)b * 2048ul + (ulong)st * 512ul;
    device const float4* h4 = (device const float4*)h4_in + off4;
    device const bfloat4* w4 = (device const bfloat4*)norm_w + (ulong)st * 512ul;
    device float4* o4 = (device float4*)n_out + off4;

    float4 v0 = h4[tid];
    float4 v1 = h4[tid + 256u];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float tg_sums[8];
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) tg_sums[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = ((tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]))
                + ((tg_sums[4] + tg_sums[5]) + (tg_sums[6] + tg_sums[7]));
    float ir = rsqrt(total * (1.0f / 2048.0f) + rms_eps);
    o4[tid]        = v0 * (ir * float4(w4[tid]));
    o4[tid + 256u] = v1 * (ir * float4(w4[tid + 256u]));
}

// A5. Batched HC Down Activation: splits raw [B, out_rows] -> m[B, 256] & inject_w[B, 4]
//     Grid: (B, 1, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_hc_down_act(
    device const float* raw_down [[buffer(0)]],   // [B, out_rows]
    device float* m_out [[buffer(1)]],            // [B, 256]
    device float* inject_w_out [[buffer(2)]],     // [B, 4]
    constant Q4HcDownParams& p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const float* row = raw_down + (ulong)b * (ulong)p.out_rows;
    uint m_src = (p.has_inject != 0u && p.inject_row_offset == 0u) ? (tid + 4u) : tid;
    m_out[(ulong)b * 256ul + (ulong)tid] = q4_silu(row[m_src] * 0.25f);
    if (p.has_inject != 0u && tid < 4u) {
        inject_w_out[(ulong)b * 4ul + (ulong)tid] = 2.0f * q4_sigmoid(row[p.inject_row_offset + tid] * 0.25f);
    }
}

// A6. Batched Fused Mix-Up + Sigmoid + 4-Stream Mean -> batch_x[B, 2048]
//     Grid: (2048 / 4 = 512, B, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_hc_up_mix(
    device const uint* up_w_u32 [[buffer(0)]],    // [8192, 32] u32
    device const bfloat2* up_sb2 [[buffer(1)]],   // [8192, 4] bfloat2
    device const float* batch_m [[buffer(2)]],    // [B, 256]
    device const float* batch_n [[buffer(3)]],    // [B, 8192]
    device float* batch_x [[buffer(4)]],          // [B, 2048]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint c = tgid.x * 4u + sid;
    uint b = tgid.y;

    device const float4* m4 = (device const float4*)(batch_m + (ulong)b * 256ul);
    float4 ma = m4[lane * 2u + 0u];
    float4 mb = m4[lane * 2u + 1u];
    float sum_m = ((ma.x + ma.y) + (ma.z + ma.w)) + ((mb.x + mb.y) + (mb.z + mb.w));
    uint grp = lane >> 3;

    device const float* n_row = batch_n + (ulong)b * (ulong)Q4_HC_DIM;
    float x_acc = 0.0f;
    #pragma unroll
    for (uint st = 0u; st < 4u; ++st) {
        ulong r = (ulong)(st * Q4_HIDDEN + c);
        uint pw = up_w_u32[r * 32ul + (ulong)lane];
        float2 sb = float2(up_sb2[r * 4ul + (ulong)grp]);
        float g_raw = simd_sum(fma(sb.x, q4_word_dot(pw, ma, mb), sb.y * sum_m));
        if (lane == 0u) {
            x_acc += q4_sigmoid(g_raw) * n_row[r];
        }
    }
    if (lane == 0u) {
        batch_x[(ulong)b * (ulong)Q4_HIDDEN + (ulong)c] = x_acc * 0.25f;
    }
}

// A6b. Batched Bandwidth-Saturated Mix-Up + Sigmoid + 4-Stream Mean for 2 <= B <= 8
//      Reads up_w[8192, 256] ONCE across all B tokens with 512 TGs (12.8 waves on 40 cores!)
//      and bit-for-bit identical arithmetic to q4_batch_hc_up_mix.
//      Grid: (2048 / 4 = 512, 1, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_hc_up_mix_sgmm_m8(
    device const uint* up_w_u32 [[buffer(0)]],    // [8192, 32] u32
    device const bfloat2* up_sb2 [[buffer(1)]],   // [8192, 4] bfloat2
    device const float* batch_m [[buffer(2)]],    // [B, 256]
    device const float* batch_n [[buffer(3)]],    // [B, 8192]
    device float* batch_x [[buffer(4)]],          // [B, 2048]
    constant uint& batch_size [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint c = tgid * 4u + sid;
    uint grp = lane >> 3;

    float x_acc[8];
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) x_acc[b] = 0.0f;

    #pragma unroll
    for (uint st = 0u; st < 4u; ++st) {
        ulong r = (ulong)(st * Q4_HIDDEN + c);
        uint pw = up_w_u32[r * 32ul + (ulong)lane];
        float2 sb = float2(up_sb2[r * 4ul + (ulong)grp]);
        for (uint b = 0u; b < batch_size; ++b) {
            device const float4* m4 = (device const float4*)(batch_m + (ulong)b * 256ul);
            float4 ma = m4[lane * 2u + 0u];
            float4 mb = m4[lane * 2u + 1u];
            float sum_m = ((ma.x + ma.y) + (ma.z + ma.w)) + ((mb.x + mb.y) + (mb.z + mb.w));
            float g_raw = simd_sum(fma(sb.x, q4_word_dot(pw, ma, mb), sb.y * sum_m));
            if (lane == 0u) {
                x_acc[b] += q4_sigmoid(g_raw) * batch_n[(ulong)b * (ulong)Q4_HC_DIM + r];
            }
        }
    }

    if (lane == 0u) {
        for (uint b = 0u; b < batch_size; ++b) {
            batch_x[(ulong)b * (ulong)Q4_HIDDEN + (ulong)c] = x_acc[b] * 0.25f;
        }
    }
}

// A6c. 4-Stream Fused Pure-FP32 SGMM Mix-Up + Sigmoid + Mean for 9 <= B < 256 (BM=32, BN=64 = 16ch x 4st, 7.0 KiB SRAM!)
//      All 4 streams computed in ONE K-loop with exact per-group (sb.x * dot(nibble, m) + sb.y * sum_m)!
//      Grid: (2048 / 16 = 128, ceil(B / 32), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_hc_up_mix_sgmm_m32(
    device const uint* up_w_u32 [[buffer(0)]],    // [8192, 32] u32
    device const bfloat2* up_sb2 [[buffer(1)]],   // [8192, 4] bfloat2
    device const float* batch_m [[buffer(2)]],    // [B, 256]
    device const float* batch_n [[buffer(3)]],    // [B, 8192]
    device float* batch_x [[buffer(4)]],          // [B, 2048]
    constant uint& batch_size [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint c_base = tgid.x * 16u;
    uint b_base = tgid.y * 32u;
    if (b_base >= batch_size) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[32][16];      // 2.0 KiB (reused in epilogue for cross-SG stream sum!)
    threadgroup float Bs[64][16];      // 4.0 KiB
    threadgroup float sum_m_tg[4][32]; // 0.5 KiB
    threadgroup float2 sb_tg[64];      // 0.5 KiB -> 7.0 KiB total <= 7.5 KiB (4 TGs/core!)

    for (uint m = sid; m < 32u; m += 4u) {
        if (b_base + m < batch_size) {
            device const float2* mr2 = (device const float2*)(batch_m + (ulong)(b_base + m) * 256ul);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                float2 v = mr2[g * 32u + lane];
                float sm = simd_sum(v.x + v.y);
                if (lane == 0u) sum_m_tg[g][m] = sm;
            }
        } else if (lane == 0u) {
            sum_m_tg[0][m] = 0.0f; sum_m_tg[1][m] = 0.0f;
            sum_m_tg[2][m] = 0.0f; sum_m_tg[3][m] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;      // 0..63 -> w_st = wn>>4 (0..3), w_c = wn&15 (0..15)
    uint wk = tid & 1u;
    uint bk = wk << 3;
    bool a_ok = (b_base + am < batch_size);
    device const float* m_row = batch_m + (ulong)(a_ok ? (b_base + am) : 0u) * 256ul;
    ulong r_row = (ulong)((wn >> 4) * Q4_HIDDEN + c_base + (wn & 15u));
    device const uint* w_ptr = up_w_u32 + r_row * 32ul + (ulong)wk;
    ulong sb_row_t = (ulong)((tid >> 4) * Q4_HIDDEN + c_base + (tid & 15u));

    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    float g00_0 = 0.0f, g00_1 = 0.0f, g01_0 = 0.0f, g01_1 = 0.0f;
    float g02_0 = 0.0f, g02_1 = 0.0f, g03_0 = 0.0f, g03_1 = 0.0f;
    float g10_0 = 0.0f, g10_1 = 0.0f, g11_0 = 0.0f, g11_1 = 0.0f;
    float g12_0 = 0.0f, g12_1 = 0.0f, g13_0 = 0.0f, g13_1 = 0.0f;

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (tid < 64u) {
            sb_tg[tid] = float2(up_sb2[sb_row_t * 4ul + (ulong)g]);
        }
        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint g_base = g << 6;
        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            uint k_base = g_base + k_sub;
            *(threadgroup float4*)(&As[am][a_col]) = a_ok ? *(device const float4*)(m_row + k_base + a_col) : float4(0.0f);

            uint p0 = *w_ptr; w_ptr += 2u;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u));
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &As[sg_m + 0u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(a1, &As[sg_m + 8u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n +  0u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[sg_n +  8u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b2, &Bs[sg_n + 16u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b3, &Bs[sg_n + 24u][ks], 16, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #define HC4_GACC(am, rm_o, rn_o, o0, o1) do { \
            float _sm = sum_m_tg[g][sg_m + (rm_o) + r_lane]; \
            float2 _s0 = sb_tg[sg_n + (rn_o) + c_lane + 0u]; \
            float2 _s1 = sb_tg[sg_n + (rn_o) + c_lane + 1u]; \
            (o0) += fma(_s0.x, (am).thread_elements()[0], _s0.y * _sm); \
            (o1) += fma(_s1.x, (am).thread_elements()[1], _s1.y * _sm); \
        } while (0)
        HC4_GACC(acc00, 0u,  0u, g00_0, g00_1); HC4_GACC(acc01, 0u,  8u, g01_0, g01_1);
        HC4_GACC(acc02, 0u, 16u, g02_0, g02_1); HC4_GACC(acc03, 0u, 24u, g03_0, g03_1);
        HC4_GACC(acc10, 8u,  0u, g10_0, g10_1); HC4_GACC(acc11, 8u,  8u, g11_0, g11_1);
        HC4_GACC(acc12, 8u, 16u, g12_0, g12_1); HC4_GACC(acc13, 8u, 24u, g13_0, g13_1);
        #undef HC4_GACC
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint st_a = (sid & 1u) * 2u;
    uint st_b = st_a + 1u;

    float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
    float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;

    #define HC4_PAIR(rm_o, ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3, p0, p1, p2, p3) do { \
        uint _lm = sg_m + (rm_o) + r_lane; \
        uint _gm = b_base + _lm; \
        if (_gm < batch_size) { \
            device const float* _na = batch_n + (ulong)_gm * (ulong)Q4_HC_DIM + (ulong)(st_a * Q4_HIDDEN + c_base); \
            device const float* _nb = batch_n + (ulong)_gm * (ulong)Q4_HC_DIM + (ulong)(st_b * Q4_HIDDEN + c_base); \
            float _a0 = q4_sigmoid((ga0)) * _na[c_lane + 0u], _b0 = q4_sigmoid((gb0)) * _nb[c_lane + 0u]; \
            float _a1 = q4_sigmoid((ga1)) * _na[c_lane + 1u], _b1 = q4_sigmoid((gb1)) * _nb[c_lane + 1u]; \
            float _a2 = q4_sigmoid((ga2)) * _na[8u + c_lane + 0u], _b2 = q4_sigmoid((gb2)) * _nb[8u + c_lane + 0u]; \
            float _a3 = q4_sigmoid((ga3)) * _na[8u + c_lane + 1u], _b3 = q4_sigmoid((gb3)) * _nb[8u + c_lane + 1u]; \
            if ((sid & 1u) == 1u) { \
                As[_lm][c_lane + 0u] = _a0; As[_lm][c_lane + 1u] = _a1; \
                As[_lm][8u + c_lane + 0u] = _a2; As[_lm][8u + c_lane + 1u] = _a3; \
                Bs[_lm][c_lane + 0u] = _b0; Bs[_lm][c_lane + 1u] = _b1; \
                Bs[_lm][8u + c_lane + 0u] = _b2; Bs[_lm][8u + c_lane + 1u] = _b3; \
            } else { \
                (p0) = _a0 + _b0; (p1) = _a1 + _b1; (p2) = _a2 + _b2; (p3) = _a3 + _b3; \
            } \
        } \
    } while (0)
    HC4_PAIR(0u, g00_0, g00_1, g01_0, g01_1, g02_0, g02_1, g03_0, g03_1, r0_0, r0_1, r0_2, r0_3);
    HC4_PAIR(8u, g10_0, g10_1, g11_0, g11_1, g12_0, g12_1, g13_0, g13_1, r1_0, r1_1, r1_2, r1_3);
    #undef HC4_PAIR

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sid & 1u) == 0u) {
        #define HC4_STORE(rm_o, p0, p1, p2, p3) do { \
            uint _lm = sg_m + (rm_o) + r_lane; \
            uint _gm = b_base + _lm; \
            if (_gm < batch_size) { \
                device float* _dst = batch_x + (ulong)_gm * (ulong)Q4_HIDDEN + (ulong)c_base; \
                _dst[c_lane + 0u]      = (((p0) + As[_lm][c_lane + 0u]) + Bs[_lm][c_lane + 0u]) * 0.25f; \
                _dst[c_lane + 1u]      = (((p1) + As[_lm][c_lane + 1u]) + Bs[_lm][c_lane + 1u]) * 0.25f; \
                _dst[8u + c_lane + 0u] = (((p2) + As[_lm][8u + c_lane + 0u]) + Bs[_lm][8u + c_lane + 0u]) * 0.25f; \
                _dst[8u + c_lane + 1u] = (((p3) + As[_lm][8u + c_lane + 1u]) + Bs[_lm][8u + c_lane + 1u]) * 0.25f; \
            } \
        } while (0)
        HC4_STORE(0u, r0_0, r0_1, r0_2, r0_3);
        HC4_STORE(8u, r1_0, r1_1, r1_2, r1_3);
        #undef HC4_STORE
    }
}

// A6d. 4-Stream Fused Pure-FP32 SGMM Mix-Up + Sigmoid + Mean for B >= 256 (BM=64, BN=64 = 16ch x 4st, 9.5 KiB SRAM!)
//      2x fewer dequants & barriers vs m32, exact per-group (sb.x * dot(nibble, m) + sb.y * sum_m), 3 TGs/core!
//      Grid: (2048 / 16 = 128, ceil(B / 64), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_hc_up_mix_sgmm_m64(
    device const uint* up_w_u32 [[buffer(0)]],    // [8192, 32] u32
    device const bfloat2* up_sb2 [[buffer(1)]],   // [8192, 4] bfloat2
    device const float* batch_m [[buffer(2)]],    // [B, 256]
    device const float* batch_n [[buffer(3)]],    // [B, 8192]
    device float* batch_x [[buffer(4)]],          // [B, 2048]
    constant uint& batch_size [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint c_base = tgid.x * 16u;
    uint b_base = tgid.y * 64u;
    if (b_base >= batch_size) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sid >> 1) * 32u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[64][16];      // 4.0 KiB (reused in epilogue for cross-SG stream sum!)
    threadgroup float Bs[64][16];      // 4.0 KiB
    threadgroup float sum_m_tg[4][64]; // 1.0 KiB
    threadgroup float2 sb_tg[64];      // 0.5 KiB -> 9.5 KiB total <= 10.6 KiB (3 TGs/core!)

    for (uint m = sid; m < 64u; m += 4u) {
        if (b_base + m < batch_size) {
            device const float2* mr2 = (device const float2*)(batch_m + (ulong)(b_base + m) * 256ul);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                float2 v = mr2[g * 32u + lane];
                float sm = simd_sum(v.x + v.y);
                if (lane == 0u) sum_m_tg[g][m] = sm;
            }
        } else if (lane == 0u) {
            sum_m_tg[0][m] = 0.0f; sum_m_tg[1][m] = 0.0f;
            sum_m_tg[2][m] = 0.0f; sum_m_tg[3][m] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint am0 = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;
    uint wk = tid & 1u;
    uint bk = wk << 3;
    bool a_ok0 = (b_base + am0 < batch_size);
    bool a_ok1 = (b_base + am0 + 32u < batch_size);
    device const float* m_row0 = batch_m + (ulong)(a_ok0 ? (b_base + am0) : 0u) * 256ul;
    device const float* m_row1 = batch_m + (ulong)(a_ok1 ? (b_base + am0 + 32u) : 0u) * 256ul;
    ulong r_row = (ulong)((wn >> 4) * Q4_HIDDEN + c_base + (wn & 15u));
    device const uint* w_ptr = up_w_u32 + r_row * 32ul + (ulong)wk;
    ulong sb_row_t = (ulong)((tid >> 4) * Q4_HIDDEN + c_base + (tid & 15u));

    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    float g00_0 = 0.0f, g00_1 = 0.0f, g01_0 = 0.0f, g01_1 = 0.0f;
    float g02_0 = 0.0f, g02_1 = 0.0f, g03_0 = 0.0f, g03_1 = 0.0f;
    float g10_0 = 0.0f, g10_1 = 0.0f, g11_0 = 0.0f, g11_1 = 0.0f;
    float g12_0 = 0.0f, g12_1 = 0.0f, g13_0 = 0.0f, g13_1 = 0.0f;
    float g20_0 = 0.0f, g20_1 = 0.0f, g21_0 = 0.0f, g21_1 = 0.0f;
    float g22_0 = 0.0f, g22_1 = 0.0f, g23_0 = 0.0f, g23_1 = 0.0f;
    float g30_0 = 0.0f, g30_1 = 0.0f, g31_0 = 0.0f, g31_1 = 0.0f;
    float g32_0 = 0.0f, g32_1 = 0.0f, g33_0 = 0.0f, g33_1 = 0.0f;

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (tid < 64u) {
            sb_tg[tid] = float2(up_sb2[sb_row_t * 4ul + (ulong)g]);
        }
        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint g_base = g << 6;
        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            uint k_base = g_base + k_sub;
            *(threadgroup float4*)(&As[am0][a_col])       = a_ok0 ? *(device const float4*)(m_row0 + k_base + a_col) : float4(0.0f);
            *(threadgroup float4*)(&As[am0 + 32u][a_col]) = a_ok1 ? *(device const float4*)(m_row1 + k_base + a_col) : float4(0.0f);

            uint p0 = *w_ptr; w_ptr += 2u;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u));
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;
                simdgroup_load(a0, &As[sg_m +  0u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(a1, &As[sg_m +  8u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(a2, &As[sg_m + 16u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(a3, &As[sg_m + 24u][ks], 16, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n +  0u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[sg_n +  8u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b2, &Bs[sg_n + 16u][ks], 16, ulong2(0, 0), true);
                simdgroup_load(b3, &Bs[sg_n + 24u][ks], 16, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
                simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
                simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
                simdgroup_multiply_accumulate(acc22, a2, b2, acc22);
                simdgroup_multiply_accumulate(acc23, a2, b3, acc23);
                simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
                simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
                simdgroup_multiply_accumulate(acc32, a3, b2, acc32);
                simdgroup_multiply_accumulate(acc33, a3, b3, acc33);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #define HC4M64_GACC(am, rm_o, rn_o, o0, o1) do { \
            float _sm = sum_m_tg[g][sg_m + (rm_o) + r_lane]; \
            float2 _s0 = sb_tg[sg_n + (rn_o) + c_lane + 0u]; \
            float2 _s1 = sb_tg[sg_n + (rn_o) + c_lane + 1u]; \
            (o0) += fma(_s0.x, (am).thread_elements()[0], _s0.y * _sm); \
            (o1) += fma(_s1.x, (am).thread_elements()[1], _s1.y * _sm); \
        } while (0)
        HC4M64_GACC(acc00,  0u,  0u, g00_0, g00_1); HC4M64_GACC(acc01,  0u,  8u, g01_0, g01_1);
        HC4M64_GACC(acc02,  0u, 16u, g02_0, g02_1); HC4M64_GACC(acc03,  0u, 24u, g03_0, g03_1);
        HC4M64_GACC(acc10,  8u,  0u, g10_0, g10_1); HC4M64_GACC(acc11,  8u,  8u, g11_0, g11_1);
        HC4M64_GACC(acc12,  8u, 16u, g12_0, g12_1); HC4M64_GACC(acc13,  8u, 24u, g13_0, g13_1);
        HC4M64_GACC(acc20, 16u,  0u, g20_0, g20_1); HC4M64_GACC(acc21, 16u,  8u, g21_0, g21_1);
        HC4M64_GACC(acc22, 16u, 16u, g22_0, g22_1); HC4M64_GACC(acc23, 16u, 24u, g23_0, g23_1);
        HC4M64_GACC(acc30, 24u,  0u, g30_0, g30_1); HC4M64_GACC(acc31, 24u,  8u, g31_0, g31_1);
        HC4M64_GACC(acc32, 24u, 16u, g32_0, g32_1); HC4M64_GACC(acc33, 24u, 24u, g33_0, g33_1);
        #undef HC4M64_GACC
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint st_a = (sid & 1u) * 2u;
    uint st_b = st_a + 1u;

    float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
    float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;
    float r2_0 = 0.0f, r2_1 = 0.0f, r2_2 = 0.0f, r2_3 = 0.0f;
    float r3_0 = 0.0f, r3_1 = 0.0f, r3_2 = 0.0f, r3_3 = 0.0f;

    #define HC4M64_PAIR(rm_o, ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3, p0, p1, p2, p3) do { \
        uint _lm = sg_m + (rm_o) + r_lane; \
        uint _gm = b_base + _lm; \
        if (_gm < batch_size) { \
            device const float* _na = batch_n + (ulong)_gm * (ulong)Q4_HC_DIM + (ulong)(st_a * Q4_HIDDEN + c_base); \
            device const float* _nb = batch_n + (ulong)_gm * (ulong)Q4_HC_DIM + (ulong)(st_b * Q4_HIDDEN + c_base); \
            float _a0 = q4_sigmoid((ga0)) * _na[c_lane + 0u], _b0 = q4_sigmoid((gb0)) * _nb[c_lane + 0u]; \
            float _a1 = q4_sigmoid((ga1)) * _na[c_lane + 1u], _b1 = q4_sigmoid((gb1)) * _nb[c_lane + 1u]; \
            float _a2 = q4_sigmoid((ga2)) * _na[8u + c_lane + 0u], _b2 = q4_sigmoid((gb2)) * _nb[8u + c_lane + 0u]; \
            float _a3 = q4_sigmoid((ga3)) * _na[8u + c_lane + 1u], _b3 = q4_sigmoid((gb3)) * _nb[8u + c_lane + 1u]; \
            if ((sid & 1u) == 1u) { \
                As[_lm][c_lane + 0u] = _a0; As[_lm][c_lane + 1u] = _a1; \
                As[_lm][8u + c_lane + 0u] = _a2; As[_lm][8u + c_lane + 1u] = _a3; \
                Bs[_lm][c_lane + 0u] = _b0; Bs[_lm][c_lane + 1u] = _b1; \
                Bs[_lm][8u + c_lane + 0u] = _b2; Bs[_lm][8u + c_lane + 1u] = _b3; \
            } else { \
                (p0) = _a0 + _b0; (p1) = _a1 + _b1; (p2) = _a2 + _b2; (p3) = _a3 + _b3; \
            } \
        } \
    } while (0)
    HC4M64_PAIR( 0u, g00_0, g00_1, g01_0, g01_1, g02_0, g02_1, g03_0, g03_1, r0_0, r0_1, r0_2, r0_3);
    HC4M64_PAIR( 8u, g10_0, g10_1, g11_0, g11_1, g12_0, g12_1, g13_0, g13_1, r1_0, r1_1, r1_2, r1_3);
    HC4M64_PAIR(16u, g20_0, g20_1, g21_0, g21_1, g22_0, g22_1, g23_0, g23_1, r2_0, r2_1, r2_2, r2_3);
    HC4M64_PAIR(24u, g30_0, g30_1, g31_0, g31_1, g32_0, g32_1, g33_0, g33_1, r3_0, r3_1, r3_2, r3_3);
    #undef HC4M64_PAIR

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sid & 1u) == 0u) {
        #define HC4M64_STORE(rm_o, p0, p1, p2, p3) do { \
            uint _lm = sg_m + (rm_o) + r_lane; \
            uint _gm = b_base + _lm; \
            if (_gm < batch_size) { \
                device float* _dst = batch_x + (ulong)_gm * (ulong)Q4_HIDDEN + (ulong)c_base; \
                _dst[c_lane + 0u]      = (((p0) + As[_lm][c_lane + 0u]) + Bs[_lm][c_lane + 0u]) * 0.25f; \
                _dst[c_lane + 1u]      = (((p1) + As[_lm][c_lane + 1u]) + Bs[_lm][c_lane + 1u]) * 0.25f; \
                _dst[8u + c_lane + 0u] = (((p2) + As[_lm][8u + c_lane + 0u]) + Bs[_lm][8u + c_lane + 0u]) * 0.25f; \
                _dst[8u + c_lane + 1u] = (((p3) + As[_lm][8u + c_lane + 1u]) + Bs[_lm][8u + c_lane + 1u]) * 0.25f; \
            } \
        } while (0)
        HC4M64_STORE( 0u, r0_0, r0_1, r0_2, r0_3);
        HC4M64_STORE( 8u, r1_0, r1_1, r1_2, r1_3);
        HC4M64_STORE(16u, r2_0, r2_1, r2_2, r2_3);
        HC4M64_STORE(24u, r3_0, r3_1, r3_2, r3_3);
        #undef HC4M64_STORE
    }
}

// ============================================================================
// SECTION B: LAYER-1 PLE BLOCK (GATE + DILATED CONV1D k=4, d=3 + RESIDUAL ADD)
// ============================================================================

struct Q4PleParams {
    uint batch_size;
    uint seq_slot;
    uint is_single_seq_prefill;
    float rms_eps;
};

// B1. C=1 Fused PLE Gate + Norm_Conv + Dilated Conv1d (k=4, d=3, 9-tok state) + H += out
//     Input `ple_kv`: [10240] = key_proj[8192] + value_proj[2048].
//     `ple_conv_state`: [max_seqs, 9, 8192] f32.
//     Grid: (4 streams, 1, 1), threadsPerThreadgroup = 256 (1 TG per 2048-dim stream).
kernel void q4_ple_gate_conv_add_c1(
    device float* h4 [[buffer(0)]],                // [8192] in-place H += out
    device const float* ple_kv [[buffer(1)]],      // [10240] = keys[8192] + value[2048]
    device const bfloat* norm_key [[buffer(2)]],   // [8192] plain folded RMSNorm weight
    device const bfloat* norm_query [[buffer(3)]], // [8192] plain folded RMSNorm weight
    device const bfloat* norm_conv [[buffer(4)]],  // [8192] plain folded RMSNorm weight
    device const bfloat* conv_w [[buffer(5)]],     // [8192, 4] BF16
    device float* ple_conv_state [[buffer(6)]],    // [max_seqs, 9, 8192]
    constant Q4PleParams& p [[buffer(7)]],
    uint st [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_k_sq[8];
    threadgroup float tg_q_sq[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_g_sq[8];

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint st_off = st * Q4_HIDDEN;

    device const float4* k4_raw = (device const float4*)(ple_kv + st_off);
    device const float4* v4_raw = (device const float4*)(ple_kv + Q4_HC_DIM);
    device const float4* q4_raw = (device const float4*)(h4 + st_off);
    device const bfloat4* nk4 = (device const bfloat4*)(norm_key + st_off);
    device const bfloat4* nq4 = (device const bfloat4*)(norm_query + st_off);
    device const bfloat4* nc4 = (device const bfloat4*)(norm_conv + st_off);

    float4 ka = k4_raw[tid], kb = k4_raw[tid + 256u];
    float4 qa = q4_raw[tid], qb = q4_raw[tid + 256u];
    float4 va = v4_raw[tid], vb = v4_raw[tid + 256u];

    float k_sq = simd_sum(dot(ka, ka) + dot(kb, kb));
    float q_sq = simd_sum(dot(qa, qa) + dot(qb, qb));
    float v_sq = simd_sum(dot(va, va) + dot(vb, vb));
    if (lane == 0u) {
        tg_k_sq[sid] = k_sq;
        tg_q_sq[sid] = q_sq;
        tg_g_sq[sid] = v_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_k = rsqrt((((tg_k_sq[0] + tg_k_sq[1]) + (tg_k_sq[2] + tg_k_sq[3]))
                       + ((tg_k_sq[4] + tg_k_sq[5]) + (tg_k_sq[6] + tg_k_sq[7]))) * (1.0f / 2048.0f) + p.rms_eps);
    float inv_q = rsqrt((((tg_q_sq[0] + tg_q_sq[1]) + (tg_q_sq[2] + tg_q_sq[3]))
                       + ((tg_q_sq[4] + tg_q_sq[5]) + (tg_q_sq[6] + tg_q_sq[7]))) * (1.0f / 2048.0f) + p.rms_eps);

    float4 kn_a = ka * (inv_k * float4(nk4[tid]));
    float4 kn_b = kb * (inv_k * float4(nk4[tid + 256u]));
    float4 qn_a = qa * (inv_q * float4(nq4[tid]));
    float4 qn_b = qb * (inv_q * float4(nq4[tid + 256u]));

    float d_part = simd_sum(dot(kn_a, qn_a) + dot(kn_b, qn_b));
    if (lane == 0u) tg_dot[sid] = d_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = (((tg_dot[0] + tg_dot[1]) + (tg_dot[2] + tg_dot[3]))
             + ((tg_dot[4] + tg_dot[5]) + (tg_dot[6] + tg_dot[7]))) * (1.0f / sqrt(2048.0f));
    float g_signed_sqrt = copysign(sqrt(max(abs(g), 1e-6f)), g);
    float alpha = q4_sigmoid(g_signed_sqrt);

    // gated[s] = alpha * v -> group_rmsnorm(gated[s]) has inv_rms = rsqrt(mean((alpha*v)^2) + eps)
    float total_v_sq = ((tg_g_sq[0] + tg_g_sq[1]) + (tg_g_sq[2] + tg_g_sq[3]))
                     + ((tg_g_sq[4] + tg_g_sq[5]) + (tg_g_sq[6] + tg_g_sq[7]));
    float inv_g = rsqrt((total_v_sq * alpha * alpha) * (1.0f / 2048.0f) + p.rms_eps);

    float4 gated_a = va * alpha;
    float4 gated_b = vb * alpha;
    float4 u_a = gated_a * (inv_g * float4(nc4[tid]));
    float4 u_b = gated_b * (inv_g * float4(nc4[tid + 256u]));

    // Dilated depthwise conv1d (kernel=4, dilation=3, 9-token state):
    // taps: state[0] (t-9), state[3] (t-6), state[6] (t-3), u_cur (t).
    // Shift state[i] = state[i+1] for i=0..7, state[8] = u_cur.
    device float* st_base = ple_conv_state + (ulong)p.seq_slot * 9ul * (ulong)Q4_HC_DIM;

    uint idxs[2] = { tid, tid + 256u };
    float4 gateds[2] = { gated_a, gated_b };
    float4 us[2] = { u_a, u_b };
    float4 qs[2] = { qa, qb };
    device float4* h4_out = (device float4*)(h4 + st_off);

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint base_c = st_off + idxs[pass] * 4u;
        float4 u_cur = us[pass];
        float4 conv_res = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint ch = base_c + k;
            float s0 = st_base[0ul * (ulong)Q4_HC_DIM + ch];
            float s1 = st_base[1ul * (ulong)Q4_HC_DIM + ch];
            float s2 = st_base[2ul * (ulong)Q4_HC_DIM + ch];
            float s3 = st_base[3ul * (ulong)Q4_HC_DIM + ch];
            float s4 = st_base[4ul * (ulong)Q4_HC_DIM + ch];
            float s5 = st_base[5ul * (ulong)Q4_HC_DIM + ch];
            float s6 = st_base[6ul * (ulong)Q4_HC_DIM + ch];
            float s7 = st_base[7ul * (ulong)Q4_HC_DIM + ch];
            float s8 = st_base[8ul * (ulong)Q4_HC_DIM + ch];
            float u_ch = u_cur[k];

            device const bfloat* w_ch = conv_w + (ulong)ch * 4ul;
            float c_out = fma(s0, float(w_ch[0]),
                          fma(s3, float(w_ch[1]),
                          fma(s6, float(w_ch[2]), u_ch * float(w_ch[3]))));
            conv_res[k] = q4_silu(c_out);

            st_base[0ul * (ulong)Q4_HC_DIM + ch] = s1;
            st_base[1ul * (ulong)Q4_HC_DIM + ch] = s2;
            st_base[2ul * (ulong)Q4_HC_DIM + ch] = s3;
            st_base[3ul * (ulong)Q4_HC_DIM + ch] = s4;
            st_base[4ul * (ulong)Q4_HC_DIM + ch] = s5;
            st_base[5ul * (ulong)Q4_HC_DIM + ch] = s6;
            st_base[6ul * (ulong)Q4_HC_DIM + ch] = s7;
            st_base[7ul * (ulong)Q4_HC_DIM + ch] = s8;
            st_base[8ul * (ulong)Q4_HC_DIM + ch] = u_ch;
        }
        h4_out[idxs[pass]] = qs[pass] + gateds[pass] + conv_res;
    }
}

// B2. Batched PLE Gate Prep (parallel across B tokens x 4 streams):
//     Computes `batch_gated[B, 8192]` and `batch_u[B, 8192] = group_rmsnorm(gated, norm_conv)`.
//     Grid: (4, B, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_ple_gate_prep(
    device const float* batch_h4 [[buffer(0)]],      // [B, 8192]
    device const float* batch_ple_kv [[buffer(1)]],  // [B, 10240]
    device const bfloat* norm_key [[buffer(2)]],     // [8192]
    device const bfloat* norm_query [[buffer(3)]],   // [8192]
    device const bfloat* norm_conv [[buffer(4)]],    // [8192]
    device float* batch_gated [[buffer(5)]],         // [B, 8192]
    device float* batch_u [[buffer(6)]],             // [B, 8192]
    constant Q4PleParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint st = tgid.x;
    uint b = tgid.y;
    uint st_off = st * Q4_HIDDEN;

    threadgroup float tg_k_sq[8];
    threadgroup float tg_q_sq[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_v_sq[8];

    uint sid = tid >> 5;
    uint lane = tid & 31u;

    device const float* kv_row = batch_ple_kv + (ulong)b * 10240ul;
    device const float4* k4 = (device const float4*)(kv_row + st_off);
    device const float4* v4 = (device const float4*)(kv_row + Q4_HC_DIM);
    device const float4* q4 = (device const float4*)(batch_h4 + (ulong)b * (ulong)Q4_HC_DIM + st_off);
    device const bfloat4* nk4 = (device const bfloat4*)(norm_key + st_off);
    device const bfloat4* nq4 = (device const bfloat4*)(norm_query + st_off);
    device const bfloat4* nc4 = (device const bfloat4*)(norm_conv + st_off);

    float4 ka = k4[tid], kb = k4[tid + 256u];
    float4 qa = q4[tid], qb = q4[tid + 256u];
    float4 va = v4[tid], vb = v4[tid + 256u];

    float k_sq = simd_sum(dot(ka, ka) + dot(kb, kb));
    float q_sq = simd_sum(dot(qa, qa) + dot(qb, qb));
    float v_sq = simd_sum(dot(va, va) + dot(vb, vb));
    if (lane == 0u) {
        tg_k_sq[sid] = k_sq;
        tg_q_sq[sid] = q_sq;
        tg_v_sq[sid] = v_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_k = rsqrt((((tg_k_sq[0] + tg_k_sq[1]) + (tg_k_sq[2] + tg_k_sq[3]))
                       + ((tg_k_sq[4] + tg_k_sq[5]) + (tg_k_sq[6] + tg_k_sq[7]))) * (1.0f / 2048.0f) + p.rms_eps);
    float inv_q = rsqrt((((tg_q_sq[0] + tg_q_sq[1]) + (tg_q_sq[2] + tg_q_sq[3]))
                       + ((tg_q_sq[4] + tg_q_sq[5]) + (tg_q_sq[6] + tg_q_sq[7]))) * (1.0f / 2048.0f) + p.rms_eps);

    float4 kn_a = ka * (inv_k * float4(nk4[tid]));
    float4 kn_b = kb * (inv_k * float4(nk4[tid + 256u]));
    float4 qn_a = qa * (inv_q * float4(nq4[tid]));
    float4 qn_b = qb * (inv_q * float4(nq4[tid + 256u]));

    float d_part = simd_sum(dot(kn_a, qn_a) + dot(kn_b, qn_b));
    if (lane == 0u) tg_dot[sid] = d_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = (((tg_dot[0] + tg_dot[1]) + (tg_dot[2] + tg_dot[3]))
             + ((tg_dot[4] + tg_dot[5]) + (tg_dot[6] + tg_dot[7]))) * (1.0f / sqrt(2048.0f));
    float alpha = q4_sigmoid(copysign(sqrt(max(abs(g), 1e-6f)), g));

    float total_v_sq = ((tg_v_sq[0] + tg_v_sq[1]) + (tg_v_sq[2] + tg_v_sq[3]))
                     + ((tg_v_sq[4] + tg_v_sq[5]) + (tg_v_sq[6] + tg_v_sq[7]));
    float inv_g = rsqrt((total_v_sq * alpha * alpha) * (1.0f / 2048.0f) + p.rms_eps);

    ulong dst4 = ((ulong)b * (ulong)Q4_HC_DIM + (ulong)st_off) >> 2;
    device float4* gd4 = (device float4*)batch_gated + dst4;
    device float4* ud4 = (device float4*)batch_u + dst4;

    float4 ga = va * alpha, gb = vb * alpha;
    gd4[tid]        = ga;
    gd4[tid + 256u] = gb;
    ud4[tid]        = ga * (inv_g * float4(nc4[tid]));
    ud4[tid + 256u] = gb * (inv_g * float4(nc4[tid + 256u]));
}

// B3. Batched PLE Dilated Conv1d + Residual Add (supports both single-seq prefill & multi-seq C=2..16!)
//     1 thread per channel (0..8191): for prefill, scans t=0..B-1 in registers (ZERO O(T) DRAM state!).
//     Grid: (8192 / 128 = 64, num_seqs_or_1, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_ple_conv_add(
    device float* batch_h4 [[buffer(0)]],          // [B, 8192]
    device const float* batch_gated [[buffer(1)]], // [B, 8192]
    device const float* batch_u [[buffer(2)]],     // [B, 8192]
    device const bfloat* conv_w [[buffer(3)]],     // [8192, 4]
    device float* ple_conv_state [[buffer(4)]],    // [max_seqs, 9, 8192]
    device const uint* seq_ids [[buffer(5)]],      // [B]
    constant Q4PleParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint ch = tgid.x * 128u + tid;
    if (ch >= Q4_HC_DIM) return;

    device const bfloat* w_ch = conv_w + (ulong)ch * 4ul;
    float w0 = float(w_ch[0]), w1 = float(w_ch[1]), w2 = float(w_ch[2]), w3 = float(w_ch[3]);

    if (p.is_single_seq_prefill != 0u) {
        uint seq_slot = seq_ids[0];
        device float* st_base = ple_conv_state + (ulong)seq_slot * 9ul * (ulong)Q4_HC_DIM + (ulong)ch;
        float s0 = st_base[0ul * Q4_HC_DIM], s1 = st_base[1ul * Q4_HC_DIM], s2 = st_base[2ul * Q4_HC_DIM];
        float s3 = st_base[3ul * Q4_HC_DIM], s4 = st_base[4ul * Q4_HC_DIM], s5 = st_base[5ul * Q4_HC_DIM];
        float s6 = st_base[6ul * Q4_HC_DIM], s7 = st_base[7ul * Q4_HC_DIM], s8 = st_base[8ul * Q4_HC_DIM];

        for (uint t = 0u; t < p.batch_size; ++t) {
            ulong off = (ulong)t * (ulong)Q4_HC_DIM + (ulong)ch;
            float u = batch_u[off];
            float c_out = fma(s0, w0, fma(s3, w1, fma(s6, w2, u * w3)));
            batch_h4[off] += batch_gated[off] + q4_silu(c_out);
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = u;
        }
        st_base[0ul * Q4_HC_DIM] = s0; st_base[1ul * Q4_HC_DIM] = s1; st_base[2ul * Q4_HC_DIM] = s2;
        st_base[3ul * Q4_HC_DIM] = s3; st_base[4ul * Q4_HC_DIM] = s4; st_base[5ul * Q4_HC_DIM] = s5;
        st_base[6ul * Q4_HC_DIM] = s6; st_base[7ul * Q4_HC_DIM] = s7; st_base[8ul * Q4_HC_DIM] = s8;
    } else {
        // Multi-seq decode: each tgid.y is a token/seq b in 0..B-1
        uint b = tgid.y;
        if (b >= p.batch_size) return;
        uint seq_slot = seq_ids[b];
        device float* st_base = ple_conv_state + (ulong)seq_slot * 9ul * (ulong)Q4_HC_DIM + (ulong)ch;
        ulong off = (ulong)b * (ulong)Q4_HC_DIM + (ulong)ch;
        float s0 = st_base[0ul * Q4_HC_DIM], s1 = st_base[1ul * Q4_HC_DIM], s2 = st_base[2ul * Q4_HC_DIM];
        float s3 = st_base[3ul * Q4_HC_DIM], s4 = st_base[4ul * Q4_HC_DIM], s5 = st_base[5ul * Q4_HC_DIM];
        float s6 = st_base[6ul * Q4_HC_DIM], s7 = st_base[7ul * Q4_HC_DIM], s8 = st_base[8ul * Q4_HC_DIM];
        float u = batch_u[off];
        float c_out = fma(s0, w0, fma(s3, w1, fma(s6, w2, u * w3)));
        batch_h4[off] += batch_gated[off] + q4_silu(c_out);
        st_base[0ul * Q4_HC_DIM] = s1; st_base[1ul * Q4_HC_DIM] = s2; st_base[2ul * Q4_HC_DIM] = s3;
        st_base[3ul * Q4_HC_DIM] = s4; st_base[4ul * Q4_HC_DIM] = s5; st_base[5ul * Q4_HC_DIM] = s6;
        st_base[6ul * Q4_HC_DIM] = s7; st_base[7ul * Q4_HC_DIM] = s8; st_base[8ul * Q4_HC_DIM] = u;
    }
}

// ============================================================================
// SECTION C: GATED DELTANET LINEAR ATTENTION (30 LAYERS)
//   State layout: [max_seqs, 30, 32 V-heads, 128 V-dim, 128 K-dim] FP32 (V-major, K-contiguous!)
//   100% 512-byte unit-stride coalesced float4 loads/stores!
//   Prefill: 100% IN-REGISTER V-tiled scan (128x16 = 4 float4s/thread, 0 SRAM, 0 barriers, 256 TGs!)
// ============================================================================

struct Q4DeltaNetParams {
    uint linear_layer_idx;     // 0..29
    uint batch_size;
    uint seq_slot;
    uint is_single_seq_prefill;
    float l2_eps;              // 1e-6
    float rms_eps;             // 1e-6
    uint z_gate_use_silu;      // 1 = silu(z), 0 = sigmoid(z) (verified w/ ref-scout)
    uint norm_use_centered;    // 0 = plain weight, 1 = (1+w) (verified w/ ref-scout)
};

// C1. C=1 Fused Depthwise Conv1d (k=4, 8192 ch) + SiLU + Q/K L2 Norm + Decay/Beta Prep
//     Input `qkvzab`: [12352] = qkv[8192] + z[4096] + a[32] + b[32].
//     Outputs: `q_norm[2048]`, `k_norm[2048]`, `v_act[4096]`, `gb_out[64]` (g[32], beta[32]).
//     Grid: (64, 1, 1) (each TG handles 128 channels = 1 head!), threadsPerThreadgroup = 128.
//     Head mapping:
//       tgid 0..15  -> Q heads 0..15  (L2 norm + scale 1/sqrt(128))
//       tgid 16..31 -> K heads 0..15  (L2 norm)
//       tgid 32..63 -> V heads 0..31  (conv1d + SiLU; tgid 32 also computes g[0..31], beta[0..31])
kernel void q4_deltanet_conv_prep_c1(
    device const float* qkvzab [[buffer(0)]],      // [12352]
    device const bfloat* conv_w [[buffer(1)]],     // [8192, 4]
    device const bfloat* a_log [[buffer(2)]],      // [32]
    device const bfloat* dt_bias [[buffer(3)]],    // [32]
    device float* conv_state [[buffer(4)]],        // [max_seqs, 30, 3, 8192]
    device float* qkv_ready [[buffer(5)]],         // [8192] = Q_norm[2048] + K_norm[2048] + V[4096]
    device float* gb_out [[buffer(6)]],            // [64] = g[32] (exp decay) + beta[32]
    constant Q4DeltaNetParams& p [[buffer(7)]],
    uint head_blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint ch = head_blk * 128u + tid;
    ulong layer_st_off = ((ulong)p.seq_slot * 30ul + (ulong)p.linear_layer_idx) * 3ul * 8192ul;
    device float* st = conv_state + layer_st_off + (ulong)ch;

    float s0 = st[0ul * 8192ul];
    float s1 = st[1ul * 8192ul];
    float s2 = st[2ul * 8192ul];
    float x_cur = qkvzab[ch];

    device const bfloat* w = conv_w + (ulong)ch * 4ul;
    float conv_val = fma(s0, float(w[0]),
                     fma(s1, float(w[1]),
                     fma(s2, float(w[2]), x_cur * float(w[3]))));
    float act = q4_silu(conv_val);

    st[0ul * 8192ul] = s1;
    st[1ul * 8192ul] = s2;
    st[2ul * 8192ul] = x_cur;

    if (head_blk < 32u) {
        // L2 norm over 128 dims (4 simdgroups)
        float sq = simd_sum(act * act);
        threadgroup float tg_sq[4];
        uint sid = tid >> 5;
        uint lane = tid & 31u;
        if (lane == 0u) tg_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        float inv_l2 = rsqrt(total_sq + p.l2_eps);
        float scale = (head_blk < 16u) ? (inv_l2 * (1.0f / sqrt(128.0f))) : inv_l2;
        qkv_ready[ch] = act * scale;
    } else {
        qkv_ready[ch] = act;
        if (head_blk == 32u && tid < 32u) {
            // Compute scalar decay g = exp(-exp(A_log) * softplus(a + dt_bias)) and beta = sigmoid(b)
            float a_val = qkvzab[12288u + tid];
            float b_val = qkvzab[12320u + tid];
            float decay_log = -exp(float(a_log[tid])) * q4_softplus(a_val + float(dt_bias[tid]));
            gb_out[tid]       = exp(decay_log);
            gb_out[32u + tid] = q4_sigmoid(b_val);
        }
    }
}

// C2. C=1 Bandwidth-Saturated V-Tiled DeltaNet State Update (256 TGs x 128 threads, 0 SRAM, 0 barriers!)
//     Each TG owns 16 V-rows (4 simdgroups x 4 V-rows); 32 lanes = 128 K-dims (float4).
//     Grid: (32 value heads, 8 V-tiles, 1), threadsPerThreadgroup = 128.
kernel void q4_deltanet_step_c1(
    device const float* qkv_ready [[buffer(0)]], // [8192] = Q[2048] + K[2048] + V[4096]
    device const float* gb_in [[buffer(1)]],     // [64] = g[32] + beta[32]
    device float* ssm_state [[buffer(2)]],       // [max_seqs, 30, 32, 128, 128] FP32
    device float* raw_o_out [[buffer(3)]],       // [32, 128]
    constant Q4DeltaNetParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;       // 0..31
    uint v_tile = tgid.y;   // 0..7 (16 V-rows per tile)
    uint sid = tid >> 5;    // 0..3
    uint lane = tid & 31u;  // 0..31

    uint hk = hv >> 1;      // 16 K/Q heads, 2 V heads per K/Q head (verified w/ ref-scout!)
    float4 q4 = *(device const float4*)(qkv_ready + (ulong)hk * 128ul + (ulong)(lane * 4u));
    float4 k4 = *(device const float4*)(qkv_ready + 2048ul + (ulong)hk * 128ul + (ulong)(lane * 4u));
    float decay = gb_in[hv];
    float beta  = gb_in[32u + hv];

    uint v_base = v_tile * 16u + sid * 4u;
    ulong s_head_base = (((ulong)p.seq_slot * 30ul + (ulong)p.linear_layer_idx) * 32ul + (ulong)hv)
                      * (128ul * 128ul);
    device const float* v_head = qkv_ready + 4096ul + (ulong)hv * 128ul;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint v_idx = v_base + r;
        ulong row_off = s_head_base + (ulong)v_idx * 128ul + (ulong)(lane * 4u);
        device float4* s_ptr = (device float4*)(ssm_state + row_off);

        float4 s4 = (*s_ptr) * decay;
        float kv_mem = simd_sum(dot(s4, k4));
        float delta = (v_head[v_idx] - kv_mem) * beta;
        s4 = fma(k4, delta, s4);
        *s_ptr = s4;

        float o_val = simd_sum(dot(s4, q4));
        if (lane == 0u) {
            raw_o_out[(ulong)hv * 128ul + (ulong)v_idx] = o_val;
        }
    }
}

// C3. Batched Conv1d + SiLU + L2 Norm + Decay/Beta Prep (Prefill OR Multi-seq C=2..16!)
//     Pass 1: Conv1d + SiLU per channel (scans t=0..B-1 in registers for prefill!).
//     Grid: (64, num_seqs_or_1, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_deltanet_conv_prep(
    device const float* batch_qkvzab [[buffer(0)]], // [B, 12352]
    device const bfloat* conv_w [[buffer(1)]],      // [8192, 4]
    device const bfloat* a_log [[buffer(2)]],       // [32]
    device const bfloat* dt_bias [[buffer(3)]],     // [32]
    device float* conv_state [[buffer(4)]],         // [max_seqs, 30, 3, 8192]
    device const uint* seq_ids [[buffer(5)]],       // [B]
    device float* batch_qkv_ready [[buffer(6)]],    // [B, 8192]
    device float* batch_gb [[buffer(7)]],           // [B, 64]
    constant Q4DeltaNetParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint head_blk = tgid.x; // 0..63
    uint ch = head_blk * 128u + tid;
    device const bfloat* w = conv_w + (ulong)ch * 4ul;
    float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);

    threadgroup float tg_sq[4];
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    if (p.is_single_seq_prefill != 0u) {
        uint seq_slot = seq_ids[0];
        ulong layer_st_off = ((ulong)seq_slot * 30ul + (ulong)p.linear_layer_idx) * 3ul * 8192ul;
        device float* st = conv_state + layer_st_off + (ulong)ch;
        float s0 = st[0ul * 8192ul], s1 = st[1ul * 8192ul], s2 = st[2ul * 8192ul];

        for (uint t = 0u; t < p.batch_size; ++t) {
            device const float* row = batch_qkvzab + (ulong)t * 12352ul;
            float x_cur = row[ch];
            float act = q4_silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x_cur * w3))));
            s0 = s1; s1 = s2; s2 = x_cur;

            if (head_blk < 32u) {
                float sq = simd_sum(act * act);
                if (lane == 0u) tg_sq[sid] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_l2 = rsqrt(total_sq + p.l2_eps);
                float scale = (head_blk < 16u) ? (inv_l2 * (1.0f / sqrt(128.0f))) : inv_l2;
                batch_qkv_ready[(ulong)t * 8192ul + (ulong)ch] = act * scale;
            } else {
                batch_qkv_ready[(ulong)t * 8192ul + (ulong)ch] = act;
                if (head_blk == 32u && tid < 32u) {
                    float a_val = row[12288u + tid];
                    float b_val = row[12320u + tid];
                    float decay_log = -exp(float(a_log[tid])) * q4_softplus(a_val + float(dt_bias[tid]));
                    batch_gb[(ulong)t * 64ul + (ulong)tid]       = exp(decay_log);
                    batch_gb[(ulong)t * 64ul + 32ul + (ulong)tid] = q4_sigmoid(b_val);
                }
            }
        }
        st[0ul * 8192ul] = s0; st[1ul * 8192ul] = s1; st[2ul * 8192ul] = s2;
    } else {
        uint b = tgid.y;
        if (b >= p.batch_size) return;
        uint seq_slot = seq_ids[b];
        ulong layer_st_off = ((ulong)seq_slot * 30ul + (ulong)p.linear_layer_idx) * 3ul * 8192ul;
        device float* st = conv_state + layer_st_off + (ulong)ch;
        device const float* row = batch_qkvzab + (ulong)b * 12352ul;

        float s0 = st[0ul * 8192ul], s1 = st[1ul * 8192ul], s2 = st[2ul * 8192ul];
        float x_cur = row[ch];
        float act = q4_silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x_cur * w3))));
        st[0ul * 8192ul] = s1; st[1ul * 8192ul] = s2; st[2ul * 8192ul] = x_cur;

        if (head_blk < 32u) {
            float sq = simd_sum(act * act);
            if (lane == 0u) tg_sq[sid] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
            float inv_l2 = rsqrt(total_sq + p.l2_eps);
            float scale = (head_blk < 16u) ? (inv_l2 * (1.0f / sqrt(128.0f))) : inv_l2;
            batch_qkv_ready[(ulong)b * 8192ul + (ulong)ch] = act * scale;
        } else {
            batch_qkv_ready[(ulong)b * 8192ul + (ulong)ch] = act;
            if (head_blk == 32u && tid < 32u) {
                float a_val = row[12288u + tid];
                float b_val = row[12320u + tid];
                float decay_log = -exp(float(a_log[tid])) * q4_softplus(a_val + float(dt_bias[tid]));
                batch_gb[(ulong)b * 64ul + (ulong)tid]       = exp(decay_log);
                batch_gb[(ulong)b * 64ul + 32ul + (ulong)tid] = q4_sigmoid(b_val);
            }
        }
    }
}

// C4. 100% IN-REGISTER V-Tiled DeltaNet Prefill Scan & Multi-Seq Batched Decode!
//     ZERO O(T) DRAM state round-trips! ZERO SRAM! ZERO threadgroup barriers!
//     Each thread holds 4 V-rows x float4 K = 16 floats in registers -> 128x16 tile per TG!
//     Prefill grid:      (32 value heads, 8 V-tiles, 1) = 256 TGs across 40 cores!
//     Multi-seq grid:    (32 value heads, 8 V-tiles, B) = 256*B TGs!
kernel void q4_batch_deltanet_scan_v_tiled(
    device const float* batch_qkv_ready [[buffer(0)]], // [B, 8192]
    device const float* batch_gb [[buffer(1)]],        // [B, 64]
    device const uint* seq_ids [[buffer(2)]],          // [B]
    device float* ssm_state [[buffer(3)]],             // [max_seqs, 30, 32, 128, 128] FP32
    device float* batch_raw_o [[buffer(4)]],           // [B, 4096]
    constant Q4DeltaNetParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;       // 0..31
    uint v_tile = tgid.y;   // 0..7
    uint sid = tid >> 5;    // 0..3
    uint lane = tid & 31u;  // 0..31
    uint hk = hv >> 1;      // 0..15
    uint v_base = v_tile * 16u + sid * 4u;

    uint t_start = (p.is_single_seq_prefill != 0u) ? 0u : tgid.z;
    uint t_end   = (p.is_single_seq_prefill != 0u) ? p.batch_size : (tgid.z + 1u);
    if (t_start >= p.batch_size) return;

    uint seq_slot = seq_ids[t_start];
    ulong s_head_base = (((ulong)seq_slot * 30ul + (ulong)p.linear_layer_idx) * 32ul + (ulong)hv)
                      * (128ul * 128ul);

    device float4* s_ptr0 = (device float4*)(ssm_state + s_head_base + (ulong)(v_base + 0u) * 128ul + (ulong)(lane * 4u));
    device float4* s_ptr1 = (device float4*)(ssm_state + s_head_base + (ulong)(v_base + 1u) * 128ul + (ulong)(lane * 4u));
    device float4* s_ptr2 = (device float4*)(ssm_state + s_head_base + (ulong)(v_base + 2u) * 128ul + (ulong)(lane * 4u));
    device float4* s_ptr3 = (device float4*)(ssm_state + s_head_base + (ulong)(v_base + 3u) * 128ul + (ulong)(lane * 4u));

    // Load 4 rows of S ONCE from DRAM into registers!
    float4 s0 = *s_ptr0;
    float4 s1 = *s_ptr1;
    float4 s2 = *s_ptr2;
    float4 s3 = *s_ptr3;

    for (uint t = t_start; t < t_end; ++t) {
        device const float* qkv = batch_qkv_ready + (ulong)t * 8192ul;
        float4 q4 = *(device const float4*)(qkv + (ulong)hk * 128ul + (ulong)(lane * 4u));
        float4 k4 = *(device const float4*)(qkv + 2048ul + (ulong)hk * 128ul + (ulong)(lane * 4u));
        float4 v4 = *(device const float4*)(qkv + 4096ul + (ulong)hv * 128ul + (ulong)v_base);
        float decay = batch_gb[(ulong)t * 64ul + (ulong)hv];
        float beta  = batch_gb[(ulong)t * 64ul + 32ul + (ulong)hv];

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

        float d0 = (v4.x - simd_sum(dot(s0, k4))) * beta;
        float d1 = (v4.y - simd_sum(dot(s1, k4))) * beta;
        float d2 = (v4.z - simd_sum(dot(s2, k4))) * beta;
        float d3 = (v4.w - simd_sum(dot(s3, k4))) * beta;

        s0 = fma(k4, d0, s0);
        s1 = fma(k4, d1, s1);
        s2 = fma(k4, d2, s2);
        s3 = fma(k4, d3, s3);

        float o0 = simd_sum(dot(s0, q4));
        float o1 = simd_sum(dot(s1, q4));
        float o2 = simd_sum(dot(s2, q4));
        float o3 = simd_sum(dot(s3, q4));

        if (lane == 0u) {
            device float* dst = batch_raw_o + (ulong)t * 4096ul + (ulong)hv * 128ul + (ulong)v_base;
            dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
        }
    }

    // Store 4 rows of S ONCE back to DRAM after the entire chunk!
    *s_ptr0 = s0;
    *s_ptr1 = s1;
    *s_ptr2 = s2;
    *s_ptr3 = s3;
}

// C5. Batched DeltaNet Gated RMSNorm (in-place on batch_raw_o[B, 32, 128] using z from qkvzab[B, 12352])
//     Grid: (32 heads, B, 1), threadsPerThreadgroup = 32 (1 simdgroup = 128 dims via float4!).
kernel void q4_batch_deltanet_gated_rmsnorm(
    device float* batch_o [[buffer(0)]],             // [B, 4096] in-place
    device const float* batch_qkvzab [[buffer(1)]],  // [B, 12352] (z starts at +8192)
    device const bfloat* norm_w [[buffer(2)]],       // [128]
    constant Q4DeltaNetParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;
    uint b = tgid.y;
    ulong o_off = (ulong)b * 4096ul + (ulong)hv * 128ul + (ulong)(lane * 4u);
    ulong z_off = (ulong)b * 12352ul + 8192ul + (ulong)hv * 128ul + (ulong)(lane * 4u);

    float4 ov = *(device const float4*)(batch_o + o_off);
    float4 zv = *(device const float4*)(batch_qkvzab + z_off);
    float4 wv = float4(*(device const bfloat4*)(norm_w + lane * 4u));
    if (p.norm_use_centered != 0u) wv += float4(1.0f);

    float sq = simd_sum(dot(ov, ov));
    float ir = rsqrt(sq * (1.0f / 128.0f) + p.rms_eps);
    float4 gate;
    if (p.z_gate_use_silu != 0u) {
        gate = float4(q4_silu(zv.x), q4_silu(zv.y), q4_silu(zv.z), q4_silu(zv.w));
    } else {
        gate = float4(q4_sigmoid(zv.x), q4_sigmoid(zv.y), q4_sigmoid(zv.z), q4_sigmoid(zv.w));
    }
    *(device float4*)(batch_o + o_off) = ov * (ir * wv) * gate;
}

// ============================================================================
// SECTION D: FULL ATTENTION (10 LAYERS, 16 Q / 2 KV HEADS, HEAD_DIM = 256)
//   Strict 16-bit BF16 Paged KV: [10, 2, num_pages, 16, 256] (20 KiB/tok!)
//   Partial RoPE (64 dims = 0.25 * 256), Output Sigmoid Gate, Sparse Top-512 & Dense Fallback!
// ============================================================================

struct Q4FullQkParams {
    uint pos;
    uint full_layer_idx;     // 0..9
    uint max_seq_len;
    uint batch_size;
    uint page_table_stride;
    uint q_gate_interleaved; // 1 = per-head [Q_256, G_256], 0 = split [Q_4096, G_4096]
    float scale;             // 1 / sqrt(256) = 0.0625
    float rms_eps;
};

// D1. Fused QK-Norm (plain folded w, dim=256) + Partial NeoX RoPE (64 dims) + Paged BF16 KV Append!
//     Works for BOTH C=1 (batch_size=1) and batched prefill/decode!
//     Writes rotated & pre-scaled Q into `q_rot[B, 16, 256]` (scaled by scale*log2e for 1-cycle exp2!).
//     Writes gate into `q_gate[B, 16, 256]` (or leaves in `qkv_idx` for direct epilogue read).
//     Grid: (18 heads: 0..15=Q, 16..17=K+V, batch_size, 1), threadsPerThreadgroup = 64 (2 simdgroups = 256 via float4).
kernel void q4_full_qk_rope_kv_append(
    device const float* batch_qkv_idx [[buffer(0)]], // [B, 9856]: Q+G[8192], K[512], V[512], Idx[640]
    device const bfloat* q_norm_w [[buffer(1)]],     // [256] plain folded RMSNorm weight
    device const bfloat* k_norm_w [[buffer(2)]],     // [256] plain folded RMSNorm weight
    device const float* rope_inv_freq [[buffer(3)]], // [32] precomputed inv_freq for 64 rotary dims
    device const uint* positions [[buffer(4)]],      // [B]
    device const uint* seq_ids [[buffer(5)]],        // [B]
    device const uint* seq_page_tables [[buffer(6)]],// [num_seqs, stride]
    device float* q_rot_out [[buffer(7)]],           // [B, 16, 256] (scaled by scale * log2e)
    device bfloat* k_cache [[buffer(8)]],            // [10, 2, num_pages, 16, 256]
    device bfloat* v_cache [[buffer(9)]],            // [10, 2, num_pages, 16, 256]
    constant Q4FullQkParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint head = tgid.x;
    uint b = tgid.y;
    if (b >= p.batch_size) return;

    device const float* row = batch_qkv_idx + (ulong)b * 9856ul;
    uint pos = positions[b];

    threadgroup float tg_buf[256];
    threadgroup float tg_sq[2];
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    if (head < Q4_FULL_Q_HEADS) {
        ulong q_src_off = (p.q_gate_interleaved != 0u) ? ((ulong)head * 512ul) : ((ulong)head * 256ul);
        float4 v = *(device const float4*)(row + q_src_off + (ulong)(tid * 4u));
        float4 w = float4(*(device const bfloat4*)(q_norm_w + tid * 4u));
        float sq = simd_sum(dot(v, v));
        if (lane == 0u) tg_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ir = rsqrt((tg_sq[0] + tg_sq[1]) * (1.0f / 256.0f) + p.rms_eps);
        float4 vn = v * (ir * w);
        *(threadgroup float4*)(&tg_buf[tid * 4u]) = vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Partial NeoX RoPE on first 64 dims (32 pairs: (i, i+32))
        if (tid < 32u) {
            float angle = float(pos) * rope_inv_freq[tid];
            float c = precise::cos(angle);
            float s = precise::sin(angle);
            float x0 = tg_buf[tid];
            float x1 = tg_buf[tid + 32u];
            tg_buf[tid]       = x0 * c - x1 * s;
            tg_buf[tid + 32u] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float q_scale_log2e = p.scale * 1.4426950408889634f;
        float4 out4 = (*(threadgroup float4*)(&tg_buf[tid * 4u])) * q_scale_log2e;
        *(device float4*)(q_rot_out + ((ulong)b * 16ul + (ulong)head) * 256ul + (ulong)(tid * 4u)) = out4;
    } else {
        uint kvh = head - Q4_FULL_Q_HEADS; // 0..1
        float4 kv = *(device const float4*)(row + 8192ul + (ulong)kvh * 256ul + (ulong)(tid * 4u));
        float4 vv = *(device const float4*)(row + 8704ul + (ulong)kvh * 256ul + (ulong)(tid * 4u));
        float4 kw = float4(*(device const bfloat4*)(k_norm_w + tid * 4u));
        float sq = simd_sum(dot(kv, kv));
        if (lane == 0u) tg_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ir = rsqrt((tg_sq[0] + tg_sq[1]) * (1.0f / 256.0f) + p.rms_eps);
        float4 kn = kv * (ir * kw);
        *(threadgroup float4*)(&tg_buf[tid * 4u]) = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float angle = float(pos) * rope_inv_freq[tid];
            float c = precise::cos(angle);
            float s = precise::sin(angle);
            float x0 = tg_buf[tid];
            float x1 = tg_buf[tid + 32u];
            tg_buf[tid]       = x0 * c - x1 * s;
            tg_buf[tid + 32u] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint seq_id = seq_ids[b];
        device const uint* pt = seq_page_tables + (ulong)seq_id * (ulong)p.page_table_stride;
        uint phys_page = pt[pos >> Q4_KV_BLOCK_SHIFT];
        ulong phys_slot = ((ulong)phys_page << Q4_KV_BLOCK_SHIFT) | (ulong)(pos & (Q4_KV_BLOCK_SIZE - 1u));
        ulong kv_off = (((ulong)p.full_layer_idx * (ulong)Q4_FULL_KV_HEADS + (ulong)kvh)
                       * (ulong)p.max_seq_len + phys_slot) * (ulong)Q4_FULL_HEAD_DIM + (ulong)(tid * 4u);

        *(device bfloat4*)(k_cache + kv_off) = bfloat4(*(threadgroup float4*)(&tg_buf[tid * 4u]));
        *(device bfloat4*)(v_cache + kv_off) = bfloat4(vv);
    }
}

// D2. C=1 & Batched Decode Scalar bfloat4 Split-KV Full Attention (Dense <= 512 blks OR Sparse Top-512!)
//     Follows Empirical Rules #3, #4, #7:
//       - ZERO SRAM! Direct coalesced bfloat4 loads (lo = dims 0..127, hi = dims 128..255)!
//       - 1 simdgroup = 1 Q head (32 lanes x 2 float4s = 256 head_dim in registers!)
//       - 1 TG = 2 Q heads (64 threads/TG -> 8 TGs per token x num_splits!)
//     Grid: (8 Q-head-pairs, num_splits, batch_size), threadsPerThreadgroup = 64 (2 simdgroups).
struct Q4FullAttnParams {
    uint full_layer_idx;
    uint max_seq_len;
    uint batch_size;
    uint page_table_stride;
    uint num_splits;         // <= 60 for C=1, <= 30 for C=2..16 (Rule #7)
    uint q_gate_interleaved;
    uint sparse_top_blocks;  // 512
};

kernel void q4_full_attn_decode_splitkv(
    device const float* q_rot [[buffer(0)]],            // [B, 16, 256]
    device const float* batch_qkv_idx [[buffer(1)]],    // [B, 9856] (for output sigmoid gate if num_splits==1)
    device const uint* positions [[buffer(2)]],         // [B]
    device const uint* seq_ids [[buffer(3)]],           // [B]
    device const uint* seq_page_tables [[buffer(4)]],   // [num_seqs, stride]
    device const uint* selected_blocks [[buffer(5)]],   // [B, 512] (used when complete_blocks > 512)
    device const bfloat* k_cache [[buffer(6)]],         // [10, 2, num_pages, 16, 256]
    device const bfloat* v_cache [[buffer(7)]],         // [10, 2, num_pages, 16, 256]
    device float* attn_out [[buffer(8)]],               // [B, 16, 256] (written directly if num_splits==1)
    device float* split_m [[buffer(9)]],                // [B, 16, 64]
    device float* split_l [[buffer(10)]],               // [B, 16, 64]
    device float* split_o [[buffer(11)]],               // [B, 16, 64, 256]
    constant Q4FullAttnParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tgid.z;
    if (b >= p.batch_size) return;

    uint sid = tid >> 5;       // 0 or 1
    uint lane = tid & 31u;     // 0..31
    uint qh = tgid.x * 2u + sid; // 0..15
    uint kvh = qh >> 3;        // 0 or 1 (8 Q heads per KV head)
    uint split_idx = tgid.y;

    ulong q_off = ((ulong)b * 16ul + (ulong)qh) * 256ul;
    float4 q_lo = *(device const float4*)(q_rot + q_off + (ulong)(lane * 4u));
    float4 q_hi = *(device const float4*)(q_rot + q_off + 128ul + (ulong)(lane * 4u));

    uint pos = positions[b];
    uint total_kv = pos + 1u;
    uint complete_4blks = total_kv >> 2; // number of complete 4-token indexer blocks
    bool use_sparse = (complete_4blks > p.sparse_top_blocks);

    uint seq_id = seq_ids[b];
    device const uint* pt = seq_page_tables + (ulong)seq_id * (ulong)p.page_table_stride;
    ulong head_kv_base = ((ulong)p.full_layer_idx * (ulong)Q4_FULL_KV_HEADS + (ulong)kvh)
                       * (ulong)p.max_seq_len * (ulong)Q4_FULL_HEAD_DIM;

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_lo = float4(0.0f);
    float4 o_hi = float4(0.0f);

    #define Q4_ATTN_STEP(phys_tok) do { \
        ulong _kv = head_kv_base + (ulong)(phys_tok) * 256ul; \
        float4 _k0 = float4(*(device const bfloat4*)(k_cache + _kv + (ulong)(lane * 4u))); \
        float4 _k1 = float4(*(device const bfloat4*)(k_cache + _kv + 128ul + (ulong)(lane * 4u))); \
        float4 _v0 = float4(*(device const bfloat4*)(v_cache + _kv + (ulong)(lane * 4u))); \
        float4 _v1 = float4(*(device const bfloat4*)(v_cache + _kv + 128ul + (ulong)(lane * 4u))); \
        float _s = simd_sum(dot(q_lo, _k0) + dot(q_hi, _k1)); \
        float _mn = max(m_loc, _s); \
        float _al = exp2(m_loc - _mn); \
        float _pr = exp2(_s - _mn); \
        o_lo = fma(o_lo, _al, _v0 * _pr); \
        o_hi = fma(o_hi, _al, _v1 * _pr); \
        l_loc = fma(l_loc, _al, _pr); \
        m_loc = _mn; \
    } while (0)

    if (!use_sparse) {
        // Dense causal attention over 0..pos using 16-token KV pages
        uint full_pages = total_kv >> Q4_KV_BLOCK_SHIFT;
        uint tail_toks = total_kv & (Q4_KV_BLOCK_SIZE - 1u);
        uint pages_per_split = (full_pages + p.num_splits - 1u) / p.num_splits;
        uint pg_start = split_idx * pages_per_split;
        uint pg_end = min(full_pages, pg_start + pages_per_split);

        for (uint pg = pg_start; pg < pg_end; ++pg) {
            ulong base_tok = (ulong)pt[pg] << Q4_KV_BLOCK_SHIFT;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                Q4_ATTN_STEP(base_tok + (ulong)j);
            }
        }
        if (split_idx == 0u && tail_toks > 0u) {
            ulong base_tok = (ulong)pt[full_pages] << Q4_KV_BLOCK_SHIFT;
            for (uint j = 0u; j < tail_toks; ++j) {
                Q4_ATTN_STEP(base_tok + (ulong)j);
            }
        }
    } else {
        // Sparse attention over top-512 selected 4-token blocks + incomplete tail (0..3 tokens)
        device const uint* sel = selected_blocks + (ulong)b * (ulong)p.sparse_top_blocks;
        uint blks_per_split = (p.sparse_top_blocks + p.num_splits - 1u) / p.num_splits;
        uint b_start = split_idx * blks_per_split;
        uint b_end = min(p.sparse_top_blocks, b_start + blks_per_split);

        for (uint i = b_start; i < b_end; ++i) {
            uint blk = sel[i];
            uint phys_page = pt[blk >> 2];
            ulong base_tok = ((ulong)phys_page << Q4_KV_BLOCK_SHIFT) | (ulong)((blk & 3u) << 2);
            Q4_ATTN_STEP(base_tok + 0ul);
            Q4_ATTN_STEP(base_tok + 1ul);
            Q4_ATTN_STEP(base_tok + 2ul);
            Q4_ATTN_STEP(base_tok + 3ul);
        }
        if (split_idx == 0u) {
            uint tail_start = complete_4blks << 2;
            for (uint t = tail_start; t <= pos; ++t) {
                uint phys_page = pt[t >> Q4_KV_BLOCK_SHIFT];
                ulong phys_tok = ((ulong)phys_page << Q4_KV_BLOCK_SHIFT) | (ulong)(t & (Q4_KV_BLOCK_SIZE - 1u));
                Q4_ATTN_STEP(phys_tok);
            }
        }
    }
    #undef Q4_ATTN_STEP

    if (p.num_splits == 1u) {
        float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        device const float* row = batch_qkv_idx + (ulong)b * 9856ul;
        ulong g_off = (p.q_gate_interleaved != 0u) ? ((ulong)qh * 512ul + 256ul) : (4096ul + (ulong)qh * 256ul);
        float4 g_lo = *(device const float4*)(row + g_off + (ulong)(lane * 4u));
        float4 g_hi = *(device const float4*)(row + g_off + 128ul + (ulong)(lane * 4u));
        float4 sg_lo = float4(q4_sigmoid(g_lo.x), q4_sigmoid(g_lo.y), q4_sigmoid(g_lo.z), q4_sigmoid(g_lo.w));
        float4 sg_hi = float4(q4_sigmoid(g_hi.x), q4_sigmoid(g_hi.y), q4_sigmoid(g_hi.z), q4_sigmoid(g_hi.w));
        *(device float4*)(attn_out + q_off + (ulong)(lane * 4u))         = (o_lo * inv_l) * sg_lo;
        *(device float4*)(attn_out + q_off + 128ul + (ulong)(lane * 4u)) = (o_hi * inv_l) * sg_hi;
    } else {
        ulong s_idx = ((ulong)b * 16ul + (ulong)qh) * 64ul + (ulong)split_idx;
        if (lane == 0u) {
            split_m[s_idx] = m_loc;
            split_l[s_idx] = l_loc;
        }
        *(device float4*)(split_o + s_idx * 256ul + (ulong)(lane * 4u))         = o_lo;
        *(device float4*)(split_o + s_idx * 256ul + 128ul + (ulong)(lane * 4u)) = o_hi;
    }
}

// D3. Split-KV Reduce + Fused Output Sigmoid Gate!
//     Grid: (16 Q heads, batch_size, 1), threadsPerThreadgroup = 32.
kernel void q4_full_attn_decode_reduce(
    device const float* split_m [[buffer(0)]],        // [B, 16, 64]
    device const float* split_l [[buffer(1)]],        // [B, 16, 64]
    device const float* split_o [[buffer(2)]],        // [B, 16, 64, 256]
    device const float* batch_qkv_idx [[buffer(3)]],  // [B, 9856]
    device float* attn_out [[buffer(4)]],             // [B, 16, 256]
    constant Q4FullAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint b = tgid.y;
    ulong base = ((ulong)b * 16ul + (ulong)qh) * 64ul;

    float m_glob = -1e30f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        if (split_l[base + s] > 0.0f) {
            m_glob = max(m_glob, split_m[base + s]);
        }
    }
    float l_glob = 0.0f;
    float4 o_lo = float4(0.0f);
    float4 o_hi = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float w = exp2(split_m[base + s] - m_glob);
            l_glob += ls * w;
            ulong o_idx = (base + (ulong)s) * 256ul;
            o_lo += *(device const float4*)(split_o + o_idx + (ulong)(lane * 4u)) * w;
            o_hi += *(device const float4*)(split_o + o_idx + 128ul + (ulong)(lane * 4u)) * w;
        }
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    device const float* row = batch_qkv_idx + (ulong)b * 9856ul;
    ulong g_off = (p.q_gate_interleaved != 0u) ? ((ulong)qh * 512ul + 256ul) : (4096ul + (ulong)qh * 256ul);
    float4 g_lo = *(device const float4*)(row + g_off + (ulong)(lane * 4u));
    float4 g_hi = *(device const float4*)(row + g_off + 128ul + (ulong)(lane * 4u));
    float4 sg_lo = float4(q4_sigmoid(g_lo.x), q4_sigmoid(g_lo.y), q4_sigmoid(g_lo.z), q4_sigmoid(g_lo.w));
    float4 sg_hi = float4(q4_sigmoid(g_hi.x), q4_sigmoid(g_hi.y), q4_sigmoid(g_hi.z), q4_sigmoid(g_hi.w));

    ulong dst = ((ulong)b * 16ul + (ulong)qh) * 256ul;
    *(device float4*)(attn_out + dst + (ulong)(lane * 4u))         = (o_lo * inv_l) * sg_lo;
    *(device float4*)(attn_out + dst + 128ul + (ulong)(lane * 4u)) = (o_hi * inv_l) * sg_hi;
}

// D4. Prefill GQA FlashAttention (BQ=4, 128 threads/TG, cooperative KVs SRAM staging -> Rule #2/#3/#11!)
//     Keeping `kvh` in X (Rule #11) for SLC KV-line reuse!
//     Handles dense causal blocks cooperatively in 8 KiB SRAM (8 tokens x 256 dims x 2 B = 4 KiB K + 4 KiB V).
//     NOTE: For long-context prefill (> 2048 tokens) where per-token sparse top-512 applies,
//           q4_full_attn_decode_splitkv handles per-token sparse gathered attention cleanly!
//     Grid: (2 KV heads, ceil(B / 4), 2 Q-half-groups), threadsPerThreadgroup = 128 (4 Q heads/TG).
kernel void q4_batch_prefill_full_attn_dense(
    device const float* q_rot [[buffer(0)]],           // [B, 16, 256]
    device const float* batch_qkv_idx [[buffer(1)]],   // [B, 9856]
    device const uint* positions [[buffer(2)]],        // [B]
    device const uint* seq_page_table [[buffer(3)]],   // [max_pages]
    device const bfloat* k_cache [[buffer(4)]],        // [10, 2, num_pages, 16, 256]
    device const bfloat* v_cache [[buffer(5)]],        // [10, 2, num_pages, 16, 256]
    device float* attn_out [[buffer(6)]],              // [B, 16, 256]
    constant Q4FullAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;        // 0..1 (kept in X per Rule #11!)
    uint b_base = tgid.y * 4u;
    uint q_half = tgid.z;     // 0 or 1 (4 Q heads per TG -> 128 threads = Rule #2!)
    uint sid = tid >> 5;      // 0..3
    uint lane = tid & 31u;    // 0..31
    uint qh = kvh * 8u + q_half * 4u + sid;
    uint n_tok = min(4u, p.batch_size - b_base);

    uint pos0 = positions[b_base + 0u];
    uint pos1 = (n_tok > 1u) ? positions[b_base + 1u] : pos0;
    uint pos2 = (n_tok > 2u) ? positions[b_base + 2u] : pos0;
    uint pos3 = (n_tok > 3u) ? positions[b_base + 3u] : pos0;
    uint max_pos = max(max(pos0, pos1), max(pos2, pos3));
    uint total_kv = max_pos + 1u;

    #define LD_Q(ti, ql, qh_v) \
        float4 ql = ((ti) < n_tok) ? *(device const float4*)(q_rot + ((ulong)(b_base + (ti)) * 16ul + (ulong)qh) * 256ul + (ulong)(lane * 4u)) : float4(0.0f); \
        float4 qh_v = ((ti) < n_tok) ? *(device const float4*)(q_rot + ((ulong)(b_base + (ti)) * 16ul + (ulong)qh) * 256ul + 128ul + (ulong)(lane * 4u)) : float4(0.0f)
    LD_Q(0u, q0_lo, q0_hi);
    LD_Q(1u, q1_lo, q1_hi);
    LD_Q(2u, q2_lo, q2_hi);
    LD_Q(3u, q3_lo, q3_hi);
    #undef LD_Q

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float4 o0_lo = float4(0.0f), o0_hi = float4(0.0f);
    float4 o1_lo = float4(0.0f), o1_hi = float4(0.0f);
    float4 o2_lo = float4(0.0f), o2_hi = float4(0.0f);
    float4 o3_lo = float4(0.0f), o3_hi = float4(0.0f);

    // 4-token KV tile in SRAM: 4 * 256 * 2B * 2 (K+V) = 4.0 KiB SRAM (well under 7.5 KiB cliff!)
    threadgroup bfloat4 tg_k_lo[4][32];
    threadgroup bfloat4 tg_k_hi[4][32];
    threadgroup bfloat4 tg_v_lo[4][32];
    threadgroup bfloat4 tg_v_hi[4][32];

    ulong head_kv_base = ((ulong)p.full_layer_idx * (ulong)Q4_FULL_KV_HEADS + (ulong)kvh)
                       * (ulong)p.max_seq_len * (ulong)Q4_FULL_HEAD_DIM;

    #define PREF_UPD(qlo, qhi, mv, lv, olo, ohi) do { \
        float _s = simd_sum(dot((qlo), k_lo) + dot((qhi), k_hi)); \
        float _mn = max((mv), _s); \
        float _al = exp2((mv) - _mn); \
        float _pr = exp2(_s - _mn); \
        (olo) = fma((olo), _al, v_lo * _pr); \
        (ohi) = fma((ohi), _al, v_hi * _pr); \
        (lv) = fma((lv), _al, _pr); \
        (mv) = _mn; \
    } while (0)

    for (uint t0 = 0u; t0 < total_kv; t0 += 4u) {
        uint n_kv = min(4u, total_kv - t0);
        uint phys_page = seq_page_table[t0 >> Q4_KV_BLOCK_SHIFT];
        uint tok_in_pg = t0 & (Q4_KV_BLOCK_SIZE - 1u);

        // 4 simdgroups cooperatively load 4 KV tokens (1 token per simdgroup!)
        if (sid < n_kv) {
            ulong phys_tok = ((ulong)phys_page << Q4_KV_BLOCK_SHIFT) | (ulong)(tok_in_pg + sid);
            ulong kv_off = head_kv_base + phys_tok * 256ul;
            tg_k_lo[sid][lane] = *(device const bfloat4*)(k_cache + kv_off + (ulong)(lane * 4u));
            tg_k_hi[sid][lane] = *(device const bfloat4*)(k_cache + kv_off + 128ul + (ulong)(lane * 4u));
            tg_v_lo[sid][lane] = *(device const bfloat4*)(v_cache + kv_off + (ulong)(lane * 4u));
            tg_v_hi[sid][lane] = *(device const bfloat4*)(v_cache + kv_off + 128ul + (ulong)(lane * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 + 3u <= pos0 && n_kv == 4u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 k_lo = float4(tg_k_lo[j][lane]), k_hi = float4(tg_k_hi[j][lane]);
                float4 v_lo = float4(tg_v_lo[j][lane]), v_hi = float4(tg_v_hi[j][lane]);
                PREF_UPD(q0_lo, q0_hi, m0, l0, o0_lo, o0_hi);
                if (n_tok > 1u) PREF_UPD(q1_lo, q1_hi, m1, l1, o1_lo, o1_hi);
                if (n_tok > 2u) PREF_UPD(q2_lo, q2_hi, m2, l2, o2_lo, o2_hi);
                if (n_tok > 3u) PREF_UPD(q3_lo, q3_hi, m3, l3, o3_lo, o3_hi);
            }
        } else {
            for (uint j = 0u; j < n_kv; ++j) {
                uint tkv = t0 + j;
                float4 k_lo = float4(tg_k_lo[j][lane]), k_hi = float4(tg_k_hi[j][lane]);
                float4 v_lo = float4(tg_v_lo[j][lane]), v_hi = float4(tg_v_hi[j][lane]);
                if (tkv <= pos0) PREF_UPD(q0_lo, q0_hi, m0, l0, o0_lo, o0_hi);
                if (n_tok > 1u && tkv <= pos1) PREF_UPD(q1_lo, q1_hi, m1, l1, o1_lo, o1_hi);
                if (n_tok > 2u && tkv <= pos2) PREF_UPD(q2_lo, q2_hi, m2, l2, o2_lo, o2_hi);
                if (n_tok > 3u && tkv <= pos3) PREF_UPD(q3_lo, q3_hi, m3, l3, o3_lo, o3_hi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef PREF_UPD

    #define STORE_PREF_O(ti, lv, olo, ohi) do { \
        if ((ti) < n_tok) { \
            uint _bi = b_base + (ti); \
            float _il = ((lv) > 0.0f) ? (1.0f / (lv)) : 0.0f; \
            device const float* _row = batch_qkv_idx + (ulong)_bi * 9856ul; \
            ulong _go = (p.q_gate_interleaved != 0u) ? ((ulong)qh * 512ul + 256ul) : (4096ul + (ulong)qh * 256ul); \
            float4 _glo = *(device const float4*)(_row + _go + (ulong)(lane * 4u)); \
            float4 _ghi = *(device const float4*)(_row + _go + 128ul + (ulong)(lane * 4u)); \
            float4 _sg0 = float4(q4_sigmoid(_glo.x), q4_sigmoid(_glo.y), q4_sigmoid(_glo.z), q4_sigmoid(_glo.w)); \
            float4 _sg1 = float4(q4_sigmoid(_ghi.x), q4_sigmoid(_ghi.y), q4_sigmoid(_ghi.z), q4_sigmoid(_ghi.w)); \
            ulong _dst = ((ulong)_bi * 16ul + (ulong)qh) * 256ul; \
            *(device float4*)(attn_out + _dst + (ulong)(lane * 4u))         = ((olo) * _il) * _sg0; \
            *(device float4*)(attn_out + _dst + 128ul + (ulong)(lane * 4u)) = ((ohi) * _il) * _sg1; \
        } \
    } while (0)

    STORE_PREF_O(0u, l0, o0_lo, o0_hi);
    STORE_PREF_O(1u, l1, o1_lo, o1_hi);
    STORE_PREF_O(2u, l2, o2_lo, o2_hi);
    STORE_PREF_O(3u, l3, o3_lo, o3_hi);
    #undef STORE_PREF_O
}

// D5. Pure-FP32 GQA simdgroup_float8x8 Sparse/Long Prefill FlashAttention (B >= 64, 7.09 KiB SRAM <= 7.5 KiB!)
//     1 TG = 1 KV head = ALL 8 Q heads x 16 KV tokens (4 sparse 4-tok blocks) using hardware simdgroup_float8x8!
//     4 simdgroups partition head_dim=256 (64 dims/SG = 8 tiles of 8x8), loaded once into Q_mat[0..7] regs.
//     All 128 threads participate in parallel 16-lane simd_shuffle_xor softmax (1 exp2/thread, 2x fewer TG barriers).
//     Grid: (2 KV heads, B, 1) [kvh in X = Rule #11!], threadsPerThreadgroup = 128 (4 simdgroups).
kernel void q4_batch_prefill_full_attn_sparse_sgmm(
    device const float* q_rot [[buffer(0)]],            // [B, 16, 256]
    device const float* batch_qkv_idx [[buffer(1)]],    // [B, 9856]
    device const uint* positions [[buffer(2)]],         // [B]
    device const uint* seq_ids [[buffer(3)]],           // [B]
    device const uint* seq_page_tables [[buffer(4)]],   // [num_seqs, stride]
    device const uint* selected_blocks [[buffer(5)]],   // [B, 512]
    device const bfloat* k_cache [[buffer(6)]],         // [10, 2, num_pages, 16, 256]
    device const bfloat* v_cache [[buffer(7)]],         // [10, 2, num_pages, 16, 256]
    device float* attn_out [[buffer(8)]],               // [B, 16, 256]
    constant Q4FullAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint kvh = tgid.x;       // 0 or 1 (kept in X per Rule #11!)
    uint b = tgid.y;
    if (b >= p.batch_size) return;

    uint sid = tid >> 5;     // 0..3 (owns 64 head dims: d_base = sid * 64)
    uint lane = tid & 31u;   // 0..31
    uint d_base = sid * 64u;
    uint t_loc = lane >> 2;  // 0..7
    uint d_loc = (lane & 3u) << 3; // 0, 8, 16, 24
    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);

    threadgroup float KV[4][8][36];    // 4.50 KiB (per-SG 8x32 float staging)
    threadgroup float S_part[4][8][16];// 2.00 KiB (per-SG 8x16 float partial scores)
    threadgroup float P_tg[8][16];     // 0.50 KiB (8 Q heads x 16 KV probs, pure FP32!)
    threadgroup float m_tg[8];
    threadgroup float l_tg[8];
    threadgroup float alpha_tg[8];

    if (tid < 8u) {
        m_tg[tid] = -1e30f;
        l_tg[tid] = 0.0f;
    }

    // Load Q[8 heads, 64 dims] ONCE into registers Q_mat[0..7] via KV[sid] staging
    simdgroup_float8x8 Q_mat[8];
    simdgroup_float8x8 O_mat[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        O_mat[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    ulong q_tok_base = ((ulong)b * 16ul + (ulong)(kvh * 8u + t_loc)) * 256ul;
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        uint d_off = d_base + h * 32u + d_loc;
        *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) = *(device const float4*)(q_rot + q_tok_base + (ulong)(d_off + 0u));
        *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) = *(device const float4*)(q_rot + q_tok_base + (ulong)(d_off + 4u));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_load(Q_mat[h * 4u + j], &KV[sid][0][j * 8u], 36, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = positions[b];
    uint total_kv = pos + 1u;
    uint complete_4blks = total_kv >> 2;
    bool use_sparse = (complete_4blks > p.sparse_top_blocks);
    uint seq_id = seq_ids[b];
    device const uint* pt = seq_page_tables + (ulong)seq_id * (ulong)p.page_table_stride;
    ulong head_kv_base = ((ulong)p.full_layer_idx * (ulong)Q4_FULL_KV_HEADS + (ulong)kvh)
                       * (ulong)p.max_seq_len * (ulong)Q4_FULL_HEAD_DIM;

    uint s_qh = tid >> 4;   // 0..7
    uint s_tk = tid & 15u;  // 0..15

    #define SGMM_K_8(ok_v, row_v, s_col) do { \
        simdgroup_float8x8 _sa = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        for (uint _h = 0u; _h < 2u; ++_h) { \
            uint _doff = d_base + _h * 32u + d_loc; \
            if (ok_v) { \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) = float4(*(device const bfloat4*)(k_cache + (row_v) + (ulong)(_doff + 0u))); \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) = float4(*(device const bfloat4*)(k_cache + (row_v) + (ulong)(_doff + 4u))); \
            } else { \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) = float4(0.0f); \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) = float4(0.0f); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint _j = 0u; _j < 4u; ++_j) { \
                simdgroup_float8x8 _km; \
                simdgroup_load(_km, &KV[sid][0][_j * 8u], 36, ulong2(0, 0), true); \
                simdgroup_multiply_accumulate(_sa, Q_mat[_h * 4u + _j], _km, _sa); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        simdgroup_store(_sa, &S_part[sid][0][(s_col)], 16, ulong2(0, 0), false); \
    } while (0)

    #define SGMM_V_8(ok_v, row_v, p_col) do { \
        simdgroup_float8x8 _pm; \
        simdgroup_load(_pm, &P_tg[0][(p_col)], 16, ulong2(0, 0), false); \
        for (uint _h = 0u; _h < 2u; ++_h) { \
            uint _doff = d_base + _h * 32u + d_loc; \
            if (ok_v) { \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) = float4(*(device const bfloat4*)(v_cache + (row_v) + (ulong)(_doff + 0u))); \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) = float4(*(device const bfloat4*)(v_cache + (row_v) + (ulong)(_doff + 4u))); \
            } else { \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) = float4(0.0f); \
                *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) = float4(0.0f); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint _j = 0u; _j < 4u; ++_j) { \
                simdgroup_float8x8 _vm; \
                simdgroup_load(_vm, &KV[sid][0][_j * 8u], 36, ulong2(0, 0), false); \
                simdgroup_multiply_accumulate(O_mat[_h * 4u + _j], _pm, _vm, O_mat[_h * 4u + _j]); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

    #define SGMM_ATTN_16TOK(n_valid_expr, ptok0_expr, ptok1_expr) do { \
        uint _nv = (n_valid_expr); \
        bool _ok0 = (t_loc < _nv); \
        bool _ok1 = ((t_loc + 8u) < _nv); \
        ulong _row0 = _ok0 ? (head_kv_base + (ptok0_expr) * 256ul) : 0ul; \
        ulong _row1 = _ok1 ? (head_kv_base + (ptok1_expr) * 256ul) : 0ul; \
        SGMM_K_8(_ok0, _row0, 0u); \
        if (_nv > 8u) { SGMM_K_8(_ok1, _row1, 8u); } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        /* Parallel 128-thread softmax: 8 Q heads x 16 KV tokens, 16-lane simd_shuffle_xor! */ \
        float _sv = (s_tk < _nv) \
            ? ((S_part[0][s_qh][s_tk] + S_part[1][s_qh][s_tk]) + (S_part[2][s_qh][s_tk] + S_part[3][s_qh][s_tk])) \
            : -1e30f; \
        float _rm = _sv; \
        _rm = max(_rm, simd_shuffle_xor(_rm, 8u)); \
        _rm = max(_rm, simd_shuffle_xor(_rm, 4u)); \
        _rm = max(_rm, simd_shuffle_xor(_rm, 2u)); \
        _rm = max(_rm, simd_shuffle_xor(_rm, 1u)); \
        float _m_old = m_tg[s_qh]; \
        float _m_new = max(_m_old, _rm); \
        float _al = exp2(_m_old - _m_new); \
        float _pr = (s_tk < _nv) ? exp2(_sv - _m_new) : 0.0f; \
        P_tg[s_qh][s_tk] = _pr; \
        float _ladd = _pr; \
        _ladd += simd_shuffle_xor(_ladd, 8u); \
        _ladd += simd_shuffle_xor(_ladd, 4u); \
        _ladd += simd_shuffle_xor(_ladd, 2u); \
        _ladd += simd_shuffle_xor(_ladd, 1u); \
        if (s_tk == 0u) { \
            l_tg[s_qh] = fma(l_tg[s_qh], _al, _ladd); \
            m_tg[s_qh] = _m_new; \
            alpha_tg[s_qh] = _al; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float _al_r = alpha_tg[r_lane]; \
        for (uint _i = 0u; _i < 8u; ++_i) { \
            O_mat[_i].thread_elements()[0] *= _al_r; \
            O_mat[_i].thread_elements()[1] *= _al_r; \
        } \
        SGMM_V_8(_ok0, _row0, 0u); \
        if (_nv > 8u) { SGMM_V_8(_ok1, _row1, 8u); } \
    } while (0)

    if (use_sparse) {
        device const uint* sel = selected_blocks + (ulong)b * (ulong)p.sparse_top_blocks;
        for (uint i = 0u; i < p.sparse_top_blocks; i += 4u) {
            uint blk0 = (t_loc < 4u) ? sel[i + 0u] : sel[i + 1u];
            uint blk1 = (t_loc < 4u) ? sel[i + 2u] : sel[i + 3u];
            ulong ptok0 = ((ulong)pt[blk0 >> 2] << Q4_KV_BLOCK_SHIFT) | (ulong)(((blk0 & 3u) << 2) | (t_loc & 3u));
            ulong ptok1 = ((ulong)pt[blk1 >> 2] << Q4_KV_BLOCK_SHIFT) | (ulong)(((blk1 & 3u) << 2) | (t_loc & 3u));
            SGMM_ATTN_16TOK(16u, ptok0, ptok1);
        }
        uint tail_start = complete_4blks << 2;
        uint tail_n = total_kv - tail_start;
        if (tail_n > 0u) {
            uint tk0 = tail_start + t_loc;
            ulong ptok0 = (t_loc < tail_n)
                ? (((ulong)pt[tk0 >> Q4_KV_BLOCK_SHIFT] << Q4_KV_BLOCK_SHIFT) | (ulong)(tk0 & (Q4_KV_BLOCK_SIZE - 1u)))
                : 0ul;
            SGMM_ATTN_16TOK(tail_n, ptok0, 0ul);
        }
    } else {
        for (uint t0 = 0u; t0 < total_kv; t0 += 16u) {
            uint nv = min(16u, total_kv - t0);
            uint tk0 = t0 + t_loc;
            uint tk1 = t0 + 8u + t_loc;
            ulong ptok0 = (t_loc < nv)
                ? (((ulong)pt[tk0 >> Q4_KV_BLOCK_SHIFT] << Q4_KV_BLOCK_SHIFT) | (ulong)(tk0 & (Q4_KV_BLOCK_SIZE - 1u)))
                : 0ul;
            ulong ptok1 = ((t_loc + 8u) < nv)
                ? (((ulong)pt[tk1 >> Q4_KV_BLOCK_SHIFT] << Q4_KV_BLOCK_SHIFT) | (ulong)(tk1 & (Q4_KV_BLOCK_SIZE - 1u)))
                : 0ul;
            SGMM_ATTN_16TOK(nv, ptok0, ptok1);
        }
    }
    #undef SGMM_ATTN_16TOK
    #undef SGMM_V_8
    #undef SGMM_K_8

    // Normalize by 1/l, apply output sigmoid gate, and store attn_out[b, kvh*8 + 0..7, d_base..+63]
    uint qh_out = kvh * 8u + t_loc;
    float inv_l = (l_tg[t_loc] > 0.0f) ? (1.0f / l_tg[t_loc]) : 0.0f;
    device const float* qkv_row = batch_qkv_idx + (ulong)b * 9856ul;
    ulong g_off = (p.q_gate_interleaved != 0u) ? ((ulong)qh_out * 512ul + 256ul) : (4096ul + (ulong)qh_out * 256ul);
    ulong out_row = ((ulong)b * 16ul + (ulong)qh_out) * 256ul;

    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(O_mat[h * 4u + j], &KV[sid][0][j * 8u], 36, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint d_off = d_base + h * 32u + d_loc;
        float4 o0 = *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 0u]) * inv_l;
        float4 o1 = *(threadgroup float4*)(&KV[sid][t_loc][d_loc + 4u]) * inv_l;
        float4 g0 = *(device const float4*)(qkv_row + g_off + (ulong)(d_off + 0u));
        float4 g1 = *(device const float4*)(qkv_row + g_off + (ulong)(d_off + 4u));
        float4 sg0 = float4(q4_sigmoid(g0.x), q4_sigmoid(g0.y), q4_sigmoid(g0.z), q4_sigmoid(g0.w));
        float4 sg1 = float4(q4_sigmoid(g1.x), q4_sigmoid(g1.y), q4_sigmoid(g1.z), q4_sigmoid(g1.w));
        *(device float4*)(attn_out + out_row + (ulong)(d_off + 0u)) = o0 * sg0;
        *(device float4*)(attn_out + out_row + (ulong)(d_off + 4u)) = o1 * sg1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// SECTION E: 256-EXPERT MoE (BF16 ROUTER + TOP-8 + SHARED EXPERT + HC SCATTER)
// ============================================================================

struct Q4RouterParams {
    uint batch_size;
    uint norm_topk_prob;     // 1 = renormalize top-8 softmax weights (verified w/ ref-scout)
    uint softmax_before_topk;// 1 = softmax over all 256 then top-8, 0 = top-8 then softmax
};

// E1. C=1 & Batched Fused Unquantized BF16 Router [256, 2048] + 4-bit Shared Expert Gate [1, 2048]!
//     Grid: (65, B, 1), threadsPerThreadgroup = 128 (4 simdgroups).
//       tgid.x 0..63 -> 4 experts per TG (256 experts total), 100% coalesced bfloat4!
//       tgid.x == 64 -> sid 0 computes 4-bit shared_expert_gate(x) -> sigmoid -> shared_gate_out[b]!
kernel void q4_moe_router_bf16_and_shared_gate(
    device const bfloat4* router_w4 [[buffer(0)]],   // [256, 512] bfloat4
    device const uint4* sh_gate_w [[buffer(1)]],     // [1, 64] uint4
    device const bfloat2* sh_gate_sb2 [[buffer(2)]], // [1, 32] bfloat2
    device const float* batch_x [[buffer(3)]],       // [B, 2048]
    device float* router_logits [[buffer(4)]],       // [B, 256]
    device float* shared_gate_out [[buffer(5)]],     // [B]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tgid.y;
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    device const float4* x4 = (device const float4*)(batch_x + (ulong)b * 2048ul);

    if (tgid.x == 64u) {
        if (sid != 0u) return;
        float acc = 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint u4_idx = half_i * 32u + lane;
            uint grp = u4_idx >> 1;
            uint4 wv = sh_gate_w[u4_idx];
            uint xb = u4_idx << 3;
            float qx = 0.0f, sum_x = 0.0f;
            #define SHG_STEP(pw, j0, j1) do { \
                float4 xa = x4[xb + (j0)], xb_v = x4[xb + (j1)]; \
                sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb_v.x + xb_v.y) + (xb_v.z + xb_v.w)); \
                qx += q4_word_dot((pw), xa, xb_v); \
            } while (0)
            SHG_STEP(wv.x, 0, 1);
            SHG_STEP(wv.y, 2, 3);
            SHG_STEP(wv.z, 4, 5);
            SHG_STEP(wv.w, 6, 7);
            #undef SHG_STEP
            float2 sb = float2(sh_gate_sb2[grp]);
            acc = fma(sb.x, qx, fma(sb.y, sum_x, acc));
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            shared_gate_out[b] = q4_sigmoid(v);
        }
        return;
    }

    uint expert = tgid.x * 4u + sid;
    device const bfloat4* w4 = router_w4 + (ulong)expert * 512ul;
    float acc = 0.0f;
    for (uint i = lane; i < 512u; i += 32u) {
        acc += dot(float4(w4[i]), x4[i]);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        router_logits[(ulong)b * 256ul + (ulong)expert] = total;
    }
}

// E1b. Batched FP32 SGMM BF16 Router + Shared Gate for B > 64 (BM=32, BN=32, BK=16, 5.0 KiB SRAM!)
//      Grid: (9, ceil(B / 32), 1), threadsPerThreadgroup = 128.
//      tgid.x 0..7 -> 32 experts per TG (256 total); tgid.x == 8 -> shared_expert_gate for B tile.
kernel void q4_batch_router_bf16_sgmm_m32(
    device const bfloat* router_w [[buffer(0)]],     // [256, 2048] bfloat
    device const uint4* sh_gate_w [[buffer(1)]],     // [1, 64] uint4
    device const bfloat2* sh_gate_sb2 [[buffer(2)]], // [1, 32] bfloat2
    device const float* batch_x [[buffer(3)]],       // [B, 2048]
    device float* router_logits [[buffer(4)]],       // [B, 256]
    device float* shared_gate_out [[buffer(5)]],     // [B]
    constant uint& batch_size [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b_base = tgid.y * 32u;
    if (b_base >= batch_size) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;

    if (tgid.x == 8u) {
        for (uint m = sid; m < 32u; m += 4u) {
            uint b = b_base + m;
            if (b >= batch_size) break;
            device const float4* x4 = (device const float4*)(batch_x + (ulong)b * 2048ul);
            float acc = 0.0f;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint u4_idx = half_i * 32u + lane;
                uint grp = u4_idx >> 1;
                uint4 wv = sh_gate_w[u4_idx];
                uint xb = u4_idx << 3;
                float qx = 0.0f, sum_x = 0.0f;
                #define SHG_M32(pw, j0, j1) do { \
                    float4 xa = x4[xb + (j0)], xb_v = x4[xb + (j1)]; \
                    sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb_v.x + xb_v.y) + (xb_v.z + xb_v.w)); \
                    qx += q4_word_dot((pw), xa, xb_v); \
                } while (0)
                SHG_M32(wv.x, 0, 1);
                SHG_M32(wv.y, 2, 3);
                SHG_M32(wv.z, 4, 5);
                SHG_M32(wv.w, 6, 7);
                #undef SHG_M32
                float2 sb = float2(sh_gate_sb2[grp]);
                acc = fma(sb.x, qx, fma(sb.y, sum_x, acc));
            }
            float v = simd_sum(acc);
            if (lane == 0u) shared_gate_out[b] = q4_sigmoid(v);
        }
        return;
    }

    uint row_base = tgid.x * 32u;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 16u;

    threadgroup float As[32][20]; // 2.5 KiB
    threadgroup float Bs[32][20]; // 2.5 KiB (total 5.0 KiB <= 7.5 KiB!)

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    bool a_ok = (b_base + am < batch_size);
    device const float* x_row = batch_x + (ulong)(a_ok ? (b_base + am) : 0u) * 2048ul;
    device const bfloat* w_row = router_w + (ulong)(row_base + am) * 2048ul;

    for (uint k_base = 0u; k_base < 2048u; k_base += 16u) {
        if (a_ok) {
            *(threadgroup float4*)(&As[am][a_col]) = *(device const float4*)(x_row + (ulong)(k_base + a_col));
        } else {
            *(threadgroup float4*)(&As[am][a_col]) = float4(0.0f);
        }
        *(threadgroup float4*)(&Bs[am][a_col]) = float4(*(device const bfloat4*)(w_row + (ulong)(k_base + a_col)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(a1, &As[sg_m + 8u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n + 0u][ks], 20, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8u][ks], 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
    #define ST_RTR(acc_m, rm_o, rn_o) do { \
        uint _gm = b_base + sg_m + (rm_o) + r_lane; \
        if (_gm < batch_size) { \
            uint _gn = row_base + sg_n + (rn_o) + c_lane; \
            ulong _dst = (ulong)_gm * 256ul + (ulong)_gn; \
            router_logits[_dst + 0ul] = (acc_m).thread_elements()[0]; \
            router_logits[_dst + 1ul] = (acc_m).thread_elements()[1]; \
        } \
    } while (0)
    ST_RTR(acc00, 0u, 0u);
    ST_RTR(acc01, 0u, 8u);
    ST_RTR(acc10, 8u, 0u);
    ST_RTR(acc11, 8u, 8u);
    #undef ST_RTR
}

// Inline helper: 32-lane Softmax + Top-8 over 256 router logits (8 floats/lane = 2x float4!)
inline void simd_router256_topk8(
    device const float4* router_logits4, // [64] float4 = 256 logits
    uint lane,
    uint norm_topk_prob,
    threadgroup uint* tg_ids,
    threadgroup float* tg_weights)
{
    float4 v0 = router_logits4[lane];
    float4 v1 = router_logits4[lane + 32u];

    float lmax = max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                     max(max(v1.x, v1.y), max(v1.z, v1.w)));
    float max_v = simd_max(lmax);

    float4 e0 = exp(v0 - max_v);
    float4 e1 = exp(v1 - max_v);
    float sum_e = simd_sum(((e0.x + e0.y) + (e0.z + e0.w)) + ((e1.x + e1.y) + (e1.z + e1.w)));
    float inv_e = 1.0f / sum_e;
    float4 p0 = e0 * inv_e;
    float4 p1 = e1 * inv_e;

    uint base0 = lane << 2;
    uint base1 = (lane + 32u) << 2;
    float topk_sum = 0.0f;

    for (uint k = 0u; k < Q4_TOP_K; ++k) {
        float bp = p0.x; uint bi = base0 + 0u;
        if (p0.y > bp) { bp = p0.y; bi = base0 + 1u; }
        if (p0.z > bp) { bp = p0.z; bi = base0 + 2u; }
        if (p0.w > bp) { bp = p0.w; bi = base0 + 3u; }
        if (p1.x > bp) { bp = p1.x; bi = base1 + 0u; }
        if (p1.y > bp) { bp = p1.y; bi = base1 + 1u; }
        if (p1.z > bp) { bp = p1.z; bi = base1 + 2u; }
        if (p1.w > bp) { bp = p1.w; bi = base1 + 3u; }

        float g_max = simd_max(bp);
        uint cand = (bp == g_max) ? bi : 1024u;
        uint winner = simd_min(cand);

        if (lane == 0u) {
            tg_ids[k] = winner;
            tg_weights[k] = g_max;
        }
        topk_sum += g_max;

        if (winner < 128u) {
            if ((winner >> 2) == lane) {
                uint woff = winner & 3u;
                if (woff == 0u) p0.x = -2.0f;
                else if (woff == 1u) p0.y = -2.0f;
                else if (woff == 2u) p0.z = -2.0f;
                else p0.w = -2.0f;
            }
        } else {
            if (((winner - 128u) >> 2) == lane) {
                uint woff = winner & 3u;
                if (woff == 0u) p1.x = -2.0f;
                else if (woff == 1u) p1.y = -2.0f;
                else if (woff == 2u) p1.z = -2.0f;
                else p1.w = -2.0f;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (norm_topk_prob != 0u && lane < Q4_TOP_K) {
        tg_weights[lane] *= (1.0f / topk_sum);
    }
}

// E2. C=1 Fused 256-Expert Top-8 + 8 Routed + 1 Shared Expert Interleaved Gate+Up+SiLU!
//     ZERO x_tg SRAM! 128 threads/TG (4 rows/TG).
//     Grid: (512 / 4 = 128, 9, 1): tgid.y = 0..7 (routed experts), tgid.y = 8 (shared expert!).
kernel void q4_moe_gate_up_swiglu_c1(
    device const uint4* gu_w_u32x4 [[buffer(0)]],     // [256, 1024, 64] uint4 (interleaved g,u)
    device const bfloat2* gu_sb2 [[buffer(1)]],       // [256, 1024, 32] bfloat2
    device const uint4* sh_gu_w [[buffer(2)]],        // [1024, 64] uint4 (shared expert interleaved g,u)
    device const bfloat2* sh_gu_sb2 [[buffer(3)]],    // [1024, 32] bfloat2
    device const float* x_in [[buffer(4)]],           // [2048]
    device const float4* router_logits4 [[buffer(5)]],// [64] float4 = 256 logits
    device uint* topk_ids_out [[buffer(6)]],          // [8] written by TG(0,0)
    device float* topk_weights_out [[buffer(7)]],     // [8] written by TG(0,0)
    device float* moe_act [[buffer(8)]],              // [9, 512] (slots 0..7 routed, slot 8 shared!)
    constant Q4RouterParams& rp [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_ids[8];
    threadgroup float tg_w[8];

    uint slot = tgid.y; // 0..8
    if (slot < Q4_TOP_K && tid < 32u) {
        simd_router256_topk8(router_logits4, tid, rp.norm_topk_prob, tg_ids, tg_w);
        if (tgid.x == 0u && slot == 0u && tid < Q4_TOP_K) {
            topk_ids_out[tid] = tg_ids[tid];
            topk_weights_out[tid] = tg_w[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint out_row = tgid.x * 4u + sid; // 0..511

    device const uint4* w_base_ptr;
    device const bfloat2* sb_base_ptr;
    ulong wr0;
    if (slot < Q4_TOP_K) {
        uint expert = tg_ids[slot];
        w_base_ptr = gu_w_u32x4;
        sb_base_ptr = gu_sb2;
        wr0 = ((ulong)expert * (ulong)Q4_MOE_INTER + (ulong)out_row) * 2ul;
    } else {
        w_base_ptr = sh_gu_w;
        sb_base_ptr = sh_gu_sb2;
        wr0 = (ulong)out_row * 2ul;
    }
    ulong wr1 = wr0 + 1ul;
    device const float4* x4_all = (device const float4*)x_in;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        uint u4_idx = half_i * 32u + lane;
        uint grp = u4_idx >> 1;
        uint4 w0 = w_base_ptr[wr0 * 64ul + (ulong)u4_idx];
        uint4 w1 = w_base_ptr[wr1 * 64ul + (ulong)u4_idx];

        device const float4* x4 = x4_all + (u4_idx << 3);
        float q0 = 0.0f, q1 = 0.0f, sum_x = 0.0f;
        #define Q4_GU2(wa, wb, j0, j1) do { \
            float4 xa = x4[(j0)], xb = x4[(j1)]; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            q0 += q4_word_dot((wa), xa, xb); \
            q1 += q4_word_dot((wb), xa, xb); \
        } while (0)
        Q4_GU2(w0.x, w1.x, 0, 1);
        Q4_GU2(w0.y, w1.y, 2, 3);
        Q4_GU2(w0.z, w1.z, 4, 5);
        Q4_GU2(w0.w, w1.w, 6, 7);
        #undef Q4_GU2

        float2 sb0 = float2(sb_base_ptr[wr0 * 32ul + (ulong)grp]);
        float2 sb1 = float2(sb_base_ptr[wr1 * 32ul + (ulong)grp]);
        g_acc = fma(sb0.x, q0, fma(sb0.y, sum_x, g_acc));
        u_acc = fma(sb1.x, q1, fma(sb1.y, sum_x, u_acc));
    }

    float g0 = simd_sum(g_acc);
    float u0 = simd_sum(u_acc);
    if (lane == 0u) {
        moe_act[(ulong)slot * (ulong)Q4_MOE_INTER + (ulong)out_row] = q4_silu(g0) * u0;
    }
}

// E3. C=1 Bandwidth-Saturated 32-Lane Full-Row MoE Down (8 Routed + 1 Shared) + Fused 4-Stream HC Scatter!
//     Follows Empirical Rule #4: 32-lane full-row bfloat2 dot product!
//     MOE_INTER = 512 = 64 u32 words -> EXACTLY 2 u32 words per lane (lane, lane+32), 8 groups!
//     Grid: (2048, 1, 1), threadsPerThreadgroup = 128 (4 simdgroups).
//     sg 0..3 each do 2 routed experts; sg 0 ALSO does shared expert weighted by shared_gate[0]!
//     Epilogue scatters H[s, row] += inject_w[s] * total directly into all 4 streams!
kernel void q4_moe_down_hc_scatter_c1(
    device const uint* down_w_u32 [[buffer(0)]],      // [256, 2048, 64] u32
    device const bfloat2* down_sb2 [[buffer(1)]],     // [256, 2048, 8] bfloat2
    device const uint* sh_down_w [[buffer(2)]],       // [2048, 64] u32
    device const bfloat2* sh_down_sb2 [[buffer(3)]],  // [2048, 8] bfloat2
    device const float* moe_act [[buffer(4)]],        // [9, 512]
    device const uint* topk_ids [[buffer(5)]],        // [8]
    device const float* topk_weights [[buffer(6)]],   // [8]
    device const float* shared_gate [[buffer(7)]],    // [1] sigmoid(shared_expert_gate(x))
    device const float* inject_w [[buffer(8)]],       // [4]
    device float* h4 [[buffer(9)]],                   // [4, 2048] in-place scatter!
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_part[4];
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    uint g0 = lane >> 3;         // 0..3
    uint g1 = (lane + 32u) >> 3; // 4..7
    uint x4_0 = lane << 1;
    uint x4_1 = (lane + 32u) << 1;

    float acc = 0.0f;
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint slot = sid * 2u + sub;
        uint expert = topk_ids[slot];
        float w_exp = topk_weights[slot];

        ulong r = (ulong)expert * (ulong)Q4_HIDDEN + (ulong)row;
        uint p0 = down_w_u32[r * 64ul + (ulong)lane];
        uint p1 = down_w_u32[r * 64ul + (ulong)(lane + 32u)];
        float2 sb0 = float2(down_sb2[r * 8ul + (ulong)g0]);
        float2 sb1 = float2(down_sb2[r * 8ul + (ulong)g1]);

        device const float4* act4 = (device const float4*)(moe_act + (ulong)slot * (ulong)Q4_MOE_INTER);
        float4 xa0 = act4[x4_0], xb0 = act4[x4_0 + 1u];
        float4 xa1 = act4[x4_1], xb1 = act4[x4_1 + 1u];
        float sx0 = ((xa0.x + xa0.y) + (xa0.z + xa0.w)) + ((xb0.x + xb0.y) + (xb0.z + xb0.w));
        float sx1 = ((xa1.x + xa1.y) + (xa1.z + xa1.w)) + ((xb1.x + xb1.y) + (xb1.z + xb1.w));
        float part = fma(sb0.x, q4_word_dot(p0, xa0, xb0), sb0.y * sx0);
        part = fma(sb1.x, q4_word_dot(p1, xa1, xb1), fma(sb1.y, sx1, part));
        acc = fma(w_exp, part, acc);
    }

    if (sid == 0u) {
        float w_sh = shared_gate[0];
        uint p0 = sh_down_w[(ulong)row * 64ul + (ulong)lane];
        uint p1 = sh_down_w[(ulong)row * 64ul + (ulong)(lane + 32u)];
        float2 sb0 = float2(sh_down_sb2[(ulong)row * 8ul + (ulong)g0]);
        float2 sb1 = float2(sh_down_sb2[(ulong)row * 8ul + (ulong)g1]);
        device const float4* act4 = (device const float4*)(moe_act + 8ul * (ulong)Q4_MOE_INTER);
        float4 xa0 = act4[x4_0], xb0 = act4[x4_0 + 1u];
        float4 xa1 = act4[x4_1], xb1 = act4[x4_1 + 1u];
        float sx0 = ((xa0.x + xa0.y) + (xa0.z + xa0.w)) + ((xb0.x + xb0.y) + (xb0.z + xb0.w));
        float sx1 = ((xa1.x + xa1.y) + (xa1.z + xa1.w)) + ((xb1.x + xb1.y) + (xb1.z + xb1.w));
        float part = fma(sb0.x, q4_word_dot(p0, xa0, xb0), sb0.y * sx0);
        part = fma(sb1.x, q4_word_dot(p1, xa1, xb1), fma(sb1.y, sx1, part));
        acc = fma(w_sh, part, acc);
    }

    float t = simd_sum(acc);
    if (lane == 0u) tg_part[sid] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = (tg_part[0] + tg_part[1]) + (tg_part[2] + tg_part[3]);
        h4[0u * Q4_HIDDEN + row] += inject_w[0] * total;
        h4[1u * Q4_HIDDEN + row] += inject_w[1] * total;
        h4[2u * Q4_HIDDEN + row] += inject_w[2] * total;
        h4[3u * Q4_HIDDEN + row] += inject_w[3] * total;
    }
}

// E4. Batched 256-Expert Top-8 Selection
//     Grid: (B, 1, 1), threadsPerThreadgroup = 32.
kernel void q4_batch_router256_topk8(
    device const float4* batch_router_logits4 [[buffer(0)]], // [B, 64] float4
    device uint* batch_topk_ids [[buffer(1)]],               // [B, 8]
    device float* batch_topk_weights [[buffer(2)]],          // [B, 8]
    constant Q4RouterParams& rp [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_ids[8];
    threadgroup float tg_w[8];
    simd_router256_topk8(batch_router_logits4 + (ulong)b * 64ul, lane, rp.norm_topk_prob, tg_ids, tg_w);
    if (lane < Q4_TOP_K) {
        batch_topk_ids[(ulong)b * 8ul + lane] = tg_ids[lane];
        batch_topk_weights[(ulong)b * 8ul + lane] = tg_w[lane];
    }
}

// E5. Batched 256-Expert Route Bucket + BM=32 Load-Balanced Tile Table!
//     1 TG of 256 threads (1 thread per expert 0..255!)
//     Writes: expert_counts[256], expert_offsets[257], active_experts[257] ([256]=num_active),
//             moe_tile_expert[1024] ([1023]=num_tiles), moe_tile_c0[1024],
//             sorted_tok[B*8], sorted_slot[B*8], sorted_weight[B*8].
kernel void q4_batch_route_bucket_256(
    device const uint* topk_ids [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device uint* expert_counts [[buffer(2)]],       // [256]
    device uint* expert_offsets [[buffer(3)]],      // [257]
    device uint* active_experts [[buffer(4)]],      // [257]
    device uint* moe_tile_expert [[buffer(5)]],     // [1024]
    device uint* moe_tile_c0 [[buffer(6)]],         // [1024]
    device uint* sorted_tok [[buffer(7)]],          // [B * 8]
    device uint* sorted_slot [[buffer(8)]],         // [B * 8]
    device float* sorted_weight [[buffer(9)]],      // [B * 8]
    constant uint& batch_size [[buffer(10)]],
    uint e [[thread_index_in_threadgroup]])
{
    uint total_pairs = batch_size * 8u;
    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_cur[256];
    atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel coalesced histogram: 256 threads stride across total_pairs (32 iters @ B=1024 vs 8192!)
    for (uint i = e; i < total_pairs; i += 256u) {
        uint exp_id = topk_ids[i];
        atomic_fetch_add_explicit(&tg_cnt[exp_id], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (e == 0u) {
        uint off = 0u;
        uint n_act = 0u;
        uint n_tiles = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            uint c = atomic_load_explicit(&tg_cnt[i], memory_order_relaxed);
            atomic_store_explicit(&tg_cur[i], off, memory_order_relaxed);
            expert_counts[i] = c;
            expert_offsets[i] = off;
            if (c > 0u) {
                active_experts[n_act++] = i;
                for (uint c0 = 0u; c0 < c; c0 += 32u) {
                    if (n_tiles < 1023u) {
                        moe_tile_expert[n_tiles] = i;
                        moe_tile_c0[n_tiles] = c0;
                        n_tiles += 1u;
                    }
                }
            }
            off += c;
        }
        expert_offsets[256] = off;
        active_experts[256] = n_act;
        moe_tile_expert[1023] = n_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel coalesced scatter (order within expert bucket does not affect independent token outputs!)
    for (uint i = e; i < total_pairs; i += 256u) {
        uint exp_id = topk_ids[i];
        uint cur = atomic_fetch_add_explicit(&tg_cur[exp_id], 1u, memory_order_relaxed);
        sorted_tok[cur] = i >> 3;
        sorted_slot[cur] = i & 7u;
        sorted_weight[cur] = topk_weights[i];
    }
}

// E6. Batched MoE Gate+Up+SiLU (B <= 8 bandwidth-bound path, 100% unit-stride uint4)
//     Grid: (512 / 4 = 128, min(256, B*8), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_moe_gate_up_q4(
    device const uint4* gu_w_u32x4 [[buffer(0)]],
    device const bfloat2* gu_sb2 [[buffer(1)]],
    device const float* batch_x [[buffer(2)]],       // [B, 2048]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device float* batch_moe_act [[buffer(6)]],       // [B * 8, 512]
    device const uint* active_experts [[buffer(7)]], // [257]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_active = active_experts[256];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint out_row = tgid.x * 4u + sid;
    ulong wr0 = ((ulong)expert * (ulong)Q4_MOE_INTER + (ulong)out_row) * 2ul;
    ulong wr1 = wr0 + 1ul;
    device const float4* x4_all = (device const float4*)batch_x;

    for (uint c = 0u; c < count; ++c) {
        device const float4* x0 = x4_all + (ulong)sorted_tok[base_idx + c] * 512ul;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint u4_idx = half_i * 32u + lane;
            uint grp = u4_idx >> 1;
            uint4 w0 = gu_w_u32x4[wr0 * 64ul + (ulong)u4_idx];
            uint4 w1 = gu_w_u32x4[wr1 * 64ul + (ulong)u4_idx];
            device const float4* x4 = x0 + (u4_idx << 3);
            float q0 = 0.0f, q1 = 0.0f, sx = 0.0f;
            #define BGU_S(wa, wb, j0, j1) do { \
                float4 xa = x4[(j0)], xb = x4[(j1)]; \
                sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
                q0 += q4_word_dot((wa), xa, xb); \
                q1 += q4_word_dot((wb), xa, xb); \
            } while (0)
            BGU_S(w0.x, w1.x, 0, 1); BGU_S(w0.y, w1.y, 2, 3);
            BGU_S(w0.z, w1.z, 4, 5); BGU_S(w0.w, w1.w, 6, 7);
            #undef BGU_S
            float2 sb0 = float2(gu_sb2[wr0 * 32ul + (ulong)grp]);
            float2 sb1 = float2(gu_sb2[wr1 * 32ul + (ulong)grp]);
            g_acc = fma(sb0.x, q0, fma(sb0.y, sx, g_acc));
            u_acc = fma(sb1.x, q1, fma(sb1.y, sx, u_acc));
        }
        float rg = simd_sum(g_acc), ru = simd_sum(u_acc);
        if (lane == 0u) {
            batch_moe_act[(ulong)(base_idx + c) * (ulong)Q4_MOE_INTER + (ulong)out_row] = q4_silu(rg) * ru;
        }
    }
}

// E7. Load-Balanced BM=32 BN=64 BK=32 FP16 SGMM MoE Gate+Up+SiLU (EXACTLY 7.5 KiB SRAM = Rule #1!)
//     As[32][40] (2.5 KiB) + Bs[64][40] (5.0 KiB) = 7.5 KiB -> 4 TGs/CU on M4 Max!
//     Direct register epilogue (ZERO Cs SRAM!).
//     Grid: (512 / 32 = 16, max_moe_tiles, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_moe_gate_up_sgmm_m32(
    device const uint* gu_w_u32 [[buffer(0)]],      // [256, 1024, 256] u32
    device const bfloat2* gu_sb2 [[buffer(1)]],     // [256, 1024, 32] bfloat2
    device const float* batch_x [[buffer(2)]],      // [B, 2048]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device float* batch_moe_act [[buffer(6)]],      // [B * 8, 512]
    device const uint* moe_tile_expert [[buffer(7)]],
    device const uint* moe_tile_c0 [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_tiles = moe_tile_expert[1023];
    if (tgid.y >= num_tiles) return;
    uint expert = moe_tile_expert[tgid.y];
    uint c0 = moe_tile_c0[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];
    uint n_tok = min(32u, count - c0);

    uint out_row_base = tgid.x * 32u;
    ulong w_row_base = ((ulong)expert * (ulong)Q4_MOE_INTER + (ulong)out_row_base) * 2ul;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[32][20];
    threadgroup float Bs[64][20];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;
    uint wk = tid & 1u;
    uint bk = wk << 3;
    ulong wr = w_row_base + (ulong)wn;
    device const uint* w_ptr = gu_w_u32 + wr * 256ul + (ulong)wk;
    device const bfloat2* sb_ptr = gu_sb2 + wr * 32ul;
    bool a_ok = (am < n_tok);
    device const float* x_row = batch_x + (ulong)(a_ok ? sorted_tok[base_idx + c0 + am] : 0u) * (ulong)Q4_HIDDEN;

    for (uint k_grp = 0u; k_grp < (Q4_HIDDEN >> 6); ++k_grp) {
        float2 sb0 = float2(sb_ptr[k_grp]);
        float s = sb0.x, bi = sb0.y;
        uint k_grp_base = k_grp << 6;

        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            uint k_base = k_grp_base + k_sub;
            *(threadgroup float4*)(&As[am][a_col]) = a_ok ? *(device const float4*)(x_row + k_base + a_col) : float4(0.0f);

            uint p0 = *w_ptr; w_ptr += 2u;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &As[sg_m + 0u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(a1, &As[sg_m + 8u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n +  0u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[sg_n +  8u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b2, &Bs[sg_n + 16u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b3, &Bs[sg_n + 24u][ks], 20, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint lane = tid & 31u;
    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    #define Q4_ST_GU(acc_m, rm_off, rn_off) do { \
        uint _lm = sg_m + (rm_off) + r_lane; \
        if (_lm < n_tok) { \
            uint _lr = (sg_n + (rn_off) + c_lane) >> 1; \
            float _g = (acc_m).thread_elements()[0]; \
            float _u = (acc_m).thread_elements()[1]; \
            batch_moe_act[(ulong)(base_idx + c0 + _lm) * (ulong)Q4_MOE_INTER + (out_row_base + _lr)] = q4_silu(_g) * _u; \
        } \
    } while (0)
    Q4_ST_GU(acc00, 0u,  0u); Q4_ST_GU(acc01, 0u,  8u); Q4_ST_GU(acc02, 0u, 16u); Q4_ST_GU(acc03, 0u, 24u);
    Q4_ST_GU(acc10, 8u,  0u); Q4_ST_GU(acc11, 8u,  8u); Q4_ST_GU(acc12, 8u, 16u); Q4_ST_GU(acc13, 8u, 24u);
    #undef Q4_ST_GU
}

// E8. Batched MoE Down (B <= 8 bandwidth-bound path, 32-lane full-row bfloat2 = Rule #4)
//     Grid: (2048 / 16 = 128, min(256, B*8), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_moe_down_q4(
    device const uint* down_w_u32 [[buffer(0)]],
    device const bfloat2* down_sb2 [[buffer(1)]],
    device const float* batch_moe_act [[buffer(2)]],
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
    uint num_active = active_experts[256];
    if (tgid.y >= num_active) return;
    uint expert = active_experts[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = tgid.x * 16u + sid * 4u;
    uint x4_0 = lane << 1;
    uint x4_1 = (lane + 32u) << 1;
    uint g0 = lane >> 3;
    uint g1 = (lane + 32u) >> 3;

    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = row0 + ri;
        ulong r = (ulong)expert * (ulong)Q4_HIDDEN + (ulong)row;
        uint p0 = down_w_u32[r * 64ul + (ulong)lane];
        uint p1 = down_w_u32[r * 64ul + (ulong)(lane + 32u)];
        float2 sb0 = float2(down_sb2[r * 8ul + (ulong)g0]);
        float2 sb1 = float2(down_sb2[r * 8ul + (ulong)g1]);

        for (uint c = 0u; c < count; ++c) {
            uint sidx = base_idx + c;
            device const float4* act4 = (device const float4*)(batch_moe_act + (ulong)sidx * (ulong)Q4_MOE_INTER);
            float4 xa0 = act4[x4_0], xb0 = act4[x4_0 + 1u];
            float4 xa1 = act4[x4_1], xb1 = act4[x4_1 + 1u];
            float sx0 = ((xa0.x + xa0.y) + (xa0.z + xa0.w)) + ((xb0.x + xb0.y) + (xb0.z + xb0.w));
            float sx1 = ((xa1.x + xa1.y) + (xa1.z + xa1.w)) + ((xb1.x + xb1.y) + (xb1.z + xb1.w));
            float part = fma(sb0.x, q4_word_dot(p0, xa0, xb0), sb0.y * sx0);
            part = fma(sb1.x, q4_word_dot(p1, xa1, xb1), fma(sb1.y, sx1, part));
            float total = simd_sum(part);
            if (lane == 0u) {
                uint tok = sorted_tok[sidx];
                uint slot = sorted_slot[sidx];
                float w_exp = sorted_weight[sidx];
                batch_moe_out[((ulong)tok * 8ul + (ulong)slot) * (ulong)Q4_HIDDEN + (ulong)row] = total * w_exp;
            }
        }
    }
}

// E9. Load-Balanced BM=32 BN=64 BK=32 FP16 SGMM MoE Down (EXACTLY 7.5 KiB SRAM = Rule #1!)
//     Grid: (2048 / 64 = 32, max_moe_tiles, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_moe_down_sgmm_m32(
    device const uint* down_w_u32 [[buffer(0)]],    // [256, 2048, 64] u32
    device const bfloat2* down_sb2 [[buffer(1)]],   // [256, 2048, 8] bfloat2
    device const float* batch_moe_act [[buffer(2)]],// [B * 8, 512]
    device const uint* expert_counts [[buffer(3)]],
    device const uint* expert_offsets [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]],
    device const uint* sorted_slot [[buffer(6)]],
    device const float* sorted_weight [[buffer(7)]],
    device float* batch_moe_out [[buffer(8)]],      // [B, 8, 2048]
    device const uint* moe_tile_expert [[buffer(9)]],
    device const uint* moe_tile_c0 [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint num_tiles = moe_tile_expert[1023];
    if (tgid.y >= num_tiles) return;
    uint expert = moe_tile_expert[tgid.y];
    uint c0 = moe_tile_c0[tgid.y];
    uint count = expert_counts[expert];
    uint base_idx = expert_offsets[expert];
    uint n_tok = min(32u, count - c0);

    uint row_base = tgid.x * 64u;
    ulong r_base = (ulong)expert * (ulong)Q4_HIDDEN + (ulong)row_base;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[32][20];
    threadgroup float Bs[64][20];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;
    uint wk = tid & 1u;
    uint bk = wk << 3;
    ulong wr = r_base + (ulong)wn;
    device const uint* w_ptr = down_w_u32 + wr * 64ul + (ulong)wk;
    device const bfloat2* sb_ptr = down_sb2 + wr * 8ul;
    bool a_ok = (am < n_tok);
    device const float* act_row = batch_moe_act + (ulong)(base_idx + c0 + (a_ok ? am : 0u)) * (ulong)Q4_MOE_INTER;

    #pragma unroll
    for (uint k_grp = 0u; k_grp < (Q4_MOE_INTER >> 6); ++k_grp) {
        float2 sb0 = float2(sb_ptr[k_grp]);
        float s = sb0.x, bi = sb0.y;
        uint k_grp_base = k_grp << 6;

        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            uint k_base = k_grp_base + k_sub;
            *(threadgroup float4*)(&As[am][a_col]) = a_ok ? *(device const float4*)(act_row + k_base + a_col) : float4(0.0f);

            uint p0 = *w_ptr; w_ptr += 2u;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &As[sg_m + 0u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(a1, &As[sg_m + 8u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n +  0u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[sg_n +  8u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b2, &Bs[sg_n + 16u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b3, &Bs[sg_n + 24u][ks], 20, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Coalesced 256-byte (2 full cache lines!) epilogue: reuse dead As for metadata + Bs as C_stage[16][64]!
    if (tid < n_tok) {
        uint sidx = base_idx + c0 + tid;
        As[tid][0] = as_type<float>(sorted_tok[sidx]);
        As[tid][1] = as_type<float>(sorted_slot[sidx]);
        As[tid][2] = sorted_weight[sidx];
    }

    threadgroup float* c_stage = &Bs[0][0]; // 1280 floats >= 16 * 64 = 1024 floats (0 extra SRAM!)
    uint r_st = tid >> 4;          // 0..7
    uint c4_st = (tid & 15u) << 2; // 0, 4, ..., 60 (16 consecutive lanes = 64 floats = 256 bytes!)

    // Pass 0: rows 0..15 (sid 0 & sid 1)
    if (sid < 2u) {
        simdgroup_store(acc00, c_stage + 0u * 64u + sg_n +  0u, 64, ulong2(0, 0), false);
        simdgroup_store(acc01, c_stage + 0u * 64u + sg_n +  8u, 64, ulong2(0, 0), false);
        simdgroup_store(acc02, c_stage + 0u * 64u + sg_n + 16u, 64, ulong2(0, 0), false);
        simdgroup_store(acc03, c_stage + 0u * 64u + sg_n + 24u, 64, ulong2(0, 0), false);
        simdgroup_store(acc10, c_stage + 8u * 64u + sg_n +  0u, 64, ulong2(0, 0), false);
        simdgroup_store(acc11, c_stage + 8u * 64u + sg_n +  8u, 64, ulong2(0, 0), false);
        simdgroup_store(acc12, c_stage + 8u * 64u + sg_n + 16u, 64, ulong2(0, 0), false);
        simdgroup_store(acc13, c_stage + 8u * 64u + sg_n + 24u, 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_st < n_tok) {
        uint tok = as_type<uint>(As[r_st][0]);
        uint sl  = as_type<uint>(As[r_st][1]);
        float we = As[r_st][2];
        ulong ob = ((ulong)tok * 8ul + (ulong)sl) * (ulong)Q4_HIDDEN + (ulong)(row_base + c4_st);
        *(device float4*)(batch_moe_out + ob) = (*(threadgroup float4*)(c_stage + r_st * 64u + c4_st)) * we;
    }
    if (r_st + 8u < n_tok) {
        uint lm = r_st + 8u;
        uint tok = as_type<uint>(As[lm][0]);
        uint sl  = as_type<uint>(As[lm][1]);
        float we = As[lm][2];
        ulong ob = ((ulong)tok * 8ul + (ulong)sl) * (ulong)Q4_HIDDEN + (ulong)(row_base + c4_st);
        *(device float4*)(batch_moe_out + ob) = (*(threadgroup float4*)(c_stage + lm * 64u + c4_st)) * we;
    }

    // Pass 1: rows 16..31 (sid 2 & sid 3) — skipped completely if n_tok <= 16!
    if (n_tok > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid >= 2u) {
            simdgroup_store(acc00, c_stage + 0u * 64u + sg_n +  0u, 64, ulong2(0, 0), false);
            simdgroup_store(acc01, c_stage + 0u * 64u + sg_n +  8u, 64, ulong2(0, 0), false);
            simdgroup_store(acc02, c_stage + 0u * 64u + sg_n + 16u, 64, ulong2(0, 0), false);
            simdgroup_store(acc03, c_stage + 0u * 64u + sg_n + 24u, 64, ulong2(0, 0), false);
            simdgroup_store(acc10, c_stage + 8u * 64u + sg_n +  0u, 64, ulong2(0, 0), false);
            simdgroup_store(acc11, c_stage + 8u * 64u + sg_n +  8u, 64, ulong2(0, 0), false);
            simdgroup_store(acc12, c_stage + 8u * 64u + sg_n + 16u, 64, ulong2(0, 0), false);
            simdgroup_store(acc13, c_stage + 8u * 64u + sg_n + 24u, 64, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (16u + r_st < n_tok) {
            uint lm = 16u + r_st;
            uint tok = as_type<uint>(As[lm][0]);
            uint sl  = as_type<uint>(As[lm][1]);
            float we = As[lm][2];
            ulong ob = ((ulong)tok * 8ul + (ulong)sl) * (ulong)Q4_HIDDEN + (ulong)(row_base + c4_st);
            *(device float4*)(batch_moe_out + ob) = (*(threadgroup float4*)(c_stage + r_st * 64u + c4_st)) * we;
        }
        if (24u + r_st < n_tok) {
            uint lm = 24u + r_st;
            uint tok = as_type<uint>(As[lm][0]);
            uint sl  = as_type<uint>(As[lm][1]);
            float we = As[lm][2];
            ulong ob = ((ulong)tok * 8ul + (ulong)sl) * (ulong)Q4_HIDDEN + (ulong)(row_base + c4_st);
            *(device float4*)(batch_moe_out + ob) = (*(threadgroup float4*)(c_stage + (r_st + 8u) * 64u + c4_st)) * we;
        }
    }
}

// E10. Batched Shared Expert Interleaved Gate+Up+SiLU (reuses fast 1-token/4-row or BM=32)
//      Grid: (512 / 4 = 128, B, 1), threadsPerThreadgroup = 128 (or SGMM for large B via generic GEMM + swiglu).
kernel void q4_batch_swiglu_interleaved(
    device const float* gate_up [[buffer(0)]], // [B, 1024] interleaved [g0, u0, g1, u1, ...]
    device float* act_out [[buffer(1)]],       // [B, 512]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tgid.y;
    uint c = tgid.x * 128u + tid;
    if (c >= Q4_MOE_INTER) return;
    float g = gate_up[(ulong)b * 1024ul + (ulong)(c * 2u)];
    float u = gate_up[(ulong)b * 1024ul + (ulong)(c * 2u + 1u)];
    act_out[(ulong)b * (ulong)Q4_MOE_INTER + (ulong)c] = q4_silu(g) * u;
}

// E11. Batched MoE Reduce (8 Routed + Weighted Shared) + 4-Stream HC Residual Scatter!
//      Grid: (2048 / 256 = 8, B, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_moe_reduce_hc_scatter(
    device const float* batch_moe_out [[buffer(0)]],  // [B, 8, 2048]
    device const float* batch_sh_out [[buffer(1)]],   // [B, 2048]
    device const float* shared_gate [[buffer(2)]],    // [B]
    device const float* batch_inject_w [[buffer(3)]], // [B, 4]
    device float* batch_h4 [[buffer(4)]],             // [B, 4, 2048]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tgid.y;
    uint c = tgid.x * 256u + tid;
    device const float* base = batch_moe_out + (ulong)b * 8ul * 2048ul + (ulong)c;
    float sum = ((base[0ul * 2048ul] + base[1ul * 2048ul]) + (base[2ul * 2048ul] + base[3ul * 2048ul]))
              + ((base[4ul * 2048ul] + base[5ul * 2048ul]) + (base[6ul * 2048ul] + base[7ul * 2048ul]));
    sum = fma(shared_gate[b], batch_sh_out[(ulong)b * 2048ul + (ulong)c], sum);

    device const float* iw = batch_inject_w + (ulong)b * 4ul;
    device float* h_row = batch_h4 + (ulong)b * 8192ul;
    h_row[0u * 2048u + c] += iw[0] * sum;
    h_row[1u * 2048u + c] += iw[1] * sum;
    h_row[2u * 2048u + c] += iw[2] * sum;
    h_row[3u * 2048u + c] += iw[3] * sum;
}

// ============================================================================
// SECTION F: HIGH-BANDWIDTH 4-BIT GEMV/GEMM + HC SCATTER EPILOGUE + ARGMAX
// ============================================================================

struct Q4GemvParams {
    uint out_rows;
    uint in_cols;
    uint add_residual; // 0 = overwrite y, 1 = y += dot
};

// F1. C=1 Unit-Stride 4-Rows/SG 4-bit GEMV (in_cols multiple of 2048: 2048, 4096, 8192)
//     Grid: (ceil(out_rows / 16), 1, 1), threadsPerThreadgroup = 128.
kernel void q4_gemv_q4_k2048(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q4GemvParams& params [[buffer(4)]],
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

    bool r1_ok = (row_base + 1u < params.out_rows);
    bool r2_ok = (row_base + 2u < params.out_rows);
    bool r3_ok = (row_base + 3u < params.out_rows);
    ulong r0 = row_base;
    ulong r1 = r1_ok ? (row_base + 1u) : r0;
    ulong r2 = r2_ok ? (row_base + 2u) : r0;
    ulong r3 = r3_ok ? (row_base + 3u) : r0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const float4* x4_all = (device const float4*)x;

    for (uint g_iter = 0u; g_iter < groups_per_lane; ++g_iter) {
        uint u4_base = g_iter * 64u;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint u4_idx = u4_base + half_i * 32u + lane;
            uint grp = u4_idx >> 1;
            uint4 w0 = weights_u32x4[r0 * u4_per_row + u4_idx];
            uint4 w1 = weights_u32x4[r1 * u4_per_row + u4_idx];
            uint4 w2 = weights_u32x4[r2 * u4_per_row + u4_idx];
            uint4 w3 = weights_u32x4[r3 * u4_per_row + u4_idx];

            device const float4* x4 = x4_all + (u4_idx << 3);
            float qx0 = 0.0f, qx1 = 0.0f, qx2 = 0.0f, qx3 = 0.0f, sum_x = 0.0f;
            #define G4_STEP(a0, a1, a2, a3, j0, j1) do { \
                float4 xa = x4[(j0)], xb = x4[(j1)]; \
                sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
                qx0 += q4_word_dot((a0), xa, xb); qx1 += q4_word_dot((a1), xa, xb); \
                qx2 += q4_word_dot((a2), xa, xb); qx3 += q4_word_dot((a3), xa, xb); \
            } while (0)
            G4_STEP(w0.x, w1.x, w2.x, w3.x, 0, 1);
            G4_STEP(w0.y, w1.y, w2.y, w3.y, 2, 3);
            G4_STEP(w0.z, w1.z, w2.z, w3.z, 4, 5);
            G4_STEP(w0.w, w1.w, w2.w, w3.w, 6, 7);
            #undef G4_STEP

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

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        if (params.add_residual != 0u) {
            y[row_base + 0u] += acc0;
            if (r1_ok) y[row_base + 1u] += acc1;
            if (r2_ok) y[row_base + 2u] += acc2;
            if (r3_ok) y[row_base + 3u] += acc3;
        } else {
            y[row_base + 0u] = acc0;
            if (r1_ok) y[row_base + 1u] = acc1;
            if (r2_ok) y[row_base + 2u] = acc2;
            if (r3_ok) y[row_base + 3u] = acc3;
        }
    }
}

// F2. C=1 Zero-SRAM Unit-Stride 2-Row/SG o_proj [2048, 4096] + Fused 4-Stream HC Scatter!
//     Used by all 10 full attention layers!
//     Grid: (2048 / 8 = 256, 1, 1), threadsPerThreadgroup = 128.
kernel void q4_oproj_hc_scatter_c1(
    device const uint4* weights_u32x4 [[buffer(0)]], // [2048, 128] uint4
    device const bfloat2* sb2 [[buffer(1)]],         // [2048, 64] bfloat2
    device const float* attn_out [[buffer(2)]],      // [4096]
    device const float* inject_w [[buffer(3)]],      // [4]
    device float* h4 [[buffer(4)]],                  // [4, 2048]
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row = (tgid * 4u + sid) * 2u;
    ulong r0 = (ulong)row, r1 = r0 + 1ul;
    device const float4* a4 = (device const float4*)attn_out;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint burst = 0u; burst < 4u; ++burst) {
        uint u4_idx = burst * 32u + lane;
        uint grp = u4_idx >> 1;
        uint4 w0 = weights_u32x4[r0 * 128ul + u4_idx];
        uint4 w1 = weights_u32x4[r1 * 128ul + u4_idx];
        device const float4* x4 = a4 + (u4_idx << 3);

        float qx0 = 0.0f, qx1 = 0.0f, sum_x = 0.0f;
        #define Q4_O2(pa, pb, j0, j1) do { \
            float4 xa = x4[(j0)], xb = x4[(j1)]; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((pa), xa, xb); qx1 += q4_word_dot((pb), xa, xb); \
        } while (0)
        Q4_O2(w0.x, w1.x, 0, 1); Q4_O2(w0.y, w1.y, 2, 3);
        Q4_O2(w0.z, w1.z, 4, 5); Q4_O2(w0.w, w1.w, 6, 7);
        #undef Q4_O2

        float2 sb0 = float2(sb2[r0 * 64ul + grp]);
        float2 sb1 = float2(sb2[r1 * 64ul + grp]);
        acc0 = fma(sb0.x, qx0, fma(sb0.y, sum_x, acc0));
        acc1 = fma(sb1.x, qx1, fma(sb1.y, sum_x, acc1));
    }

    float t0 = simd_sum(acc0), t1 = simd_sum(acc1);
    if (lane == 0u) {
        float w0 = inject_w[0], w1 = inject_w[1], w2 = inject_w[2], w3 = inject_w[3];
        h4[0u * Q4_HIDDEN + row + 0u] += w0 * t0; h4[0u * Q4_HIDDEN + row + 1u] += w0 * t1;
        h4[1u * Q4_HIDDEN + row + 0u] += w1 * t0; h4[1u * Q4_HIDDEN + row + 1u] += w1 * t1;
        h4[2u * Q4_HIDDEN + row + 0u] += w2 * t0; h4[2u * Q4_HIDDEN + row + 1u] += w2 * t1;
        h4[3u * Q4_HIDDEN + row + 0u] += w3 * t0; h4[3u * Q4_HIDDEN + row + 1u] += w3 * t1;
    }
}

// F3. C=1 Fused DeltaNet Gated-RMSNorm + out_proj [2048, 4096] + 4-Stream HC Scatter!
//     Eliminates the separate gated_rmsnorm dispatch on all 30 linear layers (saves 30 dispatches/tok)!
//     Prologue computes all 32 per-head inv_rms[32] in 128B SRAM from L1-hot raw_o[4096].
//     Grid: (2048 / 8 = 256, 1, 1), threadsPerThreadgroup = 128.
kernel void q4_lin_outproj_gated_norm_hc_scatter_c1(
    device const uint4* weights_u32x4 [[buffer(0)]], // [2048, 128] uint4
    device const bfloat2* sb2 [[buffer(1)]],         // [2048, 64] bfloat2
    device const float* raw_o [[buffer(2)]],         // [4096] (32 heads x 128)
    device const float* z_in [[buffer(3)]],          // [4096] (from qkvzab + 8192)
    device const bfloat* norm_w [[buffer(4)]],       // [128]
    device const float* inject_w [[buffer(5)]],      // [4]
    device float* h4 [[buffer(6)]],                  // [4, 2048]
    constant Q4DeltaNetParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_inv_rms[32];
    uint sid = tid >> 5;
    uint lane = tid & 31u;

    device const float4* o4_all = (device const float4*)raw_o;
    device const float4* z4_all = (device const float4*)z_in;
    device const bfloat4* nw4 = (device const bfloat4*)norm_w;

    // 4 simdgroups compute 32 head inv_rms values (8 heads/sg, 128B SRAM!)
    for (uint hi = sid; hi < 32u; hi += 4u) {
        float4 ov = o4_all[hi * 32u + lane];
        float sq = simd_sum(dot(ov, ov));
        if (lane == 0u) {
            tg_inv_rms[hi] = rsqrt(sq * (1.0f / 128.0f) + p.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = (tgid * 4u + sid) * 2u;
    ulong r0 = (ulong)row, r1 = r0 + 1ul;
    float acc0 = 0.0f, acc1 = 0.0f;

    #pragma unroll
    for (uint burst = 0u; burst < 4u; ++burst) {
        uint u4_idx = burst * 32u + lane;
        uint grp = u4_idx >> 1;      // 0..63 (2 groups per 128-dim head!)
        uint hv = grp >> 1;          // 0..31
        float ir = tg_inv_rms[hv];

        uint4 w0 = weights_u32x4[r0 * 128ul + u4_idx];
        uint4 w1 = weights_u32x4[r1 * 128ul + u4_idx];
        uint x4_base = u4_idx << 3;

        float qx0 = 0.0f, qx1 = 0.0f, sum_x = 0.0f;
        #define Q4_LO2(pa, pb, j0, j1) do { \
            uint _i0 = x4_base + (j0), _i1 = x4_base + (j1); \
            float4 _nw0 = float4(nw4[_i0 & 31u]) + ((p.norm_use_centered != 0u) ? float4(1.0f) : float4(0.0f)); \
            float4 _nw1 = float4(nw4[_i1 & 31u]) + ((p.norm_use_centered != 0u) ? float4(1.0f) : float4(0.0f)); \
            float4 _z0 = z4_all[_i0], _z1 = z4_all[_i1]; \
            float4 _g0 = (p.z_gate_use_silu != 0u) \
                ? float4(q4_silu(_z0.x), q4_silu(_z0.y), q4_silu(_z0.z), q4_silu(_z0.w)) \
                : float4(q4_sigmoid(_z0.x), q4_sigmoid(_z0.y), q4_sigmoid(_z0.z), q4_sigmoid(_z0.w)); \
            float4 _g1 = (p.z_gate_use_silu != 0u) \
                ? float4(q4_silu(_z1.x), q4_silu(_z1.y), q4_silu(_z1.z), q4_silu(_z1.w)) \
                : float4(q4_sigmoid(_z1.x), q4_sigmoid(_z1.y), q4_sigmoid(_z1.z), q4_sigmoid(_z1.w)); \
            float4 xa = o4_all[_i0] * (ir * _nw0) * _g0; \
            float4 xb = o4_all[_i1] * (ir * _nw1) * _g1; \
            sum_x += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w)); \
            qx0 += q4_word_dot((pa), xa, xb); qx1 += q4_word_dot((pb), xa, xb); \
        } while (0)
        Q4_LO2(w0.x, w1.x, 0, 1); Q4_LO2(w0.y, w1.y, 2, 3);
        Q4_LO2(w0.z, w1.z, 4, 5); Q4_LO2(w0.w, w1.w, 6, 7);
        #undef Q4_LO2

        float2 sb0 = float2(sb2[r0 * 64ul + grp]);
        float2 sb1 = float2(sb2[r1 * 64ul + grp]);
        acc0 = fma(sb0.x, qx0, fma(sb0.y, sum_x, acc0));
        acc1 = fma(sb1.x, qx1, fma(sb1.y, sum_x, acc1));
    }

    float t0 = simd_sum(acc0), t1 = simd_sum(acc1);
    if (lane == 0u) {
        float w0 = inject_w[0], w1 = inject_w[1], w2 = inject_w[2], w3 = inject_w[3];
        h4[0u * Q4_HIDDEN + row + 0u] += w0 * t0; h4[0u * Q4_HIDDEN + row + 1u] += w0 * t1;
        h4[1u * Q4_HIDDEN + row + 0u] += w1 * t0; h4[1u * Q4_HIDDEN + row + 1u] += w1 * t1;
        h4[2u * Q4_HIDDEN + row + 0u] += w2 * t0; h4[2u * Q4_HIDDEN + row + 1u] += w2 * t1;
        h4[3u * Q4_HIDDEN + row + 0u] += w3 * t0; h4[3u * Q4_HIDDEN + row + 1u] += w3 * t1;
    }
}

// F4. Batched 4-bit SGMM Suite (Rules #1, #2, #8 + optional 4-stream HC scatter epilogue!)
struct Q4BatchGemmParams {
    uint out_rows;
    uint in_cols;
    uint batch_size;
    uint y_stride;
    uint hc_scatter; // 0 = overwrite y[b, row], 1 = scatter H[b, s, row] += inject_w[b, s] * val
};

// F4a0. B <= 8 Pure-FP32 Zero-Spill Bandwidth-Saturated Unit-Stride Multi-Token GEMV (in_cols % 1024 == 0!)
//       Uses explicit scalar registers a0..a7 (ZERO dynamic array indexing -> ZERO register spills!)
//       Reads every weight uint4 + bfloat2 scale/bias ONCE across all B tokens at near-peak 546 GB/s!
//       100% pure FP32 arithmetic matching C=1 q4_gemv_q4_k2048 bit-for-bit (0 SRAM, 0 barriers!).
//       Grid: (ceil(out_rows / 4), 1, 1) for 128 threads, OR (ceil(out_rows / 2), 1, 1) for 64 threads!
kernel void q4_batch_gemv_q4_b8(
    device const uint4* weights_u32x4 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],              // [B, y_stride] OR [B, 8192] when hc_scatter==1
    device const float* inject_w [[buffer(4)]], // [B, 4] (used when hc_scatter==1)
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint sgs_per_tg = tg_size >> 5;
    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid * sgs_per_tg + sid;
    if (row >= params.out_rows) return;

    uint B = params.batch_size;
    uint in_cols = params.in_cols;
    uint num_groups = in_cols >> 6;
    uint u4_per_row = in_cols >> 5;
    uint num_bursts = u4_per_row >> 5; // in_cols / 1024

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    device const uint4* w_row = weights_u32x4 + (ulong)row * (ulong)u4_per_row;
    device const bfloat2* sb_row = sb2 + (ulong)row * (ulong)num_groups;

    #define B8_TOK(bi, acc_v) do { \
        device const float4* x4 = (device const float4*)(x + (ulong)(bi) * (ulong)in_cols) + x4_off; \
        float4 xa0 = x4[0], xb0 = x4[1]; \
        float4 xa1 = x4[2], xb1 = x4[3]; \
        float4 xa2 = x4[4], xb2 = x4[5]; \
        float4 xa3 = x4[6], xb3 = x4[7]; \
        float sx = (((xa0.x + xa0.y) + (xa0.z + xa0.w)) + ((xb0.x + xb0.y) + (xb0.z + xb0.w))) \
                 + (((xa1.x + xa1.y) + (xa1.z + xa1.w)) + ((xb1.x + xb1.y) + (xb1.z + xb1.w))) \
                 + (((xa2.x + xa2.y) + (xa2.z + xa2.w)) + ((xb2.x + xb2.y) + (xb2.z + xb2.w))) \
                 + (((xa3.x + xa3.y) + (xa3.z + xa3.w)) + ((xb3.x + xb3.y) + (xb3.z + xb3.w))); \
        float qx = q4_word_dot(wv.x, xa0, xb0) + q4_word_dot(wv.y, xa1, xb1) \
                 + q4_word_dot(wv.z, xa2, xb2) + q4_word_dot(wv.w, xa3, xb3); \
        (acc_v) = fma(sb.x, qx, fma(sb.y, sx, (acc_v))); \
    } while (0)

    for (uint burst = 0u; burst < num_bursts; ++burst) {
        uint u4_idx = burst * 32u + lane;
        uint grp = u4_idx >> 1;
        uint4 wv = w_row[u4_idx];
        float2 sb = float2(sb_row[grp]);
        uint x4_off = u4_idx << 3;

        B8_TOK(0u, a0);
        if (B > 1u) B8_TOK(1u, a1);
        if (B > 2u) B8_TOK(2u, a2);
        if (B > 3u) B8_TOK(3u, a3);
        if (B > 4u) B8_TOK(4u, a4);
        if (B > 5u) B8_TOK(5u, a5);
        if (B > 6u) B8_TOK(6u, a6);
        if (B > 7u) B8_TOK(7u, a7);
    }
    #undef B8_TOK

    #define B8_STORE(bi, acc_v) do { \
        float _v = simd_sum((acc_v)); \
        if (lane == 0u) { \
            if (params.hc_scatter != 0u) { \
                device const float* _iw = inject_w + (ulong)(bi) * 4ul; \
                device float* _hr = y + (ulong)(bi) * 8192ul; \
                _hr[0u * 2048u + row] += _iw[0] * _v; \
                _hr[1u * 2048u + row] += _iw[1] * _v; \
                _hr[2u * 2048u + row] += _iw[2] * _v; \
                _hr[3u * 2048u + row] += _iw[3] * _v; \
            } else { \
                y[(ulong)(bi) * (ulong)params.y_stride + (ulong)row] = _v; \
            } \
        } \
    } while (0)

    B8_STORE(0u, a0);
    if (B > 1u) B8_STORE(1u, a1);
    if (B > 2u) B8_STORE(2u, a2);
    if (B > 3u) B8_STORE(3u, a3);
    if (B > 4u) B8_STORE(4u, a4);
    if (B > 5u) B8_STORE(5u, a5);
    if (B > 6u) B8_STORE(6u, a6);
    if (B > 7u) B8_STORE(7u, a7);
    #undef B8_STORE
}

// F4a1. 3 <= B <= 8 Pure-FP32 High-Occupancy SGMM (BM=8, BN=32, BK=32 -> 5.625 KiB SRAM, ZERO Split-K!)
//       All 128 threads load Bs[32][32] (1 u32/thread, zero idle lanes!), 4 MMAs per barrier,
//       direct register epilogue (no Cs SRAM or reduction barrier!).
//       Grid: (ceil(out_rows / 32), 1, 1), threadsPerThreadgroup = 128.
kernel void q4_batch_gemm_q4_sgmm_m8_n32_bk32(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],              // [B, y_stride] OR [B, 8192] when hc_scatter==1
    device const float* inject_w [[buffer(4)]], // [B, 4] (used when hc_scatter==1)
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid * 32u;
    if (row_base >= params.out_rows) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sid * 8u;

    threadgroup float As[8][36];  // 1.125 KiB
    threadgroup float Bs[32][36]; // 4.500 KiB -> 5.625 KiB total!

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 3;
    uint a_col = (tid & 7u) << 2;
    bool a_ok = (tid < 64u) && (am < params.batch_size);
    device const float* x_row = x + (ulong)(a_ok ? am : 0u) * (ulong)params.in_cols;

    uint wn = tid >> 2;
    uint wk = tid & 3u;
    uint bk = wk << 3;
    uint gr = min(row_base + wn, params.out_rows - 1u);
    uint u32_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    device const uint* w_ptr = weights_u32 + (ulong)gr * (ulong)u32_per_row + (ulong)wk;
    device const bfloat2* sb_ptr = sb2 + (ulong)gr * (ulong)num_groups;

    for (uint k_base = 0u; k_base < params.in_cols; k_base += 32u) {
        if (tid < 64u) {
            if (a_ok) {
                *(threadgroup float4*)(&As[am][a_col]) = *(device const float4*)(x_row + k_base + a_col);
            } else {
                *(threadgroup float4*)(&As[am][a_col]) = float4(0.0f);
            }
        }

        uint p0 = *w_ptr; w_ptr += 4u;
        float2 sb0 = float2(sb_ptr[k_base >> 6]);
        float s = sb0.x, bi = sb0.y;
        *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
        *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, b0;
            simdgroup_load(a0, &As[0][ks], 36, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);
    if (r_lane < params.batch_size) {
        uint gn = row_base + sg_n + c_lane;
        float v0 = acc.thread_elements()[0];
        float v1 = acc.thread_elements()[1];
        if (params.hc_scatter != 0u) {
            device const float* iw = inject_w + (ulong)r_lane * 4ul;
            device float* h_row = y + (ulong)r_lane * 8192ul;
            if (gn < params.out_rows) {
                h_row[0u * 2048u + gn] += iw[0] * v0;
                h_row[1u * 2048u + gn] += iw[1] * v0;
                h_row[2u * 2048u + gn] += iw[2] * v0;
                h_row[3u * 2048u + gn] += iw[3] * v0;
            }
            if (gn + 1u < params.out_rows) {
                h_row[0u * 2048u + gn + 1u] += iw[0] * v1;
                h_row[1u * 2048u + gn + 1u] += iw[1] * v1;
                h_row[2u * 2048u + gn + 1u] += iw[2] * v1;
                h_row[3u * 2048u + gn + 1u] += iw[3] * v1;
            }
        } else {
            ulong yb = (ulong)r_lane * (ulong)params.y_stride;
            if (gn < params.out_rows) y[yb + gn] = v0;
            if (gn + 1u < params.out_rows) y[yb + gn + 1u] = v1;
        }
    }
}

// F4a. B <= 8 Split-K=4 FP32 SGMM (BM=8, BN=8, BK=16, 6.0 KiB SRAM <= 7.5 KiB!)
//      Grid: (ceil(out_rows / 8), ceil(B / 8), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_gemm_q4_sgmm_m8_n8_sk4(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],              // [B, y_stride] OR [B, 8192] when hc_scatter==1
    device const float* inject_w [[buffer(4)]], // [B, 4] (used when hc_scatter==1)
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 8u;
    uint b_base = tgid.y * 8u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint lane = tid & 31u;

    threadgroup float As[4][8][20];
    threadgroup float Bs[4][8][20];
    threadgroup float Cs[4][8][8];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = lane >> 2;
    uint a_col = (lane & 3u) << 2;
    uint wn = lane >> 1;
    uint wk = lane & 1u;
    uint bk = wk << 3;
    uint gr = min(row_base + (wn & 7u), params.out_rows - 1u);
    uint n_tok = min(8u, params.batch_size - b_base);

    uint u32_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    uint k_per_sg = params.in_cols >> 2;
    uint k_start = sid * k_per_sg;
    uint k_end = k_start + k_per_sg;

    for (uint k_base = k_start; k_base < k_end; k_base += 16u) {
        if (am < n_tok) {
            *(threadgroup float4*)(&As[sid][am][a_col]) = *(device const float4*)(x + (ulong)(b_base + am) * (ulong)params.in_cols + (ulong)(k_base + a_col));
        } else {
            *(threadgroup float4*)(&As[sid][am][a_col]) = float4(0.0f);
        }
        if (lane < 16u) {
            uint p0 = weights_u32[(ulong)gr * (ulong)u32_per_row + (ulong)(k_base >> 3) + (ulong)wk];
            float2 sb = float2(sb2[(ulong)gr * (ulong)num_groups + (ulong)(k_base >> 6)]);
            float s = sb.x, bi = sb.y;
            *(threadgroup float4*)(&Bs[sid][wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
            *(threadgroup float4*)(&Bs[sid][wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, b0;
            simdgroup_load(a0, &As[sid][0][ks], 20, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sid][0][ks], 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a0, b0, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &Cs[sid][0][0], 8, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint lm = tid >> 3;
        uint ln = tid & 7u;
        uint gm = b_base + lm;
        uint gn = row_base + ln;
        if (gm < params.batch_size && gn < params.out_rows) {
            float v = (Cs[0][lm][ln] + Cs[1][lm][ln]) + (Cs[2][lm][ln] + Cs[3][lm][ln]);
            if (params.hc_scatter != 0u) {
                device const float* iw = inject_w + (ulong)gm * 4ul;
                device float* h_row = y + (ulong)gm * 8192ul;
                h_row[0u * 2048u + gn] += iw[0] * v;
                h_row[1u * 2048u + gn] += iw[1] * v;
                h_row[2u * 2048u + gn] += iw[2] * v;
                h_row[3u * 2048u + gn] += iw[3] * v;
            } else {
                y[(ulong)gm * (ulong)params.y_stride + (ulong)gn] = v;
            }
        }
    }
}

// F4b. 9 <= B < 256 SGMM (BM=32, BN=32, BK=32 -> 5.0 KiB SRAM, 64 row tiles for 2048 = Rule #1 & #2!)
//      Grid: (ceil(out_rows / 32), ceil(B / 32), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_gemm_q4_sgmm_n32(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const float* inject_w [[buffer(4)]],
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 32u;
    uint b_base = tgid.y * 32u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 16u;

    threadgroup float As[32][20]; // 2.5 KiB
    threadgroup float Bs[32][20]; // 2.5 KiB (total 5.0 KiB <= 7.5 KiB!)

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;
    uint wk = tid & 1u;
    uint bk = wk << 3;
    uint gr = min(row_base + (wn & 31u), params.out_rows - 1u);
    uint u32_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    bool a_ok = (b_base + am < params.batch_size);
    device const float* x_row = x + (ulong)(a_ok ? (b_base + am) : 0u) * (ulong)params.in_cols;
    device const uint* w_ptr = weights_u32 + (ulong)gr * (ulong)u32_per_row + (ulong)wk;
    device const bfloat2* sb_ptr = sb2 + (ulong)gr * (ulong)num_groups;

    for (uint k_base = 0u; k_base < params.in_cols; k_base += 16u) {
        if (a_ok) {
            *(threadgroup float4*)(&As[am][a_col]) = *(device const float4*)(x_row + k_base + a_col);
        } else {
            *(threadgroup float4*)(&As[am][a_col]) = float4(0.0f);
        }

        if (tid < 64u) {
            uint p0 = *w_ptr; w_ptr += 2u;
            float2 sb0 = float2(sb_ptr[k_base >> 6]);
            float s = sb0.x, bi = sb0.y;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(a1, &As[sg_m + 8u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n + 0u][ks], 20, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8u][ks], 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    #define ST_N32(acc_m, rm_o, rn_o) do { \
        uint _gm = b_base + sg_m + (rm_o) + r_lane; \
        uint _gn = row_base + sg_n + (rn_o) + c_lane; \
        if (_gm < params.batch_size) { \
            float _v0 = (acc_m).thread_elements()[0], _v1 = (acc_m).thread_elements()[1]; \
            if (params.hc_scatter != 0u) { \
                device const float* _iw = inject_w + (ulong)_gm * 4ul; \
                device float* _hr = y + (ulong)_gm * 8192ul; \
                if (_gn < params.out_rows) { \
                    _hr[0u*2048u+_gn] += _iw[0]*_v0; _hr[1u*2048u+_gn] += _iw[1]*_v0; \
                    _hr[2u*2048u+_gn] += _iw[2]*_v0; _hr[3u*2048u+_gn] += _iw[3]*_v0; \
                } \
                if (_gn + 1u < params.out_rows) { \
                    _hr[0u*2048u+_gn+1u] += _iw[0]*_v1; _hr[1u*2048u+_gn+1u] += _iw[1]*_v1; \
                    _hr[2u*2048u+_gn+1u] += _iw[2]*_v1; _hr[3u*2048u+_gn+1u] += _iw[3]*_v1; \
                } \
            } else { \
                ulong _yb = (ulong)_gm * (ulong)params.y_stride; \
                if (_gn < params.out_rows) y[_yb + _gn] = _v0; \
                if (_gn + 1u < params.out_rows) y[_yb + _gn + 1u] = _v1; \
            } \
        } \
    } while (0)
    ST_N32(acc00, 0u, 0u); ST_N32(acc01, 0u, 8u);
    ST_N32(acc10, 8u, 0u); ST_N32(acc11, 8u, 8u);
    #undef ST_N32
}

// F4c. B >= 256 SGMM (BM=32, BN=64, BK=32 -> EXACTLY 7.5 KiB SRAM = Rule #1 & #2!)
//      Grid: (ceil(out_rows / 64), ceil(B / 32), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_gemm_q4_sgmm_n64(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const float* inject_w [[buffer(4)]],
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 64u;
    uint b_base = tgid.y * 32u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 16u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[32][20]; // 2.5 KiB
    threadgroup float Bs[64][20]; // 5.0 KiB -> 7.5 KiB total!

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am = tid >> 2;
    uint a_col = (tid & 3u) << 2;
    uint wn = tid >> 1;
    uint wk = tid & 1u;
    uint bk = wk << 3;
    uint gr = min(row_base + wn, params.out_rows - 1u);
    uint u32_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    bool a_ok = (b_base + am < params.batch_size);
    device const float* x_row = x + (ulong)(a_ok ? (b_base + am) : 0u) * (ulong)params.in_cols;
    device const uint* w_ptr = weights_u32 + (ulong)gr * (ulong)u32_per_row + (ulong)wk;
    device const bfloat2* sb_ptr = sb2 + (ulong)gr * (ulong)num_groups;

    for (uint k_base = 0u; k_base < params.in_cols; k_base += 16u) {
        if (a_ok) {
            *(threadgroup float4*)(&As[am][a_col]) = *(device const float4*)(x_row + k_base + a_col);
        } else {
            *(threadgroup float4*)(&As[am][a_col]) = float4(0.0f);
        }

        uint k_g = k_base >> 6;
        uint p0 = *w_ptr; w_ptr += 2u;
        float2 sb0 = float2(sb_ptr[k_g]);
        float s = sb0.x, bi = sb0.y;
        *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
        *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_m + 0u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(a1, &As[sg_m + 8u][ks], 20, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sg_n +  0u][ks], 20, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n +  8u][ks], 20, ulong2(0, 0), true);
            simdgroup_load(b2, &Bs[sg_n + 16u][ks], 20, ulong2(0, 0), true);
            simdgroup_load(b3, &Bs[sg_n + 24u][ks], 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    #define ST_N64(acc_m, rm_o, rn_o) do { \
        uint _gm = b_base + sg_m + (rm_o) + r_lane; \
        uint _gn = row_base + sg_n + (rn_o) + c_lane; \
        if (_gm < params.batch_size) { \
            float _v0 = (acc_m).thread_elements()[0], _v1 = (acc_m).thread_elements()[1]; \
            if (params.hc_scatter != 0u) { \
                device const float* _iw = inject_w + (ulong)_gm * 4ul; \
                device float* _hr = y + (ulong)_gm * 8192ul; \
                if (_gn < params.out_rows) { \
                    _hr[0u*2048u+_gn] += _iw[0]*_v0; _hr[1u*2048u+_gn] += _iw[1]*_v0; \
                    _hr[2u*2048u+_gn] += _iw[2]*_v0; _hr[3u*2048u+_gn] += _iw[3]*_v0; \
                } \
                if (_gn + 1u < params.out_rows) { \
                    _hr[0u*2048u+_gn+1u] += _iw[0]*_v1; _hr[1u*2048u+_gn+1u] += _iw[1]*_v1; \
                    _hr[2u*2048u+_gn+1u] += _iw[2]*_v1; _hr[3u*2048u+_gn+1u] += _iw[3]*_v1; \
                } \
            } else { \
                ulong _yb = (ulong)_gm * (ulong)params.y_stride; \
                if (_gn < params.out_rows) y[_yb + _gn] = _v0; \
                if (_gn + 1u < params.out_rows) y[_yb + _gn + 1u] = _v1; \
            } \
        } \
    } while (0)
    ST_N64(acc00, 0u,  0u); ST_N64(acc01, 0u,  8u); ST_N64(acc02, 0u, 16u); ST_N64(acc03, 0u, 24u);
    ST_N64(acc10, 8u,  0u); ST_N64(acc11, 8u,  8u); ST_N64(acc12, 8u, 16u); ST_N64(acc13, 8u, 24u);
    #undef ST_N64
}

// F4d. High-Arithmetic-Intensity Pure-FP32 Prefill SGMM (BM=64, BN=64, BK=16 -> 10.0 KiB SRAM, 3 TGs/core!)
//      2x fewer 4-bit weight dequants & TG barriers vs n64, 4x fewer sb2 loads (hoisted per 64-elem group),
//      4x4 = 16 simdgroup_float8x8 accumulators/SG (32 regs, zero spills!).
//      Grid: (ceil(out_rows / 64), ceil(B / 64), 1), threadsPerThreadgroup = 128.
kernel void q4_batch_gemm_q4_sgmm_m64_n64(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat2* sb2 [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const float* inject_w [[buffer(4)]],
    constant Q4BatchGemmParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_base = tgid.x * 64u;
    uint b_base = tgid.y * 64u;
    if (row_base >= params.out_rows || b_base >= params.batch_size) return;

    uint sid = tid >> 5;
    uint sg_m = (sid >> 1) * 32u;
    uint sg_n = (sid & 1u) * 32u;

    threadgroup float As[64][20]; // 5.0 KiB
    threadgroup float Bs[64][20]; // 5.0 KiB -> 10.0 KiB total (3 TGs/core = 12 SGs/core on M4 Max!)

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint am0 = tid >> 2;          // 0..31
    uint a_col = (tid & 3u) << 2; // 0, 4, 8, 12
    uint wn = tid >> 1;           // 0..63
    uint wk = tid & 1u;           // 0..1
    uint bk = wk << 3;            // 0, 8
    uint gr = min(row_base + wn, params.out_rows - 1u);
    uint u32_per_row = params.in_cols >> 3;
    uint num_groups = params.in_cols >> 6;
    bool a_ok0 = (b_base + am0 < params.batch_size);
    bool a_ok1 = (b_base + am0 + 32u < params.batch_size);
    device const float* x_row0 = x + (ulong)(a_ok0 ? (b_base + am0) : 0u) * (ulong)params.in_cols;
    device const float* x_row1 = x + (ulong)(a_ok1 ? (b_base + am0 + 32u) : 0u) * (ulong)params.in_cols;
    device const uint* w_ptr = weights_u32 + (ulong)gr * (ulong)u32_per_row + (ulong)wk;
    device const bfloat2* sb_ptr = sb2 + (ulong)gr * (ulong)num_groups;

    for (uint k_grp = 0u; k_grp < num_groups; ++k_grp) {
        float2 sb0 = float2(sb_ptr[k_grp]);
        float s = sb0.x, bi = sb0.y;
        uint k_grp_base = k_grp << 6;

        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            uint k_base = k_grp_base + k_sub;
            *(threadgroup float4*)(&As[am0][a_col])       = a_ok0 ? *(device const float4*)(x_row0 + k_base + a_col) : float4(0.0f);
            *(threadgroup float4*)(&As[am0 + 32u][a_col]) = a_ok1 ? *(device const float4*)(x_row1 + k_base + a_col) : float4(0.0f);

            uint p0 = *w_ptr; w_ptr += 2u;
            *(threadgroup float4*)(&Bs[wn][bk + 0u]) = fma(float4(float((p0>>0)&15u), float((p0>>4)&15u), float((p0>>8)&15u), float((p0>>12)&15u)), s, bi);
            *(threadgroup float4*)(&Bs[wn][bk + 4u]) = fma(float4(float((p0>>16)&15u), float((p0>>20)&15u), float((p0>>24)&15u), float((p0>>28)&15u)), s, bi);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;
                simdgroup_load(a0, &As[sg_m +  0u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(a1, &As[sg_m +  8u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(a2, &As[sg_m + 16u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(a3, &As[sg_m + 24u][ks], 20, ulong2(0, 0), false);
                simdgroup_load(b0, &Bs[sg_n +  0u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b1, &Bs[sg_n +  8u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b2, &Bs[sg_n + 16u][ks], 20, ulong2(0, 0), true);
                simdgroup_load(b3, &Bs[sg_n + 24u][ks], 20, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
                simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
                simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
                simdgroup_multiply_accumulate(acc22, a2, b2, acc22);
                simdgroup_multiply_accumulate(acc23, a2, b3, acc23);
                simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
                simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
                simdgroup_multiply_accumulate(acc32, a3, b2, acc32);
                simdgroup_multiply_accumulate(acc33, a3, b3, acc33);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint lane = tid & 31u;
    uint r_lane = ((lane >> 1) & 3u) | ((lane >> 2) & 4u);
    uint c_lane = ((lane & 1u) << 1) | ((lane >> 1) & 4u);

    #define ST_M64_HC(am, rn_o) do { \
        uint _gn = row_base + sg_n + (rn_o) + c_lane; \
        float _v0 = (am).thread_elements()[0], _v1 = (am).thread_elements()[1]; \
        if (_gn < params.out_rows) { \
            _hr[0u*2048u+_gn] += _w0*_v0; _hr[1u*2048u+_gn] += _w1*_v0; \
            _hr[2u*2048u+_gn] += _w2*_v0; _hr[3u*2048u+_gn] += _w3*_v0; \
        } \
        if (_gn + 1u < params.out_rows) { \
            _hr[0u*2048u+_gn+1u] += _w0*_v1; _hr[1u*2048u+_gn+1u] += _w1*_v1; \
            _hr[2u*2048u+_gn+1u] += _w2*_v1; _hr[3u*2048u+_gn+1u] += _w3*_v1; \
        } \
    } while (0)
    #define ST_M64_Y(am, rn_o) do { \
        uint _gn = row_base + sg_n + (rn_o) + c_lane; \
        float _v0 = (am).thread_elements()[0], _v1 = (am).thread_elements()[1]; \
        if (_gn < params.out_rows) y[_yb + _gn] = _v0; \
        if (_gn + 1u < params.out_rows) y[_yb + _gn + 1u] = _v1; \
    } while (0)
    #define ST_M64_ROW(rm_o, a_0, a_1, a_2, a_3) do { \
        uint _gm = b_base + sg_m + (rm_o) + r_lane; \
        if (_gm < params.batch_size) { \
            if (params.hc_scatter != 0u) { \
                device const float* _iw = inject_w + (ulong)_gm * 4ul; \
                float _w0 = _iw[0], _w1 = _iw[1], _w2 = _iw[2], _w3 = _iw[3]; \
                device float* _hr = y + (ulong)_gm * 8192ul; \
                ST_M64_HC(a_0, 0u); ST_M64_HC(a_1, 8u); ST_M64_HC(a_2, 16u); ST_M64_HC(a_3, 24u); \
            } else { \
                ulong _yb = (ulong)_gm * (ulong)params.y_stride; \
                ST_M64_Y(a_0, 0u); ST_M64_Y(a_1, 8u); ST_M64_Y(a_2, 16u); ST_M64_Y(a_3, 24u); \
            } \
        } \
    } while (0)
    ST_M64_ROW( 0u, acc00, acc01, acc02, acc03);
    ST_M64_ROW( 8u, acc10, acc11, acc12, acc13);
    ST_M64_ROW(16u, acc20, acc21, acc22, acc23);
    ST_M64_ROW(24u, acc30, acc31, acc32, acc33);
    #undef ST_M64_ROW
    #undef ST_M64_Y
    #undef ST_M64_HC
}

// F5. Batched Gather Final Token Hidden States for lm_head (only logit_indices!)
//     Grid: (num_logit_tokens, 1, 1), threadsPerThreadgroup = 256.
kernel void q4_batch_gather_rows(
    device const float* src [[buffer(0)]],        // [B, 2048]
    device const uint* indices [[buffer(1)]],     // [num_logit_tokens]
    device float* dst [[buffer(2)]],              // [num_logit_tokens, 2048]
    uint li [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint src_b = indices[li];
    device const float4* s4 = (device const float4*)(src + (ulong)src_b * 2048ul);
    device float4* d4 = (device float4*)(dst + (ulong)li * 2048ul);
    d4[tid]        = s4[tid];
    d4[tid + 256u] = s4[tid + 256u];
}

// F6. 2-Stage Parallel Greedy Argmax over Vocab (248,320 logits, C=1 and batched!)
//     Stage 1: Grid = (32, num_logit_tokens, 1), threadsPerThreadgroup = 256.
kernel void q4_argmax_stage1(
    device const float* logits [[buffer(0)]],      // [N, vocab_size]
    device float* partial_val [[buffer(1)]],       // [N, 32]
    device uint* partial_idx [[buffer(2)]],        // [N, 32]
    constant uint& vocab_size [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tgid.y;
    device const float* row = logits + (ulong)b * (ulong)vocab_size;
    uint stride = 32u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tgid.x * 256u + tid; i < vocab_size; i += stride) {
        float v = row[i];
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
    if (lane == 0u) { sg_val[sid] = s_max; sg_idx[sid] = s_idx; }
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
        partial_val[(ulong)b * 32ul + (ulong)tgid.x] = bv;
        partial_idx[(ulong)b * 32ul + (ulong)tgid.x] = bi;
    }
}

//     Stage 2: Grid = (num_logit_tokens, 1, 1), threadsPerThreadgroup = 32.
kernel void q4_argmax_stage2(
    device const float* partial_val [[buffer(0)]], // [N, 32]
    device const uint* partial_idx [[buffer(1)]],  // [N, 32]
    device uint* out_token_ids [[buffer(2)]],      // [N]
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    float v = partial_val[(ulong)b * 32ul + (ulong)lane];
    uint idx = partial_idx[(ulong)b * 32ul + (ulong)lane];
    float g_max = simd_max(v);
    uint cand = (v == g_max) ? idx : 0xFFFFFFFFu;
    uint winner = simd_min(cand);
    if (lane == 0u) {
        out_token_ids[b] = winner;
    }
}

// F7. Trace Copy (copies 2048 floats from src to trace[slot])
kernel void q4_copy_trace(
    device const float* src [[buffer(0)]],
    device float* trace_dst [[buffer(1)]],
    constant uint& slot [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const float4* s4 = (device const float4*)src;
    device float4* d4 = (device float4*)(trace_dst + (ulong)slot * 2048ul);
    d4[tid]        = s4[tid];
    d4[tid + 256u] = s4[tid + 256u];
}

// F8. Fast Buffer Zero / Copy Helpers for Recurrent State Reset & Snapshot Save/Restore!
kernel void q4_zero_f32_buf(
    device float4* dst [[buffer(0)]],
    constant ulong& count_f4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if ((ulong)gid < count_f4) {
        dst[gid] = float4(0.0f);
    }
}

kernel void q4_copy_f32_buf(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant ulong& count_f4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((ulong)gid < count_f4) {
        dst[gid] = src[gid];
    }
}
