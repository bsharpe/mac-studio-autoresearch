#include <metal_stdlib>
using namespace metal;

// 1. Basic correctness kernel verifying Metal 4 argument-table buffer binding & dispatch.
kernel void vec_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        out[gid] = a[gid] + b[gid];
    }
}

// 2. Unified memory read-bandwidth roofline probe (float4 coalesced streaming reads).
// Each thread strides over the input buffer and writes a single float4 partial sum per threadgroup.
struct BandwidthParams {
    uint num_vec4;
    uint iters_per_thread;
};

kernel void bw_read_f32x4(
    device const float4* src [[buffer(0)]],
    device float4* partial_out [[buffer(1)]],
    constant BandwidthParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    uint n = params.num_vec4;
    uint stride = grid_size * 2;
    uint idx = gid;
    for (uint i = 0; i < params.iters_per_thread; ++i) {
        if (idx < n) {
            acc0 += src[idx];
        }
        uint idx2 = idx + grid_size;
        if (idx2 < n) {
            acc1 += src[idx2];
        }
        idx += stride;
    }
    float4 sum = acc0 + acc1;
    // Simdgroup reduce then single write per simdgroup (keeps write traffic negligible).
    sum = simd_sum(sum);
    if (tid == 0) {
        partial_out[tgid] = sum;
    }
}

// 3. Prototype MLX affine 4-bit (group_size=64) dequantize + dot product kernel.
// Matches MLX weight layout: 8x 4-bit unsigned nibbles packed LSB-first into uint32_t,
// with bfloat scales & biases per group of 64 weights: w = scale * nibble + bias.
struct Dequant4DotParams {
    uint out_rows;
    uint in_cols; // multiple of 64
};

kernel void dequant_affine4_gemv_bf16(
    device const uint* weights_u32 [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant Dequant4DotParams& params [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= params.out_rows) {
        return;
    }
    uint num_groups = params.in_cols >> 6; // / 64
    uint row_u32_base = row * (params.in_cols >> 3); // / 8
    uint row_grp_base = row * num_groups;

    float acc = 0.0f;
    // Each thread handles strided u32 words (8 nibbles = 8 weights per word).
    uint words_per_row = params.in_cols >> 3;
    for (uint w_idx = tid; w_idx < words_per_row; w_idx += tg_size) {
        uint grp = w_idx >> 3; // 8 words per group of 64
        float s = float(scales[row_grp_base + grp]);
        float b = float(biases[row_grp_base + grp]);
        uint packed = weights_u32[row_u32_base + w_idx];
        uint col_base = w_idx << 3;

        float4 x0 = float4(x[col_base + 0], x[col_base + 1], x[col_base + 2], x[col_base + 3]);
        float4 x1 = float4(x[col_base + 4], x[col_base + 5], x[col_base + 6], x[col_base + 7]);

        float4 q0 = float4(
            float((packed >>  0) & 0xFu),
            float((packed >>  4) & 0xFu),
            float((packed >>  8) & 0xFu),
            float((packed >> 12) & 0xFu));
        float4 q1 = float4(
            float((packed >> 16) & 0xFu),
            float((packed >> 20) & 0xFu),
            float((packed >> 24) & 0xFu),
            float((packed >> 28) & 0xFu));

        acc += dot(fma(q0, s, b), x0) + dot(fma(q1, s, b), x1);
    }

    acc = simd_sum(acc);
    threadgroup float shared_sums[32];
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5;
    if (simd_lane == 0) {
        shared_sums[simd_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint num_simds = (tg_size + 31u) >> 5;
        float total = 0.0f;
        for (uint i = 0; i < num_simds; ++i) {
            total += shared_sums[i];
        }
        y[row] = total;
    }
}
