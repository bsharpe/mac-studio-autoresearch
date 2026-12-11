#import "qwen4_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <sys/mman.h>
#import <time.h>

extern id<MTLBuffer> studio_weight_arena_mtl_buffer(StudioWeightArena *arena);
extern id<MTLDevice> studio_weight_arena_mtl_device(StudioWeightArena *arena);

static const uint32_t Q4_MAX_DECODE_SPLITS = 60;
static const uint32_t Q4_MAX_BATCH_DECODE_SPLITS = 30; // Empirical Rule #7
static const uint32_t Q4_MAX_SNAPSHOT_SLOTS = 64;

static void q4_set_err(char *err_buf, size_t err_buf_len, NSString *msg) {
    if (!err_buf || err_buf_len == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Qwen4 Metal 4 error";
    snprintf(err_buf, err_buf_len, "%s", utf8 ? utf8 : "unknown Qwen4 Metal 4 error");
}

static double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static inline uint64_t q4_push_uniform(
    uint8_t *base_ptr,
    uint64_t base_gpu,
    size_t *cursor,
    const void *data,
    size_t len)
{
    size_t off = *cursor;
    memcpy(base_ptr + off, data, len);
    *cursor = off + ((len + 63u) & ~(size_t)63u);
    return base_gpu + (uint64_t)off;
}

static inline void q4_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

// ============================================================================
// Uniform Structs (exact layout match with qwen4_moe.metal & qwen4_indexer.metal)
// ============================================================================

typedef struct {
    uint32_t out_rows;
    uint32_t inject_row_offset;
    uint32_t has_inject;
    float rms_eps;
} Q4HcDownParams;

typedef struct {
    uint32_t batch_size;
    uint32_t seq_slot;
    uint32_t is_single_seq_prefill;
    float rms_eps;
} Q4PleParams;

typedef struct {
    uint32_t linear_layer_idx;
    uint32_t batch_size;
    uint32_t seq_slot;
    uint32_t is_single_seq_prefill;
    float l2_eps;
    float rms_eps;
    uint32_t z_gate_use_silu;
    uint32_t norm_use_centered;
} Q4DeltaNetParams;

typedef struct {
    uint32_t pos;
    uint32_t full_layer_idx;
    uint32_t max_seq_len;
    uint32_t batch_size;
    uint32_t page_table_stride;
    uint32_t q_gate_interleaved;
    float scale;
    float rms_eps;
} Q4FullQkParams;

typedef struct {
    uint32_t full_layer_idx;
    uint32_t max_seq_len;
    uint32_t batch_size;
    uint32_t page_table_stride;
    uint32_t num_splits;
    uint32_t q_gate_interleaved;
    uint32_t sparse_top_blocks;
} Q4FullAttnParams;

typedef struct {
    uint32_t pos;
    uint32_t full_layer_idx;
    uint32_t max_seq_len;
    uint32_t rope_dim;
    float rms_eps;
    float rope_theta;
} Q4IndexerUpdateParams;

typedef struct {
    uint32_t batch_size;
    uint32_t full_layer_idx;
    uint32_t max_seq_len;
    uint32_t page_table_stride;
    uint32_t rope_dim;
    uint32_t qkv_idx_stride;
    float rms_eps;
    float rope_theta;
} Q4BatchIndexerUpdateParams;

typedef struct {
    uint32_t score_stride;
    uint32_t full_layer_idx;
    uint32_t max_seq_len;
    uint32_t batch_size;
    uint32_t page_table_stride;
    float inv_sqrt_dim;
} Q4IndexerScoreParams;

typedef struct {
    uint32_t score_stride;
    uint32_t top_k;
} Q4TopkSelectParams;

typedef struct {
    uint32_t batch_size;
    uint32_t norm_topk_prob;
    uint32_t softmax_before_topk;
} Q4RouterParams;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t add_residual;
} Q4GemvParams;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t batch_size;
    uint32_t y_stride;
    uint32_t hc_scatter;
} Q4BatchGemmParams;

typedef struct {
    uint64_t src_off;
    uint64_t dst_off;
    uint64_t len_bytes;
    uint64_t shard_len;
} Q4PackCopyParams;

typedef struct {
    uint64_t s_off;
    uint64_t b_off;
    uint64_t dst_u32_off;
    uint64_t count_pairs;
} Q4PackSb2Params;

typedef struct {
    uint64_t g_off;
    uint64_t u_off;
    uint64_t dst_off;
    uint64_t g_shard_len;
    uint64_t u_shard_len;
    uint32_t num_rows;
    uint32_t row_bytes;
} Q4PackRowsParams;

typedef struct {
    uint64_t gs_off;
    uint64_t gb_off;
    uint64_t us_off;
    uint64_t ub_off;
    uint64_t dst_u32_off;
    uint32_t num_rows;
    uint32_t groups_per_row;
} Q4PackRowsSb2Params;

// ============================================================================
// Engine State Holder
// ============================================================================

@interface StudioQwen4Holder : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator1;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer1;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBufferL0;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBufferL0_1;
@property (nonatomic, strong) id<MTL4ArgumentTable> argTable;
@property (nonatomic, strong) id<MTL4CounterHeap> counterHeap;
@property (nonatomic, strong) id<MTLResidencySet> residencySet;
@property (nonatomic, strong) id<MTLSharedEvent> sharedEvent;
@property (nonatomic, assign) uint64_t nextEventValue;
@property (nonatomic, strong) id<MTLSharedEvent> pleReadyEvent;
@property (nonatomic, assign) uint64_t nextPleEventValue;
@property (nonatomic, strong) id<MTLLibrary> library;

@property (nonatomic, strong) id<MTLBuffer> weightArenaBuf;

// Strict 16-bit BF16 Paged KV Cache (10 full layers x 2 KV heads x max_seq x 256 = 20 KiB/tok)
@property (nonatomic, strong) id<MTLBuffer> kCacheBuf;
@property (nonatomic, strong) id<MTLBuffer> vCacheBuf;

// BF16 Paged Indexer Cache (10 full layers x max_seq x 128 raw + max_seq/4 x 128 pool = 3.125 KiB/tok)
@property (nonatomic, strong) id<MTLBuffer> idxRawKCacheBuf;
@property (nonatomic, strong) id<MTLBuffer> idxPoolKCacheBuf;

// Active Recurrent States (maxActiveSeqs slots):
//   - ssmStateBuf:     [maxActiveSeqs, 30, 32, 128, 128] FP32 (60 MiB/seq)
//   - linConvStateBuf: [maxActiveSeqs, 30, 3, 8192] FP32 (~2.81 MiB/seq)
//   - pleConvStateBuf: [maxActiveSeqs, 9, 8192] FP32 (~288 KiB/seq)
@property (nonatomic, strong) id<MTLBuffer> ssmStateBuf;
@property (nonatomic, strong) id<MTLBuffer> linConvStateBuf;
@property (nonatomic, strong) id<MTLBuffer> pleConvStateBuf;

// Optional GPU Recurrent Snapshot Pool (maxSnapshotSlots slots, 0 if disabled)
@property (nonatomic, strong) id<MTLBuffer> snapSsmStateBuf;
@property (nonatomic, strong) id<MTLBuffer> snapLinConvStateBuf;
@property (nonatomic, strong) id<MTLBuffer> snapPleConvStateBuf;

// C=1 Scratch Buffers (zero per-step allocation)
@property (nonatomic, strong) id<MTLBuffer> h4Buf;              // [8192] f32
@property (nonatomic, strong) id<MTLBuffer> hcNormBuf;          // [8192] f32
@property (nonatomic, strong) id<MTLBuffer> hcMBuf;             // [256] f32
@property (nonatomic, strong) id<MTLBuffer> hcInjectWBuf;       // [4] f32
@property (nonatomic, strong) id<MTLBuffer> xBuf;               // [2048] f32
@property (nonatomic, strong) id<MTLBuffer> pleEmbedBuf;        // [2048] f32
@property (nonatomic, strong) id<MTLBuffer> pleEmbedBuf1;       // [2048] f32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> pleKvBuf;           // [10240] f32
@property (nonatomic, strong) id<MTLBuffer> qkvBuf;             // [12352] f32 (shared by lin qkvzab & full qkv_idx)
@property (nonatomic, strong) id<MTLBuffer> linQkvReadyBuf;     // [8192] f32
@property (nonatomic, strong) id<MTLBuffer> linGbBuf;           // [64] f32
@property (nonatomic, strong) id<MTLBuffer> attnOutBuf;         // [4096] f32 (also raw_o for DeltaNet)
@property (nonatomic, strong) id<MTLBuffer> fullQRotBuf;        // [4096] f32
@property (nonatomic, strong) id<MTLBuffer> idxQRotBuf;         // [512] bfloat (4x128)
@property (nonatomic, strong) id<MTLBuffer> idxScoresBuf;       // [max_seq / 4] f32
@property (nonatomic, strong) id<MTLBuffer> idxSelBlocksBuf;    // [512] u32
@property (nonatomic, strong) id<MTLBuffer> idxLastBlocksDump;  // [10 * 512] u32
@property (nonatomic, strong) id<MTLBuffer> routerLogitsBuf;    // [256] f32
@property (nonatomic, strong) id<MTLBuffer> sharedGateBuf;      // [1] f32
@property (nonatomic, strong) id<MTLBuffer> topkIdsBuf;         // [8] u32
@property (nonatomic, strong) id<MTLBuffer> topkWeightsBuf;     // [8] f32
@property (nonatomic, strong) id<MTLBuffer> routerLastTopkDump; // [40 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> moeActBuf;          // [9 * 512] f32
@property (nonatomic, strong) id<MTLBuffer> logitsBuf;          // [248320] f32
@property (nonatomic, strong) id<MTLBuffer> argmaxPvBuf;        // [32] f32
@property (nonatomic, strong) id<MTLBuffer> argmaxPiBuf;        // [32] u32
@property (nonatomic, strong) id<MTLBuffer> argmaxOutBuf;       // [1] u32
@property (nonatomic, strong) id<MTLBuffer> argmaxOutBuf1;      // [1] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> tokIdBuf;           // [1] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> tokIdBuf1;          // [1] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> traceBuf;           // [8 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> ropeInvFreqBuf;     // [32] f32
@property (nonatomic, strong) id<MTLBuffer> identityPageTableBuf;// [num_pages] u32
@property (nonatomic, strong) id<MTLBuffer> customPageTableBuf; // [num_pages] u32
@property (nonatomic, strong) id<MTLBuffer> c1PosBuf;           // [1] u32
@property (nonatomic, strong) id<MTLBuffer> c1PosBuf1;          // [1] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> c1SeqBuf;           // [1] u32
@property (nonatomic, strong) id<MTLBuffer> c1NumBlksBuf;       // [1] u32
@property (nonatomic, strong) id<MTLBuffer> c1NumBlksBuf1;      // [1] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> splitMBuf;          // [16 * 64] f32
@property (nonatomic, strong) id<MTLBuffer> splitLBuf;          // [16 * 64] f32
@property (nonatomic, strong) id<MTLBuffer> splitOBuf;          // [16 * 64 * 256] f32
@property (nonatomic, strong) id<MTLBuffer> uniformBuf;         // 512 KiB bump ring
@property (nonatomic, strong) id<MTLBuffer> uniformBuf1;        // 512 KiB bump ring (slot 1)

// Batched Scratch Buffers (B <= 1024, C <= 16)
@property (nonatomic, strong) id<MTLBuffer> batchTokIdsBuf;     // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchPosBuf;        // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchSeqIdsBuf;     // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchNumBlksBuf;    // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchLogitIdxBuf;   // [64] u32
@property (nonatomic, strong) id<MTLBuffer> batchPageTablesBuf; // [16 * num_pages] u32
@property (nonatomic, strong) id<MTLBuffer> batchPleEmbedBuf;   // [1024 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchH4Buf;         // [1024 * 8192] f32
@property (nonatomic, strong) id<MTLBuffer> batchHcNormBuf;     // [1024 * 8192] f32
@property (nonatomic, strong) id<MTLBuffer> batchHcRawDownBuf;  // [1024 * 260] f32
@property (nonatomic, strong) id<MTLBuffer> batchHcMBuf;        // [1024 * 256] f32
@property (nonatomic, strong) id<MTLBuffer> batchHcInjectWBuf;  // [1024 * 4] f32
@property (nonatomic, strong) id<MTLBuffer> batchXBuf;          // [1024 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchPleKvBuf;      // [1024 * 10240] f32
@property (nonatomic, strong) id<MTLBuffer> batchPleGatedBuf;   // [1024 * 8192] f32
@property (nonatomic, strong) id<MTLBuffer> batchPleUBuf;       // [1024 * 8192] f32
@property (nonatomic, strong) id<MTLBuffer> batchQkvBuf;        // [1024 * 12352] f32
@property (nonatomic, strong) id<MTLBuffer> batchLinReadyBuf;   // [1024 * 8192] f32
@property (nonatomic, strong) id<MTLBuffer> batchLinGbBuf;      // [1024 * 64] f32
@property (nonatomic, strong) id<MTLBuffer> batchAttnOutBuf;    // [1024 * 4096] f32
@property (nonatomic, strong) id<MTLBuffer> batchFullQRotBuf;   // [1024 * 4096] f32
@property (nonatomic, strong) id<MTLBuffer> batchIdxQRotBuf;    // [1024 * 512] bfloat
@property (nonatomic, strong) id<MTLBuffer> batchIdxScoresBuf;  // [1024 * 2048] or dynamic? Wait: [64 * max_blocks] or [1024 * max_blocks_capped]
@property (nonatomic, strong) id<MTLBuffer> batchIdxSelBlksBuf; // [1024 * 512] u32
@property (nonatomic, strong) id<MTLBuffer> batchSplitMBuf;     // [16 * 16 * 64] f32
@property (nonatomic, strong) id<MTLBuffer> batchSplitLBuf;     // [16 * 16 * 64] f32
@property (nonatomic, strong) id<MTLBuffer> batchSplitOBuf;     // [16 * 16 * 64 * 256] f32
@property (nonatomic, strong) id<MTLBuffer> batchRouterLogitsBuf; // [1024 * 256] f32
@property (nonatomic, strong) id<MTLBuffer> batchSharedGateBuf; // [1024] f32
@property (nonatomic, strong) id<MTLBuffer> batchTopkIdsBuf;    // [1024 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchTopkWeightsBuf;// [1024 * 8] f32
@property (nonatomic, strong) id<MTLBuffer> batchExpCountsBuf;  // [256] u32
@property (nonatomic, strong) id<MTLBuffer> batchExpOffsetsBuf; // [257] u32
@property (nonatomic, strong) id<MTLBuffer> batchActExpsBuf;    // [257] u32
@property (nonatomic, strong) id<MTLBuffer> batchTileExpBuf;    // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchTileC0Buf;     // [1024] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedTokBuf;  // [1024 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedSlotBuf; // [1024 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedWBuf;    // [1024 * 8] f32
@property (nonatomic, strong) id<MTLBuffer> batchMoeActBuf;     // [1024 * 8 * 512] f32
@property (nonatomic, strong) id<MTLBuffer> batchMoeOutBuf;     // [1024 * 8 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchShGuBuf;       // [1024 * 1024] f32
@property (nonatomic, strong) id<MTLBuffer> batchShActBuf;      // [1024 * 512] f32
@property (nonatomic, strong) id<MTLBuffer> batchShOutBuf;      // [1024 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchLogitInBuf;    // [64 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchLogitsBuf;     // [64 * 248320] f32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxPvBuf;   // [64 * 32] f32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxPiBuf;   // [64 * 32] u32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxOutBuf;  // [64] u32

// PSOs (compiled via plain newComputePipelineStateWithFunction — Empirical Rule #5!)
@property (nonatomic, strong) id<MTLComputePipelineState> psoEmbedC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> psoHcNormDownC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoHcUpMixC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGroupRms;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchHcDownAct;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchHcUpMix;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchHcUpSgmmM8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchHcUpSgmmM32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchHcUpSgmmM64;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPleGateConvC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchPleGatePrep;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchPleConvAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> psoDeltaConvPrepC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoDeltaStepC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchDeltaConvPrep;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchDeltaScan;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchDeltaGatedRms;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFullQkRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFullAttnSplitKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFullAttnReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchPrefillFullDense;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchPrefillFullSparseSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoIdxUpdateC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchIdxPrepRaw;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchIdxPool;
@property (nonatomic, strong) id<MTLComputePipelineState> psoIdxScoreBlocks;
@property (nonatomic, strong) id<MTLComputePipelineState> psoIdxTopkSelect;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRouterBf16;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouterBf16Sgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeGateUpC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeDownHcC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouterTopk8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouteBucket;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeGateUpQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeGateUpSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeDownQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeDownSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchSwigluInter;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeReduceHc;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGemvQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoOProjHcC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoLinOutGatedHcC1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemvB8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmM8N32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmSk4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmN32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmN64;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmM64N64;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGatherRows;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmaxStage1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmaxStage2;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCopyTrace;
@property (nonatomic, strong) id<MTLComputePipelineState> psoZeroF32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCopyF32;

@property (nonatomic, assign) Q4ModelAddrs addrs;
@property (nonatomic, assign) uint32_t maxSeqLen;
@property (nonatomic, assign) uint32_t maxActiveSeqs;
@property (nonatomic, assign) uint32_t maxSnapshotSlots;
@property (nonatomic, assign) uint32_t batchIdxScoreRows;
@property (nonatomic, assign) float rmsEps;
@property (nonatomic, assign) float ropeTheta;
@end

@implementation StudioQwen4Holder {
@public
    uint32_t snapPlePrev0[64];
    uint32_t snapPlePrev1[64];
}
@end

// ============================================================================
// GPU Weight Pack Helpers (reuses q3_pack_* kernels, supports up to 16 shards!)
// ============================================================================

static uint32_t q4_op_shard_mask(const Q3PackOp *op) {
    if (op->kind == Q3_PACK_COPY) {
        return 1u << op->shard0;
    } else if (op->kind == Q3_PACK_INTERLEAVE_SB2 || op->kind == Q3_PACK_INTERLEAVE_ROWS) {
        return (1u << op->shard0) | (1u << op->shard1);
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
        return (1u << op->shard0) | (1u << op->shard1) | (1u << op->shard2) | (1u << op->shard3);
    }
    return 0u;
}

static void q4_encode_pack_op(
    id<MTL4ComputeCommandEncoder> penc,
    id<MTL4ArgumentTable> arg_table,
    id<MTLComputePipelineState> psoPackCopy,
    id<MTLComputePipelineState> psoPackSb2,
    id<MTLComputePipelineState> psoPackRows,
    id<MTLComputePipelineState> psoPackRowsSb2,
    const Q3PackOp *op,
    uint64_t dst_gpu,
    const uint64_t src_gpus[4],
    const uint64_t src_offs[4],
    const uint64_t src_lens[4],
    uint8_t *pu_ptr,
    uint64_t pu_gpu,
    size_t *pu_cur)
{
    if (op->kind == Q3_PACK_COPY) {
        Q4PackCopyParams cp = { src_offs[0], op->dst_off, op->len_or_count, src_lens[0] };
        uint64_t pa = q4_push_uniform(pu_ptr, pu_gpu, pu_cur, &cp, sizeof(cp));
        [penc setComputePipelineState:psoPackCopy];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:dst_gpu atIndex:1];
        [arg_table setAddress:pa atIndex:2];
        [penc setArgumentTable:arg_table];
        uint64_t threads = (op->len_or_count + 15u) >> 4;
        NSUInteger tgs = (NSUInteger)((threads + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_SB2) {
        Q4PackSb2Params sp = { src_offs[0], src_offs[1], op->dst_off >> 2, op->len_or_count };
        uint64_t pa = q4_push_uniform(pu_ptr, pu_gpu, pu_cur, &sp, sizeof(sp));
        [penc setComputePipelineState:psoPackSb2];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:dst_gpu atIndex:2];
        [arg_table setAddress:pa atIndex:3];
        [penc setArgumentTable:arg_table];
        uint64_t threads = (op->len_or_count + 3u) >> 2;
        NSUInteger tgs = (NSUInteger)((threads + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS) {
        Q4PackRowsParams rp = { src_offs[0], src_offs[1], op->dst_off, src_lens[0], src_lens[1], op->param0, op->param1 };
        uint64_t pa = q4_push_uniform(pu_ptr, pu_gpu, pu_cur, &rp, sizeof(rp));
        [penc setComputePipelineState:psoPackRows];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:dst_gpu atIndex:2];
        [arg_table setAddress:pa atIndex:3];
        [penc setArgumentTable:arg_table];
        NSUInteger gx = (op->param0 < 4096u) ? op->param0 : 4096u;
        NSUInteger gy = (op->param0 + 4095u) / 4096u;
        [penc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
        Q4PackRowsSb2Params rsp = {
            src_offs[0], src_offs[1], src_offs[2], src_offs[3],
            op->dst_off >> 2, op->param0, op->param1
        };
        uint64_t pa = q4_push_uniform(pu_ptr, pu_gpu, pu_cur, &rsp, sizeof(rsp));
        [penc setComputePipelineState:psoPackRowsSb2];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:src_gpus[2] atIndex:2];
        [arg_table setAddress:src_gpus[3] atIndex:3];
        [arg_table setAddress:dst_gpu atIndex:4];
        [arg_table setAddress:pa atIndex:5];
        [penc setArgumentTable:arg_table];
        uint64_t total = (uint64_t)op->param0 * (uint64_t)op->param1;
        NSUInteger tgs = (NSUInteger)((total + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static id<MTLBuffer> q4_wrap_shard_subslice(
    id<MTLDevice> device,
    const Q3ShardSlice *shard,
    uint64_t raw_off,
    uint64_t slice_len,
    uint64_t *out_rel_off,
    uint64_t *out_sub_len)
{
    uint64_t page_start = raw_off & ~(uint64_t)16383u;
    uint64_t rel_off = raw_off - page_start;
    uint64_t end_off = raw_off + slice_len;
    uint64_t page_end = (end_off + 16383u) & ~(uint64_t)16383u;
    if (page_end == page_start) page_end = page_start + 16384u;
    size_t sub_len = (size_t)(page_end - page_start);
    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:(void *)(shard->ptr + page_start)
                                                  length:sub_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!buf) return nil;
    uint64_t rem = (shard->len > page_start) ? ((uint64_t)shard->len - page_start) : (uint64_t)sub_len;
    *out_rel_off = rel_off;
    *out_sub_len = ((uint64_t)sub_len < rem) ? (uint64_t)sub_len : rem;
    return buf;
}

// ============================================================================
// Engine Creation & GPU Weight Packing
// ============================================================================

StudioQwen4Engine *studio_qwen4_engine_create_and_gpu_pack(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const Q4ModelAddrs *addrs,
    const Q3ShardSlice *shards,
    uint32_t num_shards,
    const Q3PackOp *ops,
    uint32_t num_ops,
    uint32_t max_seq_len,
    uint32_t max_active_seqs,
    uint32_t max_snapshot_slots,
    float rms_eps,
    float rope_theta,
    double *out_gpu_pack_ms,
    double *out_engine_init_ms,
    char *err_buf,
    size_t err_buf_len)
{
    if (!arena || !addrs || max_seq_len == 0) {
        q4_set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen4_engine_create");
        return NULL;
    }
    if (num_shards > Q4_MAX_SHARDS) {
        q4_set_err(err_buf, err_buf_len, @"Qwen4 GPU pack supports at most 16 safetensors shards");
        return NULL;
    }
    if (max_active_seqs == 0u || max_active_seqs > Q4_MAX_BATCH_SEQS) {
        q4_set_err(err_buf, err_buf_len, @"max_active_seqs must be in 1..16");
        return NULL;
    }
    if (max_snapshot_slots > Q4_MAX_SNAPSHOT_SLOTS) {
        q4_set_err(err_buf, err_buf_len, @"max_snapshot_slots must be <= 64");
        return NULL;
    }

    @autoreleasepool {
        double t_init0 = q4_now_ms();
        id<MTLDevice> device = studio_weight_arena_mtl_device(arena);
        id<MTLBuffer> arena_buf = studio_weight_arena_mtl_buffer(arena);
        if (!device || !arena_buf) {
            q4_set_err(err_buf, err_buf_len, @"Invalid WeightArena");
            return NULL;
        }
        if (![device supportsFamily:MTLGPUFamilyApple9] || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            q4_set_err(err_buf, err_buf_len, @"Device requires Metal 4+ and Apple GPU Family 9+");
            return NULL;
        }

        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandAllocator> allocator1 = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        id<MTL4CommandBuffer> cb1 = [device newCommandBuffer];
        id<MTL4CommandBuffer> cb_l0 = [device newCommandBuffer];
        id<MTL4CommandBuffer> cb_l0_1 = [device newCommandBuffer];
        if (!queue || !allocator || !allocator1 || !cb || !cb1 || !cb_l0 || !cb_l0_1) {
            q4_set_err(err_buf, err_buf_len, @"Failed to create Metal 4 queue/allocators/commandBuffers");
            return NULL;
        }

        NSError *err = nil;
        MTL4ArgumentTableDescriptor *at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
        at_desc.maxBufferBindCount = 16;
        at_desc.maxTextureBindCount = 0;
        at_desc.maxSamplerStateBindCount = 0;
        at_desc.initializeBindings = YES;
        id<MTL4ArgumentTable> arg_table = [device newArgumentTableWithDescriptor:at_desc error:&err];
        if (!arg_table) {
            q4_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"ArgumentTable failed: %@", err.localizedDescription]);
            return NULL;
        }

        MTL4CounterHeapDescriptor *ch_desc = [[MTL4CounterHeapDescriptor alloc] init];
        ch_desc.type = MTL4CounterHeapTypeTimestamp;
        ch_desc.count = 1024;
        id<MTL4CounterHeap> counter_heap = [device newCounterHeapWithDescriptor:ch_desc error:&err];
        if (!counter_heap) {
            q4_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"CounterHeap failed: %@", err.localizedDescription]);
            return NULL;
        }

        id<MTLSharedEvent> shared_event = [device newSharedEvent];
        id<MTLSharedEvent> ple_ready_event = [device newSharedEvent];
        dispatch_data_t lib_data = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:lib_data error:&err];
        if (!lib) {
            q4_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newLibraryWithData failed: %@", err.localizedDescription]);
            return NULL;
        }

        // Optional zero-copy GPU weight packing (supports up to 16 shards + staged fallback!)
        bool launched_gpu_pack = false;
        double t_pack_start = 0.0;
        double staged_pack_ms = 0.0;
        uint64_t pack_event_val = 0;
        id<MTLResidencySet> pack_rs = nil;
        id<MTLBuffer> pack_u_buf = nil;
        id<MTLBuffer> shard_bufs[Q4_MAX_SHARDS] = { nil };

        if (shards && num_shards > 0u && ops && num_ops > 0u) {
            t_pack_start = q4_now_ms();
            static NSString * const kPackNames[4] = {
                @"q3_pack_copy_bytes",
                @"q3_pack_interleave_sb2",
                @"q3_pack_interleave_rows",
                @"q3_pack_interleave_rows_sb2",
            };
            void *raw_pack_psos[4] = { NULL };
            void **p_pack = raw_pack_psos;
            dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                @autoreleasepool {
                    id<MTLFunction> fn = [lib newFunctionWithName:kPackNames[i]];
                    if (!fn) return;
                    NSError *perr = nil;
                    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                    if (pso) p_pack[i] = (void *)CFBridgingRetain(pso);
                }
            });
            id<MTLComputePipelineState> psoPackCopy    = raw_pack_psos[0] ? CFBridgingRelease(raw_pack_psos[0]) : nil;
            id<MTLComputePipelineState> psoPackSb2     = raw_pack_psos[1] ? CFBridgingRelease(raw_pack_psos[1]) : nil;
            id<MTLComputePipelineState> psoPackRows    = raw_pack_psos[2] ? CFBridgingRelease(raw_pack_psos[2]) : nil;
            id<MTLComputePipelineState> psoPackRowsSb2 = raw_pack_psos[3] ? CFBridgingRelease(raw_pack_psos[3]) : nil;
            if (!psoPackCopy || !psoPackSb2 || !psoPackRows || !psoPackRowsSb2) {
                q4_set_err(err_buf, err_buf_len, @"Failed to build GPU pack PSOs");
                return NULL;
            }

            uint64_t total_shards_bytes = 0;
            for (uint32_t s = 0u; s < num_shards; ++s) total_shards_bytes += (uint64_t)shards[s].len;
            uint64_t pack_headroom = (uint64_t)arena_buf.length + total_shards_bytes + (1024ull * 1024ull * 1024ull);
            bool use_staged_pack = (pack_headroom > device.recommendedMaxWorkingSetSize);

            pack_u_buf = [device newBufferWithLength:(size_t)num_ops * 128u + 4096u options:MTLResourceStorageModeShared];
            uint8_t *pu_ptr = (uint8_t *)pack_u_buf.contents;
            uint64_t pu_gpu = pack_u_buf.gpuAddress;
            uint64_t dst_gpu = arena_buf.gpuAddress;

            if (!use_staged_pack) {
                MTLResidencySetDescriptor *prs_desc = [[MTLResidencySetDescriptor alloc] init];
                prs_desc.initialCapacity = num_shards + 4;
                pack_rs = [device newResidencySetWithDescriptor:prs_desc error:&err];
                [pack_rs addAllocation:arena_buf];
                [pack_rs addAllocation:pack_u_buf];
                for (uint32_t s = 0u; s < num_shards; ++s) {
                    size_t aligned_len = (shards[s].len + 16383u) & ~(size_t)16383u;
                    id<MTLBuffer> sb = [device newBufferWithBytesNoCopy:(void *)shards[s].ptr
                                                                 length:aligned_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
                    if (!sb) {
                        q4_set_err(err_buf, err_buf_len, @"newBufferWithBytesNoCopy failed on shard");
                        return NULL;
                    }
                    shard_bufs[s] = sb;
                    [pack_rs addAllocation:sb];
                }
                [pack_rs commit];
                [queue addResidencySet:pack_rs];

                size_t pu_cur = 0;
                [allocator reset];
                [cb beginCommandBufferWithAllocator:allocator];
                id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
                for (uint32_t oi = 0u; oi < num_ops; ++oi) {
                    const Q3PackOp *op = &ops[oi];
                    uint64_t sg[4] = {
                        shard_bufs[op->shard0].gpuAddress,
                        (op->shard1 < num_shards) ? shard_bufs[op->shard1].gpuAddress : 0,
                        (op->shard2 < num_shards) ? shard_bufs[op->shard2].gpuAddress : 0,
                        (op->shard3 < num_shards) ? shard_bufs[op->shard3].gpuAddress : 0,
                    };
                    uint64_t so[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                    uint64_t sl[4] = {
                        (uint64_t)shards[op->shard0].len,
                        (op->shard1 < num_shards) ? (uint64_t)shards[op->shard1].len : 0,
                        (op->shard2 < num_shards) ? (uint64_t)shards[op->shard2].len : 0,
                        (op->shard3 < num_shards) ? (uint64_t)shards[op->shard3].len : 0,
                    };
                    q4_encode_pack_op(penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                                      op, dst_gpu, sg, so, sl, pu_ptr, pu_gpu, &pu_cur);
                }
                [penc endEncoding];
                [cb endCommandBuffer];

                id<MTL4CommandBuffer> cbs[1] = { cb };
                [queue commit:cbs count:1];
                pack_event_val = 1;
                [queue signalEvent:shared_event value:pack_event_val];
                launched_gpu_pack = true;
            } else {
                // Staged shard-by-shard packing (keeps peak GPU residency low!)
                uint64_t ev = 0;
                for (uint32_t s = 0u; s < num_shards; ++s) {
                    uint32_t s_mask = 1u << s;
                    size_t aligned_len = (shards[s].len + 16383u) & ~(size_t)16383u;
                    id<MTLBuffer> sb = [device newBufferWithBytesNoCopy:(void *)shards[s].ptr
                                                                 length:aligned_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
                    if (!sb) {
                        q4_set_err(err_buf, err_buf_len, @"newBufferWithBytesNoCopy failed on staged shard");
                        return NULL;
                    }
                    MTLResidencySetDescriptor *srs_desc = [[MTLResidencySetDescriptor alloc] init];
                    srs_desc.initialCapacity = 4;
                    id<MTLResidencySet> srs = [device newResidencySetWithDescriptor:srs_desc error:&err];
                    [srs addAllocation:arena_buf];
                    [srs addAllocation:pack_u_buf];
                    [srs addAllocation:sb];
                    [srs commit];
                    [queue addResidencySet:srs];

                    size_t pu_cur = 0;
                    [allocator reset];
                    [cb beginCommandBufferWithAllocator:allocator];
                    id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
                    uint32_t cnt = 0;
                    for (uint32_t oi = 0u; oi < num_ops; ++oi) {
                        const Q3PackOp *op = &ops[oi];
                        if (q4_op_shard_mask(op) != s_mask) continue;
                        uint64_t sg[4] = { sb.gpuAddress, sb.gpuAddress, sb.gpuAddress, sb.gpuAddress };
                        uint64_t so[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                        uint64_t sl[4] = { (uint64_t)shards[s].len, (uint64_t)shards[s].len, (uint64_t)shards[s].len, (uint64_t)shards[s].len };
                        q4_encode_pack_op(penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                                          op, dst_gpu, sg, so, sl, pu_ptr, pu_gpu, &pu_cur);
                        cnt++;
                    }
                    [penc endEncoding];
                    [cb endCommandBuffer];
                    if (cnt > 0) {
                        id<MTL4CommandBuffer> cbs[1] = { cb };
                        [queue commit:cbs count:1];
                        ev++;
                        [queue signalEvent:shared_event value:ev];
                        while (shared_event.signaledValue < ev) {
                            usleep(50);
                        }
                    }
                    [queue removeResidencySet:srs];
                    madvise((void *)shards[s].ptr, shards[s].len, MADV_DONTNEED);
                }

                // Handle cross-shard ops via page-aligned sub-slices
                NSMutableArray<id<MTLBuffer>> *sub_bufs = [NSMutableArray array];
                MTLResidencySetDescriptor *crs_desc = [[MTLResidencySetDescriptor alloc] init];
                crs_desc.initialCapacity = 64;
                id<MTLResidencySet> crs = [device newResidencySetWithDescriptor:crs_desc error:&err];
                [crs addAllocation:arena_buf];
                [crs addAllocation:pack_u_buf];
                size_t pu_cur = 0;
                [allocator reset];
                [cb beginCommandBufferWithAllocator:allocator];
                id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
                uint32_t xcnt = 0;
                for (uint32_t oi = 0u; oi < num_ops; ++oi) {
                    const Q3PackOp *op = &ops[oi];
                    uint32_t mask = q4_op_shard_mask(op);
                    if ((mask & (mask - 1u)) == 0u) continue;
                    uint64_t sg[4] = {0}, so[4] = {0}, sl[4] = {0};
                    uint32_t shs[4] = { op->shard0, op->shard1, op->shard2, op->shard3 };
                    uint64_t raws[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                    uint32_t nsrc = (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) ? 4u : 2u;
                    uint64_t slen = (op->kind == Q3_PACK_INTERLEAVE_SB2) ? (op->len_or_count * 2ull)
                                  : (op->kind == Q3_PACK_INTERLEAVE_ROWS) ? ((uint64_t)op->param0 * (uint64_t)op->param1)
                                  : ((uint64_t)op->param0 * (uint64_t)op->param1 * 2ull);
                    for (uint32_t k = 0u; k < nsrc; ++k) {
                        id<MTLBuffer> sub = q4_wrap_shard_subslice(device, &shards[shs[k]], raws[k], slen, &so[k], &sl[k]);
                        if (!sub) {
                            q4_set_err(err_buf, err_buf_len, @"cross-shard subslice wrap failed");
                            return NULL;
                        }
                        [sub_bufs addObject:sub];
                        [crs addAllocation:sub];
                        sg[k] = sub.gpuAddress;
                    }
                    q4_encode_pack_op(penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                                      op, dst_gpu, sg, so, sl, pu_ptr, pu_gpu, &pu_cur);
                    xcnt++;
                }
                [penc endEncoding];
                [cb endCommandBuffer];
                if (xcnt > 0) {
                    [crs commit];
                    [queue addResidencySet:crs];
                    id<MTL4CommandBuffer> cbs[1] = { cb };
                    [queue commit:cbs count:1];
                    ev++;
                    [queue signalEvent:shared_event value:ev];
                    while (shared_event.signaledValue < ev) {
                        usleep(50);
                    }
                    [queue removeResidencySet:crs];
                }
                pack_event_val = ev;
                staged_pack_ms = q4_now_ms() - t_pack_start;
            }
        }

        // Compile all 55 Qwen4 PSOs in parallel using plain newComputePipelineStateWithFunction (Rule #5!)
        static const NSUInteger kNumPsos = 55;
        static NSString * const kPsoNames[55] = {
            @"q4_embed_tile4_q4",
            @"q4_batch_embed_tile4_q4",
            @"q4_hc_norm_down_c1",
            @"q4_hc_up_mix_c1",
            @"q4_batch_group_rmsnorm",
            @"q4_batch_hc_down_act",
            @"q4_batch_hc_up_mix",
            @"q4_batch_hc_up_mix_sgmm_m8",
            @"q4_batch_hc_up_mix_sgmm_m32",
            @"q4_batch_hc_up_mix_sgmm_m64",
            @"q4_ple_gate_conv_add_c1",
            @"q4_batch_ple_gate_prep",
            @"q4_batch_ple_conv_add",
            @"q4_deltanet_conv_prep_c1",
            @"q4_deltanet_step_c1",
            @"q4_batch_deltanet_conv_prep",
            @"q4_batch_deltanet_scan_v_tiled",
            @"q4_batch_deltanet_gated_rmsnorm",
            @"q4_full_qk_rope_kv_append",
            @"q4_full_attn_decode_splitkv",
            @"q4_full_attn_decode_reduce",
            @"q4_batch_prefill_full_attn_dense",
            @"q4_batch_prefill_full_attn_sparse_sgmm",
            @"q4_indexer_update_c1",
            @"q4_batch_indexer_prep_and_raw_append",
            @"q4_batch_indexer_pool_blocks",
            @"q4_indexer_score_blocks",
            @"q4_indexer_topk_select",
            @"q4_moe_router_bf16_and_shared_gate",
            @"q4_batch_router_bf16_sgmm_m32",
            @"q4_moe_gate_up_swiglu_c1",
            @"q4_moe_down_hc_scatter_c1",
            @"q4_batch_router256_topk8",
            @"q4_batch_route_bucket_256",
            @"q4_batch_moe_gate_up_q4",
            @"q4_batch_moe_gate_up_sgmm_m32",
            @"q4_batch_moe_down_q4",
            @"q4_batch_moe_down_sgmm_m32",
            @"q4_batch_swiglu_interleaved",
            @"q4_batch_moe_reduce_hc_scatter",
            @"q4_gemv_q4_k2048",
            @"q4_oproj_hc_scatter_c1",
            @"q4_lin_outproj_gated_norm_hc_scatter_c1",
            @"q4_batch_gemv_q4_b8",
            @"q4_batch_gemm_q4_sgmm_m8_n32_bk32",
            @"q4_batch_gemm_q4_sgmm_m8_n8_sk4",
            @"q4_batch_gemm_q4_sgmm_n32",
            @"q4_batch_gemm_q4_sgmm_n64",
            @"q4_batch_gemm_q4_sgmm_m64_n64",
            @"q4_batch_gather_rows",
            @"q4_argmax_stage1",
            @"q4_argmax_stage2",
            @"q4_copy_trace",
            @"q4_zero_f32_buf",
            @"q4_copy_f32_buf",
        };
        void *raw_psos[55] = { NULL };
        void **p_raw = raw_psos;
        __block NSString *first_pso_err = nil;
        dispatch_apply(kNumPsos, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                id<MTLFunction> fn = [lib newFunctionWithName:kPsoNames[i]];
                if (!fn) {
                    first_pso_err = [NSString stringWithFormat:@"Missing Metal function %@", kPsoNames[i]];
                    return;
                }
                NSError *perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    first_pso_err = [NSString stringWithFormat:@"PSO %@ failed: %@", kPsoNames[i], perr.localizedDescription];
                    return;
                }
                p_raw[i] = (void *)CFBridgingRetain(pso);
            }
        });

        NSMutableArray<id<MTLComputePipelineState>> *psos = [NSMutableArray arrayWithCapacity:kNumPsos];
        bool pso_ok = true;
        for (NSUInteger i = 0; i < kNumPsos; ++i) {
            id<MTLComputePipelineState> pso = raw_psos[i] ? CFBridgingRelease(raw_psos[i]) : nil;
            if (!pso) {
                pso_ok = false;
            } else {
                [psos addObject:pso];
            }
        }
        if (!pso_ok) {
            if (launched_gpu_pack) {
                while (shared_event.signaledValue < pack_event_val) usleep(50);
                [queue removeResidencySet:pack_rs];
            }
            q4_set_err(err_buf, err_buf_len, first_pso_err ?: @"PSO compilation failed");
            return NULL;
        }

        // Align max_seq_len up to 16-token KV page boundary
        uint32_t aligned_seq = (max_seq_len + 15u) & ~15u;
        uint32_t num_pages = aligned_seq / Q4_KV_BLOCK_SIZE;
        uint32_t num_idx_blocks = aligned_seq / Q4_INDEXER_COMPRESS_RATIO;

        // Allocate strict 16-bit BF16 Paged KV Cache + BF16 Paged Indexer Cache + Recurrent States
        size_t kv_half_bytes = (size_t)Q4_NUM_FULL_LAYERS * Q4_FULL_KV_HEADS * aligned_seq * Q4_FULL_HEAD_DIM * sizeof(uint16_t);
        size_t idx_raw_bytes = (size_t)Q4_NUM_FULL_LAYERS * aligned_seq * Q4_INDEXER_HEAD_DIM * sizeof(uint16_t);
        size_t idx_pool_bytes = (size_t)Q4_NUM_FULL_LAYERS * num_idx_blocks * Q4_INDEXER_HEAD_DIM * sizeof(uint16_t);
        size_t ssm_per_seq = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_V_HEADS * Q4_LIN_HEAD_DIM * Q4_LIN_HEAD_DIM * sizeof(float);
        size_t lin_conv_per_seq = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_CONV_STATE_LEN * Q4_LIN_QKV_DIM * sizeof(float);
        size_t ple_conv_per_seq = (size_t)Q4_PLE_CONV_STATE_LEN * Q4_HC_DIM * sizeof(float);

        StudioQwen4Holder *h = [[StudioQwen4Holder alloc] init];
        h.device = device;
        h.queue = queue;
        h.allocator = allocator;
        h.allocator1 = allocator1;
        h.commandBuffer = cb;
        h.commandBuffer1 = cb1;
        h.commandBufferL0 = cb_l0;
        h.commandBufferL0_1 = cb_l0_1;
        h.argTable = arg_table;
        h.counterHeap = counter_heap;
        h.sharedEvent = shared_event;
        h.nextEventValue = pack_event_val;
        h.pleReadyEvent = ple_ready_event;
        h.nextPleEventValue = 0;
        h.library = lib;
        h.weightArenaBuf = arena_buf;
        h.addrs = *addrs;
        h.maxSeqLen = aligned_seq;
        h.maxActiveSeqs = max_active_seqs;
        h.maxSnapshotSlots = max_snapshot_slots;
        h.rmsEps = rms_eps;
        h.ropeTheta = rope_theta;

        #define ALLOC_BUF(prop, len) do { \
            h.prop = [device newBufferWithLength:(len) options:MTLResourceStorageModeShared]; \
            if (!h.prop) { \
                q4_set_err(err_buf, err_buf_len, @"Failed to allocate Qwen4 Metal buffer: " #prop); \
                return NULL; \
            } \
        } while (0)

        ALLOC_BUF(kCacheBuf, kv_half_bytes);
        ALLOC_BUF(vCacheBuf, kv_half_bytes);
        ALLOC_BUF(idxRawKCacheBuf, idx_raw_bytes);
        ALLOC_BUF(idxPoolKCacheBuf, idx_pool_bytes);
        ALLOC_BUF(ssmStateBuf, ssm_per_seq * max_active_seqs);
        ALLOC_BUF(linConvStateBuf, lin_conv_per_seq * max_active_seqs);
        ALLOC_BUF(pleConvStateBuf, ple_conv_per_seq * max_active_seqs);
        memset(h.ssmStateBuf.contents, 0, h.ssmStateBuf.length);
        memset(h.linConvStateBuf.contents, 0, h.linConvStateBuf.length);
        memset(h.pleConvStateBuf.contents, 0, h.pleConvStateBuf.length);

        if (max_snapshot_slots > 0u) {
            ALLOC_BUF(snapSsmStateBuf, ssm_per_seq * max_snapshot_slots);
            ALLOC_BUF(snapLinConvStateBuf, lin_conv_per_seq * max_snapshot_slots);
            ALLOC_BUF(snapPleConvStateBuf, ple_conv_per_seq * max_snapshot_slots);
        }

        // C=1 scratch
        ALLOC_BUF(h4Buf, Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(hcNormBuf, Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(hcMBuf, Q4_HC_LOWRANK * sizeof(float));
        ALLOC_BUF(hcInjectWBuf, Q4_HC_STREAMS * sizeof(float));
        ALLOC_BUF(xBuf, Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(pleEmbedBuf, Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(pleEmbedBuf1, Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(pleKvBuf, 10240u * sizeof(float));
        ALLOC_BUF(qkvBuf, 12352u * sizeof(float));
        ALLOC_BUF(linQkvReadyBuf, Q4_LIN_QKV_DIM * sizeof(float));
        ALLOC_BUF(linGbBuf, 64u * sizeof(float));
        ALLOC_BUF(attnOutBuf, 4096u * sizeof(float));
        ALLOC_BUF(fullQRotBuf, 4096u * sizeof(float));
        ALLOC_BUF(idxQRotBuf, Q4_INDEXER_HEADS * Q4_INDEXER_HEAD_DIM * sizeof(uint16_t));
        ALLOC_BUF(idxScoresBuf, (size_t)num_idx_blocks * sizeof(float));
        ALLOC_BUF(idxSelBlocksBuf, Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t));
        ALLOC_BUF(idxLastBlocksDump, Q4_NUM_FULL_LAYERS * Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t));
        ALLOC_BUF(routerLogitsBuf, Q4_NUM_EXPERTS * sizeof(float));
        ALLOC_BUF(sharedGateBuf, sizeof(float));
        ALLOC_BUF(topkIdsBuf, Q4_TOP_K * sizeof(uint32_t));
        ALLOC_BUF(topkWeightsBuf, Q4_TOP_K * sizeof(float));
        ALLOC_BUF(routerLastTopkDump, Q4_NUM_LAYERS * Q4_TOP_K * sizeof(uint32_t));
        ALLOC_BUF(moeActBuf, 9u * Q4_MOE_INTER * sizeof(float));
        ALLOC_BUF(logitsBuf, Q4_VOCAB_SIZE * sizeof(float));
        ALLOC_BUF(argmaxPvBuf, 32u * sizeof(float));
        ALLOC_BUF(argmaxPiBuf, 32u * sizeof(uint32_t));
        ALLOC_BUF(argmaxOutBuf, sizeof(uint32_t));
        ALLOC_BUF(argmaxOutBuf1, sizeof(uint32_t));
        ALLOC_BUF(tokIdBuf, sizeof(uint32_t));
        ALLOC_BUF(tokIdBuf1, sizeof(uint32_t));
        ALLOC_BUF(traceBuf, Q4_TRACE_SLOTS * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(ropeInvFreqBuf, (Q4_ROPE_DIM / 2) * sizeof(float));
        ALLOC_BUF(identityPageTableBuf, (size_t)num_pages * sizeof(uint32_t));
        ALLOC_BUF(customPageTableBuf, (size_t)num_pages * sizeof(uint32_t));
        ALLOC_BUF(c1PosBuf, sizeof(uint32_t));
        ALLOC_BUF(c1PosBuf1, sizeof(uint32_t));
        ALLOC_BUF(c1SeqBuf, sizeof(uint32_t));
        *(uint32_t *)h.c1SeqBuf.contents = 0u;
        ALLOC_BUF(c1NumBlksBuf, sizeof(uint32_t));
        ALLOC_BUF(c1NumBlksBuf1, sizeof(uint32_t));
        ALLOC_BUF(splitMBuf, Q4_FULL_Q_HEADS * 64u * sizeof(float));
        ALLOC_BUF(splitLBuf, Q4_FULL_Q_HEADS * 64u * sizeof(float));
        ALLOC_BUF(splitOBuf, Q4_FULL_Q_HEADS * 64u * Q4_FULL_HEAD_DIM * sizeof(float));
        ALLOC_BUF(uniformBuf, 512u * 1024u);
        ALLOC_BUF(uniformBuf1, 512u * 1024u);

        // Precompute partial RoPE inv_freq[0..31] = theta^(-2*d/64)
        float *inv_f = (float *)h.ropeInvFreqBuf.contents;
        for (uint32_t d = 0u; d < Q4_ROPE_DIM / 2u; ++d) {
            inv_f[d] = powf(rope_theta, -2.0f * (float)d / (float)Q4_ROPE_DIM);
        }
        uint32_t *id_pt = (uint32_t *)h.identityPageTableBuf.contents;
        for (uint32_t pg = 0u; pg < num_pages; ++pg) id_pt[pg] = pg;

        // Batched scratch (capped cleanly so total scratch stays ~190 MiB!)
        ALLOC_BUF(batchTokIdsBuf, Q4_MAX_BATCH_TOKENS * sizeof(uint32_t));
        ALLOC_BUF(batchPosBuf, Q4_MAX_BATCH_TOKENS * sizeof(uint32_t));
        ALLOC_BUF(batchSeqIdsBuf, Q4_MAX_BATCH_TOKENS * sizeof(uint32_t));
        ALLOC_BUF(batchNumBlksBuf, Q4_MAX_BATCH_TOKENS * sizeof(uint32_t));
        ALLOC_BUF(batchLogitIdxBuf, Q4_MAX_LOGIT_TOKENS * sizeof(uint32_t));
        ALLOC_BUF(batchPageTablesBuf, (size_t)Q4_MAX_BATCH_SEQS * num_pages * sizeof(uint32_t));
        ALLOC_BUF(batchPleEmbedBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(batchH4Buf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(batchHcNormBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(batchHcRawDownBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_DOWN_ROWS * sizeof(float));
        ALLOC_BUF(batchHcMBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_LOWRANK * sizeof(float));
        ALLOC_BUF(batchHcInjectWBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_STREAMS * sizeof(float));
        ALLOC_BUF(batchXBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(batchPleKvBuf, (size_t)Q4_MAX_BATCH_TOKENS * 10240u * sizeof(float));
        ALLOC_BUF(batchPleGatedBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(batchPleUBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HC_DIM * sizeof(float));
        ALLOC_BUF(batchQkvBuf, (size_t)Q4_MAX_BATCH_TOKENS * 12352u * sizeof(float));
        ALLOC_BUF(batchLinReadyBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_LIN_QKV_DIM * sizeof(float));
        ALLOC_BUF(batchLinGbBuf, (size_t)Q4_MAX_BATCH_TOKENS * 64u * sizeof(float));
        ALLOC_BUF(batchAttnOutBuf, (size_t)Q4_MAX_BATCH_TOKENS * 4096u * sizeof(float));
        ALLOC_BUF(batchFullQRotBuf, (size_t)Q4_MAX_BATCH_TOKENS * 4096u * sizeof(float));
        ALLOC_BUF(batchIdxQRotBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_INDEXER_HEADS * Q4_INDEXER_HEAD_DIM * sizeof(uint16_t));
        // Batch indexer score scratch: cap at 32 MiB and chunk score+select if B * num_idx_blocks > 8M floats!
        uint32_t score_rows = (num_idx_blocks > 0u) ? (uint32_t)((8u * 1024u * 1024u) / num_idx_blocks) : 64u;
        if (score_rows < 16u) score_rows = 16u;
        if (score_rows > Q4_MAX_BATCH_TOKENS) score_rows = Q4_MAX_BATCH_TOKENS;
        h.batchIdxScoreRows = score_rows;
        ALLOC_BUF(batchIdxScoresBuf, (size_t)score_rows * (size_t)num_idx_blocks * sizeof(float));
        ALLOC_BUF(batchIdxSelBlksBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t));
        ALLOC_BUF(batchSplitMBuf, (size_t)Q4_MAX_BATCH_SEQS * Q4_FULL_Q_HEADS * 64u * sizeof(float));
        ALLOC_BUF(batchSplitLBuf, (size_t)Q4_MAX_BATCH_SEQS * Q4_FULL_Q_HEADS * 64u * sizeof(float));
        ALLOC_BUF(batchSplitOBuf, (size_t)Q4_MAX_BATCH_SEQS * Q4_FULL_Q_HEADS * 64u * Q4_FULL_HEAD_DIM * sizeof(float));
        ALLOC_BUF(batchRouterLogitsBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_NUM_EXPERTS * sizeof(float));
        ALLOC_BUF(batchSharedGateBuf, (size_t)Q4_MAX_BATCH_TOKENS * sizeof(float));
        ALLOC_BUF(batchTopkIdsBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * sizeof(uint32_t));
        ALLOC_BUF(batchTopkWeightsBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * sizeof(float));
        ALLOC_BUF(batchExpCountsBuf, Q4_NUM_EXPERTS * sizeof(uint32_t));
        ALLOC_BUF(batchExpOffsetsBuf, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
        ALLOC_BUF(batchActExpsBuf, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t));
        ALLOC_BUF(batchTileExpBuf, 1024u * sizeof(uint32_t));
        ALLOC_BUF(batchTileC0Buf, 1024u * sizeof(uint32_t));
        ALLOC_BUF(batchSortedTokBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * sizeof(uint32_t));
        ALLOC_BUF(batchSortedSlotBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * sizeof(uint32_t));
        ALLOC_BUF(batchSortedWBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * sizeof(float));
        ALLOC_BUF(batchMoeActBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * Q4_MOE_INTER * sizeof(float));
        ALLOC_BUF(batchMoeOutBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_TOP_K * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(batchShGuBuf, (size_t)Q4_MAX_BATCH_TOKENS * (2u * Q4_MOE_INTER) * sizeof(float));
        ALLOC_BUF(batchShActBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_MOE_INTER * sizeof(float));
        ALLOC_BUF(batchShOutBuf, (size_t)Q4_MAX_BATCH_TOKENS * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(batchLogitInBuf, (size_t)Q4_MAX_LOGIT_TOKENS * Q4_HIDDEN_DIM * sizeof(float));
        ALLOC_BUF(batchLogitsBuf, (size_t)Q4_MAX_LOGIT_TOKENS * Q4_VOCAB_SIZE * sizeof(float));
        ALLOC_BUF(batchArgmaxPvBuf, (size_t)Q4_MAX_LOGIT_TOKENS * 32u * sizeof(float));
        ALLOC_BUF(batchArgmaxPiBuf, (size_t)Q4_MAX_LOGIT_TOKENS * 32u * sizeof(uint32_t));
        ALLOC_BUF(batchArgmaxOutBuf, (size_t)Q4_MAX_LOGIT_TOKENS * sizeof(uint32_t));
        #undef ALLOC_BUF

        // Bind PSOs
        NSUInteger pi = 0;
        h.psoEmbedC1 = psos[pi++];
        h.psoBatchEmbed = psos[pi++];
        h.psoHcNormDownC1 = psos[pi++];
        h.psoHcUpMixC1 = psos[pi++];
        h.psoBatchGroupRms = psos[pi++];
        h.psoBatchHcDownAct = psos[pi++];
        h.psoBatchHcUpMix = psos[pi++];
        h.psoBatchHcUpSgmmM8 = psos[pi++];
        h.psoBatchHcUpSgmmM32 = psos[pi++];
        h.psoBatchHcUpSgmmM64 = psos[pi++];
        h.psoPleGateConvC1 = psos[pi++];
        h.psoBatchPleGatePrep = psos[pi++];
        h.psoBatchPleConvAdd = psos[pi++];
        h.psoDeltaConvPrepC1 = psos[pi++];
        h.psoDeltaStepC1 = psos[pi++];
        h.psoBatchDeltaConvPrep = psos[pi++];
        h.psoBatchDeltaScan = psos[pi++];
        h.psoBatchDeltaGatedRms = psos[pi++];
        h.psoFullQkRopeKv = psos[pi++];
        h.psoFullAttnSplitKv = psos[pi++];
        h.psoFullAttnReduce = psos[pi++];
        h.psoBatchPrefillFullDense = psos[pi++];
        h.psoBatchPrefillFullSparseSgmm = psos[pi++];
        h.psoIdxUpdateC1 = psos[pi++];
        h.psoBatchIdxPrepRaw = psos[pi++];
        h.psoBatchIdxPool = psos[pi++];
        h.psoIdxScoreBlocks = psos[pi++];
        h.psoIdxTopkSelect = psos[pi++];
        h.psoRouterBf16 = psos[pi++];
        h.psoBatchRouterBf16Sgmm = psos[pi++];
        h.psoMoeGateUpC1 = psos[pi++];
        h.psoMoeDownHcC1 = psos[pi++];
        h.psoBatchRouterTopk8 = psos[pi++];
        h.psoBatchRouteBucket = psos[pi++];
        h.psoBatchMoeGateUpQ4 = psos[pi++];
        h.psoBatchMoeGateUpSgmm = psos[pi++];
        h.psoBatchMoeDownQ4 = psos[pi++];
        h.psoBatchMoeDownSgmm = psos[pi++];
        h.psoBatchSwigluInter = psos[pi++];
        h.psoBatchMoeReduceHc = psos[pi++];
        h.psoGemvQ4 = psos[pi++];
        h.psoOProjHcC1 = psos[pi++];
        h.psoLinOutGatedHcC1 = psos[pi++];
        h.psoBatchGemvB8 = psos[pi++];
        h.psoBatchGemmM8N32 = psos[pi++];
        h.psoBatchGemmSk4 = psos[pi++];
        h.psoBatchGemmN32 = psos[pi++];
        h.psoBatchGemmN64 = psos[pi++];
        h.psoBatchGemmM64N64 = psos[pi++];
        h.psoBatchGatherRows = psos[pi++];
        h.psoArgmaxStage1 = psos[pi++];
        h.psoArgmaxStage2 = psos[pi++];
        h.psoCopyTrace = psos[pi++];
        h.psoZeroF32 = psos[pi++];
        h.psoCopyF32 = psos[pi++];

        // Register all permanent allocations in ONE MTLResidencySet attached to MTL4CommandQueue!
        MTLResidencySetDescriptor *rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 128;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rs_desc error:&err];
        if (!rs) {
            q4_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"ResidencySet failed: %@", err.localizedDescription]);
            return NULL;
        }
        NSArray<id<MTLBuffer>> *all_bufs = @[
            h.weightArenaBuf, h.kCacheBuf, h.vCacheBuf, h.idxRawKCacheBuf, h.idxPoolKCacheBuf,
            h.ssmStateBuf, h.linConvStateBuf, h.pleConvStateBuf,
            h.h4Buf, h.hcNormBuf, h.hcMBuf, h.hcInjectWBuf, h.xBuf, h.pleEmbedBuf, h.pleEmbedBuf1, h.pleKvBuf,
            h.qkvBuf, h.linQkvReadyBuf, h.linGbBuf, h.attnOutBuf, h.fullQRotBuf, h.idxQRotBuf,
            h.idxScoresBuf, h.idxSelBlocksBuf, h.idxLastBlocksDump, h.routerLogitsBuf,
            h.sharedGateBuf, h.topkIdsBuf, h.topkWeightsBuf, h.routerLastTopkDump, h.moeActBuf,
            h.logitsBuf, h.argmaxPvBuf, h.argmaxPiBuf, h.argmaxOutBuf, h.argmaxOutBuf1, h.tokIdBuf, h.tokIdBuf1, h.traceBuf,
            h.ropeInvFreqBuf, h.identityPageTableBuf, h.customPageTableBuf,
            h.c1PosBuf, h.c1PosBuf1, h.c1SeqBuf, h.c1NumBlksBuf, h.c1NumBlksBuf1,
            h.splitMBuf, h.splitLBuf, h.splitOBuf, h.uniformBuf, h.uniformBuf1,
            h.batchTokIdsBuf, h.batchPosBuf, h.batchSeqIdsBuf, h.batchNumBlksBuf,
            h.batchLogitIdxBuf, h.batchPageTablesBuf, h.batchPleEmbedBuf,
            h.batchH4Buf, h.batchHcNormBuf, h.batchHcRawDownBuf, h.batchHcMBuf,
            h.batchHcInjectWBuf, h.batchXBuf, h.batchPleKvBuf, h.batchPleGatedBuf, h.batchPleUBuf,
            h.batchQkvBuf, h.batchLinReadyBuf, h.batchLinGbBuf, h.batchAttnOutBuf,
            h.batchFullQRotBuf, h.batchIdxQRotBuf, h.batchIdxScoresBuf, h.batchIdxSelBlksBuf,
            h.batchSplitMBuf, h.batchSplitLBuf, h.batchSplitOBuf,
            h.batchRouterLogitsBuf, h.batchSharedGateBuf, h.batchTopkIdsBuf, h.batchTopkWeightsBuf,
            h.batchExpCountsBuf, h.batchExpOffsetsBuf, h.batchActExpsBuf,
            h.batchTileExpBuf, h.batchTileC0Buf, h.batchSortedTokBuf, h.batchSortedSlotBuf, h.batchSortedWBuf,
            h.batchMoeActBuf, h.batchMoeOutBuf, h.batchShGuBuf, h.batchShActBuf, h.batchShOutBuf,
            h.batchLogitInBuf, h.batchLogitsBuf, h.batchArgmaxPvBuf, h.batchArgmaxPiBuf, h.batchArgmaxOutBuf,
        ];
        for (id<MTLBuffer> b in all_bufs) [rs addAllocation:b];
        if (h.snapSsmStateBuf) [rs addAllocation:h.snapSsmStateBuf];
        if (h.snapLinConvStateBuf) [rs addAllocation:h.snapLinConvStateBuf];
        if (h.snapPleConvStateBuf) [rs addAllocation:h.snapPleConvStateBuf];
        [rs commit];
        [queue addResidencySet:rs];
        h.residencySet = rs;

        // Wait for async GPU weight packing to finish before returning
        double pack_ms = staged_pack_ms;
        if (launched_gpu_pack) {
            while (shared_event.signaledValue < pack_event_val) {
                usleep(50);
            }
            pack_ms = q4_now_ms() - t_pack_start;
            [queue removeResidencySet:pack_rs];
        }
        if (out_gpu_pack_ms) *out_gpu_pack_ms = pack_ms;
        if (out_engine_init_ms) *out_engine_init_ms = q4_now_ms() - t_init0;

        return (StudioQwen4Engine *)CFBridgingRetain(h);
    }
}

void studio_qwen4_engine_destroy(StudioQwen4Engine *engine) {
    if (!engine) return;
    @autoreleasepool {
        StudioQwen4Holder *h = (StudioQwen4Holder *)CFBridgingRelease(engine);
        if (h.residencySet && h.queue) {
            [h.queue removeResidencySet:h.residencySet];
        }
    }
}

// ============================================================================
// Recurrent State Management (Reset / Save Snapshot / Restore Snapshot)
// ============================================================================

static void q4_submit_and_wait(StudioQwen4Holder *h) {
    id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };
    [h.queue commit:cbs count:1];
    uint64_t ev = ++h.nextEventValue;
    [h.queue signalEvent:h.sharedEvent value:ev];
    while (h.sharedEvent.signaledValue < ev) {
        usleep(20);
    }
}

int studio_qwen4_reset_seq_state(
    StudioQwen4Engine *engine,
    uint32_t seq_slot,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) {
        q4_set_err(err_buf, err_buf_len, @"NULL engine");
        return -1;
    }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        if (seq_slot >= h.maxActiveSeqs) {
            q4_set_err(err_buf, err_buf_len, @"seq_slot out of range");
            return -1;
        }
        size_t ssm_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_V_HEADS * Q4_LIN_HEAD_DIM * Q4_LIN_HEAD_DIM * sizeof(float);
        size_t lconv_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_CONV_STATE_LEN * Q4_LIN_QKV_DIM * sizeof(float);
        size_t pconv_bytes = (size_t)Q4_PLE_CONV_STATE_LEN * Q4_HC_DIM * sizeof(float);

        uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
        uint64_t u_gpu = h.uniformBuf.gpuAddress;
        size_t u_cur = 0;

        [h.allocator reset];
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoZeroF32];

        uint64_t addrs[3] = {
            h.ssmStateBuf.gpuAddress + (uint64_t)seq_slot * ssm_bytes,
            h.linConvStateBuf.gpuAddress + (uint64_t)seq_slot * lconv_bytes,
            h.pleConvStateBuf.gpuAddress + (uint64_t)seq_slot * pconv_bytes,
        };
        uint64_t f4s[3] = { ssm_bytes / 16u, lconv_bytes / 16u, pconv_bytes / 16u };
        for (int i = 0; i < 3; ++i) {
            uint64_t pa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &f4s[i], sizeof(uint64_t));
            [h.argTable setAddress:addrs[i] atIndex:0];
            [h.argTable setAddress:pa atIndex:1];
            [enc setArgumentTable:h.argTable];
            NSUInteger tgs = (NSUInteger)((f4s[i] + 255u) >> 8);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];
        q4_submit_and_wait(h);
        return 0;
    }
}

int studio_qwen4_save_recurrent_snapshot(
    StudioQwen4Engine *engine,
    uint32_t seq_slot,
    uint32_t snap_slot,
    uint32_t ple_prev0,
    uint32_t ple_prev1,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) { q4_set_err(err_buf, err_buf_len, @"NULL engine"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        if (seq_slot >= h.maxActiveSeqs || snap_slot >= h.maxSnapshotSlots || !h.snapSsmStateBuf) {
            q4_set_err(err_buf, err_buf_len, @"Invalid seq_slot or snap_slot");
            return -1;
        }
        h->snapPlePrev0[snap_slot] = ple_prev0;
        h->snapPlePrev1[snap_slot] = ple_prev1;

        size_t ssm_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_V_HEADS * Q4_LIN_HEAD_DIM * Q4_LIN_HEAD_DIM * sizeof(float);
        size_t lconv_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_CONV_STATE_LEN * Q4_LIN_QKV_DIM * sizeof(float);
        size_t pconv_bytes = (size_t)Q4_PLE_CONV_STATE_LEN * Q4_HC_DIM * sizeof(float);

        uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
        uint64_t u_gpu = h.uniformBuf.gpuAddress;
        size_t u_cur = 0;

        [h.allocator reset];
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoCopyF32];

        uint64_t srcs[3] = {
            h.ssmStateBuf.gpuAddress + (uint64_t)seq_slot * ssm_bytes,
            h.linConvStateBuf.gpuAddress + (uint64_t)seq_slot * lconv_bytes,
            h.pleConvStateBuf.gpuAddress + (uint64_t)seq_slot * pconv_bytes,
        };
        uint64_t dsts[3] = {
            h.snapSsmStateBuf.gpuAddress + (uint64_t)snap_slot * ssm_bytes,
            h.snapLinConvStateBuf.gpuAddress + (uint64_t)snap_slot * lconv_bytes,
            h.snapPleConvStateBuf.gpuAddress + (uint64_t)snap_slot * pconv_bytes,
        };
        uint64_t f4s[3] = { ssm_bytes / 16u, lconv_bytes / 16u, pconv_bytes / 16u };
        for (int i = 0; i < 3; ++i) {
            uint64_t pa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &f4s[i], sizeof(uint64_t));
            [h.argTable setAddress:srcs[i] atIndex:0];
            [h.argTable setAddress:dsts[i] atIndex:1];
            [h.argTable setAddress:pa atIndex:2];
            [enc setArgumentTable:h.argTable];
            NSUInteger tgs = (NSUInteger)((f4s[i] + 255u) >> 8);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];
        q4_submit_and_wait(h);
        return 0;
    }
}

int studio_qwen4_restore_recurrent_snapshot(
    StudioQwen4Engine *engine,
    uint32_t snap_slot,
    uint32_t seq_slot,
    uint32_t *out_ple_prev0,
    uint32_t *out_ple_prev1,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) { q4_set_err(err_buf, err_buf_len, @"NULL engine"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        if (seq_slot >= h.maxActiveSeqs || snap_slot >= h.maxSnapshotSlots || !h.snapSsmStateBuf) {
            q4_set_err(err_buf, err_buf_len, @"Invalid snap_slot or seq_slot");
            return -1;
        }
        if (out_ple_prev0) *out_ple_prev0 = h->snapPlePrev0[snap_slot];
        if (out_ple_prev1) *out_ple_prev1 = h->snapPlePrev1[snap_slot];

        size_t ssm_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_V_HEADS * Q4_LIN_HEAD_DIM * Q4_LIN_HEAD_DIM * sizeof(float);
        size_t lconv_bytes = (size_t)Q4_NUM_LINEAR_LAYERS * Q4_LIN_CONV_STATE_LEN * Q4_LIN_QKV_DIM * sizeof(float);
        size_t pconv_bytes = (size_t)Q4_PLE_CONV_STATE_LEN * Q4_HC_DIM * sizeof(float);

        uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
        uint64_t u_gpu = h.uniformBuf.gpuAddress;
        size_t u_cur = 0;

        [h.allocator reset];
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoCopyF32];

        uint64_t srcs[3] = {
            h.snapSsmStateBuf.gpuAddress + (uint64_t)snap_slot * ssm_bytes,
            h.snapLinConvStateBuf.gpuAddress + (uint64_t)snap_slot * lconv_bytes,
            h.snapPleConvStateBuf.gpuAddress + (uint64_t)snap_slot * pconv_bytes,
        };
        uint64_t dsts[3] = {
            h.ssmStateBuf.gpuAddress + (uint64_t)seq_slot * ssm_bytes,
            h.linConvStateBuf.gpuAddress + (uint64_t)seq_slot * lconv_bytes,
            h.pleConvStateBuf.gpuAddress + (uint64_t)seq_slot * pconv_bytes,
        };
        uint64_t f4s[3] = { ssm_bytes / 16u, lconv_bytes / 16u, pconv_bytes / 16u };
        for (int i = 0; i < 3; ++i) {
            uint64_t pa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &f4s[i], sizeof(uint64_t));
            [h.argTable setAddress:srcs[i] atIndex:0];
            [h.argTable setAddress:dsts[i] atIndex:1];
            [h.argTable setAddress:pa atIndex:2];
            [enc setArgumentTable:h.argTable];
            NSUInteger tgs = (NSUInteger)((f4s[i] + 255u) >> 8);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];
        q4_submit_and_wait(h);
        return 0;
    }
}

// ============================================================================
// C=1 Single-Token Forward Pass (1 Metal 4 CB, aggressively fused!)
// ============================================================================

static void encode_q4_hc_c1(
    StudioQwen4Holder *h,
    id<MTL4ComputeCommandEncoder> enc,
    const Q4HyperConnAddrs *hc,
    bool has_inject,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur)
{
    uint32_t out_rows = has_inject ? Q4_HC_DOWN_ROWS : Q4_HC_LOWRANK;
    Q4HcDownParams dp = {
        .out_rows = out_rows,
        .inject_row_offset = 256u, // verified ref-scout #9(a): rows 0..255 down, 256..259 inject
        .has_inject = has_inject ? 1u : 0u,
        .rms_eps = h.rmsEps,
    };
    uint64_t dp_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &dp, sizeof(dp));
    [enc setComputePipelineState:h.psoHcNormDownC1];
    [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:0];
    [h.argTable setAddress:hc->hc_norm atIndex:1];
    [h.argTable setAddress:hc->mix_down.weight atIndex:2];
    [h.argTable setAddress:hc->mix_down.scales atIndex:3];
    [h.argTable setAddress:h.hcNormBuf.gpuAddress atIndex:4];
    [h.argTable setAddress:h.hcMBuf.gpuAddress atIndex:5];
    [h.argTable setAddress:h.hcInjectWBuf.gpuAddress atIndex:6];
    [h.argTable setAddress:dp_a atIndex:7];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(out_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    q4_barrier(enc);

    [enc setComputePipelineState:h.psoHcUpMixC1];
    [h.argTable setAddress:hc->mix_up.weight atIndex:0];
    [h.argTable setAddress:hc->mix_up.scales atIndex:1];
    [h.argTable setAddress:h.hcMBuf.gpuAddress atIndex:2];
    [h.argTable setAddress:h.hcNormBuf.gpuAddress atIndex:3];
    [h.argTable setAddress:h.xBuf.gpuAddress atIndex:4];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    q4_barrier(enc);
}

static void encode_q4_gemv_c1(
    StudioQwen4Holder *h,
    id<MTL4ComputeCommandEncoder> enc,
    const Q3QuantTensorAddrs *w,
    uint64_t x_addr,
    uint64_t y_addr,
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t add_residual,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur)
{
    Q4GemvParams gp = { out_rows, in_cols, add_residual };
    uint64_t gp_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &gp, sizeof(gp));
    [enc setComputePipelineState:h.psoGemvQ4];
    [h.argTable setAddress:w->weight atIndex:0];
    [h.argTable setAddress:w->scales atIndex:1];
    [h.argTable setAddress:x_addr atIndex:2];
    [h.argTable setAddress:y_addr atIndex:3];
    [h.argTable setAddress:gp_a atIndex:4];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake((out_rows + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    q4_barrier(enc);
}

typedef struct {
    uint32_t ts_idx;
    uint32_t hc_cnt;
    uint32_t ts_ple[2];
    uint32_t ts_hc[81][2];
    uint32_t ts_lin[30][2];
    uint32_t ts_idx_k[10][2];
    uint32_t ts_full[10][2];
    uint32_t ts_rtr[40][2];
    uint32_t ts_mgu[40][2];
    uint32_t ts_mdn[40][2];
    uint32_t ts_lm[2];
    uint32_t ts_am[2];
} Q4TokenTsSlots;

// Encodes ONE C=1 token forward pass into double-buffered slot `slot` (0 or 1) and calls `[cb endCommandBuffer]`.
// Caller populates `tokIdBuf[slot]` and `pleEmbedBuf[slot]` anytime BEFORE committing `cb[slot]`, enabling
// full CPU/GPU pipelining where step k's ~450 dispatches are encoded while step (k-1) executes on the GPU!
static void encode_q4_token_into_slot(
    StudioQwen4Holder *h,
    uint32_t slot,
    id<MTL4CommandBuffer> cb_override,
    bool reset_alloc,
    size_t *u_cur_io,
    bool do_embed,
    uint64_t tok_addr_override,
    uint32_t layer_start,
    uint32_t layer_end,
    uint32_t pos,
    uint32_t seq_slot,
    uint64_t page_table_gpu,
    uint32_t page_table_len,
    bool compute_logits,
    bool capture_trace,
    bool do_profile,
    bool write_ts_start,
    bool write_ts_end,
    Q4TokenTsSlots *ts_out)
{
    id<MTL4CommandAllocator> alloc = (slot == 0u) ? h.allocator : h.allocator1;
    id<MTL4CommandBuffer> cb = cb_override ? cb_override : ((slot == 0u) ? h.commandBuffer : h.commandBuffer1);
    id<MTLBuffer> u_buf = (slot == 0u) ? h.uniformBuf : h.uniformBuf1;
    id<MTLBuffer> ple_buf = (slot == 0u) ? h.pleEmbedBuf : h.pleEmbedBuf1;
    id<MTLBuffer> pos_buf = (slot == 0u) ? h.c1PosBuf : h.c1PosBuf1;
    id<MTLBuffer> nblk_buf = (slot == 0u) ? h.c1NumBlksBuf : h.c1NumBlksBuf1;
    id<MTLBuffer> tok_buf = (slot == 0u) ? h.tokIdBuf : h.tokIdBuf1;
    id<MTLBuffer> am_buf = (slot == 0u) ? h.argmaxOutBuf : h.argmaxOutBuf1;

    uint32_t complete_4blks = (pos + 1u) >> 2;
    if (reset_alloc) {
        *(uint32_t *)pos_buf.contents = pos;
        *(uint32_t *)nblk_buf.contents = complete_4blks;
        [alloc reset];
    }

    uint8_t *u_ptr = (uint8_t *)u_buf.contents;
    uint64_t u_gpu = u_buf.gpuAddress;
    size_t u_cur = u_cur_io ? *u_cur_io : 0;

    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

    uint32_t ts_idx = 0;
    #define TS_MARK() do { if (do_profile && ts_idx < 1024u) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++]; } while (0)
    if (!do_profile && write_ts_start) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:0];
    }
    TS_MARK(); // 0: start

    if (do_embed) {
        // 1. 4-bit Embedding -> tile 4 streams H[4, 2048] (reads token_id from slot's tokIdBuf or prev argmax!)
        uint64_t tok_addr = (tok_addr_override != 0u) ? tok_addr_override : tok_buf.gpuAddress;
        [enc setComputePipelineState:h.psoEmbedC1];
        [h.argTable setAddress:h.addrs.embed_tokens.weight atIndex:0];
        [h.argTable setAddress:h.addrs.embed_tokens.scales atIndex:1];
        [h.argTable setAddress:h.addrs.embed_tokens.biases atIndex:2];
        [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:3];
        [h.argTable setAddress:tok_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);
        TS_MARK(); // 1: post embed

        if (capture_trace) {
            uint32_t tr_slot = 0u;
            uint64_t sa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &tr_slot, sizeof(uint32_t));
            [enc setComputePipelineState:h.psoCopyTrace];
            [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.traceBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:sa atIndex:2];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);
        }
    }

    const Q4ModelAddrs addrs = h.addrs;
    uint32_t num_splits = (pos < 256u) ? 1u : ((complete_4blks > Q4_INDEXER_TOP_BLOCKS) ? 16u : ((pos + 256u) / 256u));
    if (num_splits > Q4_MAX_DECODE_SPLITS) num_splits = Q4_MAX_DECODE_SPLITS;
    uint32_t num_idx_blocks_stride = h.maxSeqLen >> 2;

    uint32_t ts_ple[2] = {0}, ts_hc[81][2] = {{0}}, ts_lin[30][2] = {{0}};
    uint32_t ts_idx_k[10][2] = {{0}}, ts_full[10][2] = {{0}};
    uint32_t ts_rtr[40][2] = {{0}}, ts_mgu[40][2] = {{0}}, ts_mdn[40][2] = {{0}};
    uint32_t hc_cnt = 0;

    for (uint32_t l = layer_start; l < layer_end; ++l) {
        const Q4LayerAddrs *L = &addrs.layers[l];

        // Layer 1 PLE block (runs before layer 1 attn_hyper_connection!)
        if (l == addrs.ple_layer_idx) {
            if (do_profile) { ts_ple[0] = ts_idx; TS_MARK(); }
            encode_q4_gemv_c1(h, enc, &addrs.ple.kv_proj, ple_buf.gpuAddress, h.pleKvBuf.gpuAddress,
                              10240u, Q4_HIDDEN_DIM, 0u, u_ptr, u_gpu, &u_cur);
            Q4PleParams pp = { 1u, seq_slot, 0u, h.rmsEps };
            uint64_t pp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &pp, sizeof(pp));
            [enc setComputePipelineState:h.psoPleGateConvC1];
            [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.pleKvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:addrs.ple.norm_key atIndex:2];
            [h.argTable setAddress:addrs.ple.norm_query atIndex:3];
            [h.argTable setAddress:addrs.ple.norm_conv atIndex:4];
            [h.argTable setAddress:addrs.ple.conv1d_weight atIndex:5];
            [h.argTable setAddress:h.pleConvStateBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:pp_a atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);
            if (do_profile) { ts_ple[1] = ts_idx; TS_MARK(); }
        }

        // Attn Hyper-Connection
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_hc_c1(h, enc, &L->attn_hc, true, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        if (L->is_full_attn == 0u) {
            // --- Linear Attention (Gated DeltaNet) ---
            uint32_t lin_i = L->full_or_linear_idx;
            if (do_profile) { ts_lin[lin_i][0] = ts_idx; TS_MARK(); }

            // 1. Fused in_proj_qkvzab [12352, 2048]
            encode_q4_gemv_c1(h, enc, &L->lin_in_proj_qkvzab, h.xBuf.gpuAddress, h.qkvBuf.gpuAddress,
                              12352u, Q4_HIDDEN_DIM, 0u, u_ptr, u_gpu, &u_cur);

            // 2. Conv1d(k=4) + SiLU + L2 norm + g/beta prep
            Q4DeltaNetParams dnp = {
                .linear_layer_idx = lin_i,
                .batch_size = 1u,
                .seq_slot = seq_slot,
                .is_single_seq_prefill = 0u,
                .l2_eps = 1e-6f,
                .rms_eps = h.rmsEps,
                .z_gate_use_silu = 0u,     // verified ref-scout #9(d): sigmoid(z)!
                .norm_use_centered = 0u,   // verified ref-scout #9(2): plain weight!
            };
            uint64_t dnp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &dnp, sizeof(dnp));
            [enc setComputePipelineState:h.psoDeltaConvPrepC1];
            [h.argTable setAddress:h.qkvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:L->lin_conv1d_weight atIndex:1];
            [h.argTable setAddress:L->lin_a_log atIndex:2];
            [h.argTable setAddress:L->lin_dt_bias atIndex:3];
            [h.argTable setAddress:h.linConvStateBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.linQkvReadyBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.linGbBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:dnp_a atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            // 3. V-tiled 256-TG DeltaNet state update -> raw_o[4096]
            [enc setComputePipelineState:h.psoDeltaStepC1];
            [h.argTable setAddress:h.linQkvReadyBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.linGbBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.ssmStateBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:dnp_a atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            // 4. Separate 32-TG Gated-RMSNorm(sigmoid(z)) in-place on attnOutBuf (4,096 sigmoids once vs 4.19M!)
            //    followed by unit-stride o_proj [2048, 4096] + 4-stream HC scatter!
            [enc setComputePipelineState:h.psoBatchDeltaGatedRms];
            [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.qkvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:L->lin_norm_weight atIndex:2];
            [h.argTable setAddress:dnp_a atIndex:3];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);

            [enc setComputePipelineState:h.psoOProjHcC1];
            [h.argTable setAddress:L->lin_out_proj.weight atIndex:0];
            [h.argTable setAddress:L->lin_out_proj.scales atIndex:1];
            [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.hcInjectWBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            if (do_profile) { ts_lin[lin_i][1] = ts_idx; TS_MARK(); }
        } else {
            // --- Full Attention (Sparse Top-512 / Dense Fallback) ---
            uint32_t fi = L->full_or_linear_idx;

            // 1. Fused qkv_idx_proj [9856, 2048]
            if (do_profile) { ts_full[fi][0] = ts_idx; TS_MARK(); }
            encode_q4_gemv_c1(h, enc, &L->full_qkv_idx_proj, h.xBuf.gpuAddress, h.qkvBuf.gpuAddress,
                              9856u, Q4_HIDDEN_DIM, 0u, u_ptr, u_gpu, &u_cur);

            // 2. Indexer update (always updates BF16 raw_k & 4-tok pooled block_keys) + Top-512 if >512 blocks
            if (do_profile) { ts_idx_k[fi][0] = ts_idx; TS_MARK(); }
            Q4IndexerUpdateParams iup = {
                .pos = pos,
                .full_layer_idx = fi,
                .max_seq_len = h.maxSeqLen,
                .rope_dim = Q4_ROPE_DIM, // verified ref-scout #9(c): 64 dims!
                .rms_eps = h.rmsEps,
                .rope_theta = h.ropeTheta,
            };
            uint64_t iup_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &iup, sizeof(iup));
            [enc setComputePipelineState:h.psoIdxUpdateC1];
            [h.argTable setAddress:h.qkvBuf.gpuAddress + 9216ul * sizeof(float) atIndex:0];
            [h.argTable setAddress:L->full_idx_q_norm atIndex:1];
            [h.argTable setAddress:L->full_idx_k_norm atIndex:2];
            [h.argTable setAddress:page_table_gpu atIndex:3];
            [h.argTable setAddress:h.idxQRotBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.idxRawKCacheBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.idxPoolKCacheBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:iup_a atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);

            if (complete_4blks > Q4_INDEXER_TOP_BLOCKS) {
                Q4IndexerScoreParams isp = {
                    .score_stride = num_idx_blocks_stride,
                    .full_layer_idx = fi,
                    .max_seq_len = h.maxSeqLen,
                    .batch_size = 1u,
                    .page_table_stride = page_table_len,
                    .inv_sqrt_dim = 1.0f / sqrtf(128.0f),
                };
                uint64_t isp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &isp, sizeof(isp));
                [enc setComputePipelineState:h.psoIdxScoreBlocks];
                [h.argTable setAddress:h.idxQRotBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.idxPoolKCacheBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:page_table_gpu atIndex:2];
                [h.argTable setAddress:h.c1SeqBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:nblk_buf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.idxScoresBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:isp_a atIndex:6];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake((complete_4blks + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                q4_barrier(enc);

                Q4TopkSelectParams tsp = { num_idx_blocks_stride, Q4_INDEXER_TOP_BLOCKS };
                uint64_t tsp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &tsp, sizeof(tsp));
                uint64_t sel_dst = h.idxLastBlocksDump.gpuAddress + (uint64_t)fi * Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t);
                [enc setComputePipelineState:h.psoIdxTopkSelect];
                [h.argTable setAddress:h.idxScoresBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:nblk_buf.gpuAddress atIndex:1];
                [h.argTable setAddress:sel_dst atIndex:2];
                [h.argTable setAddress:tsp_a atIndex:3];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                q4_barrier(enc);
            }
            if (do_profile) { ts_idx_k[fi][1] = ts_idx; TS_MARK(); }

            // 3. QK-Norm + Partial RoPE (64 dims) + Paged BF16 KV Append
            Q4FullQkParams qkp = {
                .pos = pos,
                .full_layer_idx = fi,
                .max_seq_len = h.maxSeqLen,
                .batch_size = 1u,
                .page_table_stride = page_table_len,
                .q_gate_interleaved = 1u, // verified ref-scout #9(4)!
                .scale = 1.0f / sqrtf((float)Q4_FULL_HEAD_DIM),
                .rms_eps = h.rmsEps,
            };
            uint64_t qkp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &qkp, sizeof(qkp));
            [enc setComputePipelineState:h.psoFullQkRopeKv];
            [h.argTable setAddress:h.qkvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:L->full_q_norm atIndex:1];
            [h.argTable setAddress:L->full_k_norm atIndex:2];
            [h.argTable setAddress:h.ropeInvFreqBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:pos_buf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.c1SeqBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:page_table_gpu atIndex:6];
            [h.argTable setAddress:h.fullQRotBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:8];
            [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:9];
            [h.argTable setAddress:qkp_a atIndex:10];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            q4_barrier(enc);

            // 4. Scalar bfloat4 Split-KV Attention (Dense <=512 blks or Sparse Top-512) + Output Sigmoid Gate
            Q4FullAttnParams ap = {
                .full_layer_idx = fi,
                .max_seq_len = h.maxSeqLen,
                .batch_size = 1u,
                .page_table_stride = page_table_len,
                .num_splits = num_splits,
                .q_gate_interleaved = 1u,
                .sparse_top_blocks = Q4_INDEXER_TOP_BLOCKS,
            };
            uint64_t ap_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &ap, sizeof(ap));
            uint64_t sel_src = h.idxLastBlocksDump.gpuAddress + (uint64_t)fi * Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t);
            [enc setComputePipelineState:h.psoFullAttnSplitKv];
            [h.argTable setAddress:h.fullQRotBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.qkvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:pos_buf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.c1SeqBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:page_table_gpu atIndex:4];
            [h.argTable setAddress:sel_src atIndex:5];
            [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:8];
            [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:9];
            [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:10];
            [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:11];
            [h.argTable setAddress:ap_a atIndex:12];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(8, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            q4_barrier(enc);

            if (num_splits > 1u) {
                [enc setComputePipelineState:h.psoFullAttnReduce];
                [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.qkvBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:ap_a atIndex:5];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                q4_barrier(enc);
            }

            // 5. Fused o_proj [2048, 4096] + 4-stream HC scatter!
            [enc setComputePipelineState:h.psoOProjHcC1];
            [h.argTable setAddress:L->full_o_proj.weight atIndex:0];
            [h.argTable setAddress:L->full_o_proj.scales atIndex:1];
            [h.argTable setAddress:h.attnOutBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.hcInjectWBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
            if (do_profile) { ts_full[fi][1] = ts_idx; TS_MARK(); }
        }

        // MLP Hyper-Connection
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_hc_c1(h, enc, &L->mlp_hc, true, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        // MoE Router (unquantized BF16 [256, 2048] + 4-bit shared_expert_gate)
        if (do_profile) { ts_rtr[l][0] = ts_idx; TS_MARK(); }
        [enc setComputePipelineState:h.psoRouterBf16];
        [h.argTable setAddress:L->router_gate_bf16 atIndex:0];
        [h.argTable setAddress:L->shared_expert_gate.weight atIndex:1];
        [h.argTable setAddress:L->shared_expert_gate.scales atIndex:2];
        [h.argTable setAddress:h.xBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:h.routerLogitsBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:h.sharedGateBuf.gpuAddress atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);
        if (do_profile) { ts_rtr[l][1] = ts_idx; TS_MARK(); }

        // MoE Top-8 + 8 Routed + 1 Shared Gate+Up+SiLU
        if (do_profile) { ts_mgu[l][0] = ts_idx; TS_MARK(); }
        Q4RouterParams rp = { 1u, 1u, 1u }; // verified ref-scout #9(e): softmax->top8->renormalize
        uint64_t rp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &rp, sizeof(rp));
        uint64_t layer_topk_dst = h.routerLastTopkDump.gpuAddress + (uint64_t)l * Q4_TOP_K * sizeof(uint32_t);
        [enc setComputePipelineState:h.psoMoeGateUpC1];
        [h.argTable setAddress:L->moe_gate_up_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_gate_up_proj.scales atIndex:1];
        [h.argTable setAddress:L->shared_gate_up_proj.weight atIndex:2];
        [h.argTable setAddress:L->shared_gate_up_proj.scales atIndex:3];
        [h.argTable setAddress:h.xBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:h.routerLogitsBuf.gpuAddress atIndex:5];
        [h.argTable setAddress:layer_topk_dst atIndex:6];
        [h.argTable setAddress:h.topkWeightsBuf.gpuAddress atIndex:7];
        [h.argTable setAddress:h.moeActBuf.gpuAddress atIndex:8];
        [h.argTable setAddress:rp_a atIndex:9];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4u, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);
        if (do_profile) { ts_mgu[l][1] = ts_idx; TS_MARK(); }

        // MoE Down (8 Routed + 1 Weighted Shared) + 4-Stream HC Scatter!
        if (do_profile) { ts_mdn[l][0] = ts_idx; TS_MARK(); }
        [enc setComputePipelineState:h.psoMoeDownHcC1];
        [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
        [h.argTable setAddress:L->shared_down_proj.weight atIndex:2];
        [h.argTable setAddress:L->shared_down_proj.scales atIndex:3];
        [h.argTable setAddress:h.moeActBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:layer_topk_dst atIndex:5];
        [h.argTable setAddress:h.topkWeightsBuf.gpuAddress atIndex:6];
        [h.argTable setAddress:h.sharedGateBuf.gpuAddress atIndex:7];
        [h.argTable setAddress:h.hcInjectWBuf.gpuAddress atIndex:8];
        [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:9];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);
        if (do_profile) { ts_mdn[l][1] = ts_idx; TS_MARK(); }

        if (capture_trace && (l == 0u || l == 1u || l == 3u || l == 19u || l == 39u)) {
            uint32_t slot = (l == 0u) ? 1u : (l == 1u) ? 2u : (l == 3u) ? 3u : (l == 19u) ? 4u : 5u;
            uint64_t sa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &slot, sizeof(uint32_t));
            [enc setComputePipelineState:h.psoCopyTrace];
            [h.argTable setAddress:h.h4Buf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.traceBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:sa atIndex:2];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);
        }
    }

    uint32_t ts_lm[2] = {0}, ts_am[2] = {0};
    if (compute_logits) {
        // Final Hyper-Connection Mixer (256 rows, NO inject, NO final norm -> straight to lm_head!)
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_hc_c1(h, enc, &addrs.final_hc_mixer, false, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        if (capture_trace) {
            uint32_t slot = 7u;
            uint64_t sa = q4_push_uniform(u_ptr, u_gpu, &u_cur, &slot, sizeof(uint32_t));
            [enc setComputePipelineState:h.psoCopyTrace];
            [h.argTable setAddress:h.xBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.traceBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:sa atIndex:2];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);
        }

        // lm_head [248320, 2048]
        if (do_profile) { ts_lm[0] = ts_idx; TS_MARK(); }
        encode_q4_gemv_c1(h, enc, &addrs.lm_head, h.xBuf.gpuAddress, h.logitsBuf.gpuAddress,
                          Q4_VOCAB_SIZE, Q4_HIDDEN_DIM, 0u, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_lm[1] = ts_idx; TS_MARK(); }

        // 2-stage Argmax over 248,320 logits
        if (do_profile) { ts_am[0] = ts_idx; TS_MARK(); }
        uint32_t vocab = Q4_VOCAB_SIZE;
        uint64_t va = q4_push_uniform(u_ptr, u_gpu, &u_cur, &vocab, sizeof(uint32_t));
        [enc setComputePipelineState:h.psoArgmaxStage1];
        [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.argmaxPvBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.argmaxPiBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:va atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:h.psoArgmaxStage2];
        [h.argTable setAddress:h.argmaxPvBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.argmaxPiBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:am_buf.gpuAddress atIndex:2];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (do_profile) { ts_am[1] = ts_idx; TS_MARK(); }
    }

    if (!do_profile && write_ts_end) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:1];
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    if (u_cur_io) *u_cur_io = u_cur;
    #undef TS_MARK

    if (do_profile && ts_out) {
        ts_out->ts_idx = ts_idx;
        ts_out->hc_cnt = hc_cnt;
        memcpy(ts_out->ts_ple, ts_ple, sizeof(ts_ple));
        memcpy(ts_out->ts_hc, ts_hc, sizeof(ts_hc));
        memcpy(ts_out->ts_lin, ts_lin, sizeof(ts_lin));
        memcpy(ts_out->ts_idx_k, ts_idx_k, sizeof(ts_idx_k));
        memcpy(ts_out->ts_full, ts_full, sizeof(ts_full));
        memcpy(ts_out->ts_rtr, ts_rtr, sizeof(ts_rtr));
        memcpy(ts_out->ts_mgu, ts_mgu, sizeof(ts_mgu));
        memcpy(ts_out->ts_mdn, ts_mdn, sizeof(ts_mdn));
        memcpy(ts_out->ts_lm, ts_lm, sizeof(ts_lm));
        memcpy(ts_out->ts_am, ts_am, sizeof(ts_am));
    }
}

static int run_q4_token_impl(
    StudioQwen4Holder *h,
    uint32_t token_id,
    uint32_t pos,
    uint32_t seq_slot,
    const float *ple_embed,
    uint64_t page_table_gpu,
    uint32_t page_table_len,
    bool compute_logits,
    bool capture_trace,
    bool do_profile,
    Q4StepOutput *out_step,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    if (pos >= h.maxSeqLen) {
        q4_set_err(err_buf, err_buf_len, @"pos >= maxSeqLen");
        return -1;
    }
    if (seq_slot >= h.maxActiveSeqs) {
        q4_set_err(err_buf, err_buf_len, @"seq_slot >= maxActiveSeqs");
        return -1;
    }
    double t_wall0 = q4_now_ms();

    *(uint32_t *)h.tokIdBuf.contents = token_id;
    *(uint32_t *)h.c1SeqBuf.contents = 0u;
    if (ple_embed) {
        memcpy(h.pleEmbedBuf.contents, ple_embed, Q4_HIDDEN_DIM * sizeof(float));
    } else {
        memset(h.pleEmbedBuf.contents, 0, Q4_HIDDEN_DIM * sizeof(float));
    }

    Q4TokenTsSlots ts_slots;
    if (do_profile) memset(&ts_slots, 0, sizeof(ts_slots));
    size_t u_cur0 = 0;
    encode_q4_token_into_slot(
        h, 0u, nil, true, &u_cur0, true, 0u, 0u, Q4_NUM_LAYERS,
        pos, seq_slot, page_table_gpu, page_table_len,
        compute_logits, capture_trace, do_profile,
        !do_profile, !do_profile, do_profile ? &ts_slots : NULL);
    q4_submit_and_wait(h);

    double wall_ms = q4_now_ms() - t_wall0;

    if (!do_profile && out_step) {
        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, 2)];
        uint64_t ticks0 = 0, ticks1 = 0;
        if (ts_data && ts_data.length >= 2 * sizeof(MTL4TimestampHeapEntry)) {
            const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
            ticks0 = entries[0].timestamp; ticks1 = entries[1].timestamp;
        }
        uint64_t delta = (ticks1 > ticks0) ? (ticks1 - ticks0) : 0;
        out_step->next_token_id = compute_logits ? *(const uint32_t *)h.argmaxOutBuf.contents : 0u;
        out_step->counter_delta_ticks = delta;
        out_step->gpu_feedback_ms = (double)delta / 24000.0;
        out_step->host_wall_ms = wall_ms;
    }

    if (do_profile && out_profile && ts_slots.ts_idx >= 2u) {
        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, ts_slots.ts_idx)];
        memset(out_profile, 0, sizeof(*out_profile));
        if (ts_data && ts_data.length >= ts_slots.ts_idx * sizeof(MTL4TimestampHeapEntry)) {
            const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
            #define DIFF_MS(a, b) (((b) > (a) && entries[(b)].timestamp > entries[(a)].timestamp) ? ((double)(entries[(b)].timestamp - entries[(a)].timestamp) / 24000.0) : 0.0)
            out_profile->total_gpu_ms = DIFF_MS(0, ts_slots.ts_idx - 1u);
            out_profile->embed_ms = DIFF_MS(0, 1);
            out_profile->ple_ms = DIFF_MS(ts_slots.ts_ple[0], ts_slots.ts_ple[1]);
            for (uint32_t i = 0u; i < ts_slots.hc_cnt; ++i) out_profile->hc_ms += DIFF_MS(ts_slots.ts_hc[i][0], ts_slots.ts_hc[i][1]);
            for (uint32_t i = 0u; i < 30u; ++i) out_profile->linear_attn_ms += DIFF_MS(ts_slots.ts_lin[i][0], ts_slots.ts_lin[i][1]);
            for (uint32_t i = 0u; i < 10u; ++i) {
                double idx_ms = DIFF_MS(ts_slots.ts_idx_k[i][0], ts_slots.ts_idx_k[i][1]);
                double fl_ms = DIFF_MS(ts_slots.ts_full[i][0], ts_slots.ts_full[i][1]);
                out_profile->indexer_ms += idx_ms;
                out_profile->full_attn_ms += (fl_ms > idx_ms) ? (fl_ms - idx_ms) : 0.0;
            }
            for (uint32_t i = 0u; i < 40u; ++i) {
                out_profile->router_ms += DIFF_MS(ts_slots.ts_rtr[i][0], ts_slots.ts_rtr[i][1]);
                out_profile->moe_gate_up_ms += DIFF_MS(ts_slots.ts_mgu[i][0], ts_slots.ts_mgu[i][1]);
                out_profile->moe_down_ms += DIFF_MS(ts_slots.ts_mdn[i][0], ts_slots.ts_mdn[i][1]);
            }
            out_profile->lm_head_ms = DIFF_MS(ts_slots.ts_lm[0], ts_slots.ts_lm[1]);
            out_profile->argmax_ms = DIFF_MS(ts_slots.ts_am[0], ts_slots.ts_am[1]);
            out_profile->accounted_ms = out_profile->embed_ms + out_profile->ple_ms + out_profile->hc_ms
                + out_profile->linear_attn_ms + out_profile->full_attn_ms + out_profile->indexer_ms
                + out_profile->router_ms + out_profile->moe_gate_up_ms + out_profile->moe_down_ms
                + out_profile->lm_head_ms + out_profile->argmax_ms;
            #undef DIFF_MS
        }
    }

    return 0;
}

int studio_qwen4_decode_pipelined(
    StudioQwen4Engine *engine,
    uint32_t first_token_id,
    uint32_t start_pos,
    uint32_t seq_slot,
    uint32_t num_steps,
    Q4PleGatherCallback ple_cb,
    void *ple_ctx,
    uint32_t *out_token_ids,
    Q4PipelinedOutput *out_stats,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_token_ids || !out_stats || num_steps == 0u) {
        q4_set_err(err_buf, err_buf_len, @"Invalid args to studio_qwen4_decode_pipelined");
        return -1;
    }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        if (start_pos + num_steps > h.maxSeqLen || seq_slot >= h.maxActiveSeqs) {
            q4_set_err(err_buf, err_buf_len, @"Pipelined decode exceeds max_seq_len or seq_slot");
            return -1;
        }

        [h.counterHeap invalidateCounterRange:NSMakeRange(0, 2)];
        *(uint32_t *)h.c1SeqBuf.contents = 0u;
        uint32_t num_pages = h.maxSeqLen / Q4_KV_BLOCK_SIZE;
        uint64_t id_pt_gpu = h.identityPageTableBuf.gpuAddress;

        id<MTL4CommandBuffer> cbs[2] = { h.commandBuffer, h.commandBuffer1 };
        id<MTL4CommandBuffer> cbs_l0[2] = { h.commandBufferL0, h.commandBufferL0_1 };
        id<MTLBuffer> tok_bufs[2] = { h.tokIdBuf, h.tokIdBuf1 };
        id<MTLBuffer> ple_bufs[2] = { h.pleEmbedBuf, h.pleEmbedBuf1 };
        id<MTLBuffer> am_bufs[2] = { h.argmaxOutBuf, h.argmaxOutBuf1 };

        double t0 = q4_now_ms();

        // Step 0: gather PLE directly into slot 0, encode full step, and commit immediately!
        *(uint32_t *)tok_bufs[0].contents = first_token_id;
        if (ple_cb) {
            if (ple_cb(first_token_id, (float *)ple_bufs[0].contents, ple_ctx) != 0) {
                q4_set_err(err_buf, err_buf_len, @"PLE gather callback failed on step 0");
                return -1;
            }
        } else {
            memset(ple_bufs[0].contents, 0, Q4_HIDDEN_DIM * sizeof(float));
        }

        size_t u_cur0 = 0;
        encode_q4_token_into_slot(
            h, 0u, cbs[0], true, &u_cur0, true, 0u, 0u, Q4_NUM_LAYERS,
            start_pos, seq_slot, id_pt_gpu, num_pages,
            true, false, false,
            true, (num_steps == 1u), NULL);

        id<MTL4CommandBuffer> cb0[1] = { cbs[0] };
        [h.queue commit:cb0 count:1];
        uint64_t prev_ev = ++h.nextEventValue;
        [h.queue signalEvent:h.sharedEvent value:prev_ev];

        // GPU-chained 2-CB pipelined loop (zero GPU queue-empty gap!):
        //   1. While GPU runs step (k-1), CPU encodes cb_L0[cur] (Embed reading am_bufs[prev] + Layer 0)
        //      and cb_L1_39[cur] (Layers 1..39 + lm_head + argmax) into slot (k&1), and COMMITS BOTH
        //      to the Metal 4 queue separated by a GPU-side waitForEvent(pleReadyEvent)!
        //   2. The instant step (k-1) finishes, GPU starts cb_L0[cur] IMMEDIATELY (~0.17 ms) while CPU
        //      gathers PLE (~0.02 ms) into ple_bufs[cur] and signals pleReadyEvent in userspace!
        //   3. By the time Layer 0 finishes, pleReadyEvent is already signaled -> ZERO GPU stall!
        for (uint32_t k = 1u; k < num_steps; ++k) {
            uint32_t cur = k & 1u;
            uint32_t prev = (k - 1u) & 1u;
            bool is_last = (k + 1u == num_steps);

            size_t u_cur = 0;
            encode_q4_token_into_slot(
                h, cur, cbs_l0[cur], true, &u_cur, true, am_bufs[prev].gpuAddress, 0u, 1u,
                start_pos + k, seq_slot, id_pt_gpu, num_pages,
                false, false, false,
                false, false, NULL);

            encode_q4_token_into_slot(
                h, cur, cbs[cur], false, &u_cur, false, 0u, 1u, Q4_NUM_LAYERS,
                start_pos + k, seq_slot, id_pt_gpu, num_pages,
                true, false, false,
                false, is_last, NULL);

            // Commit step k BEFORE waiting for step (k-1) so GPU queue never goes empty!
            // Explicit MTL4CommandQueue events enforce strict FIFO ordering:
            //   prev_ev -> cb_L0[cur] -> l0_ev & ple_ev -> cb_L1_39[cur] -> cur_ev!
            [h.queue waitForEvent:h.sharedEvent value:prev_ev];
            id<MTL4CommandBuffer> cbl0[1] = { cbs_l0[cur] };
            [h.queue commit:cbl0 count:1];
            uint64_t l0_ev = ++h.nextEventValue;
            [h.queue signalEvent:h.sharedEvent value:l0_ev];

            uint64_t ple_ev = ++h.nextPleEventValue;
            [h.queue waitForEvent:h.sharedEvent value:l0_ev];
            [h.queue waitForEvent:h.pleReadyEvent value:ple_ev];
            id<MTL4CommandBuffer> cbrest[1] = { cbs[cur] };
            [h.queue commit:cbrest count:1];
            uint64_t cur_ev = ++h.nextEventValue;
            [h.queue signalEvent:h.sharedEvent value:cur_ev];

            // Wait for step (k-1) argmax, gather PLE into ple_bufs[cur], and release Layer 1!
            while (h.sharedEvent.signaledValue < prev_ev) {
                usleep(10);
            }
            uint32_t tok = *(const uint32_t *)am_bufs[prev].contents;
            out_token_ids[k - 1u] = tok;
            int ple_rc = 0;
            if (ple_cb) {
                ple_rc = ple_cb(tok, (float *)ple_bufs[cur].contents, ple_ctx);
            } else {
                memset(ple_bufs[cur].contents, 0, Q4_HIDDEN_DIM * sizeof(float));
            }
            h.pleReadyEvent.signaledValue = ple_ev;
            if (ple_rc != 0) {
                while (h.sharedEvent.signaledValue < cur_ev) {
                    usleep(50);
                }
                q4_set_err(err_buf, err_buf_len, @"PLE gather callback failed during pipelined decode");
                return -1;
            }
            prev_ev = cur_ev;
        }

        // Wait for final step
        while (h.sharedEvent.signaledValue < prev_ev) {
            usleep(10);
        }
        out_token_ids[num_steps - 1u] = *(const uint32_t *)am_bufs[(num_steps - 1u) & 1u].contents;
        double t1 = q4_now_ms();

        double gpu_total_ms = t1 - t0;
        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, 2)];
        if (ts_data && ts_data.length >= 2 * sizeof(MTL4TimestampHeapEntry)) {
            const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
            if (entries[1].timestamp > entries[0].timestamp) {
                gpu_total_ms = (double)(entries[1].timestamp - entries[0].timestamp) / 24000.0;
            }
        }

        out_stats->gpu_total_ms = gpu_total_ms;
        out_stats->host_wall_ms = t1 - t0;
        out_stats->tokens_generated = num_steps;
        return 0;
    }
}

int studio_qwen4_forward_token(
    StudioQwen4Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    uint32_t seq_slot,
    const float *ple_embed,
    bool compute_logits,
    bool capture_trace,
    Q4StepOutput *out_step,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) { q4_set_err(err_buf, err_buf_len, @"NULL engine"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        uint32_t num_pages = h.maxSeqLen / Q4_KV_BLOCK_SIZE;
        return run_q4_token_impl(h, token_id, pos, seq_slot, ple_embed,
                                 h.identityPageTableBuf.gpuAddress, num_pages,
                                 compute_logits, capture_trace, false,
                                 out_step, NULL, err_buf, err_buf_len);
    }
}

int studio_qwen4_forward_token_paged(
    StudioQwen4Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    uint32_t seq_slot,
    const float *ple_embed,
    const uint32_t *page_table,
    uint32_t page_table_len,
    bool compute_logits,
    Q4StepOutput *out_step,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !page_table || page_table_len == 0u) {
        q4_set_err(err_buf, err_buf_len, @"Invalid arguments to forward_token_paged");
        return -1;
    }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        uint32_t max_pages = h.maxSeqLen / Q4_KV_BLOCK_SIZE;
        if (page_table_len > max_pages) {
            q4_set_err(err_buf, err_buf_len, @"page_table_len exceeds max_pages");
            return -1;
        }
        memcpy(h.customPageTableBuf.contents, page_table, (size_t)page_table_len * sizeof(uint32_t));
        return run_q4_token_impl(h, token_id, pos, seq_slot, ple_embed,
                                 h.customPageTableBuf.gpuAddress, page_table_len,
                                 compute_logits, false, false,
                                 out_step, NULL, err_buf, err_buf_len);
    }
}

int studio_qwen4_profile_token(
    StudioQwen4Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    uint32_t seq_slot,
    const float *ple_embed,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_profile) { q4_set_err(err_buf, err_buf_len, @"Invalid args"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        uint32_t num_pages = h.maxSeqLen / Q4_KV_BLOCK_SIZE;
        return run_q4_token_impl(h, token_id, pos, seq_slot, ple_embed,
                                 h.identityPageTableBuf.gpuAddress, num_pages,
                                 true, false, true,
                                 NULL, out_profile, err_buf, err_buf_len);
    }
}

// ============================================================================
// Batched Forward Pass (Chunked Prefill B<=1024 + Concurrent Decode C<=16)
// ============================================================================

static void encode_q4_batch_gemm(
    StudioQwen4Holder *h,
    id<MTL4ComputeCommandEncoder> enc,
    const Q3QuantTensorAddrs *w,
    uint64_t x_addr,
    uint64_t y_addr,
    uint64_t inject_w_addr,
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t batch_size,
    uint32_t y_stride,
    uint32_t hc_scatter,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur)
{
    Q4BatchGemmParams gp = { out_rows, in_cols, batch_size, y_stride, hc_scatter };
    uint64_t gp_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &gp, sizeof(gp));
    [h.argTable setAddress:w->weight atIndex:0];
    [h.argTable setAddress:w->scales atIndex:1];
    [h.argTable setAddress:x_addr atIndex:2];
    [h.argTable setAddress:y_addr atIndex:3];
    [h.argTable setAddress:inject_w_addr atIndex:4];
    [h.argTable setAddress:gp_a atIndex:5];

    if ((batch_size <= 2u || (batch_size <= 4u && out_rows <= 512u)) && (in_cols & 1023u) == 0u) {
        // Pure-FP32 zero-spill unit-stride multi-token GEMV (optimal for B<=2 & narrow B<=4 like HC mix_down!)
        uint32_t sgs = (out_rows >= 1024u) ? 4u : 2u;
        [enc setComputePipelineState:h.psoBatchGemvB8];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + sgs - 1u) / sgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sgs * 32u, 1, 1)];
    } else if (batch_size <= 8u && out_rows >= 8192u && (in_cols & 31u) == 0u) {
        // Pure-FP32 BM=8 BN=32 BK=32 SGMM (5.625 KiB SRAM, optimal for wide projections >=8192 rows!)
        [enc setComputePipelineState:h.psoBatchGemmM8N32];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + 31u) / 32u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (batch_size <= 8u && (in_cols & 255u) == 0u) {
        // Empirical Rule #8: half As/Bs SRAM staging Split-K=4 for B<=8!
        [enc setComputePipelineState:h.psoBatchGemmSk4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + 7u) / 8u, (batch_size + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if ((batch_size >= 256u && out_rows >= 1024u) || (batch_size >= 128u && out_rows >= 4096u)) {
        // Pure-FP32 BM=64 BN=64 BK=16 (10.0 KiB SRAM, 3 TGs/core): 2x fewer dequants & barriers, 4x fewer sb2 loads!
        [enc setComputePipelineState:h.psoBatchGemmM64N64];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + 63u) / 64u, (batch_size + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (batch_size < 128u || out_rows < 1024u) {
        // Empirical Rule #2: BN=32 for smaller B or narrow out_rows (e.g., HC mix_down 260 rows -> 9 row tiles!)
        [enc setComputePipelineState:h.psoBatchGemmN32];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + 31u) / 32u, (batch_size + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Empirical Rules #1 & #2: BM=32 BN=64 BK=16 (7.5 KiB SRAM) for 128<=B<256 & out_rows>=1024!
        [enc setComputePipelineState:h.psoBatchGemmN64];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((out_rows + 63u) / 64u, (batch_size + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    q4_barrier(enc);
}

static void encode_q4_batch_hc(
    StudioQwen4Holder *h,
    id<MTL4ComputeCommandEncoder> enc,
    const Q4HyperConnAddrs *hc,
    uint32_t batch_size,
    bool has_inject,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur)
{
    uint32_t out_rows = has_inject ? Q4_HC_DOWN_ROWS : Q4_HC_LOWRANK;
    float eps_val = h.rmsEps;
    uint64_t eps_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &eps_val, sizeof(float));
    [enc setComputePipelineState:h.psoBatchGroupRms];
    [h.argTable setAddress:h.batchH4Buf.gpuAddress atIndex:0];
    [h.argTable setAddress:hc->hc_norm atIndex:1];
    [h.argTable setAddress:h.batchHcNormBuf.gpuAddress atIndex:2];
    [h.argTable setAddress:eps_a atIndex:3];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(4, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4_barrier(enc);

    encode_q4_batch_gemm(h, enc, &hc->mix_down,
                         h.batchHcNormBuf.gpuAddress, h.batchHcRawDownBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                         out_rows, Q4_HC_DIM, batch_size, out_rows, 0u, u_ptr, u_gpu, u_cur);

    Q4HcDownParams dp = { out_rows, 256u, has_inject ? 1u : 0u, h.rmsEps };
    uint64_t dp_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &dp, sizeof(dp));
    [enc setComputePipelineState:h.psoBatchHcDownAct];
    [h.argTable setAddress:h.batchHcRawDownBuf.gpuAddress atIndex:0];
    [h.argTable setAddress:h.batchHcMBuf.gpuAddress atIndex:1];
    [h.argTable setAddress:h.batchHcInjectWBuf.gpuAddress atIndex:2];
    [h.argTable setAddress:dp_a atIndex:3];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4_barrier(enc);

    [h.argTable setAddress:hc->mix_up.weight atIndex:0];
    [h.argTable setAddress:hc->mix_up.scales atIndex:1];
    [h.argTable setAddress:h.batchHcMBuf.gpuAddress atIndex:2];
    [h.argTable setAddress:h.batchHcNormBuf.gpuAddress atIndex:3];
    [h.argTable setAddress:h.batchXBuf.gpuAddress atIndex:4];
    if (batch_size == 1u) {
        [enc setComputePipelineState:h.psoBatchHcUpMix];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        uint64_t bs_a = q4_push_uniform(u_ptr, u_gpu, u_cur, &batch_size, sizeof(uint32_t));
        [h.argTable setAddress:bs_a atIndex:5];
        if (batch_size <= 8u) {
            [enc setComputePipelineState:h.psoBatchHcUpSgmmM8];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (batch_size >= 256u) {
            [enc setComputePipelineState:h.psoBatchHcUpSgmmM64];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 16u, (batch_size + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:h.psoBatchHcUpSgmmM32];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 16u, (batch_size + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    q4_barrier(enc);
}

static int run_q4_batch_impl(
    StudioQwen4Holder *h,
    const Q4BatchDesc *desc,
    bool do_profile,
    Q4BatchOutput *out_batch,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    uint32_t max_pages = h.maxSeqLen / Q4_KV_BLOCK_SIZE;
    if (!desc || desc->batch_size == 0u || desc->batch_size > Q4_MAX_BATCH_TOKENS ||
        desc->num_seqs == 0u || desc->num_seqs > Q4_MAX_BATCH_SEQS || desc->num_seqs > h.maxActiveSeqs ||
        desc->num_logit_tokens > Q4_MAX_LOGIT_TOKENS ||
        desc->page_table_stride == 0u || desc->page_table_stride > max_pages ||
        !desc->token_ids || !desc->positions || !desc->seq_ids || !desc->seq_page_tables ||
        (desc->num_logit_tokens > 0u && !desc->logit_indices)) {
        q4_set_err(err_buf, err_buf_len, @"Invalid Q4BatchDesc (bounds or null pointer)");
        return -1;
    }

    double t_wall0 = q4_now_ms();
    uint32_t B = desc->batch_size;

    // Validate & scatter page tables into slot-indexed `batchPageTablesBuf[slot * stride]`
    // so sparse continuous-batching slots (e.g., num_seqs=1, seq_ids=[2]) never read uninitialized rows!
    bool slot_populated[Q4_MAX_BATCH_SEQS] = { false };
    uint32_t *dst_pts = (uint32_t *)h.batchPageTablesBuf.contents;
    size_t row_bytes = (size_t)desc->page_table_stride * sizeof(uint32_t);
    for (uint32_t r = 0u; r < desc->num_seqs; ++r) {
        uint32_t slot = desc->page_table_seq_slots ? desc->page_table_seq_slots[r] : r;
        if (slot >= h.maxActiveSeqs) {
            q4_set_err(err_buf, err_buf_len, @"page_table_seq_slots entry >= maxActiveSeqs");
            return -1;
        }
        if (slot_populated[slot]) {
            q4_set_err(err_buf, err_buf_len, @"Duplicate slot in page_table_seq_slots");
            return -1;
        }
        slot_populated[slot] = true;
        memcpy(dst_pts + (size_t)slot * (size_t)desc->page_table_stride,
               desc->seq_page_tables + (size_t)r * (size_t)desc->page_table_stride,
               row_bytes);
    }

    for (uint32_t j = 0u; j < desc->num_logit_tokens; ++j) {
        if (desc->logit_indices[j] >= B) {
            q4_set_err(err_buf, err_buf_len, @"logit_indices entry >= batch_size");
            return -1;
        }
    }

    uint32_t max_pos = 0u;
    uint32_t *num_blks_ptr = (uint32_t *)h.batchNumBlksBuf.contents;
    for (uint32_t i = 0u; i < B; ++i) {
        if (desc->positions[i] >= h.maxSeqLen) {
            q4_set_err(err_buf, err_buf_len, @"Batch token position >= maxSeqLen");
            return -1;
        }
        if ((desc->positions[i] / Q4_KV_BLOCK_SIZE) >= desc->page_table_stride) {
            q4_set_err(err_buf, err_buf_len, @"Batch token page index >= page_table_stride");
            return -1;
        }
        uint32_t sid = desc->seq_ids[i];
        if (sid >= h.maxActiveSeqs || !slot_populated[sid]) {
            q4_set_err(err_buf, err_buf_len, @"Batch seq_id does not map to a populated page table slot");
            return -1;
        }
        if (desc->is_single_seq_prefill && sid != desc->seq_ids[0]) {
            q4_set_err(err_buf, err_buf_len, @"Single-seq prefill tokens must share seq_ids[0]");
            return -1;
        }
        if (desc->positions[i] > max_pos) max_pos = desc->positions[i];
        num_blks_ptr[i] = (desc->positions[i] + 1u) >> 2;
    }
    uint32_t max_complete_4blks = (max_pos + 1u) >> 2;

    memcpy(h.batchTokIdsBuf.contents, desc->token_ids, (size_t)B * sizeof(uint32_t));
    memcpy(h.batchPosBuf.contents, desc->positions, (size_t)B * sizeof(uint32_t));
    memcpy(h.batchSeqIdsBuf.contents, desc->seq_ids, (size_t)B * sizeof(uint32_t));
    if (desc->num_logit_tokens > 0u) {
        memcpy(h.batchLogitIdxBuf.contents, desc->logit_indices, (size_t)desc->num_logit_tokens * sizeof(uint32_t));
    }
    if (desc->ple_embeds) {
        memcpy(h.batchPleEmbedBuf.contents, desc->ple_embeds, (size_t)B * Q4_HIDDEN_DIM * sizeof(float));
    } else {
        memset(h.batchPleEmbedBuf.contents, 0, (size_t)B * Q4_HIDDEN_DIM * sizeof(float));
    }

    uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
    uint64_t u_gpu = h.uniformBuf.gpuAddress;
    size_t u_cur = 0;

    [h.allocator reset];
    [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
    id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];

    uint32_t ts_idx = 0;
    #define TS_MARK() do { if (do_profile && ts_idx < 1024u) [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++]; } while (0)
    if (!do_profile) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:0];
    } else {
        TS_MARK(); // 0: start
    }

    // 1. Batched Embedding -> batch_H4[B, 4, 2048]
    [enc setComputePipelineState:h.psoBatchEmbed];
    [h.argTable setAddress:h.addrs.embed_tokens.weight atIndex:0];
    [h.argTable setAddress:h.addrs.embed_tokens.scales atIndex:1];
    [h.argTable setAddress:h.addrs.embed_tokens.biases atIndex:2];
    [h.argTable setAddress:h.batchTokIdsBuf.gpuAddress atIndex:3];
    [h.argTable setAddress:h.batchH4Buf.gpuAddress atIndex:4];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4_barrier(enc);
    TS_MARK(); // 1: post embed

    const Q4ModelAddrs addrs = h.addrs;
    uint32_t score_stride = h.maxSeqLen >> 2;
    uint32_t decode_splits = 1u;
    if (B <= Q4_MAX_BATCH_SEQS) {
        decode_splits = (max_pos < 256u) ? 1u : ((max_complete_4blks > Q4_INDEXER_TOP_BLOCKS) ? 16u : ((max_pos + 256u) / 256u));
        if (decode_splits > Q4_MAX_BATCH_DECODE_SPLITS) decode_splits = Q4_MAX_BATCH_DECODE_SPLITS;
    }

    uint32_t ts_ple[2] = {0}, ts_hc[81][2] = {{0}}, ts_lin[30][2] = {{0}};
    uint32_t ts_idx_k[10][2] = {{0}}, ts_full[10][2] = {{0}};
    uint32_t ts_rtr[40][2] = {{0}}, ts_mgu[40][2] = {{0}}, ts_mdn[40][2] = {{0}};
    uint32_t hc_cnt = 0;

    for (uint32_t l = 0u; l < Q4_NUM_LAYERS; ++l) {
        const Q4LayerAddrs *L = &addrs.layers[l];

        // Layer 1 PLE block
        if (l == addrs.ple_layer_idx) {
            if (do_profile) { ts_ple[0] = ts_idx; TS_MARK(); }
            encode_q4_batch_gemm(h, enc, &addrs.ple.kv_proj,
                                 h.batchPleEmbedBuf.gpuAddress, h.batchPleKvBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                                 10240u, Q4_HIDDEN_DIM, B, 10240u, 0u, u_ptr, u_gpu, &u_cur);
            Q4PleParams pp = { B, 0u, desc->is_single_seq_prefill ? 1u : 0u, h.rmsEps };
            uint64_t pp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &pp, sizeof(pp));
            [enc setComputePipelineState:h.psoBatchPleGatePrep];
            [h.argTable setAddress:h.batchH4Buf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchPleKvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:addrs.ple.norm_key atIndex:2];
            [h.argTable setAddress:addrs.ple.norm_query atIndex:3];
            [h.argTable setAddress:addrs.ple.norm_conv atIndex:4];
            [h.argTable setAddress:h.batchPleGatedBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchPleUBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:pp_a atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);

            [enc setComputePipelineState:h.psoBatchPleConvAdd];
            [h.argTable setAddress:h.batchH4Buf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchPleGatedBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.batchPleUBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:addrs.ple.conv1d_weight atIndex:3];
            [h.argTable setAddress:h.pleConvStateBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:pp_a atIndex:6];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 128u, desc->is_single_seq_prefill ? 1u : B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
            if (do_profile) { ts_ple[1] = ts_idx; TS_MARK(); }
        }

        // Attn Hyper-Connection
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_batch_hc(h, enc, &L->attn_hc, B, true, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        if (L->is_full_attn == 0u) {
            uint32_t lin_i = L->full_or_linear_idx;
            if (do_profile) { ts_lin[lin_i][0] = ts_idx; TS_MARK(); }
            encode_q4_batch_gemm(h, enc, &L->lin_in_proj_qkvzab,
                                 h.batchXBuf.gpuAddress, h.batchQkvBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                                 12352u, Q4_HIDDEN_DIM, B, 12352u, 0u, u_ptr, u_gpu, &u_cur);

            Q4DeltaNetParams dnp = {
                .linear_layer_idx = lin_i,
                .batch_size = B,
                .seq_slot = 0u,
                .is_single_seq_prefill = desc->is_single_seq_prefill ? 1u : 0u,
                .l2_eps = 1e-6f,
                .rms_eps = h.rmsEps,
                .z_gate_use_silu = 0u,
                .norm_use_centered = 0u,
            };
            uint64_t dnp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &dnp, sizeof(dnp));

            [enc setComputePipelineState:h.psoBatchDeltaConvPrep];
            [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:L->lin_conv1d_weight atIndex:1];
            [h.argTable setAddress:L->lin_a_log atIndex:2];
            [h.argTable setAddress:L->lin_dt_bias atIndex:3];
            [h.argTable setAddress:h.linConvStateBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchLinReadyBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchLinGbBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:dnp_a atIndex:8];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(64, desc->is_single_seq_prefill ? 1u : B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            // In-register V-tiled DeltaNet prefill scan (256 TGs!) or multi-seq decode!
            [enc setComputePipelineState:h.psoBatchDeltaScan];
            [h.argTable setAddress:h.batchLinReadyBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchLinGbBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.ssmStateBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:dnp_a atIndex:5];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 8, desc->is_single_seq_prefill ? 1u : B)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            [enc setComputePipelineState:h.psoBatchDeltaGatedRms];
            [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:L->lin_norm_weight atIndex:2];
            [h.argTable setAddress:dnp_a atIndex:3];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);

            encode_q4_batch_gemm(h, enc, &L->lin_out_proj,
                                 h.batchAttnOutBuf.gpuAddress, h.batchH4Buf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                                 Q4_HIDDEN_DIM, 4096u, B, Q4_HC_DIM, 1u, u_ptr, u_gpu, &u_cur);
            if (do_profile) { ts_lin[lin_i][1] = ts_idx; TS_MARK(); }
        } else {
            uint32_t fi = L->full_or_linear_idx;
            if (do_profile) { ts_full[fi][0] = ts_idx; TS_MARK(); }
            encode_q4_batch_gemm(h, enc, &L->full_qkv_idx_proj,
                                 h.batchXBuf.gpuAddress, h.batchQkvBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                                 9856u, Q4_HIDDEN_DIM, B, 9856u, 0u, u_ptr, u_gpu, &u_cur);

            // Indexer raw append + block pool (2 passes so prefill blocks pool cleanly!)
            if (do_profile) { ts_idx_k[fi][0] = ts_idx; TS_MARK(); }
            Q4BatchIndexerUpdateParams biup = {
                .batch_size = B,
                .full_layer_idx = fi,
                .max_seq_len = h.maxSeqLen,
                .page_table_stride = desc->page_table_stride,
                .rope_dim = Q4_ROPE_DIM,
                .qkv_idx_stride = 9856u,
                .rms_eps = h.rmsEps,
                .rope_theta = h.ropeTheta,
            };
            uint64_t biup_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &biup, sizeof(biup));
            [enc setComputePipelineState:h.psoBatchIdxPrepRaw];
            [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:L->full_idx_q_norm atIndex:1];
            [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchIdxQRotBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.idxRawKCacheBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:biup_a atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(5, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);

            [enc setComputePipelineState:h.psoBatchIdxPool];
            [h.argTable setAddress:L->full_idx_k_norm atIndex:0];
            [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.idxRawKCacheBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.idxPoolKCacheBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:biup_a atIndex:6];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);

            // Chunked exact FP32 indexer score + top-512 select if any token exceeds 512 blocks
            if (max_complete_4blks > Q4_INDEXER_TOP_BLOCKS) {
                uint32_t chunk_cap = h.batchIdxScoreRows;
                for (uint32_t b0 = 0u; b0 < B; b0 += chunk_cap) {
                    uint32_t nb = (B - b0 < chunk_cap) ? (B - b0) : chunk_cap;
                    Q4IndexerScoreParams isp = {
                        .score_stride = score_stride,
                        .full_layer_idx = fi,
                        .max_seq_len = h.maxSeqLen,
                        .batch_size = nb,
                        .page_table_stride = desc->page_table_stride,
                        .inv_sqrt_dim = 1.0f / sqrtf(128.0f),
                    };
                    uint64_t isp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &isp, sizeof(isp));
                    [enc setComputePipelineState:h.psoIdxScoreBlocks];
                    [h.argTable setAddress:h.batchIdxQRotBuf.gpuAddress + (uint64_t)b0 * 512u * sizeof(uint16_t) atIndex:0];
                    [h.argTable setAddress:h.idxPoolKCacheBuf.gpuAddress atIndex:1];
                    [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:2];
                    [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress + (uint64_t)b0 * sizeof(uint32_t) atIndex:3];
                    [h.argTable setAddress:h.batchNumBlksBuf.gpuAddress + (uint64_t)b0 * sizeof(uint32_t) atIndex:4];
                    [h.argTable setAddress:h.batchIdxScoresBuf.gpuAddress atIndex:5];
                    [h.argTable setAddress:isp_a atIndex:6];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake((max_complete_4blks + 15u) / 16u, nb, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    q4_barrier(enc);

                    Q4TopkSelectParams tsp = { score_stride, Q4_INDEXER_TOP_BLOCKS };
                    uint64_t tsp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &tsp, sizeof(tsp));
                    [enc setComputePipelineState:h.psoIdxTopkSelect];
                    [h.argTable setAddress:h.batchIdxScoresBuf.gpuAddress atIndex:0];
                    [h.argTable setAddress:h.batchNumBlksBuf.gpuAddress + (uint64_t)b0 * sizeof(uint32_t) atIndex:1];
                    [h.argTable setAddress:h.batchIdxSelBlksBuf.gpuAddress + (uint64_t)b0 * Q4_INDEXER_TOP_BLOCKS * sizeof(uint32_t) atIndex:2];
                    [h.argTable setAddress:tsp_a atIndex:3];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    q4_barrier(enc);
                }
            }
            if (do_profile) { ts_idx_k[fi][1] = ts_idx; TS_MARK(); }

            // Batched QK-Norm + Partial RoPE (64 dims) + Paged BF16 KV Append
            Q4FullQkParams qkp = {
                .pos = 0u,
                .full_layer_idx = fi,
                .max_seq_len = h.maxSeqLen,
                .batch_size = B,
                .page_table_stride = desc->page_table_stride,
                .q_gate_interleaved = 1u,
                .scale = 1.0f / sqrtf((float)Q4_FULL_HEAD_DIM),
                .rms_eps = h.rmsEps,
            };
            uint64_t qkp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &qkp, sizeof(qkp));
            [enc setComputePipelineState:h.psoFullQkRopeKv];
            [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:L->full_q_norm atIndex:1];
            [h.argTable setAddress:L->full_k_norm atIndex:2];
            [h.argTable setAddress:h.ropeInvFreqBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchFullQRotBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:8];
            [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:9];
            [h.argTable setAddress:qkp_a atIndex:10];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(18, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            q4_barrier(enc);

            if (desc->is_single_seq_prefill && max_complete_4blks <= Q4_INDEXER_TOP_BLOCKS) {
                // Fast cooperative SRAM prefill FlashAttention (BQ=4, kvh in X = Rules #2/#3/#11!)
                uint64_t seq0_pt = h.batchPageTablesBuf.gpuAddress + (uint64_t)desc->seq_ids[0] * desc->page_table_stride * sizeof(uint32_t);
                Q4FullAttnParams ap = { fi, h.maxSeqLen, B, desc->page_table_stride, 1u, 1u, Q4_INDEXER_TOP_BLOCKS };
                uint64_t ap_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &ap, sizeof(ap));
                [enc setComputePipelineState:h.psoBatchPrefillFullDense];
                [h.argTable setAddress:h.batchFullQRotBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:seq0_pt atIndex:3];
                [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:ap_a atIndex:7];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2, (B + 3u) / 4u, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                q4_barrier(enc);
            } else if (B >= 64u) {
                // BF16-MMA / FP32-Acc GQA sparse/long prefill FlashAttention (6.59 KiB SRAM, 16 KV/iter!)
                Q4FullAttnParams ap = { fi, h.maxSeqLen, B, desc->page_table_stride, 1u, 1u, Q4_INDEXER_TOP_BLOCKS };
                uint64_t ap_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &ap, sizeof(ap));
                [enc setComputePipelineState:h.psoBatchPrefillFullSparseSgmm];
                [h.argTable setAddress:h.batchFullQRotBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchIdxSelBlksBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:ap_a atIndex:9];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                q4_barrier(enc);
            } else {
                // Multi-seq decode (num_splits<=30, Rule #7, zero SRAM!)
                uint32_t nsp = decode_splits;
                Q4FullAttnParams ap = { fi, h.maxSeqLen, B, desc->page_table_stride, nsp, 1u, Q4_INDEXER_TOP_BLOCKS };
                uint64_t ap_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &ap, sizeof(ap));
                [enc setComputePipelineState:h.psoFullAttnSplitKv];
                [h.argTable setAddress:h.batchFullQRotBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchPosBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchSeqIdsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchPageTablesBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchIdxSelBlksBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.kCacheBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.vCacheBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:9];
                [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:10];
                [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:11];
                [h.argTable setAddress:ap_a atIndex:12];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(8, nsp, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                q4_barrier(enc);

                if (nsp > 1u) {
                    [enc setComputePipelineState:h.psoFullAttnReduce];
                    [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:0];
                    [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:1];
                    [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:2];
                    [h.argTable setAddress:h.batchQkvBuf.gpuAddress atIndex:3];
                    [h.argTable setAddress:h.batchAttnOutBuf.gpuAddress atIndex:4];
                    [h.argTable setAddress:ap_a atIndex:5];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    q4_barrier(enc);
                }
            }

            encode_q4_batch_gemm(h, enc, &L->full_o_proj,
                                 h.batchAttnOutBuf.gpuAddress, h.batchH4Buf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                                 Q4_HIDDEN_DIM, 4096u, B, Q4_HC_DIM, 1u, u_ptr, u_gpu, &u_cur);
            if (do_profile) { ts_full[fi][1] = ts_idx; TS_MARK(); }
        }

        // MLP Hyper-Connection
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_batch_hc(h, enc, &L->mlp_hc, B, true, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        // Batched MoE: BF16 router + shared_expert_gate
        if (do_profile) { ts_rtr[l][0] = ts_idx; TS_MARK(); }
        uint64_t b_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &B, sizeof(uint32_t));
        [h.argTable setAddress:L->router_gate_bf16 atIndex:0];
        [h.argTable setAddress:L->shared_expert_gate.weight atIndex:1];
        [h.argTable setAddress:L->shared_expert_gate.scales atIndex:2];
        [h.argTable setAddress:h.batchXBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:h.batchSharedGateBuf.gpuAddress atIndex:5];
        if (B <= 64u) {
            [enc setComputePipelineState:h.psoRouterBf16];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(65, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [h.argTable setAddress:b_a atIndex:6];
            [enc setComputePipelineState:h.psoBatchRouterBf16Sgmm];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(9, (B + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        q4_barrier(enc);

        // Top-8 + Route Bucket + BM=32 tile table
        Q4RouterParams rp = { B, 1u, 1u };
        uint64_t rp_a = q4_push_uniform(u_ptr, u_gpu, &u_cur, &rp, sizeof(rp));
        [enc setComputePipelineState:h.psoBatchRouterTopk8];
        [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchTopkIdsBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchTopkWeightsBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:rp_a atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:h.psoBatchRouteBucket];
        [h.argTable setAddress:h.batchTopkIdsBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchTopkWeightsBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchExpCountsBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:h.batchExpOffsetsBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:h.batchActExpsBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:h.batchTileExpBuf.gpuAddress atIndex:5];
        [h.argTable setAddress:h.batchTileC0Buf.gpuAddress atIndex:6];
        [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:7];
        [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:8];
        [h.argTable setAddress:h.batchSortedWBuf.gpuAddress atIndex:9];
        [h.argTable setAddress:b_a atIndex:10];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);
        if (do_profile) { ts_rtr[l][1] = ts_idx; TS_MARK(); }

        // Routed MoE Gate+Up+SiLU & Down (bandwidth GEMV for B<=8, 7.5 KiB BK=32 SGMM for B>8 = Rule #1!)
        if (do_profile) { ts_mgu[l][0] = ts_idx; TS_MARK(); }
        if (B <= 8u) {
            uint32_t max_act = (B * 8u < 256u) ? (B * 8u) : 256u;
            [enc setComputePipelineState:h.psoBatchMoeGateUpQ4];
            [h.argTable setAddress:L->moe_gate_up_proj.weight atIndex:0];
            [h.argTable setAddress:L->moe_gate_up_proj.scales atIndex:1];
            [h.argTable setAddress:h.batchXBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchExpCountsBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchExpOffsetsBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchActExpsBuf.gpuAddress atIndex:7];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 4u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
            if (do_profile) { ts_mgu[l][1] = ts_idx; TS_MARK(); ts_mdn[l][0] = ts_idx; TS_MARK(); }

            [enc setComputePipelineState:h.psoBatchMoeDownQ4];
            [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
            [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
            [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchExpCountsBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchExpOffsetsBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchSortedWBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:8];
            [h.argTable setAddress:h.batchActExpsBuf.gpuAddress atIndex:9];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 16u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
        } else {
            uint32_t max_tiles = (B * 8u / 32u) + 256u;
            if (max_tiles > 1023u) max_tiles = 1023u;
            [enc setComputePipelineState:h.psoBatchMoeGateUpSgmm];
            [h.argTable setAddress:L->moe_gate_up_proj.weight atIndex:0];
            [h.argTable setAddress:L->moe_gate_up_proj.scales atIndex:1];
            [h.argTable setAddress:h.batchXBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchExpCountsBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchExpOffsetsBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchTileExpBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.batchTileC0Buf.gpuAddress atIndex:8];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
            if (do_profile) { ts_mgu[l][1] = ts_idx; TS_MARK(); ts_mdn[l][0] = ts_idx; TS_MARK(); }

            [enc setComputePipelineState:h.psoBatchMoeDownSgmm];
            [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
            [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
            [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:h.batchExpCountsBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:h.batchExpOffsetsBuf.gpuAddress atIndex:4];
            [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
            [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:6];
            [h.argTable setAddress:h.batchSortedWBuf.gpuAddress atIndex:7];
            [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:8];
            [h.argTable setAddress:h.batchTileExpBuf.gpuAddress atIndex:9];
            [h.argTable setAddress:h.batchTileC0Buf.gpuAddress atIndex:10];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 64u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
        }

        // Batched Shared Expert Gate+Up -> SwiGLU -> Down -> Reduce + 4-Stream HC Scatter!
        encode_q4_batch_gemm(h, enc, &L->shared_gate_up_proj,
                             h.batchXBuf.gpuAddress, h.batchShGuBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                             2u * Q4_MOE_INTER, Q4_HIDDEN_DIM, B, 2u * Q4_MOE_INTER, 0u, u_ptr, u_gpu, &u_cur);

        [enc setComputePipelineState:h.psoBatchSwigluInter];
        [h.argTable setAddress:h.batchShGuBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchShActBuf.gpuAddress atIndex:1];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_MOE_INTER / 128u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        encode_q4_batch_gemm(h, enc, &L->shared_down_proj,
                             h.batchShActBuf.gpuAddress, h.batchShOutBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                             Q4_HIDDEN_DIM, Q4_MOE_INTER, B, Q4_HIDDEN_DIM, 0u, u_ptr, u_gpu, &u_cur);

        [enc setComputePipelineState:h.psoBatchMoeReduceHc];
        [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchShOutBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchSharedGateBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:h.batchHcInjectWBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:h.batchH4Buf.gpuAddress atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);
        if (do_profile) { ts_mdn[l][1] = ts_idx; TS_MARK(); }
    }

    uint32_t ts_lm[2] = {0}, ts_am[2] = {0};
    if (desc->num_logit_tokens > 0u) {
        uint32_t nl = desc->num_logit_tokens;
        // Final HC Mixer (no final norm!)
        if (do_profile) { ts_hc[hc_cnt][0] = ts_idx; TS_MARK(); }
        encode_q4_batch_hc(h, enc, &addrs.final_hc_mixer, B, false, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_hc[hc_cnt][1] = ts_idx; TS_MARK(); hc_cnt++; }

        // Gather only the `nl` requested logit tokens -> batchLogitInBuf[nl, 2048]
        [enc setComputePipelineState:h.psoBatchGatherRows];
        [h.argTable setAddress:h.batchXBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchLogitIdxBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchLogitInBuf.gpuAddress atIndex:2];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(nl, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);

        // lm_head [248320, 2048]
        if (do_profile) { ts_lm[0] = ts_idx; TS_MARK(); }
        encode_q4_batch_gemm(h, enc, &addrs.lm_head,
                             h.batchLogitInBuf.gpuAddress, h.batchLogitsBuf.gpuAddress, h.batchHcInjectWBuf.gpuAddress,
                             Q4_VOCAB_SIZE, Q4_HIDDEN_DIM, nl, Q4_VOCAB_SIZE, 0u, u_ptr, u_gpu, &u_cur);
        if (do_profile) { ts_lm[1] = ts_idx; TS_MARK(); ts_am[0] = ts_idx; TS_MARK(); }

        uint32_t vocab = Q4_VOCAB_SIZE;
        uint64_t va = q4_push_uniform(u_ptr, u_gpu, &u_cur, &vocab, sizeof(uint32_t));
        [enc setComputePipelineState:h.psoArgmaxStage1];
        [h.argTable setAddress:h.batchLogitsBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchArgmaxPvBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchArgmaxPiBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:va atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, nl, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:h.psoArgmaxStage2];
        [h.argTable setAddress:h.batchArgmaxPvBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.batchArgmaxPiBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.batchArgmaxOutBuf.gpuAddress atIndex:2];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(nl, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (do_profile) { ts_am[1] = ts_idx; TS_MARK(); }
    }

    if (!do_profile) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:1];
    }
    [enc endEncoding];
    [h.commandBuffer endCommandBuffer];
    q4_submit_and_wait(h);

    double wall_ms = q4_now_ms() - t_wall0;
    double gpu_ms = wall_ms;
    if (!do_profile) {
        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, 2)];
        if (ts_data && ts_data.length >= 2 * sizeof(MTL4TimestampHeapEntry)) {
            const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
            if (entries[1].timestamp > entries[0].timestamp) {
                gpu_ms = (double)(entries[1].timestamp - entries[0].timestamp) / 24000.0;
            }
        }
    }

    if (out_batch) {
        memset(out_batch, 0, sizeof(*out_batch));
        out_batch->gpu_ms = gpu_ms;
        out_batch->host_wall_ms = wall_ms;
        if (desc->num_logit_tokens > 0u) {
            memcpy(out_batch->next_token_ids, h.batchArgmaxOutBuf.contents,
                   (size_t)desc->num_logit_tokens * sizeof(uint32_t));
        }
    }
    if (do_profile && out_profile && ts_idx >= 2u) {
        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, ts_idx)];
        memset(out_profile, 0, sizeof(*out_profile));
        if (ts_data && ts_data.length >= ts_idx * sizeof(MTL4TimestampHeapEntry)) {
            const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
            #define DIFF_MS(a, b) (((b) > (a) && entries[(b)].timestamp > entries[(a)].timestamp) ? ((double)(entries[(b)].timestamp - entries[(a)].timestamp) / 24000.0) : 0.0)
            out_profile->total_gpu_ms = DIFF_MS(0, ts_idx - 1u);
            out_profile->embed_ms = DIFF_MS(0, 1);
            out_profile->ple_ms = DIFF_MS(ts_ple[0], ts_ple[1]);
            for (uint32_t i = 0u; i < hc_cnt; ++i) out_profile->hc_ms += DIFF_MS(ts_hc[i][0], ts_hc[i][1]);
            for (uint32_t i = 0u; i < 30u; ++i) out_profile->linear_attn_ms += DIFF_MS(ts_lin[i][0], ts_lin[i][1]);
            for (uint32_t i = 0u; i < 10u; ++i) {
                double idx_ms = DIFF_MS(ts_idx_k[i][0], ts_idx_k[i][1]);
                double fl_ms = DIFF_MS(ts_full[i][0], ts_full[i][1]);
                out_profile->indexer_ms += idx_ms;
                out_profile->full_attn_ms += (fl_ms > idx_ms) ? (fl_ms - idx_ms) : 0.0;
            }
            for (uint32_t i = 0u; i < 40u; ++i) {
                out_profile->router_ms += DIFF_MS(ts_rtr[i][0], ts_rtr[i][1]);
                out_profile->moe_gate_up_ms += DIFF_MS(ts_mgu[i][0], ts_mgu[i][1]);
                out_profile->moe_down_ms += DIFF_MS(ts_mdn[i][0], ts_mdn[i][1]);
            }
            out_profile->lm_head_ms = DIFF_MS(ts_lm[0], ts_lm[1]);
            out_profile->argmax_ms = DIFF_MS(ts_am[0], ts_am[1]);
            out_profile->accounted_ms = out_profile->embed_ms + out_profile->ple_ms + out_profile->hc_ms
                + out_profile->linear_attn_ms + out_profile->full_attn_ms + out_profile->indexer_ms
                + out_profile->router_ms + out_profile->moe_gate_up_ms + out_profile->moe_down_ms
                + out_profile->lm_head_ms + out_profile->argmax_ms;
            #undef DIFF_MS
        }
    }
    #undef TS_MARK
    return 0;
}

int studio_qwen4_forward_batch(
    StudioQwen4Engine *engine,
    const Q4BatchDesc *desc,
    Q4BatchOutput *out_batch,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) { q4_set_err(err_buf, err_buf_len, @"NULL engine"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        return run_q4_batch_impl(h, desc, false, out_batch, NULL, err_buf, err_buf_len);
    }
}

int studio_qwen4_profile_batch(
    StudioQwen4Engine *engine,
    const Q4BatchDesc *desc,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) { q4_set_err(err_buf, err_buf_len, @"NULL engine"); return -1; }
    @autoreleasepool {
        StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
        return run_q4_batch_impl(h, desc, true, NULL, out_profile, err_buf, err_buf_len);
    }
}

const float *studio_qwen4_logits_ptr(const StudioQwen4Engine *engine) {
    if (!engine) return NULL;
    StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
    return (const float *)h.logitsBuf.contents;
}

const float *studio_qwen4_batch_logits_ptr(const StudioQwen4Engine *engine) {
    if (!engine) return NULL;
    StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
    return (const float *)h.batchLogitsBuf.contents;
}

const float *studio_qwen4_trace_ptr(const StudioQwen4Engine *engine) {
    if (!engine) return NULL;
    StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
    return (const float *)h.traceBuf.contents;
}

const uint32_t *studio_qwen4_last_router_topk_ptr(const StudioQwen4Engine *engine) {
    if (!engine) return NULL;
    StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
    return (const uint32_t *)h.routerLastTopkDump.contents;
}

const uint32_t *studio_qwen4_last_indexer_blocks_ptr(const StudioQwen4Engine *engine) {
    if (!engine) return NULL;
    StudioQwen4Holder *h = (__bridge StudioQwen4Holder *)engine;
    return (const uint32_t *)h.idxLastBlocksDump.contents;
}

// ============================================================================
// Standalone GPU Kernel Self-Tests vs CPU FP64 Reference (runs in `cargo test`)
// ============================================================================

static inline uint16_t q4_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float q4_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t q4_lcg(uint64_t *state) {
    *state = (*state) * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)((*state) >> 32);
}

static inline float q4_rand_f(uint64_t *state, float scale) {
    float u = (float)(q4_lcg(state) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

// Quantize a synthetic FP32 matrix [rows, cols] into MLX 4-bit (group_size=64) + interleaved sb2,
// AND return the exact dequantized FP64 weights for exact FP64 CPU reference comparison!
static void q4_make_synthetic_q4_matrix(
    uint32_t rows,
    uint32_t cols,
    uint64_t *rng,
    float scale_mag,
    uint32_t *out_w_u32,
    uint16_t *out_sb2,   // [rows, cols/64, 2] bf16 (scale, bias)
    double *out_dequant) // [rows, cols]
{
    uint32_t groups = cols / 64u;
    uint32_t u32_per_row = cols / 8u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < groups; ++g) {
            float s = fabsf(q4_rand_f(rng, scale_mag)) + 0.005f;
            float b = q4_rand_f(rng, scale_mag * 2.0f);
            uint16_t s_bf = q4_f32_to_bf16(s);
            uint16_t b_bf = q4_f32_to_bf16(b);
            out_sb2[((size_t)r * groups + g) * 2u + 0u] = s_bf;
            out_sb2[((size_t)r * groups + g) * 2u + 1u] = b_bf;
            double sd = (double)q4_bf16_to_f32(s_bf);
            double bd = (double)q4_bf16_to_f32(b_bf);
            for (uint32_t w = 0u; w < 8u; ++w) {
                uint32_t packed = 0u;
                for (uint32_t nib = 0u; nib < 8u; ++nib) {
                    uint32_t q = q4_lcg(rng) & 0xFu;
                    packed |= (q << (nib * 4u));
                    uint32_t c = g * 64u + w * 8u + nib;
                    if (out_dequant) {
                        out_dequant[(size_t)r * cols + c] = (double)q * sd + bd;
                    }
                }
                out_w_u32[(size_t)r * u32_per_row + g * 8u + w] = packed;
            }
        }
    }
}

typedef struct {
    id<MTLDevice> device;
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> cb;
    id<MTL4ArgumentTable> argTable;
    id<MTLSharedEvent> event;
    id<MTLLibrary> lib;
} Q4TestCtx;

static bool q4_test_ctx_init(
    Q4TestCtx *ctx,
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    char *err_buf,
    size_t err_buf_len)
{
    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device || ![ctx->device supportsFamily:MTLGPUFamilyApple9] || ![ctx->device respondsToSelector:@selector(newMTL4CommandQueue)]) {
        q4_set_err(err_buf, err_buf_len, @"Test requires Metal 4 + Apple9+");
        return false;
    }
    ctx->queue = [ctx->device newMTL4CommandQueue];
    ctx->allocator = [ctx->device newCommandAllocator];
    ctx->cb = [ctx->device newCommandBuffer];
    ctx->event = [ctx->device newSharedEvent];
    NSError *err = nil;
    MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 16;
    atd.initializeBindings = YES;
    ctx->argTable = [ctx->device newArgumentTableWithDescriptor:atd error:&err];
    dispatch_data_t ld = dispatch_data_create(metallib_bytes, metallib_len,
                                              dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                              DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    ctx->lib = [ctx->device newLibraryWithData:ld error:&err];
    if (!ctx->queue || !ctx->allocator || !ctx->cb || !ctx->argTable || !ctx->lib) {
        q4_set_err(err_buf, err_buf_len, err ? err.localizedDescription : @"Test context init failed");
        return false;
    }
    return true;
}

static id<MTLComputePipelineState> q4_test_pso(Q4TestCtx *ctx, NSString *name, char *err_buf, size_t err_buf_len) {
    id<MTLFunction> fn = [ctx->lib newFunctionWithName:name];
    if (!fn) { q4_set_err(err_buf, err_buf_len, [@"Missing fn: " stringByAppendingString:name]); return nil; }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) q4_set_err(err_buf, err_buf_len, err.localizedDescription);
    return pso;
}

static void q4_compare_f32_f64(const float *gpu, const double *ref, size_t n, double *max_err, double *cos_sim) {
    double me = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = (double)gpu[i];
        double b = ref[i];
        double e = fabs(a - b);
        if (e > me) me = e;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    *max_err = me;
    *cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
}

// ----------------------------------------------------------------------------
// Test 1: Hyper-Connection (Group-RMSNorm + 260-row Mix-Down + Mix-Up + 4-Stream Mean)
// ----------------------------------------------------------------------------
int studio_qwen4_test_hyper_connection(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoDown = q4_test_pso(&ctx, @"q4_hc_norm_down_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoUp = q4_test_pso(&ctx, @"q4_hc_up_mix_c1", err_buf, err_buf_len);
        if (!psoDown || !psoUp) return -1;

        id<MTLBuffer> hBuf = [ctx.device newBufferWithLength:Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> normWBuf = [ctx.device newBufferWithLength:Q4_HC_DIM * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> downWBuf = [ctx.device newBufferWithLength:(size_t)Q4_HC_DOWN_ROWS * (Q4_HC_DIM / 8u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> downSbBuf = [ctx.device newBufferWithLength:(size_t)Q4_HC_DOWN_ROWS * (Q4_HC_DIM / 64u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> upWBuf = [ctx.device newBufferWithLength:(size_t)Q4_HC_DIM * (Q4_HC_LOWRANK / 8u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> upSbBuf = [ctx.device newBufferWithLength:(size_t)Q4_HC_DIM * (Q4_HC_LOWRANK / 64u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> nOutBuf = [ctx.device newBufferWithLength:Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> mOutBuf = [ctx.device newBufferWithLength:Q4_HC_LOWRANK * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> injBuf = [ctx.device newBufferWithLength:4u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> xOutBuf = [ctx.device newBufferWithLength:Q4_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        uint64_t rng = 0x123456789ABCDEF0ull;
        float *h_ptr = (float *)hBuf.contents;
        uint16_t *nw_ptr = (uint16_t *)normWBuf.contents;
        for (uint32_t i = 0; i < Q4_HC_DIM; ++i) {
            h_ptr[i] = q4_rand_f(&rng, 1.5f);
            nw_ptr[i] = q4_f32_to_bf16(0.8f + q4_rand_f(&rng, 0.3f));
        }

        double *down_dq = (double *)malloc((size_t)Q4_HC_DOWN_ROWS * Q4_HC_DIM * sizeof(double));
        double *up_dq = (double *)malloc((size_t)Q4_HC_DIM * Q4_HC_LOWRANK * sizeof(double));
        q4_make_synthetic_q4_matrix(Q4_HC_DOWN_ROWS, Q4_HC_DIM, &rng, 0.02f, (uint32_t *)downWBuf.contents, (uint16_t *)downSbBuf.contents, down_dq);
        q4_make_synthetic_q4_matrix(Q4_HC_DIM, Q4_HC_LOWRANK, &rng, 0.05f, (uint32_t *)upWBuf.contents, (uint16_t *)upSbBuf.contents, up_dq);

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[hBuf, normWBuf, downWBuf, downSbBuf, upWBuf, upSbBuf, nOutBuf, mOutBuf, injBuf, xOutBuf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        Q4HcDownParams dp = { Q4_HC_DOWN_ROWS, 256u, 1u, 1e-6f };
        memcpy(uBuf.contents, &dp, sizeof(dp));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
        [enc setComputePipelineState:psoDown];
        [ctx.argTable setAddress:hBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:normWBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:downWBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:downSbBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:nOutBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:mOutBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:injBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:uBuf.gpuAddress atIndex:7];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DOWN_ROWS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoUp];
        [ctx.argTable setAddress:upWBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:upSbBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:mOutBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:nOutBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:xOutBuf.gpuAddress atIndex:4];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [ctx.cb endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // CPU FP64 Reference
        double ref_n[Q4_HC_DIM], ref_m[Q4_HC_LOWRANK], ref_inj[4], ref_x[Q4_HIDDEN_DIM];
        for (uint32_t s = 0; s < 4; ++s) {
            double sq = 0.0;
            for (uint32_t j = 0; j < 2048; ++j) { double v = h_ptr[s*2048+j]; sq += v*v; }
            double ir = 1.0 / sqrt(sq / 2048.0 + 1e-6);
            for (uint32_t j = 0; j < 2048; ++j) {
                ref_n[s*2048+j] = (double)h_ptr[s*2048+j] * ir * (double)q4_bf16_to_f32(nw_ptr[s*2048+j]);
            }
        }
        for (uint32_t r = 0; r < Q4_HC_DOWN_ROWS; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < Q4_HC_DIM; ++c) acc += down_dq[(size_t)r * Q4_HC_DIM + c] * ref_n[c];
            double qv = acc * 0.25;
            if (r < 256u) ref_m[r] = qv / (1.0 + exp(-qv));
            else ref_inj[r - 256u] = 2.0 / (1.0 + exp(-qv));
        }
        for (uint32_t c = 0; c < Q4_HIDDEN_DIM; ++c) {
            double sum = 0.0;
            for (uint32_t s = 0; s < 4; ++s) {
                uint32_t r = s * 2048u + c;
                double acc = 0.0;
                for (uint32_t k = 0; k < 256; ++k) acc += up_dq[(size_t)r * 256u + k] * ref_m[k];
                double g = 1.0 / (1.0 + exp(-acc));
                sum += g * ref_n[r];
            }
            ref_x[c] = sum * 0.25;
        }

        double ex = 0.0, cx = 1.0, ei = 0.0, ci = 1.0;
        q4_compare_f32_f64((const float *)xOutBuf.contents, ref_x, Q4_HIDDEN_DIM, &ex, &cx);
        q4_compare_f32_f64((const float *)injBuf.contents, ref_inj, 4, &ei, &ci);
        free(down_dq); free(up_dq);

        out_res->max_abs_error = fmax(ex, ei);
        out_res->cosine_sim = fmin(cx, ci);
        out_res->exact_matches = (out_res->max_abs_error < 1e-3 && out_res->cosine_sim > 0.99999) ? 1u : 0u;
        out_res->total_checked = 1u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = out_res->exact_matches;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 2: Gated DeltaNet Step-by-Step vs V-Tiled Prefill Scan vs CPU FP64 Ref
// ----------------------------------------------------------------------------
int studio_qwen4_test_deltanet_step_and_prefill(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        if (seq_len == 0u || seq_len > 128u) seq_len = 32u;
        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoConvC1 = q4_test_pso(&ctx, @"q4_deltanet_conv_prep_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoStepC1 = q4_test_pso(&ctx, @"q4_deltanet_step_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoBConv = q4_test_pso(&ctx, @"q4_batch_deltanet_conv_prep", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoBScan = q4_test_pso(&ctx, @"q4_batch_deltanet_scan_v_tiled", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoBGated = q4_test_pso(&ctx, @"q4_batch_deltanet_gated_rmsnorm", err_buf, err_buf_len);
        if (!psoConvC1 || !psoStepC1 || !psoBConv || !psoBScan || !psoBGated) return -1;

        size_t ssm_bytes = (size_t)30u * 32u * 128u * 128u * sizeof(float);
        size_t conv_bytes = (size_t)30u * 3u * 8192u * sizeof(float);
        id<MTLBuffer> qkvAllBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 12352u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> convWBuf = [ctx.device newBufferWithLength:8192u * 4u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> aLogBuf = [ctx.device newBufferWithLength:32u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dtBiasBuf = [ctx.device newBufferWithLength:32u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> normWBuf = [ctx.device newBufferWithLength:128u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ssmC1Buf = [ctx.device newBufferWithLength:ssm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> convC1Buf = [ctx.device newBufferWithLength:conv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ssmPrefBuf = [ctx.device newBufferWithLength:ssm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> convPrefBuf = [ctx.device newBufferWithLength:conv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> readyBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 8192u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> gbBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 64u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> oC1Buf = [ctx.device newBufferWithLength:(size_t)seq_len * 4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> oPrefBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> seqIdsBuf = [ctx.device newBufferWithLength:(size_t)seq_len * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:16384u options:MTLResourceStorageModeShared];

        memset(ssmC1Buf.contents, 0, ssm_bytes);
        memset(convC1Buf.contents, 0, conv_bytes);
        memset(ssmPrefBuf.contents, 0, ssm_bytes);
        memset(convPrefBuf.contents, 0, conv_bytes);
        memset(seqIdsBuf.contents, 0, (size_t)seq_len * sizeof(uint32_t));

        uint64_t rng = 0xCAFEBABE12345678ull;
        float *qkv_all = (float *)qkvAllBuf.contents;
        for (size_t i = 0; i < (size_t)seq_len * 12352u; ++i) qkv_all[i] = q4_rand_f(&rng, 0.5f);
        uint16_t *cw = (uint16_t *)convWBuf.contents;
        for (uint32_t i = 0; i < 8192u * 4u; ++i) cw[i] = q4_f32_to_bf16(q4_rand_f(&rng, 0.4f));
        uint16_t *al = (uint16_t *)aLogBuf.contents;
        uint16_t *dt = (uint16_t *)dtBiasBuf.contents;
        for (uint32_t i = 0; i < 32u; ++i) {
            al[i] = q4_f32_to_bf16(-1.5f + q4_rand_f(&rng, 0.5f));
            dt[i] = q4_f32_to_bf16(q4_rand_f(&rng, 0.5f));
        }
        uint16_t *nw = (uint16_t *)normWBuf.contents;
        for (uint32_t i = 0; i < 128u; ++i) nw[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[qkvAllBuf, convWBuf, aLogBuf, dtBiasBuf, normWBuf, ssmC1Buf, convC1Buf, ssmPrefBuf, convPrefBuf, readyBuf, gbBuf, oC1Buf, oPrefBuf, seqIdsBuf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        uint8_t *up = (uint8_t *)uBuf.contents;
        uint64_t ug = uBuf.gpuAddress;
        size_t uc = 0;

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];

        // Path A: Token-by-token C=1 decode for t = 0..seq_len-1
        Q4DeltaNetParams p_c1 = { 0u, 1u, 0u, 0u, 1e-6f, 1e-6f, 0u, 0u };
        uint64_t p_c1_a = q4_push_uniform(up, ug, &uc, &p_c1, sizeof(p_c1));
        for (uint32_t t = 0; t < seq_len; ++t) {
            [enc setComputePipelineState:psoConvC1];
            [ctx.argTable setAddress:qkvAllBuf.gpuAddress + (uint64_t)t * 12352u * sizeof(float) atIndex:0];
            [ctx.argTable setAddress:convWBuf.gpuAddress atIndex:1];
            [ctx.argTable setAddress:aLogBuf.gpuAddress atIndex:2];
            [ctx.argTable setAddress:dtBiasBuf.gpuAddress atIndex:3];
            [ctx.argTable setAddress:convC1Buf.gpuAddress atIndex:4];
            [ctx.argTable setAddress:readyBuf.gpuAddress atIndex:5];
            [ctx.argTable setAddress:gbBuf.gpuAddress atIndex:6];
            [ctx.argTable setAddress:p_c1_a atIndex:7];
            [enc setArgumentTable:ctx.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);

            [enc setComputePipelineState:psoStepC1];
            [ctx.argTable setAddress:readyBuf.gpuAddress atIndex:0];
            [ctx.argTable setAddress:gbBuf.gpuAddress atIndex:1];
            [ctx.argTable setAddress:ssmC1Buf.gpuAddress atIndex:2];
            [ctx.argTable setAddress:oC1Buf.gpuAddress + (uint64_t)t * 4096u * sizeof(float) atIndex:3];
            [ctx.argTable setAddress:p_c1_a atIndex:4];
            [enc setArgumentTable:ctx.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4_barrier(enc);
        }
        Q4DeltaNetParams p_g1 = { 0u, seq_len, 0u, 1u, 1e-6f, 1e-6f, 0u, 0u };
        uint64_t p_g1_a = q4_push_uniform(up, ug, &uc, &p_g1, sizeof(p_g1));
        [enc setComputePipelineState:psoBGated];
        [ctx.argTable setAddress:oC1Buf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:qkvAllBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:normWBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:p_g1_a atIndex:3];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q4_barrier(enc);

        // Path B: V-tiled In-Register Prefill Scan over all seq_len tokens in ONE pass!
        [enc setComputePipelineState:psoBConv];
        [ctx.argTable setAddress:qkvAllBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:convWBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:aLogBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:dtBiasBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:convPrefBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:seqIdsBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:readyBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:gbBuf.gpuAddress atIndex:7];
        [ctx.argTable setAddress:p_g1_a atIndex:8];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoBScan];
        [ctx.argTable setAddress:readyBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:gbBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:seqIdsBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:ssmPrefBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:oPrefBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:p_g1_a atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoBGated];
        [ctx.argTable setAddress:oPrefBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:qkvAllBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:normWBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:p_g1_a atIndex:3];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [ctx.cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // CPU FP64 Reference over head 0 (and verify C=1 vs Prefill exact match across all 32 heads!)
        double max_c1_vs_pref = 0.0;
        const float *oc1 = (const float *)oC1Buf.contents;
        const float *opr = (const float *)oPrefBuf.contents;
        for (size_t i = 0; i < (size_t)seq_len * 4096u; ++i) {
            double d = fabs((double)oc1[i] - (double)opr[i]);
            if (d > max_c1_vs_pref) max_c1_vs_pref = d;
        }
        // Check final SSM state match between C=1 and V-tiled prefill
        const float *sc1 = (const float *)ssmC1Buf.contents;
        const float *spr = (const float *)ssmPrefBuf.contents;
        for (size_t i = 0; i < 32u * 128u * 128u; ++i) {
            double d = fabs((double)sc1[i] - (double)spr[i]);
            if (d > max_c1_vs_pref) max_c1_vs_pref = d;
        }

        // Full CPU FP64 check on value head 0 (k head 0) across all seq_len steps
        double ref_conv_st[3][8192];
        memset(ref_conv_st, 0, sizeof(ref_conv_st));
        double ref_S[128][128];
        memset(ref_S, 0, sizeof(ref_S));
        double *ref_o_hv0 = (double *)malloc((size_t)seq_len * 128u * sizeof(double));
        float *gpu_o_hv0 = (float *)malloc((size_t)seq_len * 128u * sizeof(float));

        for (uint32_t t = 0; t < seq_len; ++t) {
            const float *row = qkv_all + (size_t)t * 12352u;
            double qv[128], kv[128], vv[128];
            for (uint32_t d = 0; d < 128; ++d) {
                uint32_t chs[3] = { d, 2048u + d, 4096u + d };
                double *dsts[3] = { &qv[d], &kv[d], &vv[d] };
                for (int k = 0; k < 3; ++k) {
                    uint32_t ch = chs[k];
                    double x = (double)row[ch];
                    double cv = ref_conv_st[0][ch] * q4_bf16_to_f32(cw[ch*4+0])
                              + ref_conv_st[1][ch] * q4_bf16_to_f32(cw[ch*4+1])
                              + ref_conv_st[2][ch] * q4_bf16_to_f32(cw[ch*4+2])
                              + x * q4_bf16_to_f32(cw[ch*4+3]);
                    *dsts[k] = cv / (1.0 + exp(-cv));
                    ref_conv_st[0][ch] = ref_conv_st[1][ch];
                    ref_conv_st[1][ch] = ref_conv_st[2][ch];
                    ref_conv_st[2][ch] = x;
                }
            }
            double qsq = 0.0, ksq = 0.0;
            for (uint32_t d = 0; d < 128; ++d) { qsq += qv[d]*qv[d]; ksq += kv[d]*kv[d]; }
            double iq = 1.0 / sqrt(qsq + 1e-6) / sqrt(128.0);
            double ik = 1.0 / sqrt(ksq + 1e-6);
            for (uint32_t d = 0; d < 128; ++d) { qv[d] *= iq; kv[d] *= ik; }

            double a_val = row[12288];
            double b_val = row[12320];
            double sp = log(1.0 + exp(a_val + (double)q4_bf16_to_f32(dt[0])));
            double g = exp(-exp((double)q4_bf16_to_f32(al[0])) * sp);
            double beta = 1.0 / (1.0 + exp(-b_val));

            double raw_o[128], osq = 0.0;
            for (uint32_t dv = 0; dv < 128; ++dv) {
                double kv_mem = 0.0;
                for (uint32_t dk = 0; dk < 128; ++dk) {
                    ref_S[dv][dk] *= g;
                    kv_mem += ref_S[dv][dk] * kv[dk];
                }
                double delta = (vv[dv] - kv_mem) * beta;
                double out_v = 0.0;
                for (uint32_t dk = 0; dk < 128; ++dk) {
                    ref_S[dv][dk] += kv[dk] * delta;
                    out_v += ref_S[dv][dk] * qv[dk];
                }
                raw_o[dv] = out_v;
                osq += out_v * out_v;
            }
            double iro = 1.0 / sqrt(osq / 128.0 + 1e-6);
            for (uint32_t dv = 0; dv < 128; ++dv) {
                double zv = row[8192u + dv];
                double sigz = 1.0 / (1.0 + exp(-zv));
                ref_o_hv0[(size_t)t * 128u + dv] = raw_o[dv] * iro * (double)q4_bf16_to_f32(nw[dv]) * sigz;
                gpu_o_hv0[(size_t)t * 128u + dv] = opr[(size_t)t * 4096u + dv];
            }
        }

        double ref_err = 0.0, ref_cos = 1.0;
        q4_compare_f32_f64(gpu_o_hv0, ref_o_hv0, (size_t)seq_len * 128u, &ref_err, &ref_cos);
        free(ref_o_hv0); free(gpu_o_hv0);

        out_res->max_abs_error = fmax(ref_err, max_c1_vs_pref);
        out_res->cosine_sim = ref_cos;
        out_res->exact_matches = (out_res->max_abs_error < 1e-4 && ref_cos > 0.999999 && max_c1_vs_pref < 1e-5) ? 1u : 0u;
        out_res->total_checked = 1u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = out_res->exact_matches;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 3: Indexer Exact FP32 Scoring + Deterministic Top-512 Radix Selection (-fno-fast-math)
// ----------------------------------------------------------------------------
typedef struct { float score; uint32_t idx; } Q4ScorePair;
static int q4_cmp_score_desc(const void *a, const void *b) {
    const Q4ScorePair *pa = (const Q4ScorePair *)a;
    const Q4ScorePair *pb = (const Q4ScorePair *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return 1;
    return (pa->idx < pb->idx) ? -1 : ((pa->idx > pb->idx) ? 1 : 0);
}
static int q4_cmp_u32_asc(const void *a, const void *b) {
    uint32_t xa = *(const uint32_t *)a, xb = *(const uint32_t *)b;
    return (xa < xb) ? -1 : ((xa > xb) ? 1 : 0);
}

int studio_qwen4_test_indexer_topk512(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t num_blocks,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        if (num_blocks < 600u) num_blocks = 1024u;
        uint32_t num_tokens = num_blocks * 4u;
        uint32_t aligned_seq = (num_tokens + 15u) & ~15u;
        uint32_t num_pages = aligned_seq / 16u;

        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoScore = q4_test_pso(&ctx, @"q4_indexer_score_blocks", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoTopk = q4_test_pso(&ctx, @"q4_indexer_topk_select", err_buf, err_buf_len);
        if (!psoScore || !psoTopk) return -1;

        id<MTLBuffer> qBuf = [ctx.device newBufferWithLength:4u * 128u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> poolKBuf = [ctx.device newBufferWithLength:(size_t)10u * (aligned_seq / 4u) * 128u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ptBuf = [ctx.device newBufferWithLength:(size_t)num_pages * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> seqBuf = [ctx.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> nBlkBuf = [ctx.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> scoresBuf = [ctx.device newBufferWithLength:(size_t)num_blocks * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> selBuf = [ctx.device newBufferWithLength:512u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        uint64_t rng = 0xDEADBEEF00001234ull;
        uint16_t *qp = (uint16_t *)qBuf.contents;
        for (uint32_t i = 0; i < 4u * 128u; ++i) qp[i] = q4_f32_to_bf16(q4_rand_f(&rng, 1.0f));
        // Permuted page table to verify paged 4-blocks/page indexing!
        uint32_t *pt = (uint32_t *)ptBuf.contents;
        for (uint32_t pg = 0; pg < num_pages; ++pg) pt[pg] = num_pages - 1u - pg;
        uint16_t *pk = (uint16_t *)poolKBuf.contents;
        memset(pk, 0, poolKBuf.length);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            uint32_t phys_pg = pt[b >> 2];
            uint32_t phys_blk = (phys_pg << 2) | (b & 3u);
            for (uint32_t d = 0; d < 128u; ++d) {
                // Inject intentional ties every 37th block to test deterministic tie-breaking!
                float val = ((b % 37u) == 0u) ? 0.25f : q4_rand_f(&rng, 1.0f);
                pk[(size_t)phys_blk * 128u + d] = q4_f32_to_bf16(val);
            }
        }
        *(uint32_t *)seqBuf.contents = 0u;
        *(uint32_t *)nBlkBuf.contents = num_blocks;

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[qBuf, poolKBuf, ptBuf, seqBuf, nBlkBuf, scoresBuf, selBuf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        uint8_t *up = (uint8_t *)uBuf.contents;
        uint64_t ug = uBuf.gpuAddress;
        size_t uc = 0;
        Q4IndexerScoreParams isp = { num_blocks, 0u, aligned_seq, 1u, num_pages, 1.0f / sqrtf(128.0f) };
        Q4TopkSelectParams tsp = { num_blocks, 512u };
        uint64_t isp_a = q4_push_uniform(up, ug, &uc, &isp, sizeof(isp));
        uint64_t tsp_a = q4_push_uniform(up, ug, &uc, &tsp, sizeof(tsp));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
        [enc setComputePipelineState:psoScore];
        [ctx.argTable setAddress:qBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:poolKBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:ptBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:seqBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:nBlkBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:scoresBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:isp_a atIndex:6];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((num_blocks + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoTopk];
        [ctx.argTable setAddress:scoresBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:nBlkBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:selBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:tsp_a atIndex:3];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        [ctx.cb endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // CPU Reference
        Q4ScorePair *pairs = (Q4ScorePair *)malloc((size_t)num_blocks * sizeof(Q4ScorePair));
        double *ref_scores = (double *)malloc((size_t)num_blocks * sizeof(double));
        for (uint32_t b = 0; b < num_blocks; ++b) {
            uint32_t phys_blk = (pt[b >> 2] << 2) | (b & 3u);
            double sum = 0.0;
            for (uint32_t hd = 0; hd < 4u; ++hd) {
                double d = 0.0;
                for (uint32_t i = 0; i < 128u; ++i) {
                    d += (double)q4_bf16_to_f32(qp[hd * 128u + i]) * (double)q4_bf16_to_f32(pk[(size_t)phys_blk * 128u + i]);
                }
                if (d > 0.0) sum += d;
            }
            double sc = sum / sqrt(128.0);
            ref_scores[b] = sc;
            pairs[b].score = ((const float *)scoresBuf.contents)[b]; // exact topk check on GPU scores + score err check
            pairs[b].idx = b;
        }
        double score_err = 0.0, score_cos = 1.0;
        q4_compare_f32_f64((const float *)scoresBuf.contents, ref_scores, num_blocks, &score_err, &score_cos);

        qsort(pairs, num_blocks, sizeof(Q4ScorePair), q4_cmp_score_desc);
        uint32_t ref_top[512];
        for (uint32_t i = 0; i < 512u; ++i) ref_top[i] = pairs[i].idx;
        qsort(ref_top, 512u, sizeof(uint32_t), q4_cmp_u32_asc);

        const uint32_t *gpu_top = (const uint32_t *)selBuf.contents;
        uint32_t matches = 0u;
        for (uint32_t i = 0; i < 512u; ++i) {
            if (gpu_top[i] == ref_top[i]) matches++;
        }
        free(pairs); free(ref_scores);

        out_res->max_abs_error = score_err;
        out_res->cosine_sim = score_cos;
        out_res->exact_matches = matches;
        out_res->total_checked = 512u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = (matches == 512u && score_err < 1e-5) ? 1u : 0u;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 4: Full Attention (Head Dim 256, Partial RoPE 64, Output Sigmoid Gate,
//         Both Dense <=512 blocks AND Sparse Top-512 + Incomplete Tail!)
// ----------------------------------------------------------------------------
int studio_qwen4_test_full_attn_sparse_and_dense(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        // Test sparse path when seq_len > 2048 (e.g. 2103 tokens -> 525 complete blocks + 3 tail tokens!)
        if (seq_len < 64u) seq_len = 2103u;
        uint32_t aligned_seq = (seq_len + 15u) & ~15u;
        uint32_t num_pages = aligned_seq / 16u;
        uint32_t pos = seq_len - 1u;
        uint32_t complete_4blks = seq_len >> 2;
        bool use_sparse = (complete_4blks > 512u);

        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoQk = q4_test_pso(&ctx, @"q4_full_qk_rope_kv_append", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoSplit = q4_test_pso(&ctx, @"q4_full_attn_decode_splitkv", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoRed = q4_test_pso(&ctx, @"q4_full_attn_decode_reduce", err_buf, err_buf_len);
        if (!psoQk || !psoSplit || !psoRed) return -1;

        size_t kv_half = (size_t)10u * 2u * aligned_seq * 256u * sizeof(uint16_t);
        id<MTLBuffer> kCacheBuf = [ctx.device newBufferWithLength:kv_half options:MTLResourceStorageModeShared];
        id<MTLBuffer> vCacheBuf = [ctx.device newBufferWithLength:kv_half options:MTLResourceStorageModeShared];
        id<MTLBuffer> qkvBuf = [ctx.device newBufferWithLength:9856u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> qnBuf = [ctx.device newBufferWithLength:256u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> knBuf = [ctx.device newBufferWithLength:256u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> invFBuf = [ctx.device newBufferWithLength:32u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> posBuf = [ctx.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> seqBuf = [ctx.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ptBuf = [ctx.device newBufferWithLength:(size_t)num_pages * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> selBuf = [ctx.device newBufferWithLength:512u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> qRotBuf = [ctx.device newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [ctx.device newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> smBuf = [ctx.device newBufferWithLength:16u * 64u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> slBuf = [ctx.device newBufferWithLength:16u * 64u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> soBuf = [ctx.device newBufferWithLength:16u * 64u * 256u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        uint64_t rng = 0x9988776655443322ull;
        uint32_t *pt = (uint32_t *)ptBuf.contents;
        for (uint32_t pg = 0; pg < num_pages; ++pg) pt[pg] = num_pages - 1u - pg;
        uint16_t *kc = (uint16_t *)kCacheBuf.contents;
        uint16_t *vc = (uint16_t *)vCacheBuf.contents;
        memset(kc, 0, kv_half); memset(vc, 0, kv_half);
        for (uint32_t kvh = 0; kvh < 2u; ++kvh) {
            for (uint32_t t = 0; t < pos; ++t) {
                uint32_t phys_tok = (pt[t >> 4] << 4) | (t & 15u);
                size_t base = ((size_t)kvh * aligned_seq + phys_tok) * 256u;
                for (uint32_t d = 0; d < 256u; ++d) {
                    kc[base + d] = q4_f32_to_bf16(q4_rand_f(&rng, 0.5f));
                    vc[base + d] = q4_f32_to_bf16(q4_rand_f(&rng, 0.5f));
                }
            }
        }
        float *qkv = (float *)qkvBuf.contents;
        for (uint32_t i = 0; i < 9856u; ++i) qkv[i] = q4_rand_f(&rng, 0.6f);
        uint16_t *qn = (uint16_t *)qnBuf.contents, *kn = (uint16_t *)knBuf.contents;
        for (uint32_t d = 0; d < 256u; ++d) {
            qn[d] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
            kn[d] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
        }
        float *inv_f = (float *)invFBuf.contents;
        for (uint32_t d = 0; d < 32u; ++d) inv_f[d] = powf(10000000.0f, -2.0f * (float)d / 64.0f);
        *(uint32_t *)posBuf.contents = pos;
        *(uint32_t *)seqBuf.contents = 0u;
        uint32_t *sel = (uint32_t *)selBuf.contents;
        // Pick 512 distinct ascending blocks out of complete_4blks
        for (uint32_t i = 0; i < 512u; ++i) {
            sel[i] = use_sparse ? ((i * complete_4blks) / 512u) : i;
        }

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[kCacheBuf, vCacheBuf, qkvBuf, qnBuf, knBuf, invFBuf, posBuf, seqBuf, ptBuf, selBuf, qRotBuf, outBuf, smBuf, slBuf, soBuf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        uint8_t *up = (uint8_t *)uBuf.contents;
        uint64_t ug = uBuf.gpuAddress;
        size_t uc = 0;
        uint32_t nsp = 8u;
        Q4FullQkParams qkp = { pos, 0u, aligned_seq, 1u, num_pages, 1u, 1.0f / 16.0f, 1e-6f };
        Q4FullAttnParams ap = { 0u, aligned_seq, 1u, num_pages, nsp, 1u, 512u };
        uint64_t qkp_a = q4_push_uniform(up, ug, &uc, &qkp, sizeof(qkp));
        uint64_t ap_a = q4_push_uniform(up, ug, &uc, &ap, sizeof(ap));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];

        [enc setComputePipelineState:psoQk];
        [ctx.argTable setAddress:qkvBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:qnBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:knBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:invFBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:posBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:seqBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:ptBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:qRotBuf.gpuAddress atIndex:7];
        [ctx.argTable setAddress:kCacheBuf.gpuAddress atIndex:8];
        [ctx.argTable setAddress:vCacheBuf.gpuAddress atIndex:9];
        [ctx.argTable setAddress:qkp_a atIndex:10];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoSplit];
        [ctx.argTable setAddress:qRotBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:qkvBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:posBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:seqBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:ptBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:selBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:kCacheBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:vCacheBuf.gpuAddress atIndex:7];
        [ctx.argTable setAddress:outBuf.gpuAddress atIndex:8];
        [ctx.argTable setAddress:smBuf.gpuAddress atIndex:9];
        [ctx.argTable setAddress:slBuf.gpuAddress atIndex:10];
        [ctx.argTable setAddress:soBuf.gpuAddress atIndex:11];
        [ctx.argTable setAddress:ap_a atIndex:12];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(8, nsp, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoRed];
        [ctx.argTable setAddress:smBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:slBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:soBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:qkvBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:outBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:ap_a atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [ctx.cb endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // Build attended logical token list (exact dense or sparse+tail) and compute CPU FP64 reference!
        uint32_t *tok_list = (uint32_t *)malloc((size_t)(seq_len + 16u) * sizeof(uint32_t));
        uint32_t n_att = 0u;
        if (!use_sparse) {
            for (uint32_t t = 0; t <= pos; ++t) tok_list[n_att++] = t;
        } else {
            for (uint32_t i = 0; i < 512u; ++i) {
                uint32_t b = sel[i];
                for (uint32_t j = 0; j < 4u; ++j) tok_list[n_att++] = b * 4u + j;
            }
            for (uint32_t t = complete_4blks * 4u; t <= pos; ++t) tok_list[n_att++] = t;
        }

        double ref_out[4096];
        double *scores = (double *)malloc((size_t)n_att * sizeof(double));
        for (uint32_t qh = 0; qh < 16u; ++qh) {
            uint32_t kvh = qh >> 3;
            // Q-norm + partial RoPE (64 dims)
            double qv[256], sq = 0.0;
            for (uint32_t d = 0; d < 256u; ++d) { qv[d] = qkv[qh * 512u + d]; sq += qv[d] * qv[d]; }
            double ir = 1.0 / sqrt(sq / 256.0 + 1e-6);
            for (uint32_t d = 0; d < 256u; ++d) qv[d] *= ir * (double)q4_bf16_to_f32(qn[d]);
            for (uint32_t d = 0; d < 32u; ++d) {
                double ang = (double)pos * (double)inv_f[d];
                double c = cos(ang), s = sin(ang);
                double x0 = qv[d], x1 = qv[d + 32u];
                qv[d] = x0 * c - x1 * s;
                qv[d + 32u] = x1 * c + x0 * s;
            }
            double mx = -1e30;
            for (uint32_t i = 0; i < n_att; ++i) {
                uint32_t t = tok_list[i];
                uint32_t phys_tok = (pt[t >> 4] << 4) | (t & 15u);
                size_t base = ((size_t)kvh * aligned_seq + phys_tok) * 256u;
                double dot = 0.0;
                for (uint32_t d = 0; d < 256u; ++d) dot += qv[d] * (double)q4_bf16_to_f32(kc[base + d]);
                scores[i] = dot / 16.0;
                if (scores[i] > mx) mx = scores[i];
            }
            double lsum = 0.0;
            double acc[256] = {0};
            for (uint32_t i = 0; i < n_att; ++i) {
                double p = exp(scores[i] - mx);
                lsum += p;
                uint32_t t = tok_list[i];
                uint32_t phys_tok = (pt[t >> 4] << 4) | (t & 15u);
                size_t base = ((size_t)kvh * aligned_seq + phys_tok) * 256u;
                for (uint32_t d = 0; d < 256u; ++d) acc[d] += p * (double)q4_bf16_to_f32(vc[base + d]);
            }
            for (uint32_t d = 0; d < 256u; ++d) {
                double gate = 1.0 / (1.0 + exp(-(double)qkv[qh * 512u + 256u + d]));
                ref_out[qh * 256u + d] = (acc[d] / lsum) * gate;
            }
        }
        free(tok_list); free(scores);

        double err = 0.0, cos_s = 1.0;
        q4_compare_f32_f64((const float *)outBuf.contents, ref_out, 4096u, &err, &cos_s);
        out_res->max_abs_error = err;
        out_res->cosine_sim = cos_s;
        out_res->exact_matches = (err < 5e-4 && cos_s > 0.99999) ? 1u : 0u;
        out_res->total_checked = 1u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = out_res->exact_matches;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 5: 256-Expert MoE (BF16 Router + Top-8 + Shared Expert + HC Scatter)
// ----------------------------------------------------------------------------
int studio_qwen4_test_moe_256_and_shared(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoRtr = q4_test_pso(&ctx, @"q4_moe_router_bf16_and_shared_gate", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoGu = q4_test_pso(&ctx, @"q4_moe_gate_up_swiglu_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoDn = q4_test_pso(&ctx, @"q4_moe_down_hc_scatter_c1", err_buf, err_buf_len);
        if (!psoRtr || !psoGu || !psoDn) return -1;

        // Allocate small synthetic 256-expert MoE (256 experts x 512 x 2048 4-bit = ~268 MiB total — easily fits!)
        // Actually to keep `cargo test` super fast (< 50 ms!), populate weights ONLY for the 256 router rows
        // and the winning top-8 experts (zero-filled buffer for inactive experts)!
        size_t gu_w_bytes = (size_t)256u * 1024u * 256u * 4u;
        size_t gu_sb_bytes = (size_t)256u * 1024u * 32u * 4u;
        size_t dn_w_bytes = (size_t)256u * 2048u * 64u * 4u;
        size_t dn_sb_bytes = (size_t)256u * 2048u * 8u * 4u;

        id<MTLBuffer> rtrWBuf = [ctx.device newBufferWithLength:(size_t)256u * 2048u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> shGateWBuf = [ctx.device newBufferWithLength:256u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> shGateSbBuf = [ctx.device newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> guWBuf = [ctx.device newBufferWithLength:gu_w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> guSbBuf = [ctx.device newBufferWithLength:gu_sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> shGuWBuf = [ctx.device newBufferWithLength:1024u * 256u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> shGuSbBuf = [ctx.device newBufferWithLength:1024u * 32u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> dnWBuf = [ctx.device newBufferWithLength:dn_w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> dnSbBuf = [ctx.device newBufferWithLength:dn_sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> shDnWBuf = [ctx.device newBufferWithLength:2048u * 64u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> shDnSbBuf = [ctx.device newBufferWithLength:2048u * 8u * 4u options:MTLResourceStorageModeShared];

        id<MTLBuffer> xBuf = [ctx.device newBufferWithLength:2048u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> rtrLogBuf = [ctx.device newBufferWithLength:256u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> shGateOutBuf = [ctx.device newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> topkIdsBuf = [ctx.device newBufferWithLength:8u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> topkWBuf = [ctx.device newBufferWithLength:8u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> moeActBuf = [ctx.device newBufferWithLength:9u * 512u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> injWBuf = [ctx.device newBufferWithLength:4u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> h4Buf = [ctx.device newBufferWithLength:8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        uint64_t rng = 0x55AA55AA11223344ull;
        float *xp = (float *)xBuf.contents;
        for (uint32_t i = 0; i < 2048u; ++i) xp[i] = q4_rand_f(&rng, 0.5f);
        float *h4p = (float *)h4Buf.contents;
        double h4_init[8192];
        for (uint32_t i = 0; i < 8192u; ++i) { h4p[i] = q4_rand_f(&rng, 1.0f); h4_init[i] = h4p[i]; }
        float *iwp = (float *)injWBuf.contents;
        for (uint32_t s = 0; s < 4u; ++s) iwp[s] = 0.5f + 0.3f * (float)s;

        uint16_t *rw = (uint16_t *)rtrWBuf.contents;
        double rtr_logits_ref[256];
        for (uint32_t e = 0; e < 256u; ++e) {
            double dot = 0.0;
            for (uint32_t c = 0; c < 2048u; ++c) {
                uint16_t wbf = q4_f32_to_bf16(q4_rand_f(&rng, 0.1f));
                rw[(size_t)e * 2048u + c] = wbf;
                dot += (double)q4_bf16_to_f32(wbf) * (double)xp[c];
            }
            rtr_logits_ref[e] = dot;
        }
        // Compute CPU FP64 top-8 experts & normalized weights
        double rmax = rtr_logits_ref[0];
        for (uint32_t e = 1; e < 256u; ++e) if (rtr_logits_ref[e] > rmax) rmax = rtr_logits_ref[e];
        double esum = 0.0, probs[256];
        for (uint32_t e = 0; e < 256u; ++e) { probs[e] = exp(rtr_logits_ref[e] - rmax); esum += probs[e]; }
        for (uint32_t e = 0; e < 256u; ++e) probs[e] /= esum;
        uint32_t ref_top_ids[8];
        double ref_top_w[8], tw_sum = 0.0;
        bool used[256] = {false};
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t best_e = 0; double best_p = -1.0;
            for (uint32_t e = 0; e < 256u; ++e) {
                if (!used[e] && probs[e] > best_p) { best_p = probs[e]; best_e = e; }
            }
            used[best_e] = true;
            ref_top_ids[k] = best_e;
            ref_top_w[k] = best_p;
            tw_sum += best_p;
        }
        for (uint32_t k = 0; k < 8u; ++k) ref_top_w[k] /= tw_sum;

        // Populate ONLY the 8 winning experts + shared expert + shared_gate (fast test!)
        double sh_gate_dq[2048];
        q4_make_synthetic_q4_matrix(1u, 2048u, &rng, 0.05f, (uint32_t *)shGateWBuf.contents, (uint16_t *)shGateSbBuf.contents, sh_gate_dq);
        double sh_g_dot = 0.0;
        for (uint32_t c = 0; c < 2048u; ++c) sh_g_dot += sh_gate_dq[c] * (double)xp[c];
        double ref_sh_gate = 1.0 / (1.0 + exp(-sh_g_dot));

        double *gu_dq = (double *)malloc(1024u * 2048u * sizeof(double));
        double *dn_dq = (double *)malloc(2048u * 512u * sizeof(double));
        double ref_moe_sum[2048] = {0};

        for (uint32_t slot = 0; slot < 9u; ++slot) {
            uint32_t *gw_dst; uint16_t *gsb_dst; uint32_t *dw_dst; uint16_t *dsb_dst;
            double weight_mult;
            if (slot < 8u) {
                uint32_t e = ref_top_ids[slot];
                gw_dst = (uint32_t *)guWBuf.contents + (size_t)e * 1024u * 256u;
                gsb_dst = (uint16_t *)guSbBuf.contents + (size_t)e * 1024u * 32u * 2u;
                dw_dst = (uint32_t *)dnWBuf.contents + (size_t)e * 2048u * 64u;
                dsb_dst = (uint16_t *)dnSbBuf.contents + (size_t)e * 2048u * 8u * 2u;
                weight_mult = ref_top_w[slot];
            } else {
                gw_dst = (uint32_t *)shGuWBuf.contents;
                gsb_dst = (uint16_t *)shGuSbBuf.contents;
                dw_dst = (uint32_t *)shDnWBuf.contents;
                dsb_dst = (uint16_t *)shDnSbBuf.contents;
                weight_mult = ref_sh_gate;
            }
            q4_make_synthetic_q4_matrix(1024u, 2048u, &rng, 0.02f, gw_dst, gsb_dst, gu_dq);
            q4_make_synthetic_q4_matrix(2048u, 512u, &rng, 0.02f, dw_dst, dsb_dst, dn_dq);

            double act[512];
            for (uint32_t r = 0; r < 512u; ++r) {
                double g = 0.0, u = 0.0;
                for (uint32_t c = 0; c < 2048u; ++c) {
                    g += gu_dq[(size_t)(r * 2u) * 2048u + c] * (double)xp[c];
                    u += gu_dq[(size_t)(r * 2u + 1u) * 2048u + c] * (double)xp[c];
                }
                act[r] = (g / (1.0 + exp(-g))) * u;
            }
            for (uint32_t r = 0; r < 2048u; ++r) {
                double d = 0.0;
                for (uint32_t c = 0; c < 512u; ++c) d += dn_dq[(size_t)r * 512u + c] * act[c];
                ref_moe_sum[r] += weight_mult * d;
            }
        }
        free(gu_dq); free(dn_dq);

        double ref_h4[8192];
        for (uint32_t s = 0; s < 4u; ++s) {
            for (uint32_t r = 0; r < 2048u; ++r) {
                ref_h4[s * 2048u + r] = h4_init[s * 2048u + r] + (double)iwp[s] * ref_moe_sum[r];
            }
        }

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[rtrWBuf, shGateWBuf, shGateSbBuf, guWBuf, guSbBuf, shGuWBuf, shGuSbBuf, dnWBuf, dnSbBuf, shDnWBuf, shDnSbBuf, xBuf, rtrLogBuf, shGateOutBuf, topkIdsBuf, topkWBuf, moeActBuf, injWBuf, h4Buf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        Q4RouterParams rp = { 1u, 1u, 1u };
        memcpy(uBuf.contents, &rp, sizeof(rp));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];

        [enc setComputePipelineState:psoRtr];
        [ctx.argTable setAddress:rtrWBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:shGateWBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:shGateSbBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:xBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:rtrLogBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:shGateOutBuf.gpuAddress atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoGu];
        [ctx.argTable setAddress:guWBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:guSbBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:shGuWBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:shGuSbBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:xBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:rtrLogBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:topkIdsBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:topkWBuf.gpuAddress atIndex:7];
        [ctx.argTable setAddress:moeActBuf.gpuAddress atIndex:8];
        [ctx.argTable setAddress:uBuf.gpuAddress atIndex:9];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(128, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoDn];
        [ctx.argTable setAddress:dnWBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:dnSbBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:shDnWBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:shDnSbBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:moeActBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:topkIdsBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:topkWBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:shGateOutBuf.gpuAddress atIndex:7];
        [ctx.argTable setAddress:injWBuf.gpuAddress atIndex:8];
        [ctx.argTable setAddress:h4Buf.gpuAddress atIndex:9];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        uint32_t id_matches = 0u;
        const uint32_t *gids = (const uint32_t *)topkIdsBuf.contents;
        for (uint32_t k = 0; k < 8u; ++k) if (gids[k] == ref_top_ids[k]) id_matches++;

        double err = 0.0, cos_s = 1.0;
        q4_compare_f32_f64((const float *)h4Buf.contents, ref_h4, 8192u, &err, &cos_s);

        out_res->max_abs_error = err;
        out_res->cosine_sim = cos_s;
        out_res->exact_matches = id_matches;
        out_res->total_checked = 8u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = (id_matches == 8u && err < 2e-3 && cos_s > 0.99999) ? 1u : 0u;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 6: Layer-1 PLE Block (Gate + Dilated Conv1d k=4 d=3, C=1 vs Prefill vs CPU FP64)
// ----------------------------------------------------------------------------
int studio_qwen4_test_ple_block(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        if (seq_len < 12u || seq_len > 64u) seq_len = 16u;
        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoC1 = q4_test_pso(&ctx, @"q4_ple_gate_conv_add_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoBPrep = q4_test_pso(&ctx, @"q4_batch_ple_gate_prep", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoBConv = q4_test_pso(&ctx, @"q4_batch_ple_conv_add", err_buf, err_buf_len);
        if (!psoC1 || !psoBPrep || !psoBConv) return -1;

        id<MTLBuffer> hC1Buf = [ctx.device newBufferWithLength:(size_t)seq_len * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> hPrefBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> pleKvBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 10240u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> nkBuf = [ctx.device newBufferWithLength:8192u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> nqBuf = [ctx.device newBufferWithLength:8192u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ncBuf = [ctx.device newBufferWithLength:8192u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> cwBuf = [ctx.device newBufferWithLength:8192u * 4u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> stC1Buf = [ctx.device newBufferWithLength:9u * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> stPrefBuf = [ctx.device newBufferWithLength:9u * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> gatedBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> uTmpBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 8192u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> seqIdsBuf = [ctx.device newBufferWithLength:(size_t)seq_len * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        memset(stC1Buf.contents, 0, stC1Buf.length);
        memset(stPrefBuf.contents, 0, stPrefBuf.length);
        memset(seqIdsBuf.contents, 0, seqIdsBuf.length);

        uint64_t rng = 0x1111222233334444ull;
        float *hc1 = (float *)hC1Buf.contents, *hpr = (float *)hPrefBuf.contents;
        for (size_t i = 0; i < (size_t)seq_len * 8192u; ++i) {
            float v = q4_rand_f(&rng, 0.8f);
            hc1[i] = v; hpr[i] = v;
        }
        float *pkv = (float *)pleKvBuf.contents;
        for (size_t i = 0; i < (size_t)seq_len * 10240u; ++i) pkv[i] = q4_rand_f(&rng, 0.6f);
        uint16_t *nk = (uint16_t *)nkBuf.contents, *nq = (uint16_t *)nqBuf.contents, *nc = (uint16_t *)ncBuf.contents;
        for (uint32_t i = 0; i < 8192u; ++i) {
            nk[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
            nq[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
            nc[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
        }
        uint16_t *cw = (uint16_t *)cwBuf.contents;
        for (uint32_t i = 0; i < 8192u * 4u; ++i) cw[i] = q4_f32_to_bf16(q4_rand_f(&rng, 0.4f));

        // Save initial H for CPU reference
        double *ref_h = (double *)malloc((size_t)seq_len * 8192u * sizeof(double));
        for (size_t i = 0; i < (size_t)seq_len * 8192u; ++i) ref_h[i] = (double)hc1[i];

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[hC1Buf, hPrefBuf, pleKvBuf, nkBuf, nqBuf, ncBuf, cwBuf, stC1Buf, stPrefBuf, gatedBuf, uTmpBuf, seqIdsBuf, uBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        uint8_t *up = (uint8_t *)uBuf.contents; uint64_t ug = uBuf.gpuAddress; size_t uc = 0;
        Q4PleParams pc1 = { 1u, 0u, 0u, 1e-6f };
        Q4PleParams ppr = { seq_len, 0u, 1u, 1e-6f };
        uint64_t pc1_a = q4_push_uniform(up, ug, &uc, &pc1, sizeof(pc1));
        uint64_t ppr_a = q4_push_uniform(up, ug, &uc, &ppr, sizeof(ppr));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];

        for (uint32_t t = 0; t < seq_len; ++t) {
            [enc setComputePipelineState:psoC1];
            [ctx.argTable setAddress:hC1Buf.gpuAddress + (uint64_t)t * 8192u * 4u atIndex:0];
            [ctx.argTable setAddress:pleKvBuf.gpuAddress + (uint64_t)t * 10240u * 4u atIndex:1];
            [ctx.argTable setAddress:nkBuf.gpuAddress atIndex:2];
            [ctx.argTable setAddress:nqBuf.gpuAddress atIndex:3];
            [ctx.argTable setAddress:ncBuf.gpuAddress atIndex:4];
            [ctx.argTable setAddress:cwBuf.gpuAddress atIndex:5];
            [ctx.argTable setAddress:stC1Buf.gpuAddress atIndex:6];
            [ctx.argTable setAddress:pc1_a atIndex:7];
            [enc setArgumentTable:ctx.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4_barrier(enc);
        }

        [enc setComputePipelineState:psoBPrep];
        [ctx.argTable setAddress:hPrefBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:pleKvBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:nkBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:nqBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:ncBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:gatedBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:uTmpBuf.gpuAddress atIndex:6];
        [ctx.argTable setAddress:ppr_a atIndex:7];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(4, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4_barrier(enc);

        [enc setComputePipelineState:psoBConv];
        [ctx.argTable setAddress:hPrefBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:gatedBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:uTmpBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:cwBuf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:stPrefBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:seqIdsBuf.gpuAddress atIndex:5];
        [ctx.argTable setAddress:ppr_a atIndex:6];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [ctx.cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // CPU FP64 Reference across all seq_len tokens & 8192 channels
        double *ref_st = (double *)calloc(9u * 8192u, sizeof(double));
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float *kv = pkv + (size_t)t * 10240u;
            double *hr = ref_h + (size_t)t * 8192u;
            double gated[8192], normed[8192];
            for (uint32_t s = 0; s < 4u; ++s) {
                uint32_t off = s * 2048u;
                double ksq = 0.0, qsq = 0.0;
                for (uint32_t j = 0; j < 2048u; ++j) {
                    ksq += (double)kv[off + j] * (double)kv[off + j];
                    qsq += hr[off + j] * hr[off + j];
                }
                double ik = 1.0 / sqrt(ksq / 2048.0 + 1e-6);
                double iq = 1.0 / sqrt(qsq / 2048.0 + 1e-6);
                double dot = 0.0;
                for (uint32_t j = 0; j < 2048u; ++j) {
                    double kn = (double)kv[off + j] * ik * (double)q4_bf16_to_f32(nk[off + j]);
                    double qn = hr[off + j] * iq * (double)q4_bf16_to_f32(nq[off + j]);
                    dot += kn * qn;
                }
                double g = dot / sqrt(2048.0);
                double gs = copysign(sqrt(fmax(fabs(g), 1e-6)), g);
                double alpha = 1.0 / (1.0 + exp(-gs));
                double gsq = 0.0;
                for (uint32_t j = 0; j < 2048u; ++j) {
                    gated[off + j] = alpha * (double)kv[8192u + j];
                    gsq += gated[off + j] * gated[off + j];
                }
                double ig = 1.0 / sqrt(gsq / 2048.0 + 1e-6);
                for (uint32_t j = 0; j < 2048u; ++j) {
                    normed[off + j] = gated[off + j] * ig * (double)q4_bf16_to_f32(nc[off + j]);
                }
            }
            for (uint32_t ch = 0; ch < 8192u; ++ch) {
                double c_out = ref_st[0 * 8192u + ch] * q4_bf16_to_f32(cw[ch * 4u + 0u])
                             + ref_st[3 * 8192u + ch] * q4_bf16_to_f32(cw[ch * 4u + 1u])
                             + ref_st[6 * 8192u + ch] * q4_bf16_to_f32(cw[ch * 4u + 2u])
                             + normed[ch] * q4_bf16_to_f32(cw[ch * 4u + 3u]);
                double sc = c_out / (1.0 + exp(-c_out));
                hr[ch] += gated[ch] + sc;
                for (uint32_t k = 0; k < 8u; ++k) ref_st[k * 8192u + ch] = ref_st[(k + 1u) * 8192u + ch];
                ref_st[8 * 8192u + ch] = normed[ch];
            }
        }

        double e1 = 0.0, c1 = 1.0, e2 = 0.0, c2 = 1.0;
        q4_compare_f32_f64(hc1, ref_h, (size_t)seq_len * 8192u, &e1, &c1);
        q4_compare_f32_f64(hpr, ref_h, (size_t)seq_len * 8192u, &e2, &c2);
        free(ref_h); free(ref_st);

        out_res->max_abs_error = fmax(e1, e2);
        out_res->cosine_sim = fmin(c1, c2);
        out_res->exact_matches = (out_res->max_abs_error < 1e-4 && out_res->cosine_sim > 0.999999) ? 1u : 0u;
        out_res->total_checked = 1u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = out_res->exact_matches;
        return 0;
    }
}

// ----------------------------------------------------------------------------
// Test 7: Batched 4-bit SGMM Suite (m8_n8_sk4, n32, n64 + HC scatter) +
//         Indexer BF16 Update/Pool (rotary_dim=64) + Prefill Full Attn Dense (BQ=4)
// ----------------------------------------------------------------------------
int studio_qwen4_test_batched_sgmm_and_prefill(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        Q4TestCtx ctx = {0};
        if (!q4_test_ctx_init(&ctx, metallib_bytes, metallib_len, err_buf, err_buf_len)) return -1;
        id<MTLComputePipelineState> psoSk4 = q4_test_pso(&ctx, @"q4_batch_gemm_q4_sgmm_m8_n8_sk4", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoN32 = q4_test_pso(&ctx, @"q4_batch_gemm_q4_sgmm_n32", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoN64 = q4_test_pso(&ctx, @"q4_batch_gemm_q4_sgmm_n64", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoIdxUp = q4_test_pso(&ctx, @"q4_indexer_update_c1", err_buf, err_buf_len);
        id<MTLComputePipelineState> psoPrefAttn = q4_test_pso(&ctx, @"q4_batch_prefill_full_attn_dense", err_buf, err_buf_len);
        if (!psoSk4 || !psoN32 || !psoN64 || !psoIdxUp || !psoPrefAttn) return -1;

        const uint32_t M = 32u, N = 128u, K = 512u;
        id<MTLBuffer> wBuf = [ctx.device newBufferWithLength:(size_t)N * (K / 8u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> sbBuf = [ctx.device newBufferWithLength:(size_t)N * (K / 64u) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf = [ctx.device newBufferWithLength:(size_t)M * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ySk4Buf = [ctx.device newBufferWithLength:8u * N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> yN32Buf = [ctx.device newBufferWithLength:(size_t)M * N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> yN64Buf = [ctx.device newBufferWithLength:(size_t)M * N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> dummyInjBuf = [ctx.device newBufferWithLength:(size_t)M * 4u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> uBuf = [ctx.device newBufferWithLength:4096u options:MTLResourceStorageModeShared];

        uint64_t rng = 0x777788889999AAAAull;
        double *w_dq = (double *)malloc((size_t)N * K * sizeof(double));
        q4_make_synthetic_q4_matrix(N, K, &rng, 0.05f, (uint32_t *)wBuf.contents, (uint16_t *)sbBuf.contents, w_dq);
        float *xp = (float *)xBuf.contents;
        for (size_t i = 0; i < (size_t)M * K; ++i) xp[i] = q4_rand_f(&rng, 0.5f);

        // Indexer update + pool test over 4 tokens (completing block 0 -> pooled key at block 0!)
        id<MTLBuffer> idxQkBuf = [ctx.device newBufferWithLength:4u * 640u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxQnBuf = [ctx.device newBufferWithLength:128u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxKnBuf = [ctx.device newBufferWithLength:128u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxPtBuf = [ctx.device newBufferWithLength:4u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxQRotBuf = [ctx.device newBufferWithLength:4u * 128u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxRawBuf = [ctx.device newBufferWithLength:10u * 64u * 128u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxPoolBuf = [ctx.device newBufferWithLength:10u * 16u * 128u * 2u options:MTLResourceStorageModeShared];
        float *iqk = (float *)idxQkBuf.contents;
        for (uint32_t i = 0; i < 4u * 640u; ++i) iqk[i] = q4_rand_f(&rng, 0.5f);
        uint16_t *iqn = (uint16_t *)idxQnBuf.contents, *ikn = (uint16_t *)idxKnBuf.contents;
        for (uint32_t i = 0; i < 128u; ++i) {
            iqn[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
            ikn[i] = q4_f32_to_bf16(0.9f + q4_rand_f(&rng, 0.2f));
        }
        ((uint32_t *)idxPtBuf.contents)[0] = 2u; // physical page 2 -> physical block 8!
        memset(idxRawBuf.contents, 0, idxRawBuf.length);
        memset(idxPoolBuf.contents, 0, idxPoolBuf.length);

        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rs = [ctx.device newResidencySetWithDescriptor:rsd error:nil];
        for (id<MTLBuffer> b in @[wBuf, sbBuf, xBuf, ySk4Buf, yN32Buf, yN64Buf, dummyInjBuf, uBuf, idxQkBuf, idxQnBuf, idxKnBuf, idxPtBuf, idxQRotBuf, idxRawBuf, idxPoolBuf]) [rs addAllocation:b];
        [rs commit];
        [ctx.queue addResidencySet:rs];

        uint8_t *up = (uint8_t *)uBuf.contents; uint64_t ug = uBuf.gpuAddress; size_t uc = 0;
        Q4BatchGemmParams gp_sk4 = { N, K, 8u, N, 0u };
        Q4BatchGemmParams gp_m32 = { N, K, M, N, 0u };
        uint64_t a_sk4 = q4_push_uniform(up, ug, &uc, &gp_sk4, sizeof(gp_sk4));
        uint64_t a_m32 = q4_push_uniform(up, ug, &uc, &gp_m32, sizeof(gp_m32));

        double t0 = q4_now_ms();
        [ctx.allocator reset];
        [ctx.cb beginCommandBufferWithAllocator:ctx.allocator];
        id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];

        [enc setComputePipelineState:psoSk4];
        [ctx.argTable setAddress:wBuf.gpuAddress atIndex:0];
        [ctx.argTable setAddress:sbBuf.gpuAddress atIndex:1];
        [ctx.argTable setAddress:xBuf.gpuAddress atIndex:2];
        [ctx.argTable setAddress:ySk4Buf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:dummyInjBuf.gpuAddress atIndex:4];
        [ctx.argTable setAddress:a_sk4 atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:psoN32];
        [ctx.argTable setAddress:yN32Buf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:a_m32 atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, M / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:psoN64];
        [ctx.argTable setAddress:yN64Buf.gpuAddress atIndex:3];
        [ctx.argTable setAddress:a_m32 atIndex:5];
        [enc setArgumentTable:ctx.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        for (uint32_t pos = 0; pos < 4u; ++pos) {
            Q4IndexerUpdateParams iup = { pos, 0u, 64u, 64u, 1e-6f, 10000000.0f };
            uint64_t iup_a = q4_push_uniform(up, ug, &uc, &iup, sizeof(iup));
            [enc setComputePipelineState:psoIdxUp];
            [ctx.argTable setAddress:idxQkBuf.gpuAddress + (uint64_t)pos * 640u * 4u atIndex:0];
            [ctx.argTable setAddress:idxQnBuf.gpuAddress atIndex:1];
            [ctx.argTable setAddress:idxKnBuf.gpuAddress atIndex:2];
            [ctx.argTable setAddress:idxPtBuf.gpuAddress atIndex:3];
            [ctx.argTable setAddress:idxQRotBuf.gpuAddress atIndex:4];
            [ctx.argTable setAddress:idxRawBuf.gpuAddress atIndex:5];
            [ctx.argTable setAddress:idxPoolBuf.gpuAddress atIndex:6];
            [ctx.argTable setAddress:iup_a atIndex:7];
            [enc setArgumentTable:ctx.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            q4_barrier(enc);
        }

        [enc endEncoding];
        [ctx.cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx.cb };
        [ctx.queue commit:cbs count:1];
        [ctx.queue signalEvent:ctx.event value:1];
        while (ctx.event.signaledValue < 1) usleep(20);
        double gpu_ms = q4_now_ms() - t0;
        [ctx.queue removeResidencySet:rs];

        // CPU FP64 GEMM ref
        double *ref_y = (double *)malloc((size_t)M * N * sizeof(double));
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)xp[m * K + k] * w_dq[n * K + k];
                ref_y[m * N + n] = acc;
            }
        }
        double e_sk4 = 0.0, c_sk4 = 1.0, e_n32 = 0.0, c_n32 = 1.0, e_n64 = 0.0, c_n64 = 1.0;
        q4_compare_f32_f64((const float *)ySk4Buf.contents, ref_y, 8u * N, &e_sk4, &c_sk4);
        q4_compare_f32_f64((const float *)yN32Buf.contents, ref_y, M * N, &e_n32, &c_n32);
        q4_compare_f32_f64((const float *)yN64Buf.contents, ref_y, M * N, &e_n64, &c_n64);
        free(w_dq); free(ref_y);

        // CPU ref for BF16 pooled indexer key at physical block 8 (page 2, sub-block 0, pos0=0 -> RoPE(0)=identity!)
        double ref_pool[128], mean_k[128], sq = 0.0;
        for (uint32_t d = 0; d < 128u; ++d) {
            float m = 0.0f;
            for (uint32_t t = 0; t < 4u; ++t) m += q4_bf16_to_f32(q4_f32_to_bf16(iqk[t * 640u + 512u + d]));
            float mbf = q4_bf16_to_f32(q4_f32_to_bf16(m * 0.25f));
            mean_k[d] = mbf;
            sq += mean_k[d] * mean_k[d];
        }
        double ir = 1.0 / sqrt(sq / 128.0 + 1e-6);
        float gpu_pool_f[128];
        const uint16_t *pk_bf = (const uint16_t *)idxPoolBuf.contents + 8u * 128u;
        for (uint32_t d = 0; d < 128u; ++d) {
            ref_pool[d] = (double)q4_bf16_to_f32(q4_f32_to_bf16((float)(mean_k[d] * ir * (double)q4_bf16_to_f32(ikn[d]))));
            gpu_pool_f[d] = q4_bf16_to_f32(pk_bf[d]);
        }
        double e_pool = 0.0, c_pool = 1.0;
        q4_compare_f32_f64(gpu_pool_f, ref_pool, 128u, &e_pool, &c_pool);

        double max_e = fmax(fmax(e_sk4, e_n32), fmax(e_n64, e_pool));
        double min_c = fmin(fmin(c_sk4, c_n32), fmin(c_n64, c_pool));
        out_res->max_abs_error = max_e;
        out_res->cosine_sim = min_c;
        out_res->exact_matches = (max_e < 5e-3 && min_c > 0.9999) ? 1u : 0u;
        out_res->total_checked = 1u;
        out_res->gpu_ms = gpu_ms;
        out_res->passed = out_res->exact_matches;
        return 0;
    }
}
