#import "qwen3_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import <sys/mman.h>
#import <time.h>

// The scratch capacity and dispatch limit must agree at every context length.
static const uint32_t Q3_MAX_DECODE_SPLITS = 64;

static void set_err(char *err_buf, size_t err_buf_len, NSString *msg) {
    if (!err_buf || err_buf_len == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Qwen3 Metal 4 error";
    snprintf(err_buf, err_buf_len, "%s", utf8 ? utf8 : "unknown Qwen3 Metal 4 error");
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    uint32_t dim;
    float eps;
} RmsNormParams;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t add_residual;
} GemvQ4Params;

typedef struct {
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t max_seq_len;
    float rms_eps;
    float rope_theta;
} QkRopeKvParams;

typedef struct {
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t max_seq_len;
    float scale;
    float rms_eps;
    uint32_t num_splits;
} AttnParams;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t batch_size;
    uint32_t add_residual;
    uint32_t y_stride;
} BatchGemmQ4Params;

typedef struct {
    uint32_t layer_idx;
    uint32_t max_seq_len;
    uint32_t batch_size;
    uint32_t max_blocks_per_seq;
    float scale;
    float rms_eps;
} BatchQkRopeParams;

typedef struct {
    uint32_t layer_idx;
    uint32_t max_seq_len;
    uint32_t batch_size;
    uint32_t max_blocks_per_seq;
    uint32_t num_splits;
    uint32_t is_single_seq_prefill;
    uint32_t shared_blocks[4];
} BatchAttnParams;

typedef struct {
    uint64_t src_off;
    uint64_t dst_off;
    uint64_t len_bytes;
    uint64_t shard_len;
} PackCopyParams;

typedef struct {
    uint64_t s_off;
    uint64_t b_off;
    uint64_t dst_u32_off;
    uint64_t count_pairs;
} PackSb2Params;

typedef struct {
    uint64_t g_off;
    uint64_t u_off;
    uint64_t dst_off;
    uint64_t g_shard_len;
    uint64_t u_shard_len;
    uint32_t num_rows;
    uint32_t row_bytes;
} PackRowsParams;

typedef struct {
    uint64_t gs_off;
    uint64_t gb_off;
    uint64_t us_off;
    uint64_t ub_off;
    uint64_t dst_u32_off;
    uint32_t num_rows;
    uint32_t groups_per_row;
} PackRowsSb2Params;

typedef struct {
    uint32_t vocab_size;
    float temperature;
    float top_p;
    uint32_t top_k;
    float rep_penalty;
    uint32_t use_gpu_prev_token;
    uint32_t rng_seed_lo;
    uint32_t rng_seed_hi;
} SampleParams;

@interface StudioWeightArenaHolder : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLBuffer> buffer;
@end

@implementation StudioWeightArenaHolder
@end

@interface StudioQwen3Holder : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator1;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer1;
@property (nonatomic, strong) id<MTL4ArgumentTable> argTable;
@property (nonatomic, strong) id<MTL4CounterHeap> counterHeap;
@property (nonatomic, strong) id<MTLResidencySet> residencySet;
@property (nonatomic, strong) id<MTLSharedEvent> sharedEvent;
@property (nonatomic, assign) uint64_t nextEventValue;

@property (nonatomic, strong) id<MTLBuffer> weightArenaBuf;
@property (nonatomic, strong) id<MTLBuffer> kCacheBuf;
@property (nonatomic, strong) id<MTLBuffer> vCacheBuf;

// Scratch activation buffers (all MTLResourceStorageModeShared, zero allocation per step)
@property (nonatomic, strong) id<MTLBuffer> hBuf;           // [2048] f32
@property (nonatomic, strong) id<MTLBuffer> hNormBuf;       // [2048] f32
@property (nonatomic, strong) id<MTLBuffer> qBuf;           // [4096] f32
@property (nonatomic, strong) id<MTLBuffer> kBuf;           // [512]  f32
@property (nonatomic, strong) id<MTLBuffer> vBuf;           // [512]  f32
@property (nonatomic, strong) id<MTLBuffer> attnOutBuf;     // [4096] f32
@property (nonatomic, strong) id<MTLBuffer> routerLogitsBuf;// [128]  f32
@property (nonatomic, strong) id<MTLBuffer> topkIdsBuf;     // [8]    u32
@property (nonatomic, strong) id<MTLBuffer> topkWeightsBuf; // [8]    f32
@property (nonatomic, strong) id<MTLBuffer> moeActBuf;      // [8*768] f32
@property (nonatomic, strong) id<MTLBuffer> logitsBuf;      // [151936] f32
@property (nonatomic, strong) id<MTLBuffer> argmaxPartialValBuf; // [32] f32
@property (nonatomic, strong) id<MTLBuffer> argmaxPartialIdxBuf; // [32] u32
@property (nonatomic, strong) id<MTLBuffer> argmaxOutBuf;   // [1]    u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> argmaxOutBuf1;  // [1]    u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> traceBuf;       // [8*2048] f32
@property (nonatomic, strong) id<MTLBuffer> uniformBuf;     // 128 KiB bump ring (slot 0)
@property (nonatomic, strong) id<MTLBuffer> uniformBuf1;    // 128 KiB bump ring (slot 1)
@property (nonatomic, strong) id<MTLBuffer> identityPageTableBuf; // [num_blocks] u32 = 0..num_blocks-1
@property (nonatomic, strong) id<MTLBuffer> customPageTableBuf;   // [num_blocks] u32 for paged C=1 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> customPageTableBuf1;  // [num_blocks] u32 for paged C=1 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> splitMBuf;      // [32 * Q3_MAX_DECODE_SPLITS] f32
@property (nonatomic, strong) id<MTLBuffer> splitLBuf;      // [32 * Q3_MAX_DECODE_SPLITS] f32
@property (nonatomic, strong) id<MTLBuffer> splitOBuf;      // [32 * Q3_MAX_DECODE_SPLITS * 128] f32
@property (nonatomic, strong) id<MTLBuffer> recentRingBuf;     // [66] u32
@property (nonatomic, strong) id<MTLBuffer> sampleCandIdxBuf;  // [4096] u32
@property (nonatomic, strong) id<MTLBuffer> sampleCandValBuf;  // [4096] f32
@property (nonatomic, strong) id<MTLBuffer> sampleCandCntBuf;  // [1] u32

// Batched prefill / concurrent decode scratch buffers (~48 MiB total, zero alloc per step)
@property (nonatomic, strong) id<MTLBuffer> batchTokenIdsBuf;     // [512] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchTokenIdsBuf1;    // [512] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> batchPositionsBuf;    // [512] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchPositionsBuf1;   // [512] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> batchSeqIdsBuf;       // [512] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchSeqIdsBuf1;      // [512] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> batchLogitIndicesBuf; // [64] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchLogitIndicesBuf1;// [64] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> ropeInvFreqBuf;       // [64] f32 precomputed once on GPU!
@property (nonatomic, strong) id<MTLBuffer> batchSeqPageTablesBuf;// [16 * num_blocks] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchSeqPageTablesBuf1;// [16 * num_blocks] u32 (slot 1)
@property (nonatomic, strong) id<MTLBuffer> batchHBuf;            // [128 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchHNormBuf;        // [128 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchQkvBuf;          // [128 * 5120] f32
@property (nonatomic, strong) id<MTLBuffer> batchAttnOutBuf;      // [128 * 4096] f32
@property (nonatomic, strong) id<MTLBuffer> batchSplitMBuf;       // [16 * 32 * 16] f32
@property (nonatomic, strong) id<MTLBuffer> batchSplitLBuf;       // [16 * 32 * 16] f32
@property (nonatomic, strong) id<MTLBuffer> batchSplitOBuf;       // [16 * 32 * 16 * 128] f32
@property (nonatomic, strong) id<MTLBuffer> batchRouterLogitsBuf; // [128 * 128] f32
@property (nonatomic, strong) id<MTLBuffer> batchTopkIdsBuf;      // [128 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchTopkWeightsBuf;  // [128 * 8] f32
@property (nonatomic, strong) id<MTLBuffer> batchExpertCountsBuf; // [128] u32
@property (nonatomic, strong) id<MTLBuffer> batchExpertOffsetsBuf;// [129] u32
@property (nonatomic, strong) id<MTLBuffer> batchActiveExpertsBuf;// [129] u32
@property (nonatomic, strong) id<MTLBuffer> batchMoeTileExpertBuf;// [512] u32
@property (nonatomic, strong) id<MTLBuffer> batchMoeTileC0Buf;    // [512] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedTokBuf;    // [128 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedSlotBuf;   // [128 * 8] u32
@property (nonatomic, strong) id<MTLBuffer> batchSortedWeightBuf; // [128 * 8] f32
@property (nonatomic, strong) id<MTLBuffer> batchMoeActBuf;       // [128 * 8 * 768] f32
@property (nonatomic, strong) id<MTLBuffer> batchMoeOutBuf;       // [128 * 8 * 2048] f32
@property (nonatomic, strong) id<MTLBuffer> batchLogitsBuf;       // [16 * 151936] f32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxPvBuf;     // [16 * 32] f32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxPiBuf;     // [16 * 32] u32
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxOutBuf;    // [64] u32 (slot 0)
@property (nonatomic, strong) id<MTLBuffer> batchArgmaxOutBuf1;   // [64] u32 (slot 1)

@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) id<MTLComputePipelineState> psoEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFusedRmsQkv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoOProj;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGemvQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaAttn;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaSplitKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaSplitKvReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRouterGemv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeGateUp;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeDown;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmaxStage1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmax;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSampleRepPenalty;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSampleCollectCands;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSampleSelectToken;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCopyTrace;

// Batched PSOs
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchFinalRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmQ4Sgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmQ4SgmmN64;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmQ4SgmmM8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchGemmQ4SgmmM8N8Sk4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchQkRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchPrefillAttnSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchDecodeSplitKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchDecodeReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouterQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchFusedRmsRouterQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouterQ8Sgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouterTopk8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchRouteBucket;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchTopk8AndBucket;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeGateUp;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeGateUpSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeGateUpSgmmM32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeDown;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeDownSgmm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeDownSgmmM32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchMoeReduceRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchArgmaxStage1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBatchArgmax;

@property (nonatomic, assign) Q3ModelAddrs addrs;
@property (nonatomic, assign) uint32_t maxSeqLen;
@property (nonatomic, assign) float rmsEps;
@property (nonatomic, assign) float ropeTheta;
@end

@implementation StudioQwen3Holder
@end

static inline uint64_t push_uniform(
    uint8_t *base_ptr,
    uint64_t base_gpu,
    size_t *cursor,
    const void *data,
    size_t len)
{
    size_t off = *cursor;
    memcpy(base_ptr + off, data, len);
    *cursor = off + ((len + 63u) & ~(size_t)63u); // 64-byte aligned slots
    return base_gpu + (uint64_t)off;
}

StudioWeightArena *studio_weight_arena_alloc(
    size_t total_bytes,
    uint8_t **out_host_ptr,
    uint64_t *out_gpu_addr,
    char *err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_err(err_buf, err_buf_len, @"MTLCreateSystemDefaultDevice() returned nil");
            return NULL;
        }
        if (!device.hasUnifiedMemory) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' does not have Apple Silicon unified memory", device.name]);
            return NULL;
        }
        if (![device supportsFamily:MTLGPUFamilyApple9]) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' does not support Apple GPU Family 9+ (Apple M3/M4+ required)", device.name]);
            return NULL;
        }
        if (![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' does not support Metal 4 API", device.name]);
            return NULL;
        }
        size_t aligned_len = (total_bytes + 16383u) & ~(size_t)16383u;
        if (aligned_len > device.maxBufferLength) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Weight arena %.2f GiB exceeds device maxBufferLength (%.2f GiB)", (double)aligned_len / (1024.0 * 1024.0 * 1024.0), (double)device.maxBufferLength / (1024.0 * 1024.0 * 1024.0)]);
            return NULL;
        }
        id<MTLBuffer> buf = [device newBufferWithLength:aligned_len options:MTLResourceStorageModeShared];
        if (!buf) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Failed to allocate %.2f GiB weight arena MTLBuffer", (double)aligned_len / (1024.0 * 1024.0 * 1024.0)]);
            return NULL;
        }
        buf.label = @"studio.qwen3.weights_arena";

        StudioWeightArenaHolder *holder = [[StudioWeightArenaHolder alloc] init];
        holder.device = device;
        holder.buffer = buf;

        if (out_host_ptr) *out_host_ptr = (uint8_t *)buf.contents;
        if (out_gpu_addr) *out_gpu_addr = buf.gpuAddress;
        return (StudioWeightArena *)CFBridgingRetain(holder);
    }
}

void studio_weight_arena_free(StudioWeightArena *arena) {
    if (!arena) return;
    @autoreleasepool {
        StudioWeightArenaHolder *h = (StudioWeightArenaHolder *)CFBridgingRelease(arena);
        (void)h;
    }
}

id<MTLBuffer> studio_weight_arena_mtl_buffer(StudioWeightArena *arena) {
    if (!arena) return nil;
    StudioWeightArenaHolder *h = (__bridge StudioWeightArenaHolder *)arena;
    return h.buffer;
}

id<MTLDevice> studio_weight_arena_mtl_device(StudioWeightArena *arena) {
    if (!arena) return nil;
    StudioWeightArenaHolder *h = (__bridge StudioWeightArenaHolder *)arena;
    return h.device;
}

static uint32_t op_shard_mask(const Q3PackOp *op) {
    if (op->kind == Q3_PACK_COPY) {
        return 1u << op->shard0;
    } else if (op->kind == Q3_PACK_INTERLEAVE_SB2 || op->kind == Q3_PACK_INTERLEAVE_ROWS) {
        return (1u << op->shard0) | (1u << op->shard1);
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
        return (1u << op->shard0) | (1u << op->shard1) | (1u << op->shard2) | (1u << op->shard3);
    }
    return 0u;
}

static void encode_pack_op(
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
        PackCopyParams cp = {
            .src_off = src_offs[0],
            .dst_off = op->dst_off,
            .len_bytes = op->len_or_count,
            .shard_len = src_lens[0],
        };
        uint64_t p_addr = push_uniform(pu_ptr, pu_gpu, pu_cur, &cp, sizeof(cp));
        [penc setComputePipelineState:psoPackCopy];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:dst_gpu atIndex:1];
        [arg_table setAddress:p_addr atIndex:2];
        [penc setArgumentTable:arg_table];
        uint64_t threads = (op->len_or_count + 15u) >> 4;
        NSUInteger tgs = (NSUInteger)((threads + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_SB2) {
        PackSb2Params sp = {
            .s_off = src_offs[0],
            .b_off = src_offs[1],
            .dst_u32_off = op->dst_off >> 2,
            .count_pairs = op->len_or_count,
        };
        uint64_t p_addr = push_uniform(pu_ptr, pu_gpu, pu_cur, &sp, sizeof(sp));
        [penc setComputePipelineState:psoPackSb2];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:dst_gpu atIndex:2];
        [arg_table setAddress:p_addr atIndex:3];
        [penc setArgumentTable:arg_table];
        uint64_t threads = (op->len_or_count + 3u) >> 2;
        NSUInteger tgs = (NSUInteger)((threads + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS) {
        PackRowsParams rp = {
            .g_off = src_offs[0],
            .u_off = src_offs[1],
            .dst_off = op->dst_off,
            .g_shard_len = src_lens[0],
            .u_shard_len = src_lens[1],
            .num_rows = op->param0,
            .row_bytes = op->param1,
        };
        uint64_t p_addr = push_uniform(pu_ptr, pu_gpu, pu_cur, &rp, sizeof(rp));
        [penc setComputePipelineState:psoPackRows];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:dst_gpu atIndex:2];
        [arg_table setAddress:p_addr atIndex:3];
        [penc setArgumentTable:arg_table];
        NSUInteger gx = (op->param0 < 4096u) ? op->param0 : 4096u;
        NSUInteger gy = (op->param0 + 4095u) / 4096u;
        [penc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
        PackRowsSb2Params rsp = {
            .gs_off = src_offs[0],
            .gb_off = src_offs[1],
            .us_off = src_offs[2],
            .ub_off = src_offs[3],
            .dst_u32_off = op->dst_off >> 2,
            .num_rows = op->param0,
            .groups_per_row = op->param1,
        };
        uint64_t p_addr = push_uniform(pu_ptr, pu_gpu, pu_cur, &rsp, sizeof(rsp));
        [penc setComputePipelineState:psoPackRowsSb2];
        [arg_table setAddress:src_gpus[0] atIndex:0];
        [arg_table setAddress:src_gpus[1] atIndex:1];
        [arg_table setAddress:src_gpus[2] atIndex:2];
        [arg_table setAddress:src_gpus[3] atIndex:3];
        [arg_table setAddress:dst_gpu atIndex:4];
        [arg_table setAddress:p_addr atIndex:5];
        [penc setArgumentTable:arg_table];
        uint64_t total = (uint64_t)op->param0 * (uint64_t)op->param1;
        NSUInteger tgs = (NSUInteger)((total + 255u) >> 8);
        if (tgs == 0) tgs = 1;
        [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static id<MTLBuffer> wrap_shard_subslice(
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

static StudioQwen3Engine *create_engine_impl(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const Q3ModelAddrs *addrs,
    const Q3ShardSlice *shards,
    uint32_t num_shards,
    const Q3PackOp *ops,
    uint32_t num_ops,
    uint32_t max_seq_len,
    float rms_eps,
    float rope_theta,
    double *out_gpu_pack_ms,
    double *out_engine_init_ms,
    char *err_buf,
    size_t err_buf_len)
{
    if (!arena || !addrs || max_seq_len == 0) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_engine_create");
        return NULL;
    }
    if (num_shards > 8u) {
        set_err(err_buf, err_buf_len, @"GPU pack supports at most 8 safetensors shards");
        return NULL;
    }
    @autoreleasepool {
        double t_init0 = now_ms();
        StudioWeightArenaHolder *arena_h = (__bridge StudioWeightArenaHolder *)arena;
        id<MTLDevice> device = arena_h.device;
        if (![device supportsFamily:MTLGPUFamilyApple9] || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' requires Metal 4+ and Apple GPU Family 9+ (Apple M3/M4+)", device.name]);
            return NULL;
        }

        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandAllocator> allocator1 = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        id<MTL4CommandBuffer> cb1 = [device newCommandBuffer];
        if (!queue || !allocator || !allocator1 || !cb || !cb1) {
            set_err(err_buf, err_buf_len, @"Failed to initialize Metal 4 queue/allocators/commandBuffers");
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
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"ArgumentTable failed: %@", err.localizedDescription]);
            return NULL;
        }

        MTL4CounterHeapDescriptor *ch_desc = [[MTL4CounterHeapDescriptor alloc] init];
        ch_desc.type = MTL4CounterHeapTypeTimestamp;
        ch_desc.count = 1024;
        id<MTL4CounterHeap> counter_heap = [device newCounterHeapWithDescriptor:ch_desc error:&err];
        if (!counter_heap) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"CounterHeap failed: %@", err.localizedDescription]);
            return NULL;
        }

        id<MTLSharedEvent> shared_event = [device newSharedEvent];
        dispatch_data_t lib_data = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:lib_data error:&err];
        if (!lib) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newLibraryWithData failed: %@", err.localizedDescription]);
            return NULL;
        }

        // Optional zero-copy GPU weight packing:
        // - Fast async path (48 GiB+ Macs where arena + all shards + 1 GiB fits in working set):
        //   wraps all mmap'd shards via newBufferWithBytesNoCopy and submits ONE barrier-free
        //   Metal 4 command buffer that packs 16 GiB at ~455 GB/s CONCURRENTLY while the CPU
        //   allocates KV cache/scratch buffers and compiles all 47 inference PSOs in parallel!
        // - Staged low-memory path (32-36 GiB Macs):
        //   packs one ~4 GiB shard at a time (plus page-aligned sub-slices for rare cross-shard
        //   ops) and releases each shard's residency + madvise(MADV_DONTNEED) before the next,
        //   keeping peak boot GPU residency at ~20 GiB instead of ~32 GiB!
        bool launched_gpu_pack = false;
        double t_pack_start = 0.0;
        double staged_pack_ms = 0.0;
        uint64_t pack_event_val = 0;
        id<MTLResidencySet> pack_rs = nil;
        id<MTLBuffer> pack_u_buf = nil;
        id<MTLBuffer> shard_bufs[8] = { nil };
        if (shards && num_shards > 0u && ops && num_ops > 0u) {
            t_pack_start = now_ms();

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
            id<MTLComputePipelineState> psoPackCopy = raw_pack_psos[0] ? (__bridge_transfer id<MTLComputePipelineState>)raw_pack_psos[0] : nil;
            id<MTLComputePipelineState> psoPackSb2 = raw_pack_psos[1] ? (__bridge_transfer id<MTLComputePipelineState>)raw_pack_psos[1] : nil;
            id<MTLComputePipelineState> psoPackRows = raw_pack_psos[2] ? (__bridge_transfer id<MTLComputePipelineState>)raw_pack_psos[2] : nil;
            id<MTLComputePipelineState> psoPackRowsSb2 = raw_pack_psos[3] ? (__bridge_transfer id<MTLComputePipelineState>)raw_pack_psos[3] : nil;
            if (!psoPackCopy || !psoPackSb2 || !psoPackRows || !psoPackRowsSb2) {
                set_err(err_buf, err_buf_len, @"Failed to compile GPU weight-packing PSOs");
                return NULL;
            }

            size_t u_bytes = (((size_t)num_ops * 64u) + 4095u) & ~(size_t)4095u;
            pack_u_buf = [device newBufferWithLength:u_bytes options:MTLResourceStorageModeShared];
            if (!pack_u_buf) {
                set_err(err_buf, err_buf_len, @"Failed to allocate GPU pack uniform buffer");
                return NULL;
            }

            uint64_t total_shards_bytes = 0u;
            for (uint32_t i = 0; i < num_shards; ++i) {
                total_shards_bytes += (uint64_t)((shards[i].len + 16383u) & ~(size_t)16383u);
            }
            const uint64_t arena_len_bytes = (uint64_t)arena_h.buffer.length;
            const bool use_staged_pack = (num_shards > 1u) &&
                (arena_len_bytes + total_shards_bytes + (1024ull * 1024ull * 1024ull) > device.recommendedMaxWorkingSetSize);

            uint8_t *pu_ptr = (uint8_t *)pack_u_buf.contents;
            uint64_t pu_gpu = pack_u_buf.gpuAddress;
            uint64_t dst_gpu = arena_h.buffer.gpuAddress;

            if (!use_staged_pack) {
                for (uint32_t i = 0; i < num_shards; ++i) {
                    size_t alen = (shards[i].len + 16383u) & ~(size_t)16383u;
                    shard_bufs[i] = [device newBufferWithBytesNoCopy:(void *)shards[i].ptr
                                                              length:alen
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
                    if (!shard_bufs[i]) {
                        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newBufferWithBytesNoCopy failed for shard %u (len=%zu)", i, alen]);
                        return NULL;
                    }
                }

                MTLResidencySetDescriptor *prs_desc = [[MTLResidencySetDescriptor alloc] init];
                prs_desc.initialCapacity = num_shards + 2u;
                prs_desc.label = @"studio.qwen3.gpu_pack_residency";
                pack_rs = [device newResidencySetWithDescriptor:prs_desc error:&err];
                if (!pack_rs) {
                    set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Pack ResidencySet failed: %@", err.localizedDescription]);
                    return NULL;
                }
                id<MTLAllocation> pack_allocs[10];
                uint32_t pa_cnt = 0u;
                pack_allocs[pa_cnt++] = arena_h.buffer;
                pack_allocs[pa_cnt++] = pack_u_buf;
                for (uint32_t i = 0; i < num_shards; ++i) {
                    pack_allocs[pa_cnt++] = shard_bufs[i];
                }
                [pack_rs addAllocations:pack_allocs count:pa_cnt];
                [pack_rs commit];
                [pack_rs requestResidency];
                [queue addResidencySet:pack_rs];

                size_t pu_cur = 0;
                [allocator reset];
                [cb beginCommandBufferWithAllocator:allocator];
                id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];

                for (uint32_t i = 0; i < num_ops; ++i) {
                    const Q3PackOp *op = &ops[i];
                    uint64_t src_gpus[4] = {
                        shard_bufs[op->shard0].gpuAddress,
                        shard_bufs[op->shard1].gpuAddress,
                        shard_bufs[op->shard2].gpuAddress,
                        shard_bufs[op->shard3].gpuAddress,
                    };
                    uint64_t src_offs[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                    uint64_t src_lens[4] = {
                        (uint64_t)shards[op->shard0].len,
                        (uint64_t)shards[op->shard1].len,
                        (uint64_t)shards[op->shard2].len,
                        (uint64_t)shards[op->shard3].len,
                    };
                    encode_pack_op(
                        penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                        op, dst_gpu, src_gpus, src_offs, src_lens, pu_ptr, pu_gpu, &pu_cur);
                }
                [penc endEncoding];
                [cb endCommandBuffer];
                id<MTL4CommandBuffer> cbs[1] = { cb };
                [queue commit:cbs count:1];
                pack_event_val = 1;
                [queue signalEvent:shared_event value:pack_event_val];
                launched_gpu_pack = true;
            } else {
                // Stage A: pack all single-shard ops one shard at a time (~20 GiB peak resident).
                for (uint32_t s = 0; s < num_shards; ++s) {
                    uint32_t smask = 1u << s;
                    uint32_t count_for_s = 0u;
                    for (uint32_t i = 0; i < num_ops; ++i) {
                        if (op_shard_mask(&ops[i]) == smask) count_for_s++;
                    }
                    if (count_for_s == 0u) continue;

                    size_t alen = (shards[s].len + 16383u) & ~(size_t)16383u;
                    id<MTLBuffer> s_buf = [device newBufferWithBytesNoCopy:(void *)shards[s].ptr
                                                                    length:alen
                                                                   options:MTLResourceStorageModeShared
                                                               deallocator:nil];
                    if (!s_buf) {
                        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Staged pack newBufferWithBytesNoCopy failed for shard %u (len=%zu)", s, alen]);
                        return NULL;
                    }

                    MTLResidencySetDescriptor *srs_desc = [[MTLResidencySetDescriptor alloc] init];
                    srs_desc.initialCapacity = 4;
                    srs_desc.label = @"studio.qwen3.staged_pack_residency";
                    id<MTLResidencySet> s_rs = [device newResidencySetWithDescriptor:srs_desc error:&err];
                    if (!s_rs) {
                        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Staged Pack ResidencySet failed: %@", err.localizedDescription]);
                        return NULL;
                    }
                    id<MTLAllocation> s_allocs[3] = { arena_h.buffer, pack_u_buf, s_buf };
                    [s_rs addAllocations:s_allocs count:3];
                    [s_rs commit];
                    [s_rs requestResidency];
                    [queue addResidencySet:s_rs];

                    size_t pu_cur = 0;
                    uint64_t s_gpu = s_buf.gpuAddress;
                    uint64_t s_len = (uint64_t)shards[s].len;
                    [allocator reset];
                    [cb beginCommandBufferWithAllocator:allocator];
                    id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
                    for (uint32_t i = 0; i < num_ops; ++i) {
                        const Q3PackOp *op = &ops[i];
                        if (op_shard_mask(op) != smask) continue;
                        uint64_t src_gpus[4] = { s_gpu, s_gpu, s_gpu, s_gpu };
                        uint64_t src_offs[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                        uint64_t src_lens[4] = { s_len, s_len, s_len, s_len };
                        encode_pack_op(
                            penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                            op, dst_gpu, src_gpus, src_offs, src_lens, pu_ptr, pu_gpu, &pu_cur);
                    }
                    [penc endEncoding];
                    [cb endCommandBuffer];
                    id<MTL4CommandBuffer> cbs[1] = { cb };
                    [queue commit:cbs count:1];
                    pack_event_val += 1;
                    [queue signalEvent:shared_event value:pack_event_val];
                    BOOL ok = [shared_event waitUntilSignaledValue:pack_event_val timeoutMS:60000];
                    [queue removeResidencySet:s_rs];
                    [s_rs endResidency];
                    s_rs = nil;
                    s_buf = nil;
                    (void)madvise((void *)shards[s].ptr, shards[s].len, MADV_DONTNEED);
                    if (!ok) {
                        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Timed out waiting for staged GPU pack on shard %u", s]);
                        return NULL;
                    }
                }

                // Stage B: pack any cross-shard ops by wrapping ONLY each input tensor's 16 KiB-aligned page slice.
                for (uint32_t i = 0; i < num_ops; ++i) {
                    const Q3PackOp *op = &ops[i];
                    uint32_t mask = op_shard_mask(op);
                    if (mask == 0u || (mask & (mask - 1u)) == 0u) continue;

                    uint32_t n_in = 0u;
                    uint32_t in_shards[4] = { op->shard0, op->shard1, op->shard2, op->shard3 };
                    uint64_t in_offs[4] = { op->src_off0, op->src_off1, op->src_off2, op->src_off3 };
                    uint64_t slice_len = 0u;
                    if (op->kind == Q3_PACK_INTERLEAVE_SB2) {
                        n_in = 2u;
                        slice_len = op->len_or_count * 2ull;
                    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS) {
                        n_in = 2u;
                        slice_len = (uint64_t)op->param0 * (uint64_t)op->param1;
                    } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
                        n_in = 4u;
                        slice_len = (uint64_t)op->param0 * (uint64_t)op->param1 * 2ull;
                    } else {
                        continue;
                    }

                    id<MTLBuffer> sub_bufs[4] = { nil, nil, nil, nil };
                    uint64_t src_gpus[4] = { 0, 0, 0, 0 };
                    uint64_t src_offs[4] = { 0, 0, 0, 0 };
                    uint64_t src_lens[4] = { 0, 0, 0, 0 };
                    for (uint32_t k = 0; k < n_in; ++k) {
                        sub_bufs[k] = wrap_shard_subslice(
                            device, &shards[in_shards[k]], in_offs[k], slice_len,
                            &src_offs[k], &src_lens[k]);
                        if (!sub_bufs[k]) {
                            set_err(err_buf, err_buf_len, @"Staged pack wrap_shard_subslice failed for cross-shard op");
                            return NULL;
                        }
                        src_gpus[k] = sub_bufs[k].gpuAddress;
                    }

                    MTLResidencySetDescriptor *crs_desc = [[MTLResidencySetDescriptor alloc] init];
                    crs_desc.initialCapacity = n_in + 2u;
                    crs_desc.label = @"studio.qwen3.staged_xshard_residency";
                    id<MTLResidencySet> c_rs = [device newResidencySetWithDescriptor:crs_desc error:&err];
                    if (!c_rs) {
                        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Cross-shard Pack ResidencySet failed: %@", err.localizedDescription]);
                        return NULL;
                    }
                    id<MTLAllocation> c_allocs[6];
                    uint32_t ca_cnt = 0u;
                    c_allocs[ca_cnt++] = arena_h.buffer;
                    c_allocs[ca_cnt++] = pack_u_buf;
                    for (uint32_t k = 0; k < n_in; ++k) c_allocs[ca_cnt++] = sub_bufs[k];
                    [c_rs addAllocations:c_allocs count:ca_cnt];
                    [c_rs commit];
                    [c_rs requestResidency];
                    [queue addResidencySet:c_rs];

                    size_t pu_cur = 0;
                    [allocator reset];
                    [cb beginCommandBufferWithAllocator:allocator];
                    id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
                    encode_pack_op(
                        penc, arg_table, psoPackCopy, psoPackSb2, psoPackRows, psoPackRowsSb2,
                        op, dst_gpu, src_gpus, src_offs, src_lens, pu_ptr, pu_gpu, &pu_cur);
                    [penc endEncoding];
                    [cb endCommandBuffer];
                    id<MTL4CommandBuffer> cbs[1] = { cb };
                    [queue commit:cbs count:1];
                    pack_event_val += 1;
                    [queue signalEvent:shared_event value:pack_event_val];
                    BOOL ok = [shared_event waitUntilSignaledValue:pack_event_val timeoutMS:60000];
                    [queue removeResidencySet:c_rs];
                    [c_rs endResidency];
                    c_rs = nil;
                    for (uint32_t k = 0; k < n_in; ++k) sub_bufs[k] = nil;
                    if (!ok) {
                        set_err(err_buf, err_buf_len, @"Timed out waiting for staged cross-shard GPU pack");
                        return NULL;
                    }
                }

                pack_u_buf = nil;
                staged_pack_ms = now_ms() - t_pack_start;
            }
        }

        // Strict 16-bit (bfloat16) Paged KV cache: [48, 4, num_blocks, 16, 128] * 2 bytes each for K and V
        max_seq_len = (max_seq_len + Q3_KV_BLOCK_SIZE - 1u) & ~(uint32_t)(Q3_KV_BLOCK_SIZE - 1u);
        uint32_t num_blocks = max_seq_len / Q3_KV_BLOCK_SIZE;
        size_t kv_half_bytes = (size_t)Q3_NUM_LAYERS * (size_t)max_seq_len * 4u * 128u * sizeof(uint16_t);
        id<MTLBuffer> k_cache = [device newBufferWithLength:kv_half_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_cache = [device newBufferWithLength:kv_half_bytes options:MTLResourceStorageModeShared];
        if (!k_cache || !v_cache) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Failed to allocate %.2f GiB x 2 BF16 KV cache", (double)kv_half_bytes / (1024.0 * 1024.0 * 1024.0)]);
            return NULL;
        }
        k_cache.label = @"studio.qwen3.k_cache_bf16";
        v_cache.label = @"studio.qwen3.v_cache_bf16";

        // Activation scratch buffers
        id<MTLBuffer> h_buf = [device newBufferWithLength:Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_norm_buf = [device newBufferWithLength:Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> q_buf = [device newBufferWithLength:5120 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_buf = [device newBufferWithLength:512 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_buf = [device newBufferWithLength:512 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> attn_out_buf = [device newBufferWithLength:4096 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> router_logits_buf = [device newBufferWithLength:128 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> topk_ids_buf = [device newBufferWithLength:8 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> topk_w_buf = [device newBufferWithLength:8 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> moe_act_buf = [device newBufferWithLength:8 * 768 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> logits_buf = [device newBufferWithLength:Q3_VOCAB_SIZE * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> argmax_pv_buf = [device newBufferWithLength:32 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> argmax_pi_buf = [device newBufferWithLength:32 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> argmax_buf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> argmax_buf1 = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> trace_buf = [device newBufferWithLength:Q3_TRACE_SLOTS * Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> uniform_buf = [device newBufferWithLength:128 * 1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> uniform_buf1 = [device newBufferWithLength:128 * 1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> id_pt_buf = [device newBufferWithLength:(size_t)num_blocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> custom_pt_buf = [device newBufferWithLength:(size_t)num_blocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> custom_pt_buf1 = [device newBufferWithLength:(size_t)num_blocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        uint32_t *id_pt = (uint32_t *)id_pt_buf.contents;
        for (uint32_t b = 0; b < num_blocks; ++b) id_pt[b] = b;
        id<MTLBuffer> split_m_buf = [device newBufferWithLength:32u * Q3_MAX_DECODE_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> split_l_buf = [device newBufferWithLength:32u * Q3_MAX_DECODE_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> split_o_buf = [device newBufferWithLength:32u * Q3_MAX_DECODE_SPLITS * 128u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> recent_ring_buf = [device newBufferWithLength:66u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(recent_ring_buf.contents, 0, 66u * sizeof(uint32_t));
        id<MTLBuffer> sample_cidx_buf = [device newBufferWithLength:4096u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sample_cval_buf = [device newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sample_ccnt_buf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];

        // Batched prefill / concurrent decode buffers (double-buffered input/output slots 0 & 1)
        id<MTLBuffer> b_tok_buf = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tok_buf1 = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pos_buf = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pos_buf1 = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_seq_buf = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_seq_buf1 = [device newBufferWithLength:Q3_MAX_BATCH_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lidx_buf = [device newBufferWithLength:Q3_MAX_LOGIT_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lidx_buf1 = [device newBufferWithLength:Q3_MAX_LOGIT_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> rope_inv_freq_buf = [device newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
        {
            float *inv_f = (float *)rope_inv_freq_buf.contents;
            float log2_theta = log2f(rope_theta);
            for (uint32_t i = 0; i < 64u; ++i) {
                inv_f[i] = exp2f((-2.0f * (float)i * (1.0f / 128.0f)) * log2_theta);
            }
        }
        id<MTLBuffer> b_pt_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_SEQS * (size_t)num_blocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pt_buf1 = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_SEQS * (size_t)num_blocks * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_h_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hn_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qkv_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 5120u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sm_buf = [device newBufferWithLength:(size_t)64u * 32u * 32u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sl_buf = [device newBufferWithLength:(size_t)64u * 32u * 32u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_so_buf = [device newBufferWithLength:(size_t)64u * 32u * 32u * 128u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rlog_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 128u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tids_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tw_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ecnt_buf = [device newBufferWithLength:128u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_eoff_buf = [device newBufferWithLength:129u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aexp_buf = [device newBufferWithLength:129u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mte_buf = [device newBufferWithLength:512u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mtc_buf = [device newBufferWithLength:512u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_stok_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sslot_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sw_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mact_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * 768u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mout_buf = [device newBufferWithLength:(size_t)Q3_MAX_BATCH_TOKENS * 8u * Q3_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_logits_buf = [device newBufferWithLength:(size_t)Q3_MAX_LOGIT_TOKENS * Q3_VOCAB_SIZE * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_apv_buf = [device newBufferWithLength:(size_t)Q3_MAX_LOGIT_TOKENS * 32u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_api_buf = [device newBufferWithLength:(size_t)Q3_MAX_LOGIT_TOKENS * 32u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aout_buf = [device newBufferWithLength:(size_t)Q3_MAX_LOGIT_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aout_buf1 = [device newBufferWithLength:(size_t)Q3_MAX_LOGIT_TOKENS * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        MTLResidencySetDescriptor *rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 72;
        rs_desc.label = @"studio.qwen3.residency";
        id<MTLResidencySet> residency_set = [device newResidencySetWithDescriptor:rs_desc error:&err];
        if (!residency_set) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"ResidencySet failed: %@", err.localizedDescription]);
            return NULL;
        }
        id<MTLAllocation> all_allocs[67] = {
            arena_h.buffer, k_cache, v_cache,
            h_buf, h_norm_buf, q_buf, k_buf, v_buf, attn_out_buf, router_logits_buf,
            topk_ids_buf, topk_w_buf, moe_act_buf, logits_buf, argmax_pv_buf, argmax_pi_buf,
            argmax_buf, argmax_buf1, trace_buf, uniform_buf, uniform_buf1,
            id_pt_buf, custom_pt_buf, custom_pt_buf1, split_m_buf, split_l_buf, split_o_buf,
            recent_ring_buf, sample_cidx_buf, sample_cval_buf, sample_ccnt_buf,
            b_tok_buf, b_tok_buf1, b_pos_buf, b_pos_buf1, b_seq_buf, b_seq_buf1,
            b_lidx_buf, b_lidx_buf1, rope_inv_freq_buf, b_pt_buf, b_pt_buf1,
            b_h_buf, b_hn_buf, b_qkv_buf, b_attn_buf, b_sm_buf, b_sl_buf, b_so_buf,
            b_rlog_buf, b_tids_buf, b_tw_buf, b_ecnt_buf, b_eoff_buf, b_aexp_buf,
            b_mte_buf, b_mtc_buf,
            b_stok_buf, b_sslot_buf, b_sw_buf, b_mact_buf, b_mout_buf,
            b_logits_buf, b_apv_buf, b_api_buf, b_aout_buf, b_aout_buf1
        };
        [residency_set addAllocations:all_allocs count:67];
        [residency_set commit];
        if (!launched_gpu_pack) {
            [residency_set requestResidency];
            [queue addResidencySet:residency_set];
        }

        StudioQwen3Holder *h = [[StudioQwen3Holder alloc] init];
        h.device = device;
        h.queue = queue;
        h.allocator = allocator;
        h.allocator1 = allocator1;
        h.commandBuffer = cb;
        h.commandBuffer1 = cb1;
        h.argTable = arg_table;
        h.counterHeap = counter_heap;
        h.residencySet = residency_set;
        h.sharedEvent = shared_event;
        h.nextEventValue = pack_event_val;

        h.weightArenaBuf = arena_h.buffer;
        h.kCacheBuf = k_cache;
        h.vCacheBuf = v_cache;
        h.hBuf = h_buf;
        h.hNormBuf = h_norm_buf;
        h.qBuf = q_buf;
        h.kBuf = k_buf;
        h.vBuf = v_buf;
        h.attnOutBuf = attn_out_buf;
        h.routerLogitsBuf = router_logits_buf;
        h.topkIdsBuf = topk_ids_buf;
        h.topkWeightsBuf = topk_w_buf;
        h.moeActBuf = moe_act_buf;
        h.logitsBuf = logits_buf;
        h.argmaxPartialValBuf = argmax_pv_buf;
        h.argmaxPartialIdxBuf = argmax_pi_buf;
        h.argmaxOutBuf = argmax_buf;
        h.argmaxOutBuf1 = argmax_buf1;
        h.traceBuf = trace_buf;
        h.uniformBuf = uniform_buf;
        h.uniformBuf1 = uniform_buf1;
        h.identityPageTableBuf = id_pt_buf;
        h.customPageTableBuf = custom_pt_buf;
        h.customPageTableBuf1 = custom_pt_buf1;
        h.splitMBuf = split_m_buf;
        h.splitLBuf = split_l_buf;
        h.splitOBuf = split_o_buf;
        h.recentRingBuf = recent_ring_buf;
        h.sampleCandIdxBuf = sample_cidx_buf;
        h.sampleCandValBuf = sample_cval_buf;
        h.sampleCandCntBuf = sample_ccnt_buf;
        h.batchTokenIdsBuf = b_tok_buf;
        h.batchTokenIdsBuf1 = b_tok_buf1;
        h.batchPositionsBuf = b_pos_buf;
        h.batchPositionsBuf1 = b_pos_buf1;
        h.batchSeqIdsBuf = b_seq_buf;
        h.batchSeqIdsBuf1 = b_seq_buf1;
        h.batchLogitIndicesBuf = b_lidx_buf;
        h.batchLogitIndicesBuf1 = b_lidx_buf1;
        h.ropeInvFreqBuf = rope_inv_freq_buf;
        h.batchSeqPageTablesBuf = b_pt_buf;
        h.batchSeqPageTablesBuf1 = b_pt_buf1;
        h.batchHBuf = b_h_buf;
        h.batchHNormBuf = b_hn_buf;
        h.batchQkvBuf = b_qkv_buf;
        h.batchAttnOutBuf = b_attn_buf;
        h.batchSplitMBuf = b_sm_buf;
        h.batchSplitLBuf = b_sl_buf;
        h.batchSplitOBuf = b_so_buf;
        h.batchRouterLogitsBuf = b_rlog_buf;
        h.batchTopkIdsBuf = b_tids_buf;
        h.batchTopkWeightsBuf = b_tw_buf;
        h.batchExpertCountsBuf = b_ecnt_buf;
        h.batchExpertOffsetsBuf = b_eoff_buf;
        h.batchActiveExpertsBuf = b_aexp_buf;
        h.batchMoeTileExpertBuf = b_mte_buf;
        h.batchMoeTileC0Buf = b_mtc_buf;
        h.batchSortedTokBuf = b_stok_buf;
        h.batchSortedSlotBuf = b_sslot_buf;
        h.batchSortedWeightBuf = b_sw_buf;
        h.batchMoeActBuf = b_mact_buf;
        h.batchMoeOutBuf = b_mout_buf;
        h.batchLogitsBuf = b_logits_buf;
        h.batchArgmaxPvBuf = b_apv_buf;
        h.batchArgmaxPiBuf = b_api_buf;
        h.batchArgmaxOutBuf = b_aout_buf;
        h.batchArgmaxOutBuf1 = b_aout_buf1;
        h.library = lib;

        // Build all 44 compute pipeline states in parallel across M4 Max CPU cores.
        static NSString * const kPsoNames[44] = {
            @"q3_embed_q4",
            @"q3_rmsnorm_f32_bf16",
            @"q3_fused_rms_qkv_q4",
            @"q3_oproj_q4_add_residual",
            @"q3_gemv_q4_k2048_4096",
            @"q3_gqa_decode_attn",
            @"q3_gqa_decode_splitkv",
            @"q3_gqa_decode_splitkv_reduce",
            @"q3_moe_router_q8_gemv",
            @"q3_moe_gate_up_swiglu_q4",
            @"q3_moe_down_weighted_add_q4",
            @"q3_argmax_stage1",
            @"q3_argmax_f32",
            @"q3_sample_rep_penalty_inplace",
            @"q3_sample_collect_cands",
            @"q3_sample_select_token",
            @"q3_copy_trace_slot",
            @"q3_batch_embed_q4",
            @"q3_batch_rmsnorm_f32_bf16",
            @"q3_batch_final_rmsnorm_indexed",
            @"q3_batch_gemm_q4_sgmm",
            @"q3_batch_gemm_q4_sgmm_m8",
            @"q3_batch_gemm_q4_sgmm_m8_n8_sk4",
            @"q3_batch_qk_rope_kv_append",
            @"q3_batch_prefill_gqa_sgmm",
            @"q3_batch_decode_gqa_splitkv",
            @"q3_batch_decode_gqa_reduce",
            @"q3_batch_router_q8",
            @"q3_batch_fused_rms_router_q8",
            @"q3_batch_router_q8_sgmm",
            @"q3_batch_router_topk8",
            @"q3_batch_route_bucket",
            @"q3_batch_topk8_and_bucket",
            @"q3_batch_moe_gate_up_q4",
            @"q3_batch_moe_gate_up_sgmm",
            @"q3_batch_moe_gate_up_sgmm_m32",
            @"q3_batch_moe_down_q4",
            @"q3_batch_moe_down_sgmm",
            @"q3_batch_moe_down_sgmm_m32",
            @"q3_batch_moe_reduce",
            @"q3_batch_argmax_stage1",
            @"q3_batch_argmax_f32",
            @"q3_batch_moe_reduce_rmsnorm",
            @"q3_batch_gemm_q4_sgmm_n64",
        };
        void *raw_psos[44] = { NULL };
        void *raw_errs[44] = { NULL };
        void **p_psos = raw_psos;
        void **p_errs = raw_errs;
        dispatch_apply(44, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                NSString *name = kPsoNames[i];
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) {
                    NSString *emsg = [NSString stringWithFormat:@"Missing Metal kernel '%@'", name];
                    p_errs[i] = (void *)CFBridgingRetain(emsg);
                    return;
                }
                NSError *perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    NSString *emsg = [NSString stringWithFormat:@"PSO '%@' failed: %@", name, perr.localizedDescription];
                    p_errs[i] = (void *)CFBridgingRetain(emsg);
                    return;
                }
                p_psos[i] = (void *)CFBridgingRetain(pso);
            }
        });

        id<MTLComputePipelineState> psos[44];
        NSString *first_err = nil;
        for (size_t i = 0; i < 44; ++i) {
            if (raw_psos[i]) {
                psos[i] = (__bridge_transfer id<MTLComputePipelineState>)raw_psos[i];
            } else {
                psos[i] = nil;
            }
            if (raw_errs[i]) {
                NSString *emsg = (__bridge_transfer NSString *)raw_errs[i];
                if (!first_err) first_err = emsg;
            }
        }
        if (first_err) {
            set_err(err_buf, err_buf_len, first_err);
            return NULL;
        }

        h.psoEmbed = psos[0];
        h.psoRmsNorm = psos[1];
        h.psoFusedRmsQkv = psos[2];
        h.psoOProj = psos[3];
        h.psoGemvQ4 = psos[4];
        h.psoGqaAttn = psos[5];
        h.psoGqaSplitKv = psos[6];
        h.psoGqaSplitKvReduce = psos[7];
        h.psoRouterGemv = psos[8];
        h.psoMoeGateUp = psos[9];
        h.psoMoeDown = psos[10];
        h.psoArgmaxStage1 = psos[11];
        h.psoArgmax = psos[12];
        h.psoSampleRepPenalty = psos[13];
        h.psoSampleCollectCands = psos[14];
        h.psoSampleSelectToken = psos[15];
        h.psoCopyTrace = psos[16];
        h.psoBatchEmbed = psos[17];
        h.psoBatchRmsNorm = psos[18];
        h.psoBatchFinalRmsNorm = psos[19];
        h.psoBatchGemmQ4Sgmm = psos[20];
        h.psoBatchGemmQ4SgmmM8 = psos[21];
        h.psoBatchGemmQ4SgmmM8N8Sk4 = psos[22];
        h.psoBatchQkRopeKv = psos[23];
        h.psoBatchPrefillAttnSgmm = psos[24];
        h.psoBatchDecodeSplitKv = psos[25];
        h.psoBatchDecodeReduce = psos[26];
        h.psoBatchRouterQ8 = psos[27];
        h.psoBatchFusedRmsRouterQ8 = psos[28];
        h.psoBatchRouterQ8Sgmm = psos[29];
        h.psoBatchRouterTopk8 = psos[30];
        h.psoBatchRouteBucket = psos[31];
        h.psoBatchTopk8AndBucket = psos[32];
        h.psoBatchMoeGateUp = psos[33];
        h.psoBatchMoeGateUpSgmm = psos[34];
        h.psoBatchMoeGateUpSgmmM32 = psos[35];
        h.psoBatchMoeDown = psos[36];
        h.psoBatchMoeDownSgmm = psos[37];
        h.psoBatchMoeDownSgmmM32 = psos[38];
        h.psoBatchMoeReduce = psos[39];
        h.psoBatchArgmaxStage1 = psos[40];
        h.psoBatchArgmax = psos[41];
        h.psoBatchMoeReduceRmsNorm = psos[42];
        h.psoBatchGemmQ4SgmmN64 = psos[43];

        h.addrs = *addrs;
        h.maxSeqLen = max_seq_len;
        h.rmsEps = rms_eps;
        h.ropeTheta = rope_theta;

        if (launched_gpu_pack) {
            BOOL ok = [shared_event waitUntilSignaledValue:pack_event_val timeoutMS:60000];
            if (out_gpu_pack_ms) *out_gpu_pack_ms = now_ms() - t_pack_start;
            [queue removeResidencySet:pack_rs];
            [pack_rs endResidency];
            pack_rs = nil;
            pack_u_buf = nil;
            for (uint32_t i = 0; i < num_shards; ++i) shard_bufs[i] = nil;
            if (!ok) {
                set_err(err_buf, err_buf_len, @"Timed out waiting for GPU weight-packing command buffer");
                return NULL;
            }
            [residency_set requestResidency];
            [queue addResidencySet:residency_set];
        } else if (out_gpu_pack_ms) {
            *out_gpu_pack_ms = staged_pack_ms;
        }
        if (out_engine_init_ms) *out_engine_init_ms = now_ms() - t_init0;

        return (StudioQwen3Engine *)CFBridgingRetain(h);
    }
}

StudioQwen3Engine *studio_qwen3_engine_create(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const Q3ModelAddrs *addrs,
    uint32_t max_seq_len,
    float rms_eps,
    float rope_theta,
    char *err_buf,
    size_t err_buf_len)
{
    return create_engine_impl(
        metallib_bytes, metallib_len, arena, addrs,
        NULL, 0u, NULL, 0u,
        max_seq_len, rms_eps, rope_theta,
        NULL, NULL, err_buf, err_buf_len);
}

StudioQwen3Engine *studio_qwen3_engine_create_and_gpu_pack(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const Q3ModelAddrs *addrs,
    const Q3ShardSlice *shards,
    uint32_t num_shards,
    const Q3PackOp *ops,
    uint32_t num_ops,
    uint32_t max_seq_len,
    float rms_eps,
    float rope_theta,
    double *out_gpu_pack_ms,
    double *out_engine_init_ms,
    char *err_buf,
    size_t err_buf_len)
{
    return create_engine_impl(
        metallib_bytes, metallib_len, arena, addrs,
        shards, num_shards, ops, num_ops,
        max_seq_len, rms_eps, rope_theta,
        out_gpu_pack_ms, out_engine_init_ms, err_buf, err_buf_len);
}

void studio_qwen3_engine_destroy(StudioQwen3Engine *engine) {
    if (!engine) return;
    @autoreleasepool {
        StudioQwen3Holder *h = (StudioQwen3Holder *)CFBridgingRelease(engine);
        [h.residencySet endResidency];
        h = nil;
    }
}

static inline void barrier_dispatch(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

static inline void encode_trace_slot(
    StudioQwen3Holder *h,
    id<MTL4ComputeCommandEncoder> enc,
    uint64_t src_addr,
    uint32_t slot,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur)
{
    uint64_t p_addr = push_uniform(u_ptr, u_gpu, u_cur, &slot, sizeof(slot));
    [enc setComputePipelineState:h.psoCopyTrace];
    [h.argTable setAddress:src_addr atIndex:0];
    [h.argTable setAddress:h.traceBuf.gpuAddress atIndex:1];
    [h.argTable setAddress:p_addr atIndex:2];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static NSUInteger encode_forward_into_slot(
    StudioQwen3Holder *h,
    uint32_t slot,
    uint32_t cpu_token_id,
    uint64_t gpu_token_id_addr, // 0 -> use cpu_token_id; non-zero -> GPU-chained from previous argmax
    uint64_t out_argmax_addr,
    uint64_t page_table_addr,
    uint32_t pos,
    bool compute_logits,
    bool capture_trace,
    bool enable_profile,
    bool write_start_ts,
    NSUInteger start_ts_idx,
    bool write_end_ts,
    NSUInteger end_ts_idx,
    const Q3SampleConfig *sample_cfg)
{
    id<MTL4CommandAllocator> alloc = (slot == 0u) ? h.allocator : h.allocator1;
    id<MTL4CommandBuffer> cb = (slot == 0u) ? h.commandBuffer : h.commandBuffer1;
    id<MTLBuffer> u_buf = (slot == 0u) ? h.uniformBuf : h.uniformBuf1;

    [alloc reset];
    uint8_t *u_ptr = (uint8_t *)u_buf.contents;
    uint64_t u_gpu = u_buf.gpuAddress;
    size_t u_cur = 0;

    uint64_t h_addr = h.hBuf.gpuAddress;
    uint64_t h_norm_addr = h.hNormBuf.gpuAddress;
    uint64_t q_addr = h.qBuf.gpuAddress;
    uint64_t k_addr = q_addr + (uint64_t)(4096u * sizeof(float));
    uint64_t v_addr = q_addr + (uint64_t)(4608u * sizeof(float));
    uint64_t attn_out_addr = h.attnOutBuf.gpuAddress;
    uint64_t router_logits_addr = h.routerLogitsBuf.gpuAddress;
    uint64_t topk_ids_addr = h.topkIdsBuf.gpuAddress;
    uint64_t topk_w_addr = h.topkWeightsBuf.gpuAddress;
    uint64_t moe_act_addr = h.moeActBuf.gpuAddress;
    uint64_t k_cache_addr = h.kCacheBuf.gpuAddress;
    uint64_t v_cache_addr = h.vCacheBuf.gpuAddress;

    RmsNormParams rms_p = { .dim = Q3_HIDDEN_DIM, .eps = h.rmsEps };
    uint64_t rms_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &rms_p, sizeof(rms_p));

    GemvQ4Params lm_gemv_p = { .out_rows = Q3_VOCAB_SIZE, .in_cols = 2048, .add_residual = 0 };
    uint64_t lm_gemv_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &lm_gemv_p, sizeof(lm_gemv_p));

    uint64_t tok_p_addr = gpu_token_id_addr;
    if (tok_p_addr == 0u) {
        tok_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &cpu_token_id, sizeof(cpu_token_id));
    }
    uint32_t vocab_sz = Q3_VOCAB_SIZE;
    uint64_t vocab_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &vocab_sz, sizeof(vocab_sz));

    // Precompute RoPE (cos, sin) matching mlx-lm float32 inv_freq ONCE on CPU
    float rope_cs[128];
    float pos_f = (float)pos;
    const float *inv_f = (const float *)h.ropeInvFreqBuf.contents;
    for (uint32_t i = 0; i < 64u; ++i) {
        float s, c;
        __sincosf(pos_f * inv_f[i], &s, &c);
        rope_cs[i * 2u + 0u] = c;
        rope_cs[i * 2u + 1u] = s;
    }
    uint64_t rope_cs_addr = push_uniform(u_ptr, u_gpu, &u_cur, rope_cs, sizeof(rope_cs));

    Q3ModelAddrs addrs = h.addrs;
    float attn_scale = 1.0f / sqrtf(128.0f);

    NSUInteger ts_idx = start_ts_idx;
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // When GPU-chaining from a previous command buffer in flight, serialize cleanly on queue!
    if (gpu_token_id_addr != 0u) {
        [enc barrierAfterQueueStages:MTLStageDispatch
                        beforeStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
    }

    if (write_start_ts) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
    }

    // 1. Embedding lookup
    [enc setComputePipelineState:h.psoEmbed];
    [h.argTable setAddress:addrs.embed_tokens.weight atIndex:0];
    [h.argTable setAddress:addrs.embed_tokens.scales atIndex:1];
    [h.argTable setAddress:addrs.embed_tokens.biases atIndex:2];
    [h.argTable setAddress:h_addr atIndex:3];
    [h.argTable setAddress:tok_p_addr atIndex:4];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier_dispatch(enc);
    if (enable_profile) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
    }

    if (capture_trace) {
        encode_trace_slot(h, enc, h_addr, 0, u_ptr, u_gpu, &u_cur);
    }

    // 2. 48 Qwen3Moe Transformer Layers (only 6 dispatches + 6 barriers per layer!)
    for (uint32_t l = 0; l < Q3_NUM_LAYERS; ++l) {
        const Q3LayerAddrs *L = &addrs.layers[l];

        // 2a+2b. ZERO-x_tg-SRAM Fused input_layernorm + Contiguous [5120, 2048] QKV (640 TGs x 128 threads, 2 rows/sg!)
        [enc setComputePipelineState:h.psoFusedRmsQkv];
        [h.argTable setAddress:h_addr atIndex:0];
        [h.argTable setAddress:L->input_layernorm atIndex:1];
        [h.argTable setAddress:L->q_proj.weight atIndex:2];
        [h.argTable setAddress:L->q_proj.scales atIndex:3];
        [h.argTable setAddress:q_addr atIndex:4];
        [h.argTable setAddress:rms_p_addr atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(640, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2c+2d. FUSED QK-Norm + Precomputed RoPE + Paged BF16 KV Append + GQA Decode Attention
        //        Use single-dispatch 32-TG kernel for pos < 512 (202+ tok/s!), and 8x-DRAM-saving
        //        GQA-grouped Split-KV FlashDecoding for long context (pos >= 512, e.g. 32k!).
        uint32_t num_splits = (pos >= 512u) ? ((pos + 255u) / 256u) : 1u;
        if (num_splits > 60u) num_splits = 60u;
        AttnParams attn_p = {
            .pos = pos,
            .layer_idx = l,
            .max_seq_len = h.maxSeqLen,
            .scale = attn_scale,
            .rms_eps = h.rmsEps,
            .num_splits = num_splits
        };
        uint64_t attn_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &attn_p, sizeof(attn_p));
        if (pos < 512u) {
            [enc setComputePipelineState:h.psoGqaAttn];
            [h.argTable setAddress:q_addr atIndex:0];
            [h.argTable setAddress:k_addr atIndex:1];
            [h.argTable setAddress:v_addr atIndex:2];
            [h.argTable setAddress:L->q_norm atIndex:3];
            [h.argTable setAddress:L->k_norm atIndex:4];
            [h.argTable setAddress:rope_cs_addr atIndex:5];
            [h.argTable setAddress:k_cache_addr atIndex:6];
            [h.argTable setAddress:v_cache_addr atIndex:7];
            [h.argTable setAddress:attn_out_addr atIndex:8];
            [h.argTable setAddress:attn_p_addr atIndex:9];
            [h.argTable setAddress:page_table_addr atIndex:10];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        } else {
            [enc setComputePipelineState:h.psoGqaSplitKv];
            [h.argTable setAddress:q_addr atIndex:0];
            [h.argTable setAddress:k_addr atIndex:1];
            [h.argTable setAddress:v_addr atIndex:2];
            [h.argTable setAddress:L->q_norm atIndex:3];
            [h.argTable setAddress:L->k_norm atIndex:4];
            [h.argTable setAddress:rope_cs_addr atIndex:5];
            [h.argTable setAddress:k_cache_addr atIndex:6];
            [h.argTable setAddress:v_cache_addr atIndex:7];
            [h.argTable setAddress:page_table_addr atIndex:8];
            [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:9];
            [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:10];
            [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:11];
            [h.argTable setAddress:attn_p_addr atIndex:12];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(4, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier_dispatch(enc);

            [enc setComputePipelineState:h.psoGqaSplitKvReduce];
            [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:attn_out_addr atIndex:3];
            [h.argTable setAddress:attn_p_addr atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2e. ZERO-SRAM unit-stride 512B uint4 2-row/sg Output projection + residual add (256 TGs x 128 threads)
        [enc setComputePipelineState:h.psoOProj];
        [h.argTable setAddress:L->o_proj.weight atIndex:0];
        [h.argTable setAddress:L->o_proj.scales atIndex:1];
        [h.argTable setAddress:attn_out_addr atIndex:2];
        [h.argTable setAddress:h_addr atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2f+2g. ZERO-x_tg-SRAM 128-TG Split-K=4 Coalesced 8-bit Router GEMV + bfloat2 sb2!
        [enc setComputePipelineState:h.psoRouterGemv];
        [h.argTable setAddress:L->router_gate.weight atIndex:0];
        [h.argTable setAddress:L->router_gate.scales atIndex:1];
        [h.argTable setAddress:h_addr atIndex:2];
        [h.argTable setAddress:L->post_attention_layernorm atIndex:3];
        [h.argTable setAddress:h_norm_addr atIndex:4];
        [h.argTable setAddress:router_logits_addr atIndex:5];
        [h.argTable setAddress:rms_p_addr atIndex:6];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2h. ZERO-x_tg-SRAM Fused Top-8 + Interleaved 2-row/sg MoE Gate+Up+SiLU (192 x 8 = 1,536 TGs x 128 threads)
        [enc setComputePipelineState:h.psoMoeGateUp];
        [h.argTable setAddress:L->moe_gate_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_gate_proj.scales atIndex:1];
        [h.argTable setAddress:h_norm_addr atIndex:2];
        [h.argTable setAddress:router_logits_addr atIndex:3];
        [h.argTable setAddress:topk_ids_addr atIndex:4];
        [h.argTable setAddress:topk_w_addr atIndex:5];
        [h.argTable setAddress:moe_act_addr atIndex:6];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(192, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2i. 2048-TG x 128-Thread Dual-Expert-Prefetched MoE Down + bfloat2 sb2 (2048 TGs x 128 threads)
        [enc setComputePipelineState:h.psoMoeDown];
        [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
        [h.argTable setAddress:moe_act_addr atIndex:2];
        [h.argTable setAddress:topk_ids_addr atIndex:3];
        [h.argTable setAddress:topk_w_addr atIndex:4];
        [h.argTable setAddress:h_addr atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        if (capture_trace) {
            if (l == 0)  encode_trace_slot(h, enc, h_addr, 1, u_ptr, u_gpu, &u_cur);
            if (l == 1)  encode_trace_slot(h, enc, h_addr, 2, u_ptr, u_gpu, &u_cur);
            if (l == 11) encode_trace_slot(h, enc, h_addr, 3, u_ptr, u_gpu, &u_cur);
            if (l == 23) encode_trace_slot(h, enc, h_addr, 4, u_ptr, u_gpu, &u_cur);
            if (l == 35) encode_trace_slot(h, enc, h_addr, 5, u_ptr, u_gpu, &u_cur);
            if (l == 47) encode_trace_slot(h, enc, h_addr, 6, u_ptr, u_gpu, &u_cur);
        }
    }

    // 3. Final RMSNorm + LM Head + 2-Stage Parallel Argmax
    if (compute_logits || capture_trace) {
        [enc setComputePipelineState:h.psoRmsNorm];
        [h.argTable setAddress:h_addr atIndex:0];
        [h.argTable setAddress:addrs.final_norm atIndex:1];
        [h.argTable setAddress:h_norm_addr atIndex:2];
        [h.argTable setAddress:rms_p_addr atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }
        if (capture_trace) {
            encode_trace_slot(h, enc, h_norm_addr, 7, u_ptr, u_gpu, &u_cur);
        }
    }

    if (compute_logits) {
        uint32_t lm_tgs = (Q3_VOCAB_SIZE + 15u) / 16u;
        [enc setComputePipelineState:h.psoGemvQ4];
        [h.argTable setAddress:addrs.lm_head.weight atIndex:0];
        [h.argTable setAddress:addrs.lm_head.scales atIndex:1];
        [h.argTable setAddress:h_norm_addr atIndex:2];
        [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:lm_gemv_p_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        if (sample_cfg != NULL && sample_cfg->use_sampling != 0u) {
            SampleParams sp = {
                .vocab_size = Q3_VOCAB_SIZE,
                .temperature = sample_cfg->temperature,
                .top_p = sample_cfg->top_p,
                .top_k = sample_cfg->top_k,
                .rep_penalty = sample_cfg->rep_penalty,
                .use_gpu_prev_token = (gpu_token_id_addr != 0u) ? 1u : 0u,
                .rng_seed_lo = (uint32_t)(sample_cfg->rng_seed & 0xFFFFFFFFULL),
                .rng_seed_hi = (uint32_t)(sample_cfg->rng_seed >> 32)
            };
            uint64_t sp_addr = push_uniform(u_ptr, u_gpu, &u_cur, &sp, sizeof(sp));
            uint64_t prev_tok_addr = (gpu_token_id_addr != 0u) ? gpu_token_id_addr : h.argmaxOutBuf.gpuAddress;

            [enc setComputePipelineState:h.psoSampleRepPenalty];
            [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.recentRingBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:prev_tok_addr atIndex:2];
            [h.argTable setAddress:h.sampleCandCntBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:sp_addr atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier_dispatch(enc);

            [enc setComputePipelineState:h.psoArgmaxStage1];
            [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.argmaxPartialIdxBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:vocab_p_addr atIndex:3];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_dispatch(enc);

            if (sample_cfg->temperature <= 1e-6f) {
                [enc setComputePipelineState:h.psoArgmax];
                [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.argmaxPartialIdxBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:out_argmax_addr atIndex:2];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoSampleCollectCands];
                [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.sampleCandIdxBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.sampleCandValBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.sampleCandCntBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:sp_addr atIndex:5];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier_dispatch(enc);

                [enc setComputePipelineState:h.psoSampleSelectToken];
                [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.argmaxPartialIdxBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.sampleCandIdxBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.sampleCandValBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.sampleCandCntBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:out_argmax_addr atIndex:5];
                [h.argTable setAddress:sp_addr atIndex:6];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:h.psoArgmaxStage1];
            [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.argmaxPartialIdxBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:vocab_p_addr atIndex:3];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_dispatch(enc);

            [enc setComputePipelineState:h.psoArgmax];
            [h.argTable setAddress:h.argmaxPartialValBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.argmaxPartialIdxBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:out_argmax_addr atIndex:2];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    if (write_end_ts) {
        NSUInteger idx = enable_profile ? ts_idx++ : end_ts_idx;
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:idx];
        if (!enable_profile && idx + 1u > ts_idx) {
            ts_idx = idx + 1u;
        }
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    return ts_idx;
}

static int run_forward_impl(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    const uint32_t *page_table,
    uint32_t page_table_len,
    bool compute_logits,
    bool capture_trace,
    bool enable_profile,
    Q3StepOutput *out_step,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || (!out_step && !out_profile)) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_forward_token");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        if (pos >= h.maxSeqLen) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"pos %u exceeds engine max_seq_len %u", pos, h.maxSeqLen]);
            return -1;
        }
        uint64_t pt_addr = h.identityPageTableBuf.gpuAddress;
        if (page_table != NULL) {
            uint32_t needed_blocks = (pos / Q3_KV_BLOCK_SIZE) + 1u;
            uint32_t max_blocks = h.maxSeqLen / Q3_KV_BLOCK_SIZE;
            if (page_table_len < needed_blocks || page_table_len > max_blocks) {
                set_err(err_buf, err_buf_len, @"Invalid page_table_len for pos");
                return -1;
            }
            memcpy(h.customPageTableBuf.contents, page_table, (size_t)needed_blocks * sizeof(uint32_t));
            pt_addr = h.customPageTableBuf.gpuAddress;
        }

        const NSUInteger total_ts_count = enable_profile ? (2u + Q3_NUM_LAYERS * 6u + 3u) : 2u;
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, total_ts_count)];

        double t0 = now_ms();
        NSUInteger ts_idx = encode_forward_into_slot(
            h, 0u, token_id, 0u, h.argmaxOutBuf.gpuAddress, pt_addr, pos,
            compute_logits, capture_trace, enable_profile,
            true, 0u, true, 1u, NULL);

        double gpu_ms = 0.0;
        id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };

        if (enable_profile) {
            __block double fb_gpu_ms = 0.0;
            __block NSError *fb_err = nil;
            dispatch_semaphore_t fb_sem = dispatch_semaphore_create(0);

            MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                if (feedback.error) fb_err = feedback.error;
                if (feedback.GPUEndTime >= feedback.GPUStartTime) {
                    fb_gpu_ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
                }
                dispatch_semaphore_signal(fb_sem);
            }];

            [h.queue commit:cbs count:1 options:opts];
            h.nextEventValue += 1;
            uint64_t target_val = h.nextEventValue;
            [h.queue signalEvent:h.sharedEvent value:target_val];

            BOOL ok = [h.sharedEvent waitUntilSignaledValue:target_val timeoutMS:30000];
            if (!ok) {
                set_err(err_buf, err_buf_len, @"Timed out waiting on MTLSharedEvent during Qwen3 profile pass");
                return -1;
            }
            dispatch_semaphore_wait(fb_sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC)));
            if (fb_err) {
                set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Qwen3 Metal 4 commit error: %@", fb_err.localizedDescription]);
                return -1;
            }
            gpu_ms = fb_gpu_ms;
        } else {
            [h.queue commit:cbs count:1];
            h.nextEventValue += 1;
            uint64_t target_val = h.nextEventValue;
            [h.queue signalEvent:h.sharedEvent value:target_val];

            BOOL ok = [h.sharedEvent waitUntilSignaledValue:target_val timeoutMS:30000];
            if (!ok) {
                set_err(err_buf, err_buf_len, @"Timed out waiting on MTLSharedEvent during Qwen3 forward pass");
                return -1;
            }
        }
        double t1 = now_ms();

        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, ts_idx)];
        const MTL4TimestampHeapEntry *entries = (ts_data && ts_data.length >= ts_idx * sizeof(MTL4TimestampHeapEntry))
            ? (const MTL4TimestampHeapEntry *)ts_data.bytes
            : NULL;

        uint64_t total_ticks = 0;
        if (entries && ts_idx >= 2 && entries[ts_idx - 1].timestamp >= entries[0].timestamp) {
            total_ticks = entries[ts_idx - 1].timestamp - entries[0].timestamp;
        }
        if (!enable_profile && total_ticks > 0) {
            gpu_ms = (double)total_ticks / 24000.0;
        }

        if (out_step) {
            out_step->next_token_id = compute_logits ? *(const uint32_t *)h.argmaxOutBuf.contents : 0u;
            out_step->gpu_feedback_ms = gpu_ms;
            out_step->host_wall_ms = t1 - t0;
            out_step->counter_delta_ticks = total_ticks;
        }

        if (enable_profile && out_profile && entries && total_ticks > 0) {
            memset(out_profile, 0, sizeof(*out_profile));
            double ms_per_tick = gpu_ms / (double)total_ticks;
            out_profile->total_gpu_ms = gpu_ms;

            #define ADD_DELTA(field, idx_a, idx_b) do { \
                if (entries[(idx_b)].timestamp >= entries[(idx_a)].timestamp) { \
                    out_profile->field += (double)(entries[(idx_b)].timestamp - entries[(idx_a)].timestamp) * ms_per_tick; \
                } \
            } while (0)

            ADD_DELTA(embed_ms, 0, 1);
            NSUInteger cur = 1;
            for (uint32_t l = 0; l < Q3_NUM_LAYERS; ++l) {
                ADD_DELTA(qkv_proj_ms, cur, cur + 1); cur += 1;
                ADD_DELTA(gqa_attn_ms, cur, cur + 1); cur += 1;
                ADD_DELTA(o_proj_ms, cur, cur + 1); cur += 1;
                ADD_DELTA(router_q8_ms, cur, cur + 1); cur += 1;
                ADD_DELTA(moe_gate_up_ms, cur, cur + 1); cur += 1;
                ADD_DELTA(moe_down_ms, cur, cur + 1); cur += 1;
            }
            ADD_DELTA(rms_norm_ms, cur, cur + 1); cur += 1;
            ADD_DELTA(lm_head_ms, cur, cur + 1); cur += 1;
            ADD_DELTA(argmax_ms, cur, cur + 1);
            #undef ADD_DELTA

            out_profile->accounted_ms =
                out_profile->embed_ms + out_profile->rms_norm_ms + out_profile->qkv_proj_ms +
                out_profile->qk_rope_kv_ms + out_profile->gqa_attn_ms + out_profile->o_proj_ms +
                out_profile->router_q8_ms + out_profile->moe_gate_up_ms + out_profile->moe_down_ms +
                out_profile->lm_head_ms + out_profile->argmax_ms;
        }
        return 0;
    }
}

int studio_qwen3_decode_pipelined(
    StudioQwen3Engine *engine,
    uint32_t first_token_id,
    uint32_t start_pos,
    uint32_t num_steps,
    uint32_t *out_token_ids,
    Q3PipelinedOutput *out_stats,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_token_ids || !out_stats || num_steps == 0u) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_decode_pipelined");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        if (start_pos + num_steps > h.maxSeqLen) {
            set_err(err_buf, err_buf_len, @"Pipelined decode exceeds engine max_seq_len");
            return -1;
        }

        [h.counterHeap invalidateCounterRange:NSMakeRange(0, 2)];

        id<MTLBuffer> argmax_bufs[2] = { h.argmaxOutBuf, h.argmaxOutBuf1 };
        id<MTL4CommandBuffer> cbs[2] = { h.commandBuffer, h.commandBuffer1 };

        double t0 = now_ms();

        // Step 0: encode & commit immediately into slot 0 (GPU starts executing right away!)
        uint64_t id_pt_addr = h.identityPageTableBuf.gpuAddress;
        encode_forward_into_slot(
            h, 0u, first_token_id, 0u, argmax_bufs[0].gpuAddress, id_pt_addr, start_pos,
            true, false, false,
            true, 0u, (num_steps == 1u), 1u, NULL);

        id<MTL4CommandBuffer> cb0[1] = { cbs[0] };
        [h.queue commit:cb0 count:1];
        h.nextEventValue += 1;
        uint64_t prev_event = h.nextEventValue;
        [h.queue signalEvent:h.sharedEvent value:prev_event];

        // Pipelined loop: while GPU runs step (k-1), CPU encodes & commits step k into the alternate slot!
        for (uint32_t k = 1u; k < num_steps; ++k) {
            uint32_t cur_slot = k & 1u;
            uint32_t prev_slot = (k - 1u) & 1u;
            bool is_last = (k + 1u == num_steps);

            encode_forward_into_slot(
                h, cur_slot, 0u, argmax_bufs[prev_slot].gpuAddress, argmax_bufs[cur_slot].gpuAddress,
                id_pt_addr, start_pos + k,
                true, false, false,
                false, 0u, is_last, 1u, NULL);

            id<MTL4CommandBuffer> cb_cur[1] = { cbs[cur_slot] };
            [h.queue commit:cb_cur count:1];
            h.nextEventValue += 1;
            uint64_t cur_event = h.nextEventValue;
            [h.queue signalEvent:h.sharedEvent value:cur_event];

            // Wait for step (k-1) to complete while step k is already queued/running on GPU!
            BOOL ok = [h.sharedEvent waitUntilSignaledValue:prev_event timeoutMS:30000];
            if (!ok) {
                set_err(err_buf, err_buf_len, @"Timed out waiting on pipelined MTLSharedEvent");
                return -1;
            }
            out_token_ids[k - 1u] = *(const uint32_t *)argmax_bufs[prev_slot].contents;
            prev_event = cur_event;
        }

        // Wait for final step
        BOOL ok = [h.sharedEvent waitUntilSignaledValue:prev_event timeoutMS:30000];
        if (!ok) {
            set_err(err_buf, err_buf_len, @"Timed out waiting on final pipelined MTLSharedEvent");
            return -1;
        }
        out_token_ids[num_steps - 1u] = *(const uint32_t *)argmax_bufs[(num_steps - 1u) & 1u].contents;
        double t1 = now_ms();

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

int studio_qwen3_set_recent_tokens(
    StudioQwen3Engine *engine,
    const uint32_t *tokens,
    uint32_t count,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine) {
        set_err(err_buf, err_buf_len, @"Invalid engine to studio_qwen3_set_recent_tokens");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        uint32_t *ring = (uint32_t *)h.recentRingBuf.contents;
        uint32_t n = (tokens && count > 0u) ? (count > 64u ? 64u : count) : 0u;
        const uint32_t *src = (tokens && count > n) ? (tokens + (count - n)) : tokens;
        ring[0] = n;
        ring[1] = 0u;
        if (n > 0u) {
            memcpy(&ring[2], src, (size_t)n * sizeof(uint32_t));
        }
        return 0;
    }
}

int studio_qwen3_submit_token_paged_sampled_async(
    StudioQwen3Engine *engine,
    uint32_t slot,
    bool use_gpu_prev_token,
    uint32_t cpu_token_id,
    uint32_t pos,
    const uint32_t *page_table,
    uint32_t page_table_len,
    const Q3SampleConfig *sample_cfg,
    uint64_t *out_event_val,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !page_table || page_table_len == 0u || !out_event_val) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_submit_token_paged_sampled_async");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        if (pos >= h.maxSeqLen) {
            set_err(err_buf, err_buf_len, @"Position exceeds engine max_seq_len");
            return -1;
        }
        uint32_t max_blocks = h.maxSeqLen / Q3_KV_BLOCK_SIZE;
        if (page_table_len > max_blocks || (pos / Q3_KV_BLOCK_SIZE) >= page_table_len) {
            set_err(err_buf, err_buf_len, @"Invalid page_table_len for async paged decode");
            return -1;
        }

        uint32_t cur_slot = slot & 1u;
        id<MTLBuffer> pt_buf = (cur_slot == 0u) ? h.customPageTableBuf : h.customPageTableBuf1;
        memcpy(pt_buf.contents, page_table, (size_t)page_table_len * sizeof(uint32_t));

        id<MTLBuffer> argmax_bufs[2] = { h.argmaxOutBuf, h.argmaxOutBuf1 };
        id<MTL4CommandBuffer> cbs[2] = { h.commandBuffer, h.commandBuffer1 };
        uint64_t gpu_tok_addr = use_gpu_prev_token ? argmax_bufs[cur_slot ^ 1u].gpuAddress : 0u;

        encode_forward_into_slot(
            h, cur_slot, cpu_token_id, gpu_tok_addr, argmax_bufs[cur_slot].gpuAddress,
            pt_buf.gpuAddress, pos,
            true, false, false,
            false, 0u, false, 0u, sample_cfg);

        id<MTL4CommandBuffer> cb_cur[1] = { cbs[cur_slot] };
        [h.queue commit:cb_cur count:1];
        h.nextEventValue += 1;
        uint64_t ev = h.nextEventValue;
        [h.queue signalEvent:h.sharedEvent value:ev];
        *out_event_val = ev;
        return 0;
    }
}

int studio_qwen3_submit_token_paged_async(
    StudioQwen3Engine *engine,
    uint32_t slot,
    bool use_gpu_prev_token,
    uint32_t cpu_token_id,
    uint32_t pos,
    const uint32_t *page_table,
    uint32_t page_table_len,
    uint64_t *out_event_val,
    char *err_buf,
    size_t err_buf_len)
{
    return studio_qwen3_submit_token_paged_sampled_async(
        engine, slot, use_gpu_prev_token, cpu_token_id, pos,
        page_table, page_table_len, NULL, out_event_val, err_buf, err_buf_len);
}

int studio_qwen3_wait_token_paged(
    StudioQwen3Engine *engine,
    uint32_t slot,
    uint64_t event_val,
    uint32_t *out_token_id,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_token_id) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_wait_token_paged");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        BOOL ok = [h.sharedEvent waitUntilSignaledValue:event_val timeoutMS:30000];
        if (!ok) {
            set_err(err_buf, err_buf_len, @"Timed out waiting on pipelined paged MTLSharedEvent");
            return -1;
        }
        id<MTLBuffer> argmax_buf = ((slot & 1u) == 0u) ? h.argmaxOutBuf : h.argmaxOutBuf1;
        *out_token_id = *(const uint32_t *)argmax_buf.contents;
        return 0;
    }
}

int studio_qwen3_forward_token(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    bool compute_logits,
    bool capture_trace,
    Q3StepOutput *out_step,
    char *err_buf,
    size_t err_buf_len)
{
    return run_forward_impl(engine, token_id, pos, NULL, 0u, compute_logits, capture_trace, false, out_step, NULL, err_buf, err_buf_len);
}

int studio_qwen3_forward_token_paged(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    const uint32_t *page_table,
    uint32_t page_table_len,
    bool compute_logits,
    Q3StepOutput *out_step,
    char *err_buf,
    size_t err_buf_len)
{
    return run_forward_impl(engine, token_id, pos, page_table, page_table_len, compute_logits, false, false, out_step, NULL, err_buf, err_buf_len);
}

int studio_qwen3_profile_token(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    return run_forward_impl(engine, token_id, pos, NULL, 0u, true, false, true, NULL, out_profile, err_buf, err_buf_len);
}

static NSUInteger encode_batch_into_slot(
    StudioQwen3Holder *h,
    uint32_t slot,
    const Q3BatchDesc *desc,
    uint32_t max_pos,
    bool use_gpu_prev_tokens,
    bool enable_profile,
    bool write_timestamps)
{
    uint32_t cur_slot = slot & 1u;
    uint32_t B = desc->batch_size;
    uint32_t num_seqs = desc->num_seqs;
    uint32_t num_logits = desc->num_logit_tokens;
    uint32_t max_blocks = h.maxSeqLen / Q3_KV_BLOCK_SIZE;

    id<MTL4CommandAllocator> alloc = (cur_slot == 0u) ? h.allocator : h.allocator1;
    id<MTL4CommandBuffer> cb = (cur_slot == 0u) ? h.commandBuffer : h.commandBuffer1;
    id<MTLBuffer> u_buf = (cur_slot == 0u) ? h.uniformBuf : h.uniformBuf1;
    id<MTLBuffer> tok_buf = (cur_slot == 0u) ? h.batchTokenIdsBuf : h.batchTokenIdsBuf1;
    id<MTLBuffer> pos_buf = (cur_slot == 0u) ? h.batchPositionsBuf : h.batchPositionsBuf1;
    id<MTLBuffer> seq_buf = (cur_slot == 0u) ? h.batchSeqIdsBuf : h.batchSeqIdsBuf1;
    id<MTLBuffer> lidx_buf = (cur_slot == 0u) ? h.batchLogitIndicesBuf : h.batchLogitIndicesBuf1;
    id<MTLBuffer> pt_buf = (cur_slot == 0u) ? h.batchSeqPageTablesBuf : h.batchSeqPageTablesBuf1;
    id<MTLBuffer> aout_buf = (cur_slot == 0u) ? h.batchArgmaxOutBuf : h.batchArgmaxOutBuf1;
    id<MTLBuffer> prev_aout_buf = (cur_slot == 0u) ? h.batchArgmaxOutBuf1 : h.batchArgmaxOutBuf;

    if (!use_gpu_prev_tokens) {
        memcpy(tok_buf.contents, desc->token_ids, (size_t)B * sizeof(uint32_t));
    }
    memcpy(pos_buf.contents, desc->positions, (size_t)B * sizeof(uint32_t));
    memcpy(seq_buf.contents, desc->seq_ids, (size_t)B * sizeof(uint32_t));
    if (num_logits > 0u && desc->logit_indices) {
        memcpy(lidx_buf.contents, desc->logit_indices, (size_t)num_logits * sizeof(uint32_t));
    }
    uint32_t *dst_pt = (uint32_t *)pt_buf.contents;
    for (uint32_t s = 0; s < num_seqs; ++s) {
        memcpy(dst_pt + (size_t)s * (size_t)max_blocks,
               desc->seq_page_tables + (size_t)s * (size_t)desc->page_table_stride,
               (size_t)desc->page_table_stride * sizeof(uint32_t));
    }

    if (write_timestamps) {
        const NSUInteger total_ts = enable_profile ? (2u + Q3_NUM_LAYERS * 9u + 3u) : 2u;
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, total_ts)];
    }
    [alloc reset];

    uint8_t *u_ptr = (uint8_t *)u_buf.contents;
    uint64_t u_gpu = u_buf.gpuAddress;
    size_t u_cur = 0;

    RmsNormParams rms_p = { .dim = Q3_HIDDEN_DIM, .eps = h.rmsEps };
    uint64_t rms_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &rms_p, sizeof(rms_p));

    BatchGemmQ4Params qkv_gemm_p = { .out_rows = 5120u, .in_cols = 2048u, .batch_size = B, .add_residual = 0u, .y_stride = 5120u };
    uint64_t qkv_gemm_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &qkv_gemm_p, sizeof(qkv_gemm_p));

    BatchGemmQ4Params o_gemm_p = { .out_rows = 2048u, .in_cols = 4096u, .batch_size = B, .add_residual = 1u, .y_stride = 2048u };
    uint64_t o_gemm_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &o_gemm_p, sizeof(o_gemm_p));

    uint64_t b_size_addr = push_uniform(u_ptr, u_gpu, &u_cur, &B, sizeof(B));
    uint32_t vocab_sz = Q3_VOCAB_SIZE;
    uint64_t vocab_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &vocab_sz, sizeof(vocab_sz));

    uint32_t b_tiles4 = (B + 3u) / 4u;
    uint32_t b_tiles8 = (B + 7u) / 8u;
    uint32_t b_tiles32 = (B + 31u) / 32u;
    uint32_t max_active_experts = (B * 8u < 128u) ? (B * 8u) : 128u;
    uint32_t max_moe_tiles32 = 128u + (B * 8u) / 32u;
    if (max_moe_tiles32 > B * 8u) max_moe_tiles32 = B * 8u;
    bool use_sgmm_linear = (B > 8u);
    bool use_sgmm_linear_n64 = (B >= 256u);
    bool use_sgmm_moe = (B >= 16u);
    bool use_sgmm_moe_m32 = (B >= 128u);
    uint32_t num_splits = (max_pos + 128u) / 128u;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 30u) num_splits = 30u;
    uint32_t prefill_splits = 1u;
    if (desc->is_single_seq_prefill && B <= 64u && max_pos >= 512u) {
        prefill_splits = (max_pos + 511u) / 512u;
        if (prefill_splits < 1u) prefill_splits = 1u;
        if (prefill_splits > 32u) prefill_splits = 32u;
    }
    float attn_scale = 1.0f / sqrtf(128.0f);

    // Compute common leading shared-prefix full KV blocks per 4-stream decode group (O(blocks), <1us)
    uint32_t shared_blk_groups[4] = { 0u, 0u, 0u, 0u };
    if (!desc->is_single_seq_prefill) {
        uint32_t num_grps = (B + 3u) / 4u;
        for (uint32_t g = 0u; g < num_grps && g < 4u; ++g) {
            uint32_t b0 = g * 4u;
            uint32_t n_seq = (B - b0 < 4u) ? (B - b0) : 4u;
            uint32_t min_full = (desc->positions[b0] + 1u) >> 4;
            for (uint32_t s = 1u; s < n_seq; ++s) {
                uint32_t fb = (desc->positions[b0 + s] + 1u) >> 4;
                if (fb < min_full) min_full = fb;
            }
            const uint32_t *pt0 = desc->seq_page_tables + (size_t)desc->seq_ids[b0] * (size_t)desc->page_table_stride;
            uint32_t sb = 0u;
            for (; sb < min_full; ++sb) {
                uint32_t p0 = pt0[sb];
                bool match = true;
                for (uint32_t s = 1u; s < n_seq; ++s) {
                    const uint32_t *pts = desc->seq_page_tables + (size_t)desc->seq_ids[b0 + s] * (size_t)desc->page_table_stride;
                    if (pts[sb] != p0) { match = false; break; }
                }
                if (!match) break;
            }
            shared_blk_groups[g] = sb;
        }
    }

    Q3ModelAddrs addrs = h.addrs;
    uint64_t bh_addr = h.batchHBuf.gpuAddress;
    uint64_t bhn_addr = h.batchHNormBuf.gpuAddress;
    uint64_t bqkv_addr = h.batchQkvBuf.gpuAddress;
    uint64_t battn_addr = h.batchAttnOutBuf.gpuAddress;
    uint64_t k_cache_addr = h.kCacheBuf.gpuAddress;
    uint64_t v_cache_addr = h.vCacheBuf.gpuAddress;
    uint64_t tok_in_addr = use_gpu_prev_tokens ? prev_aout_buf.gpuAddress : tok_buf.gpuAddress;

    NSUInteger ts_idx = 0;
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (use_gpu_prev_tokens) {
        [enc barrierAfterQueueStages:MTLStageDispatch
                        beforeStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
    }
    if (write_timestamps) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
    }

    #define PROF_TS() do { if (enable_profile) { [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++]; } } while (0)

    // 1. Batched Embedding
    [enc setComputePipelineState:h.psoBatchEmbed];
    [h.argTable setAddress:addrs.embed_tokens.weight atIndex:0];
    [h.argTable setAddress:addrs.embed_tokens.scales atIndex:1];
    [h.argTable setAddress:addrs.embed_tokens.biases atIndex:2];
    [h.argTable setAddress:tok_in_addr atIndex:3];
    [h.argTable setAddress:bh_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_dispatch(enc);
        PROF_TS();

        // 2. 48 Qwen3Moe Layers
        for (uint32_t l = 0; l < Q3_NUM_LAYERS; ++l) {
            const Q3LayerAddrs *L = &addrs.layers[l];

            // 2a. Input RMSNorm (vectorized 1-barrier 128 threads; l > 0 fused into prev layer's moe_reduce_rmsnorm)
            if (l == 0u) {
                [enc setComputePipelineState:h.psoBatchRmsNorm];
                [h.argTable setAddress:bh_addr atIndex:0];
                [h.argTable setAddress:L->input_layernorm atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:rms_p_addr atIndex:3];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);
            }
            PROF_TS();

            // 2b. Batched QKV 4-bit GEMM [5120, 2048] (SGMM M=32 N=64 for B>=256, N=32 for B>8, ZERO-K-barrier Split-K=4 M=8 N=8 for B<=8!)
            if (use_sgmm_linear_n64) {
                [enc setComputePipelineState:h.psoBatchGemmQ4SgmmN64];
                [h.argTable setAddress:L->q_proj.weight atIndex:0];
                [h.argTable setAddress:L->q_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:bqkv_addr atIndex:3];
                [h.argTable setAddress:qkv_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(5120u / 64u, b_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (use_sgmm_linear) {
                [enc setComputePipelineState:h.psoBatchGemmQ4Sgmm];
                [h.argTable setAddress:L->q_proj.weight atIndex:0];
                [h.argTable setAddress:L->q_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:bqkv_addr atIndex:3];
                [h.argTable setAddress:qkv_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(5120u / 32u, b_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoBatchGemmQ4SgmmM8N8Sk4];
                [h.argTable setAddress:L->q_proj.weight atIndex:0];
                [h.argTable setAddress:L->q_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:bqkv_addr atIndex:3];
                [h.argTable setAddress:qkv_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(5120u / 8u, b_tiles8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);
            PROF_TS();

            // 2c. Batched QK-Norm + RoPE + Paged BF16 KV Append
            BatchQkRopeParams qk_p = {
                .layer_idx = l,
                .max_seq_len = h.maxSeqLen,
                .batch_size = B,
                .max_blocks_per_seq = max_blocks,
                .scale = attn_scale,
                .rms_eps = h.rmsEps
            };
            uint64_t qk_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &qk_p, sizeof(qk_p));
            [enc setComputePipelineState:h.psoBatchQkRopeKv];
            [h.argTable setAddress:bqkv_addr atIndex:0];
            [h.argTable setAddress:L->q_norm atIndex:1];
            [h.argTable setAddress:L->k_norm atIndex:2];
            [h.argTable setAddress:h.ropeInvFreqBuf.gpuAddress atIndex:3];
            [h.argTable setAddress:pos_buf.gpuAddress atIndex:4];
            [h.argTable setAddress:seq_buf.gpuAddress atIndex:5];
            [h.argTable setAddress:pt_buf.gpuAddress atIndex:6];
            [h.argTable setAddress:k_cache_addr atIndex:7];
            [h.argTable setAddress:v_cache_addr atIndex:8];
            [h.argTable setAddress:qk_p_addr atIndex:9];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(36, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier_dispatch(enc);
            PROF_TS();

            // 2d. Batched Paged FlashAttention (4-tok/TG 128T bank-conflict-free BK=48 prefill vs multi-seq decode)
            uint32_t active_splits = (desc->is_single_seq_prefill && B >= 2u) ? prefill_splits : num_splits;
            BatchAttnParams attn_p = {
                .layer_idx = l,
                .max_seq_len = h.maxSeqLen,
                .batch_size = B,
                .max_blocks_per_seq = max_blocks,
                .num_splits = active_splits,
                .is_single_seq_prefill = desc->is_single_seq_prefill ? 1u : 0u,
                .shared_blocks = { shared_blk_groups[0], shared_blk_groups[1], shared_blk_groups[2], shared_blk_groups[3] }
            };
            uint64_t attn_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &attn_p, sizeof(attn_p));
            if (desc->is_single_seq_prefill && B >= 2u) {
                [enc setComputePipelineState:h.psoBatchPrefillAttnSgmm];
                [h.argTable setAddress:bqkv_addr atIndex:0];
                [h.argTable setAddress:pos_buf.gpuAddress atIndex:1];
                [h.argTable setAddress:pt_buf.gpuAddress atIndex:2];
                [h.argTable setAddress:k_cache_addr atIndex:3];
                [h.argTable setAddress:v_cache_addr atIndex:4];
                [h.argTable setAddress:battn_addr atIndex:5];
                [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:attn_p_addr atIndex:9];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(4, b_tiles4, prefill_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);

                if (prefill_splits > 1u) {
                    [enc setComputePipelineState:h.psoBatchDecodeReduce];
                    [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:0];
                    [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:1];
                    [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:2];
                    [h.argTable setAddress:battn_addr atIndex:3];
                    [h.argTable setAddress:attn_p_addr atIndex:4];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_dispatch(enc);
                }
            } else {
                [enc setComputePipelineState:h.psoBatchDecodeSplitKv];
                [h.argTable setAddress:bqkv_addr atIndex:0];
                [h.argTable setAddress:pos_buf.gpuAddress atIndex:1];
                [h.argTable setAddress:seq_buf.gpuAddress atIndex:2];
                [h.argTable setAddress:pt_buf.gpuAddress atIndex:3];
                [h.argTable setAddress:k_cache_addr atIndex:4];
                [h.argTable setAddress:v_cache_addr atIndex:5];
                [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:attn_p_addr atIndex:9];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(4, b_tiles4, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);

                [enc setComputePipelineState:h.psoBatchDecodeReduce];
                [h.argTable setAddress:h.batchSplitMBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchSplitLBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchSplitOBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:battn_addr atIndex:3];
                [h.argTable setAddress:attn_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_dispatch(enc);
            }
            PROF_TS();

            // 2e. Batched o_proj + residual add (SGMM M=32 N=64 for B>=256, N=32 for B>8, ZERO-K-barrier Split-K=4 M=8 N=8 for B<=8!)
            if (use_sgmm_linear_n64) {
                [enc setComputePipelineState:h.psoBatchGemmQ4SgmmN64];
                [h.argTable setAddress:L->o_proj.weight atIndex:0];
                [h.argTable setAddress:L->o_proj.scales atIndex:1];
                [h.argTable setAddress:battn_addr atIndex:2];
                [h.argTable setAddress:bh_addr atIndex:3];
                [h.argTable setAddress:o_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 64u, b_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (use_sgmm_linear) {
                [enc setComputePipelineState:h.psoBatchGemmQ4Sgmm];
                [h.argTable setAddress:L->o_proj.weight atIndex:0];
                [h.argTable setAddress:L->o_proj.scales atIndex:1];
                [h.argTable setAddress:battn_addr atIndex:2];
                [h.argTable setAddress:bh_addr atIndex:3];
                [h.argTable setAddress:o_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, b_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoBatchGemmQ4SgmmM8N8Sk4];
                [h.argTable setAddress:L->o_proj.weight atIndex:0];
                [h.argTable setAddress:L->o_proj.scales atIndex:1];
                [h.argTable setAddress:battn_addr atIndex:2];
                [h.argTable setAddress:bh_addr atIndex:3];
                [h.argTable setAddress:o_gemm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, b_tiles8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);
            PROF_TS();

            // 2f+2g. Fused Post-Attn RMSNorm + 32-TG Router for B <= 8 (ZERO RMSNorm dispatch!), else RMSNorm + Router!
            if (B <= 8u) {
                PROF_TS();
                [enc setComputePipelineState:h.psoBatchFusedRmsRouterQ8];
                [h.argTable setAddress:L->router_gate.weight atIndex:0];
                [h.argTable setAddress:L->router_gate.scales atIndex:1];
                [h.argTable setAddress:bh_addr atIndex:2];
                [h.argTable setAddress:L->post_attention_layernorm atIndex:3];
                [h.argTable setAddress:bhn_addr atIndex:4];
                [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:rms_p_addr atIndex:6];
                [h.argTable setAddress:b_size_addr atIndex:7];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);
            } else {
                [enc setComputePipelineState:h.psoBatchRmsNorm];
                [h.argTable setAddress:bh_addr atIndex:0];
                [h.argTable setAddress:L->post_attention_layernorm atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:rms_p_addr atIndex:3];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);
                PROF_TS();

                if (B >= 64u) {
                    [enc setComputePipelineState:h.psoBatchRouterQ8Sgmm];
                    [h.argTable setAddress:L->router_gate.weight atIndex:0];
                    [h.argTable setAddress:L->router_gate.scales atIndex:1];
                    [h.argTable setAddress:bhn_addr atIndex:2];
                    [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:3];
                    [h.argTable setAddress:b_size_addr atIndex:4];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(4, b_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:h.psoBatchRouterQ8];
                    [h.argTable setAddress:L->router_gate.weight atIndex:0];
                    [h.argTable setAddress:L->router_gate.scales atIndex:1];
                    [h.argTable setAddress:bhn_addr atIndex:2];
                    [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:3];
                    [h.argTable setAddress:b_size_addr atIndex:4];
                    [enc setArgumentTable:h.argTable];
                    [enc dispatchThreadgroups:MTLSizeMake(128, b_tiles8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier_dispatch(enc);
            }

            if (B <= 16u) {
                [enc setComputePipelineState:h.psoBatchTopk8AndBucket];
                [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedWeightBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:b_size_addr atIndex:6];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:7];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier_dispatch(enc);
            } else {
                [enc setComputePipelineState:h.psoBatchRouterTopk8];
                [h.argTable setAddress:h.batchRouterLogitsBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchTopkIdsBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchTopkWeightsBuf.gpuAddress atIndex:2];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_dispatch(enc);

                [enc setComputePipelineState:h.psoBatchRouteBucket];
                [h.argTable setAddress:h.batchTopkIdsBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:h.batchTopkWeightsBuf.gpuAddress atIndex:1];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchSortedWeightBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:b_size_addr atIndex:7];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:h.batchMoeTileExpertBuf.gpuAddress atIndex:9];
                [h.argTable setAddress:h.batchMoeTileC0Buf.gpuAddress atIndex:10];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier_dispatch(enc);
            }
            PROF_TS();

            // 2h. Grouped MoE Gate+Up+SiLU (load-balanced BM=32 bf16 SGMM for B>=64, BM=8 SGMM for B=16..63!)
            if (use_sgmm_moe_m32) {
                [enc setComputePipelineState:h.psoBatchMoeGateUpSgmmM32];
                [h.argTable setAddress:L->moe_gate_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_gate_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchMoeTileExpertBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchMoeTileC0Buf.gpuAddress atIndex:8];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(768u / 32u, max_moe_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (use_sgmm_moe) {
                [enc setComputePipelineState:h.psoBatchMoeGateUpSgmm];
                [h.argTable setAddress:L->moe_gate_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_gate_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:7];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(768u / 16u, max_active_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoBatchMoeGateUp];
                [h.argTable setAddress:L->moe_gate_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_gate_proj.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:7];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(192, max_active_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);
            PROF_TS();

            // 2i. Grouped MoE Down + Residual Reduce (load-balanced BM=32 bf16 SGMM for B>=64!)
            if (use_sgmm_moe_m32) {
                [enc setComputePipelineState:h.psoBatchMoeDownSgmmM32];
                [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchSortedWeightBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:h.batchMoeTileExpertBuf.gpuAddress atIndex:9];
                [h.argTable setAddress:h.batchMoeTileC0Buf.gpuAddress atIndex:10];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 64u, max_moe_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (use_sgmm_moe) {
                [enc setComputePipelineState:h.psoBatchMoeDownSgmm];
                [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchSortedWeightBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:9];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, max_active_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoBatchMoeDown];
                [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
                [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
                [h.argTable setAddress:h.batchMoeActBuf.gpuAddress atIndex:2];
                [h.argTable setAddress:h.batchExpertCountsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:h.batchExpertOffsetsBuf.gpuAddress atIndex:4];
                [h.argTable setAddress:h.batchSortedTokBuf.gpuAddress atIndex:5];
                [h.argTable setAddress:h.batchSortedSlotBuf.gpuAddress atIndex:6];
                [h.argTable setAddress:h.batchSortedWeightBuf.gpuAddress atIndex:7];
                [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:8];
                [h.argTable setAddress:h.batchActiveExpertsBuf.gpuAddress atIndex:9];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(128, max_active_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);

            if (l + 1u < Q3_NUM_LAYERS) {
                [enc setComputePipelineState:h.psoBatchMoeReduceRmsNorm];
                [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:bh_addr atIndex:1];
                [h.argTable setAddress:addrs.layers[l + 1u].input_layernorm atIndex:2];
                [h.argTable setAddress:bhn_addr atIndex:3];
                [h.argTable setAddress:rms_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:h.psoBatchMoeReduce];
                [h.argTable setAddress:h.batchMoeOutBuf.gpuAddress atIndex:0];
                [h.argTable setAddress:bh_addr atIndex:1];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);
            PROF_TS();
        }

        // 3. Final RMSNorm + LM Head + Argmax
        if (num_logits > 0u) {
            [enc setComputePipelineState:h.psoBatchFinalRmsNorm];
            [h.argTable setAddress:bh_addr atIndex:0];
            [h.argTable setAddress:addrs.final_norm atIndex:1];
            [h.argTable setAddress:lidx_buf.gpuAddress atIndex:2];
            [h.argTable setAddress:bhn_addr atIndex:3];
            [h.argTable setAddress:rms_p_addr atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(num_logits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_dispatch(enc);
            PROF_TS();

            BatchGemmQ4Params lm_p = {
                .out_rows = Q3_VOCAB_SIZE,
                .in_cols = 2048u,
                .batch_size = num_logits,
                .add_residual = 0u,
                .y_stride = Q3_VOCAB_SIZE
            };
            uint64_t lm_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &lm_p, sizeof(lm_p));
            if (num_logits == 1u) {
                GemvQ4Params lm_gemv_p = { .out_rows = Q3_VOCAB_SIZE, .in_cols = 2048u, .add_residual = 0u };
                uint64_t lm_gp_addr = push_uniform(u_ptr, u_gpu, &u_cur, &lm_gemv_p, sizeof(lm_gemv_p));
                uint32_t lm_tgs = (Q3_VOCAB_SIZE + 15u) / 16u;
                [enc setComputePipelineState:h.psoGemvQ4];
                [h.argTable setAddress:addrs.lm_head.weight atIndex:0];
                [h.argTable setAddress:addrs.lm_head.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchLogitsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:lm_gp_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (num_logits > 8u) {
                uint32_t lm_tiles32 = (num_logits + 31u) / 32u;
                uint32_t lm_tgs = (Q3_VOCAB_SIZE + 31u) / 32u;
                [enc setComputePipelineState:h.psoBatchGemmQ4Sgmm];
                [h.argTable setAddress:addrs.lm_head.weight atIndex:0];
                [h.argTable setAddress:addrs.lm_head.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchLogitsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:lm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, lm_tiles32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t lm_tiles8 = (num_logits + 7u) / 8u;
                uint32_t lm_tgs = (Q3_VOCAB_SIZE + 31u) / 32u;
                [enc setComputePipelineState:h.psoBatchGemmQ4SgmmM8];
                [h.argTable setAddress:addrs.lm_head.weight atIndex:0];
                [h.argTable setAddress:addrs.lm_head.scales atIndex:1];
                [h.argTable setAddress:bhn_addr atIndex:2];
                [h.argTable setAddress:h.batchLogitsBuf.gpuAddress atIndex:3];
                [h.argTable setAddress:lm_p_addr atIndex:4];
                [enc setArgumentTable:h.argTable];
                [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, lm_tiles8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier_dispatch(enc);
            PROF_TS();

            [enc setComputePipelineState:h.psoBatchArgmaxStage1];
            [h.argTable setAddress:h.batchLogitsBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchArgmaxPvBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.batchArgmaxPiBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:vocab_p_addr atIndex:3];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(32, num_logits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_dispatch(enc);

            [enc setComputePipelineState:h.psoBatchArgmax];
            [h.argTable setAddress:h.batchArgmaxPvBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.batchArgmaxPiBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:aout_buf.gpuAddress atIndex:2];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(1, num_logits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (write_timestamps && (!enable_profile || num_logits > 0u)) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }
        #undef PROF_TS
        [enc endEncoding];
        [cb endCommandBuffer];
        return ts_idx;
}

static int validate_batch_desc(
    StudioQwen3Holder *h,
    const Q3BatchDesc *desc,
    bool require_token_ids,
    uint32_t *out_max_pos,
    char *err_buf,
    size_t err_buf_len)
{
    if (!desc || desc->batch_size == 0u || desc->batch_size > Q3_MAX_BATCH_TOKENS ||
        desc->num_seqs == 0u || desc->num_seqs > Q3_MAX_BATCH_SEQS ||
        desc->num_logit_tokens > Q3_MAX_LOGIT_TOKENS ||
        (require_token_ids && !desc->token_ids) || !desc->positions || !desc->seq_ids || !desc->seq_page_tables) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to Qwen3 batched pass");
        return -1;
    }
    uint32_t max_blocks = h.maxSeqLen / Q3_KV_BLOCK_SIZE;
    if (desc->page_table_stride == 0u || desc->page_table_stride > max_blocks) {
        set_err(err_buf, err_buf_len, @"Invalid page_table_stride in Qwen3 batched pass");
        return -1;
    }
    uint32_t max_pos = 0u;
    for (uint32_t b = 0; b < desc->batch_size; ++b) {
        if (desc->positions[b] >= h.maxSeqLen) {
            set_err(err_buf, err_buf_len, @"Batch position exceeds engine max_seq_len");
            return -1;
        }
        if (desc->seq_ids[b] >= desc->num_seqs) {
            set_err(err_buf, err_buf_len, @"Batch seq_id out of range");
            return -1;
        }
        if (desc->positions[b] > max_pos) max_pos = desc->positions[b];
    }
    *out_max_pos = max_pos;
    return 0;
}

static int run_batch_impl(
    StudioQwen3Engine *engine,
    const Q3BatchDesc *desc,
    bool enable_profile,
    Q3BatchOutput *out_batch,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || (!out_batch && !out_profile)) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_forward_batch");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        uint32_t max_pos = 0u;
        if (validate_batch_desc(h, desc, true, &max_pos, err_buf, err_buf_len) != 0) {
            return -1;
        }
        uint32_t num_logits = desc->num_logit_tokens;

        double t0 = now_ms();
        NSUInteger ts_idx = encode_batch_into_slot(h, 0u, desc, max_pos, false, enable_profile, true);

        id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };
        [h.queue commit:cbs count:1];
        h.nextEventValue += 1;
        uint64_t target_val = h.nextEventValue;
        [h.queue signalEvent:h.sharedEvent value:target_val];

        BOOL ok = [h.sharedEvent waitUntilSignaledValue:target_val timeoutMS:60000];
        if (!ok) {
            set_err(err_buf, err_buf_len, @"Timed out waiting on MTLSharedEvent during Qwen3 batched pass");
            return -1;
        }
        double t1 = now_ms();

        NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, ts_idx)];
        const MTL4TimestampHeapEntry *entries = (ts_data && ts_data.length >= ts_idx * sizeof(MTL4TimestampHeapEntry))
            ? (const MTL4TimestampHeapEntry *)ts_data.bytes
            : NULL;
        uint64_t total_ticks = 0;
        double gpu_ms = t1 - t0;
        if (entries && ts_idx >= 2 && entries[ts_idx - 1].timestamp > entries[0].timestamp) {
            total_ticks = entries[ts_idx - 1].timestamp - entries[0].timestamp;
            gpu_ms = (double)total_ticks / 24000.0;
        }

        if (out_batch) {
            memset(out_batch, 0, sizeof(*out_batch));
            out_batch->gpu_ms = gpu_ms;
            out_batch->host_wall_ms = t1 - t0;
            if (num_logits > 0u) {
                memcpy(out_batch->next_token_ids, h.batchArgmaxOutBuf.contents, (size_t)num_logits * sizeof(uint32_t));
            }
        }
        if (enable_profile && out_profile && entries && total_ticks > 0) {
            memset(out_profile, 0, sizeof(*out_profile));
            double ms_per_tick = 1.0 / 24000.0;
            out_profile->total_gpu_ms = gpu_ms;
            #define ADD_BD(field, a, b) do { \
                if (entries[(b)].timestamp >= entries[(a)].timestamp) \
                    out_profile->field += (double)(entries[(b)].timestamp - entries[(a)].timestamp) * ms_per_tick; \
            } while (0)
            ADD_BD(embed_ms, 0, 1);
            NSUInteger cur = 1;
            for (uint32_t l = 0; l < Q3_NUM_LAYERS; ++l) {
                ADD_BD(rms_norm_ms, cur, cur + 1); cur += 1;
                ADD_BD(qkv_proj_ms, cur, cur + 1); cur += 1;
                ADD_BD(qk_rope_kv_ms, cur, cur + 1); cur += 1;
                ADD_BD(gqa_attn_ms, cur, cur + 1); cur += 1;
                ADD_BD(o_proj_ms, cur, cur + 1); cur += 1;
                ADD_BD(rms_norm_ms, cur, cur + 1); cur += 1;
                ADD_BD(router_q8_ms, cur, cur + 1); cur += 1;
                ADD_BD(moe_gate_up_ms, cur, cur + 1); cur += 1;
                ADD_BD(moe_down_ms, cur, cur + 1); cur += 1;
            }
            if (num_logits > 0u) {
                ADD_BD(rms_norm_ms, cur, cur + 1); cur += 1;
                ADD_BD(lm_head_ms, cur, cur + 1); cur += 1;
                ADD_BD(argmax_ms, cur, cur + 1);
            }
            #undef ADD_BD
            out_profile->accounted_ms =
                out_profile->embed_ms + out_profile->rms_norm_ms + out_profile->qkv_proj_ms +
                out_profile->qk_rope_kv_ms + out_profile->gqa_attn_ms + out_profile->o_proj_ms +
                out_profile->router_q8_ms + out_profile->moe_gate_up_ms + out_profile->moe_down_ms +
                out_profile->lm_head_ms + out_profile->argmax_ms;
        }
        return 0;
    }
}

int studio_qwen3_forward_batch(
    StudioQwen3Engine *engine,
    const Q3BatchDesc *desc,
    Q3BatchOutput *out_batch,
    char *err_buf,
    size_t err_buf_len)
{
    return run_batch_impl(engine, desc, false, out_batch, NULL, err_buf, err_buf_len);
}

int studio_qwen3_profile_batch(
    StudioQwen3Engine *engine,
    const Q3BatchDesc *desc,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    return run_batch_impl(engine, desc, true, NULL, out_profile, err_buf, err_buf_len);
}

int studio_qwen3_submit_decode_batch_async(
    StudioQwen3Engine *engine,
    uint32_t slot,
    bool use_gpu_prev_tokens,
    const Q3BatchDesc *desc,
    uint64_t *out_event_val,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_event_val) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_submit_decode_batch_async");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        uint32_t max_pos = 0u;
        if (validate_batch_desc(h, desc, !use_gpu_prev_tokens, &max_pos, err_buf, err_buf_len) != 0) {
            return -1;
        }
        uint32_t cur_slot = slot & 1u;
        encode_batch_into_slot(h, cur_slot, desc, max_pos, use_gpu_prev_tokens, false, false);

        id<MTL4CommandBuffer> cb = (cur_slot == 0u) ? h.commandBuffer : h.commandBuffer1;
        id<MTL4CommandBuffer> cbs[1] = { cb };
        [h.queue commit:cbs count:1];
        h.nextEventValue += 1;
        uint64_t ev = h.nextEventValue;
        [h.queue signalEvent:h.sharedEvent value:ev];
        *out_event_val = ev;
        return 0;
    }
}

int studio_qwen3_wait_decode_batch(
    StudioQwen3Engine *engine,
    uint32_t slot,
    uint64_t event_val,
    uint32_t num_logits,
    uint32_t *out_token_ids,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_token_ids || num_logits > Q3_MAX_LOGIT_TOKENS) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_wait_decode_batch");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
        BOOL ok = [h.sharedEvent waitUntilSignaledValue:event_val timeoutMS:60000];
        if (!ok) {
            set_err(err_buf, err_buf_len, @"Timed out waiting on pipelined batch MTLSharedEvent");
            return -1;
        }
        id<MTLBuffer> aout_buf = ((slot & 1u) == 0u) ? h.batchArgmaxOutBuf : h.batchArgmaxOutBuf1;
        if (num_logits > 0u) {
            memcpy(out_token_ids, aout_buf.contents, (size_t)num_logits * sizeof(uint32_t));
        }
        return 0;
    }
}

const float *studio_qwen3_logits_ptr(const StudioQwen3Engine *engine) {
    if (!engine) return NULL;
    StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
    return (const float *)h.logitsBuf.contents;
}

const float *studio_qwen3_batch_logits_ptr(const StudioQwen3Engine *engine) {
    if (!engine) return NULL;
    StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
    return (const float *)h.batchLogitsBuf.contents;
}

const float *studio_qwen3_trace_ptr(const StudioQwen3Engine *engine) {
    if (!engine) return NULL;
    StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
    return (const float *)h.traceBuf.contents;
}
