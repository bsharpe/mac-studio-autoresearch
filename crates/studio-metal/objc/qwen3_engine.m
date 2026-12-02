#import "qwen3_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import <time.h>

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
} AttnParams;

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

@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) id<MTLComputePipelineState> psoEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFusedRmsQkv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoOProj;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGemvQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoQkRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaAttn;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRouterGemv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRouterQ8;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeGateUp;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMoeDown;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmaxStage1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmax;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCopyTrace;

@property (nonatomic, assign) Q3ModelAddrs addrs;
@property (nonatomic, assign) uint32_t maxSeqLen;
@property (nonatomic, assign) float rmsEps;
@property (nonatomic, assign) float ropeTheta;
@end

@implementation StudioQwen3Holder
@end

static id<MTLComputePipelineState> load_pso(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString *name,
    char *err_buf,
    size_t err_buf_len)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Missing Metal kernel '%@'", name]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"PSO '%@' failed: %@", name, err.localizedDescription]);
        return nil;
    }
    return pso;
}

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
        size_t aligned_len = (total_bytes + 16383u) & ~(size_t)16383u;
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
    if (!arena || !addrs || max_seq_len == 0) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_engine_create");
        return NULL;
    }
    @autoreleasepool {
        StudioWeightArenaHolder *arena_h = (__bridge StudioWeightArenaHolder *)arena;
        id<MTLDevice> device = arena_h.device;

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

        // Strict 16-bit (bfloat16) KV cache: [48, max_seq_len, 4, 128] * 2 bytes each for K and V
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
        id<MTLBuffer> q_buf = [device newBufferWithLength:4096 * sizeof(float) options:MTLResourceStorageModeShared];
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

        MTLResidencySetDescriptor *rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 32;
        rs_desc.label = @"studio.qwen3.residency";
        id<MTLResidencySet> residency_set = [device newResidencySetWithDescriptor:rs_desc error:&err];
        if (!residency_set) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"ResidencySet failed: %@", err.localizedDescription]);
            return NULL;
        }
        id<MTLAllocation> all_allocs[21] = {
            arena_h.buffer, k_cache, v_cache,
            h_buf, h_norm_buf, q_buf, k_buf, v_buf, attn_out_buf, router_logits_buf,
            topk_ids_buf, topk_w_buf, moe_act_buf, logits_buf, argmax_pv_buf, argmax_pi_buf,
            argmax_buf, argmax_buf1, trace_buf, uniform_buf, uniform_buf1
        };
        [residency_set addAllocations:all_allocs count:21];
        [residency_set commit];
        [residency_set requestResidency];
        [queue addResidencySet:residency_set];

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
        h.nextEventValue = 0;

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
        h.library = lib;

        h.psoEmbed = load_pso(device, lib, @"q3_embed_q4", err_buf, err_buf_len);
        h.psoRmsNorm = load_pso(device, lib, @"q3_rmsnorm_f32_bf16", err_buf, err_buf_len);
        h.psoFusedRmsQkv = load_pso(device, lib, @"q3_fused_rms_qkv_q4", err_buf, err_buf_len);
        h.psoOProj = load_pso(device, lib, @"q3_oproj_q4_add_residual", err_buf, err_buf_len);
        h.psoGemvQ4 = load_pso(device, lib, @"q3_gemv_q4_k2048_4096", err_buf, err_buf_len);
        h.psoQkRopeKv = load_pso(device, lib, @"q3_qk_norm_rope_kv_append", err_buf, err_buf_len);
        h.psoGqaAttn = load_pso(device, lib, @"q3_gqa_decode_attn", err_buf, err_buf_len);
        h.psoRouterGemv = load_pso(device, lib, @"q3_moe_router_q8_gemv", err_buf, err_buf_len);
        h.psoRouterQ8 = load_pso(device, lib, @"q3_moe_router_q8_topk8", err_buf, err_buf_len);
        h.psoMoeGateUp = load_pso(device, lib, @"q3_moe_gate_up_swiglu_q4", err_buf, err_buf_len);
        h.psoMoeDown = load_pso(device, lib, @"q3_moe_down_weighted_add_q4", err_buf, err_buf_len);
        h.psoArgmaxStage1 = load_pso(device, lib, @"q3_argmax_stage1", err_buf, err_buf_len);
        h.psoArgmax = load_pso(device, lib, @"q3_argmax_f32", err_buf, err_buf_len);
        h.psoCopyTrace = load_pso(device, lib, @"q3_copy_trace_slot", err_buf, err_buf_len);
        if (!h.psoEmbed || !h.psoRmsNorm || !h.psoFusedRmsQkv || !h.psoOProj || !h.psoGemvQ4 || !h.psoQkRopeKv ||
            !h.psoGqaAttn || !h.psoRouterGemv || !h.psoRouterQ8 || !h.psoMoeGateUp || !h.psoMoeDown ||
            !h.psoArgmaxStage1 || !h.psoArgmax || !h.psoCopyTrace) {
            return NULL;
        }

        h.addrs = *addrs;
        h.maxSeqLen = max_seq_len;
        h.rmsEps = rms_eps;
        h.ropeTheta = rope_theta;

        return (StudioQwen3Engine *)CFBridgingRetain(h);
    }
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
    uint32_t pos,
    bool compute_logits,
    bool capture_trace,
    bool enable_profile,
    bool write_start_ts,
    NSUInteger start_ts_idx,
    bool write_end_ts,
    NSUInteger end_ts_idx)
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
    uint64_t k_addr = h.kBuf.gpuAddress;
    uint64_t v_addr = h.vBuf.gpuAddress;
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
    float log2_theta = log2f(h.ropeTheta);
    for (uint32_t i = 0; i < 64u; ++i) {
        float inv_freq = exp2f((-2.0f * (float)i * (1.0f / 128.0f)) * log2_theta);
        float angle = pos_f * inv_freq;
        rope_cs[i * 2u + 0u] = cosf(angle);
        rope_cs[i * 2u + 1u] = sinf(angle);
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

        // 2a+2b. Fused input_layernorm + Q/K/V projections (320 TGs x 256 threads = 8 sg x 2 rows)
        [enc setComputePipelineState:h.psoFusedRmsQkv];
        [h.argTable setAddress:h_addr atIndex:0];
        [h.argTable setAddress:L->input_layernorm atIndex:1];
        [h.argTable setAddress:L->q_proj.weight atIndex:2];
        [h.argTable setAddress:L->q_proj.scales atIndex:3];
        [h.argTable setAddress:L->q_proj.biases atIndex:4];
        [h.argTable setAddress:L->k_proj.weight atIndex:5];
        [h.argTable setAddress:L->k_proj.scales atIndex:6];
        [h.argTable setAddress:L->k_proj.biases atIndex:7];
        [h.argTable setAddress:L->v_proj.weight atIndex:8];
        [h.argTable setAddress:L->v_proj.scales atIndex:9];
        [h.argTable setAddress:L->v_proj.biases atIndex:10];
        [h.argTable setAddress:q_addr atIndex:11];
        [h.argTable setAddress:k_addr atIndex:12];
        [h.argTable setAddress:v_addr atIndex:13];
        [h.argTable setAddress:rms_p_addr atIndex:14];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(320, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2c+2d. FUSED QK-Norm + Precomputed RoPE + BF16 KV Append + GQA Decode Attention
        AttnParams attn_p = {
            .pos = pos,
            .layer_idx = l,
            .max_seq_len = h.maxSeqLen,
            .scale = attn_scale,
            .rms_eps = h.rmsEps
        };
        uint64_t attn_p_addr = push_uniform(u_ptr, u_gpu, &u_cur, &attn_p, sizeof(attn_p));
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
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2e. High-occupancy 2-row/sg Output projection + fused residual add (256 TGs x 128 threads)
        [enc setComputePipelineState:h.psoOProj];
        [h.argTable setAddress:L->o_proj.weight atIndex:0];
        [h.argTable setAddress:L->o_proj.scales atIndex:1];
        [h.argTable setAddress:L->o_proj.biases atIndex:2];
        [h.argTable setAddress:attn_out_addr atIndex:3];
        [h.argTable setAddress:h_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2f+2g. Fused post_attention_layernorm + Parallel 8-bit Router GEMV (32 TGs)
        [enc setComputePipelineState:h.psoRouterGemv];
        [h.argTable setAddress:L->router_gate.weight atIndex:0];
        [h.argTable setAddress:L->router_gate.scales atIndex:1];
        [h.argTable setAddress:L->router_gate.biases atIndex:2];
        [h.argTable setAddress:h_addr atIndex:3];
        [h.argTable setAddress:L->post_attention_layernorm atIndex:4];
        [h.argTable setAddress:h_norm_addr atIndex:5];
        [h.argTable setAddress:router_logits_addr atIndex:6];
        [h.argTable setAddress:rms_p_addr atIndex:7];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2h. Fused Router Softmax/Top-8 + MoE Gate + Up + SwiGLU (96 x 8 = 768 TGs x 256 threads)
        [enc setComputePipelineState:h.psoMoeGateUp];
        [h.argTable setAddress:L->moe_gate_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_gate_proj.scales atIndex:1];
        [h.argTable setAddress:L->moe_gate_proj.biases atIndex:2];
        [h.argTable setAddress:L->moe_up_proj.weight atIndex:3];
        [h.argTable setAddress:L->moe_up_proj.scales atIndex:4];
        [h.argTable setAddress:L->moe_up_proj.biases atIndex:5];
        [h.argTable setAddress:h_norm_addr atIndex:6];
        [h.argTable setAddress:router_logits_addr atIndex:7];
        [h.argTable setAddress:topk_ids_addr atIndex:8];
        [h.argTable setAddress:topk_w_addr atIndex:9];
        [h.argTable setAddress:moe_act_addr atIndex:10];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(96, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

        // 2i. Coalesced 1-row/sg MoE Down + Weighted Sum + Residual Add (512 TGs x 128 threads)
        [enc setComputePipelineState:h.psoMoeDown];
        [h.argTable setAddress:L->moe_down_proj.weight atIndex:0];
        [h.argTable setAddress:L->moe_down_proj.scales atIndex:1];
        [h.argTable setAddress:L->moe_down_proj.biases atIndex:2];
        [h.argTable setAddress:moe_act_addr atIndex:3];
        [h.argTable setAddress:topk_ids_addr atIndex:4];
        [h.argTable setAddress:topk_w_addr atIndex:5];
        [h.argTable setAddress:h_addr atIndex:6];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        [h.argTable setAddress:addrs.lm_head.biases atIndex:2];
        [h.argTable setAddress:h_norm_addr atIndex:3];
        [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:lm_gemv_p_addr atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier_dispatch(enc);
        if (enable_profile) {
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:ts_idx++];
        }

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

        const NSUInteger total_ts_count = enable_profile ? (2u + Q3_NUM_LAYERS * 6u + 3u) : 2u;
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, total_ts_count)];

        double t0 = now_ms();
        NSUInteger ts_idx = encode_forward_into_slot(
            h, 0u, token_id, 0u, h.argmaxOutBuf.gpuAddress, pos,
            compute_logits, capture_trace, enable_profile,
            true, 0u, true, 1u);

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
        encode_forward_into_slot(
            h, 0u, first_token_id, 0u, argmax_bufs[0].gpuAddress, start_pos,
            true, false, false,
            true, 0u, (num_steps == 1u), 1u);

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
                start_pos + k,
                true, false, false,
                false, 0u, is_last, 1u);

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
    return run_forward_impl(engine, token_id, pos, compute_logits, capture_trace, false, out_step, NULL, err_buf, err_buf_len);
}

int studio_qwen3_profile_token(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len)
{
    return run_forward_impl(engine, token_id, pos, true, false, true, NULL, out_profile, err_buf, err_buf_len);
}

const float *studio_qwen3_logits_ptr(const StudioQwen3Engine *engine) {
    if (!engine) return NULL;
    StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
    return (const float *)h.logitsBuf.contents;
}

const float *studio_qwen3_trace_ptr(const StudioQwen3Engine *engine) {
    if (!engine) return NULL;
    StudioQwen3Holder *h = (__bridge StudioQwen3Holder *)engine;
    return (const float *)h.traceBuf.contents;
}
