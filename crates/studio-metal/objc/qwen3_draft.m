#import "qwen3_draft.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdio.h>
#import <string.h>

extern id<MTLBuffer> studio_weight_arena_mtl_buffer(StudioWeightArena *arena);
extern id<MTLDevice> studio_weight_arena_mtl_device(StudioWeightArena *arena);

static const uint32_t QD_MAX_SPLITS = 32;
static const uint32_t QD_PREFILL_CB_TOKENS = 64;

static void qd_set_err(char *err_buf, size_t err_buf_len, NSString *msg) {
    if (!err_buf || err_buf_len == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Qwen3 draft Metal 4 error";
    snprintf(err_buf, err_buf_len, "%s", utf8 ? utf8 : "unknown Qwen3 draft Metal 4 error");
}

static inline uint64_t qd_push_uniform(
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

static inline void qd_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    uint32_t add_residual;
    float rms_eps;
} QdGemvParams;

typedef struct {
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t max_seq_len;
    float scale;
    float rms_eps;
} QdQkRopeParams;

typedef struct {
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t max_seq_len;
    uint32_t num_splits;
} QdAttnParams;

typedef struct {
    uint32_t dim;
    float eps;
} QdRmsNormParams;

typedef struct {
    uint64_t src_off;
    uint64_t dst_off;
    uint64_t len_bytes;
    uint64_t shard_len;
} QdPackCopyParams;

typedef struct {
    uint64_t s_off;
    uint64_t b_off;
    uint64_t dst_u32_off;
    uint64_t count_pairs;
} QdPackSb2Params;

typedef struct {
    uint64_t g_off;
    uint64_t u_off;
    uint64_t dst_off;
    uint64_t g_shard_len;
    uint64_t u_shard_len;
    uint32_t num_rows;
    uint32_t row_bytes;
} QdPackRowsParams;

typedef struct {
    uint64_t gs_off;
    uint64_t gb_off;
    uint64_t us_off;
    uint64_t ub_off;
    uint64_t dst_u32_off;
    uint32_t num_rows;
    uint32_t groups_per_row;
} QdPackRowsSb2Params;

@interface StudioQwen3DraftHolder : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer;
@property (nonatomic, strong) id<MTL4ArgumentTable> argTable;
@property (nonatomic, strong) id<MTLResidencySet> residencySet;
@property (nonatomic, strong) id<MTLSharedEvent> sharedEvent;
@property (nonatomic, assign) uint64_t nextEventValue;

@property (nonatomic, strong) id<MTLBuffer> weightArenaBuf;
@property (nonatomic, strong) id<MTLBuffer> kCacheBuf;
@property (nonatomic, strong) id<MTLBuffer> vCacheBuf;
@property (nonatomic, strong) id<MTLBuffer> hBuf;
@property (nonatomic, strong) id<MTLBuffer> hNormBuf;
@property (nonatomic, strong) id<MTLBuffer> qkvBuf;
@property (nonatomic, strong) id<MTLBuffer> attnOutBuf;
@property (nonatomic, strong) id<MTLBuffer> mlpActBuf;
@property (nonatomic, strong) id<MTLBuffer> logitsBuf;
@property (nonatomic, strong) id<MTLBuffer> splitMBuf;
@property (nonatomic, strong) id<MTLBuffer> splitLBuf;
@property (nonatomic, strong) id<MTLBuffer> splitOBuf;
@property (nonatomic, strong) id<MTLBuffer> argmaxPvBuf;
@property (nonatomic, strong) id<MTLBuffer> argmaxPiBuf;
@property (nonatomic, strong) id<MTLBuffer> draftOutBuf;   // [QD_MAX_DRAFT_K] u32
@property (nonatomic, strong) id<MTLBuffer> ropeInvFreqBuf;// [64] f32
@property (nonatomic, strong) id<MTLBuffer> uniformBuf;    // 2 MiB bump arena

@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) id<MTLComputePipelineState> psoEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFusedRmsQkv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoQkRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaSplitKv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGqaSplitKvReduce;
@property (nonatomic, strong) id<MTLComputePipelineState> psoGemvQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> psoFusedRmsGateUp;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmaxStage1;
@property (nonatomic, strong) id<MTLComputePipelineState> psoArgmax;

@property (nonatomic, assign) QdModelAddrs addrs;
@property (nonatomic, assign) uint32_t maxSeqLen;
@property (nonatomic, assign) float rmsEps;
@property (nonatomic, assign) float ropeTheta;
@end

@implementation StudioQwen3DraftHolder
@end

static void encode_draft_token_step(
    StudioQwen3DraftHolder *h,
    id<MTL4ComputeCommandEncoder> enc,
    uint8_t *u_ptr,
    uint64_t u_gpu,
    size_t *u_cur,
    uint32_t cpu_tok_id,
    uint64_t gpu_tok_addr, // 0 -> cpu_tok_id; non-zero -> read token from GPU buffer
    uint32_t pos,
    bool compute_logits,
    uint64_t out_argmax_addr)
{
    QdModelAddrs addrs = h.addrs;
    uint64_t h_addr = h.hBuf.gpuAddress;
    uint64_t hn_addr = h.hNormBuf.gpuAddress;
    uint64_t qkv_addr = h.qkvBuf.gpuAddress;
    uint64_t attn_addr = h.attnOutBuf.gpuAddress;
    uint64_t mlp_addr = h.mlpActBuf.gpuAddress;
    uint64_t kc_addr = h.kCacheBuf.gpuAddress;
    uint64_t vc_addr = h.vCacheBuf.gpuAddress;
    uint64_t inv_freq_addr = h.ropeInvFreqBuf.gpuAddress;

    // 1. Embedding lookup
    uint32_t tok_cfg[2] = { cpu_tok_id, gpu_tok_addr ? 1u : 0u };
    uint64_t tok_cfg_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, tok_cfg, sizeof(tok_cfg));
    [enc setComputePipelineState:h.psoEmbed];
    [h.argTable setAddress:addrs.embed_tokens.weight atIndex:0];
    [h.argTable setAddress:addrs.embed_tokens.scales atIndex:1];
    [h.argTable setAddress:addrs.embed_tokens.biases atIndex:2];
    [h.argTable setAddress:h_addr atIndex:3];
    [h.argTable setAddress:(gpu_tok_addr ? gpu_tok_addr : h.draftOutBuf.gpuAddress) atIndex:4];
    [h.argTable setAddress:tok_cfg_addr atIndex:5];
    [enc setArgumentTable:h.argTable];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    qd_barrier(enc);

    QdGemvParams qkv_p = { .out_rows = 4096u, .in_cols = QD_HIDDEN_DIM, .add_residual = 0u, .rms_eps = h.rmsEps };
    uint64_t qkv_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &qkv_p, sizeof(qkv_p));
    QdGemvParams o_p = { .out_rows = QD_HIDDEN_DIM, .in_cols = 2048u, .add_residual = 1u, .rms_eps = h.rmsEps };
    uint64_t o_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &o_p, sizeof(o_p));
    QdGemvParams gu_p = { .out_rows = QD_INTER_DIM, .in_cols = QD_HIDDEN_DIM, .add_residual = 0u, .rms_eps = h.rmsEps };
    uint64_t gu_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &gu_p, sizeof(gu_p));
    QdGemvParams dn_p = { .out_rows = QD_HIDDEN_DIM, .in_cols = QD_INTER_DIM, .add_residual = 1u, .rms_eps = h.rmsEps };
    uint64_t dn_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &dn_p, sizeof(dn_p));

    uint32_t num_splits = (pos < 256u) ? 1u : ((pos + 256u) / 256u);
    if (num_splits > QD_MAX_SPLITS) num_splits = QD_MAX_SPLITS;
    float scale = 1.0f / sqrtf(128.0f);

    for (uint32_t l = 0u; l < QD_NUM_LAYERS; ++l) {
        const QdLayerAddrs *L = &addrs.layers[l];

        // 2a. Fused Input RMSNorm + QKV
        [enc setComputePipelineState:h.psoFusedRmsQkv];
        [h.argTable setAddress:L->qkv_proj.weight atIndex:0];
        [h.argTable setAddress:L->qkv_proj.scales atIndex:1];
        [h.argTable setAddress:h_addr atIndex:2];
        [h.argTable setAddress:L->input_layernorm atIndex:3];
        [h.argTable setAddress:qkv_addr atIndex:4];
        [h.argTable setAddress:qkv_p_addr atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(4096u / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qd_barrier(enc);

        // 2b. QK-Norm + RoPE + BF16 KV Append
        QdQkRopeParams qk_p = {
            .pos = pos, .layer_idx = l, .max_seq_len = h.maxSeqLen,
            .scale = scale, .rms_eps = h.rmsEps,
        };
        uint64_t qk_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &qk_p, sizeof(qk_p));
        [enc setComputePipelineState:h.psoQkRopeKv];
        [h.argTable setAddress:qkv_addr atIndex:0];
        [h.argTable setAddress:L->q_norm atIndex:1];
        [h.argTable setAddress:L->k_norm atIndex:2];
        [h.argTable setAddress:inv_freq_addr atIndex:3];
        [h.argTable setAddress:kc_addr atIndex:4];
        [h.argTable setAddress:vc_addr atIndex:5];
        [h.argTable setAddress:qk_p_addr atIndex:6];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qd_barrier(enc);

        // 2c. GQA Attention (Split-KV over strict 16-bit BF16 KV)
        QdAttnParams ap = { .pos = pos, .layer_idx = l, .max_seq_len = h.maxSeqLen, .num_splits = num_splits };
        uint64_t ap_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &ap, sizeof(ap));
        [enc setComputePipelineState:h.psoGqaSplitKv];
        [h.argTable setAddress:qkv_addr atIndex:0];
        [h.argTable setAddress:kc_addr atIndex:1];
        [h.argTable setAddress:vc_addr atIndex:2];
        [h.argTable setAddress:attn_addr atIndex:3];
        [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:4];
        [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:5];
        [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:6];
        [h.argTable setAddress:ap_addr atIndex:7];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(16, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qd_barrier(enc);

        if (num_splits > 1u) {
            [enc setComputePipelineState:h.psoGqaSplitKvReduce];
            [h.argTable setAddress:h.splitMBuf.gpuAddress atIndex:0];
            [h.argTable setAddress:h.splitLBuf.gpuAddress atIndex:1];
            [h.argTable setAddress:h.splitOBuf.gpuAddress atIndex:2];
            [h.argTable setAddress:attn_addr atIndex:3];
            [h.argTable setAddress:ap_addr atIndex:4];
            [enc setArgumentTable:h.argTable];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            qd_barrier(enc);
        }

        // 2d. o_proj + residual
        [enc setComputePipelineState:h.psoGemvQ4];
        [h.argTable setAddress:L->o_proj.weight atIndex:0];
        [h.argTable setAddress:L->o_proj.scales atIndex:1];
        [h.argTable setAddress:attn_addr atIndex:2];
        [h.argTable setAddress:h_addr atIndex:3];
        [h.argTable setAddress:o_p_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(QD_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qd_barrier(enc);

        // 2e. Fused Post-Attn RMSNorm + Gate+Up + SwiGLU
        [enc setComputePipelineState:h.psoFusedRmsGateUp];
        [h.argTable setAddress:L->gate_up_proj.weight atIndex:0];
        [h.argTable setAddress:L->gate_up_proj.scales atIndex:1];
        [h.argTable setAddress:h_addr atIndex:2];
        [h.argTable setAddress:L->post_attention_layernorm atIndex:3];
        [h.argTable setAddress:mlp_addr atIndex:4];
        [h.argTable setAddress:gu_p_addr atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(QD_INTER_DIM / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qd_barrier(enc);

        // 2f. down_proj + residual
        [enc setComputePipelineState:h.psoGemvQ4];
        [h.argTable setAddress:L->down_proj.weight atIndex:0];
        [h.argTable setAddress:L->down_proj.scales atIndex:1];
        [h.argTable setAddress:mlp_addr atIndex:2];
        [h.argTable setAddress:h_addr atIndex:3];
        [h.argTable setAddress:dn_p_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(QD_HIDDEN_DIM / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qd_barrier(enc);
    }

    if (compute_logits) {
        // 3a. Final RMSNorm (dim=1024)
        QdRmsNormParams fn_p = { .dim = QD_HIDDEN_DIM, .eps = h.rmsEps };
        uint64_t fn_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &fn_p, sizeof(fn_p));
        [enc setComputePipelineState:h.psoRmsNorm];
        [h.argTable setAddress:h_addr atIndex:0];
        [h.argTable setAddress:addrs.final_norm atIndex:1];
        [h.argTable setAddress:hn_addr atIndex:2];
        [h.argTable setAddress:fn_p_addr atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qd_barrier(enc);

        // 3b. lm_head [151936, 1024]
        QdGemvParams lm_p = { .out_rows = QD_VOCAB_SIZE, .in_cols = QD_HIDDEN_DIM, .add_residual = 0u, .rms_eps = h.rmsEps };
        uint64_t lm_p_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &lm_p, sizeof(lm_p));
        [enc setComputePipelineState:h.psoGemvQ4];
        [h.argTable setAddress:addrs.lm_head.weight atIndex:0];
        [h.argTable setAddress:addrs.lm_head.scales atIndex:1];
        [h.argTable setAddress:hn_addr atIndex:2];
        [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:3];
        [h.argTable setAddress:lm_p_addr atIndex:4];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake((QD_VOCAB_SIZE + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        qd_barrier(enc);

        // 3c. Two-stage GPU argmax directly into out_argmax_addr!
        uint32_t vocab_sz = QD_VOCAB_SIZE;
        uint64_t v_addr = qd_push_uniform(u_ptr, u_gpu, u_cur, &vocab_sz, sizeof(vocab_sz));
        [enc setComputePipelineState:h.psoArgmaxStage1];
        [h.argTable setAddress:h.logitsBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.argmaxPvBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:h.argmaxPiBuf.gpuAddress atIndex:2];
        [h.argTable setAddress:v_addr atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qd_barrier(enc);

        [enc setComputePipelineState:h.psoArgmax];
        [h.argTable setAddress:h.argmaxPvBuf.gpuAddress atIndex:0];
        [h.argTable setAddress:h.argmaxPiBuf.gpuAddress atIndex:1];
        [h.argTable setAddress:out_argmax_addr atIndex:2];
        [enc setArgumentTable:h.argTable];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        qd_barrier(enc);
    }
}

StudioQwen3DraftEngine *studio_qwen3_draft_create_and_gpu_pack(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const QdModelAddrs *addrs,
    const Q3ShardSlice *shards,
    uint32_t num_shards,
    const Q3PackOp *ops,
    uint32_t num_ops,
    uint32_t max_seq_len,
    float rms_eps,
    float rope_theta,
    char *err_buf,
    size_t err_buf_len)
{
    if (!arena || !addrs || !shards || num_shards == 0u || num_shards > 8u || !ops || num_ops == 0u || max_seq_len == 0u) {
        qd_set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_draft_create_and_gpu_pack");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> device = studio_weight_arena_mtl_device(arena);
        id<MTLBuffer> arena_buf = studio_weight_arena_mtl_buffer(arena);
        if (!device || !arena_buf) {
            qd_set_err(err_buf, err_buf_len, @"Invalid weight arena for draft engine");
            return NULL;
        }
        if (![device supportsFamily:MTLGPUFamilyApple9] || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            qd_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' requires Metal 4+ and Apple GPU Family 9+ for draft engine", device.name]);
            return NULL;
        }

        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        if (!queue || !allocator || !cb) {
            qd_set_err(err_buf, err_buf_len, @"Failed to create Metal 4 queue/allocator/cb for draft engine");
            return NULL;
        }

        NSError *err = nil;
        MTL4ArgumentTableDescriptor *at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
        at_desc.maxBufferBindCount = 16;
        at_desc.initializeBindings = YES;
        id<MTL4ArgumentTable> arg_table = [device newArgumentTableWithDescriptor:at_desc error:&err];
        if (!arg_table) {
            qd_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Draft ArgumentTable failed: %@", err.localizedDescription]);
            return NULL;
        }

        id<MTLSharedEvent> shared_event = [device newSharedEvent];
        dispatch_data_t lib_data = dispatch_data_create(
            metallib_bytes, metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:lib_data error:&err];
        if (!lib) {
            qd_set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Draft newLibraryWithData failed: %@", err.localizedDescription]);
            return NULL;
        }

        // Build all 14 PSOs (10 draft inference + 4 GPU pack) in parallel!
        static NSString * const kNames[14] = {
            @"qd_embed_q4",
            @"qd_fused_rms_qkv_q4",
            @"qd_qk_norm_rope_kv_append",
            @"qd_gqa_decode_splitkv",
            @"qd_gqa_decode_splitkv_reduce",
            @"qd_gemv_q4",
            @"qd_fused_rms_gate_up_swiglu_q4",
            @"q3_rmsnorm_f32_bf16",
            @"q3_argmax_stage1",
            @"q3_argmax_f32",
            @"q3_pack_copy_bytes",
            @"q3_pack_interleave_sb2",
            @"q3_pack_interleave_rows",
            @"q3_pack_interleave_rows_sb2",
        };
        void *raw_psos[14] = { NULL };
        void *raw_errs[14] = { NULL };
        void **p_psos = raw_psos;
        void **p_errs = raw_errs;
        dispatch_apply(14, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                id<MTLFunction> fn = [lib newFunctionWithName:kNames[i]];
                if (!fn) {
                    p_errs[i] = (void *)CFBridgingRetain([NSString stringWithFormat:@"Missing draft kernel '%@'", kNames[i]]);
                    return;
                }
                NSError *perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    p_errs[i] = (void *)CFBridgingRetain([NSString stringWithFormat:@"Draft PSO '%@' failed: %@", kNames[i], perr.localizedDescription]);
                    return;
                }
                p_psos[i] = (void *)CFBridgingRetain(pso);
            }
        });
        id<MTLComputePipelineState> psos[14];
        NSString *first_err = nil;
        for (size_t i = 0; i < 14; ++i) {
            psos[i] = raw_psos[i] ? (__bridge_transfer id<MTLComputePipelineState>)raw_psos[i] : nil;
            if (raw_errs[i]) {
                NSString *em = (__bridge_transfer NSString *)raw_errs[i];
                if (!first_err) first_err = em;
            }
        }
        if (first_err) {
            qd_set_err(err_buf, err_buf_len, first_err);
            return NULL;
        }

        // Zero-copy GPU weight pack (~340 MiB -> <10 ms!)
        id<MTLBuffer> shard_bufs[8] = { nil };
        for (uint32_t i = 0; i < num_shards; ++i) {
            size_t alen = (shards[i].len + 16383u) & ~(size_t)16383u;
            shard_bufs[i] = [device newBufferWithBytesNoCopy:(void *)shards[i].ptr
                                                      length:alen
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
            if (!shard_bufs[i]) {
                qd_set_err(err_buf, err_buf_len, @"Draft newBufferWithBytesNoCopy failed");
                return NULL;
            }
        }
        size_t u_bytes = (((size_t)num_ops * 64u) + 4095u) & ~(size_t)4095u;
        id<MTLBuffer> pack_u_buf = [device newBufferWithLength:u_bytes options:MTLResourceStorageModeShared];
        MTLResidencySetDescriptor *prs_desc = [[MTLResidencySetDescriptor alloc] init];
        prs_desc.initialCapacity = num_shards + 2u;
        id<MTLResidencySet> pack_rs = [device newResidencySetWithDescriptor:prs_desc error:&err];
        id<MTLAllocation> pack_allocs[10];
        uint32_t pa_cnt = 0u;
        pack_allocs[pa_cnt++] = arena_buf;
        pack_allocs[pa_cnt++] = pack_u_buf;
        for (uint32_t i = 0; i < num_shards; ++i) pack_allocs[pa_cnt++] = shard_bufs[i];
        [pack_rs addAllocations:pack_allocs count:pa_cnt];
        [pack_rs commit];
        [pack_rs requestResidency];
        [queue addResidencySet:pack_rs];

        uint8_t *pu_ptr = (uint8_t *)pack_u_buf.contents;
        uint64_t pu_gpu = pack_u_buf.gpuAddress;
        size_t pu_cur = 0;
        uint64_t dst_gpu = arena_buf.gpuAddress;

        [allocator reset];
        [cb beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> penc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < num_ops; ++i) {
            const Q3PackOp *op = &ops[i];
            if (op->kind == Q3_PACK_COPY) {
                QdPackCopyParams cp = { op->src_off0, op->dst_off, op->len_or_count, (uint64_t)shards[op->shard0].len };
                uint64_t p_addr = qd_push_uniform(pu_ptr, pu_gpu, &pu_cur, &cp, sizeof(cp));
                [penc setComputePipelineState:psos[10]];
                [arg_table setAddress:shard_bufs[op->shard0].gpuAddress atIndex:0];
                [arg_table setAddress:dst_gpu atIndex:1];
                [arg_table setAddress:p_addr atIndex:2];
                [penc setArgumentTable:arg_table];
                NSUInteger tgs = (NSUInteger)((((op->len_or_count + 15u) >> 4) + 255u) >> 8);
                if (tgs == 0) tgs = 1;
                [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (op->kind == Q3_PACK_INTERLEAVE_SB2) {
                QdPackSb2Params sp = { op->src_off0, op->src_off1, op->dst_off >> 2, op->len_or_count };
                uint64_t p_addr = qd_push_uniform(pu_ptr, pu_gpu, &pu_cur, &sp, sizeof(sp));
                [penc setComputePipelineState:psos[11]];
                [arg_table setAddress:shard_bufs[op->shard0].gpuAddress atIndex:0];
                [arg_table setAddress:shard_bufs[op->shard1].gpuAddress atIndex:1];
                [arg_table setAddress:dst_gpu atIndex:2];
                [arg_table setAddress:p_addr atIndex:3];
                [penc setArgumentTable:arg_table];
                NSUInteger tgs = (NSUInteger)((((op->len_or_count + 3u) >> 2) + 255u) >> 8);
                if (tgs == 0) tgs = 1;
                [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS) {
                QdPackRowsParams rp = { op->src_off0, op->src_off1, op->dst_off, (uint64_t)shards[op->shard0].len, (uint64_t)shards[op->shard1].len, op->param0, op->param1 };
                uint64_t p_addr = qd_push_uniform(pu_ptr, pu_gpu, &pu_cur, &rp, sizeof(rp));
                [penc setComputePipelineState:psos[12]];
                [arg_table setAddress:shard_bufs[op->shard0].gpuAddress atIndex:0];
                [arg_table setAddress:shard_bufs[op->shard1].gpuAddress atIndex:1];
                [arg_table setAddress:dst_gpu atIndex:2];
                [arg_table setAddress:p_addr atIndex:3];
                [penc setArgumentTable:arg_table];
                NSUInteger gx = (op->param0 < 4096u) ? op->param0 : 4096u;
                NSUInteger gy = (op->param0 + 4095u) / 4096u;
                [penc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (op->kind == Q3_PACK_INTERLEAVE_ROWS_SB2) {
                QdPackRowsSb2Params rsp = { op->src_off0, op->src_off1, op->src_off2, op->src_off3, op->dst_off >> 2, op->param0, op->param1 };
                uint64_t p_addr = qd_push_uniform(pu_ptr, pu_gpu, &pu_cur, &rsp, sizeof(rsp));
                [penc setComputePipelineState:psos[13]];
                [arg_table setAddress:shard_bufs[op->shard0].gpuAddress atIndex:0];
                [arg_table setAddress:shard_bufs[op->shard1].gpuAddress atIndex:1];
                [arg_table setAddress:shard_bufs[op->shard2].gpuAddress atIndex:2];
                [arg_table setAddress:shard_bufs[op->shard3].gpuAddress atIndex:3];
                [arg_table setAddress:dst_gpu atIndex:4];
                [arg_table setAddress:p_addr atIndex:5];
                [penc setArgumentTable:arg_table];
                uint64_t total = (uint64_t)op->param0 * (uint64_t)op->param1;
                NSUInteger tgs = (NSUInteger)((total + 255u) >> 8);
                if (tgs == 0) tgs = 1;
                [penc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [penc endEncoding];
        [cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { cb };
        [queue commit:cbs count:1];
        [queue signalEvent:shared_event value:1];

        // Strict 16-bit BF16 KV cache for draft model: [28, 8, max_seq_len, 128] * 2 bytes each
        size_t kv_bytes = (size_t)QD_NUM_LAYERS * 8u * (size_t)max_seq_len * 128u * sizeof(uint16_t);
        id<MTLBuffer> k_cache = [device newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v_cache = [device newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        if (!k_cache || !v_cache) {
            [shared_event waitUntilSignaledValue:1 timeoutMS:30000];
            [queue removeResidencySet:pack_rs];
            [pack_rs endResidency];
            qd_set_err(err_buf, err_buf_len, @"Failed to allocate draft BF16 KV cache");
            return NULL;
        }

        id<MTLBuffer> h_buf = [device newBufferWithLength:QD_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> hn_buf = [device newBufferWithLength:QD_HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> qkv_buf = [device newBufferWithLength:4096u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> attn_buf = [device newBufferWithLength:2048u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> mlp_buf = [device newBufferWithLength:QD_INTER_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> logits_buf = [device newBufferWithLength:QD_VOCAB_SIZE * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sm_buf = [device newBufferWithLength:16u * QD_MAX_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sl_buf = [device newBufferWithLength:16u * QD_MAX_SPLITS * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> so_buf = [device newBufferWithLength:16u * QD_MAX_SPLITS * 128u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> apv_buf = [device newBufferWithLength:32u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> api_buf = [device newBufferWithLength:32u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dout_buf = [device newBufferWithLength:QD_MAX_DRAFT_K * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> inv_f_buf = [device newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
        {
            float *inv_f = (float *)inv_f_buf.contents;
            float log2_theta = log2f(rope_theta);
            for (uint32_t i = 0; i < 64u; ++i) {
                inv_f[i] = exp2f((-2.0f * (float)i * (1.0f / 128.0f)) * log2_theta);
            }
        }
        id<MTLBuffer> u_buf = [device newBufferWithLength:2u * 1024u * 1024u options:MTLResourceStorageModeShared];

        BOOL ok = [shared_event waitUntilSignaledValue:1 timeoutMS:30000];
        [queue removeResidencySet:pack_rs];
        [pack_rs endResidency];
        pack_rs = nil;
        pack_u_buf = nil;
        for (uint32_t i = 0; i < num_shards; ++i) shard_bufs[i] = nil;
        if (!ok) {
            qd_set_err(err_buf, err_buf_len, @"Timed out waiting for draft GPU weight pack");
            return NULL;
        }

        MTLResidencySetDescriptor *rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 20;
        rs_desc.label = @"studio.qwen3.draft_residency";
        id<MTLResidencySet> residency_set = [device newResidencySetWithDescriptor:rs_desc error:&err];
        id<MTLAllocation> all_allocs[17] = {
            arena_buf, k_cache, v_cache, h_buf, hn_buf, qkv_buf, attn_buf, mlp_buf,
            logits_buf, sm_buf, sl_buf, so_buf, apv_buf, api_buf, dout_buf, inv_f_buf, u_buf
        };
        [residency_set addAllocations:all_allocs count:17];
        [residency_set commit];
        [residency_set requestResidency];
        [queue addResidencySet:residency_set];

        StudioQwen3DraftHolder *h = [[StudioQwen3DraftHolder alloc] init];
        h.device = device;
        h.queue = queue;
        h.allocator = allocator;
        h.commandBuffer = cb;
        h.argTable = arg_table;
        h.residencySet = residency_set;
        h.sharedEvent = shared_event;
        h.nextEventValue = 1;
        h.weightArenaBuf = arena_buf;
        h.kCacheBuf = k_cache;
        h.vCacheBuf = v_cache;
        h.hBuf = h_buf;
        h.hNormBuf = hn_buf;
        h.qkvBuf = qkv_buf;
        h.attnOutBuf = attn_buf;
        h.mlpActBuf = mlp_buf;
        h.logitsBuf = logits_buf;
        h.splitMBuf = sm_buf;
        h.splitLBuf = sl_buf;
        h.splitOBuf = so_buf;
        h.argmaxPvBuf = apv_buf;
        h.argmaxPiBuf = api_buf;
        h.draftOutBuf = dout_buf;
        h.ropeInvFreqBuf = inv_f_buf;
        h.uniformBuf = u_buf;
        h.library = lib;
        h.psoEmbed = psos[0];
        h.psoFusedRmsQkv = psos[1];
        h.psoQkRopeKv = psos[2];
        h.psoGqaSplitKv = psos[3];
        h.psoGqaSplitKvReduce = psos[4];
        h.psoGemvQ4 = psos[5];
        h.psoFusedRmsGateUp = psos[6];
        h.psoRmsNorm = psos[7];
        h.psoArgmaxStage1 = psos[8];
        h.psoArgmax = psos[9];
        h.addrs = *addrs;
        h.maxSeqLen = max_seq_len;
        h.rmsEps = rms_eps;
        h.ropeTheta = rope_theta;

        return (StudioQwen3DraftEngine *)CFBridgingRetain(h);
    }
}

void studio_qwen3_draft_destroy(StudioQwen3DraftEngine *engine) {
    if (!engine) return;
    @autoreleasepool {
        StudioQwen3DraftHolder *h = (StudioQwen3DraftHolder *)CFBridgingRelease(engine);
        [h.residencySet endResidency];
        h = nil;
    }
}

int studio_qwen3_draft_prefill(
    StudioQwen3DraftEngine *engine,
    const uint32_t *tokens,
    uint32_t count,
    uint32_t start_pos,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !tokens) return -1;
    if (count == 0u) return 0;
    @autoreleasepool {
        StudioQwen3DraftHolder *h = (__bridge StudioQwen3DraftHolder *)engine;
        if (start_pos + count > h.maxSeqLen) {
            qd_set_err(err_buf, err_buf_len, @"Draft prefill exceeds draft max_seq_len");
            return -1;
        }
        uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
        uint64_t u_gpu = h.uniformBuf.gpuAddress;

        uint32_t done = 0u;
        while (done < count) {
            uint32_t chunk = count - done;
            if (chunk > QD_PREFILL_CB_TOKENS) chunk = QD_PREFILL_CB_TOKENS;
            size_t u_cur = 0;
            [h.allocator reset];
            [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
            id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
            for (uint32_t i = 0u; i < chunk; ++i) {
                encode_draft_token_step(
                    h, enc, u_ptr, u_gpu, &u_cur,
                    tokens[done + i], 0, start_pos + done + i,
                    false, 0);
            }
            [enc endEncoding];
            [h.commandBuffer endCommandBuffer];
            id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };
            h.nextEventValue += 1;
            uint64_t ev = h.nextEventValue;
            [h.queue commit:cbs count:1];
            [h.queue signalEvent:h.sharedEvent value:ev];
            if (![h.sharedEvent waitUntilSignaledValue:ev timeoutMS:30000]) {
                qd_set_err(err_buf, err_buf_len, @"Draft prefill timed out");
                return -1;
            }
            done += chunk;
        }
        return 0;
    }
}

int studio_qwen3_draft_generate_k(
    StudioQwen3DraftEngine *engine,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t k,
    uint32_t *out_draft_tokens,
    char *err_buf,
    size_t err_buf_len)
{
    if (!engine || !out_draft_tokens || k == 0u || k > QD_MAX_DRAFT_K) {
        qd_set_err(err_buf, err_buf_len, @"Invalid arguments to studio_qwen3_draft_generate_k");
        return -1;
    }
    @autoreleasepool {
        StudioQwen3DraftHolder *h = (__bridge StudioQwen3DraftHolder *)engine;
        if (start_pos + k > h.maxSeqLen) {
            qd_set_err(err_buf, err_buf_len, @"Draft generate_k exceeds draft max_seq_len");
            return -1;
        }
        uint8_t *u_ptr = (uint8_t *)h.uniformBuf.contents;
        uint64_t u_gpu = h.uniformBuf.gpuAddress;
        size_t u_cur = 0;

        // Encode all K GPU-chained draft tokens into ONE Metal 4 command buffer (zero CPU-GPU bubble!).
        [h.allocator reset];
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        uint64_t out_base = h.draftOutBuf.gpuAddress;
        for (uint32_t s = 0u; s < k; ++s) {
            uint64_t gpu_tok_in = (s == 0u) ? 0ull : (out_base + (uint64_t)(s - 1u) * sizeof(uint32_t));
            uint64_t gpu_tok_out = out_base + (uint64_t)s * sizeof(uint32_t);
            encode_draft_token_step(
                h, enc, u_ptr, u_gpu, &u_cur,
                (s == 0u) ? first_token : 0u,
                gpu_tok_in,
                start_pos + s,
                true,
                gpu_tok_out);
        }
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };
        h.nextEventValue += 1;
        uint64_t ev = h.nextEventValue;
        [h.queue commit:cbs count:1];
        [h.queue signalEvent:h.sharedEvent value:ev];
        if (![h.sharedEvent waitUntilSignaledValue:ev timeoutMS:30000]) {
            qd_set_err(err_buf, err_buf_len, @"Draft generate_k timed out");
            return -1;
        }
        memcpy(out_draft_tokens, h.draftOutBuf.contents, (size_t)k * sizeof(uint32_t));
        return 0;
    }
}
