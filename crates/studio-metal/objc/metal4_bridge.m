#import "metal4_bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <time.h>

static void set_err(char *err_buf, size_t err_buf_len, NSString *msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    const char *utf8 = msg ? [msg UTF8String] : "unknown Metal 4 error";
    snprintf(err_buf, err_buf_len, "%s", utf8 ? utf8 : "unknown Metal 4 error");
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

typedef struct {
    uint32_t num_vec4;
    uint32_t iters_per_thread;
} BandwidthParams;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
} Dequant4DotParams;

@interface StudioMetal4Holder : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer;
@property (nonatomic, strong) id<MTL4ArgumentTable> argTable;
@property (nonatomic, strong) id<MTL4CounterHeap> counterHeap;
@property (nonatomic, strong) id<MTLResidencySet> residencySet;
@property (nonatomic, strong) id<MTLSharedEvent> sharedEvent;
@property (nonatomic, assign) uint64_t nextEventValue;

@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) id<MTLComputePipelineState> psoVecAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> psoBwRead;
@property (nonatomic, strong) id<MTLComputePipelineState> psoDequant4Gemv;
@end

@implementation StudioMetal4Holder
@end

static inline StudioMetal4Holder *as_holder(const StudioMetal4Context *ctx) {
    return (__bridge StudioMetal4Holder *)ctx;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> device,
    id<MTLLibrary> library,
    NSString *name,
    char *err_buf,
    size_t err_buf_len)
{
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Metal function '%@' not found in metallib", name]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Failed to create PSO '%@': %@", name, err.localizedDescription]);
        return nil;
    }
    return pso;
}

static void register_temp_buffers(
    StudioMetal4Holder *h,
    id<MTLBuffer> const *bufs,
    NSUInteger count)
{
    [h.residencySet removeAllAllocations];
    for (NSUInteger i = 0; i < count; ++i) {
        [h.residencySet addAllocation:bufs[i]];
    }
    [h.residencySet commit];
}

static int commit_and_wait(
    StudioMetal4Holder *h,
    double *out_gpu_ms,
    uint64_t *out_ts_start,
    uint64_t *out_ts_end,
    char *err_buf,
    size_t err_buf_len)
{
    __block double gpu_ms = 0.0;
    __block NSError *feedback_err = nil;
    dispatch_semaphore_t fb_sem = dispatch_semaphore_create(0);

    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error) {
            feedback_err = feedback.error;
        }
        if (feedback.GPUEndTime >= feedback.GPUStartTime) {
            gpu_ms = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
        }
        dispatch_semaphore_signal(fb_sem);
    }];

    id<MTL4CommandBuffer> cbs[1] = { h.commandBuffer };
    [h.queue commit:cbs count:1 options:opts];

    h.nextEventValue += 1;
    uint64_t target_val = h.nextEventValue;
    [h.queue signalEvent:h.sharedEvent value:target_val];

    BOOL ok = [h.sharedEvent waitUntilSignaledValue:target_val timeoutMS:30000];
    if (!ok) {
        set_err(err_buf, err_buf_len, @"Timed out waiting on MTLSharedEvent after Metal 4 commit");
        return -1;
    }

    dispatch_semaphore_wait(fb_sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC)));
    if (feedback_err) {
        set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Metal 4 commit error: %@", feedback_err.localizedDescription]);
        return -1;
    }

    if (out_gpu_ms) {
        *out_gpu_ms = gpu_ms;
    }

    NSData *ts_data = [h.counterHeap resolveCounterRange:NSMakeRange(0, 2)];
    if (ts_data && ts_data.length >= 2 * sizeof(MTL4TimestampHeapEntry)) {
        const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)ts_data.bytes;
        if (out_ts_start) *out_ts_start = entries[0].timestamp;
        if (out_ts_end) *out_ts_end = entries[1].timestamp;
    } else {
        if (out_ts_start) *out_ts_start = 0;
        if (out_ts_end) *out_ts_end = 0;
    }
    return 0;
}

StudioMetal4Context *studio_metal4_create(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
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
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' does not support Apple GPU Family 9+ (Apple M3/M4+ required for native bfloat16 simdgroup_matrix kernels)", device.name]);
            return NULL;
        }
        if (![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"Device '%@' does not support Metal 4 (requires macOS 26+ with Metal 4 API)", device.name]);
            return NULL;
        }

        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        if (!queue) {
            set_err(err_buf, err_buf_len, @"Device does not support Metal 4 (newMTL4CommandQueue returned nil)");
            return NULL;
        }

        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        if (!allocator || !cb) {
            set_err(err_buf, err_buf_len, @"Failed to create MTL4CommandAllocator or MTL4CommandBuffer");
            return NULL;
        }

        NSError *err = nil;
        MTL4ArgumentTableDescriptor *at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
        at_desc.maxBufferBindCount = 16;
        at_desc.maxTextureBindCount = 0;
        at_desc.maxSamplerStateBindCount = 0;
        at_desc.initializeBindings = YES;
        at_desc.label = @"studio.metal4.arg_table";
        id<MTL4ArgumentTable> arg_table = [device newArgumentTableWithDescriptor:at_desc error:&err];
        if (!arg_table) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newArgumentTableWithDescriptor failed: %@", err.localizedDescription]);
            return NULL;
        }

        MTL4CounterHeapDescriptor *ch_desc = [[MTL4CounterHeapDescriptor alloc] init];
        ch_desc.type = MTL4CounterHeapTypeTimestamp;
        ch_desc.count = 64;
        id<MTL4CounterHeap> counter_heap = [device newCounterHeapWithDescriptor:ch_desc error:&err];
        if (!counter_heap) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newCounterHeapWithDescriptor failed: %@", err.localizedDescription]);
            return NULL;
        }

        MTLResidencySetDescriptor *rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 64;
        rs_desc.label = @"studio.metal4.residency";
        id<MTLResidencySet> residency_set = [device newResidencySetWithDescriptor:rs_desc error:&err];
        if (!residency_set) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newResidencySetWithDescriptor failed: %@", err.localizedDescription]);
            return NULL;
        }
        [residency_set commit];
        [residency_set requestResidency];
        [queue addResidencySet:residency_set];

        id<MTLSharedEvent> shared_event = [device newSharedEvent];
        if (!shared_event) {
            set_err(err_buf, err_buf_len, @"Failed to create MTLSharedEvent");
            return NULL;
        }

        dispatch_data_t lib_data = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> library = [device newLibraryWithData:lib_data error:&err];
        if (!library) {
            set_err(err_buf, err_buf_len, [NSString stringWithFormat:@"newLibraryWithData failed: %@", err.localizedDescription]);
            return NULL;
        }

        id<MTLComputePipelineState> pso_vec_add = make_pso(device, library, @"vec_add_f32", err_buf, err_buf_len);
        id<MTLComputePipelineState> pso_bw_read = make_pso(device, library, @"bw_read_f32x4", err_buf, err_buf_len);
        id<MTLComputePipelineState> pso_dequant4 = make_pso(device, library, @"dequant_affine4_gemv_bf16", err_buf, err_buf_len);
        if (!pso_vec_add || !pso_bw_read || !pso_dequant4) {
            return NULL;
        }

        StudioMetal4Holder *holder = [[StudioMetal4Holder alloc] init];
        holder.device = device;
        holder.queue = queue;
        holder.allocator = allocator;
        holder.commandBuffer = cb;
        holder.argTable = arg_table;
        holder.counterHeap = counter_heap;
        holder.residencySet = residency_set;
        holder.sharedEvent = shared_event;
        holder.nextEventValue = 0;
        holder.library = library;
        holder.psoVecAdd = pso_vec_add;
        holder.psoBwRead = pso_bw_read;
        holder.psoDequant4Gemv = pso_dequant4;

        return (StudioMetal4Context *)CFBridgingRetain(holder);
    }
}

void studio_metal4_destroy(StudioMetal4Context *ctx) {
    if (!ctx) {
        return;
    }
    @autoreleasepool {
        StudioMetal4Holder *h = (StudioMetal4Holder *)CFBridgingRelease(ctx);
        [h.residencySet endResidency];
        h = nil;
    }
}

int studio_metal4_device_info(
    const StudioMetal4Context *ctx,
    StudioDeviceInfo *out_info)
{
    if (!ctx || !out_info) {
        return -1;
    }
    @autoreleasepool {
        StudioMetal4Holder *h = as_holder(ctx);
        memset(out_info, 0, sizeof(*out_info));
        snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", [h.device.name UTF8String]);
        NSString *arch = h.device.architecture ? h.device.architecture.name : @"unknown";
        snprintf(out_info->architecture_name, sizeof(out_info->architecture_name), "%s", [arch UTF8String]);
        out_info->recommended_max_working_set_bytes = h.device.recommendedMaxWorkingSetSize;
        out_info->max_buffer_length_bytes = h.device.maxBufferLength;
        out_info->current_allocated_bytes = h.device.currentAllocatedSize;
        out_info->has_unified_memory = h.device.hasUnifiedMemory ? 1u : 0u;
        out_info->supports_metal4 = (h.queue != nil) ? 1u : 0u;
        out_info->supports_apple_gpu_family9 = [h.device supportsFamily:MTLGPUFamilyApple9] ? 1u : 0u;
        return 0;
    }
}

int studio_metal_probe_host_device(StudioDeviceInfo *out_info)
{
    if (!out_info) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return -1;
        }
        memset(out_info, 0, sizeof(*out_info));
        snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", [device.name UTF8String]);
        NSString *arch = device.architecture ? device.architecture.name : @"unknown";
        snprintf(out_info->architecture_name, sizeof(out_info->architecture_name), "%s", [arch UTF8String]);
        out_info->recommended_max_working_set_bytes = device.recommendedMaxWorkingSetSize;
        out_info->max_buffer_length_bytes = device.maxBufferLength;
        out_info->current_allocated_bytes = device.currentAllocatedSize;
        out_info->has_unified_memory = device.hasUnifiedMemory ? 1u : 0u;
        out_info->supports_metal4 = [device respondsToSelector:@selector(newMTL4CommandQueue)] ? 1u : 0u;
        out_info->supports_apple_gpu_family9 = [device supportsFamily:MTLGPUFamilyApple9] ? 1u : 0u;
        return 0;
    }
}

int studio_metal4_probe_vec_add(
    StudioMetal4Context *ctx,
    uint32_t count,
    StudioKernelTiming *out_timing,
    char *err_buf,
    size_t err_buf_len)
{
    if (!ctx || !out_timing || count == 0) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_metal4_probe_vec_add");
        return -1;
    }
    @autoreleasepool {
        StudioMetal4Holder *h = as_holder(ctx);
        size_t bytes = (size_t)count * sizeof(float);
        id<MTLBuffer> buf_a = [h.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [h.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [h.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cnt = [h.device newBufferWithBytes:&count length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!buf_a || !buf_b || !buf_out || !buf_cnt) {
            set_err(err_buf, err_buf_len, @"Failed to allocate Metal buffers for vec_add");
            return -1;
        }

        float *a = (float *)buf_a.contents;
        float *b = (float *)buf_b.contents;
        for (uint32_t i = 0; i < count; ++i) {
            a[i] = (float)(i % 1024) * 0.25f + 1.0f;
            b[i] = (float)((i * 7u) % 512) * -0.125f + 0.5f;
        }

        id<MTLBuffer> bufs[4] = { buf_a, buf_b, buf_out, buf_cnt };
        register_temp_buffers(h, bufs, 4);

        [h.allocator reset];
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, 2)];

        double t0 = now_ms();
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoVecAdd];
        [h.argTable setAddress:buf_a.gpuAddress atIndex:0];
        [h.argTable setAddress:buf_b.gpuAddress atIndex:1];
        [h.argTable setAddress:buf_out.gpuAddress atIndex:2];
        [h.argTable setAddress:buf_cnt.gpuAddress atIndex:3];
        [enc setArgumentTable:h.argTable];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:0];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:1];
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];

        double gpu_ms = 0.0;
        uint64_t ts0 = 0, ts1 = 0;
        int rc = commit_and_wait(h, &gpu_ms, &ts0, &ts1, err_buf, err_buf_len);
        double t1 = now_ms();
        [h.residencySet removeAllAllocations];
        [h.residencySet commit];
        if (rc != 0) {
            return rc;
        }

        const float *out = (const float *)buf_out.contents;
        double max_err = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            double expected = (double)a[i] + (double)b[i];
            double err = fabs((double)out[i] - expected);
            if (err > max_err) max_err = err;
        }

        out_timing->gpu_feedback_ms = gpu_ms;
        out_timing->host_wall_ms = t1 - t0;
        out_timing->counter_start_ticks = ts0;
        out_timing->counter_end_ticks = ts1;
        out_timing->counter_delta_ticks = (ts1 >= ts0) ? (ts1 - ts0) : 0;
        out_timing->max_abs_error = max_err;
        out_timing->passed = (max_err < 1e-5) ? 1u : 0u;
        return 0;
    }
}

int studio_metal4_probe_bandwidth(
    StudioMetal4Context *ctx,
    size_t bytes,
    uint32_t iters,
    StudioBandwidthResult *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    if (!ctx || !out_res || bytes < 1024 || iters == 0) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_metal4_probe_bandwidth");
        return -1;
    }
    @autoreleasepool {
        StudioMetal4Holder *h = as_holder(ctx);
        size_t aligned_bytes = (bytes / 16) * 16;
        uint32_t num_vec4 = (uint32_t)(aligned_bytes / 16);

        // Tune grid for M4 Max (40 GPU cores * high occupancy): 1024 threadgroups x 256 threads
        const uint32_t tg_size = 256;
        const uint32_t num_tgs = 1024;
        const uint32_t grid_threads = tg_size * num_tgs;
        uint32_t iters_per_thread = (num_vec4 + (grid_threads * 2 - 1)) / (grid_threads * 2);
        if (iters_per_thread == 0) iters_per_thread = 1;

        id<MTLBuffer> buf_src = [h.device newBufferWithLength:aligned_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [h.device newBufferWithLength:(size_t)num_tgs * 16 options:MTLResourceStorageModeShared];
        BandwidthParams params = { .num_vec4 = num_vec4, .iters_per_thread = iters_per_thread };
        id<MTLBuffer> buf_params = [h.device newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];
        if (!buf_src || !buf_out || !buf_params) {
            set_err(err_buf, err_buf_len, @"Failed to allocate buffers for bandwidth probe");
            return -1;
        }

        // Touch pages on CPU so pages are faulted in before timing GPU memory bandwidth.
        memset(buf_src.contents, 0x3F, aligned_bytes);

        id<MTLBuffer> bufs[3] = { buf_src, buf_out, buf_params };
        register_temp_buffers(h, bufs, 3);

        // Warmup 1 pass + timed `iters` passes inside a single Metal 4 command buffer
        [h.allocator reset];
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, 2)];

        double t0 = now_ms();
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoBwRead];
        [h.argTable setAddress:buf_src.gpuAddress atIndex:0];
        [h.argTable setAddress:buf_out.gpuAddress atIndex:1];
        [h.argTable setAddress:buf_params.gpuAddress atIndex:2];
        [enc setArgumentTable:h.argTable];

        // Warmup dispatch
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:0];
        for (uint32_t it = 0; it < iters; ++it) {
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
            if (it + 1 < iters) {
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionNone];
            }
        }
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:1];
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];

        double gpu_ms = 0.0;
        uint64_t ts0 = 0, ts1 = 0;
        int rc = commit_and_wait(h, &gpu_ms, &ts0, &ts1, err_buf, err_buf_len);
        double t1 = now_ms();
        [h.residencySet removeAllAllocations];
        [h.residencySet commit];
        if (rc != 0) {
            return rc;
        }

        // Note: gpu_feedback_ms includes the 1 warmup dispatch + `iters` timed dispatches,
        // so divide total bytes read across (iters + 1) by gpu_feedback_ms for conservative BW.
        double total_gb = ((double)aligned_bytes * (double)(iters + 1)) / 1e9;
        double secs = (gpu_ms > 1e-6) ? (gpu_ms / 1000.0) : ((t1 - t0) / 1000.0);

        out_res->buffer_bytes = aligned_bytes;
        out_res->iters = iters;
        out_res->gpu_feedback_ms = gpu_ms;
        out_res->host_wall_ms = t1 - t0;
        out_res->counter_delta_ticks = (ts1 >= ts0) ? (ts1 - ts0) : 0;
        out_res->bandwidth_gbps = (secs > 0.0) ? (total_gb / secs) : 0.0;
        return 0;
    }
}

int studio_metal4_probe_dequant4_gemv(
    StudioMetal4Context *ctx,
    uint32_t out_rows,
    uint32_t in_cols,
    StudioDequant4Result *out_res,
    char *err_buf,
    size_t err_buf_len)
{
    if (!ctx || !out_res || out_rows == 0 || (in_cols % 64) != 0) {
        set_err(err_buf, err_buf_len, @"Invalid arguments to studio_metal4_probe_dequant4_gemv (in_cols must be multiple of 64)");
        return -1;
    }
    @autoreleasepool {
        StudioMetal4Holder *h = as_holder(ctx);
        uint32_t words_per_row = in_cols / 8;
        uint32_t groups_per_row = in_cols / 64;
        size_t w_bytes = (size_t)out_rows * words_per_row * sizeof(uint32_t);
        size_t sb_bytes = (size_t)out_rows * groups_per_row * sizeof(uint16_t);
        size_t x_bytes = (size_t)in_cols * sizeof(float);
        size_t y_bytes = (size_t)out_rows * sizeof(float);

        id<MTLBuffer> buf_w = [h.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_s = [h.device newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [h.device newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [h.device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [h.device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        Dequant4DotParams params = { .out_rows = out_rows, .in_cols = in_cols };
        id<MTLBuffer> buf_p = [h.device newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];
        if (!buf_w || !buf_s || !buf_b || !buf_x || !buf_y || !buf_p) {
            set_err(err_buf, err_buf_len, @"Failed to allocate buffers for dequant4 GEMV probe");
            return -1;
        }

        // Deterministic synthetic MLX 4-bit weights, BF16 scales/biases, and input vector x
        uint32_t *w = (uint32_t *)buf_w.contents;
        uint16_t *s = (uint16_t *)buf_s.contents;
        uint16_t *b = (uint16_t *)buf_b.contents;
        float *x = (float *)buf_x.contents;

        uint32_t rng = 0x13579BDFu;
        for (uint32_t c = 0; c < in_cols; ++c) {
            rng = rng * 1664525u + 1013904223u;
            x[c] = ((float)((int32_t)(rng >> 24) - 128)) * 0.01f;
        }
        for (size_t i = 0; i < (size_t)out_rows * words_per_row; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w[i] = rng;
        }
        for (size_t i = 0; i < (size_t)out_rows * groups_per_row; ++i) {
            rng = rng * 1664525u + 1013904223u;
            float sf = 0.005f + ((float)(rng & 0xFFu) / 255.0f) * 0.02f;
            float bf = -0.15f + ((float)((rng >> 8) & 0xFFu) / 255.0f) * 0.30f;
            s[i] = f32_to_bf16(sf);
            b[i] = f32_to_bf16(bf);
        }

        id<MTLBuffer> bufs[6] = { buf_w, buf_s, buf_b, buf_x, buf_y, buf_p };
        register_temp_buffers(h, bufs, 6);

        [h.allocator reset];
        [h.counterHeap invalidateCounterRange:NSMakeRange(0, 2)];

        double t0 = now_ms();
        [h.commandBuffer beginCommandBufferWithAllocator:h.allocator];
        id<MTL4ComputeCommandEncoder> enc = [h.commandBuffer computeCommandEncoder];
        [enc setComputePipelineState:h.psoDequant4Gemv];
        [h.argTable setAddress:buf_w.gpuAddress atIndex:0];
        [h.argTable setAddress:buf_s.gpuAddress atIndex:1];
        [h.argTable setAddress:buf_b.gpuAddress atIndex:2];
        [h.argTable setAddress:buf_x.gpuAddress atIndex:3];
        [h.argTable setAddress:buf_y.gpuAddress atIndex:4];
        [h.argTable setAddress:buf_p.gpuAddress atIndex:5];
        [enc setArgumentTable:h.argTable];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(out_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h.counterHeap atIndex:1];
        [enc endEncoding];
        [h.commandBuffer endCommandBuffer];

        double gpu_ms = 0.0;
        uint64_t ts0 = 0, ts1 = 0;
        int rc = commit_and_wait(h, &gpu_ms, &ts0, &ts1, err_buf, err_buf_len);
        double t1 = now_ms();
        [h.residencySet removeAllAllocations];
        [h.residencySet commit];
        if (rc != 0) {
            return rc;
        }

        // Reference CPU verification of affine 4-bit GEMV
        const float *y = (const float *)buf_y.contents;
        double max_err = 0.0;
        uint32_t check_rows = (out_rows < 64) ? out_rows : 64;
        for (uint32_t r = 0; r < check_rows; ++r) {
            double ref = 0.0;
            for (uint32_t wi = 0; wi < words_per_row; ++wi) {
                uint32_t grp = wi >> 3;
                float sf = bf16_to_f32(s[(size_t)r * groups_per_row + grp]);
                float bf = bf16_to_f32(b[(size_t)r * groups_per_row + grp]);
                uint32_t packed = w[(size_t)r * words_per_row + wi];
                for (uint32_t n = 0; n < 8; ++n) {
                    float q = (float)((packed >> (n * 4u)) & 0xFu);
                    float wf = q * sf + bf;
                    ref += (double)wf * (double)x[wi * 8u + n];
                }
            }
            double err = fabs((double)y[r] - ref);
            if (err > max_err) max_err = err;
        }

        double total_bytes = (double)(w_bytes + sb_bytes * 2 + x_bytes + y_bytes);
        double secs = (gpu_ms > 1e-6) ? (gpu_ms / 1000.0) : ((t1 - t0) / 1000.0);

        out_res->out_rows = out_rows;
        out_res->in_cols = in_cols;
        out_res->max_abs_error = max_err;
        out_res->gpu_feedback_ms = gpu_ms;
        out_res->host_wall_ms = t1 - t0;
        out_res->counter_delta_ticks = (ts1 >= ts0) ? (ts1 - ts0) : 0;
        out_res->effective_gbps = (secs > 0.0) ? ((total_bytes / 1e9) / secs) : 0.0;
        out_res->passed = (max_err < 1e-4) ? 1u : 0u;
        return 0;
    }
}
