#ifndef STUDIO_METAL4_BRIDGE_H
#define STUDIO_METAL4_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StudioMetal4Context StudioMetal4Context;

typedef struct {
    char device_name[128];
    char architecture_name[64];
    uint64_t recommended_max_working_set_bytes;
    uint64_t max_buffer_length_bytes;
    uint64_t current_allocated_bytes;
    uint32_t has_unified_memory;
    uint32_t supports_metal4;
    uint32_t supports_apple_gpu_family9;
} StudioDeviceInfo;

typedef struct {
    double gpu_feedback_ms;
    double host_wall_ms;
    uint64_t counter_start_ticks;
    uint64_t counter_end_ticks;
    uint64_t counter_delta_ticks;
    double max_abs_error;
    uint32_t passed;
} StudioKernelTiming;

typedef struct {
    size_t buffer_bytes;
    uint32_t iters;
    double gpu_feedback_ms;
    double host_wall_ms;
    uint64_t counter_delta_ticks;
    double bandwidth_gbps;
} StudioBandwidthResult;

typedef struct {
    uint32_t out_rows;
    uint32_t in_cols;
    double max_abs_error;
    double gpu_feedback_ms;
    double host_wall_ms;
    uint64_t counter_delta_ticks;
    double effective_gbps;
    uint32_t passed;
} StudioDequant4Result;

StudioMetal4Context *studio_metal4_create(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    char *err_buf,
    size_t err_buf_len);

void studio_metal4_destroy(StudioMetal4Context *ctx);

int studio_metal4_device_info(
    const StudioMetal4Context *ctx,
    StudioDeviceInfo *out_info);

int studio_metal_probe_host_device(StudioDeviceInfo *out_info);

int studio_metal4_probe_vec_add(
    StudioMetal4Context *ctx,
    uint32_t count,
    StudioKernelTiming *out_timing,
    char *err_buf,
    size_t err_buf_len);

int studio_metal4_probe_bandwidth(
    StudioMetal4Context *ctx,
    size_t bytes,
    uint32_t iters,
    StudioBandwidthResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_metal4_probe_dequant4_gemv(
    StudioMetal4Context *ctx,
    uint32_t out_rows,
    uint32_t in_cols,
    StudioDequant4Result *out_res,
    char *err_buf,
    size_t err_buf_len);

#ifdef __cplusplus
}
#endif

#endif // STUDIO_METAL4_BRIDGE_H
