#ifndef STUDIO_QWEN3_ENGINE_H
#define STUDIO_QWEN3_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q3_NUM_LAYERS 48
#define Q3_TRACE_SLOTS 8
#define Q3_HIDDEN_DIM 2048
#define Q3_VOCAB_SIZE 151936

typedef struct StudioQwen3Engine StudioQwen3Engine;
typedef struct StudioWeightArena StudioWeightArena;

typedef struct {
    uint64_t weight;
    uint64_t scales;
    uint64_t biases;
} Q3QuantTensorAddrs;

typedef struct {
    uint64_t input_layernorm;
    Q3QuantTensorAddrs q_proj;
    Q3QuantTensorAddrs k_proj;
    Q3QuantTensorAddrs v_proj;
    Q3QuantTensorAddrs o_proj;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t post_attention_layernorm;
    Q3QuantTensorAddrs router_gate; // 8-bit MLX affine
    Q3QuantTensorAddrs moe_gate_proj;
    Q3QuantTensorAddrs moe_up_proj;
    Q3QuantTensorAddrs moe_down_proj;
} Q3LayerAddrs;

typedef struct {
    Q3QuantTensorAddrs embed_tokens;
    uint64_t final_norm;
    Q3QuantTensorAddrs lm_head;
    Q3LayerAddrs layers[Q3_NUM_LAYERS];
} Q3ModelAddrs;

typedef struct {
    uint32_t next_token_id;
    double gpu_feedback_ms;
    double host_wall_ms;
    uint64_t counter_delta_ticks;
} Q3StepOutput;

typedef struct {
    double total_gpu_ms;
    double embed_ms;
    double rms_norm_ms;
    double qkv_proj_ms;
    double qk_rope_kv_ms;
    double gqa_attn_ms;
    double o_proj_ms;
    double router_q8_ms;
    double moe_gate_up_ms;
    double moe_down_ms;
    double lm_head_ms;
    double argmax_ms;
    double accounted_ms;
} Q3StageProfile;

// Allocates a single unified Metal buffer (MTLResourceStorageModeShared) for all model weights.
StudioWeightArena *studio_weight_arena_alloc(
    size_t total_bytes,
    uint8_t **out_host_ptr,
    uint64_t *out_gpu_addr,
    char *err_buf,
    size_t err_buf_len);

void studio_weight_arena_free(StudioWeightArena *arena);

// Creates a dedicated Metal 4 Qwen3-Coder-30B-A3B inference engine referencing `arena`.
// `arena` must outlive the returned engine.
StudioQwen3Engine *studio_qwen3_engine_create(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    StudioWeightArena *arena,
    const Q3ModelAddrs *addrs,
    uint32_t max_seq_len,
    float rms_eps,
    float rope_theta,
    char *err_buf,
    size_t err_buf_len);

void studio_qwen3_engine_destroy(StudioQwen3Engine *engine);

// Runs a single token forward pass at KV position `pos` inside ONE Metal 4 command buffer.
// If `compute_logits` is false (intermediate prefill tokens), skips final_norm + lm_head + argmax.
// If `capture_trace` is true, writes 8 hidden-state snapshots (embed, layers 0,1,11,23,35,47, final_norm).
int studio_qwen3_forward_token(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    bool compute_logits,
    bool capture_trace,
    Q3StepOutput *out_step,
    char *err_buf,
    size_t err_buf_len);

// Runs a single token forward pass with per-stage MTL4CounterHeap timestamp profiling.
int studio_qwen3_profile_token(
    StudioQwen3Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    Q3StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len);

typedef struct {
    double gpu_total_ms;
    double host_wall_ms;
    uint32_t tokens_generated;
} Q3PipelinedOutput;

// Runs `num_steps` greedy decode tokens starting from `first_token_id` at `start_pos`
// using double-buffered GPU-chained Metal 4 command buffers (zero CPU-GPU bubble!).
// Writes all `num_steps` generated token IDs into `out_token_ids[0..num_steps]`.
int studio_qwen3_decode_pipelined(
    StudioQwen3Engine *engine,
    uint32_t first_token_id,
    uint32_t start_pos,
    uint32_t num_steps,
    uint32_t *out_token_ids,
    Q3PipelinedOutput *out_stats,
    char *err_buf,
    size_t err_buf_len);

// Copies the latest logits buffer [Q3_VOCAB_SIZE] (f32) to caller slice.
const float *studio_qwen3_logits_ptr(const StudioQwen3Engine *engine);

// Returns pointer to the 8 x 2048 float trace buffer from the last step with capture_trace=true.
// Slots: 0=embed, 1=layer0, 2=layer1, 3=layer11, 4=layer23, 5=layer35, 6=layer47, 7=final_norm.
const float *studio_qwen3_trace_ptr(const StudioQwen3Engine *engine);

#ifdef __cplusplus
}
#endif

#endif // STUDIO_QWEN3_ENGINE_H
