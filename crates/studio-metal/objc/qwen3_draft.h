#ifndef STUDIO_QWEN3_DRAFT_H
#define STUDIO_QWEN3_DRAFT_H

#include "qwen3_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QD_NUM_LAYERS 28
#define QD_HIDDEN_DIM 1024
#define QD_INTER_DIM 3072
#define QD_VOCAB_SIZE 151936
#define QD_MAX_DRAFT_K 16

typedef struct StudioQwen3DraftEngine StudioQwen3DraftEngine;

typedef struct {
    uint64_t input_layernorm;
    Q3QuantTensorAddrs qkv_proj;   // fused [4096, 1024] weights + sb2
    Q3QuantTensorAddrs o_proj;     // [1024, 2048] weights + sb2
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t post_attention_layernorm;
    Q3QuantTensorAddrs gate_up_proj; // interleaved [3072, 2, 1024] weights + sb2
    Q3QuantTensorAddrs down_proj;    // [1024, 3072] weights + sb2
} QdLayerAddrs;

typedef struct {
    Q3QuantTensorAddrs embed_tokens; // [151936, 1024] separate weight/scales/biases
    uint64_t final_norm;
    Q3QuantTensorAddrs lm_head;      // [151936, 1024] weight + sb2
    QdLayerAddrs layers[QD_NUM_LAYERS];
} QdModelAddrs;

// Creates a Metal 4 dense Qwen3-0.6B speculative draft engine with strict 16-bit BF16 KV cache
// and GPU-packs its ~340 MiB weights directly from mmap'd safetensors shards.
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
    size_t err_buf_len);

void studio_qwen3_draft_destroy(StudioQwen3DraftEngine *engine);

// Advances the draft KV cache over `count` tokens starting at `start_pos` (skips lm_head).
int studio_qwen3_draft_prefill(
    StudioQwen3DraftEngine *engine,
    const uint32_t *tokens,
    uint32_t count,
    uint32_t start_pos,
    char *err_buf,
    size_t err_buf_len);

// Runs `k` GPU-chained greedy draft steps starting from `first_token` at `start_pos` inside ONE
// Metal 4 command buffer, writing `k` proposed draft token IDs into `out_draft_tokens[0..k]`.
int studio_qwen3_draft_generate_k(
    StudioQwen3DraftEngine *engine,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t k,
    uint32_t *out_draft_tokens,
    char *err_buf,
    size_t err_buf_len);

#ifdef __cplusplus
}
#endif

#endif // STUDIO_QWEN3_DRAFT_H
