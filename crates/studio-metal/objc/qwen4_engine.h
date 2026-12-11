#ifndef STUDIO_QWEN4_ENGINE_H
#define STUDIO_QWEN4_ENGINE_H

#include "qwen3_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Qwen4-35B-A3B Metal 4 Engine C-ABI
// Architecture: 40 layers (30 Gated DeltaNet + 10 Sparse/Dense Full Attention),
//   4-stream Hyper-Connections (4 x 2048 = 8192), Layer-1 PLE block,
//   256-expert MoE (top-8, width 512) + 1 shared expert (width 512),
//   unquantized BF16 router, vocab 248,320, strict 16-bit BF16 KV cache.
// ============================================================================

#define Q4_NUM_LAYERS 40
#define Q4_NUM_LINEAR_LAYERS 30
#define Q4_NUM_FULL_LAYERS 10
#define Q4_HIDDEN_DIM 2048
#define Q4_HC_STREAMS 4
#define Q4_HC_DIM 8192
#define Q4_HC_LOWRANK 256
#define Q4_HC_DOWN_ROWS 260
#define Q4_VOCAB_SIZE 248320

// Full attention (10 layers)
#define Q4_FULL_Q_HEADS 16
#define Q4_FULL_KV_HEADS 2
#define Q4_FULL_HEAD_DIM 256
#define Q4_FULL_GQA_RATIO 8
#define Q4_ROPE_DIM 64
#define Q4_KV_BLOCK_SIZE 16
#define Q4_INDEXER_HEADS 4
#define Q4_INDEXER_KV_HEADS 1
#define Q4_INDEXER_HEAD_DIM 128
#define Q4_INDEXER_COMPRESS_RATIO 4
#define Q4_INDEXER_BUDGET 2048
#define Q4_INDEXER_TOP_BLOCKS 512

// Linear attention (Gated DeltaNet, 30 layers)
#define Q4_LIN_K_HEADS 16
#define Q4_LIN_V_HEADS 32
#define Q4_LIN_HEAD_DIM 128
#define Q4_LIN_QKV_DIM 8192
#define Q4_LIN_CONV_K 4
#define Q4_LIN_CONV_STATE_LEN 3

// PLE (layer 1 only)
#define Q4_PLE_LAYER_IDX 1
#define Q4_PLE_CONV_K 4
#define Q4_PLE_CONV_DILATION 3
#define Q4_PLE_CONV_STATE_LEN 9

// MoE (all 40 layers)
#define Q4_NUM_EXPERTS 256
#define Q4_TOP_K 8
#define Q4_MOE_INTER 512

// Batching / traces
#define Q4_MAX_BATCH_TOKENS 1024
#define Q4_MAX_BATCH_SEQS 16
#define Q4_MAX_LOGIT_TOKENS 64
#define Q4_MAX_SHARDS 16
#define Q4_TRACE_SLOTS 8

typedef struct StudioQwen4Engine StudioQwen4Engine;

typedef struct {
    uint64_t hc_norm;              // BF16 [8192]
    Q3QuantTensorAddrs mix_down;   // 4-bit [260, 8192] (layer) or [256, 8192] (final mixer) + sb2
    Q3QuantTensorAddrs mix_up;     // 4-bit [8192, 256] + sb2
} Q4HyperConnAddrs;

typedef struct {
    Q3QuantTensorAddrs kv_proj;    // contiguous 4-bit [10240, 2048] = key_proj[8192] + value_proj[2048], + sb2
    uint64_t norm_key;             // BF16 [8192]
    uint64_t norm_query;           // BF16 [8192]
    uint64_t norm_conv;            // BF16 [8192]
    uint64_t conv1d_weight;        // BF16 [8192, 4]
} Q4PleAddrs;

typedef struct {
    uint32_t is_full_attn;         // 0 = linear_attention (DeltaNet), 1 = full_attention
    uint32_t full_or_linear_idx;   // 0..29 for linear layers, 0..9 for full layers
    Q4HyperConnAddrs attn_hc;
    Q4HyperConnAddrs mlp_hc;

    // Linear attention (valid when is_full_attn == 0)
    Q3QuantTensorAddrs lin_in_proj_qkvzab; // contiguous 4-bit [12352, 2048] = qkv[8192] + z[4096] + a[32] + b[32], + sb2
    Q3QuantTensorAddrs lin_out_proj;       // 4-bit [2048, 4096] + sb2
    uint64_t lin_conv1d_weight;            // BF16 [8192, 4]
    uint64_t lin_a_log;                    // BF16 [32]
    uint64_t lin_dt_bias;                  // BF16 [32]
    uint64_t lin_norm_weight;              // BF16 [128]

    // Full attention (valid when is_full_attn == 1)
    Q3QuantTensorAddrs full_qkv_idx_proj;  // contiguous 4-bit [9856, 2048] = q[8192] + k[512] + v[512] + index_qk[640], + sb2
    Q3QuantTensorAddrs full_o_proj;        // 4-bit [2048, 4096] + sb2
    uint64_t full_q_norm;                  // BF16 [256]
    uint64_t full_k_norm;                  // BF16 [256]
    uint64_t full_idx_q_norm;              // BF16 [128]
    uint64_t full_idx_k_norm;              // BF16 [128]

    // MoE (valid for all 40 layers)
    uint64_t router_gate_bf16;             // BF16 [256, 2048] (unquantized)
    Q3QuantTensorAddrs shared_expert_gate; // 4-bit [1, 2048] + sb2
    Q3QuantTensorAddrs moe_gate_up_proj;   // interleaved 4-bit [256*512, 2, 2048] + sb2
    Q3QuantTensorAddrs moe_down_proj;      // 4-bit [256, 2048, 512] + sb2
    Q3QuantTensorAddrs shared_gate_up_proj;// interleaved 4-bit [512, 2, 2048] + sb2
    Q3QuantTensorAddrs shared_down_proj;   // 4-bit [2048, 512] + sb2
} Q4LayerAddrs;

typedef struct {
    Q3QuantTensorAddrs embed_tokens;       // 4-bit [248320, 2048] separate weight/scales/biases
    Q4HyperConnAddrs final_hc_mixer;       // mix_down is [256, 8192] + sb2
    uint64_t final_norm;                   // 0 if unused
    Q3QuantTensorAddrs lm_head;            // 4-bit [248320, 2048] + sb2
    uint32_t ple_layer_idx;                // 1 (for ple_layer_ids = [2])
    uint32_t _pad;
    Q4PleAddrs ple;
    Q4LayerAddrs layers[Q4_NUM_LAYERS];
} Q4ModelAddrs;

typedef struct {
    uint32_t next_token_id;
    double gpu_feedback_ms;
    double host_wall_ms;
    uint64_t counter_delta_ticks;
} Q4StepOutput;

typedef struct {
    double total_gpu_ms;
    double embed_ms;
    double ple_ms;
    double hc_ms;
    double linear_attn_ms;
    double full_attn_ms;
    double indexer_ms;
    double router_ms;
    double moe_gate_up_ms;
    double moe_down_ms;
    double lm_head_ms;
    double argmax_ms;
    double accounted_ms;
} Q4StageProfile;

typedef struct {
    uint32_t batch_size;          // 1..Q4_MAX_BATCH_TOKENS
    uint32_t num_seqs;            // 1..Q4_MAX_BATCH_SEQS
    uint32_t num_logit_tokens;    // 0..Q4_MAX_LOGIT_TOKENS
    bool is_single_seq_prefill;   // true -> all tokens belong to seq_ids[0] in ascending pos order
    const uint32_t *token_ids;    // [batch_size]
    const uint32_t *positions;    // [batch_size]
    const uint32_t *seq_ids;      // [batch_size] (each in 0..max_active_seqs-1, must be populated in page_table_seq_slots)
    const uint32_t *logit_indices;// [num_logit_tokens] (each in 0..batch_size-1)
    const uint32_t *seq_page_tables; // [num_seqs * page_table_stride]
    const uint32_t *page_table_seq_slots; // optional [num_seqs]: recurrent slot ID for each row in seq_page_tables (NULL -> dense 0..num_seqs-1)
    uint32_t page_table_stride;   // number of 16-token KV block IDs per sequence row (1..max_seq_len/16)
    const float *ple_embeds;      // [batch_size * Q4_HIDDEN_DIM] CPU-gathered PLE embeddings (nullable -> zeros)
} Q4BatchDesc;

typedef struct {
    double gpu_ms;
    double host_wall_ms;
    uint32_t next_token_ids[Q4_MAX_LOGIT_TOKENS];
} Q4BatchOutput;

// Creates the Metal 4 Qwen4-35B-A3B engine referencing `arena` (active text weights only, ~18.39 GiB).
// Zero-copy wraps up to Q4_MAX_SHARDS mmap'd shards and GPU-packs weights in parallel with PSO compilation.
// `max_active_seqs`: 1..Q4_MAX_BATCH_SEQS (number of active recurrent state slots).
// `max_snapshot_slots`: 0..64 (number of GPU prefix-cache recurrent snapshot slots).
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
    size_t err_buf_len);

void studio_qwen4_engine_destroy(StudioQwen4Engine *engine);

// Resets all recurrent states (30x DeltaNet SSM, 30x DeltaNet conv1d, 1x PLE conv1d) for `seq_slot`.
int studio_qwen4_reset_seq_state(
    StudioQwen4Engine *engine,
    uint32_t seq_slot,
    char *err_buf,
    size_t err_buf_len);

// Copies all recurrent states from active `seq_slot` into snapshot slot `snap_slot`
// and records the 2-token PLE history metadata.
int studio_qwen4_save_recurrent_snapshot(
    StudioQwen4Engine *engine,
    uint32_t seq_slot,
    uint32_t snap_slot,
    uint32_t ple_prev0,
    uint32_t ple_prev1,
    char *err_buf,
    size_t err_buf_len);

// Restores all recurrent states from snapshot slot `snap_slot` into active `seq_slot`
// and returns the saved 2-token PLE history metadata.
int studio_qwen4_restore_recurrent_snapshot(
    StudioQwen4Engine *engine,
    uint32_t snap_slot,
    uint32_t seq_slot,
    uint32_t *out_ple_prev0,
    uint32_t *out_ple_prev1,
    char *err_buf,
    size_t err_buf_len);

// Single-token forward pass using identity page table (seq_slot = 0) inside ONE Metal 4 CB.
// `ple_embed`: [2048] CPU-gathered PLE n-gram embedding for this token (nullable -> zeros).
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
    size_t err_buf_len);

// Single-token forward pass with explicit paged KV block table (`page_table[pos / 16]`).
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
    size_t err_buf_len);

// Single-token forward pass with per-stage MTL4CounterHeap timestamp profiling.
int studio_qwen4_profile_token(
    StudioQwen4Engine *engine,
    uint32_t token_id,
    uint32_t pos,
    uint32_t seq_slot,
    const float *ple_embed,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len);

typedef struct {
    double gpu_total_ms;
    double host_wall_ms;
    uint32_t tokens_generated;
} Q4PipelinedOutput;

// Zero-copy CPU PLE n-gram gather callback invoked into the next slot's shared GPU buffer.
// Must return 0 on success or non-zero on error.
typedef int (*Q4PleGatherCallback)(uint32_t token_id, float *out_ple_2048, void *ctx);

// Double-buffered pipelined C=1 greedy decode (hides Metal 4 CB encoding behind previous step's GPU run,
// writes CPU PLE directly into shared GPU memory, and resolves counter heap once at end).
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
    size_t err_buf_len);

// Batched forward pass (chunked prefill B<=1024 or concurrent multi-seq decode C<=16)
// inside ONE Metal 4 command buffer over strict 16-bit BF16 paged KV cache.
int studio_qwen4_forward_batch(
    StudioQwen4Engine *engine,
    const Q4BatchDesc *desc,
    Q4BatchOutput *out_batch,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_profile_batch(
    StudioQwen4Engine *engine,
    const Q4BatchDesc *desc,
    Q4StageProfile *out_profile,
    char *err_buf,
    size_t err_buf_len);

// Read-only accessors for logits, traces, and per-layer diagnostic dumps (indexer blocks, router top-8).
const float *studio_qwen4_logits_ptr(const StudioQwen4Engine *engine);
const float *studio_qwen4_batch_logits_ptr(const StudioQwen4Engine *engine);
const float *studio_qwen4_trace_ptr(const StudioQwen4Engine *engine);
const uint32_t *studio_qwen4_last_router_topk_ptr(const StudioQwen4Engine *engine); // [40 * 8]
const uint32_t *studio_qwen4_last_indexer_blocks_ptr(const StudioQwen4Engine *engine); // [10 * 512]

// ============================================================================
// Standalone GPU Kernel Self-Tests (run in `cargo test --release` without weights)
// ============================================================================

typedef struct {
    double max_abs_error;
    double cosine_sim;
    uint32_t exact_matches;
    uint32_t total_checked;
    double gpu_ms;
    uint32_t passed;
} Q4KernelTestResult;

int studio_qwen4_test_hyper_connection(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_deltanet_step_and_prefill(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_indexer_topk512(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t num_blocks,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_full_attn_sparse_and_dense(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_moe_256_and_shared(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_ple_block(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    uint32_t seq_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

int studio_qwen4_test_batched_sgmm_and_prefill(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    Q4KernelTestResult *out_res,
    char *err_buf,
    size_t err_buf_len);

#ifdef __cplusplus
}
#endif

#endif // STUDIO_QWEN4_ENGINE_H
