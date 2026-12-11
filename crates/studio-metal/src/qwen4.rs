use crate::qwen3::{Q3PackOp, Q3QuantTensorAddrs, Q3ShardSlice, WeightArena};
use crate::{METALLIB_BYTES, Metal4Error, cstr_from_buf, require_working_set_fit};
use serde::Serialize;
use std::os::raw::{c_char, c_int};

pub const Q4_NUM_LAYERS: usize = 40;
pub const Q4_NUM_LINEAR_LAYERS: usize = 30;
pub const Q4_NUM_FULL_LAYERS: usize = 10;
pub const Q4_HIDDEN_DIM: usize = 2048;
pub const Q4_HC_STREAMS: usize = 4;
pub const Q4_HC_DIM: usize = 8192;
pub const Q4_HC_LOWRANK: usize = 256;
pub const Q4_HC_DOWN_ROWS: usize = 260;
pub const Q4_VOCAB_SIZE: usize = 248_320;
pub const Q4_KV_BLOCK_SIZE: usize = 16;
pub const Q4_INDEXER_COMPRESS_RATIO: usize = 4;
pub const Q4_INDEXER_TOP_BLOCKS: usize = 512;
pub const Q4_NUM_EXPERTS: usize = 256;
pub const Q4_TOP_K: usize = 8;
pub const Q4_MOE_INTER: usize = 512;
pub const Q4_PLE_LAYER_IDX: u32 = 1;
pub const Q4_MAX_BATCH_TOKENS: usize = 1024;
pub const Q4_MAX_BATCH_SEQS: usize = 16;
pub const Q4_MAX_LOGIT_TOKENS: usize = 64;
pub const Q4_TRACE_SLOTS: usize = 8;

/// Strict 16-bit unquantized BF16 K+V bytes per token across the 10 full-attention layers:
/// 10 layers * 2 KV heads * 256 dim * 2 (K+V) * 2 B = 20,480 bytes (20 KiB/tok).
pub const Q4_KV_BYTES_PER_TOKEN: u64 = (Q4_NUM_FULL_LAYERS as u64) * 2 * 256 * 2 * 2;

/// BF16 indexer cache bytes per token across the 10 full-attention layers:
/// raw_k (10 * 128 * 2 B = 2,560 B/tok) + pooled block_k (10 * 128 * 2 B / 4 = 640 B/tok) = 3,200 B/tok (3.125 KiB/tok).
pub const Q4_INDEXER_BYTES_PER_TOKEN: u64 = (Q4_NUM_FULL_LAYERS as u64) * 128 * 2 + ((Q4_NUM_FULL_LAYERS as u64) * 128 * 2) / 4;

/// Per-sequence GPU recurrent state bytes:
/// 30 * (32 * 128 * 128 * 4 B) SSM + 30 * (3 * 8192 * 4 B) linear conv1d + (9 * 8192 * 4 B) PLE conv1d.
pub const Q4_RECURRENT_BYTES_PER_SEQ: u64 = (Q4_NUM_LINEAR_LAYERS as u64) * 32 * 128 * 128 * 4
    + (Q4_NUM_LINEAR_LAYERS as u64) * 3 * 8192 * 4
    + 9 * 8192 * 4;

/// Conservative GPU activation & batch scratch overhead (~320 MiB for B<=1024, C<=16).
pub const Q4_SCRATCH_OVERHEAD_BYTES: u64 = 320 * 1024 * 1024;

pub fn q4_kv_bytes_for_seq_len(max_seq_len: u32) -> u64 {
    let bs = Q4_KV_BLOCK_SIZE as u64;
    let aligned = ((max_seq_len as u64) + bs - 1) & !(bs - 1);
    aligned * Q4_KV_BYTES_PER_TOKEN
}

pub fn q4_indexer_bytes_for_seq_len(max_seq_len: u32) -> u64 {
    let bs = Q4_KV_BLOCK_SIZE as u64;
    let aligned = ((max_seq_len as u64) + bs - 1) & !(bs - 1);
    aligned * Q4_INDEXER_BYTES_PER_TOKEN
}

pub fn q4_total_runtime_bytes(
    max_seq_len: u32,
    max_active_seqs: u32,
    max_snapshot_slots: u32,
) -> u64 {
    q4_kv_bytes_for_seq_len(max_seq_len)
        .saturating_add(q4_indexer_bytes_for_seq_len(max_seq_len))
        .saturating_add((max_active_seqs as u64).saturating_mul(Q4_RECURRENT_BYTES_PER_SEQ))
        .saturating_add((max_snapshot_slots as u64).saturating_mul(Q4_RECURRENT_BYTES_PER_SEQ))
        .saturating_add(Q4_SCRATCH_OVERHEAD_BYTES)
}

#[repr(C)]
struct StudioQwen4Engine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4HyperConnAddrs {
    pub hc_norm: u64,
    pub mix_down: Q3QuantTensorAddrs,
    pub mix_up: Q3QuantTensorAddrs,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4PleAddrs {
    pub kv_proj: Q3QuantTensorAddrs,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv1d_weight: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4LayerAddrs {
    pub is_full_attn: u32,
    pub full_or_linear_idx: u32,
    pub attn_hc: Q4HyperConnAddrs,
    pub mlp_hc: Q4HyperConnAddrs,

    pub lin_in_proj_qkvzab: Q3QuantTensorAddrs,
    pub lin_out_proj: Q3QuantTensorAddrs,
    pub lin_conv1d_weight: u64,
    pub lin_a_log: u64,
    pub lin_dt_bias: u64,
    pub lin_norm_weight: u64,

    pub full_qkv_idx_proj: Q3QuantTensorAddrs,
    pub full_o_proj: Q3QuantTensorAddrs,
    pub full_q_norm: u64,
    pub full_k_norm: u64,
    pub full_idx_q_norm: u64,
    pub full_idx_k_norm: u64,

    pub router_gate_bf16: u64,
    pub shared_expert_gate: Q3QuantTensorAddrs,
    pub moe_gate_up_proj: Q3QuantTensorAddrs,
    pub moe_down_proj: Q3QuantTensorAddrs,
    pub shared_gate_up_proj: Q3QuantTensorAddrs,
    pub shared_down_proj: Q3QuantTensorAddrs,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4ModelAddrs {
    pub embed_tokens: Q3QuantTensorAddrs,
    pub final_hc_mixer: Q4HyperConnAddrs,
    pub final_norm: u64,
    pub lm_head: Q3QuantTensorAddrs,
    pub ple_layer_idx: u32,
    pub _pad: u32,
    pub ple: Q4PleAddrs,
    pub layers: [Q4LayerAddrs; Q4_NUM_LAYERS],
}

impl Default for Q4ModelAddrs {
    fn default() -> Self {
        Self {
            embed_tokens: Q3QuantTensorAddrs::default(),
            final_hc_mixer: Q4HyperConnAddrs::default(),
            final_norm: 0,
            lm_head: Q3QuantTensorAddrs::default(),
            ple_layer_idx: Q4_PLE_LAYER_IDX,
            _pad: 0,
            ple: Q4PleAddrs::default(),
            layers: [Q4LayerAddrs::default(); Q4_NUM_LAYERS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Q4StepOutput {
    pub next_token_id: u32,
    pub gpu_feedback_ms: f64,
    pub host_wall_ms: f64,
    pub counter_delta_ticks: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Q4StageProfile {
    pub total_gpu_ms: f64,
    pub embed_ms: f64,
    pub ple_ms: f64,
    pub hc_ms: f64,
    pub linear_attn_ms: f64,
    pub full_attn_ms: f64,
    pub indexer_ms: f64,
    pub router_ms: f64,
    pub moe_gate_up_ms: f64,
    pub moe_down_ms: f64,
    pub lm_head_ms: f64,
    pub argmax_ms: f64,
    pub accounted_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Q4BatchDescRaw {
    batch_size: u32,
    num_seqs: u32,
    num_logit_tokens: u32,
    is_single_seq_prefill: bool,
    token_ids: *const u32,
    positions: *const u32,
    seq_ids: *const u32,
    logit_indices: *const u32,
    seq_page_tables: *const u32,
    page_table_seq_slots: *const u32,
    page_table_stride: u32,
    ple_embeds: *const f32,
}

fn serialize_u32_array<S: serde::Serializer>(arr: &[u32], s: S) -> Result<S::Ok, S::Error> {
    arr.serialize(s)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4PipelinedOutput {
    pub gpu_total_ms: f64,
    pub host_wall_ms: f64,
    pub tokens_generated: u32,
}

type Q4PleGatherCallback =
    Option<unsafe extern "C" fn(token_id: u32, out_ple_2048: *mut f32, ctx: *mut std::ffi::c_void) -> c_int>;

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Q4BatchOutput {
    pub gpu_ms: f64,
    pub host_wall_ms: f64,
    #[serde(serialize_with = "serialize_u32_array")]
    pub next_token_ids: [u32; Q4_MAX_LOGIT_TOKENS],
}

impl Default for Q4BatchOutput {
    fn default() -> Self {
        Self {
            gpu_ms: 0.0,
            host_wall_ms: 0.0,
            next_token_ids: [0; Q4_MAX_LOGIT_TOKENS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4KernelTestResult {
    pub max_abs_error: f64,
    pub cosine_sim: f64,
    pub exact_matches: u32,
    pub total_checked: u32,
    pub gpu_ms: f64,
    pub passed: u32,
}

unsafe extern "C" {
    fn studio_qwen4_engine_create_and_gpu_pack(
        metallib_bytes: *const u8,
        metallib_len: usize,
        arena: *mut std::ffi::c_void,
        addrs: *const Q4ModelAddrs,
        shards: *const Q3ShardSlice,
        num_shards: u32,
        ops: *const Q3PackOp,
        num_ops: u32,
        max_seq_len: u32,
        max_active_seqs: u32,
        max_snapshot_slots: u32,
        rms_eps: f32,
        rope_theta: f32,
        out_gpu_pack_ms: *mut f64,
        out_engine_init_ms: *mut f64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioQwen4Engine;

    fn studio_qwen4_engine_destroy(engine: *mut StudioQwen4Engine);

    fn studio_qwen4_reset_seq_state(
        engine: *mut StudioQwen4Engine,
        seq_slot: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_save_recurrent_snapshot(
        engine: *mut StudioQwen4Engine,
        seq_slot: u32,
        snap_slot: u32,
        ple_prev0: u32,
        ple_prev1: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_restore_recurrent_snapshot(
        engine: *mut StudioQwen4Engine,
        snap_slot: u32,
        seq_slot: u32,
        out_ple_prev0: *mut u32,
        out_ple_prev1: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_forward_token(
        engine: *mut StudioQwen4Engine,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: *const f32,
        compute_logits: bool,
        capture_trace: bool,
        out_step: *mut Q4StepOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_forward_token_paged(
        engine: *mut StudioQwen4Engine,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: *const f32,
        page_table: *const u32,
        page_table_len: u32,
        compute_logits: bool,
        out_step: *mut Q4StepOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_profile_token(
        engine: *mut StudioQwen4Engine,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: *const f32,
        out_profile: *mut Q4StageProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_decode_pipelined(
        engine: *mut StudioQwen4Engine,
        first_token_id: u32,
        start_pos: u32,
        seq_slot: u32,
        num_steps: u32,
        ple_cb: Q4PleGatherCallback,
        ple_ctx: *mut std::ffi::c_void,
        out_token_ids: *mut u32,
        out_stats: *mut Q4PipelinedOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_forward_batch(
        engine: *mut StudioQwen4Engine,
        desc: *const Q4BatchDescRaw,
        out_batch: *mut Q4BatchOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_profile_batch(
        engine: *mut StudioQwen4Engine,
        desc: *const Q4BatchDescRaw,
        out_profile: *mut Q4StageProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_logits_ptr(engine: *const StudioQwen4Engine) -> *const f32;
    fn studio_qwen4_batch_logits_ptr(engine: *const StudioQwen4Engine) -> *const f32;
    fn studio_qwen4_trace_ptr(engine: *const StudioQwen4Engine) -> *const f32;
    fn studio_qwen4_last_router_topk_ptr(engine: *const StudioQwen4Engine) -> *const u32;
    fn studio_qwen4_last_indexer_blocks_ptr(engine: *const StudioQwen4Engine) -> *const u32;
}

#[cfg(test)]
unsafe extern "C" {
    fn studio_qwen4_test_hyper_connection(
        metallib_bytes: *const u8,
        metallib_len: usize,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_deltanet_step_and_prefill(
        metallib_bytes: *const u8,
        metallib_len: usize,
        seq_len: u32,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_indexer_topk512(
        metallib_bytes: *const u8,
        metallib_len: usize,
        num_blocks: u32,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_full_attn_sparse_and_dense(
        metallib_bytes: *const u8,
        metallib_len: usize,
        seq_len: u32,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_moe_256_and_shared(
        metallib_bytes: *const u8,
        metallib_len: usize,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_ple_block(
        metallib_bytes: *const u8,
        metallib_len: usize,
        seq_len: u32,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen4_test_batched_sgmm_and_prefill(
        metallib_bytes: *const u8,
        metallib_len: usize,
        out_res: *mut Q4KernelTestResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;
}

pub struct Q4BatchRequest<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub seq_ids: &'a [u32],
    pub logit_indices: &'a [u32],
    pub seq_page_tables: &'a [u32],
    /// Optional `[num_seqs]` mapping from each row in `seq_page_tables` to its active recurrent
    /// `seq_slot` (`0..max_active_seqs-1`). When `None`, rows map densely to `0..num_seqs-1`.
    pub page_table_seq_slots: Option<&'a [u32]>,
    pub num_seqs: u32,
    pub page_table_stride: u32,
    pub is_single_seq_prefill: bool,
    pub ple_embeds: Option<&'a [f32]>,
}

fn validate_batch_request(
    req: &Q4BatchRequest<'_>,
    max_seq_len: u32,
    max_active_seqs: u32,
) -> Result<Q4BatchDescRaw, Metal4Error> {
    let b = req.token_ids.len();
    if b == 0 || b > Q4_MAX_BATCH_TOKENS || req.positions.len() != b || req.seq_ids.len() != b {
        return Err(Metal4Error::Runtime(
            "invalid Q4BatchRequest token/position/seq_id slice lengths".into(),
        ));
    }
    if req.num_seqs == 0
        || req.num_seqs as usize > Q4_MAX_BATCH_SEQS
        || req.num_seqs > max_active_seqs
    {
        return Err(Metal4Error::Runtime(format!(
            "invalid Q4BatchRequest num_seqs {} (max_active_seqs={})",
            req.num_seqs, max_active_seqs
        )));
    }
    let max_pages = max_seq_len / (Q4_KV_BLOCK_SIZE as u32);
    if req.page_table_stride == 0 || req.page_table_stride > max_pages {
        return Err(Metal4Error::Runtime(format!(
            "invalid Q4BatchRequest page_table_stride {} (1..={})",
            req.page_table_stride, max_pages
        )));
    }
    let needed_pt = (req.num_seqs as usize)
        .checked_mul(req.page_table_stride as usize)
        .ok_or_else(|| Metal4Error::Runtime("page table size overflow".into()))?;
    if req.seq_page_tables.len() < needed_pt {
        return Err(Metal4Error::Runtime(format!(
            "seq_page_tables len {} < num_seqs * page_table_stride ({})",
            req.seq_page_tables.len(),
            needed_pt
        )));
    }
    if req.logit_indices.len() > Q4_MAX_LOGIT_TOKENS {
        return Err(Metal4Error::Runtime(format!(
            "logit_indices len {} > Q4_MAX_LOGIT_TOKENS ({})",
            req.logit_indices.len(),
            Q4_MAX_LOGIT_TOKENS
        )));
    }
    for &li in req.logit_indices {
        if li as usize >= b {
            return Err(Metal4Error::Runtime(format!(
                "logit_indices entry {li} >= batch_size {b}"
            )));
        }
    }

    let mut populated = [false; Q4_MAX_BATCH_SEQS];
    let pt_slots_ptr = match req.page_table_seq_slots {
        Some(slots) => {
            if slots.len() != req.num_seqs as usize {
                return Err(Metal4Error::Runtime(format!(
                    "page_table_seq_slots len {} != num_seqs {}",
                    slots.len(),
                    req.num_seqs
                )));
            }
            for &slot in slots {
                if slot >= max_active_seqs {
                    return Err(Metal4Error::Runtime(format!(
                        "page_table_seq_slots entry {slot} >= max_active_seqs {max_active_seqs}"
                    )));
                }
                if populated[slot as usize] {
                    return Err(Metal4Error::Runtime(format!(
                        "duplicate slot {slot} in page_table_seq_slots"
                    )));
                }
                populated[slot as usize] = true;
            }
            slots.as_ptr()
        }
        None => {
            for r in 0..(req.num_seqs as usize) {
                populated[r] = true;
            }
            std::ptr::null()
        }
    };

    for i in 0..b {
        let pos = req.positions[i];
        if pos >= max_seq_len {
            return Err(Metal4Error::Runtime(format!(
                "positions[{i}]={pos} >= max_seq_len {max_seq_len}"
            )));
        }
        if (pos / (Q4_KV_BLOCK_SIZE as u32)) >= req.page_table_stride {
            return Err(Metal4Error::Runtime(format!(
                "positions[{i}]={pos} page index >= page_table_stride {}",
                req.page_table_stride
            )));
        }
        let sid = req.seq_ids[i];
        if sid >= max_active_seqs || !populated[sid as usize] {
            return Err(Metal4Error::Runtime(format!(
                "seq_ids[{i}]={sid} does not map to a populated page table slot"
            )));
        }
        if req.is_single_seq_prefill && sid != req.seq_ids[0] {
            return Err(Metal4Error::Runtime(
                "single-seq prefill tokens must share seq_ids[0]".into(),
            ));
        }
    }

    let ple_ptr = match req.ple_embeds {
        Some(s) => {
            if s.len() != b * Q4_HIDDEN_DIM {
                return Err(Metal4Error::Runtime(format!(
                    "batch ple_embeds len {} != {}",
                    s.len(),
                    b * Q4_HIDDEN_DIM
                )));
            }
            s.as_ptr()
        }
        None => std::ptr::null(),
    };

    Ok(Q4BatchDescRaw {
        batch_size: b as u32,
        num_seqs: req.num_seqs,
        num_logit_tokens: req.logit_indices.len() as u32,
        is_single_seq_prefill: req.is_single_seq_prefill,
        token_ids: req.token_ids.as_ptr(),
        positions: req.positions.as_ptr(),
        seq_ids: req.seq_ids.as_ptr(),
        logit_indices: req.logit_indices.as_ptr(),
        seq_page_tables: req.seq_page_tables.as_ptr(),
        page_table_seq_slots: pt_slots_ptr,
        page_table_stride: req.page_table_stride,
        ple_embeds: ple_ptr,
    })
}

pub struct Qwen4Metal4Engine {
    raw: *mut StudioQwen4Engine,
    _arena: WeightArena,
    max_seq_len: u32,
    max_active_seqs: u32,
    max_snapshot_slots: u32,
}

// Safety: Qwen4Metal4Engine owns its Metal 4 queue/buffers exclusively and is moved to the scheduler thread.
unsafe impl Send for Qwen4Metal4Engine {}

impl Qwen4Metal4Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_gpu_pack(
        arena: WeightArena,
        addrs: &Q4ModelAddrs,
        shards: &[Q3ShardSlice],
        ops: &[Q3PackOp],
        max_seq_len: u32,
        max_active_seqs: u32,
        max_snapshot_slots: u32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<(Self, f64, f64), Metal4Error> {
        let runtime_bytes = q4_total_runtime_bytes(max_seq_len, max_active_seqs, max_snapshot_slots);
        require_working_set_fit(
            runtime_bytes,
            &format!(
                "Qwen4 BF16 KV ({max_seq_len} ctx) + BF16 indexer + {max_active_seqs} active / {max_snapshot_slots} snap recurrent states + scratch"
            ),
        )?;
        let mut gpu_pack_ms = 0.0f64;
        let mut engine_init_ms = 0.0f64;
        let mut err_buf = [0 as c_char; 512];
        let raw = unsafe {
            studio_qwen4_engine_create_and_gpu_pack(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                arena.raw_ptr(),
                addrs as *const Q4ModelAddrs,
                shards.as_ptr(),
                shards.len() as u32,
                ops.as_ptr(),
                ops.len() as u32,
                max_seq_len,
                max_active_seqs,
                max_snapshot_slots,
                rms_eps,
                rope_theta,
                &mut gpu_pack_ms,
                &mut engine_init_ms,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok((
            Self {
                raw,
                _arena: arena,
                max_seq_len: (max_seq_len + 15) & !15,
                max_active_seqs,
                max_snapshot_slots,
            },
            gpu_pack_ms,
            engine_init_ms,
        ))
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    pub fn max_active_seqs(&self) -> u32 {
        self.max_active_seqs
    }

    pub fn max_snapshot_slots(&self) -> u32 {
        self.max_snapshot_slots
    }

    pub fn reset_seq_state(&mut self, seq_slot: u32) -> Result<(), Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_reset_seq_state(self.raw, seq_slot, err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(())
    }

    pub fn save_recurrent_snapshot(
        &mut self,
        seq_slot: u32,
        snap_slot: u32,
        ple_last2: [u32; 2],
    ) -> Result<(), Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_save_recurrent_snapshot(
                self.raw,
                seq_slot,
                snap_slot,
                ple_last2[0],
                ple_last2[1],
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(())
    }

    pub fn restore_recurrent_snapshot(
        &mut self,
        snap_slot: u32,
        seq_slot: u32,
    ) -> Result<[u32; 2], Metal4Error> {
        let mut prev0 = 0u32;
        let mut prev1 = 0u32;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_restore_recurrent_snapshot(
                self.raw,
                snap_slot,
                seq_slot,
                &mut prev0,
                &mut prev1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok([prev0, prev1])
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: Option<&[f32]>,
        compute_logits: bool,
        capture_trace: bool,
    ) -> Result<Q4StepOutput, Metal4Error> {
        let ple_ptr = match ple_embed {
            Some(s) => {
                if s.len() != Q4_HIDDEN_DIM {
                    return Err(Metal4Error::Runtime(format!(
                        "ple_embed length {} != {}",
                        s.len(),
                        Q4_HIDDEN_DIM
                    )));
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        };
        let mut out = Q4StepOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_forward_token(
                self.raw,
                token_id,
                pos,
                seq_slot,
                ple_ptr,
                compute_logits,
                capture_trace,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_paged(
        &mut self,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: Option<&[f32]>,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<Q4StepOutput, Metal4Error> {
        let ple_ptr = match ple_embed {
            Some(s) => {
                if s.len() != Q4_HIDDEN_DIM {
                    return Err(Metal4Error::Runtime(format!(
                        "ple_embed length {} != {}",
                        s.len(),
                        Q4_HIDDEN_DIM
                    )));
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        };
        let mut out = Q4StepOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_forward_token_paged(
                self.raw,
                token_id,
                pos,
                seq_slot,
                ple_ptr,
                page_table.as_ptr(),
                page_table.len() as u32,
                compute_logits,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(out)
    }

    pub fn profile_token(
        &mut self,
        token_id: u32,
        pos: u32,
        seq_slot: u32,
        ple_embed: Option<&[f32]>,
    ) -> Result<Q4StageProfile, Metal4Error> {
        let ple_ptr = match ple_embed {
            Some(s) => {
                if s.len() != Q4_HIDDEN_DIM {
                    return Err(Metal4Error::Runtime(format!(
                        "ple_embed length {} != {}",
                        s.len(),
                        Q4_HIDDEN_DIM
                    )));
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        };
        let mut out = Q4StageProfile::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_profile_token(
                self.raw,
                token_id,
                pos,
                seq_slot,
                ple_ptr,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(out)
    }

    /// Double-buffered pipelined C=1 greedy decode: hides Metal 4 command buffer encoding
    /// behind the previous step's GPU run, writes CPU PLE directly into shared GPU memory,
    /// and resolves the timestamp counter heap once at the end.
    pub fn decode_pipelined<F>(
        &mut self,
        first_token_id: u32,
        start_pos: u32,
        seq_slot: u32,
        out_token_ids: &mut [u32],
        mut ple_gather: F,
    ) -> Result<Q4PipelinedOutput, Metal4Error>
    where
        F: FnMut(u32, &mut [f32]) -> Result<(), Metal4Error>,
    {
        if out_token_ids.is_empty() {
            return Err(Metal4Error::Runtime(
                "decode_pipelined requires at least 1 step".into(),
            ));
        }

        struct PleCtx<'a, F> {
            func: &'a mut F,
            err: Option<Metal4Error>,
        }

        unsafe extern "C" fn trampoline<F>(
            token_id: u32,
            out_ple_2048: *mut f32,
            ctx: *mut std::ffi::c_void,
        ) -> c_int
        where
            F: FnMut(u32, &mut [f32]) -> Result<(), Metal4Error>,
        {
            let ctx = unsafe { &mut *(ctx as *mut PleCtx<'_, F>) };
            let slice = unsafe { std::slice::from_raw_parts_mut(out_ple_2048, Q4_HIDDEN_DIM) };
            match (ctx.func)(token_id, slice) {
                Ok(()) => 0,
                Err(e) => {
                    ctx.err = Some(e);
                    -1
                }
            }
        }

        let mut ctx = PleCtx {
            func: &mut ple_gather,
            err: None,
        };
        let mut stats = Q4PipelinedOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_decode_pipelined(
                self.raw,
                first_token_id,
                start_pos,
                seq_slot,
                out_token_ids.len() as u32,
                Some(trampoline::<F>),
                (&mut ctx as *mut PleCtx<'_, F>).cast::<std::ffi::c_void>(),
                out_token_ids.as_mut_ptr(),
                &mut stats,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if let Some(e) = ctx.err {
            return Err(e);
        }
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(stats)
    }

    pub fn forward_batch(&mut self, req: &Q4BatchRequest<'_>) -> Result<Q4BatchOutput, Metal4Error> {
        let raw_desc = validate_batch_request(req, self.max_seq_len, self.max_active_seqs)?;
        let mut out = Q4BatchOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_forward_batch(
                self.raw,
                &raw_desc,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(out)
    }

    pub fn profile_batch(&mut self, req: &Q4BatchRequest<'_>) -> Result<Q4StageProfile, Metal4Error> {
        let raw_desc = validate_batch_request(req, self.max_seq_len, self.max_active_seqs)?;
        let mut out = Q4StageProfile::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_profile_batch(
                self.raw,
                &raw_desc,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(out)
    }

    pub fn logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(studio_qwen4_logits_ptr(self.raw), Q4_VOCAB_SIZE) }
    }

    pub fn batch_logits(&self, num_logit_tokens: usize) -> &[f32] {
        let n = num_logit_tokens.min(Q4_MAX_LOGIT_TOKENS);
        unsafe {
            std::slice::from_raw_parts(studio_qwen4_batch_logits_ptr(self.raw), n * Q4_VOCAB_SIZE)
        }
    }

    pub fn trace(&self) -> &[f32] {
        unsafe {
            std::slice::from_raw_parts(
                studio_qwen4_trace_ptr(self.raw),
                Q4_TRACE_SLOTS * Q4_HIDDEN_DIM,
            )
        }
    }

    pub fn last_router_topk(&self) -> &[u32] {
        unsafe {
            std::slice::from_raw_parts(
                studio_qwen4_last_router_topk_ptr(self.raw),
                Q4_NUM_LAYERS * Q4_TOP_K,
            )
        }
    }

    pub fn last_indexer_blocks(&self) -> &[u32] {
        unsafe {
            std::slice::from_raw_parts(
                studio_qwen4_last_indexer_blocks_ptr(self.raw),
                Q4_NUM_FULL_LAYERS * Q4_INDEXER_TOP_BLOCKS,
            )
        }
    }
}

impl Drop for Qwen4Metal4Engine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { studio_qwen4_engine_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_memory_budget_invariants() {
        assert_eq!(Q4_KV_BYTES_PER_TOKEN, 20_480); // strict 16-bit BF16 KV = 20 KiB/tok
        assert_eq!(Q4_INDEXER_BYTES_PER_TOKEN, 3_200); // BF16 raw + pooled indexer = 3.125 KiB/tok
        assert_eq!(q4_kv_bytes_for_seq_len(131_072), 2_684_354_560); // 2.50 GiB @ 128k
        assert_eq!(q4_indexer_bytes_for_seq_len(131_072), 419_430_400); // 400.0 MiB @ 128k
        assert_eq!(Q4_KV_BLOCK_SIZE % Q4_INDEXER_COMPRESS_RATIO, 0); // 4 indexer blocks/page
    }

    #[test]
    fn qwen4_gpu_hyper_connection_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_hyper_connection(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "HC test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.passed, 1,
            "HC parity failed: max_err={} cos={}",
            res.max_abs_error, res.cosine_sim
        );
    }

    #[test]
    fn qwen4_gpu_deltanet_step_and_vtiled_prefill_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_deltanet_step_and_prefill(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                32,
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "DeltaNet test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.passed, 1,
            "DeltaNet parity failed: max_err={} cos={}",
            res.max_abs_error, res.cosine_sim
        );
    }

    #[test]
    fn qwen4_gpu_indexer_exact_topk512_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_indexer_topk512(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                1024, // 4,096 tokens -> 1,024 complete 4-token blocks -> select exact top-512
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "Indexer test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.exact_matches, 512,
            "Indexer top-512 mismatch: {}/512, score_err={}",
            res.exact_matches, res.max_abs_error
        );
        assert_eq!(res.passed, 1);
    }

    #[test]
    fn qwen4_gpu_full_attn_dense_and_sparse_parity() {
        // 1. Dense fallback (<= 512 blocks: 300 tokens = 75 blocks)
        let mut res_dense = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc1 = unsafe {
            studio_qwen4_test_full_attn_sparse_and_dense(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                300,
                &mut res_dense,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc1, 0, "Full attn dense test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res_dense.passed, 1,
            "Full attn dense parity failed: max_err={} cos={}",
            res_dense.max_abs_error, res_dense.cosine_sim
        );

        // 2. Sparse top-512 + incomplete tail (2103 tokens = 525 blocks + 3 tail tokens)
        let mut res_sparse = Q4KernelTestResult::default();
        let rc2 = unsafe {
            studio_qwen4_test_full_attn_sparse_and_dense(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                2103,
                &mut res_sparse,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc2, 0, "Full attn sparse test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res_sparse.passed, 1,
            "Full attn sparse parity failed: max_err={} cos={}",
            res_sparse.max_abs_error, res_sparse.cosine_sim
        );
    }

    #[test]
    fn qwen4_gpu_moe_256_and_shared_expert_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_moe_256_and_shared(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "MoE 256 test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.passed, 1,
            "MoE 256 parity failed: ids={}/8 max_err={} cos={}",
            res.exact_matches, res.max_abs_error, res.cosine_sim
        );
    }

    #[test]
    fn qwen4_gpu_ple_block_dilated_conv_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_ple_block(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                16,
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "PLE test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.passed, 1,
            "PLE parity failed: max_err={} cos={}",
            res.max_abs_error, res.cosine_sim
        );
    }

    #[test]
    fn qwen4_gpu_batched_sgmm_and_indexer_pool_parity() {
        let mut res = Q4KernelTestResult::default();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen4_test_batched_sgmm_and_prefill(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                &mut res,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, 0, "Batched SGMM/indexer test failed: {}", cstr_from_buf(&err));
        assert_eq!(
            res.passed, 1,
            "Batched SGMM/indexer parity failed: max_err={} cos={}",
            res.max_abs_error, res.cosine_sim
        );
    }

    #[test]
    fn qwen4_batch_request_validation_enforces_sparse_slots_and_bounds() {
        let toks = [10u32, 20u32];
        let pos = [0u32, 17u32];
        let seqs_sparse = [1u32, 3u32];
        let logits = [0u32, 1u32];
        let pts = [0u32, 1u32, 2u32, 3u32]; // 2 seqs * stride 2

        // Valid sparse continuous-batching slots [1, 3]
        let ok_sparse = Q4BatchRequest {
            token_ids: &toks,
            positions: &pos,
            seq_ids: &seqs_sparse,
            logit_indices: &logits,
            seq_page_tables: &pts,
            page_table_seq_slots: Some(&[1, 3]),
            num_seqs: 2,
            page_table_stride: 2,
            is_single_seq_prefill: false,
            ple_embeds: None,
        };
        assert!(validate_batch_request(&ok_sparse, 1024, 4).is_ok());

        // Missing page_table_seq_slots when seq_ids uses slot 3 > num_seqs must fail!
        let bad_unmapped = Q4BatchRequest {
            page_table_seq_slots: None,
            ..ok_sparse
        };
        assert!(validate_batch_request(&bad_unmapped, 1024, 4).is_err());

        // Short page table slice must fail!
        let bad_short_pt = Q4BatchRequest {
            seq_page_tables: &pts[..3],
            ..ok_sparse
        };
        assert!(validate_batch_request(&bad_short_pt, 1024, 4).is_err());

        // Out-of-bounds logit_indices must fail!
        let bad_logit = Q4BatchRequest {
            logit_indices: &[2],
            ..ok_sparse
        };
        assert!(validate_batch_request(&bad_logit, 1024, 4).is_err());

        // Position page index >= page_table_stride must fail!
        let bad_pos_stride = Q4BatchRequest {
            positions: &[0, 32],
            ..ok_sparse
        };
        assert!(validate_batch_request(&bad_pos_stride, 1024, 4).is_err());

        // Duplicate sparse slots must fail!
        let bad_dup_slot = Q4BatchRequest {
            page_table_seq_slots: Some(&[1, 1]),
            ..ok_sparse
        };
        assert!(validate_batch_request(&bad_dup_slot, 1024, 4).is_err());
    }
}
