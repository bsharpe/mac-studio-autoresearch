use crate::{METALLIB_BYTES, Metal4Error, cstr_from_buf, require_working_set_fit};
use serde::Serialize;
use std::os::raw::{c_char, c_int};
use std::sync::Arc;

pub const Q3_NUM_LAYERS: usize = 48;
pub const Q3_TRACE_SLOTS: usize = 8;
pub const Q3_HIDDEN_DIM: usize = 2048;
pub const Q3_VOCAB_SIZE: usize = 151_936;
pub const Q3_KV_BLOCK_SIZE: usize = 16;
pub const Q3_MAX_BATCH_TOKENS: usize = 1024;
pub const Q3_MAX_BATCH_SEQS: usize = 16;
pub const Q3_MAX_LOGIT_TOKENS: usize = 64;
/// Strict 16-bit unquantized BF16 K+V bytes per token: 48 layers * 4 KV heads * 128 dim * 2 (K+V) * 2 B.
pub const Q3_KV_BYTES_PER_TOKEN: u64 = (Q3_NUM_LAYERS as u64) * 4 * 128 * 2 * 2;
/// Conservative GPU activation/batch scratch overhead (256 MiB for B<=1024, C<=16).
pub const Q3_SCRATCH_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;

pub fn q3_kv_bytes_for_seq_len(max_seq_len: u32) -> u64 {
    let bs = Q3_KV_BLOCK_SIZE as u64;
    let aligned = ((max_seq_len as u64) + bs - 1) & !(bs - 1);
    aligned * Q3_KV_BYTES_PER_TOKEN
}

#[repr(C)]
struct StudioWeightArena {
    _private: [u8; 0],
}

#[repr(C)]
struct StudioQwen3Engine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q3QuantTensorAddrs {
    pub weight: u64,
    pub scales: u64,
    pub biases: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q3LayerAddrs {
    pub input_layernorm: u64,
    pub q_proj: Q3QuantTensorAddrs,
    pub k_proj: Q3QuantTensorAddrs,
    pub v_proj: Q3QuantTensorAddrs,
    pub o_proj: Q3QuantTensorAddrs,
    pub q_norm: u64,
    pub k_norm: u64,
    pub post_attention_layernorm: u64,
    pub router_gate: Q3QuantTensorAddrs,
    pub moe_gate_proj: Q3QuantTensorAddrs,
    pub moe_up_proj: Q3QuantTensorAddrs,
    pub moe_down_proj: Q3QuantTensorAddrs,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q3ModelAddrs {
    pub embed_tokens: Q3QuantTensorAddrs,
    pub final_norm: u64,
    pub lm_head: Q3QuantTensorAddrs,
    pub layers: [Q3LayerAddrs; Q3_NUM_LAYERS],
}

impl Default for Q3ModelAddrs {
    fn default() -> Self {
        Self {
            embed_tokens: Q3QuantTensorAddrs::default(),
            final_norm: 0,
            lm_head: Q3QuantTensorAddrs::default(),
            layers: [Q3LayerAddrs::default(); Q3_NUM_LAYERS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Q3StepOutput {
    pub next_token_id: u32,
    pub gpu_feedback_ms: f64,
    pub host_wall_ms: f64,
    pub counter_delta_ticks: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Q3StageProfile {
    pub total_gpu_ms: f64,
    pub embed_ms: f64,
    pub rms_norm_ms: f64,
    pub qkv_proj_ms: f64,
    pub qk_rope_kv_ms: f64,
    pub gqa_attn_ms: f64,
    pub o_proj_ms: f64,
    pub router_q8_ms: f64,
    pub moe_gate_up_ms: f64,
    pub moe_down_ms: f64,
    pub lm_head_ms: f64,
    pub argmax_ms: f64,
    pub accounted_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct Q3PipelinedOutput {
    pub gpu_total_ms: f64,
    pub host_wall_ms: f64,
    pub tokens_generated: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q3SampleConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub rep_penalty: f32,
    pub rng_seed: u64,
    pub use_sampling: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q3ShardSlice {
    pub ptr: *const u8,
    pub len: usize,
}

pub const Q3_PACK_COPY: u32 = 0;
pub const Q3_PACK_INTERLEAVE_SB2: u32 = 1;
pub const Q3_PACK_INTERLEAVE_ROWS: u32 = 2;
pub const Q3_PACK_INTERLEAVE_ROWS_SB2: u32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Q3PackOp {
    pub kind: u32,
    pub shard0: u32,
    pub shard1: u32,
    pub shard2: u32,
    pub shard3: u32,
    pub param0: u32,
    pub param1: u32,
    pub _pad: u32,
    pub src_off0: u64,
    pub src_off1: u64,
    pub src_off2: u64,
    pub src_off3: u64,
    pub dst_off: u64,
    pub len_or_count: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Q3BatchDescRaw {
    batch_size: u32,
    num_seqs: u32,
    num_logit_tokens: u32,
    is_single_seq_prefill: bool,
    token_ids: *const u32,
    positions: *const u32,
    seq_ids: *const u32,
    logit_indices: *const u32,
    seq_page_tables: *const u32,
    page_table_stride: u32,
}

fn serialize_u32_array<S: serde::Serializer>(arr: &[u32], s: S) -> Result<S::Ok, S::Error> {
    arr.serialize(s)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Q3BatchOutput {
    pub gpu_ms: f64,
    pub host_wall_ms: f64,
    #[serde(serialize_with = "serialize_u32_array")]
    pub next_token_ids: [u32; Q3_MAX_LOGIT_TOKENS],
}

impl Default for Q3BatchOutput {
    fn default() -> Self {
        Self {
            gpu_ms: 0.0,
            host_wall_ms: 0.0,
            next_token_ids: [0; Q3_MAX_LOGIT_TOKENS],
        }
    }
}

unsafe extern "C" {
    fn studio_weight_arena_alloc(
        total_bytes: usize,
        out_host_ptr: *mut *mut u8,
        out_gpu_addr: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioWeightArena;

    fn studio_weight_arena_free(arena: *mut StudioWeightArena);

    fn studio_qwen3_engine_create(
        metallib_bytes: *const u8,
        metallib_len: usize,
        arena: *mut StudioWeightArena,
        addrs: *const Q3ModelAddrs,
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioQwen3Engine;

    fn studio_qwen3_engine_create_and_gpu_pack(
        metallib_bytes: *const u8,
        metallib_len: usize,
        arena: *mut StudioWeightArena,
        addrs: *const Q3ModelAddrs,
        shards: *const Q3ShardSlice,
        num_shards: u32,
        ops: *const Q3PackOp,
        num_ops: u32,
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
        out_gpu_pack_ms: *mut f64,
        out_engine_init_ms: *mut f64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioQwen3Engine;

    fn studio_qwen3_engine_destroy(engine: *mut StudioQwen3Engine);

    fn studio_qwen3_forward_token(
        engine: *mut StudioQwen3Engine,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        capture_trace: bool,
        out_step: *mut Q3StepOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_forward_token_paged(
        engine: *mut StudioQwen3Engine,
        token_id: u32,
        pos: u32,
        page_table: *const u32,
        page_table_len: u32,
        compute_logits: bool,
        out_step: *mut Q3StepOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_profile_token(
        engine: *mut StudioQwen3Engine,
        token_id: u32,
        pos: u32,
        out_profile: *mut Q3StageProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_decode_pipelined(
        engine: *mut StudioQwen3Engine,
        first_token_id: u32,
        start_pos: u32,
        num_steps: u32,
        out_token_ids: *mut u32,
        out_stats: *mut Q3PipelinedOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_set_recent_tokens(
        engine: *mut StudioQwen3Engine,
        tokens: *const u32,
        count: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_submit_token_paged_sampled_async(
        engine: *mut StudioQwen3Engine,
        slot: u32,
        use_gpu_prev_token: bool,
        cpu_token_id: u32,
        pos: u32,
        page_table: *const u32,
        page_table_len: u32,
        sample_cfg: *const Q3SampleConfig,
        out_event_val: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_wait_token_paged(
        engine: *mut StudioQwen3Engine,
        slot: u32,
        event_val: u64,
        out_token_id: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_forward_batch(
        engine: *mut StudioQwen3Engine,
        desc: *const Q3BatchDescRaw,
        out_batch: *mut Q3BatchOutput,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_profile_batch(
        engine: *mut StudioQwen3Engine,
        desc: *const Q3BatchDescRaw,
        out_profile: *mut Q3StageProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_submit_decode_batch_async(
        engine: *mut StudioQwen3Engine,
        slot: u32,
        use_gpu_prev_tokens: bool,
        desc: *const Q3BatchDescRaw,
        out_event_val: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_wait_decode_batch(
        engine: *mut StudioQwen3Engine,
        slot: u32,
        event_val: u64,
        num_logits: u32,
        out_token_ids: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_logits_ptr(engine: *const StudioQwen3Engine) -> *const f32;
    fn studio_qwen3_batch_logits_ptr(engine: *const StudioQwen3Engine) -> *const f32;
    fn studio_qwen3_trace_ptr(engine: *const StudioQwen3Engine) -> *const f32;
}

struct WeightArenaInner {
    raw: *mut StudioWeightArena,
    host_ptr: *mut u8,
    gpu_addr: u64,
    len: usize,
}

// Safety: Metal shared buffer is backed by coherent unified memory; callers synchronize access.
unsafe impl Send for WeightArenaInner {}
unsafe impl Sync for WeightArenaInner {}

impl Drop for WeightArenaInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { studio_weight_arena_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

#[derive(Clone)]
pub struct WeightArena {
    inner: Arc<WeightArenaInner>,
}

impl WeightArena {
    pub fn alloc(total_bytes: usize) -> Result<Self, Metal4Error> {
        let aligned_len = ((total_bytes as u64) + 16_383) & !16_383;
        let info = require_working_set_fit(aligned_len, "model weight arena")?;
        if aligned_len > info.max_buffer_length_bytes {
            return Err(Metal4Error::Runtime(format!(
                "weight arena ({:.2} GiB) exceeds device maxBufferLength ({:.2} GiB) on {} ({})",
                (aligned_len as f64) / (1024.0 * 1024.0 * 1024.0),
                (info.max_buffer_length_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                info.device_name,
                info.hw_model
            )));
        }
        let mut host_ptr: *mut u8 = std::ptr::null_mut();
        let mut gpu_addr: u64 = 0;
        let mut err_buf = [0 as c_char; 512];
        let raw = unsafe {
            studio_weight_arena_alloc(
                total_bytes,
                &mut host_ptr,
                &mut gpu_addr,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(Self {
            inner: Arc::new(WeightArenaInner {
                raw,
                host_ptr,
                gpu_addr,
                len: total_bytes,
            }),
        })
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.inner.host_ptr
    }

    pub fn gpu_addr(&self) -> u64 {
        self.inner.gpu_addr
    }

    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub(crate) fn raw_ptr(&self) -> *mut std::ffi::c_void {
        self.inner.raw as *mut std::ffi::c_void
    }
}

pub struct Qwen3Metal4Engine {
    raw: *mut StudioQwen3Engine,
    // Keep weight arena alive for the full lifetime of the engine.
    _arena: WeightArena,
    max_seq_len: u32,
    scratch_flat_pt: Vec<u32>,
}

// Safety: Qwen3Metal4Engine owns its Metal 4 queue/buffers exclusively and is moved to one scheduler thread.
unsafe impl Send for Qwen3Metal4Engine {}

impl Qwen3Metal4Engine {
    fn check_kv_and_scratch_fit(max_seq_len: u32) -> Result<(), Metal4Error> {
        let kv_bytes = q3_kv_bytes_for_seq_len(max_seq_len);
        let kv_half_bytes = kv_bytes / 2;
        let info = require_working_set_fit(
            kv_bytes + Q3_SCRATCH_OVERHEAD_BYTES,
            &format!("BF16 KV cache ({max_seq_len} ctx) + scratch"),
        )?;
        if kv_half_bytes > info.max_buffer_length_bytes {
            return Err(Metal4Error::Runtime(format!(
                "BF16 KV buffer ({:.2} GiB each for K/V at {} ctx) exceeds device maxBufferLength ({:.2} GiB) on {} ({})",
                (kv_half_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                max_seq_len,
                (info.max_buffer_length_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                info.device_name,
                info.hw_model
            )));
        }
        Ok(())
    }

    pub fn new(
        arena: WeightArena,
        addrs: &Q3ModelAddrs,
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, Metal4Error> {
        Self::check_kv_and_scratch_fit(max_seq_len)?;
        let mut err_buf = [0 as c_char; 512];
        let raw = unsafe {
            studio_qwen3_engine_create(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                arena.inner.raw,
                addrs as *const Q3ModelAddrs,
                max_seq_len,
                rms_eps,
                rope_theta,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(Self {
            raw,
            _arena: arena,
            max_seq_len,
            scratch_flat_pt: Vec::new(),
        })
    }

    /// Zero-copy wraps mmap'd shards via `newBufferWithBytesNoCopy`, packs all model weights on the
    /// Apple GPU asynchronously while building all 47 Metal PSOs in parallel on CPU.
    pub fn new_with_gpu_pack(
        arena: WeightArena,
        addrs: &Q3ModelAddrs,
        shards: &[Q3ShardSlice],
        ops: &[Q3PackOp],
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<(Self, f64, f64), Metal4Error> {
        Self::check_kv_and_scratch_fit(max_seq_len)?;
        let mut err_buf = [0 as c_char; 512];
        let mut gpu_pack_ms = 0.0f64;
        let mut engine_init_ms = 0.0f64;
        let raw = unsafe {
            studio_qwen3_engine_create_and_gpu_pack(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                arena.inner.raw,
                addrs as *const Q3ModelAddrs,
                shards.as_ptr(),
                shards.len() as u32,
                ops.as_ptr(),
                ops.len() as u32,
                max_seq_len,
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
                max_seq_len,
                scratch_flat_pt: Vec::new(),
            },
            gpu_pack_ms,
            engine_init_ms,
        ))
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    pub fn num_kv_blocks(&self) -> usize {
        (self.max_seq_len as usize) / Q3_KV_BLOCK_SIZE
    }

    pub fn forward_token_paged(
        &mut self,
        token_id: u32,
        pos: u32,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<Q3StepOutput, Metal4Error> {
        let mut out = Q3StepOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_forward_token_paged(
                self.raw,
                token_id,
                pos,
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

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: u32,
        compute_logits: bool,
        capture_trace: bool,
    ) -> Result<Q3StepOutput, Metal4Error> {
        let mut out = Q3StepOutput {
            next_token_id: 0,
            gpu_feedback_ms: 0.0,
            host_wall_ms: 0.0,
            counter_delta_ticks: 0,
        };
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_forward_token(
                self.raw,
                token_id,
                pos,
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

    pub fn profile_token(
        &mut self,
        token_id: u32,
        pos: u32,
    ) -> Result<Q3StageProfile, Metal4Error> {
        let mut prof = Q3StageProfile::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_profile_token(
                self.raw,
                token_id,
                pos,
                &mut prof,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(prof)
    }

    pub fn decode_pipelined(
        &mut self,
        first_token_id: u32,
        start_pos: u32,
        num_steps: u32,
    ) -> Result<(Vec<u32>, Q3PipelinedOutput), Metal4Error> {
        let mut tokens = vec![0u32; num_steps as usize];
        let mut stats = Q3PipelinedOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_decode_pipelined(
                self.raw,
                first_token_id,
                start_pos,
                num_steps,
                tokens.as_mut_ptr(),
                &mut stats,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok((tokens, stats))
    }

    pub fn set_recent_tokens(&mut self, tokens: &[u32]) -> Result<(), Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_set_recent_tokens(
                self.raw,
                tokens.as_ptr(),
                tokens.len() as u32,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(())
    }

    pub fn submit_token_paged_sampled_async(
        &mut self,
        slot: u32,
        use_gpu_prev_token: bool,
        cpu_token_id: u32,
        pos: u32,
        page_table: &[u32],
        sample_cfg: Option<&Q3SampleConfig>,
    ) -> Result<u64, Metal4Error> {
        let mut ev = 0u64;
        let mut err_buf = [0 as c_char; 512];
        let cfg_ptr = match sample_cfg {
            Some(c) => c as *const Q3SampleConfig,
            None => std::ptr::null(),
        };
        let rc = unsafe {
            studio_qwen3_submit_token_paged_sampled_async(
                self.raw,
                slot,
                use_gpu_prev_token,
                cpu_token_id,
                pos,
                page_table.as_ptr(),
                page_table.len() as u32,
                cfg_ptr,
                &mut ev,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(ev)
    }

    pub fn submit_token_paged_async(
        &mut self,
        slot: u32,
        use_gpu_prev_token: bool,
        cpu_token_id: u32,
        pos: u32,
        page_table: &[u32],
    ) -> Result<u64, Metal4Error> {
        self.submit_token_paged_sampled_async(
            slot,
            use_gpu_prev_token,
            cpu_token_id,
            pos,
            page_table,
            None,
        )
    }

    pub fn wait_token_paged(&mut self, slot: u32, event_val: u64) -> Result<u32, Metal4Error> {
        let mut tok = 0u32;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_wait_token_paged(
                self.raw,
                slot,
                event_val,
                &mut tok,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(tok)
    }

    pub fn logits(&self) -> &[f32] {
        unsafe {
            let ptr = studio_qwen3_logits_ptr(self.raw);
            std::slice::from_raw_parts(ptr, Q3_VOCAB_SIZE)
        }
    }

    /// Runs a batched single-sequence verification pass (`B = 2..=16` consecutive tokens
    /// `[cur_tok, draft_0, ..., draft_{K-1}]` at `start_pos..start_pos+B`) inside ONE Metal 4
    /// command buffer, returning GPU argmax predictions (and full logits via `batch_logits(i)`)
    /// for ALL `B` positions. Used for lossless speculative decoding (PLD & draft-model).
    pub fn verify_tokens_paged(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        page_table: &[u32],
    ) -> Result<Q3BatchOutput, Metal4Error> {
        let b = tokens.len();
        if b < 2 || b > Q3_MAX_LOGIT_TOKENS {
            return Err(Metal4Error::Runtime(format!(
                "verify_tokens_paged requires 2..={} tokens, got {}",
                Q3_MAX_LOGIT_TOKENS, b
            )));
        }
        let mut positions = [0u32; Q3_MAX_LOGIT_TOKENS];
        let seq_ids = [0u32; Q3_MAX_LOGIT_TOKENS];
        let mut logit_indices = [0u32; Q3_MAX_LOGIT_TOKENS];
        for i in 0..b {
            positions[i] = start_pos + (i as u32);
            logit_indices[i] = i as u32;
        }
        let desc = Q3BatchDescRaw {
            batch_size: b as u32,
            num_seqs: 1,
            num_logit_tokens: b as u32,
            is_single_seq_prefill: true,
            token_ids: tokens.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_indices.as_ptr(),
            seq_page_tables: page_table.as_ptr(),
            page_table_stride: page_table.len() as u32,
        };
        let mut out = Q3BatchOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_forward_batch(
                self.raw,
                &desc,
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

    pub fn profile_batch_prefill(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        page_table: &[u32],
        compute_last_logits: bool,
    ) -> Result<Q3StageProfile, Metal4Error> {
        let b = tokens.len();
        let positions: Vec<u32> = (0..b as u32).map(|i| start_pos + i).collect();
        let seq_ids = vec![0u32; b];
        let logit_idx = [(b - 1) as u32];
        let desc = Q3BatchDescRaw {
            batch_size: b as u32,
            num_seqs: 1,
            num_logit_tokens: if compute_last_logits { 1 } else { 0 },
            is_single_seq_prefill: true,
            token_ids: tokens.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_idx.as_ptr(),
            seq_page_tables: page_table.as_ptr(),
            page_table_stride: page_table.len() as u32,
        };
        let mut prof = Q3StageProfile::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_profile_batch(self.raw, &desc, &mut prof, err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(prof)
    }

    pub fn profile_batch_decode(
        &mut self,
        token_ids: &[u32],
        positions: &[u32],
        page_tables: &[&[u32]],
    ) -> Result<Q3StageProfile, Metal4Error> {
        let c = token_ids.len();
        let stride = page_tables.iter().map(|pt| pt.len()).max().unwrap_or(1).max(1);
        let mut flat_pt = vec![0u32; c * stride];
        let seq_ids: Vec<u32> = (0..c as u32).collect();
        let logit_indices: Vec<u32> = (0..c as u32).collect();
        for (i, pt) in page_tables.iter().enumerate() {
            flat_pt[i * stride..i * stride + pt.len()].copy_from_slice(pt);
        }
        let desc = Q3BatchDescRaw {
            batch_size: c as u32,
            num_seqs: c as u32,
            num_logit_tokens: c as u32,
            is_single_seq_prefill: false,
            token_ids: token_ids.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_indices.as_ptr(),
            seq_page_tables: flat_pt.as_ptr(),
            page_table_stride: stride as u32,
        };
        let mut prof = Q3StageProfile::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_profile_batch(self.raw, &desc, &mut prof, err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(prof)
    }

    pub fn batch_logits(&self, slot: usize) -> &[f32] {
        assert!(slot < Q3_MAX_LOGIT_TOKENS, "batch logit slot out of range");
        unsafe {
            let ptr = studio_qwen3_batch_logits_ptr(self.raw).add(slot * Q3_VOCAB_SIZE);
            std::slice::from_raw_parts(ptr, Q3_VOCAB_SIZE)
        }
    }

    /// Runs a batched chunked prefill (`B <= 128`) for a single sequence over paged BF16 KV blocks.
    pub fn prefill_chunk_paged(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        page_table: &[u32],
        compute_last_logits: bool,
    ) -> Result<Q3BatchOutput, Metal4Error> {
        if tokens.is_empty() || tokens.len() > Q3_MAX_BATCH_TOKENS {
            return Err(Metal4Error::Runtime(format!(
                "prefill_chunk_paged expects 1..={Q3_MAX_BATCH_TOKENS} tokens, got {}",
                tokens.len()
            )));
        }
        let b = tokens.len();
        let positions: Vec<u32> = (0..b as u32).map(|i| start_pos + i).collect();
        let seq_ids = vec![0u32; b];
        let logit_idx = [(b - 1) as u32];
        let desc = Q3BatchDescRaw {
            batch_size: b as u32,
            num_seqs: 1,
            num_logit_tokens: if compute_last_logits { 1 } else { 0 },
            is_single_seq_prefill: true,
            token_ids: tokens.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_idx.as_ptr(),
            seq_page_tables: page_table.as_ptr(),
            page_table_stride: page_table.len() as u32,
        };
        let mut out = Q3BatchOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_forward_batch(
                self.raw,
                &desc,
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

    /// Runs a concurrent batched decode step across `C = 1..=16` independent sequences over paged BF16 KV!
    pub fn decode_batch_paged(
        &mut self,
        token_ids: &[u32],
        positions: &[u32],
        page_tables: &[&[u32]],
    ) -> Result<Q3BatchOutput, Metal4Error> {
        let c = token_ids.len();
        if c == 0 || c > Q3_MAX_BATCH_SEQS || positions.len() != c || page_tables.len() != c {
            return Err(Metal4Error::Runtime(
                "invalid arguments to decode_batch_paged".into(),
            ));
        }
        let stride = page_tables.iter().map(|pt| pt.len()).max().unwrap_or(1).max(1);
        self.scratch_flat_pt.clear();
        self.scratch_flat_pt.resize(c * stride, 0);
        let mut seq_ids = [0u32; Q3_MAX_BATCH_SEQS];
        let mut logit_indices = [0u32; Q3_MAX_BATCH_SEQS];
        for (i, pt) in page_tables.iter().enumerate() {
            self.scratch_flat_pt[i * stride..i * stride + pt.len()].copy_from_slice(pt);
            seq_ids[i] = i as u32;
            logit_indices[i] = i as u32;
        }
        let desc = Q3BatchDescRaw {
            batch_size: c as u32,
            num_seqs: c as u32,
            num_logit_tokens: c as u32,
            is_single_seq_prefill: false,
            token_ids: token_ids.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_indices.as_ptr(),
            seq_page_tables: self.scratch_flat_pt.as_ptr(),
            page_table_stride: stride as u32,
        };
        let mut out = Q3BatchOutput::default();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_forward_batch(
                self.raw,
                &desc,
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

    /// Submits a concurrent multi-sequence greedy decode batch (`C = 2..=16`) asynchronously into
    /// double-buffered slot `0` or `1`. When `use_gpu_prev_tokens` is true, chains directly from
    /// the alternate slot's GPU `batchArgmax` output via a queue barrier (zero CPU-GPU bubble!).
    pub fn submit_decode_batch_async(
        &mut self,
        slot: u32,
        use_gpu_prev_tokens: bool,
        token_ids: &[u32],
        positions: &[u32],
        page_tables: &[&[u32]],
    ) -> Result<u64, Metal4Error> {
        let c = positions.len();
        if c == 0
            || c > Q3_MAX_BATCH_SEQS
            || page_tables.len() != c
            || (!use_gpu_prev_tokens && token_ids.len() != c)
        {
            return Err(Metal4Error::Runtime(
                "invalid arguments to submit_decode_batch_async".into(),
            ));
        }
        let stride = page_tables.iter().map(|pt| pt.len()).max().unwrap_or(1).max(1);
        self.scratch_flat_pt.clear();
        self.scratch_flat_pt.resize(c * stride, 0);
        let mut seq_ids = [0u32; Q3_MAX_BATCH_SEQS];
        let mut logit_indices = [0u32; Q3_MAX_BATCH_SEQS];
        for (i, pt) in page_tables.iter().enumerate() {
            self.scratch_flat_pt[i * stride..i * stride + pt.len()].copy_from_slice(pt);
            seq_ids[i] = i as u32;
            logit_indices[i] = i as u32;
        }
        let desc = Q3BatchDescRaw {
            batch_size: c as u32,
            num_seqs: c as u32,
            num_logit_tokens: c as u32,
            is_single_seq_prefill: false,
            token_ids: if use_gpu_prev_tokens {
                std::ptr::null()
            } else {
                token_ids.as_ptr()
            },
            positions: positions.as_ptr(),
            seq_ids: seq_ids.as_ptr(),
            logit_indices: logit_indices.as_ptr(),
            seq_page_tables: self.scratch_flat_pt.as_ptr(),
            page_table_stride: stride as u32,
        };
        let mut ev = 0u64;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_submit_decode_batch_async(
                self.raw,
                slot,
                use_gpu_prev_tokens,
                &desc,
                &mut ev,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(ev)
    }

    pub fn wait_decode_batch(
        &mut self,
        slot: u32,
        event_val: u64,
        num_seqs: usize,
    ) -> Result<[u32; Q3_MAX_BATCH_SEQS], Metal4Error> {
        let mut toks = [0u32; Q3_MAX_BATCH_SEQS];
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_wait_decode_batch(
                self.raw,
                slot,
                event_val,
                num_seqs as u32,
                toks.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(toks)
    }

    /// Returns 8 trace slots (`embed`, `layer_0`, `layer_1`, `layer_11`, `layer_23`, `layer_35`, `layer_47`, `final_norm`),
    /// each of length `Q3_HIDDEN_DIM` (2048).
    pub fn trace_slots(&self) -> &[[f32; Q3_HIDDEN_DIM]; Q3_TRACE_SLOTS] {
        unsafe {
            let ptr = studio_qwen3_trace_ptr(self.raw) as *const [[f32; Q3_HIDDEN_DIM]; Q3_TRACE_SLOTS];
            &*ptr
        }
    }
}

impl Drop for Qwen3Metal4Engine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { studio_qwen3_engine_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
