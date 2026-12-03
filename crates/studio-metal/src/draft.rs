use crate::qwen3::{Q3PackOp, Q3QuantTensorAddrs, Q3ShardSlice, WeightArena};
use crate::{METALLIB_BYTES, Metal4Error, cstr_from_buf, require_working_set_fit};
use std::os::raw::{c_char, c_int};

pub const QD_NUM_LAYERS: usize = 28;
pub const QD_HIDDEN_DIM: usize = 1024;
pub const QD_INTER_DIM: usize = 3072;
pub const QD_VOCAB_SIZE: usize = 151_936;
pub const QD_MAX_DRAFT_K: usize = 16;
pub const QD_DEFAULT_MAX_SEQ_LEN: u32 = 32_768;
/// Strict 16-bit unquantized BF16 K+V bytes per token: 28 layers * 8 KV heads * 128 dim * 2 (K+V) * 2 B.
pub const QD_KV_BYTES_PER_TOKEN: u64 = (QD_NUM_LAYERS as u64) * 8 * 128 * 2 * 2;
pub const QD_SCRATCH_OVERHEAD_BYTES: u64 = 32 * 1024 * 1024;

pub fn qd_kv_bytes_for_seq_len(max_seq_len: u32) -> u64 {
    (max_seq_len as u64) * QD_KV_BYTES_PER_TOKEN
}

#[repr(C)]
struct StudioQwen3DraftEngine {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QdLayerAddrs {
    pub input_layernorm: u64,
    pub qkv_proj: Q3QuantTensorAddrs,
    pub o_proj: Q3QuantTensorAddrs,
    pub q_norm: u64,
    pub k_norm: u64,
    pub post_attention_layernorm: u64,
    pub gate_up_proj: Q3QuantTensorAddrs,
    pub down_proj: Q3QuantTensorAddrs,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdModelAddrs {
    pub embed_tokens: Q3QuantTensorAddrs,
    pub final_norm: u64,
    pub lm_head: Q3QuantTensorAddrs,
    pub layers: [QdLayerAddrs; QD_NUM_LAYERS],
}

impl Default for QdModelAddrs {
    fn default() -> Self {
        Self {
            embed_tokens: Q3QuantTensorAddrs::default(),
            final_norm: 0,
            lm_head: Q3QuantTensorAddrs::default(),
            layers: [QdLayerAddrs::default(); QD_NUM_LAYERS],
        }
    }
}

unsafe extern "C" {
    fn studio_qwen3_draft_create_and_gpu_pack(
        metallib_bytes: *const u8,
        metallib_len: usize,
        arena: *mut std::ffi::c_void,
        addrs: *const QdModelAddrs,
        shards: *const Q3ShardSlice,
        num_shards: u32,
        ops: *const Q3PackOp,
        num_ops: u32,
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioQwen3DraftEngine;

    fn studio_qwen3_draft_destroy(engine: *mut StudioQwen3DraftEngine);

    fn studio_qwen3_draft_prefill(
        engine: *mut StudioQwen3DraftEngine,
        tokens: *const u32,
        count: u32,
        start_pos: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_qwen3_draft_generate_k(
        engine: *mut StudioQwen3DraftEngine,
        first_token: u32,
        start_pos: u32,
        k: u32,
        out_draft_tokens: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;
}

pub struct Qwen3DraftEngine {
    raw: *mut StudioQwen3DraftEngine,
    _arena: WeightArena,
    max_seq_len: u32,
}

// Safety: Qwen3DraftEngine owns its Metal 4 queue/buffers exclusively and is moved to the scheduler thread.
unsafe impl Send for Qwen3DraftEngine {}

impl Qwen3DraftEngine {
    pub fn new_with_gpu_pack(
        arena: WeightArena,
        addrs: &QdModelAddrs,
        shards: &[Q3ShardSlice],
        ops: &[Q3PackOp],
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, Metal4Error> {
        let kv_bytes = qd_kv_bytes_for_seq_len(max_seq_len);
        require_working_set_fit(
            kv_bytes + QD_SCRATCH_OVERHEAD_BYTES,
            &format!("draft BF16 KV cache ({max_seq_len} ctx) + scratch"),
        )?;
        let mut err_buf = [0 as c_char; 512];
        let raw = unsafe {
            studio_qwen3_draft_create_and_gpu_pack(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                arena.raw_ptr(),
                addrs as *const QdModelAddrs,
                shards.as_ptr(),
                shards.len() as u32,
                ops.as_ptr(),
                ops.len() as u32,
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
        })
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    /// Advances the draft model's strict 16-bit BF16 KV cache over `tokens` starting at `start_pos`.
    pub fn prefill_tokens(&mut self, tokens: &[u32], start_pos: u32) -> Result<(), Metal4Error> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_draft_prefill(
                self.raw,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(())
    }

    /// Runs `k` GPU-chained greedy draft steps starting from `first_token` at `start_pos` inside
    /// ONE Metal 4 command buffer, returning `k` proposed draft token IDs.
    pub fn draft_k(
        &mut self,
        first_token: u32,
        start_pos: u32,
        k: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), Metal4Error> {
        let k_clamped = k.min(QD_MAX_DRAFT_K);
        out.clear();
        if k_clamped == 0 {
            return Ok(());
        }
        out.resize(k_clamped, 0u32);
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            studio_qwen3_draft_generate_k(
                self.raw,
                first_token,
                start_pos,
                k_clamped as u32,
                out.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            out.clear();
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(())
    }
}

impl Drop for Qwen3DraftEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { studio_qwen3_draft_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
