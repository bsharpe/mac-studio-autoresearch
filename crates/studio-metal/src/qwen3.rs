use crate::{EXPECTED_HW_MODEL, METALLIB_BYTES, Metal4Error, cstr_from_buf, read_sysctl};
use serde::Serialize;
use std::os::raw::{c_char, c_int};

pub const Q3_NUM_LAYERS: usize = 48;
pub const Q3_TRACE_SLOTS: usize = 8;
pub const Q3_HIDDEN_DIM: usize = 2048;
pub const Q3_VOCAB_SIZE: usize = 151_936;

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

    fn studio_qwen3_logits_ptr(engine: *const StudioQwen3Engine) -> *const f32;
    fn studio_qwen3_trace_ptr(engine: *const StudioQwen3Engine) -> *const f32;
}

pub struct WeightArena {
    raw: *mut StudioWeightArena,
    host_ptr: *mut u8,
    gpu_addr: u64,
    len: usize,
}

// Safety: Metal shared buffer is backed by coherent unified memory; callers synchronize access.
unsafe impl Send for WeightArena {}

impl WeightArena {
    pub fn alloc(total_bytes: usize) -> Result<Self, Metal4Error> {
        let hw_model = read_sysctl("hw.model");
        if hw_model != EXPECTED_HW_MODEL {
            return Err(Metal4Error::HardwareMismatch {
                expected: EXPECTED_HW_MODEL.to_string(),
                actual: hw_model,
            });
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
            raw,
            host_ptr,
            gpu_addr,
            len: total_bytes,
        })
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    pub fn gpu_addr(&self) -> u64 {
        self.gpu_addr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for WeightArena {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { studio_weight_arena_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct Qwen3Metal4Engine {
    raw: *mut StudioQwen3Engine,
    // Keep weight arena alive for the full lifetime of the engine.
    _arena: WeightArena,
    max_seq_len: u32,
}

impl Qwen3Metal4Engine {
    pub fn new(
        arena: WeightArena,
        addrs: &Q3ModelAddrs,
        max_seq_len: u32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let raw = unsafe {
            studio_qwen3_engine_create(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                arena.raw,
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
        })
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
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

    pub fn logits(&self) -> &[f32] {
        unsafe {
            let ptr = studio_qwen3_logits_ptr(self.raw);
            std::slice::from_raw_parts(ptr, Q3_VOCAB_SIZE)
        }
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
