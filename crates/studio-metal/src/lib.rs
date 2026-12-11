pub mod draft;
pub mod qwen3;
pub mod qwen4;

use serde::Serialize;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::process::Command;
use thiserror::Error;

pub(crate) const METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/studio_kernels.metallib"));

pub const REFERENCE_HW_MODEL: &str = "Mac16,9";
pub const PEAK_UNIFIED_BW_GBPS: f64 = 546.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[repr(C)]
struct StudioMetal4Context {
    _private: [u8; 0],
}

#[repr(C)]
struct RawDeviceInfo {
    device_name: [c_char; 128],
    architecture_name: [c_char; 64],
    recommended_max_working_set_bytes: u64,
    max_buffer_length_bytes: u64,
    current_allocated_bytes: u64,
    has_unified_memory: u32,
    supports_metal4: u32,
    supports_apple_gpu_family9: u32,
}

#[repr(C)]
struct RawKernelTiming {
    gpu_feedback_ms: f64,
    host_wall_ms: f64,
    counter_start_ticks: u64,
    counter_end_ticks: u64,
    counter_delta_ticks: u64,
    max_abs_error: f64,
    passed: u32,
}

#[repr(C)]
struct RawBandwidthResult {
    buffer_bytes: usize,
    iters: u32,
    gpu_feedback_ms: f64,
    host_wall_ms: f64,
    counter_delta_ticks: u64,
    bandwidth_gbps: f64,
}

#[repr(C)]
struct RawDequant4Result {
    out_rows: u32,
    in_cols: u32,
    max_abs_error: f64,
    gpu_feedback_ms: f64,
    host_wall_ms: f64,
    counter_delta_ticks: u64,
    effective_gbps: f64,
    passed: u32,
}

unsafe extern "C" {
    fn studio_metal4_create(
        metallib_bytes: *const u8,
        metallib_len: usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut StudioMetal4Context;

    fn studio_metal4_destroy(ctx: *mut StudioMetal4Context);

    fn studio_metal4_device_info(
        ctx: *const StudioMetal4Context,
        out_info: *mut RawDeviceInfo,
    ) -> c_int;

    fn studio_metal_probe_host_device(out_info: *mut RawDeviceInfo) -> c_int;

    fn studio_metal4_probe_vec_add(
        ctx: *mut StudioMetal4Context,
        count: u32,
        out_timing: *mut RawKernelTiming,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_metal4_probe_bandwidth(
        ctx: *mut StudioMetal4Context,
        bytes: usize,
        iters: u32,
        out_res: *mut RawBandwidthResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn studio_metal4_probe_dequant4_gemv(
        ctx: *mut StudioMetal4Context,
        out_rows: u32,
        in_cols: u32,
        out_res: *mut RawDequant4Result,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;
}

#[derive(Debug, Error)]
pub enum Metal4Error {
    #[error("unsupported hardware: {0}")]
    UnsupportedHardware(String),
    #[error(
        "insufficient GPU working-set memory for {label} on {device_name} ({hw_model}): needs {required_gib:.2} GiB (+ {current_allocated_gib:.2} GiB already allocated = {projected_gib:.2} GiB), exceeds device recommendedMaxWorkingSetSize of {max_working_set_gib:.2} GiB"
    )]
    InsufficientWorkingSet {
        label: String,
        device_name: String,
        hw_model: String,
        required_bytes: u64,
        required_gib: f64,
        current_allocated_bytes: u64,
        current_allocated_gib: f64,
        projected_bytes: u64,
        projected_gib: f64,
        recommended_max_working_set_bytes: u64,
        max_working_set_gib: f64,
    },
    #[error("Metal 4 runtime error: {0}")]
    Runtime(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub hw_model: String,
    pub device_name: String,
    pub architecture_name: String,
    pub recommended_max_working_set_bytes: u64,
    pub recommended_max_working_set_gib: f64,
    pub max_buffer_length_bytes: u64,
    pub current_allocated_bytes: u64,
    pub has_unified_memory: bool,
    pub supports_metal4: bool,
    pub supports_apple_gpu_family9: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct VecAddProbe {
    pub count: u32,
    pub gpu_feedback_ms: f64,
    pub host_wall_ms: f64,
    pub counter_start_ticks: u64,
    pub counter_end_ticks: u64,
    pub counter_delta_ticks: u64,
    pub max_abs_error: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BandwidthProbe {
    pub buffer_bytes: usize,
    pub iters: u32,
    pub gpu_feedback_ms: f64,
    pub host_wall_ms: f64,
    pub counter_delta_ticks: u64,
    pub bandwidth_gbps: f64,
    pub pct_of_peak_546gbps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dequant4Probe {
    pub out_rows: u32,
    pub in_cols: u32,
    pub max_abs_error: f64,
    pub gpu_feedback_ms: f64,
    pub host_wall_ms: f64,
    pub counter_delta_ticks: u64,
    pub effective_gbps: f64,
    pub passed: bool,
}

pub struct Metal4Runtime {
    ctx: *mut StudioMetal4Context,
    hw_model: String,
}

pub(crate) fn read_sysctl(key: &str) -> String {
    Command::new("sysctl")
        .args(["-n", key])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

pub(crate) fn cstr_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn host_hw_model() -> String {
    read_sysctl("hw.model")
}

/// Read-only probe of the host Mac's default Metal device without allocating a Metal 4 queue.
pub fn probe_host_device() -> Result<DeviceInfo, Metal4Error> {
    let mut raw = RawDeviceInfo {
        device_name: [0; 128],
        architecture_name: [0; 64],
        recommended_max_working_set_bytes: 0,
        max_buffer_length_bytes: 0,
        current_allocated_bytes: 0,
        has_unified_memory: 0,
        supports_metal4: 0,
        supports_apple_gpu_family9: 0,
    };
    let rc = unsafe { studio_metal_probe_host_device(&mut raw) };
    if rc != 0 {
        return Err(Metal4Error::Runtime(
            "studio_metal_probe_host_device failed (no Metal device)".into(),
        ));
    }
    Ok(DeviceInfo {
        hw_model: host_hw_model(),
        device_name: cstr_from_buf(&raw.device_name),
        architecture_name: cstr_from_buf(&raw.architecture_name),
        recommended_max_working_set_bytes: raw.recommended_max_working_set_bytes,
        recommended_max_working_set_gib: (raw.recommended_max_working_set_bytes as f64) / GIB,
        max_buffer_length_bytes: raw.max_buffer_length_bytes,
        current_allocated_bytes: raw.current_allocated_bytes,
        has_unified_memory: raw.has_unified_memory != 0,
        supports_metal4: raw.supports_metal4 != 0,
        supports_apple_gpu_family9: raw.supports_apple_gpu_family9 != 0,
    })
}

/// Enforces the hardware capability contract: Apple Silicon unified memory + Metal 4+ + Apple GPU Family 9+ (M3/M4+).
pub fn require_metal4_apple9() -> Result<DeviceInfo, Metal4Error> {
    let info = probe_host_device()?;
    if !info.has_unified_memory {
        return Err(Metal4Error::UnsupportedHardware(format!(
            "device '{}' ({}) does not have Apple Silicon unified memory",
            info.device_name, info.hw_model
        )));
    }
    if !info.supports_metal4 {
        return Err(Metal4Error::UnsupportedHardware(format!(
            "device '{}' ({}) does not support Metal 4 (requires macOS 26+ with Metal 4 API)",
            info.device_name, info.hw_model
        )));
    }
    if !info.supports_apple_gpu_family9 {
        return Err(Metal4Error::UnsupportedHardware(format!(
            "device '{}' ({}, arch '{}') does not support Apple GPU Family 9+ (Apple M3/M4+ required for native bfloat16 simdgroup_matrix kernels)",
            info.device_name, info.hw_model, info.architecture_name
        )));
    }
    Ok(info)
}

/// Enforces Metal 4+ + Apple GPU Family 9+ AND verifies `current_allocated_bytes + additional_bytes`
/// fits within the device's `recommendedMaxWorkingSetSize`.
pub fn require_working_set_fit(
    additional_bytes: u64,
    label: &str,
) -> Result<DeviceInfo, Metal4Error> {
    let info = require_metal4_apple9()?;
    let projected_bytes = info.current_allocated_bytes.saturating_add(additional_bytes);
    if projected_bytes > info.recommended_max_working_set_bytes {
        return Err(Metal4Error::InsufficientWorkingSet {
            label: label.to_string(),
            device_name: info.device_name,
            hw_model: info.hw_model,
            required_bytes: additional_bytes,
            required_gib: (additional_bytes as f64) / GIB,
            current_allocated_bytes: info.current_allocated_bytes,
            current_allocated_gib: (info.current_allocated_bytes as f64) / GIB,
            projected_bytes,
            projected_gib: (projected_bytes as f64) / GIB,
            recommended_max_working_set_bytes: info.recommended_max_working_set_bytes,
            max_working_set_gib: info.recommended_max_working_set_gib,
        });
    }
    Ok(info)
}

impl Metal4Runtime {
    /// Initializes the Metal 4 runtime after verifying Metal 4+ and Apple GPU Family 9+ support.
    pub fn new() -> Result<Self, Metal4Error> {
        let info = require_metal4_apple9()?;

        let mut err_buf = [0 as c_char; 512];
        let ctx = unsafe {
            studio_metal4_create(
                METALLIB_BYTES.as_ptr(),
                METALLIB_BYTES.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ctx.is_null() {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(Self {
            ctx,
            hw_model: info.hw_model,
        })
    }

    pub fn device_info(&self) -> Result<DeviceInfo, Metal4Error> {
        let mut raw = RawDeviceInfo {
            device_name: [0; 128],
            architecture_name: [0; 64],
            recommended_max_working_set_bytes: 0,
            max_buffer_length_bytes: 0,
            current_allocated_bytes: 0,
            has_unified_memory: 0,
            supports_metal4: 0,
            supports_apple_gpu_family9: 0,
        };
        let rc = unsafe { studio_metal4_device_info(self.ctx, &mut raw) };
        if rc != 0 {
            return Err(Metal4Error::Runtime("studio_metal4_device_info failed".into()));
        }
        Ok(DeviceInfo {
            hw_model: self.hw_model.clone(),
            device_name: cstr_from_buf(&raw.device_name),
            architecture_name: cstr_from_buf(&raw.architecture_name),
            recommended_max_working_set_bytes: raw.recommended_max_working_set_bytes,
            recommended_max_working_set_gib: (raw.recommended_max_working_set_bytes as f64) / GIB,
            max_buffer_length_bytes: raw.max_buffer_length_bytes,
            current_allocated_bytes: raw.current_allocated_bytes,
            has_unified_memory: raw.has_unified_memory != 0,
            supports_metal4: raw.supports_metal4 != 0,
            supports_apple_gpu_family9: raw.supports_apple_gpu_family9 != 0,
        })
    }

    pub fn probe_vec_add(&mut self, count: u32) -> Result<VecAddProbe, Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let mut raw = RawKernelTiming {
            gpu_feedback_ms: 0.0,
            host_wall_ms: 0.0,
            counter_start_ticks: 0,
            counter_end_ticks: 0,
            counter_delta_ticks: 0,
            max_abs_error: 0.0,
            passed: 0,
        };
        let rc = unsafe {
            studio_metal4_probe_vec_add(
                self.ctx,
                count,
                &mut raw,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(VecAddProbe {
            count,
            gpu_feedback_ms: raw.gpu_feedback_ms,
            host_wall_ms: raw.host_wall_ms,
            counter_start_ticks: raw.counter_start_ticks,
            counter_end_ticks: raw.counter_end_ticks,
            counter_delta_ticks: raw.counter_delta_ticks,
            max_abs_error: raw.max_abs_error,
            passed: raw.passed != 0,
        })
    }

    pub fn probe_bandwidth(
        &mut self,
        bytes: usize,
        iters: u32,
    ) -> Result<BandwidthProbe, Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let mut raw = RawBandwidthResult {
            buffer_bytes: 0,
            iters: 0,
            gpu_feedback_ms: 0.0,
            host_wall_ms: 0.0,
            counter_delta_ticks: 0,
            bandwidth_gbps: 0.0,
        };
        let rc = unsafe {
            studio_metal4_probe_bandwidth(
                self.ctx,
                bytes,
                iters,
                &mut raw,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(BandwidthProbe {
            buffer_bytes: raw.buffer_bytes,
            iters: raw.iters,
            gpu_feedback_ms: raw.gpu_feedback_ms,
            host_wall_ms: raw.host_wall_ms,
            counter_delta_ticks: raw.counter_delta_ticks,
            bandwidth_gbps: raw.bandwidth_gbps,
            pct_of_peak_546gbps: (raw.bandwidth_gbps / PEAK_UNIFIED_BW_GBPS) * 100.0,
        })
    }

    pub fn probe_dequant4_gemv(
        &mut self,
        out_rows: u32,
        in_cols: u32,
    ) -> Result<Dequant4Probe, Metal4Error> {
        let mut err_buf = [0 as c_char; 512];
        let mut raw = RawDequant4Result {
            out_rows: 0,
            in_cols: 0,
            max_abs_error: 0.0,
            gpu_feedback_ms: 0.0,
            host_wall_ms: 0.0,
            counter_delta_ticks: 0,
            effective_gbps: 0.0,
            passed: 0,
        };
        let rc = unsafe {
            studio_metal4_probe_dequant4_gemv(
                self.ctx,
                out_rows,
                in_cols,
                &mut raw,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(Metal4Error::Runtime(cstr_from_buf(&err_buf)));
        }
        Ok(Dequant4Probe {
            out_rows: raw.out_rows,
            in_cols: raw.in_cols,
            max_abs_error: raw.max_abs_error,
            gpu_feedback_ms: raw.gpu_feedback_ms,
            host_wall_ms: raw.host_wall_ms,
            counter_delta_ticks: raw.counter_delta_ticks,
            effective_gbps: raw.effective_gbps,
            passed: raw.passed != 0,
        })
    }
}

impl Drop for Metal4Runtime {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { studio_metal4_destroy(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal4_runtime_vec_add_and_dequant4_parity() {
        let mut rt = Metal4Runtime::new().expect("Metal 4 init failed on Apple9+ Metal 4 host");
        let info = rt.device_info().expect("device_info failed");
        assert!(info.supports_metal4);
        assert!(info.supports_apple_gpu_family9);
        assert!(info.has_unified_memory);
        assert!(info.recommended_max_working_set_bytes > 0);

        let vadd = rt.probe_vec_add(65_536).expect("vec_add failed");
        assert!(vadd.passed, "vec_add max_err={}", vadd.max_abs_error);

        // Matches Qwen3-Coder-30B-A3B q_proj dimensions (4096 x 2048, 4-bit group_size=64)
        let dq = rt
            .probe_dequant4_gemv(4096, 2048)
            .expect("dequant4_gemv failed");
        assert!(dq.passed, "dequant4 max_err={}", dq.max_abs_error);
    }

    #[test]
    fn working_set_fit_enforces_device_budget() {
        let info = require_working_set_fit(16 * 1024 * 1024, "test_small_16mib")
            .expect("16 MiB should fit inside GPU working set");
        assert!(info.supports_metal4);
        assert!(info.supports_apple_gpu_family9);

        let err = require_working_set_fit(10u64 * 1024 * 1024 * 1024 * 1024, "test_10tib")
            .expect_err("10 TiB must be rejected by working-set fit check");
        assert!(matches!(err, Metal4Error::InsufficientWorkingSet { .. }));
    }
}
