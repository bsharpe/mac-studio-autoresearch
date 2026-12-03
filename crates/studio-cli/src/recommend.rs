use anyhow::{Result, bail};
use serde::Serialize;
use std::process::Command;
use studio_metal::REFERENCE_HW_MODEL;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskFocus {
    All,
    Coding,
    General,
}

impl TaskFocus {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "all" | "any" => Ok(Self::All),
            "coding" | "code" | "agent" => Ok(Self::Coding),
            "general" | "chat" | "reasoning" => Ok(Self::General),
            other => bail!("invalid --task '{other}' (expected: coding, general, or all)"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecommendOptions {
    pub ram_gb_override: Option<f64>,
    pub bw_gbps_override: Option<f64>,
    pub target_context: usize,
    pub reserve_gib: f64,
    pub task: TaskFocus,
    pub hf_search: Option<String>,
    pub json_mode: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HostMacSpec {
    pub hw_model: String,
    pub chip_name: String,
    pub gpu_name: String,
    pub total_unified_memory_gib: f64,
    pub gpu_working_set_gib: f64,
    pub reserve_gib: f64,
    pub usable_budget_gib: f64,
    pub estimated_bandwidth_gbps: f64,
    pub supports_metal4: bool,
    pub supports_apple_gpu_family9: bool,
    pub is_native_studio_host: bool,
    pub simulated: bool,
    pub wired_limit_mb: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    StudioNative,
    MlxLm,
}

#[derive(Debug, Clone, Copy)]
struct CatalogModel {
    id: &'static str,
    name: &'static str,
    hf_repo: &'static str,
    quant: &'static str,
    category: TaskFocus,
    total_params_b: f64,
    active_params_b: f64,
    weights_gib: f64,
    active_weights_gb: f64,
    /// Strict unquantized 16-bit (BF16/FP16) KV bytes per token across all layers.
    kv_bytes_per_token: u64,
    max_native_ctx: usize,
    scratch_gib: f64,
    /// Relative capability score (0..100) for ranking within memory budget.
    quality_score: u32,
    supports_studio_native: bool,
    measured_studio_tps: Option<f64>,
    notes: &'static str,
}

const CATALOG: &[CatalogModel] = &[
    CatalogModel {
        id: "qwen3-coder-480b-a35b-4bit",
        name: "Qwen3-Coder-480B-A35B-Instruct",
        hf_repo: "mlx-community/Qwen3-Coder-480B-A35B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 480.0,
        active_params_b: 35.0,
        weights_gib: 270.0,
        active_weights_gb: 20.0,
        // 62 layers * 8 KV heads * 128 head_dim * 2 (K+V) * 2 B (BF16) = 253,952 B/tok (248 KiB/tok)
        kv_bytes_per_token: 62 * 8 * 128 * 4,
        max_native_ctx: 262_144,
        scratch_gib: 2.0,
        quality_score: 99,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Frontier open coding MoE for 512 GiB Mac Studio Ultra",
    },
    CatalogModel {
        id: "deepseek-v3-0324-4bit",
        name: "DeepSeek-V3-0324",
        hf_repo: "mlx-community/DeepSeek-V3-0324-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 671.0,
        active_params_b: 37.0,
        weights_gib: 378.0,
        active_weights_gb: 21.0,
        // MLA compressed BF16 KV: 61 layers * (512 + 64) * 2 B = 70,272 B/tok (~68.6 KiB/tok)
        kv_bytes_per_token: 61 * 576 * 2,
        max_native_ctx: 131_072,
        scratch_gib: 2.0,
        quality_score: 98,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Frontier general/coding MLA MoE with ultra-compact KV (512 GiB Ultra)",
    },
    CatalogModel {
        id: "qwen3-235b-a22b-4bit",
        name: "Qwen3-235B-A22B-Instruct-2507",
        hf_repo: "mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 235.0,
        active_params_b: 22.0,
        weights_gib: 132.0,
        active_weights_gb: 12.5,
        // 94 layers * 4 KV heads * 128 head_dim * 4 B = 192,512 B/tok (188 KiB/tok)
        kv_bytes_per_token: 94 * 4 * 128 * 4,
        max_native_ctx: 262_144,
        scratch_gib: 1.5,
        quality_score: 95,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Flagship large MoE for 192–256 GiB Macs",
    },
    CatalogModel {
        id: "glm-4.5-air-4bit",
        name: "GLM-4.5-Air",
        hf_repo: "mlx-community/GLM-4.5-Air-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 106.0,
        active_params_b: 12.0,
        weights_gib: 60.0,
        active_weights_gb: 6.8,
        // 46 layers * 8 KV heads * 128 head_dim * 4 B = 188,416 B/tok (184 KiB/tok)
        kv_bytes_per_token: 46 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 1.0,
        quality_score: 90,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Strong 106B/12B agentic coding MoE for 128 GiB Macs",
    },
    CatalogModel {
        id: "qwen3-next-80b-a3b-4bit",
        name: "Qwen3-Next-80B-A3B-Instruct",
        hf_repo: "mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 80.0,
        active_params_b: 3.0,
        weights_gib: 45.0,
        active_weights_gb: 2.0,
        // Hybrid Gated-DeltaNet + GQA: 12 full-attn layers * 2 KV heads * 256 dim * 4 B = 24,576 B/tok
        kv_bytes_per_token: 12 * 2 * 256 * 4,
        max_native_ctx: 262_144,
        scratch_gib: 0.75,
        quality_score: 89,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Ultra-fast sparse MoE with tiny hybrid KV footprint (96–128 GiB Macs)",
    },
    CatalogModel {
        id: "llama-3.3-70b-4bit",
        name: "Llama-3.3-70B-Instruct",
        hf_repo: "mlx-community/Llama-3.3-70B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 70.6,
        active_params_b: 70.6,
        weights_gib: 39.7,
        active_weights_gb: 42.6,
        // 80 layers * 8 KV heads * 128 head_dim * 4 B = 327,680 B/tok (320 KiB/tok)
        kv_bytes_per_token: 80 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.75,
        quality_score: 84,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Strong dense 70B generalist (needs 96–128 GiB for full 128k BF16 KV)",
    },
    CatalogModel {
        id: "qwen3-coder-30b-a3b-8bit",
        name: "Qwen3-Coder-30B-A3B-Instruct",
        hf_repo: "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit",
        quant: "8-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 30.5,
        active_params_b: 3.3,
        weights_gib: 32.5,
        active_weights_gb: 3.4,
        // 48 layers * 4 KV heads * 128 head_dim * 4 B = 98,304 B/tok (96 KiB/tok)
        kv_bytes_per_token: 48 * 4 * 128 * 4,
        max_native_ctx: 262_144,
        scratch_gib: 0.5,
        quality_score: 86,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Higher-precision 8-bit Qwen3-Coder MoE (fits 128k BF16 KV on 64 GiB+)",
    },
    CatalogModel {
        id: "qwen3-coder-30b-a3b-4bit",
        name: "Qwen3-Coder-30B-A3B-Instruct",
        hf_repo: "rao-studios/Qwen3-Coder-30B-A3B-Instruct-mlx-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 30.5,
        active_params_b: 3.3,
        weights_gib: 16.00,
        active_weights_gb: 1.72,
        // 48 layers * 4 KV heads * 128 head_dim * 4 B = 98,304 B/tok (96 KiB/tok)
        kv_bytes_per_token: 48 * 4 * 128 * 4,
        max_native_ctx: 262_144,
        scratch_gib: 0.13,
        quality_score: 85,
        supports_studio_native: true,
        measured_studio_tps: Some(207.5),
        notes: "Native Metal 4 engine target on any Metal 4 + Apple9+ Mac (207.5 tok/s on M4 Max, up to 418.5 tok/s w/ PLD)",
    },
    CatalogModel {
        id: "qwen3-32b-4bit",
        name: "Qwen3-32B",
        hf_repo: "mlx-community/Qwen3-32B-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 32.8,
        active_params_b: 32.8,
        weights_gib: 18.5,
        active_weights_gb: 19.8,
        // 64 layers * 8 KV heads * 128 head_dim * 4 B = 262,144 B/tok (256 KiB/tok)
        kv_bytes_per_token: 64 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.5,
        quality_score: 82,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Strong dense 32B reasoner (large 256 KiB/tok BF16 KV; fits 64k on 48–64 GiB)",
    },
    CatalogModel {
        id: "qwen2.5-coder-32b-4bit",
        name: "Qwen2.5-Coder-32B-Instruct",
        hf_repo: "mlx-community/Qwen2.5-Coder-32B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 32.5,
        active_params_b: 32.5,
        weights_gib: 18.3,
        active_weights_gb: 19.6,
        // 64 layers * 8 KV heads * 128 head_dim * 4 B = 262,144 B/tok (256 KiB/tok)
        kv_bytes_per_token: 64 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.5,
        quality_score: 81,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Proven dense 32B coding model (large 256 KiB/tok BF16 KV)",
    },
    CatalogModel {
        id: "qwen3-14b-4bit",
        name: "Qwen3-14B",
        hf_repo: "mlx-community/Qwen3-14B-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 14.8,
        active_params_b: 14.8,
        weights_gib: 8.4,
        active_weights_gb: 9.0,
        // 40 layers * 8 KV heads * 128 head_dim * 4 B = 163,840 B/tok (160 KiB/tok)
        kv_bytes_per_token: 40 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.3,
        quality_score: 74,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Balanced dense 14B model for 24–36 GiB Macs",
    },
    CatalogModel {
        id: "qwen2.5-coder-14b-4bit",
        name: "Qwen2.5-Coder-14B-Instruct",
        hf_repo: "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 14.7,
        active_params_b: 14.7,
        weights_gib: 8.3,
        active_weights_gb: 8.9,
        // 48 layers * 8 KV heads * 128 head_dim * 4 B = 196,608 B/tok (192 KiB/tok)
        kv_bytes_per_token: 48 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.3,
        quality_score: 73,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Solid mid-size coding model for 24–36 GiB Macs",
    },
    CatalogModel {
        id: "qwen3-8b-4bit",
        name: "Qwen3-8B",
        hf_repo: "mlx-community/Qwen3-8B-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::General,
        total_params_b: 8.2,
        active_params_b: 8.2,
        weights_gib: 4.7,
        active_weights_gb: 5.0,
        // 36 layers * 8 KV heads * 128 head_dim * 4 B = 147,456 B/tok (144 KiB/tok)
        kv_bytes_per_token: 36 * 8 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.2,
        quality_score: 66,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Compact general/reasoning model for 16 GiB Macs",
    },
    CatalogModel {
        id: "qwen2.5-coder-7b-4bit",
        name: "Qwen2.5-Coder-7B-Instruct",
        hf_repo: "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        quant: "4-bit MLX",
        category: TaskFocus::Coding,
        total_params_b: 7.6,
        active_params_b: 7.6,
        weights_gib: 4.3,
        active_weights_gb: 4.6,
        // 28 layers * 4 KV heads * 128 head_dim * 4 B = 57,344 B/tok (56 KiB/tok)
        kv_bytes_per_token: 28 * 4 * 128 * 4,
        max_native_ctx: 131_072,
        scratch_gib: 0.2,
        quality_score: 65,
        supports_studio_native: false,
        measured_studio_tps: None,
        notes: "Fast 7B coding model with lean 56 KiB/tok KV (fits 128k on 16–24 GiB Macs)",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitStatus {
    FitsTargetContext,
    FitsReducedContext,
    TooLarge,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelEvaluation {
    pub id: String,
    pub name: String,
    pub hf_repo: String,
    pub quant: String,
    pub category: TaskFocus,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub weights_gib: f64,
    pub kv_kib_per_token: f64,
    pub kv_at_target_ctx_gib: f64,
    pub scratch_gib: f64,
    pub total_at_target_ctx_gib: f64,
    pub headroom_gib: f64,
    pub target_context: usize,
    pub max_fitting_context: usize,
    pub max_native_ctx: usize,
    pub fit_status: FitStatus,
    pub runtime: RuntimeKind,
    pub runtime_label: String,
    pub est_decode_tps: f64,
    pub tps_is_measured: bool,
    pub quality_score: u32,
    pub serve_command: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfLiveModel {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub est_weights_gib: Option<f64>,
    pub fits_weights_in_budget: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendReport {
    pub host: HostMacSpec,
    pub target_context: usize,
    pub task_filter: TaskFocus,
    pub recommended: Option<ModelEvaluation>,
    pub candidates: Vec<ModelEvaluation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_live_results: Option<Vec<HfLiveModel>>,
}

pub fn parse_context_tokens(raw: &str) -> Result<usize> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(prefix) = s.strip_suffix('k') {
        let k: usize = prefix
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid --context value '{raw}'"))?;
        Ok(k * 1024)
    } else {
        s.parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid --context value '{raw}'"))
    }
}

fn read_sysctl(key: &str) -> Option<String> {
    Command::new("sysctl")
        .args(["-n", key])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn estimate_apple_silicon_bandwidth_gbps(chip_or_gpu: &str, ram_gib: f64) -> f64 {
    let s = chip_or_gpu.to_ascii_lowercase();
    if s.contains("m5 ultra") {
        1228.0
    } else if s.contains("m3 ultra") {
        819.0
    } else if s.contains("m2 ultra") || s.contains("m1 ultra") {
        800.0
    } else if s.contains("m5 max") {
        if ram_gib >= 48.0 { 614.0 } else { 460.0 }
    } else if s.contains("m4 max") {
        if ram_gib >= 48.0 { 546.0 } else { 410.0 }
    } else if s.contains("m3 max") {
        if ram_gib >= 48.0 { 400.0 } else { 300.0 }
    } else if s.contains("m2 max") || s.contains("m1 max") {
        400.0
    } else if s.contains("m5 pro") {
        307.0
    } else if s.contains("m4 pro") {
        273.0
    } else if s.contains("m2 pro") || s.contains("m1 pro") {
        200.0
    } else if s.contains("m3 pro") {
        150.0
    } else if s.contains("m5") {
        153.0
    } else if s.contains("m4") {
        120.0
    } else if s.contains("m3") || s.contains("m2") {
        100.0
    } else if s.contains("m1") {
        68.0
    } else if ram_gib >= 256.0 {
        800.0
    } else if ram_gib >= 64.0 {
        546.0
    } else if ram_gib >= 32.0 {
        300.0
    } else {
        150.0
    }
}

/// Default macOS GPU working-set ratio by unified RAM tier (verified 51.84 / 64.0 = 81% on Mac16,9).
fn default_macos_working_set_gib(total_ram_gib: f64) -> f64 {
    let ratio = if total_ram_gib >= 64.0 {
        0.81
    } else if total_ram_gib >= 32.0 {
        0.75
    } else {
        0.67
    };
    total_ram_gib * ratio
}

pub fn detect_host_mac(opts: &RecommendOptions) -> HostMacSpec {
    let hw_model = read_sysctl("hw.model").unwrap_or_else(|| "unknown".into());
    let chip_name =
        read_sysctl("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into());
    let wired_limit_mb = read_sysctl("iogpu.wired_limit_mb")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let metal_probe = studio_metal::probe_host_device().ok();
    let real_ram_gib = read_sysctl("hw.memsize")
        .and_then(|s| s.parse::<u64>().ok())
        .map(|b| b as f64 / GIB)
        .unwrap_or(64.0);

    let simulated = opts.ram_gb_override.is_some();
    let total_unified_memory_gib = opts.ram_gb_override.unwrap_or(real_ram_gib);

    let (gpu_name, gpu_working_set_gib, supports_metal4, supports_apple_gpu_family9) = if simulated {
        (
            format!("Simulated Apple Silicon ({:.0} GiB)", total_unified_memory_gib),
            default_macos_working_set_gib(total_unified_memory_gib),
            true,
            true,
        )
    } else if let Some(ref dev) = metal_probe {
        (
            dev.device_name.clone(),
            dev.recommended_max_working_set_gib,
            dev.supports_metal4,
            dev.supports_apple_gpu_family9,
        )
    } else {
        (
            chip_name.clone(),
            default_macos_working_set_gib(total_unified_memory_gib),
            false,
            false,
        )
    };

    let is_native_studio_host = supports_metal4 && supports_apple_gpu_family9;
    let estimated_bandwidth_gbps = opts.bw_gbps_override.unwrap_or_else(|| {
        if simulated {
            estimate_apple_silicon_bandwidth_gbps("", total_unified_memory_gib)
        } else {
            estimate_apple_silicon_bandwidth_gbps(&gpu_name, total_unified_memory_gib)
        }
    });

    let reserve_gib = opts.reserve_gib.max(0.0);
    let usable_budget_gib = (gpu_working_set_gib - reserve_gib).max(0.0);

    HostMacSpec {
        hw_model: if simulated {
            format!("simulated-{:.0}gb", total_unified_memory_gib)
        } else {
            hw_model
        },
        chip_name: if simulated {
            format!("Simulated {:.0} GiB Apple Silicon", total_unified_memory_gib)
        } else {
            chip_name
        },
        gpu_name,
        total_unified_memory_gib,
        gpu_working_set_gib,
        reserve_gib,
        usable_budget_gib,
        estimated_bandwidth_gbps,
        supports_metal4,
        supports_apple_gpu_family9,
        is_native_studio_host,
        simulated,
        wired_limit_mb,
    }
}

pub fn evaluate_catalog(host: &HostMacSpec, opts: &RecommendOptions) -> Vec<ModelEvaluation> {
    let mut out = Vec::new();
    for m in CATALOG {
        if opts.task != TaskFocus::All && m.category != opts.task {
            continue;
        }

        let effective_target_ctx = opts.target_context.min(m.max_native_ctx);
        let kv_at_target_ctx_gib =
            (m.kv_bytes_per_token as f64 * effective_target_ctx as f64) / GIB;
        let total_at_target_ctx_gib = m.weights_gib + kv_at_target_ctx_gib + m.scratch_gib;
        let headroom_gib = host.usable_budget_gib - total_at_target_ctx_gib;

        let avail_for_kv_gib = host.usable_budget_gib - m.weights_gib - m.scratch_gib;
        let max_fitting_context = if avail_for_kv_gib <= 0.0 || m.kv_bytes_per_token == 0 {
            0
        } else {
            let raw_toks = ((avail_for_kv_gib * GIB) / m.kv_bytes_per_token as f64).floor() as usize;
            // Align down to 1024 tokens and clamp to native context.
            (raw_toks / 1024) * 1024
        }
        .min(m.max_native_ctx);

        let fit_status = if headroom_gib >= 0.0 && effective_target_ctx >= opts.target_context.min(m.max_native_ctx) {
            FitStatus::FitsTargetContext
        } else if max_fitting_context >= 8192 {
            FitStatus::FitsReducedContext
        } else {
            FitStatus::TooLarge
        };

        let is_native_here = m.supports_studio_native && host.is_native_studio_host;
        let (runtime, runtime_label, est_decode_tps, tps_is_measured, serve_command) =
            if is_native_here {
                let use_measured = !host.simulated
                    && host.hw_model == REFERENCE_HW_MODEL
                    && m.measured_studio_tps.is_some();
                let tps = if use_measured {
                    m.measured_studio_tps.unwrap()
                } else {
                    (host.estimated_bandwidth_gbps * 0.65) / m.active_weights_gb
                };
                let serve_ctx = match fit_status {
                    FitStatus::FitsTargetContext => effective_target_ctx,
                    FitStatus::FitsReducedContext => max_fitting_context.max(4_096),
                    FitStatus::TooLarge => effective_target_ctx,
                };
                (
                    RuntimeKind::StudioNative,
                    "studio serve (Metal 4)".to_string(),
                    tps,
                    use_measured,
                    format!(
                        "./target/release/studio serve --port 8080 --max-seq-len {serve_ctx}"
                    ),
                )
            } else {
                // Calibrated mlx-lm bandwidth efficiency (~0.45 for small-active MoE, ~0.68 for dense).
                let eff = if m.active_params_b < m.total_params_b * 0.5 {
                    0.45
                } else {
                    0.68
                };
                let tps = (host.estimated_bandwidth_gbps * eff) / m.active_weights_gb;
                let label = if m.supports_studio_native {
                    "mlx-lm (studio: Metal 4 + Apple9+)".to_string()
                } else {
                    "mlx-lm".to_string()
                };
                (
                    RuntimeKind::MlxLm,
                    label,
                    tps,
                    false,
                    format!("mlx_lm.server --model {} --port 8080", m.hf_repo),
                )
            };

        out.push(ModelEvaluation {
            id: m.id.to_string(),
            name: m.name.to_string(),
            hf_repo: m.hf_repo.to_string(),
            quant: m.quant.to_string(),
            category: m.category,
            total_params_b: m.total_params_b,
            active_params_b: m.active_params_b,
            weights_gib: m.weights_gib,
            kv_kib_per_token: m.kv_bytes_per_token as f64 / 1024.0,
            kv_at_target_ctx_gib,
            scratch_gib: m.scratch_gib,
            total_at_target_ctx_gib,
            headroom_gib,
            target_context: effective_target_ctx,
            max_fitting_context,
            max_native_ctx: m.max_native_ctx,
            fit_status,
            runtime,
            runtime_label,
            est_decode_tps,
            tps_is_measured,
            quality_score: m.quality_score,
            serve_command,
            notes: m.notes.to_string(),
        });
    }

    // Rank order:
    // 1. Fit status (FitsTargetContext > FitsReducedContext > TooLarge)
    // 2. Native studio serve bonus (+4 quality points on Metal 4 + Apple9+ hosts so verified native engine wins ties)
    // 3. Quality score descending
    // 4. Estimated decode TPS descending
    out.sort_by(|a, b| {
        let rank = |s: FitStatus| match s {
            FitStatus::FitsTargetContext => 0u8,
            FitStatus::FitsReducedContext => 1u8,
            FitStatus::TooLarge => 2u8,
        };
        let eff_score = |e: &ModelEvaluation| {
            e.quality_score
                + if e.runtime == RuntimeKind::StudioNative {
                    4
                } else {
                    0
                }
        };
        rank(a.fit_status)
            .cmp(&rank(b.fit_status))
            .then_with(|| eff_score(b).cmp(&eff_score(a)))
            .then_with(|| {
                b.est_decode_tps
                    .partial_cmp(&a.est_decode_tps)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    out
}

fn estimate_hf_weights_gib(repo_id: &str, safetensors: Option<&serde_json::Value>) -> Option<f64> {
    let st = safetensors?;
    let lower = repo_id.to_ascii_lowercase();
    let quant_bytes = if lower.contains("3bit") || lower.contains("3-bit") {
        0.44
    } else if lower.contains("4bit") || lower.contains("4-bit") || lower.contains("q4") {
        0.56
    } else if lower.contains("5bit") || lower.contains("5-bit") {
        0.68
    } else if lower.contains("6bit") || lower.contains("6-bit") {
        0.81
    } else if lower.contains("8bit") || lower.contains("8-bit") || lower.contains("fp8") {
        1.06
    } else if lower.contains("bf16") || lower.contains("fp16") {
        2.0
    } else {
        0.56
    };

    if let Some(params_map) = st.get("parameters").and_then(|v| v.as_object()) {
        let mut bytes = 0.0f64;
        for (dtype, val) in params_map {
            let count = val.as_u64().unwrap_or(0) as f64;
            let bpp = match dtype.as_str() {
                "U32" | "I32" => quant_bytes,
                "BF16" | "F16" => 2.0,
                "F32" => 4.0,
                "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1.0,
                _ => quant_bytes,
            };
            bytes += count * bpp;
        }
        if bytes > 0.0 {
            return Some(bytes / GIB);
        }
    }

    let total = st.get("total").and_then(|v| v.as_u64())? as f64;
    if total <= 0.0 {
        return None;
    }
    Some((total * quant_bytes) / GIB)
}

fn query_hf_hub(query: &str, usable_budget_gib: f64) -> Result<Vec<HfLiveModel>> {
    let mut url = String::from(
        "https://huggingface.co/api/models?author=mlx-community&sort=downloads&direction=-1&limit=40&expand[]=safetensors&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag",
    );
    if !query.trim().is_empty() {
        let encoded = query.trim().replace(' ', "+");
        url.push_str("&search=");
        url.push_str(&encoded);
    }

    let output = Command::new("/usr/bin/curl")
        .args(["-fsSL", "--max-time", "10", &url])
        .output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("Hugging Face API lookup failed: {}", stderr.trim());
    }

    let items: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout)?;
    let mut results = Vec::new();
    for item in items {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        if let Some(tag) = item.get("pipeline_tag").and_then(|v| v.as_str()) {
            if !matches!(tag, "text-generation" | "image-text-to-text") {
                continue;
            }
        }
        let lower_id = repo_id.to_ascii_lowercase();
        if lower_id.contains("asr")
            || lower_id.contains("tts")
            || lower_id.contains("embed")
            || lower_id.contains("rerank")
            || lower_id.contains("whisper")
        {
            continue;
        }
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        let est_weights_gib = estimate_hf_weights_gib(repo_id, item.get("safetensors"));
        let fits_weights_in_budget = est_weights_gib.map(|w| w + 2.0 <= usable_budget_gib);

        // Keep models that either fit in memory or don't publish safetensors metadata.
        if fits_weights_in_budget == Some(false) {
            continue;
        }
        results.push(HfLiveModel {
            repo_id: repo_id.to_string(),
            downloads,
            likes,
            est_weights_gib,
            fits_weights_in_budget,
        });
        if results.len() >= 10 {
            break;
        }
    }
    Ok(results)
}

fn fmt_ctx(tokens: usize) -> String {
    if tokens == 0 {
        "—".into()
    } else if tokens.is_multiple_of(1024) {
        format!("{}k", tokens / 1024)
    } else {
        format!("{tokens}")
    }
}

pub fn run_recommend(opts: RecommendOptions) -> Result<()> {
    let host = detect_host_mac(&opts);
    let candidates = evaluate_catalog(&host, &opts);
    let recommended = candidates
        .iter()
        .find(|c| c.fit_status != FitStatus::TooLarge)
        .cloned();

    let hf_live_results = if let Some(ref q) = opts.hf_search {
        match query_hf_hub(q, host.usable_budget_gib) {
            Ok(v) => Some(v),
            Err(e) => {
                if !opts.json_mode {
                    eprintln!("Warning: --hf-search skipped ({e})");
                }
                Some(Vec::new())
            }
        }
    } else {
        None
    };

    let report = RecommendReport {
        host: host.clone(),
        target_context: opts.target_context,
        task_filter: opts.task,
        recommended: recommended.clone(),
        candidates: candidates.clone(),
        hf_live_results: hf_live_results.clone(),
    };

    if opts.json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Mac Model Recommender (strict 16-bit unquantized BF16 KV math)");
    println!("================================================================");
    println!(
        "  Host:       {} | {} ({})",
        host.hw_model, host.chip_name, host.gpu_name
    );
    println!(
        "  Memory:     {:.1} GiB unified | {:.2} GiB GPU working set | -{:.1} GiB OS reserve => {:.2} GiB usable",
        host.total_unified_memory_gib,
        host.gpu_working_set_gib,
        host.reserve_gib,
        host.usable_budget_gib
    );
    println!(
        "  Bandwidth:  ~{:.0} GB/s est. | Target context: {} tokens | Metal 4: {} | Apple9+: {}",
        host.estimated_bandwidth_gbps,
        fmt_ctx(opts.target_context),
        if host.supports_metal4 { "yes" } else { "no" },
        if host.supports_apple_gpu_family9 { "yes" } else { "no" }
    );
    if !host.is_native_studio_host {
        println!(
            "  Note:       native `studio serve` requires Metal 4+ (macOS 26+) and Apple GPU Family 9+ (M3/M4/M5+); routing this host to `mlx-lm`."
        );
    }

    if let Some(ref best) = recommended {
        println!();
        println!(
            "Top Pick: {} ({}) [{}]",
            best.name, best.quant, best.runtime_label
        );
        let tps_tag = if best.tps_is_measured {
            "measured"
        } else {
            "est."
        };
        match best.fit_status {
            FitStatus::FitsTargetContext => println!(
                "  Memory:     {:.2} GiB weights + {:.2} GiB BF16 KV @ {} + {:.2} GiB scratch = {:.2} GiB ({:.2} GiB headroom)",
                best.weights_gib,
                best.kv_at_target_ctx_gib,
                fmt_ctx(best.target_context),
                best.scratch_gib,
                best.total_at_target_ctx_gib,
                best.headroom_gib
            ),
            FitStatus::FitsReducedContext => println!(
                "  Memory:     {:.2} GiB weights (fits up to {} strict BF16 KV within {:.2} GiB usable budget; target {} needs {:.2} GiB)",
                best.weights_gib,
                fmt_ctx(best.max_fitting_context),
                host.usable_budget_gib,
                fmt_ctx(best.target_context),
                best.total_at_target_ctx_gib
            ),
            FitStatus::TooLarge => {}
        }
        println!(
            "  Speed:      ~{:.1} tok/s single-stream decode ({tps_tag}) | Max BF16 context: {}",
            best.est_decode_tps,
            fmt_ctx(best.max_fitting_context)
        );
        println!("  HF Repo:    {}", best.hf_repo);
        println!("  Run:        {}", best.serve_command);
        println!("  Why:        {}", best.notes);
    } else {
        println!();
        println!(
            "No curated model fits within {:.2} GiB usable GPU budget (try lowering --context or --reserve-gb).",
            host.usable_budget_gib
        );
    }

    println!();
    println!(
        "{:<6} {:<30} {:<10} {:>7} {:>8} {:>7} {:>7} {:>9}  {}",
        "FIT", "MODEL", "QUANT", "WEIGHTS", "KV@TGT", "TOTAL", "MAX_CTX", "EST_TPS", "RUNTIME"
    );
    println!("{}", "-".repeat(112));
    for c in &candidates {
        let badge = match c.fit_status {
            FitStatus::FitsTargetContext => "FIT",
            FitStatus::FitsReducedContext => "SHORT",
            FitStatus::TooLarge => "OOM",
        };
        let tps_str = if c.fit_status == FitStatus::TooLarge {
            "—".to_string()
        } else if c.tps_is_measured {
            format!("{:.0}*", c.est_decode_tps)
        } else {
            format!("~{:.0}", c.est_decode_tps)
        };
        println!(
            "{:<6} {:<30} {:<10} {:>6.1}G {:>7.1}G {:>6.1}G {:>7} {:>9}  {}",
            badge,
            c.name,
            c.quant,
            c.weights_gib,
            c.kv_at_target_ctx_gib,
            c.total_at_target_ctx_gib,
            fmt_ctx(c.max_fitting_context),
            tps_str,
            c.runtime_label
        );
    }
    println!("  (* = measured on Mac16,9 M4 Max; FIT = full target BF16 KV fits; SHORT = weights fit at reduced BF16 context)");

    if let Some(ref live) = hf_live_results {
        println!();
        println!(
            "Live Hugging Face `mlx-community` matches fitting <= {:.1} GiB weights:",
            (host.usable_budget_gib - 2.0).max(0.0)
        );
        if live.is_empty() {
            println!("  (no matching checkpoints returned)");
        } else {
            for m in live {
                let sz = m
                    .est_weights_gib
                    .map(|g| format!("~{g:.1} GiB"))
                    .unwrap_or_else(|| "size n/a".into());
                println!(
                    "  - {:<56} {:>10} | {} downloads | {} likes",
                    m.repo_id, sz, m.downloads, m.likes
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sim_opts(ram_gb: f64, ctx: usize) -> RecommendOptions {
        RecommendOptions {
            ram_gb_override: Some(ram_gb),
            bw_gbps_override: None,
            target_context: ctx,
            reserve_gib: 4.0,
            task: TaskFocus::All,
            hf_search: None,
            json_mode: false,
        }
    }

    #[test]
    fn parses_context_shorthands() {
        assert_eq!(parse_context_tokens("32k").unwrap(), 32_768);
        assert_eq!(parse_context_tokens("128K").unwrap(), 131_072);
        assert_eq!(parse_context_tokens("256k").unwrap(), 262_144);
        assert_eq!(parse_context_tokens("65536").unwrap(), 65_536);
        assert!(parse_context_tokens("abc").is_err());
    }

    #[test]
    fn qwen3_coder_bf16_kv_math_matches_exact_contract() {
        let host = HostMacSpec {
            hw_model: REFERENCE_HW_MODEL.into(),
            chip_name: "Apple M4 Max".into(),
            gpu_name: "Apple M4 Max".into(),
            total_unified_memory_gib: 64.0,
            gpu_working_set_gib: 51.84,
            reserve_gib: 4.0,
            usable_budget_gib: 47.84,
            estimated_bandwidth_gbps: 546.0,
            supports_metal4: true,
            supports_apple_gpu_family9: true,
            is_native_studio_host: true,
            simulated: false,
            wired_limit_mb: 0,
        };
        let opts = RecommendOptions {
            ram_gb_override: None,
            bw_gbps_override: None,
            target_context: 131_072,
            reserve_gib: 4.0,
            task: TaskFocus::All,
            hf_search: None,
            json_mode: false,
        };
        let evals = evaluate_catalog(&host, &opts);
        // Top pick on 64 GiB M4 Max @ 128k must be native studio Qwen3-Coder-30B-A3B 4-bit!
        let top = &evals[0];
        assert_eq!(top.id, "qwen3-coder-30b-a3b-4bit");
        assert_eq!(top.runtime, RuntimeKind::StudioNative);
        assert!(top.tps_is_measured);
        assert_eq!(top.fit_status, FitStatus::FitsTargetContext);
        assert!((top.kv_at_target_ctx_gib - 12.0).abs() < 1e-6);
        assert_eq!(top.max_fitting_context, 262_144);
    }

    #[test]
    fn scales_recommendations_across_mac_memory_tiers() {
        // 16 GiB Mac @ 32k -> should fit 7B/8B cleanly, never OOM
        let opts16 = sim_opts(16.0, 32_768);
        let host16 = detect_host_mac(&opts16);
        let top16 = &evaluate_catalog(&host16, &opts16)[0];
        assert_eq!(top16.fit_status, FitStatus::FitsTargetContext);
        assert!(top16.weights_gib <= 6.0);

        // 36 GiB Metal 4 + Apple9+ Mac @ 128k -> native studio 30B-A3B fits at reduced BF16 ctx with matching command
        let opts36 = sim_opts(36.0, 131_072);
        let host36 = detect_host_mac(&opts36);
        let evals36 = evaluate_catalog(&host36, &opts36);
        let q30_36 = evals36
            .iter()
            .find(|e| e.id == "qwen3-coder-30b-a3b-4bit")
            .unwrap();
        assert_eq!(q30_36.runtime, RuntimeKind::StudioNative);
        assert!(!q30_36.tps_is_measured);
        assert_eq!(q30_36.fit_status, FitStatus::FitsReducedContext);
        assert!(q30_36.max_fitting_context >= 32_768 && q30_36.max_fitting_context < 131_072);
        assert!(q30_36.serve_command.contains(&format!("--max-seq-len {}", q30_36.max_fitting_context)));

        // 48 GiB Metal 4 + Apple9+ Mac @ 128k -> top pick is native studio Qwen3-Coder-30B-A3B at full 128k!
        let opts48 = sim_opts(48.0, 131_072);
        let host48 = detect_host_mac(&opts48);
        let top48 = &evaluate_catalog(&host48, &opts48)[0];
        assert_eq!(top48.id, "qwen3-coder-30b-a3b-4bit");
        assert_eq!(top48.runtime, RuntimeKind::StudioNative);
        assert_eq!(top48.fit_status, FitStatus::FitsTargetContext);

        // 128 GiB Mac @ 128k -> should pick a large 80B-106B MoE (GLM-4.5-Air or Qwen3-Next-80B)
        let opts128 = sim_opts(128.0, 131_072);
        let host128 = detect_host_mac(&opts128);
        let top128 = &evaluate_catalog(&host128, &opts128)[0];
        assert_eq!(top128.fit_status, FitStatus::FitsTargetContext);
        assert!(top128.total_params_b >= 80.0);

        // 512 GiB Mac @ 128k -> should pick frontier Qwen3-Coder-480B-A35B!
        let opts512 = sim_opts(512.0, 131_072);
        let host512 = detect_host_mac(&opts512);
        let top512 = &evaluate_catalog(&host512, &opts512)[0];
        assert_eq!(top512.fit_status, FitStatus::FitsTargetContext);
        assert_eq!(top512.id, "qwen3-coder-480b-a35b-4bit");
    }
}
