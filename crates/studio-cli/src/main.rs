use anyhow::{Result, bail};
use serde::Serialize;
use std::env;
use std::path::Path;
use studio_metal::{BandwidthProbe, Dequant4Probe, DeviceInfo, Metal4Runtime, VecAddProbe};
use studio_model::Qwen3MappedCheckpoint;

#[derive(Serialize)]
struct FullProbeReport {
    device: DeviceInfo,
    vec_add: VecAddProbe,
    dequant4_gemv_4096x2048: Dequant4Probe,
    bandwidth_256mib: BandwidthProbe,
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();

    // Enforce zero-config symlink contract: explicitly reject --model-dir overrides.
    if args.iter().any(|a| a == "--model-dir" || a.starts_with("--model-dir=")) {
        bail!("--model-dir is forbidden by the zero-config symlink contract; use ./models/qwen3-coder-30b-a3b-4bit");
    }

    let json_mode = args.iter().any(|a| a == "--json");
    let cmd = args.first().map(String::as_str).unwrap_or("probe");

    match cmd {
        "probe" => cmd_probe(json_mode),
        "inspect-model" => cmd_inspect_model(json_mode),
        other => bail!("unknown subcommand '{other}'. Usage: studio [probe|inspect-model] [--json]"),
    }
}

fn cmd_probe(json_mode: bool) -> Result<()> {
    let mut rt = Metal4Runtime::new()?;
    let device = rt.device_info()?;
    let vec_add = rt.probe_vec_add(1_048_576)?;
    if !vec_add.passed {
        bail!("Metal 4 vec_add correctness failed (max_err={})", vec_add.max_abs_error);
    }

    // Qwen3-Coder-30B-A3B q_proj shape: 4096 x 2048, 4-bit MLX group_size=64
    let dequant4 = rt.probe_dequant4_gemv(4096, 2048)?;
    if !dequant4.passed {
        bail!(
            "Metal 4 dequant4_gemv parity failed (max_err={})",
            dequant4.max_abs_error
        );
    }

    // 256 MiB streaming read across 8 timed iterations (+1 warmup) to measure unified memory ceiling
    let bw = rt.probe_bandwidth(256 * 1024 * 1024, 8)?;

    let report = FullProbeReport {
        device,
        vec_add,
        dequant4_gemv_4096x2048: dequant4,
        bandwidth_256mib: bw,
    };

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Metal 4 Device: {} ({}) on {} | working set: {:.2} GiB | unified={} metal4={}",
            report.device.device_name,
            report.device.architecture_name,
            report.device.hw_model,
            report.device.recommended_max_working_set_gib,
            report.device.has_unified_memory,
            report.device.supports_metal4
        );
        println!(
            "  vec_add (1M f32):        PASS | gpu={:.3} ms wall={:.3} ms | counter_ticks={} | max_err={:.2e}",
            report.vec_add.gpu_feedback_ms,
            report.vec_add.host_wall_ms,
            report.vec_add.counter_delta_ticks,
            report.vec_add.max_abs_error
        );
        println!(
            "  dequant4_gemv (4096x2048): PASS | gpu={:.3} ms | {:.1} GB/s | counter_ticks={} | max_err={:.2e}",
            report.dequant4_gemv_4096x2048.gpu_feedback_ms,
            report.dequant4_gemv_4096x2048.effective_gbps,
            report.dequant4_gemv_4096x2048.counter_delta_ticks,
            report.dequant4_gemv_4096x2048.max_abs_error
        );
        println!(
            "  bw_read (256 MiB x 8):   {:.1} GB/s ({:.1}% of 546 GB/s) | gpu={:.3} ms | counter_ticks={}",
            report.bandwidth_256mib.bandwidth_gbps,
            report.bandwidth_256mib.pct_of_peak_546gbps,
            report.bandwidth_256mib.gpu_feedback_ms,
            report.bandwidth_256mib.counter_delta_ticks
        );
    }
    Ok(())
}

fn cmd_inspect_model(json_mode: bool) -> Result<()> {
    let cwd = env::current_dir()?;
    let ckpt = Qwen3MappedCheckpoint::open_from_repo_root(Path::new(&cwd))?;
    let info = ckpt.inspection();

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&info)?);
    } else {
        println!(
            "Model: {} -> snapshot {}",
            info.symlink_path, info.resolved_snapshot
        );
        println!(
            "  Shards: {} | Tensors: {} | Zero-copy mmap+parse: {:.2} ms",
            info.shard_count, info.tensor_count, info.mmap_load_ms
        );
        println!(
            "  Weights: {:.2} GiB | KV/tok (strict 16-bit): {} KiB",
            info.memory_budget.weight_gib,
            info.memory_budget.kv_bytes_per_token_fp16 / 1024
        );
        println!(
            "  128k floor total: {:.2} GiB (KV {:.2} GiB) | 256k max total: {:.2} GiB (KV {:.2} GiB)",
            info.memory_budget.total_128k_gib,
            info.memory_budget.kv_128k_gib,
            info.memory_budget.total_256k_gib,
            info.memory_budget.kv_256k_gib
        );
        println!(
            "  Active weights/tok (C=1): {:.3} GB -> 546 GB/s roofline: {:.1} tok/s",
            info.memory_budget.active_decode_weight_gb_per_token,
            info.memory_budget.roofline_short_decode_tps
        );
    }
    Ok(())
}
