mod loader;
mod parity;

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
    if args
        .iter()
        .any(|a| a == "--model-dir" || a.starts_with("--model-dir="))
    {
        bail!(
            "--model-dir is forbidden by the zero-config symlink contract; use ./models/qwen3-coder-30b-a3b-4bit"
        );
    }

    let json_mode = args.iter().any(|a| a == "--json");
    let cmd = args.first().map(String::as_str).unwrap_or("probe");

    match cmd {
        "probe" => cmd_probe(json_mode),
        "inspect-model" => cmd_inspect_model(json_mode),
        "parity" => cmd_parity(json_mode),
        "bench" => {
            let decode_tokens = parse_usize_flag(&args, "--tokens").unwrap_or(256);
            let max_seq_len = parse_usize_flag(&args, "--max-seq-len").unwrap_or(131_072) as u32;
            cmd_bench(json_mode, decode_tokens, max_seq_len)
        }
        other => bail!(
            "unknown subcommand '{other}'. Usage: studio [probe|inspect-model|parity|bench] [--json]"
        ),
    }
}

fn parse_usize_flag(args: &[String], flag: &str) -> Option<usize> {
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).and_then(|v| v.parse().ok());
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return rest.parse().ok();
        }
    }
    None
}

fn cmd_probe(json_mode: bool) -> Result<()> {
    let mut rt = Metal4Runtime::new()?;
    let device = rt.device_info()?;
    let vec_add = rt.probe_vec_add(1_048_576)?;
    if !vec_add.passed {
        bail!(
            "Metal 4 vec_add correctness failed (max_err={})",
            vec_add.max_abs_error
        );
    }

    let dequant4 = rt.probe_dequant4_gemv(4096, 2048)?;
    if !dequant4.passed {
        bail!(
            "Metal 4 dequant4_gemv parity failed (max_err={})",
            dequant4.max_abs_error
        );
    }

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

fn cmd_parity(json_mode: bool) -> Result<()> {
    let cwd = env::current_dir()?;
    let report = parity::run_parity_check(Path::new(&cwd))?;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Qwen3-Coder-30B-A3B Metal 4 Parity: {} | cold_load={:.0} ms (pack={:.0} ms)",
            if report.passed { "PASS" } else { "FAIL" },
            report.cold_load_ms,
            report.parallel_pack_ms
        );
        println!(
            "  Overall Top-1 Exact Match: {}/{} ({:.2}%) | min_topk_cos={:.6} | max_topk_logit_err={:.5}",
            report.total_top1_exact,
            report.total_steps,
            report.overall_top1_rate * 100.0,
            report.min_topk_cosine_sim,
            report.max_topk_logit_abs_err
        );
        for c in &report.cases {
            println!(
                "  Case {:16}: {}/{} exact | min_cos={:.6} | max_err={:.5} | mean_gpu={:.2} ms ({:.1} tok/s)",
                c.id,
                c.top1_exact_matches,
                c.steps_checked,
                c.min_topk_cosine_sim,
                c.max_topk_logit_abs_err,
                c.mean_gpu_step_ms,
                1000.0 / c.mean_gpu_step_ms.max(1e-6)
            );
            for ld in &c.layer_diffs {
                println!(
                    "    {:12}: l2 exp={:8.4} got={:8.4} (rel={:.2e}) head8_err={:.2e}",
                    ld.stage, ld.expected_l2, ld.actual_l2, ld.l2_rel_err, ld.head8_max_abs_err
                );
            }
            if let Some(ref m) = c.first_mismatch {
                println!("    FIRST MISMATCH: {m}");
            }
        }
    }
    if !report.passed {
        bail!(
            "Parity gate failed: top1={}/{} max_err={:.5}",
            report.total_top1_exact,
            report.total_steps,
            report.max_topk_logit_abs_err
        );
    }
    Ok(())
}

fn cmd_bench(json_mode: bool, decode_tokens: usize, max_seq_len: u32) -> Result<()> {
    let cwd = env::current_dir()?;
    let report = parity::run_decode_bench(Path::new(&cwd), decode_tokens, max_seq_len)?;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Qwen3-Coder-30B-A3B Metal 4 Real Decode Benchmark (KV: {}, max_seq_len={}):",
            report.kv_precision, report.max_seq_len
        );
        println!(
            "  Cold Load:        {:.3} s (parallel pack: {:.0} ms) [mlx-lm baseline: 2.906 s]",
            report.cold_load_s, report.parallel_pack_ms
        );
        println!(
            "  Decode TPS (wall): {:.1} tok/s ({:.2} ms/tok) [mlx-lm baseline: 137.0 tok/s]",
            report.decode_tps_wall, report.mean_host_step_ms
        );
        println!(
            "  Decode TPS (GPU):  {:.1} tok/s ({:.2} ms/tok) -> {:.1} GB/s ({:.1}% of 546 GB/s)",
            report.decode_tps_gpu,
            report.mean_gpu_step_ms,
            report.effective_bandwidth_gbps,
            report.pct_of_546gbps
        );
    }
    Ok(())
}
