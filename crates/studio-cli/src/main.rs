mod loader;
mod parity;
mod recommend;

use anyhow::{Result, bail};
use serde::Serialize;
use std::env;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use studio_metal::draft::QD_DEFAULT_MAX_SEQ_LEN;
use studio_metal::qwen3::{
    Q3_KV_BYTES_PER_TOKEN, Q3_SCRATCH_OVERHEAD_BYTES, q3_kv_bytes_for_seq_len,
};
use studio_metal::qwen4::{
    Q4_HIDDEN_DIM, Q4_KV_BLOCK_SIZE, Q4_MAX_BATCH_TOKENS, Q4_VOCAB_SIZE, Q4BatchRequest,
    Q4StageProfile, Qwen4Metal4Engine,
};
use studio_metal::{
    BandwidthProbe, Dequant4Probe, DeviceInfo, Metal4Runtime, VecAddProbe, require_metal4_apple9,
};
use studio_model::{
    DEFAULT_MODEL_NAME, MAX_CONTEXT_SUPPORTED, MIN_CONTEXT_FLOOR, ModelFamily,
    QWEN4_INDEXER_CACHE_BYTES_PER_TOKEN_BF16, QWEN4_KV_BYTES_PER_TOKEN_FP16,
    QWEN4_MAX_CONTEXT_SUPPORTED, Qwen3MappedCheckpoint, Qwen4MappedCheckpoint,
    Qwen4PleTokenHistory, detect_model_family, validate_model_name,
};
use studio_serve::chat_template::{
    ChatMessage, MessageContent, render_qwen3_chat_template, render_qwen4_chat_template,
};
use studio_serve::hybrid_cache::{
    DEFAULT_HYBRID_SNAPSHOT_SLOTS, MAX_RECOMMENDED_SNAPSHOT_SLOTS, MIN_RECOMMENDED_SNAPSHOT_SLOTS,
};
use studio_serve::sampler::{SamplingParams, TokenSampler};
use studio_serve::scheduler::{
    HybridServingEngine, spawn_hybrid_scheduler, spawn_scheduler_with_draft,
};
use studio_serve::server::{AppState, SERVED_MODEL_ID, serve_http};
use studio_serve::tokenizer::{ModelTokenizer, Qwen3Tokenizer};

#[derive(Serialize)]
struct FullProbeReport {
    device: DeviceInfo,
    vec_add: VecAddProbe,
    dequant4_gemv_4096x2048: Dequant4Probe,
    bandwidth_256mib: BandwidthProbe,
}

fn validate_cli_flags(args: &[String]) -> Result<()> {
    // Enforce zero-config symlink contract: explicitly reject --model-dir overrides.
    if args
        .iter()
        .any(|a| a == "--model-dir" || a.starts_with("--model-dir="))
    {
        bail!(
            "--model-dir is forbidden by the zero-config symlink contract; pass --model <name> to select a symlink under ./models/<name> (default: ./models/{DEFAULT_MODEL_NAME})"
        );
    }
    Ok(())
}

fn parse_model_name_flag(args: &[String]) -> Result<String> {
    for i in 0..args.len() {
        if args[i] == "--model" {
            let val = args.get(i + 1).ok_or_else(|| {
                anyhow::anyhow!("--model requires a symlink name under ./models/<name>")
            })?;
            if val.starts_with("--") {
                bail!("--model requires a symlink name under ./models/<name> (got '{val}')");
            }
            validate_model_name(val)?;
            return Ok(val.clone());
        }
        if let Some(rest) = args[i].strip_prefix("--model=") {
            validate_model_name(rest)?;
            return Ok(rest.to_string());
        }
    }
    Ok(DEFAULT_MODEL_NAME.to_string())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    validate_cli_flags(&args)?;

    let json_mode = args.iter().any(|a| a == "--json");
    let cmd = args.first().map(String::as_str).unwrap_or("probe");

    match cmd {
        "probe" => cmd_probe(json_mode),
        "inspect-model" => {
            let model_name = parse_model_name_flag(&args)?;
            cmd_inspect_model(json_mode, &model_name)
        }
        "parity" => {
            let model_name = parse_model_name_flag(&args)?;
            let cwd = env::current_dir()?;
            match detect_model_family(Path::new(&cwd), &model_name)? {
                ModelFamily::Qwen3Moe => {
                    if args.iter().any(|a| a == "--batch") {
                        parity::run_batch_parity_check(Path::new(&cwd))
                    } else {
                        cmd_parity(json_mode)
                    }
                }
                ModelFamily::Qwen4Moe => {
                    if args.iter().any(|a| a == "--batch") {
                        parity::run_qwen4_batch_parity_check(Path::new(&cwd), &model_name)
                    } else {
                        cmd_qwen4_parity(json_mode, &model_name)
                    }
                }
            }
        }
        "profile" => {
            let model_name = parse_model_name_flag(&args)?;
            let cwd = env::current_dir()?;
            match detect_model_family(Path::new(&cwd), &model_name)? {
                ModelFamily::Qwen3Moe => {
                    if args.iter().any(|a| a == "--batch") {
                        cmd_profile_batch(&model_name)
                    } else {
                        cmd_profile(json_mode, &model_name)
                    }
                }
                ModelFamily::Qwen4Moe => {
                    if args.iter().any(|a| a == "--batch") {
                        cmd_qwen4_profile_batch(&model_name)
                    } else {
                        cmd_qwen4_profile(json_mode, &model_name)
                    }
                }
            }
        }
        "bench" => {
            let model_name = parse_model_name_flag(&args)?;
            let cwd = env::current_dir()?;
            let family = detect_model_family(Path::new(&cwd), &model_name)?;
            let decode_tokens = parse_usize_flag(&args, "--tokens").unwrap_or(256);
            let max_seq_len =
                resolve_max_seq_len_for_family(parse_usize_flag(&args, "--max-seq-len"), family)?;
            let prompt_tokens = parse_usize_flag(&args, "--prompt-tokens")
                .or_else(|| args.iter().any(|a| a == "--32k").then_some(32_768));
            match family {
                ModelFamily::Qwen3Moe => cmd_bench(json_mode, decode_tokens, max_seq_len),
                ModelFamily::Qwen4Moe => {
                    cmd_qwen4_bench(json_mode, &model_name, decode_tokens, max_seq_len, prompt_tokens)
                }
            }
        }
        "generate" => {
            let model_name = parse_model_name_flag(&args)?;
            let cwd = env::current_dir()?;
            let family = detect_model_family(Path::new(&cwd), &model_name)?;
            let prompt = parse_string_flag(&args, "--prompt")
                .unwrap_or_else(|| "Write a concise Rust function to merge overlapping intervals.".into());
            let system = parse_string_flag(&args, "--system");
            let max_tokens = parse_usize_flag(&args, "--max-tokens").unwrap_or(256);
            let temperature = parse_f32_flag(&args, "--temperature").unwrap_or(0.0);
            let max_seq_len =
                resolve_max_seq_len_for_family(parse_usize_flag(&args, "--max-seq-len"), family)?;
            match family {
                ModelFamily::Qwen3Moe => {
                    cmd_generate(&model_name, &prompt, system.as_deref(), max_tokens, temperature, max_seq_len)
                }
                ModelFamily::Qwen4Moe => {
                    cmd_qwen4_generate(&model_name, &prompt, system.as_deref(), max_tokens, temperature, max_seq_len)
                }
            }
        }
        "serve" => {
            let model_name = parse_model_name_flag(&args)?;
            let cwd = env::current_dir()?;
            let family = detect_model_family(Path::new(&cwd), &model_name)?;
            let host = parse_string_flag(&args, "--host").unwrap_or_else(|| "127.0.0.1".into());
            let port = parse_usize_flag(&args, "--port").unwrap_or(8080) as u16;
            let max_seq_len =
                resolve_max_seq_len_for_family(parse_usize_flag(&args, "--max-seq-len"), family)?;
            let snapshot_slots = parse_usize_flag(&args, "--snapshot-slots")
                .unwrap_or(DEFAULT_HYBRID_SNAPSHOT_SLOTS);
            match family {
                ModelFamily::Qwen3Moe => cmd_serve(&model_name, &host, port, max_seq_len),
                ModelFamily::Qwen4Moe => {
                    cmd_qwen4_serve(&model_name, &host, port, max_seq_len, snapshot_slots)
                }
            }
        }
        "recommend" => {
            let ram_gb_override = parse_f64_flag(&args, "--ram-gb");
            let bw_gbps_override = parse_f64_flag(&args, "--bw-gbps");
            let target_context = match parse_string_flag(&args, "--context") {
                Some(raw) => recommend::parse_context_tokens(&raw)?,
                None => MIN_CONTEXT_FLOOR,
            };
            let reserve_gib = parse_f64_flag(&args, "--reserve-gb").unwrap_or(4.0);
            let task = match parse_string_flag(&args, "--task") {
                Some(raw) => recommend::TaskFocus::parse(&raw)?,
                None => recommend::TaskFocus::All,
            };
            let hf_search = parse_optional_string_flag(&args, "--hf-search");
            recommend::run_recommend(recommend::RecommendOptions {
                ram_gb_override,
                bw_gbps_override,
                target_context,
                reserve_gib,
                task,
                hf_search,
                json_mode,
            })
        }
        other => bail!(
            "unknown subcommand '{other}'. Usage: studio [probe|inspect-model|parity|profile|bench|generate|serve|recommend] [--model <name>] [--json]"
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

fn parse_string_flag(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_string());
        }
    }
    None
}

fn parse_f32_flag(args: &[String], flag: &str) -> Option<f32> {
    parse_string_flag(args, flag).and_then(|v| v.parse().ok())
}

fn parse_f64_flag(args: &[String], flag: &str) -> Option<f64> {
    parse_string_flag(args, flag).and_then(|v| v.parse().ok())
}

fn parse_optional_string_flag(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag {
            return match args.get(i + 1) {
                Some(next) if !next.starts_with("--") => Some(next.clone()),
                _ => Some(String::new()),
            };
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_string());
        }
    }
    None
}

const MIN_RUNNABLE_CONTEXT: usize = 4_096;
const QWEN3_30B_4BIT_EST_WEIGHTS_BYTES: u64 = 16 * 1024 * 1024 * 1024 + 64 * 1024 * 1024;
/// Wired GPU WeightArena for Qwen4-35B-A3B active text weights (~18.39 GiB; 10.73 GiB PLE n-grams stay mmap-only).
const QWEN4_35B_4BIT_EST_ACTIVE_WEIGHTS_BYTES: u64 = 18 * 1024 * 1024 * 1024 + 448 * 1024 * 1024;
const QWEN4_SCRATCH_AND_STATE_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
const AUTO_CTX_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Resolves `--max-seq-len`: defaults to 131,072 (128k) whenever it fits inside the host GPU's
/// `recommendedMaxWorkingSetSize`, and otherwise auto-sizes down (4096-aligned, strict 16-bit BF16 KV)
/// for smaller-memory Apple9+ Macs (e.g. 32–36 GiB laptops). Explicit overrides allow
/// `4,096..=262,144` for Qwen3 and `4,096..=1,048,576` for Qwen4, validated against actual
/// working-set memory before allocation.
fn resolve_max_seq_len_for_family(explicit: Option<usize>, family: ModelFamily) -> Result<u32> {
    let max_supported = match family {
        ModelFamily::Qwen3Moe => MAX_CONTEXT_SUPPORTED,
        ModelFamily::Qwen4Moe => QWEN4_MAX_CONTEXT_SUPPORTED,
    };
    if let Some(n) = explicit {
        if n < MIN_RUNNABLE_CONTEXT || n > max_supported {
            bail!(
                "--max-seq-len must be in {}..={} (got {})",
                MIN_RUNNABLE_CONTEXT,
                max_supported,
                n
            );
        }
        return Ok(n as u32);
    }

    let device = require_metal4_apple9()?;
    let (est_weights, kv_per_tok, scratch_overhead) = match family {
        ModelFamily::Qwen3Moe => (
            QWEN3_30B_4BIT_EST_WEIGHTS_BYTES,
            Q3_KV_BYTES_PER_TOKEN,
            Q3_SCRATCH_OVERHEAD_BYTES,
        ),
        ModelFamily::Qwen4Moe => (
            QWEN4_35B_4BIT_EST_ACTIVE_WEIGHTS_BYTES,
            (QWEN4_KV_BYTES_PER_TOKEN_FP16 + QWEN4_INDEXER_CACHE_BYTES_PER_TOKEN_BF16) as u64,
            QWEN4_SCRATCH_AND_STATE_OVERHEAD_BYTES,
        ),
    };
    let kv_128k = match family {
        ModelFamily::Qwen3Moe => q3_kv_bytes_for_seq_len(MIN_CONTEXT_FLOOR as u32),
        ModelFamily::Qwen4Moe => kv_per_tok * (MIN_CONTEXT_FLOOR as u64),
    };
    let needed_128k = est_weights + kv_128k + scratch_overhead;
    if device.recommended_max_working_set_bytes >= needed_128k {
        return Ok(MIN_CONTEXT_FLOOR as u32);
    }

    let fixed_bytes = est_weights + scratch_overhead + AUTO_CTX_HEADROOM_BYTES;
    if device.recommended_max_working_set_bytes <= fixed_bytes {
        // Let the engine loader report the exact InsufficientWorkingSet breakdown.
        return Ok(MIN_RUNNABLE_CONTEXT as u32);
    }

    let avail_kv_bytes = device.recommended_max_working_set_bytes - fixed_bytes;
    let raw_toks = (avail_kv_bytes / kv_per_tok) as usize;
    let aligned_toks = ((raw_toks / 4_096) * 4_096).clamp(MIN_RUNNABLE_CONTEXT, MIN_CONTEXT_FLOOR);
    eprintln!(
        "[studio] GPU working set on {} ({}) is {:.2} GiB (< {:.2} GiB needed for 128k BF16 KV); auto-sizing default --max-seq-len to {} (strict 16-bit bfloat16 KV)",
        device.device_name,
        device.hw_model,
        device.recommended_max_working_set_gib,
        needed_128k as f64 / (1024.0 * 1024.0 * 1024.0),
        aligned_toks
    );
    Ok(aligned_toks as u32)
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
            "Metal 4 Device: {} ({}) on {} | working set: {:.2} GiB | unified={} metal4={} apple9={}",
            report.device.device_name,
            report.device.architecture_name,
            report.device.hw_model,
            report.device.recommended_max_working_set_gib,
            report.device.has_unified_memory,
            report.device.supports_metal4,
            report.device.supports_apple_gpu_family9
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

fn cmd_inspect_model(json_mode: bool, model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    match detect_model_family(Path::new(&cwd), model_name)? {
        ModelFamily::Qwen3Moe => {
            let ckpt =
                Qwen3MappedCheckpoint::open_model_from_repo_root(Path::new(&cwd), model_name)?;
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
        }
        ModelFamily::Qwen4Moe => {
            let ckpt = Qwen4MappedCheckpoint::open_from_repo_root(Path::new(&cwd), model_name)?;
            let info = ckpt.inspection();

            if json_mode {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                println!(
                    "Model: {} -> snapshot {} (Qwen4-MoE hybrid DeltaNet + QSA)",
                    info.symlink_path, info.resolved_snapshot
                );
                println!(
                    "  Shards: {} | Tensors: {} total ({} active text, {} PLE n-gram mmap, {} vision ignored) | mmap+validate: {:.2} ms",
                    info.shard_count,
                    info.total_tensor_count,
                    info.active_text_tensor_count,
                    info.ple_ngram_tensor_count,
                    info.ignored_vision_tensor_count,
                    info.mmap_load_ms
                );
                println!(
                    "  Active GPU WeightArena: {:.2} GiB | PLE n-gram mmap (outside arena): {:.2} GiB | KV/tok (strict 16-bit): {} KiB",
                    info.memory_budget.active_weight_gib,
                    info.memory_budget.ple_ngram_gib,
                    info.memory_budget.kv_bytes_per_token_fp16 / 1024
                );
                println!(
                    "  128k floor wired GPU: {:.2} GiB (KV {:.2} GiB, BF16 indexer {:.2} GiB, recurrent {:.1} MiB) | 256k max: {:.2} GiB",
                    info.memory_budget.total_128k_gpu_gib,
                    info.memory_budget.kv_128k_gib,
                    info.memory_budget.indexer_cache_128k_gib,
                    info.memory_budget.recurrent_state_mib_per_seq,
                    info.memory_budget.total_256k_gpu_gib
                );
                println!(
                    "  Decode traffic/tok (C=1): {:.3} GB ({:.3} GB weights + {:.1} MiB SSM R/W) -> 546 GB/s roofline: {:.1} tok/s",
                    info.memory_budget.total_decode_traffic_gb_per_token,
                    info.memory_budget.active_decode_weight_bytes_per_token as f64 / 1e9,
                    info.memory_budget.recurrent_state_rw_bytes_per_token as f64 / (1024.0 * 1024.0),
                    info.memory_budget.roofline_short_decode_tps
                );
            }
        }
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

fn cmd_profile_batch(model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    let (mut engine, _) = loader::load_qwen3_engine_for_model(Path::new(&cwd), model_name, 36_864)?;
    let pt: Vec<u32> = (0..(36_864 / 16) as u32).collect();
    let toks128: Vec<u32> = (100..228).collect();
    let toks512: Vec<u32> = (100..612).collect();
    let toks1024: Vec<u32> = (100..1124).collect();

    // Warmup
    let _ = engine.prefill_chunk_paged(&toks128, 0, &pt, false)?;

    // 1. Profile B=128 prefill @ pos=4096
    let p_pre4k = engine.profile_batch_prefill(&toks128, 4096, &pt, false)?;
    // 2. Profile B=128 prefill @ pos=16384 (mid-32k)
    let p_pre16k = engine.profile_batch_prefill(&toks128, 16384, &pt, false)?;
    // 2b. Profile B=512 prefill @ pos=16384 (mid-32k pure prefill chunk!)
    let p_pre512_16k = engine.profile_batch_prefill(&toks512, 16384, &pt, false)?;
    // 2c. Profile B=1024 prefill @ pos=16384 (mid-32k 1024-token prefill chunk!)
    let p_pre1024_16k = engine.profile_batch_prefill(&toks1024, 16384, &pt, false)?;
    // 3. Profile B=29 warm-prefix delta @ pos=32768
    let p_warm32k = engine.profile_batch_prefill(&toks128[..29], 32768, &pt, true)?;
    // 4. Profile C=4 batched decode @ pos=4096 (shared prefix!)
    let pt_refs: Vec<&[u32]> = vec![&pt[..300]; 4];
    let p_c4 = engine.profile_batch_decode(&[100, 200, 300, 400], &[4096, 4097, 4098, 4099], &pt_refs)?;
    // 5. Profile C=1 decode @ pos=32768 (Split-KV GQA!)
    let p_c1_32k = engine.profile_token(500, 32768)?;
    // 6. Unprofiled (2-timestamp) batched decode @ 4k: the real step cost without per-stage counter overhead.
    let mut unprofiled = Vec::new();
    for (c, base_pos) in [(2usize, 4096u32), (4, 4096), (8, 4096), (4, 32768), (8, 32768)] {
        let toks: Vec<u32> = (0..c as u32).map(|i| 100 + 100 * i).collect();
        let poss: Vec<u32> = (0..c as u32).map(|i| base_pos + i).collect();
        let refs: Vec<&[u32]> = vec![&pt[..(base_pos as usize / 16) + 44]; c];
        let mut gpu = Vec::new();
        let mut next_ids = Vec::new();
        for _ in 0..24 {
            let out = engine.decode_batch_paged(&toks, &poss, &refs)?;
            gpu.push(out.gpu_ms);
            next_ids = out.next_token_ids[..c].to_vec();
        }
        gpu.sort_by(|a, b| a.total_cmp(b));
        unprofiled.push((c, base_pos, gpu[gpu.len() / 2], gpu[0], next_ids));
    }
    let pt_refs32: Vec<&[u32]> = vec![&pt[..2100]; 4];
    let p_c4_32k = engine.profile_batch_decode(&[100, 200, 300, 400], &[32768, 32769, 32770, 32771], &pt_refs32)?;

    for (label, p, ntok) in [
        ("Prefill B=128 @ 4k", p_pre4k, 128.0),
        ("Prefill B=128 @ 16k", p_pre16k, 128.0),
        ("Prefill B=512 @ 16k", p_pre512_16k, 512.0),
        ("Prefill B=1024 @ 16k", p_pre1024_16k, 1024.0),
        ("Warm Delta B=29 @ 32k", p_warm32k, 29.0),
        ("Decode C=4 @ 4k", p_c4, 4.0),
        ("Decode C=4 @ 32k", p_c4_32k, 4.0),
        ("Decode C=1 @ 32k", p_c1_32k, 1.0),
    ] {
        println!(
            "\n=== {label}: total={:.2} ms ({:.1} tok/s) ===",
            p.total_gpu_ms,
            ntok * 1000.0 / p.total_gpu_ms.max(1e-6)
        );
        for (name, ms) in [
            ("qkv_proj", p.qkv_proj_ms),
            ("qk_rope_kv", p.qk_rope_kv_ms),
            ("gqa_attn", p.gqa_attn_ms),
            ("o_proj", p.o_proj_ms),
            ("rms_norm", p.rms_norm_ms),
            ("router_q8", p.router_q8_ms),
            ("moe_gate_up", p.moe_gate_up_ms),
            ("moe_down", p.moe_down_ms),
            ("lm_head", p.lm_head_ms),
            ("argmax", p.argmax_ms),
        ] {
            println!("  {:14}: {:7.2} ms ({:5.1}%)", name, ms, 100.0 * ms / p.total_gpu_ms.max(1e-6));
        }
    }
    println!();
    for (c, base_pos, med, min, next_ids) in unprofiled {
        println!(
            "Unprofiled Decode C={c} @ {}k: median={med:.2} ms ({:.1} tok/s) min={min:.2} ms next={next_ids:?}",
            base_pos / 1024,
            c as f64 * 1000.0 / med.max(1e-6)
        );
    }
    Ok(())
}

fn cmd_profile(json_mode: bool, model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    let (mut engine, _) = loader::load_qwen3_engine_for_model(Path::new(&cwd), model_name, 2048)?;
    // Warmup 8 steps so GPU clocks are boosted
    for i in 0..8u32 {
        let _ = engine.forward_token(100 + i, i, true, false)?;
    }
    // Average across 16 profiled decode steps
    let iters = 16u32;
    let mut avg = studio_metal::qwen3::Q3StageProfile::default();
    for i in 0..iters {
        let p = engine.profile_token(200 + i, 8 + i)?;
        avg.total_gpu_ms += p.total_gpu_ms;
        avg.embed_ms += p.embed_ms;
        avg.rms_norm_ms += p.rms_norm_ms;
        avg.qkv_proj_ms += p.qkv_proj_ms;
        avg.qk_rope_kv_ms += p.qk_rope_kv_ms;
        avg.gqa_attn_ms += p.gqa_attn_ms;
        avg.o_proj_ms += p.o_proj_ms;
        avg.router_q8_ms += p.router_q8_ms;
        avg.moe_gate_up_ms += p.moe_gate_up_ms;
        avg.moe_down_ms += p.moe_down_ms;
        avg.lm_head_ms += p.lm_head_ms;
        avg.argmax_ms += p.argmax_ms;
        avg.accounted_ms += p.accounted_ms;
    }
    let d = iters as f64;
    avg.total_gpu_ms /= d;
    avg.embed_ms /= d;
    avg.rms_norm_ms /= d;
    avg.qkv_proj_ms /= d;
    avg.qk_rope_kv_ms /= d;
    avg.gqa_attn_ms /= d;
    avg.o_proj_ms /= d;
    avg.router_q8_ms /= d;
    avg.moe_gate_up_ms /= d;
    avg.moe_down_ms /= d;
    avg.lm_head_ms /= d;
    avg.argmax_ms /= d;
    avg.accounted_ms /= d;

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&avg)?);
    } else {
        println!(
            "Metal 4 MTL4CounterHeap Per-Stage Profile (avg of {iters} decode steps, total={:.3} ms = {:.1} tok/s):",
            avg.total_gpu_ms,
            1000.0 / avg.total_gpu_ms.max(1e-6)
        );
        let rows: [(&str, f64, f64); 11] = [
            ("moe_gate_up (48x8x2)", avg.moe_gate_up_ms, 679.48),
            ("moe_down    (48x8)", avg.moe_down_ms, 339.74),
            ("qkv_proj    (48x3)", avg.qkv_proj_ms, 283.12),
            ("o_proj      (48)", avg.o_proj_ms, 226.49),
            ("lm_head     (152k)", avg.lm_head_ms, 175.03),
            ("router_q8   (48)", avg.router_q8_ms, 13.37),
            ("rms_norm    (97)", avg.rms_norm_ms, 0.0),
            ("qk_rope_kv  (48)", avg.qk_rope_kv_ms, 0.0),
            ("gqa_attn    (48)", avg.gqa_attn_ms, 0.0),
            ("argmax      (152k)", avg.argmax_ms, 0.0),
            ("embed_q4    (1)", avg.embed_ms, 0.0),
        ];
        println!("  {:22} {:>8} {:>7} {:>10} {:>10}", "Stage", "Time(ms)", "Share", "WeightsMB", "Eff GB/s");
        for (name, ms, mb) in rows {
            let pct = (ms / avg.total_gpu_ms.max(1e-6)) * 100.0;
            let gbps = if mb > 0.0 && ms > 1e-6 { mb / ms } else { 0.0 };
            if mb > 0.0 {
                println!("  {:22} {:8.3} {:6.1}% {:10.1} {:10.1}", name, ms, pct, mb, gbps);
            } else {
                println!("  {:22} {:8.3} {:6.1}% {:>10} {:>10}", name, ms, pct, "-", "-");
            }
        }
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

fn cmd_generate(
    model_name: &str,
    prompt: &str,
    system: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    max_seq_len: u32,
) -> Result<()> {
    let cwd = env::current_dir()?;
    let tokenizer = Qwen3Tokenizer::from_repo_root(Path::new(&cwd))?;
    let (mut engine, timings) =
        loader::load_qwen3_engine_for_model(Path::new(&cwd), model_name, max_seq_len)?;

    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(ChatMessage {
            role: "system".into(),
            content: Some(MessageContent::Text(sys.into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    messages.push(ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Text(prompt.into())),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    let rendered = render_qwen3_chat_template(&messages, &[], true);
    let prompt_ids = tokenizer.encode(&rendered)?;

    let total_blocks = ((prompt_ids.len() + max_tokens) + 15) / 16;
    let pt: Vec<u32> = (0..total_blocks as u32).collect();

    let t0 = Instant::now();
    let mut pos = 0u32;
    let mut next_tok = 0u32;
    let mut sampler = TokenSampler::new(SamplingParams {
        temperature,
        top_p: tokenizer.defaults().top_p,
        top_k: tokenizer.defaults().top_k,
        repetition_penalty: if temperature <= 1e-6 { 1.0 } else { tokenizer.defaults().repetition_penalty },
        seed: None,
    });
    let mut history = prompt_ids.clone();

    for chunk in prompt_ids.chunks(studio_metal::qwen3::Q3_MAX_BATCH_TOKENS) {
        let is_last = (pos as usize) + chunk.len() == prompt_ids.len();
        let out = engine.prefill_chunk_paged(chunk, pos, &pt, is_last)?;
        pos += chunk.len() as u32;
        if is_last {
            next_tok = if sampler.is_greedy() {
                out.next_token_ids[0]
            } else {
                sampler.sample(engine.batch_logits(0), &history[history.len().saturating_sub(64)..])
            };
        }
    }
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut dec = tokenizer.stream_decoder();
    let mut stdout = io::stdout();
    let t_dec = Instant::now();
    let mut gen_count = 0usize;

    let use_gpu_sample = !sampler.is_greedy();
    let make_sample_cfg = |sampler: &mut TokenSampler| -> Option<studio_metal::qwen3::Q3SampleConfig> {
        if !use_gpu_sample {
            return None;
        }
        let p = sampler.params().clone();
        Some(studio_metal::qwen3::Q3SampleConfig {
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k as u32,
            rep_penalty: p.repetition_penalty,
            rng_seed: sampler.next_gpu_seed(),
            use_sampling: 1,
        })
    };

    if max_tokens > 0 && !tokenizer.is_eos(next_tok) {
        gen_count += 1;
        history.push(next_tok);
        let piece = dec.push(next_tok)?;
        if !piece.is_empty() {
            stdout.write_all(piece.as_bytes())?;
            stdout.flush()?;
        }
        if gen_count < max_tokens {
            if use_gpu_sample {
                let recent_start = history.len().saturating_sub(64);
                engine.set_recent_tokens(&history[recent_start..])?;
            }
            let mut cur_slot: u32 = 0;
            let mut cur_pos: u32 = pos;
            let cfg0 = make_sample_cfg(&mut sampler);
            let mut cur_ev = engine.submit_token_paged_sampled_async(
                cur_slot,
                false,
                next_tok,
                cur_pos,
                &pt,
                cfg0.as_ref(),
            )?;
            while gen_count < max_tokens {
                let next_pos = cur_pos + 1;
                let speculated =
                    if gen_count + 1 < max_tokens && (next_pos as usize) < (max_seq_len as usize) {
                        let next_slot = cur_slot ^ 1;
                        let cfg_next = make_sample_cfg(&mut sampler);
                        let ev_next = engine.submit_token_paged_sampled_async(
                            next_slot,
                            true,
                            0,
                            next_pos,
                            &pt,
                            cfg_next.as_ref(),
                        )?;
                        Some((next_slot, ev_next, next_pos))
                    } else {
                        None
                    };

                let tok = engine.wait_token_paged(cur_slot, cur_ev)?;
                if tokenizer.is_eos(tok) {
                    if let Some((s_slot, s_ev, _)) = speculated {
                        let _ = engine.wait_token_paged(s_slot, s_ev);
                    }
                    break;
                }
                gen_count += 1;
                let piece = dec.push(tok)?;
                if !piece.is_empty() {
                    stdout.write_all(piece.as_bytes())?;
                    stdout.flush()?;
                }
                if gen_count >= max_tokens {
                    if let Some((s_slot, s_ev, _)) = speculated {
                        let _ = engine.wait_token_paged(s_slot, s_ev);
                    }
                    break;
                }
                if let Some((s_slot, s_ev, s_pos)) = speculated {
                    cur_slot = s_slot;
                    cur_ev = s_ev;
                    cur_pos = s_pos;
                } else {
                    break;
                }
            }
        }
    }
    let tail = dec.flush()?;
    if !tail.is_empty() {
        stdout.write_all(tail.as_bytes())?;
    }
    println!();

    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = if gen_count > 1 && dec_s > 0.0 {
        ((gen_count - 1) as f64) / dec_s
    } else {
        0.0
    };
    eprintln!(
        "[studio generate] load={:.2}s | prompt={} tok | gen={} tok | TTFT={:.1} ms | decode={:.1} tok/s",
        timings.total_cold_load_ms / 1000.0,
        prompt_ids.len(),
        gen_count,
        ttft_ms,
        dec_tps
    );
    Ok(())
}

fn cmd_serve(model_name: &str, host: &str, port: u16, max_seq_len: u32) -> Result<()> {
    if (max_seq_len as usize) < MIN_RUNNABLE_CONTEXT
        || (max_seq_len as usize) > QWEN4_MAX_CONTEXT_SUPPORTED
    {
        bail!(
            "--max-seq-len must be in {}..={} (got {})",
            MIN_RUNNABLE_CONTEXT,
            QWEN4_MAX_CONTEXT_SUPPORTED,
            max_seq_len
        );
    }

    let device = require_metal4_apple9()?;

    let cwd = env::current_dir()?;
    let tok_root = cwd.clone();
    let tok_handle = std::thread::spawn(move || Qwen3Tokenizer::from_repo_root(Path::new(&tok_root)));
    let (mut engine, timings) =
        loader::load_qwen3_engine_for_model(Path::new(&cwd), model_name, max_seq_len)?;
    let tokenizer = Arc::new(
        tok_handle
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer loader thread panicked"))??,
    );
    let snapshot = timings.resolved_snapshot.clone();

    // Short GPU clock warmup before accepting live traffic.
    for i in 0..4u32 {
        let _ = engine.forward_token(100 + i, i, true, false)?;
    }

    let draft_max_seq = QD_DEFAULT_MAX_SEQ_LEN.min(max_seq_len);
    let draft_loaded = loader::load_optional_qwen3_draft_engine(Path::new(&cwd), draft_max_seq)?;
    let (draft_engine, draft_status) = match draft_loaded {
        Some((d_eng, load_ms)) => (
            Some(d_eng),
            format!(
                "enabled (./models/qwen3-0.6b-4bit loaded in {:.0} ms, BF16 KV {draft_max_seq} ctx)",
                load_ms
            ),
        ),
        None => (
            None,
            "disabled (optional symlink ./models/qwen3-0.6b-4bit not present or skipped for memory)"
                .to_string(),
        ),
    };

    let num_blocks = engine.num_kv_blocks();
    let scheduler = spawn_scheduler_with_draft(engine, draft_engine, tokenizer.clone());
    let addr: SocketAddr = format!("{host}:{port}").parse()?;

    eprintln!(
        "[studio serve] {} ({}, {}) Metal 4 engine ready in {:.2}s (pack={:.0} ms | working set: {:.2} GiB)",
        device.device_name,
        device.hw_model,
        device.architecture_name,
        timings.total_cold_load_ms / 1000.0,
        timings.parallel_pack_ms,
        device.recommended_max_working_set_gib
    );
    eprintln!(
        "[studio serve] Model: {SERVED_MODEL_ID} (snapshot {snapshot}) | KV: strict 16-bit bfloat16 ({num_blocks} x 16-tok blocks = {max_seq_len} ctx)"
    );
    eprintln!("[studio serve] Speculative decoding: PLD 6-gram active | Draft model: {draft_status}");
    eprintln!(
        "[studio serve] Listening on http://{addr}  (GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions)"
    );

    let state = AppState {
        scheduler,
        tokenizer,
        model_snapshot: snapshot,
        max_seq_len,
        hardware_model: device.hw_model,
        gpu_name: device.device_name,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve_http(addr, state))
}

// ============================================================================
// Qwen4-35B-A3B CLI Commands & HybridServingEngine Adapter
// ============================================================================

fn cmd_qwen4_parity(json_mode: bool, model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    let report = parity::run_qwen4_parity_check(Path::new(&cwd), model_name)?;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Qwen4-35B-A3B Metal 4 Parity: {} | cold_load={:.0} ms (pack={:.0} ms)",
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
        println!(
            "  Prefill-vs-Decode Parity:  {} (cos={:.6}, max_abs_err={:.5}) | Sparse Indexer: {}/{} layers exact (min_overlap={}/512)",
            if report.prefill_vs_decode_passed { "PASS" } else { "FAIL" },
            report.prefill_vs_decode_cos,
            report.prefill_vs_decode_max_abs_err,
            report.sparse_indexer_layers_exact,
            report.sparse_indexer_layers_checked,
            report.min_sparse_indexer_overlap
        );
        for c in &report.cases {
            println!(
                "  Case {:20} ({:4} tok): {}/{} exact | min_cos={:.6} | max_err={:.5} | router_top1={}/{} | mean_gpu={:.2} ms ({:.1} tok/s)",
                c.id,
                c.prompt_tokens,
                c.top1_exact_matches,
                c.steps_checked,
                c.min_topk_cosine_sim,
                c.max_topk_logit_abs_err,
                c.router_top1_matches,
                c.router_layers_checked,
                c.mean_gpu_step_ms,
                1000.0 / c.mean_gpu_step_ms.max(1e-6)
            );
            for ld in &c.layer_diffs {
                println!(
                    "    {:14}: l2 exp={:8.4} got={:8.4} (rel={:.2e}) head8_err={:.2e}",
                    ld.stage, ld.expected_l2, ld.actual_l2, ld.l2_rel_err, ld.head8_max_abs_err
                );
            }
            for id in &c.indexer_diffs {
                if !id.matched {
                    println!(
                        "    INDEXER MISMATCH [{} layer_{}]: {}/{} exact | missing={:?} extra={:?}",
                        id.phase,
                        id.layer_idx,
                        id.exact_overlap,
                        id.expected_count,
                        id.sample_missing,
                        id.sample_extra
                    );
                }
            }
            for hs in &c.high_err_steps {
                println!("    HIGH_ERR: {hs}");
            }
            if let Some(ref m) = c.first_mismatch {
                println!("    FIRST MISMATCH: {m}");
            }
        }
    }
    if !report.passed {
        bail!(
            "Qwen4 parity gate failed: top1={}/{} min_cos={:.6} max_err={:.5} prefill_vs_decode={} sparse_indexer={}/{}",
            report.total_top1_exact,
            report.total_steps,
            report.min_topk_cosine_sim,
            report.max_topk_logit_abs_err,
            report.prefill_vs_decode_passed,
            report.sparse_indexer_layers_exact,
            report.sparse_indexer_layers_checked
        );
    }
    Ok(())
}

fn cmd_qwen4_profile(json_mode: bool, model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    let (mut engine, ple, _) =
        loader::load_qwen4_engine_with_slots(Path::new(&cwd), model_name, 2048, 1, 0)?;
    engine.reset_seq_state(0)?;
    let mut history = ple.new_history();
    let mut ple_buf = vec![0.0f32; Q4_HIDDEN_DIM];

    for i in 0..8u32 {
        ple.gather_token(100 + i, &mut history, &mut ple_buf)?;
        let _ = engine.forward_token(100 + i, i, 0, Some(&ple_buf), true, false)?;
    }

    let iters = 16u32;
    let mut avg = Q4StageProfile::default();
    for i in 0..iters {
        ple.gather_token(200 + i, &mut history, &mut ple_buf)?;
        let p = engine.profile_token(200 + i, 8 + i, 0, Some(&ple_buf))?;
        avg.total_gpu_ms += p.total_gpu_ms;
        avg.embed_ms += p.embed_ms;
        avg.ple_ms += p.ple_ms;
        avg.hc_ms += p.hc_ms;
        avg.linear_attn_ms += p.linear_attn_ms;
        avg.full_attn_ms += p.full_attn_ms;
        avg.indexer_ms += p.indexer_ms;
        avg.router_ms += p.router_ms;
        avg.moe_gate_up_ms += p.moe_gate_up_ms;
        avg.moe_down_ms += p.moe_down_ms;
        avg.lm_head_ms += p.lm_head_ms;
        avg.argmax_ms += p.argmax_ms;
        avg.accounted_ms += p.accounted_ms;
    }
    let d = iters as f64;
    avg.total_gpu_ms /= d;
    avg.embed_ms /= d;
    avg.ple_ms /= d;
    avg.hc_ms /= d;
    avg.linear_attn_ms /= d;
    avg.full_attn_ms /= d;
    avg.indexer_ms /= d;
    avg.router_ms /= d;
    avg.moe_gate_up_ms /= d;
    avg.moe_down_ms /= d;
    avg.lm_head_ms /= d;
    avg.argmax_ms /= d;
    avg.accounted_ms /= d;

    if json_mode {
        println!("{}", serde_json::to_string_pretty(&avg)?);
    } else {
        println!(
            "Qwen4 Metal 4 MTL4CounterHeap Per-Stage Profile (avg of {iters} decode steps, total={:.3} ms = {:.1} tok/s):",
            avg.total_gpu_ms,
            1000.0 / avg.total_gpu_ms.max(1e-6)
        );
        let rows: [(&str, f64); 11] = [
            ("moe_gate_up (40x8+sh)", avg.moe_gate_up_ms),
            ("moe_down    (40x8+sh)", avg.moe_down_ms),
            ("linear_attn (30xDN)", avg.linear_attn_ms),
            ("hc_mix      (81)", avg.hc_ms),
            ("lm_head     (248k)", avg.lm_head_ms),
            ("full_attn   (10xGQA)", avg.full_attn_ms),
            ("router_bf16 (40)", avg.router_ms),
            ("indexer     (10)", avg.indexer_ms),
            ("ple_block   (layer 1)", avg.ple_ms),
            ("argmax      (248k)", avg.argmax_ms),
            ("embed_q4    (1)", avg.embed_ms),
        ];
        println!("  {:24} {:>8} {:>7}", "Stage", "Time(ms)", "Share");
        for (name, ms) in rows {
            let pct = (ms / avg.total_gpu_ms.max(1e-6)) * 100.0;
            println!("  {:24} {:8.3} {:6.1}%", name, ms, pct);
        }
    }
    Ok(())
}

fn cmd_qwen4_profile_batch(model_name: &str) -> Result<()> {
    let cwd = env::current_dir()?;
    let (mut engine, ple, _) =
        loader::load_qwen4_engine_with_slots(Path::new(&cwd), model_name, 36_864, 8, 0)?;
    let pt: Vec<u32> = (0..(36_864 / Q4_KV_BLOCK_SIZE) as u32).collect();
    let toks128: Vec<u32> = (100..228).collect();
    let toks512: Vec<u32> = (100..612).collect();
    let toks1024: Vec<u32> = (100..1124).collect();

    for s in 0..8u32 {
        engine.reset_seq_state(s)?;
    }
    let mut history = ple.new_history();

    let run_prefill_prof = |engine: &mut Qwen4Metal4Engine,
                            history: &mut Qwen4PleTokenHistory,
                            toks: &[u32],
                            start_pos: u32,
                            want_logits: bool|
     -> Result<Q4StageProfile> {
        let pos: Vec<u32> = (start_pos..start_pos + toks.len() as u32).collect();
        let sids = vec![0u32; toks.len()];
        let logit_idx = [(toks.len() - 1) as u32];
        let ple_embeds = ple.gather_batch(toks, history)?;
        let req = Q4BatchRequest {
            token_ids: toks,
            positions: &pos,
            seq_ids: &sids,
            logit_indices: if want_logits { &logit_idx } else { &[] },
            seq_page_tables: &pt,
            page_table_seq_slots: Some(&[0]),
            num_seqs: 1,
            page_table_stride: pt.len() as u32,
            is_single_seq_prefill: true,
            ple_embeds: Some(&ple_embeds),
        };
        Ok(engine.profile_batch(&req)?)
    };

    // Warmup
    let _ = run_prefill_prof(&mut engine, &mut history, &toks128, 0, false)?;

    let p_pre4k = run_prefill_prof(&mut engine, &mut history, &toks128, 4096, false)?;
    let p_pre16k = run_prefill_prof(&mut engine, &mut history, &toks128, 16384, false)?;
    let p_pre512_16k = run_prefill_prof(&mut engine, &mut history, &toks512, 16384, false)?;
    let p_pre1024_16k = run_prefill_prof(&mut engine, &mut history, &toks1024, 16384, false)?;
    let p_warm32k = run_prefill_prof(&mut engine, &mut history, &toks128[..29], 32768, true)?;

    let mut histories: Vec<_> = (0..8).map(|_| ple.new_history()).collect();
    let run_decode_prof = |engine: &mut Qwen4Metal4Engine,
                           histories: &mut [Qwen4PleTokenHistory],
                           c: usize,
                           base_pos: u32|
     -> Result<Q4StageProfile> {
        let slots: Vec<u32> = (0..c as u32).collect();
        let toks: Vec<u32> = (0..c as u32).map(|i| 100 + 100 * i).collect();
        let poss: Vec<u32> = (0..c as u32).map(|i| base_pos + i).collect();
        let logit_idx: Vec<u32> = (0..c as u32).collect();
        let stride = (base_pos as usize / Q4_KV_BLOCK_SIZE) + 16;
        let mut flat_pts = vec![0u32; c * stride];
        for r in 0..c {
            flat_pts[r * stride..(r + 1) * stride].copy_from_slice(&pt[..stride]);
        }
        let ple_embeds = ple.gather_multi_seq(&slots, &toks, histories)?;
        let req = Q4BatchRequest {
            token_ids: &toks,
            positions: &poss,
            seq_ids: &slots,
            logit_indices: &logit_idx,
            seq_page_tables: &flat_pts,
            page_table_seq_slots: Some(&slots),
            num_seqs: c as u32,
            page_table_stride: stride as u32,
            is_single_seq_prefill: false,
            ple_embeds: Some(&ple_embeds),
        };
        Ok(engine.profile_batch(&req)?)
    };

    let p_c4 = run_decode_prof(&mut engine, &mut histories, 4, 4096)?;
    let p_c4_32k = run_decode_prof(&mut engine, &mut histories, 4, 32768)?;

    let mut ple_buf = vec![0.0f32; Q4_HIDDEN_DIM];
    ple.gather_token(500, &mut history, &mut ple_buf)?;
    let p_c1_32k = engine.profile_token(500, 32768, 0, Some(&ple_buf))?;

    let mut unprofiled = Vec::new();
    for (c, base_pos) in [(2usize, 4096u32), (4, 4096), (8, 4096), (4, 32768), (8, 32768)] {
        let slots: Vec<u32> = (0..c as u32).collect();
        let toks: Vec<u32> = (0..c as u32).map(|i| 100 + 100 * i).collect();
        let poss: Vec<u32> = (0..c as u32).map(|i| base_pos + i).collect();
        let logit_idx: Vec<u32> = (0..c as u32).collect();
        let stride = (base_pos as usize / Q4_KV_BLOCK_SIZE) + 16;
        let mut flat_pts = vec![0u32; c * stride];
        for r in 0..c {
            flat_pts[r * stride..(r + 1) * stride].copy_from_slice(&pt[..stride]);
        }
        let mut gpu = Vec::new();
        let mut next_ids = Vec::new();
        for _ in 0..16 {
            let ple_embeds = ple.gather_multi_seq(&slots, &toks, &mut histories)?;
            let req = Q4BatchRequest {
                token_ids: &toks,
                positions: &poss,
                seq_ids: &slots,
                logit_indices: &logit_idx,
                seq_page_tables: &flat_pts,
                page_table_seq_slots: Some(&slots),
                num_seqs: c as u32,
                page_table_stride: stride as u32,
                is_single_seq_prefill: false,
                ple_embeds: Some(&ple_embeds),
            };
            let out = engine.forward_batch(&req)?;
            gpu.push(out.gpu_ms);
            next_ids = out.next_token_ids[..c].to_vec();
        }
        gpu.sort_by(|a, b| a.total_cmp(b));
        unprofiled.push((c, base_pos, gpu[gpu.len() / 2], gpu[0], next_ids));
    }

    for (label, p, ntok) in [
        ("Qwen4 Prefill B=128 @ 4k", p_pre4k, 128.0),
        ("Qwen4 Prefill B=128 @ 16k", p_pre16k, 128.0),
        ("Qwen4 Prefill B=512 @ 16k", p_pre512_16k, 512.0),
        ("Qwen4 Prefill B=1024 @ 16k", p_pre1024_16k, 1024.0),
        ("Qwen4 Warm Delta B=29 @ 32k", p_warm32k, 29.0),
        ("Qwen4 Decode C=4 @ 4k", p_c4, 4.0),
        ("Qwen4 Decode C=4 @ 32k", p_c4_32k, 4.0),
        ("Qwen4 Decode C=1 @ 32k", p_c1_32k, 1.0),
    ] {
        println!(
            "\n=== {label}: total={:.2} ms ({:.1} tok/s) ===",
            p.total_gpu_ms,
            ntok * 1000.0 / p.total_gpu_ms.max(1e-6)
        );
        for (name, ms) in [
            ("embed", p.embed_ms),
            ("ple", p.ple_ms),
            ("hc_mix", p.hc_ms),
            ("linear_attn", p.linear_attn_ms),
            ("indexer", p.indexer_ms),
            ("full_attn", p.full_attn_ms),
            ("router", p.router_ms),
            ("moe_gate_up", p.moe_gate_up_ms),
            ("moe_down", p.moe_down_ms),
            ("lm_head", p.lm_head_ms),
            ("argmax", p.argmax_ms),
        ] {
            println!(
                "  {:14}: {:7.2} ms ({:5.1}%)",
                name,
                ms,
                100.0 * ms / p.total_gpu_ms.max(1e-6)
            );
        }
    }
    println!();
    for (c, base_pos, med, min, next_ids) in unprofiled {
        println!(
            "Qwen4 Unprofiled Decode C={c} @ {}k: median={med:.2} ms ({:.1} tok/s) min={min:.2} ms next={next_ids:?}",
            base_pos / 1024,
            c as f64 * 1000.0 / med.max(1e-6)
        );
    }
    Ok(())
}

fn cmd_qwen4_bench(
    json_mode: bool,
    model_name: &str,
    decode_tokens: usize,
    max_seq_len: u32,
    prompt_tokens: Option<usize>,
) -> Result<()> {
    let cwd = env::current_dir()?;
    let report = parity::run_qwen4_decode_bench(
        Path::new(&cwd),
        model_name,
        decode_tokens,
        max_seq_len,
        prompt_tokens,
    )?;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Qwen4-35B-A3B Metal 4 Real Decode Benchmark (KV: {}, max_seq_len={}, prompt_tokens={}):",
            report.kv_precision, report.max_seq_len, report.prompt_tokens
        );
        println!(
            "  Cold Load:         {:.3} s (parallel pack: {:.0} ms) [mlx-lm baseline: 5.211 s]",
            report.cold_load_s, report.parallel_pack_ms
        );
        println!(
            "  Prefill:           {:.1} ms ({:.1} tok/s)",
            report.prefill_wall_ms,
            (report.prompt_tokens as f64) * 1000.0 / report.prefill_wall_ms.max(1e-6)
        );
        println!(
            "  Decode TPS (wall): {:.1} tok/s ({:.2} ms/tok) [mlx-lm baseline: 74.9 short / 65.8 @ 32k]",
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

fn cmd_qwen4_generate(
    model_name: &str,
    prompt: &str,
    system: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    max_seq_len: u32,
) -> Result<()> {
    let cwd = env::current_dir()?;
    let tokenizer = ModelTokenizer::from_model_name(Path::new(&cwd), model_name)?;
    let (mut engine, ple, timings) =
        loader::load_qwen4_engine_with_slots(Path::new(&cwd), model_name, max_seq_len, 1, 0)?;

    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(ChatMessage {
            role: "system".into(),
            content: Some(MessageContent::Text(sys.into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    messages.push(ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Text(prompt.into())),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    let rendered = render_qwen4_chat_template(&messages, &[], true);
    let prompt_ids = tokenizer.encode(&rendered)?;

    let total_blocks = ((prompt_ids.len() + max_tokens) + (Q4_KV_BLOCK_SIZE - 1)) / Q4_KV_BLOCK_SIZE;
    let pt: Vec<u32> = (0..total_blocks as u32).collect();

    engine.reset_seq_state(0)?;
    let mut ple_history = ple.new_history();
    let mut ple_buf = vec![0.0f32; Q4_HIDDEN_DIM];

    let mut sampler = TokenSampler::new(SamplingParams {
        temperature,
        top_p: tokenizer.defaults().top_p,
        top_k: tokenizer.defaults().top_k,
        repetition_penalty: if temperature <= 1e-6 {
            1.0
        } else {
            tokenizer.defaults().repetition_penalty
        },
        seed: None,
    });
    let mut history = prompt_ids.clone();

    let t0 = Instant::now();
    let mut pos = 0u32;
    let mut next_tok = 0u32;
    for chunk in prompt_ids.chunks(Q4_MAX_BATCH_TOKENS) {
        let is_last = (pos as usize) + chunk.len() == prompt_ids.len();
        if chunk.len() == 1 {
            ple.gather_token(chunk[0], &mut ple_history, &mut ple_buf)?;
            let step = engine.forward_token_paged(chunk[0], pos, 0, Some(&ple_buf), &pt, is_last)?;
            pos += 1;
            if is_last {
                next_tok = if sampler.is_greedy() {
                    step.next_token_id
                } else {
                    sampler.sample(engine.logits(), &history[history.len().saturating_sub(64)..])
                };
            }
        } else {
            let pos_vec: Vec<u32> = (pos..pos + chunk.len() as u32).collect();
            let sid_vec = vec![0u32; chunk.len()];
            let logit_idx = [(chunk.len() - 1) as u32];
            let ple_embeds = ple.gather_batch(chunk, &mut ple_history)?;
            let req = Q4BatchRequest {
                token_ids: chunk,
                positions: &pos_vec,
                seq_ids: &sid_vec,
                logit_indices: if is_last { &logit_idx } else { &[] },
                seq_page_tables: &pt,
                page_table_seq_slots: Some(&[0]),
                num_seqs: 1,
                page_table_stride: pt.len() as u32,
                is_single_seq_prefill: true,
                ple_embeds: Some(&ple_embeds),
            };
            let out = engine.forward_batch(&req)?;
            pos += chunk.len() as u32;
            if is_last {
                next_tok = if sampler.is_greedy() {
                    out.next_token_ids[0]
                } else {
                    sampler.sample(
                        &engine.batch_logits(1)[..Q4_VOCAB_SIZE],
                        &history[history.len().saturating_sub(64)..],
                    )
                };
            }
        }
    }
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut dec = tokenizer.stream_decoder();
    let mut stdout = io::stdout();
    let t_dec = Instant::now();
    let mut gen_count = 0usize;

    while gen_count < max_tokens && !tokenizer.is_eos(next_tok) {
        gen_count += 1;
        history.push(next_tok);
        let piece = dec.push(next_tok)?;
        if !piece.is_empty() {
            stdout.write_all(piece.as_bytes())?;
            stdout.flush()?;
        }
        if gen_count >= max_tokens || (pos as usize) + 1 >= (max_seq_len as usize) {
            break;
        }
        ple.gather_token(next_tok, &mut ple_history, &mut ple_buf)?;
        let step = engine.forward_token_paged(next_tok, pos, 0, Some(&ple_buf), &pt, true)?;
        pos += 1;
        next_tok = if sampler.is_greedy() {
            step.next_token_id
        } else {
            sampler.sample(engine.logits(), &history[history.len().saturating_sub(64)..])
        };
    }

    let tail = dec.flush()?;
    if !tail.is_empty() {
        stdout.write_all(tail.as_bytes())?;
    }
    println!();

    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = if gen_count > 1 && dec_s > 0.0 {
        ((gen_count - 1) as f64) / dec_s
    } else {
        0.0
    };
    eprintln!(
        "[studio generate qwen4] load={:.2}s | prompt={} tok | gen={} tok | TTFT={:.1} ms | decode={:.1} tok/s",
        timings.total_cold_load_ms / 1000.0,
        prompt_ids.len(),
        gen_count,
        ttft_ms,
        dec_tps
    );
    Ok(())
}

struct Qwen4HybridEngineAdapter {
    engine: Qwen4Metal4Engine,
    ple: loader::Qwen4PleGatherer,
    histories: Vec<Qwen4PleTokenHistory>,
    ple_scratch: Vec<f32>,
    ple_batch_scratch: Vec<f32>,
    flat_pts_scratch: Vec<u32>,
    logit_idx_scratch: Vec<u32>,
    last_logits_from_batch: bool,
    last_batch_logit_count: usize,
}

impl Qwen4HybridEngineAdapter {
    fn new(engine: Qwen4Metal4Engine, ple: loader::Qwen4PleGatherer) -> Self {
        let slots = engine.max_active_seqs() as usize;
        let histories = (0..slots).map(|_| ple.new_history()).collect();
        Self {
            engine,
            ple,
            histories,
            ple_scratch: vec![0.0f32; Q4_HIDDEN_DIM],
            ple_batch_scratch: Vec::with_capacity(slots * Q4_HIDDEN_DIM),
            flat_pts_scratch: Vec::with_capacity(slots * 256),
            logit_idx_scratch: Vec::with_capacity(slots),
            last_logits_from_batch: false,
            last_batch_logit_count: 0,
        }
    }
}

impl HybridServingEngine for Qwen4HybridEngineAdapter {
    fn max_seq_len(&self) -> u32 {
        self.engine.max_seq_len()
    }

    fn num_kv_blocks(&self) -> usize {
        (self.engine.max_seq_len() as usize) / Q4_KV_BLOCK_SIZE
    }

    fn max_batch_seqs(&self) -> usize {
        self.engine.max_active_seqs() as usize
    }

    fn max_prefill_chunk(&self) -> usize {
        Q4_MAX_BATCH_TOKENS
    }

    fn num_snapshot_slots(&self) -> usize {
        self.engine.max_snapshot_slots() as usize
    }

    fn reset_seq_state(&mut self, seq_slot: u32) -> Result<()> {
        let hist = self.histories.get_mut(seq_slot as usize).ok_or_else(|| {
            anyhow::anyhow!("Qwen4 seq_slot {seq_slot} out of range")
        })?;
        hist.reset();
        self.engine.reset_seq_state(seq_slot)?;
        Ok(())
    }

    fn save_recurrent_snapshot(&mut self, seq_slot: u32, snapshot_slot: u32) -> Result<()> {
        let prev = self
            .histories
            .get(seq_slot as usize)
            .ok_or_else(|| anyhow::anyhow!("Qwen4 seq_slot {seq_slot} out of range"))?
            .prev_tokens;
        self.engine
            .save_recurrent_snapshot(seq_slot, snapshot_slot, prev)?;
        Ok(())
    }

    fn restore_recurrent_snapshot(&mut self, snapshot_slot: u32, seq_slot: u32) -> Result<()> {
        let prev = self
            .engine
            .restore_recurrent_snapshot(snapshot_slot, seq_slot)?;
        let hist = self.histories.get_mut(seq_slot as usize).ok_or_else(|| {
            anyhow::anyhow!("Qwen4 seq_slot {seq_slot} out of range")
        })?;
        hist.prev_tokens = prev;
        Ok(())
    }

    fn prefill_chunk_paged(
        &mut self,
        seq_slot: u32,
        tokens: &[u32],
        start_pos: u32,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<u32> {
        let hist = self.histories.get_mut(seq_slot as usize).ok_or_else(|| {
            anyhow::anyhow!("Qwen4 seq_slot {seq_slot} out of range")
        })?;
        let ple_embeds = self.ple.gather_batch(tokens, hist)?;
        let positions: Vec<u32> = (start_pos..start_pos + tokens.len() as u32).collect();
        let seq_ids = vec![seq_slot; tokens.len()];
        let logit_idx = [(tokens.len() - 1) as u32];
        let req = Q4BatchRequest {
            token_ids: tokens,
            positions: &positions,
            seq_ids: &seq_ids,
            logit_indices: if compute_logits { &logit_idx } else { &[] },
            seq_page_tables: page_table,
            page_table_seq_slots: Some(&[seq_slot]),
            num_seqs: 1,
            page_table_stride: page_table.len() as u32,
            is_single_seq_prefill: true,
            ple_embeds: Some(&ple_embeds),
        };
        let out = self.engine.forward_batch(&req)?;
        self.last_logits_from_batch = true;
        self.last_batch_logit_count = usize::from(compute_logits);
        Ok(if compute_logits {
            out.next_token_ids[0]
        } else {
            0
        })
    }

    fn forward_token_paged(
        &mut self,
        seq_slot: u32,
        token_id: u32,
        pos: u32,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<u32> {
        let hist = self.histories.get_mut(seq_slot as usize).ok_or_else(|| {
            anyhow::anyhow!("Qwen4 seq_slot {seq_slot} out of range")
        })?;
        self.ple
            .gather_token(token_id, hist, &mut self.ple_scratch)?;
        let out = self.engine.forward_token_paged(
            token_id,
            pos,
            seq_slot,
            Some(&self.ple_scratch),
            page_table,
            compute_logits,
        )?;
        self.last_logits_from_batch = false;
        self.last_batch_logit_count = usize::from(compute_logits);
        Ok(out.next_token_id)
    }

    fn decode_batch_paged(
        &mut self,
        seq_slots: &[u32],
        token_ids: &[u32],
        positions: &[u32],
        page_tables: &[&[u32]],
    ) -> Result<Vec<u32>> {
        let c = seq_slots.len();
        self.ple.gather_multi_seq_into(
            seq_slots,
            token_ids,
            &mut self.histories,
            &mut self.ple_batch_scratch,
        )?;
        let stride = page_tables.iter().map(|pt| pt.len()).max().unwrap_or(1);
        self.flat_pts_scratch.clear();
        self.flat_pts_scratch.resize(c * stride, 0u32);
        for (i, pt) in page_tables.iter().enumerate() {
            self.flat_pts_scratch[i * stride..i * stride + pt.len()].copy_from_slice(pt);
        }
        self.logit_idx_scratch.clear();
        self.logit_idx_scratch.extend(0..c as u32);
        let req = Q4BatchRequest {
            token_ids,
            positions,
            seq_ids: seq_slots,
            logit_indices: &self.logit_idx_scratch,
            seq_page_tables: &self.flat_pts_scratch,
            page_table_seq_slots: Some(seq_slots),
            num_seqs: c as u32,
            page_table_stride: stride as u32,
            is_single_seq_prefill: false,
            ple_embeds: Some(&self.ple_batch_scratch),
        };
        let out = self.engine.forward_batch(&req)?;
        self.last_logits_from_batch = true;
        self.last_batch_logit_count = c;
        Ok(out.next_token_ids[..c].to_vec())
    }

    fn batch_logits(&self, batch_idx: usize) -> &[f32] {
        if !self.last_logits_from_batch {
            debug_assert_eq!(batch_idx, 0);
            self.engine.logits()
        } else {
            let all = self.engine.batch_logits(self.last_batch_logit_count);
            &all[batch_idx * Q4_VOCAB_SIZE..(batch_idx + 1) * Q4_VOCAB_SIZE]
        }
    }
}

fn cmd_qwen4_serve(
    model_name: &str,
    host: &str,
    port: u16,
    max_seq_len: u32,
    snapshot_slots: usize,
) -> Result<()> {
    if (max_seq_len as usize) < MIN_RUNNABLE_CONTEXT
        || (max_seq_len as usize) > QWEN4_MAX_CONTEXT_SUPPORTED
    {
        bail!(
            "--max-seq-len must be in {}..={} (got {})",
            MIN_RUNNABLE_CONTEXT,
            QWEN4_MAX_CONTEXT_SUPPORTED,
            max_seq_len
        );
    }
    if !(MIN_RECOMMENDED_SNAPSHOT_SLOTS..=MAX_RECOMMENDED_SNAPSHOT_SLOTS).contains(&snapshot_slots) {
        bail!(
            "--snapshot-slots for Qwen4 must be in {}..={} (got {})",
            MIN_RECOMMENDED_SNAPSHOT_SLOTS,
            MAX_RECOMMENDED_SNAPSHOT_SLOTS,
            snapshot_slots
        );
    }

    let device = require_metal4_apple9()?;
    let cwd = env::current_dir()?;
    let tok_root = cwd.clone();
    let tok_model = model_name.to_string();
    let tok_handle =
        std::thread::spawn(move || ModelTokenizer::from_model_name(Path::new(&tok_root), &tok_model));

    let (mut engine, ple, timings) = loader::load_qwen4_engine_for_model(
        Path::new(&cwd),
        model_name,
        max_seq_len,
        snapshot_slots as u32,
    )?;
    let tokenizer = Arc::new(
        tok_handle
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer loader thread panicked"))??,
    );
    let snapshot = timings.resolved_snapshot.clone();

    // Short GPU clock warmup before accepting live traffic, then reset slot 0 cleanly.
    engine.reset_seq_state(0)?;
    let mut warm_hist = ple.new_history();
    let mut warm_ple = vec![0.0f32; Q4_HIDDEN_DIM];
    for i in 0..4u32 {
        ple.gather_token(100 + i, &mut warm_hist, &mut warm_ple)?;
        let _ = engine.forward_token(100 + i, i, 0, Some(&warm_ple), true, false)?;
    }
    engine.reset_seq_state(0)?;

    let num_blocks = (engine.max_seq_len() as usize) / Q4_KV_BLOCK_SIZE;
    let adapter = Qwen4HybridEngineAdapter::new(engine, ple);
    let scheduler = spawn_hybrid_scheduler(adapter, tokenizer.clone());
    let addr: SocketAddr = format!("{host}:{port}").parse()?;

    eprintln!(
        "[studio serve] {} ({}, {}) Qwen4 Metal 4 engine ready in {:.2}s (pack={:.0} ms | arena={:.2} GiB | working set: {:.2} GiB)",
        device.device_name,
        device.hw_model,
        device.architecture_name,
        timings.total_cold_load_ms / 1000.0,
        timings.parallel_pack_ms,
        timings.arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        device.recommended_max_working_set_gib
    );
    eprintln!(
        "[studio serve] Model: {} (snapshot {snapshot}) | KV: strict 16-bit bfloat16 ({num_blocks} x 16-tok blocks = {max_seq_len} ctx) | Hybrid recurrent snapshots: {snapshot_slots} slots",
        tokenizer.model_name()
    );
    eprintln!("[studio serve] Speculative decoding: disabled (Qwen4 hybrid DeltaNet + QSA v1)");
    eprintln!(
        "[studio serve] Listening on http://{addr}  (GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions)"
    );

    let state = AppState {
        scheduler,
        tokenizer,
        model_snapshot: snapshot,
        max_seq_len,
        hardware_model: device.hw_model,
        gpu_name: device.device_name,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve_http(addr, state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_model_flag_defaults_to_qwen3_and_rejects_model_dir_and_traversal() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();

        // Default model preserves Qwen3 unchanged
        assert_eq!(
            parse_model_name_flag(&s(&["inspect-model"])).unwrap(),
            DEFAULT_MODEL_NAME
        );
        assert_eq!(
            parse_model_name_flag(&s(&["inspect-model", "--model", "qwen4-35b-a3b-4bit"])).unwrap(),
            "qwen4-35b-a3b-4bit"
        );
        assert_eq!(
            parse_model_name_flag(&s(&["serve", "--model=qwen4-35b-a3b-4bit-text"])).unwrap(),
            "qwen4-35b-a3b-4bit-text"
        );

        // Missing value or path traversal must fail loudly
        assert!(parse_model_name_flag(&s(&["inspect-model", "--model"])).is_err());
        assert!(parse_model_name_flag(&s(&["inspect-model", "--model", "--json"])).is_err());
        assert!(parse_model_name_flag(&s(&["inspect-model", "--model", "../qwen4"])).is_err());
        assert!(parse_model_name_flag(&s(&["inspect-model", "--model=/tmp/qwen4"])).is_err());
        assert!(parse_model_name_flag(&s(&["inspect-model", "--model", "models/qwen4"])).is_err());

        // --model-dir remains strictly forbidden
        assert!(validate_cli_flags(&s(&["serve", "--model-dir", "/tmp/x"])).is_err());
        assert!(validate_cli_flags(&s(&["bench", "--model-dir=/tmp/x"])).is_err());
        assert!(validate_cli_flags(&s(&["serve", "--model", "qwen4-35b-a3b-4bit"])).is_ok());
    }

    #[test]
    fn max_seq_len_allows_1m_for_qwen4_and_caps_qwen3_at_256k() {
        assert_eq!(
            resolve_max_seq_len_for_family(Some(524_288), ModelFamily::Qwen4Moe).unwrap(),
            524_288
        );
        assert_eq!(
            resolve_max_seq_len_for_family(Some(1_048_576), ModelFamily::Qwen4Moe).unwrap(),
            1_048_576
        );
        assert!(resolve_max_seq_len_for_family(Some(1_048_577), ModelFamily::Qwen4Moe).is_err());

        assert_eq!(
            resolve_max_seq_len_for_family(Some(262_144), ModelFamily::Qwen3Moe).unwrap(),
            262_144
        );
        assert!(resolve_max_seq_len_for_family(Some(524_288), ModelFamily::Qwen3Moe).is_err());
    }
}
