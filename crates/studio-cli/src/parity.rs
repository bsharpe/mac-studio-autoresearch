use crate::loader::load_qwen3_engine;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    cases: Vec<GoldenCase>,
}

#[derive(Debug, Deserialize)]
struct GoldenCase {
    id: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    steps: Vec<GoldenStep>,
    layer_checkpoints: Vec<GoldenLayerCheckpoint>,
}

#[derive(Debug, Deserialize)]
struct GoldenStep {
    step: usize,
    argmax_id: u32,
    argmax_logit: f32,
    topk_ids: Vec<u32>,
    topk_logits: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct GoldenLayerCheckpoint {
    stage: String,
    last_tok_l2: f32,
    last_tok_head8: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct LayerDiff {
    pub stage: String,
    pub expected_l2: f32,
    pub actual_l2: f32,
    pub l2_rel_err: f32,
    pub head8_max_abs_err: f32,
}

#[derive(Debug, Serialize)]
pub struct CaseParityReport {
    pub id: String,
    pub steps_checked: usize,
    pub top1_exact_matches: usize,
    pub top1_match_rate: f64,
    pub min_topk_cosine_sim: f64,
    pub max_topk_logit_abs_err: f32,
    pub mean_gpu_step_ms: f64,
    pub layer_diffs: Vec<LayerDiff>,
    pub first_mismatch: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ParityReport {
    pub passed: bool,
    pub cold_load_ms: f64,
    pub parallel_pack_ms: f64,
    pub arena_alloc_ms: f64,
    pub engine_init_ms: f64,
    pub total_steps: usize,
    pub total_top1_exact: usize,
    pub overall_top1_rate: f64,
    pub min_topk_cosine_sim: f64,
    pub max_topk_logit_abs_err: f32,
    pub cases: Vec<CaseParityReport>,
}

#[derive(Debug, Serialize)]
pub struct DecodeBenchReport {
    pub is_real_model: bool,
    pub kv_precision: String,
    pub max_seq_len: u32,
    pub cold_load_s: f64,
    pub parallel_pack_ms: f64,
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_wall_ms: f64,
    pub decode_wall_s: f64,
    pub decode_tps_wall: f64,
    pub decode_tps_gpu: f64,
    pub mean_gpu_step_ms: f64,
    pub mean_host_step_ms: f64,
    pub effective_bandwidth_gbps: f64,
    pub pct_of_546gbps: f64,
    pub generated_token_ids_head16: Vec<u32>,
}

fn l2_norm(v: &[f32]) -> f32 {
    let s: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (s.sqrt()) as f32
}

pub fn run_parity_check(repo_root: &Path) -> Result<ParityReport> {
    let golden_path = repo_root.join("evals/golden_qwen3_coder_30b_a3b_4bit.json");
    let raw = fs::read_to_string(&golden_path)
        .with_context(|| format!("failed to read {}", golden_path.display()))?;
    let fixture: GoldenFixture = serde_json::from_str(&raw)?;

    // 2048 KV slots is plenty for golden parity checks and keeps test cycle fast (<150 MiB KV).
    let (mut engine, timings) = load_qwen3_engine(repo_root, 2048)?;

    let mut case_reports = Vec::new();
    let mut total_steps = 0usize;
    let mut total_exact = 0usize;
    let mut global_max_err = 0.0f32;
    let mut global_min_cos = 1.0f64;

    for case in &fixture.cases {
        let prompt_len = case.prompt_ids.len();
        let mut max_topk_err = 0.0f32;
        let mut min_topk_cos = 1.0f64;
        let mut exact_matches = 0usize;
        let mut first_mismatch: Option<String> = None;
        let mut gpu_ms_sum = 0.0f64;
        let mut gpu_ms_cnt = 0usize;

        // 1. Run prompt tokens sequentially, capturing logits & layer trace on the final prompt token.
        let mut last_step = None;
        for (idx, &tok) in case.prompt_ids.iter().enumerate() {
            let is_last = idx + 1 == prompt_len;
            let step = engine.forward_token(tok, idx as u32, is_last, is_last)?;
            if is_last {
                gpu_ms_sum += step.gpu_feedback_ms;
                gpu_ms_cnt += 1;
                last_step = Some(step);
            }
        }

        // Compare layer checkpoints on last prompt token
        let trace_slots = *engine.trace_slots();
        let mut layer_diffs = Vec::new();
        for (slot_idx, expected) in case.layer_checkpoints.iter().enumerate() {
            let actual = &trace_slots[slot_idx];
            let actual_l2 = l2_norm(actual);
            let l2_rel_err = (actual_l2 - expected.last_tok_l2).abs()
                / expected.last_tok_l2.abs().max(1e-6);
            let mut head8_err = 0.0f32;
            for (i, &exp_v) in expected.last_tok_head8.iter().enumerate() {
                let d = (actual[i] - exp_v).abs();
                if d > head8_err {
                    head8_err = d;
                }
            }
            layer_diffs.push(LayerDiff {
                stage: expected.stage.clone(),
                expected_l2: expected.last_tok_l2,
                actual_l2,
                l2_rel_err,
                head8_max_abs_err: head8_err,
            });
        }

        // Check step 0 (prefill_last) logits & argmax
        let mut cur_step = last_step.unwrap();
        let mut pos = prompt_len as u32;

        for (step_idx, gstep) in case.steps.iter().enumerate() {
            if step_idx > 0 {
                // Teacher-force the golden previous token? Wait: test FREE-RUNNING greedy!
                // If we match 100%, free-running and teacher-forced are identical!
                let prev_tok = case.generated_ids[step_idx - 1];
                cur_step = engine.forward_token(prev_tok, pos, true, false)?;
                gpu_ms_sum += cur_step.gpu_feedback_ms;
                gpu_ms_cnt += 1;
                pos += 1;
            }

            let logits = engine.logits();
            let mut dot_ab = 0.0f64;
            let mut norm_a = 0.0f64;
            let mut norm_b = 0.0f64;
            for (&tid, &exp_logit) in gstep.topk_ids.iter().zip(gstep.topk_logits.iter()) {
                let got_logit = logits[tid as usize];
                let err = (got_logit - exp_logit).abs();
                if err > max_topk_err {
                    max_topk_err = err;
                }
                let a = exp_logit as f64;
                let b = got_logit as f64;
                dot_ab += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
            let cos = dot_ab / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
            if cos < min_topk_cos {
                min_topk_cos = cos;
            }

            let is_exact_tie_winner = cur_step.next_token_id == gstep.argmax_id
                || gstep
                    .topk_ids
                    .iter()
                    .zip(gstep.topk_logits.iter())
                    .any(|(&tid, &lg)| {
                        tid == cur_step.next_token_id
                            && (lg - gstep.argmax_logit).abs() < 1e-4
                    });

            if is_exact_tie_winner {
                exact_matches += 1;
            } else if first_mismatch.is_none() {
                let got_id = cur_step.next_token_id;
                first_mismatch = Some(format!(
                    "step {}: expected token {} (logit {:.4}, our_logit {:.4}), got {} (our_logit {:.4})",
                    gstep.step,
                    gstep.argmax_id,
                    gstep.argmax_logit,
                    logits[gstep.argmax_id as usize],
                    got_id,
                    logits[got_id as usize],
                ));
            }
        }

        let steps_checked = case.steps.len();
        total_steps += steps_checked;
        total_exact += exact_matches;
        if max_topk_err > global_max_err {
            global_max_err = max_topk_err;
        }
        if min_topk_cos < global_min_cos {
            global_min_cos = min_topk_cos;
        }

        case_reports.push(CaseParityReport {
            id: case.id.clone(),
            steps_checked,
            top1_exact_matches: exact_matches,
            top1_match_rate: (exact_matches as f64) / (steps_checked as f64),
            min_topk_cosine_sim: min_topk_cos,
            max_topk_logit_abs_err: max_topk_err,
            mean_gpu_step_ms: gpu_ms_sum / (gpu_ms_cnt.max(1) as f64),
            layer_diffs,
            first_mismatch,
        });
    }

    let overall_rate = (total_exact as f64) / (total_steps.max(1) as f64);
    // FP32 activations vs MLX BF16 activations: require 100% greedy top-1 exact match
    // AND top-16 logit cosine similarity >= 0.999 across every single step.
    let passed = overall_rate >= 1.0 && global_min_cos >= 0.999;

    Ok(ParityReport {
        passed,
        cold_load_ms: timings.total_cold_load_ms,
        parallel_pack_ms: timings.parallel_pack_ms,
        arena_alloc_ms: timings.arena_alloc_ms,
        engine_init_ms: timings.engine_init_ms,
        total_steps,
        total_top1_exact: total_exact,
        overall_top1_rate: overall_rate,
        min_topk_cosine_sim: global_min_cos,
        max_topk_logit_abs_err: global_max_err,
        cases: case_reports,
    })
}

pub fn run_decode_bench(
    repo_root: &Path,
    decode_tokens: usize,
    max_seq_len: u32,
) -> Result<DecodeBenchReport> {
    let golden_path = repo_root.join("evals/golden_qwen3_coder_30b_a3b_4bit.json");
    let raw = fs::read_to_string(&golden_path)?;
    let fixture: GoldenFixture = serde_json::from_str(&raw)?;
    let prompt_ids = &fixture.cases[0].prompt_ids;

    let (mut engine, timings) = load_qwen3_engine(repo_root, max_seq_len)?;

    // Warmup 4 tokens to warm GPU clocks and instruction caches
    for i in 0..4u32 {
        let _ = engine.forward_token(prompt_ids[0], i, true, false)?;
    }

    // Prefill prompt
    let t_pre = std::time::Instant::now();
    let mut next_tok = 0u32;
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let step = engine.forward_token(tok, idx as u32, is_last, false)?;
        if is_last {
            next_tok = step.next_token_id;
        }
    }
    let prefill_wall_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    // Timed greedy decode loop using double-buffered GPU-chained Metal 4 command buffers!
    let mut generated = Vec::with_capacity(decode_tokens);
    generated.push(next_tok);

    let timed_steps_u32 = (decode_tokens.saturating_sub(1)).max(1) as u32;
    let (pipelined_toks, pstats) =
        engine.decode_pipelined(next_tok, prompt_ids.len() as u32, timed_steps_u32)?;
    generated.extend_from_slice(&pipelined_toks);

    // Verify exact parity of pipelined decode vs golden trace on the first 16 tokens!
    for (idx, (&got, &exp)) in generated
        .iter()
        .zip(fixture.cases[0].generated_ids.iter())
        .enumerate()
    {
        if got != exp {
            anyhow::bail!(
                "Pipelined decode diverged from golden trace at token {idx}: expected {exp}, got {got}"
            );
        }
    }

    let decode_wall_s = pstats.host_wall_ms / 1000.0;
    let timed_steps = timed_steps_u32 as f64;
    let mean_gpu_step_ms = pstats.gpu_total_ms / timed_steps;
    let mean_host_step_ms = pstats.host_wall_ms / timed_steps;
    let decode_tps_wall = timed_steps / decode_wall_s;
    let decode_tps_gpu = 1000.0 / mean_gpu_step_ms;

    // Active weights per C=1 decode token for Qwen3-Coder-30B-A3B = 1.717 GB
    let effective_bandwidth_gbps = 1.717 * decode_tps_gpu;

    let _ = (timings.mmap_ms, timings.arena_bytes);
    Ok(DecodeBenchReport {
        is_real_model: true,
        kv_precision: "bfloat16 (strict 16-bit unquantized)".to_string(),
        max_seq_len,
        cold_load_s: timings.total_cold_load_ms / 1000.0,
        parallel_pack_ms: timings.parallel_pack_ms,
        prompt_tokens: prompt_ids.len(),
        decode_tokens,
        prefill_wall_ms,
        decode_wall_s,
        decode_tps_wall,
        decode_tps_gpu,
        mean_gpu_step_ms,
        mean_host_step_ms,
        effective_bandwidth_gbps,
        pct_of_546gbps: (effective_bandwidth_gbps / 546.0) * 100.0,
        generated_token_ids_head16: generated.into_iter().take(16).collect(),
    })
}

/// Verifies BOTH batched chunked prefill AND concurrent multi-sequence batched decode
/// over non-contiguous paged BF16 KV blocks against the golden MLX oracle!
pub fn run_batch_parity_check(repo_root: &Path) -> Result<()> {
    let golden_path = repo_root.join("evals/golden_qwen3_coder_30b_a3b_4bit.json");
    let raw = fs::read_to_string(&golden_path)?;
    let fixture: GoldenFixture = serde_json::from_str(&raw)?;
    let (mut engine, _) = load_qwen3_engine(repo_root, 4096)?;

    let num_cases = fixture.cases.len();
    let mut page_tables: Vec<Vec<u32>> = Vec::new();
    let mut positions: Vec<u32> = Vec::new();
    let mut next_toks: Vec<u32> = Vec::new();

    // Assign scrambled non-contiguous physical KV blocks to each golden case!
    for (ci, case) in fixture.cases.iter().enumerate() {
        let pt: Vec<u32> = (0..16u32).map(|k| (ci as u32) * 32 + 15 - k).collect();
        // Prefill entire prompt in ONE batched chunk (or split into chunks of 16 to test multi-chunk prefill!)
        let chunk_sz = 16usize;
        let mut pos = 0u32;
        let mut last_out = None;
        for chunk in case.prompt_ids.chunks(chunk_sz) {
            let is_last = (pos as usize) + chunk.len() == case.prompt_ids.len();
            let out = engine.prefill_chunk_paged(chunk, pos, &pt, is_last)?;
            pos += chunk.len() as u32;
            if is_last {
                last_out = Some(out);
            }
        }
        let out = last_out.unwrap();
        let got_id = out.next_token_ids[0];
        let exp = &case.steps[0];
        let logits = engine.batch_logits(0);
        let cos = topk_cos(logits, &exp.topk_ids, &exp.topk_logits);
        println!(
            "  Batch Prefill [{:16}]: tok={} (exp={}) cos={:.6} gpu={:.2} ms",
            case.id, got_id, exp.argmax_id, cos, out.gpu_ms
        );
        if got_id != exp.argmax_id || cos < 0.999 {
            anyhow::bail!(
                "Batch prefill parity failed for {}: got {} exp {} cos {:.6}",
                case.id,
                got_id,
                exp.argmax_id,
                cos
            );
        }
        page_tables.push(pt);
        positions.push(case.prompt_ids.len() as u32);
        next_toks.push(got_id);
    }

    // Now decode ALL golden cases CONCURRENTLY in batched multi-sequence decode!
    let min_steps = fixture.cases.iter().map(|c| c.steps.len()).min().unwrap_or(1);
    let mut min_cos = 1.0f64;
    let mut total_checked = 0usize;
    let mut gpu_sum_ms = 0.0f64;

    for step_idx in 1..min_steps {
        let pt_refs: Vec<&[u32]> = page_tables.iter().map(|v| v.as_slice()).collect();
        let cur_toks: Vec<u32> = fixture
            .cases
            .iter()
            .map(|c| c.generated_ids[step_idx - 1])
            .collect();
        let out = engine.decode_batch_paged(&cur_toks, &positions, &pt_refs)?;
        gpu_sum_ms += out.gpu_ms;
        for ci in 0..num_cases {
            let exp = &fixture.cases[ci].steps[step_idx];
            let got = out.next_token_ids[ci];
            let logits = engine.batch_logits(ci);
            let cos = topk_cos(logits, &exp.topk_ids, &exp.topk_logits);
            if cos < min_cos {
                min_cos = cos;
            }
            total_checked += 1;
            if got != exp.argmax_id || cos < 0.999 {
                anyhow::bail!(
                    "Batch decode parity failed for {} step {}: got {} exp {} cos {:.6}",
                    fixture.cases[ci].id,
                    step_idx,
                    got,
                    exp.argmax_id,
                    cos
                );
            }
            positions[ci] += 1;
        }
    }

    let steps_run = min_steps - 1;
    let agg_tps = ((steps_run * num_cases) as f64) / (gpu_sum_ms / 1000.0);
    println!(
        "  Batch Decode (C={}, {} steps): PASS ({}/{} exact, min_cos={:.6}, mean_gpu={:.2} ms -> {:.1} agg tok/s)",
        num_cases,
        steps_run,
        total_checked,
        total_checked,
        min_cos,
        gpu_sum_ms / (steps_run as f64),
        agg_tps
    );
    Ok(())
}

fn topk_cos(logits: &[f32], topk_ids: &[u32], topk_logits: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&tid, &exp) in topk_ids.iter().zip(topk_logits.iter()) {
        let a = exp as f64;
        let b = logits[tid as usize] as f64;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}
