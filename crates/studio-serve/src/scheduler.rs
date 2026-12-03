use crate::kv_cache::{KV_BLOCK_SIZE, KvCacheStats, PrefixKvManager};
use crate::sampler::{SamplingParams, TokenSampler};
use crate::speculate::{DraftSpecController, PromptLookupDrafter, verify_greedy};
use crate::tokenizer::Qwen3Tokenizer;
use anyhow::{Result, anyhow};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use studio_metal::draft::{QD_MAX_DRAFT_K, Qwen3DraftEngine};
use studio_metal::qwen3::{
    Q3_MAX_BATCH_SEQS, Q3_MAX_BATCH_TOKENS, Q3_MAX_LOGIT_TOKENS, Q3SampleConfig, Qwen3Metal4Engine,
};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Debug, Clone)]
pub enum TokenEvent {
    PrefillComplete {
        prompt_tokens: usize,
        cached_tokens: usize,
        prefill_ms: f64,
    },
    Token {
        token_id: u32,
    },
    Finished {
        reason: FinishReason,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerHealth {
    pub active_prefills: usize,
    pub active_decodes: usize,
    pub queued_requests: usize,
    pub max_seq_len: u32,
    pub kv_precision: String,
    pub kv_block_size: usize,
    pub kv_total_blocks: usize,
    pub kv_free_blocks: usize,
    pub kv_cached_blocks: usize,
    pub kv_active_blocks: usize,
    pub draft_speculation: bool,
}

pub struct InferenceRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub tx: mpsc::UnboundedSender<TokenEvent>,
}

enum EngineCommand {
    Submit(InferenceRequest),
    Health(oneshot::Sender<SchedulerHealth>),
    Shutdown,
}

#[derive(Clone)]
pub struct SchedulerHandle {
    cmd_tx: mpsc::UnboundedSender<EngineCommand>,
}

impl SchedulerHandle {
    pub fn submit(&self, req: InferenceRequest) -> Result<()> {
        self.cmd_tx
            .send(EngineCommand::Submit(req))
            .map_err(|_| anyhow!("GPU scheduler thread is not running"))
    }

    pub async fn health(&self) -> Result<SchedulerHealth> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCommand::Health(tx))
            .map_err(|_| anyhow!("GPU scheduler thread is not running"))?;
        rx.await
            .map_err(|_| anyhow!("GPU scheduler dropped health response"))
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(EngineCommand::Shutdown);
    }
}

struct ActiveSequence {
    seq_id: u64,
    tokens: Vec<u32>, // full history (prompt + generated so far) for block hashing & rep penalty
    prompt_len: usize,
    cached_tokens: usize,
    max_tokens: usize,
    generated_count: usize,
    prefill_cursor: usize,
    next_input_token: u32,
    next_pos: u32,
    page_table: Vec<u32>,
    registered_blocks: usize,
    last_block_hash: u128,
    sampler: TokenSampler,
    pld: PromptLookupDrafter,
    tx: mpsc::UnboundedSender<TokenEvent>,
    prefill_start: Instant,
}

impl ActiveSequence {
    /// Register any newly completed 16-token blocks (up to `valid_token_count`) into the prefix cache.
    fn register_completed_blocks(&mut self, kv_mgr: &mut PrefixKvManager, valid_token_count: usize) {
        let full_blocks = valid_token_count / KV_BLOCK_SIZE;
        while self.registered_blocks < full_blocks && self.registered_blocks < self.page_table.len()
        {
            let start = self.registered_blocks * KV_BLOCK_SIZE;
            if start + KV_BLOCK_SIZE > self.tokens.len() {
                break;
            }
            let mut blk_toks = [0u32; KV_BLOCK_SIZE];
            blk_toks.copy_from_slice(&self.tokens[start..start + KV_BLOCK_SIZE]);
            let phys_id = self.page_table[self.registered_blocks];
            self.last_block_hash =
                kv_mgr.register_full_block(phys_id, self.last_block_hash, blk_toks);
            self.registered_blocks += 1;
        }
    }
}

/// Spawns the dedicated GPU continuous-batching scheduler thread owning `engine`.
pub fn spawn_scheduler(
    engine: Qwen3Metal4Engine,
    tokenizer: Arc<Qwen3Tokenizer>,
) -> SchedulerHandle {
    spawn_scheduler_with_draft(engine, None, tokenizer)
}

/// Spawns the dedicated GPU scheduler thread owning `engine` and an optional dense `Qwen3-0.6B`
/// Metal 4 speculative draft engine (`./models/qwen3-0.6b-4bit`).
pub fn spawn_scheduler_with_draft(
    engine: Qwen3Metal4Engine,
    draft_engine: Option<Qwen3DraftEngine>,
    tokenizer: Arc<Qwen3Tokenizer>,
) -> SchedulerHandle {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    thread::Builder::new()
        .name("studio-gpu-scheduler".into())
        .spawn(move || {
            run_scheduler_loop(engine, draft_engine, tokenizer, cmd_rx);
        })
        .expect("failed to spawn studio-gpu-scheduler thread");
    SchedulerHandle { cmd_tx }
}

fn run_scheduler_loop(
    mut engine: Qwen3Metal4Engine,
    mut draft_engine: Option<Qwen3DraftEngine>,
    tokenizer: Arc<Qwen3Tokenizer>,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCommand>,
) {
    let total_blocks = engine.num_kv_blocks();
    let max_seq_len = engine.max_seq_len();
    let has_draft = draft_engine.is_some();
    let mut draft_ctrl = DraftSpecController::new();
    let mut next_seq_id: u64 = 1;
    let mut kv_mgr = PrefixKvManager::new(total_blocks);

    let mut waiting: VecDeque<InferenceRequest> = VecDeque::new();
    let mut active_prefill: Option<ActiveSequence> = None;
    let mut active_decodes: Vec<ActiveSequence> = Vec::new();

    loop {
        // 1. If completely idle, block waiting for the next command (0% CPU/GPU usage at idle).
        if active_prefill.is_none() && active_decodes.is_empty() && waiting.is_empty() {
            match cmd_rx.blocking_recv() {
                Some(EngineCommand::Submit(req)) => waiting.push_back(req),
                Some(EngineCommand::Health(reply)) => {
                    let _ = reply.send(build_health(
                        max_seq_len,
                        kv_mgr.stats(),
                        0,
                        0,
                        0,
                        has_draft,
                    ));
                }
                Some(EngineCommand::Shutdown) | None => break,
            }
        }

        // 2. Drain any queued commands without blocking.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Submit(req) => waiting.push_back(req),
                EngineCommand::Health(reply) => {
                    let _ = reply.send(build_health(
                        max_seq_len,
                        kv_mgr.stats(),
                        usize::from(active_prefill.is_some()),
                        active_decodes.len(),
                        waiting.len(),
                        has_draft,
                    ));
                }
                EngineCommand::Shutdown => {
                    if let Some(p) = active_prefill.take() {
                        kv_mgr.release_blocks(&p.page_table);
                    }
                    for d in active_decodes.drain(..) {
                        kv_mgr.release_blocks(&d.page_table);
                    }
                    return;
                }
            }
        }

        // 3. Admit 1 waiting request into `active_prefill` when no prefill is currently running
        //    and we have batch capacity (< Q3_MAX_BATCH_SEQS).
        //    Admitting prefills one at a time maximizes prefix-cache sharing when C=4..8 coding agents
        //    arrive simultaneously with the same system/repo prefix!
        if active_prefill.is_none() && active_decodes.len() < Q3_MAX_BATCH_SEQS {
            while let Some(req) = waiting.pop_front() {
                if req.tx.is_closed() {
                    continue;
                }
                if req.prompt_tokens.is_empty() {
                    let _ = req.tx.send(TokenEvent::Error("prompt cannot be empty".into()));
                    continue;
                }
                let max_prompt = (max_seq_len as usize).saturating_sub(1);
                if req.prompt_tokens.len() > max_prompt {
                    let _ = req.tx.send(TokenEvent::Error(format!(
                        "prompt length {} exceeds engine max context {}",
                        req.prompt_tokens.len(),
                        max_seq_len
                    )));
                    continue;
                }

                let (matched_blocks, cached_tokens, last_hash) =
                    kv_mgr.match_prefix(&req.prompt_tokens);
                let total_prompt_blocks = req.prompt_tokens.len().div_ceil(KV_BLOCK_SIZE);
                let needed_new = total_prompt_blocks.saturating_sub(matched_blocks.len());

                match kv_mgr.allocate_blocks(needed_new) {
                    Ok(new_blocks) => {
                        let mut page_table = matched_blocks;
                        let registered_blocks = page_table.len();
                        page_table.extend_from_slice(&new_blocks);
                        let prompt_len = req.prompt_tokens.len();
                        let seq_id = next_seq_id;
                        next_seq_id = next_seq_id.wrapping_add(1).max(1);
                        active_prefill = Some(ActiveSequence {
                            seq_id,
                            tokens: req.prompt_tokens,
                            prompt_len,
                            cached_tokens,
                            max_tokens: req.max_tokens.max(1),
                            generated_count: 0,
                            prefill_cursor: cached_tokens,
                            next_input_token: 0,
                            next_pos: prompt_len as u32,
                            page_table,
                            registered_blocks,
                            last_block_hash: last_hash,
                            sampler: TokenSampler::new(req.sampling),
                            pld: PromptLookupDrafter::new(prompt_len),
                            tx: req.tx,
                            prefill_start: Instant::now(),
                        });
                        break;
                    }
                    Err(e) => {
                        // Release matched blocks; if active decodes exist, re-queue at front and try later.
                        kv_mgr.release_blocks(&matched_blocks);
                        if !active_decodes.is_empty() {
                            waiting.push_front(req);
                            break;
                        } else {
                            let _ = req.tx.send(TokenEvent::Error(e.to_string()));
                        }
                    }
                }
            }
        }

        // 4. Advance active prefill by 1 chunk (up to 128 tokens) — interleaving cleanly with active decodes!
        if let Some(mut seq) = active_prefill.take() {
            if seq.tx.is_closed() {
                kv_mgr.release_blocks(&seq.page_table);
            } else {
                let remaining = seq.prompt_len - seq.prefill_cursor;
                // Use full 512-token chunks during pure prefill (4x fewer MoE weight passes & full GPU waves),
                // and keep 128-token chunks when interleaving with active decode streams to protect ITL.
                let max_chunk = if active_decodes.is_empty() {
                    Q3_MAX_BATCH_TOKENS
                } else {
                    128
                };
                let chunk_len = remaining.min(max_chunk);
                let is_last = seq.prefill_cursor + chunk_len == seq.prompt_len;
                let start_pos = seq.prefill_cursor as u32;
                let chunk = &seq.tokens[seq.prefill_cursor..seq.prefill_cursor + chunk_len];

                let step_res = if chunk_len == 1 {
                    engine
                        .forward_token_paged(chunk[0], start_pos, &seq.page_table, is_last)
                        .map(|o| (o.next_token_id, false))
                } else {
                    engine
                        .prefill_chunk_paged(chunk, start_pos, &seq.page_table, is_last)
                        .map(|o| (o.next_token_ids[0], true))
                };

                match step_res {
                    Ok((gpu_argmax, used_batch)) => {
                        seq.prefill_cursor += chunk_len;
                        // Immediately register completed 16-token blocks so other agents can share them!
                        seq.register_completed_blocks(&mut kv_mgr, seq.prefill_cursor);

                        if is_last {
                            let prefill_ms = seq.prefill_start.elapsed().as_secs_f64() * 1000.0;
                            let _ = seq.tx.send(TokenEvent::PrefillComplete {
                                prompt_tokens: seq.prompt_len,
                                cached_tokens: seq.cached_tokens,
                                prefill_ms,
                            });

                            let next_tok = if seq.sampler.is_greedy() {
                                gpu_argmax
                            } else {
                                let logits = if used_batch {
                                    engine.batch_logits(0)
                                } else {
                                    engine.logits()
                                };
                                let recent_start = seq.tokens.len().saturating_sub(64);
                                seq.sampler.sample(logits, &seq.tokens[recent_start..])
                            };

                            if tokenizer.is_eos(next_tok) {
                                let _ = seq.tx.send(TokenEvent::Finished {
                                    reason: FinishReason::Stop,
                                    prompt_tokens: seq.prompt_len,
                                    cached_tokens: seq.cached_tokens,
                                    completion_tokens: 0,
                                });
                                kv_mgr.release_blocks(&seq.page_table);
                            } else {
                                seq.generated_count = 1;
                                seq.tokens.push(next_tok);
                                seq.next_input_token = next_tok;
                                seq.next_pos = seq.prompt_len as u32;
                                let _ = seq.tx.send(TokenEvent::Token { token_id: next_tok });

                                if seq.generated_count >= seq.max_tokens
                                    || (seq.next_pos as usize) + 1 >= (max_seq_len as usize)
                                {
                                    let _ = seq.tx.send(TokenEvent::Finished {
                                        reason: FinishReason::Length,
                                        prompt_tokens: seq.prompt_len,
                                        cached_tokens: seq.cached_tokens,
                                        completion_tokens: seq.generated_count,
                                    });
                                    kv_mgr.release_blocks(&seq.page_table);
                                } else {
                                    let fast_warm_burst = seq.cached_tokens > 0
                                        && seq.prompt_len.saturating_sub(seq.cached_tokens) <= 64
                                        && !waiting.is_empty()
                                        && active_decodes.len() + 1 < Q3_MAX_BATCH_SEQS;
                                    active_decodes.push(seq);
                                    if fast_warm_burst {
                                        continue;
                                    }
                                }
                            }
                        } else {
                            active_prefill = Some(seq);
                        }
                    }
                    Err(e) => {
                        let _ = seq.tx.send(TokenEvent::Error(format!("prefill error: {e}")));
                        kv_mgr.release_blocks(&seq.page_table);
                    }
                }
            }
        }

        // 5. Advance all active decode streams by 1 token!
        if !active_decodes.is_empty() {
            // Prune cancelled streams and allocate new KV blocks if crossing a 16-token boundary.
            let mut keep = Vec::with_capacity(active_decodes.len());
            for mut seq in active_decodes.drain(..) {
                if seq.tx.is_closed() {
                    kv_mgr.release_blocks(&seq.page_table);
                    continue;
                }
                let needed_blk_idx = (seq.next_pos as usize) / KV_BLOCK_SIZE;
                if needed_blk_idx >= seq.page_table.len() {
                    match kv_mgr.allocate_blocks(1) {
                        Ok(blks) => seq.page_table.extend_from_slice(&blks),
                        Err(e) => {
                            let _ = seq.tx.send(TokenEvent::Error(e.to_string()));
                            kv_mgr.release_blocks(&seq.page_table);
                            continue;
                        }
                    }
                }
                keep.push(seq);
            }
            active_decodes = keep;

            if active_decodes.len() == 1 {
                let mut seq = active_decodes.pop().unwrap();

                // 5a. Lossless Prompt/Output N-Gram Speculative Decoding (PLD) fast loop for greedy C=1:
                //     When a high-confidence 5-gram or 4-gram suffix matches earlier prompt/output
                //     tokens (code edits, diffs, refactoring, tool args), draft 3..15 tokens and
                //     verify in ONE Metal 4 forward pass with 100% bit-exact greedy equivalence!
                //     On non-matching prompts, `draft` returns immediately (~5 ns) -> zero overhead.
                let mut seq_finished = false;
                let mut pld_shutdown = false;
                if seq.sampler.is_greedy() && active_prefill.is_none() && waiting.is_empty() {
                    let mut pld_draft = Vec::with_capacity(Q3_MAX_LOGIT_TOKENS);
                    let mut verify_toks = Vec::with_capacity(Q3_MAX_LOGIT_TOKENS);
                    while waiting.is_empty() && !pld_shutdown && !seq.tx.is_closed() {
                        let rem_gen = seq.max_tokens.saturating_sub(seq.generated_count);
                        let rem_ctx =
                            (max_seq_len as usize).saturating_sub((seq.next_pos as usize) + 1);
                        let max_k = rem_gen
                            .saturating_sub(1)
                            .min(rem_ctx.saturating_sub(1))
                            .min(Q3_MAX_LOGIT_TOKENS - 1);
                        seq.pld.draft(&seq.tokens, max_k, &mut pld_draft);
                        if pld_draft.is_empty() {
                            break;
                        }
                        let k = pld_draft.len();
                        let needed_blocks = ((seq.next_pos as usize + k) / KV_BLOCK_SIZE) + 1;
                        if needed_blocks > seq.page_table.len() {
                            match kv_mgr.allocate_blocks(needed_blocks - seq.page_table.len()) {
                                Ok(blks) => seq.page_table.extend_from_slice(&blks),
                                Err(_) => break,
                            }
                        }

                        verify_toks.clear();
                        verify_toks.push(seq.next_input_token);
                        verify_toks.extend_from_slice(&pld_draft);
                        let base_pos = seq.next_pos;

                        match engine.verify_tokens_paged(&verify_toks, base_pos, &seq.page_table) {
                            Ok(out) => {
                                let (accepted, committed) =
                                    verify_greedy(&pld_draft, &out.next_token_ids[..=k]);
                                seq.pld.record_outcome(k, accepted);

                                let mut still_alive = true;
                                let mut valid_kv_written = (base_pos as usize) + 1;
                                for (i, &tok) in committed.iter().enumerate() {
                                    valid_kv_written = (base_pos as usize) + i + 1;
                                    still_alive = advance_sequence_no_release(
                                        &mut seq,
                                        tok,
                                        &tokenizer,
                                        max_seq_len,
                                    );
                                    if !still_alive {
                                        break;
                                    }
                                }
                                seq.register_completed_blocks(&mut kv_mgr, valid_kv_written);

                                if !still_alive {
                                    kv_mgr.release_blocks(&seq.page_table);
                                    seq_finished = true;
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = seq.tx.send(TokenEvent::Error(format!(
                                    "speculative verify error: {e}"
                                )));
                                kv_mgr.release_blocks(&seq.page_table);
                                seq_finished = true;
                                break;
                            }
                        }

                        while let Ok(cmd) = cmd_rx.try_recv() {
                            match cmd {
                                EngineCommand::Submit(req) => waiting.push_back(req),
                                EngineCommand::Health(reply) => {
                                    let _ = reply.send(build_health(
                                        max_seq_len,
                                        kv_mgr.stats(),
                                        0,
                                        1,
                                        waiting.len(),
                                        has_draft,
                                    ));
                                }
                                EngineCommand::Shutdown => {
                                    pld_shutdown = true;
                                }
                            }
                        }
                    }
                }
                // 5a2. Optional dense Qwen3-0.6B draft-model speculative decoding for greedy C=1
                //      when `./models/qwen3-0.6b-4bit` is loaded and PLD did not match.
                if !seq_finished
                    && !pld_shutdown
                    && seq.sampler.is_greedy()
                    && active_prefill.is_none()
                    && waiting.is_empty()
                    && !seq.tx.is_closed()
                    && let Some(ref mut draft) = draft_engine
                {
                    let draft_cap = draft.max_seq_len() as usize;
                    let mut draft_toks = Vec::with_capacity(QD_MAX_DRAFT_K);
                    let mut verify_toks = Vec::with_capacity(QD_MAX_DRAFT_K + 1);
                    while waiting.is_empty() && !pld_shutdown && !seq.tx.is_closed() {
                        if seq.pld.has_match(&seq.tokens) {
                            break;
                        }
                        let rem_gen = seq.max_tokens.saturating_sub(seq.generated_count);
                        let rem_ctx = draft_cap
                            .min(max_seq_len as usize)
                            .saturating_sub((seq.next_pos as usize) + 1);
                        let max_k = rem_gen
                            .saturating_sub(1)
                            .min(rem_ctx.saturating_sub(1))
                            .min(QD_MAX_DRAFT_K);
                        let k = draft_ctrl.proposed_k(max_k);
                        if k == 0 {
                            break;
                        }
                        let sync_range = draft_ctrl.prepare_sync(seq.seq_id, seq.next_pos as usize);
                        if !sync_range.is_empty() {
                            let start_u32 = sync_range.start as u32;
                            if draft.prefill_tokens(&seq.tokens[sync_range], start_u32).is_err() {
                                break;
                            }
                        }
                        if draft
                            .draft_k(seq.next_input_token, seq.next_pos, k, &mut draft_toks)
                            .is_err()
                            || draft_toks.is_empty()
                        {
                            break;
                        }
                        let actual_k = draft_toks.len();
                        let needed_blocks = ((seq.next_pos as usize + actual_k) / KV_BLOCK_SIZE) + 1;
                        if needed_blocks > seq.page_table.len() {
                            match kv_mgr.allocate_blocks(needed_blocks - seq.page_table.len()) {
                                Ok(blks) => seq.page_table.extend_from_slice(&blks),
                                Err(_) => break,
                            }
                        }
                        verify_toks.clear();
                        verify_toks.push(seq.next_input_token);
                        verify_toks.extend_from_slice(&draft_toks);
                        let base_pos = seq.next_pos;
                        match engine.verify_tokens_paged(&verify_toks, base_pos, &seq.page_table) {
                            Ok(out) => {
                                let (accepted, committed) =
                                    verify_greedy(&draft_toks, &out.next_token_ids[..=actual_k]);
                                draft_ctrl.record_outcome(base_pos as usize, actual_k, accepted);
                                let mut still_alive = true;
                                let mut valid_kv_written = (base_pos as usize) + 1;
                                for (i, &tok) in committed.iter().enumerate() {
                                    valid_kv_written = (base_pos as usize) + i + 1;
                                    still_alive = advance_sequence_no_release(
                                        &mut seq,
                                        tok,
                                        &tokenizer,
                                        max_seq_len,
                                    );
                                    if !still_alive {
                                        break;
                                    }
                                }
                                seq.register_completed_blocks(&mut kv_mgr, valid_kv_written);
                                if !still_alive {
                                    kv_mgr.release_blocks(&seq.page_table);
                                    seq_finished = true;
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = seq.tx.send(TokenEvent::Error(format!(
                                    "draft speculative verify error: {e}"
                                )));
                                kv_mgr.release_blocks(&seq.page_table);
                                seq_finished = true;
                                break;
                            }
                        }
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            match cmd {
                                EngineCommand::Submit(req) => waiting.push_back(req),
                                EngineCommand::Health(reply) => {
                                    let _ = reply.send(build_health(
                                        max_seq_len,
                                        kv_mgr.stats(),
                                        0,
                                        1,
                                        waiting.len(),
                                        has_draft,
                                    ));
                                }
                                EngineCommand::Shutdown => {
                                    pld_shutdown = true;
                                }
                            }
                        }
                    }
                }
                if seq_finished {
                    if pld_shutdown {
                        return;
                    }
                    continue;
                }
                if pld_shutdown {
                    kv_mgr.release_blocks(&seq.page_table);
                    return;
                }
                if seq.tx.is_closed() {
                    kv_mgr.release_blocks(&seq.page_table);
                    continue;
                }
                // Ensure next_pos block is allocated before pipelined/sync decode
                let needed_blk_idx = (seq.next_pos as usize) / KV_BLOCK_SIZE;
                if needed_blk_idx >= seq.page_table.len() {
                    match kv_mgr.allocate_blocks(1) {
                        Ok(blks) => seq.page_table.extend_from_slice(&blks),
                        Err(e) => {
                            let _ = seq.tx.send(TokenEvent::Error(e.to_string()));
                            kv_mgr.release_blocks(&seq.page_table);
                            continue;
                        }
                    }
                }

                if seq.sampler.supports_gpu_sampling()
                    && active_prefill.is_none()
                    && waiting.is_empty()
                {
                    // Double-buffered GPU-chained pipelined C=1 decode (greedy AND GPU-sampled:
                    // encodes step N+1 while step N executes on GPU with zero CPU-GPU bubble!).
                    let use_gpu_sample = !seq.sampler.is_greedy();
                    let make_sample_cfg = |sampler: &mut TokenSampler| -> Option<Q3SampleConfig> {
                        if !use_gpu_sample {
                            return None;
                        }
                        let p = sampler.params().clone();
                        Some(Q3SampleConfig {
                            temperature: p.temperature,
                            top_p: p.top_p,
                            top_k: p.top_k as u32,
                            rep_penalty: p.repetition_penalty,
                            rng_seed: sampler.next_gpu_seed(),
                            use_sampling: 1,
                        })
                    };
                    if use_gpu_sample {
                        let recent_start = seq.tokens.len().saturating_sub(64);
                        let _ = engine.set_recent_tokens(&seq.tokens[recent_start..]);
                    }
                    let mut cur_slot: u32 = 0;
                    let mut cur_pos: u32 = seq.next_pos;
                    let cfg0 = make_sample_cfg(&mut seq.sampler);
                    match engine.submit_token_paged_sampled_async(
                        cur_slot,
                        false,
                        seq.next_input_token,
                        cur_pos,
                        &seq.page_table,
                        cfg0.as_ref(),
                    ) {
                        Ok(mut cur_ev) => {
                            let mut shutdown_requested = false;
                            loop {
                                // Non-blocking poll for incoming requests, health checks, or shutdown.
                                while let Ok(cmd) = cmd_rx.try_recv() {
                                    match cmd {
                                        EngineCommand::Submit(req) => waiting.push_back(req),
                                        EngineCommand::Health(reply) => {
                                            let _ = reply.send(build_health(
                                                max_seq_len,
                                                kv_mgr.stats(),
                                                0,
                                                1,
                                                waiting.len(),
                                                has_draft,
                                            ));
                                        }
                                        EngineCommand::Shutdown => {
                                            shutdown_requested = true;
                                        }
                                    }
                                }

                                // Speculatively encode & commit step N+1 on the alternate slot while GPU runs step N!
                                let mut speculated: Option<(u32, u64, u32)> = None;
                                let next_pos = cur_pos + 1;
                                if waiting.is_empty()
                                    && !shutdown_requested
                                    && !seq.tx.is_closed()
                                    && seq.generated_count + 1 < seq.max_tokens
                                    && (next_pos as usize) + 1 < (max_seq_len as usize)
                                {
                                    let needed_blk_idx = (next_pos as usize) / KV_BLOCK_SIZE;
                                    let blk_ok = if needed_blk_idx >= seq.page_table.len() {
                                        match kv_mgr.allocate_blocks(1) {
                                            Ok(blks) => {
                                                seq.page_table.extend_from_slice(&blks);
                                                true
                                            }
                                            Err(_) => false,
                                        }
                                    } else {
                                        true
                                    };
                                    if blk_ok {
                                        let next_slot = cur_slot ^ 1;
                                        let cfg_next = make_sample_cfg(&mut seq.sampler);
                                        if let Ok(ev_next) = engine.submit_token_paged_sampled_async(
                                            next_slot,
                                            true,
                                            0,
                                            next_pos,
                                            &seq.page_table,
                                            cfg_next.as_ref(),
                                        ) {
                                            speculated = Some((next_slot, ev_next, next_pos));
                                        }
                                    }
                                }

                                // Wait for step N while step N+1 is already executing on GPU.
                                match engine.wait_token_paged(cur_slot, cur_ev) {
                                    Ok(next_tok) => {
                                        let written_count = (cur_pos as usize) + 1;
                                        seq.register_completed_blocks(&mut kv_mgr, written_count);

                                        let still_alive = advance_sequence_no_release(
                                            &mut seq,
                                            next_tok,
                                            &tokenizer,
                                            max_seq_len,
                                        );

                                        if !still_alive {
                                            // Client already received the final token + Finished event.
                                            // Drain any 1-step-ahead speculative GPU work before releasing KV blocks.
                                            if let Some((s_slot, s_ev, _)) = speculated {
                                                let _ = engine.wait_token_paged(s_slot, s_ev);
                                            }
                                            kv_mgr.release_blocks(&seq.page_table);
                                            if shutdown_requested {
                                                return;
                                            }
                                            break;
                                        }

                                        if let Some((s_slot, s_ev, s_pos)) = speculated {
                                            // If greedy N-gram PLD just found a suffix match, finish the
                                            // already-in-flight speculated step (zero wasted work!) and
                                            // transition cleanly into the multi-token PLD verify loop.
                                            if !use_gpu_sample
                                                && waiting.is_empty()
                                                && !shutdown_requested
                                                && seq.generated_count + 3 < seq.max_tokens
                                                && seq.pld.has_match(&seq.tokens)
                                            {
                                                match engine.wait_token_paged(s_slot, s_ev) {
                                                    Ok(tok2) => {
                                                        let written2 = (s_pos as usize) + 1;
                                                        seq.register_completed_blocks(
                                                            &mut kv_mgr,
                                                            written2,
                                                        );
                                                        if !advance_sequence_no_release(
                                                            &mut seq,
                                                            tok2,
                                                            &tokenizer,
                                                            max_seq_len,
                                                        ) {
                                                            kv_mgr.release_blocks(&seq.page_table);
                                                        } else {
                                                            active_decodes.push(seq);
                                                        }
                                                    }
                                                    Err(e) => {
                                                        let _ = seq.tx.send(TokenEvent::Error(
                                                            format!("decode error: {e}"),
                                                        ));
                                                        kv_mgr.release_blocks(&seq.page_table);
                                                    }
                                                }
                                                break;
                                            }
                                            cur_slot = s_slot;
                                            cur_ev = s_ev;
                                            cur_pos = s_pos;
                                        } else {
                                            if shutdown_requested {
                                                kv_mgr.release_blocks(&seq.page_table);
                                                return;
                                            }
                                            if seq.tx.is_closed() {
                                                kv_mgr.release_blocks(&seq.page_table);
                                            } else {
                                                active_decodes.push(seq);
                                            }
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        if let Some((s_slot, s_ev, _)) = speculated {
                                            let _ = engine.wait_token_paged(s_slot, s_ev);
                                        }
                                        let _ = seq
                                            .tx
                                            .send(TokenEvent::Error(format!("decode error: {e}")));
                                        kv_mgr.release_blocks(&seq.page_table);
                                        if shutdown_requested {
                                            return;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = seq
                                .tx
                                .send(TokenEvent::Error(format!("decode error: {e}")));
                            kv_mgr.release_blocks(&seq.page_table);
                        }
                    }
                } else {
                    // Synchronous C=1 path (sampled requests or interleaving with active prefill).
                    match engine.forward_token_paged(
                        seq.next_input_token,
                        seq.next_pos,
                        &seq.page_table,
                        true,
                    ) {
                        Ok(out) => {
                            let next_tok = if seq.sampler.is_greedy() {
                                out.next_token_id
                            } else {
                                let recent_start = seq.tokens.len().saturating_sub(64);
                                seq.sampler
                                    .sample(engine.logits(), &seq.tokens[recent_start..])
                            };
                            let written_count = (seq.next_pos as usize) + 1;
                            seq.register_completed_blocks(&mut kv_mgr, written_count);

                            if finish_or_advance(
                                &mut seq,
                                next_tok,
                                &tokenizer,
                                max_seq_len,
                                &mut kv_mgr,
                            ) {
                                active_decodes.push(seq);
                            }
                        }
                        Err(e) => {
                            let _ = seq
                                .tx
                                .send(TokenEvent::Error(format!("decode error: {e}")));
                            kv_mgr.release_blocks(&seq.page_table);
                        }
                    }
                }
            } else if active_decodes.len() >= 2 {
                // Concurrent batched multi-sequence Metal 4 decode (C = 2..16)!
                let all_greedy = active_decodes.iter().all(|s| s.sampler.is_greedy());
                if all_greedy && active_prefill.is_none() && waiting.is_empty() {
                    // Double-buffered GPU-chained pipelined batched greedy decode:
                    // encodes & commits step N+1 while GPU executes step N (zero CPU-GPU bubble!).
                    let c = active_decodes.len();
                    let mut cur_slot: u32 = 0;
                    let mut cur_positions: Vec<u32> =
                        active_decodes.iter().map(|s| s.next_pos).collect();
                    let init_toks: Vec<u32> =
                        active_decodes.iter().map(|s| s.next_input_token).collect();
                    let init_pts: Vec<&[u32]> =
                        active_decodes.iter().map(|s| s.page_table.as_slice()).collect();

                    match engine.submit_decode_batch_async(
                        cur_slot,
                        false,
                        &init_toks,
                        &cur_positions,
                        &init_pts,
                    ) {
                        Ok(mut cur_ev) => {
                            let mut shutdown_requested = false;
                            loop {
                                while let Ok(cmd) = cmd_rx.try_recv() {
                                    match cmd {
                                        EngineCommand::Submit(req) => waiting.push_back(req),
                                        EngineCommand::Health(reply) => {
                                            let _ = reply.send(build_health(
                                                max_seq_len,
                                                kv_mgr.stats(),
                                                0,
                                                active_decodes.len(),
                                                waiting.len(),
                                                has_draft,
                                            ));
                                        }
                                        EngineCommand::Shutdown => {
                                            shutdown_requested = true;
                                        }
                                    }
                                }

                                // Speculatively submit step N+1 on alternate slot while GPU runs step N.
                                let mut speculated: Option<(u32, u64, Vec<u32>)> = None;
                                let can_spec = waiting.is_empty()
                                    && !shutdown_requested
                                    && active_decodes.iter().enumerate().all(|(i, s)| {
                                        !s.tx.is_closed()
                                            && s.generated_count + 1 < s.max_tokens
                                            && (cur_positions[i] as usize) + 2
                                                < (max_seq_len as usize)
                                    });
                                if can_spec {
                                    let mut next_positions = Vec::with_capacity(c);
                                    let mut alloc_ok = true;
                                    for (i, s) in active_decodes.iter_mut().enumerate() {
                                        let np = cur_positions[i] + 1;
                                        let needed_blk = (np as usize) / KV_BLOCK_SIZE;
                                        if needed_blk >= s.page_table.len() {
                                            match kv_mgr.allocate_blocks(1) {
                                                Ok(blks) => s.page_table.extend_from_slice(&blks),
                                                Err(_) => {
                                                    alloc_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        next_positions.push(np);
                                    }
                                    if alloc_ok {
                                        let next_slot = cur_slot ^ 1;
                                        let next_pts: Vec<&[u32]> = active_decodes
                                            .iter()
                                            .map(|s| s.page_table.as_slice())
                                            .collect();
                                        if let Ok(ev_next) = engine.submit_decode_batch_async(
                                            next_slot,
                                            true,
                                            &[],
                                            &next_positions,
                                            &next_pts,
                                        ) {
                                            speculated = Some((next_slot, ev_next, next_positions));
                                        }
                                    }
                                }

                                match engine.wait_decode_batch(cur_slot, cur_ev, c) {
                                    Ok(next_toks) => {
                                        let mut all_alive = true;
                                        let mut finished_indices = Vec::new();
                                        for (idx, seq) in active_decodes.iter_mut().enumerate() {
                                            let written = (cur_positions[idx] as usize) + 1;
                                            seq.register_completed_blocks(&mut kv_mgr, written);
                                            let alive = advance_sequence_no_release(
                                                seq,
                                                next_toks[idx],
                                                &tokenizer,
                                                max_seq_len,
                                            );
                                            if !alive {
                                                all_alive = false;
                                                finished_indices.push(idx);
                                            }
                                        }

                                        if all_alive && !shutdown_requested {
                                            if let Some((s_slot, s_ev, s_pos)) = speculated {
                                                cur_slot = s_slot;
                                                cur_ev = s_ev;
                                                cur_positions = s_pos;
                                                continue;
                                            }
                                            break;
                                        }

                                        // At least one sequence finished (or shutdown): drain any
                                        // 1-step-ahead speculative GPU pass before releasing blocks.
                                        if let Some((s_slot, s_ev, _)) = speculated {
                                            let _ = engine.wait_decode_batch(s_slot, s_ev, c);
                                        }
                                        let mut next_active =
                                            Vec::with_capacity(active_decodes.len());
                                        for (idx, seq) in active_decodes.drain(..).enumerate() {
                                            if finished_indices.contains(&idx)
                                                || shutdown_requested
                                            {
                                                kv_mgr.release_blocks(&seq.page_table);
                                            } else {
                                                next_active.push(seq);
                                            }
                                        }
                                        active_decodes = next_active;
                                        if shutdown_requested {
                                            return;
                                        }
                                        break;
                                    }
                                    Err(e) => {
                                        if let Some((s_slot, s_ev, _)) = speculated {
                                            let _ = engine.wait_decode_batch(s_slot, s_ev, c);
                                        }
                                        for seq in active_decodes.drain(..) {
                                            let _ = seq.tx.send(TokenEvent::Error(format!(
                                                "batch decode error: {e}"
                                            )));
                                            kv_mgr.release_blocks(&seq.page_table);
                                        }
                                        if shutdown_requested {
                                            return;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            for seq in active_decodes.drain(..) {
                                let _ = seq.tx.send(TokenEvent::Error(format!(
                                    "batch decode error: {e}"
                                )));
                                kv_mgr.release_blocks(&seq.page_table);
                            }
                        }
                    }
                } else {
                    // Synchronous batched decode (sampled requests or interleaving with prefill).
                    let tok_ids: Vec<u32> =
                        active_decodes.iter().map(|s| s.next_input_token).collect();
                    let positions: Vec<u32> = active_decodes.iter().map(|s| s.next_pos).collect();
                    let pt_refs: Vec<&[u32]> =
                        active_decodes.iter().map(|s| s.page_table.as_slice()).collect();

                    match engine.decode_batch_paged(&tok_ids, &positions, &pt_refs) {
                        Ok(out) => {
                            let mut next_active = Vec::with_capacity(active_decodes.len());
                            for (idx, mut seq) in active_decodes.drain(..).enumerate() {
                                let next_tok = if seq.sampler.is_greedy() {
                                    out.next_token_ids[idx]
                                } else {
                                    let recent_start = seq.tokens.len().saturating_sub(64);
                                    seq.sampler.sample(
                                        engine.batch_logits(idx),
                                        &seq.tokens[recent_start..],
                                    )
                                };
                                let written_count = (seq.next_pos as usize) + 1;
                                seq.register_completed_blocks(&mut kv_mgr, written_count);

                                if finish_or_advance(
                                    &mut seq,
                                    next_tok,
                                    &tokenizer,
                                    max_seq_len,
                                    &mut kv_mgr,
                                ) {
                                    next_active.push(seq);
                                }
                            }
                            active_decodes = next_active;
                        }
                        Err(e) => {
                            for seq in active_decodes.drain(..) {
                                let _ = seq.tx.send(TokenEvent::Error(format!(
                                    "batch decode error: {e}"
                                )));
                                kv_mgr.release_blocks(&seq.page_table);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Advances `seq` by `next_tok`, emitting SSE events. Returns `true` if `seq` should continue decoding.
/// Caller is responsible for releasing `seq.page_table` blocks when this returns `false`.
fn advance_sequence_no_release(
    seq: &mut ActiveSequence,
    next_tok: u32,
    tokenizer: &Qwen3Tokenizer,
    max_seq_len: u32,
) -> bool {
    if tokenizer.is_eos(next_tok) {
        let _ = seq.tx.send(TokenEvent::Finished {
            reason: FinishReason::Stop,
            prompt_tokens: seq.prompt_len,
            cached_tokens: seq.cached_tokens,
            completion_tokens: seq.generated_count,
        });
        return false;
    }

    seq.generated_count += 1;
    seq.tokens.push(next_tok);
    seq.next_input_token = next_tok;
    seq.next_pos += 1;
    let _ = seq.tx.send(TokenEvent::Token { token_id: next_tok });

    if seq.generated_count >= seq.max_tokens || (seq.next_pos as usize) + 1 >= (max_seq_len as usize)
    {
        let _ = seq.tx.send(TokenEvent::Finished {
            reason: FinishReason::Length,
            prompt_tokens: seq.prompt_len,
            cached_tokens: seq.cached_tokens,
            completion_tokens: seq.generated_count,
        });
        return false;
    }
    true
}

/// Returns `true` if `seq` should remain in `active_decodes`, or `false` if finished (blocks released).
fn finish_or_advance(
    seq: &mut ActiveSequence,
    next_tok: u32,
    tokenizer: &Qwen3Tokenizer,
    max_seq_len: u32,
    kv_mgr: &mut PrefixKvManager,
) -> bool {
    let alive = advance_sequence_no_release(seq, next_tok, tokenizer, max_seq_len);
    if !alive {
        kv_mgr.release_blocks(&seq.page_table);
    }
    alive
}

fn build_health(
    max_seq_len: u32,
    stats: KvCacheStats,
    active_prefills: usize,
    active_decodes: usize,
    queued_requests: usize,
    draft_speculation: bool,
) -> SchedulerHealth {
    SchedulerHealth {
        active_prefills,
        active_decodes,
        queued_requests,
        max_seq_len,
        kv_precision: "bfloat16 (strict 16-bit unquantized)".into(),
        kv_block_size: stats.kv_block_size,
        kv_total_blocks: stats.total_blocks,
        kv_free_blocks: stats.free_blocks,
        kv_cached_blocks: stats.cached_unreferenced_blocks,
        kv_active_blocks: stats.active_referenced_blocks,
        draft_speculation,
    }
}
