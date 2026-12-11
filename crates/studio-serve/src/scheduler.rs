use crate::hybrid_cache::{
    DEFAULT_SNAPSHOT_STRIDE_TOKENS, HybridCacheConfig, HybridPrefixCache, HybridSnapshotStats,
};
use crate::kv_cache::{KV_BLOCK_SIZE, KvCacheStats, PrefixKvManager};
use crate::sampler::{SamplingParams, TokenSampler};
use crate::speculate::{DraftSpecController, PromptLookupDrafter, verify_greedy};
use crate::tokenizer::ModelTokenizer;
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid_snapshots: Option<HybridSnapshotStats>,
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

/// Trait implemented by hybrid recurrent + sparse-attention Metal 4 engines (e.g., Qwen4-35B-A3B).
///
/// Speculative decoding (PLD and draft) is intentionally disabled in v1 because rejecting draft
/// tokens would require rolling back 30x DeltaNet SSM states, 30x DeltaNet conv1d windows,
/// and PLE dilated conv1d + token-history state.
pub trait HybridServingEngine: Send {
    fn max_seq_len(&self) -> u32;
    fn num_kv_blocks(&self) -> usize;
    fn max_batch_seqs(&self) -> usize;
    fn max_prefill_chunk(&self) -> usize;
    fn num_snapshot_slots(&self) -> usize;

    fn snapshot_stride_tokens(&self) -> usize {
        DEFAULT_SNAPSHOT_STRIDE_TOKENS
    }

    fn capture_prompt_end_snapshots(&self) -> bool {
        true
    }

    fn kv_precision_label(&self) -> &'static str {
        "bfloat16 (strict 16-bit unquantized)"
    }

    /// Resets all 4 recurrent state components for `seq_slot` (30x DeltaNet SSM, 30x DeltaNet
    /// conv1d, 1x PLE dilated conv1d, and 1x PLE last-2-token history -> `[248044, 248044]`).
    fn reset_seq_state(&mut self, seq_slot: u32) -> Result<()>;

    /// Copies all 4 recurrent state components from active `seq_slot` into `snapshot_slot`.
    fn save_recurrent_snapshot(&mut self, seq_slot: u32, snapshot_slot: u32) -> Result<()>;

    /// Restores all 4 recurrent state components from `snapshot_slot` into active `seq_slot`.
    fn restore_recurrent_snapshot(&mut self, snapshot_slot: u32, seq_slot: u32) -> Result<()>;

    /// Runs a contiguous prefill chunk starting at `start_pos` for `seq_slot` using paged
    /// 16-token full-attention KV + indexer blocks. Returns argmax token ID when `compute_logits` is true.
    fn prefill_chunk_paged(
        &mut self,
        seq_slot: u32,
        tokens: &[u32],
        start_pos: u32,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<u32>;

    /// Runs a single token forward step for `seq_slot` at `pos`. Returns argmax token ID when `compute_logits` is true.
    fn forward_token_paged(
        &mut self,
        seq_slot: u32,
        token_id: u32,
        pos: u32,
        page_table: &[u32],
        compute_logits: bool,
    ) -> Result<u32>;

    /// Runs a batched multi-sequence decode step across `seq_slots` (`len >= 2`).
    /// Returns per-sequence argmax token IDs (`len == seq_slots.len()`).
    fn decode_batch_paged(
        &mut self,
        seq_slots: &[u32],
        token_ids: &[u32],
        positions: &[u32],
        page_tables: &[&[u32]],
    ) -> Result<Vec<u32>>;

    /// Returns logits for `batch_idx` (`0` for single-sequence calls) from the last forward call.
    fn batch_logits(&self, batch_idx: usize) -> &[f32];
}

/// Zero-overhead top-level serving backend enum.
///
/// Dispatches once at scheduler thread spawn:
/// - [`ServingEngine::Qwen3`] runs the untouched monomorphized Qwen3 Metal 4 hot loop with
///   zero vtable or per-token branch overhead.
/// - [`ServingEngine::Hybrid`] runs the Qwen4 hybrid recurrent-snapshot + paged-KV scheduler
///   with speculative decoding disabled.
pub enum ServingEngine {
    Qwen3 {
        engine: Qwen3Metal4Engine,
        draft_engine: Option<Qwen3DraftEngine>,
    },
    Hybrid(Box<dyn HybridServingEngine>),
}

/// Spawns the dedicated GPU continuous-batching scheduler thread for any [`ServingEngine`].
pub fn spawn_scheduler_engine(
    engine: ServingEngine,
    tokenizer: Arc<ModelTokenizer>,
) -> SchedulerHandle {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    thread::Builder::new()
        .name("studio-gpu-scheduler".into())
        .spawn(move || match engine {
            ServingEngine::Qwen3 {
                engine,
                draft_engine,
            } => run_qwen3_scheduler_loop(engine, draft_engine, tokenizer, cmd_rx),
            ServingEngine::Hybrid(engine) => {
                run_hybrid_scheduler_loop(engine, tokenizer, cmd_rx);
            }
        })
        .expect("failed to spawn studio-gpu-scheduler thread");
    SchedulerHandle { cmd_tx }
}

/// Spawns the dedicated GPU scheduler thread owning a hybrid engine (e.g. `Qwen4Metal4Engine`).
pub fn spawn_hybrid_scheduler<E: HybridServingEngine + 'static>(
    engine: E,
    tokenizer: Arc<ModelTokenizer>,
) -> SchedulerHandle {
    spawn_scheduler_engine(ServingEngine::Hybrid(Box::new(engine)), tokenizer)
}

/// Spawns the dedicated GPU continuous-batching scheduler thread owning `engine` (Qwen3).
pub fn spawn_scheduler(
    engine: Qwen3Metal4Engine,
    tokenizer: Arc<ModelTokenizer>,
) -> SchedulerHandle {
    spawn_scheduler_with_draft(engine, None, tokenizer)
}

/// Spawns the dedicated GPU scheduler thread owning `engine` and an optional dense `Qwen3-0.6B`
/// Metal 4 speculative draft engine (`./models/qwen3-0.6b-4bit`).
pub fn spawn_scheduler_with_draft(
    engine: Qwen3Metal4Engine,
    draft_engine: Option<Qwen3DraftEngine>,
    tokenizer: Arc<ModelTokenizer>,
) -> SchedulerHandle {
    spawn_scheduler_engine(
        ServingEngine::Qwen3 {
            engine,
            draft_engine,
        },
        tokenizer,
    )
}

fn run_qwen3_scheduler_loop(
    mut engine: Qwen3Metal4Engine,
    mut draft_engine: Option<Qwen3DraftEngine>,
    tokenizer: Arc<ModelTokenizer>,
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
    tokenizer: &ModelTokenizer,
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
    tokenizer: &ModelTokenizer,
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
        hybrid_snapshots: None,
    }
}

// ============================================================================
// Hybrid Recurrent + Sparse-Attention Scheduler (Qwen4-35B-A3B, no speculation)
// ============================================================================

struct HybridSequence {
    seq_slot: u32,
    tokens: Vec<u32>,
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
    snapshot_targets: VecDeque<usize>,
    sampler: TokenSampler,
    tx: mpsc::UnboundedSender<TokenEvent>,
    prefill_start: Instant,
}

impl HybridSequence {
    fn register_completed_blocks(
        &mut self,
        cache: &mut HybridPrefixCache,
        valid_token_count: usize,
    ) {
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
                cache.register_full_kv_block(phys_id, self.last_block_hash, blk_toks);
            self.registered_blocks += 1;
        }
    }
}

fn release_hybrid_seq(
    cache: &mut HybridPrefixCache,
    free_seq_slots: &mut Vec<u32>,
    seq: HybridSequence,
) {
    cache.release_kv_blocks(&seq.page_table);
    free_seq_slots.push(seq.seq_slot);
}

fn build_hybrid_health(
    max_seq_len: u32,
    kv_precision: &str,
    cache: &HybridPrefixCache,
    active_prefills: usize,
    active_decodes: usize,
    queued_requests: usize,
) -> SchedulerHealth {
    let kv = cache.kv_stats();
    SchedulerHealth {
        active_prefills,
        active_decodes,
        queued_requests,
        max_seq_len,
        kv_precision: kv_precision.to_string(),
        kv_block_size: kv.kv_block_size,
        kv_total_blocks: kv.total_blocks,
        kv_free_blocks: kv.free_blocks,
        kv_cached_blocks: kv.cached_unreferenced_blocks,
        kv_active_blocks: kv.active_referenced_blocks,
        draft_speculation: false,
        hybrid_snapshots: Some(cache.snapshot_stats()),
    }
}

fn advance_hybrid_sequence_no_release(
    seq: &mut HybridSequence,
    next_tok: u32,
    tokenizer: &ModelTokenizer,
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

fn run_hybrid_scheduler_loop(
    mut engine: Box<dyn HybridServingEngine>,
    tokenizer: Arc<ModelTokenizer>,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCommand>,
) {
    let max_seq_len = engine.max_seq_len();
    let max_batch_seqs = engine.max_batch_seqs().max(1);
    let max_prefill_chunk = engine.max_prefill_chunk().max(1);
    let kv_precision = engine.kv_precision_label().to_string();

    let mut cfg =
        HybridCacheConfig::qwen4_default(engine.num_kv_blocks(), engine.num_snapshot_slots());
    cfg.snapshot_stride_tokens = engine.snapshot_stride_tokens();
    cfg.capture_prompt_end = engine.capture_prompt_end_snapshots();
    let mut cache = HybridPrefixCache::new(cfg).expect("invalid hybrid prefix cache configuration");

    let mut free_seq_slots: Vec<u32> = (0..max_batch_seqs as u32).rev().collect();
    let mut waiting: VecDeque<InferenceRequest> = VecDeque::new();
    let mut active_prefill: Option<HybridSequence> = None;
    let mut active_decodes: Vec<HybridSequence> = Vec::new();

    loop {
        // 1. Block at idle (0% CPU/GPU usage).
        if active_prefill.is_none() && active_decodes.is_empty() && waiting.is_empty() {
            match cmd_rx.blocking_recv() {
                Some(EngineCommand::Submit(req)) => waiting.push_back(req),
                Some(EngineCommand::Health(reply)) => {
                    let _ = reply.send(build_hybrid_health(
                        max_seq_len,
                        &kv_precision,
                        &cache,
                        0,
                        0,
                        0,
                    ));
                }
                Some(EngineCommand::Shutdown) | None => break,
            }
        }

        // 2. Drain queued commands non-blockingly.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Submit(req) => waiting.push_back(req),
                EngineCommand::Health(reply) => {
                    let _ = reply.send(build_hybrid_health(
                        max_seq_len,
                        &kv_precision,
                        &cache,
                        usize::from(active_prefill.is_some()),
                        active_decodes.len(),
                        waiting.len(),
                    ));
                }
                EngineCommand::Shutdown => {
                    if let Some(p) = active_prefill.take() {
                        release_hybrid_seq(&mut cache, &mut free_seq_slots, p);
                    }
                    for d in active_decodes.drain(..) {
                        release_hybrid_seq(&mut cache, &mut free_seq_slots, d);
                    }
                    return;
                }
            }
        }

        // 3. Admit 1 waiting request into active_prefill when capacity allows.
        if active_prefill.is_none() && active_decodes.len() < max_batch_seqs {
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

                let m = cache.match_prefix(&req.prompt_tokens);
                let total_prompt_blocks = req.prompt_tokens.len().div_ceil(KV_BLOCK_SIZE);
                let needed_new = total_prompt_blocks.saturating_sub(m.kv_blocks.len());

                match cache.allocate_kv_blocks(needed_new) {
                    Ok(new_blocks) => {
                        let seq_slot = free_seq_slots
                            .pop()
                            .expect("seq slot invariant: active_prefill + active_decodes < max_batch_seqs");

                        let state_res = if let Some(snap_slot) = m.snapshot_slot {
                            cache.pin_snapshot(snap_slot);
                            let r = engine.restore_recurrent_snapshot(snap_slot, seq_slot);
                            cache.unpin_snapshot(snap_slot);
                            r
                        } else {
                            engine.reset_seq_state(seq_slot)
                        };

                        if let Err(e) = state_res {
                            cache.release_kv_blocks(&m.kv_blocks);
                            cache.release_kv_blocks(&new_blocks);
                            free_seq_slots.push(seq_slot);
                            let _ = req
                                .tx
                                .send(TokenEvent::Error(format!("recurrent state init error: {e}")));
                            continue;
                        }

                        let mut page_table = m.kv_blocks;
                        let registered_blocks = page_table.len();
                        page_table.extend_from_slice(&new_blocks);
                        let prompt_len = req.prompt_tokens.len();
                        let snapshot_targets: VecDeque<usize> = cache
                            .plan_snapshot_targets(prompt_len, m.replay_start_pos)
                            .into();

                        active_prefill = Some(HybridSequence {
                            seq_slot,
                            tokens: req.prompt_tokens,
                            prompt_len,
                            cached_tokens: m.cached_tokens,
                            max_tokens: req.max_tokens.max(1),
                            generated_count: 0,
                            prefill_cursor: m.replay_start_pos,
                            next_input_token: 0,
                            next_pos: prompt_len as u32,
                            page_table,
                            registered_blocks,
                            last_block_hash: m.last_block_hash,
                            snapshot_targets,
                            sampler: TokenSampler::new(req.sampling),
                            tx: req.tx,
                            prefill_start: Instant::now(),
                        });
                        break;
                    }
                    Err(e) => {
                        cache.release_kv_blocks(&m.kv_blocks);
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

        // 4. Advance active prefill by 1 chunk (clipping to land cleanly on snapshot boundaries).
        if let Some(mut seq) = active_prefill.take() {
            if seq.tx.is_closed() {
                release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
            } else {
                let remaining = seq.prompt_len - seq.prefill_cursor;
                let max_chunk = if active_decodes.is_empty() {
                    max_prefill_chunk
                } else {
                    max_prefill_chunk.min(128)
                };
                let mut chunk_len = remaining.min(max_chunk);
                if let Some(&next_snap_pos) = seq.snapshot_targets.front()
                    && seq.prefill_cursor < next_snap_pos
                    && seq.prefill_cursor + chunk_len > next_snap_pos
                {
                    chunk_len = next_snap_pos - seq.prefill_cursor;
                }

                let is_last = seq.prefill_cursor + chunk_len == seq.prompt_len;
                let start_pos = seq.prefill_cursor as u32;
                let chunk = &seq.tokens[seq.prefill_cursor..seq.prefill_cursor + chunk_len];

                let step_res = if chunk_len == 1 {
                    engine.forward_token_paged(
                        seq.seq_slot,
                        chunk[0],
                        start_pos,
                        &seq.page_table,
                        is_last,
                    )
                } else {
                    engine.prefill_chunk_paged(
                        seq.seq_slot,
                        chunk,
                        start_pos,
                        &seq.page_table,
                        is_last,
                    )
                };

                match step_res {
                    Ok(gpu_argmax) => {
                        seq.prefill_cursor += chunk_len;
                        seq.register_completed_blocks(&mut cache, seq.prefill_cursor);

                        // Capture recurrent snapshot when landing on a planned page boundary.
                        if seq.snapshot_targets.front().copied() == Some(seq.prefill_cursor) {
                            seq.snapshot_targets.pop_front();
                            let snap_len = seq.prefill_cursor;
                            if let Some(snap_slot) =
                                cache.reserve_snapshot_slot(snap_len, seq.last_block_hash)
                            {
                                match engine.save_recurrent_snapshot(seq.seq_slot, snap_slot) {
                                    Ok(()) => {
                                        let ple_last_two =
                                            [seq.tokens[snap_len - 2], seq.tokens[snap_len - 1]];
                                        cache.commit_snapshot(
                                            snap_slot,
                                            snap_len,
                                            seq.last_block_hash,
                                            ple_last_two,
                                        );
                                    }
                                    Err(_) => {
                                        cache.abort_snapshot(snap_slot);
                                    }
                                }
                            }
                        }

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
                                let recent_start = seq.tokens.len().saturating_sub(64);
                                seq.sampler
                                    .sample(engine.batch_logits(0), &seq.tokens[recent_start..])
                            };

                            if tokenizer.is_eos(next_tok) {
                                let _ = seq.tx.send(TokenEvent::Finished {
                                    reason: FinishReason::Stop,
                                    prompt_tokens: seq.prompt_len,
                                    cached_tokens: seq.cached_tokens,
                                    completion_tokens: 0,
                                });
                                release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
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
                                    release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                                } else {
                                    let fast_warm_burst = seq.cached_tokens > 0
                                        && seq.prompt_len.saturating_sub(seq.cached_tokens) <= 64
                                        && !waiting.is_empty()
                                        && active_decodes.len() + 1 < max_batch_seqs;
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
                        release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                    }
                }
            }
        }

        // 5. Advance all active decode streams by 1 token (NO speculative decoding in v1).
        if !active_decodes.is_empty() {
            let mut keep = Vec::with_capacity(active_decodes.len());
            for mut seq in active_decodes.drain(..) {
                if seq.tx.is_closed() {
                    release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                    continue;
                }
                let needed_blk_idx = (seq.next_pos as usize) / KV_BLOCK_SIZE;
                if needed_blk_idx >= seq.page_table.len() {
                    match cache.allocate_kv_blocks(1) {
                        Ok(blks) => seq.page_table.extend_from_slice(&blks),
                        Err(e) => {
                            let _ = seq.tx.send(TokenEvent::Error(e.to_string()));
                            release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                            continue;
                        }
                    }
                }
                keep.push(seq);
            }
            active_decodes = keep;

            if active_decodes.len() == 1 {
                let mut seq = active_decodes.pop().unwrap();
                match engine.forward_token_paged(
                    seq.seq_slot,
                    seq.next_input_token,
                    seq.next_pos,
                    &seq.page_table,
                    true,
                ) {
                    Ok(gpu_argmax) => {
                        let next_tok = if seq.sampler.is_greedy() {
                            gpu_argmax
                        } else {
                            let recent_start = seq.tokens.len().saturating_sub(64);
                            seq.sampler
                                .sample(engine.batch_logits(0), &seq.tokens[recent_start..])
                        };
                        let written_count = (seq.next_pos as usize) + 1;
                        seq.register_completed_blocks(&mut cache, written_count);

                        if advance_hybrid_sequence_no_release(
                            &mut seq,
                            next_tok,
                            &tokenizer,
                            max_seq_len,
                        ) {
                            active_decodes.push(seq);
                        } else {
                            release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                        }
                    }
                    Err(e) => {
                        let _ = seq.tx.send(TokenEvent::Error(format!("decode error: {e}")));
                        release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                    }
                }
            } else if active_decodes.len() >= 2 {
                let seq_slots: Vec<u32> = active_decodes.iter().map(|s| s.seq_slot).collect();
                let tok_ids: Vec<u32> = active_decodes.iter().map(|s| s.next_input_token).collect();
                let positions: Vec<u32> = active_decodes.iter().map(|s| s.next_pos).collect();
                let pt_refs: Vec<&[u32]> = active_decodes
                    .iter()
                    .map(|s| s.page_table.as_slice())
                    .collect();

                match engine.decode_batch_paged(&seq_slots, &tok_ids, &positions, &pt_refs) {
                    Ok(argmax_ids) => {
                        let mut next_active = Vec::with_capacity(active_decodes.len());
                        for (idx, mut seq) in active_decodes.drain(..).enumerate() {
                            let next_tok = if seq.sampler.is_greedy() {
                                argmax_ids[idx]
                            } else {
                                let recent_start = seq.tokens.len().saturating_sub(64);
                                seq.sampler
                                    .sample(engine.batch_logits(idx), &seq.tokens[recent_start..])
                            };
                            let written_count = (seq.next_pos as usize) + 1;
                            seq.register_completed_blocks(&mut cache, written_count);

                            if advance_hybrid_sequence_no_release(
                                &mut seq,
                                next_tok,
                                &tokenizer,
                                max_seq_len,
                            ) {
                                next_active.push(seq);
                            } else {
                                release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                            }
                        }
                        active_decodes = next_active;
                    }
                    Err(e) => {
                        for seq in active_decodes.drain(..) {
                            let _ = seq
                                .tx
                                .send(TokenEvent::Error(format!("batch decode error: {e}")));
                            release_hybrid_seq(&mut cache, &mut free_seq_slots, seq);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SCHED_TEST_CTR: AtomicU64 = AtomicU64::new(1);

    /// Deterministic stateful mock hybrid engine:
    /// - Models a real recurrent state (`acc: u64` + `ple_last_two: [u32; 2]`) per `seq_slot`
    /// - Models a real paged KV store (`kv_pages[block_id][offset]`) to verify shared KV pages
    ///   are never mutated and snapshot restore + replay produces bit-exact identical tokens to cold!
    struct MockHybridEngine {
        max_seq_len: u32,
        num_kv_blocks: usize,
        max_batch_seqs: usize,
        max_prefill_chunk: usize,
        num_snapshot_slots: usize,
        snapshot_stride: usize,
        eos_id: u32,
        seq_states: Vec<(u64, [u32; 2])>,
        snapshots: Vec<(u64, [u32; 2])>,
        kv_pages: Vec<[u32; KV_BLOCK_SIZE]>,
        last_logits: Vec<Vec<f32>>,
    }

    impl MockHybridEngine {
        fn new(
            num_kv_blocks: usize,
            num_snapshot_slots: usize,
            snapshot_stride: usize,
            eos_id: u32,
        ) -> Self {
            let max_batch_seqs = 4;
            Self {
                max_seq_len: 1024,
                num_kv_blocks,
                max_batch_seqs,
                max_prefill_chunk: 24,
                num_snapshot_slots,
                snapshot_stride,
                eos_id,
                seq_states: vec![(0, [eos_id, eos_id]); max_batch_seqs],
                snapshots: vec![(0, [eos_id, eos_id]); num_snapshot_slots],
                kv_pages: vec![[0; KV_BLOCK_SIZE]; num_kv_blocks],
                last_logits: vec![vec![0.0; 16]; max_batch_seqs],
            }
        }

        fn step_token(&mut self, seq_slot: u32, token_id: u32, pos: u32, page_table: &[u32]) -> u32 {
            let s = &mut self.seq_states[seq_slot as usize];
            let t1 = s.1[1];
            let t2 = if t1 == self.eos_id { self.eos_id } else { s.1[0] };
            s.0 = s
                .0
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((token_id as u64) * 31 + (t1 as u64) * 7 + (t2 as u64) * 3 + (pos as u64));
            s.1 = [t1, token_id];

            let blk_id = page_table[(pos as usize) / KV_BLOCK_SIZE] as usize;
            let off = (pos as usize) % KV_BLOCK_SIZE;
            self.kv_pages[blk_id][off] = token_id;

            // Combine recurrent state with KV page content at pos/2 so both KV and SSM state matter!
            let attend_pos = (pos as usize) / 2;
            let attend_blk = page_table[attend_pos / KV_BLOCK_SIZE] as usize;
            let attend_tok = self.kv_pages[attend_blk][attend_pos % KV_BLOCK_SIZE];
            ((s.0 ^ (attend_tok as u64)) % 12) as u32 + 1
        }
    }

    impl HybridServingEngine for MockHybridEngine {
        fn max_seq_len(&self) -> u32 {
            self.max_seq_len
        }
        fn num_kv_blocks(&self) -> usize {
            self.num_kv_blocks
        }
        fn max_batch_seqs(&self) -> usize {
            self.max_batch_seqs
        }
        fn max_prefill_chunk(&self) -> usize {
            self.max_prefill_chunk
        }
        fn num_snapshot_slots(&self) -> usize {
            self.num_snapshot_slots
        }
        fn snapshot_stride_tokens(&self) -> usize {
            self.snapshot_stride
        }
        fn reset_seq_state(&mut self, seq_slot: u32) -> Result<()> {
            self.seq_states[seq_slot as usize] = (0, [self.eos_id, self.eos_id]);
            Ok(())
        }
        fn save_recurrent_snapshot(&mut self, seq_slot: u32, snapshot_slot: u32) -> Result<()> {
            self.snapshots[snapshot_slot as usize] = self.seq_states[seq_slot as usize];
            Ok(())
        }
        fn restore_recurrent_snapshot(&mut self, snapshot_slot: u32, seq_slot: u32) -> Result<()> {
            self.seq_states[seq_slot as usize] = self.snapshots[snapshot_slot as usize];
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
            let mut next = 0;
            for (i, &tok) in tokens.iter().enumerate() {
                next = self.step_token(seq_slot, tok, start_pos + (i as u32), page_table);
            }
            if compute_logits {
                self.last_logits[0].fill(-10.0);
                self.last_logits[0][next as usize] = 10.0;
            }
            Ok(next)
        }
        fn forward_token_paged(
            &mut self,
            seq_slot: u32,
            token_id: u32,
            pos: u32,
            page_table: &[u32],
            compute_logits: bool,
        ) -> Result<u32> {
            let next = self.step_token(seq_slot, token_id, pos, page_table);
            if compute_logits {
                self.last_logits[0].fill(-10.0);
                self.last_logits[0][next as usize] = 10.0;
            }
            Ok(next)
        }
        fn decode_batch_paged(
            &mut self,
            seq_slots: &[u32],
            token_ids: &[u32],
            positions: &[u32],
            page_tables: &[&[u32]],
        ) -> Result<Vec<u32>> {
            let mut out = Vec::with_capacity(seq_slots.len());
            for i in 0..seq_slots.len() {
                let next = self.step_token(seq_slots[i], token_ids[i], positions[i], page_tables[i]);
                self.last_logits[i].fill(-10.0);
                self.last_logits[i][next as usize] = 10.0;
                out.push(next);
            }
            Ok(out)
        }
        fn batch_logits(&self, batch_idx: usize) -> &[f32] {
            &self.last_logits[batch_idx]
        }
    }

    fn build_synthetic_qwen4_tokenizer() -> (PathBuf, Arc<ModelTokenizer>) {
        let n = SCHED_TEST_CTR.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "studio_serve_sched_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let backing = root.join("backing");
        fs::create_dir_all(root.join("models")).unwrap();
        fs::create_dir_all(&backing).unwrap();
        fs::write(
            backing.join("tokenizer.json"),
            r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {"a": 1, "b": 2, "c": 3},
    "unk_token": "a"
  }
}"#,
        )
        .unwrap();
        fs::write(
            backing.join("config.json"),
            r#"{"model_type":"qwen4_moe","eos_token_id":[248046,248044]}"#,
        )
        .unwrap();
        symlink(&backing, root.join("models").join("qwen4-mock")).unwrap();
        let tok = Arc::new(ModelTokenizer::from_model_name(&root, "qwen4-mock").unwrap());
        (root, tok)
    }

    #[tokio::test]
    async fn hybrid_scheduler_warm_prefix_matches_cold_decode_and_batches_concurrently() {
        let (tmp_root, tok) = build_synthetic_qwen4_tokenizer();

        // Reference cold run (snapshot_slots = 0)
        let prompt_shared: Vec<u32> = (1..=70).map(|i| (i % 10) + 1).collect(); // 70 tokens -> page floor 64
        let mut prompt_warm = prompt_shared.clone();
        prompt_warm.extend([3, 4, 5, 6, 7, 8, 9, 10]); // 78 tokens

        let cold_handle = spawn_hybrid_scheduler(MockHybridEngine::new(64, 0, 32, 248044), tok.clone());
        let (tx_cold, mut rx_cold) = mpsc::unbounded_channel();
        cold_handle
            .submit(InferenceRequest {
                prompt_tokens: prompt_warm.clone(),
                max_tokens: 12,
                sampling: SamplingParams::default(),
                tx: tx_cold,
            })
            .unwrap();
        let mut cold_out = Vec::new();
        while let Some(ev) = rx_cold.recv().await {
            if let TokenEvent::Token { token_id } = ev {
                cold_out.push(token_id);
            }
        }
        cold_handle.shutdown();
        assert_eq!(cold_out.len(), 12);

        // Warm run with 16-slot snapshot pool (stride=32 + prompt_end=64)
        let handle = spawn_hybrid_scheduler(MockHybridEngine::new(64, 16, 32, 248044), tok.clone());
        let h0 = handle.health().await.unwrap();
        assert!(!h0.draft_speculation);
        assert_eq!(h0.hybrid_snapshots.unwrap().total_slots, 16);

        // 1. Prime cache with prompt_shared (70 tokens -> captures snapshots at 32 and 64)
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        handle
            .submit(InferenceRequest {
                prompt_tokens: prompt_shared.clone(),
                max_tokens: 4,
                sampling: SamplingParams::default(),
                tx: tx1,
            })
            .unwrap();
        while let Some(ev) = rx1.recv().await {
            if matches!(ev, TokenEvent::Finished { .. }) {
                break;
            }
        }

        // 2. Submit 3 concurrent requests sharing prompt_shared -> all must hit cached_tokens == 64
        //    and produce the EXACT same tokens as cold decode!
        let mut rxs = Vec::new();
        for _ in 0..3 {
            let (tx, rx) = mpsc::unbounded_channel();
            handle
                .submit(InferenceRequest {
                    prompt_tokens: prompt_warm.clone(),
                    max_tokens: 12,
                    sampling: SamplingParams::default(),
                    tx,
                })
                .unwrap();
            rxs.push(rx);
        }

        for mut rx in rxs {
            let mut cached = 0usize;
            let mut toks = Vec::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    TokenEvent::PrefillComplete { cached_tokens, .. } => cached = cached_tokens,
                    TokenEvent::Token { token_id } => toks.push(token_id),
                    TokenEvent::Finished { .. } => break,
                    TokenEvent::Error(e) => panic!("unexpected error: {e}"),
                }
            }
            assert_eq!(cached, 64, "expected warm prefix hit at page floor 64");
            assert_eq!(toks, cold_out, "warm snapshot+replay output must match cold bit-for-bit");
        }

        let h_end = handle.health().await.unwrap();
        assert_eq!(h_end.kv_active_blocks, 0, "zero leaked KV blocks after completion");
        let snap_stats = h_end.hybrid_snapshots.unwrap();
        assert!(snap_stats.captures >= 2);
        assert!(snap_stats.hits >= 3);
        assert_eq!(snap_stats.pinned_slots, 0);

        handle.shutdown();
        let _ = fs::remove_dir_all(&tmp_root);
    }
}
