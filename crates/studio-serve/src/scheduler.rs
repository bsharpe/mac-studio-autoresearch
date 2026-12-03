use crate::kv_cache::{KV_BLOCK_SIZE, KvCacheStats, PrefixKvManager};
use crate::sampler::{SamplingParams, TokenSampler};
use crate::tokenizer::Qwen3Tokenizer;
use anyhow::{Result, anyhow};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use studio_metal::qwen3::{Q3_MAX_BATCH_SEQS, Q3_MAX_BATCH_TOKENS, Qwen3Metal4Engine};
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
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    thread::Builder::new()
        .name("studio-gpu-scheduler".into())
        .spawn(move || {
            run_scheduler_loop(engine, tokenizer, cmd_rx);
        })
        .expect("failed to spawn studio-gpu-scheduler thread");
    SchedulerHandle { cmd_tx }
}

fn run_scheduler_loop(
    mut engine: Qwen3Metal4Engine,
    tokenizer: Arc<Qwen3Tokenizer>,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCommand>,
) {
    let total_blocks = engine.num_kv_blocks();
    let max_seq_len = engine.max_seq_len();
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
                        active_prefill = Some(ActiveSequence {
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
                                    active_decodes.push(seq);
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
                if seq.sampler.is_greedy() && active_prefill.is_none() && waiting.is_empty() {
                    // Double-buffered GPU-chained pipelined C=1 greedy decode (encodes step N+1 while N runs!).
                    let mut cur_slot: u32 = 0;
                    let mut cur_pos: u32 = seq.next_pos;
                    match engine.submit_token_paged_async(
                        cur_slot,
                        false,
                        seq.next_input_token,
                        cur_pos,
                        &seq.page_table,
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
                                        if let Ok(ev_next) = engine.submit_token_paged_async(
                                            next_slot,
                                            true,
                                            0,
                                            next_pos,
                                            &seq.page_table,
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
                let tok_ids: Vec<u32> = active_decodes.iter().map(|s| s.next_input_token).collect();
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
                                seq.sampler
                                    .sample(engine.batch_logits(idx), &seq.tokens[recent_start..])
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
                            let _ = seq
                                .tx
                                .send(TokenEvent::Error(format!("batch decode error: {e}")));
                            kv_mgr.release_blocks(&seq.page_table);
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
    }
}
