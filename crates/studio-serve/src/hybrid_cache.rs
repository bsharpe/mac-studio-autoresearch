//! Host-side Hybrid Prefix-Cache Manager for Qwen4-35B-A3B.
//!
//! Pairs standard 16-token paged full-attention KV + indexer blocks (strict 16-bit BF16 KV;
//! `KV_BLOCK_SIZE = 16` is an exact multiple of `indexer_compress_ratio = 4`, i.e., 4 complete
//! pooled indexer blocks per KV page) with a fixed LRU pool of `16..=32` full recurrent state
//! snapshot slots (`~1-2 GiB` GPU memory).
//!
//! Every Qwen4 recurrent snapshot captures all 4 per-sequence recurrent state components:
//! 1. 30x Gated DeltaNet FP32 SSM states (`30 * 32 * 128 * 128 * 4 B = 60.0 MiB`)
//! 2. 30x Gated DeltaNet BF16 depthwise conv1d windows (`30 * 8192 * 3 * 2 B = 1.41 MiB`)
//! 3. 1x PLE BF16 dilated depthwise conv1d window (`1 * 8192 * 9 * 2 B = 144 KiB`)
//! 4. 1x PLE last-2-token IDs (`2 * 4 B = 8 B`)
//!
//! Snapshots are always captured at completed 16-token KV page boundaries (configurable stride
//! `2048..4096` tokens and/or prompt-end page floor) so shared KV pages, pooled indexer blocks,
//! and recurrent states stay 100% synchronized with zero mutation of shared KV pages on replay.

use crate::kv_cache::{KV_BLOCK_SIZE, KvCacheStats, PrefixKvManager};
use anyhow::{Result, bail};
use serde::Serialize;
use std::collections::HashMap;

/// Qwen4 sparse full-attention indexer pooling ratio (4 tokens per pooled indexer block).
pub const INDEXER_COMPRESS_RATIO: usize = 4;
/// Exact number of complete pooled indexer blocks stored per 16-token KV page.
pub const INDEXER_BLOCKS_PER_KV_PAGE: usize = KV_BLOCK_SIZE / INDEXER_COMPRESS_RATIO;

const _: () = assert!(
    KV_BLOCK_SIZE % INDEXER_COMPRESS_RATIO == 0,
    "KV_BLOCK_SIZE must be an exact multiple of INDEXER_COMPRESS_RATIO"
);

/// Default fixed recurrent snapshot pool size (24 slots ~= 1.44 GiB GPU memory).
pub const DEFAULT_HYBRID_SNAPSHOT_SLOTS: usize = 24;
/// Recommended minimum pool size for concurrent coding-agent workloads (~0.96 GiB).
pub const MIN_RECOMMENDED_SNAPSHOT_SLOTS: usize = 16;
/// Recommended maximum pool size (~1.92 GiB).
pub const MAX_RECOMMENDED_SNAPSHOT_SLOTS: usize = 32;
/// Default periodic snapshot capture stride in tokens (exact multiple of `KV_BLOCK_SIZE`).
pub const DEFAULT_SNAPSHOT_STRIDE_TOKENS: usize = 2048;
/// Qwen4 PLE n-gram EOS reset token (`<|endoftext|>`, from `text_config.eos_token_id = 248044`).
pub const QWEN4_PLE_EOS_TOKEN_ID: u32 = 248_044;

/// Exact byte geometry of the 4 recurrent state components stored in each snapshot slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RecurrentStateLayout {
    /// Number of Gated DeltaNet linear-attention layers (30 in Qwen4-35B-A3B).
    pub deltanet_layers: usize,
    /// Number of DeltaNet value heads per layer (32).
    pub deltanet_value_heads: usize,
    /// DeltaNet key head dimension (128).
    pub deltanet_key_head_dim: usize,
    /// DeltaNet value head dimension (128).
    pub deltanet_value_head_dim: usize,
    /// Bytes per DeltaNet SSM state element (4 = FP32).
    pub deltanet_ssm_dtype_bytes: usize,
    /// DeltaNet depthwise conv1d channel width (`q+k+v = 8192`).
    pub deltanet_conv_channels: usize,
    /// DeltaNet conv1d history length (`kernel_size - 1 = 3`).
    pub deltanet_conv_history_len: usize,
    /// Bytes per DeltaNet conv1d state element (2 = BF16).
    pub deltanet_conv_dtype_bytes: usize,
    /// Number of PLE layers (1: layer index 1 / `ple_layer_ids = [2]`).
    pub ple_conv_layers: usize,
    /// PLE dilated depthwise conv1d channel width (`4 * 2048 = 8192`).
    pub ple_conv_channels: usize,
    /// PLE dilated conv1d history length (`(kernel_size - 1) * dilation = 3 * 3 = 9`).
    pub ple_conv_history_len: usize,
    /// Bytes per PLE conv1d state element (2 = BF16).
    pub ple_conv_dtype_bytes: usize,
    /// Number of trailing token IDs kept for PLE bigram/trigram hashing (2).
    pub ple_token_history_len: usize,
}

impl RecurrentStateLayout {
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            deltanet_layers: 30,
            deltanet_value_heads: 32,
            deltanet_key_head_dim: 128,
            deltanet_value_head_dim: 128,
            deltanet_ssm_dtype_bytes: 4,
            deltanet_conv_channels: 8192,
            deltanet_conv_history_len: 3,
            deltanet_conv_dtype_bytes: 2,
            ple_conv_layers: 1,
            ple_conv_channels: 8192,
            ple_conv_history_len: 9,
            ple_conv_dtype_bytes: 2,
            ple_token_history_len: 2,
        }
    }

    /// Component 1: 30x DeltaNet FP32 SSM states (`62,914,560` B = 60.0 MiB).
    pub const fn deltanet_ssm_bytes(&self) -> usize {
        self.deltanet_layers
            * self.deltanet_value_heads
            * self.deltanet_key_head_dim
            * self.deltanet_value_head_dim
            * self.deltanet_ssm_dtype_bytes
    }

    /// Component 2: 30x DeltaNet BF16 3-token conv1d windows (`1,474,560` B ~= 1.41 MiB).
    pub const fn deltanet_conv_bytes(&self) -> usize {
        self.deltanet_layers
            * self.deltanet_conv_channels
            * self.deltanet_conv_history_len
            * self.deltanet_conv_dtype_bytes
    }

    /// Component 3: 1x PLE BF16 9-token dilated conv1d window (`147,456` B = 144 KiB).
    pub const fn ple_conv_bytes(&self) -> usize {
        self.ple_conv_layers
            * self.ple_conv_channels
            * self.ple_conv_history_len
            * self.ple_conv_dtype_bytes
    }

    /// Component 4: 1x PLE last-2-token IDs (`8` B).
    pub const fn ple_token_history_bytes(&self) -> usize {
        self.ple_token_history_len * std::mem::size_of::<u32>()
    }

    /// Total unpadded bytes across all 4 recurrent state components for one snapshot slot.
    pub const fn total_bytes_per_slot(&self) -> usize {
        self.deltanet_ssm_bytes()
            + self.deltanet_conv_bytes()
            + self.ple_conv_bytes()
            + self.ple_token_history_bytes()
    }

    /// Total GPU memory footprint for a snapshot pool of `num_slots` slots.
    pub const fn pool_bytes(&self, num_slots: usize) -> u64 {
        (self.total_bytes_per_slot() as u64) * (num_slots as u64)
    }
}

impl Default for RecurrentStateLayout {
    fn default() -> Self {
        Self::qwen4_35b_a3b()
    }
}

/// Configuration for [`HybridPrefixCache`].
#[derive(Debug, Clone, Copy)]
pub struct HybridCacheConfig {
    /// Total physical 16-token full-attention KV (+ indexer) pages.
    pub total_kv_blocks: usize,
    /// Fixed number of GPU recurrent snapshot slots (recommended `16..=32`, `0` disables snapshots).
    pub snapshot_slots: usize,
    /// Periodic snapshot capture stride in tokens (e.g., `2048` or `4096`; must be a non-zero
    /// multiple of [`KV_BLOCK_SIZE`]).
    pub snapshot_stride_tokens: usize,
    /// Whether to also capture a snapshot at the last complete 16-token page boundary of each prompt.
    pub capture_prompt_end: bool,
    /// Byte layout of the 4 recurrent state components per snapshot slot.
    pub state_layout: RecurrentStateLayout,
}

impl HybridCacheConfig {
    pub fn qwen4_default(total_kv_blocks: usize, snapshot_slots: usize) -> Self {
        Self {
            total_kv_blocks,
            snapshot_slots,
            snapshot_stride_tokens: DEFAULT_SNAPSHOT_STRIDE_TOKENS,
            capture_prompt_end: true,
            state_layout: RecurrentStateLayout::qwen4_35b_a3b(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.snapshot_stride_tokens == 0 || self.snapshot_stride_tokens % KV_BLOCK_SIZE != 0 {
            bail!(
                "snapshot_stride_tokens ({}) must be a positive multiple of KV_BLOCK_SIZE ({})",
                self.snapshot_stride_tokens,
                KV_BLOCK_SIZE
            );
        }
        Ok(())
    }
}

/// Content-addressed key for a recurrent snapshot captured at exact page-aligned prefix length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SnapshotKey {
    num_tokens: usize,
    block_hash: u128,
}

/// Host metadata tracking all 4 recurrent state components residing in one GPU snapshot slot.
#[derive(Debug, Clone)]
struct SnapshotSlot {
    key: Option<SnapshotKey>,
    /// Component 4 metadata: last 2 token IDs at the snapshot boundary (for PLE verification).
    ple_last_two: [u32; 2],
    /// Number of active restore/save pins preventing eviction while a GPU copy uses this slot.
    pin_count: u32,
    lru_stamp: u64,
}

/// Result of matching a prompt against [`HybridPrefixCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridPrefixMatch {
    /// Pinned (`ref_count >= 1`) shared 16-token full-attention KV + indexer page IDs covering
    /// `0..cached_tokens`. Guaranteed read-only; replay writes only to freshly allocated pages.
    pub kv_blocks: Vec<u32>,
    /// Exact number of prefix tokens skipped (`kv_blocks.len() * KV_BLOCK_SIZE`, strictly `< prompt_len`).
    pub cached_tokens: usize,
    /// Exact token index from which prefill/replay must resume (`== cached_tokens`).
    pub replay_start_pos: usize,
    /// Number of prompt tokens remaining to compute (`prompt_len - cached_tokens`, always `>= 1`).
    pub replay_tokens: usize,
    /// GPU recurrent snapshot slot to restore before replaying from `replay_start_pos`
    /// (`None` on cold miss when `cached_tokens == 0`).
    pub snapshot_slot: Option<u32>,
    /// Chained 128-bit block hash at `cached_tokens` (`0` on cold miss).
    pub last_block_hash: u128,
    /// Number of complete 4-token pooled indexer blocks covered by `kv_blocks`
    /// (`kv_blocks.len() * INDEXER_BLOCKS_PER_KV_PAGE`).
    pub matched_indexer_blocks: usize,
    /// Host-recorded PLE last-2-token IDs at the matched snapshot boundary.
    pub matched_ple_last_two: Option<[u32; 2]>,
}

/// Observable telemetry for the recurrent snapshot pool (included in Qwen4 `/health`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct HybridSnapshotStats {
    pub total_slots: usize,
    pub used_slots: usize,
    pub free_slots: usize,
    pub pinned_slots: usize,
    pub snapshot_stride_tokens: usize,
    pub indexer_blocks_per_kv_page: usize,
    pub bytes_per_snapshot: usize,
    pub total_pool_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub captures: u64,
    pub evictions: u64,
}

/// Host-side Hybrid Prefix-Cache Manager for Qwen4-35B-A3B.
///
/// Combines:
/// - [`PrefixKvManager`] for 16-token paged full-attention KV + indexer blocks (4 indexer blocks/page), and
/// - A fixed-size LRU pool of `snapshot_slots` GPU recurrent snapshots (all 4 recurrent state parts).
pub struct HybridPrefixCache {
    kv: PrefixKvManager,
    config: HybridCacheConfig,
    slots: Vec<SnapshotSlot>,
    free_slots: Vec<u32>,
    snapshot_table: HashMap<SnapshotKey, u32>,
    clock: u64,
    hits: u64,
    misses: u64,
    captures: u64,
    evictions: u64,
}

impl HybridPrefixCache {
    pub fn new(config: HybridCacheConfig) -> Result<Self> {
        config.validate()?;
        let mut slots = Vec::with_capacity(config.snapshot_slots);
        let mut free_slots = Vec::with_capacity(config.snapshot_slots);
        for i in 0..config.snapshot_slots {
            slots.push(SnapshotSlot {
                key: None,
                ple_last_two: [0, 0],
                pin_count: 0,
                lru_stamp: 0,
            });
            free_slots.push((config.snapshot_slots - 1 - i) as u32);
        }
        Ok(Self {
            kv: PrefixKvManager::new(config.total_kv_blocks),
            config,
            slots,
            free_slots,
            snapshot_table: HashMap::new(),
            clock: 1,
            hits: 0,
            misses: 0,
            captures: 0,
            evictions: 0,
        })
    }

    pub fn config(&self) -> HybridCacheConfig {
        self.config
    }

    pub fn kv_stats(&self) -> KvCacheStats {
        self.kv.stats()
    }

    pub fn snapshot_stats(&self) -> HybridSnapshotStats {
        let mut used = 0usize;
        let mut pinned = 0usize;
        for s in &self.slots {
            if s.key.is_some() {
                used += 1;
            }
            if s.pin_count > 0 {
                pinned += 1;
            }
        }
        HybridSnapshotStats {
            total_slots: self.slots.len(),
            used_slots: used,
            free_slots: self.free_slots.len(),
            pinned_slots: pinned,
            snapshot_stride_tokens: self.config.snapshot_stride_tokens,
            indexer_blocks_per_kv_page: INDEXER_BLOCKS_PER_KV_PAGE,
            bytes_per_snapshot: self.config.state_layout.total_bytes_per_slot(),
            total_pool_bytes: self.config.state_layout.pool_bytes(self.slots.len()),
            hits: self.hits,
            misses: self.misses,
            captures: self.captures,
            evictions: self.evictions,
        }
    }

    /// Match the deepest reusable hybrid prefix (both resident 16-token KV/indexer pages AND
    /// a resident recurrent snapshot slot) for `prompt_tokens`.
    ///
    /// Invariants guaranteed on return:
    /// 1. `cached_tokens == kv_blocks.len() * KV_BLOCK_SIZE` and `cached_tokens < prompt_tokens.len()`.
    /// 2. `matched_indexer_blocks == kv_blocks.len() * INDEXER_BLOCKS_PER_KV_PAGE` (exact alignment).
    /// 3. All returned `kv_blocks` are pinned (`ref_count >= 1`) and strictly read-only; any extra
    ///    KV blocks beyond the deepest available recurrent snapshot are immediately released so
    ///    replay into freshly allocated private blocks never mutates shared cached KV pages.
    /// 4. If `snapshot_slot` is `Some(slot)`, that slot's LRU stamp is refreshed.
    pub fn match_prefix(&mut self, prompt_tokens: &[u32]) -> HybridPrefixMatch {
        if prompt_tokens.len() <= KV_BLOCK_SIZE || self.slots.is_empty() {
            self.misses += 1;
            return HybridPrefixMatch {
                kv_blocks: Vec::new(),
                cached_tokens: 0,
                replay_start_pos: 0,
                replay_tokens: prompt_tokens.len(),
                snapshot_slot: None,
                last_block_hash: 0,
                matched_indexer_blocks: 0,
                matched_ple_last_two: None,
            };
        }

        // Step 1: Match longest contiguous resident 16-token KV prefix (< prompt_tokens.len()).
        let (mut kv_blocks, block_hashes) = self.kv.match_prefix_with_hashes(prompt_tokens);
        if kv_blocks.is_empty() {
            self.misses += 1;
            return HybridPrefixMatch {
                kv_blocks: Vec::new(),
                cached_tokens: 0,
                replay_start_pos: 0,
                replay_tokens: prompt_tokens.len(),
                snapshot_slot: None,
                last_block_hash: 0,
                matched_indexer_blocks: 0,
                matched_ple_last_two: None,
            };
        }

        // Step 2: Walk backward across matched page boundaries to find the deepest resident snapshot.
        let mut best: Option<(usize, u32, u128, [u32; 2])> = None;
        for num_blocks in (1..=kv_blocks.len()).rev() {
            let num_tokens = num_blocks * KV_BLOCK_SIZE;
            let hash = block_hashes[num_blocks - 1];
            let key = SnapshotKey {
                num_tokens,
                block_hash: hash,
            };
            if let Some(&slot_id) = self.snapshot_table.get(&key) {
                let slot = &mut self.slots[slot_id as usize];
                // Extra defensive verification: last-2-token IDs must match prompt_tokens.
                let expected_last_two = [
                    prompt_tokens[num_tokens - 2],
                    prompt_tokens[num_tokens - 1],
                ];
                if slot.ple_last_two == expected_last_two {
                    self.clock += 1;
                    slot.lru_stamp = self.clock;
                    best = Some((num_blocks, slot_id, hash, slot.ple_last_two));
                    break;
                }
            }
        }

        match best {
            Some((snap_blocks, slot_id, hash, last_two)) => {
                // Release any KV blocks past `snap_blocks` so replay writes ONLY into fresh private blocks.
                if snap_blocks < kv_blocks.len() {
                    self.kv.release_blocks(&kv_blocks[snap_blocks..]);
                    kv_blocks.truncate(snap_blocks);
                }
                let cached_tokens = snap_blocks * KV_BLOCK_SIZE;
                self.hits += 1;
                HybridPrefixMatch {
                    kv_blocks,
                    cached_tokens,
                    replay_start_pos: cached_tokens,
                    replay_tokens: prompt_tokens.len() - cached_tokens,
                    snapshot_slot: Some(slot_id),
                    last_block_hash: hash,
                    matched_indexer_blocks: snap_blocks * INDEXER_BLOCKS_PER_KV_PAGE,
                    matched_ple_last_two: Some(last_two),
                }
            }
            None => {
                // No recurrent snapshot exists on this prefix: release matched KV blocks for cold prefill.
                self.kv.release_blocks(&kv_blocks);
                self.misses += 1;
                HybridPrefixMatch {
                    kv_blocks: Vec::new(),
                    cached_tokens: 0,
                    replay_start_pos: 0,
                    replay_tokens: prompt_tokens.len(),
                    snapshot_slot: None,
                    last_block_hash: 0,
                    matched_indexer_blocks: 0,
                    matched_ple_last_two: None,
                }
            }
        }
    }

    /// Computes the ordered list of page-aligned token positions (`> replay_start_pos`) where
    /// recurrent snapshots should be captured during prefill of a `prompt_len`-token prompt.
    ///
    /// Includes periodic stride checkpoints (`k * snapshot_stride_tokens`) and, when enabled,
    /// the prompt-end 16-token page floor (`(prompt_len / 16) * 16`).
    pub fn plan_snapshot_targets(&self, prompt_len: usize, replay_start_pos: usize) -> Vec<usize> {
        if self.slots.is_empty() || prompt_len < KV_BLOCK_SIZE {
            return Vec::new();
        }
        let page_floor = (prompt_len / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
        if page_floor <= replay_start_pos {
            return Vec::new();
        }

        let stride = self.config.snapshot_stride_tokens;
        let mut targets = Vec::new();
        let first_k = (replay_start_pos / stride) + 1;
        let mut pos = first_k.saturating_mul(stride);
        while pos <= page_floor {
            targets.push(pos);
            pos = match pos.checked_add(stride) {
                Some(next) => next,
                None => break,
            };
        }
        if self.config.capture_prompt_end && targets.last().copied() != Some(page_floor) {
            targets.push(page_floor);
        }
        targets
    }

    /// Checks whether a snapshot for `(num_tokens, block_hash)` is already resident, touching its
    /// LRU timestamp if present.
    pub fn has_snapshot(&mut self, num_tokens: usize, block_hash: u128) -> bool {
        let key = SnapshotKey {
            num_tokens,
            block_hash,
        };
        if let Some(&slot_id) = self.snapshot_table.get(&key) {
            self.clock += 1;
            self.slots[slot_id as usize].lru_stamp = self.clock;
            return true;
        }
        false
    }

    /// Reserves a snapshot slot (allocating a free slot or evicting the oldest unpinned LRU slot)
    /// to capture recurrent state at `(num_tokens, block_hash)`.
    ///
    /// Returns `None` if snapshots are disabled, if an identical snapshot is already cached (LRU
    /// refreshed), or if every slot is currently pinned.
    pub fn reserve_snapshot_slot(&mut self, num_tokens: usize, block_hash: u128) -> Option<u32> {
        if self.slots.is_empty() || num_tokens == 0 || num_tokens % KV_BLOCK_SIZE != 0 {
            return None;
        }
        let key = SnapshotKey {
            num_tokens,
            block_hash,
        };
        if let Some(&existing_slot) = self.snapshot_table.get(&key) {
            self.clock += 1;
            self.slots[existing_slot as usize].lru_stamp = self.clock;
            return None;
        }

        if let Some(slot_id) = self.free_slots.pop() {
            let slot = &mut self.slots[slot_id as usize];
            debug_assert!(slot.key.is_none());
            debug_assert_eq!(slot.pin_count, 0);
            slot.pin_count = 1;
            self.clock += 1;
            slot.lru_stamp = self.clock;
            return Some(slot_id);
        }

        // Pool is full (16..32 slots): O(N) exact LRU scan over unpinned slots is <50 ns.
        let mut victim: Option<(usize, u64)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.pin_count > 0 {
                continue;
            }
            match victim {
                None => victim = Some((idx, slot.lru_stamp)),
                Some((_, best_stamp)) if slot.lru_stamp < best_stamp => {
                    victim = Some((idx, slot.lru_stamp));
                }
                _ => {}
            }
        }

        let (victim_idx, _) = victim?;
        let slot_id = victim_idx as u32;
        if let Some(old_key) = self.slots[victim_idx].key.take()
            && self.snapshot_table.get(&old_key) == Some(&slot_id)
        {
            self.snapshot_table.remove(&old_key);
        }
        self.evictions += 1;
        let slot = &mut self.slots[victim_idx];
        slot.pin_count = 1;
        self.clock += 1;
        slot.lru_stamp = self.clock;
        Some(slot_id)
    }

    /// Commits a previously reserved snapshot slot after the GPU `save_recurrent_snapshot`
    /// completes, releasing the transient reservation pin and publishing it for prefix hits.
    pub fn commit_snapshot(
        &mut self,
        slot_id: u32,
        num_tokens: usize,
        block_hash: u128,
        ple_last_two: [u32; 2],
    ) {
        let key = SnapshotKey {
            num_tokens,
            block_hash,
        };
        let slot = &mut self.slots[slot_id as usize];
        slot.pin_count = slot.pin_count.saturating_sub(1);

        // Handle rare race where an identical snapshot was already published while saving.
        if let Some(&existing) = self.snapshot_table.get(&key) {
            if existing != slot_id {
                slot.key = None;
                self.free_slots.push(slot_id);
            }
            return;
        }

        self.clock += 1;
        slot.key = Some(key);
        slot.ple_last_two = ple_last_two;
        slot.lru_stamp = self.clock;
        self.snapshot_table.insert(key, slot_id);
        self.captures += 1;
    }

    /// Aborts a reserved snapshot slot if the GPU save failed, returning the slot to the free list.
    pub fn abort_snapshot(&mut self, slot_id: u32) {
        let slot = &mut self.slots[slot_id as usize];
        slot.pin_count = slot.pin_count.saturating_sub(1);
        if slot.key.is_none() && slot.pin_count == 0 {
            self.free_slots.push(slot_id);
        }
    }

    /// Pins a snapshot slot so it cannot be evicted while an asynchronous restore copy runs.
    pub fn pin_snapshot(&mut self, slot_id: u32) {
        let slot = &mut self.slots[slot_id as usize];
        slot.pin_count += 1;
        self.clock += 1;
        slot.lru_stamp = self.clock;
    }

    /// Releases a pin previously acquired with [`Self::pin_snapshot`].
    pub fn unpin_snapshot(&mut self, slot_id: u32) {
        let slot = &mut self.slots[slot_id as usize];
        slot.pin_count = slot.pin_count.saturating_sub(1);
    }

    /// Allocates `count` physical 16-token KV/indexer blocks (delegating to [`PrefixKvManager`]).
    pub fn allocate_kv_blocks(&mut self, count: usize) -> Result<Vec<u32>> {
        self.kv.allocate_blocks(count)
    }

    /// Registers a completed 16-token KV/indexer block into the prefix table.
    pub fn register_full_kv_block(
        &mut self,
        block_id: u32,
        parent_hash: u128,
        tokens: [u32; KV_BLOCK_SIZE],
    ) -> u128 {
        self.kv.register_full_block(block_id, parent_hash, tokens)
    }

    /// Releases all physical KV/indexer blocks owned by a sequence.
    pub fn release_kv_blocks(&mut self, block_ids: &[u32]) {
        self.kv.release_blocks(block_ids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn register_prompt_kv(
        cache: &mut HybridPrefixCache,
        blocks: &[u32],
        tokens: &[u32],
    ) -> Vec<u128> {
        let mut h = 0u128;
        let mut hashes = Vec::new();
        for (&bid, chunk) in blocks.iter().zip(tokens.chunks_exact(KV_BLOCK_SIZE)) {
            h = cache.register_full_kv_block(bid, h, chunk.try_into().unwrap());
            hashes.push(h);
        }
        hashes
    }

    #[test]
    fn qwen4_recurrent_state_layout_matches_budget_math() {
        let layout = RecurrentStateLayout::qwen4_35b_a3b();
        // 30 * 32 * 128 * 128 * 4 = 62,914,560 bytes (60.0 MiB)
        assert_eq!(layout.deltanet_ssm_bytes(), 60 * 1024 * 1024);
        // 30 * 8192 * 3 * 2 = 1,474,560 bytes
        assert_eq!(layout.deltanet_conv_bytes(), 30 * 8192 * 3 * 2);
        // 1 * 8192 * 9 * 2 = 147,456 bytes (144 KiB)
        assert_eq!(layout.ple_conv_bytes(), 8192 * 9 * 2);
        // 2 * u32 = 8 bytes
        assert_eq!(layout.ple_token_history_bytes(), 8);
        assert_eq!(layout.total_bytes_per_slot(), 64_536_584);

        // 16..=32 slots sit cleanly in the ~1-2 GiB budget
        let bytes_16 = layout.pool_bytes(16);
        let bytes_32 = layout.pool_bytes(32);
        assert!(bytes_16 >= 950 * 1024 * 1024 && bytes_16 <= 1100 * 1024 * 1024);
        assert!(bytes_32 >= 1900 * 1024 * 1024 && bytes_32 <= 2150 * 1024 * 1024);
        assert_eq!(INDEXER_BLOCKS_PER_KV_PAGE, 4);
    }

    #[test]
    fn hybrid_prefix_match_restores_deepest_snapshot_and_computes_replay_offset() {
        let cfg = HybridCacheConfig {
            total_kv_blocks: 64,
            snapshot_slots: 16,
            snapshot_stride_tokens: 32, // 2 KV pages for concise unit testing
            capture_prompt_end: true,
            state_layout: RecurrentStateLayout::qwen4_35b_a3b(),
        };
        let mut cache = HybridPrefixCache::new(cfg).unwrap();

        // Prompt A: 70 tokens (4 full 16-tok pages = 64 tokens + 6 tail tokens)
        let prompt_a: Vec<u32> = (100..170).collect();
        let m0 = cache.match_prefix(&prompt_a);
        assert_eq!(m0.cached_tokens, 0);
        assert_eq!(m0.replay_start_pos, 0);
        assert_eq!(m0.replay_tokens, 70);
        assert_eq!(m0.snapshot_slot, None);

        // Planned targets from 0 for len=70 with stride=32 + prompt_end: [32, 64]
        assert_eq!(cache.plan_snapshot_targets(70, 0), vec![32, 64]);

        let blks_a = cache.allocate_kv_blocks(5).unwrap(); // 5 pages for 70 tokens
        let hashes_a = register_prompt_kv(&mut cache, &blks_a, &prompt_a);

        // Capture stride snapshot at 32 (block idx 1) and prompt-end floor snapshot at 64 (block idx 3)
        let s32 = cache.reserve_snapshot_slot(32, hashes_a[1]).unwrap();
        cache.commit_snapshot(s32, 32, hashes_a[1], [prompt_a[30], prompt_a[31]]);

        let s64 = cache.reserve_snapshot_slot(64, hashes_a[3]).unwrap();
        cache.commit_snapshot(s64, 64, hashes_a[3], [prompt_a[62], prompt_a[63]]);

        // Request B: shares all 70 tokens + 15 new delta tokens -> hits snapshot at 64!
        let mut prompt_b = prompt_a.clone();
        prompt_b.extend(500..515);
        let mb = cache.match_prefix(&prompt_b);
        assert_eq!(mb.cached_tokens, 64);
        assert_eq!(mb.replay_start_pos, 64);
        assert_eq!(mb.replay_tokens, 21); // 6 tail + 15 delta
        assert_eq!(mb.snapshot_slot, Some(s64));
        assert_eq!(mb.kv_blocks, blks_a[..4]);
        assert_eq!(mb.matched_indexer_blocks, 16); // 4 KV pages * 4 indexer blocks/page
        assert_eq!(mb.matched_ple_last_two, Some([prompt_a[62], prompt_a[63]]));

        // Request C: branches at token 50 (KV matches 3 full blocks = 48 tokens, but deepest snapshot is 32!)
        // Must truncate shared KV blocks to 2 blocks (32 tokens) and release block #2 so replay
        // from 32 never mutates shared cached KV block #2!
        let mut prompt_c = prompt_a[..50].to_vec();
        prompt_c.extend(900..910);
        let mc = cache.match_prefix(&prompt_c);
        assert_eq!(mc.cached_tokens, 32);
        assert_eq!(mc.replay_start_pos, 32);
        assert_eq!(mc.replay_tokens, 28); // 60 - 32
        assert_eq!(mc.snapshot_slot, Some(s32));
        assert_eq!(mc.kv_blocks, blks_a[..2]);
        assert_eq!(mc.matched_indexer_blocks, 8);

        // Release all sequences and verify zero leaked active KV refs
        cache.release_kv_blocks(&blks_a);
        cache.release_kv_blocks(&mb.kv_blocks);
        cache.release_kv_blocks(&mc.kv_blocks);
        assert_eq!(cache.kv_stats().active_referenced_blocks, 0);
        assert_eq!(cache.kv_stats().cached_unreferenced_blocks, 4);
    }

    #[test]
    fn snapshot_pool_lru_evicts_oldest_unpinned_and_respects_pins() {
        let cfg = HybridCacheConfig {
            total_kv_blocks: 32,
            snapshot_slots: 2,
            snapshot_stride_tokens: 16,
            capture_prompt_end: true,
            state_layout: RecurrentStateLayout::qwen4_35b_a3b(),
        };
        let mut cache = HybridPrefixCache::new(cfg).unwrap();

        let s0 = cache.reserve_snapshot_slot(16, 111).unwrap();
        cache.commit_snapshot(s0, 16, 111, [14, 15]);
        let s1 = cache.reserve_snapshot_slot(32, 222).unwrap();
        cache.commit_snapshot(s1, 32, 222, [30, 31]);

        // Pin s0 (the oldest slot) -> allocating a 3rd snapshot must evict s1 instead of s0!
        cache.pin_snapshot(s0);
        let s_new = cache.reserve_snapshot_slot(48, 333).unwrap();
        assert_eq!(s_new, s1);
        cache.commit_snapshot(s_new, 48, 333, [46, 47]);
        assert_eq!(cache.snapshot_stats().evictions, 1);

        // Duplicate reserve of already-cached key returns None and refreshes LRU without eviction
        assert_eq!(cache.reserve_snapshot_slot(16, 111), None);
        assert_eq!(cache.snapshot_stats().evictions, 1);

        // If ALL slots are pinned, reserve returns None cleanly instead of corrupting an in-flight slot
        cache.pin_snapshot(s_new);
        assert_eq!(cache.reserve_snapshot_slot(64, 444), None);

        cache.unpin_snapshot(s0);
        cache.unpin_snapshot(s_new);
        assert_eq!(cache.snapshot_stats().pinned_slots, 0);
    }

    #[test]
    fn orphaned_snapshot_is_never_restored_after_kv_eviction() {
        let cfg = HybridCacheConfig {
            total_kv_blocks: 2,
            snapshot_slots: 4,
            snapshot_stride_tokens: 16,
            capture_prompt_end: true,
            state_layout: RecurrentStateLayout::qwen4_35b_a3b(),
        };
        let mut cache = HybridPrefixCache::new(cfg).unwrap();

        // Populate 2 KV blocks for prompt A and snapshot at 32
        let prompt_a: Vec<u32> = (0..33).collect();
        let blks_a = cache.allocate_kv_blocks(2).unwrap();
        let hashes_a = register_prompt_kv(&mut cache, &blks_a, &prompt_a);
        let s32 = cache.reserve_snapshot_slot(32, hashes_a[1]).unwrap();
        cache.commit_snapshot(s32, 32, hashes_a[1], [30, 31]);
        cache.release_kv_blocks(&blks_a);

        // Evict all KV blocks by allocating for unrelated request B
        let blks_b = cache.allocate_kv_blocks(2).unwrap();
        cache.release_kv_blocks(&blks_b);

        // Snapshot still exists in snapshot pool, but its full-attention KV blocks were evicted!
        // `match_prefix` MUST return a cold miss (cached_tokens == 0, snapshot_slot == None).
        let m = cache.match_prefix(&prompt_a);
        assert_eq!(m.cached_tokens, 0);
        assert_eq!(m.snapshot_slot, None);
        assert!(m.kv_blocks.is_empty());
    }

    #[test]
    fn plan_snapshot_targets_handles_large_stride_and_prompt_end() {
        let cfg = HybridCacheConfig {
            total_kv_blocks: 1024,
            snapshot_slots: 24,
            snapshot_stride_tokens: 2048,
            capture_prompt_end: true,
            state_layout: RecurrentStateLayout::qwen4_35b_a3b(),
        };
        let cache = HybridPrefixCache::new(cfg).unwrap();

        // 5000 tokens -> page floor 4992 -> stride checkpoints [2048, 4096] + prompt_end 4992
        assert_eq!(cache.plan_snapshot_targets(5000, 0), vec![2048, 4096, 4992]);
        // Resuming from 4096 -> only [4992]
        assert_eq!(cache.plan_snapshot_targets(5000, 4096), vec![4992]);
        // Prompt aligned exactly to stride (4096) -> no duplicate entry
        assert_eq!(cache.plan_snapshot_targets(4096, 0), vec![2048, 4096]);
        // Short prompt (< 16 tokens) -> no page-aligned snapshot target
        assert!(cache.plan_snapshot_targets(15, 0).is_empty());
    }
}
