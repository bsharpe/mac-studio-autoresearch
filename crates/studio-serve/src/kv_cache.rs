use anyhow::{Result, bail};
use std::collections::{HashMap, VecDeque};

pub const KV_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BlockKey {
    parent_hash: u128,
    tokens: [u32; KV_BLOCK_SIZE],
}

#[derive(Debug, Clone)]
struct PhysicalBlock {
    ref_count: u32,
    key: Option<BlockKey>,
    block_hash: u128,
    lru_stamp: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct KvCacheStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub cached_unreferenced_blocks: usize,
    pub active_referenced_blocks: usize,
    pub kv_block_size: usize,
}

/// Collision-free O(1) chained-hash Prefix KV Cache + Paged Block Allocator.
///
/// Manages `total_blocks` physical 16-token strict-16-bit BF16 KV blocks (e.g. 8,192 blocks = 128k tokens).
/// Full 16-token blocks are content-addressed by `(parent_hash, tokens[0..16])` and shared zero-copy
/// across concurrent coding-agent requests via reference counting.
pub struct PrefixKvManager {
    blocks: Vec<PhysicalBlock>,
    free_list: Vec<u32>,
    prefix_table: HashMap<BlockKey, u32>,
    /// Lazy LRU queue of `(block_id, lru_stamp)`. Stale entries (re-referenced or already evicted) are skipped.
    lru_queue: VecDeque<(u32, u64)>,
    clock: u64,
}

impl PrefixKvManager {
    pub fn new(total_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut free_list = Vec::with_capacity(total_blocks);
        for id in 0..total_blocks {
            blocks.push(PhysicalBlock {
                ref_count: 0,
                key: None,
                block_hash: 0,
                lru_stamp: 0,
            });
            // Push in reverse so low block IDs are allocated first (friendly to contiguous locality).
            free_list.push((total_blocks - 1 - id) as u32);
        }
        Self {
            blocks,
            free_list,
            prefix_table: HashMap::new(),
            lru_queue: VecDeque::new(),
            clock: 1,
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn stats(&self) -> KvCacheStats {
        let mut active = 0usize;
        let mut cached_unref = 0usize;
        for b in &self.blocks {
            if b.ref_count > 0 {
                active += 1;
            } else if b.key.is_some() {
                cached_unref += 1;
            }
        }
        KvCacheStats {
            total_blocks: self.blocks.len(),
            free_blocks: self.free_list.len(),
            cached_unreferenced_blocks: cached_unref,
            active_referenced_blocks: active,
            kv_block_size: KV_BLOCK_SIZE,
        }
    }

    /// Match the longest cached prefix of `prompt_tokens`, leaving at least 1 uncached token
    /// at the end so prefill always produces logits for the final prompt token.
    ///
    /// Returns `(matched_block_ids, num_cached_tokens, last_matched_hash)`.
    /// Every returned block has its `ref_count` incremented!
    pub fn match_prefix(&mut self, prompt_tokens: &[u32]) -> (Vec<u32>, usize, u128) {
        if prompt_tokens.len() <= KV_BLOCK_SIZE {
            return (Vec::new(), 0, 0);
        }
        // Leave at least 1 uncached token at the end for final-token logit computation.
        let max_full_blocks = (prompt_tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut matched = Vec::with_capacity(max_full_blocks);
        let mut parent_hash = 0u128;

        for blk_idx in 0..max_full_blocks {
            let start = blk_idx * KV_BLOCK_SIZE;
            let mut toks = [0u32; KV_BLOCK_SIZE];
            toks.copy_from_slice(&prompt_tokens[start..start + KV_BLOCK_SIZE]);
            let key = BlockKey {
                parent_hash,
                tokens: toks,
            };
            let Some(&phys_id) = self.prefix_table.get(&key) else {
                break;
            };
            let b = &mut self.blocks[phys_id as usize];
            b.ref_count += 1;
            self.clock += 1;
            b.lru_stamp = self.clock;
            parent_hash = b.block_hash;
            matched.push(phys_id);
        }

        let cached_tokens = matched.len() * KV_BLOCK_SIZE;
        (matched, cached_tokens, parent_hash)
    }

    /// Match the longest cached prefix of `prompt_tokens`, returning both the matched physical
    /// block IDs and the chained `block_hash` at each matched 16-token block boundary.
    ///
    /// Leaves at least 1 uncached token at the end so prefill always produces final-token logits.
    /// Every returned block has its `ref_count` incremented!
    pub fn match_prefix_with_hashes(&mut self, prompt_tokens: &[u32]) -> (Vec<u32>, Vec<u128>) {
        if prompt_tokens.len() <= KV_BLOCK_SIZE {
            return (Vec::new(), Vec::new());
        }
        let max_full_blocks = (prompt_tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut matched = Vec::with_capacity(max_full_blocks);
        let mut hashes = Vec::with_capacity(max_full_blocks);
        let mut parent_hash = 0u128;

        for blk_idx in 0..max_full_blocks {
            let start = blk_idx * KV_BLOCK_SIZE;
            let mut toks = [0u32; KV_BLOCK_SIZE];
            toks.copy_from_slice(&prompt_tokens[start..start + KV_BLOCK_SIZE]);
            let key = BlockKey {
                parent_hash,
                tokens: toks,
            };
            let Some(&phys_id) = self.prefix_table.get(&key) else {
                break;
            };
            let b = &mut self.blocks[phys_id as usize];
            b.ref_count += 1;
            self.clock += 1;
            b.lru_stamp = self.clock;
            parent_hash = b.block_hash;
            matched.push(phys_id);
            hashes.push(parent_hash);
        }

        (matched, hashes)
    }

    /// Allocate `count` fresh physical blocks (evicting LRU unreferenced cached blocks if needed).
    /// Returned blocks have `ref_count = 1`.
    pub fn allocate_blocks(&mut self, count: usize) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            match self.alloc_one() {
                Some(id) => out.push(id),
                None => {
                    // Roll back already-allocated blocks on OOM.
                    self.release_blocks(&out);
                    bail!(
                        "KV cache exhausted: could not allocate {count} blocks (total={}, active={})",
                        self.blocks.len(),
                        self.stats().active_referenced_blocks
                    );
                }
            }
        }
        Ok(out)
    }

    fn alloc_one(&mut self) -> Option<u32> {
        if let Some(id) = self.free_list.pop() {
            let b = &mut self.blocks[id as usize];
            debug_assert_eq!(b.ref_count, 0);
            debug_assert!(b.key.is_none());
            b.ref_count = 1;
            self.clock += 1;
            b.lru_stamp = self.clock;
            return Some(id);
        }

        // Evict oldest unreferenced cached block from LRU queue.
        while let Some((id, stamp)) = self.lru_queue.pop_front() {
            let b = &mut self.blocks[id as usize];
            if b.ref_count > 0 || b.lru_stamp != stamp {
                continue;
            }
            if let Some(old_key) = b.key.take() {
                if self.prefix_table.get(&old_key) == Some(&id) {
                    self.prefix_table.remove(&old_key);
                }
            }
            b.block_hash = 0;
            b.ref_count = 1;
            self.clock += 1;
            b.lru_stamp = self.clock;
            return Some(id);
        }

        None
    }

    /// Register a filled 16-token block into the prefix cache.
    /// Returns `(canonical_block_id, block_hash)`.
    ///
    /// If an identical `(parent_hash, tokens)` block is already cached under another physical ID,
    /// we keep the existing cached entry and leave `block_id` uncached (it will return to `free_list`
    /// upon release, preventing duplicate cache entries!).
    pub fn register_full_block(
        &mut self,
        block_id: u32,
        parent_hash: u128,
        tokens: [u32; KV_BLOCK_SIZE],
    ) -> u128 {
        let block_hash = hash_block(parent_hash, &tokens);
        let key = BlockKey {
            parent_hash,
            tokens,
        };
        if let Some(&existing_id) = self.prefix_table.get(&key) {
            return self.blocks[existing_id as usize].block_hash;
        }
        let b = &mut self.blocks[block_id as usize];
        debug_assert!(b.ref_count > 0);
        if b.key.is_none() {
            b.key = Some(key.clone());
            b.block_hash = block_hash;
            self.prefix_table.insert(key, block_id);
        }
        block_hash
    }

    /// Release all physical blocks owned by a finished or cancelled sequence.
    /// Cached blocks remain resident in the LRU pool for future O(1) prefix hits!
    pub fn release_blocks(&mut self, block_ids: &[u32]) {
        // Release from leaf to root so LRU naturally evicts leaves before roots!
        for &id in block_ids.iter().rev() {
            let b = &mut self.blocks[id as usize];
            if b.ref_count == 0 {
                continue;
            }
            b.ref_count -= 1;
            if b.ref_count == 0 {
                if b.key.is_some() {
                    self.clock += 1;
                    b.lru_stamp = self.clock;
                    self.lru_queue.push_back((id, b.lru_stamp));
                } else {
                    self.free_list.push(id);
                }
            }
        }
        // A warm block can enter the lazy queue on every release, even when
        // allocations come entirely from the free list. Keep one live stamp
        // per idle block and retain their leaf-first eviction order.
        if self.lru_queue.len() > self.blocks.len().saturating_mul(2) {
            self.lru_queue.retain(|&(id, stamp)| {
                let block = &self.blocks[id as usize];
                block.ref_count == 0 && block.lru_stamp == stamp
            });
        }
    }
}

/// Fast deterministic 128-bit SplitMix/FNV-style chained hash for prefix-block addressing.
/// Note: `BlockKey` also stores the exact 16 tokens + `parent_hash`, so lookups are 100% collision-free.
fn hash_block(parent_hash: u128, tokens: &[u32; KV_BLOCK_SIZE]) -> u128 {
    let mut h1: u64 = (parent_hash as u64) ^ 0x9e37_79b9_7f4a_7c15;
    let mut h2: u64 = ((parent_hash >> 64) as u64) ^ 0xbf58_476d_1ce4_e5b9;
    for &t in tokens {
        h1 ^= t as u64;
        h1 = h1.wrapping_mul(0x94d0_49bb_1331_11eb);
        h1 ^= h1 >> 31;

        h2 = h2.wrapping_add((t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        h2 = h2.rotate_left(27).wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    ((h2 as u128) << 64) | (h1 as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_hits_and_shares_blocks_zero_copy() {
        let mut mgr = PrefixKvManager::new(16);
        let prompt_a: Vec<u32> = (0..40).collect(); // 2 full blocks (32) + 8 tail

        // Cold miss
        let (matched, cached, h) = mgr.match_prefix(&prompt_a);
        assert!(matched.is_empty());
        assert_eq!(cached, 0);
        assert_eq!(h, 0);

        // Allocate 3 blocks (2 full + 1 partial tail) and register the 2 full blocks
        let alloc = mgr.allocate_blocks(3).unwrap();
        let h1 = mgr.register_full_block(alloc[0], 0, prompt_a[0..16].try_into().unwrap());
        let _h2 = mgr.register_full_block(alloc[1], h1, prompt_a[16..32].try_into().unwrap());

        // Concurrent request B sharing the first 32 tokens hits O(1) while A is STILL active!
        let mut prompt_b = prompt_a[0..32].to_vec();
        prompt_b.extend(1000..1005);
        let (matched_b, cached_b, _) = mgr.match_prefix(&prompt_b);
        assert_eq!(matched_b, vec![alloc[0], alloc[1]]);
        assert_eq!(cached_b, 32);
        assert_eq!(mgr.stats().active_referenced_blocks, 3); // alloc[0,1] ref=2, alloc[2] ref=1

        // Release A: alloc[2] (uncached tail) returns to free_list, alloc[0..1] stay active (ref=1 for B)
        mgr.release_blocks(&alloc);
        assert_eq!(mgr.stats().active_referenced_blocks, 2);
        assert_eq!(mgr.stats().free_blocks, 14);

        // Release B: alloc[0..1] move to cached_unreferenced!
        mgr.release_blocks(&matched_b);
        assert_eq!(mgr.stats().active_referenced_blocks, 0);
        assert_eq!(mgr.stats().cached_unreferenced_blocks, 2);

        // New request C with exact same 32 tokens gets 16 cached tokens (leaves >=1 token for logits!)
        let (matched_c, cached_c, _) = mgr.match_prefix(&prompt_a[0..32]);
        assert_eq!(cached_c, 16);
        assert_eq!(matched_c, vec![alloc[0]]);
        mgr.release_blocks(&matched_c);
    }

    #[test]
    fn repeated_prefix_reuse_bounds_eviction_metadata() {
        let mut manager = PrefixKvManager::new(4);
        let blocks = manager.allocate_blocks(2).unwrap();
        let tokens: Vec<u32> = (0..33).collect();
        let mut hash = 0;
        for (&block, chunk) in blocks.iter().zip(tokens.chunks_exact(16)) {
            hash = manager.register_full_block(block, hash, chunk.try_into().unwrap());
        }
        manager.release_blocks(&blocks);
        for _ in 0..100 {
            let (matched, _, _) = manager.match_prefix(&tokens);
            assert_eq!(matched, blocks);
            manager.release_blocks(&matched);
            assert!(manager.lru_queue.len() <= manager.total_blocks() * 2);
        }
        let reused = manager.allocate_blocks(3).unwrap();
        assert_eq!(reused[2], blocks[1]);
    }

    #[test]
    fn lru_eviction_reclaims_cached_blocks_under_pressure() {
        let mut mgr = PrefixKvManager::new(4);
        let b1 = mgr.allocate_blocks(4).unwrap();
        let mut h = 0u128;
        for (i, &bid) in b1.iter().enumerate() {
            let toks = [(i as u32) + 1; KV_BLOCK_SIZE];
            h = mgr.register_full_block(bid, h, toks);
        }
        mgr.release_blocks(&b1);
        assert_eq!(mgr.stats().free_blocks, 0);
        assert_eq!(mgr.stats().cached_unreferenced_blocks, 4);

        // Allocate 2 blocks -> evicts 2 LRU blocks (leaves first: b1[3], b1[2]!)
        let b2 = mgr.allocate_blocks(2).unwrap();
        assert_eq!(b2.len(), 2);
        assert_eq!(mgr.stats().active_referenced_blocks, 2);
        assert_eq!(mgr.stats().cached_unreferenced_blocks, 2);

        // Prefix of first 2 blocks (32+ tokens) still hits!
        let mut probe = Vec::new();
        probe.extend_from_slice(&[1u32; 16]);
        probe.extend_from_slice(&[2u32; 16]);
        probe.push(99);
        let (m, cached, _) = mgr.match_prefix(&probe);
        assert_eq!(cached, 32);
        assert_eq!(m, vec![b1[0], b1[1]]);
        mgr.release_blocks(&m);
        mgr.release_blocks(&b2);
    }
}
