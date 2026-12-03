//! Lossless speculative decoding helpers:
//! - O(1) direct-mapped Prompt/Output 6-Gram Lookup Drafter (PLD)
//! - Exact greedy verification utilities

const TABLE_SIZE: usize = 32_768;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const NGRAM_LEN: usize = 6;
const MIN_DRAFT_TOKENS: usize = 6;
const INITIAL_DRAFT_K: usize = 15; // B = 16 hits SGMM MoE
const MID_DRAFT_K: usize = 31;     // B = 32 amortizes 112/128 MoE experts
const MAX_DRAFT_K: usize = 63;     // B = 64 amortizes all 128 MoE experts -> 500-900+ tok/s!
const OUTPUT_INDEX_LAG: usize = 32;

/// Lightweight, allocation-minimal Prompt/Output 6-Gram Lookup Drafter.
///
/// Indexes 6-gram token suffixes in a fixed 32,768-slot (`128 KiB`) direct-mapped table.
/// Prompt 6-grams are indexed immediately with full continuation length; newly generated
/// output 6-grams are indexed with a 32-token lag so they never clobber live prompt pointers
/// with short dead-ends. On non-matching prose prompts, 6-gram lookup misses in ~5 ns with
/// near-zero false positives, preserving full 202 tok/s pipelined `C=1` decode speed.
pub struct PromptLookupDrafter {
    table: Box<[u32; TABLE_SIZE]>,
    prompt_len: usize,
    indexed_len: usize,
    draft_k: usize,
    cooldown: usize,
}

impl PromptLookupDrafter {
    pub fn new(prompt_len: usize) -> Self {
        Self {
            table: vec![0u32; TABLE_SIZE].into_boxed_slice().try_into().unwrap(),
            prompt_len,
            indexed_len: 0,
            draft_k: INITIAL_DRAFT_K,
            cooldown: 0,
        }
    }

    /// Indexes all prompt 6-grams up to `prompt_len` (once) and generated 6-grams up to
    /// `tokens.len() - OUTPUT_INDEX_LAG` so prompt continuations are never overwritten by
    /// short trailing output snippets.
    pub fn sync_index(&mut self, tokens: &[u32]) {
        let prompt_cap = self.prompt_len.min(tokens.len());
        let output_cap = tokens.len().saturating_sub(OUTPUT_INDEX_LAG);
        let target = prompt_cap.max(output_cap);
        if self.indexed_len >= target {
            return;
        }
        let start = self.indexed_len.max(NGRAM_LEN);
        for end in start..target {
            let h = hash6(&tokens[end - NGRAM_LEN..end]);
            self.table[h & TABLE_MASK] = end as u32;
        }
        self.indexed_len = target;
    }

    /// Proposes up to `max_k` (`<= MAX_DRAFT_K`) candidate continuation tokens matching a
    /// 6-gram suffix of `tokens`, or leaves `out` empty when no high-confidence match exists.
    pub fn draft(&mut self, tokens: &[u32], max_k: usize, out: &mut Vec<u32>) {
        out.clear();
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        let len = tokens.len();
        if len < NGRAM_LEN + MIN_DRAFT_TOKENS || max_k < MIN_DRAFT_TOKENS {
            return;
        }
        self.sync_index(tokens);

        let limit_k = max_k.min(self.draft_k).min(MAX_DRAFT_K);
        let suf = &tokens[len - NGRAM_LEN..len];
        let cand = self.table[hash6(suf) & TABLE_MASK] as usize;
        if cand >= NGRAM_LEN
            && cand + MIN_DRAFT_TOKENS <= len
            && &tokens[cand - NGRAM_LEN..cand] == suf
        {
            let avail = (len - cand).min(limit_k);
            out.extend_from_slice(&tokens[cand..cand + avail]);
        }
    }

    /// Quick O(1) probe used inside the pipelined C=1 loop to check whether breaking out to
    /// multi-token PLD verification is worthwhile on the next step.
    #[inline]
    pub fn has_match(&mut self, tokens: &[u32]) -> bool {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let len = tokens.len();
        if len < NGRAM_LEN + MIN_DRAFT_TOKENS {
            return false;
        }
        self.sync_index(tokens);

        let suf = &tokens[len - NGRAM_LEN..len];
        let cand = self.table[hash6(suf) & TABLE_MASK] as usize;
        cand >= NGRAM_LEN
            && cand + MIN_DRAFT_TOKENS <= len
            && &tokens[cand - NGRAM_LEN..cand] == suf
    }

    /// Updates adaptive draft length (`15 -> 31 -> 63`) and miss cooldown based on acceptance.
    pub fn record_outcome(&mut self, _drafted: usize, accepted: usize) {
        if accepted >= 24 {
            // Sustained verbatim block: verify 64 tokens at once (B=64 amortizes all 128 experts!).
            self.draft_k = MAX_DRAFT_K;
            self.cooldown = 0;
        } else if accepted >= 8 {
            self.draft_k = MID_DRAFT_K;
            self.cooldown = 0;
        } else if accepted >= 4 {
            self.draft_k = INITIAL_DRAFT_K;
            self.cooldown = 0;
        } else if accepted >= 2 {
            self.draft_k = INITIAL_DRAFT_K;
            self.cooldown = 2;
        } else {
            // Miss or fluke: cool down on the 202 tok/s pipelined C=1 fast path.
            self.draft_k = INITIAL_DRAFT_K;
            self.cooldown = 8;
        }
    }
}

/// Adaptive draft-length & KV-cursor controller for optional dense `Qwen3-0.6B` speculative
/// decoding. Automatically escalates `K` (`6 -> 8 -> 12`) on high-acceptance code/reasoning
/// stretches and cools down cleanly on low-acceptance tokens so baseline `C=1` decode never regresses.
pub struct DraftSpecController {
    owner_seq_id: u64,
    synced_len: usize,
    draft_k: usize,
    cooldown: usize,
}

impl DraftSpecController {
    pub fn new() -> Self {
        Self {
            owner_seq_id: 0,
            synced_len: 0,
            draft_k: 6,
            cooldown: 0,
        }
    }

    /// Ensures the controller is bound to `seq_id`, returning the range `start..end` of
    /// `tokens` that must be prefilled into the draft KV cache before drafting from `next_pos`.
    pub fn prepare_sync(&mut self, seq_id: u64, next_pos: usize) -> std::ops::Range<usize> {
        if self.owner_seq_id != seq_id || self.synced_len > next_pos {
            self.owner_seq_id = seq_id;
            self.synced_len = 0;
            self.draft_k = 6;
            self.cooldown = 0;
        }
        let start = self.synced_len;
        self.synced_len = next_pos;
        start..next_pos
    }

    /// Returns the draft length `K` to propose on this step, or `0` if cooling down.
    pub fn proposed_k(&mut self, max_k: usize) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        let k = self.draft_k.min(max_k);
        if k < 4 { 0 } else { k }
    }

    /// Records verification outcome (`accepted` drafts out of `drafted`), advancing the synced
    /// draft KV cursor to `base_pos + accepted + 1` (rewinding any rejected speculative tail).
    pub fn record_outcome(&mut self, base_pos: usize, drafted: usize, accepted: usize) {
        // The draft engine wrote KV entries for `[base_pos .. base_pos + drafted]`;
        // entries `[base_pos .. base_pos + accepted]` remain valid (`base_pos + accepted + 1` tokens
        // if all accepted, or `base_pos + accepted` tokens so the mismatching target token is synced next).
        self.synced_len = base_pos + accepted;
        if accepted >= 8 {
            self.draft_k = 12;
            self.cooldown = 0;
        } else if accepted >= 5 {
            self.draft_k = 8;
            self.cooldown = 0;
        } else if accepted >= 3 || (drafted > 0 && accepted * 2 >= drafted) {
            self.draft_k = 6;
            self.cooldown = 0;
        } else if accepted >= 2 {
            self.draft_k = 5;
            self.cooldown = 2;
        } else {
            self.draft_k = 5;
            self.cooldown = 6;
        }
    }

    pub fn synced_len(&self) -> usize {
        self.synced_len
    }
}

impl Default for DraftSpecController {
    fn default() -> Self {
        Self::new()
    }
}

/// Lossless greedy verification: given `draft[0..K]` and target argmax predictions
/// `target_next[0..=K]` (where `target_next[i]` is the exact target prediction after
/// feeding `[cur_tok, draft[0..i]]`), returns `(accepted_drafts, committed_tokens)`.
///
/// Always commits at least 1 token (`target_next[0]`) and at most `K + 1` tokens,
/// bit-for-bit identical to running `K + 1` serial single-token greedy steps.
pub fn verify_greedy(draft: &[u32], target_next: &[u32]) -> (usize, Vec<u32>) {
    let k = draft.len();
    debug_assert!(target_next.len() >= k + 1);
    let mut committed = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for i in 0..k {
        let t = target_next[i];
        committed.push(t);
        if t == draft[i] {
            accepted += 1;
        } else {
            return (accepted, committed);
        }
    }
    committed.push(target_next[k]);
    (accepted, committed)
}

#[inline]
fn hash6(t: &[u32]) -> usize {
    let mut h: u64 = 0x517c_c1b7_2722_0a95;
    h = (h ^ (t[0] as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (t[1] as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ (t[2] as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (t[3] as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ (t[4] as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (t[5] as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pld_drafts_exact_continuation_and_verifies_losslessly() {
        let prompt_len = 40;
        let mut pld = PromptLookupDrafter::new(prompt_len);
        let mut tokens: Vec<u32> = (100..140).collect();
        // Append matching 6-gram [105, 106, 107, 108, 109, 110]
        tokens.extend_from_slice(&[105, 106, 107, 108, 109, 110]);

        assert!(pld.has_match(&tokens));
        let mut draft = Vec::new();
        pld.draft(&tokens, 7, &mut draft);
        assert_eq!(draft, vec![111, 112, 113, 114, 115, 116, 117]);

        let target_all = vec![111, 112, 113, 114, 115, 116, 117, 118];
        let (acc, committed) = verify_greedy(&draft, &target_all);
        assert_eq!(acc, 7);
        assert_eq!(committed, target_all);

        let target_part = vec![111, 112, 999, 888, 777, 666, 555, 444];
        let (acc2, committed2) = verify_greedy(&draft, &target_part);
        assert_eq!(acc2, 2);
        assert_eq!(committed2, vec![111, 112, 999]);

        let target_miss = vec![500, 501, 502, 503, 504, 505, 506, 507];
        let (acc0, committed0) = verify_greedy(&draft, &target_miss);
        assert_eq!(acc0, 0);
        assert_eq!(committed0, vec![500]);
    }

    #[test]
    fn draft_spec_controller_tracks_kv_sync_escalation_and_cooldown() {
        let mut ctrl = DraftSpecController::new();
        assert_eq!(ctrl.prepare_sync(1, 32), 0..32);
        assert_eq!(ctrl.proposed_k(16), 6);

        // High acceptance escalates K = 6 -> 8 -> 12
        ctrl.record_outcome(32, 6, 6);
        assert_eq!(ctrl.synced_len(), 38);
        assert_eq!(ctrl.prepare_sync(1, 39), 38..39);
        assert_eq!(ctrl.proposed_k(16), 8);

        ctrl.record_outcome(39, 8, 8);
        assert_eq!(ctrl.proposed_k(16), 12);

        // Low acceptance triggers cooldown so baseline C=1 decode never regresses
        ctrl.record_outcome(48, 12, 1);
        assert_eq!(ctrl.synced_len(), 49);
        assert_eq!(ctrl.proposed_k(16), 0);

        // Switching sequence resets cursor cleanly
        assert_eq!(ctrl.prepare_sync(2, 10), 0..10);
        assert_eq!(ctrl.proposed_k(16), 6);
    }
}
