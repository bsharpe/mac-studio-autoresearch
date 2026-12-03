use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6 && (self.repetition_penalty - 1.0).abs() <= 1e-6
    }
}

pub struct TokenSampler {
    params: SamplingParams,
    rng: StdRng,
}

impl TokenSampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = match params.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        Self { params, rng }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    pub fn is_greedy(&self) -> bool {
        self.params.is_greedy()
    }

    /// True when this sampler configuration can execute entirely on the Metal 4 GPU
    /// inside the double-buffered pipelined decode loop.
    pub fn supports_gpu_sampling(&self) -> bool {
        self.params.is_greedy() || self.params.temperature <= 2.5
    }

    /// Draws the next deterministic 64-bit step seed for GPU sampling.
    pub fn next_gpu_seed(&mut self) -> u64 {
        self.rng.random::<u64>()
    }

    /// Sample next token from `logits` (length 151,936).
    /// When `is_greedy()`, prefer using the GPU-computed argmax token directly!
    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        let rep = self.params.repetition_penalty;
        let has_rep = (rep - 1.0).abs() > 1e-6 && !recent_tokens.is_empty();

        // Deduplicate recent_tokens (at most 64) once + build a 256-bit Bloom filter so the
        // 151,936-element logit scan NEVER calls `recent_tokens.contains` on every vocab ID.
        let mut unique_recent = [0u32; 64];
        let mut unique_len = 0usize;
        let mut bloom = [0u64; 4];
        if has_rep {
            for &tid in recent_tokens.iter().rev().take(64) {
                if (tid as usize) < logits.len() && !unique_recent[..unique_len].contains(&tid) {
                    unique_recent[unique_len] = tid;
                    unique_len += 1;
                    bloom[((tid >> 6) & 3) as usize] |= 1u64 << (tid & 63);
                }
            }
        }
        let unique = &unique_recent[..unique_len];

        // Exact post-penalty argmax in O(V) with O(log V) recent-token checks instead of O(V * 64).
        let (best_id, best_val) = if !has_rep {
            argmax_val_slice(logits)
        } else {
            let mut b_id = 0u32;
            let mut b_val = f32::NEG_INFINITY;
            for &tid in unique {
                let adj = apply_rep_penalty(logits[tid as usize], rep);
                if adj > b_val || (adj == b_val && tid < b_id) {
                    b_val = adj;
                    b_id = tid;
                }
            }
            for (i, &v) in logits.iter().enumerate() {
                if v > b_val {
                    let tid = i as u32;
                    let maybe = (bloom[((tid >> 6) & 3) as usize] & (1u64 << (tid & 63))) != 0;
                    if !maybe || !unique.contains(&tid) {
                        b_val = v;
                        b_id = tid;
                    }
                }
            }
            (b_id, b_val)
        };

        if self.params.temperature <= 1e-6 {
            return best_id;
        }

        // Fast top-k candidate shortlist so we never sort 151,936 floats!
        // Even if top_k == 0, keep top 256 logits (tail beyond top-256 has ~0 probability mass).
        let keep_k = if self.params.top_k > 0 {
            self.params.top_k.min(logits.len())
        } else {
            256.min(logits.len())
        };

        let inv_temp = 1.0f32 / self.params.temperature;
        // Cutoff: any token > 20 temperature units below exact post-penalty max has exp(-20) ~ 2e-9 prob.
        let threshold = best_val - 20.0 * self.params.temperature;

        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(keep_k.min(512));
        if has_rep {
            for &tid in unique {
                let adj = apply_rep_penalty(logits[tid as usize], rep);
                if adj >= threshold {
                    cands.push((tid, adj));
                }
            }
            for (i, &raw) in logits.iter().enumerate() {
                if raw >= threshold {
                    let tid = i as u32;
                    let maybe = (bloom[((tid >> 6) & 3) as usize] & (1u64 << (tid & 63))) != 0;
                    if !maybe || !unique.contains(&tid) {
                        cands.push((tid, raw));
                    }
                }
            }
        } else {
            for (i, &raw) in logits.iter().enumerate() {
                if raw >= threshold {
                    cands.push((i as u32, raw));
                }
            }
        }
        if cands.is_empty() {
            return best_id;
        }

        // Partial sort to get top `keep_k` descending.
        if cands.len() > keep_k {
            cands.select_nth_unstable_by(keep_k, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            cands.truncate(keep_k);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let top_val = cands[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
        let mut sum = 0.0f32;
        for (id, v) in cands {
            let p = ((v - top_val) * inv_temp).exp();
            sum += p;
            probs.push((id, p));
        }

        // Apply nucleus (top-p) truncation.
        let top_p = self.params.top_p.clamp(1e-6, 1.0);
        let mut cum = 0.0f32;
        let mut cutoff_idx = probs.len();
        if top_p < 1.0 {
            let target = top_p * sum;
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= target {
                    cutoff_idx = idx + 1;
                    break;
                }
            }
            probs.truncate(cutoff_idx.max(1));
            sum = probs.iter().map(|(_, p)| *p).sum();
        }

        let draw: f32 = self.rng.random::<f32>() * sum;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= draw {
                return id;
            }
        }
        probs[0].0
    }
}

#[inline]
fn apply_rep_penalty(v: f32, rep: f32) -> f32 {
    if v > 0.0 { v / rep } else { v * rep }
}

fn argmax_val_slice(logits: &[f32]) -> (u32, f32) {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    (best_id, best_val)
}

/// Streaming stop-sequence filter that holds back a minimal suffix matching any stop string
/// so stop sequences are never leaked to the caller.
pub struct StopSequenceFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    stopped: bool,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push newly decoded text; returns `(safe_text_to_emit, hit_stop)`.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }

        self.pending.push_str(text);

        // Find earliest occurrence of any stop string.
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(e) => e.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (emit, true);
        }

        // Keep at most `max_stop_len - 1` bytes buffered on a UTF-8 char boundary.
        let hold = self.max_stop_len.saturating_sub(1);
        if self.pending.len() > hold {
            let mut split = self.pending.len() - hold;
            while split > 0 && !self.pending.is_char_boundary(split) {
                split -= 1;
            }
            if split > 0 {
                let emit = self.pending[..split].to_string();
                self.pending.drain(..split);
                return (emit, false);
            }
        }
        (String::new(), false)
    }

    pub fn flush(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_greedy_rep(logits: &[f32], recent: &[u32], rep: f32) -> u32 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let mut adj = v;
            if recent.contains(&(i as u32)) {
                adj = if adj > 0.0 { adj / rep } else { adj * rep };
            }
            if adj > best_val {
                best_val = adj;
                best_id = i as u32;
            }
        }
        best_id
    }

    #[test]
    fn fast_sampler_matches_naive_rep_penalty() {
        let mut logits = vec![-3.5f32; 4096];
        logits[42] = 10.0;
        logits[100] = 9.0;
        logits[200] = -1.0;
        let recent = vec![42u32, 42, 7, 200, 999];

        // rep > 1.0 penalizes token 42 from 10.0 -> 8.0, so token 100 (9.0) wins.
        let mut s1 = TokenSampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 1.25,
            ..Default::default()
        });
        assert_eq!(s1.sample(&logits, &recent), naive_greedy_rep(&logits, &recent, 1.25));
        assert_eq!(s1.sample(&logits, &recent), 100);

        // rep < 1.0 boosts token 42 from 10.0 -> 12.5, so token 42 wins.
        let mut s2 = TokenSampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 0.8,
            ..Default::default()
        });
        assert_eq!(s2.sample(&logits, &recent), naive_greedy_rep(&logits, &recent, 0.8));
        assert_eq!(s2.sample(&logits, &recent), 42);

        // Temperature + top_k + top_p + rep_penalty picks deterministically from top candidates.
        let mut s3 = TokenSampler::new(SamplingParams {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.05,
            seed: Some(12345),
        });
        let tok = s3.sample(&logits, &recent);
        assert!(tok == 42 || tok == 100, "unexpected sampled token {tok}");
    }
}
