use crate::{
    MAX_CONTEXT_SUPPORTED, MIN_CONTEXT_FLOOR, MappedShard, ModelError, PEAK_UNIFIED_BW_GBPS,
    QuantizationConfig, SafetensorsIndex, TensorMeta, parse_safetensors_header,
    resolve_model_symlink,
};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_MAX_CONTEXT_SUPPORTED: usize = 1_048_576;
pub const QWEN4_NUM_LINEAR_LAYERS: usize = 30;
pub const QWEN4_NUM_FULL_LAYERS: usize = 10;
pub const QWEN4_HIDDEN_SIZE: usize = 2048;
pub const QWEN4_HC_COUNT: usize = 4;
pub const QWEN4_HC_DIM: usize = QWEN4_HIDDEN_SIZE * QWEN4_HC_COUNT; // 8192
pub const QWEN4_HC_LOWRANK: usize = 256;
pub const QWEN4_FULL_Q_HEADS: usize = 16;
pub const QWEN4_FULL_KV_HEADS: usize = 2;
pub const QWEN4_FULL_HEAD_DIM: usize = 256;
pub const QWEN4_LINEAR_K_HEADS: usize = 16;
pub const QWEN4_LINEAR_K_HEAD_DIM: usize = 128;
pub const QWEN4_LINEAR_V_HEADS: usize = 32;
pub const QWEN4_LINEAR_V_HEAD_DIM: usize = 128;
pub const QWEN4_LINEAR_CONV_KERNEL: usize = 4;
pub const QWEN4_NUM_EXPERTS: usize = 256;
pub const QWEN4_TOP_K: usize = 8;
pub const QWEN4_MOE_INTERMEDIATE_SIZE: usize = 512;
pub const QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE: usize = 512;
pub const QWEN4_INDEXER_N_HEADS: usize = 4;
pub const QWEN4_INDEXER_KV_HEADS: usize = 1;
pub const QWEN4_INDEXER_HEAD_DIM: usize = 128;
pub const QWEN4_INDEXER_COMPRESS_RATIO: usize = 4;
pub const QWEN4_INDEXER_BUDGET: usize = 2048;
pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_PLE_EMBED_DIM: usize = 2048;
pub const QWEN4_PLE_CONV_KERNEL: usize = 4;
pub const QWEN4_PLE_CONV_DILATION: usize = 3;
pub const QWEN4_PLE_NGRAM_TABLES: usize = 16;
pub const QWEN4_PLE_HEAD_DIM: usize = QWEN4_PLE_EMBED_DIM / QWEN4_PLE_NGRAM_TABLES; // 128
/// Default PLE n-gram EOS reset token ID (`<|endoftext|>`, from `text_config.eos_token_id`).
pub const QWEN4_PLE_EOS_TOKEN_ID: u32 = 248_044;
/// Default splitmix64 seed for `_build_layer_multipliers` in `qwen4_exp`.
pub const QWEN4_PLE_DEFAULT_SEED: u64 = 1234;
/// Verified exact int64 multipliers for `seed=1234`, `ple_layer_index=0`, `vocab_size=248320`, `ngram_size=3`.
pub const QWEN4_PLE_MULTIPLIERS_SEED_1234: [u64; 3] = [
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
];
/// Exact 16 prime row counts for `model.layers.1.ple.ple_embedding.ngram_embedding.{0..15}`.
pub const QWEN4_PLE_NGRAM_PRIMES: [usize; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
    10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
    10_000_303, 10_000_339,
];
/// Strict 16-bit unquantized FP16/BF16 KV bytes per token:
/// 10 full-attention layers * 2 KV heads * 256 head_dim * 2 (K+V) * 2 bytes = 20,480 B (20 KiB/tok).
pub const QWEN4_KV_BYTES_PER_TOKEN_FP16: usize =
    QWEN4_NUM_FULL_LAYERS * QWEN4_FULL_KV_HEADS * QWEN4_FULL_HEAD_DIM * 2 * 2;
/// BF16 QSA indexer cache bytes per token across 10 full layers (1 raw key + 1/4 pooled block key = 1.25 * 128 * 2 B * 10 = 3,200 B/tok).
pub const QWEN4_INDEXER_CACHE_BYTES_PER_TOKEN_BF16: usize =
    (QWEN4_NUM_FULL_LAYERS * QWEN4_INDEXER_KV_HEADS * QWEN4_INDEXER_HEAD_DIM * (QWEN4_INDEXER_COMPRESS_RATIO + 1) * 2)
        / QWEN4_INDEXER_COMPRESS_RATIO;
/// 30 linear layers * 32 value heads * 128 * 128 * 4 bytes (FP32 DeltaNet SSM state) = 62,914,560 B (60 MiB).
pub const QWEN4_DELTANET_SSM_BYTES_PER_SEQ: u64 =
    (QWEN4_NUM_LINEAR_LAYERS * QWEN4_LINEAR_V_HEADS * QWEN4_LINEAR_K_HEAD_DIM * QWEN4_LINEAR_V_HEAD_DIM * 4) as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen4LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen4RopeParameters {
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_partial_rotary_factor() -> f64 {
    0.25
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}

fn default_rope_type() -> String {
    "default".to_string()
}

fn default_mamba_ssm_dtype() -> String {
    "float32".to_string()
}

fn default_output_gate_type() -> String {
    "sigmoid".to_string()
}

fn default_hc_count() -> usize {
    4
}

fn default_hc_lowrank() -> usize {
    256
}

fn default_ngram_vocab_base() -> usize {
    10_000_000
}

fn default_ngram_size() -> usize {
    3
}

fn default_heads_per_ngram() -> usize {
    8
}

fn default_ple_conv_kernel_size() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum EosTokenIdField {
    Single(u32),
    Many(Vec<u32>),
}

impl EosTokenIdField {
    fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Many(ids) => ids,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen4QuantizationConfig {
    pub group_size: usize,
    pub bits: usize,
    #[serde(default)]
    pub mode: Option<String>,
}

impl From<Qwen4QuantizationConfig> for QuantizationConfig {
    fn from(q: Qwen4QuantizationConfig) -> Self {
        Self {
            group_size: q.group_size,
            bits: q.bits,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen4TextConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub layer_types: Vec<Qwen4LayerType>,
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    #[serde(default = "default_mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,
    #[serde(default = "default_output_gate_type")]
    pub output_gate_type: String,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_parameters: Option<Qwen4RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIdField>,
    pub ple_embed_dim: usize,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl Qwen4TextConfig {
    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or_else(default_rope_theta)
    }

    pub fn effective_partial_rotary_factor(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.partial_rotary_factor)
            .unwrap_or(self.partial_rotary_factor)
    }

    pub fn hc_dim(&self) -> usize {
        self.hidden_size * self.hc_count
    }

    pub fn num_ngram_tables(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn ple_head_dim(&self) -> usize {
        let tables = self.num_ngram_tables();
        if tables == 0 {
            0
        } else {
            self.ple_embed_dim / tables
        }
    }

    pub fn linear_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::LinearAttention)
            .count()
    }

    pub fn full_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::FullAttention)
            .count()
    }

    /// Returns 0-based layer indices for PLE blocks (`ple_layer_ids` in config are 1-based).
    pub fn ple_zero_based_layer_indices(&self) -> Vec<usize> {
        self.ple_layer_ids
            .iter()
            .filter_map(|&id| id.checked_sub(1))
            .collect()
    }

    /// Returns the EOS token ID used for PLE n-gram history reset (`text_config.eos_token_id`,
    /// `248044` = `<|endoftext|>` on Qwen4-35B-A3B).
    pub fn ple_eos_token_id(&self) -> u32 {
        match &self.eos_token_id {
            Some(EosTokenIdField::Single(id)) => *id,
            Some(EosTokenIdField::Many(ids)) => ids.first().copied().unwrap_or(QWEN4_PLE_EOS_TOKEN_ID),
            None => QWEN4_PLE_EOS_TOKEN_ID,
        }
    }
}

/// Per-sequence 2-token history state for PLE n-gram hashing (`[t_{-2}, t_{-1}]`).
/// Initialized to `[eos_token_id, eos_token_id]` (`[248044, 248044]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4PleTokenHistory {
    pub eos_token_id: u32,
    pub prev_tokens: [u32; 2],
}

impl Qwen4PleTokenHistory {
    pub fn new(eos_token_id: u32) -> Self {
        Self {
            eos_token_id,
            prev_tokens: [eos_token_id, eos_token_id],
        }
    }

    pub fn reset(&mut self) {
        self.prev_tokens = [self.eos_token_id, self.eos_token_id];
    }

    /// Returns `[t0, t1, t2]` for `token_id` and advances `prev_tokens` in-place, matching
    /// `mlx_lm/models/qwen4_exp/layers.py:551-555` EOS reset semantics:
    /// `t0 = token_id`, `t1 = prev[1]`, `t2 = if t1 == eos { eos } else { prev[0] }`.
    #[inline]
    pub fn advance(&mut self, token_id: u32) -> [u32; 3] {
        let t0 = token_id;
        let t1 = self.prev_tokens[1];
        let t2 = if t1 == self.eos_token_id {
            self.eos_token_id
        } else {
            self.prev_tokens[0]
        };
        self.prev_tokens = [t1, t0];
        [t0, t1, t2]
    }
}

/// Computes the 16 `(table_idx -> row_idx)` lookups for a single token's `[t0, t1, t2]` n-gram
/// using the verified Qwen4 multipliers (`seed=1234`, `ple_layer_index=0`):
/// - heads `0..8`: `((t0 * m0) ^ (t1 * m1)) % prime[h]`
/// - heads `8..16`: `((t0 * m0) ^ (t1 * m1) ^ (t2 * m2)) % prime[h]`
#[inline]
pub fn qwen4_ple_ngram_rows(
    ngram_tokens: [u32; 3],
    primes: &[usize; QWEN4_PLE_NGRAM_TABLES],
    multipliers: [u64; 3],
) -> [usize; QWEN4_PLE_NGRAM_TABLES] {
    let t0 = ngram_tokens[0] as u64;
    let t1 = ngram_tokens[1] as u64;
    let t2 = ngram_tokens[2] as u64;
    let h_bi = (t0.wrapping_mul(multipliers[0])) ^ (t1.wrapping_mul(multipliers[1]));
    let h_tri = h_bi ^ (t2.wrapping_mul(multipliers[2]));
    let mut rows = [0usize; QWEN4_PLE_NGRAM_TABLES];
    for h in 0..8 {
        rows[h] = (h_bi % (primes[h] as u64)) as usize;
    }
    for h in 8..16 {
        rows[h] = (h_tri % (primes[h] as u64)) as usize;
    }
    rows
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen4MoeConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub language_model_only: bool,
    pub eos_token_ids: Vec<u32>,
    pub quantization: Qwen4QuantizationConfig,
    pub text_config: Qwen4TextConfig,
}

#[derive(Debug, Deserialize)]
struct RawQwen4ConfigEnvelope {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: String,
    #[serde(default)]
    language_model_only: Option<bool>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIdField>,
    #[serde(default)]
    quantization: Option<Qwen4QuantizationConfig>,
    #[serde(default)]
    quantization_config: Option<Qwen4QuantizationConfig>,
    #[serde(default)]
    text_config: Option<Qwen4TextConfig>,
}

impl Qwen4MoeConfig {
    /// Parses either a VLM-nested Qwen4 `config.json` (with `text_config`) or a flattened
    /// text-only Qwen4 `config.json`.
    pub fn from_json_str(raw: &str, path_hint: &Path) -> Result<Self, ModelError> {
        let env: RawQwen4ConfigEnvelope =
            serde_json::from_str(raw).map_err(|source| ModelError::Json {
                path: path_hint.to_path_buf(),
                source,
            })?;

        let quantization = env
            .quantization
            .or(env.quantization_config)
            .ok_or_else(|| {
                ModelError::ContractViolation(
                    "Qwen4 config.json missing required 'quantization' / 'quantization_config'"
                        .into(),
                )
            })?;

        let (text_config, inferred_lm_only) = match env.text_config {
            Some(tc) => (tc, false),
            None => {
                let tc: Qwen4TextConfig =
                    serde_json::from_str(raw).map_err(|source| ModelError::Json {
                        path: path_hint.to_path_buf(),
                        source,
                    })?;
                (tc, true)
            }
        };

        let mut eos_token_ids = Vec::new();
        if let Some(top_eos) = env.eos_token_id {
            for id in top_eos.into_vec() {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
        if let Some(ref tc_eos) = text_config.eos_token_id {
            for id in tc_eos.clone().into_vec() {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        let cfg = Self {
            architectures: env.architectures,
            model_type: env.model_type,
            language_model_only: env.language_model_only.unwrap_or(inferred_lm_only),
            eos_token_ids,
            quantization,
            text_config,
        };
        validate_qwen4_contract(&cfg)?;
        Ok(cfg)
    }
}

pub fn validate_qwen4_contract(cfg: &Qwen4MoeConfig) -> Result<(), ModelError> {
    if cfg.model_type != "qwen4_moe" && cfg.model_type != "qwen4_moe_text" {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 model_type 'qwen4_moe' or 'qwen4_moe_text', got '{}'",
            cfg.model_type
        )));
    }
    if let Some(ref inner_mt) = cfg.text_config.model_type
        && inner_mt != "qwen4_moe_text"
        && inner_mt != "qwen4_moe"
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 text_config.model_type 'qwen4_moe_text', got '{inner_mt}'"
        )));
    }
    if cfg.quantization.bits != 4 || cfg.quantization.group_size != 64 {
        return Err(ModelError::ContractViolation(format!(
            "expected MLX 4-bit group_size=64, got bits={} group_size={}",
            cfg.quantization.bits, cfg.quantization.group_size
        )));
    }
    if let Some(ref mode) = cfg.quantization.mode
        && mode != "affine"
    {
        return Err(ModelError::ContractViolation(format!(
            "expected affine quantization mode, got '{mode}'"
        )));
    }

    let tc = &cfg.text_config;
    if tc.max_position_embeddings < MIN_CONTEXT_FLOOR {
        return Err(ModelError::ContractViolation(format!(
            "Qwen4 max_position_embeddings={} is below floor {}",
            tc.max_position_embeddings, MIN_CONTEXT_FLOOR
        )));
    }
    if tc.num_hidden_layers != QWEN4_NUM_LAYERS {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 num_hidden_layers={QWEN4_NUM_LAYERS}, got {}",
            tc.num_hidden_layers
        )));
    }
    if tc.layer_types.len() != tc.num_hidden_layers {
        return Err(ModelError::ContractViolation(format!(
            "Qwen4 layer_types.len()={} does not match num_hidden_layers={}",
            tc.layer_types.len(),
            tc.num_hidden_layers
        )));
    }
    if tc.linear_layer_count() != QWEN4_NUM_LINEAR_LAYERS
        || tc.full_layer_count() != QWEN4_NUM_FULL_LAYERS
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 30 linear + 10 full layers, got {} linear + {} full",
            tc.linear_layer_count(),
            tc.full_layer_count()
        )));
    }
    if tc.hidden_size != QWEN4_HIDDEN_SIZE
        || tc.hc_count != QWEN4_HC_COUNT
        || tc.hc_lowrank != QWEN4_HC_LOWRANK
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 hidden_size={QWEN4_HIDDEN_SIZE}, hc_count={QWEN4_HC_COUNT}, hc_lowrank={QWEN4_HC_LOWRANK}, got H={}, hc_count={}, hc_lowrank={}",
            tc.hidden_size, tc.hc_count, tc.hc_lowrank
        )));
    }
    if tc.num_attention_heads != QWEN4_FULL_Q_HEADS
        || tc.num_key_value_heads != QWEN4_FULL_KV_HEADS
        || tc.head_dim != QWEN4_FULL_HEAD_DIM
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 full attn Q={QWEN4_FULL_Q_HEADS}, KV={QWEN4_FULL_KV_HEADS}, D={QWEN4_FULL_HEAD_DIM}, got Q={}, KV={}, D={}",
            tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        )));
    }
    if tc.linear_num_key_heads != QWEN4_LINEAR_K_HEADS
        || tc.linear_key_head_dim != QWEN4_LINEAR_K_HEAD_DIM
        || tc.linear_num_value_heads != QWEN4_LINEAR_V_HEADS
        || tc.linear_value_head_dim != QWEN4_LINEAR_V_HEAD_DIM
        || tc.linear_conv_kernel_dim != QWEN4_LINEAR_CONV_KERNEL
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 DeltaNet K=16x128, V=32x128, conv=4; got K={}x{}, V={}x{}, conv={}",
            tc.linear_num_key_heads,
            tc.linear_key_head_dim,
            tc.linear_num_value_heads,
            tc.linear_value_head_dim,
            tc.linear_conv_kernel_dim
        )));
    }
    if tc.num_experts != QWEN4_NUM_EXPERTS
        || tc.num_experts_per_tok != QWEN4_TOP_K
        || tc.moe_intermediate_size != QWEN4_MOE_INTERMEDIATE_SIZE
        || tc.shared_expert_intermediate_size != QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 MoE E=256 top_k=8 inter=512 shared=512; got E={} top_k={} inter={} shared={}",
            tc.num_experts,
            tc.num_experts_per_tok,
            tc.moe_intermediate_size,
            tc.shared_expert_intermediate_size
        )));
    }
    if tc.indexer_n_heads != QWEN4_INDEXER_N_HEADS
        || tc.indexer_kv_heads != QWEN4_INDEXER_KV_HEADS
        || tc.indexer_head_dim != QWEN4_INDEXER_HEAD_DIM
        || tc.indexer_compress_ratio != QWEN4_INDEXER_COMPRESS_RATIO
        || tc.indexer_budget != QWEN4_INDEXER_BUDGET
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 indexer heads=4 kv=1 dim=128 ratio=4 budget=2048; got heads={} kv={} dim={} ratio={} budget={}",
            tc.indexer_n_heads,
            tc.indexer_kv_heads,
            tc.indexer_head_dim,
            tc.indexer_compress_ratio,
            tc.indexer_budget
        )));
    }
    if tc.vocab_size != QWEN4_VOCAB_SIZE {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 vocab_size={QWEN4_VOCAB_SIZE}, got {}",
            tc.vocab_size
        )));
    }
    if tc.tie_word_embeddings {
        return Err(ModelError::ContractViolation(
            "expected Qwen4 tie_word_embeddings=false".into(),
        ));
    }
    if tc.mamba_ssm_dtype != "float32" {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 mamba_ssm_dtype='float32', got '{}'",
            tc.mamba_ssm_dtype
        )));
    }
    if tc.output_gate_type != "sigmoid" {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 output_gate_type='sigmoid', got '{}'",
            tc.output_gate_type
        )));
    }
    if (tc.effective_partial_rotary_factor() - 0.25).abs() > 1e-6 {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 partial_rotary_factor=0.25, got {}",
            tc.effective_partial_rotary_factor()
        )));
    }
    if tc.ple_embed_dim != QWEN4_PLE_EMBED_DIM
        || tc.ple_conv_kernel_size != QWEN4_PLE_CONV_KERNEL
        || tc.num_ngram_tables() != QWEN4_PLE_NGRAM_TABLES
        || tc.ple_head_dim() != QWEN4_PLE_HEAD_DIM
    {
        return Err(ModelError::ContractViolation(format!(
            "expected Qwen4 PLE embed_dim=2048 conv=4 tables=16 head_dim=128; got embed_dim={} conv={} tables={} head_dim={}",
            tc.ple_embed_dim,
            tc.ple_conv_kernel_size,
            tc.num_ngram_tables(),
            tc.ple_head_dim()
        )));
    }
    if tc.ple_layer_ids.is_empty()
        || tc
            .ple_layer_ids
            .iter()
            .any(|&id| id == 0 || id > tc.num_hidden_layers)
    {
        return Err(ModelError::ContractViolation(format!(
            "invalid Qwen4 ple_layer_ids={:?} (expected 1-based layer IDs in 1..={})",
            tc.ple_layer_ids, tc.num_hidden_layers
        )));
    }
    Ok(())
}

/// Returns true if a tensor belongs to the vision tower (ignored in text-only inference).
pub fn is_qwen4_vision_tensor(name: &str) -> bool {
    name.starts_with("model.vision_tower.") || name.starts_with("vision_tower.")
}

/// Returns true if a tensor is one of the 16 PLE n-gram embedding tables kept OUTSIDE `WeightArena`.
pub fn is_qwen4_ple_ngram_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.")
}

/// Returns true if a tensor belongs in the wired GPU `WeightArena` (active text weights only).
pub fn is_qwen4_active_gpu_tensor(name: &str) -> bool {
    !is_qwen4_vision_tensor(name) && !is_qwen4_ple_ngram_tensor(name)
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4PleNgramTableMeta {
    pub head_idx: usize,
    pub layer_idx: usize,
    pub prime_rows: usize,
    pub weight_shard_idx: usize,
    pub weight_byte_offset: usize,
    pub weight_byte_len: usize,
    pub scales_shard_idx: usize,
    pub scales_byte_offset: usize,
    pub scales_byte_len: usize,
    pub biases_shard_idx: usize,
    pub biases_byte_offset: usize,
    pub biases_byte_len: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4SchemaSummary {
    pub active_text_tensor_count: usize,
    pub active_text_weight_bytes: u64,
    pub ple_ngram_tensor_count: usize,
    pub ple_ngram_bytes: u64,
    pub ignored_vision_tensor_count: usize,
    pub ignored_vision_bytes: u64,
    pub ple_ngram_primes: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4MemoryBudget {
    pub total_shard_bytes: u64,
    pub total_shard_gib: f64,
    pub text_weight_bytes: u64,
    pub text_weight_gib: f64,
    /// Wired GPU `WeightArena` size (active text weights, excluding vision + 16 PLE n-gram tables).
    pub active_weight_bytes: u64,
    pub active_weight_gib: f64,
    /// Direct `mmap` CPU-gather PLE n-gram tables kept OUTSIDE `WeightArena`.
    pub ple_ngram_bytes: u64,
    pub ple_ngram_gib: f64,
    pub ignored_vision_bytes: u64,
    pub ignored_vision_gib: f64,
    /// Strict 16-bit FP16/BF16 KV cache bytes per token (`20,480` = `20 KiB/tok`).
    pub kv_bytes_per_token_fp16: usize,
    pub kv_128k_gib: f64,
    pub kv_256k_gib: f64,
    /// Indexer cache bytes per token (BF16 raw key + 1/4 pooled block key) across 10 full layers (`3,200 B/tok`).
    pub indexer_cache_bytes_per_token_bf16: usize,
    pub indexer_cache_128k_gib: f64,
    /// Per-sequence recurrent state (30x DeltaNet FP32 SSM + 30x conv1d + 1x PLE conv1d).
    pub recurrent_state_bytes_per_seq: u64,
    pub recurrent_state_mib_per_seq: f64,
    /// Total wired GPU footprint at 128k / 256k (active weights + 16-bit KV + BF16 indexer + 1x recurrent state).
    pub total_128k_gpu_gib: f64,
    pub total_256k_gpu_gib: f64,
    /// Active weights read per C=1 decode token (bytes).
    pub active_decode_weight_bytes_per_token: u64,
    /// DeltaNet FP32 SSM state read+write traffic per C=1 decode token (`120 MiB` = `125.83 MB`).
    pub recurrent_state_rw_bytes_per_token: u64,
    /// Combined short-context C=1 decode traffic (`active weights + SSM read/write`, ~`2.03 GB/tok`).
    pub total_decode_traffic_bytes_per_token: u64,
    pub total_decode_traffic_gb_per_token: f64,
    pub roofline_short_decode_tps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4ModelInspection {
    pub model_family: String,
    pub symlink_path: String,
    pub resolved_snapshot: String,
    pub config: Qwen4MoeConfig,
    pub shard_count: usize,
    pub total_tensor_count: usize,
    pub active_text_tensor_count: usize,
    pub ple_ngram_tensor_count: usize,
    pub ignored_vision_tensor_count: usize,
    pub ple_ngram_primes: Vec<usize>,
    pub mmap_load_ms: f64,
    pub memory_budget: Qwen4MemoryBudget,
    pub context_floor: usize,
    pub context_max: usize,
    pub kv_precision: String,
}

fn dtype_elem_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BF16" | "F16" | "U16" | "I16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U8" | "I8" | "BOOL" => Some(1),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

fn tensor_byte_len(meta: &TensorMeta) -> usize {
    meta.data_offsets[1].saturating_sub(meta.data_offsets[0])
}

fn is_prime_usize(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut d = 5usize;
    while d.saturating_mul(d) <= n {
        if n % d == 0 || n % (d + 2) == 0 {
            return false;
        }
        d += 6;
    }
    true
}

fn expect_tensor(
    tensors: &BTreeMap<String, TensorMeta>,
    seen: &mut HashSet<String>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<u64, ModelError> {
    let meta = tensors.get(name).ok_or_else(|| {
        ModelError::ContractViolation(format!("missing required Qwen4 text tensor '{name}'"))
    })?;
    if meta.dtype != expected_dtype {
        return Err(ModelError::ContractViolation(format!(
            "tensor '{name}' expected dtype {expected_dtype}, got {}",
            meta.dtype
        )));
    }
    if meta.shape.as_slice() != expected_shape {
        return Err(ModelError::ContractViolation(format!(
            "tensor '{name}' expected shape {:?}, got {:?}",
            expected_shape, meta.shape
        )));
    }
    let elem_bytes = dtype_elem_bytes(expected_dtype).ok_or_else(|| {
        ModelError::ContractViolation(format!("unsupported dtype '{expected_dtype}' for '{name}'"))
    })?;
    let expected_bytes = expected_shape
        .iter()
        .try_fold(elem_bytes, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            ModelError::ContractViolation(format!("byte length overflow for tensor '{name}'"))
        })?;
    let actual_bytes = tensor_byte_len(meta);
    if actual_bytes != expected_bytes {
        return Err(ModelError::ContractViolation(format!(
            "tensor '{name}' expected {expected_bytes} bytes for {expected_dtype} {:?}, got {actual_bytes}",
            expected_shape
        )));
    }
    seen.insert(name.to_string());
    Ok(actual_bytes as u64)
}

fn expect_q4_linear_2d(
    tensors: &BTreeMap<String, TensorMeta>,
    seen: &mut HashSet<String>,
    prefix: &str,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<u64, ModelError> {
    let w_cols = cols / 8;
    let g_cols = cols / group_size;
    let mut bytes = 0u64;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.weight"),
        "U32",
        &[rows, w_cols],
    )?;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.scales"),
        "BF16",
        &[rows, g_cols],
    )?;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.biases"),
        "BF16",
        &[rows, g_cols],
    )?;
    Ok(bytes)
}

fn expect_q4_switch_3d(
    tensors: &BTreeMap<String, TensorMeta>,
    seen: &mut HashSet<String>,
    prefix: &str,
    experts: usize,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<u64, ModelError> {
    let w_cols = cols / 8;
    let g_cols = cols / group_size;
    let mut bytes = 0u64;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.weight"),
        "U32",
        &[experts, rows, w_cols],
    )?;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.scales"),
        "BF16",
        &[experts, rows, g_cols],
    )?;
    bytes += expect_tensor(
        tensors,
        seen,
        &format!("{prefix}.biases"),
        "BF16",
        &[experts, rows, g_cols],
    )?;
    Ok(bytes)
}

/// Strictly validates the complete Qwen4 text-only tensor schema against `cfg`, ignoring
/// `model.vision_tower.*` tensors and failing loudly on any missing, extra, mistyped, or
/// misshapen text tensor.
pub fn validate_qwen4_text_schema(
    cfg: &Qwen4MoeConfig,
    tensors: &BTreeMap<String, TensorMeta>,
) -> Result<Qwen4SchemaSummary, ModelError> {
    validate_qwen4_contract(cfg)?;
    let tc = &cfg.text_config;
    let gs = cfg.quantization.group_size;
    let h = tc.hidden_size;
    let hc_dim = tc.hc_dim();
    let hc_lr = tc.hc_lowrank;
    let hc_down_rows = hc_lr + tc.hc_count; // 260
    let vocab = tc.vocab_size;

    let mut seen: HashSet<String> = HashSet::with_capacity(2300);
    let mut active_bytes = 0u64;
    let mut active_count = 0usize;
    let mut ple_ngram_bytes = 0u64;
    let mut ple_ngram_count = 0usize;
    let mut ple_ngram_primes = Vec::new();

    // 1. Global tensors (13)
    active_bytes += expect_q4_linear_2d(tensors, &mut seen, "model.embed_tokens", vocab, h, gs)?;
    active_bytes += expect_q4_linear_2d(tensors, &mut seen, "lm_head", vocab, h, gs)?;
    active_bytes += expect_tensor(
        tensors,
        &mut seen,
        "model.hyper_connection_mixer.hc_norm.weight",
        "BF16",
        &[hc_dim],
    )?;
    active_bytes += expect_q4_linear_2d(
        tensors,
        &mut seen,
        "model.hyper_connection_mixer.input_mix_weight_down",
        hc_lr,
        hc_dim,
        gs,
    )?;
    active_bytes += expect_q4_linear_2d(
        tensors,
        &mut seen,
        "model.hyper_connection_mixer.input_mix_weight_up",
        hc_dim,
        hc_lr,
        gs,
    )?;
    active_count += 13;

    let lin_q_dim = tc.linear_num_key_heads * tc.linear_key_head_dim;
    let lin_v_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
    let lin_qkv_dim = lin_q_dim * 2 + lin_v_dim; // 8192

    let full_q_dim = tc.num_attention_heads * tc.head_dim; // 4096
    let full_q_gate_dim = full_q_dim * 2; // 8192
    let full_kv_dim = tc.num_key_value_heads * tc.head_dim; // 512
    let idx_qk_dim = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim; // 640

    let ple_layers: HashSet<usize> = tc.ple_zero_based_layer_indices().into_iter().collect();

    // 2. Per-layer tensors (40 layers)
    for (l, &layer_type) in tc.layer_types.iter().enumerate() {
        let p = format!("model.layers.{l}");

        // Hyper-connections (attn + mlp: 14 tensors/layer)
        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hp = format!("{p}.{hc_name}");
            active_bytes +=
                expect_tensor(tensors, &mut seen, &format!("{hp}.hc_norm.weight"), "BF16", &[hc_dim])?;
            active_bytes += expect_q4_linear_2d(
                tensors,
                &mut seen,
                &format!("{hp}.input_mix_weight_down"),
                hc_down_rows,
                hc_dim,
                gs,
            )?;
            active_bytes += expect_q4_linear_2d(
                tensors,
                &mut seen,
                &format!("{hp}.input_mix_weight_up"),
                hc_dim,
                hc_lr,
                gs,
            )?;
            active_count += 7;
        }

        // Attention block (19 tensors/layer)
        match layer_type {
            Qwen4LayerType::LinearAttention => {
                let lp = format!("{p}.linear_attn");
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{lp}.A_log"),
                    "BF16",
                    &[tc.linear_num_value_heads],
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{lp}.dt_bias"),
                    "BF16",
                    &[tc.linear_num_value_heads],
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{lp}.conv1d.weight"),
                    "BF16",
                    &[lin_qkv_dim, tc.linear_conv_kernel_dim, 1],
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{lp}.norm.weight"),
                    "BF16",
                    &[tc.linear_value_head_dim],
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{lp}.in_proj_qkv"),
                    lin_qkv_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{lp}.in_proj_z"),
                    lin_v_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{lp}.in_proj_a"),
                    tc.linear_num_value_heads,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{lp}.in_proj_b"),
                    tc.linear_num_value_heads,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{lp}.out_proj"),
                    h,
                    lin_v_dim,
                    gs,
                )?;
                active_count += 19;
            }
            Qwen4LayerType::FullAttention => {
                let sp = format!("{p}.self_attn");
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{sp}.q_proj"),
                    full_q_gate_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{sp}.k_proj"),
                    full_kv_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{sp}.v_proj"),
                    full_kv_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{sp}.o_proj"),
                    h,
                    full_q_dim,
                    gs,
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{sp}.q_norm.weight"),
                    "BF16",
                    &[tc.head_dim],
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{sp}.k_norm.weight"),
                    "BF16",
                    &[tc.head_dim],
                )?;
                active_bytes += expect_q4_linear_2d(
                    tensors,
                    &mut seen,
                    &format!("{sp}.indexer.index_qk_proj"),
                    idx_qk_dim,
                    h,
                    gs,
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{sp}.indexer.q_layernorm.weight"),
                    "BF16",
                    &[tc.indexer_head_dim],
                )?;
                active_bytes += expect_tensor(
                    tensors,
                    &mut seen,
                    &format!("{sp}.indexer.k_layernorm.weight"),
                    "BF16",
                    &[tc.indexer_head_dim],
                )?;
                active_count += 19;
            }
        }

        // MoE block (22 tensors/layer)
        let mp = format!("{p}.mlp");
        active_bytes += expect_tensor(
            tensors,
            &mut seen,
            &format!("{mp}.gate.weight"),
            "BF16",
            &[tc.num_experts, h],
        )?;
        active_bytes += expect_q4_linear_2d(
            tensors,
            &mut seen,
            &format!("{mp}.shared_expert.gate_proj"),
            tc.shared_expert_intermediate_size,
            h,
            gs,
        )?;
        active_bytes += expect_q4_linear_2d(
            tensors,
            &mut seen,
            &format!("{mp}.shared_expert.up_proj"),
            tc.shared_expert_intermediate_size,
            h,
            gs,
        )?;
        active_bytes += expect_q4_linear_2d(
            tensors,
            &mut seen,
            &format!("{mp}.shared_expert.down_proj"),
            h,
            tc.shared_expert_intermediate_size,
            gs,
        )?;
        active_bytes += expect_q4_linear_2d(
            tensors,
            &mut seen,
            &format!("{mp}.shared_expert_gate"),
            1,
            h,
            gs,
        )?;
        active_bytes += expect_q4_switch_3d(
            tensors,
            &mut seen,
            &format!("{mp}.switch_mlp.gate_proj"),
            tc.num_experts,
            tc.moe_intermediate_size,
            h,
            gs,
        )?;
        active_bytes += expect_q4_switch_3d(
            tensors,
            &mut seen,
            &format!("{mp}.switch_mlp.up_proj"),
            tc.num_experts,
            tc.moe_intermediate_size,
            h,
            gs,
        )?;
        active_bytes += expect_q4_switch_3d(
            tensors,
            &mut seen,
            &format!("{mp}.switch_mlp.down_proj"),
            tc.num_experts,
            h,
            tc.moe_intermediate_size,
            gs,
        )?;
        active_count += 22;

        // PLE block (layer 1 when ple_layer_ids = [2])
        if ple_layers.contains(&l) {
            let pp = format!("{p}.ple");
            active_bytes += expect_q4_linear_2d(
                tensors,
                &mut seen,
                &format!("{pp}.key_proj"),
                hc_dim,
                tc.ple_embed_dim,
                gs,
            )?;
            active_bytes += expect_q4_linear_2d(
                tensors,
                &mut seen,
                &format!("{pp}.value_proj"),
                h,
                tc.ple_embed_dim,
                gs,
            )?;
            active_bytes += expect_tensor(
                tensors,
                &mut seen,
                &format!("{pp}.norm_key.weight"),
                "BF16",
                &[hc_dim],
            )?;
            active_bytes += expect_tensor(
                tensors,
                &mut seen,
                &format!("{pp}.norm_query.weight"),
                "BF16",
                &[hc_dim],
            )?;
            active_bytes += expect_tensor(
                tensors,
                &mut seen,
                &format!("{pp}.norm_conv.weight"),
                "BF16",
                &[hc_dim],
            )?;
            active_bytes += expect_tensor(
                tensors,
                &mut seen,
                &format!("{pp}.conv1d.weight"),
                "BF16",
                &[hc_dim, tc.ple_conv_kernel_size, 1],
            )?;
            active_count += 10;

            // 16 PLE n-gram tables (kept OUTSIDE WeightArena!)
            let head_dim = tc.ple_head_dim(); // 128
            for head in 0..tc.num_ngram_tables() {
                let np = format!("{pp}.ple_embedding.ngram_embedding.{head}");
                let w_name = format!("{np}.weight");
                let w_meta = tensors.get(&w_name).ok_or_else(|| {
                    ModelError::ContractViolation(format!(
                        "missing required PLE n-gram tensor '{w_name}'"
                    ))
                })?;
                if w_meta.shape.len() != 2 {
                    return Err(ModelError::ContractViolation(format!(
                        "PLE n-gram tensor '{w_name}' expected rank 2, got {:?}",
                        w_meta.shape
                    )));
                }
                let prime_rows = w_meta.shape[0];
                if prime_rows < tc.ngram_vocab_size_base || !is_prime_usize(prime_rows) {
                    return Err(ModelError::ContractViolation(format!(
                        "PLE n-gram tensor '{w_name}' row count {prime_rows} must be a prime >= {}",
                        tc.ngram_vocab_size_base
                    )));
                }
                ple_ngram_bytes +=
                    expect_q4_linear_2d(tensors, &mut seen, &np, prime_rows, head_dim, gs)?;
                ple_ngram_count += 3;
                ple_ngram_primes.push(prime_rows);
            }
        }
    }

    // 3. Account for every remaining tensor: ignore vision tower, reject unexpected text tensors.
    let mut ignored_vision_count = 0usize;
    let mut ignored_vision_bytes = 0u64;
    for (name, meta) in tensors {
        if seen.contains(name) {
            continue;
        }
        if is_qwen4_vision_tensor(name) {
            ignored_vision_count += 1;
            ignored_vision_bytes += tensor_byte_len(meta) as u64;
        } else {
            return Err(ModelError::ContractViolation(format!(
                "unexpected non-vision Qwen4 tensor '{name}' ({} {:?})",
                meta.dtype, meta.shape
            )));
        }
    }

    Ok(Qwen4SchemaSummary {
        active_text_tensor_count: active_count,
        active_text_weight_bytes: active_bytes,
        ple_ngram_tensor_count: ple_ngram_count,
        ple_ngram_bytes,
        ignored_vision_tensor_count: ignored_vision_count,
        ignored_vision_bytes,
        ple_ngram_primes,
    })
}

/// Computes the Qwen4 memory and C=1 decode bandwidth budget.
/// If `schema` is provided (from a mapped checkpoint), uses exact tensor byte totals;
/// otherwise calculates analytical weights from `cfg`.
pub fn compute_qwen4_memory_budget(
    cfg: &Qwen4MoeConfig,
    total_shard_bytes: Option<u64>,
    schema: Option<&Qwen4SchemaSummary>,
) -> Qwen4MemoryBudget {
    let tc = &cfg.text_config;
    let b4 = 0.5 + (4.0 / cfg.quantization.group_size as f64); // 0.5625 B/param
    let bf16 = 2.0;

    let h = tc.hidden_size as f64;
    let hc_dim = tc.hc_dim() as f64;
    let hc_lr = tc.hc_lowrank as f64;
    let hc_down_rows = (tc.hc_lowrank + tc.hc_count) as f64;
    let l_total = tc.num_hidden_layers as f64;
    let l_lin = tc.linear_layer_count() as f64;
    let l_full = tc.full_layer_count() as f64;

    let lin_q_dim = (tc.linear_num_key_heads * tc.linear_key_head_dim) as f64;
    let lin_v_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as f64;
    let lin_qkv_dim = lin_q_dim * 2.0 + lin_v_dim;

    let full_q_dim = (tc.num_attention_heads * tc.head_dim) as f64;
    let full_q_gate_dim = full_q_dim * 2.0;
    let full_kv_dim = (tc.num_key_value_heads * tc.head_dim) as f64;
    let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as f64;

    // Decode C=1 weight traffic per token
    let hc_layer_bytes =
        2.0 * (hc_dim * bf16 + (hc_down_rows * hc_dim + hc_dim * hc_lr) * b4);
    let hc_final_bytes = hc_dim * bf16 + (hc_lr * hc_dim + hc_dim * hc_lr) * b4;
    let hc_total = l_total * hc_layer_bytes + hc_final_bytes;

    let lin_layer_bytes = (lin_qkv_dim * h
        + lin_v_dim * h
        + 2.0 * (tc.linear_num_value_heads as f64) * h
        + h * lin_v_dim)
        * b4
        + (lin_qkv_dim * (tc.linear_conv_kernel_dim as f64)
            + 2.0 * (tc.linear_num_value_heads as f64)
            + (tc.linear_value_head_dim as f64))
            * bf16;
    let lin_total = l_lin * lin_layer_bytes;

    let full_layer_bytes =
        (full_q_gate_dim * h + 2.0 * full_kv_dim * h + h * full_q_dim + idx_qk_dim * h) * b4
            + (2.0 * (tc.head_dim as f64) + 2.0 * (tc.indexer_head_dim as f64)) * bf16;
    let full_total = l_full * full_layer_bytes;

    let active_moe_total = l_total
        * (tc.num_experts_per_tok as f64)
        * 3.0
        * h
        * (tc.moe_intermediate_size as f64)
        * b4;
    let all_moe_total = l_total
        * (tc.num_experts as f64)
        * 3.0
        * h
        * (tc.moe_intermediate_size as f64)
        * b4;
    let router_total = l_total * (tc.num_experts as f64) * h * bf16;
    let shared_total =
        l_total * (3.0 * h * (tc.shared_expert_intermediate_size as f64) + h) * b4;
    let ple_proj_total = (tc.ple_layer_ids.len() as f64)
        * ((hc_dim * (tc.ple_embed_dim as f64) + h * (tc.ple_embed_dim as f64)) * b4
            + (hc_dim * (tc.ple_conv_kernel_size as f64) + 3.0 * hc_dim) * bf16);
    let lm_head_total = (tc.vocab_size as f64) * h * b4;
    let embed_total = lm_head_total;

    let active_decode_weight_bytes = (hc_total
        + lin_total
        + full_total
        + active_moe_total
        + router_total
        + shared_total
        + ple_proj_total
        + lm_head_total)
        .round() as u64;

    // DeltaNet FP32 SSM state read + write per C=1 decode token (30 layers * 2 MiB * 2 = 120 MiB)
    let ssm_state_bytes = (tc.linear_layer_count()
        * tc.linear_num_value_heads
        * tc.linear_key_head_dim
        * tc.linear_value_head_dim
        * 4) as u64;
    let recurrent_state_rw_bytes = ssm_state_bytes * 2;
    let total_decode_traffic_bytes = active_decode_weight_bytes + recurrent_state_rw_bytes;
    let total_decode_traffic_gb = total_decode_traffic_bytes as f64 / 1e9;

    // Static active weight footprint (all 256 experts + embed_tokens + everything else active)
    let analytical_active_weights = (hc_total
        + lin_total
        + full_total
        + all_moe_total
        + router_total
        + shared_total
        + ple_proj_total
        + lm_head_total
        + embed_total)
        .round() as u64;
    let analytical_ple_ngram = (tc.ple_layer_ids.len() as f64
        * tc.num_ngram_tables() as f64
        * tc.ngram_vocab_size_base as f64
        * tc.ple_head_dim() as f64
        * b4)
        .round() as u64;

    let (active_weight_bytes, ple_ngram_bytes, ignored_vision_bytes) = match schema {
        Some(s) => (
            s.active_text_weight_bytes,
            s.ple_ngram_bytes,
            s.ignored_vision_bytes,
        ),
        None => (analytical_active_weights, analytical_ple_ngram, 0),
    };
    let text_weight_bytes = active_weight_bytes + ple_ngram_bytes;
    let shard_bytes = total_shard_bytes.unwrap_or(text_weight_bytes + ignored_vision_bytes);

    let gib = 1024.0 * 1024.0 * 1024.0;
    let active_weight_gib = active_weight_bytes as f64 / gib;
    let ple_ngram_gib = ple_ngram_bytes as f64 / gib;
    let text_weight_gib = text_weight_bytes as f64 / gib;
    let ignored_vision_gib = ignored_vision_bytes as f64 / gib;
    let total_shard_gib = shard_bytes as f64 / gib;

    // Strict 16-bit FP16/BF16 KV cache: 2 (K+V) * 2 B * full_layers * kv_heads * head_dim = 20,480 B/tok
    let kv_bytes_per_token_fp16 =
        2 * 2 * tc.full_layer_count() * tc.num_key_value_heads * tc.head_dim;
    let kv_128k_gib = (kv_bytes_per_token_fp16 as f64 * MIN_CONTEXT_FLOOR as f64) / gib;
    let kv_256k_gib = (kv_bytes_per_token_fp16 as f64 * MAX_CONTEXT_SUPPORTED as f64) / gib;

    // Indexer cache (verified BF16): 1 raw key per token + 1 pooled key per 4 tokens (1.25x), 128 dims across 10 full layers
    let indexer_elems_per_4_toks =
        tc.full_layer_count() * tc.indexer_kv_heads * tc.indexer_head_dim * (tc.indexer_compress_ratio + 1);
    let indexer_cache_bytes_per_token_bf16 =
        (indexer_elems_per_4_toks * 2) / tc.indexer_compress_ratio; // 3,200 B/tok

    // Recurrent state per sequence: DeltaNet FP32 SSM + 30x (k-1)*8192 BF16 conv + PLE (3*3)*8192 BF16 conv
    let lin_conv_state_bytes = (tc.linear_layer_count()
        * (tc.linear_conv_kernel_dim.saturating_sub(1))
        * (lin_qkv_dim as usize)
        * 2) as u64;
    let ple_conv_state_bytes = (tc.ple_layer_ids.len()
        * ((tc.ple_conv_kernel_size.saturating_sub(1)) * QWEN4_PLE_CONV_DILATION)
        * tc.hc_dim()
        * 2) as u64;
    let recurrent_state_bytes_per_seq =
        ssm_state_bytes + lin_conv_state_bytes + ple_conv_state_bytes;
    let recurrent_state_mib_per_seq = recurrent_state_bytes_per_seq as f64 / (1024.0 * 1024.0);
    let recurrent_state_gib = recurrent_state_bytes_per_seq as f64 / gib;

    let idx_128k_gib =
        (indexer_cache_bytes_per_token_bf16 as f64 * MIN_CONTEXT_FLOOR as f64) / gib;
    let idx_256k_gib =
        (indexer_cache_bytes_per_token_bf16 as f64 * MAX_CONTEXT_SUPPORTED as f64) / gib;

    Qwen4MemoryBudget {
        total_shard_bytes: shard_bytes,
        total_shard_gib,
        text_weight_bytes,
        text_weight_gib,
        active_weight_bytes,
        active_weight_gib,
        ple_ngram_bytes,
        ple_ngram_gib,
        ignored_vision_bytes,
        ignored_vision_gib,
        kv_bytes_per_token_fp16,
        kv_128k_gib,
        kv_256k_gib,
        indexer_cache_bytes_per_token_bf16,
        indexer_cache_128k_gib: idx_128k_gib,
        recurrent_state_bytes_per_seq,
        recurrent_state_mib_per_seq,
        total_128k_gpu_gib: active_weight_gib + kv_128k_gib + idx_128k_gib + recurrent_state_gib,
        total_256k_gpu_gib: active_weight_gib + kv_256k_gib + idx_256k_gib + recurrent_state_gib,
        active_decode_weight_bytes_per_token: active_decode_weight_bytes,
        recurrent_state_rw_bytes_per_token: recurrent_state_rw_bytes,
        total_decode_traffic_bytes_per_token: total_decode_traffic_bytes,
        total_decode_traffic_gb_per_token: total_decode_traffic_gb,
        roofline_short_decode_tps: PEAK_UNIFIED_BW_GBPS / total_decode_traffic_gb,
    }
}

pub struct Qwen4MappedCheckpoint {
    pub model_name: String,
    pub symlink_path: PathBuf,
    pub resolved_path: PathBuf,
    pub config: Qwen4MoeConfig,
    pub shards: Vec<MappedShard>,
    pub schema: Qwen4SchemaSummary,
    pub ple_ngram_tables: Vec<Qwen4PleNgramTableMeta>,
    pub mmap_load_ms: f64,
}

impl Qwen4MappedCheckpoint {
    /// Opens and strictly validates `./models/<model_name>` relative to `repo_root` as a Qwen4-MoE
    /// text checkpoint. Ignores `model.vision_tower.*` tensors and keeps the 16 PLE n-gram tables
    /// indexed separately for direct `mmap` CPU-side gather outside `WeightArena`.
    pub fn open_from_repo_root(repo_root: &Path, model_name: &str) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let (link_path, resolved_path) = resolve_model_symlink(repo_root, model_name)?;

        let cfg_path = link_path.join("config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::Io {
            path: cfg_path.clone(),
            source,
        })?;
        let config = Qwen4MoeConfig::from_json_str(&cfg_raw, &cfg_path)?;

        // Support either sharded (`model.safetensors.index.json`) or single-file (`model.safetensors`).
        let idx_path = link_path.join("model.safetensors.index.json");
        let (shard_names, expected_tensors): (Vec<String>, Option<usize>) = if idx_path.exists() {
            let idx_raw = fs::read_to_string(&idx_path).map_err(|source| ModelError::Io {
                path: idx_path.clone(),
                source,
            })?;
            let index: SafetensorsIndex =
                serde_json::from_str(&idx_raw).map_err(|source| ModelError::Json {
                    path: idx_path.clone(),
                    source,
                })?;
            let mut names: Vec<String> = index.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            if names.is_empty() {
                return Err(ModelError::ContractViolation(
                    "Qwen4 model.safetensors.index.json lists zero shards".into(),
                ));
            }
            (names, Some(index.weight_map.len()))
        } else {
            let single = link_path.join("model.safetensors");
            if !single.exists() {
                return Err(ModelError::ContractViolation(
                    "Qwen4 checkpoint missing both model.safetensors.index.json and model.safetensors"
                        .into(),
                ));
            }
            (vec!["model.safetensors".to_string()], None)
        };

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut all_tensors: BTreeMap<String, TensorMeta> = BTreeMap::new();
        let mut tensor_shard_idx: BTreeMap<String, usize> = BTreeMap::new();

        for (shard_idx, name) in shard_names.into_iter().enumerate() {
            let shard_path = link_path.join(&name);
            let file = File::open(&shard_path).map_err(|source| ModelError::Io {
                path: shard_path.clone(),
                source,
            })?;
            // Safety: checkpoint safetensors shards are immutable read-only model files.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|source| ModelError::Io {
                    path: shard_path.clone(),
                    source,
                })?
            };
            let (data_start, tensors) = parse_safetensors_header(&shard_path, &mmap)?;
            for (t_name, t_meta) in &tensors {
                if all_tensors.insert(t_name.clone(), t_meta.clone()).is_some() {
                    return Err(ModelError::ContractViolation(format!(
                        "duplicate tensor '{t_name}' across safetensors shards"
                    )));
                }
                tensor_shard_idx.insert(t_name.clone(), shard_idx);
            }
            shards.push(MappedShard {
                filename: name,
                mmap,
                data_start,
                tensors,
            });
        }

        if let Some(exp) = expected_tensors
            && all_tensors.len() != exp
        {
            return Err(ModelError::ContractViolation(format!(
                "Qwen4 index lists {exp} tensors, but shards contain {}",
                all_tensors.len()
            )));
        }

        let schema = validate_qwen4_text_schema(&config, &all_tensors)?;

        // Index the 16 mmap'd PLE n-gram tables for zero-copy CPU-side row gather.
        let mut ple_ngram_tables = Vec::new();
        for layer_idx in config.text_config.ple_zero_based_layer_indices() {
            for head_idx in 0..config.text_config.num_ngram_tables() {
                let np = format!("model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.{head_idx}");
                let wn = format!("{np}.weight");
                let sn = format!("{np}.scales");
                let bn = format!("{np}.biases");
                let w_si = tensor_shard_idx[&wn];
                let s_si = tensor_shard_idx[&sn];
                let b_si = tensor_shard_idx[&bn];
                let wm = &all_tensors[&wn];
                let sm = &all_tensors[&sn];
                let bm = &all_tensors[&bn];
                ple_ngram_tables.push(Qwen4PleNgramTableMeta {
                    head_idx,
                    layer_idx,
                    prime_rows: wm.shape[0],
                    weight_shard_idx: w_si,
                    weight_byte_offset: shards[w_si].data_start + wm.data_offsets[0],
                    weight_byte_len: tensor_byte_len(wm),
                    scales_shard_idx: s_si,
                    scales_byte_offset: shards[s_si].data_start + sm.data_offsets[0],
                    scales_byte_len: tensor_byte_len(sm),
                    biases_shard_idx: b_si,
                    biases_byte_offset: shards[b_si].data_start + bm.data_offsets[0],
                    biases_byte_len: tensor_byte_len(bm),
                });
            }
        }

        let mmap_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            model_name: model_name.to_string(),
            symlink_path: link_path,
            resolved_path,
            config,
            shards,
            schema,
            ple_ngram_tables,
            mmap_load_ms,
        })
    }

    pub fn memory_budget(&self) -> Qwen4MemoryBudget {
        let total_shard_bytes: u64 = self.shards.iter().map(|s| s.mmap.len() as u64).sum();
        compute_qwen4_memory_budget(&self.config, Some(total_shard_bytes), Some(&self.schema))
    }

    pub fn inspection(&self) -> Qwen4ModelInspection {
        let total_tensor_count = self.shards.iter().map(|s| s.tensors.len()).sum();
        let resolved_snapshot = self
            .resolved_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".into());

        Qwen4ModelInspection {
            model_family: "qwen4_moe".to_string(),
            symlink_path: format!("models/{}", self.model_name),
            resolved_snapshot,
            config: self.config.clone(),
            shard_count: self.shards.len(),
            total_tensor_count,
            active_text_tensor_count: self.schema.active_text_tensor_count,
            ple_ngram_tensor_count: self.schema.ple_ngram_tensor_count,
            ignored_vision_tensor_count: self.schema.ignored_vision_tensor_count,
            ple_ngram_primes: self.schema.ple_ngram_primes.clone(),
            mmap_load_ms: self.mmap_load_ms,
            memory_budget: self.memory_budget(),
            context_floor: MIN_CONTEXT_FLOOR,
            context_max: QWEN4_MAX_CONTEXT_SUPPORTED,
            kv_precision: "FP16/BF16 (strict 16-bit unquantized)".to_string(),
        }
    }

    /// Dequantizes one 128-element 4-bit row from mmap'd PLE n-gram table `table_idx` (`0..16`)
    /// directly into `out[0..128]` (FP32) without ever placing the 10.73 GiB tables in `WeightArena`.
    pub fn dequant_ple_ngram_row(
        &self,
        table_idx: usize,
        row: usize,
        out: &mut [f32],
    ) -> Result<(), ModelError> {
        let meta = self.ple_ngram_tables.get(table_idx).ok_or_else(|| {
            ModelError::ContractViolation(format!("invalid PLE n-gram table index {table_idx}"))
        })?;
        if row >= meta.prime_rows {
            return Err(ModelError::ContractViolation(format!(
                "PLE n-gram row {row} out of range (prime_rows={})",
                meta.prime_rows
            )));
        }
        if out.len() != QWEN4_PLE_HEAD_DIM {
            return Err(ModelError::ContractViolation(format!(
                "PLE output slice len {} != expected {QWEN4_PLE_HEAD_DIM}",
                out.len()
            )));
        }
        // Row stride: 16 * u32 = 64 bytes weights, 2 * bf16 = 4 bytes scales, 2 * bf16 = 4 bytes biases.
        let w_row_off = meta.weight_byte_offset + row * 64;
        let s_row_off = meta.scales_byte_offset + row * 4;
        let b_row_off = meta.biases_byte_offset + row * 4;
        let w_bytes = &self.shards[meta.weight_shard_idx].mmap[w_row_off..w_row_off + 64];
        let s_bytes = &self.shards[meta.scales_shard_idx].mmap[s_row_off..s_row_off + 4];
        let b_bytes = &self.shards[meta.biases_shard_idx].mmap[b_row_off..b_row_off + 4];
        dequant_q4_row_128(w_bytes, s_bytes, b_bytes, out);
        Ok(())
    }

    /// Advances `history` by one token and gathers its 2048-dim FP32 PLE n-gram embedding directly
    /// from the 16 mmap'd safetensors tables (`1,152 B` read/token, zero GPU arena memory).
    pub fn gather_ple_embed_token(
        &self,
        token_id: u32,
        history: &mut Qwen4PleTokenHistory,
        out_2048: &mut [f32],
    ) -> Result<(), ModelError> {
        if out_2048.len() != QWEN4_PLE_EMBED_DIM {
            return Err(ModelError::ContractViolation(format!(
                "PLE embed buffer len {} != expected {QWEN4_PLE_EMBED_DIM}",
                out_2048.len()
            )));
        }
        if self.ple_ngram_tables.len() != QWEN4_PLE_NGRAM_TABLES {
            return Err(ModelError::ContractViolation(format!(
                "expected {QWEN4_PLE_NGRAM_TABLES} PLE n-gram tables, found {}",
                self.ple_ngram_tables.len()
            )));
        }
        let mut primes = [0usize; QWEN4_PLE_NGRAM_TABLES];
        for (i, t) in self.ple_ngram_tables.iter().enumerate() {
            primes[i] = t.prime_rows;
        }
        let ngram = history.advance(token_id);
        let rows = qwen4_ple_ngram_rows(ngram, &primes, QWEN4_PLE_MULTIPLIERS_SEED_1234);
        for (h, &row) in rows.iter().enumerate() {
            let start = h * QWEN4_PLE_HEAD_DIM;
            self.dequant_ple_ngram_row(h, row, &mut out_2048[start..start + QWEN4_PLE_HEAD_DIM])?;
        }
        Ok(())
    }

    /// Gathers a contiguous `[token_ids.len() * 2048]` FP32 PLE n-gram embedding buffer for
    /// prefill or batched decode directly from the mmap'd shards.
    pub fn gather_ple_embed_batch(
        &self,
        token_ids: &[u32],
        history: &mut Qwen4PleTokenHistory,
    ) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0f32; token_ids.len() * QWEN4_PLE_EMBED_DIM];
        for (i, &tok) in token_ids.iter().enumerate() {
            let start = i * QWEN4_PLE_EMBED_DIM;
            self.gather_ple_embed_token(tok, history, &mut out[start..start + QWEN4_PLE_EMBED_DIM])?;
        }
        Ok(out)
    }
}

/// Dequantizes a single 128-element affine 4-bit row (`group_size=64`, LSB-first nibbles,
/// `w_bytes`: 64B = 16 u32, `s_bytes`: 4B = 2 bf16, `b_bytes`: 4B = 2 bf16) into `out[0..128]`.
#[inline]
pub fn dequant_q4_row_128(w_bytes: &[u8], s_bytes: &[u8], b_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(w_bytes.len(), 64);
    debug_assert_eq!(s_bytes.len(), 4);
    debug_assert_eq!(b_bytes.len(), 4);
    debug_assert_eq!(out.len(), 128);
    for g in 0..2 {
        let scale = bf16_to_f32(u16::from_le_bytes([s_bytes[g * 2], s_bytes[g * 2 + 1]]));
        let bias = bf16_to_f32(u16::from_le_bytes([b_bytes[g * 2], b_bytes[g * 2 + 1]]));
        for w_idx in 0..8 {
            let off = (g * 8 + w_idx) * 4;
            let packed = u32::from_le_bytes([
                w_bytes[off],
                w_bytes[off + 1],
                w_bytes[off + 2],
                w_bytes[off + 3],
            ]);
            let base = g * 64 + w_idx * 8;
            for nib in 0..8 {
                let q = ((packed >> (nib * 4)) & 0xF) as f32;
                out[base + nib] = q * scale + bias;
            }
        }
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN4_SAMPLE_CONFIG_JSON: &str = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "eos_token_id": [248046, 248044],
        "image_token_id": 248056,
        "language_model_only": false,
        "model_type": "qwen4_moe",
        "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
        "quantization_config": { "group_size": 64, "bits": 4, "mode": "affine" },
        "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 248044,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "shared_expert_intermediate_size": 512,
            "tie_word_embeddings": false,
            "use_cache": true,
            "vocab_size": 248320
        },
        "tie_word_embeddings": false
    }"#;

    const QWEN4_NGRAM_PRIMES: [usize; 16] = [
        10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
        10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
        10_000_303, 10_000_339,
    ];

    fn insert_tensor(
        map: &mut BTreeMap<String, TensorMeta>,
        name: &str,
        dtype: &str,
        shape: &[usize],
    ) {
        let elem = dtype_elem_bytes(dtype).unwrap();
        let bytes = shape.iter().product::<usize>() * elem;
        map.insert(
            name.to_string(),
            TensorMeta {
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                data_offsets: [0, bytes],
            },
        );
    }

    fn insert_q4_2d(map: &mut BTreeMap<String, TensorMeta>, prefix: &str, rows: usize, cols: usize) {
        insert_tensor(map, &format!("{prefix}.weight"), "U32", &[rows, cols / 8]);
        insert_tensor(map, &format!("{prefix}.scales"), "BF16", &[rows, cols / 64]);
        insert_tensor(map, &format!("{prefix}.biases"), "BF16", &[rows, cols / 64]);
    }

    fn insert_q4_3d(
        map: &mut BTreeMap<String, TensorMeta>,
        prefix: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) {
        insert_tensor(
            map,
            &format!("{prefix}.weight"),
            "U32",
            &[experts, rows, cols / 8],
        );
        insert_tensor(
            map,
            &format!("{prefix}.scales"),
            "BF16",
            &[experts, rows, cols / 64],
        );
        insert_tensor(
            map,
            &format!("{prefix}.biases"),
            "BF16",
            &[experts, rows, cols / 64],
        );
    }

    fn build_valid_qwen4_manifest(include_vision: bool) -> BTreeMap<String, TensorMeta> {
        let mut m = BTreeMap::new();
        insert_q4_2d(&mut m, "model.embed_tokens", 248_320, 2048);
        insert_q4_2d(&mut m, "lm_head", 248_320, 2048);
        insert_tensor(&mut m, "model.hyper_connection_mixer.hc_norm.weight", "BF16", &[8192]);
        insert_q4_2d(&mut m, "model.hyper_connection_mixer.input_mix_weight_down", 256, 8192);
        insert_q4_2d(&mut m, "model.hyper_connection_mixer.input_mix_weight_up", 8192, 256);

        for l in 0..40 {
            let p = format!("model.layers.{l}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hp = format!("{p}.{hc}");
                insert_tensor(&mut m, &format!("{hp}.hc_norm.weight"), "BF16", &[8192]);
                insert_q4_2d(&mut m, &format!("{hp}.input_mix_weight_down"), 260, 8192);
                insert_q4_2d(&mut m, &format!("{hp}.input_mix_weight_up"), 8192, 256);
            }
            if (l + 1) % 4 == 0 {
                let sp = format!("{p}.self_attn");
                insert_q4_2d(&mut m, &format!("{sp}.q_proj"), 8192, 2048);
                insert_q4_2d(&mut m, &format!("{sp}.k_proj"), 512, 2048);
                insert_q4_2d(&mut m, &format!("{sp}.v_proj"), 512, 2048);
                insert_q4_2d(&mut m, &format!("{sp}.o_proj"), 2048, 4096);
                insert_tensor(&mut m, &format!("{sp}.q_norm.weight"), "BF16", &[256]);
                insert_tensor(&mut m, &format!("{sp}.k_norm.weight"), "BF16", &[256]);
                insert_q4_2d(&mut m, &format!("{sp}.indexer.index_qk_proj"), 640, 2048);
                insert_tensor(&mut m, &format!("{sp}.indexer.q_layernorm.weight"), "BF16", &[128]);
                insert_tensor(&mut m, &format!("{sp}.indexer.k_layernorm.weight"), "BF16", &[128]);
            } else {
                let lp = format!("{p}.linear_attn");
                insert_tensor(&mut m, &format!("{lp}.A_log"), "BF16", &[32]);
                insert_tensor(&mut m, &format!("{lp}.dt_bias"), "BF16", &[32]);
                insert_tensor(&mut m, &format!("{lp}.conv1d.weight"), "BF16", &[8192, 4, 1]);
                insert_tensor(&mut m, &format!("{lp}.norm.weight"), "BF16", &[128]);
                insert_q4_2d(&mut m, &format!("{lp}.in_proj_qkv"), 8192, 2048);
                insert_q4_2d(&mut m, &format!("{lp}.in_proj_z"), 4096, 2048);
                insert_q4_2d(&mut m, &format!("{lp}.in_proj_a"), 32, 2048);
                insert_q4_2d(&mut m, &format!("{lp}.in_proj_b"), 32, 2048);
                insert_q4_2d(&mut m, &format!("{lp}.out_proj"), 2048, 4096);
            }
            let mp = format!("{p}.mlp");
            insert_tensor(&mut m, &format!("{mp}.gate.weight"), "BF16", &[256, 2048]);
            insert_q4_2d(&mut m, &format!("{mp}.shared_expert.gate_proj"), 512, 2048);
            insert_q4_2d(&mut m, &format!("{mp}.shared_expert.up_proj"), 512, 2048);
            insert_q4_2d(&mut m, &format!("{mp}.shared_expert.down_proj"), 2048, 512);
            insert_q4_2d(&mut m, &format!("{mp}.shared_expert_gate"), 1, 2048);
            insert_q4_3d(&mut m, &format!("{mp}.switch_mlp.gate_proj"), 256, 512, 2048);
            insert_q4_3d(&mut m, &format!("{mp}.switch_mlp.up_proj"), 256, 512, 2048);
            insert_q4_3d(&mut m, &format!("{mp}.switch_mlp.down_proj"), 256, 2048, 512);

            if l == 1 {
                let pp = format!("{p}.ple");
                insert_q4_2d(&mut m, &format!("{pp}.key_proj"), 8192, 2048);
                insert_q4_2d(&mut m, &format!("{pp}.value_proj"), 2048, 2048);
                insert_tensor(&mut m, &format!("{pp}.norm_key.weight"), "BF16", &[8192]);
                insert_tensor(&mut m, &format!("{pp}.norm_query.weight"), "BF16", &[8192]);
                insert_tensor(&mut m, &format!("{pp}.norm_conv.weight"), "BF16", &[8192]);
                insert_tensor(&mut m, &format!("{pp}.conv1d.weight"), "BF16", &[8192, 4, 1]);
                for (head, &prime) in QWEN4_NGRAM_PRIMES.iter().enumerate() {
                    insert_q4_2d(
                        &mut m,
                        &format!("{pp}.ple_embedding.ngram_embedding.{head}"),
                        prime,
                        128,
                    );
                }
            }
        }
        if include_vision {
            insert_tensor(
                &mut m,
                "model.vision_tower.patch_embed.proj.weight",
                "BF16",
                &[1152, 3, 2, 16, 16],
            );
            insert_tensor(
                &mut m,
                "model.vision_tower.blocks.0.attn.qkv.weight",
                "U32",
                &[3456, 144],
            );
        }
        m
    }

    #[test]
    fn parses_vlm_nested_and_flattened_qwen4_configs_and_computes_exact_budgets() {
        let cfg = Qwen4MoeConfig::from_json_str(QWEN4_SAMPLE_CONFIG_JSON, Path::new("config.json"))
            .expect("should parse VLM-nested Qwen4 config");
        assert_eq!(cfg.model_type, "qwen4_moe");
        assert_eq!(cfg.eos_token_ids, vec![248_046, 248_044]);
        assert_eq!(cfg.text_config.linear_layer_count(), 30);
        assert_eq!(cfg.text_config.full_layer_count(), 10);
        assert_eq!(cfg.text_config.ple_zero_based_layer_indices(), vec![1]);

        // Also test docs/qwen4/config.json directly if present in the workspace or main repo.
        let docs_cfg_path = Path::new("/Users/bwsharpe/projects/inference/docs/qwen4/config.json");
        if docs_cfg_path.exists() {
            let raw = fs::read_to_string(docs_cfg_path).unwrap();
            let docs_cfg = Qwen4MoeConfig::from_json_str(&raw, docs_cfg_path)
                .expect("docs/qwen4/config.json should validate cleanly");
            assert_eq!(docs_cfg.text_config.vocab_size, 248_320);
        }

        // Also verify flattened text-only config.json (no `text_config` wrapper).
        let raw_val: serde_json::Value = serde_json::from_str(QWEN4_SAMPLE_CONFIG_JSON).unwrap();
        let mut flat = raw_val["text_config"].as_object().unwrap().clone();
        flat.insert("architectures".into(), serde_json::json!(["Qwen4MoeForCausalLM"]));
        flat.insert("quantization".into(), raw_val["quantization"].clone());
        flat.insert("eos_token_id".into(), serde_json::json!([248046, 248044]));
        let flat_json = serde_json::to_string(&flat).unwrap();
        let flat_cfg = Qwen4MoeConfig::from_json_str(&flat_json, Path::new("flat_config.json"))
            .expect("flattened Qwen4 config should parse cleanly");
        assert!(flat_cfg.language_model_only);
        assert_eq!(flat_cfg.eos_token_ids, vec![248_046, 248_044]);

        // Validate full manifest + exact byte budgets matching docs/qwen4/tensors.tsv
        let manifest = build_valid_qwen4_manifest(true);
        let summary = validate_qwen4_text_schema(&cfg, &manifest)
            .expect("valid manifest should pass schema validation");
        assert_eq!(summary.active_text_tensor_count, 2223);
        assert_eq!(summary.ple_ngram_tensor_count, 48);
        assert_eq!(summary.ignored_vision_tensor_count, 2);
        assert_eq!(summary.active_text_weight_bytes, 19_741_269_248); // 18.3855 GiB
        assert_eq!(summary.ple_ngram_bytes, 11_520_222_192); // 10.7290 GiB
        assert_eq!(summary.ple_ngram_primes, QWEN4_NGRAM_PRIMES.to_vec());

        let budget = compute_qwen4_memory_budget(&cfg, None, Some(&summary));
        assert_eq!(budget.kv_bytes_per_token_fp16, 20_480); // 20 KiB/tok
        assert!((budget.active_weight_gib - 18.3855).abs() < 0.01);
        assert!((budget.ple_ngram_gib - 10.7290).abs() < 0.01);
        assert!((budget.kv_128k_gib - 2.5).abs() < 1e-6);
        assert!((budget.kv_256k_gib - 5.0).abs() < 1e-6);
        assert_eq!(budget.recurrent_state_rw_bytes_per_token, 125_829_120); // 120 MiB
        assert!((budget.total_decode_traffic_gb_per_token - 2.0279).abs() < 0.01);
        assert!(budget.total_128k_gpu_gib < 23.0);
        assert!(budget.roofline_short_decode_tps > 265.0 && budget.roofline_short_decode_tps < 275.0);
    }

    #[test]
    fn rejects_invalid_qwen4_configs_and_corrupted_schemas() {
        let cfg = Qwen4MoeConfig::from_json_str(QWEN4_SAMPLE_CONFIG_JSON, Path::new("config.json"))
            .unwrap();

        // 1. Config contract failures
        let mut bad_bits = cfg.clone();
        bad_bits.quantization.bits = 8;
        assert!(matches!(
            validate_qwen4_contract(&bad_bits),
            Err(ModelError::ContractViolation(_))
        ));

        let mut bad_ctx = cfg.clone();
        bad_ctx.text_config.max_position_embeddings = 65_536;
        assert!(matches!(
            validate_qwen4_contract(&bad_ctx),
            Err(ModelError::ContractViolation(_))
        ));

        let mut bad_ssm = cfg.clone();
        bad_ssm.text_config.mamba_ssm_dtype = "bfloat16".into();
        assert!(matches!(
            validate_qwen4_contract(&bad_ssm),
            Err(ModelError::ContractViolation(_))
        ));

        // 2. Missing required text tensor
        let mut missing = build_valid_qwen4_manifest(false);
        missing.remove("model.layers.3.self_attn.indexer.index_qk_proj.weight");
        let err = validate_qwen4_text_schema(&cfg, &missing).unwrap_err();
        assert!(
            err.to_string().contains("index_qk_proj.weight"),
            "unexpected error: {err}"
        );

        // 3. Wrong dtype (e.g., quantized router instead of BF16)
        let mut bad_dtype = build_valid_qwen4_manifest(false);
        bad_dtype
            .get_mut("model.layers.0.mlp.gate.weight")
            .unwrap()
            .dtype = "U32".into();
        assert!(matches!(
            validate_qwen4_text_schema(&cfg, &bad_dtype),
            Err(ModelError::ContractViolation(_))
        ));

        // 4. Wrong shape (e.g., 256 rows instead of 260 on per-layer mix_down)
        let mut bad_shape = build_valid_qwen4_manifest(false);
        bad_shape
            .get_mut("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
            .unwrap()
            .shape = vec![256, 1024];
        assert!(matches!(
            validate_qwen4_text_schema(&cfg, &bad_shape),
            Err(ModelError::ContractViolation(_))
        ));

        // 5. Non-prime PLE n-gram table size
        let mut bad_prime = build_valid_qwen4_manifest(false);
        let non_prime = 10_000_020usize;
        insert_q4_2d(
            &mut bad_prime,
            "model.layers.1.ple.ple_embedding.ngram_embedding.0",
            non_prime,
            128,
        );
        assert!(matches!(
            validate_qwen4_text_schema(&cfg, &bad_prime),
            Err(ModelError::ContractViolation(_))
        ));

        // 6. Unexpected non-vision tensor
        let mut extra = build_valid_qwen4_manifest(false);
        insert_tensor(&mut extra, "model.norm.weight", "BF16", &[2048]);
        let err = validate_qwen4_text_schema(&cfg, &extra).unwrap_err();
        assert!(
            err.to_string().contains("unexpected non-vision"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn classifies_active_vs_ple_ngram_vs_vision_tensors() {
        assert!(is_qwen4_vision_tensor("model.vision_tower.blocks.0.attn.qkv.weight"));
        assert!(!is_qwen4_active_gpu_tensor("model.vision_tower.blocks.0.attn.qkv.weight"));
        assert!(is_qwen4_ple_ngram_tensor(
            "model.layers.1.ple.ple_embedding.ngram_embedding.15.weight"
        ));
        assert!(!is_qwen4_active_gpu_tensor(
            "model.layers.1.ple.ple_embedding.ngram_embedding.15.weight"
        ));
        assert!(is_qwen4_active_gpu_tensor("model.layers.1.ple.key_proj.weight"));
        assert!(is_qwen4_active_gpu_tensor("model.layers.3.self_attn.indexer.index_qk_proj.weight"));
    }

    #[test]
    fn ple_ngram_history_eos_reset_and_hashing_match_reference_spec() {
        let eos = QWEN4_PLE_EOS_TOKEN_ID;
        assert_eq!(eos, 248_044);
        let mut h = Qwen4PleTokenHistory::new(eos);

        // Initial token: [t0=100, t1=eos, t2=eos]
        assert_eq!(h.advance(100), [100, eos, eos]);
        // Second token: [t0=200, t1=100, t2=eos]
        assert_eq!(h.advance(200), [200, 100, eos]);
        // Third token: [t0=300, t1=200, t2=100]
        assert_eq!(h.advance(300), [300, 200, 100]);
        // <|im_end|> (248046) does NOT trigger PLE EOS reset (only 248044 does!)
        assert_eq!(h.advance(248_046), [248_046, 300, 200]);
        assert_eq!(h.advance(400), [400, 248_046, 300]);
        // <|endoftext|> (248044) triggers reset on the FOLLOWING token's t2
        assert_eq!(h.advance(eos), [eos, 400, 248_046]);
        assert_eq!(h.advance(500), [500, eos, eos]);
        assert_eq!(h.advance(600), [600, 500, eos]);
        assert_eq!(h.advance(700), [700, 600, 500]);

        // Verify deterministic hash modulo primes for bigram (0..8) and trigram (8..16)
        let rows = qwen4_ple_ngram_rows(
            [700, 600, 500],
            &QWEN4_PLE_NGRAM_PRIMES,
            QWEN4_PLE_MULTIPLIERS_SEED_1234,
        );
        let expected_bi = (700u64 * QWEN4_PLE_MULTIPLIERS_SEED_1234[0])
            ^ (600u64 * QWEN4_PLE_MULTIPLIERS_SEED_1234[1]);
        let expected_tri = expected_bi ^ (500u64 * QWEN4_PLE_MULTIPLIERS_SEED_1234[2]);
        for i in 0..8 {
            assert_eq!(rows[i], (expected_bi % QWEN4_PLE_NGRAM_PRIMES[i] as u64) as usize);
        }
        for i in 8..16 {
            assert_eq!(rows[i], (expected_tri % QWEN4_PLE_NGRAM_PRIMES[i] as u64) as usize);
        }
    }

    #[test]
    fn dequant_q4_row_128_matches_affine_lsb_nibble_layout() {
        // Group 0: scale = 0.5 (bf16 0x3F00), bias = -1.0 (bf16 0xBF80)
        // Group 1: scale = 2.0 (bf16 0x4000), bias = 0.25 (bf16 0x3E80)
        let mut s_bytes = [0u8; 4];
        s_bytes[0..2].copy_from_slice(&0x3F00u16.to_le_bytes());
        s_bytes[2..4].copy_from_slice(&0x4000u16.to_le_bytes());
        let mut b_bytes = [0u8; 4];
        b_bytes[0..2].copy_from_slice(&0xBF80u16.to_le_bytes());
        b_bytes[2..4].copy_from_slice(&0x3E80u16.to_le_bytes());

        // Pack nibbles [0, 1, 2, 3, 4, 5, 6, 7] into word 0 and [8..15] into word 8
        let mut w_bytes = [0u8; 64];
        let w0: u32 = 0x7654_3210;
        let w8: u32 = 0xFEDC_BA98;
        w_bytes[0..4].copy_from_slice(&w0.to_le_bytes());
        w_bytes[32..36].copy_from_slice(&w8.to_le_bytes());

        let mut out = [0.0f32; 128];
        dequant_q4_row_128(&w_bytes, &s_bytes, &b_bytes, &mut out);
        for nib in 0..8 {
            let exp = (nib as f32) * 0.5 - 1.0;
            assert!((out[nib] - exp).abs() < 1e-6, "idx {nib}: got {} exp {exp}", out[nib]);
        }
        for nib in 0..8 {
            let exp = ((nib + 8) as f32) * 2.0 + 0.25;
            assert!(
                (out[64 + nib] - exp).abs() < 1e-6,
                "idx {}: got {} exp {exp}",
                64 + nib,
                out[64 + nib]
            );
        }
    }
}
