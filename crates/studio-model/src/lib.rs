pub mod qwen4;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

pub use qwen4::{
    QWEN4_DELTANET_SSM_BYTES_PER_SEQ, QWEN4_FULL_HEAD_DIM, QWEN4_FULL_KV_HEADS,
    QWEN4_FULL_Q_HEADS, QWEN4_HC_COUNT, QWEN4_HC_DIM, QWEN4_HC_LOWRANK, QWEN4_HIDDEN_SIZE,
    QWEN4_INDEXER_BUDGET, QWEN4_INDEXER_CACHE_BYTES_PER_TOKEN_BF16, QWEN4_INDEXER_COMPRESS_RATIO,
    QWEN4_INDEXER_HEAD_DIM, QWEN4_INDEXER_KV_HEADS, QWEN4_INDEXER_N_HEADS,
    QWEN4_KV_BYTES_PER_TOKEN_FP16, QWEN4_LINEAR_CONV_KERNEL, QWEN4_LINEAR_K_HEAD_DIM,
    QWEN4_LINEAR_K_HEADS, QWEN4_LINEAR_V_HEAD_DIM, QWEN4_LINEAR_V_HEADS,
    QWEN4_MAX_CONTEXT_SUPPORTED,
    QWEN4_MOE_INTERMEDIATE_SIZE, QWEN4_NUM_EXPERTS, QWEN4_NUM_FULL_LAYERS, QWEN4_NUM_LAYERS,
    QWEN4_NUM_LINEAR_LAYERS, QWEN4_PLE_CONV_DILATION, QWEN4_PLE_CONV_KERNEL,
    QWEN4_PLE_DEFAULT_SEED, QWEN4_PLE_EMBED_DIM, QWEN4_PLE_EOS_TOKEN_ID, QWEN4_PLE_HEAD_DIM,
    QWEN4_PLE_MULTIPLIERS_SEED_1234, QWEN4_PLE_NGRAM_PRIMES, QWEN4_PLE_NGRAM_TABLES,
    QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE, QWEN4_TOP_K, QWEN4_VOCAB_SIZE, Qwen4LayerType,
    Qwen4MappedCheckpoint, Qwen4MemoryBudget, Qwen4ModelInspection, Qwen4MoeConfig,
    Qwen4PleNgramTableMeta, Qwen4PleTokenHistory, Qwen4QuantizationConfig, Qwen4RopeParameters,
    Qwen4SchemaSummary, Qwen4TextConfig, compute_qwen4_memory_budget, dequant_q4_row_128,
    is_qwen4_active_gpu_tensor, is_qwen4_ple_ngram_tensor, is_qwen4_vision_tensor,
    qwen4_ple_ngram_rows, validate_qwen4_contract, validate_qwen4_text_schema,
};

pub const DEFAULT_MODEL_NAME: &str = "qwen3-coder-30b-a3b-4bit";
pub const QWEN3_CODER_30B_A3B_MODEL_LINK: &str = "models/qwen3-coder-30b-a3b-4bit";
pub const QWEN3_DRAFT_0_6B_MODEL_LINK: &str = "models/qwen3-0.6b-4bit";
pub const QWEN4_35B_A3B_MODEL_NAME: &str = "qwen4-35b-a3b-4bit";
pub const MIN_CONTEXT_FLOOR: usize = 131_072;
pub const MAX_CONTEXT_SUPPORTED: usize = 262_144;
pub const PEAK_UNIFIED_BW_GBPS: f64 = 546.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Qwen3Moe,
    Qwen4Moe,
}

/// Validates that a `--model <name>` argument is a single symlink name directly under `./models/`
/// (no path separators, no `.` or `..`, no empty string).
pub fn validate_model_name(model_name: &str) -> Result<(), ModelError> {
    if model_name.is_empty()
        || model_name == "."
        || model_name == ".."
        || model_name.contains('/')
        || model_name.contains('\\')
        || model_name.contains('\0')
    {
        return Err(ModelError::InvalidModelName(model_name.to_string()));
    }
    Ok(())
}

/// Resolves `./models/<model_name>` relative to `repo_root`, strictly enforcing the zero-config
/// symlink-only contract (must exist, must be a symlink, and must resolve to a directory).
pub fn resolve_model_symlink(
    repo_root: &Path,
    model_name: &str,
) -> Result<(PathBuf, PathBuf), ModelError> {
    validate_model_name(model_name)?;
    let link_path = repo_root.join("models").join(model_name);
    let meta =
        fs::symlink_metadata(&link_path).map_err(|_| ModelError::Missing(link_path.clone()))?;
    if !meta.file_type().is_symlink() {
        return Err(ModelError::NotASymlink(link_path));
    }
    let resolved_path =
        fs::canonicalize(&link_path).map_err(|_| ModelError::BrokenSymlink(link_path.clone()))?;
    if !resolved_path.is_dir() {
        return Err(ModelError::BrokenSymlink(link_path));
    }
    Ok((link_path, resolved_path))
}

#[derive(Debug, Deserialize)]
struct ModelTypeProbe {
    model_type: String,
}

/// Inspects `./models/<model_name>/config.json` to determine whether the checkpoint is Qwen3-MoE
/// or Qwen4-MoE, enforcing the symlink-only contract first.
pub fn detect_model_family(
    repo_root: &Path,
    model_name: &str,
) -> Result<ModelFamily, ModelError> {
    let (link_path, _) = resolve_model_symlink(repo_root, model_name)?;
    let cfg_path = link_path.join("config.json");
    let cfg_raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::Io {
        path: cfg_path.clone(),
        source,
    })?;
    let probe: ModelTypeProbe =
        serde_json::from_str(&cfg_raw).map_err(|source| ModelError::Json {
            path: cfg_path.clone(),
            source,
        })?;
    match probe.model_type.as_str() {
        "qwen3_moe" => Ok(ModelFamily::Qwen3Moe),
        "qwen4_moe" | "qwen4_moe_text" => Ok(ModelFamily::Qwen4Moe),
        other => Err(ModelError::ContractViolation(format!(
            "unsupported model_type '{other}' in '{}'; expected 'qwen3_moe' or 'qwen4_moe'",
            cfg_path.display()
        ))),
    }
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("invalid model name '{0}'; pass a single symlink name under ./models/<name> (no paths)")]
    InvalidModelName(String),
    #[error("model path '{0}' does not exist; create the required symlink (see models/README.md)")]
    Missing(PathBuf),
    #[error("model path '{0}' must be a symlink, not a regular directory or file")]
    NotASymlink(PathBuf),
    #[error("model symlink '{0}' is broken or does not resolve to a directory")]
    BrokenSymlink(PathBuf),
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in '{path}': {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("incompatible checkpoint contract: {0}")]
    ContractViolation(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3MoeConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub use_qk_norm: bool,
    pub norm_topk_prob: bool,
    pub tie_word_embeddings: bool,
    pub quantization: QuantizationConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QuantizationConfig {
    pub group_size: usize,
    pub bits: usize,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SafetensorsIndex {
    pub(crate) weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct MappedShard {
    pub filename: String,
    pub mmap: Mmap,
    pub data_start: usize,
    pub tensors: BTreeMap<String, TensorMeta>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryBudget {
    pub weight_bytes: u64,
    pub weight_gib: f64,
    pub kv_bytes_per_token_fp16: usize,
    pub kv_128k_gib: f64,
    pub kv_256k_gib: f64,
    pub total_128k_gib: f64,
    pub total_256k_gib: f64,
    pub active_decode_weight_bytes_per_token: u64,
    pub active_decode_weight_gb_per_token: f64,
    pub roofline_short_decode_tps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInspection {
    pub symlink_path: String,
    pub resolved_snapshot: String,
    pub config: Qwen3MoeConfig,
    pub shard_count: usize,
    pub tensor_count: usize,
    pub mmap_load_ms: f64,
    pub memory_budget: MemoryBudget,
    pub context_floor: usize,
    pub context_max: usize,
    pub kv_precision: String,
}

pub struct Qwen3MappedCheckpoint {
    pub model_name: String,
    pub symlink_path: PathBuf,
    pub resolved_path: PathBuf,
    pub config: Qwen3MoeConfig,
    pub shards: Vec<MappedShard>,
    pub mmap_load_ms: f64,
}

impl Qwen3MappedCheckpoint {
    /// Opens and validates `./models/qwen3-coder-30b-a3b-4bit` relative to `repo_root`.
    pub fn open_from_repo_root(repo_root: &Path) -> Result<Self, ModelError> {
        Self::open_model_from_repo_root(repo_root, DEFAULT_MODEL_NAME)
    }

    /// Opens and validates `./models/<model_name>` relative to `repo_root` as a Qwen3-MoE checkpoint.
    pub fn open_model_from_repo_root(
        repo_root: &Path,
        model_name: &str,
    ) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let (link_path, resolved_path) = resolve_model_symlink(repo_root, model_name)?;

        let cfg_path = link_path.join("config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::Io {
            path: cfg_path.clone(),
            source,
        })?;
        let config: Qwen3MoeConfig =
            serde_json::from_str(&cfg_raw).map_err(|source| ModelError::Json {
                path: cfg_path.clone(),
                source,
            })?;
        validate_qwen3_contract(&config)?;

        let idx_path = link_path.join("model.safetensors.index.json");
        let idx_raw = fs::read_to_string(&idx_path).map_err(|source| ModelError::Io {
            path: idx_path.clone(),
            source,
        })?;
        let index: SafetensorsIndex =
            serde_json::from_str(&idx_raw).map_err(|source| ModelError::Json {
                path: idx_path.clone(),
                source,
            })?;

        let mut shard_names: Vec<String> = index.weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();
        if shard_names.is_empty() {
            return Err(ModelError::ContractViolation(
                "model.safetensors.index.json lists zero shards".into(),
            ));
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut total_mapped_tensors = 0usize;

        for name in shard_names {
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
            total_mapped_tensors += tensors.len();
            shards.push(MappedShard {
                filename: name,
                mmap,
                data_start,
                tensors,
            });
        }

        if total_mapped_tensors != index.weight_map.len() {
            return Err(ModelError::ContractViolation(format!(
                "index lists {} tensors, but shards contain {}",
                index.weight_map.len(),
                total_mapped_tensors
            )));
        }

        // Verify critical layer 0 + global tensor shapes match MLX 4-bit / 8-bit router schema.
        let has_tensor = |name: &str| shards.iter().any(|s| s.tensors.contains_key(name));
        for required in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.0.mlp.switch_mlp.up_proj.weight",
            "model.layers.0.mlp.switch_mlp.down_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
        ] {
            if !has_tensor(required) {
                return Err(ModelError::ContractViolation(format!(
                    "missing required tensor '{required}'"
                )));
            }
        }

        let mmap_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            model_name: model_name.to_string(),
            symlink_path: link_path,
            resolved_path,
            config,
            shards,
            mmap_load_ms,
        })
    }

    pub fn memory_budget(&self) -> MemoryBudget {
        let weight_bytes: u64 = self.shards.iter().map(|s| s.mmap.len() as u64).sum();
        let weight_gib = (weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);

        // Strict 16-bit (FP16/BF16) KV cache: 2 (K+V) * 2 bytes * layers * kv_heads * head_dim
        let kv_bytes_per_token_fp16 = 2
            * 2
            * self.config.num_hidden_layers
            * self.config.num_key_value_heads
            * self.config.head_dim;

        let kv_128k_gib =
            (kv_bytes_per_token_fp16 as f64 * MIN_CONTEXT_FLOOR as f64) / (1024.0 * 1024.0 * 1024.0);
        let kv_256k_gib = (kv_bytes_per_token_fp16 as f64 * MAX_CONTEXT_SUPPORTED as f64)
            / (1024.0 * 1024.0 * 1024.0);

        // Exact active bytes read per C=1 decode token (4-bit weights + BF16 scales/biases per 64 + 8-bit router):
        // Bytes per param for 4-bit group_size=64 with BF16 scale + BF16 bias: 0.5 + (4.0 / 64.0) = 0.5625 B/param
        // Bytes per param for 8-bit group_size=64 with BF16 scale + BF16 bias: 1.0 + (4.0 / 64.0) = 1.0625 B/param
        let h = self.config.hidden_size as f64;
        let q_dim = (self.config.num_attention_heads * self.config.head_dim) as f64;
        let kv_dim = (self.config.num_key_value_heads * self.config.head_dim) as f64;
        let attn_params = q_dim * h + kv_dim * h + kv_dim * h + h * q_dim;
        let active_moe_params =
            (self.config.num_experts_per_tok as f64) * 3.0 * h * (self.config.moe_intermediate_size as f64);
        let router_params = (self.config.num_experts as f64) * h;
        let lm_head_params = (self.config.vocab_size as f64) * h;

        let per_layer_bytes =
            (attn_params + active_moe_params) * 0.5625 + router_params * 1.0625;
        let active_bytes =
            (per_layer_bytes * (self.config.num_hidden_layers as f64) + lm_head_params * 0.5625) as u64;
        let active_gb = (active_bytes as f64) / 1e9;

        MemoryBudget {
            weight_bytes,
            weight_gib,
            kv_bytes_per_token_fp16,
            kv_128k_gib,
            kv_256k_gib,
            total_128k_gib: weight_gib + kv_128k_gib,
            total_256k_gib: weight_gib + kv_256k_gib,
            active_decode_weight_bytes_per_token: active_bytes,
            active_decode_weight_gb_per_token: active_gb,
            roofline_short_decode_tps: PEAK_UNIFIED_BW_GBPS / active_gb,
        }
    }

    pub fn inspection(&self) -> ModelInspection {
        let tensor_count = self.shards.iter().map(|s| s.tensors.len()).sum();
        let resolved_snapshot = self
            .resolved_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".into());

        ModelInspection {
            symlink_path: format!("models/{}", self.model_name),
            resolved_snapshot,
            config: self.config.clone(),
            shard_count: self.shards.len(),
            tensor_count,
            mmap_load_ms: self.mmap_load_ms,
            memory_budget: self.memory_budget(),
            context_floor: MIN_CONTEXT_FLOOR,
            context_max: MAX_CONTEXT_SUPPORTED,
            kv_precision: "FP16/BF16 (strict 16-bit unquantized)".to_string(),
        }
    }
}

fn default_tie_word_embeddings() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Qwen3DenseConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    pub quantization: QuantizationConfig,
}

pub struct Qwen3DenseMappedCheckpoint {
    pub symlink_path: PathBuf,
    pub resolved_path: PathBuf,
    pub config: Qwen3DenseConfig,
    pub shards: Vec<MappedShard>,
    pub mmap_load_ms: f64,
}

impl Qwen3DenseMappedCheckpoint {
    /// Opens and validates the optional `./models/qwen3-0.6b-4bit` draft-model symlink relative to
    /// `repo_root`. Returns `Ok(None)` with zero overhead when the optional symlink is absent;
    /// fails loudly if present but invalid/broken/non-symlink or incompatible with `Qwen3-0.6B` 4-bit.
    pub fn open_optional_draft_from_repo_root(repo_root: &Path) -> Result<Option<Self>, ModelError> {
        let link_path = repo_root.join(QWEN3_DRAFT_0_6B_MODEL_LINK);
        let meta = match fs::symlink_metadata(&link_path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => {
                return Err(ModelError::Io {
                    path: link_path,
                    source,
                });
            }
        };
        if !meta.file_type().is_symlink() {
            return Err(ModelError::NotASymlink(link_path));
        }
        let resolved_path =
            fs::canonicalize(&link_path).map_err(|_| ModelError::BrokenSymlink(link_path.clone()))?;
        if !resolved_path.is_dir() {
            return Err(ModelError::BrokenSymlink(link_path));
        }

        let t0 = Instant::now();
        let cfg_path = link_path.join("config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::Io {
            path: cfg_path.clone(),
            source,
        })?;
        let config: Qwen3DenseConfig =
            serde_json::from_str(&cfg_raw).map_err(|source| ModelError::Json {
                path: cfg_path.clone(),
                source,
            })?;
        validate_qwen3_draft_contract(&config)?;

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
                    "draft model.safetensors.index.json lists zero shards".into(),
                ));
            }
            (names, Some(index.weight_map.len()))
        } else {
            let single = link_path.join("model.safetensors");
            if !single.exists() {
                return Err(ModelError::ContractViolation(
                    "draft checkpoint missing both model.safetensors.index.json and model.safetensors"
                        .into(),
                ));
            }
            (vec!["model.safetensors".to_string()], None)
        };

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut total_mapped_tensors = 0usize;
        for name in shard_names {
            let shard_path = link_path.join(&name);
            let file = File::open(&shard_path).map_err(|source| ModelError::Io {
                path: shard_path.clone(),
                source,
            })?;
            let mmap = unsafe {
                Mmap::map(&file).map_err(|source| ModelError::Io {
                    path: shard_path.clone(),
                    source,
                })?
            };
            let (data_start, tensors) = parse_safetensors_header(&shard_path, &mmap)?;
            total_mapped_tensors += tensors.len();
            shards.push(MappedShard {
                filename: name,
                mmap,
                data_start,
                tensors,
            });
        }

        if let Some(exp) = expected_tensors
            && total_mapped_tensors != exp
        {
            return Err(ModelError::ContractViolation(format!(
                "draft index lists {exp} tensors, but shards contain {total_mapped_tensors}"
            )));
        }

        let has_tensor = |name: &str| shards.iter().any(|s| s.tensors.contains_key(name));
        for required in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            if !has_tensor(required) {
                return Err(ModelError::ContractViolation(format!(
                    "draft checkpoint missing required tensor '{required}'"
                )));
            }
        }

        Ok(Some(Self {
            symlink_path: link_path,
            resolved_path,
            config,
            shards,
            mmap_load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

fn validate_qwen3_draft_contract(cfg: &Qwen3DenseConfig) -> Result<(), ModelError> {
    if cfg.model_type != "qwen3" {
        return Err(ModelError::ContractViolation(format!(
            "draft model expected model_type 'qwen3', got '{}'",
            cfg.model_type
        )));
    }
    if cfg.quantization.bits != 4 || cfg.quantization.group_size != 64 {
        return Err(ModelError::ContractViolation(format!(
            "draft model expected MLX 4-bit group_size=64, got bits={} group_size={}",
            cfg.quantization.bits, cfg.quantization.group_size
        )));
    }
    if cfg.vocab_size != 151_936 {
        return Err(ModelError::ContractViolation(format!(
            "draft model vocab_size={} does not match target Qwen3 vocab_size=151936",
            cfg.vocab_size
        )));
    }
    if cfg.hidden_size != 1024
        || cfg.intermediate_size != 3072
        || cfg.num_hidden_layers != 28
        || cfg.num_attention_heads != 16
        || cfg.num_key_value_heads != 8
        || cfg.head_dim != 128
    {
        return Err(ModelError::ContractViolation(format!(
            "draft model expects Qwen3-0.6B dims (L=28,H=1024,I=3072,Q=16,KV=8,D=128), got L={},H={},I={},Q={},KV={},D={}",
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim
        )));
    }
    Ok(())
}

fn validate_qwen3_contract(cfg: &Qwen3MoeConfig) -> Result<(), ModelError> {
    if cfg.model_type != "qwen3_moe" {
        return Err(ModelError::ContractViolation(format!(
            "expected model_type 'qwen3_moe', got '{}'",
            cfg.model_type
        )));
    }
    if cfg.quantization.bits != 4 || cfg.quantization.group_size != 64 {
        return Err(ModelError::ContractViolation(format!(
            "expected MLX 4-bit group_size=64, got bits={} group_size={}",
            cfg.quantization.bits, cfg.quantization.group_size
        )));
    }
    if cfg.max_position_embeddings < MIN_CONTEXT_FLOOR {
        return Err(ModelError::ContractViolation(format!(
            "checkpoint max_position_embeddings={} is below floor {}",
            cfg.max_position_embeddings, MIN_CONTEXT_FLOOR
        )));
    }
    if !cfg.use_qk_norm {
        return Err(ModelError::ContractViolation(
            "expected Qwen3 use_qk_norm=true".into(),
        ));
    }
    Ok(())
}

pub(crate) fn parse_safetensors_header(
    shard_path: &Path,
    mmap: &Mmap,
) -> Result<(usize, BTreeMap<String, TensorMeta>), ModelError> {
    if mmap.len() < 8 {
        return Err(ModelError::ContractViolation(format!(
            "safetensors shard '{}' truncated (<8 bytes)",
            shard_path.display()
        )));
    }
    let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        ModelError::ContractViolation(format!(
            "safetensors header length overflow in '{}'",
            shard_path.display()
        ))
    })?;
    if data_start > mmap.len() {
        return Err(ModelError::ContractViolation(format!(
            "safetensors header exceeds file length in '{}'",
            shard_path.display()
        )));
    }

    let raw_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&mmap[8..data_start]).map_err(|source| ModelError::Json {
            path: shard_path.to_path_buf(),
            source,
        })?;

    let payload_len = mmap.len() - data_start;
    let mut tensors = BTreeMap::new();
    for (k, v) in raw_map {
        if k == "__metadata__" {
            continue;
        }
        let meta: TensorMeta = serde_json::from_value(v).map_err(|source| ModelError::Json {
            path: shard_path.to_path_buf(),
            source,
        })?;
        if meta.data_offsets[0] > meta.data_offsets[1] || meta.data_offsets[1] > payload_len {
            return Err(ModelError::ContractViolation(format!(
                "tensor '{k}' offsets {:?} out of bounds (payload_len={payload_len})",
                meta.data_offsets
            )));
        }
        tensors.insert(k, meta);
    }

    Ok((data_start, tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_and_validates_qwen3_symlink_and_kv_budget() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let ckpt = Qwen3MappedCheckpoint::open_from_repo_root(repo_root)
            .expect("failed to open ./models/qwen3-coder-30b-a3b-4bit");
        let info = ckpt.inspection();

        assert_eq!(info.shard_count, 4);
        assert_eq!(info.tensor_count, 1351);
        assert_eq!(info.config.num_hidden_layers, 48);
        assert_eq!(info.config.num_experts, 128);
        assert_eq!(info.config.num_experts_per_tok, 8);
        assert_eq!(info.memory_budget.kv_bytes_per_token_fp16, 98_304); // 96 KiB/tok
        assert!(info.memory_budget.total_128k_gib < 32.0);
        assert!(info.memory_budget.total_256k_gib < 44.0);
    }

    #[test]
    fn rejects_missing_model_link() {
        let bogus = Path::new("/tmp/nonexistent-studio-repo-root-xyz");
        let err = Qwen3MappedCheckpoint::open_from_repo_root(bogus).err().unwrap();
        assert!(matches!(err, ModelError::Missing(_)));
    }

    #[test]
    fn optional_draft_returns_none_when_absent_and_validates_contract() {
        let bogus = Path::new("/tmp/nonexistent-studio-repo-root-xyz");
        let draft = Qwen3DenseMappedCheckpoint::open_optional_draft_from_repo_root(bogus)
            .expect("missing optional draft should return Ok(None)");
        assert!(draft.is_none());

        let valid_cfg = Qwen3DenseConfig {
            architectures: vec!["Qwen3ForCausalLM".into()],
            model_type: "qwen3".into(),
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            max_position_embeddings: 40_960,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
            quantization: QuantizationConfig {
                group_size: 64,
                bits: 4,
            },
        };
        assert!(validate_qwen3_draft_contract(&valid_cfg).is_ok());

        let mut bad_vocab = valid_cfg.clone();
        bad_vocab.vocab_size = 32_000;
        assert!(matches!(
            validate_qwen3_draft_contract(&bad_vocab),
            Err(ModelError::ContractViolation(_))
        ));
    }

    #[test]
    fn rejects_invalid_model_names_and_non_symlinks() {
        for bad in ["", ".", "..", "a/b", "../models/x", "/tmp/model", "foo\\bar"] {
            assert!(
                matches!(validate_model_name(bad), Err(ModelError::InvalidModelName(_))),
                "expected InvalidModelName for '{bad}'"
            );
        }
        assert!(validate_model_name("qwen4-35b-a3b-4bit").is_ok());

        // Non-symlink regular directory under ./models/<name> must be rejected
        let tmp = std::env::temp_dir().join(format!("studio_model_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("models/not-a-symlink")).unwrap();
        let err = resolve_model_symlink(&tmp, "not-a-symlink").unwrap_err();
        assert!(matches!(err, ModelError::NotASymlink(_)));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn detects_qwen3_family_for_default_symlink() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        assert_eq!(
            detect_model_family(repo_root, DEFAULT_MODEL_NAME).unwrap(),
            ModelFamily::Qwen3Moe
        );
    }
}
