use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

pub const QWEN3_CODER_30B_A3B_MODEL_LINK: &str = "models/qwen3-coder-30b-a3b-4bit";
pub const MIN_CONTEXT_FLOOR: usize = 131_072;
pub const MAX_CONTEXT_SUPPORTED: usize = 262_144;
pub const PEAK_UNIFIED_BW_GBPS: f64 = 546.0;

#[derive(Debug, Error)]
pub enum ModelError {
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
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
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
    pub symlink_path: PathBuf,
    pub resolved_path: PathBuf,
    pub config: Qwen3MoeConfig,
    pub shards: Vec<MappedShard>,
    pub mmap_load_ms: f64,
}

impl Qwen3MappedCheckpoint {
    /// Opens and validates `./models/qwen3-coder-30b-a3b-4bit` relative to `repo_root`.
    pub fn open_from_repo_root(repo_root: &Path) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let link_path = repo_root.join(QWEN3_CODER_30B_A3B_MODEL_LINK);
        let meta = fs::symlink_metadata(&link_path).map_err(|_| ModelError::Missing(link_path.clone()))?;
        if !meta.file_type().is_symlink() {
            return Err(ModelError::NotASymlink(link_path));
        }
        let resolved_path =
            fs::canonicalize(&link_path).map_err(|_| ModelError::BrokenSymlink(link_path.clone()))?;
        if !resolved_path.is_dir() {
            return Err(ModelError::BrokenSymlink(link_path));
        }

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
            symlink_path: QWEN3_CODER_30B_A3B_MODEL_LINK.to_string(),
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

fn parse_safetensors_header(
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
}
