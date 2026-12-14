use crate::profile::ModelProfile;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use studio_model::QWEN3_CODER_30B_A3B_MODEL_LINK;
use tokenizers::Tokenizer;

pub const TOKEN_ENDOFTEXT: u32 = 151_643;
pub const TOKEN_IM_START: u32 = 151_644;
pub const TOKEN_IM_END: u32 = 151_645;
pub const TOKEN_TOOL_CALL_OPEN: u32 = 151_657;
pub const TOKEN_TOOL_CALL_CLOSE: u32 = 151_658;

pub const QWEN4_TOKEN_ENDOFTEXT: u32 = 248_044;
pub const QWEN4_TOKEN_IM_START: u32 = 248_045;
pub const QWEN4_TOKEN_IM_END: u32 = 248_046;
pub const QWEN4_TOKEN_TOOL_CALL_OPEN: u32 = 248_058;
pub const QWEN4_TOKEN_TOOL_CALL_CLOSE: u32 = 248_059;
pub const QWEN4_TOKEN_TOOL_RESPONSE_OPEN: u32 = 248_066;
pub const QWEN4_TOKEN_TOOL_RESPONSE_CLOSE: u32 = 248_067;
pub const QWEN4_TOKEN_THINK_OPEN: u32 = 248_068;
pub const QWEN4_TOKEN_THINK_CLOSE: u32 = 248_069;

#[derive(Debug, Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default)]
    repetition_penalty: Option<f32>,
}

#[derive(Debug, Deserialize, Default)]
struct TextConfigMeta {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
}

#[derive(Debug, Deserialize, Default)]
struct ModelConfigMeta {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
    #[serde(default)]
    text_config: Option<TextConfigMeta>,
}

fn default_temp() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.8
}
fn default_top_k() -> usize {
    20
}
fn default_rep_penalty() -> f32 {
    1.05
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    fn extend_into(&self, dst: &mut HashSet<u32>) {
        match self {
            EosTokenIds::Single(id) => {
                dst.insert(*id);
            }
            EosTokenIds::Multiple(ids) => {
                dst.extend(ids.iter().copied());
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DefaultGenParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

const PREFIX_TOK_CACHE_CAP: usize = 8;
const PREFIX_TOK_MIN_BYTES: usize = 1024;

struct PrefixTokEntry {
    text: String,
    tokens: Vec<u32>,
    offsets: Vec<(usize, usize)>,
}

/// Model-agnostic HuggingFace BPE tokenizer loaded exclusively via a validated
/// `./models/<name>` symlink.
///
/// Populates `eos_token_ids` strictly from the model's `generation_config.json` / `config.json`
/// and detects the serving [`ModelProfile`] from `config.json`.
pub struct ModelTokenizer {
    inner: Tokenizer,
    model_name: String,
    profile: ModelProfile,
    eos_token_ids: HashSet<u32>,
    defaults: DefaultGenParams,
    prefix_cache: Mutex<VecDeque<PrefixTokEntry>>,
}

/// Backward-compatible type alias for existing Qwen3 call sites (`studio-cli`, tests).
pub type Qwen3Tokenizer = ModelTokenizer;

fn validate_model_name(model_name: &str) -> Result<()> {
    if model_name.is_empty()
        || model_name == "."
        || model_name == ".."
        || model_name.contains('/')
        || model_name.contains('\\')
        || model_name.contains('\0')
    {
        bail!(
            "invalid model name '{model_name}': must be a single directory name under ./models/"
        );
    }
    Ok(())
}

impl ModelTokenizer {
    /// Load tokenizer directly through the default Qwen3 `./models/qwen3-coder-30b-a3b-4bit` symlink.
    pub fn from_repo_root(repo_root: &Path) -> Result<Self> {
        let default_name = QWEN3_CODER_30B_A3B_MODEL_LINK
            .strip_prefix("models/")
            .unwrap_or(QWEN3_CODER_30B_A3B_MODEL_LINK);
        Self::from_model_name(repo_root, default_name)
    }

    /// Load tokenizer through a validated `./models/<model_name>` symlink relative to `repo_root`.
    ///
    /// Enforces the zero-config symlink contract and reads `eos_token_ids` strictly from the
    /// model's `generation_config.json` / `config.json`.
    pub fn from_model_name(repo_root: &Path, model_name: &str) -> Result<Self> {
        validate_model_name(model_name)?;
        let model_link = repo_root.join("models").join(model_name);
        Self::from_validated_symlink(&model_link, model_name)
    }

    fn from_validated_symlink(model_link: &Path, model_name: &str) -> Result<Self> {
        let meta = fs::symlink_metadata(model_link)
            .with_context(|| format!("missing model symlink at {}", model_link.display()))?;
        if !meta.file_type().is_symlink() {
            bail!(
                "model path '{}' must be a symlink per zero-config contract",
                model_link.display()
            );
        }
        let resolved = fs::canonicalize(model_link).with_context(|| {
            format!("model symlink '{}' is broken", model_link.display())
        })?;
        if !resolved.is_dir() {
            bail!(
                "model symlink '{}' does not resolve to a directory",
                model_link.display()
            );
        }

        let tok_path = model_link.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

        let cfg_path = model_link.join("config.json");
        let model_cfg: Option<ModelConfigMeta> = if cfg_path.exists() {
            let raw = fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed to read {}", cfg_path.display()))?;
            Some(
                serde_json::from_str(&raw)
                    .with_context(|| format!("failed to parse {}", cfg_path.display()))?,
            )
        } else {
            None
        };

        let gen_path = model_link.join("generation_config.json");
        let gen_cfg: GenerationConfig = if gen_path.exists() {
            let raw = fs::read_to_string(&gen_path)
                .with_context(|| format!("failed to read {}", gen_path.display()))?;
            serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse {}", gen_path.display()))?
        } else {
            GenerationConfig {
                eos_token_id: None,
                temperature: default_temp(),
                top_p: default_top_p(),
                top_k: default_top_k(),
                repetition_penalty: None,
            }
        };

        // Populate EOS token IDs strictly from generation_config.json / config.json.
        // Never inject hardcoded Qwen3 EOS IDs into other models (e.g., Qwen4 uses 248046/248044).
        let mut eos_token_ids = HashSet::new();
        if let Some(ref ids) = gen_cfg.eos_token_id {
            ids.extend_into(&mut eos_token_ids);
        }
        if eos_token_ids.is_empty()
            && let Some(ref cfg) = model_cfg
        {
            if let Some(ref ids) = cfg.eos_token_id {
                ids.extend_into(&mut eos_token_ids);
            }
            if let Some(ref text_cfg) = cfg.text_config
                && let Some(ref ids) = text_cfg.eos_token_id
            {
                ids.extend_into(&mut eos_token_ids);
            }
        }
        if eos_token_ids.is_empty() {
            bail!(
                "no eos_token_id found in generation_config.json or config.json for model '{model_name}'"
            );
        }

        let detected_profile = model_cfg
            .as_ref()
            .and_then(|c| {
                c.model_type
                    .as_deref()
                    .and_then(ModelProfile::from_model_type)
                    .or_else(|| {
                        c.text_config
                            .as_ref()
                            .and_then(|tc| tc.model_type.as_deref())
                            .and_then(ModelProfile::from_model_type)
                    })
            })
            .unwrap_or_else(|| ModelProfile::from_model_name(model_name));

        let repetition_penalty = gen_cfg.repetition_penalty.unwrap_or(match detected_profile {
            ModelProfile::Qwen4 => 1.0,
            ModelProfile::Qwen3Coder => default_rep_penalty(),
        });

        Ok(Self {
            inner,
            model_name: model_name.to_string(),
            profile: detected_profile,
            eos_token_ids,
            defaults: DefaultGenParams {
                temperature: gen_cfg.temperature,
                top_p: gen_cfg.top_p,
                top_k: gen_cfg.top_k,
                repetition_penalty,
            },
            prefix_cache: Mutex::new(VecDeque::with_capacity(PREFIX_TOK_CACHE_CAP)),
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn profile(&self) -> ModelProfile {
        self.profile
    }

    pub fn eos_token_ids(&self) -> &HashSet<u32> {
        &self.eos_token_ids
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn defaults(&self) -> &DefaultGenParams {
        &self.defaults
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        // HuggingFace Qwen tokenizers default to add_special_tokens=True (add_bos_token=False),
        // while recognizing added tokens like <|im_start|>, <|im_end|>, <tool_call> natively.
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Exact prefix-cached BPE encoding for multi-turn prompts and long shared prefixes.
    ///
    /// For Qwen3, reuses cached token IDs up to a proven isolated Qwen3 pre-tokenizer boundary
    /// (`\n` followed by an ASCII letter, `<`, or `/`), guaranteeing bit-for-bit identical
    /// token IDs to full `encode(text)` while cutting 32k warm-turn tokenization from ~35 ms to <0.5 ms.
    /// For other profiles whose BPE split regex has not been proven identical, serves exact-match
    /// cache hits and falls back to full `encode(text)` to guarantee bit-exact tokenization.
    pub fn encode_cached(&self, text: &str) -> Result<Vec<u32>> {
        if text.len() < PREFIX_TOK_MIN_BYTES {
            return self.encode(text);
        }

        let allow_bpe_split = self.profile.uses_qwen3_bpe_split();

        // Fast lookup: check if an existing cached prompt shares a long byte prefix.
        let hit: Option<(Vec<u32>, Vec<(usize, usize)>, usize)> = {
            let mut cache = self.prefix_cache.lock().unwrap();
            let mut best_idx = None;
            let mut best_common = 0usize;
            for (i, entry) in cache.iter().enumerate() {
                let common = common_prefix_len(entry.text.as_bytes(), text.as_bytes());
                if common > best_common {
                    best_common = common;
                    best_idx = Some(i);
                }
            }
            if let Some(idx) = best_idx {
                if best_common == text.len() && text.len() == cache[idx].text.len() {
                    // Exact match! Promote to MRU and return immediately.
                    let entry = cache.remove(idx).unwrap();
                    let ids = entry.tokens.clone();
                    cache.push_front(entry);
                    return Ok(ids);
                }
                if allow_bpe_split && best_common >= 512 {
                    let entry = &cache[idx];
                    if let Some((split_tok, byte_pos)) =
                        find_safe_bpe_split(&entry.offsets, text.as_bytes(), best_common)
                    {
                        Some((
                            entry.tokens[..split_tok].to_vec(),
                            entry.offsets[..split_tok].to_vec(),
                            byte_pos,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        let (ids, offsets) = if let Some((mut prefix_ids, mut prefix_offsets, byte_pos)) = hit {
            let tail_enc = self
                .inner
                .encode(&text[byte_pos..], false)
                .map_err(|e| anyhow::anyhow!("tokenizer tail encode error: {e}"))?;
            prefix_ids.extend_from_slice(tail_enc.get_ids());
            prefix_offsets.reserve(tail_enc.get_offsets().len());
            for &(s, e) in tail_enc.get_offsets() {
                prefix_offsets.push((s + byte_pos, e + byte_pos));
            }
            (prefix_ids, prefix_offsets)
        } else {
            let enc = self
                .inner
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("tokenizer encode error: {e}"))?;
            (enc.get_ids().to_vec(), enc.get_offsets().to_vec())
        };

        // Insert/promote in bounded LRU cache (skip caching huge > 2 MiB strings).
        if text.len() <= 2 * 1024 * 1024 {
            let mut cache = self.prefix_cache.lock().unwrap();
            if cache.len() >= PREFIX_TOK_CACHE_CAP {
                cache.pop_back();
            }
            cache.push_front(PrefixTokEntry {
                text: text.to_string(),
                tokens: ids.clone(),
                offsets,
            });
        }

        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("tokenizer decode error: {e}"))
    }

    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            pending: Vec::with_capacity(8),
            skip_special: true,
        }
    }
}

/// O(1) incremental UTF-8-safe ByteLevel BPE stream decoder.
///
/// Decodes only pending tokens (typically 1 token per step) and holds back incomplete
/// trailing multi-byte UTF-8 sequences (ending in U+FFFD) until subsequent tokens complete
/// the character.
pub struct StreamDecoder<'a> {
    tokenizer: &'a ModelTokenizer,
    pending: Vec<u32>,
    skip_special: bool,
}

fn qwen4_preserved_structural_tag(token_id: u32) -> Option<&'static str> {
    match token_id {
        QWEN4_TOKEN_THINK_OPEN => Some("<think>"),
        QWEN4_TOKEN_THINK_CLOSE => Some("</think>"),
        QWEN4_TOKEN_TOOL_CALL_OPEN => Some("<tool_call>"),
        QWEN4_TOKEN_TOOL_CALL_CLOSE => Some("</tool_call>"),
        _ => None,
    }
}

impl<'a> StreamDecoder<'a> {
    pub fn push(&mut self, token_id: u32) -> Result<String> {
        if self.tokenizer.profile() == ModelProfile::Qwen4 {
            if let Some(tag) = qwen4_preserved_structural_tag(token_id) {
                let mut out = self.flush()?;
                out.push_str(tag);
                return Ok(out);
            }
        }
        self.pending.push(token_id);
        let piece = self.tokenizer.decode(&self.pending, self.skip_special)?;
        if piece.is_empty() {
            // Skipped special token (or empty token): do not accumulate in pending.
            self.pending.clear();
            return Ok(String::new());
        }
        // A single UTF-8 scalar value is at most 4 bytes; hold incomplete trailing sequences
        // for up to 3 additional tokens so multi-byte characters split across BPE tokens
        // reassemble cleanly without ever re-decoding the full generation history.
        if piece.ends_with('\u{FFFD}') && self.pending.len() < 4 {
            return Ok(String::new());
        }
        self.pending.clear();
        Ok(piece)
    }

    pub fn flush(&mut self) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let piece = self.tokenizer.decode(&self.pending, self.skip_special)?;
        self.pending.clear();
        Ok(piece)
    }
}

fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Finds the largest token index `split_tok` (`1..offsets.len()`) whose start byte `byte_pos`
/// lies inside `1..=common_bytes` and sits at an exact isolated boundary of Qwen3's ByteLevel
/// Split regex (`\n` immediately followed by ASCII letter, `<`, or `/`).
fn find_safe_bpe_split(
    offsets: &[(usize, usize)],
    text: &[u8],
    common_bytes: usize,
) -> Option<(usize, usize)> {
    if offsets.len() < 2 || common_bytes < 2 {
        return None;
    }
    // Upper bound on token index whose start <= common_bytes.
    let mut hi = offsets.partition_point(|&(start, _)| start <= common_bytes);
    if hi > offsets.len() {
        hi = offsets.len();
    }
    // Check boundary right after the last fully-contained cached token as well.
    // Walk backward until we hit a safe `\n` + (ASCII letter | '<' | '/') token boundary.
    while hi >= 1 {
        let byte_pos = if hi < offsets.len() {
            offsets[hi].0
        } else {
            offsets[hi - 1].1
        };
        if byte_pos > 0
            && byte_pos <= common_bytes
            && byte_pos < text.len()
            && offsets[hi - 1].1 == byte_pos
            && (hi == offsets.len() || offsets[hi].0 == byte_pos)
            && text[byte_pos - 1] == b'\n'
        {
            let next = text[byte_pos];
            if next.is_ascii_alphabetic() || next == b'<' || next == b'/' {
                return Some((hi, byte_pos));
            }
        }
        hi -= 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempRepo {
        root: PathBuf,
    }

    impl TempRepo {
        fn new(label: &str) -> Self {
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "studio_serve_tok_{label}_{}_{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("models")).unwrap();
            Self { root }
        }
    }

    impl Drop for TempRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn minimal_tokenizer_json() -> &'static str {
        r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 248044, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248046, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {"hello": 0, "world": 1, "<|endoftext|>": 248044, "<|im_end|>": 248046},
    "unk_token": "hello"
  }
}"#
    }

    #[test]
    fn loads_qwen4_tokenizer_with_strict_eos_and_no_qwen3_bleed() {
        let tmp = TempRepo::new("qwen4_eos");
        let target_dir = tmp.root.join("backing_qwen4");
        fs::create_dir_all(&target_dir).unwrap();
        fs::write(target_dir.join("tokenizer.json"), minimal_tokenizer_json()).unwrap();
        fs::write(
            target_dir.join("config.json"),
            r#"{
                "model_type": "qwen4_moe",
                "eos_token_id": [248046, 248044],
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "eos_token_id": 248044,
                    "vocab_size": 248320
                }
            }"#,
        )
        .unwrap();

        let link = tmp.root.join("models").join("qwen4-35b-a3b-4bit");
        symlink(&target_dir, &link).unwrap();

        let tok = ModelTokenizer::from_model_name(&tmp.root, "qwen4-35b-a3b-4bit")
            .expect("load synthetic qwen4 tokenizer");
        assert_eq!(tok.model_name(), "qwen4-35b-a3b-4bit");
        assert_eq!(tok.profile(), ModelProfile::Qwen4);
        assert!(tok.is_eos(QWEN4_TOKEN_IM_END));
        assert!(tok.is_eos(QWEN4_TOKEN_ENDOFTEXT));
        // Critical: Qwen3 EOS IDs MUST NOT be injected into Qwen4!
        assert!(!tok.is_eos(TOKEN_IM_END));
        assert!(!tok.is_eos(TOKEN_ENDOFTEXT));
        assert_eq!(tok.eos_token_ids().len(), 2);
        assert!((tok.defaults().repetition_penalty - 1.0).abs() <= 1e-6);
    }

    #[test]
    fn rejects_non_symlink_path_traversal_and_missing_eos() {
        let tmp = TempRepo::new("validation");

        // Reject path traversal
        assert!(ModelTokenizer::from_model_name(&tmp.root, "../escape").is_err());
        assert!(ModelTokenizer::from_model_name(&tmp.root, "a/b").is_err());
        assert!(ModelTokenizer::from_model_name(&tmp.root, "").is_err());

        // Reject regular directory (not a symlink)
        let regular_dir = tmp.root.join("models").join("not-a-symlink");
        fs::create_dir_all(&regular_dir).unwrap();
        fs::write(regular_dir.join("tokenizer.json"), minimal_tokenizer_json()).unwrap();
        assert!(ModelTokenizer::from_model_name(&tmp.root, "not-a-symlink").is_err());

        // Reject broken symlink
        let broken_link = tmp.root.join("models").join("broken-model");
        symlink(tmp.root.join("does-not-exist"), &broken_link).unwrap();
        assert!(ModelTokenizer::from_model_name(&tmp.root, "broken-model").is_err());

        // Reject missing EOS in both generation_config.json and config.json
        let no_eos_dir = tmp.root.join("backing_no_eos");
        fs::create_dir_all(&no_eos_dir).unwrap();
        fs::write(no_eos_dir.join("tokenizer.json"), minimal_tokenizer_json()).unwrap();
        fs::write(no_eos_dir.join("config.json"), r#"{"model_type": "qwen4_moe"}"#).unwrap();
        let no_eos_link = tmp.root.join("models").join("no-eos-model");
        symlink(&no_eos_dir, &no_eos_link).unwrap();
        assert!(ModelTokenizer::from_model_name(&tmp.root, "no-eos-model").is_err());
    }

    #[test]
    fn encode_cached_matches_full_encode_bit_for_bit() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
        let tok = Qwen3Tokenizer::from_repo_root(repo_root).expect("load qwen3 tokenizer");
        assert_eq!(tok.model_name(), "qwen3-coder-30b-a3b-4bit");
        assert_eq!(tok.profile(), ModelProfile::Qwen3Coder);

        let mut base = String::from(
            "<|im_start|>system\nYou are a Rust systems engineer.\n<|im_end|>\n<|im_start|>user\n",
        );
        for i in 0..80 {
            base.push_str(&format!(
                "// File: crates/engine/src/mod_{i:04}.rs\npub struct Block_{i:04} {{\n    pub id: u32,\n}}\n\n"
            ));
        }

        let ids_base_exact = tok.encode(&base).unwrap();
        let ids_base_cached = tok.encode_cached(&base).unwrap();
        assert_eq!(ids_base_cached, ids_base_exact);

        // Exact repeat hit
        assert_eq!(tok.encode_cached(&base).unwrap(), ids_base_exact);

        // Continuation with trailing double newline + question (exact pattern of 32k warm benchmark)
        let cont1 = format!("{base}\n\nQuestion: Summarize PagedKvBlock in 10 bullets.\nAnswer:");
        assert_eq!(tok.encode_cached(&cont1).unwrap(), tok.encode(&cont1).unwrap());

        // Multi-turn chat continuation
        let cont2 = format!(
            "{base}<|im_end|>\n<|im_start|>assistant\nHere's the fix:\n```rust\nlet x = 1;\n```<|im_end|>\n<|im_start|>user\nNow add tests!<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(tok.encode_cached(&cont2).unwrap(), tok.encode(&cont2).unwrap());

        // Continuation mid-word / punctuation / emoji right after base
        let cont3 = format!("{base}}} 's 🚀\nlet y = 42;");
        assert_eq!(tok.encode_cached(&cont3).unwrap(), tok.encode(&cont3).unwrap());
    }

    #[test]
    fn stream_decoder_matches_full_decode_across_utf8_and_code() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
        let tok = Qwen3Tokenizer::from_repo_root(repo_root).expect("load qwen3 tokenizer");

        let samples = [
            "fn main() {\n    println!(\"hello world\");\n}\n",
            "   leading spaces\tand tabs\n  emoji: 🚀 🦀 👨‍👩‍👧‍👦 CJK: 你好世界 日本語\n",
            "<|im_start|>assistant\nHere is a diff:\n```rust\n-let x = 1;\n+let x = 2; // café naïve résumé\n```<|im_end|>",
        ];
        for text in samples {
            let ids = tok.encode(text).expect("encode sample");
            let expected = tok.decode(&ids, true).expect("full decode");
            let mut dec = tok.stream_decoder();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&dec.push(id).expect("stream push"));
            }
            streamed.push_str(&dec.flush().expect("stream flush"));
            assert_eq!(streamed, expected, "mismatch for sample: {text:?}");
        }
    }

    #[test]
    fn qwen4_stream_decoder_preserves_special_think_and_tool_tags_while_skipping_eos() {
        let tmp = TempRepo::new("qwen4_special_tags");
        let target_dir = tmp.root.join("backing_qwen4");
        fs::create_dir_all(&target_dir).unwrap();
        let tok_json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 248044, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248045, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248046, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248058, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248059, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248068, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 248069, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "thought": 0,
      "506": 1,
      "fn_body": 2,
      "<|endoftext|>": 248044,
      "<|im_start|>": 248045,
      "<|im_end|>": 248046,
      "<tool_call>": 248058,
      "</tool_call>": 248059,
      "<think>": 248068,
      "</think>": 248069
    },
    "unk_token": "thought"
  }
}"#;
        fs::write(target_dir.join("tokenizer.json"), tok_json).unwrap();
        fs::write(
            target_dir.join("config.json"),
            r#"{"model_type": "qwen4_moe", "eos_token_id": [248046, 248044]}"#,
        )
        .unwrap();
        let link = tmp.root.join("models").join("qwen4-test");
        symlink(&target_dir, &link).unwrap();

        let tok = ModelTokenizer::from_model_name(&tmp.root, "qwen4-test").expect("load qwen4");
        assert_eq!(tok.profile(), ModelProfile::Qwen4);

        let stream_ids = [
            QWEN4_TOKEN_IM_START,
            QWEN4_TOKEN_THINK_OPEN,
            0, // "thought"
            QWEN4_TOKEN_THINK_CLOSE,
            1, // "506"
            QWEN4_TOKEN_TOOL_CALL_OPEN,
            2, // "fn_body"
            QWEN4_TOKEN_TOOL_CALL_CLOSE,
            QWEN4_TOKEN_IM_END,
            QWEN4_TOKEN_ENDOFTEXT,
        ];

        // Confirm raw skip_special=true WOULD have stripped all 4 structural tags
        assert_eq!(tok.decode(&stream_ids, true).unwrap(), "thought 506 fn_body");

        // Confirm StreamDecoder preserves all 4 structural tags while still skipping control/EOS tokens
        let mut dec = tok.stream_decoder();
        let mut out = String::new();
        for &id in &stream_ids {
            out.push_str(&dec.push(id).unwrap());
        }
        out.push_str(&dec.flush().unwrap());
        assert_eq!(
            out,
            "<think>thought</think>506<tool_call>fn_body</tool_call>"
        );
    }
}
