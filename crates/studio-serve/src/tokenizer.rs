use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use studio_model::QWEN3_CODER_30B_A3B_MODEL_LINK;
use tokenizers::Tokenizer;

pub const TOKEN_ENDOFTEXT: u32 = 151_643;
pub const TOKEN_IM_START: u32 = 151_644;
pub const TOKEN_IM_END: u32 = 151_645;
pub const TOKEN_TOOL_CALL_OPEN: u32 = 151_657;
pub const TOKEN_TOOL_CALL_CLOSE: u32 = 151_658;

#[derive(Debug, Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    eos_token_id: EosTokenIds,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_rep_penalty")]
    repetition_penalty: f32,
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

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl Default for EosTokenIds {
    fn default() -> Self {
        Self::Multiple(vec![TOKEN_IM_END, TOKEN_ENDOFTEXT])
    }
}

#[derive(Debug, Clone)]
pub struct DefaultGenParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

pub struct Qwen3Tokenizer {
    inner: Tokenizer,
    eos_token_ids: HashSet<u32>,
    defaults: DefaultGenParams,
}

impl Qwen3Tokenizer {
    /// Load tokenizer directly through the mandatory `./models/qwen3-coder-30b-a3b-4bit` symlink.
    pub fn from_repo_root(repo_root: &Path) -> Result<Self> {
        let model_link = repo_root.join(QWEN3_CODER_30B_A3B_MODEL_LINK);
        let meta = fs::symlink_metadata(&model_link)
            .with_context(|| format!("missing model symlink at {}", model_link.display()))?;
        if !meta.file_type().is_symlink() {
            bail!(
                "model path '{}' must be a symlink per zero-config contract",
                model_link.display()
            );
        }

        let tok_path = model_link.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

        let gen_path = model_link.join("generation_config.json");
        let gen_cfg: GenerationConfig = if gen_path.exists() {
            let raw = fs::read_to_string(&gen_path)
                .with_context(|| format!("failed to read {}", gen_path.display()))?;
            serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse {}", gen_path.display()))?
        } else {
            GenerationConfig {
                eos_token_id: EosTokenIds::default(),
                temperature: default_temp(),
                top_p: default_top_p(),
                top_k: default_top_k(),
                repetition_penalty: default_rep_penalty(),
            }
        };

        let mut eos_token_ids = HashSet::new();
        match gen_cfg.eos_token_id {
            EosTokenIds::Single(id) => {
                eos_token_ids.insert(id);
            }
            EosTokenIds::Multiple(ids) => {
                for id in ids {
                    eos_token_ids.insert(id);
                }
            }
        }
        // Always include standard Qwen3 stop tokens.
        eos_token_ids.insert(TOKEN_IM_END);
        eos_token_ids.insert(TOKEN_ENDOFTEXT);

        Ok(Self {
            inner,
            eos_token_ids,
            defaults: DefaultGenParams {
                temperature: gen_cfg.temperature,
                top_p: gen_cfg.top_p,
                top_k: gen_cfg.top_k,
                repetition_penalty: gen_cfg.repetition_penalty,
            },
        })
    }

    pub fn defaults(&self) -> &DefaultGenParams {
        &self.defaults
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        // HuggingFace Qwen2Tokenizer defaults to add_special_tokens=True (add_bos_token=False),
        // while recognizing added tokens like <|im_start|>, <|im_end|>, <tool_call> natively.
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("tokenizer decode error: {e}"))
    }

    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            tokens: Vec::new(),
            emitted_bytes: 0,
            skip_special: true,
        }
    }
}

/// Incremental UTF-8-safe BPE stream decoder.
///
/// Decodes the accumulated token sequence and only flushes complete UTF-8 prefixes
/// (holding back any trailing U+FFFD replacement bytes until subsequent tokens complete
/// the multi-byte character).
pub struct StreamDecoder<'a> {
    tokenizer: &'a Qwen3Tokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
    skip_special: bool,
}

impl<'a> StreamDecoder<'a> {
    pub fn push(&mut self, token_id: u32) -> Result<String> {
        self.tokens.push(token_id);
        let full = self.tokenizer.decode(&self.tokens, self.skip_special)?;
        if full.len() <= self.emitted_bytes {
            return Ok(String::new());
        }
        let tail = &full[self.emitted_bytes..];
        if tail.contains('\u{FFFD}') {
            // Incomplete multi-byte UTF-8 sequence split across BPE tokens; wait for next token.
            return Ok(String::new());
        }
        let delta = tail.to_string();
        self.emitted_bytes = full.len();
        Ok(delta)
    }

    pub fn flush(&mut self) -> Result<String> {
        let full = self.tokenizer.decode(&self.tokens, self.skip_special)?;
        if full.len() <= self.emitted_bytes {
            return Ok(String::new());
        }
        let delta = full[self.emitted_bytes..].to_string();
        self.emitted_bytes = full.len();
        Ok(delta)
    }
}
