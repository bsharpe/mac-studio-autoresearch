/// Serving model profile used to dispatch chat templates, tool-call parsing,
/// thinking-tag handling, and scheduler capabilities cleanly across architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelProfile {
    /// Qwen3-Coder-30B-A3B (`qwen3_moe`): pure full-attention MoE with XML `<function=...>`
    /// tool calling, 16-token paged KV prefix cache, and PLD/draft speculative decoding.
    Qwen3Coder,
    /// Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`): hybrid 30x Gated DeltaNet + 10x sparse
    /// full-attention MoE + PLE n-gram block. Speculative decoding is disabled in v1.
    Qwen4,
}

impl ModelProfile {
    /// Detect the serving profile from `config.json`'s `model_type` (top-level or `text_config`).
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "qwen3_moe" | "qwen3" => Some(Self::Qwen3Coder),
            "qwen4_moe" | "qwen4_moe_text" | "qwen4" => Some(Self::Qwen4),
            _ => None,
        }
    }

    /// Fallback profile detection from a `./models/<name>` symlink name.
    pub fn from_model_name(model_name: &str) -> Self {
        if model_name.to_ascii_lowercase().contains("qwen4") {
            Self::Qwen4
        } else {
            Self::Qwen3Coder
        }
    }

    /// Whether speculative decoding (PLD 6-gram + draft model) is enabled for this profile.
    #[inline]
    pub fn supports_speculative_decoding(self) -> bool {
        match self {
            Self::Qwen3Coder => true,
            // Disabled in v1: rejecting draft tokens requires rolling back 30x DeltaNet SSM
            // states, 30x DeltaNet conv1d windows, and PLE dilated conv1d + token history.
            Self::Qwen4 => false,
        }
    }

    /// Whether Qwen3's proven `\n` + (ASCII alpha | `<` | `/`) ByteLevel BPE split boundary
    /// is verified safe for incremental prefix tokenization.
    #[inline]
    pub fn uses_qwen3_bpe_split(self) -> bool {
        matches!(self, Self::Qwen3Coder)
    }
}
