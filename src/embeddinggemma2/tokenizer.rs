//! EmbeddingGemma 2's tokenizer from GGUF metadata: builds the Gemma 4 BPE
//! `tokenizers::Tokenizer` in memory, adds `bos`/`eos` matching `llama-vocab.cpp`,
//! and resolves the multimodal wrapper/placeholder token IDs.

use anyhow::{Context as _, Result};

use super::config::Config;
use crate::gguf::Gguf;

/// Multimodal wrapper and placeholder token IDs resolved from the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultimodalTokens {
    pub boi: u32,
    pub eoi: u32,
    pub boa: u32,
    pub eoa: u32,
    pub image: u32,
    pub audio: u32,
    pub video: u32,
}

impl Default for MultimodalTokens {
    fn default() -> Self {
        Self {
            boi: 255_999,
            eoi: 258_882,
            boa: 256_000,
            eoa: 258_883,
            image: 258_880,
            audio: 258_881,
            video: 258_884,
        }
    }
}

pub struct EmbeddingTokenizer {
    inner: tokenizers::Tokenizer,
    bos: u32,
    eos: u32,
    add_bos: bool,
    add_eos: bool,
    mm: MultimodalTokens,
}

impl EmbeddingTokenizer {
    /// Builds the tokenizer from a `gemma-embedding2` GGUF and its validated config.
    pub fn from_gguf(g: &Gguf, cfg: &Config) -> Result<Self> {
        let json = crate::gemma4::tokenizer::tokenizer_json(g)?;
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("building EmbeddingGemma 2 tokenizer")?;
        let d = MultimodalTokens::default();
        let mm = MultimodalTokens {
            boi: inner.token_to_id("<|image>").unwrap_or(d.boi),
            eoi: inner.token_to_id("<image|>").unwrap_or(d.eoi),
            boa: inner.token_to_id("<|audio>").unwrap_or(d.boa),
            eoa: inner.token_to_id("<audio|>").unwrap_or(d.eoa),
            image: inner.token_to_id("<|image|>").unwrap_or(d.image),
            audio: inner.token_to_id("<|audio|>").unwrap_or(d.audio),
            video: inner.token_to_id("<|video|>").unwrap_or(d.video),
        };
        Ok(Self {
            inner,
            bos: cfg.bos,
            eos: cfg.eos,
            add_bos: cfg.add_bos,
            add_eos: cfg.add_eos,
            mm,
        })
    }

    pub fn bos(&self) -> u32 {
        self.bos
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    pub fn add_eos(&self) -> bool {
        self.add_eos
    }

    pub fn mm_tokens(&self) -> MultimodalTokens {
        self.mm
    }

    /// Encodes a text fragment without inserting `bos` or `eos`.
    pub fn encode_raw(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("tokenizing embedding input")?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encodes `text` for embedding inference, matching `llama_tokenize` with
    /// `add_special = true, parse_special = false` (or `add_bos` / `add_eos`).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("tokenizing embedding input")?;
        let raw = encoding.get_ids();
        let mut ids = Vec::with_capacity(raw.len() + 2);
        // Match llama-vocab.cpp: prepend BOS if configured and not already leading.
        if self.add_bos && raw.first().copied() != Some(self.bos) {
            ids.push(self.bos);
        }
        ids.extend_from_slice(raw);
        if self.add_eos && ids.last().copied() != Some(self.eos) {
            ids.push(self.eos);
        }
        Ok(ids)
    }

    /// Builds a dummy `tokenizer.json`-backed tokenizer for server `Shared` state
    /// when serving an embedding model (which has no chat template).
    pub fn minimal_chat_tokenizer_from_gguf(
        g: &Gguf,
    ) -> Result<crate::tokenizer::Tokenizer> {
        let json = crate::gemma4::tokenizer::tokenizer_json(g)?;
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("building GGUF tokenizer")?;
        crate::tokenizer::Tokenizer::from_parts_plain(inner)
    }
}
