//! EmbeddingGemma 2's tokenizer from GGUF metadata: builds the Gemma 4 BPE
//! `tokenizers::Tokenizer` in memory and adds `bos`/`eos` matching
//! `llama-vocab.cpp`'s `tokenizer.ggml.add_bos_token` / `add_eos_token`.

use anyhow::{Context as _, Result};

use super::config::Config;
use crate::gguf::Gguf;

pub struct EmbeddingTokenizer {
    inner: tokenizers::Tokenizer,
    bos: u32,
    eos: u32,
    add_bos: bool,
    add_eos: bool,
}

impl EmbeddingTokenizer {
    /// Builds the tokenizer from a `gemma-embedding2` GGUF and its validated config.
    pub fn from_gguf(g: &Gguf, cfg: &Config) -> Result<Self> {
        let json = crate::gemma4::tokenizer::tokenizer_json(g)?;
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("building EmbeddingGemma 2 tokenizer")?;
        Ok(Self {
            inner,
            bos: cfg.bos,
            eos: cfg.eos,
            add_bos: cfg.add_bos,
            add_eos: cfg.add_eos,
        })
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
