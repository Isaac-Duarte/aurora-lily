//! Tokenizer wrapper for Mistral Multimodal Embed.
//!
//! Uses `tokenizer.json` directly via the `tokenizers` crate. Its
//! `TemplateProcessing` post-processor automatically wraps every text in
//! `<s> ... </s>` (BOS = 1, EOS = 2). Text pooling reads the hidden state at
//! the first `eos_token_id` in each sequence, so [`EmbedTokenizer::encode`]
//! guarantees `eos_token_id` is present.

use std::path::Path;

use anyhow::{Context as _, Result, anyhow, ensure};

pub struct EmbedTokenizer {
    inner: tokenizers::Tokenizer,
    eos_token_id: u32,
    bos_token_id: Option<u32>,
}

impl EmbedTokenizer {
    pub fn from_dir(model_dir: &Path, eos_token_id: u32) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let inner = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        let bos_token_id = inner.token_to_id("<s>");
        Ok(Self { inner, eos_token_id, bos_token_id })
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Encodes one text into token IDs (including `<s>` and `</s>`), ensuring
    /// `eos_token_id` is present for EOS pooling.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| anyhow!("tokenizing text: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if !ids.contains(&self.eos_token_id) {
            ids.push(self.eos_token_id);
        }
        Ok(ids)
    }

    /// Validates pre-tokenized IDs from an API client, appending `eos_token_id`
    /// if missing (and prepending BOS if empty) so EOS pooling always succeeds.
    pub fn normalize_token_ids(
        &self,
        mut ids: Vec<u32>,
        vocab_size: usize,
    ) -> Result<Vec<u32>> {
        ensure!(!ids.is_empty(), "empty token id sequence");
        for &id in &ids {
            ensure!(
                (id as usize) < vocab_size,
                "token id {id} out of range (vocab_size {vocab_size})"
            );
        }
        if !ids.contains(&self.eos_token_id) {
            if let Some(bos) = self.bos_token_id
                && ids.first().copied() != Some(bos)
            {
                ids.insert(0, bos);
            }
            ids.push(self.eos_token_id);
        }
        Ok(ids)
    }

    /// Index of the first `eos_token_id` in `ids`.
    pub fn first_eos_index(&self, ids: &[u32]) -> Result<usize> {
        ids.iter().position(|&t| t == self.eos_token_id).with_context(|| {
            format!("sequence missing eos_token_id={}", self.eos_token_id)
        })
    }
}
