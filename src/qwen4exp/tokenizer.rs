//! Qwen3.8-Flash-Next and Qwen4-35B-A3B tokenizer and chat template from a
//! GGUF's metadata: byte-level BPE with either the `qwen35` pre-tokenizer
//! (Qwen3.8: NFC normalization, standard BPE merges) or `qwen4` (Qwen4: no
//! normalization, tiktoken-style `ignore_merges: true`), and the template
//! without transformers' `{% generation %}` / `{% endgeneration %}` tags.

use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};

use crate::gguf::Gguf;

fn vocab_size(g: &Gguf) -> Result<usize> {
    if let Ok(v) = g.u64(&format!("{}.vocab_size", super::gguf::ARCH)) {
        return Ok(v as usize);
    }
    match g.get("tokenizer.ggml.tokens") {
        Some(crate::gguf::Value::Array(v)) => Ok(v.len()),
        _ => bail!(
            "GGUF metadata {}.vocab_size and tokenizer.ggml.tokens both missing",
            super::gguf::ARCH
        ),
    }
}

/// The `tokenizer.json` of the file's vocabulary.
pub fn tokenizer_json(g: &Gguf) -> Result<String> {
    let vocab = vocab_size(g)?;
    match g.str("tokenizer.ggml.pre")? {
        "qwen35" => crate::glm53::tokenizer::bpe_json_normalized(
            g,
            "qwen35",
            &[crate::qwen36::tokenizer::QWEN35_SPLIT],
            vocab,
            json!({"type": "NFC"}),
        ),
        "qwen4" => crate::glm53::tokenizer::bpe_json_with_options(
            g,
            "qwen4",
            &[crate::qwen36::tokenizer::QWEN35_SPLIT],
            vocab,
            Value::Null,
            true,
            true,
        ),
        other => bail!("pre-tokenizer is {other}, expected qwen35 or qwen4"),
    }
}

/// Replaces transformers' `{% generation %}` / `{% endgeneration %}` tags with
/// equivalent Jinja comments preserving their whitespace trim markers (the tags
/// mark assistant tokens for training masks and render nothing; minijinja does
/// not know them).
pub fn strip_generation_tags(template: &str) -> Result<String> {
    let mut t = template.to_string();
    for tag in ["generation", "endgeneration"] {
        for (open, close, repl) in [
            ("{%-", "-%}", "{#- -#}"),
            ("{%-", "%}", "{#- #}"),
            ("{%", "-%}", "{# -#}"),
            ("{%", "%}", "{# #}"),
        ] {
            t = t.replace(&format!("{open} {tag} {close}"), repl);
        }
    }
    ensure!(
        !t.contains("generation %}") && !t.contains("generation -%}"),
        "unhandled generation tag in the template"
    );
    Ok(t)
}

/// The file's chat template without transformers' generation-mask tags.
pub fn chat_template(g: &Gguf) -> Result<String> {
    strip_generation_tags(g.str("tokenizer.chat_template")?)
}

/// Turn-ending ids: the file's eos (`<|im_end|>`) and its padding token
/// (`<|endoftext|>`, the HF config's eos).
pub fn stop_ids(g: &Gguf) -> Result<Vec<u32>> {
    let vocab = vocab_size(g)? as u64;
    let mut ids = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"] {
        if let Ok(id) = g.u64(key) {
            ensure!(id < vocab, "{key} {id} is outside the vocabulary of {vocab}");
            if !ids.contains(&(id as u32)) {
                ids.push(id as u32);
            }
        }
    }
    ensure!(!ids.is_empty(), "the GGUF names no eos token");
    Ok(ids)
}
