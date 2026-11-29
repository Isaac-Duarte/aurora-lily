//! EmbeddingGemma 2's shape, read from the GGUF metadata (`gemma-embedding2.*`)
//! and checked against what the kernels are written for (`llama.cpp`'s
//! `llama_model_gemma_embedding2::load_arch_hparams` reads the same keys).

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};

use crate::gemma4::config::{Meta, token_id};
use crate::gguf::{Gguf, Value};

/// The GGUF architecture name.
pub const ARCH: &str = "gemma-embedding2";

/// Largest layer count accepted before sizing tables.
pub const MAX_LAYERS: usize = 256;
/// Largest vocabulary accepted.
pub const MAX_VOCAB: usize = 1 << 21;
/// Widest hidden state accepted by the row kernels (threadgroup size `H / 4 <= 1024`).
pub const MAX_HIDDEN: usize = 4096;

/// Pooling mode declared by the checkpoint (`gemma-embedding2.pooling_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Mean = 1,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub ple_dim: usize,
    pub embd_out: usize,
    pub vocab: usize,
    pub ff: usize,
    pub n_head: usize,
    /// Per layer: true for symmetric sliding-window attention, false for full attention.
    pub swa: Vec<bool>,
    /// Per layer: KV head count.
    pub n_head_kv: Vec<usize>,
    /// Head width of full-attention layers and of sliding-window layers.
    pub head_dim: usize,
    pub head_dim_swa: usize,
    /// Full GGUF sliding window (`window`) and symmetric half-window (`window / 2`).
    pub window: usize,
    pub half_window: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rms_eps: f32,
    pub context_length: usize,
    pub pooling: Pooling,
    pub bos: u32,
    pub eos: u32,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let embd = g.require("token_embd.weight")?;
        ensure!(embd.dims.len() == 2, "token_embd.weight is not a matrix");
        Self::from_metadata(&g.metadata, embd.dims[1])
    }

    /// Parses and bounds-checks every metadata field before anything is allocated.
    pub fn from_metadata(meta: &BTreeMap<String, Value>, vocab: u64) -> Result<Self> {
        let arch = meta.get("general.architecture").and_then(Value::as_str);
        ensure!(arch == Some(ARCH), "GGUF architecture {arch:?}, expected {ARCH:?}");
        let m = Meta { meta, arch: ARCH };
        ensure!(vocab <= MAX_VOCAB as u64, "a vocabulary of {vocab} tokens");
        if let Some(t) = meta.get("tokenizer.ggml.tokens") {
            let Value::Array(t) = t else {
                anyhow::bail!("tokenizer.ggml.tokens is not an array")
            };
            ensure!(
                t.len() as u64 == vocab,
                "{} tokenizer tokens for an embedding of {vocab} rows",
                t.len()
            );
        }

        let n_layer = m.u("block_count", MAX_LAYERS)?;
        ensure!(n_layer > 0, "{ARCH}.block_count is 0");
        let swa = m.bools("attention.sliding_window_pattern", n_layer)?;
        let n_head_kv = m.per_layer("attention.head_count_kv", n_layer, 1024)?;

        if let Some(v) = m.get("rope.scaling.type") {
            ensure!(
                v.as_str() == Some("none"),
                "{ARCH}.rope.scaling.type {v:?} is not supported"
            );
        }
        m.refuse_float("rope.scaling.factor", &[0.0, 1.0])?;
        m.refuse_float("attention.scale", &[0.0, 1.0])?;
        m.refuse_int("attention.shared_kv_layers", 0)?;
        if let Some(v) = m.get("attention.causal") {
            let Value::Bool(false) = v else {
                anyhow::bail!(
                    "{ARCH}.attention.causal {v:?} is not supported (must be false)"
                )
            };
        }
        let pooling = match m.get("pooling_type") {
            None => Pooling::Mean,
            Some(v) => {
                let p = v.as_u64().with_context(|| {
                    format!("GGUF metadata {ARCH}.pooling_type is not an integer")
                })?;
                ensure!(
                    p == 1,
                    "{ARCH}.pooling_type {p} is not supported (expected 1 = mean)"
                );
                Pooling::Mean
            }
        };

        let hidden = m.u("embedding_length", MAX_HIDDEN)?;
        let ple_dim = m.u("embedding_length_per_layer_input", MAX_HIDDEN)?;
        let embd_out = m.u("embedding_length_out", MAX_HIDDEN)?;
        let head_dim = m.u("attention.key_length", 1 << 12)?;
        let head_dim_swa = m.u("attention.key_length_swa", 1 << 12)?;
        let window = m.u("attention.sliding_window", 1 << 20)?;

        let c = Self {
            n_layer,
            hidden,
            ple_dim,
            embd_out,
            vocab: vocab as usize,
            ff: m.u("feed_forward_length", 1 << 16)?,
            n_head: m.u("attention.head_count", 1024)?,
            swa,
            n_head_kv,
            head_dim,
            head_dim_swa,
            window,
            half_window: window / 2,
            rope_base: m.f("rope.freq_base")?,
            rope_base_swa: m.f("rope.freq_base_swa")?,
            rms_eps: m.f("attention.layer_norm_rms_epsilon")?,
            context_length: m.u("context_length", 1 << 30)?,
            pooling,
            bos: token_id(meta, "bos_token_id")?,
            eos: token_id(meta, "eos_token_id")?,
            add_bos: tok_bool_or(meta, "add_bos_token", true)?,
            add_eos: tok_bool_or(meta, "add_eos_token", true)?,
        };
        ensure!(
            m.u("attention.value_length", 1 << 12)? == c.head_dim
                && m.u("attention.value_length_swa", 1 << 12)? == c.head_dim_swa,
            "key and value widths differ"
        );
        ensure!(
            m.u("rope.dimension_count", 1 << 12)? == c.head_dim
                && m.u_or("rope.dimension_count_swa", 1 << 12, c.head_dim_swa)?
                    == c.head_dim_swa,
            "partial RoPE dimension counts are not supported"
        );
        c.validate()?;
        Ok(c)
    }

    /// The published EmbeddingGemma 2 271M text backbone shape.
    pub fn embeddinggemma_2() -> Self {
        let swa: Vec<bool> = (0..24).map(|il| il % 6 != 5).collect();
        Self {
            n_layer: 24,
            hidden: 512,
            ple_dim: 512,
            embd_out: 768,
            vocab: 262144,
            ff: 2048,
            n_head: 4,
            n_head_kv: swa.iter().map(|&s| if s { 2 } else { 1 }).collect(),
            swa,
            head_dim: 512,
            head_dim_swa: 256,
            window: 1024,
            half_window: 512,
            rope_base: 1e6,
            rope_base_swa: 1e4,
            rms_eps: 1e-6,
            context_length: 262144,
            pooling: Pooling::Mean,
            bos: 2,
            eos: 1,
            add_bos: true,
            add_eos: true,
        }
    }

    /// Validates shapes against what the kernels support.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=MAX_LAYERS).contains(&self.n_layer)
                && self.swa.len() == self.n_layer
                && self.n_head_kv.len() == self.n_layer,
            "{} layers, {} sliding-window flags, {} KV head counts",
            self.n_layer,
            self.swa.len(),
            self.n_head_kv.len()
        );
        ensure!(
            (1..=MAX_VOCAB).contains(&self.vocab),
            "a vocabulary of {}",
            self.vocab
        );
        // Row kernels run H/4 threads (>= 16, <= 1024) and MAT_K64 requires K % 64 == 0.
        ensure!(
            (64..=MAX_HIDDEN).contains(&self.hidden) && self.hidden.is_multiple_of(64),
            "embedding_length {} (lily takes multiples of 64 in 64..={MAX_HIDDEN})",
            self.hidden
        );
        ensure!(
            (64..=MAX_HIDDEN).contains(&self.ple_dim)
                && self.ple_dim.is_multiple_of(64),
            "embedding_length_per_layer_input {} (lily takes multiples of 64 in 64..={MAX_HIDDEN})",
            self.ple_dim
        );
        ensure!(
            (64..=MAX_HIDDEN).contains(&self.embd_out)
                && self.embd_out.is_multiple_of(64),
            "embedding_length_out {} (lily takes multiples of 64 in 64..={MAX_HIDDEN})",
            self.embd_out
        );
        ensure!(
            self.ff > 0 && self.ff.is_multiple_of(64),
            "feed_forward_length {} (lily takes multiples of 64)",
            self.ff
        );
        ensure!(
            [256, 512].contains(&self.head_dim)
                && [256, 512].contains(&self.head_dim_swa),
            "head widths {} / {} (the kernels take 256 and 512)",
            self.head_dim,
            self.head_dim_swa
        );
        ensure!(self.n_head > 0 && self.n_head <= 64, "{} query heads", self.n_head);
        for il in 0..self.n_layer {
            let kv = self.n_head_kv[il];
            ensure!(
                kv > 0
                    && self.n_head.is_multiple_of(kv)
                    && (self.n_head / kv).is_multiple_of(2)
                    && (self.n_head / kv) <= 16,
                "layer {il}: {} heads over {kv} KV heads (lily takes an even group <= 16)",
                self.n_head
            );
        }
        ensure!(
            (2..=1 << 16).contains(&self.window) && self.window.is_multiple_of(2),
            "sliding window of {} (expected even window in 2..=65536)",
            self.window
        );
        ensure!(
            self.half_window == self.window / 2,
            "half_window {} != window / 2 ({})",
            self.half_window,
            self.window / 2
        );
        for (name, base) in [
            ("rope.freq_base", self.rope_base),
            ("rope.freq_base_swa", self.rope_base_swa),
        ] {
            ensure!(base.is_finite() && base > 1.0, "{name} {base}");
        }
        ensure!(
            self.rms_eps.is_finite() && self.rms_eps > 0.0 && self.rms_eps < 1.0,
            "rms epsilon {}",
            self.rms_eps
        );
        ensure!(self.context_length > 0, "context_length 0");
        for (name, id) in [("bos", self.bos), ("eos", self.eos)] {
            ensure!(
                (id as usize) < self.vocab,
                "{name} token {id} is outside the vocabulary of {}",
                self.vocab
            );
        }
        Ok(())
    }

    pub fn head_dim_of(&self, il: usize) -> usize {
        if self.swa[il] { self.head_dim_swa } else { self.head_dim }
    }

    pub fn rope_base_of(&self, il: usize) -> f32 {
        if self.swa[il] { self.rope_base_swa } else { self.rope_base }
    }

    pub fn q_width(&self, il: usize) -> usize {
        self.n_head * self.head_dim_of(il)
    }

    pub fn kv_width(&self, il: usize) -> usize {
        self.n_head_kv[il] * self.head_dim_of(il)
    }

    pub fn max_q_width(&self) -> usize {
        (0..self.n_layer).map(|il| self.q_width(il)).max().unwrap_or(0)
    }

    pub fn max_kv_width(&self) -> usize {
        (0..self.n_layer).map(|il| self.kv_width(il)).max().unwrap_or(0)
    }
}

fn tok_bool_or(meta: &BTreeMap<String, Value>, k: &str, default: bool) -> Result<bool> {
    let key = format!("tokenizer.ggml.{k}");
    match meta.get(&key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => anyhow::bail!("GGUF metadata {key} is {other:?}, not a bool"),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/embeddinggemma2/config.rs"]
mod tests;
