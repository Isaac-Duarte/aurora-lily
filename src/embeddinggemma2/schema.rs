//! The tensors an EmbeddingGemma 2 GGUF must hold: exact dimensions in ggml
//! order (`dims[0]` the row length) and the block types the kernels read.

use anyhow::{Result, ensure};

use super::config::Config;
use crate::gguf::GgmlType;

/// Block types supported for dense projections (`glm53::gemm` / `gemv` + fused
/// BF16 / Q8_0 paths).
pub const DENSE_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::F16,
    GgmlType::F32,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Q2K,
    GgmlType::Iq4Nl,
    GgmlType::Iq2S,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq1S,
    GgmlType::Iq4Xs,
];

/// Block types supported for the token embedding lookup kernel (`eg2_embed_*`).
pub const EMBED_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::F16,
    GgmlType::F32,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
];

/// Norm weights and per-layer scalars.
pub const F32: &[GgmlType] = &[GgmlType::F32];

#[derive(Clone, Debug)]
pub struct Expect {
    pub name: String,
    pub dims: Vec<u64>,
    pub types: &'static [GgmlType],
}

fn t(name: String, dims: &[usize], types: &'static [GgmlType]) -> Expect {
    Expect { name, dims: dims.iter().map(|&d| d as u64).collect(), types }
}

/// Every tensor expected in a `gemma-embedding2` GGUF.
pub fn expected(cfg: &Config) -> Vec<Expect> {
    let (h, ple) = (cfg.hidden, cfg.ple_dim);
    let mut out = vec![
        t("token_embd.weight".into(), &[h, cfg.vocab], EMBED_TYPES),
        t("per_layer_model_proj.weight".into(), &[h, ple * cfg.n_layer], DENSE_TYPES),
        t("per_layer_proj_norm.weight".into(), &[ple], F32),
        t("output_norm.weight".into(), &[h], F32),
        t("output.weight".into(), &[h, cfg.embd_out], DENSE_TYPES),
    ];
    for il in 0..cfg.n_layer {
        let n = |s: &str| format!("blk.{il}.{s}");
        let (qw, kw, d) = (cfg.q_width(il), cfg.kv_width(il), cfg.head_dim_of(il));
        out.extend([
            t(n("attn_norm.weight"), &[h], F32),
            t(n("attn_q.weight"), &[h, qw], DENSE_TYPES),
            t(n("attn_k.weight"), &[h, kw], DENSE_TYPES),
            t(n("attn_v.weight"), &[h, kw], DENSE_TYPES),
            t(n("attn_output.weight"), &[qw, h], DENSE_TYPES),
            t(n("attn_q_norm.weight"), &[d], F32),
            t(n("attn_k_norm.weight"), &[d], F32),
            t(n("post_attention_norm.weight"), &[h], F32),
            t(n("ffn_norm.weight"), &[h], F32),
            t(n("ffn_gate.weight"), &[h, cfg.ff], DENSE_TYPES),
            t(n("ffn_up.weight"), &[h, cfg.ff], DENSE_TYPES),
            t(n("ffn_down.weight"), &[cfg.ff, h], DENSE_TYPES),
            t(n("post_ffw_norm.weight"), &[h], F32),
            t(n("inp_gate.weight"), &[h, ple], DENSE_TYPES),
            t(n("proj.weight"), &[ple, h], DENSE_TYPES),
            t(n("post_norm.weight"), &[h], F32),
            t(n("layer_output_scale.weight"), &[1], F32),
        ]);
    }
    out
}

/// Checks every expected tensor against `lookup`.
pub fn validate(
    expect: &[Expect],
    lookup: impl Fn(&str) -> Option<(Vec<u64>, GgmlType)>,
) -> Result<()> {
    for x in expect {
        let Some((dims, ty)) = lookup(&x.name) else {
            anyhow::bail!("GGUF has no tensor {}", x.name);
        };
        ensure!(
            dims == x.dims,
            "{} is {dims:?}, expected {:?} (ggml order)",
            x.name,
            x.dims
        );
        ensure!(
            x.types.contains(&ty),
            "{} is {ty:?}; supported types there are {:?}",
            x.name,
            x.types
        );
    }
    Ok(())
}

/// Validates a GGUF's tensor table against [`expected`].
pub fn validate_gguf(cfg: &Config, g: &crate::gguf::Gguf) -> Result<()> {
    validate(&expected(cfg), |name| g.tensor(name).map(|t| (t.dims.clone(), t.ty)))
}

#[cfg(test)]
#[path = "../../tests/unit/embeddinggemma2/schema.rs"]
mod tests;
