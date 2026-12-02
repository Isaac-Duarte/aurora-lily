//! Zero-copy Apple Neural Engine (`accel/ane`) offload for Mistral Multimodal
//! Embed on non-matrix-unit Apple Silicon GPUs (M4 H16, plus opt-in H17).
//!
//! Compiles per-layer QKV, O, fused SwiGLU FFN (vision + text), and fused
//! GELU-ERF MLP (temporal video) directly from BF16 checkpoint weights into
//! native ABI v3 `.hwx` programs via [`crate::ane_hwx`], executing zero-copy
//! through Borealis `dma-buf` + `SYNC_FD` fences.
//!
//! Controlled via `LILY_ANE_EMBED`:
//! - unset: auto-enabled (`fp16`) on non-matrix-unit GPUs with ABI v3
//!   `dma-buf` + `SYNC_FD` ANE + Borealis interop (i.e. M4 Air `ewb-m4`).
//! - `0` / `off` / `false`: disabled (pure GPU).
//! - `1` / `on` / `fp16` / `int8` / `int4`: forced on with the given weight quant.
//! - `LILY_ANE_EMBED_M`: chunk rows (default 256).
//! - `LILY_ANE_EMBED_MIN_M`: minimum sequence rows before using ANE (default 64).

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use half::bf16;
use rayon::prelude::*;

use super::config::Config;
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneLinear, AneQuant, PendingRing, compile_gelu_mlp_weights,
    compile_swiglu_ffn_weights, compile_weights_with_bias,
};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Default ANE chunk height for vision & temporal towers (1024 patches = one
/// full 448x448 image with zero mid-layer chunk splits on M4 H16).
pub const DEFAULT_VISION_CHUNK_M: usize = 1024;
/// Default ANE chunk height for the text tower (512 tokens fits typical batches
/// and long prompts with minimal padding overhead).
pub const DEFAULT_TEXT_CHUNK_M: usize = 512;
/// Minimum rows before routing to ANE (below this, GPU GEMV/small-SGEMM wins on latency).
pub const DEFAULT_MIN_ROWS: usize = 64;

pub struct AneLayerBlock {
    pub qkv: Option<AneLinear>,
    pub o: Option<AneLinear>,
    pub ffn: Option<AneLinear>,
}

pub struct AneEmbedAccel {
    pub vision_chunk_m: usize,
    pub text_chunk_m: usize,
    pub min_rows: usize,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    pub vision_layers: Vec<Option<RefCell<AneLayerBlock>>>,
    pub temporal_layers: Vec<Option<RefCell<AneLayerBlock>>>,
    pub text_layers: Vec<Option<RefCell<AneLayerBlock>>>,
}

fn parse_env_quant(val: Option<&str>, auto_enable: bool) -> Option<AneQuant> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => None,
        Some("1" | "true" | "on" | "yes" | "fp16" | "f16") => Some(AneQuant::Fp16),
        Some("int8") => Some(AneQuant::Int8),
        Some("int4") => Some(AneQuant::Int4),
        _ => auto_enable.then_some(AneQuant::Fp16),
    }
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let u16s: &[u16] = bytemuck::cast_slice(raw);
    u16s.par_iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

#[allow(clippy::too_many_arguments)]
fn try_load_linear(
    ctx: &MetalContext,
    dev_path: &Path,
    chip: u32,
    quant: AneQuant,
    chunk_m: usize,
    k: usize,
    n: usize,
    w_f32: &[f32],
    bias_f32: Option<&[f32]>,
    use_dmabuf: bool,
) -> Option<AneLinear> {
    let hwx =
        compile_weights_with_bias(chip, quant, chunk_m, k, n, w_f32, bias_f32).ok()?;
    AneLinear::load_hwx(ctx, dev_path, &hwx, chunk_m, k, n, use_dmabuf).ok()
}

#[allow(clippy::too_many_arguments)]
fn try_load_swiglu(
    ctx: &MetalContext,
    dev_path: &Path,
    chip: u32,
    quant: AneQuant,
    chunk_m: usize,
    hidden: usize,
    ff: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
    use_dmabuf: bool,
) -> Option<AneLinear> {
    let hwx = compile_swiglu_ffn_weights(
        chip, quant, chunk_m, hidden, ff, gate_f32, up_f32, down_f32,
    )
    .ok()?;
    AneLinear::load_hwx(ctx, dev_path, &hwx, chunk_m, hidden, hidden, use_dmabuf).ok()
}

#[allow(clippy::too_many_arguments)]
fn try_load_gelu_mlp(
    ctx: &MetalContext,
    dev_path: &Path,
    chip: u32,
    quant: AneQuant,
    chunk_m: usize,
    hidden: usize,
    ff: usize,
    up_f32: &[f32],
    up_b: &[f32],
    down_f32: &[f32],
    down_b: &[f32],
    use_dmabuf: bool,
) -> Option<AneLinear> {
    let hwx = compile_gelu_mlp_weights(
        chip,
        quant,
        chunk_m,
        hidden,
        ff,
        hidden,
        up_f32,
        Some(up_b),
        down_f32,
        Some(down_b),
    )
    .ok()?;
    AneLinear::load_hwx(ctx, dev_path, &hwx, chunk_m, hidden, hidden, use_dmabuf).ok()
}

impl AneEmbedAccel {
    /// Probes for ABI v3 `accel/ane` + Borealis zero-copy interop and compiles
    /// as many vision, temporal, and text transformer blocks as fit inside the
    /// kernel's program window.
    pub fn maybe_load<'a>(
        ctx: &MetalContext,
        cfg: &Config,
        read_raw: impl Fn(&str) -> Result<&'a [u8]>,
    ) -> Result<Option<Self>> {
        let env_val = std::env::var("LILY_ANE_EMBED").ok();
        let force_no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"));
        let caps = ctx.external_interop_caps();
        let vk_dmabuf_sync = caps.dma_buf
            && caps.queue_family_foreign
            && caps.sync_file_import
            && caps.sync_file_export;

        let devs = match probe_devices() {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };
        let Some(dev) = devs
            .into_iter()
            .find(|d| d.abi_version == DRM_ANE_ABI_V3 && d.wedged != Some(true))
        else {
            return Ok(None);
        };

        let dmabuf_sync =
            !force_no_dmabuf && dev.supports_h16_dmabuf_sync() && vk_dmabuf_sync;
        let auto_enable = !ctx.matrix_units() && dmabuf_sync;
        let Some(quant) = parse_env_quant(env_val.as_deref(), auto_enable) else {
            return Ok(None);
        };

        let env_chunk_m = std::env::var("LILY_ANE_EMBED_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| (16..=1024).contains(&v));
        let vision_chunk_m = env_chunk_m.unwrap_or(DEFAULT_VISION_CHUNK_M);
        let text_chunk_m = env_chunk_m.unwrap_or(DEFAULT_TEXT_CHUNK_M);
        let min_rows = std::env::var("LILY_ANE_EMBED_MIN_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MIN_ROWS);

        let t0 = Instant::now();
        let chip = dev.chip_family;
        let dev_path = dev.path.as_path();

        let mut loaded_progs = 0usize;
        let mut window_full = false;

        // Priority 1: Vision tower (highest compute share on images & videos).
        let mut vision_layers = Vec::with_capacity(cfg.vision_num_hidden_layers);
        for i in 0..cfg.vision_num_hidden_layers {
            if window_full {
                vision_layers.push(None);
                continue;
            }
            let p = |s: &str| format!("vision_model.layers.{i}.{s}");
            let h = cfg.vision_dim;
            let ff = cfg.vision_intermediate_size;
            let mut blk = AneLayerBlock { qkv: None, o: None, ffn: None };

            // Fused SwiGLU FFN first (biggest compute win: 3 GEMMs + SiLU in 1 ANE program!).
            let gate = bf16_bytes_to_f32(read_raw(&p("mlp.gate_proj.weight"))?);
            let up = bf16_bytes_to_f32(read_raw(&p("mlp.up_proj.weight"))?);
            let down = bf16_bytes_to_f32(read_raw(&p("mlp.down_proj.weight"))?);
            if let Some(lin) = try_load_swiglu(
                ctx,
                dev_path,
                chip,
                quant,
                vision_chunk_m,
                h,
                ff,
                &gate,
                &up,
                &down,
                dmabuf_sync,
            ) {
                blk.ffn = Some(lin);
                loaded_progs += 1;
            } else {
                window_full = true;
            }

            if !window_full {
                let mut w_qkv = Vec::with_capacity(3 * h * h);
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.q_proj.weight",
                ))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.k_proj.weight",
                ))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.v_proj.weight",
                ))?));
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    vision_chunk_m,
                    h,
                    3 * h,
                    &w_qkv,
                    None,
                    dmabuf_sync,
                ) {
                    blk.qkv = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if !window_full {
                let wo = bf16_bytes_to_f32(read_raw(&p("self_attn.o_proj.weight"))?);
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    vision_chunk_m,
                    h,
                    h,
                    &wo,
                    None,
                    dmabuf_sync,
                ) {
                    blk.o = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if blk.qkv.is_some() || blk.o.is_some() || blk.ffn.is_some() {
                vision_layers.push(Some(RefCell::new(blk)));
            } else {
                vision_layers.push(None);
            }
        }

        // Priority 2: Text tower (14 layers).
        let mut text_layers = Vec::with_capacity(cfg.text_num_hidden_layers);
        for i in 0..cfg.text_num_hidden_layers {
            if window_full {
                text_layers.push(None);
                continue;
            }
            let p = |s: &str| format!("text_model.layers.{i}.{s}");
            let h = cfg.text_dim;
            let ff = cfg.text_intermediate_size;
            let mut blk = AneLayerBlock { qkv: None, o: None, ffn: None };

            let gate = bf16_bytes_to_f32(read_raw(&p("mlp.gate_proj.weight"))?);
            let up = bf16_bytes_to_f32(read_raw(&p("mlp.up_proj.weight"))?);
            let down = bf16_bytes_to_f32(read_raw(&p("mlp.down_proj.weight"))?);
            if let Some(lin) = try_load_swiglu(
                ctx,
                dev_path,
                chip,
                quant,
                text_chunk_m,
                h,
                ff,
                &gate,
                &up,
                &down,
                dmabuf_sync,
            ) {
                blk.ffn = Some(lin);
                loaded_progs += 1;
            } else {
                window_full = true;
            }

            if !window_full {
                let mut w_qkv = Vec::with_capacity(3 * h * h);
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.q_proj.weight",
                ))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.k_proj.weight",
                ))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p(
                    "self_attn.v_proj.weight",
                ))?));
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    text_chunk_m,
                    h,
                    3 * h,
                    &w_qkv,
                    None,
                    dmabuf_sync,
                ) {
                    blk.qkv = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if !window_full {
                let wo = bf16_bytes_to_f32(read_raw(&p("self_attn.o_proj.weight"))?);
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    text_chunk_m,
                    h,
                    h,
                    &wo,
                    None,
                    dmabuf_sync,
                ) {
                    blk.o = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if blk.qkv.is_some() || blk.o.is_some() || blk.ffn.is_some() {
                text_layers.push(Some(RefCell::new(blk)));
            } else {
                text_layers.push(None);
            }
        }

        // Priority 3: Temporal video encoder (4 layers).
        let mut temporal_layers = Vec::with_capacity(cfg.temporal_num_hidden_layers);
        for i in 0..cfg.temporal_num_hidden_layers {
            if window_full {
                temporal_layers.push(None);
                continue;
            }
            let p = |s: &str| format!("temporal_encoder.blocks.{i}.{s}");
            let h = cfg.vision_dim;
            let ff = cfg.temporal_mlp_dim();
            let mut blk = AneLayerBlock { qkv: None, o: None, ffn: None };

            let c_fc = bf16_bytes_to_f32(read_raw(&p("mlp.c_fc.weight"))?);
            let c_fc_b = bf16_bytes_to_f32(read_raw(&p("mlp.c_fc.bias"))?);
            let c_proj = bf16_bytes_to_f32(read_raw(&p("mlp.c_proj.weight"))?);
            let c_proj_b = bf16_bytes_to_f32(read_raw(&p("mlp.c_proj.bias"))?);
            if let Some(lin) = try_load_gelu_mlp(
                ctx,
                dev_path,
                chip,
                quant,
                vision_chunk_m,
                h,
                ff,
                &c_fc,
                &c_fc_b,
                &c_proj,
                &c_proj_b,
                dmabuf_sync,
            ) {
                blk.ffn = Some(lin);
                loaded_progs += 1;
            } else {
                window_full = true;
            }

            if !window_full {
                let mut w_qkv = Vec::with_capacity(3 * h * h);
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p("q_proj.weight"))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p("k_proj.weight"))?));
                w_qkv.extend(bf16_bytes_to_f32(read_raw(&p("v_proj.weight"))?));
                let mut b_qkv = Vec::with_capacity(3 * h);
                b_qkv.extend(bf16_bytes_to_f32(read_raw(&p("q_proj.bias"))?));
                b_qkv.extend(bf16_bytes_to_f32(read_raw(&p("k_proj.bias"))?));
                b_qkv.extend(bf16_bytes_to_f32(read_raw(&p("v_proj.bias"))?));
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    vision_chunk_m,
                    h,
                    3 * h,
                    &w_qkv,
                    Some(&b_qkv),
                    dmabuf_sync,
                ) {
                    blk.qkv = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if !window_full {
                let wo = bf16_bytes_to_f32(read_raw(&p("out_proj.weight"))?);
                let bo = bf16_bytes_to_f32(read_raw(&p("out_proj.bias"))?);
                if let Some(lin) = try_load_linear(
                    ctx,
                    dev_path,
                    chip,
                    quant,
                    vision_chunk_m,
                    h,
                    h,
                    &wo,
                    Some(&bo),
                    dmabuf_sync,
                ) {
                    blk.o = Some(lin);
                    loaded_progs += 1;
                } else {
                    window_full = true;
                }
            }

            if blk.qkv.is_some() || blk.o.is_some() || blk.ffn.is_some() {
                temporal_layers.push(Some(RefCell::new(blk)));
            } else {
                temporal_layers.push(None);
            }
        }

        if loaded_progs == 0 {
            return Ok(None);
        }

        let vis_n = vision_layers.iter().filter(|l| l.is_some()).count();
        let txt_n = text_layers.iter().filter(|l| l.is_some()).count();
        let tmp_n = temporal_layers.iter().filter(|l| l.is_some()).count();
        eprintln!(
            "mistral_embed: ANE offload active (H{chip}, {}, {}, vision_m={vision_chunk_m}, text_m={text_chunk_m}, min_m={min_rows}, \
             {loaded_progs} programs: {vis_n}/{} vision, {txt_n}/{} text, {tmp_n}/{} temporal, loaded in {:.2}s)",
            quant.name(),
            if dmabuf_sync { "dma-buf+sync_fd" } else { "mmap" },
            cfg.vision_num_hidden_layers,
            cfg.text_num_hidden_layers,
            cfg.temporal_num_hidden_layers,
            t0.elapsed().as_secs_f64(),
        );

        Ok(Some(Self {
            vision_chunk_m,
            text_chunk_m,
            min_rows,
            quant,
            dmabuf_sync,
            vision_layers,
            temporal_layers,
            text_layers,
        }))
    }

    pub fn should_use(&self, rows: usize) -> bool {
        rows >= self.min_rows
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_linear<'a>(
        &self,
        lin: &mut AneLinear,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        input: &Tensor,
        output: &Tensor,
        rows: usize,
        chunk_m: usize,
    ) -> Result<ComputePass<'a>> {
        lin.run_bf16_chunked(
            ctx,
            pass,
            ring,
            |c| c.begin(),
            input,
            output,
            rows,
            chunk_m,
        )
    }
}
