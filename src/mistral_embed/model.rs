//! GPU + ANE inference engine for Mistral Multimodal Embed (`mistral_contrastive`).
//!
//! Architecture summary (`modeling_mistral_contrastive.py`):
//! - **Text tower** (14 layers, `H = 1792`, `14` heads x `128`, `FF = 4864`):
//!   mmap'd host `embed_tokens` lookup (saves 470 MB GPU memory) -> packed
//!   variable-length causal transformer with interleaved 1D RoPE -> final
//!   RMSNorm -> first-EOS gather -> linear `1792 -> 1024` -> f32 L2 norm.
//! - **Vision tower** (24 layers, `H = 1024`, `8` heads x `128`, `FF = 4096`):
//!   padded 64-aligned `patch_conv` GEMM -> `ln_pre` RMSNorm -> packed
//!   variable-resolution bidirectional ViT with interleaved 2D RoPE ->
//!   `pre_mm_projector_norm` -> 2x2 `PatchMerger` (`F.unfold` `(d, kh, kw)`
//!   order) -> `contrastive_pre_norm` -> per-image `amax` pooling ->
//!   `visual_projection` `1024 -> 1024` -> f32 L2 norm.
//! - **Temporal video encoder** (4 layers, `H = 1024`, `8` heads x `128`,
//!   `MLP = 4096` exact-erf GELU with biases + LayerNorm): runs all `T` clip
//!   frames packed through the vision tower's `encode_patches`, applies 4
//!   bidirectional layers with 3D rotate-half RoPE -> final `LayerNorm` ->
//!   shared `contrastive_pre_norm` -> global `amax` -> `visual_projection` ->
//!   f32 L2 norm.

use std::cell::RefCell;
use std::fs::File;
use std::os::unix::io::AsRawFd as _;
use std::path::Path;
use std::ptr::NonNull;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};

#[cfg(target_os = "linux")]
use super::ane::AneEmbedAccel;
use super::config::{Config, PreprocessDefaults};
use super::preprocess::{PreprocessedImage, PreprocessedVideo};
use super::tokenizer::EmbedTokenizer;
#[cfg(target_os = "linux")]
use crate::ane_ffn::{DEFAULT_PENDING_RING, PendingRing};
use crate::kernels::mistral_embed as k;
use crate::metal::{ComputePass, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// Read-only `mmap` of `model.safetensors` so weights upload directly without
/// extra copies and `text_model.embed_tokens.weight` (470 MB) stays in host
/// page cache instead of GPU memory.
struct MmapFile {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: immutable read-only memory mapping backed by an unlinked-safe file view.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        ensure!(len > 0, "empty file {}", path.display());
        // SAFETY: read-only private mapping of `file` for its exact byte length.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        ensure!(raw != libc::MAP_FAILED, "mmap failed on {}", path.display());
        let ptr =
            NonNull::new(raw.cast::<u8>()).context("mmap returned null pointer")?;
        Ok(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        // SAFETY: matches the `mmap` call in `MmapFile::open`.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

struct SwiGluBlockW {
    in_norm: Tensor,
    qkv: Tensor,
    o: Tensor,
    post_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
}

struct TemporalBlockW {
    norm1_w: Tensor,
    norm1_b: Tensor,
    qkv_w: Tensor,
    qkv_b: Tensor,
    o_w: Tensor,
    o_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    proj_w: Tensor,
    proj_b: Tensor,
}

/// Reusable GPU scratch buffers grown lazily to the largest batch/token count seen.
#[derive(Default)]
struct EmbedScratch {
    // Text tower buffers (sized to `text_cap` tokens).
    text_cap: usize,
    text_x: Option<Tensor>,
    text_norm: Option<Tensor>,
    text_qkv: Option<Tensor>,
    text_attn: Option<Tensor>,
    text_gu: Option<Tensor>,
    text_act: Option<Tensor>,
    text_pos: Option<Tensor>,

    // Vision + temporal buffers (sized to `vis_cap` raw patches and `merged_cap` merged tokens).
    vis_cap: usize,
    vis_in: Option<Tensor>,
    vis_x: Option<Tensor>,
    vis_norm: Option<Tensor>,
    vis_qkv: Option<Tensor>,
    vis_attn: Option<Tensor>,
    vis_gu: Option<Tensor>,
    vis_act: Option<Tensor>,
    vis_pos_hw: Option<Tensor>,

    merged_cap: usize,
    vis_unfold: Option<Tensor>,
    vis_merged: Option<Tensor>,
    vis_meta: Option<Tensor>,

    // Shared attention tiles & output pooling buffers.
    tiles_cap: usize,
    tiles_buf: Option<Tensor>,

    batch_cap: usize,
    pool_idx: Option<Tensor>,
    pool_segs: Option<Tensor>,
    pooled_text: Option<Tensor>,
    pooled_vis: Option<Tensor>,
    proj_bf16: Option<Tensor>,
    out_f32: Option<Tensor>,
}

impl EmbedScratch {
    fn ensure_text(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        n: usize,
    ) -> Result<()> {
        if n <= self.text_cap {
            return Ok(());
        }
        let cap = n.next_power_of_two().max(64);
        let h = cfg.text_dim;
        let ff = cfg.text_intermediate_size;
        self.text_x = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
        self.text_norm = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
        self.text_qkv = Some(Tensor::zeros(ctx, &[cap, 3 * h], DType::BF16)?);
        self.text_attn = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
        self.text_gu = Some(Tensor::zeros(ctx, &[cap, 2 * ff], DType::BF16)?);
        self.text_act = Some(Tensor::zeros(ctx, &[cap, ff], DType::BF16)?);
        self.text_pos = Some(Tensor::zeros(ctx, &[cap], DType::U32)?);
        self.text_cap = cap;
        Ok(())
    }

    fn ensure_vision(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        n_patches: usize,
    ) -> Result<()> {
        if n_patches > self.vis_cap {
            let cap = n_patches.next_power_of_two().max(256);
            let h = cfg.vision_dim;
            let ff = cfg.vision_intermediate_size.max(cfg.temporal_mlp_dim());
            let pin = cfg.patch_in_dim_padded();
            self.vis_in = Some(Tensor::zeros(ctx, &[cap, pin], DType::BF16)?);
            self.vis_x = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
            self.vis_norm = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
            self.vis_qkv = Some(Tensor::zeros(ctx, &[cap, 3 * h], DType::BF16)?);
            self.vis_attn = Some(Tensor::zeros(ctx, &[cap, h], DType::BF16)?);
            self.vis_gu = Some(Tensor::zeros(ctx, &[cap, 2 * ff], DType::BF16)?);
            self.vis_act = Some(Tensor::zeros(ctx, &[cap, ff], DType::BF16)?);
            self.vis_pos_hw = Some(Tensor::zeros(ctx, &[2 * cap], DType::U32)?);
            self.vis_cap = cap;
        }
        let n_merged = n_patches / (cfg.spatial_merge_size * cfg.spatial_merge_size);
        if n_merged > self.merged_cap {
            let mcap = n_merged.next_power_of_two().max(64);
            let h = cfg.vision_dim;
            self.vis_unfold = Some(Tensor::zeros(ctx, &[mcap, 4 * h], DType::BF16)?);
            self.vis_merged = Some(Tensor::zeros(ctx, &[mcap, h], DType::BF16)?);
            self.vis_meta = Some(Tensor::zeros(ctx, &[4 * mcap], DType::U32)?);
            self.merged_cap = mcap;
        }
        Ok(())
    }

    fn ensure_tiles(&mut self, ctx: &MetalContext, num_tiles: usize) -> Result<()> {
        if num_tiles <= self.tiles_cap {
            return Ok(());
        }
        let cap = num_tiles.next_power_of_two().max(64);
        self.tiles_buf = Some(Tensor::zeros(ctx, &[4 * cap], DType::U32)?);
        self.tiles_cap = cap;
        Ok(())
    }

    fn ensure_batch(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        batch: usize,
    ) -> Result<()> {
        if batch <= self.batch_cap {
            return Ok(());
        }
        let cap = batch.next_power_of_two().max(16);
        self.pool_idx = Some(Tensor::zeros(ctx, &[cap], DType::U32)?);
        self.pool_segs = Some(Tensor::zeros(ctx, &[2 * cap], DType::U32)?);
        self.pooled_text = Some(Tensor::zeros(ctx, &[cap, cfg.text_dim], DType::BF16)?);
        self.pooled_vis =
            Some(Tensor::zeros(ctx, &[cap, cfg.vision_dim], DType::BF16)?);
        self.proj_bf16 =
            Some(Tensor::zeros(ctx, &[cap, cfg.projection_dim], DType::BF16)?);
        self.out_f32 =
            Some(Tensor::zeros(ctx, &[cap, cfg.projection_dim], DType::F32)?);
        self.batch_cap = cap;
        Ok(())
    }
}

/// Loaded Mistral Multimodal Embed model owning GPU weights, host-mapped
/// token embeddings, tokenizer, and optional H16/H17 ANE acceleration.
pub struct MistralEmbedModel {
    ctx: MetalContext,
    config: Config,
    defaults: PreprocessDefaults,
    tokenizer: EmbedTokenizer,
    logit_scale: f32,

    // Host-mapped `model.safetensors` + byte offset of `text_model.embed_tokens.weight`.
    mmap: MmapFile,
    embed_tokens_offset: usize,

    // Text tower weights.
    text_layers: Vec<SwiGluBlockW>,
    text_norm: Tensor,
    text_projection: Tensor,

    // Vision tower weights.
    patch_conv_w: Tensor,
    ln_pre: Option<Tensor>,
    vision_layers: Vec<SwiGluBlockW>,
    pre_mm_projector_norm: Tensor,
    patch_merger_w: Tensor,
    contrastive_pre_norm: Tensor,
    visual_projection: Tensor,

    // Optional temporal video encoder weights.
    temporal_layers: Vec<TemporalBlockW>,
    temporal_norm_w: Option<Tensor>,
    temporal_norm_b: Option<Tensor>,

    #[cfg(target_os = "linux")]
    ane: Option<AneEmbedAccel>,

    scratch: RefCell<EmbedScratch>,
}

impl MistralEmbedModel {
    pub fn load(ctx: MetalContext, model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let config = Config::from_dir(model_dir)?;
        let defaults = PreprocessDefaults::from_dir(model_dir);
        let tokenizer = EmbedTokenizer::from_dir(model_dir, config.eos_token_id)?;
        let ckpt = Checkpoint::open(model_dir)?;

        let single_path = model_dir.join("model.safetensors");
        ensure!(
            single_path.exists(),
            "expected single-shard model.safetensors in {}",
            model_dir.display()
        );
        let mmap = MmapFile::open(&single_path)?;
        let file_bytes = mmap.as_slice();

        let read_raw = |name: &str| -> Result<&[u8]> {
            let meta = ckpt
                .meta(name)
                .with_context(|| format!("missing tensor {name} in checkpoint"))?;
            let start = meta.start() as usize;
            let len = meta.byte_len();
            ensure!(
                start + len <= file_bytes.len(),
                "tensor {name} range {start}..{} past end of file",
                start + len
            );
            Ok(&file_bytes[start..start + len])
        };

        let load_bf16 = |name: &str, shape: &[usize]| -> Result<Tensor> {
            let meta =
                ckpt.meta(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(
                meta.dtype == SafetensorsDType::BF16,
                "tensor {name} dtype {:?} != BF16",
                meta.dtype
            );
            let raw = read_raw(name)?;
            Tensor::from_bytes(&ctx, raw, shape, DType::BF16)
        };

        let load_fused = |names: &[&str], shape: &[usize]| -> Result<Tensor> {
            let mut total = 0usize;
            for &name in names {
                let meta = ckpt
                    .meta(name)
                    .with_context(|| format!("missing tensor {name}"))?;
                ensure!(
                    meta.dtype == SafetensorsDType::BF16,
                    "tensor {name} dtype {:?} != BF16",
                    meta.dtype
                );
                total += meta.byte_len();
            }
            let t = Tensor::zeros(&ctx, shape, DType::BF16)?;
            ensure!(
                t.byte_len() == total,
                "fused tensor {:?} bytes {} != expected {total}",
                names,
                t.byte_len()
            );
            let mut off = 0usize;
            for &name in names {
                let raw = read_raw(name)?;
                let elems = raw.len() / 2;
                t.view(off, &[elems])?.write_bytes(raw)?;
                off += elems;
            }
            Ok(t)
        };

        // `logit_scale` scalar F32.
        let logit_scale = if let Some(meta) = ckpt.meta("logit_scale") {
            let raw = read_raw("logit_scale")?;
            if meta.dtype == SafetensorsDType::F32 && raw.len() == 4 {
                f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
            } else {
                config.logit_scale_init
            }
        } else {
            config.logit_scale_init
        };

        // Host-mapped `embed_tokens` (keep in page cache, saves 470 MB GPU RAM).
        let emb_meta = ckpt
            .meta("text_model.embed_tokens.weight")
            .context("missing text_model.embed_tokens.weight")?;
        ensure!(
            emb_meta.dtype == SafetensorsDType::BF16
                && emb_meta.shape == [config.text_vocab_size, config.text_dim],
            "unexpected embed_tokens shape {:?} / dtype {:?}",
            emb_meta.shape,
            emb_meta.dtype
        );
        let embed_tokens_offset = emb_meta.start() as usize;

        // Text tower weights.
        let th = config.text_dim;
        let tff = config.text_intermediate_size;
        let mut text_layers = Vec::with_capacity(config.text_num_hidden_layers);
        for i in 0..config.text_num_hidden_layers {
            let p = |s: &str| format!("text_model.layers.{i}.{s}");
            let q = p("self_attn.q_proj.weight");
            let k = p("self_attn.k_proj.weight");
            let v = p("self_attn.v_proj.weight");
            let g = p("mlp.gate_proj.weight");
            let u = p("mlp.up_proj.weight");
            text_layers.push(SwiGluBlockW {
                in_norm: load_bf16(&p("input_layernorm.weight"), &[th])?,
                qkv: load_fused(&[&q, &k, &v], &[3 * th, th])?,
                o: load_bf16(&p("self_attn.o_proj.weight"), &[th, th])?,
                post_norm: load_bf16(&p("post_attention_layernorm.weight"), &[th])?,
                gate_up: load_fused(&[&g, &u], &[2 * tff, th])?,
                down: load_bf16(&p("mlp.down_proj.weight"), &[th, tff])?,
            });
        }
        let text_norm = load_bf16("text_model.norm.weight", &[th])?;
        let text_projection = load_bf16(
            "text_model.text_projection.weight",
            &[config.projection_dim, th],
        )?;

        // Vision tower: pad `patch_conv` from [1024, 588] to [1024, 640] (multiple of 64).
        let vh = config.vision_dim;
        let vff = config.vision_intermediate_size;
        let pin = config.patch_in_dim();
        let pin_pad = config.patch_in_dim_padded();
        let raw_pc = read_raw("vision_model.patch_conv.weight")?;
        ensure!(
            raw_pc.len() == vh * pin * 2,
            "patch_conv byte len {} != {}",
            raw_pc.len(),
            vh * pin * 2
        );
        let mut padded_pc = vec![0u8; vh * pin_pad * 2];
        for r in 0..vh {
            padded_pc[r * pin_pad * 2..r * pin_pad * 2 + pin * 2]
                .copy_from_slice(&raw_pc[r * pin * 2..(r + 1) * pin * 2]);
        }
        let patch_conv_w =
            Tensor::from_bytes(&ctx, &padded_pc, &[vh, pin_pad], DType::BF16)?;

        let ln_pre = if config.ln_pre {
            Some(load_bf16("vision_model.ln_pre.weight", &[vh])?)
        } else {
            None
        };

        let mut vision_layers = Vec::with_capacity(config.vision_num_hidden_layers);
        for i in 0..config.vision_num_hidden_layers {
            let p = |s: &str| format!("vision_model.layers.{i}.{s}");
            let q = p("self_attn.q_proj.weight");
            let k = p("self_attn.k_proj.weight");
            let v = p("self_attn.v_proj.weight");
            let g = p("mlp.gate_proj.weight");
            let u = p("mlp.up_proj.weight");
            vision_layers.push(SwiGluBlockW {
                in_norm: load_bf16(&p("input_layernorm.weight"), &[vh])?,
                qkv: load_fused(&[&q, &k, &v], &[3 * vh, vh])?,
                o: load_bf16(&p("self_attn.o_proj.weight"), &[vh, vh])?,
                post_norm: load_bf16(&p("post_attention_layernorm.weight"), &[vh])?,
                gate_up: load_fused(&[&g, &u], &[2 * vff, vh])?,
                down: load_bf16(&p("mlp.down_proj.weight"), &[vh, vff])?,
            });
        }
        let pre_mm_projector_norm =
            load_bf16("vision_model.pre_mm_projector_norm.weight", &[vh])?;
        let patch_merger_w =
            load_bf16("vision_model.patch_merger.merging_layer.weight", &[vh, 4 * vh])?;
        let contrastive_pre_norm =
            load_bf16("vision_model.contrastive_pre_norm.weight", &[vh])?;
        let visual_projection = load_bf16(
            "vision_model.visual_projection.weight",
            &[config.projection_dim, vh],
        )?;

        // Temporal video encoder weights.
        let tmp_ff = config.temporal_mlp_dim();
        let mut temporal_layers = Vec::with_capacity(config.temporal_num_hidden_layers);
        for i in 0..config.temporal_num_hidden_layers {
            let p = |s: &str| format!("temporal_encoder.blocks.{i}.{s}");
            let qw = p("q_proj.weight");
            let kw = p("k_proj.weight");
            let vw = p("v_proj.weight");
            let qb = p("q_proj.bias");
            let kb = p("k_proj.bias");
            let vb = p("v_proj.bias");
            temporal_layers.push(TemporalBlockW {
                norm1_w: load_bf16(&p("norm1.weight"), &[vh])?,
                norm1_b: load_bf16(&p("norm1.bias"), &[vh])?,
                qkv_w: load_fused(&[&qw, &kw, &vw], &[3 * vh, vh])?,
                qkv_b: load_fused(&[&qb, &kb, &vb], &[3 * vh])?,
                o_w: load_bf16(&p("out_proj.weight"), &[vh, vh])?,
                o_b: load_bf16(&p("out_proj.bias"), &[vh])?,
                norm2_w: load_bf16(&p("norm2.weight"), &[vh])?,
                norm2_b: load_bf16(&p("norm2.bias"), &[vh])?,
                fc_w: load_bf16(&p("mlp.c_fc.weight"), &[tmp_ff, vh])?,
                fc_b: load_bf16(&p("mlp.c_fc.bias"), &[tmp_ff])?,
                proj_w: load_bf16(&p("mlp.c_proj.weight"), &[vh, tmp_ff])?,
                proj_b: load_bf16(&p("mlp.c_proj.bias"), &[vh])?,
            });
        }
        let (temporal_norm_w, temporal_norm_b) =
            if config.temporal_num_hidden_layers > 0 {
                (
                    Some(load_bf16("temporal_encoder.norm.weight", &[vh])?),
                    Some(load_bf16("temporal_encoder.norm.bias", &[vh])?),
                )
            } else {
                (None, None)
            };

        #[cfg(target_os = "linux")]
        let ane = AneEmbedAccel::maybe_load(&ctx, &config, read_raw)?;

        eprintln!(
            "mistral_embed: loaded {} ({:.2} GB GPU, matrix_units={}, {:.2}s)",
            model_dir.display(),
            ctx.current_allocated() as f64 / 1e9,
            ctx.matrix_units(),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            ctx,
            config,
            defaults,
            tokenizer,
            logit_scale,
            mmap,
            embed_tokens_offset,
            text_layers,
            text_norm,
            text_projection,
            patch_conv_w,
            ln_pre,
            vision_layers,
            pre_mm_projector_norm,
            patch_merger_w,
            contrastive_pre_norm,
            visual_projection,
            temporal_layers,
            temporal_norm_w,
            temporal_norm_b,
            #[cfg(target_os = "linux")]
            ane,
            scratch: RefCell::new(EmbedScratch::default()),
        })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn defaults(&self) -> PreprocessDefaults {
        self.defaults
    }

    pub fn tokenizer(&self) -> &EmbedTokenizer {
        &self.tokenizer
    }

    pub fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    /// Encodes a batch of text strings into `[batch, projection_dim]` f32 embeddings.
    pub fn embed_text_strings(
        &self,
        texts: &[&str],
        normalize: bool,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let mut token_seqs = Vec::with_capacity(texts.len());
        let mut total_tokens = 0usize;
        for &t in texts {
            let ids = self.tokenizer.encode(t)?;
            total_tokens += ids.len();
            token_seqs.push(ids);
        }
        let refs: Vec<&[u32]> = token_seqs.iter().map(Vec::as_slice).collect();
        let embeds = self.embed_token_batches(&refs, normalize)?;
        Ok((embeds, total_tokens))
    }

    /// Encodes a batch of pre-tokenized sequences (each must contain `eos_token_id`)
    /// via packed variable-length causal attention with zero padding waste.
    pub fn embed_token_batches(
        &self,
        seqs: &[&[u32]],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!seqs.is_empty(), "embed_token_batches requires at least one sequence");
        let cfg = &self.config;
        let h = cfg.text_dim;
        let ff = cfg.text_intermediate_size;
        let heads = cfg.text_num_attention_heads;
        let eps = cfg.text_norm_eps;
        let batch = seqs.len();

        let mut total_tokens = 0usize;
        let mut segs = Vec::with_capacity(batch);
        let mut eos_indices = Vec::with_capacity(batch);
        let mut positions = Vec::new();
        for &seq in seqs {
            ensure!(!seq.is_empty(), "empty token sequence");
            let eos_rel = self.tokenizer.first_eos_index(seq)?;
            let start = total_tokens;
            let end = start + seq.len();
            segs.push((start, end));
            eos_indices.push((start + eos_rel) as u32);
            for p in 0..seq.len() {
                positions.push(p as u32);
            }
            total_tokens = end;
        }

        // Gather token embeddings on host directly from the mmap'd checkpoint.
        let row_bytes = h * 2;
        let file_bytes = self.mmap.as_slice();
        let mut emb_bytes = vec![0u8; total_tokens * row_bytes];
        let mut dst_off = 0usize;
        for &seq in seqs {
            for &id in seq {
                ensure!(
                    (id as usize) < cfg.text_vocab_size,
                    "token id {id} >= vocab_size {}",
                    cfg.text_vocab_size
                );
                let src_off = self.embed_tokens_offset + (id as usize) * row_bytes;
                emb_bytes[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&file_bytes[src_off..src_off + row_bytes]);
                dst_off += row_bytes;
            }
        }

        let bq =
            if self.ctx.matrix_units() { k::ATTN_MU_BQ } else { k::ATTN_SCALAR_BQ };
        let tiles_u32 = k::build_attention_tiles(&segs, bq);
        let num_tiles = tiles_u32.len() / 4;

        let mut sc = self.scratch.borrow_mut();
        sc.ensure_text(&self.ctx, cfg, total_tokens)?;
        sc.ensure_tiles(&self.ctx, num_tiles)?;
        sc.ensure_batch(&self.ctx, cfg, batch)?;

        let x = sc.text_x.as_ref().context("text_x")?;
        let x_norm = sc.text_norm.as_ref().context("text_norm")?;
        let qkv = sc.text_qkv.as_ref().context("text_qkv")?;
        let attn = sc.text_attn.as_ref().context("text_attn")?;
        let gu = sc.text_gu.as_ref().context("text_gu")?;
        let act = sc.text_act.as_ref().context("text_act")?;
        let pos_buf = sc.text_pos.as_ref().context("text_pos")?;
        let tiles_buf = sc.tiles_buf.as_ref().context("tiles_buf")?;
        let idx_buf = sc.pool_idx.as_ref().context("pool_idx")?;
        let pooled = sc.pooled_text.as_ref().context("pooled_text")?;
        let proj = sc.proj_bf16.as_ref().context("proj_bf16")?;
        let out_f32 = sc.out_f32.as_ref().context("out_f32")?;

        x.view(0, &[total_tokens, h])?.write_bytes(&emb_bytes)?;
        pos_buf
            .view(0, &[positions.len()])?
            .write_bytes(bytemuck::cast_slice(&positions))?;
        tiles_buf
            .view(0, &[tiles_u32.len()])?
            .write_bytes(bytemuck::cast_slice(&tiles_u32))?;
        idx_buf
            .view(0, &[eos_indices.len()])?
            .write_bytes(bytemuck::cast_slice(&eos_indices))?;

        let mut pass = self.ctx.begin()?;
        #[cfg(target_os = "linux")]
        let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
        #[cfg(target_os = "linux")]
        let use_ane = self.ane.as_ref().is_some_and(|a| a.should_use(total_tokens));

        for (li, layer) in self.text_layers.iter().enumerate() {
            if li == 0 {
                k::rmsnorm_bf16(
                    &self.ctx,
                    &pass,
                    x,
                    &layer.in_norm,
                    x_norm,
                    total_tokens,
                    h,
                    eps,
                )?;
            } else {
                k::add_rmsnorm_bf16(
                    &self.ctx,
                    &pass,
                    x,
                    attn,
                    &layer.in_norm,
                    x_norm,
                    total_tokens,
                    h,
                    eps,
                )?;
            }

            // QKV projection.
            pass = self.run_proj(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.text_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.text_chunk_m),
                ProjSlot::Qkv,
                x_norm,
                &layer.qkv,
                None,
                qkv,
                total_tokens,
                3 * h,
                h,
            )?;

            k::rope_1d_qkv_bf16(
                &self.ctx,
                &pass,
                qkv,
                pos_buf,
                total_tokens,
                h,
                cfg.text_head_dim,
                cfg.text_rope_theta,
            )?;
            k::attention_d128(
                &self.ctx, &pass, qkv, attn, tiles_buf, num_tiles, heads, true,
            )?;

            // O projection into `x_norm` (free scratch) then fused residual add + post_norm.
            pass = self.run_proj(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.text_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.text_chunk_m),
                ProjSlot::O,
                attn,
                &layer.o,
                None,
                x_norm,
                total_tokens,
                h,
                h,
            )?;

            k::add_rmsnorm_bf16(
                &self.ctx,
                &pass,
                x,
                x_norm,
                &layer.post_norm,
                attn, // reuse `attn` as normed MLP input
                total_tokens,
                h,
                eps,
            )?;

            // SwiGLU FFN: output placed into `attn` (used as residual on next layer's add_rmsnorm).
            pass = self.run_swiglu_ffn(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.text_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.text_chunk_m),
                attn,
                x_norm, // input copy / scratch
                &layer.gate_up,
                &layer.down,
                gu,
                act,
                total_tokens,
                h,
                ff,
            )?;
        }

        // Final residual add + RMSNorm.
        k::add_rmsnorm_bf16(
            &self.ctx,
            &pass,
            x,
            attn,
            &self.text_norm,
            x_norm,
            total_tokens,
            h,
            eps,
        )?;
        // EOS gather -> text_projection -> L2 normalize in f32.
        k::pool_eos_bf16(&self.ctx, &pass, x_norm, pooled, idx_buf, batch, h)?;
        k::linear_bf16(
            &self.ctx,
            &pass,
            pooled,
            &self.text_projection,
            None,
            proj,
            batch,
            cfg.projection_dim,
            h,
        )?;
        k::l2_norm_bf16_to_f32(
            &self.ctx,
            &pass,
            proj,
            out_f32,
            batch,
            cfg.projection_dim,
            normalize,
        )?;

        pass.commit_wait()?;
        #[cfg(target_os = "linux")]
        ring.wait_all()?;

        read_f32_rows(out_f32, batch, cfg.projection_dim)
    }

    /// Encodes a batch of variable-resolution preprocessed images (packed with
    /// zero padding waste) into `[batch, projection_dim]` f32 embeddings.
    pub fn embed_images(
        &self,
        images: &[PreprocessedImage],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!images.is_empty(), "embed_images requires at least one image");
        let cfg = &self.config;
        let vh = cfg.vision_dim;
        let batch = images.len();

        let mut sc = self.scratch.borrow_mut();
        let (pass, merged_segs, total_merged) =
            self.encode_vision_patches_locked(&mut sc, images)?;
        #[cfg(target_os = "linux")]
        let (pass, ring) = pass;

        sc.ensure_batch(&self.ctx, cfg, batch)?;
        let merged = sc.vis_merged.as_ref().context("vis_merged")?;
        let vis_norm = sc.vis_norm.as_ref().context("vis_norm")?;
        let segs_buf = sc.pool_segs.as_ref().context("pool_segs")?;
        let pooled = sc.pooled_vis.as_ref().context("pooled_vis")?;
        let proj = sc.proj_bf16.as_ref().context("proj_bf16")?;
        let out_f32 = sc.out_f32.as_ref().context("out_f32")?;

        let mut segs_u32 = Vec::with_capacity(2 * batch);
        for &(s, e) in &merged_segs {
            segs_u32.push(s as u32);
            segs_u32.push(e as u32);
        }
        segs_buf
            .view(0, &[segs_u32.len()])?
            .write_bytes(bytemuck::cast_slice(&segs_u32))?;

        k::rmsnorm_bf16(
            &self.ctx,
            &pass,
            merged,
            &self.contrastive_pre_norm,
            vis_norm,
            total_merged,
            vh,
            cfg.vision_norm_eps,
        )?;
        k::pool_amax_bf16(&self.ctx, &pass, vis_norm, pooled, segs_buf, batch, vh)?;
        k::linear_bf16(
            &self.ctx,
            &pass,
            pooled,
            &self.visual_projection,
            None,
            proj,
            batch,
            cfg.projection_dim,
            vh,
        )?;
        k::l2_norm_bf16_to_f32(
            &self.ctx,
            &pass,
            proj,
            out_f32,
            batch,
            cfg.projection_dim,
            normalize,
        )?;

        pass.commit_wait()?;
        #[cfg(target_os = "linux")]
        ring.wait_all()?;

        read_f32_rows(out_f32, batch, cfg.projection_dim)
    }

    /// Encodes one or more video clips into `[num_videos, projection_dim]` f32 embeddings.
    pub fn embed_videos(
        &self,
        videos: &[PreprocessedVideo],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!videos.is_empty(), "embed_videos requires at least one video");
        ensure!(
            !self.temporal_layers.is_empty(),
            "this checkpoint has no temporal encoder; video features are unavailable"
        );
        let cfg = &self.config;
        let vh = cfg.vision_dim;
        let tmp_ff = cfg.temporal_mlp_dim();
        let tmp_heads = cfg.temporal_num_attention_heads;
        let tmp_eps = 1e-5f32; // PyTorch nn.LayerNorm default eps = 1e-5.

        let mut results = Vec::with_capacity(videos.len());
        let mut sc = self.scratch.borrow_mut();

        for video in videos {
            ensure!(!video.frames.is_empty(), "video clip has zero frames");
            let (gh_m, gw_m) = video.frames[0].merged_grid(cfg.spatial_merge_size);
            let n_frames = video.frames.len();
            let total_tokens = n_frames * gh_m * gw_m;

            let (pass_out, _, total_merged) =
                self.encode_vision_patches_locked(&mut sc, &video.frames)?;
            ensure!(total_merged == total_tokens);
            #[cfg(target_os = "linux")]
            let (mut pass, mut ring) = pass_out;
            #[cfg(not(target_os = "linux"))]
            let mut pass = pass_out;

            let bq =
                if self.ctx.matrix_units() { k::ATTN_MU_BQ } else { k::ATTN_SCALAR_BQ };
            let tiles_u32 = k::build_attention_tiles(&[(0, total_tokens)], bq);
            let num_tiles = tiles_u32.len() / 4;
            sc.ensure_tiles(&self.ctx, num_tiles)?;
            sc.ensure_batch(&self.ctx, cfg, 1)?;

            // Commit vision pass first before overwriting `tiles_buf` on host!
            // (Or use a second tile buffer? Wait: committing here is only needed if we overwrite
            // tiles_buf! Even better: let's keep temporal running in the SAME pass by putting
            // temporal tiles right after vision tiles or simply using a separate slice — wait:
            // committing once per video takes ~0.05 ms vs 50 ms of vision compute, OR we can
            // commit_wait right here to safely reuse `tiles_buf`!)
            pass.commit_wait()?;
            #[cfg(target_os = "linux")]
            {
                ring.wait_all()?;
                ring = PendingRing::new(DEFAULT_PENDING_RING);
            }

            let tiles_buf = sc.tiles_buf.as_ref().context("tiles_buf")?;
            tiles_buf
                .view(0, &[tiles_u32.len()])?
                .write_bytes(bytemuck::cast_slice(&tiles_u32))?;

            let segs_buf = sc.pool_segs.as_ref().context("pool_segs")?;
            let segs_u32 = [0u32, total_tokens as u32];
            segs_buf.view(0, &[2])?.write_bytes(bytemuck::cast_slice(&segs_u32))?;

            let x = sc.vis_merged.as_ref().context("vis_merged")?;
            let x_norm = sc.vis_norm.as_ref().context("vis_norm")?;
            let qkv = sc.vis_qkv.as_ref().context("vis_qkv")?;
            let attn = sc.vis_attn.as_ref().context("vis_attn")?;
            let mlp_h = sc.vis_gu.as_ref().context("vis_gu")?;
            let pooled = sc.pooled_vis.as_ref().context("pooled_vis")?;
            let proj = sc.proj_bf16.as_ref().context("proj_bf16")?;
            let out_f32 = sc.out_f32.as_ref().context("out_f32")?;

            pass = self.ctx.begin()?;
            #[cfg(target_os = "linux")]
            let use_ane = self.ane.as_ref().is_some_and(|a| a.should_use(total_tokens));

            for (li, blk) in self.temporal_layers.iter().enumerate() {
                if li == 0 {
                    k::layernorm_bf16(
                        &self.ctx,
                        &pass,
                        x,
                        &blk.norm1_w,
                        &blk.norm1_b,
                        x_norm,
                        total_tokens,
                        vh,
                        tmp_eps,
                    )?;
                } else {
                    k::add_layernorm_bf16(
                        &self.ctx,
                        &pass,
                        x,
                        attn,
                        &blk.norm1_w,
                        &blk.norm1_b,
                        x_norm,
                        total_tokens,
                        vh,
                        tmp_eps,
                    )?;
                }

                pass = self.run_proj(
                    pass,
                    #[cfg(target_os = "linux")]
                    &mut ring,
                    #[cfg(target_os = "linux")]
                    if use_ane {
                        self.ane.as_ref().and_then(|a| a.temporal_layers[li].as_ref())
                    } else {
                        None
                    },
                    #[cfg(target_os = "linux")]
                    self.ane.as_ref().map_or(0, |a| a.vision_chunk_m),
                    ProjSlot::Qkv,
                    x_norm,
                    &blk.qkv_w,
                    Some(&blk.qkv_b),
                    qkv,
                    total_tokens,
                    3 * vh,
                    vh,
                )?;

                k::rope_3d_qkv_bf16(
                    &self.ctx,
                    &pass,
                    qkv,
                    total_tokens,
                    vh,
                    cfg.vision_head_dim,
                    gh_m,
                    gw_m,
                    cfg.temporal_rope_theta,
                )?;
                k::attention_d128(
                    &self.ctx, &pass, qkv, attn, tiles_buf, num_tiles, tmp_heads, false,
                )?;

                pass = self.run_proj(
                    pass,
                    #[cfg(target_os = "linux")]
                    &mut ring,
                    #[cfg(target_os = "linux")]
                    if use_ane {
                        self.ane.as_ref().and_then(|a| a.temporal_layers[li].as_ref())
                    } else {
                        None
                    },
                    #[cfg(target_os = "linux")]
                    self.ane.as_ref().map_or(0, |a| a.vision_chunk_m),
                    ProjSlot::O,
                    attn,
                    &blk.o_w,
                    Some(&blk.o_b),
                    x_norm,
                    total_tokens,
                    vh,
                    vh,
                )?;

                k::add_layernorm_bf16(
                    &self.ctx,
                    &pass,
                    x,
                    x_norm,
                    &blk.norm2_w,
                    &blk.norm2_b,
                    x_norm,
                    total_tokens,
                    vh,
                    tmp_eps,
                )?;

                // Temporal GELU-ERF MLP -> writes output to `attn` for next residual add.
                #[cfg(target_os = "linux")]
                let ran_ane = {
                    let ane_blk = if use_ane {
                        self.ane.as_ref().and_then(|a| a.temporal_layers[li].as_ref())
                    } else {
                        None
                    };
                    if let (Some(ane), Some(cell)) = (self.ane.as_ref(), ane_blk) {
                        let mut b = cell.borrow_mut();
                        if let Some(ffn_prog) = b.ffn.as_mut() {
                            pass = ane.run_linear(
                                ffn_prog,
                                &self.ctx,
                                pass,
                                &mut ring,
                                x_norm,
                                attn,
                                total_tokens,
                                ane.vision_chunk_m,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let ran_ane = false;

                if !ran_ane {
                    k::linear_bf16(
                        &self.ctx,
                        &pass,
                        x_norm,
                        &blk.fc_w,
                        Some(&blk.fc_b),
                        mlp_h,
                        total_tokens,
                        tmp_ff,
                        vh,
                    )?;
                    k::gelu_erf_bf16(&self.ctx, &pass, mlp_h, total_tokens * tmp_ff)?;
                    k::linear_bf16(
                        &self.ctx,
                        &pass,
                        mlp_h,
                        &blk.proj_w,
                        Some(&blk.proj_b),
                        attn,
                        total_tokens,
                        vh,
                        tmp_ff,
                    )?;
                }
            }

            // Final residual add + temporal LayerNorm -> contrastive_pre_norm -> amax -> projection -> L2.
            let tn_w = self.temporal_norm_w.as_ref().context("temporal_norm_w")?;
            let tn_b = self.temporal_norm_b.as_ref().context("temporal_norm_b")?;
            k::add_layernorm_bf16(
                &self.ctx,
                &pass,
                x,
                attn,
                tn_w,
                tn_b,
                x_norm,
                total_tokens,
                vh,
                tmp_eps,
            )?;
            k::rmsnorm_bf16(
                &self.ctx,
                &pass,
                x_norm,
                &self.contrastive_pre_norm,
                attn,
                total_tokens,
                vh,
                cfg.vision_norm_eps,
            )?;
            k::pool_amax_bf16(&self.ctx, &pass, attn, pooled, segs_buf, 1, vh)?;
            k::linear_bf16(
                &self.ctx,
                &pass,
                pooled,
                &self.visual_projection,
                None,
                proj,
                1,
                cfg.projection_dim,
                vh,
            )?;
            k::l2_norm_bf16_to_f32(
                &self.ctx,
                &pass,
                proj,
                out_f32,
                1,
                cfg.projection_dim,
                normalize,
            )?;

            pass.commit_wait()?;
            #[cfg(target_os = "linux")]
            ring.wait_all()?;

            let mut rows = read_f32_rows(out_f32, 1, cfg.projection_dim)?;
            results.push(rows.pop().context("missing video embedding row")?);
        }

        Ok(results)
    }

    /// Runs the 24-layer ViT + `pre_mm_projector_norm` + 2x2 `PatchMerger` over
    /// a packed batch of images or video frames, leaving the merged tokens in
    /// `sc.vis_merged` (`[total_merged, vision_dim]`).
    fn encode_vision_patches_locked<'a>(
        &'a self,
        sc: &mut EmbedScratch,
        images: &[PreprocessedImage],
    ) -> Result<VisionEncoded<'a>> {
        let cfg = &self.config;
        let vh = cfg.vision_dim;
        let vff = cfg.vision_intermediate_size;
        let heads = cfg.vision_num_attention_heads;
        let eps = cfg.vision_norm_eps;
        let pin_pad = cfg.patch_in_dim_padded();

        let total_patches: usize =
            images.iter().map(PreprocessedImage::num_patches).sum();
        let total_merged =
            total_patches / (cfg.spatial_merge_size * cfg.spatial_merge_size);

        let mut patch_segs = Vec::with_capacity(images.len());
        let mut merged_segs = Vec::with_capacity(images.len());
        let mut pos_hw = Vec::with_capacity(2 * total_patches);
        let mut merge_meta = Vec::with_capacity(4 * total_merged);
        let mut packed_patches = Vec::with_capacity(total_patches * pin_pad);

        let mut p_off = 0usize;
        let mut m_off = 0usize;
        for img in images {
            let np = img.num_patches();
            let (mh, mw) = img.merged_grid(cfg.spatial_merge_size);
            let nm = mh * mw;
            patch_segs.push((p_off, p_off + np));
            merged_segs.push((m_off, m_off + nm));
            for r in 0..img.grid_h {
                for c in 0..img.grid_w {
                    pos_hw.push(r as u32);
                    pos_hw.push(c as u32);
                }
            }
            for mr in 0..mh {
                for mc in 0..mw {
                    merge_meta.extend_from_slice(&[
                        p_off as u32,
                        img.grid_w as u32,
                        mr as u32,
                        mc as u32,
                    ]);
                }
            }
            packed_patches.extend_from_slice(&img.patches_bf16);
            p_off += np;
            m_off += nm;
        }

        let bq =
            if self.ctx.matrix_units() { k::ATTN_MU_BQ } else { k::ATTN_SCALAR_BQ };
        let tiles_u32 = k::build_attention_tiles(&patch_segs, bq);
        let num_tiles = tiles_u32.len() / 4;

        sc.ensure_vision(&self.ctx, cfg, total_patches)?;
        sc.ensure_tiles(&self.ctx, num_tiles)?;

        let vis_in = sc.vis_in.as_ref().context("vis_in")?;
        let x = sc.vis_x.as_ref().context("vis_x")?;
        let x_norm = sc.vis_norm.as_ref().context("vis_norm")?;
        let qkv = sc.vis_qkv.as_ref().context("vis_qkv")?;
        let attn = sc.vis_attn.as_ref().context("vis_attn")?;
        let gu = sc.vis_gu.as_ref().context("vis_gu")?;
        let act = sc.vis_act.as_ref().context("vis_act")?;
        let pos_buf = sc.vis_pos_hw.as_ref().context("vis_pos_hw")?;
        let tiles_buf = sc.tiles_buf.as_ref().context("tiles_buf")?;
        let unfold = sc.vis_unfold.as_ref().context("vis_unfold")?;
        let merged = sc.vis_merged.as_ref().context("vis_merged")?;
        let meta_buf = sc.vis_meta.as_ref().context("vis_meta")?;

        vis_in
            .view(0, &[total_patches, pin_pad])?
            .write_bytes(bytemuck::cast_slice(&packed_patches))?;
        pos_buf.view(0, &[pos_hw.len()])?.write_bytes(bytemuck::cast_slice(&pos_hw))?;
        tiles_buf
            .view(0, &[tiles_u32.len()])?
            .write_bytes(bytemuck::cast_slice(&tiles_u32))?;
        meta_buf
            .view(0, &[merge_meta.len()])?
            .write_bytes(bytemuck::cast_slice(&merge_meta))?;

        let mut pass = self.ctx.begin()?;
        #[cfg(target_os = "linux")]
        let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
        #[cfg(target_os = "linux")]
        let use_ane = self.ane.as_ref().is_some_and(|a| a.should_use(total_patches));

        // 1. patch_conv GEMM: [total_patches, 640] @ [1024, 640]^T -> [total_patches, 1024].
        if let Some(ln_pre) = &self.ln_pre {
            k::linear_bf16(
                &self.ctx,
                &pass,
                vis_in,
                &self.patch_conv_w,
                None,
                x_norm,
                total_patches,
                vh,
                pin_pad,
            )?;
            k::rmsnorm_bf16(
                &self.ctx,
                &pass,
                x_norm,
                ln_pre,
                x,
                total_patches,
                vh,
                eps,
            )?;
        } else {
            k::linear_bf16(
                &self.ctx,
                &pass,
                vis_in,
                &self.patch_conv_w,
                None,
                x,
                total_patches,
                vh,
                pin_pad,
            )?;
        }

        // 2. 24 Vision Transformer layers.
        for (li, layer) in self.vision_layers.iter().enumerate() {
            if li == 0 {
                k::rmsnorm_bf16(
                    &self.ctx,
                    &pass,
                    x,
                    &layer.in_norm,
                    x_norm,
                    total_patches,
                    vh,
                    eps,
                )?;
            } else {
                k::add_rmsnorm_bf16(
                    &self.ctx,
                    &pass,
                    x,
                    attn,
                    &layer.in_norm,
                    x_norm,
                    total_patches,
                    vh,
                    eps,
                )?;
            }

            pass = self.run_proj(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.vision_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.vision_chunk_m),
                ProjSlot::Qkv,
                x_norm,
                &layer.qkv,
                None,
                qkv,
                total_patches,
                3 * vh,
                vh,
            )?;

            k::rope_2d_qkv_bf16(
                &self.ctx,
                &pass,
                qkv,
                pos_buf,
                total_patches,
                vh,
                cfg.vision_head_dim,
                cfg.vision_rope_theta,
            )?;
            k::attention_d128(
                &self.ctx, &pass, qkv, attn, tiles_buf, num_tiles, heads, false,
            )?;

            pass = self.run_proj(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.vision_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.vision_chunk_m),
                ProjSlot::O,
                attn,
                &layer.o,
                None,
                x_norm,
                total_patches,
                vh,
                vh,
            )?;

            k::add_rmsnorm_bf16(
                &self.ctx,
                &pass,
                x,
                x_norm,
                &layer.post_norm,
                attn,
                total_patches,
                vh,
                eps,
            )?;

            pass = self.run_swiglu_ffn(
                pass,
                #[cfg(target_os = "linux")]
                &mut ring,
                #[cfg(target_os = "linux")]
                if use_ane {
                    self.ane.as_ref().and_then(|a| a.vision_layers[li].as_ref())
                } else {
                    None
                },
                #[cfg(target_os = "linux")]
                self.ane.as_ref().map_or(0, |a| a.vision_chunk_m),
                attn,
                x_norm,
                &layer.gate_up,
                &layer.down,
                gu,
                act,
                total_patches,
                vh,
                vff,
            )?;
        }

        // 3. Final residual add + pre_mm_projector_norm -> 2x2 unfold -> patch_merger GEMM.
        k::add_rmsnorm_bf16(
            &self.ctx,
            &pass,
            x,
            attn,
            &self.pre_mm_projector_norm,
            x_norm,
            total_patches,
            vh,
            eps,
        )?;
        k::patch_merge_unfold_bf16(
            &self.ctx,
            &pass,
            x_norm,
            unfold,
            meta_buf,
            total_merged,
            vh,
        )?;
        k::linear_bf16(
            &self.ctx,
            &pass,
            unfold,
            &self.patch_merger_w,
            None,
            merged,
            total_merged,
            vh,
            4 * vh,
        )?;

        #[cfg(target_os = "linux")]
        let out_pass = (pass, ring);
        #[cfg(not(target_os = "linux"))]
        let out_pass = pass;
        Ok((out_pass, merged_segs, total_merged))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_proj<'a>(
        &'a self,
        pass: ComputePass<'a>,
        #[cfg(target_os = "linux")] ring: &mut PendingRing<'a>,
        #[cfg(target_os = "linux")] ane_blk: Option<
            &'a RefCell<super::ane::AneLayerBlock>,
        >,
        #[cfg(target_os = "linux")] chunk_m: usize,
        slot: ProjSlot,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        output: &Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<ComputePass<'a>> {
        #[cfg(target_os = "linux")]
        if let (Some(ane), Some(cell)) = (self.ane.as_ref(), ane_blk) {
            let mut b = cell.borrow_mut();
            let prog = match slot {
                ProjSlot::Qkv => b.qkv.as_mut(),
                ProjSlot::O => b.o.as_mut(),
            };
            if let Some(lin) = prog {
                return ane
                    .run_linear(lin, &self.ctx, pass, ring, input, output, m, chunk_m);
            }
        }
        let _ = slot;
        k::linear_bf16(&self.ctx, &pass, input, weight, bias, output, m, n, k)?;
        Ok(pass)
    }

    /// Runs SwiGLU FFN on `io` (input in `io`, writes output back to `io`;
    /// `tmp_out` is a `[m, h]` scratch buffer so ANE never aliases input/output).
    #[allow(clippy::too_many_arguments)]
    fn run_swiglu_ffn<'a>(
        &'a self,
        pass: ComputePass<'a>,
        #[cfg(target_os = "linux")] ring: &mut PendingRing<'a>,
        #[cfg(target_os = "linux")] ane_blk: Option<
            &'a RefCell<super::ane::AneLayerBlock>,
        >,
        #[cfg(target_os = "linux")] chunk_m: usize,
        io: &Tensor,
        tmp_out: &Tensor,
        gate_up_w: &Tensor,
        down_w: &Tensor,
        gu_buf: &Tensor,
        act_buf: &Tensor,
        m: usize,
        h: usize,
        ff: usize,
    ) -> Result<ComputePass<'a>> {
        #[cfg(target_os = "linux")]
        if let (Some(ane), Some(cell)) = (self.ane.as_ref(), ane_blk) {
            let mut b = cell.borrow_mut();
            if let Some(ffn_prog) = b.ffn.as_mut() {
                let _ = tmp_out;
                return ane
                    .run_linear(ffn_prog, &self.ctx, pass, ring, io, io, m, chunk_m);
            }
        }
        let _ = tmp_out;
        k::linear_bf16(&self.ctx, &pass, io, gate_up_w, None, gu_buf, m, 2 * ff, h)?;
        k::silu_mul_gu_bf16(&self.ctx, &pass, gu_buf, act_buf, m, ff)?;
        k::linear_bf16(&self.ctx, &pass, act_buf, down_w, None, io, m, h, ff)?;
        Ok(pass)
    }
}

type VisionEncoded<'a> = (VisionPass<'a>, Vec<(usize, usize)>, usize);

#[cfg(target_os = "linux")]
type VisionPass<'a> = (ComputePass<'a>, PendingRing<'a>);
#[cfg(not(target_os = "linux"))]
type VisionPass<'a> = ComputePass<'a>;

#[derive(Clone, Copy)]
enum ProjSlot {
    Qkv,
    O,
}

fn read_f32_rows(t: &Tensor, rows: usize, dim: usize) -> Result<Vec<Vec<f32>>> {
    let flat = t.view(0, &[rows * dim])?.to_f32()?;
    Ok(flat.chunks_exact(dim).map(|c| c.to_vec()).collect())
}
