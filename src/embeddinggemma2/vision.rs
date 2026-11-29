//! Vision tower (`gemma4v`) GPU execution and packed multi-image/video-frame batching.

use anyhow::{Context, Result, ensure};
use half::bf16;

use super::media::VisionInput;
use super::mmproj::VisionConfig;
use crate::gguf::{GgmlType, Gguf};
use crate::glm53::model::Mapped;
use crate::kernels::embeddinggemma2 as k;
use crate::kernels::embeddinggemma2_mm as k_mm;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Maximum vision patches packed into a single GPU forward pass.
pub const MAX_VISION_PATCHES: usize = 16_384;
/// The largest image or video frame budget without matrix units. Vision
/// attention is all-to-all over 9 patches per soft token, and the driver gives
/// a job about 2 s; there the tower also takes one image per pass and submits
/// each layer as its own job.
// shortcut: sized from an M5 Pro with matrix units switched off (about 0.12 s
// a layer at 560). An M1 takes 1.32 s for one layer's attention at 560
// (2026-11-29), so that attention goes as jobs of bounded rows
// (`k::attention_jobs`); measure the rest of a layer before raising it.
pub const MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS: usize = 560;
/// Short-pass Vulkan command-buffer threshold for single small images.
pub const VISION_SHORT_PASS_MAX_PATCHES: usize = 512;

/// One transformer block in `gemma4v`.
pub struct VisionLayerW {
    pub ln1: Tensor,
    pub q: QWeight,
    pub k: QWeight,
    pub v: QWeight,
    pub attn_out: QWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_post_norm: Tensor,
    pub ln2: Tensor,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub ffn_post_norm: Tensor,
}

/// Loaded `gemma4v` vision encoder on GPU.
pub struct VisionTower {
    pub cfg: VisionConfig,
    pub patch_proj: QWeight,
    pub pos_embd: Tensor,
    pub inv_freq_2d: Tensor,
    pub layers: Vec<VisionLayerW>,
    pub mm_proj: QWeight,
    extra_buffers: Vec<Buffer>,
}

/// Reusable GPU scratch workspace for vision encoding.
pub struct VisionScratch {
    pub max_patches: usize,
    pub max_soft: usize,
    patches_f32: Tensor,
    patches_bf16: Tensor,
    pos_x: Tensor,
    pos_y: Tensor,
    seq_bounds: Tensor,
    pool_meta: Tensor,
    x: Tensor,
    h_bf16: Tensor,
    h_f32: Tensor,
    q_f32: Tensor,
    k_f32: Tensor,
    v_f32: Tensor,
    q_f16: Tensor,
    k_f16: Tensor,
    v_f16: Tensor,
    heads_bf16: Tensor,
    heads_f32: Tensor,
    attn_out: Tensor,
    mid_bf16: Tensor,
    mid_f32: Tensor,
    gate_f32: Tensor,
    up_f32: Tensor,
    ffn_out: Tensor,
    pool_bf16: Tensor,
    pool_f32: Tensor,
    out_emb: Tensor,
}

impl VisionScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &VisionConfig,
        max_patches: usize,
    ) -> Result<Self> {
        let mp = max_patches.max(256).next_multiple_of(64);
        let ms = mp.div_ceil(cfg.merge_size * cfg.merge_size).max(64);
        let h = cfg.hidden;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;

        Ok(Self {
            max_patches: mp,
            max_soft: ms,
            patches_f32: Tensor::uninit(ctx, &[mp, patch_dim], DType::F32)?,
            patches_bf16: Tensor::uninit(ctx, &[mp, patch_dim], DType::BF16)?,
            pos_x: Tensor::uninit(ctx, &[mp], DType::U32)?,
            pos_y: Tensor::uninit(ctx, &[mp], DType::U32)?,
            seq_bounds: Tensor::uninit(ctx, &[2 * mp], DType::U32)?,
            pool_meta: Tensor::uninit(ctx, &[4 * ms], DType::U32)?,
            x: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            h_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            h_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            q_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            k_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            v_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            q_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            k_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            v_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            heads_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            heads_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            attn_out: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            mid_bf16: Tensor::uninit(ctx, &[mp, cfg.ff], DType::BF16)?,
            mid_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            gate_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            up_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            ffn_out: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            pool_bf16: Tensor::uninit(ctx, &[ms, h], DType::BF16)?,
            pool_f32: Tensor::uninit(ctx, &[ms, h], DType::F32)?,
            out_emb: Tensor::uninit(ctx, &[ms, cfg.proj_dim], DType::F32)?,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &VisionConfig,
        patches: usize,
        soft: usize,
    ) -> Result<()> {
        if patches > self.max_patches || soft > self.max_soft {
            let need_p = patches.max(soft * cfg.merge_size * cfg.merge_size);
            *self = Self::new(ctx, cfg, need_p.max(self.max_patches))?;
        }
        Ok(())
    }
}

pub(crate) fn load_linear_as_bf16_or_qweight(
    ctx: &MetalContext,
    gguf: &Gguf,
    mapped: &Mapped,
    name: &str,
    cols: usize,
    rows: usize,
    extra: &mut Vec<Buffer>,
) -> Result<QWeight> {
    let info = gguf.require(name)?;
    if info.dims.len() == 2 && info.ty != GgmlType::F32 {
        return mapped.q(name);
    }
    let vals = gguf
        .read_rows_f32(info, 0..info.rows())
        .with_context(|| format!("reading {name} to convert to BF16"))?;
    ensure!(
        vals.len() == rows * cols,
        "{name} element count {} != {rows} * {cols}",
        vals.len()
    );
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    let qw = QWeight::from_bytes(ctx, &bytes, GgmlType::Bf16, cols, rows)?;
    extra.push(qw.t.shared_buffer());
    Ok(qw)
}

fn inv_freq_2d(ctx: &MetalContext, rope_theta: f32) -> Result<Tensor> {
    let freqs: Vec<f32> =
        (0..16).map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / 32.0)).collect();
    Tensor::from_f32(ctx, &freqs, &[16])
}

fn stage_u32(dst: &Tensor, words: &[u32]) -> Result<()> {
    if words.is_empty() {
        return Ok(());
    }
    dst.view(0, &[words.len()])?.write_bytes(bytemuck::cast_slice(words))
}

fn stage_f32_and_bf16(
    dst_f32: &Tensor,
    dst_bf16: &Tensor,
    data: &[f32],
    need_f32: bool,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let bf: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    dst_bf16.view(0, &[data.len()])?.write_bytes(bytemuck::cast_slice(&bf))?;
    if need_f32 {
        dst_f32.view(0, &[data.len()])?.write_bytes(bytemuck::cast_slice(data))?;
    }
    Ok(())
}

impl VisionTower {
    pub(crate) fn load(
        ctx: &MetalContext,
        gguf: &Gguf,
        mapped: &Mapped,
        cfg: VisionConfig,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let mut extra_buffers = Vec::new();
        let patch_proj = load_linear_as_bf16_or_qweight(
            ctx,
            gguf,
            mapped,
            "v.patch_embd.weight",
            patch_dim,
            h,
            &mut extra_buffers,
        )?;
        let pos_embd = mapped.f32("v.position_embd.weight")?;
        let mm_proj = mapped.q("mm.input_projection.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let f = |s: &str| mapped.f32(&format!("v.blk.{il}.{s}"));
            let q = |s: &str| mapped.q(&format!("v.blk.{il}.{s}"));
            layers.push(VisionLayerW {
                ln1: f("ln1.weight")?,
                q: q("attn_q.weight")?,
                k: q("attn_k.weight")?,
                v: q("attn_v.weight")?,
                attn_out: q("attn_out.weight")?,
                q_norm: f("attn_q_norm.weight")?,
                k_norm: f("attn_k_norm.weight")?,
                attn_post_norm: f("attn_post_norm.weight")?,
                ln2: f("ln2.weight")?,
                ffn_gate: q("ffn_gate.weight")?,
                ffn_up: q("ffn_up.weight")?,
                ffn_down: q("ffn_down.weight")?,
                ffn_post_norm: f("ffn_post_norm.weight")?,
            });
        }

        let tower = Self {
            inv_freq_2d: inv_freq_2d(ctx, cfg.rope_theta)?,
            cfg,
            patch_proj,
            pos_embd,
            layers,
            mm_proj,
            extra_buffers,
        };
        tower.prewarm(ctx)?;
        Ok(tower)
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        ctx: &MetalContext,
        cfg: VisionConfig,
        patch_proj: QWeight,
        pos_embd: Tensor,
        layers: Vec<VisionLayerW>,
        mm_proj: QWeight,
    ) -> Result<Self> {
        Ok(Self {
            inv_freq_2d: inv_freq_2d(ctx, cfg.rope_theta)?,
            cfg,
            patch_proj,
            pos_embd,
            layers,
            mm_proj,
            extra_buffers: Vec::new(),
        })
    }

    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        for name in ["eg2_v_add_pos_norm", "eg2_v_qkv_rope2d_64", "eg2_v_pool_norm"] {
            let _ = ctx.pipeline(name, k_mm::SOURCE, MslVersion::V3_1)?;
        }
        let attn_src = if ctx.matrix_units() { k::SOURCE_ATTN } else { k::SOURCE };
        let attn_name =
            if ctx.matrix_units() { "eg2_attn_mu_64" } else { "eg2_attn_scalar_64" };
        let _ = ctx.pipeline(attn_name, attn_src, MslVersion::V3_1)?;
        for name in ["eg2_post_attn", "eg2_post_ffn"] {
            let _ = ctx.pipeline(name, k::SOURCE, MslVersion::V3_1)?;
        }
        if ctx.matrix_units() {
            let has_bf16 = self.layers.iter().any(|l| l.q.ty == GgmlType::Bf16)
                || self.mm_proj.ty == GgmlType::Bf16
                || self.patch_proj.ty == GgmlType::Bf16;
            let has_q8 = self.layers.iter().any(|l| l.q.ty == GgmlType::Q8_0)
                || self.mm_proj.ty == GgmlType::Q8_0;
            if has_bf16 {
                for name in [
                    "eg2_cmat_bf16_n16_sk4",
                    "eg2_gemm_bf16_sets_m16",
                    "eg2_gemm_bf16_sets_m64",
                    "eg2_gemm_geglu_bf16_sk4",
                    "eg2_gemm_geglu_bf16_m16",
                    "eg2_gemm_geglu_bf16_m64",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
            if has_q8 {
                for name in [
                    "eg2_cmat_q8_0_n16_sk4",
                    "eg2_cmat_q8_0_n16_sk8",
                    "eg2_gemm_q8_0_sets_m16",
                    "eg2_gemm_q8_0_sets_m32",
                    "eg2_gemm_q8_0_sets_m128",
                    "eg2_gemm_geglu_q8_0_sk4",
                    "eg2_gemm_geglu_q8_0_m16",
                    "eg2_gemm_geglu_q8_0_m128",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
        }
        Ok(())
    }

    pub fn weight_buffers(&self) -> Vec<Buffer> {
        self.extra_buffers.clone()
    }

    pub fn new_scratch(
        &self,
        ctx: &MetalContext,
        max_patches: usize,
    ) -> Result<VisionScratch> {
        VisionScratch::new(ctx, &self.cfg, max_patches)
    }

    /// Encodes a slice of still images / video frames in packed GPU batches
    /// (isolated via `seq_bounds`) and returns concatenated `[total_soft_tokens, proj_dim]` F32.
    pub fn encode_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut VisionScratch,
        inputs: &[&VisionInput],
    ) -> Result<Vec<f32>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let mu = ctx.matrix_units();
        ensure!(
            mu || inputs
                .iter()
                .all(|i| i.soft_tokens <= MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS),
            "without matrix units an image takes at most \
             {MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS} soft tokens"
        );
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let total_soft_all: usize = inputs.iter().map(|i| i.soft_tokens).sum();
        let mut out_all = Vec::with_capacity(total_soft_all * cfg.proj_dim);

        let mut idx = 0usize;
        while idx < inputs.len() {
            let mut chunk_patches = 0usize;
            let mut chunk_soft = 0usize;
            let mut end = idx;
            while end < inputs.len() {
                let np = inputs[end].n_patches;
                if end > idx && (!mu || chunk_patches + np > MAX_VISION_PATCHES) {
                    break;
                }
                chunk_patches += np;
                chunk_soft += inputs[end].soft_tokens;
                end += 1;
                if chunk_patches >= MAX_VISION_PATCHES {
                    break;
                }
            }

            let m = chunk_patches;
            sc.ensure_capacity(ctx, cfg, m, chunk_soft)?;

            let mut flat_patches = Vec::with_capacity(m * patch_dim);
            let mut pos_x = Vec::with_capacity(m);
            let mut pos_y = Vec::with_capacity(m);
            let mut seq_bounds = Vec::with_capacity(2 * m);
            let mut pool_meta = Vec::with_capacity(4 * chunk_soft);

            let mut patch_base = 0usize;
            for &vis in &inputs[idx..end] {
                ensure!(
                    vis.patches.len() == vis.n_patches * patch_dim
                        && vis.pos_x.len() == vis.n_patches
                        && vis.pos_y.len() == vis.n_patches
                        && vis.grid_w.is_multiple_of(cfg.merge_size)
                        && vis.grid_h.is_multiple_of(cfg.merge_size),
                    "invalid VisionInput dimensions ({}x{}, {} patches)",
                    vis.grid_w,
                    vis.grid_h,
                    vis.n_patches
                );
                flat_patches.extend_from_slice(&vis.patches);
                pos_x.extend_from_slice(&vis.pos_x);
                pos_y.extend_from_slice(&vis.pos_y);
                let s0 = u32::try_from(patch_base)?;
                let s1 = u32::try_from(patch_base + vis.n_patches)?;
                for _ in 0..vis.n_patches {
                    seq_bounds.push(s0);
                    seq_bounds.push(s1);
                }
                let sw = vis.grid_w / cfg.merge_size;
                let sh = vis.grid_h / cfg.merge_size;
                for oy in 0..sh {
                    for ox in 0..sw {
                        pool_meta.push(s0);
                        pool_meta.push(vis.grid_w as u32);
                        pool_meta.push(ox as u32);
                        pool_meta.push(oy as u32);
                    }
                }
                patch_base += vis.n_patches;
            }

            let patch_need_f32 = k::needs_f32(&self.patch_proj, m, mu);
            stage_f32_and_bf16(
                &sc.patches_f32,
                &sc.patches_bf16,
                &flat_patches,
                patch_need_f32,
            )?;
            stage_u32(&sc.pos_x, &pos_x)?;
            stage_u32(&sc.pos_y, &pos_y)?;
            stage_u32(&sc.seq_bounds, &seq_bounds)?;
            stage_u32(&sc.pool_meta, &pool_meta)?;

            let mut pass = ctx.begin_concurrent()?;
            if m <= VISION_SHORT_PASS_MAX_PATCHES {
                pass.set_short();
            }

            let patches_f32 = sc.patches_f32.view(0, &[m * patch_dim])?;
            let patches_bf16 = sc.patches_bf16.view(0, &[m * patch_dim])?;
            let x_view = sc.x.view(0, &[m * h])?;
            k::proj_sets(
                ctx,
                &pass,
                &patches_f32,
                &patches_bf16,
                &[(&self.patch_proj, &x_view)],
                m,
            )?;
            pass.memory_barrier()?;

            let l0_need_f32 = {
                let l0 = &self.layers[0];
                k::needs_f32(&l0.q, m, mu)
                    || k::needs_f32(&l0.k, m, mu)
                    || k::needs_f32(&l0.v, m, mu)
            };
            k_mm::vision_add_pos_norm(
                ctx,
                &pass,
                &sc.x,
                &self.pos_embd,
                &sc.pos_x,
                &sc.pos_y,
                &self.layers[0].ln1,
                &sc.h_bf16,
                l0_need_f32.then_some(&sc.h_f32),
                h,
                cfg.pos_size,
                m,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let q_f32 = sc.q_f32.view(0, &[m * h])?;
            let k_f32 = sc.k_f32.view(0, &[m * h])?;
            let v_f32 = sc.v_f32.view(0, &[m * h])?;
            let q_f16 = sc.q_f16.view(0, &[m * h])?;
            let k_f16 = sc.k_f16.view(0, &[m * h])?;
            let v_f16 = sc.v_f16.view(0, &[m * h])?;
            let heads_bf16 = sc.heads_bf16.view(0, &[m * h])?;
            let heads_f32 = sc.heads_f32.view(0, &[m * h])?;
            let attn_out_v = sc.attn_out.view(0, &[m * h])?;
            let ffn_out_v = sc.ffn_out.view(0, &[m * h])?;

            for (il, l) in self.layers.iter().enumerate() {
                k::proj_sets(
                    ctx,
                    &pass,
                    &sc.h_f32,
                    &sc.h_bf16,
                    &[(&l.q, &q_f32), (&l.k, &k_f32), (&l.v, &v_f32)],
                    m,
                )?;
                pass.memory_barrier()?;

                k_mm::vision_qkv_rope2d_64(
                    ctx,
                    &pass,
                    &q_f32,
                    &k_f32,
                    &v_f32,
                    &l.q_norm,
                    &l.k_norm,
                    &self.inv_freq_2d,
                    &sc.pos_x,
                    &sc.pos_y,
                    &q_f16,
                    &k_f16,
                    &v_f16,
                    cfg.n_head,
                    m,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;

                let ao_f32 = k::needs_f32(&l.attn_out, m, mu);
                pass = k::attention_jobs(
                    ctx,
                    pass,
                    &q_f16,
                    &k_f16,
                    &v_f16,
                    &sc.seq_bounds,
                    &heads_bf16,
                    ao_f32.then_some(&heads_f32),
                    cfg.n_head,
                    cfg.n_head,
                    cfg.head_dim,
                    0,
                    m,
                )?;
                pass.memory_barrier()?;

                k::proj_sets(
                    ctx,
                    &pass,
                    &heads_f32,
                    &heads_bf16,
                    &[(&l.attn_out, &attn_out_v)],
                    m,
                )?;
                pass.memory_barrier()?;

                let ffn_in_f32 =
                    k::needs_f32(&l.ffn_gate, m, mu) || k::needs_f32(&l.ffn_up, m, mu);
                k::post_attn(
                    ctx,
                    &pass,
                    &sc.attn_out,
                    &l.attn_post_norm,
                    &sc.x,
                    &l.ln2,
                    &sc.h_bf16,
                    ffn_in_f32.then_some(&sc.h_f32),
                    h,
                    m,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;

                let down_f32 = k::needs_f32(&l.ffn_down, m, mu);
                k::geglu_proj(
                    ctx,
                    &pass,
                    &l.ffn_gate,
                    &l.ffn_up,
                    &sc.h_f32,
                    &sc.h_bf16,
                    &sc.mid_bf16,
                    down_f32.then_some(&sc.mid_f32),
                    &sc.gate_f32,
                    &sc.up_f32,
                    m,
                )?;
                pass.memory_barrier()?;

                k::proj_sets(
                    ctx,
                    &pass,
                    &sc.mid_f32,
                    &sc.mid_bf16,
                    &[(&l.ffn_down, &ffn_out_v)],
                    m,
                )?;
                pass.memory_barrier()?;

                if il + 1 < cfg.n_layer {
                    let nl = &self.layers[il + 1];
                    let next_f32 = k::needs_f32(&nl.q, m, mu)
                        || k::needs_f32(&nl.k, m, mu)
                        || k::needs_f32(&nl.v, m, mu);
                    k::post_attn(
                        ctx,
                        &pass,
                        &sc.ffn_out,
                        &l.ffn_post_norm,
                        &sc.x,
                        &nl.ln1,
                        &sc.h_bf16,
                        next_f32.then_some(&sc.h_f32),
                        h,
                        m,
                        cfg.rms_eps,
                    )?;
                } else {
                    k::post_ffn(
                        ctx,
                        &pass,
                        &sc.ffn_out,
                        &l.ffn_post_norm,
                        &sc.x,
                        &sc.h_bf16,
                        h,
                        m,
                        cfg.rms_eps,
                    )?;
                }
                pass.memory_barrier()?;
                // A job per layer keeps each far inside the driver's time.
                if !mu {
                    pass.commit_wait()?;
                    pass = ctx.begin_concurrent()?;
                }
            }

            let mm_f32 = k::needs_f32(&self.mm_proj, chunk_soft, mu);
            k_mm::vision_pool_norm(
                ctx,
                &pass,
                &sc.x,
                &sc.pool_meta,
                &sc.pool_bf16,
                mm_f32.then_some(&sc.pool_f32),
                h,
                cfg.merge_size,
                chunk_soft,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let pool_f32 = sc.pool_f32.view(0, &[chunk_soft * h])?;
            let pool_bf16 = sc.pool_bf16.view(0, &[chunk_soft * h])?;
            let out_view = sc.out_emb.view(0, &[chunk_soft * cfg.proj_dim])?;
            k::proj_sets(
                ctx,
                &pass,
                &pool_f32,
                &pool_bf16,
                &[(&self.mm_proj, &out_view)],
                chunk_soft,
            )?;
            pass.commit_wait()?;

            out_all.extend_from_slice(&out_view.to_f32()?);
            idx = end;
        }

        Ok(out_all)
    }
}
