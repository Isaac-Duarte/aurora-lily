//! Audio Conformer tower (`gemma4a`) GPU execution.

use anyhow::{Result, ensure};
use half::bf16;

use super::media::{AudioMelChunk, sscp_output_frames};
use super::mmproj::{AudioConfig, ClipClamp};
use super::vision::load_linear_as_bf16_or_qweight;
use crate::gguf::{GgmlType, Gguf};
use crate::glm53::model::Mapped;
use crate::kernels::embeddinggemma2 as k;
use crate::kernels::embeddinggemma2_mm as k_mm;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, ComputePass, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Default capacity (30s audio at 100 mel frames/sec + headroom).
pub const DEFAULT_AUDIO_MAX_FRAMES: usize = 3072;
/// Short-pass threshold on Conformer output frame count.
pub const AUDIO_SHORT_PASS_MAX_POS: usize = 256;

/// One Conformer layer's weights and activation clamp bounds.
pub struct AudioLayerW {
    pub ffn_norm: Tensor,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub ffn_post_norm: Tensor,
    pub c_ffn_up: ClipClamp,
    pub c_ffn_down: ClipClamp,

    pub attn_pre_norm: Tensor,
    pub attn_q: QWeight,
    pub attn_k: QWeight,
    pub attn_v: QWeight,
    pub attn_k_rel: QWeight,
    pub attn_out: QWeight,
    pub attn_post_norm: Tensor,
    pub per_dim_scale: Tensor,
    pub c_q: ClipClamp,
    pub c_k: ClipClamp,
    pub c_v: ClipClamp,
    pub c_attn_out: ClipClamp,

    pub conv_pre_norm: Tensor,
    pub conv_pw1: QWeight,
    pub conv_dw: Tensor,
    pub conv_post_dw_norm: Tensor,
    pub conv_pw2: QWeight,
    pub c_conv_pw1: ClipClamp,
    pub c_conv_pw2: ClipClamp,

    pub ffn_norm_1: Tensor,
    pub ffn_up_1: QWeight,
    pub ffn_down_1: QWeight,
    pub ffn_post_norm_1: Tensor,
    pub ln2: Tensor,
    pub c_ffn_up_1: ClipClamp,
    pub c_ffn_down_1: ClipClamp,
}

/// Loaded `gemma4a` Audio Conformer encoder on GPU.
pub struct AudioTower {
    pub cfg: AudioConfig,
    pub conv0_w: Tensor,
    pub conv0_norm_w: Tensor,
    pub conv1_w: Tensor,
    pub conv1_norm_w: Tensor,
    pub inp_proj: QWeight,
    pub pos_emb_f32: Tensor,
    pub pos_emb_bf16: Tensor,
    pub rpe_k: Vec<Tensor>,
    pub layers: Vec<AudioLayerW>,
    pub out_proj: QWeight,
    pub out_bias: Tensor,
    pub mm_proj: QWeight,
    extra_buffers: Vec<Buffer>,
}

/// Reusable GPU scratch workspace for Conformer audio encoding.
pub struct AudioScratch {
    pub max_frames: usize,
    pub max_pos: usize,
    mel_f32: Tensor,
    sscp_mid: Tensor,
    sscp_out_f32: Tensor,
    sscp_out_bf16: Tensor,
    x: Tensor,
    h_bf16: Tensor,
    h_f32: Tensor,
    ff_mid_f32: Tensor,
    mid_bf16: Tensor,
    mid_f32: Tensor,
    sub_f32: Tensor,
    q_f32: Tensor,
    k_f32: Tensor,
    v_f32: Tensor,
    heads_bf16: Tensor,
    heads_f32: Tensor,
    glu_in_f32: Tensor,
    glu_out_f32: Tensor,
    out_1536_f32: Tensor,
    out_1536_bf16: Tensor,
    out_1536_norm_f32: Tensor,
    emb_out_f32: Tensor,
}

impl AudioScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &AudioConfig,
        max_frames: usize,
    ) -> Result<Self> {
        let mf = max_frames.max(64).next_multiple_of(32);
        let t1 = (mf - 1) / 2 + 1;
        let f1 = (cfg.n_mel - 1) / 2 + 1;
        let mp = sscp_output_frames(mf).max(32);
        let h = cfg.hidden;

        Ok(Self {
            max_frames: mf,
            max_pos: mp,
            mel_f32: Tensor::uninit(ctx, &[mf * cfg.n_mel], DType::F32)?,
            sscp_mid: Tensor::uninit(ctx, &[t1 * f1 * cfg.conv0_ch], DType::F32)?,
            sscp_out_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            sscp_out_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            x: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            h_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            h_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            ff_mid_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            mid_bf16: Tensor::uninit(ctx, &[mp, cfg.ff], DType::BF16)?,
            mid_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            sub_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            q_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            k_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            v_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            heads_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            heads_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            glu_in_f32: Tensor::uninit(ctx, &[mp, 2 * h], DType::F32)?,
            glu_out_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            out_1536_f32: Tensor::uninit(ctx, &[mp, cfg.out_proj_dim], DType::F32)?,
            out_1536_bf16: Tensor::uninit(ctx, &[mp, cfg.out_proj_dim], DType::BF16)?,
            out_1536_norm_f32: Tensor::uninit(
                ctx,
                &[mp, cfg.out_proj_dim],
                DType::F32,
            )?,
            emb_out_f32: Tensor::uninit(ctx, &[mp, cfg.proj_dim], DType::F32)?,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &AudioConfig,
        n_frames: usize,
    ) -> Result<()> {
        if n_frames > self.max_frames {
            *self = Self::new(ctx, cfg, n_frames)?;
        }
        Ok(())
    }
}

fn build_rpe_tables(ctx: &MetalContext, cfg: &AudioConfig) -> Result<(Tensor, Tensor)> {
    let n_embd = cfg.hidden;
    let num_timescales = n_embd / 2;
    let log_inc = 10_000.0f32.ln() / num_timescales.saturating_sub(1).max(1) as f32;
    let rpe_len = cfg.max_past + 1;
    let mut f32_vals = vec![0.0f32; rpe_len * n_embd];
    for p in 0..rpe_len {
        let position = (cfg.max_past - p) as f32;
        for i in 0..num_timescales {
            let inv_ts = (-(i as f32) * log_inc).exp();
            let scaled = position * inv_ts;
            let (s, c) = scaled.sin_cos();
            f32_vals[p * n_embd + i] = s;
            f32_vals[p * n_embd + num_timescales + i] = c;
        }
    }
    let bf16_vals: Vec<bf16> = f32_vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let t_f32 = Tensor::from_f32(ctx, &f32_vals, &[rpe_len, n_embd])?;
    let t_bf16 = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&bf16_vals),
        &[rpe_len, n_embd],
        DType::BF16,
    )?;
    Ok((t_f32, t_bf16))
}

fn precompute_layer_rpe_k(
    ctx: &MetalContext,
    cfg: &AudioConfig,
    pos_emb_f32: &Tensor,
    pos_emb_bf16: &Tensor,
    layers: &[AudioLayerW],
) -> Result<Vec<Tensor>> {
    let rpe_len = cfg.max_past + 1;
    let h = cfg.hidden;
    let mut out = Vec::with_capacity(layers.len());
    for _ in layers {
        out.push(Tensor::uninit(ctx, &[rpe_len, h], DType::F32)?);
    }
    if !layers.is_empty() {
        let pass = ctx.begin()?;
        for (l, dst) in layers.iter().zip(out.iter()) {
            k::proj_sets(
                ctx,
                &pass,
                pos_emb_f32,
                pos_emb_bf16,
                &[(&l.attn_k_rel, dst)],
                rpe_len,
            )?;
        }
        pass.commit_wait()?;
    }
    Ok(out)
}

impl AudioTower {
    pub(crate) fn load(
        ctx: &MetalContext,
        gguf: &Gguf,
        mapped: &Mapped,
        cfg: AudioConfig,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let mut extra_buffers = Vec::new();
        let inp_proj = load_linear_as_bf16_or_qweight(
            ctx,
            gguf,
            mapped,
            "a.input_projection.weight",
            h,
            h,
            &mut extra_buffers,
        )?;
        let (pos_emb_f32, pos_emb_bf16) = build_rpe_tables(ctx, &cfg)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let f = |s: &str| mapped.f32(&format!("a.blk.{il}.{s}"));
            let q = |s: &str| mapped.q(&format!("a.blk.{il}.{s}"));
            let c = |s: &str| ClipClamp::from_gguf(gguf, &format!("a.blk.{il}.{s}"));
            layers.push(AudioLayerW {
                ffn_norm: f("ffn_norm.weight")?,
                ffn_up: q("ffn_up.weight")?,
                ffn_down: q("ffn_down.weight")?,
                ffn_post_norm: f("ffn_post_norm.weight")?,
                c_ffn_up: c("ffn_up.weight")?,
                c_ffn_down: c("ffn_down.weight")?,

                attn_pre_norm: f("attn_pre_norm.weight")?,
                attn_q: q("attn_q.weight")?,
                attn_k: q("attn_k.weight")?,
                attn_v: q("attn_v.weight")?,
                attn_k_rel: q("attn_k_rel.weight")?,
                attn_out: q("attn_out.weight")?,
                attn_post_norm: f("attn_post_norm.weight")?,
                per_dim_scale: f("per_dim_scale.weight")?,
                c_q: c("attn_q.weight")?,
                c_k: c("attn_k.weight")?,
                c_v: c("attn_v.weight")?,
                c_attn_out: c("attn_out.weight")?,

                // GGUF swaps conv_norm (pre-conv) and norm_conv (post-dw-conv).
                conv_pre_norm: f("conv_norm.weight")?,
                conv_pw1: q("conv_pw1.weight")?,
                conv_dw: f("conv_dw.weight")?,
                conv_post_dw_norm: f("norm_conv.weight")?,
                conv_pw2: q("conv_pw2.weight")?,
                c_conv_pw1: c("conv_pw1.weight")?,
                c_conv_pw2: c("conv_pw2.weight")?,

                ffn_norm_1: f("ffn_norm_1.weight")?,
                ffn_up_1: q("ffn_up_1.weight")?,
                ffn_down_1: q("ffn_down_1.weight")?,
                ffn_post_norm_1: f("ffn_post_norm_1.weight")?,
                ln2: f("ln2.weight")?,
                c_ffn_up_1: c("ffn_up_1.weight")?,
                c_ffn_down_1: c("ffn_down_1.weight")?,
            });
        }

        let rpe_k =
            precompute_layer_rpe_k(ctx, &cfg, &pos_emb_f32, &pos_emb_bf16, &layers)?;

        let tower = Self {
            conv0_w: mapped.f32("a.conv1d.0.weight")?,
            conv0_norm_w: mapped.f32("a.conv1d.0.norm.weight")?,
            conv1_w: mapped.f32("a.conv1d.1.weight")?,
            conv1_norm_w: mapped.f32("a.conv1d.1.norm.weight")?,
            inp_proj,
            pos_emb_f32,
            pos_emb_bf16,
            rpe_k,
            layers,
            out_proj: mapped.q("a.pre_encode.out.weight")?,
            out_bias: mapped.f32("a.pre_encode.out.bias")?,
            mm_proj: mapped.q("mm.a.input_projection.weight")?,
            cfg,
            extra_buffers,
        };
        tower.prewarm(ctx)?;
        Ok(tower)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        ctx: &MetalContext,
        cfg: AudioConfig,
        conv0_w: Tensor,
        conv0_norm_w: Tensor,
        conv1_w: Tensor,
        conv1_norm_w: Tensor,
        inp_proj: QWeight,
        layers: Vec<AudioLayerW>,
        out_proj: QWeight,
        out_bias: Tensor,
        mm_proj: QWeight,
    ) -> Result<Self> {
        let (pos_emb_f32, pos_emb_bf16) = build_rpe_tables(ctx, &cfg)?;
        let rpe_k =
            precompute_layer_rpe_k(ctx, &cfg, &pos_emb_f32, &pos_emb_bf16, &layers)?;
        Ok(Self {
            cfg,
            conv0_w,
            conv0_norm_w,
            conv1_w,
            conv1_norm_w,
            inp_proj,
            pos_emb_f32,
            pos_emb_bf16,
            rpe_k,
            layers,
            out_proj,
            out_bias,
            mm_proj,
            extra_buffers: Vec::new(),
        })
    }

    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        for name in [
            "eg2_a_sscp_conv2d",
            "eg2_a_sscp_conv2d_g32",
            "eg2_a_rmsnorm_clamp",
            "eg2_a_clamp_silu_clamp",
            "eg2_a_post_res",
            "eg2_a_clamp_glu",
            "eg2_a_conv_dw5_norm_silu",
            "eg2_a_attn_rpe_128",
            "eg2_a_bias_rmsnorm",
        ] {
            let _ = ctx.pipeline(name, k_mm::SOURCE, MslVersion::V3_1)?;
        }
        if ctx.matrix_units() {
            let has_bf16 = self.layers.iter().any(|l| l.ffn_up.ty == GgmlType::Bf16)
                || self.inp_proj.ty == GgmlType::Bf16
                || self.out_proj.ty == GgmlType::Bf16
                || self.mm_proj.ty == GgmlType::Bf16;
            let has_q8 = self.layers.iter().any(|l| l.ffn_up.ty == GgmlType::Q8_0)
                || self.out_proj.ty == GgmlType::Q8_0
                || self.mm_proj.ty == GgmlType::Q8_0;
            if has_bf16 {
                for name in [
                    "eg2_cmat_bf16_n16_sk4",
                    "eg2_gemm_bf16_sets_m16",
                    "eg2_gemm_bf16_sets_m64",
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
        max_frames: usize,
    ) -> Result<AudioScratch> {
        AudioScratch::new(ctx, &self.cfg, max_frames)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &AudioScratch,
        norm_w: &Tensor,
        up: &QWeight,
        down: &QWeight,
        post_w: &Tensor,
        out_w: Option<&Tensor>,
        want_bf16: bool,
        c_up: &ClipClamp,
        c_down: &ClipClamp,
        n_pos: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let ff = self.cfg.ff;
        let mu = ctx.matrix_units();
        let x_v = sc.x.view(0, &[n_pos * h])?;
        let h_bf16 = sc.h_bf16.view(0, &[n_pos * h])?;
        let h_f32 = sc.h_f32.view(0, &[n_pos * h])?;
        let ff_mid = sc.ff_mid_f32.view(0, &[n_pos * ff])?;
        let mid_bf16 = sc.mid_bf16.view(0, &[n_pos * ff])?;
        let mid_f32 = sc.mid_f32.view(0, &[n_pos * ff])?;
        let sub_v = sc.sub_f32.view(0, &[n_pos * h])?;

        k_mm::audio_rmsnorm_clamp(
            ctx,
            pass,
            &x_v,
            Some(norm_w),
            &h_bf16,
            k::needs_f32(up, n_pos, mu).then_some(&h_f32),
            h,
            n_pos,
            self.cfg.rms_eps,
            c_up.inp_min,
            c_up.inp_max,
        )?;
        pass.memory_barrier()?;

        k::proj_sets(ctx, pass, &h_f32, &h_bf16, &[(up, &ff_mid)], n_pos)?;
        pass.memory_barrier()?;

        k_mm::audio_clamp_silu_clamp(
            ctx,
            pass,
            &ff_mid,
            &mid_bf16,
            k::needs_f32(down, n_pos, mu).then_some(&mid_f32),
            ff,
            n_pos,
            c_up.out_min,
            c_up.out_max,
            c_down.inp_min,
            c_down.inp_max,
        )?;
        pass.memory_barrier()?;

        k::proj_sets(ctx, pass, &mid_f32, &mid_bf16, &[(down, &sub_v)], n_pos)?;
        pass.memory_barrier()?;

        k_mm::audio_post_res(
            ctx,
            pass,
            &sub_v,
            Some(post_w),
            out_w,
            &x_v,
            want_bf16.then_some(&h_bf16),
            h,
            n_pos,
            self.cfg.rms_eps,
            c_down.out_min,
            c_down.out_max,
            0.5,
        )?;
        pass.memory_barrier()
    }

    /// Encodes one <=30s log-mel chunk and returns `[n_out_tokens, proj_dim]` F32.
    pub fn encode_chunk(
        &self,
        ctx: &MetalContext,
        sc: &mut AudioScratch,
        chunk: &AudioMelChunk,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let n_frames = chunk.n_frames;
        ensure!(n_frames > 0 && chunk.n_mel == cfg.n_mel);
        ensure!(chunk.data.len() == n_frames * cfg.n_mel);
        let n_pos = sscp_output_frames(n_frames);
        let out_tokens = chunk.n_out_tokens.min(n_pos);
        ensure!(out_tokens > 0);
        sc.ensure_capacity(ctx, cfg, n_frames)?;

        sc.mel_f32
            .view(0, &[chunk.data.len()])?
            .write_bytes(bytemuck::cast_slice(&chunk.data))?;

        let mu = ctx.matrix_units();
        let pass = ctx.begin_concurrent()?;
        if n_pos <= AUDIO_SHORT_PASS_MAX_POS {
            pass.set_short();
        }

        // 1. SSCP stem: two stride-2 Conv2D + per-channel LayerNorm + ReLU.
        let t1 = (n_frames - 1) / 2 + 1;
        let f1 = (cfg.n_mel - 1) / 2 + 1;
        let sscp_mid_v = sc.sscp_mid.view(0, &[t1 * f1 * cfg.conv0_ch])?;
        let sscp_out_f32 = sc.sscp_out_f32.view(0, &[n_pos * h])?;
        let sscp_out_bf16 = sc.sscp_out_bf16.view(0, &[n_pos * h])?;
        let x_v = sc.x.view(0, &[n_pos * h])?;

        k_mm::audio_sscp_conv2d(
            ctx,
            &pass,
            &sc.mel_f32,
            &self.conv0_w,
            &self.conv0_norm_w,
            &sscp_mid_v,
            None,
            n_frames,
            cfg.n_mel,
            1,
            cfg.conv0_ch,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        k_mm::audio_sscp_conv2d(
            ctx,
            &pass,
            &sscp_mid_v,
            &self.conv1_w,
            &self.conv1_norm_w,
            &sscp_out_f32,
            Some(&sscp_out_bf16),
            t1,
            f1,
            cfg.conv0_ch,
            cfg.conv1_ch,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        k::proj_sets(
            ctx,
            &pass,
            &sscp_out_f32,
            &sscp_out_bf16,
            &[(&self.inp_proj, &x_v)],
            n_pos,
        )?;
        pass.memory_barrier()?;

        let q_scale = (1.0f32 / (cfg.head_dim as f32).sqrt()) / 2.0f32.ln();
        let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();

        let h_bf16 = sc.h_bf16.view(0, &[n_pos * h])?;
        let h_f32 = sc.h_f32.view(0, &[n_pos * h])?;
        let sub_v = sc.sub_f32.view(0, &[n_pos * h])?;
        let q_v = sc.q_f32.view(0, &[n_pos * h])?;
        let k_v = sc.k_f32.view(0, &[n_pos * h])?;
        let v_v = sc.v_f32.view(0, &[n_pos * h])?;
        let heads_bf16 = sc.heads_bf16.view(0, &[n_pos * h])?;
        let heads_f32 = sc.heads_f32.view(0, &[n_pos * h])?;
        let glu_in = sc.glu_in_f32.view(0, &[n_pos * 2 * h])?;
        let glu_out = sc.glu_out_f32.view(0, &[n_pos * h])?;

        // 2. 12 Conformer layers.
        for (il, l) in self.layers.iter().enumerate() {
            // FFN 1 (half-step).
            self.dispatch_ffn(
                ctx,
                &pass,
                sc,
                &l.ffn_norm,
                &l.ffn_up,
                &l.ffn_down,
                &l.ffn_post_norm,
                None,
                false,
                &l.c_ffn_up,
                &l.c_ffn_down,
                n_pos,
            )?;

            // Self-attention with precomputed sinusoidal RPE projections.
            if l.c_q.same_inp(&l.c_k) && l.c_q.same_inp(&l.c_v) {
                let need_f32 = k::needs_f32(&l.attn_q, n_pos, mu)
                    || k::needs_f32(&l.attn_k, n_pos, mu)
                    || k::needs_f32(&l.attn_v, n_pos, mu);
                k_mm::audio_rmsnorm_clamp(
                    ctx,
                    &pass,
                    &x_v,
                    Some(&l.attn_pre_norm),
                    &h_bf16,
                    need_f32.then_some(&h_f32),
                    h,
                    n_pos,
                    cfg.rms_eps,
                    l.c_q.inp_min,
                    l.c_q.inp_max,
                )?;
                pass.memory_barrier()?;
                k::proj_sets(
                    ctx,
                    &pass,
                    &h_f32,
                    &h_bf16,
                    &[(&l.attn_q, &q_v), (&l.attn_k, &k_v), (&l.attn_v, &v_v)],
                    n_pos,
                )?;
            } else {
                for (w, dst, cl) in [
                    (&l.attn_q, &q_v, &l.c_q),
                    (&l.attn_k, &k_v, &l.c_k),
                    (&l.attn_v, &v_v, &l.c_v),
                ] {
                    k_mm::audio_rmsnorm_clamp(
                        ctx,
                        &pass,
                        &x_v,
                        Some(&l.attn_pre_norm),
                        &h_bf16,
                        k::needs_f32(w, n_pos, mu).then_some(&h_f32),
                        h,
                        n_pos,
                        cfg.rms_eps,
                        cl.inp_min,
                        cl.inp_max,
                    )?;
                    pass.memory_barrier()?;
                    k::proj_sets(ctx, &pass, &h_f32, &h_bf16, &[(w, dst)], n_pos)?;
                    pass.memory_barrier()?;
                }
            }
            pass.memory_barrier()?;

            let ao_f32 = k::needs_f32(&l.attn_out, n_pos, mu);
            k_mm::audio_attn_rpe_128(
                ctx,
                &pass,
                &q_v,
                &k_v,
                &v_v,
                &self.rpe_k[il],
                &l.per_dim_scale,
                &heads_bf16,
                ao_f32.then_some(&heads_f32),
                cfg.n_head,
                n_pos,
                cfg.max_past,
                q_scale,
                k_scale,
                cfg.softcap,
                (l.c_q.out_min, l.c_q.out_max),
                (l.c_k.out_min, l.c_k.out_max),
                (l.c_v.out_min, l.c_v.out_max),
                (l.c_attn_out.inp_min, l.c_attn_out.inp_max),
            )?;
            pass.memory_barrier()?;

            k::proj_sets(
                ctx,
                &pass,
                &heads_f32,
                &heads_bf16,
                &[(&l.attn_out, &sub_v)],
                n_pos,
            )?;
            pass.memory_barrier()?;
            k_mm::audio_post_res(
                ctx,
                &pass,
                &sub_v,
                Some(&l.attn_post_norm),
                None,
                &x_v,
                None,
                h,
                n_pos,
                cfg.rms_eps,
                l.c_attn_out.out_min,
                l.c_attn_out.out_max,
                1.0,
            )?;
            pass.memory_barrier()?;

            // Convolution module.
            k_mm::audio_rmsnorm_clamp(
                ctx,
                &pass,
                &x_v,
                Some(&l.conv_pre_norm),
                &h_bf16,
                k::needs_f32(&l.conv_pw1, n_pos, mu).then_some(&h_f32),
                h,
                n_pos,
                cfg.rms_eps,
                l.c_conv_pw1.inp_min,
                l.c_conv_pw1.inp_max,
            )?;
            pass.memory_barrier()?;
            k::proj_sets(
                ctx,
                &pass,
                &h_f32,
                &h_bf16,
                &[(&l.conv_pw1, &glu_in)],
                n_pos,
            )?;
            pass.memory_barrier()?;
            k_mm::audio_clamp_glu(
                ctx,
                &pass,
                &glu_in,
                &glu_out,
                h,
                n_pos,
                l.c_conv_pw1.out_min,
                l.c_conv_pw1.out_max,
            )?;
            pass.memory_barrier()?;
            k_mm::audio_conv_dw5_norm_silu(
                ctx,
                &pass,
                &glu_out,
                &l.conv_dw,
                &l.conv_post_dw_norm,
                &h_bf16,
                k::needs_f32(&l.conv_pw2, n_pos, mu).then_some(&h_f32),
                h,
                n_pos,
                cfg.rms_eps,
                l.c_conv_pw2.inp_min,
                l.c_conv_pw2.inp_max,
            )?;
            pass.memory_barrier()?;
            k::proj_sets(ctx, &pass, &h_f32, &h_bf16, &[(&l.conv_pw2, &sub_v)], n_pos)?;
            pass.memory_barrier()?;
            k_mm::audio_post_res(
                ctx,
                &pass,
                &sub_v,
                None,
                None,
                &x_v,
                None,
                h,
                n_pos,
                cfg.rms_eps,
                l.c_conv_pw2.out_min,
                l.c_conv_pw2.out_max,
                1.0,
            )?;
            pass.memory_barrier()?;

            // FFN 2 (half-step) + layer output ln2.
            let is_final = il + 1 == cfg.n_layer;
            self.dispatch_ffn(
                ctx,
                &pass,
                sc,
                &l.ffn_norm_1,
                &l.ffn_up_1,
                &l.ffn_down_1,
                &l.ffn_post_norm_1,
                Some(&l.ln2),
                is_final,
                &l.c_ffn_up_1,
                &l.c_ffn_down_1,
                n_pos,
            )?;
        }

        // 3. Output projection + bias + unweighted RMSNorm + mm.a projection.
        let out_1536_f32 = sc.out_1536_f32.view(0, &[n_pos * cfg.out_proj_dim])?;
        let out_1536_bf16 = sc.out_1536_bf16.view(0, &[n_pos * cfg.out_proj_dim])?;
        let out_1536_norm =
            sc.out_1536_norm_f32.view(0, &[n_pos * cfg.out_proj_dim])?;
        let emb_out_v = sc.emb_out_f32.view(0, &[n_pos * cfg.proj_dim])?;

        k::proj_sets(
            ctx,
            &pass,
            &x_v,
            &h_bf16,
            &[(&self.out_proj, &out_1536_f32)],
            n_pos,
        )?;
        pass.memory_barrier()?;

        k_mm::audio_bias_rmsnorm(
            ctx,
            &pass,
            &out_1536_f32,
            &self.out_bias,
            &out_1536_bf16,
            k::needs_f32(&self.mm_proj, n_pos, mu).then_some(&out_1536_norm),
            cfg.out_proj_dim,
            n_pos,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;

        k::proj_sets(
            ctx,
            &pass,
            &out_1536_norm,
            &out_1536_bf16,
            &[(&self.mm_proj, &emb_out_v)],
            n_pos,
        )?;
        pass.commit_wait()?;

        let raw = emb_out_v.to_f32()?;
        Ok(raw[..out_tokens * cfg.proj_dim].to_vec())
    }
}
