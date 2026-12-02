//! Pure-f32 CPU reference implementations of Mistral Multimodal Embed kernels.
//!
//! Every Vulkan kernel in `src/kernels/vulkan/mistral_embed*.comp` is checked
//! against its reference function here (`tests/unit/mistral_embed.rs`).

use half::bf16;

/// Rounds `v` to BF16 (nearest-even) and widens back to f32.
#[inline]
pub fn q_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

/// PyTorch `F.rms_norm(x.float(), ..., eps).type_as(x) * weight`.
pub fn rmsnorm(x: &[f32], w: &[f32], rows: usize, h: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * h];
    for r in 0..rows {
        let xr = &x[r * h..(r + 1) * h];
        let sq: f32 = xr.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq / h as f32 + eps).sqrt();
        for c in 0..h {
            out[r * h + c] = q_bf16(q_bf16(xr[c] * inv) * w[c]);
        }
    }
    out
}

/// LayerNorm with weight and bias.
pub fn layernorm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    h: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * h];
    for r in 0..rows {
        let xr = &x[r * h..(r + 1) * h];
        let mean = xr.iter().sum::<f32>() / h as f32;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..h {
            out[r * h + c] = (xr[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

/// `C[m, n] = A[m, k] @ B[n, k]^T (+ bias[n])`.
pub fn linear(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let ar = &a[r * k..(r + 1) * k];
        for c in 0..n {
            let bc = &b[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += ar[i] * bc[i];
            }
            if let Some(bv) = bias {
                acc += bv[c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// Fused SwiGLU activation over stacked `[rows, 2*ff]`.
pub fn silu_mul_gu(gu: &[f32], rows: usize, ff: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * ff];
    for r in 0..rows {
        let row = &gu[r * 2 * ff..(r + 1) * 2 * ff];
        for c in 0..ff {
            let g = row[c];
            let u = row[ff + c];
            let sg = g / (1.0 + (-g).exp());
            out[r * ff + c] = sg * u;
        }
    }
    out
}

/// Exact erf GELU.
pub fn gelu_erf(x: &[f32]) -> Vec<f32> {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    x.iter()
        .map(|&v| {
            let z = f64::from(v) * inv_sqrt2;
            (0.5 * f64::from(v) * (1.0 + erf_f64(z))) as f32
        })
        .collect()
}

fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly =
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// In-place 1D interleaved RoPE on fused `qkv [rows, 3*h]`.
pub fn rope_1d_qkv(
    qkv: &mut [f32],
    positions: &[u32],
    rows: usize,
    h: usize,
    head_dim: usize,
    theta: f32,
) {
    let heads = h / head_dim;
    let half_d = head_dim / 2;
    for r in 0..rows {
        let pos = positions[r] as f32;
        let row = &mut qkv[r * 3 * h..(r + 1) * 3 * h];
        for which in 0..2 {
            for head in 0..heads {
                for p in 0..half_d {
                    let inv_freq = 1.0 / theta.powf((2 * p) as f32 / head_dim as f32);
                    let ang = pos * inv_freq;
                    let (s, c) = ang.sin_cos();
                    let idx = which * h + head * head_dim + 2 * p;
                    let (x0, x1) = (row[idx], row[idx + 1]);
                    row[idx] = x0 * c - x1 * s;
                    row[idx + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/// In-place 2D interleaved RoPE matching `precompute_freqs_cis_2d`.
pub fn rope_2d_qkv(
    qkv: &mut [f32],
    positions_hw: &[u32],
    rows: usize,
    h: usize,
    head_dim: usize,
    theta: f32,
) {
    let heads = h / head_dim;
    let half_d = head_dim / 2;
    let quarter_d = head_dim / 4;
    for r in 0..rows {
        let ph = positions_hw[2 * r] as f32;
        let pw = positions_hw[2 * r + 1] as f32;
        let row = &mut qkv[r * 3 * h..(r + 1) * 3 * h];
        for which in 0..2 {
            for head in 0..heads {
                for p in 0..half_d {
                    let (pos, freq_idx) = if p < quarter_d {
                        (ph, 2 * p)
                    } else {
                        (pw, 2 * (p - quarter_d) + 1)
                    };
                    let inv_freq =
                        1.0 / theta.powf((2 * freq_idx) as f32 / head_dim as f32);
                    let ang = pos * inv_freq;
                    let (s, c) = ang.sin_cos();
                    let idx = which * h + head * head_dim + 2 * p;
                    let (x0, x1) = (row[idx], row[idx + 1]);
                    row[idx] = x0 * c - x1 * s;
                    row[idx + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/// In-place 3D rotate-half RoPE matching `precompute_temporal_rope3d`.
pub fn rope_3d_qkv(
    qkv: &mut [f32],
    rows: usize,
    h: usize,
    head_dim: usize,
    grid_h: usize,
    grid_w: usize,
    theta: f32,
) {
    let heads = h / head_dim;
    let half_d = head_dim / 2;
    let n_h = half_d / 3;
    let n_w = half_d / 3;
    let n_t = half_d - n_h - n_w;
    let n_patches = grid_h * grid_w;
    for r in 0..rows {
        let t_pos = (r / n_patches) as f32;
        let p_idx = r % n_patches;
        let h_pos = (p_idx / grid_w) as f32;
        let w_pos = (p_idx % grid_w) as f32;
        let row = &mut qkv[r * 3 * h..(r + 1) * 3 * h];
        for which in 0..2 {
            for head in 0..heads {
                for i in 0..half_d {
                    let ang = if i < n_t {
                        t_pos * theta.powf(-(i as f32) / n_t as f32)
                    } else if i < n_t + n_h {
                        h_pos * theta.powf(-((i - n_t) as f32) / n_h as f32)
                    } else {
                        w_pos * theta.powf(-((i - n_t - n_h) as f32) / n_w as f32)
                    };
                    let c = q_bf16(ang.cos());
                    let s = q_bf16(ang.sin());
                    let idx0 = which * h + head * head_dim + i;
                    let idx1 = idx0 + half_d;
                    let (x0, x1) = (row[idx0], row[idx1]);
                    row[idx0] = x0 * c - x1 * s;
                    row[idx1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/// Packed segment attention (causal or bidirectional) over fused `qkv [rows, 3*h]`.
pub fn packed_attention(
    qkv: &[f32],
    segs: &[(usize, usize)],
    rows: usize,
    heads: usize,
    head_dim: usize,
    is_causal: bool,
) -> Vec<f32> {
    let h = heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; rows * h];
    for &(seg_start, seg_end) in segs {
        for q in seg_start..seg_end {
            let k_end = if is_causal { q + 1 } else { seg_end };
            for head in 0..heads {
                let q_off = q * 3 * h + head * head_dim;
                let mut scores = Vec::with_capacity(k_end - seg_start);
                let mut mx = f32::NEG_INFINITY;
                for k in seg_start..k_end {
                    let k_off = k * 3 * h + h + head * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qkv[q_off + d] * qkv[k_off + d];
                    }
                    let s = dot * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let out_off = q * h + head * head_dim;
                for (ki, &p) in scores.iter().enumerate() {
                    let k = seg_start + ki;
                    let v_off = k * 3 * h + 2 * h + head * head_dim;
                    let w = p * inv;
                    for d in 0..head_dim {
                        out[out_off + d] += w * qkv[v_off + d];
                    }
                }
            }
        }
    }
    out
}

/// 2x2 spatial unfold in `(d, kh, kw)` order matching `PatchMerger::forward`.
pub fn patch_merge_unfold(
    src: &[f32],
    grid_h: usize,
    grid_w: usize,
    d: usize,
) -> Vec<f32> {
    let mh = grid_h / 2;
    let mw = grid_w / 2;
    let mut out = vec![0.0f32; mh * mw * 4 * d];
    for mr in 0..mh {
        for mc in 0..mw {
            let m = mr * mw + mc;
            let p00 = (2 * mr) * grid_w + (2 * mc);
            let p01 = p00 + 1;
            let p10 = p00 + grid_w;
            let p11 = p10 + 1;
            for c in 0..d {
                let dst = m * 4 * d + 4 * c;
                out[dst] = src[p00 * d + c];
                out[dst + 1] = src[p01 * d + c];
                out[dst + 2] = src[p10 * d + c];
                out[dst + 3] = src[p11 * d + c];
            }
        }
    }
    out
}

/// Per-segment `amax` pooling.
pub fn pool_amax(src: &[f32], segs: &[(usize, usize)], h: usize) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; segs.len() * h];
    for (b, &(start, end)) in segs.iter().enumerate() {
        for r in start..end {
            for c in 0..h {
                out[b * h + c] = out[b * h + c].max(src[r * h + c]);
            }
        }
    }
    out
}

/// L2 normalization in f32 matching `F.normalize(..., p=2, dim=-1)`.
pub fn l2_normalize(src: &[f32], batch: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * d];
    for b in 0..batch {
        let row = &src[b * d..(b + 1) * d];
        let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        for c in 0..d {
            out[b * d + c] = row[c] * inv;
        }
    }
    out
}
