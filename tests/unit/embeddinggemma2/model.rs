use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{
    assert_close, eg2_attention, eg2_gelu_tanh, eg2_l2_normalize, eg2_mean_pool,
    eg2_rmsnorm_row, eg2_rope_neox,
};
use crate::embeddinggemma2::config::{Config, Pooling};
use crate::gguf::{GgmlType, dequantize};
use crate::kernels::glm53::QWeight;

fn put_f16(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
}

fn rand_qweight(
    ctx: &MetalContext,
    rng: &mut StdRng,
    ty: GgmlType,
    cols: usize,
    rows: usize,
    scale: f32,
) -> (QWeight, Vec<f32>) {
    let nb = (rows * cols) / ty.block_values();
    let bb = ty.block_bytes();
    let mut raw = vec![0u8; nb * bb];
    for b in &mut raw {
        *b = rng.r#gen();
    }
    for blk in raw.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 => put_f16(blk, 0, rng.gen_range(0.001..scale)),
            GgmlType::Bf16 => {
                blk.copy_from_slice(
                    &bf16::from_f32(rng.gen_range(-scale..scale))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.001..scale));
                put_f16(blk, 2, rng.gen_range(0.001..scale));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.0005..scale)),
            other => panic!("unexpected synthetic weight type {other:?}"),
        }
    }
    let mut cpu = vec![0.0f32; rows * cols];
    dequantize(ty, &raw, &mut cpu).unwrap();
    let qw = QWeight::from_bytes(ctx, &raw, ty, cols, rows).unwrap();
    (qw, cpu)
}

fn rand_f32(
    ctx: &MetalContext,
    rng: &mut StdRng,
    len: usize,
    lo: f32,
    hi: f32,
) -> (Tensor, Vec<f32>) {
    let v: Vec<f32> = (0..len).map(|_| rng.gen_range(lo..hi)).collect();
    let t = Tensor::from_f32(ctx, &v, &[len]).unwrap();
    (t, v)
}

fn matmul(w: &[f32], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0f32;
            for l in 0..k {
                s += x[r * k + l] * w[c * k + l];
            }
            out[r * n + c] = s;
        }
    }
    out
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn synthetic_2layer_cpu(
    cfg: &Config,
    seqs: &[&[u32]],
    embed_w: &[f32],
    ple_proj_w: &[f32],
    ple_norm_w: &[f32],
    out_norm_w: &[f32],
    out_w: &[f32],
    layer_ws: &[(
        Vec<f32>, // attn_norm
        Vec<f32>, // q
        Vec<f32>, // k
        Vec<f32>, // v
        Vec<f32>, // attn_out
        Vec<f32>, // q_norm
        Vec<f32>, // k_norm
        Vec<f32>, // post_attn_norm
        Vec<f32>, // ffn_norm
        Vec<f32>, // ffn_gate
        Vec<f32>, // ffn_up
        Vec<f32>, // ffn_down
        Vec<f32>, // post_ffw_norm
        Vec<f32>, // inp_gate
        Vec<f32>, // proj
        Vec<f32>, // post_norm
        Vec<f32>, // out_scale
    )],
) -> Vec<Vec<f32>> {
    let batch = PackedBatch::pack(seqs, cfg.vocab, cfg.context_length).unwrap();
    let m = batch.total_tokens();
    let h = cfg.hidden;
    let ple_d = cfg.ple_dim;

    let mut x = vec![0.0f32; m * h];
    let sqrt_h = (h as f32).sqrt();
    for (r, &tok) in batch.tokens.iter().enumerate() {
        let src = &embed_w[tok as usize * h..(tok as usize + 1) * h];
        for c in 0..h {
            x[r * h + c] = src[c] * sqrt_h;
        }
    }

    let ple_raw = matmul(ple_proj_w, &x, m, h, cfg.n_layer * ple_d);
    let mut ple = vec![vec![0.0f32; m * ple_d]; cfg.n_layer];
    for r in 0..m {
        for (il, p_il) in ple.iter_mut().enumerate() {
            let src = &ple_raw
                [(r * cfg.n_layer + il) * ple_d..(r * cfg.n_layer + il + 1) * ple_d];
            let scaled: Vec<f32> = src.iter().map(|&v| v / sqrt_h).collect();
            let normed = eg2_rmsnorm_row(&scaled, Some(ple_norm_w), cfg.rms_eps);
            p_il[r * ple_d..(r + 1) * ple_d].copy_from_slice(&normed);
        }
    }

    for (il, lw) in layer_ws.iter().enumerate() {
        let (
            attn_norm,
            q_w,
            k_w,
            v_w,
            ao_w,
            q_norm,
            k_norm,
            pa_norm,
            ffn_norm,
            fg_w,
            fu_w,
            fd_w,
            pf_norm,
            ig_w,
            proj_w,
            post_norm,
            out_scale,
        ) = lw;
        let nh = cfg.n_head;
        let kvh = cfg.n_head_kv[il];
        let d = cfg.head_dim_of(il);
        let hw = if cfg.swa[il] { cfg.half_window } else { 0 };
        let base = cfg.rope_base_of(il);

        let mut hn = vec![0.0f32; m * h];
        for r in 0..m {
            let row =
                eg2_rmsnorm_row(&x[r * h..(r + 1) * h], Some(attn_norm), cfg.rms_eps);
            hn[r * h..(r + 1) * h].copy_from_slice(&row);
        }

        let mut q = matmul(q_w, &hn, m, h, nh * d);
        let mut k = matmul(k_w, &hn, m, h, kvh * d);
        let mut v = matmul(v_w, &hn, m, h, kvh * d);
        for r in 0..m {
            for hi in 0..nh {
                let s = (r * nh + hi) * d;
                let mut qh = eg2_rmsnorm_row(&q[s..s + d], Some(q_norm), cfg.rms_eps);
                eg2_rope_neox(&mut qh, batch.positions[r], base);
                q[s..s + d].copy_from_slice(&qh);
            }
            for khi in 0..kvh {
                let s = (r * kvh + khi) * d;
                let mut kh = eg2_rmsnorm_row(&k[s..s + d], Some(k_norm), cfg.rms_eps);
                eg2_rope_neox(&mut kh, batch.positions[r], base);
                k[s..s + d].copy_from_slice(&kh);
                let vh = eg2_rmsnorm_row(&v[s..s + d], None, cfg.rms_eps);
                v[s..s + d].copy_from_slice(&vh);
            }
        }

        let heads = eg2_attention(&q, &k, &v, &batch.seq_bounds, nh, kvh, d, hw);
        let ao = matmul(ao_w, &heads, m, nh * d, h);
        for r in 0..m {
            let n =
                eg2_rmsnorm_row(&ao[r * h..(r + 1) * h], Some(pa_norm), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }

        let mut ffn_in = vec![0.0f32; m * h];
        for r in 0..m {
            let row =
                eg2_rmsnorm_row(&x[r * h..(r + 1) * h], Some(ffn_norm), cfg.rms_eps);
            ffn_in[r * h..(r + 1) * h].copy_from_slice(&row);
        }
        let g = matmul(fg_w, &ffn_in, m, h, cfg.ff);
        let u = matmul(fu_w, &ffn_in, m, h, cfg.ff);
        let mid: Vec<f32> =
            g.iter().zip(&u).map(|(&a, &b)| eg2_gelu_tanh(a) * b).collect();
        let fo = matmul(fd_w, &mid, m, cfg.ff, h);
        for r in 0..m {
            let n =
                eg2_rmsnorm_row(&fo[r * h..(r + 1) * h], Some(pf_norm), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] += n[c];
            }
        }

        let ig = matmul(ig_w, &x, m, h, ple_d);
        let g_ple: Vec<f32> =
            ig.iter().zip(&ple[il]).map(|(&a, &b)| eg2_gelu_tanh(a) * b).collect();
        let po = matmul(proj_w, &g_ple, m, ple_d, h);
        for r in 0..m {
            let n =
                eg2_rmsnorm_row(&po[r * h..(r + 1) * h], Some(post_norm), cfg.rms_eps);
            for c in 0..h {
                x[r * h + c] = (x[r * h + c] + n[c]) * out_scale[0];
            }
        }
    }

    let mut hf = vec![0.0f32; m * h];
    for r in 0..m {
        let row =
            eg2_rmsnorm_row(&x[r * h..(r + 1) * h], Some(out_norm_w), cfg.rms_eps);
        hf[r * h..(r + 1) * h].copy_from_slice(&row);
    }
    let pooled = eg2_mean_pool(&hf, &batch.seq_starts, h);
    let raw = matmul(out_w, &pooled, batch.batch_size, h, cfg.embd_out);
    (0..batch.batch_size)
        .map(|bi| {
            let mut v = raw[bi * cfg.embd_out..(bi + 1) * cfg.embd_out].to_vec();
            eg2_l2_normalize(&mut v);
            v
        })
        .collect()
}

#[test]
fn synthetic_2layer_swa_and_full_matches_cpu_and_packed_invariant() {
    let ctx = MetalContext::new().expect("MetalContext");
    let mut rng = StdRng::seed_from_u64(42);
    let cfg = Config {
        n_layer: 2,
        hidden: 512,
        ple_dim: 512,
        embd_out: 768,
        vocab: 64,
        ff: 512,
        n_head: 4,
        swa: vec![true, false],
        n_head_kv: vec![2, 1],
        head_dim: 512,
        head_dim_swa: 256,
        window: 8,
        half_window: 4,
        rope_base: 1e6,
        rope_base_swa: 1e4,
        rms_eps: 1e-6,
        context_length: 2048,
        pooling: Pooling::Mean,
        bos: 2,
        eos: 1,
        add_bos: true,
        add_eos: true,
    };

    for wt in [GgmlType::Bf16, GgmlType::Q8_0] {
        let (embed, embed_cpu) =
            rand_qweight(&ctx, &mut rng, wt, cfg.hidden, cfg.vocab, 0.05);
        let (ple_proj, ple_proj_cpu) = rand_qweight(
            &ctx,
            &mut rng,
            GgmlType::Bf16,
            cfg.hidden,
            cfg.n_layer * cfg.ple_dim,
            0.04,
        );
        let (ple_norm, ple_norm_cpu) = rand_f32(&ctx, &mut rng, cfg.ple_dim, 0.8, 1.4);
        let (out_norm, out_norm_cpu) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
        let (output, out_cpu) =
            rand_qweight(&ctx, &mut rng, wt, cfg.hidden, cfg.embd_out, 0.04);

        let mut layers = Vec::with_capacity(2);
        let mut cpu_layers = Vec::with_capacity(2);
        for il in 0..2 {
            let qw = cfg.q_width(il);
            let kvw = cfg.kv_width(il);
            let d = cfg.head_dim_of(il);
            let (attn_norm, c_an) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
            let (q, c_q) = rand_qweight(&ctx, &mut rng, wt, cfg.hidden, qw, 0.04);
            let (k, c_k) = rand_qweight(&ctx, &mut rng, wt, cfg.hidden, kvw, 0.04);
            let (v, c_v) = rand_qweight(&ctx, &mut rng, wt, cfg.hidden, kvw, 0.04);
            let (attn_out, c_ao) =
                rand_qweight(&ctx, &mut rng, wt, qw, cfg.hidden, 0.04);
            let (q_norm, c_qn) = rand_f32(&ctx, &mut rng, d, 0.8, 1.4);
            let (k_norm, c_kn) = rand_f32(&ctx, &mut rng, d, 0.8, 1.4);
            let (post_attn_norm, c_pa) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
            let (ffn_norm, c_fn) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
            let (ffn_gate, c_fg) =
                rand_qweight(&ctx, &mut rng, wt, cfg.hidden, cfg.ff, 0.04);
            let (ffn_up, c_fu) =
                rand_qweight(&ctx, &mut rng, wt, cfg.hidden, cfg.ff, 0.04);
            let (ffn_down, c_fd) =
                rand_qweight(&ctx, &mut rng, wt, cfg.ff, cfg.hidden, 0.04);
            let (post_ffw_norm, c_pf) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
            let (inp_gate, c_ig) =
                rand_qweight(&ctx, &mut rng, wt, cfg.hidden, cfg.ple_dim, 0.04);
            let (proj, c_pr) =
                rand_qweight(&ctx, &mut rng, wt, cfg.ple_dim, cfg.hidden, 0.04);
            let (post_norm, c_pn) = rand_f32(&ctx, &mut rng, cfg.hidden, 0.8, 1.4);
            let (out_scale, c_os) = rand_f32(&ctx, &mut rng, 1, 0.7, 0.9);
            layers.push(LayerW {
                attn_norm,
                q,
                k,
                v,
                attn_out,
                q_norm,
                k_norm,
                post_attn_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                inp_gate,
                proj,
                post_norm,
                out_scale,
            });
            cpu_layers.push((
                c_an, c_q, c_k, c_v, c_ao, c_qn, c_kn, c_pa, c_fn, c_fg, c_fu, c_fd,
                c_pf, c_ig, c_pr, c_pn, c_os,
            ));
        }

        let model = EmbeddingGemma2Model::from_parts(
            &ctx,
            cfg.clone(),
            layers,
            embed,
            ple_proj,
            ple_norm,
            out_norm,
            output,
        )
        .unwrap();
        let mut sc = model.new_scratch(&ctx, 128, 8).unwrap();

        let s0 = [2u32, 5, 9, 13, 19, 25, 1];
        let s1 = [2u32, 3, 7, 11, 15, 21, 27, 33, 41, 45, 51, 55, 1]; // > half_window=4
        let s2 = [2u32, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 61, 62, 63, 4, 8, 16, 1];

        let cpu_packed = synthetic_2layer_cpu(
            &cfg,
            &[&s0, &s1, &s2],
            &embed_cpu,
            &ple_proj_cpu,
            &ple_norm_cpu,
            &out_norm_cpu,
            &out_cpu,
            &cpu_layers,
        );
        let gpu_packed = model
            .embed_token_batches(&ctx, &mut sc, &[&s0, &s1, &s2], None, true)
            .unwrap();
        assert_eq!(gpu_packed.len(), 3);
        for (i, (g, c)) in gpu_packed.iter().zip(&cpu_packed).enumerate() {
            let dot: f32 = g.iter().zip(c).map(|(a, b)| a * b).sum();
            assert!(dot > 0.999, "type {wt:?} seq {i} cosine {dot}");
            assert_close(g, c, 2e-2, 2e-2);
        }

        // Packed batch vs single-sequence runs must agree tightly (strict sequence isolation).
        for (i, seq) in [s0.as_slice(), s1.as_slice(), s2.as_slice()].iter().enumerate()
        {
            let single =
                model.embed_token_batches(&ctx, &mut sc, &[seq], None, true).unwrap();
            let dot: f32 =
                gpu_packed[i].iter().zip(&single[0]).map(|(a, b)| a * b).sum();
            assert!(dot > 0.9999, "packed vs single seq {i} cosine {dot}");
        }

        // Matryoshka truncation to 256 dims + L2 normalize.
        let m256 =
            model.embed_token_batches(&ctx, &mut sc, &[&s0], Some(256), true).unwrap();
        assert_eq!(m256[0].len(), 256);
        let norm256: f32 = m256[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm256 - 1.0).abs() < 1e-4, "norm256 {norm256}");
    }
}
