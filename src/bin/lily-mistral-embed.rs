//! CLI, parity probe, and benchmark tool for Mistral Multimodal Embed.
//!
//! Examples:
//! ```sh
//! lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B similarity \
//!   --text "iconic windmill" --text "a gothic cathedral" --text "a statue in a sunny square" \
//!   --image image_00.jpg --image image_01.jpg --video video_02.mp4
//!
//! lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B bench --iters 5
//!
//! lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B parity \
//!   --golden pytorch_golden.json --image image_00.jpg --image image_01.jpg --video video_02.mp4
//! ```

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::{Parser, Subcommand};

use lily::metal::MetalContext;
use lily::mistral_embed::{
    ImagePreprocessOptions, MistralEmbedModel, TransformKind, decode_video_file,
    preprocess_image_bytes, preprocess_rgb, preprocess_video_frames,
};
use lily::qwen4exp::image::RgbImage;

#[derive(Parser)]
#[command(
    name = "lily-mistral-embed",
    version,
    about = "Mistral Multimodal Embed CLI & benchmark"
)]
struct Cli {
    /// Path to the Mistral-Multimodal-Embed-1B checkpoint directory.
    #[arg(long)]
    model: PathBuf,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Embed texts, images, and/or videos and print cross-modal cosine similarities.
    Similarity {
        #[arg(long = "text")]
        texts: Vec<String>,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(long = "video")]
        videos: Vec<PathBuf>,
        #[arg(long)]
        image_size: Option<usize>,
        #[arg(long, default_value = "keep_ratio")]
        transform: TransformKind,
        #[arg(long)]
        video_size: Option<usize>,
        #[arg(long)]
        video_frames: Option<usize>,
    },
    /// Verify numerical parity against a PyTorch reference golden JSON.
    Parity {
        #[arg(long)]
        golden: PathBuf,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(long = "video")]
        videos: Vec<PathBuf>,
    },
    /// Benchmark text, image, and video embedding latency and throughput.
    Bench {
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long, default_value_t = 2)]
        warmup: usize,
        #[arg(long, default_value_t = 448)]
        image_size: usize,
        #[arg(long, default_value_t = 224)]
        video_size: usize,
        #[arg(long, default_value_t = 16)]
        video_frames: usize,
    },
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let diff: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
    let ref_sq: f32 = b.iter().map(|x| x * x).sum();
    (diff / ref_sq.max(1e-12)).sqrt()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let ctx = MetalContext::new().context("creating GPU context")?;
    let model = MistralEmbedModel::load(ctx, &cli.model)?;
    let defaults = model.defaults();

    match cli.cmd {
        Cmd::Similarity {
            texts,
            images,
            videos,
            image_size,
            transform,
            video_size,
            video_frames,
        } => {
            let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let text_embs = if !text_refs.is_empty() {
                let t0 = Instant::now();
                let (e, toks) = model.embed_text_strings(&text_refs, true)?;
                eprintln!(
                    "text: {} items ({toks} tokens) in {:.2} ms",
                    e.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
                e
            } else {
                Vec::new()
            };

            let img_opts = ImagePreprocessOptions {
                size: image_size.unwrap_or(defaults.image_size),
                transform,
                use_cv2_resize: defaults.use_cv2_resize,
                ..Default::default()
            };
            let img_embs = if !images.is_empty() {
                let t_pre = Instant::now();
                let pre = images
                    .iter()
                    .map(|p| {
                        let bytes = std::fs::read(p)
                            .with_context(|| format!("reading {}", p.display()))?;
                        preprocess_image_bytes(&bytes, model.config(), &img_opts)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let e = model.embed_images(&pre, true)?;
                eprintln!(
                    "image: {} items in {:.2} ms (preprocess {:.2} ms)",
                    e.len(),
                    t0.elapsed().as_secs_f64() * 1e3,
                    pre_ms
                );
                e
            } else {
                Vec::new()
            };

            let vid_opts = ImagePreprocessOptions {
                size: video_size.unwrap_or(defaults.video_size),
                transform,
                use_cv2_resize: defaults.use_cv2_resize,
                ..Default::default()
            };
            let nframes = video_frames.unwrap_or(defaults.video_num_frames);
            let vid_embs = if !videos.is_empty() {
                let t_pre = Instant::now();
                let pre = videos
                    .iter()
                    .map(|p| {
                        let frames = decode_video_file(p, nframes)?;
                        preprocess_video_frames(&frames, model.config(), &vid_opts)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let e = model.embed_videos(&pre, true)?;
                eprintln!(
                    "video: {} clips ({nframes} frames) in {:.2} ms (decode+pre {:.2} ms)",
                    e.len(),
                    t0.elapsed().as_secs_f64() * 1e3,
                    pre_ms
                );
                e
            } else {
                Vec::new()
            };

            if !img_embs.is_empty() && !text_embs.is_empty() {
                println!("image_text_similarity:");
                for (i, ie) in img_embs.iter().enumerate() {
                    let row: Vec<String> = text_embs
                        .iter()
                        .map(|te| format!("{:.4}", dot(ie, te)))
                        .collect();
                    println!("  img[{i}]: [{}]", row.join(", "));
                }
            }
            if !vid_embs.is_empty() && !text_embs.is_empty() {
                println!("video_text_similarity:");
                for (i, ve) in vid_embs.iter().enumerate() {
                    let row: Vec<String> = text_embs
                        .iter()
                        .map(|te| format!("{:.4}", dot(ve, te)))
                        .collect();
                    println!("  vid[{i}]: [{}]", row.join(", "));
                }
            }
        }
        Cmd::Parity { golden, images, videos } => {
            let raw = std::fs::read(&golden)
                .with_context(|| format!("reading {}", golden.display()))?;
            let g: serde_json::Value = serde_json::from_slice(&raw)?;
            let texts: Vec<String> = serde_json::from_value(g["texts"].clone())?;
            let ref_token_ids: Vec<Vec<u32>> =
                serde_json::from_value(g["token_ids"].clone())?;

            // Verify tokenizer exact match.
            for (i, (t, ref_ids)) in texts.iter().zip(&ref_token_ids).enumerate() {
                let got = model.tokenizer().encode(t)?;
                ensure!(
                    &got == ref_ids,
                    "tokenizer mismatch on text {i}: got {got:?} != ref {ref_ids:?}"
                );
            }
            println!("tokenizer: EXACT match on all {} texts", texts.len());

            let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let (got_text, _) = model.embed_text_strings(&text_refs, true)?;

            let img_opts = ImagePreprocessOptions {
                size: defaults.image_size,
                transform: defaults.image_transform,
                use_cv2_resize: defaults.use_cv2_resize,
                ..Default::default()
            };
            let pre_imgs = images
                .iter()
                .map(|p| {
                    let bytes = std::fs::read(p)?;
                    preprocess_image_bytes(&bytes, model.config(), &img_opts)
                })
                .collect::<Result<Vec<_>>>()?;
            let got_img = if !pre_imgs.is_empty() {
                model.embed_images(&pre_imgs, true)?
            } else {
                Vec::new()
            };

            let vid_opts = ImagePreprocessOptions {
                size: defaults.video_size,
                transform: defaults.image_transform,
                use_cv2_resize: defaults.use_cv2_resize,
                ..Default::default()
            };
            let pre_vids = videos
                .iter()
                .map(|p| {
                    let frames = decode_video_file(p, defaults.video_num_frames)?;
                    preprocess_video_frames(&frames, model.config(), &vid_opts)
                })
                .collect::<Result<Vec<_>>>()?;
            let got_vid = if !pre_vids.is_empty() {
                model.embed_videos(&pre_vids, true)?
            } else {
                Vec::new()
            };

            for ref_name in ["bf16", "f32"] {
                let ref_text: Vec<Vec<f32>> =
                    serde_json::from_value(g[ref_name]["text_embeds"].clone())?;
                let mut min_cos = 1.0f32;
                let mut max_rl2 = 0.0f32;
                for (a, b) in got_text.iter().zip(&ref_text) {
                    min_cos = min_cos.min(dot(a, b));
                    max_rl2 = max_rl2.max(rel_l2(a, b));
                }
                println!(
                    "vs {ref_name} text : min_cos={min_cos:.6} max_rel_l2={max_rl2:.6}"
                );

                if !got_img.is_empty() {
                    let ref_img: Vec<Vec<f32>> =
                        serde_json::from_value(g[ref_name]["image_embeds"].clone())?;
                    let mut min_cos = 1.0f32;
                    let mut max_rl2 = 0.0f32;
                    for (a, b) in got_img.iter().zip(&ref_img) {
                        min_cos = min_cos.min(dot(a, b));
                        max_rl2 = max_rl2.max(rel_l2(a, b));
                    }
                    println!(
                        "vs {ref_name} image: min_cos={min_cos:.6} max_rel_l2={max_rl2:.6}"
                    );
                }
                if !got_vid.is_empty() {
                    let ref_vid: Vec<Vec<f32>> =
                        serde_json::from_value(g[ref_name]["video_embeds"].clone())?;
                    let mut min_cos = 1.0f32;
                    let mut max_rl2 = 0.0f32;
                    for (a, b) in got_vid.iter().zip(&ref_vid) {
                        min_cos = min_cos.min(dot(a, b));
                        max_rl2 = max_rl2.max(rel_l2(a, b));
                    }
                    println!(
                        "vs {ref_name} video: min_cos={min_cos:.6} max_rel_l2={max_rl2:.6}"
                    );
                }
            }

            if !got_img.is_empty() {
                println!("lily image_text_sim:");
                for ie in &got_img {
                    let row: Vec<String> = got_text
                        .iter()
                        .map(|te| format!("{:.4}", dot(ie, te)))
                        .collect();
                    println!("  [{}]", row.join(", "));
                }
            }
            if !got_vid.is_empty() {
                println!("lily video_text_sim:");
                for ve in &got_vid {
                    let row: Vec<String> = got_text
                        .iter()
                        .map(|te| format!("{:.4}", dot(ve, te)))
                        .collect();
                    println!("  [{}]", row.join(", "));
                }
            }
        }
        Cmd::Bench { iters, warmup, image_size, video_size, video_frames } => {
            // Deterministic synthetic images & texts for reproducible cross-machine benchmarks.
            let short_texts = vec!["iconic windmill"; 1];
            let batch32_texts: Vec<String> = (0..32)
                .map(|i| {
                    format!(
                        "A detailed photograph #{i} of a historic European windmill overlooking sunlit canals and green meadows."
                    )
                })
                .collect();
            let batch32_refs: Vec<&str> =
                batch32_texts.iter().map(String::as_str).collect();
            let long_text = "The quick brown fox jumps over the lazy dog near the sunlit river bank. "
                .repeat(32);
            let long_refs = vec![long_text.as_str()];

            let make_rgb = |w: usize, h: usize, seed: usize| -> Result<RgbImage> {
                let mut data = vec![0u8; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        let o = (y * w + x) * 3;
                        data[o] = ((x * 7 + y * 3 + seed * 19) & 0xff) as u8;
                        data[o + 1] = ((x * 5 + y * 11 + seed * 31) & 0xff) as u8;
                        data[o + 2] = ((x * 13 + y * 2 + seed * 43) & 0xff) as u8;
                    }
                }
                RgbImage::new(w, h, data)
            };

            let img_opts = ImagePreprocessOptions {
                size: image_size,
                transform: TransformKind::Squash,
                use_cv2_resize: true,
                ..Default::default()
            };
            let img1 = vec![preprocess_rgb(
                &make_rgb(image_size, image_size, 1)?,
                model.config(),
                &img_opts,
            )?];
            let img8: Vec<_> = (0..8)
                .map(|i| {
                    preprocess_rgb(
                        &make_rgb(image_size, image_size, i)?,
                        model.config(),
                        &img_opts,
                    )
                })
                .collect::<Result<_>>()?;

            let vid_opts = ImagePreprocessOptions {
                size: video_size,
                transform: TransformKind::Squash,
                use_cv2_resize: true,
                ..Default::default()
            };
            let vframes: Vec<_> = (0..video_frames)
                .map(|i| make_rgb(video_size, video_size, i))
                .collect::<Result<_>>()?;
            let vid1 =
                vec![preprocess_video_frames(&vframes, model.config(), &vid_opts)?];

            let bench = |name: &str,
                         units: f64,
                         unit_name: &str,
                         f: &dyn Fn() -> Result<()>|
             -> Result<()> {
                for _ in 0..warmup {
                    f()?;
                }
                let mut times = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    f()?;
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                let min = times[0];
                let rate = units / (med / 1e3);
                println!(
                    "{name:<32} median={med:7.2} ms  min={min:7.2} ms  ({rate:8.1} {unit_name}/s)"
                );
                Ok(())
            };

            let (_, short_toks) = model.embed_text_strings(&short_texts, true)?;
            let (_, batch32_toks) = model.embed_text_strings(&batch32_refs, true)?;
            let (_, long_toks) = model.embed_text_strings(&long_refs, true)?;

            bench(&format!("text 1x ({short_toks} tok)"), 1.0, "req", &|| {
                model.embed_text_strings(&short_texts, true)?;
                Ok(())
            })?;
            bench(&format!("text 32x ({batch32_toks} tok)"), 32.0, "text", &|| {
                model.embed_text_strings(&batch32_refs, true)?;
                Ok(())
            })?;
            bench(
                &format!("text long 1x ({long_toks} tok)"),
                long_toks as f64,
                "tok",
                &|| {
                    model.embed_text_strings(&long_refs, true)?;
                    Ok(())
                },
            )?;
            bench(
                &format!("image 1x ({image_size}x{image_size})"),
                1.0,
                "img",
                &|| {
                    model.embed_images(&img1, true)?;
                    Ok(())
                },
            )?;
            bench(
                &format!("image 8x ({image_size}x{image_size})"),
                8.0,
                "img",
                &|| {
                    model.embed_images(&img8, true)?;
                    Ok(())
                },
            )?;
            bench(
                &format!("video 1x ({video_frames}f {video_size}x{video_size})"),
                1.0,
                "clip",
                &|| {
                    model.embed_videos(&vid1, true)?;
                    Ok(())
                },
            )?;
        }
    }
    Ok(())
}
