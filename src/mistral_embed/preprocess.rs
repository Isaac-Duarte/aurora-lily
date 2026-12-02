//! Host-side image and video preprocessing for Mistral Multimodal Embed.
//!
//! Reproduces `image_transforms.py` and `processing_mistral_contrastive.py`:
//! - Decodes PNG/JPEG via [`crate::qwen4exp::image::decode_image`] (safe header
//!   checks, no untrusted allocation).
//! - Converts RGB uint8 to float32 in `[0, 1]` (`u8 / 255.0`), resizes with
//!   exact OpenCV `INTER_AREA` (matching `use_cv2_resize=True`, the checkpoint
//!   default) or Pillow-compatible bicubic (`use_cv2_resize=False`), and
//!   normalizes with `IMAGE_MEAN` / `IMAGE_STD`.
//! - Supports `keep_ratio` (longest side to `size`, both sides rounded **up**
//!   to multiples of `patch_size * spatial_merge_size = 28`), `squash`, and
//!   `center_crop`.
//! - Packs `[grid_h * grid_w, patch_in_dim_padded]` BF16 rows in `(c, dy, dx)`
//!   order matching `Conv2d(3, 1024, 14, 14)` so `patch_conv` runs directly as
//!   one 64-aligned GEMM.
//! - Decodes videos via `ffprobe`/`ffmpeg` into `num_frames` evenly spaced RGB
//!   frames (`linspace(0, total - 1, num_frames).round_ties_even()`), or accepts
//!   already-decoded RGB frames directly.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use rayon::prelude::*;

use super::config::{Config, TransformKind};
use crate::qwen4exp::image::{ImageLimits, RgbImage, decode_image, resize_bicubic};

/// Per-channel RGB normalization mean (`image_transforms.py::IMAGE_MEAN`).
#[allow(clippy::excessive_precision)]
pub const IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// Per-channel RGB normalization std (`image_transforms.py::IMAGE_STD`).
#[allow(clippy::excessive_precision)]
pub const IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Maximum encoded video payload size accepted from an API request (128 MiB).
pub const MAX_VIDEO_BYTES: usize = 128 << 20;
/// Maximum frames allowed in a single video clip.
pub const MAX_VIDEO_FRAMES: usize = 128;
/// Maximum longest-edge resize target accepted by preprocessing (pixels).
pub const MAX_RESIZE_EDGE: usize = 2048;

/// Options controlling image/frame preprocessing.
#[derive(Clone, Copy, Debug)]
pub struct ImagePreprocessOptions {
    pub size: usize,
    pub transform: TransformKind,
    pub use_cv2_resize: bool,
    pub limits: ImageLimits,
}

impl Default for ImagePreprocessOptions {
    fn default() -> Self {
        Self {
            size: 448,
            transform: TransformKind::KeepRatio,
            use_cv2_resize: true,
            limits: ImageLimits::default(),
        }
    }
}

/// One preprocessed image ready for GPU upload.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// `[grid_h * grid_w, patch_in_dim_padded]` BF16 patch rows in `(c, dy, dx)`
    /// order, zero-padded from `3 * patch_size^2` (588) to a multiple of 64 (640).
    pub patches_bf16: Vec<u16>,
    /// Patch grid height (`resized_h / patch_size`).
    pub grid_h: usize,
    /// Patch grid width (`resized_w / patch_size`).
    pub grid_w: usize,
    /// Resized pixel dimensions `(height, width)`.
    pub resized_hw: (usize, usize),
    /// Padded width of each patch row (640).
    pub row_width: usize,
}

impl PreprocessedImage {
    pub fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    pub fn merged_grid(&self, merge: usize) -> (usize, usize) {
        (self.grid_h / merge, self.grid_w / merge)
    }
}

/// One preprocessed video clip: `T` frames of identical resized dimensions.
#[derive(Clone, Debug)]
pub struct PreprocessedVideo {
    pub frames: Vec<PreprocessedImage>,
    pub grid_h: usize,
    pub grid_w: usize,
}

/// Computes target `(new_h, new_w)` for `keep_ratio` matching `_KeepRatioResize`.
pub fn keep_ratio_target_hw(
    src_h: usize,
    src_w: usize,
    max_size: usize,
    grid_unit: usize,
) -> Result<(usize, usize)> {
    ensure!(src_h > 0 && src_w > 0, "empty image {src_h}x{src_w}");
    ensure!(max_size > 0 && grid_unit > 0, "invalid max_size/grid_unit");
    let scale = max_size as f64 / src_h.max(src_w) as f64;
    let raw_h = ((src_h as f64 * scale).round_ties_even() as isize).max(1) as usize;
    let raw_w = ((src_w as f64 * scale).round_ties_even() as isize).max(1) as usize;
    let new_h = ((raw_h - 1) / grid_unit + 1) * grid_unit;
    let new_w = ((raw_w - 1) / grid_unit + 1) * grid_unit;
    Ok((new_h, new_w))
}

/// Exact OpenCV `INTER_AREA` resize on float32 `[h, w, 3]` RGB images.
///
/// Downscaling computes exact pixel-area overlap weights (separable horizontal
/// then vertical), matching OpenCV's `resizeArea` for float32 inputs. Upscaling
/// along an axis uses OpenCV's `INTER_AREA` zoom rule (point-weighted area
/// interpolation: `sx = floor(dx * scale)`, blending with `sx + 1` only when
/// the destination pixel straddles a source pixel boundary).
pub fn resize_area_f32(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return src.to_vec();
    }

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3].
    let horiz = if src_w == dst_w {
        src.to_vec()
    } else {
        let taps_x = build_area_taps(src_w, dst_w);
        let mut tmp = vec![0.0f32; src_h * dst_w * 3];
        for y in 0..src_h {
            let srow = &src[y * src_w * 3..(y + 1) * src_w * 3];
            let drow = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (dx, tap) in taps_x.iter().enumerate() {
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                for &(sx, w) in tap {
                    let o = sx * 3;
                    r += srow[o] * w;
                    g += srow[o + 1] * w;
                    b += srow[o + 2] * w;
                }
                let doff = dx * 3;
                drow[doff] = r;
                drow[doff + 1] = g;
                drow[doff + 2] = b;
            }
        }
        tmp
    };

    if src_h == dst_h {
        return horiz;
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3].
    let taps_y = build_area_taps(src_h, dst_h);
    let mut dst = vec![0.0f32; dst_h * dst_w * 3];
    let row_len = dst_w * 3;
    for (dy, tap) in taps_y.iter().enumerate() {
        let drow = &mut dst[dy * row_len..(dy + 1) * row_len];
        for &(sy, w) in tap {
            let srow = &horiz[sy * row_len..(sy + 1) * row_len];
            for (d, &s) in drow.iter_mut().zip(srow.iter()) {
                *d += s * w;
            }
        }
    }
    dst
}

fn build_area_taps(src_len: usize, dst_len: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src_len as f64 / dst_len as f64;
    let inv_scale = 1.0 / scale;
    let mut taps = Vec::with_capacity(dst_len);
    if scale >= 1.0 {
        // Exact area averaging (OpenCV INTER_AREA downscale).
        for d in 0..dst_len {
            let fsx1 = d as f64 * scale;
            let fsx2 = fsx1 + scale;
            let sx1 = fsx1.ceil() as usize;
            let sx2 = fsx2.floor() as usize;
            let mut row = Vec::new();
            let sx1_clamped = sx1.min(src_len);
            if sx1_clamped > 0 && (sx1 as f64 - fsx1) > 1e-3 {
                let s0 = sx1_clamped - 1;
                let w = ((sx1 as f64 - fsx1) * inv_scale) as f32;
                row.push((s0, w));
            }
            for s in sx1_clamped..sx2.min(src_len) {
                row.push((s, inv_scale as f32));
            }
            if sx2 < src_len && (fsx2 - sx2 as f64) > 1e-3 {
                let w = ((fsx2 - sx2 as f64) * inv_scale) as f32;
                row.push((sx2, w));
            }
            // Renormalize to handle boundary clamping / floating point rounding.
            let sum: f32 = row.iter().map(|&(_, w)| w).sum();
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for (_, w) in &mut row {
                    *w *= inv;
                }
            } else {
                let s = (fsx1.floor() as usize).min(src_len - 1);
                row.push((s, 1.0));
            }
            taps.push(row);
        }
    } else {
        // OpenCV INTER_AREA upscale (`inv_scale = dst_len / src_len > 1`).
        for d in 0..dst_len {
            let fsx = (d as f64) * scale;
            let sx = (fsx.floor() as usize).min(src_len - 1);
            // Fraction of destination pixel `[d, d+1]` that spills into `sx + 1`.
            let alpha =
                ((d + 1) as f64 - ((sx + 1) as f64) * inv_scale).clamp(0.0, 1.0);
            if alpha > 0.0 && sx + 1 < src_len {
                taps.push(vec![(sx, (1.0 - alpha) as f32), (sx + 1, alpha as f32)]);
            } else {
                taps.push(vec![(sx, 1.0)]);
            }
        }
    }
    taps
}

/// Center-crops an `[h, w, 3]` f32 image to `[crop_h, crop_w, 3]`, matching
/// `torchvision.transforms.functional.center_crop` (zero-padded if smaller).
fn center_crop_f32(
    img: &[f32],
    h: usize,
    w: usize,
    crop_h: usize,
    crop_w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; crop_h * crop_w * 3];
    let top = (h as isize - crop_h as isize) / 2;
    let left = (w as isize - crop_w as isize) / 2;
    for dy in 0..crop_h {
        let sy = dy as isize + top;
        if sy < 0 || sy >= h as isize {
            continue;
        }
        let sy = sy as usize;
        for dx in 0..crop_w {
            let sx = dx as isize + left;
            if sx < 0 || sx >= w as isize {
                continue;
            }
            let sx = sx as usize;
            let s = (sy * w + sx) * 3;
            let d = (dy * crop_w + dx) * 3;
            out[d..d + 3].copy_from_slice(&img[s..s + 3]);
        }
    }
    out
}

/// Preprocesses one already-decoded 8-bit RGB image into normalized BF16 patches.
pub fn preprocess_rgb(
    rgb: &RgbImage,
    cfg: &Config,
    opts: &ImagePreprocessOptions,
) -> Result<PreprocessedImage> {
    let grid_unit = cfg.grid_unit();
    ensure!(
        rgb.height > 0 && rgb.width > 0,
        "image has empty dimensions {}x{}",
        rgb.width,
        rgb.height
    );
    ensure!(
        opts.size >= grid_unit && opts.size <= MAX_RESIZE_EDGE,
        "image resize target {} out of range {grid_unit}..={MAX_RESIZE_EDGE}",
        opts.size
    );
    if matches!(opts.transform, TransformKind::Squash | TransformKind::CenterCrop) {
        ensure!(
            opts.size.is_multiple_of(grid_unit),
            "{:?} size {} must be a multiple of {grid_unit}",
            opts.transform,
            opts.size
        );
    }

    let (resized_f32, out_h, out_w) = if opts.use_cv2_resize {
        // `_to_float_tensor` -> `_cv2_resize` in f32 [0, 1].
        let src_f32: Vec<f32> =
            rgb.data.iter().map(|&b| f32::from(b) / 255.0).collect();
        match opts.transform {
            TransformKind::KeepRatio => {
                let (nh, nw) =
                    keep_ratio_target_hw(rgb.height, rgb.width, opts.size, grid_unit)?;
                let r = resize_area_f32(&src_f32, rgb.height, rgb.width, nh, nw);
                (r, nh, nw)
            }
            TransformKind::Squash => {
                let r = resize_area_f32(
                    &src_f32, rgb.height, rgb.width, opts.size, opts.size,
                );
                (r, opts.size, opts.size)
            }
            TransformKind::CenterCrop => {
                let scale = opts.size as f64 / rgb.height.min(rgb.width) as f64;
                let nh = ((rgb.height as f64 * scale).round_ties_even() as isize).max(1)
                    as usize;
                let nw = ((rgb.width as f64 * scale).round_ties_even() as isize).max(1)
                    as usize;
                ensure!(
                    (nh as u64).saturating_mul(nw as u64) <= 33_554_432,
                    "center_crop intermediate image {nw}x{nh} exceeds safe pixel limit"
                );
                let r = resize_area_f32(&src_f32, rgb.height, rgb.width, nh, nw);
                let c = center_crop_f32(&r, nh, nw, opts.size, opts.size);
                (c, opts.size, opts.size)
            }
        }
    } else {
        // Bicubic fallback (matching Pillow/torchvision bicubic).
        match opts.transform {
            TransformKind::KeepRatio => {
                let (nh, nw) =
                    keep_ratio_target_hw(rgb.height, rgb.width, opts.size, grid_unit)?;
                let r = resize_bicubic(rgb, nw, nh);
                let f = r.data.iter().map(|&b| f32::from(b) / 255.0).collect();
                (f, nh, nw)
            }
            TransformKind::Squash => {
                let r = resize_bicubic(rgb, opts.size, opts.size);
                let f = r.data.iter().map(|&b| f32::from(b) / 255.0).collect();
                (f, opts.size, opts.size)
            }
            TransformKind::CenterCrop => {
                let scale = opts.size as f64 / rgb.height.min(rgb.width) as f64;
                let nh = ((rgb.height as f64 * scale).round_ties_even() as isize).max(1)
                    as usize;
                let nw = ((rgb.width as f64 * scale).round_ties_even() as isize).max(1)
                    as usize;
                ensure!(
                    (nh as u64).saturating_mul(nw as u64) <= 33_554_432,
                    "center_crop intermediate image {nw}x{nh} exceeds safe pixel limit"
                );
                let r = resize_bicubic(rgb, nw, nh);
                let f: Vec<f32> =
                    r.data.iter().map(|&b| f32::from(b) / 255.0).collect();
                let c = center_crop_f32(&f, nh, nw, opts.size, opts.size);
                (c, opts.size, opts.size)
            }
        }
    };

    patchify_normalized_bf16(&resized_f32, out_h, out_w, cfg)
}

/// Normalizes an `[h, w, 3]` f32 `[0, 1]` image with `IMAGE_MEAN`/`IMAGE_STD`
/// and packs `[gh * gw, patch_in_dim_padded]` BF16 rows in `(c, dy, dx)` order.
pub fn patchify_normalized_bf16(
    img_hwc: &[f32],
    h: usize,
    w: usize,
    cfg: &Config,
) -> Result<PreprocessedImage> {
    let p = cfg.patch_size;
    let unit = cfg.grid_unit();
    ensure!(
        h > 0 && w > 0 && h.is_multiple_of(unit) && w.is_multiple_of(unit),
        "resized image {h}x{w} is not a multiple of grid_unit {unit}"
    );
    ensure!(
        img_hwc.len() == h * w * 3,
        "expected {} floats, got {}",
        h * w * 3,
        img_hwc.len()
    );

    let grid_h = h / p;
    let grid_w = w / p;
    let num_patches = grid_h * grid_w;
    let row_width = cfg.patch_in_dim_padded();
    let mut patches_bf16 = vec![0u16; num_patches * row_width];

    let inv_std = [1.0 / IMAGE_STD[0], 1.0 / IMAGE_STD[1], 1.0 / IMAGE_STD[2]];
    for pr in 0..grid_h {
        for pc in 0..grid_w {
            let patch_idx = pr * grid_w + pc;
            let dst =
                &mut patches_bf16[patch_idx * row_width..(patch_idx + 1) * row_width];
            let mut k = 0usize;
            for c in 0..3 {
                let mean = IMAGE_MEAN[c];
                let istd = inv_std[c];
                for dy in 0..p {
                    let y = pr * p + dy;
                    let row_off = y * w * 3 + pc * p * 3 + c;
                    for dx in 0..p {
                        let v = (img_hwc[row_off + dx * 3] - mean) * istd;
                        dst[k] = bf16::from_f32(v).to_bits();
                        k += 1;
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        patches_bf16,
        grid_h,
        grid_w,
        resized_hw: (h, w),
        row_width,
    })
}

/// Decodes PNG/JPEG bytes and preprocesses one image.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    cfg: &Config,
    opts: &ImagePreprocessOptions,
) -> Result<PreprocessedImage> {
    let rgb = decode_image(bytes, &opts.limits)?;
    preprocess_rgb(&rgb, cfg, opts)
}

/// Parallel batch preprocessing of raw PNG/JPEG image payloads.
pub fn preprocess_image_batch(
    images: &[&[u8]],
    cfg: &Config,
    opts: &ImagePreprocessOptions,
) -> Result<Vec<PreprocessedImage>> {
    images.par_iter().map(|bytes| preprocess_image_bytes(bytes, cfg, opts)).collect()
}

/// Computes `num_frames` evenly spaced frame indices in `0..total_frames`,
/// matching `np.linspace(0, total_frames - 1, num_frames).round().astype(int)`.
pub fn sample_frame_indices(
    total_frames: usize,
    num_frames: usize,
) -> Result<Vec<usize>> {
    ensure!(
        total_frames > 0 && num_frames > 0 && num_frames <= MAX_VIDEO_FRAMES,
        "invalid video frame sampling: total={total_frames}, requested={num_frames}"
    );
    if num_frames == 1 {
        return Ok(vec![0]);
    }
    let last = (total_frames - 1) as f64;
    let denom = (num_frames - 1) as f64;
    Ok((0..num_frames)
        .map(|i| {
            ((last * i as f64 / denom).round_ties_even() as usize).min(total_frames - 1)
        })
        .collect())
}

/// Preprocesses a video from already-decoded RGB frames (all must share the
/// same resized patch grid).
pub fn preprocess_video_frames(
    frames: &[RgbImage],
    cfg: &Config,
    opts: &ImagePreprocessOptions,
) -> Result<PreprocessedVideo> {
    ensure!(
        !frames.is_empty() && frames.len() <= MAX_VIDEO_FRAMES,
        "video must have 1..={MAX_VIDEO_FRAMES} frames, got {}",
        frames.len()
    );
    let processed: Vec<PreprocessedImage> = frames
        .par_iter()
        .map(|f| preprocess_rgb(f, cfg, opts))
        .collect::<Result<Vec<_>>>()?;
    let (grid_h, grid_w) = (processed[0].grid_h, processed[0].grid_w);
    for (i, f) in processed.iter().enumerate().skip(1) {
        ensure!(
            f.grid_h == grid_h && f.grid_w == grid_w,
            "video frame {i} has grid {}x{}, expected {grid_h}x{grid_w}",
            f.grid_h,
            f.grid_w
        );
    }
    Ok(PreprocessedVideo { frames: processed, grid_h, grid_w })
}

/// Decodes `num_frames` evenly spaced RGB frames from a video file on disk using
/// `ffprobe` and `ffmpeg`.
pub fn decode_video_file(path: &Path, num_frames: usize) -> Result<Vec<RgbImage>> {
    ensure!(
        num_frames > 0 && num_frames <= MAX_VIDEO_FRAMES,
        "video num_frames {num_frames} out of range 1..={MAX_VIDEO_FRAMES}"
    );
    let (width, height, total_frames) = probe_video(path)?;
    ensure!(width > 0 && height > 0, "video has invalid dimensions {width}x{height}");
    ensure!(
        width <= 8192
            && height <= 8192
            && (width as u64) * (height as u64) <= 33_554_432,
        "video frame {width}x{height} exceeds safe size limit"
    );
    let indices = sample_frame_indices(total_frames, num_frames)?;

    // Build deduplicated sorted frame indices so a single sequential ffmpeg pass
    // emits each needed frame once, then map back to `indices` (handles clips
    // shorter than `num_frames` where linspace repeats indices).
    let mut unique: Vec<usize> = indices.clone();
    unique.sort_unstable();
    unique.dedup();
    let select_expr =
        unique.iter().map(|idx| format!("eq(n\\,{idx})")).collect::<Vec<_>>().join("+");
    let vf = format!("select='{select_expr}'");

    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args([
            "-vf",
            &vf,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("spawning ffmpeg to decode video")?;
    ensure!(
        out.status.success(),
        "ffmpeg failed decoding {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr).trim()
    );

    let frame_bytes = width * height * 3;
    ensure!(
        out.stdout.len() >= unique.len() * frame_bytes,
        "ffmpeg emitted {} bytes for {} frames of {width}x{height} (expected {})",
        out.stdout.len(),
        unique.len(),
        unique.len() * frame_bytes
    );

    let mut decoded = Vec::with_capacity(indices.len());
    for idx in indices {
        let pos = unique.binary_search(&idx).expect("index in unique set");
        let start = pos * frame_bytes;
        decoded.push(RgbImage::new(
            width,
            height,
            out.stdout[start..start + frame_bytes].to_vec(),
        )?);
    }
    Ok(decoded)
}

/// Decodes `num_frames` evenly spaced RGB frames from in-memory video bytes
/// (e.g. from a `data:video/mp4;base64,...` URI) by writing to a private
/// temporary file (`0600`, `O_CREAT | O_EXCL`) and calling [`decode_video_file`].
pub fn decode_video_bytes(bytes: &[u8], num_frames: usize) -> Result<Vec<RgbImage>> {
    use std::os::unix::fs::OpenOptionsExt as _;

    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    ensure!(!bytes.is_empty(), "empty video payload");
    ensure!(
        bytes.len() <= MAX_VIDEO_BYTES,
        "video payload of {} bytes exceeds limit of {MAX_VIDEO_BYTES}",
        bytes.len()
    );
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pid = std::process::id();
    let mut created = None;
    for _ in 0..64 {
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("lily-video-{pid}-{seq}.bin"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
        {
            Ok(f) => {
                created = Some((f, TempFileGuard(tmp)));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("creating temp video {}", tmp.display()));
            }
        }
    }
    let (mut f, guard) = created
        .context("failed to allocate unique temp video file after 64 attempts")?;
    f.write_all(bytes)
        .with_context(|| format!("writing temp video {}", guard.0.display()))?;
    drop(f);
    decode_video_file(&guard.0, num_frames)
}

fn probe_video(path: &Path) -> Result<(usize, usize, usize)> {
    // First try fast header probe; if nb_frames is "N/A", fall back to -count_packets.
    for extra in [&[][..], &["-count_packets"][..]] {
        let mut cmd = Command::new("ffprobe");
        cmd.args(["-v", "error", "-select_streams", "v:0"])
            .args(extra)
            .args([
                "-show_entries",
                "stream=width,height,nb_frames,nb_read_packets",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
            ])
            .arg(path);
        let out = cmd.output().context("spawning ffprobe")?;
        ensure!(
            out.status.success(),
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
        let lines: Vec<&str> = std::str::from_utf8(&out.stdout)
            .context("ffprobe output utf8")?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.len() >= 3 {
            let w: usize = lines[0].parse().context("parsing video width")?;
            let h: usize = lines[1].parse().context("parsing video height")?;
            if let Ok(n) = lines[2].parse::<usize>()
                && n > 0
            {
                return Ok((w, h, n));
            }
            if lines.len() >= 4
                && let Ok(n) = lines[3].parse::<usize>()
                && n > 0
            {
                return Ok((w, h, n));
            }
        }
    }
    anyhow::bail!("could not determine frame count for {}", path.display())
}
