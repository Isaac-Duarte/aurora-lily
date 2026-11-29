//! Unit tests for `embeddinggemma2::mmproj` and `embeddinggemma2::media`
//! (image sizing/patchify, WAV decode/resampling, 512-pt FFT, HTK mel filterbank,
//! log-mel framing, video frame sampling, and mmproj config validation).

use std::collections::BTreeMap;

use super::*;
use crate::embeddinggemma2::mmproj::{AudioConfig, MmProjConfig, VisionConfig};
use crate::gguf::GgmlType;

fn encode_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn aspect_ratio_and_patchify_match_layout() {
    let cfg = VisionConfig::embeddinggemma_2();
    let (w, h) = aspect_ratio_preserving_size(480, 640, 16, 280, 3).unwrap();
    assert_eq!(w % 48, 0);
    assert_eq!(h % 48, 0);
    assert!((w / 48) * (h / 48) <= 280);

    // Narrow extreme aspect ratio clamps safely without zero size.
    let (nw, nh) = aspect_ratio_preserving_size(10, 4000, 16, 280, 3).unwrap();
    assert!(nw >= 48 && nh >= 48 && nw % 48 == 0 && nh % 48 == 0);

    // Upscaled 280-token budget stays within <= 280 soft tokens and 48-px aligned.
    let mut raw = Vec::with_capacity(96 * 48 * 3);
    for _ in 0..(96 * 48) {
        raw.extend_from_slice(&[255, 0, 128]);
    }
    let rgb = RgbImage::new(96, 48, raw).unwrap();
    let vis_280 = preprocess_image_rgb(&rgb, &cfg, 280, None).unwrap();
    assert!(vis_280.soft_tokens <= 280 && vis_280.soft_tokens >= 200);

    // Budget = 2 soft tokens keeps exact 96x48 without resizing -> (6, 3, 18, 2).
    let vis = preprocess_image_rgb(&rgb, &cfg, 2, None).unwrap();
    assert_eq!((vis.grid_w, vis.grid_h, vis.n_patches, vis.soft_tokens), (6, 3, 18, 2));
    assert_eq!(vis.pos_x[5], 5);
    assert_eq!(vis.pos_y[5], 0);
    assert_eq!(vis.pos_x[7], 1);
    assert_eq!(vis.pos_y[7], 1);

    // Patch 0 channels: R = +1.0, G = -1.0, B = (128/255)*2 - 1.
    let expected_b = (128.0f32 / 255.0) * 2.0 - 1.0;
    let p0 = &vis.patches[..768];
    for i in 0..256 {
        assert!((p0[i] - 1.0).abs() < 1e-5);
        assert!((p0[256 + i] + 1.0).abs() < 1e-5);
        assert!((p0[512 + i] - expected_b).abs() < 1e-5);
    }
}

#[test]
fn wav_decode_fft_and_gemma4a_log_mel_match_sine_peak() {
    let cfg = AudioConfig::embeddinggemma_2();
    // 1.0 s 1000 Hz stereo sine wave at 32 kHz (exercises downsampling + stereo->mono).
    let sr = 32_000u32;
    let mut stereo = Vec::with_capacity(sr as usize * 2);
    for i in 0..sr {
        let v = (0.5
            * (2.0 * std::f64::consts::PI * 1000.0 * f64::from(i) / f64::from(sr))
                .sin()
            * 32767.0) as i16;
        stereo.push(v);
        stereo.push(v);
    }
    let wav = encode_pcm16_wav(sr, 2, &stereo);
    let pcm = decode_audio_pcm16k(&wav).unwrap();
    assert_eq!(pcm.len(), 16_000);

    let chunks = compute_gemma4a_log_mel(&pcm, &cfg).unwrap();
    assert_eq!(chunks.len(), 1);
    // 16000 samples with left_pad=160, win=320, hop=160 -> (16160 - 321)/160 + 1 = 99 frames -> ceil(99/4)=25 tokens.
    assert_eq!(chunks[0].n_frames, 99);
    assert_eq!(chunks[0].n_mel, 128);
    assert_eq!(chunks[0].n_out_tokens, 25);

    // HTK 128-bin [0..8000 Hz]: 1000 Hz -> 999.99 / 2840.02 * 129 - 1 = bin 44.
    let mid_row = &chunks[0].data[50 * 128..51 * 128];
    let peak_bin =
        mid_row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert!(
        (43..=45).contains(&peak_bin),
        "1 kHz sine peaked at unexpected HTK mel bin {peak_bin}"
    );
}

#[test]
#[ignore = "requires LILY_EG2_DIR"]
fn local_mmproj_ggufs_validate() {
    for q in ["BF16", "Q8_0"] {
        let dir = std::env::var("LILY_EG2_DIR").expect("LILY_EG2_DIR");
        let model_p =
            std::path::PathBuf::from(dir).join(format!("embeddinggemma-2-{q}.gguf"));
        let found = crate::embeddinggemma2::mmproj::find_mmproj_beside(&model_p, 512)
            .unwrap()
            .expect("mmproj found");
        assert!(
            found.file_name().unwrap().to_string_lossy().contains(q),
            "expected {q} mmproj for {}, got {}",
            model_p.display(),
            found.display()
        );
        let g = crate::gguf::Gguf::open(&found).unwrap();
        let cfg = MmProjConfig::from_gguf(&g, 512).unwrap();
        cfg.validate_gguf(&g).unwrap();
        assert!(cfg.vision.is_some() && cfg.audio.is_some());
    }
}

#[test]
fn video_sampling_uniform_and_truncate_match_spec() {
    // 60s video at 30fps, sampled at 1fps -> 60 frames -> uniformly subsampled to 32.
    let uni = sample_video_frame_indices(
        1800,
        30.0,
        60.0,
        Some(1.0),
        Some(32),
        VideoOverflow::Uniform,
    )
    .unwrap();
    assert_eq!(uni.len(), 32);
    assert_eq!(uni[0], 0);
    assert_eq!(*uni.last().unwrap(), 59 * 30);

    let trunc = sample_video_frame_indices(
        1800,
        30.0,
        60.0,
        Some(1.0),
        Some(32),
        VideoOverflow::Truncate,
    )
    .unwrap();
    assert_eq!(trunc.len(), 32);
    assert_eq!(trunc[0], 0);
    assert_eq!(*trunc.last().unwrap(), 31 * 30);
    assert_eq!(format_video_timestamp(65.4), "01:05");
}

#[test]
fn mmproj_config_validates_defaults_and_rejects_mismatch() {
    let mut v = VisionConfig::embeddinggemma_2();
    v.validate().unwrap();
    v.head_dim = 128;
    assert!(v.validate().is_err());

    let mut a = AudioConfig::embeddinggemma_2();
    a.validate().unwrap();
    a.conv_kernel = 7;
    assert!(a.validate().is_err());

    let cfg = MmProjConfig {
        vision: Some(VisionConfig::embeddinggemma_2()),
        audio: Some(AudioConfig::embeddinggemma_2()),
    };
    let _ = cfg;
    let _: BTreeMap<String, GgmlType> = BTreeMap::new();
}

#[test]
fn manifests_cannot_name_other_files() {
    let name = format!("lily_eg2_secret_{}.wav", std::process::id());
    let secret = std::env::temp_dir().join(&name);
    std::fs::write(&secret, encode_pcm16_wav(16_000, 1, &[1000; 1600])).unwrap();
    // `concat` resolves the name beside the manifest, which lands in temp_dir.
    let manifest = format!("ffconcat version 1.0\nfile {name}\n");
    let got = decode_audio_pcm16k(manifest.as_bytes());
    std::fs::remove_file(&secret).unwrap();
    assert!(got.is_err(), "a concat manifest read another file");
}

#[test]
fn hostile_media_parameters_are_bounded() {
    let err = decode_audio_pcm16k(&encode_pcm16_wav(1, 1, &[0; 16])).unwrap_err();
    assert!(err.to_string().contains("sample rate"), "{err}");

    let picked = sample_video_frame_indices(
        90,
        30.0,
        3.0,
        Some(1e12),
        Some(4),
        VideoOverflow::Uniform,
    )
    .unwrap();
    assert_eq!(picked.len(), 4);
    assert_eq!(picked.last(), Some(&89));
}

#[test]
fn rotated_video_keeps_its_displayed_shape() {
    let dir = std::env::temp_dir().join(format!("lily_eg2_rot_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (flat, turned) = (dir.join("flat.mp4"), dir.join("turned.mp4"));
    let ffmpeg = |args: &[&std::ffi::OsStr]| {
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success());
    };
    let os = std::ffi::OsStr::new;
    ffmpeg(&[
        os("-f"),
        os("lavfi"),
        os("-i"),
        os("testsrc=size=192x96:rate=1:duration=1"),
        flat.as_os_str(),
    ]);
    ffmpeg(&[
        os("-display_rotation"),
        os("90"),
        os("-i"),
        flat.as_os_str(),
        os("-c"),
        os("copy"),
        turned.as_os_str(),
    ]);
    let bytes = std::fs::read(&turned).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let video = decode_video(
        &bytes,
        &VideoOptions::default(),
        &ImageLimits::default(),
        &VisionConfig::embeddinggemma_2(),
        None,
        None,
    )
    .unwrap();
    let frame = &video.frames[0];
    assert!(frame.grid_h > frame.grid_w, "{} x {}", frame.grid_w, frame.grid_h);
}

fn run_ffmpeg(args: &[&str], dir: &std::path::Path) {
    let status = std::process::Command::new("ffmpeg")
        .current_dir(dir)
        .args(["-v", "error", "-y"])
        .args(args)
        .status()
        .unwrap();
    assert!(status.success(), "{args:?}");
}

fn decode_default_video(bytes: &[u8], opts: &VideoOptions) -> Result<DecodedVideo> {
    let vcfg = VisionConfig::embeddinggemma_2();
    decode_video(bytes, opts, &ImageLimits::default(), &vcfg, None, None)
}

#[test]
fn what_ffmpeg_writes_is_bounded_whatever_the_container_declares() {
    let dir = std::env::temp_dir().join(format!("lily_eg2_lie_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // A stream that starts small and grows: frames stay at the probed size.
    for (name, size) in
        [("small.ts", "testsrc=size=96x96"), ("big.ts", "testsrc=size=960x960")]
    {
        let src = format!("{size}:rate=4:duration=1");
        run_ffmpeg(&["-f", "lavfi", "-i", &src, "-pix_fmt", "yuv420p", name], &dir);
    }
    let mut joined = std::fs::read(dir.join("small.ts")).unwrap();
    joined.extend(std::fs::read(dir.join("big.ts")).unwrap());
    let opts = VideoOptions { fps: 4.0, ..VideoOptions::default() };
    let video = decode_default_video(&joined, &opts).unwrap();
    let first = &video.frames[0];
    assert!(video.frames.iter().all(|f| f.grid_w == first.grid_w));
    assert!(video.frames.len() <= 8);

    // 128 frames: past the depth `ffmpeg` parses as a flat sum.
    run_ffmpeg(
        &["-f", "lavfi", "-i", "testsrc=size=96x96:rate=30:duration=5", "long.mp4"],
        &dir,
    );
    let opts = VideoOptions { fps: 30.0, max_frames: 128, ..VideoOptions::default() };
    let bytes = std::fs::read(dir.join("long.mp4")).unwrap();
    assert_eq!(decode_default_video(&bytes, &opts).unwrap().frames.len(), 128);

    // Audio longer than the limit whose timestamps all say zero.
    let src = format!("anullsrc=r=16000:cl=mono:d={}", MAX_AUDIO_SECONDS + 60);
    run_ffmpeg(&["-f", "lavfi", "-i", &src, "-c:a", "flac", "long.flac"], &dir);
    run_ffmpeg(
        &["-i", "long.flac", "-c", "copy", "-bsf:a", "setts=ts=0", "zero.mka"],
        &dir,
    );
    let bytes = std::fs::read(dir.join("zero.mka")).unwrap();
    let err = decode_audio_pcm16k(&bytes).unwrap_err().to_string();
    assert!(err.contains("more than"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn float_wav_rejects_non_finite_samples() {
    fn float_wav(samples: &[f32]) -> Vec<u8> {
        let data_bytes = (samples.len() * 4) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&16_000u32.to_le_bytes());
        out.extend_from_slice(&(16_000u32 * 4).to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    let ok = decode_audio_pcm16k(&float_wav(&[0.0, 0.25, -0.5])).unwrap();
    assert_eq!(ok, vec![0.0, 0.25, -0.5]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = decode_audio_pcm16k(&float_wav(&[0.0, bad])).unwrap_err();
        assert!(err.to_string().contains("not finite"), "{err}");
    }
}
