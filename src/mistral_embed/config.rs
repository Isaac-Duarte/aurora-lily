//! Configuration for Mistral Multimodal Embed (`model_type = "mistral_contrastive"`).

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use serde::Deserialize;

/// `model_type` in `config.json`.
pub const MODEL_TYPE: &str = "mistral_contrastive";

/// Model hyperparameters parsed from `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    #[serde(default = "default_text_vocab_size")]
    pub text_vocab_size: usize,
    #[serde(default = "default_text_dim")]
    pub text_dim: usize,
    #[serde(default = "default_text_num_hidden_layers")]
    pub text_num_hidden_layers: usize,
    #[serde(default = "default_text_num_attention_heads")]
    pub text_num_attention_heads: usize,
    #[serde(default = "default_head_dim")]
    pub text_head_dim: usize,
    #[serde(default = "default_text_intermediate_size")]
    pub text_intermediate_size: usize,
    #[serde(default = "default_text_rope_theta")]
    pub text_rope_theta: f32,
    #[serde(default = "default_norm_eps")]
    pub text_norm_eps: f32,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,

    #[serde(default = "default_vision_dim")]
    pub vision_dim: usize,
    #[serde(default = "default_vision_num_hidden_layers")]
    pub vision_num_hidden_layers: usize,
    #[serde(default = "default_vision_num_attention_heads")]
    pub vision_num_attention_heads: usize,
    #[serde(default = "default_head_dim")]
    pub vision_head_dim: usize,
    #[serde(default = "default_vision_intermediate_size")]
    pub vision_intermediate_size: usize,
    #[serde(default = "default_vision_rope_theta")]
    pub vision_rope_theta: f32,
    #[serde(default = "default_norm_eps")]
    pub vision_norm_eps: f32,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_ln_pre")]
    pub ln_pre: bool,

    #[serde(default)]
    pub temporal_num_hidden_layers: usize,
    #[serde(default = "default_vision_num_attention_heads")]
    pub temporal_num_attention_heads: usize,
    #[serde(default = "default_temporal_mlp_ratio")]
    pub temporal_mlp_ratio: f32,
    #[serde(default = "default_vision_rope_theta")]
    pub temporal_rope_theta: f32,

    #[serde(default = "default_projection_dim")]
    pub projection_dim: usize,
    #[serde(default = "default_logit_scale_init")]
    pub logit_scale_init: f32,
}

fn default_text_vocab_size() -> usize {
    131_072
}
fn default_text_dim() -> usize {
    1792
}
fn default_text_num_hidden_layers() -> usize {
    14
}
fn default_text_num_attention_heads() -> usize {
    14
}
fn default_head_dim() -> usize {
    128
}
fn default_text_intermediate_size() -> usize {
    4864
}
fn default_text_rope_theta() -> f32 {
    1_000_000.0
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_eos_token_id() -> u32 {
    2
}
fn default_vision_dim() -> usize {
    1024
}
fn default_vision_num_hidden_layers() -> usize {
    24
}
fn default_vision_num_attention_heads() -> usize {
    8
}
fn default_vision_intermediate_size() -> usize {
    4096
}
fn default_vision_rope_theta() -> f32 {
    10_000.0
}
fn default_num_channels() -> usize {
    3
}
fn default_patch_size() -> usize {
    14
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_ln_pre() -> bool {
    true
}
fn default_temporal_mlp_ratio() -> f32 {
    4.0
}
fn default_projection_dim() -> usize {
    1024
}
fn default_logit_scale_init() -> f32 {
    (1.0f32 / 0.07f32).ln()
}

impl Config {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let raw: serde_json::Value =
            serde_json::from_slice(&bytes).context("parsing config.json")?;
        let mt = raw.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        ensure!(mt == MODEL_TYPE, "expected model_type {MODEL_TYPE:?}, got {mt:?}");
        let cfg: Self = serde_json::from_value(raw)
            .context("decoding mistral_contrastive config")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.text_head_dim == 128 && self.vision_head_dim == 128,
            "mistral_contrastive kernels require head_dim == 128 (got text={}, vision={})",
            self.text_head_dim,
            self.vision_head_dim
        );
        ensure!(
            self.text_dim == self.text_num_attention_heads * self.text_head_dim,
            "text_dim {} != heads {} * head_dim {}",
            self.text_dim,
            self.text_num_attention_heads,
            self.text_head_dim
        );
        ensure!(
            self.vision_dim == self.vision_num_attention_heads * self.vision_head_dim,
            "vision_dim {} != heads {} * head_dim {}",
            self.vision_dim,
            self.vision_num_attention_heads,
            self.vision_head_dim
        );
        ensure!(
            self.num_channels == 3,
            "expected 3 RGB channels, got {}",
            self.num_channels
        );
        ensure!(
            self.spatial_merge_size == 2,
            "expected spatial_merge_size == 2, got {}",
            self.spatial_merge_size
        );
        if self.temporal_num_hidden_layers > 0 {
            ensure!(
                self.vision_dim == self.temporal_num_attention_heads * 128,
                "temporal head_dim must be 128 (vision_dim={}, heads={})",
                self.vision_dim,
                self.temporal_num_attention_heads
            );
        }
        Ok(())
    }

    pub fn grid_unit(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    pub fn patch_in_dim(&self) -> usize {
        self.num_channels * self.patch_size * self.patch_size
    }

    /// Patch input width padded up to a multiple of 64 so `patch_conv` runs on
    /// the fast 16-byte-aligned GEMM path with zero K-tail iterations.
    pub fn patch_in_dim_padded(&self) -> usize {
        self.patch_in_dim().div_ceil(64) * 64
    }

    pub fn temporal_mlp_dim(&self) -> usize {
        (self.vision_dim as f32 * self.temporal_mlp_ratio) as usize
    }
}

/// Image resize mode matching `image_transforms.py::TransformKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformKind {
    #[default]
    KeepRatio,
    Squash,
    CenterCrop,
}

impl std::str::FromStr for TransformKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "keep_ratio" | "keep-ratio" => Ok(Self::KeepRatio),
            "squash" => Ok(Self::Squash),
            "center_crop" | "center-crop" => Ok(Self::CenterCrop),
            other => anyhow::bail!(
                "unknown image transform {other:?}; expected keep_ratio, squash, or center_crop"
            ),
        }
    }
}

/// Preprocessing defaults loaded from `preprocessor_config.json` and `processor_config.json`.
#[derive(Clone, Copy, Debug)]
pub struct PreprocessDefaults {
    pub image_size: usize,
    pub image_transform: TransformKind,
    pub use_cv2_resize: bool,
    pub video_size: usize,
    pub video_num_frames: usize,
}

impl Default for PreprocessDefaults {
    fn default() -> Self {
        Self {
            image_size: 448,
            image_transform: TransformKind::KeepRatio,
            use_cv2_resize: true,
            video_size: 224,
            video_num_frames: 16,
        }
    }
}

impl PreprocessDefaults {
    pub fn from_dir(model_dir: &Path) -> Self {
        let mut out = Self::default();
        if let Ok(bytes) = std::fs::read(model_dir.join("preprocessor_config.json"))
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
        {
            if let Some(s) = v.get("size").and_then(|x| x.as_u64()) {
                out.image_size = s as usize;
            }
            if let Some(t) = v.get("transform").and_then(|x| x.as_str())
                && let Ok(kind) = t.parse()
            {
                out.image_transform = kind;
            }
            if let Some(c) = v.get("use_cv2_resize").and_then(|x| x.as_bool()) {
                out.use_cv2_resize = c;
            }
        }
        if let Ok(bytes) = std::fs::read(model_dir.join("processor_config.json"))
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
            && let Some(vp) = v.get("video_processor")
        {
            if let Some(n) = vp.get("num_frames").and_then(|x| x.as_u64()) {
                out.video_num_frames = n as usize;
            }
            if let Some(s) = vp
                .get("size")
                .and_then(|sz| sz.get("longest_edge"))
                .and_then(|x| x.as_u64())
            {
                out.video_size = s as usize;
            }
        }
        out
    }
}
