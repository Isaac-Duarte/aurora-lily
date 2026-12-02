# Mistral Multimodal Embed (`Mistral-Multimodal-Embed-1B`)

lily serves Mistral AI's **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`,
[announcement](https://mistral.ai/news/mistral-multimodal-embed/)) directly from
the published Hugging Face safetensors directory on the Linux/Vulkan backend
across all Apple Silicon Macs: M5 (16×16 BF16 cooperative matrix units), M4
(universal GPU kernels plus automatic H16 ANE offload), and M1–M3 (universal
GPU kernels).

The checkpoint is ~2.4 GB on disk (2.01 GB resident on the GPU in native BF16;
2.69 GB with H16 ANE FP16 programs on M4) and encodes text, native-resolution
images, and multi-frame videos into a shared 1024-dimensional L2-normalized
embedding space.

## Running it

Download the published Hugging Face checkpoint (`mistralai/Mistral-Multimodal-Embed-1B`)
and point `lily` at its directory (no conversion required):

```sh
./target/release/lily --model ~/models/Mistral-Multimodal-Embed-1B --bind 127.0.0.1:8000
```

`lily` automatically detects `"model_type": "mistral_contrastive"` from
`config.json` and exposes:

- `POST /v1/embeddings` (OpenAI-compatible, plus multimodal inputs)
- `GET /v1/models`
- `GET /health`

### `POST /v1/embeddings` request format

`input` accepts a single item or a mixed batch of items:

- **Text**: a JSON string (`"iconic windmill"`), an array of token IDs
  (`[1, 2345, 2]`), or `{"type": "text", "text": "..."}`.
- **Image**: `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`
  (or `{"type": "image", "image": "data:..."}`). Supports PNG and JPEG data
  URIs.
- **Video**: `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`
  (decoded via `ffmpeg` into uniformly sampled frames, default 16 frames at
  224 px) or pre-extracted frames
  `{"type": "video", "frames": ["data:image/jpeg;base64,...", ...]}`.

Optional top-level fields:

- `encoding_format`: `"float"` (default) or `"base64"` (little-endian `f32`).
- `dimensions`: `1..=1024` (truncates to the leading `dimensions` elements and
  L2-renormalizes when `normalize` is `true`).
- `normalize`: `true` (default) or `false`.
- `image_size`: longest-edge pixels for images (`28..=2048`, default `448` from
  `preprocessor_config.json`).
- `image_transform`: `"keep_ratio"` (default), `"squash"`, or `"center_crop"`.
- `video_size`: longest-edge pixels for video frames (`28..=2048`, default `224`).
- `video_num_frames`: sampled frames per video (`1..=128`, default `16`).

Remote `http://` / `https://` URLs are never fetched by the server.

### CLI tool (`lily-mistral-embed`)

`lily-mistral-embed` runs offline similarity checks, PyTorch golden parity verification,
and benchmarks without starting the HTTP server:

```sh
# Cross-modal cosine similarity matrix
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  similarity \
  --text "iconic windmill" --text "a statue in a sunny square" \
  --image image_00.jpg --video video_02.mp4

# Verify numerical parity against a PyTorch reference JSON
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  parity --golden pytorch_golden.json \
  --image image_00.jpg --image image_01.jpg --video video_02.mp4

# Benchmark text, image, and 16-frame video throughput
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  bench --iters 7 --warmup 2 --image-size 448
```

## Architecture and kernels

- **Text tower**: 14 layers (`dim=1792`, 14 heads × 128, `ff=4864` SwiGLU,
  RMSNorm `eps=1e-5`, 1D interleaved RoPE `theta=1e6`, Tekken 131k tokenizer
  with `BOS=1`, `EOS=2`), EOS-token pooling, linear `1792→1024`, f32 L2 norm.
- **Vision tower**: native-resolution `Conv2d(3, 1024, k=14, s=14)` patchifier
  with exact OpenCV `INTER_AREA` longest-edge resizing (multiple of 28) and
  CLIP normalization, `ln_pre`, 24 layers (`dim=1024`, 8 heads × 128,
  `ff=4096` SwiGLU, 2D interleaved RoPE), `pre_mm_projector_norm`, 2×2
  `PatchMerger` (`F.unfold` `(d, kh, kw)` channel order),
  `contrastive_pre_norm`, `amax` pooling, `visual_projection 1024→1024`, f32
  L2 norm.
- **Temporal video encoder**: 4 layers (`dim=1024`, 8 heads × 128, `mlp=4096`
  exact-erf GELU with biases, LayerNorm `eps=1e-5`, 3D rotate-half RoPE with
  `n_t=22, n_h=21, n_w=21`, `theta=1e4`), final LayerNorm, then the shared
  `contrastive_pre_norm` → `amax` → `visual_projection` → f32 L2 norm.
- **GPU kernels**:
  - `src/kernels/vulkan/mistral_embed.comp`: universal `LILY_BF16_BITS`
    shaders requiring no `BFloat16` or `CooperativeMatrix` SPIR-V capability
    (runs identically on M1, M4, and M5): norms, RoPE 1D/2D/3D, `PatchMerger`,
    pooling, BF16 GEMV (`M <= 8`), FP16-FMA-widened tiled BF16 SGEMM (with
    post-K-loop overflow fallback), 13.6 KB shared-memory block-tiled `D=128`
    FlashAttention (`attn_scalar_d128`), and ANE FP16 pack/unpack.
  - `src/kernels/vulkan/mistral_embed_attn_mu.comp`: M5 16×16 BF16
    cooperative-matrix `D=128` FlashAttention (`BQ=32, BK=64`) over packed
    variable-length sequences (causal and bidirectional).
  - M5 GEMMs dispatch through lily's BF16 cooperative-matrix NAX GEMM
    (`gemm_bf16_mu`).
- **H16 ANE offload (`src/mistral_embed/ane.rs`)**:
  - Controlled by `LILY_ANE_EMBED=auto|fp16|int8|off` (default `auto`).
  - `auto` activates zero-copy `dma-buf` + `SYNC_FD` FP16 ANE offload on
    non-matrix-unit GPUs with `/dev/ane0` (M4), offloading all 126 dense linear
    projections across the vision, text, and temporal towers when `M >= 128`
    (with per-tower chunking: `vision_m=1024`, `text_m=512`).
  - On M5 (`matrix_units=true`), `auto` stays GPU-only because the 40-core NAX
    GPU runs >40 TFLOPS end-to-end.
  - `fp16` keeps cosine similarity `>= 0.995` across all modalities; `int8` is
    available for experimentation only (degrades vision cosine to ~0.34).

## Numerical parity

Verified against the official PyTorch `transformers` reference
(`tools/reference/mistral_embed_reference.py`, both `bf16` and `f32`) on
Mistral's published sample assets (`image_00.jpg`, `image_01.jpg`,
`video_02.mp4`, and four English/French texts):

| Machine | Backend | Text min cos (vs bf16 / f32) | Image min cos (JPEG / lossless PNG) | Video 16f min cos (vs bf16) |
|---|---|---|---|---|
| M5 Max (128 GB) | Vulkan NAX (`matrix_units=true`) | `0.999967` / `0.999956` | `0.996886` (JPEG) | `0.998063` |
| M4 Air (16 GB) | Vulkan + H16 ANE (`fp16`) | `0.999955` / – | `0.9951` (JPEG) | `0.9966` |
| M1 Air (16 GB) | Vulkan universal | `0.999959` / – | `0.997550` (JPEG) | `0.998029` |
| x86-64 Vulkan | Vulkan universal | `0.999951` / `0.999943` | `0.9967` (JPEG) / `0.999707` (PNG) | `0.999654` |

The ~0.003 delta on JPEG inputs is strictly due to `zune-jpeg` vs
`libjpeg-turbo` 4:2:0 chroma upsampling; on the identical decoded RGB pixels
saved as lossless PNG, image cosine similarity is `0.999707` vs `bf16`
(`0.999545` vs `f32`). Tokenizer output is an exact token-for-token match with
Hugging Face `AutoTokenizer`.

## Measured speed

Measured 2026-12-01 with `lily-mistral-embed bench --iters 7 --warmup 2` on Linux 7.3.0
and Mesa Borealis across all three Aurora Apple Silicon test Macs (medians in
ms, GPU + model forward pass):

| Workload | M5 Max (128 GB, NAX GPU) | M4 Air (16 GB, GPU + H16 ANE `fp16`) | M4 Air (GPU-only) | M1 Air (16 GB, GPU) |
|---|---:|---:|---:|---:|
| Load time | `0.22 s` (2.01 GB) | `5.95 s` (2.69 GB) | `0.30 s` (2.01 GB) | `0.41 s` (2.01 GB) |
| Text 1× (6 tok) | **2.69 ms** (`371.5 req/s`) | **12.01 ms** (`83.3 req/s`) | 12.16 ms | **24.09 ms** (`41.5 req/s`) |
| Text 32× (726 tok) | **19.01 ms** (`1 683.5 text/s`) | **205.6 ms** (`155.6 text/s`, min 174.9 ms) | 407.20 ms | **823.33 ms** (`38.9 text/s`) |
| Text long 1× (515 tok) | **16.27 ms** (`31 645 tok/s`) | **246.3 ms** (`2 091 tok/s`, min 218.6 ms) | 311.50 ms | **649.90 ms** (`792.4 tok/s`) |
| Image 1× (448×448) | **28.93 ms** (`34.6 img/s`) | **351.1 ms** (`2.85 img/s`, min 332.2 ms) | 521.21 ms | **1 098.56 ms** (`0.91 img/s`) |
| Image 8× (448×448) | **178.22 ms** (`44.9 img/s`) | **2 439 ms** (`3.28 img/s`, min 2 374 ms) | 4 095.09 ms | **8 587.52 ms** (`0.93 img/s`) |
| Image 1× (1036×1036) | **209.44 ms** (`4.8 img/s`) | – | – | – |
| Image 8× (1036×1036) | **1 554.87 ms** (`5.1 img/s`) | – | – | – |
| Video 1× (16f 224×224) | **85.09 ms** (`11.8 clip/s`) | **807.0 ms** (`1.24 clip/s`, min 782.0 ms) | 1 828.69 ms | **3 685.22 ms** (`0.27 clip/s`) |

On the fanless M4 Air, H16 ANE offload delivers a **2.0–2.3× speedup** on
batched text, images, and 16-frame video (and lowers GPU thermal load). On the
M5 Max, an end-to-end HTTP `POST /v1/embeddings` request combining 2 texts, 1
JPEG image, and 1 16-frame MP4 video (including decoding and preprocessing)
completes in **91.3 ms**.
