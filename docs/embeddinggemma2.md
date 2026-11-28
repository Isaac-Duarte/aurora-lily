# EmbeddingGemma 2 on lily (Linux Vulkan)

`lily` and `lily-embed` run Google's **EmbeddingGemma 2** text backbone (`gemma-embedding2` GGUF, 24 layers, Per-Layer Embeddings, bidirectional sliding-window + global attention, Matryoshka 768->d truncation + L2 normalization) directly on the GPU via cooperative-matrix and fused Vulkan kernels.

## Highlights

- **Architecture**: 24 transformer + PLE layers (`hidden = 512`, `ff = 2048`, `ple_dim = 512`, `embd_out = 768`), 20 SWA layers (`n_head = 4, n_kv = 2, head_dim = 256, window = 1024`), 4 global layers (`5, 11, 17, 23`, `n_head = 4, n_kv = 1, head_dim = 512`), bidirectional non-causal attention (`scale = 1.0`), unshifted RMSNorm weights, NeoX RoPE, mean pooling prior to `output.weight`.
- **Zero-padding packed multi-sequence batching**: variable-length requests pack contiguously up to `MAX_PACK_TOKENS = 4096` with per-token `[seq_start, seq_end)` bounds and SWA clamping.
- **Checkpoints**: `BF16`, `Q8_0` (218 Q8_0 tensors + BF16 `per_layer_model_proj`), and `UD-Q4_K_XL` (Q4_K + Q8_0 PLE tensors + Q5_K `per_layer_model_proj` + Q6_K `output`).
- **Numerical parity** vs `llama-embedding`: cosine `>= 0.99993` across short, batched, and 3,129-token SWA inputs, and exact token-id parity with `llama-tokenize`.

## Measured Performance (Apple M5 Pro, Linux Vulkan Borealis)

5-repeat interleaved A/B comparison against `llama-embedding -ngl 99 -c 8192 -b 8192 -ub 8192` (steady-state inference latency excluding model load/startup):

| Quant | Workload | `lily-embed` median [min..max] | Rate | `llama.cpp` Vulkan median | Speedup |
|---|---|---:|---:|---:|---:|
| BF16 (533M) | `1 x 27` | **3.08 ms** `[3.04..3.13]` | 324.9 seq/s · 8,772 tok/s | 10.83 ms | **3.52x** |
| BF16 (533M) | `1 x 2115` | **53.62 ms** `[52.71..65.68]` | 18.6 seq/s · 39,441 tok/s | 325.09 ms | **6.06x** |
| BF16 (533M) | `64 x 69` (4416 tok) | **98.21 ms** `[79.63..100.90]` | 651.7 seq/s · 44,966 tok/s | 316.25 ms | **3.22x** |
| Q8_0 (296M) | `1 x 27` | **3.45 ms** `[3.41..3.49]` | 289.8 seq/s · 7,824 tok/s | 12.59 ms | **3.65x** |
| Q8_0 (296M) | `1 x 2115` | **64.16 ms** `[54.40..68.23]` | 15.6 seq/s · 32,966 tok/s | 331.96 ms | **5.17x** |
| Q8_0 (296M) | `64 x 69` (4416 tok) | **87.70 ms** `[86.94..88.83]` | 729.8 seq/s · 50,353 tok/s | 251.09 ms | **2.86x** |
| UD-Q4_K_XL (168M) | `1 x 27` | **4.38 ms** `[4.37..4.40]` | 228.3 seq/s · 6,164 tok/s | 11.10 ms | **2.53x** |
| UD-Q4_K_XL (168M) | `1 x 2115` | **56.13 ms** `[55.98..56.29]` | 17.8 seq/s · 37,679 tok/s | 321.50 ms | **5.73x** |
| UD-Q4_K_XL (168M) | `64 x 69` (4416 tok) | **90.48 ms** `[88.38..112.81]` | 707.3 seq/s · 48,806 tok/s | 270.20 ms | **2.99x** |

Note: `64 x 69` (4,416 tokens) exceeds `MAX_PACK_TOKENS = 4096` and splits cleanly across two passes (`59 + 5` sequences). Single-pass `64 x 64` (4,096 tokens) packs all 64 sequences into one GPU submission.

## CLI (`lily-embed`)

```sh
# Embed inline text, newline-separated files (--file), or single documents (--doc)
./target/release/lily-embed embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --text "task: search result | query: What is fast Vulkan inference?" \
  --dimensions 256 --json

# Verify tokenizer and embedding cosine parity against llama.cpp
./target/release/lily-embed compare --model /path/to/embeddinggemma-2-Q8_0.gguf

# Benchmark steady-state latency across sequence lengths and batch sizes
./target/release/lily-embed bench --model /path/to/embeddinggemma-2-Q8_0.gguf --matrix
```

## OpenAI-Compatible Server (`lily`)

```sh
./target/release/lily --model /path/to/embeddinggemma-2-Q8_0.gguf --bind 127.0.0.1:8000 --stats-db off
```

Supports OpenAI `POST /v1/embeddings` (`input` as string, string array, token-id array, or nested token-id arrays; optional `dimensions` in `1..=768` and `encoding_format` `"float"` or `"base64"`), `GET /v1/models`, and `GET /health`. Concurrent requests waiting in the queue are micro-batched up to `MAX_PACK_TOKENS = 4096` tokens into a single packed GPU forward pass.
