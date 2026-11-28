//! EmbeddingGemma 2 CLI: generate embeddings, verify parity vs llama.cpp, and benchmark.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::{Parser, Subcommand};
use lily::embeddinggemma2::model::{EmbeddingGemma2Model, Scratch};
use lily::metal::MetalContext;

#[derive(Parser)]
#[command(name = "lily-embed", about = "EmbeddingGemma 2 Vulkan CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compute embeddings for --text values and/or lines in --file.
    Embed {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text: Vec<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        doc: Option<PathBuf>,
        #[arg(long)]
        dimensions: Option<usize>,
        #[arg(long)]
        no_normalize: bool,
        #[arg(long)]
        json: bool,
    },
    /// Compare tokenization and embeddings against llama.cpp (cosine >= 0.9999).
    Compare {
        #[arg(long)]
        model: PathBuf,
        #[arg(
            long,
            default_value = "/home/isaac/aurora/build/llama-vk/bin/llama-embedding"
        )]
        llama_embedding: PathBuf,
        #[arg(
            long,
            default_value = "/home/isaac/aurora/build/llama-vk/bin/llama-tokenize"
        )]
        llama_tokenize: PathBuf,
        #[arg(long, default_value = "/tmp/eg2_long.txt")]
        long_file: PathBuf,
    },
    /// Benchmark throughput and latency (respects LILY_KERNEL_PROFILE=1).
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        #[arg(long, default_value_t = 10)]
        iters: usize,
        #[arg(long)]
        matrix: bool,
    },
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let d = (na.sqrt() * nb.sqrt()).max(1e-30);
    (dot / d) as f32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn profile_report(iters: usize) {
    if std::env::var_os("LILY_KERNEL_PROFILE").is_none_or(|v| v == "0") {
        return;
    }
    let passes = lily::metal::profile::take();
    if passes.is_empty() {
        return;
    }
    let mut by: HashMap<&str, (usize, f64)> = HashMap::new();
    let mut total = 0.0;
    for p in &passes {
        for k in &p.kernels {
            let e = by.entry(k.name).or_default();
            e.0 += 1;
            e.1 += k.gpu_secs;
            total += k.gpu_secs;
        }
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let n = iters as f64;
    eprintln!("  ms/iter  share   calls/iter  kernel");
    for (name, (calls, secs)) in rows {
        eprintln!(
            "  {:7.3}  {:5.1}%  {:10.1}  {name}",
            secs / n * 1e3,
            if total > 0.0 { 100.0 * secs / total } else { 0.0 },
            calls as f64 / n
        );
    }
    eprintln!("  {:7.3}  kernels summed per iter", total / n * 1e3);
}

fn run_embed(
    model_path: &Path,
    texts: Vec<String>,
    file: Option<PathBuf>,
    doc: Option<PathBuf>,
    dimensions: Option<usize>,
    no_normalize: bool,
    json_out: bool,
) -> Result<()> {
    lily::instance::acquire()?;
    let mut inputs = texts;
    if let Some(p) = file {
        let s = std::fs::read_to_string(&p)
            .with_context(|| format!("reading {}", p.display()))?;
        for line in s.lines() {
            if !line.is_empty() {
                inputs.push(line.to_string());
            }
        }
    }
    if let Some(p) = doc {
        let s = std::fs::read_to_string(&p)
            .with_context(|| format!("reading {}", p.display()))?;
        inputs.push(s.trim_end_matches(['\r', '\n']).to_string());
    }
    ensure!(!inputs.is_empty(), "provide --text, --file, or --doc");

    let ctx = MetalContext::new()?;
    let model = EmbeddingGemma2Model::load(&ctx, model_path)?;
    let max_toks = inputs.len() * 256;
    let mut sc = model.new_scratch(&ctx, max_toks.min(4096), inputs.len().max(8))?;
    let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    let (embs, prompt_tokens) =
        model.embed_texts(&ctx, &mut sc, &refs, dimensions, !no_normalize)?;

    if json_out {
        let data: Vec<_> = embs
            .iter()
            .enumerate()
            .map(|(i, e)| {
                serde_json::json!({
                    "object": "embedding",
                    "index": i,
                    "embedding": e,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "object": "list",
                "data": data,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens,
                }
            }))?
        );
    } else {
        for (i, e) in embs.iter().enumerate() {
            let preview: Vec<String> =
                e.iter().take(6).map(|v| format!("{v:.6}")).collect();
            let norm: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            println!(
                "seq {i}: dim={} norm={norm:.6} [{}, ...]",
                e.len(),
                preview.join(", ")
            );
        }
    }
    Ok(())
}

fn llama_tokenize_ids(bin: &Path, model: &Path, text: &str) -> Result<Vec<u32>> {
    let tmp = std::env::temp_dir().join("lily_embed_tok.txt");
    std::fs::write(&tmp, text)?;
    let out = Command::new(bin)
        .arg("-m")
        .arg(model)
        .arg("-f")
        .arg(&tmp)
        .arg("--ids")
        .arg("--no-parse-special")
        .output()
        .with_context(|| format!("running {}", bin.display()))?;
    ensure!(
        out.status.success(),
        "llama-tokenize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .rfind(|l| l.trim_start().starts_with('['))
        .context("missing token list from llama-tokenize")?;
    let ids: Vec<u32> = serde_json::from_str(line.trim())?;
    Ok(ids)
}

fn llama_embeddings(bin: &Path, model: &Path, lines: &[&str]) -> Result<Vec<Vec<f32>>> {
    let tmp = std::env::temp_dir().join("lily_embed_ref.txt");
    {
        let mut f = std::fs::File::create(&tmp)?;
        for (i, l) in lines.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{l}")?;
        }
    }
    let out = Command::new(bin)
        .arg("-m")
        .arg(model)
        .arg("-f")
        .arg(&tmp)
        .arg("-c")
        .arg("4096")
        .arg("-b")
        .arg("4096")
        .arg("-ub")
        .arg("4096")
        .arg("--embd-output-format")
        .arg("json")
        .arg("--no-warmup")
        .output()
        .with_context(|| format!("running {}", bin.display()))?;
    ensure!(
        out.status.success(),
        "llama-embedding failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let start =
        stdout.find('{').context("no JSON payload in llama-embedding output")?;
    let val: serde_json::Value = serde_json::from_str(&stdout[start..])?;
    let arr =
        val["data"].as_array().context("missing data array in llama-embedding JSON")?;
    ensure!(
        arr.len() == lines.len(),
        "llama-embedding returned {} vectors for {} inputs",
        arr.len(),
        lines.len()
    );
    arr.iter()
        .map(|item| {
            item["embedding"]
                .as_array()
                .context("missing embedding array")?
                .iter()
                .map(|v| v.as_f64().map(|x| x as f32).context("non-numeric float"))
                .collect::<Result<Vec<f32>>>()
        })
        .collect()
}

fn run_compare(
    model_path: &Path,
    llama_emb_bin: &Path,
    llama_tok_bin: &Path,
    long_file: &Path,
) -> Result<()> {
    lily::instance::acquire()?;
    let tok_cases = [
        "task: search result | query: What is fast Vulkan inference on Apple M5 Pro?",
        "fn main() { println!(\"hello\"); }",
        "   leading whitespace\tand newlines\nnext line — café 🚀",
        "short",
    ];
    let batch_texts = [
        "task: search result | query: What is fast Vulkan inference on Apple M5 Pro?",
        "task: search result | query: How does bidirectional sliding-window attention work in EmbeddingGemma 2?",
        "fn dot_product(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }",
        "Apple M5 Pro features unified memory and cooperative matrix units.",
        "One short string.",
        "Another longer query comparing variable-length sequence packing with zero padding overhead.",
    ];
    let long_text = if long_file.exists() {
        std::fs::read_to_string(long_file)?
            .replace(['\r', '\n'], " ")
            .trim()
            .to_string()
    } else {
        "Apple M5 Pro runs non-causal sliding-window attention with symmetric context bounds across 24 transformer layers. ".repeat(100)
    };

    // Run llama.cpp references BEFORE opening Lily's MetalContext so GPU isn't shared.
    let mut ref_toks = Vec::with_capacity(tok_cases.len());
    for t in tok_cases {
        ref_toks.push(llama_tokenize_ids(llama_tok_bin, model_path, t)?);
    }
    let ref_single = llama_embeddings(llama_emb_bin, model_path, &[batch_texts[0]])?;
    let ref_batch = llama_embeddings(llama_emb_bin, model_path, &batch_texts)?;
    let ref_long = llama_embeddings(llama_emb_bin, model_path, &[long_text.as_str()])?;

    let ctx = MetalContext::new()?;
    let model = EmbeddingGemma2Model::load(&ctx, model_path)?;
    let tok = model.tokenizer.as_ref().context("model missing tokenizer")?;

    // 1. Tokenizer parity
    for (i, t) in tok_cases.iter().enumerate() {
        let got = tok.encode(t)?;
        ensure!(
            got == ref_toks[i],
            "tokenizer mismatch on case {i}:\n  lily:  {got:?}\n  llama: {:?}",
            ref_toks[i]
        );
    }
    println!(
        "tokenizer: all {} cases match llama-tokenize identically",
        tok_cases.len()
    );

    // 2. Single, batched, long SWA embeddings
    let long_ids = tok.encode(&long_text)?;
    let mut sc =
        model.new_scratch(&ctx, long_ids.len().max(2048), batch_texts.len().max(8))?;

    let (lily_single, _) =
        model.embed_texts(&ctx, &mut sc, &[batch_texts[0]], None, true)?;
    let (lily_batch, _) = model.embed_texts(&ctx, &mut sc, &batch_texts, None, true)?;
    let (lily_long, _) =
        model.embed_texts(&ctx, &mut sc, &[long_text.as_str()], None, true)?;

    let check = |label: &str, a: &[f32], b: &[f32], min_cos: f32| -> Result<()> {
        let c = cosine(a, b);
        let md = max_abs_diff(a, b);
        println!("{label}: cosine={c:.6} max_abs={md:.6}");
        ensure!(c >= min_cos, "{label} cosine {c} < {min_cos}");
        Ok(())
    };

    check("single_short", &lily_single[0], &ref_single[0], 0.9999)?;
    for i in 0..batch_texts.len() {
        check(&format!("batch[{i}]"), &lily_batch[i], &ref_batch[i], 0.9999)?;
    }
    check(
        &format!("long_swa({} toks)", long_ids.len()),
        &lily_long[0],
        &ref_long[0],
        0.9999,
    )?;

    // 3. Packed batch vs single-sequence consistency
    for (i, &t) in batch_texts.iter().enumerate() {
        let (solo, _) = model.embed_texts(&ctx, &mut sc, &[t], None, true)?;
        check(&format!("packed_vs_single[{i}]"), &lily_batch[i], &solo[0], 0.99995)?;
    }

    Ok(())
}

fn bench_shape(
    ctx: &MetalContext,
    model: &EmbeddingGemma2Model,
    sc: &mut Scratch,
    batch: usize,
    tokens: usize,
    warmup: usize,
    iters: usize,
) -> Result<()> {
    let mut seq = Vec::with_capacity(tokens);
    seq.push(model.cfg.bos);
    for p in 1..tokens.saturating_sub(1) {
        seq.push(100 + (p as u32 % 4096));
    }
    if tokens > 1 {
        seq.push(model.cfg.eos);
    }
    let seqs: Vec<&[u32]> = vec![seq.as_slice(); batch];

    for _ in 0..warmup {
        let _ = model.embed_token_batches(ctx, sc, &seqs, None, true)?;
    }
    let _ = lily::metal::profile::take();

    let mut dts = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = model.embed_token_batches(ctx, sc, &seqs, None, true)?;
        dts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    dts.sort_by(f64::total_cmp);
    let med = dts[dts.len() / 2];
    let min = dts[0];
    let max = *dts.last().unwrap_or(&med);
    let total_tok = (batch * tokens) as f64;
    let seq_s = (batch as f64) / (med * 1e-3);
    let tok_s = total_tok / (med * 1e-3);
    println!(
        "batch={batch:3} len={tokens:4} total_tok={:5}: median={med:7.3} ms (min={min:7.3}, max={max:7.3})  {seq_s:8.1} seq/s  {tok_s:9.1} tok/s",
        batch * tokens
    );
    profile_report(iters);
    Ok(())
}

fn run_bench(
    model_path: &Path,
    batch: usize,
    tokens: usize,
    warmup: usize,
    iters: usize,
    matrix: bool,
) -> Result<()> {
    lily::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let model = EmbeddingGemma2Model::load(&ctx, model_path)?;
    let mut sc = model.new_scratch(&ctx, (batch * tokens).max(4096), batch.max(64))?;

    if matrix {
        for &(b, l) in &[
            (1usize, 32usize),
            (1, 128),
            (1, 512),
            (1, 2048),
            (16, 64),
            (32, 64),
            (64, 64),
            (8, 512),
            (2, 2048),
        ] {
            bench_shape(&ctx, &model, &mut sc, b, l, warmup, iters)?;
        }
    } else {
        bench_shape(&ctx, &model, &mut sc, batch, tokens, warmup, iters)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Embed { model, text, file, doc, dimensions, no_normalize, json } => {
            run_embed(&model, text, file, doc, dimensions, no_normalize, json)
        }
        Cmd::Compare { model, llama_embedding, llama_tokenize, long_file } => {
            run_compare(&model, &llama_embedding, &llama_tokenize, &long_file)
        }
        Cmd::Bench { model, batch, tokens, warmup, iters, matrix } => {
            run_bench(&model, batch, tokens, warmup, iters, matrix)
        }
    }
}
