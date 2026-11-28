//! EmbeddingGemma 2 metadata parsing and validation tests.

use std::collections::BTreeMap;

use super::*;

const VOCAB: u64 = 262144;

fn published() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.to_string(), v);
    };
    put("general.architecture", Value::Str(ARCH.into()));
    for (k, v) in [
        ("block_count", 24u32),
        ("context_length", 262144),
        ("embedding_length", 512),
        ("embedding_length_per_layer_input", 512),
        ("embedding_length_out", 768),
        ("feed_forward_length", 2048),
        ("attention.head_count", 4),
        ("attention.key_length", 512),
        ("attention.value_length", 512),
        ("attention.key_length_swa", 256),
        ("attention.value_length_swa", 256),
        ("rope.dimension_count", 512),
        ("rope.dimension_count_swa", 256),
        ("attention.sliding_window", 1024),
        ("attention.shared_kv_layers", 0),
        ("pooling_type", 1),
    ] {
        put(&format!("{ARCH}.{k}"), Value::U32(v));
    }
    put(&format!("{ARCH}.attention.causal"), Value::Bool(false));
    put(&format!("{ARCH}.rope.freq_base"), Value::F32(1e6));
    put(&format!("{ARCH}.rope.freq_base_swa"), Value::F32(1e4));
    put(&format!("{ARCH}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    put(
        &format!("{ARCH}.attention.head_count_kv"),
        Value::Array(
            (0..24).map(|il| Value::U32(if il % 6 == 5 { 1 } else { 2 })).collect(),
        ),
    );
    put(
        &format!("{ARCH}.attention.sliding_window_pattern"),
        Value::Array((0..24).map(|il| Value::Bool(il % 6 != 5)).collect()),
    );
    put("tokenizer.ggml.bos_token_id", Value::U32(2));
    put("tokenizer.ggml.eos_token_id", Value::U32(1));
    put("tokenizer.ggml.add_bos_token", Value::Bool(true));
    put("tokenizer.ggml.add_eos_token", Value::Bool(true));
    m
}

fn with(k: &str, v: Value) -> BTreeMap<String, Value> {
    let mut m = published();
    m.insert(k.to_string(), v);
    m
}

fn err(m: &BTreeMap<String, Value>, vocab: u64) -> String {
    match Config::from_metadata(m, vocab) {
        Ok(_) => panic!("expected error, got Ok"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn published_header_parses() {
    let c = Config::from_metadata(&published(), VOCAB).unwrap();
    let want = Config::embeddinggemma_2();
    assert_eq!(format!("{c:?}"), format!("{want:?}"));
    c.validate().unwrap();
}

#[test]
fn invalid_shapes_and_semantics_are_refused() {
    assert!(
        err(&with("general.architecture", Value::Str("gemma4".into())), VOCAB)
            .contains("expected")
    );
    assert!(
        err(&with(&format!("{ARCH}.attention.causal"), Value::Bool(true)), VOCAB)
            .contains("causal")
    );
    assert!(
        err(&with(&format!("{ARCH}.pooling_type"), Value::U32(2)), VOCAB)
            .contains("pooling_type")
    );
    assert!(
        err(&with(&format!("{ARCH}.attention.shared_kv_layers"), Value::U32(2)), VOCAB)
            .contains("shared_kv_layers")
    );
    assert!(
        err(&with(&format!("{ARCH}.embedding_length"), Value::U32(500)), VOCAB)
            .contains("multiples of 64")
    );
    assert!(
        err(&with(&format!("{ARCH}.embedding_length_out"), Value::U32(700)), VOCAB)
            .contains("multiples of 64")
    );
    assert!(
        err(
            &with(&format!("{ARCH}.attention.sliding_window"), Value::U32(1023)),
            VOCAB
        )
        .contains("sliding window")
    );
    assert!(
        err(&with(&format!("{ARCH}.attention.value_length"), Value::U32(256)), VOCAB)
            .contains("widths differ")
    );
}
