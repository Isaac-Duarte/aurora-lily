//! Tensor schema tests for EmbeddingGemma 2.

use std::collections::BTreeMap;

use super::*;

type Table = BTreeMap<String, (Vec<u64>, GgmlType)>;

fn published(cfg: &Config) -> Table {
    expected(cfg).into_iter().map(|x| (x.name, (x.dims, x.types[0]))).collect()
}

#[test]
fn published_layout_passes_and_q8_bf16_mix_passes() {
    let cfg = Config::embeddinggemma_2();
    let mut m = published(&cfg);
    assert_eq!(m.len(), 413);
    validate(&expected(&cfg), |n| m.get(n).cloned()).unwrap();

    // Mixed Q8_0 + BF16 as in ggml-org's Q8_0 GGUF.
    for (k, (_, ty)) in &mut m {
        if *ty == GgmlType::Bf16 && k != "per_layer_model_proj.weight" {
            *ty = GgmlType::Q8_0;
        }
    }
    validate(&expected(&cfg), |n| m.get(n).cloned()).unwrap();

    // UD-Q4_K_XL mix: Q4_K, Q5_K, Q6_K, Q8_0.
    for (k, (_, ty)) in &mut m {
        if *ty == GgmlType::Q8_0 {
            if k == "output.weight" {
                *ty = GgmlType::Q6K;
            } else if !(k.contains("inp_gate") || k.contains(".proj.")) {
                *ty = GgmlType::Q4K;
            }
        } else if k == "per_layer_model_proj.weight" {
            *ty = GgmlType::Q5K;
        }
    }
    validate(&expected(&cfg), |n| m.get(n).cloned()).unwrap();
}

#[test]
fn bad_shapes_or_missing_tensors_fail() {
    let cfg = Config::embeddinggemma_2();
    let mut m = published(&cfg);
    m.get_mut("output.weight").unwrap().0 = vec![768, 512];
    assert!(validate(&expected(&cfg), |n| m.get(n).cloned()).is_err());

    let mut m = published(&cfg);
    m.remove("blk.5.inp_gate.weight");
    assert!(validate(&expected(&cfg), |n| m.get(n).cloned()).is_err());
}
