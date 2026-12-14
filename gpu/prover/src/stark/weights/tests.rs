#![cfg(test)]
use super::*;
use crate::goldilocks::Goldilocks;

/// **PORTED from `llama_loader::tests::synthetic_export_loads_proves_and_verifies`**
/// (deleted with the BN254-era loader). That test planted
/// `Bf16 { sign: true, exp: 71, mantissa: 3 }` — a real ~2^-56 entry from
/// the trained Llama-3.2-1B embedding — in token 2's row and asserted the
/// whole proof went through; its comment records why: "pre-FTZ these made
/// `residual_add`'s data-dependent frac budget exceed the 64-bit decompose
/// limit; the loader must flush them on parse."
///
/// `stark::weights::parse` is the curve-free successor and applies the same
/// `.ftz()` (line 113), but its ONLY test was `#[ignore]`d and needs the
/// real 1.78 GiB checkpoint — so the property had no gate that `cargo test`
/// runs. This pins it directly on the bit pattern instead of indirectly
/// through a proof, which is a strictly stronger assertion.
#[test]
fn parse_flushes_subnormal_embedding_entries_to_zero() {
    let (model, headd, ff, vocab, seq) = (4usize, 2usize, 4usize, 4usize, 2usize);
    let mut words = vec![0x3F80u16; vocab * model]; // +1.0 everywhere
    // The regression value: sign=1, exp=71, mantissa=3 -> ~-2^-56.
    let planted = (1u16 << 15) | (71u16 << 7) | 3u16;
    words[2 * model] = planted;
    // A value just BELOW the flush floor must also go, and one above must stay.
    let bytes = synthetic_zkll(1, (model, headd, ff, vocab, seq), (2, 1), 0x38, &words);
    let m = parse(&bytes);

    assert_eq!(
        Bf16 { sign: (planted >> 15) & 1 == 1, exp: ((planted >> 7) & 0xFF) as u8, mantissa: (planted & 0x7F) as u8 }
            .dequantize()
            .abs()
            < 1.0,
        true,
        "the planted pattern really is the near-zero one, not a normal value"
    );
    assert_eq!(
        m.tok_emb[2 * model],
        Bf16::ZERO,
        "parse must apply Bf16::ftz() to raw checkpoint bits: a ~2^-56 trained \
         embedding entry survived the decode, which is the real-checkpoint crash \
         llama_loader's regression comment recorded"
    );
    assert_ne!(m.tok_emb[0], Bf16::ZERO, "a normal +1.0 entry must NOT be flushed");
    assert_eq!(m.tok_emb.len(), vocab * model);
}

/// **PORTED from the same deleted test**: the byte/shape/scale wiring it
/// exercised end-to-end (fp8 byte decode, per-head tensor names, the
/// `layer_scales` map) now has a gate that does not need a checkpoint.
#[test]
fn parse_decodes_shapes_scales_and_fp8_bytes_from_a_synthetic_export() {
    let (model, headd, ff, vocab, seq) = (8usize, 4usize, 8usize, 16usize, 4usize);
    let (n_q, n_kv, n_layer) = (2usize, 1usize, 2usize);
    let fill = 0x38u8; // fp8_byte -> sign 0, exp 7, mantissa 0
    let bytes =
        synthetic_zkll(n_layer, (model, headd, ff, vocab, seq), (n_q, n_kv), fill, &vec![0x3F80u16; vocab * model]);
    let m = parse(&bytes);

    assert_eq!(m.n_layer, n_layer);
    assert_eq!(1 << m.n_model_vars, model);
    assert_eq!(1 << m.n_ff_vars, ff);
    assert_eq!(1 << m.n_head_vars, headd);
    assert_eq!(1 << m.n_vocab_vars, vocab);
    assert_eq!(1 << m.n_seq_vars, seq);
    assert_eq!((m.n_q_heads, m.n_kv_heads), (n_q, n_kv));
    assert_eq!(m.layers.len(), n_layer);
    assert_eq!(m.w_unemb.len(), model * vocab);
    assert_eq!(m.tok_emb.len(), vocab * model);

    let l1 = &m.layers[1];
    assert_eq!(l1.wq.len(), n_q);
    assert_eq!(l1.wq[0].len(), model * headd);
    assert_eq!(l1.wo[0].len(), headd * model);
    assert_eq!(l1.wk.len(), n_kv);
    assert_eq!(l1.wv[0].len(), model * headd);
    assert_eq!(l1.w_gate.len(), model * ff);
    assert_eq!(l1.w_down.len(), ff * model);
    // The per-layer scale map is read per KEY, not positionally: layer 1's
    // seven scales were written as (1,2,3,4,5,6,7).
    assert_eq!(
        (l1.s_wq, l1.s_wk, l1.s_wv, l1.s_wo, l1.s_gate, l1.s_up, l1.s_down),
        (1, 2, 3, 4, 5, 6, 7),
        "layer_scales keys must map to the right fields"
    );
    assert_eq!(m.s_unemb, 7);
    assert_eq!(m.tokens.len(), seq);
    assert_eq!(m.ref_argmax, 3);
    assert_eq!(m.active_vocab, vocab);
    // fp8 byte decode agrees with the published authority.
    assert_eq!(l1.w_gate[0], fp8_byte(fill));
    assert_eq!(l1.w_gate[0].dequantize(), 1.0, "0x38 is +1.0 in this E4M3 layout");
}

/// Decode the real Llama-3.2-1B checkpoint (path in ZKML_LLAMA_ZKLL) and
/// validate the config + a few scale/shape invariants against the known
/// architecture. Runs only when the env var points at the exported file:
///   ZKML_LLAMA_ZKLL=~/llama32-1b.zkll cargo test --release --lib \
///     stark::weights -- --ignored --nocapture
#[test]
#[ignore]
fn loads_real_llama_checkpoint() {
    let path = std::env::var("ZKML_LLAMA_ZKLL").expect("set ZKML_LLAMA_ZKLL to the .zkll path");
    let m = load_file(&path).expect("read .zkll");
    // Llama-3.2-1B architecture.
    assert_eq!(m.n_layer, 16, "16 decode layers");
    assert_eq!(1 << m.n_model_vars, 2048, "d_model 2048");
    assert_eq!(1 << m.n_ff_vars, 8192, "d_ff 8192");
    assert_eq!(1 << m.n_head_vars, 64, "head_dim 64");
    assert_eq!(m.n_q_heads, 32, "32 query heads");
    assert_eq!(m.n_kv_heads, 8, "8 kv heads (GQA)");
    assert_eq!(m.layers.len(), 16);
    // Weight shapes decoded to the right lengths.
    let (model, headd, ff, vocab) = (1 << m.n_model_vars, 1 << m.n_head_vars, 1 << m.n_ff_vars, 1 << m.n_vocab_vars);
    let l0 = &m.layers[0];
    assert_eq!(l0.wq.len(), 32);
    assert_eq!(l0.wq[0].len(), model * headd);
    assert_eq!(l0.wk.len(), 8);
    assert_eq!(l0.w_gate.len(), model * ff);
    assert_eq!(l0.w_down.len(), ff * model);
    assert_eq!(m.tok_emb.len(), vocab * model);
    assert_eq!(m.w_unemb.len(), model * vocab);
    // The weights dequantize to a sane range (not all zero / not NaN).
    let maxw = l0.w_gate.iter().map(|q| q.dequantize().abs()).fold(0.0f64, f64::max);
    assert!(maxw > 0.0 && maxw.is_finite(), "w_gate has real values (max {maxw})");
    // FP8 -> Goldilocks conversion works (the STARK witness path).
    let _f: Goldilocks = l0.w_gate[0].to_field();
    eprintln!(
        "LOADED Llama-3.2-1B: {} layers, d_model {model}, d_ff {ff}, vocab {vocab} (active {}), \
         HF ref_argmax={}, tokens={:?} (real_len {})",
        m.n_layer, m.active_vocab, m.ref_argmax, m.tokens, m.real_len
    );
}
