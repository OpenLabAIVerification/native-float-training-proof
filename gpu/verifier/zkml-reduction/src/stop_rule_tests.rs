//! A short span with no licensing EOS is refused: statement screen, head claim.

use crate::resident::head::sound::OutputClaim;
use zkml_verifier::sound_inference::{
    DeclaredFracs, Dims, LayerRoots, LayerStatement, LeafFracs, RopeStatement, SoundInferenceStatement, MIN_PCS_QUERIES,
};

/// A `shape_ok` statement over a window of 4 and a vocabulary of 4.
fn stmt(prompt_len: u32, response: Vec<u32>, eos_ids: Vec<u32>) -> SoundInferenceStatement {
    SoundInferenceStatement {
        pcs_queries: MIN_PCS_QUERIES,
        dims: Dims { n_s_vars: 2, n_dim_vars: 2, n_q_heads: 1, n_kv_heads: 1, n_vocab_vars: 2, ..Default::default() },
        rope: RopeStatement { n_seq_vars: 2, n_dim_vars: 2, ..Default::default() },
        token_ids: Some(vec![0, 1, 2, 3]),
        prompt_len,
        response,
        eos_ids,
        layers: vec![LayerStatement {
            roots: LayerRoots { wq: vec![[0u8; 32]], wo: vec![[0u8; 32]], wk: vec![[0u8; 32]], wv: vec![[0u8; 32]], ..Default::default() },
            declared: DeclaredFracs { num: vec![0], ..Default::default() },
            leaves: LeafFracs { wq: vec![0], wo: vec![0], wk: vec![0], wv: vec![0], ..Default::default() },
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// (prompt_len, response, eos set, admissible); a span fills the window at 4.
const CASES: [(u32, &[u32], &[u32], bool); 9] = [
    (4, &[1], &[], true),        // full window, no EOS set
    (4, &[1], &[3], true),       // full window, EOS set misses it
    (2, &[1], &[], false),       // short, no EOS set
    (2, &[1], &[2], false),      // short, EOS set lacks the last
    (2, &[1], &[1], true),       // short, the last token is in the set
    (2, &[1], &[0, 1, 3], true), // short, the last token is 1 of 3
    (2, &[1, 2], &[1], false),   // short, stop token mid-span
    (2, &[1, 2], &[2], true),    // short, the last token is the stop token
    (2, &[1, 2, 3], &[], true),  // fills the window with 3 tokens, no EOS set
];

#[test]
fn a_short_span_without_a_licensing_eos_is_refused_by_the_statement_screen() {
    let mut ok = 0;
    let mut refused = 0;
    for (p, r, e, want) in CASES {
        let s = stmt(p, r.to_vec(), e.to_vec());
        assert_eq!(s.shape_ok(), want, "prompt_len {p}, response {r:?}, eos {e:?}");
        if want { ok += 1 } else { refused += 1 }
    }
    assert_eq!((ok, refused), (6, 3), "every case ran, both verdicts occur");
}

#[test]
fn a_short_span_without_a_licensing_eos_is_refused_by_the_head_claim() {
    let mut ok = 0;
    let mut refused = 0;
    for (p, r, e, want) in CASES {
        let claim = OutputClaim {
            prompt_len: p as usize,
            response: r.iter().map(|&t| t as usize).collect(),
            eos_ids: e.iter().map(|&t| t as usize).collect(),
        };
        assert_eq!(claim.span_ends_legally(4), want, "prompt_len {p}, response {r:?}, eos {e:?}");
        if want { ok += 1 } else { refused += 1 }
    }
    assert_eq!((ok, refused), (6, 3), "every case ran, both verdicts occur");
}
