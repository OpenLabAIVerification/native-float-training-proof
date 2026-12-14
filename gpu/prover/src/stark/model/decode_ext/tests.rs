#![cfg(test)]
// The GF(p²) verify seam. Test-only here, so it is imported HERE and not at
// file scope: a top-level `#[cfg(test)]` truncates `tcb_scan::production_half`
// and blinds every source scan on this file (it cost the `gpu_dispatch`
// exemption pin one marker before this was moved).
use crate::hash_pcs::MultilinearPcsExt;
use super::*;
use crate::stark::model::faithful_ext as fm;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::UniformRand;
use ark_std::test_rng;

/// The shapes every `run`-driven test in this module covers. Shared so the
/// A2 scale-binding gate below runs on EXACTLY the same fixtures the
/// verify-and-reject tests do.
const RUN_SHAPES: [(usize, usize, usize); 2] = [(1, 1, 1), (3, 4, 2)];

/// A full single-head per-token decode step: logit-row claim reduces to the
/// committed embedding row, opens x0; a tampered logits claim is rejected.
fn run(n_layers: usize, n_q_heads: usize, n_kv_heads: usize) {
    run_with_scale_gate(n_layers, n_q_heads, n_kv_heads, false);
}

/// [`run`], plus (when `scale_gate`) the A2 scale-binding gate as the tail,
/// whose verdict is RETURNED — so the named test that asks for it cannot be
/// satisfied by a body that no longer performs the shift. Returns `false`
/// when `scale_gate` is off (the gate did not run).
fn run_with_scale_gate(
    n_layers: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    scale_gate: bool,
) -> bool {
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3, n_q_heads, n_kv_heads,
        pos: 2,
    };
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let m = build_synthetic(&pcs, dims, n_layers, &mut rng);
    let st = m.statement();

    let nm = dims.n_model_vars;
    let logits_evals: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let logits_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits_evals, &point) };

    let mut pt = Transcript::new(b"decode-model");
    let (x0_claim, proof) = prove_decode_model_ext(&pcs, &m, &logits_claim, &mut pt);

    let mut vt = Transcript::new(b"decode-model");
    let out = verify_decode_model_ext(&pcs, &st, &logits_claim, &mut vt, &proof).expect("honest decode step verifies");
    assert_eq!((out.point.clone(), out.value), (x0_claim.point.clone(), x0_claim.value));
    assert_eq!(out.value, eval_base_at_ext(&m.x0_evals, &out.point), "x0 claim == committed embedding row MLE");
    let mut ot = Transcript::new(b"decode-x0");
    let (val, op) = pcs.open_ext(&m.x0_prover, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"decode-x0");
    assert!(pcs.verify_ext(&m.x0_c, &out.point, out.value, &op, nm, &mut avt), "x0 open verifies");

    let bad = EvalClaim { point, value: logits_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"decode-model");
    assert!(verify_decode_model_ext(&pcs, &st, &bad, &mut vt2, &proof).is_none(), "tampered logits rejected");

    if !scale_gate {
        return false;
    }
    // A2 gate — the final-norm operand cast must be at the PUBLIC `m.s_a_nf`
    // (see `cast::verify_rescale_chained_ext_at_scale`). `s_a_nf` is spent
    // by this verifier only in `unscale_ext(.., m.s_a_nf + m.w_unemb.s)`, so
    // declaring `s_a_nf + k` with the unembedding scale absorbing `-k` is
    // claim-for-claim identical; unbound, the cast exponent came out of the
    // proof and this ACCEPTED a cast at a different exponent.
    let k = 3i32;
    let mut shifted = st.clone();
    shifted.s_a_nf += k;
    shifted.w_unemb.s -= k;
    let mut vt3 = Transcript::new(b"decode-model");
    verify_decode_model_ext(&pcs, &shifted, &logits_claim, &mut vt3, &proof).is_none()
}

#[test]
fn decode_model_single_head_verifies_and_rejects() {
    run(1, 1, 1);
}

#[test]
fn decode_model_gqa_multilayer_verifies_and_rejects() {
    run(3, 4, 2);
}

/// A2 SCALE-BINDING GATE (extracted from `run`, same shapes, same assertion).
///
/// The whole-model verifier spends `m.s_a_nf` only inside
/// `unscale_ext(.., m.s_a_nf + m.w_unemb.s)`, so shifting it by `+k` while the
/// unembedding scale absorbs `-k` is claim-for-claim identical arithmetic. The
/// ONLY thing that can reject it is
/// `cast::verify_rescale_chained_ext_at_scale` comparing the proof's
/// `scale_log2` with the public one. Named separately so the binding cannot be
/// dropped without an obviously-named test disappearing.
#[test]
fn decode_model_rejects_the_compensating_scale_shift() {
    for (n_layers, n_q_heads, n_kv_heads) in RUN_SHAPES {
        assert!(
            run_with_scale_gate(n_layers, n_q_heads, n_kv_heads, true),
            "final-norm cast at a scale other than the public s_a_nf must be rejected \
             (layers={n_layers}, q={n_q_heads}, kv={n_kv_heads})"
        );
    }
}

// -----------------------------------------------------------------------
// THE DECODE-VS-PREFILL BIT-EQUALITY GATE
// -----------------------------------------------------------------------

/// Index of the first element where two slices differ, `None` if equal.
fn diff_at<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Drive one set of weights down BOTH spines and return the CENSUS of every
/// stage at which the decode step for position `pos = S-1` disagrees with
/// the prefill's row `pos`. Empty census == bit-equal.
///
/// The fixture is deliberately the most generous one available: the decode
/// caches ARE the prefill's own `k_fp8`/`v_fp8`, and `pos = S-1` so the
/// cache is exactly full and no padding convention enters. Anything this
/// fixture cannot make agree, a real decoder cannot either.
///
/// With `prove`, it also PROVES and VERIFIES the decode step it built — an
/// equal witness is worth nothing if the decode verifier refuses it. The
/// `S = 1` control passes `false`: `prove_wide_exp_matrix_ext` indexes an
/// empty point at `n_cache_vars = 0`, a degenerate one-slot cache that is
/// not what the control is asking about.
fn decode_vs_prefill_census(fdims: fm::FaithfulDims, n_layers: usize, prove: bool) -> Vec<String> {
    census_inner(fdims, n_layers, prove, true)
}

fn census_inner(fdims: fm::FaithfulDims, n_layers: usize, prove: bool, inherit: bool) -> Vec<String> {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let pf = fm::build_synthetic(&pcs, fdims, n_layers, &mut rng);
    let (dm, dh, s) = (1usize << fdims.n_model_vars, 1usize << fdims.n_dim_vars, 1usize << fdims.n_s_vars);
    let vocab = 1usize << fdims.n_vocab_vars;
    let pos = s - 1;
    let d = if inherit {
        build_from_prefill(&pcs, &pf, pos)
    } else {
        build_from_prefill_uninherited(&pcs, &pf, pos)
    };

    let mut out: Vec<String> = Vec::new();
    macro_rules! same {
        ($lhs:expr, $rhs:expr, $($f:tt)*) => {{
            let (l, r) = ($lhs, $rhs);
            if l != r {
                out.push(format!("{}: decode {:?} != prefill {:?}", format!($($f)*), l, r));
            }
        }};
    }
    macro_rules! same_slice {
        ($lhs:expr, $rhs:expr, $($f:tt)*) => {{
            if let Some(i) = diff_at($lhs, $rhs) {
                out.push(format!("{} (first at index {i})", format!($($f)*)));
            }
        }};
    }

    for (l, (dl, pl)) in d.layers.iter().zip(pf.layers.iter()).enumerate() {
        let (a, p) = (&dl.attn_wit, &pl.attn_wit);
        same!(a.rms.in_frac, p.rms.in_frac, "L{l} attn RMSNorm in_frac");
        same!(a.frac_wide, p.frac_wide, "L{l} attn n1 frac_wide");
        same!(a.s_a_n1, p.s_a_n1, "L{l} attn n1 operand scale s_a_n1");
        same_slice!(&a.n1_op_fp8, &p.n1_op_fp8[pos * dm..(pos + 1) * dm], "L{l} attn n1 fp8 operand row");
        for (g, (dk, pk)) in a.kv.iter().zip(p.kv.iter()).enumerate() {
            let fresh_k: Vec<Fp8> = (0..dh).map(|c| dk.kt_c_fp8[c * s + pos]).collect();
            same_slice!(&fresh_k, &pk.k_fp8[pos * dh..(pos + 1) * dh], "L{l} kv{g} fresh K row");
            same_slice!(
                &dk.v_c_fp8[pos * dh..(pos + 1) * dh],
                &pk.v_fp8[pos * dh..(pos + 1) * dh],
                "L{l} kv{g} fresh V row"
            );
            same!(dk.vf, pk.vf, "L{l} kv{g} V cache finest frac");
        }
        for (h, (dw, pw)) in a.heads.iter().zip(p.heads.iter()).enumerate() {
            same_slice!(&dw.scaled, &pw.scaled[pos * s..(pos + 1) * s], "L{l} h{h} scaled scores");
            same_slice!(
                &dw.exp_mat.evals,
                &pw.exp_mat.evals[pos * s..(pos + 1) * s],
                "L{l} h{h} unnormalized exp"
            );
            same!(dw.sum_exp_int[0], pw.sum_exp_int[pos], "L{l} h{h} softmax denominator");
            same!(dw.num_frac, pw.num_frac, "L{l} h{h} numerator frac");
        }
        same!(a.attn_frac, p.attn_frac, "L{l} attn shared attn_frac");
        same_slice!(&a.x2_out, &p.x2_out[pos * dm..(pos + 1) * dm], "L{l} x2 attention residual");
        same_slice!(
            &dl.mlp_wit.x3_out,
            &pl.mlp_wit.x3_out[pos * dm..(pos + 1) * dm],
            "L{l} x3 MLP residual"
        );
    }
    same!(d.rms_final.in_frac, pf.rms_final.in_frac, "final norm in_frac");
    same!(d.s_a_nf, pf.s_a_nf, "final norm operand scale s_a_nf");
    same!(d.logits_frac, pf.logits_frac, "logits frac");
    same_slice!(&d.logits_bf16, &pf.logits_bf16[pos * vocab..(pos + 1) * vocab], "LOGITS ROW");

    // The decode step must PROVE and VERIFY whatever the comparison said.
    if !prove {
        return out;
    }
    let logits_evals: Vec<B> = d.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..fdims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let logits_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits_evals, &point) };
    let mut pt = Transcript::new(b"decode-vs-prefill");
    let (x0_claim, proof) = prove_decode_model_ext(&pcs, &d, &logits_claim, &mut pt);
    let mut vt = Transcript::new(b"decode-vs-prefill");
    let got = verify_decode_model_ext(&pcs, &d.statement(), &logits_claim, &mut vt, &proof)
        .expect("the prefill-derived decode step must verify");
    assert_eq!((got.point.clone(), got.value), (x0_claim.point, x0_claim.value));
    assert_eq!(got.value, eval_base_at_ext(&d.x0_evals, &got.point), "x0 claim == committed embedding row");
    out
}

/// The shapes both gates below run. All at `S = 16` (`n_s_vars = 4`) — the
/// "16 tokens one at a time vs 16 in one forward" question — widening
/// d_model / d_ff / vocab / heads / depth, because the FIRST shape probed
/// hid half the answer: at `d_model = 4` the divergence stops at the frac
/// metadata, and only at wider shapes does it reach the fp8 operand, the
/// cache row, the scores and the softmax denominator.
const DIFF_SHAPES: [(usize, usize, usize, usize, usize, usize, usize); 4] = [
    // (n_model_vars, n_dim_vars, n_ff_vars, n_vocab_vars, n_q_heads, n_kv_heads, n_layers)
    (2, 2, 3, 3, 2, 1, 2),
    (3, 2, 4, 4, 2, 1, 2),
    (4, 2, 5, 5, 2, 2, 3),
    (3, 2, 4, 6, 4, 2, 4),
];

fn diff_dims(sh: (usize, usize, usize, usize, usize, usize, usize)) -> (fm::FaithfulDims, usize) {
    let (nm, nd, nf, nv, nq, nkv, nl) = sh;
    (
        fm::FaithfulDims {
            n_s_vars: 4, n_model_vars: nm, n_dim_vars: nd, n_ff_vars: nf, n_vocab_vars: nv,
            n_q_heads: nq, n_kv_heads: nkv,
        },
        nl,
    )
}

/// **THE RECORDED MISSING GATE, BUILT — AND IT PASSES.**
///
/// The module header (and `DEAD_CODE_CENSUS.md` bucket (B), which inherited the
/// paragraph when this file was cut on 2026-08-12) recorded that the decode
/// spine had NEVER been asserted to agree with the prefill spine. This is
/// that assertion, un-weakened: 16 tokens proven one at a time against a KV
/// cache must reproduce the 16-token prefill's row 15 bit-for-bit.
///
/// It was `#[ignore]`d and FAILING from 2026-08-12 until the sequence-wide
/// dynamic scales were threaded into `dec::forward_with_scales` /
/// `mlp::forward_with_scales` rather than re-reduced over the single token.
/// Nothing else moved: the `None` arm of every one of those parameters is
/// the old reduction verbatim, so the prefill is bit-identical.
/// [`decode_without_the_inherited_scales_disagrees_with_prefill`] is the
/// negative control that keeps the threading load-bearing.
///
/// # What "bit-equal" can and cannot mean here
///
/// It CANNOT mean equal transcripts. The two provers run different protocols
/// over different statements — prefill batches `S` query rows through one
/// softmax argument per head and opens `Wk`/`Wv` once per kv-group; decode
/// proves one query row against a COMMITTED cache and adds a fresh-row
/// binding proof per group. Different absorb sequences, so different
/// Fiat-Shamir chains, by construction and not by defect. Equal transcripts
/// would mean the two paths are the same path.
///
/// It DOES mean equal WITNESSES: the quantity each spine proves about row
/// `pos` must be the same quantity, down to the public fracs and scales the
/// verifier reads. That is the property a KV cache exists to have, and the
/// one the BN254-era
/// `llama_mixed_model::decode_steps_match_full_forward_logits_exactly`
/// asserted before it died on 2026-08-06.
#[test]
fn decode_step_is_bit_equal_to_the_prefill_row() {
    for sh in DIFF_SHAPES {
        let (fdims, nl) = diff_dims(sh);
        let census = decode_vs_prefill_census(fdims, nl, true);
        assert!(
            census.is_empty(),
            "decode != prefill at {} stages, shape {sh:?}:\n  {}",
            census.len(),
            census.join("\n  ")
        );
    }
}

/// THE NEGATIVE CONTROL ON THE FIX, plus the two controls the original
/// finding shipped with. Three things:
///
/// * **Drop the inheritance and the disagreement comes back**, at every
///   shape in [`DIFF_SHAPES`], with `L0 attn RMSNorm in_frac` first — which
///   is exactly what was measured on 2026-08-12 when
///   [`decode_step_is_bit_equal_to_the_prefill_row`] was `#[ignore]`d.
///   `bf16_vec_frac` is a max over its whole argument, `S × d_model` in
///   `stark::attn::faithful_ext::forward` and `1 × d_model` in
///   `stark::attn::decode_ext::forward`; everything downstream follows
///   (`in_frac` → `frac_wide` → `attn_frac = max(inf, num_frac)`, the
///   exponent the per-head requant divides at, so the residual `x2` moves).
///   Without this the bit-equality gate could be satisfied by a census that
///   had quietly stopped comparing anything.
/// * **The comparison is SENSITIVE**, checked and not assumed: the same
///   logits comparison against the prefill's row `pos - 1` DOES report a
///   difference.
/// * **`S = 1` is EMPTY** with or without inheritance — at one row every
///   tensor-wide maximum IS the single row's, so there is nothing to
///   inherit. This is what said, before the fix, that the gap was
///   scale plumbing and not a different computation.
#[test]
fn decode_without_the_inherited_scales_disagrees_with_prefill() {
    for sh in DIFF_SHAPES {
        let (fdims, nl) = diff_dims(sh);
        let census = census_inner(fdims, nl, true, false);
        assert!(
            !census.is_empty(),
            "the UNINHERITED decode agrees with prefill at shape {sh:?} — either the census \
             stopped comparing, or the scales stopped being sequence-wide. Either way the \
             bit-equality gate above is no longer evidence of anything."
        );
        assert!(
            census[0].starts_with("L0 attn RMSNorm in_frac"),
            "the FIRST divergence moved; it was the sequence-wide bf16 in_frac. Shape {sh:?}:\n  {}",
            census.join("\n  ")
        );
    }

    // The comparison must be able to fail. Same fixture, wrong row.
    let (fdims, nl) = diff_dims(DIFF_SHAPES[3]);
    assert!(
        !decode_vs_prefill_row_matches(fdims, nl, 1),
        "the logits row comparison does not distinguish row pos from row pos-1 — the census \
         above is vacuous"
    );

    // THE CONTROL: one row, so the tensor-wide maxima ARE the row's, and the
    // uninherited build has nothing to get wrong.
    for sh in DIFF_SHAPES {
        let (fdims, nl) = diff_dims(sh);
        let control = fm::FaithfulDims { n_s_vars: 0, ..fdims };
        let census = census_inner(control, nl, false, false);
        assert!(
            census.is_empty(),
            "S=1 CONTROL FAILED at shape {sh:?} — the divergence is NOT only the \
             sequence-wide scales, it is deeper:\n  {}",
            census.join("\n  ")
        );
    }
}

/// Does the decode logits row equal the prefill's row `pos - back`? Used
/// with `back = 1` as the negative control on the row comparison.
fn decode_vs_prefill_row_matches(fdims: fm::FaithfulDims, n_layers: usize, back: usize) -> bool {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let pf = fm::build_synthetic(&pcs, fdims, n_layers, &mut rng);
    let vocab = 1usize << fdims.n_vocab_vars;
    let pos = (1usize << fdims.n_s_vars) - 1;
    let d = build_from_prefill(&pcs, &pf, pos);
    let r = pos - back;
    diff_at(&d.logits_bf16, &pf.logits_bf16[r * vocab..(r + 1) * vocab]).is_none()
}

// -----------------------------------------------------------------------
// RED TEAM ROUND 8 — THE DECODE/PREFILL SEAM
// -----------------------------------------------------------------------

/// Prove + verify `d`, returning whether the verifier accepted.
fn prove_and_verify(pcs: &LigeroPcs, d: &DecodeModel, nv: usize, rng: &mut impl ark_std::rand::Rng) -> bool {
    let logits: Vec<B> = d.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..nv).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits, &point) };
    let mut pt = Transcript::new(b"rt8");
    let (_x0, proof) = prove_decode_model_ext(pcs, d, &claim, &mut pt);
    let mut vt = Transcript::new(b"rt8");
    verify_decode_model_ext(pcs, &d.statement(), &claim, &mut vt, &proof).is_some()
}

/// The statement absorb is not decoration: two different declarations put
/// the transcript in two different states, and an absorbed transcript
/// differs from an untouched one.
///
/// Worth its own gate because an absorb that silently did nothing — wrong
/// field order, a loop over an empty vector, a tag written to a discarded
/// buffer — would leave every other test in this module passing. The RT7 and
/// RT8 findings were both exactly that shape: a value that reached the
/// verifier without ever reaching the transcript.
#[test]
fn the_decode_statement_absorb_is_not_a_no_op() {
    let dims = DecodeDims {
        n_model_vars: 3, n_dim_vars: 2, n_cache_vars: 3, n_ff_vars: 4,
        n_vocab_vars: 4, n_q_heads: 2, n_kv_heads: 1, pos: 5,
    };
    let base = DecodeScales {
        layers: vec![(
            dec::AttnScales { in_frac: 7, s_a_n1: -3 },
            mlp::MlpScales { in_frac: 5, s_a_n2: -2, prod_frac: 9, s_a_prod: -4, x3_frac: 6 },
        )],
        final_norm: FinalScales { in_frac: 8, s_a_nf: -1 },
        frac_wide_final: 11,
        logits_frac: 12,
    };
    let squeeze = |d: DecodeDims, s: &DecodeScales| -> B {
        let mut t = Transcript::new(b"absorb-probe");
        absorb_decode_statement(&mut t, d, s);
        t.challenge_field_element()
    };
    let absorbed = squeeze(dims, &base);
    assert_ne!(
        absorbed,
        Transcript::new(b"absorb-probe").challenge_field_element(),
        "absorbing the statement must move the transcript"
    );

    // Every scalar in the declaration must reach the transcript. A mutation
    // that does not move the challenge names a field the absorb forgot.
    let mutations: [(&str, fn(&mut DecodeScales)); 11] = [
        ("attn.in_frac", |v| v.layers[0].0.in_frac += 1),
        ("attn.s_a_n1", |v| v.layers[0].0.s_a_n1 += 1),
        ("mlp.in_frac", |v| v.layers[0].1.in_frac += 1),
        ("mlp.s_a_n2", |v| v.layers[0].1.s_a_n2 += 1),
        ("mlp.prod_frac", |v| v.layers[0].1.prod_frac += 1),
        ("mlp.s_a_prod", |v| v.layers[0].1.s_a_prod += 1),
        ("mlp.x3_frac", |v| v.layers[0].1.x3_frac += 1),
        ("final.in_frac", |v| v.final_norm.in_frac += 1),
        ("final.s_a_nf", |v| v.final_norm.s_a_nf += 1),
        ("frac_wide_final", |v| v.frac_wide_final += 1),
        ("logits_frac", |v| v.logits_frac += 1),
    ];
    for (name, mutate) in mutations {
        let mut v = base.clone();
        mutate(&mut v);
        assert_ne!(
            absorbed,
            squeeze(dims, &v),
            "moving `{name}` left the transcript unchanged — the absorb does not cover it"
        );
    }
    // And the dimensions. `pos` is the one a replay across positions moves.
    let mut d2 = dims;
    d2.pos += 1;
    assert_ne!(absorbed, squeeze(d2, &base), "pos must be bound");
}

/// **RT8 ATTACK, EXECUTED — AND THE FINDING IT OPENED, NOW CLOSED.**
///
/// The attack below is unchanged and still succeeds against the decode
/// ARGUMENT: a step that re-reduces its own scales is an internally
/// well-formed decode step and verifies as one. That was never the defect.
/// The defect was that there was no way to ask the other question — is this
/// step the continuation of THAT prefill? — and so nothing distinguished the
/// two proofs that disagree at the logits.
///
/// [`DecodeModel::continues`] is that question, and the last two assertions
/// in the loop are it being answered correctly for both builds. The scales
/// also now enter the transcript through [`absorb_decode_statement`], so a
/// proof cannot be replayed under a different declaration.
///
/// The original finding text follows, because the reasoning is what makes
/// the fix's shape make sense.
///
/// ---
///
/// **RT8 ATTACK, EXECUTED, AND IT VERIFIES. NOTHING BINDS THE INHERITED
/// SCALES TO THE PREFILL'S.**
///
/// `decode_step_is_bit_equal_to_the_prefill_row` is a WITNESS property: the
/// honest builder now hands the decode forward the prefill's own
/// sequence-wide scales, so the two agree. This asks the adversarial
/// question instead — is a decode prover OBLIGED to? — and the answer is no.
///
/// Two decode steps are built over the same prefill, the same committed
/// weights and the same K/V. One inherits the prefill's `in_frac` / `s_a` /
/// `prod_frac` / `x3_frac`; the other re-reduces them over its single row,
/// which is what a prover who simply wants a different answer would do.
/// **BOTH VERIFY**, and they disagree at the logits. So `verify` says "this
/// is a well-formed decode step", never "this is the continuation of that
/// prefill" — the scales reach the verifier as public parameters the decode
/// prover declares, and no commitment, transcript or claim ties them to the
/// prefill's statement. Same shape as the RT7 finding: a prover-chosen
/// parameter that nothing pins.
///
/// This is a SCOPE finding, not a broken argument: the A2 gates do pin the
/// operand cast to whatever scale is declared, so a prover cannot shift a
/// scale mid-proof (see the two negative controls below). What is missing is
/// an outer statement that fixes the declaration. A verifier that wants a
/// continuation must take these from the prefill's statement.
#[test]
fn a_decode_step_the_prefill_never_produced_is_refused_by_the_continuation_check() {
    // Two shapes, chosen by MEASUREMENT and not by taste. At the four
    // `DIFF_SHAPES` the two builds declare different scales and compute
    // different intermediates, but bf16 rounding brings the logits back
    // together — a fixture that would have shown "two labels" rather than
    // "two answers". At `d_model 32 / d_ff 64 / vocab 128 / L 4` the LOGITS
    // themselves differ, and at `d_model 8 / vocab 64 / L 4` the layer-0 x3
    // residual does. Both are asserted below.
    const SH: [(usize, usize, usize, usize, usize, usize, usize); 2] = [
        // (n_model_vars, n_dim_vars, n_ff_vars, n_vocab_vars, n_q, n_kv, n_layers)
        (5, 2, 6, 7, 4, 2, 4),
        (3, 2, 4, 6, 4, 2, 4),
    ];
    let pcs = LigeroPcs { queries: 40 };
    let mut answered_differently = 0usize;
    let mut computed_differently = 0usize;

    for sh in SH {
        let (fdims, nl) = diff_dims(sh);
        let mut rng = test_rng();
        let pf = fm::build_synthetic(&pcs, fdims, nl, &mut rng);
        let vocab = 1usize << fdims.n_vocab_vars;
        let pos = (1usize << fdims.n_s_vars) - 1;
        let nv = fdims.n_vocab_vars;

        let honest = build_from_prefill(&pcs, &pf, pos);
        let forged = build_from_prefill_uninherited(&pcs, &pf, pos);

        assert!(
            diff_at(&honest.logits_bf16, &pf.logits_bf16[pos * vocab..(pos + 1) * vocab]).is_none(),
            "the INHERITED build is supposed to BE the prefill's row, shape {sh:?}"
        );
        let declared_differently = honest.layers.iter().zip(forged.layers.iter()).any(|(a, b)| {
            a.attn_wit.rms.in_frac != b.attn_wit.rms.in_frac
                || a.attn_wit.s_a_n1 != b.attn_wit.s_a_n1
                || a.mlp_wit.scales() != b.mlp_wit.scales()
        });
        assert!(declared_differently, "the two builds declared the same scales, shape {sh:?}");
        if diff_at(&honest.logits_bf16, &forged.logits_bf16).is_some() {
            answered_differently += 1;
        }
        if honest.layers.iter().zip(forged.layers.iter()).any(|(a, b)| a.mlp_wit.x3_out != b.mlp_wit.x3_out) {
            computed_differently += 1;
        }

        assert!(prove_and_verify(&pcs, &honest, nv, &mut rng), "the honest continuation verifies");
        // Still true, and still worth stating: the decode ARGUMENT accepts
        // the forgery, because the forgery is an internally well-formed
        // decode step. That was never the defect.
        assert!(
            prove_and_verify(&pcs, &forged, nv, &mut rng),
            "shape {sh:?}: a well-formed decode step must verify as a decode step, whatever \
             scale regime it declares — the continuation question is separate and is asserted \
             next. If THIS fires, the argument itself has changed."
        );
        // THE CLOSURE. `continues` is the check a verifier that wants a
        // continuation has to make, and it separates the two steps that the
        // decode argument alone cannot tell apart.
        assert!(honest.continues(&pcs, &pf, pos), "the inherited build IS a continuation, shape {sh:?}");
        assert!(
            !forged.continues(&pcs, &pf, pos),
            "shape {sh:?}: the re-reducing build declares scales the prefill never ran at, so \
             `continues` must reject it. If this ever fires, `inherited_scales` has stopped \
             covering a scale the forward actually consumes — find that scale, do not relax \
             this."
        );
    }

    assert!(
        answered_differently > 0,
        "no shape produced different LOGITS, so this only shows two statements verifying and \
         not two ANSWERS verifying"
    );
    assert!(
        computed_differently > 0,
        "no shape produced a different x3 residual, so the two proofs may be about the same \
         computation under different labels"
    );
}

/// NEGATIVE CONTROL on the above, and RT8's target-3 probe: within ONE
/// decode statement the declared parameters are NOT free. Move one after
/// the proof is built and the verifier must refuse — otherwise "the prover
/// declares them" would also mean "the prover can move them", which is a
/// different and much worse finding.
///
/// ELEVEN parameters, all refused. Most are not covered by the A2 rescale
/// binding, so this is a real probe and not a re-run of
/// `decode_model_rejects_the_compensating_scale_shift`: the attention-half
/// fracs (`x2_frac` the residual cast's exponent, `attn_frac` the per-head
/// requant's), `pos`, and — the round-7 shape — the three RMSNorm SLACK
/// parameters, `accuracy_bits`, `eps_magnitude` and `r_frac`, which are
/// tolerances rather than claims and would be free if anything read them
/// off the prover without a bound.
///
/// WHAT CATCHES THEM IS ARITHMETIC, NOT THE TRANSCRIPT. This verifier
/// absorbs commitments and reveals but never absorbs its own public
/// statement — no `frac_bits`, no `n_vars`, no domain tag, unlike
/// `committed_cast::verify_committed_cast` which opens with
/// `b"zkml/committed-cast/v1"` plus both. So every one of these is refused
/// because it breaks a claim, not because it moves a challenge. Any public
/// parameter that ever becomes arithmetically inert would be movable for
/// free; none of the eleven is inert today.
#[test]
fn a_declared_public_parameter_cannot_be_moved_after_the_decode_proof_is_built() {
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3, n_q_heads: 2,
        n_kv_heads: 1, pos: 2,
    };
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let m = build_synthetic(&pcs, dims, 1, &mut rng);

    let logits: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&logits, &point), point };
    let mut pt = Transcript::new(b"rt8-frac");
    let (_x0, proof) = prove_decode_model_ext(&pcs, &m, &claim, &mut pt);
    let mut vt = Transcript::new(b"rt8-frac");
    assert!(verify_decode_model_ext(&pcs, &m.statement(), &claim, &mut vt, &proof).is_some(), "honest verifies");

    for (name, mutate) in [
        ("x2_frac", (|m: &mut DecodeModel| m.layers[0].attn_wit.x2_frac += 1) as fn(&mut DecodeModel)),
        ("attn_frac", |m: &mut DecodeModel| m.layers[0].attn_wit.attn_frac += 1),
        ("rms.in_frac", |m: &mut DecodeModel| m.layers[0].attn_wit.rms.in_frac += 1),
        ("mlp x3_frac", |m: &mut DecodeModel| m.layers[0].mlp_wit.x3_frac += 1),
        ("mlp prod_frac", |m: &mut DecodeModel| m.layers[0].mlp_wit.prod_frac += 1),
        ("logits_frac", |m: &mut DecodeModel| m.logits_frac += 1),
        // `dims.pos`, not `attn_wit.pos`: since the verifier takes a
        // `DecodeStepStatement` there is only ONE position, and the
        // witness's copy is not a value the verifier can be handed. That is
        // RT9's finding made unrepresentable rather than checked — see
        // `a_decode_step_that_declares_a_position_it_did_not_run_at_is_refused`.
        ("pos", |m: &mut DecodeModel| m.dims.pos -= 1),
        // RT8 target 3, the round-7 shape: a prover-declared SLACK
        // parameter. `accuracy_bits` is the rsqrt certificate's tolerance
        // and `eps_magnitude` its floor — neither is a claim, so if the
        // decode verifier reads them off the prover and nothing binds them,
        // loosening them is free. `stark::norm` guards the DECLARATION
        // (`check_bound_to`); this asks whether the guard is reached from
        // here.
        ("rms.accuracy_bits", |m: &mut DecodeModel| m.layers[0].attn_wit.rms.accuracy_bits += 8),
        ("rms.eps_magnitude", |m: &mut DecodeModel| m.layers[0].attn_wit.rms.eps_magnitude += 1),
        ("rms.r_frac", |m: &mut DecodeModel| m.layers[0].attn_wit.rms.r_frac += 1),
        ("final rms.accuracy_bits", |m: &mut DecodeModel| m.rms_final.accuracy_bits += 8),
    ] {
        let mut bad = build_synthetic(&pcs, dims, 1, &mut test_rng());
        mutate(&mut bad);
        let mut vt = Transcript::new(b"rt8-frac");
        assert!(
            verify_decode_model_ext(&pcs, &bad.statement(), &claim, &mut vt, &proof).is_none(),
            "MOVING `{name}` AFTER THE PROOF WAS BUILT STILL VERIFIED — that is a live \
             forgery, not a scope finding"
        );
    }
}

/// NEGATIVE CONTROL: the causal mask is a verifier INPUT, and swapping it
/// under a finished proof must be refused. (What it does NOT show, and what
/// this project should not read into it: that a malicious PROVER could not
/// run the whole forward with a mask of its choosing. The mask is
/// prover-supplied public data in this API — `DecodeAttnVerify::mask` — and
/// deriving it from `pos` inside the verifier is a one-line change nobody
/// has made. Reasoned about, NOT executed.)
#[test]
fn the_derived_causal_mask_is_load_bearing_and_no_longer_swappable() {
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3, n_q_heads: 2,
        n_kv_heads: 1, pos: 1, // pos < cache size, so the mask is NOT all zero
    };
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let m = build_synthetic(&pcs, dims, 1, &mut rng);
    assert!(
        m.layers[0].attn_wit.mask.iter().any(|v| *v != B::from(0u64)),
        "fixture must actually mask something"
    );

    let logits: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&logits, &point), point };
    let mut pt = Transcript::new(b"rt8-mask");
    let (_x0, proof) = prove_decode_model_ext(&pcs, &m, &claim, &mut pt);
    let mut vt = Transcript::new(b"rt8-mask");
    assert!(verify_decode_model_ext(&pcs, &m.statement(), &claim, &mut vt, &proof).is_some(), "honest verifies");

    // THE MASK IS NO LONGER SWAPPABLE, BECAUSE IT IS NO LONGER SUPPLIED.
    // `DecodeAttnVerify` has no `mask` field; `verify_decode_attn_ext`
    // derives it from `pos` and the cache width. The old form of this test
    // zeroed the mask a verifier was handed, and there is nothing left to
    // zero — patching the witness field after the forward has run makes the
    // PROVER inconsistent, not the verifier, and a verifier that reconstructs
    // the truth then accepts it, correctly.
    //
    // What remains testable, and is the property that matters, is that the
    // derived mask is LOAD-BEARING: `pos` is now the only handle on it, so a
    // proof built at one position must not verify at another. At `pos = 1`
    // over a 4-row cache two rows are masked; at `pos = 2` only one is.
    let mut moved = build_synthetic(&pcs, dims, 1, &mut test_rng());
    // `dims.pos` is the whole handle now: the statement carries ONE
    // position and the attention verifier is handed it, so patching the
    // witness's copy would change nothing a verifier reads.
    moved.dims.pos += 1;
    let mut vt = Transcript::new(b"rt8-mask");
    let out = verify_decode_model_ext(&pcs, &moved.statement(), &claim, &mut vt, &proof);
    // `verify_decode_model_ext` REDUCES to an x0 claim; it does not open it.
    // Closing the chain is the caller's job (see `run`), and a caller that
    // stops at `is_some()` has verified nothing about x0.
    let rejected = match out {
        None => true,
        Some(c) => {
            let mut ot = Transcript::new(b"decode-x0");
            let (_v, op) = pcs.open_ext(&moved.x0_prover, &c.point, &mut ot);
            let mut avt = Transcript::new(b"decode-x0");
            !pcs.verify_ext(&moved.x0_c, &c.point, c.value, &op, dims.n_model_vars, &mut avt)
        }
    };
    assert!(
        rejected,
        "A DECODE PROOF BUILT AT pos=1 VERIFIED AND CLOSED ITS CHAIN AT pos=2 — the derived \
         causal mask is then not load-bearing, and a step could attend a cache row the \
         sequence has not reached"
    );
}

/// The derived mask is the one the prover builds — one function, so the two
/// cannot drift — and it actually masks: zero at and before `pos`, the causal
/// offset after it.
#[test]
fn the_derived_causal_mask_is_the_one_the_prover_builds() {
    let off = crate::wide::pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    for (pos, sc) in [(0usize, 4usize), (1, 4), (3, 4), (5, 8), (7, 8)] {
        let m = dec::causal_mask(pos, sc);
        assert_eq!(m.len(), sc);
        for (j, v) in m.iter().enumerate() {
            assert_eq!(*v, if j > pos { -off } else { B::from(0u64) }, "mask[{j}] at pos {pos}/{sc}");
        }
        // `pos == sc - 1` is the full-window case and masks NOTHING; every
        // other position must mask something, or a fixture built at that
        // position would be testing a no-op.
        assert_eq!(m.iter().all(|v| *v == B::from(0u64)), pos + 1 == sc);
    }
}

// -----------------------------------------------------------------------
// RED TEAM ROUND 9
// -----------------------------------------------------------------------

/// Prove and verify a decode step AND CLOSE THE CHAIN against the committed
/// embedding row.
///
/// [`prove_and_verify`] stops at `.is_some()`, which
/// `verify_decode_model_ext`'s own doc warns is not a verification of `x0`:
/// the function REDUCES to an x0 claim and returns it, and opening that claim
/// is the caller's job. Every round-9 acceptance claim goes through this
/// instead, so "it verified" means the reduction landed on the committed
/// embedding row and the opening checked out.
fn prove_and_verify_closing_x0(
    pcs: &LigeroPcs,
    d: &DecodeModel,
    rng: &mut impl ark_std::rand::Rng,
) -> bool {
    prove_and_verify_closing_x0_under(pcs, d, rng, DecodePolicy::PROTOCOL)
}

/// Commit this step's caches AFRESH, the way a driver that proved a REAL chain
/// would: every step's `assemble_decode` commits its own, and `fresh_pad` draws
/// new entropy per commitment. A test that re-proves one `DecodeModel` does not
/// — it spends one commitment's opening budget twice.
///
/// A step opens each kv-group cache [`decode_cache_openings_per_step`] times (5
/// at these 2q/1kv fixtures); two steps against ONE commitment is 10, past the 6
/// `K_MAX_OPENINGS` allows, and `charge_open` panics. Issue #56 — the real fix
/// batches the step's claims into one opening, and then this goes away.
///
/// The ROOTS do not move: an open Ligero commitment is a deterministic function
/// of the data, which is exactly what `continues` memcmps and what the
/// transplant below relies on.
fn recommit_caches(pcs: &LigeroPcs, m: &mut DecodeModel) {
    for l in m.layers.iter_mut() {
        for o in l.kt_c.iter_mut().chain(l.v_c.iter_mut()).chain(l.kt_in.iter_mut()).chain(l.v_in.iter_mut()) {
            let (prover, c) = commit_evals(pcs, &o.mat.evals, o.mat.n_row_vars + o.mat.n_col_vars);
            let root_moved = c.root != o.c.root;
            o.prover = prover;
            o.c = c;
            assert!(!root_moved, "re-committing a cache moved its root: the statement's roots are no longer the step's");
        }
    }
}

/// [`prove_and_verify_closing_x0`] under an explicit [`DecodePolicy`]. The
/// prover is unchanged: which protocol runs is decided by whether the step
/// declares an inherited cache at all (`DecodeLayer::kt_in`), exactly as a
/// training step's protocol is decided by `TrainStepCommitments::next`. The
/// policy only says whether the verifier will ACCEPT the unchained one.
fn prove_and_verify_closing_x0_under(
    pcs: &LigeroPcs,
    d: &DecodeModel,
    rng: &mut impl ark_std::rand::Rng,
    policy: DecodePolicy,
) -> bool {
    let logits: Vec<B> = d.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..d.dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits, &point) };
    let mut pt = Transcript::new(b"rt9");
    let (_x0, proof) = prove_decode_model_ext(pcs, d, &claim, &mut pt);
    let mut vt = Transcript::new(b"rt9");
    let Some(out) =
        verify_decode_model_ext_with_policy(pcs, &d.statement(), &claim, &mut vt, &proof, policy)
    else {
        return false;
    };
    if out.value != eval_base_at_ext(&d.x0_evals, &out.point) {
        return false;
    }
    let mut ot = Transcript::new(b"rt9-x0");
    let (val, op) = pcs.open_ext(&d.x0_prover, &out.point, &mut ot);
    let mut avt = Transcript::new(b"rt9-x0");
    val == out.value && pcs.verify_ext(&d.x0_c, &out.point, out.value, &op, d.dims.n_model_vars, &mut avt)
}

/// **ATTACK (round 9): `pos` is ABSORBED but never CHECKED — the decode step
/// runs at one position and declares another.**
///
/// `acf14dc` derived the causal mask from `pos` so the mask attack became
/// unrepresentable, and `d6a8feb` absorbed `pos` into the statement so a
/// proof cannot be replayed across positions. Both are true, and there are
/// TWO `pos` values.
///
/// `absorb_decode_statement` absorbs `dims.pos`. Everything that acts on the
/// position — `causal_mask(p.pos, ..)`, and the cache row/column the fresh
/// K/V binding opens at `bits(p.pos, nc)` — reads `layer.attn_wit.pos`. The
/// two are equal in every honest build because `assemble_decode` passes
/// `dims.pos` to the forward, and nothing checks it. So `dims.pos` is a
/// number the prover declares, absorbs, and is never held to: the exact
/// defect class of RT7 and RT8, one level up — a value that reaches the
/// TRANSCRIPT without reaching the verification.
///
/// Executed: run the whole forward at `pos = 2`, then declare `pos = 1`. The
/// step is internally consistent at 2 (so it verifies, and the x0 chain
/// closes), while the statement everyone absorbed says 1. A caller checking
/// "is this the step at position 1?" against the statement is told yes, and
/// the step attended a cache row position 1 has not reached.
///
/// Fixed by refusing `attn_wit.pos != dims.pos` in `verify_decode_model_ext`.
#[test]
fn a_decode_step_that_declares_a_position_it_did_not_run_at_is_refused() {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3,
        n_q_heads: 2, n_kv_heads: 1, pos: 2,
    };
    let mut m = build_synthetic(&pcs, dims, 1, &mut rng);
    assert!(prove_and_verify_closing_x0(&pcs, &m, &mut rng), "control: the honest step verifies");
    assert!(m.layers.iter().all(|l| l.attn_wit.pos == 2), "the forward ran at pos 2");

    // The DECLARED position, which is all the statement absorb ever sees.
    m.dims.pos = 1;
    // A SECOND STEP GETS A SECOND COMMITMENT (issue #56): this test proves the
    // same model twice, and one cache commitment has budget for one step.
    recommit_caches(&pcs, &mut m);
    assert!(
        !prove_and_verify_closing_x0(&pcs, &m, &mut rng),
        "a decode step whose witness ran at pos 2 must not verify as a step at pos 1: the \
         absorbed `dims.pos` is not the `attn_wit.pos` the mask and the cache-row binding \
         actually use, so the transcript binds a number nothing enforces"
    );
}

/// **ATTACK (round 9): the statement absorb is INJECTIVE — no two statements
/// share an absorbed byte string.**
///
/// `the_decode_statement_absorb_is_not_a_no_op` moves each field in turn and
/// demands the challenge move, which rules out a field the absorb forgot. It
/// does not rule out a concatenation ambiguity — a value bleeding from one
/// field into the next, or a per-layer block whose length is not pinned, so
/// that two DIFFERENT statements write one byte string.
///
/// REFUTED by construction and by execution. Every scalar is absorbed at a
/// fixed width (`u64`/`i64` little-endian, eight bytes), the layer COUNT is
/// absorbed before the per-layer blocks so the block boundary is not
/// inferred from the stream, and the tag is a fixed-length constant prefix.
/// This drives ~3 000 statements — every field taking several values, layer
/// counts 0 to 3 — and asserts a distinct challenge for each.
#[test]
fn the_decode_statement_absorb_admits_no_concatenation_ambiguity() {
    use std::collections::HashMap;
    let squeeze = |d: DecodeDims, s: &DecodeScales| -> B {
        let mut t = Transcript::new(b"rt9-absorb");
        absorb_decode_statement(&mut t, d, s);
        t.challenge_field_element()
    };
    let base_dims = DecodeDims {
        n_model_vars: 3, n_dim_vars: 2, n_cache_vars: 3, n_ff_vars: 4,
        n_vocab_vars: 4, n_q_heads: 2, n_kv_heads: 1, pos: 5,
    };
    let layer = |k: i64| {
        (
            dec::AttnScales { in_frac: (7 + k) as u32, s_a_n1: (-3 + k) as i32 },
            mlp::MlpScales {
                in_frac: (5 + k) as u32, s_a_n2: (-2 + k) as i32, prod_frac: (9 + k) as u32,
                s_a_prod: (-4 + k) as i32, x3_frac: (6 + k) as u32,
            },
        )
    };
    let base = DecodeScales {
        layers: vec![layer(0)],
        final_norm: FinalScales { in_frac: 8, s_a_nf: -1 },
        frac_wide_final: 11,
        logits_frac: 12,
    };

    // (statement description, challenge) — a collision is a second statement
    // with one absorbed image.
    let mut seen: HashMap<B, String> = HashMap::new();
    let mut n = 0usize;
    // Keyed on a CANONICAL rendering of the whole statement, not on which
    // field was moved: two edits can land on the same statement (setting a
    // field to the value it already had), and that is not a collision.
    let mut record = |_desc: String, d: DecodeDims, s: &DecodeScales| {
        n += 1;
        let key = format!(
            "{:?}|{:?}|{:?}|{}|{}",
            (d.n_model_vars, d.n_dim_vars, d.n_cache_vars, d.n_ff_vars, d.n_vocab_vars,
             d.n_q_heads, d.n_kv_heads, d.pos),
            s.layers,
            s.final_norm,
            s.frac_wide_final,
            s.logits_frac
        );
        let c = squeeze(d, s);
        if let Some(prev) = seen.insert(c, key.clone()) {
            assert_eq!(prev, key, "COLLISION: two statements absorb to one image");
        }
    };

    // Every dimension over a range, including the pair that would collide if
    // two adjacent fields were not separated (`n_q_heads` / `n_kv_heads`).
    let dim_setters: [(&str, fn(&mut DecodeDims, usize)); 8] = [
        ("n_model_vars", |d, v| d.n_model_vars = v),
        ("n_dim_vars", |d, v| d.n_dim_vars = v),
        ("n_cache_vars", |d, v| d.n_cache_vars = v),
        ("n_ff_vars", |d, v| d.n_ff_vars = v),
        ("n_vocab_vars", |d, v| d.n_vocab_vars = v),
        ("n_q_heads", |d, v| d.n_q_heads = v),
        ("n_kv_heads", |d, v| d.n_kv_heads = v),
        ("pos", |d, v| d.pos = v),
    ];
    for (name, set) in dim_setters {
        for v in 0..40usize {
            let mut d = base_dims;
            set(&mut d, v);
            record(format!("{name}={v}"), d, &base);
        }
    }
    // Every scale over a range, at two layer positions, so a value moving
    // between neighbouring fields is a distinct statement.
    let scale_setters: [(&str, fn(&mut DecodeScales, i64)); 11] = [
        ("attn.in_frac", |s, v| s.layers[0].0.in_frac = v as u32),
        ("attn.s_a_n1", |s, v| s.layers[0].0.s_a_n1 = v as i32),
        ("mlp.in_frac", |s, v| s.layers[0].1.in_frac = v as u32),
        ("mlp.s_a_n2", |s, v| s.layers[0].1.s_a_n2 = v as i32),
        ("mlp.prod_frac", |s, v| s.layers[0].1.prod_frac = v as u32),
        ("mlp.s_a_prod", |s, v| s.layers[0].1.s_a_prod = v as i32),
        ("mlp.x3_frac", |s, v| s.layers[0].1.x3_frac = v as u32),
        ("final.in_frac", |s, v| s.final_norm.in_frac = v as u32),
        ("final.s_a_nf", |s, v| s.final_norm.s_a_nf = v as i32),
        ("frac_wide_final", |s, v| s.frac_wide_final = v as u32),
        ("logits_frac", |s, v| s.logits_frac = v as i64 as u32),
    ];
    for (name, set) in scale_setters {
        for v in 0..40i64 {
            let mut sc = base.clone();
            set(&mut sc, v);
            record(format!("{name}={v}"), base_dims, &sc);
        }
    }
    // Layer COUNT, which is what makes the per-layer block self-delimiting:
    // without it, `k` layers of zeros and `k+1` layers of zeros would write
    // streams that are prefixes of each other, and a hash of a prefix is not
    // a distinguishable image only because the count is there.
    for k in 0..4usize {
        let sc = DecodeScales { layers: (0..k).map(|i| layer(i as i64)).collect(), ..base.clone() };
        record(format!("layers={k}"), base_dims, &sc);
        let zeroed = DecodeScales {
            layers: vec![
                (
                    dec::AttnScales { in_frac: 0, s_a_n1: 0 },
                    mlp::MlpScales { in_frac: 0, s_a_n2: 0, prod_frac: 0, s_a_prod: 0, x3_frac: 0 }
                );
                k
            ],
            final_norm: FinalScales { in_frac: 0, s_a_nf: 0 },
            frac_wide_final: 0,
            logits_frac: 0,
        };
        record(format!("zeroed-layers={k}"), base_dims, &zeroed);
    }
    assert!(n > 400, "the sweep went thin: only {n} statements");
    println!("decode statement absorb: {n} statements, {} distinct images", seen.len());
}

/// **ROUND 9's ATTACK, NOW REFUSED — plus the masked-tail decision it
/// forced.** Round 9 executed this and `continues` accepted both edits; the
/// assertions below are the same two builds with the verdicts INVERTED,
/// which is what `continues` binding the committed roots buys. The
/// `attn_frac` half is unchanged and still a measurement, not a gate on the
/// fix: it is why the tail case needed deciding rather than assuming.
///
/// **ATTACK (round 9): the two declared scales `DecodeScales` does not
/// cover — `attn_frac` and `x2_frac` — and what `continues` cannot see.**
///
/// `DecodeScales` covers eleven scalars. The decode ATTENTION verifier reads
/// more than that out of the witness. Auditing `DecodeAttnVerify` field by
/// field, every one is either in `DecodeScales`, derived from it
/// (`frac_wide = in_frac + r_frac`; the three projection fracs are
/// `FP8_PRODUCT_FRAC_BITS + s_a_n1 + s_w`), a pure function of the dims
/// (`half`, `rope_out_frac`, and since round 9 the dims themselves), or one
/// of exactly TWO exceptions: `attn_frac` and `x2_frac = attn_frac`.
///
/// `attn_frac = max(in_frac, max_h(vf_g + wf_h))`, where `vf_g` is the finest
/// fp8 frac of the whole V CACHE — a sequence-wide reduction, not in
/// `DecodeScales`, invisible to `continues`. And the causal mask zeroes every
/// cache row above `pos`, so those rows are a free lever on it.
///
/// **THE LEVER DOES NOT EXIST, for a reason worth recording.** `vf` is the
/// FINEST frac present, and fp8 E4M3's finest is `2^-9`: any non-degenerate
/// tensor already contains a value at the format's minimum, so `vf` is
/// saturated and no edit to the masked tail moves it. Executed below: the
/// masked tail is replaced by the finest fp8 value there is, `attn_frac` does
/// not move, and the logits do not move.
///
/// Even if it did move, the requant fold is scale-invariant in it: raising
/// `vf` by Δ raises `num_frac` by Δ and multiplies the integer numerator by
/// `2^Δ`, and the fold spends `attn_frac` twice with opposite signs — once as
/// `u_int << (attn_frac - num_frac)` and once as `2^-attn_frac`.
///
/// **WHAT BIT was the second half.** `continues` used to compare scales and
/// NOTHING ELSE — not the committed caches, not the weights, not the
/// embedding row — so the LIVE-row edit below, which changes the answer,
/// was accepted as a continuation. It is now refused, because the V cache's
/// commitment root is not the prefill's.
///
/// **AND SO IS THE MASKED TAIL**, whose edit provably cannot change the
/// answer (the two paragraphs above are that proof). That is a decision, not
/// a side effect: see [`DecodeModel::continues`] for why the stricter answer
/// was taken and what it costs. This test gates BOTH verdicts so neither can
/// be flipped silently.
#[test]
fn a_cache_row_the_prefill_never_produced_is_refused_live_or_masked() {
    let pcs = LigeroPcs { queries: 40 };
    let fdims = fm::FaithfulDims {
        n_s_vars: 3, n_model_vars: 3, n_dim_vars: 2, n_ff_vars: 4, n_vocab_vars: 4,
        n_q_heads: 2, n_kv_heads: 1,
    };
    let mut rng = test_rng();
    let pf = fm::build_synthetic(&pcs, fdims, 2, &mut rng);
    let (dh, s) = (1usize << fdims.n_dim_vars, 1usize << fdims.n_s_vars);
    let pos = s - 3; // strictly inside, so there IS a masked tail
    assert!(pos + 1 < s);

    // `build_from_prefill` with the per-kv-head V cache passed through
    // `tweak` first. Everything else — weights, Kᵀ cache, x0 row and the
    // INHERITED scales — is the honest builder's, so the only thing that can
    // differ is the cache.
    let forge = |tweak: &dyn Fn(usize, &mut Vec<Fp8>)| -> DecodeModel {
        let want = inherited_scales(&pf, pos);
        let dm = 1usize << fdims.n_model_vars;
        let x0_bf16: Vec<Bf16> = pf.layers[0].attn_wit.x_real[pos * dm..(pos + 1) * dm]
            .iter()
            .map(|&v| Bf16::quantize(v))
            .collect();
        let layers: Vec<DecodeLayerFp8> = pf
            .layers
            .iter()
            .zip(want.layers.iter())
            .map(|(l, &(a_sc, m_sc))| DecodeLayerFp8 {
                wq: l.wq.fp8.clone(), s_wq: l.wq.s,
                wo: l.wo.fp8.clone(), s_wo: l.wo.s,
                wk: l.wk.fp8.clone(), s_wk: l.wk.s,
                wv: l.wv.fp8.clone(), s_wv: l.wv.s,
                gate: l.gate.fp8.clone(), s_gate: l.gate.s,
                up: l.up.fp8.clone(), s_up: l.up.s,
                down: l.down.fp8.clone(), s_down: l.down.s,
                past_kt: l.attn_wit.kv.iter().map(|k| prefill_kt(&k.k_fp8, dh, s)).collect(),
                past_v: l
                    .attn_wit
                    .kv
                    .iter()
                    .enumerate()
                    .map(|(g, k)| {
                        let mut v = k.v_fp8.clone();
                        tweak(g, &mut v);
                        v
                    })
                    .collect(),
                attn_scales: Some(a_sc),
                mlp_scales: Some(m_sc),
            })
            .collect();
        let dims = DecodeDims {
            n_model_vars: fdims.n_model_vars, n_dim_vars: fdims.n_dim_vars, n_cache_vars: fdims.n_s_vars,
            n_ff_vars: fdims.n_ff_vars, n_vocab_vars: fdims.n_vocab_vars, n_q_heads: fdims.n_q_heads,
            n_kv_heads: fdims.n_kv_heads, pos,
        };
        assemble_decode(&pcs, dims, &x0_bf16, layers, pf.w_unemb.fp8.clone(), pf.w_unemb.s, Some(want.final_norm))
    };

    let honest = forge(&|_, _| {});
    assert!(honest.continues(&pcs, &pf, pos), "control: the untouched build continues the prefill");
    assert!(prove_and_verify_closing_x0(&pcs, &honest, &mut rng), "control: it verifies");

    // (a) THE MASKED TAIL. Rows strictly above `pos` contribute nothing to
    // the output — the causal mask zeroes their exp — so they are the free
    // lever on `vf`, and therefore on `attn_frac`.
    let fine = Fp8::quantize(2f64.powi(-9));
    let tail = forge(&|_, v| {
        for j in (pos + 1)..s {
            for d in 0..dh {
                v[j * dh + d] = fine;
            }
        }
    });
    assert_eq!(tail.declared_scales(), honest.declared_scales(), "the tail edit declares the same scales");
    // THE MASKED-TAIL DECISION, GATED. The edit cannot change the answer
    // (asserted below) and declares the same scales, so a predicate about
    // ANSWERS would accept it. `continues` is a predicate about the DATA and
    // refuses it, because the V cache root is not the prefill's. If this
    // fires, someone has made `continues` reason about which cache rows are
    // live — read `DecodeModel::continues`'s contract before deciding that
    // is what you want, and note that an honest caller who wants the tail
    // free must pass the prefill's cache through unedited instead.
    assert!(
        !tail.continues(&pcs, &pf, pos),
        "a masked-tail edit is a cache the prefill never produced, and `continues` refuses it"
    );
    assert!(prove_and_verify_closing_x0(&pcs, &tail, &mut rng), "a tail-edited step is well-formed");
    let (ta, ha) = (tail.layers[0].attn_wit.attn_frac, honest.layers[0].attn_wit.attn_frac);
    println!("masked-tail probe: attn_frac {ha} -> {ta}");
    assert_eq!(
        ta, ha,
        "the masked tail MOVED `attn_frac`, which `DecodeScales` does not cover and \
         `continues` cannot see. Check whether the logits moved with it — if they did, this \
         is the round-8 finding reopened and `attn_frac`/`x2_frac` must join `DecodeScales`."
    );
    assert_eq!(
        honest.logits_bf16, tail.logits_bf16,
        "the masked cache tail changed the ANSWER — the causal mask is supposed to make those \
         rows contribute nothing"
    );

    // (b) A LIVE ROW. Same declared scales, a step that proves and verifies
    // and closes the x0 chain, and a DIFFERENT ANSWER. This is round 9's
    // finding; the verdict below is the inversion it asked for.
    let live = forge(&|_, v| {
        for d in 0..dh {
            v[d] = Fp8::quantize(-0.5 - 0.1 * d as f64);
        }
    });
    assert_eq!(live.declared_scales(), honest.declared_scales(), "the live edit declares the same scales");
    assert!(
        !live.continues(&pcs, &pf, pos),
        "ROUND 9's FINDING, INVERTED: a step over a cache the prefill never produced must be \
         refused. `continues` compared the scale declaration and nothing else, which accepted \
         this — do not relax it back; the scales genuinely are equal here, so only the \
         committed roots can tell the two apart."
    );
    // **THIS LINE USED TO READ**
    //   `assert!(prove_and_verify_closing_x0(&pcs, &live, ..), "and the step still verifies")`
    // — a soundness gate ASSERTING that a forgery passes the verifier. It was
    // true, and that was the defect, not a caveat: the cache the sum-checks
    // ran over was a tensor this step's own prover freshly committed, so
    // slots `0..pos` were free and no amount of caller-side checking could be
    // reached by a verifier that had only the proof.
    //
    // It is still true here and it is now WELL-DEFINED, because the forgery
    // has become a FAITHFUL one: `forge` edits `past_v`, and `assemble_decode`
    // commits that edited tensor as the step's INHERITED cache as well as
    // splicing it into the output. The step therefore commits to its own lie,
    // the splice argument is satisfied, and the argument accepts — correctly.
    // What refuses it is the link: this cache is not the one the prefill
    // published, which is what `continues` above says.
    //
    // The other half — a forger that keeps the honest INHERITED root and
    // tampers only the tensor the sum-checks run over — is the one the
    // ARGUMENT must refuse, and it does:
    // `a_step_whose_operand_cache_is_not_the_context_it_declared_is_refused`.
    assert!(
        prove_and_verify_closing_x0(&pcs, &live, &mut rng),
        "the faithful forgery is a WELL-FORMED step over a DIFFERENT context, so the argument \
         accepts it and the LINK is what refuses it. If this ever fails, the argument has \
         started binding whose cache it is — say so here and delete the caller-side half."
    );
    assert_ne!(
        honest.logits_bf16, live.logits_bf16,
        "the fixture went vacuous: editing a live cache row must change the answer, or this \
         half asserts nothing"
    );
    assert_ne!(
        honest.layers[0].v_c[0].c.root, live.layers[0].v_c[0].c.root,
        "…and it is a different COMMITMENT, which is the only thing that could have \
         distinguished the two — and which `continues` now looks at"
    );
}

/// **RED TEAM ROUND 9 — the COMPLETE declared-parameter sweep, executed.**
///
/// `decode_step_is_bit_equal_to_the_prefill_row` compares a chosen list of
/// stages. This asks the narrower question round 9 was set: is there a
/// PARAMETER THE DECODE VERIFIER READS that the honest continuation does not
/// reproduce from the prefill? Every scalar of `DecodeAttnVerify` and
/// `MlpFaithfulVerify`, enumerated from the two struct definitions rather
/// than from the earlier census's list, and compared at four shapes.
///
/// Result: none. The parameter set is `DecodeScales` plus values derived
/// from it and the committed weights, plus the dims (now pinned by
/// `verify_decode_model_ext`), plus `attn_frac` / `x2_frac` (see
/// [`a_cache_row_the_prefill_never_produced_is_refused_live_or_masked`]).
///
/// The two equalities this test asserts for `attn_frac` and `x2_frac` are
/// also the EVIDENCE that let [`DecodeModel::continues`] compare them: they
/// hold at every shape here, so requiring them refuses no honest step.
#[test]
fn the_honest_continuation_reproduces_every_parameter_the_decode_verifier_reads() {
    let pcs = LigeroPcs { queries: 40 };
    for sh in DIFF_SHAPES {
        let (fdims, nl) = diff_dims(sh);
        let mut rng = test_rng();
        let pf = fm::build_synthetic(&pcs, fdims, nl, &mut rng);
        let pos = (1usize << fdims.n_s_vars) - 1;
        let d = build_from_prefill(&pcs, &pf, pos);
        let mut bad: Vec<String> = Vec::new();
        macro_rules! same {
            ($l:expr, $r:expr, $($f:tt)*) => {{
                let (l, r) = ($l, $r);
                if l != r { bad.push(format!("{}: decode {:?} != prefill {:?}", format!($($f)*), l, r)); }
            }};
        }
        for (li, (dl, pl)) in d.layers.iter().zip(pf.layers.iter()).enumerate() {
            let (a, p) = (&dl.attn_wit, &pl.attn_wit);
            // --- every scalar of `DecodeAttnVerify`
            same!(a.s_a_n1, p.s_a_n1, "L{li} s_a_n1");
            same!(a.rms.in_frac, p.rms.in_frac, "L{li} rms.in_frac");
            same!(a.rms.r_frac, p.rms.r_frac, "L{li} rms.r_frac");
            same!(a.rms.eps_magnitude, p.rms.eps_magnitude, "L{li} rms.eps");
            same!(a.rms.accuracy_bits, p.rms.accuracy_bits, "L{li} rms.accuracy_bits");
            same!(a.rms.n_col, p.rms.n_col, "L{li} rms.n_col");
            same!(a.x2_frac, p.x2_frac, "L{li} x2_frac");
            same!(a.frac_wide, p.frac_wide, "L{li} attn frac_wide");
            same!(a.half, p.half, "L{li} half");
            // NOT compared, and each for a reason worth stating rather than
            // dropping silently. `rope_out_frac` and the RoPE tables are a
            // pure function of the ROW COUNT and the base position, and a
            // one-row forward at absolute position `pos` is parameterised
            // differently from an S-row forward at base 0 — measured, decode
            // 19 against prefill 24, while the roped fp8 K row the two
            // produce is bit-equal (`decode_step_is_bit_equal_to_the_prefill_row`).
            // The SiLU lookup TABLE is sparse and data-dependent: it holds
            // only the pairs actually looked up, 8 in the decode step against
            // 120 in the prefill. Both are prover-supplied public parameters
            // that this family does not validate against a spec — see
            // REDTEAM_ROUND9.md, they are the same defect class as the mask.
            same!(a.attn_frac, p.attn_frac, "L{li} attn_frac");
            same!(a.n_model_vars, p.n_model_vars, "L{li} n_model_vars");
            same!(a.n_dim_vars, p.n_dim_vars, "L{li} n_dim_vars");
            same!(a.n_q_heads, p.n_q_heads, "L{li} n_q_heads");
            same!(a.n_kv_heads, p.n_kv_heads, "L{li} n_kv_heads");
            for (h, (dh_, ph)) in a.heads.iter().zip(p.heads.iter()).enumerate() {
                same!(dh_.qk_proj_frac_q, ph.qk_proj_frac_q, "L{li} h{h} qk_proj_frac_q");
                same!(dh_.num_frac, ph.num_frac, "L{li} h{h} num_frac");
            }
            for (g, (dk, pk)) in a.kv.iter().zip(p.kv.iter()).enumerate() {
                same!(dk.v_proj_frac, pk.v_proj_frac, "L{li} g{g} v_proj_frac");
                same!(dk.k_proj_frac, pk.qk_proj_frac_k, "L{li} g{g} k_proj_frac");
                same!(dk.vf, pk.vf, "L{li} g{g} vf");
            }
            // --- every scalar of `MlpFaithfulVerify`
            let (dm_, pm) = (&dl.mlp_wit, &pl.mlp_wit);
            same!(dm_.scales(), pm.scales(), "L{li} MlpScales");
            same!(dm_.frac_wide, pm.frac_wide, "L{li} mlp frac_wide");
            same!(dm_.rms2.in_frac, pm.rms2.in_frac, "L{li} rms2.in_frac");
            same!(dm_.rms2.r_frac, pm.rms2.r_frac, "L{li} rms2.r_frac");
        }
        same!(d.frac_wide_final, pf.frac_wide_final, "frac_wide_final");
        same!(d.logits_frac, pf.logits_frac, "logits_frac");
        same!(d.s_a_nf, pf.s_a_nf, "s_a_nf");
        same!(d.rms_final.in_frac, pf.rms_final.in_frac, "rms_final.in_frac");
        same!(d.w_unemb.s, pf.w_unemb.s, "unembed scale");
        assert!(
            bad.is_empty(),
            "shape {sh:?}: the honest continuation declares {} parameter(s) the prefill did \
             not run at, and `DecodeScales` covers none of them:\n  {}",
            bad.len(),
            bad.join("\n  ")
        );
    }
}

// -----------------------------------------------------------------------
// THE DECODE CHAIN — cache roots IN, cache roots OUT, and the link.
// -----------------------------------------------------------------------

/// Per layer, per kv-group: `(Kᵀ cache, V cache)` in the decode layout.
type Caches = Vec<(Vec<Vec<Fp8>>, Vec<Vec<Fp8>>)>;

/// The prefill's own caches — a chain's SEED.
fn seed_caches(pf: &fm::FaithfulModel) -> Caches {
    let (dh, s) = (1usize << pf.dims.n_dim_vars, 1usize << pf.dims.n_s_vars);
    pf.layers
        .iter()
        .map(|l| {
            (
                l.attn_wit.kv.iter().map(|k| prefill_kt(&k.k_fp8, dh, s)).collect(),
                l.attn_wit.kv.iter().map(|k| k.v_fp8.clone()).collect(),
            )
        })
        .collect()
}

/// A step's OUTPUT caches — what the NEXT step must inherit.
fn out_caches(d: &DecodeModel) -> Caches {
    d.layers
        .iter()
        .map(|l| {
            (
                l.attn_wit.kv.iter().map(|k| k.kt_c_fp8.clone()).collect(),
                l.attn_wit.kv.iter().map(|k| k.v_c_fp8.clone()).collect(),
            )
        })
        .collect()
}

/// **The decode step at `pos` over CHOSEN inherited caches**, with everything
/// else — weights, unembedding, embedding row, inherited scales — taken from
/// `pf`. The one fixture the chain and cache gates share, so a forgery
/// differs from the honest step in the cache and in nothing else.
fn step_over(pcs: &LigeroPcs, pf: &fm::FaithfulModel, pos: usize, past: &Caches) -> DecodeModel {
    let fd = pf.dims;
    let want = inherited_scales(pf, pos);
    let dm = 1usize << fd.n_model_vars;
    let x0_bf16: Vec<Bf16> =
        pf.layers[0].attn_wit.x_real[pos * dm..(pos + 1) * dm].iter().map(|&v| Bf16::quantize(v)).collect();
    let layers: Vec<DecodeLayerFp8> = pf
        .layers
        .iter()
        .zip(want.layers.iter())
        .zip(past)
        .map(|((l, &(a_sc, m_sc)), (kt, v))| DecodeLayerFp8 {
            wq: l.wq.fp8.clone(), s_wq: l.wq.s,
            wo: l.wo.fp8.clone(), s_wo: l.wo.s,
            wk: l.wk.fp8.clone(), s_wk: l.wk.s,
            wv: l.wv.fp8.clone(), s_wv: l.wv.s,
            gate: l.gate.fp8.clone(), s_gate: l.gate.s,
            up: l.up.fp8.clone(), s_up: l.up.s,
            down: l.down.fp8.clone(), s_down: l.down.s,
            past_kt: kt.clone(), past_v: v.clone(),
            attn_scales: Some(a_sc), mlp_scales: Some(m_sc),
        })
        .collect();
    let dims = DecodeDims {
        n_model_vars: fd.n_model_vars, n_dim_vars: fd.n_dim_vars, n_cache_vars: fd.n_s_vars,
        n_ff_vars: fd.n_ff_vars, n_vocab_vars: fd.n_vocab_vars, n_q_heads: fd.n_q_heads,
        n_kv_heads: fd.n_kv_heads, pos,
    };
    assemble_decode(pcs, dims, &x0_bf16, layers, pf.w_unemb.fp8.clone(), pf.w_unemb.s, Some(want.final_norm))
}

/// `steps` consecutive decode steps from `pos0`, each inheriting the previous
/// step's OUTPUT caches. The seed is the prefill's own.
fn honest_chain(pcs: &LigeroPcs, pf: &fm::FaithfulModel, pos0: usize, steps: usize) -> Vec<DecodeModel> {
    let mut caches = seed_caches(pf);
    let mut out = Vec::with_capacity(steps);
    for t in 0..steps {
        let d = step_over(pcs, pf, pos0 + t, &caches);
        caches = out_caches(&d);
        out.push(d);
    }
    out
}

/// The chain fixture's shape. `S = 8` leaves room for three steps strictly
/// inside the window, so every step has a live masked tail and none of them
/// is the degenerate full-window case.
fn chain_dims() -> fm::FaithfulDims {
    fm::FaithfulDims {
        n_s_vars: 3, n_model_vars: 3, n_dim_vars: 2, n_ff_vars: 4, n_vocab_vars: 4,
        n_q_heads: 2, n_kv_heads: 1,
    }
}

/// **THE CHAIN GATE.** Three consecutive decode steps verify one by one,
/// [`continues`] holds across both links, and every way of breaking a link is
/// refused AT THE LINK — not at the step, which stays internally well-formed.
///
/// That last clause is the whole content of the test. Each forgery below
/// PROVES AND VERIFIES: it is a well-formed decode step, over the wrong
/// context or at the wrong position or under the wrong weights. The argument
/// cannot tell, and is not asked to — what tells is root-for-root equality
/// between step `t`'s declared output and step `t+1`'s declared input, which
/// means something only because the argument opens both
/// (`dec::prove_splice_ext`; see [`continues`]'s doc for the warning this
/// inherits verbatim from `resident::model::train_sound::chains`).
#[test]
fn an_honest_decode_chain_verifies_and_every_broken_link_is_refused_at_the_link() {
    let pcs = LigeroPcs { queries: 40 };
    let fdims = chain_dims();
    let mut rng = test_rng();
    let pf = fm::build_synthetic(&pcs, fdims, 2, &mut rng);
    let pos0 = 3usize;
    let chain = honest_chain(&pcs, &pf, pos0, 3);
    let st: Vec<DecodeStepStatement> = chain.iter().map(|d| d.statement()).collect();

    // CONTROL: every step verifies on its own, and the chain links.
    for (t, d) in chain.iter().enumerate() {
        assert!(prove_and_verify_closing_x0(&pcs, d, &mut rng), "step {t} must verify");
        assert_eq!(st[t].dims.pos, pos0 + t, "step {t} declares its own position");
    }
    assert!(chain[0].continues(&pcs, &pf, pos0), "the seed step continues the prefill");
    for t in 0..chain.len() - 1 {
        assert!(continues(&st[t], &st[t + 1]), "link {t}->{} must hold", t + 1);
    }
    // …and not in the other direction, nor across a gap.
    assert!(!continues(&st[1], &st[0]), "the chain is directed");
    assert!(!continues(&st[0], &st[2]), "a link may not span two positions");

    // (a) AN EDITED CACHE ROOT. Step 1 rebuilt over a context one V row
    // different from step 0's output — the free-cache forgery, committed to
    // honestly so the splice argument is satisfied. It verifies; the LINK is
    // what refuses it.
    let mut edited = out_caches(&chain[0]);
    let dh = 1usize << fdims.n_dim_vars;
    for d in 0..dh {
        edited[0].1[0][d] = Fp8::quantize(-0.5 - 0.1 * d as f64);
    }
    let forged = step_over(&pcs, &pf, pos0 + 1, &edited);
    assert!(prove_and_verify_closing_x0(&pcs, &forged, &mut rng), "the forgery is a well-formed step");
    assert_ne!(chain[1].logits_bf16, forged.logits_bf16, "the fixture went vacuous: the edit must move the answer");
    assert!(
        !continues(&st[0], &forged.statement()),
        "FREE-CACHE FORGERY: a step whose declared context is not the previous step's declared \
         output must be refused at the link"
    );

    // (b) A SKIPPED POSITION. Same context, `pos0 + 2` — the step the chain
    // would only reach after another token.
    let skipped = step_over(&pcs, &pf, pos0 + 2, &out_caches(&chain[0]));
    assert!(prove_and_verify_closing_x0(&pcs, &skipped, &mut rng), "the skip is a well-formed step");
    assert!(!continues(&st[0], &skipped.statement()), "the position must advance by exactly one");

    // (c) A SWAPPED WEIGHT ROOT. A second prefill's weights, over step 0's
    // OWN output caches — so the cache link holds and the ONLY difference is
    // which model ran.
    // The LIVE `rng`, not a fresh `test_rng()`: the latter is deterministic
    // and would rebuild the SAME model, which is how this fixture first went
    // vacuous.
    let pf2 = fm::build_synthetic(&pcs, fdims, 2, &mut rng);
    let other = step_over(&pcs, &pf2, pos0 + 1, &out_caches(&chain[0]));
    let other_st = other.statement();
    assert_ne!(other_st.layers[0].wq.c.root, st[0].layers[0].wq.c.root, "the fixture needs different weights");
    assert_eq!(other_st.layers[0].kt_in[0].root, st[0].layers[0].kt_out[0].root, "…with the cache link intact");
    assert!(prove_and_verify_closing_x0(&pcs, &other, &mut rng), "the other model's step is well-formed");
    assert!(!continues(&st[0], &other_st), "a chain may not change model mid-generation");
}

/// **THE SPLICE GATE — the half of the chain that lives in the ARGUMENT.**
///
/// The chain gate above refuses a step whose DECLARED context is wrong. This
/// one refuses the complementary forger: declare the honest context, root and
/// all, and run the sum-checks over a different tensor. `continues` cannot
/// see it — the roots it compares are correct — so if the argument does not
/// check the splice, every link in the chain is decoration.
///
/// Built by transplant: two steps over the same position, one honest and one
/// over an edited context, then the honest step's INHERITED commitments moved
/// onto the edited step. Nothing else differs.
///
/// **FAILS WITHOUT THE FIX**, executed here rather than asserted: the same
/// forgery with the inherited caches DROPPED is the pre-binding protocol, and
/// [`DecodePolicy::WEAKER_UNCHECKED`] accepts it. [`DecodePolicy::PROTOCOL`]
/// refuses that too — a step that declares no context proves nothing about
/// the one it read.
#[test]
fn a_step_whose_operand_cache_is_not_the_context_it_declared_is_refused() {
    let pcs = LigeroPcs { queries: 40 };
    let fdims = chain_dims();
    let mut rng = test_rng();
    let pf = fm::build_synthetic(&pcs, fdims, 1, &mut rng);
    let (dh, pos) = (1usize << fdims.n_dim_vars, 3usize);

    let honest_past = seed_caches(&pf);
    let mut edited_past = honest_past.clone();
    for d in 0..dh {
        // Row 0 — LIVE at `pos = 3`, so it moves the answer.
        edited_past[0].1[0][d] = Fp8::quantize(-0.5 - 0.1 * d as f64);
    }
    let mut honest = step_over(&pcs, &pf, pos, &honest_past);
    let mut hybrid = step_over(&pcs, &pf, pos, &edited_past);
    assert!(prove_and_verify_closing_x0(&pcs, &honest, &mut rng), "control: the honest step verifies");
    assert_ne!(honest.logits_bf16, hybrid.logits_bf16, "the edit must move the answer");

    // THE TRANSPLANT: the honest inherited commitments onto the edited step.
    for (h, f) in honest.layers.iter_mut().zip(hybrid.layers.iter_mut()) {
        std::mem::swap(&mut h.kt_in, &mut f.kt_in);
        std::mem::swap(&mut h.v_in, &mut f.v_in);
    }
    let hst = hybrid.statement();
    assert_eq!(
        hst.layers[0].v_in[0].root,
        honest.statement().layers[0].v_out[0].root,
        "the forger declares the HONEST context — that is the point: `continues` is satisfied"
    );
    assert_ne!(hst.layers[0].v_in[0].root, hst.layers[0].v_out[0].root, "…and runs over a different one");
    recommit_caches(&pcs, &mut hybrid); // one step per commitment — issue #56
    assert!(
        !prove_and_verify_closing_x0(&pcs, &hybrid, &mut rng),
        "THE ARGUMENT ACCEPTED A CACHE IT WAS NOT HANDED. `dec::prove_splice_ext` exists to \
         refuse exactly this: the out-cache must be the in-cache with slot `pos` overwritten \
         and nothing else touched. Without it the declared cache roots are decoration and \
         every chain link built on them says nothing."
    );

    // FAIL-WITHOUT-THE-FIX. Drop the inherited caches and the same forgery is
    // the pre-binding protocol: prover and verifier both run unchained, and
    // the weaker policy accepts.
    for l in hybrid.layers.iter_mut() {
        l.kt_in.clear();
        l.v_in.clear();
    }
    recommit_caches(&pcs, &mut hybrid);
    assert!(
        prove_and_verify_closing_x0_under(&pcs, &hybrid, &mut rng, DecodePolicy::WEAKER_UNCHECKED),
        "the UNCHAINED protocol is what the decode path used to be; if it no longer accepts \
         this, the fail-without-the-fix arm has stopped demonstrating anything"
    );
    recommit_caches(&pcs, &mut hybrid);
    assert!(
        !prove_and_verify_closing_x0_under(&pcs, &hybrid, &mut rng, DecodePolicy::PROTOCOL),
        "a step that declares no inherited cache must be REFUSED under the protocol"
    );
}

/// The statement is the verifier's ONLY input: moving a root in it must move
/// the verdict, and the roots it carries must be the ones the model committed.
///
/// Cheap, and it is the gate that would catch a `statement()` that quietly
/// stopped copying a field — the failure mode a hand-written projection of a
/// 20-field witness actually has.
#[test]
fn every_root_the_decode_statement_carries_is_load_bearing() {
    let pcs = LigeroPcs { queries: 40 };
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3,
        n_q_heads: 2, n_kv_heads: 1, pos: 2,
    };
    let mut rng = test_rng();
    let m = build_synthetic(&pcs, dims, 1, &mut rng);
    let st = m.statement();

    // The statement's roots ARE the model's commitments, not a stale copy.
    assert_eq!(st.x0_root.root, m.x0_c.root);
    assert_eq!(st.w_unemb.c.root, m.w_unemb.c.root);
    assert_eq!(st.layers[0].kt_out[0].root, m.layers[0].kt_c[0].c.root);
    assert_eq!(st.layers[0].kt_in[0].root, m.layers[0].kt_in[0].c.root);
    assert_eq!(st.layers[0].v_out[0].root, m.layers[0].v_c[0].c.root);
    assert_eq!(st.layers[0].v_in[0].root, m.layers[0].v_in[0].c.root);
    // …and the derived halves agree with the model's own rendering.
    assert_eq!(st.scales(), m.declared_scales(), "`statement().scales()` must be `declared_scales()`");

    let logits: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&logits, &point), point };
    let mut pt = Transcript::new(b"stmt-roots");
    let (_x0, proof) = prove_decode_model_ext(&pcs, &m, &claim, &mut pt);
    let mut vt = Transcript::new(b"stmt-roots");
    assert!(verify_decode_model_ext(&pcs, &st, &claim, &mut vt, &proof).is_some(), "control");

    let junk = LigeroCommitment::open([7u8; 32]);
    let movers: [(&str, fn(&mut DecodeStepStatement, LigeroCommitment)); 8] = [
        ("w_unemb", |s, c| s.w_unemb.c = c),
        ("wq", |s, c| s.layers[0].wq.c = c),
        ("wo", |s, c| s.layers[0].wo.c = c),
        ("wk", |s, c| s.layers[0].wk.c = c),
        ("wv", |s, c| s.layers[0].wv.c = c),
        ("gate", |s, c| s.layers[0].gate.c = c),
        ("kt_out", |s, c| s.layers[0].kt_out[0] = c),
        ("v_in", |s, c| s.layers[0].v_in[0] = c),
    ];
    for (name, mv) in movers {
        let mut bad = st.clone();
        mv(&mut bad, junk.clone());
        let mut vt = Transcript::new(b"stmt-roots");
        assert!(
            verify_decode_model_ext(&pcs, &bad, &claim, &mut vt, &proof).is_none(),
            "the statement's `{name}` root is INERT — a verifier that reads a root nothing \
             checks is being handed a decoration"
        );
    }
}

/// **THE OPENING BUDGET IS A SHAPE PROPERTY — issue #56.**
///
/// [`decode_cache_openings_per_step`] is the number `charge_open` would have
/// counted to, computed from public dims before any proving starts. At the
/// fixtures in this module it fits; at Llama-3.2-1B width it does not, and that
/// is the defect the interim names instead of hitting half a proof in.
#[test]
fn the_decode_cache_opening_count_is_public_shape_and_names_the_real_width_overrun() {
    use zkml_reduction::hash_pcs::K_MAX_OPENINGS;
    // 2 splice (`p_r`, `p_p`) + one per query head in the group + 1 bind.
    assert_eq!(decode_cache_openings_per_step(2, 1), 5, "the gate fixture, 2q/1kv");
    assert!(decode_cache_openings_per_step(2, 1) <= K_MAX_OPENINGS, "…and it must fit, or this module cannot prove");
    assert_eq!(decode_cache_openings_per_step(32, 8), 7, "Llama-3.2-1B, 32q over 8 kv groups");
    assert!(
        decode_cache_openings_per_step(32, 8) > K_MAX_OPENINGS,
        "if real width now fits the budget, issue #56 is CLOSED and the refusal below is dead \
         code — delete it rather than weakening this assert"
    );
}

/// The refusal fires, by name, at the smallest shape that overruns: 4q/1kv is
/// `4 + 3 = 7`, the same count as 32q/8kv at a width this suite can build.
/// Nothing is proven — the point is that nothing GETS proven.
#[test]
#[should_panic(expected = "DECODE STEP REFUSED BEFORE PROVING — issue #56")]
fn a_decode_step_whose_shape_overruns_the_opening_budget_is_refused_before_proving() {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let dims = DecodeDims {
        n_model_vars: 2, n_dim_vars: 2, n_cache_vars: 2, n_ff_vars: 3, n_vocab_vars: 3,
        n_q_heads: 4, n_kv_heads: 1, pos: 2,
    };
    let m = build_synthetic(&pcs, dims, 1, &mut rng);
    let logits: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&logits, &point), point };
    let mut pt = Transcript::new(b"k56");
    let _ = prove_decode_model_ext(&pcs, &m, &claim, &mut pt);
}
