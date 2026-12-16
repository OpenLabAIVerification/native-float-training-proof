#![cfg(test)]
use super::*;
use ark_ff::Zero;
use crate::hash_pcs::MultilinearPcs;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::Field;
use ark_std::test_rng;

pub(crate) struct Fixture {
    pub(crate) dims: HeadDims,
    pub(crate) x_final: Vec<B>,
    pub(crate) normed: Vec<B>,
    pub(crate) rf: Vec<B>,
    pub(crate) w: Vec<B>,
    pub(crate) logits: Vec<B>,
    pub(crate) w_prover: LigeroProverState<B>,
    pub(crate) w_c: LigeroCommitment,
    pub(crate) x0_c: LigeroCommitment,
}

/// A small head: random `x_final`, public per-row `rf`, `normed =
/// diag(rf)·x_final`, random committed `W_unemb`, and the true logits.
pub(crate) fn fixture(dims: HeadDims, seed_shift: u64) -> Fixture {
    let (s, dm, vocab) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_vocab_vars);
    let mut rng = test_rng();
    // BOUNDED, not uniform field noise. The head now REVEALS a logits row and
    // holds it to `MAX_LOGIT_BITS`, so a fixture whose `x_final` / `W` are
    // uniform `B::rand` produces "logits" of ~2^63 that no model can produce
    // and the verifier correctly refuses. The pseudo-randomness that made
    // these gates non-degenerate is kept — it is just carried in a bounded
    // range now, and `seed_shift` still separates two fixtures.
    let _ = &mut rng;
    let small = |i: usize, salt: u64| -> B {
        B::from((i as u64).wrapping_mul(2654435761).wrapping_add(salt + seed_shift) % 4093)
    };
    let x_final: Vec<B> = (0..s * dm).map(|i| small(i, 17)).collect();
    // A LEGITIMATE row scale: positive exact dyadics at a common leaf frac.
    // This used to be `B::rand`, i.e. uniform field elements — which no
    // RMSNorm reciprocal can be, and which the screen this verifier now runs
    // (`row_scales_are_positive_dyadics`, archive:verifier-boundary finding #4)
    // correctly refuses. The fixture was asserting the honest path against a
    // row scale the honest forward cannot produce.
    let rf: Vec<B> = (0..s)
        .map(|i| crate::wide::fixed_point_to_field::<B>(false, (i as u64 % 7) + 1, 6))
        .collect();
    let normed: Vec<B> = (0..s * dm).map(|i| x_final[i] * rf[i / dm]).collect();
    let w: Vec<B> = (0..dm * vocab).map(|i| small(i, 101)).collect();
    // logits = normed · W (row-major s×dm · dm×vocab).
    let mut logits = vec![B::zero(); s * vocab];
    for i in 0..s {
        for j in 0..vocab {
            let mut acc = B::zero();
            for k in 0..dm {
                acc += normed[i * dm + k] * w[k * vocab + j];
            }
            logits[i * vocab + j] = acc;
        }
    }
    let pcs = LigeroPcs { queries: 40 };
    let (w_prover, w_c) =
        MultilinearPcs::<B>::commit(&pcs, &w, dims.n_model_vars + dims.n_vocab_vars);
    // A stand-in committed embedding (only its root enters the transcript here;
    // increment 2 reduces the x_final claim down to it).
    let x0: Vec<B> = (0..s * dm).map(|i| small(i, 977)).collect();
    let (_x0_prover, x0_c) =
        MultilinearPcs::<B>::commit(&pcs, &x0, dims.n_s_vars + dims.n_model_vars);
    Fixture { dims, x_final, normed, rf, w, logits, w_prover, w_c, x0_c }
}

/// The head's token binding for these gates. The prompt is a fixture — this
/// module never runs the embedding gather that SPENDS it, it only absorbs it
/// — but it is not the identity, so a gate that swapped the two absorbs
/// would move the point.
pub(crate) fn fx_ids(dims: HeadDims) -> Vec<usize> {
    let (s, v) = (1usize << dims.n_s_vars, 1usize << dims.n_vocab_vars);
    (0..s).map(|i| (i * 3 + 1) % v).collect()
}
pub(crate) fn fx_out_pos(dims: HeadDims) -> usize {
    (1usize << dims.n_s_vars) - 1
}
pub(crate) fn fx_row(fx: &Fixture) -> Vec<B> {
    let v = 1usize << fx.dims.n_vocab_vars;
    let p = fx_out_pos(fx.dims);
    fx.logits[p * v..(p + 1) * v].to_vec()
}
/// The output claim the head WILL derive from `fx`'s own logits.
/// The unembedding's leaf exponent for this fixture. `W` is built from small
/// integers, so it is 0 — stated through `leaf_frac` rather than as a literal
/// so a change to the fixture's `W` cannot silently break the decode.
pub(crate) fn fx_w_frac(fx: &Fixture) -> u32 {
    crate::scale::leaf_frac(&fx.w).map_or(0, |f| f.get())
}
pub(crate) fn fx_out(fx: &Fixture) -> OutputClaim {
    let p = fx_out_pos(fx.dims);
    OutputClaim::single(
        p,
        row_argmax(&fx_row(fx), fx.rf[p], FX_X_FINAL_FRAC, fx_w_frac(fx))
            .expect("the fixture's logits row decodes"),
    )
}

/// Run the prover over resident buffers. `normed_override` lets a test feed a
/// `normed` that is NOT `diag(rf)·x_final` (the chaining-soundness gate).
fn prove(fx: &Fixture, normed_override: Option<&[B]>) -> (SoundHeadOutcome, GpuPipeline) {
    prove_with(fx, normed_override, None)
}

/// [`prove`] with the OUTPUT CLAIM overridable — the forging prover the index
/// tie's negative gate needs.
pub(crate) fn prove_with(
    fx: &Fixture,
    normed_override: Option<&[B]>,
    out_override: Option<OutputClaim>,
) -> (SoundHeadOutcome, GpuPipeline) {
    prove_with_ids(fx, normed_override, out_override, None)
}

/// [`prove_with`] with the PROMPT overridable as well — which a multi-position
/// claim needs, because teacher forcing is a relation between the claim and the
/// ids and `fx_ids` knows nothing about either. `Some(vec![])` is the
/// PRIVATE-PROMPT arm.
pub(crate) fn prove_with_ids(
    fx: &Fixture,
    normed_override: Option<&[B]>,
    out_override: Option<OutputClaim>,
    ids_override: Option<Vec<usize>>,
) -> (SoundHeadOutcome, GpuPipeline) {
    let pcs = LigeroPcs { queries: 40 };
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&fx.x_final);
    let n_dev = p.upload_base(normed_override.unwrap_or(&fx.normed));
    let w_dev = p.upload_base(&fx.w);
    let mut t = Transcript::new(b"sound-head");
    let out = prove_resident_head_sound(
        &mut p, &pcs, &x_dev, &n_dev, &fx.rf, &w_dev, &fx.w_prover, &fx.w_c, fx.dims,
        &[&fx.x0_c, &fx.w_c], None, FX_X_FINAL_FRAC, fx_w_frac(fx),
        &ids_override.unwrap_or_else(|| fx_ids(fx.dims)),
        &out_override.unwrap_or_else(|| fx_out(fx)), &fx.logits, &mut t,
    );
    (out, p)
}

/// The head fixtures' `x_final` exponent. A constant because this module's
/// fixtures build `x_final` directly rather than running a forward; the
/// production value is the last layer's declared `x3`.
pub(crate) const FX_X_FINAL_FRAC: u32 = 0;

pub(crate) fn small_dims() -> HeadDims {
    HeadDims { n_s_vars: 2, n_model_vars: 3, n_vocab_vars: 3 }
}

/// GATE (soundness, the increment-1 deliverable): the head proof
///   * derives its logits point from the SEEDED transcript (not from
///     independent randomness) — D1;
///   * discharges exactly the TRUE logits MLE value at that point;
///   * chains that claim through the unembed and the RMSNorm to a claim that
///     is the TRUE `x_final` MLE at the reduced point — D2;
///   * verifies with an independent verifier that opens the weight claim.
#[test]
fn sound_head_verifies_and_chains_to_x_final() {
    for dims in [
        small_dims(),
        HeadDims { n_s_vars: 1, n_model_vars: 2, n_vocab_vars: 4 },
        HeadDims { n_s_vars: 3, n_model_vars: 2, n_vocab_vars: 2 },
    ] {
        let fx = fixture(dims, 0);
        let (out, _p) = prove(&fx, None);

        // D1: the point is exactly what the seeded transcript produces.
        let mut ct = Transcript::new(b"sound-head");
        seed_head_transcript(&mut ct, dims, &[&fx.x0_c, &fx.w_c]);
        absorb_token_ids(&mut ct, &fx_ids(dims));
        absorb_output_claim(
            &mut ct, &fx_out(&fx), &[fx.rf[fx_out_pos(dims)]], &fx_row(&fx),
        );
        let expect_r_v = head_logits_r_v(&mut ct, dims);
        assert_eq!(
            out.logits_point[..dims.n_vocab_vars], expect_r_v[..],
            "the vocabulary half of the logits point must be Fiat–Shamir derived"
        );


        // The discharged claim is the TRUE logits MLE at that point.
        assert_eq!(
            out.logits_value,
            eval_base_at_ext(&fx.logits, &out.logits_point),
            "the proof must discharge the true logits claim"
        );

        // Verify.
        let pcs = LigeroPcs { queries: 40 };
        let mut vt = Transcript::new(b"sound-head");
        let (vpoint, x_claim) = verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), out.logits_value, &out.proof, &mut vt,
        )
        .expect("honest head verifies");
        assert_eq!(vpoint, out.logits_point);
        assert_eq!((x_claim.point.clone(), x_claim.value), (out.x_final_claim.point.clone(), out.x_final_claim.value));

        // D2: the chained claim IS the true x_final MLE — the head reduction
        // lands on the activation the layers must now explain.
        assert_eq!(
            x_claim.value,
            eval_base_at_ext(&fx.x_final, &x_claim.point),
            "chained claim must be the true x_final MLE"
        );
    }
}

/// GATE (tamper — claim): a corrupted logits claim must be rejected.
#[test]
fn sound_head_rejects_tampered_logits_claim() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (out, _p) = prove(&fx, None);
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx),
            out.logits_value + E::from(1u64), &out.proof, &mut vt,
        )
        .is_none(),
        "tampered logits claim must reject"
    );
}

/// GATE (tamper — weight): a corrupted weight-claim value must be rejected by
/// the Ligero opening (the unembed claim is genuinely discharged, not asserted).
#[test]
fn sound_head_rejects_tampered_weight_claim() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (mut out, _p) = prove(&fx, None);
    // Scale the weight claim by 2 and the normed claim by 1/2, so the sum-check
    // consistency check (`expected == normed_final·w_final`) still passes and
    // the FAILURE is unambiguously the Ligero opening of the weight claim.
    let two = E::from(2u64);
    out.proof.w_final *= two;
    out.proof.normed_final *= two.inverse().unwrap();
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), out.logits_value, &out.proof, &mut vt,
        )
        .is_none(),
        "tampered unembed weight claim must reject"
    );
}

/// GATE (tamper — public row scalars): a verifier holding the real public `rf`
/// rejects a proof built against different row scalars. This is what makes the
/// RMSNorm row-scale binding even though `rf` is host-side O(seq) math.
#[test]
fn sound_head_rejects_wrong_rf() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (out, _p) = prove(&fx, None);
    let mut rf_bad = fx.rf.clone();
    rf_bad[0] += B::from(1u64);
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &rf_bad, None, FX_X_FINAL_FRAC, fx_w_frac(&fx),
            &fx_ids(dims), &fx_out(&fx), out.logits_value, &out.proof, &mut vt,
        )
        .is_none(),
        "a different public rf must reject"
    );
}

/// GATE (chaining is real): a prover whose `normed` is NOT `diag(rf)·x_final`
/// cannot produce an accepted proof. The unembed reduction yields a claim about
/// the FORGED normed, while the row sum-check can only be run against the real
/// `x_final` — so the two no longer meet. This is the D2 fix stated as an
/// attack: the head's output claim genuinely constrains `x_final`.
#[test]
fn sound_head_rejects_unchained_normed() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let mut forged = fx.normed.clone();
    // ROW `out_pos`, not row 0. The head's Fiat-Shamir point is
    // `[r_v ‖ bin(out_pos)]` since the output binding landed, so the claim it
    // discharges is about THAT ROW — a forged element in row 0 is now
    // invisible to it, and this gate would pass for the wrong reason.
    //
    // That is a deliberate narrowing, not a hole: the only public claim the
    // head makes is `argmax(logits[out_pos]) == out_token`, `normed` is a
    // prover intermediate nobody else reads, and `x_final` (which every layer
    // below DOES read) is still claimed at the norm sum-check's own random
    // `r_s2`, over all rows.
    forged[fx_out_pos(dims) * (1usize << dims.n_model_vars)] += B::from(1u64);
    // THREE ways an unchained `normed` can be rejected, and the gate accepts
    // any of them as long as no accepted proof comes out:
    //  1. `rowscale_reduce`'s own consistency guard fires while proving (it
    //     debug-asserts that the row sum-check discharges the N claim — which
    //     an inconsistent witness cannot do). This is what happens today, and
    //     it is why the whole prove+verify runs under `catch_unwind`: an
    //     honest prover simply cannot build this proof.
    //  2. the row sum-check verifies but the reduction rejects.
    //  3. it "verifies" only by landing on a value that is NOT the true
    //     `x_final` MLE — caught because the chain then fails to open.
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {})); // the guard's panic is expected here
    let accepted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (out, _p) = prove(&fx, Some(&forged));
        let pcs = LigeroPcs { queries: 40 };
        let mut vt = Transcript::new(b"sound-head");
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), out.logits_value, &out.proof,
            &mut vt,
        )
        .is_some()
    }))
    .unwrap_or(false); // a panic while proving == no proof == rejection
    std::panic::set_hook(prev);
    assert!(!accepted, "a normed that is not diag(rf)·x_final must not chain");
}

/// **THE OUTPUT BINDING'S NEGATIVE GATE, plus its mutation control.**
///
/// The attack a statement field like `out_token` has to survive is NOT "an
/// auditor edits the number" — the claim is absorbed, so that diverges every
/// challenge and fails arithmetically for a reason that has nothing to do
/// with argmax. It is a FULLY CONSISTENT prover that absorbs the token it
/// wants to claim, draws its whole challenge stream from that record, and
/// produces a proof in which every sum-check, every opening and the derived
/// `logits_value` check out. `prove_with` builds exactly that.
///
/// Against such a prover the ONLY thing standing between "the reduction is
/// consistent" and "coordinate 12366 is the largest" is `row_argmax_is`, and
/// the mutation control is what says so rather than assuming it.
#[test]
fn a_forged_output_token_rejects_and_the_index_tie_is_the_only_thing_catching_it() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let vocab = 1usize << dims.n_vocab_vars;
    let honest = fx_out(&fx);
    let evil = OutputClaim::single(fx_out_pos(dims), (honest.response[0] + 1) % vocab);
    assert_ne!(
        evil.response[0], honest.response[0],
        "the fixture needs more than one vocabulary entry"
    );
    assert!(
        !row_argmax_is(
            &fx_row(&fx), fx.rf[fx_out_pos(dims)], FX_X_FINAL_FRAC, fx_w_frac(&fx),
            evil.response[0], dims.n_vocab_vars,
        ),
        "the forged token must genuinely not be the row's argmax"
    );

    let (out, _p) = prove_with(&fx, None, Some(evil.clone()));
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &evil, out.logits_value, &out.proof, &mut vt,
        )
        .is_none(),
        "a token that is NOT the revealed row's argmax must be REFUSED"
    );

    let mut mt = Transcript::new(b"sound-head");
    assert!(
        zkml_reduction::resident::head::sound::verify_resident_head_sound_inner(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &evil, out.logits_value, &out.proof, &mut mt, false,
        )
        .is_some(),
        "…and with the index tie removed the forged completion VERIFIES, which is what \
         makes the index tie the binding rather than decoration"
    );
}

/// The head is TOTAL on a hostile prompt / output claim: an id past the
/// vocabulary, a wrong-length prompt, a claimed span running past the sequence,
/// a zero `prompt_len`, an empty response and a response token past the
/// vocabulary are REFUSALS. Two of them reach an `assert!`
/// (`public_onehot_eval`) and the rest reach an index if they are not screened
/// first.
#[test]
fn the_head_refuses_a_hostile_token_binding_instead_of_panicking() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (s, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_vocab_vars);
    let (out, _p) = prove(&fx, None);
    let pcs = LigeroPcs { queries: 40 };
    let good = fx_ids(dims);
    let cases: [(&str, Vec<usize>, OutputClaim); 7] = [
        ("short prompt", vec![0; s - 1], fx_out(&fx)),
        ("long prompt", vec![0; s + 1], fx_out(&fx)),
        ("id past the vocabulary", vec![vocab; s], fx_out(&fx)),
        ("the span starts past the sequence", good.clone(), OutputClaim::single(s, 0)),
        ("prompt_len zero", good.clone(), OutputClaim { prompt_len: 0, response: vec![0], eos_ids: Vec::new() }),
        ("an empty response", good.clone(), OutputClaim { prompt_len: s, response: vec![], eos_ids: Vec::new() }),
        ("a response token past the vocabulary", good.clone(), OutputClaim::single(0, vocab)),
    ];
    for (what, ids, oc) in cases {
        let mut vt = Transcript::new(b"sound-head");
        assert!(
            verify_resident_head_sound(
                &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC, fx_w_frac(&fx),
                &ids, &oc,
                out.logits_value, &out.proof, &mut vt,
            )
            .is_none(),
            "{what} must be REFUSED, not asserted on"
        );
    }
}

/// **`logits_value` IS DERIVED NOW.** The head recomputes it from the revealed
/// row at the challenge the row was absorbed before, so a statement carrying
/// any other value is refused BEFORE the unembed sum-check runs — and the
/// honest value is reproducible by anyone holding the row.
#[test]
fn the_logits_claim_is_derived_from_the_revealed_row() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (out, _p) = prove(&fx, None);
    let pcs = LigeroPcs { queries: 40 };

    // Rebuild the derivation independently: seed, absorb both ends, squeeze
    // `r_v`, restrict the revealed row to it.
    let mut ct = Transcript::new(b"sound-head");
    seed_head_transcript(&mut ct, dims, &[&fx.x0_c, &fx.w_c]);
    absorb_token_ids(&mut ct, &fx_ids(dims));
    absorb_output_claim(
        &mut ct, &fx_out(&fx), &[fx.rf[fx_out_pos(dims)]], &out.proof.logit_rows,
    );
    let r_v = head_logits_r_v(&mut ct, dims);
    // `R = 1`, so the ρ-fold is the identity and the tie's claimed sum IS the
    // revealed row at `r_v`. The driving claim is the tie's FINAL evaluation,
    // which the honest prover takes at the same polynomial.
    let rho = zkml_reduction::goldilocks::challenge_goldilocks2(&mut ct);
    assert_eq!(
        zkml_reduction::resident::head::sound::response_tie_sum(
            &out.proof.logit_rows, &r_v, rho, dims.n_vocab_vars,
        ),
        eval_base_at_ext(&out.proof.logit_rows, &r_v),
        "at R = 1 the tie's claimed sum is the revealed row at the vocabulary challenge"
    );
    assert_eq!(
        out.logits_value, out.proof.logits_final,
        "the driving claim is the tie's final logits evaluation"
    );
    assert_eq!(&out.proof.logit_rows[..], &fx_row(&fx)[..], "and the row must be the true one");

    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), out.logits_value + E::from(1u64), &out.proof, &mut vt,
        )
        .is_none(),
        "a logits_value that is not the derived one must be REFUSED"
    );
}

/// GATE (D1, binding): changing a commitment changes the Fiat–Shamir point, so
/// a proof cannot be replayed under a different statement.
#[test]
fn sound_head_point_binds_commitments() {
    let dims = small_dims();
    let fx_a = fixture(dims, 0);
    let fx_b = fixture(dims, 7);
    let mut ta = Transcript::new(b"sound-head");
    seed_head_transcript(&mut ta, dims, &[&fx_a.x0_c, &fx_a.w_c]);
    let pa = head_logits_r_v(&mut ta, dims);
    let mut tb = Transcript::new(b"sound-head");
    seed_head_transcript(&mut tb, dims, &[&fx_b.x0_c, &fx_b.w_c]);
    let pb = head_logits_r_v(&mut tb, dims);
    assert_ne!(pa, pb, "the FS point must depend on the committed statement");
}

/// GATE (residency): the head reduction moves only SMALL things across the bus
/// — the eq-vectors it restricts by, the public row-weight operand, the
/// transcript scalars, and the weight opening. No O(2ⁿ) activation (normed,
/// x_final, the restricted operands) is downloaded.
#[test]
fn sound_head_ledger_moves_only_small_operands() {
    use crate::gpu_pipeline::{BASE_ELEM_BYTES, EXT_ELEM_BYTES};
    let dims = small_dims();
    let (s, dm, vocab) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_vocab_vars);
    let fx = fixture(dims, 0);
    let (_out, p) = prove(&fx, None);
    let l = p.ledger();
    // H→D: the three one-time uploads (x_final, normed, W_unemb) + eq_s + eq_v +
    // the public u operand + eq_k + one challenge per sum-check round.
    let uploads = (s * dm + s * dm + dm * vocab) * BASE_ELEM_BYTES;
    let eqs = (s + vocab + dm) * EXT_ELEM_BYTES; // eq_s, eq_v, eq_k
    let u_op = s * EXT_ELEM_BYTES;
    let challenges = (dims.n_model_vars + dims.n_s_vars) * EXT_ELEM_BYTES;
    assert_eq!(l.h2d_bytes, uploads + eqs + u_op + challenges, "H→D is uploads + small operands only");
    // D→H: only the round-polys of the two sum-checks.
    assert_eq!(
        l.d2h_bytes,
        (dims.n_model_vars + dims.n_s_vars) * 3 * EXT_ELEM_BYTES,
        "D→H is only the sum-check round-polys"
    );
}


// ###########################################################################
// THE COMMITTED LOGIT-ROW ARM — `ZKML_COMMITTED_LOGIT_ROW`, wire v28.
//
// `zkml_reduction::committed_logit_row` holds the algebra's own gates (the
// geometric fold, the prefix indicator, the limb reconstruction, the floor).
// What lives here is the ROUND TRIP and the refusals a whole head can express.
// ###########################################################################

use zkml_reduction::committed_logit_row::{self as clr, CommittedLogitRowOverride};

/// Prove and verify the same fixture on the committed arm, and hand back both
/// halves. `out_override` is the forging prover the argmax gates need.
fn committed_round_trip(
    fx: &Fixture,
    out_override: Option<OutputClaim>,
    ids_override: Option<Vec<usize>>,
) -> (SoundHeadOutcome, bool) {
    let _arm = CommittedLogitRowOverride::on(true);
    let (o, _p) = prove_with_ids(fx, None, out_override.clone(), ids_override.clone());
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    let ok = verify_resident_head_sound(
        &pcs, fx.dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
        fx_w_frac(fx),
        &ids_override.unwrap_or_else(|| fx_ids(fx.dims)),
        &out_override.unwrap_or_else(|| fx_out(fx)),
        o.logits_value,
        &o.proof,
        &mut vt,
    )
    .is_some();
    (o, ok)
}

/// **THE ARM'S DELIVERABLE, IN ONE GATE**: the head still verifies, and the
/// `R` logits rows are NOT on the wire — the commitment, the `R` declared
/// maxima and the range argument are.
#[test]
fn the_committed_logit_row_arm_verifies_and_publishes_no_row() {
    for dims in [small_dims(), HeadDims { n_s_vars: 2, n_model_vars: 3, n_vocab_vars: 4 }] {
        let fx = fixture(dims, 0);
        let (o, ok) = committed_round_trip(&fx, None, None);
        assert!(ok, "the honest committed head must verify at {dims:?}");
        assert!(o.proof.logit_rows.is_empty(), "the rows must leave the wire");
        let c = o.proof.logit_rows_c.as_ref().expect("the arm's section");
        assert_eq!(c.max.len(), 1, "one declared maximum per claimed position");
        // …and the declared maximum really is the row's max mantissa.
        let row = fx_row(&fx);
        let dec = decoded_row(&row, fx.rf[fx_out_pos(dims)], fx_w_frac(&fx)).expect("decodes");
        let want = dec.iter().copied().max().expect("non-empty");
        assert_eq!(
            c.max[0],
            if want < 0 { -B::from((-want) as u64) } else { B::from(want as u64) },
            "the declared maximum is the row's largest decoded mantissa"
        );
    }
}

/// **THE ARM SCREEN, BOTH DIRECTIONS.** A verifier ON the arm refuses a
/// plaintext proof; a verifier OFF it refuses a committed one. The arm is the
/// reader's own flag, never the proof's shape.
#[test]
fn the_two_arms_refuse_each_other_by_name() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let pcs = LigeroPcs { queries: 40 };
    let verify = |o: &SoundHeadOutcome| {
        let mut vt = Transcript::new(b"sound-head");
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), o.logits_value, &o.proof, &mut vt,
        )
        .is_some()
    };
    let plain = prove(&fx, None).0;
    let committed = {
        let _arm = CommittedLogitRowOverride::on(true);
        prove(&fx, None).0
    };
    {
        let _arm = CommittedLogitRowOverride::on(true);
        assert!(!verify(&plain), "an on-arm verifier must refuse a plaintext head");
    }
    assert!(!verify(&committed), "an off-arm verifier must refuse a committed head");
}

/// **A PROOF THAT CARRIES BOTH IS REFUSED.** The codec cannot express it (the
/// committed section is written exactly when the rows are empty), so it is
/// built here in process — which is the only place the pair exists — and the
/// arm screen refuses it rather than preferring one.
#[test]
fn a_head_that_carries_both_the_rows_and_the_commitment_is_refused() {
    let _arm = CommittedLogitRowOverride::on(true);
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (mut o, _p) = prove(&fx, None);
    o.proof.logit_rows = fx_row(&fx);
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), o.logits_value, &o.proof, &mut vt,
        )
        .is_none(),
        "both arms at once must be refused"
    );
}

/// **THE DECLARED MAXIMUM IS TIED TO THE COMMITMENT.** Move it by one and the
/// boolean-entry claim no longer opens — this is what stops "the prover names
/// its own maximum".
#[test]
fn a_moved_declared_maximum_is_refused() {
    let _arm = CommittedLogitRowOverride::on(true);
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (mut o, _p) = prove(&fx, None);
    o.proof.logit_rows_c.as_mut().expect("the arm's section").max[0] += B::from(1u64);
    let pcs = LigeroPcs { queries: 40 };
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
            fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), o.logits_value, &o.proof, &mut vt,
        )
        .is_none(),
        "a declared maximum that is not the committed entry must be refused"
    );
}

/// **T1 IS PROVEN, NOT ASSERTED — AT EVERY POSITION.** A forging prover claims
/// a token that is NOT the row's argmax; the range argument refuses it, and it
/// is the range argument that does (the declared maximum is honest for the
/// token claimed, so nothing else in the head has an opinion).
#[test]
fn a_forged_argmax_is_refused_by_the_range_argument_at_every_position() {
    let dims = small_dims();
    let vocab = 1usize << dims.n_vocab_vars;
    for tok in 0..vocab {
        // A FRESH FIXTURE PER CASE, and not for variety: one `LigeroProverState`
        // serves `K_MAX_OPENINGS = 6` openings and this loop runs `vocab` proofs
        // against the same `W_unemb`. The meter is right to fire; the test was
        // wrong to reuse the commitment (`hash_pcs::charge_open`).
        let fx = fixture(dims, tok as u64);
        if tok == fx_out(&fx).response[0] {
            continue;
        }
        let forged = OutputClaim::single(fx_out_pos(dims), tok);
        let (_, ok) = committed_round_trip(&fx, Some(forged), None);
        assert!(!ok, "a claim of token {tok} — not the argmax — must be refused");
    }
}

/// …and the CONTROL the negative gate above needs: the honest token at the
/// SAME position verifies, so the refusals are of the forgery and not of
/// something incidental about the fixture.
#[test]
fn the_honest_argmax_at_the_same_position_verifies() {
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let (_, ok) = committed_round_trip(&fx, Some(fx_out(&fx)), None);
    assert!(ok, "the honest single-position claim must verify on the committed arm");
}

/// **A COMMITTED ROW OF THE WRONG LENGTH IS REFUSED.** `max` is the only
/// length the arm reads off the proof, and `R` is the statement's.
#[test]
fn a_declared_maximum_vector_of_the_wrong_length_is_refused() {
    let _arm = CommittedLogitRowOverride::on(true);
    let dims = small_dims();
    let fx = fixture(dims, 0);
    let pcs = LigeroPcs { queries: 40 };
    for max in [vec![], vec![B::from(1u64); 2]] {
        // Re-proved per case rather than cloned: `SoundHeadProof` owns two
        // sum-checks and three openings and is deliberately not `Clone`.
        let (mut o, _p) = prove(&fx, None);
        o.proof.logit_rows_c.as_mut().expect("the arm's section").max = max.clone();
        let mut vt = Transcript::new(b"sound-head");
        assert!(
            verify_resident_head_sound(
                &pcs, dims, &[&fx.x0_c, &fx.w_c], &fx.w_c, &fx.rf, None, FX_X_FINAL_FRAC,
                fx_w_frac(&fx), &fx_ids(dims), &fx_out(&fx), o.logits_value, &o.proof, &mut vt,
            )
            .is_none(),
            "a `max` of length {} against R = 1 must be refused",
            max.len()
        );
    }
}

/// The shape both sides derive, and the one number the arm cannot ship without:
/// the reference shape's lookup clears `MIN_SOUNDNESS_BITS` only because α is
/// shared. Restated at the HEAD's own dims so a change to `LogitRowDims` that
/// silently narrowed the witness would be caught here too.
#[test]
fn the_head_shape_clears_the_soundness_floor() {
    let d = clr::LogitRowDims::new(small_dims().n_vocab_vars, 1, 40, false);
    assert_eq!(d.n_pad_vars, 0, "an open commitment buys no pad variables");
    assert!(clr::shape_clears_the_floor(d), "{} bits", clr::soundness_bits(d));
}

/// **A16 — AN INADMISSIBLE CLAIM COSTS A REFUSAL, NOT A PROVE.**
///
/// The prover asserted `out.in_range` and never `out.span_ends_legally`, so a
/// caller handed a span that stops short with no EOS token to license it ran the
/// whole head — commitments, sum-checks, openings — and produced a `.zkp` the
/// verifier refuses on its first screen (`verify_resident_head_sound_inner`) and
/// the auditor refuses in `shape_ok`. The two are paired everywhere else; this is
/// the pairing here, and the panic must fire BEFORE anything is committed.
///
/// The claimed token is the fixture's own honest argmax at position 0, so the
/// only thing wrong with this claim is the stop rule.
#[test]
#[should_panic(expected = "span_ends_legally")]
fn the_prover_refuses_a_span_the_stop_rule_does_not_license() {
    let fx = fixture(small_dims(), 0);
    let v = 1usize << fx.dims.n_vocab_vars;
    let t = row_argmax(&fx.logits[..v], fx.rf[0], FX_X_FINAL_FRAC, fx_w_frac(&fx))
        .expect("the fixture's logits row decodes");
    // `prompt_len - 1 + R = 1` against a window of 4, and an EMPTY eos set:
    // arity is fine, admissibility is not.
    let short = OutputClaim { prompt_len: 1, response: vec![t], eos_ids: Vec::new() };
    let _ = prove_with(&fx, None, Some(short));
}

/// **THE EOS SET IS A SET, ON THE BODY BOTH PATHS REACH.** The twin of
/// `zkml_verifier::sound_inference::tests::shape_ok_requires_a_canonical_eos_set`
/// — `OutputClaim::in_range` is what the in-process prover and
/// `verify_resident_head_sound_inner` run, and `shape_ok` is the auditor's
/// pre-arithmetic screen; a rule enforced in one and not the other is the shape
/// this repo keeps closing (`redteam-eos-hcap-2026-09-23.md` A6/A11).
#[test]
fn in_range_requires_a_canonical_eos_set() {
    let (s, vocab) = (4usize, 8usize);
    let claim = |eos: Vec<usize>| OutputClaim { prompt_len: 4, response: vec![1], eos_ids: eos };
    for set in [vec![], vec![2usize], vec![1usize, 2, 7]] {
        assert!(claim(set.clone()).in_range(s, vocab), "{set:?} is canonical and fits");
    }
    for set in [
        // DECREASING — the spelling `scripts/chat_prove.sh` hands over.
        vec![7usize, 2],
        vec![2usize, 2],
        vec![0usize, 7, 3],
        // Past the vocabulary, the clause that was already here.
        vec![vocab],
    ] {
        assert!(!claim(set.clone()).in_range(s, vocab), "{set:?} must be REFUSED");
    }
}

#[test]
fn the_open_profile_never_takes_a_staged_logit_message() {
    let d = clr::LogitRowDims::new(4, 1, 8, false);
    stage_logit(vec![B::from(1u64)], vec![B::from(2u64)], d);
    assert!(take_staged_logit(true, d).is_none(), "open profile: nothing is taken");
    assert!(take_staged_logit(false, d).is_none());
    clear_staged_logit();
    assert!(STAGED_LOGIT.with(|c| c.borrow().is_none()), "clear empties the stash");
}

#[test]
#[should_panic(expected = "a second logit message")]
fn a_second_staged_logit_message_is_refused() {
    let d = clr::LogitRowDims::new(4, 1, 8, false);
    clear_staged_logit();
    stage_logit(vec![], vec![], d);
    stage_logit(vec![], vec![], d);
}
