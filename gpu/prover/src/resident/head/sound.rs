//! Convergence increment 1 — the SOUND resident inference HEAD reduction.
//!
//! This is the first piece of Prover B (`GpuPipeline` / [`DeviceResident`], the
//! device-resident dataflow) that is a *prover* rather than a workload harness.
//! It fixes, for the head, the two soundness defects of
//! [`crate::resident::model::faithful_inference`] (see `CONVERGENCE_PLAN.md`):
//!
//! * **D1 (no Fiat–Shamir).** The harness restricts the logits by `eq_f`/`eq_g`
//!   vectors sampled up front, independent of the data — they bind nothing. Here
//!   the logits restriction point is SQUEEZED from a transcript that has first
//!   absorbed the commitments (the committed embedding x0 + every committed
//!   weight), so the point is a Fiat–Shamir function of what is being proven.
//! * **D2 (no chaining).** The harness proves ONE sum-check *about* the logits
//!   buffer; the resulting claim reduces to nothing. Here the logits claim is
//!   reduced THROUGH the two head ops, in reverse dataflow order:
//!
//! ```text
//!   logits = normed · W_unemb          (unembed GEMM, contract over d_model)
//!   normed = diag(rf) · x_final        (final RMSNorm row-scale, rf public O(seq))
//!
//!   logits-claim  --[matmul sum-check over k (n_model_vars rounds)]-->
//!        normed-claim  +  W_unemb-claim (OPENED against its Ligero commitment)
//!   normed-claim  --[row sum-check over i (n_s_vars rounds)]-->  x_final-claim
//! ```
//!
//! The returned `x_final` claim is the input to increment 2 (the per-layer
//! reduction), which chains it down the layers to the committed `x0` — at which
//! point the resident inference proof is sound end-to-end. Nothing here is a
//! placeholder: every reduction is a real sum-check over real resident operands,
//! the weight claim is discharged by a real PCS opening, and the gates below
//! verify + tamper-reject.
//!
//! **Residency.** Every O(2ⁿ) object stays a [`DeviceResident`] handle: the two
//! matmul operands are built by `p.restrict` against the resident `normed` and
//! the resident `W_unemb`, the reductions are `p.sumcheck_resident`, and the
//! row-sum-check's second operand is `p.restrict` against the resident
//! `x_final`. The only host-side objects are O(seq)/O(d_model) small vectors
//! (the eq-weights, the public per-row `rf`) and the transcript scalars — the
//! same bus profile the residency ledger already pins for the forward.
//!
//! **What is public.** The per-row RMSNorm scalars `rf` are public proof
//! parameters (the arch's sanctioned O(seq) host math, as everywhere else in the
//! resident stack): the verifier reconstructs the row-weight vector `u[i] =
//! eq(r_s, i)·rf[i]` itself and checks the sum-check's final `u`-evaluation
//! against it, so a prover cannot substitute a different row scaling. Proving
//! `rf` is the correct reciprocal-sqrt of each row's mean square is a SEPARATE
//! O(seq) argument (the host prover's `stark::norm::prove_rmsnorm_matrix_chained_ext`
//! carries it via `reduce::prove_rsqrt_approx`); porting it is tracked with the
//! rest of the norm chain, and it does not affect the reduction proven here.

use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsProve, LigeroProverState};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **MOVED to `zkml_reduction::resident::head::sound`** — `HeadDims`,
// `seed_head_transcript`, `head_logits_point`, `SoundHeadProof`, the two
// private helpers, and `verify_resident_head_sound` (TCB_SPLIT_MAP.md §9.7's
// step-8 critical path, hop 4).
//
// Impl tax: ZERO inherent impls in this file, so nothing to split. `lift` and
// `eq_weights_ext` are `pub` in the auditor's crate where they were private
// here — the prover below still calls both — and neither reads a proof.
pub use zkml_reduction::resident::head::sound::{
    absorb_no_argmax_logits, absorb_output_claim, absorb_output_claim_root, absorb_token_ids,
    decoded_row, eq_weights_ext, head_logits_r_v, lift, logit_frac, response_argmax_is,
    response_tie_sum, response_tie_weights, response_tie_weights_scaled, row_argmax,
    row_argmax_is, row_mantissa_factors, seed_head_transcript, verify_resident_head_sound,
    HeadDims, OutputClaim, SoundHeadProof,
};

use zkml_reduction::committed_logit_row as clr;

/// Prover output: the transcript-derived logits point, the logits claim value the
/// proof discharges, the resulting `x_final` claim, and the proof.
pub struct SoundHeadOutcome {
    pub logits_point: Vec<E>,
    pub logits_value: E,
    /// The positions the caller asked about, and the tokens the head DERIVED as
    /// their argmaxes. Returned rather than taken as a parameter — see the
    /// prover's docs.
    pub out: OutputClaim,
    pub x_final_claim: EvalClaim<E>,
    pub proof: SoundHeadProof,
}

/// One part per shared-α instance, as an array. `Vec::try_into` with the error
/// thrown away, because the only caller fills it in a `0..SHARED_ALPHA_INSTANCES`
/// loop and the alternative is four `unwrap`s on a `Result` whose `Err` is the
/// vector itself (and therefore not `Debug`).
fn to_instances<T>(
    v: Vec<T>,
) -> [T; zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES] {
    let n = v.len();
    v.try_into().unwrap_or_else(|_: Vec<T>| {
        panic!("one part per shared-α instance, got {n}")
    })
}

/// Prove the resident inference head SOUNDLY: reduce a Fiat–Shamir logits claim
/// through the unembed GEMM and the final RMSNorm down to a claim on `x_final`.
///
/// `x_final` (`s × dm`) and `normed` (`s × dm`, `= diag(rf)·x_final`) are the
/// RESIDENT activations the forward already produced; `w_unemb` (`dm × vocab`) is
/// the resident unembedding whose Ligero prover state / commitment discharge the
/// weight claim. `commitments` is the public commitment list the transcript is
/// seeded from (see [`seed_head_transcript`]).
///
/// A dishonest `normed` (one that is not `diag(rf)·x_final`) cannot pass: the
/// verifier feeds the unembed sum-check's `normed` claim in as the row
/// sum-check's claimed sum, which the prover's operands must reproduce.
#[allow(clippy::too_many_arguments)]
pub fn prove_resident_head_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    x_final: &DeviceResident<B>,
    normed: &DeviceResident<B>,
    rf: &[B],
    w_unemb: &DeviceResident<B>,
    w_unemb_prover: &LigeroProverState<B>,
    // **THE UNEMBEDDING'S COMMITMENT**, for its HIDING BIT and nothing else: the
    // committed logit-row column hides exactly when the weights do, and the
    // verifier derives that from this same commitment. A `bool` here would be a
    // second copy of a bit that already exists, free to drift from the
    // commitment it is supposed to describe.
    w_unemb_c: &LigeroCommitment,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    // **THE COMMITTED ROW-SCALE LINK** at `committed_rowscale::SLOT_FINAL`.
    // `rf` stays plaintext HERE — the prover owns the vector — but on this arm
    // it is the commitment ROOT that is absorbed, the vector leaves the PROOF,
    // and `final_rf[out.pos]` travels as `SoundHeadProof::rowscale_out` tied to
    // the commitment at a boolean point. Verifier twin:
    // `zkml_reduction::resident::head::sound::verify_resident_head_sound`'s.
    rowscale: Option<zkml_reduction::committed_rowscale::RowScaleRef<'_>>,
    // `x_final`'s public exponent — the head's `in_frac` for the row-scale
    // certificate. See `verify_resident_head_sound`'s twin argument; the model
    // verifier derives it as the last layer's declared `x3`. Unused at
    // version 0.
    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT, for the same reason the verifier takes
    // one: the head's own `debug_assert` decodes the revealed row with it.
    w_unemb_frac: u32,
    // THE PROMPT (absorbed here, spent at the bottom of the chain by the
    // embedding gather) and THE CLAIMED POSITION. The claimed TOKEN is not a
    // parameter: it is `argmax(logit_row)`, derived below, because a prover that
    // could name it would only be naming something the verifier recomputes.
    ids: &[usize],
    // THE OUTPUT CLAIM, supplied whole rather than derived here.
    //
    // The honest value has `response[i] = row_argmax(logits[out.pos(i)])` and
    // `prove_model_sound` builds exactly that. It is a PARAMETER so that a
    // forging prover is expressible — the negative gate
    // `tests::a_forged_output_token_rejects_and_the_index_tie_is_the_only_thing_catching_it`
    // needs one, and a check nobody can attack is a check nobody has tested. The
    // `debug_assert` below is what keeps honest callers honest.
    out: &OutputClaim,
    // **THE WHOLE `S × vocab` LOGITS**, which the caller's forward has already
    // materialized (`ModelSoundOutcome::logits`). Passed in rather than
    // recomputed from `normed · W` so the head does not repeat GEMM rows the
    // witness phase has done.
    logits: &[B],
    t: &mut Transcript,
) -> SoundHeadOutcome {
    let (s, dm, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_vocab_vars);
    assert_eq!(rf.len(), s, "one RMSNorm row scalar per row");
    // EMPTY is the PRIVATE-PROMPT arm (`absorb_token_ids`); anything else must be
    // one id per position. A bare `ids.len() == s` here would make the private
    // arm unprovable, and a bare `is_empty()` escape would let a public-arm
    // caller drop the prompt by passing nothing — `shape_ok` floors `n_s_vars`
    // at 1 so the two cases cannot be confused.
    assert!(
        ids.is_empty() || ids.len() == s,
        "one token id per sequence position (or none at all — the private-prompt arm)"
    );
    let training_bwd = zkml_reduction::skel::stages().bwd;
    let no_argmax = training_bwd && out.response.is_empty();
    assert!(
        out.in_range_for_training(s, vocab, training_bwd),
        "the claimed response fits the sequence and the vocabulary"
    );
    // **AND THE STOP RULE, PAIRED WITH IT AS EVERYWHERE ELSE.** `in_range` is
    // arity; `span_ends_legally` is admissibility, and the verifier runs the two
    // together (`verify_resident_head_sound_inner`, and `shape_ok` on the
    // auditor's side). Only this prover ran the first without the second, so a
    // caller handed an inadmissible claim spent the WHOLE prove and only then
    // wrote a `.zkp` nothing will accept — `redteam-eos-hcap-2026-09-23.md` A16.
    // Nothing false verified either way; this is that refusal moved to second 0.
    assert!(
        out.span_ends_legally_for_training(s, training_bwd),
        "INADMISSIBLE CLAIM (span_ends_legally): the span ends at position {} of a {s}-long \
         window and its last token {:?} is not in the public EOS set {:?}, so no verifier can \
         accept it. Either fill the window or name the stop token.",
        out.prompt_len - 1 + out.len(),
        out.response.last(),
        out.eos_ids,
    );
    assert_eq!(logits.len(), s * vocab, "the whole logits matrix");
    assert_eq!(x_final.len(), s * dm, "x_final shape");
    assert_eq!(normed.len(), s * dm, "normed shape");
    assert_eq!(w_unemb.len(), dm * vocab, "W_unemb shape");

    // (1) Fiat–Shamir: seed from the committed statement, put BOTH ENDS' tokens
    // in the record, then squeeze.
    //
    // This function proves whatever `out` it is HANDED. It is not where honesty
    // lives — `prove_model_sound` derives `out.token = row_argmax(logit_row)`,
    // and `verify_resident_head_sound` is what refuses a claim that is not the
    // row's argmax. Asserting it here would only make the forgery inexpressible,
    // and an unattackable check is an untested one.
    // The one row scale the argmax claim is stated in, tied to the commitment at
    // its boolean row BEFORE the transcript is seeded — the same order the
    // verifier raises it in.
    let rf_out: Vec<B> = (0..out.len()).map(|i| rf[out.pos(i)]).collect();
    let rowscale_out = rowscale.map(|rs| {
        for i in 0..out.len() {
            rs.push_at_row(out.pos(i), rf_out[i]);
        }
        rf_out.clone()
    });
    // Version 4 private: oracle-6 slots staged before BR14.
    let c2 = crate::v4_route::c2_on();
    // Training no-argmax omits argmax reveal and tie while binding logits_final.
    let (logit_rows, lr_dims_opt, lr_state, lr_rho_at, mut lr_claims, tie, r_v, r_s, logits_final) =
        if no_argmax {
            seed_head_transcript(t, dims, commitments);
            absorb_token_ids(t, ids);
            absorb_output_claim(t, out, &rf_out, &[]);
            let r_v = head_logits_r_v(t, dims);
            let r_s: Vec<E> = (0..dims.n_s_vars)
                .map(|_| zkml_reduction::goldilocks::challenge_goldilocks2(t))
                .collect();
            let logits_final = crate::profile::timed("head.sound.no_argmax", || {
                let f = p.restrict_dev_point(normed, &r_s, s, dm, true);
                let g = p.restrict_dev_point(w_unemb, &r_v, dm, vocab, false);
                p.product_sum(&f, &g)
            });
            absorb_no_argmax_logits(t, logits_final);
            (
                Vec::new(),
                None,
                None,
                None,
                Vec::new(),
                crate::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                r_v,
                r_s,
                logits_final,
            )
        } else {
            // The `R` claimed rows, flat and in claim order.
            let logit_rows: Vec<B> = (0..out.len())
                .flat_map(|i| logits[out.pos(i) * vocab..(out.pos(i) + 1) * vocab].iter().copied())
                .collect();
            // **THE ROWS, COMMITTED** (`ZKML_COMMITTED_LOGIT_ROW`, class S, default 0 —
            // `zkml_reduction::committed_logit_row`). ONE commitment over the DECODED
            // MANTISSAS and the argmax difference limbs; the rows go out EMPTY and the
            // `R + 4` claims are discharged by one batch and ONE opening at the bottom
            // of this function.
            //
            // HIDING IFF THE WEIGHTS HIDE, and the bit is the unembedding commitment's
            // own — the same read the auditor makes, so the two cannot drift.
            // LR-1 (spec v1.3.1 10.16): hiding weights force the committed arm.
            let lr_on = clr::prover_arm(w_unemb_c.hide);
            let lr_dims =
                clr::LogitRowDims::new(dims.n_vocab_vars, out.len(), pcs.queries, w_unemb_c.hide);
            let lr_state = lr_on.then(|| {
                assert!(
                    clr::shape_clears_the_floor(lr_dims),
                    "the committed logit-row lookup is {:.1} bits at this shape, under the \
                     {:.0}-bit floor — proving it would produce a `.zkp` no auditor may accept. \
                     See committed_logit_row's module doc.",
                    clr::soundness_bits(lr_dims),
                    zkml_reduction::hash_pcs::MIN_SOUNDNESS_BITS
                );
                let f = logit_frac(x_final_frac, w_unemb_frac)
                    .expect("the logits frac fits the mantissa budget");
                // Y9: version 4 private takes the message the model staged before BR14 (built once).
                let (msg, max) = match take_staged_logit(c2, lr_dims) {
                    Some(s) => s,
                    None => clr::concat_message(&logit_rows, &rf_out, f, &out.response, lr_dims)
                        .expect(
                            "every claimed logits row must decode at `x_final_frac + leaf_frac(W_unemb)` \
                             — the same refusal `decoded_row` makes on the plaintext arm",
                        ),
                };
                let dev = p.upload_base(&msg);
                let (st, c) = if c2 {
                    (None, crate::v4_route::c2_zero_commitment(w_unemb_c.hide))
                } else {
                    let (st, c) = crate::profile::timed("head.logit_row.commit", || {
                        crate::logup_ftree::commit_col_hiding(
                            pcs,
                            &msg,
                            lr_dims.n_vars(),
                            w_unemb_c.hide,
                        )
                    });
                    (Some(st), c)
                };
                (msg, dev, st, c, max)
            });
            seed_head_transcript(t, dims, commitments);
            absorb_token_ids(t, ids);
            match &lr_state {
                None => absorb_output_claim(t, out, &rf_out, &logit_rows),
                // S2, E-18 form C: the declared fields, no root.
                Some((_, _, _, _, max)) if c2 => {
                    zkml_reduction::resident::head::sound::absorb_output_claim_fields(
                        t, out, &rf_out, max,
                    )
                }
                Some((_, _, _, c, max)) => absorb_output_claim_root(t, out, &rf_out, max, c),
            }
            // THE DECLARED MAXIMA, TIED at their boolean entries — raised here, in the
            // verifier's order, into the list the batch at the bottom reads.
            let mut lr_claims: Vec<EvalClaim<E>> = match &lr_state {
                None => Vec::new(),
                Some((_, _, _, _, max)) => out
                    .response
                    .iter()
                    .enumerate()
                    .map(|(i, &tok)| EvalClaim {
                        point: lr_dims.point_entry(i, tok),
                        value: lift(max[i]),
                    })
                    .collect(),
            };
            debug_assert!(
                response_argmax_is(
                    &logit_rows,
                    &rf_out,
                    x_final_frac,
                    w_unemb_frac,
                    out,
                    dims.n_vocab_vars,
                ) || cfg!(any(test, feature = "test-support")),
                "the head's own output claim must satisfy the verifier's index tie at EVERY claimed \
                 position. The usual cause is a `w_unemb_frac` that is not `leaf_frac(W_unemb)`, or a \
                 logit past the mantissa budget — see `decoded_row`. (Off under `test-support`, where \
                 the forging prover the index tie's negative gate needs is expressible on purpose.)"
            );
            let r_v = head_logits_r_v(t, dims);

            // **THE BATCHED TIE.** `R` revealed rows, ONE `n_s_vars`-round sum-check,
            // and the head GEMM reduction below runs UNMODIFIED on its output point.
            //
            // `g(s) = L(r_v, s)` is the logits restricted to the vocabulary challenge —
            // an `S`-element extension vector. `q` is the public ρ-weighted eq-tensor of
            // the claimed positions, which both sides build.
            //
            // ponytail: `g` is built by folding the HOST logits matrix, `O(S·vocab)`
            // extension-by-base multiplies. The cheaper route is `w_v = restrict(W, r_v)`
            // (`O(dm·vocab)`) then `g = normed · w_v` (`O(S·dm)`) — 2x fewer ops at the
            // reference shape — but it needs its own resident restriction and
            // `matmul_reduce_top` recomputes the same `w_v` a few lines later anyway.
            // Upgrade when the head's prove time is the thing being cut.
            let rho = zkml_reduction::goldilocks::challenge_goldilocks2(t);
            // ON THE COMMITTED ARM the ρ-fold carries the per-row `a_i` (see
            // `response_tie_weights_scaled`) so that the claimed sum is ONE evaluation
            // of the committed mantissa column, `C_ρ · M̃(r_v ‖ y_ρ)` — and that
            // evaluation is raised as a claim here, in the verifier's order.
            let lr_rho_at = match &lr_state {
                None => None,
                Some((msg, _, _, _, _)) => {
                    let (_c_rho, y_rho) = clr::geom_point(rho, lr_dims.n_r_vars)
                        .expect("a squeezed ρ is a legal geometric base");
                    let low: Vec<E> = r_v.iter().chain(&y_rho).copied().collect();
                    let at = zkml_reduction::sumcheck_ext::eval_base_at_ext(
                        &msg[..lr_dims.slot_len()],
                        &low,
                    );
                    lr_claims.push(EvalClaim { point: lr_dims.point_mantissa(&low), value: at });
                    Some(at)
                }
            };
            let (tie_sum, tie, r_s, q_final, logits_final) =
                crate::profile::timed("head.sound.tie", || {
                    use rayon::prelude::*;
                    let g: Vec<E> = match crate::gpu1to1_hook!(
                        A8,
                        "a8.tie",
                        crate::gpu1to1::a8::hook_tie(p, logits, &r_v, s, vocab)
                    ) {
                        Some(g) => g,
                        None => (0..s)
                            .into_par_iter()
                            .map(|i| {
                                zkml_reduction::sumcheck_ext::eval_base_at_ext(
                                    &logits[i * vocab..(i + 1) * vocab],
                                    &r_v,
                                )
                            })
                            .collect(),
                    };
                    let q = match lr_on {
                        false => response_tie_weights(out, rho, dims.n_s_vars),
                        true => {
                            let a = row_mantissa_factors(&rf_out, x_final_frac, w_unemb_frac)
                                .expect("the head's row scales are invertible dyadics");
                            response_tie_weights_scaled(out, rho, dims.n_s_vars, &a)
                                .expect("one factor per claimed position")
                        }
                    };
                    let (sum, proof, point, q_f, g_f) = crate::sumcheck_ext::prove_ext(&q, &g, t);
                    (sum, proof, point, q_f, g_f)
                });
            debug_assert_eq!(
                tie_sum,
                match lr_rho_at {
                    None => response_tie_sum(&logit_rows, &r_v, rho, dims.n_vocab_vars),
                    Some(at) => clr::geom_point(rho, lr_dims.n_r_vars).expect("legal base").0 * at,
                },
                "the tie's claimed sum must be the ρ-fold the VERIFIER computes — off the arm from \
                 the revealed rows, on it from one evaluation of the committed column"
            );
            let _ = q_final;
            (logit_rows, Some(lr_dims), lr_state, lr_rho_at, lr_claims, tie, r_v, r_s, logits_final)
        };
    let logits_point: Vec<E> = r_v.iter().chain(&r_s).copied().collect();

    // (2) Unembed matmul reduction (toolkit): the logits claim
    //       L(r_v, r_s) = Σ_k normed(r_s, k) · W(k, r_v)
    // is a product sum-check over the contracted k axis, on two operands built
    // RESIDENT. This is the TOP of the chain, so the claim VALUE is the
    // sum-check's own claimed sum — the full `s × vocab` logits tensor never has
    // to be materialized or evaluated to state the claim.
    let (mm_sum, normed_claim, w_claim, mm) = crate::profile::timed("head.sound.unembed", || {
        reduce::matmul_reduce_top_v4(
            p, normed, w_unemb, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars, &logits_point, t, "unembedding",
        )
    });
    // The value the chain is driven from is the TIE's, not the GEMM's: the
    // verifier has no `normed` to take a claimed sum off, it has the revealed
    // rows and the tie. Honest, the two are the same number.
    debug_assert_eq!(mm_sum, logits_final, "the tie and the unembed GEMM must state one claim");
    // A chained proof ties its oracle-6 `normed_final` to this claim.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    if crate::tv::bwd_engine::head_tie_owed() {
        crate::tv::bwd_engine::prove_head_normed_tie(t, &normed_claim.point, normed_claim.value)
            .unwrap_or_else(|e| panic!("head_normed_fwd_tie: {e}"));
    }
    let logits_value = logits_final;
    let k_point: Vec<E> = normed_claim.point[..dims.n_model_vars].to_vec();

    // (3) Discharge the weight claim against the commitment (point layout for a
    // `dm × vocab` row-major matrix: low vars = vocab, high vars = dm).
    let w_open = if crate::v4_route::on() {
        if !crate::v4_route::msc_on() {
            crate::v4_route::claim("unembedding", &w_claim.point, w_claim.value);
        }
        crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
    } else {
        let (w_val, w_open) =
            crate::profile::timed("head.sound.open_unemb", || pcs.open_ext(w_unemb_prover, &w_claim.point, t));
        debug_assert_eq!(w_val, w_claim.value, "unembed opening must equal the sum-check's weight claim");
        w_open
    };

    // (4) RMSNorm row reduction (toolkit): the normed claim
    //       normed(k_point, r_s) = Σ_i [eq_s(i)·rf[i]] · x_final(i, k_point)
    // is a product sum-check over the row axis whose FIRST operand is public.
    let (x_final_claim, norm) = crate::profile::timed("head.sound.norm", || {
        reduce::rowscale_reduce_arm(
            p,
            x_final,
            rf,
            rowscale,
            dims.n_s_vars,
            dims.n_model_vars,
            &normed_claim,
            t,
        )
    });
    debug_assert_eq!(x_final_claim.point[..dims.n_model_vars], k_point[..], "column point is preserved");

    // THE ROW-SCALE CERTIFICATE — site 3 of 3, and the site with no batch. It
    // gets one here, at version 1 only, so the outcome still carries exactly ONE
    // `x_final` claim (`COMMITTED_CAST_BUILD.md` §12.3's resolution).
    let (x_final_claim, rowscale_cert, x_final_batch) =
        if crate::rowscale_certify::rowscale_cert_version() >= 1 {
            let rms = crate::rowscale_certify::site_params(dims.n_model_vars, x_final_frac, rf)
                .expect("the head's public row scale is a vector of positive dyadics");
            let (cert_claim, cert) = crate::rowscale_certify::prove_rowscale_certificate(
                p, x_final, &rms, dims.n_s_vars, t,
            );
            let (fused, batch) = reduce::batch_claims(
                p,
                x_final,
                dims.n_s_vars + dims.n_model_vars,
                &[x_final_claim, cert_claim],
                t,
            );
            (fused, Some(cert), Some(batch))
        } else {
            (x_final_claim, None, None)
        };

    // **THE ARGMAX, PROVEN — LAST, AND ONCE.** The verifier's twin is
    // `verify_committed_logit_rows`, and this block is its mirror image: squeeze
    // `ξ`, raise the two reconstruction claims, run the SHARED-α range lookup
    // over the limb sub-cube, raise its witness ties, then ONE batch and ONE
    // opening for the whole list.
    let logit_rows_c = lr_state.map(|(msg, dev, st, c, max)| {
        let lr_dims = lr_dims_opt.expect("lr_dims present whenever lr_state is Some");
        let _rg = crate::profile::region("head.logit_row");
        let n = lr_dims.slot_len();
        let xi: Vec<E> = (0..lr_dims.n_low_vars())
            .map(|_| zkml_reduction::goldilocks::challenge_goldilocks2(t))
            .collect();
        let xi_at = zkml_reduction::sumcheck_ext::eval_base_at_ext(&msg[..n], &xi);
        let (_c2, y2) = clr::limb_point().expect("2^15 is a legal geometric base");
        // **THE PROVER STATES WHAT IT COMMITTED; THE VERIFIER STATES WHAT THE
        // IDENTITY DEMANDS.** This evaluation is read off the limb sub-cube, not
        // derived from `C̃(ξ) − M̃(ξ) − L̃T(ξ)` the way
        // `verify_committed_logit_rows` derives it. For an honest prover the two
        // are one number; for a FORGING one — a claimed token that is not the
        // row's argmax — they differ, and the difference is what the batch and
        // the one opening refuse. Deriving it here instead would make the
        // forgery inexpressible and the negative gate untestable, which is the
        // same rule `prove_resident_head_sound` follows for the output claim.
        let limb_at = zkml_reduction::sumcheck_ext::eval_base_at_ext(
            &msg[clr::SLOT_LIMB0 * n..(clr::SLOT_LIMB0 + clr::LOGIT_LIMBS) * n],
            &xi.iter().chain(&y2).copied().collect::<Vec<E>>(),
        );
        lr_claims.push(EvalClaim { point: lr_dims.point_mantissa(&xi), value: xi_at });
        lr_claims.push(EvalClaim { point: lr_dims.point_limbs(&xi, &y2), value: limb_at });

        // ---- THE RANGE LOOKUP, SHARED-α ----------------------------------
        let table = clr::range_table();
        let w = crate::profile::timed("head.logit_row.witness", || clr::range_witness(&msg, lr_dims));
        let gpu = crate::logup_ftree::FTreeGpu::from_env();
        let (t_pad, m_pad) = match crate::v4_route::take_mult("logit_limb_mult").filter(|_| c2 && zkml_reduction::skel::private_v4()) {
            Some(mut m_pad) => {
                let padded = table.len().next_power_of_two();
                m_pad.resize(padded, B::from(0u64));
                let mut t_pad = table.clone();
                t_pad.resize(padded, table[0]);
                (t_pad, m_pad)
            }
            None => {
                let m = crate::profile::timed("arg.ftree.mult", || {
                    zkml_reduction::committed_cast_logup::multiplicities_ext(&w, &table)
                })
                .expect("every argmax difference limb is a 15-bit integer — `limbs_of` screened it");
                crate::logup_ftree::pad_table_ext(&table, &m)
            }
        };
        let n_t = clr::range_table_vars();
        let hide_m = zkml_reduction::logup_ftree_verify::multiplicity_hides(
            n_t,
            pcs.queries,
            w_unemb_c.hide,
        );
        // S4, E-18 form C: at version 4 private `m` is the oracle-6 slot logit_limb_mult (no root).
        let m_committed = (!c2).then(|| {
            crate::profile::timed("arg.ftree.mcommit", || crate::logup_ftree::commit_col_hiding(pcs, &m_pad, n_t, hide_m))
        });
        t.absorb_bytes(clr::LOGIT_RANGE_TAG);
        t.absorb_u64s(&[clr::LOGIT_LIMB_BITS as u64]);
        if let Some((_, m_comm)) = &m_committed {
            zkml_reduction::hash_pcs::MultilinearPcsExt::absorb_commitment_root(pcs, m_comm, t);
        }
        let mut sides = Vec::with_capacity(
            zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES,
        );
        let mut tabs = Vec::with_capacity(sides.capacity());
        let mut m_ats = Vec::with_capacity(sides.capacity());
        let mut m_proofs = Vec::with_capacity(sides.capacity());
        for _ in 0..zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES {
            // INSTANCE `k`'s α, squeezed after the WHOLE of instance `k-1`'s
            // transcript — `shared_alpha_soundness_bits`' independence
            // hypothesis, and the reason the bound squares.
            let alpha = zkml_reduction::goldilocks::challenge_goldilocks2(t);
            let (side, zeta_w, _pw, qw) =
                crate::logup_ftree::prove_ftree_side_at(&w, None, alpha, t, gpu)
                    .expect("α collided with a leaf — reprove");
            let (tab, zeta_t, pt, _qt) =
                crate::logup_ftree::prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, t, gpu)
                    .expect("α collided with a table entry — reprove");
            let (m_at, m_at_proof) = match &m_committed {
                Some((m_prover, _)) => crate::profile::timed("arg.ftree.open", || pcs.open_ext(m_prover, &zeta_t, t)),
                None => {
                    // E-18 (3): m(zeta_t) is the table numerator; 1 single claim per instance.
                    crate::v4_route::claim6("logit_limb_mult", &zeta_t, pt);
                    (pt, crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
                }
            };
            // The witness-side tie, `w(ζ) = α − q_n(ζ)` — the value the verifier
            // DERIVES from the same side, raised as one claim on the limb half.
            lr_claims
                .push(EvalClaim { point: lr_dims.point_witness(&zeta_w), value: alpha - qw });
            sides.push(side);
            tabs.push(tab);
            m_ats.push(m_at);
            m_proofs.push(m_at_proof);
        }
        // ---- ONE BATCH, ONE OPENING --------------------------------------
        debug_assert_eq!(
            lr_claims.len(),
            out.len() + 3 + zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES,
            "one claim per claimed position, the ρ-fold, the two reconstruction claims \
             and one witness tie per α"
        );
        let (joined, batch) = crate::profile::timed("head.logit_row.batch", || {
            reduce::batch_claims_at(p, &dev, lr_dims.n_vars(), &lr_claims, t, "logit_row_batch")
        });
        let open = match &st {
            Some(st) => {
                let (v, open) = crate::profile::timed("head.logit_row.open", || pcs.open_ext(st, &joined.point, t));
                debug_assert_eq!(v, joined.value, "the logit-row opening must equal its batch");
                open
            }
            None => {
                // E-18 (3): the joined opening is the (c2) linear claim; no event on `t`.
                crate::v4_route::c2_joined("logit", &joined.point, joined.value);
                crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
            }
        };
        let m_comm = match m_committed {
            Some((_, m_comm)) => m_comm,
            None => crate::v4_route::c2_zero_commitment(hide_m),
        };
        clr::CommittedLogitRowProof {
            root: c.root,
            max,
            rho_at: lr_rho_at.expect("the arm raised its ρ-fold claim"),
            xi_at,
            sides: to_instances(sides),
            shared: zkml_reduction::logup_ftree_verify::FTreeSharedTableProof {
                m_comm,
                tab: to_instances(tabs),
                m_at: to_instances(m_ats),
                m_at_proof: to_instances(m_proofs),
            },
            batch,
            open,
        }
    });

    SoundHeadOutcome {
        logits_point,
        logits_value,
        out: out.clone(),
        x_final_claim,
        proof: SoundHeadProof {
            logit_rows: match logit_rows_c {
                // **THE PLAINTEXT LEAVES THE WIRE.** This is the line the whole
                // flag exists for.
                Some(_) => Vec::new(),
                None => logit_rows,
            },
            logit_rows_c,
            tie,
            logits_final,
            rowscale_out,
            rowscale_cert,
            x_final_batch,
            mu_t: mm.mu_t,
            unembed: mm.sumcheck,
            normed_final: mm.a_final,
            w_final: mm.b_final,
            w_open,
            norm: norm.sumcheck,
            u_final: norm.u_final,
            x_final_final: norm.x_final,
        },
    }
}

/// Y9: the logit message and its maxima, built once by the model (staged
/// before BR14 as the (c2) slots) and taken by the head. Scrubbed on drop.
pub(crate) struct StagedLogit {
    msg: Vec<B>,
    max: Vec<B>,
    dims: clr::LogitRowDims,
}

impl Drop for StagedLogit {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.msg);
        zkml_reduction::wipe::scrub_vec(&mut self.max);
    }
}

thread_local! {
    static STAGED_LOGIT: std::cell::RefCell<Option<StagedLogit>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn stage_logit(msg: Vec<B>, max: Vec<B>, dims: clr::LogitRowDims) {
    STAGED_LOGIT.with(|c| {
        let mut c = c.borrow_mut();
        assert!(c.is_none(), "STAGED: a second logit message staged in 1 proof");
        *c = Some(StagedLogit { msg, max, dims });
    });
}

pub(crate) fn clear_staged_logit() {
    STAGED_LOGIT.with(|c| *c.borrow_mut() = None);
}

/// Version 4 private takes the staged message (none staged is a refusal); every
/// other mode builds its own. The dims must match the staging site's.
pub(crate) fn take_staged_logit(c2: bool, dims: clr::LogitRowDims) -> Option<(Vec<B>, Vec<B>)> {
    if !(c2 && zkml_reduction::skel::private_v4()) {
        return None;
    }
    let mut s = STAGED_LOGIT
        .with(|c| c.borrow_mut().take())
        .expect("STAGED: private version 4 reached the head with no staged logit message");
    assert!(s.dims == dims, "STAGED: the staged logit message has other dims than the head's");
    Some((std::mem::take(&mut s.msg), std::mem::take(&mut s.max)))
}

#[cfg(test)]
pub(crate) mod tests;
