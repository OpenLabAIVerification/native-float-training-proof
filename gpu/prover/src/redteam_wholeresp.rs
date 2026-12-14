//! **RED TEAM — the WHOLE-RESPONSE (multi-position) output statement,
//! `wire::VERSION` 27.**
//!
//! The landing is `docs/findings/whole-response-built.md`; the ten questions
//! this module answers are `docs/findings/whole-response-statement.md` §8. The
//! verdict table is `docs/findings/whole-response-redteam.md`.
//!
//! Hunt order is the repo's own defect classes, `MEMORY: fs-ordering-defect-class`
//! first — every value the verifier is HANDED rather than DERIVES. For this
//! increment that list is short and it is the whole surface: `prompt_len`, the
//! `R` response tokens, the `R` revealed rows, the `R` declared `rowscale_out`
//! entries, and `logits_final`. The positions themselves are DERIVED
//! (`p_i = prompt_len - 1 + i`) and that is the one design decision that closes
//! most of this file before it starts.
//!
//! Two gates here are FORGING PROVERS rather than statement mutations, because
//! `the_boundary_refuses_a_statement_that_renames_the_prompt_or_the_completion`
//! already records that a statement mutation only ever measures Fiat–Shamir
//! divergence:
//!
//! * [`a_row_set_forged_against_a_KNOWN_rho_and_r_v_survives_the_fold_and_is_still_refused`]
//!   builds the compensating forgery the ordering exists to stop, shows it is
//!   EXACT against the honest challenges, and shows the deployed order refuses
//!   it anyway;
//! * [`teacher_forcing_is_checked_at_every_claimed_position_not_just_the_first`]
//!   re-proves honestly with one fed-back token moved, at each position in
//!   turn, so (T2) is isolated from (T1) and from the absorb.

use crate::goldilocks::Goldilocks as B;
use crate::resident::head::sound::tests as hfx;
use crate::resident::model::sound::tests as fx;
use ark_ff::{Field, Zero};
use zkml_reduction::goldilocks::{challenge_goldilocks2, Ext as E};
use zkml_reduction::hash_pcs::LigeroPcs;
use zkml_reduction::resident::head::sound::{
    absorb_output_claim, absorb_token_ids, eq_weights_ext, head_logits_r_v, response_argmax_is,
    response_tie_sum, response_tie_weights, row_argmax, seed_head_transcript,
    verify_resident_head_sound, verify_resident_head_sound_inner, HeadDims, OutputClaim,
};
use zkml_reduction::sumcheck_ext::{eval_base_at_ext, eval_ext_mle};
use zkml_reduction::transcript::Transcript;
use zkml_verifier::sound_inference::SoundInferenceStatement;

// =======================================================================
// THE HEAD, WITH A FORGING PROVER
// =======================================================================

/// A head fixture wide enough to claim a SPAN: `S = 4`, vocab 8.
fn head_dims() -> HeadDims {
    hfx::small_dims()
}

/// The honest multi-position claim over `fx`'s own logits: `R` positions
/// ending at the last row, every token the true argmax of its row.
fn honest_span(f: &hfx::Fixture, prompt_len: usize) -> OutputClaim {
    let (s, vocab) = (1usize << f.dims.n_s_vars, 1usize << f.dims.n_vocab_vars);
    let response = (prompt_len - 1..s)
        .map(|p| {
            row_argmax(
                &f.logits[p * vocab..(p + 1) * vocab],
                f.rf[p],
                hfx::FX_X_FINAL_FRAC,
                hfx::fx_w_frac(f),
            )
            .expect("the fixture's rows decode")
        })
        .collect();
    OutputClaim { prompt_len, response, eos_ids: Vec::new() }
}

/// The `ids` a span claim needs if teacher forcing is to PASS: `ids[p_i + 1]`
/// is the token generated at `p_i`, for every claimed position but the last.
/// The head fixture never runs a forward, so the prompt is a free parameter and
/// this is what makes it consistent with the claim.
fn teacher_forced_ids(f: &hfx::Fixture, out: &OutputClaim) -> Vec<usize> {
    let mut ids = hfx::fx_ids(f.dims);
    for i in 0..out.len().saturating_sub(1) {
        ids[out.pos(i) + 1] = out.response[i];
    }
    ids
}

/// Replay the head's transcript up to and including the two challenges the tie
/// is built on. This is the auditor's own derivation, and it is what makes the
/// forging gates below able to target `r_v` and `ρ` by name.
fn replay_challenges(
    f: &hfx::Fixture,
    ids: &[usize],
    out: &OutputClaim,
    rows: &[B],
) -> (Vec<E>, E) {
    let rf_out: Vec<B> = (0..out.len()).map(|i| f.rf[out.pos(i)]).collect();
    let mut t = Transcript::new(b"sound-head");
    seed_head_transcript(&mut t, f.dims, &[&f.x0_c, &f.w_c]);
    absorb_token_ids(&mut t, ids);
    absorb_output_claim(&mut t, out, &rf_out, rows);
    let r_v = head_logits_r_v(&mut t, f.dims);
    let rho = challenge_goldilocks2(&mut t);
    (r_v, rho)
}

/// **ATTACK 2 — does `q(s)` bind row `i` to POSITION `p_i`, or only the
/// multiset of rows?**
///
/// The fold is `Σ_i ρ^i·eq(bin(p_i), s)` against `Σ_i ρ^i·row_i(r_v)`. If the
/// weights were position-blind — `Σ_i eq(bin(p_i), s)`, the ρ-less version —
/// then permuting the revealed rows would leave both sides equal and a prover
/// could sell position 2's token as position 1's.
///
/// EXECUTED on the identity itself, with no Fiat–Shamir in the way, so the
/// answer is about the ALGEBRA and not about the absorb: the honest pairing
/// satisfies `Σ_s q(s)·L(r_v,s) = tie_sum`, the SWAPPED one does not.
#[test]
fn the_rho_fold_binds_each_row_to_its_own_position_not_the_multiset() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let (s, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_vocab_vars);
    let out = honest_span(&f, s - 1); // R = 2, positions s-2 and s-1
    assert_eq!(out.len(), 2, "the multiset question needs at least two rows");
    let ids = teacher_forced_ids(&f, &out);
    let rows: Vec<B> = (0..out.len())
        .flat_map(|i| f.logits[out.pos(i) * vocab..(out.pos(i) + 1) * vocab].iter().copied())
        .collect();
    let (r_v, rho) = replay_challenges(&f, &ids, &out, &rows);

    // The verifier's own two halves, built here exactly as it builds them.
    let q = response_tie_weights(&out, rho, dims.n_s_vars);
    let g: Vec<E> = (0..s)
        .map(|i| eval_base_at_ext(&f.logits[i * vocab..(i + 1) * vocab], &r_v))
        .collect();
    let lhs = |rows: &[B]| -> (E, E) {
        (
            q.iter().zip(&g).map(|(&a, &b)| a * b).sum::<E>(),
            response_tie_sum(rows, &r_v, rho, dims.n_vocab_vars),
        )
    };
    let (a, b) = lhs(&rows);
    assert_eq!(a, b, "CONTROL: the honest row/position pairing must satisfy the tie identity");

    // THE PERMUTATION. Same multiset of rows, swapped against the positions.
    let mut swapped = rows[vocab..].to_vec();
    swapped.extend_from_slice(&rows[..vocab]);
    assert_ne!(swapped, rows, "the fixture's two rows must differ for this to be an attack");
    let (a2, b2) = lhs(&swapped);
    assert_eq!(a2, a, "the public weight polynomial does not move — only the rows did");
    assert_ne!(
        a2, b2,
        "A PERMUTED ROW SET SATISFIES THE TIE. `q` binds only the MULTISET of rows, so a prover \
         can sell one claimed position's row as another's."
    );
}

/// **ATTACK 3 — the Fiat–Shamir ordering, with the forgery it exists to stop.**
///
/// The claim in `whole-response-built.md` §2 is that `r_v` is squeezed after the
/// rows are absorbed and `ρ` after `r_v`, so "a prover that picks a row after
/// seeing either does not exist". A gate that only mutates a row and watches it
/// fail does not establish that: the failure could be the index tie, or arity,
/// or luck.
///
/// So this BUILDS the prover the ordering excludes. Given `r_v` and `ρ` in
/// advance, a forged row SET whose ρ-fold is EXACTLY the honest one is K linear
/// equations over the base field (K = EXT_DEGREE: 3 under `field_k3`, one per
/// coordinate c0..c2) in K unknowns, solved here by Gaussian elimination:
///
/// * perturb row 1 at one coordinate by `1` — the fold moves by `ρ·eq_a(r_v)`;
/// * perturb row 0 at K coordinates by `δ_0..δ_{K-1}` chosen so that
///   `Σ δ_j·eq_j = -ρ·eq_a` in `E` — one `E` equation is K `B` equations.
///
/// NO CONTROL SWITCH (by design). The refuser is the TRANSCRIPT ORDER: the
/// rows are absorbed before `r_v` and `ρ`, so the forged rows move both. That
/// order is not a check that can be skipped; switching it off would be a
/// different verifier. The control is therefore (1) the honest proof accepted
/// through the same call, (2) the forgery fitted EXACTLY (bit-equal tie sum, all
/// K coordinates), (3) `r_v` and `ρ` asserted to move under the forged rows.
///
/// BOTH rows are then wrong and `response_tie_sum` is BIT-IDENTICAL. That is
/// asserted, so the forgery is shown to work before it is shown to fail. Then
/// the deployed verifier is run with the INDEX TIE SWITCHED OFF
/// (`check_argmax = false`), which is the only way to see whether the *tie*
/// catches it rather than `response_argmax_is` catching the large forged
/// magnitudes first — and it must still REFUSE, because absorbing the forged
/// rows moves both challenges the forgery was fitted to.
#[test]
fn a_row_set_forged_against_a_known_rho_and_r_v_survives_the_fold_and_is_still_refused() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let vocab = 1usize << dims.n_vocab_vars;
    let s = 1usize << dims.n_s_vars;
    assert!(vocab >= zkml_reduction::goldilocks::EXT_DEGREE, "one unknown per coordinate");
    let out = honest_span(&f, s - 1); // R = 2
    let ids = teacher_forced_ids(&f, &out);
    let (proof_out, _p) = hfx::prove_with_ids(&f, None, Some(out.clone()), Some(ids.clone()));
    let pcs = LigeroPcs { queries: 40 };

    // CONTROL: the honest span proof verifies, index tie and all.
    let mut vt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound(
            &pcs, dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
            hfx::fx_w_frac(&f), &ids, &out, proof_out.logits_value, &proof_out.proof, &mut vt,
        )
        .is_some(),
        "CONTROL: the honest R = 2 head proof must verify"
    );

    let honest_rows = proof_out.proof.logit_rows.clone();
    let (r_v, rho) = replay_challenges(&f, &ids, &out, &honest_rows);
    let eq = eq_weights_ext(&r_v);
    const K: usize = zkml_reduction::goldilocks::EXT_DEGREE;
    let a = 0usize;
    // `-ρ·eq_a`, the value row 0's K-coordinate perturbation must produce.
    let target = -(rho * eq[a]);
    // One E equation = K B equations (c0, c1 and, at k = 3, c2) in K unknowns:
    // m[co][j] = coordinate `co` of eq[j]. A 2×2 solve at k = 3 leaves c2
    // unmatched and the bit-exact assert below fails.
    let ec = zkml_reduction::goldilocks::ext_coords;
    let mut m: Vec<Vec<B>> = (0..K).map(|co| (0..K).map(|j| ec(&eq[j])[co]).collect()).collect();
    let mut t: Vec<B> = ec(&target).to_vec();
    let (m0, t0) = (m.clone(), t.clone());
    for col in 0..K {
        let piv = (col..K).find(|&r| !m[r][col].is_zero()).expect(
            "the fixture's eq tensor must be non-degenerate at coordinates 0..K",
        );
        m.swap(col, piv);
        t.swap(col, piv);
        let inv = m[col][col].inverse().expect("nonzero");
        for c in col..K {
            m[col][c] *= inv;
        }
        t[col] *= inv;
        for r in 0..K {
            if r != col && !m[r][col].is_zero() {
                let f = m[r][col];
                for c in col..K {
                    let d = m[col][c] * f;
                    m[r][c] -= d;
                }
                let d = t[col] * f;
                t[r] -= d;
            }
        }
    }
    for r in 0..K {
        let lhs: B = (0..K).map(|j| m0[r][j] * t[j]).sum();
        assert_eq!(lhs, t0[r], "base equation {r} of {K} must hold exactly (c2 included at k = 3)");
    }

    let mut forged = honest_rows.clone();
    for j in 0..K {
        forged[j] += t[j];
    }
    forged[vocab + a] += B::from(1u64);
    assert_ne!(forged, honest_rows, "the forgery must actually move the rows");

    // THE FORGERY IS EXACT against the challenges it was fitted to.
    assert_eq!(
        response_tie_sum(&forged, &r_v, rho, dims.n_vocab_vars),
        response_tie_sum(&honest_rows, &r_v, rho, dims.n_vocab_vars),
        "the compensating forgery must be BIT-EXACT at the honest (r_v, ρ) — otherwise this \
         gate is not testing the ordering, it is testing arithmetic noise"
    );

    // …AND THE ORDERING BREAKS IT: absorbing the forged rows moves both.
    let (r_v2, rho2) = replay_challenges(&f, &ids, &out, &forged);
    assert_ne!(r_v2, r_v, "r_v must be a function of the rows — it is squeezed AFTER them");
    assert_ne!(rho2, rho, "ρ must be a function of the rows too — it is squeezed after r_v");

    let mut evil = proof_out.proof;
    evil.logit_rows = forged;
    let mut mt = Transcript::new(b"sound-head");
    assert!(
        verify_resident_head_sound_inner(
            &pcs, dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
            hfx::fx_w_frac(&f), &ids, &out, proof_out.logits_value, &evil, &mut mt, false,
        )
        .is_none(),
        "A ROW SET FORGED AGAINST THE HONEST CHALLENGES VERIFIES. `ρ` or `r_v` is being squeezed \
         before the rows enter the record."
    );
}

/// **ATTACK 4 — teacher forcing at EVERY claimed position.**
///
/// (T2) is `for i in 0..R-1 { ids[p_i + 1] == response[i] }`. A loop that ran
/// only at `i = 0`, or only at the last index, would pass every gate that moves
/// ONE token — which is what the landing's own gate does. So this moves the
/// fed-back token at each `i` in turn and RE-PROVES honestly each time: every
/// revealed row is the run's own, every claimed token is that row's true
/// argmax, and (T1) is therefore satisfied in all `R` cases. The only thing
/// that can refuse is (T2).
#[test]
fn teacher_forcing_is_checked_at_every_claimed_position_not_just_the_first() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let (s, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_vocab_vars);
    let out = honest_span(&f, s - 2); // R = 3 -> (T2) covers i = 0 and i = 1
    assert_eq!(out.len(), 3, "the gate needs more than one teacher-forced index");
    let pcs = LigeroPcs { queries: 40 };
    let good = teacher_forced_ids(&f, &out);

    let run = |ids: &[usize]| -> bool {
        let (o, _p) = hfx::prove_with_ids(&f, None, Some(out.clone()), Some(ids.to_vec()));
        let mut vt = Transcript::new(b"sound-head");
        verify_resident_head_sound(
            &pcs, dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
            hfx::fx_w_frac(&f), ids, &out, o.logits_value, &o.proof, &mut vt,
        )
        .is_some()
    };
    assert!(run(&good), "CONTROL: a consistently teacher-forced span must verify");

    for i in 0..out.len() - 1 {
        let mut bad = good.clone();
        let p1 = out.pos(i) + 1;
        bad[p1] = (bad[p1] + 1) % vocab;
        assert_ne!(bad[p1], out.response[i], "the fixture's vocabulary must have room to move");
        assert!(
            !run(&bad),
            "THE FED-BACK TOKEN AT POSITION {p1} IS NOT THE ONE GENERATED AT {} AND THE PROOF \
             VERIFIED. (T2) is not checked at claimed index {i}.",
            out.pos(i)
        );
    }
}

/// **ATTACK 9 — argmax ties, at EVERY claimed position, not just the last.**
///
/// `row_argmax_is` is deliberately total and first-max-wins. The multi-position
/// question is whether the PROVER's `row_argmax` and the VERIFIER's
/// `response_argmax_is` still agree at a tie in row `i > 0` — a loop that
/// decoded row `i` with row 0's scale, or that compared against the wrong
/// slice, would show up here and nowhere else.
#[test]
fn a_tie_at_every_claimed_position_breaks_to_the_lowest_index_on_both_sides() {
    let (nv, vocab) = (3usize, 8usize);
    let r = 4usize;
    // Row `i` ties between indices `i` and `i + 2`, at a DIFFERENT row scale
    // per row so a verifier that reused `row_scales[0]` is caught.
    let scales: Vec<B> = (0..r)
        .map(|i| crate::wide::fixed_point_to_field::<B>(false, (i as u64 % 3) + 1, 6))
        .collect();
    let mut rows = vec![B::from(0u64); r * vocab];
    for i in 0..r {
        for v in 0..vocab {
            let m = if v == i || v == i + 2 { 9u64 } else { 1u64 };
            rows[i * vocab + v] = B::from(m) * scales[i];
        }
    }
    let first: Vec<usize> = (0..r)
        .map(|i| {
            row_argmax(&rows[i * vocab..(i + 1) * vocab], scales[i], 0, 0)
                .expect("the tied row decodes")
        })
        .collect();
    assert_eq!(first, (0..r).collect::<Vec<usize>>(), "torch.argmax: the FIRST maximum wins");

    let good = OutputClaim { prompt_len: 1, response: first.clone(), eos_ids: Vec::new() };
    assert!(
        response_argmax_is(&rows, &scales, 0, 0, &good, nv),
        "the verifier must accept the first-maximum index at every claimed position"
    );
    // …and the SECOND maximum must be refused at each position in turn.
    for i in 0..r {
        let mut evil = good.clone();
        evil.response[i] = i + 2;
        assert!(
            !response_argmax_is(&rows, &scales, 0, 0, &evil, nv),
            "the SECOND maximum was accepted at claimed index {i} — the tie is broken the wrong \
             way, or row {i} is not being decoded with its own scale"
        );
    }
}

// **ATTACK 5 (head half) MOVED, wire v30.** `the_private_arm_refuses_a_short_
// prompt_len_inside_the_verifier_itself` lived here and gated the head body's
// `ids.is_empty() && prompt_len < s` refusal. That refusal is gone: on the
// private arm (T2) is the SUFFIX TIE, one layer down, and the head cannot see
// the embedding proof, so the requirement is now `verify_model_sound_views`'
// arm screen — gated by `activation_leak::tests::
// a_private_short_prompt_proof_without_its_suffix_tie_is_refused_and_with_it_verifies`.
// Kept as a test here it would still pass, but by arity and Fiat–Shamir rather
// than by the clause it names: a vacuous gate, so it was deleted rather than
// left standing.

// =======================================================================
// THE STATEMENT AND THE AUDITOR BOUNDARY
// =======================================================================

/// **THE LANDED PRODUCT FIXTURE GENERATES A CONSTANT RESPONSE.** MEASURED
/// 2026-09-22: `whole_response_fixture` + `generate_greedily(4)` produces
/// `response = [2, 2, 2, 2, 2]` on `ids = [1, 4, 7, 2, 2, 2, 2, 2]`. Every gate
/// built on it that permutes, duplicates or repeats a claimed token is
/// VACUOUS — the mutation is the identity. See
/// `docs/findings/whole-response-redteam.md`, attack 2.
///
/// So the red team generates into a RANDOMISED fixture instead: the stock
/// whole-response shape with the layer weights and the embedding table reseeded
/// (`with_random_weights` / `with_prompt`, both of which keep every declared
/// exponent where it was). The response is asserted non-constant before any
/// attack is measured against it.
const PROMPT_LEN: usize = 4;

fn varied_base() -> fx::SoundFxInputs {
    fx::whole_response_fixture().with_random_weights(0x5EED_A11C).with_prompt(0x0B1E_C7)
}

/// Greedy decode on [`varied_base`], the way a server does it: one forward per
/// generated token, each over the window filled so far, each feeding its own
/// argmax back. The landed `generate_greedily` does the same on the STOCK
/// fixture and cannot be pointed at another one.
fn greedy_span(prompt_len: usize) -> (Vec<usize>, Vec<usize>) {
    let base = varied_base();
    let (s, vocab) = (base.dims.s(), base.dims.vocab());
    let mut ids = base.token_ids.clone();
    for id in ids.iter_mut().take(s).skip(prompt_len) {
        *id = 0;
    }
    let mut response = Vec::new();
    for p in prompt_len - 1..s {
        let step = varied_base().with_ids(&ids, s);
        let out = step.prove();
        let t = row_argmax(
            &out.logits[p * vocab..(p + 1) * vocab],
            out.proof.final_rf[p],
            out.caps.last().map_or(step.x0_frac, |c| c.x3_frac),
            out.w_unemb_frac,
        )
        .expect("the generated row decodes");
        response.push(t);
        if p + 1 < s {
            ids[p + 1] = t;
        }
    }
    (ids, response)
}

/// `S = 8`, a 4-token prompt greedily continued, `R = 5`, proved once
/// prefill-shaped — and a response with at least two DISTINCT tokens, which is
/// what makes a permutation attack expressible at all.
fn span_fixture() -> (fx::SoundFxInputs, crate::resident::model::sound::ModelSoundOutcome) {
    let (ids, resp) = greedy_span(PROMPT_LEN);
    assert!(
        resp.iter().any(|t| *t != resp[0]),
        "THE RED-TEAM FIXTURE IS DEGENERATE: it generated the constant response {resp:?}, so          every permutation and duplication attack below is the identity. Reseed `varied_base`."
    );
    let f = varied_base().with_ids(&ids, PROMPT_LEN);
    let out = f.prove();
    assert!(out.verified, "the red team must start from an HONEST whole-response proof");
    assert_eq!(out.out.response, resp, "the prefill-shaped proof must state what was generated");
    assert_eq!(out.out.len(), 5, "R = 5");
    (f, out)
}

/// **ATTACK 1 — every hostile SPAN, through the auditor boundary.**
///
/// `prompt_len` and `response.len()` are the only two integers a prover chooses
/// here (the positions are derived from them), so this is the whole positional
/// surface. Each case asserts BOTH that `shape_ok` refuses it — the auditor's
/// pre-arithmetic screen — and that the boundary refuses the proof, because a
/// screen that refuses while the verifier would have accepted is one refactor
/// from being skipped.
#[test]
fn every_hostile_span_is_refused_by_the_screen_and_by_the_boundary() {
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    assert!(stmt.shape_ok() && crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof));
    let vocab = 1u32 << stmt.dims.n_vocab_vars;
    let seq = 1u32 << stmt.dims.n_s_vars;

    type Mut = fn(&mut SoundInferenceStatement);
    let structural: [(&str, Mut); 6] = [
        ("prompt_len = 0", |s| s.prompt_len = 0),
        ("prompt_len > seq", |s| s.prompt_len = (1u32 << s.dims.n_s_vars) + 1),
        ("an empty response", |s| s.response.clear()),
        ("R runs off the end", |s| {
            let seq = 1usize << s.dims.n_s_vars;
            while (s.prompt_len as usize) - 1 + s.response.len() <= seq {
                s.response.push(0);
            }
        }),
        ("a response token past the vocabulary", |s| {
            s.response[2] = 1u32 << s.dims.n_vocab_vars
        }),
        ("prompt_len = seq, R > 1", |s| {
            s.prompt_len = 1u32 << s.dims.n_s_vars;
        }),
    ];
    for (what, m) in structural {
        let mut bad = stmt.clone();
        m(&mut bad);
        assert!(!bad.shape_ok(), "{what} must be refused by shape_ok");
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "{what} must be refused by the boundary too"
        );
    }

    // Spans that are not the run's. Since the EOS stop (`wire::VERSION` 29) two
    // of the three are ALSO refused by the screen — with an empty `eos_ids` a
    // span that does not reach the window end is inadmissible, which is what a
    // pop and a shift-back both produce — so the assertion here is the boundary
    // one, which holds on either route. The shift FORWARD runs off the end and
    // was always a screen case.
    let arity: [(&str, Mut); 3] = [
        ("one fewer revealed row than claimed", |s| {
            s.response.pop();
        }),
        ("the whole span shifted back one, same tokens", |s| s.prompt_len -= 1),
        ("the whole span shifted forward one, same tokens", |s| s.prompt_len += 1),
    ];
    for (what, m) in arity {
        let mut bad = stmt.clone();
        m(&mut bad);
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "{what} must be REFUSED"
        );
    }

    // TWO CLAIMED TOKENS SWAPPED. Chosen by VALUE, not by index: this fixture's
    // response is `[t, t, t, t, u]`, so `swap(0, 1)` is the identity and a gate
    // that hard-codes it passes without testing anything. That is exactly the
    // defect the landed product gate carries — see this module's header.
    let j = stmt
        .response
        .iter()
        .position(|t| *t != stmt.response[0])
        .expect("span_fixture asserts the response is not constant");
    let mut swapped = stmt.clone();
    swapped.response.swap(0, j);
    assert_ne!(swapped.response, stmt.response, "the swap must actually move the claim");
    assert!(swapped.shape_ok(), "a swapped response is structurally legal");
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&swapped, &out.proof),
        "a response with claimed positions 0 and {j} SWAPPED must be REFUSED"
    );
    let _ = (vocab, seq);
}

/// **ATTACK 1b — a DUPLICATE claimed token, and a response that repeats a row.**
///
/// The positions cannot duplicate (they are `prompt_len - 1 + i`), but the
/// TOKENS can, and a verifier that checked "every claimed token is the argmax
/// of SOME revealed row" rather than "of ITS row" would accept a response whose
/// entries were shuffled into a constant. The proof's own rows are left alone,
/// so the only thing under test is the pairing.
#[test]
fn a_response_that_repeats_one_position_token_is_refused() {
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    let honest = stmt.response.clone();
    // Find two claimed positions whose tokens differ — otherwise the attack is
    // a no-op and the gate would pass vacuously.
    let Some(j) = (1..honest.len()).find(|&j| honest[j] != honest[0]) else {
        panic!("the fixture's response is constant; this gate cannot be expressed on it");
    };
    let mut bad = stmt.clone();
    bad.response[j] = honest[0];
    assert!(bad.shape_ok(), "a repeated token is structurally legal — the reduction must refuse it");
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
        "a response that repeats position 0's token at position {j} must be REFUSED"
    );
}

/// **ATTACK 5 — smuggling a multi-position claim onto the private-prompt arm by
/// dropping `token_ids` AFTER the proof was built.**
///
/// This is the shape the memory calls "the verifier has no input channel": the
/// artefact is honest, the auditor's own screen is what has to notice that the
/// arm it derived cannot express teacher forcing. All four doors are tried.
#[test]
fn dropping_token_ids_cannot_turn_a_span_proof_into_a_private_prompt_one() {
    let (f, out) = span_fixture();
    let mut stmt = f.statement(&out);
    stmt.token_ids = None;
    stmt.hiding = zkml_verifier::sound_inference::HidingPolicy::new(false, true);
    // WIRE v30: the STATEMENT is now admissible — a private-prompt span is
    // what the suffix tie exists for — so the screen passes and the refusal is
    // the BOUNDARY's: this proof carries the PUBLIC gather arm and no suffix
    // tie, and `verify_model_sound_views` refuses the arm mismatch by name.
    assert!(
        stmt.shape_ok(),
        "a private-prompt statement with R = 5 is well shaped since wire v30 — the tie that \
         makes it a response lives in the proof"
    );
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "…and the boundary must still refuse it: the proof has no suffix tie"
    );
    // The same thing at `R = 1` but a short `prompt_len` and no EOS set: the
    // span stops before the window end unlicensed, so the STOP RULE refuses it
    // at the screen — whichever prompt arm it is on.
    let mut one = stmt.clone();
    one.response.truncate(1);
    assert!(!one.shape_ok(), "a short unlicensed span is refused by the stop rule");
    assert!(!crate::verifier_boundary::verify_sound_inference(&one, &out.proof));
}

/// **ATTACK 6 — the wire, both directions.**
///
/// The version is in the CONTAINER (`wire::frame` writes
/// `MAGIC | VERSION | statement | proof`), not in the statement body, so there
/// are two separate questions and both are asked here:
///
/// 1. does a v27/v29 container reach the decoder at all? It must not;
/// 2. if someone strips the container, does a v28 reader misparse a v26
///    STATEMENT? v26's output half was `out_pos: u32 | out_token: u32`; v27's
///    is `prompt_len: u32 | len(response): u64 | response`. So a v26 body is
///    exactly a v27 body with the 8-byte length prefix DELETED, and that is how
///    the v26 bytes are synthesised here rather than by pinning a hex blob.
#[test]
fn a_proof_from_the_other_side_of_the_version_bump_is_refused_cleanly() {
    use zkml_verifier::wire;
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    // RE-PINNED at the v29 landing (THE EOS STOP). Neither v28
    // (`ZKML_COMMITTED_LOGIT_ROW`, the head's proof section) nor v29 (one more
    // statement field, EMPTY on this filled-window fixture and absorbed only
    // when non-empty) moves the v26 body half (2) below synthesises — v27 is
    // still the last time the output half's LAYOUT moved for a filling span.
    // What both change is which containers a reader accepts, which is half (1).
    // RE-PINNED at the v30 landing (THE SUFFIX TIE): proof-side only, on the
    // private arm, so neither half below moves for this public-arm fixture.
    // RE-PINNED at the v31 landing (`s_max` looked up once per ROW on the
    // shared-α wide-exp arm, issue #100 lever A): proof-side only and
    // `Break::Layout`, so neither half below moves and the soundness loop over
    // 27..=30 is unchanged.
    assert_eq!(wire::VERSION_BREAKS[30], wire::Break::Layout, "v31 is a layout break");
    // RE-PINNED at the v32 landing (THE SLOT-COLLAPSED FUSED BATCH, #109 P2):
    // proof-side only, on the fused wide-exp arm, so neither half below moves;
    // and it is a LAYOUT break, so the epoch does not move either.
    // RE-PINNED at the v33 landing (THE PUBLIC MASK COLUMN IS NOT COMMITTED,
    // #109 P6): proof-side only, on the committed wide-exp arms, LAYOUT.
    // RE-PINNED at the v34 landing (the committed requant FUSED under
    // `HidingPolicy::ACTIVATIONS`, issue #99 D3): proof-side only, inside
    // `requant_c`, and `Break::Layout` — neither half below moves.
    // RE-PINNED at the v35 landing (issue #123, `mlp.normed` committed under
    // cast version 2): proof-side only, one `None` byte on this public-arm
    // fixture, so neither half below moves.
    assert_eq!(wire::VERSION, 35, "this gate is pinned to the current landing");
    assert_eq!(wire::VERSION_BREAKS[33], wire::Break::Layout, "v34 is a layout break");
    assert_eq!(wire::VERSION_BREAKS[34], wire::Break::Soundness, "v35 is a soundness break");
    for v in [27usize, 28, 29, 30] {
        assert_eq!(
            wire::VERSION_BREAKS[v - 1],
            wire::Break::Soundness,
            "v{v} changed what an accepting verifier ESTABLISHES and must be classified as such"
        );
    }
    assert_eq!(wire::VERSION_BREAKS[31], wire::Break::Layout, "v32 re-batches the same claims");
    assert_eq!(wire::VERSION_BREAKS[32], wire::Break::Layout, "v33 derives a public column it used to tie");
    // v35 is the first SOUNDNESS break since v30, so the epoch moves with it.
    assert_eq!(wire::SOUNDNESS_EPOCH, 35, "v35's soundness break moves the epoch; layout bumps did not");
    let sb = stmt.to_bytes();
    let pb = zkml_reduction::proof_wire::proof_to_bytes(&out.proof);
    let file = wire::frame(&sb, &pb);
    assert!(wire::unframe(&file).is_ok(), "CONTROL: the honest current-version container round-trips");

    // (1) THE CONTAINER. The version sits at offset 8, right after the magic.
    for other in [1u32, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, u32::MAX] {
        let mut stale = file.clone();
        stale[8..12].copy_from_slice(&other.to_le_bytes());
        assert!(
            wire::unframe(&stale).is_err(),
            "a container announcing v{other} must be REFUSED by a v{} reader",
            wire::VERSION
        );
    }
    // …and TRUNCATION at every length: an Err, never a panic, never an Ok.
    for n in 0..file.len() {
        assert!(wire::unframe(&file[..n]).is_err(), "a truncated container ({n} B) must Err");
    }

    // (2) THE BODY. Locate the response vector's 8-byte length prefix by the
    // pattern `prompt_len | R`, assert it is UNIQUE so the gate cannot patch
    // the wrong bytes, and delete it — which is the v26 layout exactly.
    let mut pat = Vec::new();
    wire::put_u32(&mut pat, stmt.prompt_len);
    wire::put_u64(&mut pat, stmt.response.len() as u64);
    for &t in &stmt.response {
        wire::put_u32(&mut pat, t);
    }
    let at: Vec<usize> =
        (0..sb.len().saturating_sub(pat.len())).filter(|&i| sb[i..i + pat.len()] == pat[..]).collect();
    assert_eq!(at.len(), 1, "the output half must occur exactly once on the wire");
    let off = at[0] + 4;
    let mut v26: Vec<u8> = sb[..off].to_vec();
    v26.extend_from_slice(&sb[off + 8..]);
    assert_eq!(v26.len(), sb.len() - 8, "a v26 body is a v27 body minus the length prefix");
    match SoundInferenceStatement::from_bytes(&v26) {
        Err(_) => {}
        Ok(reparsed) => panic!(
            "A v26 STATEMENT PARSED AS v27: prompt_len={} response={:?}. The container version              is then the ONLY thing between a v26 file and a silent reinterpretation.",
            reparsed.prompt_len, reparsed.response
        ),
    }

    // …and the v27 body truncated anywhere: Err, never a partial parse.
    for n in 0..sb.len() {
        assert!(
            SoundInferenceStatement::from_bytes(&sb[..n]).is_err(),
            "a truncated statement ({n} of {} B) must Err, not parse",
            sb.len()
        );
    }
}

/// **ATTACK 6b — the CENSUS, at `R > 1`.**
///
/// `census` totals the wire into buckets with no residual, and `logit_rows` is
/// the bucket the whole-response statement multiplies by `R`. A walk that still
/// counted ONE row would lose `(R-1)·vocab·8` B and the headline table would
/// under-report the reveal — the `proof-size-denominator-discipline` failure in
/// its most literal form.
#[test]
fn the_census_accounts_for_every_byte_of_an_r_greater_than_one_proof() {
    use zkml_reduction::proof_wire::{census, proof_to_bytes};
    let (_f, out) = span_fixture();
    let r = out.out.len();
    let vocab = 1usize << out.hdims.n_vocab_vars;
    assert_eq!(out.proof.head.logit_rows.len(), r * vocab, "R rows are on the wire");
    let c = census(&out.proof);
    assert_eq!(c.total, proof_to_bytes(&out.proof).len(), "the census must total the WIRE");
    assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
    assert_eq!(
        c.logit_rows,
        8 + 8 * r * vocab,
        "the reveal bucket must scale with R: {} rows x {} entries",
        r,
        vocab
    );
    eprintln!("[M] whole-response census R={r}: total {} B | logit_rows {} B", c.total, c.logit_rows);
}


/// **ATTACK 4 — can a prover pick a SHORTER span to stop before an
/// inconsistency?**
///
/// The plan fixes `R = seq - prompt_len + 1`; the build accepts `R <=`. So the
/// prover chooses `prompt_len`, and with it how much of the window it is
/// willing to make a claim about. The question is whether that is a SOUNDNESS
/// hole or a statement-semantics one.
///
/// EXECUTED, and the answer is semantics: a shorter span over the SAME run is a
/// perfectly honest proof and it VERIFIES at the boundary — it has to, it is
/// `ZKML_OUT_POS` and every pre-v27 call site. What it is not is an answer to
/// the auditor's question, and the expectation is what says so: it pins
/// `prompt_len` AND every response token, and refuses BY FIELD NAME.
///
/// Note what the prover CANNOT do with the freedom: every claimed position
/// still carries (T1), and every position but the last still carries (T2), so
/// a shorter span omits claims, it never makes a false one. The tail of
/// `token_ids` past the span is fed and unclaimed, which the causal mask makes
/// harmless to the claimed rows.
#[test]
fn a_shorter_span_over_the_same_run_verifies_and_only_the_expectation_refuses_it() {
    let (ids, full) = greedy_span(PROMPT_LEN);
    let f5 = varied_base().with_ids(&ids, PROMPT_LEN);
    let out5 = f5.prove();
    let s5 = f5.statement(&out5);
    assert!(crate::verifier_boundary::verify_sound_inference(&s5, &out5.proof));
    assert_eq!(s5.response.len(), full.len());

    // THE SHORTER SPAN: same ids, same run, one claimed position fewer.
    let f4 = varied_base().with_ids(&ids, PROMPT_LEN + 1);
    let out4 = f4.prove();
    let s4 = f4.statement(&out4);
    assert_eq!(s4.prompt_len as usize, PROMPT_LEN + 1);
    assert_eq!(s4.response.len(), full.len() - 1, "R shrinks with the span");
    assert_eq!(
        s4.response,
        s5.response[1..],
        "the shorter span must claim the SAME tokens — it is the same run"
    );
    assert!(
        crate::verifier_boundary::verify_sound_inference(&s4, &out4.proof),
        "a shorter contiguous span is an honest claim and MUST verify — it is every pre-v27 \
         call site. If this ever refuses, `ZKML_OUT_POS` is dead."
    );

    // …AND THE AUDITOR IS WHAT REFUSES IT. `prompt_len` and `response.len()`
    // are both pinned, and the message names the field.
    let e = expectation_of(&s5);
    assert_eq!(e.check(&s5), Ok(()), "CONTROL: the expectation accepts the span it asked for");
    let err = e.check(&s4).expect_err("a shorter span must be REFUSED by the expectation");
    assert!(
        err.starts_with("prompt_len") || err.starts_with("response"),
        "the refusal must NAME the field an operator can act on, got {err:?}"
    );
}

/// The auditor's file for a statement: everything a `.zkexp` pins, taken from
/// the run the auditor was shown. `prompt_len` and `response` are the two
/// fields this module moves; the rest is the model.
fn expectation_of(s: &SoundInferenceStatement) -> zkml_verifier::expectation::ModelExpectation {
    use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, PinMode};
    ModelExpectation {
        min_soundness_epoch: 1,
        pin: PinMode::Derived,
        profile: zkml_verifier::profile::Profile::Open,
        dims: s.dims,
        rope: s.rope.clone(),
        x0_root: s.x0_root,
        x0_frac: s.x0_frac,
        w_unemb_root: s.w_unemb_root,
        w_unemb_frac: s.w_unemb_frac,
        w_embed_root: s.w_embed_root,
        token_ids: s.token_ids.clone(),
        prompt_len: s.prompt_len,
        response: s.response.clone(),
        eos_ids: s.eos_ids.clone(),
        min_pcs_queries: s.pcs_queries,
        layers: s
            .layers
            .iter()
            .map(|l| LayerExpectation { roots: l.roots.clone(), leaves: l.leaves.clone() })
            .collect(),
        stmt: None,
        design: None,
        v4: None,
    }
}

/// **ATTACK 7 — does the `.zkexp` pin EVERY response token, or only the first?**
///
/// `every_pinned_field_refuses_and_names_itself` moves `response[0]` and pops
/// the vector. That leaves the interior and the last token ungated, and "the
/// loop only checks index 0" is a defect this repo has shipped before at other
/// sites. Every index, both lengths, and `prompt_len` in BOTH directions.
#[test]
fn the_expectation_pins_prompt_len_and_every_response_token_by_name() {
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    let e = expectation_of(&stmt);
    assert_eq!(e.check(&stmt), Ok(()), "CONTROL");
    let vocab = 1u32 << stmt.dims.n_vocab_vars;

    for i in 0..stmt.response.len() {
        let mut bad = stmt.clone();
        bad.response[i] = (bad.response[i] + 1) % vocab;
        let err = e.check(&bad).expect_err(&format!("response[{i}] must be pinned"));
        assert!(
            err.starts_with(&format!("response[{i}]")),
            "the refusal must name response[{i}], got {err:?}"
        );
    }
    for (what, m) in [
        ("a longer response", (|s: &mut SoundInferenceStatement| s.response.push(0)) as fn(&mut _)),
        ("a shorter response", |s: &mut SoundInferenceStatement| {
            s.response.pop();
        }),
        ("prompt_len one lower", |s: &mut SoundInferenceStatement| s.prompt_len -= 1),
        ("prompt_len one higher", |s: &mut SoundInferenceStatement| s.prompt_len += 1),
    ] {
        let mut bad = stmt.clone();
        m(&mut bad);
        let err = e.check(&bad).expect_err(&format!("{what} must be REFUSED"));
        assert!(
            err.starts_with("response") || err.starts_with("prompt_len"),
            "{what}: the refusal must name the field, got {err:?}"
        );
    }

    // A SINGLE-POSITION EXPECTATION against a span proof, and the reverse.
    let mut single = e.clone();
    single.prompt_len = 1u32 << stmt.dims.n_s_vars;
    single.response.truncate(1);
    assert!(
        single.check(&stmt).is_err(),
        "an expectation asking for ONE token must refuse a proof claiming five"
    );
}

/// **ATTACK 5b — the COMMITTED row-scale arm at `R > 1`. WAS OPEN, FIXED 2026-09-22: the honest
/// whole-response proof is REFUSED.**
///
/// `SoundHeadProof::rowscale_out` was ONE declared scalar while one row was
/// claimed; it is now `R`, and each is the divisor [`decoded_row`] applies to
/// row `i` before the argmax is taken. The defence is `push_at_row`, once per
/// claimed position, into the one batch the model discharges — and the head
/// does call it `R` times, on both sides.
///
/// **What the ARITY SCREEN was not told.**
/// `zkml-reduction/src/resident/model/sound.rs`, the row-scale discharge:
///
/// ```text
///   if claims.len() != committed_rowscale::n_slots(views.len()) + 2 { return false; }
/// ```
///
/// `n_slots(L) = 2L+1` is one claim per RMSNorm site; the `+ 2` is "the head's
/// boolean-row claim" PLUS the range tree's witness tie. The head now raises
/// `R` of them, so the honest count is `n_slots + R + 1` and the screen only
/// admits `R = 1`.
///
/// MEASURED on this fixture (`S = 8`, `L = 1`, `prompt_len` 4 vs 8):
///
/// | arm | `R = 1` | `R = 5` |
/// |---|---|---|
/// | open | VERIFIED | VERIFIED |
/// | `ZKML_COMMITTED_ROWSCALE=1` | VERIFIED | **REFUSED** |
///
/// **SEVERITY: liveness, fail-closed.** No wrong response verifies — the
/// honest one does not either. But the committed row-scale arm is shipped, and
/// a v27 whole-response proof made under it is refused by a bare `return false`
/// that names nothing, so an operator sees `REFUSED` with no knob to blame.
///
/// **THE MINIMAL FIX** is one line at that screen: `+ tok.out.len() + 1`
/// instead of `+ 2`, with the comment corrected to say the head raises one
/// claim PER CLAIMED POSITION. `tok` is already the function's own parameter.
/// The prover needs no change — it batches whatever the sink holds and has no
/// arity assertion of its own, which is why nothing caught this before the
/// verifier did.
///
/// This gate asserted the CORRECT behaviour and was RED until the fix landed
/// (same day: the screen now reads `n_slots + tok.out.len() + 1`, and the
/// prover carries the same count as a `debug_assert_eq!`). Its executable twin,
/// which pinned the refusal, was deleted with the fix.
#[test]
fn the_committed_row_scale_arm_should_prove_a_whole_response() {
    use zkml_reduction::committed_rowscale::CommittedRowscaleOverride;
    let (ids, _resp) = greedy_span(PROMPT_LEN);
    let _o = CommittedRowscaleOverride::on(true);
    let out = varied_base().with_ids(&ids, PROMPT_LEN).prove();
    assert_eq!(
        out.proof.head.rowscale_out.as_ref().map(|v| v.len()),
        Some(out.out.len()),
        "the head declares one row scale per claimed position"
    );
    assert!(
        out.verified,
        "an honest whole-response proof must verify on the committed row-scale arm"
    );
}

/// Prove `f` with an explicit hiding policy and an explicit row-scale rule.
/// `SoundFxInputs::prove` hard-codes `HidingPolicy` off and
/// `row_scale_bits: None`; both are parameters of the questions below.
fn prove_cfg(
    f: &fx::SoundFxInputs,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    row_scale_bits: Option<u32>,
) -> crate::resident::model::sound::ModelSoundOutcome {
    let weights = f.weights();
    let mlp_rf = vec![f.mlp_rf().to_vec(); f.dims.n_layers];
    let seq = crate::resident::model::sound::SeqInput {
        x0: &f.x0,
        weights: &weights,
        final_rf: f.head_rf(),
        attn_r: &f.attn_r,
        mlp_rf: &mlp_rf,
        ids: &f.token_ids,
        prompt_len: f.prompt_len,
        row_scale_bits,
        eos_ids: &[],
        generate: None,
    };
    let (mut outs, _committed) = crate::resident::model::sound::prove_model_sound_batch_spill(
        &f.pcs,
        &[seq],
        f.x0_frac,
        f.field_weights(),
        f.w_embed.iter().map(|q| q.to_field::<B>()).collect(),
        f.w_unemb.iter().map(|q| q.to_field::<B>()).collect(),
        &f.rope_cfg,
        f.dims,
        f.label,
        false,
        false,
        None,
        hiding,
    );
    outs.remove(0)
}

/// Greedy decode under an arbitrary fixture and row-scale rule — the
/// generation loop [`greedy_span`] is, generalised. A generation loop that uses
/// a DIFFERENT row-scale rule from the proof is the §6 obstruction stated as a
/// test bug, so the rule is a parameter here and never a default.
fn greedy_cfg(
    base: &dyn Fn() -> fx::SoundFxInputs,
    prompt_len: usize,
    row_scale_bits: Option<u32>,
) -> (Vec<usize>, Vec<usize>) {
    let b0 = base();
    let (s, vocab) = (b0.dims.s(), b0.dims.vocab());
    let mut ids = b0.token_ids.clone();
    for id in ids.iter_mut().take(s).skip(prompt_len) {
        *id = 0;
    }
    let mut response = Vec::new();
    for p in prompt_len - 1..s {
        let step = base().with_ids(&ids, s);
        let out = prove_cfg(&step, zkml_verifier::sound_inference::HidingPolicy::OPEN, row_scale_bits);
        let t = row_argmax(
            &out.logits[p * vocab..(p + 1) * vocab],
            out.proof.final_rf[p],
            out.caps.last().map_or(step.x0_frac, |c| c.x3_frac),
            out.w_unemb_frac,
        )
        .expect("the generated row decodes");
        response.push(t);
        if p + 1 < s {
            ids[p + 1] = t;
        }
    }
    (ids, response)
}

/// **ATTACK 10 — §6's OWED MEASUREMENT: does generation equal the
/// teacher-forced prefill when the row scales are DERIVED?**
///
/// `whole-response-built.md` §6 measures
/// `generation_is_bit_equal_to_the_teacher_forced_prefill` GREEN at the gate
/// shape — with FIXED row scales, `r = 1` — and says in as many words that "a
/// shape with DERIVED row scales (`row_scale_bits = Some`) is not covered here
/// and is owed to the box". That is the ONE thing that could make "what the
/// server generated" differ from "what the prefill-shaped proof says was
/// generated", because a row scale is a WHOLE-TENSOR fact and the growing
/// window and the final window are two different tensors.
///
/// It is executed here, on the laptop, at the toy shape. RESULT: **GREEN** —
/// the greedy generation under `ROW_SCALE_TARGET_BITS` produces exactly the
/// response the teacher-forced prefill proof states, and that proof verifies.
///
/// The trap this gate walks into first, recorded because it looks like a
/// finding and is not: generating under `row_scale_bits: None` and then proving
/// under `Some` gives an honest-looking proof that DOES NOT VERIFY. Every
/// revealed row is the run's own and (T1) holds at every position; what fails
/// is (T2), because the ids were the greedy continuation of a DIFFERENT
/// arithmetic. Fail-closed, and exactly the shape §6 predicts.
#[test]
fn generation_equals_the_teacher_forced_prefill_under_derived_row_scales() {
    let bits = Some(crate::scale::ROW_SCALE_TARGET_BITS);
    let (ids, generated) = greedy_cfg(&varied_base, PROMPT_LEN, bits);
    let f = varied_base().with_ids(&ids, PROMPT_LEN);
    let out = prove_cfg(&f, zkml_verifier::sound_inference::HidingPolicy::OPEN, bits);
    assert_eq!(out.out.len(), generated.len(), "R = seq - prompt_len + 1");
    assert_eq!(
        out.out.response, generated,
        "THE GROWING GENERATION WINDOW AND THE FINAL TEACHER-FORCED WINDOW DISAGREE UNDER \
         DERIVED ROW SCALES. This is `whole-response-built.md` §6's obstruction, RED. The \
         product stays fail-closed — the prover states the FINAL window and the verifier \
         refuses any other response — but `prove the whole response` is then unusable at any \
         shape whose row scales are derived, which is every real one."
    );
    assert!(
        out.verified,
        "…and the prefill-shaped proof over prompt + response must VERIFY with derived scales"
    );

    // THE CONTROL that makes the equality above load-bearing rather than a
    // coincidence of two identical arithmetics: generate under FIXED scales,
    // prove under DERIVED ones, and the proof must be REFUSED.
    let (mixed_ids, _) = greedy_cfg(&varied_base, PROMPT_LEN, None);
    if mixed_ids != ids {
        let bad = varied_base().with_ids(&mixed_ids, PROMPT_LEN);
        let out_bad = prove_cfg(&bad, zkml_verifier::sound_inference::HidingPolicy::OPEN, bits);
        assert!(
            !out_bad.verified,
            "a window teacher-forced under a DIFFERENT row-scale rule must be REFUSED"
        );
    }
}

/// **ATTACK 6c — the census under PRIVATE-WEIGHTS, at `R > 1`.**
///
/// `the_census_accounts_for_every_byte_of_an_r_greater_than_one_proof` runs on
/// the open profile. The reveal bucket is profile-independent by construction
/// (`logit_rows` is `put_bs` — a length prefix and 8 B per element, no varint,
/// no spill) — which is a CLAIM, and the way a claim about bytes becomes a
/// number is by weighing the other profile too.
/// `MEMORY: profiles-open-vs-private` — quote numbers WITH the profile name.
///
/// NOT on `whole_response_fixture`'s shape. MEASURED: a weights-hiding proof
/// over it does not verify at ANY `R`, `R = 1` included, so it is not a
/// whole-response defect — that shape is `n_model_vars = 2` and too narrow for
/// the pad. The private-capable fixture is `redteam_acthide`'s
/// (`n_s_vars = 6`, `n_model_vars = 7`), generated into here with a span of
/// three.
#[test]
fn the_census_totals_the_wire_at_r_greater_than_one_under_private_weights_too() {
    use zkml_reduction::proof_wire::{census, proof_to_bytes};
    use zkml_verifier::sound_inference::HidingPolicy;
    let base = || {
        fx::sound_fx_inputs_at(crate::resident::model::faithful_inference::InferenceDims {
            n_layers: 1,
            n_s_vars: 6,
            n_model_vars: 7,
            n_ff_vars: 8,
            n_dim_vars: 6,
            n_q_heads: 2,
            n_kv_heads: 1,
            n_vocab_vars: 7,
        })
        .with_random_weights(0xA57E_C0DE)
        .with_prompt(0x0B1E_C7)
    };
    let s = base().dims.s();
    let prompt_len = s - 2; // R = 3
    let (ids, resp) = greedy_cfg(&base, prompt_len, None);
    assert_eq!(resp.len(), 3, "R = 3");
    let f = base().with_ids(&ids, prompt_len);
    // PRIVATE WEIGHTS: the weight commitments hide, `x0` does not. Plaintext rows
    // here are what rule LR-1 (spec v1.3.1 10.16) refuses; the same proof with
    // the weights in clear verifies. The census still weighs the bytes.
    let out = {
        // The honest prover commits the rows under hiding weights; force plaintext.
        let _arm = zkml_reduction::committed_logit_row::CommittedLogitRowOverride::on(false);
        prove_cfg(&f, HidingPolicy::new(true, false), None)
    };
    assert!(out.proof.head.logit_rows_c.is_none() && !out.proof.head.logit_rows.is_empty());
    assert!(!out.verified, "LR-1: plaintext logit rows under hiding weights are refused");
    let open = prove_cfg(&f, HidingPolicy::new(false, false), None);
    assert!(open.verified, "LR-1: the same rows with the weights in clear are accepted");
    let honest = prove_cfg(&f, HidingPolicy::new(true, false), None);
    assert!(honest.proof.head.logit_rows_c.is_some() && honest.verified, "LR-1: the honest prover commits");
    let r = out.out.len();
    assert_eq!(r, 3);
    let vocab = 1usize << out.hdims.n_vocab_vars;
    let c = census(&out.proof);
    assert_eq!(c.total, proof_to_bytes(&out.proof).len(), "the census must total the WIRE");
    assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
    assert_eq!(
        c.logit_rows,
        8 + 8 * r * vocab,
        "the reveal is profile-INDEPENDENT: R rows of `put_bs`, no varint, no spill"
    );
    eprintln!(
        "[M] whole-response census R={r} PRIVATE-WEIGHTS: total {} B | logit_rows {} B",
        c.total, c.logit_rows
    );
}

// =======================================================================
// THE COMMITTED LOGIT-ROW ARM — `ZKML_COMMITTED_LOGIT_ROW`, wire v28
//
// Every forgery above was refused on the PLAINTEXT arm. The arm that takes the
// rows off the wire replaces the one check that read them (the index tie) with
// a committed range argument, so each of those refusals has to be re-measured:
// a check that was doing the work must not stop doing it because the data it
// worked on moved into a commitment.
//
// What is NOT re-measured, and why: attack 2's FORGED ROW SET
// (`a_row_set_forged_against_a_KNOWN_rho_and_r_v...`) is not expressible on
// this arm — there are no rows on the wire to forge, and the compensating
// forgery it builds is a choice of `logit_rows` the codec no longer carries.
// Its committed successor is
// `the_committed_arm_refuses_a_moved_response_token_at_every_position` below
// plus the head's own
// `a_forged_argmax_is_refused_by_the_range_argument_at_every_position`, which
// walks the WHOLE vocabulary rather than one compensating set.
// =======================================================================

use zkml_reduction::committed_logit_row::{self as clr, CommittedLogitRowOverride};

/// A head-level span round trip on the committed arm.
fn committed_head_run(
    f: &hfx::Fixture,
    out: &OutputClaim,
    ids: &[usize],
) -> bool {
    let _arm = CommittedLogitRowOverride::on(true);
    let pcs = LigeroPcs { queries: 40 };
    let (o, _p) = hfx::prove_with_ids(f, None, Some(out.clone()), Some(ids.to_vec()));
    assert!(o.proof.logit_rows.is_empty(), "the committed arm puts no row on the wire");
    let mut vt = Transcript::new(b"sound-head");
    verify_resident_head_sound(
        &pcs, f.dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
        hfx::fx_w_frac(f), ids, out, o.logits_value, &o.proof, &mut vt,
    )
    .is_some()
}

/// **THE SPAN STILL VERIFIES, AND THE `R` ROWS ARE GONE.** The arm's whole
/// deliverable at `R > 1`, at the head.
#[test]
fn the_committed_arm_verifies_a_whole_response_at_the_head() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let out = honest_span(&f, (1usize << dims.n_s_vars) - 2);
    assert_eq!(out.len(), 3, "R = 3");
    assert!(committed_head_run(&f, &out, &teacher_forced_ids(&f, &out)), "the honest span");
}

/// **A MOVED RESPONSE TOKEN IS REFUSED AT EVERY CLAIMED POSITION.** On the
/// plaintext arm `response_argmax_is` catches this by decoding the row; here
/// nothing decodes anything, and the range argument is the only thing between
/// the claim and an accept.
#[test]
fn the_committed_arm_refuses_a_moved_response_token_at_every_position() {
    let dims = head_dims();
    let vocab = 1usize << dims.n_vocab_vars;
    for i in 0..3usize {
        // A FRESH FIXTURE PER CASE: `K_MAX_OPENINGS` is 6 and each case proves
        // twice against the same `W_unemb` otherwise.
        let f = hfx::fixture(dims, i as u64 + 1);
        let honest = honest_span(&f, (1usize << dims.n_s_vars) - 2);
        let ids = teacher_forced_ids(&f, &honest);
        let mut evil = honest.clone();
        evil.response[i] = (evil.response[i] + 1) % vocab;
        // The ids stay the HONEST ones, so (T2) has nothing to say about index
        // `i`'s own token unless `i` is teacher-forced; what must refuse this is
        // (T1), i.e. the range argument.
        assert!(
            !committed_head_run(&f, &evil, &ids),
            "a non-argmax token at claimed index {i} was ACCEPTED on the committed arm"
        );
    }
}

/// **TEACHER FORCING IS STILL CHECKED AT EVERY CLAIMED POSITION.** (T2) reads
/// the ids and not the rows, so the arm should not touch it — which is exactly
/// why it is re-measured: "should not" is not a gate.
#[test]
fn the_committed_arm_still_checks_teacher_forcing_at_every_position() {
    let dims = head_dims();
    let vocab = 1usize << dims.n_vocab_vars;
    let f0 = hfx::fixture(dims, 0);
    let out = honest_span(&f0, (1usize << dims.n_s_vars) - 2);
    assert!(
        committed_head_run(&f0, &out, &teacher_forced_ids(&f0, &out)),
        "CONTROL: a consistently teacher-forced span must verify on the committed arm"
    );
    for i in 0..out.len() - 1 {
        let f = hfx::fixture(dims, 0);
        let mut bad = teacher_forced_ids(&f, &out);
        let p1 = out.pos(i) + 1;
        bad[p1] = (bad[p1] + 1) % vocab;
        assert_ne!(bad[p1], out.response[i], "the fixture's vocabulary must have room to move");
        assert!(
            !committed_head_run(&f, &out, &bad),
            "(T2) is not checked at claimed index {i} on the committed arm"
        );
    }
}

/// **THE TIE STILL BREAKS TO THE LOWEST INDEX — AS A RANGE STATEMENT.**
///
/// `d[i][v] = c_i − M[i][v] − [v < t_i] ≥ 0` is first-max-wins spelled as an
/// inequality: at a tie the LOWER index gives `d = 0` at the higher one and the
/// HIGHER index gives `d = −1` at the lower one, which no limb decomposition
/// represents. Measured on the ALGEBRA (`concat_message`'s own differences) and
/// not through a proof, because the head fixtures build their logits from a
/// GEMM and cannot be made to tie — the same reason
/// `a_tie_at_every_claimed_position_breaks_to_the_lowest_index_on_both_sides`
/// builds its rows by hand.
#[test]
fn the_committed_arm_breaks_a_tie_to_the_lowest_index_at_every_position() {
    let (nv, vocab, r) = (3usize, 8usize, 4usize);
    let scales: Vec<B> = (0..r)
        .map(|i| crate::wide::fixed_point_to_field::<B>(false, (i as u64 % 3) + 1, 6))
        .collect();
    let mut rows = vec![B::from(0u64); r * vocab];
    for i in 0..r {
        for v in 0..vocab {
            rows[i * vocab + v] =
                B::from(if v == i || v == i + 2 { 9u64 } else { 1u64 }) * scales[i];
        }
    }
    let d = clr::LogitRowDims { n_vocab_vars: nv, n_r_vars: clr::n_row_idx_vars(r), n_pad_vars: 0 };
    let n = d.slot_len();
    let low = |i: usize, v: usize| i * vocab + v;
    // THE FIRST MAXIMUM: every difference is a legal limb decomposition, so the
    // lookup has something to prove.
    let first: Vec<usize> = (0..r).collect();
    let (msg, max) = clr::concat_message(&rows, &scales, 0, &first, d).expect("decodes");
    for i in 0..r {
        assert_eq!(max[i], B::from(9u64), "the tied maximum is 9 at row {i}");
        for v in 0..vocab {
            let mut acc = 0u64;
            for j in 0..clr::LOGIT_LIMBS {
                let (_, l) = crate::wide::decompose_exact_dyadic::<B>(
                    msg[(clr::SLOT_LIMB0 + j) * n + low(i, v)], 0, 64,
                )
                .expect("a limb");
                acc += l << (clr::LOGIT_LIMB_BITS * j as u32);
            }
            let want = 9i128 - if v == i || v == i + 2 { 9 } else { 1 } - i128::from(v < i);
            assert_eq!(acc as i128, want, "row {i}, v {v}");
            assert!(want >= 0, "the FIRST maximum leaves every difference non-negative");
        }
    }
    // THE SECOND MAXIMUM, at each position in turn: the difference at the lower
    // tied index is `-1`, which is `p-1` in the field and past the bound — no
    // limb decomposition of it exists, so the reconstruction at ξ cannot hold.
    for i in 0..r {
        let mut evil = first.clone();
        evil[i] = i + 2;
        let c = 9i128;
        let at_lower = c - 9 - 1;
        assert_eq!(at_lower, -1, "claiming index {} makes index {i}'s difference -1", i + 2);
        let (msg2, _) = clr::concat_message(&rows, &scales, 0, &evil, d).expect("still builds");
        let mut acc = 0i128;
        for j in 0..clr::LOGIT_LIMBS {
            let (_, l) = crate::wide::decompose_exact_dyadic::<B>(
                msg2[(clr::SLOT_LIMB0 + j) * n + low(i, i)], 0, 64,
            )
            .expect("a limb");
            acc += (l as i128) << (clr::LOGIT_LIMB_BITS * j as u32);
        }
        assert_ne!(acc, at_lower, "a negative difference has no limb decomposition");
        assert!(acc >= 0 && acc < 1i128 << clr::LOGIT_DIFF_BITS, "…it wraps into the range");
    }
}

/// **THE ARM, THROUGH THE WHOLE MODEL AND THE AUDITOR BOUNDARY, AT `R = 5`.**
///
/// The head gates above run the head alone. This is the product shape: a real
/// whole-response proof, verified in process AND at the boundary, with the
/// rows gone and the census still totalling the wire.
#[test]
fn the_committed_logit_row_arm_proves_a_whole_response() {
    use zkml_reduction::proof_wire::{census, proof_to_bytes};
    let (ids, _resp) = greedy_span(PROMPT_LEN);
    let _arm = CommittedLogitRowOverride::on(true);
    let f = varied_base().with_ids(&ids, PROMPT_LEN);
    let out = f.prove();
    let r = out.out.len();
    assert_eq!(r, 5, "R = 5");
    assert!(out.verified, "an honest whole-response proof must verify on the committed arm");
    assert!(out.proof.head.logit_rows.is_empty(), "the R rows must leave the wire");
    let lr = out.proof.head.logit_rows_c.as_ref().expect("the arm's section");
    assert_eq!(lr.max.len(), r, "one declared maximum per claimed position");
    // …and the boundary, which is the auditor's own path.
    let stmt = f.statement(&out);
    assert!(stmt.shape_ok());
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "the committed whole-response proof must verify at the boundary"
    );
    let c = census(&out.proof);
    assert_eq!(c.total, proof_to_bytes(&out.proof).len(), "the census must total the WIRE");
    assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
    eprintln!(
        "[M] committed logit row R={r}: total {} B | logit_rows bucket {} B | lookup_perm {} B",
        c.total, c.logit_rows, c.lookup_perm
    );
}

/// **A MOVED RESPONSE TOKEN IS REFUSED THROUGH THE WHOLE MODEL** — the head
/// gate's twin at the boundary, where the statement carries the claim.
#[test]
fn the_committed_arm_refuses_a_moved_response_token_at_the_boundary() {
    let (ids, _resp) = greedy_span(PROMPT_LEN);
    let _arm = CommittedLogitRowOverride::on(true);
    let f = varied_base().with_ids(&ids, PROMPT_LEN);
    let out = f.prove();
    let mut stmt = f.statement(&out);
    let vocab = 1usize << out.hdims.n_vocab_vars;
    for i in 0..stmt.response.len() {
        let mut evil = stmt.clone();
        evil.response[i] = ((evil.response[i] as usize + 1) % vocab) as u32;
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&evil, &out.proof),
            "a moved response token at claimed index {i} was ACCEPTED"
        );
    }
    stmt.response = out.out.response.iter().map(|&t| t as u32).collect();
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "CONTROL: the honest claim still verifies"
    );
}

/// **A SHORTER SPAN OVER THE SAME RUN STILL VERIFIES ON THE ARM.** The arm
/// commits `R` rows, and `R` is the statement's — a shorter span is a smaller
/// commitment, not a refusal. (`a_shorter_span_over_the_same_run_verifies...`
/// is the plaintext twin; the expectation is still what refuses it.)
#[test]
fn a_shorter_span_verifies_on_the_committed_arm_too() {
    let (ids, full) = greedy_span(PROMPT_LEN);
    let _arm = CommittedLogitRowOverride::on(true);
    let f4 = varied_base().with_ids(&ids, PROMPT_LEN + 1);
    let out4 = f4.prove();
    let s4 = f4.statement(&out4);
    assert_eq!(s4.response.len(), full.len() - 1, "R shrinks with the span");
    assert!(
        crate::verifier_boundary::verify_sound_inference(&s4, &out4.proof),
        "a shorter contiguous span is an honest claim on the committed arm too"
    );
}

/// **AN EOS-STOPPED SPAN ON THE COMMITTED ARM.** `wire::VERSION` 29.
///
/// The twin above shortens the span by starting LATER, so it still reaches the
/// window end. This one stops EARLY, which is the case the arm's arithmetic
/// could plausibly get wrong: the commitment's `n_r_vars` is `ceil(log2 R)`,
/// the rho-fold's `geom_point` runs over `2^n_r_vars` rows with rows `i >= R`
/// zero, and the batch is `R + 5` claims. All three are functions of `R =
/// response.len()`, which is what the v27 relaxation already made them — so
/// this gate is here to say MEASURED rather than "by inspection".
#[test]
fn an_eos_stopped_span_verifies_on_the_committed_logit_row_arm_too() {
    let _arm = CommittedLogitRowOverride::on(true);
    let (_ids, full) = greedy_span(PROMPT_LEN);
    let eos = full[full.len() / 2];
    let stop = full.iter().position(|t| *t == eos).expect("it came from the response");
    let (out, _streamed) = varied_base().prove_generating_eos(PROMPT_LEN, &[eos]);
    assert_eq!(out.out.response, full[..=stop], "the arm's prover stops at the first EOS too");
    assert!(out.verified, "the EOS-stopped committed proof must verify in process");
    let f = varied_base().with_ids(&out.token_ids, PROMPT_LEN);
    let stmt = f.statement(&out);
    assert_eq!(stmt.eos_ids, vec![eos as u32], "the statement carries the public set");
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "an EOS-stopped span must verify on the committed logit-row arm — R' = |response| is \
         what the commitment, the rho-fold and the R+5 batch are all built over"
    );
    // …and the stop rule is still a REFUSAL here, not just an acceptance.
    let mut unlicensed = stmt.clone();
    unlicensed.eos_ids.clear();
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&unlicensed, &out.proof),
        "the same short span with the licence removed must be REFUSED on the arm too"
    );
}

/// **THE FOUR STATEMENT MUTATIONS AND THE PERTURBED-ROW CASE, ON THE ARM.**
///
/// `resident::model::sound::tests::a_moved_response_a_moved_prompt_length_or_a_moved_row_is_refused`
/// is the plaintext original. Three of its five cases carry over unchanged
/// (they move the STATEMENT, which the arm does not touch); the fourth — a
/// PERTURBED REVEALED ROW — is not expressible here, because there is no row
/// on the wire to perturb. Its committed successor is to move each scalar the
/// arm publishes in the row's place: the declared maximum, the ρ-fold
/// evaluation and the reconstruction evaluation. All three are pinned by the
/// one batch and the one opening, and moving any of them must refuse.
#[test]
fn every_statement_mutation_and_every_published_scalar_is_refused_on_the_committed_arm() {
    let (ids, _resp) = greedy_span(PROMPT_LEN);
    let _arm = CommittedLogitRowOverride::on(true);
    let f = varied_base().with_ids(&ids, PROMPT_LEN);
    let mut out = f.prove();
    let stmt = f.statement(&out);
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "the honest committed proof must verify before each forgery is measured against it"
    );
    let vocab = f.dims.vocab() as u32;

    type Stmt = SoundInferenceStatement;
    let cases: [(&str, fn(&mut Stmt, u32)); 4] = [
        ("one response token", |s, v| s.response[0] = (s.response[0] + 1) % v),
        // The LAST claimed position has no successor to teacher-force against,
        // so on this arm the RANGE ARGUMENT is the only thing that can catch it.
        ("the last response token", |s, v| {
            let n = s.response.len();
            s.response[n - 1] = (s.response[n - 1] + 1) % v
        }),
        ("prompt_len one lower", |s, _| {
            s.prompt_len -= 1;
            s.response.insert(0, 0)
        }),
        ("prompt_len one higher", |s, _| {
            s.prompt_len += 1;
            s.response.remove(0);
        }),
    ];
    for (what, mutate) in cases {
        let mut bad = stmt.clone();
        mutate(&mut bad, vocab);
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "{what} must be REFUSED on the committed arm"
        );
    }

    // THE THREE SCALARS THAT STAND WHERE THE ROWS STOOD.
    let one = E::from(1u64);
    for what in ["the declared maximum", "the rho-fold evaluation", "the xi evaluation"] {
        let lr = out.proof.head.logit_rows_c.as_mut().expect("the arm's section");
        match what {
            "the declared maximum" => lr.max[0] += B::from(1u64),
            "the rho-fold evaluation" => lr.rho_at += one,
            _ => lr.xi_at += one,
        }
        let accepted = crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof);
        let lr = out.proof.head.logit_rows_c.as_mut().expect("the arm's section");
        match what {
            "the declared maximum" => lr.max[0] -= B::from(1u64),
            "the rho-fold evaluation" => lr.rho_at -= one,
            _ => lr.xi_at -= one,
        }
        assert!(!accepted, "a moved {what} must be REFUSED");
    }
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof),
        "CONTROL: every scalar restored, the proof verifies again — so the refusals above are \
         of the mutation and not of the restore"
    );
}

// =======================================================================
// THE EOS STOP — `wire::VERSION` 29
// =======================================================================

/// **ATTACK A — TRUNCATION AT WILL.**
///
/// v27 relaxed the plan's `R = seq - prompt_len + 1` to `R <=`, and
/// [`a_shorter_span_over_the_same_run_verifies_and_only_the_expectation_refuses_it`]
/// recorded that the only thing refusing a short span was the auditor's
/// expectation. That is a real freedom: a prover that dislikes what its own
/// model says next truncates one position before it, and every surviving claim
/// is TRUE. What is lost is the answer — "the model said X" becomes "the model
/// said the first few tokens of X".
///
/// The EOS stop makes truncation a claim someone pinned. This gate is the
/// three-way version, all on ONE honest run:
///
/// * the FILLED span verifies (control);
/// * the same span with its last position dropped is REFUSED — nothing else
///   moved, so the stop rule is what refused it;
/// * the same truncated span with its last token in the PUBLIC `eos_ids`
///   verifies again — the MUTATION CONTROL, which is what says the refusal was
///   the rule and not arity, Fiat-Shamir or luck.
#[test]
fn a_span_that_stops_short_is_refused_unless_its_last_token_is_in_the_public_eos_set() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let s = 1usize << dims.n_s_vars;
    let pcs = LigeroPcs { queries: 40 };
    let full = honest_span(&f, s - 3);
    assert!(full.len() >= 3, "the gate needs a span it can truncate and still have R > 1");
    let ids = teacher_forced_ids(&f, &full);

    // ONE honest prover, driven by whatever claim it is handed: the proof is
    // built FOR the claim, so each case below is an honest prover making that
    // exact claim rather than a mutation of somebody else's proof.
    let run = |out: &OutputClaim| -> bool {
        let (o, _p) = hfx::prove_with_ids(&f, None, Some(out.clone()), Some(ids.clone()));
        let mut vt = Transcript::new(b"sound-head");
        verify_resident_head_sound(
            &pcs, dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
            hfx::fx_w_frac(&f), &ids, out, o.logits_value, &o.proof, &mut vt,
        )
        .is_some()
    };
    assert!(run(&full), "CONTROL: a span that fills the window verifies");

    let mut cut = full.clone();
    cut.response.pop();
    assert_eq!(cut.prompt_len - 1 + cut.len() + 1, s, "the cut span stops one short of the end");
    // Since hardening-0923 (A16) the head PROVER screens the stop rule itself,
    // so the cut span never reaches a verifier: the refusal is the prover's
    // panic, by name. The verifier-side half of this refusal is exercised by
    // the out-of-process test, where a hostile FILE carries the short span.
    let cut_for_prover = cut.clone();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&cut_for_prover)));
    match refused {
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(
                msg.contains("INADMISSIBLE CLAIM (span_ends_legally)"),
                "the cut span was refused for a reason other than the stop rule: {msg}"
            );
        }
        Ok(verified) => assert!(
            !verified,
            "A SPAN THAT STOPS BEFORE THE WINDOW END VERIFIED WITH AN EMPTY EOS SET. The prover can \
             truncate one position before any continuation it dislikes and every surviving claim is \
             still true — which is `whole-response-redteam.md` attack A, and the whole reason the \
             stop rule exists."
        ),
    }

    let mut licensed = cut.clone();
    licensed.eos_ids = vec![*cut.response.last().expect("R >= 1")];
    assert!(
        run(&licensed),
        "MUTATION CONTROL: with exactly that stop token in the PUBLIC set the same short span \
         must verify. If it does not, the refusal above was arity or Fiat-Shamir and this gate \
         establishes nothing about the stop rule."
    );

    // …AND THE SET IS NOT A LICENCE TO OVERRUN: a span past the window end is
    // refused whatever `eos_ids` says. Not expressible HERE, because the head
    // PROVER asserts on an out-of-range claim before a verifier could see it —
    // it is a statement the auditor screens, and it is the fourth case of
    // `the_stop_rule_screen_and_the_reduction_agree_on_every_span`.
}

/// **ATTACK B — CLAIM AN EOS THE ROW DID NOT PRODUCE.**
///
/// The stop rule reads `response.last()`, i.e. a token the prover WRITES. If
/// nothing else held, a prover would stop wherever it liked and simply declare
/// that position's token to be `<|eot_id|>`.
///
/// What stops it is (T1), which was already there: every claimed token must be
/// the first-maximum argmax of its own revealed row. This gate shows that by
/// name — the lie is refused, and with the index tie SWITCHED OFF
/// (`check_argmax = false`, the same control
/// [`a_row_set_forged_against_a_known_rho_and_r_v_survives_the_fold_and_is_still_refused`]
/// uses) the very same proof VERIFIES. So (T1) is what caught it, and the stop
/// rule adds no new trust in a prover-written token.
#[test]
fn claiming_an_eos_at_a_position_whose_argmax_is_not_eos_is_refused_by_the_index_tie() {
    let dims = head_dims();
    let f = hfx::fixture(dims, 0);
    let (s, vocab) = (1usize << dims.n_s_vars, 1usize << dims.n_vocab_vars);
    let pcs = LigeroPcs { queries: 40 };
    let full = honest_span(&f, s - 3);
    let ids = teacher_forced_ids(&f, &full);

    // The truncated span, with its LAST claimed token replaced by a token that
    // is NOT that row's argmax — and that same invented token declared EOS, so
    // the stop rule is satisfied and only (T1) is left standing.
    let mut lying = full.clone();
    lying.response.pop();
    let honest_last = lying.response.pop().expect("R >= 2");
    let fake = (honest_last + 1) % vocab;
    assert_ne!(fake, honest_last, "the fixture's vocabulary must have room to move");
    lying.response.push(fake);
    lying.eos_ids = vec![fake];

    let (o, _p) = hfx::prove_with_ids(&f, None, Some(lying.clone()), Some(ids.clone()));
    let check = |argmax: bool| -> bool {
        let mut vt = Transcript::new(b"sound-head");
        verify_resident_head_sound_inner(
            &pcs, dims, &[&f.x0_c, &f.w_c], &f.w_c, &f.rf, None, hfx::FX_X_FINAL_FRAC,
            hfx::fx_w_frac(&f), &ids, &lying, o.logits_value, &o.proof, &mut vt, argmax,
        )
        .is_some()
    };
    assert!(
        !check(true),
        "A DECLARED EOS THAT IS NOT THE ROW'S ARGMAX VERIFIED. The stop rule would then let a \
         prover end the answer at any position it liked by naming the token."
    );
    assert!(
        check(false),
        "MUTATION CONTROL: with the index tie off the same proof must VERIFY, or the refusal \
         above was something other than (T1) and the attribution in the doc is wrong."
    );
}

/// **ATTACK C — AN EXPECTATION THAT LICENSED A DIFFERENT SET.**
///
/// The rule is evaluated against the STATEMENT's `eos_ids`, and the statement is
/// the prover's. So an auditor that does not pin the set has pinned nothing: the
/// prover writes down whichever token it wanted to stop on. `eos_ids` is
/// therefore in [`ModelExpectation`] and compared by equality, exactly like
/// `response`, and the refusal NAMES the field.
#[test]
fn an_expectation_that_pins_a_different_eos_set_refuses_by_name() {
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    let e = expectation_of(&stmt);
    assert_eq!(e.check(&stmt), Ok(()), "CONTROL: the expectation accepts the run it derived from");
    assert!(stmt.eos_ids.is_empty(), "the product fixture fills the window, so the set is empty");

    for (what, set) in [
        ("a set the auditor never allowed", vec![stmt.response[0]]),
        ("an extra token appended to the set", vec![stmt.response[0], 7]),
    ] {
        let mut pinned = e.clone();
        pinned.eos_ids = set.clone();
        let msg = pinned.check(&stmt).expect_err("{what} must be REFUSED");
        assert!(
            msg.contains("eos_ids"),
            "{what}: the refusal must NAME the field, got {msg:?}"
        );
        // …and the other direction: the PROVER naming a set the auditor did not.
        let mut hostile = stmt.clone();
        hostile.eos_ids = set;
        let msg = e.check(&hostile).expect_err("a prover-chosen set must be REFUSED");
        assert!(msg.contains("eos_ids"), "the refusal must NAME the field, got {msg:?}");
    }
}

/// **ATTACK D — THE SCREEN AND THE BOUNDARY AGREE ABOUT THE STOP RULE.**
///
/// `SoundInferenceStatement::shape_ok` and
/// `resident::head::sound::OutputClaim::span_ends_legally` are the SAME rule
/// written twice, at the auditor's pre-arithmetic screen and in the body both
/// paths reach. A screen that refuses what the verifier would accept is one
/// refactor from being skipped; a screen that ACCEPTS what the verifier refuses
/// is worse, because it is the auditor's only cheap answer. Both directions,
/// over the whole small surface.
#[test]
fn the_stop_rule_screen_and_the_reduction_agree_on_every_span() {
    let (f, out) = span_fixture();
    let stmt = f.statement(&out);
    assert!(stmt.shape_ok() && crate::verifier_boundary::verify_sound_inference(&stmt, &out.proof));
    let vocab = 1u32 << stmt.dims.n_vocab_vars;

    type Mut = fn(&mut SoundInferenceStatement);
    let cases: [(&str, Mut); 4] = [
        // Truncated, unlicensed.
        ("a short span with an empty eos set", |s| {
            s.response.pop();
        }),
        // Truncated, and the set names something that is NOT the last token.
        ("a short span whose last token is not in the set", |s| {
            let keep = s.response[0];
            s.response.pop();
            s.eos_ids = vec![(keep + 1) % (1u32 << s.dims.n_vocab_vars)];
            if s.eos_ids[0] == *s.response.last().expect("R >= 1") {
                s.eos_ids = vec![(s.eos_ids[0] + 1) % (1u32 << s.dims.n_vocab_vars)];
            }
        }),
        // A set entry past the vocabulary — it indexes nothing and must not be
        // shifted into a comparison.
        ("an eos id past the vocabulary", |s| {
            s.eos_ids = vec![1u32 << s.dims.n_vocab_vars];
        }),
        // Longer than the window, with the set set. The stop rule shortens a
        // span; it never lengthens one.
        ("a span past the window end, eos set", |s| {
            let seq = 1usize << s.dims.n_s_vars;
            while (s.prompt_len as usize) - 1 + s.response.len() <= seq {
                s.response.push(0);
            }
            s.eos_ids = vec![0];
        }),
    ];
    for (what, m) in cases {
        let mut bad = stmt.clone();
        m(&mut bad);
        assert!(!bad.shape_ok(), "{what} must be refused by shape_ok");
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bad, &out.proof),
            "{what} must be refused by the boundary too"
        );
    }
    let _ = vocab;
}
