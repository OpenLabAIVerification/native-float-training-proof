//! End-to-end gates on the 2-position committed wide-exp.
//!
//! Three things are gated here and they are the three the design rests on:
//!
//! 1. **Bit-identity.** The committed `e` column is elementwise the reveal
//!    path's own `exp_at(tables, rho, masked)` — same witness, same numbers.
//! 2. **Completeness at the top of the DERIVED range.** A prover whose
//!    residuals sit just under `2^rho_span_bits` still proves. That is the
//!    property deriving the bound buys and measuring it would have thrown away.
//! 3. **Soundness.** The `causal_attained` forgery, a tampered denominator and
//!    a forged mask column are each refused.

use super::*;
use crate::goldilocks::{ext_coords, lift, Goldilocks as B, EXT_DEGREE};
use crate::stark::wide_exp_ext::is_masked;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::wide::fixed_point_to_field;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{Field, Zero};

/// The small-but-structurally-real config the verifier-side gates use.
pub(crate) const CFG: WideExpConfig =
    WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

/// `n_dim_vars = 0`, the narrowest reachable-score bound, so the derived span is
/// 25 bits and the high position 17 — small enough for a unit-test range table.
pub(crate) fn params(nrv: usize, ncv: usize, mask: Option<usize>) -> WexpParams {
    WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: 0, cfg: CFG }
}

fn xs(seed: u64) -> impl FnMut() -> u64 {
    let mut st = seed | 1;
    move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    }
}

/// An honest `(s_max, rho)` pair, built exactly as the reveal path builds it:
/// per-row max over the CAUSAL keys, `rho` the residual against the RAW score.
/// `big` puts the non-attained residuals at the top of the derived range.
fn witness(p: &WexpParams, seed: u64, big: bool) -> (Vec<B>, Vec<i64>) {
    let (rows, cols) = (p.rows(), p.cols());
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let mut r = xs(seed);
    let mut s_max = Vec::with_capacity(rows);
    let mut rho = vec![0i64; rows * cols];
    for row in 0..rows {
        // Raw scores, and the causal max among them.
        let raw: Vec<i64> = (0..cols)
            .map(|c| {
                if big {
                    // Residuals just under the derived span, both signs.
                    let d = ((1i64 << span) - 1 - (r() % 8) as i64) * if c % 3 == 0 { -1 } else { 1 };
                    d / 2
                } else {
                    (r() % (1 << (p.cfg.frac_bits + 4))) as i64 - (1 << (p.cfg.frac_bits + 3))
                }
            })
            .collect();
        let causal: Vec<i64> = (0..cols)
            .filter(|&c| !is_masked(p.mask, row, c))
            .map(|c| raw[c])
            .collect();
        let m = *causal.iter().max().expect("every row has a causal key");
        s_max.push(fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), p.cfg.frac_bits));
        for c in 0..cols {
            rho[row * cols + c] = m - raw[c];
        }
    }
    (s_max, rho)
}

/// The reveal path's exp matrix on the same witness — the reference the
/// committed `e` column must equal.
fn reveal_exp(p: &WexpParams, rho: &[i64]) -> Vec<B> {
    let tables = WideExpTables::<B>::new(p.cfg);
    (0..rho.len())
        .map(|i| {
            let (r, c) = (i / p.cols(), i % p.cols());
            let m = is_masked(p.mask, r, c);
            B::from(if m { 0 } else { tables.exp_fixed_from_delta(rho[i] as u64) })
        })
        .collect()
}

fn run(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
) -> Option<(EvalClaim<E>, Vec<u128>, Vec<B>)> {
    let e_ref = reveal_exp(p, rho);
    let pt: Vec<E> = (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { point: pt, value: eval_base_at_ext(&e_ref, &{
        let v: Vec<E> = (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
        v
    }) };
    let mut tp = Transcript::new(b"cwexp-test");
    let (claim, d_int, proof) =
        prove_committed_wide_exp(p, tab, s_max, rho, &exp_claim, &mut tp, false)?;
    let mut tv = Transcript::new(b"cwexp-test");
    let (vclaim, vd) = verify_committed_wide_exp(p, tab, &exp_claim, &mut tv, &proof, false)?;
    assert_eq!(claim.point, vclaim.point, "prover and verifier must agree on the emitted point");
    assert_eq!(claim.value, vclaim.value, "…and on its value");
    assert_eq!(d_int, vd);
    Some((claim, d_int, e_ref))
}

/// **THE PRIMARY GATE: the exp vector does not move.** The committed `e` column
/// is the reveal path's own exp, element for element, and the emitted scaled
/// claim is the reveal path's own reconstruction.
#[test]
fn the_committed_block_carries_the_reveal_paths_exp_and_scaled() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x5eed, false);

    // (a) the witness's `e` column IS the reveal path's exp matrix.
    let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest witness");
    let e_ref = reveal_exp(&p, &rho);
    assert_eq!(wit.cols[C_E], e_ref, "the committed exp column moved");
    assert!(e_ref.iter().any(|e| !e.is_zero()), "fixture: some position must weigh");

    // (b) the argument verifies, and its scaled claim is the masked scaled matrix.
    let (claim, d_int, _) = run(&p, &tab, &s_max, &rho).expect("the honest block verifies");
    let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
    let off = crate::stark::wide_exp_ext::mask_offset();
    let scaled: Vec<B> = (0..rho.len())
        .map(|i| {
            let (r, c) = (i / p.cols(), i % p.cols());
            let v = s_max[r] - crate::stark::wide_exp_ext::signed_field(rho[i]) * inv;
            if is_masked(p.mask, r, c) { v - off } else { v }
        })
        .collect();
    assert_eq!(claim.value, eval_base_at_ext(&scaled, &claim.point), "the scaled claim moved");

    // (c) the denominators are the reveal path's row sums.
    for r in 0..p.rows() {
        let want: u128 = e_ref[r * p.cols()..(r + 1) * p.cols()]
            .iter()
            .map(|&e| u128::from(crate::committed_cast_lean::centered_for_test(e) as u64))
            .sum();
        assert_eq!(d_int[r], want, "denominator row {r}");
    }
}

/// The unmasked door (`mask: None`) — the LM-head/CE and decode shape.
#[test]
fn the_unmasked_block_verifies() {
    let p = params(2, 2, None);
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xC0FFEE, false);
    run(&p, &tab, &s_max, &rho).expect("the unmasked block verifies");
}

/// **THE COMPLETENESS GATE — the whole reason the bounds are DERIVED.**
///
/// Every non-attained residual sits within 8 of `2^rho_span_bits`, i.e. at the
/// very top of the range the derivation admits and ~2^26 above anything the
/// production census has ever measured. A table sized from the measured 16-bit
/// residual would refuse this prover with no fallback; this one proves.
#[test]
fn a_prover_at_the_top_of_the_derived_range_still_proves() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xB16, true);
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let reach = rho.iter().map(|&v| v.unsigned_abs()).max().unwrap();
    assert!(
        reach >= (1u64 << (span - 2)),
        "fixture: the residuals must actually reach the top of the derived range ({reach} vs 2^{span})"
    );
    run(&p, &tab, &s_max, &rho).expect("a prover at the top of the derived range must prove");
}

/// **THE `causal_attained` FORGERY, against the committed form.** Point the
/// attained index at an above-diagonal key and restate the row against it: the
/// scaled matrix is bit-identical, so nothing downstream sees it, and the whole
/// row's causal keys underflow out of the softmax. `att·mm = 0` is what refuses
/// it — and here the refusal is at WITNESS BUILD, because a prover that wants
/// the forgery cannot produce a satisfying `att` column at all.
#[test]
fn a_masked_key_cannot_be_the_attained_max() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (mut s_max, mut rho) = witness(&p, 0x5eed, false);
    // Row 0's masked key `c = 5` (5 > 4 + 0): shift the row so its residual is 0.
    let row = 0usize;
    let target = 5usize;
    assert!(is_masked(p.mask, row, target), "fixture: the target must be masked");
    let shift = rho[row * p.cols() + target];
    assert!(shift != 0, "fixture: the masked key must not already be the max");
    let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
    s_max[row] -= crate::stark::wide_exp_ext::signed_field(shift) * inv;
    for c in 0..p.cols() {
        rho[row * p.cols() + c] -= shift;
    }
    assert_eq!(rho[row * p.cols() + target], 0);
    assert!(
        (0..p.cols()).all(|c| is_masked(p.mask, row, c) || rho[row * p.cols() + c] != 0),
        "fixture: the forgery must leave NO causal zero in the row"
    );
    assert!(
        build_witness(&p, &tab, &s_max, &rho).is_none(),
        "a row whose only zero residual is at a MASKED key must not be witnessable"
    );
}

/// **THE `denom` CHANNEL, EXECUTED.** `docs/findings/complete-commitment.md`
/// §2c flagged this as "available and not implemented here"; it is implemented
/// here, because the question of whether `denom` is a privacy item or merely a
/// size item turns on it and two agents have answered it from a doc comment.
///
/// `s_max` is committed as of `wire::VERSION` 11, so the row-0 exact-score
/// channel is closed. **The `denom` channel does not go through `s_max` and is
/// therefore untouched by that closure.** On the diagonal block
/// (`mask = Some(0)`) block-local row `r` has exactly `r + 1` causal keys, so:
///
/// * row 0 has ONE, its residual is `0` by construction, and `denom[0] = T(0)`
///   is a public constant carrying nothing — the exact mirror of why `s_max[0]`
///   *was* the leak;
/// * row 1 has TWO. One of them attains `s_max[1]` and contributes the public
///   `T(0)`, so `denom[1] − T(0) = T(δ)` and `T` is [`TabExp::t`] — a PUBLIC
///   table of `2^live_bits` entries, invertible by scanning it.
///
/// **The doc's claim that this "inverts to the exact score difference" is true
/// only over the table's INJECTIVE PREFIX, and this test measures where that
/// ends.** `T` is a fixed-point exponential truncated at `out_frac_bits`, so it
/// saturates: past the point where `exp(−δ/2^frac) < 2^−out_frac` every residual
/// maps to the same value and the inversion returns the whole tail. Inside the
/// prefix the recovery is UNIQUE and bit-exact — one exact bilinear equation in
/// `Wq`, `Wk` per block per proof, the same kind and the same `O(1)` rate as the
/// `s_max` entry PR #48 closed, a score DIFFERENCE instead of a score. Outside
/// it the leak degrades to "row 1's second key is negligible", which is still
/// an exact one-sided constraint but not an equation.
///
/// The general form holds at EVERY row and does not saturate: the largest exp
/// numerator in a row is always `T(0)`, so the published `denom[r]` is exactly
/// `T(0) / max_c softmax[r,c]` — the vector is the per-row maximum attention
/// weight, bit-exact, `S` of them per head per proof.
///
/// Scale-independent: nothing here depends on the block being small. At the
/// reference shape every diagonal block still has a two-causal-key row, the
/// injective prefix is a function of `cfg` alone, and the per-row
/// max-attention-weight statement is per row at any `S`.
#[test]
fn denom_hands_over_one_exact_score_difference_per_block_per_proof() {
    let p = params(2, 2, Some(0)); // the diagonal block: row r has r+1 causal keys
    let tab = TabExp::new(CFG).unwrap();
    let cols = p.cols();

    // Where the PUBLIC table stops being injective — the first residual whose
    // exp value is not unique in the WHOLE table, which is what decides unique
    // recovery. Public knowledge: a function of `cfg`, so the attacker has it
    // too. ponytail: O(n²) over a 512-entry table, once.
    let inj = (0..tab.t.len())
        .find(|&d| tab.t.iter().filter(|&&v| v == tab.t[d]).count() > 1)
        .expect("the table saturates");

    // (c) THE GENERAL FORM, on the random honest witness: the largest numerator
    // in every row is `T(0)`, so `denom[r] = T(0)/max_c softmax[r,c]` exactly.
    let (s_max, rho) = witness(&p, 0xDE, false);
    let e_ref = reveal_exp(&p, &rho);
    for r in 0..p.rows() {
        let row_max = e_ref[r * cols..(r + 1) * cols]
            .iter()
            .map(|&e| crate::committed_cast_lean::centered_for_test(e) as u64)
            .max()
            .unwrap();
        assert_eq!(row_max, tab.t[0], "row {r}: the attained key's numerator is T(0)");
    }

    // (a)/(b) THE ROW-1 INVERSION, over a controlled score difference. Rewriting
    // row 1's two causal residuals is still an honest witness — it is the
    // residual some `Q·Kᵀ` produced — and it is the only way to put the
    // difference on a chosen side of the saturation point.
    let mut recovered = 0usize;
    for &truth in &[1i64, 7, (inj as i64) / 2, inj as i64 - 1, inj as i64 + 64] {
        let mut rho = rho.clone();
        rho[cols] = 0;
        rho[cols + 1] = truth;
        let (_claim, d_int, _) =
            run(&p, &tab, &s_max, &rho).expect("the honest block verifies");

        // Row 0 carries NOTHING: it is the public constant. The channel is not
        // the row-0 mirror of the `s_max` one.
        assert_eq!(d_int[0], u128::from(tab.t[0]), "denom[0] must be exactly T(0)");

        // The attacker's whole cost: scan the public table for the residue.
        let target = d_int[1] - u128::from(tab.t[0]);
        let hits: Vec<u64> = (0..tab.t.len())
            .filter(|&d| u128::from(tab.t[d]) == target)
            .map(|d| d as u64)
            .collect();
        assert!(
            hits.contains(&(truth as u64)),
            "delta {truth}: the public-table inversion must contain the true difference"
        );
        if (truth as usize) < inj {
            assert_eq!(
                hits,
                vec![truth as u64],
                "delta {truth} is inside the injective prefix: the recovery must be UNIQUE"
            );
            recovered += 1;
        } else {
            assert!(hits.len() > 1, "delta {truth} is past saturation: expected a tail");
        }
    }
    assert_eq!(recovered, 4, "four of the five deltas sit inside the injective prefix");

    // ===================================================================
    // THE SHAPE QUESTION, AND IT INVERTS. The prefix is a function of `cfg`
    // alone, not of `S`, and the condition it encodes is scale-free:
    // `T(δ) = 2^out_frac·exp(−δ/2^frac)` separates consecutive residuals only
    // while `|dT/dδ| = T/2^frac ≥ 1`, i.e. while `T(δ) ≥ 2^frac_bits`. Since
    // `T ≤ T(0) = 2^out_frac_bits`, the table is injective ANYWHERE only when
    // `out_frac_bits > frac_bits`.
    //
    // The unit fixture has `6 < 8` and is injective over 95 residuals. **The
    // DEPLOYED attention config has `frac_bits = 21 > out_frac_bits = 20`, so
    // it is injective NOWHERE and the exact row-1 recovery above does not
    // survive the move to reference scale.** What survives is a
    // PRECISION-BOUNDED recovery: `denom[1] − T(0)` pins row 1's second
    // attention weight to `±2^−out_frac_bits` ABSOLUTE, i.e. ~20 bits of an
    // exact bilinear functional rather than the whole of one.
    // ===================================================================
    let pcfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6); // d_head = 64
    let ptab = WideExpTables::<B>::new(pcfg);
    let pinj = (1u64..).find(|&d| ptab.exp_fixed_from_delta(d) == ptab.exp_fixed_from_delta(d - 1));
    assert!(
        pcfg.frac_bits > pcfg.out_frac_bits,
        "the deployed config's exp OUTPUT resolution must be the coarser of the two \
         ({} vs {}); if this ever inverts, the exact row-1 channel comes back",
        pcfg.frac_bits,
        pcfg.out_frac_bits,
    );
    assert_eq!(
        pinj,
        Some(1),
        "at the deployed config the very first pair already collides: nowhere injective"
    );
    // The plateau at the top: how many distinct score differences the published
    // denominator cannot tell apart when the second key is at FULL weight.
    let plateau = (0u64..).find(|&d| ptab.exp_fixed_from_delta(d) != ptab.exp_fixed_from_delta(0));
    eprintln!(
        "[DENOM/PROD] attn_exp_cfg(6): frac_bits={} > out_frac_bits={}, so T is nowhere \
         injective — the first collision is at δ=1 and the δ=0 plateau is {plateau:?} \
         residuals wide. The EXACT row-1 score difference does NOT survive at reference \
         scale; what does is the second key's attention weight to ±2^-{} absolute.",
        pcfg.frac_bits,
        pcfg.out_frac_bits,
        pcfg.out_frac_bits,
    );
    eprintln!(
        "[DENOM] cfg frac_bits={} out_frac_bits={}: the public exp table is {} entries and \
         INJECTIVE over its first {inj}. Inside that prefix `denom[1] − T(0)` inverts to \
         row 1's exact scaled-score difference, uniquely — one exact bilinear Wq/Wk \
         equation per block per proof. Past it the inversion returns the saturated tail. \
         Unconditionally, and at every row, `denom[r] = T(0)/max_c softmax[r,c]` exactly: \
         S exact per-row maximum attention weights per head per proof.",
        p.cfg.frac_bits,
        p.cfg.out_frac_bits,
        tab.t.len(),
    );
}

/// A tampered denominator: the row slot of the zero-check ties `Σ_c e` to it, so
/// the sum-check's target moves and the proof stops verifying. This is the check
/// `exp_denominators` used to make for free by DERIVING `d` from a revealed exp
/// matrix; with the matrix committed, `d` travels and the tie is what replaces
/// it.
#[test]
fn a_tampered_denominator_is_refused() {
    let p = params(2, 2, Some(0));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xD, false);
    let e_ref = reveal_exp(&p, &rho);
    let pt: Vec<E> = (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-test");
    let (_, _, mut proof) =
        prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false).unwrap();
    proof.denom[0] += 1;
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
        "a denominator that is not the committed row sum must be refused"
    );
}

/// A forged mask column. Until v33 `mm` was committed and one closed-form
/// opening at `pt_s` tied it to the causal indicator; since #109 P6 it is not
/// committed and the verifier evaluates `block_mask_mle` itself. Zero the
/// prover's column out — which is what a prover wanting a masked key to carry
/// weight would do — and the derived mask refuses. (The CONSISTENT forgery, every
/// column rebuilt for the forged mask, is
/// `a_prover_that_unmasks_one_future_key_is_refused_by_the_derived_mask`.)
#[test]
fn a_forged_mask_column_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x11, false);
    let mut wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
    // A mask column of all zeros: every position now claims to be causal.
    for v in wit.mm.iter_mut() {
        *v = B::from(0u64);
    }
    let e_ref = reveal_exp(&p, &rho);
    let pt: Vec<E> = (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-test");
    let Some((_, _, proof)) = prove_from_witness(&p, &tab, &wit, &exp_claim, &mut tp, false) else {
        return; // the prover refused first, which is also a refusal
    };
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
        "a committed mask column that is not the public causal indicator must be refused"
    );
}

// ---------------------------------------------------------------------------
// The two DEGREE-1 slots, discharged by opening
// ---------------------------------------------------------------------------

/// Replay the verifier's transcript prefix up to the squeeze of `ν`.
///
/// The discharged slots enter the sum-check's TARGET through [`d1_value`], so a
/// forgery that simply bumps one opened value moves the target and is refused by
/// the SUM-CHECK, not by the opening. The forgery that isolates the opening is
/// the TARGET-PRESERVING one, and building it needs `ν`. Every step below is the
/// verifier's own prefix through its own public entry points, so a reordering in
/// [`verify_committed_wide_exp`] breaks this helper rather than quietly
/// weakening the two gates that use it.
fn replay_nu(p: &WexpParams, tab: &TabExp, proof: &CommittedWideExpProof) -> [E; 8] {
    use crate::hash_pcs::MultilinearPcsExt;
    let n_vars = p.n_vars();
    let hib = hi_bits(tab.live_bits, rho_span_bits(p.n_dim_vars, p.cfg.frac_bits)).unwrap();
    let pcs = LigeroPcs { queries: QUERIES };
    let mut t = Transcript::new(b"cwexp-test");
    absorb_statement(&mut t, p, &proof.col_comms, &proof.sm_comms, &proof.denom, &pcs);
    let lambda = challenge_goldilocks2(&mut t);
    let mu = challenge_goldilocks2(&mut t);
    let table = merged_table(tab, hib, lambda, mu);
    let lk_vars = n_vars + N_LK_SLOTS.trailing_zeros() as usize;
    // BOTH ARMS, the verifier's own `match` — a replay that could only follow
    // one arm would stop replaying anything under `ZKML_WEXP_FTREE=1`, and the
    // two gates that use this helper would forge against the wrong transcript.
    let (pt_b, _) = match &proof.lookup {
        WexpLookup::Logup(inst) => zkml_reduction::committed_cast_logup::verify_logup_virtual_ext(
            &table, lk_vars, &pcs, &mut t, inst,
        ),
        WexpLookup::FTree(f) => zkml_reduction::logup_ftree_verify::verify_ftree_virtual(
            &table, lk_vars, &pcs, &mut t, f, false,
        ),
        // The SHARED-α arm's lookup is a LAYER object and its transcript
        // position is before this helper's `absorb_statement` replay, not after
        // it, so a single-block replay cannot reconstruct it. The two gates that
        // use this helper run the per-block arms; the shared arm's forgeries are
        // `shared_alpha` gates below.
        WexpLookup::FTreeShared(_) => {
            panic!("replay_nu is a PER-BLOCK helper and the shared-α arm is a layer object")
        }
    }
    .expect("the honest lookup verifies");
    let lk_lo = pt_b[..n_vars].to_vec();
    for (c, cm) in proof.col_comms.iter().enumerate() {
        assert!(pcs.verify_ext(
            cm,
            &lk_lo,
            proof.open_lk[c],
            &proof.open_lk_proof[c],
            n_vars,
            &mut t
        ));
    }
    let lk_row = pt_b[p.n_col_vars..n_vars].to_vec();
    for (c, cm) in proof.sm_comms.iter().enumerate() {
        assert!(pcs.verify_ext(
            cm,
            &lk_row,
            proof.open_sm_lk[c],
            &proof.open_sm_lk_proof[c],
            p.n_row_vars,
            &mut t
        ));
    }
    prover_challenges(&mut t, p).0
}

/// The pair-fold challenge, replayed from the verifier's own prefix: `λ` is the
/// first squeeze after [`absorb_statement`].
fn replay_lambda(p: &WexpParams, _tab: &TabExp, proof: &CommittedWideExpProof) -> E {
    let pcs = LigeroPcs { queries: QUERIES };
    let mut t = Transcript::new(b"cwexp-test");
    absorb_statement(&mut t, p, &proof.col_comms, &proof.sm_comms, &proof.denom, &pcs);
    challenge_goldilocks2(&mut t)
}

/// An honest proof plus the `ν` its verifier will squeeze.
fn honest(p: &WexpParams, tab: &TabExp, seed: u64) -> (EvalClaim<E>, CommittedWideExpProof, [E; 8]) {
    let (s_max, rho) = witness(p, seed, false);
    let e_ref = reveal_exp(p, &rho);
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-test");
    let (_, _, proof) =
        prove_committed_wide_exp(p, tab, &s_max, &rho, &exp_claim, &mut tp, false).expect("honest proves");
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(p, tab, &exp_claim, &mut tv, &proof, false).is_some(),
        "control: the honest proof must verify"
    );
    let nu = replay_nu(p, tab, &proof);
    (exp_claim, proof, nu)
}

/// A TARGET-PRESERVING forgery of the two openings and the assertion that it is
/// refused. `(i, j)` are the two [`D1_OPENS`] slots to move and `ratio` is the
/// factor that keeps [`d1_value`] fixed.
///
/// **MUTATION, and the first one SURVIVED — read why before trusting the
/// second.** Neutering the clause to `let _ = pcs.verify_ext(…)` leaves both
/// gates GREEN, which looks like a dead test and is not: `verify_ext` rejects at
/// `dotv != value` BEFORE `transcript.absorb_bytes(&c.root)`, so a forged value
/// silently truncates the transcript and every later challenge diverges. The
/// refusal is real but it is Fiat–Shamir doing it, not the boolean. The mutant
/// that isolates the boolean keeps the transcript image exact — call
/// `verify_ext` with the value recomputed from `wire_parts().0`, so the opening
/// is fully checked and only `proof.open_d1[k]` is HANDED — and under it both
/// gates FAIL while all nine other `committed_wide_exp` tests stay green. Two
/// independent bindings, both executed.
fn forge_and_refuse(
    p: &WexpParams,
    tab: &TabExp,
    seed: u64,
    i: usize,
    j: usize,
    ratio: impl Fn(&[E; 8]) -> E,
    what: &str,
) {
    let (exp_claim, mut proof, nu) = honest(p, tab, seed);
    let before = d1_value(p, &nu, &proof.open_d1);
    let delta = crate::test_ext::ext(B::from(7u64), B::from(3u64));
    proof.open_d1[i] += delta;
    proof.open_d1[j] -= delta * ratio(&nu);
    assert_eq!(
        d1_value(p, &nu, &proof.open_d1),
        before,
        "{what}: the forgery must leave the sum-check's target UNMOVED — otherwise \
         this gate tests the sum-check, not the opening"
    );
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(p, tab, &exp_claim, &mut tv, &proof, false).is_none(),
        "{what}: a discharged slot's value must be OPENED against the column \
         commitment, not read out of the proof"
    );
}

/// **NEGATIVE GATE, DISCHARGED SLOT 1 — the pointwise residue at `τ`.**
///
/// What the verifier checks: `ν4·ẽ(τ) + ν1·(z̃m(τ) − 1)`, subtracted from the
/// zero-check's target. Where the two values come from: `verify_ext` against
/// `col_comms[C_E]` and `col_comms[C_ZM]` at `τ`, a point squeezed by
/// `challenges` AFTER `absorb_statement` bound all eight column roots.
///
/// The forgery moves `ẽ(τ)` by `δ` and `z̃m(τ)` by `−δ·ν4/ν1`, so
/// [`d1_value`] — and therefore the target — is bit-identical and the sum-check
/// cannot see it. Only the Ligero opening can, and `verify_ext`'s
/// `dotv != value` clause is the one that does.
#[test]
fn a_forged_degree1_opening_at_tau_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    forge_and_refuse(&p, &tab, 0x0D1A, 0, 1, |nu| nu[4] / nu[1], "slot at tau");
}

/// **NEGATIVE GATE, DISCHARGED SLOT 2 — the ROW slot at `(½,…,½, θ)`.**
///
/// What the verifier checks: `2^n_col_vars · (ãtt + ν6·ẽ)(½,…,½, θ)`, i.e. the
/// row sums `Σ_c att = 1` and `Σ_c e = denom` — the tie that keeps the revealed
/// denominator from being a free parameter. Where the values come from:
/// `verify_ext` against `col_comms[C_ATT]` and `col_comms[C_E]` at the row
/// point, whose column half is the CONSTANT `½` (summing a multilinear over a
/// variable is twice its value there) and whose row half is the squeezed `θ`.
/// Neither half is read from the proof.
///
/// The forgery moves `ãtt` by `δ` and `ẽ` by `−δ/ν6`: target unmoved, opening
/// wrong.
#[test]
fn a_forged_degree1_row_opening_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    forge_and_refuse(&p, &tab, 0x0D1B, 2, 3, |nu| nu[6].inverse().unwrap(), "row slot");
}

// ---------------------------------------------------------------------------
// `s_max` IS COMMITTED — the three gates that keep the reveal path's clauses
// (`wire::VERSION` 11)
// ---------------------------------------------------------------------------

/// Prove an honest block whose `s_max` limb columns have been TAMPERED WITH, and
/// return which side refused. `None` means nobody did, which is the failure.
fn refuse_with_smax(
    p: &WexpParams,
    tab: &TabExp,
    seed: u64,
    edit: impl FnOnce(&mut Vec<Vec<B>>),
) -> &'static str {
    let (s_max, rho) = witness(p, seed, false);
    let mut wit = build_witness(p, tab, &s_max, &rho).expect("honest witness");
    edit(&mut wit.sm);
    let e_ref = reveal_exp(p, &rho);
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-test");
    let Some((_, _, proof)) = prove_from_witness(p, tab, &wit, &exp_claim, &mut tp, false) else {
        return "prover";
    };
    let mut tv = Transcript::new(b"cwexp-test");
    if verify_committed_wide_exp(p, tab, &exp_claim, &mut tv, &proof, false).is_none() {
        return "verifier";
    }
    "NOBODY"
}

/// **NEGATIVE GATE 1 — `s_max` IS STILL RANGE-BOUNDED.**
///
/// The reveal path screened every published `s_max` with `smax_ok`: an exact
/// dyadic at `frac_bits`, magnitude below `2^MAX_SMAX_BITS`, so that a prover
/// could not solve a linear equation for it as a free field element. There is no
/// published value left to screen. What replaces it is the pair of LogUp slots
/// below: `SM_LO` into the `2^live_bits` pair sub-table, `SM_HI` into the
/// `2^hi_bits` range sub-table, which together bound `s_max·2^frac + OFF` to
/// `span + 1` bits.
///
/// Both limbs are pushed out of their sub-table's range — which is exactly what
/// a prover wanting an arbitrary field element for `s_max` has to do, since the
/// value is now READ as `(SM_LO + 2^live·SM_HI − OFF)·2^-frac` and nothing else
/// can move it.
///
/// **WHICH SIDE REFUSES IS MEASURED, NOT ASSUMED, AND IT IS THE PROVER.**
/// `prove_logup_virtual_ext` cannot count a witness value that has no table row,
/// so an honest prover handed forged limbs returns `None` before the verifier is
/// reached, and the harness reports that instead of pretending to a verifier-side
/// refusal it did not observe. A hostile prover does not run this code, which is
/// why the mutation below is the part that matters.
///
/// **MUTATION — KILLED.** `N_LK_SLOTS` 4 -> 2, with slots 2 and 3 dropped from
/// [`lookup_witness`] and from the verifier's slot equation: the forged `s_max`
/// then PROVES AND VERIFIES ("refused by NOBODY"), i.e. the argument accepts a
/// softmax normalised by a number the prover chose out of the air. So the two
/// slots are the whole of what replaces `smax_ok`, and they are load-bearing on
/// the verifier's side even though the honest prover is what trips first here.
#[test]
fn an_out_of_range_smax_limb_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let hib = hi_bits(tab.live_bits, rho_span_bits(p.n_dim_vars, p.cfg.frac_bits)).unwrap();

    // `SM_HI` past the `μ`-tagged range sub-table: `s_max` gains `2^(live+hi)`.
    let by = refuse_with_smax(&p, &tab, 0x5A1, |sm| {
        sm[SM_HI][0] += B::from(1u64 << hib);
    });
    assert_ne!(by, "NOBODY", "an out-of-range SM_HI must not prove and verify");
    eprintln!("[SMAX-RANGE] SM_HI out of range: refused by the {by}");

    // `SM_LO` past the pair sub-table. `SM_T0` moves with it to whatever the
    // table would say if the row existed — it does not, which is the point.
    let by = refuse_with_smax(&p, &tab, 0x5A2, |sm| {
        sm[SM_LO][1] += B::from(1u64 << tab.live_bits);
    });
    assert_ne!(by, "NOBODY", "an out-of-range SM_LO must not prove and verify");
    eprintln!("[SMAX-RANGE] SM_LO out of range: refused by the {by}");
}

/// **NEGATIVE GATE 2 — the `s_max` limbs at the LOOKUP point are OPENED.**
///
/// The two `s_max` slots are checked as `SM_LO + λ·SM_T0` and `SM_HI + μ`
/// against the LogUp's own claimed value, so a forgery that bumps one opening
/// moves that check and is refused by the LOOKUP, not by the opening. The
/// forgery that isolates the opening is the SLOT-PRESERVING one: move
/// `SM_LO` by `δ` and `SM_T0` by `−δ/λ`, and `slot2` is bit-identical.
///
/// Only `verify_ext` against `sm_comms[SM_LO]` — a root
/// [`absorb_statement`] bound before `λ` was squeezed — can see it.
///
/// **MUTATION — SURVIVED, and recording that is worth more than a clean pass.**
/// Neuter the clause to `let _ = pcs.verify_ext(…)` and this gate stays GREEN
/// while [`a_forged_smax_opening_at_the_emitted_point_is_refused`] goes red. It
/// is not a dead test: `verify_ext` rejects at `dotv != value` BEFORE it absorbs
/// the commitment root, so a forged value here truncates the transcript and
/// every challenge after it — `ν`, `τ`, `θ`, the zero-check rounds — diverges.
/// The refusal is real and it is Fiat–Shamir making it, not the boolean. Exactly
/// the shape [`forge_and_refuse`]'s note records for the degree-1 pair, and the
/// reason the emitted-point gate below is the one that isolates the verdict:
/// its openings are the LAST thing in the verifier, so nothing downstream can
/// stand in for them.
#[test]
fn a_forged_smax_lookup_opening_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (exp_claim, mut proof, _) = honest(&p, &tab, 0x50A1);
    let lambda = replay_lambda(&p, &tab, &proof);
    let delta = crate::test_ext::ext(B::from(7u64), B::from(3u64));
    let before = proof.open_sm_lk[SM_LO] + lambda * proof.open_sm_lk[SM_T0];
    proof.open_sm_lk[SM_LO] += delta;
    proof.open_sm_lk[SM_T0] -= delta / lambda;
    assert_eq!(
        proof.open_sm_lk[SM_LO] + lambda * proof.open_sm_lk[SM_T0],
        before,
        "the forgery must leave the LOOKUP's slot value UNMOVED — otherwise this \
         gate tests the lookup, not the opening"
    );
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
        "an `s_max` limb at the lookup point must be OPENED against its commitment"
    );
}

/// **NEGATIVE GATE 3 — `s_max` AT THE EMITTED POINT IS OPENED, NOT HANDED.**
///
/// This is the one the whole change turns on. [`scaled_claim`] reads `s_max` as
/// `(sm_at[0] + 2^live·sm_at[1] − OFF)·2^-frac`; if those two values were simply
/// read out of the proof, `s_max` would be a free per-block scalar and committing
/// it would have bought privacy at the cost of the softmax normalisation — the
/// `value the verifier is HANDED` class this repo keeps re-finding.
///
/// The forgery is CLAIM-PRESERVING: move `sm_at[0]` by `2^live·δ` and `sm_at[1]`
/// by `−δ`, and the reconstructed `s_max`, the emitted claim and everything
/// downstream of it are bit-identical. Only the two `verify_ext` calls see it.
///
/// **MUTATION — KILLED, by the boolean and nothing else.** `let _ =
/// pcs.verify_ext(…)` on these two openings and this gate FAILS while every
/// other `committed_wide_exp` test stays green, including its sibling above.
/// The asymmetry is the point: these are the LAST openings the verifier makes,
/// so the transcript divergence that stands in for the boolean everywhere else
/// in this module has nothing left to feed. This is the mutation the sibling
/// gate could not express.
#[test]
fn a_forged_smax_opening_at_the_emitted_point_is_refused() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (exp_claim, mut proof, _) = honest(&p, &tab, 0x50A2);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let before = scaled_claim(&p, &tab, &proof.sm_at, &proof.out_at, vec![E::zero(); p.n_vars()]);
    let delta = crate::test_ext::ext(B::from(5u64), B::from(11u64));
    proof.sm_at[0] += live_shift * delta;
    proof.sm_at[1] -= delta;
    let after = scaled_claim(&p, &tab, &proof.sm_at, &proof.out_at, vec![E::zero(); p.n_vars()]);
    assert_eq!(
        before.value, after.value,
        "the forgery must leave the EMITTED CLAIM unmoved — otherwise this gate \
         tests the downstream reduction, not the opening"
    );
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
        "`s_max` at the emitted point must be OPENED against `sm_comms`, not read \
         out of the proof"
    );
}

/// **`s_max` IS NOT A FIELD OF THE PROOF, and its limbs are ROW-ARITY.** The
/// shape gate: three commitments of `2^n_row_vars` and five openings, against a
/// `2^n_row_vars`-long plaintext vector before. If a later change broadcasts the
/// limbs to element arity to simplify the lookup, this trips — and that change
/// would be paying `cols x` for the same statement.
#[test]
fn the_smax_columns_are_row_arity_and_the_plaintext_is_gone() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x5303, false);
    let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest witness");
    assert_eq!(wit.sm.len(), N_SM_COLS);
    for c in &wit.sm {
        assert_eq!(c.len(), p.rows(), "an `s_max` limb column is one entry per QUERY ROW");
    }
    // The limbs reconstruct the reveal path's own `s_max`, exactly.
    let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
    let shift = B::from(1u64 << tab.live_bits);
    let off = embed_i128(p.off());
    for r in 0..p.rows() {
        assert_eq!(
            (wit.sm[SM_LO][r] + shift * wit.sm[SM_HI][r] - off) * inv,
            s_max[r],
            "row {r}: the committed limbs are not the reveal path's `s_max`"
        );
    }
    let (_, proof, _) = honest(&p, &tab, 0x5303);
    assert_eq!(proof.sm_comms.len(), N_SM_COLS);
    assert_eq!(proof.open_sm_lk.len(), N_SM_COLS);
    assert_eq!(proof.sm_at.len(), 2, "SM_LO and SM_HI at the emitted point, and nothing more");
}

/// **THE SLOT COUNT IS THE POINT OF THE FORM.** Four slots, no pads, and the
/// stacked sum-check therefore runs `n_vars + 2` rounds rather than
/// `n_vars + 3`. If a later lever re-adds a slot, 5 pads back to 8 and this
/// trips — which is the whole cost argument (`DISCHARGE_FLOOR.md` §9.4).
#[test]
fn the_zero_check_is_four_slots_three_live() {
    assert_eq!(N_ZC_SLOTS, 4);
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (_, proof, _) = honest(&p, &tab, 0x5107);
    assert_eq!(
        proof.zc.round_polys.len(),
        p.n_vars() + N_ZC_SLOTS.trailing_zeros() as usize,
        "the stacked sum-check must run one round per variable"
    );
    assert_eq!(proof.open_d1.len(), D1_OPENS.len(), "4 extra openings, and no more");
}

/// **THE λ-FOLD GUARD.** Slot 0 folds the PAIR `(lo, t0)`, so the fold challenge
/// decides this argument's soundness level directly: a base-valued λ makes a
/// forged pair land in the table with probability `|table|/p`, and this module's
/// table is `2^25` rows — **2^-39**, against Ligero and Fiat–Shamir at 2^-100.
/// Over GF(p²) the same roots sit in a field `p` times larger: **2^-103**. The
/// forgery is executed both ways in `committed_cast::lambda_fold_gate`.
///
/// What this catches that the type signature does not: a partial revert that
/// takes `.c0` and lifts it back, which compiles fine and reads as a no-op.
#[test]
fn the_pair_fold_challenge_is_extension_valued() {
    let mut t = Transcript::new(b"cwexp-test");
    let lambda = challenge_goldilocks2(&mut t);
    let mu = challenge_goldilocks2(&mut t);
    assert!(!crate::goldilocks::ext_is_base(&lambda), "λ must live in GF(p²) — a base λ is 2^-39 here");
    assert!(!crate::goldilocks::ext_is_base(&mu), "μ must live in GF(p²) too — same table, same bound");

    // …and the fold actually carries it into the table and the witness.
    let tab = TabExp::new(CFG).unwrap();
    let p = params(2, 3, Some(4));
    let hib = hi_bits(tab.live_bits, rho_span_bits(p.n_dim_vars, p.cfg.frac_bits)).unwrap();
    let table = merged_table(&tab, hib, lambda, mu);
    assert!(
        table.iter().filter(|e| !crate::goldilocks::ext_is_base(e)).count() > table.len() / 2,
        "a GF(p²) fold must leave the table extension-valued"
    );
    let (s_max, rho) = witness(&p, 0x5eed, false);
    let wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
    let w = lookup_witness(&p, &wit.cols, &wit.sm, lambda, mu);
    assert!(
        w.iter().any(|e| !crate::goldilocks::ext_is_base(e)),
        "the looked-up column must be extension-valued, or the fold was undone"
    );
    // Non-vacuity: at a BASE λ every entry collapses back into GF(p).
    let flat = merged_table(&tab, hib, lift(lambda.c0), lift(mu.c0));
    assert!(flat.iter().all(crate::goldilocks::ext_is_base));
}

/// **The table is bound by `rhs_sum`, not by absorbing it.**
///
/// `absorb_logup_public` stopped hashing the `2^25`-row table because doing so
/// bound nothing a prover could choose: the verifier DERIVES the table from
/// `(tab, hi_bits, λ, μ)`, all of which are already in the transcript. The check
/// that actually catches a substituted table is the LogUp right-hand side —
/// the verifier computes `s = Σ m_j/(α − t_j)` from its own table and checks
/// sum-check A against it.
///
/// So: hand the verifier a `TabExp` of the RIGHT SHAPE (same cfg, same
/// `live_bits`, so every length and range gate passes) with one entry the
/// witness actually uses altered by one. If the claim in that doc-comment is
/// wrong, this proof verifies against the wrong table.
#[test]
fn the_verifier_refuses_a_table_substituted_at_equal_length() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x7AB1E, false);
    let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest witness");
    let e_ref = reveal_exp(&p, &rho);
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-test");
    let (_, _, proof) =
        prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false).unwrap();
    // Control: the honest table verifies.
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some());

    // A LIVE row — one the witness's `lo` column actually looks up, so the
    // multiplicity at that row is nonzero and the RHS must move with it.
    let lo = crate::committed_cast_lean::centered_for_test(wit.cols[C_LO][0]) as usize;
    let bad = TabExp {
        cfg: tab.cfg,
        live_bits: tab.live_bits,
        t: {
            let mut v = tab.t.clone();
            v[lo] += 1;
            v
        },
    };
    assert_eq!(bad.t.len(), tab.t.len(), "the substitution must not change the shape");
    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &bad, &exp_claim, &mut tv, &proof, false).is_none(),
        "a table the prover did not prove against must be refused — the absorb was not the binding"
    );
}

// ---------------------------------------------------------------------------
// THE WIRE CODEC — issue #13, `wire::VERSION` 10
// ---------------------------------------------------------------------------

use zkml_reduction::proof_wire::ProofWire;
use zkml_verifier::wire::{Reader, WireError};

fn cwexp_bytes(proof: &CommittedWideExpProof) -> Vec<u8> {
    let mut w = Vec::new();
    proof.put(&mut w);
    w
}

fn cwexp_decode(buf: &[u8]) -> Result<CommittedWideExpProof, WireError> {
    let mut r = Reader::new(buf);
    let p = CommittedWideExpProof::get(&mut r)?;
    r.finish()?;
    Ok(p)
}

/// **THE ROUND TRIP, AND IT ENDS AT A VERDICT.**
///
/// Bit-exactness of the bytes is necessary and not sufficient: a codec that
/// round-tripped the struct but dropped a field would still re-encode to the
/// same bytes it decoded. So the decoded proof is handed to
/// [`verify_committed_wide_exp`] on a FRESH transcript, and it must accept —
/// which is the property `HeadProof::wide_exp_c` did not have before this
/// version, and the reason a committed run verified in process only.
#[test]
fn a_committed_wide_exp_proof_round_trips_through_bytes_and_still_verifies() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (exp_claim, proof, _) = honest(&p, &tab, 0xC0DEC);

    let bytes = cwexp_bytes(&proof);
    let back = cwexp_decode(&bytes).expect("the honest encoding decodes");
    assert_eq!(cwexp_bytes(&back), bytes, "re-encoding the decode must be bit-identical");

    let mut tv = Transcript::new(b"cwexp-test");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &back, false).is_some(),
        "the DECODED proof must verify — the round trip is what makes the arm shippable, and \
         a codec that lost a field would still satisfy the byte-identity above"
    );
    println!("committed wide-exp block: {} B on the wire at {p:?}", bytes.len());
}

/// **A HOSTILE DESERIALIZER: EVERY TRUNCATION, EVERY LENGTH PREFIX, AND
/// TRAILING BYTES.**
///
/// The bar is `every_truncation_of_a_real_proof_rejects_cleanly`'s and
/// `a_forged_length_prefix_is_rejected_not_allocated`'s, applied to the object
/// this version adds. `Reader::read_len` refuses any length exceeding the bytes
/// that remain, so a forged prefix is a comparison rather than an allocation,
/// and that is executed below by overwriting 8-byte windows of an otherwise
/// honest encoding with `u64::MAX`.
///
/// **EXHAUSTIVE IN RELEASE, STRIDED IN DEBUG**, on the precedent and for the
/// reason `zkml_proto::proof_wire::
/// not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify` states:
/// the cost is one decode per position and a decode is not cheap here. The
/// object is dominated by `LogupInstVirtual::multiplicities`, one `u64` per
/// table row, so every truncation PAST that vector re-parses the whole of it —
/// `O(bytes²)` over the 1.36 MB this fixture encodes to, which did not finish in
/// twenty minutes of debug before the stride went in. The prime stride walks
/// every region instead
/// of landing on one alignment; the mode is named in the pass line so no log
/// can be quoted for a stronger claim than the run it came from earned.
///
/// The first 512 bytes are ALWAYS exhaustive whatever the profile: that is where
/// the length prefixes and the small fixed fields live, and it is the region a
/// stride is most likely to skip past.
#[test]
fn a_truncated_or_forged_committed_wide_exp_encoding_is_refused_and_never_panics() {
    use rayon::prelude::*;
    const MUTATION_STRIDE: usize = 397;
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (_, proof, _) = honest(&p, &tab, 0x7C0FF);
    let bytes = cwexp_bytes(&proof);

    let (mode, cuts): (&str, Vec<usize>) = if cfg!(debug_assertions) {
        let head = 512.min(bytes.len());
        ("STRIDED (+ exhaustive head)", (0..head).chain((head..bytes.len()).step_by(MUTATION_STRIDE)).collect())
    } else {
        ("EXHAUSTIVE", (0..bytes.len()).collect())
    };
    let cuts_checked: usize = cuts
        .par_iter()
        .map(|&cut| {
            assert!(
                cwexp_decode(&bytes[..cut]).is_err(),
                "a committed wide-exp truncated to {cut}/{} bytes must be refused",
                bytes.len()
            );
            1usize
        })
        .sum();
    assert_eq!(cuts_checked, cuts.len(), "every truncation cut must be checked");
    println!("committed wide-exp truncation sweep: {mode} over {} B (checked={cuts_checked})", bytes.len());

    let mut extra = bytes.clone();
    extra.push(0);
    assert_eq!(
        cwexp_decode(&extra).err(),
        Some(WireError::TrailingBytes),
        "a byte stapled to the end makes it a different object"
    );

    // THE OOM GUARD. `col_comms` is the first field, so its length prefix is at
    // a KNOWN offset and that one is asserted exactly. The other prefixes are
    // not at offsets this test can name without duplicating the layout, so the
    // sweep below forges `u64::MAX` at every 8-byte-aligned position and asserts
    // the weaker but honest property: whatever it lands on, the process
    // survives. Between them, no length prefix in this object can be believed.
    let mut forged = bytes.clone();
    forged[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        cwexp_decode(&forged).err(),
        Some(WireError::BadLength),
        "a `col_comms` length of u64::MAX must cost one comparison, not 2^64 allocations"
    );
    // Decode-or-error, never panic and never allocate. A `u64::MAX` that lands
    // mid-field is a field element or a count; either way the `read_len` guard
    // or `get_b`'s canonical-limb check must handle it. Same cost shape as the
    // truncation sweep above, so the same head-plus-stride walk.
    let last = bytes.len().saturating_sub(8);
    let head = 512.min(last);
    let forge_offs: Vec<usize> =
        (0..head).step_by(8).chain((head..last).step_by(8 * MUTATION_STRIDE)).collect();
    let forged_checked: usize = forge_offs
        .par_iter()
        .map_init(|| bytes.clone(), |m, &off| {
            let saved: [u8; 8] = m[off..off + 8].try_into().unwrap();
            m[off..off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            let _ = cwexp_decode(m);
            m[off..off + 8].copy_from_slice(&saved);
            1usize
        })
        .sum();
    assert_eq!(forged_checked, forge_offs.len(), "every forged-length offset must be checked");
}

/// **A BIT-FLIP SWEEP: DECODE-OR-ERROR, AND NEVER A VERIFYING FORGERY.**
///
/// Two properties in one walk, because they need the same expensive fixture.
/// Some flips land in a Merkle digest and decode fine — that is expected and is
/// why the second assertion is about the VERDICT rather than about the decoder.
/// A flip that both decodes and verifies would be an unbound byte, which is the
/// class `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify`
/// pins for the whole proof and this pins for the field that version 10 adds.
///
/// Strided, on the `MUTATION_STRIDE` precedent: one full
/// `verify_committed_wide_exp` per position is the cost, and the stride is
/// coprime to every field width in the format so the sample walks every region
/// instead of landing on one alignment. Debug takes a stride four primes up —
/// 397 samples 3 254 positions and costs 4.6 min of every `cargo test`, which
/// is not what a debug run is for; release is the arm of record.
#[test]
fn no_single_bit_flip_of_a_committed_wide_exp_decodes_and_still_verifies() {
    use rayon::prelude::*;
    const MUTATION_STRIDE: usize = if cfg!(debug_assertions) { 1597 } else { 397 };
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (exp_claim, proof, _) = honest(&p, &tab, 0xF11B);
    let bytes = cwexp_bytes(&proof);

    let offs: Vec<usize> = (0..bytes.len()).step_by(MUTATION_STRIDE).collect();
    let (checked, decoded) = offs
        .par_iter()
        .map_init(|| bytes.clone(), |m, &off| {
            m[off] ^= 1;
            let res = cwexp_decode(m);
            m[off] ^= 1;
            let Ok(back) = res else { return (1usize, 0usize) };
            let mut tv = Transcript::new(b"cwexp-test");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &back, false).is_none(),
                "byte {off} of the committed wide-exp could be flipped, still decode, and still \
                 VERIFY — that byte is unbound"
            );
            (1usize, 1usize)
        })
        .reduce(|| (0usize, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));
    assert_eq!(checked, offs.len(), "every strided bit-flip position must be checked");
    assert!(
        decoded > 0,
        "no flip decoded at all, so this gate asserted nothing about the verdict"
    );
    println!(
        "committed wide-exp bit-flip sweep: {} of {} strided positions decoded, none verified",
        decoded,
        offs.len()
    );
}

// ---------------------------------------------------------------------------
// THE FRACTION-TREE LOOKUP ARM — `ZKML_WEXP_FTREE`, `wire::VERSION` 22
// ---------------------------------------------------------------------------

use zkml_reduction::committed_wide_exp::WexpFtreeOverride;

/// **BOTH ARMS VERIFY THE SAME HONEST WITNESS, AT THEIR OWN `rho`.** The tree
/// and the helper prove the identical statement — the four-slot virtual witness
/// is covered by `merged_table` — and everything downstream of the lookup is
/// arm-independent, so the emitted scaled claim must be the TRUE MLE under both.
///
/// The claims' POINTS must differ, and that assert is the engagement check: the
/// two arms absorb different objects into the transcript (a `|table|`-long
/// multiplicity vector versus a 32-byte root), so `pt_s` — squeezed after the
/// lookup — cannot coincide. If it ever does, one arm is not being run.
#[test]
fn the_two_wexp_arms_agree_on_the_verdict_for_an_honest_proof() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xF7EE, false);

    let run = |ftree: bool| {
        let _a = WexpFtreeOverride::on(ftree);
        let e_ref = reveal_exp(&p, &rho);
        let pt: Vec<E> =
            (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
        let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
        let mut tp = Transcript::new(b"cwexp-arms");
        let (claim, d_int, proof) =
            prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false)
                .expect("the honest block proves on both arms");
        assert_eq!(proof.lookup.is_ftree(), ftree, "the prover took the wrong arm");
        let mut tv = Transcript::new(b"cwexp-arms");
        let (vclaim, vd) = verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false)
            .expect("the honest proof must verify under both arms");
        assert_eq!(claim.point, vclaim.point);
        assert_eq!(claim.value, vclaim.value);
        assert_eq!(d_int, vd);
        (claim, d_int)
    };
    let (logup, dl) = run(false);
    let (ftree, df) = run(true);

    // The SCALED claim is a function of the witness, not of the lookup, so at
    // each arm's own point it must be the true MLE of the reveal path's scaled
    // matrix. `scaled_claim` rebuilds it from openings; the denominators are
    // integers and must be EQUAL across the arms, since nothing about them is
    // arm-dependent at all.
    assert_eq!(dl, df, "the softmax denominators are witness data — they cannot move with the arm");
    assert_ne!(
        logup.point, ftree.point,
        "the two arms absorb different objects, so the emitted point MUST differ — if this ever \
         passes, one arm is not being run"
    );
}

/// **THE THREE WIDE-EXP FORGERIES, UNDER THE TREE.** A second arm is dangerous
/// for exactly one reason: that it quietly accepts what the first refuses. The
/// module's three soundness gates are the `causal_attained` forgery (refused at
/// WITNESS BUILD, which is arm-independent and is asserted as such), a tampered
/// denominator (refused by the zero-check's row slot) and a forged mask column
/// (refused by the closed-form tie at `pt_s`). None of the three is a lookup
/// clause, and that is the point: they run identically either way, and this pins
/// that they still do once `rho` moves.
#[test]
fn the_three_wexp_forgeries_are_refused_under_the_tree_too() {
    let _a = WexpFtreeOverride::on(true);

    // 1. `causal_attained` — the refusal is at witness build, before any lookup.
    {
        let p = params(2, 3, Some(4));
        let tab = TabExp::new(CFG).unwrap();
        let (mut s_max, mut rho) = witness(&p, 0x5eed, false);
        let (row, target) = (0usize, 5usize);
        let shift = rho[row * p.cols() + target];
        let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
        s_max[row] -= crate::stark::wide_exp_ext::signed_field(shift) * inv;
        for c in 0..p.cols() {
            rho[row * p.cols() + c] -= shift;
        }
        assert!(
            build_witness(&p, &tab, &s_max, &rho).is_none(),
            "the tree arm does not change what is WITNESSABLE"
        );
    }

    // 2. A tampered denominator.
    {
        let p = params(2, 2, Some(0));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0xD, false);
        let e_ref = reveal_exp(&p, &rho);
        let pt: Vec<E> =
            (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
        let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
        let mut tp = Transcript::new(b"cwexp-test");
        let (_, _, mut proof) =
            prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false).unwrap();
        assert!(proof.lookup.is_ftree(), "fixture: the tree arm must be live");
        proof.denom[0] += 1;
        let mut tv = Transcript::new(b"cwexp-test");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
            "a denominator that is not the committed row sum must be refused under the tree too"
        );
    }

    // 3. A forged mask column.
    {
        let p = params(2, 3, Some(4));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0x11, false);
        let mut wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
        for v in wit.mm.iter_mut() {
            *v = B::from(0u64);
        }
        let e_ref = reveal_exp(&p, &rho);
        let pt: Vec<E> =
            (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
        let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
        let mut tp = Transcript::new(b"cwexp-test");
        let Some((_, _, proof)) = prove_from_witness(&p, &tab, &wit, &exp_claim, &mut tp, false) else {
            return; // the prover refused first, which is also a refusal
        };
        let mut tv = Transcript::new(b"cwexp-test");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
            "a committed mask column that is not the public causal indicator must be refused \
             under the tree too"
        );
    }
}

/// **THE VERIFIER REFUSES THE ARM ITS PROCESS DID NOT ASK FOR, BOTH WAYS.**
/// Both arms are sound; accepting whichever one arrives is what makes the weaker
/// of any future pair reachable for free. The screen is `is_ftree() !=
/// wexp_ftree_on()`, and it runs BEFORE any lookup arithmetic.
#[test]
fn the_wexp_verifier_refuses_the_arm_it_did_not_ask_for() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xA12, false);
    let e_ref = reveal_exp(&p, &rho);
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };

    for proven in [false, true] {
        let proof = {
            let _a = WexpFtreeOverride::on(proven);
            let mut tp = Transcript::new(b"cwexp-mismatch");
            let (_, _, pr) =
                prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false).unwrap();
            assert_eq!(pr.lookup.is_ftree(), proven);
            pr
        };
        // Its own arm accepts…
        {
            let _a = WexpFtreeOverride::on(proven);
            let mut tv = Transcript::new(b"cwexp-mismatch");
            assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some());
        }
        // …and the other refuses.
        {
            let _a = WexpFtreeOverride::on(!proven);
            let mut tv = Transcript::new(b"cwexp-mismatch");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
                "proven={proven}: a verifier must refuse the arm its own process did not select"
            );
        }
    }
}

/// **THE NON-DEFAULT SURVIVES THE PROVER'S PARALLEL REGIONS.** Rayon does not
/// propagate thread-locals, and this prover enters two of them before the arm is
/// chosen (`data_commit`'s Ligero commits and `TabExp::pair_table`'s `par_iter`
/// inside `merged_table`). A read that drifted into either would see the DEFAULT
/// and silently produce the LogUp arm on a run that asked for the tree — a
/// measurement believing it timed the tree while it timed the helper, which is
/// the failure `cast_ftree_on`'s twin gate exists for.
#[test]
fn the_wexp_ftree_arm_survives_the_parallel_region() {
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x9A9, false);

    let _a = WexpFtreeOverride::on(true);
    assert!(wexp_ftree_on(), "the NON-default must be live on this thread");
    assert!(
        !std::thread::spawn(wexp_ftree_on).join().unwrap(),
        "a thread-local does not cross a thread boundary — rayon's workers are such threads, \
         which is the whole reason the read is hoisted"
    );

    let e_ref = reveal_exp(&p, &rho);
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-par");
    let (_, _, proof) =
        prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut tp, false).expect("proves");
    assert!(
        proof.lookup.is_ftree(),
        "the NON-default must survive the prover's parallel regions — a read moved into any of \
         them would silently produce the LogUp arm"
    );
    let mut tv = Transcript::new(b"cwexp-par");
    assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some());
}

/// **BOTH ARMS ROUND-TRIP THROUGH THE WIRE AND THE TAG BYTE IS BOUND** —
/// `wire::VERSION` 22.
///
/// The discriminant is located by OFFSET — after the column roots, the `s_max`
/// roots, the `s_max` lookup openings and their proofs, the emitted-point
/// `s_max` values and proofs, and the `denom` run — and exercised directly: it
/// reads as the proven arm, an unknown tag is a decode error, and the other
/// arm's tag is a decode error or a refusal (`is_ftree() != wexp_ftree_on()`),
/// never an accept.
#[test]
fn both_wexp_arms_round_trip_through_the_wire_and_the_tag_is_bound() {
    use zkml_reduction::proof_wire::part_bytes;
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();

    for arm in [false, true] {
        let _a = WexpFtreeOverride::on(arm);
        let (exp_claim, proof, _) = honest(&p, &tab, 0xC0DEC + arm as u64);
        assert_eq!(proof.lookup.is_ftree(), arm);

        let bytes = cwexp_bytes(&proof);
        let back = cwexp_decode(&bytes).expect("the honest encoding decodes");
        assert_eq!(back.lookup.is_ftree(), arm, "the arm survives the wire");
        assert_eq!(cwexp_bytes(&back), bytes, "arm={arm}: the decode re-encodes byte-identically");
        let mut tv = Transcript::new(b"cwexp-test");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &back, false).is_some(),
            "arm={arm}: the DECODED proof verifies"
        );

        // THE TAG, BY OFFSET. `put_vec_pw` and `put_es` are each an 8-byte
        // length prefix then the elements; a root is 32 B and an `E` is 8 B a coord.
        let e_b = 8 * zkml_reduction::goldilocks::EXT_DEGREE;
        let off = 8
            + 32 * proof.col_comms.len()
            + 8
            + 32 * proof.sm_comms.len()
            + 8
            + e_b * proof.open_sm_lk.len()
            + 8
            + proof.open_sm_lk_proof.iter().map(part_bytes).sum::<usize>()
            + 8
            + e_b * proof.sm_at.len()
            + 8
            + proof.sm_at_proof.iter().map(part_bytes).sum::<usize>()
            + 8
            + 8 * proof.denom.len();
        assert_eq!(bytes[off], arm as u8, "the discriminant is where the codec says it is");

        // `3` and up: `2` became the SHARED-α arm at `wire::VERSION` 24, and a
        // valid tag over the wrong payload is a PARSE failure (`TrailingBytes`),
        // not a `BadTag` — so the unknown-tag clause has to use a tag that is
        // still unknown.
        let mut unknown = bytes.clone();
        unknown[off] = 3;
        assert_eq!(
            cwexp_decode(&unknown).err(),
            Some(WireError::BadTag),
            "an unknown lookup tag is a decode error"
        );
        // …and the shared arm's tag over a per-block payload never ACCEPTS: it
        // either fails to parse or is refused by the arm screen. Same contract as
        // the arm flip below, on the third discriminant.
        let mut shared_tag = bytes.clone();
        shared_tag[off] = 2;
        let accepted_shared = match cwexp_decode(&shared_tag) {
            Err(_) => false,
            Ok(forged) => {
                let mut tv = Transcript::new(b"cwexp-test");
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &forged, false).is_some()
            }
        };
        assert!(!accepted_shared, "arm={arm}: the shared tag over a per-block payload must not accept");

        let mut other = bytes.clone();
        other[off] = (!arm) as u8;
        let accepted = match cwexp_decode(&other) {
            Err(_) => false,
            Ok(forged) => {
                let mut tv = Transcript::new(b"cwexp-test");
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &forged, false).is_some()
            }
        };
        assert!(!accepted, "arm={arm}: flipping the arm tag must not produce an accepted proof");
    }
}

// ---------------------------------------------------------------------------
// THE SHARED-α ARM — one α, one table side, per LAYER
// ---------------------------------------------------------------------------

use zkml_reduction::logup_ftree_verify::FTreeSharedTableProof;

/// Both overrides the shared arm needs: it lives ON the tree arm and
/// `wexp_shared_alpha_on` asserts as much.
pub(crate) fn shared_on() -> (WexpFtreeOverride, WexpSharedAlphaOverride) {
    (WexpFtreeOverride::on(true), WexpSharedAlphaOverride::on(true))
}

/// A LAYER of blocks of different arities and masks, with the per-block exp
/// claims the chain would hand each one.
pub(crate) fn layer_fixture(tab: &TabExp, seed: u64) -> (Vec<(WexpParams, WexpWitness)>, Vec<EvalClaim<E>>) {
    let specs: [(usize, usize, Option<usize>); 3] =
        [(2, 3, Some(4)), (2, 2, Some(0)), (1, 2, None)];
    let mut blocks = Vec::new();
    let mut claims = Vec::new();
    for (i, &(nrv, ncv, mask)) in specs.iter().enumerate() {
        let p = params(nrv, ncv, mask);
        let (s_max, rho) = witness(&p, seed + i as u64 * 0x1111, false);
        let wit = build_witness(&p, tab, &s_max, &rho).expect("the fixture is provable");
        let pt: Vec<E> = (0..p.n_vars())
            .map(|k| crate::test_ext::ext(B::from((k + i) as u64 + 9), B::from(k as u64 + 4)))
            .collect();
        let value = eval_base_at_ext(&wit.cols[C_E], &pt);
        claims.push(EvalClaim { point: pt, value });
        blocks.push((p, wit));
    }
    (blocks, claims)
}

/// Stage every block, run ONE shared lookup, finish each — the layer prover, in
/// the order `resident::attn::sound` runs it.
pub(crate) fn shared_prove(
    tab: &TabExp,
    blocks: &[(WexpParams, WexpWitness)],
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(Vec<CommittedWideExpProof>, FTreeSharedTableProof)> {
    shared_prove_at(tab, blocks, claims, t, false)
}

/// [`shared_prove`] at a STATED policy — the `s_max` limb columns' width and
/// hiding class are both derived from it (`sm_n_vars`), as is the aggregated
/// multiplicity column's.
pub(crate) fn shared_prove_at(
    tab: &TabExp,
    blocks: &[(WexpParams, WexpWitness)],
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    private: bool,
) -> Option<(Vec<CommittedWideExpProof>, FTreeSharedTableProof)> {
    let staged: Vec<StagedWexpBlock<'_>> =
        blocks.iter().map(|(p, w)| stage_wexp_block(p, w, t, private, wexp_activations_hide_on()).expect("staging")).collect();
    let (p0, _) = &blocks[0];
    let hib = hi_bits(tab.live_bits, rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits))?;
    let sl = prove_wexp_shared_lookup(tab, hib, &staged, staged.len(), t, private)?;
    let mut out = Vec::with_capacity(staged.len());
    for ((st, (sides, zetas)), claim) in staged.iter().zip(sl.sides).zip(claims) {
        let (_c, _d, cp) =
            prove_wexp_block_finish(st, tab, WexpLookup::FTreeShared(sides), &zetas, claim, t)?;
        out.push(cp);
    }
    Some((out, sl.shared))
}

/// The verifier twin, same three phases in the same order.
pub(crate) fn shared_verify(
    tab: &TabExp,
    ps: &[WexpParams],
    proofs: &[CommittedWideExpProof],
    shared: &FTreeSharedTableProof,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<Vec<EvalClaim<E>>> {
    shared_verify_at(tab, ps, proofs, shared, claims, t, false, ps.len())
}

/// [`shared_verify`] at a STATED policy, and with the PUBLIC block count named
/// separately so a gate can hand phase 2 a `staged` shorter than `B`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_verify_at(
    tab: &TabExp,
    ps: &[WexpParams],
    proofs: &[CommittedWideExpProof],
    shared: &FTreeSharedTableProof,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    private: bool,
    n_blocks: usize,
) -> Option<Vec<EvalClaim<E>>> {
    // `n_blocks` is `ps.len()` at the fixture because the fixture IS the layer;
    // the live caller derives it from `causal_blocks × n_q_heads`.
    let staged: Vec<_> = ps
        .iter()
        .zip(proofs)
        .map(|(p, cp)| verify_wexp_stage(p, tab, t, cp, private, wexp_activations_hide_on()))
        .collect::<Option<_>>()?;
    let (lam, mu, pts) = verify_wexp_shared_lookup(tab, &staged, n_blocks, shared, t, private)?;
    let mut out = Vec::with_capacity(ps.len());
    for ((st, pt), claim) in staged.into_iter().zip(&pts).zip(claims) {
        let (c, _d) = verify_wexp_block_finish(st, tab, lam, mu, pt, claim, t)?;
        out.push(c);
    }
    Some(out)
}

/// **THE PRIMARY SHARED-α GATE: a layer of three blocks proves and verifies on
/// ONE α, and the layer carries exactly ONE table side.**
///
/// The emitted claims must be the per-block arm's own — the lookup discharges a
/// statement about the exp table and cannot touch the arithmetic — but at the
/// arm's own points, because the two arms absorb different objects.
#[test]
fn a_shared_alpha_layer_proves_and_verifies_with_one_table_side() {
    use zkml_reduction::proof_wire::part_bytes;
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x5417);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();

    let mut tp = Transcript::new(b"cwexp-shared");
    let (proofs, shared) =
        shared_prove(&tab, &blocks, &claims, &mut tp).expect("the honest layer proves");
    assert_eq!(proofs.len(), blocks.len());
    for cp in &proofs {
        assert_eq!(cp.lookup.arm(), WexpArm::FTreeShared, "every block carries a witness side");
    }
    let mut tv = Transcript::new(b"cwexp-shared");
    let out = shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv)
        .expect("the honest layer must verify");
    assert_eq!(out.len(), blocks.len());

    // THE POINT OF THE ARM, structurally: the `B` blocks pay `B` witness sides
    // and the LAYER pays ONE table side. Under the per-block arm each block
    // carried its own `FTreeVirtualProof`, i.e. a table side EACH.
    let per_block: usize = proofs.iter().map(|cp| part_bytes(&cp.lookup)).sum();
    let table_side = part_bytes(&shared);
    println!(
        "SHARED-α at the gate fixture ({} blocks): witness sides {per_block} B, ONE table side \
         {table_side} B. Per-block, the table side would be paid {} times.",
        blocks.len(),
        blocks.len()
    );
    assert!(table_side > 0);
}

/// **THE UNION STATEMENT IS WHAT THE ARM PROVES, AND IT IS THE RIGHT ONE.**
/// A value present in TWO blocks is fine — `M` is a sum of per-block counts over
/// one table, so multiplicity is shared by construction and that is exactly
/// "every value in every block is a table entry". A value present in NO table
/// position is refused, and the refusal does not care that the other blocks are
/// honest: the aggregated `M` has no column for it.
#[test]
fn a_witness_outside_the_table_in_one_block_is_refused() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();

    // The positive half: a layer whose blocks share witness values verifies.
    // (The fixture's three blocks are built from overlapping residual ranges, so
    // the low limbs collide across blocks by construction.)
    let (blocks, claims) = layer_fixture(&tab, 0xB0B);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let mut tp = Transcript::new(b"cwexp-union");
    let (proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-union");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some(),
        "a value a block shares with another block is a TABLE entry, and the union statement is \
         exactly that every value in every block is one"
    );

    // The negative half: block 1's `t0` is not `tab.t[lo]`, so its lookup pair is
    // in no table position. Blocks 0 and 2 are untouched and honest.
    let (mut bad, claims2) = layer_fixture(&tab, 0xB0B);
    let n = bad[1].1.cols[C_T0].len();
    for i in 0..n {
        bad[1].1.cols[C_T0][i] += B::from(1u64);
    }
    let mut tp2 = Transcript::new(b"cwexp-union");
    assert!(
        shared_prove(&tab, &bad, &claims2, &mut tp2).is_none(),
        "BREAK: a witness value in NO table position must be refused even when every other block \
         in the layer is honest — the aggregated M cannot pay for it"
    );
}

/// **A BLOCK MAY NOT USE ANOTHER BLOCK'S WITNESS SIDE, even though the SUM does
/// not move.** The identity is `Σ_b P_b/Q_b = P_t/Q_t` and addition commutes, so
/// permuting the sides leaves the summed fraction EXACTLY equal — this is the
/// one thing linearity could have bought an adversary. It buys nothing: each
/// side is absorbed at its own transcript position and hands back its own `ζ_b`,
/// which the block's openings are taken at.
#[test]
fn a_permuted_witness_side_is_refused() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    // Two blocks of the SAME arity, so the swap is not refused by a length check.
    let p = params(2, 2, Some(0));
    let mut blocks = Vec::new();
    let mut claims = Vec::new();
    for i in 0..2u64 {
        let (s_max, rho) = witness(&p, 0x2222 + i * 0x999, false);
        let wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
        let pt: Vec<E> = (0..p.n_vars())
            .map(|k| crate::test_ext::ext(B::from(k as u64 + 9 + i), B::from(k as u64 + 4)))
            .collect();
        let value = eval_base_at_ext(&wit.cols[C_E], &pt);
        claims.push(EvalClaim { point: pt, value });
        blocks.push((p, wit));
    }
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let mut tp = Transcript::new(b"cwexp-perm");
    let (mut proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-perm");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some(),
        "control: the honest layer verifies"
    );
    proofs.swap(0, 1);
    // Put each block's OWN non-lookup half back, so the only thing swapped is the
    // witness side. (Swapping whole proofs would also swap the openings, which a
    // shape check could catch for a reason that is not the one under test.)
    let (a, b) = proofs.split_at_mut(1);
    std::mem::swap(&mut a[0].denom, &mut b[0].denom);
    std::mem::swap(&mut a[0].col_comms, &mut b[0].col_comms);
    std::mem::swap(&mut a[0].sm_comms, &mut b[0].sm_comms);
    let mut tv2 = Transcript::new(b"cwexp-perm");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv2).is_none(),
        "BREAK: two blocks exchanged witness sides and the summed identity did not notice — each \
         side must be bound to its own transcript position and its own openings"
    );
}

/// The PRE-v31 `lookup_witness` body, VERBATIM (`b79c617`,
/// `zkml-reduction/src/committed_wide_exp.rs:2533-2550`): `s_max`'s two slots
/// broadcast over every column of their row. The baseline the per-row form is
/// held against — kept here, not called through the shipped function, so a
/// mutation of the shipped body cannot move both sides of the comparison.
fn broadcast_lookup_witness_v30(
    p: &WexpParams,
    cols: &[Vec<B>],
    sm: &[Vec<B>],
    lambda: E,
    mu: E,
) -> Vec<E> {
    let n = cols[C_LO].len();
    let mut w = Vec::with_capacity(N_LK_SLOTS * n);
    for i in 0..n {
        w.push(lift(cols[C_LO][i]) + lambda * lift(cols[C_T0][i]));
    }
    for i in 0..n {
        w.push(lift(cols[C_HI][i]) + mu);
    }
    let row = |i: usize| i >> p.n_col_vars;
    for i in 0..n {
        w.push(lift(sm[SM_LO][row(i)]) + lambda * lift(sm[SM_T0][row(i)]));
    }
    for i in 0..n {
        w.push(lift(sm[SM_HI][row(i)]) + mu);
    }
    w
}

/// **THE PER-ROW LOOKUP IS THE BROADCAST WITH ITS COPIES REMOVED — POSITION FOR
/// POSITION, AND THE MULTISET RELATION IS EXACTLY `×2^n_col_vars`** (issue #100
/// lever A, `wire::VERSION` 31).
///
/// Four clauses, each element by element:
///
/// 1. **Row `r`'s leaves ARE row `r`'s `s_max`.** Decoded straight off the leaf
///    (`λ` has a nonzero `c1`, so `lo + λ·t0` separates), the limbs recombine to
///    `s_max[r]·2^frac + OFF` — checked against the `s_max` the witness was BUILT
///    from, not against `smax_columns`' own output — and `t0 = tab.t[lo]`.
/// 2. **Every broadcast copy equals its row's single leaf**: the v30 body at
///    `(slot, r, c)` is the row side at `(slot, r)` for every `c`, and the
///    element slots are `lookup_witness_elem` exactly.
/// 3. **The per-block arms did not move**: the shipped `lookup_witness` is the
///    v30 body bit for bit.
/// 4. **The argument's own counter** (`ExtTableIndex::multiplicities_into`, the
///    one `prove_wexp_shared_lookup` uses for `M`) gives, on the merged table,
///    broadcast-slot counts of EXACTLY `2^n_col_vars` × the row side's at every
///    table position — the same SET, so the same membership statement.
///
/// **MUTATION-VERIFIED, 2026-10-01** on `leafA-1001`, each applied to the
/// shipped `lookup_witness_row` alone and reverted:
///
/// * rows SHIFTED by one (`sm[..][(r + 1) % rows]`): RED here (clause 1, row 0
///   decodes to row 1's `s_max`), and RED in
///   `a_shared_alpha_layer_proves_and_verifies_with_one_table_side` (the honest
///   layer stops verifying — the row-side tie at `ζ_row` disagrees with the
///   committed limbs);
/// * the WRONG `s_max` on ONE row (row 0 reads row 1's limbs): RED here (clause
///   1), and RED in the same honest round trip.
///
/// Neither mutation moves the multiset's SUPPORT out of the table, which is why
/// clause 1 — positional, against the source `s_max` — is the clause that has to
/// exist: a count-only gate would stay green under the shift.
#[test]
fn the_per_row_lookup_is_the_broadcast_with_its_copies_removed_position_for_position() {
    let tab = TabExp::new(CFG).unwrap();
    for (seed, &(nrv, ncv, mask)) in [(2, 3, Some(4)), (2, 2, Some(0)), (1, 2, None)].iter().enumerate()
    {
        let p = params(nrv, ncv, mask);
        let (s_max, rho) = witness(&p, 0x1001 + seed as u64, false);
        let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest");
        let (rows, cols) = (p.rows(), p.cols());
        let n = rows * cols;
        let lambda = crate::test_ext::ext(B::from(7u64), B::from(11u64));
        let mu = crate::test_ext::ext(B::from(13u64), B::from(17u64));
        let row_w = lookup_witness_row(&wit.sm, lambda, mu);
        let elem_w = lookup_witness_elem(&wit.cols, lambda, mu);
        assert_eq!(row_w.len(), 2 * rows, "the row side is 2·rows leaves");
        assert_eq!(elem_w.len(), 2 * n, "the element side is 2·n leaves");

        // 1. Decode row r's leaves and recombine against the SOURCE s_max.
        let b_inv = B::from(11u64).inverse().unwrap();
        let live = B::from(1u64 << tab.live_bits);
        let off = embed_i128(p.off());
        let scale = crate::wide::pow2::<B>(p.cfg.frac_bits as i32);
        for r in 0..rows {
            let (pair, hi) = (row_w[r], row_w[rows + r]);
            let t0 = pair.c1 * b_inv;
            let lo = pair.c0 - B::from(7u64) * t0;
            let hi = hi - mu;
            assert!(crate::goldilocks::ext_is_base(&hi), "row {r}: the hi slot is a base value plus μ");
            let lo_u: u64 = ark_ff::PrimeField::into_bigint(lo).0[0];
            assert!(lo_u < 1u64 << tab.live_bits, "row {r}: lo is a live-table index");
            assert_eq!(t0, B::from(tab.t[lo_u as usize]), "row {r}: t0 is t[lo]");
            assert_eq!(
                lo + live * hi.c0 - off,
                s_max[r] * scale,
                "row {r}: the row side's leaves must BE row {r}'s s_max — positionally"
            );
        }

        // 2 + 3. Against the v30 broadcast body, element for element.
        let old = broadcast_lookup_witness_v30(&p, &wit.cols, &wit.sm, lambda, mu);
        assert_eq!(old[..2 * n], elem_w[..], "slots 0-1 are the element side");
        for s in 0..2 {
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(
                        old[(2 + s) * n + r * cols + c],
                        row_w[s * rows + r],
                        "broadcast slot {} at (r={r}, c={c}) is the row side's (slot {s}, r={r})",
                        2 + s
                    );
                }
            }
        }
        assert_eq!(
            lookup_witness(&p, &wit.cols, &wit.sm, lambda, mu),
            old,
            "the per-block arms' witness is the v30 body bit for bit"
        );

        // 4. The argument's own counter, on the merged table.
        let hib = hi_bits(tab.live_bits, rho_span_bits(p.n_dim_vars, p.cfg.frac_bits)).unwrap();
        let table = merged_table(&tab, hib, lambda, mu);
        let idx = zkml_reduction::committed_cast_logup::ExtTableIndex::new(&table);
        let (mut m_b, mut m_r) = (vec![0u64; table.len()], vec![0u64; table.len()]);
        idx.multiplicities_into(&old[2 * n..], &mut m_b).expect("in table");
        idx.multiplicities_into(&row_w, &mut m_r).expect("in table");
        for j in 0..table.len() {
            assert_eq!(m_b[j], (cols as u64) * m_r[j], "table position {j}: count ×2^n_col_vars");
        }
    }
}

/// Stage honestly, then PROVE THE LOOKUP over `forged.sm` for block 0 — a
/// different `s_max` than the one its limb columns COMMIT — and finish honestly.
/// A prover that commits one `s_max` and looks up another.
fn shared_prove_with_lookup_rows(
    tab: &TabExp,
    blocks: &[(WexpParams, WexpWitness)],
    forged_sm: Vec<Vec<B>>,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(Vec<CommittedWideExpProof>, FTreeSharedTableProof)> {
    let forged =
        WexpWitness { cols: blocks[0].1.cols.clone(), mm: blocks[0].1.mm.clone(), sm: forged_sm, denom: blocks[0].1.denom.clone() };
    let mut staged: Vec<StagedWexpBlock<'_>> =
        blocks.iter().map(|(p, w)| stage_wexp_block(p, w, t, false, false).expect("staging")).collect();
    let (p0, _) = &blocks[0];
    let hib = hi_bits(tab.live_bits, rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits))?;
    staged[0].wit = &forged;
    let sl = prove_wexp_shared_lookup(tab, hib, &staged, staged.len(), t, false)?;
    staged[0].wit = &blocks[0].1;
    let mut out = Vec::with_capacity(staged.len());
    for ((st, (sides, zetas)), claim) in staged.iter().zip(sl.sides).zip(claims) {
        let (_c, _d, cp) =
            prove_wexp_block_finish(st, tab, WexpLookup::FTreeShared(sides), &zetas, claim, t)?;
        out.push(cp);
    }
    Some((out, sl.shared))
}

/// **RED TEAM, lever A: A ROW SIDE OVER AN `s_max` THE BLOCK DID NOT COMMIT IS
/// REFUSED** — rows shifted by one, and one row substituted.
///
/// Both forgeries keep every looked-up value a LEGAL table entry (they are the
/// block's own limbs, moved), so the layer identity and `M` are satisfied and
/// the prover returns a proof. What refuses them is the row side's leaf tie in
/// `verify_wexp_block_finish`: `w_row(ζ_row)` must equal
/// `eqr[0]·(SM_LO + λ·SM_T0)(ζ_row) + eqr[1]·(SM_HI + μ)(ζ_row)` with the three
/// limbs OPENED against the roots phase 1 bound. A permuted multiset has a
/// different MLE, so this is Schwartz–Zippel at one random point.
///
/// **MUTATION-VERIFIED, 2026-10-01**: with the `eqr[0]·slot2 + eqr[1]·slot3 ==
/// want_r` conjunct deleted from `verify_wexp_block_finish`, the rows-shifted
/// forgery VERIFIES (this test RED with `BREAK (rows shifted by one)`) — and
/// with it the committed limbs would be range-checked by nothing at all. With
/// the `s_max` row point taken from the element side's row half instead of
/// `ζ_row`, the honest control here is RED, and so is
/// `a_shared_alpha_layer_proves_and_verifies_with_one_table_side`. Both
/// `lookup_witness_row` mutations named on
/// `the_per_row_lookup_is_the_broadcast_with_its_copies_removed_position_for_position`
/// turn this test's control RED as well.
#[test]
fn a_row_side_over_an_smax_the_block_did_not_commit_is_refused() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x5A11);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let sm = &blocks[0].1.sm;
    let rows = ps[0].rows();
    assert!(rows >= 2 && (0..N_SM_COLS).any(|c| sm[c][0] != sm[c][1]), "non-vacuous fixture");

    // Control: the honest witness through the same harness verifies.
    let mut tp = Transcript::new(b"cwexp-rows");
    let (proofs, shared) =
        shared_prove_with_lookup_rows(&tab, &blocks, sm.clone(), &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-rows");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some(),
        "control: the honest layer verifies through the forging harness"
    );

    let shifted: Vec<Vec<B>> =
        sm.iter().map(|c| (0..rows).map(|r| c[(r + 1) % rows]).collect()).collect();
    let mut one_row = sm.clone();
    for c in one_row.iter_mut() {
        c[0] = c[1];
    }
    for (name, forged) in [("rows shifted by one", shifted), ("row 0 given row 1's s_max", one_row)] {
        let mut tp = Transcript::new(b"cwexp-rows");
        let (proofs, shared) = shared_prove_with_lookup_rows(&tab, &blocks, forged, &claims, &mut tp)
            .expect("every forged value is still a table entry, so the prover returns a proof");
        let mut tv = Transcript::new(b"cwexp-rows");
        assert!(
            shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_none(),
            "BREAK ({name}): the row side looked up an s_max the block's limb columns do not \
             commit, and the layer verified"
        );
    }
}

/// **THE SHARED-α ARM'S FIAT–SHAMIR GOLDEN** — pinned at `wire::VERSION` 31.
///
/// The six `fs_transcript_fingerprint_golden*` run the DEFAULT (reveal) arm:
/// none of them sets `ZKML_COMMITTED_WIDE_EXP`, so none of them reaches this
/// argument, and the v31 statement change left all six green. This pin is the
/// one that covers the shared-α lookup's absorb order — the element side, then
/// the row side, per block, per α — at the gate fixture. Prover and verifier
/// digests must agree, and must equal the pin.
///
/// Re-pin ONLY in a commit that declares a transcript break on this arm and
/// bumps `wire::VERSION`; the failure prints `ACTUAL`.
// The pin is a GF(p^2) transcript digest.
#[cfg(not(feature = "field_k3"))]
#[test]
fn fs_transcript_fingerprint_golden_shared_alpha_wexp() {
    // RE-PINNED at wire v33 (#109 P6): `mm` left the committed set, so the
    // block roots, the opening lists and the zero-check all moved on this arm.
    const PIN: &str = "c4802d45fa46e3c836e0f7d4b8733e4e6cb485e3cb714e9fd3c6455d0da3ad35";
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x60DE);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let mut tp = Transcript::new(b"cwexp-fs-golden");
    let (proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-fs-golden");
    shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).expect("verifies");
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let (p, v) = (hex(tp.digest()), hex(tv.digest()));
    assert_eq!(p, v, "prover and verifier walked different Fiat–Shamir records");
    assert_eq!(p, PIN, "\nSHARED-α WEXP FS FINGERPRINT MOVED\n  ACTUAL {p}\n  PINNED {PIN}\n");
}

/// **THE THREE WIDE-EXP FORGERIES, UNDER THE SHARED ARM.** Same three the tree
/// arm inherited: the `causal_attained` forgery (refused at WITNESS BUILD, which
/// is arm-independent), a tampered denominator (the zero-check's row slot) and a
/// forged mask column (the closed-form tie at `pt_s`). None is a lookup clause,
/// and the point is that sharing α does not quietly move one of them into the
/// part that is now paid once.
#[test]
fn the_three_wexp_forgeries_are_refused_under_the_shared_arm_too() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();

    // 1. `causal_attained` — the refusal is at witness build, before any lookup.
    {
        let p = params(2, 3, Some(4));
        let (mut s_max, mut rho) = witness(&p, 0x5eed, false);
        let (row, target) = (0usize, 5usize);
        let shift = rho[row * p.cols() + target];
        let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
        s_max[row] -= crate::stark::wide_exp_ext::signed_field(shift) * inv;
        for c in 0..p.cols() {
            rho[row * p.cols() + c] -= shift;
        }
        assert!(
            build_witness(&p, &tab, &s_max, &rho).is_none(),
            "the shared arm does not change what is WITNESSABLE"
        );
    }

    // 2. A tampered denominator, in ONE block of an otherwise honest layer.
    {
        let (blocks, claims) = layer_fixture(&tab, 0xD);
        let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
        let mut tp = Transcript::new(b"cwexp-shared-f2");
        let (mut proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).unwrap();
        proofs[1].denom[0] += 1;
        let mut tv = Transcript::new(b"cwexp-shared-f2");
        assert!(
            shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_none(),
            "a denominator that is not the committed row sum must be refused under the shared \
             arm too"
        );
    }

    // 3. A forged mask column, in ONE block of an otherwise honest layer.
    {
        let (mut blocks, claims) = layer_fixture(&tab, 0x11);
        let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
        for v in blocks[0].1.mm.iter_mut() {
            *v = B::from(0u64);
        }
        let mut tp = Transcript::new(b"cwexp-shared-f3");
        let Some((proofs, shared)) = shared_prove(&tab, &blocks, &claims, &mut tp) else {
            return; // the prover refused first, which is also a refusal
        };
        let mut tv = Transcript::new(b"cwexp-shared-f3");
        assert!(
            shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_none(),
            "a committed mask column that is not the public causal indicator must be refused \
             under the shared arm too"
        );
    }
}

/// **THE ARM SCREEN, BOTH WAYS, ON THE THIRD ARM.** A shared-α block handed to a
/// per-block tree verifier is refused, and a per-block tree block handed to a
/// shared-α verifier is refused. The screen is `lookup.arm() != wexp_arm()` and
/// it runs in phase 1, before any lookup arithmetic.
#[test]
fn the_wexp_verifier_refuses_the_shared_arm_it_did_not_ask_for() {
    let tab = TabExp::new(CFG).unwrap();

    // A shared-α layer, read by a PER-BLOCK tree verifier.
    let (blocks, claims) = layer_fixture(&tab, 0xA55);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let (proofs, shared) = {
        let _a = shared_on();
        let mut tp = Transcript::new(b"cwexp-arm3");
        shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves")
    };
    {
        let _f = WexpFtreeOverride::on(true);
        let _s = WexpSharedAlphaOverride::on(false);
        assert_eq!(wexp_arm(), WexpArm::FTree);
        let mut tv = Transcript::new(b"cwexp-arm3");
        assert!(
            verify_committed_wide_exp(&ps[0], &tab, &claims[0], &mut tv, &proofs[0], false).is_none(),
            "a SHARED block must be refused by a per-block tree verifier"
        );
    }
    // …and it verifies under its own arm, so the refusal above is the screen and
    // not a broken fixture.
    {
        let _a = shared_on();
        let mut tv = Transcript::new(b"cwexp-arm3");
        assert!(shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some());
    }

    // A PER-BLOCK tree block, read by a shared-α verifier.
    let (p, wit) = (&blocks[0].0, &blocks[0].1);
    let pb = {
        let _f = WexpFtreeOverride::on(true);
        let _s = WexpSharedAlphaOverride::on(false);
        let mut tp = Transcript::new(b"cwexp-arm3b");
        let (_c, _d, pr) = prove_from_witness(p, &tab, wit, &claims[0], &mut tp, false).unwrap();
        pr
    };
    {
        let _a = shared_on();
        let mut tv = Transcript::new(b"cwexp-arm3b");
        assert!(
            verify_wexp_stage(p, &tab, &mut tv, &pb, false, false).is_none(),
            "a per-block tree block must be refused by a shared-α verifier"
        );
    }
}

/// **THE NON-DEFAULT SURVIVES THE PROVER'S PARALLEL REGIONS** —
/// [`the_wexp_ftree_arm_survives_the_parallel_region`]'s twin for the shared
/// flag, and it needs one for the same reason: `prove_wexp_shared_lookup` enters
/// `merged_table`'s `par_iter` and the tree's rayon regions, and a read that
/// drifted into any of them would see the default and silently produce the
/// per-block arm on a run that asked for the shared one.
#[test]
fn the_shared_alpha_arm_survives_the_parallel_region() {
    let _a = shared_on();
    assert!(wexp_shared_alpha_on(), "the NON-default must be live on this thread");
    assert!(
        !std::thread::spawn(|| {
            // The assert inside `wexp_shared_alpha_on` reads `wexp_ftree_on`,
            // which is also thread-local; on a fresh thread both are the default.
            wexp_shared_alpha_on()
        })
        .join()
        .unwrap(),
        "a thread-local does not cross a thread boundary — rayon's workers are such threads, \
         which is the whole reason the read is hoisted"
    );

    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x9A9);
    let mut tp = Transcript::new(b"cwexp-shared-par");
    let (proofs, _shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    assert!(
        proofs.iter().all(|cp| cp.lookup.arm() == WexpArm::FTreeShared),
        "the NON-default must survive the prover's parallel regions"
    );
}

/// **THE PER-BLOCK ENTRY POINT REFUSES THE SHARED ARM.** `prove_from_witness`
/// cannot produce a shared block — the lookup is a LAYER object — and reaching
/// it with the flag on is a wiring defect, not a fallback. A silent fallback is
/// how a measurement comes to believe it timed one arm while it timed another.
#[test]
#[should_panic(expected = "SHARED-α arm is a LAYER object")]
fn the_per_block_prover_refuses_the_shared_arm() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    let p = params(2, 2, Some(0));
    let (s_max, rho) = witness(&p, 0x77, false);
    let wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&wit.cols[C_E], &pt), point: pt };
    let mut tp = Transcript::new(b"cwexp-shared-entry");
    let _ = prove_from_witness(&p, &tab, &wit, &claim, &mut tp, false);
}

/// **THE SHARED FLAG NEEDS THE TREE.** There is no table side to share on the
/// LogUp arm, and falling back would be a silent arm swap.
#[test]
#[should_panic(expected = "needs ZKML_WEXP_FTREE=1")]
fn the_shared_flag_without_the_tree_panics() {
    let _f = WexpFtreeOverride::on(false);
    let _s = WexpSharedAlphaOverride::on(true);
    let _ = wexp_shared_alpha_on();
}

/// **THE SHARED-α LAYER ROUND-TRIPS THROUGH THE WIRE, AND NO STRIDED BYTE FLIP
/// DECODES AND STILL VERIFIES** — `wire::VERSION` 24.
///
/// The `.zkp`-level gates for this arm are out of process
/// (`the_committed_wide_exp_arm_verifies_out_of_process`); what they cannot do
/// is walk the bytes. Two new codec paths landed with the arm — the third
/// `WexpLookup` discriminant over a bare `FTreeSideProof`, and
/// `FTreeSharedTableProof` on `AttnHalfProof` — and a codec that round-tripped
/// the struct while dropping a field would still re-encode to the bytes it
/// decoded. So: encode, decode, verify on a FRESH transcript, and then flip one
/// byte at a stride over BOTH objects and require that every flip either fails
/// to decode or is refused. Strided rather than exhaustive because the layer is
/// ~3 MB at this fixture and the property is uniform in the offset.
#[test]
fn a_shared_alpha_layer_round_trips_and_no_strided_byte_flip_verifies() {
    let _a = shared_on();
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0xF117);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let mut tp = Transcript::new(b"cwexp-shared-wire");
    let (proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");

    // Encode the whole layer: every block, then the layer's one table side.
    let mut bytes = Vec::new();
    for cp in &proofs {
        cp.put(&mut bytes);
    }
    shared.put(&mut bytes);
    let decode = |buf: &[u8]| -> Option<(Vec<CommittedWideExpProof>, FTreeSharedTableProof)> {
        let mut r = Reader::new(buf);
        let mut out = Vec::new();
        for _ in 0..3 {
            out.push(CommittedWideExpProof::get(&mut r).ok()?);
        }
        let sh = FTreeSharedTableProof::get(&mut r).ok()?;
        r.finish().ok()?;
        Some((out, sh))
    };
    let (back, back_shared) = decode(&bytes).expect("the honest layer decodes");
    let mut tv = Transcript::new(b"cwexp-shared-wire");
    assert!(
        shared_verify(&tab, &ps, &back, &back_shared, &claims, &mut tv).is_some(),
        "the DECODED layer must verify — a dropped field re-encodes to the bytes it decoded"
    );

    // STRIDED SINGLE-BYTE FLIPS. Never an accept, and never a panic.
    let stride = (bytes.len() / 512).max(1);
    let mut checked = 0usize;
    for off in (0..bytes.len()).step_by(stride) {
        let mut bad = bytes.clone();
        bad[off] ^= 0x01;
        if let Some((bp, bs)) = decode(&bad) {
            let mut tv = Transcript::new(b"cwexp-shared-wire");
            assert!(
                shared_verify(&tab, &ps, &bp, &bs, &claims, &mut tv).is_none(),
                "byte {off} flipped and the layer still VERIFIED"
            );
        }
        checked += 1;
    }
    assert!(checked > 100, "the strided walk did not run ({checked} offsets over {} B)", bytes.len());
}

// ---------------------------------------------------------------------------
// THE FUSED ARM — `ZKML_WEXP_FUSED`, `wire::VERSION` 26
// ---------------------------------------------------------------------------

/// One honest run under whichever arms the overrides select. Returns the
/// emitted claim, the denominators and the proof, or `None` if the prover
/// refused.
fn run_arm(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
    private: bool,
    domain: &'static [u8],
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof, EvalClaim<E>)> {
    let e_ref = reveal_exp(p, rho);
    let pt: Vec<E> = (0..p.n_vars())
        .map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4)))
        .collect();
    let exp_claim = EvalClaim {
        value: eval_base_at_ext(&e_ref, &pt),
        point: pt,
    };
    let mut tp = Transcript::new(domain);
    let (claim, d_int, proof) =
        prove_committed_wide_exp(p, tab, s_max, rho, &exp_claim, &mut tp, private)?;
    Some((claim, d_int, proof, exp_claim))
}

/// **THE LAYOUT IS THE WHOLE ARGUMENT: a boolean slot point selects exactly that
/// column.** `msg[slot·2^n + i]` makes each column a sub-cube, so the fusion's
/// multilinear extension at `[z ‖ bin(slot)]` IS that column's extension at `z`.
/// Everything else the fused arm does rests on this one identity, and it is
/// checked against the real message builders, not against a restatement.
#[test]
fn a_boolean_slot_point_selects_exactly_that_column() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x5107, false);
    let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest witness");

    let z: Vec<E> = (0..p.n_vars())
        .map(|k| crate::test_ext::ext(B::from(k as u64 + 3), B::from(k as u64 + 7)))
        .collect();
    let cnv = fused_col_n_vars(&p);
    let mut msg = super::fused_col_message(&wit.cols, cnv);
    assert_eq!(msg.len(), N_COLS << p.n_vars(), "the fusion is slot-major, the live slots first");
    // The commit's own zero-fill of the FILLER slot (#109 P6: 7 columns, 8 slots).
    msg.resize(1usize << cnv, B::zero());
    assert_eq!(
        eval_base_at_ext(&msg, &fused_point(&z, N_COLS, N_COL_SLOT_VARS)),
        E::zero(),
        "the filler slot is zero at every point"
    );
    for slot in 0..N_COLS {
        assert_eq!(
            eval_base_at_ext(&msg, &fused_point(&z, slot, N_COL_SLOT_VARS)),
            eval_base_at_ext(&wit.cols[slot], &z),
            "slot {slot}: the fused point does not name that column"
        );
    }

    // …and the row-arity half, where the limbs are zero-extended FIRST and the
    // fourth slot is filler no point selects.
    let sm_nv = sm_n_vars(p.n_row_vars, false);
    let zr: Vec<E> = (0..p.n_row_vars)
        .map(|k| crate::test_ext::ext(B::from(k as u64 + 5), B::from(1u64)))
        .collect();
    let zr = sm_point(&zr, p.n_row_vars, false);
    let smsg = super::fused_sm_message(&wit.sm, sm_nv);
    assert_eq!(smsg.len(), 1usize << (sm_nv + N_SM_SLOT_VARS));
    for slot in 0..N_SM_COLS {
        assert_eq!(
            eval_base_at_ext(&smsg, &fused_point(&zr, slot, N_SM_SLOT_VARS)),
            eval_base_at_ext(&wit.sm[slot], &zr[..p.n_row_vars]),
            "s_max slot {slot}: the fused point does not name that limb"
        );
    }
}

/// **THE HONEST FUSED BLOCK PROVES AND VERIFIES** — two commitments and two
/// batched openings where there were eleven and twenty-nine, on both privacy
/// classes (the `s_max` fusion HIDES under a private profile and the
/// element-arity one does not, which is why they are two commitments).
#[test]
fn the_fused_block_proves_and_verifies() {
    for private in [false, true] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(true);
        let p = params(3, 4, Some(8));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0xF05ED, false);
        let (claim, d_int, proof, exp_claim) =
            run_arm(&p, &tab, &s_max, &rho, private, b"cwexp-fused")
                .expect("the fused block proves");

        // The SHAPE is the arm: one root per arity, and not one separate opening
        // left anywhere.
        assert_eq!(
            proof.col_comms.len(),
            1,
            "the eight element-arity roots must be ONE"
        );
        assert_eq!(proof.sm_comms.len(), 1, "the three s_max roots must be ONE");
        assert!(
            proof.fused.is_some(),
            "the fused arm must carry its discharge"
        );
        for n in [
            proof.open_lk_proof.len(),
            proof.open_sm_lk_proof.len(),
            proof.open_d1_proof.len(),
            proof.open_zc_proof.len(),
            proof.e_at_proof.len(),
            proof.out_at_proof.len(),
            proof.sm_at_proof.len(),
        ] {
            assert_eq!(n, 0, "a per-site opening survived the fusion");
        }
        // …and every claim VALUE still travels, because the constraints read them.
        assert_eq!(proof.open_lk.len(), N_COLS);
        assert_eq!(proof.open_zc.len(), N_COLS);
        assert_eq!(proof.open_sm_lk.len(), N_SM_COLS);

        let mut tv = Transcript::new(b"cwexp-fused");
        let (vclaim, vd) =
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, private)
                .expect("the honest fused block must verify");
        assert_eq!(claim.point, vclaim.point);
        assert_eq!(claim.value, vclaim.value);
        assert_eq!(d_int, vd);
    }
}

/// **THE TWO COMMITMENT STRUCTURES AGREE ON THE VERDICT AND ON THE CLAIM.**
/// Fusing is a commitment-layer change: the emitted scaled claim is a function
/// of the WITNESS, so it must be the same object either way. (The POINT moves —
/// the two arms absorb different roots and a different number of openings — so
/// the claim is compared at its own point against the reveal path's matrix.)
#[test]
fn the_fused_and_as_built_arms_agree_on_the_verdict() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xA6E3E, false);
    let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
    let off = crate::stark::wide_exp_ext::mask_offset();
    let scaled: Vec<B> = (0..rho.len())
        .map(|i| {
            let (r, c) = (i / p.cols(), i % p.cols());
            let v = s_max[r] - crate::stark::wide_exp_ext::signed_field(rho[i]) * inv;
            if is_masked(p.mask, r, c) { v - off } else { v }
        })
        .collect();

    let mut points = Vec::new();
    let mut denoms = Vec::new();
    for fused in [false, true] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(fused);
        let (claim, d_int, proof, exp_claim) =
            run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-agree").expect("proves");
        assert_eq!(
            proof.fused.is_some(),
            fused,
            "the prover took the wrong commitment structure"
        );
        let mut tv = Transcript::new(b"cwexp-fused-agree");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some(),
            "fused={fused}: the honest proof must verify"
        );
        assert_eq!(
            claim.value,
            eval_base_at_ext(&scaled, &claim.point),
            "fused={fused}: the scaled claim is witness data and cannot move with the layout"
        );
        points.push(claim.point);
        denoms.push(d_int);
    }
    assert_eq!(denoms[0], denoms[1], "the denominators are witness data");
    assert_ne!(
        points[0], points[1],
        "the two structures absorb different roots and a different number of openings, so the \
         emitted point MUST differ — if this ever passes, one structure is not being run"
    );
}

/// **THE VERIFIER REFUSES THE COMMITMENT STRUCTURE ITS PROCESS DID NOT ASK FOR,
/// BOTH WAYS.** Same rule as the lookup arm, and for the same reason: which
/// structure ran is a property of the PROCESS, and accepting whichever arrives
/// makes the weaker of any future pair reachable for free. The screen is in
/// `verify_wexp_stage`, before a single root is absorbed.
#[test]
fn the_wexp_verifier_refuses_the_fused_arm_it_did_not_ask_for() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x6155, false);

    for proven in [false, true] {
        let (proof, exp_claim) = {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(proven);
            let (_, _, pr, ec) =
                run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-mismatch").expect("proves");
            assert_eq!(pr.fused.is_some(), proven);
            (pr, ec)
        };
        {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(proven);
            let mut tv = Transcript::new(b"cwexp-fused-mismatch");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some()
            );
        }
        {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(!proven);
            let mut tv = Transcript::new(b"cwexp-fused-mismatch");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
                "proven={proven}: a verifier must refuse the structure its own process did not select"
            );
        }
    }
}

/// **A CLAIM ON THE WRONG SLOT IS REFUSED.** The one failure mode fusion
/// introduces that per-column commitments could not have: every claim now lives
/// on the SAME polynomial and is told apart only by its slot bits. Swapping two
/// columns' values swaps which sub-cube each claim names, and the batched
/// opening must catch it.
#[test]
fn a_fused_claim_on_the_wrong_slot_is_refused() {
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x5107F, false);
    let (_, _, proof, exp_claim) =
        run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-slot").expect("proves");

    let mut bad = proof;
    assert_ne!(
        bad.open_lk[C_LO], bad.open_lk[C_HI],
        "fixture: the two columns must differ"
    );
    bad.open_lk.swap(C_LO, C_HI);
    let mut tv = Transcript::new(b"cwexp-fused-slot");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &bad, false).is_none(),
        "two claims exchanged between slots must be refused — the fusion is one polynomial and \
         the slot bits are the only thing that tells its columns apart"
    );
}

/// **#109 P2 (wire v32): THE SLOT-COLLAPSE HOLES ARE BOUND.** The element
/// batch is slot-collapsed: the proof carries the 21 slot values no claim
/// names, and every one of them is weighed at `ρ`. Altering any one, or
/// shipping one too few, must be refused by the whole block verifier — on the
/// open class and under the hiding pad.
#[test]
fn a_fused_slot_collapse_hole_altered_or_missing_is_refused() {
    for (act, private) in [(false, false), (true, true)] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(true);
        let _h = WexpActHideOverride::on(act);
        let p = params(2, 3, Some(4));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0x5107C, false);
        let fresh = || run_arm(&p, &tab, &s_max, &rho, private, b"cwexp-fused-holes").expect("proves");
        let (_, _, proof, exp_claim) = fresh();
        let n_holes = proof.fused.as_ref().unwrap().col_extra.len();
        assert_eq!(n_holes, 21, "7 live slots x 6 points - 21 claims (the filler slot is no hole, #109 P6)");
        let mut tv = Transcript::new(b"cwexp-fused-holes");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, private).is_some(),
            "CONTROL: the honest block verifies"
        );
        for h in [0, n_holes / 2, n_holes - 1] {
            let mut bad = fresh().2;
            bad.fused.as_mut().unwrap().col_extra[h] += crate::goldilocks::lift(B::from(1u64));
            let mut tv = Transcript::new(b"cwexp-fused-holes");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &bad, private).is_none(),
                "act={act}: an altered slot-collapse hole {h} must be refused"
            );
        }
        let mut bad = fresh().2;
        bad.fused.as_mut().unwrap().col_extra.pop();
        let mut tv = Transcript::new(b"cwexp-fused-holes");
        assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &bad, private).is_none());
    }
}

/// Unknowns pinned by `rows` (base-field coefficient rows over `u` unknowns):
/// RREF, then a pivot is DETERMINED iff its row is zero on every free column.
fn determined_entries(mut rows: Vec<Vec<B>>, u: usize) -> usize {
    rows.retain(|r| r.iter().any(|x| !x.is_zero()));
    let mut piv = Vec::new();
    for c in 0..u {
        let r = piv.len();
        let Some(k) = (r..rows.len()).find(|&k| !rows[k][c].is_zero()) else { continue };
        rows.swap(r, k);
        let inv = rows[r][c].inverse().unwrap();
        rows[r].iter_mut().for_each(|x| *x *= inv);
        let pr = rows[r].clone();
        for (k, row) in rows.iter_mut().enumerate() {
            let f = row[c];
            if k != r && !f.is_zero() {
                row.iter_mut().zip(&pr).for_each(|(x, &y)| *x -= f * y);
            }
        }
        piv.push(c);
        if piv.len() == rows.len() {
            break;
        }
    }
    let mut is_piv = vec![false; u];
    piv.iter().for_each(|&c| is_piv[c] = true);
    (0..piv.len()).filter(|&i| rows[i].iter().enumerate().all(|(c, x)| is_piv[c] || x.is_zero())).count()
}

/// **#109 P2 RED TEAM — THE SLOT-COLLAPSED BATCH ON A HIDING COLUMN YIELDS ZERO
/// ENTRIES TO LINEAR EXTRACTION**, in the style of `redteam_acthide`.
///
/// Under `ZKML_HIDE=activations` (every private bundle once #112 lands) the
/// element fusion is a HIDING commitment opened ONCE per block, so the pad's
/// `K·T` (channel C) and the mask row (channel B) leave the verifier exactly the
/// values. P2 publishes all `N_COLS · m` slot values at the `m` claim points
/// (claims + 21 holes since #109 P6), the `n` round polys of the collapsed sum-check (linear
/// in the columns, because `w` is public), and the opening's value. This test
/// assembles EVERY one of those as a base-field row over the block's unknowns
/// (the 7 private columns; `C_MM` is public), and solves.
///
/// * the real block (the acthide fixture, hiding and private, proved and
///   verified, 21 holes) recovers **0** entries;
/// * CONTROL, mask row removed (channel B): the unmasked row an open
///   opening would ship at the same point recovers EVERY entry, so the
///   solver works on this data;
/// * CONTROL, over budget: `2^(n−1)` extra points with every slot revealed recover
///   every entry, so the margin really is the count that
///   [`zkml_reduction::committed_wide_exp::COL_EVALS_MAX`] pins.
#[test]
fn a_p2_hiding_column_yields_zero_entries_to_linear_extraction() {
    use crate::stark::attn::ext::prove_batch_slots_collapsed_ext;
    use zkml_reduction::stark::attn::ext::{absorb_eval_claims, eq_weights_ext, slot_collapse, slot_layout};
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);
    let _h = WexpActHideOverride::on(true);
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xAC7_1DE, false);
    // The real block: proved, verified, hiding, one opening, 21 holes.
    let (_, _, proof, exp_claim) =
        run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-p2-extract").expect("proves");
    assert!(proof.col_comms[0].hide, "the activation class must ENGAGE");
    let f = proof.fused.as_ref().unwrap();
    assert!(f.col_open.mask_parts().0.is_some(), "the opening carries its mask row");
    assert_eq!(f.col_extra.len(), 21);
    let mut tv = Transcript::new(b"cwexp-p2-extract");
    assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true).is_some());

    // The same columns, through the shipped P2 body, at the per-block slot
    // pattern (lk, τ, row, zlo, exp, pt_s), so every functional is in hand.
    let wit = build_witness(&p, &tab, &s_max, &rho).expect("honest witness");
    let n = p.n_vars();
    let cnv = fused_col_n_vars_at(&p, true);
    let len = 1usize << n;
    let pattern: [&[usize]; 6] = [&[0, 1, 2, 3, 4, 5, 6], &[C_E, C_ZM], &[C_ATT, C_E], &[0, 1, 2, 3, 4, 5, 6], &[C_E], &[C_LO, C_HI]];
    // Generic points (a structured family, e.g. affine in `k`, spans only
    // degree-`n` worth of `eq` vectors and would flatter the gate).
    let point = |k: usize, j: usize| {
        use ark_ff::UniformRand;
        use ark_std::rand::SeedableRng;
        let rng = &mut ark_std::rand::rngs::StdRng::seed_from_u64(((k as u64) << 16) | j as u64);
        crate::test_ext::ext_draw(|| B::rand(rng))
    };
    let mut claims = Vec::new();
    for (k, ss) in pattern.iter().enumerate() {
        let z: Vec<E> = (0..n).map(|j| point(k, j)).collect();
        for &s in *ss {
            claims.push(EvalClaim { point: fused_point(&z, s, N_COL_SLOT_VARS), value: eval_base_at_ext(&wit.cols[s], &z) });
        }
    }
    let claims = fused_col_claims(claims, cnv);
    let cols: Vec<&[B]> = wit.cols.iter().map(|c| c.as_slice()).collect();
    let mut tp = Transcript::new(b"p2-extract");
    let (_c, pf, extra) = prove_batch_slots_collapsed_ext(&cols, n, N_COL_SLOT_VARS, cnv, &claims, &mut tp);
    assert_eq!(claims.len() + extra.len(), N_COLS * pattern.len());
    assert!(claims.len() + extra.len() <= zkml_reduction::committed_wide_exp::COL_EVALS_MAX);
    // THE PIN: 7 points on the shared arm × 7 columns = 49 evaluations (56
    // before #109 P6 dropped the public `mm`). Moving it is a re-pricing of the
    // hiding column, not a refactor.
    assert_eq!(zkml_reduction::committed_wide_exp::COL_EVALS_MAX, 49);
    // Replay the verifier for ρ, α and the round challenges.
    let layout = slot_layout(n, N_COL_SLOT_VARS, N_COLS, cnv, &claims).unwrap();
    let mut t = Transcript::new(b"p2-extract");
    let (rho_s, collapsed) = slot_collapse(&mut t, &claims, &layout, N_COL_SLOT_VARS, &extra).unwrap();
    absorb_eval_claims(&mut t, &collapsed);
    let alpha = challenge_goldilocks2(&mut t);
    let mut target = E::zero();
    let mut w = vec![E::zero(); len];
    let mut pw = crate::goldilocks::lift(B::from(1u64));
    for c in &collapsed {
        target += pw * c.value;
        for (d, e) in w.iter_mut().zip(eq_weights_ext(&c.point)) {
            *d += pw * e;
        }
        pw *= alpha;
    }
    let (r, _) = crate::sumcheck_ext::verify_ext(target, n, &pf.sumcheck, &mut t).expect("batch verifies");
    let er = eq_weights_ext(&rho_s);
    let g: Vec<E> = (0..len).map(|i| (0..N_COLS).fold(E::zero(), |a, s| a + er[s] * lift(wit.cols[s][i]))).collect();

    // Unknowns: the 7 committed columns, all PRIVATE (the public `mm` is not
    // committed since #109 P6, wire v33).
    let priv_slots: Vec<usize> = (0..N_COLS).collect();
    let u = priv_slots.len() * len;
    // One Ext functional with per-slot coefficient vectors -> EXT_DEGREE base rows.
    let rows_of = |coef: &dyn Fn(usize, usize) -> E| -> [Vec<B>; EXT_DEGREE] {
        let mut out: [Vec<B>; EXT_DEGREE] = std::array::from_fn(|_| vec![B::zero(); u]);
        for (q, &s) in priv_slots.iter().enumerate() {
            for i in 0..len {
                let c = ext_coords(&coef(s, i));
                for part in 0..EXT_DEGREE {
                    out[part][q * len + i] = c[part];
                }
            }
        }
        out
    };
    let mut rows: Vec<Vec<B>> = Vec::new();
    // (1) claims + holes: every slot at every point.
    for z in &layout.points {
        let ez = eq_weights_ext(z);
        for &s in &priv_slots {
            rows.extend(rows_of(&|s2, i| if s2 == s { ez[i] } else { E::zero() }));
        }
    }
    // (2) the round polys, each evaluation a functional of g (w is public);
    // reconstructed and CHECKED against the shipped evaluations.
    let mut wf = w.clone();
    for j in 0..n {
        let eqlo = eq_weights_ext(&r[..j]);
        for (ti, &te) in [E::zero(), crate::goldilocks::lift(B::from(1u64)), crate::goldilocks::lift(B::from(2u64))].iter().enumerate() {
            let one = crate::goldilocks::lift(B::from(1u64));
            let cg: Vec<E> = (0..len)
                .map(|i| {
                    let (lo, y) = (i & ((1 << j) - 1), i >> j);
                    let x = y >> 1;
                    let wv = (one - te) * wf[2 * x] + te * wf[2 * x + 1];
                    eqlo[lo] * if y & 1 == 0 { one - te } else { te } * wv
                })
                .collect();
            let got = cg.iter().zip(&g).fold(E::zero(), |a, (c, v)| a + *c * *v);
            assert_eq!(got, pf.sumcheck.round_polys[j][ti], "round {j} eval {ti} is not this functional");
            rows.extend(rows_of(&|s, i| er[s] * cg[i]));
        }
        wf = crate::sumcheck_ext::fold_ext(&wf, r[j]);
    }
    // (3) the opening's value, at r ‖ ρ ‖ 0.
    let erf = eq_weights_ext(&r);
    rows.extend(rows_of(&|s, i| er[s] * erf[i]));
    let n_rows = rows.len();
    let got = determined_entries(rows.clone(), u);
    eprintln!(
        "[M] P2 hiding block, n_vars {n}, m {} points: {} Ext evaluations + {} round-poly \
         evaluations + 1 opening value = {n_rows} base rows over {u} private unknowns -> {got} entries recovered",
        layout.points.len(),
        N_COLS * layout.points.len(),
        3 * n
    );
    assert_eq!(got, 0, "a P2 hiding block handed {got} column entries to linear extraction");
    assert!(
        EXT_DEGREE * (layout.points.len() + 2 * n) < len,
        "the per-slot budget EXT_DEGREE(m + 2n) < 2^n_vars is what keeps every slot underdetermined"
    );

    // CONTROL (channel B): the UNMASKED row an open opening would ship at r ‖ ρ ‖ 0.
    let pt = zkml_reduction::stark::attn::ext::slot_collapsed_point(&r, &rho_s, cnv);
    let lc = zkml_reduction::hash_pcs::lc_split(cnv, QUERIES);
    let (eq_row, m_cols) = (eq_weights_ext(&pt[lc..]), 1usize << lc);
    let mut ctl = rows.clone();
    for jc in 0..m_cols {
        // v[jc] = Σ_row eq_row[row]·msg[row·m_cols + jc]; msg index = s·2^n + i.
        ctl.extend(rows_of(&|s, i| {
            let idx = s * len + i;
            if idx % m_cols == jc { eq_row[idx / m_cols] } else { E::zero() }
        }));
    }
    assert_eq!(determined_entries(ctl, u), u, "CONTROL: an unmasked row must hand over the column");

    // CONTROL (over budget): 2^(n−1) more points, every slot revealed.
    let mut over = rows;
    for k in 0..len / 2 {
        let ez = eq_weights_ext(&(0..n).map(|j| point(k + 100, j)).collect::<Vec<_>>());
        for &s in &priv_slots {
            over.extend(rows_of(&|s2, i| if s2 == s { ez[i] } else { E::zero() }));
        }
    }
    assert_eq!(determined_entries(over, u), u, "CONTROL: past the budget the column falls");
}

/// **A FUSED COLUMN ALTERED AFTER THE ROOT IS REFUSED.** The root from one
/// witness, the claims from another: every value is internally consistent and
/// every constraint is satisfiable, and the batched opening is what refuses it.
#[test]
fn a_fused_root_from_another_witness_is_refused() {
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s0, r0) = witness(&p, 0x8007A, false);
    let (s1, r1) = witness(&p, 0x9007A, false);
    let (_, _, a, exp_a) = run_arm(&p, &tab, &s0, &r0, false, b"cwexp-fused-root").expect("proves");
    let (_, _, b, _) = run_arm(&p, &tab, &s1, &r1, false, b"cwexp-fused-root").expect("proves");
    assert_ne!(
        a.col_comms[0].root, b.col_comms[0].root,
        "fixture: the two runs must differ"
    );

    let mut bad = a;
    bad.col_comms[0] = b.col_comms[0].clone();
    let mut tv = Transcript::new(b"cwexp-fused-root");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_a, &mut tv, &bad, false).is_none(),
        "a fused root that is not the root of the column the claims came from must be refused"
    );
}

/// **THE THREE WIDE-EXP FORGERIES, UNDER THE FUSION.** The twin of
/// `the_three_wexp_forgeries_are_refused_under_the_tree_too`: a second
/// commitment structure is dangerous for exactly one reason, that it quietly
/// accepts what the first refuses.
#[test]
fn the_three_wexp_forgeries_are_refused_under_the_fused_arm_too() {
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);

    // 1. `causal_attained` — refused at witness build, which no layout changes.
    {
        let p = params(2, 3, Some(4));
        let tab = TabExp::new(CFG).unwrap();
        let (mut s_max, mut rho) = witness(&p, 0x5eed, false);
        let (row, target) = (0usize, 5usize);
        let shift = rho[row * p.cols() + target];
        let inv = crate::wide::pow2::<B>(-(p.cfg.frac_bits as i32));
        s_max[row] -= crate::stark::wide_exp_ext::signed_field(shift) * inv;
        for c in 0..p.cols() {
            rho[row * p.cols() + c] -= shift;
        }
        assert!(
            build_witness(&p, &tab, &s_max, &rho).is_none(),
            "the fused arm does not change what is WITNESSABLE"
        );
    }

    // 2. A tampered denominator.
    {
        let p = params(2, 2, Some(0));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0xD, false);
        let (_, _, mut proof, exp_claim) =
            run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-test").expect("proves");
        assert!(proof.fused.is_some(), "fixture: the fused arm must be live");
        proof.denom[0] += 1;
        let mut tv = Transcript::new(b"cwexp-test");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
            "a denominator that is not the committed row sum must be refused under the fusion too"
        );
    }

    // 3. A forged mask column.
    {
        let p = params(2, 3, Some(4));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0x11, false);
        let mut wit = build_witness(&p, &tab, &s_max, &rho).unwrap();
        for v in wit.mm.iter_mut() {
            *v = B::from(0u64);
        }
        let e_ref = reveal_exp(&p, &rho);
        let pt: Vec<E> = (0..p.n_vars())
            .map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4)))
            .collect();
        let exp_claim = EvalClaim {
            value: eval_base_at_ext(&e_ref, &pt),
            point: pt,
        };
        let mut tp = Transcript::new(b"cwexp-test");
        let Some((_, _, proof)) = prove_from_witness(&p, &tab, &wit, &exp_claim, &mut tp, false)
        else {
            return; // the prover refused first, which is also a refusal
        };
        let mut tv = Transcript::new(b"cwexp-test");
        assert!(
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_none(),
            "a committed mask column that is not the public causal indicator must be refused \
             under the fusion too"
        );
    }
}

/// **THE NON-DEFAULT SURVIVES THE PROVER'S PARALLEL REGIONS.**
/// `wexp_fused_on` is read in `stage_wexp_block`, which is one line above the
/// Ligero commits' rayon regions; a read that drifted into one would see the
/// DEFAULT and silently produce the as-built structure on a run that asked for
/// the fusion — a measurement believing it timed the fused arm while it timed
/// the old one. Same gate as `the_wexp_ftree_arm_survives_the_parallel_region`.
#[test]
fn the_fused_arm_survives_the_parallel_region() {
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x9A9F, false);

    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);
    assert!(
        wexp_fused_on(),
        "the NON-default must be live on this thread"
    );
    assert!(
        !std::thread::spawn(wexp_fused_on).join().unwrap(),
        "a thread-local does not cross a thread boundary — rayon's workers are such threads"
    );
    let (_, _, proof, exp_claim) =
        run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-par").expect("proves");
    assert!(
        proof.fused.is_some(),
        "the NON-default must survive the prover's parallel regions"
    );
    let mut tv = Transcript::new(b"cwexp-fused-par");
    assert!(verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some());
}

/// **THE FUSED ARM ROUND-TRIPS THROUGH THE WIRE, THE TAG BYTE IS BOUND, AND NO
/// STRIDED BYTE FLIP VERIFIES** — `wire::VERSION` 26.
#[test]
fn the_fused_arm_round_trips_through_the_wire_and_no_byte_flip_verifies() {
    use zkml_reduction::proof_wire::ProofWire;
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(true);
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x912E, false);
    let (_, _, proof, exp_claim) =
        run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-wire").expect("proves");

    let mut bytes = Vec::new();
    proof.put(&mut bytes);
    let back = cwexp_decode(&bytes).expect("the honest fused proof decodes");
    assert!(back.fused.is_some(), "the fused arm must survive the codec");
    let mut tv = Transcript::new(b"cwexp-fused-wire");
    assert!(
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &back, false).is_some(),
        "the DECODED fused proof must verify — a dropped field re-encodes to other bytes"
    );

    // …and the as-built proof's tag byte is the OTHER value, so the two are not
    // one encoding with a different reading.
    let as_built = {
        let _c2 = CommittedWideExpOverride::on(true);
        let _g = WexpFusedOverride::on(false);
        let (_, _, pr, _) =
            run_arm(&p, &tab, &s_max, &rho, false, b"cwexp-fused-wire").expect("proves");
        let mut b = Vec::new();
        pr.put(&mut b);
        b
    };
    assert_ne!(
        as_built.last(),
        bytes.last(),
        "the two structures must not encode alike"
    );

    let stride = (bytes.len() / 512).max(1);
    let mut checked = 0usize;
    for off in (0..bytes.len()).step_by(stride) {
        let mut bad = bytes.clone();
        bad[off] ^= 0x01;
        if let Ok(bp) = cwexp_decode(&bad) {
            let mut tv = Transcript::new(b"cwexp-fused-wire");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &bp, false).is_none(),
                "byte {off} flipped and the fused block still VERIFIED"
            );
        }
        checked += 1;
    }
    assert!(
        checked > 100,
        "the strided walk did not run ({checked} offsets over {} B)",
        bytes.len()
    );
}

/// **THE MEASUREMENT** — the fused block against the as-built one, on the real
/// codec, at the gate fixture's shape. The reference-shape projection is
/// `examples/ligero_aspect_probe -- layer`; this is the gate that the direction
/// is the measured one on a real proof, not a formula.
#[test]
fn the_fused_block_is_smaller_on_the_wire() {
    use zkml_reduction::proof_wire::ProofWire;
    let p = params(4, 5, Some(16));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x512E, false);
    let mut sizes = Vec::new();
    let mut walls = Vec::new();
    for fused in [false, true] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(fused);
        // MIN OF THREE, one process, the two arms alternating in it — a single
        // wall on a shared laptop is noise, and two walls from two processes
        // are two machines.
        let (mut pw, mut vw) = (f64::MAX, f64::MAX);
        let mut bytes = 0usize;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let (_, _, proof, exp_claim) =
                run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-fused-size").expect("proves");
            pw = pw.min(t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            let mut tv = Transcript::new(b"cwexp-fused-size");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true).is_some(),
                "a number off a rejected proof is worthless"
            );
            vw = vw.min(t0.elapsed().as_secs_f64());
            let mut b = Vec::new();
            proof.put(&mut b);
            bytes = b.len();
        }
        sizes.push(bytes);
        walls.push((pw, vw));
    }
    let (built, fused) = (sizes[0], sizes[1]);
    assert!(
        fused < built,
        "the fused block must be SMALLER: as built {built} B, fused {fused} B"
    );
    println!(
        "wexp block at the gate fixture, private-weights, min of 3:\n  \
         bytes  {built} -> {fused} B  ({:.2}x SMALLER)\n  \
         prove  {:.4} -> {:.4} s  ({:.2}x)\n  \
         verify {:.4} -> {:.4} s  ({:.2}x)",
        built as f64 / fused as f64,
        walls[0].0,
        walls[1].0,
        walls[0].0 / walls[1].0,
        walls[0].1,
        walls[1].1,
        walls[0].1 / walls[1].1,
    );
}

/// **THE FUSION COMPOSES WITH THE SHARED-α LAYER — the arm the private bundles
/// actually run.** The two flags touch different layers of the same block:
/// `ZKML_WEXP_SHARED_ALPHA` shares the fraction tree's TABLE SIDE across a
/// layer, `ZKML_WEXP_FUSED` fuses that block's COMMITMENTS. Neither reads the
/// other, which is precisely why the pair needs a gate rather than an argument.
#[test]
fn the_fused_arm_composes_with_the_shared_alpha_layer() {
    let _c = CommittedWideExpOverride::on(true);
    let _a = shared_on();
    let _f = WexpFusedOverride::on(true);
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0xF05ED17);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();

    let mut tp = Transcript::new(b"cwexp-shared-fused");
    let (proofs, shared) =
        shared_prove(&tab, &blocks, &claims, &mut tp).expect("the honest fused layer proves");
    for cp in &proofs {
        assert_eq!(cp.lookup.arm(), WexpArm::FTreeShared, "every block carries a witness side");
        assert!(cp.fused.is_some(), "every block must carry the fused discharge");
        assert_eq!(cp.col_comms.len(), 1);
        assert_eq!(cp.sm_comms.len(), 1);
    }
    let mut tv = Transcript::new(b"cwexp-shared-fused");
    let out = shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv)
        .expect("the honest fused shared-α layer must verify");
    assert_eq!(out.len(), blocks.len());
}

// ---------------------------------------------------------------------------
// THE ACTIVATION HIDING CLASS — `ZKML_HIDE=activations`, gated on the fusion
// ---------------------------------------------------------------------------

/// The shape the fused ELEMENT-arity commitment is committed at under `hide`,
/// as `(n_vars, m_cols, m_rows, pad)` — derived from the shipped constants, not
/// from the proof, so a gate that reads it off the proof is comparing against
/// something.
fn fused_col_shape(p: &WexpParams, hide: bool) -> (usize, usize, usize, usize) {
    use zkml_reduction::hash_pcs::{lc_split, pad_len};
    let nv = fused_col_n_vars_at(p, hide);
    let lc = lc_split(nv, QUERIES);
    (nv, 1usize << lc, 1usize << (nv - lc), pad_len(nv, QUERIES, hide))
}

/// **THE HONEST BLOCK PROVES AND VERIFIES WITH THE ACTIVATION CLASS ON, AND THE
/// PAD AND MASK ROW ARE ON EXACTLY THE RUNS THAT ASKED FOR THEM.**
///
/// All four cells of (class, privacy), because the class is a CONJUNCTION
/// (`fused_col_hides`): asking for it on an `open` run must buy nothing, and a
/// private run without it must stay exactly where the fused arm landed.
#[test]
fn the_activation_hiding_class_proves_and_verifies_under_the_fusion() {
    for act in [false, true] {
        for private in [false, true] {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(true);
            let _h = WexpActHideOverride::on(act);
            let p = params(3, 4, Some(8));
            let tab = TabExp::new(CFG).unwrap();
            let (s_max, rho) = witness(&p, 0xAC7_1DE, false);
            let (claim, d_int, proof, exp_claim) =
                run_arm(&p, &tab, &s_max, &rho, private, b"cwexp-acthide")
                    .expect("the block proves with the activation class on");

            let want = act && private;
            assert_eq!(
                fused_col_hides(private, act),
                want,
                "act={act} private={private}: the class is the CONJUNCTION"
            );
            let f = proof.fused.as_ref().expect("the fused discharge");
            assert_eq!(
                proof.col_comms[0].hide, want,
                "act={act} private={private}: the fused element commitment's class"
            );
            let (nv, m_cols, m_rows, pad) = fused_col_shape(&p, want);
            assert_eq!(
                f.col_open.v().len(),
                m_cols + pad,
                "act={act} private={private}: the batched opening's row is `m_cols + pad` \
                 (n_vars {nv}, m_rows {m_rows})"
            );
            assert_eq!(
                f.col_open.mask_parts().0.is_some(),
                want,
                "act={act} private={private}: the mask row is on exactly when the class is"
            );
            assert_eq!(
                pad > 0,
                want,
                "act={act} private={private}: a hiding commitment with no pad would be a \
                 promise `hiding_is_a_promise_here` refuses"
            );
            // …and the `s_max` fusion is UNMOVED by this class: it hides off
            // `private` alone, which is why it is a second commitment.
            assert_eq!(
                proof.sm_comms[0].hide, private,
                "act={act} private={private}: the s_max fusion's class is the RUN's, not this \
                 flag's"
            );

            let mut tv = Transcript::new(b"cwexp-acthide");
            let (vclaim, vd) =
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, private)
                    .expect("the honest block must verify with the class on");
            assert_eq!(claim.point, vclaim.point);
            assert_eq!(claim.value, vclaim.value);
            assert_eq!(d_int, vd);
        }
    }
}

/// **THE CLASS COMPOSES WITH THE SHARED-α LAYER** — the arm a private bundle
/// would actually run. `ZKML_WEXP_SHARED_ALPHA` multiplies the claims the
/// element fusion carries (one lookup set per α); this class changes the
/// commitment those claims are discharged against. Neither reads the other,
/// which is why the pair needs a gate rather than an argument.
#[test]
fn the_activation_hiding_class_composes_with_the_shared_alpha_layer() {
    let _c = CommittedWideExpOverride::on(true);
    let _a = shared_on();
    let _f = WexpFusedOverride::on(true);
    let _h = WexpActHideOverride::on(true);
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0xAC7_A1FA);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();

    let mut tp = Transcript::new(b"cwexp-acthide-shared");
    let (proofs, shared) = shared_prove_at(&tab, &blocks, &claims, &mut tp, true)
        .expect("the honest hiding fused layer proves");
    for (cp, p) in proofs.iter().zip(&ps) {
        assert_eq!(cp.lookup.arm(), WexpArm::FTreeShared);
        let f = cp.fused.as_ref().expect("every block carries the fused discharge");
        assert!(cp.col_comms[0].hide, "every element fusion must hide under the class");
        let (_, m_cols, _, pad) = fused_col_shape(p, true);
        assert_eq!(f.col_open.v().len(), m_cols + pad);
        assert!(f.col_open.mask_parts().0.is_some(), "and carry its mask row");
    }
    let mut tv = Transcript::new(b"cwexp-acthide-shared");
    let out = shared_verify_at(&tab, &ps, &proofs, &shared, &claims, &mut tv, true, ps.len())
        .expect("the honest hiding fused shared-α layer must verify");
    assert_eq!(out.len(), blocks.len());
}

/// **THE VERIFIER REFUSES A FUSED ELEMENT COMMITMENT OF THE WRONG CLASS, BOTH
/// WAYS.** The class is DERIVED — never decoded — so the two sides either agree
/// or the opening does not check: an open commitment where hiding is expected
/// ships a row of `m_cols` where `m_cols + pad` is read and no mask root at all,
/// and a hiding one where open is expected does the same with the sign flipped.
/// Same rule as the arm screens, and the same reason: accepting whichever
/// arrives would make the weaker configuration reachable for free — here, an
/// UNHIDDEN activation column under a profile that asked for the pad.
#[test]
fn the_verifier_refuses_a_fused_element_commitment_of_the_wrong_class() {
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xC1A55, false);

    for proven in [false, true] {
        let (proof, exp_claim) = {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(true);
            let _h = WexpActHideOverride::on(proven);
            let (_, _, pr, ec) = run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-acthide-class")
                .expect("proves");
            assert_eq!(pr.col_comms[0].hide, proven, "fixture: the prover took the class");
            (pr, ec)
        };
        {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(true);
            let _h = WexpActHideOverride::on(proven);
            let mut tv = Transcript::new(b"cwexp-acthide-class");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true).is_some(),
                "control: the matching class must verify"
            );
        }
        {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(true);
            let _h = WexpActHideOverride::on(!proven);
            let mut tv = Transcript::new(b"cwexp-acthide-class");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true).is_none(),
                "proven={proven}: a verifier must refuse an element commitment of the class \
                 its own process did not derive"
            );
        }
    }
}

/// **THE CLASS WITHOUT THE FUSION IS REFUSED BY NAME, ON THE PROVER.** The
/// per-column version is eight pads and 29 mask rows per block — the +13 % path
/// `docs/findings/activation-commitment-hiding.md` §6.2 declined — and serving
/// it silently is charging a price nobody approved. The read is hoisted ABOVE
/// the arm branch in `stage_wexp_block` precisely so this fires.
#[test]
#[should_panic(expected = "needs ZKML_WEXP_FUSED=1")]
fn the_activation_hiding_class_is_refused_without_the_fusion() {
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(false);
    let _h = WexpActHideOverride::on(true);
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xB0B, false);
    let _ = run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-acthide-nofuse");
}

/// …and on the AUDITOR, which derives the same class from the same flags.
#[test]
#[should_panic(expected = "needs ZKML_WEXP_FUSED=1")]
fn the_activation_hiding_class_is_refused_without_the_fusion_on_the_verifier_too() {
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0xB0B, false);
    let (proof, exp_claim) = {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(false);
        let (_, _, pr, ec) =
            run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-acthide-nofuse-v").expect("proves");
        (pr, ec)
    };
    let _c = CommittedWideExpOverride::on(true);
    let _f = WexpFusedOverride::on(false);
    let _h = WexpActHideOverride::on(true);
    let mut tv = Transcript::new(b"cwexp-acthide-nofuse-v");
    let _ = verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true);
}

/// **FLAG OFF, NOT ONE BYTE MOVES.** The whole class is
/// `committed_rowscale::n_pad_vars` returning 0, a `resize` that is a no-op and
/// `pad_len` returning 0, so the fused arm with the class unset must encode to
/// exactly the bytes it encoded to before the class existed.
///
/// **Byte equality is asserted on the `open` run only, and that is the rule and
/// not a dodge.** Under a private profile the `s_max` fusion already HIDES, and
/// a hiding commitment draws fresh OS entropy per commit: its root, every
/// Fiat-Shamir image downstream of it and — since the varint codec — the very
/// LENGTH of the encoding differ run to run. That is why no golden is pinned
/// under hiding. What is asserted there instead is the STRUCTURE the class
/// would move: the element fusion's commitment class, its batched opening's row
/// width, and the absence of its mask row.
#[test]
fn the_activation_hiding_class_is_byte_identical_when_unset() {
    use zkml_reduction::proof_wire::ProofWire;
    let p = params(3, 4, Some(8));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x0FF_0FF, false);
    for private in [false, true] {
        let run = |act: Option<bool>| {
            let _c = CommittedWideExpOverride::on(true);
            let _f = WexpFusedOverride::on(true);
            // `None` is the SHIPPED read — no override at all, i.e. the
            // environment, which is unset in the suite.
            let _h = act.map(WexpActHideOverride::on);
            let (_, _, pr, _) = run_arm(&p, &tab, &s_max, &rho, private, b"cwexp-acthide-off")
                .expect("proves");
            let mut b = Vec::new();
            pr.put(&mut b);
            (pr, b)
        };
        let (pa, ba) = run(Some(false));
        let (pb, bb) = run(None);
        if private {
            let (fa, fb) = (pa.fused.as_ref().unwrap(), pb.fused.as_ref().unwrap());
            assert!(!pa.col_comms[0].hide, "the class OFF is an OPEN element fusion");
            assert!(!pb.col_comms[0].hide);
            assert_eq!(fa.col_open.v().len(), fb.col_open.v().len());
            let (_, m_cols, _, pad) = fused_col_shape(&p, false);
            assert_eq!(fa.col_open.v().len(), m_cols + pad);
            assert!(pad == 0 && fa.col_open.mask_parts().0.is_none());
            assert!(fb.col_open.mask_parts().0.is_none());
        } else {
            assert_eq!(
                ba, bb,
                "the class OFF must be the shipped read, byte for byte, on the open run"
            );
        }
    }
}

/// **THE OPENING METER UNDER THE CLASS, AT BOTH PRIVACY CLASSES.**
///
/// `charge_open` is a PANIC and not a `Result`, so half this gate is that the
/// prove returns at all. The other half is that the meter is LIVE — `pad_cols`
/// is genuinely non-zero on the element fusion once the class is on, which is
/// the condition under which the counter is worth anything — and that the
/// family's count is what the fused arm says it is: ONE batched opening per
/// commitment per block, against `K_MAX_OPENINGS` = 6.
///
/// **This is the headroom the pre-fusion arm did not have.** Under the shared-α
/// arm without the fusion, `C_E` sits EXACTLY on 6
/// (`redteam_sharedalpha::the_opening_meter_is_re_priced_for_two_alphas_at_both_privacy_classes`)
/// and survives only because the element columns are OPEN, so the charge is
/// skipped; hiding them there would panic on the sixth. Fused, the whole family
/// is one opening and the ceiling is five openings away.
#[test]
fn the_opening_meter_under_the_activation_hiding_class() {
    use zkml_reduction::hash_pcs::K_MAX_OPENINGS;
    let _c = CommittedWideExpOverride::on(true);
    let _a = shared_on();
    let _f = WexpFusedOverride::on(true);
    let _h = WexpActHideOverride::on(true);
    let tab = TabExp::new(CFG).unwrap();

    for private in [false, true] {
        let (blocks, claims) = layer_fixture(&tab, 0xAC7_3E7E);
        let mut tp = Transcript::new(b"cwexp-acthide-meter");
        let (proofs, _shared) = shared_prove_at(&tab, &blocks, &claims, &mut tp, private)
            .expect("the honest layer proves under the class at both privacy classes");

        for (cp, (p, _)) in proofs.iter().zip(&blocks) {
            // Every claim the block raises — 2·N_COLS + D1 + 1 + 3 per lookup
            // instance's worth of lookup claims — is discharged by ONE opening.
            let ni = cp.open_lk.len() / N_COLS;
            assert_eq!(
                ni,
                zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES,
                "one set of lookup claims per α"
            );
            let col_opens = 1usize;
            assert_eq!(
                cp.open_lk_proof.len()
                    + cp.open_d1_proof.len()
                    + cp.open_zc_proof.len()
                    + cp.e_at_proof.len()
                    + cp.out_at_proof.len(),
                0,
                "private={private}: a per-site element opening survived the fusion, and each \
                 one is a charge against the same pad"
            );
            assert!(
                col_opens < K_MAX_OPENINGS,
                "private={private}: the element family serves {col_opens} opening(s) against \
                 the {K_MAX_OPENINGS} the pad is sized for"
            );

            // THE METER IS LIVE, not vacuously green: `charge_open` skips
            // nothing here because `pad_cols > 0`.
            let (_, m_cols, _, pad) = fused_col_shape(p, private);
            assert_eq!(cp.col_comms[0].hide, private, "the derived class");
            assert_eq!(
                pad > 0,
                private,
                "private={private}: `pad_cols > 0` is what makes the count above a METERED one"
            );
            let f = cp.fused.as_ref().unwrap();
            assert_eq!(f.col_open.v().len(), m_cols + pad);
            assert_eq!(f.col_open.mask_parts().0.is_some(), private);
        }
    }
}

/// **THE MEASUREMENT** — the class off against the class on, at the gate
/// fixture, on the real codec, under the arm a private bundle would run
/// (fused + shared-α + `private-weights`). Bytes, prove and verify, min of 3,
/// both arms alternating in ONE process.
#[test]
fn the_activation_hiding_class_is_priced_at_the_gate_fixture() {
    use zkml_reduction::proof_wire::ProofWire;
    let tab = TabExp::new(CFG).unwrap();
    let p = params(4, 5, Some(16));
    let (s_max, rho) = witness(&p, 0xAC7_512E, false);
    let mut sizes = Vec::new();
    let mut walls = Vec::new();
    for act in [false, true] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(true);
        let _h = WexpActHideOverride::on(act);
        let (mut pw, mut vw) = (f64::MAX, f64::MAX);
        let mut bytes = 0usize;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let (_, _, proof, exp_claim) =
                run_arm(&p, &tab, &s_max, &rho, true, b"cwexp-acthide-size").expect("proves");
            pw = pw.min(t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            let mut tv = Transcript::new(b"cwexp-acthide-size");
            assert!(
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, true).is_some(),
                "a number off a rejected proof is worthless"
            );
            vw = vw.min(t0.elapsed().as_secs_f64());
            assert_eq!(proof.col_comms[0].hide, act, "the arm under measurement is the named one");
            let mut b = Vec::new();
            proof.put(&mut b);
            bytes = b.len();
        }
        sizes.push(bytes);
        walls.push((pw, vw));
    }
    let (off, on) = (sizes[0], sizes[1]);
    assert!(on > off, "the pad and the mask row are bytes: {off} B -> {on} B");
    println!(
        "wexp block, fused arm, private-weights, gate fixture params(4,5), min of 3:\n  \
         activation class OFF -> ON\n  \
         bytes  {off} -> {on} B  ({:.3}x LARGER)\n  \
         prove  {:.4} -> {:.4} s  ({:.3}x {})\n  \
         verify {:.4} -> {:.4} s  ({:.3}x {})",
        on as f64 / off as f64,
        walls[0].0,
        walls[1].0,
        (walls[1].0 / walls[0].0).max(walls[0].0 / walls[1].0),
        if walls[1].0 > walls[0].0 { "SLOWER" } else { "FASTER" },
        walls[0].1,
        walls[1].1,
        (walls[1].1 / walls[0].1).max(walls[0].1 / walls[1].1),
        if walls[1].1 > walls[0].1 { "SLOWER" } else { "FASTER" },
    );
}

/// **THE FUSED ARM'S FIAT–SHAMIR GOLDEN (#109 P4)** — pinned at the P2 base
/// (`7933791e`, wire v32) BEFORE the element-arity evaluations were deferred
/// into one pass per column.
///
/// [`fs_transcript_fingerprint_golden_shared_alpha_wexp`] runs the shared arm
/// UNFUSED, so it never reaches `ProverSink::Fused`, which is the only code P4
/// touches. This pin covers it: the shared-α layer (two lookup points per block)
/// and the per-block arm (one), fused. It hashes the
/// prover's transcript digest, the verifier's (which must equal it), and every
/// proof's wire bytes — the evaluation VALUES travel in the proof, and the
/// fused arm absorbs them only at the discharge.
///
/// OPEN class only: a private run's pads are OS entropy (`hide_seed`), and the
/// seed override is process-global, so pinning it would race other gates. The
/// private class walks the same `ProverSink::col`; it gets prover = verifier.
///
/// Re-pin ONLY in a commit that declares a transcript break on the fused arm and
/// bumps `wire::VERSION`; the failure prints `ACTUAL`.
// The pin is a GF(p^2) transcript digest.
#[cfg(not(feature = "field_k3"))]
#[test]
fn fs_transcript_fingerprint_golden_fused_wexp() {
    // RE-PINNED at the merge of #109 P6 (wire v33): `mm` left the committed set,
    // so the fused message, the claim list (32 -> 28), the holes (24 -> 21), the
    // zero-check and the proof bytes all moved. Prover = verifier still holds.
    const PIN: &str = "c0f4e785d48cfb7545a937c1c5f043bac79030af918217a228aad8690ce1a471";
    let mut all = Transcript::new(b"cwexp-fused-golden-all");
    for private in [false, true] {
        let _c = CommittedWideExpOverride::on(true);
        let _f = WexpFusedOverride::on(true);
        {
            let _a = shared_on();
            let tab = TabExp::new(CFG).unwrap();
            let (blocks, claims) = layer_fixture(&tab, 0xF05E);
            let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
            let mut tp = Transcript::new(b"cwexp-fused-golden");
            let (proofs, shared) =
                shared_prove_at(&tab, &blocks, &claims, &mut tp, private).expect("proves");
            let mut tv = Transcript::new(b"cwexp-fused-golden");
            shared_verify_at(&tab, &ps, &proofs, &shared, &claims, &mut tv, private, ps.len())
                .expect("verifies");
            assert_eq!(tp.digest(), tv.digest(), "prover and verifier walked different records");
            if private {
                continue;
            }
            all.absorb_bytes(&tp.digest());
            for pf in &proofs {
                assert!(pf.fused.is_some(), "the gate must run the fused arm");
                all.absorb_bytes(&cwexp_bytes(pf));
            }
        }
        let p = params(3, 4, Some(8));
        let tab = TabExp::new(CFG).unwrap();
        let (s_max, rho) = witness(&p, 0xF05ED, false);
        let (_c, _d, proof, exp_claim) =
            run_arm(&p, &tab, &s_max, &rho, private, b"cwexp-fused-golden").expect("proves");
        let mut tv = Transcript::new(b"cwexp-fused-golden");
        verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, private).expect("verifies");
        if private {
            continue;
        }
        all.absorb_bytes(&tv.digest());
        all.absorb_bytes(&cwexp_bytes(&proof));
    }
    let hex: String = all.digest().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, PIN, "\nFUSED WEXP FS FINGERPRINT MOVED\n  ACTUAL {hex}\n  PINNED {PIN}\n");
}

/// **THE P4 POSITIONAL GATE (#109).** `eval_base_at_ext_points` — one pass over
/// a column for all its points — must return, at every index, exactly what the
/// shipped per-point body [`eval_base_at_ext`] (the pre-P4 `cwexp.col_open`
/// evaluation, kept live and verbatim as the oracle) returns at that point.
///
/// Over the REAL committed columns from `build_witness` (seven since #109 P6), at two block
/// widths either side of `par_min_pairs` (`2^12` pairs: `n = 10` is serial on
/// both bodies, `n = 16` is parallel on both), at 1 point and at 7 (the fused
/// arm's distinct-point count), with points drawn in GF(p²) and in the base
/// subfield (`c1 = 0`).
///
/// Mutation record: see the doc of `eval_base_at_ext_points`.
#[test]
fn the_multi_point_column_evaluation_is_the_per_point_body_position_for_position() {
    use crate::sumcheck_ext::eval_base_at_ext_points;
    let tab = TabExp::new(CFG).unwrap();
    for (nrv, ncv) in [(5usize, 5usize), (8, 8)] {
        let p = params(nrv, ncv, Some(1 << ncv));
        let (s_max, rho) = witness(&p, 0x9_4C01 + nrv as u64, false);
        let wit = build_witness(&p, &tab, &s_max, &rho).expect("the fixture is provable");
        let mut r = xs(0xC0_1E + nrv as u64);
        for base_field in [false, true] {
            for k in [1usize, 7] {
                let pts: Vec<Vec<E>> = (0..k)
                    .map(|_| {
                        (0..p.n_vars())
                            .map(|_| {
                                let mut k = 0;
                                crate::test_ext::ext_draw(|| {
                                    k += 1;
                                    if k > 1 && base_field { B::zero() } else { B::from(r()) }
                                })
                            })
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[E]> = pts.iter().map(|v| v.as_slice()).collect();
                for (c, col) in wit.cols.iter().enumerate() {
                    assert_eq!(col.len(), 1 << p.n_vars());
                    let got = eval_base_at_ext_points(col, &refs);
                    assert_eq!(got.len(), k);
                    for (j, z) in pts.iter().enumerate() {
                        assert_eq!(
                            got[j],
                            eval_base_at_ext(col, z),
                            "n={} col={c} point {j}/{k} base_field={base_field}",
                            p.n_vars()
                        );
                    }
                }
            }
        }
    }
}

/// **#109 P6 — THE MASK THE VERIFIER DERIVES IS THE MASK THE PROVER USES.**
///
/// Since wire v33 `mm` is not committed: the prover reads [`block_mask_column`]
/// element by element (zero-check, emitted claim) and the verifier evaluates
/// [`block_mask_mle`] at the point. The two are one object only if the closed
/// form IS the multilinear extension of the column, at every point — checked
/// here on the REAL cover (`causal_blocks` + `block_mask`, `n_dim_vars` 6) at
/// the gate's `n_s_vars` 5 and the reference's 12: all four causal-block widths
/// (`(9,9)@0`, `(9,10)@512`, `(10,11)@1024`, `(11,12)@2048` at 12), at every
/// binary point of the small cover and at random GF(p²) points of both. The
/// column is arm-independent (`build_witness` serves the per-block LogUp/FTree
/// arms and the shared arm alike), and `build_witness` is checked to use it.
#[test]
fn the_verifier_derived_block_mask_equals_the_committed_mm_column_at_every_point() {
    use zkml_reduction::resident::attn::sound::{block_mask, causal_blocks};
    let nd = 6;
    let mut rng = xs(0x96);
    let mut rand_e = || crate::test_ext::ext_draw(|| B::from(rng()));
    for ns in [5usize, 12] {
        let blocks = causal_blocks(ns, nd);
        assert_eq!(blocks.len(), 4, "fixture: four causal-block widths at n_s_vars {ns}");
        for &(nrv, ncv, row_lo) in &blocks {
            let p = WexpParams {
                n_row_vars: nrv,
                n_col_vars: ncv,
                mask: block_mask(nd, row_lo),
                n_dim_vars: nd,
                cfg: CFG,
            };
            assert!(p.mask.is_some(), "fixture: the real cover is masked at n_dim_vars {nd}");
            let mm = block_mask_column(&p);
            assert_eq!(mm.len(), p.rows() * p.cols());
            // The column is the public indicator, entry for entry.
            for (i, v) in mm.iter().enumerate() {
                let want = is_masked(p.mask, i >> ncv, i & (p.cols() - 1));
                assert_eq!(*v, B::from(u64::from(want)), "entry {i}, block ({nrv},{ncv})@{row_lo}");
            }
            if ns == 5 {
                for i in 0..mm.len() {
                    let pt = zkml_reduction::committed_cast_lean::index_point_for_test(i, p.n_vars());
                    assert_eq!(block_mask_mle(&p, &pt), lift(mm[i]), "binary point {i}");
                }
            }
            for _ in 0..if ns == 5 { 8 } else { 2 } {
                let r: Vec<E> = (0..p.n_vars()).map(|_| rand_e()).collect();
                assert_eq!(
                    block_mask_mle(&p, &r),
                    eval_base_at_ext(&mm, &r),
                    "random point, block ({nrv},{ncv})@{row_lo} at n_s_vars {ns}"
                );
            }
            if ns == 5 {
                // `n_dim_vars` 0 for the unit-test table (`params`); the mask is
                // the same public `row_lo`.
                let p0 = WexpParams { n_dim_vars: 0, ..p };
                let (s_max, rho) = witness(&p0, 0x97 + row_lo as u64, false);
                let wit = build_witness(&p0, &TabExp::new(CFG).unwrap(), &s_max, &rho).unwrap();
                assert_eq!(wit.mm, mm, "build_witness reads the same column");
            }
        }
    }
}

/// **#109 P6 SOUNDNESS GATE — a prover with a WRONG mask is refused by the
/// verifier's OWN mask.**
///
/// The forger unmasks ONE future key (`c > row_lo + r`, so causally invisible)
/// and builds every committed column CONSISTENTLY with that choice: `u = rho`
/// without the masked offset, its limbs, `t0`, `zm = 1{hi = 0}`, `e = zm·t0 ≠ 0`,
/// `hinv`, the row's denominator `+ e`, and its own `mm` with a `0` there. Every
/// constraint holds under the forger's mask, the lookup is in range, and the exp
/// claim is the forged `e`'s — so the ONLY thing that differs from an honest
/// proof is which mask the zero-check is checked against. The verifier derives
/// `mm(r) = block_mask_mle(r)` (v33), slots 0 and 1 disagree at the forged
/// position, and the zero-check refuses. On every arm that carries the column:
/// per-block LogUp, per-block FTree, and both under the fusion.
///
/// Mutation (by hand at the landing, the PR records it): the verifier taking
/// `m̃m(zlo)` from the proof — the prover appending its own column's value to
/// `open_zc` — turns this gate RED on every arm.
#[test]
fn a_prover_that_unmasks_one_future_key_is_refused_by_the_derived_mask() {
    let p = params(2, 3, Some(4));
    let tab = TabExp::new(CFG).unwrap();
    let (s_max, rho) = witness(&p, 0x96F0, false);
    let honest = build_witness(&p, &tab, &s_max, &rho).unwrap();
    let live_mask = (1u64 << tab.live_bits) - 1;
    // A masked position whose residual is a live, nonzero exp: unmasking it
    // gives a future key real weight.
    let i = (0..rho.len())
        .find(|&i| {
            is_masked(p.mask, i / p.cols(), i % p.cols())
                && rho[i] >= 0
                && (rho[i] as u64) <= live_mask
                && tab.t[rho[i] as usize] != 0
        })
        .expect("fixture: a masked position with a live exp");
    let mut forged = WexpWitness {
        cols: honest.cols.clone(),
        mm: honest.mm.clone(),
        sm: honest.sm.clone(),
        denom: honest.denom.clone(),
    };
    let u = rho[i] as u64;
    let (lo, hi) = (u & live_mask, u >> tab.live_bits);
    assert_eq!(hi, 0);
    let t0 = tab.t[lo as usize];
    forged.cols[C_LO][i] = B::from(lo);
    forged.cols[C_HI][i] = B::from(hi);
    forged.cols[C_T0][i] = B::from(t0);
    forged.cols[C_ZM][i] = B::from(1u64);
    forged.cols[C_HINV][i] = B::zero();
    forged.cols[C_E][i] = B::from(t0);
    forged.cols[C_ATT][i] = B::zero();
    forged.mm[i] = B::zero();
    forged.denom[i / p.cols()] += t0;
    assert_ne!(forged.mm, block_mask_column(&p), "fixture: the forger's mask is not the public one");

    let pt: Vec<E> = (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    for (ftree, fused) in [(false, false), (true, false), (false, true), (true, true)] {
        let _c = CommittedWideExpOverride::on(true);
        let _t = WexpFtreeOverride::on(ftree);
        let _f = WexpFusedOverride::on(fused);
        for (wit, honest_run) in [(&honest, true), (&forged, false)] {
            let exp_claim =
                EvalClaim { value: eval_base_at_ext(&wit.cols[C_E], &pt), point: pt.clone() };
            let mut tp = Transcript::new(b"cwexp-p6-mask");
            // The prover must NOT refuse the forgery: it satisfies every
            // constraint under its own mask, so a refusal here would make the
            // gate's verdict the prover's and not the verifier's.
            let (_, _, proof) = prove_from_witness(&p, &tab, wit, &exp_claim, &mut tp, false)
                .expect("the forger's witness is constraint-consistent, so it proves");
            let mut tv = Transcript::new(b"cwexp-p6-mask");
            let accepted =
                verify_committed_wide_exp(&p, &tab, &exp_claim, &mut tv, &proof, false).is_some();
            if honest_run {
                assert!(accepted, "CONTROL: the honest block verifies (ftree {ftree}, fused {fused})");
            } else {
                assert!(
                    !accepted,
                    "a prover that unmasks future key {i} must be refused by the derived mask \
                     (ftree {ftree}, fused {fused})"
                );
            }
        }
    }
}

/// The shared finish reads only `exp_claim.point`: a zero value moves no claim,
/// byte or digest. The verifier still holds the true value, and a zero fails it.
#[test]
fn the_shared_finish_ignores_the_exp_claim_value_position_for_position() {
    let tab = TabExp::new(CFG).unwrap();
    let _c = CommittedWideExpOverride::on(true);
    let _a = shared_on();
    let narrow = layer_fixture(&tab, 0xDEAD);
    let wide = {
        let specs: [(usize, usize, Option<usize>); 3] =
            [(4, 5, Some(16)), (4, 4, Some(0)), (3, 4, None)];
        let (mut blocks, mut claims) = (Vec::new(), Vec::new());
        for (i, &(nrv, ncv, mask)) in specs.iter().enumerate() {
            let p = params(nrv, ncv, mask);
            let (s_max, rho) = witness(&p, 0xF01D + i as u64, false);
            let wit = build_witness(&p, &tab, &s_max, &rho).expect("the fixture is provable");
            let pt: Vec<E> = (0..p.n_vars())
                .map(|k| crate::test_ext::ext(B::from((k + i) as u64 + 11), B::from(k as u64 + 6)))
                .collect();
            let value = eval_base_at_ext(&wit.cols[C_E], &pt);
            claims.push(EvalClaim { point: pt, value });
            blocks.push((p, wit));
        }
        (blocks, claims)
    };
    for fused in [false, true] {
        let _f = WexpFusedOverride::on(fused);
        for (blocks, claims) in [&narrow, &wide] {
            assert!(claims.iter().all(|c| !c.value.is_zero()), "a zero true value is vacuous");
            let zeroed: Vec<EvalClaim<E>> = claims
                .iter()
                .map(|c| EvalClaim { point: c.point.clone(), value: E::zero() })
                .collect();
            let run = |cl: &[EvalClaim<E>]| {
                let mut t = Transcript::new(b"cwexp-dead-fold");
                let staged: Vec<StagedWexpBlock<'_>> = blocks
                    .iter()
                    .map(|(p, w)| {
                        stage_wexp_block(p, w, &mut t, false, wexp_activations_hide_on())
                            .expect("staging")
                    })
                    .collect();
                let (p0, _) = &blocks[0];
                let span = rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits);
                let hib = hi_bits(tab.live_bits, span).expect("hi bits");
                let sl = prove_wexp_shared_lookup(&tab, hib, &staged, staged.len(), &mut t, false)
                    .expect("the shared lookup proves");
                let mut out = Vec::new();
                for ((st, (sides, zetas)), c) in staged.iter().zip(sl.sides).zip(cl) {
                    let lk = WexpLookup::FTreeShared(sides);
                    let (claim, d, cp) = prove_wexp_block_finish(st, &tab, lk, &zetas, c, &mut t)
                        .expect("the block finishes");
                    out.push((claim, d, cp));
                }
                (out, sl.shared, t.digest())
            };
            let (a, shared_a, dig_a) = run(claims);
            let (b, shared_b, dig_b) = run(&zeroed);
            assert_eq!(dig_a, dig_b, "the FS digest moved");
            assert_eq!(a.len(), b.len());
            for ((ca, da, pa), (cb, db, pb)) in a.iter().zip(&b) {
                assert_eq!(ca.point, cb.point, "the emitted point moved");
                assert_eq!(ca.value, cb.value, "the emitted value moved");
                assert_eq!(da, db, "the denominators moved");
                assert_eq!(pa.fused.is_some(), fused, "the gate must run the named arm");
                assert_eq!(cwexp_bytes(pa), cwexp_bytes(pb), "the proof bytes moved");
            }
            let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
            let proofs: Vec<CommittedWideExpProof> = b.into_iter().map(|x| x.2).collect();
            let mut tv = Transcript::new(b"cwexp-dead-fold");
            shared_verify(&tab, &ps, &proofs, &shared_b, claims, &mut tv)
                .expect("the zero-value proof verifies against the true claims");
            assert_eq!(tv.digest(), dig_b, "prover and verifier walked different records");
            let mut tz = Transcript::new(b"cwexp-dead-fold");
            assert!(
                shared_verify(&tab, &ps, &proofs, &shared_a, &zeroed, &mut tz).is_none(),
                "the verifier must hold the true value: a zero claim is refused"
            );
        }
    }
}

fn assert_same_witness(a: &WexpWitness, b: &WexpWitness, at: &str) {
    assert_eq!(a.cols.len(), N_COLS, "{at}");
    assert_eq!(b.cols.len(), N_COLS, "{at}");
    for c in 0..N_COLS {
        assert!(a.cols[c] == b.cols[c], "{at}: column {c} moved");
    }
    assert!(a.mm == b.mm, "{at}: the mask column moved");
    assert_eq!(a.sm.len(), N_SM_COLS, "{at}");
    assert_eq!(b.sm.len(), N_SM_COLS, "{at}");
    for c in 0..N_SM_COLS {
        assert!(a.sm[c] == b.sm[c], "{at}: limb column {c} moved");
    }
    assert!(a.denom == b.denom, "{at}: the denominators moved");
}

/// A wrong row offset moves the mask column and every column it feeds.
#[test]
fn the_row_chunked_wexp_witness_is_the_serial_one_position_for_position() {
    let tab = TabExp::new(CFG).unwrap();
    for (nrv, ncv) in [(5, 5), (8, 8), (4, 7)] {
        for mask in [None, Some(0), Some(3)] {
            for big in [false, true] {
                let p = params(nrv, ncv, mask);
                let (s_max, rho) = witness(&p, 11 + nrv as u64, big);
                let serial = build_witness(&p, &tab, &s_max, &rho).expect("honest");
                assert_eq!(serial.denom.len(), p.rows());
                // Widths of 1 and 8 rows, then the width that falls back.
                for k in [0, 3, nrv] {
                    let at = format!("({nrv},{ncv}) mask {mask:?} big {big} k {k}");
                    let rows = build_witness_rows(&p, &tab, &s_max, &rho, k).expect("honest");
                    assert_same_witness(&rows, &serial, &at);
                }
            }
        }
    }
}

#[test]
fn the_row_chunked_wexp_witness_refuses_where_the_serial_one_does() {
    let tab = TabExp::new(CFG).unwrap();
    let p = params(5, 5, Some(0));
    let (rows, cols) = (p.rows(), p.cols());
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let (s_max, rho) = witness(&p, 23, false);
    let refused = |s: &[B], r: &[i64], at: &str| {
        assert!(build_witness(&p, &tab, s, r).is_none(), "serial: {at}");
        for k in [0, 3] {
            assert!(build_witness_rows(&p, &tab, s, r, k).is_none(), "rows k={k}: {at}");
        }
    };
    // First row, a chunk border and the last row.
    for r in [0, 8, rows - 1] {
        let mut over = rho.clone();
        over[r * cols] = 1i64 << (span + 1);
        refused(&s_max, &over, "rho over the span");
        let mut under = rho.clone();
        under[r * cols] = -1;
        refused(&s_max, &under, "rho under the span");
        let mut unattained = rho.clone();
        for c in (0..cols).filter(|&c| !is_masked(p.mask, r, c)) {
            unattained[r * cols + c] += 1;
        }
        refused(&s_max, &unattained, "a row with no causal zero");
        let mut not_dyadic = s_max.clone();
        not_dyadic[r] = B::from(3u64).inverse().unwrap();
        refused(&not_dyadic, &rho, "s_max off the grid");
    }
    refused(&s_max[1..], &rho, "s_max one row short");
    refused(&s_max, &rho[1..], "rho one element short");
}
