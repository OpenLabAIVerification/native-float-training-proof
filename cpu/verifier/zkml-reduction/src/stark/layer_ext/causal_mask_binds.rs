#![cfg(test)]
//! The gate on [`CAUSAL_MASK_MAGNITUDE_LOG2`] / [`causal_mask_dominates`]:
//! is the causal mask a PROTOCOL property or a property of the data?
//!
//! It was the latter until 2026-08-25, and
//! `resident::attn::sound::causal_blocks` is now allowed to skip revealing a
//! position only where it is the former.
use super::*;
use crate::wide::pow2;
use crate::wide_exp::{score_deltas, WideExpTables};

/// Worst-case row: one on-diagonal score at the most NEGATIVE reachable
/// value, one above-diagonal score at the most POSITIVE reachable value,
/// masked by `2^k`. That is the widest gap the mask has to close.
///
/// Returns `(the masked key won the row max, the masked key's exp)`.
fn worst_case_row(n_dim_vars: usize, k: u32) -> (bool, u64) {
    let cfg = attn_exp_cfg(n_dim_vars);
    let tables = WideExpTables::<B>::new(cfg);
    let reach = pow2::<B>(reachable_scaled_score_log2(n_dim_vars) as i32);
    let row = vec![-reach, reach - pow2::<B>(k as i32)];
    let (_s_max, deltas) = score_deltas(&row, &cfg);
    (deltas[1] == 0, tables.exp_fixed_from_delta(deltas[1]))
}

/// **FAIL-WITHOUT-THE-FIX.** At the OLD magnitude 14 the mask is a rounding
/// error against the reachable score range at every head dim this repo
/// runs: the above-diagonal key takes the row maximum and the full softmax
/// weight. At 26 it is zero. Both arms asserted, so the test cannot pass by
/// accident in either direction.
#[test]
fn the_mask_binds_at_26_and_did_not_at_14() {
    for nd in [2usize, 4, 6, 8] {
        let (won_old, exp_old) = worst_case_row(nd, 14);
        assert!(
            won_old && exp_old > 0,
            "n_dim_vars={nd}: the OLD mask 2^14 was supposed to be swamped by the reachable \
             score range and was not — if this arm goes green the range model in \
             `reachable_scaled_score_log2` is wrong, not the constant"
        );
        let (won_new, exp_new) = worst_case_row(nd, CAUSAL_MASK_MAGNITUDE_LOG2);
        assert!(
            !won_new,
            "n_dim_vars={nd}: an ABOVE-DIAGONAL key still attains the row max at \
             2^{CAUSAL_MASK_MAGNITUDE_LOG2}"
        );
        assert_eq!(
            exp_new, 0,
            "n_dim_vars={nd}: an ABOVE-DIAGONAL key still carries softmax weight {exp_new} at \
             2^{CAUSAL_MASK_MAGNITUDE_LOG2} — `causal_blocks` may not skip it"
        );
        assert!(
            causal_mask_dominates(nd),
            "n_dim_vars={nd}: the predicate must agree with the measurement above"
        );
    }
}

/// The predicate is a real screen, not a constant `true`: a head dim wide
/// enough to out-run the mask turns the cover OFF instead of skipping
/// something the mask has not zeroed.
#[test]
fn the_dominance_predicate_refuses_a_head_dim_that_outruns_the_mask() {
    let too_wide = (0usize..64)
        .find(|&nd| !causal_mask_dominates(nd))
        .expect("some head dim must out-run a finite mask");
    assert!(too_wide > 12, "the mask must cover every head dim up to d_head = 4096");
    assert!(causal_mask_dominates(too_wide - 1), "the sweep must bracket the boundary");
}

/// **…AND THE CONFIG BUILDER REFUSES THERE** — the fix's own gate
/// (`full_zkp_training@8ce4b36f:cpu/docs/findings/field-bound-sweep-2026-09-23.md` §3.2).
///
/// Both call sites of the predicate (`resident::attn::sound::causal_blocks`)
/// DEGRADE when it is false: they stop skipping, which keeps the proof honest
/// about the forward that ran and leaves that forward non-causal. That
/// distinction is exactly what made the 2026-08-25 bug a live
/// wrong-output-verifies rather than a fidelity note, so `attn_exp_cfg` now
/// refuses where the config is built and the degraded regime is unreachable
/// instead of silent.
///
/// The first non-dominating head dim is 13 — the sibling test above finds it —
/// and 13 is ODD, so `n_dim_vars % 2 == 0` fires there first. 14 (`d_head`
/// 16384) is the first shape that reaches THIS assert.
#[test]
#[should_panic(expected = "does not dominate")]
fn attn_exp_cfg_refuses_a_head_dim_that_outruns_the_mask() {
    assert!(causal_mask_dominates(12), "every head dim the tree builds must still be served");
    assert!(!causal_mask_dominates(14), "14 must be the first EVEN non-dominating head dim");
    let _ = attn_exp_cfg(14);
}

/// …and the masked delta must still fit the digit budget it is decoded
/// through, at the widest head dim the predicate admits.
#[test]
fn the_raised_mask_stays_inside_the_delta_budget() {
    for nd in [2usize, 6, 8, 12] {
        if !causal_mask_dominates(nd) {
            continue;
        }
        let cfg = attn_exp_cfg(nd);
        let need = CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits + 1;
        assert!(
            need < crate::stark::wide_exp_ext::MAX_DELTA_BITS,
            "n_dim_vars={nd}: masked delta needs {need} bits, budget is {}",
            crate::stark::wide_exp_ext::MAX_DELTA_BITS
        );
    }
}

/// **THE ONE-SHOT `ExpTable[delta]` MUST BE INDEXED OVER THE MASKED RANGE**,
/// and that — not the `+p` alias — is what decides its admissibility.
///
/// A per-digit lookup range-checks each digit and composes them; a ONE-SHOT
/// table indexed by the whole delta has no digits, so the table's ROW SET
/// *is* the range check. That is the strongest possible form of the `+p`
/// fix — the alias becomes inexpressible rather than merely refused — but it
/// also means the table needs a row for EVERY delta an honest prover emits,
/// including the masked ones.
///
/// `full_zkp_training@8ce4b36f:cpu/docs/archive/WIDE_EXP_REDUCTION.md` §2b measured that maximum at `2^35`
/// — at [`CAUSAL_MASK_MAGNITUDE_LOG2`] `= 14`. The constant is 26 now and
/// the masked delta moved with it, which is exactly the drift this pins.
#[test]
fn the_one_shot_exp_table_must_admit_the_masked_delta_not_just_the_live_one() {
    let nd = 6usize; // head_dim 64 — the reference shape
    assert!(causal_mask_dominates(nd));
    let cfg = attn_exp_cfg(nd);

    // (1) WHAT THE TABLE MUST ADMIT. A masked key carries the whole public
    //     mask at the scores' own fixed-point scale.
    let admit_bits = CAUSAL_MASK_MAGNITUDE_LOG2 + cfg.frac_bits;
    assert_eq!(admit_bits, 47, "the census's 2^35 is stale: the mask is no longer 14");

    // (2) WHAT THE TABLE MUST COMPUTE. `exp` underflows to exactly zero far
    //     below that — binary-searched off the real tables, not asserted.
    let tables = WideExpTables::<B>::new(cfg);
    let (mut lo, mut hi) = (0u64, 1u64 << admit_bits);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if tables.exp_fixed_from_delta(mid) != 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let live_bits = 64 - lo.leading_zeros();
    assert_eq!(live_bits, 25, "exp support moved: largest nonzero-exp delta is {lo}");

    // (3) THE GAP IS THE VERDICT: 2^25 rows of arithmetic wrapped in a 2^47
    //     index space, i.e. 22 bits of table that exist only to say "zero".
    //     A materialisable one-shot table (the sweep's 2^22) cannot hold the
    //     masked rows at all, so the mask term has to be factored out
    //     PUBLICLY before the lookup. It already is on the claim side —
    //     `resident::attn::sound::causal_mask_mle` — and the bound that then
    //     sizes the table is the UNMASKED residual, which nothing in this
    //     tree has measured (WIDE_EXP_REDUCTION.md UNKNOWN 5).
    assert!(
        admit_bits - live_bits >= 22,
        "admit 2^{admit_bits} vs live 2^{live_bits}: if this gap ever closes, a one-shot \
         table indexed by the raw delta becomes materialisable and the mask factorisation \
         stops being a prerequisite"
    );

    // (4) …and where the one-shot is unambiguously STRONGER than both the
    //     reveal and the per-digit committed form: the `+p` alias is not
    //     refused, it is INEXPRESSIBLE. The lookup's witness is a FIELD
    //     element and `delta + p` is the same field element as `delta`, so
    //     there is no second object to commit and no digit row to choose.
    const P: u64 = 18_446_744_069_414_584_321; // 2^64 − 2^32 + 1
    assert_eq!(B::from(P + 12_345u64), B::from(12_345u64));
}
