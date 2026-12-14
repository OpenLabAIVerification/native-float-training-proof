//! **THE COMMITTED SOFTMAX DIVISION-REQUANT — the verifier half.**
//!
//! The third and largest reveal family. The deployed path
//! ([`crate::stark::requant_ext::verify_softmax_requant_matrix_ext`]) reveals the
//! recombination `z = q·D + r`, one field element per element, and the verifier
//! DIVIDES to recover `q`. This module proves the same statement against
//! COMMITTED columns: `z` never crosses the wire, and the division becomes a
//! constraint system instead of a verifier-side computation.
//!
//! The encoding is [`crate::committed_requant_skeleton`]'s, unchanged and reused
//! rather than restated — [`crate::committed_requant_skeleton::layout`],
//! [`crate::committed_requant_skeleton::slots`] and
//! [`crate::committed_requant_skeleton::build_witness`] are called directly, so
//! the argument cannot be built over a different encoding from the one the cost
//! skeleton counted. The structure is [`crate::committed_wide_exp`]'s: committed
//! columns, one merged LogUp instance over GF(p²), one stacked zero-check, PCS
//! openings at three transcript-derived points.
//!
//! # THE SLOT COUNT IS 8, AND THE BUILT ARGUMENT AGREES WITH THE SKELETON
//!
//! `DISCHARGE_FLOOR.md` §8.4 records the 8 as DERIVED from the deployed verifier
//! and calls it §8's largest uncertainty — "if it is really 16, every requant
//! number doubles". It is 8, and this module is what settles it, because the
//! LogUp instance it actually runs is over
//! [`crate::committed_requant_skeleton::slots`]'s list verbatim
//! ([`lookup_witness`] iterates it; [`merged_table`] tags it). At
//! [`crate::committed_requant_skeleton::DEPLOYED`] that list is **7 range slots
//! padded to 8**:
//!
//! | quantity | width | limbs at `range_bits = 16` | slots |
//! |---|---|---|---|
//! | `|q|` | `q_bits = 31` (`QCap::Tight` at `d_max_bits = 32`) | 16 + 15 | 2 |
//! | `m = |r|` | `d_max_bits = 32` | 16 + 16 | 2 |
//! | `t = D − 2|r|` | `d_max_bits + 1 = 33` | 16 + 16 + 1 | 3 |
//! | pad to a power of two | | | 1 |
//!
//! `the_built_argument_runs_the_skeletons_slot_count` asserts the equality
//! against the list the prover and the verifier actually consume, not against a
//! second copy of the table above. It is 8 across the design table too, and at
//! the shape the measurement below runs (`d_max_bits = 27`, `q_bits = 35`) the
//! split is 3 + 2 + 2 rather than 2 + 2 + 3 — a different partition of the same
//! seven. `the_slot_count_across_the_design_table` sweeps it, and records where
//! it is NOT 8: `range_bits = 10` gives 16, which is exactly the doubling §8.4
//! warned about. That is not where the deployment sits.
//!
//! **What the 8 does NOT count, and the cost skeleton did not either.** §8.4's
//! model is "one LogUp slot = one `slots × N` sum-check pass". This argument also
//! runs a STACKED ZERO-CHECK over [`N_ZC_SLOTS`] `= 8` slots — six constraint
//! stars and two pads — and commits [`ArgLayout::n_cols`] `= 14` columns, neither
//! of which is a LogUp slot and neither of which §8.4 priced. That is the same
//! omission `committed_wide_exp`'s module doc reports for `wexp_costing`
//! ("a skeleton that omits the arithmetic half is a FLOOR"). The 8 is confirmed;
//! the cost model built on it is a floor, not an estimate.
//!
//! # WHAT THE COMMITTED ARM BUYS THAT THE REVEAL ARM CANNOT EXPRESS
//!
//! `stark::requant_ext`'s own doc lists two obligations as UNREPRESENTABLE under
//! the recombination reveal, because the verifier derives `(q, r)` by division
//! and a division has one output:
//!
//! * the remainder range `2|r| ≤ D`;
//! * the `k·p` alias — `q_ok`'s uniqueness cap, "demoted to a PROVER-SIDE
//!   COMPLETENESS assert".
//!
//! Committing `q` and `r` brings both back as things the VERIFIER checks:
//!
//! * `2|r| ≤ D` is `t`'s range slots plus the affine tie `t + 2m = D`. The
//!   range check IS the non-negativity: `t` and `m` are canonical integers below
//!   `2^33` and `2^32`, so `t = D − 2m ≥ 0` over the integers, not merely in the
//!   field.
//! * the alias is closed by the `QCap::Tight` magnitude cap, and it is closed
//!   **by a constraint, not by an assert**: `|q| < 2^q_bits` is the `q` limb
//!   ranges, `|r| ≤ D/2` is the clause above, `D ≤ 2^d_max_bits` is a public
//!   parameter check the verifier runs ([`verify_committed_requant`] step 1), and
//!   [`crate::committed_requant_skeleton::ReqParams::wrap_closed_by_cap`] is
//!   evaluated on those public parameters before anything else. Together they
//!   give `|q·D + r| ≤ (p−1)/2`, so the committed field identity `z = q·D + r`
//!   IS the integer identity and `z + k·p` has no admissible representation.
//!
//! `QCap::Tight` is a strict tightening of the deployed cap (31 bits against
//! `out_frac + Q_INT_BITS = 42`) and refuses no shape the reveal prover can run:
//! it is exactly that prover's own completeness assert `2|q|D + D < p` evaluated
//! at the worst-case `D`. The skeleton's
//! `the_tight_cap_is_the_deployed_completeness_assert` is the executed form.
//!
//! **What it still does NOT bind is unchanged and still the caller's
//! obligation**: that `D` is the true softmax denominator. The argument is exact
//! for any `0 < D ≤ 2^d_max_bits`; `resident::attn::sound` is what ties `D` to
//! `Σ exp`, and this module's ceiling check is the second, independent net the
//! reveal arm's [`crate::stark::requant_ext::denominators_ok`] already was.
//!
//! # THE TIE, AND WHY IT IS THREE EXTRA COLUMNS
//!
//! `2|r| ≤ D` alone admits BOTH representatives at an exact tie (`2|r| = D`), a
//! free 1-ulp output. `round_div_i128` rounds half TOWARD ZERO, which is
//! `2|r| = D ⟹ q·r ≥ 0`, and pinning it needs `sgn q` — which is why `q` is
//! committed sign–magnitude and not offset.
//!
//! The is-zero gadget is carried by two committed columns rather than one so that
//! every `(f, g)` factor below stays AFFINE in the committed columns (the
//! verifier must evaluate both from openings, and the MLE of a pointwise product
//! is not the product of the MLEs):
//!
//! * `pt` `= t·t_inv`, with `t_inv` `= t^-1` (or 0). C6/C7 force
//!   `pt` to be the is-NONZERO indicator of `t`, so `iz = 1 − pt` is affine.
//! * `wt` `= iz·|q|`, so the pin itself is the degree-2
//!   `wt·(sgn_q − sgn_r) = 0`.
//!
//! # MEASURED — 153x THE REVEAL, AND THE TABLE IS NOT WHERE IT GOES
//!
//! `examples/creq_ab`, both arms ONE FLAG APART on the same binary, alternating
//! shapes in one window, min-of-5, `RAYON_NUM_THREADS=3`, `nice -n 10`, 22-core
//! shared laptop
//! (`full_zkp_training@1574b859:cpu/logs/discharge_floor/creq_ab_2026-09-03.log`).
//! `n_col_vars` is FIXED at 7 across the two shapes, so `d_max_bits`, `q_bits`
//! and the merged table are identical and every table-sized cost cancels in the
//! marginal.
//!
//! | prove, ns/element | reveal | committed | ratio |
//! |---|---:|---:|---:|
//! | `n = 2^17` (`10 7`) | 64.70 | 9 932.2 | **153.5x** `[M]` |
//! | `n = 2^16` (`9 7`) | 68.39 | 10 333.0 | **151.1x** `[M]` |
//! | MARGINAL, `2^17 − 2^16` | 61.0 | 9 531 | **156x** `[M]` |
//!
//! Absolute and marginal agree inside the noise, which is itself the finding:
//! **this argument is Θ(N) with a negligible fixed cost.** The table-sized leaves
//! are `creq.table_build` 0.36 ms and `ccl.logup.absorb` 1.70 ms per pass against
//! a 1 476.5 ms mean whole-argument leaf — **0.14 %**. `committed_wide_exp`'s
//! were 77 % of its per-block prove, which is why the model-wide LogUp instance
//! (#12) was its lever. **It is not this family's lever**: batching the requant
//! model-wide would buy ~0.1 %, because the merged range table is `2^16.1` rows
//! and not `2^25`. Anything that extrapolates requant's cost from wide-exp's
//! shape — #27's `requant : cast : wide_exp ≈ 7.1 : 2.2 : 1` scaling included —
//! is extrapolating across that difference.
//!
//! Where it goes, from the same log's leaves at `10 7`, mean per pass against
//! `bkt.creq / 5 = 1 476.5` ms (the leaves are cumulative over the five passes;
//! the 1 301.8 ms above is the min, so these shares sum against the mean):
//!
//! | leaf | ms/pass | share |
//! |---|---:|---:|
//! | the merged LogUp, all leaves | 712.0 | **48.2 %** |
//! |   — `ccl.logup.sc_b`, well-formedness over `8n` | 258.2 | 17.5 % |
//! |   — `ccl.logup.helper_commit`, the `h0`/`h1` pair over `8n` | 246.1 | 16.7 % |
//! |   — `sc_a` + `inv` + `open` + `mult` + `rhs_sum` | 193.4 | 13.1 % |
//! |   — table-sized (`table_build` + `absorb`) | 2.1 | 0.14 % |
//! | the 8-slot zero-check (`zc_build` + `zerocheck`) | 360.7 | 24.4 % |
//! | `creq.data_commit`, 14 columns | 234.5 | 15.9 % |
//! | `creq.col_open`, 42 openings (3 points × 14 columns) | 144.1 | 9.8 % |
//!
//! Read that against the 8: **the LogUp slots the cost model counts are 48 % of
//! the bill and the two things it does not count are 40 %.** The 14 columns and
//! the 8-slot zero-check are the surface a re-pricing would have to work on, and
//! four of the 14 columns (`q`, `t_inv`, `pt`, `wt`) exist only to keep every
//! `(f, g)` factor affine — not costed here, but that is where the next
//! measurement goes.
//!
//! # THE LOOKUP IS 43-48 % OF THAT BILL, AND THERE IS A SECOND ARM FOR IT
//!
//! `ZKML_REQUANT_FTREE=1` ([`requant_ftree_on`]) discharges the merged range
//! check through the LogUp-GKR fraction tree instead of the committed helper:
//! no inverse, no helper column, and the multiplicity vector COMMITTED rather
//! than revealed. `DISCHARGE_FLOOR.md` §8.11.4, `n = 2^17`, arms alternating in
//! one process, min-of-7 over five runs:
//!
//! | | LogUp arm | ftree arm | ratio |
//! |---|---:|---:|---|
//! | the LOOKUP | 541-668 ms | 135-193 ms | **3.4-4.2x faster** `[M]` |
//! | the CONSTRAINT SYSTEM (14 commits, zero-check, 42 openings) | 615-864 ms | 630-933 ms | **0.98-1.08x — a CONTROL** `[M]` |
//! | the family | 1 159-1 364 ms | 725-805 ms | **1.56-1.71x faster** `[M]` |
//!
//! **The lookup is 43-48 % of the committed prove wall**, so a lookup costing
//! ZERO buys `1.75-1.93x` and the tree already banks most of it. What is left
//! for this family is the 14 columns and the 8-slot zero-check — the two things
//! the table below already says §8.4 never priced. On bytes the tree deletes
//! 89 % of the lookup's wire and 16 % of the argument's.
//!
//! **Against `DISCHARGE_FLOOR.md` §8.6's `[D]` ladder** — floor 23-37x,
//! best-built 75x, as built 193x — the measured 153x lands inside the as-built
//! band and above best-built. Counting the committed arm's own witness build
//! (`creq_ab` reports it separately; the reveal arm pays its `round_div_i128`
//! loop INSIDE the leaf timed above, so a like-for-like ratio must add it) gives
//! **176x** `[M]`. §8.7's warning about the 1.23x overstatement is the same
//! point from the other side, and it is why both numbers are printed.
//!
//! Reveal bytes: the reveal arm ships `SoftmaxRequantProofExt::z`, one
//! `FE_BYTES` element per element — 1 048 576 B at `n = 2^17` `[M]`, the exact
//! wire field. The committed arm ships **none of it**: the plaintext activation
//! channel over the requant output closes completely, 100 %. What it ships
//! instead was `[D]` until `wire::VERSION` 16 gave it a codec (see below); it
//! is now `part_bytes(&proof)`, exact.
//!
//! # ON THE WIRE SINCE `wire::VERSION` 16, AND WIRED INTO THE PROVER
//!
//! [`CommittedRequantProof`] has a codec in `proof_wire.rs` (field order is the
//! struct's; `lookup` is one discriminant byte then the arm) and rides in
//! `HeadProof::requant_c` as an `Option`, on `wide_exp_c`'s contract: which arm
//! ran is a property of the PROCESS, read from [`committed_requant_on`] on both
//! sides, and the arity screen in `verify_attn_half_sound_general` refuses a
//! mismatch. The production call site is `resident/attn/sound.rs`'s
//! `prove_attn_half_sound_general`, which builds `attn_params` off the validated
//! ledger row and hands it to `prove_softmax_requant_arm`; the verifier's twin
//! runs the arity screen on it. `tests/out_of_process_verify.rs` drives a
//! `ZKML_COMMITTED_REQUANT=1` file through the auditor binary on BOTH lookup
//! arms, bound to a third binary's expectation.
//!
//! Until v16 this module said "NOT ON THE WIRE — IN-PROCESS ONLY" and "NOT WIRED
//! INTO A PROVER EITHER". The second half had already been false since the arm
//! was wired (`resident/attn/sound.rs` builds `creq_p` on the production path);
//! the first half is what v16 closed.

use crate::committed_cast_lean::{eq_weights_ext, lift, Slot};
use crate::committed_cast_logup::{verify_logup_virtual_ext, LogupInstVirtual};
use crate::committed_requant_skeleton as sk;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Goldilocks2 as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{One, Zero};

pub use crate::committed_requant_skeleton::{QCap, RemForm, ReqParams, DEPLOYED};

/// **Does this process run the COMMITTED requant instead of the reveal?**
/// `ZKML_COMMITTED_REQUANT`, **default off = the reveal everywhere**, i.e.
/// exactly what ships today.
///
/// Class `S` in `FLAGS.md`: it changes WHAT IS PROVEN, and it changes the proof
/// SHAPE — a prover and a verifier that disagree are running different
/// protocols.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read
/// (`var_os(..).is_some()`) would turn the argument ON at
/// `ZKML_COMMITTED_REQUANT=0`, which is incident 1 of `FLAGS.md`; reading an
/// unrecognised value as "off" would be the quieter version of the same defect,
/// a run believing it measured the committed arm when it measured the reveal.
/// Same body as [`crate::committed_wide_exp::committed_wide_exp_on`].
pub fn committed_requant_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedRequantOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_REQUANT") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_COMMITTED_REQUANT={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CREQ_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_requant_on`]. RAII —
/// dropping it restores the environment's answer.
///
/// Thread-local rather than `set_var` because the suite runs in parallel and an
/// environment mutation is process-global: two tests disagreeing about the
/// protocol would be a flake, not a failure. Same precedent as
/// [`crate::committed_wide_exp::CommittedWideExpOverride`].
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedRequantOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedRequantOverride {
    pub fn on(v: bool) -> Self {
        let prev = CREQ_OVERRIDE.with(|c| c.replace(Some(v)));
        CommittedRequantOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CREQ_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedRequantOverride {
    fn drop(&mut self) {
        CREQ_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **Does the committed arm discharge its range lookup through the FRACTION
/// TREE instead of the committed-helper LogUp?** `ZKML_REQUANT_FTREE`, **default
/// off = the LogUp arm**, i.e. exactly what issue #15 measured at 153.5 times
/// the reveal's per-element prove.
///
/// Class `S` in `FLAGS.md`, for the same reason [`committed_requant_on`] is: it
/// changes the proof SHAPE, so a prover and a verifier that disagree are running
/// different protocols. [`verify_committed_requant`] therefore REFUSES a proof
/// whose arm is not the one this flag selects, rather than accepting whichever
/// arm the prover happened to ship — a prover-chosen argument is a downgrade
/// channel even when both arms are sound.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read
/// (`var_os(..).is_some()`) would turn the tree ON at `ZKML_REQUANT_FTREE=0`,
/// which is incident 1 of `FLAGS.md`.
///
/// **Read ONCE, on the calling thread, before any parallel work.** Rayon does
/// not propagate thread-locals, so a read inside a `par_iter` body would see the
/// default and a run could believe it measured the tree while it measured the
/// helper. [`crate::committed_requant::tests`]'
/// `the_ftree_arm_survives_the_parallel_region` is the gate.
pub fn requant_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = RequantFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_REQUANT_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_REQUANT_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`requant_ftree_on`]. RAII, and
/// thread-local for the reason [`CommittedRequantOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct RequantFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl RequantFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        RequantFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for RequantFtreeOverride {
    fn drop(&mut self) {
        FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Ligero query count. **`MIN_PCS_QUERIES`, not `committed_cast_lean::QUERIES`**,
/// which is still the literal 40 — the same fourth-sibling note
/// [`crate::committed_wide_exp::QUERIES`] carries. A `2^-16.6` arm is not
/// comparable to the `2^-100` reveal arm it is measured against.
pub const QUERIES: usize = zkml_verifier::model_statement::MIN_PCS_QUERIES;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The three columns the ARGUMENT adds to the skeleton's encoding. The skeleton
/// lays out what has to be range-checked; these three exist only so that every
/// `(f, g)` factor of the zero-check is affine in committed columns.
#[derive(Clone, Debug)]
pub struct ArgLayout {
    pub base: sk::ReqLayout,
    /// `q` as a signed field element — the column the attention claim opens
    /// against. `q = (1 − 2·sgn_q)·|q|` is C2; the sign–magnitude limbs are
    /// what the LogUp ranges, and a pointwise product of a sign column and a
    /// recomposition is not an MLE the verifier can evaluate from openings.
    pub q_col: usize,
    /// `pt = t·t_inv`, the is-NONZERO indicator of `t` (see the module doc).
    pub pt_col: usize,
    /// `wt = (1 − pt)·|q|`, so the tie pin is degree 2.
    pub wt_col: usize,
    pub n_cols: usize,
}

pub fn arg_layout(p: &ReqParams) -> ArgLayout {
    let base = sk::layout(p);
    let q_col = base.n_cols;
    let n_cols = base.n_cols + 3;
    ArgLayout { base, q_col, pt_col: q_col + 1, wt_col: q_col + 2, n_cols }
}

/// The skeleton group labels this argument reads, spelled once.
pub const G_Q: &str = "q";
pub const G_M: &str = "m=|r|";
pub const G_T: &str = "t=D-2|r|";
/// Stacked zero-check slots, padded to a power of two. Six constraint stars —
/// see [`slot_fg`] — and two pads.
///
/// The stacked sum-check runs over `n_vars + log2(N_ZC_SLOTS)` variables, so the
/// padding is not free: one extra folding round over vectors twice as long. Six
/// is the minimum star cover of the nine degree-2 products, computed by hand and
/// checked by `the_zero_check_covers_every_quadratic_product`; getting to four
/// would need a constraint to disappear, not a regrouping.
pub const N_ZC_SLOTS: usize = 8;

/// Which of the [`N_ZC_SLOTS`] carry a constraint. The last two are pads.
const SLOT_ACTIVE: [bool; N_ZC_SLOTS] = [true, true, true, true, true, true, false, false];

/// Is this parameter set one the ARGUMENT can host?
///
/// [`QCap::Loose`] is refused: its `uniq_slack` column is tied by the skeleton's
/// checker but by no constraint here, and an untied column is one that is paid
/// for and proves nothing. [`RemForm::TwoSided`] is refused because it has no
/// `sgn_r` and therefore cannot host the deployed tie rule — the skeleton says so
/// and leaves it UNPINNED.
///
/// `wrap_closed_by_cap` is the clause that makes the committed FIELD identity the
/// INTEGER one; without it the `k·p` alias is back and the argument is unsound,
/// so it is checked here rather than assumed from `QCap::Tight`.
pub fn argument_supported(p: &ReqParams) -> bool {
    p.supported()
        && p.qcap == QCap::Tight
        && p.rem == RemForm::SignMag
        && p.wrap_closed_by_cap()
        && p.out_frac <= crate::stark::requant_ext::MAX_OUT_FRAC
}

/// The [`ReqParams`] a WIRED attention requant site runs, derived on both sides
/// from data the verifier already holds before any challenge is squeezed: the
/// site's `out_frac` (a validated exponent-ledger row) and the denominator
/// ceiling [`crate::stark::wide_exp_ext::denominator_ceiling`] computes from the
/// shape alone.
///
/// Neither party is HANDED a parameter — which is why this is a free function of
/// two scalars and not a field of the proof, the same construction
/// [`crate::cast::committed_cast_site`] uses and for the same reason.
///
/// `d_max_bits` is `⌈log2(ceiling)⌉`, so `2^d_max_bits ≥ ceiling` and this
/// argument's `D ≤ 2^d_max_bits` clause is never WEAKER than what the caller
/// already enforces. At every deployed shape `ceiling = cols · 2^out_frac_bits`
/// is a power of two and the two coincide exactly.
///
/// `None` is a REFUSAL, not a fallback to the reveal: the two arms prove
/// different statements and swapping them silently is the trap `FLAGS.md` exists
/// for, so the wired caller panics on it.
pub fn attn_params(out_frac: u32, d_ceiling: u128) -> Option<ReqParams> {
    if d_ceiling == 0 {
        return None;
    }
    let d_max_bits = 128 - (d_ceiling - 1).leading_zeros();
    let p = ReqParams {
        out_frac,
        d_max_bits,
        range_bits: DEPLOYED.range_bits,
        rem: RemForm::SignMag,
        qcap: QCap::Tight,
    };
    argument_supported(&p).then_some(p)
}

// ---------------------------------------------------------------------------
// The merged range table
// ---------------------------------------------------------------------------

/// The `μ` multiplier that tags a sub-table of width `b`. `0` is reserved for
/// the alphabet fold [`crate::committed_cast_lean::slot_tag`] uses and which the
/// requant has none of, so the first range width is 1 — same numbering, so a
/// reader comparing the two files is not comparing two conventions.
pub fn width_tag(widths: &[u32], b: u32) -> u64 {
    1 + widths.iter().position(|&x| x == b).expect("width registered") as u64
}

/// The merged LogUp table: one `μ`-tagged sub-table per distinct limb width the
/// slot list actually uses.
///
/// **`μ` is drawn from GF(p²), and that is a soundness requirement.** A witness
/// value `col + μ·tag` colliding with a table row `v + μ·tag'` it does not equal
/// is one linear relation in `μ`, so the bad-`μ` set has at most `|table|`
/// elements — unchanged by the field `μ` is drawn from, because every root is a
/// quotient of base-field differences. Over GF(p) the error is `|table|/p`:
/// at the deployed widths `|table| = 2^16 + 2^15 + 2 = 98 306`, i.e. **2^-47.4**,
/// which would be the binding soundness term of the whole proof (Ligero at
/// `T = 241` and Fiat–Shamir are both 2^-100). Over GF(p²) it is `|table|/p²` =
/// **2^-111.4**. `committed_cast_logup.rs`'s block comment above
/// `verify_logup_virtual_ext` carries the derivation and the reason the bound
/// does not scale with `N`; `committed_cast_lean` runs the base-field form at
/// 2^-48 and is not on a shipping path.
pub fn merged_table(p: &ReqParams, mu: E) -> Vec<E> {
    let (sl, widths) = active_slots(p);
    let mut tbl: Vec<E> = Vec::new();
    for &b in &widths {
        if !sl.iter().any(|s| matches!(s, Slot::Range(_, x) | Slot::Pad(x) if *x == b)) {
            continue;
        }
        let tag = mu * lift(B::from(width_tag(&widths, b)));
        tbl.extend((0u64..1u64 << b).map(|v| lift(B::from(v)) + tag));
    }
    tbl
}

/// The (virtual) LogUp witness value of one slot at one point, from openings of
/// the committed columns. Shared by the verifier's reconstruction and — through
/// [`lookup_witness`] — by the prover's per-element build, so the range slots and
/// the recomposition cannot disagree.
pub fn slot_value_from_opens(widths: &[u32], s: Slot, mu: E, opens: &[E]) -> E {
    match s {
        Slot::Fold => unreachable!("the requant has no alphabet, only ranges"),
        Slot::Range(c, b) => opens[c] + mu * lift(B::from(width_tag(widths, b))),
        Slot::Pad(b) => mu * lift(B::from(width_tag(widths, b))),
    }
}

/// The full LogUp witness vector, `slots · n` long and GF(p²)-valued.
pub fn lookup_witness(p: &ReqParams, cols: &[Vec<B>], mu: E) -> Vec<E> {
    let (sl, widths) = active_slots(p);
    let n = cols[0].len();
    let mut w = Vec::with_capacity(sl.len() * n);
    for &s in &sl {
        for i in 0..n {
            let v = match s {
                Slot::Fold => unreachable!(),
                Slot::Range(c, b) => lift(cols[c][i]) + mu * lift(B::from(width_tag(&widths, b))),
                Slot::Pad(b) => mu * lift(B::from(width_tag(&widths, b))),
            };
            w.push(v);
        }
    }
    w
}

// ---------------------------------------------------------------------------
// Recomposition and the public denominator
// ---------------------------------------------------------------------------

/// A limb group's value at a point, from the openings of its limb columns.
/// Affine, so this is the same number the pointwise recomposition's MLE takes.
pub fn recompose_at(lay: &ArgLayout, opens: &[E], label: &str) -> E {
    let (_, base, ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == label).expect("group registered");
    let (mut acc, mut sh) = (E::zero(), 0u32);
    for (j, &b) in ws.iter().enumerate() {
        acc += lift(pow2::<B>(sh as i32)) * opens[base + j];
        sh += b;
    }
    acc
}

/// `D̃(point)` — the MLE of the PUBLIC per-row denominator vector, which is
/// constant along the column bits. Closed form, `O(rows)`, and derived from the
/// verifier's own `d_int` rather than opened from anything the prover wrote.
///
/// The index layout is the reveal path's: `i = row·cols + col`, so the column
/// variables are the LOW half of the point and the row variables the high half —
/// the same convention `committed_wide_exp::scaled_claim` uses for `s_max`.
pub fn denom_at(n_col_vars: usize, d_int: &[u128], point: &[E]) -> E {
    let eqr = eq_weights_ext(&point[n_col_vars..]);
    d_int.iter().zip(&eqr).map(|(&d, &w)| w * lift(B::from(d as u64))).sum()
}

// ---------------------------------------------------------------------------
// The constraint system
// ---------------------------------------------------------------------------

/// The nine pointwise constraints, in the numbering the module doc and the tests
/// use. `M`, `MQ`, `T` are the limb recompositions; `D` is public.
///
/// ```text
///  C1  z − q·D − m + 2·sgn_r·m            = 0     the recombination
///  C2  q − mq + 2·sgn_q·mq                = 0     q is (1−2·sgn_q)·|q|
///  C3  sgn_q·(sgn_q − 1)                  = 0
///  C4  sgn_r·(sgn_r − 1)                  = 0
///  C5  t + 2·m − D                        = 0     the slack tie: 2|r| ≤ D
///  C6  pt − t·t_inv                       = 0     is-zero, half one
///  C7  t·(1 − pt)                         = 0     is-zero, half two
///  C8  wt − mq·(1 − pt)                   = 0
///  C9  wt·(sgn_q − sgn_r)                 = 0     ties toward zero
/// ```
///
/// The DEGREE-2 half is what the stacked sum-check runs; the AFFINE half is
/// [`affine_at`], discharged by openings at `τ`. Both halves carry the SAME `ν_k`
/// so that each constraint sums to zero as a whole.
///
/// The six stars are the minimum cover of the nine products: `(q,D)` and
/// `(wt, sgn_q−sgn_r)` are isolated edges, `sgn_r` covers `{m, sgn_r−1}`, `sgn_q`
/// covers `{mq, sgn_q−1}`, `t` covers `{t_inv}` and `1−pt` covers `{t, mq}`.
pub fn slot_fg(lay: &ArgLayout, opens: &[E], nu: &[E; 10], d_at: E) -> [(E, E); N_ZC_SLOTS] {
    let two = lift(B::from(2u64));
    let m = recompose_at(lay, opens, G_M);
    let mq = recompose_at(lay, opens, G_Q);
    let t = recompose_at(lay, opens, G_T);
    let sq = opens[lay.base.sgn_q_col];
    let sr = opens[lay.base.sgn_col.expect("SignMag")];
    let ti = opens[lay.base.tie_inv_col.expect("SignMag")];
    let iz = E::one() - opens[lay.pt_col];
    [
        (opens[lay.q_col], -nu[1] * d_at),
        (sr, two * nu[1] * m + nu[4] * (sr - E::one())),
        (sq, two * nu[2] * mq + nu[3] * (sq - E::one())),
        (t, -nu[6] * ti),
        (iz, nu[7] * t - nu[8] * mq),
        (opens[lay.wt_col], nu[9] * (sq - sr)),
        (E::zero(), E::zero()),
        (E::zero(), E::zero()),
    ]
}

/// The AFFINE half of the constraint system, evaluated at `τ` from openings.
///
/// A constraint that is affine in the committed columns contributes
/// `Σ_i eq(τ,i)·A(i) = Ã(τ)` to the stacked sum, and `Ã(τ)` is a fixed linear
/// combination of MLE evaluations — folding it through a sum-check buys nothing.
/// Same discharge `committed_wide_exp::D1_OPENS` performs, and the same binding:
/// every opening is checked against the commitment
/// [`absorb_statement`] bound BEFORE `τ` was squeezed, and only then is this
/// value folded into the sum-check's target.
pub fn affine_at(lay: &ArgLayout, opens: &[E], nu: &[E; 10], d_at: E) -> E {
    let two = lift(B::from(2u64));
    let m = recompose_at(lay, opens, G_M);
    let mq = recompose_at(lay, opens, G_Q);
    let t = recompose_at(lay, opens, G_T);
    nu[1] * (opens[lay.base.z_col] - m)
        + nu[2] * (opens[lay.q_col] - mq)
        + nu[5] * (t + two * m - d_at)
        + nu[6] * opens[lay.pt_col]
        + nu[8] * opens[lay.wt_col]
}

// ---------------------------------------------------------------------------
// The proof and the transcript
// ---------------------------------------------------------------------------

/// Which lookup argument discharges the merged range check. The two arms prove
/// the SAME statement — the `slots · n` virtual witness is covered by the merged
/// table — and hand back the same `(ζ, w(ζ))`, so everything downstream of the
/// lookup is arm-independent. What differs is the bill: the LogUp arm
/// materialises, commits and four-times-opens the helper `h = 1/(α − w)` and
/// REVEALS the `|table|`-long multiplicity vector; the tree takes no inverse,
/// commits no helper and COMMITS the multiplicities.
///
/// Selected by [`requant_ftree_on`] on both sides — see that flag's doc for why
/// the verifier refuses the arm it did not ask for.
pub enum RequantLookup {
    Logup(LogupInstVirtual),
    FTree(crate::logup_ftree_verify::FTreeVirtualProof),
}

impl RequantLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, RequantLookup::FTree(_))
    }
}

pub struct CommittedRequantProof {
    pub col_comms: Vec<LigeroCommitment>,
    pub lookup: RequantLookup,
    /// Every column at the lookup's reduced point — these ARE the lookup's
    /// witness, reconstructed.
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    /// Every column at `τ`, for the affine half.
    pub open_tau: Vec<E>,
    pub open_tau_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Every column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// `q` at the incoming attention claim's point.
    pub q_at: E,
    /// ONE opening on the as-built arm, NONE on the fused one — a `Vec` for
    /// the reason `CommittedWideExpProof`'s `*_proof` fields are (wire v34).
    pub q_at_proof: Vec<LigeroProofExt>,
    /// `z` at the emitted numerator claim's point.
    pub z_at: E,
    pub z_at_proof: Vec<LigeroProofExt>,
    /// **THE FUSED ARM** ([`requant_fused`]), `wire::VERSION` 34. `Some` iff
    /// the run hides activations; then `col_comms` is ONE hiding root, every
    /// `*_proof` vector is EMPTY, and the `3·n_cols + 2` column claims are
    /// discharged by one batch and one opening — see [`FusedRequantArm`].
    pub fused: Option<FusedRequantArm>,
}

/// **THE FUSED REQUANT ARM — issue #99 D3.** The `n_cols` (14 at
/// [`DEPLOYED`]) columns of one head are committed as ONE Ligero matrix,
/// slot-major (`msg[slot·2^n + i] = cols[slot][i]`, padded to
/// [`fused_slot_vars`] slots and zero-extended to [`fused_n_vars`]), so a
/// claim on column `c` at `z` is a claim on the fusion at `[z ‖ bin(c)]`
/// (`committed_wide_exp::fused_point`). Every one of the `3·n_cols + 2`
/// column claims a head raises is recorded, ABSORBED where it is raised, and
/// reduced to one point by [`crate::resident::reduce::verify_batch_claims`];
/// the fusion is then opened ONCE.
///
/// **Hiding.** One matrix, one `K·T` pad, one mask row per head — the wide-exp
/// fusion's arithmetic, at one opening per commitment. As built the family is
/// `n_cols` OPEN commitments and `3·n_cols + 2` openings per head, each of
/// which channel B reads (`full_zkp_training@8ce4b36f:cpu/docs/findings/activation-hiding-2026-10-02.md` §2:
/// 18.75–25 % of every requant column per proof at the reference shape).
///
/// **Soundness of the batch.** Every root is absorbed before the first
/// challenge; every claimed value is absorbed where it is raised; the batch
/// squeezes its `α` after absorbing the whole claim list. A false claim
/// survives only if the `α`-combination of the errors vanishes (degree
/// `N − 1` in `α`, `N = 3·n_cols + 2 = 44`) or the batch sum-check over
/// `fused_n_vars` (degree 2 per round) is fooled: `ε ≤ (43 + 2·22)/p² ≈
/// 2^-121.5` at the reference head (`fused_n_vars` 22), beside Ligero's own
/// `T = 342` regime. What the batch ADDS to the transcript is the class the
/// as-built arm already published — field evaluations of the committed
/// columns at transcript points (44 claims plus `3·fused_n_vars` round
/// coefficients and one final value), never a row of the matrix.
pub struct FusedRequantArm {
    pub batch: crate::resident::reduce::BatchClaimsProof,
    pub open: LigeroProofExt,
}

/// Does this head run the FUSED arm? The statement's privacy (`private`,
/// `hiding.weights() || hiding.x0()`) AND its activation class
/// (`HidingPolicy::ACTIVATIONS`) — both DERIVED on each side, neither read off
/// the proof. Fused iff hiding: the fusion is what makes hiding cost one pad
/// per head instead of `n_cols`, and off the class nothing moves (byte- and
/// transcript-identical to v31's arm but for the two `Vec` length prefixes and
/// the `None` tag).
///
/// `ponytail:` fusion is keyed to the hiding class, not to its own flag. An
/// `open` run that wanted the fusion's size win alone would need a separate
/// knob; none runs the committed requant today.
pub fn requant_fused(private: bool, acts: bool) -> bool {
    private && acts
}

/// Slot variables of the fused commitment: the layout's `n_cols` padded to a
/// power of two (14 → 16, so 4 at [`DEPLOYED`]). The filler slots are zero and
/// no claim point ever selects one.
pub fn fused_slot_vars(p: &ReqParams) -> usize {
    arg_layout(p).n_cols.next_power_of_two().trailing_zeros() as usize
}

/// The width the fusion is committed at: `n_vars` + slot bits, zero-extended
/// at the TOP to the first width a hiding pad is legal at
/// (`committed_rowscale::n_pad_vars`, `fused_col_n_vars_at`'s idiom). At the
/// reference head that is 18 + 4 = 22 and the extension is 0; at the gate
/// fixture it is what lets a short head keep a hiding promise at all.
pub fn fused_n_vars(p: &ReqParams, n_vars: usize) -> usize {
    let base = n_vars + fused_slot_vars(p);
    base + crate::committed_rowscale::n_pad_vars(base, QUERIES, true)
}

/// A claim on column `c` at `z`, as a claim on the fusion: `[z ‖ bin(c) ‖ 0…]`
/// at [`fused_n_vars`]. ONE body for both parties.
pub fn fused_claim(p: &ReqParams, z: &[E], c: usize, value: E) -> EvalClaim<E> {
    let mut point = crate::committed_wide_exp::fused_point(z, c, fused_slot_vars(p));
    point.resize(fused_n_vars(p, z.len()), E::zero());
    EvalClaim { point, value }
}

/// The fused MESSAGE: columns slot-major, zero-filled to `2^fused_n_vars`.
/// ONE body for the prover and the positional gate.
pub fn fused_message(p: &ReqParams, cols: &[Vec<B>], n_vars: usize) -> Vec<B> {
    let len = 1usize << fused_n_vars(p, n_vars);
    let mut msg = Vec::with_capacity(len);
    for c in cols {
        msg.extend_from_slice(c);
    }
    msg.resize(len, B::zero());
    msg
}

pub const DOMAIN_TAG: &[u8] = b"zkml/committed-requant/signmag/v1";

/// Absorb the public statement. Both sides call it identically, before any
/// challenge is squeezed — so `μ`, `ν` and `τ` all range over data that is
/// already bound.
#[allow(clippy::too_many_arguments)]
pub fn absorb_statement(
    transcript: &mut Transcript,
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    d_int: &[u128],
    comms: &[LigeroCommitment],
    pcs: &LigeroPcs,
) {
    transcript.absorb_bytes(DOMAIN_TAG);
    transcript.absorb_bytes(&p.out_frac.to_le_bytes());
    transcript.absorb_bytes(&p.d_max_bits.to_le_bytes());
    transcript.absorb_bytes(&p.range_bits.to_le_bytes());
    transcript.absorb_bytes(&[p.rem as u8, p.qcap as u8]);
    transcript.absorb_bytes(&(n_row_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(n_col_vars as u32).to_le_bytes());
    let d: Vec<B> = d_int.iter().map(|&x| B::from(x as u64)).collect();
    transcript.absorb_field_elements(&d);
    for cm in comms {
        pcs.absorb_commitment_root(cm, transcript);
    }
}

/// The RLC coefficients and the affine-discharge point, squeezed AFTER the
/// columns and the lookup are bound.
pub fn challenges(transcript: &mut Transcript, n_vars: usize) -> ([E; 10], Vec<E>) {
    let nu0 = challenge_goldilocks2(transcript);
    let mut nu = [E::one(); 10];
    for k in 1..10 {
        nu[k] = nu[k - 1] * nu0;
    }
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    (nu, tau)
}

// ---------------------------------------------------------------------------
// MUTATION SWITCHES (tests only)
// ---------------------------------------------------------------------------

// Each disables ONE gate on BOTH sides so the transcript stays in sync.
// `GATE_DISCIPLINE.md` §1. Behind `test-support` and not `cfg(test)` because the
// PROVER half lives in another crate: with `cfg(test)` the prover's `mutf` would
// compile to `false` while the verifier's did not, and every mutation would come
// back GREEN for the worst possible reason (`committed_cast_lean::mutf`).
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Drop the `t = D − 2|r|` range slots — the remainder bound's teeth.
    pub static MUT_DROP_T_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the `|q|` range slots — the magnitude cap that closes the `k·p` alias.
    pub static MUT_DROP_Q_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop C9, the ties-toward-zero pin.
    pub static MUT_DROP_TIE_PIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub fn mutf(#[allow(unused)] which: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        return match which {
            0 => MUT_DROP_T_RANGE.with(|c| c.get()),
            1 => MUT_DROP_Q_RANGE.with(|c| c.get()),
            2 => MUT_DROP_TIE_PIN.with(|c| c.get()),
            _ => false,
        };
    }
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// The slot list the argument actually runs, with the mutation switches applied.
/// Re-padded to a power of two, because `prove_logup_virtual_ext` requires it.
pub fn active_slots(p: &ReqParams) -> (Vec<Slot>, Vec<u32>) {
    let (sl, widths) = sk::slots(p);
    if !mutf(0) && !mutf(1) {
        return (sl, widths);
    }
    let lay = sk::layout(p);
    let group_cols = |label: &str| -> std::ops::Range<usize> {
        let (_, base, ws) =
            lay.groups.iter().find(|(l, _, _)| *l == label).expect("group registered");
        *base..*base + ws.len()
    };
    let t_cols = group_cols(G_T);
    let q_cols = group_cols(G_Q);
    let mut out: Vec<Slot> = sl
        .into_iter()
        .filter(|s| match s {
            Slot::Range(c, _) => {
                !(mutf(0) && t_cols.contains(c)) && !(mutf(1) && q_cols.contains(c))
            }
            _ => true,
        })
        .collect();
    let pad = widths[0];
    while !out.len().is_power_of_two() {
        out.push(Slot::Pad(pad));
    }
    (out, widths)
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

/// Verify one committed softmax requant block.
///
/// Returns the emitted numerator claim — the same object
/// [`crate::stark::requant_ext::verify_softmax_requant_matrix_ext`] returns, at a
/// point squeezed the same way, so the caller's chain is unchanged.
///
/// **Every value the verifier uses is DERIVED or CHECKED.** `d_int` and the
/// parameters are the caller's; `D̃` at three points is computed in closed form
/// from `d_int`; the merged table is built by the verifier from `p` and its own
/// `μ`; every column value entering a constraint is a PCS opening checked
/// against a root absorbed before the challenge that chose the point. The only
/// scalars read out of the proof are `zc_f`/`zc_g`, and both are re-derived from
/// the openings and compared.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_requant(
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    d_int: &[u128],
    d_field: &[B],
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &CommittedRequantProof,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
    // `HidingPolicy::ACTIVATIONS`, off the statement (`AttnPublic::
    // hide_activations`). With `private` it selects the fused arm
    // ([`requant_fused`]).
    acts: bool,
) -> Option<EvalClaim<E>> {
    // ---- (1) PUBLIC PARAMETERS. This is where the `k·p` alias dies. ---------
    if !argument_supported(p) {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let n_vars = n_row_vars + n_col_vars;
    let lay = arg_layout(p);
    // The ARM is derived, never read: a proof whose shape is the other arm's is
    // refused here, before anything is absorbed.
    let fused = requant_fused(private, acts);
    if proof.fused.is_some() != fused {
        return None;
    }
    let mut sink = if fused { ReqSink::Fused(Vec::new()) } else { ReqSink::Direct };
    if proof.col_comms.len() != if fused { 1 } else { lay.n_cols }
        || d_int.len() != rows
        || d_field.len() != rows
        || attn_claim.point.len() != n_vars
    {
        return None;
    }
    // `D ≤ 2^d_max_bits` is what `wrap_closed_by_cap` was evaluated at, so it is
    // not enough for it to hold of the SHAPE — it must hold of these numbers.
    // `denominators_ok` also ties the field form to the integer form; they are
    // two independent inputs.
    let d_ceiling = 1u128 << p.d_max_bits;
    if !crate::stark::requant_ext::denominators_ok(d_int, d_field, d_ceiling) {
        return None;
    }

    let pcs = LigeroPcs { queries: QUERIES };
    absorb_statement(transcript, p, n_row_vars, n_col_vars, d_int, &proof.col_comms, &pcs);

    // ---- (2) THE MERGED RANGE LOOKUP ---------------------------------------
    let mu = challenge_goldilocks2(transcript);
    let (sl, widths) = active_slots(p);
    let table = merged_table(p, mu);
    let lk_vars = n_vars + sl.len().trailing_zeros() as usize;
    // The arm is a PROTOCOL choice, not the prover's: refuse the one this
    // process did not ask for. Both arms are sound, but accepting whichever
    // arrives makes the weaker of any future pair reachable for free.
    if proof.lookup.is_ftree() != requant_ftree_on() {
        return None;
    }
    let (pt_b, want_w_b) = match &proof.lookup {
        RequantLookup::Logup(inst) => {
            verify_logup_virtual_ext(&table, lk_vars, &pcs, transcript, inst)?
        }
        RequantLookup::FTree(f) => {
            let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m =
                crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
            crate::logup_ftree_verify::verify_ftree_virtual(
                &table, lk_vars, &pcs, transcript, f, hide_m,
            )?
        }
    };
    drop(table);
    let lk_lo = pt_b[..n_vars].to_vec();
    if !sink.all(p, &pcs, &proof.col_comms, &lk_lo, &proof.open_lk, &proof.open_lk_proof, transcript)
    {
        return None;
    }
    // Rebuild the lookup witness's MLE at `pt_b` from the constituents. There is
    // no separate folded column that could disagree with the columns it is the
    // fold of.
    let eqhi = eq_weights_ext(&pt_b[n_vars..]);
    let mut got = E::zero();
    for (j, &s) in sl.iter().enumerate() {
        got += eqhi[j] * slot_value_from_opens(&widths, s, mu, &proof.open_lk);
    }
    if got != want_w_b {
        return None;
    }

    // ---- (3) THE AFFINE HALF, BY OPENING AT τ ------------------------------
    let (nu, tau) = challenges(transcript, n_vars);
    if !sink.all(p, &pcs, &proof.col_comms, &tau, &proof.open_tau, &proof.open_tau_proof, transcript)
    {
        return None;
    }
    let d_tau = denom_at(n_col_vars, d_int, &tau);
    let target = -affine_at(&lay, &proof.open_tau, &nu, d_tau);

    // ---- (4) THE STACKED ZERO-CHECK ----------------------------------------
    let (zpt, zprod) =
        verify3_ext(target, n_vars + N_ZC_SLOTS.trailing_zeros() as usize, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    if !sink.all(p, &pcs, &proof.col_comms, &zlo, &proof.open_zc, &proof.open_zc_proof, transcript)
    {
        return None;
    }
    let d_zlo = denom_at(n_col_vars, d_int, &zlo);
    let fg = slot_fg(&lay, &proof.open_zc, &nu, d_zlo);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    let eq_tau = eq_point(&tau, &zlo);
    let (mut fv, mut gv, mut wv) = (E::zero(), E::zero(), E::zero());
    for j in 0..N_ZC_SLOTS {
        if !SLOT_ACTIVE[j] || (j == 5 && mutf(2)) {
            continue;
        }
        wv += zeqhi[j] * eq_tau;
        fv += zeqhi[j] * fg[j].0;
        gv += zeqhi[j] * fg[j].1;
    }
    if fv != proof.zc_f || gv != proof.zc_g || zprod != wv * fv * gv {
        return None;
    }

    // ---- (5) THE ATTENTION CLAIM TIE ---------------------------------------
    // `attn = q·2^-out_frac`, exactly the reveal path's clause, against a
    // committed `q` instead of a derived one.
    if !sink.one(p, &pcs, &proof.col_comms, lay.q_col, &attn_claim.point, proof.q_at, &proof.q_at_proof, transcript)
    {
        return None;
    }
    let inv_f = lift(pow2::<B>(-(p.out_frac as i32)));
    if proof.q_at * inv_f != attn_claim.value {
        return None;
    }

    // ---- (6) THE EMITTED NUMERATOR CLAIM -----------------------------------
    // The incoming claim is absorbed before the point that authorises the
    // outgoing one is squeezed — the reveal arm's `absorb` did the same for `z`
    // and `d_int`, and here `z` is committed instead.
    transcript.absorb_field_elements(&[attn_claim.value.c0, attn_claim.value.c1]);
    transcript.absorb_ext_slice(&attn_claim.point);
    let rho = crate::stark::requant_ext::post_reveal_point(transcript, n_vars);
    if !sink.one(p, &pcs, &proof.col_comms, lay.base.z_col, &rho, proof.z_at, &proof.z_at_proof, transcript)
    {
        return None;
    }
    // ---- (7) THE FUSED DISCHARGE: one batch, one opening (no-op as built). --
    if let ReqSink::Fused(claims) = sink {
        let f = proof.fused.as_ref()?;
        let fnv = fused_n_vars(p, n_vars);
        let c = crate::resident::reduce::verify_batch_claims(fnv, &claims, transcript, &f.batch)?;
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.col_comms[0].root, true),
            &c.point,
            c.value,
            &f.open,
            fnv,
            transcript,
        ) {
            return None;
        }
    }
    Some(EvalClaim { point: rho, value: proof.z_at * inv_f })
}

/// **WHERE A COLUMN CLAIM GOES** — `committed_wide_exp::WexpSink`'s seam, for
/// the requant. As built a claim is discharged where it is raised, by
/// `verify_ext` against its column's own root; fused, the SAME call ABSORBS the
/// claimed value and records an [`EvalClaim`] on the fusion ([`fused_claim`]),
/// and the list is discharged once, at the end of the head. One method for both
/// arms keeps them raising the same claims in the same order.
enum ReqSink {
    Direct,
    Fused(Vec<EvalClaim<E>>),
}

impl ReqSink {
    /// Every column at `point`.
    #[allow(clippy::too_many_arguments)]
    fn all(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        comms: &[LigeroCommitment],
        point: &[E],
        vals: &[E],
        proofs: &[LigeroProofExt],
        transcript: &mut Transcript,
    ) -> bool {
        match self {
            ReqSink::Direct => open_all(pcs, comms, point, vals, proofs, point.len(), transcript),
            ReqSink::Fused(claims) => {
                if vals.len() != arg_layout(p).n_cols || !proofs.is_empty() {
                    return false;
                }
                absorb_claimed(transcript, vals);
                claims.extend(vals.iter().enumerate().map(|(c, &v)| fused_claim(p, point, c, v)));
                true
            }
        }
    }

    /// Column `col` at `point`.
    #[allow(clippy::too_many_arguments)]
    fn one(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        comms: &[LigeroCommitment],
        col: usize,
        point: &[E],
        val: E,
        proofs: &[LigeroProofExt],
        transcript: &mut Transcript,
    ) -> bool {
        match self {
            ReqSink::Direct => {
                proofs.len() == 1
                    && pcs.verify_ext(&comms[col], point, val, &proofs[0], point.len(), transcript)
            }
            ReqSink::Fused(claims) => {
                if !proofs.is_empty() {
                    return false;
                }
                absorb_claimed(transcript, &[val]);
                claims.push(fused_claim(p, point, col, val));
                true
            }
        }
    }
}

/// The fused arm's claimed values, absorbed WHERE THEY ARE RAISED — so every
/// later challenge ranges over values already bound, as it does on the
/// as-built arm, whose `verify_ext` absorbs its opening. ONE body for both
/// parties.
pub fn absorb_claimed(transcript: &mut Transcript, vals: &[E]) {
    let flat: Vec<B> = vals.iter().flat_map(|v| [v.c0, v.c1]).collect();
    transcript.absorb_field_elements(&flat);
}

/// Check one opening per column at a shared point. Both list lengths are checked
/// — `open` and `open_proof` are two independent fields, and checking one while
/// indexing the other with the same `c` was a reachable panic in the lean cast
/// (`exposure_2_a_short_opening_list_panics_the_committed_verifier`).
#[allow(clippy::too_many_arguments)]
fn open_all(
    pcs: &LigeroPcs,
    comms: &[LigeroCommitment],
    point: &[E],
    vals: &[E],
    proofs: &[LigeroProofExt],
    n_vars: usize,
    transcript: &mut Transcript,
) -> bool {
    if vals.len() != comms.len() || proofs.len() != comms.len() {
        return false;
    }
    for (c, cm) in comms.iter().enumerate() {
        if !pcs.verify_ext(cm, point, vals[c], &proofs[c], n_vars, transcript) {
            return false;
        }
    }
    true
}

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

// ---------------------------------------------------------------------------
// The honest witness
// ---------------------------------------------------------------------------

/// The [`ArgLayout::n_cols`] committed columns of one block.
pub struct ReqArgWitness {
    pub cols: Vec<Vec<B>>,
}

/// Build the honest witness, by EXTENDING
/// [`crate::committed_requant_skeleton::build_witness`] rather than restating it.
///
/// That is the whole reason this returns `Option` with no diagnosis of its own:
/// every refusal — a limb one bit short, an over-cap quotient, a `z` outside
/// `(p−1)/2` — is the skeleton's, so the argument cannot be built over an
/// encoding the skeleton would have refused.
///
/// `z` is the scaled numerator the reveal arm reveals; `d` the public per-row
/// denominator; `cols_per_row` the row stride.
pub fn build_witness(
    p: &ReqParams,
    z: &[i128],
    d: &[u128],
    cols_per_row: usize,
) -> Option<ReqArgWitness> {
    if !argument_supported(p) {
        return None;
    }
    let base = sk::build_witness(p, z, d, cols_per_row)?;
    let lay = arg_layout(p);
    let mut cols: Vec<Vec<B>> = base
        .cols
        .iter()
        .map(|c| c.iter().map(|&v| crate::stark::requant_ext::embed_i128(v)).collect())
        .collect();
    debug_assert_eq!(cols.len(), lay.base.n_cols);

    let (_, q_base, q_ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == G_Q).expect("q group");
    let (_, t_base, t_ws) =
        lay.base.groups.iter().find(|(l, _, _)| *l == G_T).expect("t group");
    let mut q_col = Vec::with_capacity(z.len());
    let mut pt_col = Vec::with_capacity(z.len());
    let mut wt_col = Vec::with_capacity(z.len());
    for i in 0..z.len() {
        let recompose = |bse: usize, ws: &[u32]| -> u128 {
            let (mut acc, mut sh) = (0u128, 0u32);
            for (j, &b) in ws.iter().enumerate() {
                acc |= (base.cols[bse + j][i] as u128) << sh;
                sh += b;
            }
            acc
        };
        let mq = recompose(*q_base, q_ws);
        let t = recompose(*t_base, t_ws);
        let sgn_q = base.cols[lay.base.sgn_q_col][i];
        let q = if sgn_q == 1 { -(mq as i128) } else { mq as i128 };
        // `pt = t·t_inv` is the is-NONZERO indicator, and it is computed from the
        // SAME `t_inv` column the skeleton wrote, not from `t != 0`: a witness
        // whose `t_inv` is wrong must fail C6/C7 rather than be repaired here.
        let ti = (base.cols[lay.base.tie_inv_col.expect("SignMag")][i] as u128) % sk::P_U128;
        let pt = (t % sk::P_U128) * ti % sk::P_U128;
        let iz = (sk::P_U128 + 1 - pt) % sk::P_U128;
        let wt = iz * (mq % sk::P_U128) % sk::P_U128;
        q_col.push(crate::stark::requant_ext::embed_i128(q));
        pt_col.push(B::from(pt as u64));
        wt_col.push(B::from(wt as u64));
    }
    cols.push(q_col);
    cols.push(pt_col);
    cols.push(wt_col);
    debug_assert_eq!(cols.len(), lay.n_cols);
    Some(ReqArgWitness { cols })
}

/// The stacked `(w, f, g)` columns of the zero-check, over `N_ZC_SLOTS · n`.
///
/// Prover-side, but it lives here so it is built from [`slot_fg`] — the same body
/// the verifier folds the openings through. Building the two from separate code
/// is how a slot gets proved one way and checked another.
///
/// **PARALLEL, and the correctness argument is about ORDER, not arithmetic.**
/// Every output element is an independent function of its own `(j, i)` — nothing
/// is contracted across either axis — so the only way a parallel map can differ
/// from the serial loop is by permuting the output. Writing through
/// `par_iter_mut` into three preallocated `N_ZC_SLOTS · n` vectors pins each
/// element to its index, so the order is structural rather than a property of
/// the scheduler, and the result is bit-identical at any thread count.
/// `zc_columns_is_the_serial_body_element_for_element` is the gate. Same shape
/// as [`crate::committed_wide_exp::zc_columns_materialized`] (#86), deliberately.
///
/// **No longer on the prove path (#109 P3):** the prover reads the same values
/// through [`zc_rows`] inside the zero-check's round 0. Kept verbatim as the
/// positional reference and the A/B baseline.
pub fn zc_columns_materialized(
    p: &ReqParams,
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    use rayon::prelude::*;
    let _ = p;
    let n = cols[0].len();
    let per_row = 1usize << n_col_vars;
    let eq_tau = eq_weights_ext(tau);
    // READ HERE, ON THE CALLING THREAD. `mutf` is backed by a `thread_local`, so
    // a rayon worker reads the default `false` and the C9 mutation hook stops
    // firing — the gate would go GREEN for the worst possible reason. Hoisting
    // the read is what keeps it reachable from inside the parallel body.
    let drop_tie_pin = mutf(2);
    // An inactive (or mutated-out) slot's three entries are zero, which is what
    // the preallocation already holds — so the pad costs a branch and no write.
    let mut w = vec![E::zero(); N_ZC_SLOTS * n];
    let mut f = vec![E::zero(); N_ZC_SLOTS * n];
    let mut g = vec![E::zero(); N_ZC_SLOTS * n];
    w.par_iter_mut().zip(f.par_iter_mut()).zip(g.par_iter_mut()).enumerate().for_each(
        |(t, ((wt, ft), gt))| {
            let (j, i) = (t / n, t % n);
            if !SLOT_ACTIVE[j] || (j == 5 && drop_tie_pin) {
                return;
            }
            let cv: Vec<E> = cols.iter().map(|c| lift(c[i])).collect();
            let d_at = lift(B::from(d_int[i / per_row] as u64));
            let fg = slot_fg(lay, &cv, nu, d_at);
            *wt = eq_tau[i];
            *ft = fg[j].0;
            *gt = fg[j].1;
        },
    );
    (w, f, g)
}

/// [`zc_columns_materialized`] read one element at a time, for the prover's
/// `prove3_ext_stacked` (#109 P3): `(live, at)` with `at(i) = (w, [(f, g); slot])`
/// at stacked index `j·n + i`; a `!live` slot (the two pads, and slot 5 under the
/// C9 hook) is zeroed by the consumer. One `cv` per element instead of one per
/// (slot, element). `mutf(2)` is read HERE, on the calling thread, for the same
/// `thread_local` reason as the materialised body.
/// `zc_rows_is_zc_columns_element_for_element` is the gate.
pub fn zc_rows<'a>(
    lay: &'a ArgLayout,
    cols: &'a [Vec<B>],
    n_col_vars: usize,
    d_int: &'a [u128],
    nu: &'a [E; 10],
    tau: &[E],
) -> ([bool; N_ZC_SLOTS], impl Fn(usize) -> (E, [[E; 2]; N_ZC_SLOTS]) + Sync + 'a) {
    let eq_tau = eq_weights_ext(tau);
    let mut live = SLOT_ACTIVE;
    if mutf(2) {
        live[5] = false;
    }
    let at = move |i: usize| {
        let cv: Vec<E> = cols.iter().map(|c| lift(c[i])).collect();
        let d_at = lift(B::from(d_int[i >> n_col_vars] as u64));
        (eq_tau[i], slot_fg(lay, &cv, nu, d_at).map(|(f, g)| [f, g]))
    };
    (live, at)
}

#[cfg(test)]
mod tests;
