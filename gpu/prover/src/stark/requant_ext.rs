//! STARK bet, production port: the softmax normalization DIVISION-REQUANT, the
//! one reduction the commit-nothing attention half needs beyond the MLP's casts.
//!
//! Softmax's `P = exp·(1/Σexp)` has a field inverse, so the attention output is
//! not a dyadic and can't feed a normal cast. But `1/Σexp` is a *single scalar*
//! over the whole linear attention, so the entire chain below the output stays
//! dyadic if we pull it out and normalize only once, at the output boundary:
//!   attn = round( N / D ),   N = Σexpⱼ·Vⱼ·Wo  (dyadic),  D = Σexp·2^s  (revealed).
//! This module proves that division-with-rounding commit-nothing over GF(p²):
//! reveal the quotient `q` and remainder `rem`, prove the field identity
//!   N = q·D + rem     with  |rem| < D  (range-checked),
//! and reduce a claim on the requantized output `attn` (= q at frac 0 here) to a
//! claim on the dyadic numerator `N` (which chains down through Wo/AV/exp with no
//! inverse). Challenge-free (reveal + evaluate-at-point), like the casts. The
//! rounding-mode soundness margin (|rem|<D vs |rem|≤D/2) is a step-2 audit item;
//! this establishes the mechanism, tamper-tested.
//!
//! (Integer division, output frac = 0, for the mechanism. Fixed-frac output
//! `attn = round(N·2^f/D)/2^f` and the attention wiring are the next increments.)
//!
//! # What this argument binds — and what it does NOT
//!
//! (An earlier version of this doc overclaimed; these are the checks that are
//! actually performed, and the holes that remain.)
//!
//! The verifier holds `q`, `rem` and the PUBLIC per-row `D` in the clear, and
//! checks:
//! 1. **denominator well-formedness** — `0 < D < 2^62`, and the field form
//!    `d_field` EQUALS the integer form `d_int`. They are independent verifier
//!    inputs; unchecked, a prover normalizes by one number and range-checks the
//!    remainders against another.
//! 2. **remainder range** — `2·|rem| ≤ D` (round-to-nearest; the looser `|rem|<D`
//!    admits an off-by-one quotient).
//! 3. **quotient integrality/range** — every `qᵢ` must be a *canonical small
//!    signed integer*, `|qᵢ| < 2^(out_frac + Q_INT_BITS)`. `q` is otherwise a free
//!    field element: with `q` unconstrained, two revealed rows with different `D`
//!    give a 4×4 linear system over the base field whose solution keeps the output
//!    binding `q(ρ)·2^-f = attn(ρ)` intact while shifting the emitted numerator
//!    claim by ANY target (executed;
//!    `tests::softmax_requant_rejects_unconstrained_q_forgery`).
//! 4. **post-reveal evaluation point** — the numerator claim is emitted at a
//!    Fiat–Shamir point `ρ'` squeezed AFTER `q`/`rem` are absorbed. This is what
//!    makes 1–3 load-bearing: `N = (q·D+rem)·2^-f` is an identity for ANY revealed
//!    `q`,`rem`, so if the point were the (already known) incoming one, the prover
//!    could pick a reconstruction that agrees with the true `N` only at that single
//!    point. With `ρ'` post-reveal, Schwartz–Zippel pins the reconstructed vector
//!    to the true numerator VECTOR (error `≤ v/|GF(p²)|`), and then 1–3 pin
//!    `(q,rem)` — hence the output — element-wise.
//!
//! 5. **element-wise uniqueness (the D-dependent cap).** Checks 1–3 alone do NOT
//!    pin `(q,rem)`: the identity is over the field, so for any integer `k`,
//!    `N·2^up + k·p` is the SAME field element and the ALIAS
//!    `q' = round_div(N·2^up + k·p, D)`, `rem' = N·2^up + k·p − q'·D`
//!    satisfies it, has `2|rem'| ≤ D` *by construction* (round-to-nearest, so
//!    check 2 is free) and passes check 3 for the whole band
//!    `|k| ≲ 2^(out_frac+Q_INT_BITS)·D/p`. **No wrap of the honest `N` is needed —
//!    the forger introduces the wrap.** Check 4 is no defence either: the
//!    reconstruction `(q'D+rem')·2^-f` is bit-identical to the honest one, so the
//!    emitted numerator claim is still the TRUE `N`'s MLE and everything below the
//!    requant verifies honestly, while the CONSUMED output claim `attn = q'·2^-f`
//!    is attacker-chosen (executed at `out_frac = 18`, `D ≈ 2^32`: all 16/16 cells
//!    aliased, one cell's output moved by ~1.5·10⁷ against an honest magnitude of
//!    ~2 — `tests::softmax_requant_rejects_field_wrap_alias_forgery`).
//!
//!    The fix is the uniqueness condition itself, enforced per element:
//!    `2·|q|·D + D < p`, i.e. `|q|·D + D/2 < p/2`. Any two accepted `(q,rem)`,
//!    `(q',rem')` congruent mod `p` then differ by
//!    `Δ = (q−q')·D + (rem−rem')` with `|Δ| ≤ (|q|+|q'|)·D + D < p`, so `Δ = 0`.
//!    (Residual: `Δ = 0` still allows `|q−q'| = 1` with `rem = ±D/2` — the
//!    round-to-nearest TIE, where both quotients are legitimate nearest roundings.
//!    That is a ±1-ulp-at-`out_frac` fidelity ambiguity, not a forgery channel.)
//!    Honest provers are unaffected because honest `|q|·D ≈ |N·2^up|`, which is
//!    the SCALED NUMERATOR magnitude and does not grow with `D`: the cap is really
//!    the scale discipline `|N·2^up| < p/2 − D`. Measured headroom (see
//!    `tests::softmax_requant_headroom_at_real_configs`): resident attention
//!    (`out_frac = 18`, `D ≈ 2^32`) allows `|q| < 2^31` against `~2^18` honest;
//!    the LM-head CE softmax (`HEAD_SOFTMAX_FRAC = 20`, wide-exp
//!    `out_frac_bits = 30`) has ~13 bits of headroom *at every `D`*, since honest
//!    `|q|·D = exp·2^20 ≤ 2^50 ≪ p/2`. It gets tight (~2 bits) only for a
//!    long-context attention with `D ≈ 2^43` (seq 8192 at `out_frac_bits = 30`).
//! 6. **`out_frac` is bounded** (`≤ MAX_OUT_FRAC`). It is a prover-supplied public
//!    parameter, and check 3's cap used to saturate at `MAX_MAG_BITS`: at
//!    `out_frac ≥ 38` it degenerated to `|q| < 2^62`, which `is_small_signed_int`
//!    accepts for about half the field — reviving the unconstrained-`q` class of
//!    check 3. `MAX_OUT_FRAC` is exactly the largest `out_frac` at which the cap
//!    does NOT saturate, so the check is always load-bearing.
//!
//! It does **not** bind:
//! - **that `D` is the true softmax denominator.** The reconstruction is exact for
//!   ANY `D > 0`. The CALLER must tie `D` to `Σexp` (see the `exp_row_sums`
//!   binding in `stark::attn::faithful_ext` / `resident::attn::sound`).

use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Ext};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::{BigInteger, PrimeField};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **The VERIFIER half of this module lives in `zkml_reduction::stark::requant_ext`**
// (TCB_SPLIT_MAP.md §5.2 step 2): `verify_softmax_requant_ext`,
// `verify_softmax_requant_matrix_ext`, `SoftmaxRequantProofExt`, every BOUND
// they enforce (`denominators_ok`, `q_ok`'s uniqueness cap, `Q_INT_BITS` /
// `MAX_MAG_BITS` / `MAX_OUT_FRAC`) and the Fiat-Shamir pair `absorb` /
// `post_reveal_point`. Re-exported, so every call site here is unchanged and no
// transcript byte moves.
//
// What stays is the two `prove_*`, `round_div_i128`, and the whole `[CAP]`
// diagnostic apparatus — which is called only from the provers and formats
// strings for a human, so it is not part of the reduction.
pub use zkml_reduction::stark::requant_ext::*;


/// The WORST cell for the uniqueness cap: the index maximising `2·|q|·D + D`,
/// with its decoded `|q|` and its row denominator.
///
/// Only called on the failure path, so it may be a second scan. Elements that do
/// not decode at `bits` are the MAGNITUDE cap's business and are skipped here —
/// reporting one of those against the uniqueness cap would name the wrong cure.
fn worst_uniqueness_cell(q: &[B], bits: u32, d_int: &[u128], cols: usize) -> Option<(usize, u128, u128)> {
    (0..q.len())
        .filter_map(|i| {
            let (_sign, mag) = crate::wide::decompose_exact_dyadic::<B>(q[i], 0, bits)?;
            Some((i, mag as u128, d_int[i / cols]))
        })
        .max_by(|a, b| (2 * a.1 * a.2 + a.2).cmp(&(2 * b.1 * b.2 + b.2)))
}

/// Bits needed to hold `v` (0 → 0).
fn bits_of(v: u128) -> u32 {
    128 - v.leading_zeros()
}

/// The uniqueness cap's failure, with the numbers and the levers.
///
/// The bare `assert!` this replaces named the inequality and nothing else — no
/// site, no row, no magnitudes, no indication of WHICH scale to move. The real
/// Llama-3.2-1B checkpoint died on it at the smallest realistic configuration
/// (`STATUS.md` Table 3), and the message could not say by how many bits or why.
/// Same treatment as `resident::model::faithful_inference::dyadic_ints` and
/// `scale::guard_budget`: the panic names its own cure.
///
/// THE ONE STRUCTURAL FACT a reader needs here, because it is counter-intuitive
/// and it redirects the obvious fix: **an operand-edge fp8 cast upstream does not
/// move this cap.** `|q|·D ≈ |N·2^up|` is the SCALED NUMERATOR, and an fp8 cast is
/// value-preserving — it lowers `num_frac` and raises `up = out_frac − num_frac`
/// by exactly the same amount, so the product is invariant. The operand edge is
/// the cure for the *other* wall at this chain (the `dyadic_ints` mantissa budget
/// on `num`, `CODESIGN §2.1`); this one is a statement about `out_frac` and `D`.
fn uniqueness_cap_diagnosis(
    q: &[B],
    q_bits: u32,
    d_int: &[u128],
    cols: usize,
    out_frac: u32,
    num_frac: u32,
) -> String {
    let Some((i, mag, d)) = worst_uniqueness_cell(q, q_bits, d_int, cols) else {
        return "scaled numerator too large for the field: |q|·D_row + D_row/2 must be < p/2, \
                and no cell decoded at the magnitude cap so the worst one cannot be named"
            .to_string();
    };
    let lhs = 2 * mag * d + d;
    let (qb, db, lb) = (bits_of(mag), bits_of(d), bits_of(lhs));
    // The output this quotient stands for: |q|·2^-out_frac.
    let out_exp = qb as i64 - out_frac as i64;
    format!(
        "scaled numerator too large for the field: |q|·D_row + D_row/2 must be < p/2; \
         the requant scales must keep |N·2^(out_frac-num_frac)| < p/2.\n\
         WORST CELL: index {i} (row {row} of {rows}), |q| = {mag} (~2^{qb}), \
         D_row = {d} (~2^{db}); 2·|q|·D_row + D_row needs {lb} bits against the \
         64-bit modulus — {over} bits OVER.\n\
         DECOMPOSITION (all three terms are public except the last): out_frac {out_frac}, \
         num_frac {num_frac}, up {up}. The quotient IS the requantized output at out_frac, \
         so this cell's output magnitude is ~2^{out_exp}, and \
         log2(|q|·D) = {out_exp} + {out_frac} (out_frac) + {db} (D_row).\n\
         THE THREE LEVERS, in the order they are worth trying:\n\
         (a) D_row = Σ_j exp is set by `WideExpConfig::out_frac_bits` (each exp < \
         2^out_frac_bits, so D ≲ seq·2^out_frac_bits). Lowering it lowers this cap's \
         left-hand side ONE-FOR-ONE, and it costs only softmax FRACTIONAL precision — \
         which is orders of magnitude finer than the fp8 grid the forward attests anyway.\n\
         (b) out_frac is the shared attention frac, `max(x_frac, max_h num_frac)`. It is \
         pinned from BELOW by the residual add (`attn` is summed into `x` at `x_frac`), so \
         it cannot be lowered without re-fracing the residual.\n\
         (c) the OUTPUT MAGNITUDE ~2^{out_exp} is a property of the WEIGHTS, not of any \
         scale. If it is far above O(1) the checkpoint has outlier ('massive') activations \
         and the headroom this module documents (honest |q| ~ 2^18) does not describe it.\n\
         WHAT WILL NOT HELP: an operand-edge fp8 cast on AV / on the softmax numerator. \
         An fp8 cast is VALUE-PRESERVING, so it lowers num_frac and raises `up` by the same \
         amount and leaves |N·2^up| = |q|·D EXACTLY where it was. That cast is the cure for \
         the mantissa-budget wall on `num` (`dyadic_ints`, CODESIGN §2.1) — a different wall \
         at the same chain. Do NOT raise MAX_MAG_BITS: the cap is what makes the accepted \
         (q, rem) unique, and 63/64 are vacuous over Goldilocks.",
        row = i / cols,
        rows = d_int.len(),
        over = lb.saturating_sub(64),
        up = out_frac - num_frac,
    )
}

/// Are the prove-time `[CAP]` margin reports on? Same prefix convention as the
/// `[OPERAND-EDGE]` lines (`resident::mlp::sound`). Off ⇒ not one extra scan (see
/// [`maybe_report_uniqueness_margin`]).
///
/// **`ZKML_PROFILE` used to turn this on too, and that was an observer effect
/// worth 26 % of the leaf it was being used to measure** (MEASURED,
/// `REQUANT_REVEAL_REDUCTION.md` §1.3: `arg.requant.margin` 0.777 s of a 2.957 s
/// `arg.requant` at L = 2, seq 128, real checkpoint). The margin report is a
/// full extra scan of `q` with a `u128` product per element, and it ran inside
/// every profiled measurement of `arg.requant` — including the ones
/// `APPORTION_SEQ.md` fitted to seq 4096. A diagnostic must not be gated on the
/// switch that measures the thing it is inside; `ZKML_FRAC_TRACE` asks for it,
/// `ZKML_PROFILE` does not.
pub fn cap_trace_on() -> bool {
    // Tests force it per-thread instead of mutating the environment (`set_var` is
    // unsafe in edition 2024, and the suite is multithreaded).
    #[cfg(test)]
    if let Some(forced) = cap_sink::forced() {
        return forced;
    }
    crate::runtime::flag("ZKML_FRAC_TRACE")
}

/// Where a `[CAP]` line goes. `println!` in production; in tests it also lands in
/// a thread-local sink so the emission itself — not just the arithmetic — is
/// checkable without mutating the process environment (edition 2024 makes
/// `env::set_var` unsafe, and the suite is multithreaded).
fn emit_cap(line: String) {
    #[cfg(test)]
    cap_sink::push(&line);
    println!("{line}");
}

#[cfg(test)]
mod cap_sink {
    use std::cell::{Cell, RefCell};
    thread_local! {
        static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn push(l: &str) {
        LINES.with(|c| c.borrow_mut().push(l.to_string()));
    }
    pub fn take() -> Vec<String> {
        LINES.with(|c| std::mem::take(&mut *c.borrow_mut()))
    }
    pub fn forced() -> Option<bool> {
        FORCE.with(Cell::get)
    }
    /// Force [`super::cap_trace_on`] on THIS thread; `None` restores the env gate.
    pub fn force(v: Option<bool>) {
        FORCE.with(|c| c.set(v));
    }
}

/// The prove-time **margin** line for the uniqueness cap.
///
/// The cap itself is pass/fail: it says nothing at all until the run dies on it,
/// which is exactly how the real Llama-3.2-1B checkpoint spent a box session
/// (`STATUS.md` Table 3 — 1 bit over at seq 4, found only by the panic). This
/// reports the SAME worst cell [`uniqueness_cap_diagnosis`] would name, on the
/// success path, so a box run can see the cap approaching (a shrinking margin as
/// seq grows) instead of hitting it.
///
/// The reported quantity is the cap's literal left side, `|q|·D_row + D_row/2`,
/// against the half-modulus budget `p/2` (~2^63) — `q_ok`'s inequality, halved.
/// `margin = 63 − bits(lhs)`; ≤ 0 means the cap is already lost or one doubling
/// away. Returns `None` when no cell decodes at `bits` (that is the MAGNITUDE
/// cap's business, and naming such a cell here would name the wrong cure).
fn uniqueness_cap_margin_line(
    site: &str,
    q: &[B],
    q_bits: u32,
    d_int: &[u128],
    cols: usize,
) -> Option<String> {
    let (i, mag, d) = worst_uniqueness_cell(q, q_bits, d_int, cols)?;
    let lhs = mag * d + d / 2;
    let (a, b, c) = (bits_of(mag), bits_of(d), bits_of(lhs));
    Some(format!(
        "[CAP] site={site} cell {i} (row {row} of {rows}) worst |q|~2^{a} D_row~2^{b} \
         lhs 2^{c} vs 2^63 -> margin {margin} bits",
        row = i / cols,
        rows = d_int.len(),
        margin = 63i64 - i64::from(c),
    ))
}

/// Emit [`uniqueness_cap_margin_line`] when `on`. `on` is a parameter rather than
/// a direct [`cap_trace_on`] call so the emission is testable without touching the
/// process environment; every production caller passes `cap_trace_on()`.
fn maybe_report_uniqueness_margin(
    on: bool,
    site: &str,
    q: &[B],
    q_bits: u32,
    d_int: &[u128],
    cols: usize,
) {
    if !on {
        return;
    }
    if let Some(line) = uniqueness_cap_margin_line(site, q, q_bits, d_int, cols) {
        emit_cap(line);
    }
}

/// Companion `[CAP]` line: the share of softmax `exp` cells that survive the
/// 20-bit scale (`attention::ATTN_EXP_OUT_FRAC_BITS`) as NONZERO.
///
/// Why it is here and not left to the fixtures: dropping the exp scale 30 → 20 to
/// buy uniqueness-cap headroom pays in softmax fractional precision, and a real
/// checkpoint's attention SINKS (one dominant key, everything else many nats
/// below) flush harder than any synthetic fixture — so the flush rate is a
/// property of the weights that only a real run can report.
///
/// Two denominators, because a causal mask makes masked cells structurally zero
/// and counting those as "flushed" would overstate the loss:
/// * `all` — nonzero over every cell (a LOWER bound on the live share);
/// * `prefix` — nonzero over the per-row prefix up to that row's last live cell,
///   which is a subset of the unmasked cells (an UPPER bound on the live share).
///
/// The true flush rate lies between them; on an uncausal (fully dense) row they
/// coincide. Cheap: one pass, and only when `on`.
pub fn report_live_exp_fraction(on: bool, site: &str, exp: &[u64], rows: usize, cols: usize) {
    if !on || exp.len() != rows * cols || rows == 0 || cols == 0 {
        return;
    }
    let (mut live, mut prefix) = (0usize, 0usize);
    for r in 0..rows {
        let row = &exp[r * cols..(r + 1) * cols];
        live += row.iter().filter(|&&e| e != 0).count();
        prefix += row.iter().rposition(|&e| e != 0).map_or(0, |j| j + 1);
    }
    let pct = |n: usize, d: usize| if d == 0 { 0.0 } else { 100.0 * n as f64 / d as f64 };
    emit_cap(format!(
        "[CAP] live-exp site={site} rows {rows} cols {cols}: nonzero {live}/{} = {:.2}% of ALL \
         cells (lower bound; masked cells are structurally zero), {live}/{prefix} = {:.2}% of the \
         per-row live prefix (upper bound)",
        rows * cols,
        pct(live, rows * cols),
        pct(live, prefix),
    ));
}

/// Prover: reduce a GF(p²) claim on the requantized output `attn = round(N/D)`
/// to a claim on the dyadic numerator `N`. `numerator_int[i]` is `Nᵢ`'s signed
/// integer value (the prover's witness); `d_int` is `D` (> 0); `d_field` its
/// field embedding. `attn_claim` is the consumed output claim.
#[track_caller]
pub fn prove_softmax_requant_ext(
    numerator_int: &[i128],
    d_int: u128,
    d_field: B,
    out_frac: u32,
    n_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, SoftmaxRequantProofExt) {
    // M0-A budget bucket: "requant/cast" (single-row softmax division requant).
    // The matrix twin was bucketed from the start; this one was not, so its work
    // landed in the unattributed residual (M0_REVIEW defect 6).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", n_vars as u64, 1u128 << n_vars);
    assert_eq!(numerator_int.len(), 1usize << n_vars);
    assert!(d_int > 0, "denominator must be positive");
    // The PROVER's ceiling is the loose one on purpose: the tight
    // `cols·2^out_frac_bits` bound is a property of the exp TABLE, which an
    // honest prover never forges, so it can only fail here if the caller is
    // already broken. The verifier is where the ceiling has to be derived.
    assert!(denominators_ok(&[d_int], &[d_field], D_MAX_LOOSE), "denominator must be < 2^62 and match its field form");
    assert!(out_frac <= MAX_OUT_FRAC, "out_frac {out_frac} exceeds MAX_OUT_FRAC {MAX_OUT_FRAC}");
    let di = d_int as i128;
    let two_f = 1i128 << out_frac; // output is at fixed frac `out_frac`

    // The reveal is the RECOMBINATION `z = q·D + rem = N·2^f`; `q` is derived
    // (here and at the verifier) rather than shipped, so it is built alongside
    // only for the caps, the diagnosis and the output binding.
    let mut z = Vec::with_capacity(numerator_int.len());
    let mut q = Vec::with_capacity(numerator_int.len());
    for &n in numerator_int {
        // attn = round(N/D) at frac f: q = round(N·2^f / D); rem = N·2^f − q·D, |rem| ≤ D/2 < D.
        let scaled = (n as f64) * (two_f as f64) / (di as f64);
        let qc = scaled.round() as i128;
        let zi = n * two_f;
        debug_assert!(2 * (zi - qc * di).unsigned_abs() <= d_int, "remainder must be ≤ D/2 (round-to-nearest)");
        // An over-cap `z` truncates here; the uniqueness assert below is the
        // barrier (`2|q|D + D < p` implies `|z| ≤ |q|D + D/2 < p/2`) and it
        // fires with the full diagnosis before this value is used for anything.
        z.push(embed_i128(zi));
        q.push(embed_i128(qc));
    }
    let proof = SoftmaxRequantProofExt { z };
    let q_bits = q_mag_bits(out_frac);
    assert!(
        q.iter().all(|&q| is_small_signed_int(q, q_bits)),
        "quotient out of range: |q| must be < 2^{q_bits} (output magnitude cap)"
    );
    // Uniqueness cap (module doc check 5): the SCALED numerator must fit the field
    // with room for the remainder, else `(q,rem)` is not the unique integer
    // solution and the prover could substitute a `k·p` alias.
    // SIBLING of the matrix twin's cap: the same diagnosis, so a single-row caller
    // is not left with the bare inequality the matrix path outgrew. This numerator
    // is already at frac 0 (it is scaled by the full `2^out_frac`), so `num_frac`
    // is 0 and `up == out_frac`.
    assert!(
        q.iter().all(|&q| q_ok(q, q_bits, d_int)),
        "{}",
        uniqueness_cap_diagnosis(&q, q_bits, &[d_int], q.len().max(1), out_frac, 0)
    );
    // The margin the cap has LEFT, at the call site (`#[track_caller]`), so a box
    // run watches it shrink instead of meeting the panic above.
    maybe_report_uniqueness_margin(
        cap_trace_on(),
        &std::panic::Location::caller().to_string(),
        &q,
        q_bits,
        &[d_int],
        q.len().max(1),
    );
    absorb(transcript, &proof, &[d_int], out_frac, n_vars);
    // Post-reveal challenge point: the numerator claim is emitted THERE, not at
    // the (already known) output point.
    let rho = post_reveal_point(transcript, n_vars);

    // attn = q·2^-f; N·2^f = z ⇒ N = z·2^-f, one scalar multiply on the claim.
    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    debug_assert_eq!(
        eval_base_at_ext(&q, &attn_claim.point) * inv_f,
        attn_claim.value,
        "attn claim must equal q·2^-f"
    );
    let _ = d_field; // absorbed and checked against `d_int`; the reveal is `z`
    let n_val = eval_base_at_ext(&proof.z, &rho) * inv_f;
    (EvalClaim { point: rho, value: n_val }, proof)
}


// ---------------------------------------------------------------------------
// Multi-row (S-query) division-requant: the attention output is `2^n_row_vars`
// query rows × `2^n_col_vars` head dims, and EACH query row normalizes by its
// OWN denominator `D_r = Σexpⱼ(row r)`. `attn[r,c] = round(N[r,c]·2^f / D_r)`.
// ---------------------------------------------------------------------------

// `round_div_i128` MOVED to `zkml_reduction::stark::requant_ext` with the
// recombination reveal — the verifier derives `(q, rem)` from `z` and so needs
// the same division. It is still visible here through this module's `pub use`,
// so the deployed forward (`resident::attn::ops`) and the CUDA twin
// (`round_div_i128_dev`) are unaffected. (Note `f64::round` ties AWAY from zero
// where this ties TOWARD it; only `prove_softmax_requant_ext`, the single-row
// mechanism path, still uses f64.)

/// Prover: per-row denominators `d_int[r]`/`d_field[r]`. Reduces the requantized
/// output-matrix claim to the numerator-matrix claim.
///
/// `numerator_int` is the EXACT integer numerator `N` at fractional scale
/// `num_frac` (i.e. the true real numerator is `N·2^-num_frac`); the requantized
/// output is at `out_frac ≥ num_frac`. The returned numerator claim reconstructs
/// `N_field = (q·D + rem)·2^-out_frac`, which equals the fractional field value
/// `N·2^-num_frac` (so it matches the downstream field matmul even when the true
/// integer `N` exceeds the Goldilocks modulus). The verifier is unchanged — it
/// never sees `num_frac`; it only range-checks `|rem|<D` and binds `q`.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn prove_softmax_requant_matrix_ext(
    numerator_int: &[i128],
    d_int: &[u128],
    d_field: &[B],
    out_frac: u32,
    num_frac: u32,
    n_row_vars: usize,
    n_col_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, SoftmaxRequantProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // M0-A budget bucket: "requant/cast" (the softmax division requant).
    let _bkt = crate::profile::scope_cpu("bkt.cast");
    crate::profile::hist("bkt.cast.elems", (n_row_vars + n_col_vars) as u64, (rows * cols) as u128);
    assert_eq!(numerator_int.len(), rows * cols);
    assert_eq!(d_int.len(), rows);
    assert!(d_int.iter().all(|&d| d > 0), "denominators must be positive");
    assert!(denominators_ok(d_int, d_field, D_MAX_LOOSE), "denominators must be < 2^62 and match their field forms");
    assert!(out_frac >= num_frac, "output frac {out_frac} must be >= numerator frac {num_frac}");
    assert!(out_frac <= MAX_OUT_FRAC, "out_frac {out_frac} exceeds MAX_OUT_FRAC {MAX_OUT_FRAC}");
    assert_eq!(attn_claim.point.len(), n_row_vars + n_col_vars, "attn claim arity");
    // Scale the integer numerator to the output frac: N·2^(out_frac-num_frac).
    let up = out_frac - num_frac;

    // The witness pair, one independent element per index — bit-identical
    // whether the map runs serially or under rayon.
    //
    // `z = N·2^up` IS the reveal (the recombination `q·D + rem`, unscaled); `q`
    // is built alongside because the prover still owes the magnitude cap, the
    // uniqueness diagnosis and the output-claim binding — it is simply no longer
    // SHIPPED, and the verifier re-derives it from `z` with the same division.
    // The remainder is gone from both sides.
    let cell = |i: usize| -> (B, B) {
        let di = d_int[i / cols] as i128;
        let z = numerator_int[i].checked_shl(up).expect("numerator scaling overflow");
        let qc = round_div_i128(z, di);
        debug_assert!(
            2 * (z - qc * di).unsigned_abs() <= d_int[i / cols],
            "remainder must be ≤ D_row/2 (round-to-nearest)"
        );
        // An over-cap `z` truncates in the `as u64`; the uniqueness assert below
        // is the barrier (`2|q|D + D < p` ⟹ `|z| ≤ |q|D + D/2 < p/2`) and it
        // fires with the full diagnosis before this value is used for anything.
        (embed_i128(z), embed_i128(qc))
    };
    let n_cells = rows * cols;
    // `unzip` on an INDEXED (parallel) iterator preserves index order, so the
    // witness vectors are element-for-element what a serial push loop produces.
    // Per-phase leaves. `arg.requant` is the #2 prove leaf and it was a single
    // opaque scope; REQUANT_REVEAL_REDUCTION.md needed to know which half of it
    // an encoding change would touch, and the fixture microbench and the real
    // run disagreed by 2.3x on the answer.
    let (z, q): (Vec<B>, Vec<B>) = crate::profile::timed("arg.requant.witness", || {
        if n_cells >= PAR_MIN {
            (0..n_cells).into_par_iter().map(cell).unzip()
        } else {
            (0..n_cells).map(cell).unzip()
        }
    });
    let proof = SoftmaxRequantProofExt { z };
    let q_bits = q_mag_bits(out_frac);
    // Both caps come off ONE `decompose_exact_dyadic` per element (`q_ok` used to
    // redo the decomposition `is_small_signed_int` had just done), and the scan
    // is parallel. The assert ORDER is preserved: the magnitude cap reports
    // first, exactly as when these were two sequential `all()`s.
    let (all_small, all_unique) =
        crate::profile::timed("arg.requant.caps", || q_caps_ok(&q, q_bits, d_int, cols));
    assert!(all_small, "quotient out of range: |q| must be < 2^{q_bits} (output magnitude cap)");
    // Uniqueness cap (module doc check 5), per row denominator. The diagnosis is
    // built ONLY on the failure path (it rescans), so the happy path is unchanged.
    // Under the recombination reveal this is a COMPLETENESS assert, not a
    // soundness one: the `k·p` alias it used to exclude is unrepresentable, but
    // `2|q|D + D < p` is exactly `|z| < p/2`, i.e. the condition under which the
    // integer recombination the prover is about to embed does not wrap the
    // field. The diagnosis — which names the three levers — is unchanged.
    assert!(all_unique, "{}", uniqueness_cap_diagnosis(&q, q_bits, d_int, cols, out_frac, num_frac));
    // Same margin report as the single-row twin (fix one, report at BOTH sites).
    // Its own leaf, because it is a full extra scan and it used to be gated on
    // `ZKML_PROFILE` — see `cap_trace_on`.
    crate::profile::timed("arg.requant.margin", || {
        maybe_report_uniqueness_margin(
            cap_trace_on(),
            &std::panic::Location::caller().to_string(),
            &q,
            q_bits,
            d_int,
            cols,
        )
    });
    {
        // The CONTROL for `arg.lookup_absorb`'s core-second reading: the same
        // bulk primitive, on the same run, measured AT the Sha256 floor
        // (8.6 GB in 4.821 s = 1.78 GB/s at L=4 seq 4096, flat per call across
        // L=1/2/4). If lookup's core-seconds differ in KIND from this one's, the
        // difference is the diagnosis.
        let _g = crate::profile::scope_cpu("arg.requant.absorb");
        absorb(transcript, &proof, d_int, out_frac, n_row_vars + n_col_vars);
    }
    let rho = post_reveal_point(transcript, n_row_vars + n_col_vars);

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    debug_assert_eq!(
        eval_base_at_ext(&q, &attn_claim.point) * inv_f,
        attn_claim.value,
        "attn claim must equal q·2^-f"
    );
    // N = z·2^-f. The `arg.requant.reconstruct` leaf is GONE with the vector it
    // built: the MLE is linear, so the whole reconstruction is one scalar
    // multiply on the emitted claim.
    let _ = d_field;
    let n_val = crate::profile::timed("arg.requant.eval", || eval_base_at_ext(&proof.z, &rho) * inv_f);
    (EvalClaim { point: rho, value: n_val }, proof)
}

#[cfg(test)]
mod tests;
