//! **The gate that would have caught the eleven-day `stark_train_model_bench`
//! outage** (`TRAIN_BENCH_REVIVED.md`).
//!
//! # Why this file exists at all, and why in `tests/` rather than in `src/`
//!
//! `examples/stark_train_model_bench` — the harness behind the repository's
//! published training overhead figures — panicked seven seconds into the real
//! checkpoint from 2026-08-03 to 2026-08-14 and nobody noticed, because the
//! standing check was `cargo test --workspace --lib`, which builds neither
//! examples nor integration targets. A unit test inside `src/` would have been a
//! second thing that check does run and therefore not the missing coverage; this
//! is an integration target, so it is reachable exactly when the thing that went
//! unwatched is (`cargo test --workspace`, no `--lib`).
//!
//! # What it pins
//!
//! `RmsNormParams`'s clause (2a) refuses a statement whose `ms_frac +
//! MEAN_SQUARE_HEADROOM_BITS` outruns what the field can enforce, and it is
//! right to: over Goldilocks a wider "bound" is satisfied by every field element
//! and the mean-square decode becomes vacuous. Solved for the input, that says an
//! RMSNorm at `d_model = 2048` may be handed a buffer of at most
//! **19 fractional bits** — and real Llama-3.2-1B does not respect it on its own
//! (its bf16 token embedding realizes 21).
//!
//! So the three rows below are: the budget is 19 and is derived, not written
//! down; a buffer one bit over it really does take down the SHIPPED forward at
//! the real width; and `scale::coarsen_to_frac` really does bring it back. The
//! middle row is the regression: it fails if anyone makes the guard stop firing,
//! and the third fails if the cure stops working.
//!
//! It deliberately does NOT assert on a *particular* frac for the real
//! checkpoint's buffers — that is a property of a 1.7 GB file this suite does not
//! have — only on the arithmetic and on the forward's behaviour at the boundary.

use zkml_proto::bf16::Bf16;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::rope::RopeConfig;
use zkml_proto::scale::{coarsen_to_frac, realized_frac, Frac};
use zkml_proto::stark::attn::faithful_ext as attnf;
use zkml_proto::stark::norm::RmsNormParams;

/// The real checkpoint's width. `n_col = 11` is the whole point: the budget is a
/// function of `d_model`, so a gate at a toy width would pass while 2048 fails.
const NM: usize = 11;
const NS: usize = 1; // seq 2 — the cheapest shape that still runs the real site
const ND: usize = 2; // d_head 4

/// A residual-stream-shaped buffer at a chosen REALIZED frac: bulk values near
/// 1.0, plus a handful of entries sitting on the `2^-frac` grid with an ODD
/// mantissa, which is what makes the max a real max rather than a coincidence.
///
/// `129 · 2^-frac` is exact in bf16 (8-bit mantissa) and odd, so its reduced
/// exponent is `-frac` and `realized_frac` reports `frac` — the same shape as the
/// entries that decide it on the real checkpoint.
fn buffer_at_realized_frac(n: usize, frac: u32) -> Vec<Bf16> {
    let mut v: Vec<Bf16> = (0..n)
        .map(|i| Bf16::quantize(0.5 + (i % 7) as f64 / 8.0))
        .collect();
    for i in (0..n).step_by(n / 4) {
        v[i] = Bf16::quantize_dyadic(i % 2 == 0, 129, -(frac as i32));
    }
    v
}

fn run_forward(x: &[Bf16]) {
    let (dm, dh) = (1usize << NM, 1usize << ND);
    let q = |i: usize, m: u64| Fp8::quantize(((i as u64 * m % 251) as f64 - 125.0) / 512.0);
    let (wq, wk, wv): (Vec<Fp8>, Vec<Fp8>, Vec<Fp8>) = (
        (0..dm * dh).map(|i| q(i, 7)).collect(),
        (0..dm * dh).map(|i| q(i, 11)).collect(),
        (0..dm * dh).map(|i| q(i, 13)).collect(),
    );
    let wo: Vec<Fp8> = (0..dh * dm).map(|i| q(i, 17)).collect();
    let heads = [attnf::HeadFp8 { wq: &wq, s_wq: 0, wo: &wo, s_wo: 0 }];
    let kv = [attnf::KvFp8 { wk: &wk, s_wk: 0, wv: &wv, s_wv: 0 }];
    let w = attnf::AttnFp8Weights { heads: &heads, kv: &kv };
    let rope = RopeConfig::llama_bf16(NS, ND, 0);
    let _ = attnf::forward(x, &w, &rope, NS, NM, ND, 1, 1);
}

/// Runs `f` and returns its panic MESSAGE, if any. The message matters: a
/// refusal for the wrong reason (a shape slip, an unrelated assert) is not a
/// passing gate, so row 2 below matches on the clause that is supposed to fire.
/// The hook is suppressed so a passing run of this file is quiet.
fn panic_message(f: impl FnOnce()) -> Option<String> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    r.err().map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

/// ROW 1 — the budget is DERIVED from the headroom constant and the field's own
/// ceiling, and it is the exact inverse of the clause that refuses.
#[test]
fn the_rmsnorm_input_budget_is_derived_and_is_19_at_d_model_2048() {
    let budget = RmsNormParams::max_in_frac::<B>(NM);
    assert_eq!(budget, 19, "d_model 2048: (62 - 13 - 11) / 2");

    let at = |in_frac: u32| RmsNormParams {
        n_col: NM, in_frac, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8,
    };
    // AT the budget the bound is one the field can enforce; ONE BIT OVER it is
    // not, and clause (2a) refuses before a row is decoded. Both directions, so
    // the constant cannot be moved silently in either.
    assert!(
        zkml_proto::wide::magnitude_bound_is_effective::<B>(at(budget).s_mag_bits::<B>()),
        "the budget must itself be admissible — otherwise it is not the budget"
    );
    assert!(
        !zkml_proto::wide::magnitude_bound_is_effective::<B>(at(budget + 1).s_mag_bits::<B>()),
        "one bit over the budget must be refused; if this passes the budget is loose"
    );
}

/// ROW 2 — THE REGRESSION. One bit over the budget takes down the shipped
/// forward at the real width, which is precisely what happened to the training
/// bench: layer 0's attention RMSNorm was handed the checkpoint's own embedding
/// at realized frac 21 against a budget of 19.
///
/// The assertion is that it FAILS, not that it succeeds. A tempting "fix" for
/// the outage is to make clause (2a) stop refusing; this row goes red if anyone
/// does, and the repo law is that a bound which cannot fire is the defect class
/// it exists to kill.
#[test]
fn a_buffer_over_the_budget_is_refused_by_the_shipped_attention_forward() {
    let budget = RmsNormParams::max_in_frac::<B>(NM);
    let x = buffer_at_realized_frac(2 * (1 << NM), budget + 1);
    assert_eq!(realized_frac(&x).get(), budget + 1, "fixture must be one bit over");
    let why = panic_message(|| run_forward(&x)).unwrap_or_else(|| {
        panic!(
            "an RMSNorm input one bit over `max_in_frac` was ACCEPTED — clause (2a) \
             has stopped firing, and every mean-square decode at this width is now vacuous"
        )
    });
    assert!(
        why.contains("rsqrt certificate not satisfiable")
            && why.contains(&format!("s_frac={}", 2 * (budget + 1) + NM as u32)),
        "refused, but not by the clause this gate is about: {why}"
    );
}

/// ROW 3 — THE CURE. Restating the same buffer on the budget's grid is all it
/// takes, and it is a rounding: the entries that move are the ones below the
/// grid, and nothing else in the buffer is touched.
#[test]
fn restating_the_buffer_on_the_budget_grid_makes_the_forward_run() {
    let budget = RmsNormParams::max_in_frac::<B>(NM);
    let x = buffer_at_realized_frac(2 * (1 << NM), budget + 1);
    let c = coarsen_to_frac(&x, Frac(budget));

    assert!(realized_frac(&c).get() <= budget, "coarsen_to_frac must meet the frac it is given");
    // A rounding, not a rewrite: only entries genuinely below the grid move, and
    // each by at most half an ulp of it.
    for (a, b) in x.iter().zip(&c) {
        let moved = (a.dequantize() - b.dequantize()).abs();
        assert!(moved <= 2f64.powi(-(budget as i32) - 1) + f64::EPSILON, "moved {moved:e}");
    }
    assert!(x.iter().zip(&c).any(|(a, b)| a != b), "the fixture must actually need coarsening");

    if let Some(why) = panic_message(|| run_forward(&c)) {
        panic!("the buffer is now inside the budget and the forward still refused it: {why}");
    }
}

/// `coarsen_to_frac` is the IDENTITY at or above a buffer's own realized frac —
/// so a harness may call it unconditionally without silently perturbing inputs
/// that were already fine.
#[test]
fn coarsening_at_or_above_the_buffers_own_frac_changes_nothing() {
    let x = buffer_at_realized_frac(1024, 17);
    for f in 17..=24u32 {
        assert_eq!(coarsen_to_frac(&x, Frac(f)), x, "coarsen to {f} moved a frac-17 buffer");
    }
    assert_ne!(coarsen_to_frac(&x, Frac(16)), x, "coarsen to 16 must move a frac-17 buffer");
}
