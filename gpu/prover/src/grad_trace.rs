//! `[GRAD-CAP]` — the dynamic-range instrument for BACKWARD buffers.
//!
//! `TRAIN_PORT_PLAN.md` I5 / risk R2. Before this module, **zero gradient-range
//! instrumentation existed**: [`crate::scale::check_headroom`] had exactly three
//! call sites (`scale.rs`, `resident/model/faithful_inference.rs`,
//! `resident/mlp/sound.rs`) and all three are FORWARD activations;
//! `trace_buffer` / `buffer_budget` / `trace_cast_site` likewise; a grep for
//! `headroom|saturat|flush|spread|CAP` over the three backward modules returned
//! nothing, and there is no `grad_*_frac` anywhere in the tree.
//!
//! That matters more on the backward than on the forward, not less. The training
//! forward runs [`crate::resident::mlp::sound::cast_h_operand`] **unguarded** where
//! inference runs the guarded twin, and with `normed_edge: None`, so its GEMM
//! operand is the WIDE buffer whose frac grows ~1 bit/layer (measured L=8:
//! `rf_frac 21 → 29`). A real-dims training run therefore hits the representation
//! wall as a bare `.expect("wide value not an exact dyadic…")` three frames
//! downstream — blind — rather than as a diagnosed margin.
//!
//! # What it measures, and what that reading is worth
//!
//! Gradients carry NO declared frac in this codebase (that is R2's other half),
//! so there is no "declared vs actual" to compare. What can be measured is the
//! buffer's own cost at one shared scale, which is
//! [`crate::scale::buffer_budget`]: `(shared_frac, shared_mantissa_bits,
//! offgrid)`, where `shared_frac` is the max over elements of each element's
//! mantissa-minimising frac and `shared_mag` is the widest mantissa AT that
//! shared frac. That pair is what has to stay under
//! [`crate::scale::MANTISSA_BITS`].
//!
//! **It is HEURISTIC and REPORTING-ONLY, and inherits every caveat
//! `buffer_budget` documents** — `min_mantissa_frac` aliases on wide mantissas
//! and is blind to an over-budget true frac (review R1/R1b/R8). A `[GRAD-CAP]`
//! line is a diagnosis, never a proof obligation. Nothing here is on the proving
//! or verifying path.
//!
//! # THE FIRST MEASUREMENT, and why REPORT mode does not panic
//!
//! The first thing this instrument said, on the whole-model training fixture at
//! `L=1, s=2, d_model=4`, was:
//!
//! ```text
//! [GRAD-CAP] attn.bwd.grad_x: frac=62 mag=49 cost=111/62
//! ```
//!
//! That is not a defect and it is the point. **A gradient is not a dyadic-bounded
//! object in this pipeline.** Forward activations are: every one of them is
//! declared at a frac, cast on a format grid, and decomposed by a reveal, so
//! `frac + mag ≤ 62` is a real obligation and `check_headroom` is right to
//! panic. Gradients are pure field arithmetic — `drmsnorm_reduce`,
//! `matmul_reduce_bt`, `outer_reduce`, `sgd_reduce` never decompose them — so a
//! "shared frac" for a gradient buffer is a reading of
//! [`crate::scale::min_mantissa_frac`]'s scan over pseudo-random residues, not of
//! a representation the protocol requires. This is also the mechanical reason
//! there is no `grad_*_frac` anywhere in the tree.
//!
//! So the budget is a DIAGNOSTIC here, not an obligation, and REPORT mode says so
//! instead of aborting a valid run. Where it becomes an obligation is exactly
//! where a gradient meets a CAST or a REVEAL — the master↔fp8 tie, the operand
//! edge — and those sites have their own guards. [`Mode::Strict`] exists for the
//! run that wants to stop at the first over-budget gradient anyway.
//!
//! # Two hard rules, both gated
//!
//! 1. **OFF by default.** `ZKML_GRAD_CAP=1` reports; `=strict` also panics on an
//!    over-budget buffer. Off, [`report_dev`] is a single atomic load and returns.
//! 2. **It cannot change the proof.** It reads buffers; it squeezes no challenge,
//!    absorbs nothing, and mutates no witness.
//!    `grad_cap_reads_the_gradients_without_changing_the_proof` asserts an
//!    identical FINAL TRANSCRIPT STATE, identical published `W'` values and
//!    identical reveal bytes across the two arms.
//!
//! # The one interaction, stated
//!
//! [`crate::scale::check_headroom`]'s low-margin warning is a process-global
//! one-shot (`HEADROOM_WARNED`), so a gradient site could consume it before a
//! forward site does. That is why the per-buffer margin below is printed by this
//! module directly and `check_headroom` is reached only from [`Mode::Strict`].

use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::scale::MANTISSA_BITS;
use std::sync::atomic::{AtomicI8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// How loud the instrument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Not measuring at all (the default). A `report*` call is one atomic load.
    Off,
    /// Measure and print. An over-budget buffer gets a loud WARNING, not a panic
    /// — see the module doc on why a gradient's budget is a diagnostic.
    Report,
    /// …and PANIC on an over-budget buffer, through
    /// [`crate::scale::check_headroom`] so the escape-hatch text has one owner.
    Strict,
}

/// -1 = not yet read from env, 0 = off, 1 = report, 2 = strict.
static ENABLED: AtomicI8 = AtomicI8::new(-1);
/// The worst `frac + mag` seen this process, so [`worst_seen`] can be asserted.
static WORST: AtomicU32 = AtomicU32::new(0);

/// The current [`Mode`], read once per process from `ZKML_GRAD_CAP`
/// (`1`/`report` → [`Mode::Report`], `strict`/`2` → [`Mode::Strict`]).
pub fn mode() -> Mode {
    let v = match ENABLED.load(Ordering::Relaxed) {
        -1 => {
            let m = match std::env::var("ZKML_GRAD_CAP").as_deref() {
                Ok("1") | Ok("report") => 1i8,
                Ok("2") | Ok("strict") => 2,
                _ => 0,
            };
            ENABLED.store(m, Ordering::Relaxed);
            m
        }
        v => v,
    };
    match v {
        1 => Mode::Report,
        2 => Mode::Strict,
        _ => Mode::Off,
    }
}

/// Is the `[GRAD-CAP]` report on at all?
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Force the mode (tests; the env is read once per process).
pub fn set_mode(m: Mode) {
    ENABLED.store(match m { Mode::Off => 0, Mode::Report => 1, Mode::Strict => 2 }, Ordering::Relaxed);
}

/// [`set_mode`] shorthand: `true` → [`Mode::Report`].
pub fn set_enabled(on: bool) {
    set_mode(if on { Mode::Report } else { Mode::Off });
}

/// The worst `shared_frac + shared_mag` any reported gradient buffer needed so
/// far, or 0 if nothing was reported. A test's handle on "did the hot fixture
/// actually get hot".
pub fn worst_seen() -> u32 {
    WORST.load(Ordering::Relaxed)
}

/// Every reading taken since the last [`reset`], in order, keyed `site.name`.
///
/// The high-water mark alone is not enough to gate this instrument: it saturates
/// on whichever buffer is coarsest (`attn.bwd.grad_attn`, which reads at the
/// scan cap), so a change in a DIFFERENT buffer's dynamic range would not move
/// it. A gate that wants to show the reading tracks the scale has to name the
/// buffer.
fn readings_registry() -> &'static Mutex<Vec<(String, GradCap)>> {
    static R: OnceLock<Mutex<Vec<(String, GradCap)>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Vec::new()))
}

/// Every `(site.name, reading)` recorded since the last [`reset`].
pub fn readings() -> Vec<(String, GradCap)> {
    readings_registry().lock().unwrap().clone()
}

/// The reading for one `site.name`, if it was taken.
pub fn reading_of(key: &str) -> Option<GradCap> {
    readings_registry().lock().unwrap().iter().find(|(k, _)| k == key).map(|(_, c)| *c)
}

/// Reset the high-water mark and the reading log (tests).
pub fn reset() {
    WORST.store(0, Ordering::Relaxed);
    readings_registry().lock().unwrap().clear();
}

/// One buffer's reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GradCap {
    pub n: usize,
    pub nonzero: usize,
    /// [`crate::scale::buffer_budget`]'s shared frac.
    pub frac: u32,
    /// …and the widest mantissa AT that frac.
    pub mag: u32,
    /// Elements with no representation under the scan (see `buffer_budget`).
    pub offgrid: usize,
}

impl GradCap {
    /// What the buffer costs at one shared scale.
    pub fn cost_bits(&self) -> u32 {
        self.frac + self.mag
    }
    /// Bits left of the 62-bit budget; negative when over.
    pub fn margin(&self) -> i64 {
        MANTISSA_BITS as i64 - self.cost_bits() as i64
    }
}

/// Measure a HOST gradient buffer. Cheap enough to be honest about: it is
/// `O(n · 62)` field multiplications, which is why it is opt-in.
pub fn measure(vals: &[B]) -> GradCap {
    use ark_ff::Zero as _;
    let (frac, mag, offgrid) = crate::scale::buffer_budget(vals, MANTISSA_BITS);
    GradCap {
        n: vals.len(),
        nonzero: vals.iter().filter(|v| !v.is_zero()).count(),
        frac,
        mag,
        offgrid,
    }
}

/// Print + record + budget-check ONE already-measured reading, with no flag
/// check of its own.
///
/// Split out from [`report`] so a test can exercise the OVER-BUDGET panic path
/// without flipping the process-global flag — which, under the parallel test
/// runner, would switch the instrument on inside whatever backward prover
/// happened to be running in another thread.
pub fn emit(site: &str, name: &str, c: GradCap) {
    emit_with(site, name, c, mode() == Mode::Strict)
}

/// [`emit`] with STRICT semantics regardless of the process mode — the panic
/// path, exercisable by a test without touching the process-global flag.
pub fn emit_strict(site: &str, name: &str, c: GradCap) {
    emit_with(site, name, c, true)
}

fn emit_with(site: &str, name: &str, c: GradCap, strict: bool) {
    WORST.fetch_max(c.cost_bits(), Ordering::Relaxed);
    readings_registry().lock().unwrap().push((format!("{site}.{name}"), c));
    eprintln!(
        "[GRAD-CAP] {site}.{name}: n={} nonzero={} frac={} mag={} cost={}/{} margin={} \
         offgrid={}",
        c.n,
        c.nonzero,
        c.frac,
        c.mag,
        c.cost_bits(),
        MANTISSA_BITS,
        c.margin(),
        c.offgrid,
    );
    if c.offgrid > 0 {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: WARNING — {} element(s) have NO representation under a \
             {MANTISSA_BITS}-bit scan. The reading above is a lower bound and the buffer's real \
             cost is unknown (scale::min_mantissa_frac is blind above the budget, review R8).",
            c.offgrid
        );
    }
    if c.margin() < 0 {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: OVER the {MANTISSA_BITS}-bit budget by {} bits at the \
shared frac. For a GRADIENT this is a DIAGNOSTIC, not a violation — gradients are pure field \
arithmetic here and no reduction decomposes them (see the module doc). It becomes a violation \
exactly where this buffer meets a CAST or a REVEAL. ZKML_GRAD_CAP=strict stops here.",
            -c.margin()
        );
        if strict {
            // The over-budget PANIC is delegated, so `DYADIC_REWORK.md §2.2` has
            // one owner for the escape-hatch text.
            crate::scale::check_headroom(&format!("[GRAD-CAP] {site}.{name}"), c.cost_bits());
        }
    }
}

/// Report one HOST gradient buffer under `ZKML_GRAD_CAP`.
///
/// `site` is the unit ("attn.bwd", "head.bwd"), `name` the buffer
/// ("grad_scores", "grad_wq"). An OVER-BUDGET buffer panics through
/// [`crate::scale::check_headroom`], which owns the escape-hatch text — that is
/// the "diagnosed panic instead of a bare `.expect` three frames down" this
/// instrument exists to produce.
pub fn report(site: &str, name: &str, vals: &[B]) {
    if !enabled() || vals.is_empty() {
        return;
    }
    emit(site, name, measure(vals));
}

/// Report one DEVICE-resident gradient buffer.
///
/// LAZY-SAFE, and that is not cosmetic: under `ZKML_LAZY_MIRROR` a buffer's host
/// mirror may be `absent`, and the inference bench's own budget block used to
/// call `host_view` on exactly such buffers — so every box run panicked AFTER
/// printing `VERIFIED=true` and exited 101. An absent buffer prints that it is
/// absent; it does not abort, and it does not silently read `&[]` as "all zero,
/// margin 62" (which is the failure mode that makes an optimistic budget look
/// like a measured one).
pub fn report_dev(p: &mut GpuPipeline, site: &str, name: &str, d: &DeviceResident<B>) {
    if !enabled() || d.len() == 0 {
        return;
    }
    if d.is_absent() {
        eprintln!(
            "[GRAD-CAP] {site}.{name}: ABSENT (lazy mirror) — no reading. Re-run without \
             ZKML_LAZY_MIRROR to measure this buffer; a margin over the PRESENT buffers only \
             is optimistic, and it is optimistic on whichever one happens to be binding."
        );
        return;
    }
    let h = p.materialize(d);
    report(site, name, &h);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wide::fixed_point_to_field;

    /// The instrument reads what it claims to read: a buffer of `m·2^-f` costs
    /// `f + bits(m)`, and the margin is what is left of 62.
    #[test]
    fn the_reading_is_the_shared_frac_plus_the_widest_mantissa() {
        // 3·2^-8 and 5·2^-8: shared frac 8, widest mantissa 3 bits.
        let vals: Vec<B> = vec![
            fixed_point_to_field::<B>(false, 3, 8),
            fixed_point_to_field::<B>(false, 5, 8),
        ];
        let c = measure(&vals);
        assert_eq!((c.frac, c.mag), (8, 3), "3 and 5 at 2^-8: frac 8, mantissa 3 bits");
        assert_eq!(c.cost_bits(), 11);
        assert_eq!(c.margin(), MANTISSA_BITS as i64 - 11);
        assert_eq!(c.nonzero, 2);
        assert_eq!(c.offgrid, 0);
    }

    /// THE POINT of `buffer_budget` over a naive per-element max, restated as a
    /// gradient property: mixing a coarse-large value with a fine-small one costs
    /// the SUM, because the coarse element has to be lifted to the shared frac.
    #[test]
    fn a_mixed_scale_gradient_costs_the_shared_frac_not_the_per_element_minimum() {
        let coarse = fixed_point_to_field::<B>(false, 1 << 20, 0); // 2^20, frac 0
        let fine = fixed_point_to_field::<B>(false, 1, 30); // 2^-30, frac 30
        let c = measure(&[coarse, fine]);
        assert_eq!(c.frac, 30, "the shared frac is the finest element's");
        assert!(
            c.mag >= 51,
            "the coarse element lifted to frac 30 needs ~51 bits, not 21 (got {})",
            c.mag
        );
        assert!(c.cost_bits() > 62 - 4, "and that is a genuinely tight buffer");
    }

    /// An all-zero gradient is not a margin of 62 dressed up as a measurement —
    /// it reports zero nonzeros so a reader can see there was nothing to measure.
    #[test]
    fn an_all_zero_gradient_says_so() {
        let c = measure(&vec![B::from(0u64); 16]);
        assert_eq!(c.nonzero, 0);
        assert_eq!(c.n, 16);
    }

    /// THE POINT OF THE INSTRUMENT: an OVER-BUDGET gradient stops the run with a
    /// diagnosis naming the escape hatch, instead of surfacing three frames later
    /// as `.expect("wide value not an exact dyadic at the declared frac_bits")`
    /// inside a cast reveal — which is how a real-dims training run fails today.
    ///
    /// Exercised through [`emit`] rather than [`report`] ON PURPOSE: `report`
    /// consults the PROCESS-GLOBAL flag, and flipping that under the parallel
    /// test runner switches the instrument on inside whatever backward prover
    /// another thread is running. The flag's own behaviour is gated in
    /// `tests/grad_cap.rs`, which owns its process.
    #[test]
    #[should_panic(expected = "mantissa needs 63 bits against a 62-bit budget")]
    fn an_over_budget_gradient_panics_under_strict() {
        emit_strict(
            "test",
            "hot_gradient",
            GradCap { n: 1, nonzero: 1, frac: 0, mag: MANTISSA_BITS + 1, offgrid: 0 },
        );
    }

    /// …and in the DEFAULT (report) mode the same reading does NOT abort. That
    /// is the correction the first measurement forced: `attn.bwd.grad_x` reads
    /// 111 bits at the toy fixture, because a gradient is not a dyadic-bounded
    /// object in this pipeline, and an opt-in diagnostic that kills a valid run
    /// is worse than no diagnostic.
    #[test]
    fn an_over_budget_gradient_only_warns_in_report_mode() {
        emit(
            "test",
            "hot_gradient",
            GradCap { n: 1, nonzero: 1, frac: 62, mag: 49, offgrid: 0 },
        );
        assert!(worst_seen() >= 111, "the reading is still recorded, just not fatal");
    }

    /// …and a buffer with margin does NOT panic, so the gate above is about the
    /// budget and not about `emit` being unconditionally fatal.
    #[test]
    fn a_gradient_with_margin_does_not_panic() {
        emit("test", "cool_gradient", measure(&[fixed_point_to_field::<B>(false, 7, 3)]));
        assert!(worst_seen() >= 6, "3 + 3 bits recorded");
    }
}
