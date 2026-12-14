//! `[CAST-CENSUS]` — the **backward-pass saturation instrument**.
//!
//! `TRAIN_PORT_PLAN.md` R2 records that *no* instrument exists for the backward
//! pass: `grep` of `headroom|saturat|flush|spread|live-exp|CAP` over the three
//! backward modules returns nothing. `FUSED_CAST_COSTING.md` §3.4 / §9 item 2
//! makes that gap decisive — the committed cast costs **7 columns per element
//! without a saturation branch and 12 with it**, and backward casts are ~2/3 of
//! the per-token cast elements. Forward is MEASURED `saturated = 0`
//! (`full_zkp_training@a9ec4f3c:cpu/STATUS.md:1290`); backward was unmeasured.
//!
//! This module is the instrument. It hooks the four cast entry points in
//! [`crate::cast`] — [`crate::cast::cast_values`],
//! [`crate::cast::cast_values_scaled_checked`],
//! [`crate::cast::cast_values_blocked_checked`],
//! [`crate::cast::rescale_values`] — so a census covers **every** cast site in
//! the tree, forward and backward, keyed by `#[track_caller]` source location.
//! No backward module needs editing and no call site can be forgotten.
//!
//! # It cannot change a proof
//!
//! `OFF` is one relaxed atomic load and an early return. On, it reads the input
//! buffer and the output targets; it squeezes no challenge, absorbs nothing into
//! a transcript and mutates no witness. `the_census_does_not_change_the_cast`
//! asserts the returned `Vec<T>` is identical with the census on and off.
//!
//! # WHAT IT COUNTS, AND THE TWO WAYS THIS EXACT COUNTER HAS BEEN WRONG BEFORE
//!
//! Both failures are recorded in this repo and both are gated here by
//! construction.
//!
//! 1. **Counting "landed on the top grid point" instead of "was clamped."**
//!    The first version of [`crate::scale::OperandEdgeStats::saturated`]
//!    did exactly that and reported a spurious 1.56 % on a fixture whose true
//!    clamp rate was 0 — the operand-edge rule is *maximal*, so the buffer's
//!    largest element lands in `(240, 480]` **by design** and rounds to `480`
//!    whenever it is above `464`. That is ordinary rounding.
//!    [`SatCensus::clamped`] and [`SatCensus::top_grid`] are therefore SEPARATE
//!    counters, and `top_grid >= clamped` always. Gated by
//!    `the_top_grid_point_is_not_a_clamp` (a value landing *exactly* on
//!    `max_dyadic`: `top_grid = 1`, `clamped = 0`) and
//!    `rounding_up_onto_the_top_grid_point_is_not_a_clamp`.
//!
//! 2. **A counter structurally incapable of firing.**
//!    `operand_edge_saturation` was the exit condition of the thing it counted,
//!    negated: `scale::block_operand_fracs` returns the minimal `f` with
//!    `max_mag <= sat·2^f`, so no element could ever exceed the limit and
//!    replacing `st.saturated += 1` with `panic!` left all 934 tests green.
//!    Four `assert_eq!(.., saturated, 0)` sites were tautologies.
//!    Here the limit is computed from the FORMAT alone (`T::max_dyadic()`) and
//!    never from the buffer, and `the_census_counter_can_actually_fire` /
//!    `the_rescale_census_counter_can_actually_fire` drive both arms in the TRUE
//!    direction and assert a nonzero count.
//!
//! # The clamp test is an INTEGER test
//!
//! `DYADIC_REWORK.md` §2.4. Everything below is `u128`; there is no float
//! comparison anywhere, so there is no ulp on the boundary to argue about.
//!
//! * **frac form** (`cast_values` and friends): element `i` is the exact dyadic
//!   `± mag_i · 2^-wide_frac` and is quantized on the grid `2^-target_frac`.
//!   `T`'s largest finite magnitude at that grid is the integer
//!   `limit = max_mant · 2^(max_k + target_frac)`. **Clamped iff
//!   `mag_i > limit`** — strictly, because `mag_i == limit` IS the top grid
//!   point, exactly representable.
//! * **rescale form** (`rescale_values`): element `i` is `± m_i · 2^k_i` and is
//!   quantized at exponent `k_i + scale_log2`. **Clamped iff
//!   `m_i · 2^(k_i + scale) > max_mant · 2^max_k`**, compared by shifting the
//!   smaller side up.

use std::collections::BTreeMap;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ark_ff::PrimeField;
use crate::dyadic::Dyadic;

/// One cast site's reading, accumulated over every call at that source location.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SatCensus {
    /// How many times this site was reached.
    pub calls: usize,
    /// Elements cast at this site, summed over calls.
    pub n: usize,
    /// …of which the WIDE input was nonzero.
    pub nonzero: usize,
    /// **Elements CLAMPED**: the input magnitude strictly exceeds the format's
    /// largest finite magnitude on the target grid, so the quantizer pinned it
    /// and the excess is gone. This is the number that decides F-lite vs F-sat.
    pub clamped: usize,
    /// Elements whose TARGET is `±max_dyadic`. A superset of `clamped`: an
    /// element can round up onto the top grid point without being clamped, and
    /// an element can sit exactly on it. **Not** a saturation count — see the
    /// module doc, failure mode 1.
    pub top_grid: usize,
    /// Nonzero wide elements whose target is ZERO (underflow) — the other tail,
    /// reported because it is free here and it is the one that actually bit
    /// (13.09 % at the operand edge before the centering rule).
    pub flushed: usize,
    /// The widest input magnitude seen, as a base-2 log floor (`-1` = all zero).
    pub top_log2: i32,
    /// The target frac (frac form) or scale (rescale form) of the LAST call.
    pub last_scale: i32,
}

impl SatCensus {
    pub fn clamp_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.clamped as f64 / self.nonzero as f64 }
    }
    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.flushed as f64 / self.nonzero as f64 }
    }
    fn merge(&mut self, o: &SatCensus) {
        self.calls += o.calls;
        self.n += o.n;
        self.nonzero += o.nonzero;
        self.clamped += o.clamped;
        self.top_grid += o.top_grid;
        self.flushed += o.flushed;
        self.top_log2 = self.top_log2.max(o.top_log2);
        self.last_scale = o.last_scale;
    }
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static INITED: AtomicBool = AtomicBool::new(false);

fn registry() -> &'static Mutex<BTreeMap<String, SatCensus>> {
    static R: OnceLock<Mutex<BTreeMap<String, SatCensus>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Is the census on? One relaxed atomic load on the hot path.
#[inline]
pub fn enabled() -> bool {
    if !INITED.load(Ordering::Relaxed) {
        let on = matches!(std::env::var("ZKML_CAST_CENSUS").as_deref(), Ok("1") | Ok("on"));
        ENABLED.store(on, Ordering::Relaxed);
        INITED.store(true, Ordering::Relaxed);
    }
    ENABLED.load(Ordering::Relaxed)
}

/// Force the census on/off (tests; the env is read once per process).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    INITED.store(true, Ordering::Relaxed);
}

/// Drop every reading.
pub fn reset() {
    registry().lock().unwrap().clear();
}

/// Every `(site, reading)` recorded since the last [`reset`], sorted by site.
pub fn readings() -> Vec<(String, SatCensus)> {
    registry().lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect()
}

/// The reading for one site key, if it was taken.
pub fn reading_of(key: &str) -> Option<SatCensus> {
    registry().lock().unwrap().get(key).copied()
}

/// Totals over every site.
pub fn total() -> SatCensus {
    let mut t = SatCensus { top_log2: -1, ..Default::default() };
    for (_, c) in registry().lock().unwrap().iter() {
        t.merge(c);
    }
    t
}

fn record(key: String, c: SatCensus) {
    let mut g = registry().lock().unwrap();
    g.entry(key).or_insert(SatCensus { top_log2: -1, ..Default::default() }).merge(&c);
}

fn site_key(fmt: &str, kind: &str, loc: &Location<'static>) -> String {
    format!("{}:{} {kind}<{fmt}>", loc.file(), loc.line())
}

fn fmt_name<T: Dyadic>() -> &'static str {
    let (m, k) = T::max_dyadic();
    match (m, k) {
        (15, 5) => "Fp8",
        (255, 120) => "Bf16",
        _ => "T",
    }
}

/// The integer limit: `T`'s largest finite magnitude expressed on the grid
/// `2^-target_frac`, i.e. `max_mant · 2^(max_k + target_frac)`.
///
/// `None` when the shift is out of range, which is exactly `rounding_ok`'s own
/// `0 <= sat_shift < 64` guard widened to `u128` — an unrepresentable limit
/// means saturation is unreachable and nothing can be counted.
pub fn clamp_limit<T: Dyadic>(target_frac: u32) -> Option<u128> {
    let (m, k) = T::max_dyadic();
    let sh = k as i64 + target_frac as i64;
    (0..=126).contains(&sh).then(|| (m as u128) << (sh as u32))
}

/// Is `± mag · 2^-wide_frac` clamped by `T` on the grid `2^-target_frac`?
/// Pure, integer, and the single definition both hooks use.
#[inline]
pub fn is_clamped_frac<T: Dyadic>(mag: u64, target_frac: u32) -> bool {
    match clamp_limit::<T>(target_frac) {
        Some(limit) => mag as u128 > limit,
        None => false,
    }
}

/// Is `± m · 2^(k + scale)` clamped by `T`? Compared by shifting the smaller
/// side up, so no precision is lost and no float is involved.
#[inline]
pub fn is_clamped_rescale<T: Dyadic>(m: u64, k: i32, scale: i32) -> bool {
    if m == 0 {
        return false;
    }
    let (mm, mk) = T::max_dyadic();
    let e = (k as i64 + scale as i64) - mk as i64;
    if e >= 0 {
        // m·2^e > mm ?
        if e >= 96 {
            return true; // m >= 1, so m·2^e >= 2^96 > any format max here
        }
        (m as u128) << (e as u32) > mm as u128
    } else {
        let s = (-e) as u64;
        if s >= 96 {
            return false;
        }
        (m as u128) > (mm as u128) << (s as u32)
    }
}

/// Does `t` sit on `T`'s top grid point (either sign)?
#[inline]
fn is_top_grid<T: Dyadic>(t: T) -> bool {
    let (_, m, k) = t.dyadic();
    let (mm, mk) = T::max_dyadic();
    (m, k) == (mm, mk)
}

#[inline]
fn is_zero_target<T: Dyadic>(t: T) -> bool {
    t.dyadic().1 == 0
}

/// Hook for the **frac-form** casts. `wide_frac` is the exponent the field
/// elements decode at; `target_frac` is the grid the targets are quantized on
/// (they differ under the per-tensor operand scale).
#[track_caller]
pub fn observe_frac<F: PrimeField, T: Dyadic>(
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    target_frac: u32,
    out: &[T],
) {
    if !enabled() || wide.is_empty() {
        return;
    }
    observe_frac_at(Location::caller(), kind, wide, wide_frac, target_frac, out)
}

/// [`observe_frac`] with an explicit call site, so the four `cast.rs` hooks can
/// forward THEIR caller rather than themselves.
pub fn observe_frac_at<F: PrimeField, T: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    target_frac: u32,
    out: &[T],
) {
    if !enabled() || wide.is_empty() {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: wide.len(),
        top_log2: -1,
        last_scale: target_frac as i32,
        ..Default::default()
    };
    for (i, v) in wide.iter().enumerate() {
        // Cap 64 is deliberately vacuous over Goldilocks: this is a MEASUREMENT
        // of a buffer the caller already budget-checked, not a check of its own.
        let Some((_, mag)) = crate::wide::decompose_exact_dyadic::<F>(*v, wide_frac, 64)
        else {
            continue;
        };
        if mag == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(63 - mag.leading_zeros() as i32);
        if is_clamped_frac::<T>(mag, target_frac) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<T>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<T>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<T>(), kind, loc), c);
}

/// [`observe_frac_at`] for the PER-BLOCK cast: element `i`'s grid is
/// `fracs[i / block]`.
pub fn observe_frac_blocked_at<F: PrimeField, T: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    wide: &[F],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    out: &[T],
) {
    if !enabled() || wide.is_empty() || fracs.is_empty() || block == 0 {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: wide.len(),
        top_log2: -1,
        last_scale: fracs[0] as i32,
        ..Default::default()
    };
    for (i, v) in wide.iter().enumerate() {
        let Some((_, mag)) = crate::wide::decompose_exact_dyadic::<F>(*v, wide_frac, 64)
        else {
            continue;
        };
        if mag == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(63 - mag.leading_zeros() as i32);
        let f = fracs[(i / block).min(fracs.len() - 1)];
        if is_clamped_frac::<T>(mag, f) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<T>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<T>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<T>(), kind, loc), c);
}

/// Hook for the **rescale-form** cast (`Tin` dyadic in, `Tout` out, per-element
/// exponent shifted by `scale_log2`).
pub fn observe_rescale_at<Tin: Dyadic, Tout: Dyadic>(
    loc: &Location<'static>,
    kind: &str,
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
) {
    if !enabled() || inp.is_empty() {
        return;
    }
    let mut c = SatCensus {
        calls: 1,
        n: inp.len(),
        top_log2: -1,
        last_scale: scale_log2,
        ..Default::default()
    };
    for (i, v) in inp.iter().enumerate() {
        let (_, m, k) = v.dyadic();
        if m == 0 {
            continue;
        }
        c.nonzero += 1;
        c.top_log2 = c.top_log2.max(31 - m.leading_zeros() as i32 + k);
        if is_clamped_rescale::<Tout>(m as u64, k, scale_log2) {
            c.clamped += 1;
        }
        if let Some(t) = out.get(i) {
            if is_top_grid::<Tout>(*t) {
                c.top_grid += 1;
            }
            if is_zero_target::<Tout>(*t) {
                c.flushed += 1;
            }
        }
    }
    record(site_key(fmt_name::<Tout>(), kind, loc), c);
}

/// Print the whole census, one line per site plus a total.
pub fn dump(tag: &str) {
    let rows = readings();
    eprintln!("[CAST-CENSUS] ==== {tag}: {} site(s) ====", rows.len());
    for (k, c) in &rows {
        eprintln!(
            "[CAST-CENSUS] {k}\n              calls={} n={} nonzero={} CLAMPED={} ({:.4}%) \
             top_grid={} flushed={} ({:.2}%) top=2^{} scale={}",
            c.calls,
            c.n,
            c.nonzero,
            c.clamped,
            100.0 * c.clamp_rate(),
            c.top_grid,
            c.flushed,
            100.0 * c.flush_rate(),
            c.top_log2,
            c.last_scale,
        );
    }
    let t = total();
    eprintln!(
        "[CAST-CENSUS] TOTAL n={} nonzero={} CLAMPED={} ({:.6}%) top_grid={} flushed={} ({:.2}%)",
        t.n,
        t.nonzero,
        t.clamped,
        100.0 * t.clamp_rate(),
        t.top_grid,
        t.flushed,
        100.0 * t.flush_rate(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::Fp8;
    use crate::wide::fixed_point_to_field;

    type B = crate::goldilocks::Goldilocks;

    /// A serialised census: the registry and the enable flag are process-global,
    /// and the test runner is parallel.
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        static L: OnceLock<Mutex<()>> = OnceLock::new();
        L.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
    }

    /// **THIS MODULE'S OWN READINGS.** The census is process-global and libtest
    /// is parallel: `total()` also sums whatever a sibling test on another
    /// thread happened to cast while `ENABLED` was on, and `the_top_grid_point_
    /// is_not_a_clamp` read `nonzero == 2` for exactly that reason once the
    /// 2026-09-10 module re-layout re-ordered its neighbours. Every observation
    /// taken here uses kind `"test"` from THIS file, which no production site
    /// does, so filtering the site key is what makes the assertion about the
    /// value this test cast and nothing else.
    fn mine() -> SatCensus {
        let mut t = SatCensus { top_log2: -1, ..Default::default() };
        for (k, c) in readings() {
            if k.starts_with(file!()) && k.contains(" test<") {
                t.merge(&c);
            }
        }
        t
    }

    /// **FAILURE MODE 1, GATED.** A value landing EXACTLY on the top grid point
    /// is not a clamp. `mag == limit` is the integer `15·2^(5+f)` — the largest
    /// finite fp8 magnitude, exactly representable — so it must count as
    /// `top_grid = 1, clamped = 0`. The first version of the operand-edge
    /// counter got precisely this wrong and read 141 where the truth was 0.
    #[test]
    fn the_top_grid_point_is_not_a_clamp() {
        let _g = lock();
        set_enabled(true);
        reset();
        let f = 10u32;
        let limit = clamp_limit::<Fp8>(f).unwrap();
        assert_eq!(limit, 15u128 << 15, "15·2^(5+10)");
        let v = fixed_point_to_field::<B>(false, limit as u64, f);
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(false, limit as u64, -(f as i32))];
        assert!(is_top_grid::<Fp8>(out[0]), "the quantizer really did land on ±max");
        observe_frac_at(Location::caller(), "test", &[v], f, f, &out);
        let c = mine();
        assert_eq!(c.nonzero, 1);
        assert_eq!(c.top_grid, 1, "it IS the top grid point");
        assert_eq!(c.clamped, 0, "and it is NOT a clamp — this is the distinction");
        set_enabled(false);
    }

    /// …and neither is ROUNDING UP onto it. `limit - 1` (just under 480 on the
    /// grid) rounds to `480`; the operand-edge rule is maximal so this happens
    /// by design on the buffer's largest element. `top_grid` fires, `clamped`
    /// does not.
    #[test]
    fn rounding_up_onto_the_top_grid_point_is_not_a_clamp() {
        let _g = lock();
        set_enabled(true);
        reset();
        let f = 10u32;
        let limit = clamp_limit::<Fp8>(f).unwrap() as u64;
        // One integer step below the top: still under the limit, and the nearest
        // fp8 grid point is the top one (the gap below 480 is 32·2^f wide).
        let mag = limit - 1;
        let v = fixed_point_to_field::<B>(false, mag, f);
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(false, mag, -(f as i32))];
        assert!(is_top_grid::<Fp8>(out[0]), "it rounds UP to ±max");
        observe_frac_at(Location::caller(), "test", &[v], f, f, &out);
        let c = mine();
        assert_eq!((c.top_grid, c.clamped), (1, 0));
        set_enabled(false);
    }

    /// **FAILURE MODE 2, GATED.** The counter CAN fire: one integer step ABOVE
    /// the limit is a clamp, and the census says so. `operand_edge_saturation`
    /// was structurally incapable of this (its limit was derived from the buffer
    /// it was measuring), which made four `assert_eq!(saturated, 0)` sites
    /// tautologies.
    #[test]
    fn the_census_counter_can_actually_fire() {
        let _g = lock();
        set_enabled(true);
        reset();
        let f = 10u32;
        let limit = clamp_limit::<Fp8>(f).unwrap() as u64;
        let mag = limit + 1;
        let v = fixed_point_to_field::<B>(false, mag, f);
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(false, mag, -(f as i32))];
        observe_frac_at(Location::caller(), "test", &[v], f, f, &out);
        let c = mine();
        assert_eq!(c.clamped, 1, "ONE integer above the limit IS a clamp");
        assert_eq!(c.top_grid, 1, "and the quantizer pinned it at ±max");
        set_enabled(false);
    }

    /// The clamp is measured against the TARGET grid, not the wide grid: the
    /// same integers at a coarser target frac saturate. This is what makes the
    /// instrument sensitive to a scale defect rather than to the data alone.
    #[test]
    fn the_clamp_is_measured_against_the_target_grid() {
        let _g = lock();
        set_enabled(true);
        reset();
        let wide_frac = 20u32;
        let mag = clamp_limit::<Fp8>(wide_frac).unwrap() as u64; // exactly max at f=20
        let v = fixed_point_to_field::<B>(false, mag, wide_frac);
        // Declared one bit COARSER: the same integer now denotes 2x the value.
        let target = wide_frac - 1;
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(false, mag, -(target as i32))];
        observe_frac_at(Location::caller(), "test", &[v], wide_frac, target, &out);
        assert_eq!(mine().clamped, 1, "coarser target grid ⇒ the same integer clamps");
        set_enabled(false);
    }

    /// Negative magnitudes clamp too — the counter reads the magnitude, not the
    /// signed field element, so `−(limit+1)` must fire exactly as `+(limit+1)`.
    #[test]
    fn a_negative_clamp_is_still_a_clamp() {
        let _g = lock();
        set_enabled(true);
        reset();
        let f = 10u32;
        let mag = clamp_limit::<Fp8>(f).unwrap() as u64 + 1;
        let v = fixed_point_to_field::<B>(true, mag, f);
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(true, mag, -(f as i32))];
        observe_frac_at(Location::caller(), "test", &[v], f, f, &out);
        assert_eq!(mine().clamped, 1);
        set_enabled(false);
    }

    /// The RESCALE arm, both directions. `rescale_values` picks
    /// `scale = floor(log2(256/max))`, which is saturation-free by construction
    /// (fp8's max is 480 > 256), so the honest arm must read 0 — and a
    /// deliberately over-large scale must read nonzero, or the counter is the
    /// negated exit condition again.
    #[test]
    fn the_rescale_census_counter_can_actually_fire() {
        let _g = lock();
        set_enabled(true);

        // Honest: max magnitude 1.0, target 256 ⇒ scale = 8 ⇒ max scaled = 256 < 480.
        reset();
        let inp: Vec<Fp8> = (0..64).map(|i| Fp8::quantize(1.0 - i as f64 / 64.0)).collect();
        let scale = 8i32;
        let out: Vec<Fp8> = inp
            .iter()
            .map(|v| {
                let (s, m, k) = v.dyadic();
                Fp8::quantize_dyadic(s, m as u64, k + scale)
            })
            .collect();
        observe_rescale_at(Location::caller(), "test", &inp, scale, &out);
        let honest = mine();
        assert!(honest.nonzero >= 60, "the fixture has data");
        assert_eq!(honest.clamped, 0, "the honest rescale scale cannot saturate");

        // Over-scaled by 2 binades: 1.0 -> 1024 > 480.
        reset();
        let scale = 10i32;
        let out: Vec<Fp8> = inp
            .iter()
            .map(|v| {
                let (s, m, k) = v.dyadic();
                Fp8::quantize_dyadic(s, m as u64, k + scale)
            })
            .collect();
        observe_rescale_at(Location::caller(), "test", &inp, scale, &out);
        let hot = mine();
        assert!(hot.clamped > 0, "an over-scaled rescale MUST be counted (got 0)");
        set_enabled(false);
    }

    /// The rescale clamp boundary is exact and integer: `480` itself is not a
    /// clamp, `480 + one ulp of the input grid` is.
    #[test]
    fn the_rescale_clamp_boundary_is_exact() {
        let _g = lock();
        // 15·2^5 = 480 exactly.
        assert!(!is_clamped_rescale::<Fp8>(15, 5, 0), "480 is representable, not clamped");
        assert!(is_clamped_rescale::<Fp8>(16, 5, 0), "512 > 480 is clamped");
        assert!(!is_clamped_rescale::<Fp8>(15 << 10, 5 - 10, 0), "480 written finer");
        assert!(is_clamped_rescale::<Fp8>((15 << 10) + 1, 5 - 10, 0), "one fine ulp over");
        assert!(!is_clamped_rescale::<Fp8>(0, 99, 99), "zero never clamps");
    }

    /// OFF is inert: no reading is recorded and the flag is one atomic load.
    #[test]
    fn off_records_nothing() {
        let _g = lock();
        set_enabled(false);
        reset();
        let f = 10u32;
        let mag = clamp_limit::<Fp8>(f).unwrap() as u64 + 1;
        let v = fixed_point_to_field::<B>(false, mag, f);
        let out: Vec<Fp8> = vec![Fp8::quantize_dyadic(false, mag, -(f as i32))];
        observe_frac_at(Location::caller(), "test", &[v], f, f, &out);
        assert!(readings().is_empty(), "OFF must record nothing");
    }

    /// The instrument cannot change the cast: the same buffer through
    /// `cast_values` with the census on and off is byte-identical.
    #[test]
    fn the_census_does_not_change_the_cast() {
        let _g = lock();
        let f = 12u32;
        let vals: Vec<B> = (0..256)
            .map(|i| fixed_point_to_field::<B>(i % 3 == 0, (i as u64) * 7919, f))
            .collect();
        set_enabled(false);
        let a: Vec<Fp8> = crate::cast::cast_values(&vals, f);
        set_enabled(true);
        reset();
        let b: Vec<Fp8> = crate::cast::cast_values(&vals, f);
        set_enabled(false);
        assert_eq!(a, b, "the census changed the cast output");
        assert!(!readings().is_empty(), "…and it did actually run");
    }
}
