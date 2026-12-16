//! Coarse per-stage wall-clock profiling for prove/verify breakdowns.
//!
//! Off by default; enabled by `ZKML_PROFILE=1` (or `set_enabled(true)`).
//! Stages accumulate into a global registry keyed by a static name, so
//! instrumentation must stay at SEQUENTIAL composition points (the
//! block/model call sites) — timing inside rayon-parallel regions would
//! double-count wall time.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// -1 = not yet read from env, 0 = off, 1 = on.
static ENABLED: AtomicI8 = AtomicI8::new(-1);

fn registry() -> &'static Mutex<HashMap<&'static str, (Duration, u64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (Duration, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Histogram registry keyed by (static label, integer bucket). Accumulates a
/// call count and a summed "work" weight (e.g. Σ 2^n_vars) per bucket, so a
/// cast-cost breakdown can report count×size without touching wall-clock. Same
/// enable flag as the timing registry.
#[allow(clippy::type_complexity)]
fn hist_registry() -> &'static Mutex<HashMap<(&'static str, u64), (u64, u128)>> {
    static REG: OnceLock<Mutex<HashMap<(&'static str, u64), (u64, u128)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Record one event into the histogram bucket `(label, bucket)` with an added
/// `work` weight. No-op unless profiling is enabled.
pub fn hist(label: &'static str, bucket: u64, work: u128) {
    if !enabled() {
        return;
    }
    let mut reg = hist_registry().lock().unwrap();
    let entry = reg.entry((label, bucket)).or_insert((0, 0));
    entry.0 += 1;
    entry.1 += work;
}

/// The raw histogram as `(label, bucket, calls, work)`, sorted by label then
/// bucket — so a caller (the M0-A cost-model bench) can snapshot the element
/// counts of one phase before the next phase overwrites them.
pub fn hist_snapshot() -> Vec<(&'static str, u64, u64, u128)> {
    let reg = hist_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|((l, b), (n, w))| (*l, *b, *n, *w)).collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
    rows
}

/// Print the histogram, grouped by label, buckets ascending. `work` is the
/// summed weight (interpret per-label: for casts it is Σ 2^n_vars elements).
pub fn print_hist(title: &str) {
    let reg = hist_registry().lock().unwrap();
    if reg.is_empty() {
        return;
    }
    let mut rows: Vec<_> = reg.iter().map(|((l, b), (n, w))| (*l, *b, *n, *w)).collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
    println!("--- histogram: {title} ---");
    let mut label_calls = 0u64;
    let mut label_work = 0u128;
    let mut cur = "";
    for (l, bkt, n, w) in &rows {
        if *l != cur {
            if !cur.is_empty() {
                println!("  {cur} TOTAL: {label_calls} calls, {label_work} work-units");
            }
            cur = l;
            label_calls = 0;
            label_work = 0;
        }
        label_calls += n;
        label_work += w;
        println!("  {l:<28} bucket={bkt:<4} {n:>6} calls  {w:>14} work-units");
    }
    if !cur.is_empty() {
        println!("  {cur} TOTAL: {label_calls} calls, {label_work} work-units");
    }
}

pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        -1 => {
            let on = crate::runtime::flag("ZKML_PROFILE");
            ENABLED.store(on as i8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on as i8, Ordering::Relaxed);
}

// Range hooks: only the prover installs them (`ZKML_NVTX`); they touch no byte.

/// Push, pop and mark callbacks for an external tracer (NVTX).
#[derive(Clone, Copy)]
pub struct RangeHooks {
    pub push: fn(&str),
    pub pop: fn(),
    pub mark: fn(&str),
}

static RANGE_HOOKS: OnceLock<RangeHooks> = OnceLock::new();

/// Install the hooks once per process. `false` if hooks were already set.
pub fn set_range_hooks(h: RangeHooks) -> bool {
    RANGE_HOOKS.set(h).is_ok()
}

/// True when range hooks are installed.
pub fn range_hooks_on() -> bool {
    RANGE_HOOKS.get().is_some()
}

/// Guard of one hook range; pops on drop. Inert when no hook is set.
pub struct Ranged(Option<fn()>);

/// Open a hook range named `name` (every [`scope`], [`timed`] and [`region`]
/// opens one under its own key).
#[inline]
pub fn ranged(name: &str) -> Ranged {
    match RANGE_HOOKS.get() {
        Some(h) => {
            (h.push)(name);
            Ranged(Some(h.pop))
        }
        None => Ranged(None),
    }
}

impl Drop for Ranged {
    fn drop(&mut self) {
        if let Some(pop) = self.0 {
            pop();
        }
    }
}

/// A point event on the hook timeline. No-op without hooks.
#[inline]
pub fn range_mark(name: &str) {
    if let Some(h) = RANGE_HOOKS.get() {
        (h.mark)(name);
    }
}

/// Run `f`, attributing its wall time to `stage` (when enabled).
pub fn timed<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let _r = ranged(stage);
    if !enabled() {
        return f();
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    let start = Instant::now();
    let out = f();
    let dt = start.elapsed();
    if leaf {
        leaf_exit();
    }
    let mut reg = registry().lock().unwrap();
    let entry = reg.entry(stage).or_insert((Duration::ZERO, 0));
    entry.0 += dt;
    entry.1 += 1;
    out
}

/// Record a duration directly against `stage` (for RAII scope guards / manual
/// timing where a closure is awkward, e.g. methods with early returns). No-op
/// when profiling is disabled.
pub fn record(stage: &'static str, dt: Duration) {
    if !enabled() {
        return;
    }
    let mut reg = registry().lock().unwrap();
    let entry = reg.entry(stage).or_insert((Duration::ZERO, 0));
    entry.0 += dt;
    entry.1 += 1;
}

/// RAII scope timer: attributes wall time from construction to drop to `stage`.
/// One-liner (`let _g = profile::scope("sc");`) for hot methods with multiple
/// return points that `timed`'s closure form can't wrap cleanly.
pub struct Scope {
    stage: &'static str,
    /// `None` when profiling is OFF — i.e. always, in production.
    ///
    /// This used to be a bare `Instant`, which meant the DISABLED path still
    /// read the clock twice per scope for a duration nothing consumes
    /// (`record` returns immediately when `!enabled()`). Harmless on a laptop,
    /// FATAL in a zkVM guest: `std::time` is unimplemented on
    /// `riscv32im-risc0-zkvm-elf`, so `fs_scope`'s `!enabled()` early return —
    /// the one line every Fiat–Shamir challenge goes through — aborted the
    /// guest with "time not implemented on this platform" before the verifier
    /// could count a single element. See `archive:kappa-spike`.
    start: Option<Instant>,
    /// Decided ONCE, at construction. `enabled()` is process-global and a test
    /// may flip it mid-scope; a guard whose `Drop` disagreed with its `new`
    /// would unbalance [`leaf_enter`]/[`leaf_exit`] and corrupt every region
    /// attribution after it.
    leaf: bool,
    /// Hook range; a field, so it pops after `Drop::drop` records.
    _range: Ranged,
}
pub fn scope(stage: &'static str) -> Scope {
    let _range = ranged(stage);
    if !enabled() {
        return Scope { stage, start: None, leaf: false, _range };
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    Scope { stage, start: Some(Instant::now()), leaf, _range }
}
impl Drop for Scope {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            // Profiling was off at construction. `leaf` is `false` in that case
            // by construction, so there is no `leaf_exit` owed and `record`
            // would have been a no-op.
            return;
        };
        let dt = start.elapsed();
        if self.leaf {
            leaf_exit();
        }
        record(self.stage, dt);
    }
}

// ---------------------------------------------------------------------------
// LEAF DEPTH + REGION ATTRIBUTION — naming the UNKEYED RESIDUE
//
// `residue(wall, LEAF_PREFIXES) = wall − Σ(leaf keys)` is honest ignorance: it
// says HOW MUCH is unexplained and nothing about WHAT. On the sound training
// step that residue was 37.9% of PROVE, and the whole GPU roadmap turned on
// whether it was device-eligible work (in which case the prove-only Amdahl roof
// is 6.7×) or sequential host work (in which case it is 1.9×). "It is probably
// the Fiat–Shamir transcript" was a judgement, not a measurement.
//
// The instrument below makes it a measurement, exactly and without
// double-counting, from two observations:
//
//   1. **A nanosecond is in the residue iff no keyed LEAF is on the stack.**
//      That is the definition of `wall − Σ(leaves)`, restated per-instant. So a
//      per-thread LEAF DEPTH — incremented by every leaf-keyed `Scope`/`timed`,
//      and by nothing else — partitions the timeline into "keyed" and "residue"
//      with no arithmetic and no risk of a parent key sneaking into the sum.
//   2. **A REGION says which part of the code that instant was in.** Regions are
//      pushed at composition points (`prv.pass_a`, `ph.verify`, …). They are NOT
//      profile keys: they are never summed into `keyed`, so adding one can never
//      flatter the residue — the failure mode `TRAIN_LEAF_PREFIXES`' doc warns
//      about. A region only re-labels residue that was already being counted.
//
// Cost: two `Instant::now()` and one thread-local borrow per leaf scope, and a
// linear scan over a ≤ 32-entry `Vec`. No lock is taken until the outermost
// region pops. Off entirely unless `enabled()`.
//
// Only threads that have pushed a region account at all, which is what makes
// this safe next to rayon: the sequential composition points are on the prover's
// own thread, worker threads never push a region, and their leaf scopes are
// therefore invisible here (they are already visible — and already able to
// out-sum the wall clock — in `leaf_sum`).
// ---------------------------------------------------------------------------

/// EVERY leaf-key prefix in the tree, i.e. the union of
/// [`RESIDENT_LEAF_PREFIXES`] and [`TRAIN_LEAF_PREFIXES`].
///
/// The leaf-depth counter must agree with whichever set a caller later sums, so
/// it is keyed off the union rather than off one of them. The two sets differ
/// only by families the resident-inference path never records, so on either path
/// the union and the path's own set select the same keys.
pub const ALL_LEAF_PREFIXES: &[&str] = &[
    "res.", "hst.", "open.", "cast.", "arg.", "mm_virtual.", "commit.", "vfy.", "fs.",
];

/// Is `k` a LEAF key (as opposed to a PARENT that brackets other keyed scopes)?
#[inline]
pub fn is_leaf_key(k: &str) -> bool {
    ALL_LEAF_PREFIXES.iter().any(|p| k.starts_with(p))
}

struct RegionState {
    /// Innermost-last. Empty ⇒ this thread does not account.
    stack: Vec<&'static str>,
    /// How many keyed LEAF scopes are open on this thread.
    depth: u32,
    /// Start of the current uninterrupted (region, keyed?) span.
    mark: Instant,
    /// `(region, residue_secs, keyed_secs)`, merged to the global registry when
    /// the outermost region pops.
    acc: Vec<(&'static str, f64, f64)>,
}

thread_local! {
    static RS: std::cell::RefCell<RegionState> = std::cell::RefCell::new(RegionState {
        stack: Vec::new(),
        depth: 0,
        mark: Instant::now(),
        acc: Vec::new(),
    });
}

#[allow(clippy::type_complexity)]
fn region_registry() -> &'static Mutex<HashMap<&'static str, (f64, f64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (f64, f64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Close the current span and open a new one. Called at EVERY transition, so
/// each span is entirely inside one region at one keyed-ness.
fn region_flush(st: &mut RegionState) {
    if let Some(&r) = st.stack.last() {
        let dt = st.mark.elapsed().as_secs_f64();
        let keyed = st.depth > 0;
        match st.acc.iter_mut().find(|e| e.0 == r) {
            Some(e) => {
                if keyed {
                    e.2 += dt
                } else {
                    e.1 += dt
                }
            }
            None => st.acc.push(if keyed { (r, 0.0, dt) } else { (r, dt, 0.0) }),
        }
    }
    st.mark = Instant::now();
}

fn leaf_enter() {
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.depth += 1;
    });
}

fn leaf_exit() {
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.depth = st.depth.saturating_sub(1);
    });
}

/// Keyed-leaf nesting depth on THIS thread. `0` means the next nanosecond lands
/// in the unkeyed residue.
pub fn leaf_depth() -> u32 {
    RS.with(|c| c.borrow().depth)
}

/// RAII region marker. See the module section above.
pub struct Region {
    active: bool,
    _range: Ranged,
}

/// Open a region. Residue accrued until it closes is attributed to `name`
/// (innermost wins). No-op when profiling is off.
pub fn region(name: &'static str) -> Region {
    let _range = ranged(name);
    if !enabled() {
        return Region { active: false, _range };
    }
    RS.with(|c| {
        let mut st = c.borrow_mut();
        region_flush(&mut st);
        st.stack.push(name);
        st.mark = Instant::now();
    });
    Region { active: true, _range }
}

impl Drop for Region {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        RS.with(|c| {
            let mut st = c.borrow_mut();
            region_flush(&mut st);
            st.stack.pop();
            st.mark = Instant::now();
            if st.stack.is_empty() {
                let mut reg = region_registry().lock().unwrap();
                for (r, u, k) in st.acc.drain(..) {
                    let e = reg.entry(r).or_insert((0.0, 0.0));
                    e.0 += u;
                    e.1 += k;
                }
            }
        });
    }
}

/// `(region, residue_secs, keyed_secs)`, residue descending.
///
/// `residue_secs` sums to the UNKEYED RESIDUE of whatever the regions covered —
/// it is the same quantity [`residue`] reports, only attributed.
pub fn region_report() -> Vec<(&'static str, f64, f64)> {
    let reg = region_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (u, kk))| (*k, *u, *kk)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows
}

/// Print [`region_report`] under a phase's apportionment.
pub fn print_region_report(title: &str) {
    let rows = region_report();
    if rows.is_empty() {
        return;
    }
    let tot_u: f64 = rows.iter().map(|r| r.1).sum();
    println!("--- WHERE THE UNKEYED RESIDUE IS: {title} ---");
    println!("  {:<26} {:>12} {:>12}", "region", "RESIDUE s", "keyed s");
    for (r, u, k) in &rows {
        println!("  {r:<26} {u:>12.3} {k:>12.3}");
    }
    println!("  {:<26} {tot_u:>12.3}", "TOTAL residue attributed");
    println!("--- end residue attribution ---");
}

// ---------------------------------------------------------------------------
// THE FIAT–SHAMIR TRANSCRIPT AS A KEYED LEAF
// ---------------------------------------------------------------------------

/// A transcript operation's leaf key, chosen by whether another keyed leaf is
/// already on the stack.
///
/// # Why two keys and not one
///
/// The transcript is called from BOTH sides of the leaf boundary: `cast.absorb`
/// and `arg.cast_absorb` are keyed leaves that exist to bracket an absorb, while
/// a sum-check round's challenge is drawn from bare, unkeyed prover code. Giving
/// both the same key would DOUBLE-COUNT the first kind — the absorb's seconds
/// would appear once inside `cast.absorb` and again in `fs.absorb`, and
/// `leaf_sum` would report a keyed share it had not earned. That is the exact
/// failure [`leaf_sum`]'s non-nesting contract forbids.
///
/// So a nested transcript op is keyed `nfs.*`, which no leaf-prefix set
/// contains: it shows up in [`print_report`] for information and is summed
/// nowhere. Only the top-level ones — the ones that are genuinely part of the
/// residue — get an `fs.*` key and move from "unexplained" to "host-only".
#[derive(Clone, Copy)]
pub enum FsOp {
    /// A scalar / small `absorb_bytes`.
    Absorb,
    /// A bulk `absorb_records` (the reveal primitive).
    Bulk,
    /// `challenge_field_element`: one Sha256 clone+finalize+fold.
    Challenge,
}

/// Open a transcript scope. See [`FsOp`].
pub fn fs_scope(op: FsOp) -> Scope {
    if !enabled() {
        let name = match op {
            FsOp::Absorb => "fs.absorb",
            FsOp::Bulk => "fs.absorb_bulk",
            FsOp::Challenge => "fs.challenge",
        };
        return Scope { stage: "fs.off", start: None, leaf: false, _range: ranged(name) };
    }
    let nested = leaf_depth() > 0;
    let key = match (op, nested) {
        (FsOp::Absorb, false) => "fs.absorb",
        (FsOp::Absorb, true) => "nfs.absorb",
        (FsOp::Bulk, false) => "fs.absorb_bulk",
        (FsOp::Bulk, true) => "nfs.absorb_bulk",
        (FsOp::Challenge, false) => "fs.challenge",
        (FsOp::Challenge, true) => "nfs.challenge",
    };
    scope(key)
}

// ---------------------------------------------------------------------------
// M0-A cost-model instrumentation (measurement only — no prover semantics).
//
// Two things the wall-clock registry above cannot give the per-element cost
// model in `COST_MODEL.md`:
//
//  1. **core-seconds.** `K` is denominated in field-ops per element, so a phase
//     that runs 3 s of wall on 22 rayon threads costs ~66 core-seconds, not 3.
//     `timed_cpu` brackets a stage with the PROCESS cpu clock (utime+stime over
//     all threads), which at a SEQUENTIAL composition point — the whole-model
//     prover drives one transcript from one thread — is exactly that stage's
//     core-seconds. Resolution is one clock tick (10 ms), so it is only used at
//     the handful of coarse phase boundaries.
//  2. **a hash total that does not distort itself.** The Fiat–Shamir transcript
//     is absorbed tens of thousands of times per step; routing every absorb
//     through the registry's `Mutex<HashMap>` would measure the mutex. Two
//     relaxed atomics instead.
// ---------------------------------------------------------------------------

fn cpu_registry() -> &'static Mutex<HashMap<&'static str, (f64, u64)>> {
    static REG: OnceLock<Mutex<HashMap<&'static str, (f64, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Process CPU seconds (utime + stime, ALL threads) from `/proc/self/stat`.
/// `None` off Linux. One `USER_HZ` tick (10 ms) of resolution.
pub fn process_cpu_secs() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // Fields 14/15 (1-based) are utime/stime, but comm (field 2) may contain
    // spaces inside parentheses — split after the last ')'.
    let rest = &stat[stat.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: u64 = f.get(11)?.parse().ok()?;
    let stime: u64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) as f64 / 100.0)
}

/// [`timed`] plus the stage's process-CPU delta (core-seconds). Only valid at
/// SEQUENTIAL composition points; nested use is fine (shares are then nested).
pub fn timed_cpu<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return timed(stage, f);
    }
    let c0 = process_cpu_secs();
    let out = timed(stage, f);
    if let (Some(a), Some(b)) = (c0, process_cpu_secs()) {
        let mut reg = cpu_registry().lock().unwrap();
        let e = reg.entry(stage).or_insert((0.0, 0));
        e.0 += b - a;
        e.1 += 1;
    }
    out
}

/// RAII scope that records BOTH wall time and the stage's process-CPU delta.
///
/// This replaces the v1 cost model's "bucket wall × one global parallelism
/// factor" conversion, which the M0 adversarial review refuted: measured
/// effective parallelism spans 1.5–18.4 ACROSS buckets, so a single factor
/// mis-stated per-bucket K by up to 1.8× in both directions. Reading the
/// process clock per call costs ~3 µs (a `/proc/self/stat` parse); at ~9 k
/// bucket calls per step that is ~50 ms against a 90 s prove.
pub struct CpuScope {
    stage: &'static str,
    /// `None` when profiling is OFF — the [`Scope::start`] story verbatim; this
    /// is its sibling and the repo's fix-one-grep-for-siblings rule applies.
    start: Option<Instant>,
    cpu0: Option<f64>,
    leaf: bool,
    _range: Ranged,
}

/// Direct per-bucket core-second accounting. See [`CpuScope`].
pub fn scope_cpu(stage: &'static str) -> CpuScope {
    let _range = ranged(stage);
    if !enabled() {
        return CpuScope { stage, start: None, cpu0: None, leaf: false, _range };
    }
    let leaf = is_leaf_key(stage);
    if leaf {
        leaf_enter();
    }
    CpuScope { stage, start: Some(Instant::now()), cpu0: process_cpu_secs(), leaf, _range }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        let dt = start.elapsed();
        if self.leaf {
            leaf_exit();
        }
        if !enabled() {
            return;
        }
        record(self.stage, dt);
        if let (Some(a), Some(b)) = (self.cpu0, process_cpu_secs()) {
            let mut reg = cpu_registry().lock().unwrap();
            let e = reg.entry(self.stage).or_insert((0.0, 0));
            e.0 += b - a;
            e.1 += 1;
        }
    }
}

/// (stage, core-seconds, calls) for every `timed_cpu` stage, descending.
pub fn cpu_report() -> Vec<(&'static str, f64, u64)> {
    let reg = cpu_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    rows
}

static HASH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HASH_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Accumulate one Fiat–Shamir absorb: `ns` of wall time over `bytes` hashed.
pub fn add_hash(ns: u64, bytes: u64) {
    HASH_NS.fetch_add(ns, Ordering::Relaxed);
    HASH_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// (seconds spent absorbing, bytes absorbed) since the last [`reset`].
pub fn hash_totals() -> (f64, u64) {
    (HASH_NS.load(Ordering::Relaxed) as f64 / 1e9, HASH_BYTES.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Claim-plumbing walk counter (ALWAYS ON — not gated by `enabled()`).
//
// COST_MODEL.md §9.2 diagnoses `bkt.claimbatch` (30.7 % of prove) as PER-CALL
// bound: 3670 separate `batch_two`/`batch_n` sum-check walks over 1–8 k-element
// payloads, K = 644 single-thread against the matmul sum-checks' 17. The lever
// is therefore counted in WALKS, not in seconds — a fused site does the same
// field work in one walk instead of `m`, and only the walk count moves
// deterministically. Tests assert on this counter; timing at tiny dims is
// noise. One relaxed atomic add per walk is unmeasurable against a sum-check.
// ---------------------------------------------------------------------------

/// Number of sum-check walks executed by the claim-plumbing primitives.
static CLAIM_BATCH_WALKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Number of *claims* those walks fused (a fused site keeps this constant while
/// dropping `WALKS`, which is exactly the invariant "same proof, fewer calls").
static CLAIM_BATCH_CLAIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record one claim-plumbing sum-check walk that fused `claims` eval-claims.
/// Called by the `prove_batch_*`/`verify_batch_*` primitives; also records the
/// caller's source location into the (profile-gated) site registry.
#[track_caller]
pub fn claim_batch_walk(claims: u64) {
    CLAIM_BATCH_WALKS.fetch_add(1, Ordering::Relaxed);
    CLAIM_BATCH_CLAIMS.fetch_add(claims, Ordering::Relaxed);
    TL_CLAIM_BATCH.with(|c| {
        let (w, k) = c.get();
        c.set((w + 1, k + claims));
    });
    if enabled() {
        let loc = std::panic::Location::caller();
        let mut reg = site_registry().lock().unwrap();
        let e = reg.entry((loc.file(), loc.line())).or_insert((0, 0));
        e.0 += 1;
        e.1 += claims;
    }
}

/// (walks, claims fused) since the last [`reset_claim_batch`].
pub fn claim_batch_totals() -> (u64, u64) {
    (CLAIM_BATCH_WALKS.load(Ordering::Relaxed), CLAIM_BATCH_CLAIMS.load(Ordering::Relaxed))
}

// PER-THREAD twin of the two counters above. The process-global atomics are the
// right instrument for the BENCH — one prove, one process, and the census must
// see every walk wherever it happened. They are the WRONG instrument for a test
// gate: `cargo test` runs tests in PARALLEL by default, so any other test that
// proves something (the resident training path calls `resident::reduce::
// batch_claims`, the whole faithful spine calls the fused primitives) adds to
// the same globals while a gate is mid-measurement. Measured cost of getting
// this wrong: a gate expecting 31 walks / 117 claims read 541 / 2084.
//
// The per-thread counters are exact for a gate because every claim-plumbing
// call site is a SEQUENTIAL composition point in the prove path — the same
// invariant this module's header already requires of its timing scopes. The
// `par_iter`s in the fused files are witness-generation helpers; no
// `prove_batch_*` runs inside a rayon region. `claim_plumbing_walks_...` keeps a
// LOWER bound as well as its ratchet so that if that invariant is ever broken —
// a call site moved into a parallel region, making this thread-local silently
// UNDERCOUNT — the gate fails instead of quietly weakening.
thread_local! {
    static TL_CLAIM_BATCH: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// (walks, claims fused) on THIS THREAD since the last
/// [`reset_claim_batch_thread`]. Harness-parallelism-proof; use this in gates.
pub fn claim_batch_totals_thread() -> (u64, u64) {
    TL_CLAIM_BATCH.with(|c| c.get())
}

/// Zero this thread's claim-plumbing counters.
pub fn reset_claim_batch_thread() {
    TL_CLAIM_BATCH.with(|c| c.set((0, 0)));
}

/// Zero the claim-plumbing counters. Separate from [`reset`] so a test can
/// bracket one prove call without disturbing the timing registries.
pub fn reset_claim_batch() {
    CLAIM_BATCH_WALKS.store(0, Ordering::Relaxed);
    CLAIM_BATCH_CLAIMS.store(0, Ordering::Relaxed);
    reset_claim_batch_thread();
    site_registry().lock().unwrap().clear();
}

#[allow(clippy::type_complexity)]
fn site_registry() -> &'static Mutex<HashMap<(&'static str, u32), (u64, u64)>> {
    static REG: OnceLock<Mutex<HashMap<(&'static str, u32), (u64, u64)>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Per-call-site claim-plumbing census as `(file, line, walks, claims)`, walks
/// descending. Only populated when profiling is enabled. This is the ranking
/// instrument for the fusion lever: it names the exact source lines to fuse.
pub fn claim_batch_sites() -> Vec<(&'static str, u32, u64, u64)> {
    let reg = site_registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|((f, l), (w, c))| (*f, *l, *w, *c)).collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)).then(a.1.cmp(&b.1)));
    rows
}

/// Print the per-call-site claim-plumbing census.
pub fn print_claim_batch_sites(title: &str) {
    let rows = claim_batch_sites();
    let (walks, claims) = claim_batch_totals();
    println!("--- claim-plumbing call sites: {title} ---");
    println!("  TOTAL {walks} walks fusing {claims} claims");
    for (f, l, w, c) in rows {
        println!("  {w:>6} walks  {c:>7} claims   {f}:{l}");
    }
}

pub fn reset() {
    registry().lock().unwrap().clear();
    hist_registry().lock().unwrap().clear();
    cpu_registry().lock().unwrap().clear();
    region_registry().lock().unwrap().clear();
    HASH_NS.store(0, Ordering::Relaxed);
    HASH_BYTES.store(0, Ordering::Relaxed);
    reset_claim_batch();
}

/// (stage, total duration, calls), sorted by duration descending.
pub fn report() -> Vec<(&'static str, Duration, u64)> {
    let reg = registry().lock().unwrap();
    let mut rows: Vec<_> = reg.iter().map(|(k, (d, n))| (*k, *d, *n)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    rows
}

/// Human-readable table with each stage's share of `wall`. Stages may
/// NEST (the `pcs.*` keys are recorded inside composite stages like
/// `attention.prove`), so shares can sum past 100% — they are shares of
/// wall time, not a partition of it.
pub fn print_report(label: &str, wall: Duration) {
    let rows = report();
    println!("--- profile: {label} (wall {:.1}s; nested stages overlap) ---", wall.as_secs_f64());
    for (stage, dur, calls) in rows {
        println!(
            "{:>7.2}s  {:>5.1}%  {:>6} calls  {}",
            dur.as_secs_f64(),
            100.0 * dur.as_secs_f64() / wall.as_secs_f64().max(1e-12),
            calls,
            stage
        );
    }
}

/// Sum the recorded wall time of every key whose name starts with one of
/// `leaf_prefixes`, and return `(keyed, calls)`.
///
/// **The caller owns the non-nesting contract.** `report()`'s keys nest freely
/// (`print_report` says so in its own banner), so summing an arbitrary prefix set
/// double-counts. The prefixes passed here must select a set of keys that never
/// contains one another — the resident-path convention is:
///
/// * `res.*` — one per [`crate::gpu_pipeline::GpuPipeline`] op. Each is a single
///   device call (or its ungated CPU model) and calls no other keyed op.
/// * `hst.*` — host-side glue between those ops (format conversions, frac scans,
///   table builds, residual adds). Never wraps a `res.*` call.
///
/// `inference.*` / `fwd.*` / `prove.*` / `bkt.*` are PARENT keys and must not be
/// passed: they bracket whole stages and contain the leaves.
pub fn leaf_sum(leaf_prefixes: &[&str]) -> (Duration, u64) {
    let reg = registry().lock().unwrap();
    let mut total = Duration::ZERO;
    let mut calls = 0u64;
    for (k, (d, n)) in reg.iter() {
        if leaf_prefixes.iter().any(|p| k.starts_with(p)) {
            total += *d;
            calls += *n;
        }
    }
    (total, calls)
}

/// The UNKEYED RESIDUE: `wall` minus the [`leaf_sum`] of `leaf_prefixes`.
///
/// M0 measured 63% of resident prove time and 42% of host prove time as unkeyed —
/// i.e. the profile named a minority of the cost and the rest was invisible. A
/// breakdown is only actionable once this number is small, so every resident bench
/// prints it and it is the acceptance criterion for the instrumentation itself.
///
/// Returns `(keyed, residue, residue_fraction_of_wall)`. `residue` saturates at
/// zero: leaves that run on rayon worker threads can out-sum a wall clock, and a
/// negative residue is reported as `0.0` with the keyed share printed above 100%
/// by [`print_residue`] so the over-count stays visible rather than being hidden.
pub fn residue(wall: Duration, leaf_prefixes: &[&str]) -> (Duration, Duration, f64) {
    let (keyed, _) = leaf_sum(leaf_prefixes);
    let residue = wall.saturating_sub(keyed);
    let frac = residue.as_secs_f64() / wall.as_secs_f64().max(1e-12);
    (keyed, residue, frac)
}

/// Print the [`residue`] line under a profile table.
pub fn print_residue(wall: Duration, leaf_prefixes: &[&str]) {
    let (keyed, res, frac) = residue(wall, leaf_prefixes);
    let (_, calls) = leaf_sum(leaf_prefixes);
    println!(
        "  KEYED (leaves {:?}) {:.3}s = {:.1}% of wall over {} calls   |   UNKEYED RESIDUE {:.3}s = {:.1}%",
        leaf_prefixes,
        keyed.as_secs_f64(),
        100.0 * keyed.as_secs_f64() / wall.as_secs_f64().max(1e-12),
        calls,
        res.as_secs_f64(),
        100.0 * frac
    );
}

/// The resident prover's leaf-key prefixes (see [`leaf_sum`]).
pub const RESIDENT_LEAF_PREFIXES: &[&str] = &["res.", "hst."];

/// The SOUND RESIDENT TRAINING step's leaf-key prefixes (see [`leaf_sum`]).
///
/// # `train.*` and `head.bwd.*` are NOT here, and that is the finding
///
/// `TRAIN_PORT_PLAN.md` I2 says to add them to [`RESIDENT_LEAF_PREFIXES`]
/// because "none is leaf-prefixed, so residue accounting is meaningless on the
/// training path". The premise is right and the remedy is not: **they are PARENT
/// keys.** Measured on the training bench —
/// `head.bwd.drmsnorm` brackets `reduce::drmsnorm_reduce`, which is
/// `res.drmsnorm` + `res.restrict` + `res.rowdot` + …; `train.embed_gather`
/// brackets a whole sub-proof; `train.head_master_tie` brackets the fused cast
/// tie (`cast.*` + `res.cast_reveal`). Adding them would DOUBLE-COUNT their
/// children and drive the "keyed" share up without a single extra nanosecond
/// being explained — the exact failure [`leaf_sum`]'s contract exists to prevent,
/// and a worse outcome than an honest large residue, because it reads as
/// progress.
///
/// So the training path keeps them as parents (they show in
/// [`print_report`], which says in its own banner that stages nest) and this set
/// names the LEAVES, which is where the missing coverage actually was:
///
/// * `res.*` / `hst.*` — as for inference.
/// * `open.*` — the Ligero opening's per-query work (`hash_pcs`), the leaf under
///   the `pcs.open` PARENT. Not `pcs.*`, which brackets it.
/// * `cast.*` — `cast.reveal_build` / `cast.absorb` / `cast.evals`, the three
///   phases of a reveal-based cast. These are the master↔fp8 tie, i.e. the term
///   `TRAIN_PORT_PLAN.md` R1 sizes at 20.81 GiB/step: on the TRAINING path they
///   are a first-order cost, which is why the inference set could get away
///   without them and this one cannot. Not `bkt.cast`, which brackets them.
/// * `arg.*` — the host-side argument leaves (`arg.rope`, `arg.requant`,
///   `arg.wide_exp`, `arg.mask_eval`, `arg.cast_absorb`, `arg.lookup_absorb`).
/// * `mm_virtual.*` — the virtual-matmul operand build + sum-check.
///
/// Each was checked to contain no other keyed scope. `bkt.*`, `pcs.*`,
/// `inference.*`, `train.*`, `head.bwd.*`, `blk.*`, `attention.*`, `model.*` are
/// the parents and are deliberately absent.
///
/// Some of these leaves are rayon-parallel regions (`cast.reveal_build` most of
/// all), so on a many-core box the keyed sum can exceed the wall clock;
/// [`residue`] saturates at zero and [`print_residue`] prints the keyed share
/// above 100% rather than hiding the over-count.
/// * `fs.*` — the Fiat–Shamir transcript at TOP LEVEL (`fs.absorb`,
///   `fs.absorb_bulk`, `fs.challenge`). Added 2026-08-06 to close the "what is
///   the unkeyed residue?" question that the GPU roadmap turned on. The
///   transcript is called from both sides of the leaf boundary, so an absorb
///   INSIDE another leaf (`cast.absorb`, `arg.cast_absorb`) is keyed `nfs.*`
///   instead and is deliberately NOT in this set — see [`FsOp`]. Keying it
///   moves seconds from D (unexplained) to C (host-only) and therefore does
///   **not** move the `A+B → 0` roof by one part in a thousand; what it moves is
///   the honest RANGE around that roof, which was 1.9×–6.7× while D was
///   unnamed.
pub const TRAIN_LEAF_PREFIXES: &[&str] =
    &["res.", "hst.", "open.", "cast.", "arg.", "mm_virtual.", "commit.", "vfy.", "fs."];

/// Peak resident set size (high-water mark) of this process, in bytes, from
/// `/proc/self/status` `VmHWM`. `None` off Linux or if the field is absent.
/// This is the process-level number the proven-training footprint bench reports
/// — it captures everything (cast-reveal buffers, working set, weights) and is
/// how we confirm a streamed whole-model step fits under a box's host-RAM cap.
pub fn peak_rss_bytes() -> Option<u64> {
    status_kib_field("VmHWM:")
}

/// CURRENT resident set size, in bytes, from `/proc/self/status` `VmRSS`.
///
/// The companion to [`peak_rss_bytes`], and it answers what the peak cannot:
/// VmHWM is monotone, so it gives a run's high-water mark but never WHERE the
/// mark came from or whether the memory is still held. Sampling VmRSS at each
/// phase boundary and differencing it against VmHWM separates the two
/// populations a single peak figure conflates — **live state that survives into
/// the next phase** (VmRSS at the boundary) and **transients a phase allocated
/// and freed inside itself** (VmHWM rising while VmRSS does not).
///
/// That distinction is the whole memory census: a duplicate held for the step is
/// a different defect, with a different fix, from a 2 GiB buffer that lives for
/// one loop.
pub fn rss_bytes() -> Option<u64> {
    status_kib_field("VmRSS:")
}

/// The ordered memory-mark log: `(label, VmRSS, VmHWM, seconds since
/// [`rss_t0`])` when each mark was taken. Only written when `ZKML_PROFILE=1`.
///
/// The timestamp is what lets [`print_rss_timeline`] say WHICH PHASE a sampled
/// high-water instant fell in: a mark closes a phase, so a sample at `t` belongs
/// to the first mark whose time is `>= t`.
static MEM_MARKS: Mutex<Vec<(&'static str, u64, u64, f32)>> = Mutex::new(Vec::new());

/// The ordered PHASE-mark log: a full [`report`] snapshot under each label.
/// Only written when `ZKML_PROFILE=1`.
#[allow(clippy::type_complexity)]
static PHASE_MARKS: Mutex<Vec<(&'static str, Vec<(&'static str, Duration, u64)>)>> =
    Mutex::new(Vec::new());

/// Snapshot the whole keyed registry at this point in the run, under `label`.
///
/// WHY THIS EXISTS. [`print_report`] gives every key's share of the WHOLE RUN,
/// which for a four-bucket run (`setup.commit`, witness, `PROVE`, `verify`) is
/// exactly the wrong denominator: the project's headline is prove-only, and a
/// leaf that is 9% of the run can be 25% of `PROVE` or 0% of it. Prefix alone
/// cannot separate the phases either — `res.*` and `hst.*` accrue in BOTH the
/// witness forward and the prover.
///
/// A pair of marks bracketing a phase turns that into a subtraction: the phase's
/// own leaf table is the DIFFERENCE of the two snapshots. Same mechanism
/// [`mem_mark`] uses for memory and `gpu_dispatch::apportion_delta` uses for the
/// GPU split; this is the wall-clock-per-leaf view neither of those prints.
pub fn phase_mark(label: &'static str) {
    range_mark(label);
    if !enabled() {
        return;
    }
    let snap = report();
    PHASE_MARKS.lock().unwrap().push((label, snap));
}

/// Print the LEAF APPORTIONMENT of the phase bracketed by the marks `from` and
/// `to`: every key that accrued time between them, as a share of `wall`.
///
/// Keys NEST, so the rows do not partition `wall` — a `sub.` key is inside its
/// leaf, and `is_leaf_key` tags the rows that do partition it. The `LEAF Σ` line
/// sums only those, and the residue below it is the honest unexplained part.
pub fn print_phase_leaves(from: &str, to: &str, wall: f64) {
    let marks = PHASE_MARKS.lock().unwrap();
    let pick = |l: &str| marks.iter().find(|(m, _)| *m == l).map(|(_, s)| s);
    let (Some(a), Some(b)) = (pick(from), pick(to)) else {
        return;
    };
    let get = |s: &[(&'static str, Duration, u64)], k: &str| {
        s.iter().find(|r| r.0 == k).map(|r| (r.1, r.2)).unwrap_or((Duration::ZERO, 0))
    };
    let mut rows: Vec<(&'static str, f64, u64)> = b
        .iter()
        .map(|(k, d, n)| {
            let (d0, n0) = get(a, k);
            (*k, d.saturating_sub(d0).as_secs_f64(), n - n0)
        })
        .filter(|(_, s, n)| *s > 0.0 && *n > 0)
        .collect();
    rows.sort_by(|x, y| y.1.total_cmp(&x.1));
    println!("--- LEAF APPORTIONMENT of `{to}` (wall {wall:.3}s) ---");
    println!("  `L` = a leaf key (these partition the wall); an unmarked row NESTS inside one.");
    let mut leaf_sum = 0.0;
    for (k, s, n) in &rows {
        let is_leaf = is_leaf_key(k);
        if is_leaf {
            leaf_sum += s;
        }
        if 100.0 * s / wall.max(1e-12) < 0.05 {
            continue;
        }
        println!(
            "  {} {:>8.3}s  {:>5.1}%  {:>7} calls  {k}",
            if is_leaf { "L" } else { " " },
            s,
            100.0 * s / wall.max(1e-12),
            n
        );
    }
    println!(
        "  LEAF Σ {leaf_sum:.3}s = {:.1}% of the phase wall | UNKEYED RESIDUE {:.3}s = {:.1}%",
        100.0 * leaf_sum / wall.max(1e-12),
        (wall - leaf_sum).max(0.0),
        100.0 * (wall - leaf_sum).max(0.0) / wall.max(1e-12),
    );
}

/// Record `(VmRSS, VmHWM)` at this point in the run, under `label`.
///
/// WHY, CONCRETELY. Sampling memory at the five bucket boundaries showed the
/// training step's peak is set INSIDE `PROVE`, with 13.1 GiB of transient —
/// memory `PROVE` allocated and freed without handing it on — at real 1B, L=1.
/// "Somewhere in a 70-second call" does not identify a buffer. A mark is two
/// `/proc/self/status` reads and a push, so it can go wherever the question is,
/// at whatever granularity the question needs.
///
/// Marks are free when profiling is off, and they are ordered BY CALL, not by
/// label: the same label marked twice appears twice, which is exactly what is
/// wanted for something built once per layer.
pub fn mem_mark(label: &'static str) {
    // `enabled()` is the TIME profiler's gate. `ZKML_RSS_MS` is the MEMORY one,
    // and it needs the marks for its own reason: `phase_at` attributes the peak
    // sample to a phase by looking up the mark log, so `ZKML_RSS_MS` alone used
    // to print `[RSS] PEAK … in phase \`(after last mark)\`` — the one field
    // #74's F4 is asking for, blank. Two `/proc/self/status` reads at five phase
    // boundaries; unset both and this is still the no-op it was.
    if !enabled() && rss_interval_ms() == 0 {
        return;
    }
    let r = rss_bytes().unwrap_or(0);
    let h = peak_rss_bytes().unwrap_or(0);
    // A mark is also a timeline sample, so the sampled trace has an exact point
    // at every phase boundary however coarse `ZKML_RSS_MS` is.
    rss_sample();
    MEM_MARKS.lock().unwrap().push((label, r, h, rss_t0().elapsed().as_secs_f32()));
}

/// Every [`mem_mark`] taken so far, in order: `(label, VmRSS, VmHWM, secs)`.
pub fn mem_marks() -> Vec<(&'static str, u64, u64, f32)> {
    MEM_MARKS.lock().unwrap().clone()
}

/// Print the mark log: live at each mark, and the peak rise since the previous
/// mark that was NOT handed on — i.e. the transient that interval allocated.
pub fn print_mem_marks() {
    let marks = mem_marks();
    if marks.is_empty() {
        return;
    }
    const GIB: f64 = 1073741824.0;
    println!(
        "[MEM] MARKS (live = VmRSS at the mark; transient = peak rise since the previous mark \
         that was NOT handed on)"
    );
    let (mut pl, mut ph) = (marks[0].1, marks[0].2);
    for (label, live, peak, _t) in &marks {
        let d_live = *live as i64 - pl as i64;
        let d_peak = *peak as i64 - ph as i64;
        println!(
            "  live {:>8.3} GiB ({:+8.3})   peak {:>8.3} GiB   transient {:>7.3} GiB   {label}",
            *live as f64 / GIB,
            d_live as f64 / GIB,
            *peak as f64 / GIB,
            (d_peak - d_live).max(0) as f64 / GIB,
        );
        pl = *live;
        ph = *peak;
    }
}

/// One `/proc/self/status` field reported in kB, in bytes. `None` off Linux or
/// if the field is absent.
fn status_kib_field(prefix: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            // "VmHWM:\t   123456 kB"
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// THE RSS TIMELINE: a sampled trace, joined to the phase marks
// ---------------------------------------------------------------------------
//
// WHY A SAMPLER AND NOT MORE MARKS. `VmHWM` is monotone, so [`print_mem_marks`]
// can say a phase's peak ROSE inside it but never WHERE, and it cannot say what
// the peak instant looked like — only what the boundary after it did. At L=8
// seq 4096 (`logs/runB/L8_A_reveal.log`) the marks read `PROVE` ending at
// VmRSS 103.749 GiB with VmHWM 121.724 GiB: 18 GiB of the high-water mark was
// allocated and freed INSIDE `PROVE`, and no boundary observation can attribute
// it. A time-stamped trace can, because the peak instant is a sample.
//
// WHY `/proc/self/statm` AND NOT A HEAP WALK. One line, two fields, no
// allocation, no lock inside the kernel path — it cannot perturb the run it
// measures. A heap walk can, which is the whole reason the finer question was
// never asked.
//
// RESERVED VERSUS TOUCHED, WHICH IS THE TRAP THIS EXISTS TO AVOID. `statm`
// field 0 is the total mapped size (RESERVED) and field 1 is the resident set
// (TOUCHED). A lazily-mapped `alloc_zeroed` region is in the first and not the
// second until it is written: issue #12 measured a 272.6 MB multiplicity vector
// costing +2.9 MB RSS. Sampling both is what makes that visible instead of
// assumed, so every row below carries the pair.
//
// It is not a hypothetical. In the FIRST A/B this instrument ran — L=3 s=512,
// real Llama-3.2-1B widths, `ZKML_CKPT=1 ZKML_LAZY_MIRROR=1`, the two arms one
// flag apart and back to back in one window on one binary — the committed
// wide-exp arm peaked at **36.297 GiB TOUCHED against 133.948 GiB RESERVED**,
// i.e. **97.651 GiB mapped and never written**, climbing monotonically through
// `PROVE` and never released (`logs/issue29/L3S512_B_committed.log`). The reveal
// arm's slack at its own peak is 0.166 GiB (`L3S512_A_reveal.log`). A byte total
// would have called that arm 3.7x the size it costs.
//
// ---------------------------------------------------------------------------
// WHAT THE INSTRUMENT SAID, FIRST RUN (issue #29)
// ---------------------------------------------------------------------------
//
// **THE PEAK IS AN ACCUMULATION AT THE END OF `PROVE`, NOT A TRANSIENT.** The
// sampled trace through `PROVE` is a monotone rising floor with a ~0.3-0.7 GiB
// per-layer sawtooth riding on it, and the high-water sample is at 98-99% of the
// phase in both arms (`logs/issue29/`, the `--- trace ---` block). The rising
// floor is `layer_proofs`: `resident/model/sound.rs`'s reverse chain carries only
// `claim` and the transcript between iterations, and `layer_proofs.push(lp)` is
// the only mention of that vector inside the loop — no iteration reads a
// previously proved layer back.
//
// The same shape holds at the reference SEQUENCE, where the laptop cannot run.
// The seq-4096 ladder `logs/seq4096_gpu/L{1,2,4,8,11}.log` (`ZKML_CKPT=1`,
// lazy_mirror=false) fits, in GiB:
//
// ```text
//   VmHWM                      = 64.92 + 9.283·L
//   VmRSS at the `PROVE` mark  = 26.70 + 9.303·L
//   what `PROVE` HANDS ON       =  0.00 + 6.752·L      (max resid 0.27)
// ```
//
// The two SLOPES agree to 0.22%: the peak rides the accumulating floor and sits
// a CONSTANT 38.2 GiB above it at every depth — 38.526, 37.946, 37.990, 38.040,
// 38.082 across an eleven-fold range in L. A peak that were a transient overlap
// could not track the floor's slope. And the third line is the mechanism: what
// `PROVE` hands on has a fitted intercept of ZERO, so it is per-layer
// accumulation and nothing else.
//
// WHICH PHASE IS AT PEAK IS SHAPE-DEPENDENT AND IT FLIPS. At seq 4096 it is
// `PROVE` from L=1 up. At s=512 it is `fwd.witness`, by 0.04 GiB out of 34.145
// with `PROVE` second — so a laptop rung answers the STRUCTURE and must not be
// quoted for the ANSWER.
//
// THE DECOMPOSITION AT THE REFERENCE SHAPE, L=8 seq 4096, reveal arm,
// `ZKML_CKPT=1 ZKML_LAZY_MIRROR=1`, from `logs/runB/L8_A_reveal.log`. Every term
// is TOUCHED — a VmRSS delta across a free, or a mark difference. None is a byte
// total.
//
// ```text
//   49.576  accumulated layer proofs + capture views   drop.outcomes, 6.197/layer
//   13.500  weight commitment states                   drop.commitments, 1.688/layer
//   17.196  NAMED RESIDUE: still live after both drops  L-independent
//   23.477  prover-internal state, freed on return     mark delta at `prove returned`
//   17.975  per-layer working set freed INSIDE PROVE   VmHWM - VmRSS at the PROVE mark
//  -------
//  121.724  measured VmHWM 121.724 — residue 0.03%
// ```
//
// **IS THE REVEAL RESIDENT AT PEAK? YES** — it is inside the 49.576 GiB
// `drop.outcomes` row, 40.7% of the peak, and the peak instant is the end of
// `PROVE`, when the accumulation is complete. What is FALSE is the inference
// drawn from that: eliminating it does not cut peak. The `logs/runB` A/B removed
// 21.5 GiB of DECLARED reveal and moved VmHWM 0.205 GiB (0.17%), because the
// committed substitute is resident at the same instant — the floor fell 6.300 GiB
// and the transient rose 6.092 GiB. Note the third figure in that sentence:
// 21.5 GiB of declared reveal is 6.300 GiB of resident floor, so **the declared
// reveal byte total over-states its residency by 3.4x.**
//
// WHAT WOULD ACTUALLY CUT PEAK. `layer_proofs` is write-only inside the reverse
// chain (cited above), so serializing each layer's proof and dropping it would
// take (L-1) copies out of the peak. `drop.outcomes` is 6.197 GiB/layer of which
// `capture.view` — which verify DOES read — is 0.236, leaving 5.961 GiB/layer of
// pure prover output. Extrapolating the ladder to the reference depth, L=16 seq
// 4096 peaks at 121.724 + 9.283·8 = 196.0 GiB against a 175.1 GiB cap; retaining
// one layer's proof instead of sixteen removes 15·5.961 = 89.4 GiB, and clearing
// the cap needs only (196.0-175.1)/5.961 = 3.5 layers' worth. The L-INDEPENDENT
// 17.975 GiB working set is the second lever and, alone, is 3 GiB short of the
// cap at L=16.


/// Sample interval in ms from `ZKML_RSS_MS`; `0`/unset/unparseable = off. Read
/// once — this is on the sampler's own hot path and on [`mem_mark`]'s.
fn rss_interval_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("ZKML_RSS_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The run's time origin, shared by the sampler and by [`mem_mark`] so the two
/// can be joined. Set by whichever touches it first.
fn rss_t0() -> &'static Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now)
}

/// `(seconds since [`rss_t0`], TOUCHED bytes, RESERVED bytes)`, in sample order.
static RSS_TL: Mutex<Vec<(f32, u64, u64)>> = Mutex::new(Vec::new());

/// `/proc/self/statm` as `(RESERVED, TOUCHED)` bytes — mapped size and resident
/// set. `None` off Linux.
///
/// Pinned against `/proc/self/status` by `statm_agrees_with_status`: the page
/// size is assumed to be 4096, and that gate is what would catch a box where it
/// is not.
pub fn statm_reserved_touched() -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let mut it = s.split_whitespace();
    let reserved: u64 = it.next()?.parse().ok()?;
    let touched: u64 = it.next()?.parse().ok()?;
    Some((reserved * PAGE, touched * PAGE))
}

/// Append one sample. No-op until [`rss_sampler_start`] has armed the timeline.
fn rss_sample() {
    if rss_interval_ms() == 0 {
        return;
    }
    if let Some((reserved, touched)) = statm_reserved_touched() {
        RSS_TL.lock().unwrap().push((rss_t0().elapsed().as_secs_f32(), touched, reserved));
    }
}

/// Start the background RSS sampler. **No thread is spawned and nothing is
/// allocated unless `ZKML_RSS_MS` is set to a positive integer**, so a release
/// build with it unset is the build that was there before.
///
/// Idempotent: a second call is a no-op, so a bench that calls it from two entry
/// points does not get two samplers.
pub fn rss_sampler_start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    let ms = rss_interval_ms();
    if ms == 0 || STARTED.set(()).is_err() {
        return;
    }
    rss_t0();
    rss_sample();
    std::thread::Builder::new()
        .name("zkml-rss".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_millis(ms));
            rss_sample();
        })
        .expect("spawn the RSS sampler thread");
}

/// The sampled trace: `(seconds, TOUCHED bytes, RESERVED bytes)`.
pub fn rss_timeline() -> Vec<(f32, u64, u64)> {
    RSS_TL.lock().unwrap().clone()
}

/// The phase a sample at `t` fell in, given the mark log. A mark CLOSES a phase,
/// so the sample belongs to the first mark at or after it.
fn phase_at(marks: &[(&'static str, u64, u64, f32)], t: f32) -> &'static str {
    marks.iter().find(|m| m.3 >= t).map_or("(after last mark)", |m| m.0)
}

/// Print the timeline: the global peak with its MOMENT and its phase, a
/// per-phase high-water table, and a downsampled trace.
///
/// Every figure is a pair — TOUCHED (resident, what the cgroup kills on) and
/// RESERVED (mapped, what a byte total of allocations would predict). Quoting
/// one without the other is the #12 error.
pub fn print_rss_timeline() {
    let tl = rss_timeline();
    if tl.is_empty() {
        return;
    }
    const GIB: f64 = 1073741824.0;
    let marks = mem_marks();
    let peak = tl.iter().max_by_key(|s| s.1).expect("non-empty");
    let end = tl.last().expect("non-empty");
    println!(
        "[RSS] TIMELINE  {} samples over {:.1}s at ZKML_RSS_MS={}  (TOUCHED = statm resident; \
         RESERVED = statm mapped size)",
        tl.len(),
        end.0,
        rss_interval_ms(),
    );
    println!(
        "[RSS] PEAK  TOUCHED {:.3} GiB at t={:.1}s in phase `{}`  |  RESERVED at that instant \
         {:.3} GiB  |  untouched slack {:.3} GiB",
        peak.1 as f64 / GIB,
        peak.0,
        phase_at(&marks, peak.0),
        peak.2 as f64 / GIB,
        peak.2.saturating_sub(peak.1) as f64 / GIB,
    );

    // PER PHASE: the high-water sample inside it, and where in it that fell.
    if !marks.is_empty() {
        println!(
            "  {:<28} {:>9} {:>10} {:>10} {:>9} {:>10}",
            "phase (closed by mark)", "wall s", "max TOUCH", "RESERVED", "at %", "end TOUCH"
        );
        let mut t_prev = 0.0f32;
        for (label, _live, _hwm, t_end) in &marks {
            let win: Vec<_> = tl.iter().filter(|s| s.0 > t_prev && s.0 <= *t_end).collect();
            if let Some(hi) = win.iter().max_by_key(|s| s.1) {
                let span = (t_end - t_prev).max(1e-6);
                println!(
                    "  {:<28} {:>9.1} {:>10.3} {:>10.3} {:>8.0}% {:>10.3}",
                    label,
                    span,
                    hi.1 as f64 / GIB,
                    hi.2 as f64 / GIB,
                    100.0 * (hi.0 - t_prev) / span,
                    win.last().expect("non-empty").1 as f64 / GIB,
                );
            }
            t_prev = *t_end;
        }
    }

    // THE SHAPE, downsampled to at most 48 rows by taking the max in each equal
    // time bucket. A staircase says the peak is an accumulation with an owner; a
    // single spike on a flat floor says it is a transient overlap and there is no
    // one buffer to attack.
    const ROWS: usize = 48;
    let span = end.0.max(1e-6);
    println!("  --- trace (max per bucket) ---");
    println!("  {:>8} {:>10} {:>10}  {}", "t s", "TOUCHED", "RESERVED", "phase");
    for r in 0..ROWS {
        let (a, b) = (span * r as f32 / ROWS as f32, span * (r + 1) as f32 / ROWS as f32);
        let win = tl.iter().filter(|s| s.0 > a && s.0 <= b);
        if let Some(hi) = win.max_by_key(|s| s.1) {
            println!(
                "  {:>8.1} {:>10.3} {:>10.3}  {}",
                hi.0,
                hi.1 as f64 / GIB,
                hi.2 as f64 / GIB,
                phase_at(&marks, hi.0),
            );
        }
    }
    // RAW, in bytes, for offline fitting — the `[MEMCSV]` convention.
    for (t, touched, reserved) in &tl {
        println!("[RSSCSV],{t:.3},{touched},{reserved}");
    }
}

// ---------------------------------------------------------------------------
// RED-TEAM TEST SUPPORT: run a lying prover in EITHER profile.
//
// Several tamper gates say "the VERIFIER rejects this forgery". In a DEBUG build
// some of them cannot say it: the lying prover deviates from the honest dataflow
// and trips a PROVER-side `debug_assert` before any proof exists. The old
// treatment was `#[cfg_attr(debug_assertions, ignore)]` — eleven of the repo's
// strongest soundness gates (forward chain, residual split, weight update,
// embedding gather, the wide-`h` contraction) did not run on the build everyone
// uses, and the justification was a single companion test that pinned ONE of the
// five panic messages and asserted the rest by hand-waving.
//
// This runs the gate in BOTH profiles instead:
//
//   * release — no `debug_assert`s, so the proof ships and the caller goes on to
//     assert the verifier's rejection, exactly as the gate's name claims;
//   * debug — if the prover refuses first, the refusal is PINNED to a named
//     dataflow assert (per gate, not by proxy) and the gate reports it refused;
//     if the prover ships anyway, the caller still gets the proof and still has
//     to prove the verifier rejects it.
//
// So the debug arm can never be weaker than the release arm, and it can never
// pass on an unrelated panic (a bare `catch_unwind` scoring any panic as a
// rejection is the `attack_accepted` defect — see the sweep's F13).
// ---------------------------------------------------------------------------

/// Run `lying_prover`, tolerating a debug-profile prover-side refusal.
///
/// Returns `Some(proof)` when a proof was produced (always, in release), and
/// `None` when the prover refused before shipping. `expect_debug_assert` is the
/// substring the refusal message MUST contain: name the actual dataflow assert,
/// so an unrelated panic (an index out of bounds, an arithmetic overflow, a
/// `.unwrap()` on `None`) fails the gate instead of silently passing it.
///
/// # Why the gate is a FEATURE and not `#[cfg(test)]`
///
/// This is a test-discipline primitive and must stay unreachable from production
/// code. It used to be `#[cfg(test)]`, which meant "compiled when testing THIS
/// module" — and after the TCB split its ~15 callers live in a different crate
/// (`zkml-proto`), where that gate evaluates to false. `test-support` is enabled
/// only by `zkml-proto`'s `[dev-dependencies]`, so the function exists in every
/// `cargo test` build and in no `cargo build --release` one. The property the
/// original gate enforced is preserved; only its spelling had to change.
#[cfg(any(test, feature = "test-support"))]
pub fn forged_run_or_prover_refusal<T>(
    expect_debug_assert: &str,
    lying_prover: impl FnOnce() -> T,
) -> Option<T> {
    if !cfg!(debug_assertions) {
        // Release: no prover-side debug_asserts to trip. Let any panic through —
        // a crash here is a real bug, not a rejection.
        return Some(lying_prover());
    }
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(lying_prover));
    std::panic::set_hook(prev);
    match caught {
        // The prover shipped a proof even in debug: the caller must still show the
        // VERIFIER rejects it. Strictly stronger than skipping.
        Ok(v) => Some(v),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(
                msg.contains(expect_debug_assert),
                "the debug-profile refusal must be the named prover-side dataflow assert \
                 (expected a message containing {expect_debug_assert:?}), not an unrelated \
                 panic; got: {msg}"
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static HOOK_NAMES: std::cell::RefCell<Vec<String>> = const {
            std::cell::RefCell::new(Vec::new())
        };
        static HOOK_DEPTH: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    }

    fn hook_push(n: &str) {
        HOOK_NAMES.with(|v| v.borrow_mut().push(n.to_string()));
        HOOK_DEPTH.with(|d| d.set(d.get() + 1));
    }
    fn hook_pop() {
        HOOK_DEPTH.with(|d| d.set(d.get() - 1));
    }
    fn hook_mark(n: &str) {
        HOOK_NAMES.with(|v| v.borrow_mut().push(format!("mark:{n}")));
    }

    /// Every scope kind pushes its key and pops it, with profiling on or off.
    #[test]
    fn range_hooks_pair_each_push_with_a_pop() {
        let _ = set_range_hooks(RangeHooks { push: hook_push, pop: hook_pop, mark: hook_mark });
        assert!(range_hooks_on());
        HOOK_NAMES.with(|v| v.borrow_mut().clear());
        {
            let _s = scope("arg.hook_test");
            let _r = region("prv.hook_test");
            let _f = fs_scope(FsOp::Challenge);
            let _c = scope_cpu("bkt.hook_test");
            timed("open.hook_test", || assert_eq!(HOOK_DEPTH.with(|d| d.get()), 5));
            range_mark("PROVE");
        }
        assert_eq!(HOOK_DEPTH.with(|d| d.get()), 0, "a hook range was not popped");
        let names = HOOK_NAMES.with(|v| v.borrow().clone());
        for want in [
            "arg.hook_test", "prv.hook_test", "bkt.hook_test", "open.hook_test", "mark:PROVE",
        ] {
            assert!(names.iter().any(|n| n == want), "{want} missing from {names:?}");
        }
        assert!(names.iter().any(|n| n.ends_with("fs.challenge")), "{names:?}");
    }

    /// One test covering both modes: the enable flag and registry are
    /// process-global, so splitting these would race under the parallel
    /// test runner.
    #[test]
    fn timed_records_only_when_enabled() {
        set_enabled(false);
        let v = timed("profile_test_disabled", || 7);
        assert_eq!(v, 7);
        assert!(!report().iter().any(|r| r.0 == "profile_test_disabled"));

        set_enabled(true);
        let v = timed("profile_test_enabled", || {
            std::thread::sleep(Duration::from_millis(2));
            41 + 1
        });
        assert_eq!(v, 42);
        let rows = report();
        let row = rows.iter().find(|r| r.0 == "profile_test_enabled").expect("stage recorded");
        assert_eq!(row.2, 1);
        assert!(row.1 >= Duration::from_millis(2));

        timed("profile_test_enabled", || ());
        let rows = report();
        let row = rows.iter().find(|r| r.0 == "profile_test_enabled").unwrap();
        assert_eq!(row.2, 2, "second call accumulates");

        set_enabled(false);
        reset();
        assert!(!report().iter().any(|r| r.0 == "profile_test_enabled"));
    }

    #[test]
    fn peak_rss_reads_on_linux() {
        // On the Linux boxes we measure on, VmHWM is always present and positive;
        // elsewhere the probe simply returns None (bench prints "n/a").
        if cfg!(target_os = "linux") {
            let rss = peak_rss_bytes().expect("VmHWM present on Linux");
            assert!(rss > 0, "peak RSS must be positive");
        }
    }

    /// The timeline's TOUCHED/RESERVED pair must be the same quantities
    /// `/proc/self/status` reports, or every figure in `[RSS]` is off by the page
    /// size and nobody would notice — `statm` is in PAGES and the code assumes
    /// 4096. Two reads a few microseconds apart, so a few MiB of drift is
    /// expected and 5% is the tolerance; a wrong page size is a 4x or 16x error
    /// and cannot hide under it.
    #[test]
    fn statm_agrees_with_status() {
        if !cfg!(target_os = "linux") {
            return;
        }
        // Touch a few MiB so the comparison is not made at a trivially small RSS.
        let ballast = vec![7u8; 8 << 20];
        assert_eq!(ballast[0], 7);
        let (reserved, touched) = statm_reserved_touched().expect("statm present on Linux");
        let vmrss = rss_bytes().expect("VmRSS present on Linux");
        let vmsize = status_kib_field("VmSize:").expect("VmSize present on Linux");
        let close = |a: u64, b: u64| {
            let (a, b) = (a as f64, b as f64);
            (a - b).abs() / b.max(1.0) < 0.05
        };
        assert!(close(touched, vmrss), "statm resident {touched} vs VmRSS {vmrss}");
        assert!(close(reserved, vmsize), "statm size {reserved} vs VmSize {vmsize}");
        // RESERVED is the superset: mapped but untouched pages live in the gap,
        // and that gap is exactly what a byte-total decomposition over-counts.
        assert!(reserved >= touched, "mapped {reserved} < resident {touched}");
    }

    /// The sampler must cost nothing when `ZKML_RSS_MS` is unset: no thread, no
    /// samples, and an empty report that prints nothing.
    #[test]
    fn the_sampler_is_free_when_off() {
        if rss_interval_ms() != 0 {
            return; // someone is running the suite under the flag; not our case
        }
        rss_sampler_start();
        rss_sample();
        assert!(rss_timeline().is_empty(), "a sample was recorded with ZKML_RSS_MS unset");
    }
}
