//! Tiebreak for the field-type calibration conflict (M0_REVIEW claim 3(iii) says
//! production `ark-ff` Goldilocks is 1.47x FASTER than the hand-written
//! plonky2-style arm; M0_GPU.md v2 / `examples/m0_field_calib.rs` says it is
//! 3.48x SLOWER). Both prior harnesses time ONE dependency structure and ONE
//! op mix, and the two arms live in different languages/toolchains.
//!
//! This bench puts every arm in ONE Rust crate, one codegen configuration, and
//! sweeps the axes the two priors differ on:
//!
//!   arm  in {ark-ff Fp64 (production), raw u64 plonky2-style (the C arm ported),
//!            ark-ff with a Montgomery round-trip per op}
//!   ilp  in {1 (serial dependent chain = LATENCY), 4, 8 (= THROUGHPUT)}
//!   op   in {mul, mul-add}
//!
//! Cells are run interleaved A/B/A/B across R repetitions so frequency drift and
//! background load hit every arm equally; we report per-cell medians and spread.
//! The RATIO is the deliverable; absolute rates are machine/load dependent.
//!
//!   taskset -c 2 cargo run --release --example field_calib_tiebreak -- [total_ops] [reps]
//!
//! Also emits (a) the ark-ff compile-time backend flags that explain the result,
//! (b) a differential correctness gate ark-ff vs an exact u128 reference, and
//! (c) an array-walking sumcheck-fold kernel, which is the shape the prover
//! actually runs (register-resident microbenchmarks flatter both arms).

use ark_ff::{PrimeField, UniformRand};
use ark_std::test_rng;
use std::hint::black_box;
use zkml_proto::goldilocks::{Goldilocks as B, GoldilocksConfig};

const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
const GL_EPS: u64 = 0xFFFF_FFFF; // 2^32 - 1 = 2^64 mod p

// ---------------------------------------------------------------------------
// The laptop runs concurrent builds, so WALL time over-counts any cell that got
// preempted. CLOCK_THREAD_CPUTIME_ID charges only cycles this thread actually
// ran, which is the right clock for a pinned single-thread microbenchmark under
// background load. (Declared directly; the crate has no libc dependency.)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ts {
    sec: i64,
    nsec: i64,
}
unsafe extern "C" {
    fn clock_gettime(clk: i32, tp: *mut Ts) -> i32;
    fn sched_getcpu() -> i32;
}
const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

#[inline(always)]
fn cpu_now() -> f64 {
    let mut t = Ts::default();
    unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.sec as f64 + 1e-9 * t.nsec as f64
}

// ---------------------------------------------------------------------------
// arm 2: the plonky2-style reduction, a faithful Rust port of
// full_zkp_training@5a96b5bc:cpu/scripts/m0_gpu/cpu_field_bench.c
// (which itself mirrors cuda/goldilocks.cuh).
// ---------------------------------------------------------------------------

#[inline(always)]
fn raw_reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & 0xFFFF_FFFF;
    let (mut t0, b) = lo.overflowing_sub(hi_hi);
    if b {
        t0 = t0.wrapping_sub(GL_EPS);
    }
    let t1 = hi_lo.wrapping_mul(GL_EPS);
    let (mut res, c) = t0.overflowing_add(t1);
    if c {
        res = res.wrapping_add(GL_EPS);
    }
    if res >= GL_P {
        res -= GL_P;
    }
    res
}

#[inline(always)]
fn raw_mul(a: u64, b: u64) -> u64 {
    raw_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
fn raw_add(a: u64, b: u64) -> u64 {
    let (mut s, c) = a.overflowing_add(b);
    if c {
        s = s.wrapping_add(GL_EPS);
    }
    if s >= GL_P {
        s -= GL_P;
    }
    s
}

// ---------------------------------------------------------------------------
// timing cells. Each is `iters` sequential steps over `W` independent lanes, so
// W=1 measures the dependent-chain LATENCY and W=8 measures THROUGHPUT.
// ---------------------------------------------------------------------------

/// (seconds, opaque sink) for `ops = iters * W` field multiplies.
fn cell_ark_mul<const W: usize>(iters: u64, seed: &[B; W], m: B) -> (f64, u64) {
    let mut v = *seed;
    let m = black_box(m);
    let t = cpu_now();
    for _ in 0..iters {
        for x in v.iter_mut() {
            *x *= m;
        }
    }
    let e = cpu_now() - t;
    (e, sink_ark(&black_box(v)))
}

fn cell_ark_mac<const W: usize>(iters: u64, seed: &[B; W], m: B, c: B) -> (f64, u64) {
    let mut v = *seed;
    let (m, c) = (black_box(m), black_box(c));
    let t = cpu_now();
    for _ in 0..iters {
        for x in v.iter_mut() {
            *x = *x * m + c;
        }
    }
    let e = cpu_now() - t;
    (e, sink_ark(&black_box(v)))
}

/// ark-ff but paying a Montgomery round-trip (canonical u64 in, canonical u64
/// out) on every op — the "conversions counted in one arm but not the other"
/// hypothesis, priced.
fn cell_ark_roundtrip<const W: usize>(iters: u64, seed: &[u64; W], m: B) -> (f64, u64) {
    let mut v = *seed;
    let m = black_box(m);
    let t = cpu_now();
    for _ in 0..iters {
        for x in v.iter_mut() {
            let f = B::from(*x) * m;
            *x = f.into_bigint().0[0];
        }
    }
    let e = cpu_now() - t;
    (e, black_box(v).iter().fold(0u64, |p, q| p ^ q))
}

fn cell_raw_mul<const W: usize>(iters: u64, seed: &[u64; W], m: u64) -> (f64, u64) {
    let mut v = *seed;
    let m = black_box(m);
    let t = cpu_now();
    for _ in 0..iters {
        for x in v.iter_mut() {
            *x = raw_mul(*x, m);
        }
    }
    let e = cpu_now() - t;
    (e, black_box(v).iter().fold(0u64, |p, q| p ^ q))
}

fn cell_raw_mac<const W: usize>(iters: u64, seed: &[u64; W], m: u64, c: u64) -> (f64, u64) {
    let mut v = *seed;
    let (m, c) = (black_box(m), black_box(c));
    let t = cpu_now();
    for _ in 0..iters {
        for x in v.iter_mut() {
            *x = raw_add(raw_mul(*x, m), c);
        }
    }
    let e = cpu_now() - t;
    (e, black_box(v).iter().fold(0u64, |p, q| p ^ q))
}

fn sink_ark<const W: usize>(v: &[B; W]) -> u64 {
    v.iter()
        .fold(0u64, |p, q| p ^ q.into_bigint().0[0])
}

// ---------------------------------------------------------------------------
// the shape the prover actually runs: one sumcheck/MLE fold pass over an array
// that does not fit in L1/L2, out[i] = a[i] + r*(b[i] - a[i]).
// ---------------------------------------------------------------------------

fn fold_ark(a: &[B], b: &[B], r: B, out: &mut [B]) -> f64 {
    let r = black_box(r);
    let t = cpu_now();
    for i in 0..out.len() {
        out[i] = a[i] + r * (b[i] - a[i]);
    }
    let e = cpu_now() - t;
    black_box(&out[0]);
    e
}

#[inline(always)]
fn raw_sub(a: u64, b: u64) -> u64 {
    let (mut d, brw) = a.overflowing_sub(b);
    if brw {
        d = d.wrapping_add(GL_P);
    }
    d
}

fn fold_raw(a: &[u64], b: &[u64], r: u64, out: &mut [u64]) -> f64 {
    let r = black_box(r);
    let t = cpu_now();
    for i in 0..out.len() {
        out[i] = raw_add(a[i], raw_mul(r, raw_sub(b[i], a[i])));
    }
    let e = cpu_now() - t;
    black_box(&out[0]);
    e
}

// ---------------------------------------------------------------------------

fn median(xs: &mut Vec<f64>) -> f64 {
    xs.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

/// Current clock of the core we are pinned to, so G op/s can be read as
/// cycles/op. Under a laptop's power limits this moves a lot; without it the
/// absolute rates are uninterpretable.
fn cur_freq() -> String {
    let cpu = unsafe { sched_getcpu() };
    let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
    let f = std::fs::read_to_string(&p)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "?".into());
    format!("cpu{cpu}={f}")
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|_| "?".into())
}

/// Exact a*b mod p reference, independent of both arms.
fn ref_mulmod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % (GL_P as u128)) as u64
}

fn correctness_gate() -> (usize, usize) {
    let mut rng = test_rng();
    let mut bad_ark = 0usize;
    let mut bad_raw = 0usize;
    // random + adversarial (near-modulus, values that force the CIOS carry)
    let mut cases: Vec<(u64, u64)> = Vec::new();
    for _ in 0..200_000 {
        let x = B::rand(&mut rng).into_bigint().0[0];
        let y = B::rand(&mut rng).into_bigint().0[0];
        cases.push((x, y));
    }
    for d in 0..64u64 {
        for e in 0..64u64 {
            cases.push((GL_P - 1 - d, GL_P - 1 - e));
            cases.push((GL_P - 1 - d, e));
            cases.push(((1u64 << 32) + d, GL_P - 1 - e));
        }
    }
    for &(x, y) in &cases {
        let want = ref_mulmod(x, y);
        let got_ark = (B::from(x) * B::from(y)).into_bigint().0[0];
        if got_ark != want {
            if bad_ark < 3 {
                eprintln!("  ark-ff MISMATCH: {x} * {y} = {got_ark}, want {want}");
            }
            bad_ark += 1;
        }
        if raw_mul(x, y) != want {
            if bad_raw < 3 {
                eprintln!("  raw MISMATCH: {x} * {y} = {}, want {want}", raw_mul(x, y));
            }
            bad_raw += 1;
        }
    }
    (bad_ark, bad_raw)
}

fn main() {
    let total_ops: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(96_000_000);
    let reps: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    println!(
        "host={} load_start=[{}] total_ops_per_cell={} reps={}",
        std::fs::read_to_string("/proc/sys/kernel/hostname")
            .unwrap_or_default()
            .trim(),
        loadavg(),
        total_ops,
        reps
    );
    println!(
        "affinity: {}",
        std::fs::read_to_string("/proc/self/status")
            .unwrap_or_default()
            .lines()
            .find(|l| l.starts_with("Cpus_allowed_list"))
            .unwrap_or("?")
            .trim()
    );

    // ZKML_FC_QUICK=1: just the mul cells, no fold and no correctness gate, so
    // this binary can be round-robined against the gcc/clang C binaries inside
    // one contention window (rates measured in separate runs minutes apart are
    // not comparable on a laptop whose clock and load are both moving).
    let quick = zkml_proto::runtime::flag("ZKML_FC_QUICK");
    // ZKML_FC_FOLDONLY=1: just the streaming fold. Used by fold_scale.sh, which
    // runs K pinned copies at once: a single core is ALU-bound on this kernel,
    // but the production prover runs ~all cores, and at that point the FASTER
    // arm can hit the DRAM roof first and give the slower one back its deficit.
    // The lever is only real if it survives that.
    let fold_only = zkml_proto::runtime::flag("ZKML_FC_FOLDONLY");

    // --- the compile-time facts that decide which ark-ff code path runs ---
    use ark_ff::MontConfig;
    println!("\n== ark-ff backend flags for Goldilocks p = 2^64-2^32+1 ==");
    println!(
        "  MODULUS_HAS_SPARE_BIT      = {}   (p's MSB is set, so NO spare bit)",
        <GoldilocksConfig as MontConfig<1>>::MODULUS_HAS_SPARE_BIT
    );
    println!(
        "  CAN_USE_NO_CARRY_MUL_OPT   = {}   (requires a spare bit -> gnark no-carry CIOS is OFF)",
        <GoldilocksConfig as MontConfig<1>>::CAN_USE_NO_CARRY_MUL_OPT
    );
    println!(
        "  CAN_USE_NO_CARRY_SQUARE_OPT= {}",
        <GoldilocksConfig as MontConfig<1>>::CAN_USE_NO_CARRY_SQUARE_OPT
    );
    // NB the code that runs is the one #[derive(MontConfig)] GENERATES
    // (ark-ff-macros-0.6.0/src/montgomery/mul.rs), not the default in
    // montgomery_backend.rs. The generated one ends in
    // __subtract_modulus_with_carry, which is correct -- see the gate below.
    println!("  => mul_assign takes full-carry CIOS + subtract_modulus_with_carry;");
    println!("     the gnark no-carry path is unavailable for ANY 64-bit prime with the MSB set.");

    if !quick && !fold_only {
        println!("\n== differential correctness gate (ark-ff and raw vs exact u128 reference) ==");
        let (bad_ark, bad_raw) = correctness_gate();
        println!("  ark-ff mismatches = {bad_ark}");
        println!("  raw    mismatches = {bad_raw}");
        assert_eq!(bad_raw, 0, "the raw arm is not computing the field");
        assert_eq!(bad_ark, 0, "ark-ff disagrees with the exact reference");
    }

    let mut rng = test_rng();
    let m_ark = B::rand(&mut rng);
    let c_ark = B::rand(&mut rng);
    let m_raw = m_ark.into_bigint().0[0];
    let c_raw = c_ark.into_bigint().0[0];

    macro_rules! seeds {
        ($w:expr) => {{
            let mut sa = [B::from(0u64); $w];
            let mut sr = [0u64; $w];
            for i in 0..$w {
                let x = B::rand(&mut rng);
                sa[i] = x;
                sr[i] = x.into_bigint().0[0];
            }
            (sa, sr)
        }};
    }
    let (sa1, sr1) = seeds!(1);
    let (sa4, sr4) = seeds!(4);
    let (sa8, sr8) = seeds!(8);

    // cell key -> per-rep G op/s samples
    let mut res: std::collections::BTreeMap<(&'static str, usize, &'static str), Vec<f64>> =
        Default::default();
    let mut sinks: u64 = 0;

    println!("\n== interleaved matrix (per-rep CSV; ratio is the deliverable) ==");
    println!("FIELDCSV,rep,arm,op,ilp,ops,secs,Gops");
    for rep in 0..(if fold_only { 0 } else { reps }) {
        macro_rules! run {
            ($arm:expr, $op:expr, $w:expr, $call:expr) => {{
                let iters = total_ops / $w as u64;
                let (e, s) = $call(iters);
                sinks ^= s;
                let ops = iters * $w as u64;
                let g = ops as f64 / e / 1e9;
                println!(
                    "FIELDCSV,{rep},{},{},{},{ops},{e:.6},{g:.5}",
                    $arm, $op, $w
                );
                res.entry(($arm, $w, $op)).or_default().push(g);
            }};
        }
        // strict A/B/A/B interleave: for each (op, ilp) the arms are adjacent.
        run!("ark", "mul", 1, |it| cell_ark_mul::<1>(it, &sa1, m_ark));
        run!("raw", "mul", 1, |it| cell_raw_mul::<1>(it, &sr1, m_raw));
        run!("arkrt", "mul", 1, |it| cell_ark_roundtrip::<1>(it, &sr1, m_ark));

        run!("ark", "mul", 4, |it| cell_ark_mul::<4>(it, &sa4, m_ark));
        run!("raw", "mul", 4, |it| cell_raw_mul::<4>(it, &sr4, m_raw));
        run!("arkrt", "mul", 4, |it| cell_ark_roundtrip::<4>(it, &sr4, m_ark));

        run!("ark", "mul", 8, |it| cell_ark_mul::<8>(it, &sa8, m_ark));
        run!("raw", "mul", 8, |it| cell_raw_mul::<8>(it, &sr8, m_raw));
        run!("arkrt", "mul", 8, |it| cell_ark_roundtrip::<8>(it, &sr8, m_ark));

        if quick {
            continue;
        }
        run!("ark", "mac", 1, |it| cell_ark_mac::<1>(it, &sa1, m_ark, c_ark));
        run!("raw", "mac", 1, |it| cell_raw_mac::<1>(it, &sr1, m_raw, c_raw));

        run!("ark", "mac", 4, |it| cell_ark_mac::<4>(it, &sa4, m_ark, c_ark));
        run!("raw", "mac", 4, |it| cell_raw_mac::<4>(it, &sr4, m_raw, c_raw));

        run!("ark", "mac", 8, |it| cell_ark_mac::<8>(it, &sa8, m_ark, c_ark));
        run!("raw", "mac", 8, |it| cell_raw_mac::<8>(it, &sr8, m_raw, c_raw));
    }
    println!("(sink={sinks})");

    // Under background load, the BEST rate (= least CPU time) is the cleanest
    // estimator of the uncontended rate; the median is reported beside it so a
    // reader can see how much contention moved things.
    println!("\n== G op/s: best (median) over {reps} reps, thread-CPU clock ==");
    println!("| op | ILP | ark-ff Fp64 | raw u64 (the C arm) | ark-ff + Mont round-trip | raw / ark (best) |");
    println!("|---|---|---|---|---|---|");
    for op in if fold_only { [].as_slice() } else { ["mul", "mac"].as_slice() } {
        let op = *op;
        for w in [1usize, 4, 8] {
            let get = |arm: &'static str| -> Option<(f64, f64)> {
                res.get(&(arm, w, op)).map(|v| {
                    let mut v2 = v.clone();
                    let med = median(&mut v2);
                    (v2[v2.len() - 1], med)
                })
            };
            let (Some(a), Some(r)) = (get("ark"), get("raw")) else {
                continue;
            };
            let rt = get("arkrt");
            println!(
                "| {op} | {w} | {:.4} ({:.4}) | {:.4} ({:.4}) | {} | **{:.2}x** |",
                a.0,
                a.1,
                r.0,
                r.1,
                rt.map(|x| format!("{:.4} ({:.4})", x.0, x.1))
                    .unwrap_or_else(|| "-".into()),
                r.0 / a.0
            );
        }
    }

    if quick {
        println!("\ncore freq now: {} kHz", cur_freq());
        println!("load_end=[{}]", loadavg());
        return;
    }

    // ---- array-walking fold: the shape the prover actually runs ----
    // A register-resident microbenchmark measures the ALU gap; a sumcheck fold
    // streams three arrays, so it measures how much of that gap survives once
    // the loop is also moving 24 B/element. Sweeping L1 -> L2 -> DRAM brackets
    // the honest lever.
    let big: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 22);
    println!("\n== sumcheck fold out[i] = a[i] + r*(b[i]-a[i]) ==");
    println!("| n | working set | ark-ff G elem/s (GB/s) | raw u64 G elem/s (GB/s) | raw / ark |");
    println!("|---|---|---|---|---|");
    let sizes: Vec<usize> = if fold_only {
        vec![big]
    } else {
        vec![1usize << 9, 1 << 15, big]
    };
    for &n in &sizes {
        let av: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let bv: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let ar: Vec<u64> = av.iter().map(|x| x.into_bigint().0[0]).collect();
        let br: Vec<u64> = bv.iter().map(|x| x.into_bigint().0[0]).collect();
        let mut oa: Vec<B> = vec![B::from(0u64); n];
        let mut or_: Vec<u64> = vec![0u64; n];
        let rr = B::rand(&mut rng);
        let rr_raw = rr.into_bigint().0[0];
        // small n: repeat the pass so each timed window is not clock-resolution bound
        let passes = ((1usize << 22) / n).max(1);
        let (mut fa, mut fr) = (Vec::new(), Vec::new());
        for rep in 0..reps {
            let mut ea = 0.0;
            let mut er = 0.0;
            for _ in 0..passes {
                ea += fold_ark(&av, &bv, rr, &mut oa);
            }
            for _ in 0..passes {
                er += fold_raw(&ar, &br, rr_raw, &mut or_);
            }
            let tot = (n * passes) as f64;
            println!(
                "FOLDCSV,{rep},{n},{passes},{ea:.6},{er:.6},{:.4},{:.4}",
                tot / ea / 1e9,
                tot / er / 1e9
            );
            fa.push(tot / ea / 1e9);
            fr.push(tot / er / 1e9);
        }
        fa.sort_by(|p, q| p.partial_cmp(q).unwrap());
        fr.sort_by(|p, q| p.partial_cmp(q).unwrap());
        let (ba, br_) = (fa[fa.len() - 1], fr[fr.len() - 1]);
        let mismatch = (0..n).filter(|&i| oa[i].into_bigint().0[0] != or_[i]).count();
        assert_eq!(mismatch, 0, "fold arms disagree at n={n}");
        // 24 B moved per element (two reads + one write); this is what decides
        // whether the arm is ALU-bound or already at the memory roof.
        println!(
            "| {n} | {} KiB | {ba:.4} ({:.1} GB/s) | {br_:.4} ({:.1} GB/s) | **{:.2}x** |",
            n * 24 / 1024,
            ba * 24.0,
            br_ * 24.0,
            br_ / ba
        );
    }

    println!("\ncore freq now: {} kHz", cur_freq());
    println!("load_end=[{}]", loadavg());
}
