//! **v2 go/no-go**: LogUp-GKR (`logup_ftree`) against the COMMITTED-helper
//! LogUp (`logup`) on the identical lookup instance.
//!
//! The two arms take the same witness and the same table and prove the same
//! statement. The ONLY difference is how `Σ 1/(α − w_i)` is discharged:
//!
//! * `committed` — materialise `h_i = 1/(α − w_i)`, Ligero-commit it as two
//!   base columns, two sum-checks, five openings. This is the architecture
//!   every previous costing in this repo measured.
//! * `ftree` — a fraction-addition tree proven by GKR, one sum-check per layer.
//!   No helper, no helper commitment, no helper openings.
//!
//! ```text
//! CARGO_TARGET_DIR=... cargo run --release --bin ftree_bench -- ab   20 3
//! CARGO_TARGET_DIR=... cargo run --release --bin ftree_bench -- scale 20 24 3
//! CARGO_TARGET_DIR=... cargo run --release --bin ftree_bench -- leaves 22
//! ```
//!
//! Arms ALTERNATE within a rep so machine drift (this laptop runs several
//! agents at once) hits both equally; the loadavg is printed per rep and the
//! MINIMUM over reps is the figure to quote.
//!
//! # BOX RUNBOOK — the ftree layer sum-check on device
//!
//! Copy-paste, in order. `sm_120` is the RTX PRO 6000 box; use the arch of the
//! card in front of you (`gpu_dispatch::provenance_line()` prints what the
//! binary was built for, and the bench prints it at the end).
//!
//! ```text
//! # 0. PRE-FLIGHT — the container's limits, not the host's (cost a session, 3x)
//! cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max; nvidia-smi --query-gpu=name,memory.total --format=csv
//!
//! export CARGO_TARGET_DIR="$PWD/target/ftgpu"
//! export ZKML_CUDA_ARCH=sm_120          # sm_120 needs CUDA >= 12.8
//!
//! # 1. CORRECTNESS FIRST. Bit-exactness against the CPU arm, on silicon, and
//! #    the census assert that the device actually fired. --test-threads=1:
//! #    the GPU suite is multithread-unsafe.
//! cargo test --release --features cuda_kernels --lib \
//!   the_device_arm_is_bit_identical_to_the_cpu_arm -- --ignored --test-threads=1 --nocapture
//!
//! # 2. THE RATE. Both arms, alternating, 2^20 / 2^22 / 2^24.
//! cargo run --release --features cuda_kernels --bin ftree_bench -- gpu 20 20 3
//! cargo run --release --features cuda_kernels --bin ftree_bench -- gpu 22 22 3
//! cargo run --release --features cuda_kernels --bin ftree_bench -- gpu 24 24 3
//!
//! # 3. THE LEAF SPLIT at the top size, so `arg.ftree.gkr` can be separated
//! #    from the (still CPU) `arg.ftree.build` the device arm does not touch.
//! ZKML_FTREE_GPU=1 cargo run --release --features cuda_kernels --bin ftree_bench -- leaves 24
//! cargo run --release --features cuda_kernels --bin ftree_bench -- leaves 24   # CPU baseline
//! ```
//!
//! **Read the census block the `gpu` mode prints last.** `arg.ftree.gkr` must
//! show `device` = `reps · (n_vars − 13)` — the witness side's layers of width
//! ≥ 2^13, and nothing from the table side, whose 2^12 entries never clear the
//! threshold. Any `launch_failed` (arch mismatch) or `kernel_absent` (built
//! without `--features cuda_kernels`) means the "gpu" column is a CPU
//! measurement, which is exactly how the 2026-08-17 box session was lost.
//!
//! # BOX RUNBOOK — the SPECIALISED tree and the FUSED layer kernel
//!
//! This is the arm the 2026-08-26 re-open produced. The old two-context arm
//! above measured **0.937× at 2^24** — it lost to 22 CPU threads — so the
//! question the box is answering is "does the fused kernel win at all", and the
//! CPU number it has to beat is now 2.2× the bare `prove3_ext` floor, not 6.6×.
//!
//! ```text
//! cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
//! nvidia-smi --query-gpu=name,memory.total --format=csv
//! export CARGO_TARGET_DIR="$PWD/target/ftree2"
//! export ZKML_CUDA_ARCH=sm_120          # sm_120 needs CUDA >= 12.8
//!
//! # 1. CORRECTNESS FIRST — bit-exactness on silicon plus the census assert
//! #    that the kernel actually fired. --test-threads=1: the GPU suite is
//! #    multithread-unsafe.
//! cargo test --release --features cuda_kernels --lib \
//!   the_spec_device_arm_is_bit_identical_to_the_cpu_arm -- --ignored --test-threads=1 --nocapture
//!
//! # 2. THE RATE, host spec tree vs fused kernel, floor in the loop.
//! cargo run --release --features cuda_kernels --bin ftree_bench -- fused 22 22 4
//! cargo run --release --features cuda_kernels --bin ftree_bench -- fused 24 24 3
//!
//! # 3. THE LEAF SPLIT, so arg.ftree.gkr separates from the (still host) build.
//! cargo run --release --features cuda_kernels --bin ftree_bench -- specleaves 24
//!
//! # 4. THE CPU REFERENCE ON THE SAME BOX — the ratio that transfers.
//! cargo run --release --bin ftree_bench -- spec 24 24 4
//! ```
//!
//! Read the `arg.ftree.fused` census block: `device` must be
//! `2 · reps · (n_vars − 13)` (both arms of each rep are proved, witness side
//! only — the 2^12 table side never clears the threshold). `kernel_absent`
//! means the binary was built without `--features cuda_kernels`;
//! `launch_failed` means an arch mismatch. Either way the "fused" column is a
//! CPU measurement.
//!
//! **Memory, fused arm.** ONE context: `cur` at full layer length, `nxt` at
//! half, four operands (two on the witness bottom layer) plus a half-length
//! weight buffer — 6.5 layer-lengths against the two-context arm's 12
//! full-length, never-shrinking buffers. A 2^24 bottom layer wants ~0.9 GiB
//! device-side instead of ~1.6.
//!
//! **Memory.** The device arm holds TWO `Sc3Ctx` — twelve non-shrinking
//! full-length buffers — so the 2^24 bottom layer wants ~1.6 GiB device-side on
//! top of the host tree's ~1 GiB. If 2^24 OOMs, raise `min_width`
//! (`... -- gpu 24 24 3 65536`) rather than dropping the size: it only trades
//! `D` down from 0.99951 to 0.99609.

use std::time::{Duration, Instant};
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::logup;
use zkml_proto::logup_ftree;
use zkml_proto::profile;
use zkml_proto::transcript::Transcript;

/// Table size. The live wide-exp site's lookup tables total 4160 entries
/// (`WIDE_EXP_COSTING.md` §4) — 2^12 is the nearest power of two and the
/// closest honest stand-in. The fraction tree's cost is data-INDEPENDENT (it
/// visits every leaf exactly once per layer whatever the values are), so the
/// witness distribution moves only `multiplicities`' hash map, not the rate.
const LOG_TABLE: usize = 12;

fn table(log_n: usize) -> Vec<B> {
    (0..1u64 << log_n).map(B::from).collect()
}

/// A witness over `table` with a skewed (Zipf-ish) hit distribution, which is
/// what a digit column of a softmax exponent actually looks like.
fn witness(log_n: usize, table: &[B]) -> Vec<B> {
    let mut st = 0x243F_6A88_85A3_08D3u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    (0..1usize << log_n)
        .map(|_| {
            let r = next();
            // 3/4 of the mass in the bottom eighth of the table.
            let i = if r & 3 == 0 {
                (r >> 8) as usize % table.len()
            } else {
                (r >> 8) as usize % (table.len() / 8).max(1)
            };
            table[i]
        })
        .collect()
}

fn loadavg() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(f64::NAN)
}

/// First 8 bytes of an FS digest, hex — enough to read a mismatch off the CSV.
fn hex16(d: &[u8; 32]) -> String {
    d[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn ns_per(d: Duration, n: usize) -> f64 {
    d.as_secs_f64() * 1e9 / n as f64
}

struct Rep {
    prove: Duration,
    verify: Duration,
    /// Bytes of the arm's non-PCS proof payload — the part that scales with the
    /// argument, not with the Ligero query budget.
    core_bytes: usize,
    /// **The PCS openings, which `core_bytes` deliberately EXCLUDES**, split
    /// per-instance (`w_at_proof`) from shareable (`m_at_proof`): a deployment
    /// that proves ONE table against MANY witness instances pays the first per
    /// instance and the second once per α-group.
    ///
    /// Reported because this split is where a wire estimate goes wrong by two
    /// orders of magnitude. The openings are `Θ(FTREE_QUERIES·√N)` and the core
    /// is `Θ(log N)` — so "core proof" is emphatically not "proof", and the
    /// module doc's per-instance figure is the former.
    w_open_bytes: usize,
    m_open_bytes: usize,
}

fn run_ftree(w: &[B], t: &[B], n_vars: usize) -> Rep {
    let t0 = Instant::now();
    let p = logup_ftree::prove_ftree_lookup(w, t, &mut Transcript::new(b"bench")).expect("prove");
    let prove = t0.elapsed();
    let t1 = Instant::now();
    assert!(
        logup_ftree::verify_ftree_lookup(t, n_vars, &mut Transcript::new(b"bench"), &p),
        "ftree arm must VERIFY — a bench that measures a rejected proof measures nothing"
    );
    let verify = t1.elapsed();
    // 2 roots + per layer (4 finals + 4 round-poly evals per round), in E = 16 B.
    let side = |s: &logup_ftree::FTreeSideProof| {
        32 + s.layers.iter().map(|l| 64 + 64 * l.sc.round_polys.len()).sum::<usize>()
    };
    Rep {
        prove,
        verify,
        core_bytes: side(&p.wit) + side(&p.tab),
        w_open_bytes: p.w_at_proof.proof_bytes(),
        m_open_bytes: p.m_at_proof.proof_bytes(),
    }
}

fn run_committed(w: &[B], t: &[B], n_vars: usize) -> Rep {
    let t0 = Instant::now();
    let p = logup::prove_committed_lookup(w, t, &mut Transcript::new(b"bench")).expect("prove");
    let prove = t0.elapsed();
    let t1 = Instant::now();
    assert!(
        logup::verify_committed_lookup(t, n_vars, &mut Transcript::new(b"bench"), &p),
        "committed arm must VERIFY"
    );
    let verify = t1.elapsed();
    // multiplicities (u64 each) + two sum-checks + the opened values.
    let core_bytes = 8 * p.multiplicities.len()
        + 48 * p.sc_a.round_polys.len()
        + 64 * p.sc_b.round_polys.len()
        + 5 * 16;
    // The committed arm's helper columns are opened by `logup.rs`'s own path, not
    // through an `FTreeLookupProof`; this arm is not what the wire question is
    // about, so its opening bytes are left unattributed rather than guessed.
    Rep { prove, verify, core_bytes, w_open_bytes: 0, m_open_bytes: 0 }
}

fn ab(n_vars: usize, reps: usize) {
    let t = table(LOG_TABLE);
    let w = witness(n_vars, &t);
    let n = w.len();
    println!("# A/B, same witness + same table, arms alternating within each rep");
    println!("# n_vars={n_vars} N={n} log_table={LOG_TABLE} threads={}", rayon::current_num_threads());
    println!("rep,load,arm,prove_ms,verify_ms,prove_ns_per_elem,verify_ns_per_elem,core_bytes");
    let mut best = [Duration::MAX; 2];
    let mut bestv = [Duration::MAX; 2];
    for rep in 0..reps {
        // Alternate the ORDER too, so a warm cache does not always favour one.
        let first_is_ftree = rep % 2 == 0;
        let order: [&str; 2] = if first_is_ftree { ["ftree", "committed"] } else { ["committed", "ftree"] };
        for arm in order {
            let load = loadavg();
            let r = if arm == "ftree" { run_ftree(&w, &t, n_vars) } else { run_committed(&w, &t, n_vars) };
            let i = usize::from(arm == "committed");
            best[i] = best[i].min(r.prove);
            bestv[i] = bestv[i].min(r.verify);
            println!(
                "{rep},{load:.2},{arm},{:.1},{:.1},{:.2},{:.2},{}",
                r.prove.as_secs_f64() * 1e3,
                r.verify.as_secs_f64() * 1e3,
                ns_per(r.prove, n),
                ns_per(r.verify, n),
                r.core_bytes
            );
        }
    }
    println!(
        "# MIN ftree prove {:.2} ns/elem  committed prove {:.2} ns/elem  ratio {:.3}x",
        ns_per(best[0], n),
        ns_per(best[1], n),
        best[1].as_secs_f64() / best[0].as_secs_f64()
    );
    println!(
        "# MIN ftree verify {:.2} ns/elem  committed verify {:.2} ns/elem  ratio {:.3}x",
        ns_per(bestv[0], n),
        ns_per(bestv[1], n),
        bestv[1].as_secs_f64() / bestv[0].as_secs_f64()
    );
}

fn scale(lo: usize, hi: usize, reps: usize) {
    let t = table(LOG_TABLE);
    println!("# scaling, ftree arm only (the committed arm's 2^24 run needs ~4x this one's RAM)");
    println!("# log_table={LOG_TABLE} threads={}", rayon::current_num_threads());
    println!("n_vars,N,load,min_prove_ms,min_prove_ns_per_elem,min_verify_ms,core_bytes");
    for n_vars in lo..=hi {
        let w = witness(n_vars, &t);
        let n = w.len();
        let (mut bp, mut bv, mut cb) = (Duration::MAX, Duration::MAX, 0);
        let load = loadavg();
        for _ in 0..reps {
            let r = run_ftree(&w, &t, n_vars);
            bp = bp.min(r.prove);
            bv = bv.min(r.verify);
            cb = r.core_bytes;
        }
        println!(
            "{n_vars},{n},{load:.2},{:.1},{:.2},{:.1},{cb}",
            bp.as_secs_f64() * 1e3,
            ns_per(bp, n),
            bv.as_secs_f64() * 1e3
        );
    }
}

/// The leaf split the projection needs: tree build, per-layer sum-checks,
/// multiplicity commit, witness commit, final opens.
fn leaves(n_vars: usize, log_table: usize) {
    let t = table(log_table);
    let w = witness(n_vars, &t);
    let n = w.len();
    // One untimed warm-up so allocator/page-fault cost does not land on a leaf.
    let _ = run_ftree(&w, &t, n_vars);
    profile::set_enabled(true);
    profile::reset();
    let t0 = Instant::now();
    let r = run_ftree(&w, &t, n_vars);
    let wall = t0.elapsed();
    profile::set_enabled(false);
    println!("# leaf split, ftree arm, n_vars={n_vars} log_table={log_table} N={n} load={:.2}", loadavg());
    println!("# wall(prove+verify)={:.1} ms  prove={:.1} ms", wall.as_secs_f64() * 1e3, r.prove.as_secs_f64() * 1e3);
    println!("leaf,ms,ns_per_elem,pct_of_prove,calls");
    let mut rows = profile::report();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut keyed = Duration::ZERO;
    for (k, d, c) in &rows {
        if !k.starts_with("arg.ftree") {
            continue;
        }
        keyed += *d;
        println!(
            "{k},{:.1},{:.2},{:.1},{c}",
            d.as_secs_f64() * 1e3,
            ns_per(*d, n),
            100.0 * d.as_secs_f64() / r.prove.as_secs_f64()
        );
    }
    let resid = r.prove.saturating_sub(keyed);
    println!(
        "RESIDUE(prove - keyed),{:.1},{:.2},{:.1},-",
        resid.as_secs_f64() * 1e3,
        ns_per(resid, n),
        100.0 * resid.as_secs_f64() / r.prove.as_secs_f64()
    );
    // The floor, in THIS process seconds after the split, so `arg.ftree.gkr`
    // can be read as a multiple of it whatever the machine was doing.
    let d = floor_once(n_vars);
    println!("FLOOR(prove3_ext),{:.1},{:.2},-,-", d.as_secs_f64() * 1e3, ns_per(d, n));
}

/// Two reference points on the SAME machine in the SAME session, so my
/// `arg.ftree.gkr` rate can be read as a multiple of something known:
///
/// * `sumcheck3` — one bare `prove3_ext` over 2^n. It visits the same ~2^n
///   pairs in total that the whole fraction tree does (Σ_k (2^k − 1) ≈ 2^n),
///   over THREE arrays instead of five and with a plain product instead of the
///   GKR layer composition. It is the floor the tree cannot beat.
/// * `reveal` — `absorb_u64s` over 2^n u64s: what `stark::wide_exp_ext` pays per
///   element today, minus the sum-check the reveal path also runs.
fn floor(n_vars: usize, reps: usize) {
    use zkml_proto::goldilocks::{lift, Goldilocks2 as E};
    use zkml_proto::sumcheck_ext::prove3_ext;
    let n = 1usize << n_vars;
    let mk = |s: u64| -> Vec<E> {
        (0..n as u64).map(|i| lift(B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s))).collect()
    };
    let (f, g, h) = (mk(1), mk(2), mk(3));
    let deltas: Vec<u64> = (0..n as u64).collect();
    println!("# floor references, n_vars={n_vars} N={n} threads={}", rayon::current_num_threads());
    println!("rep,load,what,ms,ns_per_elem");
    let (mut bsc, mut brv) = (Duration::MAX, Duration::MAX);
    for rep in 0..reps {
        let load = loadavg();
        let t0 = Instant::now();
        let out = prove3_ext(&f, &g, &h, &mut Transcript::new(b"bench"));
        let d = t0.elapsed();
        std::hint::black_box(out.0);
        bsc = bsc.min(d);
        println!("{rep},{load:.2},sumcheck3_ext,{:.1},{:.2}", d.as_secs_f64() * 1e3, ns_per(d, n));

        let mut tr = Transcript::new(b"bench");
        let t1 = Instant::now();
        tr.absorb_u64s(&deltas);
        let d = t1.elapsed();
        std::hint::black_box(tr.digest());
        brv = brv.min(d);
        println!("{rep},{load:.2},reveal_absorb_u64s,{:.1},{:.2}", d.as_secs_f64() * 1e3, ns_per(d, n));
    }
    println!("# MIN sumcheck3_ext {:.2} ns/elem   reveal_absorb {:.2} ns/elem", ns_per(bsc, n), ns_per(brv, n));
}

/// **The one-shot table.** `WIDE_EXP_COSTING.md` §4 rules out a single
/// `ExpTable[delta]` lookup — support 2^23..2^25 — because "the table's
/// multiplicity vector travels in the proof, so a 2^24 table = 134 MB per
/// instance". That is true of `logup.rs`, where `multiplicities: Vec<u64>` is
/// REVEALED. LogUp-GKR COMMITS it, so the 134 MB never leaves the prover, and
/// the 20-slot digit decomposition that exists only to keep the table at 4160
/// entries may not be needed at all.
///
/// This mode prices that: a witness of 2^`n` against a table of 2^`t`.
fn bigtable(n_vars: usize, log_table: usize, reps: usize) {
    let t = table(log_table);
    let w = witness(n_vars, &t);
    let n = w.len();
    println!("# one-shot table: witness 2^{n_vars} against a 2^{log_table}-entry table");
    println!("# threads={}", rayon::current_num_threads());
    println!("rep,load,prove_ms,prove_ns_per_elem,verify_ms,core_bytes,w_open_bytes,m_open_bytes,total_bytes");
    let mut best = Duration::MAX;
    let mut last = (0usize, 0usize, 0usize);
    for rep in 0..reps {
        let load = loadavg();
        let r = run_ftree(&w, &t, n_vars);
        best = best.min(r.prove);
        last = (r.core_bytes, r.w_open_bytes, r.m_open_bytes);
        println!(
            "{rep},{load:.2},{:.1},{:.2},{:.1},{},{},{},{}",
            r.prove.as_secs_f64() * 1e3,
            ns_per(r.prove, n),
            r.verify.as_secs_f64() * 1e3,
            r.core_bytes,
            r.w_open_bytes,
            r.m_open_bytes,
            r.core_bytes + r.w_open_bytes + r.m_open_bytes,
        );
    }
    println!("# MIN {:.2} ns per WITNESS element (table side included)", ns_per(best, n));
    // THE WIRE SPLIT, which is the number a deployment estimate needs: with ONE
    // table shared across many witness instances, `m_open_bytes` is paid once per
    // α-group and everything else is paid per instance.
    let (core, wo, mo) = last;
    println!(
        "# WIRE per instance = core {core} B + w_open {wo} B = {} B ({:.4} B/element); \
         SHAREABLE per α-group = m_open {mo} B",
        core + wo,
        (core + wo) as f64 / n as f64,
    );
}

/// **THE BOX MODE.** CPU layer arm vs DEVICE layer arm on the identical
/// instance, ALTERNATING within each rep so machine drift hits both equally.
/// The arm is passed explicitly rather than through the environment, so ONE
/// process measures both and there is no ordering hazard between them.
///
/// Prints `D`, the fraction of layer work the threshold actually sent to the
/// device, next to every row: the speedup on the whole `arg.ftree.gkr` leaf is
/// bounded by it, since an infinitely fast device still pays the held-back top
/// layers and the (CPU) tree build.
fn gpu(lo: usize, hi: usize, reps: usize, min_width: usize) {
    use zkml_proto::logup_ftree::{FTreeArm, FTreeGpu};
    let t = table(LOG_TABLE);
    let cpu = FTreeGpu::OFF;
    let dev = FTreeGpu { arm: FTreeArm::Device, min_width };
    println!("# ftree layer sum-check: CPU arm vs DEVICE arm, arms alternating within each rep");
    println!(
        "# log_table={LOG_TABLE} min_width={min_width} threads={}",
        rayon::current_num_threads()
    );
    println!("n_vars,N,D_layer_work_on_device,load,arm,prove_ms,prove_ns_per_elem,verify_ms");
    for n_vars in lo..=hi {
        let w = witness(n_vars, &t);
        let n = w.len();
        let work = |l: usize, h: usize| (l..h).map(|k| (1u64 << k) - 1).sum::<u64>() as f64;
        let lo_k = (0..n_vars).find(|&k| dev.dispatches(k)).unwrap_or(n_vars);
        let d_frac = work(lo_k, n_vars) / work(0, n_vars);
        let mut best = [Duration::MAX; 2];
        for rep in 0..reps {
            let order: [(&str, FTreeGpu); 2] =
                if rep % 2 == 0 { [("cpu", cpu), ("gpu", dev)] } else { [("gpu", dev), ("cpu", cpu)] };
            for (name, arm) in order {
                let load = loadavg();
                let t0 = Instant::now();
                let p =
                    logup_ftree::prove_ftree_lookup_arm(&w, &t, &mut Transcript::new(b"bench"), arm)
                        .expect("prove");
                let prove = t0.elapsed();
                let t1 = Instant::now();
                assert!(
                    logup_ftree::verify_ftree_lookup(&t, n_vars, &mut Transcript::new(b"bench"), &p),
                    "{name} arm must VERIFY — a bench that measures a rejected proof measures \
                     nothing"
                );
                let verify = t1.elapsed();
                best[usize::from(name == "gpu")] =
                    best[usize::from(name == "gpu")].min(prove);
                println!(
                    "{n_vars},{n},{d_frac:.5},{load:.2},{name},{:.1},{:.2},{:.1}",
                    prove.as_secs_f64() * 1e3,
                    ns_per(prove, n),
                    verify.as_secs_f64() * 1e3
                );
            }
        }
        println!(
            "# n_vars={n_vars} MIN cpu {:.2} ns/elem  gpu {:.2} ns/elem  whole-prove speedup {:.3}x",
            ns_per(best[0], n),
            ns_per(best[1], n),
            best[0].as_secs_f64() / best[1].as_secs_f64()
        );
    }
    // The DENOMINATOR. `device` must equal the number of dispatched layers; any
    // `not_resident` / `launch_failed` / `kernel_absent` means the "gpu" column
    // above is partly or wholly a CPU measurement.
    zkml_proto::gpu_dispatch::print_report("ftree layer dispatch");
}

/// **THE SPEC ARM.** The arkworks-Montgomery tree against the canonical-limb
/// tree, ALTERNATING within each rep in ONE process, so laptop contention hits
/// both equally and the ratio survives it. Same instance, same transcript
/// label; the arms are bit-identical by construction and
/// `the_spec_arm_is_bit_identical_to_the_cpu_arm` pins that, so any difference
/// printed here is time and nothing else.
/// A bare `prove3_ext` over 2^n — the floor the tree cannot beat, timed INSIDE
/// the alternation. This laptop runs several agents at once and its loadavg
/// moved 4.8 → 8.0 mid-session, which inflated every absolute by ~1.6×; the
/// ratio to a reference measured seconds apart on the same cores is the only
/// figure that survives that, and quoting one measured in another process is
/// how a 1.6× machine artefact gets written down as an implementation win.
fn floor_once(n_vars: usize) -> Duration {
    use zkml_proto::goldilocks::{lift, Goldilocks2 as E};
    use zkml_proto::sumcheck_ext::prove3_ext;
    let n = 1usize << n_vars;
    let mk = |s: u64| -> Vec<E> {
        (0..n as u64).map(|i| lift(B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s))).collect()
    };
    let (f, g, h) = (mk(1), mk(2), mk(3));
    let t0 = Instant::now();
    let out = prove3_ext(&f, &g, &h, &mut Transcript::new(b"bench"));
    let d = t0.elapsed();
    std::hint::black_box(out.0);
    d
}

fn spec(lo: usize, hi: usize, reps: usize, log_table: usize) {
    use zkml_proto::logup_ftree::{FTreeArm, FTreeGpu};
    let t = table(log_table);
    let ark = FTreeGpu::OFF;
    let spc = FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX };
    println!("# ftree: ARKWORKS arm vs SPEC arm vs the bare prove3_ext FLOOR, alternating");
    println!("# log_table={log_table} threads={}", rayon::current_num_threads());
    println!("n_vars,N,load,arm,prove_ms,prove_ns_per_leaf,verify_ms,fs_digest16");
    for n_vars in lo..=hi {
        let w = witness(n_vars, &t);
        let n = w.len();
        let mut best = [Duration::MAX; 3];
        // THE BIT-IDENTITY CHECK AT BENCH SCALE. The unit gate
        // (`the_spec_arm_is_bit_identical_to_the_cpu_arm`) tops out at 2^14; the
        // arms only become the production default if they agree HERE too. The FS
        // digest subsumes every value either arm absorbed, and the two PCS
        // openings are a deterministic function of (arm-independent prover
        // state, ζ, transcript), so digest + `w_at`/`m_at` equality IS proof
        // equality — there is no `.zkp` to diff, the tree has no other consumer.
        let mut fp: [Option<([u8; 32], String)>; 2] = [None, None];
        for rep in 0..reps {
            let order: [(&str, FTreeGpu); 2] =
                if rep % 2 == 0 { [("ark", ark), ("spec", spc)] } else { [("spec", spc), ("ark", ark)] };
            for (name, arm) in order {
                let load = loadavg();
                let mut tr = Transcript::new(b"bench");
                let t0 = Instant::now();
                let p = logup_ftree::prove_ftree_lookup_arm(&w, &t, &mut tr, arm).expect("prove");
                let prove = t0.elapsed();
                let t1 = Instant::now();
                assert!(
                    logup_ftree::verify_ftree_lookup(&t, n_vars, &mut Transcript::new(b"bench"), &p),
                    "{name} arm must VERIFY"
                );
                let verify = t1.elapsed();
                let i = usize::from(name == "spec");
                best[i] = best[i].min(prove);
                fp[i] = Some((tr.digest(), format!("{:?}|{:?}", p.w_at, p.m_at)));
                println!(
                    "{n_vars},{n},{load:.2},{name},{:.1},{:.2},{:.1},{}",
                    prove.as_secs_f64() * 1e3,
                    ns_per(prove, n),
                    verify.as_secs_f64() * 1e3,
                    hex16(&tr.digest())
                );
            }
            assert_eq!(fp[0], fp[1], "SPEC IS NOT BIT-IDENTICAL TO ARKWORKS at n_vars={n_vars}");
            let load = loadavg();
            let d = floor_once(n_vars);
            best[2] = best[2].min(d);
            println!("{n_vars},{n},{load:.2},floor,{:.1},{:.2},-,-", d.as_secs_f64() * 1e3, ns_per(d, n));
        }
        let (a, s, f) = (best[0].as_secs_f64(), best[1].as_secs_f64(), best[2].as_secs_f64());
        println!(
            "# n_vars={n_vars} MIN ark {:.2}  spec {:.2}  floor {:.2} ns/leaf | \
             spec/ark {:.3}x faster | ark/floor {:.2}x  spec/floor {:.2}x",
            ns_per(best[0], n),
            ns_per(best[1], n),
            ns_per(best[2], n),
            a / s,
            a / f,
            s / f
        );
    }
}

/// [`leaves`] for the spec arm — the same per-leaf profile split, so
/// `arg.ftree.gkr` can be compared against the arkworks arm's leaf and against
/// the `floor` reference in the same session.
fn spec_leaves(n_vars: usize, log_table: usize) {
    use zkml_proto::logup_ftree::{FTreeArm, FTreeGpu};
    let t = table(log_table);
    let w = witness(n_vars, &t);
    let n = w.len();
    let arm = FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX };
    let run = || {
        let t0 = Instant::now();
        let p = logup_ftree::prove_ftree_lookup_arm(&w, &t, &mut Transcript::new(b"bench"), arm)
            .expect("prove");
        let prove = t0.elapsed();
        assert!(logup_ftree::verify_ftree_lookup(&t, n_vars, &mut Transcript::new(b"bench"), &p));
        prove
    };
    let _ = run(); // warm-up, so page faults do not land on a leaf
    profile::set_enabled(true);
    profile::reset();
    let prove = run();
    profile::set_enabled(false);
    println!("# SPEC leaf split, n_vars={n_vars} log_table={log_table} N={n} load={:.2}", loadavg());
    println!("# prove={:.1} ms", prove.as_secs_f64() * 1e3);
    println!("leaf,ms,ns_per_leaf,pct_of_prove,calls");
    let mut rows = profile::report();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut keyed = Duration::ZERO;
    for (k, d, c) in &rows {
        if !k.starts_with("arg.ftree") {
            continue;
        }
        keyed += *d;
        println!(
            "{k},{:.1},{:.2},{:.1},{c}",
            d.as_secs_f64() * 1e3,
            ns_per(*d, n),
            100.0 * d.as_secs_f64() / prove.as_secs_f64()
        );
    }
    let resid = prove.saturating_sub(keyed);
    println!(
        "RESIDUE(prove - keyed),{:.1},{:.2},{:.1},-",
        resid.as_secs_f64() * 1e3,
        ns_per(resid, n),
        100.0 * resid.as_secs_f64() / prove.as_secs_f64()
    );
    let d = floor_once(n_vars);
    println!("FLOOR(prove3_ext),{:.1},{:.2},-,-", d.as_secs_f64() * 1e3, ns_per(d, n));
}

/// **THE FUSED-KERNEL BOX MODE.** The specialised CPU tree against the same
/// tree with layers of width ≥ `min_width` on `cuda/gl2_ftree_layer.cu`,
/// alternating within each rep, with the bare `prove3_ext` floor in the loop so
/// the box's numbers are comparable to this laptop's without sharing a machine.
///
/// `D` — the fraction of layer work the threshold actually offered to the
/// device — bounds the speedup, exactly as in [`gpu`].
fn fused(lo: usize, hi: usize, reps: usize, min_width: usize) {
    use zkml_proto::logup_ftree::{FTreeArm, FTreeGpu};
    let t = table(LOG_TABLE);
    let cpu = FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX };
    let dev = FTreeGpu { arm: FTreeArm::SpecDevice, min_width };
    println!("# SPEC tree: host layers vs the FUSED kernel, alternating within each rep");
    println!("# log_table={LOG_TABLE} min_width={min_width} threads={}", rayon::current_num_threads());
    println!("n_vars,N,D_layer_work_on_device,load,arm,prove_ms,prove_ns_per_leaf,verify_ms");
    for n_vars in lo..=hi {
        let w = witness(n_vars, &t);
        let n = w.len();
        let work = |l: usize, h: usize| (l..h).map(|k| (1u64 << k) - 1).sum::<u64>() as f64;
        let lo_k = (0..n_vars).find(|&k| dev.dispatches(k)).unwrap_or(n_vars);
        let d_frac = work(lo_k, n_vars) / work(0, n_vars);
        let mut best = [Duration::MAX; 3];
        for rep in 0..reps {
            let order: [(&str, FTreeGpu); 2] =
                if rep % 2 == 0 { [("host", cpu), ("fused", dev)] } else { [("fused", dev), ("host", cpu)] };
            for (name, arm) in order {
                let load = loadavg();
                let t0 = Instant::now();
                let p = logup_ftree::prove_ftree_lookup_arm(&w, &t, &mut Transcript::new(b"bench"), arm)
                    .expect("prove");
                let prove = t0.elapsed();
                let t1 = Instant::now();
                assert!(
                    logup_ftree::verify_ftree_lookup(&t, n_vars, &mut Transcript::new(b"bench"), &p),
                    "{name} arm must VERIFY — a bench that measures a rejected proof measures nothing"
                );
                let verify = t1.elapsed();
                let i = usize::from(name == "fused");
                best[i] = best[i].min(prove);
                println!(
                    "{n_vars},{n},{d_frac:.5},{load:.2},{name},{:.1},{:.2},{:.1}",
                    prove.as_secs_f64() * 1e3,
                    ns_per(prove, n),
                    verify.as_secs_f64() * 1e3
                );
            }
            let load = loadavg();
            let d = floor_once(n_vars);
            best[2] = best[2].min(d);
            println!("{n_vars},{n},-,{load:.2},floor,{:.1},{:.2},-", d.as_secs_f64() * 1e3, ns_per(d, n));
        }
        println!(
            "# n_vars={n_vars} MIN host {:.2}  fused {:.2}  floor {:.2} ns/leaf | \
             fused/host {:.3}x | host/floor {:.2}x  fused/floor {:.2}x",
            ns_per(best[0], n),
            ns_per(best[1], n),
            ns_per(best[2], n),
            best[0].as_secs_f64() / best[1].as_secs_f64(),
            best[0].as_secs_f64() / best[2].as_secs_f64(),
            best[1].as_secs_f64() / best[2].as_secs_f64()
        );
    }
    // THE DENOMINATOR. `arg.ftree.fused` must show `device` > 0; any
    // `launch_failed` (arch mismatch) or `kernel_absent` (no --features
    // cuda_kernels) means the "fused" column above is a CPU measurement.
    zkml_proto::gpu_dispatch::print_report("ftree fused layer dispatch");
}

/// `/proc/self/status` field in bytes.
fn vm(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse::<u64>().ok()))
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

/// **THE MEMORY LAW.** Peak RSS of ONE `prove_ftree_lookup_arm` at 2^`n_vars`,
/// so B/leaf is a slope between two sizes rather than an absolute that a
/// loaded laptop's allocator can move.
///
/// `VmHWM` is reset (`/proc/self/clear_refs` = 5) immediately before the prove,
/// so `peak_prove` is the high-water ABOVE the resident witness/table, and
/// `VmHWM` at the end is the whole-process figure a box would have to fit.
/// One size per process: `VmHWM` is monotone, so two sizes in one run would
/// report the larger twice.
fn rss(n_vars: usize, log_table: usize, arm_name: &str) {
    use zkml_proto::logup_ftree::{FTreeArm, FTreeGpu};
    let arm = match arm_name {
        "spec" => FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX },
        _ => FTreeGpu::OFF,
    };
    let t = table(log_table);
    let w = witness(n_vars, &t);
    let n = w.len();
    let base = vm("VmRSS:");
    // Reset the high-water mark to the current RSS; ignore failure (older
    // kernels), in which case `peak_prove` degrades to the whole-process peak.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let t0 = Instant::now();
    let p = logup_ftree::prove_ftree_lookup_arm(&w, &t, &mut Transcript::new(b"bench"), arm)
        .expect("prove");
    let prove = t0.elapsed();
    let hwm = vm("VmHWM:");
    std::hint::black_box(&p);
    println!("# RSS law, arm={arm_name} n_vars={n_vars} log_table={log_table} N={n} threads={} load={:.2}",
        rayon::current_num_threads(), loadavg());
    println!("arm,n_vars,N,base_rss_B,peak_hwm_B,peak_over_base_B,B_per_leaf_total,B_per_leaf_over_base,prove_ms");
    println!(
        "{arm_name},{n_vars},{n},{base},{hwm},{},{:.2},{:.2},{:.1}",
        hwm.saturating_sub(base),
        hwm as f64 / n as f64,
        hwm.saturating_sub(base) as f64 / n as f64,
        prove.as_secs_f64() * 1e3
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    match a.first().map(String::as_str) {
        Some("ab") => ab(g(1, 20), g(2, 3)),
        Some("scale") => scale(g(1, 20), g(2, 24), g(3, 3)),
        Some("leaves") => leaves(g(1, 22), g(2, LOG_TABLE)),
        Some("floor") => floor(g(1, 24), g(2, 3)),
        Some("bigtable") => bigtable(g(1, 24), g(2, 20), g(3, 2)),
        Some("gpu") => gpu(g(1, 20), g(2, 24), g(3, 3), g(4, 1 << 13)),
        Some("spec") => spec(g(1, 22), g(2, 22), g(3, 3), g(4, LOG_TABLE)),
        Some("specleaves") => spec_leaves(g(1, 22), g(2, LOG_TABLE)),
        Some("fused") => fused(g(1, 22), g(2, 24), g(3, 3), g(4, 1 << 13)),
        Some("rss") => rss(g(1, 22), g(2, LOG_TABLE), a.get(3).map_or("cpu", String::as_str)),
        _ => {
            eprintln!(
                "usage: ftree_bench ab <n_vars> <reps> | scale <lo> <hi> <reps> \
                 | leaves <n_vars> | floor <n_vars> <reps> \
                 | gpu <lo> <hi> <reps> [min_width] \
                 | spec <lo> <hi> <reps> [log_table] | specleaves <n_vars> [log_table] \
                 | fused <lo> <hi> <reps> [min_width]"
            );
            std::process::exit(2);
        }
    }
}
