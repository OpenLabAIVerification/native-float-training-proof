//! Prove-time scaling of the COMMITTED cast against the REVEAL cast.
//!
//! The measurement that decides whether `COMMITTED_CAST_DESIGN.md` is viable on
//! the PER-TOKEN terms. Both discharges run on the same wide buffer, at the same
//! `frac_bits`, on the same machine, in the same process, alternating so drift
//! hits both.
//!
//! ```text
//! CARGO_TARGET_DIR=... cargo run --release --bin ccast_scaling -- 8 15 3
//! CARGO_TARGET_DIR=... cargo run --release --bin ccast_scaling -- commit
//! CARGO_TARGET_DIR=... cargo run --release --bin ccast_scaling -- invbench 22
//! ```
//! args: `min_log2 max_log2 repeats`
//!
//! # Design L is BACK, bench-only (2026-08-19)
//!
//! This harness used to carry `zkml_proto::committed_cast_lean` as extra arms
//! (`lean`, `verifybench`, `decompose`, `abinv`). Design L was MEASURED
//! NEGATIVE — 24 committed columns per element, +330 % to +631 % token-side —
//! and the module was deleted on 2026-08-12, so those four modes went with it.
//! The numbers they produced are written up in `FUSED_CAST_COSTING.md`.
//!
//! It is back, as a bench-only module, for exactly one number: **ρ**, the
//! in-process committed/reveal VERIFY ratio, which `JOINT_COST_TABLE.md` §8.6
//! promoted to the largest error bar in the break-even table. The `rhobench`
//! mode below is its harness. Design L's *verdict* is untouched.

use ark_ff::UniformRand;
use zkml_proto::cast;
use zkml_proto::committed_cast::{prove_committed_cast, CastParams};
use zkml_proto::committed_cast_lean::{
    committed_columns, prove_lean_cast, verify_lean_cast, Alphabet, LeanParams,
};
use zkml_proto::dyadic::Dyadic;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;

const FRAC: u32 = 20;

/// A realistic-ish activation buffer: exact dyadics at FRAC, magnitudes spread
/// over the fp8 dynamic range so the alphabet lookup sees many distinct
/// exponents (a single-exponent buffer would flatter the argument, and
/// `prove_cast_via_logup_fixed` already covers that case).
fn buffer(n: usize, seed: u64) -> (Vec<B>, Vec<Fp8>) {
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut wide_v = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        // magnitudes spanning ~2^0 .. 2^33 at frac 20, i.e. the whole fp8 range
        // including subnormals and the saturating band.
        let bits = (r % 34) as u32;
        let mag = if bits == 0 { 0 } else { (r >> 8) % (1u64 << bits) };
        let sgn = (r >> 63) & 1 == 1;
        wide_v.push(wide::fixed_point_to_field::<B>(sgn, mag, FRAC));
        out.push(<Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(FRAC as i32)));
    }
    (wide_v, out)
}

/// Design L's buffer at `frac`, magnitudes capped so nothing saturates — the
/// regime `cast_census` MEASURES (`FUSED_CAST_COSTING.md` §11.6: `CLAMPED = 0`
/// at real 1B dims). Restored from `2ebddcb` alongside the module.
fn buffer_at(n: usize, seed: u64, frac: u32) -> (Vec<B>, Vec<Fp8>) {
    let t: u128 = 15u128 << (frac + 5);
    let top = (128 - t.leading_zeros()) - 1;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut wide_v = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        let bits = (r % (top as u64 + 1)) as u32;
        let mut mag = if bits == 0 { 0 } else { (r >> 8) % (1u64 << bits) };
        if (mag as u128) >= t {
            mag = (t - 1) as u64;
        }
        let sgn = (r >> 63) & 1 == 1;
        wide_v.push(wide::fixed_point_to_field::<B>(sgn, mag, frac));
        out.push(<Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(frac as i32)));
    }
    (wide_v, out)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(|s| s.as_str()) == Some("rhobench") {
        let lo: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(16);
        let hi: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(22);
        let reps: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(17);
        rho_bench(lo, hi, reps);
        return;
    }
    if a.get(1).map(|s| s.as_str()) == Some("commit") {
        println!("what,n_vars,N,ms,ns_per_elem");
        commit_probe();
        return;
    }
    if a.get(1).map(|s| s.as_str()) == Some("invbench") {
        let nv: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(22);
        inv_bench(nv);
        return;
    }
    if a.get(1).map(|s| s.as_str()) == Some("revealbench") {
        let lo: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(16);
        let hi: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(24);
        let reps: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(17);
        reveal_verify_bench(lo, hi, reps);
        return;
    }
    let lo: usize = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(8);
    let hi: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(14);
    let reps: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(3);
    let params = CastParams { frac_bits: FRAC };

    println!("n_vars,N,reveal_ms,committed_ms,ratio,reveal_ns_per_elem,committed_ns_per_elem");
    for nv in lo..=hi {
        let n = 1usize << nv;
        let (wide_v, out) = buffer(n, 12345 + nv as u64);
        let mut rng = ark_std::test_rng();
        let point: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();

        // The reveal path's out-claim is on the fp8 VALUE column; the committed
        // path's is on the CODE column. Each side is given a correct claim of
        // its own kind so the claim tie holds on both and the comparison is of
        // the DISCHARGE, not of the claim bookkeeping.
        let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
        let rev_claim = EvalClaim {
            point: point.clone(),
            value: zkml_proto::sumcheck_ext::eval_base_at_ext(&out_field, &point),
        };
        let codes: Vec<B> = out.iter().map(|&o| B::from(<Fp8 as Dyadic>::to_bits(o) as u64)).collect();
        let cc_claim = EvalClaim {
            point: point.clone(),
            value: zkml_proto::sumcheck_ext::eval_base_at_ext(&codes, &point),
        };

        let mut rev_best = f64::MAX;
        let mut cc_best = f64::MAX;
        for _ in 0..reps {
            let mut t = Transcript::new(b"ccast-bench");
            let s = std::time::Instant::now();
            let (_c, p) = cast::prove_chained_multi_ext::<Fp8>(
                &wide_v,
                &out,
                nv,
                FRAC,
                std::slice::from_ref(&rev_claim),
                &mut t,
            );
            let e = s.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&p);
            rev_best = rev_best.min(e);

            let mut t = Transcript::new(b"ccast-bench");
            let s = std::time::Instant::now();
            let r = prove_committed_cast(
                &wide_v,
                &out,
                nv,
                &params,
                std::slice::from_ref(&cc_claim),
                &mut t,
            );
            let e = s.elapsed().as_secs_f64() * 1e3;
            assert!(r.is_some(), "committed prove must succeed at n_vars={nv}");
            std::hint::black_box(&r);
            cc_best = cc_best.min(e);
        }
        println!(
            "{nv},{n},{rev_best:.3},{cc_best:.3},{:.1},{:.1},{:.1}",
            cc_best / rev_best,
            rev_best * 1e6 / n as f64,
            cc_best * 1e6 / n as f64
        );
    }
}

/// THE REVEAL VERIFIER'S FLAT PER-ELEMENT RATE, pinned.
///
/// `FUSED_CAST_COSTING.md` quotes two rates for this one quantity — 68.5/72.6
/// ns/elem in §12.4 and 136.3 ns/elem in §12.7.2 — a 1.88x spread that straddles
/// the committed-vs-reveal verdict at a 2^23 site (`JOINT_COST_TABLE.md` §4.2).
/// Both came from `verifybench`, a mode of THIS binary that was deleted with
/// `committed_cast_lean` on 2026-08-12, and both were taken on a box carrying a
/// load average of 7-41. This mode replaces them.
///
/// It times the REAL production consumption site — `zkml_reduction::cast::
/// verify_chained_multi_ext`, the function every reveal in the tree is checked
/// by — on a proof built by the real prover, and nothing else: the buffer, the
/// claim and the proof are constructed outside the timed region and only a fresh
/// `Transcript` is allocated inside it. No lookalike loop.
///
/// Per point it reports min/median/max over `reps`, so the fit can be done on a
/// statistic that is not one lucky run, and it repeats one rep with
/// `ZKML_PROFILE` on to split the wall across the four sub-leaves the verifier
/// already carries (`sub.vfy.tie.{validate,absorb,eval_out,eval_wide}`).
/// Thread sensitivity is a `RAYON_NUM_THREADS` away and needs no code.
fn reveal_verify_bench(lo: usize, hi: usize, reps: usize) {
    let threads = rayon::current_num_threads();
    eprintln!("revealbench: rayon threads = {threads}, reps = {reps}");
    println!("n_vars,N,threads,reps,min_ms,med_ms,max_ms,min_ns_elem,med_ns_elem,max_ns_elem");
    for nv in lo..=hi {
        let n = 1usize << nv;
        let (wide_v, out) = buffer(n, 12345 + nv as u64);
        let mut rng = ark_std::test_rng();
        let point: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();
        let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
        let rev_claim = EvalClaim {
            value: zkml_proto::sumcheck_ext::eval_base_at_ext(&out_field, &point),
            point,
        };
        // Build the proof ONCE with the real prover, then take its out-claim from
        // the prover itself so the verifier's out-claim check passes on honest
        // input (a rejected proof would short-circuit and time the wrong thing).
        let mut t = Transcript::new(b"revealbench");
        let (claims, proof) = cast::prove_chained_multi_ext::<Fp8>(
            &wide_v,
            &out,
            nv,
            FRAC,
            std::slice::from_ref(&rev_claim),
            &mut t,
        );
        std::hint::black_box(&claims);

        // One untimed warmup. The rayon pool's first split at a new width and the
        // first touch of the freshly-allocated proof are both one-off costs, and
        // at 2^16 they were MEASURED to move the sample by 3.5x — enough on their
        // own to manufacture a "1.88x session spread" out of nothing.
        {
            let mut tw = Transcript::new(b"revealbench");
            let rw = zkml_reduction::cast::verify_chained_multi_ext::<Fp8>(
                std::slice::from_ref(&rev_claim),
                nv,
                FRAC,
                &mut tw,
                &proof,
            );
            std::hint::black_box(&rw);
        }
        let mut ms: Vec<f64> = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut tv = Transcript::new(b"revealbench");
            let s = std::time::Instant::now();
            let r = zkml_reduction::cast::verify_chained_multi_ext::<Fp8>(
                std::slice::from_ref(&rev_claim),
                nv,
                FRAC,
                &mut tv,
                &proof,
            );
            let e = s.elapsed().as_secs_f64() * 1e3;
            assert!(r.is_ok(), "the honest reveal must verify at n_vars={nv}");
            std::hint::black_box(&r);
            ms.push(e);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (lo_ms, med, hi_ms) = (ms[0], ms[reps / 2], ms[reps - 1]);
        let per = |x: f64| x * 1e6 / n as f64;
        println!(
            "{nv},{n},{threads},{reps},{lo_ms:.3},{med:.3},{hi_ms:.3},{:.2},{:.2},{:.2}",
            per(lo_ms),
            per(med),
            per(hi_ms)
        );

        // One extra rep, profiled, for the phase split. Kept out of the timing
        // samples above because the instrumentation is not free.
        zkml_reduction::profile::set_enabled(true);
        zkml_reduction::profile::reset();
        let mut tp = Transcript::new(b"revealbench");
        let rp = zkml_reduction::cast::verify_chained_multi_ext::<Fp8>(
            std::slice::from_ref(&rev_claim),
            nv,
            FRAC,
            &mut tp,
            &proof,
        );
        std::hint::black_box(&rp);
        for (k, d, calls) in zkml_reduction::profile::report() {
            if k.starts_with("sub.vfy.tie.") {
                eprintln!(
                    "phase,{nv},{k},{:.3},{calls},{:.2}",
                    d.as_secs_f64() * 1e3,
                    d.as_secs_f64() * 1e9 / n as f64
                );
            }
        }
        zkml_reduction::profile::set_enabled(false);
    }
}

/// **ρ — the committed/reveal VERIFY ratio, in-process, alternating.**
///
/// `JOINT_COST_TABLE.md` §8.6: ρ is the largest error bar in the break-even
/// table, and it disagrees with itself by 1.5× between two sections of
/// `FUSED_CAST_COSTING.md` — §12.4 has the direct-`nosat` arm at **1.20×** the
/// reveal at 2^19 and §12.7.2 has the same arm at **0.79×**. Both came from
/// `verify_bench`, both were minima, both were "in-process". So the standing
/// in-process rule did NOT save that pair, and this mode is built to find out
/// why as well as to replace the number.
///
/// Four things the old `verify_bench` did that this one does not:
///
/// 1. **It gave the two arms DIFFERENT BUFFERS at DIFFERENT `frac`** — the
///    reveal arm ran at `FRAC = 20`, the direct lean arms at `frac_bits = 10`.
///    Here every arm discharges the SAME buffer at the SAME `frac`, so the
///    ratio is of the DISCHARGE and nothing else. (`f = 10` because the direct
///    regime needs `f + 6 ≤ W = 16`; the reveal path does not care.)
/// 2. **It had no warmup**, and the reveal arm ran FIRST at every width, so it
///    alone paid the rayon pool's first split and the first touch of a freshly
///    allocated proof — MEASURED at 3.5× on the sample at 2^16 (`revealbench`).
///    Here every arm is warmed once, untimed.
/// 3. **It ran each arm's reps in a BLOCK**, so a load excursion landed on one
///    arm and not the others. Here the arms ALTERNATE inside the rep loop.
/// 4. **It reported a minimum and called it the rate.** Here min/median/max are
///    all printed, per the standing rule that a statistic must be named.
///
/// The honest committed arm is `bound_w = true` (`FUSED_CAST_COSTING.md` §11.5,
/// §12.7 — `bound_w = false` ACCEPTS a wrapped `w` the reveal path refuses, and
/// `the_unbounded_w_gap_is_real_and_bound_w_closes_it` executes that forgery).
/// The unsound arm is measured anyway, and ONLY so that the 1.20/0.79 pair —
/// which is an unsound-arm pair — has something to be compared against.
///
/// The batched inversion (§12.1, 1.8×, bit-identical) is ON: it lives in
/// `committed_cast::batch_inverse`, which the lean prover reaches through
/// `prove_logup_virtual`.
///
/// Thread sensitivity is a `RAYON_NUM_THREADS` away and needs no code — which
/// matters more here than anywhere else in this binary, because the reveal
/// verifier's `validate_reveal_records` was made parallel on 2026-08-12
/// (`b377bae`, 6.8×) and BOTH quoted ρ values predate it.
fn rho_bench(lo: usize, hi: usize, reps: usize) {
    let threads = rayon::current_num_threads();
    // `ZKML_RHO_FRAC`, default 10 = the DIRECT regime (`f + 6 <= range_bits = 16`),
    // which is what every ρ in `JOINT_COST_TABLE.md` §9 and every κ in
    // `full_zkp_training@8ce4b36f:cpu/docs/archive/KAPPA_SPIKE.md` §10 was taken at.
    //
    // It is a knob because 10 IS NOT A PRODUCTION FRAC
    // (`COMMITTED_CAST_BUILD.md` §8): the real checkpoint's phase-1 cast sites
    // run at frac 18–27, `supported()` caps `range_bits` at 20, so direct needs
    // `f <= 14` and NO production site can reach it. Anything above 14 here
    // selects the LIMBED arm — the one that would actually ship.
    #[allow(non_snake_case)]
    let F: u32 = std::env::var("ZKML_RHO_FRAC")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let sound = LeanParams { frac_bits: F, range_bits: 16, bound_w: true, alphabet: Alphabet::Fp8 };
    let unsound = LeanParams { frac_bits: F, range_bits: 16, bound_w: false, alphabet: Alphabet::Fp8 };
    assert!(sound.supported(), "ZKML_RHO_FRAC={F} is outside LeanParams::supported()");
    let regime = if sound.direct() { "DIRECT" } else { "LIMBED" };
    eprintln!(
        "rhobench: rayon threads = {threads}, reps = {reps}, frac = {F} ({regime}), \
         cols/elem sound = {:?}, unsound = {:?}",
        committed_columns(&sound),
        committed_columns(&unsound)
    );
    println!("n_vars,N,threads,arm,prove_ms,vmin_ms,vmed_ms,vmax_ms,vmin_ns,vmed_ns,vmax_ns");

    for nv in lo..=hi {
        let n = 1usize << nv;
        let (wide_v, out) = buffer_at(n, 999 + nv as u64, F);
        let mut rng = ark_std::test_rng();
        let point: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();
        let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
        // ONE claim, of the kind BOTH discharges state: Design L is
        // claim-compatible with the reveal path by construction (its `a` column
        // IS the fp8 value at frac `f`), which is the whole reason a like-for-
        // like ratio is meaningful here at all.
        let claim = EvalClaim {
            value: zkml_proto::sumcheck_ext::eval_base_at_ext(&out_field, &point),
            point,
        };

        // --- prove each arm, outside every timed VERIFY region ---
        //
        // `ZKML_RHO_PROVE_REPS` (default 1) alternates the three PROVERS the
        // same way the verifiers alternate below, so the prover-side ratio can
        // also be quoted on >=17 samples. It is off by default because at 2^24
        // the sound prove is ~50 s and 17 of them is over the 15-minute bar.
        let prove_reps: usize = std::env::var("ZKML_RHO_PROVE_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let (mut rp, mut sp, mut up) = (f64::MAX, f64::MAX, f64::MAX);
        let (mut rev_proof, mut snd_proof, mut uns_proof) = (None, None, None);
        for _ in 0..prove_reps {
            let t0 = std::time::Instant::now();
            let mut t = Transcript::new(b"rhobench");
            let (_c, p) = cast::prove_chained_multi_ext::<Fp8>(
                &wide_v,
                &out,
                nv,
                F,
                std::slice::from_ref(&claim),
                &mut t,
            );
            rp = rp.min(t0.elapsed().as_secs_f64() * 1e3);
            rev_proof = Some(p);

            let t0 = std::time::Instant::now();
            let mut t = Transcript::new(b"rhobench");
            let (_ic, p) =
                prove_lean_cast(&wide_v, &out, nv, &sound, std::slice::from_ref(&claim), &mut t)
                    .expect("the SOUND lean prove must succeed");
            sp = sp.min(t0.elapsed().as_secs_f64() * 1e3);
            snd_proof = Some(p);

            let t0 = std::time::Instant::now();
            let mut t = Transcript::new(b"rhobench");
            let (_ic, p) =
                prove_lean_cast(&wide_v, &out, nv, &unsound, std::slice::from_ref(&claim), &mut t)
                    .expect("the unsound lean prove must succeed");
            up = up.min(t0.elapsed().as_secs_f64() * 1e3);
            uns_proof = Some(p);
        }
        let (rev_pms, snd_pms, uns_pms) = (rp, sp, up);
        let (rev_proof, snd_proof, uns_proof) =
            (rev_proof.unwrap(), snd_proof.unwrap(), uns_proof.unwrap());

        // Three closures, one per arm. Each asserts the honest proof VERIFIES,
        // so no sample can be timing an early rejection.
        let verify_rev = || {
            let mut tv = Transcript::new(b"rhobench");
            let r = zkml_reduction::cast::verify_chained_multi_ext::<Fp8>(
                std::slice::from_ref(&claim),
                nv,
                F,
                &mut tv,
                &rev_proof,
            );
            assert!(r.is_ok(), "the honest reveal must verify at n_vars={nv}");
        };
        let verify_snd = || {
            let mut tv = Transcript::new(b"rhobench");
            let r = verify_lean_cast(std::slice::from_ref(&claim), nv, &sound, &mut tv, &snd_proof);
            assert!(r.is_some(), "the honest SOUND lean proof must verify at n_vars={nv}");
        };
        let verify_uns = || {
            let mut tv = Transcript::new(b"rhobench");
            let r =
                verify_lean_cast(std::slice::from_ref(&claim), nv, &unsound, &mut tv, &uns_proof);
            assert!(r.is_some(), "the honest unsound lean proof must verify at n_vars={nv}");
        };

        // Warmup, untimed, all three.
        verify_rev();
        verify_snd();
        verify_uns();

        let mut rev = Vec::with_capacity(reps);
        let mut snd = Vec::with_capacity(reps);
        let mut uns = Vec::with_capacity(reps);
        for _ in 0..reps {
            // ALTERNATING: a load excursion hits all three arms, not one.
            let s = std::time::Instant::now();
            verify_rev();
            rev.push(s.elapsed().as_secs_f64() * 1e3);
            let s = std::time::Instant::now();
            verify_snd();
            snd.push(s.elapsed().as_secs_f64() * 1e3);
            let s = std::time::Instant::now();
            verify_uns();
            uns.push(s.elapsed().as_secs_f64() * 1e3);
        }

        let stats = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[0], v[reps / 2], v[reps - 1])
        };
        let (r0, r1, r2) = stats(&mut rev);
        let (s0, s1, s2) = stats(&mut snd);
        let (u0, u1, u2) = stats(&mut uns);
        let per = |x: f64| x * 1e6 / n as f64;
        for (name, pms, (a, b, c)) in [
            ("reveal", rev_pms, (r0, r1, r2)),
            ("committed-sound", snd_pms, (s0, s1, s2)),
            ("committed-unsound", uns_pms, (u0, u1, u2)),
        ] {
            println!(
                "{nv},{n},{threads},{name},{pms:.3},{a:.4},{b:.4},{c:.4},{:.2},{:.2},{:.2}",
                per(a),
                per(b),
                per(c)
            );
        }
        // ρ on the minima and on the medians — the two statistics whose
        // conflation §8.3 blamed the old 1.88× on.
        eprintln!(
            "rho,{nv},{n},{threads},sound_min,{:.4},sound_med,{:.4},unsound_min,{:.4},\
             unsound_med,{:.4},prove_sound,{:.2},prove_unsound,{:.2}",
            s0 / r0,
            s1 / r1,
            u0 / r0,
            u1 / r1,
            snd_pms / rev_pms,
            uns_pms / rev_pms
        );
    }
}

/// The LogUp helper's inversion, naive against Montgomery-batched, same
/// process, same buffer. `FUSED_CAST_COSTING.md` §11.4 charges "one extension
/// inversion" to every LogUp witness ENTRY; this prices that charge.
fn inv_bench(nv: usize) {
    use ark_ff::Field;
    let n = 1usize << nv;
    let mut rng = ark_std::test_rng();
    let v: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
    println!("what,n_vars,N,ms,ns_per_elem");
    let mut naive = f64::MAX;
    let mut batch = f64::MAX;
    for _ in 0..3 {
        let s = std::time::Instant::now();
        let a: Vec<E> = v.iter().map(|x| x.inverse().unwrap()).collect();
        naive = naive.min(s.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&a);

        let s = std::time::Instant::now();
        let b = zkml_proto::committed_cast::batch_inverse(&v).unwrap();
        batch = batch.min(s.elapsed().as_secs_f64() * 1e3);
        assert_eq!(a, b, "batch inversion must be bit-identical");
        std::hint::black_box(&b);
    }
    println!("inv-naive,{nv},{n},{naive:.3},{:.1}", naive * 1e6 / n as f64);
    println!("inv-batch,{nv},{n},{batch:.3},{:.1}", batch * 1e6 / n as f64);
    eprintln!("speedup {:.2}x", naive / batch);
}

/// Second section: is the cost the LOGUP, or is it the sheer volume of
/// committed data? Measures raw Ligero commit throughput so the per-element
/// figure above can be decomposed rather than taken on faith.
fn commit_probe() {
    use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
    for nv in [16usize, 18, 19, 21] {
        let n = 1usize << nv;
        let col: Vec<B> = (0..n).map(|i| B::from(i as u64)).collect();
        let pcs = LigeroPcs { queries: 40 };
        let s = std::time::Instant::now();
        let c = MultilinearPcs::<B>::commit(&pcs, &col, nv);
        let e = s.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&c);
        println!("commit,{nv},{n},{e:.3},{:.1}", e * 1e6 / n as f64);
    }
}
