//! LEAF PROBE for the two phases the 2026-08-06 apportionment measured as
//! **zero-percent GPU-eligible and 54% of a training step**: `setup.commit` and
//! `verify`.
//!
//! The apportionment names them; it does not say what is inside them. The
//! `sub.*` sub-keys added alongside this file do, and they land on a single
//! finding: **the dominant leaves of both phases are single-threaded `for`
//! loops over `2^n` reveal records.** This probe measures, at the real head-tie
//! width (`2^28` = `Vocab·d_model`), how much of that is recoverable by
//! parallelism alone — no protocol change, no device.
//!
//! Every timing here is a MEASUREMENT of the production function (the verifier's
//! own predicate, the prover's own `cast_values`), not a re-implementation:
//! the serial arms call exactly what `verify_chained_multi_ext` /
//! `master_from_shadow` call, in the same order, on the same data.
//!
//! `ZKML_PROBE_VARS` (default 26) sets `n_vars`. `28` is the real tied
//! embedding master and needs ~14 GiB.

use rayon::prelude::*;
use std::time::Instant;

use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::wide;
use zkml_reduction::cast::{magnitude_in_budget, magnitude_is_canonical, rounding_ok};
use zkml_reduction::dyadic::Dyadic;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let n_vars = env_usize("ZKML_PROBE_VARS", 26);
    let n = 1usize << n_vars;
    let master_frac: u32 = env_usize("ZKML_PROBE_FRAC", 8) as u32;
    let threads = rayon::current_num_threads();
    println!("--- verify/commit LEAF PROBE  n_vars={n_vars} ({n} records)  rayon threads={threads} ---");

    // The bench's own weight law: magnitude fixed at a power of two, sign varies.
    let fp8: Vec<Fp8> = (0..n)
        .map(|i| {
            let neg = i % 3 == 0;
            Fp8::quantize_dyadic(neg, 1u64 << 4, -(master_frac as i32))
        })
        .collect();

    // ---- COMMIT-SIDE leaves (`master_from_shadow`) -------------------------
    let t = Instant::now();
    let field_ser: Vec<B> = fp8.iter().map(|q| q.to_field::<B>()).collect();
    let ser_to_field = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let field_par: Vec<B> = fp8.par_iter().map(|q| q.to_field::<B>()).collect();
    let par_to_field = t.elapsed().as_secs_f64();
    assert!(field_ser == field_par, "parallel to_field must be bit-identical");

    let tiny = wide::fixed_point_to_field::<B>(false, 1, master_frac);
    let t = Instant::now();
    let wide_ser: Vec<B> = field_ser.iter().map(|&v| v + tiny).collect();
    let ser_add_ulp = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let wide_par: Vec<B> = field_ser.par_iter().map(|&v| v + tiny).collect();
    let par_add_ulp = t.elapsed().as_secs_f64();
    assert!(wide_ser == wide_par);
    drop(wide_par);
    drop(field_par);

    // `cast_values` is the production entry point. IT IS NOW PARALLEL INSIDE —
    // this probe is what motivated that — so the "serial" arm below no longer
    // measures a serial body and this row reads ~1.0x. Kept as an A/B of the
    // production entry against an open-coded copy of the same per-element body,
    // but do NOT read it as headroom any more.
    //
    // Same caveat, one step further, for `tie.validate` / `shadow.to_field` /
    // `shadow.add_ulp`: their PRODUCTION sites are parallel as of the
    // parallel-factor sweep, and only the open-coded serial arms IN THIS FILE
    // are still serial. Those rows measure the headroom that WAS taken, not
    // headroom that remains.
    let t = Instant::now();
    let rt_ser = zkml_proto::cast::cast_values::<B, Fp8>(&wide_ser, master_frac);
    let ser_cast_values = t.elapsed().as_secs_f64();
    let exp2 = -(master_frac as i32);
    let t = Instant::now();
    let rt_par: Vec<Fp8> = wide_ser
        .par_iter()
        .map(|v| {
            let (s, m) = wide::decompose_exact_dyadic(*v, master_frac, 64)
                .expect("exact dyadic");
            Fp8::quantize_dyadic(s, m, exp2)
        })
        .collect();
    let par_cast_values = t.elapsed().as_secs_f64();
    assert!(rt_ser == rt_par, "parallel cast_values must be bit-identical");
    drop(rt_par);

    // ---- the REVEAL, built exactly as the prover builds it -----------------
    // Target = the round-trip cast of `wide`, so the reveal is HONEST by
    // construction and the validation loop below runs to completion (a reveal
    // that failed early would time a short-circuit, not the real predicate).
    let revealed: Vec<(bool, u64, Fp8)> = wide_ser
        .par_iter()
        .zip(rt_ser.par_iter())
        .map(|(v, q)| {
            let (s, m) = wide::decompose_exact_dyadic(*v, master_frac, 64).expect("exact dyadic");
            (s, m, *q)
        })
        .collect();

    // ---- VERIFY-SIDE leaf 1: the per-element validation loop ---------------
    // Byte-for-byte the predicate in `verify_chained_multi_ext`.
    let pred = |sign: bool, mag: u64, target: Fp8| -> bool {
        magnitude_is_canonical::<B>(mag)
            && magnitude_in_budget::<B>(mag)
            && target.is_canonical()
            && rounding_ok(sign, mag, master_frac, target)
    };
    let t = Instant::now();
    let mut bad_ser = usize::MAX;
    for (i, (s, m, q)) in revealed.iter().enumerate() {
        if !pred(*s, *m, *q) {
            bad_ser = i;
            break;
        }
    }
    let ser_validate = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let bad_par = revealed.par_iter().enumerate().find_any(|(_, (s, m, q))| !pred(*s, *m, *q)).map(|(i, _)| i);
    let par_validate = t.elapsed().as_secs_f64();
    assert_eq!(bad_ser, usize::MAX, "honest reveal must validate");
    assert!(bad_par.is_none(), "parallel arm must agree");

    // ---- VERIFY-SIDE leaf 2/3: the two full materializations ---------------
    let t = Instant::now();
    let out_field_ser: Vec<B> = revealed.iter().map(|(_, _, q)| q.to_field::<B>()).collect();
    let ser_mat_out = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let out_field_par: Vec<B> = revealed.par_iter().map(|(_, _, q)| q.to_field::<B>()).collect();
    let par_mat_out = t.elapsed().as_secs_f64();
    assert!(out_field_ser == out_field_par);
    drop(out_field_par);

    let t = Instant::now();
    let wide_v_ser: Vec<B> =
        revealed.iter().map(|(s, m, _)| wide::fixed_point_to_field::<B>(*s, *m, master_frac)).collect();
    let ser_mat_wide = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let wide_v_par: Vec<B> =
        revealed.par_iter().map(|(s, m, _)| wide::fixed_point_to_field::<B>(*s, *m, master_frac)).collect();
    let par_mat_wide = t.elapsed().as_secs_f64();
    assert!(wide_v_ser == wide_v_par);
    drop(wide_v_par);

    // ---- VERIFY-SIDE leaf 4: the MLE eval (already rayon-parallel) ---------
    let point: Vec<zkml_proto::goldilocks::Goldilocks2> = (0..n_vars)
        .map(|i| {
            zkml_proto::goldilocks::Goldilocks2::new(B::from(3u64 + i as u64), B::from(7u64 + i as u64))
        })
        .collect();
    let t = Instant::now();
    let _ = zkml_reduction::sumcheck_ext::eval_base_at_ext(&wide_v_ser, &point);
    let eval_one = t.elapsed().as_secs_f64();

    // ---- VERIFY-SIDE leaf 5: the reveal absorb (already rayon-parallel) ----
    let mut tr = zkml_proto::transcript::Transcript::new(b"probe");
    let t = Instant::now();
    zkml_reduction::cast::absorb_revealed(&mut tr, &revealed);
    let absorb = t.elapsed().as_secs_f64();

    let row = |name: &str, ser: f64, par: f64| {
        println!(
            "  {name:<24} serial {ser:>8.3}s | parallel {par:>8.3}s | speedup {:>5.2}x | \
             ns/elem serial {:>6.2}",
            ser / par.max(1e-9),
            1e9 * ser / n as f64
        );
    };
    println!("COMMIT-SIDE (master_from_shadow):");
    row("shadow.to_field", ser_to_field, par_to_field);
    row("shadow.add_ulp", ser_add_ulp, par_add_ulp);
    row("shadow.cast_values", ser_cast_values, par_cast_values);
    println!("VERIFY-SIDE (verify_chained_multi_ext):");
    row("tie.validate", ser_validate, par_validate);
    row("tie.mat_out", ser_mat_out, par_mat_out);
    row("tie.mat_wide", ser_mat_wide, par_mat_wide);
    println!(
        "  {:<24} {:>8.3}s (ALREADY parallel: fold_base_by_ext par_iter)",
        "tie.eval_wide(1 point)", eval_one
    );
    println!(
        "  {:<24} {:>8.3}s (ALREADY parallel: par_chunks SHA-256 chunk tree)",
        "tie.absorb", absorb
    );
}
