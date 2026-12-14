//! **THE BF16 COMMITTED CAST — the gates that run at the CALL SITE.**
//!
//! The twin of `resident::reduce::ccast_tests` for `committed_cast_lean::Alphabet::Bf16`,
//! the arm `ZKML_COMMITTED_BF16=1` selects at the four residual-stream sites
//! `full_zkp_training@8ce4b36f:cpu/docs/findings/functional-extraction.md` §1 enumerates (`attn.x2`, `mlp.xc`,
//! `layer.x3`, `mlp.out`). Every gate here goes through the PRODUCTION entries
//! `resident::reduce::cast_reduce_scaled` / `verify_cast_reduce_scaled` with
//! `CastSite::CommittedEligible`, exactly as the four sites now do, so the
//! dispatch, the parameter derivation and the two mismatch arms are under test
//! and not only Design L's internals.
//!
//! # What is gated, in the red-team order
//!
//! 1. **The arm ENGAGES and is a DIFFERENT protocol** — committed under both
//!    knobs, the reveal under either alone, and a proof from one arm refused by
//!    a verifier on the other, in both directions.
//! 2. **A forged cast is REFUSED** — `w` bumped (Z1), the ULP FORGERY with `U`
//!    re-solved (only the range half of the lookup can see it), a bumped claim
//!    tie, a non-empty exception list (a free escape on an alphabet that cannot
//!    saturate), and a sub-FTZ target — the one the REVEAL arm accepts and this
//!    arm does not, which is what makes `bf16_alphabet_frac` a theorem.
//! 3. **The alphabet IS the FTZ'd bf16 grid at the site's frac**, row by row,
//!    and its acceptance is `rounding_ok`'s on every honest pair.
//! 4. **The cost, both arms, one window** — printed, never asserted as a
//!    wall-clock number; the SHAPE (a flat term that amortises) is asserted.
//!
//! The whole-model gate — all four sites switching together, the ledger's
//! bound rows accepting an honest run, and the logits bit-identical across the
//! knob — is `resident::model::sound::tests::the_bf16_arm_verifies_a_whole_model_proof`;
//! the closure of the functional channel is
//! `activation_leak::the_bf16_arm_closes_the_sublayer_map`.

use crate::bf16::Bf16;
use crate::committed_cast_lean::{build_witness, prove_from_witness};
use crate::dyadic::Dyadic;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use crate::gpu_pipeline::GpuPipeline;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use ark_ff::UniformRand;
use ark_std::test_rng;
use zkml_reduction::cast::{CommittedBf16Override, CommittedCastOverride};
use zkml_reduction::committed_cast_lean::{
    alphabet_pairs, bf16_alphabet_frac, centered_for_test as centered, embed_i128, layout, pair_of,
    site_params_of, slots, Alphabet, LeanParams, BF16_J_MAX, BF16_K_MIN, L_A, L_Q, L_W,
};
use zkml_reduction::resident::reduce::{committed_cast_discharge, CastReduceProof, CastSite};

/// A residual-stream frac: above 21, so the FTZ floor `2^(f−14)` is ABOVE one
/// integer step and the `|a| <= 255` rows are out of the alphabet — the regime
/// every real `attn.x2` / `layer.x3` / `mlp.out` site is in.
const F: u32 = 24;
const NR: usize = 2;
const NC: usize = 5;
const N: usize = 1 << (NR + NC);

/// The buffer: zeros, values inside the FTZ window (`|w| < 2^10` at `F = 24`,
/// they cast to ZERO), the window's edge, mid-range across several binades and
/// large values near `2^50` — what a real residual stream at frac 24 holds,
/// with alternating signs.
fn wide_at_frac() -> Vec<B> {
    (0..N as u64)
        .map(|i| {
            let mag: u64 = match i % 8 {
                0 => 0,
                1 => 1 + i * 7,                     // deep inside the FTZ window
                2 => (1 << 10) - 1 - (i % 3),       // just under the window's edge
                3 => (1 << 10) + (i % 5),           // just over it
                4 => (1 << 20) + i * 4_099,         // mid, several binades
                5 => (1 << 33) + i * 1_000_003,
                6 => (1 << 50) + i * 987_654_321,   // large: the `w` bound must hold
                _ => (3 << 27) + i * 65_537,
            };
            crate::wide::fixed_point_to_field::<B>(i % 3 == 1, mag, F)
        })
        .collect()
}

fn honest_out(wide: &[B]) -> Vec<Bf16> {
    crate::cast::cast_values::<B, Bf16>(wide, F)
}

fn out_field_claim(out: &[Bf16], point: Vec<E>) -> EvalClaim<E> {
    let f: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    EvalClaim { value: eval_base_at_ext(&f, &point), point }
}

fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

fn params() -> LeanParams {
    site_params_of::<Bf16>(F)
}

/// The production prover entry at a `CommittedEligible` bf16 site.
fn prove_site(
    p: &mut GpuPipeline,
    dev: &crate::gpu_pipeline::DeviceResident<B>,
    out: &[Bf16],
    claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, CastReduceProof<Bf16>) {
    crate::resident::reduce::cast_reduce_scaled::<Bf16>(
        CastSite::CommittedEligible, p, dev, out, NR, NC, F, F, claim, t,
    )
}

fn verify_site(claim: &EvalClaim<E>, t: &mut Transcript, pf: &CastReduceProof<Bf16>) -> Option<EvalClaim<E>> {
    zkml_reduction::resident::reduce::verify_cast_reduce_scaled::<Bf16>(
        CastSite::CommittedEligible, claim, NR + NC, F, F, t, pf,
    )
}

// ---------------------------------------------------------------------------
// 1. The arm engages under BOTH knobs and is a different protocol.
// ---------------------------------------------------------------------------

#[test]
fn the_bf16_site_takes_the_committed_discharge_under_both_knobs_and_the_reveal_otherwise() {
    let wide = wide_at_frac();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);

    // (a) The cast version alone — the pre-2026-09-15 arm — is the REVEAL here.
    let (reveal_pf, reveal_in) = {
        let _c = CommittedCastOverride::on(NR + NC);
        assert!(!committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, NR + NC, F));
        let mut t = Transcript::new(b"bf16-site");
        let (c, pf) = prove_site(&mut p, &dev, &out, &claim, &mut t);
        assert!(pf.committed.is_none() && pf.cast.revealed.len() == N, "version 1 alone keeps the reveal");
        let mut vt = Transcript::new(b"bf16-site");
        verify_site(&claim, &mut vt, &pf).expect("the reveal arm verifies");
        (pf, c)
    };
    // (b) The bf16 knob alone — no cast version — is ALSO the reveal.
    {
        let _b = CommittedBf16Override::on(true);
        assert!(!committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, NR + NC, F));
    }
    // (c) Both knobs: committed, nothing revealed, the claim is the true wide MLE
    //     at a POST-COMMITMENT point.
    let committed_pf = {
        let _c = CommittedCastOverride::on(NR + NC);
        let _b = CommittedBf16Override::on(true);
        assert!(committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, NR + NC, F));
        // …and the SITE clause still governs: a `RevealOnly` bf16 cast stays a reveal.
        assert!(!committed_cast_discharge::<Bf16>(CastSite::RevealOnly, NR + NC, F));
        let mut t = Transcript::new(b"bf16-site");
        let (c, pf) = prove_site(&mut p, &dev, &out, &claim, &mut t);
        assert!(pf.committed.is_some(), "both knobs: the discharge must be committed");
        assert!(pf.cast.revealed.is_empty(), "…and reveal nothing — that is the point");
        assert_eq!(pf.reveal_bytes, 0);
        assert_eq!(c.value, eval_base_at_ext(&wide, &c.point), "in-claim is the true wide MLE");
        assert_ne!(c.point, claim.point, "ρ must be post-commitment");
        assert_ne!(c.point, reveal_in.point, "…and a different transcript from the reveal arm's");
        let mut vt = Transcript::new(b"bf16-site");
        let v = verify_site(&claim, &mut vt, &pf).expect("the honest committed discharge must verify");
        assert_eq!((v.point, v.value), (c.point, c.value));
        pf
    };
    // (d) THE TWO MISMATCH ARMS. A verifier that derived "reveal" refuses the
    //     committed proof; one that derived "committed" refuses the reveal.
    {
        let _c = CommittedCastOverride::on(NR + NC);
        let mut vt = Transcript::new(b"bf16-site");
        assert!(verify_site(&claim, &mut vt, &committed_pf).is_none(), "committed proof, reveal reader: REFUSED");
    }
    {
        let _c = CommittedCastOverride::on(NR + NC);
        let _b = CommittedBf16Override::on(true);
        let mut vt = Transcript::new(b"bf16-site");
        assert!(verify_site(&claim, &mut vt, &reveal_pf).is_none(), "reveal proof, committed reader: REFUSED");
    }
    // (e) Off both knobs — the shipped default — not one byte moves: the same
    //     reveal proof shape, and the SIZE gate still applies with them on.
    assert!(!committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, 30, F), "defaults: never");
    {
        let _c = CommittedCastOverride::on(NR + NC + 1);
        let _b = CommittedBf16Override::on(true);
        assert!(!committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, NR + NC, F), "one bit under the size gate");
    }
}

// ---------------------------------------------------------------------------
// 2. Forgeries.
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    ProverRefused,
    VerifierRefused,
    Verified,
}

/// Prove a (possibly forged) witness at the site's parameters and run it
/// through the PRODUCTION verifier under both knobs.
fn prove_and_verify_witness(wit: &crate::committed_cast_lean::LeanWitness, claim: &EvalClaim<E>) -> Outcome {
    let _c = CommittedCastOverride::on(NR + NC);
    let _b = CommittedBf16Override::on(true);
    let p = params();
    let mut pt = Transcript::new(b"bf16-forge");
    crate::cast::absorb_cast_frac(&mut pt, F);
    let Some((_claims, lean)) =
        prove_from_witness(wit, NR + NC, &p, std::slice::from_ref(claim), &mut pt)
    else {
        return Outcome::ProverRefused;
    };
    let proof = CastReduceProof::<Bf16> {
        cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
        reveal_bytes: 0,
        committed: Some(zkml_reduction::cast::CommittedCastProof::new(lean)),
    };
    let mut vt = Transcript::new(b"bf16-forge");
    match verify_site(claim, &mut vt, &proof) {
        Some(_) => Outcome::Verified,
        None => Outcome::VerifierRefused,
    }
}

/// The next bf16 code up — a legal, different target.
fn next_code(q: Bf16) -> Bf16 {
    let bits = <Bf16 as Dyadic>::to_bits(q);
    <Bf16 as Dyadic>::from_bits(bits + 1)
}

/// Overwrite element `k`'s limb group with `val` MOD p through the limb split —
/// the forger's best shot: recomposition holds by construction, only the range
/// TABLE can refuse.
fn write_limbs(wit: &mut crate::committed_cast_lean::LeanWitness, grp: &Option<(usize, Vec<u32>)>, k: usize, val: i128) {
    if let Some((base, ws)) = grp {
        // Negative values wrap through the field: `embed` then re-split its
        // canonical representative, which is what a limb-splitting forger holds.
        let mut rest = ark_ff::PrimeField::into_bigint(embed_i128(val)).0[0] as u128;
        for (j, &w) in ws.iter().enumerate() {
            wit.cols[base + j][k] = B::from((rest & ((1u128 << w) - 1)) as u64);
            rest >>= w;
        }
    }
}

#[test]
fn a_forged_bf16_cast_is_refused_by_the_production_verifier() {
    let wide = wide_at_frac();
    let out = honest_out(&wide);
    let p = params();
    let lay = layout(&p);
    let mut rng = test_rng();
    let point = rand_point(NR + NC, &mut rng);
    let claim = out_field_claim(&out, point.clone());

    // CONTROL.
    let honest = build_witness(&wide, &out, &p).expect("honest witness");
    assert!(honest.exceptions.is_empty(), "a bf16 site cannot saturate");
    assert_eq!(prove_and_verify_witness(&honest, &claim), Outcome::Verified, "CONTROL");

    // (1) `w` bumped at one element: Z1.
    let mut w_bumped = build_witness(&wide, &out, &p).unwrap();
    w_bumped.cols[L_W][6] += B::from(1u64);
    assert_eq!(prove_and_verify_witness(&w_bumped, &claim), Outcome::VerifierRefused, "bumped w");

    // (2) THE ULP FORGERY at an element whose row has a non-zero half-ulp:
    //     swap the code for its neighbour, re-solve `U = hb' − (w − a')` so Z1
    //     holds EXACTLY, and let only the range half of the lookup refuse.
    // A NONZERO row with a non-zero half-ulp (the zero row's `hb` is the FTZ
    // window, and its neighbour code is bf16's subnormal shelf, not a row).
    let k = (0..N)
        .find(|&i| centered(honest.cols[L_A][i]) != 0 && centered(honest.cols[L_Q][i]) > 0)
        .expect("a nonzero row with hb > 0");
    let mut forged_out = out.clone();
    forged_out[k] = next_code(out[k]);
    let (a2, hb2) = pair_of(forged_out[k], &p).expect("the neighbour is a row");
    let mut ulp = build_witness(&wide, &out, &p).unwrap();
    let w_int = centered(ulp.cols[L_W][k]);
    let u2 = hb2 - (w_int - a2);
    let v2 = 2 * hb2 - u2;
    assert!(u2 < 0 || v2 < 0, "the forged residual must leave [0, 2hb] or this is not a forgery");
    ulp.cols[L_A][k] = embed_i128(a2);
    ulp.cols[L_Q][k] = embed_i128(hb2);
    write_limbs(&mut ulp, &lay.u_limb, k, u2);
    write_limbs(&mut ulp, &lay.v_limb, k, v2);
    let forged_claim = out_field_claim(&forged_out, point.clone());
    assert_eq!(
        prove_and_verify_witness(&ulp, &forged_claim),
        Outcome::VerifierRefused,
        "an off-by-one-ulp bf16 output with a re-solved U must PROVE and be refused by \
         the RANGE half of the lookup"
    );

    // (3) The claim tie.
    let bumped = EvalClaim { point: point.clone(), value: claim.value + E::from(1u64) };
    assert_eq!(prove_and_verify_witness(&honest, &bumped), Outcome::VerifierRefused, "claim tie");

    // (4) A non-empty exception list: on an alphabet that cannot saturate it is
    //     a free escape from Z1 for the listed element, so it is refused outright.
    let mut escaped = build_witness(&wide, &out, &p).unwrap();
    escaped.cols[L_W][6] += B::from(1u64);
    escaped.exceptions.push(6);
    assert_eq!(prove_and_verify_witness(&escaped, &claim), Outcome::VerifierRefused, "exception escape");

    // (5) A SUB-FTZ target. `w` inside the flush window, and a target equal to
    //     its exact (unflushed) bf16 value — a valid `Bf16` struct the REVEAL
    //     arm's `rounding_ok` ACCEPTS. This arm has no such row: the alphabet is
    //     the FTZ'd grid, which is what makes `bf16_alphabet_frac` a theorem
    //     rather than a declaration.
    let j = (0..N).find(|&i| {
        let (_, m) = crate::wide::decompose_exact_dyadic::<B>(wide[i], F, 62).unwrap();
        m > 0 && m < (1 << (F - 14))
    })
    .expect("an element inside the FTZ window");
    let (sgn, m) = crate::wide::decompose_exact_dyadic::<B>(wide[j], F, 62).unwrap();
    assert_eq!(out[j], Bf16::ZERO, "the honest cast FLUSHES it");
    let unflushed = {
        // exact bf16 of `m·2^-F`: normalise `m` to 8 significant bits.
        let lz = 63 - (m as u64).leading_zeros(); // bitlen − 1
        let k = lz as i32 - 7 - F as i32;
        let mant = if lz >= 7 { m >> (lz - 7) } else { m << (7 - lz) };
        Bf16 { sign: sgn, exp: (k + 127 + 7) as u8, mantissa: (mant - 128) as u8 }
    };
    assert!(unflushed.is_canonical());
    assert!(
        crate::cast::rounding_ok(sgn, m, F, unflushed),
        "the REVEAL arm accepts the unflushed target — the laxity this arm removes"
    );
    let mut sub = out.clone();
    sub[j] = unflushed;
    assert!(pair_of(unflushed, &p).is_none(), "…but it is not a row of the bf16 alphabet");
    assert!(build_witness(&wide, &sub, &p).is_none(), "…so no witness exists for it");
}

// ---------------------------------------------------------------------------
// 3. The alphabet is the FTZ'd grid at frac f, and its acceptance is rounding_ok's.
// ---------------------------------------------------------------------------

#[test]
fn the_bf16_alphabet_is_the_ftz_grid_at_the_site_frac_and_bounds_the_ledger_row() {
    let mut rng = test_rng();
    for f in [5u32, 13, 14, 18, 21, 24, 40, 54] {
        let p = site_params_of::<Bf16>(f);
        assert!(p.supported(), "f = {f}");
        assert_eq!(p.alphabet, Alphabet::Bf16);
        let rows = alphabet_pairs(&p);
        assert!(rows.len() <= 2 * (255 + 128 * BF16_J_MAX as usize) + 1, "f = {f}: {} rows", rows.len());
        let floor: i128 = if f >= 14 { 1i128 << (f - 14) } else { 1 };
        let mut worst_frac = 0u32;
        for &(a, hb) in &rows {
            let (a, hb) = (centered(a), centered(hb));
            if a == 0 {
                assert_eq!(hb, p.bf16_hb_zero(), "f = {f}: the zero row's half-ulp is the FTZ window");
                continue;
            }
            let mag = a.unsigned_abs();
            assert!(mag >= floor as u128, "f = {f}: row {a} is below the FTZ floor");
            // ≤ 8 significant bits.
            let bitlen = 128 - mag.leading_zeros();
            assert!(bitlen <= 8 || mag.trailing_zeros() >= bitlen - 8, "f = {f}: row {a} has > 8 significant bits");
            // hb is the half-ulp: 2^(bitlen−9) for |a| ≥ 256, 0 below.
            let want_hb = if bitlen >= 9 { 1i128 << (bitlen - 9) } else { 0 };
            assert_eq!(hb, want_hb, "f = {f}: row {a}'s half-ulp");
            // The row IS a bf16 value with k ≥ K_MIN, and the ledger bound holds.
            let k = bitlen as i32 - 8 - f as i32;
            assert!(k >= BF16_K_MIN, "f = {f}: row {a} has k = {k} < {BF16_K_MIN}");
            let q = <Bf16 as Dyadic>::quantize_dyadic(a < 0, mag as u64, -(f as i32));
            assert_eq!(pair_of(q, &p), Some((a, hb)), "f = {f}: the row's own value maps back to it");
            worst_frac = worst_frac.max(crate::scale::quantized_frac(&[q]).get());
        }
        assert!(
            worst_frac <= bf16_alphabet_frac(f),
            "f = {f}: quantized_frac over the alphabet is {worst_frac}, bound {}",
            bf16_alphabet_frac(f)
        );
        // …and TIGHT at every real residual frac (f ≥ 21 and rows on the finest grid).
        if f >= 21 {
            assert_eq!(worst_frac, 21, "f = {f}: the bound is attained on the alphabet");
        }

        // Acceptance ≡ `rounding_ok`, on honest (w, target) pairs and on the
        // neighbour codes, for random w across the whole `w` budget.
        for _ in 0..400 {
            let bits = 1 + (u64::rand(&mut rng) % 61) as u32;
            let m = u64::rand(&mut rng) & ((1u64 << bits) - 1);
            let sgn = bool::rand(&mut rng);
            let honest = <Bf16 as Dyadic>::quantize_dyadic(sgn, m, -(f as i32));
            let w = if sgn { -(m as i128) } else { m as i128 };
            for t in [honest, next_code(honest)] {
                let ok_reveal = crate::cast::rounding_ok(sgn, m, f, t);
                let ok_row = pair_of(t, &p).is_some_and(|(a, hb)| (w - a).abs() <= hb);
                // The committed arm accepts a SUBSET of what the reveal accepts…
                assert!(!ok_row || ok_reveal, "f = {f}: committed accepts what the reveal refuses");
                // …and everything the honest quantizer produces.
                if t == honest {
                    assert!(ok_row, "f = {f}: the honest target of {w} at frac {f} must be accepted");
                }
            }
        }
    }
    // The columns and slots the arm costs, stated once (release numbers below).
    let p = params();
    let (sl, widths) = slots(&p);
    println!(
        "[M] bf16 Design L at f = {F}: {} data columns, {} LogUp slots, range widths {:?}, {} alphabet rows",
        layout(&p).n_cols,
        sl.len(),
        widths,
        alphabet_pairs(&p).len()
    );
}

// ---------------------------------------------------------------------------
// 4. The cost, both arms, one window.
// ---------------------------------------------------------------------------

/// Prints, never asserts a wall-clock number (`issue_37_the_cost_of_admitting_
/// the_rope_cast_sites`'s rule). Asserts the SHAPE: the committed arm's flat
/// term amortises across the sweep.
#[test]
fn the_bf16_arm_cost_both_arms_one_window() {
    use std::time::Instant;
    use zkml_reduction::committed_cast_lean::CastFtreeOverride;
    use zkml_reduction::proof_codec::ProofWire;
    let mut rng = test_rng();
    println!("[C] n_vars | reveal B | logup B | ftree B | reveal ms | logup ms | ftree ms | vfy reveal/logup/ftree ms");
    let mut per_elem: Vec<(usize, f64)> = Vec::new();
    for nv in [12usize, 15, 18] {
        let (nr, nc) = (2usize, nv - 2);
        let n = 1usize << nv;
        let wide: Vec<B> = (0..n as u64)
            .map(|i| {
                let mag = (1u64 << 12) + (i % 8191) * 8191 + ((i % 7) << 30);
                crate::wide::fixed_point_to_field::<B>(i % 3 == 0, mag, F)
            })
            .collect();
        let out = honest_out(&wide);
        let claim = out_field_claim(&out, rand_point(nv, &mut rng));
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);
        let mut arm = |cast: bool, bf16: bool, ftree: bool| -> (usize, f64, f64) {
            let _c = cast.then(|| CommittedCastOverride::on(nv));
            let _b = CommittedBf16Override::on(bf16);
            let _f = CastFtreeOverride::on(ftree);
            let mut t = Transcript::new(b"bf16-cost");
            let t0 = Instant::now();
            let (_, pf) = crate::resident::reduce::cast_reduce_scaled::<Bf16>(
                CastSite::CommittedEligible, &mut p, &dev, &out, nr, nc, F, F, &claim, &mut t,
            );
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(pf.committed.is_some(), cast && bf16);
            let mut b = Vec::new();
            pf.put(&mut b);
            let mut vt = Transcript::new(b"bf16-cost");
            let t1 = Instant::now();
            zkml_reduction::resident::reduce::verify_cast_reduce_scaled::<Bf16>(
                CastSite::CommittedEligible, &claim, nv, F, F, &mut vt, &pf,
            )
            .expect("verifies");
            (b.len(), ms, t1.elapsed().as_secs_f64() * 1e3)
        };
        let (rb, rms, rv) = arm(false, false, false);
        let (lb, lms, lv) = arm(true, true, false);
        let (fb, fms, fv) = arm(true, true, true);
        println!(
            "[C] {nv:>6} | {rb:>8} | {lb:>7} | {fb:>7} | {rms:>9.1} | {lms:>8.1} | {fms:>8.1} | {rv:.1}/{lv:.1}/{fv:.1}"
        );
        per_elem.push((nv, lb as f64 / n as f64));
    }
    let (lo, hi) = (per_elem[0].1, per_elem[per_elem.len() - 1].1);
    println!("[C] committed (LogUp) bytes/element: {lo:.2} at 2^12 -> {hi:.2} at 2^18");
    assert!(hi < lo / 4.0, "the flat term must amortise: {lo:.2} -> {hi:.2} B/element");
}
