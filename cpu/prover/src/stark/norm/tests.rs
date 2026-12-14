#![cfg(test)]
use super::*;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{HyraxPcs, LigeroPcs, MultilinearPcs};
use crate::pcs;
use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_poly::Polynomial;
use ark_std::test_rng;

// ───────────────────────────────────────────────────────────────────────
// T1 / T10 gates: the RMSNorm row-scale certificate over Goldilocks.
//
// These are the gates the sweep found MISSING. Its measurement was that
// tightening all four vacuous caps at once left the suite at
// "934 passed / 0 failed" byte-identical — i.e. nothing in the repo
// distinguished a working cap from a vacuous one, so a green suite was not
// evidence. Each gate below is therefore fed FIELD-WRAPPING inputs, not
// boundary values, and each was mutation-checked by reverting its fix.
// ───────────────────────────────────────────────────────────────────────

/// The magnitude bound clause (2) is handed must be one the FIELD can act on.
///
/// Mutation-checked: deleting clause (2a) from `reduce::check_rsqrt_approx`
/// (or restoring the literal `63`) turns the two `!` assertions true and this
/// gate goes RED. A boundary-value test would not: 63 and 64 are ACCEPTED by
/// `decompose_exact_dyadic`, which is exactly why the defect survived.
#[test]
fn rsqrt_clause2_refuses_a_bound_the_field_cannot_enforce() {
    use crate::reduce::{check_rsqrt_approx, rsqrt_magnitude};
    let (r_frac, s_frac, acc) = (16u32, 21u32, 8u32);
    let s_mag = 3_145_729u64; // ~1.5
    let s: Goldilocks = wide::fixed_point_to_field(false, s_mag, s_frac);
    let rm = rsqrt_magnitude((s_mag as f64) * 2f64.powi(-(s_frac as i32)), r_frac);

    // The honest certificate under an EFFECTIVE bound: accepted.
    let good = wide::effective_magnitude_bound_ceiling::<Goldilocks>();
    assert_eq!(good, 62, "Goldilocks' centered representative caps at 2^63 - 2^31");
    assert!(check_rsqrt_approx::<Goldilocks>(s, rm, r_frac, s_frac, acc, good), "honest certificate rejected");

    // The SAME honest certificate under the widths that cannot reject
    // anything over this field: refused, because a predicate that cannot
    // reject is not a check.
    for vacuous in [63u32, 64, 65, 127] {
        assert!(
            !wide::magnitude_bound_is_effective::<Goldilocks>(vacuous),
            "{vacuous} must be recognised as vacuous over Goldilocks"
        );
        assert!(
            !check_rsqrt_approx::<Goldilocks>(s, rm, r_frac, s_frac, acc, vacuous),
            "clause (2) accepted under the vacuous bound {vacuous} — the T1 defect"
        );
    }
    // …and over BN254 the same widths are NOT all vacuous: the guard is a
    // question asked of the field, not a hard-coded constant. This is the row
    // that would have caught the original Goldilocks port.
    assert!(wide::magnitude_bound_is_effective::<Fr>(63));
    assert!(!wide::magnitude_bound_is_effective::<Fr>(64));
}

/// EXECUTED FORGERY, now refused: a whole 16-row RMSNorm site's row scales,
/// certified on top of the TRUE, sum-check-bound `sum_sq` by re-declaring
/// `in_frac`.
///
/// This is `REDTEAM_SWEEP_TWINS.md` probe P4, promoted to a gate. The inputs
/// are FIELD-WRAPPING by construction: at the forger's `in_frac = 36` the
/// honest integer mean-square of row 0 is 8047964815913205343715329
/// = 436281·p, and the pre-fix verifier decoded that alias to 866564941081565128
/// and certified `r = 418` against an honest `r ≈ 0.137` — a 3046× move on
/// every one of the 16 rows.
///
/// Mutation log (each reverted after):
///   * restore `63` in clause (2)              -> RED (forgery accepted, 3046×)
///   * clamp `s_mag_bits` to the field ceiling -> RED (forgery accepted, 6.5e4×)
///   * `MEAN_SQUARE_HEADROOM_BITS` 13 -> 30    -> RED (forgery accepted)
#[test]
fn rsqrt_refuses_a_whole_rmsnorm_site_forged_by_field_wraparound() {
    use crate::reduce::rsqrt_magnitude;
    let acc = 8u32;
    for &(n_col, rows, f0) in &[(3usize, 4usize, 9u32), (4, 8, 9), (5, 16, 9)] {
        let cols = 1usize << n_col;
        // An honest activation: integer mantissas at frac f0.
        let x_int: Vec<i64> =
            (0..rows * cols).map(|i| (((i as i64 * 7919) % 4096) - 2048) * 3).collect();
        let x: Vec<Goldilocks> = x_int
            .iter()
            .map(|&m| wide::fixed_point_to_field::<Goldilocks>(m < 0, m.unsigned_abs(), f0))
            .collect();
        // `sum_sq` is what the sum-check binds: the forger CANNOT move it.
        let sum_sq: Vec<Goldilocks> = (0..rows)
            .map(|r| x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum())
            .collect();
        let inv_n = wide::pow2::<Goldilocks>(-(n_col as i32));

        // Exactly what every RMSNorm verifier computes, at a DECLARED in_frac.
        let certify = |in_frac: u32, k: u32| -> Option<Vec<u64>> {
            let p = RmsNormParams {
                n_col, in_frac, r_frac: k, eps_magnitude: RMSNORM_EPS_MAGNITUDE, accuracy_bits: acc,
            };
            let ms_frac = p.ms_frac();
            if 2 * k + ms_frac >= 127 {
                return None;
            }
            let eps: Goldilocks = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let s = sum_sq[r] * inv_n + eps;
                let (sign, mag) = wide::decompose_exact_dyadic::<Goldilocks>(s, ms_frac, 63)?;
                if sign || mag == 0 {
                    return None;
                }
                let rm = rsqrt_magnitude((mag as f64) * 2f64.powi(-(ms_frac as i32)), k);
                if rm < 1 || !p.check_rsqrt_at::<Goldilocks>(s, rm, ms_frac) {
                    return None;
                }
                out.push(rm);
            }
            Some(out)
        };

        // COMPLETENESS first: the honest declaration still certifies.
        let (hk, hv) = (0..=40u32)
            .find_map(|k| certify(f0, k).map(|v| (k, v)))
            .unwrap_or_else(|| panic!("honest site n_col={n_col} no longer certifies"));
        let honest_r0 = hv[0] as f64 * 2f64.powi(-(hk as i32));

        // SOUNDNESS: no over-declared `in_frac` certifies a MATERIALLY
        // different row scale for the whole site.
        for j in (f0 + 1)..=60 {
            for k in 0..=40u32 {
                if let Some(v) = certify(j, k) {
                    let r0 = v[0] as f64 * 2f64.powi(-(k as i32));
                    assert!(
                        (r0 / honest_r0).max(honest_r0 / r0) < 2.0,
                        "site n_col={n_col}: in_frac={j} r_frac={k} certified r0={r0:.5e} \
                         against the honest {honest_r0:.5e} — a {:.3e}x move on a TRUE sum_sq",
                        r0 / honest_r0
                    );
                }
            }
        }
    }
}

/// The two ends `MEAN_SQUARE_HEADROOM_BITS` is pinned between, so a future
/// tweak has to notice which one it breaks.
#[test]
fn mean_square_headroom_is_pinned_at_both_ends() {
    // TOP: real Llama-3.2-1B's `final_norm` (in_frac 19, d_model 2048) must
    // still be a statement clause (2a) admits — this is the checkpoint the
    // repo proves end to end.
    let real = RmsNormParams {
        n_col: 11, in_frac: 19, r_frac: 16, eps_magnitude: RMSNORM_EPS_MAGNITUDE, accuracy_bits: 8,
    };
    assert_eq!(real.ms_frac(), 49);
    assert_eq!(real.s_mag_bits::<Goldilocks>(), 62);
    assert!(
        wide::magnitude_bound_is_effective::<Goldilocks>(real.s_mag_bits::<Goldilocks>()),
        "raising MEAN_SQUARE_HEADROOM_BITS above 13 rejects the real checkpoint"
    );
    // BOTTOM: the forger's own declaration (probe P4's in_frac = 36 at
    // n_col = 5) must NOT be admissible at all.
    let forged = RmsNormParams {
        n_col: 5, in_frac: 36, r_frac: 0, eps_magnitude: RMSNORM_EPS_MAGNITUDE, accuracy_bits: 8,
    };
    assert_eq!(forged.ms_frac(), 77);
    assert!(
        !wide::magnitude_bound_is_effective::<Goldilocks>(forged.s_mag_bits::<Goldilocks>()),
        "the wrap regime must be refused before a single row is decoded"
    );
}

/// **WHAT `s_mag_bits = 62` MEANS, AT THE REAL CHECKPOINT'S OWN OPERATING
/// POINT** — row 1 of `full_zkp_training@8ce4b36f:cpu/docs/findings/field-bound-sweep-2026-09-23.md`.
///
/// The test above pins that the real `final_norm` (`in_frac` 19, `n_col` 11)
/// lands on 62 and that clause (2a) still admits it. This pins what 62 BUYS:
/// over Goldilocks it is one bit under `(p−1)/2`, so the cap admits ≈0.500 of
/// uniformly-random field elements once the sign alias is counted — a coin flip
/// per row, which is the repo's own words for it
/// (`field_bound.rs`, "EFFECTIVE is not the same as STRONG").
///
/// **The magnitude cap therefore contributes nothing at this operating point;
/// what carries the argument is the sum-check.** `rowscale_certify` runs
/// `check_rsqrt_at` on an `s` built from the REVEALED `sum_sq` and then binds
/// that vector to `x`'s true row sums of squares, which is why T1's forgery had
/// to move the DECLARATION rather than `s`. That is an argument, and until this
/// test the tree had no gate that said it.
///
/// **Why it is a test and not a `field_bound!` declaration.** The macro declares
/// a CONSTANT width, and every other magnitude cap in the tree goes through it
/// (`MAX_MAG_BITS`, `ATTN_EXP_MAX_DELTA_BITS`, `ATTN_EXP_MAG_BITS`,
/// `FAITHFUL_SILU_MAG_BITS`, `FINEST_FRAC_MAG_BITS`), each with its
/// `max_admitted_fraction` stated and a generated
/// `bound_admits_a_small_enough_fraction` gate. `s_mag_bits` is
/// `2·in_frac + n_col + MEAN_SQUARE_HEADROOM_BITS`, a function of two RUNTIME
/// parameters, so no constant declaration expresses it. This is that generated
/// gate, written by hand at the operating point that matters.
#[test]
fn the_mean_square_cap_admits_half_the_field_at_the_real_checkpoint() {
    use zkml_reduction::field_bound::admitted_fraction;
    let real = RmsNormParams {
        n_col: 11, in_frac: 19, r_frac: 16, eps_magnitude: RMSNORM_EPS_MAGNITUDE, accuracy_bits: 8,
    };
    assert_eq!(
        real.s_mag_bits::<Goldilocks>(),
        62,
        "the real final_norm operates the mean-square cap AT the field ceiling"
    );
    let f = admitted_fraction::<Goldilocks>(real.s_mag_bits::<Goldilocks>());
    assert!(
        f > 0.49,
        "the cap admits {f:.3} of Goldilocks at the real checkpoint's own parameters. If this \
         ever drops, something made the bound ANALYTIC (the priced, unbuilt fix: \
         `ceil(log2(d_model·max|x|^2)) + ms_frac` instead of `ms_frac + 13`) — update the \
         number and say so, do not delete the row"
    );
    // NOT a constant: a coarser buffer at the same width is a real bound. 2·9 +
    // 11 + 13 = 42, i.e. ~2^-21 of the field, which is what a cap that bites
    // looks like.
    let coarse = RmsNormParams { in_frac: 9, ..real };
    assert_eq!(coarse.s_mag_bits::<Goldilocks>(), 42);
    assert!(
        admitted_fraction::<Goldilocks>(coarse.s_mag_bits::<Goldilocks>()) < 1e-6,
        "the same clause at ms_frac 29 is a real bound — the weakness is the OPERATING POINT, \
         not the clause"
    );
}

/// T10: `RmsNormParams` is now BOUND — absorbed under a tag, and validated by
/// EQUALITY against what the verifier already holds.
#[test]
fn rmsnorm_params_are_absorbed_and_validated_by_equality() {
    let honest = RmsNormParams {
        n_col: 5, in_frac: 9, r_frac: 11, eps_magnitude: RMSNORM_EPS_MAGNITUDE, accuracy_bits: 8,
    };
    assert_eq!(honest.check_bound_to(5, 9, 8), Ok(()));

    // Every field a prover could move is refused, and refused AT ITS OWN SITE
    // (a rejection for the wrong reason is not a passing gate).
    assert_eq!(
        RmsNormParams { in_frac: 36, ..honest }.check_bound_to(5, 9, 8),
        Err(RmsParamFault::InFrac { declared: 36, derived: 9 })
    );
    assert_eq!(
        RmsNormParams { n_col: 4, ..honest }.check_bound_to(5, 9, 8),
        Err(RmsParamFault::NCol { declared: 4, derived: 5 })
    );
    assert_eq!(
        RmsNormParams { eps_magnitude: 1 << 40, ..honest }.check_bound_to(5, 9, 8),
        Err(RmsParamFault::Eps { declared: 1 << 40, derived: 1 })
    );
    // UNDER-declaring the certificate's own strength is the attack, so this
    // is an equality and not a `<=`.
    assert_eq!(
        RmsNormParams { accuracy_bits: 0, ..honest }.check_bound_to(5, 9, 8), // CENSUS-EXEMPT: negative fixture
        Err(RmsParamFault::Accuracy { declared: 0, derived: 8 })
    );

    // …and the FLOOR row, which is the one the callers with nothing to state
    // an equality against actually get. Under the floor: refused, naming the
    // field. At or above it: admitted, because over-declaring is a strictly
    // NARROWER band and the 12/14/16 sites must keep working.
    //
    // Mutation-checked: deleting the floor row from
    // `check_geometry_bound_to` turns the first loop's assertions false. The
    // `check_bound_to` equality row above does NOT cover it — that row is fed
    // a derived `8` and would keep passing.
    for acc in 0..RSQRT_ACCURACY_BITS {
        let weak = RmsNormParams { accuracy_bits: acc, ..honest }; // CENSUS-EXEMPT: negative fixture
        assert_eq!(
            weak.check_geometry_bound_to(5, 9),
            Err(RmsParamFault::Accuracy { declared: acc, derived: RSQRT_ACCURACY_BITS }),
            "a statement declaring accuracy_bits = {acc} was admitted on its face"
        );
    }
    for acc in [RSQRT_ACCURACY_BITS, 12, 14, 16] {
        assert_eq!(
            RmsNormParams { accuracy_bits: acc, ..honest }.check_geometry_bound_to(5, 9),
            Ok(()),
            "over-declaring accuracy_bits = {acc} must stay admissible"
        );
    }

    // The absorb is a real binding: two different statements must not produce
    // the same transcript state, and neither must two different LISTS.
    let chal = |f: &dyn Fn(&mut Transcript)| {
        let mut t = Transcript::new(b"rms-params-gate");
        f(&mut t);
        t.challenge_field_element::<Goldilocks>()
    };
    let moved = RmsNormParams { in_frac: 36, ..honest };
    assert_ne!(chal(&|t| honest.absorb(t)), chal(&|t| moved.absorb(t)));
    assert_ne!(
        chal(&|t| absorb_rms_params_list(t, &[honest])),
        chal(&|t| absorb_rms_params_list(t, &[honest, honest])),
        "the list length must be framed, or [a] and [a,a] collide"
    );
}


/// Open a virtual poly's claim against its committed anchor over `pcs`.
fn anchor_ok<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    prover: &P::Prover,
    comm: &P::Commitment,
    claim: &EvalClaim<F>,
    n_vars: usize,
) -> bool {
    let mut ot = Transcript::new(b"stark-norm-anchor");
    pcs.absorb_commitment(comm, &mut ot);
    let (val, op) = pcs.open(prover, &claim.point, &mut ot);
    if val != claim.value {
        return false;
    }
    let mut vt = Transcript::new(b"stark-norm-anchor");
    pcs.absorb_commitment(comm, &mut vt);
    pcs.verify(comm, &claim.point, claim.value, &op, n_vars, &mut vt)
}

fn run_rmsnorm<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, tamper: bool) -> bool {
    let mut rng = test_rng();
    let p = RmsNormParams { n_col: 3, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let d = 1usize << p.n_col;

    // x = small dyadics at in_frac; x_field/x_real consistent.
    let x_int: Vec<i64> = (0..d).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let fld = |v: i64| if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
    let inv2f = wide::pow2::<F>(-(p.in_frac as i32));
    let x_evals: Vec<F> = x_int.iter().map(|&v| fld(v) * inv2f).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();

    // Forward: r = rsqrt(mean(x²)+eps); y = x·r.
    let ms_frac = p.ms_frac();
    let s_real = x_real.iter().map(|v| v * v).sum::<f64>() / d as f64
        + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
    let r_mag = (1.0 / s_real.sqrt() * 2f64.powi(p.r_frac as i32)).round() as u64;
    let r_field: F = wide::fixed_point_to_field(false, r_mag, p.r_frac);
    let y_evals: Vec<F> = x_evals.iter().map(|&xi| xi * r_field).collect();

    let (x_prover, x_c) = pcs.commit(&x_evals, p.n_col);

    let y_point: Vec<F> = (0..p.n_col).map(|_| F::rand(&mut rng)).collect();
    let y_value = mle(p.n_col, y_evals).evaluate(&y_point);
    let y_claim = EvalClaim { point: y_point.clone(), value: y_value };

    let mut pt = Transcript::new(b"stark-rmsnorm");
    let (x_claim, proof) = prove_rmsnorm_chained(&x_evals, &x_real, &p, &y_claim, &mut pt);

    let verify_y = if tamper {
        EvalClaim { point: y_point, value: y_value + F::from(1u64) }
    } else {
        y_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-rmsnorm");
    match verify_rmsnorm_chained(&p, &verify_y, &mut vt, &proof) {
        Some(x_v) => {
            if tamper {
                return false; // should have rejected
            }
            (x_v.point.clone(), x_v.value) == (x_claim.point, x_claim.value)
                && anchor_ok(pcs, &x_prover, &x_c, &x_v, p.n_col)
        }
        None => tamper,
    }
}

fn run_rope<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, n_dim_vars: usize, tamper: bool) -> bool {
    let mut rng = test_rng();
    let d = 1usize << n_dim_vars;
    let fld = |v: i64| if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };

    // x: 1×d small integers.
    let x_int: Vec<i64> = (0..d).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect();
    let x_evals: Vec<F> = x_int.iter().map(|&v| fld(v)).collect();
    let x = Matrix::new(x_evals.clone(), 0, n_dim_vars);

    // Public RoPE-shaped rotation (θ=90° on each pair, exact ±1):
    // R[2i][2i+1] = 1, R[2i+1][2i] = -1, else 0. y_j = Σ_k x_k R[k][j].
    let mut r_evals = vec![F::zero(); d * d];
    for i in 0..d / 2 {
        r_evals[(2 * i) * d + (2 * i + 1)] = F::from(1u64); // R[2i][2i+1]=+1
        r_evals[(2 * i + 1) * d + (2 * i)] = -F::from(1u64); // R[2i+1][2i]=-1
    }
    let rope = Matrix::new(r_evals, n_dim_vars, n_dim_vars); // d×d
    let y_evals: Vec<F> = (0..d)
        .map(|j| (0..d).fold(F::zero(), |acc, k| acc + x_evals[k] * rope.get(k, j)))
        .collect();

    let (x_prover, x_c) = pcs.commit(&x_evals, n_dim_vars);

    let y_point: Vec<F> = (0..n_dim_vars).map(|_| F::rand(&mut rng)).collect();
    let y_value = mle(n_dim_vars, y_evals).evaluate(&y_point);
    let y_claim = EvalClaim { point: y_point.clone(), value: y_value };

    let mut pt = Transcript::new(b"stark-rope");
    let (x_claim, proof) = prove_rope_chained(&x, &rope, &y_claim, &mut pt);

    let verify_y = if tamper {
        EvalClaim { point: y_point, value: y_value + F::from(1u64) }
    } else {
        y_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-rope");
    match verify_rope_chained(&rope, &verify_y, &mut vt, &proof) {
        Some(x_v) => {
            if tamper {
                return false;
            }
            (x_v.point.clone(), x_v.value) == (x_claim.point, x_claim.value)
                && anchor_ok(pcs, &x_prover, &x_c, &x_v, n_dim_vars)
        }
        None => tamper,
    }
}

#[test]
fn rmsnorm_chained_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run_rmsnorm::<Goldilocks, _>(&pcs, false), "ligero/gl honest");
    assert!(run_rmsnorm::<Goldilocks, _>(&pcs, true), "ligero/gl tampered rejected");
}

#[test]
fn rmsnorm_chained_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(3, &mut rng) };
    assert!(run_rmsnorm::<Fr, _>(&pcs, false), "hyrax honest");
    assert!(run_rmsnorm::<Fr, _>(&pcs, true), "hyrax tampered rejected");
}

#[test]
fn rope_chained_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run_rope::<Goldilocks, _>(&pcs, 3, false), "ligero/gl honest");
    assert!(run_rope::<Goldilocks, _>(&pcs, 3, true), "ligero/gl tampered rejected");
}

#[test]
fn rope_chained_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(3, &mut rng) };
    assert!(run_rope::<Fr, _>(&pcs, 3, false), "hyrax honest");
    assert!(run_rope::<Fr, _>(&pcs, 3, true), "hyrax tampered rejected");
}

/// Multi-row (S-query) RMSNorm: 2 rows, each RMS-normed by its own rsqrt.
#[test]
fn rmsnorm_matrix_chained_verifies_and_rejects() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;
    let mut rng = test_rng();
    let (n_row_vars, n_col) = (1usize, 3usize); // 2 rows x 8 cols
    let p = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let fld = |v: i64| if v >= 0 { Bn::from(v as u64) } else { -Bn::from((-v) as u64) };
    let inv2 = wide::pow2::<Bn>(-(p.in_frac as i32));
    let x_int: Vec<i64> = (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let x_evals: Vec<Bn> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();
    // per-row y = x·r using the same fixed-point rsqrt the prover derives.
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let mut y = vec![Bn::from(0u64); rows * cols];
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: Bn = row.iter().map(|&v| v * v).sum();
        let s_field = ss * wide::pow2::<Bn>(-(n_col as i32)) + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: Bn = wide::fixed_point_to_field(false, rm, p.r_frac);
        for c in 0..cols {
            y[r * cols + c] = x_evals[r * cols + c] * rf;
        }
    }
    let point: Vec<En> = (0..n_row_vars + n_col).map(|_| En::new(Bn::rand(&mut rng), Bn::rand(&mut rng))).collect();
    let y_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y, &point) };

    let mut pt = Transcript::new(b"rmsnorm-matrix");
    let (x_claim, proof) = prove_rmsnorm_matrix_chained_ext(&x_evals, &x_real, &p, n_row_vars, &y_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_evals, &x_claim.point), "x claim matches x MLE");
    let mut vt = Transcript::new(b"rmsnorm-matrix");
    let out = verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &y_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((out.point, out.value), (x_claim.point, x_claim.value));

    let mut bad = proof;
    bad.x_final_b += En::new(Bn::from(1u64), Bn::from(0u64));
    let mut vt2 = Transcript::new(b"rmsnorm-matrix");
    assert!(verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &y_claim, &mut vt2, &bad).is_none());
}

/// RED TEAM ROUND 11 — `eps_magnitude` is a MULTIPLICATIVE KNOB on every row
/// scale, and on the host `_ext` family nothing derived it.
///
/// `RmsNormParams` reaches ~15 verify structs. The resident family validates
/// it up front — `RmsNormParams::check_geometry_bound_to` is an equality
/// against the constant `RMSNORM_EPS_MAGNITUDE = 1` — and that function has
/// exactly three call sites in the tree, ALL resident. The host `_ext`
/// family has no validation preamble at all: `verify_rmsnorm_matrix_chained_ext`
/// only `absorb`ed the struct and then spent `p.eps_magnitude` at face value.
/// Round 10's class again, and the same shape as its closing paragraph — the
/// fix existed one directory over.
///
/// The forgery is not a witness patch. The whole forward is BUILT at the
/// declared eps: `s = mean(x²) + eps`, the rsqrt certificate honestly
/// certifies `r ≈ 1/√s` for that `s`, both sum-checks are true, and
/// `y = x·r` is the output the lie produces — so the proof is internally
/// consistent at any eps and only a check on the parameter itself can
/// refuse it. Every RMSNorm output in the model (attention `n1`, MLP
/// `normed`, the final norm) is scaled by the resulting factor.
///
/// Measured here: at eps = 1.0 against a mean square of ~0.02 the row scale
/// moves 3.8x (241492 -> 63248 at `r_frac = 16`); the gate runs eps = 16.0,
/// which moves it ~15x. The ceiling is clause (2c)'s
/// `s_mag < 2^(ms_frac+13)`, so ~13 binades were available.
///
/// Fixed in the SHARED primitive rather than per-caller: the eps equality
/// and the `accuracy_bits` floor need no derived value, so they belong
/// inside `verify_rmsnorm_matrix_chained_ext` where all ~15 structs inherit
/// them at once. `n_col` was already pinned by the claim arity. `in_frac`
/// does need a derived value and is NOT closed here — see REDTEAM_ROUND11.md.
#[test]
fn the_rmsnorm_verifier_refuses_an_epsilon_that_is_not_the_public_constant() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;

    // The whole forward, at whatever epsilon is declared. Returns the
    // per-row scales the run produced, whether the verifier accepted, and
    // the artefacts the accuracy-floor arm below re-presents.
    let run_at = |eps_magnitude: u64| -> (Vec<u64>, bool, RmsNormMatrixProofExt, EvalClaim<En>, RmsNormParams, usize) {
        let mut rng = test_rng();
        let (n_row_vars, n_col) = (1usize, 3usize);
        let p = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude, accuracy_bits: 8 };
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let fld = |v: i64| if v >= 0 { Bn::from(v as u64) } else { -Bn::from((-v) as u64) };
        let inv2 = wide::pow2::<Bn>(-(p.in_frac as i32));
        let x_int: Vec<i64> =
            (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
        let x_evals: Vec<Bn> = x_int.iter().map(|&v| fld(v) * inv2).collect();
        let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();
        let ms_frac = 2 * p.in_frac + n_col as u32;
        let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
        let mut y = vec![Bn::from(0u64); rows * cols];
        let mut scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &x_evals[r * cols..(r + 1) * cols];
            let ss: Bn = row.iter().map(|&v| v * v).sum();
            let s_field = ss * wide::pow2::<Bn>(-(n_col as i32)) + eps_field;
            let rr = &x_real[r * cols..(r + 1) * cols];
            let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64
                + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
            let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
            scales.push(rm);
            let rf: Bn = wide::fixed_point_to_field(false, rm, p.r_frac);
            for c in 0..cols {
                y[r * cols + c] = x_evals[r * cols + c] * rf;
            }
        }
        let point: Vec<En> =
            (0..n_row_vars + n_col).map(|_| En::new(Bn::rand(&mut rng), Bn::rand(&mut rng))).collect();
        let y_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y, &point) };
        let mut pt = Transcript::new(b"rmsnorm-matrix");
        let (_x_claim, proof) =
            prove_rmsnorm_matrix_chained_ext(&x_evals, &x_real, &p, n_row_vars, &y_claim, &mut pt);
        let mut vt = Transcript::new(b"rmsnorm-matrix");
        let ok = verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &y_claim, &mut vt, &proof).is_some();
        (scales, ok, proof, y_claim, p, n_row_vars)
    };
    let run = |eps: u64| { let r = run_at(eps); (r.0, r.1) };
    let run_full = || run_at(super::RMSNORM_EPS_MAGNITUDE);

    // CONTROL: the public constant verifies.
    let (honest_scales, honest_ok) = run(super::RMSNORM_EPS_MAGNITUDE);
    assert!(honest_ok, "control: the public epsilon must verify");

    // THE FORGERY: eps = 16.0 in real terms, against a mean square of ~0.02.
    let ms_frac = 2 * 9u32 + 3;
    let (evil_scales, evil_ok) = run(1u64 << (ms_frac + 4));

    // The knob DOES move the model — otherwise this is a scope note, not a
    // forgery. Asserted before the acceptance check so that a fixture whose
    // epsilon stopped mattering fails here rather than reading as a pass.
    for (h, e) in honest_scales.iter().zip(evil_scales.iter()) {
        assert!(
            *h > 5 * *e,
            "the declared epsilon must move the row scale (honest {h}, forged {e}) — if it \
             no longer does, this gate is testing nothing"
        );
    }
    assert!(
        !evil_ok,
        "THE VERIFIER ACCEPTS A PROVER-CHOSEN RMSNORM EPSILON — every normalized \
         activation in the model is rescaled and the certificate is honest about it."
    );

    // The `accuracy_bits` floor rides the same guard. It cannot be tested by
    // BUILDING at a degenerate strength — `prove_rsqrt_at` refuses to
    // produce a certificate it cannot satisfy, so the prover aborts first,
    // which is the stronger outcome but proves nothing about the verifier.
    // The reachable version is the one an attacker actually has: an honest
    // proof presented under a WEAKENED declaration. The guard runs before
    // `p.absorb`, so it is the parameter that is refused, not a transcript
    // divergence downstream.
    let (_ok_scales, honest_ok2, honest_proof, y_claim, p_honest, n_row_vars) = run_full();
    assert!(honest_ok2, "control: the honest declaration verifies");
    for weak in [
        RmsNormParams { accuracy_bits: 0, ..p_honest }, // CENSUS-EXEMPT: the negative fixture
        RmsNormParams { accuracy_bits: super::RSQRT_ACCURACY_BITS - 1, ..p_honest },
    ] {
        let mut vt = Transcript::new(b"rmsnorm-matrix");
        assert!(
            verify_rmsnorm_matrix_chained_ext(&weak, n_row_vars, &y_claim, &mut vt, &honest_proof)
                .is_none(),
            "a below-floor accuracy_bits must be refused at the parameter, not row by row"
        );
    }
}

// -----------------------------------------------------------------------
// The real-checkpoint RMSNorm scale, and a LYING prover at that scale.
// -----------------------------------------------------------------------

/// A LYING multi-row RMSNorm prover: byte-for-byte
/// `prove_rmsnorm_matrix_chained_ext` except that every row's rsqrt is the
/// caller-supplied `r_lie` instead of `rsqrt(mean_square + eps)`.
///
/// Everything else is internally consistent — the same reveals are absorbed
/// in the same order, both sum-checks are honest about the polynomials they
/// are actually run on, and the emitted x-claim is the TRUE x MLE — so no
/// surrounding reduction can notice. The `y` the verifier is handed is the
/// one the lie produces (`y = x·r_lie`), so even the output claim is
/// self-consistent. `reduce::check_rsqrt_approx` is the ONLY check that can
/// reject it.
fn lying_prove_rmsnorm_matrix(
    x_evals: &[Bn],
    p: &RmsNormParams,
    n_row_vars: usize,
    r_lie: &[Bn],
    y_claim: &EvalClaim<En>,
    transcript: &mut Transcript,
) -> (EvalClaim<En>, RmsNormMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << p.n_col);
    p.absorb(transcript); // mirror the honest prover's T10 absorb
    let ms_frac = p.ms_frac();
    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let _ = eps_field;
    let sum_sq: Vec<Bn> =
        (0..rows).map(|r| x_evals[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum()).collect();
    // The revealed r_magnitude is the lie, at the public r_frac.
    let r_mag: Vec<u64> = r_lie
        .iter()
        .map(|&rf| crate::wide::decompose_exact_dyadic(rf, p.r_frac, 63).expect("lie is a dyadic").1)
        .collect();
    let r_field = r_lie.to_vec();
    transcript.absorb_field_elements(&sum_sq);
    transcript.absorb_field_elements(&r_field);

    let tau: Vec<En> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let a_vec: Vec<En> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    let xf: Vec<En> = x_evals.iter().map(|&v| lift_n(v)).collect();
    let (_sum_a, sumsq3, kpt_a, _a_final, x_final_a, _x2) =
        sumcheck_ext::prove3_ext(&a_vec, &xf, &xf, transcript);

    let eq_rho = eq_ext(&y_claim.point);
    let w: Vec<En> = (0..rows * cols).map(|i| eq_rho[i] * lift_n(r_field[i / cols])).collect();
    let (_sum_b, y_sumcheck, kpt_b, _w_final, x_final_b) = sumcheck_ext::prove_ext(&w, &xf, transcript);

    let (x_claim, batch) = prove_batch_two_ext(
        x_evals, n_row_vars + p.n_col, &kpt_a, x_final_a, &kpt_b, x_final_b, transcript,
    );
    (
        x_claim,
        RmsNormMatrixProofExt {
            sum_sq, r_magnitude: r_mag, sumsq3, x_final_a, y_sumcheck, x_final_b, batch,
        },
    )
}

/// REGRESSION + LYING-PROVER GATE at the REAL Llama-3.2-1B `final_norm`
/// scales: `d_model = 2048` (`n_col = 11`), `in_frac = 19`, `r_frac = 16`,
/// `accuracy_bits = 8`, row mean-squares ≈ 100. That puts the residual scale
/// at `2·16 + (2·19 + 11) = 81` and the honest residual at ≈ 1.6e20 — 8x past
/// `u64::MAX`, which is why `real_llama_faithful_argmax_and_proof` failed
/// here on the box while the forward was bit-correct.
///
/// Half 1 (liveness): the honest proof must VERIFY, and the fixture must
/// really reproduce the overflow (asserted, not assumed).
/// Half 2 (soundness): a lying prover that ships `r = 1.0` — with a fully
/// self-consistent transcript, honest sum-checks and the true x-claim — must
/// be REJECTED.
#[test]
fn rmsnorm_matrix_verifies_and_rejects_a_lying_scale_at_real_llama_final_norm_dims() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;
    let mut rng = test_rng();
    let (n_row_vars, n_col) = (1usize, 11usize); // 2 rows x 2048 cols
    let p = RmsNormParams { n_col, in_frac: 19, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let ms_frac = p.ms_frac();
    assert_eq!((ms_frac, 2 * p.r_frac + ms_frac), (49, 81), "the real final_norm scales");
    let fld = |v: i64| if v >= 0 { Bn::from(v as u64) } else { -Bn::from((-v) as u64) };
    let inv2 = wide::pow2::<Bn>(-(p.in_frac as i32));
    // |x| ~ U(0, 17): row mean-square ~ 96, i.e. real x_final magnitudes.
    let scale = 17i64 << p.in_frac;
    let mut x_int: Vec<i64> =
        (0..rows * cols).map(|_| (i64::from(u32::rand(&mut rng) % (2 * scale as u32))) - scale).collect();
    // `s = (Σ m² + 1)·2^-49` with `m = x·2^19`, so the honest residual
    // `|r²·s_mag − 2^81|` is computable in integers. Its size is set by where
    // `2^16/√s` lands between two integers — a coin flip on random data, and
    // ~5% of rows land close enough to an integer that the residual DOES fit
    // in a u64. Nudge one entry until every row is a genuine overflow, so the
    // regression this test claims to reproduce is reproduced deterministically.
    let honest_residual = |row: &[i64]| -> u128 {
        let s_mag: u128 = row.iter().map(|&m| (m as i128 * m as i128) as u128).sum::<u128>() + 1;
        let r = ((1u64 << p.r_frac) as f64 / (s_mag as f64 * 2f64.powi(-(ms_frac as i32))).sqrt()).round() as u128;
        (r * r * s_mag).abs_diff(1u128 << 81)
    };
    for r in 0..rows {
        let mut tries = 0;
        while honest_residual(&x_int[r * cols..(r + 1) * cols]) <= u64::MAX as u128 {
            x_int[r * cols] += 1 << p.in_frac; // +1.0: moves r by ~half an ulp
            tries += 1;
            assert!(tries < 64, "row {r}: no nudge produced a u64-overflowing residual");
        }
    }
    let x_evals: Vec<Bn> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();

    let eps_field: Bn = wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let mut y = vec![Bn::from(0u64); rows * cols];
    let mut r_true = Vec::new();
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: Bn = row.iter().map(|&v| v * v).sum();
        let s_field = ss * wide::pow2::<Bn>(-(n_col as i32)) + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real =
            rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        // THE FIXTURE CONDITION: the honest residual must exceed a u64, or
        // this test is not the regression it claims to be.
        let (s_sign, s_mag) = wide::decompose_exact_dyadic(s_field, ms_frac, 63).expect("s is a dyadic");
        assert!(!s_sign && s_real > 50.0, "row {r}: mean-square {s_real} — fixture magnitudes drifted");
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        let residual = ((rm as u128) * (rm as u128) * (s_mag as u128)).abs_diff(1u128 << 81);
        assert!(
            residual > u64::MAX as u128,
            "row {r}: honest residual {residual} fits in a u64 — the overflow is not reproduced"
        );
        let rf: Bn = wide::fixed_point_to_field(false, rm, p.r_frac);
        r_true.push(rf);
        for c in 0..cols {
            y[r * cols + c] = x_evals[r * cols + c] * rf;
        }
    }

    // Half 1: the honest proof verifies at these scales.
    let point: Vec<En> = (0..n_row_vars + n_col).map(|_| En::new(Bn::rand(&mut rng), Bn::rand(&mut rng))).collect();
    let y_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y, &point) };
    let mut pt = Transcript::new(b"rmsnorm-real-scale");
    let (x_claim, proof) = prove_rmsnorm_matrix_chained_ext(&x_evals, &x_real, &p, n_row_vars, &y_claim, &mut pt);
    let mut vt = Transcript::new(b"rmsnorm-real-scale");
    let out = verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &y_claim, &mut vt, &proof)
        .expect("honest RMSNorm at real final_norm scales must verify");
    assert_eq!((out.point, out.value), (x_claim.point, x_claim.value));

    // Half 2: the lying prover (r := 1.0 everywhere), fully self-consistent.
    let one: Bn = wide::fixed_point_to_field(false, 1u64 << p.r_frac, p.r_frac);
    let r_lie = vec![one; rows];
    assert!(r_lie.iter().zip(&r_true).all(|(a, b)| a != b), "the lie must move every row scale");
    let mut y_lie = vec![Bn::from(0u64); rows * cols];
    for i in 0..rows * cols {
        y_lie[i] = x_evals[i] * r_lie[i / cols];
    }
    let lie_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y_lie, &point) };
    let mut lt = Transcript::new(b"rmsnorm-real-scale-lie");
    let (lie_x_claim, lie_proof) =
        lying_prove_rmsnorm_matrix(&x_evals, &p, n_row_vars, &r_lie, &lie_claim, &mut lt);
    // Internally consistent: the emitted x-claim is the TRUE x MLE, so no
    // surrounding reduction could notice the lie.
    assert_eq!(lie_x_claim.value, eval_base_at_ext(&x_evals, &lie_x_claim.point));
    let mut lvt = Transcript::new(b"rmsnorm-real-scale-lie");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &lie_claim, &mut lvt, &lie_proof).is_none(),
        "LYING RMSNorm (r = 1.0, self-consistent everywhere else) VERIFIES"
    );

    // …and the control: the SAME lying prover run with the TRUE row scales is
    // accepted, so the rejection above is the rsqrt check and not some
    // incidental difference between the two prover bodies.
    let mut ct = Transcript::new(b"rmsnorm-real-scale-lie");
    let (_ctrl_claim, ctrl_proof) =
        lying_prove_rmsnorm_matrix(&x_evals, &p, n_row_vars, &r_true, &y_claim, &mut ct);
    let mut cvt = Transcript::new(b"rmsnorm-real-scale-lie");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&p, n_row_vars, &y_claim, &mut cvt, &ctrl_proof).is_some(),
        "control: the lying prover's body with HONEST row scales must verify"
    );
}

// -----------------------------------------------------------------------
// The ONE-SIDED ACCURACY BAND (`VERIFIER_BOUNDARY.md` finding #7's live
// half): at `accuracy_bits = 0` clause (4) reads `|r²·s_mag − 2^rfb| < 2^rfb`
// — the cap EQUALS the target, so the band is `prod ∈ (0, 2·target)` and an
// arbitrarily SMALL `r` is admitted.
// -----------------------------------------------------------------------

/// EXECUTED FORGERY: a whole RMSNorm site whose "normalized" output is the
/// input scaled by `2^-r_frac` instead of by `1/rms(x)`, with a fully
/// self-consistent transcript, honest sum-checks and the TRUE x-claim.
///
/// This is the same `lying_prove_rmsnorm_matrix` body as the `r = 1.0` gate
/// above; the only change is that the declared `accuracy_bits` is the
/// degenerate `0` the training fixture and two integration tests used to
/// pass, and the lie is at the OTHER end of the band (small `r`, which the
/// one-sided cap could not see) rather than at the top.
///
/// Mutation-checked: deleting clause (4a) from `reduce::check_rsqrt_approx`
/// (or lowering `reduce::MIN_RSQRT_ACCURACY_BITS` to 0) turns the
/// `is_none()` assertions false and this gate goes RED.
#[test]
fn rmsnorm_matrix_refuses_a_degenerate_accuracy_band() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;
    let mut rng = test_rng();
    let (n_row_vars, n_col) = (1usize, 5usize); // 2 rows x 32 cols
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let honest = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = honest.ms_frac();
    let fld = |v: i64| if v >= 0 { Bn::from(v as u64) } else { -Bn::from((-v) as u64) };
    let inv2 = wide::pow2::<Bn>(-(honest.in_frac as i32));
    let x_int: Vec<i64> =
        (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let x_evals: Vec<Bn> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(honest.in_frac as i32)).collect();
    let eps_field: Bn = wide::fixed_point_to_field(false, honest.eps_magnitude, ms_frac);

    // The TRUE row scales (so the lie below is provably a different number).
    let mut r_true = Vec::new();
    let mut s_fields = Vec::new();
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: Bn = row.iter().map(|&v| v * v).sum();
        let s_field = ss * wide::pow2::<Bn>(-(n_col as i32)) + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64
            + honest.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        r_true.push(honest.prove_rsqrt_at(s_field, s_real, ms_frac));
        s_fields.push(s_field);
    }
    assert!(r_true.iter().all(|&m| m > 1 << 14), "fixture: honest r_magnitude must be far from 1");

    // THE MEASUREMENT the fix is judged against: the `r_magnitude` values
    // clause (4) accepts, at the degenerate band and at the honest one.
    let degenerate = RmsNormParams { accuracy_bits: 0, ..honest }; // CENSUS-EXEMPT: negative fixture
    let s_bits = degenerate.s_mag_bits::<Bn>();
    let admits = |p: &RmsNormParams, m: u64| {
        crate::reduce::check_rsqrt_approx(s_fields[0], m, p.r_frac, ms_frac, p.accuracy_bits, s_bits)
    };
    for m in [1u64, 2, 16, 1 << 8] {
        assert!(!admits(&degenerate, m), "acc=0 admits r_magnitude={m} (honest is {})", r_true[0]);
        assert!(!admits(&honest, m), "acc=8 admits r_magnitude={m}");
    }
    assert!(admits(&honest, r_true[0]), "control: the honest r_magnitude at acc=8 is admitted");

    // …and end-to-end: `r = 2^-r_frac` (`r_magnitude = 1`) through the whole
    // chained argument, with `y = x·r` so the output claim is consistent too.
    let one_ulp: Bn = wide::fixed_point_to_field(false, 1u64, degenerate.r_frac);
    let r_lie = vec![one_ulp; rows];
    let y_lie: Vec<Bn> = (0..rows * cols).map(|i| x_evals[i] * r_lie[i / cols]).collect();
    let point: Vec<En> =
        (0..n_row_vars + n_col).map(|_| En::new(Bn::rand(&mut rng), Bn::rand(&mut rng))).collect();
    let lie_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y_lie, &point) };
    let mut lt = Transcript::new(b"rmsnorm-degenerate-band");
    let (lie_x_claim, lie_proof) =
        lying_prove_rmsnorm_matrix(&x_evals, &degenerate, n_row_vars, &r_lie, &lie_claim, &mut lt);
    assert_eq!(lie_x_claim.value, eval_base_at_ext(&x_evals, &lie_x_claim.point), "true x-claim");
    let mut lvt = Transcript::new(b"rmsnorm-degenerate-band");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&degenerate, n_row_vars, &lie_claim, &mut lvt, &lie_proof)
            .is_none(),
        "LYING RMSNorm (r = 2^-r_frac at accuracy_bits = 0) VERIFIES — the one-sided band"
    );

    // Control: the SAME body, the SAME degenerate declaration, but the TRUE
    // row scales — refused too, because the DECLARATION is what is refused.
    // (A verifier that only rejected the small `r` would still be leaving the
    // band open for the next prover.)
    let r_true_f: Vec<Bn> =
        r_true.iter().map(|&m| wide::fixed_point_to_field(false, m, degenerate.r_frac)).collect();
    let y_true: Vec<Bn> = (0..rows * cols).map(|i| x_evals[i] * r_true_f[i / cols]).collect();
    let true_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y_true, &point) };
    let mut ct = Transcript::new(b"rmsnorm-degenerate-band-ctrl");
    let (_c, ctrl) =
        lying_prove_rmsnorm_matrix(&x_evals, &degenerate, n_row_vars, &r_true_f, &true_claim, &mut ct);
    let mut cvt = Transcript::new(b"rmsnorm-degenerate-band-ctrl");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&degenerate, n_row_vars, &true_claim, &mut cvt, &ctrl).is_none(),
        "a statement declaring accuracy_bits = 0 must be refused on its face"
    );

    // …and the LIVENESS control: the same body at the honest declaration and
    // the honest scales verifies, so the refusals above are the band and not
    // a broken fixture.
    let mut ht = Transcript::new(b"rmsnorm-degenerate-band-live");
    let (_h, hp) = lying_prove_rmsnorm_matrix(&x_evals, &honest, n_row_vars, &r_true_f, &true_claim, &mut ht);
    let mut hvt = Transcript::new(b"rmsnorm-degenerate-band-live");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&honest, n_row_vars, &true_claim, &mut hvt, &hp).is_some(),
        "liveness: honest scales at accuracy_bits = 8 must verify"
    );
}

// ───────────────────────────────────────────────────────────────────────
// §5.6 ROWS 3-5 — "total only by caller convention". `RmsNormParams` is a
// wire struct with three fields that reach arithmetic that ASSERTS, and the
// whole class is a DEBUG/RELEASE DIVERGENCE: `1usize << n_col` panics in
// debug only, `pow2(-(n_col as i32))` and `pow2(-(r_frac as i32))` panic in
// RELEASE too. So none of the gates below may be `#[cfg(debug_assertions)]`
// — they must be the same verdict in both profiles, which is exactly what a
// `None` is and a panic is not.
// ───────────────────────────────────────────────────────────────────────

fn hostile_rms(n_col: usize, in_frac: u32, r_frac: u32) -> RmsNormParams {
    RmsNormParams {
        n_col,
        in_frac,
        r_frac,
        eps_magnitude: RMSNORM_EPS_MAGNITUDE,
        accuracy_bits: RSQRT_ACCURACY_BITS,
    }
}

/// The screen itself: it refuses each of the three fields that reach an
/// assert, and refuses NOTHING the tree actually builds.
#[test]
fn the_rmsnorm_admissible_screen_refuses_exactly_the_fields_that_reach_an_assert() {
    // Real Llama-3.2-1B's `final_norm`, and the small fixtures.
    for p in [hostile_rms(11, 19, 16), hostile_rms(3, 9, 16), hostile_rms(0, 0, 0)] {
        assert!(p.is_admissible(), "the screen must refuse nothing the tree builds: {p:?}");
    }
    // `1usize << n_col` — debug panic at 64, and `pow2` release panic at 1024.
    assert!(!hostile_rms(64, 19, 16).is_admissible(), "n_col at the shift width");
    assert!(!hostile_rms(1024, 19, 16).is_admissible(), "n_col at pow2's half-range");
    assert!(!hostile_rms(usize::MAX, 19, 16).is_admissible(), "n_col at the type's edge");
    // `pow2(-(r_frac as i32))` — RELEASE panic at 1024.
    assert!(!hostile_rms(11, 19, 1024).is_admissible(), "r_frac at pow2's half-range");
    assert!(!hostile_rms(11, 19, u32::MAX).is_admissible(), "r_frac at the type's edge");
    // `ms_frac() = 2*in_frac + n_col`, in `u32`, and then into `pow2`.
    assert!(!hostile_rms(11, 1024, 16).is_admissible(), "in_frac past the ms_frac budget");
    // THE SCREEN'S OWN OVERFLOW: `2 * u32::MAX` wraps in release and panics
    // in debug, so the `in_frac` clause must short-circuit before `ms_frac()`
    // is ever evaluated. This line is the gate on that ordering.
    assert!(!hostile_rms(11, u32::MAX, 16).is_admissible(), "in_frac at the type's edge");
}

/// §5.6 row 5: the shift ran one line ABOVE the arity pin that bounded it.
/// Both twins, both hostile widths, REFUSED rather than panicking.
#[test]
fn the_rmsnorm_matrix_verifiers_refuse_a_width_that_would_overflow_the_shift() {
    let claim = EvalClaim { point: vec![En::from(1u64); 4], value: En::from(0u64) };
    // The screen is the FIRST statement, so it must refuse before it reads a
    // single field of the proof — an empty one is the strongest form of that.
    let empty = RmsNormMatrixProofExt {
        sum_sq: Vec::new(),
        r_magnitude: Vec::new(),
        sumsq3: crate::sumcheck_ext::Sumcheck3ExtProof { round_polys: Vec::new() },
        x_final_a: En::from(0u64),
        y_sumcheck: crate::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
        x_final_b: En::from(0u64),
        batch: crate::stark::attn::ext::BatchTwoProofExt {
            sumcheck: crate::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
            f_final: En::from(0u64),
        },
    };
    for n_col in [64usize, 1024, usize::MAX] {
        let mut t = Transcript::new(b"rows-3-5");
        assert!(
            verify_rmsnorm_matrix_chained_ext(&hostile_rms(n_col, 19, 16), 1, &claim, &mut t, &empty)
                .is_none(),
            "n_col = {n_col} must be a refusal, in BOTH profiles"
        );
    }
    // `n_row_vars` is the caller's rather than the wire's, but it is shifted
    // and added here too.
    let mut t = Transcript::new(b"rows-3-5");
    assert!(
        verify_rmsnorm_matrix_chained_ext(&hostile_rms(11, 19, 16), usize::MAX, &claim, &mut t, &empty)
            .is_none(),
        "an unbounded n_row_vars must be a refusal too"
    );
}
