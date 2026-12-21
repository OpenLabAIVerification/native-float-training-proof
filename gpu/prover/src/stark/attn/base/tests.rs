#![cfg(test)]
use super::*;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{HyraxPcs, LigeroPcs, MultilinearPcs};
use crate::pcs;
use ark_bn254::{Fr, G1Projective};
use ark_ff::{One, UniformRand};
use ark_poly::Polynomial;
use ark_std::test_rng;

/// Build a small one-head attention (decode: 1 query, S keys, head_dim d),
/// run the inner spine under `pcs`, and check the (q,kᵀ,v) claims against the
/// committed anchors. `tamper` corrupts the O claim seen by the verifier.
fn run<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, n_dim_vars: usize, n_s_vars: usize, tamper: bool) -> bool {
    let mut rng = test_rng();
    let (d, s) = (1usize << n_dim_vars, 1usize << n_s_vars);
    let half = (n_dim_vars as u32) / 2;

    // Small integer-ish witness so the exp table is exact and everything is
    // Goldilocks-safe. Q (1×d), K (S×d), V (S×d) with tiny values.
    let ri = |lo: i64, hi: i64, rng: &mut _| -> i64 {
        (lo + (u64::from(u16::rand(rng)) % (hi - lo + 1) as u64) as i64) as i64
    };
    let fld = |x: i64| if x >= 0 { F::from(x as u64) } else { -F::from((-x) as u64) };

    let q_int: Vec<i64> = (0..d).map(|_| ri(-2, 2, &mut rng)).collect();
    let k_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect(); // row-major S×d
    let v_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();

    // scores_j = Σ_c q_c · k_{j,c}; scaled = scores · 2^-half (exact).
    let scores_int: Vec<i64> = (0..s).map(|j| (0..d).map(|c| q_int[c] * k_int[j * d + c]).sum()).collect();
    let scaled: Vec<F> = scores_int.iter().map(|&sc| fld(sc) * pow2::<F>(-(half as i32))).collect();

    // exp table over the actual scaled values (kept small & positive-ish);
    // exp modeled as a fixed small map so the lookup is exact in-field.
    let mut uniq: Vec<i64> = scores_int.clone();
    uniq.sort_unstable();
    uniq.dedup();
    // The exp table is BOUND to the canonical exponential by
    // `verify_softmax_chained`, so this fixture ships the real thing. It used
    // to ship the arbitrary map `sc -> sc.rem_euclid(5) + 1`, which is
    // precisely the freedom the gate
    // `attention_inner_exp_table_must_be_the_exponential_*` exploits.
    let exp_evals: Vec<F> = canonical_attn_exp(&scaled).expect("canonical exp");
    let exp_of = |sc: i64| exp_evals[scores_int.iter().position(|&x| x == sc).expect("score present")];
    let table = Table {
        inputs: uniq.iter().map(|&sc| fld(sc) * pow2::<F>(-(half as i32))).collect(),
        outputs: uniq.iter().map(|&sc| exp_of(sc)).collect(),
    };
    let sum: F = exp_evals.iter().copied().sum();
    let r = sum.inverse().unwrap();
    // P = exp · r (normalized, virtual).
    let p_evals: Vec<F> = exp_evals.iter().map(|&e| e * r).collect();
    // O_c = Σ_j P_j · v_{j,c}.
    let o_evals: Vec<F> = (0..d)
        .map(|c| (0..s).fold(F::zero(), |acc, j| acc + p_evals[j] * fld(v_int[j * d + c])))
        .collect();

    // Matrices in the module's [col ++ row] convention.
    let q = Matrix::new(q_int.iter().map(|&x| fld(x)).collect(), 0, n_dim_vars); // 1×d
    // Kᵀ is d×S: (kt)[c][j] = k[j][c].
    let kt_evals: Vec<F> = (0..d * s).map(|idx| { let c = idx / s; let j = idx % s; fld(k_int[j * d + c]) }).collect();
    let kt = Matrix::new(kt_evals, n_dim_vars, n_s_vars); // d×S
    let v = Matrix::new(v_int.iter().map(|&x| fld(x)).collect(), n_s_vars, n_dim_vars); // S×d
    let p = Matrix::new(p_evals.clone(), 0, n_s_vars); // 1×S

    // Downstream O claim.
    let o_point: Vec<F> = (0..n_dim_vars).map(|_| F::rand(&mut rng)).collect();
    let o_value = Matrix::new(o_evals.clone(), 0, n_dim_vars).mle().evaluate(&o_point);
    let o_claim = EvalClaim { point: o_point.clone(), value: o_value };

    // Commit the anchors.
    let (q_prover, q_c) = pcs.commit(&q.evals, n_dim_vars);
    let (kt_prover, kt_c) = pcs.commit(&kt.evals, n_dim_vars + n_s_vars);
    let (v_prover, v_c) = pcs.commit(&v.evals, n_s_vars + n_dim_vars);

    let scaled_scores_evals = scaled;
    let wit = AttnInnerWitness {
        q: &q, kt: &kt, v: &v, p: &p, exp_evals: &exp_evals, scaled_scores_evals: &scaled_scores_evals, r, sum,
    };

    let mut pt = Transcript::new(b"stark-attn-inner");
    let ((q_claim, kt_claim, v_claim), proof) =
        prove_attention_inner(&wit, &table, n_dim_vars, n_s_vars, half, &o_claim, &mut pt);

    let verify_o = if tamper {
        EvalClaim { point: o_point, value: o_value + F::one() }
    } else {
        o_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-attn-inner");
    let out = verify_attention_inner(&table, n_dim_vars, n_s_vars, half, &verify_o, &mut vt, &proof);
    if tamper {
        return out.is_none();
    }
    let (q_v, kt_v, v_v) = match out {
        Some(x) => x,
        None => return false,
    };
    if (q_v.point.clone(), q_v.value) != (q_claim.point, q_claim.value) {
        return false;
    }
    if (kt_v.point.clone(), kt_v.value) != (kt_claim.point, kt_claim.value) {
        return false;
    }
    if (v_v.point.clone(), v_v.value) != (v_claim.point, v_claim.value) {
        return false;
    }
    // Anchors: each committed matrix opens to its returned claim.
    let anchors: [(&EvalClaim<F>, &P::Prover, &P::Commitment, usize); 3] = [
        (&q_v, &q_prover, &q_c, n_dim_vars),
        (&kt_v, &kt_prover, &kt_c, n_dim_vars + n_s_vars),
        (&v_v, &v_prover, &v_c, n_s_vars + n_dim_vars),
    ];
    for (claim, prover, comm, nv) in anchors {
        let mut ot = Transcript::new(b"stark-attn-anchor");
        pcs.absorb_commitment(comm, &mut ot);
        let (val, op) = pcs.open(prover, &claim.point, &mut ot);
        if val != claim.value {
            return false;
        }
        let mut avt = Transcript::new(b"stark-attn-anchor");
        pcs.absorb_commitment(comm, &mut avt);
        if !pcs.verify(comm, &claim.point, claim.value, &op, nv, &mut avt) {
            return false;
        }
    }
    true
}

#[test]
fn attention_inner_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run::<Goldilocks, _>(&pcs, 2, 3, false), "ligero/gl honest");
    assert!(run::<Goldilocks, _>(&pcs, 2, 3, true), "ligero/gl tampered rejected");
}

#[test]
fn attention_inner_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(2, &mut rng) };
    assert!(run::<Fr, _>(&pcs, 2, 3, false), "hyrax honest");
    assert!(run::<Fr, _>(&pcs, 2, 3, true), "hyrax tampered rejected");
}

/// Outcome of one inner-spine run: did the whole argument (reduction +
/// anchor opens against the TRUE committed q/Kᵀ/V) accept, and what softmax
/// numerators / attention output did it prove?
struct SoftmaxRun<F: PrimeField> {
    accepted: bool,
    exp: Vec<F>,
    o: Vec<F>,
}

/// One inner-spine run over a FIXED committed witness (q, Kᵀ, V identical in
/// both branches), with the softmax exp table either the canonical
/// exponential or a forgery.
///
/// The forged branch is fully self-consistent: `exp`, `Σexp`, `r`, `P` and
/// the output `O` the reduction is run against are ALL rebuilt from the fake
/// table, so nothing downstream is inconsistent — which is exactly why an
/// unbound table is a forgery and not a broken proof. The table itself is
/// assembled here by hand (sort + dedupe + gather), deliberately NOT through
/// any prover-side table constructor, so the gate never routes through the
/// code it is testing.
fn softmax_table_run<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, forge: bool) -> SoftmaxRun<F> {
    let mut rng = test_rng();
    let (n_dim_vars, n_s_vars) = (2usize, 3usize);
    let (d, s) = (1usize << n_dim_vars, 1usize << n_s_vars);
    let half = (n_dim_vars as u32) / 2;
    let ri = |lo: i64, hi: i64, rng: &mut _| -> i64 {
        (lo + (u64::from(u16::rand(rng)) % (hi - lo + 1) as u64) as i64) as i64
    };
    let fld = |x: i64| if x >= 0 { F::from(x as u64) } else { -F::from((-x) as u64) };

    let q_int: Vec<i64> = (0..d).map(|_| ri(-2, 2, &mut rng)).collect();
    let k_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();
    let v_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();
    let scores_int: Vec<i64> = (0..s).map(|j| (0..d).map(|c| q_int[c] * k_int[j * d + c]).sum()).collect();
    let scaled: Vec<F> = scores_int.iter().map(|&sc| fld(sc) * pow2::<F>(-(half as i32))).collect();

    // Honest = the canonical exponential. Forged = ALL the attention mass on
    // the LOWEST-scoring key (an inverted softmax): weight 2^20 there, 0
    // everywhere else. Both are functions of the score VALUE, so they stay
    // well defined on a table with deduped inputs.
    let min_sc = *scores_int.iter().min().expect("non-empty");
    let exp_evals: Vec<F> = if forge {
        scores_int.iter().map(|&sc| if sc == min_sc { F::from(1u64 << 20) } else { F::zero() }).collect()
    } else {
        canonical_attn_exp(&scaled).expect("canonical exp")
    };

    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<F>::new(), Vec::<F>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(exp_evals[i]);
        }
    }
    let table = Table { inputs, outputs };

    let sum: F = exp_evals.iter().copied().sum();
    let r = sum.inverse().expect("Σexp invertible");
    let p_evals: Vec<F> = exp_evals.iter().map(|&e| e * r).collect();
    let o_evals: Vec<F> =
        (0..d).map(|c| (0..s).fold(F::zero(), |acc, j| acc + p_evals[j] * fld(v_int[j * d + c]))).collect();

    let q = Matrix::new(q_int.iter().map(|&x| fld(x)).collect(), 0, n_dim_vars);
    let kt_evals: Vec<F> =
        (0..d * s).map(|idx| { let c = idx / s; let j = idx % s; fld(k_int[j * d + c]) }).collect();
    let kt = Matrix::new(kt_evals, n_dim_vars, n_s_vars);
    let v = Matrix::new(v_int.iter().map(|&x| fld(x)).collect(), n_s_vars, n_dim_vars);
    let p = Matrix::new(p_evals, 0, n_s_vars);

    let o_point: Vec<F> = (0..n_dim_vars).map(|_| F::rand(&mut rng)).collect();
    let o_value = Matrix::new(o_evals.clone(), 0, n_dim_vars).mle().evaluate(&o_point);
    let o_claim = EvalClaim { point: o_point, value: o_value };

    let wit = AttnInnerWitness {
        q: &q, kt: &kt, v: &v, p: &p, exp_evals: &exp_evals, scaled_scores_evals: &scaled, r, sum,
    };
    let mut pt = Transcript::new(b"stark-attn-inner");
    let ((_q_c, _kt_c, _v_c), proof) =
        prove_attention_inner(&wit, &table, n_dim_vars, n_s_vars, half, &o_claim, &mut pt);
    let mut vt = Transcript::new(b"stark-attn-inner");
    let out = verify_attention_inner(&table, n_dim_vars, n_s_vars, half, &o_claim, &mut vt, &proof);

    // The anchors are the HONEST q/Kᵀ/V: the forgery changes nothing the
    // prover is committed to, only the softmax it is trusted on.
    let accepted = match out {
        None => false,
        Some((q_v, kt_v, v_v)) => {
            let anchors: [(&EvalClaim<F>, &[F], usize); 3] = [
                (&q_v, &q.evals, n_dim_vars),
                (&kt_v, &kt.evals, n_dim_vars + n_s_vars),
                (&v_v, &v.evals, n_s_vars + n_dim_vars),
            ];
            anchors.iter().all(|(claim, evals, nv)| {
                let (prover, comm) = pcs.commit(evals, *nv);
                let mut ot = Transcript::new(b"stark-attn-anchor");
                pcs.absorb_commitment(&comm, &mut ot);
                let (val, op) = pcs.open(&prover, &claim.point, &mut ot);
                let mut avt = Transcript::new(b"stark-attn-anchor");
                pcs.absorb_commitment(&comm, &mut avt);
                val == claim.value && pcs.verify(&comm, &claim.point, claim.value, &op, *nv, &mut avt)
            })
        }
    };
    SoftmaxRun { accepted, exp: exp_evals, o: o_evals }
}

/// GATE, shared by both field instantiations. The attention exp table on the
/// BASE spine (`verify_softmax_chained`, reached from
/// `stark::block::verify_attention_block`) is prover-supplied, and until the
/// `canonical_attn_exp` recompute nothing forced `outputs = exp(inputs)`:
/// every other check — the `Σexp` sum-check, the reciprocal identity
/// `r·Σexp = 1`, the two-point batch, the perm reveal — is satisfied by
/// WHATEVER table it is, because they are all recomputed from that same
/// table.
///
/// Executed 2026-07-27 against the pre-fix verifier: ACCEPTED at BOTH
/// Goldilocks/Ligero and BN254/Hyrax. Base-field sibling of
/// `stark::attn::ext`'s `attention_inner_ext_exp_table_must_be_the_exponential`.
fn exp_table_gate<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, what: &str) {
    let honest = softmax_table_run::<F, P>(pcs, false);
    let forged = softmax_table_run::<F, P>(pcs, true);

    // The honest run is the control: the fixture must be provable at all.
    assert!(honest.accepted, "{what}: honest canonical-exp run must verify");
    // PAYLOAD: the forgery is not a no-op — different softmax numerators AND
    // a different proven attention output.
    assert_ne!(honest.exp, forged.exp, "{what}: forged exp table must differ from the exponential");
    assert_ne!(honest.o, forged.o, "{what}: the inverted softmax must change the attention output");

    assert!(
        !forged.accepted,
        "{what}: verify_softmax_chained accepted an exp table that is not the exponential — \
         the softmax is unconstrained and the prover picks the attention weights"
    );
}

#[test]
fn attention_inner_exp_table_must_be_the_exponential_goldilocks() {
    exp_table_gate::<Goldilocks, _>(&LigeroPcs { queries: 40 }, "ligero/goldilocks");
}

/// The SAME gate at BN254. The base spine is instantiated at both field
/// sizes, so the canonical recompute must fail closed at both — the
/// `archive:soundness` field-swap class is a u64 bound that is real over BN254 and
/// vacuous over Goldilocks, and this is what catches the converse too.
#[test]
fn attention_inner_exp_table_must_be_the_exponential_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(2, &mut rng) };
    exp_table_gate::<Fr, _>(&pcs, "hyrax/bn254");
}

/// A spread of scaled scores as exact dyadics at scale `2^-frac`, over `F`.
fn dyadic_scores<F: PrimeField>(ints: &[i64], frac: u32) -> Vec<F> {
    ints.iter()
        .map(|&v| {
            let m = if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
            m * pow2::<F>(-(frac as i32))
        })
        .collect()
}

/// ANTI-DRIFT GATE. `stark::layer_ext::canonical_attn_exp` is the
/// Goldilocks-typed twin of this module's field-generic recomputation, and
/// the whole reason this repo keeps getting bitten is twins drifting apart.
/// They must agree element-wise on every shared input; if either side's
/// constants or digit chain move, this fails.
#[test]
fn attn_exp_matches_stark_layer_ext() {
    for &frac in &[0u32, 1, 6, 13] {
        for ints in [
            vec![0i64, 1, -1, 5, -5, 17, -17, 64],
            vec![-3i64, -3, -3, -3, 2, 2, 900, -900],
            vec![1i64 << 20, -(1i64 << 20), 3, 4, 5, 6, 7, 8],
        ] {
            let scaled = dyadic_scores::<Goldilocks>(&ints, frac);
            assert_eq!(
                canonical_attn_exp(&scaled),
                crate::stark::layer_ext::canonical_attn_exp(&scaled),
                "generic and Goldilocks canonical exponentials drifted (frac={frac}, ints={ints:?})"
            );
        }
    }
}

/// The canonical exponential's defining properties, at BOTH field sizes: it
/// is max-shifted (the largest score maps to exactly `2^out_frac`), strictly
/// order-preserving downward, and a function of the score value alone.
fn canonical_exp_shape<F: PrimeField>() {
    let ints = vec![0i64, 1, -1, 5, -5, 17, -17, 64];
    let scaled = dyadic_scores::<F>(&ints, 6);
    let exp = canonical_attn_exp_ints::<F>(&scaled).expect("in budget");
    let max_pos = ints.iter().enumerate().max_by_key(|&(_, v)| *v).expect("non-empty").0;
    assert_eq!(exp[max_pos], 1u64 << ATTN_EXP_OUT_FRAC_BITS, "max score maps to 1.0 at out_frac");
    for a in 0..ints.len() {
        for b in 0..ints.len() {
            if ints[a] < ints[b] {
                assert!(exp[a] <= exp[b], "exp must be non-decreasing in the score");
            }
        }
    }
    // Equal scores must get equal exp (else the deduped table is ill-defined).
    let dup = dyadic_scores::<F>(&[7, 7, 7, -2, -2, 0, 0, 0], 3);
    let e = canonical_attn_exp_ints::<F>(&dup).expect("in budget");
    assert_eq!(e[0], e[1]);
    assert_eq!(e[3], e[4]);
    // A causal-mask-sized offset underflows to exactly 0, so the mask is a
    // CONSEQUENCE of the exponential rather than a stipulation on the table.
    let masked = dyadic_scores::<F>(&[0, -(1i64 << 40)], 6);
    let em = canonical_attn_exp_ints::<F>(&masked).expect("in budget");
    assert_eq!(em[1], 0, "a hugely negative score underflows to zero");
}

#[test]
fn canonical_exp_shape_goldilocks() {
    canonical_exp_shape::<Goldilocks>();
}

#[test]
fn canonical_exp_shape_bn254() {
    canonical_exp_shape::<Fr>();
}

/// WHAT FAILING CLOSED ACTUALLY MEANS HERE, at both field sizes.
///
/// The load-bearing property — the one the forgery gates exercise, and the
/// one that must hold at BOTH sizes — is that `canonical_attn_exp` is a
/// DETERMINISTIC PUBLIC FUNCTION of the gathered vector alone: given the same
/// field elements it returns the same thing for prover and verifier, and the
/// prover cannot steer it once the gathered vector is pinned. This part is
/// field-independent, and it is what makes the table derived rather than
/// chosen.
///
/// The magnitude BUDGET is a different, weaker claim, and it is field-size
/// dependent — see the sibling test `canonical_exp_budget_aliases_over_a_64_bit_field`.
/// Here: a value that is no exact dyadic at any scale `≤ ATTN_EXP_MAX_FRAC`
/// is refused at both sizes rather than exponentiated, and so is the empty
/// vector.
fn canonical_exp_fails_closed<F: PrimeField>() {
    let third = F::from(3u64).inverse().expect("3 invertible");
    let bad = vec![F::from(1u64), third, F::from(2u64), F::from(3u64)];
    assert!(canonical_attn_exp(&bad).is_none(), "a non-dyadic score must be refused, not exponentiated");

    assert!(canonical_attn_exp::<F>(&[]).is_none(), "the empty vector has no max to shift by");

    // Determinism: the same input twice, and independent of neighbours'
    // ORDER (the max shift is over the set, and the table is deduped).
    let v = dyadic_scores::<F>(&[3, -7, 11, 0], 4);
    assert_eq!(canonical_attn_exp(&v), canonical_attn_exp(&v));
    let mut rev = v.clone();
    rev.reverse();
    let (a, b) = (canonical_attn_exp(&v).expect("in budget"), canonical_attn_exp(&rev).expect("in budget"));
    assert!(a.iter().rev().eq(b.iter()), "the exponential must be a function of the score vector, permuted with it");
}

#[test]
fn canonical_exp_fails_closed_goldilocks() {
    canonical_exp_fails_closed::<Goldilocks>();
}

#[test]
fn canonical_exp_fails_closed_bn254() {
    canonical_exp_fails_closed::<Fr>();
}

/// HONEST LIMIT OF THE MAGNITUDE BUDGET — the field-swap class, measured
/// rather than asserted away.
///
/// `ATTN_EXP_MAG_BITS = 54 < 64` keeps `wide::decompose_exact_dyadic` from
/// degenerating into the total predicate it becomes at `>= 64` over
/// Goldilocks (that is what the compile-time assertion by the constant
/// protects), and over BN254 the budget is a genuine statement: `2^58` is no
/// dyadic of magnitude `< 2^54` at any scale, and is REFUSED.
///
/// Over Goldilocks it is NOT that statement, and this test pins the actual
/// behaviour so nobody reads the constant as a bound it does not carry.
/// `p = 2^64 − 2^32 + 1`, so `2^58 · 2^6 = 2^64 ≡ 2^32 − 1`: the element
/// `2^58` genuinely IS the in-budget dyadic `(2^32 − 1)·2^-6` in that field,
/// the scan finds that reading at `frac = 6`, and the exponential is computed
/// for it. Nothing is forged — the reading is a deterministic public function
/// of the element, identical for prover and verifier, which is why the
/// forgery gates still close at Goldilocks — but the SEMANTIC tie between the
/// field element and "the score the model computed" is a witness-generation
/// property here, not something the verifier enforces. Same class as the
/// derived-rather-than-declared fixed-point scale, and stated as such in
/// `verify_softmax_chained`'s "still NOT bound" paragraph.
///
/// Corollary worth writing down: over a 64-bit field roughly one element in
/// 512 per candidate scale reads as in-budget, so across the 49-scale scan a
/// ~10% fraction of arbitrary elements decode to SOMETHING. `1/3` (above)
/// happens not to; do not read that as a guarantee.
#[test]
fn canonical_exp_budget_aliases_over_a_64_bit_field() {
    let huge_bn = vec![Fr::from(1u64), Fr::from(1u64 << 58), Fr::from(2u64), Fr::from(3u64)];
    assert!(canonical_attn_exp(&huge_bn).is_none(), "BN254: an out-of-budget magnitude IS refused");
    let huge_neg_bn = vec![Fr::from(1u64), -Fr::from(1u64 << 58), Fr::from(2u64), Fr::from(3u64)];
    assert!(canonical_attn_exp(&huge_neg_bn).is_none(), "BN254: negative out-of-budget too");

    let huge_gl =
        vec![Goldilocks::from(1u64), Goldilocks::from(1u64 << 58), Goldilocks::from(2u64), Goldilocks::from(3u64)];
    let got = canonical_attn_exp_ints(&huge_gl).expect("Goldilocks: 2^58 aliases to an in-budget dyadic at frac 6");
    // The aliased reading (2^32 − 1)·2^-6 is by far the largest score, so it
    // is the max the shift is taken against: it maps to exactly 1.0, and the
    // others underflow. That is the concrete proof the alias drove the result.
    assert_eq!(got[1], 1u64 << ATTN_EXP_OUT_FRAC_BITS);
    assert_eq!(&got[..1], &[0]);
    assert_eq!(&got[2..], &[0, 0]);
}

// Unit tests for the individual new primitives.
#[test]
fn matmul_virtual_reduces_both_operands() {
    let mut rng = test_rng();
    let (la, lk, lb) = (2usize, 3usize, 2usize);
    let a = Matrix::new((0..1 << (la + lk)).map(|_| Fr::rand(&mut rng)).collect(), la, lk);
    let b = Matrix::new((0..1 << (lk + lb)).map(|_| Fr::rand(&mut rng)).collect(), lk, lb);
    let c = crate::matmul::matmul(&a, &b);
    let point: Vec<Fr> = (0..la + lb).map(|_| Fr::rand(&mut rng)).collect();
    let value = c.mle().evaluate(&point);
    let claim = EvalClaim { point, value };

    let mut pt = Transcript::new(b"mmv");
    let (a_claim, b_claim, proof) = prove_matmul_virtual(&a, &b, &claim, &mut pt);
    let mut vt = Transcript::new(b"mmv");
    let (a_v, b_v) = verify_matmul_virtual(la, lk, lb, &claim, &mut vt, &proof).expect("verify");
    assert_eq!(a.mle().evaluate(&a_v.point), a_v.value);
    assert_eq!(b.mle().evaluate(&b_v.point), b_v.value);
    assert_eq!((a_v.value, b_v.value), (a_claim.value, b_claim.value));
}

#[test]
fn sum_virtual_binds_the_sum() {
    let mut rng = test_rng();
    let n = 4;
    let f: Vec<Fr> = (0..1 << n).map(|_| Fr::rand(&mut rng)).collect();
    let true_sum: Fr = f.iter().sum();
    let mut pt = Transcript::new(b"sv");
    let (sum, claim, proof) = prove_sum_virtual(&f, n, &mut pt);
    assert_eq!(sum, true_sum);
    let mut vt = Transcript::new(b"sv");
    let claim_v = verify_sum_virtual(sum, n, &mut vt, &proof).expect("verify");
    assert_eq!(mle(n, f).evaluate(&claim_v.point), claim_v.value);
    assert_eq!(claim.value, claim_v.value);
    // wrong sum rejected
    let mut vt2 = Transcript::new(b"sv");
    assert!(verify_sum_virtual(sum + Fr::one(), n, &mut vt2, &proof).is_none());
}

#[test]
fn batch_two_fuses_claims() {
    let mut rng = test_rng();
    let n = 4;
    let f: Vec<Fr> = (0..1 << n).map(|_| Fr::rand(&mut rng)).collect();
    let f_mle = mle(n, f.clone());
    let p1: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let p2: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let y1 = f_mle.evaluate(&p1);
    let y2 = f_mle.evaluate(&p2);
    let mut pt = Transcript::new(b"b2");
    let (claim, proof) = prove_batch_two(&f, n, &p1, y1, &p2, y2, &mut pt);
    let mut vt = Transcript::new(b"b2");
    let claim_v = verify_batch_two(n, &p1, y1, &p2, y2, &mut vt, &proof).expect("verify");
    assert_eq!(f_mle.evaluate(&claim_v.point), claim_v.value);
    assert_eq!(claim.value, claim_v.value);
    // a wrong y2 must break the fused check
    let mut vt2 = Transcript::new(b"b2");
    assert!(verify_batch_two(n, &p1, y1, &p2, y2 + Fr::one(), &mut vt2, &proof).is_none());
}
