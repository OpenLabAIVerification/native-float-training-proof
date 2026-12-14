#![cfg(test)]
use super::*;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{HyraxPcs, LigeroPcs};
use crate::pcs;

/// **RE-HOSTED from `llama_mixed::tests::verify_mlp_gkr_does_not_read_the_operand_scale_out_of_the_proof`**,
/// deleted 2026-08-06 with the BN254-era family.
///
/// `src/cast.rs`'s "DELETION ASSESSED AND REFUSED" record names that test as
/// one of five live forgery gates the base spine must not lose, and closes
/// "reopen only … after re-hosting the five gates above". Four of the five
/// are in this module already. This is the fifth: `verify_mlp_gkr` is gone,
/// so the screen moves to the base-spine verifier that outlived it.
///
/// It is a STATIC gate, and deliberately so — the dynamic twin
/// (`base_spine_rejects_a_prod_operand_scale_relabel`) can only catch a
/// relabel that changes the arithmetic, whereas reading the scale back out
/// of the proof degenerates the binding to `x == x` for EVERY value at
/// once, including the self-cancelling ones. The two are complementary and
/// the repo has been bitten by exactly this (RT7 finding 1 / twin-sweep T2).
#[test]
fn verify_mlp_spine_mixed_does_not_read_the_operand_scale_out_of_the_proof() {
    const SRC: &str = include_str!("../base.rs");
    let start = SRC.find("pub fn verify_mlp_spine_mixed<").expect("the verifier must exist");
    let end = start + SRC[start..].find("\n#[cfg(test)]").expect("end of the non-test source");
    let body = &SRC[start..end];

    assert!(
        !body.contains("prod_operand.scale_log2"),
        "verify_mlp_spine_mixed reads `prod_operand.scale_log2` back out of the proof: the A2 \
         `s_a_prod` binding degenerates to `x == x`. The scale is a PUBLIC parameter of this \
         function -- keep pinning the cast to it."
    );
    assert!(
        body.contains("verify_rescale_chained_at_scale"),
        "verify_mlp_spine_mixed must pin the down-operand cast at a declared scale; the \
         `_at_scale`-less sibling accepts a relabelled one (the A2 case)"
    );
    // Whitespace-insensitive on purpose: a source-text screen that a
    // rustfmt run can turn red is a maintenance hazard, not a gate.
    let flat: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
    let call = flat
        .split_once("verify_rescale_chained_at_scale::<F, Bf16, Fp8>(")
        .expect("the A2-pinned operand cast call")
        .1;
    let args = &call[..call.find(')').expect("its argument list")];
    assert!(
        args.contains("s_a_prod"),
        "the scale passed to verify_rescale_chained_at_scale must be the PUBLIC `s_a_prod` \
         parameter, not something recovered from the proof; got args `{args}`"
    );
    // The screen is only meaningful if it is looking at the real body.
    assert!(body.len() > 1000, "the extracted verifier body is implausibly short ({} bytes)", body.len());
    assert!(!body.contains("#[cfg(test)]"), "the screen must not span into the test module");
}
use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_poly::Polynomial;
use ark_std::test_rng;

/// Build A, B, C=A·B, a random claim on C, then prove+verify the chained
/// matmul under `pcs`. Returns whether it verified (`tamper` corrupts C).
fn run<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    la: usize,
    lk: usize,
    lb: usize,
    tamper: bool,
) -> bool {
    let mut rng = test_rng();
    let a = Matrix::new((0..1 << (la + lk)).map(|_| F::rand(&mut rng)).collect(), la, lk);
    let b = Matrix::new((0..1 << (lk + lb)).map(|_| F::rand(&mut rng)).collect(), lk, lb);
    let c = crate::matmul::matmul(&a, &b);

    let r_i: Vec<F> = (0..la).map(|_| F::rand(&mut rng)).collect();
    let r_j: Vec<F> = (0..lb).map(|_| F::rand(&mut rng)).collect();
    let c_point: Vec<F> = r_j.iter().chain(&r_i).copied().collect();
    let honest_value = c.mle().evaluate(&c_point);
    // Prove the HONEST claim; the adversary corrupts the claim seen by the
    // verifier (tamper) -- which the sumcheck must then reject.
    let honest_claim = EvalClaim { point: c_point.clone(), value: honest_value };

    let (b_prover, b_commitment) = pcs.commit(&b.evals, lk + lb);

    let mut pt = Transcript::new(b"stark-mlp-chained-matmul");
    pcs.absorb_commitment(&b_commitment, &mut pt);
    let (_a_claim, proof) = prove_chained_matmul(pcs, &a, &b, &b_prover, &honest_claim, &mut pt);

    let verify_value = if tamper { honest_value + F::one() } else { honest_value };
    let verify_claim = EvalClaim { point: c_point, value: verify_value };
    let mut vt = Transcript::new(b"stark-mlp-chained-matmul");
    pcs.absorb_commitment(&b_commitment, &mut vt);
    verify_chained_matmul(pcs, la, lk, lb, &b_commitment, &verify_claim, &mut vt, &proof).is_some()
}

#[test]
fn chained_matmul_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run::<Goldilocks, _>(&pcs, 3, 6, 4, false), "ligero/goldilocks honest");
    assert!(!run::<Goldilocks, _>(&pcs, 3, 6, 4, true), "ligero/goldilocks tampered");
}

#[test]
fn chained_matmul_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(5, &mut rng) };
    assert!(run::<Fr, _>(&pcs, 3, 6, 4, false), "hyrax/bn254 honest");
    assert!(!run::<Fr, _>(&pcs, 3, 6, 4, true), "hyrax/bn254 tampered");
}

/// Commit-nothing chaining: C1 = X·W1, C2 = C1·W2, with the intermediate C1
/// NEVER committed. A claim on the output C2 is reduced by chained-matmul 2
/// to a claim on C1 (= its A side), which is fed as the C-claim of chained-
/// matmul 1, reduced to a claim on the input X. Only W1, W2 are committed
/// (via the PCS). The final X-claim is checked against X's MLE -- exactly the
/// consistency a commit+open of X would give, obtained by chaining instead.
fn run_two_layer<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    lx_row: usize, // X rows
    lk1: usize,    // input dim (X cols = W1 rows)
    lk2: usize,    // hidden dim (W1 cols = C1 cols = W2 rows)
    lout: usize,   // output dim (W2 cols)
    tamper: bool,
) -> bool {
    let mut rng = test_rng();
    let x = Matrix::new((0..1 << (lx_row + lk1)).map(|_| F::rand(&mut rng)).collect(), lx_row, lk1);
    let w1 = Matrix::new((0..1 << (lk1 + lk2)).map(|_| F::rand(&mut rng)).collect(), lk1, lk2);
    let w2 = Matrix::new((0..1 << (lk2 + lout)).map(|_| F::rand(&mut rng)).collect(), lk2, lout);
    let c1 = crate::matmul::matmul(&x, &w1); // virtual intermediate
    let c2 = crate::matmul::matmul(&c1, &w2);

    // Random claim on the output C2 at [r_out ++ r_row].
    let r_row: Vec<F> = (0..lx_row).map(|_| F::rand(&mut rng)).collect();
    let r_out: Vec<F> = (0..lout).map(|_| F::rand(&mut rng)).collect();
    let c2_point: Vec<F> = r_out.iter().chain(&r_row).copied().collect();
    let c2_value = c2.mle().evaluate(&c2_point);
    let c2_claim = EvalClaim { point: c2_point, value: c2_value };

    let (w1_prover, w1_comm) = pcs.commit(&w1.evals, lk1 + lk2);
    let (w2_prover, w2_comm) = pcs.commit(&w2.evals, lk2 + lout);

    // Prover: reduce C2 -> C1 -> X.
    let mut pt = Transcript::new(b"stark-mlp-two-layer");
    pcs.absorb_commitment(&w1_comm, &mut pt);
    pcs.absorb_commitment(&w2_comm, &mut pt);
    let (c1_claim, proof2) = prove_chained_matmul(pcs, &c1, &w2, &w2_prover, &c2_claim, &mut pt);
    let (x_claim, proof1) = prove_chained_matmul(pcs, &x, &w1, &w1_prover, &c1_claim, &mut pt);

    // Verifier: same reductions; then bind the final X-claim to X's MLE.
    let verify_value = if tamper { c2_value + F::one() } else { c2_value };
    let c2_claim_v = EvalClaim { point: c2_claim.point.clone(), value: verify_value };
    let mut vt = Transcript::new(b"stark-mlp-two-layer");
    pcs.absorb_commitment(&w1_comm, &mut vt);
    pcs.absorb_commitment(&w2_comm, &mut vt);
    let c1_claim_v =
        match verify_chained_matmul(pcs, lx_row, lk2, lout, &w2_comm, &c2_claim_v, &mut vt, &proof2) {
            Some(c) => c,
            None => return false,
        };
    let x_claim_v =
        match verify_chained_matmul(pcs, lx_row, lk1, lk2, &w1_comm, &c1_claim_v, &mut vt, &proof1) {
            Some(c) => c,
            None => return false,
        };
    // The reduced X-claim must be consistent between prover and verifier and
    // match X's actual MLE at that point (the commit-nothing input binding).
    x_claim_v.point == x_claim.point
        && x_claim_v.value == x_claim.value
        && x_claim_v.value == x.mle().evaluate(&x_claim_v.point)
}

#[test]
fn two_layer_commit_nothing_chains_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run_two_layer::<Goldilocks, _>(&pcs, 2, 5, 6, 4, false), "ligero/gl honest");
    assert!(!run_two_layer::<Goldilocks, _>(&pcs, 2, 5, 6, 4, true), "ligero/gl tampered");
}

#[test]
fn two_layer_commit_nothing_chains_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(5, &mut rng) };
    assert!(run_two_layer::<Fr, _>(&pcs, 2, 5, 6, 4, false), "hyrax honest");
    assert!(!run_two_layer::<Fr, _>(&pcs, 2, 5, 6, 4, true), "hyrax tampered");
}

// WS0: the full real-block mixed MLP spine (the actual decode MLP: operand
// casts + FP8 matmuls + homomorphic unscales + output casts + SwiGLU) built
// EXACTLY as `mixed::projection_witness` produces it, proven+verified under a
// generic `MultilinearPcs`. Mirrors `gkr::mixed_mlp_spine_...` but routes the
// weight opens through the trait, so it runs curve-free over Ligero/Goldilocks.
///
/// `forge` swaps the honest SiLU outputs for a CONSTANT 42 and runs the whole
/// (self-consistent) prover on the result — the A5 forgery gate. Returns
/// (verdict, block output `m`) so the gate can show the output really moved.
fn build_mixed_and_run<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    n_model_vars: usize,
    n_ff_vars: usize,
    tamper: bool,
    forge: bool,
) -> (bool, Vec<F>) {
    build_mixed_and_run_relabel(pcs, n_model_vars, n_ff_vars, tamper, forge, 0, 0)
}

/// A2 red-team hook (RT7 finding 1 / twin-sweep T2). Two independent knobs,
/// mirroring what was `stark_model_ext::model_rejects_prod_operand_scale_
/// relabel` (that file was deleted 2026-08-04; the live equivalent is
/// `stark::mlp::ext::mixed_mlp_spine_ext_rejects_the_compensating_scale_shift`):
///
/// * `relabel = k` — the PROVER re-quantizes `prod_op` on the grid
///   `s' = s + k` and proves that. The verifier still gets the honest
///   DECLARED `s`. This is the executed forgery: pre-fix (verifier reading
///   `proof.prod_operand.scale_log2`) five values of `k` were accepted with
///   9/16 entries of the block output `m` moved.
/// * `declared_shift = k` — the proof is HONEST; only the verifier's
///   DECLARED pair moves, `s_a_prod += k` and `s_down -= k`. `wide_frac` and
///   `unscale_claim` are functions of the SUM alone, so every claim in the
///   down leg is bit-identical and ONLY the `proof.scale_log2 == s_a_prod`
///   comparison can catch it. This is the arm that mutation-tests the fix.
fn build_mixed_and_run_relabel<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    n_model_vars: usize,
    n_ff_vars: usize,
    tamper: bool,
    forge: bool,
    relabel: i32,
    declared_shift: i32,
) -> (bool, Vec<F>) {
    use crate::dyadic::Dyadic;
    use crate::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};

    let mut rng = test_rng();
    let (dmodel, dff) = (1usize << n_model_vars, 1usize << n_ff_vars);

    // Realistic magnitudes: BF16 activation ~O(1), FP8 weights ~0.05.
    let n2_bf16: Vec<Bf16> =
        (0..dmodel).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let qw = |n: usize, rng: &mut _| -> (i32, Vec<Fp8>) {
        let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * 0.1).collect();
        let max = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s = if max == 0.0 { 0 } else { (RESCALE_TARGET / max).log2().floor() as i32 };
        (s, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect())
    };
    let (s_gate, w_gate) = qw(dmodel * dff, &mut rng);
    let (s_up, w_up) = qw(dmodel * dff, &mut rng);
    let (s_down, w_down) = qw(dff * dmodel, &mut rng);

    // operand cast n2 -> FP8 (shared by gate + up).
    let (s_a_n2, n2_op_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&n2_bf16, RESCALE_TARGET);
    let n2_op_evals: Vec<F> = n2_op_fp8.iter().map(|q| q.to_field::<F>()).collect();
    let n2_op = CastOperand { s_a: s_a_n2, fp8: n2_op_fp8.clone(), mat: Matrix::new(n2_op_evals, 0, n_model_vars) };

    // gate / up projections.
    let gate_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_model_vars, n_out_vars: n_ff_vars, s_w: s_gate };
    let up_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_model_vars, n_out_vars: n_ff_vars, s_w: s_up };
    let gate_wit = mixed::projection_witness::<F, Bf16>(&gate_cfg, &n2_op, &w_gate, None);
    let up_wit = mixed::projection_witness::<F, Bf16>(&up_cfg, &n2_op, &w_up, None);
    let g_bf16 = gate_wit.out.clone();
    let u_bf16 = up_wit.out.clone();

    // silu via a table over the actual gate outputs.
    let g_field: Vec<F> = g_bf16.iter().map(|q| q.to_field()).collect();
    let s_bf16: Vec<Bf16> = if forge {
        // THE FORGERY: a constant "SiLU". Hand-assembled, never through a
        // table constructor, then fed to the honest prover so every other
        // check in the argument is satisfied by construction.
        vec![Bf16::quantize(42.0); dff]
    } else {
        g_bf16.iter().map(|gv| Bf16::quantize(crate::stark::mlp::base::silu_ref(gv.dequantize()))).collect()
    };
    let mut idx: Vec<usize> = (0..dff).collect();
    idx.sort_by(|&a, &b| g_field[a].into_bigint().cmp(&g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| g_field[a] == g_field[b]);
    let table = Table {
        inputs: idx.iter().map(|&i| g_field[i]).collect(),
        outputs: idx.iter().map(|&i| s_bf16[i].to_field()).collect(),
    };
    let s_field: Vec<F> = s_bf16.iter().map(|q| q.to_field()).collect();
    let silu_mat = Matrix::new(s_field, 0, n_ff_vars);
    let u_field: Vec<F> = u_bf16.iter().map(|q| q.to_field()).collect();
    let up_mat = Matrix::new(u_field, 0, n_ff_vars);

    // SwiGLU product + BF16 round.
    let prod = crate::hadamard::hadamard(&silu_mat, &up_mat);
    let prod_frac = {
        let f = |v: &[Bf16]| {
            v.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0)
        };
        f(&s_bf16) + f(&u_bf16)
    };
    let p_bf16: Vec<Bf16> = cast::cast_values(&prod.evals, prod_frac);

    // down operand cast (prod8 -> FP8) + down projection.
    // `s_a_prod_declared` is the PUBLIC statement's scale (what an honest
    // quantizer picks, and what a caller with no declared exponent must derive from
    // the reveal); `s_a_prod` is what the PROVER actually quantized at.
    let s_a_prod_declared = cast::rescale_scale_for::<Bf16>(&p_bf16, RESCALE_TARGET);
    let (s_a_prod, prod_op_fp8): (i32, Vec<Fp8>) = {
        let (s0, q0) = cast::rescale_values::<Bf16, Fp8>(&p_bf16, RESCALE_TARGET);
        if relabel == 0 {
            (s0, q0)
        } else {
            // Re-quantize the SAME prod8 on the relabelled pow2 grid — a
            // self-consistent honest prover at a different declared scale.
            let s1 = s0 + relabel;
            let q1: Vec<Fp8> = p_bf16
                .iter()
                .map(|v| {
                    let (sign, m, k) = v.dyadic();
                    <Fp8 as Dyadic>::quantize_dyadic(sign, m as u64, k + s1)
                })
                .collect();
            (s1, q1)
        }
    };
    let prod_op_evals: Vec<F> = prod_op_fp8.iter().map(|q| q.to_field::<F>()).collect();
    let prod_op = CastOperand { s_a: s_a_prod, fp8: prod_op_fp8.clone(), mat: Matrix::new(prod_op_evals, 0, n_ff_vars) };
    let down_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_ff_vars, n_out_vars: n_model_vars, s_w: s_down };
    let down_wit = mixed::projection_witness::<F, Bf16>(&down_cfg, &prod_op, &w_down, None);
    let m_bf16 = down_wit.out.clone();
    let m_field: Vec<F> = m_bf16.iter().map(|q| q.to_field()).collect();

    // Weights embedded in-field, committed via the trait PCS. Only n2_op +
    // the three weights are committed; every activation stays virtual.
    let w_gate_mat = Matrix::new(w_gate.iter().map(|q| q.to_field::<F>()).collect(), n_model_vars, n_ff_vars);
    let w_up_mat = Matrix::new(w_up.iter().map(|q| q.to_field::<F>()).collect(), n_model_vars, n_ff_vars);
    let w_down_mat = Matrix::new(w_down.iter().map(|q| q.to_field::<F>()).collect(), n_ff_vars, n_model_vars);
    let (wgate_prover, wgate_c) = pcs.commit(&w_gate_mat.evals, n_model_vars + n_ff_vars);
    let (wup_prover, wup_c) = pcs.commit(&w_up_mat.evals, n_model_vars + n_ff_vars);
    let (wdown_prover, wdown_c) = pcs.commit(&w_down_mat.evals, n_ff_vars + n_model_vars);
    let (n2_prover, n2_c) = pcs.commit(&n2_op.mat.evals, n_model_vars);

    let sw = MlpSpineWitness {
        n2_op: &n2_op.mat, s_a_n2, gate_wide: &gate_wit.wide_evals, gate_out: &g_bf16,
        up_wide: &up_wit.wide_evals, up_out: &u_bf16, gate_field: &g_field, silu: &silu_mat, up_mat: &up_mat,
        prod: &prod, prod_frac, prod8: &p_bf16, prod_op: &prod_op.mat, prod_op_fp8: &prod_op_fp8, s_a_prod,
        down_wide: &down_wit.wide_evals, down_out: &m_bf16,
    };
    let ww = MlpSpineWeights::<F, P> {
        w_gate: &w_gate_mat, wgate_prover: &wgate_prover, wgate_c: &wgate_c, s_gate,
        w_up: &w_up_mat, wup_prover: &wup_prover, wup_c: &wup_c, s_up,
        w_down: &w_down_mat, wdown_prover: &wdown_prover, wdown_c: &wdown_c, s_down,
    };

    // m_claim as the residual consumer would supply it.
    let m_point: Vec<F> = (0..n_model_vars).map(|_| F::rand(&mut rng)).collect();
    let m_value = Matrix::new(m_field.clone(), 0, n_model_vars).mle().evaluate(&m_point);
    let m_claim = EvalClaim { point: m_point.clone(), value: m_value };

    let mut pt = Transcript::new(b"stark-mlp-spine-mixed");
    let ((n2_a, n2_b), proof) =
        prove_mlp_spine_mixed(pcs, &sw, &ww, &table, n_model_vars, n_ff_vars, &m_claim, &mut pt);

    let vw = MlpSpineVerifyWeights::<F, P> {
        wgate_c: &wgate_c, s_gate, wup_c: &wup_c, s_up, wdown_c: &wdown_c,
        // ARITHMETIC-NEUTRAL companion shift: the down leg only ever sees
        // `s_a_prod + s_down`.
        s_down: s_down - declared_shift,
        s_a_n2,
    };
    let verify_m = if tamper {
        EvalClaim { point: m_point, value: m_value + F::one() }
    } else {
        m_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-mlp-spine-mixed");
    let out = verify_mlp_spine_mixed(
        // A2: the PUBLIC declared scale, never `proof.prod_operand.scale_log2`
        // (that is the `x == x` caller the CONVENTION note names).
        pcs, &vw, &table, n_model_vars, n_ff_vars, prod_frac, s_a_prod_declared + declared_shift,
        &verify_m, &mut vt,
        &proof,
        &faithful_silu_spec::<F>,
    );

    if tamper {
        return (out.is_none(), m_field);
    }
    let (n2_a_v, n2_b_v) = match out {
        Some(x) => x,
        None => return (false, m_field),
    };
    if (n2_a_v.point.clone(), n2_a_v.value) != (n2_a.point, n2_a.value) {
        return (false, m_field);
    }
    if (n2_b_v.point.clone(), n2_b_v.value) != (n2_b.point, n2_b.value) {
        return (false, m_field);
    }
    // Commit-nothing anchor: the committed FP8 operand opens to BOTH branch
    // claims (gate + up both read n2_op), obtained by chaining, not by
    // committing the activations in between.
    for claim in [&n2_a_v, &n2_b_v] {
        let mut ot = Transcript::new(b"stark-mlp-spine-anchor");
        pcs.absorb_commitment(&n2_c, &mut ot);
        let (val, op) = pcs.open(&n2_prover, &claim.point, &mut ot);
        if val != claim.value {
            return (false, m_field);
        }
        let mut avt = Transcript::new(b"stark-mlp-spine-anchor");
        pcs.absorb_commitment(&n2_c, &mut avt);
        if !pcs.verify(&n2_c, &claim.point, claim.value, &op, n_model_vars, &mut avt) {
            return (false, m_field);
        }
    }
    (true, m_field)
}

#[test]
fn mixed_mlp_spine_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(build_mixed_and_run::<Goldilocks, _>(&pcs, 4, 3, false, false).0, "ligero/gl honest");
    assert!(build_mixed_and_run::<Goldilocks, _>(&pcs, 4, 3, true, false).0, "ligero/gl tampered rejected");
}

#[test]
fn mixed_mlp_spine_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(4, &mut rng) };
    assert!(build_mixed_and_run::<Fr, _>(&pcs, 4, 3, false, false).0, "hyrax honest");
    assert!(build_mixed_and_run::<Fr, _>(&pcs, 4, 3, true, false).0, "hyrax tampered rejected");
}

/// **A5 forgery gate for the base-field MLP spine**, run at BOTH field sizes
/// because [`verify_mlp_spine_mixed`] is instantiated at both. The prover
/// ships a constant-42 "SiLU" table, which MOVES THE BLOCK OUTPUT `m`, and
/// before [`check_table_spec`] the whole spine verified anyway. Must reject.
fn silu_table_forgery_gate<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, what: &str) {
    let (honest_ok, honest_m) = build_mixed_and_run::<F, P>(pcs, 4, 3, false, false);
    let (forged_ok, forged_m) = build_mixed_and_run::<F, P>(pcs, 4, 3, false, true);
    assert!(honest_ok, "{what}: the honest spine must verify");
    // The payload really is a different block: the forged SiLU changes `m`.
    assert!(honest_m != forged_m, "{what}: the forged block output must differ");
    // Before the binding this was `true` at both field sizes.
    assert!(!forged_ok, "{what}: a constant-42 'SiLU' table must be REJECTED");
    // …and it is the TABLE check that does it, on the same object.
    let bad: Table<F> = Table {
        inputs: vec![F::from(0u64), F::from(1u64)],
        outputs: vec![crate::bf16::Bf16::quantize(42.0).to_field::<F>(); 2],
    };
    assert!(!check_table_spec(&bad, &faithful_silu_spec::<F>), "{what}: constant table rejects");
    let good: Table<F> = Table {
        inputs: vec![F::from(0u64), crate::bf16::Bf16::quantize(1.5).to_field::<F>()],
        outputs: vec![
            crate::bf16::Bf16::quantize(crate::stark::mlp::base::silu_ref(0.0)).to_field::<F>(),
            crate::bf16::Bf16::quantize(crate::stark::mlp::base::silu_ref(1.5)).to_field::<F>(),
        ],
    };
    assert!(check_table_spec(&good, &faithful_silu_spec::<F>), "{what}: the honest table passes");
    // A duplicated input (two outputs for one value) is not a FUNCTION.
    let dup: Table<F> = Table { inputs: vec![F::from(0u64), F::from(0u64)], outputs: good.outputs.clone() };
    assert!(!check_table_spec(&dup, &faithful_silu_spec::<F>), "{what}: a duplicated input rejects");
}

/// A2 GATE for the BASE family (RT7 finding 1 / twin-sweep T2, 2026-08-03) —
/// the `_ext` gate (then `stark_model_ext::model_rejects_prod_operand_scale_
/// relabel`, since deleted; now `stark::mlp::ext::mixed_mlp_spine_ext_rejects_
/// the_compensating_scale_shift`)
/// had no base twin, and `cast::verify_rescale_chained` had no `_at_scale`
/// sibling at all, so `s_a_prod` reached NOTHING: every caller in the repo
/// (both spine tests and both benches; `llama_mixed::verify_mlp_gkr`, deleted 2026-08-06, was the third) passed
/// `proof.prod_operand.scale_log2`, i.e. the binding was `x == x`.
///
/// An otherwise-honest prover re-quantizes `prod_op` on a relabelled pow2
/// grid `s' = s + k`; the verifier is given the DECLARED public scale `s`.
/// Pre-fix output (all twelve relabels accepted, five of them changing the
/// block output against the same committed `n2_op` and the same committed
/// gate/up/down weights):
///
/// ```text
/// [RT7] relabel k=-8..+1: verified=true m_changed=false entries_differing=0/16
/// [RT7] relabel k=+2: verified=true m_changed=true entries_differing=9/16
/// [RT7] relabel k=+3,+4,+6,+8: verified=true m_changed=true entries_differing=9/16
/// [RT7] accepted WITH a changed block output: [2, 3, 4, 6, 8]
/// ```
///
/// `k <= +1` self-cancels (fp8 is INTERIOR scale-invariant); `k >= +2` clips
/// at the top of the fp8 range, and `rescale_values` parks the max at the top
/// on purpose, so the first upward relabel already bites. Post-fix EVERY
/// relabel must be refused — including the self-cancelling ones, which the
/// scale comparison catches even though the arithmetic is identical.
#[test]
fn base_spine_rejects_a_prod_operand_scale_relabel() {
    let pcs = LigeroPcs { queries: 40 };
    let (ok0, m0) = build_mixed_and_run_relabel::<Goldilocks, _>(&pcs, 4, 3, false, false, 0, 0);
    assert!(ok0, "honest must verify");
    // (a) the PROVER quantizes on a relabelled grid; the verifier holds the
    //     honest declared scale. The executed forgery.
    let mut accepted = Vec::new();
    for k in [-8i32, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8] {
        let (ok, m) = build_mixed_and_run_relabel::<Goldilocks, _>(&pcs, 4, 3, false, false, k, 0);
        let ndiff = m.iter().zip(&m0).filter(|(a, b)| a != b).count();
        if ok {
            accepted.push((k, ndiff));
        }
    }
    assert!(
        accepted.is_empty(),
        "A2: prover relabels {accepted:?} (k, entries of m differing from honest) were ACCEPTED \
         against the DECLARED public s_a_prod"
    );
    // (b) the ARITHMETIC-NEUTRAL relabel of the DECLARED pair. Every claim in
    //     the down leg is bit-identical to the honest run, so this arm is
    //     caught by nothing except `proof.scale_log2 == s_a_prod` — it is the
    //     mutation test for `cast::verify_rescale_chained_at_scale`.
    let mut neutral = Vec::new();
    for k in [-4i32, -1, 1, 3, 4] {
        let (ok, _m) = build_mixed_and_run_relabel::<Goldilocks, _>(&pcs, 4, 3, false, false, 0, k);
        if ok {
            neutral.push(k);
        }
    }
    assert!(
        neutral.is_empty(),
        "A2: arithmetic-neutral declared relabels {neutral:?} (s_a_prod += k, s_down -= k) were \
         ACCEPTED — the scale is not compared to the proof at all"
    );
}

#[test]
fn mixed_mlp_spine_silu_table_must_be_silu_goldilocks() {
    silu_table_forgery_gate::<Goldilocks, _>(&LigeroPcs { queries: 40 }, "ligero/goldilocks");
}

#[test]
fn mixed_mlp_spine_silu_table_must_be_silu_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(4, &mut rng) };
    silu_table_forgery_gate::<Fr, _>(&pcs, "hyrax/bn254");
}

/// The two `check_table_spec` twins and the two `faithful_silu_spec` twins
/// must not drift: this module's are field-generic, `stark::attn::ext`'s /
/// `stark::mlp::ext`'s are hard-typed to Goldilocks.
#[test]
fn faithful_silu_spec_matches_the_ext_twin() {
    assert_eq!(FAITHFUL_SILU_FRAC, crate::stark::mlp::ext::FAITHFUL_SILU_FRAC, "frac drift");
    for bits in 0u32..=u32::from(u16::MAX) {
        let b = <crate::bf16::Bf16 as crate::dyadic::Dyadic>::from_bits(bits);
        let v = b.to_field::<Goldilocks>();
        assert_eq!(
            faithful_silu_spec::<Goldilocks>(v),
            crate::stark::mlp::ext::faithful_silu_spec(v),
            "spec drift at bf16 bits {bits:#06x}"
        );
    }
}

/// T4 GATE — the A5 table DOMAIN guard must be REACHABLE, in every twin.
///
/// The three `faithful_*` specs each documented "an input outside the domain
/// gets a nothing-up-my-sleeve constant, i.e. it is rejected", and over
/// Goldilocks none of them could produce that constant: the cap was a literal
/// `63`, above everything `decompose_exact_dyadic` can emit under a 64-bit
/// prime. MEASURED: 0/50000, against 49957/50000 for `clean_act_spec` (cap
/// 53) in the same family and 50000/50000 for the base spec over BN254.
///
/// The inputs here are genuine field INVERSES — never dyadics at frac 21 —
/// i.e. the field-wrapping inputs the sentinel exists for, not boundary
/// values. A boundary test would have passed against the broken cap.
///
/// MUTATION LOG: `FAITHFUL_SILU_MAG_BITS` 53 -> 63 => RED (0 sentinels in
/// all three twins). The compile-time guard also refuses 63 now, so the
/// mutation has to defeat two things.
#[test]
fn the_faithful_table_domain_guard_is_reachable_in_every_twin() {
    use ark_ff::Field;
    const SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let (sg, sb) = (Goldilocks::from(SENTINEL), Fr::from(SENTINEL));
    let n = 20_000u64;
    let (mut base_gl, mut base_bn, mut ext, mut bwd, mut clean) = (0, 0, 0, 0, 0);
    let clean_spec = crate::stark::mlp::backward_ext::clean_silu_spec(21, 21);
    for i in 1..=n {
        let seed = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let vg = Goldilocks::from(seed).inverse().unwrap();
        let vb = Fr::from(seed).inverse().unwrap();
        base_gl += u32::from(faithful_silu_spec::<Goldilocks>(vg) == sg);
        base_bn += u32::from(faithful_silu_spec::<Fr>(vb) == sb);
        ext += u32::from(crate::stark::mlp::ext::faithful_silu_spec(vg) == sg);
        bwd += u32::from(crate::stark::mlp::backward_ext::faithful_silu_prime_spec(vg) == sg);
        clean += u32::from(clean_spec(vg) == sg);
    }
    // All four Goldilocks twins must now behave like the sibling that was
    // always right, and like BN254 — the field the caps were written for.
    let floor = (n as u32) * 99 / 100;
    for (who, got) in [
        ("stark::mlp::base::faithful_silu_spec::<Goldilocks>", base_gl),
        ("stark::mlp::base::faithful_silu_spec::<Fr>", base_bn),
        ("stark::mlp::ext::faithful_silu_spec", ext),
        ("stark::mlp::backward_ext::faithful_silu_prime_spec", bwd),
        ("stark::mlp::backward_ext::clean_silu_spec", clean),
    ] {
        assert!(got >= floor, "{who}: only {got}/{n} out-of-domain inputs were rejected (T4)");
    }
    // …and the constant itself must be one the FIELD can act on. This is the
    // row the old `assert!(.. < 64)` could not express.
    assert!(crate::wide::magnitude_bound_is_effective::<Goldilocks>(FAITHFUL_SILU_MAG_BITS));
    assert!(crate::wide::magnitude_bound_is_effective::<Fr>(FAITHFUL_SILU_MAG_BITS));
    assert!(!crate::wide::magnitude_bound_is_effective::<Goldilocks>(63), "63 is the defect's value");
}

#[test]
fn check_table_spec_matches_the_goldilocks_twin() {
    let t: Table<Goldilocks> = Table {
        inputs: vec![Goldilocks::from(0u64), crate::bf16::Bf16::quantize(1.5).to_field::<Goldilocks>()],
        outputs: vec![
            crate::bf16::Bf16::quantize(crate::stark::mlp::base::silu_ref(0.0)).to_field::<Goldilocks>(),
            crate::bf16::Bf16::quantize(crate::stark::mlp::base::silu_ref(1.5)).to_field::<Goldilocks>(),
        ],
    };
    let mut bad = t.clone();
    bad.outputs[1] = Goldilocks::from(42u64);
    for tbl in [&t, &bad] {
        assert_eq!(
            check_table_spec(tbl, &faithful_silu_spec::<Goldilocks>),
            crate::stark::attn::ext::check_table_spec(tbl, &crate::stark::mlp::ext::faithful_silu_spec),
            "the generic and Goldilocks-typed checks disagree"
        );
    }
}
