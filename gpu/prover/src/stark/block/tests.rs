#![cfg(test)]
use super::*;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{HyraxPcs, LigeroPcs};
use crate::pcs;
use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_std::test_rng;

fn anchor_ok<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    prover: &P::Prover,
    comm: &P::Commitment,
    claim: &EvalClaim<F>,
    n_vars: usize,
) -> bool {
    let mut ot = Transcript::new(b"stark-block-anchor");
    pcs.absorb_commitment(comm, &mut ot);
    let (val, op) = pcs.open(prover, &claim.point, &mut ot);
    if val != claim.value {
        return false;
    }
    let mut vt = Transcript::new(b"stark-block-anchor");
    pcs.absorb_commitment(comm, &mut vt);
    pcs.verify(comm, &claim.point, claim.value, &op, n_vars, &mut vt)
}

/// Full decode attention sub-block over `pcs`. Builds the forward pass, runs
/// the commit-nothing reduction, and checks the (x, Kᵀ, V) claims against the
/// committed anchors. `tamper` corrupts the out claim seen by the verifier.
fn run<F: PrimeField, P: MultilinearPcs<F>>(pcs: &P, tamper: bool) -> bool {
    let mut rng = test_rng();
    let (n_model, n_dim, n_s) = (3usize, 2usize, 2usize); // d_model 8, head 4, S 4
    let (dm, dh, s) = (1usize << n_model, 1usize << n_dim, 1usize << n_s);
    let half = (n_dim as u32) / 2;
    let rms = RmsNormParams { n_col: n_model, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let fld = |v: i64| if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };

    // --- x (block input) at in_frac=9 ---
    let x_int: Vec<i64> = (0..dm).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let inv2 = crate::wide::pow2::<F>(-(rms.in_frac as i32));
    let x_evals: Vec<F> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(rms.in_frac as i32)).collect();

    // --- h = RMSNorm(x): h = x·r ---
    let ms_frac = 2 * rms.in_frac + n_model as u32;
    let s_real =
        x_real.iter().map(|v| v * v).sum::<f64>() / dm as f64 + rms.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
    let r_mag = (1.0 / s_real.sqrt() * 2f64.powi(rms.r_frac as i32)).round() as u64;
    let r_field: F = crate::wide::fixed_point_to_field(false, r_mag, rms.r_frac);
    let h_evals: Vec<F> = x_evals.iter().map(|&xi| xi * r_field).collect();
    let h = Matrix::new(h_evals.clone(), 0, n_model);

    // --- q = h·Wq (small integer weights) ---
    let wq_int: Vec<i64> = (0..dm * dh).map(|_| (i64::from(u16::rand(&mut rng) % 5)) - 2).collect();
    let wq = Matrix::new(wq_int.iter().map(|&w| fld(w)).collect(), n_model, n_dim);
    let q = crate::matmul::matmul(&h, &wq); // 1×dh

    // --- qr = RoPE(q): ±1 (90°) pairs, R[2i][2i+1]=1, R[2i+1][2i]=-1 ---
    let mut rope_ev = vec![F::zero(); dh * dh];
    for i in 0..dh / 2 {
        rope_ev[(2 * i) * dh + (2 * i + 1)] = fld(1);
        rope_ev[(2 * i + 1) * dh + (2 * i)] = fld(-1);
    }
    let rope = Matrix::new(rope_ev, n_dim, n_dim);
    let qr = crate::matmul::matmul(&q, &rope); // 1×dh

    // --- Kᵀ (dh×S), V (S×dh) cache anchors ---
    let kt = Matrix::new((0..dh * s).map(|_| fld((i64::from(u16::rand(&mut rng) % 5)) - 2)).collect(), n_dim, n_s);
    let v = Matrix::new((0..s * dh).map(|_| fld((i64::from(u16::rand(&mut rng) % 5)) - 2)).collect(), n_s, n_dim);

    // --- scores = qr·Kᵀ (1×S); scaled = scores·2^-half ---
    let scores = crate::matmul::matmul(&qr, &kt); // 1×S
    let scaled_scores_evals: Vec<F> =
        scores.evals.iter().map(|&sc| sc * crate::wide::pow2::<F>(-(half as i32))).collect();

    // --- exp via a table over the actual scaled values ---
    // `verify_attention_inner` -> `verify_softmax_chained` BINDS this table to
    // the canonical exponential, so the fixture ships the real thing. It used
    // to ship the arbitrary rank map `rank % 4 + 1`, which is exactly the
    // freedom `stark::attn::base`'s
    // `attention_inner_exp_table_must_be_the_exponential_*` gates exploit.
    let mut idx: Vec<usize> = (0..s).collect();
    idx.sort_by(|&a, &b| scaled_scores_evals[a].into_bigint().cmp(&scaled_scores_evals[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| scaled_scores_evals[a] == scaled_scores_evals[b]);
    let exp_evals: Vec<F> =
        crate::stark::attn::base::canonical_attn_exp(&scaled_scores_evals).expect("canonical exp");
    let table = Table {
        inputs: idx.iter().map(|&i| scaled_scores_evals[i]).collect(),
        outputs: idx.iter().map(|&i| exp_evals[i]).collect(),
    };
    let sum_sm: F = exp_evals.iter().copied().sum();
    let r_sm = sum_sm.inverse().unwrap();
    let p_evals: Vec<F> = exp_evals.iter().map(|&e| e * r_sm).collect();
    let p = Matrix::new(p_evals.clone(), 0, n_s);

    // --- attn = P·V (1×dh) ---
    let attn = crate::matmul::matmul(&p, &v);

    // --- o = attn·Wo (1×d_model) ---
    let wo_int: Vec<i64> = (0..dh * dm).map(|_| (i64::from(u16::rand(&mut rng) % 5)) - 2).collect();
    let wo = Matrix::new(wo_int.iter().map(|&w| fld(w)).collect(), n_dim, n_model);
    let o = crate::matmul::matmul(&attn, &wo); // 1×d_model

    // --- out = x + o ---
    let out_evals: Vec<F> = x_evals.iter().zip(&o.evals).map(|(&xi, &oi)| xi + oi).collect();

    // Commit anchors + weights.
    let (x_prover, x_c) = pcs.commit(&x_evals, n_model);
    let (kt_prover, kt_c) = pcs.commit(&kt.evals, n_dim + n_s);
    let (v_prover, v_c) = pcs.commit(&v.evals, n_s + n_dim);
    let (wq_prover, wq_c) = pcs.commit(&wq.evals, n_model + n_dim);
    let (wo_prover, wo_c) = pcs.commit(&wo.evals, n_dim + n_model);

    let out_point: Vec<F> = (0..n_model).map(|_| F::rand(&mut rng)).collect();
    let out_value = Matrix::new(out_evals, 0, n_model).mle().evaluate(&out_point);
    let out_claim = EvalClaim { point: out_point.clone(), value: out_value };

    let wit = AttnBlockWitness {
        x_evals: &x_evals, x_real: &x_real, h: &h, wq: &wq, wq_prover: &wq_prover, wq_c: &wq_c, q: &q,
        rope: &rope, qr: &qr, p: &p, kt: &kt, v: &v, exp_evals: &exp_evals,
        scaled_scores_evals: &scaled_scores_evals, r_sm, sum_sm, attn: &attn, wo: &wo, wo_prover: &wo_prover,
        wo_c: &wo_c, o: &o,
    };

    let mut pt = Transcript::new(b"stark-attn-block");
    let ((x_claim, kt_claim, v_claim), proof) =
        prove_attention_block(pcs, &wit, &table, n_model, n_dim, n_s, &rms, &out_claim, &mut pt);

    let verify_out = if tamper {
        EvalClaim { point: out_point, value: out_value + F::from(1u64) }
    } else {
        out_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-attn-block");
    let out = verify_attention_block(
        pcs, &wq_c, &wo_c, &rope, &table, n_model, n_dim, n_s, &rms, &verify_out, &mut vt, &proof,
    );
    match out {
        Some((x_v, kt_v, v_v)) => {
            if tamper {
                return false;
            }
            (x_v.point.clone(), x_v.value) == (x_claim.point, x_claim.value)
                && (kt_v.point.clone(), kt_v.value) == (kt_claim.point, kt_claim.value)
                && (v_v.point.clone(), v_v.value) == (v_claim.point, v_claim.value)
                && anchor_ok(pcs, &x_prover, &x_c, &x_v, n_model)
                && anchor_ok(pcs, &kt_prover, &kt_c, &kt_v, n_dim + n_s)
                && anchor_ok(pcs, &v_prover, &v_c, &v_v, n_s + n_dim)
        }
        None => tamper,
    }
}

#[test]
fn attention_block_verifies_and_rejects_under_ligero_goldilocks() {
    let pcs = LigeroPcs { queries: 40 };
    assert!(run::<Goldilocks, _>(&pcs, false), "ligero/gl honest");
    assert!(run::<Goldilocks, _>(&pcs, true), "ligero/gl tampered rejected");
}

#[test]
fn attention_block_verifies_and_rejects_under_hyrax_bn254() {
    let mut rng = test_rng();
    let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(2, &mut rng) };
    assert!(run::<Fr, _>(&pcs, false), "hyrax honest");
    assert!(run::<Fr, _>(&pcs, true), "hyrax tampered rejected");
}
