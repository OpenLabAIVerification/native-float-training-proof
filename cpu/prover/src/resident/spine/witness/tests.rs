#![cfg(test)]
use super::*;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

/// GATE (bit-exactness): the resident chain, the per-op chain, and an
/// independent naive-GEMM reference must all produce the identical claimed
/// sum. The value the transcript absorbs cannot depend on whether the witness
/// tensor was kept resident or bounced through host.
#[test]
fn witness_resident_bitexact() {
    let mut rng = test_rng();
    for &(arv, acv, bcv) in &[(3usize, 4usize, 2usize), (4, 3, 5), (2, 5, 3)] {
        let a = rand_base((1 << arv) * (1 << acv), &mut rng);
        let b = rand_base((1 << acv) * (1 << bcv), &mut rng);
        let eq = rand_ext(1 << arv, &mut rng); // collapse_rows → len == rows
        let f = rand_ext(1 << bcv, &mut rng); // g has len == cols

        let (s_per_op, _) = witness_chain_per_op(&a, &b, &eq, &f, arv, acv, bcv);
        let (s_res, _) = witness_chain_resident(&a, &b, &eq, &f, arv, acv, bcv);
        let s_ref = witness_chain_reference(&a, &b, &eq, &f, arv, acv, bcv);

        assert_eq!(s_per_op, s_ref, "per-op != reference ({arv},{acv},{bcv})");
        assert_eq!(s_res, s_ref, "resident != reference ({arv},{acv},{bcv})");
        assert_eq!(s_res, s_per_op, "resident != per-op ({arv},{acv},{bcv})");
    }
}

/// GATE (residency contract): the resident chain must eliminate EXACTLY the
/// witness-tensor round-trip the per-op chain pays — one D→H + one H→D of the
/// O(rows·cols) activation — and nothing else. And in the resident chain the
/// ONLY thing that comes back D→H is the scalar sum (the FS transcript value):
/// the witness activation and the restricted operand never cross the bus.
#[test]
fn witness_resident_eliminates_the_roundtrip() {
    let mut rng = test_rng();
    let (arv, acv, bcv) = (4usize, 3usize, 5usize);
    let (rows, cols) = (1usize << arv, 1usize << bcv);
    let a = rand_base((1 << arv) * (1 << acv), &mut rng);
    let b = rand_base((1 << acv) * (1 << bcv), &mut rng);
    let eq = rand_ext(rows, &mut rng);
    let f = rand_ext(cols, &mut rng);

    let (_, l_per_op) = witness_chain_per_op(&a, &b, &eq, &f, arv, acv, bcv);
    let (_, l_res) = witness_chain_resident(&a, &b, &eq, &f, arv, acv, bcv);

    let witness_bytes = rows * cols * BASE_ELEM_BYTES; // |c| = 2^arv · 2^bcv
    assert_eq!(
        l_per_op.d2h_bytes - l_res.d2h_bytes,
        witness_bytes,
        "eliminated D→H must equal the witness-tensor size"
    );
    assert_eq!(
        l_per_op.h2d_bytes - l_res.h2d_bytes,
        witness_bytes,
        "eliminated H→D must equal the witness-tensor size"
    );
    assert!(l_res.total_bytes() < l_per_op.total_bytes(), "resident must move strictly less");
    // The invariant: only the scalar FS value returns D→H in the resident
    // chain (no O(2ⁿ) witness/operand buffer re-crosses the bus).
    assert_eq!(l_res.d2h_bytes, EXT_ELEM_BYTES, "resident D→H is just the scalar sum");
}

/// GATE (witness math anchor): the pipeline's `witness_gemm` output — read via
/// the resident handle's host view — equals an independent naive field GEMM
/// bit-for-bit. This pins that the modeled on-device GEMM+recombine computes
/// the exact CPU integer-engine value (the box kernel is validated against the
/// same reference), independent of `matmul_field` (which the mirror reuses).
#[test]
fn witness_gemm_matches_naive_field_gemm() {
    let mut rng = test_rng();
    let (arv, acv, bcv) = (5usize, 4usize, 3usize);
    let (ni, nk, nj) = (1usize << arv, 1usize << acv, 1usize << bcv);
    let a = rand_base(ni * nk, &mut rng);
    let b = rand_base(nk * nj, &mut rng);

    let mut p = GpuPipeline::new();
    let a_dev = p.upload_base(&a);
    let b_dev = p.upload_base(&b);
    let c_dev = p.witness_gemm(&a_dev, &b_dev, arv, acv, bcv);

    let mut c_ref = vec![B::zero(); ni * nj];
    for i in 0..ni {
        for j in 0..nj {
            let mut acc = B::zero();
            for k in 0..nk {
                acc += a[i * nk + k] * b[k * nj + j];
            }
            c_ref[i * nj + j] = acc;
        }
    }
    assert_eq!(c_dev.host_view(), &c_ref[..], "witness_gemm != naive field GEMM");
    assert_eq!(c_dev.len(), ni * nj);
}

// ---- OZAKI resident witness gates (task long-pole) --------------------

/// GATE (bit-exactness): the Ozaki resident chain, the per-op chain, the
/// naive-GEMM reference, and the production `matmul_field`/`ozaki_grad_gemm`
/// all produce the identical claimed sum, over BOTH the on-grid forward regime
/// (small ints) and the off-grid backward regime (full-width Goldilocks
/// residues → the balanced-residue int8 path). The value the transcript
/// absorbs cannot depend on whether the int32 planes / recombined witness were
/// kept resident or bounced through host.
#[test]
fn ozaki_witness_resident_bitexact() {
    use crate::matmul::{matmul_field, Matrix};
    let mut rng = test_rng();
    // Small acv keeps the int32 limb accumulation exact (|Σ| ≤ 127²·2^acv < 2³¹).
    for &(arv, acv, bcv) in &[(3usize, 4usize, 2usize), (4, 3, 5), (2, 5, 3)] {
        let (m, n) = (1usize << arv, 1usize << bcv);
        // Full-random Goldilocks operands exercise the OFF-GRID (gradient) path;
        // bit-exact vs matmul_field by the Z→F ring homomorphism.
        let a = Matrix::new(rand_base(m * (1 << acv), &mut rng), arv, acv);
        let b = Matrix::new(rand_base((1 << acv) * n, &mut rng), acv, bcv);
        let eq = rand_ext(m, &mut rng);
        let f = rand_ext(n, &mut rng);

        let (s_per_op, _) = ozaki_witness_chain_per_op(&a, &b, &eq, &f);
        let (s_res, _) = ozaki_witness_chain_resident(&a, &b, &eq, &f);
        let s_ref = witness_chain_reference(&a.evals, &b.evals, &eq, &f, arv, acv, bcv);

        assert_eq!(s_per_op, s_ref, "ozaki per-op != reference ({arv},{acv},{bcv})");
        assert_eq!(s_res, s_ref, "ozaki resident != reference ({arv},{acv},{bcv})");
        assert_eq!(s_res, s_per_op, "ozaki resident != per-op ({arv},{acv},{bcv})");

        // The recombined witness itself equals the CPU FIELD engine
        // (`matmul_field`) bit-for-bit — named precisely, because the same
        // sentence read "the CPU integer engine" in `gpu_pipeline` and hid a
        // 2.4× for months. The box device recombine is gated on this oracle.
        let plan = crate::ozaki_grad::recombine_plan_auto(&a, &b);
        let planes = crate::ozaki_grad::limb_gemm_batched_cpu(
            &plan.a_planes, plan.l_a, &plan.b_planes, plan.l_b, plan.m, plan.k, plan.n,
        );
        let c = crate::ozaki_grad::recombine_planes_cpu::<B>(
            &planes, plan.l_a, plan.l_b, plan.m, plan.n, plan.unscale_exp,
        );
        assert_eq!(c, matmul_field(&a, &b).evals, "ozaki recombine != matmul_field");
        assert_eq!(c, crate::ozaki_grad::ozaki_grad_gemm(&a, &b).evals, "ozaki recombine != ozaki_grad_gemm");
    }
}

/// GATE (residency contract): the Ozaki resident chain must eliminate EXACTLY
/// the two O(2ⁿ)-class Ozaki seams the per-op chain pays — the int8 GEMM's
/// int32 planes coming D→H, and the recombined witness re-uploading H→D — and
/// nothing else. And in the resident chain the ONLY thing that returns D→H is
/// the scalar sum: neither the witness tensor nor the restricted operand ever
/// re-crosses the bus (THE invariant: no O(2ⁿ) buffer re-crosses mid-proof).
#[test]
fn ozaki_witness_resident_eliminates_planes_and_recombine_roundtrip() {
    use crate::matmul::Matrix;
    let mut rng = test_rng();
    let (arv, acv, bcv) = (4usize, 3usize, 5usize);
    let (m, n) = (1usize << arv, 1usize << bcv);
    let a = Matrix::new(rand_base(m * (1 << acv), &mut rng), arv, acv);
    let b = Matrix::new(rand_base((1 << acv) * n, &mut rng), acv, bcv);
    let eq = rand_ext(m, &mut rng);
    let f = rand_ext(n, &mut rng);

    let (_, l_per_op) = ozaki_witness_chain_per_op(&a, &b, &eq, &f);
    let (_, l_res) = ozaki_witness_chain_resident(&a, &b, &eq, &f);

    let plan = crate::ozaki_grad::recombine_plan_auto(&a, &b);
    let int32_plane_bytes = plan.l_a * plan.l_b * m * n * INT32_ELEM_BYTES;
    let witness_bytes = m * n * BASE_ELEM_BYTES;

    assert_eq!(
        l_per_op.d2h_bytes - l_res.d2h_bytes,
        int32_plane_bytes,
        "resident must eliminate exactly the int32-plane D→H"
    );
    assert_eq!(
        l_per_op.h2d_bytes - l_res.h2d_bytes,
        witness_bytes,
        "resident must eliminate exactly the recombined-witness H→D re-upload"
    );
    assert!(l_res.total_bytes() < l_per_op.total_bytes(), "resident must move strictly less");
    // The invariant: only the scalar FS value returns D→H in the resident chain.
    assert_eq!(l_res.d2h_bytes, EXT_ELEM_BYTES, "resident D→H is just the scalar sum");
    // And the ONLY resident H→D traffic is the small int8 planes + the small eq
    // vector — no O(2ⁿ) field buffer (witness, recombined tensor) crosses.
    let resident_h2d = plan.a_planes.len() + plan.b_planes.len() + eq.len() * EXT_ELEM_BYTES;
    assert_eq!(l_res.h2d_bytes, resident_h2d, "resident H→D is only int8 planes + eq");
}
