#![cfg(test)]
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::{Field, One, UniformRand};
use ark_std::test_rng;

fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}

/// GATE: the resident MLE evaluation equals the production `eval_base_at_ext`.
#[test]
fn eval_claim_matches_reference() {
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 3usize), (3, 1), (1, 4)] {
        let m = rand_vec(1 << (nr + nc), &mut rng);
        let point = rand_point(nr + nc, &mut rng);
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&m);
        assert_eq!(eval_claim(&mut p, &dev, nr, nc, &point), eval_base_at_ext(&m, &point));
    }
}

/// GATE: the matmul reduction discharges a TRUE `C = A·B` claim and lands on
/// the TRUE A and B MLEs at the reduced points; the verifier agrees.
#[test]
fn matmul_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for &(nar, nk, nbc) in &[(2usize, 3usize, 2usize), (1, 2, 3), (3, 1, 1)] {
        let (ar, k, bc) = (1usize << nar, 1usize << nk, 1usize << nbc);
        let a = rand_vec(ar * k, &mut rng);
        let b = rand_vec(k * bc, &mut rng);
        let mut c = vec![B::zero(); ar * bc];
        for i in 0..ar {
            for j in 0..bc {
                c[i * bc + j] = (0..k).fold(B::zero(), |s, x| s + a[i * k + x] * b[x * bc + j]);
            }
        }
        let point = rand_point(nbc + nar, &mut rng);
        let c_claim = EvalClaim { value: eval_base_at_ext(&c, &point), point };

        let mut p = GpuPipeline::new();
        let a_dev = p.upload_base(&a);
        let b_dev = p.upload_base(&b);
        let mut pt = Transcript::new(b"mm-reduce");
        let (a_claim, b_claim, proof) =
            matmul_reduce(&mut p, &a_dev, &b_dev, nar, nk, nbc, &c_claim, &mut pt);
        assert_eq!(a_claim.value, eval_base_at_ext(&a, &a_claim.point), "A claim is the true MLE");
        assert_eq!(b_claim.value, eval_base_at_ext(&b, &b_claim.point), "B claim is the true MLE");

        let mut vt = Transcript::new(b"mm-reduce");
        let (va, vb) = verify_matmul_reduce(nar, nk, nbc, &c_claim, &mut vt, &proof).expect("verifies");
        assert_eq!((va.point, va.value), (a_claim.point, a_claim.value));
        assert_eq!((vb.point, vb.value), (b_claim.point, b_claim.value));

        // Tamper: a wrong C claim must not verify.
        let bad = EvalClaim { point: c_claim.point.clone(), value: c_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"mm-reduce");
        assert!(verify_matmul_reduce(nar, nk, nbc, &bad, &mut vt2, &proof).is_none());
    }
}

/// GATE: the row-scale reduction chains a `diag(scale)·X` claim onto the TRUE
/// X MLE, verifies, and rejects both a tampered claim and a different public
/// `scale`.
#[test]
fn rowscale_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 3usize), (1, 2), (3, 1)] {
        let (rows, cols) = (1usize << nr, 1usize << nc);
        let x = rand_vec(rows * cols, &mut rng);
        let scale = rand_vec(rows, &mut rng);
        let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
        let point = rand_point(nr + nc, &mut rng);
        let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };

        let mut p = GpuPipeline::new();
        let x_dev = p.upload_base(&x);
        let mut pt = Transcript::new(b"rowscale");
        let (x_claim, proof) = rowscale_reduce(&mut p, &x_dev, &scale, nr, nc, &n_claim, &mut pt);
        assert_eq!(x_claim.value, eval_base_at_ext(&x, &x_claim.point), "X claim is the true MLE");

        let mut vt = Transcript::new(b"rowscale");
        let vx = verify_rowscale_reduce(&scale, nr, nc, &n_claim, &mut vt, &proof).expect("verifies");
        assert_eq!((vx.point, vx.value), (x_claim.point, x_claim.value));

        let bad = EvalClaim { point: n_claim.point.clone(), value: n_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"rowscale");
        assert!(verify_rowscale_reduce(&scale, nr, nc, &bad, &mut vt2, &proof).is_none());

        let mut bad_scale = scale.clone();
        bad_scale[0] += B::from(1u64);
        let mut vt3 = Transcript::new(b"rowscale");
        assert!(verify_rowscale_reduce(&bad_scale, nr, nc, &n_claim, &mut vt3, &proof).is_none());
    }
}

/// GATE: the SGD update binds `W' = W − lr·grad_W`. A `W'` claim reduces to
/// the TRUE master MLE and the TRUE gradient MLE at the same point, and the
/// HOST verifier reproduces both byte-identically from the same transcript
/// (so the resident prover and the host prover share one verifier).
///
/// The last section is the important one: it is the EXECUTED attack from the
/// red-team pass, kept as a gate so nobody re-derives the wrong mental model.
/// A malicious prover forges `grad_w_at` so the induced W-claim lands exactly
/// on the true master. The opening then accepts. This asserts that it does —
/// documenting that `sgd_reduce` ALONE binds nothing, and that the grad-claim
/// must be discharged by a backward chain.
#[test]
fn sgd_reduce_does_not_bind_without_a_grad_chain() {
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 3usize), (1, 1), (3, 2)] {
        let n = 1usize << (nr + nc);
        let w = rand_vec(n, &mut rng);
        let grad = rand_vec(n, &mut rng);
        let lr = B::from(7u64);
        let wprime: Vec<B> = w.iter().zip(&grad).map(|(&a, &g)| a - lr * g).collect();
        let point = rand_point(nr + nc, &mut rng);
        let wp_claim = EvalClaim { value: eval_base_at_ext(&wprime, &point), point };

        let mut p = GpuPipeline::new();
        let grad_dev = p.upload_base(&grad);
        let mut pt = Transcript::new(b"sgd");
        let (w_claim, g_claim, proof) =
            sgd_reduce(&mut p, &grad_dev, lr, nr, nc, &wp_claim, &mut pt);
        assert_eq!(
            w_claim.value,
            eval_base_at_ext(&w, &w_claim.point),
            "the W claim must be the TRUE master MLE"
        );
        assert_eq!(
            g_claim.value,
            eval_base_at_ext(&grad, &g_claim.point),
            "the grad_W claim must be the TRUE gradient MLE"
        );

        // The host verifier IS the verifier.
        let mut vt = Transcript::new(b"sgd");
        let (vw, vg) = verify_sgd_reduce(lr, &wp_claim, &mut vt, &proof);
        assert_eq!((vw.point, vw.value), (w_claim.point.clone(), w_claim.value));
        assert_eq!((vg.point, vg.value), (g_claim.point, g_claim.value));

        // The host PROVER produces the identical proof from the same witness.
        let mut ht = Transcript::new(b"sgd");
        let (hw, hg, hp) =
            crate::stark::train::ext::prove_sgd_update_ext(&grad, lr, &wp_claim, &mut ht);
        assert_eq!(hp.grad_w_at, proof.grad_w_at, "resident prover == host prover");
        assert_eq!((hw.value, hg.value), (w_claim.value, g_claim.value));

        // A BUGGY prover (honestly evaluates the wrong gradient) does miss
        // the master...
        let mut fake_grad = grad.clone();
        fake_grad[0] += B::from(1u64);
        let mut ft = Transcript::new(b"sgd");
        let fake_dev = p.upload_base(&fake_grad);
        let (bad_w, _, _) = sgd_reduce(&mut p, &fake_dev, lr, nr, nc, &wp_claim, &mut ft);
        assert_ne!(
            bad_w.value,
            eval_base_at_ext(&w, &bad_w.point),
            "a mistaken gradient lands off the true master"
        );

        // ...but a MALICIOUS prover does not evaluate anything. It picks an
        // arbitrary W' and solves for the one free scalar in the proof:
        //     grad_w_at := (W(rho) - W'(rho)) / lr
        // The induced W-claim is then EXACTLY the true master, so the opening
        // ACCEPTS. This gate asserts the attack succeeds, because pretending
        // otherwise is what would license a caller to drop the grad-claim.
        let evil_wprime: Vec<B> = (0..n).map(|i| B::from((i as u64) * 31 + 7)).collect();
        let evil_point = rand_point(nr + nc, &mut rng);
        let evil_claim =
            EvalClaim { value: eval_base_at_ext(&evil_wprime, &evil_point), point: evil_point };
        let lr_inv = <B as ark_ff::Field>::inverse(&lr).expect("lr != 0");
        let w_at = eval_base_at_ext(&w, &evil_claim.point);
        let forged = crate::stark::train::ext::SgdUpdateProofExt {
            grad_w_at: (w_at - evil_claim.value) * crate::goldilocks::lift(lr_inv),
        };
        let mut et = Transcript::new(b"sgd");
        let (evil_w, _evil_g) = verify_sgd_reduce(lr, &evil_claim, &mut et, &forged);
        assert_eq!(
            evil_w.value, w_at,
            "EXECUTED ATTACK: an arbitrary W' induces a W-claim that IS the true \
             master, so the opening accepts. sgd_reduce alone binds nothing — the \
             grad-claim it returns must be discharged by a backward chain."
        );
    }
}

/// The source text of this module, used by the two "no transpose" gates
/// below. A device-to-device transpose moves ZERO bytes, so the transfer
/// ledger physically cannot see one — the only place the absence of a
/// transpose is observable is the reduction's own body.
const SRC: &str = include_str!("../reduce.rs");

/// Everything from `sig` up to the next top-level `pub fn` — i.e. one
/// function's body plus its trailing doc comment. Deliberately crude: it only
/// has to be able to answer "does this reduction reach for a transpose".
fn body_of(sig: &str) -> &'static str {
    let start = SRC.find(sig).expect("function must exist");
    let rest = &SRC[start + sig.len()..];
    &rest[..rest.find("\npub fn ").unwrap_or(rest.len())]
}

/// GATE: the outer-product reduction discharges a TRUE `grad_W = Aᵀ·G` claim,
/// lands on the TRUE A and G MLEs, and is accepted by the HOST verifier
/// VERBATIM — the resident prover and `prove_backward_matmul_ext` emit the
/// bit-identical `BackwardMatmulProofExt`.
///
/// The load-bearing extra assertion is that **no transpose is materialized**:
/// the host must hand its prover an `Aᵀ` (a second O(s·dm) copy) because
/// `prove_matmul_virtual_ext` contracts its first operand's ROW axis, whereas
/// a resident restriction folds either axis of the buffer already on the
/// device. See `body_of` for why the gate is stated at the source level.
#[test]
fn outer_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for &(ns, ndm, nv) in &[(2usize, 3usize, 2usize), (3, 1, 2), (1, 2, 3)] {
        let (s, dm, v) = (1usize << ns, 1usize << ndm, 1usize << nv);
        let a = rand_vec(s * dm, &mut rng); // A: s × dm (the forward activation)
        let g = rand_vec(s * v, &mut rng); // G: s × V  (the incoming gradient)
        // grad_W = Aᵀ·G (dm × V), by an independent reference.
        let mut gw = vec![B::zero(); dm * v];
        for k in 0..dm {
            for j in 0..v {
                gw[k * v + j] =
                    (0..s).fold(B::zero(), |acc, i| acc + a[i * dm + k] * g[i * v + j]);
            }
        }
        let point = rand_point(nv + ndm, &mut rng); // [r_j (V) ‖ r_k (dm)]
        let gw_claim = EvalClaim { value: eval_base_at_ext(&gw, &point), point };

        let mut p = GpuPipeline::new();
        let a_dev = p.upload_base(&a);
        let g_dev = p.upload_base(&g);
        let before = p.ledger();
        let mut pt = Transcript::new(b"outer");
        let (a_claim, g_claim, proof) =
            outer_reduce(&mut p, &a_dev, &g_dev, ns, ndm, nv, &gw_claim, &mut pt);
        assert_eq!(a_claim.value, eval_base_at_ext(&a, &a_claim.point), "A claim is the true MLE");
        assert_eq!(g_claim.value, eval_base_at_ext(&g, &g_claim.point), "G claim is the true MLE");

        // Nothing O(s·dm) crossed the bus: exactly the two eq-vectors in and
        // the per-round poly/challenge scalars out. A materialized transpose
        // would be device-side, so this is a necessary — not sufficient —
        // condition; `body_of` below is the sufficient one.
        let (after, ext) = (p.ledger(), crate::gpu_pipeline::EXT_ELEM_BYTES);
        assert_eq!(after.h2d_bytes - before.h2d_bytes, (dm + v + ns) * ext, "H→D is eq + challenges only");
        assert_eq!(after.d2h_bytes - before.d2h_bytes, 3 * ns * ext, "D→H is the round polys only");
        let body = body_of("pub fn outer_reduce");
        assert!(body.contains("p.restrict"), "the gate must be looking at the real body");
        assert!(
            !body.contains("transpose_resident"),
            "outer_reduce must build its operands with `restrict`'s collapse flag, \
             never by materializing Aᵀ"
        );

        // The HOST verifier accepts the emitted struct verbatim and returns
        // the identical claims.
        let mut vt = Transcript::new(b"outer");
        let (va, vg) = crate::stark::train::ext::verify_backward_matmul_ext(
            ndm, ns, nv, &gw_claim, &mut vt, &proof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((va.point, va.value), (a_claim.point.clone(), a_claim.value));
        assert_eq!((vg.point, vg.value), (g_claim.point.clone(), g_claim.value));
        // …and the local alias forwards the arities in the right order.
        let mut at2 = Transcript::new(b"outer");
        let (aa, ag) = verify_outer_reduce(ns, ndm, nv, &gw_claim, &mut at2, &proof).expect("alias verifies");
        assert_eq!((aa.value, ag.value), (a_claim.value, g_claim.value));

        // The HOST prover — which needs a materialized Aᵀ — produces the
        // bit-identical proof, so the two paths are the same protocol.
        let mut at = vec![B::zero(); dm * s];
        for i in 0..s {
            for k in 0..dm {
                at[k * s + i] = a[i * dm + k];
            }
        }
        let mut ht = Transcript::new(b"outer");
        let (hx, hg, hp) = crate::stark::train::ext::prove_backward_matmul_ext(
            &crate::matmul::Matrix::new(at, ndm, ns),
            &crate::matmul::Matrix::new(g.clone(), ns, nv),
            ns,
            &gw_claim,
            &mut ht,
        );
        assert_eq!(
            hp.matmul.sumcheck.round_polys, proof.matmul.sumcheck.round_polys,
            "resident prover == host prover"
        );
        assert_eq!((hx.point, hx.value), (a_claim.point, a_claim.value));
        assert_eq!((hg.point, hg.value), (g_claim.point, g_claim.value));

        // Tamper: a bumped grad_W claim must reject.
        let bad = EvalClaim { point: gw_claim.point.clone(), value: gw_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"outer");
        assert!(crate::stark::train::ext::verify_backward_matmul_ext(
            ndm, ns, nv, &bad, &mut vt2, &proof
        )
        .is_none());
    }
}

/// GATE: the transposed-weight reduction discharges a TRUE
/// `grad_in = grad_out·Wᵀ` claim and lands on the TRUE `grad_out` and `W`
/// MLEs, in BOTH variants:
///
/// * **virtual `W`** (the commit-nothing SGD path) — the local
///   [`verify_matmul_reduce_bt`] accepts and returns both claims, so the
///   `W` claim can flow into the fp8→master tie instead of a PCS open;
/// * **committed `W`** — the emitted `ChainedMatmulExtProof` is accepted by
///   the HOST `verify_backward_input_matmul_ext` VERBATIM.
///
/// As in [`outer_reduce_chains_and_verifies`], no `Wᵀ` is ever materialized:
/// both operands are built by folding the buffers already on the device.
#[test]
fn matmul_reduce_bt_chains_and_verifies() {
    use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
    let mut rng = test_rng();
    let pcs = LigeroPcs { queries: 40 };
    for &(ns, nv, ndm) in &[(2usize, 3usize, 2usize), (1, 2, 3), (3, 2, 2)] {
        let (s, v, dm) = (1usize << ns, 1usize << nv, 1usize << ndm);
        let grad_out = rand_vec(s * v, &mut rng); // s × V
        let w = rand_vec(dm * v, &mut rng); // dm × V (the FORWARD layout)
        // grad_in[i][k] = Σ_j grad_out[i][j]·W[k][j]  (s × dm), by reference.
        let mut grad_in = vec![B::zero(); s * dm];
        for i in 0..s {
            for k in 0..dm {
                grad_in[i * dm + k] =
                    (0..v).fold(B::zero(), |acc, j| acc + grad_out[i * v + j] * w[k * v + j]);
            }
        }
        let point = rand_point(ndm + ns, &mut rng); // [r_k (dm) ‖ r_i (s)]
        let gi_claim = EvalClaim { value: eval_base_at_ext(&grad_in, &point), point };

        // --- virtual W ---------------------------------------------------
        let mut p = GpuPipeline::new();
        let go_dev = p.upload_base(&grad_out);
        let w_dev = p.upload_base(&w);
        let before = p.ledger();
        let mut pt = Transcript::new(b"bt");
        let (go_claim, w_claim, proof) =
            matmul_reduce_bt(&mut p, &go_dev, &w_dev, ns, nv, ndm, &gi_claim, &mut pt);
        assert_eq!(
            go_claim.value,
            eval_base_at_ext(&grad_out, &go_claim.point),
            "grad_out claim is the true MLE"
        );
        assert_eq!(w_claim.value, eval_base_at_ext(&w, &w_claim.point), "W claim is the true MLE");

        let (after, ext) = (p.ledger(), crate::gpu_pipeline::EXT_ELEM_BYTES);
        assert_eq!(after.h2d_bytes - before.h2d_bytes, (s + dm + nv) * ext, "H→D is eq + challenges only");
        assert_eq!(after.d2h_bytes - before.d2h_bytes, 3 * nv * ext, "D→H is the round polys only");
        let body = body_of("pub fn matmul_reduce_bt");
        assert!(body.contains("p.restrict"), "the gate must be looking at the real body");
        assert!(
            !body.contains("transpose_resident"),
            "matmul_reduce_bt must fold W in place, never materialize Wᵀ"
        );

        let mut vt = Transcript::new(b"bt");
        let (vgo, vw) =
            verify_matmul_reduce_bt(ns, nv, ndm, &gi_claim, &mut vt, &proof).expect("verifies");
        assert_eq!((vgo.point, vgo.value), (go_claim.point.clone(), go_claim.value));
        assert_eq!((vw.point, vw.value), (w_claim.point.clone(), w_claim.value));

        let bad = EvalClaim { point: gi_claim.point.clone(), value: gi_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"bt");
        assert!(
            verify_matmul_reduce_bt(ns, nv, ndm, &bad, &mut vt2, &proof).is_none(),
            "a bumped grad_in claim must reject"
        );

        // --- committed W: the HOST verifier, verbatim ---------------------
        let (w_prover, w_c) = MultilinearPcs::<B>::commit(&pcs, &w, ndm + nv);
        let mut p2 = GpuPipeline::new();
        let go_dev2 = p2.upload_base(&grad_out);
        let w_dev2 = p2.upload_base(&w);
        let mut ct = Transcript::new(b"bt"); // same seed as the virtual run: the sum-check half must coincide
        let (go_c, cproof) = matmul_reduce_bt_committed(
            &mut p2, &pcs, &go_dev2, &w_dev2, &w_prover, ns, nv, ndm, &gi_claim, &mut ct,
        );
        assert_eq!((go_c.point.clone(), go_c.value), (go_claim.point.clone(), go_claim.value));
        assert_eq!(cproof.b_final, w_claim.value, "the open discharges the same W claim");

        let mut cvt = Transcript::new(b"bt");
        let vgo_c = crate::stark::train::ext::verify_backward_input_matmul_ext(
            &pcs, ns, nv, ndm, &w_c, &gi_claim, &mut cvt, &cproof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((vgo_c.point, vgo_c.value), (go_claim.point, go_claim.value));

        // Tamper 1: a bumped grad_in claim. The reduction breaks either at the
        // sum-check or at the W open (the host gate's own formulation).
        let mut cvt2 = Transcript::new(b"bt");
        let broke = match crate::stark::train::ext::verify_backward_input_matmul_ext(
            &pcs, ns, nv, ndm, &w_c, &bad, &mut cvt2, &cproof,
        ) {
            None => true,
            Some(gb) => gb.value != eval_base_at_ext(&grad_out, &gb.point),
        };
        assert!(broke, "a bumped grad_in claim must break the reduction");

        // Tamper 2: the proof is replayed against a DIFFERENT committed W.
        let mut other = w.clone();
        other[0] += B::from(1u64);
        let (_, other_c) = MultilinearPcs::<B>::commit(&pcs, &other, ndm + nv);
        let mut cvt3 = Transcript::new(b"bt");
        assert!(
            crate::stark::train::ext::verify_backward_input_matmul_ext(
                &pcs, ns, nv, ndm, &other_c, &gi_claim, &mut cvt3, &cproof
            )
            .is_none(),
            "the wrong W commitment must reject"
        );
    }
}

/// GATE: the residual split turns a claim on `A+B` into the TRUE A and B
/// claims at the same point, and prover/verifier absorb identically.
#[test]
fn split_sum_claim_splits_linearly() {
    let mut rng = test_rng();
    let (nr, nc) = (2usize, 3usize);
    let n = 1usize << (nr + nc);
    let a = rand_vec(n, &mut rng);
    let b = rand_vec(n, &mut rng);
    let sum: Vec<B> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
    let point = rand_point(nr + nc, &mut rng);
    let sum_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&sum, &point) };

    let mut p = GpuPipeline::new();
    let b_dev = p.upload_base(&b);
    let mut pt = Transcript::new(b"split");
    let (a_claim, b_claim) = split_sum_claim(&mut p, &b_dev, nr, nc, &sum_claim, &mut pt);
    assert_eq!(a_claim.value, eval_base_at_ext(&a, &point), "A claim is the true MLE");
    assert_eq!(b_claim.value, eval_base_at_ext(&b, &point), "B claim is the true MLE");

    let mut vt = Transcript::new(b"split");
    let (va, vb) = verify_split_sum_claim(&sum_claim, b_claim.value, &mut vt);
    assert_eq!(va.value, a_claim.value);
    assert_eq!(vb.value, b_claim.value);
    // Prover and verifier transcripts stay in lockstep.
    assert_eq!(pt.challenge_field_element::<B>(), vt.challenge_field_element::<B>());
}

/// GATE: N claims on the same buffer fuse into one TRUE claim, the verifier
/// agrees (checking the fused eq-weight with the eq kernel), and a tampered
/// input claim is rejected.
#[test]
fn batch_claims_fuses_and_verifies() {
    let mut rng = test_rng();
    let n_vars = 5usize;
    let buf = rand_vec(1 << n_vars, &mut rng);
    for n_claims in 1..=3usize {
        let claims: Vec<EvalClaim<E>> = (0..n_claims)
            .map(|_| {
                let pt = rand_point(n_vars, &mut rng);
                EvalClaim { value: eval_base_at_ext(&buf, &pt), point: pt }
            })
            .collect();

        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&buf);
        let mut pt = Transcript::new(b"batch");
        let (fused, proof) = batch_claims(&mut p, &dev, n_vars, &claims, &mut pt);
        assert_eq!(fused.value, eval_base_at_ext(&buf, &fused.point), "fused claim is the true MLE");

        let mut vt = Transcript::new(b"batch");
        let v = verify_batch_claims(n_vars, &claims, &mut vt, &proof).expect("verifies");
        assert_eq!((v.point, v.value), (fused.point, fused.value));

        let mut bad = claims.clone();
        bad[0].value += E::from(1u64);
        let mut vt2 = Transcript::new(b"batch");
        assert!(
            verify_batch_claims(n_vars, &bad, &mut vt2, &proof).is_none(),
            "a tampered input claim must reject"
        );
    }
}

/// GATE: the resident MULTI-instance claim fusion is byte-for-byte the host
/// prover. This is the test [`batch_claims_multi`]'s doc comment names as
/// its FS-order pin — the resident and host provers must emit an identical
/// proof and leave the transcript in an identical state, or the two families
/// have drifted and one of them is producing proofs the shared verifier
/// only accepts by accident. Ragged claim counts (1, 2, 3) per instance, so
/// the per-instance α loop is exercised, not just the uniform case.
#[test]
fn batch_claims_multi_matches_the_host_prover_bit_exactly() {
    let mut rng = test_rng();
    let n_vars = 5usize;
    let counts = [1usize, 2, 3];
    let m = counts.len();
    let bufs: Vec<Vec<B>> = (0..m).map(|_| rand_vec(1 << n_vars, &mut rng)).collect();
    let per: Vec<Vec<EvalClaim<E>>> = (0..m)
        .map(|h| {
            (0..counts[h])
                .map(|_| {
                    let pt = rand_point(n_vars, &mut rng);
                    EvalClaim { value: eval_base_at_ext(&bufs[h], &pt), point: pt }
                })
                .collect()
        })
        .collect();
    let claims: Vec<&[EvalClaim<E>]> = per.iter().map(|c| c.as_slice()).collect();

    // Resident prover.
    let mut p = GpuPipeline::new();
    let devs: Vec<DeviceResident<B>> = bufs.iter().map(|b| p.upload_base(b)).collect();
    let dev_refs: Vec<&DeviceResident<B>> = devs.iter().collect();
    let mut rt = Transcript::new(b"bcm");
    let (res_out, res_proof) = batch_claims_multi(&mut p, &dev_refs, n_vars, &claims, &mut rt);

    // Host prover, same inputs, same transcript label.
    let host_fs: Vec<&[B]> = bufs.iter().map(|b| b.as_slice()).collect();
    let mut ht = Transcript::new(b"bcm");
    let (host_out, host_proof) =
        crate::stark::attn::ext::prove_batch_n_multi_ext(&host_fs, n_vars, &claims, &mut ht);

    assert_eq!(
        res_proof.batch.round_polys, host_proof.batch.round_polys,
        "resident == host (round polys)"
    );
    assert_eq!(
        (res_proof.batch.f_finals.clone(), res_proof.batch.g_finals.clone()),
        (host_proof.batch.f_finals.clone(), host_proof.batch.g_finals.clone()),
        "resident == host (per-instance finals)"
    );
    for h in 0..m {
        assert_eq!((res_out[h].point.clone(), res_out[h].value), (host_out[h].point.clone(), host_out[h].value));
        assert_eq!(res_out[h].value, eval_base_at_ext(&bufs[h], &res_out[h].point), "instance {h} true MLE");
    }
    // Transcripts in lockstep — this is what pins the finals-binding absorb
    // on BOTH sides (drop it from either and these diverge).
    assert_eq!(rt.challenge_field_element::<B>(), ht.challenge_field_element::<B>());

    // And the shared host verifier accepts the resident proof.
    let mut vt = Transcript::new(b"bcm");
    let v = crate::stark::attn::ext::verify_batch_n_multi_ext(n_vars, &claims, &mut vt, &res_proof)
        .expect("the host verifier accepts the resident proof");
    for h in 0..m {
        assert_eq!((v[h].point.clone(), v[h].value), (res_out[h].point.clone(), res_out[h].value));
    }
}

/// GATE (adaptive forgery): a prover who sees the RLC challenge FIRST can
/// solve `Σ αᵗ·(vₜ − f(pₜ)) = 0` for one claim value and smuggle an arbitrary
/// lie through the batch, paid for by the other claims. This was a real,
/// EXECUTED attack on the previous ordering (alpha squeezed before any claim
/// entered the transcript), and it mattered because the GQA K/V join feeds
/// `batch_claims` values that nothing else pins — `verify_ext` absorbs only
/// round polynomials, never the `*_final` scalars.
///
/// The fix is `absorb_claims` before the squeeze. This gate replays the
/// attack: forge claim 0 to an arbitrary value, compensate claim 1 by exactly
/// the amount that zeroes the RLC under the alpha the OLD ordering would have
/// produced, and require rejection.
#[test]
fn batch_claims_rejects_an_adaptively_forged_claim() {
    let mut rng = test_rng();
    let n_vars = 4usize;
    let n = 1usize << n_vars;
    let f = rand_vec(n, &mut rng);
    let p0 = rand_point(n_vars, &mut rng);
    let p1 = rand_point(n_vars, &mut rng);
    let true0 = eval_base_at_ext(&f, &p0);
    let true1 = eval_base_at_ext(&f, &p1);

    // The attack, exactly as a malicious prover runs it: build an HONEST
    // batch proof, then hand the verifier a DIFFERENT set of claims whose RLC
    // target is identical. Note the prover is not simulated by calling
    // `batch_claims` on the forged claims — that trips the prover's own
    // consistency `debug_assert`, which a malicious prover simply would not
    // run. The proof is honest; only the claims presented to the verifier lie.
    let honest = vec![
        EvalClaim { point: p0.clone(), value: true0 },
        EvalClaim { point: p1.clone(), value: true1 },
    ];
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&f);
    let mut pt = Transcript::new(b"batch-forge");
    let (_fused, proof) = batch_claims(&mut p, &dev, n_vars, &honest, &mut pt);

    // Under the OLD ordering `alpha` did not depend on the claims, so this is
    // the value the attacker could read off in advance...
    let alpha = {
        let mut probe = Transcript::new(b"batch-forge");
        challenge_goldilocks2(&mut probe)
    };
    // ...and these two claims have EXACTLY the same RLC target under it: lie
    // about claim 0 by `delta`, cancel it in claim 1.
    let delta = E::from(12345u64);
    let inv_alpha = <E as ark_ff::Field>::inverse(&alpha).expect("alpha != 0");
    let forged = vec![
        EvalClaim { point: p0.clone(), value: true0 + delta },
        EvalClaim { point: p1.clone(), value: true1 - delta * inv_alpha },
    ];
    assert_ne!(forged[0].value, true0, "the gate must actually be forging");
    assert_eq!(
        forged[0].value + alpha * forged[1].value,
        true0 + alpha * true1,
        "the forgery is real: identical RLC target under a pre-squeezed alpha"
    );

    let mut vt = Transcript::new(b"batch-forge");
    assert!(
        verify_batch_claims(n_vars, &forged, &mut vt, &proof).is_none(),
        "a claim forged against a PRE-squeezed alpha must not survive the batch"
    );

    // Control: the honest claims against the same proof still verify.
    let mut pt2 = Transcript::new(b"batch-forge");
    let (_f2, proof2) = batch_claims(&mut p, &dev, n_vars, &honest, &mut pt2);
    let mut vt2 = Transcript::new(b"batch-forge");
    assert!(
        verify_batch_claims(n_vars, &honest, &mut vt2, &proof2).is_some(),
        "control: honest claims verify"
    );
}

/// GATE: the cast reduction turns a claim on the QUANTIZED output into the
/// TRUE wide-input claim at the POST-REVEAL point, the (host) verifier
/// accepts and lands on the identical point (the resident prover mirrors
/// `cast::verify_chained_ext`'s transcript ops byte for byte), a tampered
/// out-claim rejects, and the reveal volume is the documented shape.
#[test]
fn cast_reduce_chains_and_verifies() {
    use crate::bf16::Bf16;
    let (nr, nc) = (2usize, 3usize);
    let n = 1usize << (nr + nc);
    let frac = 8u32;
    // Wide values that are exact dyadics at `frac`.
    let wide: Vec<B> =
        (0..n).map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, (i * 37 + 5) as u64, frac)).collect();
    let out: Vec<Bf16> = crate::cast::cast_values::<B, Bf16>(&wide, frac);
    let out_field: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    let mut rng = test_rng();
    let point = rand_point(nr + nc, &mut rng);
    let out_claim = EvalClaim { value: eval_base_at_ext(&out_field, &point), point };

    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"cast-reduce");
    let (in_claim, proof) =
        cast_reduce::<Bf16>(&mut p, &wide_dev, &out, nr, nc, frac, &out_claim, &mut pt);
    assert_eq!(in_claim.value, eval_base_at_ext(&wide, &in_claim.point), "in-claim is the true wide MLE");
    // SOUNDNESS (cast.rs module doc): never the caller's point — a prover that
    // knows the point before it fixes the reveal can forge the cast OUTPUT.
    assert_ne!(in_claim.point, out_claim.point, "the in-claim point must be squeezed post-reveal");
    // The ledger counts the Fiat-Shamir RECORD, not the D→H transfer width.
    assert_eq!(proof.reveal_bytes, n * crate::cast::reveal_record_len::<Bf16>());

    let mut vt = Transcript::new(b"cast-reduce");
    let v = verify_cast_reduce::<Bf16>(&out_claim, nr + nc, frac, &mut vt, &proof).expect("verifies");
    assert_eq!((v.point, v.value), (in_claim.point, in_claim.value));

    let bad = EvalClaim { point: out_claim.point.clone(), value: out_claim.value + E::from(1u64) };
    let mut vt2 = Transcript::new(b"cast-reduce");
    assert!(verify_cast_reduce::<Bf16>(&bad, nr + nc, frac, &mut vt2, &proof).is_none());
    // PINNED to the check that fires. `verify_cast_reduce` throws the reason
    // away with `.ok()`, so ask the host verifier directly: a bumped
    // out-claim must fail the OUT-CLAIM comparison (which reports
    // `index: usize::MAX`), not the per-entry rounding scan — otherwise this
    // gate would pass on a proof whose reveal was malformed for some
    // unrelated reason.
    let mut vt3 = Transcript::new(b"cast-reduce");
    assert_eq!(
        crate::cast::verify_chained_ext::<Bf16>(&bad, nr + nc, frac, &mut vt3, &proof.cast).err(),
        Some(crate::cast::CastError::RoundingViolation { index: usize::MAX }),
        "a bumped out-claim must fail the out-claim check, not the rounding scan"
    );
}

/// GATE: `verify_cast_reduce_scaled` refuses an out-of-domain frac instead of
/// narrowing it to `i32` and WRAPPING.
///
/// Both fracs are `u32` and the scale exponent is an `i32`. The unscale used
/// to be `target_frac as i32 - wide_frac as i32`, which for fracs at or above
/// `2^31` wraps twice: `(0, u32::MAX)` — a true difference of `2^32 − 1` —
/// came out as `s = −1` and produced an `unscale` of `2^-1`, silently. Both
/// fracs are public proof metadata, so that is a public parameter the verifier
/// computes from BY WRAPPING.
///
/// The domain check closes it AHEAD of the cast verifier, which matters for
/// two reasons the assertions below pin: the refusal must not depend on some
/// caller's exponent validator having a row for the site, and `wide::pow2`
/// asserts `|e| < 1024`, so an unchecked exponent derived from proof metadata
/// is a verifier-side PANIC (a denial of service) rather than a rejection.
///
/// MUTATION EVIDENCE, executed: deleting the `FRAC_DOMAIN_MAX` guard from
/// `verify_cast_reduce_scaled` turns this gate RED at the first out-of-domain
/// pair.
#[test]
fn an_out_of_domain_cast_frac_is_refused_not_wrapped() {
    use crate::bf16::Bf16;
    let (nr, nc) = (1usize, 2usize);
    let n = 1usize << (nr + nc);
    let frac = 4u32;
    let wide: Vec<B> = (0..n)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 2 == 0, (i * 11 + 3) as u64, frac))
        .collect();
    let out: Vec<Bf16> = crate::cast::cast_values::<B, Bf16>(&wide, frac);
    let out_field: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    let mut rng = test_rng();
    let point = rand_point(nr + nc, &mut rng);
    let out_claim = EvalClaim { value: eval_base_at_ext(&out_field, &point), point };

    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"domain");
    let (_c, proof) =
        cast_reduce::<Bf16>(&mut p, &wide_dev, &out, nr, nc, frac, &out_claim, &mut pt);

    // THE WRAP, as it used to be computed. Stated as an arithmetic fact so the
    // gate documents the attack rather than only its absence.
    assert_eq!(
        (u32::MAX as i32).wrapping_sub(0i32),
        -1,
        "(0, u32::MAX) narrows to a scale exponent of -1 — a difference of 2^32-1 \
         read as 2^-1"
    );

    // Every out-of-domain pair is refused, in BOTH argument positions, and the
    // refusal is fail-closed rather than a panic.
    for (w, t) in [
        (0u32, u32::MAX),
        (u32::MAX, 0u32),
        (FRAC_DOMAIN_MAX + 1, frac),
        (frac, FRAC_DOMAIN_MAX + 1),
        (u32::MAX, u32::MAX - 1),
    ] {
        let mut vt = Transcript::new(b"domain");
        assert!(
            verify_cast_reduce_scaled::<Bf16>(
                CastSite::RevealOnly, &out_claim, nr + nc, w, t, &mut vt, &proof)
                .is_none(),
            "wide_frac {w} / target_frac {t} is outside the frac domain and must be REFUSED"
        );
    }

    // …and the honest, in-domain call still verifies through the same path, so
    // the check is a domain guard and not a blanket refusal.
    let mut vt = Transcript::new(b"domain");
    assert!(
        verify_cast_reduce_scaled::<Bf16>(
            CastSite::RevealOnly, &out_claim, nr + nc, frac, frac, &mut vt, &proof)
            .is_some(),
        "the in-domain case must be untouched"
    );
    // The boundary is inclusive on `FRAC_DOMAIN_MAX` and lands inside `pow2`'s
    // cached range, so the largest admissible difference cannot assert either.
    assert!(FRAC_DOMAIN_MAX < 1024, "the domain must stay inside `wide::pow2`'s range");
    assert!(
        (FRAC_DOMAIN_MAX as i32).checked_sub(0).is_some_and(|d| d.abs() < 1024),
        "the widest admissible scale exponent must be one `pow2` accepts"
    );
}

/// GATE: the lookup reduction turns a claim on `table[values]` into the TRUE
/// values claim at the same point, the (host) verifier accepts, and a
/// tampered out-claim rejects.
#[test]
fn lookup_reduce_chains_and_verifies() {
    use crate::lookup::Table;
    let (nr, nc) = (2usize, 3usize);
    let n = 1usize << (nr + nc);
    // A public table over a small integer domain; values are drawn from it.
    let table = Table::<B> {
        inputs: (0..16u64).map(B::from).collect(),
        outputs: (0..16u64).map(|v| B::from(v * v + 3)).collect(),
    };
    // The table's PUBLIC SPEC — `v -> v^2 + 3` on the domain, and a
    // nothing-up-my-sleeve constant off it. Finding #6: `verify_lookup_reduce`
    // now takes this, so the gate below also pins that a table which is not
    // its spec is REFUSED.
    let spec = |v: B| -> B {
        let c = <B as ark_ff::PrimeField>::into_bigint(v).0[0];
        if c < 16 { B::from(c * c + 3) } else { B::from(0xDEAD_BEEFu64) }
    };
    let values: Vec<B> = (0..n).map(|i| B::from(((i * 7) % 16) as u64)).collect();
    let perm = crate::lookup::table_perm(&values, &table);
    let out: Vec<B> = perm.iter().map(|&j| table.outputs[j]).collect();
    let mut rng = test_rng();
    let point = rand_point(nr + nc, &mut rng);
    let out_claim = EvalClaim { value: eval_base_at_ext(&out, &point), point };

    let mut p = GpuPipeline::new();
    let v_dev = p.upload_base(&values);
    let mut pt = Transcript::new(b"lookup-reduce");
    let (v_claim, proof) = lookup_reduce(&mut p, &v_dev, &table, nr, nc, &out_claim, &mut pt);
    assert_eq!(v_claim.value, eval_base_at_ext(&values, &v_claim.point), "values claim is the true MLE");
    // PACKED: one byte per index at this fixture's 16-entry table, not the
    // eight the reveal used to spend on a value below 256.
    assert_eq!(proof.reveal_bytes, crate::lookup::perm_reveal_bytes(n, table.inputs.len()));
    assert_eq!(proof.reveal_bytes, n, "a 16-entry table indexes in ONE byte");
    // ORDERING (the binding step): the emitted point is squeezed AFTER the
    // perm reveal, so it is NOT the caller's — see `lookup`'s section comment
    // and `chained_lookup_must_reject_the_class_swap_forgery`.
    assert_ne!(v_claim.point, out_claim.point, "values claim must be at the POST-REVEAL point");

    let mut vt = Transcript::new(b"lookup-reduce");
    let v = verify_lookup_reduce(&out_claim, nr + nc, &table, &spec, &mut vt, &proof).expect("verifies");
    assert_eq!((v.point, v.value), (v_claim.point, v_claim.value));

    let bad = EvalClaim { point: out_claim.point.clone(), value: out_claim.value + E::from(1u64) };
    let mut vt2 = Transcript::new(b"lookup-reduce");
    assert!(verify_lookup_reduce(&bad, nr + nc, &table, &spec, &mut vt2, &proof).is_none());

    // FINDING #6: the table itself is now BOUND. A forged table that the perm
    // still indexes consistently — the A5 shape — must be refused, and used
    // to sail straight through this wrapper into the unbound host delegate.
    let forged = Table::<B> {
        inputs: table.inputs.clone(),
        outputs: vec![B::from(42u64); table.outputs.len()],
    };
    let forged_out: Vec<B> = perm.iter().map(|&j| forged.outputs[j]).collect();
    let fpoint = rand_point(nr + nc, &mut rng);
    let fclaim = EvalClaim { value: eval_base_at_ext(&forged_out, &fpoint), point: fpoint };
    let mut fp = Transcript::new(b"lookup-reduce-a5");
    let (_, fproof) = lookup_reduce(&mut p, &v_dev, &forged, nr, nc, &fclaim, &mut fp);
    let mut fvt = Transcript::new(b"lookup-reduce-a5");
    assert!(
        verify_lookup_reduce(&fclaim, nr + nc, &forged, &spec, &mut fvt, &fproof).is_none(),
        "a constant-42 'table' that the perm indexes consistently must be REFUSED — \
         this is the A5 forgery, and without the `spec` parameter this wrapper \
         accepted it (`archive:verifier-boundary` finding #6)"
    );
}

/// GATE: the elementwise-product reduction chains an `A ⊙ B` claim onto the
/// TRUE A and B MLEs at the new point, verifies, and rejects a tampered claim.
#[test]
fn hadamard_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for n_vars in [1usize, 3, 5] {
        let n = 1usize << n_vars;
        let a = rand_vec(n, &mut rng);
        let b = rand_vec(n, &mut rng);
        let h: Vec<B> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
        let point = rand_point(n_vars, &mut rng);
        let h_claim = EvalClaim { value: eval_base_at_ext(&h, &point), point };

        let mut p = GpuPipeline::new();
        let a_dev = p.upload_base(&a);
        let b_dev = p.upload_base(&b);
        let mut pt = Transcript::new(b"hadamard");
        let (a_claim, b_claim, proof) =
            hadamard_reduce(&mut p, &a_dev, &b_dev, n_vars, &h_claim, &mut pt);
        assert_eq!(a_claim.value, eval_base_at_ext(&a, &a_claim.point), "A claim is the true MLE");
        assert_eq!(b_claim.value, eval_base_at_ext(&b, &b_claim.point), "B claim is the true MLE");

        let mut vt = Transcript::new(b"hadamard");
        let (va, vb) =
            verify_hadamard_reduce(n_vars, &h_claim, &mut vt, &proof).expect("verifies");
        assert_eq!((va.point, va.value), (a_claim.point, a_claim.value));
        assert_eq!((vb.point, vb.value), (b_claim.point, b_claim.value));

        let bad = EvalClaim { point: h_claim.point.clone(), value: h_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"hadamard");
        assert!(verify_hadamard_reduce(n_vars, &bad, &mut vt2, &proof).is_none());
    }
}

/// GATE: the elementwise-product VJP. Claims on
/// `(grad_silu, grad_up) = (grad_h ⊙ up, grad_h ⊙ silu)` reduce to claims on
/// `grad_h`, `silu` and `up` that are all the TRUE MLEs; the HOST
/// `verify_dmul_ext` accepts the emitted `DmulProofExt` VERBATIM and returns
/// the identical claims; the HOST prover emits the bit-identical proof; and a
/// bumped incoming claim (either one) rejects.
#[test]
fn dmul_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 3usize), (1, 2), (3, 1)] {
        let n_vars = nr + nc;
        let n = 1usize << n_vars;
        let grad_h = rand_vec(n, &mut rng);
        let silu = rand_vec(n, &mut rng); // the `a` operand of h = a ⊙ b
        let up = rand_vec(n, &mut rng); // the `b` operand
        // The VJP: grad_a = grad_h ⊙ b, grad_b = grad_h ⊙ a.
        let grad_silu: Vec<B> = grad_h.iter().zip(&up).map(|(&g, &u)| g * u).collect();
        let grad_up: Vec<B> = grad_h.iter().zip(&silu).map(|(&g, &s)| g * s).collect();
        let pa = rand_point(n_vars, &mut rng);
        let pb = rand_point(n_vars, &mut rng);
        let ga_claim = EvalClaim { value: eval_base_at_ext(&grad_silu, &pa), point: pa };
        let gb_claim = EvalClaim { value: eval_base_at_ext(&grad_up, &pb), point: pb };

        let mut p = GpuPipeline::new();
        let gh_dev = p.upload_base(&grad_h);
        let silu_dev = p.upload_base(&silu);
        let up_dev = p.upload_base(&up);
        let mut pt = Transcript::new(b"dmul");
        let (gh_claim, a_claim, b_claim, proof) = dmul_reduce(
            &mut p, &gh_dev, &silu_dev, &up_dev, n_vars, &ga_claim, &gb_claim, &mut pt,
        );
        assert_eq!(
            gh_claim.value,
            eval_base_at_ext(&grad_h, &gh_claim.point),
            "grad_h claim is the true MLE"
        );
        assert_eq!(a_claim.value, eval_base_at_ext(&silu, &a_claim.point), "silu claim is the true MLE");
        assert_eq!(b_claim.value, eval_base_at_ext(&up, &b_claim.point), "up claim is the true MLE");

        // The HOST verifier accepts the emitted struct VERBATIM.
        let mut vt = Transcript::new(b"dmul");
        let (vgh, va, vb) = crate::stark::train::ext::verify_dmul_ext(
            n_vars, &ga_claim, &gb_claim, &mut vt, &proof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((vgh.point, vgh.value), (gh_claim.point.clone(), gh_claim.value));
        assert_eq!((va.point, va.value), (a_claim.point.clone(), a_claim.value));
        assert_eq!((vb.point, vb.value), (b_claim.point.clone(), b_claim.value));
        // …and the local alias forwards its arguments in the right order.
        let mut at = Transcript::new(b"dmul");
        let (agh, aa, ab) =
            verify_dmul_reduce(n_vars, &ga_claim, &gb_claim, &mut at, &proof).expect("alias verifies");
        assert_eq!((agh.value, aa.value, ab.value), (gh_claim.value, a_claim.value, b_claim.value));

        // The HOST prover emits the bit-identical proof from the same witness.
        let mx = |v: &[B]| crate::matmul::Matrix::new(v.to_vec(), nr, nc);
        let mut ht = Transcript::new(b"dmul");
        let (hgh, ha, hb, hp) = crate::stark::train::ext::prove_dmul_ext(
            &mx(&grad_h), &mx(&silu), &mx(&up), &ga_claim, &gb_claim, &mut ht,
        );
        assert_eq!(
            hp.had_a.sumcheck_proof.round_polys, proof.had_a.sumcheck_proof.round_polys,
            "resident prover == host prover (grad_a hadamard)"
        );
        assert_eq!(
            hp.had_b.sumcheck_proof.round_polys, proof.had_b.sumcheck_proof.round_polys,
            "resident prover == host prover (grad_b hadamard)"
        );
        assert_eq!(
            hp.gh_batch.sumcheck.round_polys, proof.gh_batch.sumcheck.round_polys,
            "resident prover == host prover (grad_h batch)"
        );
        assert_eq!((hgh.value, ha.value, hb.value), (gh_claim.value, a_claim.value, b_claim.value));

        // Tamper: a bumped incoming claim, on either side, must reject.
        let bad_a =
            EvalClaim { point: ga_claim.point.clone(), value: ga_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"dmul");
        assert!(
            crate::stark::train::ext::verify_dmul_ext(n_vars, &bad_a, &gb_claim, &mut vt2, &proof)
                .is_none(),
            "a bumped grad_silu claim must reject"
        );
        let bad_b =
            EvalClaim { point: gb_claim.point.clone(), value: gb_claim.value + E::from(1u64) };
        let mut vt3 = Transcript::new(b"dmul");
        assert!(
            crate::stark::train::ext::verify_dmul_ext(n_vars, &ga_claim, &bad_b, &mut vt3, &proof)
                .is_none(),
            "a bumped grad_up claim must reject"
        );
    }
}

/// The d-RMSNorm witness at one shape: fixed-point `x` / `grad_n`, the
/// prover's own per-row rsqrt, and the exact field VJP
/// `grad_x = r·grad_n − (r³/N)·dot·x`. Copied from the host gate
/// `stark::train::ext::drmsnorm_matrix_verifies_and_rejects` so the two provers
/// are compared on the same witness.
#[allow(clippy::type_complexity)]
fn drmsnorm_witness(
    rms: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    rng: &mut impl ark_std::rand::Rng,
) -> (Vec<B>, Vec<B>, Vec<f64>, Vec<B>) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    let fld = |v: i64| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
    let inv2 = crate::wide::pow2::<B>(-(rms.in_frac as i32));
    let x_int: Vec<i64> =
        (0..rows * cols).map(|_| i64::from(u16::rand(rng) % 400) - 200).collect();
    let x_evals: Vec<B> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> =
        x_int.iter().map(|&v| v as f64 / 2f64.powi(rms.in_frac as i32)).collect();
    let gn_frac = 12u32;
    let inv_gn = crate::wide::pow2::<B>(-(gn_frac as i32));
    let grad_n: Vec<B> =
        (0..rows * cols).map(|_| fld(i64::from(u16::rand(rng) % 200) - 100) * inv_gn).collect();

    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(rms.n_col as i32));
    let mut grad_x = vec![B::zero(); rows * cols];
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64
            + rms.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, rms.r_frac);
        let dot: B = (0..cols).map(|c| grad_n[r * cols + c] * x_evals[r * cols + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..cols {
            grad_x[r * cols + c] = rf * grad_n[r * cols + c] - cr * x_evals[r * cols + c];
        }
    }
    (x_evals, grad_n, x_real, grad_x)
}

/// GATE: the d-RMSNorm reduction. A `grad_x`-claim reduces to a `grad_n`-claim
/// and an `x`-claim that are both the TRUE MLEs, the HOST
/// `verify_drmsnorm_matrix_chained_ext` accepts the emitted
/// `DrmsNormMatrixProofExt` VERBATIM, and the HOST prover emits the
/// bit-identical proof — which is also the gate on the resident prover's
/// `s_real` derivation ([`drmsnorm_s_real`]), since a different `s_real` would
/// round to a different `r_magnitude`.
///
/// Three tampers, one per soundness pin: a bumped incoming claim, a perturbed
/// public row scale `r`, and a perturbed revealed `dot` row. The last two are
/// what closes the resident gap — `p.drmsnorm_resident` takes `rf`/`coef` as
/// TRUSTED host inputs; here they are bound to the same `x` the chain opens.
#[test]
fn drmsnorm_reduce_chains_and_verifies() {
    use crate::stark::norm::RmsNormParams;
    let mut rng = test_rng();
    for &(n_row_vars, n_col) in &[(1usize, 3usize), (2, 2), (2, 3)] {
        let rms = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let n_vars = n_row_vars + n_col;
        let (x_evals, grad_n, x_real, grad_x) = drmsnorm_witness(&rms, n_row_vars, &mut rng);
        let point = rand_point(n_vars, &mut rng);
        let gx_claim = EvalClaim { value: eval_base_at_ext(&grad_x, &point), point };

        let mut p = GpuPipeline::new();
        let gn_dev = p.upload_base(&grad_n);
        let x_dev = p.upload_base(&x_evals);
        let mut pt = Transcript::new(b"drmsnorm-res");
        let (gn_claim, x_claim, proof) =
            drmsnorm_reduce(&mut p, &gn_dev, &x_dev, &rms, n_row_vars, &gx_claim, &mut pt);
        assert_eq!(
            gn_claim.value,
            eval_base_at_ext(&grad_n, &gn_claim.point),
            "grad_n claim is the true MLE"
        );
        assert_eq!(
            x_claim.value,
            eval_base_at_ext(&x_evals, &x_claim.point),
            "x claim is the true MLE"
        );

        // The reveal is O(rows), not O(2ⁿ) — the T2 projection's assumption.
        // Exact accounting over every revealed vector plus the one revealed
        // `t1`: it depends on `rows` ONLY, never on the row width.
        assert_eq!((proof.sum_sq.len(), proof.dot.len(), proof.r_magnitude.len()), (rows, rows, rows));
        let reveal_bytes = proof.sum_sq.len() * 8
            + proof.r_magnitude.len() * 8
            + proof.dot.len() * 8
            + crate::gpu_pipeline::EXT_ELEM_BYTES; // t1
        assert_eq!(
            reveal_bytes,
            rows * crate::resident::mlp::sound::DRMSNORM_ROW_BYTES
                + crate::gpu_pipeline::EXT_ELEM_BYTES,
            "the d-RMSNorm reveal is exactly DRMSNORM_ROW_BYTES per row + t1"
        );
        // …so it stays below the O(2ⁿ) tensor it binds at every row width
        // past that 37-byte per-row constant — `cols ≥ 8`, i.e. always in a
        // real model (d_model = 2048). The (2,2) toy shape below is the one
        // case where 4 field elements per row are CHEAPER than the reveal;
        // asserting the inequality there would be asserting a falsehood.
        if cols * crate::gpu_pipeline::BASE_ELEM_BYTES
            > crate::resident::mlp::sound::DRMSNORM_ROW_BYTES
        {
            assert!(
                reveal_bytes < rows * cols * crate::gpu_pipeline::BASE_ELEM_BYTES,
                "the d-RMSNorm reveal must stay below the O(2ⁿ) tensor it binds"
            );
        }

        // The HOST verifier accepts the emitted struct VERBATIM.
        let mut vt = Transcript::new(b"drmsnorm-res");
        let (vgn, vx) = crate::stark::train::ext::verify_drmsnorm_matrix_chained_ext(
            &rms, n_row_vars, &gx_claim, &mut vt, &proof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((vgn.point, vgn.value), (gn_claim.point.clone(), gn_claim.value));
        assert_eq!((vx.point, vx.value), (x_claim.point.clone(), x_claim.value));
        // …and the local alias forwards its arguments in the right order.
        let mut at = Transcript::new(b"drmsnorm-res");
        let (agn, ax) =
            verify_drmsnorm_reduce(&rms, n_row_vars, &gx_claim, &mut at, &proof).expect("alias verifies");
        assert_eq!((agn.value, ax.value), (gn_claim.value, x_claim.value));

        // DRIFT PIN for the mutation control used by Tamper 3: on an HONEST
        // proof, `verify_drmsnorm_dot_unbound` must be indistinguishable from
        // the real verifier. If the real verifier ever changes in a way the
        // mutant does not track, this fails loudly instead of leaving Tamper
        // 3 guarded by a stale copy.
        for cut in [DotRlcLink::Target, DotRlcLink::Terminal] {
            let mut mt0 = Transcript::new(b"drmsnorm-res");
            let (mgn, mx) =
                verify_drmsnorm_dot_unbound(&rms, n_row_vars, &gx_claim, cut, &mut mt0, &proof)
                    .expect("the dot-unbound mutant accepts an honest proof");
            assert_eq!(
                (mgn.point, mgn.value, mx.point, mx.value),
                (gn_claim.point.clone(), gn_claim.value, x_claim.point.clone(), x_claim.value),
                "the {cut:?} mutation control differs from the real verifier ONLY in that link"
            );
        }

        // The HOST prover — which needs the O(2ⁿ) float mirror `x_real` the
        // resident twin replaces with an O(rows) decode — emits the
        // bit-identical proof.
        let mut ht = Transcript::new(b"drmsnorm-res");
        let (hgn, hx, hp) = crate::stark::train::ext::prove_drmsnorm_matrix_chained_ext(
            &grad_n, &x_evals, &x_real, &rms, n_row_vars, &gx_claim, &mut ht,
        );
        assert_eq!(hp.sum_sq, proof.sum_sq, "resident sum_sq == host sum_sq");
        assert_eq!(hp.r_magnitude, proof.r_magnitude, "resident rsqrt == host rsqrt");
        assert_eq!(hp.dot, proof.dot, "resident dot == host dot");
        assert_eq!(hp.t1, proof.t1, "resident Term1 == host Term1");
        assert_eq!(
            hp.t1_sumcheck.round_polys, proof.t1_sumcheck.round_polys,
            "resident prover == host prover (Term1)"
        );
        assert_eq!(
            hp.t2_sumcheck.round_polys, proof.t2_sumcheck.round_polys,
            "resident prover == host prover (Term2)"
        );
        assert_eq!(
            hp.sumsq3.round_polys, proof.sumsq3.round_polys,
            "resident prover == host prover (sum_sq RLC)"
        );
        assert_eq!(
            hp.dot3.round_polys, proof.dot3.round_polys,
            "resident prover == host prover (dot RLC)"
        );
        // The FUSED claim plumbing must also be bit-identical: one walk.
        assert_eq!(
            hp.gnx_batch.batch.round_polys, proof.gnx_batch.batch.round_polys,
            "resident prover == host prover (the fused claim batch)"
        );
        assert_eq!(
            (hp.gnx_batch.batch.f_finals.clone(), hp.gnx_batch.batch.g_finals.clone()),
            (proof.gnx_batch.batch.f_finals.clone(), proof.gnx_batch.batch.g_finals.clone()),
            "resident prover == host prover (fused batch finals)"
        );
        assert_eq!((hgn.value, hx.value), (gn_claim.value, x_claim.value));

        // Tamper 1: a bumped incoming grad_x claim. Term2's target is
        // `t1 − grad_x(ρ)`, so the Term2 sum-check no longer sums to it.
        let bad = EvalClaim { point: gx_claim.point.clone(), value: gx_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"drmsnorm-res");
        assert!(
            crate::stark::train::ext::verify_drmsnorm_matrix_chained_ext(
                &rms, n_row_vars, &bad, &mut vt2, &proof
            )
            .is_none(),
            "a bumped grad_x claim must reject"
        );

        // Tamper 2: a perturbed public row scale `r`. This is the gap the
        // resident `drmsnorm_resident` leaves open (`rf` is a trusted host
        // input); the rsqrt reveal check is what closes it.
        let mut bad_r = proof.clone();
        bad_r.r_magnitude[0] += 1;
        let mut vt3 = Transcript::new(b"drmsnorm-res");
        assert!(
            crate::stark::train::ext::verify_drmsnorm_matrix_chained_ext(
                &rms, n_row_vars, &gx_claim, &mut vt3, &bad_r
            )
            .is_none(),
            "a perturbed row scale r must reject at the rsqrt check"
        );

        // Tamper 3, first the NEGATIVE control that says why it has to be a
        // lying prover. The obvious tamper — bump the emitted `proof.dot[0]`
        // — rejects, but NOT because of the (d) RLC: run it against the
        // dot-unbound mutant, whose only difference is that the (d) RLC no
        // longer binds `dot` to anything, and it STILL rejects. So its
        // rejection never touched the check it claimed to test; `dot` is
        // absorbed before τ_a is squeezed, so the bump just re-randomizes
        // every later challenge and the (a) sum_sq RLC dies first.
        let mut bad_dot = proof.clone();
        bad_dot.dot[0] += B::from(1u64);
        for cut in [DotRlcLink::Target, DotRlcLink::Terminal] {
            let mut ut = Transcript::new(b"drmsnorm-res");
            assert!(
                verify_drmsnorm_dot_unbound(&rms, n_row_vars, &gx_claim, cut, &mut ut, &bad_dot)
                    .is_none(),
                "a post-hoc `dot` bump rejects even with the {cut:?} link cut — it is a \
                 re-randomization artefact, not a gate on the dot binding"
            );
        }

        // Tamper 3: a LYING PROVER. It reveals `dot' = dot + e₀` and proves
        // the grad_x that dot' implies, so `sum_sq`, `r`, `t1`, Term1 and
        // Term2 all discharge HONESTLY against dot' and ONLY the (d) row RLC
        // (which ties `dot` back to grad_n and x) can catch it.
        //
        // Bumping `proof.dot[0]` after the fact would NOT test that. `dot` is
        // absorbed before τ_a is squeezed, so the bump only re-randomizes
        // every later challenge and the proof dies at the (a) sum_sq RLC —
        // the first check past the absorb — with the (d) RLC never reached.
        // OBSERVED: deleting the (d) RLC's binding left that old tamper
        // passing and the whole suite green; the mutation control below is
        // the executable form of that observation.
        let rf: Vec<B> = proof
            .r_magnitude
            .iter()
            .map(|&m| crate::wide::fixed_point_to_field::<B>(false, m, rms.r_frac))
            .collect();
        let mut dot_fake = proof.dot.clone();
        dot_fake[0] += B::from(1u64);
        let c_fake: Vec<B> =
            (0..rows).map(|r| rf[r] * rf[r] * rf[r] * inv_n_b(rms.n_col) * dot_fake[r]).collect();
        let grad_x_fake: Vec<B> = (0..rows * cols)
            .map(|i| rf[i / cols] * grad_n[i] - c_fake[i / cols] * x_evals[i])
            .collect();
        let fake_claim = EvalClaim {
            value: eval_base_at_ext(&grad_x_fake, &gx_claim.point),
            point: gx_claim.point.clone(),
        };
        assert_ne!(fake_claim.value, gx_claim.value, "the lie must change the claim");
        let mut ft = Transcript::new(b"drmsnorm-res");
        let (_, _, fake_proof) = drmsnorm_reduce_with_dot(
            &mut p, &gn_dev, &x_dev, &rms, n_row_vars, &fake_claim, dot_fake, B::from(1u64), &mut ft,
        );
        // The lie really is confined to `dot`: everything the verifier checks
        // WITHOUT the (d) RLC is untouched or honestly recomputed.
        assert_eq!(fake_proof.sum_sq, proof.sum_sq, "the lie must not disturb sum_sq");
        assert_eq!(fake_proof.r_magnitude, proof.r_magnitude, "…nor the rsqrt certificate");
        let mut vt4 = Transcript::new(b"drmsnorm-res");
        assert!(
            crate::stark::train::ext::verify_drmsnorm_matrix_chained_ext(
                &rms, n_row_vars, &fake_claim, &mut vt4, &fake_proof
            )
            .is_none(),
            "a wrong revealed dot row must reject at the (d) RLC"
        );

        // MUTATION CONTROL: cut link (i) — and nothing else — and the same
        // lying prover is ACCEPTED. That is what makes the tamper above a
        // real gate on that link rather than a re-randomization artefact.
        let mut mt = Transcript::new(b"drmsnorm-res");
        assert!(
            verify_drmsnorm_dot_unbound(
                &rms, n_row_vars, &fake_claim, DotRlcLink::Target, &mut mt, &fake_proof
            )
            .is_some(),
            "control: with the (d) RLC's round-0 target unbound, the lying prover's proof \
             passes every other check — so that link is exactly what rejected it"
        );

        // Tamper 4: the SECOND lying prover, against the (d) RLC's other
        // link. It reveals `κ·dot` and runs the RLC with its public row
        // selector scaled by the same κ, so the round-0 target matches what
        // the sum-check discharges (link (i) passes), the two finals are
        // still the true grad_n/x MLEs at pt_dot (both claim batches pass),
        // and the ONLY thing left is the terminal comparison — the verifier
        // rebuilds `a_dot` without κ. Deleting that comparison is the
        // mutation the audit ran; Tamper 3 survives it, this one does not.
        let kappa = B::from(2u64);
        let dot_scaled: Vec<B> = proof.dot.iter().map(|&d| d * kappa).collect();
        let c_scaled: Vec<B> = (0..rows)
            .map(|r| rf[r] * rf[r] * rf[r] * inv_n_b(rms.n_col) * dot_scaled[r])
            .collect();
        let grad_x_scaled: Vec<B> = (0..rows * cols)
            .map(|i| rf[i / cols] * grad_n[i] - c_scaled[i / cols] * x_evals[i])
            .collect();
        let scaled_claim = EvalClaim {
            value: eval_base_at_ext(&grad_x_scaled, &gx_claim.point),
            point: gx_claim.point.clone(),
        };
        let mut st = Transcript::new(b"drmsnorm-res");
        let (_, _, scaled_proof) = drmsnorm_reduce_with_dot(
            &mut p, &gn_dev, &x_dev, &rms, n_row_vars, &scaled_claim, dot_scaled, kappa, &mut st,
        );
        let mut vt5 = Transcript::new(b"drmsnorm-res");
        assert!(
            crate::stark::train::ext::verify_drmsnorm_matrix_chained_ext(
                &rms, n_row_vars, &scaled_claim, &mut vt5, &scaled_proof
            )
            .is_none(),
            "a κ-scaled dot RLC must reject at the (d) terminal comparison"
        );
        // …and it is that comparison, not anything else: cut link (ii) and
        // the same proof is ACCEPTED.
        let mut mt2 = Transcript::new(b"drmsnorm-res");
        assert!(
            verify_drmsnorm_dot_unbound(
                &rms, n_row_vars, &scaled_claim, DotRlcLink::Terminal, &mut mt2, &scaled_proof
            )
            .is_some(),
            "control: with the (d) RLC's terminal comparison removed, the κ-scaled prover \
             passes every other check — so that comparison is exactly what rejected it"
        );
        // Cross-check that the two tampers really do cover DIFFERENT links:
        // each survives the mutation that kills the other.
        let mut xt = Transcript::new(b"drmsnorm-res");
        assert!(
            verify_drmsnorm_dot_unbound(
                &rms, n_row_vars, &fake_claim, DotRlcLink::Terminal, &mut xt, &fake_proof
            )
            .is_none(),
            "Tamper 3 survives the terminal cut — which is why Tamper 4 exists"
        );
        let mut xt2 = Transcript::new(b"drmsnorm-res");
        assert!(
            verify_drmsnorm_dot_unbound(
                &rms, n_row_vars, &scaled_claim, DotRlcLink::Target, &mut xt2, &scaled_proof
            )
            .is_none(),
            "Tamper 4 survives the target cut — which is why Tamper 3 exists"
        );
    }
}

/// `1/N` as a base-field element, for the tamper's own VJP recomputation.
fn inv_n_b(n_col: usize) -> B {
    crate::wide::pow2::<B>(-(n_col as i32))
}

/// Which link of the (d) `dot` RLC the mutant below cuts. Breaking EITHER
/// unbinds the revealed `dot` entirely, so each needs its own attack.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DotRlcLink {
    /// (i) the round-0 target: `Σ_r eq(τ_d,r)·dot_r` = the sum `dot3`
    /// discharges. Cut by reading the target off the prover's round-0
    /// polynomial instead of off the revealed `dot`.
    Target,
    /// (ii) the terminal: `expected_dot = eval(a_dot,pt)·gn_final·x_final`,
    /// the `stark::train::ext` comparison the audit found ungated. Cut by
    /// skipping that comparison.
    Terminal,
}

/// MUTANT of `stark::train::ext::verify_drmsnorm_matrix_chained_ext` with ONE
/// link of the (d) `dot` RLC deleted and nothing else changed — the
/// sum-check still runs and still absorbs the same bytes in the same order,
/// so the transcript is untouched.
///
/// This exists so `drmsnorm_reduce_chains_and_verifies` can prove each of its
/// dot tampers is a gate on the link it names and not on some incidental
/// earlier check: the lying prover must be REJECTED by the real verifier and
/// ACCEPTED by the mutant that cut its link. It is pinned against drift by
/// the honest-proof assertion below — on an honest proof BOTH mutants must
/// return exactly what the real verifier returns, so any change to the real
/// verifier that this copy does not track shows up as a failure rather than
/// as a silently weakened control.
#[allow(clippy::too_many_arguments)]
fn verify_drmsnorm_dot_unbound(
    p: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    cut: DotRlcLink,
    transcript: &mut Transcript,
    proof: &crate::stark::train::ext::DrmsNormMatrixProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    use crate::stark::attn::ext::{verify_batch_n_ext, verify_batch_two_ext};
    use crate::sumcheck_ext::{eval_ext_mle, verify3_ext, verify_ext};
    use crate::wide::pow2;
    // `eq_weights_ext` is this module's byte-identical twin of the host
    // verifier's private `stark::train::ext::eq_ext`.
    let eq_ext = eq_weights_ext;
    let n_col = p.n_col;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    if grad_x_claim.point.len() != n_vars
        || proof.sum_sq.len() != rows
        || proof.r_magnitude.len() != rows
        || proof.dot.len() != rows
    {
        return None;
    }
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));

    let mut r_field = Vec::with_capacity(rows);
    for r in 0..rows {
        let s_field = proof.sum_sq[r] * inv_n + eps_field;
        if !crate::reduce::check_rsqrt_approx(
            s_field, proof.r_magnitude[r], p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<B>(),
        ) {
            return None;
        }
        r_field.push(crate::wide::fixed_point_to_field::<B>(false, proof.r_magnitude[r], p.r_frac));
    }
    let c_r: Vec<B> =
        (0..rows).map(|r| r_field[r] * r_field[r] * r_field[r] * inv_n * proof.dot[r]).collect();

    transcript.absorb_field_elements(&proof.sum_sq);
    transcript.absorb_field_elements(&r_field);
    transcript.absorb_field_elements(&proof.dot);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.t1));

    // (a) sum_sq RLC — untouched.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_a = eq_ext(&tau_a);
    let claimed_ss: E = (0..rows).map(|r| eq_tau_a[r] * lift(proof.sum_sq[r])).sum();
    let (pt_ss, expected_ss) = verify3_ext(claimed_ss, n_vars, &proof.sumsq3, transcript)?;
    let a_ss: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    if expected_ss != eval_ext_mle(&a_ss, &pt_ss) * proof.x_final_ss * proof.x_final_ss {
        return None;
    }
    let x_claim_ss = EvalClaim { point: pt_ss, value: proof.x_final_ss };

    // (d) dot RLC — THE MUTATION SITE.
    let tau_d: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_d = eq_ext(&tau_d);
    // Link (i). Real: `Σ_r eq(τ_d,r)·proof.dot[r]`. Cut: taken from the
    // prover's own round-0 polynomial, so `dot` is bound to NOTHING.
    let claimed_dot: E = match cut {
        DotRlcLink::Target => proof.dot3.round_polys[0][0] + proof.dot3.round_polys[0][1],
        DotRlcLink::Terminal => (0..rows).map(|r| eq_tau_d[r] * lift(proof.dot[r])).sum(),
    };
    let (pt_dot, expected_dot) = verify3_ext(claimed_dot, n_vars, &proof.dot3, transcript)?;
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau_d[i / cols]).collect();
    // Link (ii). Real: always compared. Cut: skipped, so the sum-check may
    // have discharged a DIFFERENT polynomial than the one `dot` names.
    if cut != DotRlcLink::Terminal
        && expected_dot != eval_ext_mle(&a_dot, &pt_dot) * proof.gn_final_dot * proof.x_final_dot
    {
        return None;
    }
    let gn_claim_dot = EvalClaim { point: pt_dot.clone(), value: proof.gn_final_dot };
    let x_claim_dot = EvalClaim { point: pt_dot, value: proof.x_final_dot };

    // (b1) Term1 = t1 — untouched.
    let eq_rho = eq_ext(&grad_x_claim.point);
    let w1: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(r_field[i / cols])).collect();
    let (pt_t1, expected_t1) = verify_ext(proof.t1, n_vars, &proof.t1_sumcheck, transcript)?;
    if expected_t1 != eval_ext_mle(&w1, &pt_t1) * proof.gn_final_t1 {
        return None;
    }
    let gn_claim_t1 = EvalClaim { point: pt_t1, value: proof.gn_final_t1 };

    // (b2) Term2 = t1 − grad_x(ρ) — untouched.
    let t2 = proof.t1 - grad_x_claim.value;
    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(c_r[i / cols])).collect();
    let (pt_t2, expected_t2) = verify_ext(t2, n_vars, &proof.t2_sumcheck, transcript)?;
    if expected_t2 != eval_ext_mle(&w2, &pt_t2) * proof.x_final_t2 {
        return None;
    }
    let x_claim_t2 = EvalClaim { point: pt_t2, value: proof.x_final_t2 };

    // Mirrors the real verifier's FUSED claim plumbing (one walk).
    let gn_claims = [gn_claim_t1, gn_claim_dot];
    let x_claims = [x_claim_ss, x_claim_dot, x_claim_t2];
    let out = crate::stark::attn::ext::verify_batch_n_multi_ext(
        n_vars,
        &[&gn_claims, &x_claims],
        transcript,
        &proof.gnx_batch,
    )?;
    Some((out[0].clone(), out[1].clone()))
}

/// Independent d-softmax witness. `p` (softmax weights) and `grad_p` as small
/// fixed-point field values, plus the TRUE VJP
/// `grad_z[r][c] = p·grad_p − p·dot_r` computed by a plain host loop that
/// shares NO code with the prover (the recurring trap: a reference that calls
/// the code under test proves nothing).
fn dsoftmax_witness(
    n_row_vars: usize,
    n_col_vars: usize,
    rng: &mut impl ark_std::rand::Rng,
) -> (Vec<B>, Vec<B>, Vec<B>) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let fld = |v: i64| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
    let inv = crate::wide::pow2::<B>(-12);
    let p_evals: Vec<B> =
        (0..rows * cols).map(|_| B::from((u16::rand(rng) % 256) as u64) * inv).collect();
    let grad_p: Vec<B> =
        (0..rows * cols).map(|_| fld(i64::from(u16::rand(rng) % 200) - 100) * inv).collect();
    let mut grad_z = vec![B::zero(); rows * cols];
    for r in 0..rows {
        let dot: B = (0..cols).map(|c| p_evals[r * cols + c] * grad_p[r * cols + c]).sum();
        for c in 0..cols {
            let i = r * cols + c;
            grad_z[i] = p_evals[i] * grad_p[i] - p_evals[i] * dot;
        }
    }
    (p_evals, grad_p, grad_z)
}

/// GATE: the d-softmax reduction. A `grad_z`-claim reduces to a `grad_p`-claim
/// and a `P`-claim that are both the TRUE MLEs (checked with
/// `eval_base_at_ext` against the independent witness above), the HOST
/// `verify_dsoftmax_matrix_ext` accepts the emitted `DsoftmaxProofExt`
/// VERBATIM, and the HOST prover emits the bit-identical proof.
///
/// Two tampers, one per soundness pin:
/// * a bumped incoming `grad_z` claim — caught by Term2, whose target is
///   `t1 − grad_z(ρ)`, i.e. the only place the incoming claim enters;
/// * a LYING PROVER that reveals a wrong `dot` row and proves the
///   correspondingly-wrong `grad_z` — caught by the (d) row RLC, the only
///   thing that binds the revealed `dot` to `(P, grad_p)`. Bumping the proof
///   struct's `dot` after the fact would NOT test that: `dot` is absorbed
///   first, so it would merely re-randomize every later challenge.
#[test]
fn dsoftmax_reduce_chains_and_verifies() {
    let mut rng = test_rng();
    for &(n_row_vars, n_col_vars) in &[(1usize, 3usize), (2, 2), (2, 3)] {
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        let n_vars = n_row_vars + n_col_vars;
        let (p_evals, grad_p, grad_z) = dsoftmax_witness(n_row_vars, n_col_vars, &mut rng);
        let point = rand_point(n_vars, &mut rng);
        let gz_claim = EvalClaim { value: eval_base_at_ext(&grad_z, &point), point };

        let mut pl = GpuPipeline::new();
        let p_dev = pl.upload_base(&p_evals);
        let gp_dev = pl.upload_base(&grad_p);
        let mut pt = Transcript::new(b"dsoftmax-res");
        let (gp_claim, p_claim, proof) = dsoftmax_reduce(
            &mut pl, &p_dev, &gp_dev, n_row_vars, n_col_vars, &gz_claim, &mut pt,
        );
        assert_eq!(
            gp_claim.value,
            eval_base_at_ext(&grad_p, &gp_claim.point),
            "grad_p claim is the true MLE"
        );
        assert_eq!(
            p_claim.value,
            eval_base_at_ext(&p_evals, &p_claim.point),
            "P claim is the true MLE"
        );

        // The reveal is O(rows), not O(2ⁿ) — the T2 projection's assumption
        // (`resident::mlp::sound::DSOFTMAX_ROW_BYTES` per row, plus `t1`).
        assert_eq!(proof.dot.len(), rows, "one revealed dot per row");
        let reveal_bytes =
            proof.dot.len() * 8 + crate::gpu_pipeline::EXT_ELEM_BYTES; // dot + t1
        assert_eq!(
            reveal_bytes,
            rows * crate::resident::mlp::sound::DSOFTMAX_ROW_BYTES
                + crate::gpu_pipeline::EXT_ELEM_BYTES,
            "the d-softmax reveal is exactly DSOFTMAX_ROW_BYTES per row + t1"
        );
        assert!(
            reveal_bytes < rows * cols * crate::gpu_pipeline::BASE_ELEM_BYTES,
            "the d-softmax reveal must stay below the O(2ⁿ) tensor it binds"
        );

        // The HOST verifier accepts the emitted struct VERBATIM.
        let mut vt = Transcript::new(b"dsoftmax-res");
        let (vgp, vp) = crate::stark::train::ext::verify_dsoftmax_matrix_ext(
            n_row_vars, n_col_vars, &gz_claim, &mut vt, &proof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((vgp.point, vgp.value), (gp_claim.point.clone(), gp_claim.value));
        assert_eq!((vp.point, vp.value), (p_claim.point.clone(), p_claim.value));
        // …and the local alias forwards its arguments in the right order.
        let mut at = Transcript::new(b"dsoftmax-res");
        let (agp, ap) =
            verify_dsoftmax_reduce(n_row_vars, n_col_vars, &gz_claim, &mut at, &proof)
                .expect("alias verifies");
        assert_eq!((agp.value, ap.value), (gp_claim.value, p_claim.value));

        // The HOST prover emits the bit-identical proof — the port is
        // op-for-op, including the transcript order.
        let mut ht = Transcript::new(b"dsoftmax-res");
        let (hgp, hp_claim, hp) = crate::stark::train::ext::prove_dsoftmax_matrix_ext(
            &p_evals, &grad_p, n_row_vars, n_col_vars, &gz_claim, &mut ht,
        );
        assert_eq!(hp.dot, proof.dot, "resident dot == host dot");
        assert_eq!(hp.t1, proof.t1, "resident Term1 == host Term1");
        assert_eq!(
            hp.term1_3.round_polys, proof.term1_3.round_polys,
            "resident prover == host prover (Term1)"
        );
        assert_eq!(
            hp.term2.round_polys, proof.term2.round_polys,
            "resident prover == host prover (Term2)"
        );
        assert_eq!(
            hp.dot3.round_polys, proof.dot3.round_polys,
            "resident prover == host prover (dot RLC)"
        );
        // The FUSED claim plumbing must also be bit-identical: one walk,
        // the same α-combined round polys and the same per-instance finals.
        assert_eq!(
            hp.pgp_batch.batch.round_polys, proof.pgp_batch.batch.round_polys,
            "resident prover == host prover (the fused claim batch)"
        );
        assert_eq!(
            (hp.pgp_batch.batch.f_finals.clone(), hp.pgp_batch.batch.g_finals.clone()),
            (proof.pgp_batch.batch.f_finals.clone(), proof.pgp_batch.batch.g_finals.clone()),
            "resident prover == host prover (fused batch finals)"
        );
        assert_eq!((hgp.value, hp_claim.value), (gp_claim.value, p_claim.value));

        // Tamper 1: a bumped incoming grad_z claim. Term2's target is
        // `t1 − grad_z(ρ)`, so the Term2 sum-check no longer sums to it.
        let bad = EvalClaim { point: gz_claim.point.clone(), value: gz_claim.value + E::from(1u64) };
        let mut vt2 = Transcript::new(b"dsoftmax-res");
        assert!(
            crate::stark::train::ext::verify_dsoftmax_matrix_ext(
                n_row_vars, n_col_vars, &bad, &mut vt2, &proof
            )
            .is_none(),
            "a bumped grad_z claim must reject"
        );

        // Tamper 2: a LYING PROVER. It reveals `dot' = dot + e₀` and proves
        // the grad_z that dot' implies — every sum-check is internally
        // honest, so ONLY the (d) row RLC (which ties `dot` back to P and
        // grad_p) can catch it.
        let mut dot_fake: Vec<B> = (0..rows)
            .map(|r| (0..cols).map(|c| p_evals[r * cols + c] * grad_p[r * cols + c]).sum())
            .collect();
        dot_fake[0] += B::from(1u64);
        let grad_z_fake: Vec<B> = (0..rows * cols)
            .map(|i| p_evals[i] * grad_p[i] - p_evals[i] * dot_fake[i / cols])
            .collect();
        let fake_claim = EvalClaim {
            value: eval_base_at_ext(&grad_z_fake, &gz_claim.point),
            point: gz_claim.point.clone(),
        };
        assert_ne!(fake_claim.value, gz_claim.value, "the lie must change the claim");
        let mut ft = Transcript::new(b"dsoftmax-res");
        let (_, _, fake_proof) = dsoftmax_reduce_with_dot(
            &mut pl, &p_dev, &gp_dev, n_row_vars, n_col_vars, &fake_claim, dot_fake, &mut ft,
        );
        let mut vt3 = Transcript::new(b"dsoftmax-res");
        assert!(
            crate::stark::train::ext::verify_dsoftmax_matrix_ext(
                n_row_vars, n_col_vars, &fake_claim, &mut vt3, &fake_proof
            )
            .is_none(),
            "a wrong revealed dot row must reject at the (d) RLC"
        );
    }
}

/// GATE (composition): the three reductions chain into the head's shape —
/// `logits = (diag(r)·X)·W` reduces to a claim on X — using ONLY the toolkit.
/// This is the pattern every layer port follows.
#[test]
fn toolkit_composes_into_a_head_shaped_chain() {
    let mut rng = test_rng();
    let (ns, nm, nv) = (2usize, 3usize, 2usize);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    let x = rand_vec(s * dm, &mut rng);
    let r = rand_vec(s, &mut rng);
    let normed: Vec<B> = (0..s * dm).map(|i| x[i] * r[i / dm]).collect();
    let w = rand_vec(dm * vocab, &mut rng);
    let mut logits = vec![B::zero(); s * vocab];
    for i in 0..s {
        for j in 0..vocab {
            logits[i * vocab + j] =
                (0..dm).fold(B::zero(), |acc, k| acc + normed[i * dm + k] * w[k * vocab + j]);
        }
    }
    let point = rand_point(nv + ns, &mut rng);
    let logits_claim = EvalClaim { value: eval_base_at_ext(&logits, &point), point };

    let mut p = GpuPipeline::new();
    let n_dev = p.upload_base(&normed);
    let w_dev = p.upload_base(&w);
    let x_dev = p.upload_base(&x);
    let mut pt = Transcript::new(b"compose");
    let (n_claim, w_claim, mm_proof) =
        matmul_reduce(&mut p, &n_dev, &w_dev, ns, nm, nv, &logits_claim, &mut pt);
    let (x_claim, rs_proof) = rowscale_reduce(&mut p, &x_dev, &r, ns, nm, &n_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x, &x_claim.point));
    assert_eq!(w_claim.value, eval_base_at_ext(&w, &w_claim.point));

    let mut vt = Transcript::new(b"compose");
    let (vn, _vw) = verify_matmul_reduce(ns, nm, nv, &logits_claim, &mut vt, &mm_proof).expect("mm");
    let vx = verify_rowscale_reduce(&r, ns, nm, &vn, &mut vt, &rs_proof).expect("rowscale");
    assert_eq!((vx.point, vx.value), (x_claim.point, x_claim.value));
}

/// The body `batch_claims` carried until 2026-09-23, VERBATIM — one resident
/// `eq` buffer PER CLAIM, all live across one `rlc_ext_resident` call. It is
/// the `m · 2^n_vars · 16 B` weight `rlc_eq_resident` replaced, kept only as the
/// reference the streamed form is pinned against. Also returns the combined
/// weight, materialised, so the pin can be element-wise and not only on the
/// sum-check's outputs.
fn batch_claims_materialized_reference(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> (EvalClaim<E>, BatchClaimsProof, Vec<E>) {
    assert!(!claims.is_empty(), "batch_claims needs at least one claim");
    assert_eq!(buf.len(), 1usize << n_vars, "batch_claims shape");
    absorb_claims(t, claims);
    let alpha = challenge_goldilocks2(t);

    let eqs: Vec<DeviceResident<E>> = claims
        .iter()
        .map(|c| {
            assert_eq!(c.point.len(), n_vars, "batch_claims claim arity");
            p.eq_ext_resident(&c.point)
        })
        .collect();
    let mut power = E::from(1u64);
    let mut target = E::zero();
    let mut terms: Vec<(E, &DeviceResident<E>)> = Vec::with_capacity(claims.len());
    for (c, eq) in claims.iter().zip(&eqs) {
        terms.push((power, eq));
        target += power * c.value;
        power *= alpha;
    }
    let w = p.rlc_ext_resident(&terms);
    let fe = p.lift_ext_resident(buf);
    let rs = p.sumcheck_resident(&w, &fe, t);
    assert_eq!(rs.claimed_sum, target, "the reference must discharge the RLC target");
    let w_host = p.materialize_ext(&w);
    (
        EvalClaim { point: rs.point, value: rs.g_final },
        BatchClaimsProof { sumcheck: rs.proof, f_final: rs.g_final, masked: None },
        w_host,
    )
}

/// GATE (batchmem-0923): the STREAMED batching weight changes NOTHING but the
/// memory. Against the verbatim pre-fix body above, for `1`, `2` and `7` claims:
///
/// 1. the combined weight `Σ αʲ·eq(z_j, ·)`, ELEMENT-WISE, at the same `α`;
/// 2. the emitted sum-check round polynomials (the wire bytes of the batch);
/// 3. the fused claim (point, value) and `f_final`;
/// 4. the transcript DIGEST after the batch — every absorbed byte, not a
///    sampled challenge.
///
/// `1` covers the new no-copy path (the `eq` itself, no one-term RLC), `2` the
/// common site, `7` a batch long enough that a pairwise accumulator that
/// dropped or reordered a term would have to show it.
#[test]
fn batch_claims_streams_and_matches_the_materialized_reference() {
    let mut rng = test_rng();
    let n_vars = 6usize;
    let buf = rand_vec(1 << n_vars, &mut rng);
    for n_claims in [1usize, 2, 7] {
        let claims: Vec<EvalClaim<E>> = (0..n_claims)
            .map(|_| {
                let pt = rand_point(n_vars, &mut rng);
                EvalClaim { value: eval_base_at_ext(&buf, &pt), point: pt }
            })
            .collect();

        let mut p_new = GpuPipeline::new();
        let dev_new = p_new.upload_base(&buf);
        let mut t_new = Transcript::new(b"batchmem");
        let (c_new, pr_new) = batch_claims(&mut p_new, &dev_new, n_vars, &claims, &mut t_new);

        let mut p_old = GpuPipeline::new();
        let dev_old = p_old.upload_base(&buf);
        let mut t_old = Transcript::new(b"batchmem");
        let (c_old, pr_old, w_old) =
            batch_claims_materialized_reference(&mut p_old, &dev_old, n_vars, &claims, &mut t_old);

        // (1) the weight, element-wise, at the α the batch itself squeezed.
        let alpha = {
            let mut t = Transcript::new(b"batchmem");
            absorb_claims(&mut t, &claims);
            challenge_goldilocks2(&mut t)
        };
        let w_new = rlc_eq_resident(&mut p_new, n_vars, &claims, alpha, "arity");
        let w_new = p_new.materialize_ext(&w_new);
        assert_eq!(w_new.len(), 1 << n_vars, "the streamed weight is one 2^n_vars buffer");
        assert_eq!(w_new, w_old, "streamed weight != materialised weight ({n_claims} claims)");

        // (2)-(4) the batch as the transcript and the wire see it.
        assert_eq!(
            pr_new.sumcheck.round_polys, pr_old.sumcheck.round_polys,
            "round polynomials moved ({n_claims} claims)"
        );
        assert_eq!(
            (c_new.point.clone(), c_new.value, pr_new.f_final),
            (c_old.point.clone(), c_old.value, pr_old.f_final),
            "fused claim moved ({n_claims} claims)"
        );
        assert_eq!(t_new.digest(), t_old.digest(), "transcript bytes moved ({n_claims} claims)");

        // And the unchanged verifier still accepts it.
        let mut vt = Transcript::new(b"batchmem");
        let v = verify_batch_claims(n_vars, &claims, &mut vt, &pr_new).expect("verifies");
        assert_eq!((v.point, v.value), (c_new.point, c_new.value));
    }
}

// ---------------------------------------------------------------------------
// boolpoint-0923: the boolean-point fast path of `rlc_eq_resident`.
// ---------------------------------------------------------------------------

/// `bin⁻¹(idx)` over `n` coordinates, little-endian — the SAME map
/// `zkml_reduction::resident::mlp::sound::exhibit_claim_at` and
/// `CommittedLogitRowDims::point_entry` use to state their boolean claims.
fn bool_point(n: usize, idx: usize) -> Vec<E> {
    (0..n).map(|j| E::from(((idx >> j) & 1) as u64)).collect()
}

fn claim_on(buf: &[B], point: Vec<E>) -> EvalClaim<E> {
    EvalClaim { value: eval_base_at_ext(buf, &point), point }
}

/// The weight `rlc_eq_resident` builds, materialised, and the H→D bytes it
/// moved building it. The bytes are what tells the two paths apart without a
/// production counter: `eq_ext_resident` uploads its `n_vars` point scalars
/// (`n_vars · 16 B` per claim), the scatter uploads ONE `2^n_vars` buffer.
fn weight_and_h2d(p: &mut GpuPipeline, n_vars: usize, claims: &[EvalClaim<E>], alpha: E) -> (Vec<E>, usize) {
    let before = p.ledger().h2d_bytes;
    let w = rlc_eq_resident(p, n_vars, claims, alpha, "arity");
    let moved = p.ledger().h2d_bytes - before;
    (p.materialize_ext(&w), moved)
}

/// `batch_claims` against the verbatim pre-streaming body — which builds an
/// `eq` for EVERY claim, boolean or not, so it is the slow path by
/// construction — on: the weight element-wise at the batch's own `α`, the
/// round polynomials, the fused claim and `f_final`, the transcript DIGEST, and
/// the verifier. Returns the H→D bytes the fast-path weight moved, for the
/// caller's path assertion.
fn assert_batch_matches_reference(n_vars: usize, buf: &[B], claims: &[EvalClaim<E>], what: &str) -> usize {
    let mut p_new = GpuPipeline::new();
    let dev_new = p_new.upload_base(buf);
    let mut t_new = Transcript::new(b"boolpoint");
    let (c_new, pr_new) = batch_claims(&mut p_new, &dev_new, n_vars, claims, &mut t_new);

    let mut p_old = GpuPipeline::new();
    let dev_old = p_old.upload_base(buf);
    let mut t_old = Transcript::new(b"boolpoint");
    let (c_old, pr_old, w_old) =
        batch_claims_materialized_reference(&mut p_old, &dev_old, n_vars, claims, &mut t_old);

    let alpha = {
        let mut t = Transcript::new(b"boolpoint");
        absorb_claims(&mut t, claims);
        challenge_goldilocks2(&mut t)
    };
    let mut p_w = GpuPipeline::new();
    let (w_new, moved) = weight_and_h2d(&mut p_w, n_vars, claims, alpha);
    assert_eq!(w_new, w_old, "{what}: fast-path weight != materialised weight");
    assert_eq!(
        pr_new.sumcheck.round_polys, pr_old.sumcheck.round_polys,
        "{what}: round polynomials moved"
    );
    assert_eq!(
        (c_new.point.clone(), c_new.value, pr_new.f_final),
        (c_old.point.clone(), c_old.value, pr_old.f_final),
        "{what}: fused claim moved"
    );
    assert_eq!(t_new.digest(), t_old.digest(), "{what}: transcript bytes moved");
    let mut vt = Transcript::new(b"boolpoint");
    let v = verify_batch_claims(n_vars, claims, &mut vt, &pr_new).expect("verifies");
    assert_eq!((v.point, v.value), (c_new.point, c_new.value), "{what}: verifier disagrees");
    moved
}

/// GATE (boolpoint-0923, test a): an ALL-BOOLEAN batch — the committed `mlp.h`
/// exhibit's shape — scatters to the identical weight, round polynomials,
/// fused claim and transcript digest, at `1`, `2`, `7` and `2^6` claims. The
/// `2^6` batch on `2^6` indices repeats indices (`(7j² + 3) mod 64`), so the
/// scatter's `+=` is exercised, not only its `=`. The H→D count proves the
/// fast path RAN: one `2^n` upload and not one `eq` point.
#[test]
fn boolean_claims_scatter_to_the_same_weight() {
    let mut rng = test_rng();
    let n_vars = 6usize;
    let buf = rand_vec(1 << n_vars, &mut rng);
    for m in [1usize, 2, 7, 1 << 6] {
        let claims: Vec<EvalClaim<E>> =
            (0..m).map(|j| claim_on(&buf, bool_point(n_vars, (7 * j * j + 3) % (1 << n_vars)))).collect();
        let moved = assert_batch_matches_reference(n_vars, &buf, &claims, &format!("{m} boolean claims"));
        assert_eq!(
            moved,
            (1 << n_vars) * crate::gpu_pipeline::EXT_ELEM_BYTES,
            "{m} boolean claims: the weight must be ONE scatter upload and no eq build"
        );
    }
}

/// GATE (boolpoint-0923, test b): a MIXED batch — the logit row's and the
/// exhibit join's shape — with 3 boolean and 2 extension claims INTERLEAVED
/// (`bool, ext, bool, ext, bool`), so a fast path that renumbered the powers
/// by subset instead of by original position would give the wrong `αʲ` and
/// fail the weight. Also the extension claim FIRST, which is `mlp.h`'s order
/// (`h_claim` then the exhibit), where the scatter buffer is the accumulator
/// the first `eq` is combined into.
#[test]
fn a_mixed_batch_scatters_only_its_boolean_claims() {
    let mut rng = test_rng();
    let n_vars = 6usize;
    let buf = rand_vec(1 << n_vars, &mut rng);
    let bl = |i: usize| claim_on(&buf, bool_point(n_vars, i));
    let e0 = claim_on(&buf, rand_point(n_vars, &mut rng));
    let e1 = claim_on(&buf, rand_point(n_vars, &mut rng));
    for (what, claims) in [
        ("interleaved", vec![bl(5), e0.clone(), bl(40), e1.clone(), bl(5)]),
        ("extension first", vec![e0.clone(), bl(63), bl(0), bl(17), e1.clone()]),
    ] {
        let moved = assert_batch_matches_reference(n_vars, &buf, &claims, what);
        assert_eq!(
            moved,
            ((1 << n_vars) + 2 * n_vars) * crate::gpu_pipeline::EXT_ELEM_BYTES,
            "{what}: one scatter upload plus exactly the two extension claims' eq points"
        );
    }
}

/// GATE (boolpoint-0923, test c): a point boolean in every coordinate but ONE
/// is not boolean, and takes the streamed `eq` path. Four spellings of the odd
/// coordinate — `2`, `X` (`c0 = 0, c1 = 1`), `1 + X`, and `−1` — because the
/// predicate's easy mistakes are reading only `c0`, or testing `≤ 1` on a
/// canonical integer. The H→D count proves the path (every claim uploaded its
/// `n_vars` eq scalars, no `2^n` buffer); the reference proves the value.
#[test]
fn a_point_boolean_in_all_but_one_coordinate_takes_the_slow_path() {
    let mut rng = test_rng();
    let n_vars = 6usize;
    let buf = rand_vec(1 << n_vars, &mut rng);
    let odd = [
        E::from(2u64),
        crate::goldilocks::ext_basis(1),
        E::from(1u64) + crate::goldilocks::ext_basis(1),
        -E::from(1u64),
    ];
    assert!(is_boolean_point(&bool_point(n_vars, 45)), "a true boolean point must pass");
    let claims: Vec<EvalClaim<E>> = odd
        .iter()
        .enumerate()
        .map(|(k, &o)| {
            let mut z = bool_point(n_vars, 45);
            z[k + 1] = o;
            assert!(!is_boolean_point(&z), "{o:?} at coordinate {} is not boolean", k + 1);
            claim_on(&buf, z)
        })
        .collect();
    let moved = assert_batch_matches_reference(n_vars, &buf, &claims, "near-boolean");
    assert_eq!(
        moved,
        claims.len() * n_vars * crate::gpu_pipeline::EXT_ELEM_BYTES,
        "near-boolean claims must each build an eq and none may be scattered"
    );
}

/// GATE (boolpoint-0923, test d): THE BIT-ORDER TRAP. A boolean claim is
/// scattered at `boolean_index(z)`, which must be the index `eq_ext_resident`
/// puts its `1` at. `(1,0,0,0,0,0)` is index 1 little-endian and 32 big-endian;
/// `(0,1,1,0,0,0)` is 6 vs 24; a reversed or off-by-one index fails the
/// element-wise equality against a DIRECT `eq_ext_resident` call.
#[test]
fn a_boolean_claim_lands_where_eq_puts_its_one() {
    let n_vars = 6usize;
    let (o, l) = (E::zero(), E::from(1u64));
    for (z, want) in [(vec![l, o, o, o, o, o], 1usize), (vec![o, l, l, o, o, o], 6), (vec![o, o, o, o, o, l], 32)] {
        let mut p = GpuPipeline::new();
        let eq = p.eq_ext_resident(&z);
        let eq = p.materialize_ext(&eq);
        let ones: Vec<usize> = (0..eq.len()).filter(|&i| eq[i] == l).collect();
        assert_eq!(ones, vec![want], "eq_ext_resident's 1 for {z:?}");
        assert!(eq.iter().enumerate().all(|(i, &x)| i == want || x.is_zero()), "eq is an indicator");
        assert_eq!(boolean_index(&z), want, "boolean_index must follow eq_ext_resident's bit order");
        let claim = EvalClaim { point: z.clone(), value: E::zero() };
        let (w, moved) = weight_and_h2d(&mut p, n_vars, &[claim], E::from(3u64));
        assert_eq!(moved, (1 << n_vars) * crate::gpu_pipeline::EXT_ELEM_BYTES, "took the scatter");
        assert_eq!(w, eq, "a one-claim boolean weight IS eq(z, ·) for {z:?}");
    }
}

/// GATE (batchmem-0923): NO production caller hands `rlc_ext_resident` a term
/// slice built at run time. `rlc_ext_resident` needs every term live at once,
/// so a runtime-length slice is exactly the `m · 2^n_vars` high-water mark
/// `rlc_eq_resident` removed — and both pre-fix bodies spelled it
/// `rlc_ext_resident(&terms)`. An array literal names its buffers in the
/// source, so its peak is fixed by the text: streamed, it is three
/// (`acc`, `eq`, the output) regardless of claim count.
///
/// `ponytail:` a source scan, not an allocation counter. It binds the shape
/// that caused the wall; it does not see a `Vec` of `eq`s re-introduced some
/// other way. An allocation high-water mark on `GpuPipeline` would, and costs
/// production state — add it when a second memory wall of this family appears.
#[test]
fn no_production_rlc_is_handed_a_runtime_length_term_list() {
    use zkml_reduction::tcb_scan as sc;
    let hits = sc::scan_crate_sources(
        "rlc_ext_resident call sites with a runtime-length term list",
        &[sc::prover_crate()],
        sc::Half::Production,
        sc::Controls {
            must_flag: &[
                "    let w = p.rlc_ext_resident(&terms);",
                "            ws.push(p.rlc_ext_resident(&terms));",
            ],
            must_pass: &[
                "        let next = p.rlc_ext_resident(&[(E::from(1u64), &acc), (power, &eq)]);",
                "    pub fn rlc_ext_resident(&mut self, terms: &[(E, &DeviceResident<E>)]) -> DeviceResident<E> {",
                "    // one `rlc_ext_resident(&terms)` call, the old spelling",
            ],
        },
        &|_p, line| {
            let l = line.trim_start();
            !l.starts_with("//")
                && !l.contains("fn rlc_ext_resident")
                && l.contains("rlc_ext_resident(")
                && !l.contains("rlc_ext_resident(&[")
        },
    );
    assert!(
        hits.is_empty(),
        "an RLC over a runtime-length list of resident buffers holds every term live at \
         once — at the committed logit row's reference batch that is 8 899 GB. Stream it \
         through `rlc_eq_resident` (or a fixed-arity literal) instead:\n{}",
        hits.iter().map(|h| h.to_string()).collect::<Vec<_>>().join("\n")
    );
}

/// MPORT-R gate (a): the honest masked rowscale prover (device) is accepted by
/// MV2a's separately written verifier arm, with nonzero closings; each kill is
/// refused by name. Masks are test draws: the arm checks form, not the mask values.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_masked_core_accepted_by_mv2a_arm() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::fasr_next::field::ChallengeField;
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 3usize), (3, 2), (4, 1)] {
        let (rows, cols) = (1usize << nr, 1usize << nc);
        let x = rand_vec(rows * cols, &mut rng);
        let scale = rand_vec(rows, &mut rng);
        let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
        let point = rand_point(nr + nc, &mut rng);
        let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
        let effs: Vec<Vec<E>> = (0..nr).map(|j| (0..if j + 1 == nr { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();

        let mut p = GpuPipeline::new();
        let x_dev = p.upload_base(&x);
        let mut pt = Transcript::new(b"mport-r");
        let m = zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&[0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333]);
        let (x_claim, proof, _run) = rowscale_masked_core(&mut p, &x_dev, &scale, nr, nc, &n_claim, &mut pt, effs, m).expect("masked core");
        assert!(proof.sumcheck.round_polys.is_empty() && proof.x_final == E::zero() && proof.u_final == E::zero());
        let v_true = eval_base_at_ext(&x, &x_claim.point);
        let r_t = x_claim.point[nc + nr - 1];
        assert_eq!(x_claim.value, zkml_reduction::skel::msc_prove::masked_final::<E>(v_true, m, r_t), "final is A = V + m kappa(r_t)");
        assert!(x_claim.value != v_true, "no clear final of a masked atom");
        assert_eq!(proof.masked.as_ref().unwrap().finals, vec![x_claim.value]);
        // Control: a base-field m masks one coordinate only; the all-coordinates check must FAIL it.
        {
            use zkml_reduction::fasr_next::field::ChallengeField;
        use zkml_reduction::skel::msc_prove::{masked_final, scalar_from_words};
            let masks_all = |m: E| {
                let d = (masked_final::<E>(v_true, m, r_t) - v_true).coords();
                let k = (r_t * (E::from(1u64) - r_t)).coords();
                (0..3).any(|i| (0..3).any(|j| d[i] * k[j] != d[j] * k[i]))
            };
            assert!(masks_all(m), "GF(p^3) m masks all coordinates");
            assert!(!masks_all(scalar_from_words::<E>(&[0x1234_5678_9abc, 0, 0])), "base-field m mutant FAILS the check");
        }

        mp::set_statement(true);
        mp::take_closings();
        let mut vt = Transcript::new(b"mport-r");
        let vx = mp::rowscale(&scale, None, nr, nc, &n_claim, &mut vt, &proof).expect("MV2a arm accepts");
        assert_eq!((vx.point, vx.value), (x_claim.point.clone(), x_claim.value));
        let cl = mp::take_closings();
        assert_eq!(cl.len(), 1, "one closing");
        assert!(!cl[0].kappas.is_empty() && !cl[0].kappas[0].is_zero(), "nonzero closing terms");

        fn rs_link_stub(nr: usize) -> zkml_reduction::committed_rowscale::RowScaleRef<'static> {
            let c: &'static zkml_reduction::hash_pcs::LigeroCommitment = Box::leak(Box::new(zkml_reduction::hash_pcs::LigeroCommitment::open([7u8; 32])));
            let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
            let sink: &'static std::cell::RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
            zkml_reduction::committed_rowscale::RowScaleRef { c, fracs, n_row_vars: nr, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
        }
        let why = |r: Result<EvalClaim<E>, zkml_reduction::skel::v4v::Refused>| r.err().map(|e| e.why).unwrap_or_default();
        let fresh = || Transcript::new(b"mport-r");
        assert_eq!(why(mp::rowscale(&scale, Some(rs_link_stub(nr)), nr, nc, &n_claim, &mut fresh(), &proof)), mp::NAME_RS_LINK);
        let dup = |p: &RowscaleReduceProof| RowscaleReduceProof {
            sumcheck: p.sumcheck.clone(),
            u_final: p.u_final,
            x_final: p.x_final,
            masked: p.masked.clone(),
        };
        let mut k1 = dup(&proof);
        k1.x_final = E::from(1u64);
        assert!(!why(mp::rowscale(&scale, None, nr, nc, &n_claim, &mut fresh(), &k1)).is_empty(), "clear x_final refused");
        let mut k2 = dup(&proof);
        k2.masked.as_mut().unwrap().finals.push(E::from(1u64));
        assert_eq!(why(mp::rowscale(&scale, None, nr, nc, &n_claim, &mut fresh(), &k2)), mp::NAME_FINALS_LEN);
        let bad = EvalClaim { point: n_claim.point.clone(), value: n_claim.value + E::from(1u64) };
        // The arm does not refuse a wrong claim: it binds it only through the
        // closing sigma (masked_arm.rs verify_masked_unit), checked at layer T2.
        mp::take_closings();
        mp::rowscale(&scale, None, nr, nc, &bad, &mut fresh(), &proof).expect("arm defers the claim to T2");
        let cb = mp::take_closings();
        assert_eq!(cb.len(), 1);
        assert!(cb[0].sigma != cl[0].sigma, "wrong claim moves the closing sigma");
        mp::set_statement(false);
    }
}


/// MPORT-R: part F off, the statement-keyed arm is `rowscale_reduce_arm` (no masked field).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_port_arm_off_is_the_clear_arm() {
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&x);
    let mut t = Transcript::new(b"mport-r-off");
    let stmt = [0u8; 16];
    let (c, pr) = crate::resident::reduce::rowscale_port_arm(&mut p, &x_dev, &scale, None, nr, nc, &n_claim, &mut t, &stmt, "mlp_norm", 0).expect("off arm");
    assert!(pr.masked.is_none() && !pr.sumcheck.round_polys.is_empty());
    assert_eq!(c.value, eval_base_at_ext(&x, &c.point));
}

/// MPORT-HB gate (a): honest masked batch prover (device) accepted by MV2a's verifier arm
/// with nonzero closings; each kill refused by name. Masks are test draws (form check only).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn batch_claims_masked_core_accepted_by_mv2a_arm() {
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::fasr_next::field::ChallengeField;
    let mut rng = test_rng();
    for &n in &[3usize, 4, 5] {
        let buf = rand_vec(1 << n, &mut rng);
        let claims: Vec<EvalClaim<E>> = (0..3)
            .map(|_| {
                let point = rand_point(n, &mut rng);
                EvalClaim { value: eval_base_at_ext(&buf, &point), point }
            })
            .collect();
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&buf);
        let mut pt = Transcript::new(b"mport-hb");
        let effs: Vec<Vec<E>> = (0..n).map(|j| (0..if j + 1 == n { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
        use zkml_reduction::skel::msc_prove::{masked_final, scalar_from_words};
        let m: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
        let (out, proof, run) = batch_claims_masked_with(&mut p, &dev, n, &claims, &mut pt, effs.clone(), m).expect("masked round");
        assert!(proof.sumcheck.round_polys.is_empty() && proof.f_final == E::zero());
        // d0 D3/D14: A(r) = V(r) + m kappa(r_t), r_t the raised round n-1 (test [D], not a reference pin).
        let v_r = eval_base_at_ext(&buf, &out.point);
        let r_t = out.point[n - 1];
        assert_eq!(out.value, v_r + m * (r_t * (E::one() - r_t)), "A(r) = V(r) + m kappa(r_t)");
        assert_eq!(out.value, masked_final::<E>(v_r, m, r_t));
        assert_eq!(run.f_final, masked_final::<E>(v_r, m, r_t), "the device final is V(r) + m kappa(r_t)");
        assert!(out.value != v_r, "mask moves the final");
        // Mutant: a base-field m leaves A - V in the base field (2 coordinates of V in the clear): must FAIL.
        let mb = E::from(0x1234_5678_9abcu64);
        // kappa(r_t) is public: (A - V) / kappa = m, in the base field iff m is a base element.
        let kinv = (r_t * (E::one() - r_t)).inverse().expect("kappa(r_t) != 0");
        let dif = ChallengeField::coords(&((masked_final::<E>(v_r, mb, r_t) - v_r) * kinv));
        assert!(dif[1..].iter().all(|c| c.is_zero()), "control: base-field m shows the leak");
        let dif_m = ChallengeField::coords(&((out.value - v_r) * kinv));
        assert!(!dif_m[1..].iter().all(|c| c.is_zero()), "3-word m masks the extension coordinates");
        // Mutant: absorbing the clear final changes the chain, the arm must not give the same output.
        let mut clear_proof = BatchClaimsProof { sumcheck: proof.sumcheck.clone(), f_final: E::zero(), masked: proof.masked.clone() };
        clear_proof.masked.as_mut().unwrap().finals = vec![v_r];

        mp::set_statement(true);
        mp::take_closings();
        let vout = mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &proof).expect("MV2a arm accepts");
        assert_eq!((vout.point, vout.value), (out.point.clone(), out.value));
        let cl = mp::take_closings();
        assert_eq!(cl.len(), 1, "one closing");
        // The clear-final proof gives a different closing or is refused: never the honest output.
        mp::take_closings();
        let rc = mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &clear_proof);
        let same = rc.as_ref().map(|c| c.value == out.value).unwrap_or(false);
        assert!(!same, "clear-final mutant must not reproduce A(r)");
        mp::take_closings();
        mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &proof).expect("honest again");
        let cl2 = mp::take_closings();
        assert_eq!(cl2.len(), 1);
        assert!(!cl[0].kappas.is_empty() && !cl[0].kappas[0].is_zero(), "nonzero closing terms");

        let why = |r: Result<EvalClaim<E>, zkml_reduction::skel::v4v::Refused>| r.err().map(|e| e.why).unwrap_or_default();
        let dup = |q: &BatchClaimsProof| BatchClaimsProof { sumcheck: q.sumcheck.clone(), f_final: q.f_final, masked: q.masked.clone() };
        let mut k1 = dup(&proof);
        k1.f_final = E::from(1u64);
        assert!(!why(mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &k1)).is_empty(), "clear final refused");
        let mut k2 = dup(&proof);
        k2.masked = None;
        assert!(!why(mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &k2)).is_empty(), "mu_t missing refused");
        let mut k3 = dup(&proof);
        k3.masked.as_mut().unwrap().rounds[0].pop();
        assert!(!why(mp::batch(n, &claims, &mut Transcript::new(b"mport-hb"), &k3)).is_empty(), "short round refused");
        mp::set_statement(false);
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn hadamard_masked_degs_two_raises_and_one_raise_refused() {
    for n in [2usize, 3, 6] {
        let d = hadamard_masked_degs(n).unwrap();
        assert_eq!(d.len(), n);
        assert_eq!(d.iter().filter(|&&x| x == 4).count(), 2, "2 raised rounds");
        assert!(d[n - 1] == 4 && d[n - 2] == 4 && d[..n - 2].iter().all(|&x| x == 3));
        // Control: the 1-raise form (in-tree verifier before MV2a's fix) differs and is not accepted.
        assert_ne!(d, degs_with_raise(n, 3, &[n - 1]));
    }
    assert!(hadamard_masked_degs(1).is_err() && hadamard_masked_degs(0).is_err());
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn batch_claims_masked_core_site_is_checked_by_name() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let mut rng = test_rng();
    let n = 3usize;
    let buf = rand_vec(1 << n, &mut rng);
    let point = rand_point(n, &mut rng);
    let claims = vec![EvalClaim { value: eval_base_at_ext(&buf, &point), point }];
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&buf);
    // Unsited "batch" and a site of another unit: refused by name at the place.
    for (layer, bad) in [(900u32, "batch"), (901, "k_batch")] {
        let r = batch_claims_masked_core(&mut p, &dev, n, &claims, &mut Transcript::new(b"site"), layer, bad);
        let e = r.err().expect("a wrong site is refused");
        assert!(e.contains("port schedule order") && e.contains(&format!("called {bad}")), "{e}");
    }
    // Honest site: after swiglu the next unit is normed_batch; the place passes, any later refusal is not the place.
    crate::skel::msc_route::port_place("swiglu", 902, n).expect("swiglu is unit 0");
    let r = batch_claims_masked_core(&mut p, &dev, n, &claims, &mut Transcript::new(b"site"), 902, "normed_batch");
    let e = r.err().unwrap_or_default();
    assert!(!e.contains("port schedule order"), "honest site passed the place: {e}");
    assert!(crate::skel::msc_route::port_place("x2_batch", 903, n).is_err(), "x2_batch is not the first unit");
}

/// MPORT-HB C1a: honest masked hadamard (device 3-operand round) equals the CPU values and is
/// accepted by MV2a's arm with nonzero closings; a tampered mask is refused by name.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn hadamard_masked_core_accepted_by_mv2a_arm() {
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::skel::msc_prove::{masked_final, scalar_from_words};
    let mut rng = test_rng();
    for &n in &[3usize, 4, 5] {
        let av = rand_vec(1 << n, &mut rng);
        let bv = rand_vec(1 << n, &mut rng);
        let h: Vec<B> = av.iter().zip(&bv).map(|(x, y)| *x * *y).collect();
        let point = rand_point(n, &mut rng);
        let h_claim = EvalClaim { value: eval_base_at_ext(&h, &point), point };
        let mut p = GpuPipeline::new();
        let (ad, bd) = (p.upload_base(&av), p.upload_base(&bv));
        let degs = hadamard_masked_degs(n).unwrap();
        let effs: Vec<Vec<E>> = degs.iter().map(|d| (0..d + 1).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
        let m0: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
        let m1: E = scalar_from_words::<E>(&[0x2222_3333_4444_5555, 0x6666_7777_8888_9999, 0x0abc_def0_1234_5678]);
        let mut pt = Transcript::new(b"mport-hb-had");
        let (ca, cb, proof, _run) = hadamard_reduce_masked_with(&mut p, &ad, &bd, n, &h_claim, &mut pt, effs, m0, m1).expect("masked round");
        assert!(proof.sumcheck.round_polys.is_empty() && proof.a_final == E::zero() && proof.b_final == E::zero());
        let (va, vb) = (eval_base_at_ext(&av, &ca.point), eval_base_at_ext(&bv, &cb.point));
        assert_eq!(ca.value, masked_final::<E>(va, m0, ca.point[n - 1]));
        assert_eq!(cb.value, masked_final::<E>(vb, m1, cb.point[n - 2]));
        assert!(ca.value != va && cb.value != vb, "masks move the finals");

        mp::set_statement(true);
        mp::take_closings();
        let (ra, rb) = mp::hadamard(n, &h_claim, &mut Transcript::new(b"mport-hb-had"), &proof).expect("MV2a arm accepts");
        assert_eq!((ra.value, rb.value), (ca.value, cb.value));
        assert_eq!(ra.point, ca.point);
        let cl = mp::take_closings();
        assert!(!cl.is_empty() && !cl[0].kappas.is_empty(), "nonzero closings");

        // Mutant: a tampered mask word in round 0 must be refused by name.
        let mut bad = HadamardReduceProof {
            sumcheck: proof.sumcheck.clone(),
            a_final: proof.a_final,
            b_final: proof.b_final,
            masked: proof.masked.clone(),
        };
        bad.masked.as_mut().unwrap().rounds[0][1] += E::one();
        // The arm checks form only (masked_arm.rs verify_masked_unit); the round values bind through the
        // transcript point and the closing sigma (D20), so the control compares the closing, not the claim.
        mp::take_closings();
        match mp::hadamard(n, &h_claim, &mut Transcript::new(b"mport-hb-had"), &bad) {
            Err(e) => assert!(!e.why.is_empty(), "refused by name"),
            Ok(_) => {
                let cb2 = mp::take_closings();
                assert_eq!(cb2.len(), 1, "tampered unit still yields a closing");
                assert!(cb2[0].point != cl[0].point, "tampered mask moves the transcript point");
                assert!(cb2[0].sigma != cl[0].sigma, "tampered mask moves the closing sigma");
            }
        }
        mp::take_closings();
        mp::set_statement(false);
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
static HAD_CTR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// MPORT-HB: "hadamard" is not a PORT_ATOMS site; the core refuses it with the exact schedule text.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn hadamard_masked_core_wrong_site_refused() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let _g = HAD_CTR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = test_rng();
    let n = 3usize;
    let av = rand_vec(1 << n, &mut rng);
    let point = rand_point(n, &mut rng);
    let h_claim = EvalClaim { value: eval_base_at_ext(&av, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&av), p.upload_base(&av));
    let mut t = Transcript::new(b"mport-hb-site");
    let r = hadamard_reduce_masked_core(&mut p, &ad, &bd, n, &h_claim, &mut t, "hadamard", 9001);
    let e = r.err().expect("wrong site must be refused");
    assert_eq!(e, "port schedule order: layer 9001 unit 0 is Some((\"swiglu\", 2, false)), called hadamard");
}

/// MPORT-HB: the swiglu dispatcher reaches the masked core under Part F (counter up) and never
/// with Part F off (counter flat, clear result). The 0xF4 byte is a once-set global, so the
/// switch is passed to `hadamard_dispatch`; under Part F the core runs (counter +1) and the
/// proof is masked.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn hadamard_dispatch_part_f_reaches_masked_core_and_off_does_not() {
    use std::sync::atomic::Ordering::Relaxed;
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let _g = HAD_CTR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = test_rng();
    let n = 3usize;
    let av = rand_vec(1 << n, &mut rng);
    let bv = rand_vec(1 << n, &mut rng);
    let h: Vec<B> = av.iter().zip(&bv).map(|(x, y)| *x * *y).collect();
    let point = rand_point(n, &mut rng);
    let h_claim = EvalClaim { value: eval_base_at_ext(&h, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&av), p.upload_base(&bv));
    let c0 = HADAMARD_MASKED_CALLS.load(Relaxed);
    let mut t = Transcript::new(b"mport-hb-disp");
    let (ca, cb, pr) = hadamard_dispatch(&mut p, &ad, &bd, n, &h_claim, &mut t, "swiglu", false);
    assert_eq!(HADAMARD_MASKED_CALLS.load(Relaxed), c0, "Part F off: masked core never called");
    assert!(pr.masked.is_none() && !pr.sumcheck.round_polys.is_empty());
    assert_eq!(ca.value, eval_base_at_ext(&av, &ca.point));
    assert_eq!(cb.value, eval_base_at_ext(&bv, &cb.point));
    // Part F through the dispatcher: the driver layer is set, the seed is drawn on demand (GPU
    // box), so the masked core runs to the end and returns a masked proof, never a clear one.
    crate::skel::msc_route::set_cur_layer(Some(9002));
    let mut t2 = Transcript::new(b"mport-hb-disp");
    let (_, _, pr2) = hadamard_dispatch(&mut p, &ad, &bd, n, &h_claim, &mut t2, "swiglu", true);
    assert_eq!(HADAMARD_MASKED_CALLS.load(Relaxed), c0 + 1, "Part F: masked core called");
    let m = pr2.masked.as_ref().expect("Part F: a masked proof, never clear");
    assert!(pr2.sumcheck.round_polys.is_empty() && m.finals.len() == 2);
    // The layer is left half done on purpose: ending it is refused by name, and clears it.
    assert!(crate::skel::msc_route::port_layer_end(9002).is_err());
    crate::skel::msc_route::set_cur_layer(None);
}

/// MPORT-HB: the first port unit of a layer (normed_batch via batch_claims_at) takes its layer
/// from the driver, not from the open map. Control: the old form (open map) is refused by name.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn batch_claims_as_first_port_unit_takes_the_driver_layer() {
    use crate::skel::msc_route::{cur_layer, open_port_layer, port_layer_end, set_cur_layer};
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let _g = HAD_CTR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _ = port_layer_end(9100);
    set_cur_layer(None);
    let e = port_layer().unwrap_err();
    assert!(e.contains("no current layer"), "no driver layer is refused by name: {e}");
    set_cur_layer(Some(9100));
    // Control: the old form reads the open map, which is empty before the first unit.
    let old = open_port_layer().unwrap_err();
    assert!(old.contains("no open port unit"), "old form must refuse here: {old}");
    assert_eq!(port_layer().unwrap(), 9100, "new form: the driver layer, no open unit needed");
    let mut rng = test_rng();
    let n = 3usize;
    let buf = rand_vec(1 << n, &mut rng);
    let point = rand_point(n, &mut rng);
    let claims = vec![EvalClaim { value: eval_base_at_ext(&buf, &point), point }];
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&buf);
    // The first unit of layer 9100 (swiglu hadamard, layer from the driver) passes the place,
    // then normed_batch follows (no seed in a unit test: a later named Err, never the place).
    let lay = port_layer().unwrap();
    let hd = hadamard_reduce_masked_core(&mut p, &dev, &dev, n, &claims[0], &mut Transcript::new(b"h"), "swiglu", lay);
    let e = hd.err().unwrap_or_default();
    assert!(!e.contains("port schedule order") && !e.contains("no open port unit"), "{e}");
    let r = batch_claims_masked_core(&mut p, &dev, n, &claims, &mut Transcript::new(b"first"), port_layer().unwrap(), "normed_batch");
    let e = r.err().unwrap_or_default();
    assert!(!e.contains("port schedule order") && !e.contains("no open port unit"), "{e}");
    assert_eq!(cur_layer().unwrap(), 9100, "open layer equals the driver layer");
    set_cur_layer(Some(9101));
    assert!(cur_layer().unwrap_err().contains("has the open port units"), "a layer mismatch is refused");
    set_cur_layer(None);
    let _ = port_layer_end(9100);
}

/// PORTA: masked rowscale core accepted by the verifier arm; clear-final and short-round
/// mutants refused; phi recorded by the arm equals the verifier's phi at the final point.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_masked_core_accepted_by_arm_and_phi_matches() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::skel::msc_prove::scalar_from_words;
    let mut rng = test_rng();
    for &(nr, nc) in &[(2usize, 2usize), (3, 2), (4, 1)] {
        let (rows, cols) = (1usize << nr, 1usize << nc);
        let x = rand_vec(rows * cols, &mut rng);
        let scale = rand_vec(rows, &mut rng);
        let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
        let point = rand_point(nr + nc, &mut rng);
        let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&x);
        let effs: Vec<Vec<E>> = (0..nr).map(|j| (0..if j + 1 == nr { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
        let m: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
        let (out, proof, run) = rowscale_masked_core(&mut p, &dev, &scale, nr, nc, &n_claim, &mut Transcript::new(b"porta-rs"), effs, m).expect("masked rowscale");
        assert!(proof.masked.is_some() && proof.sumcheck.round_polys.is_empty());
        // The final is A(r) = V(r) + m kappa(r_t), not the clear V(r) (kills the unmasked-final mutant).
        let v_true = eval_base_at_ext(&x, &out.point);
        let r_t = out.point[nc + nr - 1];
        assert_eq!(out.value, zkml_reduction::skel::msc_prove::masked_final::<E>(v_true, m, r_t), "final is A(r)");
        assert!(out.value != v_true, "mask moves the final");
        mp::set_statement(true);
        mp::take_closings();
        fn link_stub(nr: usize) -> zkml_reduction::committed_rowscale::RowScaleRef<'static> {
            let c: &'static zkml_reduction::hash_pcs::LigeroCommitment = Box::leak(Box::new(zkml_reduction::hash_pcs::LigeroCommitment::open([7u8; 32])));
            let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
            let sink: &'static std::cell::RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
            zkml_reduction::committed_rowscale::RowScaleRef { c, fracs, n_row_vars: nr, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
        }
        let v = mp::rowscale(&scale, None, nr, nc, &n_claim, &mut Transcript::new(b"porta-rs"), &proof).expect("arm accepts");
        assert_eq!((v.point.clone(), v.value), (out.point.clone(), out.value));
        assert_eq!(mp::take_closings().len(), 1, "one closing");
        // phi of the arm = u~(point) * final, with the public u.
        let (_, r_r) = n_claim.point.split_at(nc);
        let u: Vec<E> = eq_weights_ext(r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
        let phi = zkml_reduction::sumcheck_ext::eval_ext_mle(&u, &run.point) * out.value;
        assert!(phi != E::zero(), "nonzero phi");
        // Mutants: clear final, linked scale, short round: each refused.
        let dup = |q: &RowscaleReduceProof| RowscaleReduceProof { sumcheck: q.sumcheck.clone(), u_final: q.u_final, x_final: q.x_final, masked: q.masked.clone() };
        let mut k1 = dup(&proof);
        k1.x_final = E::from(1u64);
        assert!(mp::rowscale(&scale, None, nr, nc, &n_claim, &mut Transcript::new(b"porta-rs"), &k1).is_err(), "clear final refused");
        let lr = mp::rowscale(&scale, Some(link_stub(nr)), nr, nc, &n_claim, &mut Transcript::new(b"porta-rs"), &proof);
        assert!(lr.err().expect("link refused").why.contains(mp::NAME_RS_LINK), "link refused by NAME_RS_LINK");
        let mut k3 = dup(&proof);
        k3.masked.as_mut().unwrap().rounds[0].pop();
        assert!(mp::rowscale(&scale, None, nr, nc, &n_claim, &mut Transcript::new(b"porta-rs"), &k3).is_err(), "short round refused");
        mp::take_closings();
        mp::set_statement(false);
    }
}

/// PORTA control: Part F off, the site dispatcher is the clear arm (no masked field, no port call).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_site_part_f_off_runs_the_clear_arm() {
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&x);
    assert!(!crate::resident::reduce::part_f_now(), "control needs Part F off in this process");
    let before = crate::resident::reduce::ROWSCALE_PORT_CALLS.load(std::sync::atomic::Ordering::Relaxed);
    let (c, pr) = crate::resident::reduce::rowscale_reduce_site(&mut p, &dev, &scale, None, nr, nc, &n_claim, &mut Transcript::new(b"porta-off"), "mlp_norm");
    assert!(pr.masked.is_none() && !pr.sumcheck.round_polys.is_empty());
    assert_eq!(c.value, eval_base_at_ext(&x, &c.point));
    assert_eq!(crate::resident::reduce::ROWSCALE_PORT_CALLS.load(std::sync::atomic::Ordering::Relaxed), before, "no masked call");
}

/// PORTA: the phi side table is taken once and refused by name when absent.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn port_phi_side_table_take_once_and_refusal() {
    use crate::skel::msc_route::*;
    let place = PortPlace { inst: 7, first_round: 0, first_q: 0 };
    let it = PortInst { effs: Default::default(), layer: 9001, k: 2, place, atoms: 1, degs: vec![2; 2] };
    let c = PortClosing { layer: 9001, place, k: 2, eps: E::one(), point: Vec::new(), finals: vec![E::one()], v: E::one(), degs: vec![2; 2] };
    assert!(port_phi_take(&c).unwrap_err().contains("no phi recorded"));
    port_phi_set(&it, E::from(5u64));
    assert_eq!(port_phi_take(&c).unwrap(), E::from(5u64));
    assert!(port_phi_take(&c).is_err(), "taken once");
    port_phi_set(&it, E::from(6u64));
    port_phi_clear(9001);
    assert!(port_phi_take(&c).is_err(), "cleared");
}

/// PORTA: host seconds of the eq-weights + MLE eval of one norm unit.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_phi_host_seconds_per_norm_unit() {
    use crate::sumcheck_ext::eval_ext_mle;
    let mut rng = test_rng();
    for n in [12usize, 16] {
        let r = rand_point(n, &mut rng);
        let pt = rand_point(n, &mut rng);
        let scale = rand_vec(1usize << n, &mut rng);
        let t = std::time::Instant::now();
        let u: Vec<E> = eq_weights_ext(&r).iter().zip(scale.iter()).map(|(&e, &s)| e * lift(s)).collect();
        let phi = eval_ext_mle(&u, &pt);
        let s = t.elapsed().as_secs_f64();
        assert_eq!(u.len(), 1usize << n);
        assert!(phi != E::default() || n == 0);
        eprintln!("PORTA_HOST_S n_row_vars={n} units_per_layer=2 s_per_unit={s:.6} s_per_layer={:.6}", 2.0 * s);
    }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
static MM_CTR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// PORTMM: the degree table of a masked matmul unit: d = 2, rounds n-2 and n-1 raised to 3.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn matmul_masked_degs_two_raises() {
    for n in [2usize, 3, 6] {
        let d = matmul_masked_degs(n).unwrap();
        assert_eq!(d.len(), n);
        assert_eq!(d.iter().filter(|&&x| x == 3).count(), 2, "2 raised rounds");
        assert!(d[n - 1] == 3 && d[n - 2] == 3 && d[..n - 2].iter().all(|&x| x == 2));
        assert_ne!(d, degs_with_raise(n, 2, &[n - 1]), "1-raise form differs");
    }
    assert!(matmul_masked_degs(1).is_err() && matmul_masked_degs(0).is_err());
}

/// Verify a masked matmul unit with the shared masked arm (test side: no matmul arm in the
/// verifier yet): returns the arm output and the checked-round count.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn mm_verify_unit(
    n: usize,
    claim: E,
    seed: &'static [u8],
    m: &zkml_reduction::resident::reduce::masked_port::MaskedPort,
) -> Result<zkml_reduction::resident::reduce::masked_arm::MaskedOut, zkml_reduction::skel::v4v::Refused> {
    use zkml_reduction::resident::reduce::masked_arm::MaskedUnit;
    let degs = matmul_masked_degs(n).unwrap();
    let ts = vec![n - 1, n - 2];
    let unit = MaskedUnit { mu_t: Some(m.mu_t), rounds: &m.rounds, finals: &m.finals };
    let mut t = Transcript::new(seed);
    let mut view = zkml_reduction::fasr_next::tview::TView::new(&mut t);
    zkml_reduction::skel::v4v::masked_arm::verify_unit(&mut view, true, claim, &degs, &ts, &unit, |_pt, f| f[0] * f[1])
}

/// PORTMM gate (a): honest masked matmul prover (device) accepted by the masked arm with 2
/// finals and nonzero closings; claims match the true A and B MLEs through the masks; mutants fail.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn matmul_masked_core_accepted_by_unit_arm() {
    use zkml_reduction::skel::msc_prove::{masked_final, scalar_from_words};
    let mut rng = test_rng();
    let mut checked = 0usize;
    for &(nar, nk, nbc) in &[(2usize, 3usize, 2usize), (1, 4, 3), (3, 2, 1)] {
        let (ar, k, bc) = (1usize << nar, 1usize << nk, 1usize << nbc);
        let a = rand_vec(ar * k, &mut rng);
        let b = rand_vec(k * bc, &mut rng);
        let mut c = vec![B::zero(); ar * bc];
        for i in 0..ar {
            for j in 0..bc {
                c[i * bc + j] = (0..k).fold(B::zero(), |s, x| s + a[i * k + x] * b[x * bc + j]);
            }
        }
        let point = rand_point(nbc + nar, &mut rng);
        let c_claim = EvalClaim { value: eval_base_at_ext(&c, &point), point };
        let mut p = GpuPipeline::new();
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let degs = matmul_masked_degs(nk).unwrap();
        let effs: Vec<Vec<E>> = degs.iter().map(|d| (0..d + 1).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
        let m0: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
        let m1: E = scalar_from_words::<E>(&[0x2222_3333_4444_5555, 0x6666_7777_8888_9999, 0x0abc_def0_1234_5678]);
        let mut pt = Transcript::new(b"portmm-mm");
        let (mm, run) = matmul_reduce_masked_with(&mut p, &ad, &bd, nar, nk, nbc, &c_claim, &mut pt, effs, m0, m1).expect("masked round");
        assert_eq!(mm.masked.finals.len(), 2);
        let (va, vb) = (eval_base_at_ext(&a, &mm.a_claim.point), eval_base_at_ext(&b, &mm.b_claim.point));
        assert_eq!(mm.a_claim.value, masked_final::<E>(va, m0, run.point[nk - 1]));
        assert_eq!(mm.b_claim.value, masked_final::<E>(vb, m1, run.point[nk - 2]));
        assert!(mm.a_claim.value != va && mm.b_claim.value != vb, "masks move both finals");
        assert_eq!(run.f_final, masked_final::<E>(va, m0, run.point[nk - 1]), "device f final is A(r) + m0 kappa");
        assert_eq!(run.b_final, Some(masked_final::<E>(vb, m1, run.point[nk - 2])), "device g final is B(r) + m1 kappa");
        assert_eq!(mm.a_claim.point.len(), nk + nar);
        assert_eq!(mm.b_claim.point.len(), nbc + nk);

        let out = mm_verify_unit(nk, c_claim.value, b"portmm-mm", &mm.masked).expect("arm accepts");
        assert_eq!(out.point, run.point, "arm replays the prover point");
        assert!(!out.kappas.is_empty() && !out.kappas[0].is_zero(), "nonzero closing terms");
        checked += 1;
        // Mutant 1: wrong claim must not give the honest closing.
        let bad = mm_verify_unit(nk, c_claim.value + E::one(), b"portmm-mm", &mm.masked);
        assert!(bad.is_err() || bad.as_ref().map(|o| o.sigma != out.sigma).unwrap_or(false), "wrong claim must fail");
        // Mutant 2: tampered round word.
        let mut t2 = mm.masked.clone();
        t2.rounds[0][1] += E::one();
        let r2 = mm_verify_unit(nk, c_claim.value, b"portmm-mm", &t2);
        assert!(r2.is_err() || r2.as_ref().map(|o| o.point != out.point || o.sigma != out.sigma).unwrap_or(false), "tampered round must fail");
        // Mutant 3: clear final A(r) in place of the masked one.
        let mut t3 = mm.masked.clone();
        t3.finals[0] = va;
        let r3 = mm_verify_unit(nk, c_claim.value, b"portmm-mm", &t3);
        assert!(r3.is_err() || r3.as_ref().map(|o| o.sigma != out.sigma).unwrap_or(false), "clear final must fail");
    }
    assert_eq!(checked, 3, "3 shapes checked");
}

/// PORTMM gate (b)/(d): the dispatcher with Part F off is the clear arm (counter flat, masked
/// body None, proof verifies under the clear verifier); Part F reaches the core (counter up) and
/// a unit-test process without seed or schedule slot is refused by name; wrong site refused.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn matmul_dispatch_part_f_reaches_masked_core_and_off_does_not() {
    use std::sync::atomic::Ordering::Relaxed;
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let _g = MM_CTR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = test_rng();
    let (nar, nk, nbc) = (2usize, 3usize, 2usize);
    let (ar, k, bc) = (1usize << nar, 1usize << nk, 1usize << nbc);
    let a = rand_vec(ar * k, &mut rng);
    let b = rand_vec(k * bc, &mut rng);
    let mut c = vec![B::zero(); ar * bc];
    for i in 0..ar {
        for j in 0..bc {
            c[i * bc + j] = (0..k).fold(B::zero(), |s, x| s + a[i * k + x] * b[x * bc + j]);
        }
    }
    let point = rand_point(nbc + nar, &mut rng);
    let c_claim = EvalClaim { value: eval_base_at_ext(&c, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
    let c0 = MATMUL_MASKED_CALLS.load(Relaxed);
    let mut t = Transcript::new(b"portmm-disp");
    let (ac, bcl, pr, m) = matmul_dispatch_port(&mut p, &ad, &bd, nar, nk, nbc, &c_claim, &mut t, "av_mm", false);
    assert_eq!(MATMUL_MASKED_CALLS.load(Relaxed), c0, "Part F off: masked core never called");
    assert!(m.is_none() && pr.mu_t.is_none() && !pr.sumcheck.round_polys.is_empty());
    assert_eq!(ac.value, eval_base_at_ext(&a, &ac.point));
    assert_eq!(bcl.value, eval_base_at_ext(&b, &bcl.point));
    let mut vt = Transcript::new(b"portmm-disp");
    assert!(verify_matmul_reduce(nar, nk, nbc, &c_claim, &mut vt, &pr).is_some(), "clear control verifies");
    // Part F: core reached; the wrong site is refused by the schedule text.
    let mut t2 = Transcript::new(b"portmm-disp");
    let r = matmul_reduce_masked_core(&mut p, &ad, &bd, nar, nk, nbc, &c_claim, &mut t2, "hadamard", 9101);
    assert_eq!(MATMUL_MASKED_CALLS.load(Relaxed), c0 + 1, "Part F: masked core called");
    let e = r.err().expect("wrong site refused");
    assert!(e.starts_with("port schedule order: layer 9101 unit 0 is"), "{e}");
    // A shape below 2 rounds is refused by name before any schedule call.
    let r1 = matmul_reduce_masked_core(&mut p, &ad, &bd, 3, 0, 2, &EvalClaim { point: vec![E::one(); 5], value: E::zero() }, &mut Transcript::new(b"x"), "av_mm", 9102);
    assert!(r1.is_err());
}

/// PORTMM gate (e), composed at lane level: a masked matmul unit proved by the device core (the
/// shell as `matmul_dispatch_port` builds it, body in `proof.masked`) verifies under MPORTV's arm
/// `masked_port::mm::mm` with the prover's claims; control: a clear final in the shell is refused
/// by name (NAME_CLEAR_FINAL), and so is a masked-on statement with no masked block.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn matmul_masked_unit_at_site_verifies_under_mportv_arm() {
    use zkml_reduction::resident::reduce::masked_arm::NAME_CLEAR_FINAL;
    use zkml_reduction::resident::reduce::masked_port::{mm as mm_arm, set_statement, take_closings};
    use zkml_reduction::skel::msc_prove::scalar_from_words;
    let mut rng = test_rng();
    let mut checked = 0usize;
    set_statement(true);
    for &(nar, nk, nbc) in &[(2usize, 3usize, 2usize), (1, 4, 3)] {
        let (ar, k, bc) = (1usize << nar, 1usize << nk, 1usize << nbc);
        let a = rand_vec(ar * k, &mut rng);
        let b = rand_vec(k * bc, &mut rng);
        let mut c = vec![B::zero(); ar * bc];
        for i in 0..ar {
            for j in 0..bc {
                c[i * bc + j] = (0..k).fold(B::zero(), |s, x| s + a[i * k + x] * b[x * bc + j]);
            }
        }
        let point = rand_point(nbc + nar, &mut rng);
        let c_claim = EvalClaim { value: eval_base_at_ext(&c, &point), point };
        let mut p = GpuPipeline::new();
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let degs = matmul_masked_degs(nk).unwrap();
        let effs: Vec<Vec<E>> = degs.iter().map(|d| (0..d + 1).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
        let m0: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
        let m1: E = scalar_from_words::<E>(&[0x2222_3333_4444_5555, 0x6666_7777_8888_9999, 0x0abc_def0_1234_5678]);
        let mut pt = Transcript::new(b"portmm-site");
        let (mm, _run) = matmul_reduce_masked_with(&mut p, &ad, &bd, nar, nk, nbc, &c_claim, &mut pt, effs, m0, m1).expect("masked round");
        let mut proof = MatmulReduceProof {
            sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
            a_final: E::zero(),
            b_final: E::zero(),
            mu_t: None,
            masked: Some(mm.masked.clone()),
        };
        let mut vt = Transcript::new(b"portmm-site");
        let (va, vb) = mm_arm::mm(nar, nk, nbc, &c_claim, &mut vt, &proof).expect("MPORTV arm accepts the site proof");
        assert_eq!(va.point, mm.a_claim.point);
        assert_eq!(va.value, mm.a_claim.value);
        assert_eq!(vb.point, mm.b_claim.point);
        assert_eq!(vb.value, mm.b_claim.value);
        // Control 1: a clear final in the shell is refused by name.
        proof.a_final = E::one();
        let r = mm_arm::mm(nar, nk, nbc, &c_claim, &mut Transcript::new(b"portmm-site"), &proof);
        assert_eq!(r.err().expect("clear final refused").why, NAME_CLEAR_FINAL);
        // Control 2 (wrong claim): the arm defers the claim check to the closing; sigma moves
        // and the closing against the honest mask block (honest sigma) refuses it.
        proof.a_final = E::zero();
        take_closings();
        let mut vt2 = Transcript::new(b"portmm-site");
        mm_arm::mm(nar, nk, nbc, &c_claim, &mut vt2, &proof).expect("honest again");
        let honest = take_closings();
        assert_eq!(honest.len(), 1, "1 closing per unit");
        let sigma_h = honest[0].sigma;
        let bad = EvalClaim { value: c_claim.value + E::one(), point: c_claim.point.clone() };
        mm_arm::mm(nar, nk, nbc, &bad, &mut Transcript::new(b"portmm-site"), &proof).expect("arm defers the check");
        let wrong = take_closings();
        assert_eq!(wrong.len(), 1);
        assert!(wrong[0].sigma != sigma_h, "wrong claim moves sigma");
        let closes = |c: &zkml_reduction::resident::reduce::masked_port::Closing| c.sigma == sigma_h;
        assert!(closes(&honest[0]) && !closes(&wrong[0]), "closing accepts honest, refuses wrong claim");
        checked += 1;
    }
    set_statement(false);
    assert_eq!(checked, 2, "2 shapes checked");
}

/// MSC-SJE-MASK-WORDS-HOST: the masked batch round with device mask words (`MaskEffs::Dev`)
/// equals the same round with the host form of the same words: point, value, round messages,
/// finals and the transcript after it (so the proof bytes). Control: other words differ.
#[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "c2p_test_seed"))]
#[test]
fn msc_dev_effs_batch_round_equals_the_host_form() {
    use crate::c2p_gpu::GpuSeed;
    use crate::gpu_ntt::MaskEffs;
    use crate::skel::msc_route::{port_effs, port_mask_words};
    use zkml_reduction::skel::msc_prove::scalar_from_words;
    let mut rng = test_rng();
    let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
    let mut kk = key;
    let seed = GpuSeed::from_bytes_for_test(&mut kk).expect("seed");
    let m: E = scalar_from_words::<E>(&[0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444]);
    let mut compared = 0usize;
    for &n in &[3usize, 4, 5] {
        let buf = rand_vec(1 << n, &mut rng);
        let claims: Vec<EvalClaim<E>> = (0..3)
            .map(|_| {
                let point = rand_point(n, &mut rng);
                EvalClaim { value: eval_base_at_ext(&buf, &point), point }
            })
            .collect();
        let mut degs = vec![2usize; n];
        degs[n - 1] = 3;
        let nw = port_mask_words(&degs).unwrap();
        let run = |effs: MaskEffs| {
            let mut p = GpuPipeline::new();
            let dev = p.upload_base(&buf);
            let mut pt = Transcript::new(b"msc-dev-effs");
            let (out, proof, r) = batch_claims_masked_with(&mut p, &dev, n, &claims, &mut pt, effs, m).expect("masked round");
            let after = challenge_goldilocks2(&mut pt);
            (out.point, out.value, r.rounds, proof.masked.as_ref().expect("masked").finals.clone(), after)
        };
        let words = seed.msc_masks_in(7, 3, 0, nw).expect("words");
        let host = run(MaskEffs::Host(port_effs(&words, &degs).unwrap()));
        let dev = run(MaskEffs::Dev { buf: seed.msc_masks_dev(7, 3, 0, nw).expect("dev"), degs: degs.clone() });
        assert!(host == dev, "n {n}: device mask words give another round than the host form");
        let other = run(MaskEffs::Dev { buf: seed.msc_masks_dev(7, 4, 0, nw).expect("dev"), degs: degs.clone() });
        assert!(host != other, "n {n}: control: other mask words must change the round");
        compared += 1;
    }
    assert_eq!(compared, 3);
}
