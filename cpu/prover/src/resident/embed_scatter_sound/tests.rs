#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::{MultilinearPcsExt, MultilinearPcsProve};
use super::*;
use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::new(B::rand(rng), B::rand(rng))).collect()
}

/// INDEPENDENT reference for `grad_E = onehotᵀ·grad_x0`: the SCATTER form
/// (accumulate each position's row of `grad_x0` into the row of the token it
/// selected). Deliberately NOT a matmul — the prover's witness path is a
/// GEMM, and a reference that shares the code under test proves nothing.
fn scatter_ref(grad_x0: &[B], ids: &[usize], dm: usize, vocab: usize) -> Vec<B> {
    let mut out = vec![B::zero(); vocab * dm];
    for (i, &tok) in ids.iter().enumerate() {
        for c in 0..dm {
            out[tok * dm + c] += grad_x0[i * dm + c];
        }
    }
    out
}

/// One test scenario: a token-id assignment plus everything derived from it.
struct Fixture {
    ids: Vec<usize>,
    grad_x0: Vec<B>,
    emb: Vec<B>,
    grad_ref: Vec<B>,
    eprime: Vec<B>,
    rho: Vec<E>,
    eprime_claim: EvalClaim<E>,
    true_e_at: E,
}

fn fixture(ids: Vec<usize>, ns: usize, nm: usize, nv: usize, lr: B, rng: &mut impl ark_std::rand::Rng) -> Fixture {
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    assert_eq!(ids.len(), s);
    let grad_x0 = rand_vec(s * dm, rng);
    let emb = rand_vec(vocab * dm, rng); // the fp32 master E
    let grad_ref = scatter_ref(&grad_x0, &ids, dm, vocab);
    let eprime: Vec<B> = emb.iter().zip(&grad_ref).map(|(&e, &g)| e - lr * g).collect();
    let rho = rand_point(nm + nv, rng); // [dm cols ‖ vocab rows]
    let eprime_claim = EvalClaim { value: eval_base_at_ext(&eprime, &rho), point: rho.clone() };
    let true_e_at = eval_base_at_ext(&emb, &rho);
    Fixture { ids, grad_x0, emb, grad_ref, eprime, rho, eprime_claim, true_e_at }
}

/// Token ids per shape. The `(3,1,2)` case has S=8 > V=4, so several
/// positions select the SAME row and the scatter has to accumulate.
fn ids_for(ns: usize, nv: usize) -> Vec<usize> {
    let (s, vocab) = (1usize << ns, 1usize << nv);
    (0..s).map(|i| (i * 3 + 1) % vocab).collect()
}

const SHAPES: [(usize, usize, usize); 3] = [(2, 3, 3), (1, 2, 4), (3, 1, 2)];

/// GATE (the T13 spec test): an `E'` claim reduces to the TRUE `E`-master
/// claim and a `grad_x0` claim that is the TRUE `grad_x0` MLE; the
/// verifier's recomputed PUBLIC onehot MLE matches; the HOST verifier
/// accepts the emitted struct verbatim and the HOST prover emits the
/// bit-identical proof.
///
/// Every "TRUE MLE" here is `eval_base_at_ext` over host arrays built by
/// `scatter_ref` — the scatter form, which shares no code with the GEMM
/// witness or the sum-check reduction under test.
#[test]
fn embed_scatter_chains_to_grad_x0_and_verifies() {
    let mut rng = test_rng();
    let lr = B::from(7u64);
    for &(ns, nm, nv) in &SHAPES {
        let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
        let f = fixture(ids_for(ns, nv), ns, nm, nv, lr, &mut rng);
        let onehot_dense = onehot_rows(&f.ids, nv);

        let mut p = GpuPipeline::new();
        let gx_dev = p.upload_base(&f.grad_x0);
        let oh_dev = p.upload_base(&onehot_dense);
        let grad_dev = scatter_grad_emb(&mut p, &gx_dev, &f.ids, ns, nm, nv);
        assert_eq!(p.download_base(&grad_dev), f.grad_ref, "resident scatter witness == reference");

        // Nothing O(V·dm) or O(S·V) crosses the bus during the reduction:
        // the whole point of doing it resident. Only eq-vectors go in and
        // the per-round polys + the one SGD scalar come out.
        let before = p.ledger();
        let mut pt = Transcript::new(b"embed");
        let (master, gx_claim, oh_claim, proof) = prove_embed_scatter_sound(
            &mut p, &oh_dev, &gx_dev, &grad_dev, lr, ns, nm, nv, &f.eprime_claim, &mut pt,
        );
        let (after, ext) = (p.ledger(), crate::gpu_pipeline::EXT_ELEM_BYTES);
        let _ = s;
        assert_eq!(
            after.d2h_bytes - before.d2h_bytes,
            (3 * ns + 1) * ext,
            "D→H is the {ns} round polys + the one SGD scalar — NOT the {}-element grad_E",
            vocab * dm
        );
        assert_eq!(
            after.h2d_bytes - before.h2d_bytes,
            (2 * vocab + dm + nm + ns) * ext,
            "H→D is 2 vocab-eq + 1 dm-eq vector + a point + the challenges; \
             O(V + dm), never O(V·dm) or O(S·V)"
        );

        // 1. the master anchor is the TRUE E MLE at the incoming point.
        assert_eq!((master.point.clone(), master.value), (f.rho.clone(), f.true_e_at), "TRUE E master anchor");
        // 2. the produced grad_x0 claim is the TRUE grad_x0 MLE — this is
        //    what makes grad_x0 commit-nothing for the spine above.
        assert_eq!(gx_claim.value, eval_base_at_ext(&f.grad_x0, &gx_claim.point), "TRUE grad_x0 MLE");
        assert_eq!(gx_claim.point.len(), nm + ns, "grad_x0 claim layout [dm cols ‖ S rows]");
        // 3. the onehot claim is the public MLE (both the dense and the
        //    O(S log V) form).
        assert_eq!(oh_claim.value, eval_base_at_ext(&onehot_dense, &oh_claim.point), "onehot claim == dense MLE");
        assert_eq!(
            oh_claim.value,
            public_onehot_eval(&f.ids, ns, nv, &oh_claim.point),
            "onehot claim == the verifier's recomputed public MLE"
        );

        // 4. the local verifier accepts and reproduces both claims.
        let mut vt = Transcript::new(b"embed");
        let (vm, vg) = verify_embed_scatter_sound(&f.ids, lr, ns, nm, nv, &f.eprime_claim, &mut vt, &proof)
            .expect("honest proof verifies");
        assert_eq!((vm.point, vm.value), (master.point.clone(), master.value));
        assert_eq!((vg.point, vg.value), (gx_claim.point.clone(), gx_claim.value));

        // 5. the HOST verifier accepts the emitted struct VERBATIM (no new
        //    soundness surface) …
        let mut ht = Transcript::new(b"embed");
        let hv = crate::stark::model::backward_ext::ModelEmbedScatterVerify {
            n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, lr, token_ids: &f.ids,
        };
        let (hm, hg) = crate::stark::model::backward_ext::verify_model_embed_scatter_ext(
            &hv, &f.eprime_claim, &mut ht, &proof,
        )
        .expect("host verifier accepts the resident proof");
        assert_eq!((hm.value, hg.value, hg.point.clone()), (master.value, gx_claim.value, gx_claim.point.clone()));

        // 6. … and the HOST prover — which materializes onehotᵀ and grad_E
        //    host-side — emits the BIT-IDENTICAL proof, so the resident and
        //    host paths are the same protocol.
        let mut hpt = Transcript::new(b"embed");
        let hw = crate::stark::model::backward_ext::ModelEmbedScatterWitness {
            n_s_vars: ns,
            n_model_vars: nm,
            n_vocab_vars: nv,
            lr,
            onehot_t: &crate::matmul::Matrix::new(onehot_cols(&f.ids, ns, nv), nv, ns),
            grad_x0: &crate::matmul::Matrix::new(f.grad_x0.clone(), ns, nm),
            grad_emb: &f.grad_ref,
        };
        let (hpm, hpg, hpo, hpp) = crate::stark::model::backward_ext::prove_model_embed_scatter_ext(
            &hw, &f.eprime_claim, &mut hpt,
        );
        assert_eq!(hpp.sgd.grad_w_at, proof.sgd.grad_w_at, "host prover == resident prover (SGD reveal)");
        assert_eq!(
            hpp.bwd.matmul.sumcheck.round_polys, proof.bwd.matmul.sumcheck.round_polys,
            "host prover == resident prover (scatter sum-check)"
        );
        assert_eq!((hpm.value, hpg.value, hpo.value), (master.value, gx_claim.value, oh_claim.value));
    }
}

/// GATE: [`public_onehot_eval`] — the load-bearing verifier check — equals
/// the dense `eval_base_at_ext` of the materialized one-hot matrix, at
/// random points, INCLUDING when positions share a token. The two are
/// different algorithms (sparse eq-kernel sum vs dense MLE fold), so this is
/// a real cross-check rather than a restatement.
#[test]
fn public_onehot_eval_matches_the_dense_mle() {
    let mut rng = test_rng();
    for &(ns, _nm, nv) in &SHAPES {
        for ids in [ids_for(ns, nv), vec![0usize; 1 << ns], (0..1usize << ns).map(|i| i % 2).collect()] {
            let dense = onehot_rows(&ids, nv);
            for _ in 0..4 {
                let pt = rand_point(nv + ns, &mut rng);
                assert_eq!(public_onehot_eval(&ids, ns, nv, &pt), eval_base_at_ext(&dense, &pt));
            }
        }
    }
}

/// TAMPER GATE 1 (the plan's `E'` gate): a tampered `E'` claim does NOT come
/// back as `None` — `verify_sgd_reduce` is a total affine rearrangement — it
/// comes back as a master claim shifted by EXACTLY the tamper delta, so the
/// Ligero opening of the committed embedding master rejects.
///
/// Mutation evidence: the rejection is caused by the tamper and nothing
/// else. The honest run's master claim opens against the SAME commitment at
/// the SAME point (asserted), and the tampered claim differs from it by
/// exactly `delta` — so the gate cannot be passing for an incidental reason
/// (wrong point, wrong shape, a broken opening).
#[test]
fn tampered_eprime_breaks_the_master_anchor() {
    let mut rng = test_rng();
    let (lr, pcs) = (B::from(7u64), LigeroPcs { queries: 40 });
    for &(ns, nm, nv) in &SHAPES {
        let f = fixture(ids_for(ns, nv), ns, nm, nv, lr, &mut rng);
        let mut p = GpuPipeline::new();
        let gx_dev = p.upload_base(&f.grad_x0);
        let oh_dev = p.upload_base(&onehot_rows(&f.ids, nv));
        let grad_dev = scatter_grad_emb(&mut p, &gx_dev, &f.ids, ns, nm, nv);

        // The caller's anchor: a Ligero commitment to the TRUE master E.
        let (prover, comm) = MultilinearPcs::<B>::commit(&pcs, &f.emb, nv + nm);

        // Honest: the master claim opens.
        let mut pt = Transcript::new(b"embed");
        let (master, _, _, proof) = prove_embed_scatter_sound(
            &mut p, &oh_dev, &gx_dev, &grad_dev, lr, ns, nm, nv, &f.eprime_claim, &mut pt,
        );
        let mut ot = Transcript::new(b"open");
        let (_, open) = pcs.open_ext(&prover, &master.point, &mut ot);
        let mut ovt = Transcript::new(b"open");
        assert!(
            pcs.verify_ext(&comm, &master.point, master.value, &open, nv + nm, &mut ovt),
            "honest master claim opens against the committed E"
        );

        // Tampered E' claim: the prover wants a different post-update
        // embedding, and keeps the (true) gradient reveal.
        let delta = E::new(B::from(11u64), B::from(5u64));
        let bad_prime = EvalClaim { point: f.rho.clone(), value: f.eprime_claim.value + delta };
        let mut bt = Transcript::new(b"embed");
        let (bad_master, bad_gx, _, bad_proof) = prove_embed_scatter_sound(
            &mut p, &oh_dev, &gx_dev, &grad_dev, lr, ns, nm, nv, &bad_prime, &mut bt,
        );
        // The verifier is TOTAL here — it hands back a claim, not a reject …
        let mut vt = Transcript::new(b"embed");
        let (vm, _) = verify_embed_scatter_sound(&f.ids, lr, ns, nm, nv, &bad_prime, &mut vt, &bad_proof)
            .expect("the SGD split does not reject; the OPENING does");
        assert_eq!(vm.value, bad_master.value);
        // … shifted by exactly the tamper, at the same point …
        assert_eq!(bad_master.point, master.point);
        assert_eq!(bad_master.value, f.true_e_at + delta, "master claim misses the true E by exactly delta");
        // … and the rest of the chain is untouched (so nothing else can be
        // credited with the rejection below).
        assert_eq!(bad_gx.value, eval_base_at_ext(&f.grad_x0, &bad_gx.point));
        // … so the opening of the committed master REJECTS.
        let mut bvt = Transcript::new(b"open");
        assert!(
            !pcs.verify_ext(&comm, &bad_master.point, bad_master.value, &open, nv + nm, &mut bvt),
            "tampered E' must break the embedding-master anchor"
        );
    }
}

/// TAMPER GATE 2 — the ADAPTIVE forgery `resident::reduce::sgd_reduce`'s doc
/// warns about, executed in this position: the prover picks an arbitrary
/// `E'` and back-solves the single free SGD scalar,
/// `grad_w_at := (E(ρ) − E'(ρ))·lr⁻¹`, so the master anchor lands on the
/// TRUE master and the Ligero opening accepts.
///
/// This is precisely what T13 closes: the forged grad-claim now has to be
/// discharged by the scatter sum-check, whose target it no longer matches.
///
/// Mutation evidence: the SAME forged struct with the honest scalar restored
/// verifies, and the rejection survives `check_onehot = false` — i.e. it is
/// the scatter sum-check rejecting, not the public-onehot check.
#[test]
fn embed_scatter_adaptive_sgd_forgery_is_caught_by_the_scatter() {
    use crate::stark::train::ext::SgdUpdateProofExt;
    use ark_ff::Field;
    let mut rng = test_rng();
    let lr = B::from(7u64);
    for &(ns, nm, nv) in &SHAPES {
        let f = fixture(ids_for(ns, nv), ns, nm, nv, lr, &mut rng);
        let mut p = GpuPipeline::new();
        let gx_dev = p.upload_base(&f.grad_x0);
        let oh_dev = p.upload_base(&onehot_rows(&f.ids, nv));
        let grad_dev = scatter_grad_emb(&mut p, &gx_dev, &f.ids, ns, nm, nv);
        let mut pt = Transcript::new(b"embed");
        let (_, _, _, proof) = prove_embed_scatter_sound(
            &mut p, &oh_dev, &gx_dev, &grad_dev, lr, ns, nm, nv, &f.eprime_claim, &mut pt,
        );

        // An arbitrary post-update embedding claim (no gradient computed).
        let evil_prime = EvalClaim {
            point: f.rho.clone(),
            value: E::new(B::from(123456789u64), B::from(42u64)),
        };
        let lr_inv = E::new(lr.inverse().unwrap(), B::zero());
        let forged_at = (f.true_e_at - evil_prime.value) * lr_inv;
        let forged = ModelEmbedScatterProofExt {
            sgd: SgdUpdateProofExt { grad_w_at: forged_at },
            bwd: proof.bwd.clone(),
        };
        // Control: the SGD half alone is fully satisfied — the master anchor
        // IS the true master, so the opening would accept.
        let mut ct = Transcript::new(b"embed");
        let (fake_master, _) = reduce::verify_sgd_reduce(lr, &evil_prime, &mut ct, &forged.sgd);
        assert_eq!(fake_master.value, f.true_e_at, "the forgery does satisfy the master anchor");
        // But the whole unit rejects: the scatter must discharge the forged
        // grad-claim, and the sum-check target no longer matches.
        let mut vt = Transcript::new(b"embed");
        assert!(
            verify_embed_scatter_sound(&f.ids, lr, ns, nm, nv, &evil_prime, &mut vt, &forged).is_none(),
            "the scatter must reject a back-solved SGD scalar"
        );
        // …and it is the SUM-CHECK rejecting, not the onehot check.
        let mut vt2 = Transcript::new(b"embed");
        assert!(
            verify_inner(&f.ids, lr, ns, nm, nv, &evil_prime, &mut vt2, &forged, false).is_none(),
            "rejection must survive removing the onehot check (it is the sum-check)"
        );
        // Mutation control: restore the honest scalar and the same struct
        // verifies — so the rejection is caused by the forged scalar alone.
        let honest = ModelEmbedScatterProofExt { sgd: proof.sgd.clone(), bwd: proof.bwd.clone() };
        let mut vt3 = Transcript::new(b"embed");
        assert!(
            verify_embed_scatter_sound(&f.ids, lr, ns, nm, nv, &f.eprime_claim, &mut vt3, &honest).is_some(),
            "the honest scalar in the same struct verifies"
        );
    }
}

/// TAMPER GATE 3 — **the soundness crux**: the prover picks the training
/// batch AFTER the fact. It scatters the real `grad_x0` into token rows of
/// its own choosing, updates the master consistently with THAT gradient, and
/// proves the whole chain honestly against its own one-hot matrix.
///
/// Every other anchor accepts: the master claim is the TRUE `E` MLE, the
/// `grad_x0` claim is the TRUE `grad_x0` MLE, the sum-check is honest. The
/// ONLY thing standing between this and a verified proof of a training step
/// that never happened is the verifier recomputing the public one-hot MLE.
///
/// Mutation evidence, both directions, in this one test:
/// * with the check → `None`;
/// * with the check REMOVED (`verify_inner(.., false)`) → `Some`, and the
///   returned master/grad_x0 claims are asserted to be the true MLEs, i.e.
///   the forged step really would have been accepted downstream.
#[test]
fn forged_onehot_claim_rejects_and_is_the_only_thing_catching_it() {
    let mut rng = test_rng();
    let lr = B::from(7u64);
    for &(ns, nm, nv) in &SHAPES {
        let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
        let true_ids = ids_for(ns, nv);
        // The tokens the prover WISHES it had trained on.
        let evil_ids: Vec<usize> = true_ids.iter().map(|&t| (t + 1) % vocab).collect();
        assert_ne!(evil_ids, true_ids);

        let grad_x0 = rand_vec(s * dm, &mut rng);
        let emb = rand_vec(vocab * dm, &mut rng);
        let true_e_at_point = |pt: &[E]| eval_base_at_ext(&emb, pt);

        // A fully self-consistent proof — for the WRONG token ids.
        let evil_grad = scatter_ref(&grad_x0, &evil_ids, dm, vocab);
        let evil_prime: Vec<B> = emb.iter().zip(&evil_grad).map(|(&e, &g)| e - lr * g).collect();
        let rho = rand_point(nm + nv, &mut rng);
        let evil_claim = EvalClaim { value: eval_base_at_ext(&evil_prime, &rho), point: rho.clone() };

        let mut p = GpuPipeline::new();
        let gx_dev = p.upload_base(&grad_x0);
        let evil_oh = p.upload_base(&onehot_rows(&evil_ids, nv));
        let evil_grad_dev = scatter_grad_emb(&mut p, &gx_dev, &evil_ids, ns, nm, nv);
        let mut pt = Transcript::new(b"embed");
        let (_, _, _, evil_proof) = prove_embed_scatter_sound(
            &mut p, &evil_oh, &gx_dev, &evil_grad_dev, lr, ns, nm, nv, &evil_claim, &mut pt,
        );

        // WITH the public-onehot check: rejected.
        let mut vt = Transcript::new(b"embed");
        assert!(
            verify_embed_scatter_sound(&true_ids, lr, ns, nm, nv, &evil_claim, &mut vt, &evil_proof).is_none(),
            "a forged onehot claim must reject against the PUBLIC token ids"
        );

        // MUTATION: remove the check — the forged training step verifies,
        // and every other anchor in the chain is satisfied.
        let mut mt = Transcript::new(b"embed");
        let (m, g) = verify_inner(&true_ids, lr, ns, nm, nv, &evil_claim, &mut mt, &evil_proof, false)
            .expect("MUTATION: without the onehot check the forgery is ACCEPTED");
        assert_eq!(m.value, true_e_at_point(&m.point), "…the master anchor accepts it");
        assert_eq!(g.value, eval_base_at_ext(&grad_x0, &g.point), "…the grad_x0 claim is the TRUE MLE");
        // And confirm the discrepancy really is on the onehot side alone.
        let mut ct = Transcript::new(b"embed");
        let (_, gec) = reduce::verify_sgd_reduce(lr, &evil_claim, &mut ct, &evil_proof.sgd);
        let (ohc, _) = reduce::verify_outer_reduce(ns, nv, nm, &gec, &mut ct, &evil_proof.bwd).unwrap();
        assert_eq!(ohc.value, public_onehot_eval(&evil_ids, ns, nv, &ohc.point), "it is the EVIL onehot MLE");
        assert_ne!(ohc.value, public_onehot_eval(&true_ids, ns, nv, &ohc.point), "…not the public one");
    }
}
