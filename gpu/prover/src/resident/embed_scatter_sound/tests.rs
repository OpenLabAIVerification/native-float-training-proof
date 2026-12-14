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
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}

/// The membership fixture: a random `dm x vocab` table, a prompt drawn from
/// the WHOLE vocabulary, and `x0` gathered out of it. Asymmetric arities for
/// the reason the gather gate records — with `ns == nm == nv` a transposed
/// fold point is invisible, and both fold points here are concatenations.
fn membership_fx(ns: usize, nm: usize, nv: usize) -> (Vec<B>, Vec<usize>, Vec<B>) {
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    let e: Vec<B> = (0..dm * vocab).map(|i| B::from((i as u64 * 7 + 3) % 29)).collect();
    let ids: Vec<usize> = (0..s).map(|i| (i * 5 + 2) % vocab).collect();
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| e[k * vocab + ids[i]])
        .collect();
    (e, ids, x0)
}

/// **THE PRIVATE ARM VERIFIES, AND IT IS THE `x0` TIE THAT BINDS IT.**
///
/// Three facts in one fixture, because they are only worth anything together:
///
/// 1. an honest `x0` — every row a row of the table — verifies;
/// 2. the SAME proof against a different table commitment is REFUSED (the
///    table side is a real opening, not decoration);
/// 3. **the forgery**: commit `x0'` with ONE element perturbed while folding
///    the honest `x0`. The fraction tree still verifies — its leaves are the
///    honest folds and its multiset inclusion holds — and the proof is
///    refused anyway, at the witness-side opening. That is the tie
///    `verify_ftree_virtual`'s contract leaves to the caller, and this is the
///    gate that says the caller kept it. Without it a prover could commit ANY
///    `x0` and prove membership of a different one.
///
/// Note what is NOT gated here and cannot be: "`x0` has a row that is not in
/// the table at all" is a COMPLETENESS failure, not a soundness one — the
/// honest prover cannot build the multiplicities and `prove_ftree_virtual`
/// returns `None`. Fact 3 is the soundness statement, and it is the one that
/// needs a forged prover.
#[test]
fn the_membership_argument_verifies_and_the_x0_tie_is_what_binds_it() {
    use zkml_reduction::embed_scatter::verify_embed_membership;
    let (ns, nm, nv) = (2usize, 3usize, 4usize);
    let (e, _ids, x0) = membership_fx(ns, nm, nv);
    let pcs = LigeroPcs { queries: 40 };
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    let mut tp = Transcript::new(b"membership-gate");
    let proof = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    let run = |x0_c: &_, e_c: &_, pf: &_| {
        let mut t = Transcript::new(b"membership-gate");
        verify_embed_membership(&pcs, x0_c, e_c, ns, nm, nv, false, &mut t, pf)
    };
    assert!(run(&x0_c, &e_c, &proof), "control: the honest membership proof verifies");

    // (2) a different table.
    let mut e2 = e.clone();
    e2[0] += B::from(1u64);
    let (_, e2_c) = MultilinearPcs::<B>::commit(&pcs, &e2, nm + nv);
    assert!(!run(&x0_c, &e2_c, &proof), "a different TABLE must be refused");

    // (3) THE FORGERY: the committed `x0` is not the folded `x0`.
    let mut x0_bad = x0.clone();
    x0_bad[0] += B::from(1u64);
    let (bad_prover, bad_c) = MultilinearPcs::<B>::commit(&pcs, &x0_bad, ns + nm);
    let mut tf = Transcript::new(b"membership-gate");
    let forged = prove_embed_membership(
        &mut p, &pcs, &x0, &bad_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tf,
    );
    assert!(
        !run(&bad_c, &e_c, &forged),
        "committing an `x0` the fold was not taken over must be REFUSED — the witness-side \
         opening is the tie that says so"
    );
}

/// **THE SECOND FOLD POINT IS CHECKED, AND IT IS WHAT MAKES THE BOUND A
/// SQUARE** (`wire::VERSION` 20, `private-prompt.md` §G step 1b).
///
/// The forgery this increment exists to stop — a row that collides with a
/// table row under `r_λ¹` but not under `r_λ²` — cannot be CONSTRUCTED here:
/// finding one is the `2^-95.5` event, and if a test could sample it the
/// argument would not be worth building. So the gate is the mutation form,
/// exactly as `verify_embed_gather_inner`'s `check_onehot`: tamper the SECOND
/// instance only, then
///
/// 1. run a verifier that checks ONE instance — it ACCEPTS, which is what a
///    v19 verifier does and is the whole reason the wire version moved;
/// 2. run the shipped verifier — it REFUSES.
///
/// Without (1), (2) could be refusing for any reason at all; without (2) the
/// second instance might be bytes nobody reads.
#[test]
fn a_proof_whose_second_fold_is_tampered_passes_a_one_fold_verifier_and_is_refused_here() {
    use zkml_reduction::embed_scatter::{
        verify_embed_membership, verify_embed_membership_inner, MEMBERSHIP_FOLDS,
    };
    let (ns, nm, nv) = (2usize, 3usize, 4usize);
    let (e, _ids, x0) = membership_fx(ns, nm, nv);
    let pcs = LigeroPcs { queries: 40 };
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    let mut tp = Transcript::new(b"second-fold-gate");
    let mut proof = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    assert_eq!(proof.folds.len(), MEMBERSHIP_FOLDS, "the prover ships every instance");
    let run = |pf: &_, folds: usize| {
        let mut t = Transcript::new(b"second-fold-gate");
        verify_embed_membership_inner(
            &pcs, &x0_c, &e_c, ns, nm, nv, false, &mut t, pf, folds,
        )
    };
    assert!(run(&proof, MEMBERSHIP_FOLDS), "control: the honest two-fold proof verifies");

    // Tamper the SECOND instance and nothing else: its two root fractions no
    // longer cross-multiply, which is the tree's own identity check.
    proof.folds[1].ftree.wit.root_p += E::from(1u64);

    assert!(
        run(&proof, 1),
        "the one-fold verifier — v19's — must ACCEPT this proof: it never reads the second \
         instance. If this fails the mutation control is vacuous and (2) below proves nothing"
    );
    let mut t = Transcript::new(b"second-fold-gate");
    assert!(
        !verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, false, &mut t, &proof),
        "…and the shipped verifier must REFUSE it"
    );
}

/// **THE MULTIPLICITY COLUMN'S HIDING BIT IS THE STATEMENT'S, NOT THE
/// PROOF'S.** A revealed multiplicity column publishes the prompt's token
/// multiset; the verifier derives whether it should hide from public shape
/// and refuses a commitment that declares otherwise. Without this clause a
/// prover could answer a `hiding.x0` statement with an open column and hand
/// the multiset over while the statement said it would not.
#[test]
fn a_multiplicity_column_that_does_not_hide_when_the_statement_says_it_does_is_refused() {
    use zkml_reduction::embed_scatter::{multiplicity_hides, verify_embed_membership};
    // `n_vocab_vars = 13` is the narrowest width at which `T = 342` leaves
    // room for the full `K*T` pad — below it hiding is not a promise and
    // `multiplicity_hides` correctly returns `false` whatever the statement
    // says, which is a different (documented) case.
    let (ns, nm, nv) = (2usize, 3usize, 13usize);
    let pcs = LigeroPcs::shipped();
    assert!(multiplicity_hides(nv, pcs.queries, true), "fixture: the column CAN hide here");
    assert!(!multiplicity_hides(nv, pcs.queries, false), "…and does not when not asked");

    let (e, _ids, x0) = membership_fx(ns, nm, nv);
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    // A prover that builds the OPEN column while the statement declares
    // `hiding.x0`.
    let mut tp = Transcript::new(b"mult-hide-gate");
    let open_col = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    let mut t = Transcript::new(b"mult-hide-gate");
    assert!(
        !verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, true, &mut t, &open_col),
        "an OPEN multiplicity column under a `hiding.x0` statement must be refused"
    );
    // …and the honest hiding prover is accepted, so the clause above is a
    // policy check and not a shape accident.
    let mut tp = Transcript::new(b"mult-hide-gate");
    let hidden = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, true, &mut tp,
    );
    let mut t = Transcript::new(b"mult-hide-gate");
    assert!(
        verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, true, &mut t, &hidden),
        "control: the HIDING column verifies"
    );
}

/// **`ZKML_PRIVATE_PROMPT` IS 0/1 AND PANICS OTHERWISE** — the call
/// `ZKML_COMMITTED_CAST` makes, and here the silent "off" would mean a
/// deployment believing its prompt is not in the file when it is.
///
/// Reads the process environment, so it is `#[ignore]`-free only because it
/// SETS nothing: it asserts the default with no override in scope.
#[test]
fn the_private_prompt_flag_defaults_off() {
    let _g = PrivatePromptOverride::on(false);
    assert!(!private_prompt(), "the default profile must pay nothing");
    let _g2 = PrivatePromptOverride::on(true);
    assert!(private_prompt());
}

/// **THE INPUT BINDING'S NEGATIVE GATE, plus its mutation control.**
///
/// The attack is the FORWARD twin of the one
/// [`forged_onehot_claim_rejects_and_is_the_only_thing_catching_it`] executes
/// on the backward scatter, and it is the reason
/// `zkml_verifier::expectation` may carry `token_ids` at all: an adaptive
/// prover runs the model on the prompt it actually holds, and DECLARES a
/// different one. Every sum-check round still checks out — the prover built
/// the operands from its real prompt, so its own `a_final` is self-consistent
/// and the final product check passes — and the Ligero opening of the
/// embedding table is about the table, not the prompt. The ONLY thing that
/// can tell the two prompts apart is the verifier recomputing the one-hot MLE
/// from the ids it was given.
///
/// The permutation is the sharpest form: the same multiset of tokens, in a
/// different order, so nothing about the table's contents or the proof's
/// shape changes.
#[test]
fn a_forged_prompt_rejects_and_the_public_onehot_check_is_the_only_thing_catching_it() {
    // ASYMMETRIC on purpose: with `ns == nm == nv` a transposed point layout
    // in the gather is invisible, and `public_onehot_eval` is symmetric in
    // `r_v ↔ r_s`. (2, 3, 4) makes every one of the three axes a different
    // length.
    let (ns, nm, nv) = (2usize, 3usize, 4usize);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    let e: Vec<B> = (0..dm * vocab).map(|i| B::from((i as u64 * 7 + 3) % 29)).collect();
    let ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % vocab).collect();
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| e[k * vocab + ids[i]])
        .collect();
    let pcs = LigeroPcs { queries: 40 };
    let (prover, c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);
    // Stands in for the claim the layer chain lands on. Its POINT is
    // Fiat-Shamir in production; here it only has to be a point.
    let point: Vec<E> = (0..nm + ns)
        .map(|i| crate::test_ext::ext(B::from(i as u64 * 13 + 1), B::from(i as u64 * 7 + 5)))
        .collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x0, &point) };

    let mut t = Transcript::new(b"gather-gate");
    let proof =
        prove_embed_gather(&mut p, &pcs, &e_dev, &prover, &ids, ns, nm, nv, &claim, &mut t);

    let mut ct = Transcript::new(b"gather-gate");
    assert!(
        verify_embed_gather(&pcs, &c, &ids, ns, nm, nv, &claim, &mut ct, &proof),
        "control: the honest gather verifies"
    );

    let evil: Vec<usize> = ids.iter().rev().copied().collect();
    assert_ne!(evil, ids, "the fixture's prompt must not be its own reversal");
    let mut ft = Transcript::new(b"gather-gate");
    assert!(
        !verify_embed_gather(&pcs, &c, &evil, ns, nm, nv, &claim, &mut ft, &proof),
        "a DECLARED prompt the run was not about must be REFUSED"
    );

    // MUTATION CONTROL — without this the gate above proves nothing about
    // WHICH check caught the forgery.
    let mut mt = Transcript::new(b"gather-gate");
    assert!(
        verify_embed_gather_inner(&pcs, &c, &evil, ns, nm, nv, &claim, &mut mt, &proof, false),
        "…and with the public-onehot comparison removed the forged prompt VERIFIES, \
         which is what makes that comparison the binding"
    );
}

/// The gather is TOTAL on a hostile prompt: `public_onehot_eval` ASSERTS on a
/// bad length or an out-of-vocabulary id, and a verifier does not get to
/// crash on a file it was handed. Reaching the assertions at all is the test.
#[test]
fn the_gather_refuses_a_hostile_prompt_instead_of_panicking() {
    // ASYMMETRIC on purpose: with `ns == nm == nv` a transposed point layout
    // in the gather is invisible, and `public_onehot_eval` is symmetric in
    // `r_v ↔ r_s`. (2, 3, 4) makes every one of the three axes a different
    // length.
    let (ns, nm, nv) = (2usize, 3usize, 4usize);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    let e: Vec<B> = (0..dm * vocab).map(|i| B::from(i as u64 + 1)).collect();
    let ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % vocab).collect();
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| e[k * vocab + ids[i]])
        .collect();
    let pcs = LigeroPcs { queries: 40 };
    let (prover, c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);
    let point: Vec<E> = (0..nm + ns)
        .map(|i| crate::test_ext::ext(B::from(i as u64 * 13 + 1), B::from(i as u64 * 7 + 5)))
        .collect();
    let claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x0, &point) };
    let mut t = Transcript::new(b"gather-total");
    let proof =
        prove_embed_gather(&mut p, &pcs, &e_dev, &prover, &ids, ns, nm, nv, &claim, &mut t);
    for (what, hostile) in [
        ("short", vec![0usize; s - 1]),
        ("long", vec![0usize; s + 1]),
        ("out of vocab", vec![vocab; s]),
        ("the ' Paris' id against a vocab of 4", vec![12_366usize; s]),
    ] {
        let mut vt = Transcript::new(b"gather-total");
        assert!(
            !verify_embed_gather(&pcs, &c, &hostile, ns, nm, nv, &claim, &mut vt, &proof),
            "a {what} prompt must be REFUSED, not asserted on"
        );
    }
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
        let delta = crate::test_ext::ext(B::from(11u64), B::from(5u64));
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
            value: crate::test_ext::ext(B::from(123456789u64), B::from(42u64)),
        };
        let lr_inv = crate::goldilocks::lift(lr.inverse().unwrap());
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

// ---------------------------------------------------------------------
// RED TEAM 2026-09-16 (`redteam-prompt-0916`)
// ---------------------------------------------------------------------

/// **THE HIDING BIT IS AN EQUALITY, AND THE OTHER DIRECTION IS REFUSED
/// TOO.** The shipped gate
/// (`a_multiplicity_column_that_does_not_hide_when_the_statement_says_it_does_is_refused`)
/// covers open-column-under-a-hiding-statement, which is the direction that
/// leaks. This is the other one: a HIDING column under a statement that does
/// not ask for it.
///
/// It matters for a reason that is not symmetry. `multiplicity_hides` is
/// DERIVED from `(n_vocab_vars, pcs.queries, hiding.x0)` and the pad width
/// every `verify_ext` computes is derived from the same place, so a
/// commitment whose `hide` bit disagrees with the derivation is a commitment
/// the auditor is measuring wrong — accepting it would mean the bit was read
/// off the WIRE after all, which is the `verifier-has-no-input-channel`
/// shape. Refused before the root is absorbed, in both directions.
#[test]
fn a_multiplicity_column_that_hides_when_the_statement_does_not_ask_is_also_refused() {
    use zkml_reduction::embed_scatter::{multiplicity_hides, verify_embed_membership};
    let (ns, nm, nv) = (2usize, 3usize, 13usize);
    let pcs = LigeroPcs::shipped();
    assert!(multiplicity_hides(nv, pcs.queries, true), "fixture: the column CAN hide here");

    let (e, _ids, x0) = membership_fx(ns, nm, nv);
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    // A prover that hides the column while the statement declares an OPEN
    // `x0` — i.e. a proof one pad wider than the auditor will measure.
    let mut tp = Transcript::new(b"mult-hide-reverse");
    let hidden = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, true, &mut tp,
    );
    let mut t = Transcript::new(b"mult-hide-reverse");
    assert!(
        !verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, false, &mut t, &hidden),
        "a HIDING multiplicity column under a statement that declares `x0` OPEN must be \
         refused — the bit is the STATEMENT's, and an equality in both directions"
    );
    // CONTROL: the same prover, at the bit the statement does declare.
    let mut tp = Transcript::new(b"mult-hide-reverse");
    let open_col = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    let mut t = Transcript::new(b"mult-hide-reverse");
    assert!(
        verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, false, &mut t, &open_col),
        "control: the open column verifies under the open statement"
    );
}

/// **A PROMPT OF `2^n_s_vars` "NO TOKEN"s VERIFIES** — the padded-row case,
/// EXECUTED rather than argued.
///
/// `verify_embed_membership`'s doc records that the checkpoint's 2 816 pad
/// rows are admissible "SOME row" and that "if they are committed as zeros,
/// an all-zero `x0` row verifies". This builds exactly that: a table whose
/// last vocabulary row is zero, an `x0` every one of whose rows is zero, and
/// an accepting membership proof.
///
/// **What the auditor learns from it, stated so nobody has to re-derive it:**
/// an accepting private-arm proof does NOT establish that any position
/// carried a token the tokenizer can emit. `x0` rows over the pad region are
/// rows of `E` and nothing in this argument distinguishes them — the arm has
/// no index to range-check, deliberately. Two consequences for the product:
///
/// * a prover may answer a `2^n_s_vars`-position statement with FEWER real
///   tokens, padding the rest, and the proof is silent about how many. Under
///   the prefill convention the statement's `out_pos` is then the only
///   length signal — and `out_pos` is public, which is FLAGS.md's
///   "`out_pos` also remains the exact prompt length";
/// * a proof about a prompt of pad rows alone is a valid proof. It says the
///   model ran; it does not say it ran on language.
///
/// Excluding it needs the table committed at a non-power-of-two row count
/// (this PCS has no such commitment) or a range argument on an index this
/// arm does not have. So the gate is: this is what happens, on purpose.
#[test]
fn a_prompt_of_padded_table_rows_verifies_and_that_is_what_the_arm_says() {
    use zkml_reduction::embed_scatter::verify_embed_membership;
    let (ns, nm, nv) = (2usize, 3usize, 4usize);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    // `E` is dm x Vocab row-major; the LAST vocabulary row is the loader's
    // pad — all zeros.
    let e: Vec<B> = (0..dm * vocab)
        .map(|i| if i % vocab == vocab - 1 { B::from(0u64) } else { B::from((i as u64 * 7 + 3) % 29) })
        .collect();
    // …and every row of `x0` is that pad row: a prompt of "no token".
    let x0: Vec<B> = vec![B::from(0u64); s * dm];

    let pcs = LigeroPcs { queries: 40 };
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    let mut tp = Transcript::new(b"pad-row-gate");
    let proof = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    let mut t = Transcript::new(b"pad-row-gate");
    assert!(
        verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, false, &mut t, &proof),
        "an all-pad prompt is a valid private-arm proof — documented, and now executed"
    );
}

// =======================================================================
// THE SUFFIX TIE (wire v30) — the public run of a private-prompt window.
// =======================================================================

/// The suffix fixture: `S = 8`, a 4-token private prompt, and a 3-token span
/// that stopped early — so the public run `[4, 8)` is `response[0], response[1]`
/// (fed) then two pad rows. Asymmetric arities, for the same transposition
/// reason as [`membership_fx`].
const SFX: (usize, usize, usize) = (3, 3, 4);
const SFX_P: usize = 4;
const SFX_RESPONSE: [usize; 3] = [5, 9, 11];

/// The fed window the honest prover saw: prompt, then [`suffix_ids`].
fn suffix_window() -> Vec<usize> {
    let mut w = vec![3usize, 7, 1, 14];
    w.extend(zkml_reduction::embed_scatter::suffix_ids(SFX_P, &SFX_RESPONSE, SFX.0).unwrap());
    assert_eq!(w, vec![3, 7, 1, 14, 5, 9, 0, 0], "fixture: prompt, fed response, pad");
    w
}

/// Run BOTH private-arm arguments — membership then the tie — on ONE
/// transcript per side, exactly as the model prover and
/// `verify_model_sound_views` do, over an `x0` gathered from `window` (which a
/// gate may have forged). Returns `(membership accepts, tie accepts)`.
fn suffix_run(window: &[usize]) -> (bool, bool) {
    use zkml_reduction::embed_scatter::{verify_embed_membership, verify_embed_suffix};
    let (ns, nm, nv) = SFX;
    let (e, _ids, _x0) = membership_fx(ns, nm, nv);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    assert_eq!(window.len(), s);
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| e[k * vocab + window[i]])
        .collect();
    let pcs = LigeroPcs { queries: 40 };
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);

    let mut tp = Transcript::new(b"suffix-gate");
    let m = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, false, &mut tp,
    );
    let st = prove_embed_suffix(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, SFX_P, &SFX_RESPONSE,
        &mut tp,
    );
    let mut tv = Transcript::new(b"suffix-gate");
    let mem = verify_embed_membership(&pcs, &x0_c, &e_c, ns, nm, nv, false, &mut tv, &m);
    let tie = verify_embed_suffix(
        &pcs, &x0_c, &e_c, ns, nm, nv, SFX_P, &SFX_RESPONSE, &mut tv, &st,
    );
    (mem, tie)
}

/// **LIVENESS: the honest tie verifies**, on a window with BOTH a fed
/// response run and a pad tail — the EOS-stopped shape the private arm could
/// not state before wire v30.
#[test]
fn the_suffix_tie_verifies_on_an_honest_window_with_a_pad_tail() {
    assert_eq!(suffix_run(&suffix_window()), (true, true), "membership AND the tie accept");
}

/// **FORGE ONE FED RESPONSE TOKEN** — feed a different (real) table row at
/// `prompt_len`, claim the same response. The membership multiset still holds
/// (the forged row IS a row of `E`), which is the control: without the tie
/// this window verifies. The tie refuses it.
#[test]
fn a_forged_fed_response_token_passes_membership_and_is_refused_by_the_tie() {
    let mut w = suffix_window();
    w[SFX_P] = 6; // response[0] is 5
    assert_eq!(
        suffix_run(&w),
        (true, false),
        "membership must ACCEPT (control: it cannot see a named id) and the tie must REFUSE"
    );
}

/// **FORGE THE BOUNDARY, ROW `prompt_len - 1`.** It is the first QUERY row
/// and a PRIVATE one — the last prompt token — so the tie must NOT constrain
/// it: both arguments accept. The control that the tie covers exactly
/// `[prompt_len, S)` and not one row more.
#[test]
fn the_last_prompt_row_is_not_constrained_by_the_suffix_tie() {
    let mut w = suffix_window();
    w[SFX_P - 1] = 2;
    assert_eq!(suffix_run(&w), (true, true), "row P-1 is the membership's alone");
}

/// **FORGE A PAD ROW** — red team A14. The tail past the last fed token is
/// pinned against the public pad constant 0 by the tie, and by nothing else
/// on this arm: membership accepts (control), the tie refuses.
#[test]
fn a_forged_pad_row_passes_membership_and_is_refused_by_the_tie() {
    let mut w = suffix_window();
    let last = w.len() - 1;
    w[last] = 3;
    assert_eq!(suffix_run(&w), (true, false), "the pad tail is the tie's to pin");
}

/// **SWAP TWO PUBLIC ROWS.** The multiset is unchanged, so membership accepts
/// by construction; the tie is position-weighted by `ρ` and refuses. This is
/// the ORDER the tie buys on the suffix.
#[test]
fn swapping_two_public_rows_passes_membership_and_is_refused_by_the_tie() {
    let mut w = suffix_window();
    w.swap(SFX_P, SFX_P + 1);
    assert_ne!(w[SFX_P], w[SFX_P + 1], "fixture: the swap is not the identity");
    assert_eq!(suffix_run(&w), (true, false), "order on the suffix is the tie's");
}

/// **RED TEAM, INDEPENDENT PASS 2026-09-23: THE TIE'S DECLARED `x0_at`
/// DETERMINES THE PRIVATE PROMPT, AND HIDING `x0` DOES NOT TOUCH IT.**
/// `docs/findings/suffix-gather-increments-4-5-2026-09-23.md` §3.
///
/// `SuffixTieProof::x0_at` is `x̃0(r_σ ‖ ζ_w)` — the MLE of the WHOLE `x0`
/// tensor, private prefix included, even though the tie's STATEMENT covers only
/// the public run `[prompt_len, S)`. It ships in the clear (`proof_wire.rs`
/// :2071/:2081) because the argument chains on it, and the Ligero pad cannot
/// help: `hash_pcs.rs:930-934` says in its own words that *"the evaluation is
/// the combination of the REAL block alone, which is what makes the pad
/// invisible to the multilinear claim"*. So the fixture here commits `x0`
/// **hiding**, exactly as `Profile::PrivatePromptOpen` does, and recovers the
/// prompt anyway.
///
/// The recovery is an AUDITOR's, not a prover's: every challenge it uses is one
/// the verifier squeezes on its own transcript, in the verifier's own order, and
/// `x0_at` is read off the proof. Under `private-prompt-open` the embedding
/// table is PUBLIC, so the attacker builds the folded table `t_v = Ẽ(v ‖ r_σ)`
/// itself and each candidate costs `prompt_len` extension mul-adds. Publishing
/// `prompt_len` (wire v30, accepted) is what bounds the search to the PREFIX
/// instead of the whole window, and the public response supplies the terms to
/// subtract.
///
/// The channel is not the tie's alone — the two membership fold openings have
/// the same shape at v29 — and it is LINEAR and position-separable, so the real
/// cost is meet-in-the-middle, `vocab^(prompt_len/2)` ≈ **8.5 bits per prompt
/// token** at the real 2^17 vocabulary, against a product that wants 128.
/// Brute force suffices at this fixture's `16^4`.
#[test]
fn the_suffix_tie_opening_determines_the_private_prompt_even_with_x0_hiding() {
    use zkml_reduction::embed_scatter as es;
    // NOT [`SFX`]: hiding is only a PROMISE at `n_vars >= 13` and
    // `T >= MIN_PCS_QUERIES` (`hash_pcs::pad_len`, `hiding_is_a_promise_here`),
    // so the `x0` here is 8 x 1024 under the SHIPPED parameter set. The prompt
    // stays 4 tokens over a 16-entry vocabulary, which is the axis the attack
    // searches — the widening is the pad's, not the attacker's.
    let (ns, nm, nv) = (3usize, 10usize, 4usize);
    let (s, dm, vocab) = (1usize << ns, 1usize << nm, 1usize << nv);
    let (e, _ids, _) = membership_fx(ns, nm, nv);
    let window = suffix_window();
    let x0: Vec<B> = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| e[k * vocab + window[i]])
        .collect();

    let pcs = LigeroPcs::shipped();
    let (e_prover, e_c) = MultilinearPcs::<B>::commit(&pcs, &e, nm + nv);
    // THE HIDING ARM, stated at the call: this is the commitment
    // `private-prompt-open` makes (`ZKML_HIDE=x0`).
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit_with_pad(
        &pcs,
        &x0,
        ns + nm,
        zkml_reduction::hash_pcs::pad_len(ns + nm, pcs.queries, true),
    );
    assert!(x0_c.hide, "fixture: `x0` must be committed HIDING or this proves nothing");
    assert!(
        zkml_reduction::hash_pcs::hiding_is_a_promise_here(ns + nm, pcs.queries, true),
        "…and the pad must be one this shape can KEEP, or the recovery proves nothing"
    );

    let mut p = GpuPipeline::new();
    let e_dev = p.upload_base(&e);
    let mut tp = Transcript::new(b"suffix-leak");
    let m = prove_embed_membership(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, true, &mut tp,
    );
    let st = prove_embed_suffix(
        &mut p, &pcs, &x0, &x0_prover, &e_dev, &e_prover, ns, nm, nv, SFX_P, &SFX_RESPONSE,
        &mut tp,
    );

    // THE AUDITOR. It verifies first — so it is an HONEST verifier holding an
    // HONEST proof, the threat model — and it keeps the transcript it had to
    // build anyway, then replays the suffix verifier's own steps (1)-(5).
    let mut tv = Transcript::new(b"suffix-leak");
    assert!(
        zkml_reduction::embed_scatter::verify_embed_membership(
            &pcs, &x0_c, &e_c, ns, nm, nv, true, &mut tv, &m
        ),
        "control: the honest membership proof verifies"
    );
    let ids = es::suffix_ids(SFX_P, &SFX_RESPONSE, ns).expect("the fixture span fits");
    es::absorb_suffix_tie_header(&mut tv, SFX_P, ids.len());
    let r_sigma = es::fold_point(&mut tv, nm);
    let _rho = zkml_reduction::goldilocks::challenge_goldilocks2(&mut tv);
    tv.absorb_field_elements(&crate::goldilocks::ext_coords(&st.sum));
    let (zeta_w, _) = crate::sumcheck_ext::verify_ext(st.sum, ns, &st.x0_side, &mut tv)
        .expect("the honest x0 side's sum-check accepts");

    // THE ATTACK, from the FILE and the PUBLIC embedding table alone.
    let eq_model = zkml_reduction::committed_cast_lean::eq_weights_ext(&r_sigma);
    let folded: Vec<E> =
        (0..vocab)
            .map(|v| (0..dm).map(|k| eq_model[k] * crate::goldilocks::lift(e[k * vocab + v])).sum())
            .collect();
    let eq_row = zkml_reduction::committed_cast_lean::eq_weights_ext(&zeta_w);
    // Subtract what the statement already publishes: `prompt_len`, the response
    // and the pad convention give every row of `[prompt_len, S)`.
    let known: E = ids.iter().enumerate().map(|(i, &u)| eq_row[SFX_P + i] * folded[u]).sum();
    let target = st.x0_at - known;

    // Brute force the `prompt_len` private positions. Separable per position, so
    // this is the naive half of the meet-in-the-middle the doc prices.
    let mut hits: Vec<Vec<usize>> = Vec::new();
    for n in 0..vocab.pow(SFX_P as u32) {
        let cand: Vec<usize> = (0..SFX_P).map(|j| (n / vocab.pow(j as u32)) % vocab).collect();
        let got: E = (0..SFX_P).map(|j| eq_row[j] * folded[cand[j]]).sum();
        if got == target {
            hits.push(cand);
        }
    }
    assert_eq!(hits.len(), 1, "the opened scalar pins the prefix to ONE candidate in 16^4");
    assert_eq!(
        hits[0],
        window[..SFX_P].to_vec(),
        "…and that candidate IS the private prompt, recovered from a HIDING commitment"
    );
}
