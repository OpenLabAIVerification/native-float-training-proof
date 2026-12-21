#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::bf16::Bf16;
use crate::hash_pcs::MultilinearPcsExt;
use crate::matmul::matmul;
use super::*;
use crate::hash_pcs::MultilinearPcs;
use ark_ff::UniformRand;
use ark_std::test_rng;
use crate::transpose::transpose_evals;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}
/// **THE EXEMPTION LIST IS THE CALL SITES, AND NOTHING ON THE INFERENCE
/// PATH IS ON IT.** A list in a doc comment is a claim; this is the check.
///
/// Scans `src/` for every call of [`exempt_the_parked_training_family`],
/// attributes each to the function that encloses it, and demands the set
/// equal [`EXEMPT_FROM_K_RULE`] exactly — so a new call site is a failing
/// test until someone writes its measured count into the table, and a
/// deleted one cannot leave a stale row behind. Then it refuses, by module,
/// any inference-path entry: the meter exists because the activation and
/// weight commitments an inference proof opens are the ones an observer
/// collects, and `docs/findings/activation-commitment-hiding.md` is about
/// exactly those. Training is parked; inference is not, and an exemption
/// there would be a surprise instead of a refusal.
#[test]
fn the_k_rule_exemption_names_only_parked_training_families() {
    /// Modules whose commitments serve an INFERENCE proof. None may appear.
    const INFERENCE_PATH: [&str; 8] = [
        "resident::attn::sound",
        "resident::mlp::sound",
        "resident::model::sound",
        "resident::reduce",
        "resident::model::faithful_inference",
        "sound_inference",
        "stark::attn::decode_ext",
        "stark::model::decode_ext",
    ];
    /// The two gates BELOW, which call the exemption about itself rather
    /// than to waive anything. Not families; excluded by name so that the
    /// list stays the list of families.
    const GATES: [&str; 2] = [
        "stark::train::ext::tests::the_k_rule_exemption_names_only_parked_training_families",
        "stark::train::ext::tests::the_parked_training_exemption_does_not_cover_a_hiding_commitment",
    ];
    let mut calls: Vec<String> = Vec::new();
    for f in crate::test_census::rust_files(&crate::test_census::manifest_dir().join("src")) {
        let src = std::fs::read_to_string(&f).expect("readable source");
        let module = f.strip_prefix(crate::test_census::manifest_dir().join("src")).unwrap_or(&f).with_extension("").to_string_lossy().replace('/', "::");  // REL path, not the stem: `ext` would collide a dozen ways
        let mut enclosing = String::from("<file scope>");
        for line in src.lines() {
            let t = line.trim_start();
            if let Some(r) = t.strip_prefix("pub fn ").or_else(|| t.strip_prefix("fn ")) {
                enclosing = r.split(['(', '<']).next().unwrap_or("").to_string();
            }
            if t.starts_with("//") || t.starts_with("pub fn exempt_the_parked_training_family") {
                continue;
            }
            if t.contains("exempt_the_parked_training_family(") {
                calls.push(format!("{module}::{enclosing}"));
            }
        }
    }
    calls.sort();
    calls.dedup();
    calls.retain(|c| !GATES.contains(&c.as_str()));
    let mut want: Vec<String> = EXEMPT_FROM_K_RULE.iter().map(|s| (*s).to_string()).collect();
    want.sort();
    assert_eq!(
        calls, want,
        "the `K_MAX_OPENINGS` exemption call sites and `EXEMPT_FROM_K_RULE` have drifted. \
         Every exemption is a family whose measured opening count is written down next to \
         it; a call site with no row is an unmeasured waiver, and a row with no call site \
         is a claim about code that no longer exists."
    );
    for c in &calls {
        let module = c.rsplit_once("::").map_or(c.as_str(), |(m, _)| m);
        assert!(
            !INFERENCE_PATH.contains(&module),
            "`{c}` IS ON THE INFERENCE PATH. The opening meter may not be waived there: \
             an inference commitment that over-opens is the model-extraction channel \
             `docs/findings/ligero-column-extraction-attack.md` executes, and the remedy \
             is to BATCH the claims (`resident::attn::sound::fused_head_open` is the \
             precedent), not to stop counting."
        );
    }
}

/// The exemption does NOT cover a commitment that bought a pad: a hiding
/// training weight keeps its budget and the meter's own refusal — which
/// names the batching remedy — comes back. This is the half of
/// [`exempt_the_parked_training_family`] that a bare `exempt_from_k_rule`
/// would have thrown away.
#[test]
#[should_panic(expected = "HIDING) WAS OPENED 7 TIMES")]
fn the_parked_training_exemption_does_not_cover_a_hiding_commitment() {
    use crate::hash_pcs::MultilinearPcsProve;
    let n_vars = 16usize;
    let pcs = LigeroPcs::shipped();
    let pad = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, true);
    assert!(pad > 0, "the fixture must get a pad, or it proves nothing");
    let mut rng = test_rng();
    let msg: Vec<B> = (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect();
    let (pr, c) = MultilinearPcs::<B>::commit_with_pad(&pcs, &msg, n_vars, pad);
    assert!(c.hide);
    exempt_the_parked_training_family(&pr); // refused: this one is not open
    let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
    let mut t = Transcript::new(b"parked-training-hiding");
    for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS + 1 {
        let _ = pcs.open_ext(&pr, &point, &mut t);
    }
}

fn rand_field<R: ark_std::rand::Rng>(n: usize, rng: &mut R) -> Vec<B> {
    // small signed integers (stand-in for fixed-point grad/weight values)
    (0..n).map(|_| B::from((u16::rand(rng) % 200) as u64) - B::from(100u64)).collect()
}

/// fp32 master-weight SGD update: the forward fp8-weight claim and the updated
/// master claim both reduce to the SAME committed master anchor (fp8 = round of
/// master; master' = master − lr·grad_W exact on the fine grid). The master
/// anchor matches the committed master MLE + opens; grad_W matches; a tampered
/// master' claim is rejected. Realizes the fp32-master-weights de-risk finding.
#[test]
fn master_weight_sgd_verifies_and_rejects() {
    use crate::wide::{fixed_point_to_field, pow2};
    let (n_r, n_c) = (2usize, 1usize); // dm=4, d=2 → 8 weights
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let master_frac = 20u32; // fine grid (~fp32 mantissa vs small weights)
    let lr = pow2::<B>(-10);

    // Master weights: exact dyadics at master_frac; forward fp8 = round(master).
    let mut master_field = vec![B::from(0u64); n];
    let mut w_fp8 = Vec::with_capacity(n);
    for i in 0..n {
        let sign = bool::rand(&mut rng);
        let mag = (u32::rand(&mut rng) % (1 << 18)) as u64; // |master| < 2^18/2^20 = 0.25
        master_field[i] = fixed_point_to_field(sign, mag, master_frac);
        let real = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
        w_fp8.push(Fp8::quantize(real));
    }
    // grad_W (small field values) + exact master update.
    let grad_w: Vec<B> = rand_field(n, &mut rng);
    let master_prime: Vec<B> = (0..n).map(|i| master_field[i] - lr * grad_w[i]).collect();

    // Commit the master; drive from the forward fp8 claim + the master' claim.
    let master_mat = Matrix::new(master_field.clone(), n_r, n_c);
    let (mp, mc) = commit(&pcs, &master_mat);
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let w_fp8_field: Vec<B> = w_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let wfp8_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&w_fp8_field, &point) };
    let pt2: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { point: pt2.clone(), value: eval_base_at_ext(&master_prime, &pt2) };

    let mut pt = Transcript::new(b"master-sgd");
    let (anchor, grad_w_claim, proof) = prove_master_weight_sgd_ext(
        &master_field, master_frac, &w_fp8, &grad_w, lr, n_vars, &wfp8_claim, &wprime_claim, &mut pt,
    );
    assert_eq!(anchor.value, eval_base_at_ext(&master_field, &anchor.point), "master anchor == committed master MLE");
    assert_eq!(grad_w_claim.value, eval_base_at_ext(&grad_w, &grad_w_claim.point), "grad_W claim == true MLE");

    let mut vt = Transcript::new(b"master-sgd");
    let (v_anchor, v_grad) =
        verify_master_weight_sgd_ext(master_frac, lr, n_vars, &wfp8_claim, &wprime_claim, &mut vt, &proof).expect("verifies");
    assert_eq!((v_anchor.point.clone(), v_anchor.value), (anchor.point.clone(), anchor.value));
    assert_eq!(v_grad.value, grad_w_claim.value);

    // master anchor opens against the committed master.
    let mut ot = Transcript::new(b"m");
    let (val, op) = pcs.open_ext(&mp, &v_anchor.point, &mut ot);
    assert_eq!(val, v_anchor.value);
    let mut avt = Transcript::new(b"m");
    assert!(pcs.verify_ext(&mc, &v_anchor.point, v_anchor.value, &op, n_vars, &mut avt), "master opens");

    // Tampered master' → the reconstructed master anchor no longer matches.
    let bad = EvalClaim { point: pt2, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"master-sgd");
    let broke = match verify_master_weight_sgd_ext(master_frac, lr, n_vars, &wfp8_claim, &bad, &mut vt2, &proof) {
        None => true,
        Some((a, _)) => a.value != eval_base_at_ext(&master_field, &a.point),
    };
    assert!(broke, "tampered master' must break the anchor");
}

/// #19 FUSED master tie: N fp8-view claims (proj/fwd) + the W' claim reduce
/// to master claims at THEIR OWN points with NO batch sumcheck at all --
/// one cast reveal (point-independent), one master-MLE evaluation per point,
/// and the linear SGD split. Every produced master claim matches the
/// committed master MLE (so a multi-point open serves them); grad_W
/// matches; a tampered fp8 claim or master' claim is rejected.
#[test]
fn master_weight_sgd_fused_verifies_and_rejects() {
    use crate::wide::{fixed_point_to_field, pow2};
    let (n_r, n_c) = (2usize, 1usize);
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let mut rng = test_rng();
    let master_frac = 20u32;
    let lr = pow2::<B>(-10);

    let mut master_field = vec![B::from(0u64); n];
    let mut w_fp8 = Vec::with_capacity(n);
    for i in 0..n {
        let sign = bool::rand(&mut rng);
        let mag = (u32::rand(&mut rng) % (1 << 18)) as u64;
        master_field[i] = fixed_point_to_field(sign, mag, master_frac);
        let real = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
        w_fp8.push(Fp8::quantize(real));
    }
    let grad_w: Vec<B> = rand_field(n, &mut rng);
    let master_prime: Vec<B> = (0..n).map(|i| master_field[i] - lr * grad_w[i]).collect();

    let w_fp8_field: Vec<B> = w_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let mkp = |rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> {
        (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
    };
    // Two independent fp8-view claims (proj + fwd stand-ins) + the W' claim.
    let (p1, p2, p3) = (mkp(&mut rng), mkp(&mut rng), mkp(&mut rng));
    let fp8_claims = [
        EvalClaim { point: p1.clone(), value: eval_base_at_ext(&w_fp8_field, &p1) },
        EvalClaim { point: p2.clone(), value: eval_base_at_ext(&w_fp8_field, &p2) },
    ];
    let wprime_claim = EvalClaim { point: p3.clone(), value: eval_base_at_ext(&master_prime, &p3) };

    let mut pt = Transcript::new(b"master-sgd-fused");
    let (master_claims, grad_w_claim, proof) = prove_master_weight_sgd_fused_ext(
        &master_field, master_frac, &w_fp8, &grad_w, lr, n_vars, &fp8_claims, &wprime_claim, &mut pt,
    );
    assert_eq!(master_claims.len(), 3, "one master claim per fp8 point + one from the SGD split");
    for c in &master_claims {
        assert_eq!(c.value, eval_base_at_ext(&master_field, &c.point), "master claim == committed master MLE");
    }
    assert_eq!(grad_w_claim.value, eval_base_at_ext(&grad_w, &grad_w_claim.point), "grad_W claim == true MLE");

    let mut vt = Transcript::new(b"master-sgd-fused");
    let (v_masters, v_grad) = verify_master_weight_sgd_fused_ext(
        master_frac, lr, n_vars, &fp8_claims, &wprime_claim, &mut vt, &proof,
    )
    .expect("honest fused master tie verifies");
    assert_eq!(v_masters.len(), master_claims.len());
    for (v, p) in v_masters.iter().zip(&master_claims) {
        assert_eq!((v.point.clone(), v.value), (p.point.clone(), p.value));
    }
    assert_eq!(v_grad.value, grad_w_claim.value);

    // Tampered fp8 claim: the revealed cast no longer matches → reject.
    let mut bad_fp8 = fp8_claims.clone();
    bad_fp8[0].value += crate::goldilocks::lift(B::from(1u64));
    let mut vt2 = Transcript::new(b"master-sgd-fused");
    assert!(
        verify_master_weight_sgd_fused_ext(master_frac, lr, n_vars, &bad_fp8, &wprime_claim, &mut vt2, &proof).is_none(),
        "tampered fp8 claim must reject"
    );

    // Tampered master': the SGD-split master claim no longer matches the MLE.
    let bad = EvalClaim { point: p3, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt3 = Transcript::new(b"master-sgd-fused");
    let broke = match verify_master_weight_sgd_fused_ext(master_frac, lr, n_vars, &fp8_claims, &bad, &mut vt3, &proof) {
        None => true,
        Some((ms, _)) => ms.iter().any(|c| c.value != eval_base_at_ext(&master_field, &c.point)),
    };
    assert!(broke, "tampered master' must break a master claim");
}

/// SGD update: a W'-claim reduces to a W-claim (opens committed W) + a
/// grad_W-claim; W' = W − lr·grad_W holds; tampered W' rejected at the anchor.
#[test]
fn sgd_update_verifies_and_rejects() {
    let (n_r, n_c) = (2usize, 3usize); // dm=4, V=8
    let (rows, cols) = (1usize << n_r, 1usize << n_c);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10); // lr = 2^-10

    let w: Vec<B> = rand_field(rows * cols, &mut rng);
    let grad_w: Vec<B> = rand_field(rows * cols, &mut rng);
    let wprime: Vec<B> = (0..rows * cols).map(|i| w[i] - lr * grad_w[i]).collect();
    let w_mat = Matrix::new(w.clone(), n_r, n_c);
    let (wp, wc) = commit(&pcs, &w_mat);

    let point: Vec<E> = (0..n_r + n_c).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&wprime, &point) };

    let mut pt = Transcript::new(b"sgd");
    let (w_claim, grad_w_claim, proof) = prove_sgd_update_ext(&grad_w, lr, &wprime_claim, &mut pt);
    // The reduced claims match the true MLEs.
    assert_eq!(w_claim.value, eval_base_at_ext(&w, &point), "W claim == committed W MLE");
    assert_eq!(grad_w_claim.value, eval_base_at_ext(&grad_w, &point));

    let mut vt = Transcript::new(b"sgd");
    let (w_v, gw_v) = verify_sgd_update_ext(lr, &wprime_claim, &mut vt, &proof);
    assert_eq!((w_v.point.clone(), w_v.value), (w_claim.point, w_claim.value));
    assert_eq!(gw_v.value, grad_w_claim.value);
    // W anchor opens.
    let mut ot = Transcript::new(b"sgd-w");
    let (val, op) = pcs.open_ext(&wp, &w_v.point, &mut ot);
    assert_eq!(val, w_v.value);
    let mut avt = Transcript::new(b"sgd-w");
    assert!(pcs.verify_ext(&wc, &w_v.point, w_v.value, &op, n_r + n_c, &mut avt), "W opens");

    // Tampered W' → the reduced W-claim no longer matches committed W.
    let bad = EvalClaim { point, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"sgd");
    let (w_bad, _) = verify_sgd_update_ext(lr, &bad, &mut vt2, &proof);
    assert_ne!(w_bad.value, eval_base_at_ext(&w, &w_bad.point), "tampered W' breaks the W anchor");
}

/// Batched (data-parallel) SGD update: W' = W − lr·Σ_b grad_b. The shared
/// W-claim opens the ONE committed master; each returned grad_b-claim matches
/// its own gradient MLE; B=1 reproduces `prove_sgd_update_ext`; a tampered W'
/// breaks the shared anchor.
#[test]
fn sgd_update_batched_verifies_and_rejects() {
    let (n_r, n_c) = (2usize, 3usize);
    let (rows, cols) = (1usize << n_r, 1usize << n_c);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    for batch in [1usize, 2, 4] {
        let w: Vec<B> = rand_field(rows * cols, &mut rng);
        let grads: Vec<Vec<B>> = (0..batch).map(|_| rand_field(rows * cols, &mut rng)).collect();
        // W' = W − lr·Σ_b grad_b (the batched update).
        let wprime: Vec<B> = (0..rows * cols)
            .map(|i| w[i] - lr * grads.iter().map(|g| g[i]).sum::<B>())
            .collect();
        let w_mat = Matrix::new(w.clone(), n_r, n_c);
        let (wp, wc) = commit(&pcs, &w_mat);

        let point: Vec<E> = (0..n_r + n_c).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let wprime_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&wprime, &point) };
        let grad_refs: Vec<&[B]> = grads.iter().map(|g| g.as_slice()).collect();

        let mut pt = Transcript::new(b"sgd-batched");
        let (w_claim, grad_claims, proof) = prove_sgd_update_batched_ext(&grad_refs, lr, &wprime_claim, &mut pt);
        assert_eq!(w_claim.value, eval_base_at_ext(&w, &point), "shared W claim == committed W MLE");
        assert_eq!(grad_claims.len(), batch);
        for (b, gc) in grad_claims.iter().enumerate() {
            assert_eq!(gc.value, eval_base_at_ext(&grads[b], &point), "grad_b claim == grad_b MLE");
        }

        let mut vt = Transcript::new(b"sgd-batched");
        let (w_v, gw_v) = verify_sgd_update_batched_ext(batch, lr, &wprime_claim, &mut vt, &proof).expect("verify");
        assert_eq!(w_v.value, w_claim.value);
        for (b, gc) in gw_v.iter().enumerate() {
            assert_eq!(gc.value, grad_claims[b].value);
        }
        // Shared W anchor opens.
        let mut ot = Transcript::new(b"sgd-batched-w");
        let (val, op) = pcs.open_ext(&wp, &w_v.point, &mut ot);
        assert_eq!(val, w_v.value);
        let mut avt = Transcript::new(b"sgd-batched-w");
        assert!(pcs.verify_ext(&wc, &w_v.point, w_v.value, &op, n_r + n_c, &mut avt), "W opens");

        // Tampered W' → the reduced W-claim no longer matches committed W.
        let bad = EvalClaim { point: point.clone(), value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
        let mut vt2 = Transcript::new(b"sgd-batched");
        let (w_bad, _) = verify_sgd_update_batched_ext(batch, lr, &bad, &mut vt2, &proof).unwrap();
        assert_ne!(w_bad.value, eval_base_at_ext(&w, &w_bad.point), "tampered W' breaks the shared anchor");
    }

    // B=1 reproduces the single-sequence update exactly (same transcript).
    let w: Vec<B> = rand_field(rows * cols, &mut rng);
    let grad_w: Vec<B> = rand_field(rows * cols, &mut rng);
    let wprime: Vec<B> = (0..rows * cols).map(|i| w[i] - lr * grad_w[i]).collect();
    let point: Vec<E> = (0..n_r + n_c).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_val = eval_base_at_ext(&wprime, &point);
    let wprime_claim = EvalClaim { point, value: wprime_val };
    let mut ta = Transcript::new(b"eq");
    let (w_a, _, _) = prove_sgd_update_ext(&grad_w, lr, &wprime_claim, &mut ta);
    let mut tb = Transcript::new(b"eq");
    let (w_b, gb, _) = prove_sgd_update_batched_ext(&[grad_w.as_slice()], lr, &wprime_claim, &mut tb);
    assert_eq!(w_a.value, w_b.value, "B=1 shared W-claim == single-seq");
    assert_eq!(gb.len(), 1);
}

/// Backward matmul: grad_W = xᵀ·grad_logits reduces to (x-claim, grad_logits-
/// claim); x-claim opens committed x; grad_logits-claim matches; tamper rejected.
#[test]
fn backward_matmul_verifies_and_rejects() {
    let (n_s, n_m, n_v) = (2usize, 2usize, 3usize); // S=4, dm=4, V=8
    let (s, dm, v) = (1usize << n_s, 1usize << n_m, 1usize << n_v);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x: Vec<B> = rand_field(s * dm, &mut rng);
    let gl: Vec<B> = rand_field(s * v, &mut rng);
    let x_mat = Matrix::new(x.clone(), n_s, n_m);
    let xt = Matrix::new(transpose_evals(&x, n_s, n_m), n_m, n_s);
    let gl_mat = Matrix::new(gl.clone(), n_s, n_v);
    let grad_w = matmul(&xt, &gl_mat); // dm×V
    let (xp, xc) = commit(&pcs, &x_mat);

    let point: Vec<E> = (0..n_m + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_w_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_w.evals, &point) };

    let mut pt = Transcript::new(b"bwd");
    let (x_claim, gl_claim, proof) = prove_backward_matmul_ext(&xt, &gl_mat, n_s, &grad_w_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x, &x_claim.point), "x claim == committed x MLE");
    assert_eq!(gl_claim.value, eval_base_at_ext(&gl, &gl_claim.point), "grad_logits claim == true MLE");

    let mut vt = Transcript::new(b"bwd");
    let (x_v, gl_v) = verify_backward_matmul_ext(n_m, n_s, n_v, &grad_w_claim, &mut vt, &proof).expect("verifies");
    assert_eq!((x_v.point.clone(), x_v.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!(gl_v.value, gl_claim.value);
    let mut ot = Transcript::new(b"bwd-x");
    let (val, op) = pcs.open_ext(&xp, &x_v.point, &mut ot);
    assert_eq!(val, x_v.value);
    let mut avt = Transcript::new(b"bwd-x");
    assert!(pcs.verify_ext(&xc, &x_v.point, x_v.value, &op, n_s + n_m, &mut avt), "x opens");

    // Tampered grad_W claim → matmul product check fails.
    let bad = EvalClaim { point, value: grad_w_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"bwd");
    let out = verify_backward_matmul_ext(n_m, n_s, n_v, &bad, &mut vt2, &proof);
    // Either rejected in verify, or the x anchor no longer matches.
    let broke = match out {
        None => true,
        Some((xb, _)) => xb.value != eval_base_at_ext(&x, &xb.point),
    };
    assert!(broke, "tampered grad_W must break the reduction");
}

/// Backward input matmul: grad_in = grad_out·Wᵀ reduces to a grad_out-claim
/// and opens the committed W; matches the true MLEs; tampered grad_in rejected.
#[test]
fn backward_input_matmul_verifies_and_rejects() {
    let (n_s, n_v, n_m) = (2usize, 3usize, 2usize); // S=4, V=8, dm=4
    let (s, v, dm) = (1usize << n_s, 1usize << n_v, 1usize << n_m);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let grad_out: Vec<B> = rand_field(s * v, &mut rng);
    let w: Vec<B> = rand_field(dm * v, &mut rng);
    let go_mat = Matrix::new(grad_out.clone(), n_s, n_v);
    let w_mat = Matrix::new(w.clone(), n_m, n_v);
    // grad_in[i,k] = Σ_j grad_out[i,j]·W[k,j] (S×dm), row-major [row=S, col=dm].
    let mut grad_in = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_in[i * dm + k] = (0..v).map(|j| grad_out[i * v + j] * w[k * v + j]).sum();
        }
    }
    let (wp, wc) = commit(&pcs, &w_mat);

    // grad_in claim point in [dm cols ++ S rows] layout.
    let point: Vec<E> = (0..n_m + n_s).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gi_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_in, &point) };

    let mut pt = Transcript::new(b"bwd-in");
    let (go_claim, proof) = prove_backward_input_matmul_ext(&pcs, &go_mat, &w_mat, &wp, &gi_claim, &mut pt);
    assert_eq!(go_claim.value, eval_base_at_ext(&grad_out, &go_claim.point), "grad_out claim == true MLE");

    let mut vt = Transcript::new(b"bwd-in");
    let go_v = verify_backward_input_matmul_ext(&pcs, n_s, n_v, n_m, &wc, &gi_claim, &mut vt, &proof).expect("verifies");
    assert_eq!((go_v.point.clone(), go_v.value), (go_claim.point.clone(), go_claim.value));

    // Tampered grad_in → sum-check discharge fails (or the W open mismatches).
    let bad = EvalClaim { point, value: gi_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"bwd-in");
    let broke = match verify_backward_input_matmul_ext(&pcs, n_s, n_v, n_m, &wc, &bad, &mut vt2, &proof) {
        None => true,
        Some(gb) => gb.value != eval_base_at_ext(&grad_out, &gb.point),
    };
    assert!(broke, "tampered grad_in must break the reduction");
}

/// Fused (head-sliced) backward input matmul: grad_in = grad_out·W_hᵀ where
/// W_h is head h's slice of a FUSED commitment; reduces to a grad_out-claim and
/// opens the head slice; matches the true MLEs; tampered grad_in rejected. This
/// is the gradient-side primitive GQA needs (n_head_vars > 0).
#[test]
fn backward_input_matmul_fused_verifies_and_rejects() {
    let (n_s, n_v, n_m) = (2usize, 3usize, 2usize); // S=4, V=8, dm=4
    let (s, v, dm) = (1usize << n_s, 1usize << n_v, 1usize << n_m);
    let (n_heads, n_head_vars) = (2usize, 1usize);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Two heads' W (dm×V), fused (head index in the HIGH bits).
    let ws: Vec<Vec<B>> = (0..n_heads).map(|_| rand_field(dm * v, &mut rng)).collect();
    let fused_evals: Vec<B> = ws.iter().flatten().copied().collect();
    let (fp, fc) = MultilinearPcs::<B>::commit(&pcs, &fused_evals, n_head_vars + n_m + n_v);

    let h = 1usize; // exercise the SECOND head's slice
    let w = &ws[h];
    let w_mat = Matrix::new(w.clone(), n_m, n_v);
    let grad_out: Vec<B> = rand_field(s * v, &mut rng);
    let go_mat = Matrix::new(grad_out.clone(), n_s, n_v);
    let mut grad_in = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_in[i * dm + k] = (0..v).map(|j| grad_out[i * v + j] * w[k * v + j]).sum();
        }
    }
    let head_prefix: Vec<E> = (0..n_head_vars)
        .map(|i| if (h >> i) & 1 == 1 { crate::goldilocks::lift(B::from(1u64)) } else { crate::goldilocks::lift(B::from(0u64)) })
        .collect();

    let point: Vec<E> = (0..n_m + n_s).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gi_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_in, &point) };

    let mut pt = Transcript::new(b"bwd-in-fused");
    let (go_claim, proof) =
        prove_backward_input_matmul_fused_ext(&pcs, &go_mat, &w_mat, &fp, &head_prefix, &gi_claim, &mut pt);
    assert_eq!(go_claim.value, eval_base_at_ext(&grad_out, &go_claim.point), "grad_out claim == true MLE");

    let mut vt = Transcript::new(b"bwd-in-fused");
    let go_v = verify_backward_input_matmul_fused_ext(&pcs, n_s, n_v, n_m, &fc, &head_prefix, &gi_claim, &mut vt, &proof)
        .expect("verifies");
    assert_eq!((go_v.point.clone(), go_v.value), (go_claim.point.clone(), go_claim.value));

    // Tampered grad_in → sum-check discharge / head-slice open fails.
    let bad = EvalClaim { point, value: gi_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"bwd-in-fused");
    let broke = match verify_backward_input_matmul_fused_ext(&pcs, n_s, n_v, n_m, &fc, &head_prefix, &bad, &mut vt2, &proof) {
        None => true,
        Some(gb) => gb.value != eval_base_at_ext(&grad_out, &gb.point),
    };
    assert!(broke, "tampered grad_in must break the fused reduction");

    // Opening the WRONG head slice (head 0) must fail: b_final is head 1's
    // restricted weight, so the fused open at head 0's point mismatches.
    let wrong: Vec<E> = vec![crate::goldilocks::lift(B::from(0u64)); n_head_vars];
    let mut vt3 = Transcript::new(b"bwd-in-fused");
    assert!(
        verify_backward_input_matmul_fused_ext(&pcs, n_s, n_v, n_m, &fc, &wrong, &gi_claim, &mut vt3, &proof).is_none(),
        "wrong head slice must not verify head 1's reduction"
    );
}

/// CE gradient: grad_logits = softmax(logits) − onehot reduces to a logits
/// claim (via ÷Σexp requant + wide-exp), matching the true logits MLE; a
/// tampered grad_logits claim is rejected.
#[test]
fn ce_grad_verifies_and_rejects() {
    use crate::attention::AttentionConfig;
    use crate::wide::{fixed_point_to_field, pow2 as fpow2};
    let (n_s, n_v) = (1usize, 3usize); // S=2 rows, V=8
    let (s, v) = (1usize << n_s, 1usize << n_v);
    let _pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let exp_cfg = AttentionConfig::with_causal(n_s, 2, false).exp_cfg;
    let tables = WideExpTables::<B>::new(exp_cfg);
    let fb = exp_cfg.frac_bits;
    let softmax_frac = 20u32;

    // logits (S×V) at frac fb, small integers.
    let logits_int: Vec<i64> = (0..s * v).map(|_| (i64::from(u16::rand(&mut rng) % 512)) - 256).collect();
    let logits: Vec<B> = logits_int.iter().map(|&z| fixed_point_to_field::<B>(z < 0, z.unsigned_abs(), fb)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();

    // exp / Σexp / softmax / grad_logits, all consistent with the requant.
    let mut exp_int = vec![0i128; s * v];
    let mut sum_exp_int = vec![0u128; s];
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&logits[i * v..(i + 1) * v], &exp_cfg);
        for j in 0..v {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * v + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    // Unlike the LM-head fixtures, these logits are BUILT at `exp_cfg.frac_bits`,
    // so the declared frac is correct by construction — but keep the same
    // anti-degeneracy guard so a future edit cannot quietly turn this into a
    // proof about a point mass.
    crate::stark::model::backward_ext::assert_softmax_nondegenerate(&exp_int, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = fpow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let softmax = B::from(q as u64) * inv; // softmax ∈ [0,1] ≥ 0
            let onehot = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = softmax - onehot;
        }
    }
    let _onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();

    let point: Vec<E> = (0..n_s + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gl_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_logits, &point) };

    let mut pt = Transcript::new(b"ce");
    let (logits_claim, proof) =
        prove_ce_grad_ext(&gl_claim, &target, &logits, &exp_int, &sum_exp_int, &sum_exp_field, softmax_frac, &tables, n_s, n_v, &mut pt);
    assert_eq!(logits_claim.value, eval_base_at_ext(&logits, &logits_claim.point), "logits claim == true MLE");

    let mut vt = Transcript::new(b"ce");
    let out = verify_ce_grad_ext(&target, &sum_exp_int, &sum_exp_field, softmax_frac, &tables, n_s, n_v, &gl_claim, &mut vt, &proof)
        .expect("honest CE-grad verifies");
    assert_eq!(out.value, logits_claim.value);

    let bad = EvalClaim { point, value: gl_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"ce");
    let out2 = verify_ce_grad_ext(&target, &sum_exp_int, &sum_exp_field, softmax_frac, &tables, n_s, n_v, &bad, &mut vt2, &proof);
    let broke = match out2 {
        None => true,
        Some(l) => l.value != eval_base_at_ext(&logits, &l.point),
    };
    assert!(broke, "tampered grad_logits must break the reduction");

    // GATE (the executed attack): the CE softmax NORMALIZER must be bound.
    //
    // `sum_exp_field` is a public parameter, and the requant reconstructs its
    // numerator exactly for ANY D > 0 — so before the Σexp tie, a prover could
    // hand the verifier any denominator it liked. The executed forgery used
    // D = 2^61 in place of the true Σexp: it was ACCEPTED, the emitted logits
    // claim was still the TRUE logits' MLE (so the committed-unembedding chain
    // below it verified happily), and the proven grad_logits came out as
    // exactly −onehot — every softmax probability forced to zero. Since
    // verify_ce_grad_ext sits on the whole-model SGD path, that is an
    // arbitrary-gradient forgery for proven TRAINING.
    //
    // Prove AND verify with the forged denominator, so the requant is
    // internally self-consistent and the Σexp binding is the only thing that
    // can reject it.
    // The forgery must be SELF-CONSISTENT, or it rejects for the wrong reason:
    // the prover is claiming a different (wrong) gradient that genuinely
    // follows from the wrong denominator. With D = 2^61 and exp ~ 2^30 every
    // q rounds to 0, so the forged gradient is exactly −onehot.
    let forged_int: Vec<u128> = sum_exp_int.iter().map(|_| 1u128 << 61).collect();
    let forged_field: Vec<B> = forged_int.iter().map(|&d| B::from(d as u64)).collect();
    let mut forged_gl = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = forged_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            forged_gl[i * v + j] = B::from(q as u64) * inv - oh;
        }
    }
    let fpoint: Vec<E> =
        (0..n_s + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let fval = eval_base_at_ext(&forged_gl, &fpoint);
    let fgl_claim = EvalClaim { point: fpoint, value: fval };
    let mut ft = Transcript::new(b"ce");
    let (_lc, fproof) = prove_ce_grad_ext(
        &fgl_claim, &target, &logits, &exp_int, &forged_int, &forged_field, softmax_frac,
        &tables, n_s, n_v, &mut ft,
    );
    let mut fvt = Transcript::new(b"ce");
    assert!(
        verify_ce_grad_ext(
            &target, &forged_int, &forged_field, softmax_frac, &tables, n_s, n_v, &fgl_claim,
            &mut fvt, &fproof,
        )
        .is_none(),
        "a softmax denominator that is not Σexp must reject — otherwise proven \
         training accepts an arbitrary gradient (here: every probability forced \
         to zero, grad_logits = −onehot)"
    );

    // GATE (VERIFIER-BOUNDARY finding #1, AT THE PRIMITIVE): a CE gradient
    // proven against targets that are NOT the verifier's public token ids is
    // refused — and the derived-onehot equality is the only thing refusing it.
    //
    // This is the pre-fix hole in miniature. `onehot` used to be a free
    // `&[B]` parameter and the only check on it compared it to
    // `proof.onehot_at` — a value from the same prover. So a prover could
    // take the loss against any labels it liked; the composition gate
    // `resident::model::train_sound::tests::a_step_trained_on_targets_that_are_not_the_declared_tokens_rejects`
    // executed that at whole-model scale (ACCEPTED, before the fix).
    //
    // Here the prover derives from `evil` and the verifier from `target`,
    // which is exactly the shape a prover-supplied indicator produced. The
    // proof is internally self-consistent — its `grad_logits`, its `onehot_at`
    // and its transcript all agree with `evil` — so the requant and wide-exp
    // clauses have nothing to object to.
    //
    // MUTATION (executed 2026-08-04): delete the `public_onehot_eval(...) !=
    // proof.onehot_at` clause in `verify_ce_grad_ext` -> this assertion FAILS
    // (the forgery verifies). The clause is load-bearing here in a way it is
    // NOT at the composition (see that gate's own mutation note).
    let evil: Vec<usize> = target.iter().map(|&t| (t + 1) % v).collect();
    assert_ne!(evil, target, "the proven and declared targets must differ");
    let mut evil_gl = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let oh = if j == evil[i] { B::from(1u64) } else { B::from(0u64) };
            evil_gl[i * v + j] = B::from(q as u64) * inv - oh;
        }
    }
    let epoint: Vec<E> =
        (0..n_s + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let egl_claim =
        EvalClaim { value: eval_base_at_ext(&evil_gl, &epoint), point: epoint };
    let mut et = Transcript::new(b"ce");
    let (_elc, eproof) = prove_ce_grad_ext(
        &egl_claim, &evil, &logits, &exp_int, &sum_exp_int, &sum_exp_field, softmax_frac,
        &tables, n_s, n_v, &mut et,
    );
    // Differential FIRST: the same proof against the targets it was actually
    // taken over verifies, so the rejection below is the targets and nothing
    // incidental.
    let mut evt_own = Transcript::new(b"ce");
    assert!(
        verify_ce_grad_ext(
            &evil, &sum_exp_int, &sum_exp_field, softmax_frac, &tables, n_s, n_v, &egl_claim,
            &mut evt_own, &eproof,
        )
        .is_some(),
        "differential — the forged proof verifies against ITS OWN targets"
    );
    let mut evt = Transcript::new(b"ce");
    assert!(
        verify_ce_grad_ext(
            &target, &sum_exp_int, &sum_exp_field, softmax_frac, &tables, n_s, n_v, &egl_claim,
            &mut evt, &eproof,
        )
        .is_none(),
        "a CE gradient taken against targets that are not the PUBLIC token ids must reject \
         (declared {target:?}, proven {evil:?}) — otherwise the prover picks its own \
         training labels"
    );
}

/// d-SiLU: grad_gate = grad_silu ⊙ silu'(gate) reduces to (grad_silu-claim,
/// gate-claim); both match the true MLEs; tampered grad_gate rejected.
#[test]
fn dsilu_verifies_and_rejects() {
    use crate::lookup::Table;
    use ark_ff::PrimeField;
    let n_vars = 4usize; // 16 gate elements (1×16)
    let n = 1usize << n_vars;
    let pcs = LigeroPcs { queries: 40 };
    let _ = &pcs;
    let mut rng = test_rng();

    let gate_bf16: Vec<Bf16> = (0..n).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 6.0)).collect();
    let gate_field: Vec<B> = gate_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let sp_bf16: Vec<Bf16> = gate_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
    let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), 0, n_vars);
    // derivative table: sorted-unique gate → silu'(gate).
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let table = Table {
        inputs: idx.iter().map(|&i| gate_field[i]).collect(),
        outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect(),
    };
    let grad_silu: Vec<B> = (0..n).map(|_| B::from((u16::rand(&mut rng) % 200) as u64) - B::from(100u64)).collect();
    let grad_silu_mat = Matrix::new(grad_silu.clone(), 0, n_vars);
    let grad_gate: Vec<B> = (0..n).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();

    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gg_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_gate, &point) };

    let mut pt = Transcript::new(b"dsilu");
    let (gs_claim, gate_claim, proof) = prove_dsilu_ext(&grad_silu_mat, &silu_prime, &gate_field, &table, n_vars, &gg_claim, &mut pt);
    assert_eq!(gs_claim.value, eval_base_at_ext(&grad_silu, &gs_claim.point), "grad_silu claim");
    assert_eq!(gate_claim.value, eval_base_at_ext(&gate_field, &gate_claim.point), "gate claim");

    let mut vt = Transcript::new(b"dsilu");
    let (gs_v, g_v) = verify_dsilu_ext(n_vars, &table, &crate::stark::mlp::backward_ext::faithful_silu_prime_spec, &gg_claim, &mut vt, &proof).expect("dsilu verifies");
    assert_eq!(gs_v.value, gs_claim.value);
    assert_eq!(g_v.value, gate_claim.value);

    let bad = EvalClaim { point, value: gg_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"dsilu");
    let broke = match verify_dsilu_ext(n_vars, &table, &crate::stark::mlp::backward_ext::faithful_silu_prime_spec, &bad, &mut vt2, &proof) {
        None => true,
        Some((_, gb)) => gb.value != eval_base_at_ext(&gate_field, &gb.point),
    };
    assert!(broke, "tampered grad_gate must break the reduction");
}

/// **FINDING #5, EXECUTED AT THE PRIMITIVE — then closed.**
///
/// `verify_dsilu_ext` forwarded its `table_deriv` to
/// `stark::attn::ext::verify_lookup_chained_ext`, the delegate marked "UNSOUND
/// FOR A PROVER-SUPPLIED TABLE". The recorded attack (2026-07-26) was run
/// against a whole backward spine: an all-zero "silu-derivative" table
/// verifies and `grad_Wgate` comes out identically zero — a proven SGD step
/// in which the gate weight silently does not move. Every caller patched it
/// with `bind_activation_tables`; the primitive did not, so one forgetful new
/// caller reopened it.
///
/// This is the same attack in ONE call, so the before/after is unambiguous.
/// MEASURED 2026-08-04, by reverting the primitive's body to the pre-fix
/// `verify_lookup_chained_ext`:
///
/// ```text
/// BEFORE (no spec parameter):  all-zero silu' table -> Some(..)   ACCEPTED
/// AFTER  (spec mandatory):     all-zero silu' table -> None       refused
/// ```
#[test]
fn an_all_zero_silu_derivative_table_is_refused_by_the_primitive() {
    use ark_ff::PrimeField as _;
    use crate::lookup::Table;
    let n_vars = 4usize;
    let n = 1usize << n_vars;
    let gate_bf16: Vec<Bf16> =
        (0..n).map(|i| Bf16::quantize((i as f64 - 8.0) / 4.0)).collect();
    let gate_field: Vec<B> = gate_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let spec: crate::stark::attn::ext::TableSpec<'_> =
        &crate::stark::mlp::backward_ext::faithful_silu_prime_spec;

    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let inputs: Vec<B> = idx.iter().map(|&i| gate_field[i]).collect();

    let run = |outputs: Vec<B>, sp: Vec<B>| {
        let table = Table { inputs: inputs.clone(), outputs };
        let sp_mat = Matrix::new(sp.clone(), 0, n_vars);
        let grad_silu: Vec<B> = (0..n).map(|i| B::from((i + 1) as u64)).collect();
        let grad_silu_mat = Matrix::new(grad_silu.clone(), 0, n_vars);
        let grad_gate: Vec<B> = (0..n).map(|i| grad_silu[i] * sp[i]).collect();
        let point: Vec<E> =
            (0..n_vars).map(|k| crate::test_ext::ext(B::from(7u64 + k as u64), B::from(11u64))).collect();
        let gg = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_gate, &point) };
        let mut pt = Transcript::new(b"dsilu-a5");
        let (_, _, proof) = prove_dsilu_ext(
            &grad_silu_mat, &sp_mat, &gate_field, &table, n_vars, &gg, &mut pt,
        );
        let mut vt = Transcript::new(b"dsilu-a5");
        (
            verify_dsilu_ext(n_vars, &table, spec, &gg, &mut vt, &proof).is_some(),
            grad_gate.iter().all(|v| *v == B::from(0u64)),
        )
    };

    // CONTROL: the honest derivative table verifies.
    let honest_out: Vec<B> = inputs.iter().map(|v| spec(*v)).collect();
    let honest_sp: Vec<B> = gate_field.iter().map(|v| spec(*v)).collect();
    let (ok, all_zero) = run(honest_out, honest_sp);
    assert!(ok, "the honest silu-derivative table must verify");
    assert!(!all_zero, "control: the honest grad_gate is not identically zero");

    // THE FORGERY: silu'(.) == 0 everywhere.
    let (ok, all_zero) = run(vec![B::from(0u64); inputs.len()], vec![B::from(0u64); n]);
    assert!(all_zero, "the forged run really does produce grad_gate == 0");
    assert!(
        !ok,
        "an all-zero `silu-derivative` table VERIFIED. That is a proven SGD step whose \
         gate weight does not move — `archive:verifier-boundary` finding #5. The `spec` \
         parameter is what refuses it; if this assertion fires, the primitive stopped \
         checking it again."
    );
}

/// d-RMSNorm: a grad_x-claim (multi-row) reduces to (grad_n-claim, x-claim);
/// both match the true MLEs; a tampered grad_x breaks the reduction.
#[test]
fn drmsnorm_matrix_verifies_and_rejects() {
    use crate::stark::norm::RmsNormParams;
    let mut rng = test_rng();
    let (n_row_vars, n_col) = (1usize, 3usize); // 2 rows × 8 cols
    let p = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    let fld = |v: i64| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
    let inv2 = pow2::<B>(-(p.in_frac as i32));
    let x_int: Vec<i64> = (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let x_evals: Vec<B> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();
    // grad_n (grad w.r.t. the RMSNorm output) at frac gn_frac.
    let gn_frac = 12u32;
    let inv_gn = pow2::<B>(-(gn_frac as i32));
    let gn_int: Vec<i64> = (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 200)) - 100).collect();
    let grad_n: Vec<B> = gn_int.iter().map(|&v| fld(v) * inv_gn).collect();

    // grad_x = r·grad_n − (r³/N)·dot·x per row, with the prover's own rsqrt.
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));
    let mut grad_x = vec![B::from(0u64); rows * cols];
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, p.r_frac);
        let dot: B = (0..cols).map(|c| grad_n[r * cols + c] * x_evals[r * cols + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..cols {
            grad_x[r * cols + c] = rf * grad_n[r * cols + c] - cr * x_evals[r * cols + c];
        }
    }
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gx_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let mut pt = Transcript::new(b"drmsnorm");
    let (gn_claim, x_claim, proof) =
        prove_drmsnorm_matrix_chained_ext(&grad_n, &x_evals, &x_real, &p, n_row_vars, &gx_claim, &mut pt);
    assert_eq!(gn_claim.value, eval_base_at_ext(&grad_n, &gn_claim.point), "grad_n claim == true MLE");
    assert_eq!(x_claim.value, eval_base_at_ext(&x_evals, &x_claim.point), "x claim == true MLE");

    let mut vt = Transcript::new(b"drmsnorm");
    let (gn_v, x_v) =
        verify_drmsnorm_matrix_chained_ext(&p, n_row_vars, &gx_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((gn_v.point.clone(), gn_v.value), (gn_claim.point, gn_claim.value));
    assert_eq!((x_v.point.clone(), x_v.value), (x_claim.point, x_claim.value));

    let bad = EvalClaim { point, value: gx_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"drmsnorm");
    let broke = match verify_drmsnorm_matrix_chained_ext(&p, n_row_vars, &bad, &mut vt2, &proof) {
        None => true,
        Some((_, xb)) => xb.value != eval_base_at_ext(&x_evals, &xb.point),
    };
    assert!(broke, "tampered grad_x must break the reduction");
}

/// A LYING d-RMSNorm prover: byte-for-byte `prove_drmsnorm_matrix_chained_ext`
/// except that every row's rsqrt is forced to `r = 1.0`, unrelated to
/// `rsqrt(s)`.
///
/// It used to ALSO forge the rsqrt residual certificate (an arbitrary
/// `residual_frac_bits`, plus the fact that over Goldilocks every field
/// element's canonical representative fits in a u64, so `residual_magnitude`
/// could encode ANY residual). That certificate no longer exists — the
/// verifier recomputes the residual from `r_magnitude` and `sum_sq` in u128 —
/// so the lie is now exactly one number wide, and the gate below is a gate on
/// `check_rsqrt_approx`'s recomputation rather than on its cross-check of a
/// reveal.
///
/// Everything else is internally self-consistent — the sum-checks, the
/// batchings and the two emitted claims are all honest, so ONLY the rsqrt
/// certificate check can catch it. That is what makes the forgery invisible
/// to composition: the emitted grad_n/x claims equal the TRUE MLEs, so no
/// surrounding reduction notices, yet the discharged `grad_x` is not the VJP.
#[allow(clippy::too_many_arguments)]
fn lying_prove_drmsnorm(
    grad_n_evals: &[B],
    x_evals: &[B],
    p: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, DrmsNormMatrixProofExt) {
    use crate::sumcheck_ext::{prove3_ext, prove_ext};
    let n_col = p.n_col;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));

    let (mut sum_sq, mut r_mag, mut r_field) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let _s_field = ss * inv_n + eps_field;
        // The lie: r := 1.0, unrelated to rsqrt(s).
        let rm = 1u64 << p.r_frac;
        let rf: B = crate::wide::fixed_point_to_field(false, rm, p.r_frac);
        sum_sq.push(ss);
        r_mag.push(rm);
        r_field.push(rf);
    }
    let dot: Vec<B> = (0..rows)
        .map(|r| (0..cols).map(|c| grad_n_evals[r * cols + c] * x_evals[r * cols + c]).sum())
        .collect();
    let c_r: Vec<B> = (0..rows).map(|r| r_field[r] * r_field[r] * r_field[r] * inv_n * dot[r]).collect();

    transcript.absorb_field_elements(&sum_sq);
    transcript.absorb_field_elements(&r_field);
    transcript.absorb_field_elements(&dot);

    let eq_rho = eq_ext(&grad_x_claim.point);
    let gnf: Vec<E> = grad_n_evals.iter().map(|&v| lift(v)).collect();
    let xf: Vec<E> = x_evals.iter().map(|&v| lift(v)).collect();
    let w1: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(r_field[i / cols])).collect();
    let t1: E = (0..rows * cols).map(|i| w1[i] * gnf[i]).sum();
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&t1));

    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_a = eq_ext(&tau_a);
    let a_ss: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    let (_s_ss, sumsq3, pt_ss, _a_f, x_final_ss, _x_f2) = prove3_ext(&a_ss, &xf, &xf, transcript);
    let x_claim_ss = EvalClaim { point: pt_ss, value: x_final_ss };

    let tau_d: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_d = eq_ext(&tau_d);
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau_d[i / cols]).collect();
    let (_s_dot, dot3, pt_dot, _a_f2, gn_final_dot, x_final_dot) = prove3_ext(&a_dot, &gnf, &xf, transcript);
    let gn_claim_dot = EvalClaim { point: pt_dot.clone(), value: gn_final_dot };
    let x_claim_dot = EvalClaim { point: pt_dot, value: x_final_dot };

    let (_s_t1, t1_sumcheck, pt_t1, _w1_f, gn_final_t1) = prove_ext(&w1, &gnf, transcript);
    let gn_claim_t1 = EvalClaim { point: pt_t1, value: gn_final_t1 };

    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(c_r[i / cols])).collect();
    let (_s_t2, t2_sumcheck, pt_t2, _w2_f, x_final_t2) = prove_ext(&w2, &xf, transcript);
    let x_claim_t2 = EvalClaim { point: pt_t2, value: x_final_t2 };

    // Mirrors the real prover's FUSED claim plumbing (one walk, two instances)
    // — a lying-prover twin that used the old two-walk shape would be rejected
    // for the wrong reason and stop testing the lie it was written for.
    let gn_claims = [gn_claim_t1, gn_claim_dot];
    let x_claims = [x_claim_ss, x_claim_dot, x_claim_t2];
    let (out, gnx_batch) =
        prove_batch_n_multi_ext(&[grad_n_evals, x_evals], n_vars, &[&gn_claims, &x_claims], transcript);
    let (gn_claim, x_claim) = (out[0].clone(), out[1].clone());
    (
        gn_claim,
        x_claim,
        DrmsNormMatrixProofExt {
            sum_sq, r_magnitude: r_mag, dot, t1, sumsq3, x_final_ss, dot3, gn_final_dot, x_final_dot,
            t1_sumcheck, gn_final_t1, t2_sumcheck, x_final_t2, gnx_batch,
        },
    )
}

/// GATE (soundness, A2): the forged-rsqrt d-RMSNorm proof above must be
/// REJECTED. Before the fix it verified, discharging a `grad_x` that is not
/// the true VJP while emitting honest grad_n/x claims.
#[test]
fn drmsnorm_rejects_a_forged_rsqrt_certificate() {
    use crate::stark::norm::RmsNormParams;
    let mut rng = test_rng();
    let (n_row_vars, n_col) = (2usize, 3usize); // 4 rows × 8 cols
    let p = RmsNormParams { n_col, in_frac: 9, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    let fld = |v: i64| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
    let inv2 = pow2::<B>(-(p.in_frac as i32));
    let x_int: Vec<i64> = (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 400)) - 200).collect();
    let x_evals: Vec<B> = x_int.iter().map(|&v| fld(v) * inv2).collect();
    let x_real: Vec<f64> = x_int.iter().map(|&v| v as f64 / 2f64.powi(p.in_frac as i32)).collect();
    let gn_frac = 12u32;
    let inv_gn = pow2::<B>(-(gn_frac as i32));
    let gn_int: Vec<i64> = (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng) % 200)) - 100).collect();
    let grad_n: Vec<B> = gn_int.iter().map(|&v| fld(v) * inv_gn).collect();

    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));
    // The TRUE VJP, and the forged one the lying prover discharges (r := 1).
    let mut grad_x_true = vec![B::from(0u64); rows * cols];
    let mut grad_x_forged = vec![B::from(0u64); rows * cols];
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real =
            rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, p.r_frac);
        let lie: B = crate::wide::fixed_point_to_field(false, 1u64 << p.r_frac, p.r_frac);
        let dot: B = (0..cols).map(|c| grad_n[r * cols + c] * x_evals[r * cols + c]).sum();
        for c in 0..cols {
            let (i, cr) = (r * cols + c, rf * rf * rf * inv_n * dot);
            grad_x_true[i] = rf * grad_n[i] - cr * x_evals[i];
            let cl = lie * lie * lie * inv_n * dot;
            grad_x_forged[i] = lie * grad_n[i] - cl * x_evals[i];
        }
    }
    let differs = (0..rows * cols).filter(|&i| grad_x_true[i] != grad_x_forged[i]).count();
    assert_eq!(differs, rows * cols, "the forged grad_x must differ everywhere");

    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gx_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x_forged, &point) };

    let mut pt = Transcript::new(b"drmsnorm-forge");
    let (gn_claim, x_claim, proof) =
        lying_prove_drmsnorm(&grad_n, &x_evals, &p, n_row_vars, &gx_claim, &mut pt);
    // The lying prover is internally consistent: its emitted claims are the
    // TRUE MLEs, so no surrounding reduction could ever notice.
    assert_eq!(gn_claim.value, eval_base_at_ext(&grad_n, &gn_claim.point));
    assert_eq!(x_claim.value, eval_base_at_ext(&x_evals, &x_claim.point));

    let mut vt = Transcript::new(b"drmsnorm-forge");
    assert!(
        verify_drmsnorm_matrix_chained_ext(&p, n_row_vars, &gx_claim, &mut vt, &proof).is_none(),
        "FORGED d-RMSNorm (r = 1.0, forged rsqrt certificate) VERIFIES"
    );
}

/// Finding 4 (liveness): a malformed proof must return `None`, not panic.
/// The per-row vectors were indexed without a length guard. (The original
/// finding was about `residual_sign`/`residual_magnitude`/`residual_frac_bits`;
/// those are gone, so the guard is exercised through `r_magnitude`, which is
/// indexed in the same loop.)
#[test]
fn drmsnorm_rejects_short_certificate_vectors_without_panicking() {
    use crate::stark::norm::RmsNormParams;
    let p = RmsNormParams { n_col: 3, r_frac: 16, in_frac: 9, eps_magnitude: 1, accuracy_bits: 8 };
    let n_row_vars = 1usize;
    let rows = 1usize << n_row_vars;
    let n_vars = n_row_vars + p.n_col;
    let zero_e = crate::goldilocks::lift(B::from(0u64));
    let empty_sc2 = || crate::sumcheck_ext::SumcheckExtProof { round_polys: vec![] };
    let empty_sc = empty_sc2();
    let empty_sc3 = crate::sumcheck_ext::Sumcheck3ExtProof { round_polys: vec![] };
    let proof = DrmsNormMatrixProofExt {
        sum_sq: vec![B::from(0u64); rows],
        r_magnitude: vec![], // <- short
        dot: vec![B::from(0u64); rows],
        t1: zero_e,
        sumsq3: empty_sc3.clone(),
        x_final_ss: zero_e,
        dot3: empty_sc3,
        gn_final_dot: zero_e,
        x_final_dot: zero_e,
        t1_sumcheck: empty_sc.clone(),
        gn_final_t1: zero_e,
        t2_sumcheck: empty_sc,
        x_final_t2: zero_e,
        gnx_batch: BatchNMultiProofExt {
            batch: crate::sumcheck_ext::BatchInstancesExtProof {
                round_polys: vec![],
                f_finals: vec![],
                g_finals: vec![],
            },
        },
    };
    let gx = EvalClaim { point: vec![zero_e; n_vars], value: zero_e };
    let mut vt = Transcript::new(b"drmsnorm-short");
    assert!(verify_drmsnorm_matrix_chained_ext(&p, n_row_vars, &gx, &mut vt, &proof).is_none());
}

/// d-softmax: a grad_z-claim (multi-row) reduces to (grad_p-claim, p-claim);
/// both match the true MLEs; a tampered grad_z breaks the reduction.
#[test]
fn dsoftmax_matrix_verifies_and_rejects() {
    let mut rng = test_rng();
    let (n_row_vars, n_col_vars) = (1usize, 3usize); // 2 rows × 8 keys
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n_vars = n_row_vars + n_col_vars;
    let fld = |v: i64| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
    let frac = 12u32;
    let inv = pow2::<B>(-(frac as i32));
    // p (softmax weights) and grad_p as small fixed-point field values.
    let p_evals: Vec<B> = (0..rows * cols).map(|_| B::from((u16::rand(&mut rng) % 256) as u64) * inv).collect();
    let grad_p: Vec<B> = (0..rows * cols).map(|_| fld((i64::from(u16::rand(&mut rng) % 200)) - 100) * inv).collect();
    // grad_z_i = p_i·grad_p_i − p_i·dot_row (exact field VJP).
    let mut grad_z = vec![B::from(0u64); rows * cols];
    for r in 0..rows {
        let dot: B = (0..cols).map(|c| p_evals[r * cols + c] * grad_p[r * cols + c]).sum();
        for c in 0..cols {
            grad_z[r * cols + c] = p_evals[r * cols + c] * grad_p[r * cols + c] - p_evals[r * cols + c] * dot;
        }
    }
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gz_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_z, &point) };

    let mut pt = Transcript::new(b"dsoftmax");
    let (gp_claim, p_claim, proof) =
        prove_dsoftmax_matrix_ext(&p_evals, &grad_p, n_row_vars, n_col_vars, &gz_claim, &mut pt);
    assert_eq!(gp_claim.value, eval_base_at_ext(&grad_p, &gp_claim.point), "grad_p claim");
    assert_eq!(p_claim.value, eval_base_at_ext(&p_evals, &p_claim.point), "p claim");

    let mut vt = Transcript::new(b"dsoftmax");
    let (gp_v, p_v) =
        verify_dsoftmax_matrix_ext(n_row_vars, n_col_vars, &gz_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((gp_v.point.clone(), gp_v.value), (gp_claim.point, gp_claim.value));
    assert_eq!((p_v.point.clone(), p_v.value), (p_claim.point, p_claim.value));

    let bad = EvalClaim { point, value: gz_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"dsoftmax");
    let broke = match verify_dsoftmax_matrix_ext(n_row_vars, n_col_vars, &bad, &mut vt2, &proof) {
        None => true,
        Some((_, pb)) => pb.value != eval_base_at_ext(&p_evals, &pb.point),
    };
    assert!(broke, "tampered grad_z must break the reduction");
}

/// d-hadamard (SwiGLU product backward): (grad_a-claim, grad_b-claim) for
/// h = a⊙b reduce to (grad_h-claim, a-claim, b-claim); all match the true
/// MLEs; a tampered grad_a breaks the reduction.
#[test]
fn dmul_verifies_and_rejects() {
    let mut rng = test_rng();
    let (n_r, n_c) = (1usize, 3usize); // 2×8
    let n = (1usize << n_r) * (1usize << n_c);
    let n_vars = n_r + n_c;
    let sig = |rng: &mut _| B::from((u16::rand(rng) % 200) as u64) - B::from(100u64);
    let a: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    let b: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    let grad_h: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    let grad_a: Vec<B> = (0..n).map(|i| grad_h[i] * b[i]).collect(); // grad_h ⊙ b
    let grad_b: Vec<B> = (0..n).map(|i| grad_h[i] * a[i]).collect(); // grad_h ⊙ a
    let a_mat = Matrix::new(a.clone(), n_r, n_c);
    let b_mat = Matrix::new(b.clone(), n_r, n_c);
    let gh_mat = Matrix::new(grad_h.clone(), n_r, n_c);

    let pt_a: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_b: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let ga_claim = EvalClaim { point: pt_a.clone(), value: eval_base_at_ext(&grad_a, &pt_a) };
    let gb_claim = EvalClaim { point: pt_b.clone(), value: eval_base_at_ext(&grad_b, &pt_b) };

    let mut pt = Transcript::new(b"dmul");
    let (gh_claim, a_claim, b_claim, proof) =
        prove_dmul_ext(&gh_mat, &a_mat, &b_mat, &ga_claim, &gb_claim, &mut pt);
    assert_eq!(gh_claim.value, eval_base_at_ext(&grad_h, &gh_claim.point), "grad_h claim");
    assert_eq!(a_claim.value, eval_base_at_ext(&a, &a_claim.point), "a claim");
    assert_eq!(b_claim.value, eval_base_at_ext(&b, &b_claim.point), "b claim");

    let mut vt = Transcript::new(b"dmul");
    let (gh_v, a_v, b_v) = verify_dmul_ext(n_vars, &ga_claim, &gb_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!(gh_v.value, gh_claim.value);
    assert_eq!(a_v.value, a_claim.value);
    assert_eq!(b_v.value, b_claim.value);

    let bad = EvalClaim { point: pt_a, value: ga_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"dmul");
    let broke = match verify_dmul_ext(n_vars, &bad, &gb_claim, &mut vt2, &proof) {
        None => true,
        Some((ghb, _, bb)) => {
            ghb.value != eval_base_at_ext(&grad_h, &ghb.point) || bb.value != eval_base_at_ext(&b, &bb.point)
        }
    };
    assert!(broke, "tampered grad_a must break the reduction");
}

/// PROVEN SGD TRAINING STEP (linear head + CE): a W'-claim reduces to committed
/// x and W, proving W' is the correct SGD update on the batch; a tampered W'
/// breaks an anchor. The training analogue of argmax==12366.
#[test]
fn linear_ce_sgd_step_verifies_and_rejects() {
    use crate::stark::model::backward_ext::lm_head_wide_exp;
    use crate::wide::pow2 as fpow2;
    let (n_s, n_m, n_v) = (1usize, 2usize, 3usize); // S=2, dm=4, V=8
    let (s, dm, v) = (1usize << n_s, 1usize << n_m, 1usize << n_v);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = fpow2::<B>(-4);

    // x (bf16), W (fp8 @ s_w).
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.2).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_w = (256.0 / mxw).log2().floor() as i32;
    let w_fp8: Vec<Fp8> = real.iter().map(|x| Fp8::quantize(*x * 2f64.powi(s_w))).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();

    let x_mat = Matrix::new(x_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s, n_m);
    let xt_mat = Matrix::new(transpose_evals(&x_mat.evals, n_s, n_m), n_m, n_s);
    let w_mat = Matrix::new(w_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_m, n_v);

    // logits = x·W (fp8 product); real logits = ·2^-s_w.
    let logits_fp8 = matmul(&x_mat, &w_mat); // S×V
    let inv_sw = fpow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_fp8.evals.iter().map(|&z| z * inv_sw).collect();

    // exp / Σexp / softmax / grad_logits. The wide-exp cfg is sized from the
    // logits' OWN dyadic scale (NOT the attention config's frac_bits), and the
    // helper asserts the resulting softmax is not degenerate.
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = fpow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let sm = B::from(q as u64) * inv;
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = sm - oh;
        }
    }
    let _onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let gl_mat = Matrix::new(grad_logits.clone(), n_s, n_v);

    // grad_W = xᵀ·grad_logits;  W' = W − lr·grad_W (field).
    let grad_w = matmul(&xt_mat, &gl_mat); // dm×V
    let wprime: Vec<B> = (0..dm * v).map(|i| w_mat.evals[i] - lr * grad_w.evals[i]).collect();

    let (xp, xc) = commit(&pcs, &x_mat);
    let (wp, wc) = commit(&pcs, &w_mat);
    let (wpp, wpc) = commit(&pcs, &Matrix::new(wprime.clone(), n_m, n_v));

    let point: Vec<E> = (0..n_m + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&wprime, &point) };

    let wit = TrainStepWitness {
        x: &x_mat, xt: &xt_mat, w: &w_mat, w_prover: &wp, grad_w: &grad_w.evals, grad_logits: &gl_mat,
        logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, s_w, lr, tables: &tables, n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
    };
    let mut pt = Transcript::new(b"train-step");
    let (x_claim, w_claim, proof) = prove_linear_ce_sgd_step_ext(&pcs, &wit, &wprime_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_mat.evals, &x_claim.point), "x claim == committed x");
    assert_eq!(w_claim.value, eval_base_at_ext(&w_mat.evals, &w_claim.point), "W claim == committed W");

    let vp = TrainStepVerify {
        w_c: &wc, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, softmax_frac, s_w, lr,
        tables: &tables, n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
    };
    let mut vt = Transcript::new(b"train-step");
    let (xv, wv) = verify_linear_ce_sgd_step_ext(&pcs, &vp, &wprime_claim, &mut vt, &proof).expect("honest step verifies");
    // Open x, W, W' against their commitments — the training step is proven iff
    // all three anchor.
    for (claim, prover, comm, nv_) in [(&xv, &xp, &xc, n_s + n_m), (&wv, &wp, &wc, n_m + n_v)] {
        assert_eq!(claim.value, {
            let evals = if nv_ == n_s + n_m { &x_mat.evals } else { &w_mat.evals };
            eval_base_at_ext(evals, &claim.point)
        });
        let mut ot = Transcript::new(b"train-anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"train-anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, nv_, &mut avt), "anchor opens");
    }
    // W' opens too (the input claim we reduced).
    let mut ot = Transcript::new(b"train-wp");
    let (val, op) = pcs.open_ext(&wpp, &point, &mut ot);
    assert_eq!(val, wprime_claim.value);
    let mut avt = Transcript::new(b"train-wp");
    assert!(pcs.verify_ext(&wpc, &point, val, &op, n_m + n_v, &mut avt));

    // Tampered W' → the reduction no longer opens x / W consistently.
    let bad = EvalClaim { point, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"train-step");
    let broke = match verify_linear_ce_sgd_step_ext(&pcs, &vp, &bad, &mut vt2, &proof) {
        None => true,
        Some((xb, wb)) => {
            xb.value != eval_base_at_ext(&x_mat.evals, &xb.point) || wb.value != eval_base_at_ext(&w_mat.evals, &wb.point)
        }
    };
    assert!(broke, "tampered W' must break an anchor");
}

/// RT7 (2026-08-03 FS sweep) — REGRESSION GATE for a CONFIRMED, EXECUTED
/// forgery: the LM-head / CE wide-exp DIGIT TABLES were a prover-supplied
/// public parameter that nothing checked.
///
/// `WideExpConfig::absorb` binds `digit_bits/num_digits/frac_bits/
/// out_frac_bits` — and nothing else. `verify_wide_exp_matrix_ext` then
/// computes `e_pub = exp_public(&proof.digits, tables)` from the CALLER's
/// `tables.int_tables`, so a prover shipping forged table CONTENTS under an
/// honest cfg is internally consistent and the transcript is byte-identical.
///
/// On the ATTENTION path this was found and closed on 2026-07-29:
/// `resident::attn::sound::public_params_match_specs` compares the full
/// `int_tables`/`tables` against `wide_exp_tables_spec(dims)`. The LM head has
/// no such check anywhere — and it cannot reuse that one, because
/// `lm_head_wide_exp` sizes the cfg FROM THE LOGITS, which are private. The
/// The fix is the internal-consistency check `WideExpTables::matches_spec`,
/// now enforced at the PRIMITIVE (`verify_wide_exp_matrix_ext` /
/// `verify_wide_exp_chained_ext` / `wide_exp::verify`), so every caller in
/// every family is covered at once.
///
/// Pre-fix output of this test (both forgeries accepted):
/// ```text
/// [RT7-CE] uniform-exp1 row 0: honest argmax=3 (p=0.1418) -> forged argmax=7 (p=0.1250)
/// [RT7-CE] uniform-exp1: verified_and_anchored=true  W' entries differing=32/32
/// ```
#[test]
fn forged_ce_head_wide_exp_tables_are_refused() {
    use crate::stark::model::backward_ext::lm_head_wide_exp;
    use crate::wide::pow2 as fpow2;
    let (n_s, n_m, n_v) = (1usize, 2usize, 3usize);
    let (s, dm, v) = (1usize << n_s, 1usize << n_m, 1usize << n_v);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = fpow2::<B>(-4);

    let x_bf16: Vec<Bf16> =
        (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.2).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_w = (256.0 / mxw).log2().floor() as i32;
    let w_fp8: Vec<Fp8> = real.iter().map(|x| Fp8::quantize(*x * 2f64.powi(s_w))).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();

    let x_mat = Matrix::new(x_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s, n_m);
    let xt_mat = Matrix::new(transpose_evals(&x_mat.evals, n_s, n_m), n_m, n_s);
    let w_mat = Matrix::new(w_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_m, n_v);
    let logits_fp8 = matmul(&x_mat, &w_mat);
    let inv_sw = fpow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_fp8.evals.iter().map(|&z| z * inv_sw).collect();
    let _onehot: Vec<B> = (0..s * v)
        .map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) })
        .collect();

    let (cfg, honest_tables, _e0, _d0) = lm_head_wide_exp(&logits_real, s, v);
    let (xp, xc) = commit(&pcs, &x_mat);
    let (wp, wc) = commit(&pcs, &w_mat);

    // Run the WHOLE self-consistent step against a given table set.
    let run = |tables: &WideExpTables<B>| {
        // exp / Σexp derived from THESE tables — a prover that simply used
        // them; nothing about the reveal or the transcript changes shape.
        let (mut exp_int, mut sum_exp_int) = (vec![0i128; s * v], vec![0u128; s]);
        for i in 0..s {
            let (_m, digits) =
                crate::wide_exp::score_digits(&logits_real[i * v..(i + 1) * v], &cfg);
            for j in 0..v {
                let e = tables.exp_fixed_from_digits(&digits[j]);
                exp_int[i * v + j] = e as i128;
                sum_exp_int[i] += e as u128;
            }
        }
        let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
        let two_f = 1i128 << softmax_frac;
        let inv = fpow2::<B>(-(softmax_frac as i32));
        let mut grad_logits = vec![B::from(0u64); s * v];
        let mut probs = vec![0f64; s * v];
        for i in 0..s {
            let d = sum_exp_int[i] as i128;
            for j in 0..v {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
                probs[i * v + j] = q as f64 / two_f as f64;
                let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
                grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
            }
        }
        let gl_mat = Matrix::new(grad_logits.clone(), n_s, n_v);
        let grad_w = matmul(&xt_mat, &gl_mat);
        let wprime: Vec<B> =
            (0..dm * v).map(|i| w_mat.evals[i] - lr * grad_w.evals[i]).collect();
        let point: Vec<E> =
            (0..n_m + n_v).map(|_| crate::test_ext::ext(B::from(7u64), B::from(11u64))).collect();
        let wprime_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&wprime, &point) };
        let wit = TrainStepWitness {
            x: &x_mat, xt: &xt_mat, w: &w_mat, w_prover: &wp, grad_w: &grad_w.evals,
            grad_logits: &gl_mat, logits_real: &logits_real, exp_int: &exp_int,
            sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, token_ids: &target,
            softmax_frac, s_w, lr, tables, n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
        };
        let mut pt = Transcript::new(b"train-step");
        let (_xc_, _wc_, proof) =
            prove_linear_ce_sgd_step_ext(&pcs, &wit, &wprime_claim, &mut pt);
        let vp = TrainStepVerify {
            w_c: &wc, token_ids: &target, sum_exp_int: &sum_exp_int,
            sum_exp_field: &sum_exp_field, softmax_frac, s_w, lr, tables,
            n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
        };
        let mut vt = Transcript::new(b"train-step");
        let out = verify_linear_ce_sgd_step_ext(&pcs, &vp, &wprime_claim, &mut vt, &proof);
        let anchored = match &out {
            None => false,
            Some((xv, wv)) => {
                // The reduced claims must open against the SAME committed x/W.
                let mut ok = xv.value == eval_base_at_ext(&x_mat.evals, &xv.point)
                    && wv.value == eval_base_at_ext(&w_mat.evals, &wv.point);
                for (claim, prover, comm, nv_) in
                    [(xv, &xp, &xc, n_s + n_m), (wv, &wp, &wc, n_m + n_v)]
                {
                    let mut ot = Transcript::new(b"train-anchor");
                    let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
                    let mut avt = Transcript::new(b"train-anchor");
                    ok &= val == claim.value
                        && pcs.verify_ext(comm, &claim.point, claim.value, &op, nv_, &mut avt);
                }
                ok
            }
        };
        (anchored, wprime, probs)
    };

    let (ok_h, wprime_h, probs_h) = run(&honest_tables);
    assert!(ok_h, "honest step must verify and anchor");

    // THE FORGERIES: same cfg (so the ONLY table-derived transcript absorb is
    // unchanged) — only the table CONTENTS move.
    //  (a) the finest digit table reversed => exp INCREASING in the low bits
    //      of the delta.
    //  (b) every digit table constant  => exp ≡ 1: a UNIFORM "softmax" that
    //      ignores the logits entirely.
    let mut anti = honest_tables.clone();
    anti.int_tables[0].reverse();
    anti.tables = anti.int_tables.iter().map(|t| t.iter().map(|&e| B::from(e)).collect()).collect();
    let mut flat = honest_tables.clone();
    let one = 1u64 << honest_tables.cfg.out_frac_bits;
    for t in flat.int_tables.iter_mut() {
        t.iter_mut().for_each(|e| *e = one);
    }
    flat.tables = flat.int_tables.iter().map(|t| t.iter().map(|&e| B::from(e)).collect()).collect();
    assert_eq!(anti.cfg, honest_tables.cfg, "cfg untouched");
    assert_eq!(flat.cfg, honest_tables.cfg, "cfg untouched");

    let argmax = |p: &[f64], i: usize| {
        (0..v).max_by(|&a, &b| p[i * v + a].partial_cmp(&p[i * v + b]).unwrap()).unwrap()
    };
    let argmin = |p: &[f64], i: usize| {
        (0..v).min_by(|&a, &b| p[i * v + a].partial_cmp(&p[i * v + b]).unwrap()).unwrap()
    };
    let mut broken = Vec::new();
    for (name, tabs) in [("digit0-reversed", &anti), ("uniform-exp1", &flat)] {
        let (ok_f, wprime_f, probs_f) = run(tabs);
        let ndiff = wprime_f.iter().zip(&wprime_h).filter(|(a, b)| a != b).count();
        for i in 0..s {
            eprintln!(
                "[RT7-CE] {name} row {i}: honest argmax={} (p={:.4}) -> forged argmax={} (p={:.4}); \
                 forged p at the honest argmax = {:.4}, forged argmin={}",
                argmax(&probs_h, i),
                probs_h[i * v + argmax(&probs_h, i)],
                argmax(&probs_f, i),
                probs_f[i * v + argmax(&probs_f, i)],
                probs_f[i * v + argmax(&probs_h, i)],
                argmin(&probs_f, i),
            );
        }
        eprintln!(
            "[RT7-CE] {name}: verified_and_anchored={ok_f}  W' entries differing={ndiff}/{}",
            wprime_h.len()
        );
        if ok_f && ndiff > 0 {
            broken.push(name);
        }
    }
    assert!(
        broken.is_empty(),
        "RT7: forged CE wide-exp tables {broken:?} produced DIFFERENT proven SGD updates that \
         verified and anchored to the same committed x and W"
    );
    // The forgeries must be refused for the RIGHT reason: the tables do not
    // match their own cfg, while the honest ones do.
    assert!(honest_tables.matches_spec(), "honest tables are the cfg spec");
    assert!(!anti.matches_spec() && !flat.matches_spec(), "both forgeries are off-spec");
}

/// PROVEN SGD STEP with fp32 MASTER WEIGHTS (linear + CE): a master W_m'-claim
/// reduces to committed x + master, with the forward using fp8(master) as a
/// VIRTUAL weight (not committed) tied back by the rounding cast; the update is
/// exact on the fine master grid. The underflow-safe training-step milestone.
#[test]
fn master_linear_ce_sgd_step_verifies_and_rejects() {
    use crate::stark::model::backward_ext::lm_head_wide_exp;
    use crate::wide::{fixed_point_to_field, pow2 as fpow2};
    let (n_s, n_m, n_v) = (1usize, 2usize, 3usize); // S=2, dm=4, V=8
    let (s, dm, v) = (1usize << n_s, 1usize << n_m, 1usize << n_v);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = fpow2::<B>(-4);
    let master_frac = 20u32; // fine grid (vs fp8's ~3 mantissa bits)

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.2).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_w = (256.0 / mxw).log2().floor() as i32;
    // MASTER = the s_w-scaled weight at fine resolution; W_fp8 = fp8(master).
    let mut w_master = vec![B::from(0u64); dm * v];
    let mut w_fp8 = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real[i] * 2f64.powi(s_w);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(master_frac as i32)).round() as u64;
        w_master[i] = fixed_point_to_field(sign, mag, master_frac);
        let master_val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
        w_fp8.push(Fp8::quantize(master_val));
    }
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();

    let x_mat = Matrix::new(x_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s, n_m);
    let xt_mat = Matrix::new(transpose_evals(&x_mat.evals, n_s, n_m), n_m, n_s);
    let w_fp8_mat = Matrix::new(w_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_m, n_v);

    let logits_fp8 = matmul(&x_mat, &w_fp8_mat);
    let inv_sw = fpow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_fp8.evals.iter().map(|&z| z * inv_sw).collect();

    // Wide-exp cfg sized from the logits' OWN dyadic scale; the helper asserts
    // the resulting softmax is not degenerate.
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = fpow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let sm = B::from(q as u64) * inv;
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = sm - oh;
        }
    }
    let _onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let gl_mat = Matrix::new(grad_logits.clone(), n_s, n_v);

    // grad_W = xᵀ·grad_logits (grad w.r.t. the fp8 weight = STE grad on master);
    // W_m' = W_m − lr·grad_W (exact on the fine master grid — no underflow).
    let grad_w = matmul(&xt_mat, &gl_mat);
    let wprime: Vec<B> = (0..dm * v).map(|i| w_master[i] - lr * grad_w.evals[i]).collect();

    let (xp, xc) = commit(&pcs, &x_mat);
    let master_mat = Matrix::new(w_master.clone(), n_m, n_v);
    let (mp, mc) = commit(&pcs, &master_mat);

    let point: Vec<E> = (0..n_m + n_v).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&wprime, &point) };

    let wit = MasterTrainStepWitness {
        // `x` here is a real bf16 activation, not an fp8 code operand.
        s_a: 0,
        x: &x_mat, xt: &xt_mat, w_master: &w_master, master_frac, w_fp8: &w_fp8, w_fp8_mat: &w_fp8_mat,
        grad_w: &grad_w.evals, grad_logits: &gl_mat, logits_real: &logits_real, exp_int: &exp_int,
        sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, token_ids: &target, softmax_frac, s_w, lr,
        tables: &tables, n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
    };
    let mut pt = Transcript::new(b"master-train-step");
    let (x_claim, m_claim, proof) = prove_master_linear_ce_sgd_step_ext(&wit, &wprime_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_mat.evals, &x_claim.point), "x == committed x");
    assert_eq!(m_claim.value, eval_base_at_ext(&w_master, &m_claim.point), "master == committed master");

    let vp = MasterTrainStepVerify {
        // `x` here is a real bf16 activation, not an fp8 code operand.
        s_a: 0,
        master_frac, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, softmax_frac, s_w, lr,
        tables: &tables, n_s_vars: n_s, n_model_vars: n_m, n_vocab_vars: n_v,
    };
    let mut vt = Transcript::new(b"master-train-step");
    let (xv, mv) = verify_master_linear_ce_sgd_step_ext(&vp, &wprime_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((xv.point.clone(), xv.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!((mv.point.clone(), mv.value), (m_claim.point.clone(), m_claim.value));

    // x + master open against their commitments.
    for (prover, comm, claim, nv_) in [(&xp, &xc, &xv, n_s + n_m), (&mp, &mc, &mv, n_m + n_v)] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, nv_, &mut avt), "opens");
    }

    let bad = EvalClaim { point, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"master-train-step");
    let broke = match verify_master_linear_ce_sgd_step_ext(&vp, &bad, &mut vt2, &proof) {
        None => true,
        Some((xb, mb)) => xb.value != eval_base_at_ext(&x_mat.evals, &xb.point) || mb.value != eval_base_at_ext(&w_master, &mb.point),
    };
    assert!(broke, "tampered master W' must break an anchor");
}

/// Multi-step amortization: T SGD steps chained, master committed ONCE.
/// A claim on master_T = master_0 − lr·Σ_t grad_t reduces (point-preserving)
/// to a master_0 claim + per-step grad claims; the single committed master_0
/// opens at the reduced point. Demonstrates the weight commit is paid ONCE
/// across the chained run, not per step. Tampering a step's grad reveal or the
/// master_T claim breaks the master_0 anchor.
#[test]
fn sgd_chain_amortizes_weight_commit_and_rejects() {
    use crate::wide::pow2;
    use crate::hash_pcs::MultilinearPcs;
    let (n_r, n_c) = (2usize, 2usize);
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let t_steps = 4usize;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    // master_0 (committed ONCE) and T per-step gradients.
    let master0: Vec<B> = rand_field(n, &mut rng);
    let grads: Vec<Vec<B>> = (0..t_steps).map(|_| rand_field(n, &mut rng)).collect();
    // master_T = master_0 − lr·Σ_t grad_t (exact in-field).
    let master_t: Vec<B> = (0..n)
        .map(|i| master0[i] - lr * grads.iter().fold(B::from(0u64), |s, g| s + g[i]))
        .collect();

    let (mp, mc) = MultilinearPcs::<B>::commit(&pcs, &master0, n_vars); // ← the ONE commit
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let master_t_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&master_t, &point) };
    let grad_refs: Vec<&[B]> = grads.iter().map(|g| g.as_slice()).collect();

    let mut pt = Transcript::new(b"sgd-chain");
    let (m0_claim, grad_claims, proof) = prove_sgd_chain_ext(&grad_refs, lr, &master_t_claim, &mut pt);
    // The chain reduced master_T → master_0 at the SAME point.
    assert_eq!(m0_claim.point, point, "point-preserving");
    assert_eq!(m0_claim.value, eval_base_at_ext(&master0, &point), "reduces to master_0(point)");
    for (t, gc) in grad_claims.iter().enumerate() {
        assert_eq!(gc.value, eval_base_at_ext(&grads[t], &point), "grad_{t} claim at the shared point");
    }

    let mut vt = Transcript::new(b"sgd-chain");
    let (vm0, vgc) = verify_sgd_chain_ext(t_steps, lr, &master_t_claim, &mut vt, &proof).expect("verify");
    assert_eq!(vm0.value, m0_claim.value);
    assert_eq!(vgc.len(), t_steps);
    // Discharge the single committed anchor — opened ONCE for the whole run.
    let mut ot = Transcript::new(b"open");
    let (val, op) = pcs.open_ext(&mp, &vm0.point, &mut ot);
    assert_eq!(val, vm0.value);
    let mut avt = Transcript::new(b"open");
    assert!(pcs.verify_ext(&mc, &vm0.point, vm0.value, &op, n_vars, &mut avt), "master_0 anchor opens");

    // Tamper a step's grad reveal: the reduced master_0 claim no longer matches
    // the committed master_0.
    let mut bad = proof.clone();
    bad.steps[1].grad_w_at += crate::goldilocks::lift(B::from(1u64));
    let mut bvt = Transcript::new(b"sgd-chain");
    let (bm0, _) = verify_sgd_chain_ext(t_steps, lr, &master_t_claim, &mut bvt, &bad).expect("verify runs");
    assert_ne!(bm0.value, eval_base_at_ext(&master0, &bm0.point), "tampered grad breaks the master_0 anchor");

    // Tamper the master_T claim: same effect.
    let bad_claim = EvalClaim { point: point.clone(), value: master_t_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut cvt = Transcript::new(b"sgd-chain");
    let (cm0, _) = verify_sgd_chain_ext(t_steps, lr, &bad_claim, &mut cvt, &proof).expect("verify runs");
    assert_ne!(cm0.value, eval_base_at_ext(&master0, &cm0.point), "tampered master_T breaks the anchor");
}

/// Whole-model amortization: a model's full master set (embed + per-layer
/// q/k/v/o/gate/up/down + unembed) chained over T steps commits each master
/// ONCE — W commits, not W×T. Every weight's master_T claim reduces to its
/// committed master_0; a tampered step-grad in ANY weight breaks that
/// weight's anchor.
#[test]
fn model_sgd_chain_commits_each_master_once() {
    use crate::wide::pow2;
    use crate::hash_pcs::MultilinearPcs;
    let (n_r, n_c) = (2usize, 2usize);
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let layers = 2usize;
    let w_count = 7 * layers + 2; // q/k/v/o/gate/up/down per layer + embed + unembed
    let t_steps = 3usize;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    // Per weight: a committed master_0 + T step-gradients + the derived master_T.
    let master0: Vec<Vec<B>> = (0..w_count).map(|_| rand_field(n, &mut rng)).collect();
    let grads: Vec<Vec<Vec<B>>> =
        (0..w_count).map(|_| (0..t_steps).map(|_| rand_field(n, &mut rng)).collect()).collect();
    let master_t: Vec<Vec<B>> = (0..w_count)
        .map(|w| {
            (0..n).map(|i| master0[w][i] - lr * grads[w].iter().fold(B::from(0u64), |s, g| s + g[i])).collect()
        })
        .collect();

    // Commit each master ONCE (w_count commits — the amortization claim).
    let committed: Vec<(LigeroProverState<B>, LigeroCommitment)> =
        master0.iter().map(|m| MultilinearPcs::<B>::commit(&pcs, m, n_vars)).collect();

    // Final master_T claims (each at its own random point, as different weights
    // land at different points in a real run).
    let master_t_claims: Vec<EvalClaim<E>> = master_t
        .iter()
        .map(|mt| {
            let p: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
            EvalClaim { value: eval_base_at_ext(mt, &p), point: p }
        })
        .collect();
    let grad_refs: Vec<Vec<&[B]>> =
        grads.iter().map(|wg| wg.iter().map(|g| g.as_slice()).collect()).collect();

    let mut pt = Transcript::new(b"model-sgd-chain");
    let (m0_claims, proof) = prove_model_sgd_chain_ext(&grad_refs, lr, &master_t_claims, &mut pt);
    assert_eq!(m0_claims.len(), w_count);

    let mut vt = Transcript::new(b"model-sgd-chain");
    let v_m0 = verify_model_sgd_chain_ext(w_count, t_steps, lr, &master_t_claims, &mut vt, &proof).expect("verify");

    // Every weight reduces to its committed master_0, and each opens (ONCE).
    for (w, m0c) in v_m0.iter().enumerate() {
        assert_eq!(m0c.value, eval_base_at_ext(&master0[w], &m0c.point), "weight {w} reduces to master_0");
        let mut ot = Transcript::new(b"open");
        let (val, op) = pcs.open_ext(&committed[w].0, &m0c.point, &mut ot);
        assert_eq!(val, m0c.value);
        let mut avt = Transcript::new(b"open");
        assert!(pcs.verify_ext(&committed[w].1, &m0c.point, m0c.value, &op, n_vars, &mut avt), "weight {w} anchor");
    }

    // Tamper one weight's middle-step grad reveal → only that weight's anchor breaks.
    let mut bad = proof.clone();
    bad.weights[5].steps[1].grad_w_at += crate::goldilocks::lift(B::from(1u64));
    let mut bvt = Transcript::new(b"model-sgd-chain");
    let bad_m0 = verify_model_sgd_chain_ext(w_count, t_steps, lr, &master_t_claims, &mut bvt, &bad).expect("runs");
    assert_ne!(bad_m0[5].value, eval_base_at_ext(&master0[5], &bad_m0[5].point), "tampered weight anchor breaks");
}

/// Fused (#19) shape: each master carries a LIST of final claims (multiple
/// points); every claim reduces to the SAME committed master_0. Matches the
/// faithful-GQA prover's Vec<Vec<EvalClaim>> output.
#[test]
fn model_sgd_chain_multi_reduces_every_fused_point() {
    use crate::wide::pow2;
    let (n_r, n_c) = (2usize, 2usize);
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let w_count = 4usize;
    let fused = 3usize; // e.g. proj + fwd-cast + SGD-split points
    let t_steps = 3usize;
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    let master0: Vec<Vec<B>> = (0..w_count).map(|_| rand_field(n, &mut rng)).collect();
    let grads: Vec<Vec<Vec<B>>> =
        (0..w_count).map(|_| (0..t_steps).map(|_| rand_field(n, &mut rng)).collect()).collect();
    let master_t: Vec<Vec<B>> = (0..w_count)
        .map(|w| (0..n).map(|i| master0[w][i] - lr * grads[w].iter().fold(B::from(0u64), |s, g| s + g[i])).collect())
        .collect();

    // Each weight: `fused` final claims at distinct random points.
    let master_t_claims: Vec<Vec<EvalClaim<E>>> = master_t
        .iter()
        .map(|mt| {
            (0..fused)
                .map(|_| {
                    let p: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
                    EvalClaim { value: eval_base_at_ext(mt, &p), point: p }
                })
                .collect()
        })
        .collect();
    let grad_refs: Vec<Vec<&[B]>> =
        grads.iter().map(|wg| wg.iter().map(|g| g.as_slice()).collect()).collect();

    let mut pt = Transcript::new(b"model-sgd-chain-multi");
    let (m0, proof) = prove_model_sgd_chain_multi_ext(&grad_refs, lr, &master_t_claims, &mut pt);
    let mut vt = Transcript::new(b"model-sgd-chain-multi");
    let v_m0 = verify_model_sgd_chain_multi_ext(t_steps, lr, &master_t_claims, &mut vt, &proof).expect("verify");

    for w in 0..w_count {
        assert_eq!(v_m0[w].len(), fused);
        for f in 0..fused {
            assert_eq!(m0[w][f].value, v_m0[w][f].value);
            // Every fused point reduces to the one committed master_0.
            assert_eq!(v_m0[w][f].value, eval_base_at_ext(&master0[w], &v_m0[w][f].point), "w{w} fused{f} → master_0");
        }
    }
}

/// The real T-step coupling seam: in an actual run the claims step `t` emits
/// are about master_t (= master_0 − lr·Σ_{s<t} grad_s), NOT the final master_T.
/// The prefix-chain driver reduces each step's claims to the ONE committed
/// master_0 via a prefix chain of length = the step index. Mirrors the faithful
/// prover's `[weight][step][fused]` shape: every claim of every step of every
/// weight lands on the single committed master_0; commit count = W (not W×T);
/// a tampered step-grad breaks exactly the claims of the steps that DEPEND on
/// it (step t' ≥ t+1), not the earlier ones.
#[test]
fn model_sgd_chain_prefix_reduces_per_step_master() {
    use crate::wide::pow2;
    use crate::hash_pcs::MultilinearPcs;
    let (n_r, n_c) = (2usize, 2usize);
    let n_vars = n_r + n_c;
    let n = 1usize << n_vars;
    let w_count = 3usize;
    let t_steps = 4usize; // steps 0..T-1 each emit claims about their own master_t
    let fused = 2usize;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    // master_0 committed ONCE per weight; the full T-step grad history evolves it.
    let master0: Vec<Vec<B>> = (0..w_count).map(|_| rand_field(n, &mut rng)).collect();
    let grads: Vec<Vec<Vec<B>>> =
        (0..w_count).map(|_| (0..t_steps).map(|_| rand_field(n, &mut rng)).collect()).collect();
    // master_t[w] = master_0[w] − lr·Σ_{s<t} grad_s[w], for t = 0..T (T+1 versions).
    let master_ver: Vec<Vec<Vec<B>>> = (0..w_count)
        .map(|w| {
            (0..=t_steps)
                .map(|t| {
                    (0..n)
                        .map(|i| master0[w][i] - lr * (0..t).fold(B::from(0u64), |s, gi| s + grads[w][gi][i]))
                        .collect()
                })
                .collect()
        })
        .collect();

    let committed: Vec<(LigeroProverState<B>, LigeroCommitment)> =
        master0.iter().map(|m| MultilinearPcs::<B>::commit(&pcs, m, n_vars)).collect(); // ← W commits

    // Per weight, per step t (0..T-1): `fused` claims about master_t at distinct points.
    let step_claims: Vec<Vec<Vec<EvalClaim<E>>>> = (0..w_count)
        .map(|w| {
            (0..t_steps)
                .map(|t| {
                    (0..fused)
                        .map(|_| {
                            let p: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
                            EvalClaim { value: eval_base_at_ext(&master_ver[w][t], &p), point: p }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let grad_refs: Vec<Vec<&[B]>> =
        grads.iter().map(|wg| wg.iter().map(|g| g.as_slice()).collect()).collect();

    let mut pt = Transcript::new(b"model-sgd-chain-prefix");
    let (m0, proof) = prove_model_sgd_chain_prefix_ext(&grad_refs, lr, &step_claims, &mut pt);
    let mut vt = Transcript::new(b"model-sgd-chain-prefix");
    let v_m0 = verify_model_sgd_chain_prefix_ext(lr, &step_claims, &mut vt, &proof).expect("verify");

    for w in 0..w_count {
        // ONE OPEN PER (step, fused) CLAIM against the SINGLE `master_0`
        // commitment — "one commitment discharges every point" is the
        // property under test, and it is also 8 openings here (4 steps x 2
        // fused), growing with the chain: `EXEMPT_FROM_K_RULE`, row 4.
        exempt_the_parked_training_family(&committed[w].0);
        for t in 0..t_steps {
            for f in 0..fused {
                assert_eq!(m0[w][t][f].value, v_m0[w][t][f].value);
                // Every (step,fused) claim reduces to the SAME committed master_0.
                assert_eq!(
                    v_m0[w][t][f].value,
                    eval_base_at_ext(&master0[w], &v_m0[w][t][f].point),
                    "w{w} step{t} fused{f} → master_0"
                );
                // And master_0 opens there (one commitment discharges every point).
                let mut ot = Transcript::new(b"open");
                let (val, op) = pcs.open_ext(&committed[w].0, &v_m0[w][t][f].point, &mut ot);
                assert_eq!(val, v_m0[w][t][f].value);
                let mut avt = Transcript::new(b"open");
                assert!(
                    pcs.verify_ext(&committed[w].1, &v_m0[w][t][f].point, v_m0[w][t][f].value, &op, n_vars, &mut avt),
                    "w{w} step{t} fused{f} anchor opens"
                );
            }
        }
    }

    // Tamper weight 1's step-1 grad reveal (the chain link for grad_1). Claims
    // about master_t with t ≥ 2 traverse that link and break; step 0 and step 1
    // claims (prefix grads[0..0], grads[0..1]) do NOT depend on grad_1 and stay
    // anchored. (grads[0..1] = [grad_0] only, so step-1 claims are unaffected.)
    let mut bad = proof.clone();
    bad.weights[1][3][0].steps[1].grad_w_at += crate::goldilocks::lift(B::from(1u64));
    let mut bvt = Transcript::new(b"model-sgd-chain-prefix");
    let bad_m0 = verify_model_sgd_chain_prefix_ext(lr, &step_claims, &mut bvt, &bad).expect("runs");
    assert_ne!(
        bad_m0[1][3][0].value,
        eval_base_at_ext(&master0[1], &bad_m0[1][3][0].point),
        "tampered grad_1 breaks a step-3 claim that traverses it"
    );
    assert_eq!(
        bad_m0[1][1][0].value,
        eval_base_at_ext(&master0[1], &bad_m0[1][1][0].point),
        "step-1 claim (prefix [grad_0]) does not depend on grad_1 — stays anchored"
    );
}
