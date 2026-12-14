#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::{MultilinearPcsExt, MultilinearPcsProve};
use super::*;
use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState, MultilinearPcs};
use crate::stark::model::backward_ext::lm_head_wide_exp;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::wide::{fixed_point_to_field, pow2};
use ark_ff::UniformRand;
use ark_std::test_rng;

/// Everything the gate needs, all computed OUTSIDE the prover.
struct Fixture {
    dims: HeadBwdDims,
    rms: RmsNormParams,
    lr: B,
    s_w: i32,
    master_frac: u32,
    softmax_frac: u32,
    // activations / weights (host truth)
    x_final: Vec<B>,
    nf: Vec<B>,
    grad_nf: Vec<B>,
    grad_logits_prod: Vec<B>,
    wunemb_fp8_field: Vec<B>,
    wunemb_fp8: Vec<Fp8>,
    master_unemb: Vec<B>,
    grad_w_unemb: Vec<B>,
    logits_real: Vec<B>,
    // CE public
    target: Vec<usize>,
    sum_exp_int: Vec<u128>,
    sum_exp_field: Vec<B>,
    tables: WideExpTables<B>,
    // incoming claims
    grad_x_final_claim: EvalClaim<E>,
    wprime_claim: EvalClaim<E>,
    // anchors
    xf_prover: LigeroProverState<B>,
    xf_c: LigeroCommitment,
    m_prover: LigeroProverState<B>,
    m_c: LigeroCommitment,
}

/// The per-row RMSNorm reciprocal, derived from the FIELD sum-of-squares —
/// the same NUMERIC DEFINITION `resident::reduce::drmsnorm_reduce` certifies,
/// so the fixture's forward and the prover's backward agree on `r`. (It is
/// the definition of `r`, not the reduction under test: everything the gates
/// assert is an `eval_base_at_ext` of a fixture tensor.)
fn row_r(x: &[B], rms: &RmsNormParams, s: usize, dm: usize) -> Vec<B> {
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps: B = fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(rms.n_col as i32));
    (0..s)
        .map(|r| {
            let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps;
            let s_real = reduce::drmsnorm_s_real(s_field, ms_frac);
            let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            fixed_point_to_field::<B>(false, rm, rms.r_frac)
        })
        .collect()
}

/// An INDEPENDENT d-RMSNorm VJP: `grad_x = r·grad_n − (r³/N)·dot·x`.
fn drmsnorm_ref(grad_n: &[B], x: &[B], rf: &[B], nm: usize, s: usize, dm: usize) -> Vec<B> {
    let inv_n = pow2::<B>(-(nm as i32));
    let mut out = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let dot: B = (0..dm).map(|c| grad_n[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf[r] * rf[r] * rf[r] * inv_n * dot;
        for c in 0..dm {
            out[r * dm + c] = rf[r] * grad_n[r * dm + c] - cr * x[r * dm + c];
        }
    }
    out
}

fn bf16_inf(x: &[Bf16]) -> u32 {
    x.iter()
        .map(|b| {
            let (_, m, k) = b.dyadic();
            if m != 0 && k < 0 { (-k) as u32 } else { 0 }
        })
        .max()
        .unwrap_or(0)
        .max(1)
}

fn fixture(n_s_vars: usize, rf_forward_shift: Option<usize>) -> Fixture {
    fixture_cfg(n_s_vars, rf_forward_shift, false)
}

/// `rf_forward_shift`: if `Some(i)`, build `nf` with row `i`'s scale bumped —
/// a forward row-scale that is NOT the one the d-RMSNorm certificate binds.
///
/// `wrong_logits`: perturb `logits_prod` and derive the WHOLE loss side
/// (tables, Σexp, softmax, `grad_logits_prod`, `grad_nf`, `grad_x_final`,
/// `grad_W_unemb`, `W_unemb'`) from the perturbed value, leaving `x_final`,
/// `nf` and `W_unemb` real. Every sub-argument is then internally consistent
/// and only `logits_real ≠ nf·W_unemb·2^-s_w` remains.
fn fixture_cfg(n_s_vars: usize, rf_forward_shift: Option<usize>, wrong_logits: bool) -> Fixture {
    let (nm, nv) = (2usize, 3usize);
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let dims = HeadBwdDims { n_s_vars, n_model_vars: nm, n_vocab_vars: nv };
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = pow2::<B>(-12);
    let master_frac = 20u32;

    let x_bf16: Vec<Bf16> =
        (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let rms = RmsNormParams {
        n_col: nm,
        in_frac: bf16_inf(&x_bf16),
        r_frac: 16,
        eps_magnitude: 1,
        accuracy_bits: 8,
    };
    // `rf` = the certified per-row scale; `rf_fwd` = what the forward used.
    let rf = row_r(&x_final, &rms, s, dm);
    let mut rf_fwd = rf.clone();
    if let Some(i) = rf_forward_shift {
        rf_fwd[i] += B::from(1u64);
    }
    let nf: Vec<B> = (0..s * dm).map(|i| x_final[i] * rf_fwd[i / dm]).collect();

    // W_unemb master (fp32-ish, `master_frac`) + its fp8 shadow.
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let mut master_unemb = vec![B::from(0u64); dm * v];
    let mut wunemb_fp8: Vec<Fp8> = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(master_frac as i32)).round() as u64;
        master_unemb[i] = fixed_point_to_field(sign, mag, master_frac);
        let val =
            if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
        wunemb_fp8.push(Fp8::quantize(val));
    }
    let wunemb_fp8_field: Vec<B> = wunemb_fp8.iter().map(|q| q.to_field::<B>()).collect();

    // logits_prod = nf·W_unemb ; logits_real = logits_prod·2^-s_w.
    let mut logits_prod = vec![B::from(0u64); s * v];
    for i in 0..s {
        for j in 0..v {
            logits_prod[i * v + j] =
                (0..dm).map(|k| nf[i * dm + k] * wunemb_fp8_field[k * v + j]).sum();
        }
    }
    let s_w = s_unemb;
    let inv_sw = pow2::<B>(-s_w);
    if wrong_logits {
        // Still an exact dyadic at the same scale, so the wide-exp config is
        // built the same way — the ONLY thing that changes is that the loss is
        // no longer the model's own output.
        logits_prod[0] += B::from(1u64);
    }
    let logits_real: Vec<B> = logits_prod.iter().map(|&z| z * inv_sw).collect();

    let (_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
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
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();

    // grad_nf = grad_logits_prod·W_unembᵀ
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_nf[i * dm + k] = (0..v)
                .map(|j| grad_logits_prod[i * v + j] * wunemb_fp8_field[k * v + j])
                .sum();
        }
    }
    // grad_x_final: the CERTIFIED r (what d-RMSNorm derives from x_final).
    let grad_x_final = drmsnorm_ref(&grad_nf, &x_final, &rf, nm, s, dm);
    // grad_W_unemb = nfᵀ·grad_logits_prod
    let mut grad_w_unemb = vec![B::from(0u64); dm * v];
    for k in 0..dm {
        for j in 0..v {
            grad_w_unemb[k * v + j] =
                (0..s).map(|i| nf[i * dm + k] * grad_logits_prod[i * v + j]).sum();
        }
    }
    let wprime: Vec<B> = (0..dm * v).map(|i| master_unemb[i] - lr * grad_w_unemb[i]).collect();

    let (xf_prover, xf_c) = MultilinearPcs::<B>::commit(&pcs, &x_final, n_s_vars + nm);
    let (m_prover, m_c) = MultilinearPcs::<B>::commit(&pcs, &master_unemb, nm + nv);

    let wp_point: Vec<E> =
        (0..nm + nv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim =
        EvalClaim { value: eval_base_at_ext(&wprime, &wp_point), point: wp_point };
    let gx_point: Vec<E> =
        (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_final_claim =
        EvalClaim { value: eval_base_at_ext(&grad_x_final, &gx_point), point: gx_point };

    Fixture {
        dims, rms, lr, s_w, master_frac, softmax_frac,
        x_final, nf, grad_nf, grad_logits_prod, wunemb_fp8_field, wunemb_fp8, master_unemb,
        grad_w_unemb, logits_real, target, sum_exp_int, sum_exp_field, tables,
        grad_x_final_claim, wprime_claim, xf_prover, xf_c, m_prover, m_c,
    }
}

fn public(fx: &Fixture) -> HeadBwdPublic<'_> {
    HeadBwdPublic {
        dims: fx.dims,
        rms: fx.rms,
        lr: fx.lr,
        s_w: fx.s_w,
        master_frac: fx.master_frac,
        token_ids: &fx.target,
        sum_exp_int: &fx.sum_exp_int,
        sum_exp_field: &fx.sum_exp_field,
        softmax_frac: fx.softmax_frac,
        tables: &fx.tables,
        // The standalone unit pays its own tie; T14 is the caller
        // that defers it (see `HeadBwdPublic::fuse_tie`).
        fuse_tie: true,
    }
}

/// Run the prover over resident buffers. `logits_override` feeds a
/// PLACEHOLDER logits tensor (the gap-#12 attack); `wprime` lets a gate drive
/// the weight side with a tampered post-update claim.
fn prove_with(
    fx: &Fixture,
    logits_override: Option<&[B]>,
    wprime: &EvalClaim<E>,
) -> HeadBwdOutcome {
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&fx.x_final);
    let nf_dev = p.upload_base(&fx.nf);
    let gnf_dev = p.upload_base(&fx.grad_nf);
    let glp_dev = p.upload_base(&fx.grad_logits_prod);
    let w_dev = p.upload_base(&fx.wunemb_fp8_field);
    let m_dev = p.upload_base(&fx.master_unemb);
    let gw_dev = p.upload_base(&fx.grad_w_unemb);
    let lg_dev = p.upload_base(logits_override.unwrap_or(&fx.logits_real));
    let wit = HeadBwdWitness {
        x_final: &x_dev,
        nf: &nf_dev,
        grad_nf: &gnf_dev,
        grad_logits_prod: &glp_dev,
        wunemb_fp8: &w_dev,
        wunemb_fp8_vals: &fx.wunemb_fp8,
        master_unemb: &m_dev,
        grad_w_unemb: &gw_dev,
        logits_real: &lg_dev,
    };
    let mut t = Transcript::new(b"resident-head-bwd-sgd");
    prove_head_bwd_sgd_sound(&mut p, &wit, &public(fx), &fx.grad_x_final_claim, wprime, &mut t)
}

fn prove(fx: &Fixture, logits_override: Option<&[B]>) -> HeadBwdOutcome {
    prove_with(fx, logits_override, &fx.wprime_claim)
}

/// GATE (the T12 deliverable): a `grad_x_final` claim + a `W_unemb'` claim
/// reduce to the TRUE `x_final` MLE anchor and a `W_unemb` master-claim list,
/// with `logits_real` pinned to the TRUE logits MLE (gap #12 — the CE head can
/// never be proven over a placeholder). Every "TRUE MLE" below is evaluated by
/// `eval_base_at_ext` on the fixture's own tensors, never via the prover.
#[test]
fn head_bwd_sgd_chains_to_x_final_and_verifies() {
    for ns in [1usize, 2] {
        let fx = fixture(ns, None);
        let out = prove(&fx, None);

        assert_eq!(
            out.x_final_claim.value,
            eval_base_at_ext(&fx.x_final, &out.x_final_claim.point),
            "the head's chained claim must be the TRUE x_final MLE"
        );
        assert_eq!(out.master_claims.len(), 3, "two fused fp8 views + the SGD split");
        for c in &out.master_claims {
            assert_eq!(
                c.value,
                eval_base_at_ext(&fx.master_unemb, &c.point),
                "every W_unemb master claim must be the TRUE master MLE"
            );
        }
        assert_eq!(
            out.logits_real_claim.value,
            eval_base_at_ext(&fx.logits_real, &out.logits_real_claim.point),
            "the CE head must close on the TRUE logits MLE, never a placeholder"
        );

        // Standalone verifier.
        let mut vt = Transcript::new(b"resident-head-bwd-sgd");
        let v = verify_head_bwd_sgd_sound(
            &public(&fx), &fx.grad_x_final_claim, &fx.wprime_claim, &mut vt, &out.proof,
        )
        .expect("honest head backward-SGD verifies");
        assert_eq!(
            (v.x_final_claim.point.clone(), v.x_final_claim.value),
            (out.x_final_claim.point.clone(), out.x_final_claim.value)
        );
        assert_eq!(v.master_claims.len(), out.master_claims.len());
        for (a, b) in v.master_claims.iter().zip(&out.master_claims) {
            assert_eq!((a.point.clone(), a.value), (b.point.clone(), b.value));
        }
        assert_eq!(
            (v.logits_real_claim.point.clone(), v.logits_real_claim.value),
            (out.logits_real_claim.point.clone(), out.logits_real_claim.value)
        );

        // Every anchor OPENS against its commitment.
        let pcs = LigeroPcs { queries: 40 };
        let nm = fx.dims.n_model_vars;
        let mut anchors: Vec<(&LigeroProverState<B>, &LigeroCommitment, &EvalClaim<E>, usize)> =
            vec![(&fx.xf_prover, &fx.xf_c, &v.x_final_claim, ns + nm)];
        anchors.extend(
            v.master_claims
                .iter()
                .map(|c| (&fx.m_prover, &fx.m_c, c, nm + fx.dims.n_vocab_vars)),
        );
        for (prover, comm, claim, arity) in anchors {
            let mut ot = Transcript::new(b"anchor");
            let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
            assert_eq!(val, claim.value, "anchor opening value");
            let mut avt = Transcript::new(b"anchor");
            assert!(
                pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt),
                "anchor must open"
            );
        }
    }
}

/// GATE (tamper — incoming adjoint): a bumped `grad_x_final` claim must break
/// the reduction (the d-RMSNorm Term2 sum-check is its target).
#[test]
fn head_bwd_sgd_rejects_tampered_grad_x_final() {
    let fx = fixture(2, None);
    let out = prove(&fx, None);
    let bad = EvalClaim {
        point: fx.grad_x_final_claim.point.clone(),
        value: fx.grad_x_final_claim.value + E::from(1u64),
    };
    let mut vt = Transcript::new(b"resident-head-bwd-sgd");
    let broke = match verify_head_bwd_sgd_sound(
        &public(&fx), &bad, &fx.wprime_claim, &mut vt, &out.proof,
    ) {
        None => true,
        Some(v) => {
            v.x_final_claim.value != eval_base_at_ext(&fx.x_final, &v.x_final_claim.point)
        }
    };
    assert!(broke, "a tampered grad_x_final must break the head backward-SGD");
}

/// GATE (tamper — the weight side): a tampered `W_unemb'` claim must break the
/// MASTER ANCHOR.
///
/// `verify_sgd_update_ext` is TOTAL (`resident::reduce::sgd_reduce`'s note), so
/// this rejection does NOT happen inside the head verifier — it happens at the
/// master OPENING, which is the caller's job. The gate therefore drives the
/// opening, and that is exactly the property T14 must preserve.
#[test]
fn head_bwd_sgd_rejects_tampered_wunemb_prime() {
    let fx = fixture(2, None);
    let bad_prime = EvalClaim {
        point: fx.wprime_claim.point.clone(),
        value: fx.wprime_claim.value + E::from(1u64),
    };
    let out = prove_with(&fx, None, &bad_prime);
    let mut vt = Transcript::new(b"resident-head-bwd-sgd");
    let v = verify_head_bwd_sgd_sound(
        &public(&fx), &fx.grad_x_final_claim, &bad_prime, &mut vt, &out.proof,
    );
    let broke = match v {
        None => true,
        Some(v) => {
            let pcs = LigeroPcs { queries: 40 };
            let arity = fx.dims.n_model_vars + fx.dims.n_vocab_vars;
            v.master_claims.iter().any(|c| {
                if c.value != eval_base_at_ext(&fx.master_unemb, &c.point) {
                    return true;
                }
                let mut ot = Transcript::new(b"anchor");
                let (_val, op) = pcs.open_ext(&fx.m_prover, &c.point, &mut ot);
                let mut avt = Transcript::new(b"anchor");
                !pcs.verify_ext(&fx.m_c, &c.point, c.value, &op, arity, &mut avt)
            })
        }
    };
    assert!(broke, "a tampered W_unemb' claim must break the W_unemb master anchor");
}

/// Run an attack end to end and report whether an ACCEPTED proof came out.
///
/// A prover panic counts as "no proof": several of the resident reductions
/// carry witness-consistency `debug_assert`s that fire in a debug build. In
/// the release build the suite actually runs, every attack below gets a
/// COMPLETE proof out of the prover and is rejected by the VERIFIER — the
/// per-gate doc records which check does it.
fn attack_accepted(fx: &Fixture, logits_override: Option<&[B]>) -> bool {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let accepted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let out = prove(fx, logits_override);
        let mut vt = Transcript::new(b"resident-head-bwd-sgd");
        match verify_head_bwd_sgd_sound(
            &public(fx), &fx.grad_x_final_claim, &fx.wprime_claim, &mut vt, &out.proof,
        ) {
            None => false,
            Some(v) => {
                v.x_final_claim.value == eval_base_at_ext(&fx.x_final, &v.x_final_claim.point)
            }
        }
    }))
    .unwrap_or(false);
    std::panic::set_hook(prev);
    accepted
}

/// GATE (gap #12, attack A): the CE head over a PLACEHOLDER logits tensor —
/// literally the `vec![B::zero(); s·voc]` the timing harness feeds
/// `resident::model::faithful::head_ce_grad` — can never produce an accepted
/// proof.
///
/// MEASURED rejection site: the softmax REQUANT sum-check inside
/// `verify_ce_grad_ext`. The requant argument must discharge the real
/// `grad_logits` claim from the placeholder's exp numerators, and cannot.
#[test]
fn head_bwd_sgd_rejects_placeholder_logits() {
    let fx = fixture(2, None);
    let zeros = vec![B::from(0u64); fx.logits_real.len()];
    assert!(
        !attack_accepted(&fx, Some(&zeros)),
        "a placeholder logits tensor must never satisfy the sound head"
    );
}

/// GATE (gap #12, attack B — the sharp one): a loss computed over the WRONG
/// logits, with the ENTIRE CE + backward witness rebuilt to be self-consistent
/// with it (its own exp/Σexp/softmax, its own `grad_logits_prod`, `grad_nf`,
/// `grad_x_final`, `grad_W_unemb`, `W_unemb'`). Every reveal-based
/// sub-argument therefore checks out; the only surviving inconsistency is
/// `logits_real ≠ nf·W_unemb·2^-s_w`.
///
/// MEASURED rejection site: the FORWARD unembed `matmul_reduce`. This is the
/// structural reason a placeholder can never satisfy the gate — the CE head's
/// emitted logits claim is discharged against the same resident `nf` and
/// `W_unemb` the backward half used, so the loss is welded to the model.
#[test]
fn head_bwd_sgd_rejects_loss_over_wrong_logits() {
    let fx = fixture_cfg(2, None, true);
    assert!(
        !attack_accepted(&fx, None),
        "a self-consistent loss over logits that are not nf·W_unemb must not chain"
    );
}

/// GATE (the row-scale tie): the forward RMSNorm's row scale must be the SAME
/// `r` the d-RMSNorm certificate binds to `x_final`.
///
/// MEASURED rejection site: `verify_rowscale_reduce`'s public-operand check,
/// rebuilt from [`certified_rf`]. Make the module trust a caller-supplied `rf`
/// on BOTH sides (i.e. copy `resident::head::sound`'s convention) and this gate
/// goes green — mutation-tested.
#[test]
fn head_bwd_sgd_rejects_uncertified_forward_row_scale() {
    let fx = fixture(2, Some(0));
    assert!(
        !attack_accepted(&fx, None),
        "a forward row scale that is not the certified r must not chain"
    );
}

/// GATE (residency + reveal accounting): the reveal-based sub-arguments'
/// D→H is exactly the d-RMSNorm rows + the CE head + the ONE fused master tie
/// — and the master tie DOMINATES, which is §4.2's structural finding for
/// training (reveals scale with the WEIGHTS, not the activation).
#[test]
fn head_bwd_sgd_reveal_is_master_tie_dominated() {
    let fx = fixture(2, None);
    let out = prove(&fx, None);
    let (s, dm, voc) = (
        1usize << fx.dims.n_s_vars,
        1usize << fx.dims.n_model_vars,
        1usize << fx.dims.n_vocab_vars,
    );
    let tie = dm * voc * crate::cast::reveal_record_len::<Fp8>();
    let drms = s * crate::resident::mlp::sound::DRMSNORM_ROW_BYTES
        + crate::gpu_pipeline::EXT_ELEM_BYTES;
    let ce = s * CE_DENOM_BYTES + s * voc * 3 * crate::gpu_pipeline::BASE_ELEM_BYTES;
    assert_eq!(out.proof.reveal_bytes, drms + ce + tie, "reveal accounting is exact");
    assert!(tie > drms, "the fp32-master tie is the dominant reveal (plan §4.2)");
}
