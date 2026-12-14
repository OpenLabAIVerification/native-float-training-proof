#![cfg(test)]
// The GF(p²) verify seam. Test-only here, so it is imported HERE and not at
// file scope: a top-level `#[cfg(test)]` truncates `tcb_scan::production_half`
// and blinds every source scan on this file (it cost the `gpu_dispatch`
// exemption pin one marker before this was moved).
use crate::hash_pcs::MultilinearPcsExt;
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::UniformRand;
use ark_std::test_rng;

/// Assemble a synthetic faithful model (GQA attention + SwiGLU MLP layers +
/// final norm + fp8 unembed), prove the logits claim reduces to the committed
/// x0 embedding, open x0, and reject a tampered logits claim.
fn run(dims: FaithfulDims, n_layers: usize) {
    run_with_scale_gate(dims, n_layers, false);
}

/// [`run`], plus (when `scale_gate`) the A2 scale-binding gate as the tail,
/// whose verdict is RETURNED — so the named test that asks for it cannot be
/// satisfied by a body that no longer performs the shift. Returns `false`
/// when `scale_gate` is off (the gate did not run).
fn run_with_scale_gate(dims: FaithfulDims, n_layers: usize, scale_gate: bool) -> bool {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let mut m = build_synthetic(&pcs, dims, n_layers, &mut rng);

    let (ns, nm) = (dims.n_s_vars, dims.n_model_vars);
    // logits claim at a random extension point over S×vocab.
    let logits_evals: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..ns + dims.n_vocab_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let logits_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits_evals, &point) };

    let mut pt = Transcript::new(b"faithful-model");
    let (x0_claim, proof) = prove_faithful_model_ext(&pcs, &m, &logits_claim, &mut pt);

    let mut vt = Transcript::new(b"faithful-model");
    let out = verify_faithful_model_ext(&pcs, &m, &logits_claim, &mut vt, &proof).expect("honest model verifies");
    assert_eq!((out.point.clone(), out.value), (x0_claim.point.clone(), x0_claim.value));
    assert_eq!(out.value, eval_base_at_ext(&m.x0_evals, &out.point), "x0 claim matches committed embedding MLE");
    // open x0 against its commitment.
    let mut ot = Transcript::new(b"faithful-x0");
    let (val, op) = pcs.open_ext(&m.x0_prover, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"faithful-x0");
    assert!(pcs.verify_ext(&m.x0_c, &out.point, out.value, &op, ns + nm, &mut avt), "x0 open verifies");

    // Tampered logits claim must reject.
    let bad = EvalClaim { point, value: logits_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"faithful-model");
    assert!(verify_faithful_model_ext(&pcs, &m, &bad, &mut vt2, &proof).is_none(), "tampered logits rejected");

    // A2 gate — the final-norm operand cast must be at the PUBLIC `m.s_a_nf`
    // (see `cast::verify_rescale_chained_ext_at_scale`). `s_a_nf` is spent
    // by this verifier only in `unscale_ext(.., m.s_a_nf + m.w_unemb.s)`, so
    // declaring `s_a_nf + k` with the unembedding scale absorbing `-k` is
    // claim-for-claim identical; unbound, the cast exponent came out of the
    // proof and this ACCEPTED a cast at a different exponent.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    m.s_a_nf += k;
    m.w_unemb.s -= k;
    let mut vt3 = Transcript::new(b"faithful-model");
    verify_faithful_model_ext(&pcs, &m, &logits_claim, &mut vt3, &proof).is_none()
}

/// The (dims, layers) shapes the `run`-driven tests in this module cover —
/// shared with the A2 gate below so it runs on exactly the same fixtures.
fn run_shapes() -> Vec<(FaithfulDims, usize)> {
    vec![
        (
            FaithfulDims {
                n_s_vars: 1,
                n_model_vars: 2,
                n_dim_vars: 2,
                n_ff_vars: 3,
                n_q_heads: 1,
                n_kv_heads: 1,
                n_vocab_vars: 3,
            },
            1,
        ),
        (
            FaithfulDims {
                n_s_vars: 1,
                n_model_vars: 2,
                n_dim_vars: 2,
                n_ff_vars: 3,
                n_q_heads: 4,
                n_kv_heads: 2,
                n_vocab_vars: 3,
            },
            2,
        ),
    ]
}

// -----------------------------------------------------------------------
// THE FIAT–SHAMIR FINGERPRINT GOLDEN GATE, `_ext` FAMILY.
//
// The twin of `resident::model::sound::tests::fs_transcript_fingerprint_golden`
// for the HOST faithful-inference family. Read that test's doc comment for
// the update protocol — it applies verbatim, and this table moves under the
// same rule and only in a commit that declares a fingerprint break.
//
// WHO LAST MOVED IT: born on `golden-gate-twins` (b23b6fe); never moved.
// -----------------------------------------------------------------------

/// SHA-256 of the whole prover FS record for [`run_shapes`], in order.
/// `(n_q_heads, n_layers, digest)`.
/// **NOT MOVED 2026-09-17 — THE CONTROL for the head-domain requant
/// default** (F1). The other five FS tables re-pinned; this one is MEASURED
/// unmoved, because the faithful family is not resident and never calls
/// `resident::model::faithful_inference::requant_head_domain`. That is what says the
/// break is confined to the requant domain rather than being a
/// transcript-wide accident. See `resident::model::sound::tests`' `FS_GOLDEN`.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN_FAITHFUL_EXT: [(usize, usize, &str); 2] = [
    (1, 1, "403d08f00ff50b48d59512c410032bfc4e1f484d33284a139569187a36aeb9f8"),
    (4, 2, "5542ed02f31c92e62970c6ad14a4c82d5a1eae1c01073d35c48fb63fb4312f5b"),
];

/// **GOLDEN GATE — the `stark::model::faithful_ext` family.**
///
/// Same instrument as the resident sound path's golden: SHA-256 over every
/// byte either party absorbed, in order, at the end of a completed
/// [`prove_faithful_model_ext`] / [`verify_faithful_model_ext`] pair, at both
/// [`run_shapes`] (1 head / L=1, and GQA 4:2 / L=2). It binds every absorb's
/// content and order, every commitment root, every reveal encoding and every
/// domain-separation label on this family — none of which was pinned before.
///
/// # The two determinism knobs this family has and the resident one does not
///
/// * **`ZKML_ATTN_BATCH`.** `attn_batch_enabled` falls through to the PROCESS
///   environment, and the batched attention half absorbs a different record.
///   Pinned to `false` for this thread, so a developer's exported env cannot
///   turn the gate red. The batched arm is deliberately NOT pinned here: it
///   is a prover-side rearrangement under active work, and pinning it would
///   hand that work a fingerprint break it does not need.
/// * **`ark_std::test_rng()`.** `build_synthetic` is RNG-driven, unlike
///   `sound_fx_inputs`, which is a pure index staircase. `ark-std/getrandom`
///   is not enabled anywhere in the workspace, so `test_rng` takes the
///   fixed-seed branch and this is deterministic today — but it is `StdRng`,
///   whose stream carries no cross-version stability guarantee. **A `rand` /
///   `ark-std` bump is a legitimate re-pin of this table and of NOTHING
///   else.** That is the one exception to the "a red golden is a defect"
///   rule, and it is why this table is separate from every other.
// The pin is a GF(p^2) transcript digest.
#[cfg(not(feature = "field_k3"))]
#[test]
fn fs_transcript_fingerprint_golden_faithful_ext() {
    crate::stark::attn::faithful_ext::set_attn_batch_for_thread(false);
    let pcs = LigeroPcs { queries: 40 };
    let mut moved = Vec::new();
    for ((dims, n_layers), (_, _, want)) in run_shapes().into_iter().zip(FS_GOLDEN_FAITHFUL_EXT)
    {
        // The same construction `run_with_scale_gate` uses, and it must stay
        // the same: this pins THAT run's record, not a private one.
        let mut rng = test_rng();
        let m = build_synthetic(&pcs, dims, n_layers, &mut rng);
        let logits_evals: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
        let point: Vec<E> = (0..dims.n_s_vars + dims.n_vocab_vars)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let logits_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits_evals, &point) };

        let mut pt = Transcript::new(b"faithful-model");
        let (_x0_claim, proof) =
            prove_faithful_model_ext(&pcs, &m, &logits_claim, &mut pt);
        let mut vt = Transcript::new(b"faithful-model");
        // A digest pinned off a run that did not verify would pin garbage.
        assert!(
            verify_faithful_model_ext(&pcs, &m, &logits_claim, &mut vt, &proof).is_some(),
            "q={} L={n_layers}: the golden fixture must VERIFY",
            dims.n_q_heads
        );

        let (p, v) = (hex32(&pt.digest()), hex32(&vt.digest()));
        println!("FS FAITHFUL_EXT q={} L={n_layers} ACTUAL {p}", dims.n_q_heads);
        assert_eq!(
            p, v,
            "q={} L={n_layers}: prover and verifier walked DIFFERENT Fiat–Shamir records \
             (and the proof still verified) — this is a protocol defect, not a re-pin",
            dims.n_q_heads
        );
        if p != want {
            moved.push(format!("  q={} L={n_layers}: ACTUAL {p}  PINNED {want}", dims.n_q_heads));
        }
    }
    assert!(
        moved.is_empty(),
        "\nFIAT–SHAMIR FINGERPRINT MOVED (`stark::model::faithful_ext`)\n{}\n\
         If this commit does NOT declare a fingerprint break, something changed the \
         transcript by ACCIDENT: an absorb was added, dropped, reordered, or its byte \
         encoding moved. Find it. The ONE benign cause is an `ark-std` / `rand` bump \
         moving `test_rng`'s stream — see this test's doc comment.\n",
        moved.join("\n")
    );
    assert_ne!(
        FS_GOLDEN_FAITHFUL_EXT[0].2, FS_GOLDEN_FAITHFUL_EXT[1].2,
        "the two shapes must not share a digest"
    );
}

#[cfg(not(feature = "field_k3"))]
fn hex32(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// A2 SCALE-BINDING GATE (extracted from `run`, same shapes, same assertion).
///
/// `m.s_a_nf` is spent by this verifier only inside
/// `unscale_ext(.., m.s_a_nf + m.w_unemb.s)`, so `+k` here and `-k` on the
/// unembedding scale is claim-for-claim identical arithmetic. Only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison against the public
/// scale can reject it. Run for both the plain and the RLC-BATCHED attention
/// half, mirroring the four `run`-driven tests.
#[test]
fn faithful_model_rejects_the_compensating_scale_shift() {
    for (dims, n_layers) in run_shapes() {
        assert!(
            run_with_scale_gate(dims, n_layers, true),
            "final-norm cast at a scale other than the public s_a_nf must be rejected \
             (q={}, kv={}, layers={n_layers})",
            dims.n_q_heads,
            dims.n_kv_heads
        );
    }
    attn::set_attn_batch_for_thread(true);
    for (dims, n_layers) in run_shapes() {
        assert!(
            run_with_scale_gate(dims, n_layers, true),
            "batched-attention half: final-norm cast at a scale other than the public \
             s_a_nf must be rejected (q={}, kv={}, layers={n_layers})",
            dims.n_q_heads,
            dims.n_kv_heads
        );
    }
    attn::clear_attn_batch_for_thread();
}

/// Single-head, single-layer prompt (S=2).
#[test]
fn faithful_model_single_head_verifies_and_rejects() {
    let dims = FaithfulDims {
        n_s_vars: 1, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 1, n_kv_heads: 1, n_vocab_vars: 3,
    };
    run(dims, 1);
}

/// GQA (4q/2kv), 2 layers, S=2 prompt.
#[test]
fn faithful_model_gqa_multilayer_verifies_and_rejects() {
    let dims = FaithfulDims {
        n_s_vars: 1, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 4, n_kv_heads: 2, n_vocab_vars: 3,
    };
    run(dims, 2);
}

/// Same as the single-head model, but with the RLC-BATCHED attention half
/// (ZKML_ATTN_BATCH) forced on — the batched attention must compose into the
/// whole-model reduction, verify, reduce to the true x0 embedding MLE, and
/// reject a tampered logits claim. Proves increment-1 batching composes E2E.
#[test]
fn faithful_model_batched_attn_single_head_verifies_and_rejects() {
    attn::set_attn_batch_for_thread(true);
    let dims = FaithfulDims {
        n_s_vars: 1, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 1, n_kv_heads: 1, n_vocab_vars: 3,
    };
    run(dims, 1);
    attn::clear_attn_batch_for_thread();
}

/// GQA (4q/2kv), 2 layers, batched attention half forced on.
#[test]
fn faithful_model_batched_attn_gqa_multilayer_verifies_and_rejects() {
    attn::set_attn_batch_for_thread(true);
    let dims = FaithfulDims {
        n_s_vars: 1, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 4, n_kv_heads: 2, n_vocab_vars: 3,
    };
    run(dims, 2);
    attn::clear_attn_batch_for_thread();
}

/// The `final_norm` SITE of `real_llama_faithful_argmax_and_proof`, on the
/// REAL checkpoint but WITHOUT the commits, the unembed or the layer chain —
/// i.e. the one reduction that failed on the box, at 1/100th of the cost, so
/// it can run on a laptop.
///
/// Runs the real faithful forward (no PCS at all), then proves + verifies the
/// final RMSNorm alone against the real `x_final`. Reports the real
/// `in_frac` / `ms_frac` / `residual_frac_bits` and the largest honest
/// residual, which is what the box measured as ~1.48e20 against a u64 cap.
///
///   ZKML_LLAMA_ZKLL=./llama32-1b.zkll cargo test --release --lib \
///     real_llama_final_norm -- --ignored --nocapture
///
/// It does NOT subsume the full gate: it says nothing about the layer chain,
/// the unembed or the x0 opening. It says only that the site that failed no
/// longer fails, on the real numbers.
#[test]
#[ignore]
fn real_llama_final_norm_site_verifies_on_the_real_checkpoint() {
    use crate::stark::weights::load_file;
    use crate::sumcheck_ext::eval_base_at_ext;
    let path = std::env::var("ZKML_LLAMA_ZKLL").expect("set ZKML_LLAMA_ZKLL to the .zkll path");
    let t0 = std::time::Instant::now();
    let m = load_file(&path).expect("read .zkll");
    let ns = (usize::BITS - (m.real_len - 1).leading_zeros()) as usize;
    let (nm, nd, nf) = (m.n_model_vars, m.n_head_vars, m.n_ff_vars);
    let (seq, dm) = (1usize << ns, 1usize << nm);
    eprintln!("loaded in {:.1}s: L={} d_model={dm} S={seq}", t0.elapsed().as_secs_f64(), m.layers.len());

    // Real faithful forward, commit-free.
    let mut x_bf16: Vec<Bf16> = Vec::with_capacity(seq * dm);
    for p in 0..seq {
        let t = m.tokens.get(p).copied().unwrap_or(0);
        x_bf16.extend_from_slice(&m.tok_emb[t * dm..(t + 1) * dm]);
    }
    let rope_cfg = crate::rope::RopeConfig {
        theta_base: m.rope_theta,
        llama3_scaling: m.rope_scaling,
        ..crate::rope::RopeConfig::llama_bf16(ns, nd, 0)
    };
    let t1 = std::time::Instant::now();
    for (li, l) in m.layers.iter().enumerate() {
        let heads: Vec<attn::HeadFp8> = (0..m.n_q_heads)
            .map(|h| attn::HeadFp8 { wq: &l.wq[h], s_wq: l.s_wq, wo: &l.wo[h], s_wo: l.s_wo })
            .collect();
        let kv: Vec<attn::KvFp8> = (0..m.n_kv_heads)
            .map(|g| attn::KvFp8 { wk: &l.wk[g], s_wk: l.s_wk, wv: &l.wv[g], s_wv: l.s_wv })
            .collect();
        let aw = attn::AttnFp8Weights { heads: &heads, kv: &kv };
        let x2 = attn::forward(&x_bf16, &aw, &rope_cfg, ns, nm, nd, m.n_q_heads, m.n_kv_heads).x2_out;
        let mw = mlp::MlpFp8Weights {
            gate: &l.w_gate, s_gate: l.s_gate, up: &l.w_up, s_up: l.s_up, down: &l.w_down, s_down: l.s_down,
        };
        x_bf16 = mlp::forward(&x2, &mw, ns, nm, nf).x3_out;
        eprintln!("  layer {li} done ({:.1}s)", t1.elapsed().as_secs_f64());
    }
    eprintln!("forward: {:.1}s", t1.elapsed().as_secs_f64());

    // The final RMSNorm, exactly as `assemble` parameterizes it.
    let x_final: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = bf16_vec_frac(&x_bf16).max(1);
    let p = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + nm as u32;
    let residual_frac_bits = 2 * p.r_frac + ms_frac;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let mut y = vec![B::from(0u64); seq * dm];
    let mut worst = 0u128;
    for r in 0..seq {
        let row = &x_final[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * pow2::<B>(-(nm as i32)) + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        let (_, s_mag) = crate::wide::decompose_exact_dyadic(s_field, ms_frac, 63).expect("s is a dyadic");
        let residual = ((rm as u128) * (rm as u128) * (s_mag as u128)).abs_diff(1u128 << residual_frac_bits);
        worst = worst.max(residual);
        eprintln!("  row {r}: mean_square={s_real:.4} r_mag={rm} residual={residual}");
        let rf: B = crate::wide::fixed_point_to_field(false, rm, p.r_frac);
        for c in 0..dm {
            y[r * dm + c] = x_final[r * dm + c] * rf;
        }
    }
    eprintln!(
        "REAL final_norm: in_frac={inf} ms_frac={ms_frac} residual_frac_bits={residual_frac_bits} \
         worst_residual={worst} (u64::MAX={}) => {}x over",
        u64::MAX,
        worst as f64 / u64::MAX as f64
    );

    let point: Vec<E> = (0..ns + nm)
        .map(|i| crate::test_ext::ext(B::from((i as u64) * 2654435761 + 1), B::from((i as u64) * 40503 + 7)))
        .collect();
    let y_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y, &point) };
    let mut pt = Transcript::new(b"real-final-norm");
    let (x_claim, proof) = prove_rmsnorm_matrix_chained_ext(&x_final, &x_real, &p, ns, &y_claim, &mut pt);
    let mut vt = Transcript::new(b"real-final-norm");
    let out = verify_rmsnorm_matrix_chained_ext(&p, ns, &y_claim, &mut vt, &proof)
        .expect("REAL final_norm must verify");
    assert_eq!((out.point, out.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!(x_claim.value, eval_base_at_ext(&x_final, &x_claim.point), "x claim is the true x_final MLE");
    eprintln!("PROVEN: real final_norm reduces y-claim -> true x_final claim and VERIFIES");
}

/// THE #34 integration (box, real weights): build the REAL Llama-3.2-1B
/// faithful model (proof-matching softmax), assert the next-token argmax over
/// the active vocab at the last real position equals HF `ref_argmax` (12366 =
/// " Paris" for "The capital of France is"), THEN prove logits → committed x0
/// and verify + open x0. Runs only with the exported checkpoint (needs a GPU
/// box for the real-dim commit/prove cost):
///   ZKML_LLAMA_ZKLL=/root/llama32-1b.zkll cargo test --release --lib \
///     stark::model::faithful_ext::tests::real_llama -- --ignored --nocapture --test-threads=1
#[test]
#[ignore]
fn real_llama_faithful_argmax_and_proof() {
    use crate::stark::weights::load_file;
    let path = std::env::var("ZKML_LLAMA_ZKLL").expect("set ZKML_LLAMA_ZKLL to the .zkll path");
    let m = load_file(&path).expect("read .zkll");
    // Capacity: smallest power of two ≥ real_len (causal mask makes larger
    // capacity irrelevant to the last real position's logits).
    let n_s_vars = (usize::BITS - (m.real_len - 1).leading_zeros()) as usize;
    eprintln!(
        "faithful: real_len={}, capacity=2^{n_s_vars}={}, HF ref_argmax={}",
        m.real_len,
        1usize << n_s_vars,
        m.ref_argmax
    );
    let pcs = LigeroPcs { queries: 40 };
    crate::profile::set_enabled(true);
    crate::profile::reset();
    let t = std::time::Instant::now();
    let model = build_real(&pcs, &m, n_s_vars);
    let t_build = t.elapsed();

    // (a) fidelity: the faithful (proof-matching) forward reproduces HF argmax.
    let row = m.real_len - 1;
    let logits = model.logit_row(row, m.active_vocab);
    let mut top: Vec<(usize, f64)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top-5 logits: {:?}", &top[..5.min(top.len())]);
    assert_eq!(top[0].0, m.ref_argmax, "faithful argmax {} != HF {}", top[0].0, m.ref_argmax);

    // (b) proof: the full S×vocab logits reduce to the committed embedding.
    let logits_evals: Vec<B> = model.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..n_s_vars + m.n_vocab_vars)
        .map(|i| crate::test_ext::ext(B::from((i as u64) * 2654435761 + 1), B::from((i as u64) * 40503 + 7)))
        .collect();
    let logits_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&logits_evals, &point) };
    let mut pt = Transcript::new(b"faithful-model-real");
    let t = std::time::Instant::now();
    let (x0_claim, proof) = prove_faithful_model_ext(&pcs, &model, &logits_claim, &mut pt);
    let t_prove = t.elapsed();
    let mut vt = Transcript::new(b"faithful-model-real");
    let t = std::time::Instant::now();
    let out = verify_faithful_model_ext(&pcs, &model, &logits_claim, &mut vt, &proof)
        .expect("real faithful model verifies");
    let t_verify = t.elapsed();
    assert_eq!((out.point.clone(), out.value), (x0_claim.point.clone(), x0_claim.value));
    assert_eq!(out.value, eval_base_at_ext(&model.x0_evals, &out.point), "x0 claim == committed embedding MLE");
    let mut ot = Transcript::new(b"faithful-x0-real");
    let (val, op) = pcs.open_ext(&model.x0_prover, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"faithful-x0-real");
    assert!(
        pcs.verify_ext(&model.x0_c, &out.point, out.value, &op, n_s_vars + m.n_model_vars, &mut avt),
        "x0 open verifies"
    );
    eprintln!("PROVEN: logits→committed embedding, argmax=={} (HF match)", m.ref_argmax);

    // Timing breakdown (CPU). Headline = prove only; weight commit is one-time
    // (amortized across all tokens), reported separately. This is a PREFILL
    // proof of a real_len-token prompt through all layers (S-query, not
    // incremental decode).
    let n_layers = model.layers.len();
    crate::profile::print_report("real-llama faithful (build+prove+verify)", t_build + t_prove + t_verify);
    eprintln!(
        "TIMING (CPU): setup[commit+forward]={:.1}s | PROVE={:.1}s ({:.2}s/layer over {n_layers}; \
         {:.2}s/prompt-token over {}) | verify={:.2}s",
        t_build.as_secs_f64(),
        t_prove.as_secs_f64(),
        t_prove.as_secs_f64() / n_layers as f64,
        t_prove.as_secs_f64() / m.real_len as f64,
        m.real_len,
        t_verify.as_secs_f64(),
    );
}

/// **ATTACK (round 12): the host `_ext` family's DECLARED EXPONENTS were the
/// prover's, and the fix is a preamble rather than eight clauses.**
///
/// Every forgery below is injected into the WITNESS BEFORE the prover runs,
/// so the prover and the verifier read the same forged declaration and the
/// proof is internally consistent — round 9's trap list says a patch applied
/// after the forward makes the PROVER inconsistent, not the verifier, which
/// reads as a refusal and is not one. Nothing here patches a finished proof.
///
/// Two kinds of row are being gated, and the cases are grouped that way:
///
///   * the CHAIN rows (cases 1–4), where the declared `in_frac` of a norm is
///     moved together with the `frac_wide` that must equal `in_frac +
///     r_frac`, so the LOCAL rows are satisfied and only
///     [`validate_exponent_chain`] — the frac read off the PRODUCING cast's
///     reveal — can refuse. This is the row `resident::model::sound::
///     validate_exponent_rows` has always had and this family never did.
///   * the LOCAL rows (cases 5–7), each a single declaration moved away from
///     the value the half verifier can now recompute from public scalars it
///     already holds.
///
/// PRE-FIX VERDICTS ARE RECORDED IN `PREAMBLE_PORT.md`, measured by
/// disabling the corresponding row and re-running this test, the same way
/// the `MUTATION_LEDGER` entries are measured. A case that the unfixed
/// verifier already refused is written up there as a scope note, not as a
/// closed forgery.
#[test]
fn the_prefill_verifier_refuses_declared_exponents_that_are_not_the_derived_ones() {
    let pcs = LigeroPcs { queries: 40 };
    let dims = FaithfulDims {
        n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 2,
        n_kv_heads: 1, n_vocab_vars: 3,
    };
    // The claim point is RANDOM, not constant: round 11 lost a run to a
    // constant point, under which `eq` collapses over bit-swapped indices and
    // a live forgery reads as refused.
    let verdict = |forge: &dyn Fn(&mut FaithfulModel)| -> bool {
        let mut rng = test_rng();
        let mut m = build_synthetic(&pcs, dims, 2, &mut rng);
        forge(&mut m);
        let ev: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
        let point: Vec<E> = (0..dims.n_s_vars + dims.n_vocab_vars)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let claim = EvalClaim { value: eval_base_at_ext(&ev, &point), point };
        let mut pt = Transcript::new(b"rt12-exponents");
        let (_x0, proof) = prove_faithful_model_ext(&pcs, &m, &claim, &mut pt);
        let mut vt = Transcript::new(b"rt12-exponents");
        verify_faithful_model_ext(&pcs, &m, &claim, &mut vt, &proof).is_some()
    };
    assert!(verdict(&|_| {}), "control: the honest prefill verifies");

    type Forge = &'static dyn Fn(&mut FaithfulModel);
    let cases: [(&str, Forge); 7] = [
        // --- the CHAIN rows ---
        ("layer 0 attention norm, relabelled against the committed x0", &|m| {
            m.layers[0].attn_wit.rms.in_frac += 2;
            m.layers[0].attn_wit.frac_wide += 2;
        }),
        ("layer 0 MLP norm, relabelled against the attention half's x2", &|m| {
            m.layers[0].mlp_wit.rms2.in_frac += 2;
            m.layers[0].mlp_wit.frac_wide += 2;
        }),
        ("layer 1 attention norm, relabelled against layer 0's x3", &|m| {
            m.layers[1].attn_wit.rms.in_frac += 2;
            m.layers[1].attn_wit.frac_wide += 2;
        }),
        ("the final norm, relabelled against the last layer's x3", &|m| {
            m.rms_final.in_frac += 2;
            m.frac_wide_final += 2;
        }),
        // --- the LOCAL rows ---
        ("frac_wide alone, so the row scale's own exponent moves", &|m| {
            m.layers[0].attn_wit.frac_wide += 1;
        }),
        ("a Q-projection frac that is not FP8_PRODUCT_FRAC_BITS + s_a_n1 + s_wq", &|m| {
            m.layers[0].attn_wit.heads[0].qk_proj_frac_q += 1;
        }),
        ("the residual cast off the attention output's own grid", &|m| {
            m.layers[0].attn_wit.x2_frac += 1;
        }),
    ];
    for (what, forge) in cases {
        assert!(
            !verdict(forge),
            "THE PREFILL VERIFIER ACCEPTS A PROVER-CHOSEN EXPONENT: {what}. The host `_ext` \
             family reads every declared frac out of `layer.attn_wit` / `layer.mlp_wit`, i.e. \
             out of the prover's own witness, and had no validation preamble to compare them \
             against — while `resident::model::sound::validate_exponent_rows` has recomputed the \
             whole chain by equality since VERIFIER-BOUNDARY #2."
        );
    }

    // The statement's own anchor. `x0_frac` is a DECLARATION (x0 is committed
    // and never revealed, so there is no reveal to read it off), exactly as it
    // is on the resident path — but it is now a declaration the chain USES, so
    // an auditor reading it off the model card is reading the frac layer 0
    // actually normalized at.
    assert!(
        !verdict(&|m| m.x0_frac += 1),
        "an x0 frac the first RMSNorm did not run at must be refused"
    );
}

/// **ATTACK (round 9): the PREFILL attention verifier still reads the
/// prover's causal mask — the sibling `acf14dc` did not grep for.**
///
/// `acf14dc` removed `mask` from `DecodeAttnVerify` and derived it from
/// `pos`, because "a malicious PROVER never has to swap anything, because it
/// hands the verifier the mask it ran the forward with". Every word of that
/// applies verbatim to `AttnFaithfulVerify::mask`, which
/// `verify_faithful_model_ext` fills from `layer.attn_wit.mask` — the
/// prover's own witness. The resident family already refuses a mask that is
/// not the spec (`resident::attn::sound::public_params_match_specs` compares
/// against `causal_mask_spec`); this family, which is the PREFILL half of
/// the decode fixture and the harness behind the whole-model training
/// numbers, did not.
///
/// Executed with a mask the honest forward is INSENSITIVE to, which is what
/// makes the demonstration clean rather than a rebuild of the model: the
/// mask magnitude is `2^14` and `attention::the_causal_mask_magnitude_keeps_real_margin_over_the_zeroing_threshold`
/// measured that anything from `2^3` up drives every above-diagonal weight
/// to exactly zero. So a prover using `2^13` produces a bit-identical
/// witness everywhere except `mask` and `scaled`, which move together — an
/// internally consistent forward under a mask that is not the spec.
///
/// The danger is not `2^13`. It is that the magnitude is the prover's to
/// choose PER ENTRY, and below `2^3` a masked weight is nonzero: a prover
/// can leak exactly the future positions it wants and the verifier has no
/// way to notice, because it never looks at the mask it is handed.
///
/// Fixed the same way the decode was: the verifier derives the mask from
/// `n_s_vars` and the field is gone.
#[test]
fn the_prefill_verifier_refuses_a_mask_that_is_not_the_causal_spec() {
    use crate::wide::pow2;
    let pcs = LigeroPcs { queries: 40 };
    let dims = FaithfulDims {
        n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_ff_vars: 3, n_q_heads: 2,
        n_kv_heads: 1, n_vocab_vars: 3,
    };
    let mut rng = test_rng();
    let mut m = build_synthetic(&pcs, dims, 1, &mut rng);
    let s = 1usize << dims.n_s_vars;

    let claim_of = |m: &FaithfulModel, rng: &mut _| {
        let ev: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
        let point: Vec<E> = (0..dims.n_s_vars + dims.n_vocab_vars)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(rng)))
            .collect();
        EvalClaim { value: eval_base_at_ext(&ev, &point), point }
    };
    let verdict = |m: &FaithfulModel, c: &EvalClaim<E>| -> bool {
        let mut pt = Transcript::new(b"rt9-mask");
        let (_x0, proof) = prove_faithful_model_ext(&pcs, m, c, &mut pt);
        let mut vt = Transcript::new(b"rt9-mask");
        verify_faithful_model_ext(&pcs, m, c, &mut vt, &proof).is_some()
    };
    let claim = claim_of(&m, &mut rng);
    assert!(verdict(&m, &claim), "control: the honest prefill verifies");

    // The forgery. `scaled = scores·2^-half + mask`, so shrinking the mask
    // magnitude by `delta` and adding `delta` back to `scaled` at the same
    // positions leaves `scores` — and therefore every exp, every softmax
    // denominator and every downstream value — bit-identical.
    let off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let weaker = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32 - 1);
    let delta = off - weaker;
    let w = &mut m.layers[0].attn_wit;
    for i in 0..s {
        for j in (i + 1)..s {
            w.mask[i * s + j] += delta;
            for h in w.heads.iter_mut() {
                h.scaled[i * s + j] += delta;
            }
        }
    }
    assert_ne!(
        m.layers[0].attn_wit.mask,
        crate::stark::attn::faithful_ext::causal_mask_ss(dims.n_s_vars),
        "the forged mask must differ from the spec, or the test asserts nothing"
    );
    // The forgery changed no OUTPUT: the exp of a score at -2^13 is still
    // exactly zero, so the witness is the honest one plus a different mask.
    assert_eq!(
        m.logits_bf16,
        build_synthetic(&pcs, dims, 1, &mut test_rng()).logits_bf16,
        "the forgery must be output-identical, or it is not isolating the mask"
    );
    assert!(
        !verdict(&m, &claim),
        "THE PREFILL VERIFIER ACCEPTS A PROVER-CHOSEN CAUSAL MASK. It reads \
         `AttnFaithfulVerify::mask` out of `layer.attn_wit`, so a prover hands over the mask \
         it ran its own forward with — exactly the attack `acf14dc` made unrepresentable in \
         the decode twin, surviving in the prefill. Derive the mask from `n_s_vars`."
    );
}
