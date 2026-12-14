//! GATE for `TRAIN_PORT_PLAN.md` I5 — the `[GRAD-CAP]` gradient dynamic-range
//! instrument (`zkml_proto::grad_trace`, risk R2).
//!
//! # Why this is an INTEGRATION test
//!
//! `grad_trace`'s enable flag is PROCESS-GLOBAL, and turning it on is what makes
//! the two backward provers read and print their gradient buffers. Under
//! `cargo test --lib` that would switch the instrument on inside whatever
//! backward another thread happened to be running — printing into unrelated
//! tests, materializing their device buffers, and (if any of THEIR gradients is
//! over budget) panicking them. Cargo gives each integration-test target its own
//! process; this file has one test, so the flag is ours.
//!
//! # What it gates
//!
//! 1. **It cannot change the proof.** The instrument reads buffers; it squeezes
//!    no challenge and absorbs nothing. The two arms must agree on the FINAL
//!    TRANSCRIPT STATE (compared by squeezing a challenge from each at the end —
//!    a single hash chain over everything absorbed), on every published `W'`
//!    value, on `reveal_bytes` and on `master_tie_bytes`. "Both verified" is much
//!    weaker: it would not catch two self-consistent proofs of two different
//!    statements.
//! 2. **It actually reads the gradients.** With the flag on, the high-water mark
//!    must be non-zero and must reflect a real backward buffer — otherwise the
//!    "no change to the proof" arm above is trivially satisfied by an instrument
//!    that does nothing.
//! 3. **A HOT gradient trips it.** The whole reason the instrument exists is that
//!    at real dims the wall arrives as `.expect("wide value not an exact
//!    dyadic…")` three frames down. A fixture whose gradients are genuinely
//!    coarser must produce a genuinely larger reading, and an over-budget one
//!    must PANIC with the diagnosis (that half is gated in
//!    `grad_trace::tests::an_over_budget_gradient_panics_with_the_diagnosis`,
//!    which needs no global flag).

use zkml_proto::bf16::Bf16;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::goldilocks::Ext as E;
use zkml_proto::gpu_pipeline::GpuPipeline;
use zkml_proto::grad_trace;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::model::faithful_inference::InferenceDims;
use zkml_proto::resident::model::train_sound as tr;
use zkml_proto::rope::RopeConfig;
use zkml_proto::transcript::Transcript;

const LABEL: &[u8] = b"grad-cap-gate";

fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i + seed) % 2) as i32))).collect()
}

fn mk_emb_fp8(voc: usize, dm: usize, seed: usize) -> Vec<Fp8> {
    (0..voc * dm)
        .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i / dm + i + seed) % 3) as i32)))
        .collect()
}

fn mk_table(n: usize, seed: usize) -> Vec<B> {
    (0..n)
        .map(|i| Bf16::quantize((((i + seed) % 3) + 1) as f64 * 0.125).to_field::<B>())
        .collect()
}

fn silu_prime_spec(v: B) -> B {
    v + v + B::from(5u64)
}

/// One proven step's OBSERVABLES: the final transcript state (squeezed), every
/// published post-update weight value, and the two reveal totals.
struct Observables {
    transcript_final: E,
    wprime_ats: Vec<E>,
    eprime_at: E,
    reveal_bytes: usize,
    master_tie_bytes: usize,
    x0_value: Option<E>,
    verified: bool,
}

/// Prove + verify one step. `softmax_frac` is the knob the HOT arm turns: it
/// scales the CE gradient's requant, so a larger value makes every gradient
/// downstream of the head a finer dyadic — i.e. genuinely coarser to represent.
fn run_step(softmax_frac: u32) -> Observables {
    let dims = InferenceDims {
        n_layers: 1,
        n_s_vars: 1,
        n_model_vars: 2,
        n_ff_vars: 2,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let (s, dm, df, dh, voc) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);

    let silu_tbl = mk_table(zkml_proto::resident::mlp::sound::SILU_TABLE_LEN, 8);
    let layers: Vec<tr::LayerFp8> = (0..dims.n_layers)
        .map(|li| tr::LayerFp8 {
            wq: (0..nq).map(|h| mk_fp8(dm * dh, li + h + 1)).collect(),
            wo: (0..nq).map(|h| mk_fp8(dh * dm, li + h + 2)).collect(),
            wk: (0..nkv).map(|g| mk_fp8(dm * dh, li + g + 3)).collect(),
            wv: (0..nkv).map(|g| mk_fp8(dm * dh, li + g + 4)).collect(),
            wgate: mk_fp8(dm * df, li + 5),
            wup: mk_fp8(dm * df, li + 6),
            wdown: mk_fp8(df * dm, li + 7),
            silu_table: silu_tbl.clone(),
        })
        .collect();
    let emb_fp8 = mk_emb_fp8(voc, dm, 99);
    let ids: Vec<usize> = (0..s).map(|i| (i * 3 + 1) % voc).collect();
    let mut x0: Vec<B> = Vec::with_capacity(s * dm);
    for &tok in &ids {
        for j in 0..dm {
            x0.push(emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    let x0_frac = zkml_proto::scale::leaf_frac(&x0).expect("x0 is a dyadic leaf").get();
    let rope = RopeConfig::llama(ns, nd, 0);
    let master_frac = 20u32;
    // THE BATCH, AS THE STATEMENT NOW CARRIES IT: the ids stay with the prover and
    // with the auditor; the statement carries `tokens.commitment(TRAIN_STEP)`.
    // The salt is a constant here because this harness is a fixture, not a run —
    // its job is to stop a third party CONFIRMING a guessed batch, and a fixture
    // has no secret batch to protect.
    const TRAIN_STEP: u64 = 0;
    let tokens = tr::TokenOpening::new(&ids, [0x5au8; 32]);
    let setup = tr::TrainStepSetup {
        dims,
        x0: &x0,
        x0_frac,
        // THE RUN COORDINATES. This harness proves ONE step, so it is step 0 of a
        // one-step run; a chained driver passes the real index.
        step: TRAIN_STEP,
        tokens: tokens,
        layers: &layers,
        emb_fp8: &emb_fp8,
        rope_cfg: &rope,
        lr: B::from(7u64),
        master_frac,
        softmax_frac,
        // `0` is refused by `reduce::check_rsqrt_approx` clause (4a).
        accuracy_bits: zkml_proto::stark::norm::RSQRT_ACCURACY_BITS,
        row_scale_bits: zkml_proto::scale::ROW_SCALE_TARGET_BITS,
    };

    let mut p = GpuPipeline::new();
    let fwd = tr::derive_row_scales(&mut p, &setup);
    let unemb = tr::unembed_field(setup.emb_fp8, dims);
    let hb = tr::head_backward(&fwd, &unemb, &ids, dims, setup.softmax_frac);
    let bwd = tr::model_backward(&mut p, &setup, &fwd, &hb.grad_x_final, &silu_prime_spec);

    let pcs = LigeroPcs { queries: 40 };
    let emb_master = tr::master_from_shadow(&pcs, &emb_fp8, master_frac, nv + nm);
    let layer_masters: Vec<tr::LayerMasters> = layers
        .iter()
        .map(|lf| tr::LayerMasters {
            wq: lf.wq.iter().map(|w| tr::master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            wo: lf.wo.iter().map(|w| tr::master_from_shadow(&pcs, w, master_frac, nd + nm)).collect(),
            wk: lf.wk.iter().map(|w| tr::master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            wv: lf.wv.iter().map(|w| tr::master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            gate: tr::master_from_shadow(&pcs, &lf.wgate, master_frac, nm + nff),
            up: tr::master_from_shadow(&pcs, &lf.wup, master_frac, nm + nff),
            down: tr::master_from_shadow(&pcs, &lf.wdown, master_frac, nff + nm),
        })
        .collect();
    let (xf_prover, xf_c) = MultilinearPcs::<B>::commit(&pcs, &fwd.x_final, ns + nm);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, ns + nm);
    let commitments = tr::TrainStepCommitments {
        emb: emb_master.c.clone(),
        x_final: xf_c,
        x0: Some(x0_c),
        layers: layer_masters.iter().map(|l| l.commitments()).collect(),
        // UNCHAINED: this harness proves ONE step, so there is no successor to bind.
        next: None,
    };
    let anchors = tr::TrainStepProverAnchors { x_final: &xf_prover, x0: &x0_prover, next: None };

    let mut t = Transcript::new(LABEL);
    let (claims, proof) = tr::prove_train_step_sound(
        &mut p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
        &commitments, tr::Joins::ALL, &mut t,
    );
    // THE TRANSCRIPT ITSELF. One squeeze off the prover's final state is a hash
    // over everything absorbed, in order — the strongest single-scalar statement
    // available that the two arms ran the same protocol on the same values.
    let transcript_final: E = zkml_proto::goldilocks::challenge_goldilocks2(&mut t);

    let leaves: Vec<_> = layers.iter().map(tr::layer_fp8_leaf_fracs).collect();
    let deriv_tables: Vec<_> = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
    let idx = tr::model_silu_index_spec(&fwd.caps);
    let st = silu_tbl.clone();
    let silu_spec =
        move |g: B| st[zkml_proto::resident::mlp::sound::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = tr::TrainStepPublic {
        dims,
        lr: setup.lr,
        lr_frac: 0,
        master_frac,
        softmax_frac: setup.softmax_frac,
        x0_frac,
        step: TRAIN_STEP,
        tokens: tokens.commitment(TRAIN_STEP),
        layers: tr::TrainLayerView::of_captures(&fwd.caps),
        attn_rms: &fwd.attn_rms,
        mlp_rms: &fwd.mlp_rms,
        head_rms: fwd.head_rms,
        deriv_tables: &deriv_tables,
        silu_spec: &silu_spec,
        silu_prime_spec: &silu_prime_spec,
        sum_exp_int: &hb.sum_exp_int,
        sum_exp_field: &hb.sum_exp_field,
        head_tables: &hb.tables,
        leaves: &leaves,
        rope_cfg: &rope,
        joins: tr::Joins::ALL,
    };
    let mut vt = Transcript::new(LABEL);
    let verified =
        tr::verify_train_step_sound(&pcs, &commitments, &pubp, &tokens, &mut vt, &proof)
            .is_some();

    Observables {
        transcript_final,
        wprime_ats: proof.wprime_ats.clone(),
        eprime_at: proof.eprime_at,
        reveal_bytes: proof.reveal_bytes,
        master_tie_bytes: proof.master_tie_bytes,
        x0_value: claims.x0.as_ref().map(|c| c.value),
        verified,
    }
}

fn assert_same_proof(a: &Observables, b: &Observables, what: &str) {
    assert_eq!(
        a.transcript_final, b.transcript_final,
        "{what}: the FINAL TRANSCRIPT STATE differs. The instrument absorbed something, or \
         squeezed something, or moved a witness — any of which makes it part of the protocol \
         instead of a diagnostic."
    );
    assert_eq!(a.wprime_ats, b.wprime_ats, "{what}: published W' values differ");
    assert_eq!(a.eprime_at, b.eprime_at, "{what}: published E' differs");
    assert_eq!(a.reveal_bytes, b.reveal_bytes, "{what}: reveal bytes differ");
    assert_eq!(a.master_tie_bytes, b.master_tie_bytes, "{what}: master tie bytes differ");
    assert_eq!(a.x0_value, b.x0_value, "{what}: the forward chain landed elsewhere");
    assert!(a.verified && b.verified, "{what}: both arms must verify");
}

#[test]
fn grad_cap_reads_the_gradients_without_changing_the_proof() {
    // ---- ARM A: OFF (the default) -----------------------------------------
    grad_trace::set_enabled(false);
    grad_trace::reset();
    let off = run_step(20);
    assert_eq!(
        grad_trace::worst_seen(),
        0,
        "OFF BY DEFAULT: with the flag clear the instrument must not even measure — a \
         report that runs and merely declines to print still pays O(n·62) field \
         multiplications on every gradient in the step"
    );
    assert!(off.verified, "the control step must verify");

    // ---- ARM B: ON ---------------------------------------------------------
    grad_trace::set_enabled(true);
    grad_trace::reset();
    let on = run_step(20);
    let worst_cool = grad_trace::worst_seen();
    eprintln!("[I5] flag ON, softmax_frac=20: worst gradient cost {worst_cool} bits / 62");

    // 1. IT CANNOT CHANGE THE PROOF.
    assert_same_proof(&off, &on, "ZKML_GRAD_CAP");

    // 2. IT ACTUALLY READ SOMETHING. Without this, arm 1 is satisfied by an
    //    instrument that is wired up to nothing — which is the state this
    //    increment found the backward in.
    assert!(
        worst_cool > 0,
        "with the flag ON the instrument must have measured at least one gradient buffer. \
         Zero means the `report_dev` calls in resident::attn::backward_sound / \
         resident::head::backward_sound are not on the path the step takes."
    );
    // THE FIRST MEASUREMENT, recorded rather than asserted away. Most of these
    // gradients read OVER the 62-bit budget even at a 4-wide toy fixture:
    //
    //   head.bwd.grad_logits_prod  40/62   (margin  22)
    //   head.bwd.grad_nf           45/62   (margin  17)
    //   head.bwd.grad_w_unemb      66/62   (margin  -4)
    //   attn.bwd.grad_normed       63/62   (margin  -1)
    //   attn.bwd.grad_x           111/62
    //   attn.bwd.grad_attn        125/62
    //
    // That is R2's real answer: **a gradient is not a dyadic-bounded object in
    // this pipeline.** Forward activations are (declared frac, format grid,
    // reveal); gradients are pure field arithmetic that no reduction decomposes,
    // so their "shared frac" is a reading of `min_mantissa_frac`'s scan over
    // pseudo-random residues. The budget matters where a gradient meets a CAST or
    // a REVEAL, and those sites have their own guards. Asserting `<= 62` here
    // would be asserting something the protocol does not require — so the gate
    // asserts the instrument's FIDELITY instead, below.
    let names: Vec<String> = grad_trace::readings().into_iter().map(|(k, _)| k).collect();
    for want in ["attn.bwd.grad_x", "attn.bwd.grad_normed", "head.bwd.grad_nf", "head.bwd.grad_w_unemb"]
    {
        assert!(
            names.iter().any(|k| k == want),
            "the instrument must reach {want}; it read {names:?}"
        );
    }

    // ---- 3. A HOTTER GRADIENT GIVES A HOTTER READING -----------------------
    //
    // `softmax_frac` is the CE gradient's requant scale: `grad_logits` is
    // `round(exp·2^f / Σexp)·2^-f`, so raising `f` makes it a strictly finer
    // dyadic and every gradient below it coarser to represent. If the reading did
    // NOT move, the instrument would be reporting a constant and arm 2 would be
    // measuring nothing but "it ran".
    //
    // Compared on a NAMED buffer, not on the high-water mark: the mark saturates
    // on `attn.bwd.grad_attn` (which reads at the scan cap), so it would not move
    // for a change anywhere else.
    let cool_glp = grad_trace::reading_of("head.bwd.grad_logits_prod")
        .expect("the CE gradient is read");
    grad_trace::reset();
    let hot = run_step(28);
    let hot_glp = grad_trace::reading_of("head.bwd.grad_logits_prod")
        .expect("the CE gradient is read in the hot arm too");
    eprintln!(
        "[I5] head.bwd.grad_logits_prod: softmax_frac 20 -> {} bits, softmax_frac 28 -> {} bits",
        cool_glp.cost_bits(),
        hot_glp.cost_bits()
    );
    assert!(hot.verified, "the hot arm must still be a step that verifies");
    assert!(
        hot_glp.cost_bits() > cool_glp.cost_bits(),
        "a deliberately HOTTER gradient must produce a LARGER reading ({} vs {}). An \
         instrument whose number does not move with the dynamic range is not measuring the \
         dynamic range.",
        hot_glp.cost_bits(),
        cool_glp.cost_bits()
    );
    // …and it tracked the scale EXACTLY, in a way that is explainable rather than
    // merely correlated. `grad_logits_prod[i] = round(exp_i·2^f/Σexp)·2^-f − onehot`,
    // so the shared frac is `f` and the mantissa is `|q| ≈ 2^f` (the softmax
    // weight is in [0,1)). Cost is therefore exactly `2f`, and MEASURED it is:
    // 40 bits at f=20, 56 at f=28. An instrument whose reading has a derivable
    // closed form against a knob is one that is reading the buffer.
    assert_eq!(
        (cool_glp.cost_bits(), hot_glp.cost_bits()),
        (40, 56),
        "the CE gradient's cost must be exactly 2·softmax_frac (frac f + mantissa ~2^f). \
         Anything else means the reading is not the buffer's dynamic range."
    );
    assert_eq!(
        (cool_glp.frac, hot_glp.frac),
        (20, 28),
        "…and the shared frac must be the requant scale itself"
    );

    grad_trace::set_enabled(false);
    grad_trace::reset();
}
