//! GATE for `TRAIN_PORT_PLAN.md` I2 — the sound resident TRAINING step's
//! profiling residue.
//!
//! # Why this is an INTEGRATION test and not a lib test
//!
//! `profile`'s enable flag and its stage registry are PROCESS-GLOBAL, and
//! `profile::tests::timed_records_only_when_enabled` says so in its own comment
//! ("splitting these would race under the parallel test runner"). A residue
//! measurement has to turn profiling ON for a whole prove+verify, which under
//! `cargo test --lib` would (a) pollute the registry with whatever else is
//! running and (b) fight that test's `set_enabled(false); reset()`. Cargo gives
//! each integration-test target its own process, and this file has exactly one
//! test in it, so the registry is ours.
//!
//! # What it gates, and why a residue number needs a mutation arm
//!
//! `profile::residue` is `wall − Σ(leaf keys)`. It is trivially made to look good
//! by adding PARENT keys to the leaf set — which is why
//! `profile::TRAIN_LEAF_PREFIXES` excludes `train.*` and `head.bwd.*` (they
//! bracket `res.*` children; see that constant's doc) and why this gate has a
//! second arm: dropping ONE leaf family from the set must make the residue blow
//! up. A residue threshold with no such arm passes just as happily on a leaf set
//! that double-counts.
//!
//! MEASURED, before/after I2, at these dims: whole-run residue **64.2% → ~14%**,
//! with the two holes being `setup.commit` (the CPU Ligero commit — 0.0% keyed,
//! and for TRAINING it is re-paid every step, `TRAIN_PORT_PLAN.md` R3) and
//! `verify` (0.0% keyed, and it is O(model) per step paid by the checker, R15).

use zkml_proto::bf16::Bf16;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::gpu_pipeline::GpuPipeline;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::profile;
use zkml_proto::resident::model::faithful_inference::InferenceDims;
use zkml_proto::resident::model::train_sound as tr;
use zkml_proto::rope::RopeConfig;
use zkml_proto::transcript::Transcript;

const LABEL: &[u8] = b"train-profile-residue";

/// The whole-model gate's own weight law (powers of two — see its `mk_fp8`).
fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i + seed) % 2) as i32))).collect()
}

fn mk_emb_fp8(voc: usize, dm: usize, seed: usize) -> Vec<Fp8> {
    (0..voc * dm)
        .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i / dm + i + seed) % 3) as i32)))
        .collect()
}

/// The PUBLIC SiLU table — not a hash-derived array. See
/// `archive:verifier-boundary` finding #3: a "public spec" built from the harness's
/// own array is a statement about the harness, and the same applies to a residue
/// harness that is also a soundness fixture (it asserts `verified`).
fn silu_table() -> Vec<B> {
    zkml_proto::resident::mlp::sound::silu_public_table::<Fp8>()
}

/// `TRAIN_LEAF_PREFIXES` with one family removed — the mutation arm's leaf set.
fn without<'a>(drop: &str, set: &'a [&'a str]) -> Vec<&'a str> {
    set.iter().copied().filter(|p| *p != drop).collect()
}

/// # It was QUARANTINED for one integration round, and what fixed it
///
/// This test went red on the round-7 merge — not because either branch was
/// wrong, but because the two disagreed about WHICH FRAC an RMSNorm reads. With
/// `T14_TRACE=1`:
///
/// ```text
/// [T14_TRACE] verify_inner None at validate_train_exponents:
///     RmsParam { layer: 1, which: "mlp", fault: InFrac { declared: 5, derived: 6 } }
/// ```
///
/// `vacuous-caps-fixes` T10 made `RmsNormParams` a DERIVED statement, which it
/// had to: the field was absorbed nowhere and validated nowhere, and that is
/// what made the T1 field-wraparound forgery reachable (a row scale moved
/// 3046×). But it derived the cast reveal's target **ALPHABET** frac
/// (`scale::quantized_frac`, which scores the format grid off `Dyadic::dyadic()`
/// WITHOUT reducing the mantissa), while the honest prover declares
/// `rms_site -> activation_frac(x2)` — the **REALIZED** frac, the smallest at
/// which the values actually present are exact dyadics. The two differ by
/// exactly the spare factors of two the data carries, so an all-even `x2` is one
/// frac apart and an entirely honest step was REFUSED. Data-dependent, which is
/// why no lib fixture caught it: they all ran at `n_model_vars = 2`, and this is
/// the only fixture in the repo at 4/4 with `n_s_vars = 3`.
///
/// THE FIX (`scale::realized_frac` /
/// `resident::model::sound::revealed_realized_frac`) keeps T10's EQUALITY and
/// moves its right-hand side: the verifier REDUCES the reveal itself instead of
/// scoring the alphabet, at both the `attn.rms_in` and `mlp.rms_in` rows.
/// Relaxing to `declared <= alphabet` would have restored liveness by handing
/// back the attack — under-declaring IS the attack, so "declared ≤ analytic" is
/// the wrong direction on its own. The realized frac is also the SMALLER of the
/// two, i.e. the one further from the wrap. Every T10 forgery is still refused
/// at its own site
/// (`resident::model::train_sound::tests::a_forged_rmsnorm_statement_is_refused_at_its_own_site`),
/// and the all-even branch this test tripped on now has a gate of its own
/// (`…::an_all_even_activation_is_not_refused`) instead of being left to chance.
#[test]
fn the_sound_training_step_is_mostly_keyed_and_the_leaf_set_is_load_bearing() {
    // Dims: L=2, s=8, d_model=16, d_ff=16, 2q/1kv, vocab=16. Big enough that the
    // per-phase shares are stable, small enough to be a test.
    let dims = InferenceDims {
        n_layers: 2,
        n_s_vars: 3,
        n_model_vars: 4,
        n_ff_vars: 4,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 4,
    };
    let (s, dm, df, dh, voc) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);

    let silu_tbl = silu_table();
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
        softmax_frac: 20,
        // `0` is refused by `reduce::check_rsqrt_approx` clause (4a).
        accuracy_bits: zkml_proto::stark::norm::RSQRT_ACCURACY_BITS,
        row_scale_bits: zkml_proto::scale::ROW_SCALE_TARGET_BITS,
    };

    // Profiling ON for the WHOLE measured window, and nothing else runs in this
    // process. `reset()` first so a previous `enabled()` read cannot leak state.
    profile::set_enabled(true);
    profile::reset();
    let wall0 = std::time::Instant::now();

    let mut p = GpuPipeline::new();
    let fwd = tr::derive_row_scales(&mut p, &setup);
    let unemb = tr::unembed_field(setup.emb_fp8, dims);
    let hb = tr::head_backward(&fwd, &unemb, &ids, dims, setup.softmax_frac);
    // The public SiLU DERIVATIVE, a definition rather than `|v| v + v + 5` (which
    // was also what the verifier's `silu_prime_spec` was — finding #3).
    let idx = tr::model_silu_index_spec(&fwd.caps);
    let silu_prime_spec = zkml_proto::resident::mlp::sound::silu_prime_spec_public::<Fp8>(idx);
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
    let (_claims, proof) = tr::prove_train_step_sound(
        &mut p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
        &commitments, tr::Joins::ALL, &mut t,
    );

    let leaves: Vec<_> = layers.iter().map(tr::layer_fp8_leaf_fracs).collect();
    let deriv_tables: Vec<_> = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
    let silu_spec = zkml_proto::resident::mlp::sound::silu_spec_public::<Fp8>(idx);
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
    let wall = wall0.elapsed();
    profile::set_enabled(false);

    assert!(verified, "the measured step must be a step that VERIFIES");

    let (keyed, _res, frac) = profile::residue(wall, profile::TRAIN_LEAF_PREFIXES);
    let pct = 100.0 * frac;
    eprintln!(
        "[I2] wall {:.3}s keyed {:.3}s residue {pct:.1}%",
        wall.as_secs_f64(),
        keyed.as_secs_f64()
    );

    // ARM 1 — the budget. 40% against a measured ~14%: generous, because these
    // leaves are rayon-parallel regions whose sum is machine-dependent, and
    // deliberately still far under the 64.2% this measured before I2, so the
    // increment cannot silently regress.
    const BUDGET_PCT: f64 = 40.0;
    assert!(
        pct < BUDGET_PCT,
        "the sound training step's UNKEYED residue is {pct:.1}% (budget {BUDGET_PCT}%). \
         Either a hot region lost its `profile::timed`/`scope`, or a new one was added \
         without one. Run `ZKML_PROFILE=1 cargo run --release --example \
         resident_sound_train_bench` and read the PHASE lines — they say which phase."
    );

    // ARM 2 — THE MUTATION. Dropping ONE leaf family is exactly "a hot scope went
    // unkeyed", and the budget must notice.
    //
    // ASSERTED ON CALL COUNTS as well as time, and that is the point. A share of
    // wall is load-noisy: measured across runs on an idle-ish 22-core laptop the
    // `vfy.*` family swung 9.8%-35% of wall, so a threshold on it is a flaky gate
    // dressed as a measurement. Call counts are DETERMINISTIC for a fixed
    // fixture, and "the verifier family recorded zero calls" is precisely the
    // defect I2 fixed (verify measured 0.0% keyed). Time is still asserted, but
    // only as "> 0", which is all a timer can promise.
    // `fs.` joined this list on 2026-08-06: the Fiat–Shamir transcript is now a
    // leaf, and if it ever stops recording, the residue silently grows back into
    // the hole the GPU apportionment was stuck in.
    for family in ["vfy.", "res.", "commit.", "cast.", "open.", "fs."] {
        let sub = without(family, profile::TRAIN_LEAF_PREFIXES);
        let (k_without, c_without) = profile::leaf_sum(&sub);
        let (_, c_all) = profile::leaf_sum(profile::TRAIN_LEAF_PREFIXES);
        let calls = c_all - c_without;
        let time = keyed.saturating_sub(k_without);
        eprintln!(
            "[I2] family {family:<9} {calls:>6} calls, {:.4}s  ({:.1}% of keyed)",
            time.as_secs_f64(),
            100.0 * time.as_secs_f64() / keyed.as_secs_f64().max(1e-12),
        );
        assert!(
            calls > 0,
            "the `{family}` leaf family recorded ZERO calls. Either it is not on the path \
             this step takes, or its scopes were removed — and for `vfy.` specifically that \
             is exactly the 0.0%-keyed verifier I2 was written to fix."
        );
        assert!(
            time > std::time::Duration::ZERO,
            "the `{family}` leaf family recorded {calls} calls but no time"
        );
        // DROPPING THE FAMILY MUST REDUCE THE KEYED SUM.
        //
        // This asserted `residue(wall, &sub) > frac` — that dropping the family
        // RAISES the unkeyed residue. That is the same property only while the
        // residue is positive, and it is not always: `residue` is
        // `wall.saturating_sub(keyed)`, and `leaf_sum` can legitimately EXCEED
        // the wall clock, because rayon worker threads accumulate leaf time
        // concurrently. `profile.rs`'s own module doc says so — "already able to
        // out-sum the wall clock in `leaf_sum`". Once the training path was
        // parallelised, keyed passed wall on this fixture (0.052 s against
        // 0.050 s), the residue saturated to zero, and the assertion could no
        // longer fire for ANY family — a gate that had quietly become vacuous
        // rather than a defect it had caught.
        //
        // `k_without < keyed` is the same claim without the saturation: if
        // removing a family does not shrink the keyed sum, that family is
        // contributing nothing, which is exactly what this gate exists to catch.
        // It holds whether or not the leaves out-sum the wall.
        assert!(
            k_without < keyed,
            "dropping the `{family}` leaf family must REDUCE the keyed sum ({:.6}s -> {:.6}s) — \
             if it does not, that family is contributing nothing and the leaf set is decoration",
            keyed.as_secs_f64(),
            k_without.as_secs_f64()
        );
    }
    // …and the VERIFIER is not a rounding error in that set: at these dims it is
    // the second-largest family by calls after `res.`.
    let vfy_calls = {
        let (_, c_all) = profile::leaf_sum(profile::TRAIN_LEAF_PREFIXES);
        let (_, c_without) = profile::leaf_sum(&without("vfy.", profile::TRAIN_LEAF_PREFIXES));
        c_all - c_without
    };
    assert!(
        vfy_calls >= 100,
        "the `vfy.*` family recorded only {vfy_calls} calls at L=2/s=8; the verifier replays \
         every reduction the prover ran, so a small number here means most of it is still \
         unkeyed"
    );

    // ARM 3 — the STRUCTURAL contract `leaf_sum` documents: no leaf prefix may be
    // a prefix of another (that is double-counting by construction), and the
    // known PARENT families must stay out.
    let set = profile::TRAIN_LEAF_PREFIXES;
    for a in set {
        for b in set {
            if a != b {
                assert!(
                    !b.starts_with(a),
                    "leaf prefixes {a:?} and {b:?} nest — leaf_sum would double-count"
                );
            }
        }
    }
    for parent in ["train.", "head.bwd.", "bkt.", "pcs.", "inference.", "blk.", "attention."] {
        assert!(
            !set.contains(&parent),
            "{parent:?} is a PARENT key family (it brackets keyed children); adding it to the \
             leaf set inflates `keyed` without explaining one extra nanosecond"
        );
    }
}
