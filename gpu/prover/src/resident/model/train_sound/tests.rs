#![cfg(test)]
use super::*;
use crate::resident::mlp::ops::canonical;
use crate::sumcheck_ext::eval_base_at_ext as ev;

fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    // NON-ZERO on purpose: `master_from_shadow` adds one ulp at `master_frac`,
    // and a zero shadow would not round back to zero.
    // POWERS OF TWO on purpose: a non-dyadic-power weight multiplies the
    // activation's dyadic frac up at every layer, and one near-cancelling sum
    // then produces a bf16 value with a 40-bit frac, which no RMSNorm
    // certificate can carry (`activation_frac`'s note). Powers of two keep the
    // whole fixture's dynamic range inside the field.
    (0..n).map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i + seed) % 2) as i32))).collect()
}

fn mk_table(n: usize, seed: usize) -> Vec<B> {
    (0..n).map(|i| Bf16::quantize((((i + seed) % 3) + 1) as f64 * 0.125).to_field::<B>()).collect()
}

/// The whole fixture, owned.
#[derive(Clone)]
pub(crate) struct Fx {
    dims: InferenceDims,
    layers: Vec<LayerFp8>,
    emb_fp8: Vec<Fp8>,
    x0: Vec<B>,
    ids: Vec<usize>,
    rope: RopeConfig,
    silu_tbl: Vec<B>,
    lr: B,
}

impl Fx {
    /// The same fixture with a DIFFERENT input vector — the lying prover's
    /// handle for `a_forged_x0_that_is_not_the_embedding_gather_rejects`.
    fn clone_with_x0(&self, x0: Vec<B>) -> Fx {
        Fx { x0, ..self.clone() }
    }
}

/// The EMBEDDING's shadow. Distinct from [`mk_fp8`] for one reason that
/// matters: `mk_fp8`'s value depends on `i % 2`, and every row of a `dm`-wide
/// matrix with `dm` even therefore gets the IDENTICAL pattern — so the
/// embedding's rows were all equal and `gather(E, ids)` did not depend on
/// `ids` at all. No gate about token ids could have failed. Shifting the
/// exponent by the ROW makes rows differ while staying a power of two (the
/// dynamic-range constraint `mk_fp8` documents).
fn mk_emb_fp8(voc: usize, dm: usize, seed: usize) -> Vec<Fp8> {
    (0..voc * dm)
        .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i / dm + i + seed) % 3) as i32)))
        .collect()
}

pub(crate) fn fixture(nl: usize, nq: usize, nkv: usize) -> Fx {
    fixture_dims(InferenceDims {
        n_layers: nl,
        n_s_vars: 1,
        n_model_vars: 2,
        n_ff_vars: 2,
        n_dim_vars: 2,
        n_q_heads: nq,
        n_kv_heads: nkv,
        n_vocab_vars: 2,
    })
}

/// [`fixture`] at ARBITRARY dims, same weight/embedding/token laws.
///
/// The narrow default is not a neutral choice: `n_model_vars = 2` is four
/// columns, and at four columns of powers of two an activation's realized
/// frac and its alphabet's happen to coincide everywhere. That coincidence
/// is what hid the T10 alphabet-vs-realized defect from every lib gate in
/// the repo (see [`an_all_even_activation_is_not_refused`]), so the dims are
/// now a parameter rather than a constant.
pub(crate) fn fixture_dims(dims: InferenceDims) -> Fx {
    let (s, dm, df, dh, voc) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let nl = dims.n_layers;
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let silu_tbl = mk_table(mlp::SILU_TABLE_LEN, 8);
    let layers = (0..nl)
        .map(|li| LayerFp8 {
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
    // `x0` IS the embedding gather. It used to be an arbitrary vector, which
    // is precisely why `x0 = gather(E_fp8)` went unbound for so long: no
    // fixture ever satisfied the identity, so no gate could have failed on
    // it. `mk_fp8` emits 2^-4 / 2^-3 and never zero, so this is an exact
    // dyadic at frac 4 (hence `x0_frac: 4`) with no zero entry.
    let mut x0: Vec<B> = Vec::with_capacity(s * dm);
    for &tok in &ids {
        for j in 0..dm {
            x0.push(emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    Fx {
        dims,
        layers,
        emb_fp8,
        x0,
        ids,
        rope: RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0),
        silu_tbl,
        lr: B::from(7u64),
    }
}

/// The SAME fixture after an OPTIMIZER STEP — every weight tensor moved,
/// nothing else. The embedding is left alone so `x0 = gather(E)` still holds
/// and the second step is a legal step rather than a broken one.
fn fixture_after_an_optimizer_step(fx: &Fx) -> Fx {
    let mut out = fx.clone();
    // `mk_fp8` alternates two powers of two on `i % 2`, so re-seeding it does
    // NOT move the tensor — the first draft of this helper did exactly that
    // and the gate's own vacuity check caught it. Move the values instead,
    // staying on the power-of-two grid the fixture's dynamic range needs
    // (see `mk_fp8`), which is what an SGD step on this fixture produces.
    let bump = |w: &mut Vec<Fp8>, k: usize| {
        for (i, e) in w.iter_mut().enumerate() {
            if (i + k) % 3 == 0 {
                *e = Fp8::quantize(0.25);
            }
        }
    };
    for (li, l) in out.layers.iter_mut().enumerate() {
        for (h, w) in l.wq.iter_mut().enumerate() {
            bump(w, li + h);
        }
        for (h, w) in l.wo.iter_mut().enumerate() {
            bump(w, li + h + 1);
        }
        for (g, w) in l.wk.iter_mut().enumerate() {
            bump(w, li + g + 2);
        }
        for (g, w) in l.wv.iter_mut().enumerate() {
            bump(w, li + g + 3);
        }
        bump(&mut l.wgate, li + 4);
        bump(&mut l.wup, li + 5);
        bump(&mut l.wdown, li + 6);
    }
    out
}

/// **THE INVALIDATION GATE, at the system level.** A `GpuPipeline` reused
/// across two optimizer steps must run the SECOND step's model.
///
/// `GpuPipeline`'s weight registry (`upload_weight`) makes the architecture's
/// "committed weights are registered ONCE and pinned" true within a step —
/// MEASURED at real Llama-3.2-1B dims, L=1: 928 MiB of the 7.71 GiB H→D
/// stops moving. The same sentence continues "…and stay pinned across all
/// steps/tokens", and THAT half is an inference property. In training every
/// master moves each step, so a registry that outlived one would feed the
/// previous step's weights to this step's forward — and the resulting proof
/// is internally consistent and VERIFIES. Nothing else in this tree would
/// catch it: every existing gate builds a fresh pipeline per step, which is
/// precisely the configuration that cannot see the bug.
///
/// The assertion is against a run on a FRESH pipeline, so it is a statement
/// about the MODEL PROVEN and not about the registry's bookkeeping. Remove
/// `p.invalidate_weights()` from `derive_row_scales_forged` and this goes red
/// in both profiles — by panic in debug (the key check finds the content
/// moved) and by inequality in release (the check is compiled out, and the
/// forward silently runs step 1's weights).
#[test]
fn a_second_step_on_a_reused_pipeline_must_not_reuse_the_first_steps_weights() {
    let fx1 = fixture(2, 2, 1);
    let fx2 = fixture_after_an_optimizer_step(&fx1);
    assert_ne!(
        fx1.layers[0].wgate, fx2.layers[0].wgate,
        "the two steps must have different weights or this gate is vacuous"
    );
    let (s1, s2) = (fixture_setup(&fx1), fixture_setup(&fx2));

    // Step 1 then step 2, on ONE pipeline — the resident prover's own model.
    let mut p = GpuPipeline::new();
    let first = derive_row_scales(&mut p, &s1);
    let reused = derive_row_scales(&mut p, &s2);

    // The control: step 2 alone, on a pipeline that has never seen step 1.
    let mut q = GpuPipeline::new();
    let fresh = derive_row_scales(&mut q, &s2);

    assert_ne!(
        first.x_final, fresh.x_final,
        "the two steps must produce different forwards or this gate is vacuous"
    );
    assert_eq!(
        reused.x_final, fresh.x_final,
        "A STALE WEIGHT SURVIVED AN OPTIMIZER STEP. The reused pipeline proved a \
         DIFFERENT model from the one its second step was given, and the proof it \
         produces would verify against the wrong weights."
    );
    assert_eq!(reused.logits, fresh.logits, "…and the head sees it too");
    for l in 0..fx1.dims.n_layers {
        assert_eq!(reused.attn_r[l], fresh.attn_r[l], "layer {l} attn row scale");
        assert_eq!(reused.mlp_rf[l], fresh.mlp_rf[l], "layer {l} mlp row scale");
    }

    // NOT VACUOUS: the registry really was doing something across the run,
    // so "equal" above is a statement about invalidation and not about a
    // cache that never engaged.
    let (_, _, hits, hit_bytes, epochs) = p.weight_cache_stats();
    assert!(hits > 0 && hit_bytes > 0, "the registry never served a hit — nothing was tested");
    assert_eq!(epochs, 2, "one invalidation per step entered");
}

/// Everything one proven step produced, kept so the tamper gates can replay
/// the verifier standalone.
pub(crate) struct Run {
    // `pub(crate)` for the wire gates in `crate::train_wire`, which need a
    // REAL proof to round-trip: a codec gate over a hand-built struct proves
    // nothing about the shapes production emits.
    pub(crate) pcs: LigeroPcs,
    pub(crate) commitments: TrainStepCommitments,
    pub(crate) proof: TrainStepProof,
    claims: TrainStepClaims,
    fwd: ForwardCapture,
    deriv_tables: Vec<Table<B>>,
    hb: HeadBwd,
    emb_master_wide: Vec<B>,
    layer_master_wides: Vec<Vec<Vec<B>>>,
    grad_x0_h: Vec<B>,
    x_final: Vec<B>,
    p_true: Vec<Vec<Vec<B>>>,
    /// Per layer, the MLP RMSNorm's input `xc`, materialized — so a gate can
    /// re-derive that site's row scale from the buffer itself.
    xc_h: Vec<Vec<B>>,
    /// …and the attention RMSNorm's input `x`, likewise.
    attn_x_h: Vec<Vec<B>>,
    /// Every `grad_Wgate` the backward produced (the all-zero-derivative
    /// forgery's payload).
    grad_wgate: Vec<Vec<B>>,
    /// The join policy this run was PROVED under — the verifier must be
    /// handed the same one (it is a public protocol parameter).
    joins: Joins,
    /// This run's own SiLU bin spec, so [`public`] resolves the SAME public
    /// derivative spec the backward gathered through (finding #3).
    silu_idx: mlp::SiluIndexSpec,
    /// Per layer, the shipped forward's own `silu` — so a gate can show a
    /// fabricated backward really is about a different tensor.
    silu_h: Vec<Vec<B>>,
    /// NET (2), TRAINING: the PUBLIC weight-format metadata, built off the
    /// fixture's own fp8 weights.
    leaves: Vec<LayerLeafFracs>,
    /// The pipeline's transfer ledger at the end of the step — the handle
    /// the I6 A/B uses to show the lazy switch ENGAGED (on a GPU-free build
    /// lazy is otherwise value-identical, so nothing else would notice).
    ledger: crate::gpu_pipeline::TransferLedger,
    /// **THE PROVER'S FIAT–SHAMIR FINGERPRINT** — `Transcript::digest` of the
    /// record this step absorbed, taken after `prove_train_step_forged`
    /// returns. Read-only (`digest` clones the state), so it cannot perturb a
    /// challenge; the transcript itself is local to `run_cfg_lazy` and dies
    /// with it, which is why the digest and not the transcript is kept.
    ///
    /// Only [`fs_transcript_fingerprint_golden_train`] reads it. The bench's
    /// `[FINGERPRINT]` line is NOT this: it squeezes 64 bits with
    /// `challenge_field_element` — which MUTATES the transcript — prints
    /// them, and asserts nothing about either party.
    fs_prover: [u8; 32],
    /// Wall time of `prove_train_step_forged` ALONE — not the forward, the
    /// backward or the commits. The denominator the chain's cost is quoted
    /// against.
    prove_time: std::time::Duration,
    /// …and of building + committing the post-update masters, which is the
    /// SUCCESSOR's own commit brought forward, not new work in a chain.
    optimizer_time: std::time::Duration,
    /// The batch this run DECLARED, and the blinding salt of its published
    /// commitment. Owned by the run so a gate can hand the verifier the
    /// opening without carrying the fixture around — and so a gate that wants
    /// to hand it a DIFFERENT one has to say so explicitly
    /// ([`verifies_tokens`]).
    ids: Vec<usize>,
    salt: [u8; 32],
    /// Which step of a run this proof claims to be.
    step: u64,
}

/// The fixture's `x0_frac`: `mk_fp8` emits 2^-4 / 2^-3, and `x0` is the
/// embedding gather, so the input is an exact dyadic at frac 4.
const FX_X0_FRAC: u32 = 4;

const LABEL: &[u8] = b"train-step-sound";

/// **THE PUBLIC SiLU DERIVATIVE — A DEFINITION, NOT THE PROVER'S CLOSURE.**
///
/// `VERIFIER_BOUNDARY.md` finding #3's residue, closed here. What used to
/// stand in this slot was
///
/// ```ignore
/// fn silu_prime_spec(v: B) -> B { v + v + B::from(5u64) }
/// ```
///
/// an affine map handed BOTH to `model_backward_inner` (where it builds the
/// prover's `deriv_table`) and to [`TrainStepPublic::silu_prime_spec`] (where
/// `check_table_spec` holds that same table to it) — so across ~40 gates in
/// this module the check compared the prover's table against the prover's own
/// code. `resident::mlp::sound::silu_table_for`'s doc names that as the thing
/// not to do, and §5.3 of `VERIFIER_BOUNDARY.md` had already closed the twin
/// in `examples/resident_sound_train_bench.rs`.
///
/// The replacement is [`mlp::silu_prime_spec_public`]:
/// `Fp8(silu'(fp8_of_rank(i)))` over the same 256 fp8 bins and the same
/// [`mlp::silu_index`] binning the FORWARD SiLU uses, so the two MLP
/// alphabets stay tied by construction. MEASURED — see
/// [`the_affine_derivative_spec_is_not_the_public_silu_derivative`]: the
/// affine map agrees with the real derivative at **0 of 64** alphabet points.
///
/// # Why this is interned rather than a plain `fn`
///
/// The bin spec is NOT a constant of this module. Measured across the twelve
/// shapes `whole_model_sgd_step_chains_to_committed_masters` runs, the
/// fixtures' `gate_frac` is **17, 18 or 19** depending on `(L, n_q, n_kv)`,
/// and the operand-edge run moves `gate_shift` as well — a first attempt that
/// pinned one constant was refused by its own assertion at four of the twelve
/// shapes plus the edge gate. So the spec is resolved from the RUN's own
/// `model_silu_index_spec`, and leaked once per distinct bin spec so that a
/// caller can hand it to [`public`] without a local binding.
fn dspec_at(idx: mlp::SiluIndexSpec) -> &'static (dyn Fn(B) -> B + Send + Sync) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(u32, i64), &'static (dyn Fn(B) -> B + Send + Sync)>>> =
        OnceLock::new();
    let m = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = m.lock().expect("dspec cache");
    *g.entry((idx.gate_frac, idx.gate_shift)).or_insert_with(|| {
        let table = mlp::silu_prime_public_table::<Fp8>();
        let f: Box<dyn Fn(B) -> B + Send + Sync> =
            Box::new(move |v: B| table[mlp::silu_index(v, idx.gate_frac, idx.gate_shift)]);
        Box::leak(f)
    })
}

/// The affine map [`dspec_at`] replaced — kept so the gate can MEASURE the
/// distance between the two and show the old one is now refused.
fn affine_pseudo_derivative(v: B) -> B {
    v + v + B::from(5u64)
}

/// Which cross-step CHAIN link a harness run commits to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Chain {
    /// No `next`. The pre-chain protocol, and byte-identical to it.
    Off,
    /// The honest link: `next` commits `W' = W - lr·grad`, master by master,
    /// which is exactly what the next step will commit as ITS inputs.
    Honest,
    /// **THE EXECUTED ATTACK.** `next` commits the step's OWN INPUT masters —
    /// a successor that starts from weights which are not this step's output.
    /// Every root in it is a real, honestly-produced commitment, and the
    /// prover opens each one honestly; the only thing wrong is that the
    /// polynomial behind it is `W`, not `W'`.
    ForgedInputs,
}

/// `W' = W − lr·grad` for every master, committed, in [`output_claims`]
/// order. This is the OPTIMIZER, plus the commit the next step needs.
///
/// The embedding is the only interesting row: the tied master takes BOTH
/// gradients, `grad_E = scatter(grad_x0) + transpose(grad_W_unemb)`, which is
/// the buffer form of the `eprime_at = W'_scatter + W'_head − W` fold the
/// verifier checks as a scalar.
#[allow(clippy::too_many_arguments)]
fn post_update_masters(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    dims: InferenceDims,
    lr: B,
    ids: &[usize],
    emb_master: &Master<'_>,
    layer_masters: &[LayerMasters<'_>],
    bwd: &[LayerBwd],
    hb: &HeadBwd,
) -> Vec<(LigeroProverState<B>, LigeroCommitment)> {
    super::post_update_masters_wide(p, dims, lr, ids, emb_master, layer_masters, bwd, hb)
        .into_iter()
        .map(|(b, n)| MultilinearPcs::<B>::commit_owned(pcs, b, n))
        .collect()
}

pub(crate) fn run(fx: &Fx) -> Run {
    run_forged(fx, Forge::default(), None)
}

const FX_MASTER_FRAC: u32 = 20;

/// The fixture proves step 0 of a run. Gates that care about the index say so.
const FX_STEP: u64 = 0;

/// The fixture's batch-commitment blinding salt. A constant here because the
/// salt's job is to stop a THIRD PARTY confirming a guessed batch, not to
/// stop the test fixture being reproducible.
const FX_SALT: [u8; 32] = [0x5au8; 32];

/// The fixture's `lr` is `B::from(7)` — the integer 7, an exact dyadic at
/// frac 0.
const FX_LR_FRAC: u32 = 0;

/// ONE definition of the fixture's `TrainStepSetup`, so a forward-only probe
/// ([`forward_silu_idx`]) runs exactly the model the proving harness does.
fn fixture_setup(fx: &Fx) -> TrainStepSetup<'_> {
    TrainStepSetup {
        dims: fx.dims,
        x0: &fx.x0,
        x0_frac: FX_X0_FRAC, // mk_fp8 emits 2^-4 / 2^-3; x0 is now the gather
        step: FX_STEP,
        tokens: TokenOpening::new(&fx.ids, FX_SALT),
        layers: &fx.layers,
        emb_fp8: &fx.emb_fp8,
        rope_cfg: &fx.rope,
        lr: fx.lr,
        master_frac: FX_MASTER_FRAC,
        softmax_frac: 20,
        // Was `0`, at which `reduce::check_rsqrt_approx`'s clause (4) band is
        // ONE-SIDED and admits an arbitrarily small row scale. `rms_site`
        // SEARCHES `r_frac`, so the fixture absorbs the floor by picking a
        // finer grid. See `reduce::MIN_RSQRT_ACCURACY_BITS`.
        accuracy_bits: crate::stark::norm::RSQRT_ACCURACY_BITS,
        row_scale_bits: TARGET_SCALE_BITS,
    }
}

/// [`run`] with the lying-prover hooks, and with the SiLU-derivative the
/// backward actually gathers through left open (the all-zero-table forgery).
fn run_forged(fx: &Fx, forge: Forge, silu_prime: Option<&dyn Fn(B) -> B>) -> Run {
    run_cfg(fx, forge, silu_prime, Joins::ALL, None)
}

/// The full harness: lying-prover hooks, the derivative spec the backward
/// gathers through, the JOIN POLICY (shared by prover and verifier — see
/// [`Joins`]) and an optional FABRICATED forward activation.
fn run_cfg(
    fx: &Fx,
    forge: Forge,
    silu_prime: Option<&dyn Fn(B) -> B>,
    joins: Joins,
    fab: Option<FabricateSilu>,
) -> Run {
    run_cfg_lazy(fx, forge, silu_prime, joins, fab, false, false, None, Chain::Off)
}

/// [`run_cfg`] with the CE TARGETS DECOUPLED from the token ids the forward
/// gathered — the harness for finding #1's executed attack.
///
/// `ce_targets` drives the whole loss side (`onehot`, `grad_logits`, and
/// therefore every gradient and every published master update) while the
/// embedding gather, the forward chain and the DECLARED
/// `TrainStepPublic::token_ids` all stay at `fx.ids`. Nothing else differs
/// from [`run`], so the resulting step is internally self-consistent: the
/// only thing wrong with it is the statement it makes.
fn run_ce_targets(fx: &Fx, ce_targets: &[usize]) -> Run {
    run_cfg_lazy(
        fx, Forge::default(), None, Joins::ALL, None, false, false,
        Some(ce_targets), Chain::Off,
    )
}

/// [`run_cfg`] with the LAZY-MIRROR cost switch (I6).
///
/// `lazy` is per-pipeline, not process-global, so this races nothing under
/// the parallel runner — which is why the A/B lives here rather than in an
/// integration test.
fn run_cfg_lazy(
    fx: &Fx,
    forge: Forge,
    // `None` = the PUBLIC derivation at this run's own bin spec
    // ([`dspec_at`]); `Some` is a forgery gate supplying a spec that is not the
    // definition. Finding #3: it used to be a mandatory `&dyn Fn` and every
    // caller passed the prover's own affine map.
    silu_prime: Option<&dyn Fn(B) -> B>,
    joins: Joins,
    fab: Option<FabricateSilu>,
    lazy: bool,
    // WALL #5b's MLP input operand edge. Production trains with it OFF; the
    // operand-edge exponent gate turns it ON so the five rows the training
    // validator used to skip are executable.
    input_edge: bool,
    // Finding #1's hook: the CE targets, when they are NOT the token ids the
    // forward gathered. `None` = honest (targets == ids).
    ce_targets: Option<&[usize]>,
    // The cross-step chain link this run commits to.
    chain: Chain,
) -> Run {
    let dims = fx.dims;
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    // This fixture CROSSES THE VERIFIER BOUNDARY (`train_statement_of`), so
    // its `T` is the shipped one — a statement built at a `T` the auditor
    // would refuse is not a fixture, it is a false green.
    let pcs = LigeroPcs::shipped();
    let master_frac = FX_MASTER_FRAC;
    let setup = fixture_setup(fx);
    let mut p = GpuPipeline::new();
    // I6: the SOUND no-oracle mode, exactly as `resident/model/sound.rs`
    // turns it on for inference. It is a pure COST switch — the prover
    // materializes every buffer it reads host values from, so the proof is
    // the SAME proof (unlike `ZKML_TIMING_ONLY`, which stubs them with
    // ZEROS and which this composition refuses outright).
    p.set_lazy_mirror(lazy);
    let fwd =
        derive_row_scales_forged(&mut p, &setup, input_edge, forge.r_frac.unwrap_or(0));
    // FINDING #3: the derivative spec is the PUBLIC DEFINITION at this run's
    // own SiLU bin spec, unless a forgery gate supplied one.
    let silu_idx = model_silu_index_spec(&fwd.caps);
    let silu_prime: &dyn Fn(B) -> B = silu_prime.unwrap_or_else(|| dspec_at(silu_idx));
    let unemb = unembed_field(setup.emb_fp8, dims);
    let hb = head_backward_at(
        &fwd,
        &unemb,
        ce_targets.unwrap_or(&fx.ids),
        dims,
        setup.softmax_frac,
        forge.head_frac.unwrap_or(0),
    );
    let bwd =
        model_backward_inner(&mut p, &setup, &fwd, &hb.grad_x_final, silu_prime, fab);

    let emb_master = master_from_shadow(&pcs, &fx.emb_fp8, master_frac, nv + nm);
    let layer_masters: Vec<LayerMasters<'_>> = fx
        .layers
        .iter()
        .map(|lf| LayerMasters {
            wq: lf.wq.iter().map(|w| master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            wo: lf.wo.iter().map(|w| master_from_shadow(&pcs, w, master_frac, nd + nm)).collect(),
            wk: lf.wk.iter().map(|w| master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            wv: lf.wv.iter().map(|w| master_from_shadow(&pcs, w, master_frac, nm + nd)).collect(),
            gate: master_from_shadow(&pcs, &lf.wgate, master_frac, nm + nff),
            up: master_from_shadow(&pcs, &lf.wup, master_frac, nm + nff),
            down: master_from_shadow(&pcs, &lf.wdown, master_frac, nff + nm),
        })
        .collect();
    let (xf_prover, xf_c) =
        MultilinearPcs::<B>::commit(&pcs, &fwd.x_final, ns + nm);
    let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &fx.x0, ns + nm);

    // ---- the cross-step chain's OUTPUT masters. In production the optimizer
    //      produces `W'` anyway and the next step commits it anyway; here the
    //      harness does both so the gate is a real link and not a fixture. ----
    let t_opt = std::time::Instant::now();
    let owned_next: Vec<(LigeroProverState<B>, LigeroCommitment)> = match chain {
        Chain::Off | Chain::ForgedInputs => Vec::new(),
        Chain::Honest => post_update_masters(
            &mut p, &pcs, fx.dims, fx.lr, &fx.ids, &emb_master, &layer_masters, &bwd, &hb,
        ),
    };
    let optimizer_time = t_opt.elapsed();
    let (next_c, next_states) = match chain {
        Chain::Off => (None, None),
        Chain::Honest => (
            Some(owned_next.iter().map(|(_, c)| c.clone()).collect()),
            Some(owned_next.iter().map(|(s, _)| s).collect()),
        ),
        // The attack reuses the INPUT masters' own commitments and prover
        // states — no forgery machinery, and nothing malformed.
        Chain::ForgedInputs => {
            let mut c = vec![emb_master.c.clone()];
            let mut s = vec![&emb_master.prover];
            for lm in &layer_masters {
                for m in layer_masters_canonical(lm) {
                    c.push(m.c.clone());
                    s.push(&m.prover);
                }
            }
            (Some(c), Some(s))
        }
    };
    let commitments = TrainStepCommitments {
        emb: emb_master.c.clone(),
        x_final: xf_c,
        x0: joins.chain.then(|| x0_c.clone()),
        layers: layer_masters.iter().map(|l| l.commitments()).collect(),
        next: next_c,
    };
    let anchors =
        TrainStepProverAnchors { x_final: &xf_prover, x0: &x0_prover, next: next_states };

    let mut t = Transcript::new(LABEL);
    let t_prove = std::time::Instant::now();
    let (claims, proof) = prove_train_step_forged(
        &mut p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
        &commitments, joins, &mut t, forge,
    );
    let prove_time = t_prove.elapsed();
    let deriv_tables: Vec<Table<B>> = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
    let layer_master_wides = layer_masters
        .iter()
        .map(|lm| {
            let mut v: Vec<Vec<B>> = Vec::new();
            for m in lm.wq.iter().chain(&lm.wo).chain(&lm.wk).chain(&lm.wv) {
                v.push(m.wide().to_vec());
            }
            v.push(lm.gate.wide().to_vec());
            v.push(lm.up.wide().to_vec());
            v.push(lm.down.wide().to_vec());
            v
        })
        .collect();
    let _ = (nq, nkv);
    let xc_h: Vec<Vec<B>> = fwd.caps.iter().map(|c| p.materialize(&c.mlp.xc)).collect();
    let attn_x_h: Vec<Vec<B>> = fwd.caps.iter().map(|c| p.materialize(&c.x)).collect();
    let grad_wgate: Vec<Vec<B>> =
        bwd.iter().map(|b| p.materialize(&b.mlp.grad_wgate)).collect();
    let silu_h: Vec<Vec<B>> = fwd.caps.iter().map(|c| p.materialize(&c.mlp.silu)).collect();
    Run {
        joins,
        silu_idx,
        xc_h,
        attn_x_h,
        grad_wgate,
        pcs,
        commitments,
        proof,
        claims,
        deriv_tables,
        grad_x0_h: bwd[0].grad_x_h.clone(),
        p_true: bwd.iter().map(|b| b.p_h.clone()).collect(),
        x_final: fwd.x_final.clone(),
        fwd,
        hb,
        emb_master_wide: emb_master.wide().to_vec(),
        layer_master_wides,
        silu_h,
        leaves: fx.layers.iter().map(layer_fp8_leaf_fracs).collect(),
        ledger: p.ledger(),
        fs_prover: t.digest(),
        prove_time,
        optimizer_time,
        ids: fx.ids.clone(),
        salt: FX_SALT,
        step: FX_STEP,
    }
}

/// `sp` — the DERIVATIVE spec. `None` = the PUBLIC derivation at the run's
/// own bin spec ([`dspec_at`]), which is what the backward gathered through;
/// `Some` is a forgery gate declaring a spec that is not the definition.
pub(crate) fn public<'a>(
    r: &'a Run,
    fx: &'a Fx,
    silu_spec: Spec<'a>,
    sp: Option<Spec<'a>>,
) -> TrainStepPublic<'a> {
    let sp: Spec<'a> = sp.unwrap_or_else(|| dspec_at(r.silu_idx));
    TrainStepPublic {
        dims: fx.dims,
        lr: fx.lr,
        // The fixture's `lr` is the INTEGER 7, i.e. an exact dyadic at frac 0.
        lr_frac: FX_LR_FRAC,
        master_frac: 20,
        softmax_frac: 20,
        x0_frac: FX_X0_FRAC,
        step: r.step,
        tokens: TokenOpening::new(&fx.ids, r.salt).commitment(r.step),
        layers: TrainLayerView::of_captures(&r.fwd.caps),
        attn_rms: &r.fwd.attn_rms,
        mlp_rms: &r.fwd.mlp_rms,
        head_rms: r.fwd.head_rms,
        deriv_tables: &r.deriv_tables,
        silu_spec,
        silu_prime_spec: sp,
        sum_exp_int: &r.hb.sum_exp_int,
        sum_exp_field: &r.hb.sum_exp_field,
        head_tables: &r.hb.tables,
        // NET (2), TRAINING: the leaf fracs come from the PUBLIC weights this
        // fixture handed the forward, never from the captures the prover
        // produced — the `silu_specs` rule applied to exponents.
        leaves: &r.leaves,
        rope_cfg: &fx.rope,
        joins: r.joins,
    }
}

/// GATE — THE DELIVERABLE (§T14): a whole-model resident SGD step that chains
/// to the COMMITTED masters, at `L ∈ {1,2,3} × {2q/1kv, 2q/2kv, 4q/2kv, 4q/1kv}`.
///
/// Everything asserted below is an `eval_base_at_ext` of a vector the TEST
/// owns (the fixture's masters, the forward capture's own buffers, an
/// independently-written scatter reference, an independently recomputed row
/// rsqrt), never of anything the prover returned.
///
/// Each of the twelve configurations is run under `catch_unwind` and reported
/// separately, so a defect that only appears at one shape does not hide the
/// other eleven — which is how the defect below was found.
///
/// # What used to block this gate, and what it actually was
///
/// This gate was `#[ignore]`d with a two-part "impossibility": that the
/// shipped forward could not carry a certified FRACTIONAL RMSNorm row scale
/// (its minimal-frac scan was said to alias over Goldilocks), and that an
/// INTEGRAL one made the RMSNorm an identity whose `n1 = fp8(x)` saturated.
/// Measurement refuted both halves:
///
/// * the forward's scan is no longer the aliasing one — `finest_dyadic_frac`
///   now caps magnitudes at `2^32` (`FINEST_FRAC_MAG_BITS`), the same fix
///   [`activation_frac`] applies here;
/// * the integral row scale was never integral. [`rms_site`]'s `in_frac`
///   scan was reading FIELD WRAPAROUND as success (its own doc comment now
///   carries the measurement), so six of the eight configurations were
///   passing with row scales derived from a wrapped mean-square, and the
///   seventh (`L≥2, 4q/2kv`) failed only because one such aliased residual
///   happened to land above the field's centered bound and
///   `check_rsqrt_approx` — correctly — rejected it.
///
/// With `in_frac` pinned to the activation's own frac and `r_frac` chosen by
/// the real prover/verifier pair, every configuration passes and every row
/// scale is the TRUE row rsqrt, which assertion (7) now checks independently
/// of the chooser. There was no impossibility; there was a scan reading
/// garbage.
#[test]
fn whole_model_sgd_step_chains_to_committed_masters() {
    let mut bad: Vec<String> = Vec::new();
    for &nl in &[1usize, 2, 3] {
        for &(nq, nkv) in &[(2usize, 1usize), (2, 2), (4, 2), (4, 1)] {
            let tag = format!("L={nl} nq={nq} nkv={nkv}");
            let res = std::panic::catch_unwind(|| check_one_config(nl, nq, nkv));
            if let Err(e) = res {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "<non-string panic>".into());
                eprintln!("[T14_PROBE] FAIL {tag}: {msg}");
                bad.push(format!("{tag}: {msg}"));
            } else {
                eprintln!("[T14_PROBE] ok   {tag}");
            }
        }
    }
    assert!(bad.is_empty(), "configs failed:\n  {}", bad.join("\n  "));
}

/// Assertion (7)'s worker: the certified row scale of ONE RMSNorm site is the
/// TRUE row rsqrt of the buffer that site normalized.
///
/// Recomputed here straight off the activation in `f64`, with nothing from
/// [`rms_site`], [`row_rsqrt`] or the certificate on the path — a reference
/// that shared the chooser would have accepted the wrapped mean-square that
/// blocked this gate (`r = 23` for a row whose true `1/√s` was `2.2e-3`).
fn assert_row_scale_is_true(
    tag: &str,
    site: &str,
    x: &[B],
    rms: &RmsNormParams,
    rf: &[B],
    rows: usize,
) {
    let cols = 1usize << rms.n_col;
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    assert_eq!(rf.len(), rows, "{tag} {site}: one row scale per row");
    for row in 0..rows {
        let mut ss = 0f64;
        for c in 0..cols {
            let (sg, m) = crate::wide::decompose_exact_dyadic::<B>(
                x[row * cols + c],
                rms.in_frac,
                62,
            )
            .unwrap_or_else(|| {
                panic!("{tag} {site} row {row} col {c}: the activation is not an exact \
                        dyadic at the site's PUBLIC in_frac={}", rms.in_frac)
            });
            let v = (if sg { -(m as f64) } else { m as f64 }) / 2f64.powi(rms.in_frac as i32);
            ss += v * v;
        }
        let s_real = ss / cols as f64 + 2f64.powi(-(ms_frac as i32));
        let (sg, rmag) = crate::wide::decompose_exact_dyadic::<B>(rf[row], rms.r_frac, 62)
            .unwrap_or_else(|| panic!("{tag} {site} row {row}: row scale is not a dyadic"));
        assert!(!sg && rmag >= 1, "{tag} {site} row {row}: row scale must be positive");
        let r_real = rmag as f64 / 2f64.powi(rms.r_frac as i32);
        // `r = round(2^k·ρ)·2^-k` with `ρ = 1/√s`, so `|r²s − 1| ≲ 1/rmag`.
        let err = (r_real * r_real * s_real - 1.0).abs();
        let bound = 2.5 / rmag as f64;
        assert!(
            err <= bound,
            "{tag} {site} row {row}: the certified row scale {r_real:.6e} is NOT the row \
             rsqrt of the buffer it normalized (true 1/√s = {:.6e}); |r²s−1| = {err:.4e} \
             exceeds the one-ulp bound {bound:.4e} (in_frac={} r_frac={} rmag={rmag})",
            1.0 / s_real.sqrt(),
            rms.in_frac,
            rms.r_frac,
        );
    }
}

fn check_one_config(nl: usize, nq: usize, nkv: usize) {
    {
        {
            let fx = fixture(nl, nq, nkv);
            let tag = format!("L={nl} nq={nq} nkv={nkv}");
            let st = fx.silu_tbl.clone();
            let r = run(&fx);
            let idx = run_silu_idx(&r);
            let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];

            // (3) every master claim is the TRUE master MLE at every point.
            for c in &r.claims.emb_master {
                assert_eq!(
                    c.value,
                    ev(&r.emb_master_wide, &c.point),
                    "tied embedding master claim must be the TRUE master MLE ({tag})"
                );
            }
            for (l, lists) in r.claims.layer_masters.iter().enumerate() {
                for (w, list) in lists.iter().enumerate() {
                    for (i, c) in list.iter().enumerate() {
                        assert_eq!(
                            c.value,
                            ev(&r.layer_master_wides[l][w], &c.point),
                            "layer {l} weight {w} master claim #{i} must be the TRUE master MLE ({tag})"
                        );
                    }
                }
            }
            // (4) the `x_final` anchor is the TRUE MLE of the shipped forward's
            //     own final activation.
            assert_eq!(
                r.claims.x_final.value,
                ev(&r.x_final, &r.claims.x_final.point),
                "x_final anchor must be the TRUE forward MLE ({tag})"
            );
            // (5) `grad_x0` — the claim the embedding scatter produced and
            //     layer 0 consumed — is the TRUE grad_x0 MLE.
            assert_eq!(
                r.claims.grad_x0.value,
                ev(&r.grad_x0_h, &r.claims.grad_x0.point),
                "grad_x0 must chain into layer 0 as the TRUE MLE ({tag})"
            );
            // DEAD REFERENCE REMOVED. This used to build an independent
            // embedding-SCATTER of `grad_x0` under the comment "an independent
            // reference, not the prover's GEMM" — and then NEVER READ IT. No
            // compiler warning fired, because `IndexMut` counts as a use. The
            // composition gate's stated independence was fiction.
            //
            // Nothing is unproven by deleting it: the real check lives at the
            // unit level, in `resident::embed_scatter_sound::tests`'
            // `scatter_ref` (deliberately NOT a matmul, so it does not share
            // the code under test) and the gates that consume it, including
            // `forged_onehot_claim_rejects_and_is_the_only_thing_catching_it`.
            // What this composition gate genuinely asserts about the scatter is
            // (5) above — `grad_x0` chains into layer 0 as the TRUE MLE — plus
            // the end-to-end verification at (6). Claiming more than that in a
            // comment is how a fiction survives a review.
            // (6) the whole proof verifies with the verifier run STANDALONE.
            let mut vt = Transcript::new(LABEL);
            let v = verify_train_step_sound(
                &r.pcs,
                &r.commitments,
                &public(&r, &fx, &silu_spec, None),
                &opening(&r),
                &mut vt,
                &r.proof,
            )
            .unwrap_or_else(|| panic!("the honest whole-model SGD step must verify ({tag})"));
            assert_eq!(v.emb_master.len(), r.claims.emb_master.len(), "master arity ({tag})");
            for (a, b) in v.emb_master.iter().zip(&r.claims.emb_master) {
                assert_eq!((&a.point, a.value), (&b.point, b.value), "master claim ({tag})");
            }
            assert_eq!(
                (v.x_final.point.clone(), v.x_final.value),
                (r.claims.x_final.point.clone(), r.claims.x_final.value),
                "x_final anchor ({tag})"
            );
            // I4. This used to be the ONLY reveal assertion at composition
            // level — `> 0` — while every UNIT asserts an exact projection.
            // It stays (a zero would mean nothing was revealed at all) and is
            // joined by the EXACT one below.
            assert!(r.proof.reveal_bytes > 0, "the reveal-based steps are accounted ({tag})");
            assert_master_tie_matches_projection(&r, fx.dims, &tag);

            // (9) OBLIGATION 5: the VERIFIER — not this test — discharged
            //     every forward-activation claim the backward raised. What
            //     comes back is the verifier's own list of what is still
            //     open, and under `Joins::ALL` it is empty.
            assert!(
                v.forward_open.is_empty(),
                "the verifier must discharge every forward-activation claim ({tag}); still \
                 open: {:?}",
                v.forward_open.iter().map(|(n, _)| *n).collect::<Vec<_>>()
            );
            // …and the chain it discharged them into landed on the TRUE `x0`
            // MLE of the input the step was actually run on.
            let x0c = v.x0.as_ref().unwrap_or_else(|| {
                panic!("the forward chain must land on the committed x0 anchor ({tag})")
            });
            assert_eq!(
                x0c.value,
                ev(&fx.x0, &x0c.point),
                "the forward chain must land on the TRUE x0 MLE ({tag})"
            );

            // (8) every `P` anchor is the TRUE normalized-softmax MLE of the
            //     forward's own `exp`/`Σexp` — the claim the forward close
            //     reduced. (The claims themselves are checked inside the
            //     verifier; this pins the tensor they are about.)
            for (l, ph) in r.p_true.iter().enumerate() {
                for (h, pv) in ph.iter().enumerate() {
                    let cap = &r.fwd.caps[l];
                    assert_eq!(pv.len(), fx.dims.s() * fx.dims.s(), "P shape l{l} h{h} ({tag})");
                    assert_eq!(cap.attn_cap.heads[h].denom.len(), fx.dims.s(), "Σexp rows");
                }
            }

            // (7) every certified row scale — the thing the whole RMSNorm
            //     certificate is about — really is the row rsqrt of the
            //     buffer that site normalized. Independently recomputed.
            let (s, nmv) = (fx.dims.s(), fx.dims.n_model_vars);
            for l in 0..nl {
                assert_row_scale_is_true(
                    &tag, &format!("layer {l} attn"), &r.attn_x_h[l], &r.fwd.attn_rms[l],
                    &r.fwd.attn_r[l], s,
                );
                assert_row_scale_is_true(
                    &tag, &format!("layer {l} mlp"), &r.xc_h[l], &r.fwd.mlp_rms[l],
                    &r.fwd.mlp_rf[l], s,
                );
            }
            assert_row_scale_is_true(
                &tag, "head", &r.x_final, &r.fwd.head_rms, &r.fwd.head_rf, s,
            );

            // (8) THE SEAM. `derive_row_scales` must hand the forward the
            //     activation's OWN frac and let the forward derive the
            //     row-scaled one; it must NOT pre-add `r_frac`.
            //
            //     The shim that did pre-add it was correct against the
            //     pre-rework forward, which declared `x_frac` at the `n1`
            //     cast. The converted forward computes
            //     `n1_frac = scale::rowscale(x_frac, leaf_frac(r))` itself, so
            //     the shim became a DOUBLE COUNT and `n1` was over-declared by
            //     exactly `r_frac`. Nothing failed: over-declaring is
            //     value-preserving (`cast_output_is_invariant_under_the_
            //     declared_frac`), it just burns `r_frac` bits of the mantissa
            //     budget at every attention site. Which is why it needs a
            //     gate rather than a test that would have caught it anyway.
            //
            //     MUTATION CHECK: restore `let n1_frac = frac + a_rms.r_frac;`
            //     in `derive_row_scales` and pass it — this reads
            //     `x_frac + 2·r_frac` and FAILS (measured 12 vs 8 at r_frac 4).
            for l in 0..nl {
                let cap = &r.fwd.caps[l];
                // NOTE the inequality, which is a real distinction and not
                // slack: `rms.r_frac` is the frac the certificate DECLARES,
                // while `leaf_frac` returns the row scale's REDUCED exponent.
                // When `prove_rsqrt_approx` happens to return an even
                // magnitude, `rm·2^-r_frac` is the same real number as
                // `(rm/2)·2^-(r_frac-1)` and the leaf exponent is smaller
                // (measured: certificate 5, leaf 4). The forward is entitled to
                // the tighter one — that is what `leaf_frac` is for — so the
                // declaration is an upper bound, never an equality.
                let leaf = crate::scale::leaf_frac(&r.fwd.attn_r[l])
                    .expect("the row scale is a class-1 dyadic leaf")
                    .get();
                assert!(
                    leaf <= r.fwd.attn_rms[l].r_frac,
                    "layer {l}: the row scale's leaf exponent {leaf} must not exceed the \
                     certificate's declared r_frac {} ({tag})",
                    r.fwd.attn_rms[l].r_frac
                );
                assert_eq!(
                    cap.attn_cap.n1_frac,
                    cap.x_frac + leaf,
                    "layer {l}: n1_frac must be rowscale(x_frac {}, leaf_frac(r) {leaf}) \
                     exactly — the forward's own analytic rule ({tag})",
                    cap.x_frac
                );
                // …and `x_frac` must be the activation's OWN exponent. This is
                // the half that catches the caller: the assertion above is
                // about the forward's internal rule and holds whatever the
                // caller declares, because `cap.x_frac` IS the declaration.
                // Measuring the buffer is the only way to see an inflated one.
                let true_x = crate::scale::observed_frac(&r.attn_x_h[l], 62)
                    .expect("the layer input is a bounded dyadic buffer")
                    .get();
                assert_eq!(
                    cap.x_frac, true_x,
                    "layer {l}: the declared x_frac must be the layer input's own exponent \
                     {true_x}; a larger value is `derive_row_scales` pre-adding r_frac on \
                     top of the forward's derivation, which costs r_frac bits of the \
                     mantissa budget at every attention site ({tag})"
                );
            }
            let _ = nmv;
        }
    }
}

// -----------------------------------------------------------------------
// TAMPER GATES for the COMPOSITION.
//
// Every unit this module calls has its own tamper coverage; what these add is
// coverage of the joins T14 itself introduces. All four build an INTERNALLY
// SELF-CONSISTENT lying prover — the deviation is applied inside
// `prove_train_step_forged`, BEFORE the value it touches is absorbed — so the
// forged proof's transcript is correct for its own contents and the rejection
// cannot be an incidental Fiat-Shamir divergence. Where the check they target
// is one this module owns, they also MUTATION-TEST it: the same proof must go
// GREEN with that check off. Where it belongs to a unit, they say so and show
// that no composition switch rescues the forgery.
// -----------------------------------------------------------------------

/// The 1-layer 2q/2kv fixture every tamper gate forges against, plus its
/// honest public spec.
pub(crate) fn tamper_fixture() -> (Fx, impl Fn(B) -> B + Clone) {
    let fx = fixture(1, 2, 2);
    let st = fx.silu_tbl.clone();
    // RT45: the SiLU bin is a QUANTIZATION of the gate's real value, so the
    // spec carries the gate's own exponent. It comes off a FORWARD-ONLY run
    // of this same fixture — no proving, and nothing borrowed from the run
    // under test.
    let idx = forward_silu_idx(&fx);
    (fx, move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)])
}

/// The fixture's honest SiLU index spec, from a forward-only pass.
fn forward_silu_idx(fx: &Fx) -> mlp::SiluIndexSpec {
    let mut p = GpuPipeline::new();
    let fwd = derive_row_scales(&mut p, &fixture_setup(fx));
    caps_silu_idx(&fwd.caps)
}

/// …and the same read off a run that already happened.
pub(crate) fn run_silu_idx(r: &Run) -> mlp::SiluIndexSpec {
    caps_silu_idx(&r.fwd.caps)
}

/// `TrainStepPublic` carries ONE SiLU spec for the whole model where the
/// inference twin carries one per layer, and the layers' `gate_frac` DO
/// differ (measured: 18 at layer 0, 17 at layer 2 of the L=3 fixture).
///
/// The MAXIMUM is the correct single choice, UNDER A PRECONDITION: the bin is
/// a function of the VALUE, so declaring a frac FINER than a buffer's own is
/// harmless — the same value with a mantissa `2^δ` larger quantizes to the
/// same fp8 code — **while that mantissa stays inside the 62-bit budget
/// `decompose_exact_dyadic` is given**. Past it the decode fails and the
/// value re-bins to the saturating slot.
/// `silu_index_is_invariant_under_the_declared_frac` gates both sides of
/// that. So the spread is checked here rather than assumed: the layers'
/// `gate_frac`s differ by 1 on this fixture (18 at layer 0, 17 at layer 2 of
/// the L=3 one) and the mantissas are far under the budget.
///
/// `σ` has no such freedom, so it must agree outright.
///
/// **The real fix is a per-layer spec vector**, which the inference twin
/// already has (`verify_model_sound`'s `silu_specs`); `TrainStepPublic`
/// carries one for the whole model, and this is the test-side workaround for
/// that until the training path grows its own `mlp.gate` row.
/// I1 folded this into the module as [`model_silu_index_spec`] so the bench
/// and the gate cannot derive the spec differently. The doc above records
/// what it measured; the definition lives there.
fn caps_silu_idx(caps: &[LayerCapture]) -> mlp::SiluIndexSpec {
    model_silu_index_spec(caps)
}

fn delta(v: u64) -> E {
    crate::goldilocks::lift(B::from(v))
}

// -----------------------------------------------------------------------
// I4 — the composition's reveal accounting, EXACTLY.
// -----------------------------------------------------------------------

/// The dims the reveal projection is computed from, derived from the step's
/// own `InferenceDims` so the two cannot describe different models.
fn reveal_dims(d: InferenceDims) -> mlp::TrainingRevealDims {
    mlp::TrainingRevealDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
        n_dim_vars: d.n_dim_vars,
        n_vocab_vars: d.n_vocab_vars,
        n_q_heads: d.n_q_heads,
        n_kv_heads: d.n_kv_heads,
        layers: d.n_layers,
        // The composition TIES embed and unembed: `emb_fp8` is `E` and the
        // unembedding is its transpose, so ONE master and ONE cast tie.
        tied_embedding: true,
        // Unused by `master_tie_proof_bytes`; only the CE-head term reads it.
    }
}

/// The MASTER↔fp8 TIE the step actually paid must equal the closed form the
/// projection computes from the dims alone — EXACTLY, not within a factor.
///
/// This is the term `TRAIN_PORT_PLAN.md` R1 sizes at **20.81 GiB/step** for
/// tied 1B and §5(c) makes an acceptance criterion ("any deviation is a
/// defect, not a rounding"). Before I4 the composition asserted only
/// `reveal_bytes > 0`, so the number that gets quoted as the training reveal
/// cost had never been checked against a proof at all.
///
/// Only the TIE is asserted exactly, and that is deliberate:
/// `TrainingRevealProjection::total_proof_bytes` includes
/// `activation_bytes_fwd_bwd`, which its own doc flags as an ESTIMATE (the
/// backward is charged at 1× the forward). Measured at the bench fixture, the
/// total projection over-predicts the proof by ~1.28×, entirely in that term.
/// Asserting a number that is documented as an estimate would be a gate that
/// enforces a guess.
fn assert_master_tie_matches_projection(r: &Run, d: InferenceDims, tag: &str) {
    let proj = mlp::training_reveal_projection(reveal_dims(d));
    assert_eq!(
        r.proof.master_tie_bytes, proj.master_tie_proof_bytes,
        "({tag}) the master tie the step PAID must equal the projection's closed form \
         (#params {} × the FP8 tie record {} B) over {} master tensors. A mismatch means \
         either the composition is paying a tie the projection does not count (or vice \
         versa), or a master's shape moved — and it is that formula, extrapolated, that \
         produces the 20.81 GiB/step figure quoted for tied 1B.",
        proj.params,
        crate::cast::reveal_record_len::<Fp8>(),
        proj.master_tensors,
    );
    assert!(
        r.proof.master_tie_bytes > 0 && r.proof.master_tie_bytes <= r.proof.reveal_bytes,
        "({tag}) the tie is a PART of the reveal total, not a separate budget"
    );
}

/// GATE (I4): the exact projection, at several shapes, plus the MUTATION the
/// plan asks for — perturb one `MasterTie` count and show the equality fails
/// loudly rather than absorbing it.
#[test]
fn the_composition_master_tie_matches_its_projection_exactly() {
    for &(nl, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 4, 2), (3, 4, 1)] {
        let fx = fixture(nl, nq, nkv);
        let r = run(&fx);
        let tag = format!("L={nl} nq={nq} nkv={nkv}");
        assert_master_tie_matches_projection(&r, fx.dims, &tag);

        // MUTATION, exactly as the plan specifies: drop ONE `MasterTie`
        // count from the projection (here: the `Wdown` family, `count =
        // layers`) and show the equality is what notices. If this passed,
        // the assertion above would be satisfied by any projection at all.
        let full = mlp::training_reveal_projection(reveal_dims(fx.dims));
        let dm = fx.dims.dm();
        let dff = fx.dims.df();
        let mutated = full.master_tie_proof_bytes
            - nl * dff * dm * mlp::cast_proof_bytes_per_elem(); // drop Wdown
        assert_ne!(
            r.proof.master_tie_bytes, mutated,
            "MUTATION ({tag}): a projection missing the Wdown family must NOT match the \
             tie the step paid — if it does, the equality is not measuring the tie"
        );
        assert!(
            mutated < r.proof.master_tie_bytes,
            "MUTATION ({tag}): the dropped family must make the projection SMALLER, so \
             the direction of the disagreement is diagnostic"
        );
    }
}

/// The projection's tied/untied switch is load-bearing on this composition:
/// the step ties `E` and the unembedding, so an UNTIED projection counts one
/// extra `Vocab × dm` master and cannot match.
#[test]
fn an_untied_embedding_projection_does_not_match_this_tied_composition() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let mut d = reveal_dims(fx.dims);
    d.tied_embedding = false;
    let untied = mlp::training_reveal_projection(d);
    assert_ne!(
        r.proof.master_tie_bytes, untied.master_tie_proof_bytes,
        "the composition pays ONE tie for the tied embedding/unembedding; an untied \
         projection counts two and must not match"
    );
    let tied = mlp::training_reveal_projection(reveal_dims(fx.dims));
    assert_eq!(
        untied.master_tie_proof_bytes - tied.master_tie_proof_bytes,
        fx.dims.vocab() * fx.dims.dm() * mlp::cast_proof_bytes_per_elem(),
        "…and the difference is exactly one Vocab × dm tie"
    );
}

// -----------------------------------------------------------------------
// I6 — the LAZY-MIRROR cost switch on the SOUND TRAINING path.
// -----------------------------------------------------------------------

/// GATE (I6): lazy mirror is a PURE COST SWITCH — the proof is the same proof.
///
/// Seam 21: `set_lazy_mirror` had exactly one non-test caller in the tree
/// (`resident/model/sound.rs`, inference). Nothing on the training path ever
/// enabled it, so the sound training step always paid the full CPU-mirror
/// oracle and there was no device-only SOUND training measurement anywhere.
///
/// What makes it sound where `ZKML_TIMING_ONLY` is not: timing STUBS the
/// O(2ⁿ) mirrors with ZEROS, lazy COMPUTES the same values and keeps them on
/// the device, and the prover materializes exactly the ones a reveal argument
/// or a data-dependent frac genuinely needs. So the two arms must agree on
/// EVERYTHING the verifier sees, not merely both verify — two self-consistent
/// proofs of two different statements would both verify.
///
/// **On a GPU-free build this is close to a no-op** (the ops fall through to
/// the mirror), and that is exactly why it is gated HERE: this is the ungated
/// CPU model that has to exist for a switch whose win only appears under
/// `cuda_kernels` (`MEMORY: a cuda-gated test is not a test`). It fails the
/// moment lazy stops being value-preserving on either build.
#[test]
fn lazy_mirror_is_a_pure_cost_switch_on_the_sound_training_step() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    for &(nl, nq, nkv) in &[(1usize, 2usize, 1usize), (2, 4, 2)] {
        let fx = fixture(nl, nq, nkv);
        let tag = format!("L={nl} nq={nq} nkv={nkv}");
        let eager =
            run_cfg_lazy(&fx, Forge::default(), None, Joins::ALL, None, false, false, None, Chain::Off);
        let lazy =
            run_cfg_lazy(&fx, Forge::default(), None, Joins::ALL, None, true, false, None, Chain::Off);

        // The PUBLISHED values, which are the statement.
        assert_eq!(
            eager.proof.wprime_ats, lazy.proof.wprime_ats,
            "({tag}) lazy must not change any published post-update weight value"
        );
        assert_eq!(eager.proof.eprime_at, lazy.proof.eprime_at, "({tag}) E' moved");
        assert_eq!(
            eager.proof.reveal_bytes, lazy.proof.reveal_bytes,
            "({tag}) lazy must not change the reveal volume — it changes WHERE the values \
             are computed, not WHICH values are revealed"
        );
        assert_eq!(
            eager.proof.master_tie_bytes, lazy.proof.master_tie_bytes,
            "({tag}) the master tie moved"
        );

        // The FIAT–SHAMIR CHAIN. Every claim below is at a SQUEEZED point, so
        // equality of points is equality of the whole transcript up to that
        // squeeze — much stronger than "both verified".
        assert_eq!(
            (&eager.claims.x_final.point, eager.claims.x_final.value),
            (&lazy.claims.x_final.point, lazy.claims.x_final.value),
            "({tag}) the x_final anchor moved: the transcripts diverged"
        );
        assert_eq!(
            (&eager.claims.grad_x0.point, eager.claims.grad_x0.value),
            (&lazy.claims.grad_x0.point, lazy.claims.grad_x0.value),
            "({tag}) grad_x0 moved"
        );
        let (ex0, lx0) = (eager.claims.x0.as_ref(), lazy.claims.x0.as_ref());
        assert_eq!(
            ex0.map(|c| (&c.point, c.value)),
            lx0.map(|c| (&c.point, c.value)),
            "({tag}) the forward chain landed somewhere else"
        );
        assert_eq!(
            eager.claims.emb_master.len(),
            lazy.claims.emb_master.len(),
            "({tag}) tied-master claim arity"
        );
        for (a, b) in eager.claims.emb_master.iter().zip(&lazy.claims.emb_master) {
            assert_eq!((&a.point, a.value), (&b.point, b.value), "({tag}) master claim");
        }
        for (l, (ea, la)) in
            eager.claims.layer_masters.iter().zip(&lazy.claims.layer_masters).enumerate()
        {
            for (w, (e, r)) in ea.iter().zip(la).enumerate() {
                assert_eq!(e.len(), r.len(), "({tag}) layer {l} weight {w} claim arity");
                for (a, b) in e.iter().zip(r) {
                    assert_eq!(
                        (&a.point, a.value),
                        (&b.point, b.value),
                        "({tag}) layer {l} weight {w} master claim"
                    );
                }
            }
        }

        // THE SWITCH ENGAGED — and this is what stops the gate being
        // vacuous. On a GPU-FREE build the resident ops still compute their
        // oracle under lazy (only the `absent` MARK is set), so every
        // assertion above would pass just as happily with
        // `set_lazy_mirror` never called at all. MEASURED: it does not.
        // `adopt_marked` records an H→D for every adopted buffer ONLY in
        // lazy mode — "otherwise the ledger silently stops being a residency
        // proof exactly in the mode whose whole point is bus discipline" —
        // so the two arms' ledgers must differ, and by a lot.
        // THE EAGER ARM IS `ZKML_POISON_ABSENT=1`'s OWN BLAST RADIUS. That knob
        // makes `set_lazy_mirror` sticky-ON for the whole process, and `lazy` here
        // reaches the prover as exactly that argument — so under the gate
        // `run_cfg_lazy(.., false, ..)` is not an eager arm and cannot be made
        // one. The mutation guard is INVERTED rather than skipped: the gate arm
        // still fails if the poison stops reaching `set_lazy_mirror`, and every
        // equality above (values, reveal volume, the whole FS chain) runs
        // unchanged in both environments.
        if crate::gpu_pipeline::poison_absent_armed() {
            assert_eq!(
                (lazy.ledger.h2d_calls, lazy.ledger.h2d_bytes),
                (eager.ledger.h2d_calls, eager.ledger.h2d_bytes),
                "({tag}) under `ZKML_POISON_ABSENT=1` both arms ARE the lazy arm, so the \
                 ledgers must match. A difference means the poison is not reaching \
                 `set_lazy_mirror`, which is the one thing that environment is for."
            );
            assert!(
                lazy.ledger.h2d_calls > 0,
                "({tag}) …and it must be the LAZY bill, not two empty ledgers: the poison \
                 is supposed to turn the switch on, not off"
            );
        } else {
            assert!(
                lazy.ledger.h2d_calls > eager.ledger.h2d_calls,
                "({tag}) MUTATION GUARD: the lazy arm's ledger must record the adopt H→Ds the \
                 eager arm does not ({} vs {} calls). Equal ledgers mean `set_lazy_mirror` \
                 never engaged, and then every equality above is trivially true.",
                lazy.ledger.h2d_calls,
                eager.ledger.h2d_calls,
            );
            assert!(
                lazy.ledger.h2d_bytes > eager.ledger.h2d_bytes,
                "({tag}) …and the BYTES too ({} vs {})",
                lazy.ledger.h2d_bytes,
                eager.ledger.h2d_bytes,
            );
        }

        // …and BOTH verify, standalone, through the hardened entry point.
        for (r, arm) in [(&eager, "eager"), (&lazy, "lazy")] {
            let st = fx.silu_tbl.clone();
            let idx = run_silu_idx(r);
            let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
            let pubp = public(r, &fx, &spec, None);
            let mut vt = Transcript::new(LABEL);
            let v = verify_train_step_sound(
                &r.pcs, &r.commitments, &pubp, &opening(r), &mut vt, &r.proof,
            )
            .unwrap_or_else(|| panic!("({tag}) the {arm} arm must verify"));
            assert!(
                v.forward_open.is_empty(),
                "({tag}) the {arm} arm must discharge every forward claim"
            );
        }
    }
}

// -----------------------------------------------------------------------
// I7 — the BATCHED REVEAL on the resident sound TRAINING path.
// -----------------------------------------------------------------------

/// GATE (I7): a precomputed per-step [`crate::resident::spine::reveal::RevealBatch`]
/// produces a BYTE-IDENTICAL proof of the sound training step.
///
/// # What this closes, and what it deliberately does NOT
///
/// `TRAIN_PORT_PLAN.md` T-F / I7 says the resident sound paths install no
/// reveal batch and calls the fix "cheap: copy the host call site"
/// (`stark/model/backward_ext.rs`'s `self_batch` block). That call site is
/// cheap *because the host has a WITNESS-WALK HARVEST*
/// (`harvest_faithful_gqa_full_sgd_batched`) — a function that emits every
/// cast's reveal in exact prove-order WITHOUT proving. **The resident sound
/// training path has no such harvest**, and writing one means enumerating
/// every cast site in `resident::attn::sound`, `resident::mlp::sound`,
/// `resident::head::backward_sound` and the master ties, in order. The MLP half
/// of that is `resident::mlp::sound`'s cast region, which is on the plan's RED
/// list (wall #7 lever #3 moves `cast_reduce_blocked` and the down-GEMM claim
/// shape). So the production install is correctly sequenced AFTER wall #7,
/// and installing a batch harvested by PROVING TWICE would be a loss, not a
/// lever.
///
/// What is deliverable now — and is what any future harvest must satisfy — is
/// the EQUIVALENCE and the SPEC:
///
/// * the recording harvest (`start_recording`, prove-order by construction)
///   captures the step's cast list;
/// * a batch precomputed from it and installed makes the re-prove
///   byte-identical, and the batch is fully CONSUMED (`is_exhausted`) — which
///   is the assertion that catches a harvest/prove order disagreement;
/// * the cast INVENTORY (count, records, bytes) is printed, because that list
///   is the specification a witness-walk harvest is gated against.
#[test]
fn a_precomputed_reveal_batch_gives_a_byte_identical_training_step() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    use crate::resident::spine::reveal as rv;

    let fx = fixture(2, 4, 2);
    let st = fx.silu_tbl.clone();

    // ---- ARM A: the ordinary prove, RECORDING. Recording does not change
    //      the transcript (the cast site logs and then falls through to the
    //      ordinary inline absorb), so this arm IS the reference.
    rv::start_recording();
    let a = run(&fx);
    let recorded = rv::stop_recording().expect("recording was started");
    assert!(
        !recorded.is_empty(),
        "the sound training step must perform at least one reveal-based cast — an empty \
         recording means the harvest hook is not on this path"
    );

    // THE SPEC a witness-walk harvest must reproduce, printed.
    let total_records: usize = recorded.iter().map(|(_, n)| *n).sum();
    let total_bytes: usize = recorded.iter().map(|(f, _)| f.len()).sum();
    eprintln!(
        "[I7] cast inventory (L=2, 4q/2kv): {} casts, {total_records} records, \
         {total_bytes} B; sizes {:?}",
        recorded.len(),
        recorded.iter().map(|(_, n)| *n).collect::<Vec<_>>(),
    );
    // The recording IS the proof's own reveal accounting, so the two must
    // agree — otherwise the harvest is seeing a different set of casts than
    // the one the proof charges for.
    assert_eq!(
        total_bytes,
        recorded.len() * 0 + total_records * crate::cast::reveal_record_len::<Fp8>(),
        "every recorded cast must be one FP8 reveal record per element"
    );

    // ---- ARM B: re-prove with the batch INSTALLED.
    let batch = rv::batch_from_recorded(&recorded);
    assert_eq!(
        batch.remaining(),
        recorded.len(),
        "the batch must carry one entry per recorded cast"
    );
    assert!(rv::install_batch(batch).is_none(), "no batch may already be installed");
    let b = run(&fx);
    let left = rv::take_batch().expect("the batch is still installed");
    assert!(
        left.is_exhausted(),
        "the batch must be FULLY CONSUMED: {} cast(s) were harvested but never popped, \
         which means the harvest and the prove disagree about cast order",
        left.remaining()
    );

    // ---- the two proofs are the SAME proof.
    assert_eq!(a.proof.wprime_ats, b.proof.wprime_ats, "published W' values differ");
    assert_eq!(a.proof.eprime_at, b.proof.eprime_at, "published E' differs");
    assert_eq!(a.proof.reveal_bytes, b.proof.reveal_bytes, "reveal bytes differ");
    assert_eq!(a.proof.master_tie_bytes, b.proof.master_tie_bytes, "master tie differs");
    // Every claim is at a SQUEEZED point, so equal points is equality of the
    // transcript up to that squeeze — the byte-identity the plan asks for.
    assert_eq!(
        (&a.claims.x_final.point, a.claims.x_final.value),
        (&b.claims.x_final.point, b.claims.x_final.value),
        "the x_final anchor moved: the transcripts diverged"
    );
    assert_eq!(
        (&a.claims.grad_x0.point, a.claims.grad_x0.value),
        (&b.claims.grad_x0.point, b.claims.grad_x0.value),
        "grad_x0 moved"
    );
    assert_eq!(
        a.claims.x0.as_ref().map(|c| (&c.point, c.value)),
        b.claims.x0.as_ref().map(|c| (&c.point, c.value)),
        "the forward chain landed elsewhere"
    );
    for (x, y) in a.claims.emb_master.iter().zip(&b.claims.emb_master) {
        assert_eq!((&x.point, x.value), (&y.point, y.value), "tied master claim");
    }
    for (l, (la, lb)) in
        a.claims.layer_masters.iter().zip(&b.claims.layer_masters).enumerate()
    {
        for (w, (ea, eb)) in la.iter().zip(lb).enumerate() {
            for (x, y) in ea.iter().zip(eb) {
                assert_eq!(
                    (&x.point, x.value),
                    (&y.point, y.value),
                    "layer {l} weight {w} master claim"
                );
            }
        }
    }

    // …and the batched arm VERIFIES, standalone.
    let idx = run_silu_idx(&b);
    let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&b, &fx, &spec, None);
    let mut vt = Transcript::new(LABEL);
    let v = verify_train_step_sound(&b.pcs, &b.commitments, &pubp, &opening(&b), &mut vt, &b.proof)
        .expect("the batched-reveal arm must verify");
    assert!(v.forward_open.is_empty(), "…and discharge every forward claim");
}

/// GATE (I7, the MUTATION): a batch whose digests are not the reveals'
/// digests must DIVERGE the transcript.
///
/// This is what makes the byte-identity above evidence. Without it, "the two
/// proofs match" is satisfied by a batch mechanism that is never consulted.
///
/// A PERMUTATION does not work as the mutation here, and finding that out was
/// worth the attempt: `mk_fp8`'s value depends on `(i + seed) % 2`, so the
/// fixture's masters are drawn from only TWO distinct tensors and most of the
/// step's casts reveal byte-identical content. Reversing the harvest
/// therefore leaves the popped digests unchanged and the transcript intact —
/// a false negative that says nothing about the mechanism. Mutating the
/// CONTENT is content-addressed and cannot be defeated by a degenerate
/// fixture.
#[test]
fn a_reveal_batch_that_is_not_the_reveals_diverges_the_transcript() {
    use crate::resident::spine::reveal as rv;
    let fx = fixture(2, 4, 2);

    rv::start_recording();
    let a = run(&fx);
    let mut recorded = rv::stop_recording().expect("recording was started");
    assert!(!recorded.is_empty(), "at least one cast");

    // Flip one byte of ONE cast's reveal buffer. The batch's digest for that
    // cast is then not the digest of the bytes the prover reveals, so the
    // absorbed digest — and every challenge after it — must change. The
    // record COUNT is untouched, so `RevealBatch::next`'s arity assert cannot
    // be what catches it: this tests the digests, not the bookkeeping.
    let (flat, _n) = &mut recorded[0];
    assert!(!flat.is_empty(), "the first cast reveals bytes");
    flat[0] ^= 0xFF;

    let batch = rv::batch_from_recorded(&recorded);
    assert!(rv::install_batch(batch).is_none());
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&fx)));
    let _ = rv::take_batch(); // always clear the thread-local

    let b = match res {
        Ok(b) => b,
        Err(_) => panic!("a wrong digest should DIVERGE the transcript, not panic"),
    };
    // Compared on the MASTER claims, not on `x_final`. `x_final`'s claim is
    // produced by the HEAD backward, which runs BEFORE most of the step's
    // casts — including the first recorded one — so corrupting cast 0 leaves
    // it untouched and the assertion would be a false negative. The master
    // claims come out of pass D (the fused ties + the SGD split), which is
    // the LAST thing the prover does, so every one of them is downstream of
    // every cast absorb.
    let pts = |r: &Run| -> Vec<Vec<E>> {
        r.claims
            .emb_master
            .iter()
            .map(|c| c.point.clone())
            .chain(
                r.claims
                    .layer_masters
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|c| c.point.clone()),
            )
            .collect()
    };
    assert_ne!(
        pts(&a),
        pts(&b),
        "a batch carrying a WRONG digest produced the SAME master claim points. Then the \
         batch is not being consulted at all, and the byte-identity gate proves nothing."
    );
}

/// GATE (I7, the BOOKKEEPING half): a batch with the wrong CHUNK COUNT for a
/// cast is refused by name rather than silently absorbed.
///
/// `RevealBatch::next` asserts the popped entry's chunk count matches the
/// cast's own `n_records`, which is the check that catches a harvest/prove
/// order disagreement between casts of DIFFERENT sizes — the failure mode a
/// witness-walk harvest will actually have.
#[test]
fn a_reveal_batch_with_the_wrong_chunk_count_is_refused_by_name() {
    use crate::resident::spine::reveal as rv;
    let fx = fixture(1, 2, 1);

    rv::start_recording();
    let _ = run(&fx);
    let recorded = rv::stop_recording().expect("recording was started");
    assert!(!recorded.is_empty());

    // One entry with a deliberately wrong number of chunk digests.
    let mut per_cast: Vec<Vec<[u8; 32]>> = vec![vec![[0u8; 32]; 7]];
    per_cast.extend(recorded.iter().skip(1).map(|_| vec![[0u8; 32]; 1]));
    assert!(rv::install_batch(rv::RevealBatch::from_per_cast(per_cast)).is_none());
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&fx)));
    let _ = rv::take_batch();
    let err = match res {
        Err(e) => e,
        Ok(_) => panic!("a chunk-count mismatch must PANIC, not be absorbed"),
    };
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("harvest/prove cast order disagree"),
        "the refusal must name the cause; got {msg:?}"
    );
}

/// The batch opening an honest auditor of this run holds.
pub(crate) fn opening(r: &Run) -> TokenOpening<'_> {
    TokenOpening::new(&r.ids, r.salt)
}

fn verifies(r: &Run, pubp: &TrainStepPublic<'_>, checks: Checks) -> bool {
    verifies_tokens(r, pubp, &opening(r), checks)
}

/// [`verifies`] with the PROOF as a parameter — the control `crate::train_wire`
/// needs, so that "the decoded proof verifies" is asserted by the same
/// predicate as "the original proof verifies" and a difference between them
/// can only be the codec.
pub(crate) fn verifies_proof(
    r: &Run,
    pubp: &TrainStepPublic<'_>,
    proof: &TrainStepProof,
) -> bool {
    let mut t = Transcript::new(LABEL);
    verify_inner(&r.pcs, &r.commitments, pubp, &opening(r), &mut t, proof, Checks::ALL)
        .is_some()
}

/// [`verifies`] with the BATCH the verifier is handed made explicit — for the
/// gates whose whole point is that it is not the run's own.
fn verifies_tokens(
    r: &Run,
    pubp: &TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    checks: Checks,
) -> bool {
    let mut t = Transcript::new(LABEL);
    verify_inner(&r.pcs, &r.commitments, pubp, tokens, &mut t, &r.proof, checks).is_some()
}

// MERGE NOTE (round 7) — read before touching
// `in_debug_the_lying_prover_refuses_the_forgery_before_it_ships`, further
// down this module.
//
// `ligero-t0-fix` DELETED that test; `worktree-agent-ae1ea7782394be2bc`
// branched earlier and still carried it. This integration KEPT it (nothing
// that names a forgery is dropped during a merge) but its doc overclaimed and
// the overclaim is recorded here rather than silently inherited.
//
// It called itself "THE DEBUG-PROFILE COMPANION to the five tamper gates that
// carry `#[cfg_attr(debug_assertions, ignore)]`" — but it exercises only the
// `fwd_gate` forgery of the five and asserts `msg.contains("must discharge")`,
// so the other four ignores rested on an UNVERIFIED claim. MEASURED, they do
// not all produce that message:
//
//     wprime       -> "master opening must reproduce the claim"   (:3025)
//     attn_split   -> "drmsnorm_reduce must discharge the grad_x claim"
//     fabricated   -> "batch_claims must discharge the RLC target"
//     fwd_gate     -> "matmul_reduce must discharge the C claim"   (the covered one)
//     forged x0    -> "matmul_reduce_bt must discharge the grad_in claim"
//
// What made the companion NECESSARY is gone: the five gates now RUN IN BOTH
// PROFILES via `profile::forged_run_or_prover_refusal` and each pins its own
// message. So this one is now redundant rather than load-bearing — it is a
// meta-test about a profile artefact, not a forgery gate — and retiring it
// costs no coverage. Left in place for a human to decide; see the merge
// commit.

/// Replay the verifier through the PUBLIC entry point under a given
/// statement-level [`VerifyPolicy`] — the two arms every I3 gate needs.
// -----------------------------------------------------------------------
// THE REUSABLE WHOLE-STEP BUILDER (step 3b).
//
// Step 3a's inventory named the train whole-step pair — `verify_train_step_sound`
// and the host `stark::model::backward_ext::verify_model_faithful_gqa_full_sgd_ext`
// (DELETED 2026-08-04; `verify_train_step_sound` is now the only whole-step
// training verifier)
// — as the only verifier pair with BOTH sides production-reachable and NEITHER
// pinned, and gave the reason: "both fixtures are ~300 lines and live in inline
// `#[cfg(test)]` modules, so neither is reusable". This is the resident side of
// the extraction. It deliberately hands out a small OWNED handle with methods
// rather than making every field of `Fx`/`Run` `pub(crate)`: a cross-module gate
// needs to prove a step and ask the verifier a question, not to reach into a
// fixture's internals.
// -----------------------------------------------------------------------

/// A proven whole-model resident SGD step, owned, with its verifier attached.
pub(crate) struct ProvenStep {
    fx: Fx,
    r: Run,
}

/// Build an HONEST proven whole-model SGD step at `L=nl`, `nq` q-heads,
/// `nkv` kv-groups. This is the same `Joins::ALL` step
/// `whole_model_sgd_step_chains_to_committed_masters` gates.
pub(crate) fn proven_train_step(nl: usize, nq: usize, nkv: usize) -> ProvenStep {
    let fx = fixture(nl, nq, nkv);
    let r = run(&fx);
    ProvenStep { fx, r }
}

/// …and one proved by a LYING prover that added `d` to published post-update
/// weight value 2 — layer 0, q-head 0's `Wq'` (index `2 + l·(2nq+2nkv+3) +
/// 2h`). This is the forgery
/// `a_tampered_wq_prime_rejects_and_no_composition_switch_rescues_it`
/// executes, exposed so a cross-family gate can apply the same SHAPE to each
/// family's own proof.
///
/// `None` means the LYING PROVER REFUSED ITS OWN FORGERY before shipping —
/// which is what happens in the DEBUG profile, where the dataflow
/// `debug_assert` at `resident/model/train_sound.rs:3025` fires one frame
/// before the proof exists. A caller must treat that as "nothing to verify",
/// not as a passing rejection; see [`crate::profile::forged_run_or_prover_refusal`].
pub(crate) fn proven_train_step_tampered_wprime(d: u64) -> Option<ProvenStep> {
    let (fx, _spec) = tamper_fixture();
    let r = crate::profile::forged_run_or_prover_refusal(
        "master opening must reproduce the claim",
        || run_forged(&fx, Forge { wprime: Some((2, delta(d))), ..Forge::default() }, None),
    )?;
    Some(ProvenStep { fx, r })
}

impl ProvenStep {
    /// Does `verify_train_step_sound` (the PROTOCOL policy — what production
    /// calls) accept this step?
    pub(crate) fn verifies(&self) -> bool {
        let st = self.fx.silu_tbl.clone();
        let idx = forward_silu_idx(&self.fx);
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(&self.r, &self.fx, &spec, None);
        let mut t = Transcript::new(LABEL);
        verify_train_step_sound(
            &self.r.pcs, &self.r.commitments, &pubp, &opening(&self.r), &mut t, &self.r.proof,
        )
        .is_some()
    }

    /// The number of layers this step trained — so a gate can state the shape
    /// it actually exercised rather than assume it.
    pub(crate) fn n_layers(&self) -> usize {
        self.fx.dims.n_layers
    }

    /// Every weight the step updated carries a master claim. Used by the
    /// cross-family gate to assert the step is a WHOLE-model one and not a
    /// single block.
    pub(crate) fn n_layer_master_groups(&self) -> usize {
        self.r.claims.layer_masters.len()
    }
}

fn verifies_under(r: &Run, pubp: &TrainStepPublic<'_>, policy: VerifyPolicy) -> bool {
    let mut t = Transcript::new(LABEL);
    verify_train_step_sound_with_policy(
        &r.pcs, &r.commitments, pubp, &opening(r), &mut t, &r.proof, policy,
    )
    .is_some()
}

// -----------------------------------------------------------------------
// I3 — the STATEMENT-LEVEL policy gates. See [`VerifyPolicy`].
// -----------------------------------------------------------------------

/// GATE (I3a): a [`Joins::NO_CHAIN`] proof PRESENTED AS A FULL ONE is refused.
///
/// This is the executed form of the module header's "a caller MUST pass
/// `Joins::ALL`". The proof here is HONEST — it is a correct proof of the
/// pre-obligation-5 statement — which is exactly why it is dangerous: it
/// carries no tamper for a downstream arithmetic check to trip over, and
/// before this increment `verify_train_step_sound` returned `Some(..)` for it.
/// The only thing that noticed was the whole-model *test* inspecting
/// `forward_open` for emptiness.
///
/// MUTATION (the two arms):
/// * [`VerifyPolicy::WEAKER_UNCHECKED`] — the policy check OFF — must ACCEPT.
///   That is the pre-increment verifier, and it proves the rejection below is
///   the policy's and not an incidental transcript divergence.
/// * [`VerifyPolicy::PROTOCOL`] must REJECT.
///
/// It also asserts the weaker arm's `forward_open` is NON-empty, i.e. the
/// accepted-under-`WEAKER` proof really is the weaker statement.
#[test]
fn a_no_chain_proof_presented_as_a_full_one_is_refused() {
    let fx = fixture(1, 2, 1);
    let st = fx.silu_tbl.clone();
    let rn = run_cfg(&fx, Forge::default(), None, Joins::NO_CHAIN, None);
    let idx = run_silu_idx(&rn);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&rn, &fx, &silu_spec, None);

    // ARM 1 — the pre-increment verifier. The NO_CHAIN proof is a VALID proof
    // of the weaker statement, so it must still go green here.
    let mut t = Transcript::new(LABEL);
    let weak = verify_train_step_sound_with_policy(
        &rn.pcs,
        &rn.commitments,
        &pubp,
        &opening(&rn),
        &mut t,
        &rn.proof,
        VerifyPolicy::WEAKER_UNCHECKED,
    );
    let weak = weak.expect(
        "MUTATION ARM: with the join policy OFF this honest NO_CHAIN proof must still \
         verify — otherwise the rejection below is not evidence about the policy",
    );
    assert!(
        !weak.forward_open.is_empty(),
        "the weaker statement must leave forward-activation claims OPEN — if this is \
         empty the fixture is not exercising the gap the policy closes"
    );

    // ARM 2 — the protocol.
    let mut t = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound(&rn.pcs, &rn.commitments, &pubp, &opening(&rn), &mut t, &rn.proof)
            .is_none(),
        "verify_train_step_sound must REFUSE anything but Joins::ALL"
    );
}

/// GATE (I3a, the converse): the policy does not reject the PROTOCOL.
#[test]
fn the_join_policy_accepts_joins_all() {
    let fx = fixture(1, 2, 1);
    let st = fx.silu_tbl.clone();
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(Joins::ALL.is_all(), "Joins::ALL must satisfy is_all()");
    assert!(!Joins::NO_CHAIN.is_all(), "Joins::NO_CHAIN must not");
    // Every single-join-off variant must be refused too — the policy is about
    // the whole set, not just `chain`.
    for (joins, tag) in [
        (Joins { h_op: false, ..Joins::ALL }, "h_op"),
        (Joins { silu: false, ..Joins::ALL }, "silu"),
        (Joins { embed_gather: false, ..Joins::ALL }, "embed_gather"),
        (Joins { n1: false, ..Joins::ALL }, "n1"),
    ] {
        assert!(!joins.is_all(), "a proof with {tag} OFF is not the protocol");
    }
    let mut t = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound(&r.pcs, &r.commitments, &pubp, &opening(&r), &mut t, &r.proof)
            .is_some(),
        "the honest Joins::ALL step must still verify through the hardened entry point"
    );
}

// -----------------------------------------------------------------------
// THE FIAT–SHAMIR FINGERPRINT GOLDEN GATE, TRAINING FAMILY.
//
// The twin of `resident::model::sound::tests::fs_transcript_fingerprint_golden`
// for the proven-TRAINING path. Read that test's doc comment for the update
// protocol — it applies verbatim, and this table moves under the same rule
// and only in a commit that declares a fingerprint break.
//
// WHO LAST MOVED IT: the PUBLIC CAUSAL MASK FACTORISATION, wire VERSION
// 8 -> 9, 2026-08-31. The training step runs the resident attention forward,
// so its wide-exp block reveal carries the residual `rho` and the absorbed
// image moves at the first masked position of the first head. The BACKWARD
// side moved nothing by itself: `stark::attn::backward_ext` and the CE softmax
// are `mask: None` sites, where `rho == delta` and `absorb_i64s` is
// byte-for-byte `absorb_u64s`.
// (The line this replaced read "born on `golden-gate-twins` (b23b6fe); never
// moved", which was already stale — `resident::model::sound`'s own banner
// records this table moving at VERSION 5 -> 6 and again at 7 -> 8.)
// -----------------------------------------------------------------------

/// SHA-256 of the whole prover FS record for one proven SGD step over
/// `fixture(n_layers, n_q_heads, n_kv_heads)`. `(L, q, kv, digest)`.
/// **RE-PINNED 2026-09-17 by the HEAD-DOMAIN REQUANT DEFAULT** (F1, Pierre's
/// product decision). The training path is RESIDENT, so it runs the same
/// attention forward and moves with it; `resident::model::sound::tests`'
/// `FS_GOLDEN` doc carries the full entry, the KL number and the reasoning
/// for NOT bumping `wire::VERSION`. Previous values:
/// `L=1 b1e2f729…`, `L=2 30e8bc54…` — recovered exactly under
/// `ZKML_REQUANT_HEAD_DOMAIN=0`.
#[cfg(not(feature = "field_k3"))]
const FS_GOLDEN_TRAIN: [(usize, usize, usize, &str); 2] = [
    (1, 2, 1, "a4ad44db074d6d9fd2212b1bcef675f2e0e73b897121c6aa5cc907f2cebe2084"),
    (2, 4, 2, "9815177d8cd5ff65ddf46144e0a8de1b550b40b7ae7c5e651955464179ca3e49"),
];
// field_k3 frames the transcript and squeezes 3 coordinates: own pins.
#[cfg(feature = "field_k3")]
const FS_GOLDEN_TRAIN: [(usize, usize, usize, &str); 2] = [
    (1, 2, 1, "ee29a3e3d0fd6264bdaa21ba2da8885f548e886180585a2d388162e070e223e6"),
    (2, 4, 2, "f12863b9e9111b338713e7cdb4bb18cddb9fea730d68d02791ac8bc0559764b9"),
];

/// **GOLDEN GATE — the training family.** Before this, the whole proven
/// TRAINING transcript was unpinned: the only fingerprint anywhere near it
/// was `resident_sound_train_bench`'s `[FINGERPRINT]` line, which squeezes 64
/// bits out with `challenge_field_element` (mutating the transcript it
/// measures), prints them, and asserts NOTHING — not that the two parties
/// agree, not that they match anything. It is a debug print, not a gate.
///
/// This pins all 256 bits of `Transcript::digest` for the PROVER and the
/// VERIFIER of a complete `prove_train_step_sound` / `verify_train_step_sound`
/// pair at two shapes, so it binds every absorb's content and order across
/// the forward, the backward, the master↔fp8 tie, the SGD update and every
/// commitment in the step.
///
/// # Determinism
///
/// No RNG: the fixture's weights and tables are seeded index arithmetic and
/// the ids are `(i·3+1) % vocab`. Two things in the record are PUBLIC
/// PROTOCOL PARAMETERS rather than incidental, and are pinned deliberately:
/// the blinding salt `FX_SALT` (which
/// `rt12_n_the_batch_salt_re_rolls_the_challenges_without_moving_the_weights`
/// proves re-rolls every challenge, so it must be fixed for a golden to
/// exist) and `Joins::ALL` (a different join policy is a different protocol
/// and a different record).
#[test]
fn fs_transcript_fingerprint_golden_train() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let mut moved = Vec::new();
    for (nl, nq, nkv, want) in FS_GOLDEN_TRAIN {
        let fx = fixture(nl, nq, nkv);
        let st = fx.silu_tbl.clone();
        let r = run(&fx);
        let idx = run_silu_idx(&r);
        let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(&r, &fx, &silu_spec, None);
        assert!(r.joins.is_all(), "L={nl}: the golden must be the PROTOCOL join policy");

        // A digest pinned off a run that did not verify would pin garbage.
        let mut vt = Transcript::new(LABEL);
        assert!(
            verify_train_step_sound(&r.pcs, &r.commitments, &pubp, &opening(&r), &mut vt, &r.proof)
                .is_some(),
            "L={nl} q={nq} kv={nkv}: the golden fixture must VERIFY"
        );

        let (p, v) = (hex32(&r.fs_prover), hex32(&vt.digest()));
        println!("FS TRAIN L={nl} q={nq} kv={nkv} ACTUAL {p}");
        assert_eq!(
            p, v,
            "L={nl} q={nq} kv={nkv}: prover and verifier walked DIFFERENT Fiat–Shamir \
             records (and the step still verified) — this is a protocol defect, not a re-pin"
        );
        if p != want {
            moved.push(format!("  L={nl} q={nq} kv={nkv}: ACTUAL {p}  PINNED {want}"));
        }
    }
    assert!(
        moved.is_empty(),
        "\nFIAT–SHAMIR FINGERPRINT MOVED (training)\n{}\n\
         If this commit does NOT declare a fingerprint break, something changed the \
         transcript by ACCIDENT: an absorb was added, dropped, reordered, or its byte \
         encoding moved. Find it, do not re-pin it — see \
         `resident::model::sound::tests::fs_transcript_fingerprint_golden`.\n",
        moved.join("\n")
    );
    assert_ne!(
        FS_GOLDEN_TRAIN[0].3, FS_GOLDEN_TRAIN[1].3,
        "the two shapes must not share a digest"
    );
}

fn hex32(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// GATE (I3b): `lr = 0` — the ACCEPTED NO-OP — is refused.
///
/// `resident::reduce::sgd_reduce`'s own doc records this: "`lr == 0` is
/// separately degenerate (it forces `W == W'`, i.e. a no-op step) and nothing
/// rejects it". The proof produced here is entirely honest and internally
/// consistent — it proves that a training step ran and changed no weight —
/// so nothing arithmetic can catch it. Only a statement-level check can.
///
/// MUTATION: [`VerifyPolicy::WEAKER_UNCHECKED`] must ACCEPT (that is the
/// pre-increment verifier, and it is what makes the defect a defect);
/// [`VerifyPolicy::PROTOCOL`] must REJECT.
#[test]
fn a_zero_learning_rate_is_refused() {
    let fx = Fx { lr: B::from(0u64), ..fixture(1, 2, 1) };
    let st = fx.silu_tbl.clone();
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);

    assert!(
        verifies_under(&r, &pubp, VerifyPolicy::WEAKER_UNCHECKED),
        "MUTATION ARM: a zero-lr step is a VALID proof of a no-op, and the pre-increment \
         verifier accepted it — if this arm fails the gate below proves nothing about lr"
    );
    // A CORRECTED CLAIM. This block used to assert that every master claim
    // equals the master MLE and call that "it really is a no-op: every
    // published `W'` value equals the master at the same point, which is the
    // whole content of the attack". That reading was wrong and the assertion
    // was vacuous: `claims.layer_masters` open the INPUT master `W`, and
    // `check_one_config` asserts this same equality for ordinary honest runs
    // at nonzero `lr`. It holds for EVERY `lr` and so demonstrates nothing
    // about `lr = 0`. Found by writing the mirror assertion in
    // `a_negative_learning_rate_is_refused` and watching it fail on a step
    // that certainly does move the weights.
    //
    // Kept, accurately labelled, because the equality IS a real invariant
    // (the opening is of the committed input master) — it is just not
    // evidence of a no-op. The no-op is established by the policy arms.
    for (i, c) in r.claims.layer_masters[0].iter().enumerate() {
        for cl in c {
            assert_eq!(
                cl.value,
                ev(&r.layer_master_wides[0][i], &cl.point),
                "the master claim opens the INPUT master (true at any lr, including 0)"
            );
        }
    }
    assert!(
        !verifies_under(&r, &pubp, VerifyPolicy::PROTOCOL),
        "verify_train_step_sound must REFUSE lr == 0: it is a proof that nothing was learned"
    );
}

/// GATE: a NEGATIVE `lr` — **a proven gradient-ASCENT step** — is refused.
///
/// Found by red-teaming the I3b increment above. `lr = 0` was closed as "a
/// proof that nothing was learned"; `lr = -7` is the same failure mode one
/// step further and strictly worse, because the weights DO move — up the
/// loss surface. Over Goldilocks `-7` is an exact dyadic like any other, so
/// the dyadic clause cannot see it: every claim is honest, every binding
/// intact, and the statement "this is a training step" is false.
///
/// Note what cannot catch this. Nothing arithmetic can — the arithmetic IS
/// consistent, that is what the mutation arm demonstrates. Nothing in the
/// transcript can — `lr` is a verifier-held public parameter and is now
/// absorbed (`TRAIN_LR_TAG`), so prover and verifier cannot even disagree
/// about it, and an ascent step still verifies. Only a statement-level check
/// on what a learning rate MEANS.
///
/// MUTATION: [`VerifyPolicy::WEAKER_UNCHECKED`] must ACCEPT (the
/// pre-fix verifier, which is what makes the defect a defect);
/// [`VerifyPolicy::PROTOCOL`] must REJECT. Deleting the `!is_negative`
/// clause in [`lr_is_wellformed`] turns the second assertion RED while the
/// positive-`lr` gates above stay green.
#[test]
fn a_negative_learning_rate_is_refused() {
    let fx = Fx { lr: B::from(0u64) - B::from(7u64), ..fixture(1, 2, 1) };
    let st = fx.silu_tbl.clone();
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);

    assert!(
        verifies_under(&r, &pubp, VerifyPolicy::WEAKER_UNCHECKED),
        "MUTATION ARM: the arithmetic of an ascent step is as consistent as a descent \
         step's — if this arm fails, the gate below proves nothing about the SIGN"
    );
    // NOTE — why there is no "and the weights moved" assertion here, and why
    // the one in `a_zero_learning_rate_is_refused` does not say what it says:
    // `claims.layer_masters` are openings of the INPUT master `W`, not of
    // `W'`. `check_one_config` asserts exactly this equality for ordinary
    // honest runs at the fixture's nonzero `lr`, so it holds for EVERY `lr`
    // and can witness neither movement nor its absence. `W'` is tied to `W`
    // through `sgd_reduce`, not through these claims. Writing the check
    // anyway is how this comment came to exist: it was asserted, it failed,
    // and the failure was the assertion being wrong rather than the code.
    assert!(
        !verifies_under(&r, &pubp, VerifyPolicy::PROTOCOL),
        "verify_train_step_sound must REFUSE a negative lr: it is a proof of gradient \
         ASCENT wearing a training step's clothes"
    );
}

/// GATE (I3b): an `lr` that is not an exact dyadic at the DECLARED public
/// `lr_frac` is refused.
///
/// Over Goldilocks every element is `m·2^-k` for some `k`, so an undeclared
/// `lr` is not a learning rate — it is a residue. `3⁻¹ mod p` is the witness:
/// a perfectly good field element, a perfectly consistent proof, and not a
/// number any optimizer would produce.
///
/// MUTATION: both arms, and the declaration is shown to be LOAD-BEARING — the
/// same honest `lr = 7` proof is refused when `lr_frac` is declared as a value
/// its magnitude cannot survive.
#[test]
fn an_lr_that_is_not_a_declared_dyadic_is_refused() {
    use ark_ff::Field as _;
    let fx = Fx { lr: B::from(3u64).inverse().expect("3 is invertible"), ..fixture(1, 2, 1) };
    let st = fx.silu_tbl.clone();
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);

    assert!(
        verifies_under(&r, &pubp, VerifyPolicy::WEAKER_UNCHECKED),
        "MUTATION ARM: the arithmetic is consistent for ANY lr, which is the point"
    );
    assert!(
        !verifies_under(&r, &pubp, VerifyPolicy::PROTOCOL),
        "lr = 3⁻¹ is not an exact dyadic at lr_frac = 0 and must be refused"
    );

    // …and the DECLARATION is what is checked, not a guess: the honest
    // integer `lr = 7` is refused the moment `lr_frac` says it is `7·2^-60`,
    // whose magnitude `7·2^60` blows the mantissa budget.
    let honest = fixture(1, 2, 1);
    let st2 = honest.silu_tbl.clone();
    let rh = run(&honest);
    let idx2 = run_silu_idx(&rh);
    let spec2 = move |g: B| st2[mlp::silu_index(g, idx2.gate_frac, idx2.gate_shift)];
    let mut ph = public(&rh, &honest, &spec2, None);
    assert!(verifies_under(&rh, &ph, VerifyPolicy::PROTOCOL), "control: lr = 7 @ frac 0");
    ph.lr_frac = 60;
    assert!(
        !verifies_under(&rh, &ph, VerifyPolicy::PROTOCOL),
        "an lr_frac the magnitude cannot survive must be refused"
    );
}

/// Was "the DEBUG-PROFILE COMPANION to the five tamper gates that carry
/// `#[cfg_attr(debug_assertions, ignore)]`". **THOSE FIVE GATES NO LONGER
/// CARRY THAT ATTRIBUTE** — they run in BOTH profiles now, each pinning its
/// own prover-refusal message through
/// [`crate::profile::forged_run_or_prover_refusal`]. So nothing rests on this
/// test any more; see the MERGE NOTE at the top of this test module for the
/// measured reason its former doc overclaimed (it exercises 1 of the 5
/// forgeries and asserts a message the other 4 do not produce).
///
/// Kept as what it actually is: a check that in a debug build the lying
/// prover trips its OWN `debug_assert` before any proof exists — one honest
/// data point about the prover's internal consistency, not a verifier gate.
/// In release there is no such assert, so it steps aside.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release-only inverse: with debug_asserts off the five tamper gates run for real"
)]
fn in_debug_the_lying_prover_refuses_the_forgery_before_it_ships() {
    let (fx, _silu_spec) = tamper_fixture();
    // The same forgery `a_forward_chain_over_an_untied_weight_rejects` uses.
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_forged(&fx, Forge { fwd_gate: Some((0, B::from(4u64))), ..Forge::default() }, None)
    }));
    std::panic::set_hook(prev);
    let err = caught.err().expect(
        "in a debug build the lying prover must trip its own debug_assert — if it now \
         SHIPS a proof, the five gates no longer need their debug ignore and it should be \
         removed",
    );
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("must discharge"),
        "the refusal must be the prover's own dataflow assert, not an unrelated panic; got: {msg}"
    );
}

/// TAMPER GATE — a tampered `E'`: the step publishes a post-update tied
/// embedding that is NOT `m − lr·(g_scatter + g_head)`.
///
/// This is the attack obligation 3 clause B exists for. `E'` is the step's
/// OUTPUT — the scalar a caller (T15) would carry into the next step — so a
/// prover free to publish any `E'` has "trained" the embedding to wherever it
/// likes while every sub-proof still checks out. The lying prover here adds δ
/// to `eprime_at` before it is absorbed, so the rest of the proof is built
/// over the forged transcript and is internally perfect.
///
/// MUTATION: with clause B off — and ONLY clause B; the tied fold and the
/// tables stay on — the identical proof VERIFIES, so the rejection above is
/// that clause and nothing else.
#[test]
fn a_tampered_eprime_rejects_and_only_the_tie_clause_rejects_it() {
    let (fx, silu_spec) = tamper_fixture();
    let r = run_forged(&fx, Forge { eprime: Some(delta(3)), ..Forge::default() }, None);
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a step that publishes a forged post-update E must NOT verify"
    );
    assert!(
        verifies(&r, &pubp, Checks { tie_eprime: false, ..Checks::ALL }),
        "MUTATION: with obligation 3's E' clause removed the forged step must go GREEN — \
         if it does not, this gate is rejecting for some other reason and proves nothing"
    );
}

/// TAMPER GATE — a tampered `Wq'[0]`: the step publishes a post-update
/// attention weight that is not `W − lr·grad_W`.
///
/// The forged value is absorbed with the others, so every downstream
/// challenge is drawn over it and the whole proof is self-consistent; what it
/// cannot fix is the master claim the SGD split induces
/// (`master#sgd = W' + lr·grad_W`), which now misses the committed fp32
/// master by δ and fails its Ligero opening INSIDE T11.
///
/// MUTATION: the catching check belongs to the unit, not to this composition,
/// so there is no switch here that should rescue it — and the gate asserts
/// that: with every composition check off it still rejects. The evidence that
/// the rejection is caused by δ (and not by the forging harness) is the
/// differential: the same harness at δ = 0 verifies.
#[test]
// BOTH PROFILES. This used to be `#[cfg_attr(debug_assertions, ignore)]`, i.e.
// it did not run on the build everyone uses. It runs in both now, via
// `profile::forged_run_or_prover_refusal`: in release the proof ships and the
// VERIFIER rejects, as the name says; in debug the lying prover trips its own
// dataflow `debug_assert` first, and the gate PINS THAT MESSAGE — this gate's
// own, measured, not inherited from a companion test. See the helper's doc.
fn a_tampered_wq_prime_rejects_and_no_composition_switch_rescues_it() {
    let (fx, silu_spec) = tamper_fixture();
    // index 2 = layer 0, q-head 0's `Wq'` (`2 + l·(2nq+2nkv+3) + 2h`).
    let honest =
        run_forged(&fx, Forge { wprime: Some((2, delta(0))), ..Forge::default() }, None);
    let hp = public(&honest, &fx, &silu_spec, None);
    assert!(
        verifies(&honest, &hp, Checks::ALL),
        "differential: the SAME forging harness at δ = 0 must verify"
    );
    let Some(r) = crate::profile::forged_run_or_prover_refusal(
        "master opening must reproduce the claim",
        || run_forged(&fx, Forge { wprime: Some((2, delta(5))), ..Forge::default() }, None),
    ) else {
        // DEBUG: refused one frame earlier by the prover's own assert at
        // `resident/model/train_sound.rs:3025`. NOTE this is NOT the "must
        // discharge" message the old single companion test pinned — four of the
        // five gates produced a different one, which is why each now pins its own.
        return;
    };
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a step that publishes a forged post-update Wq must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks::NONE),
        "the master opening inside T11 is what rejects this, so turning every COMPOSITION \
         check off must not rescue it — if it does, the composition is the only thing \
         holding the weight update and the unit's opening is not binding"
    );
}

/// TAMPER GATE — a tampered residual-split reveal: the prover claims the
/// incoming `grad_x` splits into `grad_x2 + attn.grad_x` somewhere other than
/// where it does.
///
/// The split is ONE revealed field element per layer and it is the seam
/// between the two halves of the residual — get it wrong and gradient mass
/// moves between the attention block and everything above it. It is absorbed,
/// so a post-hoc edit would only re-randomise; this forges it in the prover,
/// where the absorbed value and the proof field are the same object.
///
/// Nothing "checks" the split itself (it is a definition: the two induced
/// claims sum to the incoming one). What makes it non-free is that BOTH
/// induced claims must then be discharged — `attn_in` by T11's adjoint,
/// `gx2_a` by the `x2` batch — against buffers the prover no longer gets to
/// choose. This gate is the executed proof of that: δ ≠ 0 rejects, δ = 0
/// verifies, and no composition switch changes it.
#[test]
// BOTH PROFILES. This used to be `#[cfg_attr(debug_assertions, ignore)]`, i.e.
// it did not run on the build everyone uses. It runs in both now, via
// `profile::forged_run_or_prover_refusal`: in release the proof ships and the
// VERIFIER rejects, as the name says; in debug the lying prover trips its own
// dataflow `debug_assert` first, and the gate PINS THAT MESSAGE — this gate's
// own, measured, not inherited from a companion test. See the helper's doc.
fn a_tampered_residual_split_reveal_rejects() {
    let (fx, silu_spec) = tamper_fixture();
    let honest = run_forged(
        &fx,
        Forge { attn_split: Some((0, delta(0))), ..Forge::default() },
        None,
    );
    let hp = public(&honest, &fx, &silu_spec, None);
    assert!(
        verifies(&honest, &hp, Checks::ALL),
        "differential: the SAME forging harness at δ = 0 must verify"
    );
    let Some(r) = crate::profile::forged_run_or_prover_refusal(
        "drmsnorm_reduce must discharge the grad_x claim",
        || run_forged(&fx, Forge { attn_split: Some((0, delta(11))), ..Forge::default() }, None),
    ) else {
        // DEBUG: refused by `resident/reduce.rs:1447`. Release asserts the verifier.
        return;
    };
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a forged residual split must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks::NONE),
        "the split is discharged by the two sub-arguments it feeds, so no composition \
         switch may rescue it"
    );
}

/// TAMPER GATE — the all-zero derivative table: a prover whose backward
/// gathers through `silu' ≡ 0`, so `grad_Wgate` is identically zero and the
/// gate weights silently never update, while every sum-check in the step
/// still passes.
///
/// This is a REAL lying prover, not a mutated proof: the backward is re-run
/// with the zero derivative, so the table, the gathered values, the gradients
/// and all three MLP masters are mutually consistent. The gate asserts the
/// payload (`grad_Wgate == 0`) so the attack is known to be live.
///
/// MUTATION, and the finding it records: the check that rejects this is NOT
/// the composition's `tables` switch. A5 made
/// `resident::mlp::sound::verify_mlp_bwd_adjoint_sound` bind the derivative
/// table to its public spec on every call, so this forgery is rejected with
/// `tables` OFF as well — asserted below. What DOES accept it is a public
/// spec that agrees with the forgery (`silu' ≡ 0`), which is the honest
/// mutation of "check the table against a spec": it verifies then, proving the
/// proof is internally sound and the table-vs-spec binding is the only thing
/// standing between this prover and a free ride.
#[test]
fn an_all_zero_derivative_table_rejects_against_the_real_spec() {
    let (fx, silu_spec) = tamper_fixture();
    let zero = |_v: B| B::from(0u64);
    let r = run_forged(&fx, Forge::default(), Some(&zero));
    assert!(
        r.grad_wgate.iter().all(|g| g.iter().all(|&v| v == B::from(0u64))),
        "the forgery's payload: with silu' ≡ 0 the gate weight's gradient is identically \
         zero, i.e. this 'proven step' never updates W_gate"
    );
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a backward gathered through a forged derivative table must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks { tables: false, ..Checks::ALL }),
        "the composition's `tables` switch does NOT govern the derivative table (A5 moved \
         that check into the MLP adjoint verifier, unconditionally) — so turning it off \
         must not rescue the forgery"
    );
    let own = public(&r, &fx, &silu_spec, Some(&zero));
    assert!(
        verifies(&r, &own, Checks::ALL),
        "MUTATION: verified against the spec it actually used, the forged step VERIFIES — \
         the proof is internally consistent and only the table-vs-spec binding rejects it"
    );
}

/// **GATE (VERIFIER-BOUNDARY finding #3, the in-crate residue) — THE
/// TRAINING DERIVATIVE SPEC IS A DEFINITION, NOT THE PROVER'S CLOSURE.**
///
/// §5.3 closed the bench's copy of this and named this file's as the
/// remaining one: `fn silu_prime_spec(v: B) -> B { v + v + 5 }`, handed to
/// `model_backward_inner` (which builds the prover's `deriv_table` from it)
/// AND to `TrainStepPublic::silu_prime_spec` (which `check_table_spec` holds
/// that table to), across ~40 gates. The spec was the code under test.
///
/// It is now [`dspec_at`] = [`mlp::silu_prime_spec_public`], the DEFINITION.
/// This gate measures the distance and executes the consequence:
///
///  1. the affine map and the public derivative agree at **0 of N** of the
///     honest step's own alphabet points (printed) — not a cosmetic swap;
///  2. the honest step VERIFIES against the definition;
///  3. the SAME honest step is REFUSED when the old affine map is declared as
///     the spec — so the swap moved the binding, it did not merely rename it;
///  4. MUTATION / control: a step PROVED with the affine map and VERIFIED
///     against the affine map still verifies (that is the state this gate
///     replaces), which shows the rejection in (3) is the spec check and not
///     an incidental transcript divergence.
///
/// # Sibling sweep — `fix-one-grep-for-siblings`, and what is left
///
/// Exhaustive grep for the affine map across `src/`, `examples/`, `tests/`:
///
///  * **PRODUCTION training verify paths: 0 remain.** The three that exist —
///    this composition's gates, `examples/resident_sound_train_bench.rs`
///    (§5.3) and `tests/train_profile_residue.rs` (§5.3) — all run
///    `mlp::silu_prime_spec_public::<Fp8>`.
///  * **`resident::mlp::sound` UNIT gates: 6 sites, 2 of which do feed the same
///    closure to `verify_mlp_bwd_adjoint_sound` as its spec.** Left as they
///    are, and stated rather than quietly fixed: their subject is the ADJOINT
///    REDUCTION, not the nonlinearity — their FORWARD map is a deliberate
///    `silu_spec_stub` too — and the module already carries the definitional
///    gate (`the_public_silu_derivative_is_a_definition_not_the_provers_closure`).
///    A unit test of a reduction that runs a stub map is not a statement
///    about a model; a VERIFIER that accepts one is, and there is none.
///  * `stark/attn/ext.rs:2312` and `tests/grad_cap.rs:66` are the same shape
///    at the same level (a stub spec for a primitive's own gate).
#[test]
fn the_affine_derivative_spec_is_not_the_public_silu_derivative() {
    let (fx, silu_spec) = tamper_fixture();
    let honest = run(&fx);
    let idx = honest.silu_idx;
    let public_deriv = dspec_at(idx);

    // (1) HOW FAR APART, over the alphabet the honest backward gathered.
    let alphabet = &honest.deriv_tables[0].inputs;
    let agree = alphabet.iter().filter(|&&v| affine_pseudo_derivative(v) == public_deriv(v)).count();
    // …and over the WHOLE 256-bin fp8 alphabet the spec is defined on, so the
    // number does not depend on how few distinct gate values this fixture
    // happens to produce (four).
    let mut bins_agree = 0usize;
    for i in 0..mlp::SILU_TABLE_LEN {
        let x = mlp::fp8_of_rank(i).dequantize();
        let m = (x.abs() * 2f64.powi(idx.gate_frac as i32)).round() as u64;
        let v = crate::wide::fixed_point_to_field::<B>(x < 0.0, m, idx.gate_frac);
        if affine_pseudo_derivative(v) == public_deriv(v) {
            bins_agree += 1;
        }
    }
    println!(
        "[FINDING3-TRAIN] idx={idx:?}  run alphabet={}  affine==silu' at {agree} of those; \
         over all {} fp8 bins: {bins_agree}",
        alphabet.len(),
        mlp::SILU_TABLE_LEN
    );
    assert_eq!(bins_agree, 0, "the affine map is not the derivative at ANY fp8 bin");
    assert_eq!(
        agree, 0,
        "the affine map agrees with the public derivative somewhere — the swap would then \
         be partly cosmetic and this gate would be quoting a stale number"
    );

    // (2) the definition accepts the honest step.
    assert!(
        verifies(&honest, &public(&honest, &fx, &silu_spec, None), Checks::ALL),
        "the honest step must verify against the PUBLIC derivative"
    );

    // (3) …and the old affine "spec" now REFUSES it.
    let affine: &dyn Fn(B) -> B = &affine_pseudo_derivative;
    assert!(
        !verifies(&honest, &public(&honest, &fx, &silu_spec, Some(affine)), Checks::ALL),
        "declaring the old affine map as the public spec must REFUSE a step whose backward \
         gathered through the real derivative"
    );

    // (4) MUTATION / control — the state this gate replaces.
    let old = run_forged(&fx, Forge::default(), Some(affine));
    assert!(
        verifies(&old, &public(&old, &fx, &silu_spec, Some(affine)), Checks::ALL),
        "MUTATION: prover-closure == verifier-spec verifies, which is exactly why a spec \
         has to be a DEFINITION; if this ever stops verifying the gate above is rejecting \
         for some other reason"
    );
    assert!(
        !verifies(&old, &public(&old, &fx, &silu_spec, None), Checks::ALL),
        "and the affine-gathered step is refused by the definition"
    );
}

/// **GATE (VERIFIER-BOUNDARY §9(c)) — THE TWO SiLU SPECS NOW HAVE A WIRE
/// FORM, AND IT IS A SELECTOR OVER DERIVATIONS.**
///
/// `TrainStepPublic`'s two `&dyn Fn(B) -> B` cannot cross a wire, which is
/// one of the items blocking a `TrainStepStatement`. [`TrainSiluSpec`] is
/// three integers that RESOLVE to the definitions. This gate executes every
/// clause of the "why this is a derivation" argument in its doc:
///
///  * the wire form round-trips and an UNKNOWN discriminant is REFUSED at
///    decode, at `shape_ok`, and at BOTH resolvers — never defaulted;
///  * the two admissible formats are DIFFERENT maps (so the byte is not
///    decorative) and the forward and derivative halves are different maps;
///  * the derivative resolved from the wire form is POINTWISE IDENTICAL, over
///    all 256 fp8 bins, to the closure the live verifier uses;
///  * a real training step VERIFIES with the spec resolved from the wire form
///    — i.e. the data is sufficient, not merely well-formed;
///  * the prover-side lift REFUSES a table that is not a public SiLU (this
///    module's synthetic fixture table), so no statement can be made about a
///    nonlinearity nobody defined, and ACCEPTS the production one.
#[test]
fn the_training_silu_specs_have_a_wire_form_that_is_a_selector_over_derivations() {
    use zkml_verifier::sound_inference::{SILU_FORMAT_BF16, SILU_FORMAT_FP8};
    let (fx, silu_spec) = tamper_fixture();
    let honest = run(&fx);
    let idx = honest.silu_idx;

    // --- round trip, and the refusals -----------------------------------
    for f in [SILU_FORMAT_FP8, SILU_FORMAT_BF16] {
        let w = TrainSiluSpec { format: f, idx };
        assert!(w.shape_ok());
        assert_eq!(TrainSiluSpec::decode(&w.encode()), Some(w), "wire round trip");
        assert!(w.forward().is_some() && w.derivative().is_some());
    }
    let unknown = TrainSiluSpec { format: 2, idx };
    assert!(!unknown.shape_ok(), "an unknown discriminant must fail the structural screen");
    assert!(unknown.forward().is_none(), "…and must not DEFAULT to fp8 on the forward");
    assert!(unknown.derivative().is_none(), "…nor on the derivative");
    assert_eq!(TrainSiluSpec::decode(&unknown.encode()), None, "…nor decode at all");
    assert_eq!(TrainSiluSpec::decode(&[0, 18]), None, "a short encoding is refused");
    assert_eq!(TrainSiluSpec::decode(&[0, 1u64 << 40, 0]), None, "a gate_frac over u32 is refused");

    // --- the byte is not decorative, and the two halves differ ----------
    let fp8 = TrainSiluSpec { format: SILU_FORMAT_FP8, idx };
    let bf16 = TrainSiluSpec { format: SILU_FORMAT_BF16, idx };
    let (ff, bf, fd) = (
        fp8.forward().unwrap(),
        bf16.forward().unwrap(),
        fp8.derivative().unwrap(),
    );
    let probe: Vec<B> = (0..mlp::SILU_TABLE_LEN)
        .map(|i| {
            let x = mlp::fp8_of_rank(i).dequantize();
            let m = (x.abs() * 2f64.powi(idx.gate_frac as i32)).round() as u64;
            crate::wide::fixed_point_to_field::<B>(x < 0.0, m, idx.gate_frac)
        })
        .collect();
    let fmt_differ = probe.iter().filter(|&&v| ff(v) != bf(v)).count();
    let half_differ = probe.iter().filter(|&&v| ff(v) != fd(v)).count();
    println!(
        "[WIREFORM] fp8 vs bf16 differ at {fmt_differ}/{}; silu vs silu' differ at {half_differ}/{}",
        probe.len(),
        probe.len()
    );
    assert!(fmt_differ > 0, "the format byte must select DIFFERENT maps or it binds nothing");
    assert!(half_differ > 0, "the forward and derivative halves must be different maps");

    // --- the resolved derivative IS the live verifier's closure ---------
    let live = dspec_at(idx);
    assert!(
        probe.iter().all(|&v| fd(v) == live(v)),
        "the wire-resolved derivative must be pointwise identical to the closure the live \
         verifier uses, or the statement would be about a different protocol"
    );

    // --- and it is SUFFICIENT: a real step verifies against it ----------
    let from_wire: &dyn Fn(B) -> B = fd.as_ref();
    assert!(
        verifies(&honest, &public(&honest, &fx, &silu_spec, Some(from_wire)), Checks::ALL),
        "a real training step must verify with the derivative spec resolved from the WIRE \
         FORM alone"
    );
    let wrong: Box<dyn Fn(B) -> B + Send + Sync> = bf16.derivative().unwrap();
    let wrong_ref: &dyn Fn(B) -> B = wrong.as_ref();
    assert!(
        !verifies(&honest, &public(&honest, &fx, &silu_spec, Some(wrong_ref)), Checks::ALL),
        "…and the OTHER format must refuse it — the byte is bound by the same argument that \
         binds the gather"
    );

    // --- the prover-side lift, both directions --------------------------
    assert_eq!(
        train_silu_spec_of(&honest.fwd.caps, &fx.silu_tbl),
        None,
        "this module's fixture runs a hash-derived SiLU table on purpose; the lift must \
         REFUSE to make a statement about it rather than invent one"
    );
    assert_eq!(
        train_silu_spec_of(&honest.fwd.caps, &mlp::silu_public_table::<Fp8>()),
        Some(fp8),
        "the PRODUCTION table (bench + train_profile_residue since §5.3) must lift"
    );
    assert_eq!(
        train_silu_spec_of(&honest.fwd.caps, &mlp::silu_public_table::<crate::bf16::Bf16>()),
        Some(bf16),
        "and so must the bf16 one, to the OTHER discriminant"
    );

    // --- the absorb separates the declarations --------------------------
    let squeeze = |w: &TrainSiluSpec| {
        let mut t = Transcript::new(LABEL);
        w.absorb(&mut t);
        t.challenge_field_element::<B>()
    };
    assert_ne!(squeeze(&fp8), squeeze(&bf16), "the format byte must move the transcript");
    let moved = TrainSiluSpec {
        idx: mlp::SiluIndexSpec { gate_frac: idx.gate_frac + 1, ..idx },
        ..fp8
    };
    assert_ne!(squeeze(&fp8), squeeze(&moved), "the binning must move the transcript");
}

/// TAMPER GATE — the mutation target of the `tables` switch itself: a FORWARD
/// SiLU table that does not match its public spec.
///
/// Obligation 6 holds every prover-supplied table to a PUBLIC spec before a
/// single sub-proof is replayed; after A5 the derivative half of that is the
/// unit's job (gate above), and what is left under the composition's switch is
/// the forward table and the two-table alphabet tie. This gate is what
/// exercises it: the prover's forward table is the fixture's, the public spec
/// is that table plus one — every entry mismatches, and NOTHING in the
/// transcript moves (the spec is a function the verifier applies, not proof
/// data), so the rejection is the check and only the check.
///
/// MUTATION, and a fact the FORWARD-chain increment changed: the composition's
/// `tables` switch is no longer the ONLY thing holding the forward table.
/// Pass C runs `verify_mlp_half_sound_general`, which binds the same table to
/// the same public spec through `verify_lookup_chained_spec_ext` on every
/// call. So with `tables` off but the CHAIN on the forgery still rejects
/// (asserted — that is the new enforcer), and the composition switch's own
/// mutation now has to be taken against a proof built WITHOUT the chain, i.e.
/// the pre-increment protocol, where it verifies.
#[test]
fn a_forward_silu_table_that_misses_its_spec_rejects_and_that_is_the_tables_switch() {
    let (fx, silu_spec) = tamper_fixture();
    let r = run(&fx);
    let bad = {
        let honest = silu_spec.clone();
        move |g: B| honest(g) + B::from(1u64)
    };
    let pubp = public(&r, &fx, &bad, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a forward SiLU table that misses its public spec must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks { tables: false, ..Checks::ALL }),
        "…and with the composition's switch OFF it must STILL reject: the forward chain \
         binds the same table to the same spec (the increment's new enforcer)"
    );
    let good = public(&r, &fx, &silu_spec, None);
    assert!(verifies(&r, &good, Checks::ALL), "…and the honest spec still verifies");

    // MUTATION of the COMPOSITION's switch, taken against the pre-increment
    // protocol (no forward chain), where it is the only enforcer.
    let rn = run_cfg(&fx, Forge::default(), None, Joins::NO_CHAIN, None);
    let pn = public(&rn, &fx, &bad, None);
    assert!(!verifies(&rn, &pn, Checks::ALL), "…rejects with the switch on");
    assert!(
        verifies(&rn, &pn, Checks { tables: false, ..Checks::ALL }),
        "MUTATION: with obligation 6's forward-table check off, and no forward chain to \
         re-bind it, the same proof must go GREEN"
    );
}

/// TAMPER GATE — **THE DELIVERABLE of obligation 5**: a step whose backward
/// was run against a FABRICATED FORWARD WITNESS.
///
/// The lying prover differentiates an activation the shipped forward never
/// produced — layer 0's `silu`, one element moved by δ — and it is a real
/// prover, not a mutated proof: [`model_backward_inner`] re-runs
/// `mlp_half_backward_sound` against the fabricated buffer, so `grad_silu`,
/// `grad_up`, `grad_Wup`, `grad_Wgate`, `grad_Wdown`, `grad_normed`,
/// `grad_xc`, the residual split, `grad_x0`, the embedding scatter and every
/// published `W'` are all recomputed from it and agree with each other and
/// with the fabrication. `h = silu ⊙ up` is fabricated with it — and, since
/// the operand-edge increment, `h_op = fp8(h)` is RE-CAST from it, so the
/// forgery is internally consistent right down to the down-GEMM's operand.
/// Every sub-proof is HONEST about its own witness; the statement is false.
///
/// This is precisely the freedom obligation 5 described: *"the optimizer step
/// is the gradient of the model on SOME activation witness"*. Before this
/// increment such a prover verified. The gate executes all four arms:
///
/// * with the protocol ([`Joins::ALL`]) it REJECTS — the forward chain walks
///   the shipped capture and the fabricated `silu` claim meets the real
///   buffer inside `MlpFwdExtras::silu`'s RLC;
/// * MUTATION (isolating): the fabrication moves TWO joined buffers, `silu`
///   and — through the re-cast — `h_op`. Remove EITHER join alone and it
///   still rejects (each arm is executed, so neither join is dead weight);
///   remove BOTH, from prover and verifier alike, and the same fabrication
///   VERIFIES — so nothing else in the composition is doing the work;
/// * MUTATION (the gap): under [`Joins::NO_CHAIN`] — the protocol as it stood
///   before this increment — it VERIFIES, which is the executed evidence that
///   the gap was real and not hypothetical.
///
/// The payload is asserted first, from the NO_CHAIN run's own returned
/// claims: the `mlp.silu` claim the backward states is NOT the MLE of the
/// shipped forward's `silu`, recomputed here by the test.
#[test]
// BOTH PROFILES. This used to be `#[cfg_attr(debug_assertions, ignore)]`, i.e.
// it did not run on the build everyone uses. It runs in both now, via
// `profile::forged_run_or_prover_refusal`: in release the proof ships and the
// VERIFIER rejects, as the name says; in debug the lying prover trips its own
// dataflow `debug_assert` first, and the gate PINS THAT MESSAGE — this gate's
// own, measured, not inherited from a companion test. See the helper's doc.
fn a_fabricated_forward_activation_rejects_and_only_the_forward_join_rejects_it() {
    let (fx, silu_spec) = tamper_fixture();
    let fab = FabricateSilu { layer: 0, delta: B::from(9u64) };

    // ---- the payload, and the pre-increment protocol accepting it ----
    let rn = run_cfg(&fx, Forge::default(), None, Joins::NO_CHAIN, Some(fab));
    let pn = public(&rn, &fx, &silu_spec, None);
    // I3: the join policy is what refuses a non-`ALL` proof at the PUBLIC
    // entry point now, so this arm — which is deliberately running the weaker
    // protocol to show the gap was real — has to say so.
    let mut vt = Transcript::new(LABEL);
    let vn = verify_train_step_sound_with_policy(
        &rn.pcs,
        &rn.commitments,
        &pn,
        &opening(&rn),
        &mut vt,
        &rn.proof,
        VerifyPolicy::WEAKER_UNCHECKED,
    )
    .expect(
        "MUTATION (the gap): with no forward chain — the protocol before this \
         increment — a step whose backward differentiated a fabricated activation \
         VERIFIES. That is the hole obligation 5 described.",
    );
    let stated: Vec<&EvalClaim<E>> =
        vn.forward_open.iter().filter(|(n, _)| *n == "mlp.silu").map(|(_, c)| c).collect();
    assert_eq!(stated.len(), 1, "one stated `silu` claim (L=1)");
    assert_ne!(
        stated[0].value,
        ev(&rn.silu_h[0], &stated[0].point),
        "the forgery's payload: the `silu` claim the backward states is NOT the MLE of \
         the SHIPPED forward's own `silu` — the backward differentiated a different tensor"
    );

    // ---- the protocol rejects it ----
    let Some(r) = crate::profile::forged_run_or_prover_refusal(
        "batch_claims must discharge the RLC target",
        || run_cfg(&fx, Forge::default(), None, Joins::ALL, Some(fab)),
    ) else {
        // DEBUG: the join itself refuses, at `resident/reduce/tests.rs:76`. The
        // NO_CHAIN arm above (the executed gap) runs in BOTH profiles.
        return;
    };
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a backward run against a fabricated forward activation must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks::NONE),
        "the forward chain's join is what rejects it, so no COMPOSITION switch may rescue it"
    );

    // ---- MUTATION (isolating), part 1: EACH join alone still rejects ----
    // The fabrication moves `silu` and, through the operand-edge re-cast,
    // `h_op`. Either join on its own is enough, and both arms are executed so
    // that neither can silently become dead weight.
    for (off, what) in [
        (Joins { silu: false, ..Joins::ALL }, "h_op"),
        (Joins { h_op: false, ..Joins::ALL }, "silu"),
    ] {
        let r1 = run_cfg(&fx, Forge::default(), None, off, Some(fab));
        let p1 = public(&r1, &fx, &silu_spec, None);
        assert!(
            !verifies(&r1, &p1, Checks::ALL),
            "with only one of the two joins removed, the `{what}` join alone must still \
             reject the fabrication"
        );
    }

    // ---- MUTATION (isolating), part 2: BOTH removed and it goes GREEN ----
    let rs = run_cfg(
        &fx,
        Forge::default(),
        None,
        Joins { silu: false, h_op: false, ..Joins::ALL },
        Some(fab),
    );
    let ps = public(&rs, &fx, &silu_spec, None);
    let mut st = Transcript::new(LABEL);
    // Weaker mode again, and for the same reason: `Joins { silu: false,
    // h_op: false }` is not the protocol, and I3 made the protocol say so.
    let vs = verify_train_step_sound_with_policy(
        &rs.pcs,
        &rs.commitments,
        &ps,
        &opening(&rs),
        &mut st,
        &rs.proof,
        VerifyPolicy::WEAKER_UNCHECKED,
    )
    .expect(
        "MUTATION: with the two forward↔backward joins the fabrication touches \
         (`silu` and `h_op`) removed, the same fabrication must go GREEN — otherwise \
         this gate is not testing those joins",
    );
    // …and the verifier SAYS SO: those two are the claims it reports as still
    // undischarged, so the mutation arm's acceptance is not silent.
    let names: Vec<&str> = vs.forward_open.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        vec!["mlp.silu", "mlp.h_op"],
        "with those two joins off, `silu` and `h_op` — and ONLY those — must come back \
         as undischarged forward claims"
    );

    // ---- differential: the same harness with δ = 0 verifies ----
    let honest = run_cfg(
        &fx,
        Forge::default(),
        None,
        Joins::ALL,
        Some(FabricateSilu { layer: 0, delta: B::from(0u64) }),
    );
    let hp = public(&honest, &fx, &silu_spec, None);
    assert!(
        verifies(&honest, &hp, Checks::ALL),
        "differential: the SAME fabricating harness at δ = 0 must verify"
    );
}

/// TAMPER GATE — the FORWARD chain's weights are the master-tied ones.
///
/// The structural risk this increment introduces is not a wrong claim, it is
/// a DROPPED one: if pass C's fp8 view of `Wgate` never reached pass D's
/// fused tie, the forward chain would be multiplying by whatever matrix the
/// prover liked while every other check in the step still passed — and the
/// step's whole new statement ("this is the forward that ran") would be
/// vacuous. The lying prover here runs layer 0's forward over a `Wgate` that
/// is not the shadow of the committed master (the backward keeps the honest
/// one, so the two halves disagree only about the weight), and it must
/// reject with every composition switch off — the binding is the tie's own
/// reveal, not anything this module can turn off.
///
/// Differential: the same harness at δ = 0 verifies.
#[test]
// BOTH PROFILES. This used to be `#[cfg_attr(debug_assertions, ignore)]`, i.e.
// it did not run on the build everyone uses. It runs in both now, via
// `profile::forged_run_or_prover_refusal`: in release the proof ships and the
// VERIFIER rejects, as the name says; in debug the lying prover trips its own
// dataflow `debug_assert` first, and the gate PINS THAT MESSAGE — this gate's
// own, measured, not inherited from a companion test. See the helper's doc.
fn a_forward_chain_over_an_untied_weight_rejects() {
    let (fx, silu_spec) = tamper_fixture();
    let honest = run_forged(
        &fx,
        Forge { fwd_gate: Some((0, B::from(0u64))), ..Forge::default() },
        None,
    );
    let hp = public(&honest, &fx, &silu_spec, None);
    assert!(
        verifies(&honest, &hp, Checks::ALL),
        "differential: the SAME forging harness at δ = 0 must verify"
    );
    let Some(r) = crate::profile::forged_run_or_prover_refusal(
        "matmul_reduce must discharge the C claim",
        || run_forged(&fx, Forge { fwd_gate: Some((0, B::from(4u64))), ..Forge::default() }, None),
    ) else {
        // DEBUG: refused by `resident/reduce.rs:142`. This is the ONE forgery the
        // old single companion test covered; the other four differ.
        return;
    };
    let pubp = public(&r, &fx, &silu_spec, None);
    assert!(
        !verifies(&r, &pubp, Checks::ALL),
        "a forward chain over a weight that is not the tied master's shadow must NOT verify"
    );
    assert!(
        !verifies(&r, &pubp, Checks::NONE),
        "the fused tie's reveal is what rejects it, so no composition switch may rescue it"
    );
}

/// TAMPER GATE — the step's INPUT is the embedding of the public token ids.
///
/// The attack, and it is the sharpest one left: a prover trains on a
/// DIFFERENT input than the one it declares. Before `Joins::embed_gather`,
/// pass C landed on a COMMITTED `x0`, so the forward was pinned to a fixed
/// vector — but nothing said that vector was `E_fp8`'s rows at `token_ids`.
/// The prover commits to whatever `x0` it likes, runs an entirely honest
/// forward and backward over it, and ships a step whose every other check
/// passes: the masters open, the gradients discharge against the activations
/// that produced them, the tie is paid. The statement degrades from "I
/// trained on this prompt" to "I trained on something".
///
/// This is a LYING PROVER, not an edited proof: the forged `x0` is committed
/// and the whole step is re-run over it, so every absorb, every squeezed
/// challenge and every sub-proof is self-consistent with the lie.
///
/// Structure follows the module's other composition gates: it VERIFIES under
/// the pre-increment policy (`embed_gather: false`) — so the gap is EXECUTED,
/// not asserted — and REJECTS under `Joins::ALL`, with the differential
/// showing the honest fixture verifies under both.
///
/// MUTATION-CHECKED: making the verifier skip the gather makes this gate
/// fail, so it is load-bearing on the reduction it names.
#[test]
// BOTH PROFILES. This used to be `#[cfg_attr(debug_assertions, ignore)]`, i.e.
// it did not run on the build everyone uses. It runs in both now, via
// `profile::forged_run_or_prover_refusal`: in release the proof ships and the
// VERIFIER rejects, as the name says; in debug the lying prover trips its own
// dataflow `debug_assert` first, and the gate PINS THAT MESSAGE — this gate's
// own, measured, not inherited from a companion test. See the helper's doc.
fn a_forged_x0_that_is_not_the_embedding_gather_rejects() {
    let (fx, silu_spec) = tamper_fixture();
    let no_gather = Joins { embed_gather: false, ..Joins::ALL };

    // The forged input: a REAL gather, of the WRONG tokens.
    //
    // It must be scale-consistent, and that is not a detail. An arbitrary
    // vector (the first version of this gate) is not an exact dyadic at the
    // fracs the dataflow declares downstream, so since A1 the checked cast
    // refuses it and the PROVER panics — which proves nothing about the
    // VERIFIER, and a real adversary would simply not run that check. Taking
    // the forged input from the embedding's own alphabet keeps every
    // downstream frac honest, so the gather binding is the only thing left
    // that can object. It is also the sharper attack: "I trained on a
    // different prompt", not "I trained on noise".
    // Concretely: the gather of the ids in REVERSE order. That is a real
    // gather (so every value is on the embedding's own fp8 grid) and it
    // PERMUTES THE ROWS, so the multiset of row norms is unchanged and
    // `rms_site` derives the same `r_frac` — the declared fracs downstream
    // stay valid. Any forgery that perturbs the row norms instead makes
    // `rms_site` pick a different `r_frac`, the declared frac no longer
    // decodes, and since A1 the PROVER panics rather than the verifier
    // rejecting — which would prove nothing about the verifier.
    let dm = fx.dims.dm();
    let mut wrong = Vec::with_capacity(fx.ids.len() * dm);
    for &tok in fx.ids.iter().rev() {
        for j in 0..dm {
            wrong.push(fx.emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    let forged = fx.clone_with_x0(wrong);
    assert_ne!(forged.x0, fx.x0, "the forged input must differ from the true gather");
    assert!(forged.x0.iter().all(|v| *v != B::from(0u64)), "no zero entry");

    // Differential: the HONEST fixture verifies under both policies, so
    // neither outcome below is about the policy switch itself.
    let h_all = run_cfg(&fx, Forge::default(), None, Joins::ALL, None);
    assert!(
        verifies(&h_all, &public(&h_all, &fx, &silu_spec, None), Checks::ALL),
        "differential: the honest step verifies with the gather ON"
    );
    let h_off = run_cfg(&fx, Forge::default(), None, no_gather, None);
    assert!(
        verifies(&h_off, &public(&h_off, &fx, &silu_spec, None), Checks::ALL),
        "differential: the honest step verifies with the gather OFF"
    );

    // The gap, EXECUTED: under the pre-increment protocol the forged input is
    // accepted. This is what was shippable before this increment.
    let bad_off = run_cfg(&forged, Forge::default(), None, no_gather, None);
    assert!(
        verifies(&bad_off, &public(&bad_off, &forged, &silu_spec, None), Checks::ALL),
        "the pre-increment protocol ACCEPTS a step trained on an input that is not the \
         embedding of the public token ids — this is the gap the gather closes"
    );

    // …and closed.
    let Some(bad_on) = crate::profile::forged_run_or_prover_refusal(
        "matmul_reduce_bt must discharge the grad_in claim",
        || run_cfg(&forged, Forge::default(), None, Joins::ALL, None),
    ) else {
        // DEBUG: refused by `resident/reduce.rs:268`. The differentials and the
        // EXECUTED GAP (the pre-increment policy accepting the forged input) above
        // run in both profiles; only the closed-policy arm is release-only.
        return;
    };
    let pubp = public(&bad_on, &forged, &silu_spec, None);
    assert!(
        !verifies(&bad_on, &pubp, Checks::ALL),
        "a step whose x0 is not gather(E_fp8) at the public ids must NOT verify"
    );
    // The gather is a reduction against the committed master's own shadow, so
    // no composition switch can rescue it.
    assert!(
        !verifies(&bad_on, &pubp, Checks::NONE),
        "no composition switch may rescue a forged input"
    );
}

/// TAMPER GATE — the DECLARED token ids are the ones that were trained on.
///
/// The neighbouring attack, and the reason the gather's one-hot operand is
/// recomputed from the public ids instead of being read out of the proof: a
/// prover trains honestly on prompt B — every buffer, every gradient, the
/// gather identity itself all self-consistent — and DECLARES prompt A. Here
/// the whole step is proven at `ids'` and verified against the original
/// `token_ids`.
///
/// Honest accounting of WHAT rejects it (measured by running both policies
/// below, not assumed): the embedding SCATTER also consumes the public ids,
/// so this is caught with the gather switched off too. The gather's one-hot
/// check is therefore a LOCAL restatement on a stated parameter rather than
/// the sole binding — the same belt-and-braces status as
/// `tables_share_alphabet`. Worth having (it fails where the reduction is,
/// not three units away) and worth not overclaiming.
#[test]
fn a_step_that_declares_token_ids_it_did_not_train_on_rejects() {
    let (fx, silu_spec) = tamper_fixture();
    let no_gather = Joins { embed_gather: false, ..Joins::ALL };
    let dm = fx.dims.dm();

    // Prompt B: different ids, and an x0 that is their HONEST gather — so the
    // gather identity holds at ids', and only the public-ids comparison can
    // object.
    // REVERSED, not shifted: a permutation of the same tokens keeps the
    // multiset of row norms, so `rms_site` derives the same `r_frac` and the
    // declared fracs downstream still decode. A shift changes the row norms,
    // `r_frac` moves, and since A1 the checked cast makes the PROVER panic
    // before the verifier ever sees the lie — which would test nothing.
    let ids2: Vec<usize> = fx.ids.iter().rev().copied().collect();
    assert_ne!(ids2, fx.ids, "the declared and trained prompts must differ");
    let mut x0_2 = Vec::with_capacity(ids2.len() * dm);
    for &tok in &ids2 {
        for j in 0..dm {
            x0_2.push(fx.emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    let mut trained = fx.clone_with_x0(x0_2);
    trained.ids = ids2;
    assert_ne!(
        trained.x0, fx.x0,
        "prompt B must gather to a DIFFERENT input — if the embedding's rows were all \
         equal this gate would be vacuous (see mk_emb_fp8)"
    );

    // Proven at prompt B, VERIFIED against prompt A's public ids.
    for (joins, tag) in [(Joins::ALL, "gather ON"), (no_gather, "gather OFF")] {
        let r = run_cfg(&trained, Forge::default(), None, joins, None);
        // Everything public EXCEPT the ids comes from the run, so the ids are
        // the only lie.
        let mut pubp = public(&r, &trained, &silu_spec, None);
        // The declaration is now a COMMITMENT plus the opening the auditor is
        // handed; both say prompt A, and the run trained prompt B.
        let declared = TokenOpening::new(&fx.ids, FX_SALT);
        pubp.tokens = declared.commitment(pubp.step);
        assert!(
            !verifies_tokens(&r, &pubp, &declared, Checks::ALL),
            "{tag}: a step proven on other token ids must not verify against the declared ones"
        );
        // Differential: the SAME run against the ids it actually trained on
        // verifies, so the rejection is the ids and nothing incidental.
        let honest_pub = public(&r, &trained, &silu_spec, None);
        assert!(
            verifies(&r, &honest_pub, Checks::ALL),
            "{tag}: differential — the same proof verifies against its OWN ids"
        );
    }
}

/// GATE (VERIFIER-BOUNDARY finding #1) — **THE PROVER CANNOT SUPPLY ITS OWN
/// TRAINING TARGETS.**
///
/// The gate above swaps the whole prompt: the ids, the embedding gather and
/// the CE targets all move together, and the `x0 = gather(ids)` join is what
/// catches it. This one keeps the prompt HONEST and moves only the CROSS-
/// ENTROPY TARGETS. Every gradient in the step, and therefore every published
/// master update, is then computed against a label vector that is not the
/// declared tokens — a compute-governance attestation of training on data the
/// prover did not train on.
///
/// # THE ATTACK, EXECUTED BEFORE THE FIX (2026-08-04, release + debug)
///
/// `TrainStepPublic::onehot` was a free `&[B]` parameter. `verify_ce_grad_ext`
/// bound it to ITSELF (`stark/train/ext.rs:885`: recompute
/// `eval_base_at_ext(onehot, ρ)` and compare to `proof.onehot_at`) and to
/// nothing else; `token_ids` sat in the same struct, three fields away,
/// consumed only by the embedding scatter. Running exactly the body below:
///
/// ```text
///   ids         = [1, 0]        (declared, and what x0 gathers)
///   ce targets  = [2, 1]        (what the loss was actually taken against)
///   verify_inner(.., Checks::ALL)  ->  Some(..)      ACCEPTED
/// ```
///
/// i.e. the assertion below fired with "must not verify (ids [1, 0], targets
/// [2, 1])". Nothing in the step objected: the embedding gather is honest,
/// the forward chain is honest, every master update is the correct update
/// FOR THE WRONG LABELS, and the transcript is correct for its own contents.
///
/// # THE FIX
///
/// `onehot` is GONE from `TrainStepPublic` and from `HeadBwdPublic`. The CE
/// gradient argument takes `token_ids: &[usize]` and evaluates the one-hot MLE
/// itself, through the same
/// [`crate::resident::embed_scatter_sound::public_onehot_eval`] the embedding
/// scatter has always used. There is no unbound value left to pass, on either
/// side — the prover derives the identical object from the identical ids, so a
/// prover who wants other targets must break the requant/wide-exp clause that
/// ties `grad_logits + onehot` to `exp/Σexp`.
///
/// # MUTATION — it came out GREEN, and that IS the finding (2026-08-04)
///
/// Deleting `verify_ce_grad_ext`'s `public_onehot_eval(..) != onehot_at`
/// clause leaves this gate **GREEN**. Recorded rather than papered over,
/// because the reason is the whole case for deriving over checking:
///
/// ```text
///   with the clause:  T14_TRACE -> verify_inner None at head_bwd_sgd
///   clause deleted:   T14_TRACE -> verify_inner None at head_bwd_sgd
/// ```
///
/// Same site, different clause. Once the PROVER is also forced to derive its
/// indicator from `token_ids`, a step whose `grad_logits` was taken against
/// other labels no longer satisfies `grad_logits + onehot(ids) = exp/Σexp`,
/// and the requant clause refuses it with the equality gone. The binding
/// moved out of a check and into the dataflow — which is what removing the
/// parameter buys and what adding a check would NOT have bought.
///
/// The equality is still load-bearing wherever the two sides CAN be handed
/// different ids — any caller of the primitive — and it is mutation-tested
/// RED there, in `stark::train::ext::tests::ce_grad_verifies_and_rejects`.
///
/// The mutation that turns THIS gate red is undoing the fix: putting an
/// `onehot: &[B]` back on `TrainStepPublic`. That is now a type change.
#[test]
fn a_step_trained_on_targets_that_are_not_the_declared_tokens_rejects() {
    let (fx, silu_spec) = tamper_fixture();
    let voc = fx.dims.vocab();
    // The CE targets the prover actually took the loss against. Every one
    // differs from the declared token at the same position, so the forged
    // `onehot` differs from the honest one in 2·S entries.
    let evil: Vec<usize> = fx.ids.iter().map(|&t| (t + 1) % voc).collect();
    assert_ne!(evil, fx.ids, "the trained targets and the declared tokens must differ");

    // In DEBUG the lying prover refuses its own forgery one frame earlier:
    // forced to derive `onehot` from the public ids, its softmax claim no
    // longer equals the requant it is about to prove, and
    // `stark/requant_ext.rs:584`'s dataflow `debug_assert` fires. That is a
    // STRONGER outcome than a verifier rejection and the standard way this
    // module reports it — see `profile::forged_run_or_prover_refusal`.
    // (Before the fix the same prover shipped this proof happily in BOTH
    // profiles, because it took the indicator as data.)
    let forged = crate::profile::forged_run_or_prover_refusal(
        "attn claim must equal q·2^-f",
        || run_ce_targets(&fx, &evil),
    );
    if let Some(r) = forged {
        // Everything public comes from the run; the ids are the honest ones
        // the forward gathered, so the ONLY discrepancy is the loss's targets.
        let pubp = public(&r, &fx, &silu_spec, None);
        assert!(
            !verifies(&r, &pubp, Checks::ALL),
            "a step whose cross-entropy targets are not the declared token ids must not \
             verify (ids {:?}, targets {:?})",
            fx.ids, evil
        );
    }

    // Differential: the SAME harness with targets == ids verifies, so the
    // rejection is the targets and nothing incidental about `run_ce_targets`.
    let honest = run_ce_targets(&fx, &fx.ids);
    let honest_pub = public(&honest, &fx, &silu_spec, None);
    assert!(
        verifies(&honest, &honest_pub, Checks::ALL),
        "differential — the same harness with targets == ids must verify"
    );
}

/// GATE — the master tie is still paid ONCE per master per step.
///
/// T8's `#19` fuse collapses every fp8 view of a shadow into ONE
/// point-independent reveal, and this composition adds a SECOND view per
/// master (the forward chain's projection matmul) without adding a second
/// reveal. The observable is the master claim LIST: the tie returns one
/// in-claim per view, all at the SAME post-reveal `ρ`, so after `dedupe` the
/// list is `{ρ, the SGD split's point}` — exactly two — no matter how many
/// views were fused. A second tie would produce a second, DIFFERENT `ρ` and
/// a three-entry list, and would re-reveal the whole tensor (the largest
/// object in a step: 20.81 GiB at 1B).
///
/// Asserted against BOTH policies, so the count is pinned to the fuse and not
/// to the number of views: one view (`NO_CHAIN`) and two (`ALL`) must give the
/// same two points, and the tie's reveal must be the same size.
#[test]
fn the_master_tie_is_paid_once_however_many_fp8_views_it_carries() {
    let (fx, silu_spec) = tamper_fixture();
    let reveal_len = |r: &Run| -> Vec<usize> {
        r.proof.ties[0]
            .iter()
            .map(|mt| match &mt.cast {
                crate::cast::ChainedMultiDischarge::Reveal(p) => p.revealed.len(),
                crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
            })
            .collect()
    };
    let with = run(&fx);
    let without = run_cfg(&fx, Forge::default(), None, Joins::NO_CHAIN, None);
    for (tag, r) in [("chain", &with), ("no-chain", &without)] {
        let pubp = public(r, &fx, &silu_spec, None);
        assert!(verifies(r, &pubp, Checks::ALL), "{tag}: control verifies");
        for (i, list) in r.claims.layer_masters[0].iter().enumerate() {
            assert_eq!(
                list.len(),
                2,
                "{tag}: master {i}'s list must be exactly {{fused tie ρ, SGD split}} — a \
                 third point means the tie was paid twice"
            );
        }
        // …and the openings the proof carries match the list, one each.
        for (i, mt) in r.proof.ties[0].iter().enumerate() {
            assert_eq!(mt.opens.len(), 2, "{tag}: master {i} opens once per claim");
        }
    }
    assert_eq!(
        reveal_len(&with),
        reveal_len(&without),
        "adding the FORWARD chain's fp8 view must not add a single revealed record: the \
         reveal is point-independent and one of them serves every view"
    );
}

// -----------------------------------------------------------------------
// Gates that do NOT need a whole forward, so they run today.
// -----------------------------------------------------------------------

/// GATE (obligation 4): `certified_rf` still returns the row scale the
/// reshaped rsqrt certificate binds.
///
/// `f3b33f0` rewrote `check_rsqrt_approx` (computed `residual_frac_bits`,
/// integer-domain range check). `HeadBwdSgdProof`'s forward closure derives
/// its row-scale operand from `DrmsNormMatrixProofExt::r_magnitude` via
/// [`crate::resident::head::backward_sound::certified_rf`], so if that field's
/// meaning had moved, T12's forward closure would silently normalize by
/// something else. This pins it to the INDEPENDENTLY computed true row rsqrt
/// of the buffer the reduction was run on, with the host verifier accepting.
#[test]
fn certified_rf_matches_the_reshaped_certificate() {
    let (nm, rows) = (2usize, 2usize);
    let (dm, ns) = (1usize << nm, 1usize);
    let rms = rms_params(nm, 0, 16, 8);
    let x: Vec<B> = vec![1, 1, 1, 1, 1, 2, 1, 2].into_iter().map(B::from).collect();
    let rf = row_rsqrt(&x, &rms, rows);
    let grad_n: Vec<B> = (0..rows * dm).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let grad_x = drmsnorm_vjp(&grad_n, &x, &rf, nm, rows, dm);

    let mut p = GpuPipeline::new();
    let (gx_dev, x_dev) = (p.upload_base(&grad_n), p.upload_base(&x));
    let pt: Vec<E> = (0..ns + nm).map(|i| crate::test_ext::ext(B::from((i + 3) as u64), B::from(1u64))).collect();
    let claim = EvalClaim { value: crate::sumcheck_ext::eval_base_at_ext(&grad_x, &pt), point: pt };

    let mut t = Transcript::new(b"certified-rf");
    let (gn_claim, x_claim, proof) =
        reduce::drmsnorm_reduce(&mut p, &gx_dev, &x_dev, &rms, ns, &claim, &mut t);
    let mut vt = Transcript::new(b"certified-rf");
    let (vg, vx) = reduce::verify_drmsnorm_reduce(&rms, ns, &claim, &mut vt, &proof)
        .expect("the honest d-RMSNorm reduction verifies against the FIXED certificate");
    assert_eq!((vg.point, vg.value), (gn_claim.point, gn_claim.value), "grad_n claim");
    assert_eq!((vx.point, vx.value), (x_claim.point, x_claim.value), "x claim");
    assert_eq!(
        crate::resident::head::backward_sound::certified_rf(&proof, &rms),
        Some(rf),
        "certified_rf must still be the TRUE row rsqrt the certificate binds"
    );

    // §5.6 ROWS 3 AND 5b, against this same HONEST proof — only the wire
    // statement is hostile. Both must be a REFUSAL and not a panic, and in
    // BOTH profiles: `certified_rf`'s `pow2(-(r_frac as i32))` and
    // `verify_drmsnorm_matrix_chained_ext`'s `pow2(-(n_col as i32))` are
    // RELEASE panics, while the `1usize << n_col` beside them is a debug-only
    // one. That split is the whole class.
    for (n_col, r_frac, what) in [
        (nm, 1024u32, "r_frac at pow2's half-range"),
        (nm, u32::MAX, "r_frac at the type's edge"),
        (64usize, 16u32, "n_col at the shift width"),
        (1024usize, 16u32, "n_col at pow2's half-range"),
        (usize::MAX, 16u32, "n_col at the type's edge"),
    ] {
        let hostile = RmsNormParams { n_col, r_frac, ..rms };
        assert!(
            crate::resident::head::backward_sound::certified_rf(&proof, &hostile).is_none(),
            "certified_rf must REFUSE: {what}"
        );
        let mut ht = Transcript::new(b"certified-rf");
        assert!(
            reduce::verify_drmsnorm_reduce(&hostile, ns, &claim, &mut ht, &proof).is_none(),
            "the d-RMSNorm verifier must REFUSE: {what}"
        );
    }
}

/// GATE (obligations 1+2): every `W'` point is squeezed from a transcript
/// seeded by EVERY commitment, so moving any one commitment moves every point.
///
/// The mutation this catches is the one T8 warns about: a tie whose `ρ` is
/// bound to its reveal but not to the commitment it is opened against. If the
/// seed dropped a master, that master's commitment could be chosen after the
/// challenges.
#[test]
fn every_wprime_point_is_squeezed_from_every_commitment() {
    let pcs = LigeroPcs { queries: 20 };
    let dims = InferenceDims {
        n_layers: 2, n_s_vars: 1, n_model_vars: 2, n_ff_vars: 2, n_dim_vars: 2,
        n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 2,
    };
    let mk = |seed: u64, n_vars: usize| -> LigeroCommitment {
        let v: Vec<B> = (0..1usize << n_vars).map(|i| B::from(i as u64 + seed)).collect();
        MultilinearPcs::<B>::commit(&pcs, &v, n_vars).1
    };
    let (nm, nd, nff, nv) =
        (dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);
    let build = |bump: u64| TrainStepCommitments {
        emb: mk(1, nv + nm),
        x_final: mk(2, dims.n_s_vars + nm),
        x0: Some(mk(3, dims.n_s_vars + nm)),
        layers: (0..dims.n_layers)
            .map(|l| LayerMasterCommitments {
                wq: (0..dims.n_q_heads).map(|h| mk(10 + l as u64 * 7 + h as u64, nm + nd)).collect(),
                wo: (0..dims.n_q_heads).map(|h| mk(30 + l as u64 * 7 + h as u64, nd + nm)).collect(),
                wk: (0..dims.n_kv_heads).map(|g| mk(50 + l as u64 * 7 + g as u64, nm + nd)).collect(),
                // the ONE commitment the mutation moves
                wv: (0..dims.n_kv_heads)
                    .map(|g| mk(70 + l as u64 * 7 + g as u64 + if l == 1 { bump } else { 0 }, nm + nd))
                    .collect(),
                gate: mk(90 + l as u64, nm + nff),
                up: mk(110 + l as u64, nm + nff),
                down: mk(130 + l as u64, nff + nm),
            })
            .collect(),
        next: None,
    };
    let squeeze = |c: &TrainStepCommitments| {
        let mut t = Transcript::new(b"seed-gate");
        seed_transcript(&pcs, c, &mut t);
        squeeze_wprime_points(dims, &mut t)
    };
    let a = squeeze(&build(0));
    let b = squeeze(&build(0));
    assert_eq!(a.emb, b.emb, "the squeeze must be deterministic");
    let c = squeeze(&build(1));
    // The LAST layer's Wv commitment moved; because the whole seed precedes
    // every challenge, even the FIRST point drawn must move.
    assert_ne!(a.emb, c.emb, "moving any commitment must move every squeezed point");
    assert_ne!(a.layers[0].wq[0], c.layers[0].wq[0], "…including layer 0's");
    // Arity: each point addresses its own weight's variable count.
    assert_eq!(a.emb.len(), nm + nv, "tied master point arity");
    for l in &a.layers {
        for pt in l.wq.iter().chain(&l.wo).chain(&l.wk).chain(&l.wv) {
            assert_eq!(pt.len(), nm + nd, "attention master point arity");
        }
        assert_eq!(l.gate.len(), nm + nff, "gate point arity");
        assert_eq!(l.down.len(), nff + nm, "down point arity");
    }
}

/// GATE (obligation 3, the tied fold's algebra): `Eᵀ(ρᵀ) = E(ρ)`, so the head
/// and the scatter really do address ONE tensor.
#[test]
fn transpose_point_addresses_the_same_tied_tensor() {
    let (nv, nm) = (3usize, 2usize);
    let (voc, dm) = (1usize << nv, 1usize << nm);
    let e: Vec<B> = (0..voc * dm).map(|i| B::from((i * 7 % 13) as u64)).collect();
    let et = transpose_rowmajor(&e, voc, dm);
    let rho: Vec<E> =
        (0..nm + nv).map(|i| crate::test_ext::ext(B::from((i + 2) as u64), B::from((i + 5) as u64))).collect();
    let rho_t = transpose_point(&rho, nm);
    assert_eq!(rho_t.len(), rho.len(), "transposed point arity");
    assert_eq!(transpose_point(&rho_t, nv), rho, "transposition is an involution");
    assert_eq!(
        crate::sumcheck_ext::eval_base_at_ext(&e, &rho),
        crate::sumcheck_ext::eval_base_at_ext(&et, &rho_t),
        "E(ρ) must equal Eᵀ(ρᵀ) — the whole basis of the tied fold"
    );
}

/// GATE (the finding): the forward's minimal-frac scan ALIASES a fractional
/// row scale, and [`activation_frac`]'s magnitude bound does not.
///
/// This is the defect that blocks the whole-model gate above, reproduced in
/// four lines so it is a fact in the suite and not a paragraph in a report.
#[test]
fn finest_frac_aliases_a_fractional_row_scale() {
    // A perfectly ordinary certified row scale: 41432·2^-16 (r ≈ 0.632, what
    // `prove_rsqrt_approx` returns for a mean-square of 2.5).
    let rf = fixed_point_to_field::<B>(false, 41432, 16);
    let v = vec![rf];
    // An UNBOUNDED (63-bit-cap) scan is happy to call it an INTEGER — this is
    // the shape both `activation_frac` and the forward's now-bounded
    // `finest_dyadic_frac` exist to avoid…
    assert!(
        crate::wide::decompose_exact_dyadic::<B>(rf, 0, 63).is_some(),
        "the 63-bit-capped scan aliases a 2^-16 dyadic onto frac 0"
    );
    // …while the true frac is 13 (41432 = 5179·2^3), which the
    // magnitude-bounded scan finds.
    assert_eq!(activation_frac(&v), 13, "a bounded scan recovers the real scale");
}

// -----------------------------------------------------------------------
// NET (2), TRAINING — the exponent / public-constant gates.
//
// These are deliberately assertions about `validate_train_exponents` ITSELF,
// driven off a REAL proven step's data (a real capture, a real forward
// chain's cast reveals, a real d-RMSNorm certificate). They forge exactly
// ONE declaration or ONE public constant and assert the SITE the validator
// refuses at — because a rejection for the wrong reason is not a passing
// gate, and because an exponent tamper ALSO diverges the ledger absorb, so a
// gate that only asserted `verify == false` would pass with the validator
// deleted.
// -----------------------------------------------------------------------

fn adims_of(fx: &Fx) -> AttnHalfDims {
    AttnHalfDims {
        n_s_vars: fx.dims.n_s_vars,
        n_model_vars: fx.dims.n_model_vars,
        n_dim_vars: fx.dims.n_dim_vars,
        n_q_heads: fx.dims.n_q_heads,
        n_kv_heads: fx.dims.n_kv_heads,
    }
}

fn run_exp_validator(
    r: &Run,
    fx: &Fx,
    declared: &[DeclaredLayerFracs],
    constants: &[AttnConstantsRef<'_>],
) -> Result<(), TrainExponentFault> {
    validate_train_exponents_parts(
        FX_X0_FRAC,
        declared,
        constants,
        &r.fwd.attn_rms,
        &r.fwd.mlp_rms,
        &r.fwd.head_rms,
        None,
        &r.proof.layers,
        r.proof.forward.as_deref(),
        &r.leaves,
        &fx.rope,
        adims_of(fx),
    )
}

/// GATE — **"THE COMMITTED ARMS ARE INFERENCE-ONLY" WAS A PREMISE**
/// (recorded by `d6cb550`'s bf16 red team; the recorded entry lives in
/// `crate::redteam_bf16`).
///
/// `COMMITTED_CAST_BUILD.md`, `cast::committed_bf16_on`'s doc and
/// `CastSite::CommittedEligible`'s site census all say "inference" in prose.
/// Nothing said it in code: the training spine routes its forward chain
/// through the SAME `resident::layer_sound::verify_layer_sound_general` the
/// knob switches, and the knob is a PROCESS flag, not a call-site constant,
/// so a training run under `ZKML_COMMITTED_BF16=1` engaged the arm with
/// nothing at all to stop it.
///
/// Why it matters HERE and not on inference: `validate_exponent_rows`'
/// `mlp.rms_in` row is an EQUALITY against the buffer's REALIZED frac
/// (`RmsNormParams::check_geometry_bound_to`), the committed arm publishes no
/// reveal to read one off, and the ledger fell back to
/// `xc_realized.unwrap_or(xcq)` — the ALPHABET. Completeness failure when the
/// two differ; a DIFFERENT STATEMENT accepted silently when they coincide,
/// which at this fixture's four columns of powers of two is exactly what they
/// do (see [`an_all_even_activation_is_not_refused`] for why those dims hide
/// precisely this).
///
/// MEASURED before the guard (`ExponentRows::TRAINING.committed_arms` forced
/// `true`), at `L=1, 2q/1kv`, both knobs on: the arm DOES engage on the
/// training forward — `x2_cast.committed.is_some()` on every layer, `mlp.xc`
/// SKIPPED — and `validate_train_exponents_parts` then returns
///
/// ```text
///   Err(RmsParam { layer: 0, which: "mlp", fault: InFrac { declared: 9, derived: 21 } })
/// ```
///
/// i.e. the COMPLETENESS failure the red team predicted, with `declared` the
/// honest realized frac of `xc` and `derived` the alphabet bound the arm
/// substitutes. What that outcome is NOT is a refusal of the arm: it names
/// the prover's RMSNorm geometry, which is correct, and it only fires when
/// the two fracs happen to differ. Where they coincide — all-even data, and
/// the narrow-`n_model_vars` shapes this repo's fixtures are full of — the
/// same substitution is accepted with a WEAKER statement and no signal at
/// all.
///
/// The guard is [`zkml_reduction::resident::model::sound::check_bf16_arm`] via
/// `ExponentRows::committed_arms`, `false` on `TRAINING`: the refusal is
/// `ExponentFault::ArmNotAdmitted`, raised before the substitution.
#[test]
fn the_training_spine_refuses_the_committed_bf16_arm() {
    use crate::resident::model::sound::ExponentFault;
    use zkml_reduction::cast::{CommittedBf16Override, CommittedCastOverride};

    // Both knobs, every size admitted — the flags an operator sets, applied
    // to the path the prose said they did not reach. THREAD-LOCAL, so they
    // cover the prover, the ledger and the verifier alike.
    let _oc = CommittedCastOverride::on(0);
    let _ob = CommittedBf16Override::on(true);
    let fx = fixture(1, 2, 1);
    let r = run(&fx);

    // (0) NOT VACUOUS: the arm really engaged on the TRAINING forward chain.
    // If a future call-site constant takes the bf16 sites off this path, this
    // assert goes first and says so.
    let fwd = r.proof.forward.as_deref().expect("the fixture keeps its forward chain");
    assert!(
        fwd.iter().all(|f| f.attn.x2_cast.committed.is_some()),
        "the committed bf16 arm did not engage on the TRAINING forward — the premise would \
         be true for a reason this gate cannot see, and the refusal below proves nothing"
    );
    assert!(fwd.iter().all(|f| f.mlp.mlp.cast.is_skipped()), "…and `mlp.xc` was not SKIPPED");

    // (1) THE TRAINING LEDGER REFUSES IT, BY NAME, before any bf16 row is read.
    let declared: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    match run_exp_validator(&r, &fx, &declared, &constants) {
        Err(TrainExponentFault::Exp(ExponentFault::ArmNotAdmitted { layer: 0, site })) => {
            assert_eq!(site, "attn.x2", "the first bf16 site in the row order");
        }
        other => panic!(
            "the training ledger must refuse the committed bf16 arm with \
             `ArmNotAdmitted` — got {other:?}"
        ),
    }

    // (2) …and so does the whole training verifier, which is the statement an
    // auditor reads.
    assert!(
        !ProvenStep { fx, r }.verifies(),
        "a training step proved on the committed bf16 arm must be REFUSED"
    );
}

/// GATE (step 3b) — **THE FIVE ROWS THE TRAINING VALIDATOR USED TO SKIP.**
///
/// `validate_exponents` (inference) and `validate_train_exponents` (training)
/// were two ~250-line copies of one body, and they had drifted: `mlp.normed`,
/// `mlp.normed_op`, `mlp.gate`, `mlp.h_op_s` and `mlp.h_op_block` were checked
/// by the inference copy and by NEITHER of them on the training path. The
/// divergence was documented as intentional — "the input operand edge is off in
/// training" — and nothing executable pinned it. The premise is false: the
/// switch is a prover-side constant, not a protocol constraint, and a training
/// proof that carries an edge was accepted with the five rows unchecked.
///
/// MEASURED before the unification, at `L=2, 2q/1kv`, with
/// `derive_row_scales_with_edge(.., true)`:
///
/// ```text
///   normed_cast = [Some, Some]      verify_train_step_sound = TRUE
///   (normed_frac, normed_op_frac) = [(14, 6), (14, 6)]
///   validate_train_exponents      = Ok(())
/// ```
///
/// and with the per-tensor input scale declared EIGHT BINADES off the buffer
/// and the cast honestly re-run there — the exact `mlp.h_op` attack, at the
/// INPUT edge — the whole step was STILL accepted:
///
/// ```text
///   (normed_frac, normed_op_frac) = [(14, 14), (14, 14)]
///   verify = TRUE                   validate = Ok(())
/// ```
///
/// The SAME forgery on the INFERENCE path breaks 28 gates. Training simply did
/// not have the row.
///
/// This gate is the regression pin. It runs a REAL edge-on step, asserts the
/// proof genuinely carries the edge (so the gate cannot go vacuous if the
/// switch is ever wired back to a constant), asserts the honest step still
/// validates (the rows are live AND correct, not merely present), and then
/// forges each of the five rows ONE AT A TIME and asserts the SITE.
///
/// MUTATION LEDGER — each row deleted from
/// `resident::model::sound::validate_exponent_rows`, one at a time, reverted
/// between:
///
/// ```text
///   row                 forgery                              OBSERVED
///   mlp.normed          proof.normed_frac      += 1          RED
///   mlp.normed_op       proof.normed_op_frac   += 8          RED
///   mlp.gate            declared.gate          += 1          RED
///   mlp.h_op_s          declared.h_s           += 1          RED
///   mlp.h_op_block      declared.h_op_block    *= 2          RED
/// ```
///
/// Against the PRE-unification training validator every one of the five is
/// GREEN (accepted) — which is what makes this a defect gate and not a
/// tautology.
#[test]
fn a_training_proof_that_carries_an_input_operand_edge_is_validated() {
    use crate::resident::layer_sound::LayerProof;
    use crate::resident::model::sound::ExponentFault;
    let fx = fixture(2, 2, 1);
    let mut r =
        run_cfg_lazy(&fx, Forge::default(), None, Joins::ALL, None, false, true, None, Chain::Off);

    // (0) the gate must not be vacuous: the shipped forward really carries the
    // input operand edge, on every layer.
    assert!(
        r.proof
            .forward
            .as_deref()
            .expect("Joins::ALL keeps the forward chain")
            .iter()
            .all(|f| f.mlp.mlp.normed_cast.is_some()),
        "the edge-on fixture must actually ship an input operand edge, or this gate \
         pins nothing"
    );
    assert!(
        r.fwd.caps.iter().all(|c| c.mlp.normed_edge.is_some()),
        "…and the capture must agree with the proof"
    );

    // (1) CONTROL. An honest edge-on step VERIFIES end to end and validates —
    // the rows RUN and are CORRECT. Before the unification the validate arm
    // was green for the wrong reason (the rows were skipped); arms (2)-(7) are
    // what tell the two apart.
    {
        let st = fx.silu_tbl.clone();
        let idx = run_silu_idx(&r);
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(&r, &fx, &spec, None);
        let mut vt = Transcript::new(LABEL);
        assert!(
            verify_train_step_sound(&r.pcs, &r.commitments, &pubp, &opening(&r), &mut vt, &r.proof)
                .is_some(),
            "an honest edge-on training step must VERIFY"
        );
    }

    // Take the forward chain OUT of the proof so a forgery can be applied and
    // undone in place — `LayerProof` is not `Clone` (it owns Ligero states).
    let mut fwd = r.proof.forward.take().expect("chain on");
    let declared: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    let adims = adims_of(&fx);

    let site = |got: Result<(), TrainExponentFault>, want: &str| match got {
        Err(TrainExponentFault::Exp(ExponentFault::Mismatch { site, .. })) if site == want => {}
        other => panic!("expected a {want} mismatch, got {other:?}"),
    };

    // The control, now through the taken-apart handles.
    validate_train_exponents_parts(
        FX_X0_FRAC, &declared, &constants, &r.fwd.attn_rms, &r.fwd.mlp_rms, &r.fwd.head_rms, None, &r.proof.layers,
        Some(&fwd), &r.leaves, &fx.rope, adims,
    )
    .expect("an honest edge-on training step must VALIDATE");

    // `declared` is in LAYER order and `fwd` in REDUCTION order, so `fwd[0]`
    // and `declared[last]` are the same layer.
    let last = declared.len() - 1;

    // A SELF-CONSISTENT forgery: move the PROOF's copy of an edge exponent AND
    // the capture's together, applied then undone.
    //
    // Moving only the proof's copy would be caught by the capture/proof
    // cross-check below, which reports the SAME SITE NAME — so a gate that
    // forged one half would look like it pinned the recompute row while
    // actually pinning the cross-check. MEASURED: deleting the `mlp.normed` and
    // `mlp.normed_op` recompute rows left the one-sided version of this gate
    // GREEN. That is the M5 shape from `verifier_twin_pins`, and it is why both
    // halves move here. It is also the honest attack model: a prover that
    // re-runs its cast at a chosen scale ships a proof whose two copies agree.
    let mut forge_both =
        |sel: &dyn Fn(&mut LayerProof) -> &mut u32,
         dsel: &dyn Fn(&mut DeclaredLayerFracs) -> &mut u32,
         d: u32,
         want: &str| {
            *sel(&mut fwd[0]) += d;
            let mut dd = declared.clone();
            *dsel(&mut dd[last]) += d;
            let got = validate_train_exponents_parts(
                FX_X0_FRAC, &dd, &constants, &r.fwd.attn_rms, &r.fwd.mlp_rms,
                &r.fwd.head_rms, None, &r.proof.layers, Some(&fwd), &r.leaves, &fx.rope, adims,
            );
            *sel(&mut fwd[0]) -= d;
            site(got, want);
        };
    fn d_frac(d: &mut DeclaredLayerFracs) -> &mut u32 {
        &mut d.normed_edge.as_mut().expect("edge on").0
    }
    fn d_op(d: &mut DeclaredLayerFracs) -> &mut u32 {
        &mut d.normed_edge.as_mut().expect("edge on").1
    }
    // (2) mlp.normed — the frac the input cast rounds FROM.
    forge_both(&|lp| &mut lp.mlp.mlp.normed_frac, &d_frac, 1, "mlp.normed");
    // (3) mlp.normed_op — THE ATTACK: a per-tensor input scale eight binades
    // off the buffer, which flushes a large fraction of the operand to zero.
    forge_both(&|lp| &mut lp.mlp.mlp.normed_op_frac, &d_op, 8, "mlp.normed_op");
    // …and off by ONE, so the row is an EQUALITY and not a bound.
    forge_both(&|lp| &mut lp.mlp.mlp.normed_op_frac, &d_op, 1, "mlp.normed_op");

    let forge_decl = |f: &dyn Fn(&mut DeclaredLayerFracs), want: &str| {
        let mut d = declared.clone();
        f(&mut d[last]);
        site(
            validate_train_exponents_parts(
                FX_X0_FRAC, &d, &constants, &r.fwd.attn_rms, &r.fwd.mlp_rms, &r.fwd.head_rms, None, &r.proof.layers,
                Some(&fwd), &r.leaves, &fx.rope, adims,
            ),
            want,
        );
    };
    // (4) mlp.gate — the SiLU lookup's STATEMENT exponent.
    forge_decl(&|d| d.gate += 1, "mlp.gate");
    // (5) mlp.h_op_s — wall #6's block-descaled operand frac.
    forge_decl(&|d| d.h_s += 1, "mlp.h_op_s");
    // (6) mlp.h_op_block — the block width it was descaled at.
    forge_decl(&|d| d.h_op_block *= 2, "mlp.h_op_block");
    // (7) the capture/proof CROSS-CHECK on the edge pair, both halves, each
    // naming the half that actually disagrees (RT45).
    forge_decl(&|d| d.normed_edge = Some((99, 99)), "mlp.normed");
    let honest_f = declared[last].normed_edge.expect("edge on").0;
    forge_decl(&|d| d.normed_edge = Some((honest_f, 99)), "mlp.normed_op");
    // …and an edge the proof carries that the capture does not.
    let mut d = declared.clone();
    d[last].normed_edge = None;
    match validate_train_exponents_parts(
        FX_X0_FRAC, &d, &constants, &r.fwd.attn_rms, &r.fwd.mlp_rms, &r.fwd.head_rms, None, &r.proof.layers,
        Some(&fwd), &r.leaves, &fx.rope, adims,
    ) {
        Err(TrainExponentFault::Exp(ExponentFault::Arity { what, .. }))
            if what == "proof carries an input operand edge the capture does not" => {}
        other => panic!("a dropped capture edge must be refused structurally: {other:?}"),
    }
}

/// GATE (T10) — the RMSNorm STATEMENT is now derived, not accepted.
///
/// `RmsNormParams` was absorbed nowhere and validated nowhere in the whole
/// repo, and it is what made T1's field-wraparound decode reachable: free
/// `in_frac` ⇒ free `ms_frac` ⇒ `sum_sq` read at a scale where its TRUE
/// integer form aliases, and `check_rsqrt_approx` certifies an `r` for the
/// alias (MEASURED: a whole 16-row site, row 0's scale moved 3046×).
///
/// The forged `in_frac` here is the ATTACK's, not a boundary value: `+27`
/// against the honest declaration is what it takes to push `ms_frac` into the
/// wrap regime. Both the equality row AND clause (2a) must refuse it, so the
/// gate asserts the SITE.
///
/// MUTATION LOG (each reverted after):
///   * delete the `attn.rms_in` row -> RED (attn arm)
///   * delete the `mlp.rms_in`  row -> RED (mlp arm)
///   * `check_geometry_bound_to` -> `Ok(())` -> RED (both arms)
#[test]
fn a_forged_rmsnorm_statement_is_refused_at_its_own_site() {
    use crate::stark::norm::RmsParamFault;
    let fx = fixture(2, 2, 1);
    let r = run(&fx);
    let declared: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    // Control: the honest statement validates.
    run_exp_validator(&r, &fx, &declared, &constants).expect("honest step must validate");

    let forge = |which: &'static str, f: &dyn Fn(&mut RmsNormParams)| {
        let mut a = r.fwd.attn_rms.clone();
        let mut m = r.fwd.mlp_rms.clone();
        if which == "attn" {
            f(&mut a[0]);
        } else {
            f(&mut m[0]);
        }
        validate_train_exponents_parts(
            FX_X0_FRAC, &declared, &constants, &a, &m, &r.fwd.head_rms, None, &r.proof.layers,
            r.proof.forward.as_deref(), &r.leaves, &fx.rope, adims_of(&fx),
        )
    };

    for which in ["attn", "mlp"] {
        // (a) the wrap-regime `in_frac` the executed forgery needs.
        match forge(which, &|p| p.in_frac += 27) {
            Err(TrainExponentFault::RmsParam { layer: 0, which: w, fault: RmsParamFault::InFrac { .. } })
                if w == which => {}
            other => panic!("{which}: forged in_frac not refused at its site: {other:?}"),
        }
        // (b) …and off-by-one, so the row is an EQUALITY and not a bound.
        for d in [1i32, -1] {
            match forge(which, &|p| p.in_frac = (p.in_frac as i32 + d) as u32) {
                Err(TrainExponentFault::RmsParam { layer: 0, which: w, fault: RmsParamFault::InFrac { .. } })
                    if w == which => {}
                other => panic!("{which}: in_frac{d:+} accepted or misattributed: {other:?}"),
            }
        }
        // (c) eps is a public constant, not a prover choice.
        match forge(which, &|p| p.eps_magnitude = 1 << 40) {
            Err(TrainExponentFault::RmsParam { layer: 0, which: w, fault: RmsParamFault::Eps { .. } })
                if w == which => {}
            other => panic!("{which}: forged eps not refused at its site: {other:?}"),
        }
        // (d) the row width is a public dimension.
        match forge(which, &|p| p.n_col += 1) {
            Err(TrainExponentFault::RmsParam { layer: 0, which: w, fault: RmsParamFault::NCol { .. } })
                if w == which => {}
            other => panic!("{which}: forged n_col not refused at its site: {other:?}"),
        }
    }
}

/// **GATE (VERIFIER-BOUNDARY finding #8) — THE LM HEAD'S `WideExpConfig` IS
/// DERIVED NOW, AND THIS IS THE REJECTION GATE THE AUDIT ASKED FOR.**
///
/// `TrainStepPublic::head_tables` was held to `WideExpTables::matches_spec`,
/// which recomputes the table CONTENT *from* `cfg`; nothing recomputed `cfg`.
/// `train-soundchain` (8a733ae) executed that and RE-RANKED IT DOWN — an
/// over-declared `frac_bits` produces an internally consistent step that
/// verifies, but `Σexp` moves ~1e-9 relative and `grad_logits` is
/// BIT-IDENTICAL, so no exploit follows. Its own note said: *"if anything ever
/// derives the config this gate should become the rejection gate for it."*
/// This is that gate.
///
/// # The derivation (see the `head.wide_exp` row in `validate_exponent_rows`)
///
/// `logits = nf · W_unemb`, and each factor's exponent is verifier-held:
/// `head_rms.in_frac` (an EQUALITY row since finding #2), `leaf_frac` of the
/// CERTIFIED head row scale, and `realized_frac` of the tied master's own fp8
/// reveal. A BOUND, not an equality — a sum can cancel trailing bits — but it
/// closes the direction that was open, which was UP without limit. On this
/// fixture the bound is TIGHT (printed), so every over-declaration is refused.
///
/// `digit_bits` and `out_frac_bits` are equalities against the construction's
/// own constants, and `num_digits` is bounded `4..=8` by the digit budget
/// `lm_head_wide_exp` asserts. Those three were open for no reason at all.
///
/// # What this does NOT close, stated rather than implied
///
/// `num_digits` inside `4..=8` and `frac_bits` inside `[realized, analytic]`
/// are still the prover's. Pinning either exactly needs the LOGITS' own
/// realized frac / span, i.e. a reveal of the largest tensor in the step — a
/// new reveal and a privacy cost, not a wiring change.
///
/// # Sibling sweep — every `WideExpConfig` a VERIFIER is handed
///
///  * **Resident inference / the per-layer attention tables**: their `cfg` is
///    recomputed from `dims` by `resident::attn::sound::wide_exp_tables_spec`
///    and checked by `public_params_match_specs`. Covered, and it always was
///    — the head was the one that differed.
///  * **Resident training, the head**: this row. Covered now.
///  * `stark::model::backward_ext`'s four `tables: &WideExpTables<B>` verify
///    params belong to the host whole-step family §3 says has no boundary to
///    draw, and whose verifier was DELETED (§9(d)); its own
///    `lm_head_wide_exp` is `#[cfg(test)]`.
///  * `stark::attn::decode_ext` is the STARK-bet decode — same disposition as
///    §5.4's `gkr::verify_mlp_spine`. It was DELETED on 2026-08-12 and
///    RESTORED the same day (`DEAD_CODE_CENSUS.md` bucket (B)), so it is a site
///    again. (`llama_mixed`, `model.rs` and `gpt2_block`, the legacy BN254
///    family this bullet also named, went on 2026-08-06 and are not sites.)
#[test]
fn the_head_wide_exp_frac_is_bounded_by_its_own_exponent_chain() {
    use crate::resident::model::sound::{ExponentFault, HeadWideExp};
    let (fx, silu_spec) = tamper_fixture();
    let honest = run(&fx);
    let honest_pub = public(&honest, &fx, &silu_spec, None);
    assert!(verifies(&honest, &honest_pub, Checks::ALL), "the honest control must verify");
    let honest_cfg = honest.hb.tables.cfg;

    // The analytic value, recomputed here the way the row does, so the gate
    // reports the SLACK rather than asserting a number it cannot see.
    let head_rf = head::certified_rf(&honest.proof.head.drms, &honest.fwd.head_rms)
        .expect("the honest head RmsNormParams is admissible");
    let unemb_fp8: Vec<Fp8> =
        honest.proof.head_tie.revealed.iter().map(|&(_, _, t)| t).collect();
    let analytic = honest.fwd.head_rms.in_frac
        + crate::scale::leaf_frac(&head_rf).expect("the head row scale is a dyadic leaf").get()
        + crate::scale::realized_frac::<Fp8>(&unemb_fp8).get();
    println!(
        "[HEAD-WIDEEXP] honest cfg={honest_cfg:?}  analytic frac bound={analytic}  \
         slack={}",
        analytic as i64 - honest_cfg.frac_bits as i64
    );
    assert!(honest_cfg.frac_bits <= analytic, "the honest config must satisfy its own bound");

    // --- the ported forgery, now REFUSED ---------------------------------
    let (mut refused, mut accepted_pre_row) = (0usize, 0usize);
    for delta in [1u32, 2, 4] {
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let r = run_cfg(
                &fx,
                Forge { head_frac: Some(delta), ..Forge::default() },
                None,
                Joins::ALL,
                None,
            );
            let p = public(&r, &fx, &silu_spec, None);
            let with_row = verifies(&r, &p, Checks::ALL);
            // THE MUTATION ARM: the pre-row protocol, with every OTHER
            // exponent row still running.
            let no_row = verifies(&r, &p, Checks { head_wide_exp: false, ..Checks::ALL });
            (r.hb.tables.cfg, r.hb.sum_exp_int.clone(), r.hb.grad_logits_prod.clone(), with_row, no_row)
        }));
        match out {
            Ok((cfg, sum_exp, grad, with_row, no_row)) => {
                assert_eq!(
                    cfg.frac_bits,
                    honest_cfg.frac_bits + delta,
                    "the forgery must actually move the declared frac"
                );
                let worst = sum_exp
                    .iter()
                    .zip(&honest.hb.sum_exp_int)
                    .map(|(&a, &b)| (a as f64 - b as f64).abs() / (b as f64).max(1.0))
                    .fold(0.0f64, f64::max);
                let grad_moved = grad != honest.hb.grad_logits_prod;
                println!(
                    "[HEAD-WIDEEXP] +{delta}  frac_bits={}  max |dSum(exp)|/Sum={worst:.3e}  \
                     grad_logits moved={grad_moved}  with row={}  without row={}",
                    cfg.frac_bits,
                    if with_row { "ACCEPTED" } else { "refused" },
                    if no_row { "ACCEPTED" } else { "refused" }
                );
                // The re-ranking this gate inherited, still asserted: if a
                // future shape lets the config reach the gradient, the
                // "resolution re-expression" reading is WRONG and must be
                // re-ranked rather than quoted stale.
                assert!(
                    !grad_moved,
                    "delta={delta}: the CE GRADIENT moved — finding #8's recorded reading is \
                     then wrong and the finding is exploitable"
                );
                if !with_row {
                    refused += 1;
                }
                if no_row {
                    accepted_pre_row += 1;
                }
            }
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default();
                panic!("+{delta} must be BUILDABLE for this gate to say anything: {msg}");
            }
        }
    }
    assert_eq!(refused, 3, "every over-declared config must now be REFUSED by the row");
    assert_eq!(
        accepted_pre_row, 3,
        "MUTATION: with the row off — and every OTHER exponent row on — all three must still \
         be ACCEPTED, which is the state 8a733ae measured and this row replaces"
    );

    // --- the other three fields, isolated at the row ---------------------
    let row = |cfg: crate::wide_exp::WideExpConfig| {
        validate_train_exponents(
            FX_X0_FRAC,
            &honest.fwd.caps,
            &honest.fwd.attn_rms,
            &honest.fwd.mlp_rms,
            &honest.fwd.head_rms,
            Some(HeadWideExp { cfg, rf: &head_rf, unemb_fp8: &unemb_fp8 }),
            &honest.proof.layers,
            honest.proof.forward.as_deref(),
            &honest.leaves,
            &fx.rope,
            adims_of(&fx),
        )
    };
    assert!(row(honest_cfg).is_ok(), "control: the honest config passes the row");
    for (tag, cfg) in [
        ("digit_bits", crate::wide_exp::WideExpConfig { digit_bits: 7, ..honest_cfg }),
        ("out_frac_bits", crate::wide_exp::WideExpConfig { out_frac_bits: 31, ..honest_cfg }),
        ("num_digits", crate::wide_exp::WideExpConfig { num_digits: 3, ..honest_cfg }),
        ("num_digits", crate::wide_exp::WideExpConfig { num_digits: 9, ..honest_cfg }),
        (
            "frac_bits",
            crate::wide_exp::WideExpConfig { frac_bits: analytic + 1, ..honest_cfg },
        ),
    ] {
        match row(cfg) {
            Err(TrainExponentFault::Exp(ExponentFault::HeadWideExp { which, .. }))
                if which == tag => {}
            other => panic!("{tag}: not refused at its own field: {other:?}"),
        }
    }
    // …and the bound is a BOUND: a config one bit UNDER the analytic value
    // passes the row (it is the prover's own realized frac that pins it from
    // below, arithmetically, not this row).
    assert!(
        row(crate::wide_exp::WideExpConfig { frac_bits: analytic, ..honest_cfg }).is_ok(),
        "the row is `<= analytic`, so the analytic value itself must pass"
    );
}

/// **GATE (VERIFIER-BOUNDARY finding #7) — THE `r_frac` ARGUMENT, TESTED
/// RATHER THAN INHERITED.**
///
/// `RmsNormParams::r_frac` is the one field of the struct with no equality
/// row at any of the three training sites. The argued reason for leaving it
/// absorbed-only (`RmsNormParams::check_bound_to`'s doc) is:
///
/// > `r_frac` is deliberately NOT derived: it is a precision choice, and once
/// > `in_frac` is pinned clause (4) forces `r_mag²·s_mag ≈ 2^(2·r_frac+s_frac)`
/// > for whatever `r_frac` is declared, so every accepted pair denotes the
/// > same real `r`.
///
/// The recorded `head_rms` blocker turned out to be simply wrong when it was
/// executed, so this one is executed too, in three parts.
///
/// # (A) The DECLARATION alone, at all THREE sites — refused, both directions
///
/// A verifier handed an honest proof and a moved `r_frac` must reject. §5.2
/// measured this at the head only (`r_frac±1 -> verify false`); here it is
/// attn, mlp AND head, and ±1/±4. Note WHAT rejects: not
/// `validate_train_exponents` (there is no row), but
/// `head::certified_rf`, which rebuilds the row-scale operand as
/// `r_magnitude·2^-r_frac` — so the verifier's forward `rowscale_reduce` is
/// multiplying by a different vector than the prover did.
///
/// # (B) A CONSISTENT prover — the thing the argument is actually about
///
/// [`derive_row_scales_forged`] re-derives every site's row scale AT the
/// moved frac, so the step is internally consistent and the verifier is told
/// the same `r_frac` the prover used. That is the only shape in which
/// "another accepted `(r_mag, r_frac)`" exists at all, and it VERIFIES —
/// with the real row scale unchanged to within its own ulp. The argument's
/// conclusion holds.
///
/// # (C) …and it holds for a STRONGER reason than the one recorded
///
/// On this path `r_magnitude` is **not a prover choice at all**:
/// `resident::reduce::drmsnorm_reduce` recomputes it as
/// `rsqrt_magnitude(s_real, r_frac)` from the revealed `sum_sq`, and the (a)
/// row-RLC binds that `sum_sq` to `x`. So the pair has ONE degree of freedom,
/// and clause (4) never has to arbitrate between two magnitudes at one frac.
///
/// # What the measurement DOES turn up, and it is not `r_frac`'s
///
/// The set of real `r` clause (4) accepts is
/// `{m·2^-f : |m²·2^-2f·s − 1| < 2^-acc}`. Its UPPER end is
/// `√((1+2^-acc)/s)` — independent of `f`, which is the argument. Its LOWER
/// end at `acc > 0` is `√((1−2^-acc)/s)`, also independent of `f`. At
/// **`acc = 0`** — which is what the training fixture runs — the lower end
/// collapses to the grid floor `2^-f`, and THAT does move with `r_frac`. The
/// printed table below shows both. It is the one-sided-band defect
/// `check_geometry_bound_to`'s doc already records, seen through `r_frac`
/// rather than a new `r_frac` defect: at `acc = 0` a prover can take `m = 1`
/// at the HONEST frac and get `r = 2^-k` already. Fixing `accuracy_bits`
/// (a separate workstream) closes it; deriving `r_frac` would not.
#[test]
fn the_rmsnorm_r_frac_argument_holds_and_here_is_why() {
    use crate::stark::norm::RmsNormParams;
    let (fx, silu_spec) = tamper_fixture();
    let honest = run(&fx);
    assert!(
        verifies(&honest, &public(&honest, &fx, &silu_spec, None), Checks::ALL),
        "control: the honest step must verify"
    );

    // ---- (A) the DECLARATION alone, all three sites, both directions ----
    for site in ["attn", "mlp", "head"] {
        for d in [1i32, -1, 4, -4] {
            let mut a = honest.fwd.attn_rms.clone();
            let mut m = honest.fwd.mlp_rms.clone();
            let mut h = honest.fwd.head_rms;
            let bump = |p: &mut RmsNormParams| {
                p.r_frac = (p.r_frac as i32 + d).max(0) as u32;
            };
            match site {
                "attn" => bump(&mut a[0]),
                "mlp" => bump(&mut m[0]),
                _ => bump(&mut h),
            }
            let mut pubp = public(&honest, &fx, &silu_spec, None);
            pubp.attn_rms = &a;
            pubp.mlp_rms = &m;
            pubp.head_rms = h;
            let exp = validate_train_exponents(
                FX_X0_FRAC, &honest.fwd.caps, &a, &m, &h, None, &honest.proof.layers,
                honest.proof.forward.as_deref(), &honest.leaves, &fx.rope, adims_of(&fx),
            );
            let v = verifies(&honest, &pubp, Checks::ALL);
            println!(
                "[RFRAC-A] site={site} r_frac{d:+}  validate_exponents={:<58}  verify={v}",
                match &exp { Ok(()) => "Ok".to_string(), Err(e) => format!("{e:?}") }
            );
            assert!(
                !v,
                "site={site} d={d}: a moved r_frac declaration must not verify — \
                 `certified_rf` rebuilds the row-scale operand from it"
            );
        }
    }

    // ---- (B) a CONSISTENT prover at a different precision ---------------
    //
    // The forward spec is rebuilt from EACH run's own bin spec: a finer
    // `r_frac` moves `gate_frac`, and a stale spec would refuse the step at
    // the fixture's forward-table check rather than at anything protocol.
    let decode_r = |v: B, f: u32| -> f64 {
        let (sgn, m) = crate::wide::decompose_exact_dyadic::<B>(v, f, 62)
            .expect("a row scale is an exact dyadic at its own frac");
        (if sgn { -1.0 } else { 1.0 }) * m as f64 * 2f64.powi(-(f as i32))
    };
    let honest_r0 = decode_r(honest.fwd.attn_r[0][0], honest.fwd.attn_rms[0].r_frac);
    for delta in [1u32, 2, 4, 8] {
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let r = run_cfg(
                &fx,
                Forge { r_frac: Some(delta), ..Forge::default() },
                None,
                Joins::ALL,
                None,
            );
            let st = fx.silu_tbl.clone();
            let i2 = r.silu_idx;
            let sspec = move |g: B| st[mlp::silu_index(g, i2.gate_frac, i2.gate_shift)];
            let v = verifies(&r, &public(&r, &fx, &sspec, None), Checks::ALL);
            (r.fwd.attn_rms[0].r_frac, decode_r(r.fwd.attn_r[0][0], r.fwd.attn_rms[0].r_frac), v)
        }));
        match out {
            Ok((rf, r0, v)) => {
                assert_eq!(
                    rf,
                    honest.fwd.attn_rms[0].r_frac + delta,
                    "the forgery must actually move the declared r_frac"
                );
                let rel = (r0 - honest_r0).abs() / honest_r0;
                println!(
                    "[RFRAC-B] +{delta}  declared r_frac={rf}  real r0={r0:.9}  \
                     |dr|/r={rel:.3e}  verify={v}"
                );
                assert!(v, "+{delta}: an internally CONSISTENT precision choice must verify");
                assert!(
                    rel < 2f64.powi(-(honest.fwd.attn_rms[0].r_frac as i32)),
                    "+{delta}: the accepted pair must denote the SAME real r to within the \
                     HONEST frac's ulp — that is the whole of the argued reason"
                );
            }
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default();
                println!("[RFRAC-B] +{delta} -> PROVER REFUSED: {msg}");
            }
        }
    }

    // ---- (C) the accepted real-`r` SET, as a function of r_frac ----------
    //
    // Pure clause-(4) arithmetic on the honest layer-0 attention site. The
    // analytic band is `r² s ∈ (1 − 2^-acc, 1 + 2^-acc)`, i.e.
    // `r ∈ (√((1−2^-acc)/s), √((1+2^-acc)/s))` — a statement with no `r_frac`
    // in it. What `r_frac` chooses is the GRID the prover may land on inside
    // that band. So the test is CONTAINMENT: every accepted real `r`, at every
    // frac, inside the band.
    let rms = honest.fwd.attn_rms[0];
    let x = &honest.attn_x_h[0];
    let cols = 1usize << rms.n_col;
    let ms_frac = 2 * rms.in_frac + rms.n_col as u32;
    let eps: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(rms.n_col as i32));
    let ss: B = x[..cols].iter().map(|&v| v * v).sum();
    let s_field = ss * inv_n + eps;
    let s_real = reduce::drmsnorm_s_real(s_field, ms_frac);
    let k = rms.r_frac;
    for acc in [0u32, 8] {
        let alo = ((1.0 - 2f64.powi(-(acc as i32))).max(0.0) / s_real).sqrt();
        let ahi = ((1.0 + 2f64.powi(-(acc as i32))) / s_real).sqrt();
        for f in [k.saturating_sub(2), k, k + 2, k + 6] {
            let probe = |m: u64| {
                let p = RmsNormParams { r_frac: f, accuracy_bits: acc, ..rms };
                crate::reduce::check_rsqrt_approx(s_field, m, f, ms_frac, acc, p.s_mag_bits::<B>())
            };
            let scale = 2f64.powi(-(f as i32));
            let hi_m = ((ahi / scale).ceil() as u64) + 2;
            let acc_set: Vec<u64> = (1..=hi_m).filter(|&m| probe(m)).collect();
            let span = acc_set
                .first()
                .map(|&lo| (lo as f64 * scale, *acc_set.last().unwrap() as f64 * scale));
            println!(
                "[RFRAC-C] acc={acc} r_frac={f}  band=({alo:.6e}, {ahi:.6e})  \
                 accepted={} points, real r in {:?}",
                acc_set.len(),
                span.map(|(a, b)| format!("[{a:.6e}, {b:.6e}]"))
            );
            if let Some((lo, hi)) = span {
                assert!(
                    lo >= alo - scale && hi <= ahi + scale,
                    "acc={acc} r_frac={f}: clause (4) accepted a real r OUTSIDE the \
                     `r_frac`-free analytic band — the argued reason would then be FALSE"
                );
                if acc == 0 {
                    // The band's own lower end is 0 here, so the grid floor IS
                    // the lower end and it DOES move with `r_frac`. Recorded as
                    // the one-sided-band defect (`check_geometry_bound_to`'s
                    // doc), not as an `r_frac` defect: at acc=0 a prover can
                    // already take m=1 at the HONEST frac.
                    assert!(
                        (lo - scale).abs() < scale * 0.5,
                        "acc=0: the lower end should BE the grid floor 2^-r_frac"
                    );
                }
            }
        }
    }
}

/// The dims at which the T10 alphabet-vs-realized defect is REACHABLE **at
/// both of its sites at once**.
///
/// Identical in every other respect to [`fixture`] — same weight law, same
/// embedding law, same token ids — so the only thing separating a step that
/// enters the all-even branch from one that does not is the shape. MEASURED
/// over `n_layers ∈ {2,3} × n_s_vars ∈ {2,3} × n_model_vars ∈ {3,4} ×
/// n_ff_vars ∈ {3,4} × n_vocab_vars ∈ {3,4}`: 24 of the 32 shapes reach the
/// branch somewhere, `n_model_vars = 2` (the old fixture) reaches it nowhere,
/// and this is the smallest that reaches BOTH the `mlp` and the `attn` site
/// — layer 1's MLP at realized 5 vs alphabet 6 (the executed witness from
/// `tests/train_profile_residue.rs`, which is L=2 at the same widths) and
/// layer 2's attention at 5 vs 6.
fn all_even_dims() -> InferenceDims {
    InferenceDims {
        n_layers: 3,
        n_s_vars: 3,
        n_model_vars: 4,
        n_ff_vars: 4,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 4,
    }
}

/// GATE (T10, the liveness half) — an ALL-EVEN activation is not refused.
///
/// # The defect, and why "a fixture that happens not to hit it" proves nothing
///
/// T10 derives `RmsNormParams::in_frac` instead of accepting it, and the
/// first cut derived the wrong number: `revealed_frac`, the cast reveal's
/// target ALPHABET frac (`scale::quantized_frac`, which scores the format
/// grid off the UNREDUCED `Dyadic::dyadic()` — `Fp8`'s `1.0` comes back as
/// `8·2^-3` and scores 3). The honest prover declares
/// [`rms_site`] → [`activation_frac`], the REALIZED frac: the smallest at
/// which the values actually present are exact dyadics.
///
/// The two coincide unless the buffer carries a spare factor of two. Every
/// L=2 fixture in this module ran at `n_model_vars = 2` — four columns of
/// powers of two — where they always coincide, so the whole suite was green
/// on a verifier that REFUSED HONEST STEPS. It took
/// `tests/train_profile_residue.rs` at 4/4 to find it, by accident.
///
/// This gate removes the accident. It runs the same step at
/// [`all_even_dims`] and asserts, in order:
///
/// 1. the branch is REACHED — at least one RMSNorm site's buffer really is
///    all-even, i.e. its realized frac is STRICTLY below its alphabet's, and
///    the honest prover declared the realized one. Printed, with the site.
/// 2. …and the step VALIDATES anyway.
/// 3. …and the equality is still an EQUALITY at exactly those sites: all
///    four T10 forgeries are re-run at every all-even `(layer, site)` arm 1
///    found, not just at layer 0, so the realized derivation the fix added is
///    covered by forgeries of its own rather than inheriting layer 0's.
///
/// MUTATION LOG (each reverted after; see the report for the raw output):
///   * `mlp.rms_in` derived from `revealed_frac` (the alphabet) again
///       -> RED at arm 2: `RmsParam { layer: 1, which: "mlp",
///          fault: InFrac { declared: 5, derived: 6 } }` — the original bug,
///          reproduced.
///   * `attn.rms_in` derived from the alphabet `x_frac` chain again
///       -> RED at arm 2: `RmsParam { layer: 2, which: "attn",
///          fault: InFrac { declared: 5, derived: 6 } }` — the SIBLING,
///          which no test in the repo previously reached.
///   * `check_geometry_bound_to` -> `Ok(())` -> RED at arm 3 (every arm).
#[test]
fn an_all_even_activation_is_not_refused() {
    use crate::resident::model::sound::{revealed_frac, revealed_realized_frac};
    use crate::stark::norm::RmsParamFault;

    let fx = fixture_dims(all_even_dims());
    let nl = fx.dims.n_layers;
    let r = run(&fx);
    let declared: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    let fwd_layers =
        r.proof.forward.as_deref().expect("Joins::ALL proves the forward chain");

    // --- ARM 1: the all-even branch is REACHED ---------------------------
    // `fwd` is in REDUCTION order; `nl - 1 - l` is layer `l`.
    let mut all_even: Vec<(usize, &str, u32, u32)> = Vec::new();
    for l in 0..nl {
        let fp = &fwd_layers[nl - 1 - l];
        // The MLP site normalizes the quantized `x2` — this cast's targets.
        let (alpha, real) = (
            revealed_frac(&fp.mlp.mlp.cast).get(),
            revealed_realized_frac(&fp.mlp.mlp.cast).get(),
        );
        assert!(real <= alpha, "layer {l} mlp: realized {real} > alphabet {alpha}");
        eprintln!("[T10] layer {l} mlp  alphabet {alpha} realized {real} \
                   declared {}", r.fwd.mlp_rms[l].in_frac);
        assert_eq!(
            r.fwd.mlp_rms[l].in_frac, real,
            "layer {l} mlp: the honest prover must declare the REALIZED frac"
        );
        if real < alpha {
            all_even.push((l, "mlp", real, alpha));
        }
        // The ATTENTION site of layer `l+1` normalizes THIS layer's `x3`.
        if l + 1 < nl {
            let (alpha, real) = (
                revealed_frac(&fp.mlp.x3_cast).get(),
                revealed_realized_frac(&fp.mlp.x3_cast).get(),
            );
            assert!(real <= alpha, "layer {} attn: realized {real} > alphabet {alpha}", l + 1);
            eprintln!("[T10] layer {} attn alphabet {alpha} realized {real} \
                       declared {}", l + 1, r.fwd.attn_rms[l + 1].in_frac);
            assert_eq!(
                r.fwd.attn_rms[l + 1].in_frac, real,
                "layer {} attn: the honest prover must declare the REALIZED frac", l + 1
            );
            if real < alpha {
                all_even.push((l + 1, "attn", real, alpha));
            }
        }
    }
    assert!(
        !all_even.is_empty(),
        "NO site at these dims has an all-even buffer, so this gate never enters the \
         branch it exists to cover and proves nothing. Move the fixture until one does — \
         do NOT delete the assertion."
    );
    // BOTH sites, exactly. `!is_empty()` alone would pass on one site having
    // drifted onto the other, and the whole reason this defect shipped is
    // that a fix landed in one family and survived in its twin.
    for want in [(1usize, "mlp", 5u32, 6u32), (2, "attn", 5, 6)] {
        assert!(
            all_even.contains(&want),
            "the EXECUTED witness {want:?} is not in {all_even:?}. If the fixture \
             legitimately moved, update the tuple — but keep an EXACT one per site: \
             this gate is worthless if it stops entering the branch."
        );
    }

    // --- ARM 2: …and the honest step is ACCEPTED -------------------------
    // This is the whole regression: before the fix this returned
    // `RmsParam { layer: 1, which: "mlp", fault: InFrac { declared: 5, derived: 6 } }`.
    validate_train_exponents_parts(
        FX_X0_FRAC, &declared, &constants, &r.fwd.attn_rms, &r.fwd.mlp_rms, &r.fwd.head_rms,
        None,
        &r.proof.layers, Some(fwd_layers), &r.leaves, &fx.rope, adims_of(&fx),
    )
    .expect("an honest step with an all-even activation must VALIDATE");
    // …end to end, not just through the exponent validator.
    let st = fx.silu_tbl.clone();
    let idx = run_silu_idx(&r);
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);
    let mut vt = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound(&r.pcs, &r.commitments, &pubp, &opening(&r), &mut vt, &r.proof)
            .is_some(),
        "an honest step with an all-even activation must VERIFY"
    );

    // --- ARM 3: the row is still an EQUALITY, at the all-even sites ------
    // The forgery gate above runs at layer 0, where realized == alphabet and
    // the derivation the fix changed is never exercised. Re-run all four
    // forgeries at every site arm 1 found, so the realized derivation is
    // covered by forgeries of its own.
    let forge = |layer: usize, which: &str, f: &dyn Fn(&mut RmsNormParams)| {
        let (mut a, mut m) = (r.fwd.attn_rms.clone(), r.fwd.mlp_rms.clone());
        f(if which == "attn" { &mut a[layer] } else { &mut m[layer] });
        validate_train_exponents_parts(
            FX_X0_FRAC, &declared, &constants, &a, &m, &r.fwd.head_rms, None, &r.proof.layers,
            Some(fwd_layers), &r.leaves, &fx.rope, adims_of(&fx),
        )
    };
    for &(layer, which, _, _) in &all_even {
        let expect = |got: Result<(), TrainExponentFault>,
                      tag: &str,
                      want: fn(&RmsParamFault) -> bool| {
            match got {
                Err(TrainExponentFault::RmsParam { layer: gl, which: w, ref fault })
                    if gl == layer && w == which && want(fault) => {}
                ref other => panic!(
                    "layer {layer} {which}: {tag} accepted or misattributed: {other:?}"
                ),
            }
        };
        let is_in_frac = |f: &RmsParamFault| matches!(f, RmsParamFault::InFrac { .. });
        // (a) the wrap-regime `in_frac` the T1 attack needs…
        expect(forge(layer, which, &|p| p.in_frac += 27), "in_frac+27", is_in_frac);
        // (b) …and off-by-one in BOTH directions. `+1` is the one that
        // matters most here: at an all-even site it is EXACTLY the alphabet
        // frac, i.e. the value the pre-fix verifier demanded and the value a
        // `declared <= alphabet` relaxation would wave through.
        for d in [1i32, -1] {
            expect(
                forge(layer, which, &|p| p.in_frac = (p.in_frac as i32 + d) as u32),
                if d > 0 { "in_frac+1 (== the alphabet frac)" } else { "in_frac-1" },
                is_in_frac,
            );
        }
        // (c) eps is a public constant.
        expect(forge(layer, which, &|p| p.eps_magnitude = 1 << 40), "eps", |f| {
            matches!(f, RmsParamFault::Eps { .. })
        });
        // (d) the row width is a public dimension.
        expect(forge(layer, which, &|p| p.n_col += 1), "n_col", |f| {
            matches!(f, RmsParamFault::NCol { .. })
        });
    }
}

/// GATE — every exponent site the training path declares is REFUSED at +1
/// and at -1, at the layer it belongs to, and for a reason the direction
/// rule predicts.
///
/// Eleven sites, both directions, on a real two-layer step. Every one of them
/// is refused by an EQUALITY here, so all of them must come back
/// `Mismatch` — including the two the forward TIGHTENS (`mlp.h` since the
/// operand edge, `layer.x3`), whose analytic bound and tightening are both
/// against the PROOF's own copy and therefore cannot move under a
/// declaration-only bump. `layer.x3` is the exception with NO such
/// equality; see its arm.
///
/// MUTATION EVIDENCE, executed: disabling any one of `layer.x`, `attn.n1`,
/// `attn.rope_out`, `attn.v_pre`, `attn.head.num`, `attn.attn`, `mlp.xc`,
/// `mlp.out`, `mlp.h_op` (the capture-vs-proof row) in
/// `validate_train_exponents_parts` turns this gate RED, one at a time — the
/// checks are independent and none is carried by a neighbour. Disabling
/// `mlp.h_op`'s OTHER row (the `operand_frac` equality) leaves this gate
/// green and turns
/// `a_self_consistent_operand_scale_forgery_is_refused_at_mlp_h_op` red
/// instead, which is how the two rows are shown to be disjoint.
#[test]
fn every_training_exponent_site_refuses_a_declaration_off_by_one() {
    let fx = fixture(2, 2, 1);
    let r = run(&fx);
    let base: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    assert!(
        run_exp_validator(&r, &fx, &base, &constants).is_ok(),
        "the honest step's exponents must validate"
    );

    type Bump = fn(&mut DeclaredLayerFracs, i32);
    let sites: &[(&str, Bump)] = &[
        ("layer.x", |d, k| d.x = (d.x as i32 + k) as u32),
        ("attn.n1", |d, k| d.n1 = (d.n1 as i32 + k) as u32),
        ("attn.rope_out", |d, k| d.rope_out = (d.rope_out as i32 + k) as u32),
        ("attn.v_pre", |d, k| d.v_pre = (d.v_pre as i32 + k) as u32),
        ("attn.head.num", |d, k| d.num[0] = (d.num[0] as i32 + k) as u32),
        ("attn.attn", |d, k| d.attn = (d.attn as i32 + k) as u32),
        ("mlp.xc", |d, k| d.xc = (d.xc as i32 + k) as u32),
        ("mlp.h", |d, k| d.h = (d.h as i32 + k) as u32),
        ("mlp.h_op", |d, k| d.h_op = (d.h_op as i32 + k) as u32),
        ("mlp.out", |d, k| d.out = (d.out as i32 + k) as u32),
        ("layer.x3", |d, k| d.x3 = (d.x3 as i32 + k) as u32),
    ];
    for &(site, bump) in sites {
        for &k in &[1i32, -1] {
            let mut d = base.clone();
            bump(&mut d[1], k);
            if d[1] == base[1] {
                continue; // a frac already at 0 cannot go down
            }
            let res = run_exp_validator(&r, &fx, &d, &constants);
            if site == "layer.x3" {
                // MEASURED, and stated rather than papered over. A
                // declaration-only bump at `layer.x3` is ACCEPTED by the
                // validator in BOTH directions, because the two checks it
                // has there read the REVEAL, not the declaration:
                //   * `declared <= analytic` — the honest `x3_frac` sits
                //     strictly BELOW `sum(xc, out_c)` (the forward tightens
                //     it), so `+1` is still inside the bound; and
                //   * maximal tightening — `min tz` is computed over the
                //     revealed mantissas, which a declaration-only forgery
                //     does not move, so `tz == 0` holds either way.
                // The reasoning in `SOUNDNESS.md` that makes those two
                // reconstruct `scale::tighten`'s unique answer assumes the
                // mantissas are stated AT the declared frac, i.e. that a
                // prover changing the declaration RE-RUNS its cast. Against
                // a fixed reveal the pair is silent, and this asserts that
                // it is — so the residual is a fact in the suite.
                //
                // What actually pins `layer.x3` is the cast argument itself
                // (`cast::verify_chained_ext`), which spends the declared
                // frac twice — `rounding_ok` per element and
                // `fixed_point_to_field` for the emitted wide claim — and
                // absorbs it under `CAST_FRAC_TAG`. That is gated
                // separately by
                // `the_x3_declaration_is_pinned_by_its_own_cast_argument`.
                assert!(
                    res.is_ok(),
                    "layer.x3/{k}: the validator is EXPECTED to be silent here \
                     (see the comment). If this now rejects, the note above and \
                     SOUNDNESS.md's `layer.x3` residual are both stale."
                );
                continue;
            }
            let fault = res.expect_err(&format!(
                "site {site} bumped by {k} must be REFUSED — it is a declaration \
                 the dataflow does not produce"
            ));
            match &fault {
                TrainExponentFault::Exp(ExponentFault::Mismatch { layer, .. }) => {
                    assert_eq!(*layer, 1, "{site}/{k}: refused at the wrong LAYER")
                }
                TrainExponentFault::Exp(ExponentFault::OverAnalytic { layer, .. }) => {
                    assert_eq!(*layer, 1, "{site}/{k}: refused at the wrong LAYER");
                    panic!(
                        "{site}/{k}: no site should fail an analytic BOUND on a \
                         DECLARATION-only bump — `mlp.h`'s bound is against the \
                         PROOF's `h_frac`, which this does not move"
                    );
                }
                TrainExponentFault::Exp(ExponentFault::NotTightened { layer, .. }) => {
                    assert_eq!(*layer, 1, "{site}/{k}: refused at the wrong LAYER");
                    panic!("{site}/{k}: a declaration-only bump cannot move tightening");
                }
                other => panic!("{site}/{k}: refused for the wrong REASON: {other:?}"),
            }
        }
    }

    // Every site whose fault the loop above accepts generically must also
    // NAME itself, so no site can be passing on a neighbour's check.
    // MEASURED faults, `L=2 2q/1kv`, layer 1, `+1`:
    //   layer.x 10 vs 9 | attn.n1 14 vs 13 | attn.rope_out 21 vs 20
    //   attn.v_pre 12 vs 11 | attn.head.num 14 vs 13 | attn.attn 14 vs 13
    //   mlp.xc 9 vs 8 | mlp.out 23 vs 24 (the proof-copy equality)
    type B2 = fn(&mut DeclaredLayerFracs, i32);
    let named: &[(&str, B2)] = &[
        ("layer.x", |d, k| d.x = (d.x as i32 + k) as u32),
        ("attn.n1", |d, k| d.n1 = (d.n1 as i32 + k) as u32),
        ("attn.rope_out", |d, k| d.rope_out = (d.rope_out as i32 + k) as u32),
        ("attn.v_pre", |d, k| d.v_pre = (d.v_pre as i32 + k) as u32),
        ("attn.head.num", |d, k| d.num[0] = (d.num[0] as i32 + k) as u32),
        ("attn.attn", |d, k| d.attn = (d.attn as i32 + k) as u32),
        ("mlp.xc", |d, k| d.xc = (d.xc as i32 + k) as u32),
        // Since the OPERAND EDGE landed (CODESIGN §2.1), `mlp.out` is a plain
        // EQUALITY — `mul(frac(h_op), frac(Wdown))`, both factors on an fp8
        // FORMAT grid — so it names itself in both directions.
        ("mlp.out", |d, k| d.out = (d.out as i32 + k) as u32),
        // `mlp.h` is the tightened site the operand edge introduced. Its
        // analytic bound and its tightening are both against the PROOF's
        // `h_frac`, so a CAPTURE-side bump is caught by the third check —
        // the capture-vs-proof equality.
        ("mlp.h", |d, k| d.h = (d.h as i32 + k) as u32),
        // …and the PER-TENSOR OPERAND SCALE, likewise via the capture-vs-proof
        // equality. The EQUALITY against `operand_frac` is what a PROOF-side
        // forgery meets; see
        // `a_self_consistent_operand_scale_forgery_is_refused_at_mlp_h_op`.
        ("mlp.h_op", |d, k| d.h_op = (d.h_op as i32 + k) as u32),
    ];
    for &(site, bump) in named {
        let mut d = base.clone();
        bump(&mut d[1], 1);
        match run_exp_validator(&r, &fx, &d, &constants) {
            Err(TrainExponentFault::Exp(ExponentFault::Mismatch { site: s, .. })) => {
                assert_eq!(s, site, "the fault must name its own site")
            }
            other => panic!("{site}: expected a Mismatch naming the site, got {other:?}"),
        }
    }
}

/// GATE (NET (2), TRAINING — the row this validator was MISSING) — the
/// PER-TENSOR OPERAND SCALE is not a free prover parameter on the training
/// path either.
///
/// # The gap, as the delta review executed it (mutation M2)
///
/// The operand-edge cast declares `h_op_frac` and states its fp8 TARGETS
/// there. A prover that picks `honest + 8` and RE-RUNS the cast at that scale
/// ships a proof that is internally SELF-CONSISTENT: the cast argument checks
/// each revealed rounding against the declared frac and is satisfied,
/// `CAST_FRAC_TAG` absorbs the frac actually used, and `mlp.out`'s equality is
/// stated in terms of the same declaration. All 21 training gates passed on
/// it. What it buys is a quantizer eight binades off the buffer — a large
/// fraction of the nonzero operand FLUSHED TO ZERO, i.e. a different forward,
/// proven correctly.
///
/// # Why a POST-HOC field tamper is the same test here, and this proves it
///
/// The `mlp.h_op` row reads exactly two things: `h_op_frac`, and the MAXIMUM
/// of the cast reveal's WIDE MAGNITUDES. Those magnitudes are decomposed at
/// `wide_frac` (= `h_frac`) by `resident::reduce::cast_reduce_scaled`, so they
/// do **not** move when the prover re-runs the cast at a different TARGET
/// scale. Clause (b) below asserts that as a fact rather than asserting it in
/// prose: it re-casts the honest `h` at the forged scale and checks the
/// reveal's inputs to this row are byte-identical. Therefore the self-
/// consistent forgery and the field tamper of clause (a) present the row with
/// the SAME input and are refused identically.
///
/// Clause (c) measures what the row prevents — the range the forged scale
/// throws away, and the delta at which that becomes flush-to-zero — so the
/// gate says why the row is worth having, not just that it fires.
///
/// # MUTATION EVIDENCE, executed — the two rows are DISJOINT
///
/// * Disable the EQUALITY row (`h_op_frac` vs `operand_frac` of the reveal):
///   THIS gate turns red;
///   `every_training_exponent_site_refuses_a_declaration_off_by_one` stays
///   green.
/// * Disable the CAPTURE-vs-PROOF row: that gate turns red and this one stays
///   green.
///
/// Neither row is carried by the other, and neither is carried by a
/// neighbouring site.
#[test]
fn a_self_consistent_operand_scale_forgery_is_refused_at_mlp_h_op() {
    let fx = fixture(2, 2, 1);
    let r = run(&fx);
    let base: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    assert!(
        run_exp_validator(&r, &fx, &base, &constants).is_ok(),
        "the honest step's exponents must validate"
    );
    let nl = fx.dims.n_layers;
    // Layer 1 in LAYER order is `nl - 1 - 1` in the forward's REDUCTION order.
    let (layer, fidx) = (1usize, nl - 1 - 1);

    // (a) the PROOF's declaration, at the scale-defining delta and at ±1.
    for delta in [8i64, 1, -1] {
        let mut r2 = run(&fx);
        let fwd = r2.proof.forward.as_mut().expect("the chain is on");
        let honest = fwd[fidx].mlp.mlp.h_op_frac;
        let bad = (honest as i64 + delta).max(0) as u32;
        if bad == honest {
            continue; // saturated at 0; nothing was actually changed
        }
        fwd[fidx].mlp.mlp.h_op_frac = bad;
        assert_eq!(
            run_exp_validator(&r2, &fx, &base, &constants),
            Err(TrainExponentFault::Exp(ExponentFault::Mismatch {
                layer,
                site: "mlp.h_op",
                declared: bad,
                recomputed: honest,
            })),
            "net (2) must refuse a shifted operand scale ({delta:+}) AT `mlp.h_op` — \
             it is recomputable from the reveal, so this is an EQUALITY, not a bound"
        );
    }

    // (b) …and the self-consistent re-cast presents the row with the SAME
    //     input, so (a) covers it. The reveal's wide magnitudes are stated at
    //     `h_frac`; only the TARGETS move with the scale.
    let cap = &r.fwd.caps[layer];
    let (h_frac, honest_op) = (cap.mlp.h_frac, cap.mlp.h_op_frac);
    let h_host = cap.mlp.h.host_view().to_vec();
    let forged_op = honest_op + 8;
    let recast = crate::cast::cast_values_scaled_checked::<B, Fp8>(&h_host, h_frac, forged_op)
        .expect("the wide `h` decodes at its own frac at any target scale");
    let mags_of = |q: &[Fp8]| -> Vec<u64> {
        h_host
            .iter()
            .zip(q)
            .map(|(v, _)| {
                crate::wide::decompose_exact_dyadic::<B>(*v, h_frac, crate::scale::MANTISSA_BITS)
                    .expect("the wide `h` is an exact dyadic at `h_frac`")
                    .1
            })
            .collect()
    };
    assert_eq!(
        mags_of(&cap.mlp.h_q),
        mags_of(&recast),
        "re-casting at a different TARGET scale must leave the reveal's WIDE \
         magnitudes untouched — that is why the row cannot be dodged by making \
         the forgery self-consistent"
    );
    assert_eq!(
        crate::scale::operand_frac::<Fp8>(mags_of(&recast).into_iter().max().unwrap_or(0)),
        honest_op,
        "…so the verifier recomputes the HONEST scale from the forged proof's own reveal"
    );

    // (c) what the row buys: the forged scale really does damage the operand.
    use crate::resident::mlp::sound::operand_edge_stats;
    let honest_st = operand_edge_stats(&h_host, h_frac, honest_op, &cap.mlp.h_q);
    let forged_st = operand_edge_stats(&h_host, h_frac, forged_op, &recast);
    eprintln!(
        "[M2] h_frac {h_frac} | honest op_frac {honest_op}: {honest_st}\n     \
         forged op_frac {forged_op} (+8): {forged_st}"
    );
    assert!(honest_st.nonzero > 0, "the fixture's SwiGLU product must not be all zeros");
    // (c1) The honest scale is MAXIMAL and saturation-free by construction, so
    //      any larger `op_frac` throws dynamic range away, one binade per
    //      frac — deterministic, and independent of how big the fixture is.
    assert_eq!(honest_st.saturated, 0, "the honest scale must be saturation-free");
    assert_eq!(
        forged_st.top_exp2,
        honest_st.top_exp2 - 8,
        "the +8 forgery must push the operand exactly eight binades DOWN the fp8 \
         alphabet (honest span 2^{}..2^{}, forged 2^{}..2^{})",
        honest_st.bot_exp2, honest_st.top_exp2, forged_st.bot_exp2, forged_st.top_exp2
    );
    // (c2) …and pushed far enough, that is FLUSH TO ZERO — a different forward,
    //      proven correctly. This 8-element fixture's product sits high enough
    //      that +8 alone only costs range, so the gate SEARCHES for the delta
    //      where the loss becomes destruction rather than asserting a rate the
    //      fixture cannot produce (the review measured 12.5 % at +8 on the real
    //      checkpoint's 2048/8192 shape, whose product sits far lower).
    let first_flush = (1u32..=48)
        .find(|d| {
            let q = crate::cast::cast_values_scaled_checked::<B, Fp8>(
                &h_host, h_frac, honest_op + d,
            )
            .expect("the wide `h` decodes at its own frac at any target scale");
            operand_edge_stats(&h_host, h_frac, honest_op + d, &q).flushed > 0
        })
        .expect("some over-declared operand scale must flush this buffer to zero");
    eprintln!("[M2] first flushing delta on this fixture: +{first_flush}");
    assert!(
        first_flush > 0,
        "an over-declared operand scale must eventually flush the operand — that \
         is the damage the `mlp.h_op` row prevents"
    );
}

/// GATE — `layer.x3`, the one declaration the validator is silent about, is
/// pinned by its OWN cast argument.
///
/// `cast::verify_chained_ext` spends the declared frac twice — `rounding_ok`
/// per revealed element, and `fixed_point_to_field` for the wide claim it
/// emits — and absorbs it under `CAST_FRAC_TAG`. So a prover that declares
/// `x3` one frac off against its own honest reveal is refused there, with a
/// `RoundingViolation` naming the first element that does not decode. This
/// is the companion to the `layer.x3` arm of
/// `every_training_exponent_site_refuses_a_declaration_off_by_one`: together
/// they say WHERE that site is bound, instead of implying the validator
/// binds it.
#[test]
fn the_x3_declaration_is_pinned_by_its_own_cast_argument() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let fwd = r.proof.forward.as_ref().expect("the chain is on");
    let x3_cast = &fwd[0].mlp.x3_cast;
    let honest = r.fwd.caps[0].x3_frac;
    let n_vars = fx.dims.n_s_vars + fx.dims.n_model_vars;
    // The honest declaration decodes the honest reveal.
    let mut t = Transcript::new(b"x3-frac");
    let claim = EvalClaim {
        point: vec![E::from(3u64); n_vars],
        value: E::from(0u64),
    };
    // (The out-claim is wrong on purpose — we only care WHICH error comes
    // back, and `rounding_ok` runs before the claim check.)
    let honest_err = crate::cast::verify_chained_ext::<Bf16>(
        &claim, n_vars, honest, &mut t, &x3_cast.cast,
    )
    .expect_err("the out-claim is deliberately bogus");
    assert!(
        matches!(honest_err, crate::cast::CastError::RoundingViolation { index } if index == usize::MAX),
        "at the HONEST frac every element must decode, so the only failure is \
         the (deliberately bogus) out-claim; got {honest_err:?}"
    );
    for k in [1i32, -1] {
        let bad = (honest as i32 + k) as u32;
        let mut t = Transcript::new(b"x3-frac");
        let err = crate::cast::verify_chained_ext::<Bf16>(
            &claim, n_vars, bad, &mut t, &x3_cast.cast,
        )
        .expect_err("a frac the reveal was not produced at must be refused");
        assert!(
            matches!(err, crate::cast::CastError::RoundingViolation { index } if index != usize::MAX),
            "frac {bad} (honest {honest}) must fail rounding_ok at a real ELEMENT, \
             not merely at the out-claim; got {err:?}"
        );
    }
}

/// GATE — the PUBLIC ATTENTION CONSTANTS the TRAINING path consumes out of
/// the prover's capture are refused when forged.
///
/// These are the ones the BACKWARD reads and nothing recomputed:
/// `verify_attn_softmax_forward_close_ext` takes `mask` and `tables`,
/// `AttnBwdPublic` takes `rope_c` / `rope_s`; `c_scale` rides along. A
/// prover that is INTERNALLY CONSISTENT — one that proved attention with no
/// causal mask at all, or a different `sqrt(d)`, or digit tables that are
/// not the exponential — hands over matching "public" parameters, and
/// before this the training verifier took them as truth. That is the A5
/// situation with a different noun.
///
/// MUTATION EVIDENCE (recorded): deleting the corresponding comparison in
/// `validate_train_exponents_parts` turns that arm green — the forged
/// constant is ACCEPTED. Each of the five is independent.
#[test]
fn a_forged_public_attention_constant_rejects_on_the_training_path() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let base: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let honest: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    assert!(
        run_exp_validator(&r, &fx, &base, &honest).is_ok(),
        "the honest step's public constants must validate"
    );

    let c0 = honest[0];
    // The `causal_mask` arm is GONE, and deliberately: the mask is no longer
    // a public parameter a prover can hand over. `causal_mask_mle` derives it
    // from the public dims at the one site that consumes it, so "no causal
    // mask at all" is unrepresentable rather than refused.
    let bad_scale = c0.c_scale + B::from(1u64);
    let mut bad_cos = c0.rope_c.to_vec();
    bad_cos[0] += B::from(1u64);
    let mut bad_sin = c0.rope_s.to_vec();
    bad_sin[0] += B::from(1u64);
    // Digit tables that are not the exponential's (the recorded
    // `WideExpConfig` FS-binding gap, training side).
    let mut bad_tables = c0.tables.clone();
    bad_tables.tables[0][0] += B::from(1u64);

    let cases: Vec<(&str, AttnConstantsRef<'_>)> = vec![
        ("c_scale", AttnConstantsRef { c_scale: bad_scale, ..c0 }),
        ("rope_cos", AttnConstantsRef { rope_c: &bad_cos, ..c0 }),
        ("rope_sin", AttnConstantsRef { rope_s: &bad_sin, ..c0 }),
        ("wide_exp_tables", AttnConstantsRef { tables: &bad_tables, ..c0 }),
    ];
    for (which, forged) in cases {
        match run_exp_validator(&r, &fx, &base, &[forged]) {
            Err(TrainExponentFault::PublicParam { layer, which: w }) => {
                assert_eq!(layer, 0);
                assert_eq!(w, which, "the fault must name the constant it refused");
            }
            other => panic!("forged {which} must be refused as a PublicParam, got {other:?}"),
        }
    }
}

/// GATE — the row-scale leaf the training validator derives `attn.n1` from is
/// the d-RMSNorm CERTIFICATE's, not a public parameter.
///
/// Forge `r_magnitude` in the proof's own certificate and `certified_rf`
/// returns a different vector, whose `leaf_frac` no longer reproduces the
/// declared `n1_frac`. This is what "the training path uses the certified
/// `rf` via the rsqrt tie" MEANS, executed rather than asserted: if the
/// validator were reading a caller-supplied `attn_r` instead, forging the
/// certificate would change nothing here.
///
/// MUTATION EVIDENCE (recorded): swapping `head::certified_rf(&lp.attn.drms,
/// ..)` for the fixture's own `attn_r` leaves the honest arm green and turns
/// this one green too — the gate measures the certificate and nothing else.
#[test]
fn the_training_row_scale_leaf_comes_from_the_rsqrt_certificate() {
    let fx = fixture(1, 2, 1);
    let mut r = run(&fx);
    let base: Vec<DeclaredLayerFracs> =
        r.fwd.caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> =
        r.fwd.caps.iter().map(attn_constants_of).collect();
    assert!(run_exp_validator(&r, &fx, &base, &constants).is_ok(), "honest");

    let rf0 = head::certified_rf(&r.proof.layers[0].attn.drms, &r.fwd.attn_rms[0])
        .expect("the honest attn RmsNormParams is admissible");
    let f0 = crate::scale::leaf_frac(&rf0).expect("the certified scale is a leaf");
    // The certificate says `r = m·2^-r_frac`; doubling every magnitude moves
    // the leaf frac by one and touches nothing else in the proof.
    for m in r.proof.layers[0].attn.drms.r_magnitude.iter_mut() {
        *m *= 2;
    }
    let rf1 = head::certified_rf(&r.proof.layers[0].attn.drms, &r.fwd.attn_rms[0])
        .expect("the forged attn RmsNormParams is still admissible");
    let f1 = crate::scale::leaf_frac(&rf1).expect("still a leaf");
    assert_ne!(f0, f1, "the forgery must actually move the certified leaf frac");
    match run_exp_validator(&r, &fx, &base, &constants) {
        Err(TrainExponentFault::Exp(ExponentFault::Mismatch { site, .. })) => {
            assert_eq!(site, "attn.n1", "the certificate feeds attn.n1's derivation")
        }
        other => panic!("a forged rsqrt certificate must move attn.n1, got {other:?}"),
    }
}

/// GATE — the public-metadata absorb is a real, framed, domain-separated
/// binding: two different exponent assignments, and two different leaf-frac
/// assignments, drive the transcript to different states.
///
/// This is the half of task 4 that IS available today. It does not prove the
/// leaf fracs describe the committed weights — see
/// [`absorb_train_public_metadata`] for what full binding needs — it proves
/// the declaration is part of the statement's fingerprint.
#[test]
fn the_training_public_metadata_absorb_separates_different_declarations() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let squeeze = |x0: u32, leaves: &[LayerLeafFracs]| -> B {
        let mut t = Transcript::new(b"leaf-absorb");
        absorb_train_public_metadata(
            r.step, &opening(&r).commitment(r.step), x0, fx.lr,
            &TrainLayerView::declared_of(&r.fwd.caps), leaves,
            &r.fwd.attn_rms, &r.fwd.mlp_rms, &r.fwd.head_rms, &mut t,
        );
        t.challenge_field_element::<B>()
    };
    let base = squeeze(FX_X0_FRAC, &r.leaves);
    assert_ne!(base, squeeze(FX_X0_FRAC + 1, &r.leaves), "x0_frac must be bound");
    let mut lv = r.leaves.clone();
    lv[0].up += 1;
    assert_ne!(base, squeeze(FX_X0_FRAC, &lv), "frac(Wup) must be bound");
    let mut lv = r.leaves.clone();
    lv[0].down += 1;
    assert_ne!(base, squeeze(FX_X0_FRAC, &lv), "frac(Wdown) must be bound");
    let mut lv = r.leaves.clone();
    lv[0].silu += 1;
    assert_ne!(base, squeeze(FX_X0_FRAC, &lv), "frac(silu_table) must be bound");
    let mut lv = r.leaves.clone();
    lv[0].wq[0] += 1;
    assert_ne!(base, squeeze(FX_X0_FRAC, &lv), "per-head frac(Wq) must be bound");
    // The FRAMING: a frac moved from the Wq list to the Wo list must not
    // serialise the same way as leaving it where it was.
    let mut lv = r.leaves.clone();
    lv[0].wq[0] += 1;
    lv[0].wo[0] = lv[0].wo[0].saturating_sub(1);
    assert_ne!(base, squeeze(FX_X0_FRAC, &lv), "the per-tensor framing must separate");
}

/// GATE — a row scale that is not a POSITIVE bounded dyadic is refused by the
/// inference/standalone path's structural check.
///
/// The zero case is the one that matters: `r = 0` makes `n1 = diag(0)·x`, i.e.
/// it deletes the whole normalization, and every downstream reduction stays
/// consistent with it. See
/// `resident::attn::sound::row_scales_are_positive_dyadics` for exactly what
/// this buys, per path — it is NOT a certificate.
#[test]
fn a_degenerate_row_scale_is_refused() {
    use crate::resident::attn::sound::row_scales_are_positive_dyadics;
    let honest = vec![
        fixed_point_to_field::<B>(false, 41432, 16),
        fixed_point_to_field::<B>(false, 3, 2),
    ];
    assert!(row_scales_are_positive_dyadics(&honest), "a real certified pair");
    let mut zeroed = honest.clone();
    zeroed[1] = B::from(0u64);
    assert!(!row_scales_are_positive_dyadics(&zeroed), "r = 0 deletes the normalization");
    let mut negated = honest.clone();
    negated[0] = -negated[0];
    assert!(!row_scales_are_positive_dyadics(&negated), "an rsqrt is positive");
    assert!(!row_scales_are_positive_dyadics(&[]), "an empty vector is not a row scale");
    // A field element that is no dyadic at all — the "free diagonal scale".
    assert!(
        !row_scales_are_positive_dyadics(&[B::from(3u64) / B::from(7u64)]),
        "a non-dyadic field element is not a row scale"
    );
}

/// GATE (VERIFIER-BOUNDARY finding #2) — **the MODEL HEAD's RMSNorm statement
/// is now derived, at the one site T10 never reached.**
///
/// `TrainStepPublic::head_rms` reached the verifier absorbed by NOTHING and
/// validated by nothing but `n_col` (`resident::head::backward_sound`'s
/// `pubp.rms.n_col != nm`), while its `r_frac` drives the FORWARD row-scale
/// operand through [`head::certified_rf`]. T10 had closed exactly this for
/// `attn_rms`/`mlp_rms` one site over and left this one open, with the
/// recorded reason: "there is no cast reveal for `x_final` to reduce, so the
/// equality needs the head's own exponent chain."
///
/// # THE ATTACK, EXECUTED BEFORE THE FIX (2026-08-04, L=1 2q/2kv)
///
/// Honest `head_rms = {n_col: 2, in_frac: 9, r_frac: 5, eps_magnitude: 1,
/// accuracy_bits: 0}`. Twelve perturbations were handed to the verifier;
/// `validate_train_exponents` returned `Ok(())` for **all twelve**, and three
/// of them VERIFIED the whole step:
///
/// ```text
///   in_frac  9 -> 10   verify=TRUE   validate=Ok
///   in_frac  9 -> 17   verify=TRUE   validate=Ok      (+8 binades)
///   eps_magnitude 1 -> 0   verify=TRUE   validate=Ok
/// ```
///
/// Over-declaring `in_frac` raises `ms_frac = 2·in_frac + n_col`, so the same
/// revealed `sum_sq` decodes to a mean-square `2^(2Δ)` too small and
/// `check_rsqrt_approx` certifies the head's row scale against a quantity
/// that is not `x_final`'s. Note the DIRECTION: under-declaring was already
/// refused (the certificate got stricter) and over-declaring was free — which
/// is why the fix is an equality and not a bound in either direction.
///
/// # THE CHAIN, ESTABLISHED
///
/// The head normalizes `x_final`, and `x_final` IS the last layer's `x3`:
/// `derive_row_scales` computes `head_rms = rms_site(&cur, ..)` and then `let
/// x_final = cur`. So the right-hand side is the value `validate_exponent_rows`
/// already derives and used to drop on the floor at its last iteration —
/// `revealed_realized_frac(&fp.mlp.x3_cast)`. Same reveal, same function, same
/// equality as `attn.rms_in`/`mlp.rms_in`. No new reduction, no new reveal:
/// the `head.rms_in` row is a use of a value that was already being computed.
///
/// # WHAT THIS DOES *NOT* CLOSE — stated, not implied
///
/// `r_frac` and `accuracy_bits` are NOT derived, exactly as at the attn/mlp
/// sites and for the same reason (`RmsNormParams::check_geometry_bound_to`'s
/// doc): there is nothing in `TrainStepPublic` to state an equality against.
/// They are now ABSORBED — `absorb_train_public_metadata` takes `head_rms`
/// where it used to take only the two lists — and the asserts below record
/// that the exponent row lets them through, and which downstream clause
/// catches each. Moving them into the statement and calling them bound is
/// what produced `LayerLeafFracs`; that is not done here.
///
/// # MUTATION (executed 2026-08-04)
///
/// Delete the `head.rms_in` row from `validate_exponent_rows` -> the five
/// `validate` arms below go RED. Recorded in `VERIFIER_BOUNDARY.md`.
#[test]
fn a_forged_head_rmsnorm_statement_is_refused_by_its_own_derivation() {
    use crate::stark::norm::RmsParamFault;
    let (fx, silu_spec) = tamper_fixture();
    let r = run(&fx);
    let h = r.fwd.head_rms;
    let nl = fx.dims.n_layers;

    let validate = |rms: RmsNormParams| {
        let mut pubp = public(&r, &fx, &silu_spec, None);
        pubp.head_rms = rms;
        let e = validate_train_exponents_parts(
            pubp.x0_frac, &pubp.layers.iter().map(|v| v.declared.clone()).collect::<Vec<_>>(),
            &pubp.layers.iter().map(|v| AttnConstantsRef { c_scale: v.constants.c_scale, rope_c: v.constants.rope_c, rope_s: v.constants.rope_s, tables: v.constants.tables }).collect::<Vec<_>>(),
            pubp.attn_rms, pubp.mlp_rms, &pubp.head_rms, None,
            &r.proof.layers, r.proof.forward.as_deref(), pubp.leaves, pubp.rope_cfg,
            adims_of(&fx),
        );
        (e, verifies(&r, &pubp, Checks::ALL))
    };

    // The control.
    let (e, v) = validate(h);
    e.expect("an honest head RMSNorm statement must VALIDATE");
    assert!(v, "…and the honest step must verify");

    // The five the head row now owns, each naming the field it refused.
    let cases: Vec<(&str, RmsNormParams, fn(&RmsParamFault) -> bool)> = vec![
        ("in_frac+1", RmsNormParams { in_frac: h.in_frac + 1, ..h },
         |f| matches!(f, RmsParamFault::InFrac { .. })),
        // THE HEADLINE: eight binades of over-declaration, which VERIFIED.
        ("in_frac+8", RmsNormParams { in_frac: h.in_frac + 8, ..h },
         |f| matches!(f, RmsParamFault::InFrac { .. })),
        ("in_frac-1", RmsNormParams { in_frac: h.in_frac - 1, ..h },
         |f| matches!(f, RmsParamFault::InFrac { .. })),
        // …and the public epsilon, which also VERIFIED at 0.
        ("eps=0", RmsNormParams { eps_magnitude: 0, ..h },
         |f| matches!(f, RmsParamFault::Eps { .. })),
        ("n_col+1", RmsNormParams { n_col: h.n_col + 1, ..h },
         |f| matches!(f, RmsParamFault::NCol { .. })),
    ];
    for (tag, rms, want) in cases {
        let (e, v) = validate(rms);
        match e {
            Err(TrainExponentFault::RmsParam { layer, which, fault }) => {
                assert_eq!(which, "head", "{tag}: the fault must name the HEAD site");
                assert_eq!(layer, nl, "{tag}: the head sits past the last layer");
                assert!(want(&fault), "{tag}: the fault must name the field, got {fault:?}");
            }
            other => panic!("{tag}: expected a head RmsParam fault, got {other:?}"),
        }
        assert!(!v, "{tag}: and the whole step must not verify");
    }

    // HONEST SCOPE. The two fields the row does NOT derive still pass it —
    // recorded so a later reader does not mistake absorption for derivation.
    // Each is refused elsewhere, and the arms name where:
    //  * `r_frac` — `certified_rf` scales `r_magnitude` by `2^-r_frac`, so the
    //    verifier's forward `rowscale_reduce` no longer discharges `nf`.
    //  * `accuracy_bits` — `check_rsqrt_approx`'s own band, inside the head's
    //    d-RMSNorm certificate.
    for (tag, rms) in [
        ("r_frac+1", RmsNormParams { r_frac: h.r_frac + 1, ..h }),
        ("r_frac-1", RmsNormParams { r_frac: h.r_frac - 1, ..h }),
        ("accuracy_bits+8", RmsNormParams { accuracy_bits: h.accuracy_bits + 8, ..h }),
    ] {
        let (e, v) = validate(rms);
        assert!(e.is_ok(), "{tag}: the head row does NOT derive this field (by design)");
        assert!(!v, "{tag}: …but the step must still be refused, downstream");
    }
}

/// GATE — the head's RMSNorm statement is part of the step's FINGERPRINT.
///
/// The absorb is the weaker half of finding #2's fix (the equality row is the
/// strong half), and it is the ONLY thing binding `r_frac` and
/// `accuracy_bits`, which the row deliberately does not derive. Squeezing a
/// challenge straight after the absorb is the observable.
#[test]
fn the_head_rmsnorm_statement_is_absorbed_into_the_transcript() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let squeeze = |hr: RmsNormParams| {
        let mut t = Transcript::new(LABEL);
        absorb_train_public_metadata(
            r.step, &opening(&r).commitment(r.step), FX_X0_FRAC, fx.lr,
            &TrainLayerView::declared_of(&r.fwd.caps),
            &r.leaves, &r.fwd.attn_rms, &r.fwd.mlp_rms, &hr, &mut t,
        );
        t.challenge_field_element::<B>()
    };
    let h = r.fwd.head_rms;
    let base = squeeze(h);
    for (tag, hr) in [
        ("n_col", RmsNormParams { n_col: h.n_col + 1, ..h }),
        ("in_frac", RmsNormParams { in_frac: h.in_frac + 1, ..h }),
        ("r_frac", RmsNormParams { r_frac: h.r_frac + 1, ..h }),
        ("eps_magnitude", RmsNormParams { eps_magnitude: h.eps_magnitude + 1, ..h }),
        ("accuracy_bits", RmsNormParams { accuracy_bits: h.accuracy_bits + 1, ..h }),
    ] {
        assert_ne!(base, squeeze(hr), "head_rms.{tag} must be bound");
    }
}

// =======================================================================
// The head's O(s·dm·Voc) host loops: PARALLEL AND REORDERED, BIT-IDENTICAL
// =======================================================================
//
// 2026-08-06. The four loops below (`head_matmul`, `unembed_field`, and the
// two contractions inside `head_backward_at`) were serial nests whose
// innermost stride was `voc`. At the reference config that is
// `3 × 8.59e9` DRAM-latency-bound multiplies on one core, and it is why an
// `L=1` real-dims rung emitted no bucket line for many minutes.
//
// The rewrite hoists the contracted axis above the contiguous one and
// rayon-splits the OUTPUT index. Nothing about the arithmetic changes:
// Goldilocks is a prime field (`+` exactly associative and commutative) and
// the accumulation order over the contracted axis is still ascending. These
// values are verifier-visible — `logits` is the softmax/CE statement,
// `grad_w_unemb` is the published weight gradient — so "close enough" is not
// a category that exists here. Each test re-implements the ORIGINAL serial
// nest verbatim and demands byte equality.

/// The original serial nest for `nf · unemb`, kept as the oracle.
fn head_matmul_serial(nf: &[B], unemb: &[B], s: usize, dm: usize, voc: usize) -> Vec<B> {
    let mut logits = vec![B::from(0u64); s * voc];
    for i in 0..s {
        for j in 0..voc {
            logits[i * voc + j] = (0..dm).map(|k| nf[i * dm + k] * unemb[k * voc + j]).sum();
        }
    }
    logits
}

fn pseudo_field(n: usize, seed: u64) -> Vec<B> {
    (0..n)
        .map(|i| {
            let h = (i as u64)
                .wrapping_add(seed)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ seed.rotate_left(17);
            B::from(h % 1_000_003)
        })
        .collect()
}

#[test]
fn the_head_matmul_is_bit_identical_to_the_serial_nest() {
    // NON-SQUARE and with `voc` un-aligned to any tile, so a blocking bug
    // cannot hide in the remainder.
    for &(s, dm, voc) in &[(1usize, 1usize, 1usize), (3, 5, 7), (4, 8, 16), (2, 64, 130)] {
        let nf = pseudo_field(s * dm, 11);
        let unemb = pseudo_field(dm * voc, 29);
        assert_eq!(
            head_matmul(&nf, &unemb, s, dm, voc),
            head_matmul_serial(&nf, &unemb, s, dm, voc),
            "head_matmul must be bit-identical at s={s} dm={dm} voc={voc}"
        );
    }
}

#[test]
fn unembed_field_is_bit_identical_to_the_serial_transpose() {
    // `dm` deliberately spans the 64-wide tile boundary in both directions.
    for &(nm, nv) in &[(0usize, 0usize), (2, 3), (6, 4), (7, 7)] {
        let dims = InferenceDims {
            n_layers: 1,
            n_s_vars: 1,
            n_model_vars: nm,
            n_ff_vars: 2,
            n_dim_vars: 2,
            n_q_heads: 1,
            n_kv_heads: 1,
            n_vocab_vars: nv,
        };
        let (dm, voc) = (dims.dm(), dims.vocab());
        let emb = mk_emb_fp8(voc, dm, 5);
        let mut want = vec![B::from(0u64); dm * voc];
        for v in 0..voc {
            for c in 0..dm {
                want[c * voc + v] = emb[v * dm + c].to_field::<B>();
            }
        }
        assert_eq!(unembed_field(&emb, dims), want, "transpose must be exact at dm={dm} voc={voc}");
    }
}

/// The two contractions of [`head_backward_at`], against the verbatim
/// serial nests they replaced — driven through the REAL `head_backward` so
/// the oracle consumes the real `grad_logits_prod`, not a stand-in.
#[test]
fn the_head_backward_loops_are_bit_identical_to_the_serial_nest() {
    let fx = fixture_dims(InferenceDims {
        n_layers: 1,
        n_s_vars: 2,
        n_model_vars: 3,
        n_ff_vars: 3,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 3,
    });
    let r = run(&fx);
    let dims = fx.dims;
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    let unemb = unembed_field(&fx.emb_fp8, dims);
    let hb = head_backward(&r.fwd, &unemb, &fx.ids, dims, fixture_setup(&fx).softmax_frac);

    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_nf[i * dm + k] =
                (0..voc).map(|j| hb.grad_logits_prod[i * voc + j] * unemb[k * voc + j]).sum();
        }
    }
    assert_eq!(hb.grad_nf, grad_nf, "grad_nf must be bit-identical to the serial nest");

    let mut grad_w_unemb = vec![B::from(0u64); dm * voc];
    for k in 0..dm {
        for j in 0..voc {
            grad_w_unemb[k * voc + j] =
                (0..s).map(|i| r.fwd.nf[i * dm + k] * hb.grad_logits_prod[i * voc + j]).sum();
        }
    }
    assert_eq!(
        hb.grad_w_unemb, grad_w_unemb,
        "grad_w_unemb — the PUBLISHED weight gradient — must be bit-identical"
    );

    // And the forward's logits, through the same fixture.
    assert_eq!(
        r.fwd.logits,
        head_matmul_serial(&r.fwd.nf, &unemb, s, dm, voc),
        "the head matmul must be bit-identical inside the real forward"
    );
}
// ---------------------------------------------------------------------
// THE CROSS-STEP CHAIN (`TRAINING_CROSS_STEP.md`)
//
// Within a step the update is bound: the masters are committed, `W'` is
// evaluated at Fiat-Shamir points and the SGD split ties the two. ACROSS
// steps nothing was asked, so a prover could present N individually valid
// step proofs that are not a run. These four gates are the link and the
// three attacks it does and does not stop.
// ---------------------------------------------------------------------

/// The chained run every gate below shares: an honest step that commits its
/// OUTPUT masters, plus the successor statement a driver would build from
/// them.
fn chained_run(fx: &Fx) -> (Run, TrainStepCommitments) {
    let r = run_cfg_lazy(fx, Forge::default(), None, Joins::ALL, None, false, false, None,
                         Chain::Honest);
    let next = r.commitments.next.clone().expect("the chained run commits its outputs");
    let (emb, layers) = master_commitments_unflatten(fx.dims, &next)
        .expect("the output list has one commitment per master");
    // STEP t+1's STATEMENT, built the way a driver builds it: the masters are
    // step t's `next`, REUSED — not recommitted. Its own activation anchors
    // are its own business and are irrelevant to the link.
    let step2 = TrainStepCommitments {
        emb,
        x_final: r.commitments.x_final.clone(),
        x0: r.commitments.x0.clone(),
        layers,
        next: None,
    };
    (r, step2)
}

/// GATE — the mapping between the two canonical master orders.
///
/// `wprime_ats` walks a layer INTERLEAVED (`Wq₀,Wo₀,Wq₁,Wo₁,…`); the
/// commitments, ties and openings walk it GROUPED (`Wq…,Wo…,Wk…,Wv…`).
/// [`output_claims`] is the only place the two meet, and a transposition
/// there would open the right commitment at another master's point — which
/// no arity check sees. Pinned against the claims the SGD units themselves
/// raised, which are the last entry of each master's claim list.
#[test]
fn the_output_claim_list_indexes_the_wprime_values_the_units_prove() {
    let fx = fixture(2, 2, 2);
    let r = run(&fx);
    // Replay the transcript prefix to recover the squeezed points, exactly as
    // the verifier does.
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);
    let mut t = Transcript::new(LABEL);
    let leaves: Vec<LayerLeafFracs> = fx.layers.iter().map(layer_fp8_leaf_fracs).collect();
    absorb_train_public_metadata(
        pubp.step, &pubp.tokens, pubp.x0_frac, pubp.lr,
        &pubp.layers.iter().map(|v| v.declared.clone()).collect::<Vec<_>>(), &leaves, pubp.attn_rms,
        pubp.mlp_rms, &pubp.head_rms, &mut t,
    );
    seed_transcript(&r.pcs, &r.commitments, &mut t);
    let pts = squeeze_wprime_points(fx.dims, &mut t);
    let outs = output_claims(fx.dims, &pts, &r.proof.wprime_ats, r.proof.eprime_at);

    let per = 2 * fx.dims.n_q_heads + 2 * fx.dims.n_kv_heads + 3;
    assert_eq!(outs.len(), 1 + fx.dims.n_layers * per, "one output claim per master");
    assert_eq!(outs[0].0, pts.emb, "the tied master's output point is `pts.emb`");
    assert_eq!(outs[0].1, r.proof.eprime_at, "…and its value is the published E'");
    for (l, lists) in r.claims.layer_masters.iter().enumerate() {
        for (i, list) in lists.iter().enumerate() {
            let sgd = list.last().expect("every master carries its SGD split claim");
            assert_eq!(
                outs[1 + l * per + i].0, sgd.point,
                "layer {l} master {i}: the output claim must sit at the point the SGD \
                 split was proven at — a transposed index here opens the successor's \
                 commitment at ANOTHER master's point and every arity check still passes"
            );
        }
    }
}

/// GATE — [`master_from_wide`] builds the master a CHAINED step needs, and
/// its shadow is the one the tie will prove.
///
/// The invariant is `cast_values(master, master_frac) == shadow`, which
/// `master_from_shadow` ASSERTS and this direction CONSTRUCTS. Asserted here
/// anyway, against `cast_values` directly, so a future change to
/// [`master_shadow`] that stopped agreeing with the cast the tie replays
/// would fail here rather than inside a sum-check three arguments down.
#[test]
fn a_master_built_from_a_wide_vector_has_the_shadow_the_tie_proves() {
    let pcs = LigeroPcs { queries: 40 };
    let frac = 20u32;
    // A wide vector that is NOT on the fp8 grid: exact dyadics at `frac`,
    // between grid points, so the rounding is real.
    let wide: Vec<B> = (0..16u64)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, 3 * i + 1, frac))
        .collect();
    let shadow = master_shadow(&wide, frac).expect("a small dyadic decomposes");
    assert_eq!(
        shadow,
        crate::cast::cast_values::<B, Fp8>(&wide, frac),
        "the shadow must be the cast the master<->fp8 tie replays"
    );
    let m = master_from_wide(&pcs, wide.clone(), &shadow, 4);
    assert_eq!(m.wide(), &wide[..], "the committed message is the wide master");
    assert_eq!(m.fp8, &shadow[..], "…and the shadow rides with it");
    // The SAME buffer committed twice gives the same root, which is what lets
    // a chained driver commit `W'` as step `t`'s output and again as step
    // `t+1`'s input without the chain breaking.
    let again = master_from_wide(&pcs, wide, &shadow, 4);
    assert_eq!(m.c.root, again.c.root, "the Ligero commit is deterministic");
}

/// GATE — **the composition wall, as a unit.** [`master_shadow`] refuses a
/// value that no `master_frac` represents, at the VERIFIER's budget.
///
/// This is the whole of why a multi-step run stops (see
/// `CHAINED_RUN_ARTEFACT.md`): `W' = W - lr*grad` is exact field arithmetic,
/// so the post-update master carries the GRADIENT's mantissa, and a mantissa
/// at or past `scale::MANTISSA_BITS` has no fp8 shadow at any declared frac.
/// Executed here so the wall is a property of the library rather than an
/// observation about one driver.
#[test]
fn a_post_update_master_wider_than_the_verifiers_budget_has_no_shadow() {
    let frac = 20u32;
    let ok: Vec<B> =
        vec![crate::wide::fixed_point_to_field::<B>(false, (1u64 << 61) - 1, frac); 4];
    assert!(master_shadow(&ok, frac).is_ok(), "control: 61 bits is inside the budget");
    // Over budget: `cast::magnitude_in_budget` refuses `mag >= 2^62`, so the
    // tie would refuse this reveal even though the PROVER's own
    // `decompose_for_cast_at` (which allows 64) would happily emit it.
    let mut over = ok;
    over[2] = crate::wide::fixed_point_to_field::<B>(false, 1u64 << 62, frac);
    assert_eq!(
        master_shadow(&over, frac),
        Err(2),
        "a mantissa at the budget must be refused, and the offending index named"
    );
    assert!(
        !crate::cast::magnitude_in_budget::<B>(1u64 << 62),
        "…and that is the verifier's own bound, not a stricter one invented here"
    );
}

/// GATE — **THE LINK.** Two consecutive honest steps chain, and the step that
/// chains is one the argument accepted.
#[test]
fn an_honest_step_chains_to_the_successor_that_starts_from_its_output() {
    let fx = fixture(1, 2, 1);
    let (r, step2) = chained_run(&fx);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);

    let mut t = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound_with_policy(
            &r.pcs, &r.commitments, &pubp, &opening(&r), &mut t, &r.proof,
            VerifyPolicy::CHAINED,
        )
        .is_some(),
        "an honest chained step must verify under the CHAINED policy"
    );
    assert!(chains(&r.commitments, &step2), "the successor must chain");

    // VACUITY: the link would be trivially true if the step did not move the
    // weights.
    let inputs = master_commitments_flat(&r.commitments);
    let outputs = r.commitments.next.as_ref().unwrap();
    assert_eq!(inputs.len(), outputs.len());
    assert!(
        inputs.iter().zip(outputs).all(|(a, b)| a.root != b.root),
        "every master must MOVE across the step, or the chain gates are vacuous"
    );
}

/// GATE — **THE ATTACK.** A step whose committed successor weights are not
/// the weights it published as `W'`.
///
/// This is the executed form of "step N+1 started from weights that are not
/// step N's output": the prover commits, as its output, the masters it
/// started from. Every root is honest, every opening is honest, and
/// [`chains`] — the root comparison on its own — ACCEPTS it. The argument is
/// what refuses it, which is the whole reason the openings exist.
#[test]
fn a_next_commitment_that_is_not_the_post_update_weights_rejects() {
    let fx = fixture(1, 2, 1);
    let r = run_cfg_lazy(&fx, Forge::default(), None, Joins::ALL, None, false, false, None,
                         Chain::ForgedInputs);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);

    // The root comparison alone is happy: the "successor" is the step itself.
    assert!(
        chains(&r.commitments, &r.commitments),
        "the predicate ALONE accepts this — a `continues` that compared only roots \
         would have shipped it"
    );
    assert!(!verifies(&r, &pubp, Checks::ALL), "the argument must refuse it");
    // MUTATION ARM: the rejection is the chain check and nothing incidental.
    assert!(
        verifies(&r, &pubp, Checks { chain: false, ..Checks::ALL }),
        "with the chain opening check off the same proof must go GREEN, or this gate \
         is not evidence about that check"
    );
}

/// GATE — replay and reordering, at the predicate.
///
/// Both are statements about which two statements are adjacent, so both are
/// caller-side; neither needs a second proof.
#[test]
fn a_replayed_or_reordered_step_does_not_chain() {
    let fx = fixture(1, 2, 1);
    let (r, step2) = chained_run(&fx);

    // REPLAY: presenting step t again as its own successor.
    assert!(
        !chains(&r.commitments, &r.commitments),
        "a step must not chain to ITSELF — that is the replayed step"
    );
    // REORDER: step t+1 presented before step t. `step2`'s outputs (whatever
    // they are) are not step t's inputs.
    let mut b = step2;
    b.next = r.commitments.next.clone();
    assert!(
        !chains(&b, &r.commitments),
        "step t+1 must not chain to step t — that is the reordered pair"
    );
    // …and the honest direction still holds with the same object.
    assert!(chains(&r.commitments, &b), "the honest direction must survive");
    // An absent link is a refusal, never a panic.
    let mut no_link = b;
    no_link.next = None;
    assert!(!chains(&no_link, &r.commitments), "an absent `next` refuses");
}

/// GATE — **THE SCOPE BOUNDARY, EXECUTED.** The chain does NOT make the
/// successor unique: two different, equally valid successors of the SAME
/// committed weights both verify and both chain.
///
/// Here the two steps differ only in `lr`, which is public and only held to
/// wellformedness; in a real run they would differ in the batch. Nothing in
/// this design picks between them. What would is §11-B(iv) update uniqueness
/// — `C_{t+1}` a FUNCTION of `(C_t, H_D, H_G, t)` — and that needs data-shard
/// binding, which is designed (`DATA_SHARD_BINDING.md`) and unwired. Until
/// then a prover may fork, explore, and publish the branch it likes.
#[test]
fn two_different_successors_of_the_same_weights_both_verify_and_both_chain() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let fx_a = fixture(1, 2, 1);
    let fx_b = Fx { lr: B::from(3u64), ..fx_a.clone() };
    let (ra, step_a) = chained_run(&fx_a);
    let (rb, step_b) = chained_run(&fx_b);

    // SAME input weights — the fork's premise.
    let (ia, ib) = (master_commitments_flat(&ra.commitments), master_commitments_flat(&rb.commitments));
    assert!(
        ia.iter().zip(&ib).all(|(a, b)| a.root == b.root),
        "both branches must start from the same committed weights"
    );
    // DIFFERENT outputs.
    let (oa, ob) = (ra.commitments.next.as_ref().unwrap(), rb.commitments.next.as_ref().unwrap());
    assert!(oa.iter().zip(ob).any(|(a, b)| a.root != b.root), "the branches must diverge");

    for (r, fx, step, tag) in
        [(&ra, &fx_a, &step_a, "branch A"), (&rb, &fx_b, &step_b, "branch B")]
    {
        let idx = run_silu_idx(r);
        let st = fx.silu_tbl.clone();
        let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(r, fx, &silu_spec, None);
        let mut t = Transcript::new(LABEL);
        assert!(
            verify_train_step_sound_with_policy(
                &r.pcs, &r.commitments, &pubp, &opening(r), &mut t, &r.proof,
                VerifyPolicy::CHAINED,
            )
            .is_some(),
            "{tag} must verify — the chain does not refuse a fork"
        );
        assert!(chains(&r.commitments, step), "{tag} must chain");
    }
}

/// GATE — the policy, both ways: `CHAINED` refuses an unchained step and
/// `PROTOCOL` still accepts one.
#[test]
fn the_chain_policy_refuses_an_unlinked_step_and_the_protocol_still_accepts_it() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    assert!(r.commitments.next.is_none(), "`run` is the unchained harness");
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);
    let mut t = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound_with_policy(
            &r.pcs, &r.commitments, &pubp, &opening(&r), &mut t, &r.proof,
            VerifyPolicy::CHAINED,
        )
        .is_none(),
        "CHAINED must refuse a step that commits no successor"
    );
    let mut t = Transcript::new(LABEL);
    assert!(
        verify_train_step_sound(&r.pcs, &r.commitments, &pubp, &opening(&r), &mut t, &r.proof)
            .is_some(),
        "PROTOCOL still accepts it — that gap is TRAINING_CROSS_STEP.md §6"
    );
    assert!(!chains(&r.commitments, &r.commitments), "and it chains to nothing");
}
// ---------------------------------------------------------------------
// THE RUN COORDINATES: the step index, the batch commitment, and the
// run-level verifier that needs both (`TRAINING_STATEMENT.md`).
// ---------------------------------------------------------------------

/// GATE — the step index and the batch commitment are in the statement's
/// FINGERPRINT.
///
/// Everything below rests on this. `step` and `tokens` are verifier-held
/// parameters, not proof fields, so no prover can move them — what the absorb
/// buys is that a prover and a verifier who disagree about which step this is
/// or which batch it was, diverge before the first challenge rather than at
/// whichever arithmetic check happens to notice. Four squeezed challenges,
/// all distinct, is the executed evidence that the absorb happened; a comment
/// saying "it is absorbed" is what this repository has twice found to be
/// false.
#[test]
fn the_step_index_and_the_batch_are_in_the_statement_fingerprint() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let squeeze = |step: u64, tokens: &TokenCommitment| -> B {
        let mut t = Transcript::new(b"run-coords-absorb");
        absorb_train_public_metadata(
            step, tokens, FX_X0_FRAC, fx.lr,
            &TrainLayerView::declared_of(&r.fwd.caps), &r.leaves, &r.fwd.attn_rms,
            &r.fwd.mlp_rms, &r.fwd.head_rms, &mut t,
        );
        t.challenge_field_element::<B>()
    };
    let honest = opening(&r);
    let base = squeeze(FX_STEP, &honest.commitment(FX_STEP));

    assert_ne!(base, squeeze(FX_STEP + 1, &honest.commitment(FX_STEP)), "the step index");
    let other_ids: Vec<usize> = fx.ids.iter().rev().copied().collect();
    assert_ne!(other_ids, fx.ids, "the fixture's batch must not be a palindrome");
    assert_ne!(
        base,
        squeeze(FX_STEP, &TokenOpening::new(&other_ids, FX_SALT).commitment(FX_STEP)),
        "the batch"
    );
    assert_ne!(
        base,
        squeeze(FX_STEP, &TokenOpening::new(&fx.ids, [0u8; 32]).commitment(FX_STEP)),
        "the blinding salt"
    );
}

/// GATE — **a proof of one step is not a proof of another.**
///
/// The honest arm is the control; the mutated arm is refused, and it is
/// refused with EVERY switchable composition check off, which says the
/// refusal is the transcript itself rather than any policy row that could
/// later be relaxed. That is the intended mechanism — the index is absorbed
/// precisely so that a re-labelled proof is a different protocol — and
/// stating it as a measured fact is what stops a reader assuming a
/// comparison exists somewhere that does not.
#[test]
fn a_proof_for_one_step_does_not_verify_as_another_step() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let honest = public(&r, &fx, &silu_spec, None);
    assert!(verifies(&r, &honest, Checks::ALL), "control: the step verifies as step 0");

    for step in [1u64, 2, u64::MAX] {
        let tokens = TokenOpening::new(&fx.ids, FX_SALT);
        let mut pubp = public(&r, &fx, &silu_spec, None);
        pubp.step = step;
        // The re-labelled statement is INTERNALLY consistent: its batch
        // commitment is the one that batch has at the new index, so the only
        // difference from the honest statement is the index itself.
        pubp.tokens = tokens.commitment(step);
        assert!(
            !verifies_tokens(&r, &pubp, &tokens, Checks::ALL),
            "step 0's proof must not verify as step {step}"
        );
        assert!(
            !verifies_tokens(&r, &pubp, &tokens, Checks::NONE),
            "…and no composition switch rescues it: the index is in the transcript"
        );
    }
}

/// GATE — **THE BATCH COMMITMENT IS THE BATCH.**
///
/// The executed attack: the prover trains honestly on batch B, hands the
/// auditor B, and PUBLISHES the commitment to batch A. Every gradient is
/// honest, the transcript is consistent (the prover absorbs the same forged
/// commitment the verifier does — that is what [`Forge::tokens`] is for), and
/// the one-hot the CE gradient is held to is B's. The only thing wrong is
/// that the 40 bytes the run publishes describe a batch this step did not
/// consume.
///
/// Asserted in the order `CONTINUES_BINDING.md` prescribes:
///
///  1. the MUTATION ARM first — with the batch check off, the whole step goes
///     GREEN, so the rejection below is that check and not an incidental
///     transcript divergence;
///  2. then the refusal.
///
/// **What this does NOT catch**, stated because a binding that overclaims is
/// worse than an absent one: it does not say the batch is the one the
/// SCHEDULE assigned — that is the dataset binding, at the run level, and the
/// gate below is the one that executes it. And it does not remove the
/// prover's freedom to choose the SALT: the digest carries 256 prover-chosen
/// bits, exactly as every commitment in this protocol does.
#[test]
fn a_batch_commitment_that_is_not_the_batch_the_step_consumed_rejects() {
    let fx = fixture(1, 2, 1);
    // Batch A: a real batch, and not this step's.
    let other_ids: Vec<usize> = fx.ids.iter().rev().copied().collect();
    assert_ne!(other_ids, fx.ids, "the two batches must differ");
    let forged = TokenOpening::new(&other_ids, FX_SALT).commitment(FX_STEP);

    let r = run_forged(&fx, Forge { tokens: Some(forged), ..Forge::default() }, None);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let mut pubp = public(&r, &fx, &silu_spec, None);
    pubp.tokens = forged;

    // The auditor holds the batch the step really consumed.
    let honest_batch = TokenOpening::new(&fx.ids, FX_SALT);
    assert!(
        verifies_tokens(&r, &pubp, &honest_batch, Checks { tokens: false, ..Checks::ALL }),
        "MUTATION ARM: with the batch check off this proof must go GREEN — every gradient \
         in it is honest and the transcript is self-consistent"
    );
    assert!(
        !verifies_tokens(&r, &pubp, &honest_batch, Checks::ALL),
        "the published batch commitment must be the batch the step consumed"
    );
}

/// The one-step run's published dataset, built so that the schedule assigns
/// THIS step's batch to THIS worker at step 0.
///
/// Returns the tree and the honest opening. A real run's corpus is committed
/// first and the batches follow from it; a fixture has to work backwards, and
/// saying so is cheaper than pretending otherwise.
fn one_step_dataset(fx: &Fx) -> (crate::shard_bind::DatasetTree, crate::shard_bind::ShardOpening)
{
    use crate::shard_bind::{schedule_position, DatasetTree, ShardOpening};
    const N_SEQ: u64 = 12; // not a power of two: exercises the padded tree
    let kappa = RUN_KAPPA;
    let seq_len = fx.ids.len() as u32;
    let j0 = schedule_position(&kappa, N_SEQ, 1, 1, FX_STEP, 0, 0);
    let seqs: Vec<Vec<u32>> = (0..N_SEQ)
        .map(|j| {
            if j == j0 {
                fx.ids.iter().map(|&t| t as u32).collect()
            } else {
                (0..seq_len).map(|c| 1_000 + (j as u32) * 16 + c).collect()
            }
        })
        .collect();
    let tree = DatasetTree::commit(&seqs, seq_len).expect("the fixture corpus commits");
    let path = tree.path(j0);
    (tree, ShardOpening { paths: vec![path] })
}

const RUN_KAPPA: [u8; 32] = [0x27u8; 32];

/// GATE — **THE RUN-LEVEL VERIFIER, END TO END**, on a real proven step:
/// published anchors at both ends, a published dataset, and the step's batch
/// opened into it at the position the schedule derives from the step index.
///
/// One step is a short run, and that is a real limitation of this gate rather
/// than a modelling choice: a two-step run with two GENUINE proofs needs step
/// `t+1`'s masters to be exactly step `t`'s `W'` with a matching fp8 shadow,
/// which the fixture's `master_from_shadow` cannot build. The multi-step
/// STRUCTURE is exercised exhaustively and separately over synthetic links in
/// `crate::train_run::tests`; what this gate adds is that the structural
/// checks, the per-step argument and the dataset binding compose over an
/// object the prover really produced. `TRAINING_STATEMENT.md` records the
/// gap and what closing it needs.
#[test]
fn a_one_step_run_verifies_against_its_anchors_and_its_dataset() {
    use crate::train_run::{
        check_run_structure, step_link, verify_run, DatasetBinding, RunAnchor, RunFault,
        RunStep,
    };
    let fx = fixture(1, 2, 1);
    let (r, _step2) = chained_run(&fx);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, &fx, &silu_spec, None);
    let tokens = opening(&r);
    let (tree, shard) = one_step_dataset(&fx);

    let c0: Vec<[u8; 32]> =
        master_commitments_flat(&r.commitments).iter().map(|c| c.root).collect();
    let cn: Vec<[u8; 32]> =
        r.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();
    assert!(c0.iter().zip(&cn).all(|(a, b)| a != b), "vacuity: every master must move");

    let binding = DatasetBinding {
        dataset: tree.commitment,
        kappa: RUN_KAPPA,
        workers: 1,
        seqs_per_worker: 1,
        worker: 0,
    };
    let anchor = RunAnchor {
        c0: c0.clone(),
        cn: cn.clone(),
        first_step: FX_STEP,
        dataset: Some(binding),
    };
    fn mk_step<'a>(
        commitments: &'a TrainStepCommitments,
        public: &'a TrainStepPublic<'a>,
        tokens: &'a TokenOpening<'a>,
        proof: &'a TrainStepProof,
        shard: Option<&'a crate::shard_bind::ShardOpening>,
    ) -> RunStep<'a> {
        RunStep { commitments, public, tokens, proof, shard }
    }
    let step = |shard| mk_step(&r.commitments, &pubp, &tokens, &r.proof, shard);

    // THE POSITIVE CONTROL.
    assert_eq!(
        verify_run(&r.pcs, LABEL, &[step(Some(&shard))], &anchor),
        Ok(()),
        "an honest one-step run against its own anchors and dataset must verify"
    );

    // WRONG C0 / WRONG C_N — the two halves of "the run trained the model it
    // says it trained".
    let wrong = vec![[9u8; 32]; c0.len()];
    assert_eq!(
        verify_run(
            &r.pcs,
            LABEL,
            &[step(Some(&shard))],
            &RunAnchor { c0: wrong.clone(), ..anchor.clone() },
        ),
        Err(RunFault::InitialAnchor),
        "a run that does not start at the published C0"
    );
    assert_eq!(
        verify_run(
            &r.pcs,
            LABEL,
            &[step(Some(&shard))],
            &RunAnchor { cn: wrong, ..anchor.clone() },
        ),
        Err(RunFault::FinalAnchor),
        "a run that does not end at the published C_N"
    );

    // REUSE, on the real object: the same proof presented as two steps.
    assert_eq!(
        verify_run(&r.pcs, LABEL, &[step(Some(&shard)), step(Some(&shard))], &anchor),
        Err(RunFault::StepIndex { at: 1, declared: FX_STEP, expected: FX_STEP + 1 }),
        "one proof presented twice is not two steps"
    );

    // THE DATASET BINDING is load-bearing, in both directions.
    assert!(
        matches!(
            verify_run(&r.pcs, LABEL, &[step(None)], &anchor),
            Err(RunFault::MissingShard { at: 0 })
        ),
        "a run with a published dataset must open every batch into it"
    );
    let elsewhere = crate::shard_bind::ShardOpening { paths: vec![tree.path(0)] };
    let j0 = crate::shard_bind::schedule_position(&RUN_KAPPA, tree.commitment.n_seq, 1, 1, FX_STEP, 0, 0);
    assert_ne!(j0, 0, "fixture: the scheduled slot must not be slot 0");
    assert!(
        matches!(
            verify_run(&r.pcs, LABEL, &[step(Some(&elsewhere))], &anchor),
            Err(RunFault::Shard { at: 0, .. })
        ),
        "a batch opened at a slot the schedule did not assign must be refused"
    );
    // …and with the dataset dropped from the anchor, the SAME run verifies —
    // so the refusals above are the dataset binding and not the chain.
    assert_eq!(
        verify_run(
            &r.pcs,
            LABEL,
            &[step(None)],
            &RunAnchor { dataset: None, ..anchor.clone() },
        ),
        Ok(()),
        "MUTATION ARM: without a published dataset the same run verifies"
    );

    // …and the structural half agrees with the whole, on the same object.
    assert_eq!(
        check_run_structure(&[step_link(&r.commitments, pubp.step)], &anchor),
        Ok(())
    );
}
/// MEASUREMENT — the per-step cost of the cross-step binding.
///
/// Not an assertion, a number: run
/// `cargo test --release --lib measure_the_cross_step_binding -- --ignored --nocapture`.
///
/// MIN of [`MEASURE_REPS`] repetitions, not a mean and not a single shot:
/// the first draft of this measurement reported `P×` from 1.13 to 1.88 over
/// four single-shot shapes, which is noise, and this repository has twice
/// shipped a conclusion a longer run reversed.
///
/// Byte columns are DETERMINISTIC and are the load-bearing ones. `opens_B` is
/// every Ligero opening the step already pays (the master ties' lists, the
/// tied master's list, `x_final`, `x0`); `chain_B` is the added one per
/// master. `tie_B` is the master↔fp8 reveal, which is the term that actually
/// sizes a training proof.
#[test]
#[ignore = "cost measurement, not a gate; --ignored --nocapture, release"]
fn measure_the_cross_step_binding_cost() {
    const MEASURE_REPS: usize = 7;
    fn open_bytes(pr: &TrainStepProof) -> (usize, usize) {
        let existing: usize = pr
            .ties
            .iter()
            .flatten()
            .flat_map(|m| &m.opens)
            .chain(&pr.emb_opens)
            .chain(std::iter::once(&pr.x_final_open))
            .chain(pr.x0_open.iter())
            .map(|o| o.proof_bytes())
            .sum();
        (existing, pr.next_opens.iter().map(|o| o.proof_bytes()).sum())
    }
    let shapes = [
        ("L=1 tiny", InferenceDims {
            n_layers: 1, n_s_vars: 1, n_model_vars: 2, n_ff_vars: 2, n_dim_vars: 2,
            n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 2,
        }),
        ("L=2 mid", InferenceDims {
            n_layers: 2, n_s_vars: 2, n_model_vars: 3, n_ff_vars: 3, n_dim_vars: 2,
            n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 3,
        }),
        ("L=2 wide", InferenceDims {
            n_layers: 2, n_s_vars: 2, n_model_vars: 5, n_ff_vars: 6, n_dim_vars: 4,
            n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 4,
        }),
        ("L=4 wide", InferenceDims {
            n_layers: 4, n_s_vars: 2, n_model_vars: 5, n_ff_vars: 6, n_dim_vars: 4,
            n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 4,
        }),
    ];
    println!(
        "{:<10} {:>9} {:>9} {:>7} {:>9} {:>9} {:>7} {:>10} {:>9} {:>6} {:>11} {:>7} {:>9}",
        "shape", "prove_off", "prove_on", "P x", "vfy_off", "vfy_on", "V x",
        "opens_B", "chain_B", "B %", "tie_B", "%tie", "optim_ms",
    );
    for (tag, dims) in shapes {
        let fx = fixture_dims(dims);
        let st = fx.silu_tbl.clone();
        let mut best = [(f64::MAX, f64::MAX); 2];
        let mut bytes = (0usize, 0usize);
        let (mut tie_b, mut optim) = (0usize, f64::MAX);
        for rep in 0..MEASURE_REPS {
            for (k, chain) in [Chain::Off, Chain::Honest].into_iter().enumerate() {
                let r = run_cfg_lazy(
                    &fx, Forge::default(), None, Joins::ALL, None, false, false, None, chain,
                );
                let idx = run_silu_idx(&r);
                let st2 = st.clone();
                let silu_spec =
                    move |g: B| st2[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
                let pubp = public(&r, &fx, &silu_spec, None);
                let mut t = Transcript::new(LABEL);
                let t0 = std::time::Instant::now();
                let ok =
                    verify_train_step_sound(
                        &r.pcs, &r.commitments, &pubp, &opening(&r), &mut t, &r.proof,
                    );
                let v = t0.elapsed().as_secs_f64() * 1e3;
                assert!(ok.is_some(), "{tag}/{chain:?} must verify (rep {rep})");
                if chain == Chain::Honest {
                    bytes = open_bytes(&r.proof);
                    tie_b = r.proof.master_tie_bytes;
                    optim = optim.min(r.optimizer_time.as_secs_f64() * 1e3);
                }
                let pt = r.prove_time.as_secs_f64() * 1e3;
                best[k] = (best[k].0.min(pt), best[k].1.min(v));
            }
        }
        let ((p_off, v_off), (p_on, v_on)) = (best[0], best[1]);
        println!(
            "{:<10} {:>9.1} {:>9.1} {:>7.3} {:>9.1} {:>9.1} {:>7.3} {:>10} {:>9} {:>5.1}% \
             {:>11} {:>6.1}% {:>9.1}",
            tag, p_off, p_on, p_on / p_off, v_off, v_on, v_on / v_off,
            bytes.0, bytes.1, 100.0 * bytes.1 as f64 / bytes.0 as f64,
            tie_b, 100.0 * bytes.1 as f64 / tie_b as f64, optim,
        );
    }
}

// ---------------------------------------------------------------------
// RED TEAM, ROUND 12 (`REDTEAM_ROUND12.md`). The attacks below are executed
// against the run-coordinate change of 2026-08-14 — the step index, the
// batch commitment and the run-level verifier. Each one is here so it stays
// executed; the ones that SUCCEEDED are named in the round document.
// ---------------------------------------------------------------------

/// Run a verifier call and report whether it PANICKED, rather than whether it
/// rejected. A verifier that aborts on a statement it should refuse is not a
/// verifier: for an auditor running an untrusted party's artefact, an abort
/// and a refusal are the same log line and completely different facts.
fn panics(f: impl FnOnce()) -> bool {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(hook);
    r.is_err()
}

/// [`panics`] detects a panic and does not report one where there is none.
/// Asserted, because every RT12 gate below reads `!panics(..)` as evidence
/// and a helper that always returned `false` would make all of them vacuous.
#[test]
fn rt12_the_panic_probe_is_not_vacuous() {
    assert!(panics(|| panic!("boom")));
    assert!(!panics(|| {}));
}

/// GATE — **RT12-A: a batch opening whose LENGTH is not the model's sequence
/// length is REFUSED, not a crash.**
///
/// The attack. `TrainStepPublic::tokens` is 40 published bytes and
/// `TokenOpening` is the auditor's copy; the only thing tying them is
/// `TokenOpening::opens`, which frames the length of the OPENING but says
/// nothing about the length the model's `dims` implies. A prover therefore
/// publishes a self-consistent commitment/opening pair over `S/2` ids, and
/// every check the composition performs on the batch passes — and then
/// `public_onehot_eval` asserts `ids.len() == 1 << n_s_vars` and the auditor's
/// process dies.
///
/// Found by round 12; the guard in [`verify_inner`] is the fix, and this gate
/// asserts BOTH halves — no panic, and a refusal — because a fix that turned
/// the panic into an acceptance would be strictly worse than the panic.
#[test]
fn rt12_a_batch_of_the_wrong_length_is_refused_and_does_not_abort_the_verifier() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    assert!(
        verifies(&r, &public(&r, &fx, &silu_spec, None), Checks::ALL),
        "control: the honest step verifies"
    );

    let s = 1usize << fx.dims.n_s_vars;
    assert_eq!(fx.ids.len(), s, "fixture: the honest batch is one window");
    // Every length but the model's own, including the empty batch.
    for n in (0..=2 * s).filter(|&n| n != s) {
        let evil: Vec<usize> = (0..n).map(|i| fx.ids[i % s]).collect();
        let opening = TokenOpening::new(&evil, FX_SALT);
        let declared = opening.commitment(FX_STEP);
        // The LYING PROVER absorbs the malformed commitment itself
        // (`Forge::tokens`), so the transcript is consistent and the
        // malformed ids really do reach the checks that consume them. Without
        // this the attack is only a Fiat–Shamir divergence and the gate would
        // be evidence about the transcript rather than about the batch.
        let rf = run_forged(&fx, Forge { tokens: Some(declared), ..Forge::default() }, None);
        let idx = run_silu_idx(&rf);
        let st = fx.silu_tbl.clone();
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let mut pubp = public(&rf, &fx, &spec, None);
        // SELF-CONSISTENT: the published 40 bytes really do commit to this
        // batch at this step, so the opening check has nothing to object to.
        pubp.tokens = declared;
        assert!(opening.opens(pubp.step, &pubp.tokens), "the forged pair is self-consistent");
        let mut rejected = false;
        assert!(
            !panics(|| rejected = !verifies_tokens(&rf, &pubp, &opening, Checks::ALL)),
            "a batch of {n} ids against a model of {s} must not ABORT the verifier"
        );
        assert!(rejected, "a batch of {n} ids against a model of {s} must be refused");
    }
}

/// GATE — **RT12-B: a token id outside the vocabulary is REFUSED, not a
/// crash.**
///
/// The sibling of RT12-A on the other axis of the same unchecked argument:
/// `onehot_rows`, `onehot_cols` and `public_onehot_eval` all assert
/// `tok < 2^n_vocab_vars`, and the batch opening is the one place a
/// verifier-held `&[usize]` crosses into them without a bound.
#[test]
fn rt12_b_a_token_id_outside_the_vocabulary_is_refused_and_does_not_abort_the_verifier() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let vocab = 1usize << fx.dims.n_vocab_vars;
    assert!(
        verifies(&r, &public(&r, &fx, &silu_spec, None), Checks::ALL),
        "control: the honest step verifies"
    );
    for tok in [vocab, vocab + 1, usize::MAX] {
        let mut evil = fx.ids.clone();
        evil[0] = tok;
        let opening = TokenOpening::new(&evil, FX_SALT);
        let declared = opening.commitment(FX_STEP);
        let rf = run_forged(&fx, Forge { tokens: Some(declared), ..Forge::default() }, None);
        let idx2 = run_silu_idx(&rf);
        let st2 = fx.silu_tbl.clone();
        let spec = move |g: B| st2[mlp::silu_index(g, idx2.gate_frac, idx2.gate_shift)];
        let mut pubp = public(&rf, &fx, &spec, None);
        pubp.tokens = declared;
        let mut rejected = false;
        assert!(
            !panics(|| rejected = !verifies_tokens(&rf, &pubp, &opening, Checks::ALL)),
            "token id {tok} outside a vocabulary of {vocab} must not ABORT the verifier"
        );
        assert!(rejected, "token id {tok} outside a vocabulary of {vocab} must be refused");
    }
}

/// Everything the run-level gates below need about one honestly proven,
/// honestly chained step: the run, its statement, its batch opening and a
/// dataset the schedule really does assign it at `FX_STEP`.
struct OneStepRun {
    r: Run,
    anchor: crate::train_run::RunAnchor,
    shard: crate::shard_bind::ShardOpening,
}

fn one_step_run(fx: &Fx, lr_override: Option<B>) -> OneStepRun {
    use crate::train_run::{DatasetBinding, RunAnchor};
    let fxl = match lr_override {
        Some(lr) => Fx { lr, ..fx.clone() },
        None => fx.clone(),
    };
    let (r, _) = chained_run(&fxl);
    let (tree, shard) = one_step_dataset(fx);
    let c0 = master_commitments_flat(&r.commitments).iter().map(|c| c.root).collect();
    let cn = r.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();
    let anchor = RunAnchor {
        c0,
        cn,
        first_step: FX_STEP,
        dataset: Some(DatasetBinding {
            dataset: tree.commitment,
            kappa: RUN_KAPPA,
            workers: 1,
            seqs_per_worker: 1,
            worker: 0,
        }),
    };
    OneStepRun { r, anchor, shard }
}

/// GATE — **RT12-K: the anchor is a comparison against the ACTING roots.**
///
/// Round 9's defect class is a value that reaches the TRANSCRIPT without
/// reaching the verifier, or the reverse; `RunAnchor` invites exactly that
/// question, because `check_run_structure` compares 32-byte roots and never
/// touches a proof. If `C₀` and `C_N` were compared against roots the argument
/// does not open, a prover would publish any anchor it liked and the run-level
/// verifier would agree with it.
///
/// Executed in BOTH directions, and the mutation arm is what makes it
/// evidence: the anchor is moved to MATCH the tampered root, so the anchor
/// comparison itself is satisfied and only the argument can object. It does —
/// `RunFault::Step`, at the step, not `RunFault::InitialAnchor` or
/// `FinalAnchor`, which would mean the comparison was carrying a load the
/// proof was not.
#[test]
fn rt12_k_the_run_anchors_are_the_roots_the_argument_opens() {
    use crate::train_run::{verify_run, RunFault, RunStep};
    let fx = fixture(1, 2, 1);
    let mut o = one_step_run(&fx, None);
    let idx = run_silu_idx(&o.r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    fn run_it(o: &OneStepRun, fx: &Fx, spec: &dyn Fn(B) -> B) -> Result<(), RunFault> {
        let pubp = public(&o.r, fx, spec, None);
        let tokens = opening(&o.r);
        verify_run(
            &o.r.pcs,
            LABEL,
            &[RunStep {
                commitments: &o.r.commitments,
                public: &pubp,
                tokens: &tokens,
                proof: &o.r.proof,
                shard: Some(&o.shard),
            }],
            &o.anchor,
        )
    }
    assert_eq!(run_it(&o, &fx, &silu_spec), Ok(()), "control: the honest run verifies");

    // C_N: move the last committed OUTPUT master, and move the anchor with
    // it, so the published endpoint and the statement agree and the ONLY
    // remaining question is whether the argument opens that root.
    let mut moved = o.r.commitments.next.clone().unwrap();
    let last = moved.len() - 1;
    moved[last].root[0] ^= 1;
    o.r.commitments.next = Some(moved);
    o.anchor.cn = o.r.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();
    assert_eq!(
        run_it(&o, &fx, &silu_spec),
        Err(RunFault::Step { at: 0 }),
        "C_N must be a root the ARGUMENT opens, not one the anchor merely agrees with"
    );

    // C₀: the same experiment on an INPUT master.
    let mut o = one_step_run(&fx, None);
    o.r.commitments.emb.root[0] ^= 1;
    o.anchor.c0 = master_commitments_flat(&o.r.commitments).iter().map(|c| c.root).collect();
    assert_eq!(
        run_it(&o, &fx, &silu_spec),
        Err(RunFault::Step { at: 0 }),
        "C₀ must be a root the ARGUMENT opens"
    );
}

/// GATE — **RT12-L: the FORK survives the dataset binding, at the RUN level.**
///
/// `TRAINING_STATEMENT.md` §6 row 6 marks forking "NARROWED, NOT CLOSED" and
/// cites `two_different_successors_of_the_same_weights_both_verify_and_both_chain`
/// as the gate. That gate calls `verify_train_step_sound_with_policy` — a
/// STEP-level verifier, with no anchor and no dataset. It is evidence about
/// the step, cited for a claim about the run.
///
/// This is the run-level arm, and it is the one that matters: two branches
/// from the SAME `C₀`, at the SAME step index, over the SAME published
/// dataset with the SAME batch opened at the SAME derived position, differing
/// only in `lr` — and `verify_run` returns `Ok(())` for both, each against its
/// own `C_N`. The dataset binding removes the cheapest fork and does not
/// remove this one.
#[test]
fn rt12_l_two_runs_over_one_dataset_both_verify_against_their_own_final_model() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    use crate::train_run::{verify_run, RunStep};
    let fx = fixture(1, 2, 1);
    let a = one_step_run(&fx, None);
    let b = one_step_run(&fx, Some(B::from(3u64)));
    assert_eq!(a.anchor.c0, b.anchor.c0, "both branches start from the same C₀");
    assert_ne!(a.anchor.cn, b.anchor.cn, "…and end at different models");
    assert_eq!(
        a.anchor.dataset.unwrap().dataset,
        b.anchor.dataset.unwrap().dataset,
        "…over the same published dataset"
    );

    for (o, lr, tag) in [(&a, fx.lr, "branch A"), (&b, B::from(3u64), "branch B")] {
        let fxl = Fx { lr, ..fx.clone() };
        let idx = run_silu_idx(&o.r);
        let st = fx.silu_tbl.clone();
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(&o.r, &fxl, &spec, None);
        let tokens = opening(&o.r);
        assert_eq!(
            verify_run(
                &o.r.pcs,
                LABEL,
                &[RunStep {
                    commitments: &o.r.commitments,
                    public: &pubp,
                    tokens: &tokens,
                    proof: &o.r.proof,
                    shard: Some(&o.shard),
                }],
                &o.anchor,
            ),
            Ok(()),
            "{tag}: a published dataset does not pick between two learning rates"
        );
    }
}

/// GATE — **RT12-M: a degenerate DatasetBinding is a fault, not an abort.**
///
/// `verify_run` reads `RunAnchor::dataset` and calls
/// `TokenOpening::as_sequences` with the published `seq_len` BEFORE
/// `verify_shard` gets a chance to refuse the dataset — so `seq_len = 0`
/// panicked inside `chunks`, and `worker >= workers` reached
/// `schedule_position`'s `assert!`. Both are published parameters of an
/// artefact an auditor did not produce.
#[test]
fn rt12_m_a_degenerate_dataset_binding_faults_rather_than_aborting_verify_run() {
    use crate::shard_bind::ShardFault;
    use crate::train_run::{verify_run, RunFault, RunStep};
    let fx = fixture(1, 2, 1);
    let o = one_step_run(&fx, None);
    let idx = run_silu_idx(&o.r);
    let st = fx.silu_tbl.clone();
    let silu_spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&o.r, &fx, &silu_spec, None);
    let tokens = opening(&o.r);
    let d = o.anchor.dataset.unwrap();

    let mut zero_len = d;
    zero_len.dataset.seq_len = 0;
    let mut bad_worker = d;
    bad_worker.worker = 3;
    let mut no_workers = d;
    no_workers.workers = 0;
    for (binding, want, tag) in [
        (zero_len, ShardFault::EmptyDataset, "seq_len = 0"),
        (
            bad_worker,
            ShardFault::BadWindow { workers: 1, seqs_per_worker: 1, worker: 3 },
            "worker outside the fleet",
        ),
        (
            no_workers,
            ShardFault::BadWindow { workers: 0, seqs_per_worker: 1, worker: 0 },
            "no workers",
        ),
    ] {
        let anchor =
            crate::train_run::RunAnchor { dataset: Some(binding), ..o.anchor.clone() };
        let mut got = None;
        assert!(
            !panics(|| {
                let step = RunStep {
                    commitments: &o.r.commitments,
                    public: &pubp,
                    tokens: &tokens,
                    proof: &o.r.proof,
                    shard: Some(&o.shard),
                };
                got = Some(verify_run(&o.r.pcs, LABEL, &[step], &anchor));
            }),
            "{tag} must not ABORT the auditor"
        );
        assert_eq!(got, Some(Err(RunFault::Shard { at: 0, fault: want })), "{tag}");
    }
}

/// GATE — **RT12-N: the blinding salt is a FREE re-roll of every challenge in
/// the step.**
///
/// `TRAINING_STATEMENT.md` §4.3 records that the digest carries 256
/// prover-chosen bits into the transcript and judges the grinding handle
/// harmless at a per-attempt soundness error near `2⁻¹⁰⁰`. That judgement is
/// almost certainly right; what is worth EXECUTING is the premise, because it
/// is stronger than the prose suggests: the re-roll is not merely available,
/// it is **semantically free**. Two proofs of the same step under two salts
/// commit the SAME post-update weights — bit-identical roots, so the run's
/// `C_N` does not move — while every squeezed point differs. A prover may
/// therefore retry a step arbitrarily many times without changing anything it
/// has published about the model, which is exactly the shape a grinding bound
/// has to be stated against.
///
/// (Every commitment nonce in the protocol has this property. It is recorded
/// here because this one is NEW, and because "the batch is absorbed" reads
/// like it removes prover entropy from the transcript rather than adding it.)
#[test]
fn rt12_n_the_batch_salt_re_rolls_the_challenges_without_moving_the_weights() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let fx = fixture(1, 2, 1);
    let attempt = |salt: [u8; 32]| {
        let o = TokenOpening::new(&fx.ids, salt);
        let declared = o.commitment(FX_STEP);
        let r = run_forged(&fx, Forge { tokens: Some(declared), ..Forge::default() }, None);
        let idx = run_silu_idx(&r);
        let st = fx.silu_tbl.clone();
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let mut pubp = public(&r, &fx, &spec, None);
        pubp.tokens = declared;
        let accepted = verifies_tokens(&r, &pubp, &TokenOpening::new(&fx.ids, salt), Checks::ALL);
        let roots: Vec<[u8; 32]> =
            master_commitments_flat(&r.commitments).iter().map(|c| c.root).collect();
        (accepted, roots, r.proof.wprime_ats.clone())
    };
    let (ok_a, roots_a, pts_a) = attempt([1u8; 32]);
    let (ok_b, roots_b, pts_b) = attempt([2u8; 32]);
    assert!(ok_a && ok_b, "both attempts must verify — the salt is the prover's to pick");
    assert_eq!(roots_a, roots_b, "the two attempts commit the SAME weights");
    assert_ne!(pts_a, pts_b, "…at completely different squeezed points");
}

/// GATE — **RT12-O: `lr` is NOT the only fork axis. The RMSNorm row-scale
/// precision is a second one, and the tree was already gating it green.**
///
/// `TRAINING_STATEMENT.md` §5.2 names `lr` as "the live one" among per-step
/// public parameters a prover chooses. It is not alone, and the evidence was
/// already in the suite pointing the other way:
/// `the_rmsnorm_r_frac_argument_holds_and_here_is_why` arm (B) asserts, in as
/// many words, that *"an internally CONSISTENT precision choice must verify"*
/// — a prover that picks a finer `r_frac` at every RMSNorm site gets a step
/// that verifies. That gate's purpose is liveness (`VERIFIER-BOUNDARY`
/// finding #7: the accepted `(r_mag, r_frac)` pairs denote the same real `r`
/// to within the honest frac's ulp, so the freedom is *numerically* harmless).
///
/// What nobody asked is whether the two branches land on the same MODEL, and
/// they do not: the row scales are different field elements, so the
/// normalized activations are, so the gradients are, so `W' = W − lr·grad`
/// is. This gate asserts exactly that — same `C_t`, both verify, both chain,
/// **different `C_{t+1}`** — which is the definition of a fork.
///
/// It is a NARROWER fork than `lr`: the branches differ by less than an ulp
/// of the honest row scale, so a prover cannot steer a model with it, only
/// jitter one. The finding is not "this is exploitable"; it is that the
/// statement's scope list has one entry where it needs a rule, and the rule
/// §5.2 itself supplies is the right one — *a public parameter a prover
/// chooses per step is a fork axis* — applied to every such parameter rather
/// than to `lr`.
#[test]
fn rt12_o_the_rmsnorm_precision_is_a_second_fork_axis() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let fx = fixture(1, 2, 1);
    let branch = |delta: u32| {
        let r = run_cfg_lazy(
            &fx,
            Forge { r_frac: if delta == 0 { None } else { Some(delta) }, ..Forge::default() },
            None,
            Joins::ALL,
            None,
            false,
            false,
            None,
            Chain::Honest,
        );
        let idx = run_silu_idx(&r);
        let st = fx.silu_tbl.clone();
        let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
        let pubp = public(&r, &fx, &spec, None);
        let ok = verifies_under(&r, &pubp, VerifyPolicy::CHAINED);
        let c0: Vec<[u8; 32]> =
            master_commitments_flat(&r.commitments).iter().map(|c| c.root).collect();
        let cn: Vec<[u8; 32]> =
            r.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();
        (ok, c0, cn, r.fwd.attn_rms[0].r_frac)
    };
    let (ok_a, c0_a, cn_a, rf_a) = branch(0);
    let (ok_b, c0_b, cn_b, rf_b) = branch(2);
    assert!(ok_a && ok_b, "both precision choices must verify under CHAINED");
    assert_ne!(rf_a, rf_b, "the two branches must really differ in r_frac");
    assert_eq!(c0_a, c0_b, "both branches start from the same committed weights");
    assert_ne!(cn_a, cn_b, "…and commit DIFFERENT post-update weights: that is a fork");
}

// -----------------------------------------------------------------------
// RED TEAM ROUND 13 — CROSS-STEP PROTOCOL DRIFT
//
// Round 12 §6.1: the chain binds step `t`'s output masters to step `t+1`'s
// input masters, and nothing binds that the two steps are steps OF THE SAME
// MODEL UNDER THE SAME PROTOCOL. Every per-step public is a candidate.
//
// The gates below execute the two axes that are not merely numeric jitter —
// the positional encoding and the ARCHITECTURE — as forks at a FIXED `C_t`,
// which is the only form in which a drift is executable today: a run of two
// GENUINE steps cannot be built at all (`CHAINED_RUN_ARTEFACT.md`), so a
// drifting successor cannot be proved. That is a limit of the fixture and
// NOT of the attack: `verify_run` compares no protocol parameter between
// steps, so a drift between two steps that did chain would be refused by
// nothing. `crate::train_run::tests` executes that half.
// -----------------------------------------------------------------------

/// The `(verified?, C_t, C_{t+1})` of one honestly proven step of `fx`.
///
/// Factored out because every fork gate below is the same four lines with a
/// different fixture, and because a fork's evidence is exactly this triple:
/// both `true`, same second component, different third.
fn fork_branch(fx: &Fx) -> (bool, Vec<[u8; 32]>, Vec<[u8; 32]>) {
    let r = run_cfg_lazy(fx, Forge::default(), None, Joins::ALL, None, false, false, None,
                         Chain::Honest);
    let idx = run_silu_idx(&r);
    let st = fx.silu_tbl.clone();
    let spec = move |g: B| st[mlp::silu_index(g, idx.gate_frac, idx.gate_shift)];
    let pubp = public(&r, fx, &spec, None);
    let ok = verifies_under(&r, &pubp, VerifyPolicy::CHAINED);
    let c0 = master_commitments_flat(&r.commitments).iter().map(|c| c.root).collect();
    let cn = r
        .commitments
        .next
        .as_ref()
        .expect("a chained run commits its outputs")
        .iter()
        .map(|c| c.root)
        .collect();
    (ok, c0, cn)
}

/// GATE — **RT13-A: the POSITIONAL ENCODING is a fork axis.**
///
/// `rope_cfg` is a `&RopeConfig` in [`TrainStepPublic`] and in
/// [`TrainStepSetup`], and both sides derive the tables from it — which is
/// round 10's fix, and it is intact: the tables are no longer prover-supplied
/// data. What round 10 did not ask is who fixes the CONFIG. Nothing does. It
/// is a per-step public held to no equality against anything, so a prover
/// picks it, and two choices of it are two different models.
///
/// Two axes are executed because they would fail differently if the binding
/// were ever added: `q_base` is the ABSOLUTE POSITION of row 0 — moving it
/// proves the same batch at a different place in the document — while
/// `theta_base` is the frequency base, a property of the CHECKPOINT (Llama
/// 3.1 rebased it from 10⁴ to 5·10⁵) that cannot legitimately move at all.
///
/// Both branches verify under `CHAINED`, from the SAME `C_t`, to DIFFERENT
/// `C_{t+1}`. Standing alone that is a fork; inside a run it is drift.
#[test]
fn rt13_a_the_rope_configuration_is_a_fork_axis_at_a_fixed_ct() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let base = fixture(1, 2, 1);
    let with = |rope: RopeConfig| fork_branch(&Fx { rope, ..base.clone() });

    let (ok_h, c0_h, cn_h) = with(base.rope);
    assert!(ok_h, "control: the honest RoPE config verifies");

    // (1) THE POSITION. `q_base` is "absolute position of row 0".
    let (ok_q, c0_q, cn_q) = with(RopeConfig { q_base: 64, ..base.rope });
    assert!(ok_q, "a step that declares its batch sits at position 64 also verifies");
    assert_eq!(c0_q, c0_h, "…from the same committed weights");
    assert_ne!(cn_q, cn_h, "…and commits DIFFERENT post-update weights");

    // (2) THE FREQUENCY BASE — a property of the checkpoint, not of the step.
    let (ok_t, c0_t, cn_t) = with(RopeConfig { theta_base: 500_000.0, ..base.rope });
    assert!(ok_t, "a step that rebases the RoPE frequencies also verifies");
    assert_eq!(c0_t, c0_h, "…from the same committed weights");
    assert_ne!(cn_t, cn_h, "…and commits DIFFERENT post-update weights");
    assert_ne!(cn_t, cn_q, "…and the two forks are distinct from each other");
}

/// The SAME COMMITTED BYTES, DECLARED AS A DIFFERENT MODEL.
///
/// A `LigeroCommitment` is a bare Merkle root over the flat message; the
/// SHAPE of the tensor behind it lives only in the statement's `dims`. So any
/// reshape that preserves every master's element count preserves every root,
/// and `mk_fp8`'s value depends on the flat index alone — the tensors below
/// are bit-identical `Vec<Fp8>`s, not merely similar ones.
///
/// The embedding is the exception and is COPIED rather than regenerated
/// (`mk_emb_fp8` varies its value with `dm`), and `x0` is re-gathered at the
/// new `dm` because `x0 = gather(E_fp8, ids)` is a checked join.
fn reshaped(fx: &Fx, dims: InferenceDims) -> Fx {
    let (s, dm, voc) = (dims.s(), dims.dm(), dims.vocab());
    // The BATCH is carried over unchanged, so the two branches differ in the
    // architecture and in NOTHING else — same weights, same tokens, and
    // therefore the same `TokenCommitment` too.
    let ids = fx.ids.clone();
    assert!(ids.iter().all(|&t| t < voc), "the batch must be in range at the new vocabulary");
    assert_eq!(ids.len(), s, "…and the sequence length is unchanged");
    let mut x0: Vec<B> = Vec::with_capacity(s * dm);
    for &tok in &ids {
        for j in 0..dm {
            x0.push(fx.emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    Fx {
        dims,
        layers: fx.layers.clone(),
        emb_fp8: fx.emb_fp8.clone(),
        x0,
        ids,
        rope: RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0),
        silu_tbl: fx.silu_tbl.clone(),
        lr: fx.lr,
    }
}

/// GATE — **RT13-B: the ARCHITECTURE is a fork axis, and the published
/// commitments do not name it.**
///
/// This is the sharpest form of the drift, because it does not move a
/// precision by an ulp — it changes what the model IS. `d_model` goes from 4
/// to 8, the head dimension from 4 to 2, the FFN width from 4 to 2 and the
/// vocabulary from 4 tokens to 2, and **every published root is
/// byte-identical**: a master's commitment is over its flat message, and the
/// reshape holds every flat length fixed (`dm·dh`, `dm·df`, `voc·dm`).
///
/// So one published `C₀` is the initial model of two runs that train two
/// different architectures, both proven, both accepted. The consequence for
/// the artefact is stated in `REDTEAM_ROUND13.md`: `RunManifest` carries no
/// `dims`, so a counterparty holding the published run cannot tell which of
/// the two it is holding.
#[test]
fn rt13_b_the_declared_architecture_is_a_fork_axis_at_a_fixed_ct() {
    // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
    // default and draws fresh OS entropy per commitment, so two runs of the
    // same computation legitimately differ: the pad enters `v`, `v` is absorbed
    // BEFORE the query squeeze, and every challenge downstream moves. The
    // property under test here is the ARITHMETIC, which the pad does not touch,
    // so it is measured in the deterministic arm. See
    // `zkml_reduction::hash_pcs::pad_len`.
    let d_a = InferenceDims {
        n_layers: 1,
        n_s_vars: 1,
        n_model_vars: 4,
        n_ff_vars: 2,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    // `nm+nd`, `nm+nff` and `nm+nv` are each held constant, so every master
    // keeps its element count and therefore its commitment. `n_dim_vars`
    // moves by TWO because `stark::layer_ext` needs an exact `1/sqrt(d_head)`
    // and therefore a head dimension that is a power of four — the one shape
    // constraint the reshape has to respect, and it costs nothing.
    let d_b = InferenceDims {
        n_model_vars: 2,
        n_ff_vars: 4,
        n_dim_vars: 4,
        n_vocab_vars: 4,
        ..d_a
    };
    for (a, b) in [
        (d_a.n_model_vars + d_a.n_dim_vars, d_b.n_model_vars + d_b.n_dim_vars),
        (d_a.n_model_vars + d_a.n_ff_vars, d_b.n_model_vars + d_b.n_ff_vars),
        (d_a.n_model_vars + d_a.n_vocab_vars, d_b.n_model_vars + d_b.n_vocab_vars),
    ] {
        assert_eq!(a, b, "the reshape must preserve every master's element count");
    }

    let fx_a = fixture_dims(d_a);
    let fx_b = reshaped(&fx_a, d_b);
    assert_eq!(fx_a.layers[0].wq[0], fx_b.layers[0].wq[0], "the WEIGHTS are the same bytes");
    assert_eq!(fx_a.emb_fp8, fx_b.emb_fp8, "…and so is the embedding");
    assert_ne!(fx_a.dims, fx_b.dims, "…while the declared model is not the same model");

    let (ok_a, c0_a, cn_a) = fork_branch(&fx_a);
    let (ok_b, c0_b, cn_b) = fork_branch(&fx_b);
    assert!(ok_a, "control: the first architecture verifies under CHAINED");
    assert!(ok_b, "THE ATTACK: so does the second, over the same committed bytes");
    assert_eq!(
        c0_a, c0_b,
        "the two runs publish the SAME C_0 — a root is a commitment to a flat message \
         and carries no shape"
    );
    assert_ne!(cn_a, cn_b, "…and train it to different weights");
}

/// GATE — **RT13-B, THE RUN-LEVEL HALF: obligation (6) refuses a run whose
/// steps describe different models.**
///
/// Two REAL proven steps at two architectures, presented as one run.
/// `verify_run` now returns `RunFault::Architecture` before it looks at the
/// structure, at the arguments or at the dataset.
///
/// **What this gate cannot show, stated so no reader over-reads it.** The two
/// steps do not CHAIN — the fixture cannot build a two-step run at all
/// (`CHAINED_RUN_ARTEFACT.md`), so before obligation (6) existed this same
/// pair was refused as `Link`. The evidence that the row is load-bearing is
/// therefore in WHICH fault comes back, exactly as
/// `a_master_list_of_the_wrong_length_is_refused_as_arity_and_not_as_something_else`
/// argues: an auditor handed `Link` goes looking for a substituted model and
/// finds a substituted ARCHITECTURE, which is a different incident. The
/// mutation arm below — the same pair at one architecture — is what shows the
/// fault is about the dims and not about the pair.
#[test]
fn rt13_b_run_level_a_run_whose_steps_describe_different_models_is_refused() {
    use crate::train_run::{verify_run, RunAnchor, RunFault, RunStep};
    let d_a = InferenceDims {
        n_layers: 1,
        n_s_vars: 1,
        n_model_vars: 4,
        n_ff_vars: 2,
        n_dim_vars: 2,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 2,
    };
    let d_b = InferenceDims {
        n_model_vars: 2,
        n_ff_vars: 4,
        n_dim_vars: 4,
        n_vocab_vars: 4,
        ..d_a
    };
    let fx_a = fixture_dims(d_a);
    let fx_b = reshaped(&fx_a, d_b);

    // Each branch owns its `Run`, its spec closure and its statement.
    let proven = |fx: &Fx| {
        let r = run_cfg_lazy(fx, Forge::default(), None, Joins::ALL, None, false, false, None,
                             Chain::Honest);
        let idx = run_silu_idx(&r);
        let st = fx.silu_tbl.clone();
        (r, idx, st)
    };
    let (ra, ia, sa) = proven(&fx_a);
    let (rb, ib, sb) = proven(&fx_b);
    let spec_a = move |g: B| sa[mlp::silu_index(g, ia.gate_frac, ia.gate_shift)];
    let spec_b = move |g: B| sb[mlp::silu_index(g, ib.gate_frac, ib.gate_shift)];
    let pa = public(&ra, &fx_a, &spec_a, None);
    let pb = public(&rb, &fx_b, &spec_b, None);
    let (ta, tb) = (opening(&ra), opening(&rb));

    // Step 1 declares index 1, so the INDEX row is innocent and only the dims
    // (or, before this round, the link) can object.
    let mut pb1 = TrainStepPublic { step: 1, ..pb };
    pb1.tokens = TokenOpening::new(&fx_b.ids, rb.salt).commitment(1);
    let anchor = RunAnchor {
        c0: master_commitments_flat(&ra.commitments).iter().map(|c| c.root).collect(),
        cn: rb.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect(),
        first_step: 0,
        dataset: None,
    };
    let drifting = [
        RunStep { commitments: &ra.commitments, public: &pa, tokens: &ta, proof: &ra.proof, shard: None },
        RunStep { commitments: &rb.commitments, public: &pb1, tokens: &tb, proof: &rb.proof, shard: None },
    ];
    assert_eq!(
        verify_run(&ra.pcs, LABEL, &drifting, &anchor),
        Err(RunFault::Architecture { at: 1 }),
        "a run whose second step declares another model must be refused AS a drift"
    );

    // MUTATION ARM: the same pair, one architecture. The dims row goes quiet
    // and the refusal falls through to the structure, which is where a
    // non-chaining pair belongs.
    let mut pb_same = TrainStepPublic { dims: d_a, ..pb1 };
    pb_same.step = 1;
    let same = [
        RunStep { commitments: &ra.commitments, public: &pa, tokens: &ta, proof: &ra.proof, shard: None },
        RunStep { commitments: &rb.commitments, public: &pb_same, tokens: &tb, proof: &rb.proof, shard: None },
    ];
    assert!(
        !matches!(
            verify_run(&ra.pcs, LABEL, &same, &anchor),
            Err(RunFault::Architecture { .. })
        ),
        "with one architecture declared, the dims row must say nothing"
    );

    // …and a ONE-step run is unaffected, or obligation (6) would have refused
    // every honest run in the tree.
    let one = [RunStep {
        commitments: &ra.commitments,
        public: &pa,
        tokens: &ta,
        proof: &ra.proof,
        shard: None,
    }];
    assert_eq!(
        verify_run(
            &ra.pcs,
            LABEL,
            &one,
            &RunAnchor {
                cn: ra.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect(),
                ..anchor.clone()
            },
        ),
        Ok(()),
        "control: an honest one-step run still verifies"
    );
}

/// PROBE — **RT13-D: the per-FAMILY split of a layer's master commitments is
/// unpinned, and it turns out not to matter.**
///
/// [`verify_inner`] checks `layer_master_commitments(lc).len()` against
/// `2·nq + 2·nkv + 3` and never checks `lc.wq.len()` against `nq`. So a
/// prover may declare `wq: [], wo: [c0,c1,c2,c3]` where the honest statement
/// says `wq: [c0,c1], wo: [c2,c3]`.
///
/// **Refuted as a live defect**, and the reason is the interesting part: the
/// verify path NEVER READS THE SPLIT. `layer_master_commitments`,
/// `master_commitments_flat` and [`seed_transcript`] all flatten in the same
/// order, so a re-split statement produces a byte-identical transcript, a
/// byte-identical `C₀` and the same proof. It is a latent trap rather than a
/// hole: the day a verifier indexes `lc.wq[h]` for head `h`, the arity that
/// would make that safe is not there. Recorded, executed, not fixed — a check
/// that cannot fail today is exactly the kind of code this repository has
/// been deleting.
#[test]
fn rt13_d_the_layer_master_family_split_is_unpinned_but_inert() {
    let fx = fixture(1, 2, 1);
    let r = run(&fx);
    let lc = &r.commitments.layers[0];
    assert_eq!(lc.wq.len(), 2, "fixture: two q heads");
    // The SAME commitments, declared under different families.
    let re = LayerMasterCommitments {
        wq: vec![],
        wo: vec![lc.wq[0].clone(), lc.wq[1].clone(), lc.wo[0].clone(), lc.wo[1].clone()],
        wk: lc.wk.clone(),
        wv: lc.wv.clone(),
        gate: lc.gate.clone(),
        up: lc.up.clone(),
        down: lc.down.clone(),
    };
    let flat = |l: &LayerMasterCommitments| -> Vec<[u8; 32]> {
        layer_master_commitments(l).iter().map(|c| c.root).collect()
    };
    assert_eq!(
        flat(lc),
        flat(&re),
        "the re-split statement flattens to the identical list — which is why every \
         check downstream, including the transcript seed, cannot tell the two apart"
    );
}
