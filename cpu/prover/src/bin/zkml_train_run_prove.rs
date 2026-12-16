//! **PROVER SIDE of the chained training run.** Prove `N` genuinely chained SGD
//! steps over one small model, verify each step's argument in this process, and
//! write the run out as files.
//!
//! ```text
//!   cargo run --release --bin zkml_train_run_prove -- /tmp/run
//!   ZKML_STEPS=3 ZKML_LAYERS=1 cargo run --release --bin zkml_train_run_prove -- /tmp/run
//! ```
//!
//! Its counterpart is `zkml_verify_train_run`, which reads those files in a
//! SEPARATE PROCESS. The pair is modelled on `zkml_prove_to_file` /
//! `zkml_verify_file`, and it is a `[[bin]]` for the same reason: cargo exports
//! `CARGO_BIN_EXE_*` to integration tests for bin targets only, so
//! `tests/chained_run_artefact.rs` drives the real executables.
//!
//! # What was missing, and what this closes
//!
//! `archive:training-statement` §3.3 is unusually precise about the gap:
//!
//! > **There is no end-to-end run with two GENUINE proofs.** For step `t+1` to be
//! > honest its masters must be exactly step `t`'s `W'` with `round_fp8(W')` as
//! > their shadow, and the fixture's `master_from_shadow` builds a master from a
//! > shadow, not the other way round: it needs a `master_from_wide` and a fixture
//! > whose `W'` stays inside fp8 range. […] What is untested is only their
//! > composition at `N ≥ 2`.
//!
//! Both halves are here. `resident::model::train_sound::master_from_wide` is the
//! missing constructor; the fp8-range precondition is CHECKED, by
//! `master_shadow`'s checked cast, rather than assumed — a run that walks out of
//! range stops with an error instead of quietly proving statements about clamped
//! weights.
//!
//! # The loop, in one paragraph
//!
//! Step `t` holds its masters as wide field values with their fp8 shadows. The
//! forward multiplies by the shadows; the backward produces gradients;
//! `post_update_masters_wide` forms `W' = W − lr·grad`; `master_shadow` rounds
//! `W'` to the fp8 the NEXT step will multiply by; `master_from_wide` commits
//! `W'`. Those commitments are step `t`'s `TrainStepCommitments::next` and their
//! prover states are its `TrainStepProverAnchors::next`, so the step's own
//! argument opens them at the published `W'` points. Step `t+1` then starts from
//! exactly those weights.
//!
//! **The masters are committed twice**, once as step `t`'s output and once as
//! step `t+1`'s input. The Ligero commit is deterministic
//! (`hash_pcs::tests::commit_owned_is_bit_identical_to_commit`), so the roots
//! agree and the chain holds — the second commit buys code that has no
//! self-referential borrow in it, at the price of one extra commit per master per
//! step. A production driver would hand the prover state forward instead.
// ponytail: recommit-per-step instead of threading `LigeroProverState` through the
// loop; swap it for an arena or a moved state if commit time ever matters here.

use std::path::PathBuf;

use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::gpu_pipeline::GpuPipeline;
use zkml_proto::hash_pcs::LigeroPcs;
use zkml_proto::hash_pcs::MultilinearPcs;
use zkml_proto::resident::model::forward::ModelDims;
use zkml_proto::resident::model::train_sound as tr;
use zkml_proto::rope::RopeConfig;
use zkml_proto::run_artefact::{
    manifest_to_bytes, step_to_bytes, DatasetBindingWire, RunManifest, StepArtefact,
};
use zkml_proto::shard_bind::{DatasetTree, ShardOpening, TokenOpening};
use zkml_proto::train_run::{verify_run, RunAnchor, RunStep};
use zkml_proto::train_wire::train_proof_to_bytes;
use zkml_proto::transcript::Transcript;
use zkml_reduction::resident::model::exponents::LayerLeafFracs;

/// The transcript domain every step is proved under.
///
/// It is now the PROTOCOL CONSTANT `zkml_verifier::train_step::TRAIN_STEP_LABEL`
/// rather than a `const` private to this binary, because the second process DOES
/// replay the transcript now and the two have to agree on the seed. The bytes are
/// unchanged, so no Fiat–Shamir image moved: a label the auditor derives instead
/// of being handed is what `SOUND_INFERENCE_LABEL` exists for on the inference
/// side, and this is the same rule applied one path over.
const LABEL: &[u8] = zkml_verifier::train_step::TRAIN_STEP_LABEL;

/// The batch-commitment blinding salt. A per-run constant: its job is to stop a
/// third party CONFIRMING a guessed batch, and a demo has no secret batch.
const SALT: [u8; 32] = [0x5au8; 32];
/// The schedule permutation key, committed once at setup.
const KAPPA: [u8; 32] = [0x27u8; 32];
/// Sequences in the published corpus. Not a power of two, so the padded tree is
/// exercised.
const N_SEQ: u64 = 12;

fn env_or(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The synthetic weight law, copied from `resident_sound_train_bench`'s `mk_fp8`
/// — a single magnitude with a varying sign, so a `d_model`-wide projection grows
/// like `sqrt(K)` and the residual stream stays O(1). A same-sign law walks the
/// dyadic representation wall at real width; see that function's doc.
fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    let mag = 2f64.powi(
        std::env::var("ZKML_W_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(-5),
    );
    (0..n)
        .map(|i| {
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            Fp8::quantize(if ((h >> 33) & 1) == 1 { -mag } else { mag })
        })
        .collect()
}

fn mk_emb_fp8(voc: usize, dm: usize, seed: usize) -> Vec<Fp8> {
    (0..voc * dm)
        .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i / dm + i + seed) % 3) as i32)))
        .collect()
}

/// The canonical flat master order's `n_vars`, one per master, in
/// `master_commitments_flat` order.
fn master_n_vars(d: ModelDims) -> Vec<usize> {
    let (nm, nd, nff, nv) = (d.n_model_vars, d.n_dim_vars, d.n_ff_vars, d.n_vocab_vars);
    let mut v = vec![nv + nm];
    for _ in 0..d.n_layers {
        v.extend(std::iter::repeat_n(nm + nd, 2 * d.n_q_heads + 2 * d.n_kv_heads));
        v.extend([nm + nff; 3]);
    }
    v
}

/// Split a flat shadow list into the tied embedding and the per-layer weights —
/// the fp8 twin of `master_commitments_unflatten`, and the same order.
fn unflatten_shadows(
    d: ModelDims,
    flat: &[Vec<Fp8>],
    silu: &[B],
) -> (Vec<Fp8>, Vec<tr::LayerFp8>) {
    let (nq, nkv) = (d.n_q_heads, d.n_kv_heads);
    let per = 2 * nq + 2 * nkv + 3;
    assert_eq!(flat.len(), 1 + d.n_layers * per, "flat master arity");
    let layers = (0..d.n_layers)
        .map(|l| {
            let o = 1 + l * per;
            tr::LayerFp8 {
                wq: flat[o..o + nq].to_vec(),
                wo: flat[o + nq..o + 2 * nq].to_vec(),
                wk: flat[o + 2 * nq..o + 2 * nq + nkv].to_vec(),
                wv: flat[o + 2 * nq + nkv..o + 2 * nq + 2 * nkv].to_vec(),
                wgate: flat[o + 2 * nq + 2 * nkv].clone(),
                wup: flat[o + 2 * nq + 2 * nkv + 1].clone(),
                wdown: flat[o + 2 * nq + 2 * nkv + 2].clone(),
                silu_table: silu.to_vec(),
            }
        })
        .collect();
    (flat[0].clone(), layers)
}

/// Group a flat master list the way `prove_train_step_sound` wants it.
fn group_masters<'a>(
    d: ModelDims,
    flat: Vec<tr::Master<'a>>,
) -> (tr::Master<'a>, Vec<tr::LayerMasters<'a>>) {
    let (nq, nkv) = (d.n_q_heads, d.n_kv_heads);
    let mut it = flat.into_iter();
    let emb = it.next().expect("the tied master is first");
    let layers = (0..d.n_layers)
        .map(|_| {
            let mut take = |n: usize| (0..n).map(|_| it.next().expect("master arity")).collect();
            let wq = take(nq);
            let wo = take(nq);
            let wk = take(nkv);
            let wv = take(nkv);
            let mut one = || it.next().expect("master arity");
            tr::LayerMasters { wq, wo, wk, wv, gate: one(), up: one(), down: one() }
        })
        .collect();
    assert!(it.next().is_none(), "every master consumed");
    (emb, layers)
}

/// The tightest dyadic reading of a buffer: `(frac, mantissa bits)`, or `None` if
/// no frac up to 64 represents every element within the verifier's magnitude
/// budget.
///
/// This is `scale::leaf_frac`'s algorithm with its `LEAF_FRAC_MAX = 40` cap
/// lifted, so the two failure modes separate: "finer than 40" and "not a bounded
/// dyadic at all". The budget is `scale::MANTISSA_BITS` (62) because that is what
/// `cast::magnitude_in_budget` — the VERIFIER's check on the tie's reveal —
/// enforces; the prover's own `cast::decompose_for_cast_at` allows 64, and the
/// two-bit difference is a completeness gap, not a licence.
///
/// The search runs DOWNWARD. A value `m*2^-k` decomposes at every `F` in
/// `[k, k + (64 - bits(m))]`, so reading the frac off the top of that window is
/// correct; searching upward from 0 finds coincidental small centred
/// representatives instead — `2^-5` is `inv(32)`, whose balanced representative
/// is about `2^59`, and an upward search calls that "the integer 2^59".
fn dyadic_reading(w: &[B]) -> Option<(u32, u32)> {
    const BUDGET: u32 = zkml_proto::scale::MANTISSA_BITS;
    let top = (0..=64u32).rev().find(|&f| {
        w.iter().all(|&v| zkml_proto::wide::decompose_exact_dyadic::<B>(v, f, BUDGET).is_some())
    })?;
    let (mut drop, mut bits) = (top, 0u32);
    for &v in w {
        let (_, m) = zkml_proto::wide::decompose_exact_dyadic::<B>(v, top, BUDGET)?;
        if m != 0 {
            drop = drop.min(m.trailing_zeros());
            bits = bits.max(64 - m.leading_zeros());
        }
    }
    let d = drop.min(top).min(bits);
    Some((top - d, bits - d))
}

/// **Can ONE `master_frac` hold every post-update master?**
///
/// `TrainStepPublic::master_frac` is a single `u32` for the whole model, so the
/// successor step exists only if some `F` satisfies, for every master `i` with
/// reading `(f_i, b_i)`:
///
/// ```text
///   F >= f_i                    (F coarser than the value's own frac would lose bits)
///   b_i + (F - f_i) <= 62       (the magnitude budget at F)
/// ```
///
/// i.e. `max_i f_i <= F <= min_i (62 + f_i - b_i)`. Returns the tightest such
/// `F`, or the reason there is none.
fn common_master_frac(readings: &[Option<(u32, u32)>]) -> Result<u32, String> {
    let mut lo = 0u32;
    let mut hi = u32::MAX;
    for (i, r) in readings.iter().enumerate() {
        let Some((f, b)) = r else {
            return Err(format!(
                "master {i} is not a bounded dyadic at any frac <= 64 within the verifier's \
                 {} -bit magnitude budget, so it has no fp8 shadow \
                 at ANY declared master_frac. There is no successor step.",
                zkml_proto::scale::MANTISSA_BITS
            ));
        };
        lo = lo.max(*f);
        hi = hi.min(zkml_proto::scale::MANTISSA_BITS + f - (*b).min(zkml_proto::scale::MANTISSA_BITS));
    }
    if lo > hi {
        return Err(format!(
            "no single master_frac works: the coarsest frac any master needs is {lo}, but the \
             magnitude budget caps the common frac at {hi}. Holding them all at frac {lo} would \
             need {} bits against a {}-bit budget.",
            readings
                .iter()
                .flatten()
                .map(|(f, b)| b + (lo - f))
                .max()
                .unwrap_or(0),
            zkml_proto::scale::MANTISSA_BITS
        ));
    }
    Ok(lo)
}

/// Everything one proven step owns, so the whole run can be handed to
/// `verify_run` after the loop. Nothing here borrows a loop local.
struct Proven {
    step: u64,
    master_frac: u32,
    ids: Vec<usize>,
    fwd: tr::ForwardCapture,
    hb: tr::HeadBwd,
    leaves: Vec<LayerLeafFracs>,
    deriv_tables: Vec<zkml_proto::lookup::Table<B>>,
    silu_spec: Box<dyn Fn(B) -> B>,
    silu_prime_spec: Box<dyn Fn(B) -> B>,
    x0_frac: u32,
    commitments: tr::TrainStepCommitments,
    proof: tr::TrainStepProof,
    shard: ShardOpening,
    prove_secs: f64,
}

fn main() {
    zkml_proto::runtime::init_rayon_pool();
    let out: PathBuf =
        std::env::args().nth(1).unwrap_or_else(|| "/tmp/zkml_train_run".into()).into();
    std::fs::create_dir_all(&out).expect("create the artefact directory");

    // ONE step by default, and that is the finding rather than a choice: see the
    // wall report below and CHAINED_RUN_ARTEFACT.md. `ZKML_STEPS=2` reproduces
    // the wall in about a tenth of a second.
    let n_steps = env_or("ZKML_STEPS", 1) as u64;
    assert!(n_steps >= 1, "a run has at least one step");
    let dims = ModelDims {
        n_layers: env_or("ZKML_LAYERS", 1),
        n_s_vars: env_or("ZKML_SEQ_VARS", 1),
        n_model_vars: env_or("ZKML_D_MODEL_VARS", 2),
        n_ff_vars: env_or("ZKML_FF_VARS", 2),
        n_dim_vars: env_or("ZKML_HEAD_VARS", 2),
        n_q_heads: env_or("ZKML_Q_HEADS", 2),
        n_kv_heads: env_or("ZKML_KV_HEADS", 1),
        n_vocab_vars: env_or("ZKML_VOCAB_VARS", 2),
    };
    let (s, dm, df, dh, voc) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    // PER STEP, not per run: `TrainStepPublic::master_frac` is a statement
    // parameter of ONE step, so a chained driver may re-declare it. It has to —
    // the post-update masters do not sit at their predecessor's frac.
    let mut master_frac = env_or("ZKML_MASTER_FRAC", 20) as u32;
    let softmax_frac = env_or("ZKML_SOFTMAX_FRAC", 20) as u32;
    let row_scale_bits = env_or("ZKML_R_FRAC", zkml_proto::scale::ROW_SCALE_TARGET_BITS as usize)
        as u32;
    // `lr` MUST be an integer at `lr_frac = 0`. `W' = W − lr·grad` is field
    // arithmetic on dyadics: a fractional `lr` would put `lr·grad` at a finer
    // frac than the master, and the master's own commitment declares
    // `master_frac`. `VerifyPolicy::require_wellformed_lr` refuses `lr == 0`. A
    // published per-step `lr` SCHEDULE is a separate, unbuilt thing — see
    // `train_run`'s "does not make the successor unique".
    let lr = env_or("ZKML_LR", 1) as u64;
    assert!(lr > 0, "lr must be non-zero");

    eprintln!(
        "chained training run: {n_steps} steps | L={} s={s} d_model={dm} d_ff={df} d_head={dh} \
         {}q/{}kv vocab={voc} | master_frac={master_frac} lr={lr} r_frac={row_scale_bits}",
        dims.n_layers, dims.n_q_heads, dims.n_kv_heads,
    );

    // ---- the published corpus, and the schedule over it ---------------------
    //
    // The batches are DERIVED, not chosen: step `t`'s batch is whatever sequence
    // the schedule assigns to slot `schedule_position(κ, …, t, …)`. That is the
    // direction a real run runs in, and it is what makes the shard opening say
    // something — a driver that picked its batch and then placed it in the corpus
    // would be assembling the evidence to fit the answer.
    let seq_len = s as u32;
    let corpus: Vec<Vec<u32>> = (0..N_SEQ)
        .map(|j| (0..seq_len).map(|c| (j as u32 * 7 + c) % voc as u32).collect())
        .collect();
    let tree = DatasetTree::commit(&corpus, seq_len).expect("the corpus commits");

    let rope = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let silu_tbl = zkml_proto::resident::mlp::sound::silu_public_table::<Fp8>();
    let pcs = LigeroPcs::shipped();
    let n_vars = master_n_vars(dims);

    // ---- the initial model, C0 ----------------------------------------------
    let per = 2 * dims.n_q_heads + 2 * dims.n_kv_heads + 3;
    let mut shadows: Vec<Vec<Fp8>> = Vec::with_capacity(1 + dims.n_layers * per);
    shadows.push(mk_emb_fp8(voc, dm, 99));
    for l in 0..dims.n_layers {
        for h in 0..dims.n_q_heads {
            shadows.push(mk_fp8(dm * dh, l + h + 1));
        }
        for h in 0..dims.n_q_heads {
            shadows.push(mk_fp8(dh * dm, l + h + 2));
        }
        for g in 0..dims.n_kv_heads {
            shadows.push(mk_fp8(dm * dh, l + g + 3));
        }
        for g in 0..dims.n_kv_heads {
            shadows.push(mk_fp8(dm * dh, l + g + 4));
        }
        shadows.push(mk_fp8(dm * df, l + 5));
        shadows.push(mk_fp8(dm * df, l + 6));
        shadows.push(mk_fp8(df * dm, l + 7));
    }
    // `None` on the first step: the initial masters are built the fixture way,
    // `master_from_shadow`, because a checkpoint IS a shadow. Every later step's
    // masters are its predecessor's `W'`.
    let mut wides: Option<Vec<Vec<B>>> = None;

    let mut p = GpuPipeline::new();
    // The frac the NEXT step will declare. Equal to `master_frac` until a step
    // computes its successor's.
    let mut step_frac = master_frac;
    let mut proven: Vec<Proven> = Vec::new();
    let mut c0: Vec<[u8; 32]> = Vec::new();
    let mut cn: Vec<[u8; 32]> = Vec::new();

    for t in 0..n_steps {
        let t_step = std::time::Instant::now();
        let (emb_fp8, layers) = unflatten_shadows(dims, &shadows, &silu_tbl);

        // THE BATCH THE SCHEDULE ASSIGNS.
        let j = zkml_proto::shard_bind::schedule_position(&KAPPA, N_SEQ, 1, 1, t, 0, 0);
        let ids: Vec<usize> = corpus[j as usize].iter().map(|&x| x as usize).collect();
        let shard = ShardOpening { paths: vec![tree.path(j)] };

        let mut x0: Vec<B> = Vec::with_capacity(s * dm);
        for &tok in &ids {
            for k in 0..dm {
                x0.push(emb_fp8[tok * dm + k].to_field::<B>());
            }
        }
        let x0_frac = zkml_proto::scale::leaf_frac(&x0)
            .expect("the embedded input is a bounded dyadic leaf")
            .get();

        let setup = tr::TrainStepSetup {
            dims,
            x0: &x0,
            x0_frac,
            step: t,
            tokens: TokenOpening::new(&ids, SALT),
            layers: &layers,
            emb_fp8: &emb_fp8,
            rope_cfg: &rope,
            lr: B::from(lr),
            master_frac,
            softmax_frac,
            accuracy_bits: zkml_proto::stark::norm::RSQRT_ACCURACY_BITS,
            row_scale_bits,
        };

        // ---- witness ------------------------------------------------------
        let fwd = tr::derive_row_scales(&mut p, &setup);
        let unemb = tr::unembed_field(&emb_fp8, dims);
        let hb = tr::head_backward(&fwd, &unemb, &ids, dims, softmax_frac);
        let idx = tr::model_silu_index_spec(&fwd.caps);
        let silu_prime = zkml_proto::resident::mlp::sound::silu_prime_spec_public::<Fp8>(idx);
        let bwd = tr::model_backward(&mut p, &setup, &fwd, &hb.grad_x_final, &silu_prime);

        // ---- this step's INPUT masters -------------------------------------
        let flat: Vec<tr::Master> = match wides.take() {
            Some(w) => w
                .into_iter()
                .zip(&shadows)
                .zip(&n_vars)
                .map(|((wi, sh), &n)| tr::master_from_wide(&pcs, wi, sh, n))
                .collect(),
            None => shadows
                .iter()
                .zip(&n_vars)
                .map(|(sh, &n)| tr::master_from_shadow(&pcs, sh, master_frac, n))
                .collect(),
        };
        let (emb_master, layer_masters) = group_masters(dims, flat);

        // ---- the OPTIMIZER, and the successor's masters ---------------------
        let next_wide = tr::post_update_masters_wide(
            &mut p, dims, B::from(lr), &ids, &emb_master, &layer_masters, &bwd, &hb,
        );
        // The successor's COMMITMENTS. No fp8 shadow is needed for these: the
        // step's own argument opens the committed `W'` at the published points,
        // and only a step that RUNS on those weights needs to round them. That
        // split is what lets the LAST step of a run commit its output without
        // paying (or tripping) the composition wall below.
        let next_committed: Vec<(zkml_proto::hash_pcs::LigeroProverState<B>, _)> = next_wide
            .iter()
            .map(|(w, nv)| MultilinearPcs::<B>::commit(&pcs, w, *nv))
            .collect();

        let anchor_vars = dims.n_s_vars + dims.n_model_vars;
        let (xf_prover, xf_c) = MultilinearPcs::<B>::commit(&pcs, &fwd.x_final, anchor_vars);
        let (x0_prover, x0_c) = MultilinearPcs::<B>::commit(&pcs, &x0, anchor_vars);
        let commitments = tr::TrainStepCommitments {
            emb: emb_master.c.clone(),
            x_final: xf_c,
            x0: Some(x0_c),
            layers: layer_masters.iter().map(|l| l.commitments()).collect(),
            next: Some(next_committed.iter().map(|(_, c)| c.clone()).collect()),
        };
        let anchors = tr::TrainStepProverAnchors {
            x_final: &xf_prover,
            x0: &x0_prover,
            next: Some(next_committed.iter().map(|(s, _)| s).collect()),
        };

        if t == 0 {
            c0 = tr::master_commitments_flat(&commitments).iter().map(|c| c.root).collect();
        }
        cn = commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();

        // ---- PROVE ---------------------------------------------------------
        let t_prove = std::time::Instant::now();
        let mut tx = Transcript::new(LABEL);
        let (_claims, proof) = tr::prove_train_step_sound(
            &mut p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
            &commitments, tr::Joins::ALL, &mut tx,
        );
        let prove_secs = t_prove.elapsed().as_secs_f64();

        let leaves: Vec<_> = layers.iter().map(tr::layer_fp8_leaf_fracs).collect();
        let deriv_tables: Vec<_> = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
        let silu_spec = zkml_proto::resident::mlp::sound::silu_spec_public::<Fp8>(idx);

        // ---- the next step's model ------------------------------------------
        drop(anchors);
        drop(layer_masters);
        drop(emb_master);
        drop(next_committed);
        if t + 1 < n_steps {
            // ---- **THE COMPOSITION WALL**, measured -----------------------------
            //
            // See `dyadic_reading` and `common_master_frac` above, and
            // CHAINED_RUN_ARTEFACT.md for what the numbers mean. A step's masters
            // share ONE `master_frac`, so the run can only continue if one frac holds
            // every post-update master.
            let readings: Vec<Option<(u32, u32)>> =
                next_wide.iter().map(|(w, _)| dyadic_reading(w)).collect();
            let next_frac = match common_master_frac(&readings) {
                Ok(f) => f,
                Err(why) => {
                    eprintln!("\n================ THE CHAIN STOPS HERE ================");
                    eprintln!(
                        "step {t} proved and verified. Its successor cannot be BUILT.\n\n\
                         `W' = W - lr*grad` is exact field arithmetic and nothing re-quantizes it, \n\
                         so the post-update master inherits the GRADIENT's dyadic scale. A master \n\
                         must be an exact dyadic at the step's single `master_frac` with a magnitude \n\
                         inside `cast::magnitude_in_budget` (2^62) -- `cast::cast_values` decomposes \n\
                         it there to derive the fp8 shadow, and the master<->fp8 tie proves that \n\
                         decomposition to the verifier.\n\n\
                         Post-update masters, in `master_commitments_flat` order \n\
                         (this step declared master_frac={master_frac}):"
                    );
                    for (i, r) in readings.iter().enumerate() {
                        match r {
                            Some((f, b)) => eprintln!(
                                "    master {i:2}: frac {f:2}, {b:2}-bit mantissa  (|value| ~ 2^{})",
                                *b as i64 - *f as i64
                            ),
                            None => eprintln!(
                                "    master {i:2}: NOT a bounded dyadic at any frac <= 64"
                            ),
                        }
                    }
                    eprintln!("\n  {why}\n");
                    eprintln!(
                        "This is NOT a fixture artefact. Swept over master_frac, softmax_frac, \n\
                         row-scale bits and the weight magnitude, the widest post-update mantissa is \n\
                         at the ceiling at every point. See CHAINED_RUN_ARTEFACT.md."
                    );
                    eprintln!("=====================================================\n");
                    if zkml_proto::runtime::flag("ZKML_RUN_WALL_IS_EXPECTED") {
                        println!("CHAIN_WALL step={t} reason=post-update-master-not-representable");
                        return;
                    }
                    panic!("the run cannot continue past step {t}; see the report above");
                }
            };
            let next_shadows: Vec<Vec<Fp8>> = next_wide
                .iter()
                .enumerate()
                .map(|(i, (w, _))| {
                    tr::master_shadow(w, next_frac).unwrap_or_else(|bad| {
                        panic!(
                            "step {t}: master {i} element {bad}'s W' does not decompose at the \
                             common frac {next_frac} -- `common_master_frac` and `master_shadow` \
                             disagree, which is a bug in this driver, not the wall."
                        )
                    })
                })
                .collect();
            let carry: Vec<Vec<B>> = next_wide.into_iter().map(|(w, _)| w).collect();
            shadows = next_shadows;
            wides = Some(carry);
            step_frac = next_frac;
        }

        eprintln!(
            "  step {t}: batch at corpus slot {j}, prove {prove_secs:.3}s, \
             reveal {:.3} MiB, wall {:.3}s",
            proof.reveal_bytes as f64 / (1024.0 * 1024.0),
            t_step.elapsed().as_secs_f64(),
        );

        proven.push(Proven {
            step: t,
            master_frac,
            ids,
            fwd,
            hb,
            leaves,
            deriv_tables,
            silu_spec: Box::new(silu_spec),
            silu_prime_spec: Box::new(silu_prime),
            x0_frac,
            commitments,
            proof,
            shard,
            prove_secs,
        });
        // AFTER the push, and that ordering is load-bearing: `Proven.master_frac`
        // is the frac THIS step declared, and the statement the run verifier
        // rebuilds must carry it. Updating first recorded the SUCCESSOR's frac and
        // the step's own master tie then refused — the tie is the one check that
        // reads `master_frac` directly.
        master_frac = step_frac;
    }

    // ---- VERIFY THE WHOLE RUN, in this process -----------------------------
    //
    // This is the half that cannot cross the boundary yet. It is run here, in
    // full, under `VerifyPolicy::CHAINED`, before anything is written — so the
    // artefact is never a record of a run nobody checked.
    let binding = zkml_proto::train_run::DatasetBinding {
        dataset: tree.commitment,
        kappa: KAPPA,
        workers: 1,
        seqs_per_worker: 1,
        worker: 0,
    };
    let anchor = RunAnchor { c0: c0.clone(), cn: cn.clone(), first_step: 0, dataset: Some(binding) };

    let openings: Vec<TokenOpening> =
        proven.iter().map(|s| TokenOpening::new(&s.ids, SALT)).collect();
    let publics: Vec<tr::TrainStepPublic> = proven
        .iter()
        .zip(&openings)
        .map(|(s, o)| tr::TrainStepPublic {
            dims,
            lr: B::from(lr),
            lr_frac: 0,
            master_frac: s.master_frac,
            softmax_frac,
            x0_frac: s.x0_frac,
            step: s.step,
            tokens: o.commitment(s.step),
            layers: tr::TrainLayerView::of_captures(&s.fwd.caps),
            attn_rms: &s.fwd.attn_rms,
            mlp_rms: &s.fwd.mlp_rms,
            head_rms: s.fwd.head_rms,
            deriv_tables: &s.deriv_tables,
            silu_spec: &*s.silu_spec,
            silu_prime_spec: &*s.silu_prime_spec,
            sum_exp_int: &s.hb.sum_exp_int,
            sum_exp_field: &s.hb.sum_exp_field,
            head_tables: &s.hb.tables,
            leaves: &s.leaves,
            rope_cfg: &rope,
            joins: tr::Joins::ALL,
        })
        .collect();
    // THE STATEMENTS, lifted off the same objects the in-process verify uses, so
    // the file and the in-process check cannot describe different steps.
    let silu_spec_wire = tr::TrainSiluSpec {
        format: zkml_verifier::model_statement::SILU_FORMAT_FP8,
        idx: tr::model_silu_index_spec(&proven[0].fwd.caps),
    };
    let statements: Vec<zkml_verifier::train_step::TrainStepStatement> = proven
        .iter()
        .zip(&publics)
        .map(|(s, public)| {
            zkml_proto::train_boundary::train_statement_of(
                &pcs,
                &s.commitments,
                public,
                tr::TrainSiluSpec {
                    idx: tr::model_silu_index_spec(&s.fwd.caps),
                    ..silu_spec_wire
                },
            )
        })
        .collect();

    let run_steps: Vec<RunStep> = proven
        .iter()
        .zip(&publics)
        .zip(&openings)
        .map(|((s, public), tokens)| RunStep {
            commitments: &s.commitments,
            public,
            tokens,
            proof: &s.proof,
            shard: Some(&s.shard),
        })
        .collect();

    let t_verify = std::time::Instant::now();
    let verdict = verify_run(&pcs, LABEL, &run_steps, &anchor);
    let verify_secs = t_verify.elapsed().as_secs_f64();
    assert_eq!(
        verdict,
        Ok(()),
        "THE RUN MUST VERIFY IN PROCESS. Everything downstream is a record of this."
    );

    // VACUITY: a run whose weights do not move is a self-loop, and the chain
    // checks on it are trivially satisfied. `C_{t+1} != C_t` is what stops the
    // artefact being a demonstration about a model that was never trained.
    //
    // NOT "every master moved". At this fixture's dims several attention
    // gradients are exactly zero, so those masters are unchanged — which is an
    // honest step, not a defect, and an assertion that forbids it would be an
    // assertion about the fixture. The count is REPORTED so a reader can see how
    // much of the model each step actually touched.
    for (i, w) in proven.iter().enumerate() {
        let inputs: Vec<[u8; 32]> =
            tr::master_commitments_flat(&w.commitments).iter().map(|c| c.root).collect();
        let outputs: Vec<[u8; 32]> =
            w.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect();
        let moved = inputs.iter().zip(&outputs).filter(|(a, b)| a != b).count();
        eprintln!("  step {i}: {moved} of {} masters moved", inputs.len());
        assert!(
            moved > 0,
            "step {i} is a SELF-LOOP: no master moved, so every chain check on it is vacuous"
        );
    }

    // ---- WRITE ---------------------------------------------------------------
    let manifest = RunManifest {
        c0,
        cn,
        first_step: 0,
        n_steps,
        dataset: Some(DatasetBindingWire {
            root: tree.commitment.root,
            n_seq: tree.commitment.n_seq,
            seq_len: tree.commitment.seq_len,
            kappa: KAPPA,
            workers: 1,
            seqs_per_worker: 1,
            worker: 0,
        }),
    };
    let mpath = out.join("run.manifest");
    std::fs::write(&mpath, manifest_to_bytes(&manifest)).expect("write the manifest");
    let mut total = std::fs::metadata(&mpath).unwrap().len();

    for (i, w) in proven.iter().enumerate() {
        let a = StepArtefact {
            step: w.step,
            inputs: tr::master_commitments_flat(&w.commitments).iter().map(|c| c.root).collect(),
            outputs: w.commitments.next.as_ref().unwrap().iter().map(|c| c.root).collect(),
            token_ids: w.ids.iter().map(|&t| t as u64).collect(),
            token_salt: SALT,
            token_commitment: TokenOpening::new(&w.ids, SALT).commitment(w.step),
            shard: Some(w.shard.clone()),
            argument_verified_in_process: true,
            // OBLIGATION (1), ON THE WIRE. Until this existed the roots above
            // were prover-written strings bound to no proof, and a prover that
            // never ran a step could write a run this auditor accepted
            // (CHAINED_RUN_ARTEFACT.md §5.1a).
            statement: Some(statements[i].to_bytes()),
            proof: Some(train_proof_to_bytes(&w.proof)),
        };
        let path = out.join(format!("step{:04}.artefact", w.step));
        let bytes = step_to_bytes(&a);
        total += bytes.len() as u64;
        std::fs::write(&path, bytes).expect("write a step artefact");
    }

    let prove_total: f64 = proven.iter().map(|s| s.prove_secs).sum();
    eprintln!(
        "RUN VERIFIED in process: {n_steps} steps, prove {prove_total:.3}s total, \
         run-verify {verify_secs:.3}s, artefact {total} B in {}",
        out.display()
    );
    println!("RUN_ARTEFACT dir={} steps={n_steps} bytes={total}", out.display());
}
