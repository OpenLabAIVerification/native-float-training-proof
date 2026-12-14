//! Bench/gate for the SOUND resident TRAINING step
//! ([`zkml_proto::resident::model::train_sound::prove_train_step_sound`]) — the
//! twin of `resident_sound_inference_bench`, and `TRAIN_PORT_PLAN.md`'s
//! increment I1.
//!
//! # Why this file exists — seam 46, in one sentence
//!
//! **Before it, no bench, binary or script anywhere drove
//! `prove_train_step_sound`.** `grep` over `examples/`, `scripts/` and `src/`
//! returned the `pub mod` line and a doc mention. Its only caller was its own
//! `#[cfg(test)]` module, at `s=2, d_model=4, d_ff=4, vocab=4, L≤3`.
//!
//! Everything the repo could say about resident training cost therefore came
//! from `resident::model::faithful` / `resident::spine::whole_model` / `resident::spine::backward`,
//! which are TIMING HARNESSES: they draw every Fiat–Shamir point from a
//! bench-seeded LCG, use a fresh `Transcript` per claim, commit nothing, and drop
//! every SGD result on the floor. So the number that was measured was not the
//! number that was sound, and the two differ by the master commits, the master
//! opens, the master↔fp8 cast tie, and every reduction in `resident/reduce.rs`
//! that the proxy never runs.
//!
//! This bench measures the SOUND path. It is the only resident-training harness
//! in the tree whose output is a proof a verifier accepted.
//!
//! # What it refuses
//!
//! **`ZKML_TIMING_ONLY` is refused, early and loudly.** `prove_train_step_sound`
//! asserts on it three frames down (`"every O(2ⁿ) mirror would be an empty
//! placeholder"`); the bench says so at the top instead, because the point of
//! this harness is that it is not a timing proxy and a harness that has to be
//! read to know that is a harness that will be quoted wrongly.
//!
//! # Dims
//!
//! Same env knobs as every other resident bench:
//!   ZKML_LAYERS ZKML_SEQ_VARS ZKML_D_MODEL_VARS ZKML_D_FF_VARS
//!   ZKML_HEAD_VARS ZKML_Q_HEADS ZKML_KV_HEADS ZKML_VOCAB_VARS
//! The defaults are the whole-model gate's own fixture shape, so the default run
//! is a second anywhere.
//!
//! # `ZKML_R_FRAC` means the same thing here as on the inference bench
//!
//! …which is NOT the thing its name suggests, on either. It is the number of
//! SIGNIFICANT BITS every RMSNorm row scale must keep
//! (`scale::row_scale_frac`'s `target_bits`); each site's exponent is then
//! derived from it. Pinning one exponent everywhere is wall #4, and the training
//! path never had wall #4 precisely because it always derived per site — from the
//! hard-coded `scale::ROW_SCALE_TARGET_BITS`. `TrainStepSetup::row_scale_bits`
//! makes that a parameter so a real-checkpoint run can sweep it, and this knob
//! sets it. The DEFAULT is `ROW_SCALE_TARGET_BITS`, i.e. exactly what the gate
//! runs.
//!
//! Unlike the inference twin, the row scale here is **certified**, not public:
//! `rms_site` runs the real `prove_rsqrt_approx`/`check_rsqrt_approx` pair and
//! the verifier re-derives the forward's scale from that certificate. So this
//! knob moves a CERTIFIED quantity, and moving it moves the whole forward — which
//! is what makes the FINGERPRINT a live gate on it.
//!
//! # `ZKML_LLAMA_ZKLL` — and the wall #5a seam that gates it
//!
//! The real-width run takes an existing historical checkpoint. Its original
//! exporter is preserved at `full_zkp_training@5a96b5bc:cpu/python/export_llama.py`.
//! The pinned CPU training quickstart prepares separate private inputs.
//!
//! The real checkpoint loads, but the training composition pins
//! `scale::WeightScales::NONE` (`resident::model::train_sound::run_one_layer`) and
//! `head_backward` states `s_w = 0` outright: on the resident TRAINING path the
//! fp8 shadow's field image IS the operand, because the master↔fp8 tie is a
//! round-trip of `cast_values::<B, Fp8>(master, master_frac)` and `code·2^-s` is
//! not on the fp8 grid for `s ≠ 0`. Wall #5a is ported to inference and NOT to
//! training. Rather than run a `2^8`–`2^12`-too-large model and print a headline,
//! this bench REFUSES a checkpoint with a non-zero export scale and names the
//! seam. That refusal is a finding, not a limitation of the bench.
//!
//! # Adversarial knobs (the I1 gate arms — see `scripts/sound_train_bench_gate.sh`)
//!
//! * `ZKML_BENCH_TAMPER_WPRIME=<i>` — add 1 to the published post-update weight
//!   value `wprime_ats[i]` after proving. The verifier must reject, so the
//!   bench's own `assert!(verified)` must FIRE. A bench whose assertion cannot be
//!   made to fire is not asserting anything.
//! * `ZKML_BENCH_JOINS=no_chain` — prove AND verify under `Joins::NO_CHAIN`.
//!   Since `TRAIN_PORT_PLAN.md` I3 the verifier refuses anything but
//!   `Joins::ALL`, so this must also fail. Both knobs exist so the gate is
//!   executable rather than argued.

use std::time::Instant;

use ark_ff::PrimeField;

use zkml_proto::bf16::Bf16;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::goldilocks::Goldilocks2 as E;
use zkml_proto::gpu_pipeline::GpuPipeline;
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::model::forward::ModelDims;
use zkml_proto::resident::model::train_sound as tr;
use zkml_proto::rope::RopeConfig;
use zkml_proto::transcript::Transcript;

const LABEL: &[u8] = b"resident-sound-train-bench";

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The SYNTHETIC fixture's weight law, copied from the whole-model gate's
/// `mk_fp8` — and the reason it is powers of two is load-bearing, not laziness:
/// a non-dyadic-power weight multiplies the activation's dyadic frac up at every
/// layer, one near-cancelling sum then produces a value with a ~40-bit frac, and
/// no RMSNorm certificate can carry that. See `activation_frac`.
///
/// WHAT THE ORIGINAL LAW GOT WRONG AT REAL WIDTH (found on the first real-dims
/// run, 2026-08-05). Every weight was POSITIVE and ~`2^-4`, so a `d_model`-wide
/// projection summed 2048 same-sign products: a `~192x` gain per matmul, twice
/// per block. By the post-attention RMSNorm the residual stream sat at
/// `32256` with `in_frac = 0`, and `rms_site` panicked —
///
///     no r_frac in 0..=45 makes the rsqrt certificate accept this RMSNorm site
///
/// — because `r^2*s` at `s ~ 1.04e9` needs more bits than the dyadic budget has.
/// That is the DYADIC REPRESENTATION WALL, reached by a fixture artefact rather
/// than by anything a real checkpoint would do: real Llama residuals are O(1).
///
/// THE FIX, which keeps every property the doc comment above is protecting: hold
/// the magnitude at a single power of two and vary only the SIGN. The product's
/// dyadic frac is then exactly `in_frac + W_EXP` — no frac growth beyond the
/// fixed per-matmul step, cancellation shrinks the MAGNITUDE and never refines
/// the grid — while the sum over `K` terms grows as `sqrt(K)*2^W_EXP` instead of
/// `K*2^W_EXP`. At `W_EXP = -5` and `K = 2048` that is `1.41x` per matmul rather
/// than `192x`, so the residual stream stays O(1) the way a real one does.
///
/// `ZKML_FIXTURE_W_EXP` overrides the exponent (`-4` with `ZKML_FIXTURE_UNSIGNED`
/// restores the old law exactly, for anyone reproducing the panic).
fn fixture_w_exp() -> i32 {
    std::env::var("ZKML_FIXTURE_W_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(-5)
}

fn fixture_unsigned() -> bool {
    zkml_proto::runtime::flag("ZKML_FIXTURE_UNSIGNED")
}

fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    if fixture_unsigned() {
        let e = fixture_w_exp();
        return (0..n)
            .map(|i| Fp8::quantize(2f64.powi(e) * 2f64.powi(((i + seed) % 2) as i32)))
            .collect();
    }
    let mag = 2f64.powi(fixture_w_exp());
    (0..n)
        .map(|i| {
            // A cheap deterministic sign. NOT `i % 2`: a projection sums over a
            // contiguous index range, so an alternating sign would cancel the
            // sum to exactly zero and the fixture would prove a dead model.
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let neg = ((h >> 33) & 1) == 1;
            Fp8::quantize(if neg { -mag } else { mag })
        })
        .collect()
}

/// The tied embedding's shadow. Distinct from [`mk_fp8`] because `mk_fp8`'s value
/// depends on `i % 2`, so every row of a `dm`-wide matrix with `dm` even gets the
/// identical pattern — the rows would all be equal and `gather(E, ids)` would not
/// depend on `ids` at all.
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

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn env_f64(k: &str) -> Option<f64> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

/// Everything the run depends on, read from the environment ONCE.
///
/// Split out of `main` so that [`run`] is callable from a `#[test]` with no
/// environment at all. That is not cosmetic: this bench must be covered by
/// `cargo test`, and a harness whose only entry point reads process-global env
/// cannot be driven from a test that runs beside others.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub dims: ModelDims,
    pub joins_no_chain: bool,
    pub row_scale_bits: u32,
    pub zkll: Option<String>,
    pub master_frac: u32,
    pub lr: u64,
    pub softmax_frac: u32,
    pub lazy_mirror: bool,
    pub tamper_wprime: Option<usize>,
    pub batch_reveal_probe: bool,
    pub profile: bool,
    /// `ZKML_NATIVE_MS`: an FP8-native step time MEASURED AT THIS EXACT CONFIG.
    pub native_ms: Option<f64>,
    /// `ZKML_NATIVE_BF16_MS`: the BF16 co-report, likewise config-matched.
    pub native_bf16_ms: Option<f64>,
    /// `ZKML_MEM_BUDGET_GIB`: override the detected cgroup ceiling.
    pub mem_budget_gib: Option<f64>,
    /// `ZKML_SKIP_PREFLIGHT`: prove anyway after a refusal. Do not set this on a
    /// box unless you want the OOM killer to be your error message.
    pub skip_preflight: bool,
}

impl Cfg {
    /// The DEFAULT FIXTURE SHAPE — the tiny dims the module's own lib tests use,
    /// and what the 5-arm gate pins. A second anywhere.
    pub fn tiny() -> Self {
        Cfg {
            dims: ModelDims {
                n_layers: 1,
                n_s_vars: 1,
                n_model_vars: 2,
                n_ff_vars: 2,
                n_dim_vars: 2,
                n_q_heads: 2,
                n_kv_heads: 1,
                n_vocab_vars: 2,
            },
            joins_no_chain: false,
            row_scale_bits: zkml_proto::scale::ROW_SCALE_TARGET_BITS,
            zkll: None,
            master_frac: 20,
            lr: 7,
            softmax_frac: 20,
            lazy_mirror: false,
            tamper_wprime: None,
            batch_reveal_probe: false,
            profile: false,
            native_ms: None,
            native_bf16_ms: None,
            mem_budget_gib: None,
            skip_preflight: false,
        }
    }

    pub fn from_env() -> Self {
        let d = Cfg::tiny();
        Cfg {
            dims: ModelDims {
                n_layers: env_usize("ZKML_LAYERS", d.dims.n_layers),
                n_s_vars: env_usize("ZKML_SEQ_VARS", d.dims.n_s_vars),
                n_model_vars: env_usize("ZKML_D_MODEL_VARS", d.dims.n_model_vars),
                n_ff_vars: env_usize("ZKML_D_FF_VARS", d.dims.n_ff_vars),
                n_dim_vars: env_usize("ZKML_HEAD_VARS", d.dims.n_dim_vars),
                n_q_heads: env_usize("ZKML_Q_HEADS", d.dims.n_q_heads),
                n_kv_heads: env_usize("ZKML_KV_HEADS", d.dims.n_kv_heads),
                n_vocab_vars: env_usize("ZKML_VOCAB_VARS", d.dims.n_vocab_vars),
            },
            joins_no_chain: match std::env::var("ZKML_BENCH_JOINS").as_deref() {
                Ok("no_chain") => true,
                Ok(other) => panic!("ZKML_BENCH_JOINS: unknown mode {other:?} (only `no_chain`)"),
                Err(_) => false,
            },
            row_scale_bits: env_usize("ZKML_R_FRAC", d.row_scale_bits as usize) as u32,
            zkll: std::env::var("ZKML_LLAMA_ZKLL").ok().map(|p| {
                assert!(
                    !p.trim().is_empty(),
                    "ZKML_LLAMA_ZKLL is set but EMPTY. That is never an intent: it would have \
                     run the SYNTHETIC FIXTURE while the session believed it was the real \
                     checkpoint."
                );
                p
            }),
            master_frac: env_usize("ZKML_MASTER_FRAC", d.master_frac as usize) as u32,
            lr: env_usize("ZKML_LR", d.lr as usize) as u64,
            softmax_frac: env_usize("ZKML_SOFTMAX_FRAC", d.softmax_frac as usize) as u32,
            lazy_mirror: zkml_proto::runtime::flag("ZKML_LAZY_MIRROR"),
            tamper_wprime: std::env::var("ZKML_BENCH_TAMPER_WPRIME")
                .ok()
                .map(|v| v.parse().expect("ZKML_BENCH_TAMPER_WPRIME: an index")),
            batch_reveal_probe: zkml_proto::runtime::flag("ZKML_BATCH_REVEAL_PROBE"),
            profile: zkml_proto::runtime::flag("ZKML_PROFILE"),
            native_ms: env_f64("ZKML_NATIVE_MS"),
            native_bf16_ms: env_f64("ZKML_NATIVE_BF16_MS"),
            mem_budget_gib: env_f64("ZKML_MEM_BUDGET_GIB"),
            skip_preflight: zkml_proto::runtime::flag("ZKML_SKIP_PREFLIGHT"),
        }
    }
}

/// What the run OBSERVED. Returned so the `#[test]` gate asserts on a value
/// rather than scraping stdout.
#[derive(Clone, Debug)]
pub struct Report {
    pub verified: bool,
    pub wall: std::time::Duration,
    pub commit: std::time::Duration,
    pub witness: std::time::Duration,
    pub prove: std::time::Duration,
    pub verify: std::time::Duration,
    /// MEASURED: `part_bytes` summed over every master-tie `CastProof` the step
    /// actually emitted.
    pub tie_bytes_measured: usize,
    /// DERIVED: the prover's own counter, `#records x cast::REVEAL_RECORD_LEN`.
    pub tie_bytes_declared: usize,
    /// MEASURED: revealed cast records across the master ties.
    pub tie_records: usize,
    pub reveal_bytes_declared: usize,
    pub peak_rss: Option<u64>,
}

fn main() {
    zkml_proto::runtime::init_rayon_pool();

    // ---- the refusal, FIRST -------------------------------------------------
    if zkml_proto::runtime::flag("ZKML_TIMING_ONLY") {
        panic!(
            "ZKML_TIMING_ONLY is REFUSED by this bench.\n\
             \n\
             The sound resident training step cannot run under it — every O(2ⁿ) host mirror \
             would be an empty placeholder, so the reveal-based sub-arguments would prove \
             statements about all-zero tensors (`prove_train_step_sound` asserts this three \
             frames down). This harness exists BECAUSE every other resident-training number \
             in the tree comes from a timing proxy; letting it accept the timing flag would \
             defeat the whole point of it. Run `resident_faithful_model_bench` if a timing \
             proxy is what you want, and label the number as one."
        );
    }

    let cfg = Cfg::from_env();
    let r = run(&cfg);
    // `[CAST-CENSUS]` (ZKML_CAST_CENSUS=1): the per-site CLAMP census over the
    // whole SOUND SGD step — forward AND backward. TRAIN_PORT_PLAN R2, and the
    // saturation input FUSED_CAST_COSTING §3.4 / §9 item 2 calls decisive.
    if zkml_proto::cast_census::enabled() {
        zkml_proto::cast_census::dump("sound resident whole-model SGD step");
    }
    assert!(r.verified, "the sound resident TRAINING step MUST verify");
}

pub fn run(cfg: &Cfg) -> Report {
    // THE REFUSAL BELONGS TO THE HARNESS, NOT THE BINARY.
    //
    // `main` checks this too, and used to be the ONLY place that did — which
    // made the refusal a property of the executable rather than of the prover
    // harness. Every `#[test]` and every future in-process caller of `run`
    // bypassed it. A safety check that the tests do not run is a safety check
    // that will not hold.
    assert!(
        !zkml_proto::runtime::flag("ZKML_TIMING_ONLY"),
        "ZKML_TIMING_ONLY is REFUSED: the sound training step cannot run under it (every \
         O(2^n) host mirror would be an empty placeholder). See main()'s message."
    );
    let t_wall = Instant::now();
    let dims = cfg.dims;
    let (s, dm, df, dh, voc) = (dims.s(), dims.dm(), dims.df(), dims.dh(), dims.vocab());
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (ns, nm, nd, nff, nv) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars, dims.n_vocab_vars);

    if cfg.profile {
        zkml_proto::profile::set_enabled(true);
        zkml_proto::profile::reset();
    }

    // The join policy is a PUBLIC protocol parameter shared by prover and
    // verifier. `Joins::ALL` is the protocol; the knob exists only so the gate can
    // execute the "presented as a full proof" arm, and since I3 the verifier
    // refuses it.
    let joins = if cfg.joins_no_chain {
        eprintln!(
            "[ADVERSARIAL ARM] ZKML_BENCH_JOINS=no_chain — proving and verifying under \
             Joins::NO_CHAIN. The verifier MUST refuse this (TRAIN_PORT_PLAN I3), so this \
             run is expected to fail its own assertion."
        );
        tr::Joins::NO_CHAIN
    } else {
        tr::Joins::ALL
    };

    let row_scale_bits = cfg.row_scale_bits;

    // ---- MEMORY PREFLIGHT, before anything large is allocated ---------------
    preflight_memory(cfg, &dims);

    eprintln!(
        "SOUND resident TRAINING step: L={} s={s} d_model={dm} d_ff={df} d_head={dh} \
         {nq}q/{nkv}kv vocab={voc} | row_scale_bits={row_scale_bits} joins={}",
        dims.n_layers,
        if joins.is_all() { "ALL" } else { "NOT-ALL (adversarial arm)" },
    );

    // ---- the checkpoint, when asked for -------------------------------------
    //
    // MODE IS A HEADLINE PARAMETER (the inference twin's rule, and the reason it
    // has that rule): an empty or leftover export in a box session's shell
    // silently changing which model the headline describes nearly corrupted one.
    let zkll = cfg.zkll.clone();
    eprintln!(
        "\n\
         ================================================================\n\
         ==  MODE: {}\n\
         ================================================================",
        match &zkll {
            Some(p) => format!("REAL CHECKPOINT  ({p})"),
            None => format!(
                "SYNTHETIC FIXTURE — NOT the real checkpoint\n\
                 ==  weight law: {} 2^{} (variance-preserving: the sum over K grows \\sqrt(K), not K)",
                if fixture_unsigned() { "all-positive" } else { "signed" },
                fixture_w_exp(),
            ),
        }
    );
    let model = zkll.map(|p| {
        eprintln!("loading real checkpoint {p} ...");
        let t = Instant::now();
        let m = zkml_proto::stark::weights::load_file(&p).expect("read the .zkll");
        eprintln!(
            "  loaded in {:.1}s: {} layers, d_model {}, d_ff {}, vocab {}, {}q/{}kv",
            t.elapsed().as_secs_f64(),
            m.layers.len(),
            1usize << m.n_model_vars,
            1usize << m.n_ff_vars,
            1usize << m.n_vocab_vars,
            m.n_q_heads,
            m.n_kv_heads,
        );
        m
    });
    if let Some(m) = &model {
        assert_eq!(dm, 1usize << m.n_model_vars, "ZKML_D_MODEL_VARS must match the checkpoint");
        assert_eq!(df, 1usize << m.n_ff_vars, "ZKML_D_FF_VARS must match the checkpoint");
        assert!(nq <= m.n_q_heads && nkv <= m.n_kv_heads, "head slice");
        assert!(voc <= 1usize << m.n_vocab_vars, "vocab slice");
        // WALL #5a IS NOT PORTED TO TRAINING. See the module header.
        let mut nz: Vec<String> = Vec::new();
        if m.s_unemb != 0 {
            nz.push(format!("s_unemb={}", m.s_unemb));
        }
        for (li, l) in m.layers.iter().enumerate().take(dims.n_layers) {
            for (name, v) in [
                ("s_wq", l.s_wq), ("s_wk", l.s_wk), ("s_wv", l.s_wv), ("s_wo", l.s_wo),
                ("s_gate", l.s_gate), ("s_up", l.s_up), ("s_down", l.s_down),
            ] {
                if v != 0 {
                    nz.push(format!("layer{li}.{name}={v}"));
                }
            }
        }
        assert!(
            nz.is_empty(),
            "WALL #5a IS NOT PORTED TO THE TRAINING PATH, and this checkpoint needs it.\n\
             \n\
             Non-zero per-tensor export scales: {}\n\
             \n\
             The exporter stores `fp8(w_real·2^s)`. The INFERENCE path descales with \
             `scale::scaled_weight_field` (`resident::model::sound::layer_field_weights`, \
             `layer_leaf_fracs`); the TRAINING path pins `scale::WeightScales::NONE` in \
             `resident::model::train_sound::run_one_layer` and `head_backward` states `s_w = 0` \
             outright — because the master↔fp8 tie is a round-trip of \
             `cast_values::<B, Fp8>(master, master_frac)` and `code·2^-s` is not on the fp8 \
             grid for `s != 0`. Running anyway would prove a model `2^8`-`2^12` too large at \
             every projection, correctly. This is a real seam for the wave-7 real-dims run, \
             not a bench limitation.",
            nz.join(", ")
        );
    }

    // ---- the tied embedding, the token ids, and x0 --------------------------
    //
    // `x0` IS the gather. `Joins::embed_gather` reduces the forward chain's `x0`
    // claim through `x0 = onehotᵀ·E_fp8`, so a bench whose `x0` is an arbitrary
    // vector would not verify — and, before that join existed, would have
    // verified while proving nothing about the embedding.
    let emb_fp8: Vec<Fp8> = match &model {
        Some(m) => {
            // TIED: `E` is the unembedding transposed. Taking it from `w_unemb`
            // (fp8, `dm × Vocab`) rather than from `tok_emb` (bf16) is what makes
            // the tie the checkpoint's own tie instead of a requantization of a
            // different tensor.
            let real_voc = 1usize << m.n_vocab_vars;
            (0..voc)
                .flat_map(|v| (0..dm).map(move |c| (c, v)))
                .map(|(c, v)| m.w_unemb[c * real_voc + v])
                .collect()
        }
        None => mk_emb_fp8(voc, dm, 99),
    };
    assert_eq!(emb_fp8.len(), voc * dm, "tied embedding shape (Vocab x dm)");
    let ids: Vec<usize> = match &model {
        Some(m) => (0..s).map(|i| m.tokens.get(i).copied().unwrap_or(1) % voc).collect(),
        None => (0..s).map(|i| (i * 3 + 1) % voc).collect(),
    };
    let mut x0: Vec<B> = Vec::with_capacity(s * dm);
    for &tok in &ids {
        for j in 0..dm {
            x0.push(emb_fp8[tok * dm + j].to_field::<B>());
        }
    }
    let x0_frac = zkml_proto::scale::leaf_frac(&x0)
        .expect("the embedded input is a bounded dyadic leaf")
        .get();

    // ---- the layers ---------------------------------------------------------
    // The fp8 SiLU table is §2.2's first lever and is REQUIRED at real width (the
    // bf16 table needs 63 bits against 62). Same choice the inference bench makes,
    // same reason. The SYNTHETIC branch used to take `mk_table` — a hash-derived
    // array that is not a nonlinearity anybody defined — which made the verifier's
    // `silu_spec` a statement about the bench's own data (finding #3). One public
    // table on both branches; a synthetic WEIGHT is private committed data, a
    // synthetic NONLINEARITY is a public constant with a closed form.
    let silu_tbl = zkml_proto::resident::mlp::sound::silu_public_table::<Fp8>();
    let layers: Vec<tr::LayerFp8> = (0..dims.n_layers)
        .map(|li| match &model {
            Some(m) => {
                let l = &m.layers[li % m.layers.len()];
                tr::LayerFp8 {
                    wq: (0..nq).map(|h| l.wq[h].clone()).collect(),
                    wo: (0..nq).map(|h| l.wo[h].clone()).collect(),
                    wk: (0..nkv).map(|g| l.wk[g].clone()).collect(),
                    wv: (0..nkv).map(|g| l.wv[g].clone()).collect(),
                    wgate: l.w_gate.clone(),
                    wup: l.w_up.clone(),
                    wdown: l.w_down.clone(),
                    silu_table: silu_tbl.clone(),
                }
            }
            None => tr::LayerFp8 {
                wq: (0..nq).map(|h| mk_fp8(dm * dh, li + h + 1)).collect(),
                wo: (0..nq).map(|h| mk_fp8(dh * dm, li + h + 2)).collect(),
                wk: (0..nkv).map(|g| mk_fp8(dm * dh, li + g + 3)).collect(),
                wv: (0..nkv).map(|g| mk_fp8(dm * dh, li + g + 4)).collect(),
                wgate: mk_fp8(dm * df, li + 5),
                wup: mk_fp8(dm * df, li + 6),
                wdown: mk_fp8(df * dm, li + 7),
                silu_table: silu_tbl.clone(),
            },
        })
        .collect();

    let rope = RopeConfig::llama(ns, nd, 0);
    let master_frac = cfg.master_frac;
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
        lr: B::from(cfg.lr),
        master_frac,
        softmax_frac: cfg.softmax_frac,
        // `0` is refused by `reduce::check_rsqrt_approx` clause (4a): the band is
        // one-sided there. `rms_site` searches `r_frac`, so this costs liveness
        // nothing. THE QUOTED WHOLE-MODEL TRAINING NUMBERS COME FROM THIS BENCH.
        accuracy_bits: zkml_proto::stark::norm::RSQRT_ACCURACY_BITS,
        row_scale_bits,
    };
    eprintln!("x0_frac={x0_frac} master_frac={master_frac} lr={:?}", setup.lr);

    // ---- WITNESS: the forward that gets proven is the forward that ships ----
    let mut p = GpuPipeline::new();
    // I6 / seam 21: the SOUND no-oracle mode. `set_lazy_mirror` had exactly ONE
    // non-test caller in the tree before this — `resident::model::sound`
    // (inference) — so the sound TRAINING step always paid the full CPU-mirror
    // oracle and there was no device-only sound training measurement anywhere.
    //
    // It is a pure COST switch, not a timing stub: the values are COMPUTED either
    // way and the prover materializes exactly the ones a reveal argument or a
    // data-dependent frac needs. `lazy_mirror_is_a_pure_cost_switch_on_the_sound
    // _training_step` asserts the two arms produce the same claims at the same
    // squeezed points. On a GPU-free build the ops fall through to the mirror, so
    // the win only appears under `cuda_kernels`.
    let lazy = cfg.lazy_mirror;
    p.set_lazy_mirror(lazy);
    eprintln!("lazy_mirror={lazy}");
    // PER-PHASE KEYED ACCOUNTING. `leaf_sum` is cumulative, so each phase's keyed
    // time is a difference. Without this the residue is one number for the whole
    // run and says nothing about WHICH phase is uninstrumented — which is the only
    // question it needs to answer.
    let keyed = || zkml_proto::profile::leaf_sum(zkml_proto::profile::TRAIN_LEAF_PREFIXES).0;
    // PER-PHASE APPORTIONMENT snapshots, taken at exactly the same five
    // boundaries as `keyed`. The whole-step roof mixes in `verify` and
    // `setup.commit`, which no resident-prover redesign touches; the headline
    // is prove-only, so the per-phase split is the one the roadmap turns on.
    let ap_snap = zkml_proto::gpu_dispatch::leaf_seconds;
    // PER-PHASE MEMORY, at the SAME five boundaries as `keyed` and `ap_snap`.
    //
    // A single peak-RSS figure at the end says the run needed N GiB and nothing
    // else. It cannot say which phase demanded it, whether the memory was still
    // held afterwards, or whether it was a transient inside one loop — and those
    // three have three different fixes. `(VmRSS, VmHWM)` sampled at each
    // boundary says all of it: VmRSS is what the phase HANDED ON, and a VmHWM
    // that rose while VmRSS did not is a transient the phase allocated and
    // freed. Both are two `/proc/self/status` reads; they cost nothing and they
    // cannot perturb what they measure.
    let mem_snap = || {
        (
            zkml_proto::profile::rss_bytes().unwrap_or(0),
            zkml_proto::profile::peak_rss_bytes().unwrap_or(0),
        )
    };
    let mut mem_marks: Vec<(&'static str, u64, u64)> = Vec::new();
    let l_start = ap_snap();
    let k_start = keyed();
    // PER-PHASE LEAF APPORTIONMENT, at the SAME five boundaries again. `keyed`
    // says how MUCH of a phase is instrumented; this says WHICH LEAVES it is.
    // The inference bench has had it since `f741efe` and it is what found
    // `hst.leaf_fracs` at 36.7% of inference PROVE; the training bench never had
    // it, so no training leaf table existed. Free unless `ZKML_PROFILE=1`.
    zkml_proto::profile::phase_mark("phase.start");
    {
        let (r, h) = mem_snap();
        mem_marks.push(("fixture (before witness.fwd)", r, h));
    }
    // THE RESIDENCY CENSUS STARTS HERE — after the fixture, before the first
    // resident op, so the counts describe the STEP and not the harness.
    //
    // `ZKML_LAZY_MIRROR=1` is NOT a residency switch and never was: it is the
    // no-oracle COST switch (`GpuPipeline::skip_{witness,crypto}_oracle`).
    // Device backing is unconditional under `cuda_kernels`
    // (`gpu_pipeline.rs::{back_base, back_ext}`), and every dispatch beneath it
    // is an `if let Some(..) { return .. }` over a device handle with a SILENT
    // CPU fall-through. Before this census a run could take the CPU path at
    // EVERY site — because the handle was absent, or because every kernel
    // launch failed — and print output identical to a fully resident one. That
    // is what a flat-0% `nvidia-smi` trace could not distinguish. See
    // `src/gpu_dispatch.rs`.
    zkml_proto::gpu_dispatch::reset();
    // PHASE REGIONS: the outer frame of the residue attribution. A region is not
    // a profile key — it is never summed into `keyed` — so it can only re-LABEL
    // residue, never manufacture keyed time. The prover pushes `prv.*` regions
    // inside `ph.PROVE`; innermost wins, so the `ph.*` row of the report is the
    // residue of that phase that no finer region claimed.
    let rg_fwd = zkml_proto::profile::region("ph.witness.fwd");
    let t_fwd = Instant::now();
    let fwd = tr::derive_row_scales(&mut p, &setup);
    let el_fwd = t_fwd.elapsed();
    drop(rg_fwd);
    let l_fwd = ap_snap();
    zkml_proto::profile::phase_mark("witness.fwd");
    let k_fwd = keyed();
    {
        let (r, h) = mem_snap();
        mem_marks.push(("witness.fwd", r, h));
    }

    let rg_bwd = zkml_proto::profile::region("ph.witness.bwd");
    let t_bwd = Instant::now();
    let unemb = tr::unembed_field(setup.emb_fp8, dims);
    let hb = tr::head_backward(&fwd, &unemb, &ids, dims, setup.softmax_frac);
    // THE SiLU DERIVATIVE the backward gathers through — the PUBLIC one.
    //
    // This used to be `|v| v + v + B::from(5u64)`, and the identical closure was
    // handed to `pubp.silu_prime_spec`, so `check_table_spec` compared the
    // prover's table against the prover's own code: `VERIFIER_BOUNDARY.md`
    // finding #3, and `resident::mlp::sound::silu_table_for`'s own doc says what
    // that is worth. `silu_prime_spec_public::<Fp8>` is a DEFINITION —
    // `Fp8(silu'(fp8_of_rank(i)))` over the same 256 bins and the same
    // `silu_index` binning as the forward table — so the check has content.
    //
    // The index spec is a function of the FORWARD, so it has to be read after
    // `derive_row_scales`; it is the same value the verifier's `silu_spec` uses,
    // and both of its components are recomputed by EQUALITY rows in
    // `validate_train_exponents` (`mlp.normed`, `mlp.normed_op`, `mlp.gate`)
    // before either spec is consulted.
    let idx = tr::model_silu_index_spec(&fwd.caps);
    let silu_prime = zkml_proto::resident::mlp::sound::silu_prime_spec_public::<Fp8>(idx);
    let bwd = tr::model_backward(&mut p, &setup, &fwd, &hb.grad_x_final, &silu_prime);
    let el_bwd = t_bwd.elapsed();
    drop(rg_bwd);
    let l_bwd = ap_snap();
    zkml_proto::profile::phase_mark("witness.bwd");
    {
        let (r, h) = mem_snap();
        mem_marks.push(("witness.bwd", r, h));
    }
    let k_bwd = keyed();

    // ---- COMMIT: every master, plus the two activation anchors --------------
    //
    // For INFERENCE the weight commit amortizes over the whole model's life. For
    // TRAINING it is re-paid EVERY STEP (the masters move), which is why it is
    // reported as its own bucket and must never be folded into the prove headline.
    let pcs = LigeroPcs::shipped();
    let rg_commit = zkml_proto::profile::region("ph.setup.commit");
    let t_commit = Instant::now();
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
    let el_commit = t_commit.elapsed();
    drop(rg_commit);
    let l_commit = ap_snap();
    zkml_proto::profile::phase_mark("setup.commit");
    {
        let (r, h) = mem_snap();
        mem_marks.push(("setup.commit", r, h));
    }
    let k_commit = keyed();

    let commitments = tr::TrainStepCommitments {
        emb: emb_master.c.clone(),
        x_final: xf_c,
        x0: joins.chain.then(|| x0_c.clone()),
        layers: layer_masters.iter().map(|l| l.commitments()).collect(),
        // UNCHAINED: this harness proves ONE step, so there is no successor to bind.
        next: None,
    };
    let anchors = tr::TrainStepProverAnchors { x_final: &xf_prover, x0: &x0_prover, next: None };

    // ---- PROVE --------------------------------------------------------------
    let rg_prove = zkml_proto::profile::region("ph.PROVE");
    let t_prove = Instant::now();
    let mut t = Transcript::new(LABEL);
    let (claims, mut proof) = tr::prove_train_step_sound(
        &mut p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
        &commitments, joins, &mut t,
    );
    let el_prove = t_prove.elapsed();
    drop(rg_prove);
    let l_prove = ap_snap();
    zkml_proto::profile::phase_mark("PROVE");
    {
        let (r, h) = mem_snap();
        mem_marks.push(("PROVE", r, h));
    }
    let k_prove = keyed();

    // ---- the ADVERSARIAL arm: a mutated post-update weight value ------------
    //
    // `wprime_ats[i]` is a PUBLISHED scalar — "this is what the weight became".
    // Mutating it after the fact re-randomises every challenge downstream, which
    // is a weaker attack than the in-prover forgeries the module's own gates run;
    // it is here so the BENCH's assertion is demonstrably live, not to stand in
    // for those.
    if let Some(i) = cfg.tamper_wprime {
        eprintln!(
            "[ADVERSARIAL ARM] ZKML_BENCH_TAMPER_WPRIME={i} — publishing a different \
             post-update weight value. The verifier MUST reject, so this run is expected to \
             fail its own assertion."
        );
        proof.wprime_ats[i] += E::new(B::from(1u64), B::from(0u64));
    }

    // ---- VERIFY -------------------------------------------------------------
    let leaves: Vec<_> = layers.iter().map(tr::layer_fp8_leaf_fracs).collect();
    let deriv_tables: Vec<_> = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
    // The FORWARD spec, likewise a definition rather than the bench's own array:
    // `silu_tbl` is `silu_public_table::<Fp8>()` on both branches now, so this is
    // `silu_spec_public::<Fp8>(idx)` with the table already in hand.
    let silu_spec = zkml_proto::resident::mlp::sound::silu_spec_public::<Fp8>(idx);
    let pubp = tr::TrainStepPublic {
        dims,
        lr: setup.lr,
        // The bench's `lr` is an INTEGER, so frac 0. `VerifyPolicy` refuses
        // `lr == 0` and any `lr` that is not an exact dyadic at this frac.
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
        silu_prime_spec: &silu_prime,
        sum_exp_int: &hb.sum_exp_int,
        sum_exp_field: &hb.sum_exp_field,
        head_tables: &hb.tables,
        leaves: &leaves,
        rope_cfg: &rope,
        joins,
    };
    let rg_verify = zkml_proto::profile::region("ph.verify");
    let t_verify = Instant::now();
    let mut vt = Transcript::new(LABEL);
    let verified = tr::verify_train_step_sound(&pcs, &commitments, &pubp, &tokens, &mut vt, &proof);
    let el_verify = t_verify.elapsed();
    drop(rg_verify);
    let l_verify = ap_snap();
    zkml_proto::profile::phase_mark("verify");
    let k_verify = keyed();
    {
        let (r, h) = mem_snap();
        mem_marks.push(("verify", r, h));
    }

    // PEAK RSS IS READ HERE — before ANY reporting runs.
    //
    // VmHWM is a high-water mark, so it is monotone: anything the report itself
    // allocates would be folded into it permanently. It used to be read at the
    // bottom, after the `[TIE]` block, which at real dims serialized a 268 M
    // record CastProof into a transient ~3 GiB buffer. Every peak-RSS figure in
    // the ladder CSV would have carried up to 3 GiB of the instrument's own
    // footprint — and peak RSS is the number the box run exists to obtain.
    let peak_rss = zkml_proto::profile::peak_rss_bytes();

    // ---- THE PROOF FINGERPRINT ----------------------------------------------
    //
    // WHY. Every memory-layout change in this file's neighbourhood (dropping a
    // duplicate buffer, fusing a decode into a fold, borrowing instead of
    // copying) is supposed to have ZERO mathematical content. "Supposed to" is
    // not evidence. A Fiat-Shamir transcript is a hash chain over every byte
    // either party absorbed, IN ORDER, so ONE squeezed challenge from each side
    // is a collision-resistant summary of the whole proof AND of the order it
    // was assembled in: change a byte, drop an absorb, reorder two absorbs, and
    // the digest moves.
    //
    // Squeezing here is safe: neither `t` nor `vt` is read again, and
    // `challenge_field_element` is O(1) — it cannot move peak RSS, which was
    // already read above in any case.
    //
    // The three parts answer three different questions: `prover` = did the
    // prover build the same transcript; `verifier` = did the verifier walk it
    // the same way (this one also covers every commitment root, since they are
    // absorbed); `reveal_bytes` = is the proof the same SIZE. A layout change
    // that moves any of them is a bug, not an optimisation.
    let fp_prover: B = t.challenge_field_element();
    let fp_verifier: B = vt.challenge_field_element();
    eprintln!(
        "[FINGERPRINT] prover=0x{:016x} verifier=0x{:016x} reveal_bytes={} verified={}",
        fp_prover.into_bigint().0[0],
        fp_verifier.into_bigint().0[0],
        proof.reveal_bytes,
        verified.is_some(),
    );

    // ---- report -------------------------------------------------------------
    let reveal = proof.reveal_bytes;
    let el_total = el_fwd + el_bwd + el_commit + el_prove + el_verify;
    eprintln!(
        "BUCKETS  witness.fwd {:.3}s | witness.bwd {:.3}s | setup.commit {:.3}s | \
         PROVE {:.3}s | verify {:.3}s   (sum {:.3}s)",
        el_fwd.as_secs_f64(),
        el_bwd.as_secs_f64(),
        el_commit.as_secs_f64(),
        el_prove.as_secs_f64(),
        el_verify.as_secs_f64(),
        el_total.as_secs_f64(),
    );
    // AMORTIZATION, stated rather than assumed. `setup.commit` is a per-model
    // cost for inference and a PER-STEP cost for training: the masters move every
    // step, so nothing amortizes it except a chained-prefix argument (T15/I11,
    // UNBUILT on the resident path). Printing the two totals side by side is the
    // only honest way to quote either.
    eprintln!(
        "HEADLINE prove-only {:.3}s | prove+commit (the per-step training cost) {:.3}s | \
         verify {:.3}s   VERIFIED={}   reveal={:.3} MiB ({:.3} MiB/layer)",
        el_prove.as_secs_f64(),
        (el_prove + el_commit).as_secs_f64(),
        el_verify.as_secs_f64(),
        verified.is_some(),
        mib(reveal),
        mib(reveal) / dims.n_layers as f64,
    );

    // ---- THE RESIDENCY VERDICT ---------------------------------------------
    //
    // Unconditional (not behind `ZKML_PROFILE`): "was this prove-time number a
    // GPU number or a CPU number?" is not a profiling detail, it is the
    // headline's unit. A 2026-08-05 B300 session took a whole run's timings
    // under `--features cuda_kernels` + `ZKML_LAZY_MIRROR=1` with `nvidia-smi`
    // reading 0% for the entire run and had no way to tell a diluted GPU from
    // an absent one.
    //
    // The TRANSFER LEDGER beside it is the second half of the same question and
    // answers a DIFFERENT one: `cudaMalloc` succeeding (so buffers report
    // `on_device()` and H2D bytes accrue) is compatible with every KERNEL
    // failing. Bytes moved without device hits is exactly that state.
    zkml_proto::gpu_dispatch::print_report("sound resident training step");
    zkml_proto::gpu_dispatch::print_site_table();
    {
        let l = p.ledger();
        println!(
            "  bus ledger: H2D {:.3} MiB / {} calls | D2H {:.3} MiB / {} calls   \
             (bytes WITHOUT device hits above = allocation worked and kernels did not)",
            mib(l.h2d_bytes),
            l.h2d_calls,
            mib(l.d2h_bytes),
            l.d2h_calls,
        );
        // THE ATTRIBUTION. The aggregate above says a step moved N GiB; it does
        // not say from WHICH LINES, and that is why "committed weights are
        // registered ONCE and pinned" could sit at the top of
        // `RESIDENT_PROVER_ARCH.md` while `upload_base` had no cache at all.
        // `hit` = served by the weight registry, i.e. bytes that did NOT move
        // because the tensor was already resident; `moved + hit` is the
        // pre-registry regime, read off the SAME run as `moved`.
        let (pinned, pinned_b, hits, hit_b, epochs) = p.weight_cache_stats();
        println!(
            "  weight registry: {pinned} tensors pinned ({:.3} MiB) | {hits} hits served \
             ({:.3} MiB NOT moved) | {epochs} invalidation(s)",
            mib(pinned_b),
            mib(hit_b),
        );
        println!("  H2D by call site (moved | would-have-moved-without-the-registry):");
        for ((file, line), s) in p.upload_census().into_iter().take(14) {
            println!(
                "    {:>9.3} MiB / {:>6} calls   [{:>9.3} MiB / {:>6}]   {}:{}",
                mib(s.bytes),
                s.calls,
                mib(s.bytes + s.hit_bytes),
                s.calls + s.hits,
                file,
                line,
            );
        }
    }
    // `ZKML_REQUIRE_RESIDENCY` — the box session's seatbelt.
    //
    // IT IS ENFORCED AT THE SITE NOW, in `gpu_dispatch::Probe::drop`, and this
    // block is the run's closing SUMMARY rather than the check. The check used
    // to live only here, against the GRAND TOTAL — so a run in which 1 of
    // ~12 000 dispatches fired satisfied `dev > 0` and was written down as
    // resident. That is the same shape of defect as the census's own: an
    // aggregate that cannot distinguish "all of it" from "one of it".
    //
    // The residual whole-run assertion is still worth keeping: a run that never
    // REACHES a held site cannot be caught by a per-site drop, and "the harness
    // did not exercise the prover at all" must not read as a pass.
    if zkml_proto::gpu_dispatch::require_residency() != zkml_proto::gpu_dispatch::RequireResidency::Off
    {
        let t = zkml_proto::gpu_dispatch::totals();
        let (held, _) = zkml_proto::gpu_dispatch::require_residency_coverage();
        assert!(
            t.device > 0,
            "ZKML_REQUIRE_RESIDENCY is on and NOT ONE device dispatch fired ({} host \
             fall-throughs over {} visits). {}  {}  This run's timings are CPU timings; do not \
             record them as resident ones.",
            t.host(),
            t.visits(),
            zkml_proto::gpu_dispatch::provenance_line(),
            zkml_proto::gpu_dispatch::arch_line(),
        );
        let unreached: Vec<&str> = zkml_proto::gpu_dispatch::never_reached()
            .into_iter()
            .filter(|k| held.contains(k))
            .collect();
        assert!(
            unreached.is_empty(),
            "ZKML_REQUIRE_RESIDENCY is on and {} HELD dispatch site(s) were never reached: \
             {unreached:?}. A site that never runs cannot be caught by the per-site check, so \
             silence here is not evidence of residency.",
            unreached.len(),
        );
    }

    // ---- I4: the REVEAL PROJECTION, measured against the proof -------------
    //
    // `training_reveal_projection` is what `TRAIN_PORT_PLAN.md` R1 sizes at
    // 20.81 GiB/step for tied 1B, and it is quoted as the training reveal number.
    // Until now nothing compared it to a proof: the whole-model gate asserted
    // `reveal_bytes > 0` while every UNIT asserted exact equality. This prints
    // both, per term, so a divergence is visible rather than inferred.
    let rd = zkml_proto::resident::mlp::sound::TrainingRevealDims {
        n_s_vars: ns,
        n_model_vars: nm,
        n_ff_vars: nff,
        n_dim_vars: nd,
        n_vocab_vars: nv,
        n_q_heads: nq,
        n_kv_heads: nkv,
        layers: dims.n_layers,
        // The composition TIES embed and unembed (`emb_fp8` is `E`, the
        // unembedding is its transpose), so one master and one cast tie.
        tied_embedding: true,
    };
    let proj = zkml_proto::resident::mlp::sound::training_reveal_projection(rd);
    eprintln!(
        "[REVEAL] measured {reveal} B | projection total {} B (ratio {:.3}) | \
         MASTER TIE {} B = {:.3} MiB over {} tensors / {} params | non-master {} B \
         (drmsnorm {} + dsoftmax {} + sgd {} + ce_head {} + activations~{}) | \
         dominance {:.1}x",
        proj.total_proof_bytes(),
        reveal as f64 / proj.total_proof_bytes().max(1) as f64,
        proj.master_tie_proof_bytes,
        mib(proj.master_tie_proof_bytes),
        proj.master_tensors,
        proj.params,
        proj.non_master_bytes(),
        proj.drmsnorm_bytes,
        proj.dsoftmax_bytes,
        proj.sgd_bytes,
        proj.ce_head_bytes,
        proj.activation_bytes_fwd_bwd(),
        proj.dominance_ratio(),
    );
    // THE EXACT EQUALITY (I4). Only the TIE is asserted exactly: the projection's
    // TOTAL includes `activation_bytes_fwd_bwd`, which its own doc flags as an
    // ESTIMATE (the backward charged at 1x the forward), and measured here it
    // over-predicts the proof by ~1.28x entirely in that term. Asserting a
    // documented estimate would be a gate that enforces a guess. The tie is a
    // closed form and must match to the byte.
    assert_eq!(
        proof.master_tie_bytes, proj.master_tie_proof_bytes,
        "the master tie the step PAID ({} B) must equal the projection's closed form \
         ({} B = {} params x {} B/record over {} master tensors). It is this formula, \
         extrapolated, that produces the 20.81 GiB/step figure quoted for tied 1B \
         (TRAIN_PORT_PLAN R1 / acceptance criterion 5c: any deviation is a defect, not a \
         rounding).",
        proof.master_tie_bytes,
        proj.master_tie_proof_bytes,
        proj.params,
        zkml_proto::resident::mlp::sound::cast_proof_bytes_per_elem(),
        proj.master_tensors,
    );
    // THE MASTER TIE AS ITS OWN LINE — `TRAINING_SOUNDNESS_PLAN.md` §T15 requires
    // this framing, and it is the term chaining does NOT amortize (every step
    // casts its own master).
    eprintln!(
        "[REVEAL] master tie is {:.1}% of the projected per-step reveal; at real 1B dims \
         the same formula gives {:.2} GiB/step",
        100.0 * proj.master_tie_proof_bytes as f64 / proj.total_proof_bytes().max(1) as f64,
        zkml_proto::resident::mlp::sound::training_reveal_projection(
            zkml_proto::resident::mlp::sound::TrainingRevealDims::llama_3_2_1b()
        )
        .master_tie_proof_bytes as f64
            / (1024.0 * 1024.0 * 1024.0),
    );

    // ---- I7: the BATCHED-REVEAL lever, MEASURED on this step's real reveals --
    //
    // `ZKML_BATCH_REVEAL_PROBE=1` re-hashes the step's cast reveals two ways —
    // per-cast (what the prover does today) and as ONE batched multi-message pass
    // — and reports the delta. It is a PROBE, not an install: installing the
    // batch in production needs a WITNESS-WALK harvest that emits every cast in
    // prove-order without proving (the host has one,
    // `stark::model::backward_ext::harvest_faithful_gqa_full_sgd_batched`; the
    // resident sound path does not), and building that means enumerating
    // `resident::mlp::sound`'s cast sites, which wall #7 lever #3 moves. So the
    // lever is SIZED here and installed after wall #7.
    //
    // The equivalence is already gated:
    // `a_precomputed_reveal_batch_gives_a_byte_identical_training_step`.
    if cfg.batch_reveal_probe {
        use zkml_proto::resident::spine::reveal as rv;
        rv::start_recording();
        let mut probe_t = Transcript::new(LABEL);
        let mut probe_p = GpuPipeline::new();
        probe_p.set_lazy_mirror(lazy);
        let _ = tr::prove_train_step_sound(
            &mut probe_p, &pcs, &setup, &fwd, &bwd, &hb, &emb_master, &anchors, &layer_masters,
            &commitments, joins, &mut probe_t,
        );
        let recorded = rv::stop_recording().unwrap_or_default();
        let spans: Vec<rv::RevealSpan> = recorded
            .iter()
            .map(|(f, n)| rv::RevealSpan { flat: f, n_records: *n })
            .collect();
        let t_ref = Instant::now();
        let per_cast = rv::per_cast_digests_reference(&spans);
        let el_ref = t_ref.elapsed();
        let t_bat = Instant::now();
        let layout = rv::build_batched_layout(&spans);
        let flat = rv::batched_digests_cpu(&layout);
        let batched = rv::regroup(&layout, &flat);
        let el_bat = t_bat.elapsed();
        assert_eq!(per_cast, batched, "the batched digests must equal the per-cast reference");
        let bytes: usize = recorded.iter().map(|(f, _)| f.len()).sum();
        eprintln!(
            "[BATCH-REVEAL PROBE] HASH STEP ONLY (CPU): {} casts, {} reveal bytes | per-cast {:.4}s | batched \
             {:.4}s | delta {:+.1}%   (PROBE ONLY — production install needs a witness-walk \
             harvest, sequenced after wall #7)",
            recorded.len(),
            bytes,
            el_ref.as_secs_f64(),
            el_bat.as_secs_f64(),
            100.0 * (el_bat.as_secs_f64() - el_ref.as_secs_f64()) / el_ref.as_secs_f64().max(1e-12),
        );
    }

    // THE FINGERPRINT. Two proofs that both verify and both move the same number
    // of reveal bytes can still be proofs of two DIFFERENT statements; this is
    // what an A/B (lazy mirror on/off, batched reveal on/off) has to compare, and
    // what must MOVE when `ZKML_R_FRAC` moves.
    let wprime0 = proof.wprime_ats.first().copied();
    eprintln!(
        "FINGERPRINT x0_value={:?} x0_point0={:?} x0_point_last={:?} | x_final_value={:?} \
         x_final_point0={:?} | grad_x0_value={:?} | wprime_at[0]={:?} | reveal={} | \
         n_wprime={}",
        claims.x0.as_ref().map(|c| c.value),
        claims.x0.as_ref().and_then(|c| c.point.first().copied()),
        claims.x0.as_ref().and_then(|c| c.point.last().copied()),
        claims.x_final.value,
        claims.x_final.point.first(),
        claims.grad_x0.value,
        wprime0,
        reveal,
        proof.wprime_ats.len(),
    );
    // THE EXPONENTS, per site — the training twin of the inference bench's
    // `[EXPONENT]` table. Unlike there, `r_frac` here is CERTIFIED (the rsqrt
    // certificate the verifier re-derives the forward's scale from), so these are
    // the numbers a real-checkpoint budget measurement is about.
    for l in 0..dims.n_layers {
        eprintln!(
            "[EXPONENT] layer {l}: attn in_frac {} r_frac {} | mlp in_frac {} r_frac {} | \
             x {} n1 {} attn {} mlp.xc {} mlp.h {} -> op {} | out {} x3 {}",
            fwd.attn_rms[l].in_frac,
            fwd.attn_rms[l].r_frac,
            fwd.mlp_rms[l].in_frac,
            fwd.mlp_rms[l].r_frac,
            fwd.caps[l].x_frac,
            fwd.caps[l].attn_cap.n1_frac,
            fwd.caps[l].attn_cap.attn_frac,
            fwd.caps[l].mlp.xc_frac,
            fwd.caps[l].mlp.h_frac,
            fwd.caps[l].mlp.h_op_frac,
            fwd.caps[l].out_frac,
            fwd.caps[l].x3_frac,
        );
    }
    eprintln!(
        "[EXPONENT] head: in_frac {} r_frac {}",
        fwd.head_rms.in_frac, fwd.head_rms.r_frac
    );

    if let Some(v) = &verified {
        // The training analog of "the chain lands on committed x0": under
        // `Joins::ALL` the VERIFIER — not this bench — must have discharged every
        // forward-activation claim the backward raised.
        assert!(
            !joins.is_all() || v.forward_open.is_empty(),
            "the verifier must discharge every forward-activation claim; still open: {:?}",
            v.forward_open.iter().map(|(n, _)| *n).collect::<Vec<_>>()
        );
    }

    if cfg.profile {
        zkml_proto::profile::print_report("sound resident training step", el_total);
        // PER-PHASE KEYED SHARE — which phase is uninstrumented, not just how much.
        let phase = |name: &str, el: std::time::Duration, a: std::time::Duration, b: std::time::Duration| {
            let k = b.saturating_sub(a);
            println!(
                "  PHASE {name:<14} wall {:>8.3}s   keyed {:>8.3}s = {:>5.1}%   residue {:>8.3}s",
                el.as_secs_f64(),
                k.as_secs_f64(),
                100.0 * k.as_secs_f64() / el.as_secs_f64().max(1e-12),
                el.as_secs_f64() - k.as_secs_f64(),
            );
        };
        phase("witness.fwd", el_fwd, k_start, k_fwd);
        phase("witness.bwd", el_bwd, k_fwd, k_bwd);
        phase("setup.commit", el_commit, k_bwd, k_commit);
        phase("prove", el_prove, k_commit, k_prove);
        phase("verify", el_verify, k_prove, k_verify);
        // THE ACCEPTANCE CRITERION FOR THE INSTRUMENTATION ITSELF. A breakdown is
        // only actionable once the unkeyed residue is small; M0 measured 63% of
        // resident prove time as unkeyed, i.e. the profile named a minority of the
        // cost. `TRAIN_LEAF_PREFIXES` is the training path's leaf set — see its
        // doc for why `train.*` / `head.bwd.*` are NOT in it.
        zkml_proto::profile::print_residue(el_total, zkml_proto::profile::TRAIN_LEAF_PREFIXES);
        // ...and the same five phases apportioned TO THE LEAF. `print_residue`
        // shares every key against the WHOLE RUN, so a leaf's row there cannot
        // say whether it is a prove cost or a commit cost; these five tables
        // each denominate in their own phase's wall.
        zkml_proto::profile::print_phase_leaves("phase.start", "witness.fwd", el_fwd.as_secs_f64());
        zkml_proto::profile::print_phase_leaves("witness.fwd", "witness.bwd", el_bwd.as_secs_f64());
        zkml_proto::profile::print_phase_leaves(
            "witness.bwd",
            "setup.commit",
            el_commit.as_secs_f64(),
        );
        zkml_proto::profile::print_phase_leaves("setup.commit", "PROVE", el_prove.as_secs_f64());
        zkml_proto::profile::print_phase_leaves("PROVE", "verify", el_verify.as_secs_f64());
        // WHERE INSIDE `PROVE` THE PEAK COMES FROM. `[MEM] PHASE BOUNDARIES`
        // localises the step's peak to `PROVE` and to ~13 GiB of transient
        // inside it; these marks localise it further, to the pass.
        zkml_proto::profile::print_mem_marks();
        // THE APPORTIONMENT — how much of THIS step is work a device kernel
        // exists for, i.e. what a resident redesign is competing for. The
        // eligible set comes from the dispatch census, so it cannot drift from
        // the code. `el_total` (the buckets' sum) is the denominator rather
        // than `[WALL]`: fixture construction and reporting are the harness,
        // not the step, and charging them to the roof would flatter it.
        zkml_proto::gpu_dispatch::print_apportionment("sound resident training step", el_total);
        // ...and the same partition PER PHASE. `prove` is the headline's
        // denominator, so its A+B roof is the redesign's real ceiling; `verify`
        // and `setup.commit` are there to show how much of the whole-step roof
        // is diluted by phases a resident prover cannot touch.
        println!(
            "--- APPORTIONMENT BY PHASE ---\n  A = a dispatch site exists | B = bus | \
             C' = a kernel for this SHAPE exists but the operand never reaches it | \
             C = host-only | D = unkeyed"
        );
        use zkml_proto::gpu_dispatch::{apportion_delta as ap, print_phase_apportionment_row as prow};
        prow("witness.fwd", el_fwd, ap(&l_start, &l_fwd));
        prow("witness.bwd", el_bwd, ap(&l_fwd, &l_bwd));
        prow("setup.commit", el_commit, ap(&l_bwd, &l_commit));
        prow("PROVE", el_prove, ap(&l_commit, &l_prove));
        prow("verify", el_verify, ap(&l_prove, &l_verify));
        println!("--- end apportionment by phase ---");
        // WHAT `D` ACTUALLY IS. Before 2026-08-06 the apportionment could only
        // say how big the unkeyed residue was, and the whole GPU roadmap turned
        // on whether it was device-eligible (prove roof 6.7x) or sequential host
        // work (1.9x). Two instruments close that:
        //   * the `fs.*` leaves — the Fiat-Shamir transcript is now KEYED, so
        //     its seconds are in C (host-only) rather than in D. `nfs.*` is the
        //     same work seen INSIDE another keyed leaf and is summed nowhere, so
        //     the two cannot double-count.
        //   * the region report — every remaining residue second is attributed
        //     to the composition point it was spent at.
        zkml_proto::profile::print_region_report("sound resident training step");
        {
            let rows = zkml_proto::profile::report();
            let get = |k: &str| {
                rows.iter()
                    .find(|r| r.0 == k)
                    .map(|r| (r.1.as_secs_f64(), r.2))
                    .unwrap_or((0.0, 0))
            };
            let (ta, ca) = get("fs.absorb");
            let (tb, cb) = get("fs.absorb_bulk");
            let (tc, cc) = get("fs.challenge");
            let (na, nca) = get("nfs.absorb");
            let (nb, ncb) = get("nfs.absorb_bulk");
            let (nc, ncc) = get("nfs.challenge");
            let (hs, hb_) = zkml_proto::profile::hash_totals();
            println!(
                "--- FIAT-SHAMIR TRANSCRIPT (keyed 2026-08-06) ---\n  \
                 TOP-LEVEL (leaf `fs.*`, counted in C):  absorb {ta:.3}s/{ca} calls | bulk \
                 {tb:.3}s/{cb} | challenge {tc:.3}s/{cc}   => {:.3}s\n  \
                 NESTED (`nfs.*`, already inside another leaf, summed NOWHERE): absorb \
                 {na:.3}s/{nca} | bulk {nb:.3}s/{ncb} | challenge {nc:.3}s/{ncc}   => {:.3}s\n  \
                 CROSS-CHECK (independent `add_hash` atomics, whole process): {hs:.3}s over \
                 {:.3} MiB hashed\n--- end transcript ---",
                ta + tb + tc,
                na + nb + nc,
                hb_ as f64 / (1024.0 * 1024.0),
            );
        }
        zkml_proto::profile::print_hist("commit sizes (bucket = n_vars, work = elements)");
    }

    // ---- THE MASTER TIE, MEASURED OFF THE WIRE ------------------------------
    //
    // Everything above this point reports `proof.master_tie_bytes`, which is
    // `#revealed records x cast::REVEAL_RECORD_LEN`. The RECORD COUNT in that
    // product is observed; the 18 is a CONSTANT, and it is the FIAT-SHAMIR
    // record length — a fixed-width `[u8; 18]` buffer absorbed into the
    // transcript — not what `ProofWire::put` emits. Serializing the ties says
    // what a verifier would actually download.
    let wire = zkml_proto::proof_wire::measured_cast_record_bytes(Fp8::quantize(1.0));
    let mut tie_bytes_measured = 0usize;
    let mut tie_records = 0usize;
    let mut tie_logup = 0usize;
    let mut tie_count = 0usize;
    // THE INSTRUMENT MUST NOT MOVE THE MEASUREMENT.
    //
    // `part_bytes` allocates the serialized image. At real 1B the tied-embedding
    // tie holds 268 M records, so calling it here would allocate a transient
    // ~3.0 GiB `Vec<u8>` at the exact moment the prover is at peak RSS — in a
    // harness whose most valuable output IS peak RSS. So the length is computed
    // from the MEASURED, verified-fixed-width record size, and only ties below
    // this threshold are additionally serialized for real as a spot check.
    const SERIALIZE_BELOW: usize = 1 << 16;
    let mut spot_checked = 0usize;
    {
        use zkml_proto::cast::ChainedMultiDischarge as D;
        use zkml_proto::proof_wire::part_bytes;
        let mut acc = |p: &zkml_proto::cast::CastProof<B, Fp8>| {
            let n = p.revealed.len();
            tie_records += n;
            tie_count += 1;
            // Since the reveal packing the record is VARIABLE width, so an
            // allocation-free size is a BOUND rather than an equality. This takes
            // the worst case, which is what a budget wants; the spot check below
            // is correspondingly an inequality against the real serialization.
            let computed = wire.max_cast_bytes(n);
            if n < SERIALIZE_BELOW {
                assert!(
                    computed >= part_bytes(p),
                    "max_cast_bytes must BOUND a real serialization, or the \
                     allocation-free path is reporting fiction"
                );
                spot_checked += 1;
            }
            tie_bytes_measured += computed;
        };
        for lt in &proof.ties {
            for t in lt {
                match &t.cast {
                    D::Reveal(p) => acc(p),
                    // The committed-LogUp discharge reveals nothing;
                    // `tie_reveal_bytes` charges it 0 and so must this.
                    D::LogupFixed { .. } => tie_logup += 1,
                }
            }
        }
        // `head_tie` is a bare `CastProof`, not a discharge enum.
        acc(&proof.head_tie);
    }
    let tie_declared = proof.master_tie_bytes;
    // THE RATIO, WITH THE CONTAINER TAKEN OUT.
    //
    // `declared/measured` is 18R / (12R + 8T) — contaminated by one 8-byte
    // length prefix per tie, so it reads 1.44 at the fixture shape and only
    // approaches 1.5 as R/T grows. Quoting it as "the FS record over the wire
    // record" was wrong. The record ratio is a separate, exact number.
    eprintln!(
        "\n[TIE] master<->fp8 cast tie, THE TERM CHAINING DOES NOT AMORTIZE\n\
         \x20 MEASURED  {tie_bytes_measured} B ({:.3} MiB) over {tie_count} tie CastProof(s), \
         {tie_records} revealed records{}\n\
         \x20 MEASURED  wire record = {} B/elem (fixed_width={}, container +{} B/tie); \
         {spot_checked}/{tie_count} tie(s) additionally serialized in full as a spot check\n\
         \x20 DERIVED   prover counter `master_tie_bytes` = {tie_declared} B ({:.3} MiB) \
         = records x cast::REVEAL_RECORD_LEN ({} B)\n\
         \x20 RATIO     per RECORD, exact:      {:.4}  = FS {} B / wire {} B\n\
         \x20 RATIO     declared/measured:      {:.4}  (this one includes the {} B of container \
         prefixes, so it only approaches the record ratio as records/tie grows)\n\
         \x20 NOT COUNTED: `MasterTie.opens` (the Ligero openings beside each cast) — real \
         proof bytes, ~0.4 GiB at 1B dims, outside this term",
        mib(tie_bytes_measured),
        if tie_logup > 0 { format!(", {tie_logup} discharged by LogUp (0 reveal bytes)") } else { String::new() },
        wire.max_bytes_per_record(),
        wire.exact,
        wire.container_overhead,
        mib(tie_declared),
        wire.fs_record_bytes,
        wire.fs_over_wire(),
        wire.fs_record_bytes,
        wire.max_bytes_per_record(),
        tie_declared as f64 / tie_bytes_measured.max(1) as f64,
        tie_count * wire.container_overhead,
    );
    // THE EXTRAPOLATION TO REAL 1B, with every constant named. Labelled DERIVED
    // because it is arithmetic over a measured per-element cost, not an
    // observation of a 1B proof — which is exactly the distinction this bench
    // exists to stop the tree from blurring.
    {
        let p1b = zkml_proto::resident::mlp::sound::training_reveal_projection(
            zkml_proto::resident::mlp::sound::TrainingRevealDims::llama_3_2_1b(),
        );
        eprintln!(
            "[TIE] DERIVED at real tied-1B ({} padded params over {} master tensors) — ONE param \
             count, FIVE constants, and the tree quotes them as though they were one number:\n\
             \x20  {:>2} B/elem  proof WIRE      (measured here) = {:>6.2} GiB/step  <-- the TIE's \
             cost in CastProof's own encoding\n\
             \x20  {:>2} B/elem  Fiat-Shamir     (REVEAL_RECORD_LEN, what `master_tie_bytes` and \
             TRAIN_PORT_PLAN R1 use) = {:>6.2} GiB/step\n\
             \x20  {:>2} B/elem  host RAM        (Vec<(bool,u64,Fp8)>) = {:>6.2} GiB held by the proof\n\
             \x20  {:>2} B/elem  resident D->H ledger (`master_tie_d2h_bytes`) = {:>6.2} GiB/step \
             <-- COLLIDES with the wire at 12 B for unrelated reasons; same NUMBER, different \
             QUANTITY, so agreement between them is not corroboration\n\
             \x20  {:>2} B/elem  wide D->H floor (materialize the master) = {:>6.2} GiB/step\n\
             \x20  CAVEAT: `TrainStepProof` does NOT implement `ProofWire` — there is no \
             serializer for the WHOLE training proof, so no total download figure exists yet. \
             The TIE is measurable only because `MasterTie.cast` IS a `CastProof`, which does. \
             A whole-proof number needs that impl (and the tie is the dominant term, not the \
             only one).",
            p1b.params,
            p1b.master_tensors,
            wire.max_bytes_per_record(),
            gib(wire.max_cast_bytes(p1b.params)),
            wire.fs_record_bytes,
            gib(p1b.master_tie_proof_bytes),
            p1b.master_tie_ram_bytes / p1b.params,
            gib(p1b.master_tie_ram_bytes),
            p1b.master_tie_d2h_bytes / p1b.params,
            gib(p1b.master_tie_d2h_bytes),
            p1b.master_wide_d2h_bytes / p1b.params,
            gib(p1b.master_wide_d2h_bytes),
        );
    }

    // ---- OVERHEAD, apple-to-apple or not at all -----------------------------
    report_overhead(cfg, &dims, el_prove, el_commit, el_fwd + el_bwd);

    // ---- PEAK RSS (captured immediately after verify, above) ----------------
    match peak_rss {
        Some(b) => eprintln!(
            "[MEM] MEASURED peak RSS (VmHWM) {:.3} GiB = {b} bytes  [read BEFORE this report, so \
             it excludes the instrument]   |   DERIVED per-layer marginal: run the ZKML_LAYERS \
             ladder and difference the rungs (scripts/sound_train_realdims.sh)",
            gib(b as usize)
        ),
        None => eprintln!("[MEM] peak RSS unavailable (no /proc/self/status)"),
    }

    // ---- WHERE THE PEAK CAME FROM -------------------------------------------
    //
    // `live` is VmRSS at the boundary — what the phase handed on. `peak` is
    // VmHWM — monotone, so a rise WITHOUT a matching rise in `live` is a
    // transient the phase allocated and freed inside itself. The last column is
    // exactly that difference, and it is the column that says whether a term is
    // a duplicate to delete or a buffer to stream.
    if !mem_marks.is_empty() {
        eprintln!(
            "[MEM] PHASE BOUNDARIES (live = VmRSS handed on; peak = VmHWM; transient = peak rise \
             the phase did NOT hand on)"
        );
        let (mut pl, mut ph) = (0u64, 0u64);
        for (name, live, peak) in &mem_marks {
            let d_live = *live as i64 - pl as i64;
            let d_peak = *peak as i64 - ph as i64;
            eprintln!(
                "\x20  {:<30} live {:>8.3} GiB ({:+8.3})   peak {:>8.3} GiB ({:+8.3})   \
                 transient {:>7.3} GiB",
                name,
                *live as f64 / 1073741824.0,
                d_live as f64 / 1073741824.0,
                *peak as f64 / 1073741824.0,
                d_peak as f64 / 1073741824.0,
                (d_peak - d_live).max(0) as f64 / 1073741824.0,
            );
            pl = *live;
            ph = *peak;
        }
    }

    let el_wall = t_wall.elapsed();
    eprintln!(
        "[WALL] {:.3}s total in `run` (buckets sum to {:.3}s; the difference is fixture \
         construction, checkpoint load and reporting — real, and NOT in any bucket)",
        el_wall.as_secs_f64(),
        el_total.as_secs_f64(),
    );

    if verified.is_some() {
        eprintln!(
            "OK: E' / every W' at squeezed points -> embedding scatter -> grad_x0 -> {} layer \
             backward(s) -> grad_x_final -> head backward + CE -> committed x_final -> forward \
             chain -> committed x0 (gathered from the tied embedding), verified.",
            dims.n_layers
        );
    }

    Report {
        verified: verified.is_some(),
        wall: el_wall,
        commit: el_commit,
        witness: el_fwd + el_bwd,
        prove: el_prove,
        verify: el_verify,
        tie_bytes_measured,
        tie_bytes_declared: tie_declared,
        tie_records,
        reveal_bytes_declared: reveal,
        peak_rss,
    }
}

// ===========================================================================
// MEMORY PREFLIGHT
// ===========================================================================

/// Read a cgroup-v2 scalar (`max` means unlimited), falling back to v1.
fn cgroup_scalar(v2: &str, v1: &str) -> Option<u64> {
    for p in [format!("/sys/fs/cgroup/{v2}"), format!("/sys/fs/cgroup/{v1}")] {
        if let Ok(s) = std::fs::read_to_string(&p) {
            let s = s.trim();
            if s == "max" {
                return None;
            }
            if let Ok(v) = s.parse::<u64>() {
                // v1 reports a sentinel rather than "max".
                return (v < u64::MAX / 2).then_some(v);
            }
        }
    }
    None
}

/// `MemTotal` from `/proc/meminfo` — the ceiling when no cgroup limit is set.
///
/// This reads the HOST, which is why it is only a FALLBACK: on a container it
/// overstates, and quoting it as the box's RAM is the mistake the runbook warns
/// about. But an UNDETECTED ceiling made the preflight a silent no-op on bare
/// metal — the very case it exists for — and an overstated ceiling still
/// catches a config that cannot fit in the whole machine.
fn meminfo_total() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

/// The container's CPU quota, in whole cores. `cpu.max` is `"<quota> <period>"`.
///
/// `nproc` and `free` read the HOST, and mislabelling a 16-vCPU container as a
/// 256-core box has already inverted one conclusion in this project. The runbook
/// asks the operator to record THESE, and the bench prints them so the record
/// cannot be assembled from the wrong source.
fn cgroup_cpus() -> Option<f64> {
    let s = std::fs::read_to_string("/sys/fs/cgroup/cpu.max").ok()?;
    let mut it = s.split_whitespace();
    let quota = it.next()?;
    let period: f64 = it.next()?.parse().ok()?;
    if quota == "max" {
        return None;
    }
    Some(quota.parse::<f64>().ok()? / period)
}

/// The dims-derived HOST-RAM floor for one sound training step, and a REFUSAL
/// when it cannot fit.
///
/// # Why a floor and not an estimate
///
/// A prior L=16 attempt was OOM-killed at 57 GB on a box. An OOM kill produces
/// no diagnosis, no partial timing and no scaling data — it is the single worst
/// outcome for a measurement run, strictly worse than not starting. So this
/// computes a LOWER BOUND from terms that are certain (the masters must be
/// materialized; the proof must hold its reveals) and refuses when even the
/// bound does not fit.
///
/// A PASS IS NOT A GUARANTEE. Omitted from the bound: Ligero prover state, the
/// forward/backward activation capture, rayon per-thread scratch, and
/// allocator fragmentation. Treat the bound as "certainly needs at least this".
fn preflight_memory(cfg: &Cfg, dims: &ModelDims) {
    let d = zkml_proto::resident::mlp::sound::TrainingRevealDims {
        n_s_vars: dims.n_s_vars,
        n_model_vars: dims.n_model_vars,
        n_ff_vars: dims.n_ff_vars,
        n_dim_vars: dims.n_dim_vars,
        n_vocab_vars: dims.n_vocab_vars,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
        layers: dims.n_layers,
        tied_embedding: true,
            };
    let p = zkml_proto::resident::mlp::sound::training_reveal_projection(d);

    // ---- THE RESIDENT TERM TABLE -------------------------------------------
    //
    // Per padded parameter, every one of these is a DISTINCT live host
    // allocation that coexists with the others at the moment the ties are
    // proven (`Master { fp8, prover, c }`, the caller's own
    // `Vec<LayerFp8>`/`emb_fp8`, and the reveals the proof holds).
    //
    // The first version of this preflight counted only the three marked (*)
    // and got 31.22 GiB at real 1B — which FITS the 57 GB box that was
    // OOM-killed, so it "explained" the failure as mystery overhead. It was not
    // mystery. It was four more plain host copies, and TWO OF THOSE FOUR ARE NOW
    // GONE — this table is the ledger of that, not a static description:
    //
    // * `Master.field` (8 B/param) was WRITTEN AND NEVER READ. Deleted; it is a
    //   transient of `master_from_shadow` now.
    // * `LigeroProverState.msg` (8 B/param) was a VERBATIM DUPLICATE of
    //   `Master.wide` — the same values, because `wide` is what was committed.
    //   The Ligero state now ADOPTS the caller's buffer (`commit_owned`) and
    //   `Master::wide()` borrows it back, so the two names denote one
    //   allocation. The line below counts it once, under the name the code now
    //   uses.
    // * `Master.fp8` (3 B/param) was `fp8.to_vec()` — a copy of the caller's own
    //   shadow, which is live for the whole step anyway. `Master` borrows it now.
    //
    // 62 B/param -> 43 B/param. THE MODEL IS STILL A FLOOR, and a loose one: it
    // omits the L-INDEPENDENT head/embed working set (the unembedding
    // transposes, `grad_w_unemb`, the commit's own row-major codeword) that
    // MEASURED peak RSS shows to be ~20 GiB at real 1B. Compare it against the
    // `[MEM] MEASURED peak RSS` line, never instead of it.
    const B_CALLER_FP8: usize = 3; // (*) the caller's fp8 weights — Master borrows these
    let b_master_wide = 8; //          (*) the master, owned by LigeroProverState.msg
                           //              and read through Master::wide()
    let b_ligero_enc = 16; //          LigeroProverState.encoded_col (n_enc = 2*m_cols)
    let b_tie_ram = p.master_tie_ram_bytes / p.params.max(1); // (*) 16

    let strict = p.params * (b_master_wide + B_CALLER_FP8) + p.master_tie_ram_bytes;
    let per_param = B_CALLER_FP8 + b_master_wide + b_ligero_enc + b_tie_ram;
    let resident = p.params * per_param;

    let budget = cfg
        .mem_budget_gib
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64)
        .or_else(|| cgroup_scalar("memory.max", "memory/memory.limit_in_bytes"))
        // NO CEILING IS NOT THE SAME AS NO LIMIT. On bare metal, or in a
        // container with no `memory.max`, the cgroup read returns None and the
        // preflight used to become a silent no-op — precisely in the situation
        // it exists for. MemTotal is the real ceiling there.
        .or_else(meminfo_total);

    eprintln!(
        "[MEM] PREFLIGHT (all DERIVED from dims)\n\
         \x20  {} padded params over {} master tensors\n\
         \x20  caller fp8 weights      {:>3} B/param  {:>8.2} GiB   <- ONE copy: Master.fp8 \
borrows it\n\
         \x20  the master (msg)        {:>3} B/param  {:>8.2} GiB   <- ONE copy: owned by \
LigeroProverState, read via Master::wide()\n\
         \x20  Ligero encoded_col      {:>3} B/param  {:>8.2} GiB\n\
         \x20  proof reveal RAM        {:>3} B/param  {:>8.2} GiB\n\
         \x20  ---- RESIDENT MODEL     {:>3} B/param  {:>8.2} GiB   <- used for the decision\n\
         \x20  ---- strict floor (the 3 certain terms) {:>8.2} GiB\n\
         \x20  REMOVED since the 62 B/param model: Master.field (8, never read), \
LigeroProverState.msg-as-a-copy (8, verbatim duplicate of Master.wide) and Master.fp8-as-a-copy \
(3, the caller's own shadow).\n\
         \x20  STILL EXCLUDED: the L-independent head/embed working set (~20 GiB at real 1B \
by MEASUREMENT), activation capture, rayon scratch, fragmentation.",
        p.params,
        p.master_tensors,
        B_CALLER_FP8, gib(p.params * B_CALLER_FP8),
        b_master_wide, gib(p.params * b_master_wide),
        b_ligero_enc, gib(p.params * b_ligero_enc),
        b_tie_ram, gib(p.master_tie_ram_bytes),
        per_param, gib(resident),
        gib(strict),
    );
    eprintln!(
        "[MEM] container quota: cpu.max {} | memory ceiling {}   (NOT nproc/free — those read \
         the HOST)",
        cgroup_cpus().map(|c| format!("{c:.2} cores")).unwrap_or_else(|| "unlimited".into()),
        budget
            .map(|b| format!("{:.2} GiB", gib(b as usize)))
            .unwrap_or_else(|| "UNDETECTED".into()),
    );

    let Some(budget) = budget else { return };
    if resident as u64 <= budget {
        return;
    }
    let msg = format!(
        "MEMORY PREFLIGHT REFUSED THIS CONFIG.\n\
         \n\
         L={} at d_model={} d_ff={} vocab=2^{} models {:.2} GiB resident ({} B/param x {} \
         params), and the ceiling is {:.2} GiB.\n\
         \n\
         THIS IS A FLOOR, AND IT IS A LOOSE ONE. At real tied-1B it gives 49.72 GiB, while \
         MEASURED peak RSS on the same shape is ~36 GiB + ~3.4 GiB/layer — so the floor is \
         BELOW the observation at every rung, and it was below the ~53 GiB box that got \
         OOM-killed at L=16. The gap is the L-INDEPENDENT head/embed working set (unembedding \
         transposes, grad_w_unemb, the commit's own row-major codeword), which no dims-derived \
         term table counts. If this refusal fired, the real requirement is LARGER than the \
         number quoted. The strict 3-term floor is only {:.2} GiB and would have told you it \
         fits.\n\
         \n\
         This is a refusal, not a crash: an OOM kill gives you no timing, no scaling point and \
         no diagnosis. What to do instead —\n\
         \n\
         \x20 1. Run the ZKML_LAYERS ladder (1, 2, 4, 8) and EXTRAPOLATE. The per-layer \
         marginal is exact by construction: the proof is head + L x layer with no cross-layer \
         sharing, so two rungs determine the line. An honest extrapolation from L=2 beats an \
         L=16 attempt that dies.\n\
         \x20 2. Raise the ceiling (a bigger box, or more memory.max).\n\
         \x20 3. ZKML_MEM_BUDGET_GIB=<n> to override a wrong detection.\n\
         \x20 4. ZKML_SKIP_PREFLIGHT=1 to prove anyway — appropriate if you believe the model \
         OVERCOUNTS (e.g. a copy was freed early). Then the OOM killer is your error message.",
        dims.n_layers,
        dims.dm(),
        dims.df(),
        dims.n_vocab_vars,
        gib(resident),
        per_param,
        p.params,
        gib(budget as usize),
        gib(strict),
    );
    assert!(cfg.skip_preflight, "{msg}");
    eprintln!("[MEM] *** ZKML_SKIP_PREFLIGHT=1 — proceeding past a refusal ***\n{msg}");
}

// ===========================================================================
// OVERHEAD
// ===========================================================================

/// The FP8-native denominator, and the BF16 co-report.
///
/// Both were measured on the box on 2026-07-27 (`RESULTS_TRAINING.md:7-8`) for
/// ONE full SGD step of the WHOLE Llama-3.2-1B at seq 32. They are the
/// denominator ONLY for a run at that exact config.
const NATIVE_FP8_MS: f64 = 80.22;
const NATIVE_BF16_MS: f64 = 24.46;

/// Is this run the config the stored denominators describe?
fn is_apple_to_apple(d: &ModelDims) -> bool {
    d.n_layers == 16
        && d.n_s_vars == 5      // seq 32
        && d.n_model_vars == 11 // d_model 2048
        && d.n_ff_vars == 13    // d_ff 8192
        && d.n_dim_vars == 6    // d_head 64
        && d.n_q_heads == 32
        && d.n_kv_heads == 8
        && d.n_vocab_vars == 17
}

/// Prove-only over an FP8-native step, with BF16 co-reported — or a refusal.
///
/// The refusal is the point. Dividing a truncated run by a full-model
/// denominator FLATTERS the overhead, and a flattering ratio that nobody
/// labelled is how a headline becomes wrong.
fn report_overhead(
    cfg: &Cfg,
    dims: &ModelDims,
    prove: std::time::Duration,
    commit: std::time::Duration,
    witness: std::time::Duration,
) {
    let prove_ms = prove.as_secs_f64() * 1e3;
    let step_ms = (prove + commit).as_secs_f64() * 1e3;
    let all_ms = (prove + commit + witness).as_secs_f64() * 1e3;
    eprintln!();
    let (fp8, bf16, src) = match (cfg.native_ms, cfg.native_bf16_ms) {
        // An operator-supplied denominator measured at THIS config is honest by
        // construction, whatever the config is.
        (Some(f), b) => (f, b, "ZKML_NATIVE_MS (operator, config-matched)"),
        (None, _) if is_apple_to_apple(dims) => (
            NATIVE_FP8_MS,
            Some(NATIVE_BF16_MS),
            "RESULTS_TRAINING.md:7-8, box 2026-07-27, full L=16 seq 32",
        ),
        (None, _) => {
            eprintln!(
                "[OVERHEAD] REFUSED: NOT APPLE-TO-APPLE.\n\
                 \x20 This run is L={} seq={} d_model={} d_ff={} vocab=2^{} {}q/{}kv.\n\
                 \x20 The stored denominators ({NATIVE_FP8_MS:.2} ms FP8 / {NATIVE_BF16_MS:.2} ms \
                 BF16) are ONE full SGD step of the WHOLE Llama-3.2-1B (L=16, seq 32, \
                 d_model 2048, d_ff 8192, vocab 2^17, 32q/8kv). Proving less work and \
                 dividing by them understates overhead.\n\
                 \x20 For a ratio: run the full config, or pass ZKML_NATIVE_MS / \
                 ZKML_NATIVE_BF16_MS measured at THIS config in the SAME session.\n\
                 \x20 RAW (MEASURED, no denominator): prove-only {prove_ms:.1} ms | \
                 prove+commit {step_ms:.1} ms | +witness {all_ms:.1} ms",
                dims.n_layers,
                dims.s(),
                dims.dm(),
                dims.df(),
                dims.n_vocab_vars,
                dims.n_q_heads,
                dims.n_kv_heads,
            );
            return;
        }
    };
    eprintln!("[OVERHEAD] denominator: {src}");
    eprintln!(
        "  HEADLINE  prove-only    {prove_ms:>10.1} ms  = {:>8.0}x FP8-native ({fp8:.2} ms){}",
        prove_ms / fp8,
        bf16.map(|b| format!("   [{:.0}x BF16 ({b:.2} ms)]", prove_ms / b)).unwrap_or_default(),
    );
    // Commit is per-STEP for training (the masters move), never amortized. The
    // metric convention amortizes weight commits FOR INFERENCE ONLY.
    eprintln!(
        "  prove+commit (the real per-step training cost — masters move every step, so the \
         commit does NOT amortize)\n\
         \x20           {step_ms:>10.1} ms  = {:>8.0}x FP8-native{}",
        step_ms / fp8,
        bf16.map(|b| format!("   [{:.0}x BF16]", step_ms / b)).unwrap_or_default(),
    );
    eprintln!(
        "  +witness   {all_ms:>10.1} ms  = {:>8.0}x FP8-native{}   (witness-gen is partly a \
         harness artifact — a deployed prover records the native pass)",
        all_ms / fp8,
        bf16.map(|b| format!("   [{:.0}x BF16]", all_ms / b)).unwrap_or_default(),
    );
    if cfg.native_ms.is_none() {
        eprintln!(
            "  NOTE both denominators are from a PRIOR session (2026-07-27), not this one. \
             The metric convention wants same-session denominators; pass ZKML_NATIVE_MS / \
             ZKML_NATIVE_BF16_MS from a native run on THIS box to satisfy it."
        );
    }
}

// ===========================================================================
// THE TINY-DIMS GATE — requirement 5
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The bench itself must be known-correct BEFORE it touches a box.
    ///
    /// This asserts `verified == true`, not merely that the run completed. A
    /// bench that prints timings for a proof nobody accepted is precisely the
    /// defect the training harnesses carried: `resident::model::faithful` and
    /// friends print a full bucket breakdown for a computation that commits
    /// nothing and verifies nothing.
    #[test]
    fn the_tiny_dims_sound_training_step_verifies() {
        let r = run(&Cfg::tiny());
        assert!(r.verified, "the sound resident TRAINING step MUST verify at the fixture shape");
        assert!(r.prove > std::time::Duration::ZERO, "prove must be timed");
        assert!(r.tie_records > 0, "a training step must cast every master; 0 records is a stub");
        assert!(r.tie_bytes_measured > 0, "the ties must serialize to something");
    }

    /// The prover's DERIVED counter is `records x 18`; the MEASURED bytes are
    /// `records x 12 + 8 per tie`. Pinning both separately is the point.
    ///
    /// NOTE the name is about the RECORD constants, not about the totals: the
    /// two totals differ by 18R vs 12R+8T, so their ratio is 1.44 here and only
    /// approaches 1.5 as records-per-tie grows. An earlier name claimed the
    /// totals stood in the 1.5 ratio, which is false at every finite size.
    #[test]
    fn the_declared_tie_counter_uses_the_fs_record_which_no_longer_bounds_the_wire() {
        let r = run(&Cfg::tiny());
        let wire = zkml_proto::proof_wire::measured_cast_record_bytes(Fp8::quantize(1.0));
        // MEASURED bytes = records * wire_record + one 8-byte length prefix per tie.
        let n_ties = r.tie_bytes_measured - (r.tie_records as f64 * wire.max_bytes_per_record()) as usize;
        assert_eq!(n_ties % 8, 0, "the residue must be whole length prefixes");
        // DERIVED counter = records * FS record, with no container term at all.
        assert_eq!(
            r.tie_bytes_declared,
            r.tie_records * wire.fs_record_bytes,
            "`master_tie_bytes` is denominated in cast::reveal_record_len::<Fp8>() ({} B), the \
             FIAT-SHAMIR buffer, not the {} B the wire charges at its worst",
            wire.fs_record_bytes,
            wire.max_bytes_per_record(),
        );
        // **THE ORDERING INVERTED.** This used to assert `declared > measured`:
        // the 18-byte FS record overstated even the dearest packed wire record
        // (13.125 B), so the derived counter was a safe upper bound. The
        // cast-record compaction took the FS record to 9 B for FP8, which sits
        // INSIDE the wire's range — so which figure is larger now depends on the
        // MAGNITUDES a step reveals, and this fixture's are large enough to put
        // the wire above. Pinned as the structural fact rather than as this
        // fixture's accident, because it is the structural fact that makes every
        // "FS bytes bound wire bytes" projection wrong.
        assert!(
            (wire.fs_record_bytes as f64) < wire.max_bytes_per_record(),
            "the FS record ({} B) must sit inside the wire's range for the note above to hold",
            wire.fs_record_bytes,
        );
    }

    /// The adversarial arm the shell gate runs, as a test: a mutated published
    /// post-update weight value must NOT verify. A gate whose assertion cannot
    /// be made to fire is not asserting anything.
    #[test]
    fn a_tampered_post_update_weight_does_not_verify() {
        let mut c = Cfg::tiny();
        c.tamper_wprime = Some(0);
        assert!(!run(&c).verified, "a mutated wprime_at[0] MUST be rejected");
    }

    /// `Joins::NO_CHAIN` presented as a full proof must be refused
    /// (TRAIN_PORT_PLAN I3 / `VerifyPolicy::require_all_joins`).
    #[test]
    fn a_no_chain_proof_is_refused_through_the_public_entry_point() {
        let mut c = Cfg::tiny();
        c.joins_no_chain = true;
        assert!(!run(&c).verified, "a NO_CHAIN proof MUST NOT verify as a full proof");
    }

    fn real_1b() -> ModelDims {
        ModelDims {
            n_layers: 16,
            n_s_vars: 5,
            n_model_vars: 11,
            n_ff_vars: 13,
            n_dim_vars: 6,
            n_q_heads: 32,
            n_kv_heads: 8,
            n_vocab_vars: 17,
        }
    }

    fn proj_of(d: &ModelDims) -> zkml_proto::resident::mlp::sound::TrainingRevealProjection {
        zkml_proto::resident::mlp::sound::training_reveal_projection(
            zkml_proto::resident::mlp::sound::TrainingRevealDims {
                n_s_vars: d.n_s_vars,
                n_model_vars: d.n_model_vars,
                n_ff_vars: d.n_ff_vars,
                n_dim_vars: d.n_dim_vars,
                n_vocab_vars: d.n_vocab_vars,
                n_q_heads: d.n_q_heads,
                n_kv_heads: d.n_kv_heads,
                layers: d.n_layers,
                tied_embedding: true,
                            },
        )
    }

    /// The same term table `preflight_memory` uses, so a change to one fails here.
    fn resident_bytes(d: &ModelDims) -> usize {
        let p = proj_of(d);
        let per = 3 + 8 + 16 + p.master_tie_ram_bytes / p.params.max(1);
        p.params * per
    }

    /// The preflight must REFUSE when the modelled requirement does not fit, and
    /// say so instead of letting the OOM killer be the error message.
    ///
    /// The budget here is 40 GiB, not the 53 GiB of the box that died. That is a
    /// deliberate change and it records a real loss of predictive power: with
    /// `Master.field`, the duplicate `msg` and the duplicate `fp8` deleted, the
    /// floor is 43 B/param = 49.7 GiB at real tied-1B — BELOW that box, so at
    /// 53 GiB this gate would no longer fire at all. See
    /// `the_resident_floor_no_longer_explains_the_57gb_oom_on_its_own`.
    #[test]
    #[should_panic(expected = "MEMORY PREFLIGHT REFUSED")]
    fn the_preflight_refuses_real_1b_dims_that_cannot_fit() {
        let mut c = Cfg::tiny();
        c.dims = real_1b();
        c.mem_budget_gib = Some(40.0);
        preflight_memory(&c, &real_1b());
    }

    /// ...and must NOT refuse a config that fits, or the ladder is unrunnable.
    ///
    /// Asserts the modelled requirement, not just "did not panic": a smoke test
    /// with a 1 GiB budget against a 10 kB fixture cannot detect an overcount of
    /// anything smaller than 1 GiB, which is every overcount that matters.
    #[test]
    fn the_preflight_passes_the_fixture_shape_and_models_it_at_43_bytes_per_param() {
        let c = Cfg::tiny();
        let p = proj_of(&c.dims);
        assert_eq!(p.params, 160, "the fixture's padded params");
        // 3 caller fp8 + 8 the master (owned by LigeroProverState.msg, read via
        // Master::wide()) + 16 encoded_col + 16 tie RAM = 43.
        //
        // WAS 62. The three that went are `Master.field` (8, written and never
        // read), the SECOND copy of the master that `commit(&wide)` made for
        // `LigeroProverState.msg` (8, byte-for-byte identical to `Master.wide`),
        // and `Master.fp8` (3, `to_vec()` of the caller's own live shadow).
        // None was overhead anybody had chosen; all three were lifetime
        // accidents of constructors that took slices and structs that wanted
        // owners.
        assert_eq!(resident_bytes(&c.dims), 160 * 43, "the resident model");
        let mut c2 = c.clone();
        c2.mem_budget_gib = Some(1.0);
        preflight_memory(&c2, &c2.dims.clone()); // must not panic
    }

    /// THE FLOOR NO LONGER EXPLAINS THE 57 GB OOM ON ITS OWN — and that is a
    /// finding, not a regression.
    ///
    /// History: the original 3-term floor gave 31.22 GiB and "fitted" the box
    /// that died, so it explained nothing. Counting the four duplicate host
    /// copies took it to 62 B/param = 71.69 GiB, which exceeded the box's ~53 GiB
    /// and DID explain it. Deleting two of those four copies is a real saving —
    /// and it takes the floor back down to 43 B/param = 49.7 GiB, which is
    /// BELOW 53 GiB. The floor is now silent on the 57 GB OOM.
    ///
    /// What explains it instead is MEASUREMENT: peak RSS on the real shape is
    /// ~36 GiB + ~3.4 GiB/layer, so L=16 needs ~90 GiB and L=8 ~63 GiB — both far
    /// above this floor, because the floor omits the L-INDEPENDENT head/embed
    /// working set (the unembedding transposes, `grad_w_unemb`, the commit's own
    /// row-major codeword) that no dims-derived term table has ever counted.
    ///
    /// This test pins BOTH halves so neither can drift silently: the floor's
    /// value, and the fact that it is now below the box that died.
    #[test]
    fn the_resident_floor_no_longer_explains_the_57gb_oom_on_its_own() {
        let g = gib(resident_bytes(&real_1b()));
        assert!((g - 49.72).abs() < 0.05, "tied-1B resident floor moved: {g:.2} GiB");
        assert!(
            g < 57.0,
            "the floor is BELOW the box that died ({g:.2} GiB) — quote MEASURED peak RSS, not \
             this, when asking whether a rung fits"
        );
        // The old 3-term floor was lower still, which is why it was replaced.
        let p = proj_of(&real_1b());
        let strict = p.params * (8 + 3) + p.master_tie_ram_bytes;
        assert!(gib(strict) < g, "the strict floor is still the weakest bound, as recorded");
    }
}
