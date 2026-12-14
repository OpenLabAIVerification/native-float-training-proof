//! #21: WHOLE-MODEL end-to-end proven SGD step on REAL Llama-3.2-1B weights.
//!
//! Replaces the 16× per-layer extrapolation of `stark_train_step_bench` with the
//! true number: load the `ZKLL3C` checkpoint, run the faithful forward over all
//! 16 layers, take a next-token CE loss at the head, run the whole in-field
//! backward (head → FaithfulLayerBwd loop → embedding scatter), and prove ONE
//! `prove_model_faithful_gqa_full_sgd_ext` step — every weight in the model
//! (embedding + 7·16 layer masters + W_unemb) updates in one proof.
//!
//!   ZKML_LLAMA_ZKLL=~/llama32-1b.zkll cargo run --release --example stark_train_model_bench
//!   cargo run --release --example stark_train_model_bench -- small   # synthetic smoke (L=2, tiny dims)
//!
//! The real-width run uses a pre-existing historical checkpoint. Its exporter is
//! preserved at `full_zkp_training@5a96b5bc:cpu/python/export_llama.py`.
//! The pinned CPU training quickstart prepares separate private inputs.
//!
//! # THIS BENCH IS PROVE-ONLY. It does not verify anything. (2026-08-04)
//!
//! It used to end with a `VERIFY  <ms>` line, produced by
//! `stark::model::backward_ext::verify_model_faithful_gqa_full_sgd_ext`. That
//! function has been DELETED, because in the commitment sense it was not a
//! verifier: its `pcs` parameter was declared and never read (a
//! `LigeroPcs { queries: 0 }` — a scheme that refuses everything — was ACCEPTED
//! on every fixture), the `W'` opening points it "checked" were drawn from THIS
//! FILE's `ark_std::test_rng()` and handed unchanged to both prove and verify,
//! and its per-layer "verify params" were `&awit.rope_c`, `&awit.tables`,
//! `&awit.mask`, `&mwit.table` — the prover's own witness. It validated no
//! exponent and could not reject a malformed `lr`. See `VERIFIER_BOUNDARY.md`
//! §3 and the tombstone in `src/stark/model/backward_ext.rs`.
//!
//! So the timing it printed measured a claim-reducer, not a verification, and
//! reporting it next to a prove time overstated what the harness established.
//! The bench now prints the reduction cost only, and says so.
//!
//! The SOUND whole-step verifier is
//! `resident::model::train_sound::verify_train_step_sound`, benchmarked by
//! `examples/resident_sound_train_bench.rs`. For a committed-anchor cost on THIS
//! path, `ZKML_MEASURE_COMMIT=1` (below) still commits every master and opens it
//! at every reduced claim point, asserting the opened value equals the claim —
//! which is the piece of real PCS work the deleted verifier never did.
//!
//! Semantics notes (measurement-honest, fidelity refinements documented):
//!   * masters are initialized FROM the checkpoint (master = fp8/bf16 value on the
//!     fine grid), i.e. this is step 0 of a fine-tune;
//!   * the CE softmax digitizes the logits with the same WideExp config the unit
//!     tests use — a logits-requant step for HF-matching loss values is a noted
//!     follow-up; the proof cost (digit tables, CE-grad reduction, matmuls) is
//!     identical either way;
//!   * padded vocab columns and padded sequence positions participate in the
//!     (self-consistent, proven) computation; loss masking is a follow-up.

use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::{Duration, Instant};
use zkml_proto::bf16::Bf16;
use zkml_proto::dyadic::Dyadic;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::{Goldilocks, Goldilocks2};
use zkml_proto::hash_pcs::{MultilinearPcsProve, LigeroPcs};
use zkml_proto::matmul::{matmul, EvalClaim, Matrix};
use zkml_proto::mixed::RESCALE_TARGET;
use zkml_proto::rope::RopeConfig;
use zkml_proto::stark::norm::RmsNormParams;
use zkml_proto::stark::norm::RmsNormProve;
use zkml_proto::stark::weights::{StarkLlama, StarkLlamaLayer};
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::transpose::transpose_evals;
use zkml_proto::wide::{fixed_point_to_field, pow2};
use zkml_proto::wide_exp::WideExpTables;
use zkml_proto::{
    profile, stark::attn::faithful_ext as attnf, stark::mlp::backward_ext as mlpb, stark::mlp::faithful_ext as mlpf,
    stark::model::backward_ext as modelb,
};

type B = Goldilocks;
type E = Goldilocks2;

/// MEASURED single-thread Goldilocks multiply-add rate, taken IN-PROCESS right
/// after the prove pass. This is the unit the M0-A cost model is denominated in:
/// `K = core-seconds x this / elements`.
///
/// Measuring it here rather than in a separate binary is deliberate. This laptop
/// runs `powersave` + `energy_performance_preference=power` on a hybrid
/// (6 P-core / 10 E-core) part, so the achieved clock swings several-fold with
/// thermal and scheduling state; a calibration taken minutes later on a cold
/// core would not describe the machine the prover just ran on. Best-of-`reps` is
/// reported (the least-throttled, least-contended sample). Override with
/// ZKML_FIELD_OPS_PER_SEC.
fn field_ops_per_core_sec() -> f64 {
    if let Some(v) = std::env::var("ZKML_FIELD_OPS_PER_SEC").ok().and_then(|v| v.parse::<f64>().ok()) {
        return v;
    }
    const LANES: usize = 8;
    let iters = 1usize << 22;
    let mut best = 0.0f64;
    for _ in 0..5 {
        let mut acc = [B::from(3u64); LANES];
        let m = [B::from(0x9E3779B97F4A7C15u64); LANES];
        let a = [B::from(0x1234567u64); LANES];
        let t0 = Instant::now();
        for _ in 0..iters {
            for l in 0..LANES {
                acc[l] = acc[l] * m[l] + a[l];
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&acc);
        best = best.max((iters * LANES) as f64 / dt);
    }
    best
}

fn ff(v: &[Fp8]) -> Vec<B> {
    use rayon::prelude::*;
    v.par_iter().map(|q| q.to_field::<B>()).collect()
}

/// The head norm's `in_frac`, by the same rule every layer site uses
/// (`stark::layer_ext::bf16_vec_frac`, which is `scale::realized_frac`). This was
/// a hand-rolled fourth copy that read the format's UNREDUCED frac; see that
/// function's note for why the realized one is the RMSNorm's question.
fn bf16_inf(x: &[Bf16]) -> u32 {
    zkml_proto::scale::realized_frac(x).get().max(1)
}

/// Per-row RMSNorm wide values (the shared proof-matching recipe).
fn rmsnorm(x: &[B], x_real: &[f64], rms: &RmsNormParams, s: usize, dm: usize, nm: usize) -> Vec<B> {
    let ms_frac = 2 * rms.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut n = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        for c in 0..dm {
            n[r * dm + c] = x[r * dm + c] * rf;
        }
    }
    n
}

/// d-RMSNorm VJP (matching the forward's rsqrt witness).
fn drmsnorm(grad_normed: &[B], x: &[B], x_real: &[f64], rms: &RmsNormParams, s: usize, dm: usize, nm: usize) -> Vec<B> {
    let ms_frac = 2 * rms.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut grad_x = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm {
            grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * x[r * dm + c];
        }
    }
    grad_x
}

/// Synthetic model shape. Defaults reproduce the original tiny smoke
/// (dm=4, dh=4, dff=8, vocab=8, 2q/2kv, L=2); every field is env-overridable so
/// the M0-B `d_model` scaling sweep can hold `d_head`/seq/L fixed and grow `d`.
#[derive(Clone, Copy, Debug)]
struct SynthDims {
    nm: usize,   // log2 d_model
    nd: usize,   // log2 d_head
    nf: usize,   // log2 d_ff
    nvoc: usize, // log2 vocab
    nq: usize,   // q heads
    nkv: usize,  // kv heads
    n_layers: usize,
}

fn env_usize(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

impl SynthDims {
    /// Tiny smoke defaults + env overrides. When `ZKML_DM_VARS` is set and the
    /// head counts are not, the GQA structure follows the Llama convention:
    /// `d_head` fixed, `n_q_heads = d_model / d_head`, `n_kv_heads = n_q / 4`
    /// — i.e. width grows by adding heads, exactly what the 1/d law is about.
    fn from_env() -> Self {
        let nd = env_usize("ZKML_HEAD_VARS").unwrap_or(2);
        // ONE read decides both the width and whether the scaled-width head law
        // applies. It used to be two — `env_usize(..)` for `nm` and a separate
        // `var("ZKML_DM_VARS").is_ok()` for `scaled` — which disagreed for every
        // value that does not parse: `ZKML_DM_VARS=wide` gave the DEFAULT width
        // 2^2 wearing the scaled GQA head law. `0` is deliberately NOT special
        // here (issue #10's rule is for boolean switches): it is a legitimate,
        // if degenerate, `d_model = 2^0`, and it still scales.
        let nm_env = env_usize("ZKML_DM_VARS");
        let scaled = nm_env.is_some();
        let nm = nm_env.unwrap_or(2);
        let (dm, dh) = (1usize << nm, 1usize << nd);
        let (dq, dkv) = if scaled { ((dm / dh).max(1), (dm / dh / 4).max(1)) } else { (2, 2) };
        SynthDims {
            nm,
            nd,
            nf: env_usize("ZKML_FF_VARS").unwrap_or(if scaled { nm + 2 } else { 3 }),
            nvoc: env_usize("ZKML_VOCAB_VARS").unwrap_or(3),
            nq: env_usize("ZKML_Q_HEADS").unwrap_or(dq),
            nkv: env_usize("ZKML_KV_HEADS").unwrap_or(dkv),
            n_layers: env_usize("ZKML_LAYERS").unwrap_or(2),
        }
    }
}

/// A synthetic `StarkLlama` at the requested shape.
///
/// Magnitudes matter for representability, not for timing: the LM head's
/// wide-exp softmax needs `logits_real` to be an exact dyadic whose
/// (frac + magnitude) fits `MAX_SMAX_BITS = 60`. bf16 has an 8-bit exponent, so
/// a single near-zero embedding would push the whole tensor's finest frac past
/// the budget; we therefore floor the embedding magnitude (sign preserved). This
/// is a *representability* guard, not a timing one — the prover's cost is
/// value-independent apart from lookup-table dedup.
fn synthetic_model(dims: SynthDims, rng: &mut impl ark_std::rand::Rng) -> StarkLlama {
    let SynthDims { nm, nd, nf, nvoc, nq, nkv, n_layers } = dims;
    let (dm, dh, dff, voc) = (1usize << nm, 1usize << nd, 1usize << nf, 1usize << nvoc);
    // 1/sqrt(fan_in) init (and `1/n_heads` on the output projections, which SUM
    // into the residual stream). Without it the synthetic activations grow with
    // width and head count, and the LM head's logit SPAN blows the wide-exp digit
    // budget — a harness artefact that would otherwise look like a representation
    // wall. `fan` is the contracted dimension of the matrix being built.
    let mk_fp8 = |n: usize, fan: usize, gain: f64, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<Fp8>) {
        let sd = gain / (fan as f64).sqrt();
        let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * 2.0 * sd).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        (s, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect())
    };
    let inv_heads = 1.0 / nq as f64;
    let layers = (0..n_layers)
        .map(|_| {
            let (s_wq, _) = mk_fp8(dm * dh, dm, 1.0, rng);
            let wq: Vec<Vec<Fp8>> = (0..nq).map(|_| mk_fp8(dm * dh, dm, 1.0, rng).1).collect();
            let wo: Vec<Vec<Fp8>> = (0..nq).map(|_| mk_fp8(dh * dm, dh, inv_heads, rng).1).collect();
            let wk: Vec<Vec<Fp8>> = (0..nkv).map(|_| mk_fp8(dm * dh, dm, 1.0, rng).1).collect();
            let wv: Vec<Vec<Fp8>> = (0..nkv).map(|_| mk_fp8(dm * dh, dm, 1.0, rng).1).collect();
            let (s_gate, w_gate) = mk_fp8(dm * dff, dm, 1.0, rng);
            let (s_up, w_up) = mk_fp8(dm * dff, dm, 1.0, rng);
            let (s_down, w_down) = mk_fp8(dff * dm, dff, 1.0, rng);
            StarkLlamaLayer { wq, wk, wv, wo, w_gate, w_up, w_down, s_wq, s_wk: s_wq, s_wv: s_wq, s_wo: s_wq, s_gate, s_up, s_down }
        })
        .collect();
    let tok_emb: Vec<Bf16> = (0..voc * dm)
        .map(|_| {
            let v = (f64::rand(rng) - 0.5) * 2.0;
            // magnitude floor 2^-4 → bf16 frac ≤ 12 (see doc comment)
            Bf16::quantize(if v.abs() < 0.0625 { 0.0625f64.copysign(v) } else { v })
        })
        .collect();
    let (s_unemb, w_unemb) = mk_fp8(dm * voc, dm, 1.0, rng);
    let ntok = 8.min(voc);
    StarkLlama {
        n_layer: n_layers, n_model_vars: nm, n_ff_vars: nf, n_vocab_vars: nvoc, n_seq_vars: 2, n_q_heads: nq,
        n_kv_heads: nkv, n_head_vars: nd, rope_theta: 10000.0, rope_scaling: None, s_unemb, tok_emb, w_unemb,
        layers, tokens: (0..ntok).collect(), real_len: ntok, ref_argmax: 0, active_vocab: voc,
    }
}

/// The LOGITS' OWN dyadic scale: the frac the wide-exp config must be stated at,
/// plus the span/magnitude diagnostics that decide whether the digit and `s_max`
/// budgets are met.
#[derive(Clone, Debug)]
struct HeadScale {
    lf: u32,         // smallest frac at which every logit is an exact dyadic
    span_bits: u32,  // bits needed by (max - min) — sizes `num_digits`
    smax_bits: u32,  // bits needed by |max| — must stay under MAX_SMAX_BITS = 60
    lo: i128,        // min logit mantissa at `lf`
    hi: i128,        // max logit mantissa at `lf`
}

/// The smallest `f` at which EVERY value is `int·2^-f` with `|int| < 2^MAG_BITS`.
/// Mirror of the (test-only) `stark::model::backward_ext::finest_frac_bounded`:
/// bounding the magnitude below the field size is what makes the search find the
/// data's real dyadic denominator instead of returning a vacuous 0.
///
/// TWO THINGS ARE LOAD-BEARING AND COUPLED (M0_REVIEW claim 6):
///
///  * the CAP. The test helper uses 48; at real widths the LM-head logits
///    legitimately need more (their frac is `bf16_frac(x_final) + r_frac +
///    fp8_frac`, and the first term is a MAX over `s·d` bf16 activations, so it
///    creeps up with width). 62 is the value validated end-to-end on the real
///    Llama-3.2-1B checkpoint.
///  * the CONJUNCTION. Over Goldilocks (p ≈ 2^64) a cap of 62 makes the
///    per-element probe nearly VACUOUS: a value that is not a dyadic at `f` still
///    passes with probability ~2^63/p ≈ 1/2, so a per-element "smallest f that
///    works for THIS element, then take the max" search aliases immediately and
///    returns a far too small `lf` — the wide-exp config is then stated at a
///    scale the logits do not live at. The M0-B branch's independent port used a
///    per-element search and therefore had to drop the cap to 56; merging its
///    form with this cap reproduced exactly that failure (logit span 64 bits at
///    frac 16 on a config that works at frac 48). The `.all()` form below is what
///    makes the 62 cap safe: an alias must hit every one of `s·V` elements at the
///    same `f`.
fn finest_frac_bounded(v: &[B]) -> u32 {
    use rayon::prelude::*;
    const MAG_BITS: u32 = 62;
    (0..=62u32)
        .find(|&f| v.par_iter().all(|x| zkml_proto::wide::decompose_exact_dyadic::<B>(*x, f, MAG_BITS).is_some()))
        .expect("values are a bounded dyadic (magnitude < 2^{MAG_BITS}) at some frac <= 62")
        .max(1)
}

/// Measure the head scale and assert the two budgets. Cheap relative to the
/// prove pass (one parallel frac search + one pass for min/max), which is what
/// makes the `headprobe` argument a useful pre-flight on a new checkpoint.
fn head_scale(logits: &[B]) -> HeadScale {
    use rayon::prelude::*;
    let lf = finest_frac_bounded(logits);
    let ints: Vec<i128> = logits
        .par_iter()
        .map(|&x| match zkml_proto::wide::decompose_exact_dyadic::<B>(x, lf, 63) {
            Some((true, m)) => -(m as i128),
            Some((false, m)) => m as i128,
            None => unreachable!("exact dyadic at lf"),
        })
        .collect();
    let lo = ints.iter().copied().min().unwrap_or(0);
    let hi = ints.iter().copied().max().unwrap_or(0);
    let span_bits = 128 - ((hi - lo).max(1) as u128).leading_zeros();
    let smax_bits = 128 - ints.iter().map(|z| z.unsigned_abs()).max().unwrap_or(1).max(1).leading_zeros();
    assert!(span_bits < 62, "logit span needs {span_bits} bits at frac {lf} — over the digit budget");
    assert!(smax_bits < 60, "logit magnitude needs {smax_bits} bits at frac {lf} — over the s_max budget");
    HeadScale { lf, span_bits, smax_bits, lo, hi }
}

/// LM-head wide-exp config + tables sized from the LOGITS' OWN dyadic scale.
///
/// Port of the (test-only) `stark::model::backward_ext::lm_head_wide_exp`. Using
/// `AttentionConfig::..::exp_cfg` here — which the bench used to do — declares
/// the wrong `frac_bits`, so `score_digits` reinterprets the logits at a scale
/// they do not live at; over Goldilocks that used to go through silently as
/// pseudo-random ~2^63 deltas (i.e. a proof about a DEGENERATE softmax), and
/// since the `MAX_SMAX_BITS` guard landed it panics instead.
fn lm_head_wide_exp(logits: &[B], s: usize, v: usize, hs: &HeadScale) -> (WideExpTables<B>, Vec<i128>, Vec<u128>) {
    assert_eq!(logits.len(), s * v, "logits shape");
    let num_digits = hs.span_bits.div_ceil(8).max(4);
    let cfg =
        zkml_proto::wide_exp::WideExpConfig { digit_bits: 8, num_digits, frac_bits: hs.lf.max(1), out_frac_bits: 30 };
    if zkml_proto::runtime::flag("ZKML_HEAD_SCALE_DEBUG") {
        println!(
            "  [head scale] logits frac {}, span {} bits, |max| {} bits, digits {num_digits}",
            hs.lf, hs.span_bits, hs.smax_bits
        );
    }
    let tables = WideExpTables::<B>::new(cfg);
    let (mut exp_int, mut sum_exp_int) = (vec![0i128; s * v], vec![0u128; s]);
    for i in 0..s {
        let (_m, digits) = zkml_proto::wide_exp::score_digits(&logits[i * v..(i + 1) * v], &cfg);
        for j in 0..v {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * v + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    // Non-degeneracy: a wrong-scaled cfg maps most of the vocabulary to exp == 0,
    // which would turn the measured proof into a proof about a point mass.
    for i in 0..s {
        let row = &exp_int[i * v..(i + 1) * v];
        let live = row.iter().filter(|&&e| e != 0).count();
        assert!(live * 2 > v, "degenerate softmax on row {i}: {live}/{v} nonzero exp entries");
    }
    (tables, exp_int, sum_exp_int)
}

fn main() {
    // FIRST statement: size the global rayon pool from the CONTAINER's cgroup
    // quota rather than the host's core count. This bench is the one whose
    // matched 1-thread/all-thread pair calibrates K_prove, so its thread count
    // must be a measured fact, not `nproc`'s guess. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "small");
    // `noverify` is now a NO-OP, accepted only so the command lines recorded in
    // COST_MODEL.md still run verbatim. This bench never verifies (module docs).
    if args.iter().any(|a| a == "noverify") {
        eprintln!(
            "note: `noverify` is a no-op — this bench is prove-only since the host whole-step \
             verifier was deleted (VERIFIER_BOUNDARY.md 3)."
        );
    }
    profile::set_enabled(true);
    zkml_proto::ozaki_int8::reset_stats(); // A2 real-dim slice counts (ZKML_OZAKI_STATS)
    let mut rng = test_rng();
    let pcs = LigeroPcs { queries: 40 };
    let ms = |d: Duration| d.as_secs_f64() * 1e3;

    // ---- load ----
    let t0 = Instant::now();
    let mut model = if small {
        synthetic_model(SynthDims::from_env(), &mut rng)
    } else {
        let path = std::env::var("ZKML_LLAMA_ZKLL").unwrap_or_else(|_| "llama32-1b.zkll".into());
        zkml_proto::stark::weights::load_file(&path).expect("read .zkll (set ZKML_LLAMA_ZKLL)")
    };
    // Optional layer truncation (ZKML_LAYERS=N): proves the SGD step on the first
    // N transformer layers + the full CE head. The proof is a valid SGD-step proof
    // for the truncated model (no HF-fidelity assertion in the training bench), so
    // this yields an end-to-end VERIFYING run that fits a smaller host-RAM cap
    // while still exercising the head (2^28) and per-layer master casts. Prove time
    // extrapolates as head + N·per-layer.
    // Full (pre-truncation) layer count — the config the FP8-native baseline was
    // measured at. The honest apple-to-apple ratio requires the proven run to use
    // the FULL model (and the baseline's seq); a truncated run proves LESS work,
    // so dividing it by the full-model native is flattering (see report below).
    let full_nl = model.n_layer;
    if let Ok(n) = std::env::var("ZKML_LAYERS") {
        if let Ok(n) = n.parse::<usize>() {
            let n = n.min(model.layers.len());
            model.layers.truncate(n);
            model.n_layer = n;
        }
    }
    let load_t = t0.elapsed();
    let (nm, nd, nf, nvoc) = (model.n_model_vars, model.n_head_vars, model.n_ff_vars, model.n_vocab_vars);
    let (nq, nkv, nl) = (model.n_q_heads, model.n_kv_heads, model.n_layer);
    // seq window = 2^ns (default 32, the proven pipeline's padded prompt). Override
    // with ZKML_SEQ_VARS to probe how the prove-time cost model shifts with seq
    // length (the O(n) operand/cast builds grow while per-call overhead is fixed).
    let ns = std::env::var("ZKML_SEQ_VARS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if small { 2usize } else { 5usize });
    let (s, dm, dff, voc) = (1usize << ns, 1usize << nm, 1usize << nf, 1usize << nvoc);
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let softmax_frac = 20u32;
    println!(
        "whole-model proven SGD step: L={nl}, seq {s}, d_model {dm}, d_ff {dff}, vocab {voc}, {nq}q/{nkv}kv  [{}]",
        if small { "synthetic smoke" } else { "REAL Llama-3.2-1B" }
    );

    // ---- forward (faithful, proof-matching) ----
    // M0-A: core-seconds, not wall-seconds, are the cost-model currency (a phase
    // that runs 3 s on 22 rayon threads costs ~66 core-seconds). `process_cpu_secs`
    // brackets each phase with the process CPU clock (utime+stime, all threads).
    let cpu = || profile::process_cpu_secs().unwrap_or(0.0);
    let cpu_wit0 = cpu();
    let t0 = Instant::now();
    let mut x0_bf16: Vec<Bf16> = Vec::with_capacity(s * dm);
    for p in 0..s {
        let t = model.tokens.get(p).copied().unwrap_or(0);
        x0_bf16.extend_from_slice(&model.tok_emb[t * dm..(t + 1) * dm]);
    }
    // ---- THE RESIDUAL STREAM ON THE GRID RMSNorm CAN ACTUALLY CERTIFY --------
    //
    // THE MODEL, STATED. Every RMSNorm reads `Σx²` at `ms_frac = 2·in_frac +
    // n_col` and clause (2a) requires `ms_frac + 13` to be a width the field can
    // enforce, so at d_model 2048 an RMSNorm input may carry at most
    // `RmsNormParams::max_in_frac = (62 − 13 − 11)/2 = 19` fractional bits. Real
    // Llama-3.2-1B does not respect that on its own: the bf16 token embedding
    // realizes 21, and after one full layer the residual stream realizes 20. The
    // guard is right to refuse both — `TRAIN_BENCH_REVIVED.md` — so this harness
    // proves a model whose RESIDUAL STREAM IS REQUANTIZED TO THE 2^-19 GRID AT
    // EVERY LAYER BOUNDARY, and says so rather than proving something else
    // quietly.
    //
    // MEASURED on this checkpoint at seq 32: 337 of 65536 embedding entries move,
    // every one of them below 2^-13 against a buffer RMS of 1.77e-2, by at most
    // 2^-20 each — ~1e-11 of the mean square. Per-layer counts are printed below.
    // It changes no element count, no operand shape and no argument structure, so
    // the prove-time cost model is unaffected, which is what this bench measures.
    //
    // WHAT IT IS NOT: a proven cast. Like every other inter-layer link on this
    // host path, the boundary is a witness the prover supplies and the
    // composition chains GRADIENT claims across (`prove_model_faithful_gqa_full_
    // sgd_ext` threads `claim`, not the activation), so the requantization is
    // part of the model this harness states, not part of what it attests. The
    // sound end-state is a residual cast whose target alphabet IS this grid.
    //
    // Deliberately a HARNESS decision: `coarsen_to_frac` is called from no
    // prover. Production RMSNorm must keep refusing a buffer finer than its
    // budget; a caller that wants the statement anyway says so here, where the
    // fidelity cost can be quoted.
    // `ZKML_RS_GRID` overrides the grid, so the ceiling is a SWEEP and not an
    // assertion: at or below `max_in_frac` the step proves, above it clause (2a)
    // refuses. `TRAIN_BENCH_REVIVED.md` §5 records the sweep. Coarser than the
    // budget costs fidelity for nothing, so the default is the budget exactly.
    let rs_budget = std::env::var("ZKML_RS_GRID")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| RmsNormParams::max_in_frac::<B>(nm));
    let mut rs_moved = 0usize;
    let mut rs_sites = 0usize;
    let mut restate = |v: Vec<Bf16>, moved: &mut usize, sites: &mut usize| -> Vec<Bf16> {
        if zkml_proto::scale::realized_frac(&v).get() <= rs_budget {
            return v;
        }
        let c = zkml_proto::scale::coarsen_to_frac(&v, zkml_proto::scale::Frac(rs_budget));
        *moved += v.iter().zip(&c).filter(|(a, b)| a != b).count();
        *sites += 1;
        c
    };
    x0_bf16 = restate(x0_bf16, &mut rs_moved, &mut rs_sites);
    let x0_evals: Vec<B> = x0_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let rope_cfg = RopeConfig {
        theta_base: model.rope_theta,
        llama3_scaling: model.rope_scaling.clone(),
        ..RopeConfig::llama_bf16(ns, nd, 0)
    };
    let mut awits: Vec<attnf::AttnFaithfulWitness> = Vec::with_capacity(nl);
    let mut mwits: Vec<mlpf::MlpFaithfulWitness> = Vec::with_capacity(nl);
    let mut x_bf16 = x0_bf16.clone();
    for l in &model.layers {
        let heads_fp8: Vec<attnf::HeadFp8> =
            (0..nq).map(|h| attnf::HeadFp8 { wq: &l.wq[h], s_wq: l.s_wq, wo: &l.wo[h], s_wo: l.s_wo }).collect();
        let kv_fp8: Vec<attnf::KvFp8> =
            (0..nkv).map(|g| attnf::KvFp8 { wk: &l.wk[g], s_wk: l.s_wk, wv: &l.wv[g], s_wv: l.s_wv }).collect();
        let w_fp8 = attnf::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let awit = attnf::forward(&x_bf16, &w_fp8, &rope_cfg, ns, nm, nd, nq, nkv);
        let x2 = awit.x2_out.clone();
        let mlp_fp8 = mlpf::MlpFp8Weights {
            gate: &l.w_gate, s_gate: l.s_gate, up: &l.w_up, s_up: l.s_up, down: &l.w_down, s_down: l.s_down,
        };
        let mwit = mlpf::forward(&x2, &mlp_fp8, ns, nm, nf);
        x_bf16 = restate(mwit.x3_out.clone(), &mut rs_moved, &mut rs_sites);
        awits.push(awit);
        mwits.push(mwit);
    }
    let fwd_t = t0.elapsed();
    println!(
        "  residual stream restated on the 2^-{rs_budget} grid (RMSNorm budget at n_col={nm}): \
         {rs_sites}/{} boundaries needed it, {rs_moved} entries moved in total",
        nl + 1
    );

    // ---- head: final RMSNorm → logits (virtual fp8 unembed) → next-token CE ----
    let t0 = Instant::now();
    let x_final_bf16 = x_bf16;
    let x_final: Vec<B> = x_final_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = x_final_bf16.iter().map(|q| q.dequantize()).collect();
    // `logits_real` ends up a dyadic at frac `in_frac + r_frac + 2·fp8_frac`, and the
    // wide-exp argument caps `|s_max| < 2^60` (`stark::wide_exp_ext::MAX_SMAX_BITS`).
    // With the real checkpoint's `in_frac = 21` a fixed `r_frac = 16` lands at
    // exactly 60 bits and trips the guard, so the final norm's reciprocal precision
    // is sized to leave ~8 bits of logit-magnitude headroom. `r_frac` only sets how
    // finely 1/rms is represented (>= `accuracy_bits`); it changes no element count
    // and no argument structure, so the measured cost model is unaffected.
    let in_frac_f = bf16_inf(&x_final_bf16);
    let r_frac_f = 34u32.saturating_sub(in_frac_f).clamp(8, 16);
    let rms_f =
        RmsNormParams { n_col: nm, in_frac: in_frac_f, r_frac: r_frac_f, eps_magnitude: 1, accuracy_bits: 8 };
    let nf_wide = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
    let nf_mat = Matrix::new(nf_wide.clone(), ns, nm);
    let nf_t_mat = Matrix::new(transpose_evals(&nf_wide, ns, nm), nm, ns);
    let w_unemb_field = ff(&model.w_unemb);
    let w_unemb_mat = Matrix::new(w_unemb_field.clone(), nm, nvoc);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb_field, nm, nvoc), nvoc, nm);
    let master_unemb = w_unemb_field; // step 0: master initialized from the checkpoint
    let logits_prod = matmul(&nf_mat, &w_unemb_mat); // S×V (integer engine)
    // `nf` and the fp8 unembed are FIELD-EMBEDDED REAL DYADICS (`Dyadic::to_field`
    // returns the value, not its mantissa), so `logits_prod` already sits at the
    // real-logit scale times the fp8 per-tensor rescale `2^s_unemb` — the ONLY
    // exponent to divide back out. The old `in_frac + r_frac + s_unemb` treated
    // `nf`/`W` as integer mantissas and drove `logits_real` to a frac-90 dyadic
    // (a >64-bit numerator, unrepresentable at ANY frac), i.e. a pseudo-random
    // field element; the wide-exp `s_max` guard added in "close the requant/
    // wide-exp reveal gaps" is what finally caught it (this bench panicked in
    // `prove_wide_exp_matrix_ext` on BOTH the real checkpoint and the synthetic
    // smoke). Only the softmax input scale changes: `logits_real := logits_prod·
    // 2^-s_w` and every downstream use of `s_w` is homomorphic in it, so the
    // reduction stays self-consistent — this fixes WHICH numbers the CE sees,
    // not the argument.
    let s_w = model.s_unemb;
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
    // The wide-exp digit config must be stated at the LOGITS' OWN dyadic scale
    // (mirrors `stark::model::backward_ext::lm_head_wide_exp`, which is `cfg(test)`).
    let hs = head_scale(&logits_real);
    println!(
        "  head scales: in_frac {} r_frac {} s_unemb {} -> s_w {s_w};  logits dyadic frac {}, \
         value range [{:.3}, {:.3}], span 2^{}, |s_max| 2^{}",
        rms_f.in_frac,
        rms_f.r_frac,
        model.s_unemb,
        hs.lf,
        hs.lo as f64 / 2f64.powi(hs.lf as i32),
        hs.hi as f64 / 2f64.powi(hs.lf as i32),
        hs.span_bits,
        hs.smax_bits,
    );
    // `headprobe`: stop right after the head-scale diagnostic. A pre-flight on a
    // new checkpoint/shape (does the LM head fit the dyadic budget?) that costs
    // the forward pass only, not the prove pass.
    if args.iter().any(|a| a == "headprobe") {
        return;
    }
    let (tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, voc, &hs);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
    // Next-token targets (padding rows target token 0 — loss masking is a follow-up).
    let target: Vec<usize> = (0..s).map(|p| model.tokens.get(p + 1).copied().unwrap_or(0)).collect();
    let two_f = 1i128 << softmax_frac;
    let inv_sf = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * voc];
    for i in 0..s {
        let dd = sum_exp_int[i] as i128;
        for j in 0..voc {
            let q = zkml_proto::stark::requant_ext::round_div_i128(exp_int[i * voc + j] * two_f, dd);
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * voc + j] = B::from(q as u64) * inv_sf - oh;
        }
    }
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = Matrix::new(grad_logits_prod.clone(), ns, nvoc);
    let grad_nf = {
        // grad_nf = grad_logits_prod · W_unembᵀ (contract vocab; integer engine A·Bᵀ over W's rows).
        let g = zkml_proto::matmul::matmul_fp8_weight_t_witness::<B>(&glp_mat, &model.w_unemb, nm, nvoc);
        // W stored (dm×V) row-major contracts along V only via its columns; the
        // fp8 path above needs (out×k) rows — W_unembᵀ is (V×dm), so contract
        // against the TRANSPOSE instead when shapes differ.
        g.evals
    };
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
    let grad_w_unemb = matmul(&nf_t_mat, &glp_mat); // dm×V (integer engine)
    let head_wit_t = t0.elapsed();

    // ---- backward: FaithfulLayerBwd loop (top-down), dummy-committed AttnWeights ----
    let t0 = Instant::now();
    let (dummy_p, dummy_c) =
        zkml_proto::hash_pcs::MultilinearPcs::<B>::commit(&pcs, &[B::from(0u64), B::from(0u64)], 1);
    let nhv = |n: usize| (usize::BITS - 1 - (n as u32).leading_zeros()) as usize;
    struct LayerW {
        wq_mats: Vec<Matrix<B>>, wo_mats: Vec<Matrix<B>>, wk_mats: Vec<Matrix<B>>, wv_mats: Vec<Matrix<B>>,
        wo_t_mat: Vec<Matrix<B>>,
        master_q: Vec<Vec<B>>, master_o: Vec<Vec<B>>, master_k: Vec<Vec<B>>, master_v: Vec<Vec<B>>,
        s_wq_v: Vec<i32>, s_wo_v: Vec<i32>, s_wk_v: Vec<i32>, s_wv_v: Vec<i32>,
        wgate_fp8_mat: Matrix<B>, wup_fp8_mat: Matrix<B>,
        wgate_t_mat: Matrix<B>, wup_t_mat: Matrix<B>, wdown_t_mat: Matrix<B>,
        master_gate: Vec<B>, master_up: Vec<B>, master_down: Vec<B>,
    }
    let lws: Vec<LayerW> = model
        .layers
        .iter()
        .map(|l| {
            let mats = |v: &[Vec<Fp8>], nr: usize, nc: usize| -> Vec<Matrix<B>> {
                v.iter().map(|f| Matrix::new(ff(f), nr, nc)).collect()
            };
            let wq_mats = mats(&l.wq, nm, nd);
            let wo_mats = mats(&l.wo, nd, nm);
            let wk_mats = mats(&l.wk, nm, nd);
            let wv_mats = mats(&l.wv, nm, nd);
            let wo_t_mat: Vec<Matrix<B>> =
                wo_mats.iter().map(|m| Matrix::new(transpose_evals(&m.evals, nd, nm), nm, nd)).collect();
            let gate_f = ff(&l.w_gate);
            let up_f = ff(&l.w_up);
            let down_f = ff(&l.w_down);
            LayerW {
                master_q: wq_mats.iter().map(|m| m.evals.clone()).collect(),
                master_o: wo_mats.iter().map(|m| m.evals.clone()).collect(),
                master_k: wk_mats.iter().map(|m| m.evals.clone()).collect(),
                master_v: wv_mats.iter().map(|m| m.evals.clone()).collect(),
                s_wq_v: vec![l.s_wq; nq], s_wo_v: vec![l.s_wo; nq], s_wk_v: vec![l.s_wk; nkv], s_wv_v: vec![l.s_wv; nkv],
                wgate_fp8_mat: Matrix::new(gate_f.clone(), nm, nf),
                wup_fp8_mat: Matrix::new(up_f.clone(), nm, nf),
                wgate_t_mat: Matrix::new(transpose_evals(&gate_f, nm, nf), nf, nm),
                wup_t_mat: Matrix::new(transpose_evals(&up_f, nm, nf), nf, nm),
                wdown_t_mat: Matrix::new(transpose_evals(&down_f, nf, nm), nm, nf),
                master_gate: gate_f, master_up: up_f, master_down: down_f,
                wq_mats, wo_mats, wk_mats, wv_mats, wo_t_mat,
            }
        })
        .collect();

    // top-down backward chain: layer nl-1 gets grad_x_final; produces grad_x for the next below.
    let mut lbs: Vec<Option<modelb::FaithfulLayerBwd>> = (0..nl).map(|_| None).collect();
    let mut grad_above = grad_x_final.clone();
    for li in (0..nl).rev() {
        let l = &model.layers[li];
        let lw = &lws[li];
        let attn_w = attnf::AttnWeights {
            wq: attnf::FusedW { heads: &lw.wq_mats, prover: &dummy_p, c: &dummy_c, s: l.s_wq, n_head_vars: nhv(nq) },
            wo: attnf::FusedW { heads: &lw.wo_mats, prover: &dummy_p, c: &dummy_c, s: l.s_wo, n_head_vars: nhv(nq) },
            wk: attnf::FusedW { heads: &lw.wk_mats, prover: &dummy_p, c: &dummy_c, s: l.s_wk, n_head_vars: nhv(nkv) },
            wv: attnf::FusedW { heads: &lw.wv_mats, prover: &dummy_p, c: &dummy_c, s: l.s_wv, n_head_vars: nhv(nkv) },
        };
        let lb = modelb::FaithfulLayerBwd::new(
            &awits[li], &attn_w, &mwits[li], &l.w_gate, l.s_gate, &l.w_up, l.s_up, &l.w_down, l.s_down, &grad_above,
        );
        grad_above = lb.grad_x.clone();
        lbs[li] = Some(lb);
    }
    let grad_x0 = grad_above;
    let layers_bwd_t = t0.elapsed();

    // ---- embedding scatter ----
    let t0 = Instant::now();
    let emb_master: Vec<B> = {
        use rayon::prelude::*;
        model.tok_emb.par_iter().map(|q| q.to_field::<B>()).collect()
    };
    let onehot_e: Vec<B> = {
        let mut oh = vec![B::from(0u64); s * voc];
        for p in 0..s {
            oh[p * voc + model.tokens.get(p).copied().unwrap_or(0)] = B::from(1u64);
        }
        oh
    };
    let onehot_e_t = Matrix::new(transpose_evals(&onehot_e, ns, nvoc), nvoc, ns);
    let grad_x0_mat = Matrix::new(grad_x0.clone(), ns, nm);
    let grad_emb = matmul(&onehot_e_t, &grad_x0_mat); // Vocab×dm, onehot-sparse integer path
    let embed_t = t0.elapsed();

    // ---- W' claims (the statement: updated weights pinned at random points) ----
    let t0 = Instant::now();
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> {
        (0..n).map(|_| E::new(B::rand(rng), B::rand(rng))).collect()
    };
    let mkc = |w: &[B], gw: &[B], nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
        let wprime: Vec<B> = (0..w.len()).map(|i| w[i] - lr * gw[i]).collect();
        let pt = rp(nvv, rng);
        EvalClaim { value: eval_base_at_ext(&wprime, &pt), point: pt }
    };
    struct LayerPrimes {
        wq: Vec<EvalClaim<E>>, wo: Vec<EvalClaim<E>>, wk: Vec<EvalClaim<E>>, wv: Vec<EvalClaim<E>>,
        wgate: EvalClaim<E>, wup: EvalClaim<E>, wdown: EvalClaim<E>,
    }
    let primes: Vec<LayerPrimes> = (0..nl)
        .map(|li| {
            let lw = &lws[li];
            let lb = lbs[li].as_ref().unwrap();
            LayerPrimes {
                wq: (0..nq).map(|h| mkc(&lw.master_q[h], &lb.attn.grad_w_q[h], nm + nd, &mut rng)).collect(),
                wo: (0..nq).map(|h| mkc(&lw.master_o[h], &lb.attn.grad_w_o[h], nd + nm, &mut rng)).collect(),
                wk: (0..nkv).map(|g| mkc(&lw.master_k[g], &lb.attn.grad_w_k[g], nm + nd, &mut rng)).collect(),
                wv: (0..nkv).map(|g| mkc(&lw.master_v[g], &lb.attn.grad_w_v[g], nm + nd, &mut rng)).collect(),
                wgate: mkc(&lw.master_gate, &lb.mlp.grad_w_gate, nm + nf, &mut rng),
                wup: mkc(&lw.master_up, &lb.mlp.grad_w_up, nm + nf, &mut rng),
                wdown: mkc(&lw.master_down, &lb.mlp.grad_w_down, nf + nm, &mut rng),
            }
        })
        .collect();
    let emb_p = mkc(&emb_master, &grad_emb.evals, nvoc + nm, &mut rng);
    let wunemb_p = mkc(&master_unemb, &grad_w_unemb.evals, nm + nvoc, &mut rng);
    let primes_t = t0.elapsed();
    let cpu_wit1 = cpu();

    // ---- assemble the borrowed witness pyramid + PROVE ----
    let head_wit = modelb::ModelHeadBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, rms: rms_f, lr, x_final: &x_final,
        x_final_real: &x_final_real, nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat,
        wunemb_fp8_mat: &w_unemb_mat, wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &model.w_unemb,
        master_unemb: &master_unemb, s_w, master_frac: mf, logits_real: &logits_real, exp_int: &exp_int,
        sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, token_ids: &target, softmax_frac, tables: &tables,
        grad_w_unemb: &grad_w_unemb.evals,
    };
    let embed_wit = modelb::ModelEmbedScatterWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_e_t, grad_x0: &grad_x0_mat,
        grad_emb: &grad_emb.evals,
    };
    let attn_sgd: Vec<attnf::AttnFaithfulGqaMasterSgdWitness> =
        (0..nl).map(|li| lbs[li].as_ref().unwrap().attn.witness(&awits[li], lr)).collect();
    let mlp_sgd: Vec<mlpb::MlpFaithfulBwdSgdWitness> =
        (0..nl).map(|li| lbs[li].as_ref().unwrap().mlp.witness(&mwits[li], lr)).collect();
    let layer_wits: Vec<modelb::FaithfulSgdLayerWitness> = (0..nl)
        .map(|li| {
            let lb = lbs[li].as_ref().unwrap();
            modelb::FaithfulSgdLayerWitness {
                n_s_vars: ns, n_model_vars: nm, attn: &attn_sgd[li], mlp: &mlp_sgd[li],
                grad_x_attn: &lb.attn.bw.grad_x, grad_x2: &lb.grad_x2, grad_x_mlp: &lb.mlp.grad_x, grad_x3: &lb.grad_x3,
            }
        })
        .collect();
    let attn_ws: Vec<attnf::AttnFaithfulGqaMasterWeights> = (0..nl)
        .map(|li| {
            let (l, lw) = (&model.layers[li], &lws[li]);
            attnf::AttnFaithfulGqaMasterWeights {
                wq_fp8_mat: &lw.wq_mats, wq_fp8: &l.wq, master_q: &lw.master_q, s_wq: &lw.s_wq_v, wo_fp8: &l.wo,
                master_o: &lw.master_o, wo_t_mat: &lw.wo_t_mat, s_wo: &lw.s_wo_v, wk_fp8_mat: &lw.wk_mats,
                wk_fp8: &l.wk, master_k: &lw.master_k, s_wk: &lw.s_wk_v, wv_fp8_mat: &lw.wv_mats, wv_fp8: &l.wv,
                master_v: &lw.master_v, s_wv: &lw.s_wv_v, master_frac: mf,
            }
        })
        .collect();
    let mlp_ws: Vec<mlpb::MlpFaithfulBwdSgdWeights> = (0..nl)
        .map(|li| {
            let (l, lw) = (&model.layers[li], &lws[li]);
            mlpb::MlpFaithfulBwdSgdWeights {
                wgate_fp8_mat: &lw.wgate_fp8_mat, wgate_t_mat: &lw.wgate_t_mat, wgate_fp8: &l.w_gate,
                master_gate: &lw.master_gate, s_gate: l.s_gate, wup_fp8_mat: &lw.wup_fp8_mat, wup_t_mat: &lw.wup_t_mat,
                wup_fp8: &l.w_up, master_up: &lw.master_up, s_up: l.s_up, wdown_fp8: &l.w_down,
                master_down: &lw.master_down, wdown_t_mat: &lw.wdown_t_mat, s_down: l.s_down, master_frac: mf,
            }
        })
        .collect();
    let layer_ws: Vec<modelb::FaithfulSgdLayerWeights> =
        (0..nl).map(|li| modelb::FaithfulSgdLayerWeights { attn: &attn_ws[li], mlp: &mlp_ws[li] }).collect();
    let layer_primes: Vec<modelb::FaithfulSgdLayerPrime> = (0..nl)
        .map(|li| modelb::FaithfulSgdLayerPrime {
            wq: &primes[li].wq, wo: &primes[li].wo, wk: &primes[li].wk, wv: &primes[li].wv,
            wgate: &primes[li].wgate, wup: &primes[li].wup, wdown: &primes[li].wdown,
        })
        .collect();

    // ---- BATCHED PROVE SWEEP (ZKML_BATCH=1,8,64) ----------------------------
    // Data-parallel batched training step: cast masters ONCE, B per-seq chains,
    // ONE summed-grad update (prove_model_faithful_gqa_full_sgd_batched_ext). To
    // MEASURE the real-batch prove-time economy without B× the host RAM, all B
    // sequences reference the SAME single-sequence witnesses (prove time is
    // value-independent — the prover runs B full chains regardless), so the
    // measured per-B prove time is faithful to B distinct sequences while peak
    // RAM stays ~one sequence. Reports prove-time + per-token as B grows: the
    // weight-side (all master casts + SGD anchors) amortizes over B while the
    // per-seq activation chain scales, so per-token prove cost should FALL toward
    // the per-seq floor — the exact batch economy the overhead question needs.
    if let Ok(spec) = std::env::var("ZKML_BATCH") {
        let bs: Vec<usize> = spec.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&b: &usize| b >= 1).collect();
        let bs = if bs.is_empty() { vec![1usize, 8, 64] } else { bs };
        println!("\n=== BATCHED prove sweep (shared-witness, prove-time faithful): B = {bs:?} ===");
        println!("  L={nl}, seq {s}, {nq}q/{nkv}kv  (weight-side amortizes over B; per-seq chain scales)");
        let wprime_b = |w: &[B], gw: &[B], b: usize| -> Vec<B> {
            let lrb = lr * B::from(b as u64);
            (0..w.len()).map(|i| w[i] - lrb * gw[i]).collect()
        };
        let mkc_b = |w: &[B], gw: &[B], nvv: usize, b: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
            let pt = rp(nvv, rng);
            EvalClaim { value: eval_base_at_ext(&wprime_b(w, gw, b), &pt), point: pt }
        };
        for &b in &bs {
            // Per-B primes (summed grad = B × single-seq grad, since seqs are shared).
            struct LP { wq: Vec<EvalClaim<E>>, wo: Vec<EvalClaim<E>>, wk: Vec<EvalClaim<E>>, wv: Vec<EvalClaim<E>>, wgate: EvalClaim<E>, wup: EvalClaim<E>, wdown: EvalClaim<E> }
            let lps: Vec<LP> = (0..nl).map(|li| {
                let lb = lbs[li].as_ref().unwrap();
                let lw = &lws[li];
                LP {
                    wq: (0..nq).map(|h| mkc_b(&lw.master_q[h], &lb.attn.grad_w_q[h], nm + nd, b, &mut rng)).collect(),
                    wo: (0..nq).map(|h| mkc_b(&lw.master_o[h], &lb.attn.grad_w_o[h], nd + nm, b, &mut rng)).collect(),
                    wk: (0..nkv).map(|g| mkc_b(&lw.master_k[g], &lb.attn.grad_w_k[g], nm + nd, b, &mut rng)).collect(),
                    wv: (0..nkv).map(|g| mkc_b(&lw.master_v[g], &lb.attn.grad_w_v[g], nm + nd, b, &mut rng)).collect(),
                    wgate: mkc_b(&lw.master_gate, &lb.mlp.grad_w_gate, nm + nf, b, &mut rng),
                    wup: mkc_b(&lw.master_up, &lb.mlp.grad_w_up, nm + nf, b, &mut rng),
                    wdown: mkc_b(&lw.master_down, &lb.mlp.grad_w_down, nf + nm, b, &mut rng),
                }
            }).collect();
            let emb_pb = mkc_b(&emb_master, &grad_emb.evals, nvoc + nm, b, &mut rng);
            let wunemb_pb = mkc_b(&master_unemb, &grad_w_unemb.evals, nm + nvoc, b, &mut rng);
            // B-replicated witnesses (all reference the one built sequence).
            let attn_sgd_b: Vec<Vec<_>> = (0..nl).map(|li| (0..b).map(|_| lbs[li].as_ref().unwrap().attn.witness(&awits[li], lr)).collect()).collect();
            let mlp_sgd_b: Vec<Vec<_>> = (0..nl).map(|li| (0..b).map(|_| lbs[li].as_ref().unwrap().mlp.witness(&mwits[li], lr)).collect()).collect();
            let gxa_b: Vec<Vec<&[B]>> = (0..nl).map(|li| vec![lbs[li].as_ref().unwrap().attn.bw.grad_x.as_slice(); b]).collect();
            let gx2_b: Vec<Vec<&[B]>> = (0..nl).map(|li| vec![lbs[li].as_ref().unwrap().grad_x2.as_slice(); b]).collect();
            let gxm_b: Vec<Vec<&[B]>> = (0..nl).map(|li| vec![lbs[li].as_ref().unwrap().mlp.grad_x.as_slice(); b]).collect();
            let gx3_b: Vec<Vec<&[B]>> = (0..nl).map(|li| vec![lbs[li].as_ref().unwrap().grad_x3.as_slice(); b]).collect();
            let layer_wits_b: Vec<modelb::FaithfulSgdLayerBatchedWitness> = (0..nl).map(|li| modelb::FaithfulSgdLayerBatchedWitness {
                n_s_vars: ns, n_model_vars: nm, attn: &attn_sgd_b[li], mlp: &mlp_sgd_b[li],
                grad_x_attn: &gxa_b[li], grad_x2: &gx2_b[li], grad_x_mlp: &gxm_b[li], grad_x3: &gx3_b[li],
            }).collect();
            let layer_primes_b: Vec<modelb::FaithfulSgdLayerPrime> = (0..nl).map(|li| modelb::FaithfulSgdLayerPrime {
                wq: &lps[li].wq, wo: &lps[li].wo, wk: &lps[li].wk, wv: &lps[li].wv, wgate: &lps[li].wgate, wup: &lps[li].wup, wdown: &lps[li].wdown,
            }).collect();
            let embed_wits_b: Vec<_> = (0..b).map(|_| modelb::ModelEmbedScatterWitness { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_e_t, grad_x0: &grad_x0_mat, grad_emb: &grad_emb.evals }).collect();
            let head_wits_b: Vec<_> = (0..b).map(|_| modelb::ModelHeadBwdSgdWitness {
                n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, rms: rms_f, lr, x_final: &x_final, x_final_real: &x_final_real,
                nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, wunemb_fp8_mat: &w_unemb_mat,
                wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &model.w_unemb, master_unemb: &master_unemb, s_w, master_frac: mf,
                logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
                token_ids: &target, softmax_frac, tables: &tables, grad_w_unemb: &grad_w_unemb.evals,
            }).collect();
            profile::reset();
            let t0 = Instant::now();
            let mut ptb = Transcript::new(b"train-model-batched");
            let (_claims, _proof) = modelb::prove_model_faithful_gqa_full_sgd_batched_ext(
                &embed_wits_b, &emb_pb, lr, &layer_wits_b, &layer_ws, &layer_primes_b, &head_wits_b, &wunemb_pb, &mut ptb,
            );
            let dt = t0.elapsed();
            let toks = (b * s) as f64;
            println!("  B={b:>3}  prove {:>9.1} ms   {:>7.2} ms/token   ({:.0} tok proven)", ms(dt), ms(dt) / toks, toks);
            // Per-stage breakdown (ZKML_BATCH_PROFILE=1) — WHERE the prove time goes,
            // so the dominant lever is grounded in data (GPU-crypto vs witness GEMM
            // vs operand-build vs cast). Prints the top stages by wall time.
            if zkml_proto::runtime::flag("ZKML_BATCH_PROFILE") {
                let mut rep = profile::report();
                rep.sort_by(|a, c| c.1.cmp(&a.1));
                let tot: f64 = ms(dt);
                println!("      --- top prove stages (B={b}) ---");
                for (name, d, cnt) in rep.iter().take(10) {
                    println!("      {:<28} {:>9.1} ms  {:>5.1}%  (x{})", name, ms(*d), 100.0 * ms(*d) / tot, cnt);
                }
            }
        }
        println!("  (per-token prove cost falls as B grows iff weight-side amortization dominates)");
        return;
    }

    // Capture the WITNESS-side profile BEFORE resetting for the prove pass: the
    // `witness.gemm` stage is the exact-integer field GEMM tax (the #17 integer
    // engine on CPU) — the piece Ozaki-I would move to int8 tensor cores. Split =
    // GEMM (Ozaki-I target) vs everything else in the witness (softmax exp / rms
    // rsqrt / rope / dyadic decompose — the non-GEMM residual needing custom int
    // kernels, not Ozaki).
    let witness_gemm_ms: f64 =
        profile::report().iter().find(|(s, _, _)| *s == "witness.gemm").map(|(_, d, _)| ms(*d)).unwrap_or(0.0);

    // Calibrate the field-op rate immediately BEFORE and (in the report) AFTER the
    // prove pass. This laptop runs `powersave` + EPP=`power` on a hybrid 6P/10E
    // part, so the achieved clock moves several-fold with thermal and scheduling
    // state; two brackets bound how much of K's absolute value is machine state.
    let calib_pre = field_ops_per_core_sec();
    profile::reset();
    let cpu_prove0 = cpu();
    let t0 = Instant::now();
    let mut pt = Transcript::new(b"train-model-step");
    // ALWAYS the STREAMING prover with a discard sink: each layer's proof (the
    // O(n) cast-reveal buffers) is dropped as soon as it is built, so prover peak
    // = ONE layer's reveals, not Σ-over-all-layers — which is what lets L=16 / 8B
    // fit under a 57 GB-class host-RAM cap.
    //
    // Until 2026-08-04 this branched: the collecting wrapper
    // (`prove_model_faithful_gqa_full_sgd_ext`) was used when the bench was going
    // to verify, so the whole proof was retained. There is no verify pass any
    // more (see the module docs), so nothing consumes a retained proof and the
    // low-peak path is unconditional. The PROVING WORK IS IDENTICAL either way —
    // the collecting wrapper is literally `_streaming` with a `Vec::push` sink,
    // so the transcript, the challenges and the returned claims are unchanged.
    let (claims, _embed, _head) = modelb::prove_model_faithful_gqa_full_sgd_ext_streaming(
        &embed_wit, &emb_p, &layer_wits, &layer_ws, &layer_primes, &head_wit, &wunemb_p, &mut pt,
        &mut |_i, _lp| { /* dropped — peak bounded to one layer */ },
    );
    let prove_t = t0.elapsed();
    let cpu_prove = cpu() - cpu_prove0;
    let prove_hash = profile::hash_totals();
    let prove_profile = profile::report();
    let prove_cpu_profile = profile::cpu_report();
    let prove_hist: Vec<(&'static str, u64, u64, u128)> = {
        // Snapshot the element histogram before the verify pass overwrites it.
        let mut v = Vec::new();
        for (l, b, n, w) in profile::hist_snapshot() {
            v.push((l, b, n, w));
        }
        v
    };
    // CLAIM-PLUMBING census for the PROVE pass, snapshotted before verify runs.
    // `bkt.claimbatch` is COST_MODEL.md §9.2's per-CALL-bound bucket (30.7 % of
    // prove at K = 644 single-thread vs the matmul sum-checks' 17), so the walk
    // count is the quantity the RLC-fusion lever moves. Printing it here makes
    // the box A/B a direct read: same command on two commits, compare
    // `bkt.claimbatch` core-seconds against the walk total below.
    let prove_claim_walks = profile::claim_batch_totals();
    let prove_claim_sites = profile::claim_batch_sites();

    // ---- sanity: the produced claims match the true MLEs (chain integrity) ----
    assert_eq!(claims.x_final.value, eval_base_at_ext(&x_final, &claims.x_final.point), "x_final");
    assert_eq!(claims.layers[0].a.value, eval_base_at_ext(&x0_evals, &claims.layers[0].a.point), "layer0 input == x0");
    assert_eq!(claims.emb_master.value, eval_base_at_ext(&emb_master, &claims.emb_master.point), "E master");
    for c in claims.wunemb_master.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master (every fused point)");
    }
    for c in claims.layers[0].mlp_masters[2].iter() {
        assert_eq!(c.value, eval_base_at_ext(&lws[0].master_down, &c.point), "layer0 master_down");
    }
    for c in claims.layers[0].attn_master_q[0].iter() {
        assert_eq!(c.value, eval_base_at_ext(&lws[0].master_q[0], &c.point), "layer0 master_q[0]");
    }

    // ---- verify: DELETED 2026-08-04 ----
    //
    // `verify_model_faithful_gqa_full_sgd_ext` used to run here, timed, and the
    // result was printed as `VERIFY <ms>`. That function is gone (see the module
    // docs and the tombstone in src/stark/model/backward_ext.rs). This bench does
    // not verify. The `verify_t` / `verify_cpu` variables are retained at zero so
    // the positional `DSCALE_CSV` schema — which historical sweep logs are parsed
    // against by scripts/dscale_analyze.py — keeps its column count; a zero there
    // already occurred for every `noverify` run in the existing corpus.
    let verify_t = Duration::ZERO;
    let verify_cpu = 0.0f64;

    // ---- #7: honest master COMMIT + OPEN accounting (opt-in, ZKML_MEASURE_COMMIT=1) ----
    //
    // prove-only (above) is the REDUCTION: masters are witnesses, the W'-claims are
    // built at random points via `mkc`, and the reduction returns per-weight master
    // claims WITHOUT committing the masters or opening them against a commitment.
    // The honest DEPLOYABLE cost adds the two omitted PCS pieces:
    //   (a) commit every master ONCE  -> amortized over T steps (#8), so /T,
    //   (b) open each committed master at every reduced claim point EACH step.
    // We commit each master (embedding, per-layer q/k/v/o + gate/up/down, unembed)
    // and open it at every point in its #19-fused claim list (asserting the opened
    // value equals the claim — this also validates the open is sound).
    struct MeasureOut {
        commit_ms: f64,
        open_ms: f64,
        n_masters: usize,
        n_opens: usize,
        total_elems: usize,
        calib: Vec<(usize, f64, f64)>, // (n_vars, commit_ms, open_ms) CPU calibration points (MEDIAN of reps)
        /// (n_vars, every repetition's commit_gpu ms) — MEASURED GPU commit rate.
        /// M0_GPU_REVIEW correction 9 wants the deployable-commit line led with a
        /// rate AND its spread: v1 quoted 11.2 ns/elem from ONE unreplicated
        /// sample. `ZKML_COMMIT_REPS` (default 3) sets the repetition count; the
        /// reporter prints min / median / max and the max÷min spread.
        gpu_calib: Vec<(usize, Vec<f64>)>,
        census: Vec<(usize, usize, usize, usize)>, // (n_vars, #masters, #elems, #opens)
        executed: bool,                // false in calib mode: NO real commit/open ran
    }
    // ZKML_MEASURE_COMMIT=calib runs ONLY the per-element commit/open CALIBRATION
    // (the (a)/(b) full passes over 1.5e9 master elements are hours on CPU and add
    // nothing the calibration does not already give per element).
    let commit_calib_only = std::env::var("ZKML_MEASURE_COMMIT").map(|v| v == "calib").unwrap_or(false);
    let measure = if zkml_proto::runtime::flag("ZKML_MEASURE_COMMIT") {
        // Gather (master field vector, its fused claim list) in the canonical
        // flatten order [embed][per layer q,o,k,v,gate,up,down][unembed].
        let mut masters: Vec<(&[B], &[EvalClaim<E>])> = Vec::new();
        masters.push((&emb_master[..], std::slice::from_ref(&claims.emb_master)));
        for li in 0..nl {
            let lw = &lws[li];
            let lc = &claims.layers[li];
            for h in 0..nq { masters.push((&lw.master_q[h][..], &lc.attn_master_q[h])); }
            for h in 0..nq { masters.push((&lw.master_o[h][..], &lc.attn_master_o[h])); }
            for g in 0..nkv { masters.push((&lw.master_k[g][..], &lc.attn_master_k[g])); }
            for g in 0..nkv { masters.push((&lw.master_v[g][..], &lc.attn_master_v[g])); }
            masters.push((&lw.master_gate[..], &lc.mlp_masters[0]));
            masters.push((&lw.master_up[..], &lc.mlp_masters[1]));
            masters.push((&lw.master_down[..], &lc.mlp_masters[2]));
        }
        masters.push((&master_unemb[..], &claims.wunemb_master));
        let n_masters = masters.len();
        let total_elems: usize = masters.iter().map(|(w, _)| w.len()).sum();
        let n_claim_points: usize = masters.iter().map(|(_, cl)| cl.len()).sum();
        // Per-size census: (n_vars -> #masters, #elements, #opens). The v1 doc
        // applied the 2^24 best-case open rate to every open, but 96% of the opens
        // are on 2^17 masters where the per-element cost is ~3x higher
        // (M0_REVIEW claim 4b). Extrapolation must be size-matched.
        let mut census: std::collections::BTreeMap<usize, (usize, usize, usize)> = Default::default();
        for (w, cl) in &masters {
            let nv = w.len().trailing_zeros() as usize;
            let e = census.entry(nv).or_insert((0, 0, 0));
            e.0 += 1;
            e.1 += w.len();
            e.2 += cl.len();
        }
        let census: Vec<(usize, usize, usize, usize)> =
            census.into_iter().map(|(nv, (m, e, o))| (nv, m, e, o)).collect();

        // (a) commit each master ONCE (the one-time, #8-amortizable cost).
        let t0 = Instant::now();
        let committed: Vec<zkml_proto::hash_pcs::LigeroProverState<B>> = if commit_calib_only {
            Vec::new()
        } else {
            masters
                .iter()
                .map(|(w, _)| {
                    let nv = w.len().trailing_zeros() as usize;
                    zkml_proto::hash_pcs::MultilinearPcs::<B>::commit(&pcs, w, nv).0
                })
                .collect()
        };
        let commit_ms = ms(t0.elapsed());

        // (b) open each committed master at EVERY reduced claim point (per-step).
        let t0 = Instant::now();
        let mut ot = Transcript::new(b"master-open");
        let mut n_opens = if commit_calib_only { n_claim_points } else { 0 };
        for ((w, cl), prover) in masters.iter().zip(committed.iter()) {
            let _ = w;
            for c in cl.iter() {
                let (val, _proof) = pcs.open_ext(prover, &c.point, &mut ot);
                assert_eq!(val, c.value, "committed master opens to the reduced claim value");
                n_opens += 1;
            }
        }
        let open_ms = ms(t0.elapsed());

        // Calibration: commit + single-point open at representative scales, so the
        // 1B projection rests on a MEASURED per-element cost (not tiny-master noise).
        // Commit cost is data-independent (RS-encode + Keccak run regardless), so
        // all-zero vectors give the right rate.
        let mut calib = Vec::new();
        // The points are 2^17/2^20/2^24: 2^17 is where 96% of the real model's
        // opens actually live (M0_REVIEW claim 4b), so a 2^24-only calibration
        // understates the opens by ~3x. Calibrating costs ~a minute, which is
        // dead weight in the d-scaling sweep, so it is opt-in (ZKML_MEASURE_CALIB)
        // — except in `ZKML_MEASURE_COMMIT=calib` mode, where it IS the measurement.
        let calib_pts: &[usize] =
            if commit_calib_only || zkml_proto::runtime::flag("ZKML_MEASURE_CALIB") { &[17, 20, 24] } else { &[] };
        for &nv in calib_pts {
            let zeros = vec![B::from(0u64); 1usize << nv];
            let t0 = Instant::now();
            let (cp, _cc) = zkml_proto::hash_pcs::MultilinearPcs::<B>::commit(&pcs, &zeros, nv);
            let c_ms = ms(t0.elapsed());
            let pt = rp(nv, &mut rng);
            let mut ct = Transcript::new(b"calib");
            let t0 = Instant::now();
            let _ = pcs.open_ext(&cp, &pt, &mut ct);
            let o_ms = ms(t0.elapsed());
            calib.push((nv, c_ms, o_ms));
        }
        // MEASURED GPU commit rate (the DEPLOYABLE commit path) — replaces the
        // projected 8-12x CPU->GPU factor with a real number on this card. Root is
        // bit-exact vs CPU commit, so it is the same commitment, just faster.
        //
        // M0_GPU_REVIEW correction 9 / M0_GPU.md §2.1: v1 published 11.2 ns/elem
        // from a SINGLE timed call. The commit is the largest non-witness bucket
        // (23.0% of the verified 1B run), so its rate must carry a spread.
        // `ZKML_COMMIT_REPS` (default 3) repeats each size after one warm call;
        // the reporter prints min / median / max and max÷min.
        let mut gpu_calib: Vec<(usize, Vec<f64>)> = Vec::new();
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            let reps: usize =
                std::env::var("ZKML_COMMIT_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3usize).max(1);
            for &nv in &[20usize, 24usize, 26usize] {
                let zeros = vec![B::from(0u64); 1usize << nv];
                let _ = pcs.commit_gpu(&zeros, nv, false); // warm
                let mut samples = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let t0 = Instant::now();
                    let _ = pcs.commit_gpu(&zeros, nv, false);
                    samples.push(ms(t0.elapsed()));
                }
                gpu_calib.push((nv, samples));
            }
        }
        Some(MeasureOut { commit_ms, open_ms, n_masters, n_opens, total_elems, calib, gpu_calib, census, executed: !commit_calib_only })
    } else {
        None
    };

    // ---- report ----
    let wit_total = fwd_t + head_wit_t + layers_bwd_t + embed_t;
    println!("\n--- whole-model proven SGD step ---");
    println!("  load checkpoint      {:>10.1} ms", ms(load_t));
    println!("  forward witness      {:>10.1} ms", ms(fwd_t));
    println!("  head bwd witness     {:>10.1} ms", ms(head_wit_t));
    println!("  layers bwd witness   {:>10.1} ms", ms(layers_bwd_t));
    println!("  embed witness        {:>10.1} ms", ms(embed_t));
    println!("  W' claims (stmt)     {:>10.1} ms", ms(primes_t));
    println!("  witness total        {:>10.1} ms", ms(wit_total));
    // Front-1 split: how much of the in-field compute is exact-integer GEMM (Ozaki-I
    // can move to int8 tensor cores -> ~native) vs non-GEMM (softmax/rms/rope/decompose,
    // needs custom int kernels). `witness.gemm` spans BOTH the witness sections AND the
    // W'-claims grad matmuls, so the denominator is (witness + primes), not witness
    // alone. CAVEAT: `witness.gemm` is a wall-clock sum over matmul() calls; matmul runs
    // inside rayon-parallel per-head regions, so under multiple threads it DOUBLE-COUNTS
    // (concurrent calls' wall-times overlap) and reads >100%. Run with RAYON_NUM_THREADS=1
    // for a valid (sequential) fraction. Measured single-threaded seq-32: ~99.7% GEMM.
    let compute_ms = ms(wit_total) + ms(primes_t);
    let wit_nongemm = compute_ms - witness_gemm_ms;
    println!(
        "    witness.gemm       {:>10.1} ms  ({:.0}% of in-field compute; Ozaki-I target){}",
        witness_gemm_ms, 100.0 * witness_gemm_ms / compute_ms.max(1e-9),
        if witness_gemm_ms > compute_ms { "  [>100%: rayon double-count; rerun RAYON_NUM_THREADS=1]" } else { "" }
    );
    println!(
        "    in-field non-gemm  {:>10.1} ms  ({:.0}%; softmax/rms/rope/decompose)",
        wit_nongemm, 100.0 * wit_nongemm / compute_ms.max(1e-9)
    );
    println!("  PROVE                {:>10.1} ms", ms(prove_t));
    for (stage, d, calls) in &prove_profile {
        println!("      {:>8.1} ms  {:>4} calls  {}", ms(*d), calls, stage);
    }
    println!(
        "  VERIFY                    (none) -- this bench is PROVE-ONLY. The host whole-step\n\
         \x20                           \"verifier\" was deleted (it never read its PCS; see\n\
         \x20                           VERIFIER_BOUNDARY.md 3). Sound whole-step verify lives in\n\
         \x20                           examples/resident_sound_train_bench.rs."
    );

    // ================= M0-A per-element cost model (measurement only) =========
    // Everything below is reporting: core-seconds per budget bucket, the element
    // count each bucket processed, and the derived per-element field-op cost K
    // (see CODESIGN_ARCHITECTURE.md §6). Nothing here touches the prover.
    {
        let heads_per_kv = nq / nkv;
        let dh = 1usize << nd;
        // Per-layer ACTIVATION elements (the K denominator): the co-design budget
        // is "field-op equivalents per activation element", and the natural unit is
        // one d_model-wide token slot, i.e. s·dm per layer per pass.
        let act_per_layer = s * dm;
        let attn_quadratic = nq * s * s; // score/prob tensors (per layer)
        println!("\n--- M0-A cost model: shapes ---");
        println!(
            "  L={nl}  seq s={s}  d_model={dm}  d_ff={dff}  vocab={voc}  d_head={dh}  \
             {nq}q/{nkv}kv (group {heads_per_kv})"
        );
        println!(
            "  activation elems/layer  s*dm            = {act_per_layer}\n  \
             attention quadratic     nq*s*s          = {attn_quadratic}\n  \
             head elems              s*vocab         = {}\n  \
             weight elems/layer      (4+3)*proj      = {}\n  \
             total activation elems  L*s*dm          = {}",
            s * voc,
            2 * nq * dm * dh + 2 * nkv * dm * dh + 3 * dm * dff,
            nl * act_per_layer
        );

        // THE RESIDENCY CENSUS. This bench is the Ozaki A/B harness and it
        // printed NOTHING about dispatch — half of why the 2026-08-17 box
        // session could not tell that its five "GPU" arms were CPU arms.
        // Unconditional: a census that is off in the run you needed it in is
        // not a census. On a GPU-free build it says so, which is the honest
        // answer and a different statement from "0% eligible".
        zkml_proto::gpu_dispatch::print_report("stark_train_model_bench");

        println!("\n--- M0-A: PROVE core-seconds ---");
        println!("  prove wall {:.2} s   prove CPU {:.2} core-s   parallelism {:.1}x",
            prove_t.as_secs_f64(), cpu_prove, cpu_prove / prove_t.as_secs_f64().max(1e-9));
        println!("  witness+primes wall {:.2} s   CPU {:.2} core-s",
            (wit_total + primes_t).as_secs_f64(), cpu_wit1 - cpu_wit0);
        println!("  verify wall (none) — prove-only bench; see the VERIFY note above");
        let _ = verify_cpu;
        println!("  fiat-shamir absorbs: {:.2} s (single-thread-equivalent), {:.3} GiB hashed",
            prove_hash.0, prove_hash.1 as f64 / (1u64 << 30) as f64);
        println!("  per-phase core-seconds (timed_cpu, sequential composition points):");
        for (stage, cs, calls) in &prove_cpu_profile {
            println!("      {cs:>9.2} core-s  {calls:>4} calls  {stage}");
        }

        // Buckets: wall share (of the prove wall) scaled by the measured prove
        // parallelism to get core-seconds. The scopes nest inside the phases and
        // inside each other only where noted, so `bkt.*` is a near-partition; the
        // residual line makes any gap explicit.
        let calib_post = field_ops_per_core_sec();
        #[allow(non_snake_case)]
        let FIELD_OPS_PER_CORE_SEC = std::env::var("ZKML_FIELD_OPS_PER_SEC")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.5 * (calib_pre + calib_post));
        println!(
            "\n--- M0-A: field-op calibration (in-process, best of 5, single thread) ---\n  \
             pre-prove {:.1} M/core-s, post-prove {:.1} M/core-s -> using {:.1} M mul+add/core-s ({:.2} ns/op)\n  \
             spread {:.2}x = this laptop's powersave/hybrid clock swing; it bounds K's ABSOLUTE\n  \
             accuracy, not the relative bucket shares.  [1 field op := 1 goldilocks base mul+add]",
            calib_pre / 1e6,
            calib_post / 1e6,
            FIELD_OPS_PER_CORE_SEC / 1e6,
            1e9 / FIELD_OPS_PER_CORE_SEC,
            calib_pre.max(calib_post) / calib_pre.min(calib_post).max(1.0)
        );
        let pw = prove_t.as_secs_f64().max(1e-9);
        let get = |k: &str| prove_profile.iter().find(|(s, _, _)| *s == k).map(|(_, d, n)| (d.as_secs_f64(), *n)).unwrap_or((0.0, 0));
        // DIRECT per-bucket core-seconds (`profile::scope_cpu`). v1 multiplied each
        // bucket's WALL by ONE global parallelism factor; the M0 adversarial review
        // measured effective parallelism spanning 1.5-18.4 ACROSS buckets, which
        // mis-stated K by up to 1.8x in both directions. No global factor now.
        let getc = |k: &str| prove_cpu_profile.iter().find(|(s, _, _)| *s == k).map(|(_, c, _)| *c).unwrap_or(0.0);
        let buckets = [
            "bkt.matmul", "bkt.claimbatch", "bkt.cast", "bkt.nonlin.rmsnorm", "bkt.nonlin.drmsnorm",
            "bkt.nonlin.wideexp", "bkt.nonlin.dsoftmax", "bkt.nonlin.lookup", "bkt.rope", "bkt.elementwise",
            "bkt.sgd",
        ];
        let (mut bkt_sum, mut bkt_cpu_sum) = (0.0, 0.0);
        println!("\n--- M0-A: prove-time by budget bucket (DIRECT core-seconds) ---");
        println!(
            "  {:<22} {:>9} {:>9} {:>7} {:>14} {:>8} {:>11}",
            "bucket", "wall s", "core-s", "par", "elements", "calls", "K (fops/el)"
        );
        for b in buckets {
            let (w, n) = get(b);
            let cs = getc(b);
            bkt_sum += w;
            bkt_cpu_sum += cs;
            let key = format!("{b}.elems");
            let elems: u128 =
                prove_hist.iter().filter(|(l, _, _, _)| *l == key).map(|(_, _, _, wk)| *wk).sum();
            println!(
                "  {:<22} {:>9.2} {:>9.2} {:>6.1}x {:>14} {:>8} {:>11}",
                b, w, cs, if w > 0.0 { cs / w } else { 0.0 }, elems, n,
                if elems > 0 { format!("{:.0}", cs * FIELD_OPS_PER_CORE_SEC / elems as f64) } else { "-".into() }
            );
        }
        println!("  {:<22} {:>9.2} {:>9.2}", "SUM(buckets)", bkt_sum, bkt_cpu_sum);
        println!("  {:<22} {:>9.2} {:>9.2}   (spine plumbing + reveals not inside a bucket)",
            "residual", pw - bkt_sum, cpu_prove - bkt_cpu_sum);
        println!("  NOTE: under rayon these core-seconds BILL SPIN AS ARITHMETIC. Re-run with");
        println!("        RAYON_NUM_THREADS=1 for the spin-free (honest field-op) column.");
        println!("  memo: cast internals — reveal_build {:.2}s / absorb {:.2}s / evals {:.2}s",
            get("cast.reveal_build").0, get("cast.absorb").0, get("cast.evals").0);
        println!("  memo: transcript hashing {:.2} s is INSIDE the buckets above (mostly bkt.cast)", prove_hash.0);
        println!("\n--- M0-A: element histogram (prove pass, work = elements) ---");
        for (l, b, n, w) in &prove_hist {
            println!("      {l:<28} n_vars={b:<3} {n:>7} calls  {w:>16} elements");
        }
    }
    // M0-B: the cast-size histogram separates WEIGHT-sized casts (n_vars ≈
    // log2(d·d_ff), i.e. O(d²) elements) from ACTIVATION-sized ones (n_vars ≈
    // log2(seq·d), O(d)). That split is what decides whether the cast bucket
    // obeys the "linear in tensor elements ⇒ overhead ~1/d" law or is really a
    // per-weight-element cost that only amortises over batch tokens.
    //
    // This prints the LIVE registry, i.e. prove + verify cumulatively (the M0-B
    // sweep logs were taken this way). The M0-A block above prints the same
    // histogram snapshotted BEFORE verify, so use that one for prove-only shares.
    if zkml_proto::runtime::flag("ZKML_CAST_HIST") {
        profile::print_hist("prove-pass cast sizes (bucket = n_vars, work = elements)");
    }
    // Claim-plumbing walk census for the PROVE pass — the A/B quantity for the
    // RLC-fusion lever (COST_MODEL.md §9.2). CLAIMS must be invariant across
    // commits (fusion must not change what is proven); WALKS is what falls.
    {
        let (walks, claims) = prove_claim_walks;
        println!("  claim-plumbing (prove): {walks} walks fusing {claims} claims");
        for (f, l, w, c) in &prove_claim_sites {
            println!("      {w:>6} walks  {c:>7} claims   {f}:{l}");
        }
    }
    if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
        if let Some(l) = st.lines().find(|l| l.starts_with("VmHWM")) {
            println!("  peak RSS: {}", l.trim());
        }
    }
    // ---- overhead vs the FP8-native (UNPROVEN) SGD step — APPLE-TO-APPLE ONLY ----
    // The historical native baseline measured one full SGD step of
    // Llama-3.2-1B (all `full_nl`=16 layers) at sequence length 32. A
    // ratio is honest ONLY when the proven run matches that config: full layers AND
    // seq 32 (or a native measured at THIS config, passed via ZKML_NATIVE_MS). A
    // truncated (ZKML_LAYERS<16) or non-32-seq run proves a DIFFERENT amount of
    // work, so dividing it by the full-model/seq-32 native understates overhead —
    // we refuse that flattering number and say so.
    // CORRECTED DENOMINATORS (M0_REVIEW defect 1). The 155 ms hard-coded here on
    // 2026-07-21 is STALE: it was superseded in-tree by the box session of
    // 2026-07-27 (RESULTS_TRAINING.md:7-8), which measured the full L=16 / seq-32
    // SGD step at FP8 80.22 ms and BF16 24.46 ms — and found BF16 4.5x FASTER than
    // the FP8 path at this shape, so **BF16 is the unflattering denominator and the
    // honest headline**. Both are reported; neither is optional.
    let default_native_ms = 80.22_f64; // full L=16, seq 32, FP8 torch._scaled_mm
    let default_native_bf16_ms = 24.46_f64; // full L=16, seq 32, BF16 nn.Linear — THE HEADLINE
    let native_ms_override = std::env::var("ZKML_NATIVE_MS").ok().and_then(|v| v.parse::<f64>().ok());
    let is_default_config = nl == full_nl && ns == 5 && !small;
    let prove_ms = prove_t.as_secs_f64() * 1e3;
    let full_ms = (prove_t + wit_total).as_secs_f64() * 1e3;
    println!();
    match native_ms_override {
        Some(nat) => {
            // User supplied a native measured at THIS exact (layers, seq) — honest by construction.
            println!("  overhead vs native {nat:.2} ms/step (ZKML_NATIVE_MS, config-matched):");
            println!("    prove-only {:.0}x, prove+witness {:.0}x", prove_ms / nat, full_ms / nat);
        }
        None if is_default_config => {
            // Proven the FULL model at the baseline's seq — apple-to-apple.
            println!("  overhead (full L={full_nl}, seq {s} — APPLE-TO-APPLE, RESULTS_TRAINING.md:7-8):");
            println!(
                "    vs BF16 {default_native_bf16_ms:.2} ms/step (THE HONEST HEADLINE): prove-only {:.0}x, prove+witness {:.0}x",
                prove_ms / default_native_bf16_ms,
                full_ms / default_native_bf16_ms
            );
            println!(
                "    vs FP8  {default_native_ms:.2} ms/step:                        prove-only {:.0}x, prove+witness {:.0}x",
                prove_ms / default_native_ms,
                full_ms / default_native_ms
            );
        }
        None => {
            // Config mismatch: refuse the flattering ratio.
            println!("  overhead: NOT APPLE-TO-APPLE for this config (proven L={nl}/{full_nl}, seq {s}).");
            println!("    The FP8-native {default_native_ms:.0} ms/step baseline is the FULL L={full_nl}, seq 32 step;");
            println!("    proving fewer layers or a different seq and dividing by it FLATTERS the overhead.");
            println!("    For the honest headline run: full model (unset ZKML_LAYERS) at seq 32.");
            println!("    Or pass ZKML_NATIVE_MS=<native ms measured at THIS L={nl}/seq {s}> for a matched ratio.");
            println!("    (raw: prove-only {prove_ms:.0} ms, prove+witness {full_ms:.0} ms)");
        }
    }
    println!("  (witness-gen is a harness artifact — a deployed prover records the native exact-integer pass)");

    // ---- #7: HONEST DEPLOYABLE overhead decomposition (opt-in measurement) ----
    if let Some(m) = &measure {
        println!("\n--- #7 HONEST deployable overhead: master COMMIT + OPEN (prove-only OMITS these) ---");
        if !m.executed {
            println!("  *** CALIB MODE: ZERO real commits and ZERO opens were executed. Every");
            println!("      commit/open figure below is an EXTRAPOLATION from the size-matched");
            println!("      per-element rates. A full pass as coded would hold ~36 GB of");
            println!("      LigeroProverState and likely OOM on this box. ***");
        }
        println!("  masters              {} weights, {} field elems, {} claim points",
            m.n_masters, m.total_elems, m.n_opens);
        if m.executed {
            println!("  COMMIT (executed)    {:>10.1} ms   ({:.1} ns/elem)", m.commit_ms, m.commit_ms * 1e6 / m.total_elems as f64);
            println!("  OPENS  (executed)    {:>10.1} ms   ({} opens)", m.open_ms, m.n_opens);
        }
        println!("  master size census (n_vars, #masters, #elems, #opens):");
        for (nv, nm_, ne, no) in &m.census {
            println!("    2^{nv:<3} {nm_:>6} masters {ne:>14} elems {no:>7} opens ({:.1}% of opens)",
                100.0 * *no as f64 / m.n_opens.max(1) as f64);
        }
        for (nv, c_ms, o_ms) in &m.calib {
            let n = (1usize << nv) as f64;
            println!(
                "    CPU calib 2^{nv}: commit {c_ms:.1} ms ({:.1} ns/elem), open {o_ms:.2} ms ({:.2} ns/elem)",
                c_ms * 1e6 / n, o_ms * 1e6 / n
            );
        }
        for (nv, samples) in &m.gpu_calib {
            let n = (1usize << nv) as f64;
            let mut s = samples.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (lo, hi) = (s[0], s[s.len() - 1]);
            let med = s[s.len() / 2];
            println!(
                "    GPU calib 2^{nv}: commit_gpu med {med:.1} ms ({:.2} ns/elem)  \
                 [min {lo:.1} / max {hi:.1} ms, spread {:.2}x, n={}]  [deployable commit path]",
                med * 1e6 / n,
                if lo > 0.0 { hi / lo } else { f64::NAN },
                s.len()
            );
        }
        // SIZE-MATCHED extrapolation. Two corrections over v1 (M0_REVIEW claim 4b,
        // defect 7):
        //  * the /T amortization is DELETED for training. Training re-writes every
        //    weight every step, so the commit is re-paid every step; it amortizes
        //    over the step's BATCH TOKENS, not over T. v1 printed both and then
        //    argued against its own print.
        //  * each master's commit/open cost uses the calibration point at ITS OWN
        //    size (nearest measured n_vars), not the 2^24 best case. 96% of the
        //    opens are 2^17, where per-element cost is ~3x the 2^24 rate.
        let rate_at = |nv: usize, pick_commit: bool| -> f64 {
            let (mut best, mut best_d) = (0.0f64, usize::MAX);
            for (cnv, c_ms, o_ms) in &m.calib {
                let d = cnv.abs_diff(nv);
                if d < best_d {
                    best_d = d;
                    let ms_v = if pick_commit { *c_ms } else { *o_ms };
                    best = ms_v * 1e6 / (1usize << cnv) as f64; // ns/elem
                }
            }
            best
        };
        let mut commit_ms_est = 0.0;
        let mut open_ms_est = 0.0;
        for (nv, _nm_, ne, no) in &m.census {
            commit_ms_est += rate_at(*nv, true) * *ne as f64 / 1e6;
            open_ms_est += rate_at(*nv, false) * (1usize << nv) as f64 * *no as f64 / 1e6;
        }
        println!("  SIZE-MATCHED extrapolation (no /T: training re-writes every weight every step):");
        println!("    commit  {:>9.1} ms/step  ({:.1} ns/elem effective)", commit_ms_est, commit_ms_est * 1e6 / m.total_elems as f64);
        println!("    opens   {:>9.1} ms/step  over {} claim points", open_ms_est, m.n_opens);
        let deployable = prove_ms + commit_ms_est + open_ms_est;
        println!("    deployable step = prove {prove_ms:.0} + commit {commit_ms_est:.0} + opens {open_ms_est:.0} = {deployable:.0} ms");
        if native_ms_override.is_some() || is_default_config {
            let fp8 = native_ms_override.unwrap_or(default_native_ms);
            println!("      => {:.0}x vs FP8 {fp8:.2} ms   |   {:.0}x vs BF16 {default_native_bf16_ms:.2} ms (HEADLINE)",
                deployable / fp8, deployable / default_native_bf16_ms);
        } else {
            println!("      (non-default config — raw ms only; a ratio here would flatter)");
        }
        println!("    caveat: single unreplicated zero-data commit samples; the review measured");
        println!("            a 2.4-7.3x repeat spread, so treat commit as a BRACKET, not a point.");
    }
    // ---- M0-B: one machine-parsable line per run (the d-scaling sweep harness) ----
    // Four buckets, per CODESIGN_ARCHITECTURE §6 accounting: commitments (split
    // one-time commit vs per-step opens), witness generation, proving, verifying.
    // Element counts let the sweep normalise: N_act = activation elements the
    // proof touches (L·s·d residual stream + head s·V), N_w = weight elements
    // (which grow as d², so at fixed seq they dominate — the whole point of the
    // measurement).
    {
        let n_act = (nl * s * dm + s * voc) as f64;
        let dh = 1usize << nd;
        let n_w = (nl * (2 * nq * dm * dh + 2 * nkv * dm * dh + 3 * dm * dff) + 2 * voc * dm) as f64;
        let (commit_ms, open_ms) = measure.as_ref().map(|m| (m.commit_ms, m.open_ms)).unwrap_or((0.0, 0.0));
        let rss_mb = profile::peak_rss_bytes().map(|b| b as f64 / 1048576.0).unwrap_or(0.0);
        let top: Vec<String> =
            prove_profile.iter().take(12).map(|(s, d, c)| format!("{s}={:.1}@{c}", ms(*d))).collect();
        println!(
            "DSCALE_CSV,{dm},{dff},{voc},{s},{nl},{nq},{nkv},{dh},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{n_act:.0},{n_w:.0},{rss_mb:.0},{}",
            ms(fwd_t + head_wit_t + layers_bwd_t + embed_t),
            ms(primes_t),
            ms(prove_t),
            ms(verify_t),
            commit_ms,
            open_ms,
            top.join(" ")
        );
    }
    // A2 real-dim slice counts: dump the per-operand balanced-limb distribution
    // recorded across the whole real-model prove (set ZKML_OZAKI_STATS=1).
    zkml_proto::ozaki_int8::dump_stats();
    // `[CAST-CENSUS]` (ZKML_CAST_CENSUS=1): the per-cast-site CLAMP census over
    // the whole step — forward AND backward. TRAIN_PORT_PLAN R2, and the
    // saturation input FUSED_CAST_COSTING §3.4 / §9 item 2 says is decisive.
    if zkml_proto::cast_census::enabled() {
        zkml_proto::cast_census::dump("whole-model SGD step");
    }
}
