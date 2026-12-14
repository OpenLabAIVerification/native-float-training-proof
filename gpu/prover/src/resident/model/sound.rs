//! Convergence increment 6 — the WHOLE-MODEL sound resident inference proof.
//!
//! This closes Stream 2 item (a). One Fiat–Shamir transcript, seeded from every
//! commitment (the embedding `x0`, the unembedding, and every layer weight),
//! carries a single chain of reductions over device-resident buffers:
//!
//! ```text
//!   logits  --head--> x_final
//!           --layer L-1--> ... --layer 0--> x0   --Ligero open--> ✅
//! ```
//!
//! Every step is a real reduction of the SHIPPED resident forward's own witness
//! ([`crate::resident::model::faithful_inference::run_forward_layers`], which captures
//! its intermediates for exactly this purpose): no independent randomness, no
//! isolated per-buffer claims, no placeholder data. The two audited defects of
//! Prover B (D1 no Fiat–Shamir, D2 no chaining) are gone for inference.
//!
//! What is still trusted, unchanged from Prover A and stated here so it is not
//! silently inherited: the per-row RMSNorm scalars, the causal mask, the RoPE
//! tables, the wide-exp tables, the per-row softmax denominators, the fracs and
//! the SiLU lookup table are PUBLIC PROOF PARAMETERS the verifier checks
//! separately (they are witness-derived but public, exactly as in
//! `stark::model::faithful_ext`). The reveal-based sub-arguments (cast, lookup,
//! wide-exp, requant) put O(2ⁿ) bytes in the proof — measured at
//! [`crate::resident::mlp::sound::reveal_projection`]; shrinking that is the
//! committed-LogUp project, not a soundness gap.

use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsProve, LigeroProverState};
use crate::resident::attn::sound::{AttnHalfDims, AttnWeights};
use crate::resident::model::faithful_inference::{InferenceDims, LayerWeights, MemAcc};
use crate::resident::layer_sound::{self as layer, LayerDims};
use crate::resident::attn::sound::CommittedHeads;
use crate::resident::mlp::sound::{CommittedW, MlpHalfWeights};
use crate::resident::head::sound::{prove_resident_head_sound, HeadDims};
use crate::rope::RopeConfig;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Every committed weight of one layer: **seven commitments**, not
/// `2·n_q + 2·n_kv + 3`. The four attention projections are each committed ONCE
/// over their heads concatenated — see
/// [`crate::resident::attn::sound::CommittedHeads`].
pub struct LayerCommitted {
    pub wq: CommittedHeads,
    pub wo: CommittedHeads,
    pub wk: CommittedHeads,
    pub wv: CommittedHeads,
    pub gate: CommittedW,
    pub up: CommittedW,
    pub down: CommittedW,
}

#[cfg(feature = "cuda_kernels")]
fn fp8_scaled_lut(s: i32) -> [B; 256] {
    use crate::dyadic::Dyadic;
    let inv = (s != 0).then(|| crate::wide::pow2::<B>(-s));
    core::array::from_fn(|c| {
        let q = Fp8 { sign: (c >> 7) != 0, exp: ((c >> 3) & 15) as u8, mantissa: (c & 7) as u8 };
        let f = q.to_field::<B>();
        match inv {
            Some(i) => f * i,
            None => f,
        }
    })
}

#[cfg(feature = "cuda_kernels")]
fn resident_matches_fp8(
    dr: &crate::gpu_pipeline::DeviceResident<B>,
    w: &[Fp8],
    lut: &[B; 256],
) -> bool {
    use rayon::prelude::*;
    if dr.is_absent() || dr.len() != w.len() {
        return false;
    }
    let m = dr.host_view();
    if m.len() != w.len() {
        return false;
    }
    let check_slice = |ms: &[B], ws: &[Fp8]| -> bool {
        for (&mv, &q) in ms.iter().zip(ws.iter()) {
            if q.exp > 15 || q.mantissa > 7 {
                return false;
            }
            let c = ((q.sign as usize) << 7) | ((q.exp as usize) << 3) | (q.mantissa as usize);
            if mv != lut[c] {
                return false;
            }
        }
        true
    };
    if w.len() >= (1 << 16) {
        m.par_chunks(1 << 16)
            .zip(w.par_chunks(1 << 16))
            .all(|(ms, ws)| check_slice(ms, ws))
    } else {
        check_slice(m, w)
    }
}

#[cfg(feature = "cuda_kernels")]
impl LayerCommitted {
    fn each_dev(&mut self, mut f: impl FnMut(&mut crate::gpu_pipeline::DeviceResident<B>)) {
        for h in [&mut self.wq, &mut self.wo, &mut self.wk, &mut self.wv] {
            h.dev.iter_mut().for_each(&mut f);
        }
        for w in [&mut self.gate, &mut self.up, &mut self.down] {
            f(&mut w.dev);
        }
    }

    /// Free this layer's device weights (the host mirrors stay).
    fn release_device(&mut self) {
        self.each_dev(|d| d.release_device());
    }

    /// Put this layer's device weights back via single-slab double-buffered pinned streaming.
    fn restore_device(&mut self, p: &mut GpuPipeline) {
        let mut items: Vec<&mut crate::gpu_pipeline::DeviceResident<B>> = Vec::with_capacity(
            self.wq.dev.len() + self.wo.dev.len() + self.wk.dev.len() + self.wv.dev.len() + 3,
        );
        for h in [&mut self.wq, &mut self.wo, &mut self.wk, &mut self.wv] {
            items.extend(h.dev.iter_mut());
        }
        items.push(&mut self.gate.dev);
        items.push(&mut self.up.dev);
        items.push(&mut self.down.dev);
        p.restore_device_batch(&mut items);
    }

    /// Exact element-wise check that every committed weight host mirror equals
    /// `scaled_weight_field(lw.*, lw.scales.*)`. Returns `false` on any drift or tamper.
    fn matches_weights(&self, lw: &LayerWeights<'_>) -> bool {
        if self.wq.dev.len() != lw.heads.len()
            || self.wo.dev.len() != lw.heads.len()
            || self.wk.dev.len() != lw.kv.len()
            || self.wv.dev.len() != lw.kv.len()
        {
            return false;
        }
        let ws = lw.scales;
        let lut_wq = fp8_scaled_lut(ws.wq);
        let lut_wo = fp8_scaled_lut(ws.wo);
        let lut_wk = fp8_scaled_lut(ws.wk);
        let lut_wv = fp8_scaled_lut(ws.wv);
        let lut_gate = fp8_scaled_lut(ws.gate);
        let lut_up = fp8_scaled_lut(ws.up);
        let lut_down = fp8_scaled_lut(ws.down);
        self.wq.dev.iter().zip(lw.heads.iter()).all(|(d, h)| resident_matches_fp8(d, h.wq, &lut_wq))
            && self.wo.dev.iter().zip(lw.heads.iter()).all(|(d, h)| resident_matches_fp8(d, h.wo, &lut_wo))
            && self.wk.dev.iter().zip(lw.kv.iter()).all(|(d, g)| resident_matches_fp8(d, g.wk, &lut_wk))
            && self.wv.dev.iter().zip(lw.kv.iter()).all(|(d, g)| resident_matches_fp8(d, g.wv, &lut_wv))
            && resident_matches_fp8(&self.gate.dev, lw.wgate, &lut_gate)
            && resident_matches_fp8(&self.up.dev, lw.wup, &lut_up)
            && resident_matches_fp8(&self.down.dev, lw.wdown, &lut_down)
    }

    /// Precompute MLP leaf readings once from this layer's committed host mirrors.
    fn mlp_leaf_readings(&self, p: &mut GpuPipeline) -> Option<[crate::scale::LeafReading; 3]> {
        Some([
            p.weight_leaf(&self.gate.dev)?,
            p.weight_leaf(&self.up.dev)?,
            p.weight_leaf(&self.down.dev)?,
        ])
    }

    /// Seed `p`'s weight registry from this layer's device handles (zero H2D, zero extra VRAM).
    fn seed_pipeline_weights(
        &self,
        p: &mut GpuPipeline,
        layer: usize,
        ws: crate::scale::WeightScales,
        leaves: Option<[crate::scale::LeafReading; 3]>,
    ) {
        use crate::gpu_pipeline::WeightSite;
        for (h, d) in self.wq.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wq { layer, head: h, s: ws.wq }, d);
        }
        for (h, d) in self.wo.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wo { layer, head: h, s: ws.wo }, d);
        }
        for (g, d) in self.wk.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wk { layer, group: g, s: ws.wk }, d);
        }
        for (g, d) in self.wv.dev.iter().enumerate() {
            p.seed_weight_from_resident(WeightSite::Wv { layer, group: g, s: ws.wv }, d);
        }
        p.seed_weight_from_resident(WeightSite::Gate { layer, s: ws.gate }, &self.gate.dev);
        p.seed_weight_from_resident(WeightSite::Up { layer, s: ws.up }, &self.up.dev);
        p.seed_weight_from_resident(WeightSite::Down { layer, s: ws.down }, &self.down.dev);
        if let Some([lg, lu, ld]) = leaves {
            p.seed_weight_leaf(&self.gate.dev, lg);
            p.seed_weight_leaf(&self.up.dev, lu);
            p.seed_weight_leaf(&self.down.dev, ld);
        }
    }
}

/// Prints this pipeline's bus ledger under `ZKML_PROFILE`.
fn ledger_mark(p: &GpuPipeline, phase: &str) {
    if crate::profile::enabled() {
        let l = p.ledger();
        eprintln!(
            "[LEDGER] {phase} h2d_bytes={} h2d_calls={} d2h_bytes={} d2h_calls={}",
            l.h2d_bytes, l.h2d_calls, l.d2h_bytes, l.d2h_calls
        );
    }
}

/// THE WEIGHT-SIDE MEMORY CENSUS — the companion of
/// [`crate::resident::model::faithful_inference::capture_bytes`].
///
/// A committed weight of `n` field elements is NOT `8n` bytes resident. It is
/// the host mirror (`8n`) + the Ligero message (`8n`) + the rate-expanded
/// column-major codeword (`8n·rate`) + the Merkle levels, every one of them held
/// from the commit until the opening at the very end of the chain. Splitting
/// them is the point: `commit.dev` and `commit.msg` are the same values twice,
/// `commit.code` is the only irreducible one, and which of the three you attack
/// is a different piece of work.
pub fn committed_bytes(lc: &LayerCommitted, acc: &mut MemAcc) {
    fn pcs(acc: &mut MemAcc, p: &crate::hash_pcs::LigeroProverState<B>) {
        let (mk, code, msg) = p.host_bytes();
        acc.add("commit.merkle", mk, mk);
        acc.add("commit.code", code, code);
        acc.add("commit.msg", msg, msg);
    }
    for h in [&lc.wq, &lc.wo, &lc.wk, &lc.wv] {
        pcs(acc, &h.prover);
        for d in &h.dev {
            acc.dr("commit.dev", d);
        }
    }
    for w in [&lc.gate, &lc.up, &lc.down] {
        pcs(acc, &w.prover);
        acc.dr("commit.dev", &w.dev);
    }
}

// **MOVED to `zkml_reduction::resident::model::sound`** — `ModelSoundProof` and
// its impl, the two LEDGER builders, `LayerLeafFracs`, the whole NET (2)
// exponent validator (`ExponentFault`, `TrainExponentFault`, the four
// `revealed_*` derivations, `check_tightened`, `DeclaredLayerFracs`,
// `ExponentRows`, `RowScales`, `HeadWideExp`, `validate_exponent_rows`,
// `validate_exponents_declared`), `LayerVerifyView` and
// `verify_model_sound_views` — the last hop of TCB_SPLIT_MAP.md §9.7's step-8
// critical path.
//
// THE SPLIT IS AGAINST `_views`, AND IT HAD TO BE. `verify_model_sound` below
// takes `&[resident::model::faithful_inference::LayerCapture]`, which owns device
// handles; §9.7 records that it CANNOT cross, and that `verifier_boundary` is
// therefore a two-way split against `verify_model_sound_views`. That prediction
// held exactly: this file keeps the lift (`declared_layer_fracs`,
// `attn_constants_of`, `layer_leaf_fracs`, `exponent_ledger`,
// `validate_exponents`) and the auditor's crate keeps the body.
//
// Impl tax: 4 impls in the file, 3 on crossing types, all three wholly `S`/`V`,
// so all three moved with their types and no trait was needed.
pub use zkml_reduction::resident::model::sound::{
    active_weight_fracs, check_tightened, declared_weight_frac, exponent_ledger_declared,
    revealed_blocked_operand_frac, revealed_frac, revealed_realized_frac, silu_leaf_ledger,
    validate_declared_leaf_invariants, validate_declared_weight_fracs,
    validate_declared_weight_fracs_57, validate_exponent_rows, validate_exponents_declared,
    verify_model_sound_views, weight_fracs_from_sb14, AttnConstantsRef, DeclaredLayerFracs,
    ExponentFault, ExponentRows, HeadWideExp, LayerLeafFracs, LayerRef, LayerSource,
    LayerVerifyView, ModelSoundProof, RowScales, TokenBinding, TrainExponentFault, WeightFracs,
    HEAD_WIDE_EXP_DIGIT_BITS, HEAD_WIDE_EXP_MAX_DIGITS, HEAD_WIDE_EXP_MIN_DIGITS,
    HEAD_WIDE_EXP_OUT_FRAC_BITS,
};

/// CC-42: a `c2p_test_seed` build (public masks) must not prove private.
/// Covers `ZKML_HIDE`, the private-weights profile and mode 7 itself.
pub fn test_seed_private_refusal() -> Option<&'static str> {
    use zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    let private = hiding_from_env() != zkml_verifier::sound_inference::HidingPolicy::OPEN
        || zkml_reduction::privacy_profile::active() == zkml_verifier::profile::Profile::PrivateWeights
        || zkml_reduction::skel::c2p_mode() == MODE_H1K3E;
    (cfg!(feature = "c2p_test_seed") && private).then_some("REFUSED test-seed build with hiding on (site Prover)")
}

/// **`ZKML_SPILL_LAYERS` — the directory the reverse chain writes its layer
/// proofs into instead of accumulating them** (issue #36).
///
/// A PATH, not a switch, and deliberately with no `=1` shorthand: the obvious
/// default for one would be `std::env::temp_dir()`, which on this box and most
/// Linux images is a `tmpfs`. Spilling to RAM would leave every number in this
/// file unchanged while looking like it worked, which is the exact failure a
/// memory lever cannot afford. Name the disk you mean.
///
/// Unset, empty and `0` are all OFF, matching `zkml_reduction::runtime::flag`.
/// **WHICH COMMITMENT CLASSES THIS PROVER HIDES**, from `ZKML_HIDE` — a
/// comma-separated list of `weights` / `x0`, empty or unset meaning neither.
///
/// # The prover's environment is allowed to decide this; the auditor's is not
///
/// The bit used to be `ZKML_PCS_HIDE`, read by BOTH sides, and that was the
/// defect: an out-of-process auditor derived the pad width — the SHAPE of the
/// object it was checking — from its own environment rather than from the proof,
/// so an honest hiding proof met a non-hiding auditor and was refused. The
/// policy is on the wire now
/// ([`HidingPolicy`](zkml_verifier::sound_inference::HidingPolicy)); what is left
/// here is the prover choosing what to publish about its own run, which is a
/// legitimate thing for a prover's environment to say.
///
/// # It reads VALUES and refuses a typo
///
/// Not `var_os(..).is_some()` — `ZKML_HIDE=0` is OFF, and
/// `runtime::PRESENCE_ONLY_FLAGS` exists because that distinction has been got
/// wrong before. An unrecognised token PANICS rather than being ignored: asking
/// for `ZKML_HIDE=wieghts` and silently shipping an open-weights proof is exactly
/// the failure this whole change exists to remove.
///
/// The explicit door is [`prove_model_sound_batch_spill`]'s `hiding` parameter —
/// the same shape `ckpt` and `spill_dir` have, and for the same reason: a test
/// must be able to drive both arms in one process without racing a global.
pub fn hiding_from_env() -> zkml_verifier::sound_inference::HidingPolicy {
    use zkml_verifier::sound_inference::HidingPolicy;
    // THROUGH THE PROFILE, like every other privacy flag: `ZKML_PRIVACY_PROFILE=
    // private-weights` supplies `weights` here, and an explicit `ZKML_HIDE` still
    // wins (`zkml_reduction::privacy_profile::var`).
    let Ok(v) = zkml_reduction::privacy_profile::var("ZKML_HIDE") else {
        return HidingPolicy::OPEN;
    };
    let (mut w, mut x, mut a) = (false, false, false);
    for tok in v.split(',').map(str::trim).filter(|t| !t.is_empty() && *t != "0") {
        match tok {
            "weights" => w = true,
            "x0" => x = true,
            // **`HidingPolicy::ACTIVATIONS`** (issue #99, 2026-10-02): the
            // committed wide-exp's FUSED element-arity column. A STATEMENT bit
            // now, so the auditor derives the pad width from the file and not
            // from its own shell. A conjunction with privacy — asking for it
            // alone is refused below rather than shipped as a meaningless bit.
            "activations" => a = true,
            other => panic!(
                "ZKML_HIDE={v:?}: unknown commitment class {other:?}. Known classes are \
                 `weights`, `x0` and `activations` (comma-separated), the three \
                 `HidingPolicy` bits the auditor reads off the statement. `activations` is \
                 the committed wide-exp's fused element-arity commitment and REQUIRES \
                 `ZKML_WEXP_FUSED=1`. Refused rather than ignored, because a typo here \
                 silently ships an OPEN proof for a run you asked to be private."
            ),
        }
    }
    assert!(
        !a || w || x,
        "ZKML_HIDE={v:?}: `activations` hides an activation column of a PRIVATE run and means \
         nothing without `weights` or `x0` — `HidingPolicy::well_formed` refuses the bit alone."
    );
    HidingPolicy::new(w, x).with_activations(a)
}

fn layer_spill_dir() -> Option<std::path::PathBuf> {
    let v = std::env::var_os("ZKML_SPILL_LAYERS")?;
    if v.is_empty() || v == "0" {
        return None;
    }
    Some(std::path::PathBuf::from(v))
}

/// Wall-clock split of the four buckets the metric convention requires
/// (STATUS.md "Conventions": commitments / witness generation / proving /
/// verifying, always separate, with the amortization denominator named).
///
/// Measured with `Instant` rather than read off the profiler, deliberately: the
/// box headline is taken with `ZKML_PROFILE` OFF, and STATUS.md Table 1 already
/// carries a row that had to be published as "prove+VERIFY combined — the
/// harness emits no split", i.e. NOT comparable to the prove-only row above it.
/// A number that cannot be broken into buckets is not comparable to anything, so
/// the split travels with the outcome instead of depending on a flag.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoundTimings {
    /// Every Ligero commitment: `x0`, the unembedding, and both per-layer weight
    /// batches. AMORTIZATION DENOMINATOR: for inference this is paid once per
    /// model, so it divides by the tokens served; for training it is re-paid per
    /// optimizer step and does not.
    pub commit: f64,
    /// **THE GREEDY GENERATION STEPS THIS PROVER RAN**, under
    /// [`SeqInput::generate`] — the first `R-1` of them. Zero on every other
    /// path. It is NOT part of `forward`: the `R`-th step is the capturing
    /// forward, and that is what `forward` has always measured. See
    /// `docs/findings/run-is-witness-built.md` §2.
    pub generate: f64,
    /// Witness generation — the capturing in-field forward plus the head GEMM.
    /// Under [`SeqInput::generate`] this forward IS generation step `R`: the
    /// prover runs no forward of its own.
    pub forward: f64,
    /// Proving only: the head reduction, every layer reduction, and the `x0`
    /// opening. THE HEADLINE BUCKET.
    pub prove: f64,
    /// Verifying only, run independently against a fresh transcript.
    pub verify: f64,
}

impl ModelSoundOutcome {
    /// The token binding THIS run is about, for the in-process verifier.
    ///
    /// In process the prompt legitimately comes off the prover's own outcome —
    /// so do `committed` and `caps`. Out of process it comes off the STATEMENT
    /// (`verifier_boundary::verify_sound_inference` builds its own), which is
    /// the path where "who supplied this" matters.
    pub fn tok(&self) -> TokenBinding<'_> {
        TokenBinding {
            w_embed_c: &self.w_embed_c,
            w_unemb_frac: self.w_unemb_frac,
            // **THE STATEMENT'S ARM, NOT THE RUN'S.** The prover always HAS the
            // ids — it ran the model. What `ZKML_PRIVATE_PROMPT` decides is
            // whether they are part of the statement being made, and that
            // decision is frozen at prove time into
            // [`Self::private_prompt`] rather than re-read from the environment
            // here, so a verify that runs after the variable changed still runs
            // the protocol the proof was written for.
            ids: (!self.private_prompt).then_some(&self.token_ids[..]),
            out: &self.out,
        }
    }
}

impl SoundTimings {
    pub fn total(&self) -> f64 {
        self.commit + self.generate + self.forward + self.prove + self.verify
    }
}

pub struct ModelSoundOutcome {
    pub logits: Vec<B>,
    pub logits_point: Vec<E>,
    pub logits_value: E,
    pub proof: ModelSoundProof,
    /// **`Some` exactly when `ZKML_SPILL_LAYERS` was set** (issue #36), and then
    /// [`Self::proof`]`.layers` is EMPTY and the layers are in here instead.
    ///
    /// A consumer that reads `proof.layers` directly sees a zero-layer proof on
    /// this arm, which is why the two `.zkp` writers are one function with an
    /// `Option` rather than two: `proof_wire::write_proof_file_spilled` takes
    /// this field and produces the identical file either way. Callers that want
    /// the layers as structs go through `LayerSpill::layer`.
    pub layer_spill: Option<crate::proof_wire::LayerSpill>,
    pub verified: bool,
    /// `ZKML_SELFCHECK=oop`: the in-process check did not run and `verified` is
    /// false for that reason; only an out-of-process verify counts.
    pub self_check_skipped: bool,
    /// The four-bucket wall-clock split — see [`SoundTimings`].
    pub timings: SoundTimings,
    /// Everything the VERIFIER needs, returned so a caller (or a tamper gate) can
    /// re-run `verify_model_sound` standalone: the commitments, the public
    /// per-layer parameters (carried by the captures), and the dims.
    pub x0_c: LigeroCommitment,
    /// The embedding table's root, the PROMPT and the output claim the head
    /// derived — everything a caller needs to rebuild a [`TokenBinding`] or a
    /// `SoundInferenceStatement`.
    pub w_embed_c: LigeroCommitment,
    /// The unembedding's leaf exponent, read off the very weights this run
    /// committed — the number an auditor pins as
    /// `SoundInferenceStatement::w_unemb_frac`.
    pub w_unemb_frac: u32,
    pub token_ids: Vec<usize>,
    /// **WAS THIS PROOF WRITTEN WITH THE PROMPT OUT OF THE STATEMENT?**
    /// `crate::resident::embed_scatter_sound::private_prompt()` as it read at
    /// prove time. It selects the embedding argument, it is what
    /// `verifier_boundary::statement_of` turns into
    /// `SoundInferenceStatement::token_ids == None`, and it is the reason
    /// [`Self::token_ids`] is still populated: the RUN has a prompt either way.
    pub private_prompt: bool,
    /// **`HidingPolicy::ACTIVATIONS` as this run was proved under** — the class
    /// every fused wide-exp element commitment was committed at
    /// (`committed_wide_exp::fused_col_hides`, and the shared-α arm assert in
    /// `prove_attn_half_sound_general`). `verifier_boundary::statement_of`
    /// publishes it; the weight and `x0` classes it reads off their commitments.
    pub hide_activations: bool,
    pub out: crate::resident::head::sound::OutputClaim,
    pub w_unemb_c: LigeroCommitment,
    pub committed: Vec<LayerCommitted>,
    /// The forward's whole witness, **EMPTY under `ZKML_CKPT=1`** — the point of
    /// checkpointing is that it is not retained. Consumers that need the big
    /// buffers (the bench's `[EXPONENT]` mantissa-margin census is the only one)
    /// must say so and refuse; everything a VERIFIER or a STATEMENT needs is on
    /// [`Self::views`], which is populated on both arms.
    pub caps: Vec<crate::resident::model::faithful_inference::LayerCapture>,
    /// The owned lift of `caps` — see [`LayerCaptureView`]. **Always `n_layers`
    /// long**, checkpointed or not. This is what `verify_model_sound_capview`
    /// and `verifier_boundary::statement_of` consume.
    pub views: Vec<LayerCaptureView>,
    pub adims: AttnHalfDims,
    pub ldims: LayerDims,
    pub hdims: HeadDims,
    /// The prover's Fiat–Shamir fingerprint: `Transcript::digest()` of the
    /// FINISHED prover transcript — the canonical digest of the whole FS record.
    pub fs_prover: [u8; 32],
    /// The same, for the verifier's independently-rebuilt transcript. The two
    /// must be EQUAL: both sides absorb the same bytes in the same order, so a
    /// proof that verifies while the digests differ would mean the verifier
    /// walked a record the prover never wrote.
    pub fs_verifier: [u8; 32],
    /// The prover-INTERNAL half of the memory census, taken at the `PROVE` mark:
    /// the three commitments a caller cannot reach (`x0`, the embedding table and
    /// the unembedding — all `setup.*` rows) plus the accumulated `layer_proofs`.
    /// Empty unless the buffers exist; see `committed_bytes` for the shape.
    pub census: crate::resident::model::faithful_inference::MemCensus,
}

/// Commit a field-valued weight and place it resident.
/// Commit a weight. GPU-resident (`commit_gpu`) under a cuda feature — bit-exact
/// with the CPU commit and measured 8-12x cheaper — else the plain CPU commit.
/// This is the DOMINANT term of a sound-prover run (89% of wall clock at real 1B
/// dims), and per the metric convention it is amortized for INFERENCE but must be
/// RE-PAID every optimizer step for TRAINING, so it is worth the fast path.
fn commit_evals(
    pcs: &LigeroPcs,
    evals: &[B],
    n_vars: usize,
    hide: bool,
) -> (LigeroProverState<B>, LigeroCommitment) {
    let mut v = commit_batch(pcs, &[evals], n_vars, hide);
    v.pop().expect("one commit")
}

/// Commit a whole SET of same-shape weights in one go.
///
/// The commit inventory at real Llama-3.2-1B dims is extremely lumpy: per layer
/// there are 80 weights of `n_vars = 17` (32 Wq + 32 Wo + 8 Wk + 8 Wv, each
/// 2048x64 or 64x2048) and only 3 of `n_vars = 24` (gate/up/down), i.e. 96% of
/// the CALLS carry 17% of the DATA. Committing each of those 80 separately pays
/// a full device round trip (3 `cudaMalloc` + H2D + NTT + column-hash + 2 D2H +
/// 3 `cudaFree` + a device-wide sync) per weight, and the encode/hash launches
/// are far too small to occupy the GPU. `commit_many_gpu` issues ONE launch for
/// the batch and parallelizes the host tail across the batch.
///
/// This is a scheduling change ONLY: the roots, the prover states, the order they
/// are absorbed in and every opening are bit-identical to the per-weight path
/// (gated in `hash_pcs`), so there is no protocol delta and no Fiat-Shamir
/// exposure — the prover cannot pick any polynomial late, because all of them are
/// fixed before the first challenge exactly as before.
fn commit_batch(
    pcs: &LigeroPcs,
    evals: &[&[B]],
    n_vars: usize,
    hide: bool,
) -> Vec<(LigeroProverState<B>, LigeroCommitment)> {
    // Version 4: no port Ligero commit; the placeholder root is zero (11.4) and carries the
    // statement's hiding bit (E-18 (4)), which the statement's policy byte is built from.
    if crate::v4_route::on() {
        return evals
            .iter()
            .map(|_| (LigeroProverState::unmade(), LigeroCommitment { root: [0u8; 32], hide }))
            .collect();
    }
    crate::profile::timed("setup.commit", || {
        // Commit-size inventory (ZKML_PROFILE=1): count and total elements per
        // n_vars bucket -- the histogram that says where the commit phase goes.
        for _ in evals {
            crate::profile::hist("setup.commit.n_vars", n_vars as u64, 1u128 << n_vars);
        }
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            pcs.commit_many_gpu(evals, n_vars, hide)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            pcs.commit_many(evals, n_vars, hide)
        }
    })
}

/// The tensor is MOVED into the device mirror — see [`commit_heads`]. The two
/// callers are the embedding and unembedding tables, which at the real
/// checkpoint's `vocab = 131072` are 2.1 GiB EACH.
///
/// **THE REGISTERED SCOPE IS ENTERED HERE.** This is a tensor a
/// `ModelRegistration` publishes, so its hiding pad may be DERIVED from
/// `ZKML_HIDE_SEEDS` and its root reproduced by the owner and by every later
/// proof (`crate::hide_seed::registered_scope`). Nothing else may: the guard is
/// what keeps `x0`, the row scales and the multiplicity column on fresh OS
/// entropy, and it is process-global because the batched commit fans out over a
/// rayon `par_iter` that no thread-local reaches.
fn commit_w(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    evals: Vec<B>,
    n_vars: usize,
    hide: bool,
) -> CommittedW {
    let (prover, c) = {
        let _registered = crate::hide_seed::registered_scope();
        commit_evals(pcs, &evals, n_vars, hide)
    };
    CommittedW { dev: p.upload_base_owned(evals), prover, c }
}

/// [`commit_batch`] + the resident upload, for a set of same-shape weights. The
/// uploads stay in the caller's canonical order (they are the only step that
/// touches `GpuPipeline` state).
/// The tensors are MOVED into the device mirrors — same reason as
/// [`commit_heads`]: `upload_base` copies, and at real 1B widths the three MLP
/// projections are 0.40 GiB/layer of the 0.453.
///
/// **THE REGISTERED SCOPE IS ENTERED HERE.** This is a tensor a
/// `ModelRegistration` publishes, so its hiding pad may be DERIVED from
/// `ZKML_HIDE_SEEDS` and its root reproduced by the owner and by every later
/// proof (`crate::hide_seed::registered_scope`). Nothing else may: the guard is
/// what keeps `x0`, the row scales and the multiplicity column on fresh OS
/// entropy, and it is process-global because the batched commit fans out over a
/// rayon `par_iter` that no thread-local reaches.
fn commit_w_batch(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    evals: Vec<Vec<B>>,
    n_vars: usize,
    hide: bool,
) -> Vec<CommittedW> {
    let refs: Vec<&[B]> = evals.iter().map(|e| e.as_slice()).collect();
    let committed = {
        let _registered = crate::hide_seed::registered_scope();
        commit_batch(pcs, &refs, n_vars, hide)
    };
    drop(refs);
    committed
        .into_iter()
        .zip(evals)
        .map(|((prover, c), e)| CommittedW { dev: p.upload_base_owned(e), prover, c })
        .collect()
}

/// Commit one attention projection's head slices as ONE polynomial: the heads
/// CONCATENATED, zero-padded to a power-of-two block count, head index in the
/// HIGH vars. The per-head device uploads are unchanged — they are the matmul
/// operands, and the reduction chain is untouched by this.
///
/// The concatenation is transient: `commit_owned` takes the message, so the only
/// lasting cost against the previous per-head commitments is nil (the same
/// elements, in one codeword rather than `n`).
///
/// `heads` is taken BY VALUE and MOVED into the device mirrors
/// ([`GpuPipeline::upload_base_owned`]). `upload_base` copies (`par_to_vec`), and
/// the mirror is a full copy on BOTH builds — under `cuda_kernels` it is kept
/// deliberately as the host oracle — so lending the heads here held every
/// attention projection twice at the commit peak for no reason. Same bytes, same
/// ledger, same arithmetic: the vector is moved, not transformed.
///
/// **THE REGISTERED SCOPE IS ENTERED HERE.** This is a tensor a
/// `ModelRegistration` publishes, so its hiding pad may be DERIVED from
/// `ZKML_HIDE_SEEDS` and its root reproduced by the owner and by every later
/// proof (`crate::hide_seed::registered_scope`). Nothing else may: the guard is
/// what keeps `x0`, the row scales and the multiplicity column on fresh OS
/// entropy, and it is process-global because the batched commit fans out over a
/// rayon `par_iter` that no thread-local reaches.
pub(crate) fn commit_heads(
    pcs: &LigeroPcs,
    p: &mut GpuPipeline,
    heads: Vec<Vec<B>>,
    n_vars: usize,
    hide: bool,
) -> CommittedHeads {
    assert!(!heads.is_empty(), "an attention projection has at least one head");
    let hv = crate::resident::attn::sound::n_head_vars(heads.len());
    // Version 4 commits nothing here (`commit_batch`): no fused copy.
    let v4 = crate::v4_route::on();
    let mut fused = if v4 { Vec::new() } else { vec![B::from(0u64); (1usize << n_vars) << hv] };
    for (h, e) in heads.iter().enumerate() {
        assert_eq!(e.len(), 1usize << n_vars, "head slice shape");
        if !v4 {
            fused[h << n_vars..(h + 1) << n_vars].copy_from_slice(e);
        }
    }
    let (prover, c) = {
        let _registered = crate::hide_seed::registered_scope();
        commit_evals(pcs, &fused, n_vars + hv, hide)
    };
    drop(fused);
    CommittedHeads { dev: heads.into_iter().map(|e| p.upload_base_owned(e)).collect(), prover, c }
}

/// The per-layer field weights the model prover commits (field embeddings of the
/// forward's fp8 weights — the same values the forward consumes).
///
/// `Clone` is for TEST call sites that prove twice off one build. Production
/// callers MOVE it into `prove_model_sound_batch_ckpt`; cloning it there would
/// put back exactly the third residency that parameter's doc removes.
#[derive(Clone)]
pub struct LayerFieldWeights {
    pub wq: Vec<Vec<B>>,
    pub wo: Vec<Vec<B>>,
    pub wk: Vec<Vec<B>>,
    pub wv: Vec<Vec<B>>,
    pub gate: Vec<B>,
    pub up: Vec<B>,
    pub down: Vec<B>,
}

/// The whole model's PUBLIC EXPONENT ledger (`DYADIC_REWORK.md` §2.3), in a fixed
/// canonical order: the embedding's frac, then per layer in LAYER order every
/// exponent any sub-argument consumes.
///
/// Both the prover and the verifier build this from the same public inputs and
/// absorb it under [`crate::scale::EXP_LEDGER_TAG`]; because the entries are
/// site-tagged and length-prefixed, no two different exponent assignments
/// serialise the same way. It is deliberately built from the *arguments the
/// verifier is given* (`x0_frac` and the public per-layer proof parameters), not
/// from anything only the prover holds.
pub fn exponent_ledger(
    x0_frac: u32,
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
) -> crate::scale::ExponentLedger {
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    exponent_ledger_declared(x0_frac, &declared)
}

/// Build [`LayerLeafFracs`] from the PUBLIC weights the caller handed the
/// forward. Mirrors `resident::model::faithful_inference`'s own leaf reads
/// mechanism-for-mechanism; see the field docs for why up/down differ from the
/// attention projections.
// Secret FP8 weight codes: zeroed on drop via SecretVec (no heap residue).
fn fp8_distinct_codes(w: &[Fp8]) -> Option<zkml_reduction::wipe::SecretVec<Fp8>> {
    use rayon::prelude::*;
    use zkml_reduction::wipe::SecretVec;
    struct MaskWipe([u64; 4]);
    impl Drop for MaskWipe {
        fn drop(&mut self) {
            for x in self.0.iter_mut() {
                // SAFETY: valid aligned slot in stack array.
                unsafe { std::ptr::write_volatile(x, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
    }
    let mask = if w.len() < (1 << 14) {
        let mut m = MaskWipe([0u64; 4]);
        for &f in w {
            if f.exp > 15 || f.mantissa > 7 {
                return None;
            }
            let c = ((f.sign as usize) << 7) | ((f.exp as usize) << 3) | (f.mantissa as usize);
            m.0[c >> 6] |= 1u64 << (c & 63);
        }
        m
    } else {
        let m = w
            .par_chunks(1 << 16)
            .map(|ch| {
                let mut m = MaskWipe([0u64; 4]);
                for &f in ch {
                    if f.exp > 15 || f.mantissa > 7 {
                        return None;
                    }
                    let c = ((f.sign as usize) << 7) | ((f.exp as usize) << 3) | (f.mantissa as usize);
                    m.0[c >> 6] |= 1u64 << (c & 63);
                }
                Some(m.0)
            })
            .try_reduce(|| [0u64; 4], |a, b| Some([a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]))?;
        MaskWipe(m)
    };
    let mut out = SecretVec::with_capacity(256);
    for c in 0..256usize {
        if (mask.0[c >> 6] >> (c & 63)) & 1 != 0 {
            out.push(Fp8 { sign: (c >> 7) != 0, exp: ((c >> 3) & 15) as u8, mantissa: (c & 7) as u8 });
        }
    }
    Some(out)
}

/// Exact declared leaf frac `9 + s_unemb` for `w_unemb` under `0xB9`/`0xF9`.
pub fn declared_unemb_frac(s_unemb: i32) -> Result<u32, String> {
    declared_weight_frac(s_unemb)
        .ok_or_else(|| format!("s_unemb={s_unemb} outside declared scale range [-9, 126]"))
}

/// Per-layer weight leaf fracs under `policy`:
/// - `Tightened` (`0xB8`/`0xF8`): strips trailing zeros (`9 + s - tz`).
/// - `Declared` (`0xB9`/`0xF9`): `scaled_weight_frac(Frac(9), s) == 9 + s`
///   for all 7 layer weight kinds (`wq, wo, wk, wv, gate, up, down`).
pub fn layer_leaf_fracs_with(lw: &LayerWeights<'_>, policy: WeightFracs) -> LayerLeafFracs {
    let ws = lw.scales;
    let silu = crate::scale::leaf_frac(lw.silu_table)
        .expect("SiLU table is a bounded dyadic leaf")
        .get();
    if policy.is_declared() {
        let decl = |s: i32, what: &str| -> u32 {
            let want = declared_weight_frac(s).unwrap_or_else(|| {
                panic!("declared {what} scale {s} outside [-9, 126]")
            });
            let f = crate::scale::scaled_weight_frac(crate::scale::Frac(9), s).get();
            debug_assert_eq!(f, want);
            f
        };
        return LayerLeafFracs {
            wq: vec![decl(ws.wq, "wq"); lw.heads.len()],
            wo: vec![decl(ws.wo, "wo"); lw.heads.len()],
            wk: vec![decl(ws.wk, "wk"); lw.kv.len()],
            wv: vec![decl(ws.wv, "wv"); lw.kv.len()],
            gate: decl(ws.gate, "gate"),
            up: decl(ws.up, "up"),
            down: decl(ws.down, "down"),
            silu,
        };
    }
    // Deduplicate valid 8-bit Fp8 codes before the commutative min/max leaf scan.
    let leaf = |w: &[Fp8], s: i32, what: &str| -> u32 {
        let res = match fp8_distinct_codes(w) {
            Some(ref d) => crate::scale::scaled_weight_leaf_frac(d, s),
            None => crate::scale::scaled_weight_leaf_frac(w, s),
        };
        res.unwrap_or_else(|| panic!("MLP {what} weights are not a bounded dyadic leaf"))
            .get()
    };
    let fmt = |w: &[Fp8], s: i32| {
        let qf = match fp8_distinct_codes(w) {
            Some(ref d) => crate::scale::quantized_frac(d),
            None => crate::scale::quantized_frac(w),
        };
        crate::scale::scaled_weight_frac(qf, s).get()
    };
    LayerLeafFracs {
        wq: lw.heads.iter().map(|h| fmt(h.wq, ws.wq)).collect(),
        wo: lw.heads.iter().map(|h| fmt(h.wo, ws.wo)).collect(),
        wk: lw.kv.iter().map(|g| fmt(g.wk, ws.wk)).collect(),
        wv: lw.kv.iter().map(|g| fmt(g.wv, ws.wv)).collect(),
        gate: leaf(lw.wgate, ws.gate, "gate"),
        up: leaf(lw.wup, ws.up, "up"),
        down: leaf(lw.wdown, ws.down, "down"),
        silu,
    }
}

pub fn layer_leaf_fracs(lw: &LayerWeights<'_>) -> LayerLeafFracs {
    layer_leaf_fracs_with(lw, active_weight_fracs())
}

/// The per-layer FIELD weights the model prover commits, built from the same
/// public [`LayerWeights`] the forward consumes — and, since wall #5a, with the
/// same per-tensor export scales applied ([`crate::scale::scaled_weight_field`]).
///
/// A function rather than a hand-rolled literal at each call site because the
/// forward and the commitment must embed the IDENTICAL tensor: a mismatch is not
/// a panic but a silent `VERIFIED=false` three arguments later
/// (`fix-one-grep-for-siblings`).
pub fn layer_field_weights(lw: &LayerWeights<'_>) -> LayerFieldWeights {
    let ws = lw.scales;
    let f = |w: &[Fp8], s: i32| crate::scale::scaled_weight_field(w, s);
    LayerFieldWeights {
        wq: lw.heads.iter().map(|h| f(h.wq, ws.wq)).collect(),
        wo: lw.heads.iter().map(|h| f(h.wo, ws.wo)).collect(),
        wk: lw.kv.iter().map(|g| f(g.wk, ws.wk)).collect(),
        wv: lw.kv.iter().map(|g| f(g.wv, ws.wv)).collect(),
        gate: f(lw.wgate, ws.gate),
        up: f(lw.wup, ws.up),
        down: f(lw.wdown, ws.down),
    }
}

/// NET (2). Recompute every derived exponent — and the RoPE tables — from leaves
/// the verifier holds independently, and refuse any declaration that differs.
///
/// `caps` supplies the DECLARED values (prover-supplied, and the same ones
/// [`exponent_ledger`] binds); `proof` supplies the cast reveals the recomputation
/// reads its intermediate formats off; everything else is verifier-held truth.
/// `proof.layers` is in REDUCTION order (last layer first), `caps` and `leaves`
/// in LAYER order.
///
/// Called by [`verify_model_sound`] BEFORE the ledger is absorbed, so a wrong
/// exponent is refused structurally, before any arithmetic runs.
/// The ONE lifter. Both families build their declarations with it, so neither can
/// validate a field the other does not.
/// `(n_vars, h_op_frac)` for one layer's `mlp.h` operand edge — the whole input
/// to [`zkml_reduction::resident::mlp::sound::committed_h_refusal`], read off a
/// capture rather than off the proof, so the question can be asked before the
/// reverse chain and by `examples/hfrac_preflight.rs` before anything is
/// committed at all.
pub fn h_operand_row(
    cap: &crate::resident::model::faithful_inference::LayerCapture,
) -> (usize, u32) {
    (cap.mlp.h.len().trailing_zeros() as usize, cap.mlp.h_op_frac)
}

pub fn declared_layer_fracs(cap: &crate::resident::model::faithful_inference::LayerCapture) -> DeclaredLayerFracs {
    let ac = &cap.attn_cap;
    DeclaredLayerFracs {
        x: cap.x_frac,
        n1: ac.n1_frac,
        v_pre: ac.v_pre_frac,
        rope_out: ac.rope_out_frac,
        attn: ac.attn_frac,
        avn: ac.avn_frac,
        num: ac.heads.iter().map(|h| h.num_frac).collect(),
        xc: cap.mlp.xc_frac,
        normed_edge: cap.mlp.normed_edge.as_ref().map(|e| (e.frac, e.op_frac)),
        gate: cap.mlp.gate_frac,
        h: cap.mlp.h_frac,
        h_op: cap.mlp.h_op_frac,
        h_s: cap.mlp.h_s,
        h_op_block: cap.mlp.h_op_block,
        out: cap.out_frac,
        x3: cap.x3_frac,
    }
}



pub fn attn_constants_of(cap: &crate::resident::model::faithful_inference::LayerCapture) -> AttnConstantsRef<'_> {
    let ac = &cap.attn_cap;
    AttnConstantsRef {
        c_scale: ac.c_scale,
        rope_c: &ac.rope_c,
        rope_s: &ac.rope_s,
        tables: &ac.tables,
    }
}

/// **THE OWNED LIFT OF A `LayerCapture` — everything downstream of the prover
/// reads off a capture, and nothing else.**
///
/// A `LayerCapture` is the forward's whole witness: `O(H·s²)` scores, the KV
/// cache, the `s × d_ff` MLP intermediates, the device handles — **27.92 GiB per
/// layer** at the reference shape, of which the census attributes ~83% to the
/// capture. Nobody past the reduction wants any of it. Two consumers exist and
/// they want the same handful of small public objects:
///
/// * [`verify_model_sound`] — the declaration, the four attention constants and
///   the MLP gather table (via [`LayerVerifyView`]);
/// * [`crate::verifier_boundary::statement_of`] — the declaration, the gather
///   table and the SiLU index spec.
///
/// So this is what the prover retains, and it is **`O(MB)` per layer against
/// the capture's `O(GiB)`**: `16·s·dh` B of RoPE table, one 32 KiB wide-exp
/// table set, the SiLU gather table and a fistful of `u32`s. **MEASURED** at
/// L=3, s=512, d_model=64, d_ff=128 (`capture.view` vs the `capture_bytes`
/// buckets, both on the bench's `[MEMCSV]` rows):
///
/// ```text
///   captures  76.50 MB   (attn.s2 37.75 + resid 11.21 + mlp.ff 8.45 +
///                         attn.head 6.80 + attn.pub 6.49 + attn.cells 4.72 + …)
///   views      0.96 MB   1.25%, i.e. 80x smaller
///   VmHWM    162.6 MB -> 107.1 MB   (-34%)
/// ```
///
/// **The one term that is not small-and-fixed is the gather table** — it grows
/// with `d_ff` (measured 125 -> 273 kB/layer as `d_ff` goes 128 -> 256) and
/// saturates in `s`. It is not optional and it is not new: `verify_model_sound_views`
/// holds the gather to it and `SoundInferenceStatement::mlp_table_inputs`
/// already ships it in every `.zkp`. It is `O(d_ff)`, not `O(s·d_ff)`.
///
/// That ratio is what makes `ZKML_CKPT=1` verify at all, and the census row
/// `capture.view` in the bench is what keeps it honest.
///
/// **It holds no [`crate::gpu_pipeline::DeviceResident`], and that is the
/// memory guarantee — a type property, not a comment.** If a field is ever
/// added that does, the checkpointing win is gone and nothing here would notice;
/// the gate that does notice is `ckpt_verifies_and_retains_only_views`.
///
/// The RoPE/wide-exp tables ARE the same for every layer in every model this
/// repo builds — and they are cloned per layer anyway. Sharing one copy would
/// make the verifier hold layer `L-1`'s tables against layer 0's proof, which is
/// precisely the substitution `attn_constants_of` refuses by construction on the
/// non-checkpointed path.
#[derive(Clone)]
pub struct LayerCaptureView {
    pub declared: DeclaredLayerFracs,
    pub silu_index: crate::resident::mlp::sound::SiluIndexSpec,
    /// The MLP's SiLU gather table, PROVER-SUPPLIED — held to the caller's
    /// public spec by `silu_specs`, never to itself (the A5 forgery).
    pub table: zkml_reduction::lookup::Table<B>,
    pub c_scale: B,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub wide_exp: zkml_reduction::wide_exp::WideExpTables<B>,
}

impl LayerCaptureView {
    pub fn of_capture(cap: &crate::resident::model::faithful_inference::LayerCapture) -> Self {
        let ac = &cap.attn_cap;
        Self {
            declared: declared_layer_fracs(cap),
            silu_index: cap.mlp.silu_index_spec(),
            table: cap.mlp.table.clone(),
            c_scale: ac.c_scale,
            rope_c: ac.rope_c.clone(),
            rope_s: ac.rope_s.clone(),
            wide_exp: ac.tables.clone(),
        }
    }

    pub fn constants(&self) -> AttnConstantsRef<'_> {
        AttnConstantsRef {
            c_scale: self.c_scale,
            rope_c: &self.rope_c,
            rope_s: &self.rope_s,
            tables: &self.wide_exp,
        }
    }

    /// The bytes this view retains, in the same buckets
    /// [`crate::resident::model::faithful_inference::capture_bytes`] uses — so the two
    /// can be read side by side and the checkpointing saving is a subtraction.
    pub fn view_bytes(&self, acc: &mut MemAcc) {
        acc.v("capture.view", &self.rope_c);
        acc.v("capture.view", &self.rope_s);
        for t in &self.wide_exp.int_tables {
            acc.v("capture.view", t);
        }
        for t in &self.wide_exp.tables {
            acc.v("capture.view", t);
        }
        acc.v("capture.view", &self.table.inputs);
        acc.v("capture.view", &self.table.outputs);
    }
}

/// NET (2), INFERENCE — [`validate_exponent_rows`] with [`ExponentRows::INFERENCE`].
///
/// `caps` supplies the DECLARED values (prover-supplied, and the same ones
/// [`exponent_ledger`] binds); `proof` supplies the cast reveals the recomputation
/// reads its intermediate formats off; everything else is verifier-held truth.
/// `proof.layers` is in REDUCTION order (last layer first), `caps` and `leaves` in
/// LAYER order.
///
/// Called by [`verify_model_sound`] BEFORE the ledger is absorbed, so a wrong
/// exponent is refused structurally, before any arithmetic runs.
///
/// # The fault mapping
///
/// The shared body raises the superset [`TrainExponentFault`]. With
/// [`ExponentRows::INFERENCE`] the `PublicParam` variant cannot be raised for a
/// mask / `c_scale` / table row (those rows are off), and `RmsParam` cannot be
/// raised at all (`rms` is `None`); `RowScale` and the RoPE-table `PublicParam`
/// can, and are mapped onto the `ExponentFault` shapes this entry point has always
/// returned. Every mapping is a REJECTION mapped to a REJECTION — nothing can turn
/// into an acceptance here.
#[allow(clippy::too_many_arguments)]
pub fn validate_exponents(
    x0_frac: u32,
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
    proof: &ModelSoundProof,
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    adims: AttnHalfDims,
) -> Result<(), ExponentFault> {
    if caps.len() != proof.layers.len() {
        return Err(ExponentFault::Arity { layer: 0, what: "per-layer list length" });
    }
    let declared: Vec<DeclaredLayerFracs> = caps.iter().map(declared_layer_fracs).collect();
    let constants: Vec<AttnConstantsRef<'_>> = caps.iter().map(attn_constants_of).collect();
    validate_exponents_declared(
        x0_frac, &declared, &constants, proof,
        &crate::resident::model::sound::LayerSource::Resident(&proof.layers), leaves, rope_cfg, adims,
    )
}

/// **THE SHIPPED FORWARD, TO LOGITS — no commitment, no capture, no proof.**
///
/// The same four primitives [`prove_model_sound_batch_spill`]'s forward block
/// runs, in the same order, over the same buffers: `run_forward_layers` (with
/// the row scales DERIVED inline when `row_scale_bits` is `Some`), the head's
/// own scale off `x_final`, `rmsnorm_resident`, and the unembedding GEMM. It
/// captures nothing, so it costs the forward and not the witness.
///
/// ponytail: this is the fifth site in the tree that spells the forward-to-logits
/// idiom (`resident_faithful_inference_forward`,
/// `resident_faithful_inference_sound` and the prove path are the others), and a
/// change to the prove path's forward that missed this one would make generation
/// and the proof disagree. That disagreement is NOT silent: it is exactly what
/// the caller's re-run check catches, which is why this is a small honest copy
/// rather than a refactor of the prove path's device-buffer plumbing.
///
/// Returns the host logits, the head row scales actually used and
/// `x_final_frac` — the three inputs [`crate::resident::head::sound::row_argmax`]
/// needs.
///
/// **`logit_rows`: `None` = the whole `s × vocab` window; `Some(rows)` = those
/// rows ALONE, `rows.len() · vocab` long and PACKED IN THE ORDER GIVEN** — so
/// `Some(&[pos])` is one row at offset 0, and a caller indexes by a row's place
/// in `rows`, NOT by its sequence position.
///
/// A greedy generator reads exactly one row and throws the other `s-1` away; the
/// speculative acceptor reads the `R` claimed rows and throws `s-R` away. The
/// unembedding is the single biggest GEMM in the model: `[D]` at Llama-3.2-1B
/// widths it is `2048 × 131072` = 268 M MACs per sequence row against one
/// layer's 60.9 M, i.e. **21.6 % of the whole L=16 forward BY MAC COUNT** — but
/// MEASURED at 39-55 % of an L=16 seq-64 forward on the host engine
/// (`speculative-drafting-built.md` §4.2.1) — and 81 % of an L=1 one.
///
/// The restricted arm is the SAME `witness_gemm_scaled` contracting the SAME
/// axis over the SAME `normed` rows and the SAME declared scales; what differs
/// is `a_row_vars`, and therefore only which limb plan the Ozaki dispatch picks.
/// A scale is a performance hint that costs limbs and nothing else — the prove
/// path's own head says so at its call site, `to_small_ints` says so in its own
/// words ("any scale the whole slice verifies at is exact, so this changes no
/// value anywhere — only how many bits carry it"), and the accumulation is exact
/// `i128` under an overflow guard that can only LOOSEN when rows are dropped. So
/// every returned row is bit-identical to the full GEMM's row — ASSERTED, not
/// assumed, by `the_generation_head_gemv_is_bit_equal_to_the_full_unembedding_row`
/// and `the_restricted_head_is_bit_equal_to_the_full_unembedding_rows`.
///
/// **NOTHING DOWNSTREAM OF THE GEMM IS A WHOLE-LOGITS FACT**, which is what makes
/// the restriction EXACT rather than a heuristic: `x_final_frac` comes out of the
/// layer stack (which runs on the full window either way), `final_rf` is derived
/// from all `s` rows of `x_final` BEFORE the head, `normed_s` is `leaf_frac` over
/// all `s` of those scales, and `w_unemb_frac` is a property of the weight. The
/// requant `row_argmax` performs is PER ROW, at that row's own scale. Restricting
/// the head therefore cannot move an argmax.
///
/// **The GEMM pays `rows.len().next_power_of_two()` rows**, because
/// `witness_gemm_scaled` takes a row count of `2^a_row_vars`; the pad rows repeat
/// `rows[0]` and are discarded. That is never worse than the full arm (`s` is a
/// power of two and `rows.len() <= s`), and at the acceptor's shape — 22 claimed
/// rows of a 64-window — it is 32 rows, i.e. **2× less head**.
#[allow(clippy::too_many_arguments)]
pub fn forward_logits(
    p: &mut GpuPipeline,
    x0: &[B],
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_unemb_dev: &crate::gpu_pipeline::DeviceResident<B>,
    unemb_s: Option<u32>,
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,
    logit_rows: Option<&[usize]>,
    // **THE GENERATION-ONLY K/V CACHE** — see
    // [`crate::resident::model::faithful_inference::KvCache`]. `None` on every
    // proving path. A FILL (`pos == None`) is byte-identical to `None` and only
    // records; a STEP (`pos == Some(p)`) requires `dims.n_s_vars == 0`.
    kv_cache: Option<&mut crate::resident::model::faithful_inference::KvCache>,
) -> (Vec<B>, Vec<B>, u32) {
    let (s, dm) = (dims.s(), dims.dm());
    if let Some(rows) = logit_rows {
        assert!(!rows.is_empty(), "a restricted head must ask for at least one logit row");
        assert!(rows.len() <= s, "a restricted head cannot ask for more rows than the window has");
        assert!(
            rows.iter().all(|&r| r < s),
            "every requested logit row is inside the window"
        );
    }
    let mut irs = row_scale_bits.map(crate::resident::model::faithful_inference::InlineRowScales::new);
    let mut reveal_d2h = 0usize;
    let (x_final, x_final_frac) = crate::resident::model::faithful_inference::run_forward_layers(
        p, x0, x0_frac, weights, rope_cfg, dims, &mut reveal_d2h, true, None, irs.as_mut(),
        kv_cache,
    );
    // THE HEAD'S ROW SCALE, from `x_final` — the buffer the head RMSNorm is about
    // to normalize, at the exponent the layer stack just reported. Byte for byte
    // the derivation the prove path runs one statement after its own forward.
    let final_rf: Vec<B> = match irs.as_ref() {
        Some(i) => {
            let xf = p.materialize(&x_final);
            crate::scale::rmsnorm_row_scales(&xf, crate::scale::Frac(x_final_frac), s, dm, i.target_bits).0
        }
        None => final_rf.to_vec(),
    };
    let normed = p.rmsnorm_resident(&x_final, &final_rf, s, dm);
    let normed_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(&final_rf).map(|f| f.get() + x_final_frac))
        .flatten();
    // THE HEAD, SOME ROWS OR ALL OF THEM — see the `logit_rows` doc. The
    // restriction is a host GATHER out of `normed` (`s × dm`, O(s·dm) — against
    // the `s·dm·V` GEMM it removes), re-adopted as a `2^a_row_vars`-row operand.
    let logits_dev = match logit_rows {
        Some(rows) => {
            let n = p.materialize(&normed);
            let a_row_vars = rows.len().next_power_of_two().trailing_zeros() as usize;
            // The pad rows repeat `rows[0]`: a REAL row, so the operand's
            // magnitudes stay in the range the Ozaki dispatch would have seen,
            // and their outputs are truncated away below.
            // ponytail: one GEMM at next_power_of_two rows overpays by < 2x (22
            // claimed -> 32). Exact R = one GEMM per set bit of R (22 = 16+4+2);
            // worth it only because `b_small_ints` (gemm-0922) lets the 2nd+ GEMM
            // over `W_unemb` skip its B scan — measure before building it.
            let a: Vec<B> = (0..1usize << a_row_vars)
                .flat_map(|i| {
                    let r = rows[if i < rows.len() { i } else { 0 }];
                    n[r * dm..(r + 1) * dm].iter().copied()
                })
                .collect();
            let a = p.adopt_resident_base(a);
            p.witness_gemm_scaled(
                &a, w_unemb_dev, normed_s, unemb_s, a_row_vars, dims.n_model_vars,
                dims.n_vocab_vars,
            )
        }
        None => p.witness_gemm_scaled(
            &normed, w_unemb_dev, normed_s, unemb_s, dims.n_s_vars, dims.n_model_vars,
            dims.n_vocab_vars,
        ),
    };
    let mut logits = p.materialize(&logits_dev);
    // DROP THE PAD ROWS. `logits` is `rows.len() · vocab` for a restricted head,
    // which is what the doc promises and what the one-row callers'
    // `debug_assert_eq!(logits.len(), vocab)` reads.
    if let Some(rows) = logit_rows {
        logits.truncate(rows.len() * dims.vocab());
    }
    (logits, final_rf, x_final_frac)
}

/// **GREEDY DECODE, THE WAY A SERVER DOES IT** — one forward per generated
/// token, each over the window filled so far, each feeding its own argmax back.
///
/// The forward is the SHIPPED one ([`forward_logits`]), which is what makes
/// "generate, then prove prompt+response once" a coherent product rather than
/// two programs. The window is the FULL sequence at every step with the
/// unwritten tail zeroed — attention is causal, so position `p`'s row does not
/// read position `p+1`; what a growing window and the final teacher-forced one
/// CAN disagree about is the row scales, which are whole-tensor facts. That is
/// the dynamic-scale obstruction, and the caller is required to catch it (see
/// `zkml_prove_to_file`): a divergence must REFUSE, never silently prove a
/// different response.
///
/// `prompt` is one id per sequence position; only its first `prompt_len` entries
/// are read. Returns `(the fed sequence, the response)` — `R = seq_len -
/// prompt_len + 1` tokens, the last of which has no position left to be fed at.
///
/// **`on_token` is called with `(id, this token's wall seconds)` the moment the
/// token exists**, before it is fed back — that is what lets a caller STREAM the
/// answer instead of printing it `R` forwards later. The library does not print;
/// stdout belongs to the binary ([`crate::resident::model::sound`] is linked into
/// the auditor's boundary crate too). `&dyn Fn` and not a generic so this stays
/// one monomorphisation, and shared rather than mutable because a
/// [`SeqInput::generate`] carries the same callback through a `&[SeqInput]`.
///
/// **This entry point owns its own `GpuPipeline`, so it runs ALL `R` steps and
/// the prover then runs the forward an `R+1`-th time.** That is the pre-2026-09-22
/// shape, kept reachable under `ZKML_RIW=0`. The shipped path is
/// [`SeqInput::generate`], which runs the first `R-1` steps on the PROVER's
/// pipeline and lets the prover's own capturing forward be step `R` — see
/// `docs/findings/run-is-witness-built.md` §2.
#[allow(clippy::too_many_arguments)]
pub fn generate_greedily(
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_embed_f: &[B],
    w_unemb_f: &[B],
    prompt: &[usize],
    prompt_len: usize,
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,
    // **THE EOS STOP SET.** Empty = fill the window, the pre-2026-09-22 shape.
    // Non-empty = stop at the first generated token in the set, INCLUSIVE, and
    // leave the rest of the window on its pad id. See [`SeqInput::eos_ids`].
    eos_ids: &[usize],
    on_token: &dyn Fn(usize, f64),
) -> (Vec<usize>, Vec<usize>) {
    let s = dims.s();
    let mut ids = generation_window(prompt, prompt_len, dims, w_embed_f);
    // **THE GENERATION PIPELINE HONOURS `ZKML_LAZY_MIRROR`.** It is built here,
    // inside the function, so no caller's `set_lazy_mirror` has ever reached it and
    // generation has never run lazy at all — every forward op computed its O(2ⁿ) CPU
    // oracle, and the resident ops that DO have kernels ran them IN ADDITION to that
    // host work rather than instead of it. Measured 2026-09-23 on an RTX PRO 6000:
    // 76 s/token at L=16 seq 32 with the card at 0-5% utilisation, `res.witness_gemm`
    // 100% device-dispatched and still 92.4% of the wall, because those seconds were
    // the oracle. Generation proves nothing, so this is a pure cost switch here.
    //
    // THIS ENTRY POINT IS THE `ZKML_RIW=0` PATH (and `ZKML_GEN_ONLY`'s). Under
    // run-is-witness — the default — generation runs on the PROVER's pipeline
    // instead, which takes its `lazy` from `prove_model_sound_batch_spill`'s
    // argument; `zkml_prove_to_file` now reads the same flag into it, so both
    // drivers answer to the flag and they cannot disagree.
    let mut p = GpuPipeline::new_lazy_from_env();
    let unemb_s = crate::ozaki_grad::forward_scales_enabled()
        .then(|| crate::scale::leaf_frac(w_unemb_f).map(|f| f.get()))
        .flatten();
    let w_unemb_dev = p.upload_base(w_unemb_f);
    let response = generate_into(
        &mut p, &mut ids, prompt_len - 1..s, x0_frac, weights, w_embed_f, &w_unemb_dev, unemb_s,
        w_unemb_f, final_rf, rope_cfg, dims, row_scale_bits, eos_ids, on_token,
    );
    (ids, response)
}

/// The fed window a generation run starts from: the prompt, and **token id 0 at
/// every unwritten position**, so an id that happened to be right cannot make
/// the loop look like it generated it.
///
/// Id 0's embedding row is NOT zero, and that matters: it means the tail rows
/// contribute real magnitudes to every whole-tensor reduction in the forward
/// from layer 0 onward, which is the dynamic-scale obstruction's mechanism
/// (`run-is-witness-built.md` §1.6).
fn generation_window(
    prompt: &[usize],
    prompt_len: usize,
    dims: InferenceDims,
    w_embed_f: &[B],
) -> Vec<usize> {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    assert_eq!(prompt.len(), s, "one prompt id per sequence position");
    assert!((1..=s).contains(&prompt_len), "1 <= prompt_len <= seq_len");
    assert_eq!(w_embed_f.len(), dm * vocab, "the embedding table is dm x vocab");
    let mut ids = prompt.to_vec();
    for i in ids.iter_mut().skip(prompt_len) {
        *i = 0;
    }
    ids
}

/// `x0` IS the gather of `ids` out of the embedding table — the identity
/// `prove_embed_gather` reduces to, and the reason moving an id keeps the window
/// provable.
fn gather_x0(ids: &[usize], w_embed_f: &[B], dims: InferenceDims) -> Vec<B> {
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| w_embed_f[k * vocab + ids[i]])
        .collect()
}

/// **THE GREEDY LOOP ITSELF**, on a pipeline the CALLER owns, over the positions
/// the caller names, feeding each argmax back into the caller's `ids`.
///
/// One spelling, two drivers: [`generate_greedily`] (its own pipeline, all `R`
/// positions) and the prover under [`SeqInput::generate`] (the prover's
/// pipeline, the first `R-1`, with its own capturing forward as step `R`). A
/// second copy would make the gates about the copy.
#[allow(clippy::too_many_arguments)]
fn generate_into(
    p: &mut GpuPipeline,
    ids: &mut [usize],
    positions: std::ops::Range<usize>,
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    w_embed_f: &[B],
    w_unemb_dev: &crate::gpu_pipeline::DeviceResident<B>,
    unemb_s: Option<u32>,
    w_unemb_f: &[B],
    final_rf: &[B],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    row_scale_bits: Option<u32>,
    eos_ids: &[usize],
    on_token: &dyn Fn(usize, f64),
) -> Vec<usize> {
    let (s, vocab) = (dims.s(), dims.vocab());
    let w_unemb_frac = crate::scale::leaf_frac(w_unemb_f)
        .expect("the unembedding is a bounded dyadic leaf by construction")
        .get();
    let mut response = Vec::with_capacity(positions.len());
    // **THE K/V CACHE** (`ZKML_KV_GEN`, default OFF since 2026-09-24 — it
    // refused 52% of the demo's questions; see `kv_gen_enabled`). The FIRST step of this loop
    // is an ordinary full-window forward that additionally RECORDS every layer's
    // K/V (FILL); every step after it is ONE query row against that cache (STEP),
    // which is `s`x less projection and MLP work per token. See
    // [`crate::resident::model::faithful_inference::KvCache`] for why it is a
    // heuristic and `docs/findings/run-is-witness-built.md` §8 for the decision
    // that says a heuristic generator is the right answer today (option A: the
    // prover's own prefill is the witness, and its argmax check REFUSES a
    // divergence rather than proving it).
    let mut cache = crate::resident::model::faithful_inference::kv_gen_enabled()
        .then(|| crate::resident::model::faithful_inference::KvCache::new(dims));
    // A STEP's window is ONE row; the cache carries the key axis.
    let dims_row = InferenceDims { n_s_vars: 0, ..dims };
    let mut n_step = 0usize;
    for (step, pos) in positions.enumerate() {
        let t_tok = std::time::Instant::now();
        let stepping = cache.is_some() && step > 0;
        n_step += usize::from(stepping);
        if let Some(c) = cache.as_mut() {
            c.pos = stepping.then_some(pos);
        }
        // ONE LOGIT ROW. This loop reads row `pos` and nothing else, and the
        // unembedding is 21.6% of the L=16 forward at real widths — see
        // [`forward_logits`]'s `logit_rows`. `logits` is therefore `vocab` long,
        // not `s · vocab`, and the row is at offset 0.
        let (logits, rf, x_final_frac) = if stepping {
            // THE INCREMENTAL STEP. Same kernels, same rounding, one row: `x0` is
            // the embedding row of `ids[pos]`, the row scales are the SUPPLIED
            // row `pos` (or derived from this one row), and the attention reads
            // the padded cache. `logit_rows = Some(&[0])` because the window IS the
            // row.
            let x0 = gather_x0(&ids[pos..=pos], w_embed_f, dims_row);
            let row_w: Vec<LayerWeights<'_>> = weights
                .iter()
                .map(|l| LayerWeights {
                    heads: l
                        .heads
                        .iter()
                        .map(|h| crate::resident::attn::block::HeadW { wq: h.wq, wo: h.wo })
                        .collect(),
                    kv: l
                        .kv
                        .iter()
                        .map(|k| crate::resident::attn::block::KvW { wk: k.wk, wv: k.wv })
                        .collect(),
                    wgate: l.wgate,
                    wup: l.wup,
                    wdown: l.wdown,
                    silu_table: l.silu_table,
                    attn_r: &l.attn_r[pos..=pos],
                    mlp_rf: &l.mlp_rf[pos..=pos],
                    scales: l.scales,
                })
                .collect();
            forward_logits(
                p, &x0, x0_frac, &row_w, w_unemb_dev, unemb_s, &final_rf[pos..=pos], rope_cfg,
                dims_row, row_scale_bits, Some(&[0usize][..]), cache.as_mut(),
            )
        } else {
            let x0 = gather_x0(ids, w_embed_f, dims);
            forward_logits(
                p, &x0, x0_frac, weights, w_unemb_dev, unemb_s, final_rf, rope_cfg, dims,
                row_scale_bits, Some(std::slice::from_ref(&pos)), cache.as_mut(),
            )
        };
        debug_assert_eq!(logits.len(), vocab, "the row arm returns one logit row");
        let t = crate::resident::head::sound::row_argmax(
            &logits, if stepping { rf[0] } else { rf[pos] }, x_final_frac, w_unemb_frac,
        )
        .expect(
            "every generated logits row must decode at `x_final_frac + leaf_frac(W_unemb)` — if \
             it does not, the row is past the mantissa budget and no proof of it could verify",
        );
        response.push(t);
        on_token(t, t_tok.elapsed().as_secs_f64());
        // **STOP AT EOS, INCLUSIVE.** The token is claimed — it is the last
        // claimed position — and nothing past it is generated or claimed. The
        // rest of the window keeps the pad id `generation_window` wrote, so it
        // is still FED and still committed; it is simply not part of the span.
        // The `.zkp` is admissible because `OutputClaim::span_ends_legally`
        // licenses a short span that ends on one of these tokens.
        //
        // NOT fed back either: a token that ends the answer has no successor in
        // the claim, and feeding it would make the pad tail a continuation of
        // something the span does not cover.
        if eos_ids.contains(&t) {
            break;
        }
        // FEED IT BACK. The last generated token has no position left in the
        // window — it is the one a proof binds by argmax alone.
        if pos + 1 < s {
            ids[pos + 1] = t;
        }
    }
    // **WHICH ARM DID THIS GENERATION TAKE?** One line, always on, once per
    // generation loop — not per step, and not behind `ZKML_PROFILE`.
    //
    // It exists because on 2026-09-24 the demo refused 52% of its questions and
    // finding out why took a controlled A/B over two ~400 s runs: NOTHING in the
    // tree said whether a forward had taken the cached arm, nor that the cached
    // arm's window is a different SIZE from the one the proof is about. Both
    // facts fit on this line, and both are the ones that bit.
    //
    // The cast gate is on the line for the same reason: `committed_cast_site`
    // keys on `n_vars`, i.e. the ELEMENT COUNT, i.e. the WINDOW — so a one-row
    // STEP and the final prefill can sit on opposite sides of it and derive
    // their fracs differently (`scope(perrow-0924)`). `mlp.h` is the widest
    // `Fp8` site and stands for the family.
    let (h_window, h_step) = (dims.n_s_vars + dims.n_ff_vars, dims.n_ff_vars);
    let gate = zkml_reduction::cast::committed_cast_min_vars();
    // Only the CACHED arm runs one-row forwards, so only it can straddle.
    let straddles = cache.is_some() && (h_window >= gate) != (h_step >= gate);
    eprintln!(
        "[GENARM] kv_gen={} forwards={} : {} | mlp.h n_vars window 2^{h_window}{} \
         (committed-cast gate 2^{gate}) -> {}",
        u8::from(cache.is_some()),
        response.len(),
        if cache.is_some() {
            format!("1 FILL (full window) + {n_step} STEP (1 row)")
        } else {
            format!("{} FULL (full window)", response.len())
        },
        if cache.is_some() { format!(", step 2^{h_step}") } else { String::new() },
        if straddles {
            "ARMS DIFFER: the STEP forwards took a different cast arm from the prefill the \
             proof is about"
        } else {
            "one arm"
        },
    );
    response
}

/// Prove a whole-model resident inference: run the capturing forward, then chain
/// logits → x_final → every layer → x0, and open x0.
///
/// `lazy` turns on [`GpuPipeline::set_lazy_mirror`]: the in-field forward keeps its
/// O(2ⁿ) results on the DEVICE instead of also computing the CPU-mirror oracle, and
/// the prover materializes only the buffers a reveal argument / a data-dependent
/// frac / a host elementwise step genuinely needs. Measured motivation: the forward
/// costs 17.0 s at real 1B dims — 2.3× the whole reduction chain — because every
/// `witness_gemm` recomputes `matmul_field` on the host. The proof is the SAME proof
/// either way (unlike `ZKML_TIMING_ONLY`, which stubs values with zeros), so `lazy`
/// is a pure cost switch and both arms are gated to verify.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound(
    pcs: &LigeroPcs,
    x0: &[B],
    x0_frac: u32,
    weights: &[LayerWeights<'_>],
    // **BY VALUE, NOT BORROWED** — see `prove_model_sound_batch_ckpt`'s `field_w`.
    // The caller hands the field weights over and stops holding them.
    field_w: Vec<LayerFieldWeights>,
    // **THE EMBEDDING TABLE** (`dm × Vocab`, the same layout as `w_unemb_f`) and
    // **THE PROMPT**. `x0` must BE the gather `x0[i][k] = w_embed_f[k·V + ids[i]]`
    // — `prove_embed_gather`'s `debug_assert` says so out loud, and the
    // verifier's sum-check is what refuses it when it is not. The PROMPT LENGTH
    // comes in; the claimed RESPONSE does not, because it is the teacher-forced
    // argmax of each claimed row and a prover naming it would only be naming
    // something the verifier recomputes.
    // BY VALUE — see `prove_model_sound_batch_ckpt`'s `w_embed_f`.
    w_embed_f: Vec<B>,
    ids: &[usize],
    prompt_len: usize,
    w_unemb_f: Vec<B>,
    final_rf: &[B],
    attn_r: &[Vec<B>],
    mlp_rf: &[Vec<B>],
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    // See [`SeqInput::row_scale_bits`]. `None` = the caller's `final_rf` /
    // `attn_r` / `mlp_rf` are used verbatim, which is every pre-existing caller.
    row_scale_bits: Option<u32>,
) -> ModelSoundOutcome {
    let seq = SeqInput {
        x0, weights, final_rf, attn_r, mlp_rf, ids, prompt_len, row_scale_bits,
        // NO EOS STOP. This entry point claims the window it is handed, whole;
        // the truncating door is `prove_model_sound_batch` with a non-empty
        // `SeqInput::eos_ids`.
        eos_ids: &[],
        // This entry point PROVES A WINDOW IT IS HANDED. The generating door is
        // `prove_model_sound_batch` with `SeqInput::generate` set — `zkml_prove_to_file`
        // is the only caller, and keeping it out of here leaves ten call sites unmoved.
        generate: None,
    };
    let (mut outs, committed) = prove_model_sound_batch(
        pcs, &[seq], x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy,
    );
    let mut out = outs.pop().expect("one sequence in, one outcome out");
    out.committed = committed;
    out
}

/// One sequence's side of a batched inference prove: everything that is a
/// function of THIS sequence's activations.
///
/// The split is not arbitrary — it is exactly where the batch economy lives. The
/// committed tensors (`field_w`, `w_unemb_f`) are the model and are IDENTICAL
/// across the batch; `attn_r` / `mlp_rf` / `final_rf` are RMSNorm row scales
/// derived from the activations
/// ([`crate::resident::model::faithful_inference::derive_inference_row_scales`]) and
/// `weights` differs across the batch only because those row scales are threaded
/// through it.
///
/// The TOKEN BINDING is per-sequence on both ends and lives here: `ids` is THIS
/// prompt (`x0` must be its gather out of the SHARED embedding table — see
/// [`prove_model_sound_batch`]'s `w_embed_f`), and `prompt_len` names WHERE
/// THIS sequence's response starts — the head reveals and derives an argmax
/// claim for every row from `prompt_len - 1` on. The embedding TABLE is the
/// model and is hoisted; the ids and the prompt length are the sequence and are
/// not.
pub struct SeqInput<'a> {
    pub x0: &'a [B],
    pub weights: &'a [LayerWeights<'a>],
    pub final_rf: &'a [B],
    pub attn_r: &'a [Vec<B>],
    pub mlp_rf: &'a [Vec<B>],
    /// THIS sequence's prompt. `x0[i·dm + k]` must equal `w_embed_f[k·V + ids[i]]`.
    pub ids: &'a [usize],
    /// **THE PROMPT LENGTH.** The head reveals and argmaxes every row from
    /// `prompt_len - 1` to `seq_len - 1` — `R = seq_len - prompt_len + 1` of
    /// them — and the response is the teacher-forced greedy continuation the
    /// forward already produced. `prompt_len = seq_len` is the one-row claim.
    pub prompt_len: usize,
    /// **DERIVE THE ROW SCALES INSIDE THE FORWARD** instead of taking the three
    /// fields above — `Some(target_bits)` is `ZKML_R_FRAC`, and it makes
    /// `final_rf` / `attn_r` / `mlp_rf` placeholders this function never reads.
    ///
    /// `None` is the SUPPLY path and stays: the wall-#4 mutation gate and
    /// [`crate::resident::model::faithful_inference::derive_inference_row_scales_certified`]
    /// exist to drive a DIFFERENT rule through it, and the forward cannot express
    /// a rule it does not contain.
    ///
    /// The two agree bit-for-bit at the shared rule — that is
    /// `inline_row_scales_match_the_shadow_forward_bit_for_bit`.
    pub row_scale_bits: Option<u32>,
    /// **THE EOS STOP SET** — what lets this sequence's claimed span end before
    /// the window does.
    ///
    /// EMPTY is every pre-2026-09-22 caller, byte for byte unmoved: the claim
    /// runs `prompt_len - 1 .. seq_len` and the window is filled. NON-EMPTY and
    /// the claim STOPS at the first claimed position whose argmax is in the set,
    /// inclusive; the window past it stays on its pad id, still fed and still
    /// committed, just not claimed.
    ///
    /// It is on the statement too, and it has to be: the verifier's rule is
    /// "short span ⇒ last claimed token in THIS set", and an auditor pins the
    /// set in its expectation. Here it is a per-SEQUENCE parameter because the
    /// prompt is (an Instruct turn and a base completion want different sets),
    /// while the embedding table is the model and is hoisted.
    pub eos_ids: &'a [usize],
    /// **RUN IS WITNESS: GENERATE HERE, AND LET THIS PROVER'S OWN FORWARD BE THE
    /// LAST GENERATION STEP.** `Some(on_token)` = `ids` is the PROMPT (its first
    /// `prompt_len` entries; the rest are ignored and re-zeroed) and `x0` is
    /// ignored, because both are about to be produced. `None` = every
    /// pre-2026-09-22 caller, byte for byte unmoved.
    ///
    /// The prover runs greedy steps `prompt_len-1 .. s-1` — `R-1` of them — on
    /// ITS OWN pipeline, and then its existing capturing forward over the
    /// finished window IS step `R`. So a generate-and-prove run costs `R`
    /// forwards, not `R+1`, and the witness is the run's rather than a repeat of
    /// it. It is EXACT and not a gate's opinion: the last generation step's `x0`
    /// IS the proved window's `x0`, by construction
    /// (`docs/findings/run-is-witness-built.md` §2).
    ///
    /// **Why the pipeline and not the captures.** `LayerCapture` owns
    /// `DeviceResident` handles whose id is documented pipeline-scoped
    /// (`gpu_pipeline.rs`), so handing captures across two `GpuPipeline`s is a
    /// buffer from another allocator's bookkeeping. Sharing the pipeline is the
    /// seam; "the run is the witness" says they are one execution anyway.
    ///
    /// `on_token(id, its wall seconds)` fires the moment each token exists —
    /// including the last, which is streamed here, straight off the claim, BEFORE
    /// the prove that would otherwise delay it by minutes. `&dyn Fn` because this
    /// struct is read through a `&[SeqInput]`.
    pub generate: Option<&'a dyn Fn(usize, f64)>,
}

/// Prove `B` INDEPENDENT sequences against ONE set of weight commitments.
///
/// **This is the whole batch notion, and it is deliberately a narrow one.** Read
/// this before quoting any number that comes out of it.
///
/// What is SHARED across the batch, and it is the complete list:
/// * the `7·L + 2` weight commitments and their resident device uploads (built
///   once, above the loop) — the `7·L` layer projections plus the unembedding
///   and the EMBEDDING table, which is weight-side for exactly the same reason
///   the others are: it is the model, not the prompt,
/// * the `GpuPipeline` those uploads live in.
///
/// What is NOT shared, per sequence: the `x0` commitment, the capturing forward,
/// the whole reduction chain, every weight OPENING, the `x0` opening, the
/// embedding-GATHER argument (the ids and the claim it lands on are the
/// sequence), the head's reveal of row `out_pos` and its output claim, and the
/// verify. Each sequence gets its own transcript and its own
/// [`ModelSoundOutcome`], so a batch of `B` is `B` proofs that happen to open the
/// same commitments — it is NOT one statement over `B` sequences.
///
/// **Why it cannot be more than this without a protocol change.** A genuinely
/// batched statement would either (a) pack the `B` sequences as `B·S` rows of one
/// window — refused outright, because `causal_mask_mle`
/// (`zkml_reduction::resident::attn::sound`) is a prefix scan over the flat row
/// index with no block-diagonal term, the verifier pins `rope.q_base == 0` and
/// `rope.n_seq_vars == dims.n_s_vars`, and the attention quadratic would go as
/// `(B·S)²` rather than `B·S²` (a LOSS) — or (b) fuse the `B` sequences' weight
/// claims into one opening per projection. (b) is the one worth building:
/// `reduce::batch_claims_multi` already accepts several claims per committed
/// instance, so only `fused_head_open`'s `one claim per head slice` arity and its
/// verifier mirror stand in the way. It is still a wire-version change, and it
/// requires all `B` chains to be LIVE at the fusion point, which multiplies the
/// prover's activation residency by `B`.
///
/// So: this axis shares exactly the bucket the prove-only headline convention
/// already EXCLUDES (`setup.commit`). It is here to MEASURE that, and to give the
/// (b) work a harness — not because it moves the headline.
///
/// `timings.commit` charges the shared weight commit ONCE, to sequence 0;
/// sequences `1..B` carry only their own `x0` commit. Summing `commit` over the
/// returned outcomes therefore gives the batch's true commit cost.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    // ponytail: env-read so the prototype touches one file and no call site;
    // `prove_model_sound_batch_ckpt` is the explicit door the FS gate uses.
    prove_model_sound_batch_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, None,
    )
}

/// [`prove_model_sound_batch`] at a statement version (spec v1.3 S-V): `sb13`
/// is the `SB13` the auditor also holds (`None` = version 2, no byte moves).
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_sv(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    sb13: Option<&[u8]>,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    let ckpt = zkml_reduction::runtime::flag("ZKML_CKPT");
    prove_model_sound_batch_spill_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt,
        layer_spill_dir().as_deref(), hiding_from_env(), sb13,
    )
}

/// [`prove_model_sound_batch`] with **activation checkpointing** stated rather
/// than read off the environment — see the `ckpt` doc inside the body.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_ckpt(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    // **BY VALUE — THE COMMIT TAKES THE BORROW.**
    //
    // `field_w` is read at exactly one place in this function: the weight-commit
    // loop below. Every later use is through `LayerCommitted`. Lending it
    // (`&[LayerFieldWeights]`) forced the CALLER to keep its own copy alive for
    // the whole run, so the same 8 B/param lived THREE TIMES at once — the
    // caller's `field_w`, the Ligero message (`LigeroProverState::msg`) and the
    // device mirror. MEASURED at real Llama-3.2-1B widths, `[MEMCSV]`:
    // `caller.field_w == commit.msg == commit.dev == 486 539 264 B/layer`
    // (0.453 GiB/layer each).
    //
    // Taking it by value and DROPPING each layer as it is committed removes one
    // of the three outright. The retained one is `commit.msg`, and
    // `crate::hash_pcs::LigeroProverState::msg` exists precisely so a caller that
    // needs the values back can read them there instead of keeping a second copy
    // — the training path's `Master` already does this.
    //
    // It is a MEMORY-LAYOUT change with no mathematical content: the same bytes
    // are committed in the same order, so every root, every opening and the
    // Fiat-Shamir fingerprint are byte-identical (gate:
    // `field_w_by_value_is_fs_neutral_and_singly_resident`).
    field_w: Vec<LayerFieldWeights>,
    // **THE EMBEDDING TABLE** (`dm × Vocab`, the same layout as `w_unemb_f`).
    // SHARED across the batch and committed once, above the per-sequence loop: it
    // is a weight, and every sequence's `x0` is a gather out of this same table.
    // The PROMPT that indexes it is per-sequence and lives on [`SeqInput`].
    //
    // BOTH BY VALUE, for `field_w`'s reason and with a bigger number on it: at the
    // real checkpoint these are `2048 x 131072` = 2.1 GiB EACH, they are committed
    // at exactly one place, and lending them made the caller hold 4.3 GiB of the
    // model for the whole run beside `setup.w_embed` / `setup.w_unemb`. The one
    // later read of `w_unemb_f` (`leaf_frac`, for the head's operand scale) is
    // served by `w_unemb.prover.msg()` — the same accessor, the same bytes.
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    prove_model_sound_batch_spill(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt, None,
        hiding_from_env(),
    )
}

/// [`prove_model_sound_batch_ckpt`] with **layer spilling** stated rather than
/// read off the environment — the same door `ckpt` has, for the same reason.
///
/// `spill_dir` is where the reverse chain writes each `LayerProof` as it is
/// produced instead of accumulating them (issue #36); `None` is the resident
/// arm. The environment name is `ZKML_SPILL_LAYERS` and only
/// [`prove_model_sound_batch`] reads it, so the gate
/// `spilling_is_fs_neutral` can drive both arms in one process without racing a
/// global.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_spill(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
    spill_dir: Option<&std::path::Path>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    prove_model_sound_batch_spill_sv(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt,
        spill_dir, hiding, None,
    )
}

/// [`prove_model_sound_batch_spill`] at a statement version (spec v1.3 S-V).
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_spill_sv(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
    spill_dir: Option<&std::path::Path>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    sb13: Option<&[u8]>,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    prove_model_sound_batch_spill_sv_ex(
        pcs, seqs, x0_frac, field_w, w_embed_f, w_unemb_f, rope_cfg, dims, label, lazy, ckpt,
        spill_dir, hiding, sb13, None, None,
    )
}

/// [`prove_model_sound_batch_spill_sv`] with optional in-process overrides for
/// self-check mode and declared `w_unemb_frac` (`9 + s_unemb`, `0xB9`/`0xF9`).
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sound_batch_spill_sv_ex(
    pcs: &LigeroPcs,
    seqs: &[SeqInput<'_>],
    x0_frac: u32,
    field_w: Vec<LayerFieldWeights>,
    w_embed_f: Vec<B>,
    w_unemb_f: Vec<B>,
    rope_cfg: &RopeConfig,
    dims: InferenceDims,
    label: &'static [u8],
    lazy: bool,
    ckpt: bool,
    spill_dir: Option<&std::path::Path>,
    // **WHICH COMMITMENT CLASSES HIDE**, stated rather than read off the
    // environment — the same door `ckpt` and `spill_dir` have. It reaches two
    // places: the commit calls below (`hiding.weights()` / `hiding.x0()`), and
    // `verifier_boundary::statement_of`, which does NOT take it as a parameter
    // but reads it back off the commitments this produced, so the published
    // policy cannot drift from the pads actually drawn.
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    // `SB13` at statement version 3, absorbed first; `None` at version 2.
    sb13: Option<&[u8]>,
    selfcheck_override: Option<crate::resident::model::selfcheck::SelfCheckMode>,
    w_unemb_frac_override: Option<u32>,
) -> (Vec<ModelSoundOutcome>, Vec<LayerCommitted>) {
    assert!(!seqs.is_empty(), "a batch has at least one sequence");
    if let Some(m) = zkml_reduction::runtime::fwd_lazy_exp_refusal(
        crate::v4_route::flag_open_only("ZKML_FWD_LAZY_EXP"),
        zkml_reduction::runtime::wit_dev_mode(),
    ) {
        panic!("{m}");
    }
    // Refuses a bad ZKML_SELFCHECK value before any work.
    let selfcheck = selfcheck_override.unwrap_or_else(crate::resident::model::selfcheck::mode);
    let wf_policy = match sb13 {
        Some(b) => weight_fracs_from_sb14(Some(b)),
        None => active_weight_fracs(),
    };
    if hiding.activations() {
        if let Some(msg) =
            zkml_reduction::resident::reduce::activation_width_refusal(dims.n_s_vars, dims.n_dim_vars)
        {
            panic!("{msg}");
        }
    }
    let (s, dm, vocab) = (dims.s(), dims.dm(), dims.vocab());
    let (ns, nm, nd, nf) =
        (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars);
    let hdims = HeadDims { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: dims.n_vocab_vars };
    let ldims = LayerDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
    let adims = AttnHalfDims {
        n_s_vars: ns,
        n_model_vars: nm,
        n_dim_vars: nd,
        n_q_heads: dims.n_q_heads,
        n_kv_heads: dims.n_kv_heads,
    };

    let mut p = GpuPipeline::new();
    p.set_lazy_mirror(lazy);
    // THE THIRD `ZKML_TIMING_ONLY` REFUSAL (red-team sweep, 2026-08-03, F11).
    // `TRAINING_SOUNDNESS_PLAN.md:676` states the rule absolutely —
    // "`ZKML_TIMING_ONLY` must never be honoured on the sound path" — and it was
    // asserted on only two of the three sound entry points
    // (`resident/head/backward_sound.rs:287`, `resident/model/train_sound.rs:2498`).
    // Sound INFERENCE, the path behind the 259x headline, was protected only BY
    // CONSTRUCTION: no caller sets it, so the env var cannot reach it. "No caller
    // does this" is not a guard — it is one refactor away from being false, and
    // it is the same asymmetry the "fix one, grep for siblings" law is about.
    // Timing-only stubs every O(2^n) mirror with ZEROS, so honouring it here
    // would prove the whole model over placeholders — and the proof would VERIFY.
    assert!(
        !p.is_timing_only(),
        "sound resident inference cannot run under ZKML_TIMING_ONLY: it stubs every O(2^n) \
         mirror with zeros, so the model would be proven over placeholders and the proof \
         would still verify. Unset ZKML_TIMING_ONLY (TRAINING_SOUNDNESS_PLAN.md:676)."
    );

    // PHASE MARKS, at exactly the four bucket boundaries `SoundTimings` reports.
    // A leaf's share of the WHOLE RUN is the wrong denominator for a prove-only
    // headline, and `res.*`/`hst.*` accrue in both the witness forward and the
    // prover, so prefix cannot separate them. The marks make each phase's own
    // leaf table a subtraction — see `profile::phase_mark`. Free unless
    // `ZKML_PROFILE=1`.
    ledger_mark(&p, "phase.start");
    crate::profile::phase_mark("phase.start");
    crate::profile::mem_mark("phase.start");

    // ---- commit the WEIGHTS (amortized over the batch, and over every token
    // this model ever serves) ----
    //
    // ABOVE the per-sequence loop: this is the one and only thing a batch shares.
    // The `x0` commitment stays inside, because it is the sequence.
    // ---- RUN IS WITNESS: the first `R-1` greedy steps, HERE -------------------
    //
    // See [`SeqInput::generate`]. **ABOVE the weight commit, and that placement
    // is MEASURED and not tidiness.** Run below it, the `R-1` remaining greedy
    // forwards execute against every Ligero prover state and device mirror this
    // model has — MEASURED on the real checkpoint at L=1 seq 64 they went from
    // 3.69 s to 7.40 s per forward, so the path SPENT more than the one forward
    // it saves. Above it, generation sees the pipeline the old two-program path
    // gave it, and `invalidate_weights` hands the commit a pipeline with nothing
    // pinned — the registry is an 8 GiB-capped SECOND host copy of every weight
    // it pins (`WEIGHT_CACHE_MAX_BYTES`), and leaving generation's pins in it
    // would make the prove's own uploads miss.
    //
    // It is BEFORE the `x0` commit for a harder reason: `x0` is the gather of
    // ids this has not produced yet.
    //
    // The transcript cannot move. Everything the weight commits absorb is a
    // function of the MODEL, and the ids are the ids either way — so a
    // generating run's `.zkp` is byte-identical to the two-program path's, which
    // is gated in and out of process.
    //
    // The `R`-th step is the capturing forward inside the loop. Nothing is
    // re-run.
    let mut gen_x0: Vec<B> = Vec::new();
    let mut gen_ids: Vec<usize> = Vec::new();
    let mut generated: Option<Vec<usize>> = None;
    let mut gen_secs = 0.0f64;
    if let Some(on_token) = seqs[0].generate {
        let seq = &seqs[0];
        assert_eq!(
            seqs.len(),
            1,
            "generate-mode is ONE sequence, not a batch: the batch axis shares only the weight \
             commitments, and B independent generations would be B independent greedy loops \
             with nothing shared between them"
        );
        assert!(
            seq.prompt_len < s,
            "SeqInput::generate at prompt_len == seq_len has NOTHING to generate — the response \
             is positions `prompt_len..seq`, and its first token is the argmax at `prompt_len - 1`"
        );
        let t_gen = std::time::Instant::now();
        gen_ids = generation_window(seq.ids, seq.prompt_len, dims, &w_embed_f);
        let unemb_s = crate::ozaki_grad::forward_scales_enabled()
            .then(|| crate::scale::leaf_frac(&w_unemb_f).map(|f| f.get()))
            .flatten();
        let w_unemb_dev = p.upload_base(&w_unemb_f);
        // `prompt_len-1 .. s-1`: `R-1` steps. The one that is missing is the
        // argmax at `s-1`, and that is the claim the capturing forward makes.
        generated = Some(generate_into(
            &mut p,
            &mut gen_ids,
            seq.prompt_len - 1..s - 1,
            x0_frac,
            seq.weights,
            &w_embed_f,
            &w_unemb_dev,
            unemb_s,
            &w_unemb_f,
            seq.final_rf,
            rope_cfg,
            dims,
            seq.row_scale_bits,
            seq.eos_ids,
            on_token,
        ));
        gen_x0 = gather_x0(&gen_ids, &w_embed_f, dims);
        // Hand the commit a pipeline with nothing pinned — see above.
        p.invalidate_weights();
        gen_secs = t_gen.elapsed().as_secs_f64();
    }

    let t_wcommit = std::time::Instant::now();
    // A multi-layer full-layer proof keeps no device copy of a committed
    // message: its openings use the host arm (device room for the C2' commit).
    #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
    crate::gpu1to1::k2::host_store::set_drop_device_msg(
        zkml_reduction::skel::stages().full && dims.n_layers > 1,
    );
    let nv_wcommit = crate::nvtx::range("commit");
    // THE EMBEDDING TABLE, committed exactly like the unembedding — same shape,
    // same layout, one more root. It is a SEPARATE commitment and not a reuse of
    // `w_unemb`: `tie_word_embeddings` is a per-checkpoint fact, and on the real
    // checkpoint the embedding the forward reads is not the fp8 operand the
    // unembedding GEMM contracts.
    //
    // HOISTED with the other `7·L + 1` weight commitments, and it belongs here for
    // exactly the same reason: `E` is the MODEL, identical for every sequence in
    // the batch. What is per-sequence about the input binding is the PROMPT — the
    // ids, the `x0` commit, the gather argument and its opening — and all four stay
    // inside the loop below.
    let w_embed = commit_w(pcs, &mut p, w_embed_f, nm + dims.n_vocab_vars, hiding.weights());
    // Read before the table moves: at version 4 the port commits nothing and
    // the prover state holds no message to read it from.
    let raw_w_unemb_frac = crate::scale::leaf_frac(&w_unemb_f)
        .expect("the unembedding is a bounded dyadic leaf by construction")
        .get();
    let w_unemb_leaf_frac = match (wf_policy, w_unemb_frac_override) {
        (WeightFracs::Declared, Some(f)) => {
            let max_f = (zkml_verifier::fasr_next::DECLARED_SCALE_MAX
                + zkml_verifier::fasr_next::DECLARED_WEIGHT_FRAC_BIAS) as u32;
            // The leaf frac is secret-derived: no message prints it.
            assert!(
                f >= raw_w_unemb_frac && f <= max_f,
                "declared w_unemb_frac {f} is below the leaf frac or above {max_f}"
            );
            f
        }
        (WeightFracs::Declared, None) => {
            panic!("WeightFracs::Declared requires explicit w_unemb_frac_override (9 + s_unemb)")
        }
        (WeightFracs::Tightened, Some(f)) => {
            assert!(f == raw_w_unemb_frac, "w_unemb_frac override requires WeightFracs::Declared");
            raw_w_unemb_frac
        }
        (WeightFracs::Tightened, None) => raw_w_unemb_frac,
    };
    let w_unemb = commit_w(pcs, &mut p, w_unemb_f, nm + dims.n_vocab_vars, hiding.weights());
    // SEVEN commitments per layer. The four attention projections are each
    // committed ONCE over their heads concatenated (`commit_heads`) rather than
    // once per head, which is what lets the four fused openings replace
    // `2·n_q + 2·n_kv` of them; the 3 MLP projections at `nm + nf` were already
    // one apiece and still batch into one device round trip.
    //
    // `into_iter`, NOT `iter`: each layer's `LayerFieldWeights` is DROPPED at the
    // end of its own iteration, so the caller's copy is gone before the next
    // layer's commit allocates. See the `field_w` parameter doc.
    #[allow(unused_mut)]
    let mut committed: Vec<LayerCommitted> = field_w
        .into_iter()
        .map(|lw| {
            // Destructured so each projection is MOVED into its own commit and
            // its device mirror, and is gone before the next one allocates.
            let LayerFieldWeights { wq, wo, wk, wv, gate, up, down } = lw;
            let wq = commit_heads(pcs, &mut p, wq, nm + nd, hiding.weights());
            let wo = commit_heads(pcs, &mut p, wo, nd + nm, hiding.weights());
            let wk = commit_heads(pcs, &mut p, wk, nm + nd, hiding.weights());
            let wv = commit_heads(pcs, &mut p, wv, nm + nd, hiding.weights());
            let mut mw =
                commit_w_batch(pcs, &mut p, vec![gate, up, down], nm + nf, hiding.weights())
                    .into_iter();
            LayerCommitted {
                wq,
                wo,
                wk,
                wv,
                gate: mw.next().expect("gate"),
                up: mw.next().expect("up"),
                down: mw.next().expect("down"),
            }
        })
        .collect();
    drop(nv_wcommit);
    let w_commit_t = t_wcommit.elapsed().as_secs_f64();
    #[cfg(feature = "skel")]
    crate::skel::full::mem_mark(0, "W committed");

    // **ACTIVATION CHECKPOINTING — `ZKML_CKPT=1`, DEFAULT OFF, MEASUREMENT ONLY.**
    //
    // The prover holds three simultaneous O(L) populations; `caps` is the biggest
    // of them and, at seq 4096 real widths, ~83% of the measured 27.92 GiB/layer.
    // With this on, the forward keeps only each layer's INPUT `x_l` (`s × d_model`)
    // and the exponents the ledger absorbs, and REBUILDS layer `l`'s capture from
    // `x_l` when the reverse chain reaches it — one extra forward pass in total,
    // not `L`.
    //
    // It is FS-NEUTRAL by construction and BY GATE (`ckpt_is_fs_neutral`): the
    // recomputed capture is the same pure function of `x_l` and the weights, so
    // every absorb, every challenge and the prover fingerprint are byte-identical.
    // A moved golden here is a recomputation bug, never a repin.
    //
    // **IT VERIFIES.** It used to fail closed — `verify_model_sound` takes
    // `&[LayerCapture]` and there were none, so `verified` stayed `false` and a
    // box run could not check itself in process. The reverse loop below now
    // retains a [`LayerCaptureView`] per layer (the declaration, the four
    // attention constants, the gather table and the SiLU index spec — MEASURED
    // 1.25% of the capture, see that type's docs) and `verify_model_sound_capview`
    // runs the SAME reduction body the capture path reaches. `verified` therefore
    // means exactly what it means with `ckpt` off, and both arms are held to it:
    // the bench's two `ZKML_CKPT` escape hatches are gone.
    //
    // `caps` still comes back EMPTY, and that is the point. The one consumer that
    // wants the big buffers (the bench's `[EXPONENT]` mantissa-budget diagnostic,
    // which reads `mlp.h` / `mlp.out` / `x3_wide`) prints a REFUSAL under `ckpt`
    // rather than silently skipping; every other consumer — `verify_model_sound`
    // and `verifier_boundary::statement_of` — takes the view.
    //
    let mut outcomes: Vec<ModelSoundOutcome> = Vec::with_capacity(seqs.len());
    for (bi, seq) in seqs.iter().enumerate() {
        // 1:1 port (K2): the owner end of this sequence's mirror entries.
        #[cfg(feature = "cuda_kernels")]
        let _mirror_seq = crate::gpu1to1::mirror::scope("prove.seq");
        let (x0, weights, final_rf, attn_r, mlp_rf) =
            (seq.x0, seq.weights, seq.final_rf, seq.attn_r, seq.mlp_rf);
        let (ids, prompt_len) = (seq.ids, seq.prompt_len);
        // E-18 (7): the (c2) logit-row map holds for R = 1 only.
        if crate::v4_route::c2_on() && prompt_len != s {
            panic!("REFUSED: logit row claims more than 1 position in a private-weights statement");
        }
        let mut timings = SoundTimings::default();

        let (x0, ids): (&[B], &[usize]) = match &generated {
            Some(_) => (&gen_x0, &gen_ids),
            None => (x0, ids),
        };
        timings.generate = if bi == 0 { gen_secs } else { 0.0 };
        // Sequence 0's `phase.start` was marked before the shared weight commit, so
        // its `setup.commit` leaf window covers the weight commit exactly as the
        // single-sequence path always did. Every later sequence restarts the window.
        if bi > 0 {
            crate::profile::phase_mark("phase.start");
        }
        let t_commit = std::time::Instant::now();
        let nv_commit = crate::nvtx::range("commit");
        let (x0_prover, x0_c): (LigeroProverState<B>, LigeroCommitment) =
            commit_evals(pcs, x0, ns + nm, hiding.x0());

        // The transcript seed: EVERY commitment, in a fixed canonical order.
        let mut roots: Vec<&LigeroCommitment> = vec![&x0_c, &w_embed.c, &w_unemb.c];
        for lc in &committed {
            for c in [&lc.wq.c, &lc.wo.c, &lc.wk.c, &lc.wv.c] {
                roots.push(c);
            }
            roots.push(&lc.gate.c);
            roots.push(&lc.up.c);
            roots.push(&lc.down.c);
        }
        // The shared weight commit is charged ONCE, to sequence 0 — see the fn doc.
        timings.commit =
            t_commit.elapsed().as_secs_f64() + if bi == 0 { w_commit_t } else { 0.0 };
        drop(nv_commit);
        crate::profile::phase_mark("setup.commit");
        crate::profile::mem_mark("setup.commit");

        // ---- the capturing forward ----
        // Exact content verification of `committed[l]` vs `weights[l]` once per sequence
        // (outside `PROVE`): unlocks zero-upload reuse of committed device weight handles
        // across Forward, P2, and P4 while staying 100% sound on drifted/tampered inputs.
        #[cfg(feature = "cuda_kernels")]
        let (layer_w_match, layer_w_leaves): (Vec<bool>, Vec<Option<[crate::scale::LeafReading; 3]>>) =
            if p.skip_witness_oracle() && committed.len() == weights.len() {
                let matches: Vec<bool> = committed
                    .iter()
                    .zip(weights.iter())
                    .map(|(c, w)| c.matches_weights(w))
                    .collect();
                let leaves: Vec<Option<[crate::scale::LeafReading; 3]>> = committed
                    .iter()
                    .zip(matches.iter())
                    .map(|(c, &ok)| if ok { c.mlp_leaf_readings(&mut p) } else { None })
                    .collect();
                (matches, leaves)
            } else {
                (vec![false; weights.len()], vec![None; weights.len()])
            };
        let t_fwd = std::time::Instant::now();
        let nv_fwd = crate::nvtx::range("forward");
        let mut caps = Vec::with_capacity(dims.n_layers);
        let mut reveal_d2h = 0usize;
        // ACTIVATION CHECKPOINTS — one host `x_l` (`s × d_model`) and one
        // `DeclaredLayerFracs` per layer. Empty unless `ckpt`.
        let mut ckpts: Vec<(zkml_reduction::wipe::SecretVec<B>, u32)> = Vec::new();
        let mut declared: Vec<DeclaredLayerFracs> = Vec::new();
        // The single layer's capture, kept so P2 and the reverse chain skip the redo.
        let mut kept_cap = crate::resident::model::faithful_inference::ScrubCaps::default();
        // `(n_vars, h_op_frac)` per layer — the committed-`mlp.h` pre-flight's
        // whole input. Collected on BOTH arms because `ckpt` drops the captures.
        let mut h_rows: Vec<(usize, u32)> = Vec::new();
        // **THE ROW SCALES, DERIVED BY THE FORWARD THAT IS BEING PROVEN.**
        // `Some` deletes `derive_inference_row_scales`'s shadow forward outright —
        // see [`crate::resident::model::faithful_inference::InlineRowScales`] for why the
        // values are bit-identical to the ones that shadow forward produced, and
        // therefore why the Fiat–Shamir fingerprint does not move.
        let mut irs = seq
            .row_scale_bits
            .map(crate::resident::model::faithful_inference::InlineRowScales::new);
        let mut derived_final_rf: Option<Vec<B>> = None;
        let (x_final, normed, logits) = crate::profile::timed("fwd.total", || {
            let (x_final, x_final_frac) = if ckpt {
                // THE CHECKPOINTED FORWARD. Same arithmetic, layer at a time,
                // keeping only the layer INPUT and the exponents the ledger
                // absorbs; the O(H·s²) capture is dropped at the end of each
                // iteration and REBUILT from `x_l` when the chain reaches layer
                // `l`. `run_forward_layers` already accepts a one-element slice
                // (the row-scale derivation drives it that way), which is why
                // this needs no new forward entry point — but it keys the weight
                // registry off `weight_site_layer + local index`, so the model
                // layer has to be stated or layer 0's weights are served to
                // every layer.
                // The capture here is read for its fracs only; the redo rebuilds it whole.
                let _light = crate::gpu1to1::flags::CapLight::on(
                    dims.n_layers > 1 && crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::Wfa),
                );
                let mut cur = zkml_reduction::wipe::SecretVec::new(x0.to_vec());
                let mut fr = x0_frac;
                // Restore whatever base the CALLER had, not 0 — the same
                // save/restore `run_forward_layers` does around its own loop,
                // because this function nests inside somebody else's.
                let site_base = p.weight_site_layer();
                for l in 0..dims.n_layers {
                    ckpts.push((zkml_reduction::wipe::SecretVec::new(cur.to_vec()), fr));
                    let mut one = crate::resident::model::faithful_inference::ScrubCaps::default();
                    p.set_weight_site_layer(site_base + l);
                    #[cfg(feature = "cuda_kernels")]
                    if layer_w_match[l] {
                        committed[l].seed_pipeline_weights(&mut p, site_base + l, weights[l].scales, layer_w_leaves[l]);
                    }
                    let (nx, nf) = crate::resident::model::faithful_inference::run_forward_layers(
                        &mut p, &cur, fr, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                        Some(&mut one.0),
                        // Layer at a time, so the derived scales accumulate in
                        // LAYER ORDER exactly as the whole-stack call below.
                        irs.as_mut(),
                        None,
                    );
                    declared.push(declared_layer_fracs(&one[0]));
                    h_rows.push(h_operand_row(&one[0]));
                    if dims.n_layers == 1 {
                        kept_cap = std::mem::take(&mut one);
                    }
                    cur = zkml_reduction::wipe::SecretVec::new(p.materialize(&nx));
                    fr = nf;
                }
                p.set_weight_site_layer(site_base);
                (p.upload_base(&cur), fr)
            } else {
                crate::resident::model::faithful_inference::run_forward_layers(
                    // WALL #5b: the MLP half's fp8 INPUT operand edge is ON for the sound
                    // inference path.
                    &mut p, x0, x0_frac, weights, rope_cfg, dims, &mut reveal_d2h, true,
                    Some(&mut caps),
                    irs.as_mut(),
                    None,
                )
            };
            // THE HEAD'S ROW SCALE, from `x_final` — the buffer the head RMSNorm is
            // about to normalize, at the exponent the layer stack just reported.
            // The shadow forward derived it from the identical `(buffer, frac)`
            // pair one statement after its own loop ended.
            derived_final_rf = irs.as_ref().map(|i| {
                let xf = p.materialize(&x_final);
                crate::resident::model::faithful_inference::rmsnorm_row_scales_par(
                    &xf,
                    crate::scale::Frac(x_final_frac),
                    s,
                    dm,
                    i.target_bits,
                )
                .0
            });
            let final_rf: &[B] = derived_final_rf.as_deref().unwrap_or(final_rf);
            let normed = p.rmsnorm_resident(&x_final, final_rf, s, dm);
            // THE UNEMBEDDING — the single biggest GEMM in the model, and the only
            // forward GEMM that was still passing `None` for BOTH operands.
            //
            // Size, so the priority is not a guess: at the real head it is
            // `s·d_model·V = s·2048·128256`, which is 4.3x ONE layer's entire
            // projection+MLP GEMM budget (`s·2048·60.9M/2048`). At the box's
            // measured L=4 seq 4096 shape that makes it ~half of all forward GEMM
            // work; at L=16 it is still ~21%.
            //
            // `None` for a dyadic operand means the balanced residue of `m·2^-f`,
            // i.e. a full ~2^62 field element, i.e. 9 int8 limbs. Both operands at 9
            // gives 81 limb-pair GEMMs where the on-grid scale gives a handful.
            // `w_unemb_frac` below is `scale::leaf_frac(w_unemb_f)` — the EXACT grid
            // of the committed unembedding, already computed once per sequence in
            // the head-claim block and hoisted here (it is loop-invariant; the head
            // still recomputes its own so its PROVE bucket measures what it always
            // measured).
            //
            // …and `normed`'s own scale, which used to stay `None` because
            // `x_final_frac` was only assembled from `declared` AFTER this closure.
            // It never had to be: the forward RETURNS it (`run_forward_layers`'
            // second element, previously dropped by `.0`) and the checkpointed
            // branch carries it in `fr`. `declared.last().x3` below is the same
            // number by a longer route — that derivation stays, because it is the
            // one the verifier MIRRORS off the ledger; this is only the prover's
            // cost hint.
            //
            // `normed = x_final ⊙ r` row-wise, so its grid is `x_final_frac +
            // leaf_frac(final_rf)` (the shared frac over the whole row-scale
            // vector — `r` differs per row and the operand needs ONE grid).
            //
            // MEASURED (laptop, real checkpoint, real widths, L=1 seq 32,
            // `ZKML_OZAKI_STATS=1`): this GEMM ran `l_a=9 × l_b=8 = 72` limb-pair
            // launches with both scales `None`, and `l_a=9 × l_b=3 = 27` with only
            // `unemb_s` threaded — `l_a` stayed at the full-width 63-bit residue
            // both times. That 9 is this line.
            //
            // It is also a MEMORY wall, not only a time one: the fused resident
            // arm allocates `Mp·Np·l_a·l_b·4` bytes in ONE `cudaMalloc`
            // (`cuda/ozaki_operand_planes.cu`), which at seq 4096 / V=131072 is
            // **154.6 GB at 72 pairs** and 58.0 GB at 27 — neither fits an 80 GB
            // H100 beside the model, so the arm nulls and `witness_gemm_scaled`
            // silently falls back to a host `matmul_field` of 1.1e12 field MACs.
            // That is the shape of the 176 s L-INDEPENDENT intercept in
            // `res.witness_gemm = 176.10 + 12.02·L`, and the dispatch census
            // cannot see it: `Probe::attempt` records `LaunchFailed`, then the
            // host-rebuild arm's `hit()` OVERWRITES it with `Device`.
            //
            // A scale is a performance hint — a wrong one costs limbs and nothing
            // else — so both arms must produce the identical FSPRINT. They do
            // (gated on the box per BOX_RUNBOOK_V2 §12.3).
            let scales_on = crate::ozaki_grad::forward_scales_enabled();
            let unemb_s = scales_on
                .then_some(w_unemb_leaf_frac);
            let normed_s = scales_on
                .then(|| crate::scale::leaf_frac(final_rf).map(|f| f.get() + x_final_frac))
                .flatten();
            let logits_dev = p.witness_gemm_scaled(
                &normed, &w_unemb.dev, normed_s, unemb_s, ns, nm, dims.n_vocab_vars,
            );
            let logits = p.materialize(&logits_dev);
            (x_final, normed, logits)
        });
        if !ckpt {
            declared = caps.iter().map(declared_layer_fracs).collect();
            h_rows = caps.iter().map(h_operand_row).collect();
        }
        // ---- THE COMMITTED-`mlp.h` PRE-FLIGHT, RAISED HERE --------------------
        //
        // `committed_h_arm` is a function of `(n_vars, h_op_frac)`, and both are
        // fixed by the forward that just ran. Asking now costs nothing and
        // answers the question the reverse chain would otherwise answer at the
        // FAILING LAYER — 17-25 min into a run on the real checkpoint, with the
        // layer index unknown because the site does not carry one
        // (`docs/findings/chat-demo.md` §3.2, `docs/findings/private-weights-l16-ceiling.md`).
        //
        // It is a PANIC and not a fallback for the reason `FLAGS.md` incident 1
        // gives: a knob that says ON must be ON, and the reveal fallback would
        // ship `h_committed` AND a full reveal of `h`.
        //
        // `examples/hfrac_preflight.rs` raises the SAME message off the SAME
        // predicate before anything here is committed. This check is the
        // backstop, not the product: by the time it fires the weights are
        // committed, because the forward needs no commitment and the commit
        // needs no forward — reordering the two is a peak-RSS question at the
        // reference shape and is not taken here.
        for (l, &(nv, f)) in h_rows.iter().enumerate() {
            if let Some(msg) =
                zkml_reduction::resident::mlp::sound::committed_h_refusal(Some(l), nv, f)
            {
                panic!("{msg}");
            }
        }
        // ---- INLINE MODE: adopt the scales the forward just derived ------------
        //
        // Everything downstream — the layer reductions, the head, and the three
        // plaintext row-scale fields of the proof — reads these, and `weights` has
        // to be rebuilt with them too: under `ZKML_CKPT=1` the prove loop RE-RUNS
        // layer `l` from its checkpoint through `&weights[l..=l]` (the "THE
        // RECOMPUTE" block below), and a recompute against the caller's
        // PLACEHOLDER scales would produce a different capture and a different
        // transcript. The recompute is deliberately left on the SUPPLY path
        // (`inline_rs = None`) rather than re-deriving: derive-once-reuse is what
        // makes the checkpointed arm bit-identical to the unchecked one, which is
        // what `ckpt_is_fs_neutral` asserts.
        let derived_weights: Option<Vec<LayerWeights<'_>>> = irs.as_ref().map(|i| {
            assert_eq!(i.attn_r.len(), dims.n_layers, "one derived attn scale per layer");
            assert_eq!(i.mlp_rf.len(), dims.n_layers, "one derived mlp scale per layer");
            weights
                .iter()
                .enumerate()
                .map(|(l, w)| LayerWeights {
                    heads: w.heads.iter().map(|h| crate::resident::attn::block::HeadW { wq: h.wq, wo: h.wo }).collect(),
                    kv: w.kv.iter().map(|k| crate::resident::attn::block::KvW { wk: k.wk, wv: k.wv }).collect(),
                    wgate: w.wgate,
                    wup: w.wup,
                    wdown: w.wdown,
                    silu_table: w.silu_table,
                    attn_r: &i.attn_r[l],
                    mlp_rf: &i.mlp_rf[l],
                    scales: w.scales,
                })
                .collect()
        });
        let weights: &[LayerWeights<'_>] = derived_weights.as_deref().unwrap_or(weights);
        let attn_r: &[Vec<B>] = irs.as_ref().map_or(attn_r, |i| &i.attn_r);
        let mlp_rf: &[Vec<B>] = irs.as_ref().map_or(mlp_rf, |i| &i.mlp_rf);
        let final_rf: &[B] = derived_final_rf.as_deref().unwrap_or(final_rf);
        timings.forward = t_fwd.elapsed().as_secs_f64();
        drop(nv_fwd);
        ledger_mark(&p, "fwd.witness");
        crate::profile::phase_mark("fwd.witness");
        crate::profile::mem_mark("fwd.witness");

        // ---- the chain ----
        let t_prove = std::time::Instant::now();
        let nv_prove = crate::nvtx::range("PROVE");
        // **THE COMMITTED ROW SCALES** (`ZKML_COMMITTED_ROWSCALE`, class S,
        // default 0 — `zkml_reduction::committed_rowscale`). ONE commitment over
        // the slot-major concatenation of all `2L+1` vectors; the three PROOF
        // fields go out EMPTY and the `2L+2` per-site claims are discharged by
        // one batch and ONE opening below.
        //
        // HIDING IFF `x0` HIDES, and the bit is the statement's own: the row
        // scales are a function of the PROMPT, so a private prompt needs them
        // padded and an open-weights public-prompt run does not
        // (`HidingPolicy::X0`). `hiding.x0()` is the same read `x0`'s own commit
        // does four hundred lines up, so prover and auditor cannot drift.
        let rowscale_on = zkml_reduction::committed_rowscale::committed_rowscale_on();
        let rowscale_nsv = zkml_reduction::committed_rowscale::n_slot_vars(dims.n_layers);
        // The hiding arm buys zero variables until the pad is a promise the shape
        // can keep — DERIVED, and by the auditor too. See `n_pad_vars`.
        let rowscale_npv = zkml_reduction::committed_rowscale::n_pad_vars(
            ns + rowscale_nsv,
            pcs.queries,
            hiding.x0(),
        );
        let rowscale_nv = ns + rowscale_nsv + rowscale_npv;
        // The committed column is the INTEGER MANTISSA `u = r·2^leaf_frac`, and
        // `concat_message` returns the declared fracs with it — ONE `leaf_frac`
        // walk, feeding both the message and `ModelSoundProof::rowscale_fracs`.
        // `range_w` is the tree's virtual witness `(u−1)/2`, built here (it is the
        // one place the plaintext column is in hand) and PANICKING LOUDLY on a
        // mantissa the public table cannot hold.
        let rowscale_st = rowscale_on.then(|| {
            let (msg, fracs) = zkml_reduction::committed_rowscale::concat_message(
                final_rf, attn_r, mlp_rf, ns, rowscale_npv,
            )
            .expect("every row-scale vector is one scalar per sequence position");
            let range_w = zkml_reduction::committed_rowscale::range_witness(&msg);
            let dev = p.upload_base(&msg);
            // E-18 form C: no port Ligero commitment of the column at version 4 private (11.1).
            let (st, c) = if crate::v4_route::c2_on() {
                (None, crate::v4_route::c2_zero_commitment(hiding.x0()))
            } else {
                let (st, c) = crate::profile::timed("prove.rowscale", || commit_evals(pcs, &msg, rowscale_nv, hiding.x0()));
                (Some(st), c)
            };
            // Private profile at version 4: the message is staged into oracle 6 (11.4 (c2)).
            let staged = zkml_reduction::skel::private_v4().then_some(msg);
            (st, c, dev, fracs, range_w, staged)
        });
        let rowscale_sink: std::cell::RefCell<Vec<crate::matmul::EvalClaim<E>>> =
            std::cell::RefCell::new(Vec::new());
        let rowscale = rowscale_st.as_ref().map(|(_, c, _, fracs, _, _)| {
            zkml_reduction::committed_rowscale::RowScaleRef {
                c,
                fracs,
                n_row_vars: ns,
                n_slot_vars: rowscale_nsv,
                n_pad_vars: rowscale_npv,
                slot: zkml_reduction::committed_rowscale::SLOT_FINAL,
                sink: &rowscale_sink,
            }
        });
        let mut t = Transcript::new(label);
        zkml_reduction::stmt_v13::absorb_first(&mut t, sb13);
        #[cfg(feature = "skel")]
        crate::skel::v4::end::absorb_mr14(&mut t);
        // DYADIC REWORK (DYADIC_REWORK.md §2.3): bind every PUBLIC EXPONENT the proof
        // depends on into the transcript BEFORE the first challenge is squeezed. Until
        // now the fracs reached the verifier inside the prover's capture struct, out of
        // band and unabsorbed — an unbound public parameter, the same defect class as
        // the unbound Ligero opening. With the ledger absorbed, a prover and a verifier
        // who disagree about ANY exponent are running two different protocols.
        let stmt_v3 = sb13.is_some();
        assert_eq!(stmt_v3, zkml_reduction::stmt_v13::port_stmt_v3(), "SB13 and the fp8 grid disagree");
        crate::profile::timed("hst.exp_ledger", || {
            zkml_reduction::resident::model::sound::exponent_ledger_declared_v4(
                x0_frac,
                &declared,
                stmt_v3,
                zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4,
            )
            .absorb(&mut t)
        });
        // …and the one leaf exponent that ledger never carried. See
        // [`silu_leaf_ledger`]: it is what makes the auditor boundary's derived-SiLU
        // format tag bound UNCONDITIONALLY rather than only where the two public
        // tables happen to differ at a bin the gather touched.
        //
        // KEYED, because it is O(#params) and it is INSIDE the headline. Everything
        // above it in this phase is O(1) in the model size; `layer_leaf_fracs` reads
        // every gate/up/down weight (3 x d_model x d_ff per layer) to derive their
        // public leaf exponents, and until it was keyed it sat in the unkeyed
        // residue — which was HALF of PROVE at real dimensions.
        let leaf_fracs: Vec<LayerLeafFracs> = crate::profile::timed("hst.leaf_fracs", || {
            use rayon::prelude::*;
            weights.par_iter().map(|lw| layer_leaf_fracs_with(lw, wf_policy)).collect()
        });
        silu_leaf_ledger(&leaf_fracs).absorb(&mut t);
        zkml_reduction::resident::model::sound::absorb_p1_v3_tail(&leaf_fracs, stmt_v3, &mut t);
        let _prove_guard = crate::profile::scope("prove.total");
        // The head's `in_frac`: `x_final` IS the last layer's `x3`. The verifier
        // derives the same value from the ledger it has just validated
        // (`validate_exponents_declared`'s `head.rms_in` row), so this is a
        // MIRRORED derivation, not a parameter the prover chooses.
        let x_final_frac = declared.last().map_or(x0_frac, |d| d.x3);
        // THE OUTPUT CLAIM, DERIVED. `torch.argmax` of the row the forward already
        // produced — the head proves whatever claim it is handed, so this line is
        // where the shipped prover's honesty about the completion lives.
        //
        // PER SEQUENCE, and it has to be: `logits` is THIS sequence's, and so are
        // `out_pos`, the revealed row and every absorb the head does with them. The
        // only loop-invariant piece here is `w_unemb_frac`, a scan of the shared
        // unembedding — left in the loop deliberately so that sequence 0's PROVE
        // bucket measures exactly what the single-sequence path always measured.

        let w_unemb_frac = w_unemb_leaf_frac;
        // ONE ARGMAX PER CLAIMED POSITION, over the teacher-forced window the
        // forward just ran. The RESPONSE is what these rows say it is; nothing
        // here re-runs generation.
        // **THE EOS STOP, ON THE CLAIM ITSELF.** The span runs from
        // `prompt_len - 1` and ends at the window end OR at the first claimed
        // position whose argmax is in `seq.eos_ids`, whichever comes first. The
        // window past it is still FED (its pad ids are committed and gathered
        // like any other row) and simply not CLAIMED — which is exactly what
        // `OutputClaim::span_ends_legally` licenses, and what stops an Instruct
        // checkpoint's post-`<|eot_id|>` rambling from costing a full-window
        // forward per token.
        let no_argmax = zkml_reduction::skel::stages().bwd
            && zkml_reduction::resident::head::sound::training_no_argmax_enabled();
        let out_claim = if no_argmax {
            assert!(
                prompt_len == s && seq.eos_ids.is_empty() && seq.generate.is_none(),
                "training no-argmax requires prompt_len == seq_len, empty eos_ids, and no generate"
            );
            crate::resident::head::sound::OutputClaim {
                prompt_len: s,
                response: Vec::new(),
                eos_ids: Vec::new(),
            }
        } else {
            let mut response = Vec::with_capacity(s + 1 - prompt_len);
            for p in prompt_len - 1..s {
                let t = crate::resident::head::sound::row_argmax(
                    &logits[p * vocab..(p + 1) * vocab],
                    final_rf[p],
                    x_final_frac,
                    w_unemb_frac,
                )
                .expect(
                    "every claimed logits row must decode at `x_final_frac + \
                     leaf_frac(W_unemb)` — if it does not, the row is past the mantissa \
                     budget and no verifier will accept the claim",
                );
                response.push(t);
                if seq.eos_ids.contains(&t) {
                    break;
                }
            }
            crate::resident::head::sound::OutputClaim {
                prompt_len,
                response,
                eos_ids: seq.eos_ids.to_vec(),
            }
        };

        // ---- RUN IS WITNESS: the closing half ---------------------------------
        //
        // The capturing forward above WAS generation step `R`. Two things follow,
        // and both happen HERE rather than in the caller, because here is before
        // the prove rather than after it.
        if let Some(on_token) = seq.generate {
            let want = generated.as_ref().expect("generate mode produced a response prefix");
            // 1. **FAIL CLOSED, AND `prove` EARLIER THAN IT USED TO.** A growing
            //    generation window and the final teacher-forced window are two
            //    different tensors and the declared exponents are whole-tensor
            //    facts (`run-is-witness-built.md` §1), so an argmax CAN move
            //    between what this run fed back and what the proved window says.
            //    A proof of the final window whose argmaxes are not the tokens the
            //    server fed would be a TRUE statement about a response nobody
            //    produced. `zkml_prove_to_file` has refused that since
            //    2026-09-21 — but only after the whole prove had run. This check
            //    is the same refusal with the prove still ahead of it, so a
            //    divergence costs a forward instead of an hour.
            if let Some(i) = want.iter().zip(&out_claim.response).position(|(a, b)| a != b) {
                panic!(
                    "REFUSED — THE TEACHER-FORCED WINDOW DOES NOT REPRODUCE THE RESPONSE THIS \
                     RUN GENERATED, so nothing is proved.\n\
                     First divergence at response index {i} = claimed position {}: generated \
                     {:?}, final window {:?}.\n\
                     generated (the {} fed-back tokens) = {want:?}\n\
                     final window                       = {:?}\n\
                     This is the dynamic-scale obstruction (run-is-witness-built.md §1.6): the \
                     growing generation window and the final prefill-shaped window declare \
                     different row scales or exponents, so an argmax moved. It is FAIL-CLOSED by \
                     construction, and the shape and position above are the finding to report.",
                    prompt_len - 1 + i,
                    want.get(i),
                    out_claim.response.get(i),
                    want.len(),
                    out_claim.response,
                );
            }
            // **AND THE SAME REFUSAL ON THE LENGTH.** The loop above compares
            // the OVERLAP; with an EOS stop the two sides can also disagree on
            // WHERE they stopped. They must not: the generated prefix covers
            // `prompt_len-1 .. s-1`, so the claim is exactly one longer unless
            // generation itself ended on an EOS token, in which case the
            // teacher-forced window must have found the same one at the same
            // index and truncated identically.
            let gen_stopped = want.last().is_some_and(|t| seq.eos_ids.contains(t));
            let want_len = want.len() + usize::from(!gen_stopped);
            assert_eq!(
                out_claim.response.len(),
                want_len,
                "REFUSED — THE TEACHER-FORCED WINDOW STOPS SOMEWHERE ELSE THAN THIS RUN DID. \
                 Generation produced {} token(s) (EOS-terminated: {gen_stopped}) so the claim \
                 must span {want_len}; it spans {}. eos_ids = {:?}, generated = {want:?}, final \
                 window = {:?}. Same fail-closed reason as the divergence above: a span the run \
                 did not produce is a true statement about a response nobody generated.",
                want.len(),
                out_claim.response.len(),
                seq.eos_ids,
                out_claim.response,
            );
            // 2. **STREAM THE LAST TOKEN NOW.** It is the argmax at `s-1`, it has
            //    no position left to be fed at, and it exists the moment the
            //    forward does. Emitting it here rather than from the caller is
            //    what keeps the demo's order intact: the whole answer is on
            //    screen BEFORE "proving...", not after it.
            //    The wall reported is the capturing forward's, which is this
            //    token's forward — the same quantity every earlier token got.
            //    UNLESS generation already stopped at EOS: then the last
            //    claimed token was produced — and streamed — by the greedy loop
            //    itself, and the capturing forward's window end is past the end
            //    of the span. Emitting it again would put a token on the stream
            //    that `RESPONSE=` does not carry.
            if !gen_stopped {
                on_token(
                    *out_claim.response.last().expect("R >= 1 claimed positions"),
                    timings.forward,
                );
            }
        }

        // **THE PROMPT ARM, DECIDED ONCE AND BEFORE THE FIRST ABSORB.** It has to
        // be: the head absorbs the ids at the TOP of the chain and the embedding
        // argument spends them at the BOTTOM, so a decision taken between the two
        // would leave the prover absorbing a prompt the verifier does not.
        // (Measured: it did, and the whole-model proof failed its own verify.)
        let private = crate::resident::embed_scatter_sound::private_prompt();
        assert!(
            !private || hiding.x0(),
            "ZKML_PRIVATE_PROMPT=1 needs ZKML_HIDE to include `x0`: with the ids out of the \
             statement, `x0_root` IS the prompt commitment, and a recognisable one is a \
             dictionary oracle on the prompt. `SoundInferenceStatement::shape_ok` refuses the \
             pair, so this would produce a statement no auditor accepts."
        );
        // The EMPTY slice is the private arm — `absorb_token_ids` absorbs nothing
        // at all for it, not even the domain tag.
        let head_ids: &[usize] = if private { &[] } else { ids };
        // REGIONS over the PROVE phase. Purely a re-labelling of residue that was
        // already being counted (`profile::region`'s contract: never summed into
        // `keyed`), added because `UNKEYED RESIDUE 66.4% of PROVE` had no
        // attribution at all — the only regions in the tree were the forward's
        // `fwd.*` and the verifier's `vrf.*`.
        // The full-layer path: P2 of the new arguments before the head (spec 2.5).
        // Under `ckpt` the layer's capture is recomputed here and reused below.
        #[allow(unused_mut)]
        let mut full_redo = std::mem::take(&mut kept_cap);
        // Layers 0 .. L-1, each from its own capture; the last capture is kept
        // for the reverse chain, which starts at layer L-1.
        // Scrubs kept layer state, CHAIN_LAYER_COLS, and LAYER_BWD_LIN on Ok, Err, or unwind.
        #[cfg(feature = "skel")]
        let _proof_guard = crate::skel::full::ProofGuard::new();
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        let ce_seed = crate::tv::bwd_engine::nano_wgrads_enabled().then(|| {
            crate::c2p_gpu::GpuSeed::fresh().unwrap_or_else(|e| panic!("CE seed: {e:?}"))
        });
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        let mut ce_run = None;
        // Private profile: oracle 6 is committed now, after the forward and before BR14 (O-D1).
        #[cfg(feature = "skel")]
        if crate::skel::v4::end::boundary_pending() {
            let extra = if zkml_reduction::skel::private_v4() {
                // 11.4 (c2): the row scales, the logit row and their multiplicities as oracle-6 slots.
                use crate::skel::v4::c2;
                use zkml_reduction::committed_logit_row as clr;
                let lay = crate::skel::v4::end::layout().expect("version 4: the proof-end layout after begin");
                let rs_msg = rowscale_st
                    .as_ref()
                    .and_then(|x| x.5.as_ref())
                    .unwrap_or_else(|| panic!("REFUSED: private weights at statement version 4 need the committed row-scale arm"));
                let mut extra = c2::rowscale_slots(&lay, rs_msg, ns).unwrap_or_else(|e| panic!("{e}"));
                let rm = c2::mult_slot(&lay, "rowscale_mult", c2::rowscale_range_vals(rs_msg)).unwrap_or_else(|e| panic!("{e}"));
                crate::v4_route::stage_mult("rowscale_mult", rm.1.clone());
                extra.push(rm);
                let f = crate::resident::head::sound::logit_frac(x_final_frac, w_unemb_frac)
                    .expect("the logits frac fits the mantissa budget");
                // Training no-argmax omits oracle-6 logit-row and limb-mult staging.
                if !no_argmax {
                    let r = out_claim.len();
                    let rf_out = zkml_reduction::wipe::SecretVec::new((0..r).map(|i| final_rf[out_claim.pos(i)]).collect::<Vec<B>>());
                    let rows = zkml_reduction::wipe::SecretVec::new(
                        (0..r)
                            .flat_map(|i| logits[out_claim.pos(i) * vocab..(out_claim.pos(i) + 1) * vocab].iter().copied())
                            .collect::<Vec<B>>(),
                    );
                    let d = clr::LogitRowDims::new(dims.n_vocab_vars, r, pcs.queries, w_unemb.c.hide);
                    let (lr_msg, lr_max) = crate::profile::timed("logit_msg.build", || clr::concat_message(&rows, &rf_out, f, &out_claim.response, d))
                        .expect("every claimed logits row decodes at x_final_frac + leaf_frac(W_unemb)");
                    extra.extend(c2::logit_slots(&lay, &lr_msg, d.n_vocab_vars, d.n_r_vars).unwrap_or_else(|e| panic!("{e}")));
                    let n = d.slot_len();
                    let limbs = lr_msg[4 * n..8 * n].iter().map(|x| zkml_reduction::fasr_next::field::canon(*x));
                    let lm = c2::mult_slot(&lay, "logit_limb_mult", limbs).unwrap_or_else(|e| panic!("{e}"));
                    crate::v4_route::stage_mult("logit_limb_mult", lm.1.clone());
                    extra.push(lm);
                    // The head takes the message, maxima and multiplicities (built once) and scrubs them.
                    crate::resident::head::sound::stage_logit(lr_msg, lr_max, d);
                }
                // M1 step (D25): the backward witness and its gradient slots join oracle 6.
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                if zkml_reduction::skel::stages().bwd {
                    use crate::tv::bwd_engine as be;
                    let mut fw: Vec<LayerFieldWeights> = weights.iter().map(layer_field_weights).collect();
                    let forged = be::forged_normed(&mut p, &normed);
                    let fv = be::FwdView { caps: &caps, x_final: &x_final, normed: forged.as_ref().unwrap_or(&normed), ids, dims };
                    let rs_final_rf = if lay.is_chain() { &rs_msg[..1 << ns] } else { final_rf };
                    let final_rf_frac = rowscale_st
                        .as_ref()
                        .map(|(_, _, _, fracs, _, _)| fracs[zkml_reduction::committed_rowscale::SLOT_FINAL])
                        .unwrap_or(0);
                    let hi = be::HeadIn {
                        logits: &logits,
                        w_unemb: &w_unemb.dev,
                        final_rf: rs_final_rf,
                        final_rf_frac,
                        attn_r,
                        mlp_rf,
                        logit_frac: f,
                        x_final_frac,
                    };
                    if let Some(seed) = ce_seed.as_ref() {
                        let tokens: Vec<u32> = ids.iter().map(|&id| u32::try_from(id).expect("CE token fits u32")).collect();
                        let logit_grid = f.checked_add(final_rf_frac).expect("CE logit fraction");
                        let normed_grid = x_final_frac.checked_add(final_rf_frac).expect("CE normalization fraction");
                        ce_run = Some(crate::tv::head_bwd_gpu::ce::CeRun::commit(
                            seed, &logits, logit_grid, normed_grid, &tokens,
                        ).unwrap_or_else(|e| panic!("REFUSED: {e}")));
                    }
                    let bw = crate::profile::timed("bwd.witness", || be::witness(&mut p, &lay, &fv, &hi, &fw));
                    be::scrub_field_weights(&mut fw);
                    extra.extend(bw.unwrap_or_else(|e| panic!("REFUSED: {e}")));
                }
                extra
            } else {
                Vec::new()
            };
            #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
            crate::tv::bwd_engine::commit_nano_boundary(extra, ce_run.as_ref()).unwrap_or_else(|e| panic!("{e}"));
            #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
            crate::skel::v4::end::commit_boundary(extra).unwrap_or_else(|e| panic!("{e}"));
        }
        #[cfg(feature = "skel")]
        crate::skel::v4::end::absorb_br14(&mut t);
        // E-14: RS14 right after BR14 (open profile): the row scales are bound before any challenge,
        // and every row-scale reduce takes its operand from this copy.
        #[cfg(feature = "skel")]
        let rs14 = crate::skel::v4::end::absorb_rs14(&mut t, final_rf, attn_r, mlp_rf).unwrap_or_else(|e| panic!("{e}"));
        #[cfg(feature = "skel")]
        let (final_rf, attn_r, mlp_rf): (&[B], &[Vec<B>], &[Vec<B>]) = match &rs14 {
            Some(c) => (&c.final_rf, &c.attn_r, &c.mlp_rf),
            None => (final_rf, attn_r, mlp_rf),
        };
        #[cfg(feature = "skel")]
        if zkml_reduction::skel::stages().full {
            let nl = dims.n_layers;
            crate::skel::full::mem_mark(0, "forward done");
            #[cfg(feature = "cuda_kernels")]
            crate::gpu1to1::portdev::begin();
            crate::skel::full::p_begin(nl);
            #[cfg(feature = "cuda_kernels")]
            let _p2_tab_cache = crate::gpu1to1::wit_dev::TabCacheGuard::new();
            #[cfg(feature = "cuda_kernels")]
            p.begin_mask_scope();
            for l in 0..nl {
                crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P2 start");
                let mut one = crate::resident::model::faithful_inference::ScrubCaps::default();
                if ckpt && nl == 1 && !full_redo.is_empty() {
                    one = std::mem::take(&mut full_redo);
                } else if ckpt {
                    let (x_l, f_l) = &ckpts[l];
                    let site_base = p.set_weight_site_layer(p.weight_site_layer() + l);
                    #[cfg(feature = "cuda_kernels")]
                    if layer_w_match[l] {
                        let ws_layer = p.weight_site_layer();
                        committed[l].seed_pipeline_weights(&mut p, ws_layer, weights[l].scales, layer_w_leaves[l]);
                    }
                    let _lean = crate::gpu1to1::flags::LeanPhase::on(crate::gpu1to1::flags::Phase::F1);
                    crate::resident::model::faithful_inference::run_forward_layers(
                        &mut p, x_l, *f_l, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                        Some(&mut one.0), None, None,
                    );
                    p.set_weight_site_layer(site_base);
                }
                let ac = if ckpt { &one[0].attn_cap } else { &caps[l].attn_cap };
                let layer = u16::try_from(l).expect("skel full: layer index fits u16");
                crate::skel::full::mem_mark(layer, "P2 recomputed");
                let mw = if ckpt { &one[0].mlp } else { &caps[l].mlp };
                let mut fi = crate::skel::full::full_in(ac, layer, adims.n_s_vars, adims.n_model_vars, adims.n_dim_vars);
                if zkml_reduction::skel::option_c_on() {
                    // This layer's own leaf fracs (rule L6'), never layer 0's.
                    fi.mlph = Some(crate::skel::full::mlph_in(&mut p, mw));
                }
                let lc = if ckpt { &one[0] } else { &caps[l] };
                let tail = crate::skel::full::MlpTail {
                    out_c_q: &lc.out_c_q,
                    out_c_q_dev: lc.out_c_q_dev.as_ref(),
                    out_frac: lc.out_frac,
                    x3_wide: &lc.x3_wide,
                    x3_q: &lc.x3_q,
                    x3_q_dev: lc.x3_q_dev.as_ref(),
                    x3_frac: lc.x3_frac,
                };
                if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
                    fi.mlp_half = crate::skel::full::mlp_half_in(ac, mw, &tail, dims.n_ff_vars);
                }
                let pb = crate::skel::full::p_build(&mut p, pcs, ac, mw, Some(&tail), fi);
                if nl > 1 {
                    // Device room for the C2' main commit: the capture and the
                    // weight cache leave (the reverse chain recomputes both).
                    drop(one);
                    p.invalidate_weights();
                } else if ckpt {
                    full_redo = one;
                }
                // O6: the port units exist before the first main commit (P-CLAIM-227).
                #[cfg(feature = "cuda_kernels")]
                if crate::resident::reduce::part_f_now() {
                    let d = crate::skel::msc_route::LayerDims {
                        ns: adims.n_s_vars,
                        nm: adims.n_model_vars,
                        nd: adims.n_dim_vars,
                        nf: dims.n_ff_vars,
                    };
                    crate::skel::msc_route::register_layer_schedule(l as u32, d).unwrap_or_else(|e| panic!("skel full: {e}"));
                }
                crate::skel::full::p_commit(pb, &mut t);
            }
            #[cfg(feature = "cuda_kernels")]
            {
                p.end_mask_scope();
                drop(_p2_tab_cache);
            }
        }
        // M1 step (D25): the backward section after the last P2, before the head.
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        if zkml_reduction::skel::stages().bwd {
            let _rg = crate::profile::region("prv.bwd");
            let forged = crate::tv::bwd_engine::forged_normed(&mut p, &normed);
            let fv = crate::tv::bwd_engine::FwdView { caps: &caps, x_final: &x_final, normed: forged.as_ref().unwrap_or(&normed), ids, dims };
            if crate::skel::v4::end::layout().is_some_and(|l| l.is_chain()) {
                let mut fw: Vec<LayerFieldWeights> = weights.iter().map(layer_field_weights).collect();
                let res = crate::tv::bwd_engine::prove_chain_section(&mut p, &mut t, &fv, &w_unemb.dev, &fw, ce_run.as_ref());
                crate::tv::bwd_engine::scrub_field_weights(&mut fw);
                res.unwrap_or_else(|e| panic!("REFUSED: {e}"));
            } else {
                crate::tv::bwd_engine::prove_section(&mut p, &mut t, &fv).unwrap_or_else(|e| panic!("REFUSED: {e}"));
            }
        }
        #[cfg(all(feature = "skel", not(all(feature = "cuda_kernels", feature = "field_k3"))))]
        if zkml_reduction::skel::stages().bwd {
            panic!("REFUSED: an M1 step (design bwd) needs a cuda_kernels and field_k3 build");
        }
        #[cfg(feature = "skel")]
        crate::skel::full::mem_mark(0, "P2 loop done");
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        if let Some(ce) = ce_run.as_ref() {
            zkml_reduction::tv::b3_ce_numerators::scope::absorb_scope_roots(&mut t, &ce.roots());
        }
        let head = {
            let _rg = crate::profile::region("prv.head");
            prove_resident_head_sound(
            &mut p, pcs, &x_final, &normed, final_rf, &w_unemb.dev, &w_unemb.prover, &w_unemb.c,
                hdims, if crate::v4_route::on() { &[][..] } else { &roots[..] },
                rowscale, x_final_frac, w_unemb_frac, head_ids, &out_claim, &logits, &mut t,
            )
        };
        #[cfg(all(feature = "skel", feature = "cuda_kernels", feature = "field_k3"))]
        if let Some(ce) = ce_run.take() {
            use zkml_reduction::tv::b3_ce_numerators::scope::SOURCE_HOMES;
            let (context, joins) = crate::tv::bwd_engine::take_pending_ce().expect("CE consumer claims before the authenticated head");
            let wire = ce.prove(&t, &context, joins, SOURCE_HOMES, &head.logits_point, head.logits_value)
                .and_then(|proof| proof.encode()).unwrap_or_else(|e| panic!("REFUSED: {e}"));
            crate::tv::bwd_engine::finish_loss_numerators(wire).unwrap_or_else(|e| panic!("REFUSED: {e}"));
        }
        let mut claim = head.x_final_claim.clone();
        // **THE ACCUMULATION, OPTIONALLY WRITTEN OUT** — issue #36. `ZKML_SPILL_LAYERS`
        // names a DIRECTORY; when it is set each `LayerProof` is encoded into a
        // spill file the moment `prove_layer_sound` returns and the struct is
        // dropped, so the reverse chain's `O(L)` proof population becomes `O(1)`.
        // Unset (the default) is `layer_proofs.push(lp)`, byte for byte the run
        // that was there before.
        //
        // NOTHING READS A LAYER BACK inside the chain — it carries only `claim`
        // and the transcript from one iteration to the next — so the only later
        // consumers are the verify at the bottom of this function and the `.zkp`,
        // and both take a `LayerSource`.
        //
        // NOT `cap_views`. Those are the part the VERIFIER genuinely reads —
        // `verify_model_sound_capview` zips them against `committed` to build its
        // `LayerVerifyView`s — and they are the smaller population by a factor of
        // six at L=3 seq 512 (`logs/issue29/L3S512_A_reveal.log:143,147`:
        // `proof.wire` 0.308 GiB/layer against `capture.view` 0.051). They stay
        // resident on both arms: spilling them would be spilling the one part of
        // this loop's output that has a reader.
        let mut spill = spill_dir.map(|d| {
            crate::proof_wire::LayerSpill::create(d.join(format!("zkml-layers-{bi}.spill")))
                .expect("the spill directory must exist and be writable")
        });
        let mut layer_proofs =
            Vec::with_capacity(if spill.is_some() { 0 } else { dims.n_layers });
        // THE OWNED LIFT, filled in LAYER order from a loop that runs in reverse.
        // Under `ckpt` this is the only thing that survives the reverse chain, and
        // it is what the verify below runs on — see [`LayerCaptureView`]. Built on
        // BOTH arms, from the same `cap`, so the two paths cannot diverge in what
        // the verifier is shown.
        let mut cap_views: Vec<Option<LayerCaptureView>> =
            (0..dims.n_layers).map(|_| None).collect();
        // The reverse chain holds 1 layer's device weights at a time.
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        let one_dev = zkml_reduction::skel::stages().full && dims.n_layers > 1;
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        if one_dev {
            p.invalidate_weights();
            committed.iter_mut().for_each(|c| c.release_device());
            crate::skel::full::mem_mark(0, "P4 weights released");
        }
        for l in (0..dims.n_layers).rev() {
            let _nv_layer = crate::nvtx::range_with(|| format!("layer {l}"));
            #[cfg(feature = "skel")]
            crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P4 start");
            // Restore layer `l`'s committed weights once BEFORE recompute so both
            // `run_forward_layers` and `prove_layer_sound` share the same device copy
            // (eliminates duplicate H2D + `scaled_weight_field` and saves 464 MiB VRAM).
            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                committed[l].restore_device(&mut p);
            }
            // THE RECOMPUTE. Under `ckpt` the capture was dropped in the forward;
            // rebuild it from the checkpointed layer input. Same function, same
            // weights, same public tables, so the values — and therefore every
            // absorb below — are identical. The gate is `ckpt_is_fs_neutral`.
            let mut redo = crate::resident::model::faithful_inference::ScrubCaps::default();
            if ckpt && !full_redo.is_empty() {
                redo = std::mem::take(&mut full_redo);
            } else if ckpt {
                // NOTE FOR A READER OF `region_report`: the recompute's own
                // residue lands in the FORWARD's `fwd.*` regions, not here —
                // innermost wins, and `run_forward_layers` pushes its own. This
                // region therefore accrues only the slice around them.
                let _rg = crate::profile::region("prv.layer.recompute");
                let (x_l, f_l) = &ckpts[l];
                let site_base = p.set_weight_site_layer(p.weight_site_layer() + l);
                #[cfg(feature = "cuda_kernels")]
                if layer_w_match[l] {
                    let ws_layer = p.weight_site_layer();
                    committed[l].seed_pipeline_weights(&mut p, ws_layer, weights[l].scales, layer_w_leaves[l]);
                }
                let _lean = crate::gpu1to1::flags::LeanPhase::on(crate::gpu1to1::flags::Phase::F2);
                crate::resident::model::faithful_inference::run_forward_layers(
                    &mut p, x_l, *f_l, &weights[l..=l], rope_cfg, dims, &mut reveal_d2h, true,
                    Some(&mut redo.0),
                    // DERIVE ONCE, REUSE. `weights` already carries the derived
                    // scales (see the rebind after the forward), so the recompute
                    // takes the SUPPLY path and reproduces the first pass exactly.
                    None,
                    None,
                );
                p.set_weight_site_layer(site_base);
            }
            // Drop recompute weight uploads before p_layer and c2p.open().
            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                p.invalidate_weights();
            }
            #[cfg(feature = "skel")]
            crate::skel::full::mem_mark(u16::try_from(l).unwrap_or(u16::MAX), "P4 recomputed");
            // The full-layer state of layer `l`: kept from P2, or rebuilt from `cap`.
            #[cfg(feature = "skel")]
            if zkml_reduction::skel::stages().full {
                let cap = if ckpt { &redo[0] } else { &caps[l] };
                let layer = u16::try_from(l).expect("skel full: layer index fits u16");
                let mut fi = crate::skel::full::full_in(
                    &cap.attn_cap, layer, adims.n_s_vars, adims.n_model_vars, adims.n_dim_vars,
                );
                if zkml_reduction::skel::option_c_on() {
                    fi.mlph = Some(crate::skel::full::mlph_in(&mut p, &cap.mlp));
                }
                let tail = crate::skel::full::MlpTail {
                    out_c_q: &cap.out_c_q,
                    out_c_q_dev: cap.out_c_q_dev.as_ref(),
                    out_frac: cap.out_frac,
                    x3_wide: &cap.x3_wide,
                    x3_q: &cap.x3_q,
                    x3_q_dev: cap.x3_q_dev.as_ref(),
                    x3_frac: cap.x3_frac,
                };
                if zkml_verifier::fasr_next::base_version(zkml_reduction::skel::stmt_version()) == zkml_verifier::fasr_next::STMT_V4 {
                    fi.mlp_half = crate::skel::full::mlp_half_in(
                        &cap.attn_cap, &cap.mlp, &tail, dims.n_ff_vars,
                    );
                }
                crate::skel::full::p_layer(&mut p, pcs, &cap.attn_cap, &cap.mlp, Some(&tail), fi);
            }
            // Free 48 MiB of device BF16 code handles once `p_layer` finishes (0 live at P4 pre-open, G-12).
            if ckpt {
                redo[0].drop_bf16_dev_codes();
            } else {
                caps[l].drop_bf16_dev_codes();
            }
            let cap = if ckpt { &redo[0] } else { &caps[l] };
            cap_views[l] = Some(LayerCaptureView::of_capture(cap));
            let lc = &committed[l];
            let mlp_w = MlpHalfWeights { gate: &lc.gate, up: &lc.up, down: &lc.down };
            let attn_w = AttnWeights { wq: &lc.wq, wo: &lc.wo, wk: &lc.wk, wv: &lc.wv };
            let num_fracs: Vec<u32> = cap.attn_cap.heads.iter().map(|h| h.num_frac).collect();
            let pubp = crate::resident::attn::sound::public_params(
                &cap.attn_cap, adims, &attn_r[l], cap.x_frac, &num_fracs,
            )
            .with_rowscale(
                rowscale.map(|rs| rs.at(zkml_reduction::committed_rowscale::slot_attn(l))),
            )
            // THE POLICY HALF OF THE MULTIPLICITY BIT. The attention half's two
            // committed families discharge their lookups with a fraction tree
            // whose multiplicity column IS the eliminated reveal as a multiset
            // (`docs/findings/exp-histogram-channel.md` §1). It is a function of
            // `Q·Kᵀ` — of the weights AND of the prompt — so either bit makes it
            // private. The auditor derives the same disjunction from
            // `stmt.hiding`; see `logup_ftree_verify::multiplicity_hides`.
            .with_private_run(hiding.weights() || hiding.x0())
            .with_hide_activations(hiding.activations());
            crate::v4_route::set_layer(l as u32);
            #[cfg(feature = "skel")]
            crate::skel::msc_route::set_cur_layer(Some(l as u32));
            let (next, lp) = {
                let _rg = crate::profile::region("prv.layer");
                layer::prove_layer_sound(
                    &mut p, pcs, cap, &mlp_w, &attn_w, &pubp, &mlp_rf[l], ldims, &claim, &mut t,
                )
            };
            claim = next;
            match &mut spill {
                Some(s) => crate::profile::timed("prove.layer_spill", || {
                    s.push(&lp).expect("the layer spill must be writable")
                }),
                None => layer_proofs.push(lp),
            }
            #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
            if one_dev {
                committed[l].release_device();
                // ZKML-DISPATCH-UNREGISTERED: host cache bookkeeping, no launch.
                crate::gpu_ntt::clear_resident_caches();
            }
        }
        let cap_views: Vec<LayerCaptureView> = cap_views
            .into_iter()
            .map(|v| v.expect("the reverse chain visits every layer exactly once"))
            .collect();

        // ---- THE ROW-SCALE COMMITMENT, DISCHARGED ONCE ----
        // `2L+2` claims, one batch, ONE opening — at the same point in the
        // stream the verifier runs it (after the last layer, before the `x0`
        // opening). See `verify_model_sound_views`' twin block.
        let (rowscale_range, rowscale_batch, rowscale_open) = match &rowscale_st {
            None => (None, None, None),
            Some((st, _, dev, _, range_w, _)) => {
                // ---- THE RANGE ARGUMENT, at the verifier's position ---------
                //
                // Every committed mantissa is an ODD integer in
                // `[1, 2^ROW_SCALE_MAG_BITS)`, looked up as `(u−1)/2` in the
                // public range table. Its witness-side tie is ONE more claim on
                // this same commitment, pushed into the sink the batch below is
                // about to read — so the arm still costs ONE opening.
                let table = zkml_reduction::committed_rowscale::range_table();
                let (ftree, zeta, ()) = crate::profile::timed("prove.rowscale_range", || {
                    crate::logup_ftree::prove_ftree_virtual_at(
                        range_w,
                        &table,
                        pcs,
                        &mut t,
                        crate::logup_ftree::FTreeGpu::from_env(),
                        // THE RANGE TREE'S MULTIPLICITY COLUMN HIDES IFF THE
                        // COLUMN IT RANGES OVER DOES. It counts how often each
                        // odd mantissa of `1/sqrt(mean x²)` occurs across the
                        // `2L+1` slots — a coarser function of the same PROMPT
                        // the commitment above hides, so the same class
                        // (`HidingPolicy::X0`) and the same read, four hundred
                        // lines apart. The auditor passes `rs.c.hide`, which IS
                        // this bit, so the two cannot drift.
                        zkml_reduction::logup_ftree_verify::multiplicity_hides(
                            zkml_reduction::committed_rowscale::range_table_vars(),
                            pcs.queries,
                            hiding.x0(),
                        ),
                        crate::v4_route::c2_on().then_some("rowscale_mult"),
                        |t, _| {
                            t.absorb_bytes(
                                zkml_reduction::committed_rowscale::ROWSCALE_RANGE_TAG,
                            );
                            t.absorb_u64s(&[
                                zkml_reduction::committed_rowscale::ROW_SCALE_MAG_BITS as u64,
                            ]);
                        },
                        |_zeta_t, _t| (),
                    )
                })
                .expect("the honest row-scale column is in range — `range_witness` screened it");
                let w_at = zkml_reduction::sumcheck_ext::eval_ext_mle(range_w, &zeta);
                rowscale_sink
                    .borrow_mut()
                    .push(crate::matmul::EvalClaim { point: zeta, value: w_at + w_at + <E as ark_ff::One>::one() });
                let claims = rowscale_sink.borrow().clone();
                // The verifier's arity screen, stated here too so a site that stops
                // raising its claim (or a head that raises fewer than R) is caught
                // at build time rather than as a bare REFUSED downstream.
                debug_assert_eq!(
                    claims.len(),
                    zkml_reduction::committed_rowscale::n_slots(dims.n_layers) + out_claim.len() + 1,
                    "one row-scale claim per site, one per claimed position, one witness tie"
                );
                let (joined, bc) = crate::profile::timed("prove.rowscale", || {
                    // the layer loop is over: no layer is current for the clear batch
                    #[cfg(feature = "skel")]
                    let saved = crate::skel::msc_route::take_cur_layer();
                    let r = crate::resident::reduce::batch_claims_at(&mut p, dev, rowscale_nv, &claims, &mut t, "rowscale_batch");
                    #[cfg(feature = "skel")]
                    crate::skel::msc_route::set_cur_layer(saved);
                    r
                });
                let open = match st {
                    Some(st) => {
                        let (v, open) = crate::profile::timed("prove.rowscale", || pcs.open_ext(st, &joined.point, &mut t));
                        debug_assert_eq!(v, joined.value, "the row-scale opening must equal its batch");
                        open
                    }
                    None => {
                        // E-18 (3): the joined opening is the (c2) linear claim; no event on `t`.
                        crate::v4_route::c2_joined("rowscale", &joined.point, joined.value);
                        crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
                    }
                };
                (Some(ftree), Some(bc), Some(open))
            }
        };
        // ---- the chain has landed on x0: open it ----
        let x0_open = if crate::v4_route::on() {
            crate::v4_route::claim("x0", &claim.point, claim.value);
            crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
        } else {
            let (x0_val, x0_open) =
                crate::profile::timed("prove.x0_open", || pcs.open_ext(&x0_prover, &claim.point, &mut t));
            debug_assert_eq!(x0_val, claim.value, "x0 opening must equal the chained claim");
            x0_open
        };
        // …AND THE CHAIN'S LANDING POINT IS THE EMBEDDING OF THE DECLARED PROMPT.
        //
        // PER SEQUENCE, though the table it opens is SHARED. `E` is committed above
        // the loop; what is proved here is that THESE ids gather to THIS chain's `x0`
        // claim, and that statement — and the opening of `E` it drives — belongs to
        // this sequence's transcript.
        //
        // …OR, under `ZKML_PRIVATE_PROMPT=1`, only that `x0`'s rows are ROWS OF
        // THE TABLE. There is no prompt in the statement to gather from, so the
        // argument becomes the existential — and `x0_open` above stops being the
        // redundant opening its own comment calls it and becomes the only thing
        // tying the chain's landing point to `x0_root`.
        let embed_gather = crate::profile::timed("prove.embed_gather", || {
            if private {
                let membership = crate::resident::embed_scatter_sound::prove_embed_membership(
                    &mut p, pcs, x0, &x0_prover, &w_embed.dev, &w_embed.prover, ns, nm,
                    dims.n_vocab_vars, hiding.x0(), &mut t,
                );
                // …AND, WITH A PUBLIC RUN IN THE WINDOW, THE SUFFIX TIE (wire
                // v30): the fed response and the pad tail, row by row, against
                // the table rows their public ids name. After the membership
                // instances, as the verifier runs it; present EXACTLY when
                // `prompt_len < S`, which is the verifier's arm screen.
                let suffix = (head.out.prompt_len < s).then(|| {
                    crate::resident::embed_scatter_sound::prove_embed_suffix(
                        &mut p, pcs, x0, &x0_prover, &w_embed.dev, &w_embed.prover, ns, nm,
                        dims.n_vocab_vars, head.out.prompt_len, &head.out.response, &mut t,
                    )
                });
                zkml_reduction::embed_scatter::EmbedGatherProof::Private(membership, suffix)
            } else {
                crate::resident::embed_scatter_sound::prove_embed_gather(
                    &mut p, pcs, &w_embed.dev, &w_embed.prover, ids, ns, nm, dims.n_vocab_vars,
                    &claim, &mut t,
                )
            }
        });
        #[cfg(feature = "skel")]
        crate::skel::v4::end::o_end(&mut t);
        crate::gpu1to1::trace::mark("prv.end", &t);
        drop(_prove_guard);
        timings.prove = t_prove.elapsed().as_secs_f64();
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::portdev::end();
        zkml_reduction::wipe::drain();
        drop(nv_prove);
        // R-12 (b0): the store pool gives its idle chunks back before verify.
        #[cfg(feature = "cuda_kernels")]
        crate::gpu1to1::k2::host_store::trim();
        ledger_mark(&p, "PROVE");
        crate::profile::phase_mark("PROVE");
        crate::profile::mem_mark("PROVE");
        // The three commitments no caller can reach. They are the census's whole
        // seq- and depth-INDEPENDENT intercept at real vocab: `x0` is `s·d_model`
        // but `w_embed` / `w_unemb` are `d_model·V` apiece, held four times over
        // (device mirror + message + rate-expanded codeword + Merkle levels)
        // exactly like a layer projection. Nothing counted them.
        let census = {
            let mut a = MemAcc::default();
            for (k, st) in [("setup.x0", &x0_prover), ("setup.w_embed", &w_embed.prover),
                            ("setup.w_unemb", &w_unemb.prover)] {
                let (mk, code, msg) = st.host_bytes();
                a.add(k, mk + code + msg, mk + code + msg);
            }
            a.dr("setup.dev", &w_embed.dev);
            a.dr("setup.dev", &w_unemb.dev);
            // THE ACTIVATION CHECKPOINTS THEMSELVES — one host `x_l` (`s x d_model`)
            // per layer, alive from the forward until the reverse chain has consumed
            // the last of them, i.e. across the whole of PROVE. It is O(L) and it was
            // in nobody's census: `capture_bytes` walks captures (there are none under
            // `ckpt`) and `committed_bytes` walks weights. 0.0625 GiB/layer at seq
            // 4096 — small next to the proof, but it is SLOPE, and the un-censused
            // slope is the term that decides whether depth scales.
            for (x, _) in &ckpts {
                a.v("ckpt.x", x);
            }
            a.0
        };

        // §2.7: the three row-scale vectors are PROOF payload now, not statement
        // fields. `attn_r` / `mlp_rf` go in LAYER order — `layer_proofs` is in
        // reduction order and these are not, deliberately: they mirror the statement
        // fields they replace and `validate_exponents_declared`'s `RowScales`.
        // C1a (M-X81 a, CC-47): at 0xF4 the layer scales ride in clear and each site
        // claim is derived from them; final_rf stays committed (head site is linked).
        #[cfg(all(feature = "skel", feature = "cuda_kernels"))]
        let rs_clear = rowscale_on && crate::resident::reduce::part_f_now();
        #[cfg(not(all(feature = "skel", feature = "cuda_kernels")))]
        let rs_clear = false;
        let proof = ModelSoundProof {
            head: head.proof,
            layers: layer_proofs,
            // EMPTY on the committed arm — the whole point of it. The outer
            // arity of `attn_r` / `mlp_rf` is kept so every shape check the
            // verifier already runs is unchanged.
            final_rf: if rowscale_on { Vec::new() } else { final_rf.to_vec() },
            attn_r: if rowscale_on && !rs_clear {
                vec![Vec::new(); attn_r.len()]
            } else {
                attn_r.to_vec()
            },
            mlp_rf: if rowscale_on && !rs_clear { vec![Vec::new(); mlp_rf.len()] } else { mlp_rf.to_vec() },
            rowscale_root: rowscale_st.as_ref().map(|(_, c, _, _, _, _)| c.root),
            // `leaf_frac` per slot — the one value the arm must DECLARE, since
            // it is an O(2ⁿ) read of a vector the verifier no longer holds. It
            // comes from `concat_message`, which needed the same walk to build
            // the mantissa column, so the declaration and the column cannot drift.
            rowscale_fracs: rowscale_st
                .as_ref()
                .map_or_else(Vec::new, |(_, _, _, f, _, _)| f.clone()),
            rowscale_range,
            rowscale_batch,
            rowscale_open,
            x0_open,
            x0_claim: claim,
            embed_gather,
        };

        // ---- verify, independently ----
        // The SiLU specs come from the PUBLIC tables THIS CALLER gave the forward
        // (`weights[l].silu_table`), never from the captures the prover produced —
        // see `verify_model_sound`.
        // …and, since wall #5b, the `gate_shift` each spec descales by: the INPUT
        // operand edge's `σ`. It comes off the capture because that is where the
        // forward's cast recorded it — and it is not trusted from there: it is
        // `mlp.normed − mlp.normed_op`, both recomputed by EQUALITY in
        // `validate_exponents`, which runs BEFORE the specs are consulted. A prover
        // who moves `σ` is refused by that row.
        let silu_owned: Vec<_> = weights
            .iter()
            .zip(&cap_views)
            .map(|(lw, cap)| {
                crate::resident::mlp::sound::silu_spec_of(lw.silu_table, cap.silu_index)
            })
            .collect();
        let silu_specs: Vec<&dyn Fn(B) -> B> =
            silu_owned.iter().map(|f| f as &dyn Fn(B) -> B).collect();
        // NET (2): the same treatment for the exponents. The leaf fracs come from the
        // PUBLIC weights this caller gave the forward, never from the captures.
        let leaves: Vec<LayerLeafFracs> =
            weights.iter().map(|lw| layer_leaf_fracs_with(lw, wf_policy)).collect();
        let self_check_skipped = selfcheck == crate::resident::model::selfcheck::SelfCheckMode::SkippedOop;
        #[cfg(feature = "skel")]
        if !self_check_skipped && zkml_reduction::skel::any_on() {
            crate::skel::install_for_self_check(adims.n_s_vars, private);
            if zkml_reduction::skel::v4drv::installed() {
                zkml_reduction::skel::v4drv::set_no_argmax(no_argmax);
            }
        }
        let mut vt = Transcript::new(label);
        // Version 4: SB14 and MR14 come from the installed version-4 verifier
        // (`verify_model_sound_views` absorbs MR14 itself).
        if !self_check_skipped {
            if zkml_reduction::skel::v4port::active() && zkml_reduction::skel::v4drv::installed() {
                assert!(zkml_reduction::skel::v4drv::absorb_sb14(&mut vt).is_some(), "[V4] in-process SB14");
            } else {
                zkml_reduction::stmt_v13::absorb_first(&mut vt, sb13);
                zkml_reduction::skel::v4port::absorb_mr14(&mut vt);
            }
        }
        let t_verify = std::time::Instant::now();
        let nv_verify = crate::nvtx::range("verify");
        let verified = if self_check_skipped {
            eprintln!(
                "[SELFCHECK] SKIPPED (ZKML_SELFCHECK=oop): the proof was NOT checked in process; \
                 only the out-of-process verify of this tree counts"
            );
            false
        } else {
            // RUNS ON BOTH ARMS. It used to be `!ckpt && …` — a checkpointed run had
            // no captures, so it could not verify and returned `false`. It now runs
            // over `cap_views`, the owned lift the reverse chain retained, which is
            // the SAME content `verify_model_sound` would have derived from the
            // captures (that entry point is `of_capture` + this body). `verified` therefore
            // means exactly what it means on the non-checkpointed path — and the gate
            // that says so is `ckpt_verifies_and_retains_only_views`, which requires the
            // two arms' verdicts to agree and a tampered proof to be refused on both.
            // …and, since #36, over whichever LAYER SOURCE this run produced. The
            // spilled arm reads one layer at a time off the file the chain wrote; the
            // resident arm reads `proof.layers`. Same body, same order, same checks —
            // `verify_model_sound_capview_src` is the one entry point.
            // KEYED, because it was 77 % of the verify bucket and nothing could see
            // it. `docs/analysis/l16-profile.md` §10 has this as its second loose
            // end: at L=16 seq 4096 verify is 867.08 s, the second largest bucket in
            // the run, and ~535 s of it is this read-and-decode — a figure derived
            // by subtraction, because no leaf covered it. `vfy.` is a leaf prefix,
            // so the apportionment charges it directly now.
            let fetch = |i: usize| {
                crate::profile::timed("vfy.spill_decode", || spill.as_ref().and_then(|s| s.layer(i)))
            };
            // …and the 77 % was measured with `probes: &[]`, which made HALF of it
            // avoidable. `LayerSource::probe` re-fetches when it has no probe slice,
            // so the exponent validator's reverse walk decoded all 16 layers a second
            // time for a hundred bytes each — `vfy.spill_decode` at 32 calls for 16
            // layers in `logs/gpu0904`, exactly `2·L`. `LayerSpill::push` already had
            // the finished layer in hand and now takes the probe there, the way the
            // READ side has done since the streamed auditor landed
            // (`zkml_verify_file.rs` passes `streamed.probes()`), which is why this
            // never showed up out of process. Same verdict either way — the two arms
            // of `probe` both call `layer_exp_probe`, and the streamed-verify test in
            // `src/proof_wire.rs` asserts supplied and withheld agree.
            let layer_src = match &spill {
                Some(s) => LayerSource::Streamed { n: s.len(), fetch: &fetch, probes: s.probes() },
                None => LayerSource::Resident(&proof.layers),
            };
            let ok = crate::profile::timed("verify.total", || {
                verify_model_sound_capview_src(
                    pcs, &x0_c, x0_frac, &w_unemb.c,
                    TokenBinding {
                        w_embed_c: &w_embed.c,
                        w_unemb_frac,
                        ids: (!private).then_some(ids),
                        out: &head.out,
                    },
                    &committed, &cap_views, adims, ldims, hdims,
                    head.logits_value, &mut vt, &proof, &layer_src, &silu_specs, &leaves, rope_cfg,
                    hiding.activations(),
                )
            });
            drop(layer_src);
            ok
        };
        timings.verify = t_verify.elapsed().as_secs_f64();
        if !self_check_skipped {
            eprintln!("[SELFCHECK] ON verified={verified} in {:.3} s", timings.verify);
        }
        drop(nv_verify);
        ledger_mark(&p, "verify");
        crate::profile::phase_mark("verify");
        crate::profile::mem_mark("verify");
        let w_unemb_c_out = w_unemb.c.clone();
        let w_embed_c_out = w_embed.c.clone();

        outcomes.push(ModelSoundOutcome {
            logits,
            logits_point: head.logits_point,
            logits_value: head.logits_value,
            w_embed_c: w_embed_c_out,
            w_unemb_frac,
            token_ids: ids.to_vec(),
            private_prompt: private,
            hide_activations: hiding.activations(),
            out: head.out,
            proof,
            layer_spill: spill,
            verified,
            self_check_skipped,
            timings,
            x0_c,
            w_unemb_c: w_unemb_c_out,
            // EMPTY from the batch entry point — the commitments are SHARED, so they
            // are returned once, beside the outcomes, rather than cloned `B` times
            // (a `LigeroProverState` clone is the whole encoded codeword). The
            // single-sequence wrapper reattaches them.
            committed: Vec::new(),
            caps,
            views: cap_views,
            adims,
            ldims,
            hdims,
            // Read AFTER both sides are finished, and read-only (`digest` clones the
            // state), so this cannot move a single challenge. See the golden gate
            // `tests::fs_transcript_fingerprint_golden`.
            fs_prover: t.digest(),
            fs_verifier: vt.digest(),
            census,
        });
    }
    (outcomes, committed)
}

/// Verify a whole-model resident inference proof: mirror the chain and check the
/// embedding opening. Public per-layer parameters are read from the captured
/// witness, exactly as `verify_faithful_model_ext` reads them from the stored
/// host witness (they are public proof parameters).
///
/// EXCEPT the SiLU spec. `silu_specs[l]` is the public pointwise map layer `l`'s
/// gather must realize — one per layer, in LAYER order (not the reduction's
/// reverse order) — and it is the one thing that may NOT come from the captures:
/// the capture's `mlp.table` is prover-supplied, and holding it to itself is
/// exactly the A5 forgery
/// (`resident::mlp::sound::tests::a5_forged_lookup_tables_reject`) in which a
/// constant-42 "SiLU" verified. Build them with
/// [`crate::resident::mlp::sound::silu_spec_of`] over the public tables the caller
/// handed the forward.
///
/// …and, since net (2), the EXPONENTS. `leaves[l]` is the same kind of object as
/// `silu_specs[l]` — public format metadata of the weights the caller handed the
/// forward ([`layer_leaf_fracs`]) — and `rope_cfg` is the public block constant
/// the RoPE tables must match. Together with the verifier's own `x0_frac` and
/// the row scales — which [`validate_exponents`] now reads off `proof` itself,
/// `BREAK3_RIDERS.md` §2.7 — they are everything it needs to RECOMPUTE every
/// declared exponent instead of accepting it. Before they existed, eight of the
/// ledger's nine entries were free prover parameters.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[crate::resident::model::faithful_inference::LayerCapture],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
) -> bool {
    if caps.len() != committed.len() {
        return false;
    }
    let caps: Vec<LayerCaptureView> = caps.iter().map(LayerCaptureView::of_capture).collect();
    verify_model_sound_capview(
        pcs, x0_c, x0_frac, w_unemb_c, tok, committed, &caps, adims, ldims, hdims, logits_value, t,
        proof, silu_specs, leaves, rope_cfg,
    )
}

/// [`verify_model_sound`] over the OWNED lift instead of the live captures —
/// see [`LayerCaptureView`].
///
/// This is the body; `verify_model_sound` is this with `of_capture` applied on
/// the way in. **One verifier per argument**: a checkpointed run has no captures
/// to lift, so it retains the views during the reverse chain and lands here, and
/// there is no second reduction for the two paths to drift apart in.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound_capview(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[LayerCaptureView],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
) -> bool {
    verify_model_sound_capview_src(
        pcs, x0_c, x0_frac, w_unemb_c, tok, committed, caps, adims, ldims, hdims, logits_value, t,
        proof, &crate::resident::model::sound::LayerSource::Resident(&proof.layers), silu_specs,
        leaves, rope_cfg, false,
    )
}

/// [`verify_model_sound_capview`] over an explicit [`LayerSource`] — the entry
/// point a prover that SPILLED its layers lands on.
///
/// `verify_model_sound_capview` is this with `LayerSource::Resident(&proof.layers)`,
/// which is the only difference between them: the spilled prover's `proof.layers`
/// is empty and its layers come off the spill file one at a time. One verifier
/// per argument — the two arms share this whole body, so a check added here runs
/// on both, and `spilling_is_fs_neutral` requires them to agree.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_sound_capview_src(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    x0_frac: u32,
    w_unemb_c: &LigeroCommitment,
    tok: TokenBinding<'_>,
    committed: &[LayerCommitted],
    caps: &[LayerCaptureView],
    adims: AttnHalfDims,
    ldims: LayerDims,
    hdims: HeadDims,
    logits_value: E,
    t: &mut Transcript,
    proof: &ModelSoundProof,
    layers: &LayerSource<'_>,
    silu_specs: &[&dyn Fn(B) -> B],
    leaves: &[LayerLeafFracs],
    rope_cfg: &RopeConfig,
    // `HidingPolicy::ACTIVATIONS` — see `verify_model_sound_views`.
    hide_acts: bool,
) -> bool {
    // ARITY FIRST, AND IT IS THE WHOLE FAILS-CLOSED STORY. An empty `caps`
    // against a non-empty `committed` is what a checkpointed run used to hand in;
    // a verifier that zipped them would have proven a ZERO-LAYER model and
    // returned `true`. Refuse instead.
    if silu_specs.len() != committed.len() || caps.len() != committed.len() {
        return false;
    }
    // Lift `committed` to its verifier-visible content — Merkle roots. (Its
    // `CommittedW` additionally owns a `LigeroProverState` — the encoded codeword
    // AND the message — plus a `DeviceResident` handle, none of which the
    // verifier reads.) See `crate::verifier_boundary` for the entry point that
    // starts from that content instead of arriving at it.
    let per_layer: Vec<(Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>, Vec<LigeroCommitment>)> =
        committed
            .iter()
            .map(|lc| {
                (
                    vec![lc.wq.c.clone()],
                    vec![lc.wo.c.clone()],
                    vec![lc.wk.c.clone()],
                    vec![lc.wv.c.clone()],
                )
            })
            .collect();
    let views: Vec<LayerVerifyView<'_>> = committed
        .iter()
        .zip(caps)
        .zip(&per_layer)
        .map(|((lc, cap), (wq, wo, wk, wv))| LayerVerifyView {
            wq,
            wo,
            wk,
            wv,
            gate: &lc.gate.c,
            up: &lc.up.c,
            down: &lc.down.c,
            declared: cap.declared.clone(),
            constants: cap.constants(),
            table: &cap.table,
        })
        .collect();
    verify_model_sound_views(
        pcs, x0_c, x0_frac, w_unemb_c, tok, &views, adims, ldims, hdims, logits_value, t, proof,
        layers, silu_specs, leaves, rope_cfg, hide_acts,
    )
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod declared_weight_fracs_prover_tests {
    use super::*;
    use crate::resident::attn::block::{HeadW, KvW};
    use crate::resident::model::faithful_inference::LayerWeights;
    use crate::scale::WeightScales;

    #[test]
    fn all_even_e4m3_codes_keep_declared_frac_9_plus_s_and_verifier_refuses_minus_one() {
        // Positive control: codes with tz > 0 so tightened frac < 9 + s.
        let even_codes = [
            Fp8 { sign: false, exp: 7, mantissa: 0 }, // 1.0 (tz = 9)
            Fp8 { sign: true, exp: 8, mantissa: 0 },  // -2.0 (tz = 10)
            Fp8 { sign: false, exp: 6, mantissa: 4 }, // 0.75 (tz = 7)
            Fp8 { sign: true, exp: 7, mantissa: 4 },  // -1.5 (tz = 8)
        ];
        let ws = WeightScales { wq: 7, wo: 8, wk: 9, wv: 10, gate: 6, up: 5, down: 4 };
        let s_unemb = 11;
        let silu = [B::from(0u64), B::from(1u64)];
        let ones = [B::from(1u64)];
        let lw = LayerWeights {
            heads: vec![
                HeadW { wq: &even_codes, wo: &even_codes },
                HeadW { wq: &even_codes, wo: &even_codes },
                HeadW { wq: &even_codes, wo: &even_codes },
                HeadW { wq: &even_codes, wo: &even_codes },
            ],
            kv: vec![KvW { wk: &even_codes, wv: &even_codes }],
            wgate: &even_codes,
            wup: &even_codes,
            wdown: &even_codes,
            silu_table: &silu,
            attn_r: &ones,
            mlp_rf: &ones,
            scales: ws,
        };

        let tight = layer_leaf_fracs_with(&lw, WeightFracs::Tightened);
        let decl = layer_leaf_fracs_with(&lw, WeightFracs::Declared);
        let uf_decl = declared_unemb_frac(s_unemb).expect("declared s_unemb");
        let uf_tight = crate::scale::leaf_frac(&crate::scale::scaled_weight_field(&even_codes, s_unemb))
            .expect("tight w_unemb")
            .get();

        // Tightened strips tz >= 7; Declared stays exact 9 + s on all 7 + w_unemb.
        assert_eq!(decl.wq, vec![(9 + ws.wq) as u32; 4]);
        assert_eq!(decl.wo, vec![(9 + ws.wo) as u32; 4]);
        assert_eq!(decl.wk, vec![(9 + ws.wk) as u32; 1]);
        assert_eq!(decl.wv, vec![(9 + ws.wv) as u32; 1]);
        assert_eq!(decl.gate, (9 + ws.gate) as u32);
        assert_eq!(decl.up, (9 + ws.up) as u32);
        assert_eq!(decl.down, (9 + ws.down) as u32);
        assert_eq!(uf_decl, (9 + s_unemb) as u32);

        assert!(tight.wq[0] < decl.wq[0], "positive control: tz > 0 must tighten");
        assert!(tight.gate < decl.gate, "positive control: tz > 0 must tighten");
        assert!(uf_tight < uf_decl, "positive control: tz > 0 must tighten w_unemb");

        // All 254 non-NaN OCP E4M3 codes have exact |m0| <= 229,376 < 2^18.
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                continue;
            }
            let f = Fp8 { sign: (b >> 7) != 0, exp: (b >> 3) & 0xF, mantissa: b & 0x7 };
            let (_, mant, k) = f.dyadic();
            assert!(k >= -9, "code {b:#04x} has k={k} < -9");
            let m0 = (mant as u64) << (k + 9);
            assert!(m0 <= 229_376 && m0 < (1u64 << 18), "code {b:#04x} m0={m0}");
        }

        // Verifier accepts declared 9 + s and refuses 9 + s - 1 at every weight site.
        assert!(validate_declared_weight_fracs(&[decl.clone()], &[ws], uf_decl, s_unemb, WeightFracs::Declared).is_ok());
        assert!(validate_declared_weight_fracs(&[tight], &[ws], uf_tight, s_unemb, WeightFracs::Declared).is_err());

        let mut bad_wq = decl.clone();
        bad_wq.wq[0] -= 1;
        assert!(validate_declared_weight_fracs(&[bad_wq], &[ws], uf_decl, s_unemb, WeightFracs::Declared).is_err());

        let mut bad_gate = decl.clone();
        bad_gate.gate -= 1;
        assert!(validate_declared_weight_fracs(&[bad_gate], &[ws], uf_decl, s_unemb, WeightFracs::Declared).is_err());

        assert!(validate_declared_weight_fracs(&[decl], &[ws], uf_decl - 1, s_unemb, WeightFracs::Declared).is_err());
    }
}
