//! Convergence increment 3 — a COMPLETE sound resident MLP half.
//!
//! The first whole sub-block of Prover B that is chained end-to-end: an
//! incoming claim on the MLP output reduces, over device-resident buffers and a
//! single Fiat–Shamir transcript, all the way back to a claim on the block's
//! input `x2`, discharging every weight claim against a Ligero commitment on the
//! way. Composing this under [`crate::resident::head::sound`]'s `x_final` claim is
//! what turns increments 1–2 into a layer chain.
//!
//! Forward (the resident MLP block's op sequence, `resident/mlp/block.rs`):
//!
//! ```text
//!   xc     = bf16(x2)                     cast
//!   normed = diag(rf)·xc                  RMSNorm row-scale (rf public, O(seq))
//!   gate   = normed·Wgate                 projection
//!   up     = normed·Wup                   projection
//!   silu   = table[gate]                  SiLU lookup
//!   h      = silu ⊙ up                    SwiGLU join
//!   h_op   = fp8(h)                       OPERAND-EDGE cast (CODESIGN §2.1)
//!   out    = h_op·Wdown                   down projection
//! ```
//!
//! Reduction (reverse dataflow, every step a [`crate::resident::reduce`] call):
//!
//! ```text
//!   out-claim   --matmul_reduce(h_op,Wdown)-> h_op-claim   + Wdown-claim (opened)
//!   h_op-claim  --cast_reduce::<Fp8>-->       h-claim                    (new point ρ)
//!   h-claim     --hadamard_reduce-->          silu-claim   + up-claim     (new point r2)
//!   silu-claim  --lookup_reduce-->            gate-claim                  (same r2)
//!   gate-claim  --matmul_reduce(normed,Wgate)-> normed-A   + Wgate-claim  (opened)
//!   up-claim    --matmul_reduce(normed,Wup)-->  normed-B   + Wup-claim    (opened)
//!   {A,B}       --batch_claims-->             normed-claim
//!   normed-claim--rowscale_reduce-->          xc-claim
//!   xc-claim    --cast_reduce-->              x2-claim   ✅
//! ```
//!
//! **The SiLU table is witness-derived and PUBLIC**, exactly as in the host
//! faithful MLP (`stark::mlp::faithful_ext::forward`: sorted-unique gate values →
//! their SiLU outputs). That is what makes the gather a *faithful* lookup — the
//! resident block's shipped gather (`perm[i] = canonical(gate[i]) mod
//! table_len`) is a timing-harness stand-in that no lookup argument can bind, so
//! the forward here uses table semantics. Wiring this chain into
//! `run_forward_layers` therefore requires that gather to be upgraded first; the
//! forward below is the reference for what it must become.
//!
//! **TRAINING (increment T7).** The same file now also holds the BACKWARD twin
//! of the chain above — [`prove_mlp_bwd_adjoint_sound`], the sound resident
//! MLP-backward adjoint spine. It is driven by a claim on the gradient the half
//! PRODUCES (`grad_xc`) plus the three weight-gradient claims
//! [`crate::resident::reduce::sgd_reduce`] hands out, and it lands on a claim on
//! the gradient the half CONSUMED (`grad_out`). Its reason to exist is that
//! `sgd_reduce` binds nothing on its own: only discharging its grad-claim
//! through `outer_reduce` — which this spine does for all three weights — makes
//! a proven SGD step mean anything.
//!
//! *Two things the backward observes about the forward above.* (1) `rf` is a
//! PUBLIC trusted parameter of [`rowscale_reduce`](crate::resident::reduce::rowscale_reduce),
//! whereas the backward's [`drmsnorm_reduce`](crate::resident::reduce::drmsnorm_reduce)
//! BINDS its row scale to `xc` through a `sum_sq` reveal and a public rsqrt
//! certificate; when the two halves are joined, the layer must check that the
//! forward's public `rf` is the same vector the d-RMSNorm proof pins (a one-line
//! comparison against `DrmsNormMatrixProofExt::r_magnitude`), or the forward
//! keeps the trusted-`rf` gap the backward already closed. (2) The forward chain
//! consumes its `normed`/`gate`/`silu`/`up`/`xc` claims internally, so the
//! backward's claims on those same buffers cannot yet be batched into it; they
//! are RETURNED, and the join is the layer-level increment's work.
//!
//! **TRAINING (increment T8).** The weight side of the same half —
//! [`prove_mlp_bwd_sgd_sound`] — closes gate/up/down against their fp32 masters
//! commit-nothing: three `W'` claims in, three master-claim LISTS out, with the
//! T7 spine discharging the gradient claims in the middle and ONE fused cast
//! reveal per master converting every fp8-view claim (backward + forward) into a
//! master claim. Only the masters are committed; no fp8 shadow ever is. See the
//! long section above [`MlpMasterWeight`] for why `sgd_reduce` only starts
//! binding once BOTH halves of that diamond are present.
//!
//! **Reveal cost (the number this increment exists to produce).** Two of the
//! eight steps are reveal-based, and their volume is reported by
//! [`MlpHalfProof::reveal_bytes`] and projected by [`reveal_projection`]: the
//! cast reveals `(sign, mag, target)` per `x2` element, the lookup reveals one
//! index per `gate` element, and the public table is itself O(unique gate
//! values) — i.e. all three scale with the ACTIVATION, not with the proof. See
//! the STRUCTURAL FINDING in `CONVERGENCE_PLAN.md`.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState};
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::resident::reduce::HadamardReduceProofIntoHost as _;
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};
use crate::stark::norm::RmsNormProve;
use zkml_reduction::wipe::SecretVec;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **MOVED to `zkml_reduction::resident::mlp::sound`** — `MlpHalfDims`, the six
// statement/proof records the forward verifier's signature names, the PUBLIC
// SiLU spec, and the two `verify_mlp_half_sound*` bodies (TCB_SPLIT_MAP.md §9.7:
// three of this module's four `verify_*`, and the first two hops of the step-8
// critical path).
//
// Impl tax measured before starting, per §9.3's predictor: this file declares
// THIRTEEN inherent/`Display` impls and NONE of them is on a type that crossed.
// They sit on `MlpHalfWitness`, `MlpWeightSide`, the operand-edge diagnostics
// (`OperandEdgeStats`, `GroupedEdgeStats`, `OperandEdge`, `DownMantissaBits`,
// `NormedEdge`, `SiluContent`), and the reveal projections — all prover-side or
// reporting. Predicted zero, paid zero.
//
// What stayed and why it CANNOT cross: everything below names a `DeviceResident`,
// a `GpuPipeline`, a `LigeroProverState` or an `MlpHalfWitness`, so Cargo refuses
// it in a crate `zkml-proto` is not a dependency of. `silu_table_for` could
// cross and deliberately does not — it is the PROVER's table constructor, and
// its own doc explains that a gate feeding it the verifier's closure would be
// comparing the code under test against itself.
pub use zkml_reduction::resident::mlp::sound::{
    fp8_of_rank, fp8_rank, silu_content_of, silu_index, silu_prime_public_table,
    silu_prime_spec_public, silu_public_table, silu_spec_of, silu_spec_public,
    silu_table_is_public_silu, verify_mlp_half_sound, verify_mlp_half_sound_general,
    committed_mlp_h_on, committed_mlp_lookup_on, committed_mlp_lookup_version, fold_gate_table,
    fold_gate_witness, mlp_gate_hides, HCommittedProof,
    public_gate_table, verify_gate_logup, GateCastProof, GateLogupProof, MlpFwdExtras,
    MlpHalfDims, MlpHalfFwdClaims, MlpHalfProof, MlpWeightCommitments, SiluContent, SiluIndexSpec,
    SILU_TABLE_LEN,
};
// Only the test build has it: `test-support` is a dev-dependency feature, so the
// symbol does not exist in a production compile of either crate.
#[cfg(test)]
pub(crate) use zkml_reduction::resident::mlp::sound::verify_join_extra_for_test;
// `verify_join_extra` deliberately does NOT appear above. It is `pub(crate)` in
// `zkml-reduction` and stays that way: its only caller outside this module was
// `resident::attn::sound`'s verifier, which crossed in the same commit, so the two
// are now in-crate siblings. A `pub(crate)` helper that becomes `pub` on the way
// into the auditor's TCB is the demotion-becomes-promotion shape; this one did
// not have to.

/// The resident forward witness: every intermediate stays a device handle; the
/// only host objects are the quantized cast output (needed to state the rounding
/// reveal) and the public SiLU table.
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct MlpHalfWitness {
    pub xc: DeviceResident<B>,
    pub xc_q: Vec<Bf16>,
    /// The frac the `xc = bf16(x2)` cast used (a public proof parameter).
    pub xc_frac: u32,
    pub normed: DeviceResident<B>,
    /// **THE INPUT OPERAND EDGE** (wall #5b, `CODESIGN_ARCHITECTURE.md` §2.1
    /// applied to the OTHER end of the MLP half): the fp8 copy of
    /// [`Self::normed`] that the gate/up GEMMs multiply.
    ///
    /// `None` reproduces the pre-#5b forward exactly (the WIDE `normed` is the
    /// GEMM operand, transcript-identical) — which is where the TRAINING twin
    /// still is, because its backward contracts `normed` for
    /// `grad_Wgate`/`grad_Wup` and converging it is the `h_op` treatment again:
    /// contract `normed_op`, export the claim from
    /// `MlpBwdAdjointClaims`, join it onto the forward's operand-side claims.
    /// Named here rather than left as a silent asymmetry.
    ///
    /// # What it buys, and why it is a FORMAT argument not a data one
    ///
    /// `normed`'s mantissa at its own frac is `2^(bits + binades(xc))` — bf16 has
    /// no dynamic-range cap, so the wide operand's width tracks the ACTIVATION's
    /// spread and grows ~1 bit per layer as the residual does (measured L=8
    /// narrow: `rf_frac` 21→29 while `xc_frac` stayed 0–3, STATUS.md Table 3
    /// (5b)). fp8 spans `2^-9..2^8`, so an fp8 operand's mantissa is `≤ 18` bits
    /// WHATEVER the activation does — the same structural cap the `h` edge put on
    /// `mlp.out`, applied to the buffer that feeds the MLP's exponent chain.
    pub normed_edge: Option<NormedEdge>,
    pub gate: DeviceResident<B>,
    /// The exponent at which [`Self::gate`]'s field elements are exact dyadics:
    /// `mul(frac(gemm_operand), frac(Wgate))`, both public leaves.
    ///
    /// It is a STATEMENT parameter, not a diagnostic: the SiLU lookup's bin is a
    /// quantization of the gate's real VALUE ([`silu_index`]), and a field
    /// element does not denote a real number without its denominator. Read by
    /// the verifier through [`Self::silu_index_spec`] and recomputed by EQUALITY
    /// as the `mlp.gate` row of `resident::model::sound::validate_exponents` — the
    /// same treatment `σ` gets, and for the same reason.
    pub gate_frac: u32,
    pub up: DeviceResident<B>,
    pub silu: DeviceResident<B>,
    /// The WIDE SwiGLU product `h = silu ⊙ up` — the VALUE OF RECORD.
    ///
    /// Every non-GEMM consumer reads THIS, never [`Self::h_op`]: the backward's
    /// `hadamard_reduce` splits it into `silu`/`up`, and training's SiLU′ chain
    /// differentiates it. See [`Self::h_op`] for why that distinction is the
    /// whole point of the operand-edge rule.
    pub h: DeviceResident<B>,
    /// **The OPERAND-EDGE fp8 cast** (`CODESIGN_ARCHITECTURE.md` §2.1): the fp8
    /// copy of `h` that exists SOLELY as the down-projection's left operand.
    ///
    /// # Why the copy, and why it is an edge and not a producer output
    ///
    /// The precision policy is "fp8 for matmul operands ONLY". Before this cast
    /// the sound path fed the EXACT `silu ⊙ up` product into `Wdown` — i.e. it
    /// proved a forward MORE precise than the fp8 pipeline it claims to attest,
    /// which is a run-is-witness violation in the extra-precision direction, and
    /// it is what put `mlp out (h·Wdown)` **one bit over the 62-bit budget on the
    /// real Llama-3.2-1B checkpoint** (STATUS.md Table 3: 63 bits, invariant to
    /// every scale lever). An fp8 operand caps GRANULARITY by FORMAT rather than
    /// by the data, so the wall clears distribution-robustly: `out`'s mantissa
    /// becomes `bits(fp8) + bits(fp8) + log2(d_ff) ≈ 18 + 18 + 13`.
    ///
    /// EDGE, not OUTPUT. `h` above is unchanged and remains what every other
    /// consumer sees. In inference-forward `h` happens to have a single consumer,
    /// so nothing here would *notice* a producer-output mutation — and that is
    /// precisely the trap §2.1 names: training adds a second, non-GEMM consumer
    /// (SiLU′/hadamard backward) and a producer-output cast would silently
    /// downgrade the gradient chain. The reduction below is structured
    /// accordingly: `matmul_reduce` consumes `h_op`, ONE `cast_reduce` ties it
    /// back to `h`, and everything upstream of that tie sees the wide value.
    pub h_op: DeviceResident<B>,
    pub h_q: Vec<Fp8>,
    /// The frac the `h_op = fp8(h · 2^s)` cast rounds FROM — the wide `h`'s own
    /// exponent, `scale::guard_budget(hadamard(silu, up))`.
    ///
    /// **It needs an EXPONENT-LEDGER ENTRY, and the earlier claim that it did not
    /// was refuted by the per-tensor scale.** Before the scale this WAS the cast's
    /// declared frac, so `cast_reduce`'s `CAST_FRAC_TAG` absorb covered it. Since
    /// the split ([`cast_h_operand`]) the cast declares [`Self::h_op_frac`]
    /// instead, and `h_frac` reaches the verifier only through the capture — the
    /// same out-of-band, unabsorbed path `scale::ExponentLedger`'s doc names as
    /// the defect it exists to close. `resident::model::sound::exponent_ledger`
    /// therefore carries `mlp.h`, next to the already-ledgered `mlp.xc` and
    /// `layer.x3` (both of which are ALSO cast-consumed — which is what refuted
    /// the "the ledger carries only the fracs no cast consumes" rationale).
    /// Verifier-VALIDATED as the `mlp.h` row of
    /// `resident::model::sound::validate_exponents`.
    pub h_frac: u32,
    /// **THE PER-TENSOR SCALE** (`CODESIGN_ARCHITECTURE.md` §2.2): the frac the
    /// fp8 TARGETS are stated at, so [`Self::h_op`] denotes `h · 2^(h_frac −
    /// h_op_frac)`. Transcript-bound under [`crate::cast::CAST_BLOCK_TAG`] (it is
    /// the cast's declared tensor-wide scale) and verifier-recomputed by EQUALITY
    /// off the reveal's own magnitudes — see [`crate::scale::operand_frac`].
    ///
    /// **Wall #6 did not change this field's meaning**, and that is deliberate:
    /// the per-block residuals are folded into [`Self::h_op`]'s own values
    /// ([`crate::cast::blocked_operand_field`]), so `operand_shift`, the
    /// escape-hatch descale and the `mlp.h_op` EQUALITY row are untouched.
    pub h_op_frac: u32,
    /// **WALL #6 — the operand edge's BLOCK SIZE.** A public function of the
    /// buffer's length ([`crate::scale::operand_block`]), carried here so the
    /// forward, the reduction and the verifier read ONE value. The per-block
    /// scales themselves are not carried anywhere: every site that needs them
    /// recomputes them from the cast reveal's magnitudes.
    pub h_op_block: usize,
    /// The frac of [`Self::h_op`] itself ([`crate::cast::blocked_operand_frac`]) —
    /// one of the two terms of `mlp.out`'s exponent, and the term that widened
    /// when the edge went per-block. Was a flat fp8 `9`.
    pub h_s: u32,
    pub out: DeviceResident<B>,
    /// Public proof parameter: sorted-unique gate values → SiLU outputs.
    pub table: Table<B>,
}

impl MlpHalfWitness {
    /// The buffer the gate/up GEMMs actually multiplied — the fp8 operand when
    /// the input edge is on, the wide `normed` when it is not. ONE accessor, so
    /// the forward, the reduction and the backward cannot disagree about which
    /// tensor the weight claims are about.
    pub fn gemm_operand(&self) -> &DeviceResident<B> {
        match &self.normed_edge {
            Some(e) => &e.op,
            None => &self.normed,
        }
    }

    /// The signed operand-edge scale the MLP half's OUTPUT carries and the
    /// escape-hatch cast has to pay back: `h`'s own (`h_frac − h_op_frac`) PLUS
    /// the input edge's, because `up = normed_op·Wup` denotes `up_real·2^σ` and
    /// the hadamard carries that straight into `h`.
    ///
    /// The GATE branch's copy of `σ` does NOT appear here: the SiLU lookup is
    /// nonlinear, so its scale cannot ride through the table and is paid back at
    /// the gather instead (`silu_spec_of`'s `gate_shift`).
    pub fn operand_shift(&self) -> i64 {
        self.h_frac as i64 - self.h_op_frac as i64
            + self.normed_edge.as_ref().map_or(0, |e| e.scale_shift())
    }

    /// The two public exponents the SiLU spec needs — see [`SiluIndexSpec`].
    pub fn silu_index_spec(&self) -> SiluIndexSpec {
        SiluIndexSpec { gate_frac: self.gate_frac, gate_shift: self.gate_shift() }
    }

    /// The scale the GATE activation carries into the SiLU lookup — the public
    /// parameter [`silu_index`] needs to bin the TRUE pre-activation. Zero
    /// without the input edge.
    pub fn gate_shift(&self) -> i64 {
        self.normed_edge.as_ref().map_or(0, |e| e.scale_shift())
    }
}

/// A committed MLP weight (resident field matrix + Ligero state + commitment).
pub struct CommittedW {
    pub dev: DeviceResident<B>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
}

pub struct MlpHalfWeights<'a> {
    pub gate: &'a CommittedW,
    pub up: &'a CommittedW,
    pub down: &'a CommittedW,
}

/// The weight side of a forward MLP half.
///
/// `Committed` is the INFERENCE chain: each weight carries a Ligero commitment
/// and its claim is discharged by an opening inside this unit. `Virtual` is the
/// TRAINING chain (`TRAINING_SOUNDNESS_PLAN.md` §4.1): the fp8 shadow is never
/// committed, so the weight claim LEAVES this unit and joins the caller's fused
/// master tie as an `fwd_view`. The two arms are the same protocol up to the
/// three openings, so a forward run under either produces the same reductions.
pub enum MlpWeightSide<'a> {
    Committed(&'a MlpHalfWeights<'a>),
    Virtual(&'a MlpHalfWeightsVirtual<'a>),
}

impl MlpWeightSide<'_> {
    fn gate_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.gate.dev,
            Self::Virtual(w) => w.gate,
        }
    }
    fn up_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.up.dev,
            Self::Virtual(w) => w.up,
        }
    }
    fn down_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.down.dev,
            Self::Virtual(w) => w.down,
        }
    }
}

/// Fuse a forward claim with the caller's extra claims on the SAME buffer.
///
/// With no extras the base claim passes through untouched — batching a single
/// claim costs a sum-check and states nothing, and skipping it keeps the
/// inference transcript byte-identical. Prover and verifier branch on the same
/// PUBLIC arity (`extra.len()`), so the two cannot diverge.
pub(crate) fn join_extra(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    join_extra_at(p, buf, n_vars, base, extra, t, "batch")
}

/// [`join_extra`] at a named port site (q_join).
pub(crate) fn join_extra_at(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    if extra.is_empty() {
        return (base, None);
    }
    let mut cs = Vec::with_capacity(1 + extra.len());
    cs.push(base);
    cs.extend_from_slice(extra);
    let (c, pr) = reduce::batch_claims_at(p, buf, n_vars, &cs, t, site);
    (c, Some(pr))
}

// **`silu_ref` was the THIRD body** (TCB_SPLIT_MAP.md §9.6): `llama_mixed` and
// `stark::mlp::base` were merged onto `zkml_reduction::stark::mlp::base::silu_ref` last pass
// and this one was left "pending its own move". This is that move — one
// definition, three re-exports.
pub use zkml_reduction::stark::mlp::base::silu_ref;

/// The tag both MLP forwards use for the SwiGLU product's budget diagnostics, so
/// a `[FRACBUF]` line and a budget panic name the same buffer. It MOVED to
/// `zkml-reduction` so that [`committed_h_refusal`] — raised by the pre-flight
/// and by the prover's post-forward check, neither of which is in this crate —
/// names the same site as this site's own panic.
pub use zkml_reduction::resident::mlp::sound::H_SITE;

/// **THE OPERAND-EDGE CAST** (`CODESIGN_ARCHITECTURE.md` §2.1), shared by both
/// MLP forwards so the two cannot drift on which grid the down-GEMM's left
/// operand sits on. See [`MlpHalfWitness::h_op`] for why it exists.
///
/// `analytic` is the caller's own analytic frac for `h` — `hadamard(frac(silu
/// table), frac(up))` — from PUBLIC leaf exponents, never a scan.
/// [`crate::scale::guard_budget`] tightens it to the buffer's true shared
/// exponent and refuses (with the full `scale` diagnosis) anything over the
/// 62-bit mantissa budget, so an over-budget `h` is blamed HERE rather than three
/// frames later inside `cast_resident`.
///
/// How the operand-edge cast used the fp8 alphabet, per tensor. Counted on the
/// prover side, printed per layer under `ZKML_PROFILE` / `ZKML_FRAC_TRACE`, and
/// asserted by `resident::model::sound`'s
/// `operand_edge_scale_keeps_the_swiglu_product_on_the_fp8_grid`.
///
/// `flushed` is the one that mattered: an fp8 quantization of a buffer sitting
/// seven binades under the format's top sends most of its tail to ZERO, and a
/// zeroed operand is not an approximation of the forward — it is a different
/// forward, proven correctly. See [`crate::scale::operand_frac`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandEdgeStats {
    /// Elements in the buffer.
    pub n: usize,
    /// Elements whose WIDE value is nonzero.
    pub nonzero: usize,
    /// Nonzero wide elements whose fp8 target is ZERO (underflow).
    pub flushed: usize,
    /// Elements CLAMPED: the scaled wide magnitude strictly EXCEEDS
    /// `max_dyadic(Fp8)`, so the quantizer pinned it at the top and the excess is
    /// gone. **Not** "landed on the top grid point" — that is ordinary rounding,
    /// and it is what the centering rule aims at. Getting this distinction wrong
    /// is how the first version of this counter reported a spurious 1.56 %
    /// saturation on the synthetic bench fixture: `operand_frac` is MAXIMAL, so
    /// the buffer's largest element lands in `(240, 480]` by design and rounds to
    /// `480` whenever it is above `464`.
    ///
    /// # It is UNREACHABLE on every honest scale, and that made four asserts vacuous
    ///
    /// `scale::block_operand_fracs` returns the minimal `f` with
    /// `max_mag <= sat·2^f`, and every producer measures the same magnitudes it
    /// derived the fracs from — so no element can exceed `limit` and the increment
    /// below never runs. Executed: replacing `st.saturated += 1` with `panic!`
    /// left all 934 tests green (sweep mutation M12). The four
    /// `assert_eq!(.., saturated, 0)` sites
    /// (`resident/model/train_sound/tests.rs:407`, `resident/mlp/sound/tests.rs:2243`,
    /// `:3762`, `resident/model/sound/tests.rs:1027`) were therefore tautologies: they
    /// could not have failed for any implementation of this counter, including
    /// one that never counted.
    ///
    /// `the_operand_edge_saturation_counter_can_actually_fire` now drives it in
    /// the TRUE direction with a deliberately under-scaled `op_frac`, so the
    /// arithmetic is exercised and those four asserts discriminate. The
    /// unreachability on honest scales is the property being asserted, not an
    /// accident of nothing ever testing it.
    pub saturated: usize,
    /// Distinct fp8 codes the targets use, out of the 256-value alphabet.
    pub codes: usize,
    /// `log2` of the largest / smallest nonzero target magnitude, floored — the
    /// span of the alphabet the buffer actually occupies.
    pub top_exp2: i32,
    pub bot_exp2: i32,
}

impl OperandEdgeStats {
    /// Flush rate over the NONZERO wide elements — the quantity the review
    /// measured at 13.09 % on the real 2048/8192 shape.
    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 {
            0.0
        } else {
            self.flushed as f64 / self.nonzero as f64
        }
    }
    pub fn saturate_rate(&self) -> f64 {
        if self.nonzero == 0 {
            0.0
        } else {
            self.saturated as f64 / self.nonzero as f64
        }
    }
    /// Fraction of the 256-code fp8 alphabet the buffer occupies.
    pub fn occupancy(&self) -> f64 {
        self.codes as f64 / 256.0
    }
}

impl std::fmt::Display for OperandEdgeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "n={} nonzero={} flushed={} ({:.2}%) saturated={} ({:.2}%) codes={}/256 ({:.1}%) \
             span=2^{}..2^{}",
            self.n,
            self.nonzero,
            self.flushed,
            100.0 * self.flush_rate(),
            self.saturated,
            100.0 * self.saturate_rate(),
            self.codes,
            100.0 * self.occupancy(),
            self.bot_exp2,
            self.top_exp2,
        )
    }
}

/// Count [`OperandEdgeStats`] for a wide buffer at `wide_frac` and the fp8
/// targets a cast at `op_frac` produced from it. Pure, so a gate can measure the
/// SAME buffer at a counterfactual `op_frac` and report the contrast.
///
/// Discharged in the INTEGER domain (`DYADIC_REWORK.md` §2.4): the clamp test is
/// `mag > max_mantissa · 2^(max_k + op_frac)` in `u128`, never a float compare.
pub fn operand_edge_stats(wide: &[B], wide_frac: u32, op_frac: u32, q: &[Fp8]) -> OperandEdgeStats {
    operand_edge_stats_blocked(wide, wide_frac, &[op_frac], wide.len().max(1), q)
}

/// [`operand_edge_stats`] for a PER-BLOCK cast (wall #6): element `i`'s grid is
/// `fracs[i / block]`, so the saturation test and the flush test are both taken
/// against that element's own block scale.
pub fn operand_edge_stats_blocked(
    wide: &[B],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    q: &[Fp8],
) -> OperandEdgeStats {
    use crate::dyadic::Dyadic;
    let (sat_m, sat_k) = <Fp8 as Dyadic>::max_dyadic();
    // The largest finite fp8 magnitude, expressed as an INTEGER at the block's
    // `op_frac`: `sat_m·2^sat_k · 2^op_frac`. A wide magnitude above it is clamped.
    let clamp_at = |op_frac: u32| -> Option<u128> {
        let sat_shift = sat_k as i64 + op_frac as i64;
        (0..127).contains(&sat_shift).then(|| (sat_m as u128) << (sat_shift as u32))
    };
    // Counts, a set union, a max and a min: order-free, so the parallel fold is exact.
    use rayon::prelude::*;
    #[derive(Clone)]
    struct Acc {
        nonzero: usize,
        saturated: usize,
        flushed: usize,
        seen: [bool; 256],
        top: i32,
        bot: i32,
    }
    let new_acc = || Acc { nonzero: 0, saturated: 0, flushed: 0, seen: [false; 256], top: i32::MIN, bot: i32::MAX };
    const CH: usize = 1 << 14;
    let acc = wide
        .par_chunks(CH)
        .enumerate()
        .map(|(ci, c)| {
            let mut a = new_acc();
            for (j, &v) in c.iter().enumerate() {
                let i = ci * CH + j;
                // Cap 64 is deliberately vacuous: this is a MEASUREMENT of a buffer the
                // caller has already budget-checked (`scale::required_mantissa_bits`).
                let mag = crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64).map(|(_, m)| m);
                let wide_nonzero = mag.is_some_and(|m| m != 0);
                if wide_nonzero {
                    a.nonzero += 1;
                }
                if let (Some(m), Some(limit)) = (mag, clamp_at(fracs[(i / block).min(fracs.len() - 1)])) {
                    if m as u128 > limit {
                        a.saturated += 1;
                    }
                }
                let Some(&t) = q.get(i) else { continue };
                let (_, m, k) = t.dyadic();
                if m == 0 {
                    if wide_nonzero {
                        a.flushed += 1;
                    }
                    continue;
                }
                a.seen[(t.to_bits() & 0xff) as usize] = true;
                // floor(log2(m·2^k)) = (bits(m) − 1) + k
                let e = (32 - m.leading_zeros()) as i32 - 1 + k;
                a.top = a.top.max(e);
                a.bot = a.bot.min(e);
            }
            a
        })
        .reduce(new_acc, |mut x, y| {
            x.nonzero += y.nonzero;
            x.saturated += y.saturated;
            x.flushed += y.flushed;
            for (s, t) in x.seen.iter_mut().zip(y.seen.iter()) {
                *s |= *t;
            }
            x.top = x.top.max(y.top);
            x.bot = x.bot.min(y.bot);
            x
        });
    let mut st = OperandEdgeStats {
        n: wide.len(),
        nonzero: acc.nonzero,
        saturated: acc.saturated,
        flushed: acc.flushed,
        top_exp2: acc.top,
        bot_exp2: acc.bot,
        ..Default::default()
    };
    let seen = acc.seen;
    st.codes = seen.iter().filter(|b| **b).count();
    if st.codes == 0 {
        st.top_exp2 = 0;
        st.bot_exp2 = 0;
    }
    st
}

// ---------------------------------------------------------------------------
// WALL #6 — the GRANULARITY of the operand-edge scale.
// ---------------------------------------------------------------------------

/// Flush/occupancy of a COUNTERFACTUAL operand-edge scale at a chosen
/// granularity, so "would per-row (or per-block) have helped, and by how much"
/// is a MEASUREMENT on the real buffer rather than an argument.
///
/// A "group" is a contiguous run of `group` elements of the row-major buffer.
/// With `group == n` this reproduces the shipped per-tensor scale exactly; with
/// `group == cols` it is the PER-ROW (per-token) scale; with `group == 128` it is
/// the DeepSeek-style per-block scale `CODESIGN_ARCHITECTURE.md` §2.2 names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupedEdgeStats {
    pub group: usize,
    pub groups: usize,
    pub nonzero: usize,
    pub flushed: usize,
    /// Spread of the per-group operand fracs, `max − min`. This is the number
    /// that PRICES the granularity: it is the extra mantissa width a common-frac
    /// representation of the scaled buffer would need, and the reason a finer
    /// grouping is not free.
    pub frac_lo: u32,
    pub frac_hi: u32,
}

impl GroupedEdgeStats {
    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.flushed as f64 / self.nonzero as f64 }
    }
    pub fn frac_spread(&self) -> u32 {
        self.frac_hi.saturating_sub(self.frac_lo)
    }
}

impl std::fmt::Display for GroupedEdgeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "group={} ({} groups) flushed={} ({:.2}%) op_frac {}..{} (spread {})",
            self.group,
            self.groups,
            self.flushed,
            100.0 * self.flush_rate(),
            self.frac_lo,
            self.frac_hi,
            self.frac_spread(),
        )
    }
}

/// The per-group operand fracs [`grouped_edge_stats`] measures and
/// [`cast_h_operand_rows`] uses: one [`crate::scale::operand_frac`] per contiguous
/// run of `group` elements.
///
/// Deterministic and VERIFIER-RECOMPUTABLE by the same argument the per-tensor
/// scale rests on — `max_magnitude_at` over the group is a max over the cast
/// reveal's own magnitudes, which the verifier reads.
pub fn group_operand_fracs<T: crate::dyadic::Dyadic>(
    wide: &[B],
    wide_frac: u32,
    group: usize,
) -> Vec<u32> {
    assert!(group > 0, "group size must be positive");
    wide.chunks(group)
        .map(|c| crate::scale::operand_frac::<T>(crate::scale::max_magnitude_at(c, crate::scale::Frac(wide_frac))))
        .collect()
}

/// Counterfactual flush at a granularity, on a buffer the caller already holds.
/// Pure and allocation-light; no cast, no device traffic.
pub fn grouped_edge_stats(wide: &[B], wide_frac: u32, group: usize) -> GroupedEdgeStats {
    use crate::dyadic::Dyadic;
    let fracs = group_operand_fracs::<Fp8>(wide, wide_frac, group);
    let mut st = GroupedEdgeStats {
        group,
        groups: fracs.len(),
        frac_lo: u32::MAX,
        frac_hi: 0,
        ..Default::default()
    };
    for (c, &f) in wide.chunks(group).zip(&fracs) {
        st.frac_lo = st.frac_lo.min(f);
        st.frac_hi = st.frac_hi.max(f);
        for &v in c {
            let Some((sign, mag)) = crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64)
            else {
                continue;
            };
            if mag == 0 {
                continue;
            }
            st.nonzero += 1;
            let (_, m, _) = Fp8::quantize_dyadic(sign, mag, -(f as i32)).dyadic();
            if m == 0 {
                st.flushed += 1;
            }
        }
    }
    if fracs.is_empty() {
        st.frac_lo = 0;
    }
    st
}

/// `ZKML_OPERAND_GROUPS=1`: print the counterfactual flush sweep for a buffer
/// about to hit the operand edge. Diagnostic only — it changes no transcript, and
/// it is what decided wall #6's granularity.
///
/// # Why it takes the RESIDENT buffer and the pipeline
///
/// It used to take a host `&[B]`, and both call sites built that slice with
/// `GpuPipeline::materialize`. Rust evaluates an argument before the callee's
/// first line, so with `ZKML_OPERAND_GROUPS` unset — which is every run in
/// `logs/lazy_ladder/L11.log` and `logs/seq4096_gpu/L11.log` — the prover still
/// paid a full host read of `normed` (`s·d_model`) and of `h` (`s·d_ff`), twice
/// per layer, to hand them to a function that returns immediately. Owning the
/// read puts the guard in front of the transfer, and makes the old mistake
/// unspellable: there is no host slice left for a caller to build.
pub fn trace_group_sweep(
    p: &mut GpuPipeline,
    site: &str,
    wide_dev: &DeviceResident<B>,
    wide_frac: u32,
    cols: usize,
) {
    if !crate::runtime::flag("ZKML_OPERAND_GROUPS") {
        return;
    }
    let wide = &p.materialize(wide_dev);
    let mut groups = vec![wide.len()];
    if cols > 0 && cols < wide.len() {
        groups.push(cols);
    }
    for g in [512usize, 128, 32] {
        if g < wide.len() {
            groups.push(g);
        }
    }
    for g in groups {
        eprintln!("[OPERAND-GROUPS] {site}: {}", grouped_edge_stats(wide, wide_frac, g));
    }
    // The CHANNEL (strided) counterfactual, which the GEMM cannot consume — it is
    // here only to diagnose WHERE the dynamic range lives: contiguous groups can
    // only help if the outliers are localized in the layout the GEMM allows.
    if cols > 0 && cols < wide.len() {
        let rows = wide.len() / cols;
        let mut transposed = vec![B::from(0u64); wide.len()];
        for r in 0..rows {
            for c in 0..cols {
                transposed[c * rows + r] = wide[r * cols + c];
            }
        }
        eprintln!(
            "[OPERAND-GROUPS] {site}: per-CHANNEL (strided, NOT GEMM-consumable) {}",
            grouped_edge_stats(&transposed, wide_frac, rows)
        );
    }
}

/// Everything the operand edge produces. A struct rather than a 6-tuple because
/// two of the fields are exponents that must NOT be confused
/// (`fix-one-grep-for-siblings`: four of this repo's soundness defects were a
/// wrong `u32` reaching a scale parameter).
pub struct OperandEdge {
    /// The resident fp8 operand — the down-GEMM's left factor. Since wall #6 this
    /// is [`crate::cast::blocked_operand_field`]: each fp8 target DIVIDED by its
    /// block's residual, so the buffer denotes `h · 2^(h_frac − h_op_frac)` — the
    /// same per-tensor scale as before, on a per-block-quantized grid.
    pub h_op: DeviceResident<B>,
    /// Its quantized values: the cast reveal's TARGETS. Each was rounded at its
    /// OWN block's frac, so this vector is not on one grid — read
    /// [`Self::block_fracs`] alongside it.
    pub h_q: Vec<Fp8>,
    /// The WIDE `h`'s own exponent (the tightened analytic). The frac the cast's
    /// revealed magnitudes are stated at, and the frac the claim above the cast
    /// is about.
    pub h_frac: u32,
    /// The frac of the re-embedded operand [`Self::h_op`] — the operand's scale
    /// for `witness_gemm_scaled`, and one of the two terms of `mlp.out`'s exponent.
    ///
    /// Was flat fp8 `9`. Since wall #6 it is
    /// [`crate::cast::blocked_operand_frac`], which is `9 + spread` where `spread`
    /// is the range of the per-block scales — **the honest price of the
    /// granularity**, paid once, in `mlp.out`'s mantissa width. Measured on the
    /// real checkpoint: `spread` 4–16 across layers, so `mlp.out` widens by that
    /// many bits and the binding budget column (`mlp.h`, 42–49 bits) is unmoved.
    pub h_s: u32,
    /// **THE PER-TENSOR SCALE** (`CODESIGN_ARCHITECTURE.md` §2.2): unchanged in
    /// meaning by wall #6 — `h_op` still denotes `h · 2^(h_frac − h_op_frac)`, so
    /// `operand_shift`, the escape-hatch descale and the `mlp.h_op` EQUALITY row
    /// all keep working exactly as they did. What changed is that the per-block
    /// residuals are now folded into the operand's own values.
    pub h_op_frac: u32,
    /// **THE PER-BLOCK SCALES** (wall #6): one [`crate::scale::operand_frac`] per
    /// contiguous [`Self::block`] elements. Not transmitted and not absorbed — the
    /// verifier recomputes the whole vector from the cast reveal's magnitudes.
    pub block_fracs: Vec<u32>,
    /// Elements per block — [`crate::scale::operand_block`] of the buffer length,
    /// i.e. a public function of the shape.
    pub block: usize,
    pub stats: OperandEdgeStats,
    /// The counterfactual the granularity was chosen against: the SAME buffer's
    /// flush under one tensor-wide scale. Reported next to `stats` so the win is
    /// a measurement in the log rather than a claim in a doc comment.
    pub per_tensor_stats: OperandEdgeStats,
    /// **THE PROVEN CEILING ON `mlp.out`'s MANTISSA** — [`guard_operand_spread`]'s
    /// return value, `Some` exactly when the edge came from
    /// [`cast_h_operand_guarded`] (the forward; the cast-only unit gates get
    /// `None`).
    ///
    /// Carried on the struct so the forward can assert the MEASURED `mlp.out`
    /// width against it. That assertion is what keeps "the guard being silent
    /// proves the decode cannot fail" from being a doc-comment claim: if the
    /// accounting is ever wrong in the unsafe direction, the very next real run
    /// says so, at the site, instead of the wrong-direction error being invisible
    /// until some future configuration falls off the end of it.
    pub out_bound_bits: Option<u32>,
}

impl OperandEdge {
    /// The signed scale exponent `s = h_frac − h_op_frac`: `h_op ≈ h · 2^s`.
    pub fn scale_shift(&self) -> i64 {
        self.h_frac as i64 - self.h_op_frac as i64
    }

    /// **THE BLOCK SPREAD** — `tensor_frac − min_b block_frac[b]`, the widest
    /// residual any block pays, and the ONE number wall #6 costs.
    ///
    /// A first-class counter, not a debug print, because everything downstream is
    /// a function of it: `h_s <= spread + format_max::<Fp8>()`, `mlp.out`'s grid is
    /// `h_s + frac(Wdown)`, and the down-GEMM's accumulation adds `log2(d_ff)` on
    /// top of that — so `spread` is what decides whether `mlp.out` fits the 62-bit
    /// mantissa budget.
    ///
    /// **It is a pure function of the DATA and nothing in the protocol bounds it**
    /// (RT6-P1). Measured 4–16 across the real checkpoint's layers; a synthetic
    /// buffer with one block at `2^40` and the rest quiet gives 32, which implies
    /// 66 accumulation bits at `d_ff = 8192` against a budget of 62. That is why
    /// [`guard_operand_spread`] exists and why this is reported rather than
    /// assumed small.
    pub fn spread(&self) -> u32 {
        self.h_op_frac.saturating_sub(self.block_fracs.iter().copied().min().unwrap_or(0))
    }
}

/// **THE INTEGER READING OF THE RE-EMBEDDED OPERAND AT `h_s`.** Two numbers, and
/// the second is the one [`guard_operand_spread`] is built on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandReading {
    /// The widest single integer mantissa `max_i |h_op_i|·2^h_s`, in bits. This
    /// is the `operand N bits` the `[OPERAND-EDGE]` line reports (and what the
    /// down-GEMM's balanced-limb count is a function of), now available without a
    /// D→H read-back of `h_op`.
    pub max_bits: u32,
    /// **THE L1 NORM OF THE WIDEST CONTRACTED ROW**, `max_i Σ_k |h_op[i,k]|·2^h_s`,
    /// in bits — the exact quantity the down-GEMM's accumulation is bounded by.
    ///
    /// It REPLACES the pair (`max_bits`, `log2(d_ff)`), and that substitution is
    /// the whole of the wall-#7 fix: `d_ff · max` charges every one of the 8192
    /// terms at the outlier's magnitude, which is 13 bits the row does not
    /// contain. The L1 charges each term at its own.
    pub row_l1_bits: u32,
    /// The widest integer mantissa itself, for
    /// [`crate::ozaki_grad::balanced_limb_count_exact`] — the down-GEMM's
    /// balanced-limb count, which is the box's cost driver at this edge.
    pub max_mag: u128,
    /// The widest row's L1 itself, EXACT rather than rounded to a bit width.
    ///
    /// Carried because the bit width is far too coarse to gate the closed form
    /// against the buffer it is a closed form OF: on a spread fixture the loud
    /// block owns the top bit, so an error in every QUIET element's per-block
    /// residual moves nothing that `row_l1_bits` can see. It survived a mutation
    /// that dropped the residual entirely. This does not.
    pub row_l1: u128,
}

/// Read the cast's own TARGETS as integers at the operand's frac `h_s`.
///
/// # Why this is a closed form over the reveal and not a scan of `h_op`
///
/// [`crate::cast::blocked_operand_field`] re-embeds target `i` as `q_i · 2^-d_b`
/// with `d_b = tensor_frac − fracs[b(i)]`, and `q_i = m_i·2^{k_i}`, so at frac
/// `operand_frac` (= [`crate::cast::blocked_operand_frac`], the max of `d_b − k_i`)
/// the element's integer mantissa is exactly
///
/// ```text
///     m_i · 2^(operand_frac + k_i − d_{b(i)})        (the exponent is >= 0 by
///                                                     the definition of h_s)
/// ```
///
/// — the same integers the verifier reconstructs from the cast reveal and the
/// RECOMPUTED block fracs. So this needs neither the resident buffer nor a host
/// mirror of it, which is what lets the guard run unconditionally instead of only
/// under `ZKML_PROFILE`.
///
/// `contract` is the length of the contracted axis (`d_ff`); rows are its
/// contiguous chunks, matching the down-GEMM's `r0 × d_ff × d_model` layout. A
/// `contract` of 0 or a length that is not a multiple of it still answers — the
/// trailing partial chunk is treated as a row, which can only make the L1
/// reading SMALLER than the true row, so callers must pass the real axis.
pub fn operand_reading(
    q: &[Fp8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> OperandReading {
    let bits = |x: u128| 128 - x.leading_zeros();
    let (mut max_m, mut max_l1, mut l1) = (0u128, 0u128, 0u128);
    for (i, t) in q.iter().enumerate() {
        let (_, m, k) = t.dyadic();
        if m != 0 {
            let d = tensor_frac as i64 - fracs[i / block] as i64;
            let e = operand_frac as i64 + k as i64 - d;
            debug_assert!(
                e >= 0,
                "operand_reading: element {i} needs 2^{e} at frac {operand_frac} — \
                 `blocked_operand_frac` is the MAX of `d − k`, so this cannot be negative \
                 unless the frac and the targets came from different casts"
            );
            let mag = (m as u128) << e.max(0) as u32;
            max_m = max_m.max(mag);
            l1 += mag;
        }
        if contract > 0 && (i + 1) % contract == 0 {
            max_l1 = max_l1.max(l1);
            l1 = 0;
        }
    }
    let row_l1 = max_l1.max(l1);
    OperandReading {
        max_bits: bits(max_m),
        row_l1_bits: bits(row_l1),
        max_mag: max_m,
        row_l1,
    }
}

/// **THE SECOND FACTOR OF THE WALL-#7 BOUND**: `max_k,j |Ŵdown[k,j]|` read as an
/// integer at `Wdown`'s own leaf frac, in bits.
///
/// A newtype rather than a `u32` because it is a bound INPUT that weakens
/// [`guard_operand_spread`] monotonically as it shrinks — see that function's
/// "the second factor is a NEWTYPE" section. Both constructors read the weights;
/// there is deliberately no `from_raw`.
///
/// That claim used to be FALSE and a red-team pass executed it: `from_leaf`
/// takes a [`crate::scale::LeafReading`] whose fields were `pub`, so
/// `from_leaf(LeafReading { frac: Frac(17), mantissa_bits: 0 })` handed the
/// guard a bound of 51 where [`Self::scan`] panics. `LeafReading`'s fields are
/// now private, so the only way to obtain one is to read a tensor — the
/// invariant is enforced by the type system rather than asserted in prose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DownMantissaBits(u32);

impl DownMantissaBits {
    /// **THE REFERENCE READING** — its own scan of `wdown`, via
    /// [`crate::scale::required_mantissa_bits`]. What the unit gates use, and what
    /// [`Self::from_leaf`] is gated against.
    pub fn scan(wdown: &[B], down_frac: crate::scale::Frac) -> Self {
        let _g = crate::profile::scope("wit.opedge.wdownbits");
        Self(crate::scale::required_mantissa_bits(wdown, down_frac))
    }

    /// **THE SAME READING, FOR FREE** — off the [`crate::scale::LeafReading`] the
    /// caller already took when it read this tensor's leaf frac.
    ///
    /// This is the quick win: at real 1B dims `Wdown` is 16.7 M field elements and
    /// the forward scanned it TWICE per layer, once for the frac and once for this
    /// width. `scale::leaf_frac_and_mantissa_bits` does both in one pass, and
    /// `LeafReading::mantissa_bits` is by construction `required_mantissa_bits` at
    /// `LeafReading::frac` — so this constructor is a move, not a computation.
    ///
    /// The caller must pass the reading OF THE DOWN WEIGHTS at the frac the guard
    /// is told about; `guard_operand_spread` re-states `down_frac` in its panic
    /// text and the forward derives both from the same `LeafReading`, so the two
    /// cannot come apart without an edit that says so.
    pub fn from_leaf(reading: crate::scale::LeafReading) -> Self {
        Self(reading.mantissa_bits())
    }

    /// Same reading shifted to a declared frac `>= reading.frac()` (zero stays 0).
    pub fn from_leaf_at(reading: crate::scale::LeafReading, declared_frac: u32) -> Self {
        let bits = reading.mantissa_bits();
        if bits == 0 {
            Self(0)
        } else {
            Self(bits + declared_frac.saturating_sub(reading.frac().get()))
        }
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

/// **THE LOUD GUARD ON `mlp.out`'s WIDTH.** Refuse an operand edge whose
/// down-GEMM cannot fit the mantissa budget — BEFORE the GEMM runs — and say so
/// in terms of the block spread that caused it. Returns the bound it computed, so
/// the forward can check it against the measured `mlp.out` (see
/// [`OperandEdge::out_bound_bits`]).
///
/// # Why this is a liveness fix and not a protocol change
///
/// Nothing here is newly forbidden: a `mlp.out` over 62 bits was always going to
/// fail. The question is WHERE and with WHAT text. It used to die inside
/// `resident::reduce`'s cast reveal at
///
/// ```text
///     .expect("wide value not an exact dyadic at the declared frac_bits")
/// ```
///
/// — three frames below the cause, naming neither the site nor the quantity, on a
/// box run that has already spent minutes getting there. Everything the width
/// depends on is known at the edge, so the whole thing is computable here.
///
/// # WALL #7 — THE ACCOUNTING WAS THE BUG, NOT THE DATA
///
/// The first version of this guard charged
///
/// ```text
///     h_s + frac(Wdown) + format_max::<Fp8>() + log2(d_ff)
/// ```
///
/// and it BLOCKED THE L=16 HEADLINE at `25 + 17 + 9 + 13 = 64` against 62. It was
/// wrong twice over, in opposite directions, which is why it read plausible:
///
/// * it is not an upper bound at all — it adds one fp8 mantissa's headroom to a
///   product of TWO fp8 tensors, so a genuinely-wide configuration could sail
///   past it (the doc called itself a "tripwire" and deferred to
///   `scale::check_headroom` for the real answer);
/// * and it is nonetheless far too PESSIMISTIC on the only configuration that
///   matters, because `log2(d_ff)` charges all 8192 accumulated terms at the
///   outlier block's magnitude. Measured on the real checkpoint at the failing
///   shape (L=16-equivalent layer 1, seq 32): the guard read 64 and `mlp.out`
///   ACTUALLY needs **49 bits**, 13 inside the budget, and with the guard demoted
///   the same run PROVES AND VERIFIES.
///
/// # The second factor is a NEWTYPE, and that is a fail-closed requirement
///
/// `down_bits` is a plain `u32` that makes the guard weaker the smaller it is, so
/// it must not be a plain `u32` PARAMETER — a caller that passed `0` would
/// silently turn the bound into `row_l1_bits` and the guard into a formality.
/// [`DownMantissaBits`] therefore has no constructor that does not read the
/// weights: either [`DownMantissaBits::scan`] (the reference) or
/// [`DownMantissaBits::from_leaf`] (the same number, taken off the leaf-frac pass
/// the forward already runs over that tensor). The two are pinned equal by
/// `the_fused_down_reading_is_the_scan_it_replaces`.
///
/// # What it charges now, and why that IS an upper bound
///
/// Both factors are read as INTEGERS at the fracs `mlp.out`'s exponent is built
/// from — `h_op` at `h_s` ([`operand_reading`]) and `Wdown` at its leaf frac — and
/// then, for every output element,
///
/// ```text
///     |out[i,j]|·2^(h_s+frac(Wdown))  =  |Σ_k  ĥ[i,k]·Ŵ[k,j]|
///                                     <= (Σ_k |ĥ[i,k]|) · max|Ŵ|
///                                     <  2^row_l1_bits · 2^down_bits
/// ```
///
/// by the triangle inequality — so `row_l1_bits + down_bits` is a genuine bound on
/// the mantissa's BIT LENGTH, with no distributional assumption anywhere. The
/// accumulation term is gone because the L1 already contains it: a row of `d_ff`
/// terms all at the maximum gives back exactly `max_bits + log2(d_ff)`, and a real
/// row gives less. On the real checkpoint it reads **50 against a measured 49**.
///
/// So this is no longer an estimate that defers to a downstream authority. It is
/// FAIL-CLOSED in the strong direction: the guard being silent PROVES the
/// down-GEMM's decode cannot fail, and `scale::check_headroom` on the materialized
/// `out` becomes a redundant confirmation rather than the real check. The forward
/// asserts `measured <= bound` to keep that claim honest at every layer of every
/// run.
///
/// # It RETURNS the reading, and that is a profiling fix
///
/// The [`OperandReading`] is computed here UNCONDITIONALLY, so it is handed back
/// rather than recomputed: `cast_h_operand_guarded`'s `[OUT-BUDGET]` line used to
/// run a SECOND full `operand_reading` over the same 33 M-element buffer, and it
/// did so only under `ZKML_PROFILE` — i.e. the profiled run executed a pass the
/// unprofiled run did not. Returning the reading makes the diagnostic free, which
/// is strictly better than making it optional.
pub fn guard_operand_spread(
    edge: &OperandEdge,
    down: DownMantissaBits,
    down_frac: u32,
    d_ff: usize,
) -> (u32, OperandReading) {
    let op = {
        let _g = crate::profile::scope("wit.opedge.rowl1");
        match crate::gpu1to1_hook!(A8, "a8.opedge", crate::gpu1to1::a8::hook_opedge(
            &edge.h_q, &edge.block_fracs, edge.block, edge.h_op_frac, edge.h_s, d_ff)) {
            Some(r) => r,
            None => operand_reading(
            &edge.h_q,
            &edge.block_fracs,
            edge.block,
            edge.h_op_frac,
            edge.h_s,
            d_ff,
        ),
        }
    };
    let down_bits = down.get();
    let implied = op.row_l1_bits + down_bits;
    if implied > crate::scale::MANTISSA_BITS {
        let lo = edge.block_fracs.iter().copied().min().unwrap_or(0);
        let hi = edge.block_fracs.iter().copied().max().unwrap_or(0);
        panic!(
            "{H_SITE}: the BLOCK SPREAD is {} and that does not fit. tensor_frac {} over \
             {} blocks of {} with block_frac {lo}..{hi}; h_s = {} (spread + fp8 alphabet), \
             so the operand's widest element is {} bits and its widest CONTRACTED ROW sums \
             to {} bits, which against Wdown's widest {down_bits} bits (frac {down_frac}, \
             d_ff {d_ff}) puts mlp.out at up to {} + {down_bits} = {implied} mantissa bits \
             against a {}-bit budget.\n\
             This is a TRUE upper bound (triangle inequality on the row L1), so it cannot \
             be argued away by the data: the down-GEMM's cast reveal WILL fail to decode.\n\
             The spread is a pure function of the ACTIVATION's dynamic range — no protocol \
             constant bounds it, so do NOT raise MANTISSA_BITS (63 and 64 are vacuous over \
             Goldilocks). A SMALLER scale::OPERAND_BLOCK is NOT a lever: measured on the \
             box at 128/64/32/16 it makes the spread WORSE (16 -> 18) and never moves the \
             budget line. The live levers are an integer-mantissa/public-exponent operand \
             (the dyadic-representation wall's fix), or SPLITTING the down-GEMM's \
             contraction into shards so each shard's row L1 is paid separately.",
            edge.spread(),
            edge.h_op_frac,
            edge.block_fracs.len(),
            edge.block,
            edge.h_s,
            op.max_bits,
            op.row_l1_bits,
            op.row_l1_bits,
            crate::scale::MANTISSA_BITS,
        );
    }
    (implied, op)
}

// **MOVED to `zkml_reduction::resident::mlp::sound`** — `out_cast_fracs` is read
// by `resident::layer_sound`'s verifier to rebuild the escape-hatch cast's two
// fracs, so it crossed with it.
pub use zkml_reduction::resident::mlp::sound::out_cast_fracs;

/// The tag the MLP half's INPUT operand edge (wall #5b) reports under, so a
/// `[FRACBUF]` line, an `[OPERAND-EDGE]` counter line and a budget panic all name
/// the same buffer.
pub const NORMED_SITE: &str = "mlp normed (rmsnorm) [operand edge]";

/// **THE INPUT OPERAND EDGE** — everything the `normed → fp8` cast produces.
/// The twin of [`OperandEdge`] at the other end of the MLP half; a distinct type
/// because its four exponents must not be confusable with `h`'s four
/// (`fix-one-grep-for-siblings`).
#[derive(Clone)]
pub struct NormedEdge {
    /// The resident fp8 operand — the gate/up GEMMs' left factor.
    pub op: DeviceResident<B>,
    /// Its quantized values: the cast reveal's TARGETS.
    pub q: Vec<Fp8>,
    /// The WIDE `normed`'s own exponent. Unlike `h`'s, this is not a TIGHTENED
    /// analytic but an EXACT equality — `normed = xc · rf` is a product of two
    /// exact dyadics, so `scale::rowscale(frac(xc), frac(rf))` is the answer and
    /// `validate_exponents` checks it as one (no bound, no maximal-tightening
    /// statistic, nothing left to net (3)).
    pub frac: u32,
    /// **THE PER-TENSOR SCALE** (§2.2): the frac the TARGETS are stated at, so
    /// `op` denotes `normed · 2^(frac − op_frac)`. Verifier-recomputed by
    /// EQUALITY off the reveal's widest magnitude ([`crate::scale::operand_frac`]).
    pub op_frac: u32,
    /// The fp8 FORMAT frac of the targets — the operand's grid, and the term the
    /// `gate`/`up` exponents are `mul`'d from.
    pub s: u32,
    pub stats: OperandEdgeStats,
}

impl NormedEdge {
    /// The signed scale exponent `σ = frac − op_frac`: `op ≈ normed · 2^σ`.
    pub fn scale_shift(&self) -> i64 {
        self.frac as i64 - self.op_frac as i64
    }
}

/// **THE INPUT OPERAND-EDGE CAST** (wall #5b): put the gate/up GEMMs' left
/// operand on the fp8 grid, with a per-tensor scale, exactly as
/// [`cast_h_operand`] does for the down GEMM's.
///
/// `frac` is the EXACT exponent of `normed` (`rowscale(xc, rf)`), not an analytic
/// bound — see [`NormedEdge::frac`]. The budget is still measured and reported
/// (`check_headroom`), because a `normed` that does not fit 62 bits is an
/// upstream fault and this is where it is legible.
///
/// # Where the scale goes
///
/// `σ = frac − op_frac` rides into BOTH GEMMs. The `up` branch carries it
/// through the hadamard into `h` and out at the escape-hatch cast
/// ([`MlpHalfWitness::operand_shift`]). The `gate` branch CANNOT: SiLU is
/// nonlinear, so the scale is paid back at the lookup instead, by indexing the
/// public table with the descaled value ([`silu_spec_of`]'s `gate_shift`). Those
/// are the only two consumers, and each pays once.
pub fn cast_normed_operand(
    p: &mut GpuPipeline,
    normed: &DeviceResident<B>,
    frac: crate::scale::Frac,
) -> NormedEdge {
    let host = p.materialize(normed);
    crate::scale::trace_buffer(NORMED_SITE, &host);
    crate::scale::trace_magnitude(NORMED_SITE, &host, frac);
    crate::scale::check_headroom(
        NORMED_SITE,
        crate::scale::required_mantissa_bits(&host, frac),
    );
    let max_mag = crate::scale::max_magnitude_at(&host, frac);
    let op_frac = crate::scale::operand_frac::<Fp8>(max_mag);
    let (op, q) = p.cast_resident_scaled::<Fp8>(normed, frac.get(), op_frac);
    // The alphabet frac AS THE LEDGER WILL READ IT (`faithful_inference`'s
    // `ledger_operand_frac`): on the committed B3 arm (issue #123) the proof
    // carries no targets, so both sides take the format's finest grid.
    let s = if zkml_reduction::resident::mlp::sound::committed_normed_arm() {
        zkml_reduction::resident::model::sound::committed_alphabet_frac().get()
    } else {
        crate::scale::quantized_frac(&q).get()
    };
    let stats = operand_edge_stats(&host, frac.get(), op_frac, &q);
    if crate::runtime::flag("ZKML_PROFILE") || crate::runtime::flag("ZKML_FRAC_TRACE") {
        eprintln!(
            "[OPERAND-EDGE] {NORMED_SITE}: normed_frac {} -> op_frac {op_frac} \
             (scale 2^{}) | normed_s {s} | {stats}",
            frac.get(),
            frac.get() as i64 - op_frac as i64,
        );
    }
    NormedEdge { op, q, frac: frac.get(), op_frac, s, stats }
}

/// The WF hedge scan: `(h_frac, h_op_frac, block_fracs)`, or `None` for the pin body.
#[cfg(feature = "cuda_kernels")]
fn wf_hedge(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
    block: usize,
    declared: bool,
) -> Option<(u32, u32, Vec<u32>)> {
    crate::gpu1to1_hook!(Wf, "wf.hedge", crate::gpu1to1::wf::hook_hedge(p, h, analytic, block, declared))
        .map(|t| (t.h_frac, t.h_op_frac, t.block_fracs))
}

#[cfg(not(feature = "cuda_kernels"))]
fn wf_hedge(
    _p: &mut GpuPipeline,
    _h: &DeviceResident<B>,
    _analytic: crate::scale::Frac,
    _block: usize,
    _declared: bool,
) -> Option<(u32, u32, Vec<u32>)> {
    None
}

/// Returns the resident fp8 operand and the three exponents that describe it —
/// see [`OperandEdge`].
///
/// # THE PER-TENSOR SCALE (`CODESIGN_ARCHITECTURE.md` §2.2)
///
/// This cast used to quantize `h` onto fp8's ABSOLUTE grid: it declared one frac
/// and used it both to decode the wide field elements and to state the targets,
/// so where the buffer landed in the format was whatever the dataflow's absolute
/// exponent happened to give. Measured on the real Llama-3.2-1B shape
/// (2048/8192): `h` tops out at `2^1.7` against fp8's `2^8.9`, **13.09 % of the
/// nonzero elements flushed to ZERO**, 0 % saturated — seven binades unused, and
/// a flushed operand is not an approximation of the forward but a different
/// forward, proven correctly. Every other fp8 tensor in the tree is per-tensor
/// scaled (`llama_loader::layer_scales`, `llama_loader.rs:101,272-290`); this
/// was the one that was not, and §2.2 specifies "fp8 + per-block scales" for
/// activations.
///
/// The two jobs are now split: the reveal's magnitudes are stated at `h_frac`
/// (the dataflow's answer, unchanged) and the targets at
/// [`crate::scale::operand_frac`]'s `h_op_frac` (the maximal saturation-free
/// scale-up). `h_op` therefore denotes `h · 2^(h_frac − h_op_frac)`, and the
/// scale is paid back once, in `mlp.out`'s exponent ([`mlp_out_frac`]).
///
/// # WALL #6 — AND WHY ONE SCALE WAS STILL NOT ENOUGH
///
/// The per-tensor scale centres the buffer's TOP on the format. It cannot do
/// anything about a buffer whose top is more than e4m3's ~17 binades above its
/// body, and after the RT45 SiLU fix (real SiLU is ≈ the identity for large `x`,
/// where the old hash gather returned a bounded table entry) layer 1 of the real
/// Llama-3.2-1B checkpoint became exactly that buffer: **28.41 % of the nonzero
/// SwiGLU product flushed to ZERO**, 86 of 256 fp8 codes used, `h_frac 35 →
/// op_frac 40` (the scale pulling DOWN, i.e. one outlier over the format's max).
///
/// Measured counterfactuals on that buffer, at real width (seq 4 × d_ff 8192):
///
/// | granularity | layer 0 | layer 1 | layer 2 | layer 3 |
/// |---|---|---|---|---|
/// | per-tensor  | 1.81 % | **28.41 %** | 0.11 % | 0.02 % |
/// | per-row     | 0.80 % | 13.30 % | 0.04 % | 0.02 % |
/// | per-512     | 0.11 % | 0.93 % | 0.01 % | 0.01 % |
/// | **per-128** | **0.03 %** | **0.25 %** | **0.01 %** | **0.01 %** |
///
/// Per-ROW — the granularity whose scale factors cleanly out of the down-GEMM's
/// contraction — does not clear 1 %. Per-128 does, and 128 is also the real
/// pipeline's convention (DeepSeek-style; §2.2 says "fp8 + per-block scales" for
/// activations). So the edge is PER-BLOCK, and the block scales are paid back AT
/// THE OPERAND ([`crate::cast::blocked_operand_field`]) because they run along the
/// contracted axis and cannot ride out to the escape-hatch cast.
///
/// **The distinction from the rejected per-block EXPONENT.** Per-block exponents
/// were ruled out for the 62-bit mantissa budget, where the claim was that a wide
/// accumulator's magnitudes cluster by block — they do not, and that ruling
/// stands. This is the other question: not how many bits a shared frac costs, but
/// where a group of values lands inside a 17-binade FORMAT. The table above is
/// the evidence that the outliers do cluster in that sense. See
/// [`crate::scale::block_operand_fracs`].
///
/// `analytic` is the caller's own analytic frac for `h` — `hadamard(frac(silu
/// table), frac(up))` — from PUBLIC leaf exponents, never a scan.
/// [`crate::scale::guard_budget`] tightens it to the buffer's true shared
/// exponent and refuses (with the full `scale` diagnosis) anything over the
/// 62-bit mantissa budget, so an over-budget `h` is blamed HERE rather than three
/// frames later inside `cast_resident`.
pub fn cast_h_operand(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
) -> OperandEdge {
    // THE DIAGNOSTIC SWITCH: the edge statistics below need the host copy and
    // the trace prints need it too; the twin scan below needs neither.
    let want_stats = cfg!(test) || crate::runtime::flag("ZKML_FRAC_TRACE");
    let block = crate::scale::operand_block(h.len());
    let twin = if want_stats { None } else { wf_hedge(p, h, analytic, block, zkml_reduction::skel::h_analytic_on()) };
    let (h_host, h_frac, h_op_frac, block_fracs) = match twin {
        Some((h_frac, h_op_frac, block_fracs)) => (Vec::new(), h_frac, h_op_frac, block_fracs),
        None => {
            let h_host = p.materialize(h);
            crate::scale::trace_buffer(H_SITE, &h_host);
            crate::scale::trace_magnitude(H_SITE, &h_host, analytic);
            let h_frac = crate::scale::guard_budget(H_SITE, &h_host, analytic)
                .unwrap_or_else(|e| {
                    panic!(
                        "{e} — the SwiGLU product at its ANALYTIC frac {}: the exponent chain \
                         silu(table) ⊙ up(normed·Wup) is wrong upstream",
                        analytic.get()
                    )
                })
                .get();
            // Option (c) declares the analytic frac (rule L6'), not the tight one.
            let h_frac = if zkml_reduction::skel::h_analytic_on() { analytic.get() } else { h_frac };
            // THE SCALE. Deterministic from the buffer's widest integer magnitude at its
            // own frac — the same quantity the verifier recomputes off the cast reveal.
            // The magnitudes the reveal will carry — the ONE quantity both the per-tensor
            // scale and every per-block scale is a function of, so prover and verifier
            // derive all of them from the same integers.
            let mags: Vec<u64> = {
                use rayon::prelude::*;
                // The pow2 lookup is an atomic registry walk: hoisted out of the map.
                let p2 = crate::wide::pow2::<B>(h_frac as i32);
                h_host
                    .par_iter()
                    .with_min_len(1 << 14)
                    .map(|&v| {
                        let d = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64);
                        if zkml_reduction::skel::h_analytic_on() {
                            d.expect("mlp.h decodes at the analytic frac in 64 bits").1
                        } else {
                            d.map_or(0, |(_, m)| m)
                        }
                    })
                    .collect()
            };
            let h_op_frac = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap_or(0));
            // WALL #6 — THE PER-BLOCK SCALES.
            let block_fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, block);
            (h_host, h_frac, h_op_frac, block_fracs)
        }
    };
    let (h_op, h_q) = p.cast_resident_blocked::<Fp8>(h, h_frac, &block_fracs, block, h_op_frac);
    // THE OPERAND'S OWN FRAC — read off the TARGETS on the reveal arm, and off the
    // FORMAT on the committed one, because that arm publishes no targets to read.
    // `committed_blocked_operand_frac` is `revealed_frac`'s committed twin with the
    // public per-block residual added; it is an upper bound on this number, which
    // spends mantissa bits at `mlp.out` and changes no value. Its doc carries the
    // measurement and the reason no affordable witness reaches the exact number.
    let n_vars = h.len().trailing_zeros() as usize;
    let h_s = if zkml_reduction::skel::silu_swap_on()
        || zkml_reduction::resident::mlp::sound::committed_h_arm(n_vars, h_op_frac)
    {
        zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&block_fracs, h_op_frac)
    } else {
        crate::cast::blocked_operand_frac::<Fp8>(&h_q, &block_fracs, block, h_op_frac)
    };
    // The two edge statistics are diagnostics: nothing in the proof reads them.
    // Two serial passes over 33 M elements (about 4 s per forward) run only for
    // a test or a trace.
    let stats = if want_stats {
        operand_edge_stats_blocked(&h_host, h_frac, &block_fracs, block, &h_q)
    } else {
        OperandEdgeStats::default()
    };
    // The counterfactual, on the SAME buffer: what one tensor-wide scale would
    // have flushed. It is the number wall #6 exists to move.
    let per_tensor_stats = if want_stats {
        let q1 = crate::cast::cast_values_scaled_checked::<B, Fp8>(&h_host, h_frac, h_op_frac)
            .expect("the per-tensor counterfactual decodes the same buffer the blocked cast did");
        operand_edge_stats(&h_host, h_frac, h_op_frac, &q1)
    } else {
        OperandEdgeStats::default()
    };
    let lo = block_fracs.iter().copied().min().unwrap_or(0);
    let hi = block_fracs.iter().copied().max().unwrap_or(0);
    if want_stats {
        // THE GPU-SIDE PRICE — the operand's widest magnitude, which sets the
        // down-GEMM's balanced-limb count — is NOT read here.
        //
        // It used to be: a flag-gated `operand_reading` over the whole 33 M-element
        // target buffer, so the profiled run executed a serial pass the unprofiled
        // run did not. `guard_operand_spread` computes that same reading
        // UNCONDITIONALLY one frame up, so `cast_h_operand_guarded` now reports the
        // bit width and the limb count off ITS copy, on the `[OUT-BUDGET]` line,
        // for free. The unguarded callers (the training forward, the cast-only
        // unit gates) keep the scale/spread/flush half of the report, which is all
        // that is derivable without a pass.
        eprintln!(
            "[OPERAND-EDGE] {H_SITE}: h_frac {h_frac} -> h_op_frac {h_op_frac} \
             (scale 2^{}) | block {block} x{} block_frac {lo}..{hi} (SPREAD {}) | h_s {h_s} \
             | {stats}",
            h_frac as i64 - h_op_frac as i64,
            block_fracs.len(),
            h_op_frac.saturating_sub(lo),
        );
        eprintln!(
            "[OPERAND-EDGE] {H_SITE}: per-TENSOR counterfactual (wall #6 before): \
             flushed {} ({:.2}%) codes {}/256",
            per_tensor_stats.flushed,
            100.0 * per_tensor_stats.flush_rate(),
            per_tensor_stats.codes,
        );
    }
    OperandEdge {
        h_op,
        h_q,
        h_frac,
        h_s,
        h_op_frac,
        block_fracs,
        block,
        stats,
        per_tensor_stats,
        out_bound_bits: None,
    }
}

/// [`cast_h_operand`] plus the [`guard_operand_spread`] budget check, which needs
/// what the edge itself does not carry: the down projection's widest integer
/// mantissa ([`DownMantissaBits`], read at that tensor's own leaf frac) and
/// `d_ff`. The forward calls this; the unit gates that only exercise the cast call
/// [`cast_h_operand`] directly and get [`OperandEdge::out_bound_bits`] `None`.
///
/// It takes the READING rather than the weight slice so the forward can hand over
/// the one it already has from `scale::leaf_frac_and_mantissa_bits` — the same
/// pass that gave it `down_frac` — instead of paying a second 16.7 M-element scan
/// per layer. See [`DownMantissaBits::from_leaf`].
pub fn cast_h_operand_guarded(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
    down: DownMantissaBits,
    down_frac: u32,
    d_ff: usize,
) -> OperandEdge {
    let mut edge = cast_h_operand(p, h, analytic);
    // THE ONE READING. The guard computes it unconditionally; the diagnostic below
    // reuses it rather than paying a second 33 M-element pass under `ZKML_PROFILE`.
    let (bound, op) = guard_operand_spread(&edge, down, down_frac, d_ff);
    if crate::runtime::flag("ZKML_PROFILE") || crate::runtime::flag("ZKML_FRAC_TRACE") {
        let limbs = crate::ozaki_grad::balanced_limb_count_exact(op.max_mag);
        eprintln!(
            "[OUT-BUDGET] {H_SITE}: operand {} bits = {limbs} int8 limbs | row-L1 {} bits \
             (d_ff {d_ff}) + Wdown {} bits (frac {down_frac}) = mlp.out <= {bound} of {} — \
             the forward asserts the MEASURED width against this",
            op.max_bits,
            op.row_l1_bits,
            bound - op.row_l1_bits,
            crate::scale::MANTISSA_BITS,
        );
    }
    edge.out_bound_bits = Some(bound);
    edge
}

/// The operand-edge FIELD IMAGE from a caller-supplied `h_frac` — the shape the
/// two host REFERENCE forwards need.
///
/// # This function does NOT call the production cast, and that is the point
///
/// It used to end in [`crate::cast::cast_values_blocked_checked`] +
/// [`crate::cast::blocked_operand_field`] — the exact two calls
/// `GpuPipeline::cast_resident_blocked` makes on the PROVER side. A "reference"
/// that shares the code under test compares a value with itself: mutating
/// `blocked_operand_field` (drop the `2^-d` re-embed) moved the prover and the
/// reference by the same amount and every `logits == logits_ref` gate stayed
/// green. So the quantize-and-re-embed is WRITTEN OUT here. What stays shared is
/// the FORMAT layer only — `decompose_exact_dyadic` (read a field element as an
/// integer mantissa) and `Fp8::quantize_dyadic` (round onto the alphabet) — which
/// is a definition, not an algorithm, and which every path in the repo including
/// the verifier must agree on by construction. The wall-#6 SCALE ALGEBRA (which
/// block frac each element is quantized at, and which residual it is re-embedded
/// by) is the thing under test, and it is now derived twice.
///
/// # Why the image does not depend on the caller's `h_frac`
///
/// The references derive `h_frac` by SCANNING (`field_finest_frac` / `ref_frac`),
/// where the prover derives it analytically and tightens; the two mechanisms may
/// disagree by some `δ >= 0`, and the images must still agree bit-for-bit.
///
/// **The reason is NOT "every block's `operand_frac` moves by `δ`" — that claim
/// is FALSE**, and `rt6_a_self_consistent_wrong_residual_rejects_at_the_operand_
/// mle` exhibits a counterexample: [`crate::scale::operand_frac`] is floored at
/// zero, so a QUIET block whose widest magnitude already fits under fp8's max sits
/// on that floor and does not move at all when the declared frac coarsens. (This
/// is the `cancellation-is-not-safety` shape: the conclusion held, the stated
/// mechanism did not, and the difference is where the exception lives.)
///
/// The true reason is that **the block frac CANCELS**. Write `v_i = |h_i|·2^(h_frac
/// − g_b)` for the value block `b`'s cast actually rounds, `g_b` its block frac and
/// `F` the tensor frac. Element `i` of the image is
///
/// ```text
///     round_fp8(v_i) · 2^-(F − g_b)
/// ```
///
/// Shift `h_frac` by `δ`. The block frac moves by some `δ_b ∈ [0, δ]` (`δ_b < δ`
/// exactly in the clamped case above), the tensor frac by `δ_F ∈ [0, δ]`. The
/// rounded value becomes `round_fp8(v_i·2^(δ−δ_b))` and the residual exponent
/// `F − g_b + (δ_F − δ_b)`, so the image is
///
/// ```text
///     round_fp8(v_i·2^(δ−δ_b)) · 2^-(δ_F − δ_b) · 2^-(F − g_b)
/// ```
///
/// and `δ_b` drops out of the product entirely — whatever the floor did to it.
/// What is left needs exactly two things:
///
/// * **`δ_F = δ`: the TENSOR frac must be `δ`-equivariant.** It is, iff the tensor
///   is off the same floor, i.e. its widest magnitude exceeds fp8's `max_dyadic`.
///   **On the floor the invariance genuinely FAILS** — the probe's closing
///   assertion is an all-quiet buffer whose images at `δ = 0` and `δ = 3`
///   DISAGREE. Every real `h` is far off that floor (`h_op_frac` is 34 on the
///   realistic fixture, 16–40 on the checkpoint), which is why the two forwards
///   agree in practice; but the guarantee is a LOUD-REGIME guarantee and nothing
///   in the type system says so.
/// * **`round_fp8(v·2^k) = round_fp8(v)·2^k` on the values that survive.** fp8's
///   dyadic rounding is power-of-two equivariant in its interior; `operand_frac`
///   buys the TOP end by construction (no block can saturate), and the BOTTOM end
///   is the flush-to-zero band, where a `δ_b`-clamped block's `2^(δ−δ_b)` can
///   rescue a value that flushed at `δ = 0`. Same loud/quiet split, same reason.
pub fn reference_operand_edge_field(h: &[B], h_frac: u32) -> Vec<B> {
    let mags: Vec<u64> = h
        .iter()
        .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, h_frac, 64).map_or(0, |(_, m)| m))
        .collect();
    let tensor_frac = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap_or(0));
    let block = crate::scale::operand_block(h.len());
    let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, block);
    // THE INDEPENDENT RE-DERIVATION (see above): quantize at this element's own
    // block frac, re-embed by this element's own residual `tensor_frac − block
    // frac`. Deliberately not `cast::cast_values_blocked_checked` +
    // `cast::blocked_operand_field`, which is what the prover runs.
    h.iter()
        .enumerate()
        .map(|(i, &v)| {
            let g = fracs[i / block];
            let (sign, mag) =
                crate::wide::decompose_exact_dyadic::<B>(v, h_frac, crate::scale::MANTISSA_BITS)
                    .expect("reference: the SwiGLU product decodes at its scanned frac");
            let q = Fp8::quantize_dyadic(sign, mag, -(g as i32));
            q.to_field::<B>() * crate::wide::pow2::<B>(-(tensor_frac as i32 - g as i32))
        })
        .collect()
}

/// Run the MLP half forward RESIDENT with faithful lookup semantics, returning
/// the witness the reduction consumes. `x2` is the resident block input (exact
/// dyadic at `x2_frac`); `rf` is the public per-row RMSNorm scalar.
#[allow(clippy::too_many_arguments)]
pub fn mlp_half_forward_sound(
    p: &mut GpuPipeline,
    x2: &DeviceResident<B>,
    x2_frac: u32,
    rf: &[B],
    w: &MlpHalfWeights<'_>,
    dims: MlpHalfDims,
    silu_out: &dyn Fn(B) -> B,
) -> MlpHalfWitness {
    mlp_half_forward_sound_virtual(
        p,
        x2,
        x2_frac,
        rf,
        &MlpHalfWeightsVirtual { gate: &w.gate.dev, up: &w.up.dev, down: &w.down.dev },
        dims,
        silu_out,
    )
}

/// [`mlp_half_forward_sound`] against VIRTUAL (uncommitted) weights — the shape
/// the TRAINING path needs, where the only committed weight object is the fp32
/// master and the fp8 shadow this multiplies by is discharged by the fused tie
/// (`TRAINING_SOUNDNESS_PLAN.md` §4.1). Bit-identical to the committed-weights
/// entry point above, which now delegates here.
#[allow(clippy::too_many_arguments)]
pub fn mlp_half_forward_sound_virtual(
    p: &mut GpuPipeline,
    x2: &DeviceResident<B>,
    x2_frac: u32,
    rf: &[B],
    w: &MlpHalfWeightsVirtual<'_>,
    dims: MlpHalfDims,
    silu_out: &dyn Fn(B) -> B,
) -> MlpHalfWitness {
    let (s, dm, dff) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
    assert_eq!(x2.len(), s * dm, "x2 shape");
    assert_eq!(rf.len(), s, "one rsqrt scalar per row");
    assert_eq!(w.gate.len(), dm * dff, "Wgate shape (dm × dff)");
    assert_eq!(w.up.len(), dm * dff, "Wup shape (dm × dff)");
    assert_eq!(w.down.len(), dff * dm, "Wdown shape (dff × dm)");

    let (xc, xc_q) = p.cast_resident::<Bf16>(x2, x2_frac);
    let normed = p.rmsnorm_resident(&xc, rf, s, dm);
    let gate = p.witness_gemm(&normed, w.gate, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let up = p.witness_gemm(&normed, w.up, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    // Faithful SiLU lookup: the PUBLIC table is the sorted-unique gate values →
    // their bf16 SiLU outputs (the host faithful MLP's construction), so the
    // gather is a real table lookup a lookup argument can bind.
    // LAZY-safe: `gate` is a device-only witness buffer under the lazy policy, so
    // read it once through the pipeline rather than through `host_view`.
    let gate_h = p.materialize(&gate);
    // `normed` is this forward's GEMM operand (no input edge here), so BOTH the
    // `h` analytic below and the gate's own exponent hang off `rowscale(xc, rf)`.
    let normed_frac = {
        use crate::scale::{leaf_frac, rowscale};
        rowscale(
            crate::scale::quantized_frac(&xc_q),
            leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf"),
        )
    };
    // The exponent the SiLU lookup bins the gate at — see `MlpHalfWitness::gate_frac`.
    // Hoisted above the gather because the committed arm's binning needs it.
    let gate_frac = {
        let gate_host = p.materialize(w.gate);
        let s_gate = crate::scale::leaf_frac(&gate_host).expect("Wgate is a bounded dyadic leaf");
        crate::scale::mul(normed_frac, s_gate).get()
    };
    // THE COMMITTED MLP-LOOKUP DISCHARGE (`committed_mlp_lookup_on`): the 256-row
    // DERIVED table in place of the witness's own pre-activations. `gate_shift` is
    // ZERO on this forward — the training twin runs with the input operand edge
    // off (`normed_edge: None` below) — so the abscissae are the fp8 alphabet
    // itself. The gathered `silu` is bit-identical either way; what moves is which
    // row the perm names.
    let (table, perm) = if committed_mlp_lookup_on() {
        let tbl = public_gate_table(silu_out, 0)
            .expect("the public gate table is derivable at gate_shift = 0");
        let gq: Vec<B> = gate_h
            .iter()
            .map(|&v| {
                <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(silu_index(
                    v, gate_frac, 0,
                )))
            })
            .collect();
        let pm = crate::lookup::table_perm(&gq, &tbl);
        (tbl, pm)
    } else {
        let tbl = silu_table_for(&gate_h, silu_out);
        let pm = crate::lookup::table_perm(&gate_h, &tbl);
        (tbl, pm)
    };
    let table_dev = p.upload_base(&table.outputs);
    let silu = p.gather_resident(&table_dev, &perm);

    let h = p.hadamard_resident(&silu, &up);

    // THE OPERAND EDGE (CODESIGN §2.1). `h` stays the value of record above; the
    // fp8 copy below is the down-GEMM's operand and nothing else.
    //
    // The analytic frac of `h`, from PUBLIC leaves, mirroring the chain
    // `resident::model::faithful_inference::mlp_block_forward_resident` computes:
    //   xc(format) → normed(·rf) → up(·Wup) → h(⊙silu).
    // `Wup` here is a device handle rather than an `&[Fp8]`, so its leaf exponent
    // is read off the FIELD embedding by the mantissa-minimising `leaf_frac` —
    // the same reading the production forward's `leaf()` closure makes.
    let up_host = p.materialize(w.up);
    let analytic = {
        use crate::scale::{gather, hadamard, leaf_frac, mul, Frac};
        let s_up = leaf_frac(&up_host).expect("Wup is a bounded dyadic leaf");
        let silu_frac =
            gather(leaf_frac(&table.outputs).expect("SiLU table is a bounded dyadic leaf"));
        hadamard(silu_frac, mul(normed_frac, Frac(s_up.get())))
    };
    let edge = cast_h_operand(p, &h, analytic);
    let OperandEdge { h_op, h_q, h_frac, h_op_frac, h_s, block: h_op_block, .. } = edge;

    let out = p.witness_gemm(&h_op, w.down, dims.n_s_vars, dims.n_ff_vars, dims.n_model_vars);
    MlpHalfWitness {
        xc, xc_q, xc_frac: x2_frac, normed,
        // WALL #5b, NOT YET HERE. This is the TRAINING twin's forward, whose
        // backward contracts the wide `normed` for `grad_Wgate`/`grad_Wup`
        // (`mlp_half_backward_sound`'s `normed_t`) and whose spine joins
        // `extras.normed` on that buffer. Turning the input edge on here without
        // moving those contractions to `normed_op` would prove a weight gradient
        // of a forward this module does not run — the exact defect the `h_op`
        // edge documents. The convergence is that same treatment, mechanically:
        // transpose `gemm_operand()`, export the operand claim from
        // `MlpBwdAdjointClaims`, join it in the forward half.
        normed_edge: None,
        gate, gate_frac, up, silu, h, h_op, h_q, h_frac, h_op_frac, h_op_block, h_s, out,
        table,
    }
}

/// The public lookup table a gather ALREADY realized, derived from the witness:
/// sorted-unique `gate` values paired with the `silu` value the forward produced
/// for them. This is the same construction the host faithful MLP uses
/// (`stark::mlp::faithful_ext::forward` builds its table from the witness's own
/// sorted-unique gate values), so a forward whose gather is any deterministic
/// function of `gate` yields a well-defined public table that
/// [`crate::resident::reduce::lookup_reduce`] binds — no forward change needed.
///
/// Panics if the forward's gather was NOT a function of `gate` (two equal gate
/// values mapped to different outputs), which would make the lookup statement
/// false; that is a real soundness check, not a convenience assert.
pub fn table_from_witness(gate: &[B], silu: &[B]) -> Table<B> {
    use rayon::prelude::*;
    assert_eq!(gate.len(), silu.len(), "table_from_witness: shape");
    // PARALLEL AND UNSTABLE, both deliberately. At the reference shape this sorts
    // `s·d_ff` = 33 554 432 entries once per layer per forward pass. The sort key
    // is carried next to the index: an indirect comparator took two random loads
    // into a 268 MiB array and one Montgomery reduction per compare.
    //
    // Unstable is SAFE HERE, not a shortcut: the dedup below collapses equal gate
    // values, and both output columns are functions of the gate alone — `inputs`
    // is `gate[i]`, and `outputs` is asserted equal across the tie. So which
    // member of a tie survives cannot change either column. The six FS goldens are
    // the standing evidence that this is byte-neutral.
    let mut kv: Vec<(u64, usize)> = gate
        .par_iter()
        .with_min_len(1 << 14)
        .enumerate()
        .map(|(i, g)| (g.into_bigint().0[0], i))
        .collect();
    kv.par_sort_unstable_by_key(|&(k, _)| k);
    kv.dedup_by(|a, b| {
        if a.0 == b.0 {
            assert_eq!(silu[a.1], silu[b.1], "gather is not a function of gate — not a table lookup");
            true
        } else {
            false
        }
    });
    Table {
        inputs: kv.par_iter().map(|&(_, i)| gate[i]).collect(),
        outputs: kv.par_iter().map(|&(_, i)| silu[i]).collect(),
    }
}

// ---------------------------------------------------------------------------
// THE SiLU LOOKUP: a MONOTONE QUANTIZATION onto the fp8 alphabet
// ---------------------------------------------------------------------------
//
// ## What this replaced, and why it was not SiLU (RT45)
//
// The index used to be `canonical(v·2^-σ) mod |table|` — the field element's
// canonical `u64` reduced mod the table length. A field element here IS the
// exact dyadic rational (`m·2^-f` embedded as `m·inv(2^f)`), so its canonical
// `u64` is `m·inv(2^f) mod p`: a value and its double land at UNRELATED
// residues. MEASURED on the real Llama-3.2-1B checkpoint: 36–39 % of pairs of
// consecutive POSITIVE pre-activations had a DECREASING output (SiLU is
// strictly increasing there), and the gather reached only 71–86 distinct
// outputs of 256. The lookup argument bound that gather perfectly, and
// `check_table_spec` confirmed the table implemented the spec — the spec was
// just a pseudo-random gather, not an activation. Every fidelity-flavoured
// measurement taken before this fix measured THAT model.
//
// ## The bins: the fp8 ALPHABET, not a uniform grid
//
// The index is now `rank(fp8(true pre-activation))`: quantize the descaled gate
// value to fp8 (round-to-nearest, the same integer quantizer every cast on this
// path uses — `Fp8::quantize_dyadic`) and take that fp8 value's VALUE-ORDERED
// rank. 256 bins, exactly the fp8 alphabet, and monotone by composition
// (round-to-nearest is monotone; `fp8_rank` is order-preserving by
// construction).
//
// Uniform bins over a fixed window were the alternative and are worse here:
//   * the input grid costs NOTHING in the exponent budget (only the table's
//     OUTPUTS are a class-1 leaf), so the bins should be as good as the format
//     allows rather than as coarse as a window forces;
//   * the OUTPUTS are fp8 (≈2^-4 relative), so an input grid finer than fp8
//     buys nothing measurable, while a uniform window's ABSOLUTE step is both
//     too coarse for small pre-activations and CLAMPS the large ones (the old
//     bench table's window was ±8; real gate pre-activations exceed it);
//   * fp8 bins clamp only past ±480, which a pre-activation does not reach.
//
// ## Verifier-checkable, content included
//
// [`silu_public_table`] RECOMPUTES the table from the mathematical definition
// (`silu_ref` at each bin's fp8 representative, quantized to the output
// format), so a verifier using [`silu_spec_public`] holds the prover to
// `fp8(silu(fp8(x)))` with no prover- or caller-supplied array anywhere in the
// statement. That closes the "the table is never checked to BE the function"
// hole for this table: a tampered entry makes the witness table miss the spec
// and `check_table_spec` rejects.

/// The public SiLU table for a gate activation: sorted-unique gate values mapped
/// through the public output map `silu_out`, matching the construction in
/// `stark::mlp::faithful_ext::forward` (sorted-unique inputs → their outputs).
///
/// `silu_out` is the public numeric spec — for a faithful block it is
/// `v -> bf16(silu(v·2^-frac))·2^frac'` at the block's known fracs (see
/// [`silu_ref`]). The lookup argument binds the gather to WHATEVER public table
/// is supplied; that the table implements the spec is the SEPARATE check the
/// verifier now makes on the public parameter
/// ([`crate::stark::attn::ext::check_table_spec`], threaded in as
/// [`verify_mlp_half_sound`]'s `silu_out`). This constructor is the PROVER's
/// helper: a gate that fed it the same closure it hands the verifier would be
/// comparing the code under test against itself.
pub fn silu_table_for(gate: &[B], silu_out: &dyn Fn(B) -> B) -> Table<B> {
    let mut idx: Vec<usize> = (0..gate.len()).collect();
    // Parallel and unstable for the same reason as `table_from_witness` above, and
    // sound for the same reason: the dedup collapses equal gate values and both
    // columns are functions of the gate alone (`outputs` is `silu_out(gate[i])`,
    // a pure function), so tie order cannot reach the result.
    rayon::slice::ParallelSliceMut::par_sort_unstable_by(&mut idx[..], |&a, &b| {
        gate[a].into_bigint().cmp(&gate[b].into_bigint())
    });
    idx.dedup_by(|&mut a, &mut b| gate[a] == gate[b]);
    Table {
        inputs: idx.iter().map(|&i| gate[i]).collect(),
        outputs: idx.iter().map(|&i| silu_out(gate[i])).collect(),
    }
}

/// **THE COMMITTED LOOKUP, PROVER SIDE** — the mirror of
/// [`verify_gate_logup`], absorb for absorb.
///
/// Everything expensive about version 2 is in these fifteen lines: a Ligero
/// commitment over the whole `silu` buffer, two openings of it, and a LogUp
/// instance over `2^n` folded elements against 255 folded rows. The commitment
/// is the ANCHOR — without it the LogUp is a multiset statement that cannot
/// discharge the incoming claim or emit a positional one — and it is priced
/// separately from the LogUp in `the_swaps_cost_both_arms_one_window`.
///
/// `gate_q(pt_b)` is evaluated directly rather than reconstructed from
/// `w(pt_b) − λ·silu(pt_b)`: the verifier does the reconstruction, and a prover
/// that computed the claim the verifier's way could not disagree with it even
/// when it should.
///
/// `hide` ([`MlpFwdExtras::hide_activations`], issue #99 D2): the anchor and
/// the LogUp's `h0`/`h1` commit zero-extended by `helper_pad_vars` with the
/// `K·T` pad, and each of their two openings carries a mask row.
#[allow(clippy::too_many_arguments)]
fn prove_gate_logup(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    gq_desc: &[B],
    n_vars: usize,
    silu_claim: &EvalClaim<E>,
    t: &mut Transcript,
    hide: bool,
) -> (EvalClaim<E>, GateLogupProof) {
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve as _};
    use zkml_reduction::committed_cast_logup::{helper_pad_vars, zero_extended};
    let silu_h = p.materialize(&wit.silu);
    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    // 1:1 port (A2c): the gate's device copies leave the mirror at return.
    #[cfg(feature = "cuda_kernels")]
    let _ms = crate::gpu1to1::a2c::scope_on("a2c.gate");
    let (silu_pr, silu_comm) = crate::profile::timed("mlplk.anchor_commit", || {
        let mut m = silu_h.clone();
        m.resize(1usize << (n_vars + e), B::from(0u64));
        let pad = zkml_reduction::hash_pcs::pad_len(n_vars + e, pcs.queries, hide);
        // H37b (1:1 port): the anchor commit on the device; same pad draw.
        if let Some(r) = crate::gpu1to1_hook!(
            A2c,
            "H37b:a2c.anchor",
            crate::gpu1to1::a2c::hook_anchor_commit(pcs, &mut m, n_vars + e, pad)
        ) {
            return r;
        }
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, n_vars + e, Some(pad))
    });
    pcs.absorb_commitment_root(&silu_comm, t);
    crate::cast::absorb_claims_ext(t, std::slice::from_ref(silu_claim));
    let (at_in, silu_at_in) = crate::profile::timed("mlplk.anchor_open", || {
        pcs.open_ext(&silu_pr, &zero_extended(&silu_claim.point, e), t)
    });
    debug_assert_eq!(at_in, silu_claim.value, "the anchor must discharge the incoming silu claim");
    let lambda = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    let folded_table = fold_gate_table(&wit.table, lambda);
    let w = fold_gate_witness(gq_desc, &silu_h, lambda);
    // `None` is the multiplicity probe refusing an OFF-TABLE pair — i.e. a
    // forward whose gather is not the public SiLU, caught before an instance
    // exists. It is a COMPLETENESS failure of a dishonest witness, so it panics
    // here rather than producing a proof nobody can verify.
    let (logup, pt_b) = crate::profile::timed("mlplk.logup", || {
        crate::committed_cast::prove_logup_virtual_ext_hiding(&w, &folded_table, pcs, t, hide)
            .expect("every (gate_q, silu) pair is a row of the derived table")
    });
    let (silu_at_b, silu_at_b_proof) = crate::profile::timed("mlplk.anchor_open", || {
        pcs.open_ext(&silu_pr, &zero_extended(&pt_b, e), t)
    });
    let value = crate::sumcheck_ext::eval_base_at_ext(gq_desc, &pt_b);
    let pt_b = pt_b;
    debug_assert_eq!(
        value,
        crate::sumcheck_ext::eval_ext_mle(&w, &pt_b) - lambda * silu_at_b,
        "the emitted gate_q claim must be what the verifier reconstructs"
    );
    (
        EvalClaim { point: pt_b.clone(), value },
        GateLogupProof { silu_comm, silu_at_in, silu_at_b, silu_at_b_proof, logup },
    )
}

/// The full-layer path's units (`skel` feature); the cast of option (c).
#[cfg(feature = "skel")]
pub(crate) use crate::skel::full as fullp;
#[cfg(not(feature = "skel"))]
pub(crate) mod fullp {
    use super::{EvalClaim, Transcript};
    pub fn p_cast(_: u8, _: u16, _: &EvalClaim<super::E>, _: &mut Transcript) -> EvalClaim<super::E> {
        unreachable!("ZKML_SKEL needs the skel feature")
    }
    pub fn p_fwd_view(_: zkml_reduction::skel::v4v::bwd_graph::View, _: &EvalClaim<super::E>) {}
}

/// The block data of `h` at `wit.h_frac`: each cell's `(sign, magnitude)`, the
/// per-block operand fracs (the `hfracs`) and 1 argmax exhibit per block.
#[allow(clippy::type_complexity)]
fn h_block_data(p: &mut GpuPipeline, wit: &MlpHalfWitness) -> (SecretVec<u64>, Vec<u32>, Vec<(u32, bool, u64)>) {
    use zkml_reduction::scale::{block_operand_fracs, MANTISSA_BITS};
    let block = wit.h_op_block;
    // Every host copy of h is zeroed on drop, also on a refusal (R-SC3).
    let h_host = SecretVec::new(p.materialize(&wit.h));
    let dec: SecretVec<(bool, u64)> = SecretVec::new(
        h_host
            .iter()
            .map(|v| {
                crate::wide::decompose_exact_dyadic::<B>(*v, wit.h_frac, MANTISSA_BITS)
                    .expect("the SwiGLU product decodes at its declared frac")
            })
            .collect(),
    );
    let mags = SecretVec::new(dec.iter().map(|&(_, m)| m).collect::<Vec<u64>>());
    let fracs = block_operand_fracs::<Fp8>(&mags, block);
    let exhibit: Vec<(u32, bool, u64)> = mags
        .chunks(block)
        .enumerate()
        .map(|(b, c)| {
            let j = c.iter().enumerate().max_by_key(|&(_, m)| *m).map(|(j, _)| j).unwrap_or(0);
            (j as u32, dec[b * block + j].0, c[j])
        })
        .collect();
    (mags, fracs, exhibit)
}

/// The `hfracs` of option (c), refused by name before any challenge (spec
/// 10.18 (c2)): `F` outside `[10, 53]`, then a block frac below 10.
pub fn option_c_hfracs(p: &mut GpuPipeline, wit: &MlpHalfWitness) -> Vec<u32> {
    let (_, fracs, _) = h_block_data(p, wit);
    let f = fracs.iter().copied().max().unwrap_or(0);
    assert!((10..=53).contains(&f), "mlp.h frac F outside [10, 53]");
    assert!(fracs.iter().all(|&x| x >= 10), "mlp.h block frac below 10");
    fracs
}

/// [`option_c_hfracs`] from the host cells `h` on the rayon workers (version-4
/// staging, `ZKML_V4STAGE`): the same fracs and the same refusals.
pub fn option_c_hfracs_of(h: &[B], h_frac: u32, block: usize) -> Vec<u32> {
    use rayon::prelude::*;
    use zkml_reduction::scale::{operand_frac, MANTISSA_BITS};
    let mags = SecretVec::new(
        h.par_iter()
            .map(|v| {
                crate::wide::decompose_exact_dyadic::<B>(*v, h_frac, MANTISSA_BITS)
                    .expect("the SwiGLU product decodes at its declared frac")
                    .1
            })
            .collect::<Vec<u64>>(),
    );
    let fracs: Vec<u32> = mags
        .par_chunks(block)
        .map(|c| operand_frac::<Fp8>(c.iter().copied().max().unwrap_or(0)))
        .collect();
    let f = fracs.iter().copied().max().unwrap_or(0);
    assert!((10..=53).contains(&f), "mlp.h frac F outside [10, 53]");
    assert!(fracs.iter().all(|&x| x >= 10), "mlp.h block frac below 10");
    fracs
}

/// **`mlp.h` AT STATEMENT VERSION 3: OPTION (c), PROVER SIDE** (spec 10.18).
///
/// The incoming claim on the operand `h_op` goes to the staged layer's `H`
/// unit (the exact cast over `h` itself at each block's own frac, no
/// pre-shift); its claim on `h` meets the block exhibits in the port's
/// batch-claims join. `down`, `up`, `odd` and the port cast are canonical stubs.
fn prove_option_c_h(
    p: &mut GpuPipeline,
    wit: &MlpHalfWitness,
    n_vars: usize,
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    let block = wit.h_op_block;
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let (_, fracs, exhibit) = h_block_data(p, wit);
    assert_eq!(wit.h_op_frac, fracs.iter().copied().max().unwrap_or(0), "the tensor frac IS the max block frac");
    let c6 = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, t);
    let mut claims = vec![c6];
    claims.extend(
        zkml_reduction::resident::mlp::sound::exhibit_claims(&exhibit, nr, nc, wit.h_frac)
            .expect("the exhibit is well formed by construction"),
    );
    let (fused, exhibit_join) = reduce::batch_claims(p, &wit.h, n_vars, &claims, t);
    (
        fused,
        reduce::CastReduceProof::<Fp8>::skipped(),
        HCommittedProof {
            fracs,
            exhibit,
            odd: (0, 0, false, 0),
            exhibit_join,
            down: reduce::RowscaleReduceProof::stub(),
            up: reduce::RowscaleReduceProof::stub(),
        },
    )
}

/// **`mlp.h` AT STATEMENT VERSION 4: FORM B1, PROVER SIDE** (spec 11.3 (e)).
///
/// The incoming claim on the operand `h_op` goes to the layer's `H` unit; its
/// claim on `h` is the only one (no block exhibits, no `hfracs`, no join).
fn prove_b1_h(
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    let c6 = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, t);
    (
        c6,
        reduce::CastReduceProof::<Fp8>::skipped(),
        HCommittedProof {
            fracs: Vec::new(),
            exhibit: Vec::new(),
            odd: (0, 0, false, 0),
            exhibit_join: reduce::BatchClaimsProof {
                sumcheck: crate::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                f_final: E::from(0u64),
                masked: None,
            },
            down: reduce::RowscaleReduceProof::stub(),
            up: reduce::RowscaleReduceProof::stub(),
        },
    )
}

/// **THE COMMITTED `mlp.h`, PROVER SIDE** — the mirror of
/// `verify_committed_h`, call for call.
///
/// The pre-shifted buffer `h' = h·2^(F - f_b)` is built here and nowhere else;
/// its magnitudes at `h_frac` are the reveal arm's own `mag << (F - f_b)`, which
/// is what makes ONE Design L instance at the scalar `F` decide every block
/// (`one_design_l_at_the_tensor_frac_decides_every_block`).
///
/// `ponytail:` the exhibit is one claim per BLOCK, fused with `batch_claims`, so
/// the fuse is `O(n/block)` claims — one at the gate fixture, `2^18` per tensor
/// at the reference shape. The upgrade is a single gamma-folded sum-check against
/// one public weight vector; it is the same statement and it is not built here
/// because nothing at fixture scale can measure the difference.
fn prove_committed_h(
    p: &mut GpuPipeline,
    wit: &MlpHalfWitness,
    n_vars: usize,
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    if zkml_reduction::skel::silu_swap_on() {
        return prove_b1_h(h_op_claim, t);
    }
    if zkml_reduction::skel::option_c_on() {
        return prove_option_c_h(p, wit, n_vars, h_op_claim, t);
    }
    // HCommittedProof.fracs are Secret at form B1: this arm would put them on the wire.
    assert!(
        !zkml_verifier::fasr_next::is_part_f(zkml_reduction::skel::stmt_version()),
        "skel mlp: hedge fracs in a masked statement (the committed-h arm with wire fracs is refused, P-PROOF-245, CC-37, T-E25-17)"
    );
    use zkml_reduction::scale::{block_operand_fracs, MANTISSA_BITS};
    let block = wit.h_op_block;
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let f = wit.h_op_frac;

    // The reveal arm's own decomposition, kept because it is what the block
    // fracs are a function of — this arm changes what is PUBLISHED, not what is
    // computed.
    let h_host = p.materialize(&wit.h);
    let dec: Vec<(bool, u64)> = h_host
        .iter()
        .map(|v| {
            crate::wide::decompose_exact_dyadic::<B>(*v, wit.h_frac, MANTISSA_BITS)
                .expect("the SwiGLU product decodes at its declared frac")
        })
        .collect();
    let mags: Vec<u64> = dec.iter().map(|&(_, m)| m).collect();
    let fracs = block_operand_fracs::<Fp8>(&mags, block);
    assert_eq!(f, fracs.iter().copied().max().unwrap_or(0), "the tensor frac IS the max block frac");

    // ONE element per block witnessing its frac's lower half: the block's own
    // argmax serves, and `operand_frac` of it IS the block frac by definition.
    let exhibit: Vec<(u32, bool, u64)> = mags
        .chunks(block)
        .enumerate()
        .map(|(b, c)| {
            let j = c.iter().enumerate().max_by_key(|&(_, m)| *m).map(|(j, _)| j).unwrap_or(0);
            // The SIGN is the element's own — the claim below is about `h` at
            // that index, so a borrowed sign would state the wrong number.
            (j as u32, dec[b * block + j].0, c[j])
        })
        .collect();

    // THE ODD WITNESS, for the exponent ledger's `mlp.h` row — see
    // `HCommittedProof::odd`. The FIRST odd magnitude in the buffer; the exhibit
    // above cannot serve, because its elements are argmaxes and a subset's
    // trailing-zero minimum can only OVER-state the tightening.
    //
    // The fallback is not a hole. `scale::guard_budget` declares
    // `analytic − min(tz, analytic)`, so an honest buffer with `h_frac != 0` has
    // an odd magnitude BY CONSTRUCTION — a buffer with none would fail
    // `check_tightened_tz` on the reveal arm too. What is left is the all-even
    // case, which forces `h_frac == 0`, and `check_tightened_tz` exempts a zero
    // declaration outright (0 is the coarsest declaration there is, so nothing
    // can hide below it). Index 0 is then a witness to a row that is not asking.
    let odd = {
        let i = mags.iter().position(|m| m & 1 == 1).unwrap_or(0);
        assert!(
            mags[i] & 1 == 1 || wit.h_frac == 0,
            "{H_SITE}: no odd magnitude at h_frac {} — `guard_budget` tightens until \
             one exists, so this buffer's declared frac is not `scale::tighten`'s \
             answer and the reveal arm's `mlp.h` row would refuse it too",
            wit.h_frac
        );
        ((i / block) as u32, (i % block) as u32, dec[i].0, mags[i])
    };

    let down_scale = zkml_reduction::resident::mlp::sound::block_shift_scales(&fracs, f, false)
        .expect("every block frac is at or below the tensor frac");
    let up_scale = zkml_reduction::resident::mlp::sound::block_shift_scales(&fracs, f, true)
        .expect("every block frac is at or below the tensor frac");

    // (1) the incoming operand claim, divided by the public per-block residual.
    let q_field: Vec<B> =
        wit.h_q.iter().map(|q| <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(*q)).collect();
    let q_dev = p.upload_base(&q_field);
    let (q_claim, down) = reduce::rowscale_reduce(p, &q_dev, &down_scale, nr, nc, h_op_claim, t);

    // (2) Design L at the single scalar `F`, over the pre-shifted buffer.
    let h_prime: Vec<B> = h_host.iter().enumerate().map(|(i, &v)| v * up_scale[i / block]).collect();
    let hp_dev = p.upload_base(&h_prime);
    let (hp_claim, cast) = reduce::cast_reduce_scaled::<Fp8>(
        reduce::CastSite::CommittedEligible,
        p, &hp_dev, &wit.h_q, nr, nc, wit.h_frac, f, &q_claim, t,
    );

    // (3) back to the wide `h`.
    let (h_claim, up) = reduce::rowscale_reduce(p, &wit.h, &up_scale, nr, nc, &hp_claim, t);

    // (4) the exhibit and the odd witness, tied to `h` at their own binary points.
    let mut claims = vec![h_claim];
    claims.extend(
        zkml_reduction::resident::mlp::sound::exhibit_claims(&exhibit, nr, nc, wit.h_frac)
            .expect("the exhibit is well formed by construction"),
    );
    claims.push(zkml_reduction::resident::mlp::sound::exhibit_claim_at(
        odd.0 as usize,
        odd.1,
        odd.2,
        odd.3,
        nr,
        nc,
        wit.h_frac,
    ));
    let (fused, exhibit_join) = reduce::batch_claims(p, &wit.h, n_vars, &claims, t);
    (fused, cast, HCommittedProof { fracs, exhibit, odd, exhibit_join, down, up })
}

/// Prove the MLP half: reduce `out_claim` to a claim on `x2`, against COMMITTED
/// weights and with no caller claims to fuse — the inference chain.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_half_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    w: &MlpHalfWeights<'_>,
    rf: &[B],
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    x2: &DeviceResident<B>,
    t: &mut Transcript,
) -> (EvalClaim<E>, MlpHalfProof) {
    let (c, pr) = prove_mlp_half_sound_general(
        p,
        pcs,
        wit,
        &MlpWeightSide::Committed(w),
        rf,
        x2_frac,
        dims,
        out_claim,
        x2,
        &MlpFwdExtras::default(),
        t,
    );
    (c.x2, pr)
}

/// [`prove_mlp_half_sound`] with the weight side and the caller's extra
/// activation claims as parameters — the shape the TRAINING composition needs.
///
/// With `MlpWeightSide::Committed` and empty extras this IS
/// [`prove_mlp_half_sound`], transcript-identical.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_half_sound_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    w: &MlpWeightSide<'_>,
    rf: &[B],
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    x2: &DeviceResident<B>,
    extras: &MlpFwdExtras<'_>,
    t: &mut Transcript,
) -> (MlpHalfFwdClaims, MlpHalfProof) {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    // out = h_op·Wdown  →  h_op-claim + Wdown-claim. The left operand is the fp8
    // OPERAND-EDGE copy (CODESIGN §2.1), not the wide `h`.
    let mut r_ph: Option<crate::nvtx::Range> = None;
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.down"));
    let (h_op_claim, wdown_claim, down) =
        reduce::matmul_reduce_v4(p, &wit.h_op, w.down_dev(), ns, nf, nm, out_claim, t, "down", None);
    let down_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("down", &wdown_claim.point, wdown_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (dv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.down.prover, &wdown_claim.point, t)
            });
            debug_assert_eq!(dv, wdown_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };

    // MEET the caller's `h_op` claims — the BACKWARD's `grad_Wdown` contraction.
    // This must happen HERE, on the operand side of the cast: the backward
    // contracted the fp8 operand, so its claim is about `h_op`, not about the wide
    // `h` the cast hands back below. See [`MlpFwdExtras::h_op`].
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.hop_join"));
    let (h_op_claim, h_op_join) =
        join_extra(p, &wit.h_op, ns + nf, h_op_claim, extras.h_op, t);

    // h_op = fp8(h)  →  a claim on the WIDE `h` (at the post-reveal point ρ).
    // THE OPERAND-EDGE TIE: from here up, every claim is about the wide value of
    // record, so the backward's non-GEMM consumers meet the same buffer.
    // PER-BLOCK SCALE (wall #6): the reveal's magnitudes are at `h_frac`, each fp8
    // target at its own block's `operand_frac`, and the incoming claim is about the
    // block-descaled operand. `cast_reduce_blocked` returns the claim on the WIDE
    // `h` directly — no unscale step, because the descale is in the operand.
    // THE COMMITTED ARM (`committed_mlp_h_on`) factors the same statement into
    // three calls that already ship — read `HCommittedProof` for why none of them
    // is new, and why Design L's own `|w| < T` buys the upper maximality half.
    // A KNOB THAT SAYS ON MUST BE ON. `committed_h_arm` is `committed_mlp_h_on()`
    // AND the cast discharge the arm is built on; taking the reveal branch while
    // the flag is set would be a silent downgrade of the kind `FLAGS.md` incident
    // 1 is about, so it is a loud refusal instead.
    let h_arm = zkml_reduction::skel::silu_swap_on()
        || zkml_reduction::resident::mlp::sound::committed_h_arm(ns + nf, wit.h_op_frac);
    // ONE SPELLING of the refusal, shared with the prover's post-forward check
    // and with `examples/hfrac_preflight.rs` — both of which raise it EARLIER,
    // and neither of which could have re-derived this message without becoming
    // a second copy of the predicate.
    //
    // `None` for the layer, and not `p.weight_site_layer()`: the reverse chain
    // only sets that under `ckpt`, so on the resident arm it would report layer
    // 0 for every layer. The site does not know which layer it is; the
    // post-forward check does, and it fires first.
    if let Some(msg) =
        zkml_reduction::resident::mlp::sound::committed_h_refusal(None, ns + nf, wit.h_op_frac)
    {
        panic!("{msg}");
    }
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.h_cast"));
    let (h_claim, h_cast, h_committed) = if h_arm {
        let (c, cast, hc) = prove_committed_h(p, wit, ns + nf, &h_op_claim, t);
        (c, cast, Some(hc))
    } else {
        let (c, cast) = reduce::cast_reduce_blocked::<Fp8>(
            p, &wit.h, &wit.h_q, ns, nf, wit.h_frac, wit.h_op_frac, wit.h_op_block, &h_op_claim, t,
        );
        (c, cast, None)
    };

    // h = silu ⊙ up  →  silu-claim + up-claim (both at a fresh point).
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.swiglu"));
    let (silu_claim, up_claim, swiglu) =
        reduce::hadamard_reduce_port(p, &wit.silu, &wit.up, ns + nf, &h_claim, t, "swiglu");
    fullp::p_fwd_view(zkml_reduction::skel::v4v::bwd_graph::View::Up, &up_claim);

    // MEET the caller's `silu` claim, then push the fused one through the lookup.
    let (silu_claim, silu_join) =
        join_extra(p, &wit.silu, ns + nf, silu_claim, extras.silu, t);

    // silu = table[gate]  →  gate-claim (same point).
    //
    // THE COMMITTED MLP-LOOKUP DISCHARGE, prover side. Off (the default) this is
    // the one call it always was, against the witness gather table. On, the
    // statement factors into the SAME chained lookup against the 256-row DERIVED
    // table plus a cast that states the fp8 rounding `silu_index` was already
    // doing — see `zkml_reduction::resident::mlp::sound::committed_mlp_lookup_on`.
    // The dispatch reads the VERIFIER's own predicate, so the two cannot drift.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.lookup"));
    let (gate_claim, lookup, gate_cast, gate_logup) = if zkml_reduction::skel::silu_swap_on() {
        // VERSION 4 (spec 11.2): the layer's gate cast meets SILU_code at `r_h`;
        // its claim on the wide gate comes back at `rho_D`. No lookup, no anchor.
        let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::GATE, 0, &silu_claim, t);
        (c, reduce::LookupReduceProof::empty(), None, None)
    } else if committed_mlp_lookup_on() {
        let sigma = wit.gate_shift();
        // The fp8 targets: the SAME bin `silu_index` chose for the forward's
        // gather, read back as the alphabet's own value. Nothing new is decided —
        // `gate_q[i].to_field()` IS `wit.table.inputs[perm[i]]` on this arm.
        let gate_h = p.materialize(&wit.gate);
        let gate_q: Vec<Fp8> =
            gate_h.iter().map(|&v| fp8_of_rank(silu_index(v, wit.gate_frac, sigma))).collect();
        let gq_desc: Vec<B> =
            gate_q.iter().map(|&q| <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(q)).collect();
        let (gq_claim, lookup, gate_logup) = if committed_mlp_lookup_version() >= 2 {
            let (c, gl) =
                prove_gate_logup(p, pcs, wit, &gq_desc, ns + nf, &silu_claim, t, extras.hide_activations);
            (c, reduce::LookupReduceProof::empty(), Some(gl))
        } else {
            let gq_dev = p.upload_base(&gq_desc);
            let (c, l) = reduce::lookup_reduce(p, &gq_dev, &wit.table, ns, nf, &silu_claim, t);
            (c, l, None)
        };
        let target = u32::try_from(wit.gate_frac as i64 + sigma)
            .expect("gate_frac + gate_shift is a representable frac");
        let (gate_claim, cast) = reduce::cast_reduce_scaled::<Fp8>(
            reduce::CastSite::CommittedEligible,
            p, &wit.gate, &gate_q, ns, nf, wit.gate_frac, target, &gq_claim, t,
        );
        (gate_claim, lookup, Some(GateCastProof { frac: wit.gate_frac, cast }), gate_logup)
    } else {
        let (c, l) = reduce::lookup_reduce(p, &wit.gate, &wit.table, ns, nf, &silu_claim, t);
        (c, l, None, None)
    };

    // MEET the caller's `gate` and `up` claims.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.joins"));
    let (gate_claim, gate_join) = join_extra(p, &wit.gate, ns + nf, gate_claim, extras.gate, t);
    let (up_claim, up_join) = join_extra(p, &wit.up, ns + nf, up_claim, extras.up, t);

    // gate = normed_op·Wgate, up = normed_op·Wup  →  two claims on the OPERAND
    // the GEMMs multiplied (the fp8 input edge when it is on, the wide `normed`
    // when it is not — `gemm_operand` is the single definition).
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.gate_up_mm"));
    let operand = wit.gemm_operand();
    let (normed_a, wgate_claim, gate_mm) =
        reduce::matmul_reduce_v4(p, operand, w.gate_dev(), ns, nm, nf, &gate_claim, t, "gate", None);
    let gate_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("gate", &wgate_claim.point, wgate_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (gv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.gate.prover, &wgate_claim.point, t)
            });
            debug_assert_eq!(gv, wgate_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };
    let (normed_b, wup_claim, up_mm) =
        reduce::matmul_reduce_v4(p, operand, w.up_dev(), ns, nm, nf, &up_claim, t, "up", None);
    let up_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("up", &wup_claim.point, wup_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (uv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.up.prover, &wup_claim.point, t)
            });
            debug_assert_eq!(uv, wup_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };

    // Fuse the two OPERAND claims, tie them back to the WIDE `normed` through the
    // input edge's cast, then meet the caller's extras on the wide buffer and push
    // through the norm and the cast.
    //
    // WHY THE EXTRAS MOVE TO THE FAR SIDE OF THE TIE (wall #5b): `normed_a/b` are
    // claims about `normed_op`, the fp8 tensor the GEMMs multiplied; a caller's
    // `extras.normed` is about the WIDE value of record (the backward's non-GEMM
    // consumers). Batching the two together would be the operand/value confusion
    // the `h_op` edge already has a name for — so the tie runs first and the join
    // happens after it, exactly as `join_extra(h_op)` runs BEFORE `h`'s tie and
    // the wide-`h` consumers meet it after.
    let mut normed_claims = vec![normed_a, normed_b];
    let edge_on = wit.normed_edge.is_some();
    if !edge_on {
        // Edge OFF: the operand IS the wide buffer, so this is the pre-#5b
        // reduction verbatim — same claims, same order, same transcript.
        normed_claims.extend_from_slice(extras.normed);
    }
    let (mut normed_claim, normed_batch) =
        reduce::batch_claims_at(p, operand, ns + nm, &normed_claims, t, "normed_batch");
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.normed"));
    let mut normed_cast = None;
    let mut normed_wide_join = None;
    let mut normed_exhibit = None;
    if let Some(e) = &wit.normed_edge {
        // SITE B3. On the reveal arm the `mlp.normed_op` ledger row reads the
        // reveal's widest magnitude. ISSUE #123: under cast VERSION 2 (every
        // private bundle) the site is committed instead and publishes ONE element
        // in its place — the argmax, tied to the wide `normed` at its own binary
        // point — which with Design L's empty exception list pins
        // `operand_frac(max)` from both sides, as `mlp.h`'s per-block exhibit
        // does (`zkml_reduction::resident::mlp::sound::committed_normed_arm`).
        let v4 = zkml_reduction::skel::silu_swap_on();
        let committed = zkml_reduction::resident::mlp::sound::committed_normed_arm() || v4;
        let site =
            if committed { reduce::CastSite::CommittedEligible } else { reduce::CastSite::RevealOnly };
        let (wide, cast) = if v4 {
            let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::NORMED, 0, &normed_claim, t);
            (c, reduce::CastReduceProof::<Fp8>::skipped())
        } else {
            reduce::cast_reduce_scaled::<Fp8>(
                site, p, &wit.normed, &e.q, ns, nm, e.frac, e.op_frac, &normed_claim, t,
            )
        };
        normed_claim = wide;
        normed_cast = Some(cast);
        let mut wide_claims = vec![normed_claim.clone()];
        if committed {
            use rayon::prelude::*;
            let host = p.materialize(&wit.normed);
            // Hoist pow2 lookup out of the 134M-element scan (atomic registry walk).
            let pow2_frac = crate::wide::pow2::<B>(e.frac as i32);
            // Secret host scan: stack-only reduce emits only public exhibit (i, sign, mag).
            let (i, (sign, mag)) = host
                .par_chunks(1 << 15)
                .enumerate()
                .map(|(ci, ch)| {
                    let base = ci << 15;
                    let mut best: Option<(usize, (bool, u64))> = None;
                    for (j, v) in ch.iter().enumerate() {
                        let dec = crate::wide::decompose_exact_dyadic_at::<B>(
                            *v,
                            pow2_frac,
                            crate::scale::MANTISSA_BITS,
                        )
                        .expect("normed decodes at its declared frac");
                        let idx = base + j;
                        if best.map_or(true, |(_, (_, bm))| dec.1 >= bm) {
                            best = Some((idx, dec));
                        }
                    }
                    best
                })
                .reduce(
                    || None,
                    |a, b| match (a, b) {
                        (Some((ia, da)), Some((ib, db))) => {
                            if db.1 > da.1 || (db.1 == da.1 && ib > ia) {
                                Some((ib, db))
                            } else {
                                Some((ia, da))
                            }
                        }
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    },
                )
                .expect("normed is not empty");
            let x = (i as u32, sign, mag);
            wide_claims.push(zkml_reduction::resident::mlp::sound::exhibit_claim_at(
                0, x.0, x.1, x.2, 0, ns + nm, e.frac,
            ));
            normed_exhibit = Some(x);
        }
        wide_claims.extend_from_slice(extras.normed);
        if wide_claims.len() > 1 {
            let (fused, j) = reduce::batch_claims_at(p, &wit.normed, ns + nm, &wide_claims, t, "normed_wide_join");
            normed_claim = fused;
            normed_wide_join = Some(j);
        }
    }
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.rowscale"));
    let (xc_claim, norm) = reduce::rowscale_reduce_site(
        p,
        &wit.xc,
        rf,
        extras.rowscale,
        ns,
        nm,
        &normed_claim,
        t,
        "mlp_norm",
    );
    // THE ROW-SCALE CERTIFICATE (`BREAK3_RIDERS.md` rider 1), site 2 of 3, at
    // `BREAK3_ORDER` step 4½. Its `x` claim rides `join_extra`'s existing list —
    // and when `extras.xc` is empty it is also what CREATES that batch, which is
    // the honest reading of §4.1's "one `batch_claims` on this buffer".
    //
    // `in_frac` is `x2_frac`: `xc` is a Bf16 cast of an already-bf16 `x2`, so
    // the cast is the identity and `xc_frac == x2_frac`.
    let mut xc_extras: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extras.xc.len());
    let xc_rowscale_cert = if crate::rowscale_certify::rowscale_cert_version() >= 1 {
        let rms = crate::rowscale_certify::site_params(nm, x2_frac, rf)
            .expect("the site's public row scale is a vector of positive dyadics");
        let (c, cert) = crate::rowscale_certify::prove_rowscale_certificate(p, &wit.xc, &rms, ns, t);
        xc_extras.push(c);
        Some(cert)
    } else {
        None
    };
    xc_extras.extend_from_slice(extras.xc);
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.xc_join"));
    let (xc_claim, xc_join) = join_extra(p, &wit.xc, ns + nm, xc_claim, &xc_extras, t);
    // `xc = bf16(x2)` is the IDENTITY on an already-bf16 `x2`. On the bf16
    // committed arm the cast is SKIPPED, not committed: the claim is forwarded
    // and the proof carries an empty cast (`xc_cast_skipped`'s doc for why that
    // is sound and why it costs nothing). Otherwise the reveal, as always.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.xc_cast"));
    let (x2_claim, cast) = if zkml_reduction::resident::mlp::sound::xc_cast_skipped(ns + nm, x2_frac) {
        (xc_claim, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce::<Bf16>(p, x2, &wit.xc_q, ns, nm, x2_frac, &xc_claim, t)
    };

    r_ph.take();
    let reveal_bytes = cast.reveal_bytes
        + lookup.reveal_bytes
        + h_cast.reveal_bytes
        + normed_cast.as_ref().map_or(0, |c| c.reveal_bytes);
    let (normed_frac, normed_op_frac) =
        wit.normed_edge.as_ref().map_or((0, 0), |e| (e.frac, e.op_frac));
    (
        MlpHalfFwdClaims {
            x2: x2_claim,
            wgate: wgate_claim,
            wup: wup_claim,
            wdown: wdown_claim,
        },
        MlpHalfProof {
            xc_rowscale_cert,
            down, down_open, h_op_join, h_cast, h_frac: wit.h_frac, h_op_frac: wit.h_op_frac,
            h_op_block: wit.h_op_block, h_committed,
            swiglu, silu_join, lookup, gate_cast, gate_logup, gate_join, up_join, gate_mm,
            gate_open, up_mm, up_open,
            normed_batch, normed_cast, normed_frac, normed_op_frac, normed_wide_join,
            normed_exhibit, norm, xc_join, cast, reveal_bytes,
        },
    )
}

// ---------------------------------------------------------------------------
// T7 (TRAINING_SOUNDNESS_PLAN.md §5) — the sound resident MLP-backward ADJOINT
// spine: the training twin of `prove_mlp_half_sound` above.
//
// DIRECTION. A reduction always runs from the claims an op PRODUCES to the
// claims about what it CONSUMED, i.e. against the dataflow. The MLP backward
// consumes `grad_out` (the gradient at the half's output) and produces
// `grad_xc` (the gradient at its input), so the spine is driven by an incoming
// `grad_xc` claim and lands on a `grad_out` claim. The plan's T7 chain diagram
// has exactly this shape; its one-line summary ("an incoming grad_mlp_out claim
// reduces … to a claim that is the TRUE grad_x2 MLE") states the opposite and
// is simply inverted — the algebra only closes one way.
//
// WHAT IS DISCHARGED HERE. The three incoming weight-gradient claims — the ones
// `sgd_reduce` hands out, which bind NOTHING on their own (see its doc: a
// red-team forged the single scalar and had an arbitrary `W'` accepted) — are
// each discharged by `outer_reduce`, and the gradient claims that fall out are
// batched back into this spine's own chain. That is the whole point of the
// increment: after it, a forged `grad_W(ρ)` has to survive a sum-check against
// the activations and gradients that actually produced it.
//
// WHAT IS RETURNED FOR THE CALLER. The SIX forward-buffer claims (`xc`,
// `normed`, `gate`, `silu`, `up`, `h_op`) and the three VIRTUAL weight claims.
// The weight claims are T8's business (the fused fp32-master ↔ fp8 tie). The
// buffer claims must be BATCHED with the forward chain's claims on the same
// buffers — on the host that join is inside the same unit
// (`stark::mlp::backward_ext::prove_mlp_bwd_chain_ext` runs the forward closure
// after the adjoint); here `prove_mlp_half_sound_general` accepts them as
// [`MlpFwdExtras`] and the composition in `resident::model::train_sound` wires
// them, one `Joins` switch per buffer.
//
// `h_op` is the one with no fallback. The other five are ALSO claimed by some
// other reduction inside the backward, so dropping their join loses a binding;
// dropping `h_op`'s loses the only statement about which operand `grad_Wdown`
// contracted, which is the whole content of the operand edge.
// ---------------------------------------------------------------------------

/// The three MLP weights as VIRTUAL resident buffers (commit-nothing): the
/// training path never commits an fp8 shadow, it discharges every weight claim
/// through the master tie, so the backward takes the device handles alone —
/// unlike [`MlpHalfWeights`], which carries a Ligero commitment per weight
/// because the inference chain opens each one.
pub struct MlpHalfWeightsVirtual<'a> {
    pub gate: &'a DeviceResident<B>,
    pub up: &'a DeviceResident<B>,
    pub down: &'a DeviceResident<B>,
}

/// The resident BACKWARD witness of one MLP half — every gradient stays a device
/// handle; the only host object is the public SiLU-derivative table.
pub struct MlpHalfBwdWitness {
    /// `grad_h = grad_out·Wdownᵀ` (s×dff).
    pub grad_h: DeviceResident<B>,
    /// `grad_silu = grad_h ⊙ up` (s×dff).
    pub grad_silu: DeviceResident<B>,
    /// `grad_up = grad_h ⊙ silu` (s×dff).
    pub grad_up: DeviceResident<B>,
    /// `silu'(gate)`, a lookup in [`Self::deriv_table`] (s×dff).
    pub silu_prime: DeviceResident<B>,
    /// `grad_gate = grad_silu ⊙ silu'(gate)` (s×dff).
    pub grad_gate: DeviceResident<B>,
    /// `grad_normed_g = grad_gate·Wgateᵀ` (s×dm) — the leg the residual split reveals.
    pub grad_normed_g: DeviceResident<B>,
    /// `grad_normed = grad_normed_g + grad_normed_u` (s×dm).
    pub grad_normed: DeviceResident<B>,
    /// `grad_xc = d-RMSNorm(grad_normed, xc)` (s×dm) — the gradient this half PRODUCES.
    pub grad_xc: DeviceResident<B>,
    pub grad_wgate: DeviceResident<B>, // dm×dff
    pub grad_wup: DeviceResident<B>,   // dm×dff
    pub grad_wdown: DeviceResident<B>, // dff×dm
    /// Public proof parameter: sorted-unique gate values → their `silu'` outputs.
    pub deriv_table: Table<B>,
}

/// The three weight-gradient claims the spine must discharge. In T8 they arrive
/// from [`crate::resident::reduce::sgd_reduce`], one per `W' = W − lr·grad_W`.
#[derive(Clone)]
pub struct MlpGradWClaims {
    /// `grad_Wgate` (dm×dff), point `[dff ‖ dm]`.
    pub gate: EvalClaim<E>,
    /// `grad_Wup` (dm×dff), point `[dff ‖ dm]`.
    pub up: EvalClaim<E>,
    /// `grad_Wdown` (dff×dm), point `[dm ‖ dff]`.
    pub down: EvalClaim<E>,
}

/// Everything [`prove_mlp_bwd_adjoint_sound`] emits.
pub struct MlpBwdAdjointClaims {
    /// The chain's OUTPUT: the gradient at the MLP half's output, i.e. the claim
    /// the layer above must discharge (`grad_x3#B` in the plan's layer diamond).
    pub grad_out: EvalClaim<E>,
    /// FORWARD-activation claims. Each is the TRUE MLE of the forward witness at
    /// its point, and each must be BATCHED with the forward chain's claim on the
    /// same buffer by the caller — nothing here binds them to the forward.
    pub xc: EvalClaim<E>,
    pub normed: EvalClaim<E>,
    pub gate: EvalClaim<E>,
    pub silu: EvalClaim<E>,
    pub up: EvalClaim<E>,
    /// The OPERAND-EDGE claim: `grad_Wdown`'s contraction raises it on `h_op`,
    /// the fp8 buffer the forward's down-GEMM actually multiplied.
    ///
    /// Unlike its five siblings this one is not optional bookkeeping — the
    /// backward has NO internal discharge for it (the old `h --hadamard--> silu/up`
    /// diamond close is gone with the move to `h_op`), so a caller that drops it
    /// leaves the weight gradient unpinned to any particular operand. Feed it to
    /// the forward half as [`MlpFwdExtras::h_op`].
    pub h_op: EvalClaim<E>,
    /// VIRTUAL weight claims, for T8's fused fp32-master ↔ fp8 tie.
    pub wgate: EvalClaim<E>,
    pub wup: EvalClaim<E>,
    pub wdown: EvalClaim<E>,
}

pub struct MlpBwdAdjointProof {
    pub drms: crate::stark::train::ext::DrmsNormMatrixProofExt,
    /// The residual split's one revealed scalar `grad_normed_g(ρ)`.
    pub gng_at: E,
    pub bt_gate: reduce::MatmulBtReduceProof,
    pub bt_up: reduce::MatmulBtReduceProof,
    pub wg_down: crate::stark::train::ext::BackwardMatmulProofExt,
    pub wg_gate: crate::stark::train::ext::BackwardMatmulProofExt,
    pub wg_up: crate::stark::train::ext::BackwardMatmulProofExt,
    pub gate_batch: reduce::BatchClaimsProof,
    pub up_batch: reduce::BatchClaimsProof,
    pub dsilu: crate::stark::train::ext::DsiluProofExt,
    pub dmul: crate::stark::train::ext::DmulProofExt,
    pub bt_down: reduce::MatmulBtReduceProof,
    pub grad_out_batch: reduce::BatchClaimsProof,
    pub normed_batch: reduce::BatchClaimsProof,
    /// Total bytes the reveal-based steps of this spine move D→H.
    pub reveal_bytes: usize,
}

/// Reveal volume of one MLP-backward adjoint spine: the dSiLU lookup's perm (the
/// only O(2ⁿ) reveal — the forward SiLU lookup's twin), the d-RMSNorm's O(rows)
/// per-row reveals plus its one `t1`, and the residual split's one scalar.
pub fn mlp_bwd_reveal_bytes(dims: MlpHalfDims) -> usize {
    let (s, dff) = (1usize << dims.n_s_vars, 1usize << dims.n_ff_vars);
    // The dSiLU gather perm: one index per element, PACKED to the table's own
    // width (`lookup::perm_index_bytes`). Worst case here, as in
    // `reveal_projection`: every one of the `s·d_ff` gate values distinct.
    crate::lookup::perm_reveal_bytes(s * dff, s * dff)
        + s * DRMSNORM_ROW_BYTES + EXT_ELEM_BYTES // d-RMSNorm per-row reveals + t1
        + EXT_ELEM_BYTES // the residual split's revealed grad_normed_g(ρ)
}

/// Run the MLP half BACKWARD resident with faithful lookup semantics, returning
/// the witness the adjoint spine consumes. Mirrors the shipped resident block
/// (`resident::mlp::block::resident_mlp_block_backward`) op for op, with ONE
/// change — the dSiLU gather uses TABLE semantics instead of the unbindable
/// `derive_perm` stand-in (`perm[i] = canonical(gate[i]) mod table_len`), exactly
/// as [`mlp_half_forward_sound`] does for the forward SiLU gather. The public
/// derivative table is derived from the witness by [`silu_table_for`], so no
/// forward change is needed and [`crate::resident::reduce::lookup_reduce`] binds
/// the gather.
///
/// `rf` must be the TRUE per-row rsqrt of `xc` at the block's `RmsNormParams`
/// (the forward's own scalars): the d-RMSNorm argument re-derives `r` from its
/// `sum_sq` reveal and a public rsqrt certificate, so a forward that row-scaled
/// by anything else produces a VJP whose Term1/Term2 cannot discharge the
/// incoming claim.
#[allow(clippy::too_many_arguments)]
pub fn mlp_half_backward_sound(
    p: &mut GpuPipeline,
    fwd: &MlpHalfWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    grad_out: &DeviceResident<B>,
    rf: &[B],
    dims: MlpHalfDims,
    silu_prime_out: &dyn Fn(B) -> B,
) -> MlpHalfBwdWitness {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    assert_eq!(grad_out.len(), s * dm, "grad_out shape (s × dm)");
    assert_eq!(rf.len(), s, "one rsqrt scalar per row");

    // grad_h = grad_out·Wdownᵀ ; grad_Wdown = hᵀ·grad_out. The transposes here are
    // WITNESS compute (the shipped block's own op sequence); the ARGUMENT never
    // materializes one — `matmul_reduce_bt` / `outer_reduce` fold the axis in
    // place, which is the whole reason those two primitives exist.
    //
    // ┌─ THE OPERAND EDGE, CLOSED ON THE SOUND PATH (option (b)) ───────────────
    // │ Since `CODESIGN_ARCHITECTURE.md` §2.1 the forward's down-GEMM multiplies
    // │ `h_op = fp8(h)`, not the wide `h`, so the TRUE weight gradient of the
    // │ forward this module PROVES is `h_opᵀ·grad_out`. The two operands differ
    // │ by one fp8 rounding, and contracting the wrong one emits the gradient of
    // │ a forward nobody proved — correctly argued, about the wrong tensor.
    // │
    // │ Everything else in this backward was already on the right side of the
    // │ edge: the cast is straight-through, so `grad_h == grad_h_op`, and the
    // │ `dmul` split reads the WIDE `fwd.up` / `fwd.silu` exactly as §2.1
    // │ requires. Only `grad_Wdown` sat on the wrong side, and it moves HERE
    // │ together with its `outer_reduce` twin in `prove_mlp_bwd_adjoint_sound`
    // │ (witness and argument must move together, or the argument would prove a
    // │ statement about a buffer the witness no longer computed).
    // │
    // │ HOW THE `h_op` CLAIM IS DISCHARGED — and why it is not a second reveal.
    // │ `outer_reduce` now raises a claim on `h_op` instead of on `h`, so the
    // │ backward's internal `h --hadamard--> silu/up` diamond close is GONE (with
    // │ it the two one-per-buffer re-batches it forced). The new claim leaves
    // │ this unit as `MlpBwdAdjointClaims::h_op` and is JOINED onto the FORWARD's
    // │ own `h_op` claim — the one `matmul_reduce` raises on `out` and
    // │ `cast_reduce_scaled` consumes — through the established `extras` /
    // │ `join_extra` mechanism ([`MlpFwdExtras::h_op`]). ZERO extra reveal: the
    // │ rejected alternative, a second `cast_reduce_scaled` here, would duplicate
    // │ the largest reveal in the half on a training step's critical path.
    // │
    // │ THE REFERENCE TRAP, and how the gate avoids it.
    // │ `resident::mlp::block::mlp_backward_reference` recomputes `h` from
    // │ `up`/`silu` internally, so it EMBODIES the old convention; checking this
    // │ code against it would compare the code with itself, which is why an
    // │ earlier attempt at this change was reverted. The acceptance gate is
    // │ therefore `mlp_wgrad_contracts_the_operand_the_forward_proved`, the
    // │ argument-level twin of `resident::model::faithful`'s
    // │ `mlp_wgrad_is_the_gradient_of_the_proven_forward`: it perturbs `Wdown`,
    // │ re-runs the FORWARD, and checks `⟨grad_out, out' − out⟩ == ⟨grad_Wdown,
    // │ Δ⟩` — exact, because `Wdown` enters the forward once and linearly — and
    // │ then executes the mutation in both directions, ending at the VERIFIER.
    // └─────────────────────────────────────────────────────────────────────────
    let wdown_t = p.transpose_resident(w.down, dff, dm);
    let grad_h = p.witness_gemm(grad_out, &wdown_t, ns, nm, nf);
    let h_op_t = p.transpose_resident(&fwd.h_op, s, dff);
    let grad_wdown = p.witness_gemm(&h_op_t, grad_out, nf, ns, nm);

    // (grad_silu, grad_up) = dmul(grad_h, up, silu).
    let (grad_silu, grad_up) = p.dmul_resident(&grad_h, &fwd.up, &fwd.silu);

    // d-SiLU: silu'(gate) as a FAITHFUL table lookup over the same gate alphabet
    // the forward SiLU table uses.
    // LAZY-safe: read `gate` through the pipeline, not `host_view`.
    let gate_h = p.materialize(&fwd.gate);
    let deriv_table = silu_table_for(&gate_h, silu_prime_out);
    let perm = crate::lookup::table_perm(&gate_h, &deriv_table);
    let deriv_dev = p.upload_base(&deriv_table.outputs);
    let silu_prime = p.gather_resident(&deriv_dev, &perm);
    let grad_gate = p.hadamard_resident(&grad_silu, &silu_prime);

    // The two projection legs + their weight gradients.
    let wgate_t = p.transpose_resident(w.gate, dm, dff);
    let grad_normed_g = p.witness_gemm(&grad_gate, &wgate_t, ns, nf, nm);
    let normed_t = p.transpose_resident(&fwd.normed, s, dm);
    let grad_wgate = p.witness_gemm(&normed_t, &grad_gate, nm, ns, nf);
    let wup_t = p.transpose_resident(w.up, dm, dff);
    let grad_normed_u = p.witness_gemm(&grad_up, &wup_t, ns, nf, nm);
    let grad_wup = p.witness_gemm(&normed_t, &grad_up, nm, ns, nf);

    // grad_normed = g + u ; grad_xc = d-RMSNorm(grad_normed, xc).
    let grad_normed = p.add_resident(&grad_normed_g, &grad_normed_u);
    let coef = crate::resident::mlp::ops::drmsnorm_coef(rf, crate::wide::pow2::<B>(-(nm as i32)));
    let grad_xc = p.drmsnorm_resident(&grad_normed, &fwd.xc, rf, &coef, s, dm);

    MlpHalfBwdWitness {
        grad_h,
        grad_silu,
        grad_up,
        silu_prime,
        grad_gate,
        grad_normed_g,
        grad_normed,
        grad_xc,
        grad_wgate,
        grad_wup,
        grad_wdown,
        deriv_table,
    }
}

/// Prove the MLP half's BACKWARD adjoint: reduce a `grad_xc` claim (plus the
/// three weight-gradient claims) to a claim on `grad_out`.
///
/// ```text
///   grad_xc      --drmsnorm_reduce-->   grad_normed + xc(fwd)
///   grad_normed  --split_sum_claim-->   grad_normed_g + grad_normed_u
///   grad_normed_g--matmul_reduce_bt-->  grad_gate#proj + Wgate
///   grad_normed_u--matmul_reduce_bt-->  grad_up#proj   + Wup
///   grad_Wdown   --outer_reduce-->      h_op ⇢ CALLER + grad_out#wg ⎫ the three
///   grad_Wgate   --outer_reduce-->      normed#g + grad_gate#wg     ⎬ SGD gradient
///   grad_Wup     --outer_reduce-->      normed#u + grad_up#wg       ⎭ claims
///   {grad_gate#proj,#wg} --batch-->     grad_gate
///   {grad_up#proj,#wg}   --batch-->     grad_up
///   grad_gate    --dsilu-->             grad_silu + gate#dsilu
///   {grad_silu, grad_up} --dmul-->      grad_h + silu + up
///   grad_h       --matmul_reduce_bt-->  grad_out#bwd + Wdown
///   {grad_out#wg,#bwd}   --batch-->     grad_out  ✅
///   {normed#g,#u}        --batch-->     normed
/// ```
///
/// **THE ONE CLAIM THIS UNIT CANNOT CLOSE.** `grad_Wdown`'s contraction is
/// against `h_op` — the fp8 operand the forward's down-GEMM multiplied
/// (`CODESIGN_ARCHITECTURE.md` §2.1) — and there is no `h_op` producer inside the
/// backward to reduce it into. It leaves as [`MlpBwdAdjointClaims::h_op`] and the
/// caller MUST hand it to the forward half as [`MlpFwdExtras::h_op`]; that join
/// is what makes `grad_Wdown` the gradient of the forward the chain proves. The
/// host unit's "close the diamond" moves (`prove_mlp_bwd_chain_ext`'s
/// `h --hadamard--> silu/up` plus a re-batch per buffer) discharged an `h` claim
/// and are therefore GONE here — with them, two sum-checks.
///
/// **Transcript discipline.** Every batch goes through
/// [`crate::resident::reduce::batch_claims`], which absorbs all claim points and
/// values BEFORE squeezing the RLC challenge, and the residual split absorbs its
/// revealed scalar before anything downstream is drawn.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_adjoint_sound(
    p: &mut GpuPipeline,
    fwd: &MlpHalfWitness,
    bwd: &MlpHalfBwdWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    // The gradient the half CONSUMED (s×dm) — the buffer this chain lands on.
    grad_out: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    grad_xc_claim: &EvalClaim<E>,
    grad_w: &MlpGradWClaims,
    t: &mut Transcript,
) -> (MlpBwdAdjointClaims, MlpBwdAdjointProof) {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    assert_eq!(rms.n_col, nm, "the d-RMSNorm row width must be d_model");

    // grad_xc = d-RMSNorm(grad_normed, xc) → grad_normed + xc.
    let (grad_normed_claim, xc_claim, drms) =
        reduce::drmsnorm_reduce(p, &bwd.grad_normed, &fwd.xc, rms, ns, grad_xc_claim, t);
    // grad_normed = grad_normed_g + grad_normed_u (reveal the g leg, as the host does).
    let (gnu_claim, gng_claim) =
        reduce::split_sum_claim(p, &bwd.grad_normed_g, ns, nm, &grad_normed_claim, t);

    // The two projection legs, weights VIRTUAL.
    let (grad_gate_proj, wgate_claim, bt_gate) =
        reduce::matmul_reduce_bt(p, &bwd.grad_gate, w.gate, ns, nf, nm, &gng_claim, t);
    let (grad_up_proj, wup_claim, bt_up) =
        reduce::matmul_reduce_bt(p, &bwd.grad_up, w.up, ns, nf, nm, &gnu_claim, t);

    // DISCHARGE the three weight-gradient claims. Without this the SGD split is
    // vacuous (`sgd_reduce`'s doc, and the executed forgery behind it).
    //
    // THE OPERAND EDGE: this contracts `fwd.h_op`, matching the witness's
    // `grad_Wdown = h_opᵀ·grad_out` and the forward's `out = h_op·Wdown`. The
    // `h_op` claim it raises has no discharge inside this unit and is EXPORTED —
    // see the header's "the one claim this unit cannot close".
    let (h_op_claim, grad_out_wg, wg_down) =
        reduce::outer_reduce(p, &fwd.h_op, grad_out, ns, nf, nm, &grad_w.down, t);
    let (normed_g, grad_gate_wg, wg_gate) =
        reduce::outer_reduce(p, &fwd.normed, &bwd.grad_gate, ns, nm, nf, &grad_w.gate, t);
    let (normed_u, grad_up_wg, wg_up) =
        reduce::outer_reduce(p, &fwd.normed, &bwd.grad_up, ns, nm, nf, &grad_w.up, t);

    // Reconcile the two claims each gradient now carries.
    let (grad_gate_claim, gate_batch) =
        reduce::batch_claims(p, &bwd.grad_gate, ns + nf, &[grad_gate_proj, grad_gate_wg], t);
    let (grad_up_claim, up_batch) =
        reduce::batch_claims(p, &bwd.grad_up, ns + nf, &[grad_up_proj, grad_up_wg], t);

    // d-SiLU: grad_gate = grad_silu ⊙ silu'(gate), silu'(gate) = deriv_table[gate].
    let (grad_silu_claim, sp_claim, had) =
        reduce::hadamard_reduce(p, &bwd.grad_silu, &bwd.silu_prime, ns + nf, &grad_gate_claim, t);
    let (gate_dsilu, lookup) =
        reduce::lookup_reduce(p, &fwd.gate, &bwd.deriv_table, ns, nf, &sp_claim, t);
    let lookup_bytes = lookup.reveal_bytes;
    let dsilu = crate::stark::train::ext::DsiluProofExt { hadamard: had.into_host(), lookup: lookup.lookup };

    // d-mul: the VJP of h = silu ⊙ up. Its two claims are now the ONLY claims on
    // `silu`/`up` this spine raises (the `h` diamond close is gone with the move
    // to `h_op`), so they pass straight out — batching one claim costs a
    // sum-check and states nothing.
    let (grad_h_claim, silu_claim, up_claim, dmul) = reduce::dmul_reduce(
        p, &bwd.grad_h, &fwd.silu, &fwd.up, ns + nf, &grad_silu_claim, &grad_up_claim, t,
    );

    // grad_h = grad_out·Wdownᵀ → the chain's output claim (plus the third weight).
    let (grad_out_bwd, wdown_claim, bt_down) =
        reduce::matmul_reduce_bt(p, grad_out, w.down, ns, nm, nf, &grad_h_claim, t);
    let (grad_out_claim, grad_out_batch) =
        reduce::batch_claims(p, grad_out, ns + nm, &[grad_out_wg, grad_out_bwd], t);

    let (normed_claim, normed_batch) =
        reduce::batch_claims(p, &fwd.normed, ns + nm, &[normed_g, normed_u], t);

    // MEASURED, not projected: every byte counted off the emitted proof, so the
    // test's comparison against `mlp_bwd_reveal_bytes` is a real check.
    let reveal_bytes = lookup_bytes
        + drms.sum_sq.len() * 8
        + drms.r_magnitude.len() * 8
        + drms.dot.len() * 8
        + EXT_ELEM_BYTES // t1
        + EXT_ELEM_BYTES; // the residual split's revealed scalar
    (
        MlpBwdAdjointClaims {
            grad_out: grad_out_claim,
            xc: xc_claim,
            normed: normed_claim,
            gate: gate_dsilu,
            silu: silu_claim,
            up: up_claim,
            h_op: h_op_claim,
            wgate: wgate_claim,
            wup: wup_claim,
            wdown: wdown_claim,
        },
        MlpBwdAdjointProof {
            drms,
            gng_at: gng_claim.value,
            bt_gate,
            bt_up,
            wg_down,
            wg_gate,
            wg_up,
            gate_batch,
            up_batch,
            dsilu,
            dmul,
            bt_down,
            grad_out_batch,
            normed_batch,
            reveal_bytes,
        },
    )
}

/// Verifier for [`prove_mlp_bwd_adjoint_sound`]. Every step whose host proof
/// struct exists is checked by the HOST verifier verbatim
/// (`verify_drmsnorm_matrix_chained_ext`, `verify_backward_matmul_ext`,
/// `verify_dsilu_ext`, `verify_dmul_ext`), so this composition introduces no new
/// soundness surface — only the two resident-only reductions
/// (`verify_matmul_reduce_bt`, `verify_batch_claims`) are local.
///
/// `silu_prime_out` is the PUBLIC pointwise SiLU-DERIVATIVE spec, the twin of
/// [`verify_mlp_half_sound`]'s `silu_out` and subject to the same rule: build it
/// from public block constants, never from the proof. `deriv_table` ships with
/// the proof, and without this binding a prover ran the backward with
/// `silu'(·) ≡ 0`, shipped a `grad_Wgate` that is identically zero — a "proven"
/// SGD step whose gate weight silently never updates — and the spine accepted
/// (gate `a5_forged_lookup_tables_reject`).
///
/// The check is CHALLENGE-FREE (it draws and absorbs nothing), so its position
/// in the body is irrelevant to the transcript; it sits here rather than inside
/// `stark::train::ext::verify_dsilu_ext` deliberately, to leave the host dSiLU
/// verifier — which has other callers — untouched.
///
/// It does NOT check that `deriv_table` indexes the same alphabet as the
/// FORWARD SiLU table; that is a two-table statement and this verifier only
/// sees one. The composition that holds both does it
/// (`resident::model::train_sound`, via
/// [`crate::stark::attn::ext::tables_share_alphabet`]).
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_bwd_adjoint_sound(
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    deriv_table: &Table<B>,
    grad_xc_claim: &EvalClaim<E>,
    grad_w: &MlpGradWClaims,
    t: &mut Transcript,
    proof: &MlpBwdAdjointProof,
    silu_prime_out: &dyn Fn(B) -> B,
) -> Option<MlpBwdAdjointClaims> {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    if rms.n_col != nm {
        return None;
    }
    if !crate::stark::attn::ext::check_table_spec(deriv_table, silu_prime_out) {
        return None;
    }
    let (grad_normed_claim, xc_claim) =
        reduce::verify_drmsnorm_reduce(rms, ns, grad_xc_claim, t, &proof.drms)?;
    let (gnu_claim, gng_claim) =
        reduce::verify_split_sum_claim(&grad_normed_claim, proof.gng_at, t);

    let (grad_gate_proj, wgate_claim) =
        reduce::verify_matmul_reduce_bt(ns, nf, nm, &gng_claim, t, &proof.bt_gate)?;
    let (grad_up_proj, wup_claim) =
        reduce::verify_matmul_reduce_bt(ns, nf, nm, &gnu_claim, t, &proof.bt_up)?;

    let (h_op_claim, grad_out_wg) =
        reduce::verify_outer_reduce(ns, nf, nm, &grad_w.down, t, &proof.wg_down)?;
    let (normed_g, grad_gate_wg) =
        reduce::verify_outer_reduce(ns, nm, nf, &grad_w.gate, t, &proof.wg_gate)?;
    let (normed_u, grad_up_wg) =
        reduce::verify_outer_reduce(ns, nm, nf, &grad_w.up, t, &proof.wg_up)?;

    let grad_gate_claim =
        reduce::verify_batch_claims(ns + nf, &[grad_gate_proj, grad_gate_wg], t, &proof.gate_batch)?;
    let grad_up_claim =
        reduce::verify_batch_claims(ns + nf, &[grad_up_proj, grad_up_wg], t, &proof.up_batch)?;

    let (grad_silu_claim, gate_dsilu) = crate::stark::train::ext::verify_dsilu_ext(
        ns + nf, deriv_table, silu_prime_out, &grad_gate_claim, t, &proof.dsilu,
    )?;
    let (grad_h_claim, silu_claim, up_claim) = reduce::verify_dmul_reduce(
        ns + nf, &grad_silu_claim, &grad_up_claim, t, &proof.dmul,
    )?;
    let (grad_out_bwd, wdown_claim) =
        reduce::verify_matmul_reduce_bt(ns, nm, nf, &grad_h_claim, t, &proof.bt_down)?;
    let grad_out_claim =
        reduce::verify_batch_claims(ns + nm, &[grad_out_wg, grad_out_bwd], t, &proof.grad_out_batch)?;

    let normed_claim =
        reduce::verify_batch_claims(ns + nm, &[normed_g, normed_u], t, &proof.normed_batch)?;

    Some(MlpBwdAdjointClaims {
        grad_out: grad_out_claim,
        xc: xc_claim,
        normed: normed_claim,
        gate: gate_dsilu,
        silu: silu_claim,
        up: up_claim,
        h_op: h_op_claim,
        wgate: wgate_claim,
        wup: wup_claim,
        wdown: wdown_claim,
    })
}

// ---------------------------------------------------------------------------
// T8 (TRAINING_SOUNDNESS_PLAN.md §5) — the MLP WEIGHT side: three masters
// closed commit-nothing.
//
// WHAT THIS ADDS TO T7. The adjoint spine above takes three `grad_W` claims as
// GIVEN and discharges them into the activations that produced them. T8 puts
// the other half of the diamond in place: those three claims now ARRIVE from
// `sgd_reduce`, i.e. from the post-update weights the optimizer actually
// published, and the fp8-view claims the spine hands back are converted into
// claims on the ONE committed fp32 master. After this increment a whole MLP
// optimizer step is closed:
//
//   W'  --sgd_reduce-->            master#sgd + grad_W
//   grad_W --outer_reduce-->       activations + gradients   (T7, unchanged)
//   {W_fp8#bwd, W_fp8#fwd} --fused tie--> master#tie
//   {master#tie, master#sgd} --Ligero open--> the committed master   ✅
//
// COMMIT-NOTHING ON THE WEIGHT SIDE (§4.1). Only the fp32 masters are
// committed — 7·L + 2 tensors for a whole model. The fp8 shadows the matmuls
// multiply by are never committed and never opened; every view of them is
// discharged by ONE point-independent cast reveal per master per step (#19).
// Copying the inference port here (a commitment per fp8 weight) would re-pay
// ~89 % of an inference-sized cost on EVERY optimizer step.
//
// WHY `sgd_reduce` ONLY BINDS ONCE BOTH HALVES ARE PRESENT. `verify_sgd_update_ext`
// is a total affine rearrangement of one free scalar (`resident::reduce::sgd_reduce`'s
// doc records the executed forgery). It is this unit that makes it mean
// something, in two independent ways: the revealed `grad_W(ρ)` is discharged by
// T7's `outer_reduce` against the real activations, AND the master claim it
// induces is checked against a COMMITMENT. Neither on its own is enough — a
// forger who solves `grad_w_at := (W(ρ) − W'(ρ))·lr⁻¹` beats the opening but
// then fails the outer sum-check, and a forger who reports a real gradient for
// a different `W'` beats the sum-check but then fails the opening.
//
// THE COST THIS UNIT MEASURES. The fused tie is the dominant reveal of a
// training step by an order of magnitude (T2: 20.81 GiB/step at 1B, 74 % of a
// 1.2 s/step budget, O(#params) not O(activation)). [`MlpBwdSgdProof::master_tie_bytes`]
// counts it off the EMITTED proof so the T2 projection is checked against a
// measurement, not against itself.
//
// THE LOGUP SEAM. The tie is routed through
// [`crate::cast::prove_chained_multi_ext_maybe_logup`] even though the fixed
// LogUp DECLINES every real master cast: `logup::prove_cast_via_logup_fixed`
// returns `None` as soon as two outputs carry different exponents, and an fp8
// shadow of any real weight tensor spans most of the fp8 exponent range. The
// decline is structural, not a tuning problem (T2's DECISION section), so the
// seam exists for a future floating-exponent argument, not for a flag flip.
// The returned claims are bit-identical either way.
// ---------------------------------------------------------------------------

/// One MLP weight on the TRAINING path.
pub struct MlpMasterWeight<'a> {
    /// The fp32 MASTER: wide field values, each an exact dyadic at
    /// [`MlpMasters::frac`]. The only committed weight object of a step.
    ///
    /// Host-side by necessity, not by omission: the tie REVEALS every element,
    /// so the master is forced across the bus whatever the prover does — the
    /// same argument `resident::attn::sound` makes for the host wide-exp provers.
    pub wide: &'a [B],
    /// The fp8 SHADOW (`wide` rounded). Its field image is the matrix the
    /// forward and the backward actually multiply by.
    pub fp8: &'a [crate::fp8::Fp8],
    /// Ligero prover state of `wide`.
    pub prover: &'a LigeroProverState<B>,
    /// fp8-view claims raised OUTSIDE this unit on the SAME transcript before it
    /// was entered — the forward chain's projection matmuls. They join the
    /// weight's fused tie, so one reveal discharges every view of the shadow.
    /// May be empty (a backward-only step); the plan's shape is one entry, the
    /// forward matmul, giving the `{W_fp8#bwd, W_fp8#fwd}` pair.
    pub fwd_views: &'a [EvalClaim<E>],
}

/// The three MLP masters plus the public optimizer parameters.
pub struct MlpMasters<'a> {
    pub gate: MlpMasterWeight<'a>,
    pub up: MlpMasterWeight<'a>,
    pub down: MlpMasterWeight<'a>,
    /// Shared frac of the three `wide` masters (a public proof parameter).
    pub frac: u32,
    /// The public learning rate.
    pub lr: B,
}

/// The three POST-UPDATE weight claims that drive a proven optimizer step. In
/// T14 their points are squeezed from the step's transcript (the D1 fix); here,
/// as in the host unit tests, the caller supplies them.
#[derive(Clone)]
pub struct MlpWPrimeClaims {
    pub gate: EvalClaim<E>,
    pub up: EvalClaim<E>,
    pub down: EvalClaim<E>,
}

/// Everything [`prove_mlp_bwd_sgd_sound`] emits.
pub struct MlpBwdSgdClaims {
    /// T7's output: the `grad_out` claim plus the forward-activation claims the
    /// layer must batch against its forward chain.
    pub adjoint: MlpBwdAdjointClaims,
    /// Per weight, the master claims the caller's ONE commitment must open at:
    /// the fused tie's point (post-reveal `ρ`) and the SGD split's point.
    pub master_gate: Vec<EvalClaim<E>>,
    pub master_up: Vec<EvalClaim<E>>,
    pub master_down: Vec<EvalClaim<E>>,
}

pub struct MlpBwdSgdProof {
    pub sgd_down: crate::stark::train::ext::SgdUpdateProofExt,
    pub sgd_gate: crate::stark::train::ext::SgdUpdateProofExt,
    pub sgd_up: crate::stark::train::ext::SgdUpdateProofExt,
    pub adjoint: MlpBwdAdjointProof,
    pub cast_gate: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    pub cast_up: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    pub cast_down: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    /// One Ligero opening per master claim, in list order.
    pub open_gate: Vec<LigeroProofExt>,
    pub open_up: Vec<LigeroProofExt>,
    pub open_down: Vec<LigeroProofExt>,
    /// The three fused ties' reveal volume, MEASURED off the emitted reveals.
    pub master_tie_bytes: usize,
    /// Every byte this unit's reveal-based steps move D→H (adjoint + ties + the
    /// three SGD scalars).
    pub reveal_bytes: usize,
}

/// Reveal volume of one MLP backward-SGD step: [`mlp_bwd_reveal_bytes`] plus the
/// three fused master ties (one record per parameter each — the O(#params) term
/// T2 found dominates a training step) plus one revealed `grad_W(ρ)` per weight.
pub fn mlp_bwd_sgd_reveal_bytes(dims: MlpHalfDims) -> usize {
    let w = 1usize << (dims.n_model_vars + dims.n_ff_vars);
    mlp_bwd_reveal_bytes(dims) + 3 * w * cast_proof_bytes_per_elem() + 3 * EXT_ELEM_BYTES
}

/// Reveal bytes of one cast discharge, read off what was actually emitted.
fn tie_reveal_bytes<T: crate::dyadic::Dyadic>(d: &crate::cast::ChainedMultiDischarge<T>) -> usize {
    match d {
        crate::cast::ChainedMultiDischarge::Reveal(p) => p.revealed.len() * cast_proof_bytes_per_elem(),
        // A committed LogUp reveals nothing (its cost is columns, not bytes) —
        // see T2's DECISION: it would ADD ~12 s/step of commitment at 1B.
        crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
    }
}

/// The multi-claim cast returns ONE in-claim replicated to the out-claim arity
/// ([`crate::cast::prove_chained_multi_ext`]: every view is discharged at the
/// same post-reveal `ρ`), so the master list would otherwise carry the same
/// point once per view and open it once per view. Collapse claims that are
/// bit-identical to one already in the list — prover and verifier apply this
/// identically, and it can only ever drop a duplicate, never a distinct point.
fn dedupe_claims(v: &mut Vec<EvalClaim<E>>) {
    let mut out: Vec<EvalClaim<E>> = Vec::with_capacity(v.len());
    for c in v.drain(..) {
        if !out.iter().any(|o| o.point == c.point && o.value == c.value) {
            out.push(c);
        }
    }
    *v = out;
}

/// Prove one MLP half's BACKWARD + SGD step: three `W'` claims in, three master
/// claim lists out, with T7's adjoint spine in the middle.
///
/// Order (the host's, `stark::mlp::backward_ext::prove_mlp_faithful_bwd_sgd_ext`):
/// the three SGD splits, then the adjoint chain that discharges their gradient
/// claims, then the three fused master ties, then the openings.
///
/// **CALLER OBLIGATION — seed `t` with the three master commitments before this
/// is entered.** The tie's master claim lands at `ρ`, a point squeezed from `t`
/// after the reveal; that squeeze binds `ρ` to the reveal but NOT to the
/// commitment unless the commitment is already in the transcript. This unit
/// deliberately does not absorb them itself (the layer/model level owns the
/// canonical anchor order — `resident::head::sound::seed_head_transcript`, and
/// `TRAINING_SOUNDNESS_PLAN.md` T14's "one Transcript seeded from EVERY
/// commitment"), which is the same split `prove_mlp_half_sound` above uses. The
/// gate does the seeding explicitly so the intended discipline is on the page.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_sgd_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    fwd: &MlpHalfWitness,
    bwd: &MlpHalfBwdWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    grad_out: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    masters: &MlpMasters<'_>,
    grad_xc_claim: &EvalClaim<E>,
    wprime: &MlpWPrimeClaims,
    t: &mut Transcript,
) -> (MlpBwdSgdClaims, MlpBwdSgdProof) {
    use crate::fp8::Fp8;
    let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);

    // 1. The SGD splits. Each yields a master claim at the W' point and a
    //    gradient claim that is VACUOUS until the spine below discharges it.
    let (master_down_sgd, gwd, sgd_down) =
        reduce::sgd_reduce(p, &bwd.grad_wdown, masters.lr, nf, nm, &wprime.down, t);
    let (master_gate_sgd, gwg, sgd_gate) =
        reduce::sgd_reduce(p, &bwd.grad_wgate, masters.lr, nm, nf, &wprime.gate, t);
    let (master_up_sgd, gwu, sgd_up) =
        reduce::sgd_reduce(p, &bwd.grad_wup, masters.lr, nm, nf, &wprime.up, t);

    // 2. T7's adjoint spine, driven by those three gradient claims.
    let grad_w = MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
    let (adjoint, adj_proof) = prove_mlp_bwd_adjoint_sound(
        p, fwd, bwd, w, grad_out, rms, dims, grad_xc_claim, &grad_w, t,
    );

    // 3. The FUSED master ties (#19): one point-independent reveal per weight
    //    converts every fp8-view claim into a master claim. Routed through the
    //    `maybe_logup` seam — which declines, see the module note.
    let tie = |m: &MlpMasterWeight<'_>, bwd_view: &EvalClaim<E>, n_vars: usize, t_: &mut Transcript| {
        assert_eq!(m.wide.len(), 1usize << n_vars, "master shape");
        assert_eq!(m.fp8.len(), m.wide.len(), "shadow shape");
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + m.fwd_views.len());
        views.push(bwd_view.clone());
        views.extend_from_slice(m.fwd_views);
        crate::profile::timed("mlp.master_tie", || {
            crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
                m.wide, m.fp8, n_vars, masters.frac, &views, t_,
            )
        })
    };
    let (mut master_gate, cast_gate) = tie(&masters.gate, &adjoint.wgate, nm + nf, t);
    let (mut master_up, cast_up) = tie(&masters.up, &adjoint.wup, nm + nf, t);
    let (mut master_down, cast_down) = tie(&masters.down, &adjoint.wdown, nf + nm, t);
    for l in [&mut master_gate, &mut master_up, &mut master_down] {
        dedupe_claims(l);
    }
    master_gate.push(master_gate_sgd);
    master_up.push(master_up_sgd);
    master_down.push(master_down_sgd);

    // 4. Open the ONE committed master at every point of its list.
    let open_all = |prover: &LigeroProverState<B>, list: &[EvalClaim<E>], t_: &mut Transcript| {
        list.iter()
            .map(|c| {
                let (v, o) = crate::profile::timed("pcs.open", || pcs.open_ext(prover, &c.point, t_));
                debug_assert_eq!(v, c.value, "master opening must reproduce the claimed value");
                o
            })
            .collect::<Vec<_>>()
    };
    let open_gate = open_all(masters.gate.prover, &master_gate, t);
    let open_up = open_all(masters.up.prover, &master_up, t);
    let open_down = open_all(masters.down.prover, &master_down, t);

    let master_tie_bytes =
        tie_reveal_bytes(&cast_gate) + tie_reveal_bytes(&cast_up) + tie_reveal_bytes(&cast_down);
    let reveal_bytes = adj_proof.reveal_bytes + master_tie_bytes + 3 * EXT_ELEM_BYTES;
    (
        MlpBwdSgdClaims { adjoint, master_gate, master_up, master_down },
        MlpBwdSgdProof {
            sgd_down,
            sgd_gate,
            sgd_up,
            adjoint: adj_proof,
            cast_gate,
            cast_up,
            cast_down,
            open_gate,
            open_up,
            open_down,
            master_tie_bytes,
            reveal_bytes,
        },
    )
}

/// The three weights' externally-raised fp8-view claims (gate, up, down), in the
/// order the prover was given them — see [`MlpMasterWeight::fwd_views`].
pub type MlpFwdViews<'a> = (&'a [EvalClaim<E>], &'a [EvalClaim<E>], &'a [EvalClaim<E>]);

/// Verifier for [`prove_mlp_bwd_sgd_sound`].
///
/// `fwd_views` must be the fp8-view claims the caller's forward chain produced,
/// in the same order the prover was given them — the verifier re-derives them
/// from its own replay of that chain, never from the proof.
///
/// The tamper this unit is responsible for catching is a lie about `W'`, and it
/// is caught at the master OPENING (`verify_sgd_update_ext` is total, by
/// design): a wrong `W'` value induces a master claim that misses the committed
/// master's MLE at that point.
///
/// `silu_prime_out` is passed straight to [`verify_mlp_bwd_adjoint_sound`] — see
/// there for why the derivative table must be bound to a public spec.
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_bwd_sgd_sound(
    pcs: &LigeroPcs,
    master_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment), // gate, up, down
    fwd_views: MlpFwdViews<'_>,
    lr: B,
    master_frac: u32,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    deriv_table: &Table<B>,
    grad_xc_claim: &EvalClaim<E>,
    wprime: &MlpWPrimeClaims,
    t: &mut Transcript,
    proof: &MlpBwdSgdProof,
    silu_prime_out: &dyn Fn(B) -> B,
) -> Option<MlpBwdSgdClaims> {
    use crate::fp8::Fp8;
    let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);
    let (gate_c, up_c, down_c) = master_c;

    let (master_down_sgd, gwd) = reduce::verify_sgd_reduce(lr, &wprime.down, t, &proof.sgd_down);
    let (master_gate_sgd, gwg) = reduce::verify_sgd_reduce(lr, &wprime.gate, t, &proof.sgd_gate);
    let (master_up_sgd, gwu) = reduce::verify_sgd_reduce(lr, &wprime.up, t, &proof.sgd_up);

    let grad_w = MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
    let adjoint = verify_mlp_bwd_adjoint_sound(
        rms, dims, deriv_table, grad_xc_claim, &grad_w, t, &proof.adjoint, silu_prime_out,
    )?;

    let tie = |bwd_view: &EvalClaim<E>,
               extra: &[EvalClaim<E>],
               n_vars: usize,
               discharge: &crate::cast::ChainedMultiDischarge<Fp8>,
               t_: &mut Transcript| {
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extra.len());
        views.push(bwd_view.clone());
        views.extend_from_slice(extra);
        crate::cast::verify_chained_multi_ext_maybe_logup::<Fp8>(
            &views, n_vars, master_frac, t_, discharge,
        )
        .ok()
    };
    let mut master_gate = tie(&adjoint.wgate, fwd_views.0, nm + nf, &proof.cast_gate, t)?;
    let mut master_up = tie(&adjoint.wup, fwd_views.1, nm + nf, &proof.cast_up, t)?;
    let mut master_down = tie(&adjoint.wdown, fwd_views.2, nf + nm, &proof.cast_down, t)?;
    for l in [&mut master_gate, &mut master_up, &mut master_down] {
        dedupe_claims(l);
    }
    master_gate.push(master_gate_sgd);
    master_up.push(master_up_sgd);
    master_down.push(master_down_sgd);

    // The master anchor: ONE commitment, opened at every claim point.
    let opens_ok = |c: &LigeroCommitment, list: &[EvalClaim<E>], os: &[LigeroProofExt], t_: &mut Transcript| {
        if list.len() != os.len() {
            return false;
        }
        let r: Vec<bool> = list
            .iter()
            .zip(os)
            .map(|(cl, o)| pcs.verify_ext(c, &cl.point, cl.value, o, nm + nf, t_))
            .collect();
        r.into_iter().all(|x| x)
    };
    if !opens_ok(gate_c, &master_gate, &proof.open_gate, t) {
        return None;
    }
    if !opens_ok(up_c, &master_up, &proof.open_up, t) {
        return None;
    }
    if !opens_ok(down_c, &master_down, &proof.open_down, t) {
        return None;
    }

    Some(MlpBwdSgdClaims { adjoint, master_gate, master_up, master_down })
}

// ---------------------------------------------------------------------------
// The measurement this increment exists for.
// ---------------------------------------------------------------------------

/// Reveal-volume projection for one MLP half at the given dims — the D→H bytes
/// the reveal-based sub-arguments move, plus the public SiLU table that must be
/// transmitted with the proof. All three terms scale with the ACTIVATION.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevealProjection {
    /// `(sign, magnitude, target)` per `x2` element.
    pub cast_bytes: usize,
    /// **The OPERAND EDGE** (`CODESIGN_ARCHITECTURE.md` §2.1): `(sign,
    /// magnitude, target)` per `h` element for the `h_op = fp8(h)` cast reveal.
    ///
    /// The price of the edge, stated: it is an `s·d_ff` reveal against
    /// [`Self::cast_bytes`]'s `s·d_model`, i.e. `d_ff/d_model` — 4× at Llama
    /// shapes — bigger than the `x2` cast, though the fp8 target is 1 byte where
    /// bf16 is 2. At real 1B dims (s 32, d_ff 8192) that is ~2.5 MiB/layer, ~7%
    /// on top of the whole model's measured 626 MiB. Bought: the real
    /// checkpoint's `mlp out` wall (STATUS.md Table 3) and a `mlp.out` exponent
    /// that is now checked by EQUALITY. It dies with the rest of the reveal layer
    /// under a committed LogUp.
    pub h_cast_bytes: usize,
    /// One gather index per `gate` element.
    pub lookup_bytes: usize,
    /// The public table (input + output field element per unique gate value);
    /// worst case every gate value is distinct.
    pub table_bytes: usize,
}

impl RevealProjection {
    pub fn total(&self) -> usize {
        self.cast_bytes + self.h_cast_bytes + self.lookup_bytes + self.table_bytes
    }
}

/// Project the per-MLP-half reveal volume at the given dims (worst-case table:
/// all `s·d_ff` gate values distinct, which is what random activations give).
pub fn reveal_projection(dims: MlpHalfDims) -> RevealProjection {
    let (s, dm, dff) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
    RevealProjection {
        // The Fiat-Shamir RECORD, matching what `resident::reduce`'s ledger
        // counts (`cast::REVEAL_RECORD_LEN`). It used to be
        // `1 + 8 + size_of::<T>()` = 12 B, the D→H transfer width, and
        // `mlp_half_chains_to_x2_and_verifies` compares the two — so this moved
        // with the ledger fix rather than being left to disagree with it.
        cast_bytes: s * dm * crate::cast::reveal_record_len::<Bf16>(),
        h_cast_bytes: s * dff * crate::cast::reveal_record_len::<Fp8>(),
        // Packed to the table's own width; the worst-case table this projection
        // assumes (all distinct) is `s·d_ff` wide, so this is `perm_index_bytes`
        // of that, not a fixed 8.
        lookup_bytes: crate::lookup::perm_reveal_bytes(s * dff, s * dff),
        table_bytes: s * dff * 2 * 8,
    }
}

/// INVENTORY-BASED projection of the ATTENTION half's reveal volume (that half
/// is NOT built yet — this counts the reveal-based steps its forward already
/// performs, so the decision has both halves in view).
///
/// Per layer the resident attention forward
/// ([`crate::resident::model::faithful_inference`]) performs: one fp8 cast of `n1`
/// (`s×dm`); per kv-group a K and a V fp8 cast (`s×dh` each); per q-head a Q fp8
/// cast (`s×dh`), a `wide_exp` over the score matrix (`s×s`), a per-row
/// denominator reveal, and a requant `q`/`rem` reveal (`s×dm`, two base elements
/// each — the term the harness ALREADY counts in `reveal_d2h_bytes`); and one
/// bf16 cast of `x2` (`s×dm`). The requant term dominates: it is per-head.
pub fn attention_reveal_projection(
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
) -> usize {
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let cast_elem = 1 + 8 + 2; // (sign, magnitude, quantized target)
    let n1 = s * dm * cast_elem;
    let kv = n_kv_heads * 2 * (s * dh * cast_elem);
    let per_head = s * dh * cast_elem            // Q cast
        + s * s * cast_elem                      // wide_exp reveal
        + s * 16                                 // per-row denominators (u128)
        + s * dm * 2 * 8; // requant q + rem (the dominant term)
    let x2 = s * dm * cast_elem;
    n1 + kv + n_q_heads * per_head + x2
}

// ---------------------------------------------------------------------------
// T2 (TRAINING_SOUNDNESS_PLAN.md §4.2) — the TRAINING reveal projection.
//
// The inference projection above says: reveals scale with the ACTIVATION, so
// bus time is not the blocker and proof size is. A proven SGD STEP breaks that,
// because the fp32-master ↔ fp8 shadow tie
// (`cast::prove_chained_multi_ext::<Fp8>`, the #19 fused tie) reveals ONE record
// per WEIGHT ELEMENT, every step — weight commits amortize for inference but are
// re-paid per optimizer step, and so is this reveal.
//
// Everything below is arithmetic over the ACTUAL reveal encodings:
//   * cast tie   — `cast::REVEAL_RECORD_LEN` (the FS preimage / proof record) and
//                  `resident::reduce::cast_reduce`'s D→H ledger `1+8+size_of::<T>()`;
//   * d-RMSNorm  — `stark::train::ext::DrmsNormMatrixProofExt` (per-ROW, O(rows));
//   * d-softmax  — `stark::train::ext::DsoftmaxProofExt` (per-ROW, O(rows));
//   * SGD        — `stark::train::ext::SgdUpdateProofExt` (ONE GF(p²) scalar/tensor);
//   * CE head    — `stark::wide_exp_ext::WideExpMatrixProofExt` deltas +
//                  `stark::requant_ext::SoftmaxRequantProofExt` q/rem.
// ---------------------------------------------------------------------------

/// Bytes one revealed cast record occupies IN THE PROOF (and in the Fiat-Shamir
/// preimage): `cast::reveal_record_len::<T>()` = the centred wide value (8 B) ‖
/// the target's packed encoding. It is 9 B for the FP8 master tie every
/// training projection below is denominated in; it was a flat 18 before the
/// cast-record compaction.
pub fn cast_proof_bytes_per_elem() -> usize {
    crate::cast::reveal_record_len::<Fp8>()
}

/// Bytes per cast record as the RESIDENT ledger counts the D→H transfer
/// ([`crate::resident::reduce::cast_reduce`]: `1 + 8 + size_of::<T>()`).
pub fn cast_d2h_bytes_per_elem<T>() -> usize {
    1 + 8 + std::mem::size_of::<T>()
}

/// Host RAM one reveal record occupies for as long as the proof holds it
/// (`CastProof::revealed: Vec<(bool, u64, T)>`, with alignment padding).
pub fn cast_ram_bytes_per_elem<T>() -> usize {
    std::mem::size_of::<(bool, u64, T)>()
}

/// The bus floor of a cast tie regardless of encoding: the wide (master) tensor
/// must be materialized off the device to state the rounding — 8 B per element.
pub const WIDE_ELEM_BYTES: usize = 8;

/// One GF(p²) element in a proof (two base field elements).
pub const EXT_ELEM_BYTES: usize = crate::goldilocks::EXT_DEGREE * 8;

/// Per-ROW bytes revealed by `stark::train::ext::DrmsNormMatrixProofExt`: `sum_sq`
/// (8) + `r_magnitude` (8) + `dot` (8). O(rows), NOT O(2ⁿ) — the pleasant case.
/// (The 13 B/row rsqrt residual certificate is gone: the verifier recomputes the
/// residual from `r_magnitude` and `sum_sq` — see `reduce::check_rsqrt_approx`.)
pub const DRMSNORM_ROW_BYTES: usize = 8 + 8 + 8;

/// Per-ROW bytes revealed by `stark::train::ext::DsoftmaxProofExt`: `dot` (8).
pub const DSOFTMAX_ROW_BYTES: usize = 8;

/// Per-ELEMENT bytes revealed by `stark::requant_ext::SoftmaxRequantProofExt`:
/// ONE field element, the recombination `z = q·D + rem`.
///
/// It was `q` (8) + `rem_sign` (1) + `rem_mag` (8) = 17 — a third denominator
/// again, since the Fiat-Shamir image spent a whole 8-byte element on that sign
/// bit and so charged 24. The reveal is now one element and all three
/// denominators agree.
pub const REQUANT_ELEM_BYTES: usize = 8;

/// The shape of one proven SGD step at model scale. Dims are log2 except the
/// head/layer counts.
#[derive(Clone, Copy, Debug)]
pub struct TrainingRevealDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    /// PADDED vocab (the cast/lookup arguments are over 2ⁿ tensors).
    pub n_vocab_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub layers: usize,
    /// Tied embed/unembed (true for Llama-3.2-1B): ONE master, ONE cast tie.
    pub tied_embedding: bool,
}

impl TrainingRevealDims {
    /// Llama-3.2-1B: 16 layers, d_model 2048, d_ff 8192, head_dim 64, 32 q-heads
    /// / 8 kv-groups, vocab 128256 → padded 2^17, a 2^5 = 32-position window.
    pub fn llama_3_2_1b() -> Self {
        TrainingRevealDims {
            n_s_vars: 5,
            n_model_vars: 11,
            n_ff_vars: 13,
            n_dim_vars: 6,
            n_vocab_vars: 17,
            n_q_heads: 32,
            n_kv_heads: 8,
            layers: 16,
            tied_embedding: true,
        }
    }
}

/// One master tensor family and the element count of ONE of its cast ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasterTie {
    pub name: &'static str,
    /// How many tensors of this shape the step updates.
    pub count: usize,
    /// Elements in ONE such tensor (= records in ONE cast reveal).
    pub elems: usize,
}

/// Reveal volume of one proven SGD STEP. Every field is per-step; nothing here
/// amortizes within a step (`TRAINING_SOUNDNESS_PLAN.md` §4).
#[derive(Clone, Debug)]
pub struct TrainingRevealProjection {
    /// Padded parameter count over every tensor the step updates.
    pub params: usize,
    /// Cast ties per step (one fused tie per master tensor).
    pub master_tensors: usize,
    pub per_tensor: Vec<MasterTie>,
    /// Master tie as PROOF bytes (`cast_proof_bytes_per_elem()` per element).
    pub master_tie_proof_bytes: usize,
    /// Master tie as the resident D→H ledger counts it.
    pub master_tie_d2h_bytes: usize,
    /// Master tie as host RAM the proof holds.
    pub master_tie_ram_bytes: usize,
    /// The irreducible bus term: materializing the wide masters (8 B/element).
    pub master_wide_d2h_bytes: usize,
    pub drmsnorm_invocations: usize,
    pub drmsnorm_bytes: usize,
    pub dsoftmax_invocations: usize,
    pub dsoftmax_bytes: usize,
    /// One revealed `grad_W(ρ)` per master tensor.
    pub sgd_scalars: usize,
    pub sgd_bytes: usize,
    /// CE head: wide-exp digits + requant q/rem + the onehot scalar.
    pub ce_head_bytes: usize,
    /// The FORWARD capture's activation reveals (the inference term, re-paid per
    /// step). The backward's own cast VJPs add a comparable O(activation) term,
    /// counted separately by [`Self::activation_bytes_fwd_bwd`].
    pub fwd_activation_bytes: usize,
}

impl TrainingRevealProjection {
    /// Forward + backward activation reveals. The backward is charged at 1× the
    /// forward: each forward operand cast has a VJP cast of the same shape
    /// (`TRAINING_SOUNDNESS_PLAN.md` T9), so this is an estimate, flagged as one.
    pub fn activation_bytes_fwd_bwd(&self) -> usize {
        2 * self.fwd_activation_bytes
    }

    /// Every per-step reveal that is NOT the master tie.
    pub fn non_master_bytes(&self) -> usize {
        self.drmsnorm_bytes
            + self.dsoftmax_bytes
            + self.sgd_bytes
            + self.ce_head_bytes
            + self.activation_bytes_fwd_bwd()
    }

    pub fn total_proof_bytes(&self) -> usize {
        self.master_tie_proof_bytes + self.non_master_bytes()
    }

    /// How many times the master tie outweighs every other per-step reveal.
    ///
    /// This doubles as the **crossover batch size**: every other reveal scales
    /// with the batch (activations, CE head, the per-row VJP reveals) while the
    /// tie is paid once per STEP, so at a data-parallel batch of this many
    /// sequences the tie stops being the dominant reveal term. That is the one
    /// lever available without changing the discharge.
    pub fn dominance_ratio(&self) -> f64 {
        self.master_tie_proof_bytes as f64 / self.non_master_bytes() as f64
    }
}

/// Seconds to move `bytes` at `gb_per_s` (decimal GB/s, the PCIe convention).
pub fn d2h_secs(bytes: usize, gb_per_s: f64) -> f64 {
    bytes as f64 / (gb_per_s * 1e9)
}

/// Project the per-STEP reveal volume of a proven training step (T2).
///
/// Weight side: the resident training port keeps every fp8 shadow virtual and
/// discharges it with the FUSED master tie (§4.1), so each master tensor pays
/// exactly ONE point-independent cast reveal per step — `#params` records,
/// independent of how many fp8-view claims the step raises and independent of
/// the sequence length.
pub fn training_reveal_projection(d: TrainingRevealDims) -> TrainingRevealProjection {
    let (s, dm, dff, dh, voc) = (
        1usize << d.n_s_vars,
        1usize << d.n_model_vars,
        1usize << d.n_ff_vars,
        1usize << d.n_dim_vars,
        1usize << d.n_vocab_vars,
    );

    // --- the master tie: one fused cast reveal per master tensor per step ---
    let mut per_tensor = vec![
        MasterTie { name: "Wq (per q-head)", count: d.layers * d.n_q_heads, elems: dm * dh },
        MasterTie { name: "Wo (per q-head)", count: d.layers * d.n_q_heads, elems: dh * dm },
        MasterTie { name: "Wk (per kv-grp)", count: d.layers * d.n_kv_heads, elems: dm * dh },
        MasterTie { name: "Wv (per kv-grp)", count: d.layers * d.n_kv_heads, elems: dm * dh },
        MasterTie { name: "Wgate", count: d.layers, elems: dm * dff },
        MasterTie { name: "Wup", count: d.layers, elems: dm * dff },
        MasterTie { name: "Wdown", count: d.layers, elems: dff * dm },
        MasterTie { name: "E (embed/unembed)", count: 1, elems: voc * dm },
    ];
    if !d.tied_embedding {
        per_tensor.push(MasterTie { name: "W_unemb (untied)", count: 1, elems: voc * dm });
    }
    let params: usize = per_tensor.iter().map(|m| m.count * m.elems).sum();
    let master_tensors: usize = per_tensor.iter().map(|m| m.count).sum();

    // --- the O(rows) hybrid reveals ---
    // d-RMSNorm: two per layer (attn-norm + mlp-norm) + the head's final norm.
    let drmsnorm_invocations = 2 * d.layers + 1;
    let drmsnorm_bytes = drmsnorm_invocations * (s * DRMSNORM_ROW_BYTES + EXT_ELEM_BYTES);
    // d-softmax: the attention VJP, one per q-head per layer (the LM-head loss
    // gradient goes through `prove_ce_grad_ext`, not `prove_dsoftmax_matrix_ext`).
    let dsoftmax_invocations = d.layers * d.n_q_heads;
    let dsoftmax_bytes = dsoftmax_invocations * (s * DSOFTMAX_ROW_BYTES + EXT_ELEM_BYTES);
    // SGD: one revealed grad_W(ρ) per master tensor.
    let sgd_scalars = master_tensors;
    let sgd_bytes = sgd_scalars * EXT_ELEM_BYTES;

    // --- the CE head (full-vocab, per step) ---
    let ce_elems = s * voc;
    let ce_head_bytes = s * 8                                   // wide-exp per-row s_max
        + ce_elems * 8                                          // wide-exp deltas (ONE u64 each)
        + ce_elems * REQUANT_ELEM_BYTES                         // softmax requant z
        + EXT_ELEM_BYTES; // onehot_at

    // --- the forward capture's activation reveals (the inference term) ---
    let mlp = reveal_projection(MlpHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
    });
    let attn = attention_reveal_projection(
        d.n_s_vars, d.n_model_vars, d.n_dim_vars, d.n_q_heads, d.n_kv_heads,
    );
    let fwd_activation_bytes = d.layers * (mlp.total() + attn);

    TrainingRevealProjection {
        params,
        master_tensors,
        per_tensor,
        master_tie_proof_bytes: params * cast_proof_bytes_per_elem(),
        master_tie_d2h_bytes: params * cast_d2h_bytes_per_elem::<crate::fp8::Fp8>(),
        master_tie_ram_bytes: params * cast_ram_bytes_per_elem::<crate::fp8::Fp8>(),
        master_wide_d2h_bytes: params * WIDE_ELEM_BYTES,
        drmsnorm_invocations,
        drmsnorm_bytes,
        dsoftmax_invocations,
        dsoftmax_bytes,
        sgd_scalars,
        sgd_bytes,
        ce_head_bytes,
        fwd_activation_bytes,
    }
}

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// THE COMMITTED MLP-LOOKUP DISCHARGE — its own gates
// ---------------------------------------------------------------------------
//
// A separate module because `activation_leak.rs` (the extraction harness) is
// another agent's file this pass: every assertion this increment needs lives
// here instead.
#[cfg(test)]
mod committed_mlp_lookup_tests {
    use super::tests::*;
    use super::*;
    use crate::gpu_pipeline::GpuPipeline;
    use crate::hash_pcs::LigeroPcs;
    use crate::matmul::EvalClaim;
    use crate::sumcheck_ext::eval_base_at_ext as ev;
    use crate::transcript::Transcript;
    use ark_std::test_rng;
    use zkml_reduction::cast::CommittedCastOverride;
    use zkml_reduction::resident::mlp::sound::CommittedMlpLookupOverride;

    /// One arm's whole run: the forward, the proof, and everything a verifier is
    /// handed. `ccast_min_vars` turns Design L on for this thread at a size gate
    /// low enough for the fixture (the `activation_leak` precedent).
    struct Arm {
        wit: MlpHalfWitness,
        proof: MlpHalfProof,
        out_claim: EvalClaim<E>,
        silu: Vec<B>,
        logits_stand_in: Vec<B>,
        gate_frac: u32,
        /// The size gate the arm was PROVED at. The verifier has to run under the
        /// same one — `committed_cast_discharge` is a function of the PROCESS,
        /// and a thread-local override that reached only the prover would make
        /// every gate below read "refused" for the wrong reason.
        ccast_min_vars: Option<usize>,
        version: u32,
    }

    fn run(v: u32, ccast_min_vars: Option<usize>) -> (Arm, GpuPipeline, LigeroPcs) {
        let _arm = CommittedMlpLookupOverride::on(v);
        let _c = ccast_min_vars.map(CommittedCastOverride::on);
        let fx = edge_fixture();
        let dims = fx.dims;
        let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
        let (dm, dff) = (1usize << nm, 1usize << nf);
        let mut rng = test_rng();
        let x2_frac = fx.rms.in_frac;
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&fx.x2);
        let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
        let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
        let down_w = commit_w(&pcs, &mut p, &fx.wd, nf + nm);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };

        // TWO PASSES, because `gate_frac` is a function of the weights and the
        // row scale, not of the spec: pass one learns it, pass two runs the real
        // public SiLU spec at it. Production does the same (the training path's
        // `model_silu_index_spec` reads it off the captures).
        let probe = {
            let stub = |v: B| -> B { silu_spec_stub(v) };
            mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &stub)
        };
        let gate_frac = probe.gate_frac;
        let idx = SiluIndexSpec { gate_frac, gate_shift: 0 };
        let silu_out = silu_spec_public::<Fp8>(idx);
        let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &silu_out);

        let out_h = p.materialize(&wit.out);
        let out_pt = rand_point(ns + nm, &mut rng);
        let out_claim = EvalClaim { value: ev(&out_h, &out_pt), point: out_pt };
        let mut t = Transcript::new(b"committed-mlp-lookup");
        let none = MlpFwdExtras::default();
        let (_fc, proof) = prove_mlp_half_sound_general(
            &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims, &out_claim,
            &x2_dev, &none, &mut t,
        );
        let silu = p.materialize(&wit.silu);
        (
            Arm {
                wit,
                proof,
                out_claim,
                silu,
                logits_stand_in: out_h,
                gate_frac,
                ccast_min_vars,
                version: v,
            },
            p,
            pcs,
        )
    }

    /// Verify an arm's proof, with the flag and the statement table the caller
    /// chooses — every negative gate below is one substitution away from this.
    fn verify(a: &Arm, pcs: &LigeroPcs, v: u32, table: &Table<B>) -> bool {
        let _arm = CommittedMlpLookupOverride::on(v);
        let _c = a.ccast_min_vars.map(CommittedCastOverride::on);
        let fx = edge_fixture();
        let dims = fx.dims;
        let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);
        let (dm, dff) = (1usize << nm, 1usize << nf);
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let mut p = GpuPipeline::new();
        let gate_w = commit_w(pcs, &mut p, &wg, nm + nf);
        let up_w = commit_w(pcs, &mut p, &wu, nm + nf);
        let down_w = commit_w(pcs, &mut p, &fx.wd, nf + nm);
        let silu_out = silu_spec_public::<Fp8>(SiluIndexSpec { gate_frac: a.gate_frac, gate_shift: 0 });
        let mut vt = Transcript::new(b"committed-mlp-lookup");
        verify_mlp_half_sound_general(
            pcs,
            &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
            &fx.rf,
            table,
            fx.rms.in_frac,
            dims,
            &a.out_claim,
            &MlpFwdExtras::default(),
            &mut vt,
            &a.proof,
            &silu_out,
        )
        .is_some()
    }

    /// **THE POSITIVE GATE, and the shape of the swap.** The arm proves and
    /// verifies; the gather table stops being the data; the MODEL does not move.
    #[test]
    fn the_committed_arm_proves_verifies_and_leaves_the_model_alone() {
        let (off, _p0, pcs) = run(0, None);
        let (on, _p1, _) = run(1, Some(4));

        // The reveal arm's table IS the pre-activations, which is the channel.
        assert!(
            off.table_inputs_are_the_gate(),
            "the reveal arm's gather table must be the witness's own gate values, or the \
             baseline this arm is measured against is not the shipping one"
        );
        // The committed arm's is the fp8 alphabet — 255 rows, not `s·d_ff`.
        assert_eq!(
            on.wit.table.inputs.len(),
            255,
            "the derived table is the fp8 alphabet with the ±0 pair collapsed"
        );
        // The swap is a CONSTANT against a term LINEAR in `s·d_ff`. At this
        // 32-element fixture the constant is bigger, and saying so is the honest
        // form of the claim: the reveal arm's table is `min(distinct, s·d_ff)`
        // rows and reaches 640 MiB/layer at the reference shape, the derived one
        // is 255 rows at every shape.
        assert_eq!(
            off.wit.table.inputs.len(),
            17,
            "the reveal arm's table is the fixture's distinct pre-activations"
        );
        assert!(
            on.wit.table.inputs.len() * 4 < (1usize << 25),
            "the derived table does not grow with the shape"
        );
        assert!(!on.table_inputs_are_the_gate(), "the derived table must not be the data");

        // THE MODEL DOES NOT MOVE. Compared on the buffers, never on a
        // Fiat-Shamir point evaluation (#41 §5b's `logits_value` trap).
        assert_eq!(on.silu, off.silu, "the gather's OUTPUT is the same buffer on both arms");
        assert_eq!(
            on.logits_stand_in, off.logits_stand_in,
            "the MLP half's output must be bit-identical across the flag"
        );

        // …and the transcript DOES move, which is why the flag is class S.
        let gc = on.proof.gate_cast.as_ref().expect("the committed arm carries the gate cast");
        assert!(
            gc.cast.committed.is_some() && gc.cast.cast.revealed.is_empty(),
            "with `ZKML_COMMITTED_CAST` on and the size gate lowered, the gate cast must take              DESIGN L — the reveal arm would put `gate` back on the wire in full"
        );
        assert!(off.proof.gate_cast.is_none(), "the reveal arm does not");
        assert!(verify(&on, &pcs, 1, &on.wit.table), "the committed arm must verify");
        assert!(verify(&off, &pcs, 0, &off.wit.table), "the reveal arm must still verify");
    }

    impl Arm {
        /// Is this arm's gather table the witness's own pre-activations? The
        /// reveal arm's is, by construction; that is the extraction channel.
        fn table_inputs_are_the_gate(&self) -> bool {
            let mut sorted = self.gate_host();
            use ark_ff::PrimeField as _;
            sorted.sort_by(|a, b| a.into_bigint().cmp(&b.into_bigint()));
            sorted.dedup();
            sorted == self.wit.table.inputs
        }
        fn gate_host(&self) -> Vec<B> {
            let mut p = GpuPipeline::new();
            p.materialize(&self.wit.gate)
        }
    }

    /// **VERSION 2 — the committed lookup.** Proves, verifies, and the `perm`
    /// is GONE: the only table-sized object left is the 255 multiplicities, and
    /// they say how often each ROW was used, not which position used it.
    ///
    /// The model still does not move.
    #[test]
    fn version_two_removes_the_perm_and_leaves_the_model_alone() {
        let (v0, _p0, pcs) = run(0, None);
        let (v2, _p2, _) = run(2, Some(4));
        let gl = v2.proof.gate_logup.as_ref().expect("v2 carries the committed lookup");
        assert!(v2.proof.lookup.lookup.perm.is_empty(), "v2 has no gather permutation");
        assert!(!v0.proof.lookup.lookup.perm.is_empty(), "…and v0 does");
        assert_eq!(
            gl.logup.multiplicities.len(),
            v2.wit.table.inputs.len(),
            "one multiplicity per DERIVED table row, and nothing per element"
        );
        assert_eq!(gl.logup.multiplicities.iter().sum::<u64>(), v2.silu.len() as u64);
        assert_eq!(v2.silu, v0.silu, "the gather's output is the same buffer");
        assert_eq!(v2.logits_stand_in, v0.logits_stand_in, "the half's output is bit-identical");
        assert!(verify(&v2, &pcs, 2, &v2.wit.table), "v2 must verify");

        // …and a perm smuggled back in is REFUSED, not ignored. A field the
        // verifier never reads is a field a prover can use as a side channel:
        // this one would be exactly the 8-bits-per-element rank reveal version 2
        // exists to remove.
        let mut smuggled = v2;
        smuggled.proof.lookup.lookup.perm = vec![0usize; 1 << (4 + 3)];
        assert!(
            !verify(&smuggled, &pcs, 2, &smuggled.wit.table),
            "a non-empty perm on version 2 must be refused"
        );
    }

    /// **NEGATIVE 5 — the anchor's TWO openings, one each.** `silu` is committed
    /// once and opened at two points squeezed on opposite sides of the LogUp;
    /// each opening carries a different half of the statement, and bending
    /// either is refused.
    ///
    /// Dies at: the VERIFIER, in `verify_gate_logup` — at the first
    /// `pcs.verify_ext` for the incoming claim, at the second for `silu(pt_b)`.
    #[test]
    fn bending_either_anchor_opening_is_refused() {
        let (mut v2, _p, pcs) = run(2, Some(4));
        assert!(verify(&v2, &pcs, 2, &v2.wit.table), "control verifies");

        // (a) `silu(pt_b)`, the one handed scalar. Move it and the DERIVED
        //     `gate_q` claim moves with it — which is the point of deriving it —
        //     but the opening no longer checks.
        let honest_b = v2.proof.gate_logup.as_ref().unwrap().silu_at_b;
        v2.proof.gate_logup.as_mut().unwrap().silu_at_b = honest_b + E::from(1u64);
        assert!(!verify(&v2, &pcs, 2, &v2.wit.table), "a bent silu(pt_b) must be refused");
        v2.proof.gate_logup.as_mut().unwrap().silu_at_b = honest_b;

        // (b) the incoming-claim opening. Nothing is handed here at all — the
        //     verifier checks the opening against the claim's OWN value — so the
        //     forgery has to be the opening itself. Swapping the arm's own two
        //     openings is the sharpest form: both are honest openings of the
        //     same committed column, at the WRONG points.
        {
            let gl = v2.proof.gate_logup.as_mut().unwrap();
            std::mem::swap(&mut gl.silu_at_in, &mut gl.silu_at_b_proof);
        }
        assert!(
            !verify(&v2, &pcs, 2, &v2.wit.table),
            "two honest openings at each other's points must be refused"
        );
    }

    /// **NEGATIVE 6 — the LogUp binds the PAIR.** A multiplicity vector that is
    /// not the honest one is refused, and so is a `silu` that is not the public
    /// table's output at the gate's own bin.
    ///
    /// Dies at: the VERIFIER, in `verify_logup_virtual_ext` — the multiplicities
    /// lead the absorb, so a moved count moves α and the whole instance.
    #[test]
    fn a_moved_multiplicity_is_refused() {
        let (mut v2, _p, pcs) = run(2, Some(4));
        assert!(verify(&v2, &pcs, 2, &v2.wit.table), "control verifies");
        let m = &mut v2.proof.gate_logup.as_mut().unwrap().logup.multiplicities;
        let j = m.iter().position(|&c| c > 0).expect("some row is used");
        let k = m.iter().position(|&c| c == 0).expect("some row is not");
        m[j] -= 1;
        m[k] += 1;
        assert!(
            !verify(&v2, &pcs, 2, &v2.wit.table),
            "moving one hit from a used row to an unused one must be refused"
        );
    }

    /// **NEGATIVE 7 — a `silu` that is not the table's output is not PROVABLE.**
    /// The multiplicity probe refuses an off-table pair before an instance
    /// exists, so this forgery dies at COMPLETENESS, not at the verifier — the
    /// distinction #15's tests kept and this one keeps too.
    #[test]
    #[should_panic(expected = "every (gate_q, silu) pair is a row of the derived table")]
    fn an_off_table_pair_cannot_be_proved_at_all() {
        let _arm = CommittedMlpLookupOverride::on(2);
        let _c = CommittedCastOverride::on(4);
        let (arm, mut p, pcs) = {
            let (a, p, pcs) = run(2, Some(4));
            (a, p, pcs)
        };
        // One `silu` element bumped off the table, everything else honest.
        let mut silu = p.materialize(&arm.wit.silu);
        silu[0] += B::from(1u64);
        // An HONEST claim about the bent buffer, so the anchor's own discharge
        // assert is satisfied and the probe is what refuses.
        let nv = (silu.len() as u64).trailing_zeros() as usize;
        let point = vec![E::from(3u64); nv];
        let claim = EvalClaim { value: ev(&silu, &point), point };
        let bent = MlpHalfWitness { silu: p.upload_base(&silu), ..arm.wit };
        let gq: Vec<B> = {
            let gate = p.materialize(&bent.gate);
            gate.iter()
                .map(|&v| {
                    <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(silu_index(
                        v,
                        bent.gate_frac,
                        0,
                    )))
                })
                .collect()
        };
        let mut t = Transcript::new(b"off-table");
        prove_gate_logup(&mut p, &pcs, &bent, &gq, nv, &claim, &mut t, false);
    }

    /// **NEGATIVE 1 — the shape dispatch.** A proof carrying the gate cast is
    /// refused by a verifier running the reveal protocol, and vice versa. The
    /// `Option` is a shape the verifier DEMANDS, not a flag it reads.
    ///
    /// Dies at: the VERIFIER, in `verify_mlp_half_sound_general`'s two-arm match.
    #[test]
    fn a_proof_from_the_wrong_arm_is_refused_in_both_directions() {
        let (on, _p, pcs) = run(1, Some(4));
        let (off, _p2, _) = run(0, None);
        let (v2, _p3, _) = run(2, Some(4));
        assert!(!verify(&on, &pcs, 0, &on.wit.table), "committed proof, reveal verifier");
        assert!(!verify(&off, &pcs, 1, &off.wit.table), "reveal proof, committed verifier");
        // …and version 2 in BOTH directions against both of the others. The
        // guard is a `!=` on the whole `Option`, so version 0 — whose arm never
        // looks at `gate_logup` at all — is closed by it too.
        for v in [0u32, 1] {
            assert!(!verify(&v2, &pcs, v, &v2.wit.table), "v2 proof, v{v} verifier");
        }
        assert!(!verify(&on, &pcs, 2, &on.wit.table), "v1 proof, v2 verifier");
        assert!(!verify(&off, &pcs, 2, &off.wit.table), "v0 proof, v2 verifier");
        assert!(verify(&v2, &pcs, 2, &v2.wit.table), "…and the matching pair verifies");
        // MUTATION: without the `_ => return None` arm the first of those two
        // would run the reveal path over a `perm` that indexes a 255-row table,
        // which is `verify_lookup_chained_ext`'s range check and not a statement
        // about the arm at all. Recorded here because the gate is the arm, not
        // the range check.
    }

    /// **NEGATIVE 2 — the statement table must BE the derived one.** A prover
    /// that runs the committed arm but ships the witness gather table (or any
    /// other) is refused: the arm's whole content is that the table is derived.
    ///
    /// Dies at: the VERIFIER, on the `pub_table != table` comparison, BEFORE any
    /// challenge is squeezed off the substituted table.
    #[test]
    fn the_committed_arm_refuses_a_statement_table_it_did_not_derive() {
        let (on, _p, pcs) = run(1, Some(4));
        let (off, _p2, _) = run(0, None);
        assert!(verify(&on, &pcs, 1, &on.wit.table), "control: the derived table verifies");
        assert!(
            !verify(&on, &pcs, 1, &off.wit.table),
            "the WITNESS gather table must be refused on the committed arm — accepting it \
             would leave the 640 MiB/layer channel on the wire while the argument ran \
             against a table nobody shipped"
        );
        // One entry moved, everything else derived.
        let mut bent = on.wit.table.clone();
        bent.outputs[7] += B::from(1u64);
        assert!(!verify(&on, &pcs, 1, &bent), "a table one output out must be refused");
        let mut bent_in = on.wit.table.clone();
        bent_in.inputs[9] += B::from(1u64);
        assert!(!verify(&on, &pcs, 1, &bent_in), "a table one abscissa out must be refused");
    }

    /// **NEGATIVE 3 — the gate exponent, and WHAT ACTUALLY BINDS IT.**
    ///
    /// The brief's expectation was that `gate_frac` is a free prover parameter
    /// this arm has to pin. It measures otherwise, and the measurement is worth
    /// more than the assumption:
    ///
    /// * a proof whose `gate_frac` is bent AFTER the fact is refused, because the
    ///   declared frac leads the cast's transcript (arm a);
    /// * a CONSISTENT re-declaration — the honest forgery, where the prover
    ///   decomposes at `gate_frac + k` and reveals `mag·2^k` — is
    ///   ARITHMETICALLY INVISIBLE (arm b). `silu_index` is frac-invariant
    ///   (`the_silu_bin_is_a_function_of_the_value_not_of_the_declaration`), the
    ///   cast's rounding only ever sees `mag·2^-(gate_frac+σ)`, and the wide
    ///   claim only ever `mag·2^-gate_frac`. Both are unmoved. The parameter that
    ///   IS load-bearing here is `σ`, and it was already ledgered as
    ///   `mlp.normed` / `mlp.normed_op`.
    ///
    /// So the `mlp.gate` row this increment adds for `GateCastProof::frac` is a
    /// DERIVATION-DISCIPLINE row — the verifier must not be HANDED a number it
    /// can recompute — and not a hole-closer. Recorded as such rather than
    /// claimed as a soundness fix.
    ///
    /// Dies at: the VERIFIER's cast (arm a). Arm b does not die, and that is the
    /// finding.
    #[test]
    fn the_gate_frac_is_transcript_bound_and_arithmetically_inert() {
        let (mut on, _p, pcs) = run(1, Some(4));
        let honest = on.proof.gate_cast.as_ref().expect("committed arm").frac;
        assert_eq!(honest, on.gate_frac, "the proof states the forward's own gate exponent");

        // (a) A BENT PROOF. The declared frac leads the cast's transcript, so a
        //     post-hoc bump is a different challenge chain.
        on.proof.gate_cast.as_mut().unwrap().frac = honest + 1;
        assert!(
            !verify(&on, &pcs, 1, &on.wit.table),
            "a bumped gate_frac must be refused by the reduction"
        );
        on.proof.gate_cast.as_mut().unwrap().frac = honest;
        assert!(verify(&on, &pcs, 1, &on.wit.table), "…and the restore verifies");

        // (b) A CONSISTENT RE-DECLARATION, proved from scratch. If this verifies
        //     the exponent buys the prover nothing, which is what it does.
        let bent = run_at_gate_frac(honest + 1);
        assert_eq!(
            bent.0, honest + 1,
            "the re-declared arm really did prove at the bumped exponent"
        );
        eprintln!(
            "[GATE-FRAC] honest={honest} bumped={} verifies={}",
            honest + 1,
            bent.1
        );
        assert!(
            bent.1,
            "MEASURED: a consistently re-declared gate_frac VERIFIES. The exponent is inert \
             in this arm's arithmetic — `silu_index` is frac-invariant and both the rounding \
             and the wide claim see only `mag·2^-gate_frac` and `mag·2^-(gate_frac+σ)`, which \
             a consistent re-declaration leaves fixed. The `mlp.gate` ledger row for this \
             field is derivation discipline, not a closed hole; σ is the parameter that bites."
        );
    }

    /// Prove and verify the committed arm with the witness's `gate_frac` REPLACED
    /// — the consistent re-declaration of the gate above. Returns
    /// `(declared, verified)`.
    fn run_at_gate_frac(declared: u32) -> (u32, bool) {
        let _arm = CommittedMlpLookupOverride::on(1);
        let _c = CommittedCastOverride::on(4);
        let fx = edge_fixture();
        let dims = fx.dims;
        let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
        let (dm, dff) = (1usize << nm, 1usize << nf);
        let mut rng = test_rng();
        let x2_frac = fx.rms.in_frac;
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&fx.x2);
        let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
        let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
        let down_w = commit_w(&pcs, &mut p, &fx.wd, nf + nm);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
        let probe = {
            let stub = |v: B| -> B { silu_spec_stub(v) };
            mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &stub)
        };
        let idx = SiluIndexSpec { gate_frac: probe.gate_frac, gate_shift: 0 };
        let silu_out = silu_spec_public::<Fp8>(idx);
        let honest = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &silu_out);
        let out_h = p.materialize(&honest.out);
        let wit = MlpHalfWitness { gate_frac: declared, ..honest };
        let out_pt = rand_point(ns + nm, &mut rng);
        let out_claim = EvalClaim { value: ev(&out_h, &out_pt), point: out_pt };
        let mut t = Transcript::new(b"committed-mlp-lookup");
        let none = MlpFwdExtras::default();
        let (_fc, proof) = prove_mlp_half_sound_general(
            &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims, &out_claim,
            &x2_dev, &none, &mut t,
        );
        let mut vt = Transcript::new(b"committed-mlp-lookup");
        let ok = verify_mlp_half_sound_general(
            &pcs,
            &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
            &fx.rf,
            &wit.table,
            x2_frac,
            dims,
            &out_claim,
            &none,
            &mut vt,
            &proof,
            &silu_out,
        )
        .is_some();
        (proof.gate_cast.as_ref().map_or(0, |g| g.frac), ok)
    }

    /// **NEGATIVE 4 — the rounding.** A gate cast whose fp8 target is not the
    /// rounding of the wide gate is refused. This is `cast_reduce`'s own gate at
    /// a NEW site, and a site's inheritance of a gate is exactly what
    /// `MEMORY: cuda-gated-test-is-not-a-test` says must be re-asserted.
    ///
    /// Dies at: the VERIFIER, inside `cast::verify_chained_ext`'s `rounding_ok`.
    #[test]
    fn a_gate_cast_that_does_not_round_is_refused() {
        // The REVEAL arm of the cast, so the forged target is visible in the
        // proof object: `ccast_min_vars = None` leaves Design L off.
        let (mut on, _p, pcs) = run(1, None);
        let gc = on.proof.gate_cast.as_ref().expect("committed arm");
        assert!(
            gc.cast.committed.is_none() && !gc.cast.cast.revealed.is_empty(),
            "this gate needs the REVEAL arm of the cast, to have a target to bend"
        );
        assert!(verify(&on, &pcs, 1, &on.wit.table), "control verifies");
        // Bend ONE target to a neighbouring fp8 code.
        let cast = &mut on.proof.gate_cast.as_mut().unwrap().cast;
        let j = cast
            .cast
            .revealed
            .iter()
            .position(|(_, m, _)| *m != 0)
            .expect("some gate element is nonzero");
        let (s, m, q) = cast.cast.revealed[j];
        let bumped = fp8_of_rank((fp8_rank(q) + 1) % SILU_TABLE_LEN);
        assert_ne!(bumped, q, "the bend must move the target");
        cast.cast.revealed[j] = (s, m, bumped);
        assert!(
            !verify(&on, &pcs, 1, &on.wit.table),
            "a target that is not the rounding of the revealed magnitude must be refused"
        );
    }

    /// **`public_gate_table` is DERIVED, and it refuses a spec that is not a
    /// function of the value.** The ±0 pair embeds as one field element; a
    /// caller-supplied SiLU table that disagrees at the two zero ranks makes the
    /// gather not a function of the gate, which is `table_from_witness`'s own
    /// assertion in its verifier-side form.
    ///
    /// Dies at: the TABLE CONSTRUCTOR — i.e. completeness, before any prover
    /// exists. That is the right end: an auditor cannot be handed a table it
    /// cannot build.
    #[test]
    fn the_derived_table_collapses_the_zero_pair_and_refuses_a_split_one() {
        let idx = SiluIndexSpec { gate_frac: 20, gate_shift: 0 };
        let t = public_gate_table(&silu_spec_public::<Fp8>(idx), 0).expect("derivable");
        assert_eq!(t.inputs.len(), 255, "256 fp8 codes, 255 distinct values (±0 collide)");
        assert_eq!(t.inputs.len(), t.outputs.len());
        use ark_ff::PrimeField as _;
        for j in 1..t.inputs.len() {
            assert!(
                t.inputs[j - 1].into_bigint() < t.inputs[j].into_bigint(),
                "check_table_spec requires strictly increasing canonical inputs"
            );
        }
        // Every fp8 code's own value is a row, and its output is the public SiLU
        // at that abscissa — recomputed here from the definition, not from the
        // constructor.
        let want = silu_public_table::<Fp8>();
        for i in 0..SILU_TABLE_LEN {
            let v = <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(i));
            let row = t.inputs.iter().position(|&x| x == v).expect("every fp8 value is a row");
            assert_eq!(t.outputs[row], want[i], "row {i} is not the public SiLU at its abscissa");
        }
        // A spec that splits the two zeros is REFUSED rather than silently
        // keeping one of them.
        let split = |v: B| if v == B::from(0u64) { B::from(1u64) } else { B::from(2u64) };
        assert!(public_gate_table(&split, 0).is_some(), "a constant-on-zero spec is fine");
        // …and one that is not a function of the VALUE cannot be expressed here
        // at all, which is the point: the constructor only ever sees values.
        assert!(
            public_gate_table(&silu_spec_public::<Fp8>(idx), 1 << 40).is_none(),
            "a gate_shift outside pow2's cached range is a refusal, not a panic"
        );
    }

    /// **THE PRIVACY, at the mechanism.** What an attacker reconstructs from the
    /// wire is `table.inputs[perm[i]]`. On the reveal arm that IS `gate[i]`,
    /// exactly, at every position — the observation side of `Wgate`'s linear
    /// solve (`docs/findings/mlp-residual.md` §1). On this arm it is the fp8
    /// ROUNDING of the descaled pre-activation, and the two differ.
    ///
    /// Pinned here rather than in `activation_leak.rs`, which another agent owns
    /// this pass. The end-to-end number the harness reports is in the PR:
    /// **92/192 → 60/192 at the FINE fixture, `Wgate` 32 → 0**, with `Wup` 28 and
    /// `Wdown` 32 unmoved.
    #[test]
    fn the_reconstructable_channel_stops_being_the_pre_activation() {
        for (v, dl) in [(0u32, false), (1, true), (2, true)] {
            let on = v >= 1;
            let (arm, mut p, _pcs) = run(v, dl.then_some(4));
            if v >= 2 {
                // Version 2: there is nothing to reconstruct. No perm, so the
                // wire names no row — the channel is gone rather than coarsened.
                assert!(arm.proof.lookup.lookup.perm.is_empty());
                eprintln!("[MLPLK-PRIV] arm=v2 reconstructed: NOTHING (no perm on the wire)");
                continue;
            }
            let gate = p.materialize(&arm.wit.gate);
            let seen: Vec<B> =
                arm.proof.lookup.lookup.perm.iter().map(|&j| arm.wit.table.inputs[j]).collect();
            let exact = seen == gate;
            let differing = seen.iter().zip(&gate).filter(|(a, b)| a != b).count();
            eprintln!(
                "[MLPLK-PRIV] arm={} reconstructed==gate: {exact} ({differing}/{} positions differ)",
                if on { "v1 committed" } else { "v0 reveal" },
                gate.len()
            );
            if on {
                assert!(!exact, "the committed arm must not hand back the pre-activation");
                assert!(differing > 0, "…and the rounding must actually round on this fixture");
                // It is the ROUNDING, not noise: every reconstructed value is an
                // fp8 alphabet member, and it is the bin `silu_index` chose.
                for (i, (&v, &g)) in seen.iter().zip(&gate).enumerate() {
                    let want = <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(
                        silu_index(g, arm.gate_frac, 0),
                    ));
                    assert_eq!(v, want, "position {i} is not the fp8 bin of the gate");
                }
            } else {
                assert!(exact, "the reveal arm hands back the pre-activation EXACTLY — the \
                    baseline this increment is measured against");
            }
        }
    }

    /// **THE COST, both arms, ONE process, alternating.** `--ignored`, release:
    /// the swap's price is a prove-seconds and a wire-bytes question and stored
    /// denominators in this repo have drifted 1.5× at one nominal shape, so the
    /// two arms have to run back to back on the same binary.
    ///
    /// Reported, never asserted: a threshold here would be a number from one
    /// laptop pinned as a gate.
    #[test]
    #[ignore = "measurement; run with --ignored --nocapture in release"]
    fn the_swaps_cost_both_arms_one_window() {
        for (ns, nm, nf) in [(4usize, 4usize, 6usize), (6, 5, 8)] {
            eprintln!("[MLPLK-COST] s=2^{ns} dm=2^{nm} dff=2^{nf}  (prove = MIN of 3, arms \
                       interleaved; proof = `MlpHalfProof` WIRE bytes, not core_bytes and not \
                       the FS image)");
            let arms: [(&str, u32, bool); 5] = [
                ("v0 reveal          ", 0, false),
                ("v1 table-swap      ", 1, false),
                ("v1 + Design L      ", 1, true),
                ("v2 committed lookup", 2, false),
                ("v2 + Design L      ", 2, true),
            ];
            let mut best = [(f64::MAX, 0usize, 0usize, 0usize); 5];
            for _ in 0..3 {
                for (i, &(_, v, dl)) in arms.iter().enumerate() {
                    let r = cost_arm(v, dl, ns, nm, nf);
                    if r.0 < best[i].0 {
                        best[i] = r;
                    }
                }
            }
            for (i, (name, _, _)) in arms.iter().enumerate() {
                let (ms, bytes, rows, perm) = best[i];
                eprintln!(
                    "[MLPLK-COST]   {name}  prove {ms:8.1} ms   proof {bytes:9} B   \
                     of which perm {perm:8} B   statement table {:6} B",
                    rows * 16
                );
            }
            // THE ANCHOR, PRICED ON ITS OWN. v2's extra cost over v1 is
            // (Ligero commit of `silu` + two extension openings) + (the LogUp).
            // Measuring the first directly gives the split without a fourth
            // protocol version to maintain.
            let (a_ms, a_b) = anchor_only(ns + nf);
            eprintln!("[MLPLK-ANCHOR] n=2^{} commit+2 opens: {a_ms:.1} ms, {a_b} B", ns + nf);
        }
    }

    /// The anchor alone: commit a `silu`-sized base column and open it at two
    /// extension points. Same `LigeroPcs` the half uses, so the number composes
    /// with the arm figures above.
    fn anchor_only(n_vars: usize) -> (f64, usize) {
        use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve as _};
        use zkml_reduction::proof_wire::ProofWire as _;
        let pcs = LigeroPcs { queries: 40 };
        let col: Vec<B> = (0..1usize << n_vars).map(|i| B::from((i % 251 + 1) as u64)).collect();
        let mut t = Transcript::new(b"anchor-only");
        let t0 = std::time::Instant::now();
        let (pr, cm) = MultilinearPcs::<B>::commit(&pcs, &col, n_vars);
        pcs.absorb_commitment_root(&cm, &mut t);
        let pts: Vec<Vec<E>> =
            (0..2).map(|k| (0..n_vars).map(|i| E::from((i + k + 2) as u64)).collect()).collect();
        let mut buf = Vec::new();
        for pt in &pts {
            let (_v, pf) = pcs.open_ext(&pr, pt, &mut t);
            pf.put(&mut buf);
        }
        (t0.elapsed().as_secs_f64() * 1e3, buf.len())
    }

    /// One priced run of the MLP half: prove wall in ms, `MlpHalfProof` wire
    /// bytes, and the gather table's row count.
    fn cost_arm(
        v: u32,
        design_l: bool,
        ns: usize,
        nm: usize,
        nf: usize,
    ) -> (f64, usize, usize, usize) {
        use crate::stark::norm::RmsNormParams;
        let _arm = CommittedMlpLookupOverride::on(v);
        let _c = design_l.then(|| CommittedCastOverride::on(4));
        let dims = MlpHalfDims { n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
        let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
        let x2_frac = 9u32;
        let rms = RmsNormParams {
            n_col: nm,
            in_frac: x2_frac,
            r_frac: 16,
            eps_magnitude: 1,
            accuracy_bits: 8,
        };
        let x2: Vec<B> = (0..s * dm)
            .map(|i| {
                crate::wide::fixed_point_to_field::<B>(
                    i % 3 == 0,
                    ((i * 37) % 200 + 25) as u64,
                    x2_frac,
                )
            })
            .collect();
        let rf = super::tests::rmsnorm_rf(&x2, &rms, s);
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let wd: Vec<B> = (0..dff * dm).map(|i| B::from((i % 3 + 1) as u64)).collect();
        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&x2);
        let gate_w = commit_w(&pcs, &mut p, &wg, nm + nf);
        let up_w = commit_w(&pcs, &mut p, &wu, nm + nf);
        let down_w = commit_w(&pcs, &mut p, &wd, nf + nm);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
        let probe = {
            let stub = |v: B| -> B { silu_spec_stub(v) };
            mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &stub)
        };
        let silu_out = silu_spec_public::<Fp8>(SiluIndexSpec {
            gate_frac: probe.gate_frac,
            gate_shift: 0,
        });
        let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &rf, &w, dims, &silu_out);
        let out_h = p.materialize(&wit.out);
        let mut rng = test_rng();
        let out_pt = rand_point(ns + nm, &mut rng);
        let out_claim = EvalClaim { value: ev(&out_h, &out_pt), point: out_pt };
        let mut t = Transcript::new(b"mlplk-cost");
        let none = MlpFwdExtras::default();
        let t0 = std::time::Instant::now();
        let (_fc, proof) = prove_mlp_half_sound_general(
            &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &rf, x2_frac, dims, &out_claim,
            &x2_dev, &none, &mut t,
        );
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut buf = Vec::new();
        zkml_reduction::proof_wire::ProofWire::put(&proof, &mut buf);
        // The perm's own WIRE cost, so the v1 -> v2 accounting is self-contained:
        // `proof_wire` writes eight bytes per index (the FS image absorbs them
        // PACKED, one byte at a 255-row table — two denominators, both named).
        let perm = proof.lookup.lookup.perm.len() * 8;
        (ms, buf.len(), wit.table.inputs.len(), perm)
    }

    /// **THE FLAG IS VALUE-PARSED.** `=0` is OFF and an unknown value panics —
    /// `FLAGS.md` incident 1.
    #[test]
    fn the_flag_defaults_off_and_is_value_parsed() {
        use zkml_reduction::resident::mlp::sound::{committed_mlp_lookup_on, committed_mlp_lookup_version};
        // The override is what the suite uses; the ENV read is what a deployment
        // uses, and it is the one that has to be a value read.
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../verifier/zkml-reduction/src/resident/mlp/sound.rs"
        ))
        .expect("the flag's own source");
        let body = src
            .split("pub fn committed_mlp_lookup_version()")
            .nth(1)
            .expect("the reader exists")
            .split("\n}")
            .next()
            .unwrap();
        // Since `ZKML_PRIVACY_PROFILE` (2026-09-16) every S-class reader goes
        // through `privacy_profile::var`, which is `std::env::var` with the
        // profile's bundle as the fallback — still a VALUE read, never a presence
        // read. Either spelling satisfies the gate; `var_os` still fails it.
        assert!(
            body.contains("std::env::var") || body.contains("privacy_profile::var"),
            "must READ the value, not its presence"
        );
        assert!(!body.contains("var_os"), "a presence-only read is FLAGS.md incident 1");
        assert!(body.contains("\"\" | \"0\" => 0"), "`=0` must be OFF");
        assert!(body.contains("panic!"), "an unrecognised value must panic, not read as off");
        assert!(!committed_mlp_lookup_on(), "and the default is OFF");
        assert_eq!(committed_mlp_lookup_version(), 0, "…at version 0");
    }
}

// ---------------------------------------------------------------------------
// `mlp.h` — DOES THE SCOPING'S BLOCKER SET HOLD?
// ---------------------------------------------------------------------------
//
// `docs/findings/mlp-residual.md` §4 says a committed `mlp.h` is refused FOUR
// times and that the route "needs a MAX argument over committed columns — the
// thing Design L does not have — and needs it `n/128 + 1` times per tensor,
// plus a tightening substitute".
//
// Two of those four sentences do not survive being run. This module is the
// running; nothing is built here.
#[cfg(test)]
mod mlp_h_premise_tests {
    use super::*;
    use crate::gpu_pipeline::GpuPipeline;
    use crate::hash_pcs::LigeroPcs;
    use crate::matmul::EvalClaim;
    use crate::transcript::Transcript;
    use zkml_reduction::cast::{magnitude_in_budget, rounding_ok};
    use zkml_reduction::scale::{block_operand_fracs, operand_frac, MANTISSA_BITS};

    /// **THE ARM, END TO END.** Proves, verifies, and the operand-edge reveal is
    /// GONE — `h_cast.revealed` is empty and `h` is no longer on the wire.
    #[test]
    fn the_committed_h_arm_proves_and_verifies() {
        use zkml_reduction::cast::CommittedCastOverride;
        use zkml_reduction::resident::mlp::sound::CommittedMlpHOverride;
        let (off, _p0, pcs) = h_run(false);
        let (on, _p1, _) = h_run(true);
        assert!(
            !off.proof.h_cast.cast.revealed.is_empty(),
            "the reveal arm publishes every element of `h` — the baseline"
        );
        let hc = on.proof.h_committed.as_ref().expect("the committed arm carries its record");
        assert!(on.proof.h_cast.cast.revealed.is_empty(), "…and the committed arm publishes none");
        assert!(on.proof.h_cast.committed.is_some(), "it takes Design L");
        assert_eq!(hc.fracs.len(), hc.exhibit.len(), "one frac and one exhibit per block");
        eprintln!(
            "[MLPH] blocks={} tensor_frac={} reveal elems={} exhibit elems={}",
            hc.fracs.len(),
            on.proof.h_op_frac,
            off.proof.h_cast.cast.revealed.len(),
            hc.exhibit.len()
        );
        // THE MODEL DOES NOT MOVE.
        assert_eq!(on.out, off.out, "the half's output must be bit-identical across the flag");
        assert!(h_verify(&on, &pcs, true), "the committed arm must verify");
        assert!(h_verify(&off, &pcs, false), "the reveal arm must still verify");
        let _ = (CommittedCastOverride::on(4), CommittedMlpHOverride::on(true));
    }

    /// **THE PRE-FLIGHT REFUSAL, BY NAME.** The one predicate three readers
    /// share (`committed_h_refusal`), pinned at the shapes that matter: the two
    /// fracs the real Llama-3.2-1B's LAYER 1 reaches under `private-weights`,
    /// one past the window, and one site too narrow.
    ///
    /// It is a UNIT gate on purpose. The end-to-end statement — a frac-40
    /// `mlp.h` that proves and verifies — is the real checkpoint's own run
    /// (`docs/findings/private-weights-l16-ceiling.md` §5); no fixture in this
    /// suite has layer 1 of that checkpoint's SwiGLU outlier in it, and
    /// manufacturing one would be a fixture whose exponent chain was reverse
    /// engineered from the answer. What CAN be pinned here without lying is the
    /// decision and the message, and `design_l_reaches_the_reveal_decision_at_
    /// the_two_new_top_fracs` pins the arithmetic underneath it.
    #[test]
    fn the_committed_h_refusal_names_the_layer_and_the_window() {
        use zkml_reduction::cast::{CommittedCastOverride, COMMITTED_CAST_FRAC_MAX};
        use zkml_reduction::resident::mlp::sound::{committed_h_refusal, CommittedMlpHOverride};
        // The `mlp.h` site's own width at the real shape: `seq 32 x d_ff 8192`.
        const NV: usize = 18;
        let _oc = CommittedCastOverride::on(NV);
        {
            // FLAG OFF is the reveal arm and refuses nothing, at any frac.
            let _om = CommittedMlpHOverride::on(false);
            assert!(committed_h_refusal(Some(1), NV, COMMITTED_CAST_FRAC_MAX + 1).is_none());
        }
        let _om = CommittedMlpHOverride::on(true);

        // PAST THE WINDOW — refused, and the message carries both the layer and
        // the frac, which is the whole of what `chat-demo.md` §3.2 could not say.
        let over = COMMITTED_CAST_FRAC_MAX + 1;
        let msg = committed_h_refusal(Some(7), NV, over).expect("a frac past the window refuses");
        assert!(msg.contains("LAYER 7"), "the layer must be in the message: {msg}");
        assert!(msg.contains(&format!("h_op_frac {over}")), "the frac must be too: {msg}");
        assert!(msg.contains(&format!("[{}, {}]", 10, COMMITTED_CAST_FRAC_MAX)), "…and the window: {msg}");

        // AT THE WINDOW — 39 and 40 are what L=16 private-weights measured at
        // layer 1 on three different windows. Both must FIRE, or the fix is not
        // a fix.
        for f in [38u32, 39, COMMITTED_CAST_FRAC_MAX] {
            assert!(
                committed_h_refusal(Some(1), NV, f).is_none(),
                "frac {f} is inside the window and the arm must fire"
            );
            assert!(zkml_reduction::resident::mlp::sound::committed_h_arm(NV, f), "frac {f}");
        }

        // …AND A SITE BELOW THE SIZE GATE IS STILL REFUSED, at a frac deep
        // inside the window, so the two clauses cannot be confused for each
        // other.
        assert!(committed_h_refusal(Some(0), NV - 1, 30).is_some(), "too narrow is still refused");
    }

    /// **THE DELIVERABLE — A WHOLE-MODEL PROOF THAT VERIFIES WITH THE COMMITTED
    /// `mlp.h`.** The half proved and verified the day the arm landed; the model
    /// did not, and this is the gate that says it does.
    ///
    /// Four things had to be true at once, and each is asserted here rather than
    /// left to the outcome bit:
    ///
    /// * **The arm has to FIRE.** `ZKML_COMMITTED_MLP_H=1` alone never reached this
    ///   path: `prove_committed_h` hands its pre-shifted column to
    ///   `CastSite::CommittedEligible`, and with `ZKML_COMMITTED_CAST` unset (or
    ///   below `COMMITTED_CAST_MIN_VARS`) that call FALLS BACK TO THE REVEAL — so
    ///   the proof carried `h_committed` and a 256-element reveal at once and
    ///   `verify_committed_h` refused it. Closed by
    ///   `zkml_reduction::resident::mlp::sound::committed_h_arm`, which both sides
    ///   read, plus a loud prover refusal on the mismatched combination.
    /// * **`mlp.h_op`** — free. `operand_frac` of the largest EXHIBITED magnitude
    ///   is the tensor frac `verify_committed_h` already derives.
    /// * **`mlp.h`** — the ODD WITNESS. Tight, not a bound: `min_i tz(m_i) == 0` is
    ///   an existential and one odd magnitude settles it.
    /// * **`mlp.h_op_s`** — the FORMAT bound, and the only row here that is not
    ///   tight. The gate measures the gap it opens instead of asserting it away.
    ///
    /// The fixture is the multi-block one (`blocked_realistic_dims`), because a
    /// one-block operand edge makes every wall-#6 quantity degenerate and would
    /// test the per-tensor formula spelled twice.
    #[test]
    fn the_committed_h_arm_verifies_a_whole_model_proof() {
        use crate::resident::model::sound::tests::blocked_realistic_outcome;
        use zkml_reduction::cast::CommittedCastOverride;
        use zkml_reduction::resident::mlp::sound::{
            committed_blocked_operand_frac, CommittedMlpHOverride,
        };
        // A/B EQUALITY ACROSS TWO PROOFS, so neither may hide — which is the
        // default now that hiding is a per-commitment argument and this test asks
        // for none. The decisive assertion below is `logits_value`, which is
        // an evaluation at a challenge point the transcript derives; with the pad
        // on, the two runs draw different entropy, so they evaluate the same logits
        // at DIFFERENT points and the equality fails for a reason that has nothing
        // to do with `mlp.h`. The subject here is the model arithmetic.
        // `on(0)` admits every size — what a real 2^23 site does anyway.
        let _oc = CommittedCastOverride::on(0);
        let run = |on: bool| {
            let _om = CommittedMlpHOverride::on(on);
            blocked_realistic_outcome(b"mlph-whole-model")
        };
        let off = run(false);
        let on = run(true);

        // THE ARM FIRED, at every layer, and the reveal is gone with it.
        for lp in &on.proof.layers {
            let m = &lp.mlp.mlp;
            assert!(m.h_committed.is_some(), "every layer must take the committed `mlp.h`");
            assert!(m.h_cast.committed.is_some(), "…which means Design L, not the reveal");
            assert!(m.h_cast.cast.revealed.is_empty(), "…and nothing published");
        }
        for lp in &off.proof.layers {
            assert!(
                !lp.mlp.mlp.h_cast.cast.revealed.is_empty(),
                "the default arm still publishes every element of `h` — the baseline"
            );
        }

        // THE OUTCOME. `ModelSoundOutcome::verified` runs the whole chain AND
        // `validate_exponents`, which is where the three rows live.
        assert!(off.verified, "the reveal arm must still verify");
        assert!(on.verified, "THE BAR: a whole-model proof with the committed `mlp.h`");

        // THE MODEL DOES NOT MOVE. `mlp.h_op_s` is declared from the format rather
        // than from the targets, so `mlp.out`'s exponent moves — and an exponent is
        // not a value: a field element here carries the exact rational and
        // `rounding_ok` reads `mag·2^-frac_bits`. Logits bit-identical is the
        // measurement that says the over-declaration is spent in mantissa bits and
        // nowhere else.
        assert_eq!(
            on.logits_value, off.logits_value,
            "the committed arm must not move the model — the h_s over-declaration is \
             a wider mantissa for the same real value, not a different forward"
        );

        // THE GAP, MEASURED. `mlp.out`'s declared exponent is `h_s + frac(Wdown)`,
        // so `δ` lands there and at the escape-hatch cast, one bit for one bit.
        for (l, (a, b)) in on.proof.layers.iter().zip(&off.proof.layers).enumerate() {
            let hc = a.mlp.mlp.h_committed.as_ref().unwrap();
            let bound = committed_blocked_operand_frac(&hc.fracs, a.mlp.mlp.h_op_frac);
            let mags: Vec<u64> =
                b.mlp.mlp.h_cast.cast.revealed.iter().map(|(_, m, _)| *m).collect();
            let fracs = block_operand_fracs::<Fp8>(&mags, b.mlp.mlp.h_op_block);
            let q: Vec<Fp8> = b.mlp.mlp.h_cast.cast.revealed.iter().map(|(_, _, t)| *t).collect();
            let tight = zkml_reduction::cast::blocked_operand_frac::<Fp8>(
                &q, &fracs, b.mlp.mlp.h_op_block, b.mlp.mlp.h_op_frac,
            );
            assert!(tight <= bound, "the format bound must bound the true operand frac");
            assert_eq!(
                a.mlp.out_frac - b.mlp.out_frac,
                bound - tight,
                "layer {l}: every bit of the h_s gap lands on `mlp.out`'s exponent and \
                 nowhere else — if this drifts, the gap is buying something"
            );
            eprintln!(
                "[MLPH-HS] layer {l}: h_s tight {tight} bound {bound} (delta {}) | \
                 mlp.out {} -> {} of {} mantissa bits",
                bound - tight,
                b.mlp.out_frac,
                a.mlp.out_frac,
                zkml_reduction::scale::MANTISSA_BITS,
            );
        }

        // THE ODD WITNESS IS DOING THE `mlp.h` ROW'S WORK, not riding along: it is
        // odd where the per-block exhibit is not, which is the whole reason it is a
        // separate slot.
        let hc = on.proof.layers[0].mlp.mlp.h_committed.as_ref().unwrap();
        assert_eq!(hc.odd.3.trailing_zeros(), 0, "the odd witness must be ODD");
        eprintln!(
            "[MLPH-TZ] odd witness tz=0, per-block exhibit tz min={:?}",
            hc.exhibit.iter().filter(|&&(_, _, m)| m != 0).map(|&(_, _, m)| m.trailing_zeros()).min()
        );
    }

    /// **THE NEGATIVE GATES for the two new witnesses.** Each tamper is on the
    /// PROVER'S OWN PROOF and is re-verified, so a green line is a refusal and not
    /// a transcript divergence somewhere upstream.
    #[test]
    fn the_odd_witness_and_the_h_s_bound_are_both_bound() {
        use zkml_reduction::cast::CommittedCastOverride;
        use zkml_reduction::resident::mlp::sound::{
            committed_blocked_operand_frac, CommittedMlpHOverride,
        };
        let _oc = CommittedCastOverride::on(4);
        let _om = CommittedMlpHOverride::on(true);
        let (mut on, _p, pcs) = h_run(true);
        assert!(h_verify(&on, &pcs, true), "the honest committed arm verifies — the control");
        let block = on.proof.h_op_block as u32;

        // Tamper, re-verify, RESTORE — every arm below runs against the same honest
        // control, so a failure names one field. `f` is its own inverse, applied
        // twice, which is why each tamper is written as an involution.
        let mut bend = |f: &dyn Fn(&mut zkml_reduction::resident::mlp::sound::HCommittedProof),
                        why: &str| {
            f(on.proof.h_committed.as_mut().unwrap());
            let got = h_verify(&on, &pcs, true);
            f(on.proof.h_committed.as_mut().unwrap());
            assert!(!got, "{why}");
            assert!(h_verify(&on, &pcs, true), "{why}: the RESTORE must put the control back");
        };

        // (1) THE ODD WITNESS IS A CLAIM ABOUT `h`. Move its magnitude and the
        //     exhibit fuse refuses: it is tied to the buffer at its own point, not
        //     asserted beside it.
        bend(
            &|hc| hc.odd.3 ^= 1,
            "a bent odd magnitude must be refused by the exhibit fuse",
        );
        // (2) …AT ITS OWN POSITION. Move the index and the point moves with it.
        //     XOR against the low bit is the involution; `block >= 2` here.
        bend(
            &|hc| hc.odd.1 ^= 1,
            "an odd witness relocated inside its block must be refused",
        );
        // (3) …AND ITS BLOCK IS RANGE-CHECKED, so the binary point cannot be
        //     steered outside the buffer.
        bend(
            &|hc| hc.odd.0 ^= u32::MAX,
            "an out-of-range odd block must be refused, not indexed",
        );
        // (4) …AND ITS SIGN IS ITS OWN.
        bend(&|hc| hc.odd.2 = !hc.odd.2, "a flipped odd sign must be refused");
        // (5) THE PUBLIC PER-BLOCK FRACS — the `h_s` bound's only input — are
        //     CHECKED against the exhibit, not read.
        bend(
            &|hc| hc.fracs[0] ^= 1,
            "a bent block frac must be refused before the ledger ever reads it",
        );
        let _ = block;

        // THE BOUND ITSELF, pinned against the two things it is a function of.
        let hc = on.proof.h_committed.as_ref().unwrap();
        let f = on.proof.h_op_frac;
        let spread = hc.fracs.iter().map(|&fb| f - fb).max().unwrap();
        assert_eq!(
            committed_blocked_operand_frac(&hc.fracs, f),
            spread + 9,
            "the bound IS `max_b(F - f_b) - K_MIN`, and `-K_MIN` is the fp8 subnormal shelf"
        );
        assert_eq!(
            committed_blocked_operand_frac(&hc.fracs, f),
            spread + zkml_reduction::resident::model::sound::committed_alphabet_frac().get(),
            "…which is `committed_alphabet_frac`, the constant this tree already takes \
             wherever a committed cast leaves the ledger with no reveal to read"
        );
    }

    struct HArm {
        wit: MlpHalfWitness,
        proof: MlpHalfProof,
        out_claim: EvalClaim<E>,
        out: Vec<B>,
        gate_frac: u32,
    }

    fn h_run(on: bool) -> (HArm, GpuPipeline, LigeroPcs) {
        use zkml_reduction::cast::CommittedCastOverride;
        use zkml_reduction::resident::mlp::sound::CommittedMlpHOverride;
        let _a = CommittedMlpHOverride::on(on);
        let _c = CommittedCastOverride::on(4);
        let fx = super::tests::edge_fixture();
        let dims = fx.dims;
        let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
        let (dm, dff) = (1usize << nm, 1usize << nf);
        let mut rng = ark_std::test_rng();
        let x2_frac = fx.rms.in_frac;
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let pcs = LigeroPcs { queries: 40 };
        let mut p = GpuPipeline::new();
        let x2_dev = p.upload_base(&fx.x2);
        let gate_w = super::tests::commit_w(&pcs, &mut p, &wg, nm + nf);
        let up_w = super::tests::commit_w(&pcs, &mut p, &wu, nm + nf);
        let down_w = super::tests::commit_w(&pcs, &mut p, &fx.wd, nf + nm);
        let w = MlpHalfWeights { gate: &gate_w, up: &up_w, down: &down_w };
        let probe = {
            let stub = |v: B| -> B { super::tests::silu_spec_stub(v) };
            mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &stub)
        };
        let gate_frac = probe.gate_frac;
        let silu_out = silu_spec_public::<Fp8>(SiluIndexSpec { gate_frac, gate_shift: 0 });
        let wit = mlp_half_forward_sound(&mut p, &x2_dev, x2_frac, &fx.rf, &w, dims, &silu_out);
        let out = p.materialize(&wit.out);
        let out_pt = super::tests::rand_point(ns + nm, &mut rng);
        let out_claim = EvalClaim {
            value: crate::sumcheck_ext::eval_base_at_ext(&out, &out_pt),
            point: out_pt,
        };
        let mut t = Transcript::new(b"committed-mlp-h");
        let (_fc, proof) = prove_mlp_half_sound_general(
            &mut p, &pcs, &wit, &MlpWeightSide::Committed(&w), &fx.rf, x2_frac, dims, &out_claim,
            &x2_dev, &MlpFwdExtras::default(), &mut t,
        );
        (HArm { wit, proof, out_claim, out, gate_frac }, p, pcs)
    }

    fn h_verify(a: &HArm, pcs: &LigeroPcs, on: bool) -> bool {
        use zkml_reduction::cast::CommittedCastOverride;
        use zkml_reduction::resident::mlp::sound::CommittedMlpHOverride;
        let _a = CommittedMlpHOverride::on(on);
        let _c = CommittedCastOverride::on(4);
        let fx = super::tests::edge_fixture();
        let dims = fx.dims;
        let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);
        let (dm, dff) = (1usize << nm, 1usize << nf);
        let wg: Vec<B> = (0..dm * dff).map(|i| B::from((i % 5 + 1) as u64)).collect();
        let wu: Vec<B> = (0..dm * dff).map(|i| B::from((i % 7 + 1) as u64)).collect();
        let mut p = GpuPipeline::new();
        let gate_w = super::tests::commit_w(pcs, &mut p, &wg, nm + nf);
        let up_w = super::tests::commit_w(pcs, &mut p, &wu, nm + nf);
        let down_w = super::tests::commit_w(pcs, &mut p, &fx.wd, nf + nm);
        let silu_out =
            silu_spec_public::<Fp8>(SiluIndexSpec { gate_frac: a.gate_frac, gate_shift: 0 });
        let mut vt = Transcript::new(b"committed-mlp-h");
        verify_mlp_half_sound_general(
            pcs,
            &MlpWeightCommitments::Committed(&gate_w.c, &up_w.c, &down_w.c),
            &fx.rf,
            &a.wit.table,
            fx.rms.in_frac,
            dims,
            &a.out_claim,
            &MlpFwdExtras::default(),
            &mut vt,
            &a.proof,
            &silu_out,
        )
        .is_some()
    }

    /// **THE COST, both arms, ONE process, interleaved, min of 3.**
    /// `--ignored`, release. Reported, never asserted.
    ///
    /// **Denominator: prove wall in ms and `MlpHalfProof` WIRE bytes** — not
    /// `core_bytes`, not the structural size, not the Fiat–Shamir image. This
    /// repository has four meanings of proof size that differ by up to 115x.
    #[test]
    #[ignore = "measurement; run with --ignored --nocapture in release"]
    fn the_committed_h_cost() {
        for on in [false, true, false, true, false, true] {
            let (ms, bytes, reveal, exhibit) = h_cost(on);
            eprintln!(
                "[MLPH-COST] {}  prove {ms:8.1} ms   proof {bytes:8} B   \
                 h reveal {reveal:6} elems   exhibit {exhibit:4} elems",
                if on { "committed" } else { "reveal   " }
            );
        }
    }

    fn h_cost(on: bool) -> (f64, usize, usize, usize) {
        let t0 = std::time::Instant::now();
        let (a, _p, _pcs) = h_run(on);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut buf = Vec::new();
        zkml_reduction::proof_wire::ProofWire::put(&a.proof, &mut buf);
        (
            ms,
            buf.len(),
            a.proof.h_cast.cast.revealed.len(),
            a.proof.h_committed.as_ref().map_or(0, |h| h.exhibit.len()),
        )
    }

    /// **THE THREE LEDGER ROWS, AND WHERE EACH ONE'S NUMBER NOW COMES FROM.**
    ///
    /// These three used to read `h_cast.cast.revealed`, which the committed arm
    /// does not populate, and they are why `ZKML_COMMITTED_MLP_H=1` reached the
    /// MLP half and not the model. Each is now derived from what the arm DOES
    /// publish; this test is the measurement each derivation rests on, kept
    /// separate from the whole-model gate so a regression says WHICH row moved.
    ///
    /// | row | needs | where it comes from |
    /// |---|---|---|
    /// | `mlp.h_op` | `h_max_mag`, only through `operand_frac(h_max_mag)` | **FREE and EXACT**: `operand_frac(max_b mx_b) = max_b f_b`, which `verify_committed_h` already checks. Asserted at (a). |
    /// | `mlp.h` / `check_tightened_tz` | `h_tz`: some magnitude is ODD | **EXACT**, via `HCommittedProof::odd`. A minimum being zero is an EXISTENTIAL. The per-block exhibit cannot serve and (b) measures why. |
    /// | `mlp.h_op_s` | `h_s = max_i (d_b − k_i)` over the TARGET exponents | **THE ONE THAT IS NOT TIGHT** — the format bound `max_b(F − f_b) − K_MIN`. (c) measures the gap. |
    ///
    /// `h_s` is the obligation that is genuinely new, and the search for a tight
    /// witness came back empty. It is a max in the OTHER direction — attained at
    /// each block's SMALLEST target, not its largest — so the argmax exhibit is
    /// the wrong witness, and its "every element" half is `∀i: k_i >= d_b − h_s`,
    /// a LOWER bound on every target's exponent. Design L's `|w| < T` is an UPPER
    /// bound on magnitude and buys nothing here; discharging it tightly needs a
    /// divisibility argument over the committed column, which is a new obligation
    /// shape and not a call that already ships.
    ///
    /// What was taken instead is `committed_blocked_operand_frac`, and the reason
    /// it is admissible is that it is not a new decision: `revealed_frac`'s own
    /// committed arm already returns `committed_alphabet_frac()` — the same
    /// `−K_MIN` shelf — at every committed cast site in the tree, for the same
    /// reason (no targets to read), settled at red team round 14. This row is that
    /// function with the PUBLIC per-block residual added, which is the only thing
    /// wall #6 changed about the site.
    ///
    /// **It is not a model-arithmetic change, and that was measured rather than
    /// argued**: `the_committed_h_arm_verifies_a_whole_model_proof` proves both
    /// arms and requires the LOGITS to be bit-identical. A field element in this
    /// tree carries the exact rational; `frac` only asserts that the element times
    /// `2^frac` is a small integer, and `cast::rounding_ok` reads
    /// `mag·2^-frac_bits` — the real value — in both its branches. The δ is spent
    /// in mantissa bits at `mlp.out` and the escape-hatch cast, and in up to one
    /// more Ozaki int8 limb.
    #[test]
    fn the_three_ledger_rows_and_where_their_numbers_come_from() {
        use zkml_reduction::cast::blocked_operand_frac;
        use zkml_reduction::scale::block_operand_fracs;
        let (on, mut p, _pcs) = h_run(true);
        let hc = on.proof.h_committed.as_ref().expect("committed arm");
        let block = on.proof.h_op_block;
        let f = on.proof.h_op_frac;

        // (a) `mlp.h_op` — SUPPLIED. `operand_frac` of the largest exhibited
        //     magnitude is the largest block frac, which is the tensor frac.
        let max_exhibited = hc.exhibit.iter().map(|&(_, _, m)| m).max().unwrap();
        assert_eq!(
            zkml_reduction::scale::operand_frac::<Fp8>(max_exhibited),
            f,
            "the `mlp.h_op` row's recomputation is already implied by the exhibit"
        );

        // (b) `mlp.h` / tightening — NOT supplied, and the witness it needs is
        //     one more element of the same kind.
        let h_host = p.materialize(&on.wit.h);
        let mags: Vec<u64> = h_host
            .iter()
            .map(|v| {
                crate::wide::decompose_exact_dyadic::<B>(
                    *v,
                    on.proof.h_frac,
                    zkml_reduction::scale::MANTISSA_BITS,
                )
                .unwrap()
                .1
            })
            .collect();
        let true_tz = mags.iter().filter(|&&m| m != 0).map(|m| m.trailing_zeros()).min();
        let from_exhibit =
            hc.exhibit.iter().filter(|&&(_, _, m)| m != 0).map(|&(_, _, m)| m.trailing_zeros()).min();
        eprintln!("[MLPH-LEDGER] h_tz true={true_tz:?} from exhibit={from_exhibit:?}");
        assert!(
            from_exhibit >= true_tz,
            "a subset's minimum can only OVER-state the tightening, which refuses an honest              proof — so the exhibit cannot stand in for `h_tz` and a dedicated odd witness is              what the row needs"
        );

        // (c) `mlp.h_op_s` — NOT supplied, and the analytic bound is not tight
        //     for free. Both numbers are printed because the gap between them IS
        //     the model-arithmetic change the cheap route would make.
        let fracs = block_operand_fracs::<Fp8>(&mags, block);
        let true_h_s = blocked_operand_frac::<Fp8>(&on.wit.h_q, &fracs, block, f);
        let analytic = fracs.iter().map(|&fb| f - fb).max().unwrap_or(0) + 9;
        eprintln!("[MLPH-LEDGER] h_s true={true_h_s} public analytic bound={analytic}");
        assert!(true_h_s <= analytic, "the analytic bound must bound the true frac");
        // Whether they COINCIDE is a property of the data, not of the argument,
        // and that is exactly why the cheap route cannot be taken silently.
        eprintln!(
            "[MLPH-LEDGER] the analytic route is arithmetic-neutral here: {}",
            true_h_s == analytic
        );
    }

    /// A spread of magnitudes shaped like a real SwiGLU product: most of the
    /// mass many binades under the top, a few near it. The blockers are all
    /// statements about the RATIO between a block's max and its members, so the
    /// spread is the fixture.
    fn mags(n: usize) -> Vec<u64> {
        (0..n)
            .map(|i| {
                let binade = (i * 7919) % 48;
                let mant = ((i * 2654435761u64 as usize) % 4096 + 1) as u64;
                (mant << binade) & ((1u64 << MANTISSA_BITS) - 1)
            })
            .collect()
    }

    /// **BLOCKER 1 (VARIANT) DISSOLVES.** The scoping's account is that
    /// `cast_reduce_blocked` "carries a per-BLOCK `tensor_frac` where
    /// `LeanParams` holds one scalar, so one Design L call cannot span its
    /// blocks".
    ///
    /// It can, over a PRE-SHIFTED column. `rounding_ok` only ever reads
    /// `mag·2^-frac_bits`, in both its branches — the round-to-nearest one by
    /// construction, and the saturation one because its threshold
    /// `max_mant << (max_k + frac_bits)` scales by the same power. So for
    /// `F = tensor_frac >= f_b`,
    ///
    /// ```text
    ///     rounding_ok(s, w, f_b, q)   <=>   rounding_ok(s, w << (F - f_b), F, q)
    /// ```
    ///
    /// and ONE Design L instance at the single scalar `F`, over `w' = w << (F -
    /// f_b)`, decides every block at once. Recovering the claim on `w` from the
    /// claim on `w'` is a division by a PUBLIC per-block power of two — which,
    /// with the buffer read as `(n/block) x block`, is exactly
    /// `reduce::rowscale_reduce`'s statement. Both primitives ship.
    ///
    /// EXHAUSTIVE over the fixture, at three block sizes including the
    /// production 128, and over every fp8 target — the equivalence is claimed
    /// for all `q`, not just the honest one, because it is `rounding_ok`'s
    /// domain that matters and not the prover's choice inside it.
    #[test]
    fn one_design_l_at_the_tensor_frac_decides_every_block() {
        let m = mags(1024);
        for block in [8usize, 128, 1024] {
            let fracs = block_operand_fracs::<Fp8>(&m, block);
            let big = m.iter().copied().max().unwrap();
            let tensor_frac = operand_frac::<Fp8>(big);
            let mut shifted_stayed_in_budget = true;
            for (i, &w) in m.iter().enumerate() {
                let f_b = fracs[i / block];
                // `f_b <= tensor_frac` ALWAYS: `operand_frac` is monotone in its
                // argument and a block max cannot exceed the tensor max. It is
                // what makes the pre-shift a left shift and not a division.
                assert!(f_b <= tensor_frac, "block frac above the tensor frac at i={i}");
                let w_shift = w << (tensor_frac - f_b);
                shifted_stayed_in_budget &= magnitude_in_budget::<B>(w_shift);
                for rank in [0usize, 1, 63, 127, 128, 129, 200, 255] {
                    let q = fp8_of_rank(rank);
                    for sign in [false, true] {
                        assert_eq!(
                            rounding_ok(sign, w, f_b, q),
                            rounding_ok(sign, w_shift, tensor_frac, q),
                            "block={block} i={i} w={w} f_b={f_b} F={tensor_frac} rank={rank}"
                        );
                    }
                }
            }
            // THE ONE CAVEAT, MEASURED rather than assumed: the pre-shift can
            // push a magnitude out of the 62-bit budget, and when it does the
            // route needs the shift taken modulo the budget (or the site
            // declined) rather than a panic. It does NOT fire on this fixture.
            eprintln!(
                "[MLPH-PREMISE] block={block} tensor_frac={tensor_frac} \
                 pre-shift in budget: {shifted_stayed_in_budget}"
            );
        }
    }

    /// **BLOCKERS 2 AND 3 (per-block and tensor-wide MAXIMALITY) ARE ONE
    /// EXHIBITED ELEMENT EACH, not a MAX argument.**
    ///
    /// `f_b = operand_frac(max_b)` is, by `operand_frac`'s own definition (the
    /// least `f` with `max_b <= sat << f`), the CONJUNCTION of
    ///
    /// * an upper bound over the whole block — `w_i <= sat << f_b` for every
    ///   `i`, which is a range predicate per element, and
    /// * a lower bound witnessed by ONE element — `f_b = 0`, or some `w_j >
    ///   sat << (f_b - 1)`.
    ///
    /// The second is what the scoping calls a MAX argument. It is not one: a
    /// prover that EXHIBITS `j` discharges it in `O(1)` per block, and the
    /// conjunction is then equivalent to the equality. That is #14's own option
    /// 2 ("one opened element exhibiting the argmax at a Boolean point"), which
    /// §4 does not carry over.
    ///
    /// Asserted as an IFF over the fixture, and the negative direction is
    /// asserted too — a wrong `f_b` must fail one of the two halves, or the
    /// reduction would be vacuous.
    #[test]
    fn maximality_is_an_upper_bound_plus_one_exhibited_element() {
        let (sat_m, sat_k) = <Fp8 as crate::dyadic::Dyadic>::max_dyadic();
        let sat = (sat_m as u128) << sat_k;
        let m = mags(1024);
        let block = 128usize;
        let fracs = block_operand_fracs::<Fp8>(&m, block);
        for (b, chunk) in m.chunks(block).enumerate() {
            let honest = fracs[b];
            // The reduction, stated as a closure so the negative direction runs
            // the SAME predicate the positive one does.
            let holds = |f: u32| {
                let upper = chunk.iter().all(|&w| (w as u128) <= (sat << f));
                let lower = f == 0 || chunk.iter().any(|&w| (w as u128) > (sat << (f - 1)));
                upper && lower
            };
            assert!(holds(honest), "block {b}: the honest frac must satisfy both halves");
            // …and NOTHING ELSE does. A coarser `f` is the flushing attack
            // (`operand_frac`'s own doc: "a zeroed operand is not an
            // approximation of the forward"); a finer one saturates.
            for f in 0..=(honest + 4) {
                if f != honest {
                    assert!(!holds(f), "block {b}: frac {f} must fail, honest is {honest}");
                }
            }
            // The exhibit is ONE index, and it exists.
            if honest > 0 {
                let j = chunk
                    .iter()
                    .position(|&w| (w as u128) > (sat << (honest - 1)))
                    .expect("the lower half is witnessed by an element of the block");
                assert!((chunk[j] as u128) <= (sat << honest), "…and that element is in range");
            }
        }
        // The TENSOR-wide row (blocker 3) is the same statement at block = n, so
        // it is one more exhibited element, not a second mechanism.
        let all = block_operand_fracs::<Fp8>(&m, m.len())[0];
        assert_eq!(all, operand_frac::<Fp8>(m.iter().copied().max().unwrap()));
        assert_eq!(all, *fracs.iter().max().unwrap(), "the tensor frac IS the max block frac");
    }

    /// **BLOCKER 4 (TIGHTENING) IS THE SAME PRIMITIVE A THIRD TIME.**
    ///
    /// `check_tightened_tz` demands `min_i tz(w_i) == 0` — i.e. that some
    /// magnitude is ODD — or a declared frac of zero. Over a committed column
    /// that is one exhibited element with an odd-ness predicate, the same shape
    /// as the maximality exhibit and not a "tightening substitute".
    ///
    /// The `None` arm (an all-zero buffer) is the one case that genuinely has no
    /// exhibit, and it is also the one where the honest declaration is 0, so it
    /// needs no witness at all.
    #[test]
    fn tightening_is_one_odd_element() {
        let m = mags(1024);
        let tz = m.iter().filter(|&&w| w != 0).map(|w| w.trailing_zeros()).min();
        let exhibited_odd = m.iter().any(|&w| w != 0 && w.trailing_zeros() == 0);
        assert_eq!(tz == Some(0), exhibited_odd, "tz == 0 IS `some magnitude is odd`");
        // The degenerate arm: no exhibit exists and none is needed.
        let zeros = vec![0u64; 8];
        assert_eq!(zeros.iter().filter(|&&w| w != 0).map(|w| w.trailing_zeros()).min(), None);
    }
}
