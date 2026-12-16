//! **The auditor's half of `zkml_proto::resident::mlp::sound`** — the resident
//! MLP-half forward VERIFIER, its statement/proof records, and the PUBLIC SiLU
//! spec the A5 forgery gate holds a prover's table to.
//!
//! What did NOT cross, and why: `MlpHalfWitness`, `CommittedW`, `MlpHalfWeights`,
//! `MlpWeightSide` and every `prove_*` / `cast_*` / `*_edge_stats` helper name a
//! `DeviceResident`, a `GpuPipeline` or a `LigeroProverState`, so Cargo would
//! refuse them here — which is the enforcement, not a convention. `silu_table_for`
//! is the PROVER's table constructor and stayed with them deliberately: its own
//! doc says a gate that fed it the same closure it hands the verifier "would be
//! comparing the code under test against itself".
//!
//! Impl-block tax (TCB_SPLIT_MAP.md §9.3's predictor): the six types that crossed
//! (`MlpHalfDims`, `MlpHalfProof`, `MlpWeightCommitments`, `MlpFwdExtras`,
//! `MlpHalfFwdClaims`, `SiluIndexSpec`) carry ZERO inherent impls between them.
//! All thirteen `impl` blocks in the prover file sit on witness/diagnostic types
//! that stayed. Predicted zero, paid zero.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::skel::v4port::Site as V4Site;
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::mlp::base::silu_ref;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of an MLP half.
#[derive(Clone, Copy, Debug)]
pub struct MlpHalfDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// **THE GATE CAST** — the second half of the committed MLP-lookup discharge
/// ([`committed_mlp_lookup_on`]). `Some` exactly on that arm, in both directions.
///
/// `frac` is the WIDE gate buffer's own exponent, `mlp.gate` in the exponent
/// ledger. It is a proof field for the same reason [`MlpHalfProof::h_frac`] is:
/// the reduction reads it and the capture reads it, and nothing else forces the
/// two to agree. `resident::model::sound::validate_exponent_rows` holds it to
/// `mul(frac(operand), frac(Wgate))` by EQUALITY — the row that was already
/// there for the capture's copy, now applied to the proof's.
///
/// The cast's own DECLARED frac is `frac + gate_shift`, i.e. the exponent at
/// which the fp8 targets state the DESCALED pre-activation. That is the value
/// [`crate::cast::absorb_cast_frac`] binds, and it is derived on both sides from
/// this field and the (separately ledgered) input-edge shift — never handed.
pub struct GateCastProof {
    pub frac: u32,
    pub cast: reduce::CastReduceProof<Fp8>,
}

/// **THE COMMITTED LOOKUP** (version 2) — the `perm` reveal replaced.
///
/// # What the pieces are for
///
/// The LogUp instance proves that every element of the folded column
/// `w[i] = gate_q[i] + λ·silu[i]` is a row of the DERIVED table folded the same
/// way, and hands back `w(pt_b)` at a point it squeezes itself. That is a
/// MULTISET statement; it says nothing about which position holds which row, so
/// on its own it cannot discharge the incoming `silu` claim (which sits at the
/// hadamard's point) nor emit a `gate_q` claim.
///
/// The ANCHOR is what makes it positional: `silu` is Ligero-committed BEFORE λ
/// is squeezed, opened at the incoming claim's point (which discharges that
/// claim outright) and again at `pt_b`. `gate_q(pt_b)` is then DERIVED as
/// `w(pt_b) − λ·silu(pt_b)` — never handed — and pushed into the gate cast.
///
/// # Why λ has to come after the commitment
///
/// With λ squeezed first, a prover could pick `silu` to make an off-table pair
/// fold onto a table row. The commitment root is absorbed first, so both columns
/// are fixed before λ exists and the fold's error is `|table|/p²` (255 rows,
/// **2^-119**) rather than a Schwartz–Zippel test over GF(p).
/// `committed_cast_logup`'s block comment above `verify_logup_virtual_ext`
/// carries the derivation, including why the union does NOT run over positions.
pub struct GateLogupProof {
    /// Ligero commitment to `silu` — the evaluation anchor. Absorbed before λ.
    pub silu_comm: LigeroCommitment,
    /// `silu` opened at the INCOMING claim's point. Verified against the
    /// incoming claim's own value, so it discharges it: no value crosses.
    pub silu_at_in: LigeroProofExt,
    /// `silu(pt_b)` and its opening. The one handed scalar in this record, and
    /// the opening is what binds it.
    pub silu_at_b: E,
    pub silu_at_b_proof: LigeroProofExt,
    pub logup: crate::committed_cast_logup::LogupInstVirtual,
}

/// **THE COMMITTED `mlp.h`** — the operand-edge cast without the reveal.
///
/// # The three calls, and why none of them is new
///
/// `docs/findings/mlp-residual.md` §4 says this site needs "a MAX argument over
/// committed columns — the thing Design L does not have". Run, it does not:
///
/// 1. **`rounding_ok` reads only `mag·2^-frac_bits`**, in both its branches, so
///    for `F = tensor_frac >= f_b` the per-block rounding
///    `rounding_ok(s, w, f_b, q)` is `rounding_ok(s, w << (F - f_b), F, q)`.
///    ONE Design L instance at the single scalar `F`, over the PRE-SHIFTED
///    buffer `h' = h·2^(F - f_b)`, decides every block —
///    `one_design_l_at_the_tensor_frac_decides_every_block` asserts the
///    equivalence exhaustively. That is the whole of the VARIANT blocker.
/// 2. The per-block powers `2^(F - f_b)` are PUBLIC, and with the buffer read as
///    `(n/block) x block` a public per-row power is
///    [`reduce::rowscale_reduce`]'s statement verbatim. Two calls, one each side
///    of the cast, and `absorb_row_scales` is what binds the vector.
/// 3. **`f_b = operand_frac(max_b)` splits into an upper bound over the block and
///    a lower bound witnessed by ONE element** (`operand_frac`'s own definition;
///    `maximality_is_an_upper_bound_plus_one_exhibited_element` asserts the iff
///    and its negative direction).
///
/// # The upper half is FREE, and that is the load-bearing find
///
/// Design L's non-exception constraint refuses any `|w| >= T` outright
/// (`committed_cast_lean`'s AC-7: "a saturating `|w|` has no alphabet row within
/// a half-ulp, so `U` leaves its range"), and its `T = MANT_MAX·2^(f+K_MAX)` IS
/// `sat << f` — the same number the upper half needs. So at `frac_bits = F` over
/// `h'`, Design L already proves `mag_i <= sat << f_b` for every element of every
/// block, and this arm buys it for nothing. It is also why [`Self::exhibit`] can
/// be one element per block instead of a range argument per element.
///
/// The arm therefore REQUIRES an empty saturation exception list: a listed
/// element is disclosed as completely as the reveal path disclosed every element
/// (that module's own words), which is the channel this exists to close.
pub struct HCommittedProof {
    /// One operand frac per block. PUBLIC and absorbed twice, by the two
    /// `rowscale` calls — the verifier CHECKS each against [`Self::exhibit`]
    /// rather than trusting it, and derives the tensor frac as their max.
    pub fracs: Vec<u32>,
    /// One element per block witnessing its frac's LOWER half: the index within
    /// the block, the sign, and the magnitude at `h_frac`. The verifier checks
    /// `operand_frac(mag) == fracs[b]`, which with Design L's upper bound is the
    /// equality `f_b = operand_frac(max_b)`.
    ///
    /// **This is the arm's whole disclosure**: one magnitude and one position
    /// per `block` elements, against the reveal arm's nine bytes per element.
    pub exhibit: Vec<(u32, bool, u64)>,
    /// **THE ODD WITNESS** — `(block, index-in-block, sign, magnitude at `h_frac`)`
    /// for ONE element of `h` whose magnitude is ODD, i.e. `trailing_zeros == 0`.
    ///
    /// It exists for the exponent ledger's `mlp.h` row, not for this argument.
    /// `check_tightened_tz` pins `h_frac` to `scale::tighten`'s unique answer from
    /// BELOW by demanding `min_i tz(m_i) == 0`, and a minimum is an EXISTENTIAL:
    /// one odd magnitude, tied to `h` at its own point, settles it exactly. There
    /// is no bound and no over-declaration here.
    ///
    /// [`Self::exhibit`] cannot serve. Its elements are each block's ARGMAX,
    /// chosen to satisfy `operand_frac(mag) == fracs[b]`, and a subset's minimum
    /// can only OVER-state the tightening — MEASURED at the gate fixture, the
    /// exhibit's own `tz` minimum is 6 where the buffer's is 0, which would refuse
    /// an honest proof.
    ///
    /// Nothing here checks that the magnitude IS odd: `layer_exp_probe` reads its
    /// `trailing_zeros` and `check_tightened_tz` is what accepts or rejects, so
    /// this argument stays a pure tie of a claimed value to the committed buffer
    /// and the ledger keeps its own row.
    pub odd: (u32, u32, bool, u64),
    /// The claim on `h` at the exhibited points, fused with the chain's own.
    pub exhibit_join: reduce::BatchClaimsProof,
    /// `h_op -> q·2^(F-f_b)`: the incoming operand claim divided by the public
    /// per-block residual, so what reaches Design L is a claim on the alphabet
    /// values themselves.
    pub down: reduce::RowscaleReduceProof,
    /// `h' -> h`: the same public per-block power, undone. The cast itself rides
    /// [`MlpHalfProof::h_cast`], which on this arm carries Design L instead of
    /// the blocked reveal — one field, one meaning, and the two arms cannot both
    /// be populated.
    pub up: reduce::RowscaleReduceProof,
}

pub struct MlpHalfProof {
    /// **THE ROW-SCALE CERTIFICATE** (`BREAK3_RIDERS.md` rider 1), site 2 of 3.
    /// `Some` exactly when `rowscale_certify::rowscale_cert_version() >= 1`;
    /// both mismatches are refused, so nothing in the wire carries the choice.
    pub xc_rowscale_cert: Option<crate::rowscale_certify::RowScaleCertProof>,
    pub down: reduce::MatmulReduceProof,
    /// `Some` on the COMMITTED weight side, `None` on the VIRTUAL one (where the
    /// weight claim leaves this unit for the caller's fused master tie).
    pub down_open: Option<LigeroProofExt>,
    /// Fuse of the forward `h_op` claim with the caller's extras — the BACKWARD's
    /// `grad_Wdown = h_opᵀ·grad_out` contraction. See [`MlpFwdExtras::h_op`].
    pub h_op_join: Option<reduce::BatchClaimsProof>,
    /// **The operand-edge tie** ([`MlpHalfWitness::h_op`]): reduces the
    /// down-GEMM's `h_op` claim to a claim on the WIDE `h`. An existing argument
    /// at a new site — the same `cast_reduce` the `x3`/`out` bf16 hatches use,
    /// only to `Fp8`.
    pub h_cast: reduce::CastReduceProof<Fp8>,
    /// The frac `h_cast`'s revealed MAGNITUDES are stated at — the wide `h`'s own
    /// exponent. Bound by the exponent ledger's `mlp.h` row (NOT by
    /// `CAST_FRAC_TAG`, which since the per-tensor scale carries `h_op_frac`);
    /// validated as `mlp.h` by `resident::model::sound::validate_exponents`.
    pub h_frac: u32,
    /// The frac `h_cast` DECLARES — the per-tensor operand scale. Absorbed under
    /// [`crate::cast::CAST_BLOCK_TAG`] inside `cast_reduce_blocked`; validated by
    /// EQUALITY as `mlp.h_op` by `resident::model::sound::validate_exponents`, AND
    /// re-derived from the reveal inside `verify_chained_blocked_ext` itself.
    pub h_op_frac: u32,
    /// **WALL #6 — the block size** the operand cast used. Public, and checked
    /// against `scale::operand_block(n)` by the verifier: a prover that shrinks it
    /// to one element per block would flush nothing at all, so it is a parameter
    /// that has to be pinned, not merely absorbed.
    pub h_op_block: usize,
    /// **THE COMMITTED `mlp.h`** — see [`HCommittedProof`]. `Some` exactly when
    /// `committed_mlp_h_on()`, and then `h_cast` is the arm's Design L cast
    /// rather than the blocked reveal.
    pub h_committed: Option<HCommittedProof>,
    pub swiglu: reduce::HadamardReduceProof,
    /// Fuse of the forward `silu` claim with the caller's extra claims on the same
    /// buffer — `None` when there are none (see [`MlpFwdExtras`]).
    pub silu_join: Option<reduce::BatchClaimsProof>,
    pub lookup: reduce::LookupReduceProof,
    /// **THE COMMITTED MLP-LOOKUP DISCHARGE** — see [`GateCastProof`] and
    /// [`committed_mlp_lookup_on`]. `Some` exactly on that arm; both mismatches
    /// are refused, so the proof carries no flag the verifier trusts.
    pub gate_cast: Option<GateCastProof>,
    /// **VERSION 2 ONLY** — see [`GateLogupProof`]. `Some` exactly at version 2,
    /// and version 2 additionally requires `lookup`'s perm to be EMPTY: there is
    /// no gather permutation on this arm and a non-empty one would be a reveal
    /// the verifier never looks at.
    pub gate_logup: Option<GateLogupProof>,
    /// Fuse of the forward `gate` claim with the caller's extras.
    pub gate_join: Option<reduce::BatchClaimsProof>,
    /// Fuse of the forward `up` claim with the caller's extras.
    pub up_join: Option<reduce::BatchClaimsProof>,
    pub gate_mm: reduce::MatmulReduceProof,
    pub gate_open: Option<LigeroProofExt>,
    pub up_mm: reduce::MatmulReduceProof,
    pub up_open: Option<LigeroProofExt>,
    pub normed_batch: reduce::BatchClaimsProof,
    /// **The INPUT operand-edge tie** (wall #5b): reduces the fused gate/up
    /// operand claim — which is about `normed_op`, the fp8 tensor the GEMMs
    /// multiplied — to a claim on the WIDE `normed`. `None` when the edge is off
    /// (the training twin), and then the reduction is transcript-identical to the
    /// pre-#5b one.
    pub normed_cast: Option<reduce::CastReduceProof<Fp8>>,
    /// The frac `normed_cast`'s revealed MAGNITUDES are stated at — `normed`'s own
    /// exponent, `rowscale(frac(xc), frac(rf))`. Ledgered as `mlp.normed` and
    /// validated there by EQUALITY.
    pub normed_frac: u32,
    /// The frac `normed_cast` DECLARES — the input edge's per-tensor scale.
    /// Absorbed under `CAST_FRAC_TAG`; validated by EQUALITY as `mlp.normed_op`.
    pub normed_op_frac: u32,
    /// Fuse of the WIDE-`normed` claim (post-tie) with the caller's extras. `None`
    /// when the edge is off, because then `normed_batch` already fused them.
    pub normed_wide_join: Option<reduce::BatchClaimsProof>,
    /// **ISSUE #123: the committed B3 arm's whole disclosure** — `(index, sign,
    /// magnitude at normed_frac)` of `normed`'s ARGMAX, tied to the wide buffer
    /// at its own binary point inside `normed_wide_join`. `Some` exactly when
    /// `normed_cast` is committed ([`committed_normed_arm`]). With Design L's
    /// empty exception list it is what the `mlp.normed_op` ledger row reads in
    /// place of the reveal's widest magnitude: the exception list bounds the max
    /// from above, the exhibit from below.
    pub normed_exhibit: Option<(u32, bool, u64)>,
    pub norm: reduce::RowscaleReduceProof,
    /// Fuse of the forward `xc` claim with the caller's extras.
    pub xc_join: Option<reduce::BatchClaimsProof>,
    pub cast: reduce::CastReduceProof<Bf16>,
    /// Total O(2ⁿ) bytes the two reveal-based steps move D→H.
    pub reveal_bytes: usize,
}

/// The verifier's view of [`MlpWeightSide`].
pub enum MlpWeightCommitments<'a> {
    Committed(&'a LigeroCommitment, &'a LigeroCommitment, &'a LigeroCommitment),
    Virtual,
}

/// Claims a caller has ALREADY raised on this half's FORWARD activations, to be
/// fused into the forward chain at the point it consumes each buffer.
///
/// This is where the training composition's two chains MEET. The backward spine
/// (`prove_mlp_bwd_adjoint_sound`) states five forward-activation claims and binds
/// none of them; handing them in here makes the forward reduction discharge the
/// RLC of {its own claim, the backward's}, so the backward is now differentiating
/// the buffer the forward chain reduces to the committed anchors.
///
/// Empty (the default) reproduces the inference chain's transcript EXACTLY: every
/// join is skipped, not batched with a one-element list (which would cost a
/// sum-check and change the transcript for no statement).
#[derive(Clone, Copy, Default)]
pub struct MlpFwdExtras<'a> {
    /// **THE COMMITTED ROW-SCALE LINK**, at
    /// `committed_rowscale::slot_mlp(l)`. Twin of
    /// [`crate::resident::attn::sound::AttnPublic::rowscale`] — it rides in the
    /// struct the MLP half is already handed so that no signature moves, and
    /// `resident::layer_sound::verify_layer_sound` DERIVES it from the attention
    /// link it was given (the two slots are adjacent by construction), so no
    /// layer index is threaded either. `None` = today's plaintext `mlp_rf`.
    pub rowscale: Option<crate::committed_rowscale::RowScaleRef<'a>>,
    pub xc: &'a [EvalClaim<E>],
    pub normed: &'a [EvalClaim<E>],
    pub gate: &'a [EvalClaim<E>],
    pub silu: &'a [EvalClaim<E>],
    pub up: &'a [EvalClaim<E>],
    /// **THE OPERAND-EDGE JOIN.** Claims on `h_op` — the fp8 left operand of the
    /// down-GEMM ([`MlpHalfWitness::h_op`]) — raised by the BACKWARD's
    /// `grad_Wdown = h_opᵀ·grad_out` contraction.
    ///
    /// This one is not like its four siblings, which fuse a backward claim onto a
    /// buffer the forward would have claimed anyway. Here the join is the ONLY
    /// thing that makes the weight gradient a gradient of the PROVEN forward: the
    /// backward's `outer_reduce` raises a claim about whatever buffer it
    /// contracted, and fusing it into the RLC the forward's `matmul_reduce`
    /// already discharges is what pins that buffer to `h_op`. A prover that
    /// contracted the wide `h` states a claim the forward's `h_op` cannot satisfy,
    /// and the batch sum-check refuses it.
    ///
    /// It costs ZERO extra reveal — the alternative discharge, a second
    /// `cast_reduce_scaled` inside the backward, would duplicate the largest
    /// reveal in the half on the critical path of a training step.
    pub h_op: &'a [EvalClaim<E>],
    /// **THE MLP GATE LOGUP'S HIDING CLASS** (issue #99 D2): the run is
    /// private AND the statement carries `HidingPolicy::ACTIVATIONS` —
    /// `AttnPublic::private_run && AttnPublic::hide_activations`, DERIVED by
    /// both `layer_sound`s from the attention half's public parameters, exactly
    /// as `rowscale` is. On, the three commitments of [`GateLogupProof`] (the
    /// `silu` anchor and the LogUp's `h0`/`h1`) carry the `K·T` pad and every
    /// one of their six openings a mask row. `false` (the default) is the open
    /// arm, byte-identical to before the class reached this family.
    pub hide_activations: bool,
}

/// **THE MLP GATE LOGUP'S HIDING CLASS** (issue #99 D2) — ONE body for both
/// `layer_sound`s: the run is private AND the statement carries
/// `HidingPolicy::ACTIVATIONS`. See [`MlpFwdExtras::hide_activations`].
pub fn mlp_gate_hides(private: bool, acts: bool) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if MLP_GATE_OPEN_FOR_AB.with(|c| c.get()) {
        return false;
    }
    private && acts
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// **TEST-ONLY, THREAD-LOCAL**: force this family OPEN under the class, so
    /// an in-process A/B prices it alone
    /// (`redteam_acthide::mlp_gate_class_ab_at_the_gate_fixture_min_of_5`).
    /// Absent from a production build.
    pub static MLP_GATE_OPEN_FOR_AB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Everything a forward MLP half reduces to.
pub struct MlpHalfFwdClaims {
    /// The chain's output: the claim on the half's INPUT `x2`.
    pub x2: EvalClaim<E>,
    /// The three fp8 weight views. On the COMMITTED side they have already been
    /// opened inside this unit; on the VIRTUAL side they are the caller's
    /// `fwd_views`.
    pub wgate: EvalClaim<E>,
    pub wup: EvalClaim<E>,
    pub wdown: EvalClaim<E>,
}

/// Verifier side of `zkml_proto::resident::mlp::sound::join_extra`.
pub(crate) fn verify_join_extra(
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    verify_join_extra_at("batch", n_vars, base, extra, t, proof)
}

/// [`verify_join_extra`] at a named call site (C1a class A: q_join).
pub(crate) fn verify_join_extra_at(
    site: &str,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    match (extra.is_empty(), proof) {
        (true, None) => Some(base),
        (false, Some(pr)) => {
            let mut cs = Vec::with_capacity(1 + extra.len());
            cs.push(base);
            cs.extend_from_slice(extra);
            reduce::verify_batch_claims_at(site, n_vars, &cs, t, pr)
        }
        _ => None,
    }
}

/// [`verify_join_extra`] for `zkml_proto::resident::mlp::sound`'s FIAT-SHAMIR
/// gate, which drives a `GpuPipeline` and therefore cannot live in this crate.
///
/// **Absent from every non-test build.** `test-support` is enabled only by
/// `zkml-proto`'s `[dev-dependencies]`, so the auditor's production surface does
/// not grow by one symbol — which is the point. Promoting `verify_join_extra`
/// itself to `pub` would have been a real (if small) enlargement of the TCB's
/// public API for a test's convenience, and the crate already carries the
/// mechanism for not doing that.
#[cfg(feature = "test-support")]
pub fn verify_join_extra_for_test(
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    verify_join_extra(n_vars, base, extra, t, proof)
}

/// One bin per fp8 code: the SiLU table's length on the sound inference path.
pub const SILU_TABLE_LEN: usize = 256;

/// The VALUE-ORDERED rank of an fp8 value — the SiLU table's bin index.
///
/// e4m3 is sign-magnitude, so `(exp << 3) | mantissa` is already ascending in
/// magnitude (subnormals `0..7` then the normals); the negatives are that order
/// reversed, below the positives. Order-preserving by construction, which is
/// what makes the whole index map monotone.
pub fn fp8_rank(q: Fp8) -> usize {
    let code = ((q.exp as usize) << 3) | (q.mantissa as usize); // 0..=127
    debug_assert!(code < 128, "non-canonical Fp8 {q:?}");
    if q.sign {
        127 - code
    } else {
        128 + code
    }
}

/// Inverse of [`fp8_rank`]: the fp8 value bin `i` stands for. This is the
/// abscissa the public table's entry `i` is SiLU evaluated at.
pub fn fp8_of_rank(i: usize) -> Fp8 {
    assert!(i < SILU_TABLE_LEN, "fp8 rank out of range");
    let (sign, code) = if i < 128 { (1u32, (127 - i) as u32) } else { (0u32, (i - 128) as u32) };
    <Fp8 as crate::dyadic::Dyadic>::from_bits((sign << 7) | code)
}

/// **THE INDEX MAP.** The bin of the gate activation `v`, i.e. of the TRUE
/// pre-activation `v·2^-gate_shift`.
///
/// `gate_frac` is the exponent at which the gate buffer's field elements are
/// exact dyadics (`mul(frac(normed_op), frac(Wgate))` — both public leaves),
/// and it is REQUIRED: a field element alone does not denote a real number
/// without its denominator, which is exactly the confusion the old
/// `canonical(...)` index made. Since `v = ±m·2^-gate_frac`, the descale is a
/// pure EXPONENT shift on the same integer mantissa — no field multiply, and
/// the quantizer is the float-free integer one.
///
/// **`gate_shift` IS THE OPERAND EDGE'S PAYBACK AT THE NONLINEARITY** (wall
/// #5b). With the input edge on, the gate the GEMM produced denotes `gate·2^σ`;
/// SiLU is not linear, so the scale cannot ride through the table the way
/// `up`'s rides through the hadamard into the escape-hatch cast. It leaves
/// here, in the only place a public map can put it: the bin is chosen at the
/// DESCALED value. Both `σ` and `gate_frac` are recomputed by EQUALITY rows in
/// `resident::model::sound::validate_exponents` (`mlp.normed`, `mlp.normed_op`,
/// `mlp.gate`) before this spec is consulted, so neither is a free prover
/// parameter — and now that the index MOVES with them (σ±1 shifts every bin by
/// one fp8 binade = 8 ranks), the lookup itself rejects a wrong one too.
pub fn silu_index(v: B, gate_frac: u32, gate_shift: i64) -> usize {
    // CLAMPED, and that is a hardening not a rounding: `gate_shift` reaches here
    // from a prover-produced capture, and every exponent in the format lives in
    // ±16 or so. The map this replaced multiplied by `wide::pow2(-σ as i32)`,
    // which ASSERTS `|e| < 1024` — i.e. a capture carrying a wild σ PANICKED the
    // verifier before the ledger could refuse it. Clamping keeps the map total;
    // the clamped value saturates the alphabet, and the `mlp.normed*` rows refuse
    // the σ regardless.
    // `saturating_add` before the clamp: `gate_shift` is an `i64` off a capture,
    // and `gate_frac as i64 + i64::MIN` overflows the ADDITION before the clamp
    // ever sees it (a debug-build panic, i.e. the same verifier abort by another
    // route).
    let exp2 = -(gate_frac as i64).saturating_add(gate_shift).clamp(-4096, 4096);
    // …and the same for `gate_frac`, which `decompose_exact_dyadic` feeds to the
    // same `pow2`. Past the mantissa budget nothing decomposes anyway, so this
    // costs an honest run nothing.
    let decoded = (gate_frac <= crate::scale::MANTISSA_BITS)
        .then(|| crate::wide::decompose_exact_dyadic(v, gate_frac, crate::scale::MANTISSA_BITS))
        .flatten();
    match decoded {
        Some((sign, mag)) => fp8_rank(Fp8::quantize_dyadic(sign, mag, exp2 as i32)),
        // NOT an exact dyadic at the declared `gate_frac`, or past the 62-bit
        // mantissa budget. Two different situations, and the second is the only
        // one the word "saturate" is honest about:
        //
        //  * an exact dyadic too WIDE for the budget — a real value, off the top
        //    of the alphabet, and `scaled`'s centred sign IS its sign, so
        //    saturating that way is monotone and right;
        //  * something that is not a dyadic at `gate_frac` at all — a prover
        //    fabrication, which HAS no real value, so its "sign" is a scrambled
        //    residue and no monotonicity claim is being made about it. What is
        //    required of it is only that the map be TOTAL and DETERMINISTIC (a
        //    verifier may not panic on a hostile table, and the entry still has
        //    to satisfy `check_table_spec` against whatever bin it lands in).
        //
        // The sign is read off `v·2^gate_frac`, the quantity `decompose` itself
        // looked at — NOT off the raw `v`, which for a fractional element is
        // unrelated to its sign (`wide::is_centered_nonnegative`'s own warning),
        // and which made the FIRST case pick the wrong end.
        None => {
            let scaled = v * crate::wide::pow2::<B>(gate_frac.min(crate::scale::MANTISSA_BITS) as i32);
            if crate::wide::is_centered_nonnegative(scaled) {
                SILU_TABLE_LEN - 1
            } else {
                0
            }
        }
    }
}

/// The two PUBLIC exponents the SiLU spec reads off the MLP capture, together
/// so a caller cannot pass one and forget the other.
///
/// Both are pinned by EQUALITY rows in
/// `resident::model::sound::validate_exponents` (`mlp.gate` for `gate_frac`;
/// `mlp.normed` + `mlp.normed_op` for `gate_shift`), which is what keeps the
/// `silu_specs` provenance rule intact while the values physically arrive
/// through a prover-produced capture: a moved exponent is refused by the
/// ledger, and — since the RT45 fix — by the lookup as well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluIndexSpec {
    pub gate_frac: u32,
    pub gate_shift: i64,
}

/// The PUBLIC pointwise map a FAITHFUL-INFERENCE layer's SiLU gather realizes:
/// `v ↦ silu_table[silu_index(v, …)]`, over the public dyadic table the CALLER
/// handed the forward (`resident::model::faithful_inference::LayerWeights::silu_table`,
/// gathered through that module's `derive_perm`).
///
/// This is the STATEMENT [`crate::stark::attn::ext::check_table_spec`] holds the
/// prover-supplied `Table` to on that path. The table must be the caller's own
/// public parameter — building it from anything inside a `LayerCapture` (which
/// the prover produces) would reintroduce the A5 forgery it exists to close.
/// Use [`silu_spec_public`] to remove the array from the statement entirely.
///
/// It lives here, next to [`silu_table_for`] and the A5 gate, rather than
/// beside `derive_perm`: `resident::model::faithful_inference` is the FORWARD, and a
/// statement parameter belongs on the verifier's side of the wall.
pub fn silu_spec_of(silu_table: &[B], idx: SiluIndexSpec) -> impl Fn(B) -> B + '_ {
    assert_eq!(silu_table.len(), SILU_TABLE_LEN, "the SiLU table has one entry per fp8 bin");
    move |v: B| silu_table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

/// **THE PUBLIC TABLE, RECOMPUTED FROM THE DEFINITION.** `table[i] =
/// T(silu(fp8_of_rank(i)))` — the output format `T` applied to real SiLU at the
/// bin's own abscissa.
///
/// A verifier calls this instead of trusting an array, which is what makes the
/// SiLU statement checkable end to end: the binning is [`silu_index`] (public
/// integer arithmetic on public exponents) and the CONTENT is this (public f64
/// SiLU, quantized by the public format). Nothing about the nonlinearity is
/// taken on the prover's word.
///
/// `T` is the output grid: `Fp8` is the shipped choice — the table is a class-1
/// LEAF, so its exponent enters the MLP chain whole, and fp8 contributes ≤ 9
/// bits where bf16 contributes ≤ 21 (CODESIGN §2.2's first lever; with bf16 the
/// real checkpoint's `mlp out` needs 63 bits against a 62-bit budget).
pub fn silu_public_table<T: crate::dyadic::Dyadic>() -> Vec<B> {
    (0..SILU_TABLE_LEN)
        .map(|i| T::quantize(silu_ref(fp8_of_rank(i).dequantize())).to_field::<B>())
        .collect()
}

/// [`silu_spec_of`] over the table this crate RECOMPUTES ([`silu_public_table`])
/// rather than over a supplied array — the verifier-side constructor for the
/// real path. A prover who tampers with one entry of the table its forward
/// gathered from produces a witness table that misses this spec, and
/// `check_table_spec` rejects.
pub fn silu_spec_public<T: crate::dyadic::Dyadic>(idx: SiluIndexSpec) -> impl Fn(B) -> B {
    let table = silu_public_table::<T>();
    move |v: B| table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

/// **THE PUBLIC SiLU-DERIVATIVE TABLE, RECOMPUTED FROM THE DEFINITION.**
/// `table[i] = T(silu'(fp8_of_rank(i)))` — the backward twin of
/// [`silu_public_table`], over the same 256 fp8 bins and the same
/// [`silu_index`] binning, so the forward SiLU gather and the backward SiLU'
/// gather share an alphabet by construction
/// (`stark::attn::ext::tables_share_alphabet`).
///
/// `silu'(x) = sigma(x) + x*sigma(x)*(1 - sigma(x))`
/// ([`crate::stark::train::ext::silu_prime_ref`]).
pub fn silu_prime_public_table<T: crate::dyadic::Dyadic>() -> Vec<B> {
    (0..SILU_TABLE_LEN)
        .map(|i| {
            T::quantize(crate::stark::train::ext::silu_prime_ref(fp8_of_rank(i).dequantize()))
                .to_field::<B>()
        })
        .collect()
}

/// [`silu_spec_public`] for the DERIVATIVE — the public pointwise map a
/// backward's proof-supplied `deriv_table` must implement.
///
/// **This exists because of `archive:verifier-boundary` finding #3.** The training
/// bench's "public spec" was `|v| v + v + 5` — the IDENTICAL closure it also
/// handed `model_backward`, so `check_table_spec` was comparing the prover's
/// table against the prover's own code and `silu_table_for`'s doc says exactly
/// what that is worth ("a gate that fed it the same closure it hands the
/// verifier would be comparing the code under test against itself"). A spec is
/// only a statement if it is a DEFINITION; this is the definition.
pub fn silu_prime_spec_public<T: crate::dyadic::Dyadic>(idx: SiluIndexSpec) -> impl Fn(B) -> B {
    let table = silu_prime_public_table::<T>();
    move |v: B| table[silu_index(v, idx.gate_frac, idx.gate_shift)]
}

// ---------------------------------------------------------------------------
// THE COMMITTED MLP-LOOKUP DISCHARGE — the gather table stops being the data
// ---------------------------------------------------------------------------
//
// ## What the reveal arm ships, and why it is the MLP's biggest channel
//
// The shipping lookup gathers against `resident::mlp::sound::silu_table_for`'s
// table: the DEDUPLICATED gate values of the block, worst case all `s·d_ff` of
// them, carried in the statement as `mlp_table_inputs`/`_outputs` and indexed by
// a revealed `perm`. So `table.inputs[perm[i]]` IS `gate[i]`, exactly, at every
// position — `docs/findings/mlp-residual.md` §6 prices it at 640 MiB/layer at
// the reference shape against `mlp.h`'s 288, and the same document's §1 shows
// that exact `gate` is the observation side of `Wgate`'s linear solve.
//
// ## What this arm ships instead
//
// `silu_index` is already an fp8 quantisation of the TRUE pre-activation, so the
// statement `silu = SiluOut[silu_index(gate)]` factors into two arguments this
// tree already has:
//
//   1. a CAST `gate_q = fp8(gate·2^-gate_shift)` — [`reduce::cast_reduce_scaled`]
//      at [`reduce::CastSite::CommittedEligible`], i.e. Design L when
//      `ZKML_COMMITTED_CAST=1` admits the site and the reveal otherwise;
//   2. the SAME chained lookup, against [`public_gate_table`] — 256 rows both
//      sides DERIVE from `fp8_of_rank` and the public SiLU spec.
//
// The model does not move: `silu[i]` is the same field element either way (the
// gather's output is `SiluOut[rank]` in both), which is why the arm can be
// A/B'd on bit-identical logits.
//
// ## What still leaks, stated
//
// `perm` is still revealed, and on this arm it is the fp8 RANK of the
// pre-activation — 8 bits per element instead of the element. That kills the
// EXACT linear solve for `Wgate` and shrinks the channel from 16 B/element of
// statement plus a wide index to one byte per element and a 256-row table. It
// does NOT hide `silu`, which is still the public table's output at a revealed
// index — so `Wup`'s `h/silu` observation survives this arm. Eliminating that
// needs the perm reveal replaced by a committed LogUp
// (`committed_cast_logup::prove_logup_virtual_ext`) over the folded pair, which
// in turn needs an evaluation anchor for `silu` at the LogUp's own point — a
// commitment this arm does not build. Read the PR for the accounting.

/// **Does this process run the COMMITTED `mlp.h`?**
/// `ZKML_COMMITTED_MLP_H`, **default off = the per-block reveal**, i.e. what
/// ships today.
///
/// Class `S` in `FLAGS.md`: it changes WHAT IS PROVEN. Prover and verifier that
/// disagree produce and expect different proof SHAPES —
/// `MlpHalfProof::h_committed` is `Some` on exactly one of them and
/// [`verify_mlp_half_sound_general`] refuses both mismatches.
///
/// **VALUE-parsed, and it panics on anything else** — `FLAGS.md` incident 1.
pub fn committed_mlp_h_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedMlpHOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_MLP_H") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_MLP_H={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CMLPH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_mlp_h_on`]. RAII.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedMlpHOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedMlpHOverride {
    pub fn on(v: bool) -> Self {
        CommittedMlpHOverride(CMLPH_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<bool> {
        CMLPH_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedMlpHOverride {
    fn drop(&mut self) {
        CMLPH_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **THE PUBLIC PER-BLOCK POWERS.** `2^(F - f_b)` for the pre-shift and its
/// inverse for the descale — one body, so the two `rowscale` calls and the
/// prover's own buffer build cannot drift.
///
/// `None` when any `f_b` exceeds `F`, which an honest prover cannot produce
/// (`operand_frac` is monotone and a block max cannot exceed the tensor max) and
/// a hostile one must not be able to turn into a panic.
pub fn block_shift_scales(fracs: &[u32], tensor_frac: u32, up: bool) -> Option<Vec<B>> {
    fracs
        .iter()
        .map(|&f| {
            if f > tensor_frac || tensor_frac - f >= 1024 {
                return None;
            }
            let d = (tensor_frac - f) as i32;
            Some(crate::wide::pow2::<B>(if up { d } else { -d }))
        })
        .collect()
}

/// **WHICH MLP-LOOKUP PROTOCOL does this process run?**
/// `ZKML_COMMITTED_MLP_LOOKUP`, **default 0 = the witness gather table
/// everywhere**, i.e. exactly what ships today.
///
/// | version | gather table | how `silu = SiluOut[gate]` is bound |
/// |--:|---|---|
/// | 0 | `table_from_witness` — the DEDUPLICATED pre-activations, in the statement | chained lookup, `perm` REVEALED. `table.inputs[perm[i]]` IS `gate[i]`. |
/// | 1 | [`public_gate_table`] — 255 rows, DERIVED | chained lookup, `perm` REVEALED. It is now the fp8 RANK, so `gate` leaves the wire but `silu` does not. |
/// | 2 | the same derived table | **committed LogUp** over the folded pair, anchored on a Ligero commitment of `silu`. No `perm` at all; the only table-sized reveal is the 255 multiplicities. |
///
/// Class `S` in `FLAGS.md`: it changes WHAT IS PROVEN. Prover and verifier that
/// disagree produce and expect different proof SHAPES —
/// `MlpHalfProof::gate_cast` and `::gate_logup` are `Some` on exactly the
/// versions that carry them, and [`verify_mlp_half_sound_general`] refuses every
/// mismatch — the same contract [`crate::cast::committed_cast_version`] has.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read would
/// turn the argument ON at `ZKML_COMMITTED_MLP_LOOKUP=0`, which is incident 1 of
/// `FLAGS.md`; reading an unrecognised value as "off" is the quieter version of
/// the same defect.
pub fn committed_mlp_lookup_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedMlpLookupOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_MLP_LOOKUP") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            "2" => 2,
            other => panic!(
                "ZKML_COMMITTED_MLP_LOOKUP={other:?} is not a known MLP-lookup protocol version \
                 (expected 0, 1 or 2)"
            ),
        },
    }
}

/// Does this process run the DERIVED gather table at all? True at versions 1 and
/// 2, which is the clause the forward and the gate cast branch on.
pub fn committed_mlp_lookup_on() -> bool {
    committed_mlp_lookup_version() >= 1
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CMLPLK_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_mlp_lookup_version`].
/// RAII. Thread-local and not `set_var` for the reason
/// [`crate::committed_requant::CommittedRequantOverride`] gives: the suite runs
/// in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedMlpLookupOverride(Option<u32>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedMlpLookupOverride {
    pub fn on(v: u32) -> Self {
        CommittedMlpLookupOverride(CMLPLK_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub(crate) fn get() -> Option<u32> {
        CMLPLK_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedMlpLookupOverride {
    fn drop(&mut self) {
        CMLPLK_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **THE 256-ROW PUBLIC GATHER TABLE**, derived — never shipped, never trusted.
///
/// `inputs` are the fp8 alphabet's own values, which is what
/// [`reduce::cast_reduce_scaled`]'s outgoing claim is about (`q.to_field()`, the
/// DESCALED quantised pre-activation). `outputs[j]` is the public SiLU spec at
/// the SCALED abscissa `inputs[j]·2^gate_shift`, because `silu_out` bins with
/// [`silu_index`], which descales — so this is `SiluOut[rank(inputs[j])]` and
/// the forward's gather is unchanged.
///
/// # Three things this has to get right, and each is a refusal
///
/// * **`±0` collide.** `fp8_of_rank(127)` is `-0` and `fp8_of_rank(128)` is `+0`;
///   both embed as the field zero, so the alphabet has 255 distinct values, not
///   256. The row is emitted once — and only if the two ranks agree on their
///   output, which is [`crate::resident::mlp::sound::table_from_witness`]'s "the
///   gather is not a function of gate" assertion in its verifier-side form. A
///   caller-supplied SiLU table that disagrees at the two zeros gets `None`.
/// * **Canonical order.** [`crate::stark::attn::ext::check_table_spec`] requires
///   `inputs` strictly increasing in `into_bigint` order, which the value order
///   is not (negatives are large residues). Sorted here; the argument does not
///   care which order a table is in, only that both sides agree.
/// * **`gate_shift`'s domain.** It arrives as an `i64` difference of two
///   ledgered `u32`s. Out of [`crate::wide::pow2`]'s cached range is a refusal,
///   not a panic: a verifier may not abort on a hostile capture.
pub fn public_gate_table(silu_out: &dyn Fn(B) -> B, gate_shift: i64) -> Option<Table<B>> {
    let e = i32::try_from(gate_shift).ok()?;
    if e.abs() >= 1024 {
        return None;
    }
    let scale = crate::wide::pow2::<B>(e);
    let mut rows: Vec<(B, B)> = (0..SILU_TABLE_LEN)
        .map(|i| {
            let v = <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(i));
            (v, silu_out(v * scale))
        })
        .collect();
    rows.sort_by(|a, b| {
        use ark_ff::PrimeField as _;
        a.0.into_bigint().cmp(&b.0.into_bigint())
    });
    // The ±0 pair, and any other collision a hostile alphabet could produce: one
    // row, and only if the spec agrees with itself on it.
    let mut inputs = Vec::with_capacity(SILU_TABLE_LEN);
    let mut outputs = Vec::with_capacity(SILU_TABLE_LEN);
    for (v, o) in rows {
        match inputs.last() {
            Some(&prev) if prev == v => {
                if *outputs.last()? != o {
                    return None;
                }
            }
            _ => {
                inputs.push(v);
                outputs.push(o);
            }
        }
    }
    Some(Table { inputs, outputs })
}

/// **THE COMMITTED LOOKUP, VERIFIER SIDE.** Discharges the incoming `silu`
/// claim and returns the `gate_q` claim at the LogUp's own point.
///
/// Transcript order, and every step of it is load-bearing:
///
/// 1. the `silu` commitment root — BEFORE λ, so the column is fixed before the
///    fold's challenge exists;
/// 2. the incoming claim (`absorb_claims_ext`, the same call the cast makes),
///    then its OPENING, checked against the claim's own value. Nothing crosses:
///    the verifier hands `pcs.verify_ext` the value it already holds, so a
///    prover cannot restate `silu` at that point;
/// 3. λ from GF(p²) — base-field λ would make the fold a Schwartz–Zippel test
///    over GF(p) with error `|table|/p`;
/// 4. the LogUp, which squeezes `pt_b` itself and returns `w(pt_b)`;
/// 5. `silu(pt_b)`, opened against the SAME root;
/// 6. `gate_q(pt_b) = w(pt_b) − λ·silu(pt_b)`, DERIVED.
///
/// The two openings are at points squeezed on opposite sides of the LogUp, which
/// is the property that makes the multiset statement positional.
///
/// `hide` is [`MlpFwdExtras::hide_activations`]: the class of all three
/// commitments, DERIVED from the statement and never read off the proof (the
/// decoded commitments carry roots only). Each is committed at `n_vars +
/// helper_pad_vars(..)` and opened at the claim's point zero-extended.
pub fn verify_gate_logup(
    pcs: &LigeroPcs,
    table: &Table<B>,
    n_vars: usize,
    silu_claim: &EvalClaim<E>,
    t: &mut Transcript,
    gl: &GateLogupProof,
    hide: bool,
) -> Option<EvalClaim<E>> {
    use crate::committed_cast_logup::{helper_pad_vars, zero_extended};
    let _g = crate::profile::scope("vfy.mlp_logup");
    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    let silu_comm = LigeroCommitment::with_hiding(gl.silu_comm.root, hide);
    pcs.absorb_commitment_root(&silu_comm, t);
    crate::cast::absorb_claims_ext(t, std::slice::from_ref(silu_claim));
    if !pcs.verify_ext(
        &silu_comm,
        &zero_extended(&silu_claim.point, e),
        silu_claim.value,
        &gl.silu_at_in,
        n_vars + e,
        t,
    ) {
        return None;
    }
    let lambda = crate::goldilocks::challenge_goldilocks2(t);
    let folded = fold_gate_table(table, lambda);
    let (pt_b, w_b) = crate::committed_cast_logup::verify_logup_virtual_ext_hiding(
        &folded, n_vars, pcs, t, &gl.logup, hide,
    )?;
    if !pcs.verify_ext(&silu_comm, &zero_extended(&pt_b, e), gl.silu_at_b, &gl.silu_at_b_proof, n_vars + e, t) {
        return None;
    }
    Some(EvalClaim { point: pt_b, value: w_b - lambda * gl.silu_at_b })
}

/// The λ-fold of the derived table — ONE body, so the prover's witness fold and
/// the verifier's table fold cannot drift.
pub fn fold_gate_table(table: &Table<B>, lambda: E) -> Vec<E> {
    table
        .inputs
        .iter()
        .zip(&table.outputs)
        .map(|(&a, &b)| crate::goldilocks::lift(a) + lambda * crate::goldilocks::lift(b))
        .collect()
}

/// The λ-fold of the WITNESS pair, the same body as [`fold_gate_table`] applied
/// pointwise. Prover-side; kept here so the two folds sit together.
pub fn fold_gate_witness(gate_q: &[B], silu: &[B], lambda: E) -> Vec<E> {
    gate_q
        .iter()
        .zip(silu)
        .map(|(&a, &b)| crate::goldilocks::lift(a) + lambda * crate::goldilocks::lift(b))
        .collect()
}

/// **THE COMMITTED `mlp.h`, VERIFIER SIDE** — see [`HCommittedProof`].
///
/// Order, and each step is load-bearing:
///
/// 1. `fracs` and `exhibit` are shape-checked, then **`f_b` is CHECKED, not
///    read**: `operand_frac(mag_b) == fracs[b]` for the exhibited element. With
///    Design L's `|w| < T` over the whole pre-shifted buffer that is exactly
///    `f_b = operand_frac(max_b)`.
/// 2. `tensor_frac` is DERIVED as `max_b f_b` and compared with the ledgered
///    `h_op_frac` — the `mlp.h_op` row's recomputation, off public data instead
///    of off a reveal.
/// 3. `h_op -> q` by the public per-block residual, Design L, then `h' -> h`.
/// 4. the exhibited elements are turned into claims on `h` at their own BINARY
///    points, with PUBLIC values `±mag·2^-h_frac`, and fused with the chain's
///    claim. Without this the exhibit would be a number the prover asserts about
///    a buffer nothing ties it to.
///
/// The fuse comes LAST so that the points it evaluates at are fixed before the
/// batching challenge is squeezed.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    h_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.mlp_h_committed");
    if block == 0 || !block.is_power_of_two() || h_frac > reduce::FRAC_DOMAIN_MAX {
        return None;
    }
    let n = 1usize << n_vars;
    if block > n {
        return None;
    }
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let nblocks = 1usize << nr;
    if hc.fracs.len() != nblocks || hc.exhibit.len() != nblocks {
        return None;
    }
    // (1) EVERY block frac is checked against its own exhibited element, and the
    //     index is range-checked so the binary point below is inside the block.
    for (b, (&f, &(idx, _, mag))) in hc.fracs.iter().zip(&hc.exhibit).enumerate() {
        if idx as usize >= block {
            return None;
        }
        if !crate::cast::magnitude_in_budget::<B>(mag) {
            return None;
        }
        if f != crate::scale::operand_frac::<Fp8>(mag) {
            return None;
        }
        let _ = b;
    }
    // (2) the tensor frac is the MAX of the block fracs — derived, then held to
    //     the ledgered value the rest of the chain uses.
    if tensor_frac != hc.fracs.iter().copied().max().unwrap_or(0) {
        return None;
    }
    // (3) the three reductions.
    let down_scale = block_shift_scales(&hc.fracs, tensor_frac, false)?;
    let q_claim = reduce::verify_rowscale_reduce(&down_scale, nr, nc, h_op_claim, t, &hc.down)?;
    // Design L, at the SINGLE scalar `tensor_frac`. `CommittedEligible` plus the
    // `Some(committed)` arm inside is what refuses a reveal here: this arm may
    // not silently fall back to publishing `h`.
    if cast.committed.is_none() || !cast.cast.revealed.is_empty() {
        return None;
    }
    let hp_claim = reduce::verify_cast_reduce_scaled::<Fp8>(
        reduce::CastSite::CommittedEligible,
        &q_claim,
        n_vars,
        h_frac,
        tensor_frac,
        t,
        cast,
    )?;
    let up_scale = block_shift_scales(&hc.fracs, tensor_frac, true)?;
    let h_claim = reduce::verify_rowscale_reduce(&up_scale, nr, nc, &hp_claim, t, &hc.up)?;
    // (4) the exhibit, tied to `h` at its own binary points, and the ODD witness
    //     the exponent ledger's `mlp.h` row reads. Both are range-checked here so
    //     the binary points below are inside the buffer; whether the odd one is
    //     actually odd is `check_tightened_tz`'s question, not this argument's.
    let (ob, oi, osign, omag) = hc.odd;
    if oi as usize >= block || ob as usize >= nblocks || !crate::cast::magnitude_in_budget::<B>(omag)
    {
        return None;
    }
    let mut claims = Vec::with_capacity(2 + nblocks);
    claims.push(h_claim);
    claims.extend(exhibit_claims(&hc.exhibit, nr, nc, h_frac)?);
    claims.push(exhibit_claim_at(ob as usize, oi, osign, omag, nr, nc, h_frac));
    reduce::verify_batch_claims(n_vars, &claims, t, &hc.exhibit_join)
}

/// **`mlp.h` AT STATEMENT VERSION 3, VERIFIER SIDE: OPTION (c)** (spec 10.18).
///
/// The exact cast runs over `h` itself at each block's own frac (the staged
/// layer's `H` unit), so there is no row-scale reduction, no pre-shift and no
/// odd witness: those fields must hold the canonical stub. The block fracs are
/// the P2 `hfracs` of the layer statement; each is held to its exhibit
/// (`operand_frac(m_b) = f_b`, `m_b` in budget) and the tensor frac to their
/// max. The exhibits join the cast's claim on `h` (rule (c9)).
#[allow(clippy::too_many_arguments)]
pub fn verify_option_c_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    h_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.mlp_h_option_c");
    if block == 0 || !block.is_power_of_two() || h_frac > reduce::FRAC_DOMAIN_MAX {
        return None;
    }
    let n = 1usize << n_vars;
    if block > n {
        return None;
    }
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let nblocks = 1usize << nr;
    if hc.fracs.len() != nblocks || hc.exhibit.len() != nblocks {
        return None;
    }
    // The canonical stub: nothing else rides in the dropped fields.
    if hc.odd != (0, 0, false, 0) || !hc.down.is_stub() || !hc.up.is_stub() || !cast.is_skipped() {
        return None;
    }
    // The statement's `hfracs` are the proof's (P2 bound them already).
    if crate::skel::full::stmt_hfracs().as_deref() != Some(hc.fracs.as_slice()) {
        return None;
    }
    for (&f, &(idx, _, mag)) in hc.fracs.iter().zip(&hc.exhibit) {
        if idx as usize >= block || !crate::cast::magnitude_in_budget::<B>(mag) {
            return None;
        }
        if f != crate::scale::operand_frac::<Fp8>(mag) {
            return None;
        }
    }
    if tensor_frac != hc.fracs.iter().copied().max().unwrap_or(0) {
        return None;
    }
    let c6 = crate::skel::full::v_cast(
        zkml_verifier::fasr_next::cast_kind::H,
        0,
        h_op_claim,
        n_vars,
        tensor_frac,
        t,
    )?;
    let mut claims = Vec::with_capacity(1 + nblocks);
    claims.push(c6);
    claims.extend(exhibit_claims(&hc.exhibit, nr, nc, h_frac)?);
    reduce::verify_batch_claims(n_vars, &claims, t, &hc.exhibit_join)
}

/// `mlp.h` at statement version 4, form B1 (spec 11.3 (e)): the layer's `H`
/// unit takes the operand claim; the stub carries no `hfracs` and no exhibits.
fn verify_b1_h(
    h_op_claim: &EvalClaim<E>,
    n_vars: usize,
    hc: &HCommittedProof,
    cast: &reduce::CastReduceProof<Fp8>,
    t: &mut Transcript,
) -> Option<EvalClaim<E>> {
    if !b1_stub_ok(hc, cast) {
        return crate::skel::v4port::named(NAME_B1_STUB);
    }
    crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, n_vars, t)
}

pub(crate) const NAME_B1_STUB: &str = "mlp.h B1 stub carries a nonzero field";

/// The B1 stub binds every byte it carries: each field empty or zero.
pub(crate) fn b1_stub_ok(hc: &HCommittedProof, cast: &reduce::CastReduceProof<Fp8>) -> bool {
    use ark_ff::Zero;
    hc.fracs.is_empty()
        && hc.exhibit.is_empty()
        && hc.odd == (0, 0, false, 0)
        && hc.exhibit_join.sumcheck.round_polys.is_empty()
        && hc.exhibit_join.f_final.is_zero()
        && hc.exhibit_join.masked.is_none()
        && hc.down.is_stub()
        && hc.down.masked.is_none()
        && hc.up.is_stub()
        && hc.up.masked.is_none()
        && cast.is_skipped()
}

/// **THE `mlp.h_op_s` ROW WITHOUT A REVEAL** — the committed twin of
/// [`crate::cast::blocked_operand_frac`], which is `max_i (d_{b(i)} − k_i)` over
/// the cast's TARGET exponents and therefore unreadable when no target is
/// published.
///
/// # Why there is no tight witness here, and what this costs instead
///
/// The obligation splits the way the maximality rows did — an upper bound over
/// every element plus a one-element exhibit — but in the OPPOSITE direction. The
/// attained half would be free (one more argmin exhibit). The other half is
/// `∀i: k_i >= d_{b(i)} − h_s`, a LOWER bound on every target's exponent, i.e.
/// "every element of `h_op` is a multiple of `2^-h_s`". Design L's non-exception
/// constraint gives `|w| < T`, an UPPER bound on magnitude, and buys nothing
/// here; the argmax exhibit is the wrong witness for the same reason. A tight
/// discharge needs a divisibility/range argument over the committed column,
/// which is a new obligation shape and not a call that already ships.
///
/// So this is the format bound, `max_b (F − f_b) + (−K_MIN)`: every fp8 row has
/// `k >= K_MIN`, so `d_b − k_i <= d_b + 9 <= max_b d_b + 9`, with no reference to
/// the data at all. **It is not a new policy.** It is
/// [`crate::resident::model::sound::committed_alphabet_frac`] — red team round 14's
/// exposure 3, where `revealed_frac` came back 0 on the committed arm and was
/// replaced by the format's own finest grid — with the PUBLIC per-block residual
/// added, which is the only thing wall #6 changed about the site.
///
/// # What it costs, MEASURED, and what it does not cost
///
/// The row goes from the buffer's own grid to an upper bound on it, so `mlp.out`
/// is declared `δ = bound − true` fracs finer than it needs to be. That does NOT
/// change the model arithmetic: a field element in this tree carries the exact
/// rational, `frac` only asserts that the element times `2^frac` is a small
/// integer, and `cast::rounding_ok` reads `mag·2^-frac_bits` — the REAL value —
/// in both its branches. The same `out`, the same bf16 targets, the same
/// residual. What δ buys is nothing and what it spends is δ bits of
/// `scale::MANTISSA_BITS` at `mlp.out` and at the escape-hatch cast, plus up to
/// one more Ozaki int8 limb in the down-GEMM's operand decomposition. Both are
/// the direction `committed_alphabet_frac` already documents as safe, and
/// `magnitude_in_budget` is what refuses a buffer that has spent too many.
///
/// `fracs` is the PUBLIC per-block vector [`verify_committed_h`] has already
/// checked against the exhibit, so this is a derivation off public data, not a
/// declaration — the row stays an EQUALITY.
pub fn committed_blocked_operand_frac(fracs: &[u32], tensor_frac: u32) -> u32 {
    let spread = fracs.iter().map(|&f| tensor_frac.saturating_sub(f)).max().unwrap_or(0);
    spread + (-crate::committed_cast_lean::K_MIN) as u32
}

/// **DOES THIS SITE RUN THE COMMITTED `mlp.h`?** [`committed_mlp_h_on`] AND the
/// cast discharge that arm is built on.
///
/// Both clauses, in one body, because they are not independent: the arm hands its
/// pre-shifted column to `cast_reduce_scaled` at [`reduce::CastSite::
/// CommittedEligible`], and when [`reduce::committed_cast_discharge`] says no —
/// `ZKML_COMMITTED_CAST` unset, or the site below `COMMITTED_CAST_MIN_VARS`, or a
/// frac outside Design L's window — that call FALLS BACK TO THE REVEAL. The
/// result was a proof carrying `h_committed` AND a full 256-element reveal, which
/// [`verify_committed_h`]'s own `cast.committed.is_none()` guard then refuses.
/// Fail-closed, but it burns a whole run to find out, and it is why
/// `ZKML_COMMITTED_MLP_H=1` alone never reached the whole-model path.
///
/// Prover and verifier call THIS, so the arms cannot disagree.
pub fn committed_h_arm(n_vars: usize, h_op_frac: u32) -> bool {
    crate::skel::option_c_on()
        || committed_mlp_h_on()
        && reduce::committed_cast_discharge::<Fp8>(
            reduce::CastSite::CommittedEligible,
            n_vars,
            h_op_frac,
        )
}

/// **ISSUE #123: does `mlp.normed` (site B3) take the committed arm?** Under
/// cast VERSION 2 — every private bundle — yes, at every width: the reveal
/// published `S × d_model` elements per layer at EVERY shape, the reference
/// included, under a profile named closed-weights. The ledger blocker
/// ([`reduce::CastSite::CommittedEligible`]'s B3 note) is closed by
/// [`MlpHalfProof::normed_exhibit`]. Versions 0/1 keep the reveal, so `open`
/// and every v1 measurement and golden are byte-identical. A frac outside
/// Design L's window under version 2 is refused by the prover
/// (`private_cast_reveal_refusal`), never revealed.
///
/// Prover and verifier call THIS, so the arms cannot disagree.
pub fn committed_normed_arm() -> bool {
    // Version 4 has no reveal arm: `operand_f` is the format read (spec 10.18).
    crate::cast::committed_cast_version() >= 2 || crate::skel::silu_swap_on()
}

/// The tag both MLP forwards use for the SwiGLU product's budget diagnostics, so
/// a `[FRACBUF]` line, a budget panic and [`committed_h_refusal`] all name the
/// same buffer. Re-exported from the prover crate under its old path.
pub const H_SITE: &str = "mlp h (silu⊙up)  [operand edge]";

/// **THE `mlp.h` REFUSAL, AS A VALUE** — `Some(msg)` exactly when the flag says
/// the committed arm is ON and [`committed_h_arm`] says it cannot fire.
///
/// One spelling, three readers: the site that would otherwise build the
/// downgraded proof (`resident::mlp::sound::prove_mlp_half_sound`), the PROVER's
/// post-forward check (`resident::model::sound`, which raises it before the
/// reverse chain rather than at the failing layer of it), and the pre-flight
/// (`examples/hfrac_preflight.rs`, which raises it before anything is
/// committed). A second copy of this predicate is exactly the drift
/// [`committed_h_arm`]'s own doc exists to prevent.
///
/// `layer` is the model layer index when the caller knows it — the site did not,
/// which is why `docs/findings/chat-demo.md` §3.2 could say "at some layer
/// between 1 and 16" and no more.
pub fn committed_h_refusal(layer: Option<usize>, n_vars: usize, h_op_frac: u32) -> Option<String> {
    if !committed_mlp_h_on() || committed_h_arm(n_vars, h_op_frac) {
        return None;
    }
    let where_ = match layer {
        Some(l) => format!(" at LAYER {l}"),
        None => String::new(),
    };
    Some(format!(
        "{H_SITE}{where_}: ZKML_COMMITTED_MLP_H=1 but the committed CAST discharge does not \
         fire at this site (n_vars {n_vars}, h_op_frac {h_op_frac}). `prove_committed_h` hands \
         its pre-shifted column to `CastSite::CommittedEligible`, which then falls back to the \
         REVEAL — the proof would carry `h_committed` and a full {}-element reveal at once, and \
         `verify_committed_h` refuses exactly that. Set ZKML_COMMITTED_CAST=1, and check \
         `cast::committed_cast_site`: n_vars must be >= {} and the target frac inside Design \
         L's window [{}, {}].",
        1usize << n_vars,
        crate::cast::committed_cast_min_vars(),
        crate::cast::COMMITTED_CAST_FRAC_MIN,
        crate::cast::COMMITTED_CAST_FRAC_MAX,
    ))
}

/// The exhibited elements as claims on `h`: a BINARY point per block and the
/// public value the exhibit asserts there.
///
/// The point layout is `[col vars || row vars]`, matching
/// `reduce::verify_rowscale_reduce`'s own split — the within-block index in the
/// low variables, the block index in the high ones. ONE definition, because a
/// second copy of an index-to-point map is a second protocol.
pub fn exhibit_claims(
    exhibit: &[(u32, bool, u64)],
    nr: usize,
    nc: usize,
    h_frac: u32,
) -> Option<Vec<EvalClaim<E>>> {
    Some(
        exhibit
            .iter()
            .enumerate()
            .map(|(b, &(idx, sign, mag))| exhibit_claim_at(b, idx, sign, mag, nr, nc, h_frac))
            .collect(),
    )
}

/// ONE exhibited element as a claim on `h` — the index-to-point map, and the only
/// copy of it. [`exhibit_claims`] is this over the per-block exhibit; the ODD
/// witness ([`HCommittedProof::odd`]) names its block explicitly and calls it
/// directly.
pub fn exhibit_claim_at(
    b: usize,
    idx: u32,
    sign: bool,
    mag: u64,
    nr: usize,
    nc: usize,
    h_frac: u32,
) -> EvalClaim<E> {
    let bit = |v: usize, i: usize| E::from(((v >> i) & 1) as u64);
    let point: Vec<E> =
        (0..nc).map(|i| bit(idx as usize, i)).chain((0..nr).map(|i| bit(b, i))).collect();
    let v = crate::wide::fixed_point_to_field::<B>(sign, mag, h_frac);
    EvalClaim { point, value: crate::goldilocks::lift(v) }
}

/// Is `table` the public SiLU table over the output format `T`? The check a
/// caller that keeps its own array should make before using it as a statement
/// parameter (`silu_spec_public` makes it unnecessary by construction).
pub fn silu_table_is_public_silu<T: crate::dyadic::Dyadic>(table: &[B]) -> bool {
    table == silu_public_table::<T>()
}

/// What a layer's SiLU table CONTENT was found to be, so a run can report — and
/// a deployment can REFUSE — a nonlinearity that is not the public one.
///
/// The lookup argument binds the gather to whatever table it is given; this is
/// the separate question of whether that table is SiLU. `Fp8`/`Bf16` mean the
/// array is byte-for-byte [`silu_public_table`], i.e. the verifier could have
/// (and, in [`silu_spec_public`], does) recompute it from the definition, so the
/// array is out of the statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiluContent {
    /// The public SiLU table with fp8 outputs — the shipped real-path table.
    Fp8,
    /// The public SiLU table with bf16 outputs (`ZKML_SILU_BF16`).
    Bf16,
    /// Something else. A protocol fixture's hash-derived content is legitimately
    /// here; a REAL run reporting this is proving a nonlinearity nobody checked.
    Unchecked,
}

impl std::fmt::Display for SiluContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SiluContent::Fp8 => write!(f, "public SiLU (fp8 outputs), verifier-recomputable"),
            SiluContent::Bf16 => write!(f, "public SiLU (bf16 outputs), verifier-recomputable"),
            SiluContent::Unchecked => write!(f, "NOT the public SiLU — content unchecked"),
        }
    }
}

/// Classify a layer's SiLU table content — see [`SiluContent`].
pub fn silu_content_of(table: &[B]) -> SiluContent {
    if silu_table_is_public_silu::<Fp8>(table) {
        SiluContent::Fp8
    } else if silu_table_is_public_silu::<Bf16>(table) {
        SiluContent::Bf16
    } else {
        SiluContent::Unchecked
    }
}

/// **WHERE THE PER-TENSOR SCALE IS PAID BACK.** The frac the §2.2 escape-hatch
/// cast `out_c = bf16(out)` states its TARGETS at.
///
/// # Why the descale belongs at THIS cast and nowhere else
///
/// A field buffer's DENOTED real value does not depend on which valid frac it is
/// read at (`v` at `f` is `mag_f·2^-f` and `mag_{f+d} = mag_f·2^d`, the same
/// number) — so a scale cannot be introduced or removed by relabelling an
/// exponent. It is introduced by the operand-edge cast, which puts fp8 targets
/// denoting `h·2^s` on the grid, and it therefore propagates through the exact
/// field GEMM: `out = h_op·Wdown` denotes `out_real · 2^s`.
///
/// The hardware pipeline being attested removes it in exactly one place — the
/// DEQUANTIZE after the fp8 GEMM — and so does this: the escape-hatch cast
/// decodes `out` at its own exponent `out_frac = frac(h_op) + frac(Wdown)` and
/// states its bf16 targets at `out_frac + s`, i.e. it rounds `out·2^-s = out_real`.
/// Everything downstream (`x3 = x2 + out_c`, the next layer, the head) is
/// therefore untouched by the scale, and `mlp.out`'s own exponent stays the
/// format-only `mul(frac(h_op), frac(Wdown)) <= 18` that STATUS.md Table 3's fix
/// rests on.
///
/// # The negative-scale case, and why it needs no signed frac
///
/// `scale_shift` is NEGATIVE when the SwiGLU product's top was already above
/// fp8's largest finite value, so [`crate::scale::operand_frac`] had to shrink it
/// (the saturation-avoidance direction — measured live on the small synthetic
/// fixture, whose small-integer weights put `|h|` over 480). Then `out_frac + s`
/// can fall below zero, and a frac is a `u32`.
///
/// The fix is not a signed frac API but the property `scale`'s module doc already
/// states: **over-declaring a frac is exact and value-preserving.** Reading `out`
/// at `out_frac + lift` multiplies every revealed magnitude by `2^lift` and
/// denotes the same numbers, so the cast simply lifts first:
///
/// ```text
///   lift   = max(0, −(out_frac + s))
///   wide   = out_frac + lift
///   target = out_frac + lift + s = max(0, out_frac + s)
/// ```
///
/// Both non-negative, total, and the only cost is `lift` extra bits on this
/// cast's revealed mantissas (charged against the 62-bit budget by
/// `cast_reduce`'s own decode, which fails loudly if it ever mattered).
pub fn out_cast_fracs(out_frac: u32, scale_shift: i64) -> (u32, u32) {
    let want = out_frac as i64 + scale_shift;
    let lift = if want < 0 { (-want) as u32 } else { 0 };
    (out_frac + lift, (want + lift as i64) as u32)
}

/// Verifier for [`prove_mlp_half_sound`]: mirrors every reduction, re-checks the
/// two reveals with the HOST verifiers, and opens all three weight claims.
///
/// `silu_out` is the PUBLIC pointwise SiLU spec — a STATEMENT parameter the
/// caller must build from public block constants, NEVER from anything read out
/// of the proof. `table` ships WITH the proof ([`silu_table_for`] /
/// [`table_from_witness`] derive it from the witness's own gate values), so
/// without this parameter nothing tied its outputs to any function of its
/// inputs, and a prover ran the whole half with `silu(·) ≡ 42` and verified
/// (gate `a5_forged_lookup_tables_reject`).
/// [`crate::stark::attn::ext::verify_lookup_chained_spec_ext`] is transcript-
/// identical to the unbound verifier it replaces, so no prover change is needed.
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_half_sound(
    pcs: &LigeroPcs,
    w_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment), // gate, up, down
    rf: &[B],
    table: &Table<B>,
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MlpHalfProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    verify_mlp_half_sound_general(
        pcs,
        &MlpWeightCommitments::Committed(w_c.0, w_c.1, w_c.2),
        rf,
        table,
        x2_frac,
        dims,
        out_claim,
        &MlpFwdExtras::default(),
        t,
        proof,
        silu_out,
    )
    .map(|c| c.x2)
}

/// [`verify_mlp_half_sound`] with the weight side and the caller's extra
/// activation claims as parameters — the verifier for
/// [`prove_mlp_half_sound_general`].
///
/// `extras` must be re-derived by the verifier from its own replay of the chain
/// that raised them, NEVER read out of the proof.
///
/// # CALLER OBLIGATION: `t` must already bind `w_c`'s roots
///
/// Stated because it was not, and because "safe only by caller convention" is
/// the class this repo has now been bitten by five times (red team round 17).
/// This function's FIRST act is `reduce::verify_matmul_reduce(... &proof.down)`,
/// which squeezes the `W_down` sum-check challenges out of `t`; the root those
/// challenges are about does not enter until `pcs.verify_ext(down_c, ...)` a few
/// lines later, and it enters as an ABSORB inside the opening, not as a seed.
/// So on a FRESH transcript a prover reads the evaluation point first and picks
/// a commitment that matches it afterwards — the adaptive-commitment break that
/// `resident::model::train_sound::seed_transcript`'s own comment spells out ("a
/// prover who committed `W'` after seeing them could commit any polynomial that
/// merely AGREES with `W'` at those points").
///
/// **Not exploitable through either deployed chain, and this is why**: both
/// absorb every `gate`/`up`/`down` root before the first challenge, three levels
/// up. Inference —
/// `resident::model::sound::verify_model_sound_views` builds `roots` from every
/// layer's `wq/wo/wk/wv/gate/up/down` and hands it to
/// `verify_resident_head_sound`, whose first transcript operation is
/// [`crate::resident::head::sound::seed_head_transcript`]. Training —
/// `zkml_proto::resident::model::train_sound::seed_transcript` absorbs the same
/// set. A THIRD caller with its own transcript is what this note is for.
///
/// It is NOT fixed by absorbing the roots here: that would move the Fiat-Shamir
/// image and rebaseline all six FS golden tables, for a property the two chains
/// already have. The obligation is stated instead, and it belongs to whoever
/// supplies `w_c`.
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_half_sound_general(
    pcs: &LigeroPcs,
    w_c: &MlpWeightCommitments<'_>,
    rf: &[B],
    table: &Table<B>,
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    extras: &MlpFwdExtras<'_>,
    t: &mut Transcript,
    proof: &MlpHalfProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<MlpHalfFwdClaims> {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    // **THE MLP HALF SCREENS ITS OWN ROW SCALE** (2026-08-22). `rf` used to go
    // straight to `reduce::verify_rowscale_reduce`, which checks only its LENGTH
    // and absorbs it — so `mlp_rf[i] = 0` deleted layer `i`'s MLP contribution for
    // that token row and a negative entry sign-flipped it, both accepted, exactly
    // the class measured accepted at `final_rf` before 2026-08-04. The attention
    // half has screened `attn_r` inside `public_params_match_specs` and the head
    // has screened `final_rf` in `verify_resident_head_sound`; this is the third
    // site, same helper, same refusal semantics.
    //
    // BEFORE the first transcript operation, like the other two, so it absorbs
    // nothing and the six pinned FS golden tables do not move.
    //
    // As at the other two sites this is the cheap STRUCTURAL half only: it refuses
    // zero, negative and non-dyadic, and does NOT establish `r = 1/√(mean x²)`.
    // The certificate that would is `crate::rowscale_certify`, wired below at
    // version 1.
    //
    // NOT ON THE COMMITTED ARM — see the twin note in
    // `resident::attn::sound::public_params_match_specs` and
    // `crate::committed_rowscale`'s "what this arm does NOT establish".
    if extras.rowscale.is_none() && !crate::resident::attn::sound::row_scales_are_positive_dyadics(rf)
    {
        return None;
    }
    // THE SHAPE THE PROTOCOL VERSION DEMANDS, checked once and before the first
    // transcript operation. The inner dispatches below refuse their own
    // mismatches; this one closes version 0, whose arm never looks at
    // `gate_logup` at all.
    if proof.gate_logup.is_some() != (committed_mlp_lookup_version() >= 2) {
        return None;
    }

    let (h_op_claim, wdown_claim) = reduce::verify_matmul_reduce_w(V4Site::Down, None, ns, nf, nm, out_claim, t, &proof.down)?;
    match (w_c, &proof.down_open) {
        (MlpWeightCommitments::Committed(_, _, down_c), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Down, down_c, &wdown_claim.point, wdown_claim.value, o, nf + nm, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }
    // MEET the caller's `h_op` claims (the backward's `grad_Wdown` contraction),
    // on the OPERAND side of the cast. `extras.h_op` is re-derived by the verifier
    // from its own replay of the backward, never read out of the proof.
    let h_op_claim =
        verify_join_extra(ns + nf, h_op_claim, extras.h_op, t, proof.h_op_join.as_ref())?;
    // The operand-edge tie, verified. Wall #6: per-BLOCK scales, recomputed here
    // from the reveal rather than read out of the proof, and the block size held to
    // the public `scale::operand_block` of the shape — otherwise a prover shrinks
    // the block to one element, flushes nothing, and reports a fidelity number that
    // describes no pipeline. `proof.h_op_frac` is re-derived inside the call AND
    // cross-checked by `validate_exponents`' `mlp.h_op` row; `proof.h_frac` is
    // bound by the exponent ledger's `mlp.h` row.
    if proof.h_op_block != crate::scale::operand_block(1usize << (ns + nf)) {
        return None;
    }
    // THE DISCHARGE DISPATCH for the operand edge. Both mismatches refuse.
    // `committed_h_arm` and not `committed_mlp_h_on`: the arm is only reachable
    // where the cast discharge it is built on actually fires, and prover and
    // verifier read the same predicate so neither can be on the wrong branch.
    let h_claim = match (&proof.h_committed, committed_h_arm(ns + nf, proof.h_op_frac)) {
        (Some(hc), _) if crate::skel::silu_swap_on() => verify_b1_h(&h_op_claim, ns + nf, hc, &proof.h_cast, t)?,
        // version 4 has no revealed h cast: a missing h_committed is refused here, by name
        (None, _) if crate::skel::silu_swap_on() => return crate::skel::v4port::named(NAME_B1_STUB),
        (Some(hc), true) if crate::skel::option_c_on() => verify_option_c_h(
            &h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac, proof.h_op_block, t, hc,
            &proof.h_cast,
        )?,
        (Some(hc), true) => {
            verify_committed_h(&h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac,
                proof.h_op_block, t, hc, &proof.h_cast)?
        }
        (None, false) => reduce::verify_cast_reduce_blocked::<Fp8>(
            &h_op_claim, ns + nf, proof.h_frac, proof.h_op_frac, proof.h_op_block, t,
            &proof.h_cast,
        )?,
        _ => return None,
    };
    let (silu_claim, up_claim) = reduce::verify_hadamard_reduce_at("swiglu", ns + nf, &h_claim, t, &proof.swiglu)?;
    crate::skel::full::v_fwd_view(crate::skel::v4v::bwd_graph::View::Up, &up_claim);
    let silu_claim =
        verify_join_extra(ns + nf, silu_claim, extras.silu, t, proof.silu_join.as_ref())?;
    // BINDS THE TABLE to its public spec (A5). Routed through the resident twin
    // (finding #6): `reduce::verify_lookup_reduce` used to be a bare passthrough
    // to the unbound `verify_lookup_chained_ext` AND production-dead, so it was a
    // loaded gun on the shelf. It now takes the spec, and this is its caller.
    // Transcript-identical — the spec check draws and absorbs nothing.
    // THE DISCHARGE DISPATCH for the lookup channel. Both mismatches refuse, so
    // the `Option` is a SHAPE the statement's protocol version demands and not a
    // flag the verifier is handed — the contract `verify_cast_reduce_scaled`'s
    // two-arm `match` states for the cast.
    let gate_claim = match (&proof.gate_cast, committed_mlp_lookup_on()) {
        // Version 4 (spec 11.2): no lookup and no anchor; the gate cast meets
        // `SILU_code` at `r_h` in the layer.
        _ if crate::skel::silu_swap_on() => {
            if proof.gate_cast.is_some() || proof.gate_logup.is_some() || !proof.lookup.lookup.perm.is_empty() {
                return None;
            }
            crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::GATE, 0, &silu_claim, ns + nf, t)?
        }
        (Some(gc), true) => {
            // `gate_shift` is the input operand edge's σ, the scale the SiLU
            // gather has to pay back because the nonlinearity cannot carry it
            // (`silu_index`'s doc). Both terms are already pinned by EQUALITY
            // rows — `mlp.normed` and `mlp.normed_op` — so this is DERIVED from
            // ledgered publics, exactly as `resident::layer_sound`'s out-cast
            // descale derives the same difference.
            if proof.normed_frac > reduce::FRAC_DOMAIN_MAX
                || proof.normed_op_frac > reduce::FRAC_DOMAIN_MAX
                || gc.frac > reduce::FRAC_DOMAIN_MAX
            {
                return None;
            }
            let sigma = if proof.normed_cast.is_some() {
                proof.normed_frac as i64 - proof.normed_op_frac as i64
            } else {
                0
            };
            let pub_table = public_gate_table(silu_out, sigma)?;
            // The STATEMENT's table must BE the derived one. Without this the
            // arm would leave the 640 MiB/layer witness table on the wire while
            // the argument ran against a table nobody shipped.
            if pub_table.inputs != table.inputs || pub_table.outputs != table.outputs {
                return None;
            }
            // The spec at a DESCALED abscissa: `silu_out` bins with `silu_index`,
            // which descales, and the table's inputs are already descaled.
            let scale = crate::wide::pow2::<B>(i32::try_from(sigma).ok()?);
            let descaled_spec = |v: B| silu_out(v * scale);
            // VERSION 2 replaces the perm reveal with the committed LogUp; the
            // spec check still runs, over the same derived table, because it is
            // the statement that says the table is SiLU and it costs 255 rows.
            let gq_claim = match (&proof.gate_logup, committed_mlp_lookup_version() >= 2) {
                (Some(gl), true) => {
                    if !crate::stark::attn::ext::check_table_spec(&pub_table, &descaled_spec) {
                        return None;
                    }
                    // NO GATHER PERMUTATION EXISTS on this arm. A non-empty one
                    // would be a reveal nothing looks at, so it is refused
                    // rather than ignored.
                    if !proof.lookup.lookup.perm.is_empty() {
                        return None;
                    }
                    verify_gate_logup(pcs, &pub_table, ns + nf, &silu_claim, t, gl, extras.hide_activations)?
                }
                (None, false) => reduce::verify_lookup_reduce(
                    &silu_claim, ns + nf, &pub_table, &descaled_spec, t, &proof.lookup,
                )?,
                _ => return None,
            };
            // `gate_q = fp8(gate·2^-σ)`: the wide buffer decodes at `gc.frac` and
            // the targets state the descaled value, so the cast's DECLARED frac —
            // the one `absorb_cast_frac` binds — is `gc.frac + σ`. A frac the
            // shift pushes outside the domain is a refusal, never a panic.
            let target = u32::try_from(gc.frac as i64 + sigma).ok()?;
            reduce::verify_cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible,
                &gq_claim,
                ns + nf,
                gc.frac,
                target,
                t,
                &gc.cast,
            )?
        }
        (None, false) => {
            reduce::verify_lookup_reduce(&silu_claim, ns + nf, table, silu_out, t, &proof.lookup)?
        }
        _ => return None,
    };
    let gate_claim = verify_join_extra(ns + nf, gate_claim, extras.gate, t, proof.gate_join.as_ref())?;
    let up_claim = verify_join_extra(ns + nf, up_claim, extras.up, t, proof.up_join.as_ref())?;

    let (normed_a, wgate_claim) = reduce::verify_matmul_reduce_w(V4Site::Gate, None, ns, nm, nf, &gate_claim, t, &proof.gate_mm)?;
    match (w_c, &proof.gate_open) {
        (MlpWeightCommitments::Committed(gate_c, _, _), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Gate, gate_c, &wgate_claim.point, wgate_claim.value, o, nm + nf, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }
    let (normed_b, wup_claim) = reduce::verify_matmul_reduce_w(V4Site::Up, None, ns, nm, nf, &up_claim, t, &proof.up_mm)?;
    match (w_c, &proof.up_open) {
        (MlpWeightCommitments::Committed(_, up_c, _), Some(o)) => {
            if !crate::skel::v4port::open(pcs, V4Site::Up, up_c, &wup_claim.point, wup_claim.value, o, nm + nf, t) {
                return None;
            }
        }
        (MlpWeightCommitments::Virtual, None) => {}
        _ => return None,
    }

    // The INPUT operand edge, verified (wall #5b) — the mirror of the prover's
    // order: fuse the two OPERAND claims, tie them to the WIDE `normed` through
    // the fp8 cast, then meet the caller's wide-buffer extras. `proof.normed_op_frac`
    // is the per-tensor scale absorbed under `CAST_FRAC_TAG` here and recomputed
    // by EQUALITY off the reveal in `validate_exponents`' `mlp.normed_op` row;
    // `proof.normed_frac` is ledgered as `mlp.normed` and held to
    // `rowscale(xc, rf)` there.
    let mut normed_claims = vec![normed_a, normed_b];
    let edge_on = proof.normed_cast.is_some();
    if !edge_on {
        normed_claims.extend_from_slice(extras.normed);
    }
    let mut normed_claim =
        reduce::verify_batch_claims_at("normed_batch", ns + nm, &normed_claims, t, &proof.normed_batch)?;
    if let Some(nc) = &proof.normed_cast {
        // SITE B3: the reveal arm, or (issue #123, cast VERSION 2) the committed
        // arm plus ONE exhibited element — see the prover's twin of this call.
        let committed = committed_normed_arm();
        let site =
            if committed { reduce::CastSite::CommittedEligible } else { reduce::CastSite::RevealOnly };
        let v4 = crate::skel::silu_swap_on();
        normed_claim = if v4 {
            if !nc.is_skipped() {
                return None;
            }
            crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::NORMED, 0, &normed_claim, ns + nm, t)?
        } else {
            reduce::verify_cast_reduce_scaled::<Fp8>(
                site, &normed_claim, ns + nm, proof.normed_frac, proof.normed_op_frac, t, nc,
            )?
        };
        let mut wide_claims = vec![normed_claim.clone()];
        match (committed || v4, proof.normed_exhibit, &nc.committed) {
            (true, Some((idx, sign, mag)), None) if v4 => {
                if (idx as u64) >> (ns + nm) != 0 || !crate::cast::magnitude_in_budget::<B>(mag) {
                    return None;
                }
                wide_claims.push(exhibit_claim_at(0, idx, sign, mag, 0, ns + nm, proof.normed_frac));
            }
            (false, None, _) => {}
            // The exhibit pins the max from BELOW; an empty exception list is
            // what pins it from ABOVE (`|w| < T = sat·2^op_frac`). A listed
            // element would be a second, unbounded witness of the max.
            (true, Some((idx, sign, mag)), Some(c)) if c.lean.exceptions.is_empty() => {
                if (idx as u64) >> (ns + nm) != 0 || !crate::cast::magnitude_in_budget::<B>(mag) {
                    return None;
                }
                wide_claims.push(exhibit_claim_at(0, idx, sign, mag, 0, ns + nm, proof.normed_frac));
            }
            _ => return None,
        }
        wide_claims.extend_from_slice(extras.normed);
        if wide_claims.len() > 1 {
            normed_claim = reduce::verify_batch_claims(
                ns + nm,
                &wide_claims,
                t,
                proof.normed_wide_join.as_ref()?,
            )?;
        } else if proof.normed_wide_join.is_some() {
            return None;
        }
    } else if proof.normed_wide_join.is_some() || proof.normed_exhibit.is_some() {
        return None;
    }
    let xc_claim = reduce::verify_rowscale_reduce_arm(
        rf,
        extras.rowscale,
        ns,
        nm,
        &normed_claim,
        t,
        &proof.norm,
    )?;
    // THE ROW-SCALE CERTIFICATE (`BREAK3_RIDERS.md` rider 1), site 2 of 3, at
    // `BREAK3_ORDER` (`COMMITTED_CAST_BUILD.md` §12.2) step 4½.
    //
    // `in_frac` is `x2_frac`, and that is DERIVED rather than a new parameter:
    // `xc` is a Bf16 cast of an already-bf16 `x2`, so the cast is the identity
    // and `xc_frac == x2_frac` — the same equality
    // `derive_inference_row_scales_with` asserts on the prover side.
    //
    // The claim APPENDS to `join_extra`'s list rather than opening a second
    // batch. When `extras.xc` is empty this is also what CREATES the batch, and
    // that is the honest reading of §4.1: one `batch_claims` on this buffer,
    // whoever contributes to it.
    let mut xc_extras: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extras.xc.len());
    match (&proof.xc_rowscale_cert, crate::rowscale_certify::rowscale_cert_version() >= 1) {
        (Some(cert), true) => {
            let rms = crate::rowscale_certify::site_params(nm, x2_frac, rf)?;
            xc_extras.push(crate::rowscale_certify::verify_rowscale_certificate(
                &rms, rf, ns, t, cert,
            )?);
        }
        (None, false) => {}
        _ => return None,
    }
    xc_extras.extend_from_slice(extras.xc);
    let xc_claim = verify_join_extra(ns + nm, xc_claim, &xc_extras, t, proof.xc_join.as_ref())?;
    // The identity cast: skipped on the bf16 committed arm, the reveal otherwise.
    // Both directions are refused on a shape mismatch — a proof carrying a
    // reveal where the reader derived "skip" is a prover choosing its arm.
    let x2 = if xc_cast_skipped(ns + nm, x2_frac) {
        if !proof.cast.is_skipped() {
            return None;
        }
        xc_claim
    } else {
        reduce::verify_cast_reduce::<Bf16>(&xc_claim, ns + nm, x2_frac, t, &proof.cast)?
    };
    Some(MlpHalfFwdClaims { x2, wgate: wgate_claim, wup: wup_claim, wdown: wdown_claim })
}

/// **IS THE `mlp.xc` CAST SKIPPED?** — the bf16 committed arm's treatment of
/// the one cast site that is an identity, read by both parties.
///
/// `xc = bf16(x2)` where `x2` is itself `attn.x2`'s bf16 cast OUTPUT, so
/// `xc == x2` element for element (`docs/findings/functional-extraction.md`
/// §1a: `targets_of(mlp.cast) == targets_of(attn.x2_cast)` is asserted, not
/// argued). The reveal arm publishes the whole `x2` tensor a second time to
/// prove it. Under `ZKML_COMMITTED_BF16=1` that would be a second `2^23`
/// Design L instance per layer proving `bf16(bf16(w)) = bf16(w)`, so instead
/// the MLP half's `xc` claim IS its `x2` claim: forwarding a claim on `xc` as a
/// claim on `x2` asserts `xc ≡ x2` as MLEs at a transcript-derived point, and
/// the attention half then discharges that `x2` claim against ITS committed
/// cast — which is exactly the tensor `xc` was defined to equal. Nothing the
/// identity cast could have established is lost, and the proof carries
/// [`reduce::CastReduceProof::skipped`] — no reveal, no commitment — which
/// `verify_mlp_half_sound_general` demands on this arm and refuses otherwise.
///
/// Keyed on the same predicate as `attn.x2`'s discharge, at the same `n_vars`
/// and the same frac, so the two sites switch together: a skipped `xc` next to
/// a REVEALED `x2` would publish nothing new, and a committed `x2` next to a
/// revealed `xc` would publish `x2` anyway.
pub fn xc_cast_skipped(n_vars: usize, x2_frac: u32) -> bool {
    // Version 4: `mlp.xc` is an identity with no `CastInst` (spec 11.3).
    crate::skel::silu_swap_on()
        || reduce::committed_cast_discharge::<Bf16>(reduce::CastSite::CommittedEligible, n_vars, x2_frac)
}

/// The version-4 dispatch of the h cast refuses a missing h_committed by name
/// before the reveal verifier can run (the arm sits after the b1 arm and before
/// the reveal arm). The include is inside the crate root (tcb_scan).
#[cfg(test)]
mod h_dispatch_gate {
    #[test]
    fn a_missing_h_committed_at_version_4_is_refused_before_the_reveal_arm() {
        let src = include_str!("sound.rs");
        let b1 = src.find("(Some(hc), _) if crate::skel::silu_swap_on() => verify_b1_h(").expect("the b1 arm");
        let none = src.find("(None, _) if crate::skel::silu_swap_on() => return crate::skel::v4port::named(NAME_B1_STUB)").expect("the guard");
        let reveal = src.find("(None, false) => reduce::verify_cast_reduce_blocked::<Fp8>(").expect("the reveal arm");
        assert!(b1 < none && none < reveal, "b1 arm, then the guard, then the reveal arm");
    }
}
