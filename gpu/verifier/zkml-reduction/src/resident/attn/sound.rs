//! **The auditor's half of `zkml_proto::resident::attn::sound`** — the resident
//! attention-half forward VERIFIER, the statement/proof records its signature
//! names, and the PUBLIC-PARAMETER SPECS it refuses a prover's version of.
//!
//! What did NOT cross: `AttnWeights` and `AttnWeightSide` hold `CommittedW` /
//! `DeviceResident` handles, `public_params` takes an `AttnCapture`, and
//! `join_claims` / `prove_attn_half_sound*` drive a `GpuPipeline`. Cargo refuses
//! all of them here, which is the enforcement.
//!
//! Impl-block tax (TCB_SPLIT_MAP.md §9.3): TWO inherent impls in the prover file,
//! ONE of them on a type that crossed. `AttnWeightSide`'s stayed with it.
//! `AttnFwdExtras`'s four helpers (`q_of`/`k_of`/`v_of`/`arity_ok`) are called by
//! BOTH the prover and the verifier, so they are `pub` here where they were
//! private in a single-crate file. NAMED because a visibility change is a
//! visibility change — but none of the four reads a proof: three are slice
//! accessors on the CALLER's own claim lists and the fourth is a public-arity
//! check. Nothing became a verifier entry point.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::skel::v4port::Site as V4Site;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::attn::ext::GenRopeProofExt;
use crate::stark::requant_ext::{verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt};
use crate::stark::wide_exp_ext::{
    exp_denominators_blocks, verify_wide_exp_block_ext, WideExpMatrixProofExt,
};
use crate::transcript::Transcript;
use ark_ff::Field;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims + head counts of an attention half.
#[derive(Clone, Copy, Debug)]
pub struct AttnHalfDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
}

/// Commitments only — the verifier's view of [`AttnWeights`].
///
/// **OPENING BATCHING.** These are slices because the TRAINING statement commits
/// one master per head. The INFERENCE path commits each attention projection
/// ONCE over its heads CONCATENATED (`fused[h·2^(nm+nd) + i] = head_h[i]`, head
/// index in the HIGH vars), so on the `Committed` arm every slice here has
/// length **1** and [`verify_fused_head_opening`] refuses anything else.
pub struct AttnCommitments<'a> {
    pub wq: &'a [LigeroCommitment],
    pub wo: &'a [LigeroCommitment],
    pub wk: &'a [LigeroCommitment],
    pub wv: &'a [LigeroCommitment],
}

/// `log2` of the smallest power of two that holds `n` head slices — the number
/// of HIGH vars a fused per-head commitment adds. `n = 1` fuses nothing.
pub fn n_head_vars(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// Boolean head-index coordinates, LSB-first: the point at which the fused
/// polynomial's HIGH vars restrict it to head `h`. Same convention as the host
/// family's `stark::attn::faithful_ext::head_bits` (and as `eq`, which is
/// little-endian throughout this tree).
pub fn head_bits(h: usize, n_head_vars: usize) -> Vec<E> {
    (0..n_head_vars).map(|i| E::from(((h >> i) & 1) as u64)).collect()
}

/// `Σ_h eq(bits(h), ρ) · vals[h]` — the multilinear extension, in the head
/// index, of a per-head value vector.
///
/// This is the whole of the batching step's arithmetic. `vals` may be shorter
/// than `2^|ρ|`: a fused commitment over a non-power-of-two head count is
/// zero-padded, and a zero block contributes a zero term.
pub fn eq_head_combine(rho: &[E], vals: &[E]) -> E {
    let mut acc = E::from(0u64);
    for (h, &v) in vals.iter().enumerate() {
        let mut term = v;
        for (i, &r) in rho.iter().enumerate() {
            term *= if (h >> i) & 1 == 1 { r } else { E::from(1u64) - r };
        }
        acc += term;
    }
    acc
}

/// ONE Ligero opening standing in for every head of one attention projection.
///
/// Two steps, in this order and no other:
///
/// 1. [`crate::stark::attn::ext::verify_batch_n_multi_ext`] — the multi-instance
///    batching sum-check this crate already runs at four other sites — moves the
///    `n` per-head claims, each at its OWN point, to `n` claims at ONE common
///    point `r`. It absorbs every input claim before squeezing its `α`, and
///    absorbs the `n` emitted finals afterwards, so all `n` values are in the
///    transcript before anything else is squeezed.
/// 2. `ρ` is then SQUEEZED (never carried) and the single fused claim
///    `W(r ‖ ρ) = Σ_h eq(bits(h), ρ)·v_h` is opened.
///
/// **What step 2 does and does not give you** (corrected, red team round 16).
/// The commit that introduced the batching said "moving any one `v_h` moves a
/// non-zero multilinear in `ρ`, so the one opening binds all `n` members". That
/// is true of the CLAIM `v_h`, which is in the transcript before `ρ` is
/// squeezed, and FALSE of the COMMITTED BLOCK, which was not: an adaptive
/// prover who sees `(r, ρ)` before choosing its perturbation can put a nonzero
/// Δ in two different head blocks and have them cancel in the ρ-combination.
/// What makes the opening bind the committed members is that
/// [`verify_fused_head_opening`] now absorbs `c[0].root` BEFORE the batching
/// sum-check, so `(r, ρ)` are not available to the prover until the
/// concatenation is fixed. See the comment on that absorb for the executed
/// attack.
pub struct FusedHeadOpening {
    pub batch: crate::stark::attn::ext::BatchNMultiProofExt,
    pub open: LigeroProofExt,
}

/// The four fused attention-weight openings of one layer — what used to be
/// `2·n_q_heads + 2·n_kv_heads` per-head openings (80 at Llama-3.2-1B).
pub struct FusedWeightOpenings {
    pub wq: FusedHeadOpening,
    pub wo: FusedHeadOpening,
    pub wk: FusedHeadOpening,
    pub wv: FusedHeadOpening,
}

/// Verifier half of the batched opening. `views` are the per-head weight claims
/// the chain raised, in head order; `c` is the ONE commitment over their
/// concatenation.
pub fn verify_fused_head_opening(
    pcs: &LigeroPcs,
    c: &[LigeroCommitment],
    n_vars: usize,
    views: &[EvalClaim<E>],
    t: &mut Transcript,
    o: &FusedHeadOpening,
) -> Option<()> {
    // Version 4 needs the producer's slot: only `_at` runs there.
    if crate::skel::v4port::active() {
        return None;
    }
    verify_fused_head_opening_at(pcs, crate::skel::v4port::Site::Wq, c, n_vars, views, t, o)
}

/// [`verify_fused_head_opening`] with the producer's site, which names the
/// `Lambda` slot at statement version 4 (11.4 (g), rows `wq`, `wo`, `wk`,
/// `wv`) and is not read below it.
pub fn verify_fused_head_opening_at(
    pcs: &LigeroPcs,
    site: crate::skel::v4port::Site,
    c: &[LigeroCommitment],
    n_vars: usize,
    views: &[EvalClaim<E>],
    t: &mut Transcript,
    o: &FusedHeadOpening,
) -> Option<()> {
    // ONE commitment per projection on this arm — see [`AttnCommitments`].
    if c.len() != 1 || views.is_empty() {
        return None;
    }
    // **THE ROOT FIRST — red team round 16, exposure 1 (2026-08-21).**
    //
    // Every challenge this argument squeezes must depend on the object it is
    // an opening OF. Without this line `r` and `ρ` came out of a transcript
    // that had absorbed the CLAIMS and the OPERANDS and nothing else — the
    // root first entered inside `verify_ext`, i.e. AFTER `ρ`. An ADAPTIVE
    // prover then computes `(r, ρ)` first and solves
    //     Σ_{h,i} Δ[h][i]·eq(bits h, ρ)·eq(i, r) = 0
    // for a perturbation of the COMMITTED concatenation: one GF(p²) equation
    // is two GF(p) equations, three base-field unknowns always admit a
    // nonzero null vector, and two of the three sit in DIFFERENT head blocks
    // so the errors cancel in the ρ-combination. EXECUTED at `n_vars = 3`,
    // `n = 2`: two committed blocks differ from the operands their claims were
    // raised about and the fused opening VERIFIES.
    //
    // It was never a live break — `resident::head::sound::seed_head_transcript`
    // absorbs every root at the top of `verify_model_sound_views`, before the
    // first challenge — but that made this argument's soundness rest on an
    // absorb performed three levels up, enforced by nothing. Same class as
    // this module's `pub(crate)` fix: a verifier entry point that is safe only
    // because of how its callers happen to sequence things is one careless
    // caller away from being unsafe. The seed absorb stays; this makes the
    // argument self-binding locally as well.
    // Version 4: the model root was absorbed at `MR14`; there is no port root.
    if !crate::skel::v4port::active() {
        pcs.absorb_commitment_root(&c[0], t);
    }
    let per: Vec<&[EvalClaim<E>]> = views.iter().map(std::slice::from_ref).collect();
    let aligned = crate::stark::attn::ext::verify_batch_n_multi_ext(n_vars, &per, t, &o.batch)?;
    if aligned.len() != views.len() {
        return None;
    }
    let hv = n_head_vars(views.len());
    // DERIVED, NOT HANDED: `ρ` is squeezed from the transcript the batching
    // sum-check has just absorbed its `n` finals into.
    let rho: Vec<E> =
        (0..hv).map(|_| challenge_goldilocks2(t)).collect();
    let vals: Vec<E> = aligned.iter().map(|c| c.value).collect();
    let mut point = aligned[0].point.clone();
    point.extend_from_slice(&rho);
    let value = eq_head_combine(&rho, &vals);
    crate::skel::v4port::open(pcs, site, &c[0], &point, value, &o.open, n_vars + hv, t).then_some(())
}

/// One kv-group's SHARED K/V reduction proof (see the GQA-batching note above).
pub struct KvGroupProof {
    /// Join of the group's per-head K claims (plus any the caller handed in) —
    /// `None` when there is exactly one, in which case it is used directly.
    pub k_batch: Option<reduce::BatchClaimsProof>,
    pub k_cast: reduce::CastReduceProof<Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_mm: reduce::MatmulReduceProof,
    /// Join of the group's per-head V claims (plus the caller's).
    pub v_batch: Option<reduce::BatchClaimsProof>,
    pub v_cast: reduce::CastReduceProof<Fp8>,
    pub v_mm: reduce::MatmulReduceProof,
}

/// One head's reduction proof (the parts that are genuinely per-query-head; the
/// shared K/V chain lives in [`KvGroupProof`]).
pub struct HeadProof {
    /// The REVEAL requant. Its `z` is EMPTY exactly when
    /// [`Self::requant_c`] is `Some`, and the arity screen below refuses any
    /// other combination — same two-arm discipline as
    /// [`Self::wide_exp`]/[`Self::wide_exp_c`].
    pub requant: SoftmaxRequantProofExt,
    /// **The committed softmax division-requant** — the arm
    /// [`crate::committed_requant::committed_requant_on`] selects. With it on,
    /// `z` (one field element per element of `S × d_model`, the single largest
    /// plaintext activation channel in the attention half) never leaves the
    /// prover.
    ///
    /// **ON THE WIRE since `wire::VERSION` 16** as an `Option`, on the same
    /// contract as `wide_exp_c` since version 10: which arm ran is a property
    /// of the PROCESS, and the arity screen refuses a file whose arm its own
    /// process did not select. Before v16 `put` skipped this field and `get`
    /// rebuilt it `None`, so a committed-requant run verified IN PROCESS ONLY;
    /// `tests/out_of_process_verify.rs` now drives it through the auditor
    /// binary on both lookup arms.
    ///
    /// With the flag OFF this is `None`, nothing is absorbed and no challenge is
    /// squeezed, which is what keeps the six `fs_transcript_fingerprint_golden*`
    /// digests where they are.
    pub requant_c: Option<crate::committed_requant::CommittedRequantProof>,
    pub wo_mm: reduce::MatmulReduceProof,
    pub av_mm: reduce::MatmulReduceProof,
    /// ONE REVEAL PER CAUSAL BLOCK ([`causal_blocks`]), in cover order. The
    /// length is a public function of `n_s_vars`, so a prover cannot add,
    /// drop or reorder a block without failing the arity screen.
    pub wide_exp: Vec<WideExpMatrixProofExt>,
    /// **The committed 2-position wide-exp, one per causal block** — the arm
    /// [`crate::committed_wide_exp::committed_wide_exp_on`] selects. Exactly one
    /// of this and [`Self::wide_exp`] is non-empty, and which one is a property
    /// of the process, not of the proof: both sides read the same flag and the
    /// arity screens refuse across a mismatch.
    ///
    /// **ON THE WIRE since `wire::VERSION` 10** —
    /// `zkml_reduction::proof_wire`'s `impl ProofWire for
    /// CommittedWideExpProof`, and a committed run therefore verifies OUT of
    /// process (`tests/out_of_process_verify.rs::
    /// the_committed_wide_exp_arm_verifies_out_of_process`). It did not before:
    /// `put` skipped the field, `get` rebuilt it empty, and the arity screen
    /// below then refused the round-tripped file.
    ///
    /// With the flag OFF the field is empty and costs its 8-byte length prefix
    /// and nothing else — no absorb, no challenge, and all six
    /// `fs_transcript_fingerprint_golden*` hold their v9 digests.
    pub wide_exp_c: Vec<crate::committed_wide_exp::CommittedWideExpProof>,
    /// One Q·Kᵀ reduction per causal block, same order.
    pub scores_mm: Vec<reduce::MatmulReduceProof>,
    /// Fuse of the forward `Q` claim with the caller's extras on the same buffer.
    pub q_join: Option<reduce::BatchClaimsProof>,
    pub q_cast: reduce::CastReduceProof<Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_mm: reduce::MatmulReduceProof,
}

/// The verifier's view of [`AttnWeightSide`].
pub enum AttnWeightCommitments<'a> {
    Committed(&'a AttnCommitments<'a>),
    Virtual,
}

/// Claims a caller has ALREADY raised on this half's FORWARD activations, fused
/// into the forward chain where it consumes each buffer — the attention twin of
/// [`crate::resident::mlp::sound::MlpFwdExtras`], and the point at which the
/// training composition's backward spine meets the forward it differentiated.
///
/// Empty slices reproduce the inference transcript exactly.
#[derive(Clone, Copy, Default)]
pub struct AttnFwdExtras<'a> {
    /// Block input `x` (s × dm).
    pub x: &'a [EvalClaim<E>],
    /// The shared fp8 projection operand `n1` (s × dm).
    pub n1: &'a [EvalClaim<E>],
    /// Per q-head `Q`.
    pub q: &'a [Vec<EvalClaim<E>>],
    /// Per kv-group `K` / `V`.
    pub k: &'a [Vec<EvalClaim<E>>],
    pub v: &'a [Vec<EvalClaim<E>>],
}

impl AttnFwdExtras<'_> {
    pub fn q_of(&self, h: usize) -> &[EvalClaim<E>] {
        self.q.get(h).map(|v| v.as_slice()).unwrap_or(&[])
    }
    pub fn k_of(&self, g: usize) -> &[EvalClaim<E>] {
        self.k.get(g).map(|v| v.as_slice()).unwrap_or(&[])
    }
    pub fn v_of(&self, g: usize) -> &[EvalClaim<E>] {
        self.v.get(g).map(|v| v.as_slice()).unwrap_or(&[])
    }
    /// Arity check: a caller that supplies extras must supply one list per head /
    /// per group, so prover and verifier build the same claim lists.
    pub fn arity_ok(&self, nq: usize, nkv: usize) -> bool {
        (self.q.is_empty() || self.q.len() == nq)
            && (self.k.is_empty() || self.k.len() == nkv)
            && (self.v.is_empty() || self.v.len() == nkv)
    }
}

/// Everything a forward attention half reduces to.
pub struct AttnHalfFwdClaims {
    /// The chain's output: the claim on the layer INPUT `x`.
    pub x: EvalClaim<E>,
    /// The fp8 weight views — already opened on the COMMITTED side, the caller's
    /// `fwd_views` on the VIRTUAL one.
    pub wq: Vec<EvalClaim<E>>,
    pub wo: Vec<EvalClaim<E>>,
    pub wk: Vec<EvalClaim<E>>,
    pub wv: Vec<EvalClaim<E>>,
}

pub struct AttnHalfProof {
    pub x2_cast: reduce::CastReduceProof<Bf16>,
    /// The revealed `attn(r)` splitting the residual.
    pub attn_at: E,
    /// The revealed per-head `attn_h(r)` splitting the head sum.
    pub head_ats: Vec<E>,
    pub heads: Vec<HeadProof>,
    /// **THE SHARED-α TABLE SIDE, ONE PER LAYER** — `wire::VERSION` 24,
    /// `ZKML_WEXP_SHARED_ALPHA`. `Some` exactly when
    /// [`crate::committed_wide_exp::wexp_shared_alpha_on`] (and the committed
    /// wide-exp arm is live); the verifier refuses either mismatch, so nothing in
    /// the wire carries the choice. `None` on every proof this build writes by
    /// default.
    ///
    /// The fraction tree's table side is `O(|table|)` per lookup INSTANCE, and
    /// there was one instance per causal block — `4 × 32 heads × 16 layers =
    /// 2 048` per reference proof. The identity is linear in the witness
    /// multiset, so one α across the layer's blocks buys `B` witness sides (each
    /// unchanged, on its own block's proof) and ONE table side, here. See
    /// [`crate::committed_wide_exp::wexp_shared_alpha_on`].
    pub wexp_shared: Option<crate::logup_ftree_verify::FTreeSharedTableProof>,
    /// One per kv group, in group order (see [`KvGroupProof`]).
    pub kv: Vec<KvGroupProof>,
    /// **THE BATCHED WEIGHT OPENINGS.** `Some` on the COMMITTED weight side,
    /// `None` on the VIRTUAL one (where the weight claims leave as `fwd_views`).
    /// Four openings where there used to be `2·n_q + 2·n_kv` — see
    /// [`FusedHeadOpening`]. Produced and consumed AFTER the head and kv loops,
    /// before `n1_batch`, in prover and verifier alike.
    pub w_open: Option<FusedWeightOpenings>,
    pub n1_batch: reduce::BatchClaimsProof,
    pub n1_cast: reduce::CastReduceProof<Fp8>,
    pub n1_norm: reduce::RowscaleReduceProof,
    /// **THE ROW-SCALE CERTIFICATE** (`BREAK3_RIDERS.md` rider 1), site 1 of 3.
    /// `Some` exactly when `rowscale_certify::rowscale_cert_version() >= 1`; the
    /// verifier refuses either mismatch, so nothing in the wire carries the
    /// choice. `None` on every proof this build writes by default.
    pub n1_rowscale_cert: Option<crate::rowscale_certify::RowScaleCertProof>,
    pub x_batch: reduce::BatchClaimsProof,
    pub reveal_bytes: usize,
}

/// Public per-layer parameters the attention verifier needs (all already public
/// proof parameters in the host prover: fracs, tables, mask, rope tables).
pub struct AttnPublic<'a> {
    pub dims: AttnHalfDims,
    pub attn_r: &'a [B],
    /// **THE COMMITTED ROW-SCALE LINK** (`ZKML_COMMITTED_ROWSCALE=1`,
    /// `crate::committed_rowscale`). `Some` = `attn_r` is EMPTY on the wire and
    /// this layer's scales live in the per-proof commitment at
    /// `committed_rowscale::slot_attn(l)`; `None` = today's plaintext vector.
    ///
    /// It rides HERE, in a struct both the prover and the verifier already
    /// thread to the attention half, rather than as a new parameter on six
    /// functions with ~200 call sites between them. `Copy`, `None` from both
    /// constructors, set by [`AttnPublic::with_rowscale`] — so not one existing
    /// call site moves.
    pub rowscale: Option<crate::committed_rowscale::RowScaleRef<'a>>,
    pub x_frac: u32,
    /// DYADIC REWORK (DYADIC_REWORK.md §3): the exponent of the RMSNorm row-scale
    /// output `n1 = x·r`, i.e. `scale::rowscale(x_frac, frac(r))`.
    ///
    /// This used to be `x_frac`, which silently ASSUMES `frac(r) = 0` — true only
    /// while every fixture passed an integral rsqrt scalar. `r`'s exponent is a
    /// class-1 leaf and now travels explicitly.
    pub n1_frac: u32,
    /// The exponent of the V projection `n1·Wv`: `scale::mul(frac(n1_fp8),
    /// frac(Wv))`.
    ///
    /// This used to be `x_frac` — the frac of a buffer three ops upstream. It is
    /// the site the SOUND inference bench panicked at (`M0_GPU.md` §5), and the
    /// forward and the reduction were wrong TOGETHER, so fixing only the forward
    /// turned the panic into a silent `VERIFIED=false`.
    pub v_pre_frac: u32,
    pub attn_frac: u32,
    /// REQUANT DOMAIN LEVER (`REQUANT_REVEAL.md` §8) — `Some(avn_frac)` iff this
    /// block requanted `av` at `S × d_head` rather than `U = av·Wo` at
    /// `S × d_model`, and then the exponent of the `S × d_head` quotient.
    ///
    /// It is NOT a bare domain flag: it is the row `attn.avn` of the absorbed
    /// exponent ledger, RECOMPUTED by
    /// `resident::model::sound::validate_exponent_rows` as
    /// `max(x, max_h num[h] + frac(Wo_h)) + REQUANT_HEAD_EXTRA_FRAC`, with
    /// `attn_frac = avn + max_h frac(Wo_h)` on top. The verifier therefore
    /// concludes the domain rather than being told it.
    pub avn: Option<u32>,
    pub rope_out_frac: u32,
    pub num_fracs: &'a [u32],
    pub c_scale: B,
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
    pub tables: &'a crate::wide_exp::WideExpTables<B>,
    /// **IS THIS RUN PRIVATE?** — `hiding.weights() || hiding.x0()`, the
    /// statement's own bits, and the ONLY thing this flag is used for is
    /// [`crate::logup_ftree_verify::multiplicity_hides`] at the attention half's
    /// two committed families (the wide exp's fraction tree, per-block and
    /// shared-α, and the committed requant's). Read that function for the
    /// argument that the multiplicity column is private data under EITHER bit,
    /// and `docs/findings/exp-histogram-channel.md` §5 for the measurement.
    ///
    /// It rides HERE for [`AttnPublic::rowscale`]'s reason and no other: it is a
    /// derived public parameter both sides already hold, and threading it as an
    /// argument would move `verify_committed_wide_exp`'s 25 call sites and
    /// `verify_committed_requant`'s 11 for one bool. `false` from both
    /// constructors, set by [`AttnPublic::with_private_run`] — so not one
    /// existing call site moves, and an `open` proof is byte-identical.
    ///
    /// NOT a hiding bit itself: `multiplicity_hides` still has to ask the shape
    /// whether a pad is a promise it can keep. This is the POLICY half.
    pub private_run: bool,
    /// **`HidingPolicy::ACTIVATIONS`, off the statement** (issue #99). The
    /// committed wide-exp's fused element-arity column hides iff this AND
    /// [`Self::private_run`] (`committed_wide_exp::fused_col_hides`). Rides here
    /// for `private_run`'s reason; `false` from both constructors, set by
    /// [`AttnPublic::with_hide_activations`].
    pub hide_activations: bool,
}

/// [`public_params`] with the capture already taken apart — the constructor the
/// AUDITOR-SIDE BOUNDARY uses, because a `LayerCapture` owns device handles and a
/// verifier on another machine cannot be handed one.
///
/// Field-for-field identical to `public_params`; the two differ only in where the
/// caller got the scalars. One struct with two constructors, rather than a second
/// `AttnPublic`: the duplicated-verifier defect class this repo keeps hitting
/// starts with a second copy of a shape.
#[allow(clippy::too_many_arguments)]
pub fn public_params_from_parts<'a>(
    constants: crate::resident::model::sound::AttnConstantsRef<'a>,
    dims: AttnHalfDims,
    attn_r: &'a [B],
    x_frac: u32,
    n1_frac: u32,
    v_pre_frac: u32,
    attn_frac: u32,
    avn: Option<u32>,
    rope_out_frac: u32,
    num_fracs: &'a [u32],
) -> AttnPublic<'a> {
    AttnPublic {
        dims,
        attn_r,
        rowscale: None,
        // `false` from the constructor, exactly as `rowscale` is `None` from it:
        // an `open` run must be byte-identical to a flag-off one.
        private_run: false,
        hide_activations: false,
        x_frac,
        n1_frac,
        v_pre_frac,
        attn_frac,
        avn,
        rope_out_frac,
        num_fracs,
        c_scale: constants.c_scale,
        rope_c: constants.rope_c,
        rope_s: constants.rope_s,
        tables: constants.tables,
    }
}

// ---------------------------------------------------------------------------
// The PUBLIC-PARAMETER SPECS (the fourth unbound-parameter class).
//
// `AttnPublic` reaches the verifier out of the prover's capture struct. Three of
// its entries are pure functions of the PUBLIC dims and were neither absorbed nor
// recomputed, i.e. free prover parameters of exactly the `WideExpConfig` /
// Ligero-opening class:
//
//   * `c_scale` — the `2^-d/2` score scale, inverted on the claim value at
//     `verify_attn_half_sound_general`. A prover choosing it scales every score.
//   * `mask`    — RETIRED. The causal mask used to ride here as an `s x s`
//     table (134 MB at seq 4096) that the verifier rebuilt and compared; the
//     claim value now subtracts `causal_mask_mle`, DERIVED from the public
//     dims, so there is nothing left for a prover to choose.
//   * `tables`  — the wide-exp digit tables the softmax numerator is checked
//     against (the recorded `WideExpConfig` FS-binding gap).
//
// All three are RECOMPUTED here from `AttnHalfDims` and compared, on the
// `silu_spec_of` pattern: verifier-held truth, never a prover cap. The RoPE
// tables are the fourth; they need a `RopeConfig`, which this unit does not
// carry, so they are validated one level up in
// `resident::model::sound::validate_public_params` (which does).
// ---------------------------------------------------------------------------

/// The score scale `2^-⌊d_head_log2/2⌋` — a pure function of the public dims,
/// mirroring `resident::model::faithful_inference::attn_block_forward_resident`.
pub fn c_scale_spec(dims: AttnHalfDims) -> B {
    crate::wide::pow2::<B>(-((dims.n_dim_vars as u32 / 2) as i32))
}

/// The public causal mask (`s × s`, row-major): `−2^CAUSAL_MASK_MAGNITUDE_LOG2`
/// strictly above the diagonal, 0 elsewhere. A pure function of the public
/// sequence dim — the same spec `stark::layer_ext::causal_mask_vec` recomputes on
/// its own verify path, ported here.
pub fn causal_mask_spec(dims: AttnHalfDims) -> Vec<B> {
    causal_mask_ss(dims.n_s_vars)
}

/// [`causal_mask_spec`] for a bare sequence width — the only field it reads.
///
/// **The single definition of the `s x s` causal mask in the tree.** Three
/// families used to build it independently: this one, the CPU faithful forward,
/// and the faithful VERIFIERS, which did not build it at all — they read the
/// prover's. Red team round 9 executed that (`stark::model::faithful_ext::
/// the_prefill_verifier_refuses_a_mask_that_is_not_the_causal_spec`) and it
/// verified, which is the same finding `acf14dc` closed in the decode twin.
/// Everything now routes here.
pub fn causal_mask_ss(n_s_vars: usize) -> Vec<B> {
    let s = 1usize << n_s_vars;
    let off = crate::wide::pow2::<B>(crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut mask = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in (i + 1)..s {
            mask[i * s + j] = -off;
        }
    }
    mask
}

/// The MLE of [`causal_mask_ss`] at an extension point, in `O(n_s_vars)` field
/// operations instead of the `O(s²)` `eval_base_at_ext` over a materialized
/// `s × s` table (WIDE_EXP_REDUCTION.md §3 row C1).
///
/// The mask is `−2^CAUSAL_MASK_MAGNITUDE_LOG2 · [j > i]`, and the strict-`>`
/// indicator's multilinear extension is the standard prefix scan compared from
/// the most significant bit down:
///
/// ```text
/// [j > i]_MLE = Σ_{k = n−1 .. 0} (1 − x_k)·y_k · Π_{l > k} eq(x_l, y_l)
/// ```
///
/// Index convention, read off `sumcheck_ext::fold_base_by_ext_from`: round 0
/// pairs `(2k, 2k+1)`, so `point[t]` binds bit `t` of the flat index `i·s + j`;
/// bits `0..n` are `j` (LSB first), bits `n..2n` are `i`. Each term is
/// multilinear in every variable, so the sum IS the multilinear extension —
/// i.e. this is BIT-EXACT against the dense evaluation, not an approximation,
/// and no transcript byte moves. Pinned by
/// `causal_mask_closed_form::closed_form_matches_the_dense_mask_mle`.
///
/// Deriving it also retires a 134 MB (seq 4096) PUBLIC PARAMETER the auditor
/// used to be HANDED and had to rebuild-and-compare (2.1 GB of allocate +
/// compare per proof at the reference shape).
pub fn causal_mask_mle(n_s_vars: usize, point: &[E]) -> E {
    assert_eq!(point.len(), 2 * n_s_vars, "causal-mask MLE arity");
    let one = E::from(1u64);
    let (mut prefix, mut acc) = (one, E::from(0u64));
    for k in (0..n_s_vars).rev() {
        let (y, x) = (point[k], point[n_s_vars + k]); // j-bit, i-bit
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y); // eq(x_k, y_k)
    }
    -acc * crate::goldilocks::lift(crate::wide::pow2::<B>(
        crate::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32,
    ))
}

/// Depth of the causal row-block cover — how many times [`causal_blocks`] halves
/// the query axis before it stops. Public, fixed, and read identically by both
/// sides; it is NOT a proof field.
///
/// Cover area as a fraction of `s²` is `4^-d + Σ_{k=1..d} 2^(2k-2d-1)`, i.e.
/// `0.750` at `d=1`, `0.6875` at `d=2`, `0.671875` at `d=3`, `0.667969` at
/// `d=4`, → `2/3`. Each extra level buys less and costs one more Q·Kᵀ reduction
/// and one more claim in the per-head `Q` join, so `d = 3` is the knee.
pub const CAUSAL_BLOCK_DEPTH: usize = 3;

/// **The causal row-block cover of the `s × s` score matrix**: the list of
/// `(n_row_vars, n_col_vars, row_lo)` sub-rectangles the wide-exp reveal is
/// actually paid for. Everything outside is strictly above the diagonal, where
/// `exp` is provably zero by public construction (see
/// `stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2`), so it is neither witnessed
/// nor revealed nor chained.
///
/// # Shape
///
/// With `d = min(CAUSAL_BLOCK_DEPTH, n_s_vars)` and `base = n_s_vars − d`:
///
/// ```text
///   block 0:  rows [0, 2^base)                  × cols [0, 2^base)
///   block k:  rows [2^(base+k-1), 2^(base+k))   × cols [0, 2^(base+k))     k = 1..=d
/// ```
///
/// Two properties do all the work, and both are decided by `n_s_vars` alone —
/// **the cover is DERIVED, never handed**, exactly like [`causal_mask_mle`]:
///
/// * **The row ranges PARTITION `[0, s)`.** So every query row lives in exactly
///   one block and keeps one per-row `s_max`; no cross-block softmax rescaling,
///   and the total `s_max` reveal is unchanged at `s` per head. (This is why the
///   cover is a staircase and not the tighter symmetric quad-tree: that one
///   splits a row across two blocks and would need a global `s_max` plus a
///   cross-block max-attained check. It reaches `→ 1/2` instead of `→ 2/3`.)
/// * **Every unmasked `(i, j ≤ i)` is inside a block.** Block `k`'s rows are
///   `< 2^(base+k)`, which is exactly its column count.
///
/// # What the skipped set is, precisely
///
/// A subset of the strict upper triangle — NOT all of it. A cover by
/// power-of-two-aligned rectangles cannot be a triangle. At `n_s_vars = 12`,
/// `d = 3`: `5 505 024` positions skipped of the `8 386 560` strictly-masked
/// ones (65.6%). The gate is `skipped ⊆ strict upper`, plus the exact
/// block-derived count — see
/// `causal_cover::the_cover_is_row_disjoint_and_never_crosses_the_diagonal`.
pub fn causal_blocks(n_s_vars: usize, n_dim_vars: usize) -> Vec<(usize, usize, usize)> {
    // **THE ADMISSIBILITY GATE.** Skipping a position asserts that its `exp` is
    // zero by PUBLIC construction. That is a property of the mask magnitude
    // against the reachable score range, not of the data, and
    // `stark::layer_ext::causal_mask_dominates` is where it is decided. Where it
    // does not hold the cover degenerates to the single full-matrix block —
    // byte-identical to the pre-cover protocol — rather than skipping something
    // the mask has not actually zeroed. (It did not hold at
    // `CAUSAL_MASK_MAGNITUDE_LOG2 = 14`: see that constant's doc for the
    // executed above-diagonal `exp = 2^20`.)
    if !crate::stark::layer_ext::causal_mask_dominates(n_dim_vars) {
        return vec![(n_s_vars, n_s_vars, 0)];
    }
    // `saturating_sub(1)`: the top block never shrinks below `2 × 2`. A
    // zero-variable block is a one-element sub-matrix whose claim point is
    // EMPTY, and `sumcheck_ext::eval_base_at_ext` indexes `point[0]` — so the
    // degenerate cover is a panic on both sides, not a small proof. `n_s_vars`
    // itself must be ≥ 1 for the same reason, which it always was: the pre-cover
    // code called the same evaluator at arity `2·n_s_vars`.
    let d = CAUSAL_BLOCK_DEPTH.min(n_s_vars.saturating_sub(1));
    let base = n_s_vars - d;
    let mut out = Vec::with_capacity(d + 1);
    out.push((base, base, 0usize));
    for k in 1..=d {
        let nrv = base + k - 1;
        out.push((nrv, nrv + 1, 1usize << nrv));
    }
    out
}

/// The wide-exp mask argument for one block of [`causal_blocks`]:
/// `Some(row_lo)` where factoring the public causal mask out of the delta
/// reveal is admissible, `None` where it is not.
///
/// **Same admissibility gate as the cover, for the same reason.** Factoring the
/// mask out asserts that the masked `exp` is zero by PUBLIC construction — the
/// verifier's multiplexer writes the zero instead of reading it out of an
/// underflowed delta — and that is `stark::layer_ext::causal_mask_dominates`'s
/// decision, not the data's. Where the predicate fails, `causal_blocks` already
/// degenerates to the single full-matrix block so the above-diagonal positions
/// stay witnessed and chained; this returns `None` there so their (possibly
/// NONZERO) exp keeps coming out of the delta. Zeroing it instead would change
/// the model arithmetic, which is the one thing this factorisation must not do.
pub fn block_mask(n_dim_vars: usize, row_lo: usize) -> Option<usize> {
    crate::stark::layer_ext::causal_mask_dominates(n_dim_vars).then_some(row_lo)
}

/// Lift a block-local claim point to a point on the FULL `s × s` score matrix.
///
/// A block is an axis-aligned power-of-two sub-cube, so a claim about the block
/// at `rho` IS a claim about the whole matrix at the point whose free bits are
/// `rho` and whose remaining bits are the block's fixed index bits. Nothing is
/// approximated and nothing is chosen: the fixed bits come from `blk`, which
/// comes from [`causal_blocks`], which comes from `n_s_vars`.
///
/// Bit convention is [`causal_mask_mle`]'s: `point[0..n]` are the key bits `j`
/// (LSB first), `point[n..2n]` the query bits `i`. Column offsets are always 0
/// in this cover, so the fixed key bits are all zero.
pub fn block_point(n_s_vars: usize, blk: (usize, usize, usize), rho: &[E]) -> Vec<E> {
    let (nrv, ncv, row_lo) = blk;
    assert_eq!(rho.len(), nrv + ncv, "block claim arity");
    let (zero, one) = (E::from(0u64), E::from(1u64));
    let mut pt = Vec::with_capacity(2 * n_s_vars);
    pt.extend_from_slice(&rho[..ncv]);
    pt.resize(n_s_vars, zero); // cols start at 0 → high key bits are 0
    pt.extend_from_slice(&rho[ncv..]);
    pt.extend((nrv..n_s_vars).map(|b| if (row_lo >> b) & 1 == 1 { one } else { zero }));
    pt
}

/// **The inverse of [`block_point`]** — the block-local point a FULL-matrix
/// claim point restricts to, and the PUBLIC weight that block carries.
///
/// The cover's rectangles are disjoint and everything outside them is public
/// zero, so the `s × s` exp matrix is the sum of its blocks placed at their own
/// index bits. The MLE of a function supported on an axis-aligned sub-cube is
/// `eq(fixed bits) · (the block's own MLE)`, hence
///
/// ```text
///   E_full(pt) = Σ_b  w_b · E_b(sub_b)
/// ```
///
/// with `w_b` and `sub_b` both computed here from `pt` and from `blk` — which
/// comes from [`causal_blocks`], which comes from `n_s_vars`. **Nothing in this
/// decomposition is handed to the verifier.**
///
/// This is what replaces the reveal path's `eval_base_at_ext(&e_pub, ·)`: with
/// the exp matrix committed there is no `e_pub` to evaluate, and the whole-matrix
/// exp claim is met by the blocks' own `e` openings instead.
pub fn block_subpoint(n_s_vars: usize, blk: (usize, usize, usize), pt: &[E]) -> (Vec<E>, E) {
    let (nrv, ncv, row_lo) = blk;
    assert_eq!(pt.len(), 2 * n_s_vars, "full-matrix claim arity");
    let one = E::from(1u64);
    let mut sub = Vec::with_capacity(nrv + ncv);
    sub.extend_from_slice(&pt[..ncv]);
    sub.extend_from_slice(&pt[n_s_vars..n_s_vars + nrv]);
    // Column offsets are always 0 in this cover, so every fixed key bit is 0.
    let mut w = one;
    for &x in &pt[ncv..n_s_vars] {
        w *= one - x;
    }
    for (b, &x) in pt[n_s_vars + nrv..2 * n_s_vars].iter().enumerate() {
        w *= if (row_lo >> (nrv + b)) & 1 == 1 { x } else { one - x };
    }
    (sub, w)
}

/// The wide-exp digit tables the softmax numerators must be checked against — a
/// pure function of the public dims via `AttentionConfig::with_causal`.
pub fn wide_exp_tables_spec(dims: AttnHalfDims) -> crate::wide_exp::WideExpTables<B> {
    crate::wide_exp::WideExpTables::<B>::new(crate::stark::layer_ext::attn_exp_cfg(dims.n_dim_vars))
}

/// A per-row RMSNorm reciprocal must be a POSITIVE class-1 dyadic leaf.
///
/// # What this is, and what it is NOT (the `attn_r` binding, per path)
///
/// `AttnPublic::attn_r` is consumed by `reduce::verify_rowscale_reduce`, which
/// rebuilds the sum-check's public row-weight operand from it. That rebuild is
/// what makes the row scaling binding *given that both sides hold the same
/// vector* — and until [`crate::resident::reduce::absorb_row_scales`] nothing
/// forced that, so it was an unbound public parameter of the `WideExpConfig`
/// class. Two things now apply, and they are different strengths:
///
/// * **FS-BOUND, every path** — `rowscale_reduce`/`verify_rowscale_reduce`
///   absorb the vector under `ROWSCALE_TAG` before their OWN first challenge (not
///   before the composed order's earlier ones; at version 4 RS14 binds it first).
/// * **CERTIFIED, training only** — the resident training chain does not take a
///   row scale at all: it derives one from the backward's own d-RMSNorm reveal
///   (`resident::head::backward_sound::certified_rf`), which
///   `reduce::check_rsqrt_approx` pins to the `sum_sq` of the buffer being
///   normalized. That is the real binding, and the forward chain rides it.
///
/// The INFERENCE chain has no such certificate — its forward carries no
/// `sum_sq` reduction, so there is nothing for `check_rsqrt_approx` to check
/// against, and manufacturing one is a new reduction, not a wiring change.
/// (`crate::rowscale_certify` is that reduction, wired at all three inference
/// sites at protocol version 1 — `BREAK3_RIDERS.md` §9.1 — and default-off.)
/// At version 0 `attn_r` is an uncertified declaration: it used to be a
/// STATEMENT field, and since §2.7 it is `ModelSoundProof::attn_r`, which is
/// NOT the `silu_specs` pattern — nobody hands it in from outside the proof.
/// This predicate is the cheap structural half:
/// it refuses a zero row scale (which would silently delete the whole
/// normalization), a negative one, and anything that is not a bounded dyadic at
/// the leaf frac the exponent validator then derives `attn.n1` from. It does
/// NOT establish that `r` is `1/√(mean x²)`. Stated here rather than implied,
/// and recorded in `archive:soundness`.
pub fn row_scales_are_positive_dyadics(r: &[B]) -> bool {
    if r.is_empty() {
        return false;
    }
    let Some(f) = crate::scale::leaf_frac(r) else {
        return false;
    };
    r.iter().all(|&v| {
        matches!(
            crate::wide::decompose_exact_dyadic::<B>(v, f.get(), crate::scale::LEAF_MAG_MAX),
            Some((false, m)) if m > 0
        )
    })
}

impl<'a> AttnPublic<'a> {
    /// Point this layer's attention half at the per-proof row-scale commitment.
    /// See [`AttnPublic::rowscale`].
    pub fn with_rowscale(
        mut self,
        rs: Option<crate::committed_rowscale::RowScaleRef<'a>>,
    ) -> Self {
        self.rowscale = rs;
        self
    }

    /// Declare that this run hides weights, the prompt, or both. See
    /// [`AttnPublic::private_run`].
    pub fn with_private_run(mut self, private: bool) -> Self {
        self.private_run = private;
        self
    }

    /// Declare the statement's activation class. See
    /// [`AttnPublic::hide_activations`].
    pub fn with_hide_activations(mut self, on: bool) -> Self {
        self.hide_activations = on;
        self
    }
}

/// Check every `AttnPublic` entry that is a pure function of the public dims
/// against its spec. `false` = the prover supplied a public parameter it does not
/// get to choose.
///
/// Deliberately NOT a `debug_assert`: a verifier must reject, not panic, and must
/// reject in release.
pub fn public_params_match_specs(pubp: &AttnPublic<'_>) -> bool {
    let d = pubp.dims;
    if pubp.c_scale != c_scale_spec(d) {
        return false;
    }
    // The RMSNorm row scale: FS-bound at the rowscale primitive, structurally
    // validated here. See `row_scales_are_positive_dyadics` for what each path
    // gets.
    //
    // **NOT ON THE COMMITTED ARM — the RANGE ARGUMENT runs instead.** The screen
    // is an O(2ⁿ) read of the plaintext vector; under
    // `ZKML_COMMITTED_ROWSCALE=1` there is no vector here to read, and refusing
    // the empty one would refuse every committed proof. What it establishes —
    // positive, non-zero, dyadic, bounded — is established once per PROOF rather
    // than once per site by `committed_rowscale::verify_rowscale_range`, a
    // fraction-tree lookup of the whole committed column (wire v21). At v18-v20
    // nothing ran here and a committed ZERO row scale was accepted; that is the
    // `Break::Soundness` at v21.
    if pubp.rowscale.is_none() && !row_scales_are_positive_dyadics(pubp.attn_r) {
        return false;
    }
    let t = wide_exp_tables_spec(d);
    if pubp.tables.cfg != t.cfg
        || pubp.tables.int_tables != t.int_tables
        || pubp.tables.tables != t.tables
    {
        return false;
    }
    true
}

/// Swap the two halves of a claim point — the free claim transform for a
/// transpose (`Kᵀ(j, k) = K(k, j)`).
///
/// `pub` for the same reason as [`AttnFwdExtras`]'s helpers: both halves call it
/// and they are now in different crates. It reads no proof — it permutes a claim
/// POINT, which both sides derive from the same challenges.
pub fn transpose_point(point: &[E], n_low: usize) -> Vec<E> {
    let (lo, hi) = point.split_at(n_low);
    hi.iter().chain(lo).copied().collect()
}

/// Verifier side of [`join_claims`].
fn verify_join_claims(
    site: &str,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    match (claims.len(), proof) {
        (1, None) => Some(claims[0].clone()),
        (n, Some(pr)) if n > 1 => reduce::verify_batch_claims_at(site, n_vars, claims, t, pr),
        _ => None,
    }
}

/// Verifier for [`prove_attn_half_sound`].
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_half_sound(
    pcs: &LigeroPcs,
    wc: &AttnCommitments<'_>,
    pubp: &AttnPublic<'_>,
    x2_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &AttnHalfProof,
) -> Option<EvalClaim<E>> {
    verify_attn_half_sound_general(
        pcs,
        &AttnWeightCommitments::Committed(wc),
        pubp,
        x2_claim,
        &AttnFwdExtras::default(),
        t,
        proof,
    )
    .map(|c| c.x)
}

/// Verifier for [`prove_attn_half_sound_general`].
///
/// `extras` must be re-derived by the verifier from its own replay of the chain
/// that raised them, NEVER read out of the proof.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_half_sound_general(
    pcs: &LigeroPcs,
    wc: &AttnWeightCommitments<'_>,
    pubp: &AttnPublic<'_>,
    x2_claim: &EvalClaim<E>,
    extras: &AttnFwdExtras<'_>,
    t: &mut Transcript,
    proof: &AttnHalfProof,
) -> Option<AttnHalfFwdClaims> {
    let d = pubp.dims;
    let (ns, nm, nd) = (d.n_s_vars, d.n_model_vars, d.n_dim_vars);
    if d.n_kv_heads == 0 || d.n_q_heads == 0 {
        return None;
    }
    if !extras.arity_ok(d.n_q_heads, d.n_kv_heads) {
        return None;
    }
    let group = d.n_q_heads / d.n_kv_heads;
    // The verifier must not PANIC on any input, including hostile public params:
    // `group` is a division and every per-head public vector is indexed by `h`.
    if d.n_kv_heads == 0
        || d.n_q_heads == 0
        || d.n_q_heads % d.n_kv_heads != 0
        || proof.heads.len() != d.n_q_heads
        || proof.head_ats.len() != d.n_q_heads
        || proof.kv.len() != d.n_kv_heads
        || pubp.num_fracs.len() != d.n_q_heads
    {
        return None;
    }
    // THE FOURTH UNBOUND-PARAMETER CLASS. `c_scale`, `mask` and the wide-exp
    // `tables` arrive inside the prover's capture and are consumed as public
    // truth — `c_scale` inverts the score affine, `mask` is evaluated with
    // `eval_base_at_ext` on PROVER data, and `tables` is what binds the softmax
    // numerator. Each is a pure function of the public dims, so the verifier
    // computes it and refuses a prover's version that differs.
    if !crate::profile::timed("vfy.attn_params", || public_params_match_specs(pubp)) {
        return None;
    }
    // The 40 rope contractions of this layer read these 2 public tables: borrow them for the whole function so
    // the cached transposes are compared word by word once per layer, not once per call (same sums and refusals).
    let _rope_scope = crate::goldilocks::rope_scope(pubp.rope_c, pubp.rope_s);
    // THE COMMITTED WIDE-EXP ARM (`ZKML_COMMITTED_WIDE_EXP`, default OFF), the
    // mirror of the prover's hoist. `cfg` has just been checked against
    // `wide_exp_tables_spec`, so this table is a function of the public dims and
    // `MAX_TABULATED_ENTRIES` is what caps what a config may ask an auditor to
    // allocate. `None` here is a REFUSAL, not a fallback to the reveal: the two
    // arms prove different statements and silently swapping them is the trap.
    let tab = if crate::committed_wide_exp::committed_wide_exp_on() {
        Some(crate::committed_wide_exp::TabExp::new(pubp.tables.cfg)?)
    } else {
        None
    };

    // RESIDUE LABEL, not a key. `profile::region` is a thread-local marker: it
    // attributes wall time that elapses while NO keyed leaf is on the stack, and
    // is never summed into `keyed`, so adding one cannot move `LEAF Σ` by a
    // nanosecond. The catch-all for this function; the two loops and the opening
    // block below nest their own inside it (innermost wins).
    // `docs/analysis/verify-leaves.md` §3.
    let _rg = crate::profile::region("vrf.attn.other");

    // `CommittedEligible` since 2026-09-15 (`ZKML_COMMITTED_BF16`); the dispatch
    // derives the arm and refuses a proof whose shape disagrees, both ways.
    let wide_claim = if crate::skel::silu_swap_on() {
        if !proof.x2_cast.is_skipped() {
            return None;
        }
        crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::X2, 0, x2_claim, ns + nm, t)?
    } else {
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            x2_claim, ns + nm, pubp.attn_frac, pubp.attn_frac, t, &proof.x2_cast,
        )?
    };
    let (x_a, attn_claim) = reduce::verify_split_sum_claim(&wide_claim, proof.attn_at, t);
    let head_claims = reduce::verify_split_sum_n(&attn_claim, &proof.head_ats, t)?;

    // THE SHARED-α PRE-PASS (`ZKML_WEXP_SHARED_ALPHA`), the mirror of the
    // prover's. Every block of every head is STAGED — screened and its columns
    // absorbed — before the layer's one α is squeezed, which is what makes one α
    // legitimate for all of them; then ONE table side is checked against the `B`
    // witness sides. The arity screen is the same shape as every other arm
    // screen here: which arm ran is a property of the PROCESS, and a mismatch
    // fails closed in both directions.
    let shared_alpha = tab.is_some() && crate::committed_wide_exp::wexp_shared_alpha_on();
    if proof.wexp_shared.is_some() != shared_alpha {
        return None;
    }
    // `HidingPolicy::ACTIVATIONS` governs the shared-α fused arm's element
    // column and nothing else — the prover's twin asserts the same.
    // Version 4: C2' mode 7 on the new-design layer carries the class instead.
    match crate::skel::v4v::activation_class(pubp.hide_activations, shared_alpha) {
        Ok(()) => {}
        Err(None) => return None,
        Err(Some(why)) => return crate::skel::v4port::named(&why),
    }
    let mut wexp_wps: Vec<crate::committed_wide_exp::WexpParams> = Vec::new();
    let mut wexp_pts: Vec<
        [crate::committed_wide_exp::LkPoint<(Vec<E>, E)>; crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES],
    > = Vec::new();
    // THE STAGING TOKENS. One per block, produced ONLY by `verify_wexp_stage`,
    // borrowed by phase 2 and CONSUMED by phase 3 — so a block cannot be staged
    // after the lookup, cannot be staged twice, and cannot be finished against a
    // proof other than the one whose columns phase 1 absorbed.
    let mut wexp_staged: Vec<Option<crate::committed_wide_exp::StagedBlock<'_>>> = Vec::new();
    let (mut wexp_lambda, mut wexp_mu) = (E::from(0u64), E::from(0u64));
    if shared_alpha {
        let tabx = tab.as_ref()?;
        let blocks = causal_blocks(ns, nd);
        for hp in proof.heads.iter() {
            if hp.wide_exp_c.len() != blocks.len() || !hp.wide_exp.is_empty() {
                return None;
            }
            for &(nrv, ncv, row_lo) in blocks.iter() {
                wexp_wps.push(crate::committed_wide_exp::WexpParams {
                    n_row_vars: nrv,
                    n_col_vars: ncv,
                    mask: block_mask(nd, row_lo),
                    n_dim_vars: nd,
                    cfg: pubp.tables.cfg,
                });
            }
        }
        // PHASE 1 for every block, in head-then-block order — the prover's. The
        // `hi_bits` agreement screen moved INTO phase 2, where the tokens are.
        let staged: Vec<crate::committed_wide_exp::StagedBlock<'_>> = wexp_wps
            .iter()
            .zip(proof.heads.iter().flat_map(|hp| hp.wide_exp_c.iter()))
            .map(|(wp, cp)| {
                crate::profile::timed("vfy.wide_exp", || {
                    crate::committed_wide_exp::verify_wexp_stage(
                        wp, tabx, t, cp, pubp.private_run, pubp.hide_activations,
                    )
                })
            })
            .collect::<Option<_>>()?;
        // `B` FROM PUBLIC SHAPE — `causal_blocks × n_q_heads`, never from the
        // proof. Phase 2 refuses any other count of tokens.
        let n_blocks = blocks.len() * proof.heads.len();
        let (l, m, out) = crate::profile::timed("vfy.wide_exp", || {
            crate::committed_wide_exp::verify_wexp_shared_lookup(
                tabx,
                &staged,
                n_blocks,
                proof.wexp_shared.as_ref()?,
                t,
                pubp.private_run,
            )
        })?;
        wexp_lambda = l;
        wexp_mu = m;
        wexp_pts = out;
        wexp_staged = staged.into_iter().map(Some).collect();
    }

    // The full-layer path replaces every requant, exp and fp8 cast of the half;
    // it runs on the reveal arms only.
    let full = crate::skel::stages().full;
    if full && (tab.is_some() || crate::committed_requant::committed_requant_on()) {
        eprintln!("[SKEL] full layer refused: a committed port arm is on");
        return None;
    }
    let mut n1_claims: Vec<EvalClaim<E>> = Vec::new();
    let mut k_claims: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); d.n_kv_heads];
    let mut v_claims: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); d.n_kv_heads];
    let (mut wq_views, mut wo_views) =
        (Vec::with_capacity(d.n_q_heads), Vec::with_capacity(d.n_q_heads));
    for (h, hp) in proof.heads.iter().enumerate() {
        let _rg = crate::profile::region("vrf.attn.heads");
        let g = h / group;
        // `vfy.*` mirrors the prover's `arg.*` leaves one-for-one. Before I2 the
        // whole VERIFY phase of the sound training step measured 0.0% keyed, so
        // the bucket `TRAIN_PORT_PLAN.md` R15 calls "O(model), per step, paid by
        // the checker" had no breakdown at all.
        // THE SOFTMAX DENOMINATOR IS DERIVED, NOT DECLARED (`BREAK3_RIDERS.md`
        // rider 2). It used to arrive in the statement as `HeadSoftmax`, and the
        // wide-exp verifier's row sums were then compared to it, elementwise,
        // below — a second copy of a value this verifier computes. Hoisted here
        // because the requant runs FIRST and is what absorbs `d_int`; `e_pub`
        // rides along so the `O(s²)` exp reconstruction is paid once.
        //
        // What the deleted loop enforced now holds by construction: `d_field` is
        // the integer row sum embedded, and `denominators_ok`'s `< 2^62` clause
        // is what makes that the field row sum too.
        let blocks = causal_blocks(ns, nd);
        if hp.scores_mm.len() != blocks.len() {
            return None;
        }
        // THE ARM SCREEN. Which arm ran is a property of the PROCESS, read from
        // the same flag on both sides — never a field of the proof, which would
        // be a value reaching the verifier without reaching the statement. The
        // arity screen is what refuses a mismatch: exactly one of the two vectors
        // may be populated, and it must be the one this verifier is checking.
        let expect_c = tab.is_some();
        // The skeleton's LogUp* exp at its one head reveals no block.
        let skel_exp = full || (crate::skel::stages().exp && h == crate::skel::EXP_HEAD);
        if hp.wide_exp.len() != if expect_c || skel_exp { 0 } else { blocks.len() }
            || hp.wide_exp_c.len() != if expect_c { blocks.len() } else { 0 }
        {
            return None;
        }
        // The per-row denominators, from whichever arm ran. Both are plain proof
        // DATA — no transcript is touched — so the hoist above the requant (which
        // is what absorbs `d_int`) survives the swap. The row ranges of
        // `causal_blocks` PARTITION `[0, s)`, and every position a block omits is
        // strictly above the diagonal where `exp` is public zero, so a block's row
        // sum IS the full matrix's row sum.
        let (e_pub, d_int) = if full {
            // P2 bound every `D_b` of the layer on the chain (exp/denom).
            (Vec::new(), vec![0u128; 1usize << ns])
        } else if skel_exp {
            // The skeleton site publishes `D_b` per block; bind them first.
            let d = crate::skel::peek_exp_denoms(h)?;
            if d.len() != blocks.len()
                || d.iter().zip(&blocks).any(|(r, &(nrv, _, _))| r.len() != 1usize << nrv)
            {
                return None;
            }
            crate::skel::absorb_exp_denoms(t, h, &d);
            let mut di = vec![0u128; 1usize << ns];
            for (r, &(_, _, row_lo)) in d.iter().zip(&blocks) {
                for (k, &v) in r.iter().enumerate() {
                    *di.get_mut(row_lo + k)? = v as u128;
                }
            }
            (Vec::new(), di)
        } else {
            match &tab {
            None => exp_denominators_blocks(ns, &blocks, pubp.tables, &hp.wide_exp)?,
            Some(_) => {
                let mut d = vec![0u128; 1usize << ns];
                for (&(nrv, _, row_lo), cp) in blocks.iter().zip(&hp.wide_exp_c) {
                    if cp.denom.len() != 1usize << nrv || row_lo + (1usize << nrv) > d.len() {
                        return None;
                    }
                    for (r, &v) in cp.denom.iter().enumerate() {
                        d[row_lo + r] = v as u128;
                    }
                }
                (Vec::new(), d)
            }
            }
        };
        let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
        // The denominator's TIGHT ceiling, derived from the SHAPE alone: a row is
        // `s` exp numerators, each at most `2^out_frac_bits`. It is the second,
        // independent net under the `Σexp` tie further down — the tie is one
        // equality loop, and the residency port once dropped it outright, at
        // which point an arbitrary `D` forged the whole softmax. With this passed
        // the requant refuses such a `D` itself, before the tie runs.
        let max_d =
            crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &pubp.tables.cfg)?;
        // REQUANT DOMAIN LEVER: the mirror of the prover's swap. `pubp.avn` is a
        // VALIDATED LEDGER ROW (`resident::model::sound::validate_exponent_rows`
        // recomputes `attn.avn` and `attn.attn` off it), never a bool the prover
        // asserts — so which of these two orders runs is the verifier's own
        // conclusion, and disagreeing about it diverges Fiat-Shamir at the first
        // absorb below.
        // THE REQUANT ARM SCREEN, the twin of the wide-exp one above. Which arm
        // ran is read from the same flag on both sides; the screen is what
        // refuses a mismatch. (Before `wire::VERSION` 16 `requant_c` had no
        // codec and came back `None` off the wire, so this screen also refused
        // the prover's OWN round-tripped file; it no longer does.)
        let creq = crate::committed_requant::committed_requant_on();
        // The skeleton's form-H requant at its one head: the port's fields empty.
        let skel_req = full || (crate::skel::stages().requant && h == crate::skel::REQ_HEAD);
        if skel_req {
            if hp.requant_c.is_some() || !hp.requant.z.is_empty() {
                return None;
            }
        } else if hp.requant_c.is_some() != creq || hp.requant.z.is_empty() != creq {
            return None;
        }
        // `None` here is the same REFUSAL the prover made: a shape the argument
        // cannot host does not fall back to the reveal.
        let creq_p = match creq {
            false => None,
            true => Some(crate::committed_requant::attn_params(
                pubp.avn.unwrap_or(pubp.attn_frac),
                max_d,
            )?),
        };
        let verify_requant = |out_frac: u32, nc: usize, claim: &EvalClaim<E>, t: &mut Transcript| {
            if full {
                return crate::skel::full::v_req(h, claim, t);
            }
            if skel_req {
                let order = if pubp.avn.is_some() {
                    zkml_verifier::fasr_next::REQ_ORDER_AVN
                } else {
                    zkml_verifier::fasr_next::REQ_ORDER_NONE
                };
                return crate::skel::verify_req_site(
                    pcs, h, out_frac, *pubp.num_fracs.get(h)?, ns, nc, order, &d_int, claim, t,
                );
            }
            crate::profile::timed("vfy.requant", || match (&creq_p, &hp.requant_c) {
                (Some(rp), Some(cp)) => crate::committed_requant::verify_committed_requant(
                    rp, ns, nc, &d_int, &d_field, claim, t, cp, pubp.private_run,
                    pubp.hide_activations,
                ),
                _ => verify_softmax_requant_matrix_ext(
                    &d_int, &d_field, max_d, out_frac, ns, nc, claim, t, &hp.requant,
                ),
            })
        };
        let (av_claim, wo_claim) = match pubp.avn {
            Some(avn) => {
                let (avn_claim, wo_claim) = reduce::verify_matmul_reduce_w(
                    V4Site::Wo, Some((h, d.n_q_heads)), ns, nd, nm, &head_claims[h], t, &hp.wo_mm,
                )?;
                let av_claim = verify_requant(avn, nd, &avn_claim, t)?;
                (av_claim, wo_claim)
            }
            None => {
                let num_claim = verify_requant(pubp.attn_frac, nm, &head_claims[h], t)?;
                reduce::verify_matmul_reduce_w(
                    V4Site::Wo, Some((h, d.n_q_heads)), ns, nd, nm, &num_claim, t, &hp.wo_mm,
                )?
            }
        };
        wo_views.push(wo_claim);
        let (exp_claim, v_claim) = reduce::masked_port::mm::verify_at("av_mm", ns, ns, nd, &av_claim, t, &hp.av_mm)?;
        // THE SOFTMAX NORMALIZER IS BOUND BY CONSTRUCTION. `e_pub` above is the
        // exp matrix this call binds to `exp_claim`, and `d_int` is its row sums
        // — so the requant's denominator IS the sum of the wide-exp-bound exp
        // values, with no second copy to tie it to. Without that identity the
        // denominator would be unconstrained: `prove_softmax_requant_matrix_ext`
        // reconstructs `N = (q·D + rem)·2^-f` exactly for ANY `D > 0`, so a
        // prover could pick any normalizer and still verify. The residency port
        // once dropped the tie outright; it is now unrepresentable.
        // THE EXP BINDING, ONCE, over the matrix `exp_denominators_blocks`
        // assembled from every block's reveal (zero outside the cover, where the
        // public mask admits nothing else). The per-block verifier below does
        // the reveal checks and the absorb; it deliberately does NOT re-do this.
        //
        // UNDER THE COMMITTED ARM there is no `e_pub` to evaluate: the exp matrix
        // is committed, so the whole-matrix claim is met by the blocks' own `e`
        // openings, weighted by `block_subpoint`'s PUBLIC weights. Each `e_at` is
        // pinned to that block's `e` commitment at a DERIVED point by
        // `verify_committed_wide_exp` in the loop below, so the value that lands
        // in this sum is committed data, not a prover assertion — the aggregate
        // is what ties it to the chain, and it is checked after the loop.
        if tab.is_none()
            && !skel_exp
            && crate::profile::timed("vfy.wide_exp", || {
                crate::sumcheck_ext::eval_base_at_ext(&e_pub, &exp_claim.point)
            }) != exp_claim.value
        {
            return None;
        }
        // The skeleton's exp slice consumes the dense exp claim and emits one
        // score claim per block, in place of the per-block reveal arguments.
        let skel_blk = if full {
            None
        } else if skel_exp {
            let md = u64::try_from(max_d).ok()?;
            let sc = crate::skel::verify_exp_site(
                pcs, h, ns, nd, &pubp.tables.cfg, md, &exp_claim, t,
            )?;
            if sc.len() != blocks.len() {
                return None;
            }
            Some(sc)
        } else {
            None
        };
        let c_inv = crate::goldilocks::lift(pubp.c_scale.inverse()?);
        let mut q_blk: Vec<EvalClaim<E>> = Vec::with_capacity(blocks.len());
        let mut exp_acc = E::from(0u64);
        if full {
            // The exp unit: each block's E5 claim goes to its scores matmul on
            // `t` at once (R-f (1)), inside the unit.
            let mut blk_fn = |b: usize, bc: &EvalClaim<E>, t: &mut Transcript| -> Option<()> {
                let blk = *blocks.get(b)?;
                let point = block_point(ns, blk, &bc.point);
                let mask_at = causal_mask_mle(ns, &point);
                let scores_claim = EvalClaim { point, value: (bc.value - mask_at) * c_inv };
                let Some((q_claim, kt_claim)) =
                    reduce::masked_port::mm::verify(ns, nd, ns, &scores_claim, t, hp.scores_mm.get(b)?)
                else {
                    eprintln!("[SKEL] exp head {h} block {b}: the scores matmul refused the E5 claim");
                    return None;
                };
                q_blk.push(q_claim);
                k_claims[g].push(EvalClaim {
                    point: transpose_point(&kt_claim.point, ns),
                    value: kt_claim.value,
                });
                Some(())
            };
            crate::skel::full::v_exp(h, &exp_claim, t, &mut blk_fn)?;
            if q_blk.len() != blocks.len() {
                return None;
            }
        }
        for (b, &blk) in blocks.iter().enumerate().filter(|_| !full) {
            // `Some(row_lo)`: the PUBLIC causal mask is factored out of this
            // block's reveal, so the verifier re-adds it from the index (and
            // zeroes the exp there itself). `row_lo` comes from `causal_blocks`,
            // i.e. from `n_s_vars` — derived, never handed. See
            // `stark::wide_exp_ext::is_masked`.
            let (nrv, ncv, row_lo) = blk;
            let blk_claim = match (&skel_blk, &tab) {
                (Some(sc), _) => sc[b].clone(),
                (None, None) => crate::profile::timed("vfy.wide_exp", || {
                    verify_wide_exp_block_ext(
                        nrv, ncv, block_mask(nd, row_lo), pubp.tables, t, &hp.wide_exp[b],
                    )
                })?,
                (None, Some(tab)) => crate::profile::timed("vfy.wide_exp", || {
                    let cp = &hp.wide_exp_c[b];
                    let wp = crate::committed_wide_exp::WexpParams {
                        n_row_vars: nrv,
                        n_col_vars: ncv,
                        mask: block_mask(nd, row_lo),
                        n_dim_vars: nd,
                        cfg: pubp.tables.cfg,
                    };
                    let (sub_pt, w) = block_subpoint(ns, blk, &exp_claim.point);
                    exp_acc += w * cp.e_at;
                    // The value handed in is `cp.e_at`, which this call then pins
                    // to the `e` commitment at `sub_pt`. What makes it binding is
                    // the aggregate after the loop, not this equality.
                    let bclaim = EvalClaim { point: sub_pt, value: cp.e_at };
                    // PHASE 3. Under the shared arm the lookup already ran, once
                    // for the layer, and handed back this block's own `(ζ_b,
                    // w_b(ζ_b))` — the same pair the per-block arms produce, so
                    // this call is arm-independent.
                    let (claim, d) = if shared_alpha {
                        let ix = h * blocks.len() + b;
                        // The token phase 1 made for THIS block, spent here.
                        let st = wexp_staged[ix].take()?;
                        crate::committed_wide_exp::verify_wexp_block_finish(
                            st, tab, wexp_lambda, wexp_mu, &wexp_pts[ix], &bclaim, t,
                        )?
                    } else {
                        crate::committed_wide_exp::verify_committed_wide_exp(
                            &wp, tab, &bclaim, t, cp, pubp.private_run,
                        )?
                    };
                    // The denominators hoisted above the requant must be the ones
                    // this block's row slot actually ties to `Σ_c e`.
                    (d[..] == d_int[row_lo..row_lo + (1usize << nrv)]).then_some(claim)
                })?,
            };
            let point = block_point(ns, blk, &blk_claim.point);
            // The causal mask's MLE in O(ns), DERIVED from the public dims — see
            // `causal_mask_mle`. Bit-exact against the dense evaluation this used
            // to do over a prover-supplied `s × s` table.
            let mask_at = causal_mask_mle(ns, &point);
            let scores_claim = EvalClaim { point, value: (blk_claim.value - mask_at) * c_inv };
            let Some((q_claim, kt_claim)) =
                reduce::masked_port::mm::verify(ns, nd, ns, &scores_claim, t, &hp.scores_mm[b])
            else {
                if skel_blk.is_some() {
                    eprintln!("[SKEL] exp head {h} block {b}: the scores matmul refused the E5 claim");
                }
                return None;
            };
            q_blk.push(q_claim);
            k_claims[g].push(EvalClaim {
                point: transpose_point(&kt_claim.point, ns),
                value: kt_claim.value,
            });
        }
        // THE EXP BINDING, COMMITTED ARM. `E_full = Σ_b w_b · E_b` because the
        // cover's rectangles are disjoint and everything outside them is public
        // zero (`block_subpoint`). Each `E_b(sub_b)` was just pinned to a
        // commitment; this is what makes the pinned values the exp matrix the
        // `av = exp·V` reduction chained to.
        if tab.is_some() && exp_acc != exp_claim.value {
            return None;
        }
        let mut q_extra: Vec<EvalClaim<E>> = q_blk[1..].to_vec();
        q_extra.extend_from_slice(extras.q_of(h));
        let q_claim = crate::resident::mlp::sound::verify_join_extra_at(
            "q_join", ns + nd, q_blk[0].clone(), &q_extra, t, hp.q_join.as_ref(),
        )?;

        let q_roped_claim = if full {
            if !hp.q_cast.is_skipped() {
                return None;
            }
            crate::skel::full::v_cast(
                zkml_verifier::fasr_next::cast_kind::Q_ROPED, h as u16, &q_claim, ns + nd,
                pubp.rope_out_frac, t,
            )?
        } else {
            reduce::verify_cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, &q_claim, ns + nd,
                pubp.rope_out_frac, pubp.rope_out_frac, t, &hp.q_cast,
            )?
        };
        let q_pre_claim = crate::profile::timed("vfy.rope", || {
            reduce::masked_port::rope::verify_at(
                "q_rope", ns + nd, pubp.rope_c, pubp.rope_s, &q_roped_claim, t, &hp.q_rope,
            )
        })?;
        let (n1_q, wq_claim) = reduce::verify_matmul_reduce_w(
            V4Site::Wq, Some((h, d.n_q_heads)), ns, nm, nd, &q_pre_claim, t, &hp.q_mm,
        )?;
        wq_views.push(wq_claim);
        n1_claims.push(n1_q);

        // The K claims were pushed per causal block inside the cover loop above.
        v_claims[g].push(v_claim);
    }

    // The shared per-kv-group K/V chain (mirrors the prover exactly).
    let (mut wk_views, mut wv_views) =
        (Vec::with_capacity(d.n_kv_heads), Vec::with_capacity(d.n_kv_heads));
    for (g, kp) in proof.kv.iter().enumerate() {
        let _rg = crate::profile::region("vrf.attn.kv");
        k_claims[g].extend_from_slice(extras.k_of(g));
        let k_claim = verify_join_claims("k_batch", ns + nd, &k_claims[g], t, kp.k_batch.as_ref())?;
        let k_roped_claim = if full {
            if !kp.k_cast.is_skipped() {
                return None;
            }
            crate::skel::full::v_cast(
                zkml_verifier::fasr_next::cast_kind::K, g as u16, &k_claim, ns + nd,
                pubp.rope_out_frac, t,
            )?
        } else {
            reduce::verify_cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, &k_claim, ns + nd,
                pubp.rope_out_frac, pubp.rope_out_frac, t, &kp.k_cast,
            )?
        };
        let k_pre_claim = crate::profile::timed("vfy.rope", || {
            reduce::masked_port::rope::verify_at(
                "k_rope", ns + nd, pubp.rope_c, pubp.rope_s, &k_roped_claim, t, &kp.k_rope,
            )
        })?;
        let (n1_k, wk_claim) = reduce::verify_matmul_reduce_w(
            V4Site::Wk, Some((g, d.n_kv_heads)), ns, nm, nd, &k_pre_claim, t, &kp.k_mm,
        )?;
        wk_views.push(wk_claim);
        n1_claims.push(n1_k);

        v_claims[g].extend_from_slice(extras.v_of(g));
        let v_claim = verify_join_claims("v_batch", ns + nd, &v_claims[g], t, kp.v_batch.as_ref())?;
        let v_pre_claim = if full {
            if !kp.v_cast.is_skipped() {
                return None;
            }
            crate::skel::full::v_cast(
                zkml_verifier::fasr_next::cast_kind::V, g as u16, &v_claim, ns + nd,
                pubp.v_pre_frac, t,
            )?
        } else {
            reduce::verify_cast_reduce_scaled::<Fp8>(
                reduce::CastSite::CommittedEligible, &v_claim, ns + nd,
                pubp.v_pre_frac, pubp.v_pre_frac, t, &kp.v_cast,
            )?
        };
        let (n1_v, wv_claim) = reduce::verify_matmul_reduce_w(
            V4Site::Wv, Some((g, d.n_kv_heads)), ns, nm, nd, &v_pre_claim, t, &kp.v_mm,
        )?;
        wv_views.push(wv_claim);
        n1_claims.push(n1_v);
    }

    // **THE BATCHED WEIGHT OPENINGS**, once the whole half's per-head weight
    // claims exist. Order is `wq, wo, wk, wv` and the prover's mirror is the
    // same four lines; each is one sum-check + one opening over the projection's
    // FUSED commitment (`verify_fused_head_opening`).
    match (wc, &proof.w_open) {
        (AttnWeightCommitments::Committed(c), Some(wo)) => {
            // THE LIGERO OPENINGS OF THIS HALF'S FOUR PROJECTIONS. `hash_pcs`'s
            // own `vfy.pcs.queries` leaf covers the Merkle-path + column-hash
            // loop inside them; this region catches the sum-check that reduces
            // the per-head views to the fused claim, which nothing named.
            let _rg = crate::profile::region("vrf.attn.open");
            if crate::skel::v4v::msc_ds::active() {
                // Private weights: the masked DS closings are linear claims;
                // the fused batch does not run (spec 11.6 (d)).
                if let Err(e) = crate::skel::v4v::msc_ds::fused_is_empty(wo) {
                    eprintln!("[V4] {}", e.line());
                    crate::skel::v4drv::refuse(e);
                    return None;
                }
            } else {
                verify_fused_head_opening_at(pcs, V4Site::Wq, c.wq, nm + nd, &wq_views, t, &wo.wq)?;
                verify_fused_head_opening_at(pcs, V4Site::Wo, c.wo, nd + nm, &wo_views, t, &wo.wo)?;
                verify_fused_head_opening_at(pcs, V4Site::Wk, c.wk, nm + nd, &wk_views, t, &wo.wk)?;
                verify_fused_head_opening_at(pcs, V4Site::Wv, c.wv, nm + nd, &wv_views, t, &wo.wv)?;
            }
        }
        (AttnWeightCommitments::Virtual, None) => {}
        _ => return None,
    }

    n1_claims.extend_from_slice(extras.n1);
    let n1_claim = reduce::verify_batch_claims_at("n1_batch", ns + nm, &n1_claims, t, &proof.n1_batch)?;
    // PHASE-1 SITE B11 — the verifier's half of the site identity. Equal fracs,
    // so this is `verify_cast_reduce`'s own body and the transcript is unmoved.
    let n1_wide_claim = if full {
        // The layer's last unit, then its epilogue and deferred openings.
        if !proof.n1_cast.is_skipped() {
            return None;
        }
        let c = crate::skel::full::v_cast(
            zkml_verifier::fasr_next::cast_kind::N1_WIDE, 0, &n1_claim, ns + nm, pubp.n1_frac, t,
        )?;
        if !reduce::masked_port::statement() {
            crate::skel::full::v_finish(pcs, t)?;
        }
        c
    } else if crate::skel::stages().cast {
        // The skeleton's exact cast: the port's field holds only the placeholder.
        if !proof.n1_cast.is_skipped() {
            return None;
        }
        crate::skel::verify_cast_site(
            pcs,
            zkml_verifier::fasr_next::cast_kind::N1_WIDE,
            0,
            &n1_claim,
            ns + nm,
            pubp.n1_frac,
            t,
        )?
    } else {
        reduce::verify_cast_reduce_scaled::<Fp8>(
            reduce::CastSite::CommittedEligible,
            &n1_claim,
            ns + nm,
            pubp.n1_frac,
            pubp.n1_frac,
            t,
            &proof.n1_cast,
        )?
    };
    let x_b = reduce::verify_rowscale_reduce_arm(
        pubp.attn_r,
        pubp.rowscale,
        ns,
        nm,
        &n1_wide_claim,
        t,
        &proof.n1_norm,
    )?;
    let mut x_all = vec![x_a, x_b];
    // THE ROW-SCALE CERTIFICATE — `BREAK3_ORDER` (`COMMITTED_CAST_BUILD.md`
    // §12.1) step 4½: after `rowscale_reduce`, before the ONE `batch_claims`,
    // and its `x` claim APPENDS to that call's list rather than opening a second
    // batch (the marginal is measured at 3.3 / 20.4 / 131.8 ms per site at
    // seq 32 / 512 / 4096, and paying it twice buys nothing).
    //
    // Every parameter is DERIVED: `site_params` reads `dims.n_model_vars`, the
    // public `x_frac` this verifier already holds, and `leaf_frac(attn_r)` off
    // the public vector. The statement gains no field.
    //
    // Both mismatch arms refuse, exactly as the committed cast's dispatch does:
    // a certificate where the version says none, or none where it says one.
    match (&proof.n1_rowscale_cert, crate::rowscale_certify::rowscale_cert_version() >= 1) {
        (Some(cert), true) => {
            let rms = crate::rowscale_certify::site_params(nm, pubp.x_frac, pubp.attn_r)?;
            x_all.push(crate::rowscale_certify::verify_rowscale_certificate(
                &rms, pubp.attn_r, ns, t, cert,
            )?);
        }
        (None, false) => {}
        _ => return None,
    }
    x_all.extend_from_slice(extras.x);
    let x = reduce::verify_batch_claims_at("x_batch", ns + nm, &x_all, t, &proof.x_batch)?;
    if full && reduce::masked_port::statement() {
        crate::skel::full::v_fwd_view(crate::skel::v4v::bwd_graph::View::X, &x);
        crate::skel::full::v_finish(pcs, t)?;
    }
    Some(AttnHalfFwdClaims { x, wq: wq_views, wo: wo_views, wk: wk_views, wv: wv_views })
}


#[cfg(test)]
mod causal_mask_closed_form;

#[cfg(test)]
mod causal_cover;
