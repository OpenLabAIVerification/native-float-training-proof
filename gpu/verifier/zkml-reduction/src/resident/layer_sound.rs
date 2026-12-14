//! **The auditor's half of `zkml_proto::resident::layer_sound`** — the LAYER
//! verifier: an `x3` claim reduced to an `x` claim through the MLP part and then
//! the attention half.
//!
//! What did NOT cross: `prove_layer_*` and `operand_shift` read a
//! `LayerCapture` / `MlpHalfWitness`, so Cargo refuses them here.
//!
//! Impl-block tax (TCB_SPLIT_MAP.md §9.3): TWO inherent impls, BOTH on types
//! that crossed — the first file in five passes where that is true. It cost one
//! method: `LayerDims::mlp` is private in the single-crate file and `pub` here,
//! because the prover half left behind still calls it. `LayerProof::reveal_bytes`
//! was already `pub`. No trait, no call-site edits.

use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::mlp::sound::{self as mlp, MlpHalfDims, MlpHalfProof};
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of a layer.
#[derive(Clone, Copy, Debug)]
pub struct LayerDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

impl LayerDims {
    /// `pub` for the crate split: the prover half in `zkml-proto` calls it too.
    pub fn mlp(&self) -> MlpHalfDims {
        MlpHalfDims {
            n_s_vars: self.n_s_vars,
            n_model_vars: self.n_model_vars,
            n_ff_vars: self.n_ff_vars,
        }
    }
}

pub struct LayerMlpProof {
    /// `x3 = bf16(x2 + M_c)` rounding reveal.
    pub x3_cast: reduce::CastReduceProof<Bf16>,
    /// The revealed `M_c(r)` that splits the residual claim.
    pub m_at: E,
    /// **The §2.2 escape hatch's reveal.** `M_c = bf16(M)`, the renormalisation
    /// of the MLP block output before the residual. Reduces the split's `M_c`
    /// claim to a claim on the WIDE `M` the MLP half proves.
    pub out_cast: reduce::CastReduceProof<Bf16>,
    /// The frac `out_cast` declares — the wide `M`'s exponent (`~54` at real
    /// width), which is what the cast rounds FROM.
    ///
    /// # Where this exponent is bound, and where it is not
    ///
    /// It travels in the proof, and `reduce::cast_reduce` /
    /// `verify_cast_reduce` absorb it under [`crate::cast::CAST_FRAC_TAG`]
    /// before their challenge — so it is transcript-bound exactly as the other
    /// six cast-consumed exponents are, and it needs no new ledger entry
    /// (`DYADIC_REWORK.md` §2.3's ledger exists for the three exponents that NO
    /// cast consumes). It is NOT verifier-VALIDATED against its analytic bound;
    /// nothing in this tree is yet. See `DYADIC_REWORK.md` §5.
    pub out_frac: u32,
    pub mlp: MlpHalfProof,
    pub x2_batch: reduce::BatchClaimsProof,
    pub reveal_bytes: usize,
}

/// Verifier for [`prove_layer_mlp_part`].
///
/// `silu_out` is the PUBLIC pointwise SiLU spec, threaded straight down to
/// [`mlp::verify_mlp_half_sound`]; `table` is prover-supplied and this is what
/// binds it. See [`crate::resident::mlp::sound::silu_spec_of`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_mlp_part(
    pcs: &LigeroPcs,
    w_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment),
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &LayerMlpProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    verify_layer_mlp_part_general(
        pcs,
        &mlp::MlpWeightCommitments::Committed(w_c.0, w_c.1, w_c.2),
        mlp_rf,
        table,
        xc_frac,
        x3_frac,
        dims,
        x3_claim,
        &mlp::MlpFwdExtras::default(),
        t,
        proof,
        silu_out,
    )
    .map(|c| c.0)
}

/// Verifier for [`prove_layer_mlp_part_general`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_mlp_part_general(
    pcs: &LigeroPcs,
    w_c: &mlp::MlpWeightCommitments<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &mlp::MlpFwdExtras<'_>,
    t: &mut Transcript,
    proof: &LayerMlpProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<(EvalClaim<E>, mlp::MlpHalfFwdClaims)> {
    // RESIDUE LABEL (twin of `vrf.attn.other` in `resident::attn::sound`): a
    // thread-local marker that partitions the UNKEYED residue only, never summed
    // into `keyed`. The `vrf.mlp.half` nested below is where the LogUp gather and
    // the three projections land.
    let _rg = crate::profile::region("vrf.mlp.other");
    let (ns, nm) = (dims.n_s_vars, dims.n_model_vars);
    // `CommittedEligible` since 2026-09-15 (`ZKML_COMMITTED_BF16`).
    let v4 = crate::skel::silu_swap_on();
    let wide_claim = if v4 {
        if !proof.x3_cast.is_skipped() {
            return None;
        }
        crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::X3, 0, x3_claim, ns + nm, t)?
    } else {
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            x3_claim, ns + nm, x3_frac, x3_frac, t, &proof.x3_cast,
        )?
    };
    let (x2_a, m_c_claim) = reduce::verify_split_sum_claim(&wide_claim, proof.m_at, t);
    // The §2.2 escape hatch, verified: `M_c = bf16(M · 2^-s)` — the cast decodes
    // `M` at `proof.out_frac` and states its targets at `out_frac + s`, which is
    // the operand-edge DESCALE. `out_frac + s` is what goes in under
    // `CAST_FRAC_TAG` here; `out_frac` is validated by `validate_exponents`'
    // `mlp.out` EQUALITY row and `s` by its `mlp.h`/`mlp.h_op` rows, so a prover
    // who moves either produces a different challenge chain AND a refused
    // exponent. A target frac the scale pushes below zero is a REJECTION (the
    // verifier is not the forward: `out_cast_fracs` is TOTAL, so a hostile scale
    // produces a different frac pair and a refused reduction, never a panic).
    // …and since wall #5b the shift has a SECOND term: the input operand edge's
    // `σ = normed_frac − normed_op_frac`, which `up = normed_op·Wup` carries into
    // `h`. Both of its exponents are validated by `validate_exponents`'
    // `mlp.normed` / `mlp.normed_op` EQUALITY rows, so this sum is as pinned as
    // the first one. Zero when the edge is off (the training twin).
    let (out_wide_f, out_target) = mlp::out_cast_fracs(
        proof.out_frac,
        proof.mlp.h_frac as i64 - proof.mlp.h_op_frac as i64
            + if proof.mlp.normed_cast.is_some() {
                proof.mlp.normed_frac as i64 - proof.mlp.normed_op_frac as i64
            } else {
                0
            },
    );
    let m_claim = if v4 {
        if !proof.out_cast.is_skipped() {
            return None;
        }
        crate::skel::full::v_cast_st(zkml_verifier::fasr_next::cast_kind::MLP_OUT, 0, &m_c_claim, ns + nm, t)?
    } else {
        reduce::verify_cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            &m_c_claim, ns + nm, out_wide_f, out_target, t, &proof.out_cast,
        )?
    };
    let mlp_claims = {
        let _rg = crate::profile::region("vrf.mlp.half");
        mlp::verify_mlp_half_sound_general(
            pcs, w_c, mlp_rf, table, xc_frac, dims.mlp(), &m_claim, extras, t, &proof.mlp, silu_out,
        )?
    };
    let x2 = reduce::verify_batch_claims_at(
        "x2_batch",
        ns + nm, &[x2_a, mlp_claims.x2.clone()], t, &proof.x2_batch,
    )?;
    Some((x2, mlp_claims))
}

pub struct LayerProof {
    pub mlp: LayerMlpProof,
    pub attn: crate::resident::attn::sound::AttnHalfProof,
}

impl LayerProof {
    pub fn reveal_bytes(&self) -> usize {
        self.mlp.reveal_bytes + self.attn.reveal_bytes
    }
}

/// The claims a caller has already raised on ONE layer's forward activations —
/// the training composition's backward-spine claims, meeting the forward chain
/// here (see [`crate::resident::mlp::sound::MlpFwdExtras`]).
#[derive(Clone, Copy, Default)]
pub struct LayerFwdExtras<'a> {
    pub mlp: mlp::MlpFwdExtras<'a>,
    pub attn: crate::resident::attn::sound::AttnFwdExtras<'a>,
}

/// Everything one layer's forward chain reduces to.
pub struct LayerFwdClaims {
    /// The layer INPUT claim — the previous layer's `x3`.
    pub x: EvalClaim<E>,
    /// The layer's fp8 weight views (empty of meaning on the committed side,
    /// where they have already been opened).
    pub mlp: mlp::MlpHalfFwdClaims,
    pub attn: crate::resident::attn::sound::AttnHalfFwdClaims,
}

/// Verifier for [`prove_layer_sound_general`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_sound_general(
    pcs: &LigeroPcs,
    mlp_c: &mlp::MlpWeightCommitments<'_>,
    attn_c: &crate::resident::attn::sound::AttnWeightCommitments<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &LayerFwdExtras<'_>,
    t: &mut Transcript,
    proof: &LayerProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<LayerFwdClaims> {
    let (x2_claim, mlp_claims) = verify_layer_mlp_part_general(
        pcs, mlp_c, mlp_rf, table, xc_frac, x3_frac, dims, x3_claim, &extras.mlp, t, &proof.mlp,
        silu_out,
    )?;
    let attn_claims = crate::resident::attn::sound::verify_attn_half_sound_general(
        pcs, attn_c, attn_pub, &x2_claim, &extras.attn, t, &proof.attn,
    )?;
    Some(LayerFwdClaims { x: attn_claims.x.clone(), mlp: mlp_claims, attn: attn_claims })
}

/// Verifier for [`prove_layer_sound`].
///
/// `silu_out`: see [`verify_layer_mlp_part`].
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_sound(
    pcs: &LigeroPcs,
    mlp_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment),
    attn_c: &crate::resident::attn::sound::AttnCommitments<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    table: &Table<B>,
    xc_frac: u32,
    x3_frac: u32,
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &LayerProof,
    silu_out: &dyn Fn(B) -> B,
) -> Option<EvalClaim<E>> {
    // PARENT KEYS. `verify.` is NOT in `profile::ALL_LEAF_PREFIXES`, so these are
    // never summed into `LEAF Σ` and cannot double-charge the `vfy.*` leaves
    // (`vfy.lookup`, `vfy.cast`, `vfy.wide_exp`, `vfy.requant`, `vfy.rope`) that
    // nest inside them. Gated by
    // `resident::model::sound::tests::the_verify_split_keys_are_parents_not_leaves`.
    // THE MLP HALF'S ROW-SCALE LINK, DERIVED. `committed_rowscale::slot_mlp(l)`
    // is `slot_attn(l) + 1` by construction, so the layer verifier can point the
    // MLP half at its own slot from the attention link it was handed — no layer
    // index crosses this boundary, and no caller of this function moves.
    let extras = mlp::MlpFwdExtras {
        rowscale: attn_pub.rowscale.map(|rs| rs.at(rs.slot + 1)),
        // Issue #99 D2: the MLP gate LogUp's hiding class, derived the same way.
        hide_activations: mlp::mlp_gate_hides(attn_pub.private_run, attn_pub.hide_activations),
        ..Default::default()
    };
    let x2_claim = crate::profile::timed("verify.layer.mlp", || {
        verify_layer_mlp_part_general(
            pcs,
            &mlp::MlpWeightCommitments::Committed(mlp_c.0, mlp_c.1, mlp_c.2),
            mlp_rf,
            table,
            xc_frac,
            x3_frac,
            dims,
            x3_claim,
            &extras,
            t,
            &proof.mlp,
            silu_out,
        )
        .map(|c| c.0)
    })?;
    crate::profile::timed("verify.layer.attn", || {
        crate::resident::attn::sound::verify_attn_half_sound(
            pcs, attn_c, attn_pub, &x2_claim, t, &proof.attn,
        )
    })
}

