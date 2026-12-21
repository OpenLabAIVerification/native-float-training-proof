//! **`stark::mlp::ext`'s VERIFIER half** — TCB_SPLIT_MAP.md §5.2 step 5.
//!
//! Three `verify_*` and the types their signatures name. Unblocked by
//! [`crate::stark::attn::ext`]: `verify_mlp_spine_mixed_ext`'s only out-edge was
//! `TableSpec` + `verify_lookup_chained_spec_ext`, the SPEC-checking lookup
//! verifier that made the prover-supplied SiLU table a derivation instead of a
//! promise (archive:verifier-boundary §5.4 finding #5).
//!
//! Impl-block tax, measured before starting: ZERO. Six types declared, no
//! inherent `impl` anywhere.
//!
//! `faithful_silu_spec` deliberately did NOT come: it reaches
//! `stark::mlp::base::silu_ref` and `stark::mlp::base::FAITHFUL_SILU_MAG_BITS` in the
//! BN254-era family, and no verifier here needs it — the spec arrives as a
//! `TableSpec` PARAMETER, which is the shape that closed the finding.

use crate::bf16::Bf16;
use crate::cast::{self, CastProof, RescaleProof};
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::hadamard::{self, ChainedHadamardProofExt};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::lookup::{ChainedLookupProof, Table};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{self, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;

type B = Goldilocks;
type E = Goldilocks2;

pub use crate::goldilocks::lift;

/// eq(z, ·) weights over GF(p²), z[0] = LSB.
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// wide frac of an fp8 matmul — [`crate::scale::fp8_wide_frac`].
pub fn wide_frac(s_a: i32, s_w: i32) -> u32 {
    crate::scale::fp8_wide_frac(s_a, s_w)
}

/// Divide the public pow2 unscale back out of an extension claim (claim-value
/// arithmetic; the scale is a base dyadic, lifted).
pub fn unscale_ext(wide_claim: EvalClaim<E>, s_a: i32, s_w: i32) -> EvalClaim<E> {
    EvalClaim { value: wide_claim.value * lift(pow2::<B>(s_a + s_w)), point: wide_claim.point }
}

pub struct ChainedMatmulExtProof {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
    pub b_final: E,
    pub b_proof: LigeroProofExt,
}

pub fn verify_chained_matmul_ext(
    pcs: &LigeroPcs,
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    b_commitment: &LigeroCommitment,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ChainedMatmulExtProof,
) -> Option<EvalClaim<E>> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);
    let (k_point, expected) = sumcheck_ext::verify_ext(c_claim.value, b_n_row_vars, &proof.sumcheck, transcript)?;
    if expected != proof.a_final * proof.b_final {
        return None;
    }
    let b_open_point: Vec<E> = r_j.iter().chain(&k_point).copied().collect();
    if !pcs.verify_ext(b_commitment, &b_open_point, proof.b_final, &proof.b_proof, b_n_row_vars + b_n_col_vars, transcript) {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

#[allow(clippy::too_many_arguments)]
pub fn verify_chained_matmul_fused_ext(
    pcs: &LigeroPcs,
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    fused_commitment: &LigeroCommitment,
    head_prefix: &[E],
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ChainedMatmulExtProof,
) -> Option<EvalClaim<E>> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);
    let (k_point, expected) = sumcheck_ext::verify_ext(c_claim.value, b_n_row_vars, &proof.sumcheck, transcript)?;
    if expected != proof.a_final * proof.b_final {
        return None;
    }
    let fused_point: Vec<E> = r_j.iter().chain(&k_point).chain(head_prefix).copied().collect();
    let n_vars = b_n_row_vars + b_n_col_vars + head_prefix.len();
    if !pcs.verify_ext(fused_commitment, &fused_point, proof.b_final, &proof.b_proof, n_vars, transcript) {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

pub struct MlpSpineVerifyWeightsExt<'a> {
    pub wgate_c: &'a LigeroCommitment,
    pub s_gate: i32,
    pub wup_c: &'a LigeroCommitment,
    pub s_up: i32,
    pub wdown_c: &'a LigeroCommitment,
    pub s_down: i32,
    pub s_a_n2: i32,
}

pub struct MlpSpineProofExt {
    pub down_cast: CastProof<B, Bf16>,
    pub down_matmul: ChainedMatmulExtProof,
    pub prod_operand: RescaleProof<B, Bf16, Fp8>,
    pub prod_cast: CastProof<B, Bf16>,
    pub hadamard: ChainedHadamardProofExt,
    pub lookup: ChainedLookupProof,
    pub gate_cast: CastProof<B, Bf16>,
    pub gate_matmul: ChainedMatmulExtProof,
    pub up_cast: CastProof<B, Bf16>,
    pub up_matmul: ChainedMatmulExtProof,
}

/// Verifier: mirror the extension-challenge walk. Returns the two n2_op claims.
///
/// # CONVENTION: `s_a_prod` is PUBLIC (the 14th `scale_log2` site, decided here)
///
/// This site was held back from the `572c559`/`a3d44b1`/`cad7737` sweep because
/// its four callers disagreed: the faithful and decode paths pass an independent
/// public scale (`p.s_a_prod`, `mlp_wit.s_a_prod`) while the spine path passes
/// `proof.….prod_operand.scale_log2`, i.e. reads it back out of the proof.
///
/// **The public reading wins, and the operand cast is now bound to it.** The
/// argument is that "self-cancelling" is not the same as "sound":
///
///  * `s_a_prod` is spent here only as `wide_frac(s_a_prod, w.s_down)` and
///    `unscale_ext(.., s_a_prod, w.s_down)`, both functions of the SUM alone. So
///    under the proof-derived reading a lie about the scale does cancel against
///    the homomorphic unscale, and there is no free `2^(s'−s)` factor of the
///    kind `cast::verify_rescale_chained_ext_at_scale` documents. That is why
///    the sweep could not simply convert it.
///  * But `prod_op` is an **FP8** tensor: `prod_op = round_fp8(prod8 · 2^s)`.
///    FP8 is not scale-invariant — which entries saturate, and how each rounds,
///    is a function of `s`. A prover free to choose `s` is therefore free to
///    choose a DIFFERENT QUANTIZATION of the down-projection operand while every
///    claim stays consistent, and at the extreme an `s` small enough to round
///    every entry to zero makes `m` — the whole MLP contribution to the residual
///    stream — vanish with a perfectly self-consistent proof. Cancellation
///    protects the arithmetic, not the statement.
///  * The faithful/decode callers were LIVE under the old code in the ordinary
///    sense too (public `s_a_prod`, proof-chosen `scale_log2`, no comparison).
///    Binding closes those outright.
///
/// So callers must pass the public per-tensor scale they declare elsewhere.
/// A caller that passes `proof.….prod_operand.scale_log2` still compiles and
/// still verifies — the binding degenerates to `x == x` — so this is a
/// convention the type system cannot enforce. The one such caller left in the
/// tree was `stark_model_ext.rs:618`
/// (`s_a_prod: lp.mlp.mlp.prod_operand.scale_log2`); **that file was deleted on
/// 2026-08-04 as production-dead, so no degenerate caller remains**. Had it
/// survived it would have needed the public scale threaded into
/// `LayerVerifyParams` from the model's own layer blob,
/// beside `prod_frac`/`frac_wide`, which are already carried that way.
///
/// `silu_out` is the PUBLIC pointwise SiLU spec the proof-supplied `table` is
/// held to ([`faithful_silu_spec`] on every current caller); see A5 below.
#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_spine_mixed_ext(
    pcs: &LigeroPcs,
    w: &MlpSpineVerifyWeightsExt<'_>,
    table: &Table<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_ff_vars: usize,
    prod_frac: u32,
    s_a_prod: i32,
    m_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpSpineProofExt,
    silu_out: crate::stark::attn::ext::TableSpec<'_>,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let sm = n_s_vars + n_model_vars;
    let sf = n_s_vars + n_ff_vars;
    // `MultilinearPcs::<B>::absorb_commitment(pcs, ..)` in `zkml-proto`. The
    // trait is the PROVER's (its `open` takes a `LigeroProverState`), and its
    // impl for `LigeroPcs` does nothing but call this method — so the bytes
    // absorbed, and their order, are unchanged.
    pcs.absorb_commitment_root(w.wgate_c, transcript);
    pcs.absorb_commitment_root(w.wup_c, transcript);
    pcs.absorb_commitment_root(w.wdown_c, transcript);

    let down_frac = wide_frac(s_a_prod, w.s_down);
    let down_wide_claim =
        cast::verify_chained_ext::<Bf16>(m_claim, sm, down_frac, transcript, &proof.down_cast).ok()?;
    let p_down_claim = unscale_ext(down_wide_claim, s_a_prod, w.s_down);
    let prod_op_claim = verify_chained_matmul_ext(
        pcs, n_s_vars, n_ff_vars, n_model_vars, w.wdown_c, &p_down_claim, transcript, &proof.down_matmul,
    )?;

    // A2 (the 14th and last `scale_log2` site): `s_a_prod` is a PUBLIC statement
    // parameter — see the CONVENTION note on this function — so bind the operand
    // cast's exponent to it instead of reading it out of the proof.
    let prod8_claim = cast::verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &prod_op_claim, sf, s_a_prod, transcript, &proof.prod_operand,
    )
    .ok()?;
    let prod_claim =
        cast::verify_chained_ext::<Bf16>(&prod8_claim, sf, prod_frac, transcript, &proof.prod_cast).ok()?;
    let (silu_claim, up_out_claim) =
        hadamard::verify_chained_ext(&prod_claim, sf, transcript, &proof.hadamard).ok()?;
    // A5: BINDS THE TABLE to its public spec. Transcript-identical to
    // `verify_lookup_chained_ext` — the check absorbs nothing — so no prover
    // change is needed.
    let gate_out_claim = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, sf, table, silu_out, transcript, &proof.lookup,
    )?;

    let gate_frac = wide_frac(w.s_a_n2, w.s_gate);
    let gate_wide_claim =
        cast::verify_chained_ext::<Bf16>(&gate_out_claim, sf, gate_frac, transcript, &proof.gate_cast).ok()?;
    let gate_p_claim = unscale_ext(gate_wide_claim, w.s_a_n2, w.s_gate);
    let n2_a = verify_chained_matmul_ext(
        pcs, n_s_vars, n_model_vars, n_ff_vars, w.wgate_c, &gate_p_claim, transcript, &proof.gate_matmul,
    )?;

    let up_frac = wide_frac(w.s_a_n2, w.s_up);
    let up_wide_claim =
        cast::verify_chained_ext::<Bf16>(&up_out_claim, sf, up_frac, transcript, &proof.up_cast).ok()?;
    let up_p_claim = unscale_ext(up_wide_claim, w.s_a_n2, w.s_up);
    let n2_b = verify_chained_matmul_ext(
        pcs, n_s_vars, n_model_vars, n_ff_vars, w.wup_c, &up_p_claim, transcript, &proof.up_matmul,
    )?;

    Some((n2_a, n2_b))
}

// ---------------------------------------------------------------------------
// THE SiLU DERIVATION, Goldilocks twin. See `crate::stark::mlp::base` for why this is
// on the auditor's side: it is the reference map the verifier recomputes so a
// prover-supplied lookup table is DERIVED rather than READ, and three of
// `stark::mlp::backward_ext`'s nine `verify_*` were blocked on it alone.
// ---------------------------------------------------------------------------


/// The frac at which every BF16 stream value is an exact integer multiple of
/// `2^-FAITHFUL_SILU_FRAC`: BF16's smallest exponent after flush-to-zero is
/// `FTZ_EXP - 7 = -21` (see [`crate::bf16::FTZ_EXP`]). Together with
/// [`FAITHFUL_SILU_MAG_BITS`] it fixes the domain of [`faithful_silu_spec`] to
/// `|x| < 2^32`, which is far above any activation the stream carries and far
/// below the point where the field embedding of a BF16 stops being injective
/// (it wraps mod p — the reason this is a dyadic decode and not an alphabet
/// enumeration).
pub const FAITHFUL_SILU_FRAC: u32 = 21;

/// `decompose_exact_dyadic` returns the CENTERED representative — so the
/// magnitude it produces is `< 2^63` BY CONSTRUCTION. At a budget of 63 (or 64)
/// the bound CAN NEVER REJECT: the `None` arm was unreachable, the domain was
/// enforced by nothing here, and the doc comments that claimed the bound "fixes
/// the DOMAIN" and that out-of-domain inputs "are rejected" were FALSE on this
/// instantiation. MEASURED before the fix: 0/50000 field inverses reached
/// `SPEC_OUT_OF_DOMAIN` over Goldilocks, against 50000/50000 over BN254
/// (`REDTEAM_SWEEP_TWINS.md` §T4).
///
/// **THE FIX HAD TO LAND IN BOTH TWINS AT ONCE, AND IT HAS.** This is a
/// re-export of the field-generic twin [`crate::stark::mlp::base::FAITHFUL_SILU_MAG_BITS`]
/// — one constant, so the two cannot drift, which matters because
/// `stark::mlp::base::tests::faithful_silu_spec_matches_the_ext_twin` requires the two
/// specs to agree on EVERY BF16 bit pattern and a one-sided edit turns that gate
/// red. The landed value is [`crate::wide::MAX_EXACT_F64_MAGNITUDE_BITS`] = 53,
/// not 62: 62 is merely the widest EFFECTIVE bound over Goldilocks
/// ([`crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND`]), whereas 53 is the ANALYTIC
/// width — the next line of the spec is `magnitude as f64`, exact only to 53
/// bits. It costs nothing honest: the widest value the stream carries decodes at
/// `|x| < 2^30`, which is what `faithful_silu_spec_agrees_over_the_stream_range`
/// sweeps. The executed gate is
/// `stark::mlp::base::tests::the_faithful_table_domain_guard_is_reachable_in_every_twin`,
/// which asserts the sentinel IS reached in all four Goldilocks twins and that
/// 63 is not an effective bound.
pub const FAITHFUL_SILU_MAG_BITS: u32 = crate::stark::mlp::base::FAITHFUL_SILU_MAG_BITS;

/// The PUBLIC pointwise SiLU spec every faithful MLP lookup table on this path
/// must implement, for [`crate::stark::attn::ext::check_table_spec`].
///
/// Every one of these tables ships WITH the proof (`stark::mlp::faithful_ext`'s
/// forward builds it from the witness's own sorted-unique gate values), and
/// until the spec check existed nothing compared an output to any function of
/// its input: a prover ran the block with a constant "SiLU" and verified. The
/// executed repro is on the resident twin of this path
/// (`resident::mlp::sound::tests::a5_forged_lookup_tables_reject`).
///
/// Decode the exact dyadic the input field element is (the gate value), apply
/// the public numeric map `Bf16::quantize(silu_ref(·))`, re-embed — which is
/// exactly what `stark::mlp::faithful_ext::forward` computes for `outputs[j]`,
/// reached here through an INDEPENDENT dyadic decode rather than by calling that
/// constructor. Comparing a table against a reference built by the code under
/// test would prove nothing.
///
/// Inputs outside the domain get a nothing-up-my-sleeve constant, i.e. they are
/// rejected — and at [`FAITHFUL_SILU_MAG_BITS`] the bound CAN now fire over
/// Goldilocks, which at its former value of 63 it could not (see that constant;
/// the sentinel was reached 0/50000 times). Belt and braces, what also carries
/// the check is `check_table_spec`'s output EQUALITY: an input that decodes to
/// the wrong real produces the wrong output and is refused on the spot.
///
/// STATED ASSUMPTION, because a field embedding of a dyadic is only injective at
/// a FIXED frac: this decodes at [`FAITHFUL_SILU_FRAC`], so it is the right map
/// exactly when the input is the embedding of a flush-to-zero'd BF16
/// (`k >= FTZ_EXP - 7`). That is what the gate buffer holds — it is the output
/// of a BF16 cast — but a field element that is ALSO the `2^-21`-scaled image of
/// some other real will decode to that other real. Such an element cannot be a
/// gathered input (the gathered vector is chained to the committed weights and
/// activations that produced the gate), so this is a domain statement and not a
/// hole; `faithful_silu_spec_agrees_over_the_stream_range` pins the domain by
/// sweeping every BF16 bit pattern.
pub fn faithful_silu_spec(v: B) -> B {
    match crate::wide::decompose_exact_dyadic::<B>(v, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS) {
        Some((sign, magnitude)) => {
            // Exact in f64: a BF16 magnitude carries at most 8 significant bits.
            let x = (magnitude as f64) * 2f64.powi(-(FAITHFUL_SILU_FRAC as i32));
            let x = if sign { -x } else { x };
            Bf16::quantize(crate::stark::mlp::base::silu_ref(x)).to_field::<B>()
        }
        None => B::from(0xDEAD_BEEF_DEAD_BEEFu64),
    }
}