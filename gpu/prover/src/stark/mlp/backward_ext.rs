//! STARK bet, PROVEN TRAINING — the commit-nothing SwiGLU **MLP-block backward
//! spine** (the backward twin of `stark::mlp::faithful_ext`). It chains the backward
//! VJP primitives (`stark::train::ext::*`) with the FORWARD reductions
//! (`stark::mlp::ext`/`stark::attn::ext`/`stark::norm`) into ONE commit-nothing
//! reduction: a block input-gradient claim `grad_x` discharges down to the block
//! output-gradient claim `grad_out`, opening ONLY the residual input `x` and the
//! three MLP weights; every interior activation and gradient stays virtual.
//!
//! Forward block (clean arithmetic SwiGLU, no fp8/bf16 casts — the mixed-precision
//! cast VJPs are a separate layer):
//!   normed = RMSNorm(x);  gate = normed·Wgate;  up = normed·Wup;
//!   silu   = SiLU(gate);  h    = silu ⊙ up;     out = h·Wdown
//! Backward data flow  grad_out → grad_h → (grad_silu, grad_up) → grad_gate →
//! grad_normed → grad_x, so the ARGUMENT (claims flow opposite to data flow):
//!   BACKWARD chain (grad_x → grad_out):
//!     1. d-RMSNorm:          grad_x  → grad_normed + x            (x-claim #1)
//!     2. residual split:     grad_normed = grad_normed_g + grad_normed_u (reveal)
//!     3. grad_normed_g = grad_gate·Wgateᵀ (opens Wgate) → grad_gate
//!     4. grad_normed_u = grad_up·Wupᵀ     (opens Wup)   → grad_up
//!     5. d-SiLU:             grad_gate → grad_silu + gate         (gate-claim #1)
//!     6. d-hadamard:         (grad_silu, grad_up) → grad_h + silu + up
//!     7. grad_h = grad_out·Wdownᵀ         (opens Wdown) → grad_out
//!   FORWARD closure of the activation claims (→ x + weights):
//!     8.  silu = SiLU(gate) lookup:        silu → gate            (gate-claim #2)
//!     9.  batch gate #1,#2 → gate
//!     10. gate = normed·Wgate (opens Wgate #2) → normed           (normed-claim #1)
//!     11. up   = normed·Wup   (opens Wup #2)   → normed           (normed-claim #2)
//!     12. batch normed #1,#2 → normed
//!     13. RMSNorm forward: normed → x                             (x-claim #2)
//!     14. batch x #1,#2 → x anchor
//! Result: grad_x → grad_out, opening x + Wgate/Wup/Wdown (gate/up weights opened
//! twice — forward + backward). Fully commit-nothing.
//!
//! # A5: the SiLU and SiLU' tables are prover-supplied, and are now BOUND (2026-07-27)
//!
//! Both activation tables ship WITH the proof — `MlpBlockBwdWitness::silu_table`
//! / `table_deriv` are built from the witness's own gate values (see
//! `MlpFaithfulBwdWitness::build`) and handed to the verifier as `&Table<B>`
//! verify-params. All SEVEN verifiers in this file called the BARE
//! `stark::attn::ext::verify_lookup_chained_ext` (forward, ×7) and
//! `stark::train::ext::verify_dsilu_ext` (derivative, ×7), and neither ever
//! compared `outputs[j]` to any public function of `inputs[j]`. Every other
//! check in the argument — the perm range-check, the reveal, the post-reveal
//! point move, the batches, the onward matmuls — is recomputed FROM that same
//! table, so it is satisfied by whatever table the prover chose.
//!
//! Executed (`a5_forged_silu_prime_table_zeroes_grad_wgate`, before the fix):
//! ```text
//! [A5] forged grad_Wgate is all-zero: true (honest is not: true)
//! [A5] the MLP-block SGD step with an all-zero 'silu-derivative' table VERIFIES: true
//! [A5] and every anchor still opens against the HONEST committed witness: x true grad_out true Wgate true
//! ```
//! i.e. a "proven" SGD step in which the gate weight silently never updates,
//! with x / grad_out / Wgate all still opening against the honest commitments.
//! This is the FIFTH instance of the class (`stark::layer_ext`, `stark::attn::ext`,
//! `resident::mlp::sound`, `stark::attn::base`/`stark::block`) — and the one whose already
//! bound twins sit on either side of it: the resident twin
//! (`resident::mlp::sound::verify_mlp_bwd_adjoint_sound`) and the forward twin
//! (`stark::mlp::ext::verify_mlp_spine_mixed_ext`) were both fixed while this file
//! was not touched.
//!
//! The fix is [`bind_activation_tables`] plus
//! `stark::attn::ext::verify_lookup_chained_spec_ext` at all 14 sites. Both are
//! challenge-free, so the transcript is byte-identical and NO prover-side change
//! was needed. See the spec block below for why the two table families need two
//! different specs, and `MlpBlockBwdVerify::gate_frac` for the one new public
//! statement parameter.

use crate::bf16::Bf16;
use crate::cast::{
    prove_chained_ext, prove_rescale_chained_ext, prove_rescale_chained_ext_maybe_logup, verify_chained_ext,
    verify_rescale_chained_ext_at_scale, verify_rescale_chained_ext_maybe_logup, CastProof, RescaleChainedDischarge,
    RescaleProof,
};
use crate::fp8::Fp8;
use crate::hadamard::{prove_chained_ext as prove_hadamard_chained_ext, verify_chained_ext as verify_hadamard_chained_ext};
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState};
use crate::lookup::{ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::hadamard::ChainedHadamardProofExt;
use crate::stark::attn::ext::{
    prove_batch_n_ext, prove_batch_two_ext, prove_lookup_chained_ext, prove_matmul_virtual_ext, verify_batch_n_ext,
    verify_batch_two_ext, verify_matmul_virtual_ext, BatchTwoProofExt, MatmulVirtualProofExt,
};
use crate::stark::mlp::ext::{prove_chained_matmul_ext, verify_chained_matmul_ext, ChainedMatmulExtProof};
use crate::stark::mlp::faithful_ext::MlpFaithfulWitness;
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::stark::train::ext::{
    prove_backward_input_matmul_ext, prove_backward_matmul_ext, prove_dmul_ext, prove_drmsnorm_matrix_chained_ext,
    prove_dsilu_ext, prove_sgd_update_batched_ext, prove_sgd_update_ext, verify_backward_input_matmul_ext,
    verify_backward_matmul_ext, verify_dmul_ext, verify_drmsnorm_matrix_chained_ext, verify_dsilu_ext,
    verify_sgd_update_batched_ext, verify_sgd_update_ext, BackwardMatmulProofExt, DmulProofExt,
    DrmsNormMatrixProofExt, DsiluProofExt, SgdUpdateBatchedProofExt, SgdUpdateProofExt,
};
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// A5: the PUBLIC pointwise specs the PROOF-SUPPLIED SiLU / SiLU' tables are held
// to. See the module header for the forgery their absence allowed.
//
// Two table families reach this module, and they need two different specs:
//
//   * FAITHFUL (`stark::mlp::faithful_ext`'s witness): the gate buffer is the
//     output of a BF16 cast, so both tables are `bf16(f(bf16 gate))` and the
//     spec is a CONSTANT — [`crate::stark::mlp::ext::faithful_silu_spec`] and its
//     twin [`faithful_silu_prime_spec`] below. Nothing to thread.
//
//   * CLEAN (the exact-field SwiGLU spine — `stark_mlp_block_*`,
//     `stark_mlp_bwd_sgd_*`): the gate is a full-precision fixed-point dot
//     product `normed·W`, so the map is "decode at the gate's frac, apply the
//     real activation, re-quantize at the activation frac" and BOTH fracs are
//     block parameters. They are therefore carried as PUBLIC verify-params
//     (`gate_frac` / `act_out_frac`) — a caller that states them wrong gets a
//     rejection, never a silent pass.
// ---------------------------------------------------------------------------

/// Magnitude budget for the CLEAN gate decode. It has to satisfy two things at
/// once, and 53 is the largest value that does:
///
///  * `<= `[`crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND`] ` = 62`. Over
///    Goldilocks `decompose_exact_dyadic` returns the CENTERED representative,
///    capped at `2^63 − 2^31`, so any budget of 63 or more degenerates into a
///    TOTAL predicate (see `wide.rs`'s removed
///    `verify_fixed_point_reconstruction` note and
///    `stark::attn::base::ATTN_EXP_MAG_BITS`). A budget that can never fire is not a
///    budget — and the old `< 64` form of the tripwire below permitted exactly
///    the vacuous 63 that shipped in the three `faithful_*` twins (T4).
///  * `<= 53`, so `magnitude as f64` is EXACT. The prover computes the table
///    output from an f64 gate; this spec has to reproduce that f64 bit-for-bit,
///    not approximately, or the honest table would fail its own check.
///
/// [`crate::stark::mlp::base::FAITHFUL_SILU_MAG_BITS`] — the forward twin's budget,
/// re-exported as `stark::mlp::ext::FAITHFUL_SILU_MAG_BITS` — is now 53 for the
/// SECOND reason alone: its decode is exact for any magnitude because a BF16
/// carries only 8 significant bits, so 53 costs it nothing. The clean gate
/// really does use its full width, so here 53 also bites.
pub const CLEAN_GATE_MAG_BITS: u32 = 53;
// `decompose_exact_dyadic` returns the CENTERED representative, `< 2^63` over
// Goldilocks by construction, so the old `< 64` tripwire was OFF BY ONE: it
// passed at 63, which is already vacuous. Stated against
// `wide::CONST_EFFECTIVE_MAGNITUDE_BOUND` so a field swap moves ONE place.
const _: () = assert!(
    CLEAN_GATE_MAG_BITS <= crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND,
    "a magnitude budget above 62 cannot reject anything over Goldilocks (`< 64` permitted the vacuous 63)"
);
const _: () = assert!(CLEAN_GATE_MAG_BITS <= 53, "the magnitude must round-trip exactly through f64");

/// Out-of-domain marker: a nothing-up-my-sleeve constant no honest activation
/// output can be, so an input the spec cannot decode is a REJECTION. Matches
/// [`crate::stark::mlp::ext::faithful_silu_spec`]'s.
const SPEC_OUT_OF_DOMAIN: u64 = 0xDEAD_BEEF_DEAD_BEEF;

/// `v ↦ quantize(act(decode(v)))` for the clean fixed-point SwiGLU spine:
/// decode the exact dyadic `v` is at `gate_frac`, apply the public real map
/// `act`, re-encode at `out_frac` with the repo's round-half-away-from-zero
/// convention. Reached through an INDEPENDENT dyadic decode, never by calling
/// any table constructor — a table compared against a reference built by the
/// code under test proves nothing.
fn clean_act_spec(gate_frac: u32, out_frac: u32, act: fn(f64) -> f64) -> impl Fn(B) -> B {
    move |v: B| match crate::wide::decompose_exact_dyadic::<B>(v, gate_frac, CLEAN_GATE_MAG_BITS) {
        Some((sign, magnitude)) => {
            let x = (magnitude as f64) * 2f64.powi(-(gate_frac as i32));
            let x = if sign { -x } else { x };
            let y = act(x);
            crate::wide::fixed_point_to_field::<B>(
                y < 0.0,
                (y.abs() * 2f64.powi(out_frac as i32)).round() as u64,
                out_frac,
            )
        }
        None => B::from(SPEC_OUT_OF_DOMAIN),
    }
}

/// The public pointwise SiLU spec of the clean SwiGLU spine's forward table.
pub fn clean_silu_spec(gate_frac: u32, out_frac: u32) -> impl Fn(B) -> B {
    clean_act_spec(gate_frac, out_frac, crate::stark::mlp::base::silu_ref)
}

/// The public pointwise SiLU' spec of the clean SwiGLU spine's derivative table
/// — the one whose absence let a prover ship `silu'(·) ≡ 0`.
pub fn clean_silu_prime_spec(gate_frac: u32, out_frac: u32) -> impl Fn(B) -> B {
    clean_act_spec(gate_frac, out_frac, crate::stark::train::ext::silu_prime_ref)
}

/// The backward twin of [`crate::stark::mlp::ext::faithful_silu_spec`]: the public
/// pointwise map the FAITHFUL path's proof-supplied `silu'` table must
/// implement, `v ↦ bf16(silu'(bf16⁻¹ v))`. Same domain statement, same
/// [`crate::stark::mlp::ext::FAITHFUL_SILU_FRAC`], same independent decode.
///
/// It lives here rather than beside its forward twin only because
/// `stark::mlp::ext` is another workstream's file; it is a mechanical follow-up to
/// move the pair together.
pub fn faithful_silu_prime_spec(v: B) -> B {
    let frac = crate::stark::mlp::ext::FAITHFUL_SILU_FRAC;
    // NOT a literal 63 — see `stark::mlp::ext::FAITHFUL_SILU_MAG_BITS` (which is
    // `stark::mlp::base::FAITHFUL_SILU_MAG_BITS`, now 53). Over Goldilocks a 63-bit
    // budget cannot reject (the decode returns the centered representative,
    // `< 2^63` by construction), so the `None` arm below used to be unreachable
    // and this spec's domain was enforced by nothing. T4.
    match crate::wide::decompose_exact_dyadic::<B>(v, frac, crate::stark::mlp::ext::FAITHFUL_SILU_MAG_BITS) {
        Some((sign, magnitude)) => {
            // Exact in f64: a BF16 magnitude carries at most 8 significant bits.
            let x = (magnitude as f64) * 2f64.powi(-(frac as i32));
            let x = if sign { -x } else { x };
            Bf16::quantize(crate::stark::train::ext::silu_prime_ref(x)).to_field::<B>()
        }
        None => B::from(SPEC_OUT_OF_DOMAIN),
    }
}

/// The A5 table binding every verifier in this module runs before it trusts a
/// gathered activation: the derivative table implements its public spec, and it
/// indexes the SAME gate alphabet as the forward SiLU table (the two lookups
/// gather the same `gate` buffer, so their input sets must agree).
///
/// The FORWARD table's own spec check is not here — it rides inside
/// [`crate::stark::attn::ext::verify_lookup_chained_spec_ext`] at the lookup call
/// site, which is the drop-in the fix is built on.
///
/// Both checks are CHALLENGE-FREE (they draw and absorb nothing), so their
/// position in the body is irrelevant to the transcript and NO prover-side
/// change is needed. The derivative check sits at the caller rather than inside
/// `stark::train::ext::verify_dsilu_ext` deliberately — that host primitive has
/// other callers and is another workstream's file; this mirrors the placement
/// `resident::mlp::sound::verify_mlp_bwd_adjoint_sound` chose for the same reason.
///
/// # Honest accounting: the alphabet check is BELT-AND-BRACES here
///
/// MEASURED, not assumed: deleting the `tables_share_alphabet` call and running
/// the whole suite leaves 779/779 green — it kills no mutant, while deleting
/// either the `check_table_spec` call or the forward
/// `verify_lookup_chained_spec_ext` kills exactly one gate each and nothing
/// else. That is what `stark::attn::ext::tables_share_alphabet`'s own doc predicts:
/// both gate claims are batched into one claim on the gate buffer, so a
/// derivative table over a wrong alphabet already fails downstream because the
/// vector its perm gathers is not the true `gate`. It is kept because it turns
/// that into a LOCAL rejection on a stated parameter instead of a consequence of
/// the caller's diamond happening to close — which is what you want the day
/// somebody refactors the batch. It is not load-bearing today.
fn bind_activation_tables(
    silu_table: &Table<B>,
    table_deriv: &Table<B>,
    silu_prime_spec: crate::stark::attn::ext::TableSpec<'_>,
) -> Option<()> {
    if !crate::stark::attn::ext::check_table_spec(table_deriv, silu_prime_spec) {
        return None;
    }
    if !crate::stark::attn::ext::tables_share_alphabet(silu_table, table_deriv) {
        return None;
    }
    Some(())
}

/// Committed MLP weights (prover side).
pub struct BwdWeights<'a> {
    pub w_gate: &'a Matrix<B>, // dm×dff
    pub wgate_prover: &'a LigeroProverState<B>,
    pub w_up: &'a Matrix<B>, // dm×dff
    pub wup_prover: &'a LigeroProverState<B>,
    pub w_down: &'a Matrix<B>, // dff×dm
    pub wdown_prover: &'a LigeroProverState<B>,
}

/// Committed MLP weight commitments (verifier side).
pub struct BwdVerifyWeights<'a> {
    pub wgate_c: &'a LigeroCommitment,
    pub wup_c: &'a LigeroCommitment,
    pub wdown_c: &'a LigeroCommitment,
}

/// The backward witness: forward activations + intermediate gradients.
pub struct MlpBlockBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms: RmsNormParams,
    pub x: &'a [B],             // S×dm (RMSNorm input / residual)
    pub x_real: &'a [f64],      // S×dm
    pub normed: &'a Matrix<B>,  // S×dm (RMSNorm output = x·r)
    pub grad_normed: &'a [B],   // S×dm
    pub grad_normed_g: &'a [B], // S×dm (gate path contribution)
    pub grad_gate: &'a Matrix<B>,  // S×dff
    pub grad_up: &'a Matrix<B>,    // S×dff
    pub grad_silu: &'a Matrix<B>,  // S×dff
    pub silu_prime: &'a Matrix<B>, // S×dff (silu'(gate))
    pub gate_field: &'a [B],       // S×dff
    pub silu: &'a Matrix<B>,       // S×dff
    pub up: &'a Matrix<B>,         // S×dff
    pub grad_h: &'a Matrix<B>,     // S×dff
    pub grad_out: &'a Matrix<B>,   // S×dm
    pub silu_table: &'a Table<B>,  // gate → silu(gate)
    pub table_deriv: &'a Table<B>, // gate → silu'(gate)
}

pub struct MlpBlockBwdProofExt {
    // backward chain
    pub drms: DrmsNormMatrixProofExt,
    pub gng_at: E, // grad_normed_g(ρ) revealed for the residual split
    pub mm_gate: ChainedMatmulExtProof,
    pub mm_up: ChainedMatmulExtProof,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_down: ChainedMatmulExtProof,
    // forward closure of the activation claims
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub mm_gate_fwd: ChainedMatmulExtProof,
    pub mm_up_fwd: ChainedMatmulExtProof,
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// The claims the block backward discharges to: the output-gradient claim (chains
/// upstream to the next block) and the x residual anchor.
pub struct MlpBlockBwdClaims {
    pub grad_out: EvalClaim<E>,
    pub x: EvalClaim<E>,
}

/// Prover: reduce a `grad_x` claim (S×dm) to a `grad_out` claim (S×dm), opening
/// x + Wgate/Wup/Wdown (commit-nothing interior).
pub fn prove_mlp_block_backward_ext(
    pcs: &LigeroPcs,
    wit: &MlpBlockBwdWitness<'_>,
    w: &BwdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpBlockBwdClaims, MlpBlockBwdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);

    // 1. grad_x → grad_normed + x  (RMSNorm backward).
    let (grad_normed_claim, x_claim_bwd, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, ns, grad_x_claim, transcript);

    // 2. grad_normed = grad_normed_g + grad_normed_u: reveal grad_normed_g(ρ).
    let gng_at = eval_base_at_ext(wit.grad_normed_g, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gng_at));
    let gng_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: gng_at };
    let gnu_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - gng_at };

    // 3/4. grad_normed_{g,u} = grad_{gate,up}·W{gate,up}ᵀ (opens Wgate/Wup).
    let (grad_gate_claim, mm_gate) =
        prove_backward_input_matmul_ext(pcs, wit.grad_gate, w.w_gate, w.wgate_prover, &gng_claim, transcript);
    let (grad_up_claim, mm_up) =
        prove_backward_input_matmul_ext(pcs, wit.grad_up, w.w_up, w.wup_prover, &gnu_claim, transcript);

    // 5. d-SiLU: grad_gate → grad_silu + gate.
    let (grad_silu_claim, gate_claim_1, dsilu) = prove_dsilu_ext(
        wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, ns + nf, &grad_gate_claim, transcript,
    );
    // 6. d-hadamard: (grad_silu, grad_up) → grad_h + silu + up.
    let (grad_h_claim, silu_claim, up_claim, dmul) =
        prove_dmul_ext(wit.grad_h, wit.silu, wit.up, &grad_silu_claim, &grad_up_claim, transcript);
    // 7. grad_h = grad_out·Wdownᵀ (opens Wdown) → grad_out.
    let (grad_out_claim, mm_down) =
        prove_backward_input_matmul_ext(pcs, wit.grad_out, w.w_down, w.wdown_prover, &grad_h_claim, transcript);

    // ---- forward closure of the activation claims ----
    // 8. silu = SiLU(gate) lookup: silu-claim → gate-claim #2.
    let (gate_claim_2, silu_lookup) =
        prove_lookup_chained_ext(wit.gate_field, ns + nf, wit.silu_table, &silu_claim, transcript);
    // 9. batch gate #1 (d-SiLU) + #2 (lookup).
    let (gate_claim, gate_batch) = prove_batch_two_ext(
        wit.gate_field, ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value,
        transcript,
    );
    // 10/11. gate = normed·Wgate, up = normed·Wup (open Wgate/Wup #2) → normed #1,#2.
    let (normed_claim_g, mm_gate_fwd) =
        prove_chained_matmul_ext(pcs, wit.normed, w.w_gate, w.wgate_prover, &gate_claim, transcript);
    let (normed_claim_u, mm_up_fwd) =
        prove_chained_matmul_ext(pcs, wit.normed, w.w_up, w.wup_prover, &up_claim, transcript);
    // 12. batch normed #1,#2.
    let (normed_claim, normed_batch) = prove_batch_two_ext(
        &wit.normed.evals, ns + nm, &normed_claim_g.point, normed_claim_g.value, &normed_claim_u.point,
        normed_claim_u.value, transcript,
    );
    // 13. RMSNorm forward: normed → x #2.
    let (x_claim_fwd, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);
    // 14. batch x #1 (backward) + #2 (forward) → x anchor.
    let (x_claim, x_batch) = prove_batch_two_ext(
        wit.x, ns + nm, &x_claim_bwd.point, x_claim_bwd.value, &x_claim_fwd.point, x_claim_fwd.value, transcript,
    );

    (
        MlpBlockBwdClaims { grad_out: grad_out_claim, x: x_claim },
        MlpBlockBwdProofExt {
            drms, gng_at, mm_gate, mm_up, dsilu, dmul, mm_down, silu_lookup, gate_batch, mm_gate_fwd, mm_up_fwd,
            normed_batch, fwd_rmsnorm, x_batch,
        },
    )
}

/// Verifier inputs (public).
pub struct MlpBlockBwdVerify<'a> {
    pub weights: &'a BwdVerifyWeights<'a>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    /// A5 (PUBLIC statement parameters, never proof data): the frac at which the
    /// gate buffer's field elements decode — the `normed` frac plus the forward
    /// weight's — and the frac the activation tables are written at. Together
    /// they name the pointwise map `silu_table` / `table_deriv` must implement;
    /// see [`clean_silu_spec`].
    pub gate_frac: u32,
    pub act_out_frac: u32,
    pub rms: RmsNormParams,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_block_backward_ext`.
pub fn verify_mlp_block_backward_ext(
    pcs: &LigeroPcs,
    p: &MlpBlockBwdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpBlockBwdProofExt,
) -> Option<MlpBlockBwdClaims> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: bind the two PROOF-SUPPLIED activation tables to their public specs
    // before any claim is trusted. Challenge-free, so the transcript is
    // unchanged and no prover-side change is needed.
    let silu_spec = clean_silu_spec(p.gate_frac, p.act_out_frac);
    let silu_prime_spec = clean_silu_prime_spec(p.gate_frac, p.act_out_frac);
    bind_activation_tables(p.silu_table, p.table_deriv, &silu_prime_spec)?;

    let (grad_normed_claim, x_claim_bwd) =
        verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_claim, transcript, &proof.drms)?;

    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gng_at));
    let gng_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gng_at };
    let gnu_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - proof.gng_at };

    // gate/up backward matmuls: Wgate/Wup are dm×dff (rows=dm, cols=dff).
    let grad_gate_claim =
        verify_backward_input_matmul_ext(pcs, ns, nf, nm, p.weights.wgate_c, &gng_claim, transcript, &proof.mm_gate)?;
    let grad_up_claim =
        verify_backward_input_matmul_ext(pcs, ns, nf, nm, p.weights.wup_c, &gnu_claim, transcript, &proof.mm_up)?;

    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(ns + nf, p.table_deriv, &silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_h_claim, silu_claim, up_claim) =
        verify_dmul_ext(ns + nf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    // down backward matmul: Wdown is dff×dm (rows=dff, cols=dm).
    let grad_out_claim =
        verify_backward_input_matmul_ext(pcs, ns, nm, nf, p.weights.wdown_c, &grad_h_claim, transcript, &proof.mm_down)?;

    // forward closure.
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, ns + nf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(
        ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript,
        &proof.gate_batch,
    )?;
    let normed_claim_g =
        verify_chained_matmul_ext(pcs, ns, nm, nf, p.weights.wgate_c, &gate_claim, transcript, &proof.mm_gate_fwd)?;
    let normed_claim_u =
        verify_chained_matmul_ext(pcs, ns, nm, nf, p.weights.wup_c, &up_claim, transcript, &proof.mm_up_fwd)?;
    let normed_claim = verify_batch_two_ext(
        ns + nm, &normed_claim_g.point, normed_claim_g.value, &normed_claim_u.point, normed_claim_u.value, transcript,
        &proof.normed_batch,
    )?;
    let x_claim_fwd = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_claim = verify_batch_two_ext(
        ns + nm, &x_claim_bwd.point, x_claim_bwd.value, &x_claim_fwd.point, x_claim_fwd.value, transcript, &proof.x_batch,
    )?;

    Some(MlpBlockBwdClaims { grad_out: grad_out_claim, x: x_claim })
}

// ===========================================================================
// PROVEN MLP-BLOCK SGD STEP (reduced form).
//
// The training analogue of the argmax==12366 / linear proven-step milestone,
// for the whole SwiGLU MLP block. Given the SGD-updated weights Wgate'/Wup'/
// Wdown' (as EvalClaims from downstream) and the committed block output-gradient
// grad_out, prove they are the correct SGD update on the committed block input x
// and weights Wgate/Wup/Wdown:
//   normed = RMSNorm(x); gate = normed·Wgate; up = normed·Wup;
//   silu = SiLU(gate); h = silu⊙up; out = h·Wdown            (forward)
//   grad_h = grad_out·Wdownᵀ; grad_silu = grad_h⊙up; grad_up = grad_h⊙silu;
//   grad_gate = grad_silu⊙silu'(gate)                        (backward acts)
//   grad_Wdown = hᵀ·grad_out; grad_Wgate = normedᵀ·grad_gate;
//   grad_Wup = normedᵀ·grad_up                               (weight grads)
//   W' = W − lr·grad_W                                       (SGD)
//
// REDUCED form (no grad_x): we drive from the three W'-claims + grad_out, NOT
// from a block grad_x. Each grad_W-claim splits off its SGD point, then its
// weight-gradient matmul yields SINGLE claims on grad_gate/grad_up/h/normed —
// so the grad_gate/grad_up "diamonds" of the full grad_x backward never form.
// The activation claims (gate/silu/up/normed) then close through the FORWARD
// reductions down to x + the committed weights, exactly like the block backward.
//
// Claim flow (argument order; claims flow OUTPUT→INPUT):
//   1. SGD splits (down/gate/up): W'-claim → W-anchor + grad_W-claim.
//   2. weight-grad matmuls (both operands virtual):
//        grad_Wdown = hᵀ·grad_out       → h #1        + grad_out #1
//        grad_Wgate = normedᵀ·grad_gate → normed #1   + grad_gate
//        grad_Wup   = normedᵀ·grad_up   → normed #2   + grad_up
//   3. d-SiLU:      grad_gate           → grad_silu   + gate #1
//   4. d-hadamard:  (grad_silu,grad_up) → grad_h      + silu #1 + up #1
//   5. grad_h = grad_out·Wdownᵀ (opens Wdown) → grad_out #2
//   FORWARD closure:
//   6. h = silu⊙up               → silu #2 + up #2
//   7. batch silu #1,#2; silu=SiLU(gate) lookup → gate #2
//   8. batch gate #1,#2; gate=normed·Wgate (opens Wgate) → normed #3
//   9. batch up #1,#2;   up=normed·Wup (opens Wup)       → normed #4
//   10. batch normed #1..#4; RMSNorm → x anchor
//   11. batch grad_out #1,#2 → grad_out anchor
// Opens x + grad_out + Wgate/Wup/Wdown (each weight twice: SGD point + forward
// matmul). The block-training analogue: the step is correct iff all 5 anchors
// open against their commitments. Clean arithmetic (fp8/bf16 cast VJPs skipped).
// ===========================================================================

/// Prover-side witness for the MLP-block SGD step: forward activations + the
/// backward gradients (activation + weight) computed exactly in the field.
pub struct MlpBlockSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],              // S×dm (residual / RMSNorm input)
    pub x_real: &'a [f64],       // S×dm
    pub normed: &'a Matrix<B>,   // S×dm
    pub normed_t: &'a Matrix<B>, // dm×S (for the weight-grad matmuls)
    pub gate_field: &'a [B],     // S×dff
    pub silu: &'a Matrix<B>,     // S×dff
    pub silu_prime: &'a Matrix<B>, // S×dff
    pub up: &'a Matrix<B>,       // S×dff
    pub h: &'a Matrix<B>,        // S×dff (= silu⊙up)
    pub h_t: &'a Matrix<B>,      // dff×S (for grad_Wdown)
    pub grad_out: &'a Matrix<B>, // S×dm (committed block output gradient)
    pub grad_h: &'a Matrix<B>,   // S×dff
    pub grad_silu: &'a Matrix<B>, // S×dff
    pub grad_up: &'a Matrix<B>,  // S×dff
    pub grad_gate: &'a Matrix<B>, // S×dff
    pub grad_w_gate: &'a [B],    // dm×dff
    pub grad_w_up: &'a [B],      // dm×dff
    pub grad_w_down: &'a [B],    // dff×dm
    pub w: &'a BwdWeights<'a>,
    pub silu_table: &'a Table<B>,  // gate → silu(gate)
    pub table_deriv: &'a Table<B>, // gate → silu'(gate)
}

pub struct MlpBlockSgdProofExt {
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub bwd_down: BackwardMatmulProofExt, // grad_Wdown = hᵀ·grad_out
    pub bwd_gate: BackwardMatmulProofExt, // grad_Wgate = normedᵀ·grad_gate
    pub bwd_up: BackwardMatmulProofExt,   // grad_Wup   = normedᵀ·grad_up
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_grad_h: ChainedMatmulExtProof, // grad_h = grad_out·Wdownᵀ (opens Wdown)
    pub h_had: ChainedHadamardProofExt,   // h = silu⊙up
    pub silu_batch: BatchTwoProofExt,
    pub silu_lookup: ChainedLookupProof,  // silu = SiLU(gate)
    pub gate_batch: BatchTwoProofExt,
    pub mm_gate_fwd: ChainedMatmulExtProof, // gate = normed·Wgate (opens Wgate)
    pub up_batch: BatchTwoProofExt,
    pub mm_up_fwd: ChainedMatmulExtProof,   // up = normed·Wup (opens Wup)
    pub normed_batch: BatchTwoProofExt,     // batch of 4 normed claims
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub grad_out_batch: BatchTwoProofExt,
}

/// The five anchors the step discharges to; the SGD step is correct iff all open
/// against their commitments (x, grad_out, Wgate, Wup, Wdown).
pub struct MlpBlockSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub w_gate: EvalClaim<E>,
    pub w_up: EvalClaim<E>,
    pub w_down: EvalClaim<E>,
}

/// Prover: reduce the three W'-claims (+ committed grad_out) to the committed x,
/// grad_out, and Wgate/Wup/Wdown anchors.
pub fn prove_mlp_block_sgd_step_ext(
    pcs: &LigeroPcs,
    wit: &MlpBlockSgdWitness<'_>,
    wgate_prime_claim: &EvalClaim<E>,
    wup_prime_claim: &EvalClaim<E>,
    wdown_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpBlockSgdClaims, MlpBlockSgdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);

    // 1. SGD splits → W-anchors + grad_W-claims.
    let (w_down_claim, grad_wdown_claim, sgd_down) =
        prove_sgd_update_ext(wit.grad_w_down, wit.lr, wdown_prime_claim, transcript);
    let (w_gate_claim, grad_wgate_claim, sgd_gate) =
        prove_sgd_update_ext(wit.grad_w_gate, wit.lr, wgate_prime_claim, transcript);
    let (w_up_claim, grad_wup_claim, sgd_up) =
        prove_sgd_update_ext(wit.grad_w_up, wit.lr, wup_prime_claim, transcript);

    // 2. weight-gradient matmuls (both operands virtual).
    let (h_claim, grad_out_claim_1, bwd_down) =
        prove_backward_matmul_ext(wit.h_t, wit.grad_out, ns, &grad_wdown_claim, transcript);
    let (normed_claim_1, grad_gate_claim, bwd_gate) =
        prove_backward_matmul_ext(wit.normed_t, wit.grad_gate, ns, &grad_wgate_claim, transcript);
    let (normed_claim_2, grad_up_claim, bwd_up) =
        prove_backward_matmul_ext(wit.normed_t, wit.grad_up, ns, &grad_wup_claim, transcript);

    // 3. d-SiLU: grad_gate → grad_silu + gate #1.
    let (grad_silu_claim, gate_claim_1, dsilu) = prove_dsilu_ext(
        wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, ns + nf, &grad_gate_claim, transcript,
    );
    // 4. d-hadamard: (grad_silu, grad_up) → grad_h + silu #1 + up #1.
    let (grad_h_claim, silu_claim_1, up_claim_1, dmul) =
        prove_dmul_ext(wit.grad_h, wit.silu, wit.up, &grad_silu_claim, &grad_up_claim, transcript);
    // 5. grad_h = grad_out·Wdownᵀ (opens Wdown) → grad_out #2.
    let (grad_out_claim_2, mm_grad_h) =
        prove_backward_input_matmul_ext(pcs, wit.grad_out, wit.w.w_down, wit.w.wdown_prover, &grad_h_claim, transcript);

    // ---- forward closure ----
    // 6. h = silu ⊙ up → silu #2 + up #2.
    let (silu_claim_2, up_claim_2, h_had) = crate::hadamard::prove_chained_ext(wit.silu, wit.up, &h_claim, transcript);
    // 7. batch silu #1,#2; silu = SiLU(gate) → gate #2.
    let (silu_claim, silu_batch) = prove_batch_two_ext(
        &wit.silu.evals, ns + nf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value,
        transcript,
    );
    let (gate_claim_2, silu_lookup) =
        prove_lookup_chained_ext(wit.gate_field, ns + nf, wit.silu_table, &silu_claim, transcript);
    // 8. batch gate #1,#2; gate = normed·Wgate (opens Wgate) → normed #3.
    let (gate_claim, gate_batch) = prove_batch_two_ext(
        wit.gate_field, ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value,
        transcript,
    );
    let (normed_claim_3, mm_gate_fwd) =
        prove_chained_matmul_ext(pcs, wit.normed, wit.w.w_gate, wit.w.wgate_prover, &gate_claim, transcript);
    // 9. batch up #1,#2; up = normed·Wup (opens Wup) → normed #4.
    let (up_claim, up_batch) = prove_batch_two_ext(
        &wit.up.evals, ns + nf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript,
    );
    let (normed_claim_4, mm_up_fwd) =
        prove_chained_matmul_ext(pcs, wit.normed, wit.w.w_up, wit.w.wup_prover, &up_claim, transcript);
    // 10. batch normed #1..#4; RMSNorm forward → x anchor.
    let (normed_claim, normed_batch) = prove_batch_n_ext(
        &wit.normed.evals, ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4], transcript,
    );
    let (x_claim, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);
    // 11. batch grad_out #1,#2 → grad_out anchor.
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &wit.grad_out.evals, ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point,
        grad_out_claim_2.value, transcript,
    );

    (
        MlpBlockSgdClaims {
            x: x_claim, grad_out: grad_out_claim, w_gate: w_gate_claim, w_up: w_up_claim, w_down: w_down_claim,
        },
        MlpBlockSgdProofExt {
            sgd_down, sgd_gate, sgd_up, bwd_down, bwd_gate, bwd_up, dsilu, dmul, mm_grad_h, h_had, silu_batch,
            silu_lookup, gate_batch, mm_gate_fwd, up_batch, mm_up_fwd, normed_batch, fwd_rmsnorm, grad_out_batch,
        },
    )
}

/// Verifier inputs (public) for the MLP-block SGD step.
pub struct MlpBlockSgdVerify<'a> {
    pub weights: &'a BwdVerifyWeights<'a>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    /// A5 (PUBLIC statement parameters, never proof data): the frac at which the
    /// gate buffer's field elements decode — the `normed` frac plus the forward
    /// weight's — and the frac the activation tables are written at. Together
    /// they name the pointwise map `silu_table` / `table_deriv` must implement;
    /// see [`clean_silu_spec`].
    pub gate_frac: u32,
    pub act_out_frac: u32,
    pub rms: RmsNormParams,
    pub lr: B,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_block_sgd_step_ext`.
pub fn verify_mlp_block_sgd_step_ext(
    pcs: &LigeroPcs,
    p: &MlpBlockSgdVerify<'_>,
    wgate_prime_claim: &EvalClaim<E>,
    wup_prime_claim: &EvalClaim<E>,
    wdown_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpBlockSgdProofExt,
) -> Option<MlpBlockSgdClaims> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: bind the two PROOF-SUPPLIED activation tables to their public specs
    // before any claim is trusted. Challenge-free, so the transcript is
    // unchanged and no prover-side change is needed.
    let silu_spec = clean_silu_spec(p.gate_frac, p.act_out_frac);
    let silu_prime_spec = clean_silu_prime_spec(p.gate_frac, p.act_out_frac);
    bind_activation_tables(p.silu_table, p.table_deriv, &silu_prime_spec)?;

    let (w_down_claim, grad_wdown_claim) = verify_sgd_update_ext(p.lr, wdown_prime_claim, transcript, &proof.sgd_down);
    let (w_gate_claim, grad_wgate_claim) = verify_sgd_update_ext(p.lr, wgate_prime_claim, transcript, &proof.sgd_gate);
    let (w_up_claim, grad_wup_claim) = verify_sgd_update_ext(p.lr, wup_prime_claim, transcript, &proof.sgd_up);

    // grad_Wdown = hᵀ·grad_out: model=dff, contract=S, vocab=dm.
    let (h_claim, grad_out_claim_1) =
        verify_backward_matmul_ext(nf, ns, nm, &grad_wdown_claim, transcript, &proof.bwd_down)?;
    // grad_Wgate/grad_Wup = normedᵀ·grad_{gate,up}: model=dm, contract=S, vocab=dff.
    let (normed_claim_1, grad_gate_claim) =
        verify_backward_matmul_ext(nm, ns, nf, &grad_wgate_claim, transcript, &proof.bwd_gate)?;
    let (normed_claim_2, grad_up_claim) =
        verify_backward_matmul_ext(nm, ns, nf, &grad_wup_claim, transcript, &proof.bwd_up)?;

    let (grad_silu_claim, gate_claim_1) =
        verify_dsilu_ext(ns + nf, p.table_deriv, &silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_h_claim, silu_claim_1, up_claim_1) =
        verify_dmul_ext(ns + nf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    // grad_h = grad_out·Wdownᵀ (opens Wdown): grad_out cols=dm, Wdown rows=dff.
    let grad_out_claim_2 =
        verify_backward_input_matmul_ext(pcs, ns, nm, nf, p.weights.wdown_c, &grad_h_claim, transcript, &proof.mm_grad_h)?;

    let (silu_claim_2, up_claim_2) = crate::hadamard::verify_chained_ext(&h_claim, ns + nf, transcript, &proof.h_had).ok()?;
    let silu_claim = verify_batch_two_ext(
        ns + nf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript,
        &proof.silu_batch,
    )?;
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, ns + nf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(
        ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript,
        &proof.gate_batch,
    )?;
    let normed_claim_3 =
        verify_chained_matmul_ext(pcs, ns, nm, nf, p.weights.wgate_c, &gate_claim, transcript, &proof.mm_gate_fwd)?;
    let up_claim = verify_batch_two_ext(
        ns + nf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript, &proof.up_batch,
    )?;
    let normed_claim_4 =
        verify_chained_matmul_ext(pcs, ns, nm, nf, p.weights.wup_c, &up_claim, transcript, &proof.mm_up_fwd)?;
    let normed_claim = verify_batch_n_ext(
        ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4], transcript, &proof.normed_batch,
    )?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;
    let grad_out_claim = verify_batch_two_ext(
        ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point, grad_out_claim_2.value,
        transcript, &proof.grad_out_batch,
    )?;

    Some(MlpBlockSgdClaims {
        x: x_claim, grad_out: grad_out_claim, w_gate: w_gate_claim, w_up: w_up_claim, w_down: w_down_claim,
    })
}

/// Transpose a matrix-claim by reordering the point (MLE_{Mᵀ}(r_b,r_a)=MLE_M(r_a,r_b)).
/// `n_lo` = # low (col) vars of the ORIGINAL claim's point.
fn transpose_claim(c: &EvalClaim<E>, n_lo: usize) -> EvalClaim<E> {
    let (lo, hi) = c.point.split_at(n_lo);
    EvalClaim { point: hi.iter().chain(lo).copied().collect(), value: c.value }
}

// ===========================================================================
// MLP-BLOCK SGD STEP with fp32 MASTER WEIGHTS (weight-only quant). The
// underflow-safe MLP training step: each weight lives as a fine-grid MASTER
// `W_m` (committed); the forward uses `W_fp8 = fp8(W_m)` as a VIRTUAL operand (a
// both-virtual matmul, so `W_fp8` is NOT committed) tied to the master by a
// rounding cast; the update `W_m' = W_m − lr·grad_W` is EXACT on the fine grid.
// Clean activations (weight-only quantization), so the weight-grads carry no
// operand scale. Opens ONLY x + grad_out + the three masters (fully commit-
// nothing weight side). Same reduced-form spine as `prove_mlp_block_sgd_step_ext`
// with the forward/grad_h matmuls made virtual + a cast/batch tie per weight.
// ===========================================================================

/// fp8 forward weights (virtual) + committed fine-grid masters. `*_fp8_mat` are
/// the fp8 field matrices for the virtual matmuls; `*_fp8` the same values as
/// `Fp8` for the rounding cast; `master_*` the committed master field values (same
/// row-major layout as the weight); `wdown_t_mat` = Wdownᵀ (dm×dff) for grad_h.
pub struct MlpMasterWeights<'a> {
    pub wgate_fp8_mat: &'a Matrix<B>,
    pub wgate_fp8: &'a [Fp8],
    pub master_gate: &'a [B],
    pub wup_fp8_mat: &'a Matrix<B>,
    pub wup_fp8: &'a [Fp8],
    pub master_up: &'a [B],
    pub wdown_fp8: &'a [Fp8],
    pub master_down: &'a [B],
    pub wdown_t_mat: &'a Matrix<B>, // Wdownᵀ (dm×dff)
    pub master_frac: u32,
}

pub struct MlpBlockMasterSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub normed: &'a Matrix<B>,
    pub normed_t: &'a Matrix<B>,
    pub gate_field: &'a [B],
    pub silu: &'a Matrix<B>,
    pub silu_prime: &'a Matrix<B>,
    pub up: &'a Matrix<B>,
    pub h: &'a Matrix<B>,
    pub h_t: &'a Matrix<B>,
    pub grad_out: &'a Matrix<B>,
    pub grad_h: &'a Matrix<B>,
    pub grad_silu: &'a Matrix<B>,
    pub grad_up: &'a Matrix<B>,
    pub grad_gate: &'a Matrix<B>,
    pub grad_w_gate: &'a [B],
    pub grad_w_up: &'a [B],
    pub grad_w_down: &'a [B],
    pub w: &'a MlpMasterWeights<'a>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
}

pub struct MlpBlockMasterSgdProofExt {
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub bwd_down: BackwardMatmulProofExt,
    pub bwd_gate: BackwardMatmulProofExt,
    pub bwd_up: BackwardMatmulProofExt,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_grad_h: MatmulVirtualProofExt, // grad_h = grad_out·Wdownᵀ (virtual)
    pub h_had: ChainedHadamardProofExt,
    pub silu_batch: BatchTwoProofExt,
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub mm_gate_fwd: MatmulVirtualProofExt, // gate = normed·Wgate (virtual)
    pub up_batch: BatchTwoProofExt,
    pub mm_up_fwd: MatmulVirtualProofExt, // up = normed·Wup (virtual)
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    // master ties (fp8 weight → master, then batch with the SGD master claim).
    pub cast_gate: CastProof<B, Fp8>,
    pub cast_up: CastProof<B, Fp8>,
    pub cast_down: CastProof<B, Fp8>,
    pub master_batch_gate: BatchTwoProofExt,
    pub master_batch_up: BatchTwoProofExt,
    pub master_batch_down: BatchTwoProofExt,
}

pub struct MlpBlockMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub master_gate: EvalClaim<E>,
    pub master_up: EvalClaim<E>,
    pub master_down: EvalClaim<E>,
}

/// Prover: reduce the three master `W_m'` claims (+ committed grad_out) to the x,
/// grad_out, and Wgate/Wup/Wdown MASTER anchors.
pub fn prove_mlp_block_master_sgd_step_ext(
    wit: &MlpBlockMasterSgdWitness<'_>,
    wgate_prime_claim: &EvalClaim<E>,
    wup_prime_claim: &EvalClaim<E>,
    wdown_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpBlockMasterSgdClaims, MlpBlockMasterSgdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let mf = wit.w.master_frac;

    // 1. SGD splits (on masters) → master #2 + grad_W.
    let (master_down_2, grad_wdown_claim, sgd_down) = prove_sgd_update_ext(wit.grad_w_down, wit.lr, wdown_prime_claim, transcript);
    let (master_gate_2, grad_wgate_claim, sgd_gate) = prove_sgd_update_ext(wit.grad_w_gate, wit.lr, wgate_prime_claim, transcript);
    let (master_up_2, grad_wup_claim, sgd_up) = prove_sgd_update_ext(wit.grad_w_up, wit.lr, wup_prime_claim, transcript);

    // 2. weight-gradient matmuls (both operands virtual).
    let (h_claim, grad_out_claim_1, bwd_down) = prove_backward_matmul_ext(wit.h_t, wit.grad_out, ns, &grad_wdown_claim, transcript);
    let (normed_claim_1, grad_gate_claim, bwd_gate) = prove_backward_matmul_ext(wit.normed_t, wit.grad_gate, ns, &grad_wgate_claim, transcript);
    let (normed_claim_2, grad_up_claim, bwd_up) = prove_backward_matmul_ext(wit.normed_t, wit.grad_up, ns, &grad_wup_claim, transcript);

    // 3. d-SiLU + 4. d-hadamard.
    let (grad_silu_claim, gate_claim_1, dsilu) = prove_dsilu_ext(
        wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, ns + nf, &grad_gate_claim, transcript,
    );
    let (grad_h_claim, silu_claim_1, up_claim_1, dmul) =
        prove_dmul_ext(wit.grad_h, wit.silu, wit.up, &grad_silu_claim, &grad_up_claim, transcript);
    // 5. grad_h = grad_out·Wdownᵀ (VIRTUAL) → grad_out #2 + Wdown_fp8.
    let (grad_out_claim_2, wdown_t_claim, mm_grad_h) =
        prove_matmul_virtual_ext(wit.grad_out, wit.w.wdown_t_mat, &grad_h_claim, transcript);
    let wdown_fp8_claim = transpose_claim(&wdown_t_claim, nf);

    // FORWARD closure.
    let (silu_claim_2, up_claim_2, h_had) = crate::hadamard::prove_chained_ext(wit.silu, wit.up, &h_claim, transcript);
    let (silu_claim, silu_batch) = prove_batch_two_ext(
        &wit.silu.evals, ns + nf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript,
    );
    let (gate_claim_2, silu_lookup) = prove_lookup_chained_ext(wit.gate_field, ns + nf, wit.silu_table, &silu_claim, transcript);
    let (gate_claim, gate_batch) = prove_batch_two_ext(
        wit.gate_field, ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript,
    );
    // gate = normed·Wgate (VIRTUAL) → normed #3 + Wgate_fp8.
    let (normed_claim_3, wgate_fp8_claim, mm_gate_fwd) =
        prove_matmul_virtual_ext(wit.normed, wit.w.wgate_fp8_mat, &gate_claim, transcript);
    let (up_claim, up_batch) = prove_batch_two_ext(
        &wit.up.evals, ns + nf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript,
    );
    // up = normed·Wup (VIRTUAL) → normed #4 + Wup_fp8.
    let (normed_claim_4, wup_fp8_claim, mm_up_fwd) =
        prove_matmul_virtual_ext(wit.normed, wit.w.wup_fp8_mat, &up_claim, transcript);
    let (normed_claim, normed_batch) = prove_batch_n_ext(
        &wit.normed.evals, ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4], transcript,
    );
    let (x_claim, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &wit.grad_out.evals, ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point,
        grad_out_claim_2.value, transcript,
    );

    // Master ties: W_fp8 = fp8(W_m) → master #1; batch with the SGD master #2.
    let (master_gate_1, cast_gate) = prove_chained_ext::<Fp8>(wit.w.master_gate, wit.w.wgate_fp8, nm + nf, mf, &wgate_fp8_claim, transcript);
    let (master_gate, master_batch_gate) = prove_batch_two_ext(
        wit.w.master_gate, nm + nf, &master_gate_1.point, master_gate_1.value, &master_gate_2.point, master_gate_2.value, transcript,
    );
    let (master_up_1, cast_up) = prove_chained_ext::<Fp8>(wit.w.master_up, wit.w.wup_fp8, nm + nf, mf, &wup_fp8_claim, transcript);
    let (master_up, master_batch_up) = prove_batch_two_ext(
        wit.w.master_up, nm + nf, &master_up_1.point, master_up_1.value, &master_up_2.point, master_up_2.value, transcript,
    );
    let (master_down_1, cast_down) = prove_chained_ext::<Fp8>(wit.w.master_down, wit.w.wdown_fp8, nm + nf, mf, &wdown_fp8_claim, transcript);
    let (master_down, master_batch_down) = prove_batch_two_ext(
        wit.w.master_down, nm + nf, &master_down_1.point, master_down_1.value, &master_down_2.point, master_down_2.value, transcript,
    );

    (
        MlpBlockMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, master_gate, master_up, master_down },
        MlpBlockMasterSgdProofExt {
            sgd_down, sgd_gate, sgd_up, bwd_down, bwd_gate, bwd_up, dsilu, dmul, mm_grad_h, h_had, silu_batch,
            silu_lookup, gate_batch, mm_gate_fwd, up_batch, mm_up_fwd, normed_batch, fwd_rmsnorm, grad_out_batch,
            cast_gate, cast_up, cast_down, master_batch_gate, master_batch_up, master_batch_down,
        },
    )
}

/// Verifier inputs (public) for the master MLP-block SGD step.
pub struct MlpBlockMasterSgdVerify<'a> {
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    /// A5 (PUBLIC statement parameters, never proof data): the frac at which the
    /// gate buffer's field elements decode — the `normed` frac plus the forward
    /// weight's — and the frac the activation tables are written at. Together
    /// they name the pointwise map `silu_table` / `table_deriv` must implement;
    /// see [`clean_silu_spec`].
    pub gate_frac: u32,
    pub act_out_frac: u32,
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_block_master_sgd_step_ext`.
pub fn verify_mlp_block_master_sgd_step_ext(
    p: &MlpBlockMasterSgdVerify<'_>,
    wgate_prime_claim: &EvalClaim<E>,
    wup_prime_claim: &EvalClaim<E>,
    wdown_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpBlockMasterSgdProofExt,
) -> Option<MlpBlockMasterSgdClaims> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: bind the two PROOF-SUPPLIED activation tables to their public specs
    // before any claim is trusted. Challenge-free, so the transcript is
    // unchanged and no prover-side change is needed.
    let silu_spec = clean_silu_spec(p.gate_frac, p.act_out_frac);
    let silu_prime_spec = clean_silu_prime_spec(p.gate_frac, p.act_out_frac);
    bind_activation_tables(p.silu_table, p.table_deriv, &silu_prime_spec)?;
    let mf = p.master_frac;

    let (master_down_2, grad_wdown_claim) = verify_sgd_update_ext(p.lr, wdown_prime_claim, transcript, &proof.sgd_down);
    let (master_gate_2, grad_wgate_claim) = verify_sgd_update_ext(p.lr, wgate_prime_claim, transcript, &proof.sgd_gate);
    let (master_up_2, grad_wup_claim) = verify_sgd_update_ext(p.lr, wup_prime_claim, transcript, &proof.sgd_up);

    let (h_claim, grad_out_claim_1) = verify_backward_matmul_ext(nf, ns, nm, &grad_wdown_claim, transcript, &proof.bwd_down)?;
    let (normed_claim_1, grad_gate_claim) = verify_backward_matmul_ext(nm, ns, nf, &grad_wgate_claim, transcript, &proof.bwd_gate)?;
    let (normed_claim_2, grad_up_claim) = verify_backward_matmul_ext(nm, ns, nf, &grad_wup_claim, transcript, &proof.bwd_up)?;

    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(ns + nf, p.table_deriv, &silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_h_claim, silu_claim_1, up_claim_1) = verify_dmul_ext(ns + nf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    // grad_h = grad_out·Wdownᵀ (virtual): a=grad_out (S rows, dm contract), b=Wdownᵀ (dm rows, dff cols).
    let (grad_out_claim_2, wdown_t_claim) = verify_matmul_virtual_ext(ns, nm, nf, &grad_h_claim, transcript, &proof.mm_grad_h)?;
    let wdown_fp8_claim = transpose_claim(&wdown_t_claim, nf);

    let (silu_claim_2, up_claim_2) = crate::hadamard::verify_chained_ext(&h_claim, ns + nf, transcript, &proof.h_had).ok()?;
    let silu_claim = verify_batch_two_ext(
        ns + nf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript, &proof.silu_batch,
    )?;
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, ns + nf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(
        ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript, &proof.gate_batch,
    )?;
    let (normed_claim_3, wgate_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nf, &gate_claim, transcript, &proof.mm_gate_fwd)?;
    let up_claim = verify_batch_two_ext(
        ns + nf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript, &proof.up_batch,
    )?;
    let (normed_claim_4, wup_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nf, &up_claim, transcript, &proof.mm_up_fwd)?;
    let normed_claim = verify_batch_n_ext(
        ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4], transcript, &proof.normed_batch,
    )?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;
    let grad_out_claim = verify_batch_two_ext(
        ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point, grad_out_claim_2.value,
        transcript, &proof.grad_out_batch,
    )?;

    let master_gate_1 = verify_chained_ext::<Fp8>(&wgate_fp8_claim, nm + nf, mf, transcript, &proof.cast_gate).ok()?;
    let master_gate = verify_batch_two_ext(
        nm + nf, &master_gate_1.point, master_gate_1.value, &master_gate_2.point, master_gate_2.value, transcript, &proof.master_batch_gate,
    )?;
    let master_up_1 = verify_chained_ext::<Fp8>(&wup_fp8_claim, nm + nf, mf, transcript, &proof.cast_up).ok()?;
    let master_up = verify_batch_two_ext(
        nm + nf, &master_up_1.point, master_up_1.value, &master_up_2.point, master_up_2.value, transcript, &proof.master_batch_up,
    )?;
    let master_down_1 = verify_chained_ext::<Fp8>(&wdown_fp8_claim, nm + nf, mf, transcript, &proof.cast_down).ok()?;
    let master_down = verify_batch_two_ext(
        nm + nf, &master_down_1.point, master_down_1.value, &master_down_2.point, master_down_2.value, transcript, &proof.master_batch_down,
    )?;

    Some(MlpBlockMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, master_gate, master_up, master_down })
}

// ===========================================================================
// FAITHFUL master-weight MLP-block SGD step (task #1). The full-fidelity analogue
// of the CLEAN `prove_mlp_block_master_sgd_step_ext`: the SwiGLU block now carries
// the real `stark::mlp::faithful_ext` casts — fp8 operand `n2_op = fp8(n2)`, bf16
// gate/up outputs, `prod_op = fp8(bf16(silu⊙up))`, bf16 `M` — with fp32 masters
// and weight-only quant. Drives from Wgate'/Wup'/Wdown' + committed grad_out
// (= grad w.r.t. M); reduces to x2 + grad_out + the three masters (commit-nothing
// weight side). The gradient diamond is the clean one (STE through the casts); the
// FORWARD CLOSURE inserts the faithful cast chain (mirroring
// `prove_mlp_spine_mixed_ext`, but with VIRTUAL weight matmuls for the masters).
// ===========================================================================

use crate::goldilocks::lift;
/// wide frac of an fp8 matmul — [`crate::attention::fp8_wide_frac`].
fn wide_frac(s_a: i32, s_w: i32) -> u32 {
    crate::attention::fp8_wide_frac(s_a, s_w)
}
/// Undo a forward `2^-(s_a+s_w)` unscale on an extension claim.
fn unscale2(c: EvalClaim<E>, s_a: i32, s_w: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(crate::wide::pow2::<B>(s_a + s_w)), point: c.point }
}

/// Per-weight committed fine-grid masters + fp8 (= fp8(master)) forward operands.
pub struct MlpFaithfulMasterWeights<'a> {
    pub wgate_fp8_mat: &'a Matrix<B>, // dm×dff
    pub wgate_fp8: &'a [Fp8],
    pub master_gate: &'a [B],
    pub s_gate: i32,
    pub wup_fp8_mat: &'a Matrix<B>, // dm×dff
    pub wup_fp8: &'a [Fp8],
    pub master_up: &'a [B],
    pub s_up: i32,
    pub wdown_fp8: &'a [Fp8], // dff×dm
    pub master_down: &'a [B],
    pub wdown_t_mat: &'a Matrix<B>, // Wdownᵀ (dm×dff)
    pub s_down: i32,
    pub master_frac: u32,
}

pub struct MlpFaithfulMasterSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms2: RmsNormParams,
    pub lr: B,
    pub s_a_n2: i32,
    pub s_a_prod: i32,
    pub frac_wide: u32,
    pub prod_frac: u32,
    pub x2: &'a [B],
    pub x2_real: &'a [f64],
    pub n2_wide: &'a [B],
    pub n2_bf16: &'a [Bf16],
    pub n2_op_fp8: &'a [Fp8],
    pub n2_op_mat: &'a Matrix<B>,
    pub n2_op_t: &'a Matrix<B>, // dm×S
    pub gate_wide: &'a [B],
    pub g_bf16: &'a [Bf16],
    pub gate_field: &'a [B],
    pub up_wide: &'a [B],
    pub u_bf16: &'a [Bf16],
    pub silu: &'a Matrix<B>,
    pub up_mat: &'a Matrix<B>,
    pub silu_prime: &'a Matrix<B>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub prod: &'a Matrix<B>,
    pub p_bf16: &'a [Bf16],
    pub prod_op_fp8: &'a [Fp8],
    pub prod_op_t: &'a Matrix<B>, // dff×S
    pub grad_out: &'a Matrix<B>,  // grad w.r.t. M (S×dm)
    pub grad_gate: &'a Matrix<B>, // S×dff
    pub grad_up: &'a Matrix<B>,   // S×dff
    pub grad_silu: &'a Matrix<B>, // S×dff
    pub grad_h: &'a Matrix<B>,    // S×dff (= grad_prod)
    pub grad_w_gate: &'a [B],     // dm×dff
    pub grad_w_up: &'a [B],       // dm×dff
    pub grad_w_down: &'a [B],     // dff×dm
}

pub struct MlpFaithfulMasterSgdProofExt {
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub bwd_down: BackwardMatmulProofExt,
    pub bwd_gate: BackwardMatmulProofExt,
    pub bwd_up: BackwardMatmulProofExt,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_grad_h: MatmulVirtualProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    // forward closure (faithful casts + virtual weights)
    pub prod_operand: RescaleProof<B, Bf16, Fp8>, // prod_op = fp8(prod8)
    pub prod_cast: CastProof<B, Bf16>,            // prod8 = bf16(prod)
    pub h_had: ChainedHadamardProofExt,           // prod = silu⊙up
    pub silu_batch: BatchTwoProofExt,
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub gate_cast: CastProof<B, Bf16>, // g = bf16(gate_wide)
    pub mm_gate_fwd: MatmulVirtualProofExt,
    pub up_batch: BatchTwoProofExt,
    pub up_cast: CastProof<B, Bf16>, // u = bf16(up_wide)
    pub mm_up_fwd: MatmulVirtualProofExt,
    pub n2_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>, // n2_op = fp8(n2)
    pub n2_cast: CastProof<B, Bf16>,         // n2 = bf16(n2_wide)
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    // master ties
    pub cast_gate: CastProof<B, Fp8>,
    pub cast_up: CastProof<B, Fp8>,
    pub cast_down: CastProof<B, Fp8>,
    pub master_batch_gate: BatchTwoProofExt,
    pub master_batch_up: BatchTwoProofExt,
    pub master_batch_down: BatchTwoProofExt,
}

pub struct MlpFaithfulMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub master_gate: EvalClaim<E>,
    pub master_up: EvalClaim<E>,
    pub master_down: EvalClaim<E>,
}

/// Prover for the faithful master-weight MLP-block SGD step.
pub fn prove_mlp_faithful_master_sgd_step_ext(
    wit: &MlpFaithfulMasterSgdWitness<'_>,
    mw: &MlpFaithfulMasterWeights<'_>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpFaithfulMasterSgdClaims, MlpFaithfulMasterSgdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let (sm, sf) = (ns + nm, ns + nf);
    let mf = mw.master_frac;

    // 1. SGD splits.
    let (master_down_2, gwd, sgd_down) = prove_sgd_update_ext(wit.grad_w_down, wit.lr, wdown_prime, transcript);
    let (master_gate_2, gwg, sgd_gate) = prove_sgd_update_ext(wit.grad_w_gate, wit.lr, wgate_prime, transcript);
    let (master_up_2, gwu, sgd_up) = prove_sgd_update_ext(wit.grad_w_up, wit.lr, wup_prime, transcript);

    // 2. weight-gradient matmuls (both virtual). Operands: prod_op (down), n2_op (gate/up).
    // The three weight-grad witnesses carry their operand's `2^-s_a`; the matmul
    // argument proves the CODE product, so each claim is scaled back up here.
    let un = |c: &EvalClaim<E>, s_a: i32| crate::stark::train::ext::operand_unscaled_claim(c, s_a);
    let (prod_op_1, grad_out_1, bwd_down) = prove_backward_matmul_ext(wit.prod_op_t, wit.grad_out, ns, &un(&gwd, wit.s_a_prod), transcript);
    let (n2_op_1, grad_gate_claim, bwd_gate) = prove_backward_matmul_ext(wit.n2_op_t, wit.grad_gate, ns, &un(&gwg, wit.s_a_n2), transcript);
    let (n2_op_2, grad_up_claim, bwd_up) = prove_backward_matmul_ext(wit.n2_op_t, wit.grad_up, ns, &un(&gwu, wit.s_a_n2), transcript);

    // 3. d-SiLU + 4. d-hadamard (clean diamond, STE through the casts).
    let (grad_silu_claim, gate_claim_1, dsilu) = prove_dsilu_ext(
        wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, sf, &grad_gate_claim, transcript,
    );
    let (grad_h_claim, silu_claim_1, up_claim_1, dmul) =
        prove_dmul_ext(wit.grad_h, wit.silu, wit.up_mat, &grad_silu_claim, &grad_up_claim, transcript);
    // 5. grad_h = grad_out·Wdownᵀ (VIRTUAL) → grad_out #2 + Wdown_fp8.
    let (grad_out_2, wdown_t_claim, mm_grad_h) =
        prove_matmul_virtual_ext(wit.grad_out, mw.wdown_t_mat, &grad_h_claim, transcript);
    let wdown_fp8_claim = transpose_claim(&wdown_t_claim, nf);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &wit.grad_out.evals, sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript,
    );

    // 6. FORWARD closure. prod path: prod_op#1 → rescale → prod8 → bf16 → prod → silu⊙up.
    let (prod8_claim, prod_operand) = prove_rescale_chained_ext::<Bf16, Fp8>(
        wit.p_bf16, wit.s_a_prod, wit.prod_op_fp8, sf, &prod_op_1, transcript,
    );
    let (prod_claim, prod_cast) =
        prove_chained_ext::<Bf16>(&wit.prod.evals, wit.p_bf16, sf, wit.prod_frac, &prod8_claim, transcript);
    let (silu_claim_2, up_claim_2, h_had) = prove_hadamard_chained_ext(wit.silu, wit.up_mat, &prod_claim, transcript);
    // batch silu; silu = table[gate]; batch gate.
    let (silu_claim, silu_batch) = prove_batch_two_ext(
        &wit.silu.evals, sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript,
    );
    let (gate_claim_2, silu_lookup) = prove_lookup_chained_ext(wit.gate_field, sf, wit.silu_table, &silu_claim, transcript);
    let (gate_claim, gate_batch) = prove_batch_two_ext(
        wit.gate_field, sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript,
    );
    // gate = bf16(gate_wide); gate_wide = n2_op·Wgate·2^-(s_a_n2+s_gate) → VIRTUAL matmul.
    let gate_frac = wide_frac(wit.s_a_n2, mw.s_gate);
    let (gate_wide_claim, gate_cast) =
        prove_chained_ext::<Bf16>(wit.gate_wide, wit.g_bf16, sf, gate_frac, &gate_claim, transcript);
    let gate_p = unscale2(gate_wide_claim, wit.s_a_n2, mw.s_gate);
    let (n2_op_3, wgate_fp8_claim, mm_gate_fwd) =
        prove_matmul_virtual_ext(wit.n2_op_mat, mw.wgate_fp8_mat, &gate_p, transcript);
    // up = bf16(up_wide) → VIRTUAL matmul.
    let (up_claim, up_batch) = prove_batch_two_ext(
        &wit.up_mat.evals, sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript,
    );
    let up_frac = wide_frac(wit.s_a_n2, mw.s_up);
    let (up_wide_claim, up_cast) = prove_chained_ext::<Bf16>(wit.up_wide, wit.u_bf16, sf, up_frac, &up_claim, transcript);
    let up_p = unscale2(up_wide_claim, wit.s_a_n2, mw.s_up);
    let (n2_op_4, wup_fp8_claim, mm_up_fwd) =
        prove_matmul_virtual_ext(wit.n2_op_mat, mw.wup_fp8_mat, &up_p, transcript);

    // n2_op tail: batch → rescale → bf16 → rmsnorm → x2.
    let (n2_op_claim, n2_op_batch) =
        prove_batch_n_ext(&wit.n2_op_mat.evals, sm, &[n2_op_1, n2_op_2, n2_op_3, n2_op_4], transcript);
    let (n2_claim, rescale) =
        prove_rescale_chained_ext::<Bf16, Fp8>(wit.n2_bf16, wit.s_a_n2, wit.n2_op_fp8, sm, &n2_op_claim, transcript);
    let (wide_claim, n2_cast) =
        prove_chained_ext::<Bf16>(wit.n2_wide, wit.n2_bf16, sm, wit.frac_wide, &n2_claim, transcript);
    let (x_claim, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x2, wit.x2_real, &wit.rms2, ns, &wide_claim, transcript);

    // 7. master ties.
    let (master_gate_1, cast_gate) = prove_chained_ext::<Fp8>(mw.master_gate, mw.wgate_fp8, nm + nf, mf, &wgate_fp8_claim, transcript);
    let (master_gate, master_batch_gate) = prove_batch_two_ext(mw.master_gate, nm + nf, &master_gate_1.point, master_gate_1.value, &master_gate_2.point, master_gate_2.value, transcript);
    let (master_up_1, cast_up) = prove_chained_ext::<Fp8>(mw.master_up, mw.wup_fp8, nm + nf, mf, &wup_fp8_claim, transcript);
    let (master_up, master_batch_up) = prove_batch_two_ext(mw.master_up, nm + nf, &master_up_1.point, master_up_1.value, &master_up_2.point, master_up_2.value, transcript);
    let (master_down_1, cast_down) = prove_chained_ext::<Fp8>(mw.master_down, mw.wdown_fp8, nf + nm, mf, &wdown_fp8_claim, transcript);
    let (master_down, master_batch_down) = prove_batch_two_ext(mw.master_down, nf + nm, &master_down_1.point, master_down_1.value, &master_down_2.point, master_down_2.value, transcript);

    (
        MlpFaithfulMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, master_gate, master_up, master_down },
        MlpFaithfulMasterSgdProofExt {
            sgd_down, sgd_gate, sgd_up, bwd_down, bwd_gate, bwd_up, dsilu, dmul, mm_grad_h, grad_out_batch,
            prod_operand, prod_cast, h_had, silu_batch, silu_lookup, gate_batch, gate_cast, mm_gate_fwd, up_batch,
            up_cast, mm_up_fwd, n2_op_batch, rescale, n2_cast, fwd_rmsnorm, cast_gate, cast_up, cast_down,
            master_batch_gate, master_batch_up, master_batch_down,
        },
    )
}

/// Verifier public inputs for the faithful master MLP-block SGD step.
pub struct MlpFaithfulMasterSgdVerify<'a> {
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub rms2: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub s_a_n2: i32,
    pub s_a_prod: i32,
    pub s_gate: i32,
    pub s_up: i32,
    pub s_down: i32,
    pub frac_wide: u32,
    pub prod_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_faithful_master_sgd_step_ext`.
pub fn verify_mlp_faithful_master_sgd_step_ext(
    vp: &MlpFaithfulMasterSgdVerify<'_>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpFaithfulMasterSgdProofExt,
) -> Option<MlpFaithfulMasterSgdClaims> {
    let (ns, nm, nf) = (vp.n_s_vars, vp.n_model_vars, vp.n_ff_vars);
    // A5: on the faithful path both tables implement CONSTANT public specs (the
    // gate is a BF16 cast output). Challenge-free; transcript unchanged.
    let silu_spec = crate::stark::mlp::ext::faithful_silu_spec;
    bind_activation_tables(vp.silu_table, vp.table_deriv, &faithful_silu_prime_spec)?;
    let (sm, sf) = (ns + nm, ns + nf);
    let mf = vp.master_frac;

    let (master_down_2, gwd) = verify_sgd_update_ext(vp.lr, wdown_prime, transcript, &proof.sgd_down);
    let (master_gate_2, gwg) = verify_sgd_update_ext(vp.lr, wgate_prime, transcript, &proof.sgd_gate);
    let (master_up_2, gwu) = verify_sgd_update_ext(vp.lr, wup_prime, transcript, &proof.sgd_up);

    let un = |c: &EvalClaim<E>, s_a: i32| crate::stark::train::ext::operand_unscaled_claim(c, s_a);
    let (prod_op_1, grad_out_1) = verify_backward_matmul_ext(nf, ns, nm, &un(&gwd, vp.s_a_prod), transcript, &proof.bwd_down)?;
    let (n2_op_1, grad_gate_claim) = verify_backward_matmul_ext(nm, ns, nf, &un(&gwg, vp.s_a_n2), transcript, &proof.bwd_gate)?;
    let (n2_op_2, grad_up_claim) = verify_backward_matmul_ext(nm, ns, nf, &un(&gwu, vp.s_a_n2), transcript, &proof.bwd_up)?;

    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(sf, vp.table_deriv, &faithful_silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_h_claim, silu_claim_1, up_claim_1) = verify_dmul_ext(sf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    let (grad_out_2, wdown_t_claim) = verify_matmul_virtual_ext(ns, nm, nf, &grad_h_claim, transcript, &proof.mm_grad_h)?;
    let wdown_fp8_claim = transpose_claim(&wdown_t_claim, nf);
    let grad_out_claim = verify_batch_two_ext(
        sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript, &proof.grad_out_batch,
    )?;

    // A2: `vp.s_a_prod` is this verifier's PUBLIC operand scale, so bind the
    // proof's `scale_log2` to it rather than reading the scale out of the proof
    // — see `cast::verify_rescale_chained_ext_at_scale`. (This particular
    // verifier has no other consumer of `s_a_prod`, so the binding is
    // conservative here; it is the `_maybe_logup` twin's convention and it can
    // only ever reject a prover-chosen scale.)
    let prod8_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&prod_op_1, sf, vp.s_a_prod, transcript, &proof.prod_operand)
            .ok()?;
    let prod_claim = verify_chained_ext::<Bf16>(&prod8_claim, sf, vp.prod_frac, transcript, &proof.prod_cast).ok()?;
    let (silu_claim_2, up_claim_2) = verify_hadamard_chained_ext(&prod_claim, sf, transcript, &proof.h_had).ok()?;
    let silu_claim = verify_batch_two_ext(
        sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript, &proof.silu_batch,
    )?;
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, sf, vp.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(
        sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript, &proof.gate_batch,
    )?;
    let gate_frac = wide_frac(vp.s_a_n2, vp.s_gate);
    let gate_wide_claim = verify_chained_ext::<Bf16>(&gate_claim, sf, gate_frac, transcript, &proof.gate_cast).ok()?;
    let gate_p = unscale2(gate_wide_claim, vp.s_a_n2, vp.s_gate);
    let (n2_op_3, wgate_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nf, &gate_p, transcript, &proof.mm_gate_fwd)?;
    let up_claim = verify_batch_two_ext(
        sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript, &proof.up_batch,
    )?;
    let up_frac = wide_frac(vp.s_a_n2, vp.s_up);
    let up_wide_claim = verify_chained_ext::<Bf16>(&up_claim, sf, up_frac, transcript, &proof.up_cast).ok()?;
    let up_p = unscale2(up_wide_claim, vp.s_a_n2, vp.s_up);
    let (n2_op_4, wup_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nf, &up_p, transcript, &proof.mm_up_fwd)?;

    let n2_op_claim = verify_batch_n_ext(sm, &[n2_op_1, n2_op_2, n2_op_3, n2_op_4], transcript, &proof.n2_op_batch)?;
    let n2_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&n2_op_claim, sm, vp.s_a_n2, transcript, &proof.rescale)
            .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n2_claim, sm, vp.frac_wide, transcript, &proof.n2_cast).ok()?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms2, ns, &wide_claim, transcript, &proof.fwd_rmsnorm)?;

    let master_gate_1 = verify_chained_ext::<Fp8>(&wgate_fp8_claim, nm + nf, mf, transcript, &proof.cast_gate).ok()?;
    let master_gate = verify_batch_two_ext(nm + nf, &master_gate_1.point, master_gate_1.value, &master_gate_2.point, master_gate_2.value, transcript, &proof.master_batch_gate)?;
    let master_up_1 = verify_chained_ext::<Fp8>(&wup_fp8_claim, nm + nf, mf, transcript, &proof.cast_up).ok()?;
    let master_up = verify_batch_two_ext(nm + nf, &master_up_1.point, master_up_1.value, &master_up_2.point, master_up_2.value, transcript, &proof.master_batch_up)?;
    let master_down_1 = verify_chained_ext::<Fp8>(&wdown_fp8_claim, nf + nm, mf, transcript, &proof.cast_down).ok()?;
    let master_down = verify_batch_two_ext(nf + nm, &master_down_1.point, master_down_1.value, &master_down_2.point, master_down_2.value, transcript, &proof.master_batch_down)?;

    Some(MlpFaithfulMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, master_gate, master_up, master_down })
}

// ===========================================================================
// MLP block-backward-SGD UNIT (the full-model SGD spine's per-block unit,
// clean-diamond / weight-only-quant / fp32-master level, matching 664418b). It is
// grad_x-DRIVEN (so it chains in the spine) AND emits the master weight updates:
// reduces a grad_x_mlp claim (through-MLP input gradient) + the three W_m' claims →
// grad_M (produced, chains up the residual) + x + Wgate/Wup/Wdown masters. It is
// the master SGD (664418b) with a grad_x TOP (d-RMSNorm + residual split + proj
// backward producing grad_gate/grad_up#proj) + the reconciliation batches
// (grad_gate#proj = grad_gate#weight-grad, so the update uses the SAME gradient the
// backward flows) + grad_out produced (not committed). Opens x + the masters.
// ===========================================================================

pub struct MlpBwdSgdWeights<'a> {
    pub wgate_fp8_mat: &'a Matrix<B>, // dm×dff
    pub wgate_t_mat: &'a Matrix<B>,   // dff×dm (Wgateᵀ, for the proj backward)
    pub wgate_fp8: &'a [Fp8],
    pub master_gate: &'a [B],
    pub wup_fp8_mat: &'a Matrix<B>,
    pub wup_t_mat: &'a Matrix<B>,
    pub wup_fp8: &'a [Fp8],
    pub master_up: &'a [B],
    pub wdown_fp8: &'a [Fp8],
    pub master_down: &'a [B],
    pub wdown_t_mat: &'a Matrix<B>, // dm×dff (Wdownᵀ, for the down bwd)
    pub master_frac: u32,
}

pub struct MlpBwdSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub normed: &'a Matrix<B>,
    pub normed_t: &'a Matrix<B>,
    pub gate_field: &'a [B],
    pub silu: &'a Matrix<B>,
    pub silu_prime: &'a Matrix<B>,
    pub up: &'a Matrix<B>,
    pub h: &'a Matrix<B>,
    pub h_t: &'a Matrix<B>,
    pub grad_out: &'a Matrix<B>, // grad w.r.t. M (produced)
    pub grad_h: &'a Matrix<B>,
    pub grad_silu: &'a Matrix<B>,
    pub grad_up: &'a Matrix<B>,
    pub grad_gate: &'a Matrix<B>,
    pub grad_normed: &'a [B],   // S×dm (from drms)
    pub grad_normed_g: &'a [B], // gate-leg contribution (revealed)
    pub grad_w_gate: &'a [B],
    pub grad_w_up: &'a [B],
    pub grad_w_down: &'a [B],
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
}

pub struct MlpBwdSgdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gng_at: E,
    pub mm_gate_proj: MatmulVirtualProofExt, // grad_normed_g = grad_gate·Wgateᵀ
    pub mm_up_proj: MatmulVirtualProofExt,
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub bwd_down: BackwardMatmulProofExt,
    pub bwd_gate: BackwardMatmulProofExt,
    pub bwd_up: BackwardMatmulProofExt,
    pub gg_batch: BatchTwoProofExt, // grad_gate: proj + weight-grad
    pub gu_batch: BatchTwoProofExt,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_grad_h: MatmulVirtualProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub h_had: ChainedHadamardProofExt,
    pub silu_batch: BatchTwoProofExt,
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub mm_gate_fwd: MatmulVirtualProofExt,
    pub up_batch: BatchTwoProofExt,
    pub mm_up_fwd: MatmulVirtualProofExt,
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
    pub wgate_fp8_batch: BatchTwoProofExt, // proj + fwd
    pub wup_fp8_batch: BatchTwoProofExt,
    pub cast_gate: CastProof<B, Fp8>,
    pub cast_up: CastProof<B, Fp8>,
    pub cast_down: CastProof<B, Fp8>,
    pub master_batch_gate: BatchTwoProofExt,
    pub master_batch_up: BatchTwoProofExt,
    pub master_batch_down: BatchTwoProofExt,
}

pub struct MlpBwdSgdClaims {
    pub grad_out: EvalClaim<E>,
    pub x: EvalClaim<E>,
    pub master_gate: EvalClaim<E>,
    pub master_up: EvalClaim<E>,
    pub master_down: EvalClaim<E>,
}

/// Prover for the MLP block-backward-SGD unit.
pub fn prove_mlp_bwd_sgd_ext(
    pcs: &LigeroPcs,
    wit: &MlpBwdSgdWitness<'_>,
    w: &MlpBwdSgdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpBwdSgdClaims, MlpBwdSgdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let (sm, sf) = (ns + nm, ns + nf);
    let mf = w.master_frac;

    // TOP: drms(grad_x) → grad_normed + x #drms; residual split (reveal grad_normed_g).
    let (grad_normed_claim, x_drms, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, ns, grad_x_claim, transcript);
    let gng_at = eval_base_at_ext(wit.grad_normed_g, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gng_at));
    let gng = EvalClaim { point: grad_normed_claim.point.clone(), value: gng_at };
    let gnu = EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - gng_at };
    // proj backward (virtual): grad_normed_g = grad_gate·Wgateᵀ → grad_gate#proj + wgate_fp8#proj.
    let (grad_gate_proj, wgate_t_c, mm_gate_proj) = prove_matmul_virtual_ext(wit.grad_gate, w.wgate_t_mat, &gng, transcript);
    let wgate_fp8_proj = transpose_claim(&wgate_t_c, nm);
    let (grad_up_proj, wup_t_c, mm_up_proj) = prove_matmul_virtual_ext(wit.grad_up, w.wup_t_mat, &gnu, transcript);
    let wup_fp8_proj = transpose_claim(&wup_t_c, nm);

    // SGD splits.
    let (master_down_2, gwd, sgd_down) = prove_sgd_update_ext(wit.grad_w_down, wit.lr, wdown_prime, transcript);
    let (master_gate_2, gwg, sgd_gate) = prove_sgd_update_ext(wit.grad_w_gate, wit.lr, wgate_prime, transcript);
    let (master_up_2, gwu, sgd_up) = prove_sgd_update_ext(wit.grad_w_up, wit.lr, wup_prime, transcript);
    // weight-grad matmuls: grad_Wdown = hᵀ·grad_out → h + grad_out#1; grad_Wgate/up = normedᵀ·grad → normed + grad#wg.
    let (h_claim, grad_out_1, bwd_down) = prove_backward_matmul_ext(wit.h_t, wit.grad_out, ns, &gwd, transcript);
    let (normed_1, grad_gate_wg, bwd_gate) = prove_backward_matmul_ext(wit.normed_t, wit.grad_gate, ns, &gwg, transcript);
    let (normed_2, grad_up_wg, bwd_up) = prove_backward_matmul_ext(wit.normed_t, wit.grad_up, ns, &gwu, transcript);
    // batch grad_gate/grad_up (proj = weight-grad).
    let (grad_gate_claim, gg_batch) = prove_batch_two_ext(&wit.grad_gate.evals, sf, &grad_gate_proj.point, grad_gate_proj.value, &grad_gate_wg.point, grad_gate_wg.value, transcript);
    let (grad_up_claim, gu_batch) = prove_batch_two_ext(&wit.grad_up.evals, sf, &grad_up_proj.point, grad_up_proj.value, &grad_up_wg.point, grad_up_wg.value, transcript);

    // diamond: d-silu, d-hadamard, down bwd → grad_out#2; batch grad_out (produced).
    let (grad_silu_claim, gate_claim_1, dsilu) =
        prove_dsilu_ext(wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, sf, &grad_gate_claim, transcript);
    let (grad_h_claim, silu_claim_1, up_claim_1, dmul) =
        prove_dmul_ext(wit.grad_h, wit.silu, wit.up, &grad_silu_claim, &grad_up_claim, transcript);
    let (grad_out_2, wdown_t_c, mm_grad_h) = prove_matmul_virtual_ext(wit.grad_out, w.wdown_t_mat, &grad_h_claim, transcript);
    let wdown_fp8_claim = transpose_claim(&wdown_t_c, nf);
    let (grad_out_claim, grad_out_batch) =
        prove_batch_two_ext(&wit.grad_out.evals, sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript);

    // forward closure (virtual): h=silu⊙up; silu lookup; gate/up = normed·W (virtual) → normed.
    let (silu_claim_2, up_claim_2, h_had) = prove_hadamard_chained_ext(wit.silu, wit.up, &h_claim, transcript);
    let (silu_claim, silu_batch) = prove_batch_two_ext(&wit.silu.evals, sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript);
    let (gate_claim_2, silu_lookup) = prove_lookup_chained_ext(wit.gate_field, sf, wit.silu_table, &silu_claim, transcript);
    let (gate_claim, gate_batch) = prove_batch_two_ext(wit.gate_field, sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript);
    let (normed_3, wgate_fp8_fwd, mm_gate_fwd) = prove_matmul_virtual_ext(wit.normed, w.wgate_fp8_mat, &gate_claim, transcript);
    let (up_claim, up_batch) = prove_batch_two_ext(&wit.up.evals, sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript);
    let (normed_4, wup_fp8_fwd, mm_up_fwd) = prove_matmul_virtual_ext(wit.normed, w.wup_fp8_mat, &up_claim, transcript);
    let (normed_claim, normed_batch) = prove_batch_n_ext(&wit.normed.evals, sm, &[normed_1, normed_2, normed_3, normed_4], transcript);
    let (x_fwd, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);
    let (x_claim, x_batch) = prove_batch_two_ext(wit.x, sm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript);

    // master ties: batch wgate_fp8 (proj + fwd) → cast → master; wdown only from mm_grad_h.
    let (wgate_fp8_claim, wgate_fp8_batch) = prove_batch_two_ext(&w.wgate_fp8_mat.evals, nm + nf, &wgate_fp8_proj.point, wgate_fp8_proj.value, &wgate_fp8_fwd.point, wgate_fp8_fwd.value, transcript);
    let (wup_fp8_claim, wup_fp8_batch) = prove_batch_two_ext(&w.wup_fp8_mat.evals, nm + nf, &wup_fp8_proj.point, wup_fp8_proj.value, &wup_fp8_fwd.point, wup_fp8_fwd.value, transcript);
    let (mg1, cast_gate) = prove_chained_ext::<Fp8>(w.master_gate, w.wgate_fp8, nm + nf, mf, &wgate_fp8_claim, transcript);
    let (master_gate, master_batch_gate) = prove_batch_two_ext(w.master_gate, nm + nf, &mg1.point, mg1.value, &master_gate_2.point, master_gate_2.value, transcript);
    let (mu1, cast_up) = prove_chained_ext::<Fp8>(w.master_up, w.wup_fp8, nm + nf, mf, &wup_fp8_claim, transcript);
    let (master_up, master_batch_up) = prove_batch_two_ext(w.master_up, nm + nf, &mu1.point, mu1.value, &master_up_2.point, master_up_2.value, transcript);
    let (md1, cast_down) = prove_chained_ext::<Fp8>(w.master_down, w.wdown_fp8, nf + nm, mf, &wdown_fp8_claim, transcript);
    let (master_down, master_batch_down) = prove_batch_two_ext(w.master_down, nf + nm, &md1.point, md1.value, &master_down_2.point, master_down_2.value, transcript);

    (
        MlpBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, master_gate, master_up, master_down },
        MlpBwdSgdProofExt {
            drms, gng_at, mm_gate_proj, mm_up_proj, sgd_down, sgd_gate, sgd_up, bwd_down, bwd_gate, bwd_up, gg_batch,
            gu_batch, dsilu, dmul, mm_grad_h, grad_out_batch, h_had, silu_batch, silu_lookup, gate_batch, mm_gate_fwd,
            up_batch, mm_up_fwd, normed_batch, fwd_rmsnorm, x_batch, wgate_fp8_batch, wup_fp8_batch, cast_gate, cast_up,
            cast_down, master_batch_gate, master_batch_up, master_batch_down,
        },
    )
}

pub struct MlpBwdSgdVerify<'a> {
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    /// A5 (PUBLIC statement parameters, never proof data): the frac at which the
    /// gate buffer's field elements decode — the `normed` frac plus the forward
    /// weight's — and the frac the activation tables are written at. Together
    /// they name the pointwise map `silu_table` / `table_deriv` must implement;
    /// see [`clean_silu_spec`].
    pub gate_frac: u32,
    pub act_out_frac: u32,
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_bwd_sgd_ext`. Returns (grad_M, x, masters).
pub fn verify_mlp_bwd_sgd_ext(
    pcs: &LigeroPcs,
    p: &MlpBwdSgdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpBwdSgdProofExt,
) -> Option<MlpBwdSgdClaims> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: bind the two PROOF-SUPPLIED activation tables to their public specs
    // before any claim is trusted. Challenge-free, so the transcript is
    // unchanged and no prover-side change is needed.
    let silu_spec = clean_silu_spec(p.gate_frac, p.act_out_frac);
    let silu_prime_spec = clean_silu_prime_spec(p.gate_frac, p.act_out_frac);
    bind_activation_tables(p.silu_table, p.table_deriv, &silu_prime_spec)?;
    let (sm, sf) = (ns + nm, ns + nf);
    let mf = p.master_frac;

    let (grad_normed_claim, x_drms) = verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_claim, transcript, &proof.drms)?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gng_at));
    let gng = EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gng_at };
    let gnu = EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - proof.gng_at };
    // proj backward: grad_normed_g = grad_gate·Wgateᵀ. a=grad_gate (S×dff), contract dff, b=Wgateᵀ (dff×dm).
    let (grad_gate_proj, wgate_t_c) = verify_matmul_virtual_ext(ns, nf, nm, &gng, transcript, &proof.mm_gate_proj)?;
    let wgate_fp8_proj = transpose_claim(&wgate_t_c, nm);
    let (grad_up_proj, wup_t_c) = verify_matmul_virtual_ext(ns, nf, nm, &gnu, transcript, &proof.mm_up_proj)?;
    let wup_fp8_proj = transpose_claim(&wup_t_c, nm);

    let (master_down_2, gwd) = verify_sgd_update_ext(p.lr, wdown_prime, transcript, &proof.sgd_down);
    let (master_gate_2, gwg) = verify_sgd_update_ext(p.lr, wgate_prime, transcript, &proof.sgd_gate);
    let (master_up_2, gwu) = verify_sgd_update_ext(p.lr, wup_prime, transcript, &proof.sgd_up);
    let (h_claim, grad_out_1) = verify_backward_matmul_ext(nf, ns, nm, &gwd, transcript, &proof.bwd_down)?;
    let (normed_1, grad_gate_wg) = verify_backward_matmul_ext(nm, ns, nf, &gwg, transcript, &proof.bwd_gate)?;
    let (normed_2, grad_up_wg) = verify_backward_matmul_ext(nm, ns, nf, &gwu, transcript, &proof.bwd_up)?;
    let grad_gate_claim = verify_batch_two_ext(sf, &grad_gate_proj.point, grad_gate_proj.value, &grad_gate_wg.point, grad_gate_wg.value, transcript, &proof.gg_batch)?;
    let grad_up_claim = verify_batch_two_ext(sf, &grad_up_proj.point, grad_up_proj.value, &grad_up_wg.point, grad_up_wg.value, transcript, &proof.gu_batch)?;

    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(sf, p.table_deriv, &silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_h_claim, silu_claim_1, up_claim_1) = verify_dmul_ext(sf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    let (grad_out_2, wdown_t_c) = verify_matmul_virtual_ext(ns, nm, nf, &grad_h_claim, transcript, &proof.mm_grad_h)?;
    let wdown_fp8_claim = transpose_claim(&wdown_t_c, nf);
    let grad_out_claim = verify_batch_two_ext(sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript, &proof.grad_out_batch)?;

    let (silu_claim_2, up_claim_2) = verify_hadamard_chained_ext(&h_claim, sf, transcript, &proof.h_had).ok()?;
    let silu_claim = verify_batch_two_ext(sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript, &proof.silu_batch)?;
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, sf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript, &proof.gate_batch)?;
    let (normed_3, wgate_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nf, &gate_claim, transcript, &proof.mm_gate_fwd)?;
    let up_claim = verify_batch_two_ext(sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript, &proof.up_batch)?;
    let (normed_4, wup_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nf, &up_claim, transcript, &proof.mm_up_fwd)?;
    let normed_claim = verify_batch_n_ext(sm, &[normed_1, normed_2, normed_3, normed_4], transcript, &proof.normed_batch)?;
    let x_fwd = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_claim = verify_batch_two_ext(sm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript, &proof.x_batch)?;

    let wgate_fp8_claim = verify_batch_two_ext(nm + nf, &wgate_fp8_proj.point, wgate_fp8_proj.value, &wgate_fp8_fwd.point, wgate_fp8_fwd.value, transcript, &proof.wgate_fp8_batch)?;
    let wup_fp8_claim = verify_batch_two_ext(nm + nf, &wup_fp8_proj.point, wup_fp8_proj.value, &wup_fp8_fwd.point, wup_fp8_fwd.value, transcript, &proof.wup_fp8_batch)?;
    let mg1 = verify_chained_ext::<Fp8>(&wgate_fp8_claim, nm + nf, mf, transcript, &proof.cast_gate).ok()?;
    let master_gate = verify_batch_two_ext(nm + nf, &mg1.point, mg1.value, &master_gate_2.point, master_gate_2.value, transcript, &proof.master_batch_gate)?;
    let mu1 = verify_chained_ext::<Fp8>(&wup_fp8_claim, nm + nf, mf, transcript, &proof.cast_up).ok()?;
    let master_up = verify_batch_two_ext(nm + nf, &mu1.point, mu1.value, &master_up_2.point, master_up_2.value, transcript, &proof.master_batch_up)?;
    let md1 = verify_chained_ext::<Fp8>(&wdown_fp8_claim, nf + nm, mf, transcript, &proof.cast_down).ok()?;
    let master_down = verify_batch_two_ext(nf + nm, &md1.point, md1.value, &master_down_2.point, master_down_2.value, transcript, &proof.master_batch_down)?;

    Some(MlpBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, master_gate, master_up, master_down })
}

// ===========================================================================
// FAITHFUL MLP-block BACKWARD (grad_x-driven), the last missing block backward:
// the faithful analog of `prove_mlp_block_backward_ext`. Reduces a grad_x2 claim
// (grad w.r.t. the block input) to grad_M (= grad w.r.t. the MLP output, chains up
// the residual) + the x2 anchor, opening the committed fp8 Wgate/Wup/Wdown. The
// diamond is the clean SwiGLU backward (STE through the casts); the proj/down legs
// carry the faithful per-leg unscale (2^-s_gate / 2^-s_up / 2^-s_down — the
// operand rescale 2^s_a_n2 cancels), and the forward closure inserts the fp8/bf16
// cast chain (gate/up bf16 + unscale + chained matmul; n2_op rescale·bf16·rmsnorm).
// This is what the FULL-MODEL SGD spine's per-block unit builds on (add the
// weight-grad + master-update on top).
// ===========================================================================

pub struct MlpFaithfulBwdWeights<'a> {
    pub wgate_fp8_mat: &'a Matrix<B>,
    pub wgate_prover: &'a LigeroProverState<B>,
    pub wgate_c: &'a LigeroCommitment,
    pub s_gate: i32,
    pub wup_fp8_mat: &'a Matrix<B>,
    pub wup_prover: &'a LigeroProverState<B>,
    pub wup_c: &'a LigeroCommitment,
    pub s_up: i32,
    pub wdown_fp8_mat: &'a Matrix<B>,
    pub wdown_prover: &'a LigeroProverState<B>,
    pub wdown_c: &'a LigeroCommitment,
    pub s_down: i32,
}

pub struct MlpFaithfulBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms2: RmsNormParams,
    pub s_a_n2: i32,
    pub frac_wide: u32,
    pub x2: &'a [B],
    pub x2_real: &'a [f64],
    pub n2_op_mat: &'a Matrix<B>,
    pub n2_bf16: &'a [Bf16],
    pub n2_op_fp8: &'a [Fp8],
    pub n2_wide: &'a [B],
    pub gate_wide: &'a [B],
    pub g_bf16: &'a [Bf16],
    pub gate_field: &'a [B],
    pub up_wide: &'a [B],
    pub u_bf16: &'a [Bf16],
    pub silu: &'a Matrix<B>,
    pub up_mat: &'a Matrix<B>,
    pub silu_prime: &'a Matrix<B>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub grad_n2: &'a [B],   // grad w.r.t. n2 (RMSNorm output)
    pub grad_n2_g: &'a [B], // gate-leg contribution (revealed in the residual split)
    pub grad_gate: &'a Matrix<B>,
    pub grad_up: &'a Matrix<B>,
    pub grad_silu: &'a Matrix<B>,
    pub grad_prod: &'a Matrix<B>, // grad w.r.t. prod = silu⊙up
    pub grad_out: &'a Matrix<B>,  // grad w.r.t. M (produced, chains up)
}

pub struct MlpFaithfulBwdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gng_at: E,
    pub mm_gate: ChainedMatmulExtProof,
    pub mm_up: ChainedMatmulExtProof,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_down: ChainedMatmulExtProof,
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub gate_cast: CastProof<B, Bf16>,
    pub mm_gate_fwd: ChainedMatmulExtProof,
    pub up_cast: CastProof<B, Bf16>,
    pub mm_up_fwd: ChainedMatmulExtProof,
    pub n2_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n2_cast: CastProof<B, Bf16>,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x2_batch: BatchTwoProofExt,
}

/// Prover: reduce a `grad_x2` claim to (grad_M, x2), opening fp8 Wgate/Wup/Wdown.
pub fn prove_mlp_faithful_block_backward_ext(
    pcs: &LigeroPcs,
    wit: &MlpFaithfulBwdWitness<'_>,
    w: &MlpFaithfulBwdWeights<'_>,
    grad_x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MlpFaithfulBwdProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let scale = |c: &EvalClaim<E>, s: i32| EvalClaim { point: c.point.clone(), value: c.value * lift(crate::wide::pow2::<B>(s)) };

    // 1. drms: grad_x2 → grad_n2 + x2 #1.
    let (grad_n2_claim, x2_bwd, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_n2, wit.x2, wit.x2_real, &wit.rms2, ns, grad_x2_claim, transcript);
    // 2. residual split: grad_n2 = grad_n2_g + grad_n2_u (reveal grad_n2_g).
    let gng_at = eval_base_at_ext(wit.grad_n2_g, &grad_n2_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gng_at));
    let gng = EvalClaim { point: grad_n2_claim.point.clone(), value: gng_at };
    let gnu = EvalClaim { point: grad_n2_claim.point.clone(), value: grad_n2_claim.value - gng_at };
    // 3. proj backward (·2^s_w cancels the operand rescale): grad_n2_leg·2^s_w = grad·Wᵀ.
    let (grad_gate_claim, mm_gate) =
        prove_backward_input_matmul_ext(pcs, wit.grad_gate, w.wgate_fp8_mat, w.wgate_prover, &scale(&gng, w.s_gate), transcript);
    let (grad_up_claim, mm_up) =
        prove_backward_input_matmul_ext(pcs, wit.grad_up, w.wup_fp8_mat, w.wup_prover, &scale(&gnu, w.s_up), transcript);
    // 4. d-SiLU + d-hadamard.
    let (grad_silu_claim, gate_claim_1, dsilu) =
        prove_dsilu_ext(wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, ns + nf, &grad_gate_claim, transcript);
    let (grad_prod_claim, silu_claim, up_claim, dmul) =
        prove_dmul_ext(wit.grad_prod, wit.silu, wit.up_mat, &grad_silu_claim, &grad_up_claim, transcript);
    // 5. down backward (·2^s_down): grad_prod·2^s_down = grad_M·Wdownᵀ → grad_M.
    let (grad_out_claim, mm_down) =
        prove_backward_input_matmul_ext(pcs, wit.grad_out, w.wdown_fp8_mat, w.wdown_prover, &scale(&grad_prod_claim, w.s_down), transcript);

    // 6. forward closure (faithful casts + committed matmuls).
    let (gate_claim_2, silu_lookup) = prove_lookup_chained_ext(wit.gate_field, ns + nf, wit.silu_table, &silu_claim, transcript);
    let (gate_claim, gate_batch) = prove_batch_two_ext(
        wit.gate_field, ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript,
    );
    let gate_frac = wide_frac(wit.s_a_n2, w.s_gate);
    let (gate_wide_claim, gate_cast) = prove_chained_ext::<Bf16>(wit.gate_wide, wit.g_bf16, ns + nf, gate_frac, &gate_claim, transcript);
    let gate_p = unscale2(gate_wide_claim, wit.s_a_n2, w.s_gate);
    let (n2_op_g, mm_gate_fwd) = prove_chained_matmul_ext(pcs, wit.n2_op_mat, w.wgate_fp8_mat, w.wgate_prover, &gate_p, transcript);
    let up_frac = wide_frac(wit.s_a_n2, w.s_up);
    let (up_wide_claim, up_cast) = prove_chained_ext::<Bf16>(wit.up_wide, wit.u_bf16, ns + nf, up_frac, &up_claim, transcript);
    let up_p = unscale2(up_wide_claim, wit.s_a_n2, w.s_up);
    let (n2_op_u, mm_up_fwd) = prove_chained_matmul_ext(pcs, wit.n2_op_mat, w.wup_fp8_mat, w.wup_prover, &up_p, transcript);
    let (n2_op_claim, n2_op_batch) = prove_batch_two_ext(
        &wit.n2_op_mat.evals, ns + nm, &n2_op_g.point, n2_op_g.value, &n2_op_u.point, n2_op_u.value, transcript,
    );
    let (n2_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(wit.n2_bf16, wit.s_a_n2, wit.n2_op_fp8, ns + nm, &n2_op_claim, transcript);
    let (wide_claim, n2_cast) = prove_chained_ext::<Bf16>(wit.n2_wide, wit.n2_bf16, ns + nm, wit.frac_wide, &n2_claim, transcript);
    let (x2_fwd, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x2, wit.x2_real, &wit.rms2, ns, &wide_claim, transcript);
    let (x2_claim, x2_batch) = prove_batch_two_ext(wit.x2, ns + nm, &x2_bwd.point, x2_bwd.value, &x2_fwd.point, x2_fwd.value, transcript);

    (
        grad_out_claim, x2_claim,
        MlpFaithfulBwdProofExt {
            drms, gng_at, mm_gate, mm_up, dsilu, dmul, mm_down, silu_lookup, gate_batch, gate_cast, mm_gate_fwd, up_cast,
            mm_up_fwd, n2_op_batch, rescale, n2_cast, fwd_rmsnorm, x2_batch,
        },
    )
}

pub struct MlpFaithfulBwdVerify<'a> {
    pub wgate_c: &'a LigeroCommitment,
    pub wup_c: &'a LigeroCommitment,
    pub wdown_c: &'a LigeroCommitment,
    pub s_gate: i32,
    pub s_up: i32,
    pub s_down: i32,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub rms2: RmsNormParams,
    pub s_a_n2: i32,
    pub frac_wide: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verifier for `prove_mlp_faithful_block_backward_ext`. Returns (grad_M, x2).
pub fn verify_mlp_faithful_block_backward_ext(
    pcs: &LigeroPcs,
    p: &MlpFaithfulBwdVerify<'_>,
    grad_x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpFaithfulBwdProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: on the faithful path both tables implement CONSTANT public specs (the
    // gate is a BF16 cast output). Challenge-free; transcript unchanged.
    let silu_spec = crate::stark::mlp::ext::faithful_silu_spec;
    bind_activation_tables(p.silu_table, p.table_deriv, &faithful_silu_prime_spec)?;
    let scale = |c: &EvalClaim<E>, s: i32| EvalClaim { point: c.point.clone(), value: c.value * lift(crate::wide::pow2::<B>(s)) };

    let (grad_n2_claim, x2_bwd) = verify_drmsnorm_matrix_chained_ext(&p.rms2, ns, grad_x2_claim, transcript, &proof.drms)?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gng_at));
    let gng = EvalClaim { point: grad_n2_claim.point.clone(), value: proof.gng_at };
    let gnu = EvalClaim { point: grad_n2_claim.point.clone(), value: grad_n2_claim.value - proof.gng_at };
    let grad_gate_claim = verify_backward_input_matmul_ext(pcs, ns, nf, nm, p.wgate_c, &scale(&gng, p.s_gate), transcript, &proof.mm_gate)?;
    let grad_up_claim = verify_backward_input_matmul_ext(pcs, ns, nf, nm, p.wup_c, &scale(&gnu, p.s_up), transcript, &proof.mm_up)?;
    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(ns + nf, p.table_deriv, &faithful_silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_prod_claim, silu_claim, up_claim) = verify_dmul_ext(ns + nf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    let grad_out_claim = verify_backward_input_matmul_ext(pcs, ns, nm, nf, p.wdown_c, &scale(&grad_prod_claim, p.s_down), transcript, &proof.mm_down)?;

    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, ns + nf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(ns + nf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript, &proof.gate_batch)?;
    let gate_frac = wide_frac(p.s_a_n2, p.s_gate);
    let gate_wide_claim = verify_chained_ext::<Bf16>(&gate_claim, ns + nf, gate_frac, transcript, &proof.gate_cast).ok()?;
    let gate_p = unscale2(gate_wide_claim, p.s_a_n2, p.s_gate);
    let n2_op_g = verify_chained_matmul_ext(pcs, ns, nm, nf, p.wgate_c, &gate_p, transcript, &proof.mm_gate_fwd)?;
    let up_frac = wide_frac(p.s_a_n2, p.s_up);
    let up_wide_claim = verify_chained_ext::<Bf16>(&up_claim, ns + nf, up_frac, transcript, &proof.up_cast).ok()?;
    let up_p = unscale2(up_wide_claim, p.s_a_n2, p.s_up);
    let n2_op_u = verify_chained_matmul_ext(pcs, ns, nm, nf, p.wup_c, &up_p, transcript, &proof.mm_up_fwd)?;
    let n2_op_claim = verify_batch_two_ext(ns + nm, &n2_op_g.point, n2_op_g.value, &n2_op_u.point, n2_op_u.value, transcript, &proof.n2_op_batch)?;
    // A2: `p.s_a_n2` is this verifier's public operand scale (used by `unscale2`
    // above), so bind the proof's `scale_log2` to it.
    let n2_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&n2_op_claim, ns + nm, p.s_a_n2, transcript, &proof.rescale)
            .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n2_claim, ns + nm, p.frac_wide, transcript, &proof.n2_cast).ok()?;
    let x2_fwd = verify_rmsnorm_matrix_chained_ext(&p.rms2, ns, &wide_claim, transcript, &proof.fwd_rmsnorm)?;
    let x2_claim = verify_batch_two_ext(ns + nm, &x2_bwd.point, x2_bwd.value, &x2_fwd.point, x2_fwd.value, transcript, &proof.x2_batch)?;

    Some((grad_out_claim, x2_claim))
}

// ===========================================================================
// FAITHFUL MLP block-backward-SGD UNIT (the full-model SGD spine's per-block unit
// at FAITHFUL fidelity — fp8 operands, bf16 gate/up, per-leg unscale, fp32
// masters). The faithful analog of `prove_mlp_bwd_sgd_ext`: grad_x-DRIVEN (chains
// in the spine) AND emits the three master updates. = the faithful master SGD
// (76740bd) with a grad_x TOP (d-RMSNorm + residual split + VIRTUAL proj backward,
// each leg ·2^s_gate / 2^s_up producing grad_gate/grad_up#proj + wgate/wup_fp8#proj)
// + the reconciliation batches (grad_gate#proj = grad_gate#weight-grad) + grad_out
// PRODUCED. The diamond carries the block-backward scale convention (grad_prod =
// grad_out·Wdownᵀ·2^-s_down); the weight-grads use the STE fp8 operands
// (grad_Wgate = n2_opᵀ·grad_gate, grad_Wdown = prod_opᵀ·grad_out). Opens x + the
// three masters (commit-nothing weight side).
// ===========================================================================

pub struct MlpFaithfulBwdSgdWeights<'a> {
    pub wgate_fp8_mat: &'a Matrix<B>, // dm×dff
    pub wgate_t_mat: &'a Matrix<B>,   // dff×dm (Wgateᵀ, for the proj backward)
    pub wgate_fp8: &'a [Fp8],
    pub master_gate: &'a [B],
    pub s_gate: i32,
    pub wup_fp8_mat: &'a Matrix<B>,
    pub wup_t_mat: &'a Matrix<B>,
    pub wup_fp8: &'a [Fp8],
    pub master_up: &'a [B],
    pub s_up: i32,
    pub wdown_fp8: &'a [Fp8],
    pub master_down: &'a [B],
    pub wdown_t_mat: &'a Matrix<B>, // dm×dff (Wdownᵀ)
    pub s_down: i32,
    pub master_frac: u32,
}

/// Owned faithful MLP-block backward witness: the in-field gradients + weight grads
/// for ONE MLP block, computed from the forward witness + the incoming output
/// gradient (dL/dx3). The reusable constructor for the whole-model backward
/// generator (the MLP analogue of `AttnBlockBwdGqaWitness::new`) — it factors the
/// backward recipe that was previously written inline in the SGD tests. Pairs with
/// `MlpFaithfulBwdSgdWitness` via [`MlpFaithfulBwd::witness`].
pub struct MlpFaithfulBwd {
    pub silu_prime: Matrix<B>,
    pub table_deriv: Table<B>,
    pub grad_prod: Matrix<B>,
    pub grad_silu: Matrix<B>,
    pub grad_up: Matrix<B>,
    pub grad_gate: Matrix<B>,
    pub grad_n2_g: Vec<B>,
    pub grad_n2: Vec<B>,
    pub grad_x: Vec<B>, // through-mlp INPUT gradient (dL/dx2 contribution = grad_x_mlp)
    pub n2_op_t: Matrix<B>,
    pub prod_op_t: Matrix<B>,
    pub grad_w_gate: Vec<B>,
    pub grad_w_up: Vec<B>,
    pub grad_w_down: Vec<B>,
    pub grad_out: Matrix<B>, // owned copy of the incoming output gradient (dL/dx3)
}

impl MlpFaithfulBwd {
    /// Compute the faithful MLP-block backward from the forward witness + fp8 weights
    /// (with per-tensor pow2 scales) + the incoming output gradient `grad_out` (dL/dx3).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wit: &MlpFaithfulWitness,
        wgate_fp8: &[Fp8],
        s_gate: i32,
        wup_fp8: &[Fp8],
        s_up: i32,
        wdown_fp8: &[Fp8],
        s_down: i32,
        grad_out: &[B],
    ) -> Self {
        use crate::stark::train::ext::silu_prime_ref;
        use crate::transpose::transpose_evals;
        use crate::wide::{fixed_point_to_field, pow2};
        use ark_ff::{BigInteger, PrimeField};
        let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
        let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
        let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };

        // silu'(g) + sorted-unique derivative table (same fidelity as the forward SiLU table).
        let (silu_prime, table_deriv) = crate::profile::timed("wit.mlp_siluprime", || {
            let sp_bf16: Vec<Bf16> = wit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
            let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
            let mut idx: Vec<usize> = (0..s * dff).collect();
            idx.sort_by(|&a, &b| wit.g_field[a].into_bigint().cmp(&wit.g_field[b].into_bigint()));
            idx.dedup_by(|&mut a, &mut b| wit.g_field[a] == wit.g_field[b]);
            let table_deriv = Table { inputs: idx.iter().map(|&i| wit.g_field[i]).collect(), outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect() };
            (silu_prime, table_deriv)
        });

        // diamond (block-backward scale convention, ·2^-s per leg). The heavy
        // contractions (dm×dff at 1B dims = 500M+ MACs each) run through
        // `matmul::matmul` -- the exact integer engine (#17): operands are
        // recovered as i64 mantissas on their dyadic grids, products accumulate
        // in i128, one field conversion per output. Bit-identical to the field
        // path (which it falls back to if any tensor leaves the grid).
        let mm = crate::matmul::matmul;
        let scaled = |m: Matrix<B>, sc: i32| -> Vec<B> {
            let f = pow2::<B>(-sc);
            m.evals.into_iter().map(|v| v * f).collect()
        };
        let (silu_f, up_f) = (&wit.silu_mat.evals, &wit.up_mat.evals);
        let go_mat = Matrix::new(grad_out.to_vec(), ns, nm);
        // grad·Wᵀ legs contract against the stored fp8 weight's ROWS: the
        // transposed byte-table matmul reads the packed weight directly (no
        // 16.7M-element field expansion, no transpose materialization).
        let mmt = crate::matmul::matmul_fp8_weight_t_witness::<B>;
        let (grad_gate_mat, grad_up_mat, grad_silu, grad_prod, grad_n2_g, grad_n2_u) =
            crate::profile::timed("wit.mlp_diamond", || {
                let grad_prod: Vec<B> = scaled(mmt(&go_mat, wdown_fp8, nf, nm), s_down);
                let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
                let grad_up: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * silu_f[i]).collect();
                let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
                let grad_gate_mat = Matrix::new(grad_gate, ns, nf);
                let grad_up_mat = Matrix::new(grad_up, ns, nf);
                let grad_n2_g: Vec<B> = scaled(mmt(&grad_gate_mat, wgate_fp8, nm, nf), s_gate);
                let grad_n2_u: Vec<B> = scaled(mmt(&grad_up_mat, wup_fp8, nm, nf), s_up);
                (grad_gate_mat, grad_up_mat, grad_silu, grad_prod, grad_n2_g, grad_n2_u)
            });
        let grad_n2: Vec<B> = (0..s * dm).map(|i| grad_n2_g[i] + grad_n2_u[i]).collect();

        // grad_x = d-RMSNorm VJP (matching the forward's rsqrt), through-mlp input gradient.
        let ms_frac = 2 * wit.rms2.in_frac + nm as u32;
        let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
        let inv_n = pow2::<B>(-(nm as i32));
        let mut grad_x = vec![B::from(0u64); s * dm];
        for r in 0..s {
            let row = &wit.x2_evals[r * dm..(r + 1) * dm];
            let ss: B = row.iter().map(|&val| val * val).sum();
            let s_field = ss * inv_n + eps_field;
            let rr = &wit.x2_real[r * dm..(r + 1) * dm];
            let s_real = rr.iter().map(|val| val * val).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
            let rmv = wit.rms2.prove_rsqrt_at(s_field, s_real, ms_frac);
            let rf: B = fixed_point_to_field(false, rmv, wit.rms2.r_frac);
            let dot: B = (0..dm).map(|c| grad_n2[r * dm + c] * wit.x2_evals[r * dm + c]).sum();
            let cr = rf * rf * rf * inv_n * dot;
            for c in 0..dm { grad_x[r * dm + c] = rf * grad_n2[r * dm + c] - cr * wit.x2_evals[r * dm + c]; }
        }

        // operand transposes (STE fp8 operands) + weight grads (integer engine).
        let n2_op_t = Matrix::new(transpose_evals(&ff(&wit.n2_op_fp8), ns, nm), nm, ns); // dm×S
        let prod_op_t = Matrix::new(transpose_evals(&ff(&wit.prod_op_fp8), ns, nf), nf, ns); // dff×S
        // THE OPERAND SCALES, PAID (the MLP twin of the attention T12 finding).
        //
        // `projection_witness` computes each product as `(A·W)·2^-(s_a + s_w)` with
        // `A` the fp8 operand CODE, so the forward multiplies the REAL activation
        // `A·2^-s_a` and `dL/dW_real = (Aᵀ·grad)·2^-s_a`. All three legs contract
        // an fp8 CODE operand and none of them used to pay its `2^-s_a`:
        //   * grad_Wgate / grad_Wup contract `n2_op`  -> `2^-s_a_n2`   (measured 128x)
        //   * grad_Wdown            contracts `prod_op` -> `2^-s_a_prod` (measured 8192x)
        // Both measured by DIFFERENCING THE FORWARD; see
        // `mlp_wgrads_match_an_exact_finite_difference_of_the_projections`.
        // The matching claim-side move is `operand_unscaled_claim` at every site
        // that feeds one of these three into `prove_backward_matmul_ext`.
        let (grad_w_gate, grad_w_up, grad_w_down) = crate::profile::timed("wit.mlp_wgrads", || {
            let scaled = |mut e: Vec<B>, s_a: i32| {
                crate::stark::train::ext::operand_scale_wgrad(&mut e, s_a);
                e
            };
            (
                scaled(mm(&n2_op_t, &grad_gate_mat).evals, wit.s_a_n2), // dm×dff
                scaled(mm(&n2_op_t, &grad_up_mat).evals, wit.s_a_n2),
                scaled(mm(&prod_op_t, &go_mat).evals, wit.s_a_prod), // dff×dm
            )
        });

        MlpFaithfulBwd {
            silu_prime, table_deriv, grad_prod: Matrix::new(grad_prod, ns, nf), grad_silu: Matrix::new(grad_silu, ns, nf),
            grad_up: grad_up_mat, grad_gate: grad_gate_mat, grad_n2_g, grad_n2, grad_x,
            n2_op_t, prod_op_t, grad_w_gate, grad_w_up, grad_w_down, grad_out: go_mat,
        }
    }

    /// Assemble the borrowed `MlpFaithfulBwdSgdWitness` for the prover from this
    /// backward + the forward witness `wit` + the learning rate.
    pub fn witness<'a>(&'a self, wit: &'a MlpFaithfulWitness, lr: B) -> MlpFaithfulBwdSgdWitness<'a> {
        MlpFaithfulBwdSgdWitness {
            n_s_vars: wit.n_s_vars, n_model_vars: wit.n_model_vars, n_ff_vars: wit.n_ff_vars, rms2: wit.rms2, lr,
            s_a_n2: wit.s_a_n2, s_a_prod: wit.s_a_prod, frac_wide: wit.frac_wide, prod_frac: wit.prod_frac,
            x2: &wit.x2_evals, x2_real: &wit.x2_real, n2_wide: &wit.n2_wide, n2_bf16: &wit.n2_bf16,
            n2_op_fp8: &wit.n2_op_fp8, n2_op_mat: &wit.n2_op_mat, n2_op_t: &self.n2_op_t, gate_wide: &wit.gate_wide,
            g_bf16: &wit.g_bf16, gate_field: &wit.g_field, up_wide: &wit.up_wide, u_bf16: &wit.u_bf16, silu: &wit.silu_mat,
            up_mat: &wit.up_mat, silu_prime: &self.silu_prime, silu_table: &wit.table, table_deriv: &self.table_deriv,
            prod: &wit.prod, p_bf16: &wit.p_bf16, prod_op_fp8: &wit.prod_op_fp8, prod_op_t: &self.prod_op_t,
            grad_n2: &self.grad_n2, grad_n2_g: &self.grad_n2_g, grad_gate: &self.grad_gate, grad_up: &self.grad_up,
            grad_silu: &self.grad_silu, grad_prod: &self.grad_prod, grad_out: &self.grad_out,
            grad_w_gate: &self.grad_w_gate, grad_w_up: &self.grad_w_up, grad_w_down: &self.grad_w_down,
        }
    }
}

pub struct MlpFaithfulBwdSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms2: RmsNormParams,
    pub lr: B,
    pub s_a_n2: i32,
    pub s_a_prod: i32,
    pub frac_wide: u32,
    pub prod_frac: u32,
    pub x2: &'a [B],
    pub x2_real: &'a [f64],
    pub n2_wide: &'a [B],
    pub n2_bf16: &'a [Bf16],
    pub n2_op_fp8: &'a [Fp8],
    pub n2_op_mat: &'a Matrix<B>,
    pub n2_op_t: &'a Matrix<B>, // dm×S
    pub gate_wide: &'a [B],
    pub g_bf16: &'a [Bf16],
    pub gate_field: &'a [B],
    pub up_wide: &'a [B],
    pub u_bf16: &'a [Bf16],
    pub silu: &'a Matrix<B>,
    pub up_mat: &'a Matrix<B>,
    pub silu_prime: &'a Matrix<B>,
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub prod: &'a Matrix<B>,
    pub p_bf16: &'a [Bf16],
    pub prod_op_fp8: &'a [Fp8],
    pub prod_op_t: &'a Matrix<B>, // dff×S
    pub grad_n2: &'a [B],         // grad w.r.t. n2 (RMSNorm output)
    pub grad_n2_g: &'a [B],       // gate-leg contribution (revealed in the residual split)
    pub grad_gate: &'a Matrix<B>,
    pub grad_up: &'a Matrix<B>,
    pub grad_silu: &'a Matrix<B>,
    pub grad_prod: &'a Matrix<B>, // grad w.r.t. prod = silu⊙up
    pub grad_out: &'a Matrix<B>,  // grad w.r.t. M (produced, chains up)
    pub grad_w_gate: &'a [B],     // dm×dff
    pub grad_w_up: &'a [B],       // dm×dff
    pub grad_w_down: &'a [B],     // dff×dm
}

/// The per-sequence fp8-view weight claims a single MLP-block backward chain
/// produces (proj leg + forward leg for gate/up; the diamond leg for down).
/// In a BATCH these accumulate across sequences into the shared master cast.
pub struct MlpFp8Views {
    pub wgate_proj: EvalClaim<E>,
    pub wgate_fwd: EvalClaim<E>,
    pub wup_proj: EvalClaim<E>,
    pub wup_fwd: EvalClaim<E>,
    pub wdown: EvalClaim<E>,
}

/// Per-sequence (activation-side) proof pieces of the MLP-block backward chain —
/// everything EXCEPT the shared SGD updates and master casts, which are lifted to
/// the block/batch level. In a data-parallel batch this repeats B times.
pub struct MlpBwdChainProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gng_at: E,
    pub mm_gate_proj: MatmulVirtualProofExt,
    pub mm_up_proj: MatmulVirtualProofExt,
    pub bwd_down: BackwardMatmulProofExt,
    pub bwd_gate: BackwardMatmulProofExt,
    pub bwd_up: BackwardMatmulProofExt,
    pub gg_batch: BatchTwoProofExt,
    pub gu_batch: BatchTwoProofExt,
    pub dsilu: DsiluProofExt,
    pub dmul: DmulProofExt,
    pub mm_grad_h: MatmulVirtualProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub prod_operand: RescaleChainedDischarge<Bf16, Fp8>,
    pub prod_cast: CastProof<B, Bf16>,
    pub h_had: ChainedHadamardProofExt,
    pub silu_batch: BatchTwoProofExt,
    pub silu_lookup: ChainedLookupProof,
    pub gate_batch: BatchTwoProofExt,
    pub gate_cast: CastProof<B, Bf16>,
    pub mm_gate_fwd: MatmulVirtualProofExt,
    pub up_batch: BatchTwoProofExt,
    pub up_cast: CastProof<B, Bf16>,
    pub mm_up_fwd: MatmulVirtualProofExt,
    pub n2_op_batch: BatchTwoProofExt,
    pub rescale: RescaleChainedDischarge<Bf16, Fp8>,
    pub n2_cast: CastProof<B, Bf16>,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x2_batch: BatchTwoProofExt,
}

pub struct MlpFaithfulBwdSgdProofExt {
    // Shared (weight-side) — paid once per block regardless of batch size.
    pub sgd_down: SgdUpdateProofExt,
    pub sgd_gate: SgdUpdateProofExt,
    pub sgd_up: SgdUpdateProofExt,
    pub cast_gate: CastProof<B, Fp8>,
    pub cast_up: CastProof<B, Fp8>,
    pub cast_down: CastProof<B, Fp8>,
    // Per-sequence (activation-side) chain.
    pub chain: MlpBwdChainProofExt,
}

pub struct MlpFaithfulBwdSgdClaims {
    pub grad_out: EvalClaim<E>,
    pub x: EvalClaim<E>,
    /// #19 fused master ties: claims at each fp8-view point (proj, fwd — or the
    /// diamond leg for Wdown) + the SGD-split point. The committed master must
    /// be opened at EVERY point (multi-point opens share a column set).
    pub master_gate: Vec<EvalClaim<E>>,
    pub master_up: Vec<EvalClaim<E>>,
    pub master_down: Vec<EvalClaim<E>>,
}

/// The per-sequence (activation-side) MLP-block backward chain: consumes this
/// sequence's incoming grad_x claim + the three grad_W claims (from the shared
/// SGD split), and returns (grad_out, x) claims + the fp8-view weight claims
/// (which the caller ties to the committed masters via ONE cast per weight) +
/// the per-sequence proof pieces. This is the body that REPEATS per sequence in
/// a data-parallel batch; the SGD updates and master casts are lifted OUT (they
/// are shared once across the batch).
#[allow(clippy::type_complexity)]
pub fn prove_mlp_bwd_chain_ext(
    wit: &MlpFaithfulBwdSgdWitness<'_>,
    w: &MlpFaithfulBwdSgdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    gwd: &EvalClaim<E>, // grad_Wdown claim (from the SGD split)
    gwg: &EvalClaim<E>, // grad_Wgate claim
    gwu: &EvalClaim<E>, // grad_Wup claim
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MlpFp8Views, MlpBwdChainProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let (sm, sf) = (ns + nm, ns + nf);
    let scale = |c: &EvalClaim<E>, s: i32| EvalClaim { point: c.point.clone(), value: c.value * lift(crate::wide::pow2::<B>(s)) };

    // TOP: drms(grad_x) → grad_n2 + x #drms; residual split (reveal grad_n2_g).
    let (grad_n2_claim, x_drms, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_n2, wit.x2, wit.x2_real, &wit.rms2, ns, grad_x_claim, transcript);
    let gng_at = eval_base_at_ext(wit.grad_n2_g, &grad_n2_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gng_at));
    let gng = EvalClaim { point: grad_n2_claim.point.clone(), value: gng_at };
    let gnu = EvalClaim { point: grad_n2_claim.point.clone(), value: grad_n2_claim.value - gng_at };
    // proj backward (VIRTUAL, ·2^s cancels the operand rescale): grad_n2_leg·2^s = grad·Wᵀ.
    let (grad_gate_proj, wgate_t_c, mm_gate_proj) = crate::profile::timed("mlp.proj_mm", || prove_matmul_virtual_ext(wit.grad_gate, w.wgate_t_mat, &scale(&gng, w.s_gate), transcript));
    let wgate_fp8_proj = transpose_claim(&wgate_t_c, nm);
    let (grad_up_proj, wup_t_c, mm_up_proj) = crate::profile::timed("mlp.proj_mm", || prove_matmul_virtual_ext(wit.grad_up, w.wup_t_mat, &scale(&gnu, w.s_up), transcript));
    let wup_fp8_proj = transpose_claim(&wup_t_c, nm);

    // weight-grads (VIRTUAL): grad_Wdown = prod_opᵀ·grad_out; grad_Wgate/up = n2_opᵀ·grad.
    let un = |c: &EvalClaim<E>, s_a: i32| crate::stark::train::ext::operand_unscaled_claim(c, s_a);
    let (prod_op_1, grad_out_1, bwd_down) = prove_backward_matmul_ext(wit.prod_op_t, wit.grad_out, ns, &un(gwd, wit.s_a_prod), transcript);
    let (n2_op_1, grad_gate_wg, bwd_gate) = prove_backward_matmul_ext(wit.n2_op_t, wit.grad_gate, ns, &un(gwg, wit.s_a_n2), transcript);
    let (n2_op_2, grad_up_wg, bwd_up) = prove_backward_matmul_ext(wit.n2_op_t, wit.grad_up, ns, &un(gwu, wit.s_a_n2), transcript);
    // reconcile grad_gate/grad_up (proj = weight-grad).
    let (grad_gate_claim, gg_batch) = prove_batch_two_ext(&wit.grad_gate.evals, sf, &grad_gate_proj.point, grad_gate_proj.value, &grad_gate_wg.point, grad_gate_wg.value, transcript);
    let (grad_up_claim, gu_batch) = prove_batch_two_ext(&wit.grad_up.evals, sf, &grad_up_proj.point, grad_up_proj.value, &grad_up_wg.point, grad_up_wg.value, transcript);

    // diamond: d-silu, d-hadamard, grad_prod → grad_out (·2^s_down); batch grad_out (produced).
    let (grad_silu_claim, gate_claim_1, dsilu) = crate::profile::timed("mlp.dsilu", ||
        prove_dsilu_ext(wit.grad_silu, wit.silu_prime, wit.gate_field, wit.table_deriv, sf, &grad_gate_claim, transcript));
    let (grad_prod_claim, silu_claim_1, up_claim_1, dmul) = crate::profile::timed("mlp.dmul", ||
        prove_dmul_ext(wit.grad_prod, wit.silu, wit.up_mat, &grad_silu_claim, &grad_up_claim, transcript));
    let (grad_out_2, wdown_t_c, mm_grad_h) = crate::profile::timed("mlp.diamond_mm", || prove_matmul_virtual_ext(wit.grad_out, w.wdown_t_mat, &scale(&grad_prod_claim, w.s_down), transcript));
    let wdown_fp8_claim = transpose_claim(&wdown_t_c, nf);
    let (grad_out_claim, grad_out_batch) =
        prove_batch_two_ext(&wit.grad_out.evals, sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript);

    // forward closure (faithful casts + virtual weights). prod path.
    let (prod8_claim, prod_operand) = prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(wit.p_bf16, wit.s_a_prod, wit.prod_op_fp8, sf, &prod_op_1, transcript);
    let (prod_claim, prod_cast) = prove_chained_ext::<Bf16>(&wit.prod.evals, wit.p_bf16, sf, wit.prod_frac, &prod8_claim, transcript);
    let (silu_claim_2, up_claim_2, h_had) = prove_hadamard_chained_ext(wit.silu, wit.up_mat, &prod_claim, transcript);
    let (silu_claim, silu_batch) = prove_batch_two_ext(&wit.silu.evals, sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript);
    let (gate_claim_2, silu_lookup) = prove_lookup_chained_ext(wit.gate_field, sf, wit.silu_table, &silu_claim, transcript);
    let (gate_claim, gate_batch) = prove_batch_two_ext(wit.gate_field, sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript);
    let gate_frac = wide_frac(wit.s_a_n2, w.s_gate);
    let (gate_wide_claim, gate_cast) = prove_chained_ext::<Bf16>(wit.gate_wide, wit.g_bf16, sf, gate_frac, &gate_claim, transcript);
    let gate_p = unscale2(gate_wide_claim, wit.s_a_n2, w.s_gate);
    let (n2_op_3, wgate_fp8_fwd, mm_gate_fwd) = crate::profile::timed("mlp.fwd_mm", || prove_matmul_virtual_ext(wit.n2_op_mat, w.wgate_fp8_mat, &gate_p, transcript));
    let (up_claim, up_batch) = prove_batch_two_ext(&wit.up_mat.evals, sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript);
    let up_frac = wide_frac(wit.s_a_n2, w.s_up);
    let (up_wide_claim, up_cast) = prove_chained_ext::<Bf16>(wit.up_wide, wit.u_bf16, sf, up_frac, &up_claim, transcript);
    let up_p = unscale2(up_wide_claim, wit.s_a_n2, w.s_up);
    let (n2_op_4, wup_fp8_fwd, mm_up_fwd) = crate::profile::timed("mlp.fwd_mm", || prove_matmul_virtual_ext(wit.n2_op_mat, w.wup_fp8_mat, &up_p, transcript));
    let (n2_op_claim, n2_op_batch) = prove_batch_n_ext(&wit.n2_op_mat.evals, sm, &[n2_op_1, n2_op_2, n2_op_3, n2_op_4], transcript);
    let (n2_claim, rescale) = prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(wit.n2_bf16, wit.s_a_n2, wit.n2_op_fp8, sm, &n2_op_claim, transcript);
    let (wide_claim, n2_cast) = prove_chained_ext::<Bf16>(wit.n2_wide, wit.n2_bf16, sm, wit.frac_wide, &n2_claim, transcript);
    let (x_fwd, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x2, wit.x2_real, &wit.rms2, ns, &wide_claim, transcript);
    let (x_claim, x2_batch) = prove_batch_two_ext(wit.x2, sm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript);

    let views = MlpFp8Views {
        wgate_proj: wgate_fp8_proj, wgate_fwd: wgate_fp8_fwd,
        wup_proj: wup_fp8_proj, wup_fwd: wup_fp8_fwd,
        wdown: wdown_fp8_claim,
    };
    let chain = MlpBwdChainProofExt {
        drms, gng_at, mm_gate_proj, mm_up_proj, bwd_down, bwd_gate, bwd_up, gg_batch, gu_batch, dsilu, dmul, mm_grad_h,
        grad_out_batch, prod_operand, prod_cast, h_had, silu_batch, silu_lookup, gate_batch, gate_cast, mm_gate_fwd,
        up_batch, up_cast, mm_up_fwd, n2_op_batch, rescale, n2_cast, fwd_rmsnorm, x2_batch,
    };
    (grad_out_claim, x_claim, views, chain)
}

/// Prover for the faithful MLP block-backward-SGD unit. Now assembled from the
/// shared SGD splits + the per-sequence chain (`prove_mlp_bwd_chain_ext`) + the
/// shared master casts — the single-sequence case of the batched prover.
pub fn prove_mlp_faithful_bwd_sgd_ext(
    wit: &MlpFaithfulBwdSgdWitness<'_>,
    w: &MlpFaithfulBwdSgdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpFaithfulBwdSgdClaims, MlpFaithfulBwdSgdProofExt) {
    let (nm, nf) = (wit.n_model_vars, wit.n_ff_vars);
    let mf = w.master_frac;

    // SGD splits (shared / weight-side).
    let (master_down_2, gwd, sgd_down) = prove_sgd_update_ext(wit.grad_w_down, wit.lr, wdown_prime, transcript);
    let (master_gate_2, gwg, sgd_gate) = prove_sgd_update_ext(wit.grad_w_gate, wit.lr, wgate_prime, transcript);
    let (master_up_2, gwu, sgd_up) = prove_sgd_update_ext(wit.grad_w_up, wit.lr, wup_prime, transcript);

    // Per-sequence chain.
    let (grad_out_claim, x_claim, views, chain) =
        prove_mlp_bwd_chain_ext(wit, w, grad_x_claim, &gwd, &gwg, &gwu, transcript);

    // FUSED master ties (#19): ONE cast reveal per weight ties its fp8-view claims
    // (proj + fwd; the diamond leg for Wdown) to the committed master; the SGD-split
    // claim joins the list. Shared once across a batch.
    let (mut master_gate, cast_gate) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_gate, w.wgate_fp8, nm + nf, mf, &[views.wgate_proj.clone(), views.wgate_fwd.clone()], transcript)
    });
    master_gate.push(master_gate_2);
    let (mut master_up, cast_up) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_up, w.wup_fp8, nm + nf, mf, &[views.wup_proj.clone(), views.wup_fwd.clone()], transcript)
    });
    master_up.push(master_up_2);
    let (mut master_down, cast_down) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_down, w.wdown_fp8, nf + nm, mf, &[views.wdown.clone()], transcript)
    });
    master_down.push(master_down_2);

    (
        MlpFaithfulBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, master_gate, master_up, master_down },
        MlpFaithfulBwdSgdProofExt { sgd_down, sgd_gate, sgd_up, cast_gate, cast_up, cast_down, chain },
    )
}

pub struct MlpFaithfulBwdSgdVerify<'a> {
    pub silu_table: &'a Table<B>,
    pub table_deriv: &'a Table<B>,
    pub rms2: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub s_a_n2: i32,
    pub s_a_prod: i32,
    pub s_gate: i32,
    pub s_up: i32,
    pub s_down: i32,
    pub frac_wide: u32,
    pub prod_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
}

/// Verify mirror of `prove_mlp_bwd_chain_ext`: the per-sequence chain, given the
/// three grad_W claims (from the shared SGD split). Returns (grad_out, x) claims
/// + the fp8-view weight claims.
pub fn verify_mlp_bwd_chain_ext(
    p: &MlpFaithfulBwdSgdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    gwd: &EvalClaim<E>,
    gwg: &EvalClaim<E>,
    gwu: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpBwdChainProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, MlpFp8Views)> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // A5: on the faithful path both tables implement CONSTANT public specs (the
    // gate is a BF16 cast output). Challenge-free; transcript unchanged.
    let silu_spec = crate::stark::mlp::ext::faithful_silu_spec;
    bind_activation_tables(p.silu_table, p.table_deriv, &faithful_silu_prime_spec)?;
    let (sm, sf) = (ns + nm, ns + nf);
    let scale = |c: &EvalClaim<E>, s: i32| EvalClaim { point: c.point.clone(), value: c.value * lift(crate::wide::pow2::<B>(s)) };

    let (grad_n2_claim, x_drms) = verify_drmsnorm_matrix_chained_ext(&p.rms2, ns, grad_x_claim, transcript, &proof.drms)?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gng_at));
    let gng = EvalClaim { point: grad_n2_claim.point.clone(), value: proof.gng_at };
    let gnu = EvalClaim { point: grad_n2_claim.point.clone(), value: grad_n2_claim.value - proof.gng_at };
    let (grad_gate_proj, wgate_t_c) = verify_matmul_virtual_ext(ns, nf, nm, &scale(&gng, p.s_gate), transcript, &proof.mm_gate_proj)?;
    let wgate_fp8_proj = transpose_claim(&wgate_t_c, nm);
    let (grad_up_proj, wup_t_c) = verify_matmul_virtual_ext(ns, nf, nm, &scale(&gnu, p.s_up), transcript, &proof.mm_up_proj)?;
    let wup_fp8_proj = transpose_claim(&wup_t_c, nm);

    let un = |c: &EvalClaim<E>, s_a: i32| crate::stark::train::ext::operand_unscaled_claim(c, s_a);
    let (prod_op_1, grad_out_1) = verify_backward_matmul_ext(nf, ns, nm, &un(gwd, p.s_a_prod), transcript, &proof.bwd_down)?;
    let (n2_op_1, grad_gate_wg) = verify_backward_matmul_ext(nm, ns, nf, &un(gwg, p.s_a_n2), transcript, &proof.bwd_gate)?;
    let (n2_op_2, grad_up_wg) = verify_backward_matmul_ext(nm, ns, nf, &un(gwu, p.s_a_n2), transcript, &proof.bwd_up)?;
    let grad_gate_claim = verify_batch_two_ext(sf, &grad_gate_proj.point, grad_gate_proj.value, &grad_gate_wg.point, grad_gate_wg.value, transcript, &proof.gg_batch)?;
    let grad_up_claim = verify_batch_two_ext(sf, &grad_up_proj.point, grad_up_proj.value, &grad_up_wg.point, grad_up_wg.value, transcript, &proof.gu_batch)?;

    let (grad_silu_claim, gate_claim_1) = verify_dsilu_ext(sf, p.table_deriv, &faithful_silu_prime_spec, &grad_gate_claim, transcript, &proof.dsilu)?;
    let (grad_prod_claim, silu_claim_1, up_claim_1) = verify_dmul_ext(sf, &grad_silu_claim, &grad_up_claim, transcript, &proof.dmul)?;
    let (grad_out_2, wdown_t_c) = verify_matmul_virtual_ext(ns, nm, nf, &scale(&grad_prod_claim, p.s_down), transcript, &proof.mm_grad_h)?;
    let wdown_fp8_claim = transpose_claim(&wdown_t_c, nf);
    let grad_out_claim = verify_batch_two_ext(sm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript, &proof.grad_out_batch)?;

    let prod8_claim = verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&prod_op_1, sf, p.s_a_prod, transcript, &proof.prod_operand).ok()?;
    let prod_claim = verify_chained_ext::<Bf16>(&prod8_claim, sf, p.prod_frac, transcript, &proof.prod_cast).ok()?;
    let (silu_claim_2, up_claim_2) = verify_hadamard_chained_ext(&prod_claim, sf, transcript, &proof.h_had).ok()?;
    let silu_claim = verify_batch_two_ext(sf, &silu_claim_1.point, silu_claim_1.value, &silu_claim_2.point, silu_claim_2.value, transcript, &proof.silu_batch)?;
    let gate_claim_2 = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_claim, sf, p.silu_table, &silu_spec, transcript, &proof.silu_lookup,
    )?;
    let gate_claim = verify_batch_two_ext(sf, &gate_claim_1.point, gate_claim_1.value, &gate_claim_2.point, gate_claim_2.value, transcript, &proof.gate_batch)?;
    let gate_frac = wide_frac(p.s_a_n2, p.s_gate);
    let gate_wide_claim = verify_chained_ext::<Bf16>(&gate_claim, sf, gate_frac, transcript, &proof.gate_cast).ok()?;
    let gate_p = unscale2(gate_wide_claim, p.s_a_n2, p.s_gate);
    let (n2_op_3, wgate_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nf, &gate_p, transcript, &proof.mm_gate_fwd)?;
    let up_claim = verify_batch_two_ext(sf, &up_claim_1.point, up_claim_1.value, &up_claim_2.point, up_claim_2.value, transcript, &proof.up_batch)?;
    let up_frac = wide_frac(p.s_a_n2, p.s_up);
    let up_wide_claim = verify_chained_ext::<Bf16>(&up_claim, sf, up_frac, transcript, &proof.up_cast).ok()?;
    let up_p = unscale2(up_wide_claim, p.s_a_n2, p.s_up);
    let (n2_op_4, wup_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nf, &up_p, transcript, &proof.mm_up_fwd)?;
    let n2_op_claim = verify_batch_n_ext(sm, &[n2_op_1, n2_op_2, n2_op_3, n2_op_4], transcript, &proof.n2_op_batch)?;
    let n2_claim = verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&n2_op_claim, sm, p.s_a_n2, transcript, &proof.rescale).ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n2_claim, sm, p.frac_wide, transcript, &proof.n2_cast).ok()?;
    let x_fwd = verify_rmsnorm_matrix_chained_ext(&p.rms2, ns, &wide_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_claim = verify_batch_two_ext(sm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript, &proof.x2_batch)?;

    let views = MlpFp8Views {
        wgate_proj: wgate_fp8_proj, wgate_fwd: wgate_fp8_fwd,
        wup_proj: wup_fp8_proj, wup_fwd: wup_fp8_fwd, wdown: wdown_fp8_claim,
    };
    Some((grad_out_claim, x_claim, views))
}

/// Verifier for `prove_mlp_faithful_bwd_sgd_ext`. Returns (grad_M, x, masters).
pub fn verify_mlp_faithful_bwd_sgd_ext(
    p: &MlpFaithfulBwdSgdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpFaithfulBwdSgdProofExt,
) -> Option<MlpFaithfulBwdSgdClaims> {
    let (nm, nf) = (p.n_model_vars, p.n_ff_vars);
    let mf = p.master_frac;

    let (master_down_2, gwd) = verify_sgd_update_ext(p.lr, wdown_prime, transcript, &proof.sgd_down);
    let (master_gate_2, gwg) = verify_sgd_update_ext(p.lr, wgate_prime, transcript, &proof.sgd_gate);
    let (master_up_2, gwu) = verify_sgd_update_ext(p.lr, wup_prime, transcript, &proof.sgd_up);

    let (grad_out_claim, x_claim, views) =
        verify_mlp_bwd_chain_ext(p, grad_x_claim, &gwd, &gwg, &gwu, transcript, &proof.chain)?;

    let mut master_gate = crate::cast::verify_chained_multi_ext::<Fp8>(&[views.wgate_proj, views.wgate_fwd], nm + nf, mf, transcript, &proof.cast_gate).ok()?;
    master_gate.push(master_gate_2);
    let mut master_up = crate::cast::verify_chained_multi_ext::<Fp8>(&[views.wup_proj, views.wup_fwd], nm + nf, mf, transcript, &proof.cast_up).ok()?;
    master_up.push(master_up_2);
    let mut master_down = crate::cast::verify_chained_multi_ext::<Fp8>(&[views.wdown], nf + nm, mf, transcript, &proof.cast_down).ok()?;
    master_down.push(master_down_2);

    Some(MlpFaithfulBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, master_gate, master_up, master_down })
}

// ---------------------------------------------------------------------------
// BATCHED (data-parallel) MLP block SGD step. The exact analog of a real
// training step over B sequences: the fp32 masters are cast to fp8 ONCE, all B
// sequences run forward+backward against the SAME fp8 weights, the per-sequence
// weight-gradients SUM into ONE weight update (master' = master − lr·Σ_b grad_b),
// and each master opens once at the union of the B sequences' fp8-view points +
// the single shared SGD point. So the weight-side work (3 SGD splits + 3 master
// casts) is paid ONCE regardless of B, while the activation-side chain repeats B
// times — exactly the batch economy a real prover would see. B=1 reproduces
// `prove_mlp_faithful_bwd_sgd_ext` bit-for-bit (same transcript).
// ---------------------------------------------------------------------------

pub struct MlpFaithfulBwdSgdBatchedClaims {
    pub grad_out: Vec<EvalClaim<E>>, // per-sequence (chains up to the next block)
    pub x: Vec<EvalClaim<E>>,        // per-sequence block-input activation
    /// #19-fused master claim LISTS, now over the whole batch: gate/up hold
    /// 2·B fp8-view points (per seq: proj, fwd) + the shared SGD point; down
    /// holds B diamond-leg points + the shared SGD point.
    pub master_gate: Vec<EvalClaim<E>>,
    pub master_up: Vec<EvalClaim<E>>,
    pub master_down: Vec<EvalClaim<E>>,
}

pub struct MlpFaithfulBwdSgdBatchedProofExt {
    // Shared (weight-side) — paid ONCE for the whole batch.
    pub sgd_down: SgdUpdateBatchedProofExt,
    pub sgd_gate: SgdUpdateBatchedProofExt,
    pub sgd_up: SgdUpdateBatchedProofExt,
    pub cast_gate: CastProof<B, Fp8>,
    pub cast_up: CastProof<B, Fp8>,
    pub cast_down: CastProof<B, Fp8>,
    // Per-sequence (activation-side) chains — one per sequence in the batch.
    pub chains: Vec<MlpBwdChainProofExt>,
}

/// Prover for the data-parallel batched MLP block SGD step. `wits[b]` is
/// sequence b's faithful backward witness (its own grad_W_b in `grad_w_*`);
/// `w` holds the SHARED masters/fp8 weights; `grad_x_claims[b]` is sequence b's
/// incoming grad. `w*_prime` are the shared post-update master claims (about
/// master' = master − lr·Σ_b grad_b). Returns per-sequence (grad_out, x) claims
/// + the shared master claim lists.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_faithful_bwd_sgd_batched_ext(
    wits: &[MlpFaithfulBwdSgdWitness<'_>],
    w: &MlpFaithfulBwdSgdWeights<'_>,
    grad_x_claims: &[EvalClaim<E>],
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (MlpFaithfulBwdSgdBatchedClaims, MlpFaithfulBwdSgdBatchedProofExt) {
    let bsz = wits.len();
    assert!(bsz > 0, "batch must be non-empty");
    assert_eq!(grad_x_claims.len(), bsz, "one grad_x claim per sequence");
    let (nm, nf) = (wits[0].n_model_vars, wits[0].n_ff_vars);
    let mf = w.master_frac;
    let lr = wits[0].lr;

    // Batched SGD splits (shared): master' = master − lr·Σ_b grad_b.
    let grads_down: Vec<&[B]> = wits.iter().map(|wt| wt.grad_w_down).collect();
    let grads_gate: Vec<&[B]> = wits.iter().map(|wt| wt.grad_w_gate).collect();
    let grads_up: Vec<&[B]> = wits.iter().map(|wt| wt.grad_w_up).collect();
    let (master_down_2, gwd_seq, sgd_down) = prove_sgd_update_batched_ext(&grads_down, lr, wdown_prime, transcript);
    let (master_gate_2, gwg_seq, sgd_gate) = prove_sgd_update_batched_ext(&grads_gate, lr, wgate_prime, transcript);
    let (master_up_2, gwu_seq, sgd_up) = prove_sgd_update_batched_ext(&grads_up, lr, wup_prime, transcript);

    // Per-sequence chains.
    let mut grad_outs = Vec::with_capacity(bsz);
    let mut xs = Vec::with_capacity(bsz);
    let mut views_all = Vec::with_capacity(bsz);
    let mut chains = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (go, x, views, chain) =
            prove_mlp_bwd_chain_ext(&wits[i], w, &grad_x_claims[i], &gwd_seq[i], &gwg_seq[i], &gwu_seq[i], transcript);
        grad_outs.push(go);
        xs.push(x);
        views_all.push(views);
        chains.push(chain);
    }

    // Master casts (shared): ONE reveal per weight ties ALL B sequences' fp8-view
    // claims to the committed master; the shared SGD claim joins the list.
    let mut gate_views = Vec::with_capacity(2 * bsz);
    let mut up_views = Vec::with_capacity(2 * bsz);
    let mut down_views = Vec::with_capacity(bsz);
    for v in &views_all {
        gate_views.push(v.wgate_proj.clone());
        gate_views.push(v.wgate_fwd.clone());
        up_views.push(v.wup_proj.clone());
        up_views.push(v.wup_fwd.clone());
        down_views.push(v.wdown.clone());
    }
    let (mut master_gate, cast_gate) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_gate, w.wgate_fp8, nm + nf, mf, &gate_views, transcript)
    });
    master_gate.push(master_gate_2);
    let (mut master_up, cast_up) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_up, w.wup_fp8, nm + nf, mf, &up_views, transcript)
    });
    master_up.push(master_up_2);
    let (mut master_down, cast_down) = crate::profile::timed("mlp.master_cast", || {
        crate::cast::prove_chained_multi_ext::<Fp8>(w.master_down, w.wdown_fp8, nf + nm, mf, &down_views, transcript)
    });
    master_down.push(master_down_2);

    (
        MlpFaithfulBwdSgdBatchedClaims { grad_out: grad_outs, x: xs, master_gate, master_up, master_down },
        MlpFaithfulBwdSgdBatchedProofExt { sgd_down, sgd_gate, sgd_up, cast_gate, cast_up, cast_down, chains },
    )
}

/// Task #6 batched-reveal HARVEST: emit this MLP block's cast reveals in EXACT
/// prove-order (mirrors `prove_mlp_faithful_bwd_sgd_batched_ext`), WITHOUT
/// proving — the per-seq activation casts (prod, gate, up, n2) for every
/// sequence, THEN the shared master casts (gate, up, down). The rescale/hadamard/
/// lookup casts in the chain are on other absorb paths and are NOT included.
/// Byte-identical to what the prover absorbs (gated). Appends to `out`.
pub(crate) fn harvest_mlp_faithful_bwd_sgd_batched(
    wits: &[MlpFaithfulBwdSgdWitness<'_>],
    w: &MlpFaithfulBwdSgdWeights<'_>,
    out: &mut Vec<(Vec<u8>, usize)>,
) {
    use crate::cast::harvest_chained_reveal;
    let mf = w.master_frac;
    for wit in wits {
        out.push(harvest_chained_reveal::<Bf16>(&wit.prod.evals, wit.p_bf16, wit.prod_frac));
        out.push(harvest_chained_reveal::<Bf16>(wit.gate_wide, wit.g_bf16, wide_frac(wit.s_a_n2, w.s_gate)));
        out.push(harvest_chained_reveal::<Bf16>(wit.up_wide, wit.u_bf16, wide_frac(wit.s_a_n2, w.s_up)));
        out.push(harvest_chained_reveal::<Bf16>(wit.n2_wide, wit.n2_bf16, wit.frac_wide));
    }
    out.push(harvest_chained_reveal::<Fp8>(w.master_gate, w.wgate_fp8, mf));
    out.push(harvest_chained_reveal::<Fp8>(w.master_up, w.wup_fp8, mf));
    out.push(harvest_chained_reveal::<Fp8>(w.master_down, w.wdown_fp8, mf));
}

/// Verifier for the batched MLP block SGD step. `ps[b]` is sequence b's verify
/// params — the fp8-activation scales (`s_a_n2`, `s_a_prod`, `frac_wide`,
/// `prod_frac`, `rms2`) are data-dependent per sequence, so one struct per
/// sequence; the shared parts (`lr`, `master_frac`, dims) are taken from `ps[0]`.
pub fn verify_mlp_faithful_bwd_sgd_batched_ext(
    ps: &[MlpFaithfulBwdSgdVerify<'_>],
    grad_x_claims: &[EvalClaim<E>],
    wgate_prime: &EvalClaim<E>,
    wup_prime: &EvalClaim<E>,
    wdown_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpFaithfulBwdSgdBatchedProofExt,
) -> Option<MlpFaithfulBwdSgdBatchedClaims> {
    let n_batch = ps.len();
    if n_batch == 0 || grad_x_claims.len() != n_batch || proof.chains.len() != n_batch {
        return None;
    }
    let (nm, nf) = (ps[0].n_model_vars, ps[0].n_ff_vars);
    let (mf, lr) = (ps[0].master_frac, ps[0].lr);

    let (master_down_2, gwd_seq) = verify_sgd_update_batched_ext(n_batch, lr, wdown_prime, transcript, &proof.sgd_down)?;
    let (master_gate_2, gwg_seq) = verify_sgd_update_batched_ext(n_batch, lr, wgate_prime, transcript, &proof.sgd_gate)?;
    let (master_up_2, gwu_seq) = verify_sgd_update_batched_ext(n_batch, lr, wup_prime, transcript, &proof.sgd_up)?;

    let mut grad_outs = Vec::with_capacity(n_batch);
    let mut xs = Vec::with_capacity(n_batch);
    let mut views_all = Vec::with_capacity(n_batch);
    for i in 0..n_batch {
        let (go, x, views) =
            verify_mlp_bwd_chain_ext(&ps[i], &grad_x_claims[i], &gwd_seq[i], &gwg_seq[i], &gwu_seq[i], transcript, &proof.chains[i])?;
        grad_outs.push(go);
        xs.push(x);
        views_all.push(views);
    }

    let mut gate_views = Vec::with_capacity(2 * n_batch);
    let mut up_views = Vec::with_capacity(2 * n_batch);
    let mut down_views = Vec::with_capacity(n_batch);
    for v in views_all {
        gate_views.push(v.wgate_proj);
        gate_views.push(v.wgate_fwd);
        up_views.push(v.wup_proj);
        up_views.push(v.wup_fwd);
        down_views.push(v.wdown);
    }
    let mut master_gate = crate::cast::verify_chained_multi_ext::<Fp8>(&gate_views, nm + nf, mf, transcript, &proof.cast_gate).ok()?;
    master_gate.push(master_gate_2);
    let mut master_up = crate::cast::verify_chained_multi_ext::<Fp8>(&up_views, nm + nf, mf, transcript, &proof.cast_up).ok()?;
    master_up.push(master_up_2);
    let mut master_down = crate::cast::verify_chained_multi_ext::<Fp8>(&down_views, nf + nm, mf, transcript, &proof.cast_down).ok()?;
    master_down.push(master_down_2);

    Some(MlpFaithfulBwdSgdBatchedClaims { grad_out: grad_outs, x: xs, master_gate, master_up, master_down })
}

#[cfg(test)]
mod tests;
