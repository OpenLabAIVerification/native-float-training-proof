//! STARK bet, WS4: the commit-nothing mixed MLP spine on EXTENSION challenges.
//!
//! The extension-challenge counterpart of `stark::mlp::base::prove_mlp_spine_mixed`:
//! the WITNESS stays in base Goldilocks, but every Fiat–Shamir challenge is in
//! GF(p²), so each reduction's Schwartz–Zippel error is ~2^-127. It reuses the
//! extension reductions built for the base+ext split — `cast::*_ext`,
//! `hadamard::prove_chained_ext`, `stark::attn::ext::prove_lookup_chained_ext` —
//! plus the extension weight matmul here (`prove_chained_matmul_ext`), whose
//! only PCS cost is opening the committed weight at a GF(p²) point via
//! `LigeroPcs::open_ext`.
//!
//! Concrete on `LigeroPcs`/Goldilocks (the STARK-bet backend): the extension
//! anchor open is the Ligero base-commit / GF(p²)-point open, so the whole spine
//! is curve-free and runs the full decode MLP — operand casts, FP8 matmuls,
//! homomorphic unscales, output casts, SwiGLU — on extension challenges.

use crate::bf16::Bf16;
use crate::cast::{self, CastProof, RescaleProof};
use crate::fp8::Fp8;
use crate::stark::mlp::base::MlpSpineWitness;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::hadamard::{self, ChainedHadamardProofExt};
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs};
use crate::lookup::{ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::ext::prove_lookup_chained_ext;
use crate::sumcheck_ext::{self, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{One, Zero};
use rayon::prelude::*;

// **MOVED to `zkml_reduction::stark::mlp::ext`** — this module's VERIFIER half
// (TCB_SPLIT_MAP.md §5.2 step 5). Re-exported under the old paths.
pub use zkml_reduction::stark::mlp::ext::{
    verify_chained_matmul_ext, verify_chained_matmul_fused_ext, verify_mlp_spine_mixed_ext,
    ChainedMatmulExtProof, MlpSpineProofExt, MlpSpineVerifyWeightsExt,
};
pub(crate) use zkml_reduction::stark::mlp::ext::{eq_weights_ext, lift, unscale_ext, wide_frac};

type B = Goldilocks;
type E = Goldilocks2;

// **MOVED to `zkml_reduction::stark::mlp::ext`** — the Goldilocks twin of the
// SiLU derivation; see `crate::stark::mlp::base` for the argument.
pub use zkml_reduction::stark::mlp::ext::{
    faithful_silu_spec, FAITHFUL_SILU_FRAC, FAITHFUL_SILU_MAG_BITS,
};




// ---------------------------------------------------------------------------
// Extension weight matmul: C = A·B, B the committed weight (base, opened at a
// GF(p²) point via open_ext), A virtual. Consumes a GF(p²) C-claim, returns the
// A-claim. Mirrors `stark::mlp::base::prove_chained_matmul`.
// ---------------------------------------------------------------------------


pub fn prove_chained_matmul_ext(
    pcs: &LigeroPcs,
    a: &Matrix<B>,
    b: &Matrix<B>,
    b_prover: &LigeroProverState<B>,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, ChainedMatmulExtProof) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights_ext(r_i);
    let eq_bcol = eq_weights_ext(r_j);
    // Restrict A by r_i and B (the 2^(row+col) weight) by r_j. The B restriction
    // is the O(n_k·b_cols) hot path (2^24 for MLP weights); parallelize over k.
    // Restrict A by r_i (operand; small — a_rows=1 in decode) on CPU.
    let f: Vec<E> = crate::profile::timed("ext.mm.restrict", || {
        (0..n_k).into_par_iter().map(|k| (0..a_rows).fold(E::zero(), |s, i| s + eq_row[i] * lift(a.get(i, k)))).collect()
    });
    // Restrict B by r_j (the 2^24 committed weight; the hot path). GPU via the
    // resident handle when present (only eq transfers), else CPU.
    let cpu_g = || -> Vec<E> {
        crate::profile::timed("ext.mm.restrict", || {
            (0..n_k)
                .into_par_iter()
                .map(|k| (0..b_cols).fold(E::zero(), |s, j| s + eq_bcol[j] * lift(b.get(k, j))))
                .collect()
        })
    };
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    let g: Vec<E> = match &b_prover.gpu_msg {
        Some(h) => crate::profile::timed("ext.mm.restrict.gpu", || {
            h.restrict(&eq_bcol, n_k, b_cols, false).expect("gpu weight restrict")
        }),
        None => cpu_g(),
    };
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let g: Vec<E> = cpu_g();
    // On-device GF(p²) sum-check when the contraction is large enough that the
    // GPU beats the CPU (measured crossover ~2¹³; below it the per-round launch
    // latency dominates the tiny fold). Bit-exact with `prove_ext`, so the proof
    // verifies identically. (`prove_ext_gpu_matches_cpu_bitexact`.)
    let (sum, sumcheck, k_point, a_final, b_final) = crate::profile::timed("ext.mm.sumcheck", || {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            if n_k >= (1 << 13) {
                // ZKML-DISPATCH-UNREGISTERED: the HOST prover family
                // (`stark_*`), whose scopes are `ext.*` and not in
                // `TRAIN_LEAF_PREFIXES`. The resident twin is `res.sumcheck`.
                crate::gpu_ntt::prove_ext_gpu(&f, &g, transcript)
            } else {
                sumcheck_ext::prove_ext(&f, &g, transcript)
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            sumcheck_ext::prove_ext(&f, &g, transcript)
        }
    });
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    let b_open_point: Vec<E> = r_j.iter().chain(&k_point).copied().collect();
    let (b_val, b_proof) = crate::profile::timed("ext.mm.open", || pcs.open_ext(b_prover, &b_open_point, transcript));
    debug_assert_eq!(b_val, b_final, "open_ext eval must equal sumcheck b_final");

    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    (EvalClaim { point: a_point, value: a_final }, ChainedMatmulExtProof { sumcheck, a_final, b_final, b_proof })
}


// ---------------------------------------------------------------------------
// Fused (column-slice) weight matmul: the per-head weight `b` is one slice of a
// FUSED commitment stacking many heads' weights as `fused[h*weight_len + i] =
// b_h[i]` (head index in the HIGH bits). The sumcheck runs on the per-head slice
// `b` exactly as `prove_chained_matmul_ext`, but the anchor open targets the
// fused commitment at `[b_open_point ++ head_bits]` — so ALL heads of a layer are
// committed ONCE (one Merkle tree) instead of once per head. `head_prefix` is the
// head index as little-endian GF(p²) bits (0/1). Cuts the weight-commit COUNT
// (matters for training, where the commit is not amortized across tokens).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn prove_chained_matmul_fused_ext(
    pcs: &LigeroPcs,
    a: &Matrix<B>,
    b: &Matrix<B>,
    fused_prover: &LigeroProverState<B>,
    head_prefix: &[E],
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, ChainedMatmulExtProof) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights_ext(r_i);
    let eq_bcol = eq_weights_ext(r_j);
    let f: Vec<E> = (0..n_k).map(|k| (0..a_rows).fold(E::zero(), |s, i| s + eq_row[i] * lift(a.get(i, k)))).collect();
    let g: Vec<E> = (0..n_k).map(|k| (0..b_cols).fold(E::zero(), |s, j| s + eq_bcol[j] * lift(b.get(k, j)))).collect();
    let (sum, sumcheck, k_point, a_final, b_final) = sumcheck_ext::prove_ext(&f, &g, transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    // Fused open: [weight cols(r_j) ++ contraction(k_point) ++ head bits].
    let fused_point: Vec<E> = r_j.iter().chain(&k_point).chain(head_prefix).copied().collect();
    let (b_val, b_proof) = crate::profile::timed("ext.mm.open", || pcs.open_ext(fused_prover, &fused_point, transcript));
    debug_assert_eq!(b_val, b_final, "fused open eval must equal sumcheck b_final");

    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    (EvalClaim { point: a_point, value: a_final }, ChainedMatmulExtProof { sumcheck, a_final, b_final, b_proof })
}


// ---------------------------------------------------------------------------
// The full mixed MLP spine on extension challenges.
// ---------------------------------------------------------------------------

pub struct MlpSpineWeightsExt<'a> {
    pub w_gate: &'a Matrix<B>,
    pub wgate_prover: &'a LigeroProverState<B>,
    pub wgate_c: &'a LigeroCommitment,
    pub s_gate: i32,
    pub w_up: &'a Matrix<B>,
    pub wup_prover: &'a LigeroProverState<B>,
    pub wup_c: &'a LigeroCommitment,
    pub s_up: i32,
    pub w_down: &'a Matrix<B>,
    pub wdown_prover: &'a LigeroProverState<B>,
    pub wdown_c: &'a LigeroCommitment,
    pub s_down: i32,
}



/// Prover: consume the (GF(p²)) `m_claim`, return the two n2_op claims (gate +
/// up paths) for the caller to open against the committed FP8 operand.
pub fn prove_mlp_spine_mixed_ext(
    pcs: &LigeroPcs,
    wit: &MlpSpineWitness<'_, B>,
    w: &MlpSpineWeightsExt<'_>,
    table: &Table<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_ff_vars: usize,
    m_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> ((EvalClaim<E>, EvalClaim<E>), MlpSpineProofExt) {
    // Multi-row (S-query) support: every intermediate is S×(dm|dff), so its
    // reduction arity is `n_s_vars + dm/dff vars`. `n_s_vars = 0` is the decode
    // single-row case. Weight matmuls read the operand's row count from the
    // matrix (n2_op/prod_op must carry n_row_vars = n_s_vars).
    let sm = n_s_vars + n_model_vars;
    let sf = n_s_vars + n_ff_vars;
    MultilinearPcs::<B>::absorb_commitment(pcs, w.wgate_c, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, w.wup_c, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, w.wdown_c, transcript);

    // down: m = round( (prod_op @ Wdown) * 2^-(s_a_prod+s_down) ).
    let down_frac = wide_frac(wit.s_a_prod, w.s_down);
    let (down_wide_claim, down_cast) = crate::profile::timed("ext.cast", || {
        cast::prove_chained_ext::<Bf16>(wit.down_wide, wit.down_out, sm, down_frac, m_claim, transcript)
    });
    let p_down_claim = unscale_ext(down_wide_claim, wit.s_a_prod, w.s_down);
    let (prod_op_claim, down_matmul) =
        prove_chained_matmul_ext(pcs, wit.prod_op, w.w_down, w.wdown_prover, &p_down_claim, transcript);

    // prod_op = round(prod8 * 2^s_a_prod)  (operand cast, BF16 -> FP8).
    let (prod8_claim, prod_operand) = crate::profile::timed("ext.cast", || {
        cast::prove_rescale_chained_ext::<Bf16, Fp8>(wit.prod8, wit.s_a_prod, wit.prod_op_fp8, sf, &prod_op_claim, transcript)
    });
    // prod8 = round(prod).
    let (prod_claim, prod_cast) = crate::profile::timed("ext.cast", || {
        cast::prove_chained_ext::<Bf16>(&wit.prod.evals, wit.prod8, sf, wit.prod_frac, &prod8_claim, transcript)
    });
    // prod = silu (x) up.
    let (silu_claim, up_out_claim, hadamard) = hadamard::prove_chained_ext(wit.silu, wit.up_mat, &prod_claim, transcript);
    // silu = table[gate].
    let (gate_out_claim, lookup) = crate::profile::timed("ext.lookup", || {
        prove_lookup_chained_ext(wit.gate_field, sf, table, &silu_claim, transcript)
    });

    // gate: gate_out = round( (n2_op @ Wgate) * 2^-(s_a_n2+s_gate) ).
    let gate_frac = wide_frac(wit.s_a_n2, w.s_gate);
    let (gate_wide_claim, gate_cast) = crate::profile::timed("ext.cast", || {
        cast::prove_chained_ext::<Bf16>(wit.gate_wide, wit.gate_out, sf, gate_frac, &gate_out_claim, transcript)
    });
    let gate_p_claim = unscale_ext(gate_wide_claim, wit.s_a_n2, w.s_gate);
    let (n2_a, gate_matmul) = prove_chained_matmul_ext(pcs, wit.n2_op, w.w_gate, w.wgate_prover, &gate_p_claim, transcript);

    // up: up_out = round( (n2_op @ Wup) * 2^-(s_a_n2+s_up) ).
    let up_frac = wide_frac(wit.s_a_n2, w.s_up);
    let (up_wide_claim, up_cast) = crate::profile::timed("ext.cast", || {
        cast::prove_chained_ext::<Bf16>(wit.up_wide, wit.up_out, sf, up_frac, &up_out_claim, transcript)
    });
    let up_p_claim = unscale_ext(up_wide_claim, wit.s_a_n2, w.s_up);
    let (n2_b, up_matmul) = prove_chained_matmul_ext(pcs, wit.n2_op, w.w_up, w.wup_prover, &up_p_claim, transcript);

    (
        (n2_a, n2_b),
        MlpSpineProofExt {
            down_cast, down_matmul, prod_operand, prod_cast, hadamard, lookup, gate_cast, gate_matmul, up_cast,
            up_matmul,
        },
    )
}


#[cfg(test)]
mod tests;

#[cfg(test)]
mod silu_spec_tests;
