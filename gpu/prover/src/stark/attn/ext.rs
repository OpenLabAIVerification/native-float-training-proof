//! STARK bet, WS4: the commit-nothing attention inner spine on EXTENSION
//! challenges.
//!
//! This is the base+ext split promised in `archive:soundness`: the WITNESS stays in
//! base Goldilocks (where the FP8 integers live and where the anchors are
//! committed), but every Fiat–Shamir challenge is drawn from GF(p²), so each
//! reduction's Schwartz–Zippel error is ~deg/p² ≈ 2^-127 instead of the base
//! field's ~2^-63. It mirrors `stark::attn::base` reduction-for-reduction; the only
//! change is the challenge field, which turns each `EvalClaim<Goldilocks>` into
//! an `EvalClaim<Goldilocks2>` (the `EvalClaim` struct is now field-generic).
//!
//! The whole spine is PCS-free (pure sum-check + a perm-reveal lookup), so it
//! runs end-to-end here without any extension PCS: the three returned anchor
//! claims are at extension points, checked in the test by evaluating the base
//! witness MLE at that extension point — exactly what an extension PCS open
//! would later certify.
//!
//! Two engine facts make this cheap and clean:
//!   - `sum_virtual` keeps its dominant round-0 pass in BASE (the exp vector is
//!     base; only the challenges are extension) via `sumcheck_ext::prove`.
//!   - the softmax lookup draws NO challenges (perm revealed, table public), so
//!     it is just base-MLE-at-extension-point evaluation (`eval_base_at_ext`).
//! Only the two bilinear matmuls (QKᵀ, AV) and the batch run fully in the
//! extension (`sumcheck_ext::prove_ext`), because their restricted operands are
//! extension-valued once the incoming claim point is extension.
//!
//! # The lookup TABLE is prover-supplied, and used to be trusted
//!
//! "the table is public" is the assumption the whole lookup reduction rests on,
//! and on the MLP paths it was simply false: the table ships WITH the proof
//! (`resident::mlp::sound::silu_table_for` derives it from the witness's own gate
//! values), and `verify_lookup_chained_ext` never compared `outputs[j]` to any
//! spec of `inputs[j]`. Executed consequence (2026-07-26): a prover that runs
//! the T7 backward with an all-zero "SiLU derivative" table produces a
//! `grad_Wgate` that is identically zero and the MLP-backward spine VERIFIES —
//! a proven SGD step in which the gate weight is silently never updated; and
//! the forward MLP half verifies with a constant-42 "SiLU". Same class as the
//! forged exponential table (an INVERTED softmax) that `stark::layer_ext` closed
//! with `canonical_attn_exp`.
//!
//! [`verify_lookup_chained_spec_ext`] is the sound entry point: it takes the
//! public pointwise spec as a parameter and, via [`check_table_spec`],
//! recomputes `outputs` from `inputs` through it and rejects a table whose
//! inputs are not strictly increasing. [`tables_share_alphabet`] ties a
//! forward table to its backward derivative table, which nothing else does.
//! [`verify_lookup_chained_ext`] is kept for the two callers whose table is
//! bound otherwise, and is documented as unsound for everyone else.
//!
//! # THIS module's own softmax table was the last unbound one (2026-07-27)
//!
//! [`verify_softmax_chained_ext`] — the exp lookup of the inner attention
//! spine, reached from `stark_block_ext::verify_attention_block_ext` — was the
//! sibling nobody grepped for when `stark::layer_ext` was fixed: same
//! prover-supplied exp table, same total absence of a check that it is the
//! exponential. Executed and ACCEPTED (gate
//! `attention_inner_ext_exp_table_must_be_the_exponential`): a table placing all
//! the attention mass on the LOWEST-scoring key, with `exp`/`Σexp`/`r`/`P`/`O`
//! all rebuilt from it, verifies with the q/Kᵀ/V anchors still opening against
//! the honest committed witness. It is now bound, verifier-side, by:
//!   * `stark::layer_ext::canonical_attn_exp` recomputed element-wise over the
//!     vector the revealed `perm` gathers — the table is derived, not chosen;
//!   * the lookup's existing POST-REVEAL point (`post_reveal_lookup_point`,
//!     inside [`verify_lookup_chained_ext`]), which pins that gathered vector to
//!     the true scores as a VECTOR; plus [`absorb_table`], which puts the table
//!     in the transcript so it is fixed before that point is squeezed;
//!   * the normalizer, which needed nothing new here: unlike `stark::layer_ext`'s
//!     requant (where `D` was a free public parameter and had to be tied to
//!     `Σⱼ outputs[perm[j]]` by hand), `Σexp` on this path is already the value
//!     of a sum-check over the exp vector and is fed to the lookup through the
//!     two-point batch, so it cannot be anything else.
//! Not bound, on either path: the digit tables (`wide_exp::WideExpTables`,
//! trusted public data) and the fixed-point scale, derived from the scores by
//! `stark::layer_ext::scaled_frac` rather than declared — both fidelity items,
//! not forgeries. `stark::wide_exp_ext` (`resident::attn::sound`) remains the
//! sound-by-construction alternative.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::lookup::{self, ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::base::AttnInnerWitness;
use crate::sumcheck_ext::{self, eval_base_at_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{One, Zero};
use rayon::prelude::*;

// **MOVED to `zkml_reduction::stark::attn::ext`** — this module's VERIFIER half
// (TCB_SPLIT_MAP.md §5.2 step 5): fifteen `verify_*`, the proof structs their
// signatures name, the Fiat-Shamir absorbs that DEFINE this family's transcript
// image, and the table-spec checks. Re-exported under their old paths, so every
// caller in `zkml-proto` — `stark::mlp::ext`, `stark::train::ext`, `stark::norm`,
// `resident::reduce`, `logup` — is untouched.
pub use zkml_reduction::stark::attn::ext::{
    check_table_spec, tables_share_alphabet, verify_attention_inner_ext, verify_batch_n_core_ext,
    verify_batch_slots_collapsed_ext,
    verify_batch_n_ext, verify_batch_n_multi_ext, verify_batch_two_ext, verify_batch_two_multi_ext,
    verify_gen_rope_chained_ext, verify_lookup_chained_spec_ext,
    verify_matmul_public_b_ext, verify_matmul_virtual_batch_ext, verify_matmul_virtual_core_ext,
    verify_matmul_virtual_ext, verify_softmax_chained_ext, verify_sum_virtual_ext,
    AttnInnerProofExt, BatchNMultiProofExt, BatchTwoMultiProofExt, BatchTwoProofExt,
    GenRopeProofExt, MatmulPublicBProofExt, MatmulVirtualBatchProofExt, MatmulVirtualProofExt,
    SoftmaxChainedProofExt, TableSpec,
};
// The `S` leaves the PROVERS in this file still call — same function, same
// bytes, same order, so the transcript image is unchanged.
pub(crate) use zkml_reduction::stark::attn::ext::{
    absorb_batch_claims, absorb_batch_finals, absorb_eval_claims, absorb_table, eq_weights_ext,
    gen_rope_weights, lift, post_reveal_lookup_point,
};


type B = Goldilocks;
type E = crate::goldilocks::Ext;



/// GF(p²) sum-check dispatch: run on the GPU when the vector is large enough that
/// the on-device fold beats CPU (measured crossover ~2¹³; below it the per-round
/// kernel-launch latency dominates), else CPU. Bit-exact with `prove_ext`
/// (`prove_ext_gpu_matches_cpu_bitexact`), so the proof verifies identically. This
/// is what puts the big commit-nothing weight/master BATCHES (n = 2²⁴ at 1B dims,
/// the dominant training-prove cost) on the GPU.
#[inline]
fn prove_ext_dispatch(f: &[E], g: &[E], transcript: &mut Transcript) -> (E, SumcheckExtProof, Vec<E>, E, E) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        K3,
        "H1:k3.sc2",
        transcript,
        crate::gpu1to1::k3::hook_prove_ext(f, g, transcript)
    ) {
        return r;
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if f.len() >= (1 << 13) {
            // ZKML-DISPATCH-UNREGISTERED: host-prover sum-check accelerator, the exact
            // sibling of `sumcheck_ext.rs:729`. Bit-exact with `prove_ext` and
            // size-gated, so a silent fall-through to CPU costs time and nothing else.
            // FOUND 2026-08-21, by `production_half` stopping at the first
            // `#[cfg(test)]`: this file was scanned at 5.1% and the census could not
            // see the site at all. A keyed probe is the better answer and needs a
            // measured A-set leaf; this branch moves no numbers.
            return crate::gpu_ntt::prove_ext_gpu(f, g, transcript);
        }
    }
    sumcheck_ext::prove_ext(f, g, transcript)
}


// ---------------------------------------------------------------------------
// 1. Bilinear matmul, both operands virtual (base witness, extension claim).
// ---------------------------------------------------------------------------


/// Reduce an extension claim on C = A·B (A: a_rows×k, B: k×b_cols, both base
/// witnesses) to extension claims on BOTH A and B. `c_claim.point` is
/// `[cols(B) ++ rows(A)]`. The restricted operands `f,g` are extension-valued
/// (the restriction point is extension), so the whole sum-check runs in GF(p²).
pub fn prove_matmul_virtual_ext(
    a: &Matrix<B>,
    b: &Matrix<B>,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulVirtualProofExt) {
    // M0-A budget bucket: "matmul boundary sumchecks". Work = the O(mk+kn)
    // elements Thaler's matmul sum-check actually touches (NOT mnk).
    let _bkt = crate::profile::scope_cpu("bkt.matmul");
    crate::profile::hist("bkt.matmul.elems", a.n_col_vars as u64, (a.evals.len() + b.evals.len()) as u128);
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights_ext(r_i);
    let eq_bcol = eq_weights_ext(r_j);
    // Restrict both virtual operands by the incoming claim's row/col points. These
    // are the O(n_k·cols) hot path (2^24+ for MLP/backward weight matmuls at 1B
    // dims); parallelize over the contraction axis (crucial on many-core boxes —
    // this is the dominant cost of the commit-nothing training prove).
    // The two eq-weighted operand restrictions ARE the `mm_virtual.operand_build`
    // hot path: `f[k]=Σ_i eq_row[i]·a[i][k]` (collapse rows of the row-major `a`)
    // and `g[k]=Σ_j eq_bcol[j]·b[k][j]` (collapse cols of `b`) — the base×ext GEMV
    // `restrict_base_by_ext`. Routed through the shared accel helper so the whole
    // stage picks up the GPU dispatch (opt-in) in ONE place; bit-identical to the
    // former inline folds (same row-major layout, exact field arithmetic).
    let (f, g) = crate::profile::timed("mm_virtual.operand_build", || {
        let f = sumcheck_ext::restrict_base_by_ext_accel(&a.evals, &eq_row, a_rows, n_k, true);
        let g = sumcheck_ext::restrict_base_by_ext_accel(&b.evals, &eq_bcol, n_k, b_cols, false);
        (f, g)
    });
    let (sum, sumcheck, k_point, a_final, b_final) =
        crate::profile::timed("mm_virtual.sumcheck", || sumcheck_ext::prove_ext(&f, &g, transcript));
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");

    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
    (
        EvalClaim { point: a_point, value: a_final },
        EvalClaim { point: b_point, value: b_final },
        MatmulVirtualProofExt { sumcheck, a_final, b_final },
    )
}



// ---------------------------------------------------------------------------
// 1a-batched (#2): the same virtual matmul reduction over N instances that
// share the contraction arity, driven through ONE batched-instances sum-check
// (RLC challenge α) instead of N. Each instance restricts its own operands
// (its own row/col eq from its own C-claim), but all N share the sum-check's
// challenge walk — so the reduced operand claims share the contraction point
// (only the per-instance row/col tails differ). This is the drop-in that lets
// an attention phase's per-head matmul loop collapse to one transcript walk.
// ---------------------------------------------------------------------------


/// Batched [`prove_matmul_virtual_ext`]. `instances[h] = (a_h, b_h, c_claim_h)`;
/// all `a_h.n_col_vars` (= `b_h.n_row_vars`, the contraction) must be equal.
/// Returns the per-instance reduced `(a_claim, b_claim)` and one batched proof.
pub fn prove_matmul_virtual_batch_ext(
    instances: &[(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)],
    transcript: &mut Transcript,
) -> (Vec<(EvalClaim<E>, EvalClaim<E>)>, MatmulVirtualBatchProofExt) {
    assert!(!instances.is_empty(), "at least one instance");
    // M0-A budget bucket: "matmul boundary sumchecks" (RLC-batched form).
    let _bkt = crate::profile::scope_cpu("bkt.matmul");
    crate::profile::hist(
        "bkt.matmul.elems",
        instances[0].0.n_col_vars as u64,
        instances.iter().map(|(a, b, _)| (a.evals.len() + b.evals.len()) as u128).sum(),
    );
    let n_k_vars = instances[0].0.n_col_vars;
    // Transcript-FREE operand geometry (eq-vectors + shapes + point splits), shared
    // by both the resident-fused and CPU paths.
    let mut eq_rows: Vec<Vec<E>> = Vec::with_capacity(instances.len());
    let mut eq_bcols: Vec<Vec<E>> = Vec::with_capacity(instances.len());
    let mut shapes: Vec<(usize, usize, usize)> = Vec::with_capacity(instances.len());
    let mut splits: Vec<(Vec<E>, Vec<E>)> = Vec::with_capacity(instances.len());
    for &(a, b, c_claim) in instances {
        assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
        assert_eq!(a.n_col_vars, n_k_vars, "all instances share the contraction arity");
        assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
        let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
        let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
        eq_rows.push(eq_weights_ext(r_i));
        eq_bcols.push(eq_weights_ext(r_j));
        shapes.push((a_rows, b_cols, 1usize << a.n_col_vars));
        splits.push((r_i.to_vec(), r_j.to_vec()));
    }

    // STAGE 2 (ZKML_GPU_RESIDENT): fused resident restrict→batched-sum-check — the
    // restricted operands stay device-resident from the restrict into the batched
    // sum-check, no host round-trip. The driver absorbs the per-instance claimed
    // sums and THEN squeezes α, exactly as `prove_batch_instances_ext` does (the
    // claims-binding soundness fix); it takes them as an argument because the
    // restricted operands never reach the host. For an honest prover
    // `Σ_x f_h(x)·g_h(x) == c_claim_h.value` EXACTLY (the identity
    // `prove_matmul_virtual_ext` debug-asserts), so α is drawn at the same
    // transcript point with the same absorbed bytes as the CPU path below and the
    // proof is bit-identical; a None (GPU error) falls back with the transcript
    // untouched (nothing transcript-touching runs before the fallible setup).
    let fused: Option<(Vec<E>, sumcheck_ext::BatchInstancesExtProof)> = {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            if sumcheck_ext::resident_enabled() {
                let mut f_reqs: Vec<(&[B], &[E], usize, usize, bool)> = Vec::with_capacity(instances.len());
                let mut g_reqs: Vec<(&[B], &[E], usize, usize, bool)> = Vec::with_capacity(instances.len());
                for (h, &(a, b, _c)) in instances.iter().enumerate() {
                    let (a_rows, b_cols, n_k) = shapes[h];
                    f_reqs.push((a.evals.as_slice(), eq_rows[h].as_slice(), a_rows, n_k, true));
                    g_reqs.push((b.evals.as_slice(), eq_bcols[h].as_slice(), n_k, b_cols, false));
                }
                // The verifier's `claimed_sums` for this batch, in instance order.
                let claimed_sums: Vec<E> = instances.iter().map(|&(_, _, c)| c.value).collect();
                crate::profile::timed("mm_batch.resident_seam", || {
                    // ZKML-DISPATCH-UNREGISTERED: as above — the batched restrict-and-prove
                    // form (sibling of `sumcheck_ext.rs:631`). It is already TIMED, under
                    // the `mm_batch.resident_seam` leaf; what it lacks is a census probe,
                    // so a device fall-through is visible in the profile but not in the
                    // residency census. Also found on 2026-08-21 by the same blinding.
                    crate::gpu_ntt::restrict2_batched_prove_ext_gpu(&f_reqs, &g_reqs, &claimed_sums, transcript)
                })
            } else {
                None
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            None
        }
    };

    let (k_point, batch) = match fused {
        Some(r) => r,
        None => {
            let (mut fs, mut gs) = (Vec::with_capacity(instances.len()), Vec::with_capacity(instances.len()));
            crate::profile::timed("mm_batch.operand_build", || {
                // ONE batched restrict for all 2·N operands (Redesign B), request
                // order f_0,g_0,f_1,g_1,…; bit-identical to the per-instance loop.
                let mut reqs: Vec<(&[B], &[E], usize, usize, bool)> = Vec::with_capacity(2 * instances.len());
                for (h, &(a, b, _c)) in instances.iter().enumerate() {
                    let (a_rows, b_cols, n_k) = shapes[h];
                    reqs.push((a.evals.as_slice(), eq_rows[h].as_slice(), a_rows, n_k, true));
                    reqs.push((b.evals.as_slice(), eq_bcols[h].as_slice(), n_k, b_cols, false));
                }
                let mut outs = sumcheck_ext::restrict_base_by_ext_batched_accel(&reqs).into_iter();
                for _ in 0..instances.len() {
                    fs.push(outs.next().expect("f operand"));
                    gs.push(outs.next().expect("g operand"));
                }
            });
            crate::profile::timed("mm_batch.sumcheck", || sumcheck_ext::prove_batch_instances_ext(&fs, &gs, transcript))
        }
    };
    let claims = (0..instances.len())
        .map(|h| {
            let (r_i, r_j) = &splits[h];
            let a_point: Vec<E> = k_point.iter().chain(r_i).copied().collect();
            let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
            (EvalClaim { point: a_point, value: batch.f_finals[h] }, EvalClaim { point: b_point, value: batch.g_finals[h] })
        })
        .collect();
    (claims, MatmulVirtualBatchProofExt { batch })
}


// ---------------------------------------------------------------------------
// 1b. Matmul against a PUBLIC base operand B (verifier recomputes B's
//     restriction). Only A is virtual. Used for RoPE etc.
// ---------------------------------------------------------------------------


/// Reduce an extension claim on C = A·B (B public base) to an A-claim.
pub fn prove_matmul_public_b_ext(
    a: &Matrix<B>,
    b: &Matrix<B>,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, MatmulPublicBProofExt) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    assert_eq!(c_claim.point.len(), b.n_col_vars + a.n_row_vars, "C claim point layout");
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let n_k = 1usize << a.n_col_vars;
    let (a_rows, b_cols) = (1usize << a.n_row_vars, 1usize << b.n_col_vars);
    let eq_row = eq_weights_ext(r_i);
    let eq_bcol = eq_weights_ext(r_j);
    // Same base×ext operand restrictions as the fully-virtual matmul (here `b` is
    // public, but the PROVER still restricts it the same way); shared accel helper.
    let f = sumcheck_ext::restrict_base_by_ext_accel(&a.evals, &eq_row, a_rows, n_k, true);
    let g = sumcheck_ext::restrict_base_by_ext_accel(&b.evals, &eq_bcol, n_k, b_cols, false);
    let (sum, sumcheck, k_point, a_final, _b_final) = sumcheck_ext::prove_ext(&f, &g, transcript);
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the C claim");
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    (EvalClaim { point: a_point, value: a_final }, MatmulPublicBProofExt { sumcheck, a_final })
}


// ---------------------------------------------------------------------------
// 1c. GENERAL RoPE reduction: Y = C⊙X + S⊙Xˢʷ (per-row rotations — every row at
//     its own position, so unlike `stark::norm::prove_rope_chained_ext` this is
//     NOT a single shared rotation matrix). `Xˢʷ` swaps adjacent columns (flips
//     the flattened index's LSB). C, S are the PUBLIC rope tables (same shape as
//     X). A claim `Y(ρ)` equals `Σ_i w_i·X_i` with the PUBLIC weight
//     `w_i = eq_ρ[i]·C_i + eq_ρ[i^1]·S_{i^1}`, so one sum-check reduces it to an
//     X-claim. This is what a multi-row (prompt) Q/K RoPE needs.
// ---------------------------------------------------------------------------



pub fn prove_gen_rope_chained_ext(
    x: &Matrix<B>,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, GenRopeProofExt) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A6,
        "H32:a6.rope",
        transcript,
        crate::gpu1to1::a6::hook_gen_rope(x, c, s, y_claim, transcript)
    ) {
        return r;
    }
    // M0-A budget bucket: "attention extra" (RoPE rotation argument).
    let _bkt = crate::profile::scope_cpu("bkt.rope");
    crate::profile::hist("bkt.rope.elems", (x.n_row_vars + x.n_col_vars) as u64, x.evals.len() as u128);
    let n = x.evals.len();
    assert_eq!(c.len(), n, "C shape");
    assert_eq!(s.len(), n, "S shape");
    assert_eq!(y_claim.point.len(), x.n_row_vars + x.n_col_vars, "Y claim arity");
    let w = gen_rope_weights(&y_claim.point, c, s);
    let xf: Vec<E> = x.evals.iter().map(|&v| lift(v)).collect();
    let (sum, sumcheck, k_point, _w_final, x_final) = sumcheck_ext::prove_ext(&w, &xf, transcript);
    debug_assert_eq!(sum, y_claim.value, "gen-rope sum-check must discharge the Y claim");
    (EvalClaim { point: k_point, value: x_final }, GenRopeProofExt { sumcheck, x_final, masked: None })
}


// ---------------------------------------------------------------------------
// 2. Commit-nothing sum: Σ_x f(x) = S, base witness, extension challenges.
//    Round 0 stays in base (f is base, all-ones is base) — the dominant pass.
// ---------------------------------------------------------------------------

/// Prove `Σ_x f(x) = claimed_sum` (base `f`) and reduce to an extension claim
/// `f(point)`, via `sumcheck_ext::prove` against the all-ones poly. The sum is
/// a base value (revealed); the resulting claim point/value are extension.
pub fn prove_sum_virtual_ext(
    f: &[B],
    n_vars: usize,
    transcript: &mut Transcript,
) -> (B, EvalClaim<E>, SumcheckExtProof) {
    let ones = vec![B::one(); 1usize << n_vars];
    let (sum, proof, point, f_final, _one_final) = sumcheck_ext::prove(f, &ones, transcript);
    (sum, EvalClaim { point, value: f_final }, proof)
}


// ---------------------------------------------------------------------------
// 3. Two-point batching over extension points.
// ---------------------------------------------------------------------------





/// Fuse two extension eval-claims on a base virtual poly `f` into a single
/// extension claim, via a sum-check of `w·f` with `w = eq(p1)+α·eq(p2)` and
/// target `y1+α·y2` for a transcript-drawn extension α. `w` is extension, so
/// `f` is lifted and the sum-check runs fully in GF(p²).
#[track_caller]
pub fn prove_batch_two_ext(
    f: &[B],
    n_vars: usize,
    p1: &[E],
    y1: E,
    p2: &[E],
    y2: E,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, BatchTwoProofExt) {
    // M0-A budget bucket: claim plumbing (two claims on one virtual tensor RLC'd
    // into one) — a sum-check the co-design budget folds into "matmul sumchecks".
    crate::profile::claim_batch_walk(2);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n_vars as u64, 1u128 << n_vars);
    absorb_batch_claims(transcript, &[(p1, y1), (p2, y2)]);
    let alpha = challenge_goldilocks2(transcript);
    let (w, fe) = crate::profile::timed("batch_two.operand_build", || {
        let (eq1, eq2) = rayon::join(|| eq_weights_ext(p1), || eq_weights_ext(p2));
        let w: Vec<E> = (0..1usize << n_vars).into_par_iter().map(|x| eq1[x] + alpha * eq2[x]).collect();
        let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
        (w, fe)
    });
    let (sum, sumcheck, p3, _w_final, f_final) =
        crate::profile::timed("batch_two.sumcheck", || prove_ext_dispatch(&w, &fe, transcript));
    debug_assert_eq!(sum, y1 + alpha * y2, "batch target");
    (EvalClaim { point: p3, value: f_final }, BatchTwoProofExt { sumcheck, f_final })
}



/// Batched twin of [`prove_batch_two_ext`]: fuse two claims per instance for `m`
/// instances through ONE batched-instances sum-check walk instead of `m` serial
/// walks. Instance `h` has its own base poly `fs[h]` (all share `n_vars`) with
/// claims `((p1,y1),(p2,y2))`; per instance we draw its own two-claim RLC `α_h`
/// (byte-for-byte the serial path), build `w_h = eq(p1)+α_h·eq(p2)` and target
/// `y1+α_h·y2`, then all `m` `(w_h,f_h)` pairs share ONE sum-check (its own
/// cross-instance β). Returns each instance's reduced `f_h`-claim at the shared
/// point. This is lever #5's core: the faithful attention backward runs the
/// reconcile `batch_two` per head (nq+2·nkv per layer), and at short seq the
/// per-walk transcript/fold overhead — not the O(n) math — dominates
/// `batch_two.sumcheck`; collapsing the per-head loop to one walk removes the
/// `(m−1)×` overhead. The operand build stays O(m·n) (still `m` `w_h` vectors).
#[track_caller]
pub fn prove_batch_two_multi_ext(
    fs: &[&[B]],
    n_vars: usize,
    claims: &[((&[E], E), (&[E], E))],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E>>, BatchTwoMultiProofExt) {
    assert_eq!(fs.len(), claims.len(), "one claim-pair per instance");
    assert!(!fs.is_empty(), "at least one instance");
    // ONE walk, fusing 2 claims per instance — this is what a fused site buys.
    crate::profile::claim_batch_walk(2 * fs.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n_vars as u64, (fs.len() as u128) << n_vars);
    let m = fs.len();
    let n = 1usize << n_vars;
    let (ws, fes) = crate::profile::timed("batch_two_multi.operand_build", || {
        let mut ws = Vec::with_capacity(m);
        let mut fes = Vec::with_capacity(m);
        for (f, ((p1, _y1), (p2, _y2))) in fs.iter().zip(claims) {
            assert_eq!(f.len(), n, "base poly length");
            absorb_batch_claims(transcript, &[(*p1, *_y1), (*p2, *_y2)]);
            let alpha = challenge_goldilocks2(transcript); // per-instance two-claim RLC
            let (eq1, eq2) = rayon::join(|| eq_weights_ext(p1), || eq_weights_ext(p2));
            let w: Vec<E> = (0..n).into_par_iter().map(|x| eq1[x] + alpha * eq2[x]).collect();
            let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
            ws.push(w);
            fes.push(fe);
        }
        (ws, fes)
    });
    // ONE batched sum-check for all m (w_h·f_h) — vs m serial prove_batch_two walks.
    let (point, batch) = crate::profile::timed("batch_two_multi.sumcheck", || {
        sumcheck_ext::prove_batch_instances_ext(&ws, &fes, transcript)
    });
    // BIND THE EMITTED FINALS — see `absorb_batch_finals`. Without this the
    // walk's `m−1` output degrees of freedom are transcript-invisible.
    absorb_batch_finals(transcript, &batch.f_finals, &batch.g_finals);
    // g-operand finals are f_h(point) — the reduced per-instance claim.
    let out = (0..m).map(|h| EvalClaim { point: point.clone(), value: batch.g_finals[h] }).collect();
    (out, BatchTwoMultiProofExt { batch })
}



/// The general claim-plumbing fusion: `m` instances, each with its OWN base poly
/// `fs[h]` and its OWN list of `N_h` eval-claims, reduced through **ONE**
/// batched-instances sum-check walk. Strictly generalises both
/// [`prove_batch_n_ext`] (m = 1) and [`prove_batch_two_multi_ext`] (all N_h = 2).
///
/// # Why this exists
///
/// COST_MODEL.md §9.2: `bkt.claimbatch` is 30.7 % of the whole proving pass at
/// K = 644 single-thread against the matmul sum-checks' 17 — a **38× gap that
/// survives removing rayon spin**, because the bucket is PER-CALL bound: 3670
/// separate walks over 1–8 k-element payloads. The per-walk fixed cost is
/// transcript rounds, rayon fan-out and allocation, none of which scales with
/// the payload. Fusing `m` walks into one removes `(m−1)×` of that fixed cost
/// and changes **no field arithmetic** — the operand build stays `O(Σ_h N_h·2ⁿ)`.
///
/// All instances must share `n_vars` (the batched-instances sum-check binds one
/// variable per round across every instance at once); instances with different
/// arities need separate calls.
///
/// # Soundness / FS order
///
/// Per instance, in order: absorb ALL of that instance's `(point, value)`
/// claims, THEN squeeze its own `α_h`, THEN build `w_h = Σ_j α_h^j·eq(p_j)`.
/// Squeezing before the absorb would let a prover solve for a claim value after
/// seeing the challenge (this repo's FS-ordering defect class — see
/// `fs-ordering` notes and the `claim_swap_after_the_challenge_is_rejected`
/// gates). The batched-instances sum-check then binds each instance's claimed
/// sum before ITS cross-instance β, and the verifier independently pins each
/// PUBLIC `w_h(point)`, without which the batched product check could shift
/// value between the `w` and `f` finals.
#[track_caller]
pub fn prove_batch_n_multi_ext(
    fs: &[&[B]],
    n_vars: usize,
    claims: &[&[EvalClaim<E>]],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E>>, BatchNMultiProofExt) {
    assert_eq!(fs.len(), claims.len(), "one claim list per instance");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let n = 1usize << n_vars;
    crate::profile::claim_batch_walk(claims.iter().map(|c| c.len() as u64).sum());
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist(
        "bkt.claimbatch.elems",
        n_vars as u64,
        claims.iter().map(|c| c.len() as u128).sum::<u128>() << n_vars,
    );
    let (ws, fes) = crate::profile::timed("batch_n_multi.operand_build", || {
        let mut ws = Vec::with_capacity(m);
        let mut fes = Vec::with_capacity(m);
        for (f, cs) in fs.iter().zip(claims) {
            assert_eq!(f.len(), n, "base poly length");
            assert!(!cs.is_empty(), "each instance needs at least one claim");
            // ABSORB the whole claim list, THEN squeeze this instance's α.
            absorb_eval_claims(transcript, cs);
            let alpha = challenge_goldilocks2(transcript);
            let w = rlc_eq_weights_ext(cs, alpha, n);
            let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
            ws.push(w);
            fes.push(fe);
        }
        (ws, fes)
    });
    let (point, batch) = crate::profile::timed("batch_n_multi.sumcheck", || {
        sumcheck_ext::prove_batch_instances_ext(&ws, &fes, transcript)
    });
    // BIND THE EMITTED FINALS — see `absorb_batch_finals`.
    absorb_batch_finals(transcript, &batch.f_finals, &batch.g_finals);
    let out = (0..m).map(|h| EvalClaim { point: point.clone(), value: batch.g_finals[h] }).collect();
    (out, BatchNMultiProofExt { batch })
}


/// `w = Σ_i αⁱ·eq(pᵢ)` over `n` indices, STREAMED: one `eq` table at a time
/// accumulated into `w`, so the transient is two `n`-element buffers and not
/// `claims.len() + 1` of them — the host twin of
/// `resident::reduce::rlc_eq_resident`, and the move [`prove_batch_slots_ext`]
/// already made for the fused-commitment shape.
///
/// **Bit-identical to the materialised fold it replaced**
/// (`(0..n).map(|j| Σ fold from zero of pᵢ·eqᵢ[j])`): every index still starts
/// at zero and receives `αⁱ·eqᵢ[j]` in claim order, so the same additions run in
/// the same order. Only the loop nest is swapped — claims outer, index inner.
fn rlc_eq_weights_ext(claims: &[EvalClaim<E>], alpha: E, n: usize) -> Vec<E> {
    let mut w = vec![E::zero(); n];
    let mut power = E::one();
    for c in claims {
        let eq = eq_weights_ext(&c.point);
        assert_eq!(eq.len(), n, "rlc_eq_weights_ext claim arity");
        w.par_iter_mut().zip(eq.into_par_iter()).for_each(|(dst, e)| *dst += power * e);
        power *= alpha;
    }
    w
}

/// Fuse N extension eval-claims on a base virtual poly into one, with
/// `w = Σ_i αⁱ·eq(pᵢ)` and target `Σ_i αⁱ·yᵢ`.
#[track_caller]
pub fn prove_batch_n_ext(
    f: &[B],
    n_vars: usize,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (EvalClaim<E>, BatchTwoProofExt) {
    assert!(!claims.is_empty());
    crate::profile::claim_batch_walk(claims.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n_vars as u64, 1u128 << n_vars);
    absorb_eval_claims(transcript, claims);
    let alpha = challenge_goldilocks2(transcript);
    let (mut power, mut target) = (E::one(), E::zero());
    for c in claims {
        target += power * c.value;
        power *= alpha;
    }
    let w = rlc_eq_weights_ext(claims, alpha, 1usize << n_vars);
    let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
    let (sum, sumcheck, p, _w_final, f_final) = prove_ext_dispatch(&w, &fe, transcript);
    debug_assert_eq!(sum, target, "batch_n target");
    (EvalClaim { point: p, value: f_final }, BatchTwoProofExt { sumcheck, f_final })
}

/// [`prove_batch_n_ext`] when every claim point's TOP `n_slot_vars` coordinates
/// are BOOLEAN — the fused-commitment shape
/// (`committed_wide_exp::fused_point`).
///
/// **Bit-identical to `prove_batch_n_ext` on such an input**, and the twin gate
/// `the_slot_batch_prover_is_the_general_one_on_a_boolean_batch` asserts it:
/// same absorb, same `α`, same `w`, same sum-check, so
/// `verify_batch_n_core_ext` accepts either without knowing which ran.
///
/// **What it does not do is build `claims.len()` full `eq` tables.** A boolean
/// slot half makes `eq([z ‖ bin(s)], x)` ZERO outside slot `s`'s sub-cube, so
/// the general path's `2^n_vars` per claim is `2^(n_vars − n_slot_vars)` here
/// and the transient is one `w`, not `N` of them. At the reference block
/// (`n_vars` 26, 24 claims) that is **1 GB instead of 26 GB** `[D]`, which is
/// the difference between an arm that runs at the reference shape and one that
/// does not.
///
/// # And it does not build `claims.len()` of the SMALL tables either (#69)
///
/// The claims of a fused group differ only in their boolean slot bits, so their
/// `eq` prefixes REPEAT: at the reference wexp block, 24 claims carry **6
/// distinct points** (`committed_wide_exp::fused_col_claims` only `resize`s, it
/// never reorders, so the repeats are contiguous). The loop kept one previous
/// prefix and its tensor, which collapses 24 builds to 6. `sub.eq` was 39.6 % of
/// a 1346 s prove wall at `1×4096×1`.
///
/// **Bit-identity is by construction, and the argument is stronger than a
/// test:** `eq_weights` is a pure function of its prefix, so a reused tensor
/// holds exactly the field elements a rebuild would produce. No claim is
/// reordered, so no `αⁱ` moves, and the per-index `+=` order is untouched.
/// Cost is one extra live `2^(n_vars − n_slot_vars)` tensor — at the reference
/// block `2^23` ≈ 128 MB, against `w`'s 1 GB and `fe`'s 1 GB, and it can never
/// exceed `w`'s own slot stride by construction.
pub fn prove_batch_slots_ext(
    f: &[B],
    n_vars: usize,
    n_slot_vars: usize,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (EvalClaim<E>, BatchTwoProofExt) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A5,
        "H29:a5.slots",
        transcript,
        crate::gpu1to1::a5::hook_batch_slots(f, n_vars, n_slot_vars, claims, transcript)
    ) {
        return r;
    }
    assert!(!claims.is_empty());
    assert!(n_slot_vars <= n_vars);
    assert_eq!(f.len(), 1usize << n_vars, "prove_batch_slots_ext shape");
    crate::profile::claim_batch_walk(claims.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n_vars as u64, 1u128 << n_vars);
    absorb_eval_claims(transcript, claims);
    let alpha = challenge_goldilocks2(transcript);

    let slot_len = 1usize << (n_vars - n_slot_vars);
    let mut w = vec![E::zero(); 1usize << n_vars];
    let (mut power, mut target) = (E::one(), E::zero());
    // The previous claim's prefix and its `eq` tensor — see the doc's "24 builds
    // for 6 points". One entry is enough because the repeats are CONTIGUOUS;
    // a claim order that interleaved prefixes would simply miss and rebuild,
    // which is the pre-2026-09-25 behaviour and still correct.
    let mut cached: Option<(&[E], Vec<E>)> = None;
    for c in claims {
        assert_eq!(c.point.len(), n_vars, "prove_batch_slots_ext claim arity");
        // The slot index, read back out of the boolean half. A non-boolean
        // coordinate here is a WIRING defect (the caller built the point with
        // `fused_point`), not untrusted input — the verifier runs the general
        // `eq` and would simply disagree.
        let mut slot = 0usize;
        for (j, z) in c.point[n_vars - n_slot_vars..].iter().enumerate() {
            assert!(
                z.is_zero() || z.is_one(),
                "prove_batch_slots_ext: slot bit is not boolean"
            );
            if z.is_one() {
                slot |= 1 << j;
            }
        }
        let prefix = &c.point[..n_vars - n_slot_vars];
        if cached.as_ref().map_or(true, |&(p, _)| p != prefix) {
            cached = Some((prefix, eq_weights_ext(prefix)));
        }
        let eq = &cached.as_ref().unwrap().1;
        w[slot * slot_len..(slot + 1) * slot_len]
            .par_iter_mut()
            .zip(eq.par_iter())
            .for_each(|(dst, &e)| *dst += power * e);
        target += power * c.value;
        power *= alpha;
    }
    let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
    let (sum, sumcheck, p, _w_final, f_final) = prove_ext_dispatch(&w, &fe, transcript);
    debug_assert_eq!(sum, target, "batch_slots target");
    (
        EvalClaim {
            point: p,
            value: f_final,
        },
        BatchTwoProofExt { sumcheck, f_final },
    )
}




/// **THE SLOT-COLLAPSED FUSED BATCH (#109 P2, wire v32)** — the prover of
/// [`zkml_reduction::stark::attn::ext::verify_batch_slots_collapsed_ext`].
///
/// [`prove_batch_slots_ext`] reduces the claims on a fused commitment with one
/// sum-check over the whole `2^(n + n_slot_vars)` message. This reduces the SAME
/// claims over `2^n`: absorb the claims, send the slot values they do not name
/// (`extra`, one per hole of the `(point, slot)` matrix), squeeze a slot point
/// `ρ`, fold the slots into `g = Σ_s eq(ρ,s)·cols[s]` in one pass, and batch the
/// `m` distinct points against `g`. The emitted claim is at `r ‖ ρ ‖ 0^pad`, a
/// point of the SAME committed multilinear, so the caller's opening is unchanged.
///
/// `cols` are the slot columns themselves (`2^n` each; a slot past `cols.len()`
/// is zero filler), so the fused message is never materialised here. The holes
/// come out of the `eq(z_k)` tables `w` needs anyway, one pass per point over
/// the slots it lacks. Soundness and the transcript order are on the verifier.
pub fn prove_batch_slots_collapsed_ext(
    cols: &[&[B]],
    n: usize,
    n_slot_vars: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (EvalClaim<E>, BatchTwoProofExt, Vec<E>) {
    use zkml_reduction::stark::attn::ext::{slot_collapse, slot_collapsed_point, slot_layout};
    let ns = 1usize << n_slot_vars;
    let len = 1usize << n;
    assert!(cols.len() <= ns && cols.iter().all(|c| c.len() == len), "collapsed batch shape");
    if let Some(r) = crate::gpu1to1_hook_t!(
        A5,
        "H29b:a5.dispatch",
        transcript,
        crate::gpu1to1::a5::hook_batch_slots_collapsed(cols, n, n_slot_vars, nv, claims, transcript)
    ) {
        return r;
    }
    crate::profile::claim_batch_walk(claims.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n as u64, 1u128 << n);
    // A layout refusal is a WIRING defect (the caller built the points with
    // `fused_point`), not untrusted input.
    // `cols.len()` live slots; the rest are zero filler (`slot_layout`'s `n_live`).
    let layout =
        slot_layout(n, n_slot_vars, cols.len(), nv, claims).expect("collapsed batch: not a fused claim list");
    let eqs: Vec<Vec<E>> = layout.points.iter().map(|z| eq_weights_ext(z)).collect();
    let mut extra = Vec::with_capacity(layout.missing());
    for (k, eq) in eqs.iter().enumerate() {
        let miss: Vec<usize> = (0..ns).filter(|&s| layout.known[k * ns + s].is_none()).collect();
        let live: Vec<(usize, &[B])> =
            miss.iter().enumerate().filter_map(|(j, &s)| cols.get(s).map(|c| (j, *c))).collect();
        let mut vals = vec![E::zero(); miss.len()];
        if !live.is_empty() {
            let acc = eq
                .par_chunks(1 << 12)
                .enumerate()
                .map(|(ci, eqc)| {
                    let off = ci << 12;
                    let mut a = vec![E::zero(); live.len()];
                    for (i, &e) in eqc.iter().enumerate() {
                        for (aj, (_, c)) in a.iter_mut().zip(&live) {
                            *aj += e * lift(c[off + i]);
                        }
                    }
                    a
                })
                .reduce(
                    || vec![E::zero(); live.len()],
                    |mut x, y| {
                        x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                        x
                    },
                );
            for ((j, _), v) in live.iter().zip(acc) {
                vals[*j] = v;
            }
        }
        extra.extend(vals);
    }
    let (rho, collapsed) =
        slot_collapse(transcript, claims, &layout, n_slot_vars, &extra).expect("length is the layout's");
    let er = eq_weights_ext(&rho);
    let g: Vec<E> = (0..len)
        .into_par_iter()
        .map(|i| {
            let mut acc = E::zero();
            for (c, &e) in cols.iter().zip(&er) {
                acc += e * lift(c[i]);
            }
            acc
        })
        .collect();
    // `verify_batch_n_core_ext`'s order: absorb, squeeze α, weigh in claim order.
    absorb_eval_claims(transcript, &collapsed);
    let alpha = challenge_goldilocks2(transcript);
    let powers: Vec<E> = std::iter::successors(Some(E::one()), |p| Some(*p * alpha))
        .take(eqs.len())
        .collect();
    let w: Vec<E> = (0..len)
        .into_par_iter()
        .map(|i| eqs.iter().zip(&powers).fold(E::zero(), |acc, (eq, &p)| acc + p * eq[i]))
        .collect();
    drop(eqs);
    let (sum, sumcheck, p, _w_final, f_final) = prove_ext_dispatch(&w, &g, transcript);
    debug_assert_eq!(
        sum,
        collapsed.iter().zip(&powers).fold(E::zero(), |a, (c, &p)| a + p * c.value),
        "collapsed batch target"
    );
    (
        EvalClaim { point: slot_collapsed_point(&p, &rho, nv), value: f_final },
        BatchTwoProofExt { sumcheck, f_final },
        extra,
    )
}

// ---------------------------------------------------------------------------
// 3b. Chained lookup (perm-reveal) at an extension point. Draws NO challenges;
//     with perm revealed and the table public both vectors are determined, so
//     this is pure base-MLE-at-extension-point evaluation.
// ---------------------------------------------------------------------------


/// Reduce an extension claim on `outputs = table[values]` to a claim on
/// `values`. `values` is the base virtual witness whose entries all appear in
/// `table.inputs`.
///
/// # Soundness: the emitted claim is at the POST-REVEAL point
///
/// This argument is REVEAL-based and commits to nothing: `perm` is handed over
/// in the clear and the verifier recomputes both vectors from it and the public
/// table. So the entire tie between the revealed input vector
/// `values_recomp[i] = table.inputs[perm[i]]` and the TRUE upstream vector is
/// the ONE emitted claim — and if that claim lives at the caller's out-claim
/// point, the prover already knows the point when it picks `perm`.
///
/// Then a lying prover can (a) pick whatever forged output it wants, let the
/// honest downstream derive the out-claim (hence the point) from it, and (b)
/// fix the input side back up by moving entries WITHIN a table output-class —
/// moves that leave the output, and therefore the point, untouched. All it has
/// to solve is `Σᵢ eq(p,i)·(inputs[perm[i]] − inputs[true[i]]) = 0`, one GF(p²)
/// equation whose unknowns range over the classes. Unlike the cast's saturation
/// band that is NOT an underdetermined linear system — the per-entry preimage is
/// a discrete set of table rows, not a ~2⁶⁴-wide interval — but it is a
/// short-vector problem that is solved in milliseconds by lattice reduction
/// whenever a class holds a dense range of inputs (which a fixed-point
/// activation table's saturating tail always does):
/// `chained_lookup_output_forgery_is_executable` in `lookup.rs` BUILDS such a
/// forgery, and `chained_lookup_must_reject_the_class_swap_forgery` is the gate.
///
/// Fix, mirroring `cast::prove_chained_multi_ext`: emit at
/// `ρ = post_reveal_lookup_point(...)`, squeezed after `perm` (and the incoming
/// claim) are in the transcript. `perm` is then fixed before `ρ` exists and
/// Schwartz–Zippel pins the whole gathered input vector (error `n_vars/|GF(p²)|`).
pub fn prove_lookup_chained_ext(
    values: &[B],
    n_vars: usize,
    table: &Table<B>,
    out_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, ChainedLookupProof) {
    assert_eq!(values.len(), 1usize << n_vars);
    assert_eq!(out_claim.point.len(), n_vars, "outputs claim arity mismatch");
    // M0-A budget bucket: "non-linearities" (the reveal-based table argument that
    // Track L would replace with a LogUp multiplicity column).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.lookup");
    crate::profile::hist("bkt.nonlin.lookup.elems", n_vars as u64, 1u128 << n_vars);
    let perm = lookup::table_perm(values, table);
    lookup::absorb_perm(transcript, &perm, table.inputs.len());
    let rho = post_reveal_lookup_point(transcript, out_claim, n_vars);
    let v_value = eval_base_at_ext(values, &rho);
    (EvalClaim { point: rho, value: v_value }, ChainedLookupProof { perm })
}






// ---------------------------------------------------------------------------
// 4. Commit-nothing softmax on extension challenges: p_claim → scores_claim.
// ---------------------------------------------------------------------------



/// Reduce an extension claim on the normalized weights P to an extension claim
/// on the RAW scores. `r`=1/Σexp and `sum`=Σexp are revealed base scalars.
pub fn prove_softmax_chained_ext(
    exp_evals: &[B],
    scaled_scores_evals: &[B],
    table: &Table<B>,
    n_s: usize,
    half_dim_log2: u32,
    r: B,
    sum: B,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, SoftmaxChainedProofExt) {
    transcript.absorb_field_elements(&[r, sum]);
    absorb_table(transcript, table);
    // P = r·exp  ⇒  exp(ρ_P) = P(ρ_P)·sum   (since r·sum = 1).
    let exp1_val = p_claim.value * lift(sum);
    let (sum_chk, exp2_claim, sum_proof) = prove_sum_virtual_ext(exp_evals, n_s, transcript);
    debug_assert_eq!(sum_chk, sum, "revealed sum must match the sum-check");
    let (exp3_claim, batch) =
        prove_batch_two_ext(exp_evals, n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript);
    let (scaled_claim, lookup) = prove_lookup_chained_ext(scaled_scores_evals, n_s, table, &exp3_claim, transcript);
    let raw_claim = EvalClaim {
        point: scaled_claim.point,
        value: scaled_claim.value * lift(pow2::<B>(half_dim_log2 as i32)),
    };
    (raw_claim, SoftmaxChainedProofExt { r, sum, sum_proof, batch, lookup })
}


// ---------------------------------------------------------------------------
// 5. The full inner spine on extension challenges: o_claim → (q, kᵀ, v).
// ---------------------------------------------------------------------------


/// Prover: reduce an extension claim on O to extension claims on Q, Kᵀ, V.
/// Base-field witness (reuses `stark::attn::base::AttnInnerWitness<Goldilocks>`),
/// extension challenges throughout. PCS-free.
pub fn prove_attention_inner_ext(
    wit: &AttnInnerWitness<'_, B>,
    table: &Table<B>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> ((EvalClaim<E>, EvalClaim<E>, EvalClaim<E>), AttnInnerProofExt) {
    let (p_claim, v_claim, av) = prove_matmul_virtual_ext(wit.p, wit.v, o_claim, transcript);
    let (scores_claim, softmax) = prove_softmax_chained_ext(
        wit.exp_evals, wit.scaled_scores_evals, table, n_s_vars, half_dim_log2, wit.r, wit.sum, &p_claim, transcript,
    );
    let (q_claim, kt_claim, qk) = prove_matmul_virtual_ext(wit.q, wit.kt, &scores_claim, transcript);
    let _ = n_dim_vars;
    ((q_claim, kt_claim, v_claim), AttnInnerProofExt { av, softmax, qk })
}


#[cfg(test)]
mod tests;

