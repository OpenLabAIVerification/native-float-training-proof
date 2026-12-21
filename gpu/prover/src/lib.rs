// **Stratum 0 of the TCB split lives in `zkml-reduction` now** (TCB_SPLIT_MAP.md
// §3): the pure SHARED leaves — encodings and arithmetic that prover and verifier
// must agree on bit-exactly. Re-exported under their old paths so
// `crate::dyadic::Dyadic` and friends keep resolving unchanged; the point of the
// move is the DEPENDENCY ARROW (`zkml-reduction` cannot name a prover type), not
// the spelling at the call sites.
pub use zkml_reduction::{
    bf16, dyadic, fixed, fp16, fp32, fp8, goldilocks, profile, registry, reveal_record,
    transcript, wide,
};


// The mu0 mutant switch is a test hook: refused outside the test build.
#[cfg(all(feature = "msc_test_hooks", not(test)))]
compile_error!("msc_test_hooks is test-only: the unmasked-claim copy switch never ships");

// The 1:1 twins and their device tests take GF(p^2) operands.
#[cfg(all(feature = "field_k3", any(feature = "cuda", feature = "gk_test")))]
compile_error!("field_k3 builds with cuda_kernels only: ICICLE and the gk_test twins are GF(p^2)");

pub mod attention;
pub mod backend;
pub mod cast;
/// `[CAST-CENSUS]` — the backward-pass saturation instrument (`TRAIN_PORT_PLAN.md`
/// R2, `FUSED_CAST_COSTING.md` §9 item 2). OFF by default; reads only.
pub mod cast_census;
/// The COMMITTED cast argument (prototype). Spec: `COMMITTED_CAST_DESIGN.md`.
/// Does not touch `cast` — that module is the reference implementation and the
/// test corpus this one is gated against.
pub mod committed_cast;
/// Design L — the LEAN committed cast — **RESURRECTED 2026-08-19, BENCH-ONLY.**
///
/// Deleted 2026-08-07 after `FUSED_CAST_COSTING.md` §12 answered its question
/// (the sound F-lite is 24 committed columns/element, not 7). Restored verbatim
/// from `2ebddcb:src/committed_cast_lean.rs` because `JOINT_COST_TABLE.md` §8.6
/// promoted **ρ = V_c/V_r**, the in-process committed/reveal VERIFY ratio, to
/// the largest error bar in the break-even table: §12.4 measured 1.20× and
/// §12.7.2 measured 0.79× on the same arm at the same width, and the prototype
/// that produced both was gone.
///
/// **This is a MEASUREMENT INSTRUMENT, not a route to production.** The verdict
/// on Design L is NEGATIVE and unchanged. Nothing calls it but
/// `src/bin/ccast_scaling.rs` and its own gates; do not wire it into a prover.
pub mod committed_cast_lean;
pub mod committed_requant;
pub mod committed_wide_exp;
//
// `field_bound!` — a range check that cannot be silently vacuous, plus the
// generated tests that prove it. See `GATE_DISCIPLINE.md` §2.
//
// **MOVED to `zkml-reduction`** (TCB_SPLIT_MAP.md §5.2, the step the map did not
// list): its predicate body calls `cast::magnitude_is_canonical`, which crossed
// in step 2b, and the CONSTANTS it declares (`MAX_MAG_BITS`, `ATTN_EXP_*`,
// `FAITHFUL_SILU_MAG_BITS`) are read by verifiers that have to cross after it.
// A bound with two definitions is not a bound, so the macro moves rather than
// being duplicated.
//
// This `pub use` re-exports BOTH namespaces — the module (`crate::field_bound::
// bound_admits`) and the `#[macro_export]`ed macro (`crate::field_bound! {`) —
// so every declaration site in this crate is spelled exactly as before. `$crate`
// inside the expansion now names `zkml_reduction`, which is where the predicate
// and the `wide` helpers its generated gates call both live.
pub use zkml_reduction::field_bound;
/// The RESIDENCY CENSUS — did the device path actually run? NOT feature-gated:
/// on a GPU-free build it pins the denominator (how many times each dispatch
/// site is reached) that a box run's numerator is read against.
pub mod gpu_dispatch;
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub mod gpu_ntt;
/// The C2' commit and opening on the GPU (cuda/c2p), byte-equal to the CPU
/// reference; the Fiat-Shamir chain stays on the host.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub mod c2p_gpu;
/// Shared VERBATIM with `build.rs` via `include!` — the flag logic deciding
/// whether the CUDA build carries PTX, tested here so it is checked on machines
/// with no toolkit. Not feature-gated, for the same reason `gpu_dispatch` is not.
pub mod nvcc_arch;
/// NVTX ranges for nsys timelines (`ZKML_NVTX`); a no-op without the shim.
pub mod nvtx;
// NOT feature-gated on purpose: `gpu_ntt` above vanishes on the default build and
// takes its tests with it, so the CPU reference models of the CUDA kernels (and
// their GPU-free gates) live here where `cargo test --lib` always runs them.
pub mod gpu_ref_models;
pub mod gpu_pipeline;
/// The 1:1 GPU port: twins behind one flag per module, off by default.
pub mod gpu1to1;
/// `[GRAD-CAP]` — the dynamic-range instrument for BACKWARD buffers
/// (`TRAIN_PORT_PLAN.md` I5 / R2). Reporting only; off unless `ZKML_GRAD_CAP=1`.
pub mod grad_trace;
/// **THE GPU-RESIDENT PROVER** — `resident::{spine, attn, mlp, model, head, …}`.
/// See the module doc for the grouping and the import convention.
pub mod resident;
pub mod commitment_link;
pub mod hash_pcs;
pub mod hide_seed;
#[cfg(feature = "leak_gate_seed")]
pub mod leak_gate_seed;
/// Goldilocks / GF(p²) on canonical `u64` limbs — the prover-side alternative
/// to arkworks' Montgomery backend. Used by [`logup_ftree`]'s `Spec` arm;
/// nothing on a default path touches it.
pub mod spec_gl;
pub mod logup;
/// **v2 GO/NO-GO PROTOTYPE** — LogUp-GKR: the same lookup identity as [`logup`]
/// with the committed helper column replaced by a fraction-addition tree proven
/// by GKR. Nothing calls it but its own gates and `src/bin/ftree_bench.rs`; it
/// is default-off and absorbs nothing on any existing path.
pub mod logup_ftree;
pub mod logup_committed;
pub mod logup_float_cast;
/// **THE STARK BET** — `stark::{attn, mlp, model, train, …}`, `base` + `ext` per op.
pub mod stark;
pub mod hadamard;
pub mod lookup;
pub mod matmul;
pub mod mixed;
pub mod ozaki_int8;
// GF(p^2)-split GEMV reference with no caller; left out of a field_k3 build.
#[cfg(not(feature = "field_k3"))]
pub mod ozaki_field;
pub mod ozaki_float;
pub mod ozaki_grad;
pub mod pcs;
pub mod scale;
// Data-shard binding (CODESIGN_ARCHITECTURE.md §11-B(iii)); see DATA_SHARD_BINDING.md.
pub mod shard_bind;
#[cfg(feature = "skel")]
pub mod skel;
pub mod seed_exit;
pub mod v4_route;
// The RUN-LEVEL verifier: published anchors, step indices, the cross-step chain
// and the dataset binding. See archive:training-statement.
pub mod train_run;
// The byte form of a run: what `zkml_train_run_prove` publishes and
// `zkml_verify_train_run` reads in a separate process. See CHAINED_RUN_ARTEFACT.md.
pub mod run_artefact;
pub mod reduce;
// `requantize` — the BN254 wide->FP8 cast argument — was DELETED 2026-08-12 with
// the rest of the base-generic family (`DEAD_CODE_CENSUS.md` §3). Its `prove`/
// `verify` pair was production-dead and its ONE live item, the nine-line
// `requantize_values`, moved to `attention.rs` next to `witness`, its only
// caller. The production cast path is `cast.rs` and always was.
/// RED TEAM, TEST-ONLY: the executed weight-extraction attack against the
/// plaintext activation reveal. `#[cfg(test)]` — it cannot be linked into a
/// prover or a verifier build.
#[cfg(test)]
mod activation_leak;
/// Test values in `goldilocks::Ext` that keep the k = 2 values and draw order.
#[cfg(test)]
pub(crate) mod test_ext {
    use crate::goldilocks::{ext_from_coords, Ext, Goldilocks};
    /// `c0 + c1 X`; a field_k3 build adds the fixed term `91 X^2`.
    pub(crate) fn ext(c0: Goldilocks, c1: Goldilocks) -> Ext {
        ext_from_coords(core::array::from_fn(|i| [c0, c1, Goldilocks::from(91u64)][i]))
    }
    /// Each coordinate from `f`, in order: c0, c1, then c2 at k = 3.
    pub(crate) fn ext_draw(mut f: impl FnMut() -> Goldilocks) -> Ext {
        ext_from_coords(core::array::from_fn(|_| f()))
    }
}
pub mod rowscale_certify;
pub mod runtime;
pub mod rope;
/// The synthetic checkpoint the out-of-process prove/verify demo runs on, shared
/// by `zkml_prove_to_file` and `zkml_expect_from_model` so the two agree on WHICH
/// MODEL without either reading the other's output.
pub mod toy_model;
/// `ZKML_V13_CENSUS=1`: read-only maxima for the spec v1.3 bounds.
pub mod v13_census;
pub mod stmt_v13;
pub mod expect_v14;
/// TV M1 prover pieces (A10 clip first); see `TV_M1_SPRINT_SPEC.md`.
pub mod tv;
/// THE TEST CENSUS — reconciles declared `#[test]`s against what libtest
/// actually runs, in-suite and in both profiles. See `GATE_DISCIPLINE.md` §3.
pub mod test_census;
/// Executable equivalence gates between duplicated verifiers (test-only).
/// See the module doc: only four verifier twin pairs in this repo had an
/// executable equivalence assertion, and that absence is the mechanism behind a
/// defect class that has recurred five times.
#[cfg(test)]
mod verifier_twin_pins;
/// RED TEAM on the bf16 committed arm — the gates its own suite cannot express.
#[cfg(test)]
mod redteam_bf16;
/// RED TEAM on the committed wide-exp's LOOKUP MULTIPLICITIES — the exp
/// histogram. See `docs/findings/exp-histogram-channel.md`.
#[cfg(test)]
mod redteam_exphist;
/// RED TEAM on the OPEN (non-hiding) Ligero commitment every ACTIVATION column
/// gets — channels B and C, and the opening budget that does not meter them.
#[cfg(test)]
mod redteam_acthide;
/// RED TEAM on the SHARED-α wide-exp arm — α's binding set, the union bound and
/// the repo's soundness floor.
#[cfg(test)]
mod redteam_sharedalpha;
/// RED TEAM on the WHOLE-RESPONSE (multi-position) output statement, wire v27.
/// See `docs/findings/whole-response-redteam.md`.
#[cfg(test)]
mod redteam_wholeresp;
/// THE AUDITOR-SIDE BOUNDARY — the prover-side half. See `archive:verifier-boundary`
/// and the `zkml-verifier` crate, which this module converts to and from.
pub mod proof_wire;
pub mod train_boundary;
pub mod train_wire;
pub mod verifier_boundary;
pub mod sumcheck;
pub mod sumcheck_ext;
pub mod transpose;
pub mod tv_gpu;
pub mod tv_gpu_head;
pub mod wide_exp;
pub mod witness_ingest;
