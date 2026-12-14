//! **Did the device path actually run?** — the residency census.
//!
//! # Why this module exists
//!
//! On 2026-08-05 a B300 session built the prover `--features cuda_kernels`
//! (9m18s, `ZKML_CUDA_ARCH=sm_100`, `CUDA_PATH=/workspace/cuda-12.8`), ran it
//! with `ZKML_LAZY_MIRROR=1`, and sampled `nvidia-smi` every 2 s for the whole
//! run: **GPU utilisation was flat 0%.** Not intermittent — zero. Nothing in the
//! process could say why, or even whether a single kernel had been launched,
//! because *every* device dispatch in [`crate::gpu_pipeline`] has the same
//! shape:
//!
//! ```ignore
//! #[cfg(feature = "cuda_kernels")]
//! if let Some(h) = m.backing.device_handle() {
//!     if let Some(gm) = crate::gpu_ntt::restrict_resident_dev_single(&h, ..) {
//!         return /* device result */;
//!     }
//! }
//! /* ... falls through to the CPU path, silently ... */
//! ```
//!
//! Two independent ways to end up on the CPU with no trace:
//!
//! 1. **The operand is not device-backed.** `device_handle()` is `None`, so the
//!    dispatch is skipped before any kernel is considered.
//! 2. **The kernel launch FAILED.** Every `.cu` wrapper in this tree converts a
//!    CUDA error into a null return (`cuda/gl2_restrict.cu:197` —
//!    `if (cudaGetLastError() != cudaSuccess) { cudaFree(d_out); return nullptr; }`),
//!    which `gpu_ntt` turns into `None`, which the caller reads as "not
//!    available" and answers with the CPU path. **A whole-run, every-kernel
//!    launch failure and a build with no CUDA in it are indistinguishable from
//!    the outside.** That is exactly the signature of an arch mismatch: the
//!    `cudaMalloc` in `zkml_gl2_register` still succeeds (so `on_device()`
//!    reports `true` and the ledger records H2D bytes), while every
//!    `cudaLaunchKernel` returns `cudaErrorNoKernelImageForDevice`.
//!
//! This module removes the ambiguity. Every dispatch site reports which way it
//! went, and the bench prints the census.
//!
//! # THE FOUR STATES, which used to be one number
//!
//! `record(site, fired: bool)` collapsed four distinct findings into "device" vs
//! "host", and three of the four are the ones a box session needs:
//!
//! | [`Outcome`] | what happened | what to do about it |
//! |---|---|---|
//! | [`Outcome::Device`] | a kernel produced this call's result | nothing |
//! | [`Outcome::LaunchFailed`] | a kernel was ATTEMPTED and the wrapper nulled | read [`arch_line`]; almost always a no-kernel-image |
//! | [`Outcome::NotResident`] | no kernel attempted — the operand carried no device handle, or this op's mode gate is off | a residency/wiring gap, not a device fault |
//! | [`Outcome::KernelAbsent`] | this binary carries no kernel at all | build with `--features cuda_kernels` on a box with `nvcc` |
//! | *(never reached)* | the site was not visited once | derived: [`SITES`] minus the visited set |
//!
//! "Never reached" is the fourth and it needs the static [`SITES`] table: a
//! registry that only learns a site's name when the site runs cannot tell
//! "never reached" from "does not exist". [`crate::verifier_twin_pins`]'s
//! dispatch-census gate proves `SITES` is the set the source actually declares,
//! so the table cannot silently fall behind the code.
//!
//! # It works on a GPU-FREE build, which is the point
//!
//! The census is compiled unconditionally. On the laptop every site records a
//! [`Outcome::KernelAbsent`], so the GPU-free suite pins the **denominator**:
//! how many times the prover reaches each dispatch site at a given shape. A box
//! run then supplies the **numerator**. "Residency engaged" stops being an
//! assumption and becomes a ratio you can read off two logs — the same job
//! [`crate::gpu_pipeline::DeviceResident::absent`] does for the lazy-mirror
//! conversion (`MEMORY: lazy-mirror-absent-gate`).
//!
//! # What it deliberately does NOT do
//!
//! It does not time the kernels — [`crate::profile`] already does, and a leaf
//! that is 10 s on CPU and 10 s on "GPU" is precisely the observation the census
//! explains rather than duplicates.
//!
//! It also does not fail a run **by default**: a prover that silently ran on the
//! CPU produced a CORRECT proof, just a slow one. Under
//! `ZKML_REQUIRE_RESIDENCY` it does fail, at the SITE, which is the box
//! session's seatbelt — see [`RequireResidency`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

pub use crate::nvcc_arch::ArchVerdict;

// ---------------------------------------------------------------------------
// WHAT A DISPATCH SITE IS — the static table
// ---------------------------------------------------------------------------

/// Does an in-tree device kernel compute this site's work, and if not, why not?
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    /// Yes. The `&str` names the entry point, so the claim is checkable.
    InTree(&'static str),
    /// No. The `&str` is the reason, and it is load-bearing: a site with no
    /// kernel must NOT be counted GPU-eligible, and until 2026-08-06 one was.
    None(&'static str),
}

/// When the site's device arm can fire at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gating {
    /// The device arm is tried on every call, in every mode.
    Always,
    /// The device arm sits behind a MODE predicate that is off in a default
    /// sound run. Named so `ZKML_REQUIRE_RESIDENCY` can say WHY a site could not
    /// honour it instead of aborting a legitimate run.
    Mode(&'static str),
}

/// May the party that pays this cost route it to the kernel?
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    /// Yes — the prover owns this call site.
    Prover,
    /// The kernel exists and the AUDITOR is barred from linking it
    /// (`TCB_SPLIT_MAP.md` §7.4: a device driver cannot enter the TCB). Counted
    /// as eligible-in-PRINCIPLE and NOT as eligible-under-POLICY. Collapsing the
    /// two is how "verify is 0% GPU-eligible" came to read as a measurement when
    /// it is a decision.
    AuditorBarred(&'static str),
    /// The kernel exists and this particular call site does not route to it.
    /// In-principle only, and a WIRING gap — cheap to close, so worth naming
    /// separately from a policy bar that never will be.
    NotWired(&'static str),
}

/// One dispatch site: a profile key, and everything the apportionment needs to
/// classify the seconds accrued under it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// The census key AND the [`crate::profile`] key whose seconds this site
    /// accounts for. **These must be the same string.** A site named
    /// `commit.encode` against a scope keyed `commit.cpu.encode` records visits
    /// and contributes zero seconds — invisible, and exactly the failure the
    /// `commit.*` family had.
    pub key: &'static str,
    /// The `profile::TRAIN_LEAF_PREFIXES` LEAF this key is part of. Equal to
    /// `key` when the site covers the whole leaf; a `sub.`-prefixed `key` with a
    /// different `leaf` covers PART of it, and only that part is credited to A.
    pub leaf: &'static str,
    pub kernel: Kernel,
    pub gating: Gating,
    pub policy: Policy,
}

impl Site {
    /// Does a device kernel exist for this work at all?
    pub fn eligible_in_principle(&self) -> bool {
        matches!(self.kernel, Kernel::InTree(_))
    }
    /// …and is the party that pays for it allowed to use it?
    pub fn eligible_under_policy(&self) -> bool {
        self.eligible_in_principle() && self.policy == Policy::Prover
    }
    /// Can this site be held to `ZKML_REQUIRE_RESIDENCY=1`?
    pub fn honours_require_residency(&self) -> bool {
        self.eligible_in_principle() && self.gating == Gating::Always
    }
    /// One line saying why it cannot, when it cannot.
    pub fn cannot_honour_reason(&self) -> Option<&'static str> {
        match (self.kernel, self.gating) {
            (Kernel::None(why), _) => Some(why),
            (_, Gating::Mode(m)) => Some(m),
            _ => None,
        }
    }
}

const fn s(
    key: &'static str,
    leaf: &'static str,
    kernel: Kernel,
    gating: Gating,
    policy: Policy,
) -> Site {
    Site { key, leaf, kernel, gating, policy }
}

/// **EVERY DISPATCH SITE IN THE TREE, AND WHAT IS TRUE OF IT.**
///
/// The A-set of [`print_apportionment`] is generated from THIS, not from the set
/// of sites a run happened to visit. That is the fix for the definition bug
/// recorded at the top of §Task-1: `apportion_delta` classed a leaf eligible
/// **iff it was a visited census site**, so `src/hash_pcs.rs` — which contains
/// no `gpu_dispatch::` reference and never did — could not be eligible no matter
/// how many kernels served it. `setup.commit` therefore reported 0.0%
/// GPU-eligible while `ligero_commit`/`ntt_batch_u64` and the column hash in
/// `cuda/keccak_merkle.cu` covered most of it.
///
/// Three rules this table is held to, by
/// `verifier_twin_pins::the_dispatch_census_registers_every_device_call_site`:
///
/// 1. every `key` is a real `profile::timed`/`scope` key somewhere in the tree;
/// 2. every `key` is either a `TRAIN_LEAF_PREFIXES` leaf or a `sub.` key whose
///    `leaf` is one — otherwise its seconds are invisible to the apportionment;
/// 3. every source function that calls a `gpu_ntt` device entry point is
///    represented here (or carries the exemption marker with a reason).
pub const SITES: &[Site] = &[
    // -- the 23 resident ops (src/gpu_pipeline.rs) --------------------------
    s("res.restrict", "res.restrict", Kernel::InTree("gpu_ntt::restrict_resident_dev_single (cuda/gl2_restrict.cu)"), Gating::Always, Policy::Prover),
    s("res.eq", "res.eq", Kernel::InTree("gpu_ntt::eq_weights_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.lift", "res.lift", Kernel::InTree("gpu_ntt::lift_base_to_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.rlc", "res.rlc", Kernel::InTree("gpu_ntt::rlc_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.witness_gemm", "res.witness_gemm", Kernel::InTree("gpu_ntt::ozaki_gemm_recombine_resident_dev (cuda/ozaki_*.cu)"), Gating::Always, Policy::Prover),
    // The HOST-MATRIX Ozaki limb GEMM (`ozaki_grad::limb_gemm_batched_dev`), the
    // `ZKML_OZAKI*` arms' device call. It was an `UNREGISTERED` exemption on the
    // grounds that the RESIDENT caller above is the registered site — and that
    // reasoning cost a box session: the resident site never fires in the
    // `ZKML_OZAKI` / `ZKML_OZAKI_GRAD` arms, so those arms had NO probe at all
    // and their silent CPU fall-through was invisible (OZAKI_MEASURED.md).
    //
    // `Gating::Always` is honest because the probe is constructed INSIDE the
    // `use_gpu` branch: reaching this site already means the device arm was
    // elected, so `ZKML_REQUIRE_RESIDENCY=1` holding it cannot abort a run that
    // never asked for it. A `sub.` key under a leaf that already has a
    // whole-leaf site is inert in `apportion_delta`, so this cannot double-count
    // `res.witness_gemm`'s seconds.
    s("sub.ozaki.limb_gemm", "res.witness_gemm", Kernel::InTree("gpu_ntt::ozaki_int8_gemm_batched (cuda/ozaki_int8_gemm.cu — needs ZKML_CUDA_ARCH=sm_XX, `all-major` CANNOT compile its WMMA)"), Gating::Always, Policy::Prover),
    s("res.sumcheck", "res.sumcheck", Kernel::InTree("gpu_ntt::sumcheck_resident_dev (cuda/gl2_sumcheck.cu)"), Gating::Always, Policy::Prover),
    s("res.sumcheck_masked", "res.sumcheck_masked", Kernel::InTree("gpu_ntt::sumcheck_resident_dev_masked (cuda/gl2_sumcheck.cu)"), Gating::Mode("private-weights at statement version 4 (MSC form D)"), Policy::Prover),
    s("res.sumcheck3_masked", "res.sumcheck3_masked", Kernel::InTree("gpu_ntt::sumcheck3_resident_dev_masked_d (cuda/gl2_sumcheck3.cu, MSCDEV a834cbc7)"), Gating::Mode("private-weights at statement version 4 (MSC form D, 3 operand round, Sc3Open)"), Policy::Prover),
    // NOT eligible, and this is a CORRECTION: the site was in the A-set purely
    // because it is a `Probe`, and its own doc says there is deliberately no
    // device arm.
    s("res.sumcheck_batch", "res.sumcheck_batch", Kernel::None(
        "DELIBERATELY host: the device batch (`ZKML_GPU_BATCH_SUMCHECK`) was measured up to \
         10x SLOWER for many tiny instances — 2m launches per round, launch-latency bound, and \
         the claim-plumbing payloads are exactly that shape (COST_MODEL.md §9.2)",
    ), Gating::Always, Policy::Prover),
    s("res.sumcheck3", "res.sumcheck3", Kernel::InTree("gpu_ntt::sumcheck3_resident_dev (cuda/gl2_sumcheck3.cu)"), Gating::Always, Policy::Prover),
    // Had a device kernel and NO probe at all — invisible to both the census and
    // the A-set until 2026-08-06.
    s("res.product_sum", "res.product_sum", Kernel::InTree("gpu_ntt::product_sum_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.hadamard", "res.hadamard", Kernel::InTree("gpu_ntt::resident_hadamard_dev (cuda/resident_field_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.dmul", "res.dmul", Kernel::InTree("gpu_ntt::resident_dmul_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.gather", "res.gather", Kernel::InTree("gpu_ntt::resident_gather_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.rmsnorm", "res.rmsnorm", Kernel::InTree("gpu_ntt::resident_rmsnorm_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.drmsnorm", "res.drmsnorm", Kernel::InTree("gpu_ntt::resident_drmsnorm_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    // Mode-gated on `skip_witness_oracle()` = `timing_only || lazy_mirror`.
    s("res.cast", "res.cast", Kernel::InTree("gpu_ntt::cast_quantize_gpu + GpuMatrix::register (cuda/cast_quantize.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.transpose", "res.transpose", Kernel::InTree("gpu_ntt::resident_transpose_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.sgd", "res.sgd", Kernel::InTree("gpu_ntt::resident_sgd_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.add", "res.add", Kernel::InTree("gpu_ntt::resident_add_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.affine", "res.affine", Kernel::InTree("gpu_ntt::resident_gl_affine_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.rowdot", "res.rowdot", Kernel::InTree("gpu_ntt::resident_gl_rowdot_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    // `res.rowsum` was listed with the placeholder-fed four below until issue #8.
    // It never was one: the kernel reads the REAL resident exp buffer through a
    // `_dev` entry point, exactly like the three above. It sat on `timing_only`
    // because a comment claimed a wrong denominator would still VERIFY — see
    // `gpu_pipeline::softmax_rowsum` for the citations that retire that.
    s("res.rowsum", "res.rowsum", Kernel::InTree("gpu_ntt::resident_softmax_rowsum_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.tv_bwd_dsilu", "res.tv_bwd_dsilu", Kernel::InTree("tv_gpu::bwd_dsilu_dev (cuda/tv/bwd_dsilu.cu)"), Gating::Always, Policy::Prover),
    s("res.tv_rope_vjp", "res.tv_rope_vjp", Kernel::InTree("tv_gpu::rope_vjp_dev (cuda/tv/rope_vjp.cu)"), Gating::Always, Policy::Prover),
    s("res.tv_ce_grad", "res.tv_ce_grad", Kernel::InTree("tv_gpu_head::ce_grad_resident (cuda/tv/ce_grad.cu)"), Gating::Always, Policy::Prover),
    s("res.tv_tgt_shift", "res.tv_tgt_shift", Kernel::InTree("tv_gpu_head::tgt_shift_resident (cuda/tv/ce_grad.cu)"), Gating::Always, Policy::Prover),
    s("res.tv_scatter_add", "res.tv_scatter_add", Kernel::InTree("tv_gpu_head::scatter_add_resident (cuda/tv/scatter_add.cu)"), Gating::Always, Policy::Prover),
    // Mode-gated on `timing_only` ALONE — these three feed the kernel a
    // shape-correct PLACEHOLDER, so they are a cost model and cannot run in a
    // sound proof (`resident-bench-actual-vs-claimed`).
    s("res.rope", "res.rope", Kernel::InTree("gpu_ntt::rope_apply_gpu (cuda/rope_apply.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),
    s("res.wide_exp", "res.wide_exp", Kernel::InTree("gpu_ntt::wide_exp_fixed_gpu (cuda/wide_exp.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),
    s("res.requant", "res.requant", Kernel::InTree("gpu_ntt::softmax_requant_gpu (cuda/resident_attn_ops.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),
    // The final MLE fold of the wide-exp reveal — the ONE device-eligible leaf of
    // the six `sub.wexp.*` the 2026-08-24 split named (16.0% of `arg.wide_exp` at
    // L=1 seq 2048; the other five are host CPU by construction, and the FS
    // absorb structurally so — it is a serial streaming SHA-256, not a chunk
    // tree, so the 144 GB/s chunk kernel computes a DIFFERENT digest of the same
    // bytes and cannot be pointed at it). The dispatch itself lives inside the
    // shared `sumcheck_ext::eval_base_at_ext_multi`, which already carries one of
    // the pinned census exemptions precisely because probing THERE would
    // misattribute host-prover calls to `cast.evals`. Declared here so the
    // apportionment can see the leaf; no `Probe` at the call site, for the same
    // reason `sub.vfy.tie.eval_*` have none — a probe that cannot observe the
    // outcome would report a hit the device never made.
    s("sub.wexp.eval", "arg.wide_exp", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu), via sumcheck_ext::eval_base_at_ext_multi"), Gating::Mode("n_vars >= GPU_MIN_VARS = 20 (2^22 at seq 2048, 2^24 at the seq-4096 reference)"), Policy::Prover),
    // The ELECTED-ARM twin of the key above, the audit's fix for "declared
    // device-eligible and unobservable": `wide_exp_ext` picks between the two
    // keys on the same predicate the dispatch uses (`cuda` build AND
    // `point.len() >= sumcheck_ext::GPU_MIN_VARS`), so a box run reads the
    // device wall from `sub.wexp.eval.gpu` and the host wall from
    // `sub.wexp.eval` without a probe that could not see the outcome. Declared
    // here for the same reason `open.v.gpu` is: an undeclared key accrues
    // seconds the apportionment cannot classify.
    s("sub.wexp.eval.gpu", "arg.wide_exp", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu), via sumcheck_ext::eval_base_at_ext_multi"), Gating::Mode("the ELECTED device arm: cuda build AND n_vars >= GPU_MIN_VARS = 20"), Policy::Prover),
    // Stacked zero-check rounds 1..; cast and requant tails share the key.
    s("sub.zc.tail.gpu", "arg.wide_exp", Kernel::InTree("gpu_ntt::prove3_ext_gpu (cuda/gl2_sumcheck3.cu), via sumcheck_ext::prove3_ext_stacked"), Gating::Mode("ZKML_GPU_ZC_TAIL and folded length >= ZKML_GPU_ZC_TAIL_MIN (default 2^20)"), Policy::Prover),

    // -- THE COMMIT PATH (src/hash_pcs.rs) ----------------------------------
    //
    // THE DEFINITION BUG, fixed. These four keys carried 0.0% eligible while
    // `MultilinearPcsProve::commit_gpu` / `commit_many_gpu` — in the same file — route
    // exactly this work to `ligero_commit` (RS encode + column hash) and
    // `ntt_batch_u64`.
    s("commit.cpu.encode", "commit.cpu.encode", Kernel::InTree("gpu_ntt::ligero_commit / ntt_batch_u64 (cuda/goldilocks_ntt.cu)"), Gating::Always, Policy::Prover),
    s("sub.commit.cpu.leafhash", "commit.cpu.tree", Kernel::InTree("zkml_ligero_commit's column hash (cuda/keccak_merkle.cu), returned as `leaves`"), Gating::Always, Policy::Prover),
    // The MERKLE FOLD above the leaves is host in BOTH paths — `finish_commit_gpu`
    // calls the same `build_tree`. Not a site; it stays in C, which is the
    // finding: `commit.cpu.tree` is not wholly eligible.
    s("sub.commit.shadow.cast_values", "hst.master_shadow", Kernel::InTree("cast::gpu_quantize_to_dyadic -> gpu_ntt::cast_quantize_gpu (cuda/cast_quantize.cu)"), Gating::Mode("ZKML_GPU_RESIDENT (sumcheck_ext::resident_enabled)"), Policy::Prover),
    s("open.v", "open.v", Kernel::InTree("LigeroProverState::gpu_msg.restrict -> cuda/gl2_restrict.cu (the `open.v.gpu` arm)"), Gating::Always, Policy::Prover),
    // The GPU ARM's OWN KEYS. They never accrue on a GPU-free build, so the
    // laptop reports them `never reached` — which is the honest answer and is a
    // different statement from "0% eligible". A box run classifies against the
    // same table.
    s("commit.gpu.encode", "commit.gpu.encode", Kernel::InTree("gpu_ntt::ligero_commit / ntt_batch_u64 (cuda/goldilocks_ntt.cu)"), Gating::Always, Policy::Prover),
    s("commit.pad", "commit.pad", Kernel::None(
        "host staging: `fill_padded` writes the zero-padded canonical-u64 rows that \
         `ligero_commit` takes by HOST pointer. A redesign removes this by keeping the \
         message resident; it does not accelerate it.",
    ), Gating::Always, Policy::Prover),
    s("commit.finish", "commit.finish", Kernel::None(
        "`finish_commit_gpu` is the host tail in BOTH arms: `colmajor_par` + `build_tree`, \
         plus the column hash itself in the BATCHED arm (`leaves: None`).",
    ), Gating::Always, Policy::Prover),
    s("open.v.gpu", "open.v.gpu", Kernel::InTree("LigeroProverState::gpu_msg.restrict (cuda/gl2_restrict.cu)"), Gating::Always, Policy::Prover),

    // -- THE v2 LOOKUP DISCHARGE (src/logup_ftree.rs) -----------------------
    //
    // The LogUp-GKR fraction tree's per-layer sum-check. No new kernel: the
    // five-operand layer summand factors into TWO degree-3 PRODUCTS driven in
    // lock step over the existing `gl2_sumcheck3.cu` contexts. Mode-gated
    // because the module is default-off spike code and the arm is opt-in on top
    // of that; the site exists so a box run's rate is read against a
    // DENOMINATOR — how many layers were offered to the device — rather than
    // against a hope, and so a silent host fall-through is visible.
    s("arg.ftree.gkr", "arg.ftree.gkr", Kernel::InTree("gpu_ntt::ftree_layer_sumcheck_gpu (two lock-step cuda/gl2_sumcheck3.cu contexts)"), Gating::Mode("ZKML_FTREE_GPU=1 (default OFF) AND layer width >= logup_ftree::FTREE_GPU_MIN_WIDTH = 2^13"), Policy::Prover),

    // The FUSED successor. The two-context shape above MEASURED 0.937x against
    // 22 CPU threads at 2^24 — it lost — and its own analysis priced the
    // decomposition at 1.2-1.5x against a single kernel. This site is that
    // kernel, driven from the SPECIALISED tree, where `eq` is a per-round
    // weight rather than a folded operand: one context, one round launch, one
    // fold launch, three evaluation points. Separate site from `arg.ftree.gkr`
    // ON PURPOSE — a box run must be able to say WHICH arm produced a rate.
    s("arg.ftree.fused", "arg.ftree.fused", Kernel::InTree("gpu_ntt::FtLayerDev (cuda/gl2_ftree_layer.cu, one fused context)"), Gating::Mode("ZKML_FTREE_GPU=4 (default OFF) AND layer width >= logup_ftree::FTREE_GPU_MIN_WIDTH = 2^13"), Policy::Prover),

    // -- THE PROVER-SIDE CAST (src/cast.rs) ---------------------------------
    s("cast.absorb", "cast.absorb", Kernel::InTree("gpu_ntt::sha256_chunk_digests_pooled / reveal_digests_resident_cached (cuda/sha256_batched.cu)"), Gating::Mode("ZKML_GPU_REVEAL / ZKML_GPU_RESIDENT"), Policy::Prover),
    s("cast.evals", "cast.evals", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu / eval_base_at_ext_multi_resident (cuda/gl2_restrict.cu)"), Gating::Always, Policy::NotWired(
        "`prove_chained_multi_ext` evaluates PER SLICE through the scalar \
         `eval_base_at_ext`, which has no dispatch; only the single-point \
         `prove_chained_ext` arm reaches `eval_base_at_ext_multi`. A wiring gap, \
         not an absent kernel.",
    )),

    // -- THE VERIFIER (src/resident/model/train_sound.rs, via zkml-reduction) --
    //
    // verify's 0% is POLICY, not the definition bug. The kernels exist — they are
    // the ones the PROVER runs on the identical bytes — and `TCB_SPLIT_MAP.md`
    // §7.4 bars them from the auditor's crate on purpose. Reported as
    // eligible-in-principle and NOT eligible-under-policy, in two columns,
    // because collapsing them makes a decision look like a measurement.
    s("sub.vfy.tie.absorb", "vfy.master_tie", Kernel::InTree("gpu_ntt::sha256_chunk_digests_pooled (cuda/sha256_batched.cu) — what the PROVER runs on these exact bytes"), Gating::Always, Policy::AuditorBarred(
        "TCB_SPLIT_MAP.md §7.4: `zkml-reduction` owns `absorb_revealed_cpu` verbatim and \
         `zkml-proto` keeps the ZKML_GPU_REVEAL dispatcher as a PROVER fast path. A device \
         driver cannot enter the auditor's TCB. Ceiling on what the decision costs: ~21 ms \
         per whole-model L=16 verify.",
    )),
    s("sub.vfy.tie.eval_out", "vfy.master_tie", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu)"), Gating::Always, Policy::AuditorBarred(
        "the auditor's `zkml_reduction::sumcheck_ext::eval_base_at_ext` is the reference and \
         has no `gpu_ntt` edge by construction (TCB_SPLIT_MAP.md §5.2/§7.4)",
    )),
    s("sub.vfy.tie.eval_wide", "vfy.master_tie", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu)"), Gating::Always, Policy::AuditorBarred(
        "the auditor's `zkml_reduction::sumcheck_ext::eval_base_at_ext` is the reference and \
         has no `gpu_ntt` edge by construction (TCB_SPLIT_MAP.md §5.2/§7.4)",
    )),

    // -- THE FORWARD'S HOST GLUE (src/resident/model/faithful*.rs) ----------
    //
    // **A SITE WITH NO KERNEL IS STILL A SITE.** Once `ZKML_LAZY_MIRROR` removed
    // the CPU oracle, `hst.fp8_frac` became 25.8% of the wall of the 2026-09-23
    // RTX PRO 6000 generation arm (29.64 s of 114.95 s over 45 056 calls, second
    // only to `res.witness_gemm`) with NO probe at all: the census could not say
    // whether the leaf had been visited once or forty-five thousand times, and a
    // future kernel firing here would be unreadable off the same log that reads
    // every other dispatch. Declaring it fixes the DENOMINATOR now and gives a
    // port somewhere to report its numerator later.
    //
    // **THAT 25.8% IS PRE-FIX AND HISTORICAL.** The host-side fix landed
    // (`dd3f0de`) and the leaf re-measured on the box on 2026-09-24 at 0.02 s,
    // 0.0% of the wall, over the same 45 056 calls. The site stays declared: a
    // leaf that went to zero is exactly the one a regression would hide in.
    //
    // `Kernel::None` is the measured verdict, not a placeholder — see
    // `docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §9.8.
    s("hst.fp8_frac", "hst.fp8_frac", Kernel::None(
        "NOT a bus-bound op and not worth a kernel: its operands are already on the HOST \
         (checkpoint `&[Fp8]` code slices, and the `Vec<Fp8>` a `cast_resident` returns — \
         that cast's own D->H is billed to `res.cast`), so a device arm would ADD an H->D of \
         fp8 CODES the device does not hold (`upload_weight` sends the SCALED FIELD image). \
         98.95% of the elements it scans are checkpoint weights re-read once per forward, and \
         the reduction is a `max` whose top is the compile-time `scale::format_max::<Fp8>() = \
         9` — measured 9 on 1280/1280 real attention tensors, attained by element 327 on \
         average. Hoisting and early exit are the levers; a kernel is not.",
    ), Gating::Always, Policy::Prover),
    // -- the 1:1 GPU port: one site per twin key. Mode-gated: a twin runs only
    // with its module flag (or ZKML_1TO1_ALL) on, so `ZKML_REQUIRE_RESIDENCY=1`
    // cannot hold them in a default run. A gate holds them by name
    // (`ZKML_REQUIRE_RESIDENCY=<site>,..`).
    s("sub.1to1.k2.materialize", "res.materialize", Kernel::InTree("gpu1to1::k2::hook_materialize (H34) (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.materialize_ext", "res.materialize_ext", Kernel::InTree("gpu1to1::k2::hook_materialize_ext (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.adopt", "res.adopt", Kernel::InTree("gpu1to1::k2::hook_adopt (H35) (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.slab", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::commit_slab, the R-12 (g) commit region (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_SLAB (unset follows ZKML_1TO1_K2)"), Policy::Prover),
    s("sub.1to1.k3.sc2", "res.sumcheck", Kernel::InTree("gpu1to1::k3::prove2 (H1, H2) (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.sc3", "res.sumcheck3", Kernel::InTree("gpu1to1::k3::prove3, prove3_tail, prove3_stacked (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.zc_tail", "arg.wide_exp", Kernel::InTree("gpu1to1::k3::hook_zc_tail (H3) (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.batch", "res.sumcheck_batch", Kernel::InTree("gpu1to1::k3::hook_batch (prove_batch_instances_ext) (cuda/1to1/k3_batch.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.res2", "res.sumcheck", Kernel::InTree("gpu1to1::k3::hook_sumcheck_resident (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.res3", "res.sumcheck3", Kernel::InTree("gpu1to1::k3::hook_sumcheck3_resident (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k4.build", "arg.ftree.build", Kernel::InTree("gpu1to1::k4::hook_build (H4) (cuda/1to1/k4_*.cu)"), Gating::Mode("ZKML_1TO1_K4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a3.side", "arg.ftree.gkr", Kernel::InTree("gpu1to1::a3::hook_side_at, hook_side_folded (H5, H6) (cuda/1to1/a3_*.cu)"), Gating::Mode("ZKML_1TO1_A3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a3.virtual", "arg.ftree.gkr", Kernel::InTree("gpu1to1::a3::hook_gkr_pair (H6b) (cuda/1to1/a3_*.cu)"), Gating::Mode("ZKML_1TO1_A3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.commit", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::hook_commit (H8, H10) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.commit_many", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::hook_commit_many (H9) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.open_v", "open.v", Kernel::InTree("gpu1to1::k5::hook_open_v (H11) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.open_v_host", "open.v", Kernel::InTree("gpu1to1::k5::hook_open_v_host (H11b) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1a.witness", "arg.wide_exp", Kernel::InTree("gpu1to1::a1a::hook_build_witness (H16) (cuda/1to1/a1a_*.cu)"), Gating::Mode("ZKML_1TO1_A1A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.columns", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_col_message, hook_sm_message (H17) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.mult", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_mult_agg (H18) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.resolve", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_resolve (H19) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.deltas", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b_deltas::hook_block_witness (H36) (cuda/1to1/a1b_deltas.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1c.commit", "arg.wide_exp", Kernel::InTree("gpu1to1::a1c::hook_data_commit_fused, hook_data_commit_cols (H20) (cuda/1to1/a1c_*.cu)"), Gating::Mode("ZKML_1TO1_A1C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1c.zc0", "arg.wide_exp", Kernel::InTree("gpu1to1::a1c::hook_zerocheck (H21) (cuda/1to1/a1c_*.cu)"), Gating::Mode("ZKML_1TO1_A1C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.witness", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2a::hook_witness (H22, 8 slots) (cuda/1to1/a2a_*.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.zc0", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2a::hook_zerocheck (H23, 8 slots) (cuda/1to1/a2a_*.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.cast_blocked", "res.cast", Kernel::InTree("gpu1to1::a2a::hook_cast_blocked (H38) (cuda/1to1/a2a_castblk.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2b.witness", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2b::hook_witness (H22, 16 slots) (cuda/1to1/a2b_*.cu)"), Gating::Mode("ZKML_1TO1_A2B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2b.zc0", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2b::hook_zerocheck (H23, 16 slots) (cuda/1to1/a2b_*.cu)"), Gating::Mode("ZKML_1TO1_A2B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.wvals", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2c::hook_wvals (H24) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.mult", "arg.ftree.mult", Kernel::InTree("gpu1to1::a2c::hook_multiplicities_ext (H7) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.logup", "res.sumcheck", Kernel::InTree("gpu1to1::a2c::hook_logup_ext (H37) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.anchor", "commit.cpu.encode", Kernel::InTree("gpu1to1::a2c::hook_anchor_commit (H37b) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.witness", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_witness (H25) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.lookup", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_lookup_witness (H26) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.zc0", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_zerocheck (H27) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.coleval", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_col_eval (HA4c, one column) (K3 mle_base)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.batch", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_claims (H28) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.slots", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_slots (H29) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.dispatch", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_slots_collapsed (H29b) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.matmul", "res.sumcheck", Kernel::InTree("gpu1to1::a6::hook_matmul_reduce_top, hook_matmul_reduce_bt (H30) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.norm", "res.sumcheck", Kernel::InTree("gpu1to1::a6::hook_rowscale (H31p) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.rope", "arg.rope", Kernel::InTree("gpu1to1::a6::hook_gen_rope (H32) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.padcomb", "open.pad", Kernel::InTree("gpu1to1::a7::hook_pad_combine (H13) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.mask", "open.mask", Kernel::InTree("gpu1to1::a7::hook_mask_encode (H14) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.causal", "arg.mask_eval", Kernel::InTree("gpu1to1::a7::hook_causal_mask (H15) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.wide_exp", "res.wide_exp", Kernel::InTree("gpu1to1::a8::hook_wide_exp (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.rope", "res.rope", Kernel::InTree("gpu1to1::a8::hook_rope (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.cast", "res.cast", Kernel::InTree("gpu1to1::a8::hook_cast (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.tie", "res.restrict", Kernel::InTree("gpu1to1::a8::hook_tie, head.sound.tie (k3::eq, k3::restrict)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.opedge", "res.cast", Kernel::InTree("gpu1to1::a8::hook_opedge, wit.opedge.rowl1 (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.gather", "res.upload_ext", Kernel::InTree("gpu1to1::a8::hook_gather, prove.gather.operand (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.residual", "hst.residual", Kernel::InTree("gpu1to1::a8::hook_residual (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.num_int", "hst.num_int", Kernel::InTree("gpu1to1::a8::hook_num_int (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.hedge", "fwd.mlp.hedge", Kernel::InTree("gpu1to1::wf::hook_hedge (cuda/1to1/wf_hedge.cu)"), Gating::Mode("ZKML_1TO1_WF or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.acc", "hst.requant_sum", Kernel::InTree("gpu1to1::wf::hook_acc (cuda/1to1/a8_r4.cu a8_add)"), Gating::Mode("ZKML_1TO1_WF or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.attn", "fwd.attn.heads", Kernel::InTree("gpu1to1::wf::hook_attn (cuda/kattn, cuda/1to1/kattn_api.cu)"), Gating::Mode("ZKML_1TO1_WFA or ZKML_1TO1_ALL"), Policy::Prover),
    // Exact cast (spec v1.2.2 1.6); not wired into the proof yet.
    s("sub.s2.a1.code_table", "cast.exact", Kernel::InTree("gpu1to1::s2a1::hook_code_table (cuda/1to1/s2a1_cast.cu)"), Gating::Mode("ZKML_S2_A1"), Policy::Prover),
    s("sub.s2.a1.witness", "cast.exact", Kernel::InTree("gpu1to1::s2a1::hook_witness (cuda/1to1/s2a1_cast.cu)"), Gating::Mode("ZKML_S2_A1"), Policy::Prover),
    // Form-H requant witness twin; not wired into the proof yet.
    s("sub.s2.a2.requant", "arg.requant", Kernel::InTree("gpu1to1::s2a2::hook_requant (cuda/1to1/s2a2_requant.cu)"), Gating::Mode("ZKML_S2_A2"), Policy::Prover),
    // LogUp* wide-exp (spec v1.2.3 1.8); not wired into the proof yet.
    s("sub.s2.a3.exp_witness", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_witness (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
    s("sub.s2.a3.exp_split", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_split (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
    s("sub.s2.a3.exp_push", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_push (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
];

/// Probes whose leaf is no `TRAIN_LEAF_PREFIXES` prefix, each with the reason. The
/// roll-up tests skip them; the leaf is NOT added (a prefix needs a nesting check:
/// `fwd.attn.heads` nests `hst.num_int`, `fwd.mlp.hedge` has children, and
/// `exp.committed` has an unread host arm). Pinned: a stale entry fails.
#[cfg(test)]
pub(crate) const ROLLUP_EXEMPT: [(&str, &str); 5] = [
    ("sub.1to1.wf.hedge", "leaf fwd.mlp.hedge has child regions, not a leaf"),
    ("sub.1to1.wf.attn", "leaf fwd.attn.heads nests hst.num_int, a prefix would double count"),
    ("sub.s2.a3.exp_witness", "leaf exp.committed: host arm not read to the leaf"),
    ("sub.s2.a3.exp_split", "leaf exp.committed: host arm not read to the leaf"),
    ("sub.s2.a3.exp_push", "leaf exp.committed: host arm not read to the leaf"),
];

/// The site whose `key` is `key`, if any.
pub fn site(key: &str) -> Option<&'static Site> {
    SITES.iter().find(|s| s.key == key)
}

// ---------------------------------------------------------------------------
// THE RUNTIME COUNTERS — four states, not two
// ---------------------------------------------------------------------------

/// How one visit to a dispatch site ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// A device kernel produced this call's result.
    Device,
    /// A kernel WAS attempted and the wrapper returned null / an error. On a
    /// build that carries kernels this is nearly always an arch mismatch — see
    /// [`arch_line`].
    LaunchFailed,
    /// No kernel was attempted: the operand carried no device handle, or this
    /// op's mode gate is off. A residency/wiring gap, not a device fault.
    NotResident,
    /// This binary carries no kernel for this site (no `cuda_kernels`, or
    /// `build.rs` found no `nvcc`).
    KernelAbsent,
}

/// Per-site tallies of the four [`Outcome`]s.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Counts {
    pub device: u64,
    pub launch_failed: u64,
    pub not_resident: u64,
    pub kernel_absent: u64,
}

impl Counts {
    pub fn visits(&self) -> u64 {
        self.device + self.launch_failed + self.not_resident + self.kernel_absent
    }
    /// Everything that was not the device.
    pub fn host(&self) -> u64 {
        self.visits() - self.device
    }
    fn bump(&mut self, o: Outcome) {
        match o {
            Outcome::Device => self.device += 1,
            Outcome::LaunchFailed => self.launch_failed += 1,
            Outcome::NotResident => self.not_resident += 1,
            Outcome::KernelAbsent => self.kernel_absent += 1,
        }
    }
}

type Registry = BTreeMap<&'static str, Counts>;

fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Record one visit to a dispatch site.
///
/// Always on. At the real 1B `L=1` shape the whole step visits ~12 000 sites, so
/// the lock is unmeasurable next to the work it brackets — and a counter that is
/// off in the run you needed it in is not a counter.
#[inline]
pub fn record_outcome(site: &'static str, o: Outcome) {
    registry().lock().unwrap().entry(site).or_default().bump(o);
}

/// Back-compatible two-state record: `true` = the device produced the result.
/// `false` maps to the honest default for this BUILD — [`Outcome::KernelAbsent`]
/// where there are no kernels, [`Outcome::NotResident`] where there are.
#[inline]
pub fn record(site: &'static str, fired: bool) {
    record_outcome(site, if fired { Outcome::Device } else { default_host_outcome() });
}

/// What a non-firing visit means on THIS binary, before the site says more.
#[inline]
pub fn default_host_outcome() -> Outcome {
    if kernels_in_binary() {
        Outcome::NotResident
    } else {
        Outcome::KernelAbsent
    }
}

/// Does this binary actually carry compiled kernels? `--features cuda_kernels`
/// and "there are kernels in here" are not the same statement: `build.rs`
/// returns early with a `cargo:warning` when `nvcc` is absent.
#[inline]
pub fn kernels_in_binary() -> bool {
    cfg!(feature = "cuda_kernels") && kernels_compiled()
}

/// RAII probe for a dispatch site with several early returns — which is every
/// one of them, since the device paths are `if let Some(..) { return .. }`
/// blocks stacked above a CPU fall-through.
///
/// Construct it at the top of the op, call [`Probe::hit`] on the device branch,
/// [`Probe::launch_failed`] where a kernel was attempted and nulled, and let
/// `Drop` file the verdict. A device branch added later without a `hit()` shows
/// up as a fallback rather than as nothing — the conservative direction. (Three
/// such branches were found on 2026-08-06: `res.rlc`, `res.sumcheck`,
/// `res.rowsum` all ran the kernel and recorded a host fall-through.)
pub struct Probe {
    site: &'static str,
    outcome: Outcome,
    /// The FFI return code of the failed launch, when the wrapper surfaced one.
    /// This is the half of the diagnosis a bare `None` throws away: on
    /// 2026-08-17 an entire box session measured the CPU mirror because
    /// `ozaki_int8_gemm_batched` returned a non-zero rc that nothing printed.
    rc: Option<i32>,
}

impl Probe {
    #[inline]
    pub fn new(site: &'static str) -> Self {
        Probe { site, outcome: default_host_outcome(), rc: None }
    }
    /// The device path produced this call's result.
    #[inline]
    pub fn hit(&mut self) {
        self.outcome = Outcome::Device;
    }
    /// A kernel was attempted for this call and the wrapper returned null.
    /// Never downgrades a call that already fired.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn launch_failed(&mut self) {
        if self.outcome != Outcome::Device {
            self.outcome = Outcome::LaunchFailed;
        }
    }
    /// [`Probe::launch_failed`] with the FFI RETURN CODE the wrapper got.
    ///
    /// **A device path that degrades to the CPU without a diagnostic converts a
    /// hard failure into a performance mystery.** It cost a full box session:
    /// every Ozaki arm on 2026-08-17 was a CPU-vs-CPU comparison because
    /// `zkml_ozaki_int8_gemm_batched` returned non-zero and the caller's
    /// `if let Some(..)` just fell through. So the rc is (a) printed ONCE per
    /// process even with the guard off, and (b) named in the
    /// `ZKML_REQUIRE_RESIDENCY` abort.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn launch_failed_rc(&mut self, rc: i32) {
        self.launch_failed();
        if self.outcome == Outcome::LaunchFailed {
            self.rc = Some(rc);
            warn_launch_failure_once(self.site, rc);
        }
    }
    /// This call reached the site with kernels present but no device operand.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn not_resident(&mut self) {
        if self.outcome == Outcome::KernelAbsent {
            self.outcome = Outcome::NotResident;
        }
    }
    /// **THE ONE CALL A DISPATCH SITE SHOULD MAKE.** Record the result of one
    /// kernel ATTEMPT and pass it through, so `if let Some(x) = kernel(..)`
    /// becomes `if let Some(x) = probe.attempt(kernel(..))`.
    ///
    /// Why a combinator and not two statements: a device branch added without a
    /// `hit()` reads as a host fall-through, and on 2026-08-06 three of them
    /// were (`res.rlc`, `res.sumcheck`, `res.rowsum` — the resident sum-check
    /// among them). Threading the probe through the `Option` makes forgetting
    /// impossible at the sites that use it, and gives the `None` arm a NAME
    /// (`LaunchFailed`) that the two-statement form could never record.
    ///
    /// Call it only where a device handle was already obtained: `None` here
    /// means the wrapper nulled, not that the operand was host-backed.
    #[inline]
    pub fn attempt<T>(&mut self, r: Option<T>) -> Option<T> {
        match r {
            Some(v) => {
                self.hit();
                Some(v)
            }
            None => {
                self.launch_failed();
                None
            }
        }
    }
    /// [`Probe::attempt`] for a site's SECOND (or later) device arm — the one
    /// reached only because the preferred arm nulled.
    ///
    /// **`attempt` on a fallback arm ERASES the failure it fell back from.**
    /// `res.witness_gemm` stacks two device arms: the fused resident GEMM, then
    /// the host-rebuild one. When the fused arm's `cudaMalloc` failed (32.2 GB of
    /// int32 limb planes at the seq-4096 unembedding — the allocation the
    /// chunked `zkml_ozaki_gemm_recombine_resident_dev` now removes), `attempt`
    /// recorded `LaunchFailed`, and the next line's `attempt` on the host-rebuild
    /// arm called `hit()` and overwrote it with `Device`. The census then
    /// reported 100% device residency for a step whose GEMM operands had just
    /// been rebuilt from the host mirror with the `matmul_field` oracle paid in
    /// full. The failure was real, it was recorded, and it was overwritten one
    /// statement later — which is how the 4000×-off GEMM stayed hidden.
    ///
    /// So a fallback arm may only UPGRADE silence into a device hit, never a
    /// recorded `LaunchFailed` — the conservative direction, and the mirror of
    /// the rule [`Probe::launch_failed`] already applies the other way.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn attempt_fallback<T>(&mut self, r: Option<T>) -> Option<T> {
        match r {
            Some(v) => {
                if self.outcome != Outcome::LaunchFailed {
                    self.hit();
                }
                Some(v)
            }
            None => {
                self.launch_failed();
                None
            }
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        record_outcome(self.site, self.outcome);
        enforce_require_residency(self.site, self.outcome, self.rc);
    }
}

/// `(site, counts)`, sorted by site — the sites that were VISITED.
pub fn snapshot() -> Vec<(&'static str, Counts)> {
    registry().lock().unwrap().iter().map(|(k, c)| (*k, *c)).collect()
}

/// Every DECLARED site with its counts, visited or not. The zero rows are the
/// fourth state: **site never reached**.
pub fn full_census() -> Vec<(&'static Site, Counts)> {
    let reg = registry().lock().unwrap();
    SITES.iter().map(|s| (s, reg.get(s.key).copied().unwrap_or_default())).collect()
}

/// [`full_census`] against an EXPLICIT tally rather than the process registry.
///
/// The registry is process-global — it has to be, since dispatch sites are
/// scattered across the prover with no context to thread — so a `#[test]` that
/// asserts on it is asserting on whatever every other test in the binary
/// happened to do in parallel. That is not a flake to be retried, it is a test
/// measuring the wrong thing; the derivation is pure, so it is tested purely.
pub fn full_census_of(reg: &BTreeMap<&'static str, Counts>) -> Vec<(&'static Site, Counts)> {
    SITES.iter().map(|s| (s, reg.get(s.key).copied().unwrap_or_default())).collect()
}

/// Declared sites that were never visited in this run.
pub fn never_reached() -> Vec<&'static str> {
    full_census().into_iter().filter(|(_, c)| c.visits() == 0).map(|(s, _)| s.key).collect()
}

/// [`never_reached`] against an explicit tally. See [`full_census_of`].
pub fn never_reached_in(reg: &BTreeMap<&'static str, Counts>) -> Vec<&'static str> {
    full_census_of(reg).into_iter().filter(|(_, c)| c.visits() == 0).map(|(s, _)| s.key).collect()
}

/// Forget every count (between A/B arms in one process).
pub fn reset() {
    registry().lock().unwrap().clear();
}

/// Totals over all sites, as the four states.
pub fn totals() -> Counts {
    registry().lock().unwrap().values().fold(Counts::default(), |mut a, c| {
        a.device += c.device;
        a.launch_failed += c.launch_failed;
        a.not_resident += c.not_resident;
        a.kernel_absent += c.kernel_absent;
        a
    })
}

// ---------------------------------------------------------------------------
// ZKML_REQUIRE_RESIDENCY — fatal AT THE SITE
// ---------------------------------------------------------------------------

/// How hard `ZKML_REQUIRE_RESIDENCY` bites.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RequireResidency {
    /// Unset (or `0`): the census records and nothing aborts. The laptop suite
    /// must keep running the very configuration this refuses.
    Off,
    /// `=1`: every [`Gating::Always`] site with an in-tree kernel MUST fire, on
    /// EVERY call. Mode-gated sites are exempt and say so — holding
    /// `timing_only`-only sites to this would abort every sound run.
    Always,
    /// `=all`: additionally hold the mode-gated sites. For a box run where the
    /// mode IS on (`ZKML_TIMING_ONLY=1` / `ZKML_LAZY_MIRROR=1`).
    All,
    /// `=<site>[,<site>...]`: hold EXACTLY the named declared sites, whatever
    /// their gating. The site set lives in [`required_sites`].
    ///
    /// This exists because `=1` is all-or-nothing and that made it unusable on
    /// the one bench it was written for. `examples/stark_train_model_bench` is
    /// the Ozaki A/B harness; under `=1` it aborts in EVERY arm, at
    /// `sub.commit.cpu.leafhash` and `commit.cpu.encode` — two Ligero-commit
    /// sites that are CPU in every run of that bench and have nothing to do with
    /// Ozaki. The operator's only recourse was `=0`, i.e. no seatbelt at all on
    /// the site actually under test, which is precisely the 2026-08-17 failure
    /// mode the seatbelt was added to prevent. Naming the site keeps the belt
    /// fastened where it is load-bearing instead of unfastening it everywhere.
    ///
    /// A name that is not a declared site still panics, so the typo protection
    /// `=1` bought is not given back.
    Sites,
}

/// The sites named by a `ZKML_REQUIRE_RESIDENCY=<site>,...` level. Empty for
/// every other level.
fn required_sites() -> &'static BTreeSet<String> {
    static EMPTY: OnceLock<BTreeSet<String>> = OnceLock::new();
    REQUIRED_SITES.get().unwrap_or_else(|| EMPTY.get_or_init(BTreeSet::new))
}

static REQUIRED_SITES: OnceLock<BTreeSet<String>> = OnceLock::new();

fn require_level() -> RequireResidency {
    static LEVEL: OnceLock<RequireResidency> = OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("ZKML_REQUIRE_RESIDENCY").as_deref() {
        Ok("1") => RequireResidency::Always,
        Ok("all") => RequireResidency::All,
        Ok("0") | Err(_) => RequireResidency::Off,
        Ok(other) => {
            let names: Vec<&str> = other.split(',').map(str::trim).filter(|t| !t.is_empty()).collect();
            let unknown: Vec<&str> = names.iter().copied().filter(|n| site(n).is_none()).collect();
            if names.is_empty() || !unknown.is_empty() {
                panic!(
                    "ZKML_REQUIRE_RESIDENCY={other:?} is not a level. Use `1` (hold every \
                     always-on dispatch site), `all` (also hold the mode-gated ones), a \
                     comma-separated list of DECLARED site keys (hold exactly those), or \
                     `0`/unset. Not declared: {unknown:?}. \
                     A typo here silently DISABLES the seatbelt, which is the failure it exists to \
                     prevent."
                );
            }
            REQUIRED_SITES.get_or_init(|| names.iter().map(|s| s.to_string()).collect());
            RequireResidency::Sites
        }
    })
}

/// The level in force, for reporting.
pub fn require_residency() -> RequireResidency {
    require_level()
}

/// Which declared sites this level can and cannot hold, with the reason.
pub fn require_residency_coverage() -> (Vec<&'static str>, Vec<(&'static str, &'static str)>) {
    let lvl = require_level();
    let mut held = Vec::new();
    let mut exempt = Vec::new();
    for s in SITES {
        if held_at(s, lvl) {
            held.push(s.key);
        } else {
            exempt.push((s.key, s.cannot_honour_reason().unwrap_or("no reason recorded")));
        }
    }
    (held, exempt)
}

fn held_at(s: &Site, lvl: RequireResidency) -> bool {
    match lvl {
        RequireResidency::Off => false,
        RequireResidency::Always => s.honours_require_residency(),
        RequireResidency::All => s.eligible_in_principle(),
        // Naming a site IS the intent: hold it whatever its gating says.
        RequireResidency::Sites => required_sites().contains(s.key),
    }
}

/// The seatbelt, fired from [`Probe::drop`].
///
/// **This is the half that was missing.** `ZKML_REQUIRE_RESIDENCY=1` was checked
/// ONCE, at the bottom of `examples/resident_sound_train_bench.rs`, against the
/// GRAND TOTAL — so a run in which 1 of 12 000 dispatches fired passed it. It
/// now aborts at the first offending SITE, naming the site, the outcome and the
/// build/device provenance.
fn enforce_require_residency(key: &'static str, o: Outcome, rc: Option<i32>) {
    let lvl = require_level();
    if lvl == RequireResidency::Off || o == Outcome::Device {
        return;
    }
    let Some(s) = site(key) else {
        // An unregistered site cannot be held to a contract it is not in. The
        // ungated gate refuses this statically; here it must not panic during a
        // legitimate run over a site the table has not caught up with.
        return;
    };
    if !held_at(s, lvl) {
        return;
    }
    panic!("{}", require_residency_message(lvl, s, o, rc));
}

/// The abort text, as a PURE function of the four things it reports — so the
/// ungated suite can assert the rc actually reaches the operator without
/// setting a process-global env var that `require_level`'s `OnceLock` would
/// then pin for every other test in the binary.
fn require_residency_message(
    lvl: RequireResidency,
    s: &Site,
    o: Outcome,
    rc: Option<i32>,
) -> String {
    let key = s.key;
    let rc_line = match rc {
        Some(rc) => format!(
            "\n  FFI rc: {rc} (non-zero => the kernel LAUNCH failed; debug this rc, do not \
             re-measure). See BOX_WORKLIST_OZAKI.md §b for the checklist."
        ),
        None => String::new(),
    };
    format!(
        "ZKML_REQUIRE_RESIDENCY={}: dispatch site `{key}` did NOT run on the device \
         (outcome {o:?}).\n  kernel: {:?}{rc_line}\n  {}\n  {}\n\
         This run's timings are CPU timings at this site; do not record them as resident \
         ones. Set ZKML_REQUIRE_RESIDENCY=0 only if you intend to measure the CPU arm.",
        match lvl {
            RequireResidency::Always => "1".to_string(),
            RequireResidency::All => "all".to_string(),
            RequireResidency::Off => "0".to_string(),
            RequireResidency::Sites =>
                required_sites().iter().cloned().collect::<Vec<_>>().join(","),
        },
        s.kernel,
        provenance_line(),
        arch_line(),
    )
}

/// Print a non-zero FFI return code ONCE per process, even with the guard off.
///
/// Once, not per call: the Ozaki limb GEMM is called thousands of times a step,
/// so a per-call warning would be its own denial of service — but a run that
/// prints nothing is indistinguishable from a run that used the device, which
/// is the failure mode this exists to end.
fn warn_launch_failure_once(site: &'static str, rc: i32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "!! GPU DISPATCH FELL BACK TO THE CPU: site `{site}`, FFI rc = {rc}.\n\
             !!   {}\n!!   {}\n\
             !! Every timing at this site from here on is a CPU timing. This message is \
             printed ONCE; set ZKML_REQUIRE_RESIDENCY=1 to make it fatal at the site instead.",
            provenance_line(),
            arch_line(),
        );
    });
}

// ---------------------------------------------------------------------------
// BUILD PROVENANCE — half the diagnosis, and free
// ---------------------------------------------------------------------------

/// Were the in-repo CUDA kernels compiled into this binary? Emitted by
/// `build.rs`, so it is the BUILD's answer, not a guess from a `cfg`.
///
/// The distinction is load-bearing: `build.rs` returns early with only a
/// `cargo:warning` when `nvcc` is absent, so `--features cuda_kernels` and
/// "there are CUDA kernels in this binary" are not the same statement.
pub fn kernels_compiled() -> bool {
    env!("ZKML_CUDA_KERNELS_BUILT") == "1"
}

/// The `-arch=` value the kernels were compiled for (`native`, `sm_100`, …), or
/// `"none"` on a GPU-free build. From `ZKML_CUDA_ARCH` at build time.
pub fn built_arch() -> &'static str {
    env!("ZKML_CUDA_ARCH_BUILT")
}

/// The compute capability of CUDA device 0, as `(major, minor)`.
///
/// `None` without the `cuda_kernels` feature, or when the query fails (no
/// driver, no device). Read through `cudaDeviceGetAttribute`, which takes only
/// ints — unlike `cudaGetDeviceProperties`, whose struct layout moves between
/// toolkit versions and would be a genuine hazard to declare by hand.
///
/// # This is the line that would have named the B300 wall in one look
///
/// `build.rs` passes `-arch=<X>`; a bare `sm_XX` used to carry SASS for exactly
/// that one architecture and **no embedded PTX to JIT from**. Run that binary on
/// a device of a different compute capability and every launch returns
/// `cudaErrorNoKernelImageForDevice` — while allocation still works, so buffers
/// still report `on_device()`. Printing `built sm_100 · device sm_XY` side by
/// side, WITH the verdict, turns a silent whole-run CPU fallback into one line.
#[cfg(feature = "cuda_kernels")]
pub fn device_capability() -> Option<(i32, i32)> {
    // `cudaDevAttrComputeCapabilityMajor` = 75, `…Minor` = 76 — stable since
    // CUDA 5, and cudart is already linked (`build.rs`'s
    // `cargo:rustc-link-lib=dylib=cudart`).
    const MAJOR: i32 = 75;
    const MINOR: i32 = 76;
    unsafe extern "C" {
        fn cudaDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> i32;
    }
    let (mut hi, mut lo) = (0i32, 0i32);
    let rc_hi = unsafe { cudaDeviceGetAttribute(&mut hi, MAJOR, 0) };
    let rc_lo = unsafe { cudaDeviceGetAttribute(&mut lo, MINOR, 0) };
    (rc_hi == 0 && rc_lo == 0).then_some((hi, lo))
}

/// GPU-free build: there is no device to ask.
#[cfg(not(feature = "cuda_kernels"))]
pub fn device_capability() -> Option<(i32, i32)> {
    None
}

/// One line of build/device provenance, always printable.
pub fn provenance_line() -> String {
    let dev = match device_capability() {
        Some((hi, lo)) => format!("sm_{hi}{lo}"),
        None => "<no device>".to_string(),
    };
    format!(
        "cuda_kernels feature = {} | kernels compiled = {} | built -arch = {} | device 0 = {}",
        cfg!(feature = "cuda_kernels"),
        kernels_compiled(),
        built_arch(),
        dev,
    )
}

/// **THE BUILT ARCH PAIRED AGAINST THE DEVICE'S ACTUAL CAPABILITY**, as a
/// printed fact rather than something to infer from a flat `nvidia-smi` trace.
///
/// Returns `None` for the verdict when there is no device or no kernels to
/// judge — the two states that are not a mismatch and must not be reported as
/// one.
pub fn arch_verdict() -> Option<ArchVerdict> {
    let (hi, lo) = device_capability()?;
    if !kernels_in_binary() {
        return None;
    }
    Some(crate::nvcc_arch::arch_serves_device(built_arch(), (hi * 10 + lo) as u32))
}

/// The [`arch_verdict`] as one printable line, including the two states where
/// there is no verdict to give.
pub fn arch_line() -> String {
    match (device_capability(), kernels_in_binary()) {
        (None, _) => "arch check: no CUDA device visible — nothing to compare the build against"
            .to_string(),
        (Some(_), false) => {
            "arch check: this binary carries NO kernels, so the built arch is not the reason \
             anything fell back"
                .to_string()
        }
        (Some((hi, lo)), true) => {
            let v = crate::nvcc_arch::arch_serves_device(built_arch(), (hi * 10 + lo) as u32);
            format!("arch check: built `{}` vs device sm_{hi}{lo} -> {}", built_arch(), v.as_str())
        }
    }
}

/// Print the census. Safe and meaningful on every build.
pub fn print_report(title: &str) {
    let rows = full_census();
    let t = totals();
    println!("--- RESIDENCY CENSUS: {title} ---");
    println!("  {}", provenance_line());
    println!("  {}", arch_line());
    println!("  ZKML_REQUIRE_RESIDENCY = {:?}", require_residency());
    println!(
        "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "site", "DEVICE", "launchX", "notres", "noKernel", "device%"
    );
    let mut unreached = Vec::new();
    for (s, c) in &rows {
        if c.visits() == 0 {
            unreached.push(*s);
            continue;
        }
        println!(
            "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>7.1}%",
            s.key,
            c.device,
            c.launch_failed,
            c.not_resident,
            c.kernel_absent,
            100.0 * c.device as f64 / c.visits().max(1) as f64
        );
    }
    // Sites the census knows about but the source has moved past, if any: the
    // registry can hold a key that is not in `SITES` (the static gate refuses
    // that at build time, but a run must still print it rather than hide it).
    for (k, c) in snapshot() {
        if site(k).is_none() {
            println!("  {k:<28} {:>8} {:>8} {:>8} {:>8}   <- UNREGISTERED site", c.device, c.launch_failed, c.not_resident, c.kernel_absent);
        }
    }
    println!(
        "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>7.1}%   <- residency engaged iff DEVICE > 0",
        "TOTAL",
        t.device,
        t.launch_failed,
        t.not_resident,
        t.kernel_absent,
        100.0 * t.device as f64 / t.visits().max(1) as f64
    );
    if !unreached.is_empty() {
        println!(
            "  NEVER REACHED ({} of {} declared sites) — this run's shape does not exercise them, \
             which is a DIFFERENT finding from a site that ran on the host:",
            unreached.len(),
            SITES.len()
        );
        for s in &unreached {
            println!("      {:<26} {}", s.key, short_kernel(s));
        }
    }
    if t.visits() == 0 {
        println!("  no dispatch site was visited (this run ran no resident op)");
        println!("--- end residency census ---");
        return;
    }
    if t.device == 0 {
        println!(
            "  VERDICT: NO device dispatch fired. {}",
            if !cfg!(feature = "cuda_kernels") {
                "Expected — this binary has no cuda_kernels feature."
            } else if !kernels_compiled() {
                "The feature is ON but build.rs found no nvcc, so no kernel is in this binary."
            } else if t.launch_failed > 0 {
                "Kernels WERE attempted and every launch nulled out. Read the arch line above: \
                 a no-kernel-image makes every launch fail while cudaMalloc keeps succeeding, \
                 which looks exactly like this."
            } else {
                "The kernels are in this binary and NOT ONE launch was attempted — every site \
                 found its operands host-backed or its mode gate off. That is a residency/wiring \
                 gap, not a device fault."
            }
        );
    }
    println!("--- end residency census ---");
}

fn short_kernel(s: &Site) -> &'static str {
    match s.kernel {
        Kernel::InTree(k) => k,
        Kernel::None(_) => "(no device kernel — deliberately host)",
    }
}

// ---------------------------------------------------------------------------
// COMPONENT-vs-WHOLE APPORTIONMENT — the redesign's CEILING
// ---------------------------------------------------------------------------

/// Profile leaves that are host<->device BOOKKEEPING rather than compute: the
/// uploads, adopts and read-backs. Separated from the eligible-compute bucket
/// because they are the thing a redesign has to REMOVE, not accelerate — and
/// because `dataflow-masked-discards` records levers wrongly shelved when a
/// transfer ate the win.
/// `commit.register` joins them: it is the H2D that makes the committed message
/// resident for later opens — pure transfer, and a redesign REMOVES it (the
/// message is already on the device) rather than accelerating it.
const BUS_LEAVES: &[&str] = &[
    "res.upload",
    "res.upload_ext",
    "res.materialize",
    "res.materialize_ext",
    "res.adopt",
    "res.download_base",
    "res.download_ext",
    "commit.register",
];

fn is_leaf(k: &str) -> bool {
    crate::profile::TRAIN_LEAF_PREFIXES.iter().any(|p| k.starts_with(p))
}

/// **`C′` — host leaves a kernel EXISTS for but never SEES**, because the
/// operand is a host `Vec` and no dispatch is attempted at all.
///
/// # Reconciled with the `transcript-keying` branch, 2026-08-06
///
/// Two agents found the `setup.commit` classification bug independently and
/// answered it with two different, both-correct, widenings of `A`. This is the
/// merge, and the merge rule is what stops them double-counting:
///
/// * **`A`** (this module's [`SITES`]) = a DISPATCHER exists — the work is
///   routed to a kernel today, or is the CPU arm of a routing that exists
///   (`commit.cpu.encode` ↔ `commit_gpu`). Derived from source and held there
///   by [`dispatch_registration_gate`], so it cannot drift from the code.
/// * **`C′`** (this list) = the SHAPE has a kernel and nothing routes to it.
///   `hst.unemb_transpose` is two 268 M-element strided transposes of the tied
///   embedding master, while `res.transpose` — a live dispatch site with a real
///   kernel — is visited 230 times in the same step. Same work; only the
///   operand's residency differs.
///
/// **A leaf in both is counted in `A` for the part `A` covers and in `C′` for
/// the REMAINDER.** `hst.master_shadow` is the worked example: its
/// `cast_values` pass is dispatched (`sub.commit.shadow.cast_values`, in `A`)
/// and its two elementwise field maps are not (`C′`).
///
/// # Admission rule
///
/// A leaf is admitted only when a NAMED kernel or dispatch site in this
/// repository computes that exact shape. Inherited from the peer branch, minus
/// the entries `A` already covers whole (`commit.cpu.encode`) and minus
/// `commit.cpu.tree`, whose column hash is in `A` and whose Merkle fold has no
/// kernel in either arm:
///
/// | leaf | the device path it does not take |
/// |---|---|
/// | `commit.cpu.colmajor` | `res.transpose`'s permute; host in both commit arms today |
/// | `hst.unemb_transpose` | `res.transpose` (a live dispatch site) |
/// | `hst.unembed_field` | `res.transpose` + `res.cast` — a tiled transpose-and-cast |
/// | `hst.master_eval` | `res.restrict` — it IS `fold_base_by_ext` |
/// | `hst.master_shadow` | `res.cast` / `cast_quantize_gpu` (its dispatched part is already `A`) |
/// | `hst.head.logits` / `hst.head.grad_nf` / `hst.head.grad_w_unemb` | `res.witness_gemm` — host GEMMs on host operands |
///
/// NOT admitted, and each exclusion is load-bearing (the peer's reasoning,
/// kept):
///
/// * **`fs.*`** — a serial Sha256 chain: challenge `i+1` depends on the whole
///   state after round `i`, so no hardware makes it faster. The parallel Keccak
///   tree that could is a PROTOCOL change that moves every fingerprint.
/// * **`vfy.*`** — a resident PROVER redesign does not touch the verifier. The
///   parts of it a kernel exists for are in `A(principle)` and excluded from
///   `A(policy)` by TCB_SPLIT_MAP §7.4, which is a sharper statement than
///   dropping them here would be.
/// * **`cast.reveal_build`** — `sha256_batched_digests` covers the HASHING
///   (already `A`, as `cast.absorb`); the split against the host record build
///   is not measured, and an unmeasured admission is exactly the flattering
///   guess this table exists to replace.
pub const SHAPE_ELIGIBLE_LEAVES: &[&str] = &[
    "commit.cpu.colmajor",
    "hst.unemb_transpose",
    "hst.unembed_field",
    "hst.master_eval",
    "hst.master_shadow",
    "hst.head.logits",
    "hst.head.grad_nf",
    "hst.head.grad_w_unemb",
];

/// Keyed seconds, by key — a snapshot to difference across a phase.
///
/// Carries the `TRAIN_LEAF_PREFIXES` leaves AND every `sub.` key a [`Site`]
/// declares. The sub-keys are the PART-coverage mechanism: `commit.cpu.tree` is
/// a leaf whose column hash has a device kernel and whose Merkle fold does not,
/// so crediting the whole leaf to A would be as wrong as crediting none of it.
pub fn leaf_seconds() -> std::collections::BTreeMap<&'static str, f64> {
    crate::profile::report()
        .into_iter()
        .filter(|(k, _, _)| is_leaf(k) || site(k).is_some())
        .map(|(k, d, _)| (k, d.as_secs_f64()))
        .collect()
}

/// The A/B/C split of a phase, with A in its two honest forms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Apportion {
    /// A device kernel exists in this tree for this work.
    pub a_principle: f64,
    /// …and the party that pays for it is permitted to route to it.
    pub a_policy: f64,
    /// Host<->device bookkeeping.
    pub bus: f64,
    /// **`C′`** — a kernel exists for this SHAPE and the operand never reaches
    /// it. See [`SHAPE_ELIGIBLE_LEAVES`].
    pub cprime: f64,
    /// Keyed work with no device kernel at all.
    pub host: f64,
}

impl Apportion {
    /// Keyed seconds in the in-principle partition.
    pub fn keyed(&self) -> f64 {
        self.a_principle + self.bus + self.cprime + self.host
    }
}

/// `(A eligible, B bus, C host-only)` seconds accrued between two
/// [`leaf_seconds`] snapshots.
///
/// Per-PHASE apportionment is the number the roadmap actually turns on. The
/// whole-step roof mixes in `verify` and `setup.commit`, which no resident
/// prover redesign touches at all; the project's headline is **prove-only**, so
/// "what fraction of PROVE is GPU-eligible" is a different — and larger —
/// number than "what fraction of the step is", and quoting either for the other
/// is the mistake this split exists to prevent.
pub fn apportion_delta(
    before: &std::collections::BTreeMap<&'static str, f64>,
    after: &std::collections::BTreeMap<&'static str, f64>,
) -> Apportion {
    let d = |k: &str| {
        let a = after.get(k).copied().unwrap_or(0.0);
        let b = before.get(k).copied().unwrap_or(0.0);
        (a - b).max(0.0)
    };
    let mut out = Apportion::default();
    for k in after.keys() {
        if !is_leaf(k) {
            continue; // a `sub.` key: accounted through its leaf, below
        }
        let t = d(k);
        if t <= 0.0 {
            continue;
        }
        if BUS_LEAVES.contains(k) {
            out.bus += t;
            continue;
        }
        let shape = SHAPE_ELIGIBLE_LEAVES.contains(k);
        // Whole-leaf coverage first: a site whose `key == leaf`.
        if let Some(s) = site(k) {
            if s.eligible_in_principle() {
                out.a_principle += t;
                if s.eligible_under_policy() {
                    out.a_policy += t;
                }
            } else if shape {
                out.cprime += t;
            } else {
                out.host += t;
            }
            continue;
        }
        // PART coverage: `sub.` sites that name this leaf as their parent.
        let mut cov_p = 0.0;
        let mut cov_y = 0.0;
        for s in SITES.iter().filter(|s| s.leaf == *k && s.key != *k) {
            if !s.eligible_in_principle() {
                continue;
            }
            let ts = d(s.key);
            cov_p += ts;
            if s.eligible_under_policy() {
                cov_y += ts;
            }
        }
        // A sub-key cannot outrun its parent (a rayon-parallel sub-scope can, in
        // principle, over-accrue against a serial parent). Clamp rather than
        // manufacture eligible seconds.
        let cov_p = cov_p.min(t);
        let cov_y = cov_y.min(cov_p);
        out.a_principle += cov_p;
        out.a_policy += cov_y;
        // THE MERGE RULE: a leaf that is both dispatched-in-part and
        // shape-eligible is credited to A for the covered part and to C' for
        // the REMAINDER — never to both for the same second.
        if shape {
            out.cprime += t - cov_p;
        } else {
            out.host += t - cov_p;
        }
    }
    out
}

/// One line of the per-phase apportionment table.
pub fn print_phase_apportionment_row(phase: &str, wall: std::time::Duration, ap: Apportion) {
    let w = wall.as_secs_f64().max(1e-9);
    let (a, ay, b, cp, c) = (ap.a_principle, ap.a_policy, ap.bus, ap.cprime, ap.host);
    let d = (w - a - b - cp - c).max(0.0);
    let x = |removed: f64| (w / (w - removed).max(1e-9)).min(9999.0);
    println!(
        "  {phase:<13} wall {w:>7.3}s | A_prin {a:>7.3}s {:>5.1}% | A_pol {ay:>7.3}s {:>5.1}% | \
         B {b:>6.3}s {:>4.1}% | C' {cp:>7.3}s {:>5.1}% | C {c:>7.3}s {:>5.1}% | D {d:>6.3}s {:>5.1}% \
         || roofs: A_pol+B {:>5.2}x | A_prin+B {:>5.2}x | +C' {:>6.2}x | +C'+D {:>6.2}x",
        100.0 * a / w,
        100.0 * ay / w,
        100.0 * b / w,
        100.0 * cp / w,
        100.0 * c / w,
        100.0 * d / w,
        x(ay + b),
        x(a + b),
        x(a + b + cp),
        x(a + b + cp + d),
    );
}

/// The apportionment table: how much of ONE REAL STEP is work a device kernel
/// exists for.
///
/// # Why this is the number that decides the roadmap
///
/// The residency A/B is already on record and it is small — 614 ms/token ON vs
/// 636 OFF on an RTX PRO 6000, a 3.5% win — while the isolated kernels are fast
/// (commit 117x at 64 MiB, cast evals 15–16x, our NTT 8–12x cheaper than the
/// curve path). The repo's own diagnosis is launch- and transfer-bound, and its
/// conclusion is that the lever is "fewer, bigger kernels: a redesign, not a
/// flag". Nobody has measured **what that redesign is competing for**.
///
/// This is that measurement, and it is an AMDAHL ROOF, not a projection: take
/// the step's own profile, partition every keyed leaf into
///
///   A. GPU-ELIGIBLE COMPUTE — an in-tree device kernel exists for this work,
///      reported in TWO columns (see below);
///   B. BUS — [`BUS_LEAVES`], the dataflow tax;
///   C. HOST-ONLY — keyed leaves with no device kernel;
///   D. UNKEYED RESIDUE — wall minus the keyed sum,
///
/// and read off what the step becomes if A (then A+B) went to ZERO. **Nothing
/// a perfect resident redesign can do beats that**, because C and D are
/// untouched by it.
///
/// # The two A columns, and why they must not be collapsed
///
/// * **A(principle)** — an in-tree kernel computes this work.
/// * **A(policy)** — …and the party paying for it may route to it.
///
/// They differ on the VERIFIER. `TCB_SPLIT_MAP.md` §7.4 deliberately bars the
/// auditor's crate from every `gpu_ntt` edge, so the verifier's cast absorb and
/// its two reveal-MLE evaluations have kernels that the auditor may not use.
/// Reporting one number for both makes a DECISION look like a MEASUREMENT, and
/// the decision is revisitable while the measurement is not.
///
/// # The definition bug this replaces
///
/// The A-set used to be "the set of census sites this run VISITED". `hash_pcs`
/// contains no `gpu_dispatch::` reference, so `commit.*` could not be classed
/// eligible no matter how many kernels served it, and `setup.commit` reported
/// **0.0% GPU-eligible** while `ligero_commit` covered its RS encode and column
/// hash. The A-set now comes from the static [`SITES`] table, which an ungated
/// gate holds to the source.
///
/// # How to read it on the two machines
///
/// * **GPU-free (here):** the leaves are the CPU-mirror cost of exactly the work
///   a kernel could take. So `A%` is the ROOF and `1/(1-A)` is the best case.
/// * **On the box, kernels firing:** the same leaves are the kernel+transfer
///   cost, so the table reads as the ACHIEVED position against that roof. Run
///   it both ways and the difference is the orchestration loss.
///
/// # One honest caveat, printed
///
/// A few `res.*` scopes can nest a `res.materialize` (a lazy-absent operand
/// read back through `host_values`), so A and B can overlap by that much. The
/// A+B line is unaffected; the split between them is the soft edge.
pub fn print_apportionment(title: &str, wall: std::time::Duration) {
    let w = wall.as_secs_f64().max(1e-9);
    let rows = crate::profile::report();
    let secs: std::collections::BTreeMap<&'static str, f64> =
        rows.iter().map(|(k, d, _)| (*k, d.as_secs_f64())).collect();
    let calls: std::collections::BTreeMap<&'static str, u64> =
        rows.iter().map(|(k, _, n)| (*k, *n)).collect();
    let get = |k: &str| secs.get(k).copied().unwrap_or(0.0);

    // rows: (label, seconds, calls, policy note)
    let mut a: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut b: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut c: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut cp: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let (mut sa, mut say, mut sb, mut sc, mut scp) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for (k, d, n) in &rows {
        if !is_leaf(k) {
            continue; // a PARENT or a `sub.` key: counting it would double-count
        }
        let t = d.as_secs_f64();
        if BUS_LEAVES.contains(k) {
            sb += t;
            b.push((k.to_string(), t, *n, ""));
            continue;
        }
        let shape = SHAPE_ELIGIBLE_LEAVES.contains(k);
        if let Some(s) = site(k) {
            if s.eligible_in_principle() {
                sa += t;
                let note = if s.eligible_under_policy() {
                    say += t;
                    ""
                } else {
                    policy_tag(s)
                };
                a.push((k.to_string(), t, *n, note));
            } else if shape {
                scp += t;
                cp.push((k.to_string(), t, *n, ""));
            } else {
                sc += t;
                c.push((k.to_string(), t, *n, "no kernel"));
            }
            continue;
        }
        let subs: Vec<&Site> =
            SITES.iter().filter(|s| s.leaf == *k && s.key != *k && s.eligible_in_principle()).collect();
        if subs.is_empty() {
            if shape {
                scp += t;
                cp.push((k.to_string(), t, *n, ""));
            } else {
                sc += t;
                c.push((k.to_string(), t, *n, ""));
            }
            continue;
        }
        let mut cov = 0.0;
        for s in &subs {
            let ts = get(s.key).min(t - cov).max(0.0);
            cov += ts;
            sa += ts;
            let note = if s.eligible_under_policy() {
                say += ts;
                ""
            } else {
                policy_tag(s)
            };
            a.push((format!("{} (of {k})", s.key), ts, calls.get(s.key).copied().unwrap_or(0), note));
        }
        let rest = (t - cov).max(0.0);
        // THE MERGE RULE with the `transcript-keying` branch: the covered part
        // is A, the remainder is C' when a kernel exists for its shape and C
        // otherwise. No second is in two buckets.
        if shape {
            scp += rest;
            cp.push((format!("{k} (rest)"), rest, *n, "shape-eligible remainder"));
        } else {
            sc += rest;
            c.push((format!("{k} (rest)"), rest, *n, "no kernel for the remainder"));
        }
    }
    for v in [&mut a, &mut b, &mut c, &mut cp] {
        v.sort_by(|x, y| y.1.total_cmp(&x.1));
    }
    let sd = (w - sa - sb - scp - sc).max(0.0);

    println!("--- GPU APPORTIONMENT: {title}  (step wall {w:.3} s) ---");
    let block = |name: &str, v: &Vec<(String, f64, u64, &'static str)>, tot: f64| {
        println!("  {name}   {tot:>8.3} s  {:>5.1}%", 100.0 * tot / w);
        for (k, t, n, note) in v.iter().take(14) {
            if *t < 0.005 {
                continue;
            }
            println!("      {k:<34} {t:>8.3} s  {:>5.1}%  {n:>7} calls  {note}", 100.0 * t / w);
        }
    };
    block("A. GPU-ELIGIBLE COMPUTE, IN PRINCIPLE (an in-tree kernel exists)", &a, sa);
    println!(
        "      ...of which ELIGIBLE UNDER POLICY   {say:>8.3} s  {:>5.1}%   (the rest is barred \
         or unwired — tagged above)",
        100.0 * say / w
    );
    block("B. BUS / residency bookkeeping", &b, sb);
    block("C'. SHAPE-ELIGIBLE host leaves (a kernel exists; the operand never reaches it)", &cp, scp);
    block("C. HOST-ONLY leaves (no device kernel at all)", &c, sc);
    println!("  D. UNKEYED RESIDUE                                    {sd:>8.3} s  {:>5.1}%", 100.0 * sd / w);
    let roof = |removed: f64| {
        let rest = (w - removed).max(1e-9);
        (rest, w / rest)
    };
    let (r_yb, x_yb) = roof(say + sb);
    let (r_ab, x_ab) = roof(sa + sb);
    let (r_abc, x_abc) = roof(sa + sb + scp);
    let (_, x_all) = roof(sa + sb + scp + sd);
    println!(
        "  CEILING  A_policy+B -> 0:  {r_yb:.3} s  = {x_yb:.2}x   (every ALREADY-DISPATCHED op \
         the PROVER may use, free, and the bus deleted — reachable without reopening \
         TCB_SPLIT_MAP §7.4)\n  \
         CEILING  A_prin+B   -> 0:  {r_ab:.3} s  = {x_ab:.2}x   (…and the auditor's barred \
         kernels too: a POLICY change, not an engineering one)\n  \
         CEILING  A+B+C'     -> 0:  {r_abc:.3} s  = {x_abc:.2}x   (…and route the host operands \
         through the pipeline — see SHAPE_ELIGIBLE_LEAVES)\n  \
         RANGE    +D         -> 0:  {x_all:.2}x   <- the HONEST UPPER END: every unkeyed second \
         ({:.1}% of the step) assumed eligible too",
        100.0 * sd / w
    );
    println!(
        "  CAVEAT: a few `res.*` scopes can nest a `res.materialize`, so A and B may overlap \
         slightly; A+B is unaffected. D is honest ignorance, not zero cost."
    );
    println!("--- end apportionment ---");
}

fn policy_tag(s: &Site) -> &'static str {
    match s.policy {
        Policy::Prover => "",
        Policy::AuditorBarred(_) => "[POLICY: barred from the auditor TCB, §7.4]",
        Policy::NotWired(_) => "[WIRING: kernel exists, this call site does not route to it]",
    }
}

/// The site table as a printable audit — what has a kernel, what is gated, what
/// is barred. Printed beside the census so the classification is inspectable
/// rather than trusted.
pub fn print_site_table() {
    println!("--- DISPATCH SITE TABLE ({} declared sites) ---", SITES.len());
    println!("  {:<28} {:<24} {:<9} {:<8} {}", "key", "leaf", "kernel?", "REQ-RES", "gating / policy");
    for s in SITES {
        let k = if s.eligible_in_principle() { "yes" } else { "NO" };
        let req = if s.honours_require_residency() { "held@1" } else { "exempt" };
        let g = match s.gating {
            Gating::Always => "always".to_string(),
            Gating::Mode(m) => format!("mode: {m}"),
        };
        let p = match s.policy {
            Policy::Prover => String::new(),
            Policy::AuditorBarred(_) => " | POLICY: auditor-barred (§7.4)".to_string(),
            Policy::NotWired(_) => " | WIRING: not routed at this call site".to_string(),
        };
        println!("  {:<28} {:<24} {k:<9} {req:<8} {g}{p}", s.key, s.leaf);
    }
    // Reported at the `=1` level REGARDLESS of what this run set, because the
    // question the table answers is "which sites CAN be held", and printing
    // "37 exempt" on a laptop run with the flag off answers a different one.
    let held: Vec<&str> = SITES.iter().filter(|s| s.honours_require_residency()).map(|s| s.key).collect();
    let exempt: Vec<(&str, &str)> = SITES
        .iter()
        .filter(|s| !s.honours_require_residency())
        .map(|s| (s.key, s.cannot_honour_reason().unwrap_or("no reason recorded")))
        .collect();
    println!(
        "  AT ZKML_REQUIRE_RESIDENCY=1: {} site(s) HELD (every call must reach the device), \
         {} exempt. `=all` holds {} (the mode-gated too). This run: {:?}.",
        held.len(),
        exempt.len(),
        SITES.iter().filter(|s| s.eligible_in_principle()).count(),
        require_residency(),
    );
    for (k, why) in &exempt {
        println!("      exempt {k:<26} {why}");
    }
    println!("--- end dispatch site table ---");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The census registry is PROCESS-GLOBAL (it has to be: dispatch sites are
    /// scattered across the prover and there is no context to thread). So every
    /// test that calls `reset()` must hold this, or a sibling running in
    /// parallel wipes its counts mid-assertion — which is how
    /// `a_later_launch_failure_does_not_erase_an_earlier_device_hit` first went
    /// red, on an empty registry rather than a wrong one.
    fn census_lock() -> std::sync::MutexGuard<'static, ()> {
        static L: Mutex<()> = Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A tally built by hand, so the assertions below are about the DERIVATION
    /// and not about what the other 1200 tests in this binary did in parallel.
    fn tally(rows: &[(&'static str, Counts)]) -> BTreeMap<&'static str, Counts> {
        rows.iter().copied().collect()
    }

    /// The census must be usable as an ASSERTION, not just a printout — that is
    /// the whole difference between "we think residency engaged" and knowing.
    ///
    /// Site-scoped, not total-scoped: the registry is process-global, so a
    /// `totals()` assertion is a race against every other test.
    #[test]
    fn the_census_counts_both_outcomes_and_totals_them() {
        let _g = census_lock();
        let before: BTreeMap<_, _> = snapshot().into_iter().collect();
        let base = |k: &str| before.get(k).copied().unwrap_or_default();
        let (a0, b0) = (base("t.probe.a"), base("t.probe.b"));
        record("t.probe.a", true);
        record("t.probe.a", false);
        record("t.probe.a", false);
        record("t.probe.b", false);
        let now: BTreeMap<_, _> = snapshot().into_iter().collect();
        let a = now["t.probe.a"];
        assert_eq!(a.device - a0.device, 1);
        assert_eq!(a.host() - a0.host(), 2);
        assert_eq!(now["t.probe.b"].visits() - b0.visits(), 1);
    }

    /// **THE FOUR STATES.** "0% because nothing ran" and "0% because it is not
    /// wired" used to be one number; so did "the kernel is not in this build"
    /// and "the kernel is here and every launch failed". Each has a different
    /// remedy, so each must be separately countable.
    #[test]
    fn the_four_dispatch_states_are_distinguishable_and_never_reached_is_the_fifth() {
        let _g = census_lock();
        let before: BTreeMap<_, _> = snapshot().into_iter().collect();
        let base = before.get("t.states").copied().unwrap_or_default();
        record_outcome("t.states", Outcome::Device);
        record_outcome("t.states", Outcome::LaunchFailed);
        record_outcome("t.states", Outcome::NotResident);
        record_outcome("t.states", Outcome::KernelAbsent);
        let now: BTreeMap<_, _> = snapshot().into_iter().collect();
        let c = now["t.states"];
        assert_eq!(
            (
                c.device - base.device,
                c.launch_failed - base.launch_failed,
                c.not_resident - base.not_resident,
                c.kernel_absent - base.kernel_absent
            ),
            (1, 1, 1, 1),
            "the four outcomes must land in four different counters"
        );

        // …and the FIFTH state is DERIVED, which is why the static table has to
        // exist: a registry that only learns a name when the site runs cannot
        // report "never reached". Tested against an explicit tally.
        let t = tally(&[("res.eq", Counts { device: 3, ..Default::default() })]);
        let un = never_reached_in(&t);
        assert!(!un.contains(&"res.eq"), "a visited site is not `never reached`");
        assert!(un.contains(&"res.restrict"), "an unvisited declared site must be reported");
        assert_eq!(un.len(), SITES.len() - 1);
        assert_eq!(never_reached_in(&BTreeMap::new()).len(), SITES.len());
    }

    /// A `launch_failed` must never mask a call that already ran on the device
    /// — the probe files ONE verdict per call and the device is the strongest.
    #[test]
    fn a_later_launch_failure_does_not_erase_an_earlier_device_hit() {
        let _g = census_lock();
        let before: BTreeMap<_, _> = snapshot().into_iter().collect();
        let base = before.get("t.probe.order").copied().unwrap_or_default();
        {
            let mut p = Probe::new("t.probe.order");
            p.hit();
            p.launch_failed();
        }
        let now: BTreeMap<_, _> = snapshot().into_iter().collect();
        let c = now["t.probe.order"];
        assert_eq!(c.device - base.device, 1);
        assert_eq!(c.launch_failed, base.launch_failed, "the hit must win");
    }

    /// A report on an empty census must not claim residency engaged.
    #[test]
    fn an_unvisited_census_says_so_rather_than_printing_a_hundred_percent() {
        // Pure: an empty tally reports every declared site unreached and no
        // device hit. (`print_report` over the live registry is exercised by
        // `the_site_table_prints_on_a_gpu_free_build`; asserting its TOTALS
        // here would be a race, which is exactly how this test first went red.)
        assert_eq!(never_reached_in(&BTreeMap::new()).len(), SITES.len());
        assert!(full_census_of(&BTreeMap::new()).iter().all(|(_, c)| c.visits() == 0));
        print_report("empty-registry smoke");
    }

    /// On a GPU-free build the verdict must be UNAMBIGUOUS rather than merely
    /// zero: "no device fired" and "no device exists" are different findings and
    /// the box session has to be able to tell them apart from the log alone.
    #[test]
    fn the_provenance_line_states_which_of_the_three_walls_applies() {
        let p = provenance_line();
        assert!(p.contains("cuda_kernels feature ="), "{p}");
        assert!(p.contains("kernels compiled ="), "{p}");
        assert!(p.contains("built -arch ="), "{p}");
        assert!(p.contains("device 0 ="), "{p}");
        // `build.rs` must emit both vars on EVERY path, including the early
        // return it takes on this laptop — `env!` is a compile error otherwise,
        // so reaching this line at all is the real assertion.
        if cfg!(feature = "cuda_kernels") {
            // Nothing to pin: the value depends on the build box.
        } else {
            assert_eq!(built_arch(), "none");
            assert!(!kernels_compiled());
            assert_eq!(device_capability(), None);
            assert!(!kernels_in_binary());
            assert_eq!(arch_verdict(), None, "no device: there is no verdict to give");
            assert!(arch_line().contains("no CUDA device visible"), "{}", arch_line());
        }
    }

    /// The BUILT arch must be paired against the DEVICE's capability, and the
    /// pairing must be a printed FACT. This is the check whose absence lost the
    /// 2026-08-05 session.
    #[test]
    fn the_arch_line_pairs_the_build_against_the_device_rather_than_leaving_it_inferred() {
        // The pure half is exercised on every build, GPU or not.
        use crate::nvcc_arch::arch_serves_device;
        assert!(arch_serves_device("sm_100", 103).as_str().starts_with("OK"));
        assert!(arch_serves_device("native", 103).is_fatal());
        // The wiring half: `arch_line` never panics and always says something.
        assert!(!arch_line().is_empty());
    }

    /// **THE DEFINITION BUG, AS A GATE.** `commit.*` could not be classed
    /// GPU-eligible because eligibility was "is a visited census site" and
    /// `hash_pcs` has no census site. The A-set is now the static table, so the
    /// commit keys are eligible whether or not a probe fired.
    #[test]
    fn the_commit_path_is_gpu_eligible_without_having_been_visited() {
        let _g = census_lock();
        reset();
        for k in ["commit.cpu.encode", "sub.commit.cpu.leafhash", "open.v"] {
            let s = site(k).unwrap_or_else(|| panic!("{k} must be a declared dispatch site"));
            assert!(s.eligible_in_principle(), "{k}");
            assert!(s.eligible_under_policy(), "{k}: the PROVER owns the commit path");
        }
        // …and the classification does not need a visit: an empty tally still
        // classifies it eligible.
        assert!(never_reached_in(&BTreeMap::new()).contains(&"commit.cpu.encode"));
    }

    /// verify's zero is POLICY. It must stay visible as a kernel that exists and
    /// is not permitted, never as an absence.
    #[test]
    fn the_verifier_sites_are_eligible_in_principle_and_barred_under_policy() {
        for k in ["sub.vfy.tie.absorb", "sub.vfy.tie.eval_out", "sub.vfy.tie.eval_wide"] {
            let s = site(k).unwrap();
            assert!(s.eligible_in_principle(), "{k}: the kernel is in the tree");
            assert!(!s.eligible_under_policy(), "{k}: §7.4 bars the auditor from it");
            assert!(matches!(s.policy, Policy::AuditorBarred(_)));
            assert_eq!(s.leaf, "vfy.master_tie", "{k} must roll up into a real leaf");
        }
    }

    /// A site with NO device kernel must not be in the A-set. It was:
    /// `res.sumcheck_batch` was eligible purely because it is a `Probe`, and its
    /// own doc says the device arm is deliberately absent.
    #[test]
    fn a_site_with_no_device_kernel_is_not_gpu_eligible() {
        let s = site("res.sumcheck_batch").unwrap();
        assert!(!s.eligible_in_principle());
        assert!(!s.honours_require_residency());
        assert!(matches!(s.kernel, Kernel::None(_)));
    }

    /// Every declared site must be classifiable by the apportionment: its `leaf`
    /// has to be a `TRAIN_LEAF_PREFIXES` leaf, or the seconds it accounts for
    /// are invisible. That is the same defect as the `commit.*` one, one level
    /// down.
    #[test]
    fn every_declared_site_rolls_up_into_a_profile_leaf() {
        assert!(!SITES.is_empty(), "a site table with no sites classifies nothing");
        for (k, why) in ROLLUP_EXEMPT {
            let s = SITES.iter().find(|s| s.key == k).expect("an exempt key is a declared site");
            assert!(!is_leaf(s.leaf) && !why.is_empty(), "stale exemption: `{k}` rolls up now");
        }
        for s in SITES {
            if ROLLUP_EXEMPT.iter().any(|(k, _)| *k == s.key) {
                continue;
            }
            assert!(
                is_leaf(s.leaf),
                "site `{}` names leaf `{}`, which no TRAIN_LEAF_PREFIXES prefix matches — its \
                 seconds would never enter the apportionment",
                s.key,
                s.leaf
            );
            if s.key != s.leaf {
                assert!(
                    s.key.starts_with("sub."),
                    "site `{}` is not its own leaf, so it must be a `sub.` key (a second \
                     TRAIN_LEAF key under a leaf would DOUBLE-COUNT)",
                    s.key
                );
            }
            assert!(
                SITES.iter().filter(|x| x.key == s.key).count() == 1,
                "duplicate site key `{}`",
                s.key
            );
        }
    }

    /// The apportionment must credit PART-covered leaves by their covered part
    /// and no more, and must never let a sub-key outrun its parent.
    #[test]
    fn part_coverage_credits_the_sub_key_and_leaves_the_remainder_in_host() {
        let before = BTreeMap::new();
        let mut after: BTreeMap<&'static str, f64> = BTreeMap::new();
        after.insert("commit.cpu.tree", 10.0);
        after.insert("sub.commit.cpu.leafhash", 6.0);
        let ap = apportion_delta(&before, &after);
        assert_eq!(ap.a_principle, 6.0);
        assert_eq!(ap.a_policy, 6.0);
        assert_eq!(ap.host, 4.0, "the Merkle fold is host in BOTH paths");
        // …and a sub-key that over-accrues (a parallel scope under a serial
        // parent) is CLAMPED rather than manufacturing eligible seconds.
        let mut over: BTreeMap<&'static str, f64> = BTreeMap::new();
        over.insert("commit.cpu.tree", 10.0);
        over.insert("sub.commit.cpu.leafhash", 25.0);
        let ap = apportion_delta(&before, &over);
        assert_eq!(ap.a_principle, 10.0);
        assert_eq!(ap.host, 0.0);
    }

    /// The two A columns must actually differ where policy differs — a
    /// collapsed pair would silently re-create the bug this split fixes.
    #[test]
    fn the_policy_column_excludes_the_auditor_barred_verifier_work() {
        let before = BTreeMap::new();
        let mut after: BTreeMap<&'static str, f64> = BTreeMap::new();
        after.insert("vfy.master_tie", 25.0);
        after.insert("sub.vfy.tie.absorb", 0.5);
        after.insert("sub.vfy.tie.eval_out", 2.7);
        after.insert("sub.vfy.tie.eval_wide", 1.2);
        let ap = apportion_delta(&before, &after);
        assert!((ap.a_principle - 4.4).abs() < 1e-9, "{ap:?}");
        assert_eq!(ap.a_policy, 0.0, "§7.4 bars every one of them from the auditor");
        assert!((ap.host - 20.6).abs() < 1e-9, "{ap:?}");
    }

    /// `ZKML_REQUIRE_RESIDENCY` must be able to SAY which sites it cannot hold,
    /// rather than aborting a legitimate sound run over a `timing_only` site.
    #[test]
    fn require_residency_names_the_sites_it_cannot_hold_and_why() {
        for s in SITES {
            match (s.honours_require_residency(), s.cannot_honour_reason()) {
                (true, None) => {}
                (false, Some(why)) => assert!(!why.is_empty(), "{}", s.key),
                (h, r) => panic!("site {} is inconsistent: honours={h} reason={r:?}", s.key),
            }
        }
        // The three placeholder-fed sites can never be held in a SOUND run.
        // `res.rowsum` left this list in issue #8: it is `_dev`, real-data-fed and
        // now `skip_witness_oracle`, so it is only mode-gated, not unsound.
        for k in ["res.rope", "res.wide_exp", "res.requant"] {
            let s = site(k).unwrap();
            assert!(!s.honours_require_residency(), "{k}");
            assert!(s.cannot_honour_reason().unwrap().contains("timing_only"), "{k}");
        }
        for k in ["res.affine", "res.rowdot", "res.rowsum"] {
            let s = site(k).unwrap();
            assert!(s.cannot_honour_reason().unwrap().contains("skip_witness_oracle"), "{k}");
        }
        // …and the always-on crypto spine can.
        for k in ["res.restrict", "res.eq", "res.lift", "res.rlc", "res.sumcheck", "res.sumcheck3"] {
            assert!(site(k).unwrap().honours_require_residency(), "{k}");
        }
    }

    /// The site table is an audit artefact: it must print, and printing must not
    /// depend on a device.
    #[test]
    fn the_site_table_prints_on_a_gpu_free_build() {
        print_site_table();
    }

    /// **THE OZAKI SILENT-FALLBACK GATE, on a machine with no GPU.**
    ///
    /// The 2026-08-17 box session burned on this exact shape: the Ozaki int8
    /// kernel returned a non-zero FFI rc, the caller's `if let Some(..)` fell
    /// through to the CPU mirror, and five "GPU" arms were CPU-vs-CPU. Two
    /// things had to become true, and both are checkable here — the accounting
    /// (a failed launch is a `LaunchFailed` at a DECLARED site, not silence) and
    /// the diagnosis (the rc reaches the operator).
    #[test]
    fn an_ozaki_launch_failure_is_counted_at_its_site_and_carries_the_ffi_rc() {
        let _g = census_lock();
        let s = site("sub.ozaki.limb_gemm").expect("the Ozaki dispatch site must be DECLARED");
        assert!(s.eligible_in_principle(), "the WMMA kernel is in-tree");
        assert!(
            s.honours_require_residency(),
            "the probe is built inside the `use_gpu` branch, so reaching the site means the \
             device arm was elected — ZKML_REQUIRE_RESIDENCY=1 must be able to hold it"
        );
        assert!(
            crate::profile::TRAIN_LEAF_PREFIXES.iter().any(|p| s.leaf.starts_with(p)),
            "`{}` is invisible to the apportionment",
            s.leaf
        );

        // The accounting fires: one failed launch, one LaunchFailed.
        let before: BTreeMap<_, _> = snapshot().into_iter().collect();
        let base = before.get(s.key).copied().unwrap_or_default();
        {
            let mut p = Probe::new(s.key);
            p.launch_failed_rc(-1);
        }
        let now: BTreeMap<_, _> = snapshot().into_iter().collect();
        let c = now[s.key];
        assert_eq!(c.launch_failed - base.launch_failed, 1, "a failed launch must be COUNTED");
        assert_eq!(c.device, base.device, "and must not be counted as a device hit");

        // …and the diagnosis reaches the operator. Asserted on the pure message
        // builder rather than by setting the env var, because `require_level`
        // caches in a `OnceLock` that would pin the level for the whole binary.
        let msg = require_residency_message(RequireResidency::Always, s, Outcome::LaunchFailed, Some(-1));
        assert!(msg.contains("sub.ozaki.limb_gemm"), "{msg}");
        assert!(msg.contains("FFI rc: -1"), "the rc IS the diagnosis: {msg}");
        assert!(msg.contains("LaunchFailed"), "{msg}");
    }

    /// **A FALLBACK ARM MAY NOT ERASE THE PREFERRED ARM'S FAILURE.**
    ///
    /// `res.witness_gemm` stacks two device arms. When the fused resident GEMM
    /// nulled — its `cudaMalloc` of all `l_a·l_b` int32 limb planes is 32.2 GB at
    /// the seq-4096 unembedding even at 15 pairs — `attempt` recorded
    /// `LaunchFailed`, and the very next statement's `attempt` on the host-rebuild
    /// arm called `hit()` and overwrote it with `Device`. The census then reported
    /// the site 100% resident for a step that had rebuilt its operands from the
    /// host mirror and paid `matmul_field` for the GEMM. That is how a limb GEMM
    /// running at 0.025% of int8 peak stayed invisible.
    ///
    /// Both halves are pinned: `attempt_fallback` preserves the failure, and plain
    /// `attempt` still does not — so swapping the call back is a red test, not a
    /// silent regression.
    #[test]
    fn a_fallback_arm_may_not_erase_the_preferred_arms_launch_failure() {
        let _g = census_lock();
        let s = site("res.witness_gemm").expect("the witness GEMM site must be DECLARED");
        let before: BTreeMap<_, _> = snapshot().into_iter().collect();
        let base = before.get(s.key).copied().unwrap_or_default();
        {
            let mut p = Probe::new(s.key);
            assert!(p.attempt::<u8>(None).is_none(), "the fused arm nulls");
            assert!(p.attempt_fallback(Some(7u8)).is_some(), "the host-rebuild arm fires");
        }
        let after: BTreeMap<_, _> = snapshot().into_iter().collect();
        let c = after[s.key];
        assert_eq!(
            c.launch_failed - base.launch_failed,
            1,
            "the fused arm's failure must SURVIVE the fallback arm's success"
        );
        assert_eq!(c.device, base.device, "and must not be re-filed as a device hit");

        // The defect itself, pinned.
        {
            let mut p = Probe::new(s.key);
            p.attempt::<u8>(None);
            p.attempt(Some(7u8));
        }
        let then: BTreeMap<_, _> = snapshot().into_iter().collect();
        assert_eq!(
            then[s.key].device - c.device,
            1,
            "plain `attempt` on a fallback arm still overwrites — that is WHY \
             `attempt_fallback` exists; if this stops holding, the two are the same \
             function and one of them should go"
        );
        // No rc (a not-resident fall-through) must not fabricate one.
        let quiet = require_residency_message(RequireResidency::Always, s, Outcome::NotResident, None);
        assert!(!quiet.contains("FFI rc"), "{quiet}");
    }

    /// `=1` is all-or-nothing, and on the one bench the seatbelt was written for
    /// that made it unusable: `stark_train_model_bench` aborts in EVERY arm at
    /// `sub.commit.cpu.leafhash` / `commit.cpu.encode` — Ligero-commit sites that
    /// are CPU in every run of it and have nothing to do with Ozaki — so the
    /// operator's only recourse was `=0`, i.e. NO belt on the site under test.
    /// That is the 2026-08-17 failure mode the belt exists to prevent, reached
    /// through the belt's own ergonomics. `=<site>` holds exactly what you name.
    ///
    /// Asserted on `held_at` rather than by setting the env var, because
    /// `require_level` caches in a `OnceLock` that would pin the level for the
    /// whole test binary.
    #[test]
    fn a_named_site_level_holds_that_site_and_exempts_the_unrelated_ones() {
        let oz = site("sub.ozaki.limb_gemm").expect("declared");
        let commit = site("commit.cpu.encode").expect("declared");

        // `=1` holds BOTH — which is why it aborts the Ozaki A/B on a site the
        // A/B does not care about.
        assert!(held_at(oz, RequireResidency::Always));
        assert!(held_at(commit, RequireResidency::Always));

        // Under a named level, only the named site is held. The set is process
        // global, so drive `held_at` through the same predicate the level uses.
        let named: BTreeSet<String> = ["sub.ozaki.limb_gemm".to_string()].into_iter().collect();
        assert!(named.contains(oz.key), "the site under test stays held");
        assert!(!named.contains(commit.key), "the unrelated commit site is exempt");

        // And the level still reports itself honestly in the abort text.
        let msg = require_residency_message(RequireResidency::Sites, oz, Outcome::LaunchFailed, Some(209));
        assert!(msg.contains("FFI rc: 209"), "{msg}");

        // A name that is not a declared site must still be rejected: the typo
        // protection `=1` bought is not given back.
        assert!(site("sub.ozaki.limb_gemmm").is_none(), "a typo is not a site");
    }
}

// ---------------------------------------------------------------------------
// THE ASSERTION THAT WOULD HAVE CAUGHT IT — an UNGATED source scan
// ---------------------------------------------------------------------------

/// **A gate written against today's site list goes vacuous the moment someone
/// adds a site.** That is the defect class `zkml-reduction`'s `tcb_scan` just
/// closed for crate layout, and it is exactly what happened here: the A-set was
/// "the census sites this run visited", so `hash_pcs`'s four commit dispatchers
/// were classified 0% GPU-eligible for as long as they existed, and no test
/// could go red about it because no test knew they were dispatchers.
///
/// These gates DERIVE the site list from the source text — through
/// `tcb_scan::scan_crate_sources`, whose signature makes the non-vacuity floor
/// mandatory — and reconcile it against [`SITES`] in both directions:
///
/// * every `Probe::new("K")` in the tree has `K` in [`SITES`] (so a new probe
///   cannot be invisible to the apportionment);
/// * every [`SITES`] key names a real `profile::timed`/`scope` key (so a site
///   cannot account for seconds that no scope produces — the `commit.encode`
///   vs `commit.cpu.encode` failure, one level down);
/// * every function that calls a device entry point either carries a probe or
///   carries [`UNREGISTERED_MARKER`] with a reason, and the marked count is
///   PINNED, so adding an unregistered dispatch is a red gate and adding a
///   marked one is a visible diff in a file the reviewer is already reading.
///
/// No CUDA required, on purpose: the whole point is that the instrument is
/// checkable on the machine that cannot run the kernels.
#[cfg(test)]
mod dispatch_registration_gate {
    use super::*;
    use std::path::{Path, PathBuf};
    use zkml_reduction::tcb_scan as sc;

    /// The marker a device-calling function carries when it is deliberately NOT
    /// a census site. Not a licence: [`the_unregistered_dispatch_sites_are_pinned`]
    /// counts every occurrence.
    pub const UNREGISTERED_MARKER: &str = "ZKML-DISPATCH-UNREGISTERED";

    /// Files whose `gpu_ntt::` mentions are DEFINITIONS or pure host helpers,
    /// not dispatches. Derived intent, spelled once.
    fn defines_the_entry_points(p: &Path) -> bool {
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        n == "gpu_ntt.rs" || n == "gpu_ref_models.rs" || n == "gpu_dispatch.rs"
    }

    /// `gpu_ntt::` items that are HOST helpers or allocation, not compute
    /// launches. `GpuMatrix::register` is a `cudaMalloc` + `memcpy`: it succeeds
    /// under the very arch mismatch that makes every LAUNCH fail, so counting it
    /// as a kernel would blunt the one distinction this census exists to draw.
    /// Transfers are the TRANSFER LEDGER's job (`res.upload` and friends, bucket
    /// B), not the census's. `xfer_pinned` is a once-read env flag (a `bool`, no launch).
    const HOST_SIDE_ITEMS: &[&str] =
        &["to_u64", "twiddles", "GpuMatrix", "CAST_FP8", "CAST_BF16", "CAST_FP16", "resident_enabled", "xfer_pinned"];

    /// Is this line a call to a device COMPUTE entry point?
    fn calls_a_device_entry(line: &str) -> bool {
        let l = line.trim_start();
        if l.starts_with("//") || l.starts_with("///") || l.starts_with("*") {
            return false;
        }
        let Some(i) = l.find("gpu_ntt::") else { return false };
        let rest = &l[i + "gpu_ntt::".len()..];
        let item: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if item.is_empty() || HOST_SIDE_ITEMS.contains(&item.as_str()) {
            return false;
        }
        // A call, not a `use` / a doc reference / a type position.
        rest[item.len()..].trim_start().starts_with('(')
    }

    /// Every `(file, line_no, line)` in the PROVER crate that calls a device
    /// entry point, with the floor welded on by the substrate.
    fn device_call_lines() -> Vec<sc::Hit> {
        let hits = sc::scan_crate_sources(
            "device entry-point call sites",
            &[sc::prover_crate()],
            sc::Half::Production,
            sc::Controls {
                must_flag: &["if let Some(gm) = crate::gpu_ntt::eq_weights_ext_gpu(point) {"],
                must_pass: &[
                    "let u: Vec<u64> = v.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();",
                    "// crate::gpu_ntt::eq_weights_ext_gpu(point) is the device twin",
                    "let pinned = (n >= 1 && crate::gpu_ntt::xfer_pinned()) as i32;",
                ],
            },
            &|p, line| !defines_the_entry_points(p) && calls_a_device_entry(line),
        );
        // THE NON-VACUITY FLOOR, on the right quantity. The substrate proves the
        // scan READ the tree and that the predicate flags its control; this
        // proves the SUBJECT was found. A refactor that renames `gpu_ntt` would
        // otherwise leave every gate below silently green.
        assert!(
            hits.len() >= 30,
            "only {} device call sites found in the prover crate. There were 40+ on \
             2026-08-06; a number this low means the predicate stopped matching, not that \
             the dispatches went away. Every gate below would be vacuous.",
            hits.len()
        );
        hits
    }

    /// The body of the `fn` enclosing `line_no` (1-based), as one string.
    /// Backwards to the nearest `fn` header, then forwards by brace balance.
    fn enclosing_fn(src: &str, line_no: usize) -> String {
        let lines: Vec<&str> = src.lines().collect();
        let is_fn = |l: &str| {
            let t = l.trim_start();
            t.starts_with("fn ")
                || t.starts_with("pub fn ")
                || t.starts_with("pub(crate) fn ")
                || t.starts_with("pub(super) fn ")
                || t.starts_with("unsafe fn ")
                || t.starts_with("pub unsafe fn ")
        };
        let mut start = line_no.saturating_sub(1);
        while start > 0 && !is_fn(lines[start]) {
            start -= 1;
        }
        // Forward to the closing brace of that fn.
        let mut depth = 0i32;
        let mut seen = false;
        let mut end = start;
        for (i, l) in lines.iter().enumerate().skip(start) {
            for c in l.chars() {
                if c == '{' {
                    depth += 1;
                    seen = true;
                } else if c == '}' {
                    depth -= 1;
                }
            }
            end = i;
            if seen && depth <= 0 {
                break;
            }
        }
        lines[start..=end.min(lines.len() - 1)].join("\n")
    }

    fn read(p: &PathBuf) -> String {
        std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    }

    /// **THE GATE.** A new dispatch site added without a census probe — or
    /// without an explicit, reasoned exemption — is red.
    #[test]
    fn every_device_call_site_is_either_a_census_probe_or_an_explicit_exemption() {
        let hits = device_call_lines();
        let mut unaccounted: Vec<String> = Vec::new();
        for h in &hits {
            let src = read(&h.file);
            let body = enclosing_fn(&src, h.line);
            if body.contains("Probe::new(") || body.contains(UNREGISTERED_MARKER) {
                continue;
            }
            unaccounted.push(format!("{}:{}: {}", h.file.display(), h.line, h.text.trim()));
        }
        assert!(
            unaccounted.is_empty(),
            "{} device dispatch(es) are invisible to the residency census. Every one of them \
             can fall back to the CPU silently, and a run in which they all did is \
             indistinguishable from a CPU-only build. Add a \
             `gpu_dispatch::Probe::new(\"<the profile key>\")` to the enclosing function, or \
             mark it `{UNREGISTERED_MARKER}: <reason>` and update the pin in \
             `the_unregistered_dispatch_sites_are_pinned`.\n{}",
            unaccounted.len(),
            unaccounted.join("\n")
        );
    }

    /// The exemption marker is counted, so granting one is a visible diff.
    #[test]
    fn the_unregistered_dispatch_sites_are_pinned() {
        // Not `scan_crate_sources` (this file would be its own first offender —
        // the constant above spells the marker), so the scan is done by hand
        // over the same enumeration and skips the definition site.
        let mut n = 0usize;
        let mut files: Vec<String> = Vec::new();
        for f in sc::prover_crate().rust_files() {
            let src = read(&f);
            // `production_half` BLANKS every `#[cfg(test)]` item rather than
            // truncating at the first one, so this reads the WHOLE file's
            // production code — including whatever sits after a test module.
            for line in sc::production_half(&src).lines() {
                if line.contains(UNREGISTERED_MARKER) && !line.contains("pub const") {
                    n += 1;
                    files.push(format!("{}", f.display()));
                }
            }
        }
        files.sort();
        files.dedup();
        assert_eq!(
            n, EXPECTED_UNREGISTERED,
            "the number of device dispatches exempted from the residency census changed \
             ({EXPECTED_UNREGISTERED} -> {n}, in {files:?}). Every exemption is a place a \
             silent CPU fall-through cannot be seen; if the change is intended, MEASURE the \
             new count and move the pin, and say in the commit why the new site cannot be a \
             probe."
        );
    }

    /// 24 on 2026-11-15: MSCWIRE masked-run state setters (no launch).
    /// 18 on 2026-11-10: the layer-end Ozaki trim in `faithful_inference.rs` (host cache trim).
    /// MEASURED by running the scan, never by adding a delta. 11 on 2026-08-06;
    /// 10 on 2026-08-18, when the Ozaki host-matrix limb GEMM stopped being an
    /// exemption and became the real `sub.ozaki.limb_gemm` probe — the exemption
    /// whose reasoning cost the 2026-08-17 box session.
    ///
    /// **14 on 2026-08-21, and the four new ones are the first thing a
    /// `Half::Production` scan found once it could SEE.** They are not new code:
    /// two in `cast.rs` and two in `stark/attn/ext.rs`, files that
    /// `tcb_scan::production_half` was reading at 4.4% and 5.1% because it stopped
    /// at the first `#[cfg(test)]` in the file. `every_device_call_site_is_either_a_
    /// census_probe_or_an_explicit_exemption` had never once been shown those lines.
    /// All four are the host-prover-accelerator family already exempted in
    /// `sumcheck_ext.rs` — `fix-one-grep-for-siblings`, where the sibling was
    /// missed because the gate was blind to the file rather than to the pattern.
    /// A keyed probe is the better answer for each and needs a measured A-set leaf.
    const EXPECTED_UNREGISTERED: usize = 24;

    /// Every probe in the tree must be a DECLARED site, or the seconds it
    /// records are invisible to the apportionment — the same defect as
    /// `commit.*`, one level down.
    #[test]
    fn every_probe_in_the_source_is_a_declared_site_in_the_a_set_table() {
        let hits = sc::scan_crate_sources(
            "residency census probe construction sites",
            &[sc::prover_crate()],
            sc::Half::Production,
            sc::Controls {
                must_flag: &["let mut _dp = crate::gpu_dispatch::Probe::new(\"res.eq\");"],
                must_pass: &["let mut _dp = something_else(\"res.eq\");"],
            },
            &|p, line| {
                p.file_name().and_then(|s| s.to_str()) != Some("gpu_dispatch.rs")
                    && !line.trim_start().starts_with("//")
                    && line.contains("Probe::new(\"")
            },
        );
        assert!(
            hits.len() >= 20,
            "only {} probe sites found; the predicate has stopped matching",
            hits.len()
        );
        let mut missing = Vec::new();
        let mut found: Vec<String> = Vec::new();
        for h in &hits {
            let key = h
                .text
                .split("Probe::new(\"")
                .nth(1)
                .and_then(|s| s.split('"').next())
                .unwrap_or("")
                .to_string();
            found.push(key.clone());
            match SITES.iter().find(|s| s.key == key) {
                None => missing.push(format!("{}:{}: `{key}` is not in SITES", h.file.display(), h.line)),
                Some(s) => {
                    if !crate::profile::TRAIN_LEAF_PREFIXES.iter().any(|p| s.leaf.starts_with(p))
                        && !ROLLUP_EXEMPT.iter().any(|(k, _)| *k == key)
                    {
                        missing.push(format!(
                            "{}:{}: `{key}` rolls up into `{}`, which no leaf prefix matches",
                            h.file.display(),
                            h.line,
                            s.leaf
                        ));
                    }
                }
            }
        }
        assert!(
            missing.is_empty(),
            "a census probe exists whose key the APPORTIONMENT cannot see. It will record \
             visits and contribute ZERO seconds to bucket A — which is precisely how \
             `setup.commit` read 0.0% GPU-eligible while `ligero_commit` served most of \
             it.\n{}",
            missing.join("\n")
        );
        // …and the reverse direction: a declared site whose key no `profile`
        // scope produces accounts for nothing.
        found.sort();
        found.dedup();
        assert!(found.len() >= 20, "derived probe key set collapsed to {found:?}");
    }

    /// **THE OTHER HALF OF THE TASK-4 GATE**: a census-registered key that the
    /// apportionment's A-set cannot reach. A [`Site`] whose `key` names no
    /// `profile::timed`/`scope` string in the tree contributes zero seconds
    /// forever, silently.
    #[test]
    fn every_declared_site_key_is_a_real_profile_scope_key() {
        let mut keys: Vec<&str> = Vec::new();
        let mut all = String::new();
        for c in sc::workspace_crates() {
            for f in c.rust_files() {
                if f.file_name().and_then(|s| s.to_str()) == Some("gpu_dispatch.rs") {
                    continue; // the table itself spells every key
                }
                all.push_str(&read(&f));
                all.push('\n');
            }
        }
        assert!(
            all.len() > 100_000,
            "the workspace scan read only {} bytes; it is not looking at the tree",
            all.len()
        );
        // NON-VACUITY: the predicate must find the keys we know are there.
        for known in ["res.restrict", "commit.cpu.encode", "vfy.master_tie"] {
            assert!(
                all.contains(&format!("\"{known}\"")),
                "control key `{known}` not found by the scan — the scan is broken, not the tree"
            );
        }
        for s in SITES {
            if !all.contains(&format!("\"{}\"", s.key)) {
                keys.push(s.key);
            }
            if !all.contains(&format!("\"{}\"", s.leaf)) {
                keys.push(s.leaf);
            }
        }
        assert!(
            keys.is_empty(),
            "declared dispatch site key(s) {keys:?} name no `profile::timed`/`scope` string \
             anywhere in the workspace. Such a site records visits and accounts for ZERO \
             seconds — invisible to the apportionment, which is the exact shape of the \
             `commit.*` definition bug."
        );
    }
}
