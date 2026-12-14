//! **The auditor's reduction — the code that CHECKS a proof, and nothing that
//! builds one.**
//!
//! `zkml-verifier` owns the STATEMENT and must keep its empty `[dependencies]`
//! table: that is what makes "a statement cannot hold a prover handle" a compile
//! error. It cannot own the REDUCTION, because the reduction is arkworks field
//! arithmetic and SHA-256 (`Goldilocks` is `Fp64<MontBackend<..>>`; see
//! `TCB_SPLIT_MAP.md` §2). So the boundary is two crates:
//!
//! ```text
//!     zkml-verifier   <--   zkml-reduction   <--   zkml-proto
//!     (0 dependencies)      (this crate)           (the prover)
//! ```
//!
//! The arrow still only points one way. This crate may name `Goldilocks`; it
//! CANNOT name `GpuPipeline`, `DeviceResident`, `LigeroProverState`,
//! `LayerCapture` or `MlpHalfWitness`, because `zkml-proto` is not in its
//! dependency table and Cargo refuses the cycle.
//!
//! # What is here today
//!
//! **Stratum 0 of `TCB_SPLIT_MAP.md` §3: the pure SHARED leaves.** Encodings and
//! arithmetic that prover and verifier must agree on bit-exactly, with no
//! prover/verifier split to make — zero `prove_*`, zero `verify_*`, zero edges
//! out of the stratum:
//!
//! | module | what it is |
//! |---|---|
//! | [`registry`] | lock-free type-keyed table cache |
//! | [`profile`] | timing scopes (inert unless enabled) |
//! | [`wide`] | wide-magnitude integer arithmetic |
//! | [`dyadic`] | the `Dyadic` trait — `(sign, mantissa, exponent)`, the encoding EVERYTHING speaks |
//! | [`fixed`], [`fp32`], [`fp16`], [`bf16`], [`fp8`] | the number formats |
//! | [`transcript`] | the Fiat-Shamir transcript — SHARED by force: two copies can drift |
//! | [`goldilocks`] | the field, and `challenge_goldilocks2` |
//! | [`reveal_record`] | the cast-reveal byte layout + its chunk-tree framing (was in `cast`) |
//! | [`matmul`] | `EvalClaim` — the claim currency every `verify_*` signature names |
//!
//! `zkml-proto` re-exports every one of these under its old path, so
//! `crate::dyadic::Dyadic` still resolves at ~1900 call sites and this move
//! changes no behaviour anywhere.
//!
//! **Stratum 1 has begun**: [`sumcheck_ext`] is the first module split ITEM BY
//! ITEM — its four `verify_*` entry points and the `S` items that define the
//! Fiat-Shamir image are here; every `prove_*`, fold and device fast path stayed
//! in `zkml-proto`. [`hash_pcs`] is the second and the most load-bearing: the
//! Ligero commitment/opening types, `verify_base`/`verify_ext` and the Merkle,
//! RS-encode and opening-absorb leaves — the TERMINAL binding every proof in the
//! repo anchors on. `LigeroProverState`, `commit`, `open`, `open_ext` and every
//! device path stayed behind `zkml_proto::hash_pcs::MultilinearPcsProve`.
//!
//! **Stratum 1, second pass** (TCB_SPLIT_MAP.md §7): [`scale`] — the whole scale
//! algebra, a stratum-0 module the first pass missed; [`sumcheck`],
//! [`hadamard`], [`lookup`], [`stark::attn::base`], [`stark::requant_ext`],
//! [`stark::wide_exp_ext`] split item by item; [`wide_exp`]'s SPECIFICATION
//! (`WideExpConfig::absorb` and `WideExpTables::matches_spec`, the check that
//! closes the constant-table forgery in which a proven LM-head softmax was
//! exactly uniform regardless of the logits); [`field_bound`] — a bound with two
//! definitions is not a bound; and, in [`matmul`], `Matrix`, because
//! `stark::attn::base::verify_matmul_public_b` recomputes the public operand's
//! restriction rather than reading it. [`cast`] holds cast's magnitude window.
//! [`pcs`] holds `PcsError` and nothing else, on purpose: its curve types would
//! put `ark-ec` and `ark-std` in the auditor's TCB to host a PRODUCTION-DEAD
//! family, so those verifiers are deletion candidates rather than move targets.
//!
//! # What is NOT here yet
//!
//! The rest of the reduction. `TCB_SPLIT_MAP.md` §5.2 lists the remainder in
//! MEASURED dependency order (the first pass's order was not executable — see
//! the three corrections there). Until it lands, `zkml_verify_file` still links
//! `zkml-proto` and the auditor's TCB is still the whole prover.
//!
//! Two mechanical taxes every further step pays, both learned by executing the
//! ones above: an INHERENT IMPL cannot follow its type out of the crate (it has
//! to be respelled as an extension trait, and every call site imports it — see
//! [`hash_pcs`]'s note on `MultilinearPcsProve`), and a moved struct's PRIVATE FIELDS
//! stop being reachable from its tests, which is fixed with accessors and
//! `from_parts`, never by making the fields `pub`.

pub mod bf16;
pub mod cast;
pub mod committed_cast_lean;
pub mod committed_cast_logup;
pub mod committed_requant;
pub mod committed_requant_skeleton;
pub mod committed_wide_exp;
pub mod committed_rowscale;
pub mod drmsnorm;
pub mod dyadic;
pub mod embed_scatter;
pub mod field_bound;
pub mod fixed;
pub mod fp16;
pub mod fp32;
pub mod fp8;
pub mod goldilocks;
pub mod hadamard;
pub mod hash_pcs;
pub mod logup_ftree_verify;
pub mod lookup;
pub mod matmul;
pub mod pcs;
pub mod privacy_profile;
pub mod profile;
pub mod proof_codec;
pub mod registry;
/// **THE AUDITOR'S RESIDENT HALVES** — same paths as `zkml_proto::resident`.
pub mod resident;
pub mod reveal_record;
pub mod rope;
pub mod rowscale_certify;
pub mod runtime;
pub mod rsqrt;
pub mod scale;
/// **THE AUDITOR'S STARK-BET HALVES** — same paths as `zkml_proto::stark`.
pub mod stark;
pub mod sumcheck;
pub mod sumcheck_ext;
/// **THE SCAN SUBSTRATE AND THE BOUNDARY GATES.** Test-only: `zkml-proto`'s
/// `[dev-dependencies]` turns `test-support` on, so the prover's censuses share
/// this one manifest-derived enumeration of the workspace instead of keeping a
/// second, drifting copy of it. See the module docs for the defect class.
#[cfg(any(test, feature = "test-support"))]
pub mod tcb_scan;
pub mod transcript;
pub mod wide_exp;
pub mod wide;

/// CPU AdamW components, grouped by optimizer.
pub mod adamw;

// Keep the existing crate-root imports available to callers.
pub use adamw::{
    adamw_logup_gkr,
    adamw_gkr_masking,
    adamw_pcs_wire,
    adamw_ssa_gkr,
    adamw_ssa_handoff,
    adamw_wire_logup,
    adamw_ssa_layout,
    adamw_ssa,
    adamw_ssa_sha256,
    adamw_ssa_sqrt,
    adamw_native_sumcheck,
    adamw_native_private_pcs,
    adamw_native_soundness,
    adamw_native_gradient,
    adamw_gkr_encoding,
};

/// Private training components, sharing the native masked proof backend.
pub mod private_training;
