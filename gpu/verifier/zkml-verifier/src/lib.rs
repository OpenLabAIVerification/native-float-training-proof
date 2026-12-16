//! **The auditor-side boundary.**
//!
//! Most soundness defects found in this repo reduce to one sentence: *the
//! verifier read a value from the prover instead of deriving it from the proof.*
//! Prover-supplied exp tables, a prover-chosen Ligero query count, prover-declared
//! exponents, a whole-step verifier that draws its weight-opening points from a
//! local RNG — all the same shape. They were found by SAMPLING (red-team), one at
//! a time, and each time the fix was local.
//!
//! This crate makes the class structurally impossible for the paths that cross
//! it, and the mechanism is the **compile graph**, not a convention:
//!
//! ```text
//!     zkml-proto  ---depends on--->  zkml-verifier
//!     (prover)                       (this crate)
//! ```
//!
//! The arrow only points one way. `zkml-verifier` has an EMPTY `[dependencies]`
//! table (checked by an executable gate, see
//! `zkml_proto::verifier_boundary::tests::boundary_crate_has_no_dependencies`),
//! so it cannot name `GpuPipeline`, `DeviceResident`, `LigeroProverState`,
//! `LayerCapture`, `MlpHalfWitness`, or any other prover type — not because a
//! reviewer would object, but because those identifiers do not exist here.
//!
//! # What a statement type in this crate guarantees
//!
//! A `Statement` defined here is built out of `u32` / `u64` / `u128` / `usize` /
//! `[u8; 32]` / `Vec` only. It therefore:
//!
//! * **cannot hold a handle.** No device pointer, no `LigeroProverState`, no
//!   borrow into a witness arena, no closure. A `&dyn Fn(B) -> B` "public spec"
//!   parameter — of which the resident inference verifier has one per layer — has
//!   no representation here at all, so it must be replaced by the public DATA the
//!   closure is built from.
//! * **is inspectable.** Every value a verifier is entitled to see is enumerated
//!   in one struct, in one file, so "what does the verifier trust?" is answered by
//!   reading a type instead of by chasing field accesses through a witness struct.
//! * **is a wire shape** — and, since 2026-08-04, an actual wire: see [`wire`]
//!   and `SoundInferenceStatement::to_bytes`.
//!
//! # What it does NOT yet guarantee
//!
//! Stated plainly, because an over-claimed boundary is worse than none:
//!
//! 1. ~~**The boundary is TYPE-level, not BYTE-level.**~~ **CLOSED 2026-08-04.**
//!    [`wire`] is a dependency-free codec living here, `SoundInferenceStatement`
//!    round-trips through it bit-exactly, and `zkml_proto::proof_wire` encodes the
//!    proof over the same primitives. `zkml_proto`'s `zkml_prove_to_file` /
//!    `zkml_verify_file` binaries prove and verify in SEPARATE PROCESSES sharing
//!    only a file. Note what this did NOT cost: the codec is hand-written `std`
//!    precisely so that `[dependencies]` stays empty and
//!    `boundary_crate_has_no_dependencies` stays green.
//! 2. **The checking code still lives prover-side, and it is NOT coming here.**
//!    This crate owns the STATEMENT, not the reduction — and it cannot own the
//!    reduction without destroying the property above. `Goldilocks` is
//!    `Fp64<MontBackend<GoldilocksConfig, 1>>` and the transcript is SHA-256 /
//!    Keccak, so hosting the reduction means `ark-ff` + `sha2` + `sha3` + `rayon`
//!    in the table above, and `boundary_crate_has_no_dependencies` goes red. The
//!    reduction's home is `zkml-reduction`: a THIRD crate that depends on this one
//!    and that `zkml-proto` depends on in turn. Same arrow, one level up, so "the
//!    auditor cannot name a prover type" stays a compile error there too — pinned
//!    by `verifier_boundary::tests::the_reduction_crate_cannot_reach_the_prover`
//!    and `::the_reduction_crate_names_no_prover_type`. See `TCB_SPLIT_MAP.md`:
//!    §2 for why two crates, §3–§5 for the item-by-item map and what has landed.
//! 3. **A value being IN the statement does not make it PUBLIC.** Some entries
//!    below are marked `(X)` in the inventory: prover-chosen data the verifier
//!    consumes as truth. Moving such a value from a witness struct into a
//!    "statement" struct and calling it public is exactly how `LayerLeafFracs`
//!    became bound-but-not-proven. Every such field carries a doc comment saying
//!    so, and `archive:verifier-boundary` ranks them.
//! 4. **A statement is only ABOUT a model if the auditor says which model.**
//!    Nothing in a `(statement, proof)` pair names a checkpoint: the roots, the
//!    dims, the RoPE config and the leaf exponents all arrive in the same
//!    prover-written file. [`expectation`] is the auditor's side of that — a file
//!    it holds independently, checked before any arithmetic runs — and
//!    `zkml_verify_file` refuses to render a bound verdict without one.
//!
//! # Derive, do not declare
//!
//! Where the verifier can RECOMPUTE a value from a smaller public seed, the
//! statement carries the seed and not the value. That is why
//! [`sound_inference::LayerStatement`] has no `mask`, no `c_scale`, no
//! `rope_c`/`rope_s` and no wide-exp tables: all five are pure functions of the
//! dims and the RoPE config, the prover-side verifier already recomputes them
//! (`resident::attn::sound::public_params_match_specs`,
//! `resident::model::sound::validate_exponent_rows`'s RoPE rows), and carrying them
//! would give a forgery something to aim at.

#![forbid(unsafe_code)]

pub mod expectation;
pub mod fasr_next;
pub mod profile;
pub mod sound_inference;
pub mod statement_v13;
pub mod statement_v14;
pub mod train_step;
pub mod wire;

/// A Goldilocks base-field element in canonical `u64` form.
///
/// The boundary speaks integers, not field types: `Goldilocks` is an arkworks
/// Montgomery type living in the prover crate, and naming it here would be the
/// dependency this crate exists to refuse.
pub type Fe = u64;

/// A `GF(p^2)` element as `(c0, c1)` in canonical `u64` form.
#[cfg(not(feature = "field_k3"))]
pub type Fe2 = [u64; 2];
/// The challenge-field element of a `field_k3` build: `(c0, c1, c2)`, GF(p^3).
#[cfg(feature = "field_k3")]
pub type Fe2 = [u64; 3];

/// A Merkle root — the entirety of a Ligero commitment (`hash_pcs::
/// LigeroCommitment` is a newtype over exactly this).
pub type Root = [u8; 32];
