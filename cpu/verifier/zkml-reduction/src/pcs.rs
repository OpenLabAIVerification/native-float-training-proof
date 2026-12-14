//! **The one item of `pcs` that belongs in the auditor's TCB: its error type.**
//!
//! `zkml_proto::pcs` is the Pedersen/BN254 commitment scheme. It is generic over
//! `ark_ec::CurveGroup` and its `setup` draws generators from an `ark_std` RNG,
//! so moving `MatrixCommitment`, `PcsParams` or `verify` here would put `ark-ec`
//! and `ark-std` on the auditor's dependency allowlist — for a family that
//! `DEAD_CODE_CENSUS.md` records as PRODUCTION-DEAD (the STARK bet replaced it
//! with `hash_pcs`, which is already here). That is a strictly worse TCB, so it
//! is refused; see `TCB_SPLIT_MAP.md` §5.2 step 2b.
//!
//! What DOES have to cross is [`PcsError`], and only because of TYPE CLOSURE:
//! `hadamard::HadamardError` wraps it in three variants, so `verify_chained` and
//! `verify_chained_ext` — which cannot produce any of those three — still cannot
//! move until the enum's transitive closure has. The enum is two fieldless
//! variants and pulls in nothing.
//!
//! Splitting `HadamardError` instead would have been the alternative, and it was
//! rejected: it changes a public error taxonomy that the BN254-era `verify`
//! still returns, and a refactor that changes behaviour is a bug.

/// Why a Pedersen opening failed. Re-exported by `zkml_proto::pcs`, which is
/// where every one of these is constructed.
#[derive(Debug, PartialEq, Eq)]
pub enum PcsError {
    CommitmentMismatch,
    EvalMismatch,
}
