//! Public statements and wire encodings for CPU training verification.
//!
//! The statement crate has an empty dependency table and represents public
//! data with integers, byte arrays, and vectors. The separate reduction crate
//! verifies the proof using these types, with no dependency on the prover.
//!
//! The former checkpoint inference statement is preserved at
//! `full_zkp_training@5a96b5bc:cpu/verifier/zkml-verifier/src/sound_inference.rs`.

#![forbid(unsafe_code)]

pub mod model_statement;
pub mod private_training;
pub mod profile;
pub mod train_step;
pub mod tiny_transformer;
pub mod wire;

/// A Goldilocks base-field element in canonical `u64` form.
///
/// The boundary speaks integers, not field types: `Goldilocks` is an arkworks
/// Montgomery type living in the prover crate, and naming it here would be the
/// dependency this crate exists to refuse.
pub type Fe = u64;

/// A `GF(p^2)` element as `(c0, c1)` in canonical `u64` form.
pub type Fe2 = [u64; 2];

/// A Merkle root — the entirety of a Ligero commitment (`hash_pcs::
/// LigeroCommitment` is a newtype over exactly this).
pub type Root = [u8; 32];
