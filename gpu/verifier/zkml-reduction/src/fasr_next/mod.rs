//! **Sprint 2 verifier parts: exact cast, form-H requant and LogUp*
//! wide-exp (spec v1.2.1).**
//!
//! Verifier and malicious-prover harness. Status: the layer slice (prologue
//! range trees, cast body C0-C7, exp body E1-E6, requant body Q0-Q5,
//! epilogue X0-X7 and the range table) runs end to end against an oracle
//! PCS in tests; no Ligero yet.
//!
//! * Statement types live in `zkml_verifier::fasr_next` (no dependency).
//! * Transcript: the typed BLAKE3 chain of spec section 2 ([`fs`]).
//! * Generic over the challenge field ([`field::ChallengeField`]).
//! * Every `pub fn` that takes a proof screens its lengths before the first
//!   index; the verifier never opens a commitment itself but calls a
//!   [`cast_exact::Pcs`] at each opening.
//! * [`site::Site`] names every check; tests disable one or read which
//!   refused.

pub mod c2p;
pub mod c2p_verify;
pub mod b1;
#[cfg(feature = "field_k3")]
pub mod b1_k17;
#[cfg(feature = "field_k3")]
pub mod block_rne_norm;
pub mod cast_exact;
pub mod cast_table;
pub mod exp;
pub mod field;
pub mod fs;
#[cfg(test)]
mod fs_tx_kat;
#[cfg(test)]
mod fs_txext_kat;
pub mod ft;
pub mod ft_stack;
#[cfg(any(test, feature = "test-support"))]
pub mod harness;
pub mod mlph;
pub mod msc;
#[cfg(feature = "field_k3")]
pub mod nonneg_div;
pub mod order;
pub mod params;
#[cfg(any(test, feature = "test-support"))]
pub mod parse_map;
pub mod range;
pub mod requant;
pub mod sha_state;
pub mod silu;
pub mod site;
pub mod sumcheck;
pub mod tags;
pub mod tview;
pub mod v4cast;
