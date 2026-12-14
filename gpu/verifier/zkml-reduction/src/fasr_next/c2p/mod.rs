//! **C2' CPU reference v0** (B5 lane RPCS): the interleaved RS commit and the
//! WHIR-family opening of the Sprint 2 prover, at the settled point of
//! `INT/c2p_params.md` (m = 64, k0 = 6, rate 1/4 then 1/8, k = 4, UD).
//!
//! * [`gl`]: canonical `u64` Goldilocks, the root and domain rules, the NTT.
//! * GF(p^3) is the crate's `field::gl3::Gl3` (X^3 - 7); `gl3` checks it.
//! * [`merkle`]: salts from the per-proof seed, salted leaves, fixed-depth
//!   BLAKE3 trees with a path-length check.
//! * [`params`]: the UD query rule, the schedule, the 2^32 refusal.
//! * [`pcs`]: commit, the multi-point batched opening, the self-check verifier.
//!
//! Hiding-on mode H1-K3 (`RPCS/hiding_pads_v1.txt`): data-row pads and a ZK
//! mask commitment with 3 claims from the per-proof seed (`pcs` module doc).
//! H1-K3E (mode 7, the final edition; spec v1.3.3 10.21): 512 pads per row
//! and a mask of 2 GF(p^3) rows. The hiding mode in force stays H1-K3.
//! Not here: PoW (none by design), a wire parser, GPU twins.
//! Soundness rests on WHIR Thm 5.2 with Cor. 4.11 for powers; the proof read
//! and the (1 - a, a) fold lemma are open duties (PCS skill 4.5).

pub mod gl;
#[cfg(test)]
mod gl3;
#[cfg(test)]
mod kat;
pub mod defer;
pub mod merkle;
pub mod msc;
pub mod oend;
pub mod params;
pub mod pcs;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_defer;
#[cfg(test)]
mod tests_h1;
#[cfg(test)]
mod tests_h1k3;
#[cfg(test)]
mod tests_h1k3e;
#[cfg(test)]
mod tests_kat14;
#[cfg(test)]
mod tests_kat144;
#[cfg(test)]
mod tests_msc;
#[cfg(test)]
mod tests_oend;
