//! **Separate-author verifier of the C2' opening (spec v1.3.4, modes 0, 1,
//! 3, 7).**
//!
//! Written from `RPCS/verifier_spec_v0.md`, spec v1.3.4 (2.2, 10.5-10.7,
//! 10.21) and the hiding texts `RPCS/hiding_pads_v1.txt` 1 and
//! `RPCS/note_h1_rpcsv.txt` only; it shares no code with the C2' prover
//! module. It checks one batched
//! opening of `K` interleaved Reed-Solomon commitments from its wire bytes:
//! the claim reduction, the row values, round 0 with the POWERS generator,
//! the WHIR tail rounds on `2^fold`-interleaved oracles, the final message.
//!
//! * Own field code ([`gf`]); the transcript is the caller's
//!   [`FsChain`](super::fs::FsChain) (spec 2.2).
//! * WHIR order: the root of `g_1` is absorbed before the first round-0
//!   query, and the root of `g_(i+1)` before the queries on `g_i`.
//! * Each refusal names its check ([`Site`]).
//! * The auditor holds the field, regime, `Params`, mode and shapes
//!   ([`Statement`]); [`verify`] accepts only a settled statement. GF(p^2),
//!   any regime but Unique, and oracle ids outside {1, 2, 3} (4 under H1)
//!   are refused before any transcript event.
//! * Hiding modes H1-K3 (T1 mode 3, in force) and H1-K3E (mode 7: 2 mask
//!   rows of GF(p^3) cells, 48 B mask leaf bodies, pads `P = 512`): the ZK
//!   mask is oracle 4; the verifier builds its 3 claims at `X`, `X^2`,
//!   `X + X^2` with the values of wire item 0; pads are never claimed (input
//!   check). At the settled `Params` a hiding opening under the `K = 1`
//!   fallback, or with `ell_max` below its floor or above 25, is refused
//!   before any event.

pub mod gf;
pub mod merkle;
pub mod v4;
pub mod verify;

#[cfg(test)]
pub(crate) mod prover;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod tests_v4;
#[cfg(test)]
mod tests_head;

pub use v4::{
    check_end, check_layer_v4, defer_payload, pe_mode7_ok, pe_registered, pe_shapes, NAME_PE_MODE7, prefix_len, verify_end, verify_group_end,
    verify_layer_v4, verify_layer_v4_lin, verify_prefix, C2pSchedule, DeferRecord, EndStatement, OpenLedger,
};
pub use verify::{verify, Claim, Commitment, LinClaim, LinTerm, Params, Refusal, Regime, Shape, Site, Statement};
