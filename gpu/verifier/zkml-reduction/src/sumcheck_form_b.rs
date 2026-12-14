//! Round form (b) of the port sum-checks at statement version 4 (spec 11.9b (b)).
//!
//! The prover writes `s(0), s(2)` (degree 2) or `s(0), s(2), s(3)` (degree 3);
//! `s(1) = claim - s(0)` is never sent. The transcript absorbs the written
//! values only. Versions 2 and 3 absorb every value, as before.

use crate::goldilocks::Ext as E;
use crate::transcript::Transcript;

/// Is round form (b) in force: the adopted statement version is 4 or more.
pub fn on() -> bool {
    zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= zkml_verifier::fasr_next::STMT_V4
}

/// The values written for a degree-2 round message.
pub fn written3(rp: &[E; 3], form_b: bool) -> Vec<E> {
    if form_b { vec![rp[0], rp[2]] } else { rp.to_vec() }
}

/// The values written for a degree-3 round message.
pub fn written4(rp: &[E; 4], form_b: bool) -> Vec<E> {
    if form_b { vec![rp[0], rp[2], rp[3]] } else { rp.to_vec() }
}

/// Absorb a degree-2 round message as written at the adopted version.
pub fn absorb_round3(t: &mut Transcript, rp: &[E; 3]) {
    if on() { t.absorb_ext_slice(&[rp[0], rp[2]]) } else { t.absorb_ext_slice(rp) }
}

/// Absorb a degree-3 round message as written at the adopted version.
pub fn absorb_round4(t: &mut Transcript, rp: &[E; 4]) {
    if on() { t.absorb_ext_slice(&[rp[0], rp[2], rp[3]]) } else { t.absorb_ext_slice(rp) }
}
