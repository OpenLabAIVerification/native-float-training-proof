//! An [`FsChain`] view of the port transcript `t` (spec v1.4.7 E-11): the
//! MSC events of the port weight sum-checks run on `t`, framed by the 2.2
//! header. The prover (ZK7) and the verifier (D2's `msc::verify_instance`)
//! use this one view.
//!
//! * `absorb(tag, payload)`: ONE `absorb_bytes` of `header ++ payload`.
//! * `squeeze_coords(tag, k)`: ONE `absorb_bytes` of the header `(0x5A, tag,
//!   0)`, then exactly `t.squeeze_coords::<B>(k)` (k = 3 at GF(p^3)): with `s`
//!   the SHA-256 state digest, coordinate `i` is `LE256(SHA-256(
//!   "zkml.squeeze-coords.v1" ++ s ++ u32 LE i)) mod p`, then ONE ratchet,
//!   `t.state.update(s)`. The header is absorbed before `s` is read, so the
//!   challenge depends on the tag.
//! * `index(tag, n)`: the same header, then `s = t.digest()`, one ratchet
//!   (`absorb_bytes(s)`), and `LE256(s) mod n`.
//! * Every frame is `kind u8 ++ u8 len(tag) ++ tag ++ u64 LE payload_len ++
//!   payload`. A stream of TView frames ALONE parses uniquely (each frame
//!   gives its own length), so 2 different frame sequences give different
//!   byte streams.
//! * Legacy port events on `t` (BR14's raw 53-byte record, SB14, MR14, the
//!   `SYNC` and chain-digest absorbs, the port's own sum-check absorbs) are
//!   NOT framed: a legacy `absorb_bytes` whose bytes equal a frame image gives
//!   the same state as that frame. A mixed stream is therefore injective only
//!   because the verifier's schedule fixes the length and the position of
//!   every legacy absorb (tested by `v4_legacy_absorbs_on_t_have_schedule_
//!   fixed_lengths` in `skel/v4v/tests.rs`: 53 B, 53 B, the statement's SB14
//!   block, `SYNC` and 32 B); a legacy absorb of a length the schedule does
//!   not fix must not be added to the version-4 port transcript.
//! * `tx_state()` is `None`: no device transcript loop on this view.

use super::field::B;
use super::fs::{KIND_ABSORB, KIND_SQUEEZE, FsChain, Tag, header, le256_mod};
use crate::transcript::Transcript;

pub struct TView<'a> {
    t: &'a mut Transcript,
}

impl<'a> TView<'a> {
    pub fn new(t: &'a mut Transcript) -> Self {
        TView { t }
    }
}

impl FsChain for TView<'_> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        let mut b = header(KIND_ABSORB, tag, payload.len());
        b.extend_from_slice(payload);
        self.t.absorb_bytes(&b);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.t.absorb_bytes(&header(KIND_SQUEEZE, tag, 0));
        self.t.squeeze_coords::<B>(k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        assert!(n > 0, "index over an empty range");
        self.t.absorb_bytes(&header(KIND_SQUEEZE, tag, 0));
        let s = self.t.digest();
        self.t.absorb_bytes(&s);
        le256_mod(&s, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.t.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        None
    }
}

#[cfg(test)]
mod tests;
