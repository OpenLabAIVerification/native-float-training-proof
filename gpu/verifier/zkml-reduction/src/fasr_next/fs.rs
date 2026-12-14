//! The typed BLAKE3 Fiat-Shamir chain of spec v1.2.1 section 2.
//!
//! Every event is framed: `u8 kind || u8 len(tag) || tag || u64 len(payload)`,
//! so two different event sequences never hash the same byte stream.
//! A challenge in `E` is ONE squeeze: coordinate `i` comes from its own
//! 256-bit digest, reduced mod p, and one ratchet follows.

use super::field::{B, ChallengeField, canon};
use ark_ff::PrimeField;

/// A domain-separation tag. At most 255 bytes, checked at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag(&'static [u8]);

impl Tag {
    pub const fn new(b: &'static [u8]) -> Tag {
        assert!(b.len() < 256, "a tag is at most 255 bytes");
        Tag(b)
    }
    pub fn bytes(&self) -> &'static [u8] {
        self.0
    }
}

pub const KIND_ABSORB: u8 = 0xA5;
pub const KIND_SQUEEZE: u8 = 0x5A;

pub const CTX_INIT: &str = "fasr-zkml 2026-11-06 spec-v1 transcript init";
pub const CTX_ABSORB: &str = "fasr-zkml 2026-11-06 spec-v1 transcript absorb";
pub const CTX_CHALLENGE: &str = "fasr-zkml 2026-11-06 spec-v1 transcript challenge";
pub const CTX_RATCHET: &str = "fasr-zkml 2026-11-06 spec-v1 transcript ratchet";
pub const CTX_PARAMS: &str = "fasr-zkml 2026-11-06 spec-v1 parameter digest";
pub const CTX_CODE_TABLE: &str = "fasr-zkml 2026-11-06 spec-v1 code table";
pub const CTX_PUBLIC_TABLE: &str = "fasr-zkml 2026-11-06 spec-v1 public table";

pub const SPEC_MAJOR: u32 = 1;
pub const SPEC_MINOR: u32 = 2;

/// The frame header for one event.
pub fn header(kind: u8, tag: Tag, payload_len: usize) -> Vec<u8> {
    let t = tag.bytes();
    let mut h = Vec::with_capacity(2 + t.len() + 8);
    h.push(kind);
    h.push(t.len() as u8);
    h.extend_from_slice(t);
    h.extend_from_slice(&(payload_len as u64).to_le_bytes());
    h
}

/// The `FsChain` surface of spec 2.2.
pub trait FsChain {
    /// Bind `payload` under `tag`.
    fn absorb(&mut self, tag: Tag, payload: &[u8]);
    /// ONE squeeze: `k` coordinates, one ratchet.
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B>;
    /// One squeeze: `LE256 mod n`, one ratchet.
    fn index(&mut self, tag: Tag, n: u64) -> u64;
    /// The state; does not move the chain.
    fn digest(&self) -> [u8; 32];
    /// The chain state `(s, idx)` for a prover-side device twin; `None` for a
    /// chain that cannot give it (a device loop on such a chain is refused).
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        None
    }
}

/// The typed BLAKE3 chain.
#[derive(Clone, Debug)]
pub struct Blake3Chain {
    s: [u8; 32],
    idx: u64,
}

impl Blake3Chain {
    /// Init (spec 2.2): `s_0 = derive_key(init, "FASRZKML" || u32 major ||
    /// u32 minor || u64 len(label) || label || u8 hiding || u32 field_id ||
    /// param_digest)`.
    pub fn new(label: &[u8], hiding_policy: u8, field_id: u32, param_digest: &[u8; 32]) -> Self {
        Self::new_versioned(SPEC_MINOR, label, hiding_policy, field_id, param_digest)
    }

    /// [`Self::new`] with an explicit minor (KAT replays of other minors).
    pub fn with_minor(minor: u32, label: &[u8], hiding_policy: u8, field_id: u32, param_digest: &[u8; 32]) -> Self {
        Self::new_versioned(minor, label, hiding_policy, field_id, param_digest)
    }

    /// Init with `spec_minor` = the statement version (spec v1.3 S-V: 2 or 3).
    pub fn new_versioned(
        spec_minor: u32,
        label: &[u8],
        hiding_policy: u8,
        field_id: u32,
        param_digest: &[u8; 32],
    ) -> Self {
        let mut h = blake3::Hasher::new_derive_key(CTX_INIT);
        h.update(b"FASRZKML");
        h.update(&SPEC_MAJOR.to_le_bytes());
        h.update(&spec_minor.to_le_bytes());
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label);
        h.update(&[hiding_policy]);
        h.update(&field_id.to_le_bytes());
        h.update(param_digest);
        Blake3Chain {
            s: *h.finalize().as_bytes(),
            idx: 0,
        }
    }

    fn coord_digest(&self, sq_hdr: &[u8], i: u32) -> [u8; 32] {
        let mut h = ctx_hasher(&CH_H, CTX_CHALLENGE);
        h.update(&self.s);
        h.update(sq_hdr);
        h.update(&self.idx.to_le_bytes());
        h.update(&i.to_le_bytes());
        *h.finalize().as_bytes()
    }

    fn ratchet(&mut self, sq_hdr: &[u8]) {
        let mut h = ctx_hasher(&RA_H, CTX_RATCHET);
        h.update(&self.s);
        h.update(sq_hdr);
        h.update(&self.idx.to_le_bytes());
        self.s = *h.finalize().as_bytes();
        self.idx += 1;
    }
}

static CH_H: std::sync::OnceLock<(&'static str, blake3::Hasher)> = std::sync::OnceLock::new();
static RA_H: std::sync::OnceLock<(&'static str, blake3::Hasher)> = std::sync::OnceLock::new();
static AB_H: std::sync::OnceLock<(&'static str, blake3::Hasher)> = std::sync::OnceLock::new();

/// `Hasher::new_derive_key(ctx)` from a clone of the state built once. The
/// cell remembers its context and refuses another one.
fn ctx_hasher(cell: &'static std::sync::OnceLock<(&'static str, blake3::Hasher)>, ctx: &'static str) -> blake3::Hasher {
    let (c, h) = cell.get_or_init(|| (ctx, blake3::Hasher::new_derive_key(ctx)));
    assert_eq!(*c, ctx, "a context hasher cell serves one context");
    h.clone()
}

/// `LE256(d) mod p` as a base element (equals `B::from_le_bytes_mod_order`).
// 2^64 = 2^32 - 1, 2^128 = -2^32, 2^192 = 1 (mod p): |t| < 2^98 in i128.
pub fn b_from_digest(d: &[u8; 32]) -> B {
    let w = |i: usize| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().expect("8")) as i128;
    let t = w(0) + w(1) * ((1i128 << 32) - 1) - (w(2) << 32) + w(3);
    // t = q*2^64 + r: fold the high part with 2^64 = 2^32 - 1 (mod p), twice
    let fold = |x: i128| (x & 0xFFFF_FFFF_FFFF_FFFF) + (x >> 64) * ((1i128 << 32) - 1);
    let (p, mut r) = (crate::fasr_next::field::P as i128, fold(fold(t)));
    // r is in (-2^37, 2^64 + 2^37): at most 1 add and 2 subtracts of p
    if r < 0 {
        r += p;
    }
    for _ in 0..2 {
        if r >= p {
            r -= p;
        }
    }
    crate::goldilocks::from_canon(r as u64)
}

/// `LE256(d) mod n`.
pub fn le256_mod(d: &[u8; 32], n: u64) -> u64 {
    let mut r: u128 = 0;
    for &b in d.iter().rev() {
        r = ((r << 8) | b as u128) % n as u128;
    }
    r as u64
}

impl FsChain for Blake3Chain {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        let mut h = ctx_hasher(&AB_H, CTX_ABSORB);
        h.update(&self.s);
        h.update(&header(KIND_ABSORB, tag, payload.len()));
        h.update(payload);
        self.s = *h.finalize().as_bytes();
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        // Statement version 4: every challenge is GF(p^3); any other count
        // is a base-field or GF(p^2) challenge and is refused by name.
        if k != 3 && zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= super::params::STMT_V14 {
            panic!(
                "REFUSED: base-field challenge at statement version 4 (squeeze of {k} coordinates, call site tag {:?})",
                String::from_utf8_lossy(tag.bytes())
            );
        }
        let _r = crate::profile::ranged("fs.squeeze");
        let hd = header(KIND_SQUEEZE, tag, 0);
        let out = (0..k)
            .map(|i| b_from_digest(&self.coord_digest(&hd, i)))
            .collect();
        self.ratchet(&hd);
        out
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        assert!(n > 0, "index over an empty range");
        let hd = header(KIND_SQUEEZE, tag, 0);
        let j = le256_mod(&self.coord_digest(&hd, 0), n);
        self.ratchet(&hd);
        j
    }
    fn digest(&self) -> [u8; 32] {
        self.s
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        Some((self.s, self.idx))
    }
}

/// A borrowed chain is a chain (so a `&mut dyn FsChain` meets the helpers).
impl<T: FsChain + ?Sized> FsChain for &mut T {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        (**self).absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        (**self).squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        (**self).index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        (**self).digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        (**self).tx_state()
    }
}

/// The bytes of `E` elements, coordinate 0 first, canonical u64 LE.
pub fn ext_bytes<C: ChallengeField>(xs: &[C]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(xs.len() * C::DEGREE * 8);
    for x in xs {
        for c in x.coords() {
            buf.extend_from_slice(&canon(c).to_le_bytes());
        }
    }
    buf
}

/// Absorb `E` elements as one frame.
pub fn absorb_ext<C: ChallengeField, F: FsChain>(ch: &mut F, tag: Tag, xs: &[C]) {
    ch.absorb(tag, &ext_bytes(xs));
}

/// `n` challenges in `E` under one tag: `n` squeezes.
pub fn challenges<C: ChallengeField, F: FsChain>(ch: &mut F, tag: Tag, n: usize) -> Vec<C> {
    (0..n).map(|_| C::challenge(ch, tag)).collect()
}

/// One recorded event (tests only).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub kind: u8,
    pub tag: &'static [u8],
    /// Absorbed bytes, or the squeezed coordinates as LE u64.
    pub bytes: Vec<u8>,
}

/// Wraps a chain and records every event (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct RecordingChain<F: FsChain> {
    pub inner: F,
    pub events: Vec<Event>,
}

#[cfg(any(test, feature = "test-support"))]
impl<F: FsChain> RecordingChain<F> {
    pub fn new(inner: F) -> Self {
        RecordingChain {
            inner,
            events: Vec::new(),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl<F: FsChain> FsChain for RecordingChain<F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.events.push(Event {
            kind: KIND_ABSORB,
            tag: tag.bytes(),
            bytes: payload.to_vec(),
        });
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        let v = self.inner.squeeze_coords(tag, k);
        let bytes = v.iter().flat_map(|c| canon(*c).to_le_bytes()).collect();
        self.events.push(Event {
            kind: KIND_SQUEEZE,
            tag: tag.bytes(),
            bytes,
        });
        v
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        let j = self.inner.index(tag, n);
        self.events.push(Event {
            kind: KIND_SQUEEZE,
            tag: tag.bytes(),
            bytes: j.to_le_bytes().to_vec(),
        });
        j
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[should_panic(expected = "serves one context")]
    fn a_context_hasher_cell_refuses_another_context() {
        static CELL: std::sync::OnceLock<(&'static str, blake3::Hasher)> = std::sync::OnceLock::new();
        let _ = ctx_hasher(&CELL, "ctx one");
        let _ = ctx_hasher(&CELL, "ctx two");
    }

    #[test]
    fn cached_context_hashers_equal_new_derive_key() {
        for (cell, ctx) in [(&CH_H, CTX_CHALLENGE), (&RA_H, CTX_RATCHET), (&AB_H, CTX_ABSORB)] {
            for n in [0usize, 1, 31, 64, 65, 1023, 1024, 5000] {
                let m: Vec<u8> = (0..n).map(|i| (i * 31 + 7) as u8).collect();
                let (mut a, mut b) = (ctx_hasher(cell, ctx), blake3::Hasher::new_derive_key(ctx));
                a.update(&m);
                b.update(&m);
                assert_eq!(a.finalize(), b.finalize(), "{ctx} {n}");
            }
        }
    }

    #[test]
    fn b_from_digest_equals_from_le_bytes_mod_order() {
        let mut x = 0xA5A5_1234_9876_5432u64;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let p = crate::fasr_next::field::P;
        let mut ds: Vec<[u8; 32]> = vec![[0u8; 32], [0xFF; 32], [0x01; 32]];
        // limbs at the edges of p and 2^64
        for l in [0u64, 1, p - 1, p, p + 1, u64::MAX, 1 << 32, (1 << 32) - 1] {
            for pos in 0..4 {
                let mut d = [0u8; 32];
                d[8 * pos..8 * pos + 8].copy_from_slice(&l.to_le_bytes());
                ds.push(d);
                let mut d = [0xFFu8; 32];
                d[8 * pos..8 * pos + 8].copy_from_slice(&l.to_le_bytes());
                ds.push(d);
            }
        }
        for _ in 0..200_000 {
            let mut d = [0u8; 32];
            for c in d.chunks_mut(8) {
                c.copy_from_slice(&r().to_le_bytes());
            }
            ds.push(d);
        }
        for d in ds {
            assert_eq!(b_from_digest(&d), B::from_le_bytes_mod_order(&d), "{d:?}");
        }
    }

    use super::*;
    use crate::fasr_next::tags;
    use crate::goldilocks::Goldilocks2;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn chain() -> Blake3Chain {
        Blake3Chain::new(b"test", 0, 0x474C0207, &[0u8; 32])
    }

    #[test]
    fn frame_headers_match_the_worked_examples() {
        // Spec 9.6 "Frames".
        assert_eq!(
            hex(&header(KIND_ABSORB, tags::CAST_PARAMS, 14)),
            "a50b636173742f706172616d730e00000000000000"
        );
        assert_eq!(
            hex(&header(KIND_SQUEEZE, tags::RG_MU, 0)),
            "5a0572672f6d750000000000000000"
        );
        assert_eq!(
            hex(&header(KIND_ABSORB, tags::SC_SLOT_VALS, 64)),
            "a50c73632f736c6f745f76616c734000000000000000"
        );
    }

    #[test]
    fn framing_separates_split_and_joined_absorbs() {
        let t1 = Tag::new(b"t1");
        let mut a = chain();
        a.absorb(t1, b"ab");
        let mut b = chain();
        b.absorb(t1, b"a");
        b.absorb(t1, b"b");
        assert_ne!(a.digest(), b.digest());
        let mut c = chain();
        c.absorb(Tag::new(b"t2"), b"ab");
        assert_ne!(a.digest(), c.digest(), "the tag is bound");
    }

    #[test]
    fn the_init_binds_every_field() {
        let base = chain().digest();
        assert_ne!(
            Blake3Chain::new(b"tesu", 0, 0x474C0207, &[0; 32]).digest(),
            base
        );
        assert_ne!(
            Blake3Chain::new(b"test", 1, 0x474C0207, &[0; 32]).digest(),
            base
        );
        assert_ne!(
            Blake3Chain::new(b"test", 0, 0x474C0307, &[0; 32]).digest(),
            base
        );
        assert_ne!(
            Blake3Chain::new(b"test", 0, 0x474C0207, &[1; 32]).digest(),
            base
        );
    }

    #[test]
    fn a_challenge_is_one_squeeze_with_one_coordinate_digest_each() {
        let tag = tags::SC_CH;
        let mut a = chain();
        let x: Goldilocks2 = Goldilocks2::challenge(&mut a, tag);
        // Recompute from the spec text with the raw hash API.
        let c = chain();
        let hd = header(KIND_SQUEEZE, tag, 0);
        let mut want = Vec::new();
        for i in 0..2u32 {
            let mut km = c.s.to_vec();
            km.extend_from_slice(&hd);
            km.extend_from_slice(&0u64.to_le_bytes());
            km.extend_from_slice(&i.to_le_bytes());
            want.push(B::from_le_bytes_mod_order(&blake3::derive_key(
                CTX_CHALLENGE,
                &km,
            )));
        }
        assert_eq!(x.coords(), want);
        let mut km = c.s.to_vec();
        km.extend_from_slice(&hd);
        km.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            a.digest(),
            blake3::derive_key(CTX_RATCHET, &km),
            "one ratchet"
        );
        assert_eq!(a.idx, 1);
        let y: Goldilocks2 = Goldilocks2::challenge(&mut a, tag);
        assert_ne!(x, y);
    }

    #[test]
    fn index_reduces_the_full_digest() {
        let d = [0xffu8; 32];
        // (2^256 - 1) mod 7 = 1, since 2^3 = 1 mod 7 and 256 = 3*85 + 1.
        assert_eq!(le256_mod(&d, 7), 1);
        let mut a = chain();
        assert!(a.index(tags::LIGERO_QUERY, 342) < 342);
    }
}
