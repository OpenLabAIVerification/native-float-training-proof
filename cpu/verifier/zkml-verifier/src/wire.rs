//! Shared byte encoding for CPU training statements and proofs.
//!
//! `Reader` advances only after checking that the requested bytes are
//! available. Length-prefixed vectors are bounded by the remaining input,
//! and each element decoder remains responsible for stronger bounds and
//! canonicality checks such as rejecting noncanonical field limbs.
//!
//! Training formats supply their own framing and version checks. The retired
//! inference envelope and its version history are preserved at
//! `full_zkp_training@5a96b5bc:cpu/verifier/zkml-verifier/src/wire.rs`.

use core::fmt;

/// Every way a byte string can fail to be a value of the requested type.
///
/// Deliberately an enum and not a string: the tamper gates assert on the VARIANT,
/// so "rejected for the right reason" is checkable and a decoder that starts
/// returning `Truncated` where it used to return `NonCanonical` is visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// Fewer bytes remain than the type needs.
    Truncated,
    /// A length prefix claims more elements than the remaining bytes could hold.
    /// The OOM guard: see the module docs.
    BadLength,
    /// A discriminant byte (`Option` tag, enum tag) is not a value the type uses.
    BadTag,
    /// A field limb is not the canonical representative (`>= p`), a `bool` byte is
    /// not 0 or 1, or a bounded integer is out of range.
    NonCanonical,
    /// The buffer decoded successfully but bytes remain. A proof with a payload
    /// stapled to the end is not the proof it decodes to.
    TrailingBytes,
    /// The framing magic or version does not match.
    BadFraming,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            WireError::Truncated => "truncated input",
            WireError::BadLength => "length prefix exceeds the remaining bytes",
            WireError::BadTag => "unknown discriminant",
            WireError::NonCanonical => "non-canonical encoding",
            WireError::TrailingBytes => "trailing bytes after a complete value",
            WireError::BadFraming => "bad magic or version",
        };
        f.write_str(s)
    }
}

impl std::error::Error for WireError {}

/// A bounds-checked cursor over a byte slice. The only way to read.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// The ONLY primitive that advances the cursor. Everything else goes through
    /// it, so "can this decoder read out of bounds?" is answered by reading one
    /// function.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        if n > self.remaining() {
            return Err(WireError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            // A `bool` whose byte is 2 is not a `bool`. Accepting it would make
            // the encoding non-injective, so a "bit-exact round trip" gate could
            // pass while two byte strings meant the same proof.
            _ => Err(WireError::NonCanonical),
        }
    }

    pub fn u32(&mut self) -> Result<u32, WireError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self) -> Result<u64, WireError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub fn i64(&mut self) -> Result<i64, WireError> {
        Ok(self.u64()? as i64)
    }

    /// A LEB128 varint, **refusing every non-minimal encoding**.
    ///
    /// The reveal layer ships hundreds of millions of small integers — an
    /// exponent digit is 8 bits wide and a revealed magnitude was measured at
    /// under 2^29 — and a fixed `u64` slot spends 8 bytes on each of them. A
    /// varint spends as many bytes as the value needs.
    ///
    /// Minimality is not an optimisation here, it is the injectivity of the
    /// format. LEB128 admits arbitrarily many trailing `0x80` bytes for the same
    /// value, so a permissive decoder would let one proof be written as
    /// unboundedly many distinct byte strings — exactly the malleability
    /// [`Reader::bool`] and `get_b` already refuse, and it would make every
    /// bit-exact round-trip gate in this repo vacuous. Two rules enforce it: a
    /// multi-byte encoding may not end in a zero payload group, and no group may
    /// carry a bit past position 63.
    pub fn varint(&mut self) -> Result<u64, WireError> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.u8()?;
            let payload = u64::from(b & 0x7f);
            // Past 63 bits there is nowhere for the value to go, and at exactly
            // 63 only one bit remains — anything else would silently wrap.
            if shift >= 64 || (shift == 63 && payload > 1) {
                return Err(WireError::NonCanonical);
            }
            out |= payload << shift;
            if b & 0x80 == 0 {
                if shift > 0 && payload == 0 {
                    return Err(WireError::NonCanonical);
                }
                return Ok(out);
            }
            shift += 7;
        }
    }

    /// `n` packed bits, LSB-first within each byte, as written by
    /// [`put_bits`]. The unused high bits of the final byte MUST be zero, for
    /// the same injectivity reason [`Reader::varint`] refuses a non-minimal
    /// encoding: otherwise 2^k byte strings would decode to one bit vector.
    pub fn bits(&mut self, n: usize) -> Result<Vec<bool>, WireError> {
        let bytes = self.take(n.div_ceil(8))?.to_vec();
        if let Some(&last) = bytes.last() {
            let used = n % 8;
            if used != 0 && (last >> used) != 0 {
                return Err(WireError::NonCanonical);
            }
        }
        Ok((0..n).map(|i| bytes[i / 8] >> (i % 8) & 1 == 1).collect())
    }

    pub fn u128(&mut self) -> Result<u128, WireError> {
        let b = self.take(16)?;
        let mut a = [0u8; 16];
        a.copy_from_slice(b);
        Ok(u128::from_le_bytes(a))
    }

    /// `f64` travels as its IEEE-754 bit pattern, so the round trip is bit-exact
    /// for every value including `-0.0` and the NaN payloads (`to_bits`/
    /// `from_bits`, never a decimal formatting round trip).
    pub fn f64(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A `usize` on the wire is a `u64`. A value that does not fit the running
    /// platform's `usize` is refused rather than truncated.
    pub fn usize(&mut self) -> Result<usize, WireError> {
        usize::try_from(self.u64()?).map_err(|_| WireError::BadLength)
    }

    pub fn arr32(&mut self) -> Result<[u8; 32], WireError> {
        let b = self.take(32)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(a)
    }

    /// **THE OOM GUARD.** Reads a length prefix and refuses any value larger than
    /// the bytes that remain.
    ///
    /// Sound because every element of every encodable type occupies at least one
    /// byte, so a sequence of `n` elements needs at least `n` bytes. A forged
    /// `u64::MAX` prefix therefore costs one comparison, not an allocation — the
    /// difference between a clean rejection and the process dying.
    pub fn read_len(&mut self) -> Result<usize, WireError> {
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| WireError::BadLength)?;
        if n > self.remaining() {
            return Err(WireError::BadLength);
        }
        Ok(n)
    }

    /// A length-prefixed byte string.
    pub fn bytes(&mut self) -> Result<Vec<u8>, WireError> {
        let n = self.read_len()?;
        Ok(self.take(n)?.to_vec())
    }

    /// A length-prefixed sequence, each element decoded by `f`.
    pub fn vec<T, F>(&mut self, mut f: F) -> Result<Vec<T>, WireError>
    where
        F: FnMut(&mut Reader<'a>) -> Result<T, WireError>,
    {
        let n = self.read_len()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    /// An `Option`, tagged `0` / `1`.
    pub fn opt<T, F>(&mut self, f: F) -> Result<Option<T>, WireError>
    where
        F: FnOnce(&mut Reader<'a>) -> Result<T, WireError>,
    {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            _ => Err(WireError::BadTag),
        }
    }

    /// Assert the value consumed the whole buffer.
    pub fn finish(&self) -> Result<(), WireError> {
        if self.is_empty() { Ok(()) } else { Err(WireError::TrailingBytes) }
    }
}

// ---------------------------------------------------------------------------
// writing — free functions over a `Vec<u8>`, mirroring `Reader` one for one
// ---------------------------------------------------------------------------

pub fn put_u8(w: &mut Vec<u8>, v: u8) {
    w.push(v);
}
pub fn put_bool(w: &mut Vec<u8>, v: bool) {
    w.push(v as u8);
}
pub fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_i64(w: &mut Vec<u8>, v: i64) {
    w.extend_from_slice(&(v as u64).to_le_bytes());
}
pub fn put_u128(w: &mut Vec<u8>, v: u128) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_f64(w: &mut Vec<u8>, v: f64) {
    put_u64(w, v.to_bits());
}
pub fn put_usize(w: &mut Vec<u8>, v: usize) {
    put_u64(w, v as u64);
}
/// Minimal LEB128. The decoder ([`Reader::varint`]) refuses anything else, so
/// this is the only encoding of `v` that will ever be accepted.
pub fn put_varint(w: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            w.push(b);
            return;
        }
        w.push(b | 0x80);
    }
}
/// Bits packed LSB-first, eight to a byte, high bits of the final byte zeroed.
/// The length is NOT written — the caller already knows it, and writing it twice
/// is how a length and its payload get to disagree.
pub fn put_bits(w: &mut Vec<u8>, v: &[bool]) {
    let mut byte = 0u8;
    for (i, &b) in v.iter().enumerate() {
        byte |= (b as u8) << (i % 8);
        if i % 8 == 7 {
            w.push(byte);
            byte = 0;
        }
    }
    if v.len() % 8 != 0 {
        w.push(byte);
    }
}
pub fn put_arr32(w: &mut Vec<u8>, v: &[u8; 32]) {
    w.extend_from_slice(v);
}
pub fn put_len(w: &mut Vec<u8>, n: usize) {
    put_u64(w, n as u64);
}
pub fn put_bytes(w: &mut Vec<u8>, v: &[u8]) {
    put_len(w, v.len());
    w.extend_from_slice(v);
}
pub fn put_vec<T, F: FnMut(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &[T], mut f: F) {
    put_len(w, v.len());
    for x in v {
        f(w, x);
    }
}
pub fn put_opt<T, F: FnOnce(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &Option<T>, f: F) {
    match v {
        None => w.push(0),
        Some(x) => {
            w.push(1);
            f(w, x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_round_trip_bit_exactly() {
        let mut w = Vec::new();
        put_bool(&mut w, true);
        put_u32(&mut w, 0xdead_beef);
        put_u64(&mut w, u64::MAX);
        put_i64(&mut w, -7);
        put_u128(&mut w, u128::MAX - 3);
        put_f64(&mut w, -0.0);
        put_f64(&mut w, core::f64::consts::PI);
        put_arr32(&mut w, &[7u8; 32]);
        put_bytes(&mut w, b"hello");
        let mut r = Reader::new(&w);
        assert!(r.bool().unwrap());
        assert_eq!(r.u32().unwrap(), 0xdead_beef);
        assert_eq!(r.u64().unwrap(), u64::MAX);
        assert_eq!(r.i64().unwrap(), -7);
        assert_eq!(r.u128().unwrap(), u128::MAX - 3);
        // `-0.0 == 0.0` in IEEE comparison, so assert on the BITS: this is what
        // "bit-exact" has to mean for a float.
        assert_eq!(r.f64().unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(r.f64().unwrap(), core::f64::consts::PI);
        assert_eq!(r.arr32().unwrap(), [7u8; 32]);
        assert_eq!(r.bytes().unwrap(), b"hello");
        assert_eq!(r.finish(), Ok(()));
    }

    /// THE OOM GUARD, executed. An 8-byte buffer whose length prefix claims
    /// `u64::MAX` elements must cost one comparison, not 2^64 allocations.
    #[test]
    fn a_forged_length_prefix_is_rejected_not_allocated() {
        let mut w = Vec::new();
        put_u64(&mut w, u64::MAX);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));

        // …and the merely-optimistic case: 4 elements claimed, 3 bytes left.
        let mut w = Vec::new();
        put_len(&mut w, 4);
        w.extend_from_slice(&[1, 2, 3]);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));
    }

    #[test]
    fn truncation_at_every_position_is_an_error_and_never_a_panic() {
        let mut w = Vec::new();
        put_bytes(&mut w, b"abcdefgh");
        put_u64(&mut w, 42);
        for cut in 0..w.len() {
            let mut r = Reader::new(&w[..cut]);
            // Whatever it returns, it must RETURN. The gate is that this loop
            // completes; a panic here is the defect class this module exists for.
            let _ = r.bytes().and_then(|_| r.u64());
        }
    }

    #[test]
    fn a_non_binary_bool_byte_is_refused() {
        let w = vec![2u8];
        assert_eq!(Reader::new(&w).bool(), Err(WireError::NonCanonical));
    }

    #[test]
    fn an_unknown_option_tag_is_refused() {
        let w = vec![9u8];
        assert_eq!(Reader::new(&w).opt(|r| r.u32()), Err(WireError::BadTag));
    }

    #[test]
    fn trailing_bytes_are_refused() {
        let mut w = Vec::new();
        put_u32(&mut w, 1);
        w.push(0);
        let mut r = Reader::new(&w);
        assert_eq!(r.u32(), Ok(1));
        assert_eq!(r.finish(), Err(WireError::TrailingBytes));
    }

    /// **RED TEAM ROUND 9 — the varint codec is injective, by EXHAUSTION.**
    ///
    /// `the_packed_codec_admits_exactly_one_encoding_of_each_value` drives four
    /// hand-picked non-minimal encodings. That pins the cases someone thought
    /// of. This enumerates EVERY byte string of length 1 and 2 and a random
    /// sample of longer ones, and asserts the round-trip law that injectivity
    /// actually is: a string that decodes must re-encode to itself, and the
    /// decode must have consumed the whole string.
    #[test]
    fn every_short_byte_string_that_decodes_as_a_varint_re_encodes_to_itself() {
        let mut check = |bytes: &[u8]| {
            let mut r = Reader::new(bytes);
            if let Ok(v) = r.varint() {
                let used = bytes.len() - r.remaining();
                let mut w = Vec::new();
                put_varint(&mut w, v);
                assert_eq!(
                    &w[..],
                    &bytes[..used],
                    "{bytes:?} decodes to {v} but {v} encodes to {w:?} — two spellings of one value"
                );
            }
        };
        for a in 0u16..=255 {
            check(&[a as u8]);
            for b in 0u16..=255 {
                check(&[a as u8, b as u8]);
            }
        }
        // Longer strings, deterministically pseudo-random (no dependency): a
        // 64-bit xorshift is enough to cover the continuation-bit patterns that
        // matter, and every accepted string still has to satisfy the same law.
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut buf = [0u8; 12];
        for _ in 0..200_000 {
            for b in buf.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x >> 24) as u8;
            }
            for len in 3..=12 {
                check(&buf[..len]);
            }
        }
    }

    /// **RED TEAM ROUND 9 — the bit packing is injective, by EXHAUSTION.**
    ///
    /// Every bit count from 0 to 16 against every one- and two-byte string.
    /// A string that decodes must re-encode to itself, which is the property the
    /// zero-tail rule exists to give and which one hand-written case cannot pin.
    #[test]
    fn every_short_byte_string_that_decodes_as_a_bitmap_re_encodes_to_itself() {
        for n in 0usize..=16 {
            let need = n.div_ceil(8);
            for a in 0u16..=255 {
                for b in 0u16..=255 {
                    let bytes = [a as u8, b as u8];
                    if need > 2 {
                        continue;
                    }
                    let mut r = Reader::new(&bytes[..need]);
                    if let Ok(v) = r.bits(n) {
                        assert_eq!(v.len(), n);
                        let mut w = Vec::new();
                        put_bits(&mut w, &v);
                        assert_eq!(&w[..], &bytes[..need], "two spellings of one {n}-bit vector");
                        assert!(r.is_empty(), "a bitmap must consume exactly its bytes");
                    }
                }
            }
        }
    }

    /// **RED TEAM ROUND 9 — truncating a varint or a bitmap is an error, never a
    /// panic and never a short value.**
    #[test]
    fn a_truncated_varint_or_bitmap_is_an_error() {
        // A continuation byte with nothing after it.
        assert_eq!(Reader::new(&[0x80]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[0xFF, 0xFF]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).varint(), Err(WireError::Truncated));
        // A bitmap wanting two bytes and given one.
        assert_eq!(Reader::new(&[0u8]).bits(9), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(1), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(0), Ok(vec![]));
    }
}
