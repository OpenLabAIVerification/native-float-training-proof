//! Exportable host SHA-256 state (GPURES hand-off, design 6.2.6 and Y10).
//!
//! The `sha2` hasher hides its state. This type keeps it in the open on
//! `sha2::block_api::compress256`, so a device chain can take over a host
//! stream and give it back. It is a plain value: `export` and `import` are
//! copies. `Transcript::export_state` and `import_state` are a request row.

use sha2::block_api::compress256;

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Streaming SHA-256 state: chaining value, partial block, total length.
///
/// `#[repr(C)]`, 112 B: h at 0, buf at 32, buf_len at 96, `_pad` at 97 (zero),
/// `total_len_bytes` at 104. 105 B of fields, padded for the u64 alignment.
/// `cuda/fasr/txs.cuh` (GR-2) mirrors these numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaState {
    pub h: [u32; 8],
    pub buf: [u8; 64],
    pub buf_len: u8,
    pub _pad: [u8; 7],
    /// Bytes absorbed so far.
    pub total_len_bytes: u64,
}

/// Integration steps only: hand-off is refused outside one and under
/// ZKML_GPURES=1 (the `Transcript::import_state` door, request row).
pub fn handoff_allowed(integration_flag: bool, gpures_all: bool) -> Result<(), &'static str> {
    if gpures_all || !integration_flag {
        return Err("gpures: transcript state hand-off outside an integration step");
    }
    Ok(())
}

/// Wire size of `to_bytes`: 32 + 64 + 1 + 7 pad + 8 = 112 B.
pub const SHA_STATE_BYTES: usize = 112;

impl Default for ShaState {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaState {
    pub fn new() -> Self {
        Self { h: IV, buf: [0; 64], buf_len: 0, _pad: [0; 7], total_len_bytes: 0 }
    }

    pub fn absorb(&mut self, mut data: &[u8]) {
        self.total_len_bytes += data.len() as u64;
        if self.buf_len > 0 {
            let have = self.buf_len as usize;
            let take = (64 - have).min(data.len());
            self.buf[have..have + take].copy_from_slice(&data[..take]);
            self.buf_len += take as u8;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let b = self.buf;
            compress256(&mut self.h, &[b]);
            self.buf_len = 0;
        }
        let (blocks, rest) = data.as_chunks::<64>();
        if !blocks.is_empty() {
            compress256(&mut self.h, blocks);
        }
        self.buf = [0; 64];
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len() as u8;
    }

    /// Finalize a copy: the state does not change.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = self.h;
        let mut tail = [0u8; 128];
        let n = self.buf_len as usize;
        tail[..n].copy_from_slice(&self.buf[..n]);
        tail[n] = 0x80;
        let blocks = if n < 56 { 1 } else { 2 };
        let end = blocks * 64;
        tail[end - 8..end].copy_from_slice(&(self.total_len_bytes * 8).to_be_bytes());
        for i in 0..blocks {
            let mut b = [0u8; 64];
            b.copy_from_slice(&tail[i * 64..(i + 1) * 64]);
            compress256(&mut h, &[b]);
        }
        let mut out = [0u8; 32];
        for (i, w) in h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    /// Host export: a copy of the state.
    pub fn export(&self) -> ShaState {
        *self
    }

    /// Host import: continues the stream from `s`.
    pub fn import(s: ShaState) -> Result<Self, &'static str> {
        if s.buf_len > 63 {
            return Err("sha state: buf_len above 63");
        }
        if s.buf[s.buf_len as usize..].iter().any(|b| *b != 0) {
            return Err("sha state: nonzero bytes past buf_len");
        }
        if s._pad.iter().any(|b| *b != 0) {
            return Err("sha state: nonzero padding");
        }
        if (s.total_len_bytes % 64) as u8 != s.buf_len {
            return Err("sha state: total_len_bytes does not match buf_len");
        }
        Ok(s)
    }

    /// Device image: h (LE u32 x 8), buf, buf_len, 7 zero bytes, total_len LE.
    pub fn to_bytes(&self) -> [u8; SHA_STATE_BYTES] {
        let mut o = [0u8; SHA_STATE_BYTES];
        for (i, w) in self.h.iter().enumerate() {
            o[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        o[32..96].copy_from_slice(&self.buf);
        o[96] = self.buf_len;
        o[97..104].copy_from_slice(&self._pad);
        o[104..112].copy_from_slice(&self.total_len_bytes.to_le_bytes());
        o
    }

    pub fn from_bytes(b: &[u8; SHA_STATE_BYTES]) -> Result<Self, &'static str> {
        let mut h = [0u32; 8];
        for (i, w) in h.iter_mut().enumerate() {
            *w = u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        }
        let mut buf = [0u8; 64];
        buf.copy_from_slice(&b[32..96]);
        let mut _pad = [0u8; 7];
        _pad.copy_from_slice(&b[97..104]);
        let s = Self { h, buf, buf_len: b[96], _pad, total_len_bytes: u64::from_le_bytes(b[104..112].try_into().unwrap()) };
        Self::import(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn msg(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[2]).collect()
    }

    #[test]
    fn digest_equals_sha2_at_every_split_point_0_to_200() {
        let mut checks = 0usize;
        for n in 0..=200usize {
            let m = msg(n);
            let want = Sha256::digest(&m);
            for s in 0..=n {
                let mut a = ShaState::new();
                a.absorb(&m[..s]);
                let mut b = ShaState::import(a.export()).unwrap();
                b.absorb(&m[s..]);
                assert_eq!(b.digest().as_slice(), want.as_slice(), "n={n} s={s}");
                let mut c = ShaState::from_bytes(&a.to_bytes()).unwrap();
                c.absorb(&m[s..]);
                assert_eq!(c.digest(), b.digest());
                checks += 1;
            }
        }
        assert_eq!(checks, (0..=200usize).map(|n| n + 1).sum::<usize>());
        assert!(checks > 0);
    }

    #[test]
    fn digest_does_not_change_the_state() {
        let mut a = ShaState::new();
        a.absorb(&msg(77));
        let before = a;
        let _ = a.digest();
        assert_eq!(a, before);
    }

    #[test]
    fn layout_is_112_bytes_with_the_agreed_offsets() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<ShaState>(), SHA_STATE_BYTES);
        assert_eq!(offset_of!(ShaState, h), 0);
        assert_eq!(offset_of!(ShaState, buf), 32);
        assert_eq!(offset_of!(ShaState, buf_len), 96);
        assert_eq!(offset_of!(ShaState, _pad), 97);
        assert_eq!(offset_of!(ShaState, total_len_bytes), 104);
        // to_bytes equals the in-memory image on a little-endian host.
        let mut a = ShaState::new();
        a.absorb(&msg(70));
        let img: [u8; SHA_STATE_BYTES] = unsafe { core::mem::transmute(a) };
        if cfg!(target_endian = "little") {
            assert_eq!(img, a.to_bytes());
        }
    }

    #[test]
    fn handoff_is_refused_outside_an_integration_step() {
        assert!(handoff_allowed(true, false).is_ok());
        let t = "gpures: transcript state hand-off outside an integration step";
        assert_eq!(handoff_allowed(false, false).unwrap_err(), t);
        assert_eq!(handoff_allowed(true, true).unwrap_err(), t);
    }

    #[test]
    fn many_small_absorbs_equal_one_big() {
        let m = msg(1000);
        let mut a = ShaState::new();
        for c in m.chunks(7) {
            a.absorb(c);
        }
        assert_eq!(a.digest().as_slice(), Sha256::digest(&m).as_slice());
    }

    #[test]
    fn positive_control_a_flipped_state_bit_changes_the_digest() {
        let mut a = ShaState::new();
        a.absorb(&msg(100));
        let mut bad = a;
        bad.h[3] ^= 1;
        assert_ne!(bad.digest(), a.digest());
        let mut bad2 = a;
        bad2.total_len_bytes += 1;
        assert!(ShaState::import(bad2).is_err());
    }

    #[test]
    fn import_refuses_malformed_images() {
        let mut a = ShaState::new();
        a.absorb(&msg(10));
        let mut b = a.to_bytes();
        b[100] = 1;
        assert!(ShaState::from_bytes(&b).is_err());
        let mut c = a.to_bytes();
        c[96] = 64;
        assert!(ShaState::from_bytes(&c).is_err());
        let mut d = a.to_bytes();
        d[50] = 9;
        assert!(ShaState::from_bytes(&d).is_err());
    }

    fn hex32(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The NIST FIPS 180 vectors: empty, abc, the 448-bit and the 896-bit messages.
    #[test]
    fn nist_vectors() {
        let cases: [(&[u8], &str); 4] = [
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for (m, want) in cases {
            let mut s = ShaState::new();
            s.absorb(m);
            assert_eq!(hex32(s.digest()), want, "{} bytes", m.len());
        }
        // control: one flipped bit is another digest
        let mut s = ShaState::new();
        s.absorb(b"abd");
        assert_ne!(hex32(s.digest()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    /// ShaState vs sha2::Sha256 at every length 0..=300 in one call, and at seeded random chunkings of 1 MiB
    /// (chunks of 0 to 70,000 bytes, so every block boundary and the multi-block path are crossed).
    #[test]
    fn differential_against_sha2_every_length_and_random_chunkings() {
        for n in 0..=300usize {
            let m = msg(n);
            let mut s = ShaState::new();
            s.absorb(&m);
            let want: [u8; 32] = Sha256::digest(&m).into();
            assert_eq!(s.digest(), want, "length {n}");
        }
        let big = msg(1 << 20);
        let mut x: u64 = 0x5EED_0000_0000_0001;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..8 {
            let mut s = ShaState::new();
            let mut h = Sha256::new();
            let mut pos = 0usize;
            while pos < big.len() {
                let take = ((next() % 70_001) as usize).min(big.len() - pos);
                s.absorb(&big[pos..pos + take]);
                h.update(&big[pos..pos + take]);
                pos += take;
                if next() % 64 == 0 {
                    let w: [u8; 32] = h.clone().finalize().into();
                    assert_eq!(s.digest(), w, "round {round} mid-stream at {pos}");
                }
            }
            let want: [u8; 32] = h.finalize().into();
            assert_eq!(s.digest(), want, "round {round}: 1 MiB");
            assert_eq!(s.total_len_bytes, big.len() as u64);
        }
        // control: the differential can fail (a different message)
        let mut s = ShaState::new();
        s.absorb(&big[..1000]);
        let other: [u8; 32] = Sha256::digest(&big[1..1001]).into();
        assert_ne!(s.digest(), other);
    }
}
