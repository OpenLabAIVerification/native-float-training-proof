//! The port transcript t on the device (GPURES GR-2): a plan-facing wrapper over `cuda/fasr/txs.cuh`.
//!
//! `DevT` owns a 112 B `ShaState` image in device memory and enqueues every op on one stream. Each method
//! here uploads its input, runs the op and waits: it serves the KATs and the integration steps (design
//! 6.2.6), not a PROVE window. Nothing is wired into PROVE. Export and import move the same 112 B as the
//! host `ShaState` (`fasr_next/sha_state.rs`).

use crate::gpu1to1::ak3::{Class, DevBuf, DevErr, DevResult, Stream};
use crate::gpu1to1::txs_ffi as ffi;
use std::ffi::c_void;
use zkml_reduction::fasr_next::sha_state::{SHA_STATE_BYTES, ShaState};

/// Refusal bits of a device op (cuda/fasr/txs.cuh).
pub const R_NONCANON: u32 = 1;
pub const R_PACKED: u32 = 2;
pub const R_FRAME: u32 = 4;

const STATE_WORDS: usize = SHA_STATE_BYTES / 8;

fn rc(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
}

/// Bytes as device words (zero padded); the length stays a separate argument.
fn bytes_buf(b: &[u8], s: Stream) -> DevResult<DevBuf<u64>> {
    let mut w = vec![0u64; b.len().div_ceil(8).max(1)];
    for (i, c) in b.chunks(8).enumerate() {
        let mut x = [0u8; 8];
        x[..c.len()].copy_from_slice(c);
        w[i] = u64::from_le_bytes(x);
    }
    DevBuf::<u64>::upload_on(&w, Class::Work, s)
}

pub struct DevT {
    st: DevBuf<u64>,
    refusal: DevBuf<u32>,
    s: Stream,
}

impl DevT {
    /// Init on the device: the stream of `label`, then the field frame when `k3_frame`.
    pub fn new(label: &[u8], k3_frame: bool) -> DevResult<DevT> {
        let s = Stream::compute();
        let mut t = DevT {
            st: DevBuf::<u64>::zeroed_on(STATE_WORDS, Class::Work, s)?,
            refusal: DevBuf::<u32>::zeroed_on(1, Class::Work, s)?,
            s,
        };
        let lb = bytes_buf(label, s)?;
        // SAFETY: the state holds 112 B, the label buffer `label.len()` bytes; the stream is the engine's.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_init(t.st_ptr(), lb.ptr() as *const u8, label.len() as u32, k3_frame as u32, s.raw())
            },
            "txs::init",
        )?;
        s.sync("txs::init")?;
        t.refusal.write_on(&[0u32], s)?;
        Ok(t)
    }

    fn st_ptr(&mut self) -> *mut c_void {
        self.st.ptr_mut() as *mut c_void
    }

    fn ref_ptr(&mut self) -> *mut u32 {
        self.refusal.ptr_mut() as *mut u32
    }

    /// The legacy `absorb_bytes` image.
    pub fn absorb_bytes(&mut self, data: &[u8]) -> DevResult<()> {
        let b = bytes_buf(data, self.s)?;
        // SAFETY: `b` holds `data.len()` bytes.
        rc(
            unsafe { ffi::zkml_1to1_txs_absorb_bytes(self.st_ptr(), b.ptr() as *const u8, data.len() as u64, self.s.raw()) },
            "txs::absorb_bytes",
        )?;
        self.s.sync("txs::absorb_bytes")
    }

    /// `absorb_field_element(s)` on Goldilocks, `absorb_ext_slice` (limbs in order), `absorb_u64s`,
    /// `absorb_i64s` and `absorb_indices`: the little-endian bytes of the words. `canon` refuses a word >= p.
    pub fn absorb_words(&mut self, w: &[u64], canon: bool) -> DevResult<()> {
        let b = DevBuf::<u64>::upload_on(if w.is_empty() { &[0u64] } else { w }, Class::Work, self.s)?;
        let rp = self.ref_ptr();
        // SAFETY: `b` holds `w.len()` words; `rp` is the refusal word.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_absorb_words(self.st_ptr(), b.ptr(), w.len() as u64, canon as u32, rp, self.s.raw())
            },
            "txs::absorb_words",
        )?;
        self.s.sync("txs::absorb_words")
    }

    /// `absorb_indices_packed(items, width)`: the low `width` bytes of each word.
    pub fn absorb_packed(&mut self, w: &[u64], width: u32) -> DevResult<()> {
        let b = DevBuf::<u64>::upload_on(if w.is_empty() { &[0u64] } else { w }, Class::Work, self.s)?;
        let rp = self.ref_ptr();
        // SAFETY: as `absorb_words`.
        rc(
            unsafe { ffi::zkml_1to1_txs_absorb_packed(self.st_ptr(), b.ptr(), w.len() as u64, width, rp, self.s.raw()) },
            "txs::absorb_packed",
        )?;
        self.s.sync("txs::absorb_packed")
    }

    /// TView absorb frame: `hdr(kind, tag, len) ++ payload` (kind 0xA5 absorb, 0x5A squeeze). The tag is a host
    /// slice: the wrapper copies it into the kernel arguments.
    pub fn tview_absorb(&mut self, tag: &[u8], kind: u8, payload: &[u8]) -> DevResult<()> {
        let pb = bytes_buf(payload, self.s)?;
        let rp = self.ref_ptr();
        // SAFETY: the buffers hold their stated byte counts.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_tview_absorb(
                    self.st_ptr(),
                    tag.as_ptr(),
                    tag.len() as u32,
                    kind as u32,
                    pb.ptr() as *const u8,
                    payload.len() as u64,
                    rp,
                    self.s.raw(),
                )
            },
            "txs::tview_absorb",
        )?;
        self.s.sync("txs::tview_absorb")
    }

    /// The image of `absorb_bulk_digest_chunked`: tag, blob length, chunk size, keccak-tree root.
    pub fn bulk_image(&mut self, blob_len: u64, chunk: u64, root: &[u8; 32]) -> DevResult<()> {
        let r = bytes_buf(root, self.s)?;
        // SAFETY: `r` holds 32 bytes.
        rc(
            unsafe { ffi::zkml_1to1_txs_bulk_image(self.st_ptr(), blob_len, chunk, r.ptr() as *const u8, self.s.raw()) },
            "txs::bulk_image",
        )?;
        self.s.sync("txs::bulk_image")
    }

    /// `squeeze_coords(3)`: 3 canonical words, then the stream absorbs s.
    pub fn squeeze3(&mut self) -> DevResult<[u64; 3]> {
        let mut o = DevBuf::<u64>::zeroed_on(3, Class::Work, self.s)?;
        // SAFETY: 3 output words.
        rc(
            unsafe { ffi::zkml_1to1_txs_squeeze3(self.st_ptr(), o.ptr_mut(), self.s.raw()) },
            "txs::squeeze3",
        )?;
        let v = o.download_on(self.s)?;
        Ok([v[0], v[1], v[2]])
    }

    /// TView squeeze: absorb `hdr(0x5A, tag, 0)`, then `squeeze_coords(3)`.
    pub fn tview_squeeze3(&mut self, tag: &[u8]) -> DevResult<[u64; 3]> {
        let mut o = DevBuf::<u64>::zeroed_on(3, Class::Work, self.s)?;
        // SAFETY: as `squeeze3`.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_tview_squeeze3(self.st_ptr(), tag.as_ptr(), tag.len() as u32, o.ptr_mut(), self.s.raw())
            },
            "txs::tview_squeeze3",
        )?;
        let v = o.download_on(self.s)?;
        Ok([v[0], v[1], v[2]])
    }

    /// TView `index(n)`.
    pub fn tview_index(&mut self, tag: &[u8], n: u64) -> DevResult<u64> {
        let mut o = DevBuf::<u64>::zeroed_on(1, Class::Work, self.s)?;
        // SAFETY: 1 output word.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_tview_index(self.st_ptr(), tag.as_ptr(), tag.len() as u32, n, o.ptr_mut(), self.s.raw())
            },
            "txs::tview_index",
        )?;
        Ok(o.download_on(self.s)?[0])
    }

    /// One port sum-check round (`k_txs_round`): absorb the elements of `poly` that `pick` selects (bit i is
    /// element i; `deg` words each), then `squeeze_coords(3)`. Returns the challenge and the absorbed words
    /// (the round's ProofLog slot).
    pub fn round(&mut self, poly: &[u64], deg: u32, pick: u32) -> DevResult<([u64; 3], Vec<u64>)> {
        let nelem = (poly.len() / deg.max(1) as usize) as u32;
        let pb = DevBuf::<u64>::upload_on(poly, Class::Work, self.s)?;
        let mut ch = DevBuf::<u64>::zeroed_on(3, Class::Work, self.s)?;
        let mut lg = DevBuf::<u64>::zeroed_on(16, Class::Work, self.s)?;
        let rp = self.ref_ptr();
        // SAFETY: `pb` holds nelem * deg words; ch 3 and lg 16 words; rp the refusal word.
        rc(
            unsafe {
                ffi::zkml_1to1_txs_round(self.st_ptr(), pb.ptr(), nelem, deg, pick, ch.ptr_mut(), lg.ptr_mut(), rp, self.s.raw())
            },
            "txs::round",
        )?;
        let c = ch.download_on(self.s)?;
        let l = lg.download_on(self.s)?;
        let k = (0..nelem).filter(|e| (pick >> e) & 1 == 1).count() * deg as usize;
        Ok(([c[0], c[1], c[2]], l[..k].to_vec()))
    }

    /// Enqueue-only `absorb_bytes` (no upload, no wait): `p` stays valid until `sync`. For the replay timing.
    pub(crate) fn q_absorb_bytes(&mut self, p: *const u8, n: u64) -> DevResult<()> {
        // SAFETY: the caller keeps `n` bytes at `p` alive and unchanged until the next `sync`.
        rc(unsafe { ffi::zkml_1to1_txs_absorb_bytes(self.st_ptr(), p, n, self.s.raw()) }, "txs::q_absorb_bytes")
    }

    /// Enqueue-only `absorb_words` without the canonical check.
    pub(crate) fn q_absorb_words(&mut self, w: *const u64, count: u64) -> DevResult<()> {
        let rp = self.ref_ptr();
        // SAFETY: as `q_absorb_bytes`, `count` words.
        rc(
            unsafe { ffi::zkml_1to1_txs_absorb_words(self.st_ptr(), w, count, 0, rp, self.s.raw()) },
            "txs::q_absorb_words",
        )
    }

    /// Enqueue-only `squeeze_coords(3)` into 3 words at `out`.
    pub(crate) fn q_squeeze3(&mut self, out: *mut u64) -> DevResult<()> {
        // SAFETY: as `q_absorb_bytes`, 3 output words.
        rc(unsafe { ffi::zkml_1to1_txs_squeeze3(self.st_ptr(), out, self.s.raw()) }, "txs::q_squeeze3")
    }

    pub(crate) fn sync(&self) -> DevResult<()> {
        self.s.sync("txs::sync")
    }

    /// SHA-256 of a copy of the stream.
    pub fn digest(&mut self) -> DevResult<[u8; 32]> {
        let mut o = DevBuf::<u64>::zeroed_on(4, Class::Work, self.s)?;
        // SAFETY: 32 output bytes.
        rc(
            unsafe { ffi::zkml_1to1_txs_digest(self.st_ptr(), o.ptr_mut() as *mut u8, self.s.raw()) },
            "txs::digest",
        )?;
        let v = o.download_on(self.s)?;
        let mut d = [0u8; 32];
        for (i, w) in v.iter().enumerate() {
            d[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
        }
        Ok(d)
    }

    /// The refusal word of the ops so far.
    pub fn refusal(&mut self) -> DevResult<u32> {
        Ok(self.refusal.download_on(self.s)?[0])
    }

    /// Device export: the 112 B state image as a host `ShaState` (refused by name when it is not a valid state).
    pub fn export(&mut self) -> DevResult<ShaState> {
        let v = self.st.download_on(self.s)?;
        let mut b = [0u8; SHA_STATE_BYTES];
        for (i, w) in v.iter().enumerate() {
            b[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
        }
        ShaState::from_bytes(&b).map_err(DevErr::Shape)
    }

    /// Device import: the device continues the host stream from `st`.
    pub fn import(&mut self, st: &ShaState) -> DevResult<()> {
        let b = st.to_bytes();
        let mut w = [0u64; STATE_WORDS];
        for (i, c) in b.chunks_exact(8).enumerate() {
            w[i] = u64::from_le_bytes(c.try_into().unwrap_or([0; 8]));
        }
        self.st.write_on(&w, self.s)
    }
}

/// The typed chain C on the device (B3State: s 32 B, idx u64 = 5 words), for the chunk-parallel absorb.
pub struct DevB3 {
    st: DevBuf<u64>,
    s: Stream,
}

impl DevB3 {
    /// A device chain at `(s, idx)` (the host chain's `tx_state()`).
    pub fn new(s: &[u8; 32], idx: u64) -> DevResult<DevB3> {
        let strm = Stream::compute();
        let mut d = DevB3 { st: DevBuf::<u64>::zeroed_on(5, Class::Work, strm)?, s: strm };
        d.set(s, idx)?;
        Ok(d)
    }

    pub fn set(&mut self, s: &[u8; 32], idx: u64) -> DevResult<()> {
        let mut w = [0u64; 5];
        for (i, c) in s.chunks_exact(8).enumerate() {
            w[i] = u64::from_le_bytes(c.try_into().unwrap_or([0; 8]));
        }
        w[4] = idx;
        self.st.write_on(&w, self.s)
    }

    pub fn get(&mut self) -> DevResult<([u8; 32], u64)> {
        let v = self.st.download_on(self.s)?;
        let mut s = [0u8; 32];
        for i in 0..4 {
            s[8 * i..8 * i + 8].copy_from_slice(&v[i].to_le_bytes());
        }
        Ok((s, v[4]))
    }

    /// `derive_key(absorb, s || hdr(0xA5, tag, len) || payload)` with one thread per 1 KiB chunk.
    pub fn absorb_par(&mut self, tag: &[u8], payload: &[u8]) -> DevResult<()> {
        let pb = bytes_buf(payload, self.s)?;
        let nch = (42 + tag.len() + payload.len()).div_ceil(1024);
        let mut scratch = DevBuf::<u32>::zeroed_on(16 * nch.max(1), Class::Work, self.s)?;
        // SAFETY: the buffers hold their stated sizes; the state holds 40 B.
        rc(
            unsafe {
                ffi::zkml_1to1_b3_absorb_par(
                    self.st.ptr_mut() as *mut c_void,
                    tag.as_ptr(),
                    tag.len() as u32,
                    pb.ptr() as *const u8,
                    payload.len() as u64,
                    scratch.ptr_mut() as *mut u32,
                    16 * nch as u64,
                    self.s.raw(),
                )
            },
            "b3::absorb_par",
        )?;
        self.s.sync("b3::absorb_par")
    }
}
