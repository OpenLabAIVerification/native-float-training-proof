//! `SecretBuf`: the pad and mask class.
//!
//! Never pooled or published. The port's forms (`upload_fresh`, `adopt`)
//! live on stream 0: drop zeroes the block on stream 0, then frees it,
//! whatever the K2 flag. The stream forms (`upload_on`, `alloc_on`,
//! `adopt_on`; spec R-12, R-13) take a home stream, sit in the slab
//! under `ZKML_1TO1_SLAB`, and record every stream that reads or writes
//! them. A slab buffer's drop makes no CUDA call; its region's `release_to`
//! waits for those streams, then scrubs. A block's release waits on the
//! home stream.
//! A port-form buffer read on another stream and then dropped counts
//! `mismatched` and gets a device-synchronising scrub (debug and release).
//! Inside a capture the stream forms make no CUDA call: a reader must be
//! recorded before the capture (R-11, R-12 (f)). Gate mode adds:
//! SHA-256 of the host bytes at upload, per-origin seen-sets (`reused`), an
//! all-zero check (`zero`), live generations, a 0xA5 poison and a quarantine on
//! release, and the `[1TO1-PRIV] zero= reused= mismatched=` line at exit.

use super::{Block, Class, DevBuf, RawBlock, Stream, d2h_bytes_on, free_now, lock, on_worker, release, slab, xfer};
use crate::gpu1to1::core::{DevElem, DevErr, DevResult};
use crate::gpu1to1::k2_ffi as ffi;
use crate::gpu1to1::mirror::DevView;
use sha2::Digest as _;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// A host OS-entropy draw; a digest seen twice counts as reused at its 2nd use.
    Fresh,
    /// `seeded_pad`: the same bytes by design, never a reuse.
    Seeded,
    /// A pad a `LigeroProverState` holds and each open uploads again.
    Stored,
    /// Set by `SecretBuf::adopt`.
    Derived,
}

/// `zkml-reduction/src/hash_pcs.rs:587`: a stored pad may open this often.
const K_MAX_OPENINGS: u32 = 6;
/// Quarantined poison bytes held before the oldest blocks are zeroed and freed.
const QUARANTINE_MAX: usize = 1 << 30;
const POISON: i32 = 0xA5;

static ZERO: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static MISMATCHED: AtomicU64 = AtomicU64::new(0);
static GENERATION: AtomicU64 = AtomicU64::new(0);
static LIVE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
static SEEN: Mutex<Option<HashMap<(Origin, [u8; 32]), u32>>> = Mutex::new(None);
static QUARANTINE: Mutex<Vec<RawBlock>> = Mutex::new(Vec::new());
static QUARANTINE_BYTES: AtomicUsize = AtomicUsize::new(0);

fn gate() -> bool {
    crate::gpu1to1::flags::gate_mode()
}

/// `(zero, reused, mismatched)`, the `[1TO1-PRIV]` counters.
pub fn priv_counts() -> (u64, u64, u64) {
    (ZERO.load(Ordering::Relaxed), REUSED.load(Ordering::Relaxed), MISMATCHED.load(Ordering::Relaxed))
}

pub(crate) fn count_mismatched(at: &'static str) {
    MISMATCHED.fetch_add(1, Ordering::Relaxed);
    note_event("mismatched", at);
}

pub(crate) fn note_event_pub(kind: &str, at: &str) {
    note_event(kind, at);
}

/// Gate mode: one stderr line for each of the first 32 counter events.
fn note_event(kind: &str, at: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    if gate() && N.fetch_add(1, Ordering::Relaxed) < 32 {
        eprintln!("[1TO1-PRIV-EVENT] {kind} at={at}");
    }
}

pub(super) fn print_priv_line() {
    if gate() {
        let (z, r, m) = priv_counts();
        eprintln!("[1TO1-PRIV] zero={z} reused={r} mismatched={m}");
    }
}

fn sha256(b: &[u8]) -> [u8; 32] {
    let d = sha2::Sha256::digest(b);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn next_generation() -> u64 {
    let g = GENERATION.fetch_add(1, Ordering::Relaxed) + 1;
    if gate() {
        lock(&LIVE).get_or_insert_with(HashSet::new).insert(g);
    }
    g
}

fn generation_live(g: u64) -> bool {
    lock(&LIVE).as_ref().is_some_and(|s| s.contains(&g))
}

/// Gate mode: the counters a host draw moves at upload.
fn note_upload(bytes: &[u8], origin: Origin) -> [u8; 32] {
    note_digest(sha256(bytes), !bytes.is_empty() && bytes.iter().all(|&b| b == 0), origin)
}

/// As `note_upload`, from a digest and an all-zero bit made chunk by chunk.
fn note_digest(d: [u8; 32], all_zero: bool, origin: Origin) -> [u8; 32] {
    if all_zero {
        ZERO.fetch_add(1, Ordering::Relaxed);
        note_event("zero", "upload");
    }
    let uses = {
        let mut g = lock(&SEEN);
        let n = g.get_or_insert_with(HashMap::new).entry((origin, d)).or_insert(0);
        *n += 1;
        *n
    };
    let reused = match origin {
        Origin::Fresh => uses >= 2,
        Origin::Stored => uses > K_MAX_OPENINGS,
        Origin::Seeded | Origin::Derived => false,
    };
    if reused {
        REUSED.fetch_add(1, Ordering::Relaxed);
        note_event("reused", if origin == Origin::Fresh { "upload.fresh" } else { "upload.stored" });
    }
    d
}

/// Tests: the uses of these host bytes that the seen-set holds for `origin`.
#[cfg(test)]
pub(crate) fn seen_uses(bytes: &[u8], origin: Origin) -> u32 {
    lock(&SEEN).as_ref().and_then(|m| m.get(&(origin, sha256(bytes))).copied()).unwrap_or(0)
}

/// Poison on `s`, then hold the block; past `QUARANTINE_MAX` free them all.
fn quarantine(raw: RawBlock, s: Stream) {
    // SAFETY: `raw` is a live allocation of `bytes`.
    let rc = unsafe { ffi::zkml_1to1_k2_memset(raw.ptr as *mut c_void, POISON, raw.held, s.raw()) };
    if rc != 0 {
        let _ = ffi::clear_error();
        count_mismatched("quarantine.poison_memset");
        free_now(raw, s);
        return;
    }
    let total = QUARANTINE_BYTES.fetch_add(raw.held, Ordering::Relaxed) + raw.held;
    lock(&QUARANTINE).push(raw);
    if total > QUARANTINE_MAX {
        drain_quarantine();
    }
}

/// Zeroes and frees every quarantined block (owner thread).
pub(crate) fn drain_quarantine() {
    let list = std::mem::take(&mut *lock(&QUARANTINE));
    for raw in list {
        QUARANTINE_BYTES.fetch_sub(raw.held, Ordering::Relaxed);
        free_now(raw, Stream::main());
    }
}

/// Bytes held in quarantine (gate mode).
pub fn quarantine_bytes() -> usize {
    QUARANTINE_BYTES.load(Ordering::Relaxed)
}

/// The pad and mask class.
pub struct SecretBuf<T: DevElem> {
    buf: DevBuf<T>,
    generation: u64,
    origin: Origin,
    host_digest: Option<[u8; 32]>,
    views: Arc<()>,
    /// The stream of a stream form; `None` for the port's forms (stream 0).
    home: Option<Stream>,
    /// The stream of the last write.
    writer: Stream,
    /// Every stream that read the buffer since the last write (R-13).
    readers: Mutex<Vec<usize>>,
    /// The slab range of a slab-backed buffer.
    range: Option<slab::Range>,
    released: bool,
}

impl<T: DevElem> SecretBuf<T> {
    fn wrap(buf: DevBuf<T>, origin: Origin, digest: Option<[u8; 32]>, home: Option<Stream>) -> Self {
        SecretBuf {
            buf,
            generation: next_generation(),
            origin,
            host_digest: digest,
            views: Arc::new(()),
            home,
            writer: home.unwrap_or(Stream::main()),
            readers: Mutex::new(Vec::new()),
            range: None,
            released: false,
        }
    }

    /// A fresh upload of a host draw, every use. No cache, no content key, no reuse.
    pub fn upload_fresh(host: &[T], origin: Origin) -> DevResult<Self> {
        let n = host.len().checked_mul(T::BYTES).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        let mut bytes = super::host_store::PageCopy::<u8>::of_len(n);
        T::pack(host, &mut bytes);
        let digest = if gate() { Some(note_upload(&bytes, origin)) } else { None };
        let buf = DevBuf::upload_packed(&bytes, host.len(), Class::Secret)?;
        drop(bytes);
        Ok(Self::wrap(buf, origin, digest, None))
    }

    /// A twin output with secret-derived data, as `Origin::Derived`.
    pub fn adopt(buf: DevBuf<T>) -> SecretBuf<T> {
        let mut buf = buf;
        buf.set_class(Class::Secret);
        Self::wrap(buf, Origin::Derived, None, None)
    }

    /// R-12 (a): `len` uninitialised elements with home stream `s`, in the
    /// slab when `ZKML_1TO1_SLAB` is on (else one `Secret` block). `s` waits
    /// for the scrub of any released slab bytes it reuses.
    pub fn alloc_on(len: usize, s: Stream) -> DevResult<Self> {
        slab::refuse_capture(s, "k2::SecretBuf::alloc_on inside a capture")?;
        let bytes = len.checked_mul(T::BYTES).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        if slab::ensure() {
            let r = slab::alloc(bytes, s)?;
            let buf = DevBuf { block: Block::borrowed(r.ptr, bytes), len, _t: std::marker::PhantomData };
            let mut sb = Self::wrap(buf, Origin::Derived, None, Some(s));
            sb.range = Some(r);
            return Ok(sb);
        }
        Ok(Self::wrap(DevBuf::alloc(len, Class::Secret)?, Origin::Derived, None, Some(s)))
    }

    /// R-12 (d): a fresh upload on `s`: each chunk is packed straight into a
    /// pinned ring slot (wiped after), so no whole host copy is made.
    pub fn upload_on(host: &[T], origin: Origin, s: Stream) -> DevResult<Self> {
        let esz = T::BYTES;
        Self::upload_with(host.len(), origin, s, |off, b| {
            let i = off / esz;
            T::pack(&host[i..i + b.len() / esz], b);
            Ok(())
        })
    }

    /// `len` elements on `s` through the ring; `fill(off, chunk)` writes the
    /// packed bytes of each chunk (the host store passes its pinned bytes).
    pub(crate) fn upload_with(
        len: usize,
        origin: Origin,
        s: Stream,
        mut fill: impl FnMut(usize, &mut [u8]) -> DevResult<()>,
    ) -> DevResult<Self> {
        let mut sb = Self::alloc_on(len, s)?;
        sb.origin = origin;
        let gate = gate();
        let mut h = sha2::Sha256::new();
        let mut all_zero = true;
        let ptr = sb.buf.block.ptr() as *mut u8;
        xfer::h2d_ring(ptr, sb.buf.block.bytes(), xfer::chunk_for(T::BYTES), s, |off, b| {
            fill(off, b)?;
            if gate {
                h.update(&*b);
                all_zero &= b.iter().all(|&x| x == 0);
            }
            Ok(())
        })?;
        if gate {
            let mut d = [0u8; 32];
            d.copy_from_slice(&h.finalize());
            sb.host_digest = Some(note_digest(d, all_zero && len > 0, origin));
        }
        Ok(sb)
    }

    /// The device bytes for a copy on `s` (records `s` as a reader).
    pub(crate) fn dev_bytes_on(&self, s: Stream) -> DevResult<(*const u8, usize)> {
        let b = self.as_dev_on(s)?;
        Ok((b.ptr() as *const u8, self.buf.block.bytes()))
    }

    /// As `adopt`, with home stream `s` (the stream that wrote `buf`).
    pub fn adopt_on(buf: DevBuf<T>, s: Stream) -> SecretBuf<T> {
        let mut buf = buf;
        buf.set_class(Class::Secret);
        Self::wrap(buf, Origin::Derived, None, Some(s))
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn origin(&self) -> Origin {
        self.origin
    }
    /// The home stream of a stream form.
    pub fn home(&self) -> Option<Stream> {
        self.home
    }
    pub fn in_slab(&self) -> bool {
        self.range.is_some()
    }

    fn check_live(&self) {
        if gate() && !generation_live(self.generation) {
            count_mismatched("generation_not_live");
        }
    }

    /// R-13: `s` reads the buffer: it waits for the writer once, and the
    /// release waits for `s`.
    fn note_reader(&self, s: Stream) -> DevResult<()> {
        let mut r = lock(&self.readers);
        if r.contains(&s.as_usize()) {
            return Ok(());
        }
        if s != self.writer {
            slab::refuse_capture(s, "k2::SecretBuf: a new reader inside a capture")?;
            s.wait_for(self.writer)?;
        }
        r.push(s.as_usize());
        Ok(())
    }

    /// Streams recorded as readers (tests).
    pub fn reader_count(&self) -> usize {
        lock(&self.readers).len()
    }

    /// For kernels on stream 0. Gate mode checks the generation is live.
    pub fn as_dev(&self) -> &DevBuf<T> {
        if self.note_reader(Stream::main()).is_err() {
            let _ = ffi::clear_error();
            count_mismatched("as_dev.wait");
        }
        self.check_live();
        &self.buf
    }

    /// For a kernel that reads on `s`.
    pub fn as_dev_on(&self, s: Stream) -> DevResult<&DevBuf<T>> {
        self.note_reader(s)?;
        self.check_live();
        Ok(&self.buf)
    }

    /// For a kernel that writes on `s`: `s` waits for the last writer and
    /// every reader; `s` becomes the writer.
    pub fn as_dev_mut_on(&mut self, s: Stream) -> DevResult<&mut DevBuf<T>> {
        let prev: Vec<usize> = lock(&self.readers).clone();
        if prev.iter().chain([&self.writer.as_usize()]).any(|&t| t != s.as_usize()) {
            slab::refuse_capture(s, "k2::SecretBuf: a write after another stream inside a capture")?;
        }
        for t in prev.into_iter().chain([self.writer.as_usize()]) {
            let t = Stream::from_raw_usize(t);
            if t != s {
                s.wait_for(t)?;
            }
        }
        lock(&self.readers).clear();
        self.writer = s;
        self.check_live();
        Ok(&mut self.buf)
    }

    /// A5: a read-only view of the same block, class `Secret`, on stream 0.
    /// Never publish it, and drop it before this `SecretBuf` (else
    /// `mismatched` counts it).
    pub fn view(&self) -> DevView<T> {
        let _ = self.as_dev();
        DevView::from_secret(self.buf.ptr() as usize, self.buf.len(), self.views.clone())
    }

    /// As `view`, for kernels on `s`.
    pub fn view_on(&self, s: Stream) -> DevResult<DevView<T>> {
        self.as_dev_on(s)?;
        Ok(DevView::from_secret(self.buf.ptr() as usize, self.buf.len(), self.views.clone()))
    }

    /// R-12 (d): a download on `s` through the ring.
    pub fn download_on(&self, s: Stream) -> DevResult<Vec<T>> {
        self.as_dev_on(s)?.download_on(s)
    }

    /// SHA-256 of the device bytes against the host draw (privacy gate). Gate
    /// mode only: outside it there is no host digest. A mismatch counts
    /// `mismatched`.
    pub fn check_against_host(&self) -> DevResult<bool> {
        let want = match (self.host_digest, self.origin) {
            (Some(d), _) => d,
            (None, Origin::Derived) => return Err(DevErr::Shape("k2: a Derived secret has no host draw")),
            (None, _) => return Err(DevErr::Shape("k2: check_against_host needs ZKML_1TO1_GATE")),
        };
        let bytes = match self.home {
            Some(h) => {
                self.as_dev_on(h)?;
                let mut v = super::host_store::PageCopy::<u8>::of_len(self.buf.block.bytes());
                d2h_bytes_on(&mut v, self.buf.ptr() as *const c_void, h)?;
                v
            }
            None => self.as_dev().download_secret_bytes()?,
        };
        let ok = sha256(&bytes) == want;
        drop(bytes);
        if !ok {
            count_mismatched("check_against_host");
        }
        Ok(ok)
    }

    /// R-13: release on `s`. A slab buffer makes no CUDA call: it hands its
    /// writer and readers to its region's `release_to`, which waits for them
    /// and scrubs. A block waits on `s` for the writer and every reader, is
    /// scrubbed on `s` and freed (the port's cost, flag off).
    pub fn release(mut self, s: Stream) {
        self.finish_on(s);
    }

    fn finish_on(&mut self, s: Stream) {
        self.released = true;
        let raw = std::mem::replace(&mut self.buf, null_buf()).into_block().into_raw();
        let readers: Vec<usize> = lock(&self.readers).clone();
        let writer = self.writer.as_usize();
        if let Some(r) = self.range.take() {
            slab::retire(r, readers, writer);
            return;
        }
        let streams: Vec<usize> = readers.into_iter().chain([writer]).collect();
        if on_worker() {
            // No CUDA call here (R-8); the owner thread frees it on stream 0.
            count_mismatched("secret.stream_release_on_worker");
            release(raw);
            return;
        }
        let mut ok = true;
        for t in streams {
            let t = Stream::from_raw_usize(t);
            if t != s && s.wait_for(t).is_err() {
                ok = false;
            }
        }
        if !ok {
            let _ = ffi::clear_error();
            count_mismatched("secret.release_wait");
            device_sync();
        }
        if raw.ptr == 0 {
            return;
        }
        if gate() { quarantine(raw, s) } else { free_now(raw, s) }
    }
}

fn device_sync() {
    // SAFETY: no arguments.
    if unsafe { ffi::zkml_1to1_k2_device_sync() } != 0 {
        let _ = ffi::clear_error();
    }
}

/// A zero-length buffer with a null block: its drop makes no CUDA call.
fn null_buf<T: DevElem>() -> DevBuf<T> {
    DevBuf { block: Block::null(Class::Secret), len: 0, _t: std::marker::PhantomData }
}

impl<T: DevElem> Drop for SecretBuf<T> {
    fn drop(&mut self) {
        if Arc::strong_count(&self.views) > 1 {
            count_mismatched("view_outlives_secret");
        }
        let gate = gate();
        if gate {
            if let Some(s) = lock(&LIVE).as_mut() {
                s.remove(&self.generation);
            }
        }
        if self.released {
            return;
        }
        if let Some(h) = self.home {
            self.finish_on(h);
            return;
        }
        // A port-form buffer read on another stream: no stream orders the
        // scrub after that read (R-13), so sync the device. K0 scan c bans a
        // panic here; `mismatched` (it fails the privacy gate) reports it.
        let foreign = lock(&self.readers).iter().any(|&r| r != Stream::main().as_usize());
        if foreign && !on_worker() {
            count_mismatched("secret.drop_without_stream");
            device_sync();
        }
        let raw = std::mem::replace(&mut self.buf, null_buf()).into_block().into_raw();
        if gate && !on_worker() && raw.ptr != 0 {
            quarantine(raw, Stream::main());
        } else {
            release(raw);
        }
    }
}
