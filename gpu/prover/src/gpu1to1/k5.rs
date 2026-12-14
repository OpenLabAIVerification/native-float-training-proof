//! K5: Ligero commit on the device.
//!
//! One device pipeline per commit: layout (`fill_padded`), the pin batched NTT,
//! Keccak column leaves, every Merkle level, and the Montgomery transpose of
//! `finish_commit_gpu`. The host gets `levels` and `encoded_col` back, so the
//! prover state is the pin's, byte for byte. Hooks H8, H9, H10 (commits), H11
//! (registered open) and H11b (host-arm open, from `OPEN_HOST_MIN` elements)
//! sit in `src/hash_pcs.rs`.
//!
//! No function here reads or writes the transcript, and none draws.

use crate::gpu1to1::core::{B, DevErr, DevResult, Digest, E, TwinProbe};
use crate::gpu1to1::k2::host_store::{self, Held, Kind as HKind, PageCopy};
use crate::gpu1to1::k2::{self, Class, DevBuf, Origin, SecretBuf, Stream};
use crate::gpu1to1::k5_ffi as ffi;
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu1to1::model::k5 as model;
use crate::gpu_ntt::GpuMatrix;
use rayon::prelude::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

pub const KEYS: &[&str] =
    &["sub.1to1.k5.commit", "sub.1to1.k5.commit_many", "sub.1to1.k5.open_v", "sub.1to1.k5.open_v_host"];

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hash {
    Keccak256 = 0,
}

/// Largest row or column count the pin kernels take (they cast to `uint32`).
const MAX_DIM: usize = 1 << 31;

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

fn stream() -> *mut c_void {
    Stream::main().raw()
}

fn sync(at: &'static str) -> DevResult<()> {
    sync_on(Stream::main(), at)
}

fn sync_on(s: Stream, at: &'static str) -> DevResult<()> {
    // SAFETY: a stream handle from `k2::Stream`.
    rc_ok(unsafe { ffi::zkml_1to1_k5_sync(s.raw()) }, at)
}

/// Test-only fault injection for `k5_gk_fallback`: step ids below.
#[cfg(all(test, feature = "gk_test"))]
pub(crate) mod fault {
    use std::cell::Cell;
    thread_local! {
        static AT: Cell<u32> = const { Cell::new(0) };
        static NO_CUTOFF: Cell<bool> = const { Cell::new(false) };
        static STEP_HOOK: Cell<Option<fn(u32)>> = const { Cell::new(None) };
        static PAGE_PATH: Cell<bool> = const { Cell::new(false) };
    }
    /// `f` runs at every step id first (a test may unwind from it).
    pub(crate) fn step_hook(f: Option<fn(u32)>) {
        STEP_HOOK.with(|h| h.set(f));
    }
    pub(super) fn run_hook(step: u32) {
        if let Some(f) = STEP_HOOK.with(|h| h.get()) {
            f(step);
        }
    }
    /// The encoding takes the pageable copy even with the store on.
    pub(crate) fn page_path(on: bool) {
        PAGE_PATH.with(|d| d.set(on));
    }
    pub(super) fn page_forced() -> bool {
        PAGE_PATH.with(|d| d.get())
    }
    /// H11b takes every size while set, so small test shapes reach the twin.
    pub(crate) fn no_cutoff(on: bool) {
        NO_CUTOFF.with(|d| d.set(on));
    }
    pub(super) fn cutoff_off() -> bool {
        NO_CUTOFF.with(|d| d.get())
    }
    /// 0 = off. 1 upload, 2 encode, 3 leaves, 4 levels, 5 transpose, 6 download,
    /// 7 message clone, 8 row combine, 9 registered restrict, 10 after the
    /// encoding's pageable copy is filled.
    pub(crate) fn set(step: u32) {
        AT.with(|a| a.set(step));
    }
    pub(super) fn hit(step: u32) -> bool {
        AT.with(|a| a.get() == step)
    }
}

#[inline]
fn inject(step: u32) -> DevResult<()> {
    #[cfg(all(test, feature = "gk_test"))]
    fault::run_hook(step);
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(step) {
        // SAFETY: no arguments; a zero-block launch.
        let rc = unsafe { ffi::zkml_1to1_k5_test_fault() };
        return Err(DevErr::Cuda { rc, at: "k5::fault" });
    }
    let _ = step;
    Ok(())
}

/// A raw device-to-host copy of `n` elements of `T` (no element conversion).
fn d2h_raw<T: Copy + Default + Send>(src: *const u64, n: usize) -> DevResult<Vec<T>> {
    let mut v = crate::backend::d2h_dest::<T>(n);
    let bytes = n * std::mem::size_of::<T>();
    crate::gpu1to1::ak3_mem::note_d2h(bytes);
    // SAFETY: `v` holds `bytes` bytes; `src` is a device block of at least that.
    rc_ok(unsafe { ffi::zkml_1to1_k5_d2h(v.as_mut_ptr() as *mut c_void, src as *const c_void, bytes) }, "k5::d2h")?;
    Ok(v)
}

/// A device encoding (Montgomery limbs) into a pageable host copy that is
/// scrubbed on every drop (R-SC3).
fn d2h_secret(src: *const u64, n: usize) -> DevResult<PageCopy<u64>> {
    let at = "k5.encoding_page_copy_with_store_on";
    let mut v = PageCopy::bypassing_store(crate::backend::d2h_dest::<u64>(n), at);
    crate::gpu1to1::ak3_mem::note_d2h(n * 8);
    // SAFETY: `v` holds `n` u64; `src` is a device block of at least that.
    rc_ok(unsafe { ffi::zkml_1to1_k5_d2h(v.as_mut_ptr() as *mut c_void, src as *const c_void, n * 8) }, "k5::d2h")?;
    inject(10)?;
    Ok(v)
}

/// Montgomery limbs (device Montgomery mode) to field elements, no multiply.
fn from_mont_par(v: &[u64]) -> Vec<B> {
    v.par_iter().map(|&x| model::from_mont(x)).collect()
}

/// R-12 (b0): with the store on (owner thread) a device encoding goes
/// through the ring into the store, so no pageable copy exists.
fn store_path() -> bool {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::page_forced() {
        return false;
    }
    host_store::on() && !k2::on_worker()
}

/// `n` Montgomery limbs at `src` as the `Held` encoding of a commit.
fn held_encoding(src: *const u64, n: usize) -> DevResult<Held<B>> {
    if store_path() {
        return held_from_mont_on(src, n, Stream::main());
    }
    let raw = d2h_secret(src, n)?;
    Ok(Held::store(from_mont_par(&raw), HKind::Encoding))
}

fn n_flat(n_leaves: usize) -> usize {
    2 * n_leaves - 1
}

/// `flat` = levels of one tree, leaves first; split into `levels[k]`.
fn split_levels(flat: &[Digest], n_leaves: usize) -> Vec<Vec<Digest>> {
    let mut out = Vec::new();
    let (mut off, mut len) = (0usize, n_leaves);
    loop {
        out.push(flat[off..off + len].to_vec());
        if len <= 1 {
            break;
        }
        off += len;
        len /= 2;
    }
    out
}

/// Flat digests and level offsets: level `k` starts at `sum_{t<k} (n >> t)`.
pub struct DevLevels {
    flat: DevBuf<Digest>,
    n_leaves: usize,
}

impl DevLevels {
    pub fn download(&self) -> DevResult<Vec<Vec<Digest>>> {
        let flat: Vec<Digest> = d2h_raw(self.flat.ptr(), self.flat.len())?;
        Ok(split_levels(&flat, self.n_leaves))
    }
    pub fn root(&self) -> DevResult<Digest> {
        let last = self.flat.len() - 1;
        // SAFETY: digest `last` is inside the block (32 B per digest).
        let p = unsafe { (self.flat.ptr() as *const u8).add(32 * last) } as *const u64;
        let v: Vec<Digest> = d2h_raw(p, 1)?;
        v.first().copied().ok_or(DevErr::Shape("k5::DevLevels::root: empty"))
    }
    /// Merkle paths for the query indices; == `merkle_path` per index.
    pub fn paths(&self, idx: &[usize]) -> DevResult<Vec<Vec<Digest>>> {
        let depth = self.n_leaves.trailing_zeros() as usize;
        if idx.iter().any(|&i| i >= self.n_leaves) {
            return Err(DevErr::Shape("k5::DevLevels::paths: index out of range"));
        }
        if depth == 0 || idx.is_empty() {
            return Ok(vec![Vec::new(); idx.len()]);
        }
        let iu: Vec<u64> = idx.iter().map(|&i| i as u64).collect();
        let d_idx = DevBuf::<u64>::upload(&iu, Class::Work)?;
        let mut out = DevBuf::<Digest>::alloc(idx.len() * depth, Class::Work)?;
        // SAFETY: device blocks of the sizes the entry reads and writes.
        let rc = unsafe {
            ffi::zkml_1to1_k5_paths(
                self.flat.ptr() as *const u8,
                self.n_leaves,
                d_idx.ptr(),
                idx.len(),
                out.ptr_mut() as *mut u8,
                stream(),
            )
        };
        rc_ok(rc, "k5::paths")?;
        sync("k5::paths sync")?;
        let flat: Vec<Digest> = d2h_raw(out.ptr(), out.len())?;
        Ok(flat.chunks(depth).map(|c| c.to_vec()).collect())
    }
}

fn class_of(c: Class) -> Class {
    if c == Class::Secret { Class::Secret } else { Class::Work }
}

/// Leaves of `b` row-major codewords into `out`, poly `p` at digest
/// `p * out_stride`.
fn leaves_into(
    enc: *const u64,
    m_rows: usize,
    n_enc: usize,
    b: usize,
    out_stride: usize,
    out: *mut u8,
    s: Stream,
) -> DevResult<()> {
    inject(3)?;
    // SAFETY: `enc` holds `b * m_rows * n_enc` u64, `out` the leaf digests.
    let rc = unsafe {
        ffi::zkml_1to1_k5_leaves_cols(enc, m_rows, n_enc, b, m_rows * n_enc, out_stride, out, s.raw())
    };
    rc_ok(rc, "k5::leaves_cols")
}

fn levels_into(flat: *mut u8, n_leaves: usize, b: usize, s: Stream) -> DevResult<()> {
    inject(4)?;
    // SAFETY: `flat` holds `b` trees of `2 n_leaves - 1` digests.
    rc_ok(unsafe { ffi::zkml_1to1_k5_levels(flat, n_leaves, b, s.raw()) }, "k5::levels")
}

pub fn leaves_cols(enc: &DevBuf<B>, m_rows: usize, n_enc: usize, h: Hash) -> DevResult<DevBuf<Digest>> {
    let Hash::Keccak256 = h;
    if m_rows.checked_mul(n_enc) != Some(enc.len()) {
        return Err(DevErr::Shape("k5::leaves_cols: enc is not m_rows x n_enc"));
    }
    let mut out = DevBuf::<Digest>::alloc(n_enc, class_of(enc.class()))?;
    leaves_into(enc.ptr(), m_rows, n_enc, 1, n_enc, out.ptr_mut() as *mut u8, Stream::main())?;
    sync("k5::leaves_cols sync")?;
    Ok(out)
}

pub fn leaves_ext(enc: &DevBuf<E>, h: Hash) -> DevResult<DevBuf<Digest>> {
    let Hash::Keccak256 = h;
    let mut out = DevBuf::<Digest>::alloc(enc.len(), class_of(enc.class()))?;
    inject(3)?;
    // SAFETY: `enc` holds `len` elements of EXT_D limbs; `out` `len` digests.
    let rc = unsafe { ffi::zkml_1to1_k5_leaves_ext(enc.ptr(), enc.len(), out.ptr_mut() as *mut u8, stream()) };
    rc_ok(rc, "k5::leaves_ext")?;
    sync("k5::leaves_ext sync")?;
    Ok(out)
}

pub fn levels(leaves: DevBuf<Digest>, h: Hash) -> DevResult<DevLevels> {
    let Hash::Keccak256 = h;
    let n = leaves.len();
    if !n.is_power_of_two() {
        return Err(DevErr::Shape("k5::levels: leaf count is not a power of two"));
    }
    let mut flat = DevBuf::<Digest>::alloc(n_flat(n), class_of(leaves.class()))?;
    // SAFETY: both blocks hold at least `n` digests.
    let rc = unsafe {
        ffi::zkml_1to1_k5_d2d(flat.ptr_mut() as *mut c_void, leaves.ptr() as *const c_void, n * 32)
    };
    rc_ok(rc, "k5::levels copy")?;
    levels_into(flat.ptr_mut() as *mut u8, n, 1, Stream::main())?;
    sync("k5::levels sync")?;
    Ok(DevLevels { flat, n_leaves: n })
}

#[rustfmt::skip]
fn transpose_into(input: *const u64, out: *mut u64, m_rows: usize, n_enc: usize, mont: bool, s: Stream)
    -> DevResult<()> {
    inject(5)?;
    // SAFETY: both blocks hold `m_rows * n_enc` u64.
    let rc = unsafe { ffi::zkml_1to1_k5_transpose(input, out, m_rows, n_enc, mont as i32, s.raw()) };
    rc_ok(rc, "k5::transpose")
}

/// Row-major m_rows x n_enc -> column-major; == `colmajor_par` (canonical).
pub fn transpose_colmajor(enc: &DevBuf<B>, m_rows: usize, n_enc: usize) -> DevResult<DevBuf<B>> {
    if m_rows.checked_mul(n_enc) != Some(enc.len()) {
        return Err(DevErr::Shape("k5::transpose_colmajor: enc is not m_rows x n_enc"));
    }
    let mut out = DevBuf::<B>::alloc(enc.len(), class_of(enc.class()))?;
    transpose_into(enc.ptr(), out.ptr_mut(), m_rows, n_enc, false, Stream::main())?;
    sync("k5::transpose sync")?;
    Ok(out)
}

/// The Montgomery transpose of `finish_commit_gpu` (limbs of `Goldilocks::from`).
fn transpose_mont(enc: &DevBuf<B>, m_rows: usize, n_enc: usize, b: usize) -> DevResult<DevBuf<u64>> {
    let stride = m_rows * n_enc;
    let mut out = DevBuf::<u64>::alloc(b * stride, class_of(enc.class()))?;
    for p in 0..b {
        // SAFETY: poly `p` is inside both blocks.
        let (i, o) = unsafe { (enc.ptr().add(p * stride), out.ptr_mut().add(p * stride)) };
        transpose_into(i, o, m_rows, n_enc, true, Stream::main())?;
    }
    Ok(out)
}

fn check_encode_shape(rows: usize, m_cols: usize, pad_cols: usize, n_enc: usize) -> DevResult<()> {
    if !n_enc.is_power_of_two() || n_enc < 2 {
        return Err(DevErr::Shape("k5: n_enc is not a power of two >= 2"));
    }
    if m_cols == 0 || m_cols.checked_add(pad_cols).is_none_or(|w| w > n_enc) {
        return Err(DevErr::Shape("k5: m_cols + pad_cols > n_enc"));
    }
    if rows == 0 || rows >= MAX_DIM || rows.checked_mul(n_enc).is_none_or(|t| t >= 1 << 40) {
        return Err(DevErr::Shape("k5: row count out of range"));
    }
    Ok(())
}

fn twiddles_dev(n_enc: usize) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::upload(&crate::gpu_ntt::twiddles(n_enc), Class::Work)
}

fn twiddles_on(n_enc: usize, s: Stream) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::upload_on(&crate::gpu_ntt::twiddles(n_enc), Class::Work, s)
}

/// Layout of `rows` rows into `out` (a row-major `rows x n_enc` block).
fn layout_into(
    msg: *const u64,
    pad: *const u64,
    out: *mut u64,
    rows: usize,
    m_cols: usize,
    pad_cols: usize,
    n_enc: usize,
    s: Stream,
) -> DevResult<()> {
    inject(2)?;
    // SAFETY: `msg` holds rows * m_cols, `pad` rows * pad_cols (or is unread),
    // `out` rows * n_enc u64.
    let rc = unsafe { ffi::zkml_1to1_k5_layout(msg, pad, out, rows, m_cols, pad_cols, n_enc, s.raw()) };
    rc_ok(rc, "k5::layout")
}

/// The NTT on `s`, then a sync of `s` (the twiddles may go back to the pool).
fn ntt_in_place(data: &mut DevBuf<B>, tw: &DevBuf<u64>, rows: usize, n_enc: usize, s: Stream) -> DevResult<()> {
    // SAFETY: `data` holds rows * n_enc u64, `tw` n_enc / 2.
    rc_ok(unsafe { ffi::zkml_1to1_k5_ntt(data.ptr_mut(), tw.ptr(), rows, n_enc, s.raw()) }, "k5::ntt")?;
    sync_on(s, "k5::encode sync")
}

/// `fill_padded` on the device, then the batched NTT.
pub fn encode_rows(
    msg: &DevView<B>,
    pad: Option<&SecretBuf<B>>,
    m_rows: usize,
    m_cols: usize,
    pad_cols: usize,
    n_enc: usize,
) -> DevResult<DevBuf<B>> {
    let pv = pad.map(SecretBuf::view);
    let out = encode_rows_dev(msg, pv.as_ref(), m_rows, m_cols, pad_cols, n_enc);
    drop(pv);
    out
}

/// A5: the device-only form under `encode_rows`. The output is
/// `Class::Secret` when `msg` or `pad` is, or when `pad_cols > 0`.
pub fn encode_rows_dev(
    msg: &DevView<B>,
    pad: Option<&DevView<B>>,
    m_rows: usize,
    m_cols: usize,
    pad_cols: usize,
    n_enc: usize,
) -> DevResult<DevBuf<B>> {
    check_encode_shape(m_rows, m_cols, pad_cols, n_enc)?;
    if msg.len() != m_rows * m_cols {
        return Err(DevErr::Shape("k5::encode_rows_dev: msg is not m_rows x m_cols"));
    }
    let pad_ptr = match (pad_cols, pad) {
        (0, _) => std::ptr::null(),
        (_, Some(p)) if p.len() == m_rows * pad_cols => p.ptr(),
        _ => return Err(DevErr::Shape("k5::encode_rows_dev: pad is not m_rows x pad_cols")),
    };
    let class = encode_class(msg, pad, pad_cols);
    let mut out = DevBuf::<B>::alloc(m_rows * n_enc, class)?;
    encode_into(msg, pad_ptr, &mut out, m_rows, m_cols, pad_cols, n_enc, Stream::main())?;
    Ok(out)
}

fn encode_class(msg: &DevView<B>, pad: Option<&DevView<B>>, pad_cols: usize) -> Class {
    let secret =
        msg.class() == Class::Secret || pad.is_some_and(|p| p.class() == Class::Secret) || pad_cols > 0;
    if secret { Class::Secret } else { Class::Work }
}

/// Layout and NTT into `out` (`m_rows x n_enc`) on `s`, shapes checked.
#[allow(clippy::too_many_arguments)]
fn encode_into(
    msg: &DevView<B>,
    pad_ptr: *const u64,
    out: &mut DevBuf<B>,
    m_rows: usize,
    m_cols: usize,
    pad_cols: usize,
    n_enc: usize,
    s: Stream,
) -> DevResult<()> {
    if out.len() != m_rows * n_enc {
        return Err(DevErr::Shape("k5::encode_into: out is not m_rows x n_enc"));
    }
    let tw = if s.is_main() { twiddles_dev(n_enc)? } else { twiddles_on(n_enc, s)? };
    layout_into(msg.ptr(), pad_ptr, out.ptr_mut(), m_rows, m_cols, pad_cols, n_enc, s)?;
    ntt_in_place(out, &tw, m_rows, n_enc, s)
}

/// Digests of a device block, through the 2-slot ring on `s`.
fn d2h_digests_on(src: *const u64, n: usize, s: Stream) -> DevResult<Vec<Digest>> {
    let mut out = vec![[0u8; 32]; n];
    // SAFETY: `out` is `n` contiguous 32-byte digests.
    let b = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 32) };
    k2::d2h_bytes_on(b, src as *const c_void, s)?;
    Ok(out)
}

/// R-12 (b0): Montgomery limbs on the device into the host Secret store,
/// through the ring on `s`, converted per chunk (no pageable copy).
fn held_from_mont_on(src: *const u64, n: usize, s: Stream) -> DevResult<Held<B>> {
    Held::fill(n, HKind::Encoding, |dst| {
        let chunk = k2::xfer::chunk_for(8);
        let mut done = 0usize;
        k2::xfer::d2h_ring(src as *const u8, n * 8, chunk, s, |off, b| {
            done += b.len() / 8;
            let d = dst.get_mut(off / 8..(off + b.len()) / 8);
            let d = d.ok_or(DevErr::Shape("k5::held_from_mont_on: chunk"))?;
            d.par_chunks_mut(1 << 14).zip(b.par_chunks(8 << 14)).for_each(|(d, w)| {
                for (d, w) in d.iter_mut().zip(w.chunks_exact(8)) {
                    let mut x = [0u8; 8];
                    x.copy_from_slice(w);
                    d.write(model::from_mont(u64::from_le_bytes(x)));
                }
            });
            Ok(())
        })?;
        if done == n { Ok(()) } else { Err(DevErr::Shape("k5::held_from_mont_on: chunks do not cover the buffer")) }
    })
}

/// R-12 (g) commit region (`ZKML_1TO1_SLAB`) on the caller's stream `s`:
/// the pad, the encoding and its transpose in one slab region. The levels
/// and the columns come back through the ring on `s`, the columns into the
/// host Secret store (b0), before the region is scrubbed at its release
/// (the root absorb). `None`: the shape is past the plan, use the block path.
#[allow(clippy::too_many_arguments)]
fn commit_slab(
    mv: &DevView<B>,
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    origin: Origin,
    s: Stream,
) -> DevResult<Option<(Vec<Vec<Digest>>, Held<B>)>> {
    let ws = crate::gpu1to1::model::slab::k5_commit_ws(m_rows, m_cols, pad_cols);
    if !k2::slab::fits(&ws) {
        return Ok(None);
    }
    // The message and the pool blocks were last written on stream 0.
    s.wait_for(Stream::main())?;
    let region = k2::slab::Region::open(s)?;
    let r = (|| {
        let sp = if pad_cols == 0 { None } else { Some(SecretBuf::upload_on(pad, origin, s)?) };
        let mut enc = SecretBuf::<B>::alloc_on(m_rows * n_enc, s)?;
        let pv = match &sp {
            Some(p) => Some(p.view_on(s)?),
            None => None,
        };
        let pad_ptr = pv.as_ref().map_or(std::ptr::null(), |p| p.ptr());
        encode_into(mv, pad_ptr, enc.as_dev_mut_on(s)?, m_rows, m_cols, pad_cols, n_enc, s)?;
        drop(pv);
        let e = enc.as_dev_on(s)?;
        let mut flat = DevBuf::<Digest>::alloc(n_flat(n_enc), Class::Work)?;
        leaves_into(e.ptr(), m_rows, n_enc, 1, n_flat(n_enc), flat.ptr_mut() as *mut u8, s)?;
        levels_into(flat.ptr_mut() as *mut u8, n_enc, 1, s)?;
        let mut col = SecretBuf::<u64>::alloc_on(m_rows * n_enc, s)?;
        transpose_into(e.ptr(), col.as_dev_mut_on(s)?.ptr_mut(), m_rows, n_enc, true, s)?;
        sync_on(s, "k5::commit sync")?;
        inject(6)?;
        let levels = split_levels(&d2h_digests_on(flat.ptr(), flat.len(), s)?, n_enc);
        let c = col.as_dev_on(s)?;
        let encoded_col = held_from_mont_on(c.ptr(), c.len(), s)?;
        Ok((levels, encoded_col))
    })();
    let closed = region.close();
    let ok = r.is_ok() && closed.is_ok();
    crate::gpu_dispatch::record("sub.1to1.k2.slab", ok);
    let v = r?;
    closed?;
    Ok(Some(v))
}

/// The stream of a K5 commit: the R-1 compute stream when the slab is on,
/// else stream 0 (the port's block path).
pub(crate) fn commit_stream() -> Stream {
    if k2::slab::ensure() { Stream::compute() } else { Stream::main() }
}

/// What a hook site needs to build a `LigeroProverState` (its fields are private).
pub struct CommitParts {
    pub levels: Vec<Vec<Digest>>,
    /// In the host Secret store when the slab flag is on (R-12 (b0)).
    pub encoded_col: Held<B>,
    /// The message, kept resident for `open.v`.
    pub gpu_msg: Option<GpuMatrix>,
}

fn check_commit_shape(
    msg_len: usize,
    pad_len: usize,
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> DevResult<()> {
    check_encode_shape(m_rows, m_cols, pad_cols, n_enc)?;
    if n_enc != 2 * m_cols {
        return Err(DevErr::Shape("k5: n_enc != 2 m_cols"));
    }
    if msg_len != m_rows * m_cols || pad_len != m_rows * pad_cols {
        return Err(DevErr::Shape("k5: msg or pad length"));
    }
    Ok(())
}

/// A plain `cudaMalloc` copy of a device message, as a `GpuMatrix` (hazard 7).
fn clone_msg(src: &DevView<B>) -> DevResult<GpuMatrix> {
    inject(7)?;
    let mut p: *mut u64 = std::ptr::null_mut();
    // SAFETY: `src` holds `len` u64; `p` is a valid out pointer.
    rc_ok(unsafe { ffi::zkml_1to1_k5_clone(src.ptr(), src.len(), &mut p) }, "k5::clone")?;
    if p.is_null() {
        return Err(DevErr::Alloc { bytes: src.len() * 8, rc: -1 });
    }
    Ok(GpuMatrix::from_device(p as usize, src.len()))
}

/// The pin's register step (host upload), as `finish_commit_gpu` does.
/// None with the host store on (R-12 (b0)).
fn register_host(msg: &[B]) -> Option<GpuMatrix> {
    if !keep_device_msg() {
        return None;
    }
    let u = PageCopy::adopt(msg.par_iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect::<Vec<u64>>());
    GpuMatrix::register(&u)
}

/// A registered commitment keeps a device message only with the store off.
fn keep_device_msg() -> bool {
    crate::gpu1to1::k2::host_store::device_msg()
}

/// The commit pad's origin is its draw: `seeded_pad` (registered) is `Seeded`,
/// an `os_rng` pad is `Fresh`. `Stored` is the open re-upload of the state's
/// pad (A7 H13), a seen-set of its own.
pub(crate) fn pad_origin(registered: bool) -> Origin {
    if registered { Origin::Seeded } else { Origin::Fresh }
}

fn pad_buf(pad: &[B], pad_cols: usize, origin: Origin) -> DevResult<Option<SecretBuf<B>>> {
    if pad_cols == 0 { Ok(None) } else { SecretBuf::upload_fresh(pad, origin).map(Some) }
}

/// Used by A1c and A2c: the pad goes up as `Fresh`.
pub fn commit(
    msg: &[B],
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    register: bool,
) -> DevResult<CommitParts> {
    commit_o(msg, pad, pad_cols, m_rows, m_cols, n_enc, register, Origin::Fresh, commit_stream())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_o(
    msg: &[B],
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    register: bool,
    origin: Origin,
    s: Stream,
) -> DevResult<CommitParts> {
    check_commit_shape(msg.len(), pad.len(), pad_cols, m_rows, m_cols, n_enc)?;
    inject(1)?;
    let (mv, made) = mirror::view_or_upload_new(msg)?;
    let slab =
        if k2::slab::ensure() { commit_slab(&mv, pad, pad_cols, m_rows, m_cols, n_enc, origin, s)? } else { None };
    let (levels, encoded_col) = match slab {
        Some(v) => v,
        None => {
            // The block path is the port's, on stream 0, after `s`.
            Stream::main().wait_for(s)?;
            let sp = pad_buf(pad, pad_cols, origin)?;
            let enc = encode_rows(&mv, sp.as_ref(), m_rows, m_cols, pad_cols, n_enc)?;
            drop(sp);
            let mut flat = DevBuf::<Digest>::alloc(n_flat(n_enc), Class::Work)?;
            let main = Stream::main();
            leaves_into(enc.ptr(), m_rows, n_enc, 1, n_flat(n_enc), flat.ptr_mut() as *mut u8, main)?;
            levels_into(flat.ptr_mut() as *mut u8, n_enc, 1, main)?;
            let col = transpose_mont(&enc, m_rows, n_enc, 1)?;
            sync("k5::commit sync")?;
            drop(enc);
            inject(6)?;
            let lv = DevLevels { flat, n_leaves: n_enc };
            let levels = lv.download()?;
            let encoded_col = held_encoding(col.ptr(), col.len())?;
            drop(col);
            (levels, encoded_col)
        }
    };
    // R-12 (b0): with the store on, the message leaves the device here.
    let gpu_msg = if register && keep_device_msg() { Some(clone_msg(&mv)?) } else { None };
    // The state keeps its own device copy: a miss entry ends here.
    if register && made {
        mirror::forget(msg);
    }
    Ok(CommitParts { levels, encoded_col, gpu_msg })
}

/// Used by A1c: every pad goes up as `Fresh`.
pub fn commit_many(
    polys: &[&[B]],
    pads: &[Vec<B>],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> DevResult<Vec<CommitParts>> {
    commit_many_o(polys, pads, pad_cols, m_rows, m_cols, n_enc, Origin::Fresh)
}

pub(crate) fn commit_many_o(
    polys: &[&[B]],
    pads: &[Vec<B>],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    origin: Origin,
) -> DevResult<Vec<CommitParts>> {
    let b = polys.len();
    if b == 0 {
        return Ok(Vec::new());
    }
    if pads.len() != b {
        return Err(DevErr::Shape("k5::commit_many: one pad per poly"));
    }
    for (p, pd) in polys.iter().zip(pads) {
        check_commit_shape(p.len(), pd.len(), pad_cols, m_rows, m_cols, n_enc)?;
    }
    check_encode_shape(b * m_rows, m_cols, pad_cols, n_enc)?;
    let stride = m_rows * n_enc;
    let class = if pad_cols > 0 { Class::Secret } else { Class::Work };
    let mut enc = DevBuf::<B>::alloc(b * stride, class)?;
    let tw = twiddles_dev(n_enc)?;
    let mut gpu_msgs = Vec::with_capacity(b);
    for (p, (msg, pad)) in polys.iter().zip(pads).enumerate() {
        inject(1)?;
        let (mv, made) = mirror::view_or_upload_new(msg)?;
        let sp = pad_buf(pad, pad_cols, origin)?;
        let pv = sp.as_ref().map(SecretBuf::view);
        let pad_ptr = pv.as_ref().map_or(std::ptr::null(), |v| v.ptr());
        // SAFETY: poly `p` is inside `enc`.
        let out = unsafe { enc.ptr_mut().add(p * stride) };
        layout_into(mv.ptr(), pad_ptr, out, m_rows, m_cols, pad_cols, n_enc, Stream::main())?;
        sync("k5::commit_many layout sync")?;
        drop(pv);
        drop(sp);
        gpu_msgs.push(if keep_device_msg() { Some(clone_msg(&mv)?) } else { None });
        // Each state keeps its own device copy, or none with the store on.
        if made {
            mirror::forget(*msg);
        }
    }
    let main = Stream::main();
    ntt_in_place(&mut enc, &tw, b * m_rows, n_enc, main)?;
    let nf = n_flat(n_enc);
    let mut flat = DevBuf::<Digest>::alloc(b * nf, Class::Work)?;
    leaves_into(enc.ptr(), m_rows, n_enc, b, nf, flat.ptr_mut() as *mut u8, main)?;
    levels_into(flat.ptr_mut() as *mut u8, n_enc, b, main)?;
    let col = transpose_mont(&enc, m_rows, n_enc, b)?;
    sync("k5::commit_many sync")?;
    drop(enc);
    inject(6)?;
    let flat_h: Vec<Digest> = d2h_raw(flat.ptr(), flat.len())?;
    drop(flat);
    let mut out = Vec::with_capacity(b);
    if store_path() {
        for (p, g) in gpu_msgs.into_iter().enumerate() {
            let levels = split_levels(&flat_h[p * nf..(p + 1) * nf], n_enc);
            // SAFETY: poly `p` is inside `col`.
            let encoded_col = held_from_mont_on(unsafe { col.ptr().add(p * stride) }, stride, Stream::main())?;
            out.push(CommitParts { levels, encoded_col, gpu_msg: g });
        }
        return Ok(out);
    }
    let col_h = d2h_secret(col.ptr(), col.len())?;
    drop(col);
    for (p, g) in gpu_msgs.into_iter().enumerate() {
        let levels = split_levels(&flat_h[p * nf..(p + 1) * nf], n_enc);
        let encoded_col = Held::store(from_mont_par(&col_h[p * stride..(p + 1) * stride]), HKind::Encoding);
        out.push(CommitParts { levels, encoded_col, gpu_msg: g });
    }
    Ok(out)
}

/// The host result of one commit (no new draw), with the pin's register step.
fn host_parts(
    msg: &[B],
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    register: bool,
) -> Option<CommitParts> {
    let p = model::commit_parts_model(msg, pad, pad_cols, m_rows, m_cols, n_enc)?;
    let gpu_msg = if register { register_host(msg) } else { None };
    Some(CommitParts { levels: p.levels, encoded_col: Held::store(p.encoded_col, HKind::Encoding), gpu_msg })
}

fn pre_probe_ok() -> bool {
    crate::gpu_dispatch::kernels_in_binary()
}

// ---- hooks -------------------------------------------------------------------

/// H8 (`commit_gpu`, `register = true`) and H10 (`try_commit_gpu_owned`,
/// `register = false`). `registered`: the site's seeded pad. A
/// device error after the probe gives the host model.
#[allow(clippy::too_many_arguments)]
pub fn hook_commit(
    evals: &[B],
    pad: &[B],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    register: bool,
    registered: bool,
) -> Option<CommitParts> {
    if !pre_probe_ok() {
        return None;
    }
    if check_commit_shape(evals.len(), pad.len(), pad_cols, m_rows, m_cols, n_enc).is_err() {
        return None;
    }
    let mut probe = TwinProbe::new("sub.1to1.k5.commit");
    probe.step(
        || {
            crate::profile::timed("sub.1to1.k5.commit", || {
                let (o, s) = (pad_origin(registered), commit_stream());
                commit_o(evals, pad, pad_cols, m_rows, m_cols, n_enc, register, o, s).map(Some)
            })
        },
        || {
            ffi::clear_error();
            host_parts(evals, pad, pad_cols, m_rows, m_cols, n_enc, register)
        },
    )
}

/// H9 (`commit_many_gpu`): every poly registers its message, as the pin.
/// `registered`: one answer for the batch, as the site.
pub fn hook_commit_many(
    polys: &[&[B]],
    pads: &[Vec<B>],
    pad_cols: usize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    registered: bool,
) -> Option<Vec<CommitParts>> {
    if !pre_probe_ok() || polys.is_empty() || pads.len() != polys.len() {
        return None;
    }
    for (p, pd) in polys.iter().zip(pads) {
        if check_commit_shape(p.len(), pd.len(), pad_cols, m_rows, m_cols, n_enc).is_err() {
            return None;
        }
    }
    if check_encode_shape(polys.len() * m_rows, m_cols, pad_cols, n_enc).is_err() {
        return None;
    }
    let mut probe = TwinProbe::new("sub.1to1.k5.commit_many");
    probe.step(
        || {
            crate::profile::timed("sub.1to1.k5.commit_many", || {
                commit_many_o(polys, pads, pad_cols, m_rows, m_cols, n_enc, pad_origin(registered)).map(Some)
            })
        },
        || {
            ffi::clear_error();
            polys.iter().zip(pads).map(|(p, pd)| host_parts(p, pd, pad_cols, m_rows, m_cols, n_enc, true)).collect()
        },
    )
}

/// H11 (`open_ext`, the `Some(h)` arm of `gpu_msg`). `msg` is `p.msg()`, the
/// host resume source. A device error returns `None` after clearing the
/// CUDA error, so the pin `restrict` runs on a clean state.
pub fn hook_open_v(h: &GpuMatrix, msg: &[B], eq_row: &[E], m_rows: usize, m_cols: usize) -> Option<Vec<E>> {
    let n = m_rows.checked_mul(m_cols)?;
    if !pre_probe_ok() || h.len_u64() != n || msg.len() != n || eq_row.len() != m_rows || n == 0 {
        return None;
    }
    if m_rows >= MAX_DIM || m_cols >= MAX_DIM {
        return None;
    }
    let mut probe = TwinProbe::new("sub.1to1.k5.open_v");
    let v = probe.try_dev(|| {
        crate::profile::timed("sub.1to1.k5.open_v", || {
            inject(9)?;
            h.restrict(eq_row, m_rows, m_cols, true).map_err(|rc| DevErr::Cuda { rc, at: "k5::open_v restrict" })
        })
    });
    if v.is_none() {
        ffi::clear_error();
    }
    v
}

/// The host-arm row combine on the device: `v = eq_row^T msg`.
fn rowcombine_dev(msg: &[B], eq_row: &[E], m_rows: usize, m_cols: usize) -> DevResult<Vec<E>> {
    inject(1)?;
    let mv = msg_view(msg)?;
    rowcombine_view(&mv, eq_row, m_rows, m_cols)
}

static OPEN_HIT: AtomicU64 = AtomicU64::new(0);
static OPEN_MISS: AtomicU64 = AtomicU64::new(0);

/// `(mirror hits, misses)` of host-arm open messages.
pub fn open_counts() -> (u64, u64) {
    (OPEN_HIT.load(Ordering::Relaxed), OPEN_MISS.load(Ordering::Relaxed))
}

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> i32;
}

extern "C" fn at_exit() {
    let (h, m) = open_counts();
    eprintln!("[1TO1-K5] open_hit={h} open_miss={m} stale_gate={}", mirror::stale_count());
}

/// The exit line goes to gate and profile logs only.
fn register_exit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if crate::gpu1to1::flags::gate_mode() || crate::profile::enabled() {
            // SAFETY: `at_exit` is a plain `extern "C" fn()` with no arguments.
            let _ = unsafe { atexit(at_exit) };
        }
    });
}

/// A host message on the device: a mirror hit, else upload and publish. The
/// mirror key holds a full content hash, so a changed message misses.
fn checked_view(msg: &[B]) -> DevResult<(DevView<B>, bool)> {
    if !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K2) {
        return Ok((mirror::view_or_upload(msg)?, false));
    }
    Ok(match mirror::lookup(msg) {
        Some(v) => (v, true),
        None => (mirror::view_or_upload(msg)?, false),
    })
}

/// A host-arm open message (H11b, H11c), counted as a mirror hit or miss.
fn msg_view(msg: &[B]) -> DevResult<DevView<B>> {
    register_exit();
    let (v, hit) = checked_view(msg)?;
    if hit {
        OPEN_HIT.fetch_add(1, Ordering::Relaxed);
    } else {
        OPEN_MISS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(v)
}

/// The row combine on a device message view (a mirror hit has no upload).
pub(crate) fn rowcombine_view(mv: &DevView<B>, eq_row: &[E], m_rows: usize, m_cols: usize) -> DevResult<Vec<E>> {
    if m_rows >= MAX_DIM || m_cols >= MAX_DIM {
        return Err(DevErr::Shape("k5::rowcombine_view: rows or cols >= 2^31"));
    }
    if mv.len() != m_rows * m_cols || eq_row.len() != m_rows {
        return Err(DevErr::Shape("k5::rowcombine_view: shape"));
    }
    let eq = DevBuf::<E>::upload(eq_row, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(m_cols, Class::Work)?;
    inject(8)?;
    // SAFETY: `mv` holds m_rows * m_cols, `eq` m_rows E, `out` m_cols E.
    #[cfg(test)]
    let _rl = crate::gpu_ntt::restrict_test_lock();
    let rc = unsafe { ffi::zkml_1to1_k5_rowcombine(mv.ptr(), eq.ptr(), out.ptr_mut(), m_rows, m_cols, stream()) };
    rc_ok(rc, "k5::rowcombine")?;
    out.download()
}

/// Below this many message elements H11b declines and the pin body runs: the
/// device miss path is slower there (a bench: the device wins from nv 18).
pub const OPEN_HOST_MIN: usize = 1 << 18;

fn below_cutoff(n: usize) -> bool {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::cutoff_off() {
        return false;
    }
    n < OPEN_HOST_MIN
}

/// H11b (`open_ext`, the `None` arm of `gpu_msg`): the host `open_ext`
/// row-combine from `OPEN_HOST_MIN` elements, the cast opens included.
/// The second field is always `None`: the value stays on the host.
pub fn hook_open_v_host(
    msg: &[B],
    eq_row: &[E],
    eq_col: &[E],
    m_rows: usize,
    m_cols: usize,
) -> Option<(Vec<E>, Option<E>)> {
    let _ = eq_col;
    let n = m_rows.checked_mul(m_cols)?;
    if below_cutoff(n) || !pre_probe_ok() || msg.len() != n || eq_row.len() != m_rows || n == 0 {
        return None;
    }
    if m_rows >= MAX_DIM || m_cols >= MAX_DIM {
        return None;
    }
    let mut probe = TwinProbe::new("sub.1to1.k5.open_v_host");
    let v = probe.try_dev(|| {
        crate::profile::timed("sub.1to1.k5.open_v_host", || rowcombine_dev(msg, eq_row, m_rows, m_cols))
    });
    match v {
        Some(v) => Some((v, None)),
        None => {
            ffi::clear_error();
            None
        }
    }
}
