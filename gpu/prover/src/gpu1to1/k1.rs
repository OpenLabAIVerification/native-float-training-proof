//! K1: generic kernel library, host-callable ops.
//!
//! Each op checks its shapes, launches on `s`, syncs once and reads its device
//! error flag, so a fault becomes `Err` inside the op. Before any
//! `Err` the op clears the pending CUDA error. Ops draw nothing, absorb
//! nothing and create no census probe; scratch is zeroed before it is freed.
//! The device templates are `cuda/1to1/k1.cuh`. `histogram` is the only device
//! multiplicity count.

use crate::gpu1to1::core::{B, DevElem, DevErr, DevResult, E, EXT_D, S};
use crate::gpu1to1::k1_ffi as ffi;
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use std::ffi::c_void;

/// Field elements the ops accept: `B` and `E`.
pub trait FieldElem: DevElem {}
impl FieldElem for B {}
impl FieldElem for E {}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapOp {
    Neg = 0,
    Square = 1,
    AddC = 2,
    SubC = 3,
    MulC = 4,
    CSub = 5,
    LiftBase = 6,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    /// a*b + c
    MulAddC = 3,
    /// a + c*b
    AxpyC = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanKind {
    SumIncl,
    SumExcl,
    ProdIncl,
    ProdExcl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroPolicy {
    Error,
    ZeroToZero,
}

/// `Err(e)` after clearing any pending CUDA error.
fn fail<T>(e: DevErr) -> DevResult<T> {
    let _ = ffi::clear_error();
    Err(e)
}

fn cuda(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { fail(DevErr::Cuda { rc, at }) }
}

fn k2<T>(r: DevResult<T>) -> DevResult<T> {
    match r {
        Ok(v) => Ok(v),
        Err(e) => fail(e),
    }
}

fn same(a: usize, b: usize, why: &'static str) -> DevResult<()> {
    if a == b { Ok(()) } else { fail(DevErr::Shape(why)) }
}

fn finish(s: Stream, at: &'static str) -> DevResult<()> {
    match s.sync() {
        Ok(()) => Ok(()),
        Err(e) => fail(DevErr::Cuda { rc: e.rc(), at }),
    }
}

/// A one-word device error flag.
struct Flag(DevBuf<u32>);

impl Flag {
    fn new() -> DevResult<Self> {
        k2(DevBuf::<u32>::zeroed(1, Class::Work)).map(Flag)
    }
    fn ptr(&mut self) -> *mut i32 {
        self.0.ptr_mut() as *mut i32
    }
    /// The flag word, after the op's sync.
    fn read(&self) -> DevResult<u32> {
        let v = k2(self.0.download())?;
        Ok(v.first().copied().unwrap_or(1))
    }
}

/// Scratch from K2 (`Class::Work`), zeroed before it is freed.
struct Scratch {
    buf: Option<DevBuf<u64>>,
    bytes: usize,
}

impl Scratch {
    fn new(n: usize, elem: usize) -> DevResult<Self> {
        // SAFETY: a pure host function of two integers.
        let bytes = unsafe { ffi::zkml_1to1_k1_scratch_bytes(n, elem) };
        if bytes == 0 {
            return Ok(Scratch { buf: None, bytes });
        }
        let buf = k2(DevBuf::<u64>::alloc(bytes.div_ceil(8), Class::Work))?;
        Ok(Scratch { buf: Some(buf), bytes })
    }
    fn ptr(&mut self) -> *mut u64 {
        match self.buf.as_mut() {
            Some(b) => b.ptr_mut(),
            None => std::ptr::null_mut(),
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let p = self.ptr() as *mut c_void;
        // SAFETY: `p` is null or a live block of at least `bytes` bytes.
        let rc = unsafe { ffi::zkml_1to1_k1_zero(p, self.bytes, Stream::main().raw()) };
        if rc != 0 {
            let _ = ffi::clear_error();
        }
    }
}

fn is_ext<T: DevElem>(at: &'static str) -> DevResult<bool> {
    match T::BYTES {
        8 => Ok(false),
        x if x == E::BYTES => Ok(true),
        _ => fail(DevErr::Shape(at)),
    }
}

/// The canonical limbs of one field element (coordinates above 0 are 0 for `B`).
fn limbs<T: DevElem>(c: T) -> S {
    let mut b = [0u8; 8 * EXT_D];
    let n = T::BYTES.min(8 * EXT_D);
    T::pack(std::slice::from_ref(&c), &mut b[..n]);
    std::array::from_fn(|i| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[8 * i..8 * i + 8]);
        u64::from_le_bytes(w)
    })
}

pub fn map<T: FieldElem>(op: MapOp, x: &DevView<T>, c: T, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.map";
    if op == MapOp::LiftBase {
        return fail(DevErr::Shape("k1::map LiftBase changes the type: use k1::lift"));
    }
    let ext = is_ext::<T>("k1::map: element is not B or E")?;
    same(x.len(), out.len(), "k1::map: length differs")?;
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let cl = limbs(c);
    let (xp, op_, sr, cp) = (x.ptr(), op as u32, s.raw(), cl.as_ptr());
    let o = out.ptr_mut();
    // SAFETY: x and out hold n elements of T on the device; cp holds EXT_D u64.
    let rc = ffi::call(|| unsafe {
        if ext { ffi::zkml_1to1_k1_map_e(op_, xp, cp, o, n, sr) } else { ffi::zkml_1to1_k1_map_b(op_, xp, cl[0], o, n, sr) }
    });
    cuda(rc, AT)?;
    finish(s, AT)
}

pub fn lift(x: &DevView<B>, out: &mut DevBuf<E>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.lift";
    same(x.len(), out.len(), "k1::lift: length differs")?;
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let (xp, o, sr) = (x.ptr(), out.ptr_mut(), s.raw());
    // SAFETY: x holds n B, out n E.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_lift(xp, o, n, sr) });
    cuda(rc, AT)?;
    finish(s, AT)
}

pub fn zip<T: FieldElem>(op: ZipOp, a: &DevView<T>, b: &DevView<T>, c: T, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.zip";
    let ext = is_ext::<T>("k1::zip: element is not B or E")?;
    same(a.len(), b.len(), "k1::zip: length differs")?;
    same(a.len(), out.len(), "k1::zip: length differs")?;
    let n = a.len();
    if n == 0 {
        return Ok(());
    }
    let cl = limbs(c);
    let (ap, bp, op_, sr, o, cp) = (a.ptr(), b.ptr(), op as u32, s.raw(), out.ptr_mut(), cl.as_ptr());
    // SAFETY: a, b and out hold n elements of T; cp holds EXT_D u64.
    let rc = ffi::call(|| unsafe {
        if ext {
            ffi::zkml_1to1_k1_zip_e(op_, ap, bp, cp, o, n, sr)
        } else {
            ffi::zkml_1to1_k1_zip_b(op_, ap, bp, cl[0], o, n, sr)
        }
    });
    cuda(rc, AT)?;
    finish(s, AT)
}

pub fn zip_base_ext(op: ZipOp, a: &DevView<B>, b: &DevView<E>, c: E, out: &mut DevBuf<E>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.zip_base_ext";
    same(a.len(), b.len(), "k1::zip_base_ext: length differs")?;
    same(a.len(), out.len(), "k1::zip_base_ext: length differs")?;
    let n = a.len();
    if n == 0 {
        return Ok(());
    }
    let cl = limbs(c);
    let (ap, bp, op_, sr, o, cp) = (a.ptr(), b.ptr(), op as u32, s.raw(), out.ptr_mut(), cl.as_ptr());
    // SAFETY: a holds n B, b and out n E; cp holds EXT_D u64.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_zip_be(op_, ap, bp, cp, o, n, sr) });
    cuda(rc, AT)?;
    finish(s, AT)
}

pub fn scan<T: FieldElem>(k: ScanKind, x: &DevView<T>, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.scan";
    let ext = is_ext::<T>("k1::scan: element is not B or E")?;
    same(x.len(), out.len(), "k1::scan: length differs")?;
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let kind = match k {
        ScanKind::SumIncl => 0,
        ScanKind::SumExcl => 1,
        ScanKind::ProdIncl => 2,
        ScanKind::ProdExcl => 3,
    };
    let mut sc = Scratch::new(n, T::BYTES)?;
    let (xp, o, sp, sr) = (x.ptr(), out.ptr_mut(), sc.ptr(), s.raw());
    // SAFETY: x and out hold n T; the scratch holds scratch_bytes(n, T) bytes.
    let rc = ffi::call(|| unsafe {
        if ext {
            ffi::zkml_1to1_k1_scan_e(kind, xp, o, n, sp, sr)
        } else {
            ffi::zkml_1to1_k1_scan_b(kind, xp, o, n, sp, sr)
        }
    });
    cuda(rc, AT)?;
    finish(s, AT)
}

pub fn scan_u64(exclusive: bool, x: &DevView<u64>, out: &mut DevBuf<u64>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.scan_u64";
    same(x.len(), out.len(), "k1::scan_u64: length differs")?;
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let mut sc = Scratch::new(n, 8)?;
    let (xp, o, sp, sr) = (x.ptr(), out.ptr_mut(), sc.ptr(), s.raw());
    // SAFETY: x and out hold n u64; the scratch is sized for n.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_scan_u64(i32::from(exclusive), xp, o, n, sp, sr) });
    cuda(rc, AT)?;
    finish(s, AT)
}

/// `out[k]` = sum of `x[offsets[k] .. offsets[k+1])`; offsets has k + 1 words.
pub fn seg_sum<T: FieldElem>(x: &DevView<T>, offsets: &DevView<u64>, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.seg_sum";
    let ext = is_ext::<T>("k1::seg_sum: element is not B or E")?;
    same(offsets.len(), out.len() + 1, "k1::seg_sum: offsets.len() != out.len() + 1")?;
    let n_seg = out.len();
    if n_seg == 0 {
        return Ok(());
    }
    let mut f = Flag::new()?;
    let (xp, n, op, o, fp, sr) = (x.ptr(), x.len(), offsets.ptr(), out.ptr_mut(), f.ptr(), s.raw());
    // SAFETY: offsets hold n_seg + 1 words, out n_seg T; offsets checked on device.
    let rc = ffi::call(|| unsafe {
        if ext {
            ffi::zkml_1to1_k1_seg_sum_e(xp, n, op, n_seg, o, fp, sr)
        } else {
            ffi::zkml_1to1_k1_seg_sum_b(xp, n, op, n_seg, o, fp, sr)
        }
    });
    cuda(rc, AT)?;
    finish(s, AT)?;
    if f.read()? != 0 {
        return fail(DevErr::Shape("k1::seg_sum: offsets not monotone or past x"));
    }
    Ok(())
}

/// Per-row sum with a u128 accumulator (A1a uses it for the `denom` sum). A
/// row sum over `u64::MAX` is `DevErr::Shape("row sum over u64::MAX")`.
pub fn seg_sum_u64_wide(x: &DevView<u64>, offsets: &DevView<u64>, out: &mut DevBuf<u64>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.seg_sum_u64_wide";
    same(offsets.len(), out.len() + 1, "k1::seg_sum_u64_wide: offsets.len() != out.len() + 1")?;
    let n_seg = out.len();
    if n_seg == 0 {
        return Ok(());
    }
    let mut f = Flag::new()?;
    let (xp, n, op, o, fp, sr) = (x.ptr(), x.len(), offsets.ptr(), out.ptr_mut(), f.ptr(), s.raw());
    // SAFETY: as seg_sum.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_seg_sum_u64_wide(xp, n, op, n_seg, o, fp, sr) });
    cuda(rc, AT)?;
    finish(s, AT)?;
    let v = f.read()?;
    if v & 2 != 0 {
        return fail(DevErr::Shape("k1::seg_sum_u64_wide: offsets not monotone or past x"));
    }
    if v != 0 {
        return fail(DevErr::Shape("row sum over u64::MAX"));
    }
    Ok(())
}

pub fn sum<T: FieldElem>(x: &DevView<T>, s: Stream) -> DevResult<T> {
    const AT: &str = "k1.sum";
    let ext = is_ext::<T>("k1::sum: element is not B or E")?;
    let n = x.len();
    let mut out = k2(DevBuf::<T>::zeroed(1, Class::Work))?;
    let mut sc = Scratch::new(n, T::BYTES)?;
    let (xp, o, sp, sr) = (x.ptr(), out.ptr_mut(), sc.ptr(), s.raw());
    // SAFETY: x holds n T, out one T, the scratch is sized for n.
    let rc = ffi::call(|| unsafe {
        if ext { ffi::zkml_1to1_k1_sum_e(xp, n, o, sp, sr) } else { ffi::zkml_1to1_k1_sum_b(xp, n, o, sp, sr) }
    });
    cuda(rc, AT)?;
    finish(s, AT)?;
    match k2(out.download())?.first() {
        Some(v) => Ok(*v),
        None => fail(DevErr::Shape("k1::sum: empty download")),
    }
}

fn elem_code<T: DevElem>(at: &'static str) -> DevResult<u32> {
    match T::BYTES {
        1 | 4 | 8 | 16 | 24 | 32 => Ok(T::BYTES as u32),
        _ => fail(DevErr::Shape(at)),
    }
}

/// `out[i] = src[idx[i]]`. An index past `src` is `DevErr::Shape` (no read).
pub fn gather<T: DevElem>(src: &DevView<T>, idx: &DevView<u32>, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.gather";
    let el = elem_code::<T>("k1::gather: element size not 1, 4, 8, 16, 24 or 32")?;
    same(idx.len(), out.len(), "k1::gather: idx.len() != out.len()")?;
    let n = idx.len();
    if n == 0 {
        return Ok(());
    }
    let mut f = Flag::new()?;
    let (sp, sl, ip, o, fp, sr) = (src.ptr(), src.len(), idx.ptr(), out.ptr_mut(), f.ptr(), s.raw());
    // SAFETY: idx holds n u32, out n T; each index is checked against src.len().
    let rc = ffi::call(|| unsafe {
        ffi::zkml_1to1_k1_gather(el, sp as *const c_void, sl, ip as *const u32, o as *mut c_void, n, fp, sr)
    });
    cuda(rc, AT)?;
    finish(s, AT)?;
    if f.read()? != 0 {
        return fail(DevErr::Shape("k1::gather: index out of range"));
    }
    Ok(())
}

/// `out[idx[i]] = src[i]`. An index past `out` is `DevErr::Shape`; in gate mode
/// a duplicate index is too.
pub fn scatter<T: DevElem>(src: &DevView<T>, idx: &DevView<u32>, out: &mut DevBuf<T>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.scatter";
    let el = elem_code::<T>("k1::scatter: element size not 1, 4, 8, 16, 24 or 32")?;
    same(idx.len(), src.len(), "k1::scatter: idx.len() != src.len()")?;
    let n = idx.len();
    if n == 0 {
        return Ok(());
    }
    let mut mark = if crate::gpu1to1::flags::gate_mode() {
        Some(k2(DevBuf::<u32>::zeroed(out.len().max(1), Class::Work))?)
    } else {
        None
    };
    let mut f = Flag::new()?;
    let mp = match mark.as_mut() {
        Some(m) => m.ptr_mut() as *mut u32,
        None => std::ptr::null_mut(),
    };
    let (sp, ip, ol, fp, sr) = (src.ptr(), idx.ptr(), out.len(), f.ptr(), s.raw());
    let o = out.ptr_mut();
    // SAFETY: src and idx hold n elements; each index is checked against out.len().
    let rc = ffi::call(|| unsafe {
        ffi::zkml_1to1_k1_scatter(el, sp as *const c_void, ip as *const u32, o as *mut c_void, ol, n, mp, fp, sr)
    });
    cuda(rc, AT)?;
    finish(s, AT)?;
    if f.read()? != 0 {
        return fail(DevErr::Shape("k1::scatter: index out of range or duplicate"));
    }
    Ok(())
}

/// Montgomery batch inverse. `Error`: any zero is `DevErr::Shape("inverse of
/// zero")`, the inputs where the pin returns `None`. `ZeroToZero`: 0 maps to 0.
/// `mask[i] == 0`: `out[i] = 0` and `x[i]` is not read.
pub fn batch_inverse<T: FieldElem>(
    x: &DevView<T>,
    mask: Option<&DevView<u8>>,
    z: ZeroPolicy,
    out: &mut DevBuf<T>,
    s: Stream,
) -> DevResult<()> {
    const AT: &str = "k1.batch_inverse";
    let ext = is_ext::<T>("k1::batch_inverse: element is not B or E")?;
    same(x.len(), out.len(), "k1::batch_inverse: length differs")?;
    if let Some(m) = mask {
        same(m.len(), x.len(), "k1::batch_inverse: mask length differs")?;
    }
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let z2z = i32::from(z == ZeroPolicy::ZeroToZero);
    let mut f = Flag::new()?;
    let mp = mask.map_or(std::ptr::null(), |m| m.ptr() as *const u8);
    let (xp, o, fp, sr) = (x.ptr(), out.ptr_mut(), f.ptr(), s.raw());
    // SAFETY: x and out hold n T, mask (if any) n bytes.
    let rc = ffi::call(|| unsafe {
        if ext {
            ffi::zkml_1to1_k1_batch_inverse_e(xp, mp, o, n, z2z, fp, sr)
        } else {
            ffi::zkml_1to1_k1_batch_inverse_b(xp, mp, o, n, z2z, fp, sr)
        }
    });
    cuda(rc, AT)?;
    finish(s, AT)?;
    if f.read()? != 0 {
        return fail(DevErr::Shape("inverse of zero"));
    }
    Ok(())
}

/// The host op of the device count `k1::histogram_u32` (A1b, A2c). `counts` has
/// `n_bins` entries; the op ADDS to it, so the caller zeroes it first. A key
/// `>= n_bins` is `DevErr::Shape`.
pub fn histogram(keys: &DevView<u32>, n_bins: usize, counts: &mut DevBuf<u64>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.histogram";
    if n_bins > u32::MAX as usize {
        return fail(DevErr::Shape("k1::histogram: n_bins above 2^32 - 1"));
    }
    same(counts.len(), n_bins, "k1::histogram: counts.len() != n_bins")?;
    let n = keys.len();
    if n == 0 {
        return Ok(());
    }
    let mut f = Flag::new()?;
    let (kp, c, fp, sr) = (keys.ptr() as *const u32, counts.ptr_mut(), f.ptr(), s.raw());
    // SAFETY: keys hold n u32, counts n_bins u64; every key is checked.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_histogram(kp, n, c, n_bins, fp, sr) });
    cuda(rc, AT)?;
    finish(s, AT)?;
    if f.read()? != 0 {
        return fail(DevErr::Shape("k1::histogram: key out of range"));
    }
    Ok(())
}

/// Counts (u64) to field elements, for multiplicity columns (`B::from(u64)`).
pub fn counts_to_field(counts: &DevView<u64>, out: &mut DevBuf<B>, s: Stream) -> DevResult<()> {
    const AT: &str = "k1.counts_to_field";
    same(counts.len(), out.len(), "k1::counts_to_field: length differs")?;
    let n = counts.len();
    if n == 0 {
        return Ok(());
    }
    let (cp, o, sr) = (counts.ptr(), out.ptr_mut(), s.raw());
    // SAFETY: counts and out hold n words.
    let rc = ffi::call(|| unsafe { ffi::zkml_1to1_k1_counts_to_field(cp, o, n, sr) });
    cuda(rc, AT)?;
    finish(s, AT)
}
