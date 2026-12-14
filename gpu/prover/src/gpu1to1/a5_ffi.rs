//! A5 FFI. Entry points `zkml_1to1_a5_<name>` live in
//! `cuda/1to1/a5_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. The wrappers check the length of every buffer.

use crate::gpu1to1::core::{DevElem, DevErr, DevResult, B, E, e_limbs};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a5_clear_error() -> i32;
    fn zkml_1to1_a5_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, s: *mut c_void) -> i32;
    fn zkml_1to1_a5_axpy(w: *mut u64, x: *const u64, off: usize, n: usize, c: *const u64, s: *mut c_void) -> i32;
    fn zkml_1to1_a5_add_at(w: *mut u64, idx: *const u64, v: *const u64, m: usize, s: *mut c_void) -> i32;
    fn zkml_1to1_a5_collapse_g(
        g: *mut u64,
        cols: *const *const u64,
        n_cols: usize,
        er: *const u64,
        len: usize,
        s: *mut c_void,
    ) -> i32;
    fn zkml_1to1_a5_dots_scratch(n_pairs: usize) -> usize;
    fn zkml_1to1_a5_dots(
        out: *mut u64,
        eqs: *const *const u64,
        cols: *const *const u64,
        n_pairs: usize,
        len: usize,
        scratch: *mut u64,
        s: *mut c_void,
    ) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a5_clear_error() }
}

fn rc(r: i32, at: &'static str) -> DevResult<()> {
    if r == 0 { Ok(()) } else { Err(DevErr::Cuda { rc: r, at }) }
}

/// The host copy of a read-only view.
pub(crate) fn download_view<T: DevElem>(v: &DevView<T>) -> DevResult<Vec<T>> {
    let bytes = v.len().checked_mul(T::BYTES).ok_or(DevErr::Shape("a5: view bytes overflow"))?;
    let mut h = vec![0u8; bytes];
    crate::gpu1to1::ak3_mem::note_d2h(bytes);
    // SAFETY: the view holds `bytes` device bytes; `h` holds `bytes` too.
    let r = unsafe {
        zkml_1to1_a5_d2h(h.as_mut_ptr() as *mut c_void, v.ptr() as *const c_void, bytes, Stream::main().raw())
    };
    rc(r, "a5::download_view")?;
    Ok(T::unpack(&h))
}

/// `w[off + i] += c * x[i]`.
pub(crate) fn axpy(w: &mut DevBuf<E>, off: usize, c: E, x: &DevView<E>) -> DevResult<()> {
    if off.checked_add(x.len()).map_or(true, |e| e > w.len()) {
        return Err(DevErr::Shape("a5::axpy: out of range"));
    }
    let cl = e_limbs(&c);
    // SAFETY: lengths checked above; both pointers are live device buffers;
    // `cl` holds EXT_D limbs and outlives the call (read on the host).
    rc(unsafe { zkml_1to1_a5_axpy(w.ptr_mut(), x.ptr(), off, x.len(), cl.as_ptr(), Stream::main().raw()) }, "a5::axpy")
}

/// `w[i] += v` for each `(i, v)`; indices unique and in range.
pub(crate) fn add_at(w: &mut DevBuf<E>, items: &[(usize, E)]) -> DevResult<()> {
    if items.is_empty() {
        return Ok(());
    }
    if items.iter().any(|&(i, _)| i >= w.len()) {
        return Err(DevErr::Shape("a5::add_at: index out of range"));
    }
    let idx: Vec<u64> = items.iter().map(|&(i, _)| i as u64).collect();
    let vals: Vec<E> = items.iter().map(|&(_, v)| v).collect();
    let di = DevBuf::upload(&idx, Class::Work)?;
    let dv = DevBuf::upload(&vals, Class::Work)?;
    // SAFETY: `di` and `dv` hold `items.len()` entries; indices are in range.
    rc(unsafe { zkml_1to1_a5_add_at(w.ptr_mut(), di.ptr(), dv.ptr(), items.len(), Stream::main().raw()) }, "a5::add_at")
}

fn ptr_table(ps: &[*const u64]) -> DevResult<DevBuf<u64>> {
    let v: Vec<u64> = ps.iter().map(|&p| p as u64).collect();
    DevBuf::upload(&v, Class::Work)
}

/// `g[i] = sum_s er[s] * cols[s][i]`.
pub(crate) fn collapse_g(cols: &[DevView<B>], er: &[E], len: usize) -> DevResult<DevBuf<E>> {
    if cols.len() > er.len() || cols.iter().any(|c| c.len() != len) {
        return Err(DevErr::Shape("a5::collapse_g: shape"));
    }
    let mut g = DevBuf::<E>::alloc(len, Class::Work)?;
    if len == 0 {
        return Ok(g);
    }
    let tab = ptr_table(&cols.iter().map(|c| c.ptr()).collect::<Vec<_>>())?;
    let der = DevBuf::upload(&er[..cols.len()], Class::Work)?;
    // SAFETY: `tab` holds `cols.len()` live column pointers of `len` each.
    let r = unsafe {
        zkml_1to1_a5_collapse_g(g.ptr_mut(), tab.ptr() as *const *const u64, cols.len(), der.ptr(), len, Stream::main().raw())
    };
    rc(r, "a5::collapse_g")?;
    Ok(g)
}

/// `out[p] = sum_i eqs[p][i] * cols[p][i]`, downloaded.
pub(crate) fn dots(pairs: &[(&DevView<E>, &DevView<B>)], len: usize) -> DevResult<Vec<E>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    if pairs.len() > 65535 || pairs.iter().any(|(e, c)| e.len() != len || c.len() != len) {
        return Err(DevErr::Shape("a5::dots: shape"));
    }
    let te = ptr_table(&pairs.iter().map(|(e, _)| e.ptr()).collect::<Vec<_>>())?;
    let tc = ptr_table(&pairs.iter().map(|(_, c)| c.ptr()).collect::<Vec<_>>())?;
    // SAFETY: pure size computation.
    let words = unsafe { zkml_1to1_a5_dots_scratch(pairs.len()) };
    let mut scratch = DevBuf::<u64>::alloc(words, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(pairs.len(), Class::Work)?;
    // SAFETY: `pairs.len()` live pointers of `len` each; scratch sized above.
    let r = unsafe {
        zkml_1to1_a5_dots(
            out.ptr_mut(),
            te.ptr() as *const *const u64,
            tc.ptr() as *const *const u64,
            pairs.len(),
            len,
            scratch.ptr_mut(),
            Stream::main().raw(),
        )
    };
    rc(r, "a5::dots")?;
    out.download()
}
