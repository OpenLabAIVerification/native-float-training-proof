//! A7: pads and masks (hooks H13-H15).
//!
//! Raw pad and mask draws stay on the host; their encode and hash may
//! move. H13 (pad combine), H14 (mask encode) and H15 (causal mask) are twins;
//! The pad draw itself (`fresh_pad`) stays on the host.
//! No twin touches the transcript; each clears the CUDA error before it
//! returns `None`.

use crate::gpu1to1::a7_ffi as ffi;
use crate::gpu1to1::core::{B, DevElem, DevErr, DevResult, Digest, E, EXT_D, TwinProbe};
use crate::gpu1to1::k2::{self, Class, DevBuf, Origin, SecretBuf, Stream};
use crate::gpu1to1::model::slab as ws;
use crate::gpu1to1::{k3, k5};

pub const KEYS: &[&str] = &["sub.1to1.a7.padcomb", "sub.1to1.a7.mask", "sub.1to1.a7.causal"];

/// H13 (`hash_pcs.rs`, first statement of `pad_row_combine`):
/// `out[j] = sum_i eq_row[i] * pad[i][j]`. `pad_cols == 0` (an open commitment)
/// and a bad shape return `None` before the probe, so the pin body runs as before.
pub fn hook_pad_combine(pad: &[B], m_rows: usize, pad_cols: usize, eq_row: &[E]) -> Option<Vec<E>> {
    if pad_cols == 0 || Some(pad.len()) != m_rows.checked_mul(pad_cols) || eq_row.len() < m_rows {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.a7.padcomb");
    let r = crate::profile::timed("sub.1to1.a7.padcomb", || {
        p.try_dev(|| padcomb_dev(pad, m_rows, pad_cols, &eq_row[..m_rows]))
    });
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// Gate mode (privacy gate): the device copy must hash to the host draw; a
/// difference counts `mismatched` and the twin falls back.
fn checked<T: DevElem>(s: SecretBuf<T>) -> DevResult<SecretBuf<T>> {
    if crate::gpu1to1::flags::gate_mode() && !s.check_against_host()? {
        return Err(DevErr::Shape("a7: device copy differs from the host draw"));
    }
    Ok(s)
}

fn padcomb_dev(pad: &[B], m_rows: usize, pad_cols: usize, eq_row: &[E]) -> DevResult<Vec<E>> {
    if k2::slab::ensure() && k2::slab::fits(&ws::a7_padcomb_ws(m_rows, pad_cols)) {
        return padcomb_slab(pad, m_rows, pad_cols, eq_row);
    }
    let sp = checked(SecretBuf::upload_fresh(pad, Origin::Stored)?)?;
    let eq = DevBuf::upload(eq_row, Class::Work)?.view();
    let pv = sp.view();
    let out = k3::restrict(&pv, &eq, m_rows, pad_cols, true, Stream::main());
    drop(pv);
    let out = SecretBuf::adopt(out?);
    if out.as_dev().len() != pad_cols {
        return Err(DevErr::Shape("a7::padcomb: output length"));
    }
    out.as_dev().download()
}

/// Runs `f` inside one slab region on stream `c`; the region is released
/// (scrubbed on `c` after every reader) on success and on error. A refused
/// release is a slab fault, so the proof fails.
fn in_region<R>(c: Stream, f: impl FnOnce() -> DevResult<R>) -> DevResult<R> {
    let region = k2::slab::Region::open(c)?;
    let r = f();
    let closed = region.close();
    let v = r?;
    closed?;
    Ok(v)
}

/// `ZKML_1TO1_SLAB` form (spec R-12, R-13): the pad goes up on the
/// compute stream into a slab region through the pinned ring; the kernel
/// reads it on stream 0, which waits for the upload; the region scrub waits
/// for that read.
fn padcomb_slab(pad: &[B], m_rows: usize, pad_cols: usize, eq_row: &[E]) -> DevResult<Vec<E>> {
    let (c, main) = (Stream::compute(), Stream::main());
    in_region(c, || {
        let sp = checked(SecretBuf::upload_on(pad, Origin::Stored, c)?)?;
        let eq = DevBuf::upload(eq_row, Class::Work)?.view();
        let pv = sp.view_on(main)?;
        let out = k3::restrict(&pv, &eq, m_rows, pad_cols, true, main);
        drop(pv);
        let out = SecretBuf::adopt_on(out?, main);
        if out.as_dev_on(main)?.len() != pad_cols {
            return Err(DevErr::Shape("a7::padcomb: output length"));
        }
        out.download_on(main)
    })
}

/// H14 (`hash_pcs.rs`, `fresh_mask_row`, after the host draw and its checks):
/// the mask row's codeword and Merkle levels. `m` is `eq_col.len()`. The
/// `EXT_D` coordinate rows go up as `SecretBuf`; a bad shape returns `None`
/// before the probe.
#[allow(clippy::type_complexity)]
pub fn hook_mask_encode(r: &[E], m: usize, n_enc: usize) -> Option<(Vec<E>, Vec<Vec<Digest>>)> {
    if m == 0 || r.len() < m || r.len() - m > m || Some(n_enc) != m.checked_mul(2) {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.a7.mask");
    let out = crate::profile::timed("sub.1to1.a7.mask", || p.try_dev(|| mask_dev(r, m, n_enc)));
    if out.is_none() {
        let _ = ffi::clear_error();
    }
    out
}

/// Zeroes a host copy of secret field elements (the stores are not elided).
fn scrub_elems(v: &mut [B]) {
    // SAFETY: `B` is a plain `u64` limb; the byte view covers exactly `v`.
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) };
    k2::scrub(bytes);
}

/// `[c0[a..b] | c1[a..b] | ...]`, `EXT_D` rows, coordinate 0 first.
fn split_rows(r: &[E], a: usize, b: usize) -> Vec<B> {
    (0..EXT_D).flat_map(|i| r[a..b].iter().map(move |x| crate::goldilocks::ext_coords(x)[i])).collect()
}

#[allow(clippy::type_complexity)]
fn mask_dev(r: &[E], m: usize, n_enc: usize) -> DevResult<(Vec<E>, Vec<Vec<Digest>>)> {
    if k2::slab::ensure() && k2::slab::fits(&ws::a7_mask_ws(m, r.len().saturating_sub(m), n_enc)) {
        return mask_slab(r, m, n_enc);
    }
    let pad_cols = r.len() - m;
    let mut msg_h = split_rows(r, 0, m);
    let msg = SecretBuf::upload_fresh(&msg_h, Origin::Fresh);
    scrub_elems(&mut msg_h);
    let msg = checked(msg?)?;
    let pad = if pad_cols > 0 {
        let mut pad_h = split_rows(r, m, r.len());
        let p = SecretBuf::upload_fresh(&pad_h, Origin::Fresh);
        scrub_elems(&mut pad_h);
        Some(checked(p?)?)
    } else {
        None
    };
    let (mv, pv) = (msg.view(), pad.as_ref().map(|p| p.view()));
    let enc = k5::encode_rows_dev(&mv, pv.as_ref(), EXT_D, m, pad_cols, n_enc);
    drop((mv, pv));
    let enc = SecretBuf::adopt(enc?);
    if enc.as_dev().len() != EXT_D * n_enc {
        return Err(DevErr::Shape("a7::mask: codeword length"));
    }
    let il = SecretBuf::adopt(interleave_dev(enc.as_dev(), n_enc)?);
    drop(enc);
    let leaves = k5::leaves_ext(il.as_dev(), k5::Hash::Keccak256)?;
    let levels = k5::levels(leaves, k5::Hash::Keccak256)?.download()?;
    let e = il.as_dev().download()?;
    Ok((e, levels))
}

/// `ZKML_1TO1_SLAB` form of `mask_dev`: `msg` and `pad` go up on the
/// compute stream into one slab region; the codeword interleave lands in the
/// same region; kernels run on stream 0.
#[allow(clippy::type_complexity)]
fn mask_slab(r: &[E], m: usize, n_enc: usize) -> DevResult<(Vec<E>, Vec<Vec<Digest>>)> {
    let (c, main) = (Stream::compute(), Stream::main());
    in_region(c, || {
        let pad_cols = r.len() - m;
        let mut msg_h = split_rows(r, 0, m);
        let msg = SecretBuf::upload_on(&msg_h, Origin::Fresh, c);
        scrub_elems(&mut msg_h);
        let msg = checked(msg?)?;
        let pad = if pad_cols > 0 {
            let mut pad_h = split_rows(r, m, r.len());
            let p = SecretBuf::upload_on(&pad_h, Origin::Fresh, c);
            scrub_elems(&mut pad_h);
            Some(checked(p?)?)
        } else {
            None
        };
        let mv = msg.view_on(main)?;
        let pv = match &pad {
            Some(p) => Some(p.view_on(main)?),
            None => None,
        };
        let enc = k5::encode_rows_dev(&mv, pv.as_ref(), EXT_D, m, pad_cols, n_enc);
        drop((mv, pv));
        let enc = SecretBuf::adopt_on(enc?, main);
        if enc.as_dev_on(main)?.len() != EXT_D * n_enc {
            return Err(DevErr::Shape("a7::mask: codeword length"));
        }
        let mut il = SecretBuf::<E>::alloc_on(n_enc, main)?;
        interleave_into(enc.as_dev_on(main)?, n_enc, il.as_dev_mut_on(main)?)?;
        drop(enc);
        let leaves = k5::leaves_ext(il.as_dev_on(main)?, k5::Hash::Keccak256)?;
        let levels = k5::levels(leaves, k5::Hash::Keccak256)?.download()?;
        let e = il.download_on(main)?;
        Ok((e, levels))
    })
}

/// Rows `e0`, `e1`, ... (EXT_D x n, row-major) into `n` extension elements
/// (Secret).
pub(crate) fn interleave_dev(rows: &DevBuf<B>, n: usize) -> DevResult<DevBuf<E>> {
    if rows.len() != EXT_D * n {
        return Err(DevErr::Shape("a7::interleave: rows are not EXT_D x n"));
    }
    let mut out = DevBuf::<E>::alloc(n, Class::Secret)?;
    if n == 0 {
        return Ok(out);
    }
    interleave_into(rows, n, &mut out)?;
    Ok(out)
}

/// As `interleave_dev`, into `out` (n elements).
fn interleave_into(rows: &DevBuf<B>, n: usize, out: &mut DevBuf<E>) -> DevResult<()> {
    if rows.len() != EXT_D * n || out.len() != n {
        return Err(DevErr::Shape("a7::interleave: rows are not EXT_D x n"));
    }
    if n == 0 {
        return Ok(());
    }
    // SAFETY: `rows` holds EXT_D n u64, `out` n E; the entry syncs stream 0.
    let rc = unsafe { ffi::zkml_1to1_a7_interleave(rows.ptr(), n, out.ptr_mut(), Stream::main().raw()) };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a7::interleave" });
    }
    Ok(())
}

/// H15 (`resident/attn/sound.rs`, the two `causal_mask_mle` calls). A wrong
/// arity returns `None` before the probe, so the pin assert fires as before.
pub fn hook_causal_mask(ns: usize, point: &[E]) -> Option<E> {
    if Some(point.len()) != ns.checked_mul(2) {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.a7.causal");
    let r = crate::profile::timed("sub.1to1.a7.causal", || p.try_dev(|| causal_dev(ns, point)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// `2^CAUSAL_MASK_MAGNITUDE_LOG2` as a canonical limb, from the pin's `pow2`.
pub(crate) fn causal_magnitude() -> u64 {
    let m: B = zkml_reduction::wide::pow2::<B>(zkml_reduction::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut b = [0u8; 8];
    <B as DevElem>::pack(&[m], &mut b);
    u64::from_le_bytes(b)
}

fn causal_dev(ns: usize, point: &[E]) -> DevResult<E> {
    let pt = DevBuf::upload(point, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(1, Class::Work)?;
    // SAFETY: `pt` holds `2 ns` E, `out` holds 1 E; the entry syncs stream 0.
    let rc = unsafe {
        ffi::zkml_1to1_a7_causal(pt.ptr(), ns, causal_magnitude(), out.ptr_mut(), Stream::main().raw())
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a7::causal" });
    }
    out.download()?.first().copied().ok_or(DevErr::Shape("a7::causal: empty output"))
}
