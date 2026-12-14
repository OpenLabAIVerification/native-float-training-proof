//! A2a: the lean cast with 8 padded slots (hooks H22, H23). The hook sites
//! route by `committed_cast_lean::slots(p).0.len()`: 8 -> A2a, 16 -> A2b, any
//! other count -> host. The twin checks the
//! route again and refuses with `DevErr::Shape`, so a mis-routed call runs the
//! pin body.
//!
//! H22 (`hook_witness`): the honest witness on the device, columns downloaded
//! and published to the mirror. H23 (`hook_zerocheck`): see `zc0`. H38
//! (`hook_cast_blocked`): the per-block operand cast, in `castblk`.

use crate::committed_cast_lean::{layout, pair_of, slots, Alphabet, Layout, LeanParams, LeanWitness};
use crate::dyadic::Dyadic;
use crate::gpu1to1::a2a_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B, E};
use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
use crate::gpu1to1::mirror;
use crate::sumcheck_ext::Sumcheck3ExtProof;
use crate::transcript::Transcript;
use rayon::prelude::*;

mod castblk;
#[cfg(test)]
pub(crate) use castblk::twin as cb_twin;
pub use castblk::hook_cast_blocked;

pub const KEYS: &[&str] = &["sub.1to1.a2a.witness", "sub.1to1.a2a.zc0", "sub.1to1.a2a.cast_blocked"];

/// The padded slot count of this twin.
const LANE_SLOTS: usize = 8;
/// Longest limb group the kernels take (`A2A_MAX_LIMBS`).
const MAX_LIMBS: usize = 8;
/// Same chunk as the pin's `WIT_CHUNK`.
const CHUNK: usize = 1 << 14;

/// One limb group as the kernel reads it (`A2aGroup`). `count = 0`: none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Group {
    pub base: i32,
    pub count: i32,
    pub widths: [u8; MAX_LIMBS],
}

/// The witness descriptor (`A2aWitDesc` in `cuda/1to1/a2a_witness.cu`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WitDesc {
    pub pow2f: u64,
    pub woff: i64,
    pub t: i64,
    pub hb: i64,
    pub w_bits: i32,
    pub n_cols: i32,
    pub u_col: i32,
    pub v_col: i32,
    pub u_limb: Group,
    pub v_limb: Group,
    pub w_limb: Group,
}

/// Host scalars and tables for one call.
pub(crate) struct Prep {
    pub desc: WitDesc,
    pub lay: Layout,
    pub codes: Vec<u8>,
    /// 256 x `(a, q)`; `q = 0` where `pair_of` refuses.
    pub pairs: Vec<i64>,
}

fn group(g: &Option<(usize, Vec<u32>)>) -> DevResult<Group> {
    let mut out = Group::default();
    if let Some((base, ws)) = g {
        if ws.len() > MAX_LIMBS {
            return Err(DevErr::Shape("a2a: limb group > 8"));
        }
        out.base = i32::try_from(*base).map_err(|_| DevErr::Shape("a2a: column index"))?;
        out.count = ws.len() as i32;
        for (k, &w) in ws.iter().enumerate() {
            out.widths[k] = u8::try_from(w).map_err(|_| DevErr::Shape("a2a: limb width"))?;
        }
    }
    Ok(out)
}

fn i64_of(v: i128) -> DevResult<i64> {
    i64::try_from(v).map_err(|_| DevErr::Shape("a2a: constant over i64"))
}

fn col_of(c: Option<usize>) -> DevResult<i32> {
    match c {
        None => Ok(-1),
        Some(c) => i32::try_from(c).map_err(|_| DevErr::Shape("a2a: column index")),
    }
}

/// The route and shape checks of both hooks: fp8, scaled, 8 padded slots.
fn lane_shape(p: &LeanParams) -> DevResult<()> {
    if !p.supported() {
        return Err(DevErr::Shape("a2a: unsupported params"));
    }
    if p.alphabet != Alphabet::Fp8 {
        return Err(DevErr::Shape("a2a: not fp8"));
    }
    if slots(p).0.len() != LANE_SLOTS {
        return Err(DevErr::Shape("slots != 8"));
    }
    if p.row_halfulp() {
        return Err(DevErr::Shape("a2a: row regime"));
    }
    Ok(())
}

/// Host prep: refusals where the pin refuses or this twin does not serve, the
/// codes, the 256-row pair table (the pin `pair_of`) and the descriptor.
pub(crate) fn prep<T: Dyadic>(wide: &[B], out: &[T], p: &LeanParams) -> DevResult<Prep> {
    lane_shape(p)?;
    if wide.len() != out.len() {
        return Err(DevErr::Shape("a2a: length mismatch"));
    }
    if T::LEAN_ALPHABET != Some(Alphabet::Fp8) || T::table_bits() != Some(8) {
        return Err(DevErr::Shape("a2a: target is not an 8-bit fp8 code"));
    }
    let n = wide.len();
    if n == 0 {
        return Err(DevErr::Shape("a2a: n = 0"));
    }
    if n as u64 >= 1u64 << 32 {
        return Err(DevErr::Shape("a2a: n >= 2^32"));
    }
    let codes: Option<Vec<u8>> = out
        .par_chunks(CHUNK)
        .map(|ch| {
            ch.iter()
                .map(|&x| {
                    let c = x.to_bits();
                    if c < 256 && T::from_bits(c) == x { Some(c as u8) } else { None }
                })
                .collect::<Option<Vec<u8>>>()
        })
        .collect::<Option<Vec<Vec<u8>>>>()
        .map(|v| v.concat());
    let codes = codes.ok_or(DevErr::Shape("a2a: non-canonical target"))?;
    let mut pairs = vec![0i64; 512];
    for c in 0..256u32 {
        if let Some((a, q)) = pair_of(T::from_bits(c), p) {
            pairs[2 * c as usize] = i64_of(a)?;
            pairs[2 * c as usize + 1] = i64_of(q)?;
        }
    }
    let lay = layout(p);
    let desc = WitDesc {
        pow2f: crate::spec_gl::to_u64(crate::wide::pow2::<B>(p.frac_bits as i32)),
        woff: i64_of(p.woff())?,
        t: i64_of(p.t())?,
        hb: i64_of(p.hb())?,
        w_bits: p.w_bits() as i32,
        n_cols: i32::try_from(lay.n_cols).map_err(|_| DevErr::Shape("a2a: column count"))?,
        u_col: col_of(lay.u_col)?,
        v_col: col_of(lay.v_col)?,
        u_limb: group(&lay.u_limb)?,
        v_limb: group(&lay.v_limb)?,
        w_limb: group(&lay.w_limb)?,
    };
    Ok(Prep { desc, lay, codes, pairs })
}

/// Device-test fault points. The thread-local exists only in tests.
pub(crate) mod fault {
    pub const NONE: u8 = 0;
    pub const UPLOAD: u8 = 1;
    pub const LAUNCH: u8 = 2;
    pub const DERR: u8 = 3;
    pub const DOWNLOAD: u8 = 4;
    pub const PUBLISH: u8 = 5;
    pub const ZC_UPLOAD: u8 = 6;
    pub const ZC_ROUND0: u8 = 7;
    pub const ZC_TAIL: u8 = 8;
    pub const CB_UPLOAD: u8 = 9;
    pub const CB_LAUNCH: u8 = 10;
    pub const CB_FLAG: u8 = 11;
    pub const CB_DOWNLOAD: u8 = 12;
    pub const CB_WRAP: u8 = 13;
    #[cfg(test)]
    thread_local! {
        pub static AT: std::cell::Cell<u8> = const { std::cell::Cell::new(NONE) };
    }
    #[cfg(test)]
    pub fn set(at: u8) {
        AT.with(|c| c.set(at));
    }
}

#[inline]
fn fault(#[allow(unused_variables)] at: u8) -> DevResult<()> {
    #[cfg(test)]
    if fault::AT.with(|c| c.get()) == at {
        return Err(DevErr::Cuda { rc: -100, at: "a2a: test fault" });
    }
    Ok(())
}

fn cuda(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

/// The device witness: the columns (host copies, plus their device buffers to
/// publish) and the ascending exception list.
pub(crate) fn device_witness<T: Dyadic>(
    wide: &[B],
    out: &[T],
    p: &LeanParams,
) -> DevResult<(LeanWitness, Vec<DevBuf<B>>)> {
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    let pr = prep(wide, out, p)?;
    let n = wide.len();
    fault(fault::UPLOAD)?;
    let d_wide = mirror::view_or_upload(wide)?;
    let d_codes = DevBuf::<u8>::upload(&pr.codes, Class::Work)?;
    let d_pairs = DevBuf::<i64>::upload(&pr.pairs, Class::Work)?;
    let mut cols: Vec<DevBuf<B>> = Vec::with_capacity(pr.lay.n_cols);
    for _ in 0..pr.lay.n_cols {
        cols.push(DevBuf::<B>::alloc(n, Class::Persist)?);
    }
    let ptrs: Vec<u64> = cols.iter_mut().map(|c| c.ptr_mut() as u64).collect();
    let d_ptrs = DevBuf::<u64>::upload(&ptrs, Class::Work)?;
    let mut d_sat = DevBuf::<u8>::alloc(n, Class::Work)?;
    let mut d_err = DevBuf::<u32>::alloc(1, Class::Work)?;
    fault(fault::LAUNCH)?;
    // SAFETY: every pointer is a live device buffer of the read size.
    let rc = unsafe {
        ffi::zkml_1to1_a2a_witness(
            d_wide.ptr(),
            d_codes.ptr() as *const u8,
            d_pairs.ptr() as *const i64,
            &pr.desc,
            d_ptrs.ptr() as *const *mut u64,
            d_sat.ptr_mut() as *mut u8,
            d_err.ptr_mut() as *mut u32,
            n,
            Stream::main().raw(),
        )
    };
    cuda(rc, "a2a: witness launch")?;
    let err = d_err.download()?;
    fault(fault::DERR)?;
    if err.first() != Some(&0) {
        return Err(DevErr::Shape("a2a: refused"));
    }
    fault(fault::DOWNLOAD)?;
    let mut host = Vec::with_capacity(cols.len());
    for c in &cols {
        host.push(c.download()?);
    }
    let sat = d_sat.download()?;
    let exceptions: Vec<usize> = sat
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(k, ch)| ch.iter().enumerate().filter(|(_, s)| **s != 0).map(|(j, _)| k * CHUNK + j).collect::<Vec<_>>())
        .collect::<Vec<_>>()
        .concat();
    fault(fault::PUBLISH)?;
    Ok((LeanWitness { cols: host, exceptions }, cols))
}

/// One mirror scope per cast site, K2 on only: every entry any twin
/// publishes inside `prove_lean_cast` (cast input, columns, K5 messages) dies
/// with the site, so a freed host `Vec` leaves no key for a later reuse.
pub fn site_scope() -> Option<mirror::MirrorScope> {
    crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K2).then(|| mirror::scope("ccl.site"))
}

/// Publish each column while the arena is under its cap; drop the rest.
fn publish_cols(wit: &LeanWitness, bufs: Vec<DevBuf<B>>) {
    for (c, b) in bufs.into_iter().enumerate() {
        if k2::in_use_bytes() <= k2::cap_bytes() {
            mirror::publish(&wit.cols[c], b);
        }
    }
}

/// H22 (`committed_cast_lean.rs`, first statement of `build_witness`). Outer
/// `None`: the pin body. Never `Some(None)`.
pub fn hook_witness<T: Dyadic>(wide: &[B], out: &[T], p: &LeanParams) -> Option<Option<LeanWitness>> {
    let mut probe = TwinProbe::new("sub.1to1.a2a.witness");
    let r = probe.try_dev(|| crate::profile::timed("sub.1to1.a2a.witness", || device_witness(wide, out, p)));
    match r {
        Some((wit, bufs)) => {
            publish_cols(&wit, bufs);
            if crate::gpu1to1::flags::gate_mode() {
                let s = slots(p).0.len();
                eprintln!(
                    "[1TO1-A2A] n={} f={} regime=scaled cols={} slots={} exc={}",
                    wide.len(),
                    p.frac_bits,
                    wit.cols.len(),
                    s,
                    wit.exceptions.len()
                );
            }
            Some(Some(wit))
        }
        None => {
            ffi::clear_error();
            None
        }
    }
}

/// The row source of the zero-check kernels (`A2aZcCtx`). Every pointer is a
/// device column of `n` elements; `u` is null on a limbed layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ZcCtx {
    pub eq: *const u64,
    pub keep: *const u64,
    pub w: *const u64,
    pub a: *const u64,
    pub q: *const u64,
    pub u: *const u64,
    pub limb: [*const u64; MAX_LIMBS],
    pub pw: [u64; MAX_LIMBS],
    pub n_limbs: i32,
    pub pad_: i32,
    pub hb: u64,
}

/// The kernel context. `col(c)` gives the device view of column `c`; only
/// `W`, `A`, `Q` and `U` (or its limbs) are asked for. The views are returned
/// so the caller keeps them alive while the context is in use.
pub(crate) fn zc_ctx(
    lay: &Layout,
    p: &LeanParams,
    eq: &mirror::DevView<E>,
    keep: &mirror::DevView<B>,
    mut col: impl FnMut(usize) -> DevResult<mirror::DevView<B>>,
) -> DevResult<(ZcCtx, Vec<mirror::DevView<B>>)> {
    use crate::committed_cast_lean::{L_A, L_Q, L_W};
    let (w, a, q) = (col(L_W)?, col(L_A)?, col(L_Q)?);
    let mut c = ZcCtx {
        eq: eq.ptr(),
        keep: keep.ptr(),
        w: w.ptr(),
        a: a.ptr(),
        q: q.ptr(),
        u: std::ptr::null(),
        limb: [std::ptr::null(); MAX_LIMBS],
        pw: [0; MAX_LIMBS],
        n_limbs: 0,
        pad_: 0,
        hb: crate::spec_gl::to_u64(crate::committed_cast_lean::embed_i128(p.hb())),
    };
    let mut held = vec![w, a, q];
    match (lay.u_col, &lay.u_limb) {
        (Some(u), _) => {
            let v = col(u)?;
            c.u = v.ptr();
            held.push(v);
        }
        (None, Some((base, ws))) => {
            if ws.len() > MAX_LIMBS {
                return Err(DevErr::Shape("a2a: limb group > 8"));
            }
            let mut sh = 0u32;
            for (j, &w) in ws.iter().enumerate() {
                if sh >= 64 {
                    return Err(DevErr::Shape("a2a: limb shift"));
                }
                let v = col(base + j)?;
                c.limb[j] = v.ptr();
                c.pw[j] = crate::spec_gl::to_u64(B::from(1u64 << sh));
                held.push(v);
                sh += w;
            }
            c.n_limbs = ws.len() as i32;
        }
        (None, None) => return Err(DevErr::Shape("a2a: no U")),
    }
    let n = eq.len();
    if keep.len() != n || held.iter().any(|v| v.len() != n) {
        return Err(DevErr::Shape("a2a: zc operand length"));
    }
    Ok((c, held))
}

/// `keep` on the device: 1, and 0 at each exception.
pub(crate) fn keep_dev(n: usize, exceptions: &[usize]) -> DevResult<mirror::DevView<B>> {
    let idx: Vec<u32> = exceptions
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| DevErr::Shape("a2a: exception index")))
        .collect::<DevResult<_>>()?;
    let d_idx = DevBuf::<u32>::upload(&idx, Class::Work)?;
    let mut keep = DevBuf::<B>::alloc(n, Class::Work)?;
    let mut d_err = DevBuf::<u32>::alloc(1, Class::Work)?;
    // SAFETY: keep holds n elements, d_idx holds idx.len(), d_err one u32.
    let rc = unsafe {
        ffi::zkml_1to1_a2a_keep(
            keep.ptr_mut(),
            n,
            d_idx.ptr() as *const u32,
            idx.len(),
            d_err.ptr_mut() as *mut u32,
            Stream::main().raw(),
        )
    };
    cuda(rc, "a2a: keep")?;
    if d_err.download()?.first() != Some(&0) {
        return Err(DevErr::Shape("a2a: exception index >= n"));
    }
    Ok(keep.view())
}

/// Test-only: replace `k3::eq` by an upload of the pin `eq_weights_ext`, so the
/// zero-check device test does not need `k3::eq`.
#[cfg(test)]
pub(crate) mod test_eq {
    thread_local! {
        pub static HOST_EQ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
}

fn eq_dev(tau: &[E]) -> DevResult<mirror::DevView<E>> {
    #[cfg(test)]
    if test_eq::HOST_EQ.with(|c| c.get()) {
        let e = crate::committed_cast_lean::eq_weights_ext(tau);
        return Ok(DevBuf::<E>::upload(&e, Class::Work)?.view());
    }
    Ok(crate::gpu1to1::k3::eq(tau, Stream::main())?.view())
}

/// Forgets every column of a witness when dropped (stale mirror keys).
struct ForgetCols<'a>(&'a LeanWitness);
impl Drop for ForgetCols<'_> {
    fn drop(&mut self) {
        for c in &self.0.cols {
            mirror::forget(c);
        }
    }
}

/// H23 (`prove_from_witness`): `zc_rows` + `prove3_ext_stacked`. All device
/// work goes before the first `fs` call; after it K3 finishes on the host.
/// Every `DevErr` is a census fallback. The witness columns are forgotten
/// before the CUDA error clear, so a failed free is cleared too.
#[allow(clippy::type_complexity)]
pub fn hook_zerocheck(
    wit: &LeanWitness,
    p: &LeanParams,
    n: usize,
    tau: &[E],
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let mut probe = TwinProbe::new("sub.1to1.a2a.zc0");
    let r = {
        let _forget = ForgetCols(wit);
        if crate::committed_cast_lean::mutf(2) || n < 2 {
            None
        } else {
            Some(crate::profile::timed("sub.1to1.a2a.zc0", || device_zerocheck(wit, p, n, tau, t)))
        }
    };
    let out = match r {
        Some(Ok(v)) => probe.try_dev(|| Ok(v)),
        Some(Err(e)) => probe.try_dev(|| Err::<(E, Sumcheck3ExtProof, Vec<E>, E, E, E), _>(e)),
        None => None,
    };
    if out.is_none() {
        ffi::clear_error();
    }
    out
}

type FoldFn = unsafe extern "C" fn(*const std::ffi::c_void, usize, u32, *const u64, *mut u64, *mut std::ffi::c_void) -> i32;

/// Test fault `ZC_TAIL`: the round-0 fold fails after the first `fs` call.
#[cfg(test)]
unsafe extern "C" fn fold_fault(
    _: *const std::ffi::c_void,
    _: usize,
    _: u32,
    _: *const u64,
    _: *mut u64,
    _: *mut std::ffi::c_void,
) -> i32 {
    -100
}

/// The zero-check twin body. `Err` only before the first `fs` call.
#[allow(clippy::type_complexity)]
pub(crate) fn device_zerocheck(
    wit: &LeanWitness,
    p: &LeanParams,
    n: usize,
    tau: &[E],
    t: &mut Transcript,
) -> DevResult<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    use crate::sumcheck_ext::StackedRow;
    use std::sync::OnceLock;
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    lane_shape(p)?;
    let lay = layout(p);
    if n < 2 || 1usize.checked_shl(tau.len() as u32) != Some(n) {
        return Err(DevErr::Shape("a2a: zc n"));
    }
    if wit.cols.len() != lay.n_cols || wit.cols.iter().any(|c| c.len() != n) {
        return Err(DevErr::Shape("a2a: zc witness shape"));
    }
    let eq = eq_dev(tau)?;
    fault(fault::ZC_UPLOAD)?;
    let keep = keep_dev(n, &wit.exceptions)?;
    let (ctx, _held) = zc_ctx(&lay, p, &eq, &keep, |c| mirror::view_or_upload(&wit.cols[c]))?;
    fault(fault::ZC_ROUND0)?;
    let cell: OnceLock<Box<dyn Fn(usize) -> StackedRow<2> + Send + Sync + '_>> = OnceLock::new();
    let host = |i: usize| (cell.get_or_init(|| Box::new(crate::committed_cast_lean::zc_rows(wit, &lay, p, n, tau))))(i);
    let fold: FoldFn = ffi::zkml_1to1_a2a_zc0_fold;
    #[cfg(test)]
    let fold: FoldFn = if fault::AT.with(|c| c.get()) == fault::ZC_TAIL { fold_fault } else { fold };
    let r0 = crate::gpu1to1::k3::Round0::<2> {
        msg: ffi::zkml_1to1_a2a_zc0_msg,
        fold,
        ctx: &ctx as *const ZcCtx as *const std::ffi::c_void,
        host: &host,
    };
    let mut fs = crate::gpu1to1::k3::fs3(t);
    crate::gpu1to1::k3::prove3_stacked(n, [true; 2], &r0, &mut fs)
}
