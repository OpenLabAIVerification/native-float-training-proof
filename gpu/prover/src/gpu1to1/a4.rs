//! A4: the committed requant (hooks H25-H27, HA4c).
//!
//! H25, H26 and HA4c (`coleval`, one column) take no transcript. H27 writes it
//! only through `k3::fs3`, in pin order. The columns H25 publishes live until
//! the mirror scope of `prove_committed_requant` ends.

use crate::committed_requant::{active_slots, ArgLayout, ReqArgWitness, ReqParams};
use crate::gpu1to1::a4_ffi::{self as ffi, LookParamsC, WitParamsC, ZcCtxC};
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B, E};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k3;
use std::ffi::c_void;
use zkml_reduction::committed_cast_lean::eq_weights_ext;
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu1to1::model::a4::{look_plan, WitPlan, MAX_SLOTS};
use crate::sumcheck_ext::Sumcheck3ExtProof;
use crate::transcript::Transcript;

pub const KEYS: &[&str] = &[
    "sub.1to1.a4.witness",
    "sub.1to1.a4.lookup",
    "sub.1to1.a4.zc0",
    "sub.1to1.a4.coleval",
];

const BLOCK: u32 = 256;

/// Forced failures for `a4_gk_fallback` (test builds only).
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    pub const NONE: u8 = 0;
    pub const UPLOAD: u8 = 1;
    pub const LAUNCH: u8 = 2;
    pub const DOWNLOAD: u8 = 3;
    thread_local! { pub static AT: Cell<u8> = const { Cell::new(NONE) }; }
    pub fn set(at: u8) {
        AT.with(|c| c.set(at));
    }
}

/// Test knob: the size limits do not apply (the twin always answers).
#[cfg(test)]
pub(crate) mod cut {
    use std::cell::Cell;
    thread_local! { static OFF: Cell<bool> = const { Cell::new(false) }; }
    pub(crate) fn no_cutoff(on: bool) {
        OFF.with(|c| c.set(on));
    }
    pub(crate) fn cutoff_off() -> bool {
        OFF.with(|c| c.get())
    }
}

/// Column length from which `coleval` runs on the device, 1 column (`one`).
/// No measured shape reaches it today.
pub const COLEVAL_ONE_MIN: usize = 1 << 18;

/// Does the twin run for `n` elements against the limit `min`?
pub(crate) fn twin_wins(min: usize, n: usize) -> bool {
    #[cfg(test)]
    if cut::cutoff_off() {
        return true;
    }
    n >= min
}

#[inline]
fn fault(at: u8) -> bool {
    #[cfg(test)]
    {
        fault::AT.with(|c| c.get()) == at
    }
    #[cfg(not(test))]
    {
        let _ = at;
        false
    }
}

fn kernels() -> DevResult<()> {
    if crate::gpu_dispatch::kernels_in_binary() { Ok(()) } else { Err(DevErr::NoKernels) }
}

fn block() -> u32 {
    // 2048 threads per block is an invalid launch: a real CUDA error.
    if fault(2) { 2048 } else { BLOCK }
}

fn upload<T: crate::gpu1to1::core::DevElem>(host: &[T], class: Class) -> DevResult<DevBuf<T>> {
    if fault(1) {
        return Err(DevErr::Alloc { bytes: host.len(), rc: -10 });
    }
    DevBuf::upload(host, class)
}

fn download<T: crate::gpu1to1::core::DevElem>(b: &DevBuf<T>) -> DevResult<Vec<T>> {
    if fault(3) {
        return Err(DevErr::Cuda { rc: -11, at: "a4: forced download error" });
    }
    b.download()
}

/// A column as a device view: the mirror copy, else a scratch upload.
fn col_view(c: &[B]) -> DevResult<DevView<B>> {
    match mirror::lookup(c) {
        Some(v) => Ok(v),
        None => Ok(upload(c, Class::Work)?.view()),
    }
}

/// Runs a twin body inside its probe; clears the CUDA error before `None`.
fn run<T>(pr: &mut TwinProbe, key: &'static str, f: impl FnOnce() -> DevResult<T>) -> Option<T> {
    let r = crate::profile::timed(key, || pr.try_dev(f));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

fn wit_params(pl: &WitPlan, n: usize, cpr: usize) -> DevResult<WitParamsC> {
    let i = |c: usize| i32::try_from(c).map_err(|_| DevErr::Shape("a4: column index"));
    let mut pp = WitParamsC {
        n: n as u64,
        cpr: cpr as u64,
        d_cap: 1u64 << pl.d_max_bits,
        q_bits: pl.q_bits,
        n_cols: pl.n_cols as u32,
        z_col: i(pl.z_col)?,
        sgn_q_col: i(pl.sgn_q_col)?,
        sgn_r_col: i(pl.sgn_r_col)?,
        tie_col: i(pl.tie_col)?,
        q_col: i(pl.q_col)?,
        pt_col: i(pl.pt_col)?,
        wt_col: i(pl.wt_col)?,
        block: block(),
        ..Default::default()
    };
    for (k, g) in pl.g.iter().enumerate() {
        pp.g_base[k] = g.base as u32;
        pp.g_n[k] = g.ws.len() as u32;
        for (j, &w) in g.ws.iter().enumerate() {
            pp.g_w[k][j] = w;
        }
    }
    Ok(pp)
}

type WitDev = (Vec<Vec<B>>, Vec<DevBuf<B>>);

/// The device witness: host columns and their device copies. Any refusal is
/// `Err`, so the host path makes the pin's refusal.
fn witness_dev(p: &ReqParams, z: &[i128], d_int: &[u128], cpr: usize) -> DevResult<WitDev> {
    kernels()?;
    let pl = WitPlan::new(p)?;
    let n = z.len();
    if cpr == 0 || n == 0 || d_int.len().checked_mul(cpr) != Some(n) {
        return Err(DevErr::Shape("a4: witness shape refused"));
    }
    let cap = 1u128 << pl.d_max_bits;
    if d_int.iter().any(|&d| d == 0 || d > cap) {
        return Err(DevErr::Shape("a4: denominator refused"));
    }
    let mut z2 = vec![0u64; 2 * n];
    for (o, &v) in z2.chunks_exact_mut(2).zip(z) {
        o[0] = v as u64;
        o[1] = ((v as u128) >> 64) as u64;
    }
    let d64: Vec<u64> = d_int.iter().map(|&d| d as u64).collect();
    let zb = upload(&z2, Class::Work)?;
    drop(z2);
    let db = upload(&d64, Class::Work)?;
    let mut outs = (0..pl.n_cols).map(|_| DevBuf::<B>::alloc(n, Class::Persist)).collect::<DevResult<Vec<_>>>()?;
    let ptrs: Vec<u64> = outs.iter_mut().map(|b| b.ptr_mut() as u64).collect();
    let pb = upload(&ptrs, Class::Work)?;
    let mut eb = DevBuf::<u32>::zeroed(1, Class::Work)?;
    let pp = wit_params(&pl, n, cpr)?;
    // SAFETY: every pointer is a live device buffer of the length the params name.
    let rc = unsafe {
        ffi::zkml_1to1_a4_witness(&pp, zb.ptr(), db.ptr(), pb.ptr() as *const *mut u64, eb.ptr_mut() as *mut i32, Stream::main().raw())
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a4_witness launch" });
    }
    let e = download(&eb)?;
    if e.first().copied() != Some(0) {
        return Err(DevErr::Shape("a4: device refusal, the host decides"));
    }
    let cols = outs.iter().map(download).collect::<DevResult<Vec<_>>>()?;
    Ok((cols, outs))
}

/// H25 (`committed_requant.rs`, the `creq.witness` closure). Outer `None`: the
/// pin body. Never `Some(None)`: a refusal goes to the host.
pub fn hook_witness(p: &ReqParams, z: &[i128], d_int: &[u128], cpr: usize) -> Option<Option<ReqArgWitness>> {
    let mut pr = TwinProbe::new("sub.1to1.a4.witness");
    let (cols, bufs) = run(&mut pr, "sub.1to1.a4.witness", || witness_dev(p, z, d_int, cpr))?;
    let wit = ReqArgWitness { cols };
    for (c, b) in wit.cols.iter().zip(bufs) {
        mirror::publish(c, b);
    }
    Some(Some(wit))
}

fn lookup_dev(p: &ReqParams, cols: &[Vec<B>], mu: E) -> DevResult<Vec<E>> {
    kernels()?;
    let (sl, widths) = active_slots(p);
    let plan = look_plan(&sl, &widths)?;
    let n = cols.first().map(|c| c.len()).ok_or(DevErr::Shape("a4: no columns"))?;
    if plan.is_empty() || plan.len() > MAX_SLOTS || n == 0 || cols.iter().any(|c| c.len() != n) {
        return Err(DevErr::Shape("a4: lookup shape"));
    }
    let mut pp = LookParamsC {
        n: n as u64,
        mu: crate::gpu1to1::core::e_limbs(&mu),
        n_slots: plan.len() as u32,
        block: block(),
        col: [-1; 32],
        tag: [0; 32],
    };
    let mut views: Vec<Option<DevView<B>>> = vec![None; cols.len()];
    for (s, &(c, tag)) in plan.iter().enumerate() {
        pp.tag[s] = tag;
        if let Some(c) = c {
            let col = cols.get(c).ok_or(DevErr::Shape("a4: slot column out of range"))?;
            if views[c].is_none() {
                views[c] = Some(col_view(col)?);
            }
            pp.col[s] = c as i32;
        }
    }
    let ptrs: Vec<u64> = views.iter().map(|v| v.as_ref().map_or(0, |v| v.ptr() as u64)).collect();
    let pb = upload(&ptrs, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(plan.len() * n, Class::Work)?;
    // SAFETY: the table holds live column pointers of `n`; `out` is `slots * n`.
    let rc = unsafe { ffi::zkml_1to1_a4_lookup(&pp, pb.ptr() as *const *const u64, out.ptr_mut(), Stream::main().raw()) };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a4_lookup launch" });
    }
    let w = download(&out)?;
    drop(views);
    Ok(w)
}

/// H26 (`creq.lookup_witness`).
pub fn hook_lookup_witness(p: &ReqParams, cols: &[Vec<B>], mu: E) -> Option<Vec<E>> {
    let mut pr = TwinProbe::new("sub.1to1.a4.lookup");
    run(&mut pr, "sub.1to1.a4.lookup", || lookup_dev(p, cols, mu))
}

/// The device row source of round 0: its buffers and the ctx that names them.
pub(crate) struct ZcDev {
    _cols: Vec<DevView<B>>,
    _tab: DevBuf<u64>,
    _eq: DevView<E>,
    _d: DevBuf<u64>,
    pub(crate) ctx: Box<ZcCtxC>,
}

/// Uploads (or finds) everything round 0 reads. No transcript.
pub(crate) fn zc_ctx(
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    eq: DevView<E>,
) -> DevResult<ZcDev> {
    kernels()?;
    let pl = WitPlan::from_lay(lay, 0, 0)?;
    let n = cols.first().map(|c| c.len()).ok_or(DevErr::Shape("a4: no columns"))?;
    if n < 2
        || !n.is_power_of_two()
        || cols.len() != pl.n_cols
        || cols.iter().any(|c| c.len() != n)
        || d_int.len().checked_shl(n_col_vars as u32) != Some(n)
        || eq.len() != n
    {
        return Err(DevErr::Shape("a4: zero-check shape"));
    }
    let views = cols.iter().map(|c| col_view(c)).collect::<DevResult<Vec<_>>>()?;
    let ptrs: Vec<u64> = views.iter().map(|v| v.ptr() as u64).collect();
    let tab = upload(&ptrs, Class::Work)?;
    let d64: Vec<u64> = d_int.iter().map(|&d| d as u64).collect();
    let d = upload(&d64, Class::Work)?;
    let i = |c: usize| c as i32;
    let mut ctx = ZcCtxC {
        cols: tab.ptr(),
        eq: eq.ptr(),
        d: d.ptr(),
        ncv: n_col_vars as u64,
        nu: [[0; crate::gpu1to1::core::EXT_D]; 10],
        sgn_q_col: i(pl.sgn_q_col),
        sgn_r_col: i(pl.sgn_r_col),
        tie_col: i(pl.tie_col),
        q_col: i(pl.q_col),
        pt_col: i(pl.pt_col),
        wt_col: i(pl.wt_col),
        g_base: [0; 3],
        g_n: [0; 3],
        g_w: [[0; 8]; 3],
    };
    for (k, v) in nu.iter().enumerate() {
        ctx.nu[k] = crate::gpu1to1::core::e_limbs(v);
    }
    for (k, g) in pl.g.iter().enumerate() {
        ctx.g_base[k] = g.base as u32;
        ctx.g_n[k] = g.ws.len() as u32;
        for (j, &w) in g.ws.iter().enumerate() {
            ctx.g_w[k][j] = w;
        }
    }
    Ok(ZcDev { _cols: views, _tab: tab, _eq: eq, _d: d, ctx: Box::new(ctx) })
}

type ZcOut = (E, Sumcheck3ExtProof, Vec<E>, E, E, E);

#[allow(clippy::too_many_arguments)]
fn zerocheck_dev(
    pr: &mut TwinProbe,
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    tau: &[E],
    n: usize,
    t: &mut Transcript,
) -> Option<ZcOut> {
    // zc_rows reads the mutation thread-local: the calling thread only.
    let (live, at) = crate::committed_requant::zc_rows(lay, cols, n_col_vars, d_int, nu, tau);
    let dev = pr.try_dev(|| {
        if n < 2 || cols.first().map(|c| c.len()) != Some(n) {
            return Err(DevErr::Shape("a4: zero-check n < 2"));
        }
        // A stub K3 eq is not a fallback: eq(tau) from the host (same values).
        let eq = match k3::eq(tau, Stream::main()) {
            Ok(b) => b.view(),
            Err(DevErr::Unimplemented(_)) => upload(&eq_weights_ext(tau), Class::Work)?.view(),
            Err(e) => return Err(e),
        };
        zc_ctx(lay, cols, n_col_vars, d_int, nu, eq)
    })?;
    let r0 = k3::Round0::<8> {
        msg: ffi::zkml_1to1_a4_zc0_msg,
        fold: ffi::zkml_1to1_a4_zc0_fold,
        ctx: &*dev.ctx as *const ZcCtxC as *const c_void,
        host: &at,
    };
    let mut fs = k3::fs3(t);
    pr.try_dev(|| k3::prove3_stacked(n, live, &r0, &mut fs))
}

/// H27: `zc_rows` + `prove3_ext_stacked`. `n` is `wit.cols[0].len()`.
/// `None` only before the first transcript write (the K3 return contract).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn hook_zerocheck(
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    tau: &[E],
    n: usize,
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let mut pr = TwinProbe::new("sub.1to1.a4.zc0");
    let r = crate::profile::timed("sub.1to1.a4.zc0", || {
        zerocheck_dev(&mut pr, lay, cols, n_col_vars, d_int, nu, tau, n, t)
    });
    // The columns stay published for HA4c at zpt; the site's scope drops them.
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

fn col_eval_dev(cols: &[Vec<B>], col: usize, point: &[E]) -> DevResult<Vec<E>> {
    kernels()?;
    let c = cols.get(col).ok_or(DevErr::Shape("a4: col_eval column"))?;
    let n = if point.is_empty() || point.len() >= 48 { None } else { Some(1usize << point.len()) };
    if Some(c.len()) != n {
        return Err(DevErr::Shape("a4: col_eval shape"));
    }
    let v = col_view(c)?;
    if fault(2) {
        return Err(DevErr::Cuda { rc: -12, at: "a4: forced mle_base error" });
    }
    let r = k3::mle_base(&v, &[point.to_vec()], Stream::main())?;
    match r.as_slice() {
        [e] => Ok(vec![*e]),
        _ => Err(DevErr::Shape("a4: mle_base result count")),
    }
}

/// `PSink::one`, fused arm: `eval_base_at_ext(&cols[col], point)` as a
/// 1-element vec. No transcript; the site absorbs the value.
pub fn hook_col_eval(cols: &[Vec<B>], col: usize, point: &[E]) -> Option<Vec<E>> {
    if !twin_wins(COLEVAL_ONE_MIN, cols.get(col).map_or(0, Vec::len)) {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a4.coleval");
    run(&mut pr, "sub.1to1.a4.coleval", || col_eval_dev(cols, col, point))
}
