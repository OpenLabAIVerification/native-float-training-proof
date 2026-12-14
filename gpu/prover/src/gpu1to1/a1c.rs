//! A1c: the wide-exp data commits and the zero-check (hooks H20, H21). It owns
//! the fused message block and calls `a1b::fused_sm_message_dev` in it.
//!
//! H20a (fused arm): the element message is built on the device from the
//! column views and published under the host message, the `s_max` message
//! comes from A1b, the pads are drawn on the host in pin order, and K5
//! commits both; a K5 failure after a draw commits on the host with the same
//! pad. H21: the stacked zero-check on K3 with a device row source.

use crate::committed_wide_exp::{
    fused_sm_message, zc_rows, TabExp, WexpParams, WexpWitness, N_COLS, N_SM_COLS, QUERIES,
};
use crate::gpu1to1::a1c_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B, E};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu1to1::model::a1c::LIVE;
use crate::gpu1to1::{a1b, k3, k5};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState};
use crate::sumcheck_ext::{StackedRow, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::Zero;
use std::ffi::c_void;
use std::sync::OnceLock;

pub const KEYS: &[&str] = &["sub.1to1.a1c.commit", "sub.1to1.a1c.zc0"];

type Commit = (LigeroProverState<B>, LigeroCommitment);

/// Test-only fault injection for `a1c_gk_fallback` (one site per test case).
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    pub(crate) const NONE: u8 = 0;
    pub(crate) const MSG: u8 = 1;
    pub(crate) const SM: u8 = 2;
    pub(crate) const COMMIT: u8 = 3;
    pub(crate) const SM_COMMIT: u8 = 4;
    pub(crate) const ZC_MSG: u8 = 5;
    pub(crate) const ZC_FOLD: u8 = 6;
    thread_local! {
        pub(crate) static AT: Cell<u8> = const { Cell::new(NONE) };
        /// Treat `fused_sm_message_dev` as not landed.
        pub(crate) static SM_UNIMPL: Cell<bool> = const { Cell::new(false) };
        /// Each pad the commit twin drew, in order.
        pub(crate) static PADS: std::cell::RefCell<Vec<Vec<crate::gpu1to1::core::B>>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
}

/// A forced fault at `site` leaves a pending CUDA error, as a real one would.
#[allow(unused_variables)]
fn forced(site: u8) -> DevResult<()> {
    #[cfg(test)]
    if site != fault::NONE && fault::AT.with(|c| c.get()) == site {
        // SAFETY: no arguments; launches an invalid config and peeks the error.
        #[cfg(feature = "gk_test")]
        let rc = unsafe { ffi::zkml_1to1_a1c_test_plant_error() };
        #[cfg(not(feature = "gk_test"))]
        let rc = -9;
        return Err(DevErr::Cuda { rc, at: "a1c forced fault" });
    }
    Ok(())
}

/// The Ligero shape of one commit, as `commit_owned_with_pad` derives it.
struct Shape {
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    pad_cols: usize,
}

fn shape(n_vars: usize, hide: bool) -> Shape {
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, QUERIES);
    let m_cols = 1usize << lc;
    Shape {
        m_rows: 1usize << (n_vars - lc),
        m_cols,
        n_enc: 2 * m_cols,
        pad_cols: zkml_reduction::hash_pcs::pad_len(n_vars, QUERIES, hide),
    }
}

/// H20, fused arm (`stage_wexp_block`): `(col_pr, col_cm, sm_pr, sm_cm)`. `cnv`
/// is `fused_col_n_vars_at(p, hide_col)`, `snv` is `fused_sm_n_vars(..)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn hook_data_commit_fused(
    p: &WexpParams,
    wit: &WexpWitness,
    cnv: usize,
    hide_col: bool,
    sm_nv: usize,
    snv: usize,
    private: bool,
) -> Option<(LigeroProverState<B>, LigeroCommitment, LigeroProverState<B>, LigeroCommitment)> {
    let mut probe = TwinProbe::new("sub.1to1.a1c.commit");
    crate::profile::timed("sub.1to1.a1c.commit", || {
        fused_commit(&mut probe, p, wit, cnv, hide_col, sm_nv, snv, private)
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn fused_commit(
    probe: &mut TwinProbe,
    p: &WexpParams,
    wit: &WexpWitness,
    cnv: usize,
    hide_col: bool,
    sm_nv: usize,
    snv: usize,
    private: bool,
) -> Option<(LigeroProverState<B>, LigeroCommitment, LigeroProverState<B>, LigeroCommitment)> {
    let n = 1usize << p.n_vars();
    let total = 1usize << cnv;
    // Every refusal comes before the first pad draw, so `None` is safe here.
    let pre = probe.try_dev(|| {
        if wit.cols.len() != N_COLS || wit.cols.iter().any(|c| c.len() != n) || N_COLS * n > total {
            return Err(DevErr::Shape("a1c commit: column shape"));
        }
        if wit.sm.len() != N_SM_COLS || wit.sm.iter().any(|c| c.len() > 1usize << sm_nv) {
            return Err(DevErr::Shape("a1c commit: s_max shape"));
        }
        let dev_msg = device_col_msg(&wit.cols, n, total)?;
        let sm_msg = sm_message(&wit.sm, sm_nv)?;
        if sm_msg.len() != 1usize << snv {
            return Err(DevErr::Shape("a1c commit: s_max message length"));
        }
        Ok((dev_msg, sm_msg))
    });
    let Some((dev_msg, sm_msg)) = pre else {
        ffi::clear_error();
        return None;
    };
    // The state owns the host message; capacity first, so the key holds.
    let mut host_msg: Vec<B> = Vec::with_capacity(total);
    for c in &wit.cols {
        host_msg.extend_from_slice(c);
    }
    host_msg.resize(total, B::zero());
    mirror::publish(&host_msg, dev_msg);
    let pcs = LigeroPcs { queries: QUERIES };
    // Pin order: column pad, column commit, then the s_max pad and commit.
    let (col_pr, col_cm) = commit_one(probe, &pcs, host_msg, cnv, &shape(cnv, hide_col), fault_site(true));
    let (sm_pr, sm_cm) = commit_one(probe, &pcs, sm_msg, snv, &shape(snv, private), fault_site(false));
    Some((col_pr, col_cm, sm_pr, sm_cm))
}

#[cfg(test)]
fn fault_site(col: bool) -> u8 {
    if col { fault::COMMIT } else { fault::SM_COMMIT }
}
#[cfg(not(test))]
fn fault_site(_col: bool) -> u8 {
    0
}

/// One draw, then K5; on a K5 error the host commit on the same pad.
fn commit_one(probe: &mut TwinProbe, pcs: &LigeroPcs, msg: Vec<B>, n_vars: usize, s: &Shape, site: u8) -> Commit {
    let (pad, registered) = crate::hash_pcs::draw_pad(s.m_rows, s.pad_cols, &msg);
    #[cfg(test)]
    fault::PADS.with(|v| v.borrow_mut().push(pad.clone()));
    let parts = probe.step(
        || {
            forced(site)?;
            let (o, st) = (k5::pad_origin(registered), k5::commit_stream());
            k5::commit_o(&msg, &pad, s.pad_cols, s.m_rows, s.m_cols, s.n_enc, false, o, st).map(Some)
        },
        || None,
    );
    mirror::forget(&msg);
    match parts {
        Some(parts) => {
            crate::hash_pcs::state_from_parts(msg, pad, s.pad_cols, registered, parts, s.m_rows, s.m_cols, s.n_enc)
        }
        None => {
            ffi::clear_error();
            crate::hash_pcs::commit_owned_given_pad(pcs, msg, n_vars, pad, s.pad_cols, registered)
        }
    }
}

/// The fused element message on the device, `total` long.
pub(crate) fn device_col_msg(cols: &[Vec<B>], n: usize, total: usize) -> DevResult<DevBuf<B>> {
    #[cfg(test)]
    forced(fault::MSG)?;
    let mut out = DevBuf::<B>::alloc(total, Class::Work)?;
    fused_msg_into(cols, n, &mut out)?;
    Ok(out)
}

/// The kernel half of [`device_col_msg`], into a caller buffer (a test poisons
/// it).
pub(crate) fn fused_msg_into(cols: &[Vec<B>], n: usize, out: &mut DevBuf<B>) -> DevResult<()> {
    let views: Vec<DevView<B>> = cols.iter().map(|c| mirror::view_or_upload(c)).collect::<DevResult<_>>()?;
    if views.iter().any(|v| v.len() != n) {
        return Err(DevErr::Shape("a1c fused msg: view length"));
    }
    let ptrs: Vec<*const u64> = views.iter().map(|v| v.ptr()).collect();
    let total = out.len();
    // SAFETY: each view holds `n` elements; `out` holds `total`.
    let rc = unsafe {
        ffi::zkml_1to1_a1c_fused_msg(ptrs.as_ptr(), n, cols.len(), total, out.ptr_mut(), Stream::main().raw())
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a1c::fused_msg" });
    }
    Ok(())
}

/// The `s_max` message: A1b's twin, else the pin body while A1b's twin is
/// `Unimplemented` (K5 then uploads it).
fn sm_message(sm: &[Vec<B>], sm_nv: usize) -> DevResult<Vec<B>> {
    #[cfg(test)]
    {
        forced(fault::SM)?;
        if fault::SM_UNIMPL.with(|c| c.get()) {
            return Ok(fused_sm_message(sm, sm_nv));
        }
    }
    match a1b::fused_sm_message_dev(sm, sm_nv) {
        Err(DevErr::Unimplemented(_)) => Ok(fused_sm_message(sm, sm_nv)),
        r => r,
    }
}

/// H20, as-built arm (`stage_wexp_block`): `(provers, col_comms, sm_provers,
/// sm_comms)`, one state per column. The 7 columns go through
/// `k5::commit_many` (no pad), then each limb through `k5::commit`.
#[allow(clippy::type_complexity)]
pub fn hook_data_commit_cols(
    p: &WexpParams,
    wit: &WexpWitness,
    sm_nv: usize,
    private: bool,
) -> Option<(Vec<LigeroProverState<B>>, Vec<LigeroCommitment>, Vec<LigeroProverState<B>>, Vec<LigeroCommitment>)> {
    let mut probe = TwinProbe::new("sub.1to1.a1c.commit");
    crate::profile::timed("sub.1to1.a1c.commit", || cols_commit(&mut probe, p, wit, sm_nv, private))
}

#[allow(clippy::type_complexity)]
fn cols_commit(
    probe: &mut TwinProbe,
    p: &WexpParams,
    wit: &WexpWitness,
    sm_nv: usize,
    private: bool,
) -> Option<(Vec<LigeroProverState<B>>, Vec<LigeroCommitment>, Vec<LigeroProverState<B>>, Vec<LigeroCommitment>)> {
    let n_vars = p.n_vars();
    let n = 1usize << n_vars;
    let ok = wit.cols.len() == N_COLS
        && wit.cols.iter().all(|c| c.len() == n)
        && wit.sm.len() == N_SM_COLS
        && wit.sm.iter().all(|c| c.len() <= 1usize << sm_nv);
    if !ok {
        probe.try_dev(|| Err::<(), _>(DevErr::Shape("a1c cols: shape")));
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    let cs = shape(n_vars, false);
    // The pin's lending commit copies each column; its pad draw has 0 columns.
    let msgs: Vec<Vec<B>> = wit.cols.to_vec();
    let draws: Vec<(Vec<B>, bool)> =
        msgs.iter().map(|m| crate::hash_pcs::draw_pad(cs.m_rows, cs.pad_cols, m)).collect();
    let many = probe.step(
        || {
            let polys: Vec<&[B]> = msgs.iter().map(|m| m.as_slice()).collect();
            let pads: Vec<Vec<B>> = draws.iter().map(|d| d.0.clone()).collect();
            let parts = k5::commit_many(&polys, &pads, cs.pad_cols, cs.m_rows, cs.m_cols, cs.n_enc)?;
            if parts.len() != N_COLS {
                return Err(DevErr::Shape("a1c cols: commit_many count"));
            }
            Ok(Some(parts))
        },
        || None,
    );
    if many.is_none() {
        ffi::clear_error();
    }
    let mut parts_it = many.map(|v| v.into_iter());
    let (mut provers, mut col_comms) = (Vec::with_capacity(N_COLS), Vec::with_capacity(N_COLS));
    for (msg, (pad, registered)) in msgs.into_iter().zip(draws) {
        let (pr, cm) = match parts_it.as_mut().and_then(|it| it.next()) {
            Some(mut parts) => {
                // The pin's per-column `commit` keeps no device message.
                parts.gpu_msg = None;
                crate::hash_pcs::state_from_parts(msg, pad, cs.pad_cols, registered, parts, cs.m_rows, cs.m_cols, cs.n_enc)
            }
            None => crate::hash_pcs::commit_owned_given_pad(&pcs, msg, n_vars, pad, cs.pad_cols, registered),
        };
        provers.push(pr);
        col_comms.push(cm);
    }
    let ss = shape(sm_nv, private);
    let (mut sm_provers, mut sm_comms) = (Vec::with_capacity(N_SM_COLS), Vec::with_capacity(N_SM_COLS));
    for c in &wit.sm {
        let mut msg = c.clone();
        msg.resize(1usize << sm_nv, B::zero());
        let (pr, cm) = commit_one(probe, &pcs, msg, sm_nv, &ss, 0);
        sm_provers.push(pr);
        sm_comms.push(cm);
    }
    Some((provers, col_comms, sm_provers, sm_comms))
}

/// The pin row source, built only when K3 resumes on the host.
struct LazyRows<F, G> {
    init: F,
    cell: OnceLock<G>,
}

impl<F: Fn() -> G + Sync, G: Fn(usize) -> StackedRow<4> + Send + Sync> LazyRows<F, G> {
    fn row(&self, i: usize) -> StackedRow<4> {
        (self.cell.get_or_init(&self.init))(i)
    }
}

fn limbs(e: E) -> crate::gpu1to1::core::S {
    crate::gpu1to1::core::e_limbs(&e)
}

unsafe extern "C" fn zc0_msg(
    ctx: *const c_void,
    n: usize,
    live_mask: u32,
    d_scratch: *mut u64,
    d_msg8: *mut u64,
    s: *mut c_void,
) -> i32 {
    #[cfg(test)]
    if let Err(e) = forced(fault::ZC_MSG) {
        return e.rc();
    }
    // SAFETY: the caller passes the ctx and buffers of `Round0`.
    unsafe { ffi::zkml_1to1_a1c_zc0_msg(ctx, n, live_mask, d_scratch, d_msg8, s) }
}

unsafe extern "C" fn zc0_fold(
    ctx: *const c_void,
    n: usize,
    live_mask: u32,
    r: *const u64,
    d_out: *mut u64,
    s: *mut c_void,
) -> i32 {
    #[cfg(test)]
    if let Err(e) = forced(fault::ZC_FOLD) {
        return e.rc();
    }
    // SAFETY: as `zc0_msg`; `r` points at EXT_D limbs.
    unsafe { ffi::zkml_1to1_a1c_zc0_fold(ctx, n, live_mask, r, d_out, s) }
}

/// The device inputs of the row source; the views live until K3 returns.
pub(crate) struct ZcInputs {
    cols: Vec<DevView<B>>,
    mm: DevView<B>,
    eq: DevView<E>,
}

pub(crate) fn zc_inputs(cols: &[Vec<B>], mm: &[B], tau: &[E], n: usize) -> DevResult<ZcInputs> {
    if !ffi::ctx_layout_ok() {
        return Err(DevErr::Shape("a1c zc0: ctx layout"));
    }
    let cv = [0usize, 1, 2, 3, 4, 6]
        .iter()
        .map(|&k| mirror::view_or_upload(&cols[k]))
        .collect::<DevResult<Vec<_>>>()?;
    let mmv = mirror::view_or_upload(mm)?;
    // While `k3::eq` is a stub: the pin's host eq table, uploaded.
    let eq = match k3::eq(tau, Stream::main()) {
        Ok(b) => b.view(),
        Err(DevErr::Unimplemented(_)) => {
            DevBuf::upload(&zkml_reduction::goldilocks::eq_weights(tau), Class::Work)?.view()
        }
        Err(e) => return Err(e),
    };
    if eq.len() != n {
        return Err(DevErr::Shape("a1c zc0: eq length"));
    }
    Ok(ZcInputs { cols: cv, mm: mmv, eq })
}

/// The C ctx of the row source over `inp`.
pub(crate) fn zc_ctx(inp: &ZcInputs, nu: &[E; 8], live_bits: u32) -> ffi::ZcCtx {
    let cp = |k: usize| inp.cols[k].ptr();
    ffi::ZcCtx {
        col: [cp(0), cp(1), cp(2), cp(3), cp(4), std::ptr::null(), cp(5)],
        mm: inp.mm.ptr(),
        eq: inp.eq.ptr(),
        nu1: limbs(nu[1]),
        nu2: limbs(nu[2]),
        nu3: limbs(nu[3]),
        nu4: limbs(nu[4]),
        ls: 1u64 << live_bits,
    }
}

/// H21 (`prove_wexp_block_finish`): `zc_rows` + `prove3_ext_stacked`. `n` is
/// `p.rows() * p.cols()`; `nu` is the `[E; 8]` of `prover_challenges`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn hook_zerocheck(
    tab: &TabExp,
    cols: &[Vec<B>],
    mm: &[B],
    nu: &[E],
    tau: &[E],
    n: usize,
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let mut probe = TwinProbe::new("sub.1to1.a1c.zc0");
    crate::profile::timed("sub.1to1.a1c.zc0", || zerocheck(&mut probe, tab, cols, mm, nu, tau, n, t))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn zerocheck(
    probe: &mut TwinProbe,
    tab: &TabExp,
    cols: &[Vec<B>],
    mm: &[B],
    nu: &[E],
    tau: &[E],
    n: usize,
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let nu8: [E; 8] = match <[E; 8]>::try_from(nu) {
        Ok(v) => v,
        Err(_) => {
            probe.try_dev(|| Err::<(), _>(DevErr::Shape("a1c zc0: nu length")));
            return None;
        }
    };
    // n < 2: the pin materialises (`prove3_ext_stacked`), so the host runs it.
    let shape_ok = n >= 2
        && n.is_power_of_two()
        && cols.len() == N_COLS
        && cols.iter().all(|c| c.len() == n)
        && mm.len() == n
        && tau.len() < usize::BITS as usize
        && (1usize << tau.len()) == n
        && tab.live_bits < 64;
    if !shape_ok {
        probe.try_dev(|| Err::<(), _>(DevErr::Shape("a1c zc0: shape")));
        return None;
    }
    let Some(inp) = probe.try_dev(|| zc_inputs(cols, mm, tau, n)) else {
        ffi::clear_error();
        return None;
    };
    let ctx = zc_ctx(&inp, &nu8, tab.live_bits);
    let lazy = LazyRows { init: || zc_rows(tab, cols, mm, &nu8, tau).1, cell: OnceLock::new() };
    let host = |i: usize| lazy.row(i);
    let r0 = k3::Round0::<4> { msg: zc0_msg, fold: zc0_fold, ctx: &ctx as *const ffi::ZcCtx as *const c_void, host: &host };
    let mut fs = k3::fs3(t);
    // K3's contract: `Err` only when `fs` never ran, so `None` keeps the digest.
    let out = probe.try_dev(|| k3::prove3_stacked::<4>(n, LIVE, &r0, &mut fs));
    drop(inp);
    if out.is_none() {
        ffi::clear_error();
    }
    out
}
