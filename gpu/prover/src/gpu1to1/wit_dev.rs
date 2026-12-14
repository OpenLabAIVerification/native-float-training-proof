//! WX: the P2 exp witness of the new design on the device (`ZKML_WIT_DEV=1`;
//! `=2` takes it from K-ATTN's FFI, 1 call for all heads).
//!
//! The witness kernel is the A3 twin of D1's `build_head`
//! (`cuda/1to1/s2a3_exp.cu`); `cuda/wit/wx_exp.cu` builds its scores from the
//! port's device tensor and checks the port's exp values against `TabExp`.
//! The host reference (`cast_exact_ref::exp`) stays the oracle and the
//! fallback. Scores, indices and the stacks live in `Class::Secret` blocks
//! (zeroed before free); launch shapes come from public sizes only; the
//! `TabExp` gathers are the register's TabExp gather (RZK R-SC list).

use crate::gpu1to1::ak3::{Class, DevBuf, DevResult, Eng, ScrubBuf, Stream};
use crate::gpu1to1::{k2_ffi as k2, s2a3_ffi as a3};
use crate::gpu_pipeline::DeviceResident;
use rayon::prelude::*;
use std::ffi::c_void;
use std::sync::Arc;
use zkml_reduction::cast_exact_ref::exp as d1;
use zkml_reduction::fasr_next::field::canon;
use zkml_reduction::fasr_next::harness::{ExpBlockWit, ExpHeadWit, ExpWitness};

type B = zkml_reduction::goldilocks::Goldilocks;

unsafe extern "C" {
    fn zkml_wx_score(x: *const u64, mask: *const u64, two_f: u64, n: u64, out: *mut u64, err: *mut u32, st: *mut c_void)
    -> i32;
    fn zkml_wx_ecmp(
        ns: u32,
        lb: u32,
        scores: *const u64,
        smax: *const u64,
        tab: *const u64,
        e_port: *const u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_wx_slots(
        tab: *const u64,
        lb: u32,
        lo: *const u64,
        hi: *const u64,
        att: *const u64,
        n: u64,
        oa: *mut u64,
        obz: *mut u64,
        oatt: *mut u64,
        olo: *mut u64,
        ohi: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_wx_e(
        tab: *const u64,
        lb: u32,
        lo: *const u64,
        hi: *const u64,
        nc: u32,
        row_lo: u64,
        n: u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_wx_mask(nc: u32, row_lo: u64, n: u64, omm1: *mut u64, omm: *mut u64, st: *mut c_void) -> i32;
    fn zkml_wx_dcmp(den: *const u64, exp: *const u64, n: u64, err: *mut u32, st: *mut c_void) -> i32;
    fn zkml_wx_copy(src: *const u64, dst: *mut u64, n: u64, st: *mut c_void) -> i32;
    fn zkml_wx_log(on: i32);
    fn zkml_wx_log_read(out: *mut u32, cap: u64) -> u64;
}

/// Device error bits: the A3 bits (`s2a3::E_*`) and ours.
pub const E_PORT: u32 = 128;
/// K-ATTN `D_b` differs from the port's (`wx_dcmp`).
pub const E_DEN: u32 = 256;

/// PRIVATE T-SC1 record for the secret-index kernels (RZK register WX-1).
/// While false, `ExpDev::new*` refuse every non-open profile. The open-path
/// pair (chainBP_f36cfe86, compare 67b5b94f) is pre-lift and does not set it.
pub const T_SC1_RECORDED: bool = true;

/// The T-SC1 gate of `ExpDev::new*` (mode 1 or 2) at profile `p`: unrecorded, only
/// `open` passes; recorded, mode 1 stays open-only (WX-1 `k_ecmp`), and mode 2
/// under a private profile passes only with a LIFTED row of ZKML_WIT_DEV in `table`.
pub(crate) fn tsc1_gate_at(mode: u8, recorded: bool, p: zkml_verifier::profile::Profile, table: &[(&str, &str, &str)]) -> Result<(), String> {
    if !recorded {
        return crate::v4_route::open_only_at(p).map_err(|why| format!("ZKML_WIT_DEV={mode} {T_SC1_REFUSAL}: {why}"));
    }
    if mode == 1 && p != zkml_verifier::profile::Profile::Open {
        return Err(format!("ZKML_WIT_DEV={mode} refused: {MODE1_OPEN_ONLY}; this run is `{}`", p.name()));
    }
    crate::v4_route::private_lift_ok_at("ZKML_WIT_DEV", p, table).map_err(|why| format!("ZKML_WIT_DEV={mode} refused: {why}"))
}

/// Mode 1 runs the WX-1 `k_ecmp` gather (register row: open-profile rows only).
pub const MODE1_OPEN_ONLY: &str = "mode 1 (WX-1 k_ecmp) runs under the open profile only";

/// A host fallback of the exp witness after a device error: refused by this name
/// under any profile but `open`, and for a fatal error under any profile.
pub const FALLBACK_REFUSED: &str = "wx exp witness: host fallback refused";

/// `Ok` only under `open` for a non-fatal `e`; the refusal names the profile, never `e`.
pub fn fallback_ok_at(p: zkml_verifier::profile::Profile, e: &str) -> Result<(), String> {
    if p == zkml_verifier::profile::Profile::Open && !is_fatal(e) {
        return Ok(());
    }
    Err(format!("{FALLBACK_REFUSED} (profile `{}`)", p.name()))
}

/// [`fallback_ok_at`] at the active profile.
pub fn fallback_gate(e: &str) -> Result<(), String> {
    fallback_ok_at(zkml_reduction::privacy_profile::active(), e)
}

fn tsc1_gate(mode: u8) -> Result<(), String> {
    use zkml_reduction::skel;
    let p = zkml_reduction::privacy_profile::active();
    tsc1_gate_at(mode, T_SC1_RECORDED, p, &crate::v4_route::LIFTED)?;
    let layer = if p == zkml_verifier::profile::Profile::Open { skel::open_profile_ok() } else { skel::profile_ok_at(skel::stmt_version()) };
    layer.map_err(|why| format!("ZKML_WIT_DEV={mode} layer gate: {why}"))
}

/// Refusal text of the non-held host path: it copies Secret stacks to the host.
pub const HOST_COLS_REFUSAL: &str = "wx non-held host columns refused: Secret stack columns would copy to the host";

/// The non-held host path runs under the open profile only (R-284).
pub fn host_path_gate_at(p: zkml_verifier::profile::Profile) -> Result<(), String> {
    crate::v4_route::open_only_at(p).map_err(|why| format!("{HOST_COLS_REFUSAL} ({why})"))
}

fn host_path_gate() -> Result<(), String> {
    host_path_gate_at(zkml_reduction::privacy_profile::active())
}

const PORT_MISMATCH: &str = "port mismatch";
/// A refusal word from a kernel (A3 bits, K-ATTN) or a K-ATTN D_b mismatch.
const REFUSAL: &str = "device refusal";
/// Prefix of the abort once a head chunk is held.
pub const HELD_ABORT: &str = "wx exp witness held-mode abort";

pub(crate) fn werr(w: u32) -> String {
    if w & E_PORT != 0 {
        format!("{PORT_MISMATCH}: the port's exp value differs from TabExp[lo] (device error word {w:#x})")
    } else {
        format!("{REFUSAL}: device error word {w:#x} (A3 bits 1..64)")
    }
}

pub(crate) const T_SC1_REFUSAL: &str = "refused until T-SC1 is recorded";

/// A device `D_b` differs from the port's: a fixed text (no row, no value), fatal.
pub const DEN_MISMATCH: &str = "wx exp witness refused: D_b of the device witness differs from the port's D_b";

/// A port mismatch, a refusal word, a T-SC1 refusal or a held-mode abort is
/// not a device fault: the caller aborts the proof by name (R-SC1 allows an
/// abort; a host branch on it is not allowed). Allocation and shape errors
/// are plain `Err` that the host may still take over.
pub fn is_fatal(e: &str) -> bool {
    [PORT_MISMATCH, REFUSAL, HELD_ABORT, T_SC1_REFUSAL, DEN_MISMATCH, MODE1_OPEN_ONLY, FALLBACK_REFUSED].iter().any(|p| e.contains(p))
}

fn cuda(rc: i32, at: &'static str) -> Result<(), String> {
    if rc != 0 {
        Err(format!("{at}: rc {rc}"))
    } else {
        Ok(())
    }
}

/// Zeroes a pageable host copy of secret words (`explicit_bzero` on Linux).
fn wipe(v: &mut [u64]) {
    crate::gpu_pipeline::scrub_plain(v);
}

/// A host copy of secret words, zeroed at drop.
pub struct Wiped<T: Copy + Default>(pub Vec<T>);

impl<T: Copy + Default> std::ops::Deref for Wiped<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Copy + Default> Drop for Wiped<T> {
    fn drop(&mut self) {
        crate::gpu_pipeline::scrub_plain(&mut self.0);
    }
}

/// The host witnesses of 1 K-ATTN call (P-GPU-457 (a)): zeroed at drop unless
/// [`OutGuard::take`] hands them on, so an error path leaves no host smax.
struct OutGuard(Vec<(ExpWitness, Vec<Vec<u64>>)>);

impl OutGuard {
    fn take(mut self) -> Vec<(ExpWitness, Vec<Vec<u64>>)> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for OutGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        if out_guard_test::off() {
            return out_guard_test::note(&self.0, false);
        }
        for (w, _) in self.0.iter_mut() {
            wipe_exp_witness(w);
        }
        #[cfg(test)]
        out_guard_test::note(&self.0, true);
    }
}

/// Test hooks of [`OutGuard`] (per thread): a knob that disarms it and its counts.
#[cfg(test)]
pub(crate) mod out_guard_test {
    use super::ExpWitness;
    use std::cell::Cell;
    thread_local! {
        static OFF: Cell<bool> = const { Cell::new(false) };
        static WIPED: Cell<u64> = const { Cell::new(0) };
        static DIRTY: Cell<u64> = const { Cell::new(0) };
    }
    /// Disarms the guard on this thread (the control arm).
    pub(crate) fn set_off(on: bool) {
        OFF.with(|c| c.set(on));
    }
    pub(super) fn off() -> bool {
        OFF.with(|c| c.get())
    }
    /// (heads wiped, heads with a nonzero word after the drop) on this thread; resets both.
    pub(crate) fn take_counts() -> (u64, u64) {
        (WIPED.with(|c| c.replace(0)), DIRTY.with(|c| c.replace(0)))
    }
    pub(super) fn note(v: &[(ExpWitness, Vec<Vec<u64>>)], wiped: bool) {
        use ark_ff::Zero;
        for (w, _) in v {
            for h in &w.heads {
                let z = h.smax.iter().all(|x| x.is_zero())
                    && h.blocks.iter().all(|b| {
                        [&b.lo, &b.hi, &b.att].iter().all(|c| c.iter().all(|&x| x == 0)) && b.a.iter().chain(&b.bz).all(|x| x.is_zero())
                    });
                if wiped {
                    WIPED.with(|c| c.set(c.get() + 1));
                }
                if !z {
                    DIRTY.with(|c| c.set(c.get() + 1));
                }
            }
        }
    }
}

/// Zeroes the host copies of 1 layer's exp witness (the leaked, 'static
/// witness has no drop). The denominators `D_b` are public, a declared leak.
pub fn wipe_exp_witness(w: &mut ExpWitness) {
    let z = B::from(0u64);
    for h in w.heads.iter_mut() {
        h.smax.iter_mut().for_each(|x| unsafe { std::ptr::write_volatile(x, z) });
        for b in h.blocks.iter_mut() {
            wipe(&mut b.lo);
            wipe(&mut b.hi);
            wipe(&mut b.att);
            b.a.iter_mut().for_each(|x| unsafe { std::ptr::write_volatile(x, z) });
            b.bz.iter_mut().for_each(|x| unsafe { std::ptr::write_volatile(x, z) });
        }
    }
}

use crate::gpu_ntt::xfer_pinned as pin_xfer_pinned;

/// The pinned-copy switch as the C int the copy entries take.
fn pinned_flag() -> i32 {
    i32::from(pin_xfer_pinned())
}

fn dv<T>(r: DevResult<T>, at: &str) -> Result<T, String> {
    r.map_err(|e| format!("{at}: {e:?}"))
}

#[cfg(feature = "field_k3")]
fn sync(s: Stream) -> DevResult<()> {
    s.sync("wx exp")
}
#[cfg(not(feature = "field_k3"))]
fn sync(s: Stream) -> DevResult<()> {
    s.sync()
}

/// One layer's exp witness workspace: public shape, secret buffers.
pub struct ExpDev {
    pub(crate) eng: Eng,
    pub(crate) s: Stream,
    ns: u32,
    lb: u32,
    hb: u32,
    span: u32,
    blocks: Vec<d1::Block>,
    desc: Vec<u32>,
    tab_h: Arc<d1::TabExp>,
    tab: ScrubBuf,
    mask: ScrubBuf,
    scores: ScrubBuf,
    stacks: ScrubBuf,
    smax: ScrubBuf,
    denoms: ScrubBuf,
    err: DevBuf<u32>,
    two_f: u64,
    /// Seconds in the kernels and checks, the D2H copies, the host a, bz.
    secs: [f64; 3],
    /// Handoff mode: the columns stay on the device (C2' with the AK3 prover).
    held: bool,
    /// The smax column stays on the device (SMAXDEV on a device layer only).
    smax_dev: bool,
    /// Per head, the port's device score tensor (shared, not copied).
    srcs: Vec<Arc<crate::gpu_ntt::GpuMatrix>>,
    /// The head whose columns the stacks hold now.
    pub(crate) live: Option<usize>,
    /// Head chunks finished in held mode.
    chunks_done: usize,
    /// `ZKML_WIT_DEV=2`: the stacks of all heads come from K-ATTN.
    kat: Option<Kat>,
    /// Lazy small factored MLE scratch (`e_r+e_c`, `partials`, `out3`) for `mle_cols_fast`.
    mle_ws: Option<(ScrubBuf, ScrubBuf, DevBuf<u64>, usize)>,
}

/// Heads per K-ATTN call in production: the stacks of 1 chunk stay on the
/// device (about 2.7 GiB at 1x4096x1); all 32 heads would hold 10.75 GiB and
/// the C2' main commit then runs out of device memory [M, 9 Nov row].
pub const KAT_CHUNK_HEADS: usize = 8;

/// K-ATTN mode state: 1 call fills the stacks of a chunk of heads; the E4M3
/// codes of all heads stay on the device, so a chunk is rebuilt by 1 call.
struct Kat {
    sh: crate::gpu1to1::kattn::Shape,
    heads: usize,
    chunk: usize,
    grp: usize,
    n_stack: usize,
    /// The chunk whose stacks are live.
    live: Option<usize>,
    stacks: ScrubBuf,
    smax: ScrubBuf,
    /// The layer's smax column on the device (heads x S), filled by D2D per chunk (P-GPU-136 (a)).
    smax_all: ScrubBuf,
    den: ScrubBuf,
    argf: ScrubBuf,
    ws: ScrubBuf,
    ws_bytes: u64,
    tj: ScrubBuf,
    q: Option<ScrubBuf>,
    k: Option<ScrubBuf>,
}

fn kattn_shape(ns: u32, heads: u32, kv: u32, nd: usize, c: d1::ExpCfg) -> Result<crate::gpu1to1::kattn::Shape, String> {
    let tab_h = zkml_reduction::skel::tab_exp(c).ok_or("TabExp of the config")?;
    let rs = d1::ExpShape::new(c, nd, tab_h.lb).map_err(|e| format!("shape {e:?}"))?;
    crate::gpu1to1::kattn::Shape::new(ns, heads, kv, &rs, 9).map_err(|e| format!("kattn shape: {e:?}"))
}

/// Device bytes of the workspace, a function of public sizes (the forecast).
pub fn workspace_bytes(ns: u32, lb: u32, blocks: &[d1::Block]) -> usize {
    let (s, n) = (1usize << ns, blocks.iter().map(|b| 1usize << (b.nr + b.nc)).sum::<usize>());
    8 * ((1usize << lb) + 2 * s * s + 4 * n + 2 * s) + 4
}

impl ExpDev {
    pub fn new(
        ns: usize,
        nd: usize,
        cfg: &zkml_reduction::wide_exp::WideExpConfig,
        mask: &[B],
    ) -> Result<ExpDev, String> {
        // R-SC6: the TabExp gathers enter a hiding-on proof only after T-SC1.
        tsc1_gate(1)?;
        Self::with_cfg(ns, nd, zkml_reduction::skel::exp_cfg(cfg), mask)
    }

    pub(crate) fn with_cfg(ns: usize, nd: usize, c: d1::ExpCfg, mask: &[B]) -> Result<ExpDev, String> {
        Self::build(ns, nd, c, Some(mask), None)
    }

    /// `ZKML_WIT_DEV=2`: the same guard as [`Self::new`]; the stacks of `heads`
    /// heads (`kv` KV groups) come from K-ATTN, [`KAT_CHUNK_HEADS`] heads per call.
    pub fn new_kattn(
        ns: usize,
        nd: usize,
        cfg: &zkml_reduction::wide_exp::WideExpConfig,
        heads: usize,
        kv: usize,
    ) -> Result<ExpDev, String> {
        tsc1_gate(2)?;
        let c = zkml_reduction::skel::exp_cfg(cfg);
        Self::build(ns, nd, c, None, Some((heads, kv, KAT_CHUNK_HEADS)))
    }

    pub(crate) fn build(ns: usize, nd: usize, c: d1::ExpCfg, mask: Option<&[B]>, kat: Option<(usize, usize, usize)>) -> Result<ExpDev, String> {
        let r_tab = crate::nvtx::range("c3.p2.exp_wit.tab_host");
        let tab_h = zkml_reduction::skel::tab_exp(c).ok_or("TabExp of the config")?;
        drop(r_tab);
        let sh = d1::ExpShape::new(c, nd, tab_h.lb).map_err(|e| format!("shape {e:?}"))?;
        let blocks = d1::cover(ns, nd).map_err(|e| format!("cover {e:?}"))?;
        let s = 1usize << ns;
        if !(1..=16).contains(&ns) || sh.lb > 25 || tab_h.t.len() != 1usize << sh.lb || mask.is_some_and(|m| m.len() != s * s) {
            return Err("shape outside the device limits".into());
        }
        let desc: Vec<u32> = blocks.iter().flat_map(|b| [b.nr as u32, b.nc as u32, b.row_lo as u32]).collect();
        let n: usize = blocks.iter().map(|b| 1usize << (b.nr + b.nc)).sum();
        let r_eng = crate::nvtx::range("c3.p2.exp_wit.engine");
        let eng = dv(Eng::new(), "engine")?;
        drop(r_eng);
        let st = eng.stream();
        let mw: Vec<u64> = mask.map_or(Vec::new(), |m| m.par_iter().map(|&m| canon(m)).collect());
        let one = kat.is_some();
        let w = if one { 8 * (1usize << sh.lb) } else { workspace_bytes(ns as u32, sh.lb, &blocks) };
        eprintln!(
            "[WIT-DEV] exp workspace forecast {:.3} GiB (ns {ns}, lb {}, {} cells per head{})",
            w as f64 / (1u64 << 30) as f64,
            sh.lb,
            n,
            if one { ", K-ATTN stacks counted apart" } else { "" }
        );
        let _r_alloc = crate::nvtx::range("c3.p2.exp_wit.alloc");
        let kat = match kat {
            Some((heads, kv, chunk)) => Some(Self::kat_alloc(&eng, ns as u32, heads, kv, chunk, nd, c)?),
            None => None,
        };
        let d = ExpDev {
            tab: match take_cached_tab(&tab_h) {
                Some(t) => t,
                None => dv(eng.upload_staged(&tab_h.t), "tab")?,
            },
            mask: dv(eng.upload_staged(&mw), "mask")?,
            scores: dv(eng.zeroed(if one { 1 } else { s * s }), "scores")?,
            stacks: dv(eng.zeroed(if one { 1 } else { 4 * n }), "stacks")?,
            smax: dv(eng.zeroed(s), "smax")?,
            denoms: dv(eng.zeroed(s), "denoms")?,
            err: dv(DevBuf::<u32>::zeroed_on(1, Class::Work, st), "err")?,
            two_f: 1u64 << c.frac_bits,
            secs: [0.0; 3],
            held: false,
            smax_dev: false,
            srcs: Vec::new(),
            live: None,
            chunks_done: 0,
            kat,
            mle_ws: None,
            ns: ns as u32,
            lb: sh.lb,
            hb: sh.hb,
            span: sh.span,
            s: st,
            blocks,
            desc,
            tab_h,
            eng,
        };
        #[cfg(feature = "field_k3")]
        crate::gpu1to1::ak3_mem::report("wit exp workspace");
        Ok(d)
    }

    /// The K-ATTN buffers (secret class, zeroed): stacks of 1 chunk (slot 3
    /// stays 0), `smax_col`, `D_b`, `argf`, the workspace and the `T_j` words.
    fn kat_alloc(eng: &Eng, ns: u32, heads: usize, kv: usize, chunk: usize, nd: usize, c: d1::ExpCfg) -> Result<Kat, String> {
        if heads == 0 || kv == 0 || heads % kv != 0 {
            return Err(format!("kattn: {heads} heads over {kv} KV groups"));
        }
        let grp = heads / kv;
        // A chunk is whole KV groups and divides the heads.
        let chunk = if chunk >= grp && chunk <= heads && chunk % grp == 0 && heads % chunk == 0 { chunk } else { grp };
        let sh = kattn_shape(ns, chunk as u32, (chunk / grp) as u32, nd, c)?;
        let n_stack = sh.sizes().map_err(|e| format!("kattn sizes: {e:?}"))?.0 as usize;
        let hs = chunk << ns;
        let o = crate::gpu1to1::kattn::Outputs { stacks: true, av: false, smax_argf: true };
        let ws_bytes = crate::gpu1to1::kattn::ws_bytes(&sh, o).map_err(|e| format!("kattn ws: {e:?}"))?;
        eprintln!(
            "[WIT-DEV] kattn stacks {:.3} GiB ({chunk} of {heads} heads per call, {n_stack} words per head), ws {ws_bytes} B",
            (8 * chunk * n_stack) as f64 / (1u64 << 30) as f64
        );
        Ok(Kat {
            heads,
            chunk,
            grp,
            n_stack,
            live: None,
            stacks: dv(eng.zeroed(chunk * n_stack), "kattn stacks")?,
            smax: dv(eng.zeroed(hs), "kattn smax")?,
            smax_all: dv(eng.zeroed(heads << ns), "kattn smax column")?,
            den: dv(eng.zeroed(hs), "kattn denoms")?,
            argf: dv(eng.zeroed(hs.div_ceil(2)), "kattn argf")?,
            ws: dv(eng.zeroed((ws_bytes as usize).div_ceil(8)), "kattn ws")?,
            ws_bytes,
            tj: dv(eng.zeroed(sh.tj_words().div_ceil(2)), "kattn tj")?,
            q: None,
            k: None,
            sh,
        })
    }

    fn dev_ptr(d: &DeviceResident<B>, n: usize) -> Result<*const u64, String> {
        let h = d.device_handle().ok_or("no device handle")?;
        if h.len_u64() < n {
            return Err(format!("device tensor holds {} words, need {n}", h.len_u64()));
        }
        Ok(h.dev_ptr())
    }

    /// D1's witness of one head from the port's device tensors; the same
    /// values as `skel::exp_witness_from`, or an error. The caller may fall
    /// back to the host only while [`Self::fallback_ok`]; after that, an
    /// error is a named abort (see [`Self::fail`]).
    pub fn head(
        &mut self,
        scaled: &DeviceResident<B>,
        exp: &DeviceResident<B>,
        denom: &[u128],
    ) -> Result<(ExpWitness, Vec<Vec<u64>>), String> {
        let s = 1usize << self.ns;
        let (px, pe) = match (Self::dev_ptr(scaled, s * s), Self::dev_ptr(exp, s * s)) {
            (Ok(x), Ok(e)) => (x, e),
            (Err(e), _) | (_, Err(e)) => return self.fail(e),
        };
        let src = if self.held { scaled.device_handle() } else { None };
        if self.held && src.is_none() {
            return self.fail("no device handle".into());
        }
        self.head_raw(px, pe, denom, src)
    }

    /// [`Self::head`] on device pointers; `src` is the held head's score tensor.
    pub(crate) fn head_raw(
        &mut self,
        px: *const u64,
        pe: *const u64,
        denom: &[u128],
        src: Option<Arc<crate::gpu_ntt::GpuMatrix>>,
    ) -> Result<(ExpWitness, Vec<Vec<u64>>), String> {
        if !self.held {
            return self.head_ptrs(px, pe, denom);
        }
        match self.head_held(px, pe, denom) {
            Ok(o) => {
                self.srcs.extend(src);
                self.live = self.srcs.len().checked_sub(1);
                Ok(o)
            }
            Err(e) => self.fail(e),
        }
    }

    /// The caller marks a chunk of heads done (all held).
    pub fn chunk_end(&mut self) {
        self.chunks_done += 1;
    }

    /// The host may rebuild a chunk only before the first held chunk.
    pub fn fallback_ok(&self) -> bool {
        !(self.held && self.chunks_done > 0)
    }

    /// A device error: `Err` while the host can still take over, else the
    /// named abort of the proof (earlier chunks hold no host columns).
    fn fail<T>(&self, e: String) -> Result<T, String> {
        if self.fallback_ok() {
            return Err(e);
        }
        Err(format!("{HELD_ABORT}: device error after {} held chunk(s), no host fallback: {e}", self.chunks_done))
    }

    /// Handoff mode: the kernels and the checks of [`Self::head_ptrs`]; the
    /// columns stay on the device. The host gets `smax` and `D` only.
    fn head_held(&mut self, px: *const u64, pe: *const u64, denom: &[u128]) -> Result<(ExpWitness, Vec<Vec<u64>>), String> {
        let (smax, dn) = self.run(px, Some(pe), true)?;
        if denom.len() != dn.len() {
            return Err("denominator count".into());
        }
        if (0..dn.len()).any(|i| dn[i] as u128 != denom[i]) {
            return Err(DEN_MISMATCH.to_string());
        }
        let d: Vec<Vec<u64>> = self.blocks.iter().map(|b| dn[b.row_lo..b.row_lo + (1usize << b.nr)].to_vec()).collect();
        let blocks = self
            .blocks
            .iter()
            .map(|_| ExpBlockWit { lo: Vec::new(), hi: Vec::new(), att: Vec::new(), a: Vec::new(), bz: Vec::new() })
            .collect();
        let smax: Vec<B> = smax.par_iter().map(|&m| B::from(m)).collect();
        Ok((ExpWitness { heads: vec![ExpHeadWit { smax, blocks }] }, d))
    }

    /// Score, witness (and with `pe` the port-value check) on the compute
    /// stream; returns `smax` and `D` when `reads`.
    fn run(&mut self, px: *const u64, pe: Option<*const u64>, reads: bool) -> Result<(Wiped<u64>, Vec<u64>), String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let s = 1usize << self.ns;
        let st = self.s.raw();
        let rg = crate::nvtx::range("c3.p2.exp_wit.k");
        let t0 = std::time::Instant::now();
        // The port's kernels run on stream 0: order them before ours.
        // SAFETY: no arguments.
        cuda(unsafe { k2::zkml_1to1_k2_device_sync() }, "device sync")?;
        dv(self.err.write_on(&[0u32], self.s), "err clear")?;
        let err = self.err.ptr_mut() as *mut u32;
        // SAFETY: every buffer holds the length its entry reads or writes.
        unsafe {
            cuda(
                zkml_wx_score(px, self.mask.ptr(), self.two_f, (s * s) as u64, self.scores.ptr_mut(), err, st),
                "wx score",
            )?;
            cuda(
                a3::zkml_1to1_s2a3_witness(
                    self.ns,
                    self.desc.as_ptr(),
                    self.blocks.len() as u32,
                    self.lb,
                    self.hb,
                    self.span,
                    1,
                    0,
                    self.tab.ptr(),
                    self.scores.ptr(),
                    self.stacks.ptr_mut(),
                    self.smax.ptr_mut(),
                    self.denoms.ptr_mut(),
                    err,
                    st,
                ),
                "a3 witness",
            )?;
            if let Some(pe) = pe {
                cuda(
                    zkml_wx_ecmp(self.ns, self.lb, self.scores.ptr(), self.smax.ptr(), self.tab.ptr(), pe, err, st),
                    "wx ecmp",
                )?;
            }
        }
        dv(sync(self.s), "sync")?;
        let w = dv(self.err.download_on(self.s), "err read")?.first().copied().unwrap_or(u32::MAX);
        drop(rg);
        if w != 0 {
            return Err(werr(w));
        }
        self.secs[0] += t0.elapsed().as_secs_f64();
        if !reads {
            return Ok((Wiped(Vec::new()), Vec::new()));
        }
        let smax = Wiped(dv(self.smax.download_on(self.s), "smax")?);
        DEN_D2H.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dn = dv(self.denoms.download_on(self.s), "denoms")?;
        Ok((smax, dn))
    }

    /// [`Self::head`] on device pointers of `S x S` canonical words.
    pub(crate) fn head_ptrs(
        &mut self,
        px: *const u64,
        pe: *const u64,
        denom: &[u128],
    ) -> Result<(ExpWitness, Vec<Vec<u64>>), String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        host_path_gate()?;
        let s = 1usize << self.ns;
        if denom.len() != s {
            return Err("denominator count".into());
        }
        let st = self.s.raw();
        let rg = crate::nvtx::range("c3.p2.exp_wit.k");
        let t0 = std::time::Instant::now();
        // The port's kernels run on stream 0: order them before ours.
        // SAFETY: no arguments.
        cuda(unsafe { k2::zkml_1to1_k2_device_sync() }, "device sync")?;
        dv(self.err.write_on(&[0u32], self.s), "err clear")?;
        let err = self.err.ptr_mut() as *mut u32;
        // SAFETY: every buffer holds the length its entry reads or writes.
        unsafe {
            cuda(
                zkml_wx_score(px, self.mask.ptr(), self.two_f, (s * s) as u64, self.scores.ptr_mut(), err, st),
                "wx score",
            )?;
            cuda(
                a3::zkml_1to1_s2a3_witness(
                    self.ns,
                    self.desc.as_ptr(),
                    self.blocks.len() as u32,
                    self.lb,
                    self.hb,
                    self.span,
                    1,
                    0,
                    self.tab.ptr(),
                    self.scores.ptr(),
                    self.stacks.ptr_mut(),
                    self.smax.ptr_mut(),
                    self.denoms.ptr_mut(),
                    err,
                    st,
                ),
                "a3 witness",
            )?;
            cuda(
                zkml_wx_ecmp(self.ns, self.lb, self.scores.ptr(), self.smax.ptr(), self.tab.ptr(), pe, err, st),
                "wx ecmp",
            )?;
        }
        dv(sync(self.s), "sync")?;
        let w = dv(self.err.download_on(self.s), "err read")?.first().copied().unwrap_or(u32::MAX);
        drop(rg);
        if w != 0 {
            return Err(werr(w));
        }
        let smax = Wiped(dv(self.smax.download_on(self.s), "smax")?);
        DEN_D2H.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dn = dv(self.denoms.download_on(self.s), "denoms")?;
        if (0..s).any(|i| dn[i] as u128 != denom[i]) {
            return Err(DEN_MISMATCH.to_string());
        }
        self.secs[0] += t0.elapsed().as_secs_f64();
        let _rd = crate::nvtx::range("c3.p2.exp_wit.d2h");
        let pinned = pinned_flag();
        let mut d: Vec<Vec<u64>> = Vec::with_capacity(self.blocks.len());
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut off = 0usize;
        for b in &self.blocks {
            let n = 1usize << (b.nr + b.nc);
            let mut col = |k: usize| -> Result<Vec<u64>, String> {
                crate::gpu1to1::ak3_mem::note_secret_d2h();
                crate::gpu1to1::ak3_mem::note_d2h(8 * n);
                let mut v = crate::backend::d2h_dest::<u64>(n);
                // SAFETY: `v` holds `n` words; the stack block `n` words at `off + k n`.
                let rc = unsafe {
                    k2::zkml_1to1_k2_d2h_by(
                        v.as_mut_ptr() as *mut c_void,
                        self.stacks.ptr().add(off + k * n) as *const c_void,
                        8 * n,
                        st,
                        pinned,
                    )
                };
                cuda(rc, "d2h stack")?;
                Ok(v)
            };
            let t1 = std::time::Instant::now();
            let (lo, hi, att) = (col(0)?, col(1)?, col(2)?);
            self.secs[1] += t1.elapsed().as_secs_f64();
            let t2 = std::time::Instant::now();
            off += 4 * n;
            let tab = &self.tab_h.t;
            let a: Vec<B> = lo.par_iter().map(|&i| B::from(tab[i as usize])).collect();
            let bz: Vec<B> = hi.par_iter().map(|&i| B::from((i == 0) as u64)).collect();
            d.push(dn[b.row_lo..b.row_lo + (1usize << b.nr)].to_vec());
            blocks.push(ExpBlockWit { lo, hi, att, a, bz });
            self.secs[2] += t2.elapsed().as_secs_f64();
        }
        let smax: Vec<B> = smax.par_iter().map(|&m| B::from(m)).collect();
        Ok((ExpWitness { heads: vec![ExpHeadWit { smax, blocks }] }, d))
    }

    /// Zeroes and frees every buffer, then the engine's scratch.
    pub fn finish(self) -> Result<(), String> {
        eprintln!("[WIT-DEV] exp seconds: kernels {:.3}, d2h {:.3}, host a/bz {:.3}", self.secs[0], self.secs[1], self.secs[2]);
        let _r_fin = crate::nvtx::range("c3.p2.exp_wit.finish");
        let ExpDev { mut eng, tab, tab_h, mask, scores, stacks, smax, denoms, kat, srcs, mle_ws, .. } = self;
        if let Some(tab) = park_cached_tab(tab_h, tab) {
            drop(tab);
        }
        // Each drop awaits its zeroing, so the check below sees a failed scrub.
        drop((mask, scores, stacks, smax, denoms, kat, srcs, mle_ws));
        dv(eng.scrub_scratch(), "scrub")
    }

    /// Borrowed device pointer to `TabExp` canonical words if it matches `ex_tab` (`O(1)` Arc identity).
    pub(crate) fn tab_ptr_if_matches(&self, ex_tab: &std::sync::Arc<[B]>) -> Option<(*const u64, usize)> {
        let len = self.tab.len();
        if self.tab_h.t.len() != len || ex_tab.len() != len {
            return None;
        }
        let canon_b = zkml_reduction::skel::tab_exp_b(self.tab_h.cfg)?;
        if !std::sync::Arc::ptr_eq(&canon_b, ex_tab) {
            return None;
        }
        Some((self.tab.ptr(), len))
    }
}

// ---------------------------------------------------------------------------
// Handoff (ZKML_WIT_DEV=1 with C2'): the columns never leave the device. A
// consumer asks for a block; the head is rebuilt from the port's score tensor
// when another head is live (KRES KR-2: 78 ms per layer for all heads).
// ---------------------------------------------------------------------------

impl ExpDev {
    /// Handoff mode: `head` keeps the columns on the device.
    pub fn held(mut self) -> ExpDev {
        self.held = true;
        self.smax_dev = smax_dev_on();
        self
    }

    /// Mode 2: the stacks come from K-ATTN.
    pub fn is_kattn(&self) -> bool {
        self.kat.is_some()
    }

    /// Keeps the smax column on the device only; set per layer by the caller.
    pub fn with_smax_dev(mut self, on: bool) -> ExpDev {
        self.smax_dev = self.held && on;
        self
    }

    pub fn is_held(&self) -> bool {
        self.held
    }

    fn ensure(&mut self, h: usize) -> Result<(), String> {
        if let Some(t) = &self.kat {
            let c = h / t.chunk.max(1);
            return if t.live == Some(c) { Ok(()) } else { self.kat_run(c) };
        }
        if self.live == Some(h) {
            return Ok(());
        }
        let src = self.srcs.get(h).ok_or_else(|| format!("no score tensor for head {h}"))?.clone();
        let s = 1usize << self.ns;
        if src.len_u64() < s * s {
            return Err(format!("score tensor of head {h} holds {} words, need {}", src.len_u64(), s * s));
        }
        self.live = None;
        let _r = crate::nvtx::range("c3.p2.exp_wit.rebuild");
        self.run(src.dev_ptr(), None, false)?;
        self.live = Some(h);
        Ok(())
    }

    /// 1 K-ATTN call on the engine stream: the stacks of chunk `c` (no sync
    /// on the host besides the refusal word read). The codes stay on the device.
    fn kat_run(&mut self, c: usize) -> Result<(), String> {
        let s = 1usize << self.ns;
        let st = self.s.raw();
        let rg = crate::nvtx::range("c3.p2.exp_wit.k");
        let t0 = std::time::Instant::now();
        dv(self.err.write_on(&[0u32], self.s), "err clear")?;
        let t = self.kat.as_mut().ok_or("not a K-ATTN workspace")?;
        t.live = None;
        let (qb, kb) = (c * t.chunk * s * 64, (c * t.chunk / t.grp) * s * 64);
        let (dq, dk) = (t.q.as_ref().ok_or("no q codes")?, t.k.as_ref().ok_or("no k codes")?);
        // SAFETY: the offsets stay inside the code buffers (chunk c of heads / chunk);
        // tab holds 2^lb words; every K-ATTN buffer has its kattn.h length.
        unsafe {
            if c == 0 {
                crate::gpu1to1::kattn::tj_from_tab(&t.sh, self.tab.ptr(), t.tj.ptr_mut() as *mut u32, st)
                    .map_err(|e| format!("kattn tj: {e:?}"))?;
            }
            let p = crate::gpu1to1::kattn::Ptrs {
                q_codes: (dq.ptr() as *const u8).add(qb),
                k_codes: (dk.ptr() as *const u8).add(kb),
                tj: t.tj.ptr() as *const u32,
                ws: t.ws.ptr_mut() as *mut c_void,
                ws_bytes: t.ws_bytes,
                stacks: t.stacks.ptr_mut(),
                smax_col: t.smax.ptr_mut(),
                argf: t.argf.ptr_mut() as *mut u32,
                denoms: t.den.ptr_mut(),
                err: self.err.ptr_mut() as *mut u32,
                ..Default::default()
            }
            .with_shape_lens(&t.sh)
            .map_err(|e| format!("kattn lens: {e:?}"))?;
            // Slot 3 is zero from the allocation: the flag would rewrite it.
            crate::gpu1to1::kattn::run(&t.sh, 0, &p, st).map_err(|e| format!("kattn run: {e:?}"))?;
        }
        dv(sync(self.s), "sync")?;
        let w = dv(self.err.download_on(self.s), "err read")?.first().copied().unwrap_or(u32::MAX); // D2H-SITE kat_run_err
        drop(rg);
        if w != 0 {
            return Err(format!("{REFUSAL}: kattn refusal word {w:#x}"));
        }
        self.secs[0] += t0.elapsed().as_secs_f64();
        if let Some(t) = self.kat.as_mut() {
            t.live = Some(c);
        }
        Ok(())
    }

    /// `ZKML_WIT_DEV=2`: the codes `q` (`heads` x `S` x 64) and `k` (`kv` x `S` x
    /// 64) go to the device once; K-ATTN runs per chunk of heads (the first
    /// pass is [`KAT_CHUNK_HEADS`] heads per call), `smax` and `D_b` come to the
    /// host (public sizes) and `D_b` is compared with the port's `denom` per
    /// head. Same output as [`Self::head_held`] per head.
    pub fn kattn_all(&mut self, q: &[u8], k: &[u8], denom: &[&[u128]]) -> Result<Vec<(ExpWitness, Vec<Vec<u64>>)>, String> {
        self.kattn_all_raw(q, k, denom)
    }

    /// `ZKML_WIT_DEV=2` fast path: pack `Fp8` codes directly into the pinned upload ring in parallel.
    pub fn kattn_all_fp8(
        &mut self,
        q_heads: &[&[zkml_reduction::fp8::Fp8]],
        k_groups: &[&[zkml_reduction::fp8::Fp8]],
        denom: &[&[u128]],
    ) -> Result<Vec<(ExpWitness, Vec<Vec<u64>>)>, String> {
        if !self.held {
            host_path_gate()?;
        }
        let s = 1usize << self.ns;
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        let (heads, kvn) = (t.heads, t.heads / t.grp);
        let per = s * 64;
        if q_heads.len() != heads
            || k_groups.len() != kvn
            || denom.len() != heads
            || q_heads.iter().any(|h| h.len() != per)
            || k_groups.iter().any(|g| g.len() != per)
        {
            return Err("kattn: code buffer sizes".into());
        }
        #[inline(always)]
        fn pack8_fp8(ch: &[zkml_reduction::fp8::Fp8]) -> u64 {
            let mut w = 0u64;
            for (i, f) in ch.iter().enumerate() {
                let c = ((f.sign as u64) << 7) | ((f.exp as u64) << 3) | (f.mantissa as u64);
                w |= c << (8 * i);
            }
            w
        }
        let per_words = per / 8;
        let upload_groups = |groups: &[&[zkml_reduction::fp8::Fp8]], at: &'static str| -> Result<ScrubBuf, String> {
            let total_words = groups.len() * per_words;
            dv(
                self.eng.upload_ring_with(total_words, |off, dst| {
                    dst.par_chunks_mut(1 << 13).enumerate().for_each(|(ci, chunk)| {
                        let base_w = off + ci * (1 << 13);
                        for (j, slot) in chunk.iter_mut().enumerate() {
                            let w_idx = base_w + j;
                            let g = w_idx / per_words;
                            let local_b = (w_idx % per_words) * 8;
                            *slot = pack8_fp8(&groups[g][local_b..local_b + 8]);
                        }
                    });
                }),
                at,
            )
        };
        let r_up = crate::nvtx::range("c3.p2.exp_wit.codes_up");
        let dq = upload_groups(q_heads, "q codes")?;
        let dk = upload_groups(k_groups, "k codes")?;
        drop(r_up);
        self.kattn_run_loaded(dq, dk, denom)
    }

    fn kattn_all_raw(&mut self, q: &[u8], k: &[u8], denom: &[&[u128]]) -> Result<Vec<(ExpWitness, Vec<Vec<u64>>)>, String> {
        if !self.held {
            host_path_gate()?;
        }
        let s = 1usize << self.ns;
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        let (heads, kvn) = (t.heads, t.heads / t.grp);
        if q.len() != heads * s * 64 || k.len() != kvn * s * 64 || denom.len() != heads {
            return Err("kattn: code buffer sizes".into());
        }
        let pack = |c: &[u8]| -> Vec<u64> {
            c.chunks(8).map(|w| w.iter().enumerate().fold(0u64, |a, (i, &b)| a | u64::from(b) << (8 * i))).collect()
        };
        // Codes come from the capture's host copy until WF keeps device handles.
        let r_up = crate::nvtx::range("c3.p2.exp_wit.codes_up");
        let (mut pq, mut pk) = (pack(q), pack(k));
        let up = (dv(self.eng.upload(&pq), "q codes"), dv(self.eng.upload(&pk), "k codes"));
        wipe(&mut pq);
        wipe(&mut pk);
        drop(r_up);
        let (dq, dk) = (up.0?, up.1?);
        self.kattn_run_loaded(dq, dk, denom)
    }

    fn kattn_run_loaded(&mut self, dq: ScrubBuf, dk: ScrubBuf, denom: &[&[u128]]) -> Result<Vec<(ExpWitness, Vec<Vec<u64>>)>, String> {
        let s = 1usize << self.ns;
        let (heads, chunk) = {
            let t = self.kat.as_mut().ok_or("not a K-ATTN workspace")?;
            t.q = Some(dq);
            t.k = Some(dk);
            t.live = None;
            (t.heads, t.chunk)
        };
        let mut out = OutGuard(Vec::with_capacity(heads));
        for c in 0..heads / chunk {
            self.kat_run(c)?;
            let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
            let r_dl = crate::nvtx::range("c3.p2.exp_wit.dl");
            self.dcmp_chunk(c, chunk, s, denom)?;
            let t = self.kat.as_mut().ok_or("not a K-ATTN workspace")?;
            // SAFETY: smax holds chunk*S words (synced by dcmp_chunk); smax_all holds heads*S, the chunk lands inside.
            cuda(unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(t.smax_all.ptr_mut().add(c * chunk * s), t.smax.ptr(), chunk * s, self.s.raw()) }, "smax column d2d")?;
            dv(sync(self.s), "sync")?;
            // R-284 Secret copy (named): the smax column, `chunk*S` words (8*chunk*S bytes) per chunk,
            // `heads/chunk` copies per layer; phase1_x needs it on the host until the A2 P2GPU lift
            // (owner track 3). Open-only ZKML_SMAXDEV keeps it on the device.
            let smax = if self.smax_dev { Wiped(Vec::new()) } else { Wiped(dv(t.smax.download_on(self.s), "smax")?) }; // D2H-SITE kattn_smax
            drop(r_dl);
            let _r_h = crate::nvtx::range("c3.p2.exp_wit.host_cmp");
            for j in 0..chunk {
                let h = c * chunk + j;
                // dcmp_chunk proved device D_b == the port denom (both words): no D2H.
                let (dh, sh) = (denom[h], if self.smax_dev { &smax[..] } else { &smax[j * s..(j + 1) * s] });
                let d: Vec<Vec<u64>> = self.blocks.iter().map(|b| dh[b.row_lo..b.row_lo + (1usize << b.nr)].iter().map(|&v| v as u64).collect()).collect();
                let blocks = if self.held {
                    self.blocks.iter().map(|_| ExpBlockWit { lo: Vec::new(), hi: Vec::new(), att: Vec::new(), a: Vec::new(), bz: Vec::new() }).collect()
                } else {
                    self.host_cols(h)?
                };
                let smax: Vec<B> = sh.par_iter().map(|&m| B::from(m)).collect();
                out.0.push((ExpWitness { heads: vec![ExpHeadWit { smax, blocks }] }, d));
            }
        }
        if self.held {
            self.chunks_done += 1;
        }
        Ok(out.take())
    }

    /// The held smax column into `dst` (device to device, `n` cells = heads x S):
    /// the Smax slot of the main cells. Refuses a size that is not exact (no pad).
    ///
    /// # Safety
    /// `dst` must hold `n` words.
    pub unsafe fn copy_smax_to(&mut self, dst: *mut u64, n: usize) -> Result<usize, String> {
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        if t.smax_all.len() != n {
            return Err(format!("smax column has {} cells, slot {n}", t.smax_all.len()));
        }
        // SAFETY: the caller's contract; smax_all holds n words.
        cuda(unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, t.smax_all.ptr(), n, self.s.raw()) }, "smax cells d2d")?;
        Ok(n)
    }

    /// MLE at `z` of the held smax column (zero padded to `2^|z|` cells), on the device.
    #[cfg(any(test, feature = "skel"))]
    pub fn smax_mle<C: zkml_reduction::fasr_next::field::ChallengeField>(&mut self, z: &[C]) -> Result<C, String> {
        let (len, n) = (self.smax_len()?, 1usize << z.len());
        if len > n {
            return Err(format!("held smax column {len} cells past the point 2^{}", z.len()));
        }
        let mut buf = dv(self.eng.zeroed(n), "smax mle buf")?;
        // SAFETY: buf holds n >= len words.
        unsafe { self.copy_smax_to(buf.ptr_mut(), len)? };
        dv(sync(self.s), "sync")?;
        let e = dv(self.eng.eq(&crate::gpu1to1::ak3_layer::e3s(z)), "eq")?;
        crate::gpu1to1::ak3_layer::to_c(dv(self.eng.dot(&e, buf.ptr(), 1), "dot")?)
    }

    /// Cells of the held smax column (heads x S).
    pub fn smax_len(&self) -> Result<usize, String> {
        Ok(self.kat.as_ref().ok_or("not a K-ATTN workspace")?.smax_all.len())
    }

    /// Device pointer to `n` cells of the held smax column from `off` (bounds checked).
    pub fn smax_ptr_at(&self, off: usize, n: usize) -> Result<*const u64, String> {
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        if off.checked_add(n).is_none_or(|e| e > t.smax_all.len()) {
            return Err(format!("smax column range {off}+{n} past {}", t.smax_all.len()));
        }
        // SAFETY: in bounds of smax_all.
        Ok(unsafe { t.smax_all.ptr().add(off) })
    }

    /// Test probe: `copy_smax_to` into a fresh buffer of `n` cells, on the host.
    #[cfg(test)]
    pub(crate) fn smax_cells_probe(&mut self, n: usize) -> Result<Vec<u64>, String> {
        let mut b = dv(self.eng.zeroed(n), "smax cells buf")?;
        // SAFETY: b holds n words.
        unsafe { self.copy_smax_to(b.ptr_mut(), n)? };
        dv(b.download_on(self.s), "smax cells probe")
    }

    /// Test probe: the device smax column on the host (counts as a Secret D2H).
    #[cfg(test)]
    pub(crate) fn smax_all_probe(&self) -> Result<Vec<u64>, String> {
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        dv(t.smax_all.download_on(self.s), "smax column probe")
    }

    /// The port's `D_b` of chunk `c` against the device `D_b`, on the device
    /// (`wx_dcmp`): only the refusal word comes back. Replaces the host compare
    /// that printed the device value; the test `wx_exp_kattn_equals_d1`
    /// (tests/wit_dev.rs) fails without it.
    fn dcmp_chunk(&mut self, c: usize, chunk: usize, s: usize, denom: &[&[u128]]) -> Result<(), String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let n = chunk * s;
        let mut ex = vec![0u64; 2 * n];
        for j in 0..chunk {
            let d = denom[c * chunk + j];
            if d.len() != s {
                return Err("denominator count".into());
            }
            for (i, &v) in d.iter().enumerate() {
                ex[j * s + i] = v as u64;
                ex[n + j * s + i] = (v >> 64) as u64;
            }
        }
        let up = dv(self.eng.upload(&ex), "port D_b");
        wipe(&mut ex);
        let up = up?;
        let t = self.kat.as_ref().ok_or("not a K-ATTN workspace")?;
        let rc = unsafe { zkml_wx_dcmp(t.den.ptr(), up.ptr(), n as u64, self.err.ptr_mut() as *mut u32, self.s.raw()) };
        cuda(rc, "wx dcmp")?;
        dv(sync(self.s), "sync")?;
        let w = dv(self.err.download_on(self.s), "err read")?.first().copied().unwrap_or(u32::MAX); // D2H-SITE dcmp_err
        if w != 0 {
            return Err(werr(w));
        }
        Ok(())
    }

    /// Not held (no C2'): the host columns of head `h` from the stacks, as
    /// [`Self::head_ptrs`] makes them.
    fn host_cols(&mut self, h: usize) -> Result<Vec<ExpBlockWit>, String> {
        host_path_gate()?;
        let pinned = pinned_flag();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for b in 0..self.blocks.len() {
            let mut cols = Vec::with_capacity(3);
            for k in 0..3 {
                let (p, n) = self.col(h, b, k)?;
                crate::gpu1to1::ak3_mem::note_secret_d2h();
                crate::gpu1to1::ak3_mem::note_d2h(8 * n);
                let mut v = crate::backend::d2h_dest::<u64>(n);
                // SAFETY: `v` holds `n` words; the column `n` words from `p`.
                let rc = unsafe { k2::zkml_1to1_k2_d2h_by(v.as_mut_ptr() as *mut c_void, p as *const c_void, 8 * n, self.s.raw(), pinned) };
                cuda(rc, "d2h stack")?;
                cols.push(v);
            }
            let att = cols.pop().unwrap_or_default();
            let hi = cols.pop().unwrap_or_default();
            let lo = cols.pop().unwrap_or_default();
            let tab = &self.tab_h.t;
            let a: Vec<B> = lo.par_iter().map(|&i| B::from(tab[i as usize])).collect();
            let bz: Vec<B> = hi.par_iter().map(|&i| B::from((i == 0) as u64)).collect();
            blocks.push(ExpBlockWit { lo, hi, att, a, bz });
        }
        Ok(blocks)
    }

    fn check(&self) -> Result<(), String> {
        self.check_on(self.s)
    }

    /// Reads `self.err` on stream `s`; single named `check_err` D2H site.
    pub(crate) fn check_on(&self, s: Stream) -> Result<(), String> {
        dv(sync(s), "sync")?;
        let w = dv(self.err.download_on(s), "err read")?.first().copied().unwrap_or(u32::MAX); // D2H-SITE check_err
        if w != 0 {
            return Err(format!("device error word {w:#x}"));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn check_err(&self) -> Result<(), String> {
        self.check()
    }

    #[cfg(test)]
    pub(crate) fn test_force_err(&mut self, bits: u32) -> Result<(), String> {
        // SAFETY: `self.err` holds 1 u32 on `self.s`.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                self.err.ptr_mut() as *mut c_void,
                &bits as *const u32 as *const c_void,
                4,
                self.s.raw(),
                0,
            )
        };
        cuda(rc, "test_force_err")?;
        dv(sync(self.s), "sync")
    }

    /// (stack offset in words, cells) of block `b`.
    fn block_at(&self, b: usize) -> Result<(usize, usize), String> {
        let mut off = 0usize;
        for (i, blk) in self.blocks.iter().enumerate() {
            let n = 1usize << (blk.nr + blk.nc);
            if i == b {
                return Ok((off, n));
            }
            off += 4 * n;
        }
        Err(format!("no block {b}"))
    }

    /// Column `k` (0 lo, 1 hi, 2 att) of block `b` of head `h`.
    fn col(&mut self, h: usize, b: usize, k: usize) -> Result<(*const u64, usize), String> {
        self.ensure(h)?;
        let (off, n) = self.block_at(b)?;
        let (base, hoff) = match &self.kat {
            Some(t) if h < t.heads => (t.stacks.ptr(), (h % t.chunk) * t.n_stack),
            Some(t) => return Err(format!("head {h} of {}", t.heads)),
            None => (self.stacks.ptr(), 0),
        };
        // SAFETY: the stack holds 4 n words per block from `off` (per head from `hoff`).
        Ok((unsafe { base.add(hoff + off + k * n) }, n))
    }

    /// Lifted slots of block `(h, b)`: 1 - mm, A, Bz, att, lo, hi, mm (each `3 n` words).
    pub fn fill_slots(&mut self, h: usize, b: usize, o: [*mut u64; 7]) -> Result<(), String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (lo, n) = self.col(h, b, 0)?;
        // SAFETY: as `col`; the outputs hold `3 n` words each (the caller's slots).
        let (hi, att) = unsafe { (lo.add(n), lo.add(2 * n)) };
        let blk = self.blocks[b];
        let st = self.s.raw();
        let err = self.err.ptr_mut() as *mut u32;
        // SAFETY: lengths as above.
        unsafe {
            cuda(zkml_wx_mask(blk.nc as u32, blk.row_lo as u64, n as u64, o[0], o[6], st), "wx mask")?;
            cuda(
                zkml_wx_slots(self.tab.ptr(), self.lb, lo, hi, att, n as u64, o[1], o[2], o[3], o[4], o[5], err, st),
                "wx slots",
            )?;
        }
        self.check()
    }

    /// Launches `zkml_wx_slots` (5 secret slots: A, Bz, att, lo, hi) on `st`
    /// without `zkml_wx_mask` or an intermediate host sync, returning the
    /// live contiguous `(lo, hi, att)` device pointers. Caller must call
    /// `check_on(st)` after the stream syncs.
    pub(crate) fn fill_5_slots_on(
        &mut self,
        h: usize,
        b: usize,
        o: [*mut u64; 5],
        st: Stream,
    ) -> Result<(*const u64, *const u64, *const u64), String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (lo, n) = self.col(h, b, 0)?;
        // SAFETY: `col` ensures chunk is synced on `self.s`; `o[0..5]` hold `3 n` words each.
        let (hi, att) = unsafe { (lo.add(n), lo.add(2 * n)) };
        let err = self.err.ptr_mut() as *mut u32;
        unsafe {
            cuda(
                zkml_wx_slots(self.tab.ptr(), self.lb, lo, hi, att, n as u64, o[0], o[1], o[2], o[3], o[4], err, st.raw()),
                "wx slots5",
            )?;
        }
        Ok((lo, hi, att))
    }

    /// Launches `zkml_wx_e` into caller-owned `dst` (`n` words) on `st` without
    /// allocation or intermediate host sync. Caller must call `check_on(st)`.
    pub(crate) unsafe fn e_into_on(&mut self, h: usize, b: usize, dst: *mut u64, st: Stream) -> Result<usize, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (lo, n) = self.col(h, b, 0)?;
        // SAFETY: `col` ensures chunk is synced on `self.s`; caller guarantees `dst` holds `n` words.
        let hi = unsafe { lo.add(n) };
        let blk = self.blocks[b];
        let err = self.err.ptr_mut() as *mut u32;
        unsafe {
            cuda(
                zkml_wx_e(self.tab.ptr(), self.lb, lo, hi, blk.nc as u32, blk.row_lo as u64, n as u64, dst, err, st.raw()),
                "wx e into",
            )?;
        }
        Ok(n)
    }

    /// Current K-ATTN `(chunk_size, loaded_chunk)` for chunk-ordered batching.
    pub fn kat_chunk_info(&self) -> Option<(usize, Option<usize>)> {
        self.kat.as_ref().map(|t| (t.chunk, t.live))
    }

    /// `e = (1 - mm) A Bz` of block `(h, b)` as canonical words.
    pub fn e_buf(&mut self, h: usize, b: usize) -> Result<ScrubBuf, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (lo, n) = self.col(h, b, 0)?;
        // SAFETY: as `col`.
        let hi = unsafe { lo.add(n) };
        let blk = self.blocks[b];
        let mut out = dv(self.eng.uninit(n), "e buf")?;
        let err = self.err.ptr_mut() as *mut u32;
        // SAFETY: `out` holds `n` words.
        unsafe {
            cuda(
                zkml_wx_e(self.tab.ptr(), self.lb, lo, hi, blk.nc as u32, blk.row_lo as u64, n as u64, out.ptr_mut(), err, self.s.raw()),
                "wx e",
            )?;
        }
        self.check()?;
        Ok(out)
    }

    /// `col_copy` after a refusal by name when the block has not `len` cells.
    pub fn col_copy_n(&mut self, h: usize, b: usize, k: usize, len: usize) -> Result<ScrubBuf, String> {
        let n = self.block_at(b)?.1;
        if n != len {
            return Err(format!("wit_dev: block {b} of head {h} has {n} cells, the layer expects {len}"));
        }
        self.col_copy(h, b, k)
    }

    /// A device copy of column `k` of block `(h, b)` (a `Class::Secret` block).
    pub fn col_copy(&mut self, h: usize, b: usize, k: usize) -> Result<ScrubBuf, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (p, n) = self.col(h, b, k)?;
        // `zkml_wx_copy` overwrites all `n` words and takes no error word.
        let mut out = dv(self.eng.uninit(n), "col copy")?;
        // SAFETY: both hold `n` words.
        cuda(unsafe { zkml_wx_copy(p, out.ptr_mut(), n as u64, self.s.raw()) }, "wx copy")?;
        Ok(out)
    }

    /// Column `k` of block `(h, b)` to `dst` on the device (`n` words); returns `n`.
    ///
    /// # Safety
    /// `dst` must hold the block's cell count.
    pub unsafe fn copy_to(&mut self, h: usize, b: usize, k: usize, dst: *mut u64) -> Result<usize, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (p, n) = self.col(h, b, k)?;
        // SAFETY: the caller's contract and `col`.
        cuda(unsafe { zkml_wx_copy(p, dst, n as u64, self.s.raw()) }, "wx copy to")?;
        Ok(n)
    }

    /// Cells of block `b`.
    pub fn cells(&self, b: usize) -> Result<usize, String> {
        self.block_at(b).map(|x| x.1)
    }

    /// The MLE of column `k` of block `(h, b)` at `z` (a coordinate-wise dot with `eq`).
    #[cfg(any(test, feature = "skel"))]
    pub fn mle<C: zkml_reduction::fasr_next::field::ChallengeField>(
        &mut self,
        h: usize,
        b: usize,
        k: usize,
        z: &[C],
    ) -> Result<C, String> {
        let (p, n) = self.col(h, b, k)?;
        if z.len() != n.trailing_zeros() as usize {
            return Err("point length".into());
        }
        let e = dv(self.eng.eq(&crate::gpu1to1::ak3_layer::e3s(z)), "eq")?;
        let v = dv(self.eng.dot(&e, p, 1), "dot")?;
        self.check()?;
        crate::gpu1to1::ak3_layer::to_c(v)
    }

    /// [`Self::mle`] of several columns of 1 block at 1 point: `eq` is built once.
    #[cfg(any(test, feature = "skel"))]
    pub fn mle_cols<C: zkml_reduction::fasr_next::field::ChallengeField>(
        &mut self,
        h: usize,
        b: usize,
        ks: &[usize],
        z: &[C],
    ) -> Result<Vec<C>, String> {
        let e = dv(self.eng.eq(&crate::gpu1to1::ak3_layer::e3s(z)), "eq")?;
        let mut ptrs = Vec::with_capacity(ks.len());
        for &k in ks {
            let (p, n) = self.col(h, b, k)?;
            if z.len() != n.trailing_zeros() as usize {
                return Err("point length".into());
            }
            ptrs.push(p);
        }
        let vals = dv(self.eng.dot_batch(&e, &ptrs, 1), "dot")?;
        let out: Result<Vec<C>, String> = vals.into_iter().map(crate::gpu1to1::ak3_layer::to_c).collect();
        let out = out?;
        self.check()?;
        Ok(out)
    }

    /// Factored 3-column MLE for `[0, 1, 2]` (lo, hi, att) avoiding the 2^n `eq`
    /// buffer allocation/scrub; falls back to [`Self::mle_cols`] otherwise.
    #[cfg(any(test, feature = "skel"))]
    pub fn mle_cols_fast<C: zkml_reduction::fasr_next::field::ChallengeField>(
        &mut self,
        h: usize,
        b: usize,
        ks: &[usize],
        z: &[C],
    ) -> Result<Vec<C>, String> {
        let nb = z.len();
        if ks != [0, 1, 2] || !(2..=28).contains(&nb) {
            return self.mle_cols(h, b, ks, z);
        }
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (lo, n) = self.col(h, b, 0)?;
        if nb != n.trailing_zeros() as usize {
            return Err("point length".into());
        }
        let nc = nb / 2;
        let nr = nb - nc;
        let max_side = 1usize << nr.max(nc);
        let need_eq = 2 * 3 * max_side;
        if self.mle_ws.as_ref().is_none_or(|w| w.3 < need_eq || w.2.len() < 9) {
            let eq_buf = dv(self.eng.uninit(need_eq), "mle eq")?;
            let part = dv(self.eng.uninit(1024 * 3 * 3), "mle part")?;
            let out3 = dv(DevBuf::<u64>::zeroed_on(9, Class::Work, self.s), "mle out")?;
            self.mle_ws = Some((eq_buf, part, out3, need_eq));
        }
        let Some((eq_buf, part, out3, _)) = self.mle_ws.as_mut() else {
            return Err("mle_ws missing".into());
        };
        let pt: Vec<u64> = crate::gpu1to1::ak3_layer::e3s(z).into_iter().flat_map(|e| e).collect();
        // SAFETY: `lo` holds `3 n` words (`lo`, `hi`, `att`); `eq_buf` holds `2 * 3 * max_side` words.
        unsafe {
            let hi = lo.add(n);
            let att = lo.add(2 * n);
            let e_r = eq_buf.ptr_mut();
            let e_c = eq_buf.ptr_mut().add(3 * max_side);
            cuda(
                crate::gpu1to1::ak3_ffi::zkml_1to1_expf_mle3_dot(
                    pt.as_ptr(),
                    nr as u32,
                    nc as u32,
                    lo,
                    hi,
                    att,
                    e_r,
                    e_c,
                    part.ptr_mut(),
                    out3.ptr_mut(),
                    self.s.raw(),
                ),
                "expf mle3",
            )?;
        }
        let w = dv(out3.download_slice_on(0, 9, self.s), "mle3 dl")?;
        let mut out = Vec::with_capacity(3);
        for c in w.chunks_exact(3) {
            out.push(crate::gpu1to1::ak3_layer::to_c([c[0], c[1], c[2]])?);
        }
        Ok(out)
    }

    /// Batched factored 3-column MLE for `[0, 1, 2]` (lo, hi, att) across many
    /// chunk-ordered ExpBlock openings with 1 download instead of 1 sync per block.
    #[cfg(any(test, feature = "skel"))]
    pub fn mle_cols_batch_fast<C: zkml_reduction::fasr_next::field::ChallengeField>(
        &mut self,
        items: &[(usize, usize, &[C])],
    ) -> Result<Vec<Vec<C>>, String> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let mut max_side = 0usize;
        for &(_, _, z) in items {
            let nb = z.len();
            if !(2..=28).contains(&nb) {
                return Err("mle batch: unsupported log_size".into());
            }
            let nc = nb / 2;
            let nr = nb - nc;
            max_side = max_side.max(1usize << nr.max(nc));
        }
        let need_eq = 2 * 3 * max_side;
        let need_out = 9 * items.len();
        if self.mle_ws.as_ref().is_none_or(|w| w.3 < need_eq || w.2.len() < need_out) {
            let eq_buf = dv(self.eng.uninit(need_eq), "mle eq")?;
            let part = dv(self.eng.uninit(1024 * 3 * 3), "mle part")?;
            let out_buf = dv(DevBuf::<u64>::zeroed_on(need_out, Class::Work, self.s), "mle out batch")?;
            self.mle_ws = Some((eq_buf, part, out_buf, need_eq));
        }
        for (idx, &(h, b, z)) in items.iter().enumerate() {
            let nb = z.len();
            let (lo, n) = self.col(h, b, 0)?;
            if nb != n.trailing_zeros() as usize {
                return Err("point length".into());
            }
            let nc = nb / 2;
            let nr = nb - nc;
            let side = 1usize << nr.max(nc);
            let pt: Vec<u64> = crate::gpu1to1::ak3_layer::e3s(z).into_iter().flat_map(|e| e).collect();
            let Some((eq_buf, part, out_buf, _)) = self.mle_ws.as_mut() else {
                return Err("mle_ws missing".into());
            };
            // SAFETY: `lo` holds `3 n` words on live chunk; `out_buf` holds `9 * items.len()` words;
            // all launches serialize on `self.s` (including any `kat_run` chunk switch inside `col`).
            unsafe {
                let hi = lo.add(n);
                let att = lo.add(2 * n);
                let e_r = eq_buf.ptr_mut();
                let e_c = eq_buf.ptr_mut().add(3 * side);
                cuda(
                    crate::gpu1to1::ak3_ffi::zkml_1to1_expf_mle3_dot(
                        pt.as_ptr(),
                        nr as u32,
                        nc as u32,
                        lo,
                        hi,
                        att,
                        e_r,
                        e_c,
                        part.ptr_mut(),
                        out_buf.ptr_mut().add(9 * idx),
                        self.s.raw(),
                    ),
                    "expf mle3 batch",
                )?;
            }
        }
        let Some((_, _, out_buf, _)) = self.mle_ws.as_ref() else {
            return Err("mle_ws missing".into());
        };
        let w = dv(out_buf.download_slice_on(0, need_out, self.s), "mle3 batch dl")?;
        let mut all = Vec::with_capacity(items.len());
        for blk in w.chunks_exact(9) {
            let mut v = Vec::with_capacity(3);
            for c in blk.chunks_exact(3) {
                v.push(crate::gpu1to1::ak3_layer::to_c([c[0], c[1], c[2]])?);
            }
            all.push(v);
        }
        Ok(all)
    }
}

/// `ZKML_SMAXDEV`: a held witness keeps the smax column on the device only (default off). Open profile only: a set flag
/// under a private profile panics by name (the smax column is a named Secret copy otherwise).
pub fn smax_dev_on() -> bool {
    crate::v4_route::flag_open_only("ZKML_SMAXDEV")
}

/// Starts the T-SC1 launch logs (the engine's and this file's).
pub fn tsc1_start() -> Result<(), String> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    crate::gpu1to1::ak3::launch_log_start();
    // SAFETY: no pointers. K-ATTN keeps a word log (5 words per launch).
    let rc = unsafe {
        zkml_wx_log(1);
        crate::gpu1to1::kattn_ffi::kattn_launch_log(1)
    };
    if rc != 0 {
        return Err(format!("{REFUSAL}: kattn launch log rc {rc}"));
    }
    Ok(())
}

pub use crate::gpu1to1::tsc1_cmp::Tsc1Rec;

/// Stops the logs and returns the 3 lists.
pub fn tsc1_take() -> Result<Tsc1Rec, String> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    let ak3 = crate::gpu1to1::ak3::launch_log_take();
    // SAFETY: a null `out` only counts; then `out` holds `n` words.
    let (wx, kattn) = unsafe {
        zkml_wx_log(0);
        crate::gpu1to1::kattn_ffi::kattn_launch_log(0);
        let n = zkml_wx_log_read(std::ptr::null_mut(), 0);
        let mut w = vec![0u32; n as usize];
        zkml_wx_log_read(w.as_mut_ptr(), n);
        let kn = crate::gpu1to1::kattn_ffi::kattn_launch_read(std::ptr::null_mut(), 0);
        if kn < 0 {
            return Err(format!("{REFUSAL}: kattn launch read {kn}"));
        }
        let mut kw = vec![0u32; kn as usize];
        let rc = crate::gpu1to1::kattn_ffi::kattn_launch_read(kw.as_mut_ptr(), kn as u32);
        if rc != kn {
            return Err(format!("{REFUSAL}: kattn launch read {rc} of {kn}"));
        }
        (w, kw)
    };
    Ok(Tsc1Rec { ak3, wx, kattn })
}

/// Stops the logs and prints their counts and hash: equal for 2 proofs of the
/// same shape, whatever the secrets.
pub fn tsc1_report() -> Result<(), String> {
    eprintln!("{}", tsc1_take()?.line());
    Ok(())
}

/// Public line of a held layer just before its replay: the WX launches so far.
/// A peek: the logs keep running, and `tsc1_report` still prints the full line.
pub fn held_stage_report(layer: u32) {
    if !held_on() {
        return;
    }
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    // SAFETY: a null `out` only counts.
    let n = unsafe { zkml_wx_log_read(std::ptr::null_mut(), 0) };
    eprintln!("[WIT-HELD-STAGE] layer={layer} wx_launches={}", n / 4);
}

/// Key of a held workspace: (layer, kind, instance); never a heap pointer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HeldKey {
    pub layer: u32,
    pub kind: u8,
    pub instance: u32,
}

impl HeldKey {
    pub const KIND_EXP: u8 = 1;
    pub const LEGACY: HeldKey = HeldKey { layer: u32::MAX, kind: 0, instance: 0 };
    pub fn exp(layer: u32, instance: u32) -> HeldKey {
        HeldKey { layer, kind: Self::KIND_EXP, instance }
    }
}

thread_local! {
    static HELD: std::cell::RefCell<Option<(HeldKey, ExpDev)>> = const { std::cell::RefCell::new(None) };
    /// Optional P2-only reuse of the device `TabExp` (`Class::Secret`); cleared on `TabCacheGuard` drop/unwind.
    static TAB_CACHE: std::cell::RefCell<(bool, Option<(std::sync::Arc<d1::TabExp>, ScrubBuf)>)> =
        const { std::cell::RefCell::new((false, None)) };
    /// Test-only runtime switch: 1 plants a `Class::Work` slot, 2 turns the guard off.
    #[cfg(test)]
    static GUARD_CONTROL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

fn take_cached_tab(tab_h: &std::sync::Arc<d1::TabExp>) -> Option<ScrubBuf> {
    TAB_CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if !g.0 {
            return None;
        }
        if g.1.as_ref().is_some_and(|(h, _)| std::sync::Arc::ptr_eq(h, tab_h)) {
            g.1.take().map(|(_, b)| b)
        } else {
            None
        }
    })
}

fn park_cached_tab(tab_h: std::sync::Arc<d1::TabExp>, tab: ScrubBuf) -> Option<ScrubBuf> {
    TAB_CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if g.0 {
            g.1 = Some((tab_h, tab));
            None
        } else {
            Some(tab)
        }
    })
}

/// Scoped guard that reuses `ExpDev.tab` (`256 MiB`) across consecutive P2 layers, then scrubs & frees on drop/unwind.
pub struct TabCacheGuard(bool);

impl TabCacheGuard {
    pub fn new() -> Self {
        let prev = TAB_CACHE.with(|c| {
            let mut g = c.borrow_mut();
            let prev = g.0;
            g.0 = true;
            prev
        });
        TabCacheGuard(prev)
    }
}

impl Default for TabCacheGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TabCacheGuard {
    fn drop(&mut self) {
        TAB_CACHE.with(|c| {
            let mut g = c.borrow_mut();
            g.0 = self.0;
            if !self.0 {
                g.1 = None;
            }
        });
    }
}

#[cfg(test)]
pub(crate) fn tab_cache_state_for_test() -> (bool, bool) {
    TAB_CACHE.with(|c| {
        let g = c.borrow();
        (g.0, g.1.is_some())
    })
}

#[cfg(test)]
pub(crate) fn park_cached_tab_for_test(tab_h: std::sync::Arc<d1::TabExp>, tab: ScrubBuf) -> Option<ScrubBuf> {
    park_cached_tab(tab_h, tab)
}

#[cfg(test)]
pub(crate) fn take_cached_tab_for_test(tab_h: &std::sync::Arc<d1::TabExp>) -> Option<ScrubBuf> {
    take_cached_tab(tab_h)
}

/// Static + runtime predicate matching `exp_dev_new`: true when layers will install a held `ExpDev`.
pub fn will_hold() -> bool {
    zkml_reduction::runtime::wit_dev_flag()
        && zkml_reduction::skel::stages().c2p
        && zkml_reduction::runtime::flag_default_on("ZKML_C3_DEV")
        && tsc1_gate(zkml_reduction::runtime::wit_dev_mode()).is_ok()
}

#[cfg(test)]
pub fn guard_control_set(v: u8) {
    GUARD_CONTROL.with(|c| c.set(v));
}

impl ExpDev {
    /// R-201 guard: every held slot buffer is `Class::Secret`. Returns the
    /// count checked (nonzero), or the name of the first buffer that is not.
    pub fn class_audit(&self) -> Result<usize, String> {
        let mut v: Vec<(&str, Class)> = vec![
            ("tab", self.tab.class()),
            ("mask", self.mask.class()),
            ("scores", self.scores.class()),
            ("stacks", self.stacks.class()),
            ("smax", self.smax.class()),
            ("denoms", self.denoms.class()),
        ];
        if let Some(k) = &self.kat {
            v.extend([
                ("kat.stacks", k.stacks.class()),
                ("kat.smax", k.smax.class()),
                ("kat.den", k.den.class()),
                ("kat.argf", k.argf.class()),
                ("kat.ws", k.ws.class()),
                ("kat.tj", k.tj.class()),
                ("kat.smax_all", k.smax_all.class()),
            ]);
            if let Some(q) = &k.q {
                v.push(("kat.q", q.class()));
            }
            if let Some(c) = &k.k {
                v.push(("kat.k", c.class()));
            }
        }
        #[cfg(test)]
        match GUARD_CONTROL.with(|c| c.get()) {
            1 => v.push(("planted", Class::Work)),
            2 => return Ok(v.len()),
            _ => {}
        }
        match v.iter().find(|(_, c)| *c != Class::Secret) {
            Some((n, _)) => Err(format!("{HELD_ABORT}: held slot buffer {n} is not Class::Secret")),
            None => Ok(v.len()),
        }
    }
}

/// Calls of a denominator download (a `den`/`denoms` buffer to the host).
pub static DEN_D2H: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
impl ExpDev {
    /// Planted control of the D2H probe: 1 host copy of a secret block.
    pub fn plant_secret_d2h(&self) -> Result<usize, String> {
        dv(self.smax.download_on(self.s), "planted d2h").map(|v| v.len())
    }

    /// Third planted copy: a den download through the counted site.
    pub fn plant_den_d2h(&self) -> Result<usize, String> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        DEN_D2H.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        dv(self.denoms.download_on(self.s), "planted den d2h").map(|v| v.len())
    }

    /// Second planted copy: the k2 byte path (`d2h_bytes`), not `download_on`.
    pub fn plant_k2_d2h(&self) -> Result<usize, String> {
        let mut out = vec![0u8; 8 * self.smax.len()];
        crate::gpu1to1::k2::d2h_bytes_on(&mut out, self.smax.ptr() as *const c_void, crate::gpu1to1::k2::Stream::from_raw_usize(self.s.raw() as usize))
            .map_err(|e| format!("planted k2 d2h: {e:?}"))?;
        Ok(out.len())
    }
}

/// Keeps the workspace for the consumers of this layer (until [`held_release`]).
pub fn held_install(d: ExpDev) {
    HELD.with(|h| *h.borrow_mut() = Some((HeldKey::LEGACY, d)));
}

/// Keyed install under the R-201 guard: slot buffers `Class::Secret`, no
/// workspace left from an earlier layer. A refusal is fatal.
pub fn held_install_keyed(key: HeldKey, d: ExpDev) -> Result<usize, String> {
    let n = d.class_audit()?;
    HELD.with(|h| {
        let mut g = h.borrow_mut();
        if let Some((k, _)) = g.as_ref() {
            return Err(format!("{HELD_ABORT}: held workspace {k:?} not cleared at layer end"));
        }
        *g = Some((key, d));
        Ok(n)
    })
}

pub fn held_on() -> bool {
    HELD.with(|h| h.borrow().is_some())
}

/// Runs `f` on the held workspace; a refusal is fatal (the transcript has begun).
pub fn with_held<R>(f: impl FnOnce(&mut ExpDev) -> Result<R, String>) -> Result<R, String> {
    HELD.with(|h| {
        let mut g = h.borrow_mut();
        let (_, d) = g.as_mut().ok_or_else(|| format!("{HELD_ABORT}: no held exp witness"))?;
        f(d).map_err(|e| format!("{HELD_ABORT}: the device exp witness refused: {e}"))
    })
}

/// [`with_held`] for the holder of `key`; another key refuses.
pub fn with_held_keyed<R>(key: HeldKey, f: impl FnOnce(&mut ExpDev) -> Result<R, String>) -> Result<R, String> {
    HELD.with(|h| {
        let mut g = h.borrow_mut();
        let (k, d) = g.as_mut().ok_or_else(|| format!("{HELD_ABORT}: no held exp witness"))?;
        if *k != key {
            return Err(format!("{HELD_ABORT}: held key {k:?} is not {key:?}"));
        }
        f(d).map_err(|e| format!("{HELD_ABORT}: the device exp witness refused: {e}"))
    })
}

/// Layer end: scrubs the workspace of `layer` (other layers stay).
pub fn held_release_layer(layer: u32) -> Result<bool, String> {
    let mine = HELD.with(|h| h.borrow().as_ref().is_some_and(|(k, _)| k.layer == layer));
    if mine {
        held_release()?;
    }
    Ok(mine)
}

/// Zeroes and frees the held workspace.
pub fn held_release() -> Result<(), String> {
    if held_on() {
        tsc1_report()?;
    }
    match HELD.with(|h| h.borrow_mut().take()) {
        Some((_, d)) => d.finish().map_err(|e| format!("{HELD_ABORT}: scrub refused: {e}")),
        None => Ok(()),
    }
}
