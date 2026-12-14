//! WF: witness-forward twins (flag `ZKML_1TO1_WF`).
//!
//! `hook_hedge` is the device twin of the scan at the front of
//! `resident::mlp::sound::cast_h_operand`: `scale::guard_budget`, the magnitudes
//! of `h` and the per-block operand fracs. The kernel (`cuda/1to1/wf_hedge.cu`)
//! reads `h` where it sits and returns the per-block maxima and 2 scalars.
//!
//! Why these suffice. Let `m_i` be the centred magnitude of `h_i * 2^A` at the
//! analytic frac `A`, `need` the bit length of `max m_i`, and `d` the least
//! trailing-zero count of the nonzero `m_i` (the OR of all `m_i` has it). The
//! pin tightens the frac to `A - min(d, A)`; every `m_i` is divisible by
//! `2^min(d, A)`, so the magnitude at the tight frac is `m_i >> s` exactly, and a
//! max commutes with the shift.
//!
//! Secrets: `h` is secret. The grid comes from `n` and the block size only.
//! The block maxima are the "mlp.h block exhibits" of the leak list; the 2
//! scalars set the public frac. Nothing else leaves the device.

use crate::fp8::Fp8;
use crate::gpu1to1::a8::{self, cuda, fault, input_view, Stage};
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::model::a8 as model;
use crate::gpu1to1::wf_ffi as ffi;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::scale::{self, Frac};

pub const KEYS: &[&str] = &["sub.1to1.wf.hedge", "sub.1to1.wf.acc", "sub.1to1.wf.attn"];

thread_local! {
    /// (device address, bytes) the next fp8 cast writes its codes to.
    static DEST: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static DEST_HIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Armed destination for the codes of one cast (`wf_codes::CodeSet::cast`).
pub(crate) struct DestScope;

pub(crate) fn dest_scope(ptr: usize, bytes: usize) -> DestScope {
    DEST.with(|d| d.set(Some((ptr, bytes))));
    DEST_HIT.with(|h| h.set(false));
    DestScope
}

impl DestScope {
    /// Disarms; true when the device cast wrote the destination.
    pub(crate) fn finish(self) -> bool {
        DEST_HIT.with(|h| h.replace(false))
    }
}

impl Drop for DestScope {
    fn drop(&mut self) {
        DEST.with(|d| d.set(None));
    }
}

/// The armed destination when it holds exactly `bytes`.
pub(crate) fn dest_for(bytes: usize) -> Option<usize> {
    DEST.with(|d| d.get()).filter(|&(_, n)| n == bytes).map(|(p, _)| p)
}

pub(crate) fn dest_written() {
    DEST_HIT.with(|h| h.set(true));
}

/// What `cast_h_operand` takes from the scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HedgeScan {
    pub h_frac: u32,
    pub h_op_frac: u32,
    pub block_fracs: Vec<u32>,
}

/// The raw device reading, before the frac rules.
pub(crate) struct HedgeRead {
    pub block_max: Vec<u64>,
    pub max_all: u64,
    pub or_all: u64,
}

/// Runs the kernel over `x` (`n` elements) at analytic frac `analytic`.
pub(crate) fn dev_hedge_read(
    x: &crate::gpu1to1::mirror::DevView<B>,
    analytic: u32,
    block: usize,
) -> DevResult<HedgeRead> {
    let n = x.len();
    if n == 0 || block == 0 {
        return Err(DevErr::Shape("wf: hedge shape"));
    }
    let nb = n.div_ceil(block);
    let p2 = model::pow2(i32::try_from(analytic).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("wf: hedge frac"))?;
    let mut bmax = DevBuf::<u64>::zeroed_on(nb, Class::Work, Stream::main())?;
    let mut glob = DevBuf::<u64>::zeroed_on(2, Class::Work, Stream::main())?;
    fault(Stage::Launch)?;
    // SAFETY: x holds n elements, bmax nb u64, glob 2 u64.
    let rc = unsafe {
        ffi::zkml_1to1_wf_hedge(
            x.ptr(),
            n as i64,
            p2,
            block as i64,
            bmax.ptr_mut() as *mut u64,
            glob.ptr_mut() as *mut u64,
            Stream::main().raw(),
        )
    };
    cuda(rc, "wf: hedge kernel")?;
    fault(Stage::Download)?;
    let block_max = bmax.download_on(Stream::main())?;
    let g = glob.download_on(Stream::main())?;
    if block_max.len() != nb || g.len() != 2 {
        return Err(DevErr::Shape("wf: hedge download"));
    }
    Ok(HedgeRead { block_max, max_all: g[0], or_all: g[1] })
}

/// The frac rules of `guard_budget` and `cast_h_operand` on a reading.
/// `Err`: the pin must run (and panic with its own text).
pub(crate) fn scan_of(r: &HedgeRead, analytic: u32) -> DevResult<HedgeScan> {
    scan_of_mode(r, analytic, false)
}

/// `declared`: rule L6' is in force, so the declared frac is the analytic one and
/// the magnitudes stay at it (the pin still runs `guard_budget` first).
pub(crate) fn scan_of_mode(r: &HedgeRead, analytic: u32, declared: bool) -> DevResult<HedgeScan> {
    let nb = r.block_max.len();
    if r.block_max.iter().copied().max().unwrap_or(0) != r.max_all {
        return Err(DevErr::Shape("wf: hedge max mismatch"));
    }
    if r.max_all == 0 {
        // All zero: `guard_budget` answers frac 0, every magnitude is 0.
        let f = if declared { analytic } else { 0 };
        let o = scale::operand_frac::<Fp8>(0);
        return Ok(HedgeScan { h_frac: f, h_op_frac: if declared { o } else { 0 }, block_fracs: vec![if declared { o } else { 0 }; nb] });
    }
    let need = 64 - r.max_all.leading_zeros();
    let drop = r.or_all.trailing_zeros().min(analytic);
    let bits = need - drop;
    if bits > scale::MANTISSA_BITS {
        return Err(DevErr::Shape("wf: hedge over budget"));
    }
    scale::check_headroom(crate::resident::mlp::sound::H_SITE, bits);
    // Declared mode reads the magnitudes at the analytic frac, so no shift.
    let sh = if declared { 0 } else { drop };
    Ok(HedgeScan {
        h_frac: if declared { analytic } else { analytic - drop },
        h_op_frac: scale::operand_frac::<Fp8>(r.max_all >> sh),
        block_fracs: r.block_max.iter().map(|&m| scale::operand_frac::<Fp8>(m >> sh)).collect(),
    })
}

fn hedge_twin(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: Frac,
    block: usize,
    declared: bool,
) -> DevResult<HedgeScan> {
    let x = input_view(p, h)?;
    let r = dev_hedge_read(&x, analytic.get(), block)?;
    drop(x);
    let out = scan_of_mode(&r, analytic.get(), declared)?;
    if crate::gpu1to1::flags::gate_mode() {
        let hv = a8::host_of(p, h);
        let pin = host_scan_mode(&hv, analytic, block, declared)?;
        a8::gate_check("sub.1to1.wf.hedge", &[out.h_frac, out.h_op_frac], &[pin.h_frac, pin.h_op_frac])?;
        a8::gate_check("sub.1to1.wf.hedge", &out.block_fracs, &pin.block_fracs)?;
    }
    Ok(out)
}

/// The pin's own scan, as `cast_h_operand` runs it (gate mode and tests).
pub(crate) fn host_scan(hv: &[B], analytic: Frac, block: usize) -> DevResult<HedgeScan> {
    host_scan_mode(hv, analytic, block, false)
}

pub(crate) fn host_scan_mode(hv: &[B], analytic: Frac, block: usize, declared: bool) -> DevResult<HedgeScan> {
    let h_frac = scale::guard_budget(crate::resident::mlp::sound::H_SITE, hv, analytic)
        .map_err(|_| DevErr::Shape("wf: pin guard refused"))?
        .get();
    let h_frac = if declared { analytic.get() } else { h_frac };
    let mags: Vec<u64> = hv
        .iter()
        .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, h_frac, 64).map_or(0, |(_, m)| m))
        .collect();
    Ok(HedgeScan {
        h_frac,
        h_op_frac: scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap_or(0)),
        block_fracs: scale::block_operand_fracs::<Fp8>(&mags, block),
    })
}

/// `cast_h_operand`: the guard, the magnitudes and the block fracs, on the
/// device. `None` runs the pin body.
/// `declared` is `skel::h_analytic_on()` (rule L6').
pub fn hook_hedge(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: Frac,
    block: usize,
    declared: bool,
) -> Option<HedgeScan> {
    if p.is_timing_only() || a8::frac_trace_on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.wf.hedge");
    let r = pr.try_dev(|| crate::profile::timed("sub.1to1.wf.hedge", || hedge_twin(p, h, analytic, block, declared)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

fn acc_twin(p: &mut GpuPipeline, a: &DeviceResident<B>, x: &DeviceResident<B>) -> DevResult<DeviceResident<B>> {
    if a.len() != x.len() || a.len() == 0 {
        return Err(DevErr::Shape("wf: acc shape"));
    }
    let av = input_view(p, a)?;
    let xv = input_view(p, x)?;
    let gm = a8::dev_add_class(&av, &xv, true)?;
    drop((av, xv));
    let out = p.adopt_device(gm, Vec::new(), true);
    if crate::gpu1to1::flags::gate_mode() {
        let (ha, hx) = (a8::host_of(p, a), a8::host_of(p, x));
        let pin: Vec<B> = ha.iter().zip(&hx).map(|(&u, &v)| u + v).collect();
        let got = p.materialize(&out);
        a8::gate_check("sub.1to1.wf.acc", &got, &pin)?;
    }
    Ok(out)
}

/// `fwd.attn.requant`: the per-head sum `acc + x` on the device, so the sum
/// leaves the device once per layer and not once per head. `None` runs the pin
/// body (the caller then reads `acc` back first).
pub fn hook_acc(p: &mut GpuPipeline, acc: &DeviceResident<B>, x: &DeviceResident<B>) -> Option<DeviceResident<B>> {
    if p.is_timing_only() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.wf.acc");
    let r = pr.try_dev(|| crate::profile::timed("sub.1to1.wf.acc", || acc_twin(p, acc, x)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// L7a: the arm of `wf.acc` in the attention forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccArm {
    /// No device head sum (the pin path).
    Off,
    /// The open-profile twin (`ZKML_1TO1_WF`), unchanged.
    Open,
    /// The private profile with `ZKML_WF_ACC_PRIV`: the head sum stays on the device.
    Private,
}

/// `ZKML_WF_ACC_PRIV`: lifts `wf.acc` alone under hiding (a plain word; the hedge
/// and the K-ATTN twin stay refused by `wf_decide`). Refused by name under private
/// profiles until lifted in `v4_route::LIFTED`.
pub(crate) fn acc_priv_flag() -> bool {
    crate::v4_route::flag_open_only("ZKML_WF_ACC_PRIV")
}

/// The arm, from public values only. Under hiding with the flag set, a missing
/// precondition is a refusal by name before any launch: there is no host sum of
/// Secret data to fall back to.
pub(crate) fn acc_arm_of(
    wf_on: bool,
    hiding: bool,
    priv_flag: bool,
    head_dom: bool,
    timing: bool,
    lazy: bool,
) -> Result<AccArm, String> {
    if !hiding {
        return Ok(if wf_on { AccArm::Open } else { AccArm::Off });
    }
    if !priv_flag {
        return Ok(AccArm::Off);
    }
    let need = [(head_dom, "not the head-domain requant"), (!timing, "timing run"), (lazy, "lazy mirror off")];
    for (ok, why) in need {
        if !ok {
            return Err(format!("[1TO1-REFUSED] wf.acc under the private profile: {why}: no host sum of Secret data"));
        }
    }
    Ok(AccArm::Private)
}

#[cfg(test)]
thread_local! {
    /// Test hook: the text of the last private abort (the panic message is fixed).
    pub(crate) static LAST_ABORT: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Test hook: the launch log of `acc_private`: (site, n elements, grid).
    pub(crate) static ACC_LAUNCHES: std::cell::RefCell<Vec<(&'static str, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The one abort of the private head sum: a fixed text with the site, no value of
/// the data, then a panic. The pin body never runs after it.
pub(crate) fn private_abort(text: &str) -> ! {
    eprintln!("{text}");
    #[cfg(test)]
    LAST_ABORT.with(|a| *a.borrow_mut() = text.to_string());
    panic!("[1TO1-ABORT-PRIVATE] wf.acc: no host fallback of Secret data") // 1TO1-PANIC-OK: fail-closed
}

/// A host read or sum of the head sum under the private arm.
pub(crate) fn private_host_sum_abort(site: &str) -> ! {
    private_abort(&format!("[1TO1-ABORT-PRIVATE] {site}: the head sum of Secret data stays on the device"))
}

/// An operand without a device copy aborts by name: it would be uploaded as `Class::Work`.
pub(crate) fn require_resident(v: Option<crate::gpu1to1::mirror::DevView<B>>) -> crate::gpu1to1::mirror::DevView<B> {
    v.unwrap_or_else(|| private_abort("[1TO1-ABORT-PRIVATE] sub.1to1.wf.acc: an operand is not device-resident"))
}

/// `wf.acc` under the private arm: both operands must already be device-resident
/// (an upload of Secret data as `Class::Work` is refused), the sum is `Class::Secret`,
/// and a device failure aborts by name.
pub(crate) fn acc_private(p: &mut GpuPipeline, acc: &DeviceResident<B>, x: &DeviceResident<B>) -> DeviceResident<B> {
    use crate::gpu1to1::mirror::from_resident;
    crate::gpu1to1::trace::mark_label("wf.acc");
    if p.is_timing_only() {
        private_abort("[1TO1-ABORT-PRIVATE] sub.1to1.wf.acc: timing run");
    }
    let (av, xv) = (require_resident(from_resident(acc)), require_resident(from_resident(x)));
    if av.len() != xv.len() || av.len() == 0 {
        private_abort("[1TO1-ABORT-PRIVATE] sub.1to1.wf.acc: shape");
    }
    let n = av.len();
    #[cfg(test)]
    ACC_LAUNCHES.with(|l| l.borrow_mut().push(("a8_add_kernel", n, n.div_ceil(256))));
    let mut pr = TwinProbe::new_private("sub.1to1.wf.acc");
    let gm = pr.try_dev(|| crate::profile::timed("sub.1to1.wf.acc", || a8::dev_add_class(&av, &xv, true)));
    let Some(gm) = gm else {
        let _ = ffi::clear_error();
        private_abort("[1TO1-ABORT-PRIVATE] sub.1to1.wf.acc: the device add failed");
    };
    eprintln!("[WF-ACC-PRIV] launches=1 words={n}");
    drop((av, xv));
    p.adopt_device(gm, Vec::new(), true)
}

/// Inputs of `hook_attn`: E4M3 codes of the fp8 operands, per head and group.
pub struct AttnIn<'a> {
    pub ns: usize,
    pub nd: usize,
    pub cfg: &'a crate::wide_exp::WideExpConfig,
    pub q: Vec<&'a [Fp8]>,
    pub k: Vec<&'a [Fp8]>,
    pub v: Vec<&'a [Fp8]>,
    /// Frac of `av` per kv group.
    pub vf: Vec<u32>,
}

/// Per head: `av` as exact integers at the group's `vf`, and the row sums.
pub type AttnOut = Vec<(Vec<i128>, Vec<u128>)>;

fn code_of(f: &Fp8) -> u8 {
    ((f.sign as u8) << 7) | (f.exp << 3) | f.mantissa
}

fn codes(v: &[Fp8]) -> Vec<u8> {
    v.iter().map(code_of).collect()
}

struct TjCache(DevBuf<u32>);
// SAFETY: a device buffer is only read through its pointer on one stream.
unsafe impl Send for TjCache {}

/// `T_j` words on the device, built once per process and config.
pub(crate) fn tj_ptr(sh: &kattn::Shape, tab: &[u64], st: Stream) -> DevResult<*const u32> {
    use std::sync::Mutex;
    static TJ: Mutex<Vec<((u32, u32, u32), TjCache)>> = Mutex::new(Vec::new());
    let key = (sh.lb, sh.db, sh.out);
    let mut g = TJ.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, c)) = g.iter().find(|(k, _)| *k == key) {
        return Ok(c.0.ptr() as *const u32);
    }
    let dtab = DevBuf::<u64>::upload_on(tab, Class::Work, st)?;
    let mut dtj = DevBuf::<u32>::zeroed_on(sh.tj_words(), Class::Work, st)?;
    // SAFETY: `dtab` holds 2^lb words, `dtj` holds `tj_words` words.
    unsafe { kattn::tj_from_tab(sh, dtab.ptr() as *const u64, dtj.ptr_mut() as *mut u32, st.raw())? };
    st.sync()?;
    drop(dtab);
    let p = dtj.ptr() as *const u32;
    g.push((key, TjCache(dtj)));
    Ok(p)
}

use crate::gpu1to1::kattn;

/// `av` and the row sums stay on the device when `keep_dev`; `host` false
/// leaves the host vectors empty (the caller reads only the device copies).
fn attn_twin(inp: &AttnIn, keep_dev: bool, host: bool) -> DevResult<(AttnOut, Vec<crate::gpu1to1::fwd5::HeadDev>)> {
    use zkml_reduction::cast_exact_ref::exp as d1;
    let st = Stream::compute();
    if st.is_main() {
        return Err(DevErr::Shape("wf: no compute stream"));
    }
    let (heads, kv) = (inp.q.len(), inp.k.len());
    if kv == 0 || heads % kv != 0 || inp.v.len() != kv || inp.vf.len() != kv {
        return Err(DevErr::Shape("wf: attn groups"));
    }
    let c = zkml_reduction::skel::exp_cfg(inp.cfg);
    let tab = zkml_reduction::skel::tab_exp(c).ok_or(DevErr::Shape("wf: TabExp"))?;
    let rs = d1::ExpShape::new(c, inp.nd, tab.lb).map_err(|_| DevErr::Shape("wf: exp shape"))?;
    let (s, per) = (1usize << inp.ns, heads / kv);
    let dh = crate::gpu1to1::kattn_ffi::DHEAD;
    let mut out: AttnOut = Vec::with_capacity(heads);
    let mut devs = Vec::new();
    for g in 0..kv {
        let sh = kattn::Shape::new(inp.ns as u32, per as u32, 1, &rs, inp.vf[g])?;
        if inp.k[g].len() != s * dh || inp.v[g].len() != s * dh {
            return Err(DevErr::Shape("wf: attn kv shape"));
        }
        let tj = tj_ptr(&sh, &tab.t, st)?;
        let qc: Vec<u8> = (g * per..(g + 1) * per).flat_map(|h| codes(inp.q[h])).collect();
        if qc.len() != per * s * dh {
            return Err(DevErr::Shape("wf: attn q shape"));
        }
        let dq = DevBuf::<u8>::upload_on(&qc, Class::Work, st)?;
        let dk = DevBuf::<u8>::upload_on(&codes(inp.k[g]), Class::Work, st)?;
        let dv = DevBuf::<u8>::upload_on(&codes(inp.v[g]), Class::Work, st)?;
        let o = kattn::Outputs { stacks: false, av: true, smax_argf: false };
        let wsb = kattn::ws_bytes(&sh, o)?;
        let mut ws = DevBuf::<u8>::zeroed_on(wsb as usize, Class::Work, st)?;
        let mut den = DevBuf::<u64>::zeroed_on(per * s, Class::Work, st)?;
        let mut avi = DevBuf::<i64>::zeroed_on(per * s * dh, Class::Secret, st)?;
        let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, st)?;
        let p = kattn::Ptrs {
            q_codes: dq.ptr() as *const u8,
            k_codes: dk.ptr() as *const u8,
            v_codes: dv.ptr() as *const u8,
            tj,
            ws: ws.ptr_mut() as *mut std::ffi::c_void,
            ws_bytes: wsb,
            denoms: den.ptr_mut(),
            av_int: avi.ptr_mut() as *mut i64,
            err: err.ptr_mut() as *mut u32,
            ..kattn::Ptrs::default()
        }
        .with_shape_lens(&sh)?;
        // SAFETY: each buffer has the length kattn.h names for `sh`.
        unsafe { kattn::run(&sh, 0, &p, st.raw())? };
        st.sync()?;
        if err.download_on(st)? != vec![0u32] {
            return Err(DevErr::Shape("wf: kattn refusal word"));
        }
        if host {
            let (d, a) = (den.download_on(st)?, avi.download_on(st)?);
            for h in 0..per {
                out.push((
                    a[h * s * dh..(h + 1) * s * dh].iter().map(|&x| x as i128).collect(),
                    d[h * s..(h + 1) * s].iter().map(|&x| x as u128).collect(),
                ));
            }
        } else {
            out.extend((0..per).map(|_| (Vec::new(), Vec::new())));
        }
        if keep_dev {
            let (den, avi) = (std::sync::Arc::new(den), std::sync::Arc::new(avi));
            for h in 0..per {
                devs.push(crate::gpu1to1::fwd5::HeadDev {
                    av: avi.clone(),
                    av_off: h * s * dh,
                    den: den.clone(),
                    den_off: h * s,
                });
            }
        }
    }
    Ok((out, devs))
}

/// `fwd.attn.heads` without the scores, exp and av tensors: `av` and the row
/// sums from the fp8 codes through K-ATTN. `None` runs the pin body.
pub fn hook_attn(inp: &AttnIn) -> Option<AttnOut> {
    let mut pr = TwinProbe::new("sub.1to1.wf.attn");
    let r = pr.try_dev(|| crate::profile::timed("sub.1to1.wf.attn", || attn_twin(inp, false, true).map(|(o, _)| o)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// As [`hook_attn`], also returning `av` and the row sums as device buffers
/// (FWD5). `host` false: the host vectors of the result are empty.
pub fn hook_attn_dev(inp: &AttnIn, host: bool) -> Option<(AttnOut, Vec<crate::gpu1to1::fwd5::HeadDev>)> {
    let mut pr = TwinProbe::new("sub.1to1.wf.attn");
    let r = pr.try_dev(|| crate::profile::timed("sub.1to1.wf.attn", || attn_twin(inp, true, host)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}
