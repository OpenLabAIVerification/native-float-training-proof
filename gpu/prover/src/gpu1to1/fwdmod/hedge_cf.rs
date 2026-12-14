//! Constant-flow (`DEC-62`: branch 0, index 0, guard 0, varlat 0) GPU forward
//! helpers for `faithful_inference.rs`:
//! - `hedge_cf`: `fwd.mlp.hedge.edge` (block scan, frac derivation, blocked FP8 cast,
//!   row-L1/spread wall-7 bound; zero Secret D2H, only public statement scalars `F`, `F_lo`
//!   and refusal bits cross D2H).
//! - `outbits_cf`: `fwd.mlp.outbits` (mantissa-bit check against device `bound` and budget).
//! - `pre_edge_cf`: `fwd.mlp.pre.edge` (`cast_normed_operand` reduction + `op_frac` + cast).
//! - `tail_cf`: `fwd.tail` (`x3 = x2 + out_c` + `guard_budget` + `x3_frac`).
//! - `AttnReqLayer`: `fwd.attn.requant` directly from resident `av` (gl64) and `denom` (u64).
//!
//! All scratch buffers use `Class::Secret` (zeroed on drop/unwind); all returned resident
//! buffers use `GpuMatrix::from_device_secret` (scrubbed on drop and `early_free::release_now`).
//! No panics or host fallbacks live here; callers fail closed under private profiles.
//! Author: Deepak Buddha.

use crate::dyadic::Dyadic;
use crate::fp8::{Fp8, Fp8Grid};
use crate::gpu1to1::core::{DevErr, DevResult, B};
use crate::gpu1to1::fwdmod::mlpk;
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror;
use crate::gpu_ntt::GpuMatrix;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::resident::attn::ops::{RequantCell, REQUANT_MAX_UP};
use crate::resident::mlp::sound::{NormedEdge, OperandEdgeStats};
use crate::resident::model::faithful_inference::SecretVec;
use crate::scale::{Frac, MANTISSA_BITS};
use zkml_verifier::profile::Profile;

/// `ZKML_FWD_HEDGE_CF=1`: constant-flow (`DEC-62` 0/0/0/0) GPU forward helpers
/// (`hedge_cf`, `outbits_cf`, `pre_edge_cf`, `tail_cf`, `AttnReqLayer`).
/// Open profile or lifted in `v4_route::LIFTED`; default off when unset.
pub fn fwd_hedge_cf_on() -> bool {
    crate::v4_route::flag_open_only("ZKML_FWD_HEDGE_CF")
}

/// Copies `count` leading `u32` words from `buf` to host via pageable D2H (syncs main stream),
/// recording exact caller site and byte count in `ak3_mem::note_d2h`. Scrubbed staging buffer.
#[track_caller]
fn d2h_u32_words(buf: &DevBuf<u32>, count: usize, at: &'static str) -> DevResult<Vec<u32>> {
    if count > buf.len() {
        return Err(DevErr::Shape(at));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let nbytes = count * std::mem::size_of::<u32>();
    let mut raw = crate::gpu1to1::k2::host_store::PageCopy::<u8>::of_len(nbytes);
    crate::gpu1to1::k2::enter();
    crate::gpu1to1::ak3_mem::note_d2h(nbytes);
    // SAFETY: `buf` holds at least `count` u32 words (`nbytes` bytes) on device.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(
            raw.as_mut_ptr() as *mut std::ffi::c_void,
            buf.ptr() as *const std::ffi::c_void,
            nbytes,
            Stream::main().raw(),
            0,
        )
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at });
    }
    Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Allocates a `Class::Secret`-scrubbed `GpuMatrix` of `n` u64 words.
/// Wraps the raw pointer immediately so any later error or unwind scrubs and frees it.
fn alloc_secret_gm(n: usize) -> DevResult<(GpuMatrix, *mut u64)> {
    let ptr = mlpk::alloc_u64(n)?;
    let gm = GpuMatrix::from_device_secret(ptr as usize, n);
    Ok((gm, ptr))
}

fn adopt_secret(p: &mut GpuPipeline, gm: GpuMatrix, hiding: bool, site: &'static str) -> DevResult<DeviceResident<B>> {
    if p.skip_witness_oracle() {
        return Ok(p.adopt_device(gm, Vec::new(), true));
    }
    if hiding {
        return Err(DevErr::Shape(site));
    }
    let u = gm.download_u64().map_err(|rc| DevErr::Cuda { rc, at: site })?;
    let mirror = crate::backend::conv_from_u64_inplace(u);
    Ok(p.adopt_device(gm, mirror, false))
}

/// Fixed refusal text under private profiles (no values, indices, or bit counts).
pub fn refusal_text(p: Profile, site: &str, e: &DevErr) -> String {
    if p == Profile::Open {
        format!("w5 cf {site}: {e:?}")
    } else {
        format!("[W5-CF-REFUSED] {site}: device refused under profile `{}` (no host fallback)", p.name())
    }
}

/// Outputs of `hedge_cf`: resident `h_op`, public scalars, and device-side wall-7 bound.
pub struct HedgeCfOut {
    pub h_op: DeviceResident<B>,
    pub h_q: Vec<Fp8>,
    pub h_frac: u32,
    pub h_s: u32,
    pub h_op_frac: u32,
    pub block: usize,
    /// `[row_l1_bits, max_bits, implied]` kept on device for `outbits_cf` (never crosses D2H).
    pub bound_dev: DevBuf<u32>,
}

/// Constant-flow device `fwd.mlp.hedge.edge` for `h_analytic_on() && silu_swap_on()`.
#[allow(clippy::too_many_arguments)]
pub fn hedge_cf(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: Frac,
    down_bits: u32,
    d_ff: usize,
    want_h_q: bool,
    hiding: bool,
) -> DevResult<HedgeCfOut> {
    hedge_cf_with_capture(p, h, analytic, down_bits, d_ff, want_h_q, hiding, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hedge_cf_with_capture(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: Frac,
    down_bits: u32,
    d_ff: usize,
    want_h_q: bool,
    hiding: bool,
    capture_layer: Option<usize>,
) -> DevResult<HedgeCfOut> {
    if want_h_q && hiding {
        return Err(DevErr::Shape("hedge_cf: host h_q refused under private"));
    }
    let hv = mirror::from_resident(h).ok_or(DevErr::Shape("hedge_cf: h not device resident"))?;
    let n = hv.len();
    if n == 0 || n != h.len() || d_ff == 0 {
        return Err(DevErr::Shape("hedge_cf: shape"));
    }
    let block = crate::scale::operand_block(n);
    let nb = n.div_ceil(block);
    let rows = n.div_ceil(d_ff);
    let p2 = crate::gpu1to1::model::a8::pow2(analytic.get() as i32)
        .ok_or(DevErr::Shape("hedge_cf: analytic frac"))?;
    let sat = <Fp8 as Dyadic>::max_dyadic();
    let ocp = crate::fp8::grid() == Fp8Grid::Ocp448;
    let kneg = -crate::committed_cast_lean::K_MIN;

    let mut bmax = DevBuf::<u64>::alloc(nb, Class::Secret)?;
    let mut glob = DevBuf::<u64>::alloc(2, Class::Secret)?;
    let mut fb = DevBuf::<u32>::alloc(nb, Class::Secret)?;
    let mut bexp = DevBuf::<u32>::alloc(nb, Class::Secret)?;
    let mut bfac = DevBuf::<u64>::alloc(nb, Class::Secret)?;
    let mut words = DevBuf::<u32>::alloc(3, Class::Secret)?;
    let mut codes = DevBuf::<u8>::alloc(n, Class::Secret)?;
    let mut sums = DevBuf::<u64>::alloc(2 * rows, Class::Secret)?;
    let mut maxs = DevBuf::<u64>::alloc(2 * rows, Class::Secret)?;
    let mut sp = DevBuf::<u64>::alloc(4, Class::Secret)?;
    let mut bound_dev = DevBuf::<u32>::alloc(3, Class::Secret)?;
    let mut refuse = DevBuf::<u32>::zeroed_on(3, Class::Secret, Stream::main())?;
    let (h_op_gm, h_op_ptr) = alloc_secret_gm(n)?;

    mlpk::set_stream(Stream::main().raw());
    // SAFETY: every device buffer was allocated above with the exact length the kernel accesses.
    unsafe {
        let r0 = refuse.ptr_mut() as *mut u32;
        let r1 = r0.add(1);
        let r2 = r0.add(2);
        mlpk::hinit(glob.ptr_mut(), words.ptr_mut() as *mut u32)?;
        mlpk::hscan_cf(hv.ptr(), n, p2, block, bmax.ptr_mut(), glob.ptr_mut())?;
        mlpk::hchk_cf(glob.ptr(), analytic.get(), MANTISSA_BITS, r0)?;
        mlpk::fb_cf(
            bmax.ptr(), nb, glob.ptr(), (sat.0, sat.1),
            fb.ptr_mut() as *mut u32, bexp.ptr_mut() as *mut i32, bfac.ptr_mut(), words.ptr_mut() as *mut u32,
        )?;
        mlpk::castb_cf(
            hv.ptr(), n, p2, block,
            fb.ptr() as *const u32, bfac.ptr(), codes.ptr_mut() as *mut u8, h_op_ptr, r1, ocp,
        )?;
        mlpk::opedge_cf(
            codes.ptr() as *const u8, n, fb.ptr() as *const u32, block,
            words.ptr() as *const u32, kneg, d_ff, sums.ptr_mut(), maxs.ptr_mut(),
        )?;
        mlpk::spread_cf(sums.ptr(), maxs.ptr(), rows, sp.ptr_mut())?;
        mlpk::bound_cf(sp.ptr(), down_bits, MANTISSA_BITS, bound_dev.ptr_mut() as *mut u32, r2)?;
    }

    // Secret-class note: 3 strict 0/1 refusal status words only (no element index or Secret data).
    let rf = d2h_u32_words(&refuse, 3, "hedge_cf: refuse d2h")?; // D2H-SITE hedge_cf.refuse
    if rf.len() != 3 {
        return Err(DevErr::Shape("hedge_cf: refuse len"));
    }
    if rf[0] != 0 {
        return Err(DevErr::Shape("hedge_cf: h mantissa budget exceeded"));
    }
    if rf[1] != 0 {
        return Err(DevErr::Shape("hedge_cf: h magnitude >= 2^62"));
    }
    if rf[2] != 0 {
        return Err(DevErr::Shape("hedge_cf: block spread exceeds MANTISSA_BITS"));
    }

    // Secret-class note: words[0..2] only (public statement scalars F, F_lo); words[2] stays on device.
    let w = d2h_u32_words(&words, 2, "hedge_cf: words d2h")?; // D2H-SITE hedge_cf.words
    if w.len() != 2 {
        return Err(DevErr::Shape("hedge_cf: words len"));
    }
    let tf = w[0];
    let min_fb = w[1];
    if min_fb > tf {
        return Err(DevErr::Shape("hedge_cf: min_fb > tf"));
    }
    let h_s = (tf - min_fb) + kneg as u32;

    // The explicitly requested M1 diagnostic writes device words to its
    // private trace. The ordinary hiding path still has no host h_q.
    #[cfg(all(unix, feature = "field_k3", feature = "skel"))]
    if let Some(layer) = capture_layer.filter(|_| crate::tv::nano_m1_capture::enabled()) {
        let raw = codes.download_secret_bytes()?;
        if raw.len() != n || rows * d_ff != n {
            return Err(DevErr::Shape("Nano M1 down operand capture shape"));
        }
        crate::tv::nano_m1_capture::u8s(&format!("forward.l{layer}.mlp.down_codes"), &[rows, d_ff], &raw)
            .map_err(|_| DevErr::Shape("Nano M1 private down operand capture"))?;
    }
    #[cfg(not(all(unix, feature = "field_k3", feature = "skel")))]
    let _ = capture_layer;

    let h_q = if want_h_q {
        // Open-only path (`want_h_q && hiding` refused above): full FP8 codes to host.
        let raw = codes.download_on(Stream::main())?;
        if raw.len() != n {
            return Err(DevErr::Shape("hedge_cf: codes len"));
        }
        raw.into_iter().map(|c| <Fp8 as Dyadic>::from_bits(c as u32)).collect()
    } else {
        Vec::new()
    };

    drop((hv, bmax, glob, fb, bexp, bfac, words, codes, sums, maxs, sp, refuse));
    let h_op = adopt_secret(p, h_op_gm, hiding, "hedge_cf: h_op adopt")?;
    eprintln!("[W5-FWD-HEDGE] site=hedge_cf launches=7 n={n}");
    Ok(HedgeCfOut { h_op, h_q, h_frac: analytic.get(), h_s, h_op_frac: tf, block, bound_dev })
}

/// Constant-flow device `fwd.mlp.outbits`: verifies measured bits `<= bound[2]` and `<= budget`.
pub fn outbits_cf(out: &DeviceResident<B>, f: u32, bound_dev: &DevBuf<u32>) -> DevResult<()> {
    let ov = mirror::from_resident(out).ok_or(DevErr::Shape("outbits_cf: out not device resident"))?;
    let n = ov.len();
    if n == 0 || n != out.len() || bound_dev.len() < 3 {
        return Err(DevErr::Shape("outbits_cf: shape"));
    }
    let p2 = crate::gpu1to1::model::a8::pow2(f as i32).ok_or(DevErr::Shape("outbits_cf: frac"))?;
    let mut red = DevBuf::<u64>::zeroed_on(2, Class::Secret, Stream::main())?;
    let mut refuse = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;

    mlpk::set_stream(Stream::main().raw());
    // SAFETY: buffers allocated above with exact sizes.
    unsafe {
        mlpk::red_cf(ov.ptr(), n, p2, red.ptr_mut())?;
        mlpk::outchk_cf(red.ptr(), bound_dev.ptr() as *const u32, MANTISSA_BITS, refuse.ptr_mut() as *mut u32)?;
    }
    // Secret-class note: 1 two-bit refusal mask word only (no measured bit count or Secret data).
    let rf = d2h_u32_words(&refuse, 1, "outbits_cf: refuse d2h")?; // D2H-SITE outbits_cf.refuse
    let code = rf.first().copied().unwrap_or(3);
    if code & 1 != 0 {
        return Err(DevErr::Shape("outbits_cf: measured bits exceed wall-7 bound"));
    }
    if code & 2 != 0 {
        return Err(DevErr::Shape("outbits_cf: measured bits exceed MANTISSA_BITS"));
    }
    eprintln!("[W5-FWD-HEDGE] site=outbits_cf launches=2 n={n}");
    Ok(())
}

/// Constant-flow device `fwd.mlp.pre.edge` reduction + `op_frac` derivation (zero Secret D2H).
pub(crate) fn pre_edge_prep_cf(normed: &DeviceResident<B>, frac: Frac) -> DevResult<u32> {
    let nv = mirror::from_resident(normed).ok_or(DevErr::Shape("pre_edge_cf: normed not device resident"))?;
    let n = nv.len();
    if n == 0 || n != normed.len() {
        return Err(DevErr::Shape("pre_edge_cf: shape"));
    }
    let p2 = crate::gpu1to1::model::a8::pow2(frac.get() as i32)
        .ok_or(DevErr::Shape("pre_edge_cf: frac"))?;
    let sat = <Fp8 as Dyadic>::max_dyadic();
    let mut red = DevBuf::<u64>::zeroed_on(2, Class::Secret, Stream::main())?;
    let mut op_out = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;
    let mut refuse = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;

    mlpk::set_stream(Stream::main().raw());
    // SAFETY: buffers allocated above with exact sizes.
    unsafe {
        mlpk::red_cf(nv.ptr(), n, p2, red.ptr_mut())?;
        mlpk::nprep_cf(
            red.ptr(), (sat.0, sat.1), MANTISSA_BITS,
            op_out.ptr_mut() as *mut u32, refuse.ptr_mut() as *mut u32,
        )?;
    }
    // Secret-class note: 1 strict 0/1 refusal status word only (no Secret data).
    let rf = d2h_u32_words(&refuse, 1, "pre_edge_cf: refuse d2h")?; // D2H-SITE pre_edge_cf.refuse
    if rf.first().copied().unwrap_or(1) != 0 {
        return Err(DevErr::Shape("pre_edge_cf: normed exceeds MANTISSA_BITS"));
    }
    // Secret-class note: 1 public ledger scalar (op_frac) only (no Secret data).
    let op_w = d2h_u32_words(&op_out, 1, "pre_edge_cf: op_out d2h")?; // D2H-SITE pre_edge_cf.op_out
    let op_frac = op_w.first().copied().ok_or(DevErr::Shape("pre_edge_cf: op_out"))?;
    drop((nv, red, op_out, refuse));
    eprintln!("[W5-FWD-HEDGE] site=pre_edge_cf launches=2 n={n}");
    Ok(op_frac)
}

/// Constant-flow device `fwd.mlp.pre.edge` (`cast_normed_operand` reduction without host materialize).
pub fn pre_edge_cf(p: &mut GpuPipeline, normed: &DeviceResident<B>, frac: Frac) -> DevResult<NormedEdge> {
    let op_frac = pre_edge_prep_cf(normed, frac)?;

    let (op, q) = p.cast_resident_scaled::<Fp8>(normed, frac.get(), op_frac);
    let s = if zkml_reduction::resident::mlp::sound::committed_normed_arm() {
        zkml_reduction::resident::model::sound::committed_alphabet_frac().get()
    } else {
        crate::scale::quantized_frac(&q).get()
    };
    Ok(NormedEdge { op, q, frac: frac.get(), op_frac, s, stats: OperandEdgeStats::default() })
}

/// Constant-flow device `fwd.tail`: `x3 = x2 + out_c` + `guard_budget` + `x3_frac`.
pub fn tail_cf(
    p: &mut GpuPipeline,
    x2: &DeviceResident<B>,
    out_c: &DeviceResident<B>,
    x3_analytic: Frac,
    committed: bool,
    hiding: bool,
) -> DevResult<(DeviceResident<B>, u32)> {
    let x2v = mirror::from_resident(x2).ok_or(DevErr::Shape("tail_cf: x2 not device resident"))?;
    let ocv = mirror::from_resident(out_c).ok_or(DevErr::Shape("tail_cf: out_c not device resident"))?;
    let n = x2v.len();
    if n == 0 || n != x2.len() || ocv.len() != n || out_c.len() != n {
        return Err(DevErr::Shape("tail_cf: shape"));
    }
    let p2 = crate::gpu1to1::model::a8::pow2(x3_analytic.get() as i32)
        .ok_or(DevErr::Shape("tail_cf: analytic frac"))?;
    let (x3_gm, x3_ptr) = alloc_secret_gm(n)?;
    let mut red = DevBuf::<u64>::zeroed_on(2, Class::Secret, Stream::main())?;
    let mut frac_out = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;
    let mut refuse = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;

    mlpk::set_stream(Stream::main().raw());
    // SAFETY: every buffer holds `n` words or the exact scratch sizes above.
    unsafe {
        mlpk::add(x2v.ptr(), ocv.ptr(), n, x3_ptr)?;
        mlpk::red_cf(x3_ptr as *const u64, n, p2, red.ptr_mut())?;
        mlpk::x3chk_cf(
            red.ptr(), x3_analytic.get(), committed, MANTISSA_BITS,
            frac_out.ptr_mut() as *mut u32, refuse.ptr_mut() as *mut u32,
        )?;
    }
    // Secret-class note: 1 strict 0/1 refusal status word only (no Secret data).
    let rf = d2h_u32_words(&refuse, 1, "tail_cf: refuse d2h")?; // D2H-SITE tail_cf.refuse
    if rf.first().copied().unwrap_or(1) != 0 {
        return Err(DevErr::Shape("tail_cf: x3 exceeds MANTISSA_BITS"));
    }
    // Secret-class note: 1 public ledger scalar (x3_frac) only (no Secret data).
    let fx_w = d2h_u32_words(&frac_out, 1, "tail_cf: frac_out d2h")?; // D2H-SITE tail_cf.frac_out
    let x3_frac = fx_w.first().copied().ok_or(DevErr::Shape("tail_cf: frac_out"))?;
    drop((x2v, ocv, red, frac_out, refuse));
    let x3_dev = adopt_secret(p, x3_gm, hiding, "tail_cf: x3 adopt")?;
    eprintln!("[W5-FWD-HEDGE] site=tail_cf launches=3 n={n}");
    Ok((x3_dev, x3_frac))
}

/// Layer-scoped constant-flow device attention requant from resident `av` (gl64) and `denom` (u64).
pub struct AttnReqLayer {
    den_all: DevBuf<u64>,
    err: DevBuf<u32>,
    s: usize,
    n_heads: usize,
}

impl AttnReqLayer {
    /// Validates and uploads all heads' `denom` in one H2D transfer (`Class::Secret`).
    pub fn new(denoms: &[&[u128]], s: usize) -> DevResult<Self> {
        let n_heads = denoms.len();
        if n_heads == 0 || s == 0 {
            return Err(DevErr::Shape("attn_req_cf: empty heads or rows"));
        }
        let mut packed = SecretVec(Vec::with_capacity(n_heads * s));
        for drow in denoms {
            if drow.len() != s {
                return Err(DevErr::Shape("attn_req_cf: denom row len"));
            }
            for &d in *drow {
                if d == 0 || d >= (1u128 << 62) {
                    return Err(DevErr::Shape("requant refused: row sum is 0 or at least 2^62"));
                }
                packed.0.push(d as u64);
            }
        }
        let den_all = DevBuf::<u64>::upload_on(&packed.0, Class::Secret, Stream::main())?;
        let err = DevBuf::<u32>::zeroed_on(1, Class::Secret, Stream::main())?;
        Ok(Self { den_all, err, s, n_heads })
    }

    /// Launches constant-flow requant for head `hi`. When `!want_cells`, enqueues with no sync.
    #[allow(clippy::too_many_arguments)]
    pub fn run_head(
        &mut self,
        p: &mut GpuPipeline,
        hi: usize,
        av: &DeviceResident<B>,
        vf: u32,
        up: u32,
        cols: usize,
        inv2_w: u64,
        want_cells: bool,
        hiding: bool,
    ) -> DevResult<(DeviceResident<B>, Vec<RequantCell>)> {
        if hi >= self.n_heads || cols == 0 {
            return Err(DevErr::Shape("attn_req_cf: head or cols"));
        }
        if up >= REQUANT_MAX_UP {
            return Err(DevErr::Shape("requant refused: shift at least 64"));
        }
        if want_cells && hiding {
            return Err(DevErr::Shape("attn_req_cf: host cells refused under private"));
        }
        let avv = mirror::from_resident(av).ok_or(DevErr::Shape("attn_req_cf: av not device resident"))?;
        let total = self.s * cols;
        if avv.len() != total || av.len() != total {
            return Err(DevErr::Shape("attn_req_cf: av len"));
        }
        let p2 = crate::gpu1to1::model::a8::pow2(vf as i32)
            .ok_or(DevErr::Shape("attn_req_cf: vf"))?;
        let (quot_gm, quot_ptr) = alloc_secret_gm(total)?;
        mlpk::set_stream(Stream::main().raw());

        let cells = if want_cells {
            let mut qmag = DevBuf::<u64>::alloc(total, Class::Secret)?;
            let mut rmag = DevBuf::<u64>::alloc(total, Class::Secret)?;
            let mut flg = DevBuf::<u64>::alloc(total, Class::Secret)?;
            // SAFETY: all pointers hold `total` elements (`den`: `s` at `hi * s`).
            unsafe {
                let den_ptr = self.den_all.ptr().add(hi * self.s);
                mlpk::av_req_cf(
                    avv.ptr(), p2, den_ptr, self.s, cols, up, inv2_w,
                    self.err.ptr_mut() as *mut u32, quot_ptr, qmag.ptr_mut(), rmag.ptr_mut(), flg.ptr_mut(),
                )?;
            }
    // Open-only path (`want_cells && hiding` refused above): requant cells to host.
            let qm = qmag.download_on(Stream::main())?;
            let rm = rmag.download_on(Stream::main())?;
            let fl = flg.download_on(Stream::main())?;
            if qm.len() != total || rm.len() != total || fl.len() != total {
                return Err(DevErr::Shape("attn_req_cf: cells download len"));
            }
            (0..total)
                .map(|i| RequantCell {
                    q_sign: fl[i] & 1 != 0,
                    q_mag: qm[i],
                    rem_sign: fl[i] & 2 != 0,
                    rem_mag: rm[i],
                })
                .collect()
        } else {
            // SAFETY: `avv` and `quot_ptr` hold `total` words; `den` holds `s` at `hi * s`.
            unsafe {
                let den_ptr = self.den_all.ptr().add(hi * self.s);
                mlpk::av_req_cf(
                    avv.ptr(), p2, den_ptr, self.s, cols, up, inv2_w,
                    self.err.ptr_mut() as *mut u32, quot_ptr,
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                )?;
            }
            Vec::new()
        };

        drop(avv);
        let av_norm = adopt_secret(p, quot_gm, hiding, "attn_req_cf: quot adopt")?;
        Ok((av_norm, cells))
    }

    /// Reads the layer refusal word once (synchronizes all queued heads) and drops `den_all`.
    pub fn finish(self) -> DevResult<()> {
        // Secret-class note: 1 three-bit refusal mask word only (no element index or Secret data).
        let err_w = d2h_u32_words(&self.err, 1, "attn_req_cf: err d2h")?; // D2H-SITE attn_req_cf.err
        let code = err_w.first().copied().unwrap_or(0xFF);
        if code & 1 != 0 {
            return Err(DevErr::Shape("requant refused: |av| at least 2^50"));
        }
        if code & 2 != 0 {
            return Err(DevErr::Shape("requant refused: row sum is 0 or at least 2^62"));
        }
        if code & 4 != 0 {
            return Err(DevErr::Shape("requant refused: |q| at least 2^64"));
        }
        if code != 0 {
            return Err(DevErr::Shape("requant refused: device error"));
        }
        eprintln!("[W5-FWD-HEDGE] site=attn_req_cf launches={} s={}", self.n_heads, self.s);
        Ok(())
    }
}

/// Constant-flow (`DEC-62` 0/0/0/0) device SiLU gather for `silu_swap_on()`:
/// computes `table[silu_index(gate[i], gate_frac, gate_shift)]` entirely on GPU
/// with zero Secret D2H and zero secret-indexed loads.
pub fn silu_gather_cf(
    p: &mut GpuPipeline,
    table_dev: &DeviceResident<B>,
    gate: &DeviceResident<B>,
    gate_frac: u32,
    gate_shift: i64,
    hiding: bool,
) -> DevResult<DeviceResident<B>> {
    if table_dev.len() != 256 {
        return Err(DevErr::Shape("silu_gather_cf: table length must be 256"));
    }
    let gv = mirror::from_resident(gate).ok_or(DevErr::Shape("silu_gather_cf: gate not device resident"))?;
    let tv = mirror::from_resident(table_dev).ok_or(DevErr::Shape("silu_gather_cf: table not device resident"))?;
    let n = gv.len();
    if n == 0 {
        return Err(DevErr::Shape("silu_gather_cf: empty gate"));
    }
    let shift = gate_frac.min(MANTISSA_BITS);
    let p2 = crate::backend::conv_to_u64(&[crate::wide::pow2::<B>(shift as i32)])[0];
    let exp2 = -(gate_frac as i64).saturating_add(gate_shift).clamp(-4096, 4096) as i32;
    let frac_ok = gate_frac <= MANTISSA_BITS;
    let ocp448 = matches!(crate::fp8::grid(), Fp8Grid::Ocp448);
    let (out_gm, out_ptr) = alloc_secret_gm(n)?;
    mlpk::set_stream(Stream::main().raw());
    // SAFETY: `gv` and `out_ptr` hold `n` u64 words, `tv` holds 256 u64 words, main stream.
    unsafe {
        mlpk::silu_gather_cf(gv.ptr(), tv.ptr(), n, p2, exp2, frac_ok, ocp448, out_ptr)?;
    }
    drop(gv);
    drop(tv);
    adopt_secret(p, out_gm, hiding, "silu_gather_cf: adopt")
}
