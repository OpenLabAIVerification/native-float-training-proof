//! Stage B.3 E4M3 backward: the device-resident integer witness and its
//! twin-parity gate against `bwd_e4m3_ref::run_b3_backward_traced`
//! (spec v2.6 and v2.7). Author: Deepak Buddha.
//!
//! Safe wrappers over `cuda/tv/b3_bwd_wit.cu`: the exact batched integer
//! GEMM, the SwiGLU VJP (`N1b` leg, `ga`, `gb`), the RMSNorm VJP Step A and
//! Step B, the group sum of legs (the residual add), the RoPE VJP, the head
//! CE division and dlogits, the token scatter and the R-SC3 scrub.
//!
//! [`B3TraceDev`] runs every integer arm of the 8 layers and the head on the
//! device and keeps each output in a `Secret` device buffer, scrubbed on
//! drop. The cast operands (`m0(code) tile_mul`) are packed on the device by
//! `bwd_cast_b3.cu` and the per-leg normalizer outputs `q` by `bwd_norm_b3.cu`,
//! from the trace's cast inputs `w` and leg inputs `N`, `e_in`, `row_nz`.
//! Gap G-B3W-BOUNDARY (narrowed): those inputs still come from the CPU run
//! `run_b3_backward_traced`, and the E4M3 weight views from
//! `WeightView::from_fp32_per_tensor` on the host.

use std::ffi::c_void;
use std::os::raw::c_int;

use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use zkml_reduction::tv::b3_trace::{B3Trace, CastTrace, LegTrace, NormTrace};
use zkml_reduction::tv::bwd_e4m3_ref::{
    ce_scale, row_mask, Dims, FwdWitness, LegIn, RecipeVer, RopePairing, WeightView, BLOCK,
};
use zkml_reduction::wipe::{scrub_vec, SecretVec};

pub const NAME_B3W: &str = "b3 backward witness GPU";

/// Reason bits of `*d_or_bad` (`b3_bwd_wit.cu`).
pub const B3W_OVF: u32 = 1;
pub const B3W_DOM: u32 = 2;
pub const B3W_UPR: u32 = 4;
pub const B3W_QCAP: u32 = 8;
pub const B3W_COEF: u32 = 16;
pub const B3W_DEN: u32 = 32;
pub const B3W_EXP: u32 = 64;
pub const B3W_QUOT: u32 = 128;
pub const B3W_TOK: u32 = 256;
pub const B3W_SCRUB: u32 = 512;
/// Host-side bit of [`B3TraceDev::verdict`]: a cast or normalizer pack, or
/// a word conversion, refused a unit ([`B3TraceDev::boundary_verdict`]).
pub const B3W_BND: u32 = 1024;

/// `|q|` bound of a normalizer output (`Qcap <= 2^23 + 64`).
const Q_LIM: u64 = 1 << 24;

/// `TvB3CastShape` of `bwd_cast_b3.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CastShapeC {
    rows: i64,
    k: i64,
    tile: i32,
    wgrad: i32,
    group_rows: i32,
    b_bits: i32,
}

/// `TvB3NormLeg` of `bwd_norm_b3.cu` (device pointers).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NormLegC {
    n: *const i64,
    e_in: *const i32,
    row_nz: *const u8,
    n_limbs: i32,
    sh_min: i32,
}

/// `TvB3NormOut` of `bwd_norm_b3.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NormOutC {
    elem: *mut u64,
    estride: u64,
    row: *mut u64,
    rstride: u64,
    blk: *mut u64,
    colh: *mut u64,
}

/// Block columns of the normalizer witness (`NBC`).
const NORM_NBC: usize = 21;
/// Element columns per leg (`NEC`), `q` first.
const NORM_NEC: usize = 9;

/// One batched exact GEMM (`TvB3IntGemm`); strides in elements.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TvB3IntGemm {
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub batch: i64,
    pub lda: i64,
    pub ldb: i64,
    pub ldc: i64,
    pub sa: i64,
    pub sb: i64,
    pub sc: i64,
    pub trans_a: i32,
    pub trans_b: i32,
    pub b_div: i32,
    pub pad: i32,
}

impl TvB3IntGemm {
    /// `C[m, n] = A B` with A `m x k` row-major and B stored `k x n`
    /// (`trans_b`) or `n x k`.
    pub fn plain(m: usize, n: usize, k: usize, b_is_k_by_n: bool) -> Self {
        TvB3IntGemm {
            m: m as i64,
            n: n as i64,
            k: k as i64,
            batch: 1,
            lda: k as i64,
            ldb: if b_is_k_by_n { n } else { k } as i64,
            ldc: n as i64,
            trans_b: b_is_k_by_n as i32,
            b_div: 1,
            ..Default::default()
        }
    }

    /// `batch` GEMMs of `plain`, batch `z` reading B batch `z / b_div`.
    pub fn batched(m: usize, n: usize, k: usize, b_is_k_by_n: bool, batch: usize, b_div: usize) -> Self {
        let mut g = Self::plain(m, n, k, b_is_k_by_n);
        g.batch = batch as i64;
        g.b_div = b_div as i32;
        g.sa = (m * k) as i64;
        g.sb = (n * k) as i64;
        g.sc = (m * n) as i64;
        g
    }

    fn a_len(&self) -> i64 {
        (self.batch - 1) * self.sa + if self.trans_a != 0 { self.k } else { self.m } * self.lda
    }
    fn b_len(&self) -> i64 {
        let nb = if self.b_div > 0 { self.batch / self.b_div as i64 } else { 0 };
        (nb - 1) * self.sb + if self.trans_b != 0 { self.k } else { self.n } * self.ldb
    }
    fn c_len(&self) -> i64 {
        (self.batch - 1) * self.sc + self.m * self.ldc
    }
}

unsafe extern "C" {
    fn zkml_tv_b3_wit_reset_dev(n_bad: *mut u64, or_bad: *mut u32, s: *mut c_void) -> c_int;
    fn zkml_tv_b3_int_gemm_dev(
        a: *const i32,
        b: *const i32,
        c: *mut i64,
        shape: *const TvB3IntGemm,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_swiglu_vjp_dev(
        mode: c_int,
        gh: *const i64,
        up: *const i64,
        gs: *const i64,
        silu: *const i64,
        silu_p: *const i64,
        n1b: *mut i64,
        up_lo: *mut u64,
        ga: *mut i64,
        gb: *mut i64,
        n: i64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_rmsnorm_vjp_dev(
        g: *const i64,
        x: *const i64,
        u: *const i64,
        rows: i64,
        cols: c_int,
        op_frac: c_int,
        n: *mut i64,
        dot: *mut i64,
        d1: *mut i64,
        coef2: *mut i64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_leg_sum_dev(
        legs: c_int,
        qa: *const i64,
        qb: *const i64,
        qc: *const i64,
        out: *mut i64,
        n: i64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_rope_vjp_dev(
        g: *const i64,
        cos: *const i64,
        sin: *const i64,
        rows: i64,
        dh: c_int,
        heads: c_int,
        pairing: c_int,
        in_head: i64,
        in_row: i64,
        out_head: i64,
        out_row: i64,
        out: *mut i64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_ce_head_dev(
        e_in: *const u64,
        tab: *const u64,
        tab_n: i64,
        idx: *const u32,
        loss_mask: *const u8,
        tokens: *const u32,
        s: i64,
        v: i64,
        mant: u64,
        dl: *mut i64,
        p: *mut u64,
        e_out: *mut u64,
        div_e: *mut u64,
        div_d: *mut u64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        st: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_scatter_tok_dev(
        sc: *const i32,
        tokens: *const u32,
        s: i64,
        d: i64,
        v: i64,
        out: *mut i64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        st: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_wit_scrub_dev(buf: *mut c_void, bytes: usize, s: *mut c_void) -> c_int;
    fn zkml_tv_b3_wit_scrub_check_dev(
        buf: *const c_void,
        bytes: usize,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_i64_to_gl_dev(d_in: *const i64, d_out: *mut u64, n: i64, n_bad: *mut u64, or_bad: *mut u32, s: *mut c_void) -> c_int;
    fn zkml_tv_b3_gl_to_i64_dev(
        d_in: *const u64,
        d_out: *mut i64,
        n: i64,
        lim: u64,
        n_bad: *mut u64,
        or_bad: *mut u32,
        s: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_cast_k17_pack_dev(
        d_w: *const u64,
        d_grid: *const i32,
        d_ecols: *mut u64,
        estride: u64,
        d_tcols: *mut u64,
        tstride: u64,
        d_gcols: *mut u64,
        gstride: u64,
        d_a_scaled: *mut i32,
        d_e_floor: *mut i32,
        d_n_bad: *mut u64,
        d_or_bad: *mut u32,
        shape: CastShapeC,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_norm_work_words(n_legs: c_int, n_rows: i64) -> i64;
    fn zkml_tv_b3_norm_group_pin_and_pack_dev(
        legs: *const NormLegC,
        n_legs: c_int,
        n_rows: i64,
        width: c_int,
        w_q: c_int,
        floor_blocks: c_int,
        out: NormOutC,
        d_e_blk: *mut i32,
        d_work: *mut u64,
        d_n_bad: *mut u64,
        d_or_bad: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
}

fn rc_ok(rc: c_int, at: &str) -> Result<(), String> {
    match rc {
        0 => Ok(()),
        -1 => Err(format!("{NAME_B3W}: {at}: null pointer")),
        -2 => Err(format!("{NAME_B3W}: {at}: shape refused")),
        e => Err(format!("{NAME_B3W}: {at}: CUDA error {e}")),
    }
}

fn dev<T>(r: Result<T, impl std::fmt::Debug>, at: &str) -> Result<T, String> {
    r.map_err(|e| format!("{NAME_B3W}: {at}: {e:?}"))
}

fn need(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("{NAME_B3W}: {}", what()))
    }
}

fn st() -> *mut c_void {
    Stream::main().raw()
}

/// The refused-unit count and the reason bits of a run (device words).
pub struct WitCounters {
    n_bad: DevBuf<u64>,
    or_bad: DevBuf<u32>,
}

impl WitCounters {
    pub fn new() -> Result<Self, String> {
        let mut c = WitCounters {
            n_bad: dev(DevBuf::zeroed(1, Class::Work), "counter alloc")?,
            or_bad: dev(DevBuf::zeroed(1, Class::Work), "counter alloc")?,
        };
        c.reset()?;
        Ok(c)
    }
    pub fn reset(&mut self) -> Result<(), String> {
        // SAFETY: both are 1-word device buffers.
        rc_ok(unsafe { zkml_tv_b3_wit_reset_dev(self.n_bad.ptr_mut(), self.or_bad.ptr_mut() as *mut u32, st()) }, "reset")
    }
    fn ptrs(&mut self) -> (*mut u64, *mut u32) {
        (self.n_bad.ptr_mut(), self.or_bad.ptr_mut() as *mut u32)
    }
    /// `(n_bad, or_bad)` after the queued work (1 sync).
    pub fn read(&self) -> Result<(u64, u32), String> {
        dev(Stream::main().sync(), "sync")?;
        Ok((dev(self.n_bad.download(), "n_bad")?[0], dev(self.or_bad.download(), "or_bad")?[0]))
    }
}

/// `int32` operand words as the `u32` device elements.
pub fn upload_i32(v: &[i32]) -> Result<DevBuf<u32>, String> {
    let w = SecretVec::new(v.iter().map(|&x| x as u32).collect::<Vec<u32>>());
    dev(DevBuf::upload(&w, Class::Secret), "upload i32")
}

pub fn upload_i64(v: &[i64]) -> Result<DevBuf<i64>, String> {
    dev(DevBuf::upload(v, Class::Secret), "upload i64")
}

fn out_i64(n: usize) -> Result<DevBuf<i64>, String> {
    dev(DevBuf::alloc(n, Class::Secret), "alloc i64")
}
fn out_u64(n: usize) -> Result<DevBuf<u64>, String> {
    dev(DevBuf::alloc(n, Class::Secret), "alloc u64")
}

/// Kernel 1: the exact batched GEMM into `c`.
pub fn int_gemm(a: &DevBuf<u32>, b: &DevBuf<u32>, c: &mut DevBuf<i64>, g: &TvB3IntGemm, ctr: &mut WitCounters) -> Result<(), String> {
    need(g.batch >= 1 && g.b_div >= 1 && a.len() as i64 >= g.a_len() && b.len() as i64 >= g.b_len(), || {
        format!("gemm operands {} {} for {g:?}", a.len(), b.len())
    })?;
    need(c.len() as i64 >= g.c_len(), || format!("gemm output {} for {g:?}", c.len()))?;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: lengths checked against the strides above.
    let rc = unsafe { zkml_tv_b3_int_gemm_dev(a.ptr() as *const i32, b.ptr() as *const i32, c.ptr_mut() as *mut i64, g, nb, ob, st()) };
    rc_ok(rc, "int_gemm")
}

/// Kernel 2, mode 0: `n1b = gh up` and `u_lo`.
pub fn swiglu_n1b(gh: &DevBuf<i64>, up: &DevBuf<i64>, n1b: &mut DevBuf<i64>, up_lo: &mut DevBuf<u64>, ctr: &mut WitCounters) -> Result<(), String> {
    let n = gh.len();
    need(up.len() == n && n1b.len() == n && up_lo.len() == n, || "swiglu mode 0 lengths".into())?;
    let (nb, ob) = ctr.ptrs();
    let z = std::ptr::null();
    let zm = std::ptr::null_mut();
    // SAFETY: equal lengths checked; mode 0 reads gh, up and writes n1b, up_lo.
    let rc = unsafe {
        zkml_tv_b3_swiglu_vjp_dev(0, gh.ptr() as _, up.ptr() as _, z, z, z, n1b.ptr_mut() as _, up_lo.ptr_mut(), zm, zm, n as i64, nb, ob, st())
    };
    rc_ok(rc, "swiglu_vjp mode 0")
}

/// Kernel 2, mode 1: `ga = gs silu'`, `gb = gh silu`.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_ga_gb(
    gh: &DevBuf<i64>,
    gs: &DevBuf<i64>,
    silu: &DevBuf<i64>,
    silu_p: &DevBuf<i64>,
    ga: &mut DevBuf<i64>,
    gb: &mut DevBuf<i64>,
    ctr: &mut WitCounters,
) -> Result<(), String> {
    let n = gh.len();
    need([gs.len(), silu.len(), silu_p.len(), ga.len(), gb.len()].iter().all(|&x| x == n), || "swiglu mode 1 lengths".into())?;
    let (nb, ob) = ctr.ptrs();
    let z = std::ptr::null();
    let zm = std::ptr::null_mut();
    // SAFETY: equal lengths checked; mode 1 reads gh, gs, silu, silu_p.
    let rc = unsafe {
        zkml_tv_b3_swiglu_vjp_dev(
            1,
            gh.ptr() as _,
            z,
            gs.ptr() as _,
            silu.ptr() as _,
            silu_p.ptr() as _,
            zm,
            std::ptr::null_mut(),
            ga.ptr_mut() as _,
            gb.ptr_mut() as _,
            n as i64,
            nb,
            ob,
            st(),
        )
    };
    rc_ok(rc, "swiglu_vjp mode 1")
}

/// The 4 outputs of 1 RMSNorm VJP.
pub struct VjpDev {
    pub n: DevBuf<i64>,
    pub dot: DevBuf<i64>,
    pub d1: DevBuf<i64>,
    pub coef2: DevBuf<i64>,
}

/// Kernel 3: Step A, Step B and `n = u g - coef2 x_op` per row.
pub fn rmsnorm_vjp(g: &DevBuf<i64>, x: &DevBuf<i64>, u: &DevBuf<i64>, cols: usize, op_frac: i32, ctr: &mut WitCounters) -> Result<VjpDev, String> {
    let rows = u.len();
    need(g.len() == rows * cols && x.len() == rows * cols && rows > 0, || "vjp lengths".into())?;
    let mut o = VjpDev { n: out_i64(rows * cols)?, dot: out_i64(rows)?, d1: out_i64(rows)?, coef2: out_i64(rows)? };
    let (nb, ob) = ctr.ptrs();
    // SAFETY: lengths checked; the kernel writes rows x cols and 3 x rows words.
    let rc = unsafe {
        zkml_tv_b3_rmsnorm_vjp_dev(
            g.ptr() as _,
            x.ptr() as _,
            u.ptr() as _,
            rows as i64,
            cols as c_int,
            op_frac as c_int,
            o.n.ptr_mut() as _,
            o.dot.ptr_mut() as _,
            o.d1.ptr_mut() as _,
            o.coef2.ptr_mut() as _,
            nb,
            ob,
            st(),
        )
    };
    rc_ok(rc, "rmsnorm_vjp")?;
    Ok(o)
}

/// The group sum of 1 to 3 legs (`sum_q`).
pub fn leg_sum(legs: &[&DevBuf<i64>], ctr: &mut WitCounters) -> Result<DevBuf<i64>, String> {
    need((1..=3).contains(&legs.len()), || "leg_sum takes 1 to 3 legs".into())?;
    let n = legs[0].len();
    need(legs.iter().all(|l| l.len() == n), || "leg_sum lengths".into())?;
    let p: Vec<*const i64> = legs.iter().map(|l| l.ptr() as *const i64).collect();
    // SAFETY: each leg holds n words (checked).
    unsafe { leg_sum_raw(&p, n, ctr) }
}

/// # Safety
/// Each of `p` (1 to 3) points at `n` live device words.
unsafe fn leg_sum_raw(p: &[*const i64], n: usize, ctr: &mut WitCounters) -> Result<DevBuf<i64>, String> {
    need((1..=3).contains(&p.len()), || "leg_sum takes 1 to 3 legs".into())?;
    let mut out = out_i64(n)?;
    let q = |i: usize| p.get(i).copied().unwrap_or(std::ptr::null());
    let (nb, ob) = ctr.ptrs();
    // SAFETY: the caller's contract on `p`; `out` holds n words.
    let rc = unsafe { zkml_tv_b3_leg_sum_dev(p.len() as c_int, q(0), q(1), q(2), out.ptr_mut() as _, n as i64, nb, ob, st()) };
    rc_ok(rc, "leg_sum")?;
    Ok(out)
}

/// `out = v mod p` as canonical words of `|v| < 2^62` (1 refusal per word
/// outside the window).
pub fn i64_to_gl(inp: &DevBuf<i64>, out: &mut DevBuf<u64>, ctr: &mut WitCounters) -> Result<(), String> {
    need(inp.len() == out.len() && !inp.is_empty(), || "i64_to_gl lengths".into())?;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: both hold `len` words.
    let rc = unsafe { zkml_tv_b3_i64_to_gl_dev(inp.ptr() as _, out.ptr_mut(), inp.len() as i64, nb, ob, st()) };
    rc_ok(rc, "i64_to_gl")
}

/// `out[o..o + n]` = centered lift of `inp[i..i + n]` with `|v| <= lim` (1
/// refusal per non-canonical word or word outside the window).
#[allow(clippy::too_many_arguments)]
pub fn gl_to_i64(inp: &DevBuf<u64>, i: usize, out: &mut DevBuf<i64>, o: usize, n: usize, lim: u64, ctr: &mut WitCounters) -> Result<(), String> {
    need(n > 0 && i.checked_add(n).is_some_and(|e| e <= inp.len()) && o.checked_add(n).is_some_and(|e| e <= out.len()), || {
        format!("gl_to_i64 [{i}, +{n}) of {} into [{o}, +{n}) of {}", inp.len(), out.len())
    })?;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: both ranges lie in their buffers (checked).
    let rc = unsafe { zkml_tv_b3_gl_to_i64_dev(inp.ptr().add(i), (out.ptr_mut() as *mut i64).add(o), n as i64, lim, nb, ob, st()) };
    rc_ok(rc, "gl_to_i64")
}

/// The device operand `m0(code) tile_mul` (`[rows, k]`, `int32` words) of
/// trace cast `c`, packed by `bwd_cast_b3.cu` from `c.w` and `c.grid`.
pub fn cast_dev(c: &CastTrace, ctr: &mut WitCounters) -> Result<DevBuf<u32>, String> {
    let (n_g, n) = (c.e_floor.len(), c.rows * c.k);
    need(n > 0 && n_g > 0 && c.rows % n_g == 0 && c.w.len() == n && c.tile > 0 && c.k % c.tile == 0, || format!("cast {}: shape", c.site))?;
    let n_t = c.rows * (c.k / c.tile);
    let gr = c.rows / n_g;
    need(c.grid.len() == n_t && c.group.len() == c.rows && c.group.iter().enumerate().all(|(r, &g)| g as usize == r / gr), || {
        format!("cast {}: grid or floor groups off {gr} contiguous rows", c.site)
    })?;
    let w = upload_i64(&c.w)?;
    let mut gl = out_u64(n)?;
    i64_to_gl(&w, &mut gl, ctr)?;
    drop(w);
    let grid = upload_i32(&c.grid)?;
    let two = c.b_bits > 24;
    let (ne, nt) = if two { (6, 18) } else { (4, 16) };
    let (mut ec, mut tc, mut gc) = (out_u64(ne * n)?, out_u64(nt * n_t)?, out_u64(2 * n_g)?);
    let mut a = dev(DevBuf::<u32>::alloc(n, Class::Secret), "alloc A_scaled")?;
    let shape = CastShapeC { rows: c.rows as i64, k: c.k as i64, tile: c.tile as i32, wgrad: 0, group_rows: gr as i32, b_bits: c.b_bits as i32 };
    let (nb, ob) = ctr.ptrs();
    // SAFETY: column buffers hold their stride times their column count.
    let rc = unsafe {
        zkml_tv_b3_cast_k17_pack_dev(
            gl.ptr(),
            grid.ptr() as *const i32,
            ec.ptr_mut(),
            n as u64,
            tc.ptr_mut(),
            n_t as u64,
            gc.ptr_mut(),
            n_g as u64,
            a.ptr_mut() as *mut i32,
            std::ptr::null_mut(),
            nb,
            ob,
            shape,
            0,
            st(),
        )
    };
    rc_ok(rc, &format!("cast pack {}", c.site))?;
    Ok(a)
}

/// The per-leg `q` of trace group `g` by `bwd_norm_b3.cu`, leg-major (leg
/// `m` at `m * n`), and `n`; a stacked leg is split into its `nh` legs.
pub fn norm_q(g: &NormTrace, nh: usize, ctr: &mut WitCounters) -> Result<(DevBuf<i64>, usize), String> {
    let br = if nh > 1 { BLOCK } else { g.block_rows };
    let mut legs = legs_of(g, nh);
    let nl = legs.len();
    need(br == BLOCK && (1..=4).contains(&nl), || format!("group {}: {nl} legs of {br} rows per block", g.site))?;
    let (rows, cols) = (legs[0].rows, legs[0].cols);
    need(rows % BLOCK == 0 && cols.is_power_of_two() && legs.iter().all(|l| l.rows == rows && l.cols == cols && l.n.len() == rows * cols), || {
        format!("group {}: leg shapes", g.site)
    })?;
    let (n, nb) = (rows * cols, rows / BLOCK);
    let fb = if RecipeVer::V2_6.xfloor() { nb } else { 1 };
    let mut bufs = Vec::with_capacity(nl);
    for l in legs.iter_mut() {
        let v = SecretVec::new(l.n.iter().map(|&x| i64::try_from(x).ok()).collect::<Option<Vec<i64>>>().ok_or_else(|| format!("{NAME_B3W}: group {}: |N| above int64", g.site))?);
        bufs.push((upload_i64(&v)?, upload_i32(&l.e_in)?, dev(DevBuf::upload(&l.row_nz_in, Class::Secret), "upload row_nz")?));
        scrub_vec(&mut l.n);
        scrub_vec(&mut l.e_in);
        scrub_vec(&mut l.row_nz_in);
    }
    let descs: Vec<NormLegC> = legs
        .iter()
        .zip(&bufs)
        .map(|(l, b)| NormLegC {
            n: b.0.ptr() as *const i64,
            e_in: b.1.ptr() as *const i32,
            row_nz: b.2.ptr() as *const u8,
            n_limbs: l.params.limbs as i32,
            sh_min: l.params.sh_min() as i32,
        })
        .collect();
    // SAFETY: plain host helper.
    let ww = unsafe { zkml_tv_b3_norm_work_words(nl as c_int, rows as i64) };
    need(ww > 0, || format!("group {}: work words {ww}", g.site))?;
    let (mut elem, mut row) = (out_u64(nl * NORM_NEC * n)?, out_u64(nl * NORM_NEC * rows)?);
    let (mut blk, mut colh, mut work) = (out_u64(NORM_NBC * nb)?, out_u64(nb * cols)?, out_u64(ww as usize)?);
    let out = NormOutC { elem: elem.ptr_mut(), estride: n as u64, row: row.ptr_mut(), rstride: rows as u64, blk: blk.ptr_mut(), colh: colh.ptr_mut() };
    let (nbad, obad) = ctr.ptrs();
    // SAFETY: `descs` names `nl` live legs; outputs hold their documented sizes.
    let rc = unsafe {
        zkml_tv_b3_norm_group_pin_and_pack_dev(
            descs.as_ptr(),
            nl as c_int,
            rows as i64,
            cols as c_int,
            g.w_q as c_int,
            fb as c_int,
            out,
            std::ptr::null_mut(),
            work.ptr_mut(),
            nbad,
            obad,
            st(),
        )
    };
    rc_ok(rc, &format!("norm pack {}", g.site))?;
    let mut q = out_i64(nl * n)?;
    for m in 0..nl {
        gl_to_i64(&elem, m * NORM_NEC * n, &mut q, m * n, n, Q_LIM, ctr)?;
    }
    Ok((q, n))
}

/// Kernel 4: the RoPE VJP of `heads` head-major `[rows, dh]` blocks into
/// `[rows, heads * dh]`.
pub fn rope_vjp(g: &DevBuf<i64>, cos: &DevBuf<i64>, sin: &DevBuf<i64>, rows: usize, dh: usize, heads: usize, pairing: RopePairing, ctr: &mut WitCounters) -> Result<DevBuf<i64>, String> {
    need(g.len() == heads * rows * dh && cos.len() == rows * dh && sin.len() == rows * dh, || "rope lengths".into())?;
    let mut out = out_i64(rows * heads * dh)?;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: lengths checked against the strides given.
    let rc = unsafe {
        zkml_tv_b3_rope_vjp_dev(
            g.ptr() as _,
            cos.ptr() as _,
            sin.ptr() as _,
            rows as i64,
            dh as c_int,
            heads as c_int,
            pairing as c_int,
            (rows * dh) as i64,
            dh as i64,
            dh as i64,
            (heads * dh) as i64,
            out.ptr_mut() as _,
            nb,
            ob,
            st(),
        )
    };
    rc_ok(rc, "rope_vjp")?;
    Ok(out)
}

/// The head CE outputs: `dl` (`H2` input), `p`, and the `H1` trace `e`, `D`.
pub struct CeDev {
    pub dl: DevBuf<i64>,
    pub p: DevBuf<u64>,
    pub div_e: DevBuf<u64>,
    pub div_d: DevBuf<u64>,
}

/// Kernel 5 on the exp numerators `e` (`[s, v]`).
pub fn ce_head(e: &DevBuf<u64>, loss_mask: &DevBuf<u8>, tokens: &DevBuf<u32>, s: usize, v: usize, mant: u64, ctr: &mut WitCounters) -> Result<CeDev, String> {
    need(e.len() == s * v && loss_mask.len() == s && tokens.len() == s, || "ce lengths".into())?;
    let mut o = CeDev { dl: out_i64(s * v)?, p: out_u64(s * v)?, div_e: out_u64(s * v)?, div_d: out_u64(s)? };
    let (nb, ob) = ctr.ptrs();
    // SAFETY: lengths checked; direct mode (no table).
    let rc = unsafe {
        zkml_tv_b3_ce_head_dev(
            e.ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            loss_mask.ptr() as *const u8,
            tokens.ptr() as *const u32,
            s as i64,
            v as i64,
            mant,
            o.dl.ptr_mut() as _,
            o.p.ptr_mut(),
            std::ptr::null_mut(),
            o.div_e.ptr_mut(),
            o.div_d.ptr_mut(),
            nb,
            ob,
            st(),
        )
    };
    rc_ok(rc, "ce_head")?;
    Ok(o)
}

/// The `H6` token scatter of `sc` (`[d, s]`) into `[v, d]`.
pub fn scatter_tok(sc: &DevBuf<u32>, tokens: &DevBuf<u32>, s: usize, d: usize, v: usize, ctr: &mut WitCounters) -> Result<DevBuf<i64>, String> {
    need(sc.len() == d * s && tokens.len() == s, || "scatter lengths".into())?;
    let mut out = out_i64(v * d)?;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: lengths checked.
    let rc = unsafe {
        zkml_tv_b3_scatter_tok_dev(sc.ptr() as _, tokens.ptr() as _, s as i64, d as i64, v as i64, out.ptr_mut() as _, nb, ob, st())
    };
    rc_ok(rc, "scatter_tok")?;
    Ok(out)
}

/// Kernel 6: zero `b` on the stream, then count the words that read nonzero.
pub fn scrub_checked<T: crate::gpu1to1::core::DevElem>(b: &mut DevBuf<T>, ctr: &mut WitCounters) -> Result<(), String> {
    let bytes = b.len() * T::BYTES;
    let (nb, ob) = ctr.ptrs();
    // SAFETY: the buffer holds `bytes` bytes.
    rc_ok(unsafe { zkml_tv_b3_wit_scrub_dev(b.ptr_mut() as *mut c_void, bytes, st()) }, "scrub")?;
    // SAFETY: as above.
    rc_ok(unsafe { zkml_tv_b3_wit_scrub_check_dev(b.ptr() as *const c_void, bytes, nb, ob, st()) }, "scrub check")
}

/// A device output of the trace.
pub enum DevT {
    I64(DevBuf<i64>),
    U64(DevBuf<u64>),
}

impl DevT {
    fn scrub(&mut self, ctr: &mut WitCounters) -> Result<(), String> {
        match self {
            DevT::I64(b) => scrub_checked(b, ctr),
            DevT::U64(b) => scrub_checked(b, ctr),
        }
    }
    /// The words as `i64` (test and gate use only).
    pub fn download_i64(&self) -> Result<SecretVec<i64>, String> {
        Ok(SecretVec::new(match self {
            DevT::I64(b) => dev(b.download(), "download")?,
            DevT::U64(b) => dev(b.download(), "download")?.into_iter().map(|x| x as i64).collect(),
        }))
    }
}

/// The device witness of 1 backward: every integer arm of the head, the 8
/// layers and the embedding, by name (`head.*`, `l{l}.*`, `emb.*`).
pub struct B3TraceDev {
    pub dims: Dims,
    tensors: Vec<(String, DevT)>,
    ctr: WitCounters,
    bnd: WitCounters,
}

/// The leg inputs of a trace group as the engine passed them: block meta
/// back to rows, a stacked leg back to its `nh` legs of rows `b * BLOCK + t`.
fn legs_of(g: &NormTrace, nh: usize) -> Vec<LegIn> {
    let per_row = |l: &LegTrace, br: usize| -> (Vec<i32>, Vec<u8>) {
        if l.block_meta {
            ((0..l.rows).map(|r| l.e_in[r / br]).collect(), (0..l.rows).map(|r| l.row_nz[r / br]).collect())
        } else {
            (l.e_in.to_vec(), l.row_nz.to_vec())
        }
    };
    if nh <= 1 {
        return g
            .legs
            .iter()
            .map(|l| {
                let (e_in, row_nz_in) = per_row(l, g.block_rows);
                LegIn { params: l.params, rows: l.rows, cols: l.cols, n: l.n.to_vec(), e_in, row_nz_in }
            })
            .collect();
    }
    let l = &g.legs[0];
    let rows = l.rows / nh;
    let cols = l.cols;
    let nb = rows / BLOCK;
    (0..nh)
        .map(|hh| {
            let mut n = Vec::with_capacity(rows * cols);
            let mut e_in = Vec::with_capacity(rows);
            let mut row_nz_in = Vec::with_capacity(rows);
            for b in 0..nb {
                for t in 0..BLOCK {
                    let sr = (b * nh + hh) * BLOCK + t;
                    n.extend_from_slice(&l.n[sr * cols..(sr + 1) * cols]);
                    e_in.push(l.e_in[sr]);
                    row_nz_in.push(l.row_nz[sr]);
                }
            }
            LegIn { params: l.params, rows, cols, n, e_in, row_nz_in }
        })
        .collect()
}

fn cast_of<'t>(cs: &'t [CastTrace], site: &str) -> Result<&'t CastTrace, String> {
    cs.iter().find(|c| c.site == site).ok_or_else(|| format!("{NAME_B3W}: no cast {site}"))
}

fn norm_of<'t>(ns: &'t [NormTrace], site: &str) -> Result<&'t NormTrace, String> {
    ns.iter().find(|g| g.site == site).ok_or_else(|| format!("{NAME_B3W}: no group {site}"))
}

impl B3TraceDev {
    fn push_i64(&mut self, name: String, b: DevBuf<i64>) {
        self.tensors.push((name, DevT::I64(b)));
    }
    fn push_u64(&mut self, name: String, b: DevBuf<u64>) {
        self.tensors.push((name, DevT::U64(b)));
    }

    fn gemm(&mut self, name: String, a: &DevBuf<u32>, b: &DevBuf<u32>, g: TvB3IntGemm) -> Result<(), String> {
        let mut c = out_i64(g.c_len() as usize)?;
        int_gemm(a, b, &mut c, &g, &mut self.ctr)?;
        self.push_i64(name, c);
        Ok(())
    }

    fn cast(&mut self, cs: &[CastTrace], site: &str) -> Result<DevBuf<u32>, String> {
        cast_dev(cast_of(cs, site)?, &mut self.bnd)
    }

    fn norm(&mut self, ns: &[NormTrace], site: &str, nh: usize) -> Result<(DevBuf<i64>, usize), String> {
        norm_q(norm_of(ns, site)?, nh, &mut self.bnd)
    }

    /// Every integer arm of `w`'s backward on the device; `tr` supplies the
    /// cast inputs and the normalizer legs, packed here by the device.
    pub fn build(w: &FwdWitness, tr: &B3Trace) -> Result<B3TraceDev, String> {
        let dm = w.dims;
        let Dims { s, d, f, h, kv, dh, v, layers } = dm;
        let (hd, kvd, grp) = (dm.hd(), dm.kvd(), h / kv);
        need(tr.dims == dm && kv == 1 && tr.layers.len() == layers, || "trace dims".into())?;
        let mut me = B3TraceDev { dims: dm, tensors: Vec::new(), ctr: WitCounters::new()?, bnd: WitCounters::new()? };
        let tokens = dev(DevBuf::upload(&w.tokens, Class::Work), "tokens")?;
        let mask = dev(DevBuf::upload(&w.loss_mask, Class::Work), "mask")?;
        let cos = dev(DevBuf::upload(&w.rope_cos, Class::Work), "cos")?;
        let sin = dev(DevBuf::upload(&w.rope_sin, Class::Work), "sin")?;

        // Head: CE, HN1, g_dU.
        let n_kept = row_mask(&w.loss_mask).iter().filter(|&&k| k).count() as u64;
        let cs = ce_scale(n_kept).map_err(|e| format!("{NAME_B3W}: ce scale: {e:?}"))?;
        let ce_e = dev(DevBuf::upload(&w.ce_exp, Class::Secret), "ce_exp")?;
        let ce = ce_head(&ce_e, &mask, &tokens, s, v, cs.mant, &mut me.ctr)?;
        me.push_i64("head.dl".into(), ce.dl);
        me.push_u64("head.p".into(), ce.p);
        me.push_u64("head.div_e".into(), ce.div_e);
        me.push_u64("head.div_d".into(), ce.div_d);
        let hc = &tr.head.casts;
        let emb = WeightView::from_fp32_per_tensor(&w.emb, v, d).map_err(|e| format!("{NAME_B3W}: emb view: {e:?}"))?;
        let (h2, ve) = (me.cast(hc, "H2")?, upload_i32(&emb.scaled())?);
        me.gemm("head.HN1".into(), &h2, &ve, TvB3IntGemm::plain(s, d, v, true))?;
        let (h3, h4) = (me.cast(hc, "H3")?, me.cast(hc, "H4")?);
        me.gemm("head.g_dU".into(), &h3, &h4, TvB3IntGemm::plain(v, d, s, false))?;
        let h6 = me.cast(hc, "H6")?;
        let scat = scatter_tok(&h6, &tokens, s, d, v, &mut me.ctr)?;
        me.push_i64("emb.scatter".into(), scat);

        for lt in &tr.layers {
            let l = lt.layer;
            let lf = &w.layers[l];
            let fr = lt.op_fracs;
            let (cs, ns) = (&lt.casts[..], &lt.norms[..]);
            let key = |x: &str| format!("l{l}.{x}");
            let view = |m: &[u32], r: usize, cc: usize| -> Result<DevBuf<u32>, String> {
                upload_i32(&WeightView::from_fp32_per_tensor(m, r, cc).map_err(|e| format!("{NAME_B3W}: view: {e:?}"))?.scaled())
            };
            let (vq, vk, vv, vo) = (view(&lf.wq, hd, d)?, view(&lf.wk, kvd, d)?, view(&lf.wv, kvd, d)?, view(&lf.wo, d, hd)?);
            let (vg, vu, vd) = (view(&lf.wg, f, d)?, view(&lf.wu, f, d)?, view(&lf.wd, d, f)?);
            // Dgrads against the E4M3 weight views (B stored k x n).
            for (name, site, wv, g) in [
                ("N1", "L1", &vd, TvB3IntGemm::plain(s, f, d, true)),
                ("N2", "L3", &vg, TvB3IntGemm::plain(s, d, f, true)),
                ("N3", "L5", &vu, TvB3IntGemm::plain(s, d, f, true)),
                ("N6", "L8", &vo, TvB3IntGemm::plain(s, hd, d, true)),
                ("N12", "L16", &vq, TvB3IntGemm::plain(s, d, hd, true)),
                ("N13", "L18", &vk, TvB3IntGemm::plain(s, d, kvd, true)),
                ("N14", "L20", &vv, TvB3IntGemm::plain(s, d, kvd, true)),
            ] {
                let a = me.cast(cs, site)?;
                me.gemm(key(name), &a, wv, g)?;
            }
            // Wgrads (n x k along the tokens), then attention (GQA: B batch hh / grp).
            let (l24, l26) = (me.cast(cs, "L24")?, me.cast(cs, "L26")?);
            for (name, sa, sb, g) in [
                ("g_down", "L2", Some("L23"), TvB3IntGemm::plain(d, f, s, false)),
                ("g_gate", "L4", None, TvB3IntGemm::plain(f, d, s, false)),
                ("g_up", "L6", None, TvB3IntGemm::plain(f, d, s, false)),
                ("g_o", "L9", Some("L25"), TvB3IntGemm::plain(d, hd, s, false)),
                ("g_q", "L17", None, TvB3IntGemm::plain(hd, d, s, false)),
                ("g_k", "L19", None, TvB3IntGemm::plain(kvd, d, s, false)),
                ("g_v", "L21", None, TvB3IntGemm::plain(kvd, d, s, false)),
                ("N7", "L10", Some("L29"), TvB3IntGemm::batched(s, s, dh, false, h, grp)),
                ("N9", "L14", Some("L27"), TvB3IntGemm::batched(s, dh, s, false, h, grp)),
                ("N10", "L15", Some("L28"), TvB3IntGemm::batched(s, dh, s, false, h, 1)),
                ("N11", "L13", Some("L11"), TvB3IntGemm::batched(s, dh, s, false, h, 1)),
            ] {
                let a = me.cast(cs, sa)?;
                let own = sb.map(|x| me.cast(cs, x)).transpose()?;
                let b = own.as_ref().unwrap_or(if matches!(name, "g_gate" | "g_up") { &l24 } else { &l26 });
                me.gemm(key(name), &a, b, g)?;
            }
            drop((l24, l26));

            // SwiGLU VJP: N1b from gh = q(N1), then ga, gb from gs = q(N1b).
            let (gh, _) = me.norm(ns, "N1", 1)?;
            let up = upload_i64(&lf.up)?;
            let (mut n1b, mut ulo) = (out_i64(s * f)?, out_u64(s * f)?);
            swiglu_n1b(&gh, &up, &mut n1b, &mut ulo, &mut me.ctr)?;
            me.push_i64(key("N1b"), n1b);
            me.push_u64(key("u_lo"), ulo);
            let (gs, _) = me.norm(ns, "N1b", 1)?;
            let (sl, sp) = (upload_i64(&lf.silu)?, upload_i64(&lf.silu_p)?);
            let (mut ga, mut gb) = (out_i64(s * f)?, out_i64(s * f)?);
            swiglu_ga_gb(&gh, &gs, &sl, &sp, &mut ga, &mut gb, &mut me.ctr)?;
            me.push_i64(key("ga"), ga);
            me.push_i64(key("gb"), gb);

            // RMSNorm VJPs on the device sums of the legs before them.
            for (vsite, src, x, u, op) in [
                ("N4", "N2+N3", &lf.normed, &lf.u_mlp, fr.normed),
                ("N15", "N12+N13+N14", &lf.n1, &lf.u_attn, fr.n1),
            ] {
                let gsum = me.norm_sum(ns, src)?;
                let (dx, du) = (upload_i64(x)?, upload_i64(u)?);
                let o = rmsnorm_vjp(&gsum, &dx, &du, d, op, &mut me.ctr)?;
                me.push_i64(key(&format!("{vsite}.n")), o.n);
                me.push_i64(key(&format!("{vsite}.dot")), o.dot);
                me.push_i64(key(&format!("{vsite}.d1")), o.d1);
                me.push_i64(key(&format!("{vsite}.coef2")), o.coef2);
            }
            // The residual adds: gattn = q(N4) + q(N5), gx = q(N15) + q(N16).
            for (name, src) in [("gattn", "N4+N5"), ("gx", "N15+N16")] {
                let out = me.norm_sum(ns, src)?;
                me.push_i64(key(name), out);
            }
            // RoPE VJPs: per query head on q(N9), per KV head on sum q(N10).
            let (gq, _) = me.norm(ns, "N9", h)?;
            let gqp = rope_vjp(&gq, &cos, &sin, s, dh, h, w.rope_pairing, &mut me.ctr)?;
            me.push_i64(key("gqp"), gqp);
            let (q10, n10) = me.norm(ns, "N10", h)?;
            let leg = |m: usize| -> *const i64 {
                // SAFETY: m < h legs of n10 words each in q10.
                unsafe { (q10.ptr() as *const i64).add(m * n10) }
            };
            // SAFETY: every pointer names n10 live words of q10 or gk.
            let mut gk = unsafe { leg_sum_raw(&(0..h.min(3)).map(leg).collect::<Vec<_>>(), n10, &mut me.ctr)? };
            let mut m = 3;
            while m < h {
                let mut parts = vec![gk.ptr() as *const i64];
                parts.extend((m..(m + 2).min(h)).map(leg));
                // SAFETY: as above.
                gk = unsafe { leg_sum_raw(&parts, n10, &mut me.ctr)? };
                m += 2;
            }
            let gkp = rope_vjp(&gk, &cos, &sin, s, dh, kv, w.rope_pairing, &mut me.ctr)?;
            me.push_i64(key("gkp"), gkp);
        }
        Ok(me)
    }

    /// The device sum of the `q` legs of 1-to-3-leg group `site`.
    fn norm_sum(&mut self, ns: &[NormTrace], site: &str) -> Result<DevBuf<i64>, String> {
        let (q, n) = self.norm(ns, site, 1)?;
        let nl = q.len() / n;
        let p: Vec<*const i64> = (0..nl).map(|m| {
            // SAFETY: m < nl legs of n words in q.
            unsafe { (q.ptr() as *const i64).add(m * n) }
        }).collect();
        // SAFETY: every pointer names n live words of q.
        unsafe { leg_sum_raw(&p, n, &mut self.ctr) }
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.0.as_str()).collect()
    }

    /// The words of `name` (gate and test use: secret, scrubbed on drop).
    pub fn get(&self, name: &str) -> Result<SecretVec<i64>, String> {
        let t = self.tensors.iter().find(|t| t.0 == name).ok_or_else(|| format!("{NAME_B3W}: no tensor {name}"))?;
        t.1.download_i64()
    }

    /// Moves tensor `name` out of the set (still `Secret`, scrubbed on free).
    pub fn take_i64(&mut self, name: &str) -> Result<DevBuf<i64>, String> {
        let i = self.tensors.iter().position(|t| t.0 == name).ok_or_else(|| format!("{NAME_B3W}: no tensor {name}"))?;
        match self.tensors.remove(i).1 {
            DevT::I64(b) => Ok(b),
            DevT::U64(_) => Err(format!("{NAME_B3W}: {name} holds field words, not int64")),
        }
    }

    /// `(n_bad, or_bad)` over every arm and boundary pack run so far; a
    /// boundary refusal adds [`B3W_BND`] to `or_bad`.
    pub fn verdict(&self) -> Result<(u64, u32), String> {
        let (n, why) = self.ctr.read()?;
        let (nb, _) = self.bnd.read()?;
        Ok((n + nb, why | if nb > 0 { B3W_BND } else { 0 }))
    }

    /// `(n_bad, or_bad)` of the cast and normalizer packs and the word
    /// conversions alone (their own reason bits).
    pub fn boundary_verdict(&self) -> Result<(u64, u32), String> {
        self.bnd.read()
    }

    /// R-SC3: zero every output and count the words that read back nonzero.
    pub fn scrub(&mut self) -> Result<u64, String> {
        let mut c = WitCounters::new()?;
        for t in self.tensors.iter_mut() {
            t.1.scrub(&mut c)?;
        }
        Ok(c.read()?.0)
    }
}

static DROP_SCRUB_FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cumulative failed or nonzero device scrubs inside `B3TraceDev::drop`.
pub fn drop_scrub_failures() -> u64 {
    DROP_SCRUB_FAILS.load(std::sync::atomic::Ordering::SeqCst)
}

impl Drop for B3TraceDev {
    fn drop(&mut self) {
        if !matches!(self.scrub(), Ok(0)) {
            DROP_SCRUB_FAILS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::tv::bwd_e4m3_ref::{run_b3_backward_traced, synth_fwd_witness_for, RunOpts, Step};

    const SEED: u64 = 0xB3_1B00_0001;

    /// Every device tensor against the CPU trace: `(words, diffs, tensors)`.
    fn parity(w: &FwdWitness, tr: &B3Trace, dv: &B3TraceDev) -> (u64, u64, usize) {
        let mut remaining: std::collections::BTreeSet<_> = dv.names().into_iter().collect();
        let (mut words, mut diffs, mut tensors) = (0u64, 0u64, 0);
        tr.visit_device_words(w, |name, expected| {
            assert!(remaining.remove(name), "missing or repeated tensor {name}");
            let got = dv.get(name)?;
            assert_eq!(got.len(), expected.len(), "{name}: length");
            let different = got.iter().zip(expected).filter(|(a, b)| a != b).count() as u64;
            if different > 0 {
                eprintln!("B3W parity: {name}: {different} of {} words differ", expected.len());
            }
            words += expected.len() as u64;
            diffs += different;
            tensors += 1;
            Ok(())
        }).unwrap();
        assert!(remaining.is_empty(), "uncompared device tensors: {remaining:?}");
        assert_eq!(tensors, 7 + 34 * w.dims.layers);
        (words, diffs, tensors)
    }

    fn run(dims: Dims, step: Step, label: &str) {
        let w = synth_fwd_witness_for(dims, SEED, step, RecipeVer::V2_6).unwrap();
        let (_, tr) = run_b3_backward_traced(&w, RunOpts::default()).unwrap();
        let mut dv = B3TraceDev::build(&w, &tr).unwrap();
        let (n_bad, why) = dv.verdict().unwrap();
        let (words, diffs, tensors) = parity(&w, &tr, &dv);
        println!("B3W twin parity {label}: tensors={tensors} words={words} diffs={diffs} n_bad={n_bad} or_bad=0x{why:x}");
        assert_eq!((n_bad, why), (0, 0), "{label}: the device refused an honest witness");
        assert!(words > 0 && tensors > 0, "{label}: nothing compared");
        assert_eq!(diffs, 0, "{label}: GPU twin differs from run_b3_backward_traced");
        let left = dv.scrub().unwrap();
        println!("B3W scrub {label}: nonzero words after scrub={left}");
        assert_eq!(left, 0);
    }

    #[test]
    fn b3w_twin_parity_micro_steps_1_and_2() {
        run(Dims::MICRO, Step::One, "MICRO step 1");
        run(Dims::MICRO, Step::Two, "MICRO step 2");
    }

    #[test]
    fn b3w_twin_parity_nano() {
        run(Dims::NANO, Step::One, "Nano step 1");
    }

    #[test]
    fn b3w_parity_catches_a_wrong_witness() {
        let w1 = synth_fwd_witness_for(Dims::MICRO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let w2 = synth_fwd_witness_for(Dims::MICRO, SEED, Step::Two, RecipeVer::V2_6).unwrap();
        let (_, tr1) = run_b3_backward_traced(&w1, RunOpts::default()).unwrap();
        let dv = B3TraceDev::build(&w2, &tr1).unwrap();
        let (words, diffs, tensors) = parity(&w1, &tr1, &dv);
        println!("B3W positive control (step 2 witness, step 1 trace): tensors={tensors} words={words} diffs={diffs}");
        assert!(diffs > 0, "parity missed a wrong witness");
    }

    #[test]
    fn b3w_refusals_are_counted_on_the_device() {
        let mut ctr = WitCounters::new().unwrap();
        let a = upload_i32(&[1 << 24, 1, 1, 1]).unwrap();
        let b = upload_i32(&[1, 1, 1, 1]).unwrap();
        let mut c = out_i64(4).unwrap();
        int_gemm(&a, &b, &mut c, &TvB3IntGemm::plain(2, 2, 2, false), &mut ctr).unwrap();
        let (n, why) = ctr.read().unwrap();
        assert!(n > 0 && why & B3W_DOM != 0, "operand 2^24 refused: {n} 0x{why:x}");
        ctr.reset().unwrap();
        let mut bad = TvB3IntGemm::plain(2, 2, 2, false);
        bad.k = 1 << 17;
        assert!(int_gemm(&a, &b, &mut c, &bad, &mut ctr).is_err(), "k = 2^17 refused");
        let gh = upload_i64(&[1, 2]).unwrap();
        let up = upload_i64(&[1 << 39, 0]).unwrap();
        let (mut n1b, mut ulo) = (out_i64(2).unwrap(), out_u64(2).unwrap());
        swiglu_n1b(&gh, &up, &mut n1b, &mut ulo, &mut ctr).unwrap();
        let (n, why) = ctr.read().unwrap();
        assert!(n > 0 && why & B3W_UPR != 0, "UpRange refused: {n} 0x{why:x}");
        println!("B3W refusals: gemm domain, gemm k shape, UpRange all refused");
    }

    /// The device casts and normalizers against `cast_e4m3` and `normalize`
    /// on every site `build` reads, then 3 refusals the device must count.
    #[test]
    fn b3w_boundary_packs_match_the_cpu_twins() {
        use zkml_reduction::tv::bwd_e4m3_ref::{cast_e4m3, normalize, CastIn};
        let w = synth_fwd_witness_for(Dims::MICRO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let (_, mut tr) = run_b3_backward_traced(&w, RunOpts::default()).unwrap();
        let h = w.dims.h;
        let mut ctr = WitCounters::new().unwrap();
        let (mut casts, mut groups, mut words, mut diffs) = (0usize, 0usize, 0u64, 0u64);
        for c in tr.head.casts.iter().chain(tr.layers.iter().flat_map(|lt| lt.casts.iter())) {
            let cin = CastIn {
                w: c.w.to_vec(),
                rows: c.rows,
                k: c.k,
                tile: c.tile,
                grid: c.grid.to_vec(),
                group: c.group.clone(),
                n_groups: c.e_floor.len(),
                b_bits: c.b_bits,
            };
            let want = cast_e4m3(cin).unwrap_or_else(|e| panic!("{}: {e:?}", c.site)).scaled();
            let got = cast_dev(c, &mut ctr).unwrap_or_else(|e| panic!("{e}")).download().unwrap();
            assert_eq!(got.len(), want.len(), "{}: length", c.site);
            diffs += got.iter().zip(&want).filter(|(a, b)| **a as i32 != **b).count() as u64;
            words += want.len() as u64;
            casts += 1;
        }
        let sites = [("N1", 1), ("N1b", 1), ("N2+N3", 1), ("N12+N13+N14", 1), ("N4+N5", 1), ("N15+N16", 1), ("N9", h), ("N10", h)];
        for lt in &tr.layers {
            for (site, nh) in sites {
                let g = norm_of(&lt.norms, site).unwrap();
                let br = if nh > 1 { BLOCK } else { g.block_rows };
                let ng = normalize(g.w_q, br, legs_of(g, nh), RecipeVer::V2_6.xfloor()).unwrap_or_else(|e| panic!("{site}: {e:?}"));
                let want: Vec<i64> = ng.legs.iter().flat_map(|l| l.q_int()).collect();
                let got = norm_q(g, nh, &mut ctr).unwrap_or_else(|e| panic!("{e}")).0.download().unwrap();
                assert_eq!(got.len(), want.len(), "l{} {site}: length", lt.layer);
                diffs += got.iter().zip(&want).filter(|(a, b)| a != b).count() as u64;
                words += want.len() as u64;
                groups += 1;
            }
        }
        let (n_bad, why) = ctr.read().unwrap();
        println!("B3W boundary twins: casts={casts} groups={groups} words={words} diffs={diffs} n_bad={n_bad} or_bad=0x{why:x}");
        assert!(casts > 0 && groups == sites.len() * tr.layers.len() && words > 0, "nothing compared");
        assert_eq!((diffs, n_bad, why), (0, 0, 0), "device boundary differs from the CPU twins");

        let mut refused = 0usize;
        let mut bad = WitCounters::new().unwrap();
        let l1 = tr.layers[0].casts.iter().position(|c| c.site == "L1").unwrap();
        let w0 = std::mem::replace(&mut tr.layers[0].casts[l1].w[0], 1 << 50);
        let _ = cast_dev(&tr.layers[0].casts[l1], &mut bad).unwrap();
        tr.layers[0].casts[l1].w[0] = w0;
        let (n, why) = bad.read().unwrap();
        assert!(n > 0 && why != 0, "a cast word 2^50 was packed: {n} 0x{why:x}");
        refused += 1;
        let mut bad = WitCounters::new().unwrap();
        let i45 = tr.layers[0].norms.iter().position(|g| g.site == "N4+N5").unwrap();
        let n0 = std::mem::replace(&mut tr.layers[0].norms[i45].legs[1].n[0], 1 << 30);
        let _ = norm_q(&tr.layers[0].norms[i45], 1, &mut bad).unwrap();
        tr.layers[0].norms[i45].legs[1].n[0] = n0;
        let (n, why) = bad.read().unwrap();
        assert!(n > 0 && why != 0, "a residual leg word 2^30 was packed: {n} 0x{why:x}");
        refused += 1;

        let lim = (1i64 << 62) - 1;
        let vals = [0, 1, -1, 5, lim, -lim, 1 << 62];
        let mut bad = WitCounters::new().unwrap();
        let src = upload_i64(&vals).unwrap();
        let mut gl = out_u64(vals.len()).unwrap();
        i64_to_gl(&src, &mut gl, &mut bad).unwrap();
        assert_eq!(bad.read().unwrap().0, 1, "|v| = 2^62 refused alone");
        let mut back = out_i64(6).unwrap();
        gl_to_i64(&gl, 0, &mut back, 0, 6, lim as u64, &mut bad).unwrap();
        assert_eq!(back.download().unwrap(), vals[..6].to_vec(), "round trip");
        assert_eq!(bad.read().unwrap().0, 1, "no refusal inside the window");
        gl_to_i64(&gl, 0, &mut back, 0, 6, 1, &mut bad).unwrap();
        assert_eq!(bad.read().unwrap().0, 4, "|v| > 1 refused (5, 2^62 - 1 twice)");
        let p = dev(DevBuf::upload(&[0xFFFF_FFFF_0000_0001u64], Class::Secret), "p").unwrap();
        gl_to_i64(&p, 0, &mut back, 0, 1, lim as u64, &mut bad).unwrap();
        assert_eq!(bad.read().unwrap().0, 5, "the word p is not canonical");
        refused += 1;
        println!("B3W boundary refusals: {refused}/3 (cast window, residual leg, word conversions)");
    }
}
