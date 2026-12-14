//! Module A: the attention half of the forward module (FWD5).
//!
//! Step 1 (this file): the K-ATTN op (A8: `av` and the row sums from the 3 code
//! buffers) and the requant op (A10: cells and the quotient from `av` and the row
//! sums), both against arena regions, no allocation and no sync inside `run`.
//! The other ops of `module_a_plan.txt` (projections, rope, casts, F2 exp,
//! accumulate, residual) follow, each first as a `(b)` op (existing entry plus a
//! device copy into the region) and then as a destination-pointer entry.
//!
//! Secrets: every region here holds secret data except the row sums (declared
//! `D_b` leak): `alloc_secret` for codes, `av`, quotient and cells.

use super::arena::{Alloc, Elem, Region};
use super::capture::Field;
use super::refusal::Site;
use super::step::{Half, HalfOut, Op, PlanIo, RunErr, StepCx};
use crate::gpu1to1::{fwd5, kattn};
use crate::gpu_ntt::GpuMatrix;
use std::mem::ManuallyDrop;
use std::sync::Arc;

unsafe extern "C" {
    fn zkml_1to1_fwdm_attn_d2d(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize, st: *mut std::ffi::c_void) -> i32;
}

/// A non-owning `GpuMatrix` over an arena region, for the existing entries that
/// take a resident handle. Never dropped: the arena owns the memory.
pub(crate) fn view_gm(r: Region) -> ManuallyDrop<GpuMatrix> {
    ManuallyDrop::new(GpuMatrix::from_device(r.ptr, r.len))
}

/// `(b)` form: the result of an existing entry (a fresh cudaMalloc buffer) is
/// copied into `dst` on the stream and freed. The free synchronizes the device;
/// the first form of module A accepts that and names the op with `(b)`.
pub(crate) fn adopt_into(dst: Region, m: GpuMatrix, cx: &StepCx, op: &'static str) -> Result<(), RunErr> {
    if m.len_u64() != dst.len {
        return Err(op_err(op, -40));
    }
    // `m` was produced on legacy stream 0; order cx.stream after stream 0 (no host sync).
    let wrc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_stream_wait(cx.stream.raw(), std::ptr::null_mut()) };
    if wrc != 0 {
        return Err(op_err(op, wrc));
    }
    // SAFETY: both buffers hold `dst.bytes()` bytes; `m` outlives the copy (sync below).
    let rc = unsafe { zkml_1to1_fwdm_attn_d2d(dst.dev_ptr() as *mut _, m.dev_ptr() as *const _, dst.bytes(), cx.stream.raw()) };
    if rc != 0 {
        return Err(op_err(op, rc));
    }
    cx.stream.sync(op).map_err(|_| op_err(op, -41))?;
    drop(m);
    Ok(())
}

/// The public shape of one attention call (all heads of a layer).
#[derive(Clone)]
pub struct AttnShape {
    pub ns: usize,
    pub heads: usize,
    pub kv: usize,
    /// Frac of `av` (the group's `vf`).
    pub vf: u32,
    /// Requant shift `requant_frac - num_frac`, public.
    pub up: u32,
    /// `2^-requant_frac` as a canonical field word, public.
    pub inv2: u64,
    pub exp_cfg: crate::wide_exp::WideExpConfig,
}

const DH: usize = 64;

impl AttnShape {
    pub fn s(&self) -> usize {
        1usize << self.ns
    }
}

/// Regions the K-ATTN and requant ops read and write.
#[derive(Clone, Copy)]
pub struct KattnRegions {
    /// `[heads][S][64]` fp8 codes.
    pub q: Region,
    /// `[kv][S][64]` fp8 codes.
    pub k: Region,
    pub v: Region,
    /// K-ATTN workspace (public bytes).
    pub ws: Region,
    /// `[heads][S]` row sums (u64, the declared leak).
    pub den: Region,
    /// `[heads][S][64]` av as i64.
    pub av: Region,
    pub site: Site,
}

fn op_err(op: &'static str, rc: i32) -> RunErr {
    RunErr::Op { op, rc }
}

/// A8: K-ATTN on the code regions. The refusal word is the site slot.
pub struct KattnOp {
    sh: AttnShape,
    r: KattnRegions,
    err: usize,
    ks: Arc<(kattn::Shape, Vec<u64>)>,
}

impl KattnOp {
    pub fn new(sh: &AttnShape, r: KattnRegions, err_slot: *mut u32) -> Result<Self, RunErr> {
        use zkml_reduction::cast_exact_ref::exp as d1;
        let c = zkml_reduction::skel::exp_cfg(&sh.exp_cfg);
        let tab = zkml_reduction::skel::tab_exp(c).ok_or(op_err("attn.kattn.tab", -1))?;
        let rs = d1::ExpShape::new(c, DH.trailing_zeros() as usize, tab.lb).map_err(|_| op_err("attn.kattn.shape", -2))?;
        let ksh = kattn::Shape::new(sh.ns as u32, (sh.heads / sh.kv) as u32, 1, &rs, sh.vf)
            .map_err(|_| op_err("attn.kattn.shape", -3))?;
        Ok(KattnOp { sh: sh.clone(), r, err: err_slot as usize, ks: Arc::new((ksh, tab.t.clone())) })
    }

    /// Workspace bytes for one kv group (the call runs once per group).
    pub fn ws_bytes(sh: &AttnShape, tab_lb_cfg: &kattn::Shape) -> Result<usize, RunErr> {
        let o = kattn::Outputs { stacks: false, av: true, smax_argf: false };
        let b = kattn::ws_bytes(tab_lb_cfg, o).map_err(|_| op_err("attn.kattn.ws", -4))?;
        let _ = sh;
        Ok(b as usize)
    }
}

impl Op for KattnOp {
    fn name(&self) -> &'static str {
        "attn.kattn"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let (ksh, tab) = (&self.ks.0, &self.ks.1);
        let s = self.sh.s();
        let per = self.sh.heads / self.sh.kv;
        // The T_j table is built once per process and config (a sync on first use only).
        let tj = crate::gpu1to1::wf::tj_ptr(ksh, tab, crate::gpu1to1::k2::Stream::compute())
            .map_err(|_| op_err("attn.kattn.tj", -5))?;
        let o = kattn::Outputs { stacks: false, av: true, smax_argf: false };
        let wsb = kattn::ws_bytes(ksh, o).map_err(|_| op_err("attn.kattn.ws", -4))?;
        for g in 0..self.sh.kv {
            let p = kattn::Ptrs {
                q_codes: (self.r.q.ptr + g * per * s * DH) as *const u8,
                k_codes: (self.r.k.ptr + g * s * DH) as *const u8,
                v_codes: (self.r.v.ptr + g * s * DH) as *const u8,
                tj,
                ws: self.r.ws.ptr as *mut std::ffi::c_void,
                ws_bytes: wsb,
                denoms: (self.r.den.ptr + g * per * s * 8) as *mut u64,
                av_int: (self.r.av.ptr + g * per * s * DH * 8) as *mut i64,
                err: self.err as *mut u32,
                ..kattn::Ptrs::default()
            }
            .with_shape_lens(ksh)
            .map_err(|_| op_err("attn.kattn.lens", -6))?;
            // SAFETY: each pointer lies in a region sized from the same shape in `plan`.
            unsafe { kattn::run(ksh, 0, &p, cx.stream.raw()) }.map_err(|_| op_err("attn.kattn.run", -7))?;
        }
        Ok(())
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        Vec::new()
    }
}

/// A10: requant of every head. Outputs: quotient (field words) and, when `cells`
/// is set, the revealed cells.
pub struct ReqOp {
    sh: AttnShape,
    av: Region,
    den: Region,
    quot: Region,
    cells: Option<[Region; 3]>,
    err: usize,
}

impl ReqOp {
    pub fn new(sh: &AttnShape, av: Region, den: Region, quot: Region, cells: Option<[Region; 3]>, err: *mut u32) -> Self {
        ReqOp { sh: sh.clone(), av, den, quot, cells, err: err as usize }
    }
}

impl Op for ReqOp {
    fn name(&self) -> &'static str {
        "attn.requant"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let (s, n) = (self.sh.s(), self.sh.s() * DH);
        for h in 0..self.sh.heads {
            let cells = self.cells.map(|c| {
                let at = |r: Region| (r.ptr + h * n * 8) as *mut u64;
                (at(c[0]), at(c[1]), at(c[2]))
            });
            // SAFETY: the regions hold `heads * S * 64` words, `den` `heads * S` words.
            let rc = unsafe {
                fwd5::req_dst(
                    (self.av.ptr + h * n * 8) as *const i64,
                    (self.den.ptr + h * s * 8) as *const u64,
                    s,
                    DH,
                    self.sh.up,
                    self.sh.inv2,
                    self.err as *mut u32,
                    (self.quot.ptr + h * n * 8) as *mut u64,
                    cells,
                    cx.stream.raw(),
                )
            };
            if rc != 0 {
                return Err(op_err("attn.requant", rc));
            }
        }
        Ok(())
    }
}

/// The regions step 1 produces.
#[derive(Clone, Copy)]
pub struct AttnOutRegions {
    pub den: Region,
    pub av: Region,
    pub quot: Region,
    pub cells: Option<[Region; 3]>,
}

/// Plan of step 1 on any allocator (the unit test calls it without a `PlanIo`).
pub fn plan_ops(
    a: &mut dyn Alloc,
    sh: &AttnShape,
    want_cells: bool,
    q: Region,
    k: Region,
    v: Region,
    refusal: &super::refusal::RefusalWords,
) -> Result<(Vec<Box<dyn Op>>, AttnOutRegions), RunErr> {
    let (s, h) = (sh.s(), sh.heads);
    let site = a.site("attn.kattn.refusal")?;
    let site_rq = a.site("attn.requant.refusal")?;
    // The workspace size is a function of the public shape only.
    let probe = KattnOp::new(sh, KattnRegions { q, k, v, ws: q, den: q, av: q, site }, std::ptr::null_mut())?;
    let ws_b = KattnOp::ws_bytes(sh, &probe.ks.0)?;
    let ws = a.alloc_public_bytes("attn.kattn.ws", ws_b)?;
    let den = a.alloc_public("attn.den", h * s, Elem::Gl64)?;
    let av = a.alloc_secret("attn.av", h * s * DH, Elem::Gl64)?;
    let quot = a.alloc_secret("attn.av_norm", h * s * DH, Elem::Gl64)?;
    let cells = if want_cells {
        Some([
            a.alloc_secret("attn.cells.qmag", h * s * DH, Elem::Gl64)?,
            a.alloc_secret("attn.cells.rmag", h * s * DH, Elem::Gl64)?,
            a.alloc_secret("attn.cells.flg", h * s * DH, Elem::Gl64)?,
        ])
    } else {
        None
    };
    let r = KattnRegions { q, k, v, ws, den, av, site };
    let ops: Vec<Box<dyn Op>> = vec![
        Box::new(KattnOp::new(sh, r, refusal.slot(site))?),
        Box::new(ReqOp::new(sh, av, den, quot, cells, refusal.slot(site_rq))),
    ];
    Ok((ops, AttnOutRegions { den, av, quot, cells }))
}

/// The attention half, step 1: K-ATTN and requant from code regions the
/// caller provides (`t.q`, `t.k`, `t.v` in the WeightSet until the projection
/// ops exist). Not yet a full half: `x_out` is `x_in`.
pub struct AttnHalf {
    pub sh: AttnShape,
    pub want_cells: bool,
}

impl Half for AttnHalf {
    fn name(&self) -> &'static str {
        "attn"
    }

    fn plan(&mut self, a: &mut dyn Alloc, io: &mut PlanIo, x_in: Region) -> Result<HalfOut, RunErr> {
        let q = io.wset.get("t.q")?;
        let k = io.wset.get("t.k")?;
        let v = io.wset.get("t.v")?;
        let (ops, _) = plan_ops(a, &self.sh, self.want_cells, q, k, v, &io.refusal)?;
        Ok(HalfOut { ops, x_out: x_in })
    }
}

/// A2 `(b)`: `n1_wide[r, c] = x[r, c] * rf[r]` through the existing resident
/// rmsnorm entry. `rf` is the public per-row scale (host rule D-c).
pub struct RmsnormOp {
    pub x: Region,
    pub out: Region,
    pub rf: Vec<crate::gpu1to1::core::B>,
    pub rows: usize,
    pub cols: usize,
}

impl Op for RmsnormOp {
    fn name(&self) -> &'static str {
        "attn.n1.rmsnorm(b)"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        // The entry runs on the legacy stream: the input must be complete first.
        cx.stream.sync(self.name()).map_err(|_| op_err("attn.n1.rmsnorm(b)", -41))?;
        let xv = view_gm(self.x);
        let mut dp = crate::gpu_dispatch::Probe::new("res.rmsnorm");
        let m = dp
            .attempt(crate::gpu_ntt::resident_rmsnorm_dev(&xv, &self.rf, self.rows, self.cols))
            .ok_or(op_err("attn.n1.rmsnorm(b)", -42))?;
        adopt_into(self.out, m, cx, "attn.n1.rmsnorm(b)")
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::N1Wide, 0)]
    }
}

/// A4 `(b)`: one witness GEMM `out = a x b` (`m x k` by `k x n`) through the
/// existing resident Ozaki entry. Used for the q, k, v projections (48 per layer),
/// the per-head Wo products and the F2 scores GEMM. Scale hints are public.
pub struct GemmOp {
    pub name: &'static str,
    pub a: Region,
    pub b: Region,
    pub out: Region,
    pub s_a: Option<u32>,
    pub s_b: Option<u32>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub field: Option<(Field, usize)>,
}

impl Op for GemmOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        cx.stream.sync(self.name).map_err(|_| op_err(self.name, -41))?;
        let (av, bv) = (view_gm(self.a), view_gm(self.b));
        let mut dp = crate::gpu_dispatch::Probe::new("res.witness_gemm");
        let m = dp
            .attempt(crate::gpu_ntt::ozaki_gemm_recombine_resident_dev(&av, &bv, self.s_a, self.s_b, self.m, self.k, self.n))
            .ok_or(op_err(self.name, -43))?;
        adopt_into(self.out, m, cx, self.name)
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        self.field.into_iter().collect()
    }
}
