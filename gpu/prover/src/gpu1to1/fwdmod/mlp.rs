//! Module M, MLP half: the h operand edge as one enqueue-only op group.
//!
//! `plan_h_edge` allocates its scratch from the arena, registers its refusal
//! sites and returns the op list; the op writes the M scalar words and the
//! refusal words, never reads a device value on the host.

use super::arena::{Alloc, Elem, Region};
use super::mlpk;
use super::refusal::{RefusalWords, Site};
use super::scalars::ScalarId;
use super::step::{Op, RunErr, StepCx};
use super::capture::Field;

/// Refusal site names of module M (one device word each).
pub const SITE_HEDGE_CAST: &str = "mlp.hedge_cast";
pub const SITE_BOUND: &str = "mlp.bound";
pub const SITE_FRAC_MISMATCH: &str = "mlp.frac_mismatch";

/// M scalar words (published at layer end, read by H once).
pub const SC_H_OP_FRAC: ScalarId = ScalarId::m(0);
pub const SC_H_MIN_FB: ScalarId = ScalarId::m(1);
pub const SC_H_MAX_FB: ScalarId = ScalarId::m(2);
pub const SC_H_ROW_L1_BITS: ScalarId = ScalarId::m(3);
pub const SC_H_MAX_BITS: ScalarId = ScalarId::m(4);
pub const SC_H_IMPLIED_BITS: ScalarId = ScalarId::m(5);
pub const SC_OUT_FRAC: ScalarId = ScalarId::m(6);
pub const SC_OUT_BITS: ScalarId = ScalarId::m(7);
pub const SC_N_OP_FRAC: ScalarId = ScalarId::m(8);
pub const SC_N_BITS: ScalarId = ScalarId::m(9);
pub const SITE_NORMED_BITS: &str = "mlp.normed_bits";
pub const SITE_NORMED_CAST: &str = "mlp.normed_cast";
pub const SITE_FRAC_MISMATCH_NORMED: &str = "mlp.frac_mismatch_normed";
pub const SITE_OUT_BITS: &str = "mlp.out_bits";
pub const SITE_FRAC_MISMATCH_OUT: &str = "mlp.frac_mismatch_out";

/// Shape and public inputs of the h edge.
#[derive(Clone, Copy, Debug)]
pub struct HEdgeCfg {
    /// Elements of h (`rows * d_ff`).
    pub n: usize,
    /// Operand block (`scale::operand_block(n)`).
    pub block: usize,
    /// Contracted row length (`d_ff`).
    pub contract: usize,
    /// Declared frac of h (the analytic frac; rule L6').
    pub analytic: u32,
    /// `Some(h_op)` in F1 and F2 (`Fracs.known`): the scan must equal it.
    pub declared_h_op: Option<u32>,
    /// `DownMantissaBits` of the down weights (public).
    pub down_bits: u32,
}

/// Regions the h edge produces.
#[derive(Clone, Copy, Debug)]
pub struct HEdgeOut {
    /// The re-embedded operand (field words), capture field `HOp`.
    pub h_op: Region,
    /// The E4M3 codes of the operand (bytes).
    pub h_q: Region,
    /// Per-block operand fracs (u32).
    pub fb: Region,
    /// The 8 u32 words of the edge (tf, min fb, max fb, row L1 bits, max bits, implied, out frac, out bits).
    pub words: Region,
}

struct HEdgeOp {
    cfg: HEdgeCfg,
    h: Region,
    out: HEdgeOut,
    bmax: Region,
    glob: Region,
    words: Region,
    bexp: Region,
    bfac: Region,
    sums: Region,
    maxs: Region,
    sp: Region,
    scalars: Region,
    refusal: RefusalWords,
    s_cast: Site,
    s_bound: Site,
    s_frac: Site,
}

impl Op for HEdgeOp {
    fn name(&self) -> &'static str {
        "mlp.hedge"
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::HOp, 0), (Field::HQ, 0)]
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let c = &self.cfg;
        let err = |e: crate::gpu1to1::core::DevErr| RunErr::Refused(format!("mlp.hedge: {e:?}"));
        mlpk::set_stream(cx.stream.raw());
        let p2 = crate::gpu1to1::model::a8::pow2(c.analytic as i32)
            .ok_or_else(|| RunErr::Refused("mlp.hedge: analytic frac".into()))?;
        let sat = <crate::fp8::Fp8 as crate::dyadic::Dyadic>::max_dyadic();
        let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
        let nb = c.n.div_ceil(c.block);
        let rows = c.n.div_ceil(c.contract);
        let w = self.words.dev_ptr() as *mut u32; // [tf, min fb, max fb | row l1 bits, max bits, implied]
        let bw = unsafe { w.add(3) };
        let table = crate::gpu1to1::a8::with_cast_table::<crate::fp8::Fp8, _>(
            crate::gpu1to1::model::a8::QFmt::Fp8,
            |t| Ok(t.dev.ptr() as usize),
        )
        .map_err(err)?;
        // SAFETY: every region was carved by the plan with the sizes the kernels read.
        unsafe {
            mlpk::hinit(self.glob.dev_ptr() as *mut u64, w).map_err(err)?;
            mlpk::hscan(self.h.dev_ptr() as *const u64, c.n, p2, c.block, self.bmax.dev_ptr() as *mut u64, self.glob.dev_ptr() as *mut u64)
                .map_err(err)?;
            mlpk::fb(
                self.bmax.dev_ptr() as *const u64,
                nb,
                self.glob.dev_ptr() as *const u64,
                (sat.0, sat.1),
                self.out.fb.dev_ptr() as *mut u32,
                self.bexp.dev_ptr() as *mut i32,
                self.bfac.dev_ptr() as *mut u64,
                w,
            )
            .map_err(err)?;
            mlpk::castb(
                self.h.dev_ptr() as *const u64,
                c.n,
                p2,
                c.block,
                self.bexp.dev_ptr() as *const i32,
                self.bfac.dev_ptr() as *const u64,
                table as *const u64,
                self.out.h_q.dev_ptr(),
                self.out.h_op.dev_ptr() as *mut u64,
                self.refusal.slot(self.s_cast),
                ocp,
            )
            .map_err(err)?;
            mlpk::opedge(
                self.out.h_q.dev_ptr() as *const u8,
                c.n,
                self.out.fb.dev_ptr() as *const u32,
                c.block,
                w as *const u32,
                -crate::committed_cast_lean::K_MIN,
                c.contract,
                self.sums.dev_ptr() as *mut u64,
                self.maxs.dev_ptr() as *mut u64,
            )
            .map_err(err)?;
            mlpk::spread(self.sums.dev_ptr() as *const u64, self.maxs.dev_ptr() as *const u64, rows, self.sp.dev_ptr() as *mut u64)
                .map_err(err)?;
            mlpk::bound(
                self.sp.dev_ptr() as *const u64,
                c.down_bits,
                crate::scale::MANTISSA_BITS,
                bw,
                self.refusal.slot(self.s_bound),
            )
            .map_err(err)?;
            if let Some(want) = c.declared_h_op {
                mlpk::chk_eq(w as *const u32, 0, want, self.refusal.slot(self.s_frac)).map_err(err)?;
            }
            mlpk::pub32(w as *const u32, 6, (self.scalars.dev_ptr() as *mut u64).add(SC_H_OP_FRAC.0 as usize)).map_err(err)?;
        }
        Ok(())
    }
}

/// Plans the h edge: scratch from the arena, 3 refusal sites, the op list.
/// `scalars` is the layer's 64 word array; M words 0..6 are written.
pub fn plan_h_edge(
    a: &mut dyn Alloc,
    refusal: RefusalWords,
    scalars: Region,
    h: Region,
    cfg: HEdgeCfg,
) -> Result<(Vec<Box<dyn Op>>, HEdgeOut), RunErr> {
    let nb = cfg.n.div_ceil(cfg.block);
    let rows = cfg.n.div_ceil(cfg.contract);
    let sec = |a: &mut dyn Alloc, name, len, elem| a.alloc_secret(name, len, elem);
    let out_words = sec(a, "mlp.h_words", 8, Elem::U32)?;
    let out = HEdgeOut {
        words: out_words,
        h_op: sec(a, "mlp.h_op", cfg.n, Elem::Gl64)?,
        h_q: sec(a, "mlp.h_q", cfg.n, Elem::U8)?,
        fb: sec(a, "mlp.h_fb", nb, Elem::U32)?,
    };
    let op = HEdgeOp {
        cfg,
        h,
        out,
        bmax: sec(a, "mlp.h_bmax", nb, Elem::Gl64)?,
        glob: sec(a, "mlp.h_glob", 2, Elem::Gl64)?,
        words: out_words,
        bexp: sec(a, "mlp.h_bexp", nb, Elem::U32)?,
        bfac: sec(a, "mlp.h_bfac", nb, Elem::Gl64)?,
        sums: sec(a, "mlp.h_sums", 2 * rows, Elem::Gl64)?,
        maxs: sec(a, "mlp.h_maxs", 2 * rows, Elem::Gl64)?,
        sp: sec(a, "mlp.h_sp", 4, Elem::Gl64)?,
        scalars,
        refusal,
        s_cast: a.site(SITE_HEDGE_CAST)?,
        s_bound: a.site(SITE_BOUND)?,
        s_frac: a.site(SITE_FRAC_MISMATCH)?,
    };
    Ok((vec![Box::new(op)], out))
}

struct OutOp {
    n: usize,
    s_down: u32,
    declared_out: Option<u32>,
    out: Region,
    words: Region,
    red: Region,
    scalars: Region,
    refusal: RefusalWords,
    s_bits: Site,
    s_frac: Site,
}

impl Op for OutOp {
    fn name(&self) -> &'static str {
        "mlp.out_bits"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let err = |e: crate::gpu1to1::core::DevErr| RunErr::Refused(format!("mlp.out_bits: {e:?}"));
        mlpk::set_stream(cx.stream.raw());
        let w = self.words.dev_ptr() as *mut u32;
        // SAFETY: regions carved by the plan; `w` holds the 8 edge words.
        unsafe {
            mlpk::outred(self.out.dev_ptr() as *const u64, self.n, w, -crate::committed_cast_lean::K_MIN, self.s_down, self.red.dev_ptr() as *mut u64)
                .map_err(err)?;
            mlpk::outchk(self.red.dev_ptr() as *const u64, w.add(3) as *const u32, crate::scale::MANTISSA_BITS, w.add(7), self.refusal.slot(self.s_bits))
                .map_err(err)?;
            if let Some(want) = self.declared_out {
                mlpk::chk_eq(w.add(6) as *const u32, 0, want, self.refusal.slot(self.s_frac)).map_err(err)?;
            }
            mlpk::pub32(w.add(6) as *const u32, 2, (self.scalars.dev_ptr() as *mut u64).add(SC_OUT_FRAC.0 as usize)).map_err(err)?;
        }
        Ok(())
    }
}

/// M8: measured mantissa bits of `out` (the down GEMM result) against the wall-7 bound,
/// and the out frac against the declared one (F1, F2). Run after the h edge and the down GEMM.
pub fn plan_out_check(
    a: &mut dyn Alloc,
    refusal: RefusalWords,
    scalars: Region,
    edge: &HEdgeOut,
    out: Region,
    n: usize,
    s_down: u32,
    declared_out: Option<u32>,
) -> Result<Vec<Box<dyn Op>>, RunErr> {
    let red = a.alloc_secret("mlp.out_red", 2, Elem::Gl64)?;
    let op = OutOp {
        n,
        s_down,
        declared_out,
        out,
        words: edge.words,
        red,
        scalars,
        refusal,
        s_bits: a.site(SITE_OUT_BITS)?,
        s_frac: a.site(SITE_FRAC_MISMATCH_OUT)?,
    };
    Ok(vec![Box::new(op)])
}

/// Regions the normed edge produces.
#[derive(Clone, Copy, Debug)]
pub struct NormedOut {
    /// The re-embedded operand (field words), capture field `NormedOp`.
    pub op: Region,
    /// The E4M3 codes (bytes).
    pub q: Region,
}

struct NormedOp {
    n: usize,
    frac: u32,
    declared_op_frac: Option<u32>,
    normed: Region,
    out: NormedOut,
    red: Region,
    nw: Region,
    bexp: Region,
    bfac: Region,
    scalars: Region,
    refusal: RefusalWords,
    s_bits: Site,
    s_cast: Site,
    s_frac: Site,
}

impl Op for NormedOp {
    fn name(&self) -> &'static str {
        "mlp.normed_edge"
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::NormedOp, 0), (Field::NormedQ, 0)]
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let err = |e: crate::gpu1to1::core::DevErr| RunErr::Refused(format!("mlp.normed_edge: {e:?}"));
        mlpk::set_stream(cx.stream.raw());
        let p2 = crate::gpu1to1::model::a8::pow2(self.frac as i32).ok_or_else(|| RunErr::Refused("mlp.normed_edge: frac".into()))?;
        let sat = <crate::fp8::Fp8 as crate::dyadic::Dyadic>::max_dyadic();
        let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
        let nw = self.nw.dev_ptr() as *mut u32;
        let table = crate::gpu1to1::a8::with_cast_table::<crate::fp8::Fp8, _>(crate::gpu1to1::model::a8::QFmt::Fp8, |t| Ok(t.dev.ptr() as usize)).map_err(err)?;
        // SAFETY: regions carved by the plan; `nw` holds 3 u32 (hinit sets 3).
        unsafe {
            mlpk::hinit(self.red.dev_ptr() as *mut u64, nw).map_err(err)?;
            mlpk::redf_fixed(self.normed.dev_ptr() as *const u64, self.n, p2, self.red.dev_ptr() as *mut u64).map_err(err)?;
            mlpk::nprep(self.red.dev_ptr() as *const u64, (sat.0, sat.1), crate::scale::MANTISSA_BITS, self.bexp.dev_ptr() as *mut i32, self.bfac.dev_ptr() as *mut u64, nw, self.refusal.slot(self.s_bits)).map_err(err)?;
            mlpk::castb(
                self.normed.dev_ptr() as *const u64,
                self.n,
                p2,
                self.n,
                self.bexp.dev_ptr() as *const i32,
                self.bfac.dev_ptr() as *const u64,
                table as *const u64,
                self.out.q.dev_ptr(),
                self.out.op.dev_ptr() as *mut u64,
                self.refusal.slot(self.s_cast),
                ocp,
            )
            .map_err(err)?;
            if let Some(want) = self.declared_op_frac {
                mlpk::chk_eq(nw as *const u32, 0, want, self.refusal.slot(self.s_frac)).map_err(err)?;
            }
            mlpk::pub32(nw as *const u32, 2, (self.scalars.dev_ptr() as *mut u64).add(SC_N_OP_FRAC.0 as usize)).map_err(err)?;
        }
        Ok(())
    }
}

/// M4: the normed operand edge. `frac` is the normed frac (public, declared);
/// `declared_op_frac` is `Some` in F1 and F2.
pub fn plan_normed_edge(
    a: &mut dyn Alloc,
    refusal: RefusalWords,
    scalars: Region,
    normed: Region,
    n: usize,
    frac: u32,
    declared_op_frac: Option<u32>,
) -> Result<(Vec<Box<dyn Op>>, NormedOut), RunErr> {
    let out = NormedOut { op: a.alloc_secret("mlp.n_op", n, Elem::Gl64)?, q: a.alloc_secret("mlp.n_q", n, Elem::U8)? };
    let op = NormedOp {
        n,
        frac,
        declared_op_frac,
        normed,
        out,
        red: a.alloc_secret("mlp.n_red", 2, Elem::Gl64)?,
        nw: a.alloc_secret("mlp.n_words", 3, Elem::U32)?,
        bexp: a.alloc_secret("mlp.n_bexp", 1, Elem::U32)?,
        bfac: a.alloc_secret("mlp.n_bfac", 1, Elem::Gl64)?,
        scalars,
        refusal,
        s_bits: a.site(SITE_NORMED_BITS)?,
        s_cast: a.site(SITE_NORMED_CAST)?,
        s_frac: a.site(SITE_FRAC_MISMATCH_NORMED)?,
    };
    Ok((vec![Box::new(op)], out))
}
