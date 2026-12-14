//! Module M, layer tail (F1 and F2: every frac is a declared public value).
//!
//! out_c = bf16(out) at the out cast fracs, x3 = x2 + out_c, the x3 budget
//! check, and the next layer input cast of x3. Enqueue only; refusals and
//! scalar words as in `mlp.rs`.

use super::arena::{Alloc, Elem, Region};
use super::capture::Field;
use super::mlpk;
use super::refusal::{RefusalWords, Site};
use super::scalars::ScalarId;
use super::step::{Op, RunErr, StepCx};

pub const SITE_OUTC_CAST: &str = "tail.out_c_cast";
pub const SITE_X3_BUDGET: &str = "tail.x3_budget";
pub const SITE_X3_FRAC: &str = "tail.x3_frac";
pub const SITE_X3_CAST: &str = "tail.x3_cast";
pub const SC_X3_FRAC: ScalarId = ScalarId::m(10);
pub const SC_X3_BITS: ScalarId = ScalarId::m(11);

/// Public inputs of the tail.
#[derive(Clone, Copy, Debug)]
pub struct TailCfg {
    /// Elements of x (`rows * d_model`).
    pub n: usize,
    /// `out_cast_fracs(out_frac, out_shift)`: wide frac and target frac of the out cast.
    pub out_wide: u32,
    pub out_target: u32,
    /// `scale::sum(x2_frac, out_c_frac)`, the MAX of the two exponents.
    pub x3_analytic: u32,
    /// `bf16_cast_committed(..)`: the declared frac is the analytic one.
    pub x3_committed: bool,
    /// The declared x3 frac (the ledger value).
    pub x3_declared: u32,
}

/// Regions the tail produces.
#[derive(Clone, Copy, Debug)]
pub struct TailOut {
    /// bf16 codes of out_c (2 bytes per element), and its field words.
    pub out_c_q: Region,
    pub out_c: Region,
    /// `x3_wide = x2 + out_c`, capture field `X3Wide`.
    pub x3: Region,
    /// bf16 codes of the next layer input and its field words.
    pub x3c_q: Region,
    pub x3c: Region,
}

struct TailOp {
    cfg: TailCfg,
    x2: Region,
    out: Region,
    t: TailOut,
    red: Region,
    words: Region,
    bad: Region,
    scalars: Region,
    refusal: RefusalWords,
    s_outc: Site,
    s_budget: Site,
    s_frac: Site,
    s_x3c: Site,
}

impl Op for TailOp {
    fn name(&self) -> &'static str {
        "tail"
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::OutC, 0), (Field::X3Wide, 0)]
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let c = &self.cfg;
        let err = |e: crate::gpu1to1::core::DevErr| RunErr::Refused(format!("tail: {e:?}"));
        mlpk::set_stream(cx.stream.raw());
        let pw = |f: u32| crate::gpu1to1::model::a8::pow2(f as i32).ok_or_else(|| RunErr::Refused("tail: frac".into()));
        let w = self.words.dev_ptr() as *mut u32;
        // SAFETY: regions carved by the plan with the sizes the kernels read.
        unsafe {
            // T1: out_c = bf16 cast of out at (wide, target)
            mlpk::cast(
                self.out.dev_ptr() as *const u64,
                c.n,
                pw(c.out_wide)?,
                -(c.out_target as i32),
                1,
                self.t.out_c_q.dev_ptr(),
                self.t.out_c.dev_ptr() as *mut u64,
                self.bad.dev_ptr() as *mut u64,
                self.refusal.slot(self.s_outc),
            )
            .map_err(err)?;
            // T2: x3 = x2 + out_c
            mlpk::add(self.x2.dev_ptr() as *const u64, self.t.out_c.dev_ptr() as *const u64, c.n, self.t.x3.dev_ptr() as *mut u64).map_err(err)?;
            // T3: budget and frac of x3 at the analytic frac
            mlpk::hinit(self.red.dev_ptr() as *mut u64, w.add(2)).map_err(err)?;
            mlpk::redf_fixed(self.t.x3.dev_ptr() as *const u64, c.n, pw(c.x3_analytic)?, self.red.dev_ptr() as *mut u64).map_err(err)?;
            mlpk::x3chk(
                self.red.dev_ptr() as *const u64,
                c.x3_analytic,
                c.x3_committed,
                c.x3_declared,
                crate::scale::MANTISSA_BITS,
                w,
                self.refusal.slot(self.s_budget),
                self.refusal.slot(self.s_frac),
            )
            .map_err(err)?;
            // T4: next layer input = bf16 cast of x3 at its (declared) frac
            mlpk::cast(
                self.t.x3.dev_ptr() as *const u64,
                c.n,
                pw(c.x3_declared)?,
                -(c.x3_declared as i32),
                1,
                self.t.x3c_q.dev_ptr(),
                self.t.x3c.dev_ptr() as *mut u64,
                self.bad.dev_ptr() as *mut u64,
                self.refusal.slot(self.s_x3c),
            )
            .map_err(err)?;
            mlpk::pub32(w as *const u32, 2, (self.scalars.dev_ptr() as *mut u64).add(SC_X3_FRAC.0 as usize)).map_err(err)?;
        }
        Ok(())
    }
}

/// Plans the tail over `x2` (A's output, field words) and `out` (the down GEMM result).
pub fn plan_tail(
    a: &mut dyn Alloc,
    refusal: RefusalWords,
    scalars: Region,
    x2: Region,
    out: Region,
    cfg: TailCfg,
) -> Result<(Vec<Box<dyn Op>>, TailOut), RunErr> {
    let n = cfg.n;
    let t = TailOut {
        out_c_q: a.alloc_secret("tail.out_c_q", n, Elem::U16)?,
        out_c: a.alloc_secret("tail.out_c", n, Elem::Gl64)?,
        x3: a.alloc_secret("tail.x3", n, Elem::Gl64)?,
        x3c_q: a.alloc_secret("tail.x3c_q", n, Elem::U16)?,
        x3c: a.alloc_secret("tail.x3c", n, Elem::Gl64)?,
    };
    let op = TailOp {
        cfg,
        x2,
        out,
        t,
        red: a.alloc_secret("tail.red", 2, Elem::Gl64)?,
        words: a.alloc_secret("tail.words", 4, Elem::U32)?,
        bad: a.alloc_secret("tail.bad", 1, Elem::Gl64)?,
        scalars,
        refusal,
        s_outc: a.site(SITE_OUTC_CAST)?,
        s_budget: a.site(SITE_X3_BUDGET)?,
        s_frac: a.site(SITE_X3_FRAC)?,
        s_x3c: a.site(SITE_X3_CAST)?,
    };
    Ok((vec![Box::new(op)], t))
}
