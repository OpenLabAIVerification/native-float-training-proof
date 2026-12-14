//! Region-form exact cast op (modules A and M): `x` (wide field words) cast to
//! E4M3 or bf16 codes at `target_frac`, plus the re-embedded field words.
//! Enqueue only: no allocation, no D2H, no sync. The 62-bit decode refusal is a
//! failing index + 1 in the site's refusal word.

use super::arena::{Alloc, Elem, Region};
use super::capture::Field;
use super::mlpk;
use super::refusal::{RefusalWords, Site};
use super::step::{Op, RunErr, StepCx};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastFmt {
    /// E4M3 on the active fp8 grid (OCP448 or Pierre480).
    Fp8,
    /// bf16 (flush below 2^-14, ties away).
    Bf16,
}

#[derive(Clone, Copy, Debug)]
pub struct CastOut {
    /// Codes: 1 byte per element (fp8) or 2 bytes little endian (bf16).
    pub codes: Region,
    /// The re-embedded field words (Gl64).
    pub recast: Region,
}

pub struct CastOp {
    name: &'static str,
    x: Region,
    fmt: CastFmt,
    wide_frac: u32,
    target_frac: u32,
    out: CastOut,
    bad: Region,
    refusal: RefusalWords,
    site: Site,
    /// The non-saturable bound site (spec T-5), at the 5 non-saturable kinds.
    nonsat: Option<Site>,
    field: Option<(Field, usize)>,
}

impl Op for CastOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        let err = |e: crate::gpu1to1::core::DevErr| RunErr::Refused(format!("{}: {e:?}", self.name));
        mlpk::set_stream(cx.stream.raw());
        let p2 = crate::gpu1to1::model::a8::pow2(self.wide_frac as i32).ok_or_else(|| RunErr::Refused(format!("{}: wide frac", self.name)))?;
        let fmt = match self.fmt {
            CastFmt::Bf16 => 1,
            CastFmt::Fp8 => crate::gpu1to1::model::a8::dev_fmt(crate::gpu1to1::model::a8::QFmt::Fp8, crate::fp8::grid()),
        };
        // SAFETY: regions carved by the plan with the sizes the kernel reads and writes.
        unsafe {
            mlpk::cast(
                self.x.dev_ptr() as *const u64,
                self.x.len,
                p2,
                -(self.target_frac as i32),
                fmt,
                self.out.codes.dev_ptr(),
                self.out.recast.dev_ptr() as *mut u64,
                self.bad.dev_ptr() as *mut u64,
                self.refusal.slot(self.site),
            )
        }
        .map_err(err)?;
        if let Some(ns) = self.nonsat {
            let sat = <crate::fp8::Fp8 as crate::dyadic::Dyadic>::max_dyadic();
            // SAFETY: `x` holds `len` words; the refusal slot is 1 u32.
            unsafe { mlpk::nonsat(self.x.dev_ptr() as *const u64, self.x.len, p2, sat.0, (sat.1 as u32) + self.target_frac, self.refusal.slot(ns)) }
                .map_err(err)?;
        }
        Ok(())
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        self.field.into_iter().collect()
    }
}

/// Plans one cast of `x` (Gl64 words): allocates `codes` and `recast`, registers the
/// refusal site `site_name`, and returns the op. `field` names the capture slot the
/// compare gate reads after the op (the re-embedded words). `nonsat_site` (fp8 only) adds
/// the T-5 check at that site: |w| > sat * 2^f refuses with failing index + 1 (the 5
/// non-saturable kinds at version 4: the refusal text names the kind).
#[allow(clippy::too_many_arguments)]
pub fn plan_cast(
    a: &mut dyn Alloc,
    name: &'static str,
    code_name: &'static str,
    recast_name: &'static str,
    site_name: &'static str,
    refusal: RefusalWords,
    x: Region,
    fmt: CastFmt,
    wide_frac: u32,
    target_frac: u32,
    nonsat_site: Option<&'static str>,
    field: Option<(Field, usize)>,
) -> Result<(Box<dyn Op>, CastOut), RunErr> {
    if x.elem != Elem::Gl64 {
        return Err(RunErr::Refused(format!("{name}: x must be Gl64 words")));
    }
    let width = match fmt {
        CastFmt::Fp8 => 1,
        CastFmt::Bf16 => 2,
    };
    let out = CastOut {
        codes: a.alloc_secret(code_name, width * x.len, Elem::U8)?,
        recast: a.alloc_secret(recast_name, x.len, Elem::Gl64)?,
    };
    let bad = a.alloc_secret(Box::leak(format!("{name}.bad").into_boxed_str()), 1, Elem::Gl64)?;
    let site = a.site(site_name)?;
    let nonsat = match nonsat_site {
        Some(n) if fmt == CastFmt::Fp8 => Some(a.site(n)?),
        Some(_) => return Err(RunErr::Refused(format!("{name}: the non-saturable bound is an fp8 check"))),
        None => None,
    };
    let op = CastOp { name, x, fmt, wide_frac, target_frac, out, bad, refusal, site, nonsat, field };
    Ok((Box::new(op), out))
}
