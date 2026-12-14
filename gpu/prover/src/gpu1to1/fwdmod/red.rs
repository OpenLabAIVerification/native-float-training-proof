//! fwdm_red: device reductions of the MLP half (M4, M8, T3). One kernel gives the
//! max and the OR of the centred magnitudes at a frac; the host rules of
//! `scale::required_mantissa_bits`, `guard_budget` and `operand_frac` are
//! closed forms of these 2 words, so the host reads 16 bytes, not the buffer.

use crate::gpu1to1::a8::{cuda, fault, Stage};
use crate::gpu1to1::core::{DevErr, DevResult, B};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::model::a8 as model;

unsafe extern "C" {
    fn zkml_1to1_fwdm_red(v: *const u64, n: i64, p2: u64, glob: *mut u64, st: *mut std::ffi::c_void) -> i32;
}

/// Max and OR over the centred magnitudes of `x * 2^frac`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagWords {
    pub max: u64,
    pub or: u64,
}

/// The 2 device words, left on the device until `read`. `Class::Secret`.
pub struct RedOut(DevBuf<u64>);

/// Launches the reduction on the main stream; no sync, no download.
pub fn launch(x: &DevView<B>, frac: u32) -> DevResult<RedOut> {
    let n = x.len();
    if n == 0 {
        return Err(DevErr::Shape("fwdm: red shape"));
    }
    let p2 = model::pow2(i32::try_from(frac).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("fwdm: red frac"))?;
    let mut glob = DevBuf::<u64>::zeroed_on(2, Class::Secret, Stream::main())?;
    fault(Stage::Launch)?;
    // SAFETY: x holds n elements, glob 2 u64 (zeroed on the same stream).
    let rc = unsafe { zkml_1to1_fwdm_red(x.ptr(), n as i64, p2, glob.ptr_mut() as *mut u64, Stream::main().raw()) };
    cuda(rc, "fwdm: red kernel")?;
    Ok(RedOut(glob))
}

impl RedOut {
    /// Counted read of the 2 words (16 B).
    pub fn read(&self) -> DevResult<MagWords> {
        let w = self.0.download_on(Stream::main())?;
        if w.len() != 2 {
            return Err(DevErr::Shape("fwdm: red download"));
        }
        Ok(MagWords { max: w[0], or: w[1] })
    }
}

/// `scale::required_mantissa_bits` of the buffer.
pub fn mantissa_bits(w: &MagWords) -> u32 {
    64 - w.max.max(1).leading_zeros()
}

/// `(tight frac, declared bits)` as `scale::guard_budget` reads them; `None` for an
/// all-zero buffer (guard_budget answers frac 0).
pub fn tight(w: &MagWords, analytic: u32) -> Option<(u32, u32)> {
    if w.max == 0 {
        return None;
    }
    let need = 64 - w.max.leading_zeros();
    let drop = w.or.trailing_zeros().min(analytic);
    Some((analytic - drop, need - drop))
}

/// `scale::operand_frac::<Fp8>` of the widest magnitude.
pub fn op_frac(w: &MagWords) -> u32 {
    crate::scale::operand_frac::<crate::fp8::Fp8>(w.max)
}
