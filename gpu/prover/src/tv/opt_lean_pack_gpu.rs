//! Stage C.2 lean optimizer record: GPU FFI wrapper of `cuda/tv/opt_lean_pack.cu`
//! (chunk pack, chunk-16 gain tie, RG lookup leaves, degree-2 gate check).
//! Author: Deepak Buddha.
//!
//! One chunk of `n <= 2^19` parameters lives on device in SoA form: 402 cell
//! columns (404 with the chunk-16 gain tie), 10 bridge columns and 194 `u32`
//! lookup leaves (195 with the tie), checked by 391 gates (393). CPU twins:
//! `zkml_reduction::tv::opt_lean_ref` (record) and `opt_lean_gates` (circuit).
//!
//! Security and privacy invariants at this boundary:
//! - Device first (L-072): no host fallback; no witness word leaves the device.
//! - R-SC1, R-SC2: sizes, strides and grids come from the public
//!   [`OptLeanGeom`] only; the one host branch on a secret-derived value is the
//!   abort on a nonzero refusal count.
//! - R-SC3: every state word, cell, bridge, leaf, clip and scale buffer, and
//!   the row diagnostics, must be secret (`A17DevBuf::is_secret`), so it has
//!   no host read path in a record build. Any stage error and every drop of a
//!   chunk drain stream 0 and scrub it with `zkml_tv_opt_lean_scrub_dev`, then
//!   each `A17DevBuf` zeroes itself on free; a repack poisons the old leaves.
//!   A failed scrub bumps the sticky [`scrub_failures`] counter. The decay
//!   mask is public.
//! - Fail closed: each stage resets the chunk's [`OptLeanStatus`], poisons its
//!   outputs with non-canonical words, and refuses any nonzero count. Cell,
//!   bridge and leaf pointers exist only after the stage that writes them.
//! - R-SC5 (constant flow) is a property of the sealed kernels (SASS taint).

#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
#[cfg(feature = "cuda_kernels")]
use std::os::raw::{c_int, c_longlong, c_ulonglong};
#[cfg(feature = "cuda_kernels")]
use std::ptr::{null, null_mut};
#[cfg(feature = "cuda_kernels")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "cuda_kernels")]
use crate::tv::scale_a17_gpu::{A17DevBuf, A17DevWord};
use zkml_reduction::tv::opt_lean_gates::{self as og, TvOptLeanPubs};

/// Record cells, lookup leaves, gates and bridge words of `opt_lean_pack.cu`.
pub const OL_NCELLS: usize = 402;
pub const OL_NCELLS_G: usize = 404;
pub const OL_NLOOKS: usize = 194;
pub const OL_NLOOKS_G: usize = 195;
pub const OL_NGATES: usize = 391;
pub const OL_NGATES_G: usize = 393;
pub const OL_NBRIDGE: usize = 10;
/// Largest chunk (`MAX_N`), largest stride (`MAX_STRIDE`) and tile shift.
pub const OL_MAX_N: usize = 1 << 19;
pub const OL_MAX_STRIDE: u64 = 1 << 40;
pub const OL_MAX_TILE_SHIFT: u32 = 31;
/// The A11 field link, the last record gate (held off the gain rows).
pub const OL_GATE_A11_FIELD: u32 = 390;
/// `row_first` of a passing row and a leaf off its table.
pub const OL_NONE: u32 = u32::MAX;
// Row flags of the check (`RF_*`) and pack reason bits (`OR_*`).
pub const OL_RF_GATE: u32 = 1;
pub const OL_RF_SHAPE: u32 = 2;
pub const OL_RF_DOMAIN: u32 = 4;
pub const OL_OR_DOMAIN: u32 = 1;
pub const OL_OR_NANINF: u32 = 2;
pub const OL_OR_OVERFLOW: u32 = 4;
pub const OL_OR_WITNESS: u32 = 8;
/// A B.3 cast-in leg off `|N| < 2^62` (or not a canonical field word).
pub const OL_OR_CAST: u32 = 16;
/// Cells, lookup leaves, gates and bridge words of the B.3 dense record and
/// of the B.3 tied-embedding record ([`og::BR_G_SCAT`] after the 10 of T7).
pub const OL_B3D_NCELLS: usize = 461;
pub const OL_B3D_NLOOKS: usize = 220;
pub const OL_B3D_NGATES: usize = 437;
pub const OL_B3E_NCELLS: usize = 529;
pub const OL_B3E_NLOOKS: usize = 251;
pub const OL_B3E_NGATES: usize = 497;
pub const OL_B3E_NBRIDGE: usize = 11;
/// `u32` heap words per B.3 row: nodes `[0, 2n)`, then 2 scratch words.
pub const OL_B3_NODE_WORDS: usize = 4;

const _: () = assert!(OL_NCELLS == og::N_CELLS && OL_NCELLS_G == og::N_CELLS + og::N_GAIN_CELLS);
const _: () = assert!(
    OL_B3D_NCELLS == og::N_CELLS_B3_DENSE && OL_B3D_NLOOKS == og::N_LOOKUPS_B3_DENSE && OL_B3D_NGATES == og::N_GATES_B3_DENSE
);
const _: () = assert!(
    OL_B3E_NCELLS == og::N_CELLS_B3_EMBED && OL_B3E_NLOOKS == og::N_LOOKUPS_B3_EMBED && OL_B3E_NGATES == og::N_GATES_B3_EMBED
);
const _: () = assert!(OL_B3E_NBRIDGE == og::OptForm::B3Embed.n_bridge() && og::BR_G_SCAT == OL_NBRIDGE);
const _: () = assert!(og::OptForm::B3Dense.n_bridge() == OL_NBRIDGE);
const _: () = assert!(OL_NLOOKS == og::N_LOOKUPS && OL_NLOOKS_G == OL_NLOOKS + 1);
const _: () = assert!(OL_NGATES == og::N_GATES && OL_NGATES_G == OL_NGATES + 2);
const _: () = assert!(OL_NBRIDGE == og::N_BRIDGE && OL_GATE_A11_FIELD as usize == OL_NGATES - 1);
const _: () = assert!(og::BR_W_NEXT == 4 && og::BR_W8_FIELD == OL_NBRIDGE - 1);

/// Refusal prefixes of the wrapper.
pub const NAME_OL_GPU: &str = "OL_GPU";
pub const NAME_OL_REFUSED: &str = "OL_GPU_REFUSED";
pub const NAME_OL_SHAPE: &str = "OL_GPU_SHAPE";
pub const NAME_OL_HYPER: &str = "OL_GPU_HYPER";
pub const NAME_OL_SECRET: &str = "OL_GPU_SECRET";
pub const NAME_OL_STAGE: &str = "OL_GPU_STAGE";
pub const NAME_OL_SCRUB: &str = "OL_GPU_SCRUB";

/// The 8 public C-D4 hyper words of 1 step, laid out as `struct TvOptLeanHyper`
/// and passed by value. Built only through the lean-domain check.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TvOptLeanHyper {
    wdfac: u32,
    b1: u32,
    omb1: u32,
    b2: u32,
    omb2: u32,
    bc2s: u32,
    eps: u32,
    negstep: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<TvOptLeanHyper>() == 32 && align_of::<TvOptLeanHyper>() == 4);
    assert!(offset_of!(TvOptLeanHyper, wdfac) == 0 && offset_of!(TvOptLeanHyper, b1) == 4);
    assert!(offset_of!(TvOptLeanHyper, omb1) == 8 && offset_of!(TvOptLeanHyper, b2) == 12);
    assert!(offset_of!(TvOptLeanHyper, omb2) == 16 && offset_of!(TvOptLeanHyper, bc2s) == 20);
    assert!(offset_of!(TvOptLeanHyper, eps) == 24 && offset_of!(TvOptLeanHyper, negstep) == 28);
};

impl TvOptLeanHyper {
    /// The words of `p` after `opt_lean_gates::validate_pubs` and `wdfac > 0`.
    pub fn from_pubs(p: &TvOptLeanPubs) -> Result<Self, String> {
        og::validate_pubs(p).map_err(|why| format!("{NAME_OL_HYPER}: {why}"))?;
        if p.wdfac >> 31 != 0 || p.wdfac & 0x7FFF_FFFF == 0 {
            return Err(format!("{NAME_OL_HYPER}: wdfac {:#010x} must be > 0", p.wdfac));
        }
        let TvOptLeanPubs { wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep } = *p;
        Ok(Self { wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep })
    }

    /// From the hyper words of `tv_adam_hyper_kernel` (the first 8, in order).
    pub fn from_device_words(w: &[u32]) -> Result<Self, String> {
        let p = TvOptLeanPubs::from_device_words(w)
            .ok_or_else(|| format!("{NAME_OL_HYPER}: {} hyper words, want at least 8", w.len()))?;
        Self::from_pubs(&p)
    }

    pub fn pubs(&self) -> TvOptLeanPubs {
        let Self { wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep } = *self;
        TvOptLeanPubs { wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep }
    }

    pub fn words(&self) -> [u32; 8] {
        [self.wdfac, self.b1, self.omb1, self.b2, self.omb2, self.bc2s, self.eps, self.negstep]
    }
}

/// `mont` of the FFI: 0 canonical cells, 1 arkworks Montgomery (`x 2^64`).
pub fn mont_flag(mont: i32) -> Result<i32, String> {
    if mont != 0 && mont != 1 {
        return Err(format!("{NAME_OL_SHAPE}: mont must be 0 or 1 (got {mont})"));
    }
    Ok(mont)
}

fn soa_words(ncols: usize, stride: u64, n: usize, width: usize) -> Option<usize> {
    let w = ((ncols as u64) - 1).checked_mul(stride)?.checked_add(n as u64)?;
    let w = usize::try_from(w).ok()?;
    w.checked_mul(width)?;
    Some(w)
}

/// The public shape of 1 chunk: `n` rows, SoA strides of the cells, the
/// bridge and the leaves, the `s_T` tile shift and the gain rows `[lo, hi)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptLeanGeom {
    n: usize,
    stride: u64,
    bstride: u64,
    lstride: u64,
    tile_shift: u32,
    gain: Option<(u64, u64)>,
    cols_words: usize,
    bridge_words: usize,
    leaves_words: usize,
}

impl OptLeanGeom {
    /// Refuses what the FFI refuses with -2: `n` outside `[1, 2^19]`, a stride
    /// below `n` or above `2^40`, `tile_shift > 31`, gain rows off `lo < hi <= n`.
    pub fn new(n: usize, stride: u64, bstride: u64, lstride: u64, tile_shift: u32, gain: Option<(u64, u64)>) -> Result<Self, String> {
        if n == 0 || n > OL_MAX_N {
            return Err(format!("{NAME_OL_SHAPE}: n must be in [1, {OL_MAX_N}] (got {n})"));
        }
        for (what, s) in [("stride", stride), ("bstride", bstride), ("lstride", lstride)] {
            if s < n as u64 || s > OL_MAX_STRIDE {
                return Err(format!("{NAME_OL_SHAPE}: {what} {s} must be in [n = {n}, 2^40]"));
            }
        }
        if tile_shift > OL_MAX_TILE_SHIFT {
            return Err(format!("{NAME_OL_SHAPE}: tile_shift {tile_shift} > {OL_MAX_TILE_SHIFT}"));
        }
        if let Some((lo, hi)) = gain {
            if !(lo < hi && hi <= n as u64) {
                return Err(format!("{NAME_OL_SHAPE}: gain rows [{lo}, {hi}) must satisfy lo < hi <= n = {n}"));
            }
        }
        let (nc, nl) = if gain.is_some() { (OL_NCELLS_G, OL_NLOOKS_G) } else { (OL_NCELLS, OL_NLOOKS) };
        let words = |ncols, s, width| soa_words(ncols, s, n, width).ok_or_else(|| format!("{NAME_OL_SHAPE}: SoA size overflow"));
        let cols_words = words(nc, stride, 8)?;
        let bridge_words = words(OL_NBRIDGE, bstride, 8)?;
        let leaves_words = words(nl, lstride, 4)?;
        Ok(Self { n, stride, bstride, lstride, tile_shift, gain, cols_words, bridge_words, leaves_words })
    }

    /// Every stride equal to `n`.
    pub fn dense(n: usize, tile_shift: u32, gain: Option<(u64, u64)>) -> Result<Self, String> {
        let s = n as u64;
        Self::new(n, s, s, s, tile_shift, gain)
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn stride(&self) -> u64 {
        self.stride
    }

    pub fn bstride(&self) -> u64 {
        self.bstride
    }

    pub fn lstride(&self) -> u64 {
        self.lstride
    }

    pub fn tile_shift(&self) -> u32 {
        self.tile_shift
    }

    pub fn gain(&self) -> Option<(u64, u64)> {
        self.gain
    }

    pub fn gain_on(&self) -> bool {
        self.gain.is_some()
    }

    pub fn ncells(&self) -> usize {
        if self.gain_on() { OL_NCELLS_G } else { OL_NCELLS }
    }

    pub fn nlooks(&self) -> usize {
        if self.gain_on() { OL_NLOOKS_G } else { OL_NLOOKS }
    }

    pub fn ngates(&self) -> usize {
        if self.gain_on() { OL_NGATES_G } else { OL_NGATES }
    }

    /// `s_T` tiles the chunk reads: `((n - 1) >> tile_shift) + 1`.
    pub fn n_tiles(&self) -> usize {
        ((self.n - 1) >> self.tile_shift) + 1
    }

    /// `u64` words of the cell span `(ncells - 1) stride + n`.
    pub fn cols_words(&self) -> usize {
        self.cols_words
    }

    pub fn bridge_words(&self) -> usize {
        self.bridge_words
    }

    /// `u32` words of the leaf span.
    pub fn leaves_words(&self) -> usize {
        self.leaves_words
    }
}

/// Length and secrecy of 1 device buffer, for [`validate_inputs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptLeanBufDesc {
    pub len: usize,
    pub secret: bool,
}

/// The input buffers of 1 chunk: row `i` reads word `off + i` of `w m v g`
/// and of `dmask` (`None`: every row decays), tile `t` reads `tiles_off + t`,
/// and the clip `c` is word 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptLeanInputDesc {
    pub w: OptLeanBufDesc,
    pub m: OptLeanBufDesc,
    pub v: OptLeanBufDesc,
    pub g: OptLeanBufDesc,
    pub dmask: Option<OptLeanBufDesc>,
    pub off: usize,
    pub c: OptLeanBufDesc,
    pub tiles: OptLeanBufDesc,
    pub tiles_off: usize,
}

fn need_secret(site: &str, what: &str, secret: bool) -> Result<(), String> {
    if !secret {
        return Err(format!("{NAME_OL_SECRET}::{site}: {what} must be a secret buffer"));
    }
    Ok(())
}

fn span_ok(site: &str, what: &str, len: usize, off: usize, need: usize) -> Result<(), String> {
    let end = off.checked_add(need).ok_or_else(|| format!("{NAME_OL_SHAPE}::{site}: {what} span overflow"))?;
    if need == 0 || end > len {
        return Err(format!("{NAME_OL_SHAPE}::{site}: {what} needs [{off}, {end}) of {len} words"));
    }
    Ok(())
}

/// Secrecy and bounds of every input against `geom`; a gain chunk needs a dmask.
pub fn validate_inputs(site: &str, geom: &OptLeanGeom, d: &OptLeanInputDesc) -> Result<(), String> {
    let n = geom.n();
    for (what, b) in [("w", d.w), ("m", d.m), ("v", d.v), ("g", d.g)] {
        need_secret(site, what, b.secret)?;
        span_ok(site, what, b.len, d.off, n)?;
    }
    match d.dmask {
        Some(b) => span_ok(site, "dmask", b.len, d.off, n)?,
        None if geom.gain_on() => {
            return Err(format!("{NAME_OL_SHAPE}::{site}: the gain tie needs a dmask (a null dmask decays every row)"));
        }
        None => {}
    }
    need_secret(site, "c", d.c.secret)?;
    span_ok(site, "c", d.c.len, 0, 1)?;
    need_secret(site, "tiles", d.tiles.secret)?;
    span_ok(site, "tiles", d.tiles.len, d.tiles_off, geom.n_tiles())
}

/// The public shape of 1 B.3 chunk of 1 form: `n = 2^k` rows in the heap
/// order of `opt_lean_ref::pack_b3_chunk`, SoA strides and the tile shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptLeanB3Geom {
    form: og::OptForm,
    n: usize,
    stride: u64,
    bstride: u64,
    lstride: u64,
    tile_shift: u32,
    cols_words: usize,
    bridge_words: usize,
    leaves_words: usize,
}

impl OptLeanB3Geom {
    /// Refuses what the B.3 FFI refuses with -2: the T7 form, `n` not a power
    /// of 2 in `[2, 2^19]`, a stride below `n` or above `2^40`, `tile_shift > 31`.
    pub fn new(form: og::OptForm, n: usize, stride: u64, bstride: u64, lstride: u64, tile_shift: u32) -> Result<Self, String> {
        if form == og::OptForm::T7 {
            return Err(format!("{NAME_OL_SHAPE}: a B.3 chunk needs form B3Dense or B3Embed (got T7)"));
        }
        if n < 2 || n > OL_MAX_N || !n.is_power_of_two() {
            return Err(format!("{NAME_OL_SHAPE}: a B.3 chunk is 2^k rows in [2, {OL_MAX_N}] (got {n})"));
        }
        for (what, s) in [("stride", stride), ("bstride", bstride), ("lstride", lstride)] {
            if s < n as u64 || s > OL_MAX_STRIDE {
                return Err(format!("{NAME_OL_SHAPE}: {what} {s} must be in [n = {n}, 2^40]"));
            }
        }
        if tile_shift > OL_MAX_TILE_SHIFT {
            return Err(format!("{NAME_OL_SHAPE}: tile_shift {tile_shift} > {OL_MAX_TILE_SHIFT}"));
        }
        let words = |ncols, s, width| soa_words(ncols, s, n, width).ok_or_else(|| format!("{NAME_OL_SHAPE}: SoA size overflow"));
        let cols_words = words(form.n_cells(), stride, 8)?;
        let bridge_words = words(form.n_bridge(), bstride, 8)?;
        let leaves_words = words(form.n_lookups(), lstride, 4)?;
        Ok(Self { form, n, stride, bstride, lstride, tile_shift, cols_words, bridge_words, leaves_words })
    }

    /// Every stride equal to `n`.
    pub fn dense(form: og::OptForm, n: usize, tile_shift: u32) -> Result<Self, String> {
        let s = n as u64;
        Self::new(form, n, s, s, s, tile_shift)
    }

    pub fn form(&self) -> og::OptForm {
        self.form
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> u32 {
        self.n.trailing_zeros()
    }

    pub fn stride(&self) -> u64 {
        self.stride
    }

    pub fn bstride(&self) -> u64 {
        self.bstride
    }

    pub fn lstride(&self) -> u64 {
        self.lstride
    }

    pub fn tile_shift(&self) -> u32 {
        self.tile_shift
    }

    pub fn embed(&self) -> bool {
        self.form == og::OptForm::B3Embed
    }

    pub fn ncells(&self) -> usize {
        self.form.n_cells()
    }

    pub fn nlooks(&self) -> usize {
        self.form.n_lookups()
    }

    pub fn ngates(&self) -> usize {
        self.form.n_gates()
    }

    pub fn nbridge(&self) -> usize {
        self.form.n_bridge()
    }

    /// `s_T` tiles the chunk reads: `((n - 1) >> tile_shift) + 1`.
    pub fn n_tiles(&self) -> usize {
        ((self.n - 1) >> self.tile_shift) + 1
    }

    pub fn cols_words(&self) -> usize {
        self.cols_words
    }

    pub fn bridge_words(&self) -> usize {
        self.bridge_words
    }

    pub fn leaves_words(&self) -> usize {
        self.leaves_words
    }

    /// `u32` words of the heap buffer (`4 n`).
    pub fn node_words(&self) -> usize {
        OL_B3_NODE_WORDS * self.n
    }

    /// The `form` word of the B.3 FFI: 1 dense, 2 tied embedding.
    pub fn form_code(&self) -> i32 {
        if self.embed() { 2 } else { 1 }
    }
}

/// The input buffers of 1 B.3 chunk: row `i` reads word `off + i` of `w m v`,
/// of the integer leg `gn` (canonical field word `N`) and its exponent `geg`,
/// of the scatter leg `scat` (the tied embedding only) and of `dmask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptLeanB3InputDesc {
    pub w: OptLeanBufDesc,
    pub m: OptLeanBufDesc,
    pub v: OptLeanBufDesc,
    pub gn: OptLeanBufDesc,
    pub geg: OptLeanBufDesc,
    pub scat: Option<(OptLeanBufDesc, OptLeanBufDesc)>,
    pub dmask: Option<OptLeanBufDesc>,
    pub off: usize,
    pub c: OptLeanBufDesc,
    pub tiles: OptLeanBufDesc,
    pub tiles_off: usize,
}

/// Secrecy and bounds of every B.3 input; the scatter leg iff the embedding.
pub fn validate_b3_inputs(site: &str, geom: &OptLeanB3Geom, d: &OptLeanB3InputDesc) -> Result<(), String> {
    let n = geom.n();
    match (geom.embed(), d.scat.is_some()) {
        (true, false) => return Err(format!("{NAME_OL_SHAPE}::{site}: the tied embedding needs the scatter leg")),
        (false, true) => return Err(format!("{NAME_OL_SHAPE}::{site}: a dense chunk takes no scatter leg")),
        _ => {}
    }
    let mut legs = vec![("w", d.w), ("m", d.m), ("v", d.v), ("gn", d.gn), ("geg", d.geg)];
    if let Some((gns, gegs)) = d.scat {
        legs.extend([("gns", gns), ("gegs", gegs)]);
    }
    for (what, b) in legs {
        need_secret(site, what, b.secret)?;
        span_ok(site, what, b.len, d.off, n)?;
    }
    if let Some(b) = d.dmask {
        span_ok(site, "dmask", b.len, d.off, n)?;
    }
    need_secret(site, "c", d.c.secret)?;
    span_ok(site, "c", d.c.len, 0, 1)?;
    need_secret(site, "tiles", d.tiles.secret)?;
    span_ok(site, "tiles", d.tiles.len, d.tiles_off, geom.n_tiles())
}

/// The state of a chunk after a successful pack.
#[cfg(any(test, feature = "cuda_kernels"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Packed {
    mont: i32,
    hyper: TvOptLeanHyper,
    tied: bool,
    leaves: bool,
    checked: bool,
}

#[cfg(any(test, feature = "cuda_kernels"))]
fn need_kind(site: &str, geom: &OptLeanGeom, gain: bool) -> Result<(), String> {
    if geom.gain_on() != gain {
        let (on, entry) = if geom.gain_on() { ("on", "the _gain_ entry") } else { ("off", "the plain entry") };
        return Err(format!("{NAME_OL_STAGE}::{site}: the chunk has the gain tie {on}; use {entry}"));
    }
    Ok(())
}

#[cfg(any(test, feature = "cuda_kernels"))]
fn need_packed(site: &str, geom: &OptLeanGeom, st: Option<Packed>, gain: bool) -> Result<Packed, String> {
    need_kind(site, geom, gain)?;
    let p = st.ok_or_else(|| format!("{NAME_OL_STAGE}::{site}: the chunk is not packed"))?;
    if gain && !p.tied {
        return Err(format!("{NAME_OL_STAGE}::{site}: the gain tie has not run"));
    }
    Ok(p)
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_opt_lean_pack_dev(
        d_w: *const u32,
        d_m: *const u32,
        d_v: *const u32,
        d_g: *const u32,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_cols: *mut u64,
        stride: u64,
        d_bridge: *mut u64,
        bstride: u64,
        d_n_bad: *mut c_ulonglong,
        d_or_bad: *mut u32,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_gain_dev(
        d_cols: *mut u64,
        stride: u64,
        d_bridge: *mut u64,
        bstride: u64,
        d_dmask: *const u8,
        d_leaves: *mut u32,
        lstride: u64,
        gain_lo: u64,
        gain_hi: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_lookups_gain_dev(
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_leaves: *mut u32,
        lstride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        gain_lo: u64,
        gain_hi: u64,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_lookups_dev(
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_leaves: *mut u32,
        lstride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_check_gain_dev(
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_n_bad: *mut c_ulonglong,
        d_row_first: *mut u32,
        d_row_flags: *mut u32,
        n: c_longlong,
        mont: c_int,
        gain_lo: u64,
        gain_hi: u64,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_check_dev(
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_n_bad: *mut c_ulonglong,
        d_row_first: *mut u32,
        d_row_flags: *mut u32,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_reset_dev(d_n_bad: *mut c_ulonglong, d_or_bad: *mut u32, stream: *mut c_void) -> c_int;

    fn zkml_tv_opt_lean_scrub_dev(d_buf: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;

    fn zkml_tv_opt_lean_pack_b3_dev(
        form: c_int,
        d_w: *const u32,
        d_m: *const u32,
        d_v: *const u32,
        d_gn: *const u64,
        d_geg: *const c_int,
        d_gns: *const u64,
        d_gegs: *const c_int,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_cols: *mut u64,
        stride: u64,
        d_bridge: *mut u64,
        bstride: u64,
        d_node: *mut u32,
        d_n_bad: *mut c_ulonglong,
        d_or_bad: *mut u32,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_b3_root_dev(d_node: *const u32, d_root: *mut u32, stream: *mut c_void) -> c_int;

    fn zkml_tv_opt_lean_lookups_b3_dev(
        form: c_int,
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_leaves: *mut u32,
        lstride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_opt_lean_check_b3_dev(
        form: c_int,
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        hyper: TvOptLeanHyper,
        d_n_bad: *mut c_ulonglong,
        d_row_first: *mut u32,
        d_row_flags: *mut u32,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

// Compile-time ABI: each binding has exactly the C parameter list above.
#[cfg(feature = "cuda_kernels")]
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<c_int>() == 4 && size_of::<c_longlong>() == 8 && size_of::<c_ulonglong>() == 8);
    assert!(size_of::<usize>() == 8 && size_of::<*mut c_void>() == 8);
    type Pack = unsafe extern "C" fn(
        *const u32, *const u32, *const u32, *const u32, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper,
        *mut u64, u64, *mut u64, u64, *mut c_ulonglong, *mut u32, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type Gain = unsafe extern "C" fn(
        *mut u64, u64, *mut u64, u64, *const u8, *mut u32, u64, u64, u64, *mut c_ulonglong, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type LooksGain = unsafe extern "C" fn(
        *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper, *mut u32, u64,
        *mut c_ulonglong, c_longlong, c_int, u64, u64, *mut c_void,
    ) -> c_int;
    type Looks = unsafe extern "C" fn(
        *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper, *mut u32, u64,
        *mut c_ulonglong, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type ChkGain = unsafe extern "C" fn(
        *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper, *mut c_ulonglong,
        *mut u32, *mut u32, c_longlong, c_int, u64, u64, *mut c_void,
    ) -> c_int;
    type Chk = unsafe extern "C" fn(
        *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper, *mut c_ulonglong,
        *mut u32, *mut u32, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    let _: Pack = zkml_tv_opt_lean_pack_dev;
    let _: Gain = zkml_tv_opt_lean_gain_dev;
    let _: LooksGain = zkml_tv_opt_lean_lookups_gain_dev;
    let _: Looks = zkml_tv_opt_lean_lookups_dev;
    let _: ChkGain = zkml_tv_opt_lean_check_gain_dev;
    let _: Chk = zkml_tv_opt_lean_check_dev;
    let _: unsafe extern "C" fn(*mut c_ulonglong, *mut u32, *mut c_void) -> c_int = zkml_tv_opt_lean_reset_dev;
    let _: unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> c_int = zkml_tv_opt_lean_scrub_dev;
    type PackB3 = unsafe extern "C" fn(
        c_int, *const u32, *const u32, *const u32, *const u64, *const c_int, *const u64, *const c_int, *const u8,
        *const u32, *const c_int, u32, TvOptLeanHyper, *mut u64, u64, *mut u64, u64, *mut u32, *mut c_ulonglong,
        *mut u32, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type LooksB3 = unsafe extern "C" fn(
        c_int, *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper, *mut u32,
        u64, *mut c_ulonglong, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type ChkB3 = unsafe extern "C" fn(
        c_int, *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int, u32, TvOptLeanHyper,
        *mut c_ulonglong, *mut u32, *mut u32, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    let _: PackB3 = zkml_tv_opt_lean_pack_b3_dev;
    let _: unsafe extern "C" fn(*const u32, *mut u32, *mut c_void) -> c_int = zkml_tv_opt_lean_b3_root_dev;
    let _: LooksB3 = zkml_tv_opt_lean_lookups_b3_dev;
    let _: ChkB3 = zkml_tv_opt_lean_check_b3_dev;
};

/// Failed R-SC3 scrubs of chunk buffers (sticky, process-wide).
#[cfg(feature = "cuda_kernels")]
static OL_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Failed R-SC3 scrubs (sticky, process-wide): chunk scrubs, including those
/// on drop, plus secret `A17DevBuf` frees (`scale_a17_gpu::scrub_failures`).
#[cfg(feature = "cuda_kernels")]
pub fn scrub_failures() -> u64 {
    chunk_scrub_failures().saturating_add(crate::tv::scale_a17_gpu::scrub_failures())
}

/// Failed chunk scrubs alone (`zkml_tv_opt_lean_scrub_dev`, sticky).
#[cfg(feature = "cuda_kernels")]
pub fn chunk_scrub_failures() -> u64 {
    OL_SCRUB_FAILURES.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda_kernels")]
fn sync_stream0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes legacy stream 0 with no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{NAME_OL_GPU}::{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn rc_err(site: &str, entry: &str, rc: c_int) -> String {
    let why = match rc {
        -1 => "null pointer",
        -2 => "shape, mode or overlapping buffers",
        -3 => "hyper words outside the lean domain",
        _ => "CUDA error",
    };
    format!("{NAME_OL_GPU}::{site}: {entry} failed (rc={rc}: {why})")
}

#[cfg(feature = "cuda_kernels")]
fn desc<T: A17DevWord>(b: &A17DevBuf<T>) -> OptLeanBufDesc {
    OptLeanBufDesc { len: b.len(), secret: b.is_secret() }
}

/// The refusal count and pack reason bits of 1 stage.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanStatus {
    d_n_bad: A17DevBuf<u64>,
    d_or_bad: A17DevBuf<u32>,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanStatus {
    pub fn new() -> Result<Self, String> {
        let mut s = Self { d_n_bad: A17DevBuf::alloc(1, false)?, d_or_bad: A17DevBuf::alloc(1, false)? };
        s.reset()?;
        Ok(s)
    }

    /// Zero both words (the launchers only add); returns a pending error first.
    pub fn reset(&mut self) -> Result<(), String> {
        let (nb, orb) = (self.n_bad_ptr(), self.or_bad_ptr());
        // SAFETY: both pointers are live 1-word device allocations.
        let rc = unsafe { zkml_tv_opt_lean_reset_dev(nb, orb, null_mut()) };
        if rc != 0 {
            return Err(rc_err("reset", "zkml_tv_opt_lean_reset_dev", rc));
        }
        sync_stream0("reset")
    }

    /// `(n_bad, or_bad)` after a stream-0 sync.
    pub fn read(&self) -> Result<(u64, u32), String> {
        sync_stream0("status")?;
        Ok((self.d_n_bad.read_one(0)?, self.d_or_bad.read_one(0)?))
    }

    /// Refuse any bad row, word or reason bit of the stage.
    pub fn finish(&self, site: &str) -> Result<(), String> {
        let (n, or) = self.read()?;
        if n != 0 || or != 0 {
            return Err(format!("{NAME_OL_REFUSED}: {site}: {n} bad row(s) or word(s), reasons {or:#x}"));
        }
        Ok(())
    }

    fn n_bad_ptr(&mut self) -> *mut c_ulonglong {
        self.d_n_bad.as_mut_ptr() as *mut c_ulonglong
    }

    fn or_bad_ptr(&mut self) -> *mut u32 {
        self.d_or_bad.as_mut_ptr()
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for OptLeanStatus {
    fn drop(&mut self) {
        // In-flight launches still add to the counters: drain before the free.
        if sync_stream0("drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
    }
}

/// The device inputs of 1 chunk (see [`OptLeanInputDesc`]); the same value
/// serves the pack, the lookups and the check.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanInputs<'a> {
    pub w: &'a A17DevBuf<u32>,
    pub m: &'a A17DevBuf<u32>,
    pub v: &'a A17DevBuf<u32>,
    pub g: &'a A17DevBuf<u32>,
    pub dmask: Option<&'a A17DevBuf<u8>>,
    pub off: usize,
    pub c: &'a A17DevBuf<u32>,
    pub tiles: &'a A17DevBuf<i32>,
    pub tiles_off: usize,
}

#[cfg(feature = "cuda_kernels")]
struct InPtrs {
    w: *const u32,
    m: *const u32,
    v: *const u32,
    g: *const u32,
    dmask: *const u8,
    c: *const u32,
    tiles: *const c_int,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanInputs<'_> {
    pub fn desc(&self) -> OptLeanInputDesc {
        OptLeanInputDesc {
            w: desc(self.w),
            m: desc(self.m),
            v: desc(self.v),
            g: desc(self.g),
            dmask: self.dmask.map(desc),
            off: self.off,
            c: desc(self.c),
            tiles: desc(self.tiles),
            tiles_off: self.tiles_off,
        }
    }

    fn checked_ptrs(&self, site: &str, geom: &OptLeanGeom) -> Result<InPtrs, String> {
        validate_inputs(site, geom, &self.desc())?;
        // SAFETY: validate_inputs bounds every offset inside its allocation.
        unsafe {
            Ok(InPtrs {
                w: self.w.as_ptr().add(self.off),
                m: self.m.as_ptr().add(self.off),
                v: self.v.as_ptr().add(self.off),
                g: self.g.as_ptr().add(self.off),
                dmask: self.dmask.map_or(null(), |d| d.as_ptr().add(self.off)),
                c: self.c.as_ptr(),
                tiles: self.tiles.as_ptr().add(self.tiles_off) as *const c_int,
            })
        }
    }
}

/// Per-row refusal diagnostics of the check: the first failing gate index
/// ([`OL_NONE`] on a passing row) and the `OL_RF_*` flags. Which gate fails
/// depends on the witness (R-SC1), so both are secret: zeroed on drop and
/// read back only by parity gates and tests.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanRowDiag {
    d_first: A17DevBuf<u32>,
    d_flags: A17DevBuf<u32>,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanRowDiag {
    pub fn alloc(n: usize) -> Result<Self, String> {
        if n == 0 {
            return Err(format!("{NAME_OL_SHAPE}: empty row diagnostics"));
        }
        Ok(Self { d_first: A17DevBuf::alloc(n, true)?, d_flags: A17DevBuf::alloc(n, true)? })
    }

    pub fn is_secret(&self) -> bool {
        self.d_first.is_secret() && self.d_flags.is_secret()
    }

    pub fn len(&self) -> usize {
        self.d_first.len()
    }

    pub fn is_empty(&self) -> bool {
        self.d_first.is_empty()
    }

    fn arm(&mut self, n: usize) -> Result<(*mut u32, *mut u32), String> {
        self.d_first.memset_prefix(n, 0xFF)?;
        self.d_flags.memset_prefix(n, 0)?;
        Ok((self.d_first.as_mut_ptr(), self.d_flags.as_mut_ptr()))
    }

    /// `(row_first, row_flags)` of the first `n` rows, for parity gates and
    /// tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_for_gate_test(&self, n: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        let (mut f, mut g) = (vec![0u32; n], vec![0u32; n]);
        self.d_first.download_secret_for_gate_test(&mut f)?;
        self.d_flags.download_secret_for_gate_test(&mut g)?;
        Ok((f, g))
    }
}

/// The device record of 1 chunk: cells, bridge and optional leaves, all
/// secret. Fill it with a pack, then the lookups and the check.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanChunkDev {
    // First field, so it drops first and drains stream 0 before the frees.
    status: OptLeanStatus,
    geom: OptLeanGeom,
    stage: Option<Packed>,
    d_cols: A17DevBuf<u64>,
    d_bridge: A17DevBuf<u64>,
    d_leaves: Option<A17DevBuf<u32>>,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanChunkDev {
    /// Secret cell and bridge spans of `geom`, and the leaf span if `with_leaves`.
    pub fn alloc(geom: OptLeanGeom, with_leaves: bool) -> Result<Self, String> {
        let status = OptLeanStatus::new()?;
        let d_cols = A17DevBuf::alloc(geom.cols_words(), true)?;
        let d_bridge = A17DevBuf::alloc(geom.bridge_words(), true)?;
        let d_leaves = if with_leaves { Some(A17DevBuf::alloc(geom.leaves_words(), true)?) } else { None };
        Ok(Self { status, geom, stage: None, d_cols, d_bridge, d_leaves })
    }

    pub fn geom(&self) -> OptLeanGeom {
        self.geom
    }

    pub fn is_packed(&self) -> bool {
        self.stage.is_some()
    }

    /// `Some(true)` for Montgomery cells once packed.
    pub fn mont(&self) -> Option<bool> {
        self.stage.map(|p| p.mont == 1)
    }

    pub fn is_tied(&self) -> bool {
        self.stage.is_some_and(|p| p.tied)
    }

    pub fn leaves_ready(&self) -> bool {
        self.stage.is_some_and(|p| p.leaves)
    }

    pub fn is_checked(&self) -> bool {
        self.stage.is_some_and(|p| p.checked)
    }

    /// Packed, tied on a gain chunk, gate-checked, and leaves emitted if held.
    pub fn is_verified(&self) -> bool {
        self.stage.is_some_and(|p| p.checked && (p.tied || !self.geom.gain_on()) && (p.leaves || self.d_leaves.is_none()))
    }

    fn need_cells(&self, what: &str) -> Result<(), String> {
        if !self.is_packed() {
            return Err(format!("{NAME_OL_STAGE}: {what} before the pack"));
        }
        Ok(())
    }

    fn need_leaves(&self, what: &str) -> Result<&A17DevBuf<u32>, String> {
        let l = self.d_leaves.as_ref().ok_or_else(|| format!("{NAME_OL_STAGE}: {what}: the chunk holds no leaves"))?;
        if !self.leaves_ready() {
            return Err(format!("{NAME_OL_STAGE}: {what} before the lookups"));
        }
        Ok(l)
    }

    /// The cell span once packed (with cells 402 and 403 once tied).
    pub fn cols(&self) -> Result<&A17DevBuf<u64>, String> {
        self.need_cells("cells")?;
        if self.geom.gain_on() && !self.is_tied() {
            return Err(format!("{NAME_OL_STAGE}: cells before the gain tie"));
        }
        Ok(&self.d_cols)
    }

    /// The bridge span once packed.
    pub fn bridge(&self) -> Result<&A17DevBuf<u64>, String> {
        self.need_cells("bridge")?;
        Ok(&self.d_bridge)
    }

    /// The leaf span once the lookups have run.
    pub fn leaves(&self) -> Result<&A17DevBuf<u32>, String> {
        self.need_leaves("leaves")
    }

    /// Device start of cell column `j` (`n` words) once packed; the gain
    /// cells 402 and 403 once tied.
    pub fn col_ptr(&self, j: usize) -> Result<*const u64, String> {
        if j >= self.geom.ncells() {
            return Err(format!("{NAME_OL_SHAPE}: cell column {j} >= {}", self.geom.ncells()));
        }
        self.need_cells("cell column")?;
        if j >= OL_NCELLS && !self.is_tied() {
            return Err(format!("{NAME_OL_STAGE}: gain cell {j} before the gain tie"));
        }
        // SAFETY: `j stride + n <= cols_words`, the allocation length.
        Ok(unsafe { self.d_cols.as_ptr().add(j * self.geom.stride as usize) })
    }

    /// Device start of bridge column `k` (`n` words) once packed.
    pub fn bridge_ptr(&self, k: usize) -> Result<*const u64, String> {
        if k >= OL_NBRIDGE {
            return Err(format!("{NAME_OL_SHAPE}: bridge column {k} >= {OL_NBRIDGE}"));
        }
        self.need_cells("bridge column")?;
        // SAFETY: `k bstride + n <= bridge_words`, the allocation length.
        Ok(unsafe { self.d_bridge.as_ptr().add(k * self.geom.bstride as usize) })
    }

    /// Device start of leaf row `j` (`n` words) once the lookups have run.
    pub fn leaf_ptr(&self, j: usize) -> Result<*const u32, String> {
        if j >= self.geom.nlooks() {
            return Err(format!("{NAME_OL_SHAPE}: leaf row {j} >= {}", self.geom.nlooks()));
        }
        let l = self.need_leaves("leaf row")?;
        // SAFETY: `j lstride + n <= leaves_words`, the allocation length.
        Ok(unsafe { l.as_ptr().add(j * self.geom.lstride as usize) })
    }

    /// Zero every written word (R-SC3) and drop the packed state; for a reuse,
    /// and on every stage error.
    pub fn scrub(&mut self) -> Result<(), String> {
        self.stage = None;
        // A pending launch error must not read as a failed memset.
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        let mut bad = Vec::new();
        // SAFETY: each pointer and byte count is one live secret allocation.
        unsafe {
            let spans: [(*mut c_void, usize, &str); 3] = [
                (self.d_cols.as_mut_ptr() as *mut c_void, self.d_cols.len() * 8, "cells"),
                (self.d_bridge.as_mut_ptr() as *mut c_void, self.d_bridge.len() * 8, "bridge"),
                match self.d_leaves.as_mut() {
                    Some(l) => (l.as_mut_ptr() as *mut c_void, l.len() * 4, "leaves"),
                    None => (null_mut(), 0, "leaves"),
                },
            ];
            for (p, bytes, what) in spans {
                let rc = zkml_tv_opt_lean_scrub_dev(p, bytes, null_mut());
                if rc != 0 {
                    bad.push(format!("{what} rc={rc}"));
                }
            }
        }
        if let Err(e) = sync_stream0("scrub") {
            bad.push(e);
        }
        if !bad.is_empty() {
            OL_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_OL_SCRUB}: {}", bad.join("; ")));
        }
        Ok(())
    }

    /// Run 1 stage; on any error scrub the chunk before returning it.
    fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<(), String> {
        match f(self) {
            Ok(()) => Ok(()),
            Err(e) => match self.scrub() {
                Ok(()) => Err(e),
                Err(s) => Err(format!("{e}; {s}")),
            },
        }
    }

    fn own_secret(&self, site: &str) -> Result<(), String> {
        need_secret(site, "cells", self.d_cols.is_secret())?;
        need_secret(site, "bridge", self.d_bridge.is_secret())?;
        match &self.d_leaves {
            Some(l) => need_secret(site, "leaves", l.is_secret()),
            None => Ok(()),
        }
    }

    /// The cell span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_cols_for_gate_test(&self) -> Result<Vec<u64>, String> {
        let mut out = vec![0u64; self.d_cols.len()];
        self.d_cols.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// The bridge span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_bridge_for_gate_test(&self) -> Result<Vec<u64>, String> {
        let mut out = vec![0u64; self.d_bridge.len()];
        self.d_bridge.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// The leaf span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_leaves_for_gate_test(&self) -> Result<Vec<u32>, String> {
        let l = self.d_leaves.as_ref().ok_or_else(|| format!("{NAME_OL_STAGE}: the chunk holds no leaves"))?;
        let mut out = vec![0u32; l.len()];
        l.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// XOR `mask` into bridge word `(k, row)` on device: a planted forgery for
    /// the gate tests; clears the checked mark.
    #[cfg(any(test, feature = "test-support"))]
    pub fn xor_bridge_word_for_gate_test(&mut self, k: usize, row: usize, mask: u64) -> Result<(), String> {
        if k >= OL_NBRIDGE || row >= self.geom.n {
            return Err(format!("{NAME_OL_SHAPE}: bridge word ({k}, {row}) outside the chunk"));
        }
        let at = k * self.geom.bstride as usize + row;
        let x = self.d_bridge.read_secret_for_gate_test(at)?;
        self.d_bridge.write_one(at, x ^ mask)?;
        if let Some(p) = self.stage.as_mut() {
            p.checked = false;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for OptLeanChunkDev {
    fn drop(&mut self) {
        // Drain launches still writing the spans, then zero them (R-SC3).
        if sync_stream0("chunk drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        let _ = self.scrub();
    }
}

/// Compile-time refusal of each trait on a type: a second impl collides.
#[cfg(feature = "cuda_kernels")]
macro_rules! assert_not_impl {
    ($x:ty: $($tr:path),+) => {
        $(const _: fn() = || {
            trait AmbiguousIfImpl<A> {
                fn some_item() {}
            }
            impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
            struct Invalid;
            impl<T: ?Sized + $tr> AmbiguousIfImpl<Invalid> for T {}
            let _ = <$x as AmbiguousIfImpl<_>>::some_item;
        };)+
    };
}

#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanChunkDev: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanInputs<'static>: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanStatus: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanRowDiag: std::fmt::Debug, Clone);

/// Pack a chunk with the gain tie off (chunks 0 to 15): 402 cells and the bridge.
#[cfg(feature = "cuda_kernels")]
pub fn pack_chunk_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, hyper: &TvOptLeanHyper, mont: i32) -> Result<(), String> {
    pack_impl(chunk, inp, hyper, mont, false)
}

/// Pack chunk 16, then the gain tie: cells 402 and 403, MR14 on the gain rows.
#[cfg(feature = "cuda_kernels")]
pub fn pack_chunk_gain_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, hyper: &TvOptLeanHyper, mont: i32) -> Result<(), String> {
    pack_impl(chunk, inp, hyper, mont, true)
}

#[cfg(feature = "cuda_kernels")]
fn pack_impl(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, hyper: &TvOptLeanHyper, mont: i32, gain: bool) -> Result<(), String> {
    let site = if gain { "pack_gain" } else { "pack" };
    let mont = mont_flag(mont)?;
    let hyper = TvOptLeanHyper::from_pubs(&hyper.pubs())?;
    need_kind(site, &chunk.geom, gain)?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    chunk.stage = None;
    chunk.guarded(|ch| {
        let g = ch.geom;
        let n = g.n as c_longlong;
        ch.status.reset()?;
        let (cw, bw) = (ch.d_cols.len(), ch.d_bridge.len());
        ch.d_cols.memset_prefix(cw, 0xFF)?;
        ch.d_bridge.memset_prefix(bw, 0xFF)?;
        // A repack must not leave the leaves of the last record behind.
        if let Some(l) = ch.d_leaves.as_mut() {
            let lw = l.len();
            l.memset_prefix(lw, 0xFF)?;
        }
        let (cols, bridge) = (ch.d_cols.as_mut_ptr(), ch.d_bridge.as_mut_ptr());
        let (nb, orb) = (ch.status.n_bad_ptr(), ch.status.or_bad_ptr());
        // SAFETY: inputs are bounds checked; outputs are the geom spans.
        let rc = unsafe {
            zkml_tv_opt_lean_pack_dev(
                p.w, p.m, p.v, p.g, p.dmask, p.c, p.tiles, g.tile_shift, hyper, cols, g.stride, bridge, g.bstride, nb, orb,
                n, mont, null_mut(),
            )
        };
        if rc != 0 {
            return Err(rc_err(site, "zkml_tv_opt_lean_pack_dev", rc));
        }
        ch.status.finish(site)?;
        if let Some((lo, hi)) = g.gain {
            ch.status.reset()?;
            let nb = ch.status.n_bad_ptr();
            // SAFETY: the cell span holds 404 columns; leaves are not written.
            let rc = unsafe {
                zkml_tv_opt_lean_gain_dev(cols, g.stride, bridge, g.bstride, p.dmask, null_mut(), g.lstride, lo, hi, nb, n, mont, null_mut())
            };
            if rc != 0 {
                return Err(rc_err(site, "zkml_tv_opt_lean_gain_dev", rc));
            }
            ch.status.finish(site)?;
        }
        ch.stage = Some(Packed { mont, hyper, tied: gain, leaves: false, checked: false });
        Ok(())
    })
}

/// The 194 lookup leaves of a packed chunk (gain tie off).
#[cfg(feature = "cuda_kernels")]
pub fn lookups_chunk_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>) -> Result<(), String> {
    lookups_impl(chunk, inp, false)
}

/// The 195 lookup leaves of a packed and tied chunk 16 (leaf 194 Pow2E).
#[cfg(feature = "cuda_kernels")]
pub fn lookups_chunk_gain_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>) -> Result<(), String> {
    lookups_impl(chunk, inp, true)
}

#[cfg(feature = "cuda_kernels")]
fn lookups_impl(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, gain: bool) -> Result<(), String> {
    let site = if gain { "lookups_gain" } else { "lookups" };
    let mut st = need_packed(site, &chunk.geom, chunk.stage, gain)?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    if chunk.d_leaves.is_none() {
        return Err(format!("{NAME_OL_STAGE}::{site}: the chunk holds no leaves"));
    }
    chunk.guarded(|ch| {
        let g = ch.geom;
        let n = g.n as c_longlong;
        ch.status.reset()?;
        let leaves = match ch.d_leaves.as_mut() {
            Some(l) => {
                let lw = l.len();
                l.memset_prefix(lw, 0xFF)?;
                l.as_mut_ptr()
            }
            None => return Err(format!("{NAME_OL_STAGE}::{site}: the chunk holds no leaves")),
        };
        let (cols, bridge) = (ch.d_cols.as_ptr(), ch.d_bridge.as_ptr());
        let nb = ch.status.n_bad_ptr();
        // SAFETY: inputs are bounds checked; the leaf span matches the geom.
        let rc = unsafe {
            match g.gain {
                Some((lo, hi)) => zkml_tv_opt_lean_lookups_gain_dev(
                    cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, leaves, g.lstride, nb, n,
                    st.mont, lo, hi, null_mut(),
                ),
                None => zkml_tv_opt_lean_lookups_dev(
                    cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, leaves, g.lstride, nb, n,
                    st.mont, null_mut(),
                ),
            }
        };
        if rc != 0 {
            let entry = if g.gain_on() { "zkml_tv_opt_lean_lookups_gain_dev" } else { "zkml_tv_opt_lean_lookups_dev" };
            return Err(rc_err(site, entry, rc));
        }
        ch.status.finish(site)?;
        st.leaves = true;
        ch.stage = Some(st);
        Ok(())
    })
}

/// The 391 gates of a packed chunk (gain tie off), with optional row diagnostics.
#[cfg(feature = "cuda_kernels")]
pub fn check_chunk_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, diag: Option<&mut OptLeanRowDiag>) -> Result<(), String> {
    check_impl(chunk, inp, diag, false)
}

/// The 393 gates of a packed and tied chunk 16 (gate 390 off the gain rows).
#[cfg(feature = "cuda_kernels")]
pub fn check_chunk_gain_dev(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, diag: Option<&mut OptLeanRowDiag>) -> Result<(), String> {
    check_impl(chunk, inp, diag, true)
}

#[cfg(feature = "cuda_kernels")]
fn check_impl(chunk: &mut OptLeanChunkDev, inp: &OptLeanInputs<'_>, diag: Option<&mut OptLeanRowDiag>, gain: bool) -> Result<(), String> {
    let site = if gain { "check_gain" } else { "check" };
    let mut st = need_packed(site, &chunk.geom, chunk.stage, gain)?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    if let Some(d) = diag.as_ref() {
        if d.len() < chunk.geom.n {
            return Err(format!("{NAME_OL_SHAPE}::{site}: row diagnostics hold {} < n = {} rows", d.len(), chunk.geom.n));
        }
    }
    st.checked = false;
    chunk.stage = Some(st);
    chunk.guarded(|ch| {
        let g = ch.geom;
        let n = g.n as c_longlong;
        ch.status.reset()?;
        let (rf, fl) = match diag {
            Some(d) => d.arm(g.n)?,
            None => (null_mut(), null_mut()),
        };
        let (cols, bridge) = (ch.d_cols.as_ptr(), ch.d_bridge.as_ptr());
        let nb = ch.status.n_bad_ptr();
        // SAFETY: inputs are bounds checked; row outputs hold at least n words.
        let rc = unsafe {
            match g.gain {
                Some((lo, hi)) => zkml_tv_opt_lean_check_gain_dev(
                    cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, nb, rf, fl, n, st.mont, lo,
                    hi, null_mut(),
                ),
                None => zkml_tv_opt_lean_check_dev(
                    cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, nb, rf, fl, n, st.mont,
                    null_mut(),
                ),
            }
        };
        if rc != 0 {
            let entry = if g.gain_on() { "zkml_tv_opt_lean_check_gain_dev" } else { "zkml_tv_opt_lean_check_dev" };
            return Err(rc_err(site, entry, rc));
        }
        ch.status.finish(site)?;
        st.checked = true;
        ch.stage = Some(st);
        Ok(())
    })
}

/// The device inputs of 1 B.3 chunk (see [`OptLeanB3InputDesc`]); the same
/// value serves the pack, the lookups and the check.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanB3Inputs<'a> {
    pub w: &'a A17DevBuf<u32>,
    pub m: &'a A17DevBuf<u32>,
    pub v: &'a A17DevBuf<u32>,
    pub gn: &'a A17DevBuf<u64>,
    pub geg: &'a A17DevBuf<i32>,
    pub scat: Option<(&'a A17DevBuf<u64>, &'a A17DevBuf<i32>)>,
    pub dmask: Option<&'a A17DevBuf<u8>>,
    pub off: usize,
    pub c: &'a A17DevBuf<u32>,
    pub tiles: &'a A17DevBuf<i32>,
    pub tiles_off: usize,
}

#[cfg(feature = "cuda_kernels")]
struct B3InPtrs {
    w: *const u32,
    m: *const u32,
    v: *const u32,
    gn: *const u64,
    geg: *const c_int,
    gns: *const u64,
    gegs: *const c_int,
    dmask: *const u8,
    c: *const u32,
    tiles: *const c_int,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanB3Inputs<'_> {
    pub fn desc(&self) -> OptLeanB3InputDesc {
        OptLeanB3InputDesc {
            w: desc(self.w),
            m: desc(self.m),
            v: desc(self.v),
            gn: desc(self.gn),
            geg: desc(self.geg),
            scat: self.scat.map(|(n, e)| (desc(n), desc(e))),
            dmask: self.dmask.map(desc),
            off: self.off,
            c: desc(self.c),
            tiles: desc(self.tiles),
            tiles_off: self.tiles_off,
        }
    }

    fn checked_ptrs(&self, site: &str, geom: &OptLeanB3Geom) -> Result<B3InPtrs, String> {
        validate_b3_inputs(site, geom, &self.desc())?;
        let o = self.off;
        // SAFETY: validate_b3_inputs bounds every offset inside its allocation.
        unsafe {
            Ok(B3InPtrs {
                w: self.w.as_ptr().add(o),
                m: self.m.as_ptr().add(o),
                v: self.v.as_ptr().add(o),
                gn: self.gn.as_ptr().add(o),
                geg: self.geg.as_ptr().add(o) as *const c_int,
                gns: self.scat.map_or(null(), |(n, _)| n.as_ptr().add(o)),
                gegs: self.scat.map_or(null(), |(_, e)| e.as_ptr().add(o) as *const c_int),
                dmask: self.dmask.map_or(null(), |d| d.as_ptr().add(o)),
                c: self.c.as_ptr(),
                tiles: self.tiles.as_ptr().add(self.tiles_off) as *const c_int,
            })
        }
    }
}

/// The device record of 1 B.3 chunk: cells, bridge, optional leaves and the
/// A10 heap (node `x` at word `x`, the leaf square of row `i` at `n + i`), all
/// secret. Fill it with [`pack_b3_chunk_dev`], then the lookups and the check.
#[cfg(feature = "cuda_kernels")]
pub struct OptLeanB3ChunkDev {
    // First field, so it drops first and drains stream 0 before the frees.
    status: OptLeanStatus,
    geom: OptLeanB3Geom,
    stage: Option<Packed>,
    d_cols: A17DevBuf<u64>,
    d_bridge: A17DevBuf<u64>,
    d_leaves: Option<A17DevBuf<u32>>,
    d_node: A17DevBuf<u32>,
}

#[cfg(feature = "cuda_kernels")]
impl OptLeanB3ChunkDev {
    /// Secret cell, bridge and heap spans of `geom`, and leaves if `with_leaves`.
    pub fn alloc(geom: OptLeanB3Geom, with_leaves: bool) -> Result<Self, String> {
        let status = OptLeanStatus::new()?;
        let d_cols = A17DevBuf::alloc(geom.cols_words(), true)?;
        let d_bridge = A17DevBuf::alloc(geom.bridge_words(), true)?;
        let d_leaves = if with_leaves { Some(A17DevBuf::alloc(geom.leaves_words(), true)?) } else { None };
        let d_node = A17DevBuf::alloc(geom.node_words(), true)?;
        Ok(Self { status, geom, stage: None, d_cols, d_bridge, d_leaves, d_node })
    }

    pub fn geom(&self) -> OptLeanB3Geom {
        self.geom
    }

    pub fn is_packed(&self) -> bool {
        self.stage.is_some()
    }

    /// `Some(true)` for Montgomery cells once packed.
    pub fn mont(&self) -> Option<bool> {
        self.stage.map(|p| p.mont == 1)
    }

    pub fn leaves_ready(&self) -> bool {
        self.stage.is_some_and(|p| p.leaves)
    }

    pub fn is_checked(&self) -> bool {
        self.stage.is_some_and(|p| p.checked)
    }

    /// Packed, gate-checked, and leaves emitted if held.
    pub fn is_verified(&self) -> bool {
        self.stage.is_some_and(|p| p.checked && (p.leaves || self.d_leaves.is_none()))
    }

    fn need_cells(&self, what: &str) -> Result<(), String> {
        if !self.is_packed() {
            return Err(format!("{NAME_OL_STAGE}: {what} before the pack"));
        }
        Ok(())
    }

    fn need_leaves(&self, what: &str) -> Result<&A17DevBuf<u32>, String> {
        let l = self.d_leaves.as_ref().ok_or_else(|| format!("{NAME_OL_STAGE}: {what}: the chunk holds no leaves"))?;
        if !self.leaves_ready() {
            return Err(format!("{NAME_OL_STAGE}: {what} before the lookups"));
        }
        Ok(l)
    }

    /// The cell span once packed.
    pub fn cols(&self) -> Result<&A17DevBuf<u64>, String> {
        self.need_cells("cells")?;
        Ok(&self.d_cols)
    }

    /// The bridge span once packed.
    pub fn bridge(&self) -> Result<&A17DevBuf<u64>, String> {
        self.need_cells("bridge")?;
        Ok(&self.d_bridge)
    }

    /// The leaf span once the lookups have run.
    pub fn leaves(&self) -> Result<&A17DevBuf<u32>, String> {
        self.need_leaves("leaves")
    }

    /// Device start of cell column `j` (`n` words) once packed.
    pub fn col_ptr(&self, j: usize) -> Result<*const u64, String> {
        if j >= self.geom.ncells() {
            return Err(format!("{NAME_OL_SHAPE}: cell column {j} >= {}", self.geom.ncells()));
        }
        self.need_cells("cell column")?;
        // SAFETY: `j stride + n <= cols_words`, the allocation length.
        Ok(unsafe { self.d_cols.as_ptr().add(j * self.geom.stride as usize) })
    }

    /// Device start of bridge column `k` (`n` words) once packed.
    pub fn bridge_ptr(&self, k: usize) -> Result<*const u64, String> {
        if k >= self.geom.nbridge() {
            return Err(format!("{NAME_OL_SHAPE}: bridge column {k} >= {}", self.geom.nbridge()));
        }
        self.need_cells("bridge column")?;
        // SAFETY: `k bstride + n <= bridge_words`, the allocation length.
        Ok(unsafe { self.d_bridge.as_ptr().add(k * self.geom.bstride as usize) })
    }

    /// Device start of leaf row `j` (`n` words) once the lookups have run.
    pub fn leaf_ptr(&self, j: usize) -> Result<*const u32, String> {
        if j >= self.geom.nlooks() {
            return Err(format!("{NAME_OL_SHAPE}: leaf row {j} >= {}", self.geom.nlooks()));
        }
        let l = self.need_leaves("leaf row")?;
        // SAFETY: `j lstride + n <= leaves_words`, the allocation length.
        Ok(unsafe { l.as_ptr().add(j * self.geom.lstride as usize) })
    }

    /// Copy the heap root (node 1, the FP32 square sum of the chunk) to
    /// `dst[at]` on device for O_tail; the word never reaches the host.
    pub fn copy_root_dev(&self, dst: &mut A17DevBuf<u32>, at: usize) -> Result<(), String> {
        let site = "b3_root";
        self.need_cells("root")?;
        need_secret(site, "root", dst.is_secret())?;
        span_ok(site, "root", dst.len(), at, 1)?;
        // SAFETY: node 1 is inside the 4 n-word heap; `at < dst.len()`.
        let rc = unsafe { zkml_tv_opt_lean_b3_root_dev(self.d_node.as_ptr(), dst.as_mut_ptr().add(at), null_mut()) };
        if rc != 0 {
            return Err(rc_err(site, "zkml_tv_opt_lean_b3_root_dev", rc));
        }
        sync_stream0(site)
    }

    /// Zero every written word (R-SC3) and drop the packed state; for a reuse,
    /// and on every stage error.
    pub fn scrub(&mut self) -> Result<(), String> {
        self.stage = None;
        // A pending launch error must not read as a failed memset.
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        let mut bad = Vec::new();
        // SAFETY: each pointer and byte count is one live secret allocation.
        unsafe {
            let spans: [(*mut c_void, usize, &str); 4] = [
                (self.d_cols.as_mut_ptr() as *mut c_void, self.d_cols.len() * 8, "cells"),
                (self.d_bridge.as_mut_ptr() as *mut c_void, self.d_bridge.len() * 8, "bridge"),
                match self.d_leaves.as_mut() {
                    Some(l) => (l.as_mut_ptr() as *mut c_void, l.len() * 4, "leaves"),
                    None => (null_mut(), 0, "leaves"),
                },
                (self.d_node.as_mut_ptr() as *mut c_void, self.d_node.len() * 4, "heap"),
            ];
            for (p, bytes, what) in spans {
                let rc = zkml_tv_opt_lean_scrub_dev(p, bytes, null_mut());
                if rc != 0 {
                    bad.push(format!("{what} rc={rc}"));
                }
            }
        }
        if let Err(e) = sync_stream0("scrub_b3") {
            bad.push(e);
        }
        if !bad.is_empty() {
            OL_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_OL_SCRUB}: {}", bad.join("; ")));
        }
        Ok(())
    }

    /// Run 1 stage; on any error scrub the chunk before returning it.
    fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<(), String> {
        match f(self) {
            Ok(()) => Ok(()),
            Err(e) => match self.scrub() {
                Ok(()) => Err(e),
                Err(s) => Err(format!("{e}; {s}")),
            },
        }
    }

    fn own_secret(&self, site: &str) -> Result<(), String> {
        need_secret(site, "cells", self.d_cols.is_secret())?;
        need_secret(site, "bridge", self.d_bridge.is_secret())?;
        need_secret(site, "heap", self.d_node.is_secret())?;
        match &self.d_leaves {
            Some(l) => need_secret(site, "leaves", l.is_secret()),
            None => Ok(()),
        }
    }

    /// The cell span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_cols_for_gate_test(&self) -> Result<Vec<u64>, String> {
        let mut out = vec![0u64; self.d_cols.len()];
        self.d_cols.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// The bridge span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_bridge_for_gate_test(&self) -> Result<Vec<u64>, String> {
        let mut out = vec![0u64; self.d_bridge.len()];
        self.d_bridge.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// The leaf span, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_leaves_for_gate_test(&self) -> Result<Vec<u32>, String> {
        let l = self.d_leaves.as_ref().ok_or_else(|| format!("{NAME_OL_STAGE}: the chunk holds no leaves"))?;
        let mut out = vec![0u32; l.len()];
        l.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// The 4 n heap words, read back for parity gates and tests only.
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_node_for_gate_test(&self) -> Result<Vec<u32>, String> {
        let mut out = vec![0u32; self.d_node.len()];
        self.d_node.download_secret_for_gate_test(&mut out)?;
        Ok(out)
    }

    /// XOR `mask` into cell word `(j, row)` on device: a planted forgery for
    /// the gate tests; clears the checked mark.
    #[cfg(any(test, feature = "test-support"))]
    pub fn xor_cell_word_for_gate_test(&mut self, j: usize, row: usize, mask: u64) -> Result<(), String> {
        if j >= self.geom.ncells() || row >= self.geom.n {
            return Err(format!("{NAME_OL_SHAPE}: cell word ({j}, {row}) outside the chunk"));
        }
        let at = j * self.geom.stride as usize + row;
        let x = self.d_cols.read_secret_for_gate_test(at)?;
        self.d_cols.write_one(at, x ^ mask)?;
        if let Some(p) = self.stage.as_mut() {
            p.checked = false;
        }
        Ok(())
    }

    /// XOR `mask` into bridge word `(k, row)` on device: a planted forgery for
    /// the gate tests; clears the checked mark.
    #[cfg(any(test, feature = "test-support"))]
    pub fn xor_bridge_word_for_gate_test(&mut self, k: usize, row: usize, mask: u64) -> Result<(), String> {
        if k >= self.geom.nbridge() || row >= self.geom.n {
            return Err(format!("{NAME_OL_SHAPE}: bridge word ({k}, {row}) outside the chunk"));
        }
        let at = k * self.geom.bstride as usize + row;
        let x = self.d_bridge.read_secret_for_gate_test(at)?;
        self.d_bridge.write_one(at, x ^ mask)?;
        if let Some(p) = self.stage.as_mut() {
            p.checked = false;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for OptLeanB3ChunkDev {
    fn drop(&mut self) {
        // Drain launches still writing the spans, then zero them (R-SC3).
        if sync_stream0("b3 chunk drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        let _ = self.scrub();
    }
}

#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanB3ChunkDev: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(OptLeanB3Inputs<'static>: std::fmt::Debug, Clone);

#[cfg(feature = "cuda_kernels")]
fn need_b3_packed(site: &str, st: Option<Packed>) -> Result<Packed, String> {
    st.ok_or_else(|| format!("{NAME_OL_STAGE}::{site}: the chunk is not packed"))
}

/// Pack a B.3 chunk: every record (cast-in of the integer legs, the A10 leaf
/// square), then the heap bottom-up on device, so node 1 is the chunk root.
#[cfg(feature = "cuda_kernels")]
pub fn pack_b3_chunk_dev(chunk: &mut OptLeanB3ChunkDev, inp: &OptLeanB3Inputs<'_>, hyper: &TvOptLeanHyper, mont: i32) -> Result<(), String> {
    let site = "pack_b3";
    let mont = mont_flag(mont)?;
    let hyper = TvOptLeanHyper::from_pubs(&hyper.pubs())?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    chunk.stage = None;
    chunk.guarded(|ch| {
        let g = ch.geom;
        ch.status.reset()?;
        let (cw, bw, nw) = (ch.d_cols.len(), ch.d_bridge.len(), ch.d_node.len());
        ch.d_cols.memset_prefix(cw, 0xFF)?;
        ch.d_bridge.memset_prefix(bw, 0xFF)?;
        ch.d_node.memset_prefix(nw, 0xFF)?;
        // A repack must not leave the leaves of the last record behind.
        if let Some(l) = ch.d_leaves.as_mut() {
            let lw = l.len();
            l.memset_prefix(lw, 0xFF)?;
        }
        let (cols, bridge, node) = (ch.d_cols.as_mut_ptr(), ch.d_bridge.as_mut_ptr(), ch.d_node.as_mut_ptr());
        let (nb, orb) = (ch.status.n_bad_ptr(), ch.status.or_bad_ptr());
        // SAFETY: inputs are bounds checked; outputs are the geom spans.
        let rc = unsafe {
            zkml_tv_opt_lean_pack_b3_dev(
                g.form_code(), p.w, p.m, p.v, p.gn, p.geg, p.gns, p.gegs, p.dmask, p.c, p.tiles, g.tile_shift, hyper, cols,
                g.stride, bridge, g.bstride, node, nb, orb, g.n as c_longlong, mont, null_mut(),
            )
        };
        if rc != 0 {
            return Err(rc_err(site, "zkml_tv_opt_lean_pack_b3_dev", rc));
        }
        ch.status.finish(site)?;
        ch.stage = Some(Packed { mont, hyper, tied: false, leaves: false, checked: false });
        Ok(())
    })
}

/// The lookup leaves of a packed B.3 chunk (220 dense, 251 tied embedding).
#[cfg(feature = "cuda_kernels")]
pub fn lookups_b3_chunk_dev(chunk: &mut OptLeanB3ChunkDev, inp: &OptLeanB3Inputs<'_>) -> Result<(), String> {
    let site = "lookups_b3";
    let mut st = need_b3_packed(site, chunk.stage)?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    if chunk.d_leaves.is_none() {
        return Err(format!("{NAME_OL_STAGE}::{site}: the chunk holds no leaves"));
    }
    chunk.guarded(|ch| {
        let g = ch.geom;
        ch.status.reset()?;
        let leaves = match ch.d_leaves.as_mut() {
            Some(l) => {
                let lw = l.len();
                l.memset_prefix(lw, 0xFF)?;
                l.as_mut_ptr()
            }
            None => return Err(format!("{NAME_OL_STAGE}::{site}: the chunk holds no leaves")),
        };
        let (cols, bridge) = (ch.d_cols.as_ptr(), ch.d_bridge.as_ptr());
        let nb = ch.status.n_bad_ptr();
        // SAFETY: inputs are bounds checked; the leaf span matches the geom.
        let rc = unsafe {
            zkml_tv_opt_lean_lookups_b3_dev(
                g.form_code(), cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, leaves,
                g.lstride, nb, g.n as c_longlong, st.mont, null_mut(),
            )
        };
        if rc != 0 {
            return Err(rc_err(site, "zkml_tv_opt_lean_lookups_b3_dev", rc));
        }
        ch.status.finish(site)?;
        st.leaves = true;
        ch.stage = Some(st);
        Ok(())
    })
}

/// The gates of a packed B.3 chunk (437 dense, 497 tied embedding), with
/// optional row diagnostics.
#[cfg(feature = "cuda_kernels")]
pub fn check_b3_chunk_dev(chunk: &mut OptLeanB3ChunkDev, inp: &OptLeanB3Inputs<'_>, diag: Option<&mut OptLeanRowDiag>) -> Result<(), String> {
    let site = "check_b3";
    let mut st = need_b3_packed(site, chunk.stage)?;
    let p = inp.checked_ptrs(site, &chunk.geom)?;
    chunk.own_secret(site)?;
    if let Some(d) = diag.as_ref() {
        if d.len() < chunk.geom.n {
            return Err(format!("{NAME_OL_SHAPE}::{site}: row diagnostics hold {} < n = {} rows", d.len(), chunk.geom.n));
        }
    }
    st.checked = false;
    chunk.stage = Some(st);
    chunk.guarded(|ch| {
        let g = ch.geom;
        ch.status.reset()?;
        let (rf, fl) = match diag {
            Some(d) => d.arm(g.n)?,
            None => (null_mut(), null_mut()),
        };
        let (cols, bridge) = (ch.d_cols.as_ptr(), ch.d_bridge.as_ptr());
        let nb = ch.status.n_bad_ptr();
        // SAFETY: inputs are bounds checked; row outputs hold at least n words.
        let rc = unsafe {
            zkml_tv_opt_lean_check_b3_dev(
                g.form_code(), cols, g.stride, bridge, g.bstride, p.dmask, p.c, p.tiles, g.tile_shift, st.hyper, nb, rf, fl,
                g.n as c_longlong, st.mont, null_mut(),
            )
        };
        if rc != 0 {
            return Err(rc_err(site, "zkml_tv_opt_lean_check_b3_dev", rc));
        }
        ch.status.finish(site)?;
        st.checked = true;
        ch.stage = Some(st);
        Ok(())
    })
}

// ---- In-proof A17 (opt19): chunk cells, gap-tree patch and O_tail cells

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_a17_chunk_dev(
        d_w: *const u32,
        tile_shift: u32,
        n_tiles: u32,
        d_sel: *mut u64,
        d_lo: *mut u64,
        d_hi: *mut u64,
        d_amax_c: *mut u64,
        d_amax_o: *mut u32,
        d_nbad: *mut c_ulonglong,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_a17_rgfix_dev(
        d_lo: *const u64,
        d_hi: *const u64,
        d_out: *mut u64,
        d_idx: *mut u32,
        ostride: u64,
        j_lo: u32,
        j_hi: u32,
        d_nbad: *mut c_ulonglong,
        n: c_longlong,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_a17_otail_dev(
        d_amax: *const u32,
        d_st: *const c_int,
        d_map: *const u8,
        ntensor: u32,
        d_out: *mut u64,
        d_nbad: *mut c_ulonglong,
        stream: *mut c_void,
    ) -> c_int;
}

#[cfg(feature = "cuda_kernels")]
const _: () = {
    type Chunk = unsafe extern "C" fn(
        *const u32, u32, u32, *mut u64, *mut u64, *mut u64, *mut u64, *mut u32, *mut c_ulonglong, *mut c_void,
    ) -> c_int;
    type Fix = unsafe extern "C" fn(
        *const u64, *const u64, *mut u64, *mut u32, u64, u32, u32, *mut c_ulonglong, c_longlong, *mut c_void,
    ) -> c_int;
    type Ot =
        unsafe extern "C" fn(*const u32, *const c_int, *const u8, u32, *mut u64, *mut c_ulonglong, *mut c_void) -> c_int;
    let _: Chunk = zkml_tv_a17_chunk_dev;
    let _: Fix = zkml_tv_a17_rgfix_dev;
    let _: Ot = zkml_tv_a17_otail_dev;
};

/// `T_ST` slots and cells per slot of the A17 O_tail region (the kernel's).
pub const A17_OT_ROWS_G: usize = 2048;
pub const A17_OT_CELLS_G: usize = 11;

/// Word offsets of the A17 chunk cells in a cell buffer: 3 columns of `n`
/// rows and the amax slice of 1 word per tile.
#[derive(Clone, Copy, Debug)]
pub struct A17ChunkAt {
    pub sel: usize,
    pub lo: usize,
    pub hi: usize,
    pub amax: usize,
}

#[cfg(feature = "cuda_kernels")]
fn a17_count(site: &str, entry: &str, launch: &dyn Fn(*mut c_ulonglong) -> c_int) -> Result<u64, String> {
    let mut nb = A17DevBuf::<u64>::alloc(1, false)?;
    nb.memset_prefix(1, 0)?;
    let rc = launch(nb.as_mut_ptr() as *mut c_ulonglong);
    if rc != 0 {
        return Err(rc_err(site, entry, rc));
    }
    sync_stream0(site)?;
    nb.read_one(0)
}

#[cfg(feature = "cuda_kernels")]
fn a17_poison(site: &str, spans: &[(*mut c_void, usize)]) -> Result<(), String> {
    for &(p, bytes) in spans {
        // SAFETY: each span lies inside a live device buffer checked by the caller.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset(p, 0xFF, bytes, null_mut()) };
        if rc != 0 {
            return Err(format!("{NAME_OL_GPU}::{site}: poison memset failed (rc={rc})"));
        }
    }
    Ok(())
}

/// Packs the A17 chunk cells of `n_tiles` tiles of `2^tile_shift` FP32 words
/// `w` into `cbuf` at `at`, and the tile amax words into `amax_o[o_at..]`.
/// Refuses (and poisons the outputs) if a word is not finite.
#[cfg(feature = "cuda_kernels")]
pub fn a17_pack_chunk_dev(
    w: &A17DevBuf<u32>,
    tile_shift: u32,
    n_tiles: usize,
    cbuf: &mut A17DevBuf<u64>,
    at: A17ChunkAt,
    amax_o: &mut A17DevBuf<u32>,
    o_at: usize,
) -> Result<(), String> {
    let site = "a17_pack_chunk";
    if !(5..=19).contains(&tile_shift) || n_tiles == 0 || n_tiles > 65_535 {
        return Err(format!("{NAME_OL_GPU}::{site}: {n_tiles} tiles of 2^{tile_shift}"));
    }
    let n = n_tiles << tile_shift;
    span_ok(site, "words", w.len(), 0, n)?;
    for (what, off, need) in [("sel", at.sel, n), ("gap_lo", at.lo, n), ("gap_hi", at.hi, n), ("amax", at.amax, n_tiles)] {
        span_ok(site, what, cbuf.len(), off, need)?;
    }
    span_ok(site, "amax_o", amax_o.len(), o_at, n_tiles)?;
    let (c, o) = (cbuf.as_mut_ptr(), amax_o.as_mut_ptr());
    // SAFETY: every offset span was checked above; the kernel refuses overlaps.
    let bad = a17_count(site, "zkml_tv_a17_chunk_dev", &|nb| unsafe {
        zkml_tv_a17_chunk_dev(
            w.as_ptr(), tile_shift, n_tiles as u32, c.add(at.sel), c.add(at.lo), c.add(at.hi), c.add(at.amax),
            o.add(o_at), nb, null_mut(),
        )
    })?;
    if bad != 0 {
        // SAFETY: the same checked spans.
        let spans = unsafe {
            [
                (c.add(at.sel) as *mut c_void, n * 8),
                (c.add(at.lo) as *mut c_void, n * 8),
                (c.add(at.hi) as *mut c_void, n * 8),
                (c.add(at.amax) as *mut c_void, n_tiles * 8),
                (o.add(o_at) as *mut c_void, n_tiles * 4),
            ]
        };
        a17_poison(site, &spans)?;
        return Err(format!("{NAME_OL_GPU}::{site}: {NAME_OL_REFUSED} (count {bad})"));
    }
    Ok(())
}

/// Patches trees `trees` of `leaves` (the 2 A17 gap lookups, folded with key
/// 0) with the gap limbs `cbuf[lo..lo + n]`, `cbuf[hi..hi + n]`: the leaf
/// pass if `leaf`, else the index pass. Refuses (and poisons the 2 trees) a
/// key off `[0, 2^24)`.
#[cfg(feature = "cuda_kernels")]
pub fn a17_rg_patch_dev(
    cbuf: &A17DevBuf<u64>,
    lo: usize,
    hi: usize,
    n: usize,
    leaves: &mut crate::tv::rg_table_gpu::RgLeavesDev,
    trees: [usize; 2],
    leaf: bool,
) -> Result<(), String> {
    let bad = a17_rg_patch_raw(cbuf, lo, hi, n, leaves, trees, leaf)?;
    if bad != 0 {
        let os = leaves.ostride() as usize;
        let spans: Vec<(*mut c_void, usize)> = match (leaf, leaves.out(), leaves.idx()) {
            (true, Some(o), _) => trees
                .iter()
                // SAFETY: tree j spans `[6 j os, 6 (j + 1) os)` inside the leaves.
                .map(|&j| (unsafe { o.as_ptr().add(6 * j * os) } as *mut c_void, 48 * os))
                .collect(),
            (false, _, Some(i)) => trees
                .iter()
                // SAFETY: tree j spans `[j os, (j + 1) os)` inside the indices.
                .map(|&j| (unsafe { i.as_ptr().add(j * os) } as *mut c_void, 4 * os))
                .collect(),
            _ => Vec::new(),
        };
        a17_poison("a17_rg_patch", &spans)?;
        return Err(format!("{NAME_OL_GPU}::a17_rg_patch: {bad} gap limbs off Range(24)"));
    }
    Ok(())
}

/// [`a17_rg_patch_dev`] that keeps off-table limbs and returns their count
/// (malicious-prover gates).
#[cfg(all(feature = "cuda_kernels", any(test, feature = "test-support")))]
pub fn a17_rg_patch_keep_for_gate_test(
    cbuf: &A17DevBuf<u64>,
    lo: usize,
    hi: usize,
    n: usize,
    leaves: &mut crate::tv::rg_table_gpu::RgLeavesDev,
    trees: [usize; 2],
    leaf: bool,
) -> Result<u64, String> {
    a17_rg_patch_raw(cbuf, lo, hi, n, leaves, trees, leaf)
}

#[cfg(feature = "cuda_kernels")]
fn a17_rg_patch_raw(
    cbuf: &A17DevBuf<u64>,
    lo: usize,
    hi: usize,
    n: usize,
    leaves: &mut crate::tv::rg_table_gpu::RgLeavesDev,
    trees: [usize; 2],
    leaf: bool,
) -> Result<u64, String> {
    let site = "a17_rg_patch";
    let os = leaves.ostride();
    if n == 0 || n as u64 > os || trees[0] == trees[1] || trees.iter().any(|&j| j >= leaves.n_look()) {
        return Err(format!("{NAME_OL_GPU}::{site}: {n} rows, trees {trees:?} of {} x {os}", leaves.n_look()));
    }
    span_ok(site, "gap_lo", cbuf.len(), lo, n)?;
    span_ok(site, "gap_hi", cbuf.len(), hi, n)?;
    let (out, idx) = match leaf {
        true => (leaves.out().ok_or_else(|| format!("{NAME_OL_GPU}::{site}: no leaves"))?.as_ptr() as *mut u64, null_mut()),
        false => (null_mut(), leaves.idx().ok_or_else(|| format!("{NAME_OL_GPU}::{site}: no indices"))?.as_ptr() as *mut u32),
    };
    let c = cbuf.as_ptr();
    // SAFETY: device pointers of live buffers; `&mut leaves` gives the kernel
    // sole use of the 2 trees, every span is checked here and in the kernel.
    a17_count(site, "zkml_tv_a17_rgfix_dev", &|nb| unsafe {
        zkml_tv_a17_rgfix_dev(
            c.add(lo), c.add(hi), out, idx, os, trees[0] as u32, trees[1] as u32, nb, n as c_longlong, null_mut(),
        )
    })
}

/// The 11 A17 O_tail columns (2048 words each, cell `j` at `at + 2048 j`) of
/// `otail` from the 2048 slot amax words, the public `T_ST` column and the
/// public tile map. Refuses (and poisons the columns) a real amax not finite.
#[cfg(feature = "cuda_kernels")]
pub fn a17_pack_otail_dev(
    amax: &A17DevBuf<u32>,
    t_st: &[i64],
    tile_map: &[Option<u8>],
    otail: &mut A17DevBuf<u64>,
    at: usize,
) -> Result<(), String> {
    let site = "a17_pack_otail";
    let rows = A17_OT_ROWS_G;
    if t_st.len() != rows || tile_map.len() != rows {
        return Err(format!("{NAME_OL_GPU}::{site}: T_ST {} and map {} off {rows}", t_st.len(), tile_map.len()));
    }
    span_ok(site, "amax", amax.len(), 0, rows)?;
    span_ok(site, "otail", otail.len(), at, A17_OT_CELLS_G * rows)?;
    let st: Vec<i32> = t_st.iter().map(|&s| i32::try_from(s).map_err(|_| format!("{site}: T_ST {s}"))).collect::<Result<_, _>>()?;
    let mut ntensor = 0usize;
    let mut map = vec![255u8; rows];
    for (m, t) in map.iter_mut().zip(tile_map) {
        if let Some(id) = *t {
            if id >= 64 {
                return Err(format!("{NAME_OL_GPU}::{site}: tensor {id} >= 64"));
            }
            *m = id;
            ntensor = ntensor.max(id as usize + 1);
        }
    }
    if ntensor == 0 {
        return Err(format!("{NAME_OL_GPU}::{site}: no tensor in the map"));
    }
    let mut d_st = A17DevBuf::<i32>::alloc(rows, false)?;
    d_st.upload_prefix(&st)?;
    let mut d_map = A17DevBuf::<u8>::alloc(rows, false)?;
    d_map.upload_prefix(&map)?;
    // SAFETY: `at + 11 * 2048 <= otail.len()` (checked above).
    let o = unsafe { otail.as_mut_ptr().add(at) };
    // SAFETY: every span was checked above; the kernel refuses overlaps.
    let bad = a17_count(site, "zkml_tv_a17_otail_dev", &|nb| unsafe {
        zkml_tv_a17_otail_dev(amax.as_ptr(), d_st.as_ptr(), d_map.as_ptr(), ntensor as u32, o, nb, null_mut())
    })?;
    if bad != 0 {
        a17_poison(site, &[(o as *mut c_void, A17_OT_CELLS_G * rows * 8)])?;
        return Err(format!("{NAME_OL_GPU}::{site}: {NAME_OL_REFUSED} (count {bad})"));
    }
    Ok(())
}

/// Reference B.3 chunks (`opt_lean_ref`) for the GPU tests here and in
/// `rg_table_gpu`.
#[cfg(test)]
pub(crate) mod b3_fix {
    #![cfg_attr(not(feature = "cuda_kernels"), allow(dead_code, unused_imports))]
    #[cfg(feature = "cuda_kernels")]
    use super::OptLeanB3Inputs;
    #[cfg(feature = "cuda_kernels")]
    use crate::tv::scale_a17_gpu::A17DevBuf;
    use zkml_reduction::fasr_next::field::B;
    use zkml_reduction::tv::fp32_rne_ref::{adam_hyper, AdamHyper};
    use zkml_reduction::tv::opt_lean_gates::{self as og, DecayMode, LeanOp, OptForm, OptLeanCircuit, OptLeanPlacement, RowSet};
    use zkml_reduction::tv::opt_lean_ref::{self as lr, B3ParamIn, GradInt, LeanCtx, LeanParamRecord, StepIn};
    use zkml_reduction::tv::{gl, SplitMix};

    /// `2^62 - 1`, the largest cast-in magnitude.
    pub const LIM: i64 = (1i64 << 62) - 1;
    pub const C_CLIP: f32 = 0.5;

    pub fn lr_form(f: OptForm) -> lr::OptForm {
        match f {
            OptForm::T7 => lr::OptForm::T7,
            OptForm::B3Dense => lr::OptForm::B3Dense,
            OptForm::B3Embed => lr::OptForm::B3Embed,
        }
    }

    pub fn hyper() -> AdamHyper {
        adam_hyper(2, 3e-4f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits(), 0.95f32.to_bits(), 1e-8f32.to_bits()).expect("hyper")
    }

    pub fn gi(n: i64, e_g: i32) -> GradInt {
        GradInt { n: gl::from_i64(n), e_g }
    }

    fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
        let s = if signed { r.below(2) as u32 } else { 0 };
        (s << 31) | (e << 23) | r.below(1 << 23) as u32
    }

    /// A leg `N 2^e_G` in `[2^t, 2^(t+1))` for `t` in `[-32, -9]`: a 20 to
    /// 60-bit `N` of random sign.
    pub fn grad(r: &mut SplitMix) -> GradInt {
        let bits = 20 + r.below(41) as i32;
        let t = -32 + r.below(24) as i32;
        let top = 1u64 << (bits - 1);
        let mag = (top | r.below(top)) as i64;
        gi(if r.below(2) == 1 { -mag } else { mag }, t - bits + 1)
    }

    /// `f(0) .. f(n - 1)` on all cores, in order.
    pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let th = std::thread::available_parallelism().map_or(4, |x| x.get()).clamp(1, 32);
        let per = n.div_ceil(th).max(1);
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        std::thread::scope(|s| {
            for (t, part) in out.chunks_mut(per).enumerate() {
                let f = &f;
                s.spawn(move || {
                    for (i, o) in part.iter_mut().enumerate() {
                        *o = Some(f(t * per + i));
                    }
                });
            }
        });
        out.into_iter().map(|x| x.expect("every row filled")).collect()
    }

    /// The public frame of a chunk: form, `2^k` rows, the `s_T` tiles.
    #[derive(Clone)]
    pub struct B3Frame {
        pub form: OptForm,
        pub k: usize,
        pub n: usize,
        pub hyper: AdamHyper,
        pub c: u32,
        pub shift: u32,
        pub tiles: Vec<i32>,
    }

    impl B3Frame {
        /// 4 tiles (`s_T` 5, -3, 0, 0) up to `k = 6`, else 32 drawn in `[-3, 6]`.
        pub fn new(form: OptForm, k: usize, seed: u64) -> Self {
            assert!((2..=19).contains(&k) && form != OptForm::T7);
            let tb = if k <= 6 { 2 } else { 5 };
            let tiles = if tb == 2 {
                vec![5, -3, 0, 0]
            } else {
                let mut r = SplitMix(seed ^ 0x711E_5EED);
                (0..1 << tb).map(|_| -3 + r.below(10) as i32).collect()
            };
            Self { form, k, n: 1 << k, hyper: hyper(), c: C_CLIP.to_bits(), shift: (k - tb) as u32, tiles }
        }

        pub fn embed(&self) -> bool {
            self.form == OptForm::B3Embed
        }

        pub fn st(&self, x: usize) -> StepIn {
            StepIn { hyper: self.hyper, c: self.c, s_t: self.tiles[x >> self.shift] }
        }

        /// The dense chunk decays its first half; the embedding every row.
        pub fn dmask(&self, x: usize) -> bool {
            !matches!(self.form, OptForm::B3Dense) || x < self.n / 2
        }

        pub fn mode(&self) -> DecayMode {
            match self.form {
                OptForm::B3Dense => DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: self.n as u64 / 2 }),
                _ => DecayMode::UniformDecay(true),
            }
        }

        pub fn ctx(&self, x: usize) -> LeanCtx {
            LeanCtx { hyper: self.hyper, dmask: self.dmask(x) }
        }

        pub fn circuit(&self) -> OptLeanCircuit {
            let pubs = og::TvOptLeanPubs::from_device_words(&self.hyper.words()).expect("8 words");
            let tb = self.tiles.len().trailing_zeros();
            let place = OptLeanPlacement::stand_in_form(self.form, self.k, 0x8FFF, 15, tb);
            match self.form {
                OptForm::B3Dense => og::build_opt_b3_dense_circuit(&pubs, &self.mode(), self.k, &place),
                _ => {
                    let scat = OptLeanPlacement::stand_in_scat_home(self.k, 0x8FFF);
                    og::build_opt_b3_embed_circuit(&pubs, &self.mode(), self.k, &place, scat)
                }
            }
            .expect("B.3 circuit")
        }

        /// The fixed legs of the edge rows (chunks of 16 rows or more).
        fn edge(&self, x: usize, r: &mut SplitMix) -> Option<(GradInt, Option<GradInt>)> {
            if self.n < 16 {
                return None;
            }
            let e = -40 + r.below(20) as i32;
            match (self.form, x) {
                (OptForm::B3Dense, 3) => Some((gi(0, e), None)),
                (OptForm::B3Dense, 5) => Some((gi(LIM, -60), None)),
                (OptForm::B3Dense, 7) => Some((gi(-LIM, -60), None)),
                (OptForm::B3Dense, 9) => Some((gi(-1, -512), None)),
                (OptForm::B3Dense, 11) => Some((gi(1, -512), None)),
                (OptForm::B3Dense, 13) => Some((gi(0, 512), None)),
                (OptForm::B3Embed, 3) => Some((gi(0, e), Some(gi(0, -e)))),
                (OptForm::B3Embed, 5) => {
                    let g = grad(r);
                    Some((g, Some(GradInt { n: gl::sub(0, g.n), e_g: g.e_g })))
                }
                (OptForm::B3Embed, 7) => Some((gi(-1, -512), Some(gi(-1, -512)))),
                (OptForm::B3Embed, 9) => Some((gi(LIM, -60), Some(gi(LIM, -60)))),
                (OptForm::B3Embed, 11) => Some((gi(LIM, -60), Some(gi(-LIM, -60)))),
                _ => None,
            }
        }

        /// The FP32 word each edge row must cast in (the GAdd output on the
        /// embedding): `(row, word)`.
        pub fn edge_words(&self) -> Vec<(usize, u32)> {
            if self.n < 16 {
                return Vec::new();
            }
            match self.form {
                OptForm::B3Dense => vec![(3, 0), (5, 0x4080_0000), (7, 0xC080_0000), (9, 0x8000_0000), (11, 0), (13, 0)],
                _ => vec![(3, 0), (5, 0), (7, 0x8000_0000), (9, 0x4100_0000), (11, 0)],
            }
        }

        /// Packable inputs: the edge legs or random legs, then state words
        /// drawn until the reference packs the row.
        pub fn draw(&self, seed: u64) -> Vec<B3ParamIn> {
            self.draw_with(seed, &|x, r| {
                self.edge(x, r).unwrap_or_else(|| {
                    let g = grad(r);
                    (g, self.embed().then(|| grad(r)))
                })
            })
        }

        /// [`Self::draw`] with the legs of row `x` from `legs`.
        pub fn draw_with(&self, seed: u64, legs: &(dyn Fn(usize, &mut SplitMix) -> (GradInt, Option<GradInt>) + Sync)) -> Vec<B3ParamIn> {
            par_map(self.n, |x| {
                let mut r = SplitMix(seed ^ (x as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let (g, g_scat) = legs(x, &mut r);
                let st = self.st(x);
                for _ in 0..4096 {
                    let (w, m, v) = (rw(&mut r, 105, 127, true), rw(&mut r, 95, 118, true), rw(&mut r, 70, 105, false));
                    let p = B3ParamIn { w, m, v, g, g_scat, dmask: self.dmask(x) };
                    if lr::pack_b3_record(&p, (0, 0), &st).is_ok() {
                        return p;
                    }
                }
                panic!("{:?} row {x}: no packable draw", self.form)
            })
        }
    }

    #[cfg(feature = "cuda_kernels")]
    fn secret<T: crate::tv::scale_a17_gpu::A17DevWord>(x: &[T]) -> A17DevBuf<T> {
        let mut b = A17DevBuf::<T>::alloc(x.len(), true).unwrap();
        b.upload_prefix(x).unwrap();
        b
    }

    /// The device inputs of a chunk: state words, legs, clip and tiles secret,
    /// the decay mask public.
    #[cfg(feature = "cuda_kernels")]
    pub struct B3Dev {
        pub w: A17DevBuf<u32>,
        pub m: A17DevBuf<u32>,
        pub v: A17DevBuf<u32>,
        pub gn: A17DevBuf<u64>,
        pub geg: A17DevBuf<i32>,
        pub scat: Option<(A17DevBuf<u64>, A17DevBuf<i32>)>,
        pub dm: A17DevBuf<u8>,
        pub c: A17DevBuf<u32>,
        pub tiles: A17DevBuf<i32>,
    }

    #[cfg(feature = "cuda_kernels")]
    impl B3Dev {
        pub fn upload(fr: &B3Frame, ps: &[B3ParamIn]) -> Self {
            let u32s = |f: fn(&B3ParamIn) -> u32| secret(&ps.iter().map(f).collect::<Vec<u32>>());
            let scat = fr.embed().then(|| {
                let s: Vec<GradInt> = ps.iter().map(|p| p.g_scat.expect("scatter leg")).collect();
                (secret(&s.iter().map(|g| g.n).collect::<Vec<u64>>()), secret(&s.iter().map(|g| g.e_g).collect::<Vec<i32>>()))
            });
            let mut dm = A17DevBuf::<u8>::alloc(ps.len(), false).unwrap();
            dm.upload_prefix(&ps.iter().map(|p| u8::from(p.dmask)).collect::<Vec<u8>>()).unwrap();
            Self {
                w: u32s(|p| p.w),
                m: u32s(|p| p.m),
                v: u32s(|p| p.v),
                gn: secret(&ps.iter().map(|p| p.g.n).collect::<Vec<u64>>()),
                geg: secret(&ps.iter().map(|p| p.g.e_g).collect::<Vec<i32>>()),
                scat,
                dm,
                c: secret(&[fr.c]),
                tiles: secret(&fr.tiles),
            }
        }

        pub fn inputs(&self) -> OptLeanB3Inputs<'_> {
            OptLeanB3Inputs {
                w: &self.w,
                m: &self.m,
                v: &self.v,
                gn: &self.gn,
                geg: &self.geg,
                scat: self.scat.as_ref().map(|(n, e)| (n, e)),
                dmask: Some(&self.dm),
                off: 0,
                c: &self.c,
                tiles: &self.tiles,
                tiles_off: 0,
            }
        }
    }

    pub fn hyper_of(fr: &B3Frame) -> super::TvOptLeanHyper {
        super::TvOptLeanHyper::from_device_words(&fr.hyper.words()).unwrap()
    }

    /// A reference chunk: inputs, records, leaves, heap and root.
    pub struct B3Fix {
        pub fr: B3Frame,
        pub ps: Vec<B3ParamIn>,
        pub recs: Vec<LeanParamRecord>,
        pub leaves: Vec<Vec<u64>>,
        /// Node `x` is the Tree output of row `x`; node `n + i` is the
        /// leaf square of row `i`.
        pub node: Vec<u32>,
        pub root: u32,
        /// `(first cell, cells)` of the Tree, CastIn and GAdd gadgets.
        pub tree: (usize, usize),
        pub castin: (usize, usize),
        pub gadd: Option<(usize, usize)>,
    }

    fn word(cells: &[u64], s: u64, at: usize) -> u32 {
        (s as u32) << 31 | (cells[at] as u32) << 23 | cells[at + 1] as u32
    }

    impl B3Fix {
        /// `opt_lean_ref::pack_b3_chunk` of [`B3Frame::draw`]; up to `k = 8`
        /// each row also passes the compiled circuit with equal leaves.
        pub fn build(form: OptForm, k: usize, seed: u64) -> Self {
            let fr = B3Frame::new(form, k, seed);
            let ps = fr.draw(seed);
            let (recs, root) = lr::pack_b3_chunk(&ps, |x| fr.st(x)).unwrap_or_else(|(x, e)| panic!("{form:?} row {x}: {e:?}"));
            let leaves = par_map(fr.n, |x| {
                lr::check_b3_record_constraints(lr_form(form), &recs[x], &fr.ctx(x))
                    .unwrap_or_else(|e| panic!("{form:?} row {x}: the reference refuses its own record: {e:?}"))
            });
            let circ = fr.circuit();
            let tree = circ.op_span(LeanOp::Tree).expect("Tree span");
            let castin = circ.op_span(LeanOp::CastIn).expect("CastIn span");
            let gadd = circ.op_span(LeanOp::GAdd);
            assert_eq!((tree.1, castin.1, gadd.is_some()), (og::TREE_SHAPE.0, og::CI_SHAPE.0, fr.embed()));
            let n = fr.n;
            let mut node = vec![0u32; 2 * n];
            for (x, rec) in recs.iter().enumerate() {
                node[x] = word(&rec.cells, 0, tree.0 + tree.1 - 3);
                node[n + x] = rec.atoms.g_sq as u32;
            }
            assert_eq!(node[1], root, "the Tree output of row 1 is the root");
            for x in 1..n {
                let c = &recs[x].cells;
                assert_eq!((word(c, 0, tree.0), word(c, 0, tree.0 + 3)), (node[2 * x], node[2 * x + 1]), "kids of row {x}");
            }
            let fix = Self { fr, ps, recs, leaves, node, root, tree, castin, gadd };
            if k <= 8 {
                for x in 0..n {
                    let v = fix.atoms(x);
                    assert_eq!(v.len(), circ.nf());
                    assert_eq!(circ.row_dmask(x), fix.fr.dmask(x));
                    circ.check_row(x, &|i| B::from(v[i])).unwrap_or_else(|e| panic!("{form:?} row {x}: circuit: {e:?}"));
                    let lv = circ.row_leaves(x, &|i| B::from(v[i]));
                    assert!(lv.iter().zip(&fix.leaves[x]).all(|(&(ok, a), &b)| ok && a == b), "{form:?} row {x}: leaves");
                }
            }
            for &(x, want) in &fix.fr.edge_words() {
                assert_eq!(fix.g_word(x), want, "{form:?} edge row {x}");
            }
            fix
        }

        pub fn n(&self) -> usize {
            self.fr.n
        }

        /// The bridge words of row `x`: the 10 of T7, then `g_scat` on the embedding.
        pub fn bridge(&self, x: usize) -> Vec<u64> {
            let a = &self.recs[x].atoms;
            let mut b = vec![a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field];
            if self.fr.embed() {
                b.push(a.g_scat);
            }
            b
        }

        /// The circuit atoms of row `x`: cells, bridge words, the 4 scalars.
        pub fn atoms(&self, x: usize) -> Vec<u64> {
            let a = &self.recs[x].atoms;
            let mut v = self.recs[x].cells.clone();
            v.extend(self.bridge(x));
            v.extend([a.c, a.c_e, a.c_f, a.s_t]);
            v
        }

        /// The FP32 word of `g` the record reads: CastIn, or GAdd on the embedding.
        pub fn g_word(&self, x: usize) -> u32 {
            let c = &self.recs[x].cells;
            match self.gadd {
                Some((s0, len)) => word(c, c[s0 + 17], s0 + len - 3),
                None => word(c, c[self.castin.0 + 1], self.castin.0 + self.castin.1 - 3),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hyper_ok_twin(h: &TvOptLeanHyper) -> bool {
        // The host guard `hyper_ok` of `opt_lean_pack.cu`, rewritten from its text.
        let e = |x: u32| (x >> 23) & 0xFF;
        let exp_in = |x: u32, lo: u32, hi: u32| (lo..=hi).contains(&e(x));
        let posn = |x: u32| x >> 31 == 0 && exp_in(x, 1, 150);
        let w = h.words();
        w[..5].iter().all(|&x| posn(x))
            && exp_in(h.negstep, 1, 150)
            && h.bc2s >> 31 == 0
            && exp_in(h.bc2s, 1, 255)
            && h.bc2s <= 0x3F80_0000
            && h.eps >> 31 == 0
            && h.eps != 0
            && e(h.eps) != 255
    }

    fn recipe_words() -> [u32; 8] {
        let h = zkml_reduction::tv::fp32_rne_ref::adam_hyper(2, 3e-4f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits(), 0.95f32.to_bits(), 1e-8f32.to_bits())
            .expect("hyper");
        let w = h.words();
        std::array::from_fn(|i| w[i])
    }

    fn raw(w: [u32; 8]) -> TvOptLeanHyper {
        TvOptLeanHyper { wdfac: w[0], b1: w[1], omb1: w[2], b2: w[3], omb2: w[4], bc2s: w[5], eps: w[6], negstep: w[7] }
    }

    fn buf(len: usize) -> OptLeanBufDesc {
        OptLeanBufDesc { len, secret: true }
    }

    fn inputs(n: usize, n_tiles: usize) -> OptLeanInputDesc {
        OptLeanInputDesc {
            w: buf(n),
            m: buf(n),
            v: buf(n),
            g: buf(n),
            dmask: Some(OptLeanBufDesc { len: n, secret: false }),
            off: 0,
            c: buf(1),
            tiles: buf(n_tiles),
            tiles_off: 0,
        }
    }

    #[test]
    fn constants_and_hyper_layout_match_the_reference_and_the_cu() {
        use zkml_reduction::tv::opt_lean_ref as lr;
        assert_eq!((OL_NCELLS, OL_NLOOKS), (lr::CELLS_PER_PARAM, lr::LOOKUPS_PER_PARAM));
        assert_eq!((OL_NCELLS_G, OL_NLOOKS_G, OL_NGATES_G), (404, 195, 393));
        assert_eq!((OL_MAX_N, OL_MAX_STRIDE, OL_MAX_TILE_SHIFT), (1 << 19, 1 << 40, 31));
        assert_eq!(std::mem::size_of::<TvOptLeanHyper>(), 32);
        let w = recipe_words();
        let h = TvOptLeanHyper::from_device_words(&w).unwrap();
        assert_eq!(h.words(), w);
        assert_eq!(TvOptLeanHyper::from_pubs(&h.pubs()).unwrap(), h);
        // SAFETY: a repr(C) struct of 8 u32 words reads as [u32; 8].
        let bytes: [u32; 8] = unsafe { std::mem::transmute(h) };
        assert_eq!(bytes, w, "field order of struct TvOptLeanHyper");
        assert!(TvOptLeanHyper::from_device_words(&w[..7]).unwrap_err().starts_with(NAME_OL_HYPER));
    }

    #[test]
    fn geometry_refuses_what_the_ffi_refuses() {
        let g = OptLeanGeom::dense(64, 4, Some((32, 40))).unwrap();
        assert_eq!((g.ncells(), g.nlooks(), g.ngates(), g.n_tiles()), (404, 195, 393, 4));
        assert_eq!((g.cols_words(), g.bridge_words(), g.leaves_words()), (404 * 64, 640, 195 * 64));
        let p = OptLeanGeom::dense(OL_MAX_N, 14, None).unwrap();
        assert_eq!((p.ncells(), p.nlooks(), p.ngates(), p.n_tiles()), (402, 194, 391, 32));
        let s = OptLeanGeom::new(100, 128, 100, 101, 0, None).unwrap();
        assert_eq!((s.cols_words(), s.bridge_words(), s.leaves_words(), s.n_tiles()), (401 * 128 + 100, 1000, 193 * 101 + 100, 100));
        assert_eq!(OptLeanGeom::dense(1, 31, None).unwrap().n_tiles(), 1);
        let bad = [
            OptLeanGeom::dense(0, 0, None),
            OptLeanGeom::dense(OL_MAX_N + 1, 0, None),
            OptLeanGeom::new(64, 63, 64, 64, 0, None),
            OptLeanGeom::new(64, 64, 63, 64, 0, None),
            OptLeanGeom::new(64, 64, 64, 63, 0, None),
            OptLeanGeom::new(64, OL_MAX_STRIDE + 1, 64, 64, 0, None),
            OptLeanGeom::dense(64, 32, None),
            OptLeanGeom::dense(64, 4, Some((40, 40))),
            OptLeanGeom::dense(64, 4, Some((41, 40))),
            OptLeanGeom::dense(64, 4, Some((32, 65))),
        ];
        for (i, r) in bad.iter().enumerate() {
            assert!(r.as_ref().unwrap_err().starts_with(NAME_OL_SHAPE), "case {i}");
        }
        assert_eq!(OptLeanGeom::dense(64, 4, Some((0, 64))).unwrap().gain(), Some((0, 64)));
    }

    #[test]
    fn mont_must_be_0_or_1() {
        assert_eq!((mont_flag(0), mont_flag(1)), (Ok(0), Ok(1)));
        for m in [2, -1, i32::MAX, i32::MIN] {
            assert!(mont_flag(m).unwrap_err().starts_with(NAME_OL_SHAPE), "mont {m}");
        }
    }

    #[test]
    fn inputs_refuse_short_and_public_buffers() {
        let g = OptLeanGeom::dense(64, 4, Some((32, 40))).unwrap();
        let ok = inputs(64, 4);
        assert_eq!(validate_inputs("t", &g, &ok), Ok(()));
        let mut secret_dm = ok;
        secret_dm.dmask = Some(buf(64));
        assert_eq!(validate_inputs("t", &g, &secret_dm), Ok(()));
        let mut off = inputs(100, 6);
        (off.off, off.tiles_off) = (36, 2);
        assert_eq!(validate_inputs("t", &g, &off), Ok(()));

        let mut cases: Vec<(&str, OptLeanInputDesc, &str)> = Vec::new();
        let mut d = ok;
        d.tiles.len = 3;
        cases.push(("tiles short", d, NAME_OL_SHAPE));
        let mut d = ok;
        (d.tiles.len, d.tiles_off) = (4, 1);
        cases.push(("tiles past off", d, NAME_OL_SHAPE));
        let mut d = ok;
        d.c.len = 0;
        cases.push(("c empty", d, NAME_OL_SHAPE));
        let mut d = ok;
        d.dmask = Some(OptLeanBufDesc { len: 63, secret: false });
        cases.push(("dmask short", d, NAME_OL_SHAPE));
        let mut d = ok;
        d.dmask = None;
        cases.push(("gain without dmask", d, NAME_OL_SHAPE));
        let mut d = ok;
        d.off = 1;
        cases.push(("words past off", d, NAME_OL_SHAPE));
        let mut d = ok;
        d.off = usize::MAX;
        cases.push(("off overflow", d, NAME_OL_SHAPE));
        for k in 0..6 {
            let mut d = ok;
            let what = match k {
                0 => &mut d.w,
                1 => &mut d.m,
                2 => &mut d.v,
                3 => &mut d.g,
                4 => &mut d.c,
                _ => &mut d.tiles,
            };
            what.secret = false;
            cases.push(("public buffer", d, NAME_OL_SECRET));
            let mut d = ok;
            let what = match k {
                0 => &mut d.w,
                1 => &mut d.m,
                2 => &mut d.v,
                3 => &mut d.g,
                4 => &mut d.c,
                _ => &mut d.tiles,
            };
            what.len = 0;
            cases.push(("empty buffer", d, NAME_OL_SHAPE));
        }
        for (what, d, name) in &cases {
            let e = validate_inputs("t", &g, d).unwrap_err();
            assert!(e.starts_with(name), "{what}: {e}");
        }
        assert_eq!(cases.len(), 19);
        let plain = OptLeanGeom::dense(64, 4, None).unwrap();
        let mut d = ok;
        d.dmask = None;
        assert_eq!(validate_inputs("t", &plain, &d), Ok(()), "a null dmask decays every row of a plain chunk");
    }

    #[test]
    fn hyper_refuses_wdfac_at_or_below_zero_and_matches_the_cu_guard() {
        let w = recipe_words();
        assert!(TvOptLeanHyper::from_device_words(&w).is_ok());
        for wd in [0u32, 0x8000_0000, (-0.1f32).to_bits(), 1, 0x7FC0_0000, (-1.0f32).to_bits()] {
            let mut x = w;
            x[0] = wd;
            let e = TvOptLeanHyper::from_device_words(&x).unwrap_err();
            assert!(e.starts_with(NAME_OL_HYPER), "wdfac {wd:#x}: {e}");
            assert!(!hyper_ok_twin(&raw(x)), "the cu guard also refuses wdfac {wd:#x}");
        }
        let edges = [0u32, 1, 0x0080_0000, 0x3F80_0000, 0x3F80_0001, 0x4B00_0000, 0x4B7F_FFFF, 0x4B80_0000, 0x7F80_0000, 0x7FC0_0000, 0x8000_0000, 0xBF80_0000];
        let mut r = zkml_reduction::tv::SplitMix(0x0E57_C301);
        let (mut agree, mut refused) = (0usize, 0usize);
        for slot in 0..8 {
            for t in 0..edges.len() + 64 {
                let mut x = w;
                x[slot] = if t < edges.len() { edges[t] } else { r.next_u64() as u32 };
                let host = TvOptLeanHyper::from_device_words(&x).is_ok();
                assert_eq!(host, hyper_ok_twin(&raw(x)), "slot {slot} word {:#x}", x[slot]);
                agree += 1;
                refused += usize::from(!host);
            }
        }
        assert!(agree == 8 * (edges.len() + 64) && refused > 8 * 6, "{refused} of {agree} refused");
    }

    #[test]
    fn stage_gates_refuse_out_of_order_and_wrong_kind() {
        let gain = OptLeanGeom::dense(64, 4, Some((32, 40))).unwrap();
        let plain = OptLeanGeom::dense(64, 4, None).unwrap();
        let hyper = TvOptLeanHyper::from_device_words(&recipe_words()).unwrap();
        let untied = Packed { mont: 0, hyper, tied: false, leaves: false, checked: false };
        let tied = Packed { tied: true, ..untied };
        assert!(need_kind("t", &gain, true).is_ok() && need_kind("t", &plain, false).is_ok());
        assert!(need_kind("t", &gain, false).unwrap_err().starts_with(NAME_OL_STAGE));
        assert!(need_kind("t", &plain, true).unwrap_err().starts_with(NAME_OL_STAGE));
        assert!(need_packed("t", &plain, None, false).unwrap_err().contains("not packed"));
        assert!(need_packed("t", &gain, Some(untied), true).unwrap_err().contains("gain tie"));
        assert_eq!(need_packed("t", &gain, Some(tied), true), Ok(tied));
        assert_eq!(need_packed("t", &plain, Some(untied), false), Ok(untied));
        assert!(need_packed("t", &plain, Some(untied), true).is_err());
    }

    #[cfg(feature = "cuda_kernels")]
    mod gpu {
        use super::super::*;
        use zkml_reduction::fasr_next::field::B;
        use zkml_reduction::tv::fp32_rne_ref::{adam_hyper, AdamHyper};
        use zkml_reduction::tv::opt_lean_gates::{DecayMode, OptLeanCircuit, OptLeanPlacement, RowRefusal, RowSet, RowSite};
        use zkml_reduction::tv::opt_lean_ref::{self as lr, LeanCtx, LeanParamRecord, LeanRefusal, ParamIn, Site, StepIn};
        use zkml_reduction::tv::recast_a11_ref::gain_fp32_to_field;
        use zkml_reduction::tv::{gl, SplitMix};

        // Chunk 16 in miniature: decayed K/V rows [0, 32) in tiles of s_T 5
        // and -3, gains on [32, 40), zero padding after; tiles 2 and 3 hold 0.
        const K: usize = 6;
        const N: usize = 1 << K;
        const DHI: usize = 32;
        const GAIN: (u64, u64) = (32, 40);
        const TILES: [i32; 4] = [5, -3, 0, 0];
        const SHIFT: u32 = 4;
        const GAINS: [f32; 8] = [1.0, 0.875, -0.25, 0.0, 3.5, 1.5e-3, 2.0, 0.5];
        const TAMPER_ROW: usize = 5;

        fn device_present() -> bool {
            // SAFETY: no arguments.
            let ok = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !ok {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set but no CUDA device");
                eprintln!("OL_GPU_SKIP no CUDA device");
            }
            ok
        }

        fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
            let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
            let s = if signed { r.below(2) as u32 } else { 0 };
            (s << 31) | (e << 23) | r.below(1 << 23) as u32
        }

        fn draw(r: &mut SplitMix, dmask: bool) -> ParamIn {
            ParamIn { w: rw(r, 105, 127, true), m: rw(r, 95, 118, true), v: rw(r, 70, 105, false), g: rw(r, 95, 118, true), dmask }
        }

        fn is_gain(x: usize) -> bool {
            (GAIN.0..GAIN.1).contains(&(x as u64))
        }

        struct Row {
            p: ParamIn,
            rec: LeanParamRecord,
            cells: Vec<u64>,
            bridge: [u64; OL_NBRIDGE],
            leaves: Vec<u64>,
        }

        struct Slice {
            hyper: AdamHyper,
            c: u32,
            rows: Vec<Row>,
            circ: OptLeanCircuit,
        }

        fn st_of(s_hyper: AdamHyper, c: u32, x: usize) -> StepIn {
            StepIn { hyper: s_hyper, c, s_t: TILES[x >> SHIFT] }
        }

        /// The circuit atoms of row `x`: MR14 holds the gain value on gain rows.
        fn atoms(row: &Row, x: usize) -> Vec<u64> {
            let a = &row.rec.atoms;
            let mut v = row.rec.cells.clone();
            v.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field, a.c, a.c_e, a.c_f, a.s_t]);
            if is_gain(x) {
                v[og::bridge_atom(og::BR_W8_FIELD)] = og::gain_field(row.p.w);
            }
            v.extend(og::gain_cells(row.p.w));
            v
        }

        /// Expected rows from `opt_lean_ref` and the gain tie of `opt_lean_gates`,
        /// each also accepted by the compiled 393-gate circuit with equal leaves.
        fn c16_slice() -> Slice {
            let hyper = adam_hyper(2, 3e-4f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits(), 0.95f32.to_bits(), 1e-8f32.to_bits()).expect("hyper");
            let c = 0.5f32.to_bits();
            let pubs = og::TvOptLeanPubs::from_device_words(&hyper.words()).expect("8 words");
            let place = OptLeanPlacement::stand_in_tiled(K, 0x8FFF, 15, 2);
            let mode = DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: DHI as u64 });
            let mut circ = og::build_opt_lean_circuit(&pubs, &mode, K, &place).expect("circuit");
            let spec = og::build_gain_dyadic_spec(K, RowSet::Interval { lo: GAIN.0, hi: GAIN.1 }, OptLeanPlacement::stand_in_gain_home(K, 0x8FFF))
                .expect("gain spec");
            circ.attach_gain(spec).expect("attach gain");
            // MixedDecay compiles 2 copies of the 3 fac gates; one index each.
            let specs = (circ.gates.len(), circ.lookups.len());
            assert_eq!(specs, (OL_NGATES_G + og::N_FAC_GATES, OL_NLOOKS_G), "393 gates (+3 fac copies), 195 leaves");

            let mut r = SplitMix(0x0E57_C316);
            let mut rows = Vec::with_capacity(N);
            for x in 0..N {
                let st = st_of(hyper, c, x);
                let p = if x >= GAIN.1 as usize {
                    ParamIn { w: 0, m: 0, v: 0, g: 0, dmask: false }
                } else {
                    let mut tries = 0;
                    loop {
                        tries += 1;
                        assert!(tries < 4096, "row {x}: no packable draw");
                        let mut p = draw(&mut r, x < DHI);
                        if is_gain(x) {
                            p.w = GAINS[x - GAIN.0 as usize].to_bits();
                        }
                        if lr::pack_param_record(&p, &st).is_ok() {
                            break p;
                        }
                    }
                };
                let rec = lr::pack_param_record(&p, &st).expect("row packs");
                let mut leaves = lr::check_param_record_constraints(&rec, &LeanCtx { hyper, dmask: p.dmask })
                    .unwrap_or_else(|e| panic!("row {x}: the reference refuses its own record: {e:?}"));
                let a = &rec.atoms;
                let mut bridge = [a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field];
                let mut cells = rec.cells.clone();
                cells.extend(og::gain_cells(p.w));
                let e = u64::from((p.w >> 23) & 0xFF);
                leaves.push(e.max(1));
                if is_gain(x) {
                    let ind = gain_fp32_to_field(p.w).expect("finite gain");
                    assert_eq!(ind.field_canon, og::gain_field(p.w), "row {x}: gain_field vs gain_fp32_to_field");
                    bridge[og::BR_W8_FIELD] = ind.field_canon;
                }
                assert_eq!((cells.len(), leaves.len()), (OL_NCELLS_G, OL_NLOOKS_G));
                rows.push(Row { p, rec, cells, bridge, leaves });
                let row = rows.last().expect("row");
                let v = atoms(row, x);
                assert_eq!(v.len(), circ.nf(), "atoms of the gain circuit");
                if let Err(e) = circ.check_row(x, &|i| B::from(v[i])) {
                    panic!("row {x}: the circuit refuses an honest record: {e:?}");
                }
                let lv = circ.row_leaves(x, &|i| B::from(v[i]));
                for (j, &(member, val)) in lv.iter().enumerate() {
                    assert!(member && val == row.leaves[j], "row {x} leaf {j}: circuit ({member}, {val}) vs {}", row.leaves[j]);
                }
            }
            Slice { hyper, c, rows, circ }
        }

        struct DevIn {
            w: A17DevBuf<u32>,
            m: A17DevBuf<u32>,
            v: A17DevBuf<u32>,
            g: A17DevBuf<u32>,
            dm: A17DevBuf<u8>,
            c: A17DevBuf<u32>,
            tiles: A17DevBuf<i32>,
        }

        impl DevIn {
            fn upload(s: &Slice) -> DevIn {
                let col = |f: fn(&ParamIn) -> u32| s.rows.iter().map(|r| f(&r.p)).collect::<Vec<u32>>();
                let up = |x: &[u32]| {
                    let mut b = A17DevBuf::<u32>::alloc(x.len(), true).unwrap();
                    b.upload_prefix(x).unwrap();
                    b
                };
                let mut dm = A17DevBuf::<u8>::alloc(N, false).unwrap();
                dm.upload_prefix(&s.rows.iter().map(|r| u8::from(r.p.dmask)).collect::<Vec<u8>>()).unwrap();
                let mut tiles = A17DevBuf::<i32>::alloc(TILES.len(), true).unwrap();
                tiles.upload_prefix(&TILES).unwrap();
                DevIn {
                    w: up(&col(|p| p.w)),
                    m: up(&col(|p| p.m)),
                    v: up(&col(|p| p.v)),
                    g: up(&col(|p| p.g)),
                    dm,
                    c: up(&[s.c]),
                    tiles,
                }
            }

            fn inputs(&self) -> OptLeanInputs<'_> {
                OptLeanInputs {
                    w: &self.w,
                    m: &self.m,
                    v: &self.v,
                    g: &self.g,
                    dmask: Some(&self.dm),
                    off: 0,
                    c: &self.c,
                    tiles: &self.tiles,
                    tiles_off: 0,
                }
            }
        }

        fn mont(x: u64, on: bool) -> u64 {
            if on { gl::mul(x, 0xFFFF_FFFF) } else { x }
        }

        /// The gate the reference and the circuit both name for the flip.
        fn tamper_gate(s: &Slice) -> u32 {
            let row = &s.rows[TAMPER_ROW];
            assert!(row.p.dmask && !is_gain(TAMPER_ROW), "the tamper row decays");
            let mut forged = row.rec.clone();
            forged.atoms.w_next ^= 1;
            let ctx = LeanCtx { hyper: s.hyper, dmask: row.p.dmask };
            let gate = match lr::check_param_record_constraints(&forged, &ctx) {
                Err(LeanRefusal { site: Site::Gate(_), index, .. }) => index as u32,
                other => panic!("the reference does not refuse the w_next flip at a gate: {:?}", other.map(|v| v.len())),
            };
            let mut v = atoms(row, TAMPER_ROW);
            v[og::bridge_atom(og::BR_W_NEXT)] ^= 1;
            match s.circ.check_row(TAMPER_ROW, &|i| B::from(v[i])) {
                Err(RowRefusal { site: RowSite::Gate(_), ref_index, .. }) => assert_eq!(u32::from(ref_index), gate),
                other => panic!("the circuit does not refuse the w_next flip at a gate: {other:?}"),
            }
            assert!(gate < OL_NGATES as u32);
            gate
        }

        fn all_zero(ch: &OptLeanChunkDev) -> bool {
            ch.download_cols_for_gate_test().unwrap().iter().all(|&x| x == 0)
                && ch.download_bridge_for_gate_test().unwrap().iter().all(|&x| x == 0)
                && ch.download_leaves_for_gate_test().unwrap().iter().all(|&x| x == 0)
        }

        #[test]
        fn chunk16_k6_gain_parity_with_opt_lean_ref_and_w_next_tamper() {
            let s = c16_slice();
            let ref_gate = tamper_gate(&s);
            eprintln!(
                "OL_GPU_REF rows={N} cells={OL_NCELLS_G} leaves={OL_NLOOKS_G} gates={OL_NGATES_G} circuit_gate_specs={} \
                 rows_circuit_ok={N} tamper_ref_gate={ref_gate}",
                s.circ.gates.len()
            );
            if !device_present() {
                return;
            }
            let hyper = TvOptLeanHyper::from_device_words(&s.hyper.words()).unwrap();
            let geom = OptLeanGeom::dense(N, SHIFT, Some(GAIN)).unwrap();
            let (words, gain_eq, scrub_zero, tamper_n_bad) = {
                let (mut words, mut gain_eq, mut scrub_zero) = (0u64, 0usize, 0usize);
                let din = DevIn::upload(&s);
                let inp = din.inputs();
                for on in [false, true] {
                    let mut ch = OptLeanChunkDev::alloc(geom, true).unwrap();
                    let mut diag = OptLeanRowDiag::alloc(N).unwrap();
                    pack_chunk_gain_dev(&mut ch, &inp, &hyper, i32::from(on)).unwrap();
                    assert!(ch.is_packed() && ch.is_tied() && ch.mont() == Some(on));
                    lookups_chunk_gain_dev(&mut ch, &inp).unwrap();
                    check_chunk_gain_dev(&mut ch, &inp, Some(&mut diag)).unwrap();
                    assert!(ch.is_verified());
                    let (cols, bridge, leaves) = (
                        ch.download_cols_for_gate_test().unwrap(),
                        ch.download_bridge_for_gate_test().unwrap(),
                        ch.download_leaves_for_gate_test().unwrap(),
                    );
                    let (mut cb, mut bb, mut lb) = (0usize, 0usize, 0usize);
                    for (x, row) in s.rows.iter().enumerate() {
                        for j in 0..OL_NCELLS_G {
                            cb += usize::from(cols[j * N + x] != mont(row.cells[j], on));
                        }
                        for k in 0..OL_NBRIDGE {
                            bb += usize::from(bridge[k * N + x] != mont(row.bridge[k], on));
                        }
                        for j in 0..OL_NLOOKS_G {
                            lb += usize::from(u64::from(leaves[j * N + x]) != row.leaves[j]);
                        }
                        if is_gain(x) {
                            let ind = gain_fp32_to_field(row.p.w).unwrap();
                            let want = if on { ind.field_mont } else { ind.field_canon };
                            gain_eq += usize::from(bridge[og::BR_W8_FIELD * N + x] == want);
                        }
                    }
                    assert_eq!((cb, bb, lb), (0, 0, 0), "mont {on}: cell, bridge and leaf mismatches");
                    words += (cols.len() + bridge.len() + leaves.len()) as u64;
                    assert!(diag.is_secret());
                    let (first, flags) = diag.download_for_gate_test(N).unwrap();
                    assert!(first.iter().all(|&f| f == OL_NONE) && flags.iter().all(|&f| f == 0), "mont {on}: row diagnostics");
                    ch.scrub().unwrap();
                    assert!(!ch.is_packed());
                    assert!(all_zero(&ch), "mont {on}: happy-path scrub left a nonzero word");
                    scrub_zero += 1;
                    assert!(lookups_chunk_gain_dev(&mut ch, &inp).unwrap_err().contains("not packed"));
                }
                assert_eq!(gain_eq, 2 * (GAIN.1 - GAIN.0) as usize, "MR14 equals gain_fp32_to_field on every gain row");

                // Planted forgery: bit 0 of w_next on decayed row 5 (mont 0).
                let mut ch = OptLeanChunkDev::alloc(geom, true).unwrap();
                let mut diag = OptLeanRowDiag::alloc(N).unwrap();
                pack_chunk_gain_dev(&mut ch, &inp, &hyper, 0).unwrap();
                lookups_chunk_gain_dev(&mut ch, &inp).unwrap();
                check_chunk_gain_dev(&mut ch, &inp, None).unwrap();
                ch.xor_bridge_word_for_gate_test(og::BR_W_NEXT, TAMPER_ROW, 1).unwrap();
                assert!(!ch.is_verified());
                let err = check_chunk_gain_dev(&mut ch, &inp, Some(&mut diag)).unwrap_err();
                assert!(err.starts_with(NAME_OL_REFUSED), "{err}");
                assert!(!ch.is_packed(), "a refusal drops the packed state");
                let (n_bad, _) = ch.status.read().unwrap();
                assert!(n_bad >= 1, "{err}");
                let (first, flags) = diag.download_for_gate_test(N).unwrap();
                assert_eq!(first[TAMPER_ROW], ref_gate, "GPU first failing gate vs the reference");
                assert_ne!(flags[TAMPER_ROW] & OL_RF_GATE, 0);
                for x in (0..N).filter(|&x| x != TAMPER_ROW) {
                    assert!(first[x] == OL_NONE && flags[x] == 0, "row {x} flagged by a flip on row {TAMPER_ROW}");
                }
                assert!(all_zero(&ch), "error-path scrub left a nonzero word");
                scrub_zero += 1;
                (words, gain_eq, scrub_zero, n_bad)
            };
            // Every chunk, diagnostic and input buffer has dropped here.
            let (ol, a17) = (chunk_scrub_failures(), crate::tv::scale_a17_gpu::scrub_failures());
            assert_eq!((ol, a17, scrub_failures()), (0, 0, 0), "scrub failures");
            assert_eq!(scrub_zero, 3);
            eprintln!(
                "[M] OL_GPU_VERIFIED k={K} rows={N} gain_rows={} tiles={} modes=2 words={words} mismatches=0 \
                 gain_field_eq={gain_eq} tamper_caught=1/1 tamper_gate={ref_gate} tamper_n_bad={tamper_n_bad} \
                 scrubbed_zero={scrub_zero} scrub_failures={ol}+{a17}",
                GAIN.1 - GAIN.0,
                TILES.len(),
            );
        }

        #[test]
        fn plain_chunk_with_padded_strides_matches_the_reference() {
            let s = c16_slice();
            if !device_present() {
                return;
            }
            let hyper = TvOptLeanHyper::from_device_words(&s.hyper.words()).unwrap();
            let (cs, bs, ls) = (N + 8, N + 3, N + 5);
            let geom = OptLeanGeom::new(N, cs as u64, bs as u64, ls as u64, SHIFT, None).unwrap();
            let din = DevIn::upload(&s);
            let inp = din.inputs();
            let mut ch = OptLeanChunkDev::alloc(geom, true).unwrap();
            assert!(lookups_chunk_dev(&mut ch, &inp).unwrap_err().contains("not packed"));
            assert!(pack_chunk_gain_dev(&mut ch, &inp, &hyper, 0).unwrap_err().starts_with(NAME_OL_STAGE));
            pack_chunk_dev(&mut ch, &inp, &hyper, 0).unwrap();
            lookups_chunk_dev(&mut ch, &inp).unwrap();
            check_chunk_dev(&mut ch, &inp, None).unwrap();
            assert!(ch.is_verified() && !ch.is_tied());
            let (cols, bridge, leaves) = (
                ch.download_cols_for_gate_test().unwrap(),
                ch.download_bridge_for_gate_test().unwrap(),
                ch.download_leaves_for_gate_test().unwrap(),
            );
            let mut bad = 0usize;
            for (x, row) in s.rows.iter().enumerate() {
                let a = &row.rec.atoms;
                let br = [a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field];
                bad += (0..OL_NCELLS).filter(|&j| cols[j * cs + x] != row.rec.cells[j]).count();
                bad += (0..OL_NBRIDGE).filter(|&k| bridge[k * bs + x] != br[k]).count();
                bad += (0..OL_NLOOKS).filter(|&j| u64::from(leaves[j * ls + x]) != row.leaves[j]).count();
            }
            assert_eq!(bad, 0, "plain chunk mismatches");
            ch.scrub().unwrap();
            assert!(all_zero(&ch));
            drop(ch);
            drop(din);
            assert_eq!((scrub_failures(), crate::tv::scale_a17_gpu::scrub_failures()), (0, 0));
            eprintln!(
                "[M] OL_GPU_PLAIN rows={N} strides={cs}/{bs}/{ls} words={} mismatches=0 scrubbed_zero=1",
                N * (OL_NCELLS + OL_NBRIDGE + OL_NLOOKS)
            );
        }

        fn stage_err<T>(r: Result<T, String>) -> bool {
            r.is_err_and(|e| e.starts_with(NAME_OL_STAGE))
        }

        #[test]
        fn stage_gated_pointers_repack_poison_error_scrub_and_leafless_chunk() {
            let s = c16_slice();
            if !device_present() {
                return;
            }
            let hyper = TvOptLeanHyper::from_device_words(&s.hyper.words()).unwrap();
            let plain = OptLeanGeom::dense(N, SHIFT, None).unwrap();
            let din = DevIn::upload(&s);
            let inp = din.inputs();
            let mut refusals = 0usize;

            let mut ch = OptLeanChunkDev::alloc(plain, true).unwrap();
            let before = [
                stage_err(ch.col_ptr(0)),
                stage_err(ch.bridge_ptr(0)),
                stage_err(ch.leaf_ptr(0)),
                stage_err(ch.cols()),
                stage_err(ch.bridge()),
                stage_err(ch.leaves()),
            ];
            assert!(before.iter().all(|&b| b), "pointers before the pack: {before:?}");
            refusals += before.len();
            pack_chunk_dev(&mut ch, &inp, &hyper, 0).unwrap();
            assert!(ch.col_ptr(0).is_ok() && ch.col_ptr(OL_NCELLS - 1).is_ok() && ch.cols().is_ok());
            assert!(ch.bridge_ptr(OL_NBRIDGE - 1).is_ok() && ch.bridge().is_ok());
            assert!(ch.col_ptr(OL_NCELLS).unwrap_err().starts_with(NAME_OL_SHAPE), "no gain cells off chunk 16");
            assert!(stage_err(ch.leaf_ptr(0)) && stage_err(ch.leaves()), "leaves before the lookups");
            refusals += 3;
            lookups_chunk_dev(&mut ch, &inp).unwrap();
            assert!(ch.leaf_ptr(OL_NLOOKS - 1).is_ok() && ch.leaves().is_ok());
            assert!(ch.leaf_ptr(OL_NLOOKS).unwrap_err().starts_with(NAME_OL_SHAPE));
            let written = ch.download_leaves_for_gate_test().unwrap().iter().filter(|&&x| x != OL_NONE).count();
            assert_eq!(written, OL_NLOOKS * N, "control: the lookups write every leaf");

            // A repack poisons the leaves of the last record.
            pack_chunk_dev(&mut ch, &inp, &hyper, 0).unwrap();
            assert!(!ch.leaves_ready() && stage_err(ch.leaf_ptr(0)));
            refusals += 1;
            let stale = ch.download_leaves_for_gate_test().unwrap().iter().filter(|&&x| x != OL_NONE).count();
            assert_eq!(stale, 0, "stale leaves after a repack");

            // Error path: every tile at s_T = -10, below the lean domain.
            let mut bad_tiles = A17DevBuf::<i32>::alloc(TILES.len(), true).unwrap();
            bad_tiles.upload_prefix(&[-10; 4]).unwrap();
            let bad_inp = OptLeanInputs { tiles: &bad_tiles, ..din.inputs() };
            let ref_bad = s.rows.iter().filter(|r| lr::pack_param_record(&r.p, &StepIn { hyper: s.hyper, c: s.c, s_t: -10 }).is_err()).count();
            assert!(ref_bad > 0, "the reference refuses s_T = -10");
            lookups_chunk_dev(&mut ch, &inp).unwrap();
            let err = pack_chunk_dev(&mut ch, &bad_inp, &hyper, 0).unwrap_err();
            assert!(err.starts_with(NAME_OL_REFUSED), "{err}");
            let (n_bad, or_bad) = ch.status.read().unwrap();
            assert_eq!(n_bad, ref_bad as u64, "rows refused: GPU vs reference");
            assert_ne!(or_bad & OL_OR_DOMAIN, 0, "reason bits {or_bad:#x}");
            assert!(!ch.is_packed() && all_zero(&ch), "error-path scrub of cells, bridge and leaves");
            assert!(stage_err(ch.col_ptr(0)) && stage_err(ch.bridge_ptr(0)) && stage_err(ch.leaf_ptr(0)));
            refusals += 4;

            // A leafless chunk: pack and check run; lookups and leaf reads refuse.
            let mut bare = OptLeanChunkDev::alloc(plain, false).unwrap();
            pack_chunk_dev(&mut bare, &inp, &hyper, 1).unwrap();
            assert!(lookups_chunk_dev(&mut bare, &inp).unwrap_err().contains("holds no leaves"));
            assert!(bare.is_packed(), "a refused lookup writes nothing and keeps the record");
            check_chunk_dev(&mut bare, &inp, None).unwrap();
            assert!(bare.is_verified() && bare.mont() == Some(true));
            assert!(stage_err(bare.leaf_ptr(0)) && stage_err(bare.leaves()));
            assert!(bare.download_leaves_for_gate_test().is_err());
            refusals += 4;
            let cols = bare.download_cols_for_gate_test().unwrap();
            let mut bad = 0usize;
            for (x, row) in s.rows.iter().enumerate() {
                bad += (0..OL_NCELLS).filter(|&j| cols[j * N + x] != mont(row.rec.cells[j], true)).count();
            }
            assert_eq!(bad, 0, "leafless Montgomery cells vs the reference");

            // Chunk 16: the gain cells 402 and 403 exist only once tied.
            let mut gch = OptLeanChunkDev::alloc(OptLeanGeom::dense(N, SHIFT, Some(GAIN)).unwrap(), false).unwrap();
            assert!(stage_err(gch.col_ptr(OL_NCELLS)) && stage_err(gch.col_ptr(OL_NCELLS_G - 1)) && stage_err(gch.cols()));
            refusals += 3;
            pack_chunk_gain_dev(&mut gch, &inp, &hyper, 0).unwrap();
            assert!(gch.is_tied() && gch.col_ptr(OL_NCELLS).is_ok() && gch.col_ptr(OL_NCELLS_G - 1).is_ok() && gch.cols().is_ok());
            assert!(gch.col_ptr(OL_NCELLS_G).unwrap_err().starts_with(NAME_OL_SHAPE));
            check_chunk_gain_dev(&mut gch, &inp, None).unwrap();
            assert!(gch.is_verified());

            drop(ch);
            drop(bare);
            drop(gch);
            drop(bad_tiles);
            drop(din);
            assert_eq!((scrub_failures(), crate::tv::scale_a17_gpu::scrub_failures()), (0, 0), "scrub failures after the drops");
            eprintln!(
                "[M] OL_GPU_STAGES stage_refusals={refusals} repack_stale_leaves={stale} s_t_m10_n_bad={n_bad}/{ref_bad} \
                 err_scrub_zero=1 leafless_verified=1 leafless_mont_mismatches={bad} gain_ptrs_after_tie=1 scrub_failures=0"
            );
        }

        #[test]
        fn ffi_guards_read_every_argument_in_its_slot() {
            if !device_present() {
                return;
            }
            let s = c16_slice();
            let good = TvOptLeanHyper::from_device_words(&s.hyper.words()).unwrap();
            let din = DevIn::upload(&s);
            let geom = OptLeanGeom::dense(N, SHIFT, Some(GAIN)).unwrap();
            let mut ch = OptLeanChunkDev::alloc(geom, true).unwrap();
            let mut st = OptLeanStatus::new().unwrap();
            let nn = N as c_longlong;
            let su = N as u64;
            let (w, m, v, g) = (din.w.as_ptr(), din.m.as_ptr(), din.v.as_ptr(), din.g.as_ptr());
            let (dm, c, t) = (din.dm.as_ptr(), din.c.as_ptr(), din.tiles.as_ptr() as *const c_int);
            let (cols, bridge) = (ch.d_cols.as_mut_ptr(), ch.d_bridge.as_mut_ptr());
            let leaves = ch.d_leaves.as_mut().unwrap().as_mut_ptr();
            let (nb, orb) = (st.n_bad_ptr(), st.or_bad_ptr());
            let pack = |w: *const u32, h: TvOptLeanHyper, cols: *mut u64, stride: u64, ts: u32, n: c_longlong, mo: c_int| {
                // SAFETY: live device buffers of N rows; guards return before any launch.
                unsafe { zkml_tv_opt_lean_pack_dev(w, m, v, g, dm, c, t, ts, h, cols, stride, bridge, su, nb, orb, n, mo, null_mut()) }
            };
            let mut probes: Vec<(&str, c_int, c_int)> = vec![
                ("pack null w", pack(null(), good, cols, su, SHIFT, nn, 0), -1),
                ("pack n 0", pack(w, good, cols, su, SHIFT, 0, 0), -2),
                ("pack n past 2^19", pack(w, good, cols, (1 << 20) as u64, SHIFT, (OL_MAX_N + 1) as c_longlong, 0), -2),
                ("pack stride < n", pack(w, good, cols, su - 1, SHIFT, nn, 0), -2),
                ("pack tile_shift 32", pack(w, good, cols, su, 32, nn, 0), -2),
                ("pack mont 2", pack(w, good, cols, su, SHIFT, nn, 2), -2),
                ("pack cells over w", pack(w, good, w as *mut u64, su, SHIFT, nn, 0), -2),
            ];
            let bad_words: [(usize, u32); 8] =
                [(0, 0), (1, 0x8000_0000 | 0x3F00_0000), (2, 0x4B80_0000), (3, 0), (4, 0x7F80_0000), (5, 0x3F80_0001), (6, 0x7F80_0000), (7, 0)];
            for (slot, word) in bad_words {
                let mut x = good.words();
                x[slot] = word;
                let h = TvOptLeanHyper { wdfac: x[0], b1: x[1], omb1: x[2], b2: x[3], omb2: x[4], bc2s: x[5], eps: x[6], negstep: x[7] };
                probes.push(("pack hyper slot", pack(w, h, cols, su, SHIFT, nn, 0), -3));
            }
            // SAFETY: as above; every probe below is refused by its host guard.
            unsafe {
                probes.push(("gain off", zkml_tv_opt_lean_gain_dev(cols, su, bridge, su, dm, null_mut(), su, 0, 0, nb, nn, 0, null_mut()), -2));
                probes.push(("gain lo = hi", zkml_tv_opt_lean_gain_dev(cols, su, bridge, su, dm, null_mut(), su, 40, 40, nb, nn, 0, null_mut()), -2));
                probes.push(("gain hi > n", zkml_tv_opt_lean_gain_dev(cols, su, bridge, su, dm, null_mut(), su, 32, su + 1, nb, nn, 0, null_mut()), -2));
                probes.push(("gain null bridge", zkml_tv_opt_lean_gain_dev(cols, su, null_mut(), su, dm, null_mut(), su, 32, 40, nb, nn, 0, null_mut()), -1));
                probes.push(("gain lstride < n", zkml_tv_opt_lean_gain_dev(cols, su, bridge, su, dm, leaves, su - 1, 32, 40, nb, nn, 0, null_mut()), -2));
                let (cc, bc) = (cols as *const u64, bridge as *const u64);
                probes.push((
                    "lookups null leaves",
                    zkml_tv_opt_lean_lookups_gain_dev(cc, su, bc, su, dm, c, t, SHIFT, good, null_mut(), su, nb, nn, 0, 32, 40, null_mut()),
                    -1,
                ));
                probes.push((
                    "lookups lstride < n",
                    zkml_tv_opt_lean_lookups_gain_dev(cc, su, bc, su, dm, c, t, SHIFT, good, leaves, su - 1, nb, nn, 0, 32, 40, null_mut()),
                    -2,
                ));
                probes.push((
                    "lookups null c",
                    zkml_tv_opt_lean_lookups_dev(cc, su, bc, su, dm, null(), t, SHIFT, good, leaves, su, nb, nn, 0, null_mut()),
                    -1,
                ));
                probes.push((
                    "check null n_bad",
                    zkml_tv_opt_lean_check_gain_dev(cc, su, bc, su, dm, c, t, SHIFT, good, null_mut(), null_mut(), null_mut(), nn, 0, 32, 40, null_mut()),
                    -1,
                ));
                let mut hb = good;
                hb.eps = 0x7F80_0000;
                probes.push((
                    "check hyper eps inf",
                    zkml_tv_opt_lean_check_dev(cc, su, bc, su, dm, c, t, SHIFT, hb, nb, null_mut(), null_mut(), nn, 0, null_mut()),
                    -3,
                ));
                probes.push((
                    "check mont 2",
                    zkml_tv_opt_lean_check_gain_dev(cc, su, bc, su, dm, c, t, SHIFT, good, nb, null_mut(), null_mut(), nn, 2, 32, 40, null_mut()),
                    -2,
                ));
                probes.push(("reset null", zkml_tv_opt_lean_reset_dev(null_mut(), null_mut(), null_mut()), -1));
                probes.push(("scrub null", zkml_tv_opt_lean_scrub_dev(null_mut(), 8, null_mut()), -1));
                probes.push(("scrub 0 bytes", zkml_tv_opt_lean_scrub_dev(null_mut(), 0, null_mut()), 0));
            }
            for (what, got, want) in &probes {
                assert_eq!(got, want, "{what}");
            }
            let ok = pack(w, good, cols, su, SHIFT, nn, 0);
            assert_eq!(ok, 0, "the valid pack launches");
            st.finish("probe").unwrap();
            assert_eq!(crate::gpu1to1::k2_ffi::clear_error(), 0, "no CUDA error pending after the probes");
            let refused = probes.iter().filter(|p| p.2 != 0).count();
            eprintln!("OL_GPU_ABI_PROBES probes={} refused={refused} valid_launch=0", probes.len());
            ch.scrub().unwrap();
            drop(ch);
            drop(st);
            drop(din);
            assert_eq!(scrub_failures(), 0);
        }
    }

    fn b3_inputs(n: usize, n_tiles: usize, scat: bool) -> OptLeanB3InputDesc {
        OptLeanB3InputDesc {
            w: buf(n),
            m: buf(n),
            v: buf(n),
            gn: buf(n),
            geg: buf(n),
            scat: scat.then(|| (buf(n), buf(n))),
            dmask: Some(OptLeanBufDesc { len: n, secret: false }),
            off: 0,
            c: buf(1),
            tiles: buf(n_tiles),
            tiles_off: 0,
        }
    }

    #[test]
    fn b3_geometry_and_inputs_refuse_what_the_ffi_refuses() {
        use og::OptForm::{B3Dense, B3Embed, T7};
        let d = OptLeanB3Geom::dense(B3Dense, 64, 4).unwrap();
        assert_eq!((d.ncells(), d.nlooks(), d.ngates(), d.nbridge(), d.n_tiles(), d.k()), (461, 220, 437, 10, 4, 6));
        assert_eq!((d.cols_words(), d.bridge_words(), d.leaves_words(), d.node_words(), d.form_code()), (461 * 64, 640, 220 * 64, 256, 1));
        let e = OptLeanB3Geom::dense(B3Embed, 1 << 18, 13).unwrap();
        assert_eq!((e.ncells(), e.nlooks(), e.ngates(), e.nbridge(), e.n_tiles(), e.form_code()), (529, 251, 497, 11, 32, 2));
        let s = OptLeanB3Geom::new(B3Embed, 64, 72, 67, 69, 4).unwrap();
        assert_eq!((s.cols_words(), s.bridge_words(), s.leaves_words()), (528 * 72 + 64, 10 * 67 + 64, 250 * 69 + 64));
        assert_eq!(OptLeanB3Geom::dense(B3Dense, 2, 0).unwrap().n_tiles(), 2);
        let bad = [
            OptLeanB3Geom::dense(T7, 64, 4),
            OptLeanB3Geom::dense(B3Dense, 1, 0),
            OptLeanB3Geom::dense(B3Dense, 48, 4),
            OptLeanB3Geom::dense(B3Dense, 3, 0),
            OptLeanB3Geom::dense(B3Embed, OL_MAX_N << 1, 14),
            OptLeanB3Geom::new(B3Dense, 64, 63, 64, 64, 4),
            OptLeanB3Geom::new(B3Dense, 64, 64, 63, 64, 4),
            OptLeanB3Geom::new(B3Dense, 64, 64, 64, 63, 4),
            OptLeanB3Geom::new(B3Dense, 64, OL_MAX_STRIDE + 1, 64, 64, 4),
            OptLeanB3Geom::dense(B3Dense, 64, 32),
        ];
        for (i, r) in bad.iter().enumerate() {
            assert!(r.as_ref().unwrap_err().starts_with(NAME_OL_SHAPE), "geometry case {i}");
        }
        assert_eq!(OptLeanB3Geom::dense(B3Dense, OL_MAX_N, 14).unwrap().n_tiles(), 32);

        assert_eq!(validate_b3_inputs("t", &d, &b3_inputs(64, 4, false)), Ok(()));
        assert_eq!(validate_b3_inputs("t", &e, &b3_inputs(1 << 18, 32, true)), Ok(()));
        let mut nodm = b3_inputs(64, 4, false);
        nodm.dmask = None;
        assert_eq!(validate_b3_inputs("t", &d, &nodm), Ok(()), "a null dmask decays every row");
        let mut cases: Vec<(&str, OptLeanB3Geom, OptLeanB3InputDesc, &str)> = vec![
            ("dense with a scatter leg", d, b3_inputs(64, 4, true), NAME_OL_SHAPE),
            ("embedding without one", e, b3_inputs(1 << 18, 32, false), NAME_OL_SHAPE),
        ];
        for k in 0..9 {
            let mut x = b3_inputs(64, 4, true);
            let g = OptLeanB3Geom::dense(B3Embed, 64, 4).unwrap();
            let (gns, gegs) = x.scat.as_mut().unwrap();
            let b = match k {
                0 => &mut x.w,
                1 => &mut x.m,
                2 => &mut x.v,
                3 => &mut x.gn,
                4 => &mut x.geg,
                5 => gns,
                6 => gegs,
                7 => &mut x.c,
                _ => &mut x.tiles,
            };
            b.secret = false;
            cases.push(("public buffer", g, x, NAME_OL_SECRET));
            let mut y = b3_inputs(64, 4, true);
            let (gns, gegs) = y.scat.as_mut().unwrap();
            let b = match k {
                0 => &mut y.w,
                1 => &mut y.m,
                2 => &mut y.v,
                3 => &mut y.gn,
                4 => &mut y.geg,
                5 => gns,
                6 => gegs,
                7 => &mut y.c,
                _ => &mut y.tiles,
            };
            b.len = if k == 7 { 0 } else { b.len - 1 };
            cases.push(("short buffer", g, y, NAME_OL_SHAPE));
        }
        let mut x = b3_inputs(64, 4, false);
        x.dmask = Some(OptLeanBufDesc { len: 63, secret: false });
        cases.push(("dmask short", d, x, NAME_OL_SHAPE));
        let mut x = b3_inputs(64, 4, false);
        x.off = usize::MAX;
        cases.push(("off overflow", d, x, NAME_OL_SHAPE));
        for (what, g, x, name) in &cases {
            let err = validate_b3_inputs("t", g, x).unwrap_err();
            assert!(err.starts_with(name), "{what}: {err}");
        }
        assert_eq!(cases.len(), 22);
    }

    #[cfg(feature = "cuda_kernels")]
    mod gpu_b3 {
        use super::super::b3_fix::{self, gi, B3Fix, B3Frame, LIM};
        use super::super::*;
        use sha2::{Digest, Sha256};
        use std::time::Instant;
        use zkml_reduction::tv::fp32_rne_ref::Refusal;
        use zkml_reduction::tv::gl;
        use zkml_reduction::tv::opt_lean_gates::OptForm;
        use zkml_reduction::tv::opt_lean_ref::{self as lr, B3ParamIn, GradInt, LeanError, LeanRefusal, Site};

        fn device_present() -> bool {
            // SAFETY: no arguments.
            let ok = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !ok {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set but no CUDA device");
                eprintln!("OL_GPU_SKIP no CUDA device");
            }
            ok
        }

        fn mont(x: u64, on: bool) -> u64 {
            if on { gl::mul(x, 0xFFFF_FFFF) } else { x }
        }

        use super::super::b3_fix::{hyper_of, B3Dev as DevB3};

        fn hex(b: &[u8]) -> String {
            b.iter().map(|x| format!("{x:02x}")).collect()
        }

        fn sha<T: Copy>(x: &[T], le: fn(T) -> Vec<u8>) -> String {
            let mut h = Sha256::new();
            for part in x.chunks(1 << 16) {
                h.update(part.iter().flat_map(|&w| le(w)).collect::<Vec<u8>>());
            }
            hex(h.finalize().as_slice())
        }

        /// Cell, bridge, leaf and heap mismatches of a chunk against the
        /// reference, and the SHA-256 of the 4 device spans.
        fn compare(f: &B3Fix, ch: &OptLeanB3ChunkDev, on: bool) -> ([usize; 4], [String; 4]) {
            let g = ch.geom();
            let (n, cs, bs, ls) = (f.n(), g.stride() as usize, g.bstride() as usize, g.lstride() as usize);
            let cols = ch.download_cols_for_gate_test().unwrap();
            let bridge = ch.download_bridge_for_gate_test().unwrap();
            let leaves = ch.download_leaves_for_gate_test().unwrap();
            let node = ch.download_node_for_gate_test().unwrap();
            let sum = |v: Vec<usize>| v.into_iter().sum::<usize>();
            let bad = [
                sum(b3_fix::par_map(g.ncells(), |j| (0..n).filter(|&x| cols[j * cs + x] != mont(f.recs[x].cells[j], on)).count())),
                sum(b3_fix::par_map(n, |x| {
                    let br = f.bridge(x);
                    (0..g.nbridge()).filter(|&k| bridge[k * bs + x] != mont(br[k], on)).count()
                })),
                sum(b3_fix::par_map(g.nlooks(), |j| (0..n).filter(|&x| u64::from(leaves[j * ls + x]) != f.leaves[x][j]).count())),
                (0..2 * n).filter(|&i| node[i] != f.node[i]).count(),
            ];
            let d64 = |w: u64| w.to_le_bytes().to_vec();
            let d32 = |w: u32| w.to_le_bytes().to_vec();
            (bad, [sha(&cols, d64), sha(&bridge, d64), sha(&leaves, d32), sha(&node, d32)])
        }

        /// The FP32 `g` word of row `x` in device cells (CastIn, or GAdd).
        fn dev_g_word(f: &B3Fix, cols: &[u64], cs: usize, x: usize, on: bool) -> u32 {
            let cell = |j: usize| {
                let v = cols[j * cs + x];
                if on { gl::mul(v, gl::inv(0xFFFF_FFFF).unwrap()) } else { v }
            };
            let (sj, s0, len) = match f.gadd {
                Some((s0, len)) => (s0 + 17, s0, len),
                None => (f.castin.0 + 1, f.castin.0, f.castin.1),
            };
            (cell(sj) as u32) << 31 | (cell(s0 + len - 3) as u32) << 23 | cell(s0 + len - 2) as u32
        }

        /// Pack, lookups and check at `mont`; the chunk comes back verified.
        fn run(f: &B3Fix, dev: &DevB3, geom: OptLeanB3Geom, on: bool) -> OptLeanB3ChunkDev {
            let mut ch = OptLeanB3ChunkDev::alloc(geom, true).unwrap();
            let inp = dev.inputs();
            pack_b3_chunk_dev(&mut ch, &inp, &hyper_of(&f.fr), i32::from(on)).unwrap();
            lookups_b3_chunk_dev(&mut ch, &inp).unwrap();
            let mut diag = OptLeanRowDiag::alloc(f.n()).unwrap();
            check_b3_chunk_dev(&mut ch, &inp, Some(&mut diag)).unwrap();
            assert!(ch.is_verified() && ch.mont() == Some(on));
            let (first, flags) = diag.download_for_gate_test(f.n()).unwrap();
            assert!(first.iter().all(|&x| x == OL_NONE) && flags.iter().all(|&x| x == 0), "row diagnostics of an honest chunk");
            ch
        }

        /// The root through `copy_root_dev`, into word 1 of a secret pair.
        fn root_of(ch: &OptLeanB3ChunkDev) -> u32 {
            let mut r = A17DevBuf::<u32>::alloc(2, true).unwrap();
            r.memset_prefix(2, 0xA5).unwrap();
            ch.copy_root_dev(&mut r, 1).unwrap();
            assert_eq!(r.read_secret_for_gate_test(0).unwrap(), 0xA5A5_A5A5, "the root copy writes 1 word");
            r.read_secret_for_gate_test(1).unwrap()
        }

        fn all_zero(ch: &OptLeanB3ChunkDev) -> bool {
            ch.download_cols_for_gate_test().unwrap().iter().all(|&x| x == 0)
                && ch.download_bridge_for_gate_test().unwrap().iter().all(|&x| x == 0)
                && ch.download_leaves_for_gate_test().unwrap().iter().all(|&x| x == 0)
                && ch.download_node_for_gate_test().unwrap().iter().all(|&x| x == 0)
        }

        /// The gate the reference names for `cells[j] ^= 1` on row `x`.
        fn ref_gate(f: &B3Fix, x: usize, j: usize) -> u32 {
            let mut forged = f.recs[x].clone();
            forged.cells[j] ^= 1;
            match lr::check_b3_record_constraints(b3_fix::lr_form(f.fr.form), &forged, &f.fr.ctx(x)) {
                Err(LeanRefusal { site: Site::Gate(_), index, .. }) => index as u32,
                other => panic!("the reference does not refuse cell {j} of row {x} at a gate: {:?}", other.map(|v| v.len())),
            }
        }

        /// Parity of both Montgomery modes, the root, the edge words and 2
        /// planted cell flips caught at the gate the reference names.
        fn k6_parity(form: OptForm, seed: u64, flips: fn(&B3Fix) -> [(usize, usize); 2]) -> String {
            let f = B3Fix::build(form, 6, seed);
            let gates = flips(&f).map(|(x, j)| (x, j, ref_gate(&f, x, j)));
            if !device_present() {
                return String::new();
            }
            let geom = OptLeanB3Geom::dense(form, f.n(), f.fr.shift).unwrap();
            let dev = DevB3::upload(&f.fr, &f.ps);
            let mut edges = 0usize;
            let mut digest = String::new();
            for on in [false, true] {
                let mut ch = run(&f, &dev, geom, on);
                let (bad, d) = compare(&f, &ch, on);
                assert_eq!(bad, [0; 4], "{form:?} mont {on}: cell, bridge, leaf and heap mismatches");
                assert_eq!(root_of(&ch), f.root, "{form:?} mont {on}: root");
                let cols = ch.download_cols_for_gate_test().unwrap();
                for &(x, want) in &f.fr.edge_words() {
                    assert_eq!(dev_g_word(&f, &cols, f.n(), x, on), want, "{form:?} mont {on}: edge row {x}");
                    edges += 1;
                }
                if !on {
                    digest = d.join(",");
                }
                ch.scrub().unwrap();
                assert!(!ch.is_packed() && all_zero(&ch), "{form:?} mont {on}: happy-path scrub");
            }
            for &(x, j, gate) in &gates {
                let mut ch = run(&f, &dev, geom, false);
                ch.xor_cell_word_for_gate_test(j, x, 1).unwrap();
                assert!(!ch.is_verified());
                let mut diag = OptLeanRowDiag::alloc(f.n()).unwrap();
                let err = check_b3_chunk_dev(&mut ch, &dev.inputs(), Some(&mut diag)).unwrap_err();
                assert!(err.starts_with(NAME_OL_REFUSED), "{err}");
                let (first, flags) = diag.download_for_gate_test(f.n()).unwrap();
                assert_eq!(first[x], gate, "{form:?}: GPU first failing gate vs the reference (cell {j}, row {x})");
                assert_ne!(flags[x] & OL_RF_GATE, 0);
                assert!((0..f.n()).filter(|&y| y != x).all(|y| first[y] == OL_NONE && flags[y] == 0), "only row {x} flagged");
                assert!(!ch.is_packed() && all_zero(&ch), "error-path scrub");
            }
            drop(dev);
            assert_eq!(scrub_failures(), 0);
            let g: Vec<String> = gates.iter().map(|(x, j, g)| format!("{x}:{j}:{g}")).collect();
            format!(
                "rows={} cells={} leaves={} gates={} bridge={} modes=2 mismatches=0 root={:#010x} edge_words={edges} \
                 flips_caught={}/2 flips(row:cell:gate)={} sha256={digest}",
                f.n(),
                geom.ncells(),
                geom.nlooks(),
                geom.ngates(),
                geom.nbridge(),
                f.root,
                gates.len(),
                g.join(","),
            )
        }

        /// Flips: the CastIn `mag` cell of row 6, the Tree `l_f` cell of row 2.
        #[test]
        fn b3_dense_k6_parity_heap_root_edges_and_flips() {
            let line = k6_parity(OptForm::B3Dense, 0xB3D0_0006, |f| [(6, f.castin.0 + 2), (2, f.tree.0 + 1)]);
            if !line.is_empty() {
                eprintln!("[M] OL_B3_DENSE_K6 {line}");
            }
        }

        /// Flips: the CastInS `mag` cell of row 6, the Tree `l_f` cell of row 2.
        #[test]
        fn b3_embed_k6_parity_scatter_leg_signed_zeros_and_flips() {
            let line = k6_parity(OptForm::B3Embed, 0xB3E0_0006, |f| [(6, f.castin.0 + f.castin.1 + 2), (2, f.tree.0 + 1)]);
            if !line.is_empty() {
                eprintln!("[M] OL_B3_EMBED_K6 {line}");
            }
        }

        fn reason_bit(e: &LeanError) -> u32 {
            match e {
                LeanError::Domain(_) => OL_OR_DOMAIN,
                LeanError::Witness(_) => OL_OR_WITNESS,
                LeanError::Fp32(Refusal::CastRange) => OL_OR_CAST,
                LeanError::Fp32(Refusal::NanOrInf) => OL_OR_NANINF,
                LeanError::Fp32(Refusal::Overflow) => OL_OR_OVERFLOW,
                other => panic!("no reason bit for {other:?}"),
            }
        }

        /// Pack `ps` on device; the refusal, `(n_bad, or_bad)` and a clean scrub.
        fn refused(fr: &B3Frame, ps: &[B3ParamIn]) -> (u64, u32) {
            let geom = OptLeanB3Geom::dense(fr.form, fr.n, fr.shift).unwrap();
            let dev = DevB3::upload(fr, ps);
            let mut ch = OptLeanB3ChunkDev::alloc(geom, true).unwrap();
            let err = pack_b3_chunk_dev(&mut ch, &dev.inputs(), &hyper_of(fr), 0).unwrap_err();
            assert!(err.starts_with(NAME_OL_REFUSED), "{err}");
            let st = ch.status.read().unwrap();
            assert!(!ch.is_packed() && all_zero(&ch), "error-path scrub");
            st
        }

        #[test]
        fn b3_refusals_match_the_reference_and_scrub() {
            if !device_present() {
                return;
            }
            let row = 6usize;
            let mut seen = 0usize;
            for form in [OptForm::B3Dense, OptForm::B3Embed] {
                let fr = B3Frame::new(form, 6, 0xBAD0 + form as u64);
                let ps = fr.draw(0xBAD0 + form as u64);
                let mut cases: Vec<(&str, GradInt, bool)> = vec![
                    ("N = 2^62", GradInt { n: 1 << 62, e_g: -70 }, false),
                    ("N = -2^62", gi(-(1i64 << 62), -70), false),
                    ("N = p", GradInt { n: gl::P, e_g: -70 }, false),
                    ("N = 2^64 - 1", GradInt { n: u64::MAX, e_g: -70 }, false),
                    ("e_G = 513", gi(5, 513), false),
                    ("e_G = -513", gi(5, -513), false),
                    ("e_G = i32::MIN", gi(5, i32::MIN), false),
                    ("N 2^e_G = 2^128", gi(1 << 61, 67), false),
                    ("N 2^e_G = LIM 2^100", gi(LIM, 100), false),
                    ("g^2 = 2^128", gi(1, 64), false),
                ];
                if form == OptForm::B3Embed {
                    cases.extend([
                        ("scatter N = 2^62", GradInt { n: 1 << 62, e_g: -70 }, true),
                        ("scatter N = -2^62", gi(-(1i64 << 62), -70), true),
                        ("scatter e_G = 600", gi(5, 600), true),
                        ("scatter N 2^e_G = 2^130", gi(1 << 61, 69), true),
                    ]);
                }
                for (what, leg, on_scat) in cases {
                    let mut bad = ps.clone();
                    if on_scat {
                        bad[row].g_scat = Some(leg);
                    } else {
                        bad[row].g = leg;
                    }
                    let e = lr::pack_b3_record(&bad[row], (0, 0), &fr.st(row)).err().unwrap_or_else(|| panic!("{what}: the reference packs it"));
                    let want = reason_bit(&e);
                    assert!(matches!(lr::pack_b3_chunk(&bad, |x| fr.st(x)), Err((x, _)) if x == row), "{what}: chunk refusal row");
                    let (n_bad, or_bad) = refused(&fr, &bad);
                    // An overflowed leaf also refuses its heap ancestors.
                    let most = if want == OL_OR_OVERFLOW { 1 + fr.k as u64 } else { 1 };
                    assert!((1..=most).contains(&n_bad), "{form:?} {what}: {n_bad} rows refused ({e:?}, reasons {or_bad:#x})");
                    assert_ne!(or_bad & want, 0, "{form:?} {what}: want bit {want:#x} for {e:?}, got {or_bad:#x}");
                    eprintln!("OL_B3_REFUSAL form={form:?} case={what:?} ref={e:?} n_bad={n_bad} or={or_bad:#x}");
                    seen += 1;
                }
            }

            // Heap overflow: leaf squares 2^126; nodes of 4 leaves overflow.
            let fr = B3Frame::new(OptForm::B3Dense, 6, 0xBAD9);
            let ps = fr.draw_with(0xBAD9, &|_, _| (gi(1, 63), None));
            let n = fr.n;
            let sq = |e: u32| e << 23;
            let over = (n / 4..n / 2).filter(|&x| lr::pack_b3_record(&ps[x], (sq(254), sq(254)), &fr.st(x)).is_err()).count();
            assert_eq!(over, n / 4, "the reference refuses each node of 4 leaves");
            assert!(lr::pack_b3_record(&ps[n / 2], (sq(253), sq(253)), &fr.st(n / 2)).is_ok(), "control: a node of 2 leaves packs");
            assert!(matches!(lr::pack_b3_chunk(&ps, |x| fr.st(x)), Err((_, LeanError::Fp32(Refusal::Overflow)))));
            let (n_bad, or_bad) = refused(&fr, &ps);
            assert!(n_bad >= over as u64 && n_bad < n as u64, "heap overflow rows {n_bad}, reference {over}");
            assert_ne!(or_bad & OL_OR_OVERFLOW, 0, "reasons {or_bad:#x}");
            assert_eq!(scrub_failures(), 0);
            eprintln!("[M] OL_B3_REFUSALS cases={seen} refused={seen}/{seen} heap_overflow_rows={n_bad} ref_overflow_nodes={over} or={or_bad:#x}");
        }

        fn stage_err<T>(r: Result<T, String>) -> bool {
            r.is_err_and(|e| e.starts_with(NAME_OL_STAGE))
        }

        #[test]
        fn b3_stage_gates_root_copy_repack_strides_and_leafless_chunk() {
            let f = B3Fix::build(OptForm::B3Dense, 6, 0xB3D0_0016);
            if !device_present() {
                return;
            }
            let h = hyper_of(&f.fr);
            let geom = OptLeanB3Geom::dense(OptForm::B3Dense, f.n(), f.fr.shift).unwrap();
            let dev = DevB3::upload(&f.fr, &f.ps);
            let inp = dev.inputs();
            let mut refusals = 0usize;
            let mut ch = OptLeanB3ChunkDev::alloc(geom, true).unwrap();
            let mut root = A17DevBuf::<u32>::alloc(1, true).unwrap();
            let before = [
                stage_err(ch.col_ptr(0)),
                stage_err(ch.bridge_ptr(0)),
                stage_err(ch.leaf_ptr(0)),
                stage_err(ch.cols()),
                stage_err(ch.bridge()),
                stage_err(ch.leaves()),
                stage_err(ch.copy_root_dev(&mut root, 0)),
                lookups_b3_chunk_dev(&mut ch, &inp).is_err_and(|e| e.contains("not packed")),
                check_b3_chunk_dev(&mut ch, &inp, None).is_err_and(|e| e.contains("not packed")),
            ];
            assert!(before.iter().all(|&b| b), "before the pack: {before:?}");
            refusals += before.len();
            pack_b3_chunk_dev(&mut ch, &inp, &h, 0).unwrap();
            assert!(ch.col_ptr(OL_B3D_NCELLS - 1).is_ok() && ch.bridge_ptr(OL_NBRIDGE - 1).is_ok());
            assert!(ch.col_ptr(OL_B3D_NCELLS).unwrap_err().starts_with(NAME_OL_SHAPE));
            assert!(ch.bridge_ptr(og::BR_G_SCAT).unwrap_err().starts_with(NAME_OL_SHAPE), "no scatter column off the embedding");
            assert!(stage_err(ch.leaf_ptr(0)) && stage_err(ch.leaves()));
            let mut public = A17DevBuf::<u32>::alloc(1, false).unwrap();
            assert!(ch.copy_root_dev(&mut public, 0).unwrap_err().starts_with(NAME_OL_SECRET));
            assert!(ch.copy_root_dev(&mut root, 1).unwrap_err().starts_with(NAME_OL_SHAPE));
            refusals += 6;
            ch.copy_root_dev(&mut root, 0).unwrap();
            assert_eq!(root.read_secret_for_gate_test(0).unwrap(), f.root);
            lookups_b3_chunk_dev(&mut ch, &inp).unwrap();
            assert!(ch.leaf_ptr(OL_B3D_NLOOKS - 1).is_ok() && ch.leaf_ptr(OL_B3D_NLOOKS).unwrap_err().starts_with(NAME_OL_SHAPE));
            let written = ch.download_leaves_for_gate_test().unwrap().iter().filter(|&&x| x != OL_NONE).count();
            assert_eq!(written, OL_B3D_NLOOKS * f.n(), "control: the lookups write every leaf");
            pack_b3_chunk_dev(&mut ch, &inp, &h, 0).unwrap();
            assert!(!ch.leaves_ready() && stage_err(ch.leaf_ptr(0)));
            let stale = ch.download_leaves_for_gate_test().unwrap().iter().filter(|&&x| x != OL_NONE).count();
            assert_eq!(stale, 0, "stale leaves after a repack");
            refusals += 1;

            let scat = Some((&dev.gn, &dev.geg));
            let with_scat = OptLeanB3Inputs { scat, ..dev.inputs() };
            assert!(pack_b3_chunk_dev(&mut ch, &with_scat, &h, 0).unwrap_err().starts_with(NAME_OL_SHAPE));
            let egeom = OptLeanB3Geom::dense(OptForm::B3Embed, f.n(), f.fr.shift).unwrap();
            let mut ech = OptLeanB3ChunkDev::alloc(egeom, false).unwrap();
            assert!(pack_b3_chunk_dev(&mut ech, &inp, &h, 0).unwrap_err().starts_with(NAME_OL_SHAPE));
            refusals += 2;

            let mut bare = OptLeanB3ChunkDev::alloc(geom, false).unwrap();
            pack_b3_chunk_dev(&mut bare, &inp, &h, 1).unwrap();
            assert!(lookups_b3_chunk_dev(&mut bare, &inp).unwrap_err().contains("holds no leaves"));
            assert!(bare.is_packed());
            check_b3_chunk_dev(&mut bare, &inp, None).unwrap();
            assert!(bare.is_verified() && bare.mont() == Some(true));
            assert!(stage_err(bare.leaves()) && bare.download_leaves_for_gate_test().is_err());
            refusals += 3;

            let (cs, bs, ls) = (f.n() + 8, f.n() + 3, f.n() + 5);
            let pgeom = OptLeanB3Geom::new(OptForm::B3Dense, f.n(), cs as u64, bs as u64, ls as u64, f.fr.shift).unwrap();
            let pch = run(&f, &dev, pgeom, false);
            let (bad, _) = compare(&f, &pch, false);
            assert_eq!(bad, [0; 4], "padded strides");
            drop((ch, ech, bare, pch, root, public));
            drop(dev);
            assert_eq!((scrub_failures(), crate::tv::scale_a17_gpu::scrub_failures()), (0, 0));
            eprintln!("[M] OL_B3_STAGES stage_refusals={refusals} root_copy=1 repack_stale_leaves={stale} strides={cs}/{bs}/{ls} mismatches=0");
        }

        #[test]
        fn b3_ffi_guards_read_every_argument_in_its_slot() {
            if !device_present() {
                return;
            }
            let fr = B3Frame::new(OptForm::B3Dense, 6, 0xF1);
            let ps = fr.draw(0xF1);
            let good = hyper_of(&fr);
            let dev = DevB3::upload(&fr, &ps);
            let geom = OptLeanB3Geom::dense(OptForm::B3Dense, fr.n, fr.shift).unwrap();
            let mut ch = OptLeanB3ChunkDev::alloc(geom, true).unwrap();
            let mut st = OptLeanStatus::new().unwrap();
            let (nn, su, sh) = (fr.n as c_longlong, fr.n as u64, fr.shift);
            let (w, m, v) = (dev.w.as_ptr(), dev.m.as_ptr(), dev.v.as_ptr());
            let (gn, geg) = (dev.gn.as_ptr(), dev.geg.as_ptr() as *const c_int);
            let (dm, c, t) = (dev.dm.as_ptr(), dev.c.as_ptr(), dev.tiles.as_ptr() as *const c_int);
            let (cols, bridge, node) = (ch.d_cols.as_mut_ptr(), ch.d_bridge.as_mut_ptr(), ch.d_node.as_mut_ptr());
            let leaves = ch.d_leaves.as_mut().unwrap().as_mut_ptr();
            let (nb, orb) = (st.n_bad_ptr(), st.or_bad_ptr());
            let pack = |fm: c_int, w: *const u32, gns: *const u64, gegs: *const c_int, cols: *mut u64, node: *mut u32, n: c_longlong, mo: c_int, h: TvOptLeanHyper| {
                // SAFETY: live 64-row buffers; guards return before a launch.
                unsafe {
                    zkml_tv_opt_lean_pack_b3_dev(fm, w, m, v, gn, geg, gns, gegs, dm, c, t, sh, h, cols, su, bridge, su, node, nb, orb, n, mo, null_mut())
                }
            };
            let mut hb = good;
            hb.eps = 0x7F80_0000;
            let mut probes: Vec<(&str, c_int, c_int)> = vec![
                ("pack null w", pack(1, null(), null(), null(), cols, node, nn, 0, good), -1),
                ("pack null node", pack(1, w, null(), null(), cols, null_mut(), nn, 0, good), -1),
                ("pack embed null gns", pack(2, w, null(), geg, cols, node, nn, 0, good), -1),
                ("pack form 0", pack(0, w, null(), null(), cols, node, nn, 0, good), -2),
                ("pack form 3", pack(3, w, null(), null(), cols, node, nn, 0, good), -2),
                ("pack dense with gns", pack(1, w, gn, geg, cols, node, nn, 0, good), -2),
                ("pack n 1", pack(1, w, null(), null(), cols, node, 1, 0, good), -2),
                ("pack n 48", pack(1, w, null(), null(), cols, node, 48, 0, good), -2),
                ("pack n past 2^19", pack(1, w, null(), null(), cols, node, (OL_MAX_N << 1) as c_longlong, 0, good), -2),
                ("pack mont 2", pack(1, w, null(), null(), cols, node, nn, 2, good), -2),
                ("pack heap over cells", pack(1, w, null(), null(), cols, cols as *mut u32, nn, 0, good), -2),
                ("pack heap over w", pack(1, w, null(), null(), cols, w as *mut u32, nn, 0, good), -2),
                ("pack hyper eps inf", pack(1, w, null(), null(), cols, node, nn, 0, hb), -3),
            ];
            let (cc, bc) = (cols as *const u64, bridge as *const u64);
            // SAFETY: as above; every probe below is refused by its host guard.
            unsafe {
                probes.push(("root null", zkml_tv_opt_lean_b3_root_dev(null(), node, null_mut()), -1));
                probes.push(("root over node 1", zkml_tv_opt_lean_b3_root_dev(node, node.add(1), null_mut()), -2));
                probes.push((
                    "lookups form 0",
                    zkml_tv_opt_lean_lookups_b3_dev(0, cc, su, bc, su, dm, c, t, sh, good, leaves, su, nb, nn, 0, null_mut()),
                    -2,
                ));
                probes.push((
                    "lookups null leaves",
                    zkml_tv_opt_lean_lookups_b3_dev(1, cc, su, bc, su, dm, c, t, sh, good, null_mut(), su, nb, nn, 0, null_mut()),
                    -1,
                ));
                probes.push((
                    "lookups lstride < n",
                    zkml_tv_opt_lean_lookups_b3_dev(1, cc, su, bc, su, dm, c, t, sh, good, leaves, su - 1, nb, nn, 0, null_mut()),
                    -2,
                ));
                probes.push((
                    "check form 3",
                    zkml_tv_opt_lean_check_b3_dev(3, cc, su, bc, su, dm, c, t, sh, good, nb, null_mut(), null_mut(), nn, 0, null_mut()),
                    -2,
                ));
                probes.push((
                    "check null n_bad",
                    zkml_tv_opt_lean_check_b3_dev(1, cc, su, bc, su, dm, c, t, sh, good, null_mut(), null_mut(), null_mut(), nn, 0, null_mut()),
                    -1,
                ));
                probes.push((
                    "check hyper eps inf",
                    zkml_tv_opt_lean_check_b3_dev(1, cc, su, bc, su, dm, c, t, sh, hb, nb, null_mut(), null_mut(), nn, 0, null_mut()),
                    -3,
                ));
            }
            for (what, got, want) in &probes {
                assert_eq!(got, want, "{what}");
            }
            assert_eq!(pack(1, w, null(), null(), cols, node, nn, 0, good), 0, "the valid pack launches");
            st.finish("probe").unwrap();
            assert_eq!(crate::gpu1to1::k2_ffi::clear_error(), 0, "no CUDA error pending after the probes");
            let refused = probes.iter().filter(|p| p.2 != 0).count();
            eprintln!("[M] OL_B3_ABI_PROBES probes={} refused={refused} valid_launch=0", probes.len());
            ch.scrub().unwrap();
            drop((ch, st, dev));
            assert_eq!(scrub_failures(), 0);
        }

        #[test]
        #[ignore = "dense k = 19 and embedding k = 18 chunks, about 8 GB of host memory: run on an H100 box"]
        fn b3_full_chunks_dense_k19_embed_k18_parity_and_digests() {
            if !device_present() {
                return;
            }
            for (form, k, seed) in [(OptForm::B3Dense, 19usize, 0xB3D0_0019u64), (OptForm::B3Embed, 18, 0xB3E0_0018)] {
                let t0 = Instant::now();
                let f = B3Fix::build(form, k, seed);
                let ref_s = t0.elapsed().as_secs_f64();
                let geom = OptLeanB3Geom::dense(form, f.n(), f.fr.shift).unwrap();
                let dev = DevB3::upload(&f.fr, &f.ps);
                for on in [false, true] {
                    let ch = run(&f, &dev, geom, on);
                    let (bad, d) = compare(&f, &ch, on);
                    assert_eq!(bad, [0; 4], "{form:?} k {k} mont {on}: cell, bridge, leaf and heap mismatches");
                    assert_eq!(root_of(&ch), f.root, "{form:?} k {k} mont {on}: root");
                    eprintln!(
                        "[M] OL_B3_FULL form={form:?} k={k} rows={} mont={} mismatches=0 root={:#010x} ref_build_s={ref_s:.1} \
                         sha256_cols={} sha256_bridge={} sha256_leaves={} sha256_heap={}",
                        f.n(),
                        u8::from(on),
                        f.root,
                        d[0],
                        d[1],
                        d[2],
                        d[3]
                    );
                }
            }
            assert_eq!(scrub_failures(), 0);
        }

        fn median(mut v: Vec<f64>) -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
        }

        #[test]
        #[ignore = "wall time of the 19 B.3 chunks of Llama Nano 8M: run on an idle H100"]
        fn b3_timing_19_chunks_pack_heap_lookups_check() {
            if !device_present() {
                return;
            }
            let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
            let mut rows: Vec<(OptForm, f64, f64, f64)> = Vec::new();
            for (form, k, chunks) in [(OptForm::B3Embed, 18usize, 4usize), (OptForm::B3Dense, 19, 15)] {
                let fr = B3Frame::new(form, k, 0x7130 + k as u64);
                let ps = fr.draw(0x7130 + k as u64);
                let dev = DevB3::upload(&fr, &ps);
                let geom = OptLeanB3Geom::dense(form, fr.n, fr.shift).unwrap();
                let mut ch = OptLeanB3ChunkDev::alloc(geom, true).unwrap();
                let inp = dev.inputs();
                let h = hyper_of(&fr);
                pack_b3_chunk_dev(&mut ch, &inp, &h, 0).unwrap();
                lookups_b3_chunk_dev(&mut ch, &inp).unwrap();
                check_b3_chunk_dev(&mut ch, &inp, None).unwrap();
                for _ in 0..chunks {
                    let t = Instant::now();
                    pack_b3_chunk_dev(&mut ch, &inp, &h, 0).unwrap();
                    let tp = ms(t);
                    let t = Instant::now();
                    lookups_b3_chunk_dev(&mut ch, &inp).unwrap();
                    let tl = ms(t);
                    let t = Instant::now();
                    check_b3_chunk_dev(&mut ch, &inp, None).unwrap();
                    let tc = ms(t);
                    assert!(ch.is_verified());
                    eprintln!("OL_B3_CHUNK form={form:?} k={k} pack_heap_ms={tp:.3} lookups_ms={tl:.3} check_ms={tc:.3}");
                    rows.push((form, tp, tl, tc));
                }
            }
            assert_eq!(rows.len(), 19);
            let col = |i: usize| median(rows.iter().map(|r| [r.1, r.2, r.3][i]).collect());
            let sum = |i: usize| rows.iter().map(|r| [r.1, r.2, r.3][i]).sum::<f64>();
            eprintln!(
                "[M] OL_B3_TIMING chunks=19 (4 embed k=18, 15 dense k=19) mont=0 median_ms pack_heap={:.3} lookups={:.3} \
                 check={:.3} total_ms pack_heap={:.1} lookups={:.1} check={:.1}",
                col(0),
                col(1),
                col(2),
                sum(0),
                sum(1),
                sum(2)
            );
            assert_eq!(scrub_failures(), 0);
        }
    }

    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    mod gpu_a17 {
        use super::super::*;
        use zkml_reduction::tv::a17_opt19_arm as a17;

        fn device_present() -> bool {
            // SAFETY: no arguments.
            let ok = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !ok {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set but no CUDA device");
                eprintln!("OL_GPU_SKIP no CUDA device");
            }
            ok
        }

        fn rng(seed: &mut u64) -> u64 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        }

        /// GPU chunk cells and O_tail cells equal the reference packers, on a
        /// zero tile, a duplicate max, sign bits and a tensor at -9; a NaN
        /// word and an Inf slot are refused.
        #[test]
        fn a17_gpu_cells_equal_the_reference() {
            if !device_present() {
                return;
            }
            assert_eq!((A17_OT_ROWS_G, A17_OT_CELLS_G), (a17::A17_OT_ROWS, a17::A17_OT_CELLS));
            let (ts, nt) = (8u32, 16usize);
            let (len, n) = (1usize << ts, nt << ts);
            let mut seed = 0xA17C_0001u64;
            let mut w: Vec<u32> = (0..n)
                .map(|_| (((rng(&mut seed) % 30 + 110) << 23) as u32 | (rng(&mut seed) as u32 & 0x7F_FFFF)) | ((rng(&mut seed) as u32 & 1) << 31))
                .collect();
            w[..len].iter_mut().enumerate().for_each(|(i, x)| *x = ((i & 1) as u32) << 31);
            w[len + 3] = 0x7F00_0001;
            w[len + 200] = 0xFF00_0001;
            w[3 * len - 1] = 0x7F7F_FFFF;
            let at = A17ChunkAt { sel: 0, lo: n, hi: 2 * n, amax: 3 * n };
            let mut dw = A17DevBuf::<u32>::alloc(n, true).unwrap();
            dw.upload_prefix(&w).unwrap();
            let mut cb = A17DevBuf::<u64>::alloc(3 * n + nt, true).unwrap();
            let mut ao = A17DevBuf::<u32>::alloc(a17::A17_OT_ROWS, true).unwrap();
            ao.memset_prefix(a17::A17_OT_ROWS, 0).unwrap();
            a17_pack_chunk_dev(&dw, ts, nt, &mut cb, at, &mut ao, 64).unwrap();
            let mut c = vec![0u64; 3 * n + nt];
            cb.download_secret_for_gate_test(&mut c).unwrap();
            let mut o = vec![0u32; a17::A17_OT_ROWS];
            ao.download_secret_for_gate_test(&mut o).unwrap();
            let (rows, amax) = a17::pack_a17_chunk(&w, nt.trailing_zeros()).unwrap();
            assert_eq!(rows.len(), n);
            let mut n_cells = 0usize;
            for (r, x) in rows.iter().enumerate() {
                assert_eq!((c[r], c[n + r], c[2 * n + r]), (x.sel, x.gap_lo, x.gap_hi), "row {r}");
                n_cells += 3;
            }
            for t in 0..nt {
                assert_eq!((c[3 * n + t], o[64 + t]), (u64::from(amax[t]), amax[t]), "tile {t}");
            }
            assert_eq!((c[len + 3], c[len + 200]), (1, 0), "the first max row is selected");
            w[5 * len + 9] = 0x7FC0_0000;
            dw.upload_prefix(&w).unwrap();
            let e = a17_pack_chunk_dev(&dw, ts, nt, &mut cb, at, &mut ao, 64).unwrap_err();
            assert!(e.contains(NAME_OL_REFUSED), "{e}");
            cb.download_secret_for_gate_test(&mut c).unwrap();
            assert!(c[..3 * n].iter().all(|&x| x == u64::MAX), "refused cells are poisoned");

            let rows_ot = a17::A17_OT_ROWS;
            let mut keys = vec![0u32; rows_ot];
            let mut map = vec![None; rows_ot];
            let mut st = vec![0i64; rows_ot];
            for k in 0..57usize {
                let ntl = 1 + (rng(&mut seed) % 16) as usize;
                for t in 0..ntl {
                    let slot = 32 * k + t;
                    map[slot] = Some(k as u8);
                    keys[slot] = match k {
                        1 => 0,
                        2 => [0x4360_0000, 0x4300_0001][t % 2],
                        3 => 0x7E70_0000 | if t == 0 { 0x0F_FFFF } else { 0 },
                        _ => (((rng(&mut seed) % 40 + 100) << 23) as u32) | (rng(&mut seed) as u32 & 0x7F_FFFF),
                    };
                    st[slot] = if k == 3 { -9 } else { (rng(&mut seed) % 135) as i64 - 8 };
                }
            }
            for (s, k) in keys.iter_mut().enumerate() {
                if map[s].is_none() {
                    *k = (rng(&mut seed) as u32 & 0x7FFF_FFFF) % 0x7F80_0000;
                }
            }
            let mut dk = A17DevBuf::<u32>::alloc(rows_ot, true).unwrap();
            dk.upload_prefix(&keys).unwrap();
            let base = 5usize;
            let mut ot = A17DevBuf::<u64>::alloc(base + 11 * rows_ot, true).unwrap();
            a17_pack_otail_dev(&dk, &st, &map, &mut ot, base).unwrap();
            let mut got = vec![0u64; base + 11 * rows_ot];
            ot.download_secret_for_gate_test(&mut got).unwrap();
            let want = a17::pack_a17_otail(&keys, &st, &map, a17::A17_GRAIN_D32).unwrap();
            let (mut n_w, mut n_z) = (0, 0);
            for (s, cells) in want.iter().enumerate() {
                for (j, &x) in cells.iter().enumerate() {
                    assert_eq!(got[base + j * rows_ot + s], x, "slot {s} cell {j}");
                    n_cells += 1;
                }
                n_w += usize::from(cells[a17::OTC_W] != 0);
                n_z += usize::from(cells[a17::OTC_Z] != 0);
            }
            assert!(n_w == 1 && n_z > 0, "a -9 tensor and a zero tensor are covered");
            keys[32 * 7] = 0x7F80_0000;
            dk.upload_prefix(&keys).unwrap();
            assert!(a17_pack_otail_dev(&dk, &st, &map, &mut ot, base).is_err(), "an Inf slot is refused");
            eprintln!("[M] A17_GPU_PARITY cells={n_cells} tiles={nt} slots={rows_ot} refusals=2/2");
            assert_eq!(scrub_failures(), 0);
        }
    }
}
