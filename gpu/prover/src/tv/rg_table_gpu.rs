//! Stage C.2 shared RG table: GPU FFI wrapper of `cuda/tv/rg_table.cu` (the
//! LogUp leaves of the RG lookups, their table indices and multiplicities,
//! and the 2^25 table leaves). Author: Deepak Buddha.
//!
//! CPU twin: `zkml_reduction::tv::opt_lean_gates` (`RgLookupSpec::fold`,
//! `rg_check`, `rg_tuple_table_entries`). The leaves feed
//! `zkml_e1ft_prove_masked` as they are: 6 canonical words (p, q) per leaf,
//! GF(p^3) coordinate 0 first, tree-major (tree j at `j * ostride`), pads
//! (0, 1).
//!
//! Security and privacy invariants at this boundary:
//! - Device first (L-072): no host fallback; no witness word leaves the device.
//! - R-SC1, R-SC2: sizes, strides and grids come from the public descriptor
//!   and shapes only; the one host branch on a secret-derived value is the
//!   abort on a nonzero off-table count.
//! - R-SC3: the cell, clip and scale inputs and every leaf, index,
//!   multiplicity and table buffer must be secret (`A17DevBuf::is_secret`).
//!   Any stage error and every drop drain stream 0 and scrub with
//!   `zkml_tv_rg_scrub_dev`, then each `A17DevBuf` zeroes itself on free. A
//!   failed scrub bumps the sticky [`rg_scrub_failures`] counter.
//! - Fail closed: each stage poisons its outputs first; an honest stage
//!   refuses any off-table leaf and scrubs what it wrote.
//! - R-SC5 (constant flow) is a property of the sealed kernels; the
//!   multiplicity atomics stay under open condition OC6.

#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
#[cfg(feature = "cuda_kernels")]
use std::marker::PhantomData;
#[cfg(feature = "cuda_kernels")]
use std::os::raw::{c_int, c_longlong, c_ulonglong};
#[cfg(feature = "cuda_kernels")]
use std::ptr::{null, null_mut};
#[cfg(feature = "cuda_kernels")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "cuda_kernels")]
use crate::tv::scale_a17_gpu::{A17DevBuf, A17DevWord};
use zkml_reduction::fasr_next::field::{canon, ChallengeField};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::opt_lean_gates::{self as og, RgKind, RgLookupSpec, RgTag};

/// Table entries, words per leaf and the lookup and term caps of the kernel.
pub const RG_NTAB: usize = 1 << 25;
pub const RG_LEAF_WORDS: usize = 6;
pub const RG_MAX_LOOK: usize = 1024;
pub const RG_MAX_KEY_TERMS: usize = 16;
/// The key term cap of a B.3 form (its widest key has 8 terms).
pub const RG_MAX_KEY_TERMS_B3: usize = 8;
/// Circuit atoms without and with the chunk-16 gain tie (gsm 416, gpe 417).
pub const RG_NATOMS: usize = 416;
pub const RG_NATOMS_G: usize = 418;
/// Cell columns read without and with the gain tie.
pub const RG_NCELLS: usize = 402;
pub const RG_NCELLS_G: usize = 404;
pub const RG_NBRIDGE: usize = 10;
/// Region 0 (`[0, 2^24)`), the tuple block offset in region 1, its entries.
pub const RG_R0: u64 = 1 << 24;
pub const RG_TOFF: u64 = 12_608_512;
pub const RG_NTUPLE: usize = 691;
/// The B.3 tuple block: the 691 entries of T7, then the 64 of D63 (tag 10).
pub const RG_NTUPLE_B3: usize = 755;
pub const RG_NTAGS_B3: usize = 11;
/// Leaf stride (the tree size of `e1_ft`) bounds and the row and stride caps.
pub const RG_MIN_OSTRIDE: u64 = 256;
pub const RG_MAX_N: usize = 1 << 19;
pub const RG_MAX_STRIDE: u64 = 1 << 40;
/// Table index of a leaf off its table.
pub const RG_NONE: u32 = u32::MAX;
/// Descriptor kinds of `struct ZkmlTvRgDesc`.
pub const RG_KIND_RANGE: u32 = 0;
pub const RG_KIND_QBOUND: u32 = 1;
pub const RG_KIND_TUPLE: u32 = 2;

const _: () = assert!(RG_NATOMS == og::N_ATOMS && RG_NATOMS_G == og::N_ATOMS + og::N_GAIN_CELLS);
const _: () = assert!(RG_NCELLS == og::N_CELLS && RG_NCELLS_G == og::N_CELLS + og::N_GAIN_CELLS);
const _: () = assert!(RG_NBRIDGE == og::N_BRIDGE && RG_TOFF + RG_NTUPLE as u64 <= og::RG_REGION1_ENTRIES);
const _: () = assert!(RG_R0 + og::RG_REGION1_ENTRIES <= RG_NTAB as u64);
const _: () = assert!(RG_NTUPLE_B3 as u64 <= og::RG_TUPLE_BLOCK && RG_NTAGS_B3 == og::RgTag::ALL_B3.len());
const _: () = assert!(og::RgTag::ALL.len() + 1 == RG_NTAGS_B3);

/// The `form` word of the RG FFI: 0 T7, 1 B.3 dense, 2 B.3 tied embedding.
pub fn rg_form_code(form: og::OptForm) -> i32 {
    match form {
        og::OptForm::T7 => 0,
        og::OptForm::B3Dense => 1,
        og::OptForm::B3Embed => 2,
    }
}

/// Tuple entries of the table of `form`: 691 (T7) or 755 (B.3).
pub fn rg_ntuple(form: og::OptForm) -> usize {
    if form == og::OptForm::T7 { RG_NTUPLE } else { RG_NTUPLE_B3 }
}

/// Refusal prefixes of the wrapper.
pub const NAME_RG_GPU: &str = "RG_GPU";
pub const NAME_RG_DESC: &str = "RG_GPU_DESC";
pub const NAME_RG_SHAPE: &str = "RG_GPU_SHAPE";
pub const NAME_RG_SECRET: &str = "RG_GPU_SECRET";
pub const NAME_RG_REFUSED: &str = "RG_GPU_REFUSED";
pub const NAME_RG_STAGE: &str = "RG_GPU_STAGE";
pub const NAME_RG_SCRUB: &str = "RG_GPU_SCRUB";

/// Public challenges of `struct ZkmlTvRgCh`: canonical words, coordinate 0
/// first; the shift gamma, the fold coefficients beta and the tag coefficient.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZkmlTvRgCh {
    pub gamma: [u64; 3],
    pub beta: [[u64; 3]; 3],
    pub mu: [u64; 3],
}

impl ZkmlTvRgCh {
    pub fn from_ext(gamma: E, beta: [E; 3], mu: E) -> Self {
        Self { gamma: ext_words(gamma), beta: beta.map(ext_words), mu: ext_words(mu) }
    }
}

/// The 3 canonical coordinate words of `x`, coordinate 0 first.
pub fn ext_words(x: E) -> [u64; 3] {
    let c = x.coords();
    [canon(c[0]), canon(c[1]), canon(c[2])]
}

/// `struct ZkmlTvRgDesc`: host arrays (public), borrowed from an [`RgDesc`].
#[repr(C)]
pub struct ZkmlTvRgDesc {
    n_look: u32,
    n_terms: u32,
    look: *const u32,
    form_ptr: *const u32,
    term_atom: *const u32,
    term_coef: *const u64,
    form_const: *const u64,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ZkmlTvRgCh>() == 120 && align_of::<ZkmlTvRgCh>() == 8);
    assert!(offset_of!(ZkmlTvRgCh, gamma) == 0 && offset_of!(ZkmlTvRgCh, beta) == 24);
    assert!(offset_of!(ZkmlTvRgCh, mu) == 96);
    assert!(size_of::<ZkmlTvRgDesc>() == 48 && align_of::<ZkmlTvRgDesc>() == 8);
    assert!(offset_of!(ZkmlTvRgDesc, n_look) == 0 && offset_of!(ZkmlTvRgDesc, n_terms) == 4);
    assert!(offset_of!(ZkmlTvRgDesc, look) == 8 && offset_of!(ZkmlTvRgDesc, form_ptr) == 16);
    assert!(offset_of!(ZkmlTvRgDesc, term_atom) == 24 && offset_of!(ZkmlTvRgDesc, term_coef) == 32);
    assert!(offset_of!(ZkmlTvRgDesc, form_const) == 40);
};

/// The descriptor words of a leaf kind: (kind, arg, table tag).
pub fn rg_kind_words(kind: RgKind) -> Result<(u32, u32, u32), String> {
    rg_kind_words_form(kind, og::OptForm::T7)
}

/// [`rg_kind_words`] in the table of `form`: the B.3 forms add Tuple(D63).
pub fn rg_kind_words_form(kind: RgKind, form: og::OptForm) -> Result<(u32, u32, u32), String> {
    let tag = u32::try_from(kind.table_tag()).map_err(|_| format!("{NAME_RG_DESC}: table tag of {kind:?}"))?;
    let tags: &[RgTag] = if form == og::OptForm::T7 { &RgTag::ALL } else { &RgTag::ALL_B3 };
    match kind {
        RgKind::Range(b) if og::RG_RANGE_WIDTHS.contains(&b) => Ok((RG_KIND_RANGE, u32::from(b), tag)),
        RgKind::Range(b) => Err(format!("{NAME_RG_DESC}: Range({b}) has no block in the table")),
        RgKind::QBound => Ok((RG_KIND_QBOUND, 24, tag)),
        RgKind::Tuple(t) => {
            let arg = tags.iter().position(|&x| x == t).ok_or_else(|| format!("{NAME_RG_DESC}: tag {t:?} in {form:?}"))?;
            let arg = u32::try_from(arg).map_err(|_| format!("{NAME_RG_DESC}: tag index"))?;
            if tag != 25 + arg {
                return Err(format!("{NAME_RG_DESC}: tag {t:?} has table tag {tag}, want {}", 25 + arg));
            }
            Ok((RG_KIND_TUPLE, arg, tag))
        }
    }
}

/// The CSR descriptor of a lookup list, as the kernel reads it (public).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgDesc {
    form: og::OptForm,
    gain: bool,
    has_dmask_coef: bool,
    look: Vec<u32>,
    form_ptr: Vec<u32>,
    term_atom: Vec<u32>,
    term_coef: Vec<u64>,
    form_const: Vec<u64>,
}

impl RgDesc {
    /// Compile `lookups` (1 to 1024) for a chunk with (`gain`) or without the
    /// tie. Refuses any row the kernel would refuse: more than 16 key terms, a
    /// value term or constant on a range leaf, more than 1 term per tuple value
    /// form, an atom past the circuit, or a range width with no block.
    pub fn compile(lookups: &[RgLookupSpec], gain: bool) -> Result<Self, String> {
        Self::compile_inner(lookups, og::OptForm::T7, gain)
    }

    /// [`Self::compile`] for a chunk of `form` (gain tie off): a B.3 record
    /// reads atoms `0 .. form.n_atoms()`, may hold Tuple(D63) leaves and has
    /// at most [`RG_MAX_KEY_TERMS_B3`] key terms per leaf.
    pub fn compile_form(lookups: &[RgLookupSpec], form: og::OptForm) -> Result<Self, String> {
        Self::compile_inner(lookups, form, false)
    }

    fn compile_inner(lookups: &[RgLookupSpec], form: og::OptForm, gain: bool) -> Result<Self, String> {
        let n = lookups.len();
        if n == 0 || n > RG_MAX_LOOK {
            return Err(format!("{NAME_RG_DESC}: {n} lookups, want 1..={RG_MAX_LOOK}"));
        }
        let natoms = match (form, gain) {
            (og::OptForm::T7, true) => RG_NATOMS_G,
            (og::OptForm::T7, false) => RG_NATOMS,
            _ => form.n_atoms(),
        };
        let key_cap = if form == og::OptForm::T7 { RG_MAX_KEY_TERMS } else { RG_MAX_KEY_TERMS_B3 };
        let forms = n.checked_mul(4).ok_or_else(|| format!("{NAME_RG_DESC}: form count"))?;
        let mut d = RgDesc {
            form,
            gain,
            has_dmask_coef: false,
            look: Vec::with_capacity(forms),
            form_ptr: Vec::with_capacity(forms + 1),
            term_atom: Vec::new(),
            term_coef: Vec::new(),
            form_const: Vec::with_capacity(2 * forms),
        };
        for (j, l) in lookups.iter().enumerate() {
            let (kind, arg, tag) = rg_kind_words_form(l.kind, form).map_err(|e| format!("{e} (lookup {j})"))?;
            d.look.extend([kind, arg, tag, 0]);
            let tuple = kind == RG_KIND_TUPLE;
            for (h, f) in std::iter::once(&l.key).chain(l.vals.iter()).enumerate() {
                let cap = match (h, tuple) {
                    (0, _) => key_cap,
                    (_, true) => 1,
                    (_, false) => 0,
                };
                if f.terms.len() > cap {
                    return Err(format!("{NAME_RG_DESC}: lookup {j} form {h}: {} terms, at most {cap}", f.terms.len()));
                }
                let (k0, kd) = (canon(f.const_offset), canon(f.dmask_coef));
                if h > 0 && !tuple && (k0 != 0 || kd != 0) {
                    return Err(format!("{NAME_RG_DESC}: lookup {j} form {h}: a constant on a range value"));
                }
                d.form_ptr.push(u32::try_from(d.term_atom.len()).map_err(|_| format!("{NAME_RG_DESC}: term count"))?);
                for &(a, c) in &f.terms {
                    if usize::from(a) >= natoms {
                        return Err(format!("{NAME_RG_DESC}: lookup {j} form {h}: atom {a} >= {natoms}"));
                    }
                    d.term_atom.push(u32::from(a));
                    d.term_coef.push(canon(c));
                }
                d.has_dmask_coef |= kd != 0;
                d.form_const.extend([k0, kd]);
            }
        }
        d.form_ptr.push(u32::try_from(d.term_atom.len()).map_err(|_| format!("{NAME_RG_DESC}: term count"))?);
        Ok(d)
    }

    pub fn n_look(&self) -> usize {
        self.look.len() / 4
    }

    pub fn n_terms(&self) -> usize {
        self.term_atom.len()
    }

    pub fn gain(&self) -> bool {
        self.gain
    }

    pub fn form(&self) -> og::OptForm {
        self.form
    }

    /// Some form reads the decay mask (a `MixedDecay` chunk): a fold then
    /// needs `RgInputs::dmask`, since a null mask reads as every row decaying.
    pub fn has_dmask_coef(&self) -> bool {
        self.has_dmask_coef
    }

    /// The (kind, arg, table tag) words of lookup `j`.
    pub fn look_words(&self, j: usize) -> Option<(u32, u32, u32)> {
        self.look.get(4 * j..4 * j + 3).map(|w| (w[0], w[1], w[2]))
    }

    /// Terms of form `h` (0 key, 1..=3 values) of lookup `j`: (atom, coef).
    pub fn form_terms(&self, j: usize, h: usize) -> Option<Vec<(u32, u64)>> {
        if h > 3 {
            return None;
        }
        let f = 4 * j + h;
        let (a, b) = (*self.form_ptr.get(f)? as usize, *self.form_ptr.get(f + 1)? as usize);
        Some(self.term_atom[a..b].iter().copied().zip(self.term_coef[a..b].iter().copied()).collect())
    }

    #[cfg(feature = "cuda_kernels")]
    fn raw(&self) -> ZkmlTvRgDesc {
        ZkmlTvRgDesc {
            n_look: self.n_look() as u32,
            n_terms: self.term_atom.len() as u32,
            look: self.look.as_ptr(),
            form_ptr: self.form_ptr.as_ptr(),
            term_atom: self.term_atom.as_ptr(),
            term_coef: self.term_coef.as_ptr(),
            form_const: self.form_const.as_ptr(),
        }
    }
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_rg_layout(kind: u32, arg: u32, base: *mut u64, count: *mut u64) -> c_int;

    fn zkml_tv_rg_build_table_dev(
        ch: *const ZkmlTvRgCh,
        d_mult: *const c_ulonglong,
        d_tab: *mut u64,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_fold_leaves_gain_dev(
        desc: *const ZkmlTvRgDesc,
        ch: *const ZkmlTvRgCh,
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        d_out: *mut u64,
        d_idx: *mut u32,
        ostride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        gain: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_fold_leaves_dev(
        desc: *const ZkmlTvRgDesc,
        ch: *const ZkmlTvRgCh,
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        d_out: *mut u64,
        d_idx: *mut u32,
        ostride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_accum_mult_dev(
        d_idx: *const u32,
        istride: u64,
        n_look: u32,
        n: c_longlong,
        d_mult: *mut c_ulonglong,
        d_n_none: *mut c_ulonglong,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_zero_mult_dev(d_mult: *mut c_ulonglong, stream: *mut c_void) -> c_int;

    fn zkml_tv_rg_scrub_dev(d_p: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;

    fn zkml_tv_rg_tuple_cols_dev(d_cols4: *mut u64, stream: *mut c_void) -> c_int;

    fn zkml_tv_rg_layout_form(form: c_int, kind: u32, arg: u32, base: *mut u64, count: *mut u64) -> c_int;

    fn zkml_tv_rg_build_table_form_dev(
        ch: *const ZkmlTvRgCh,
        d_mult: *const c_ulonglong,
        d_tab: *mut u64,
        form: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_fold_leaves_form_dev(
        desc: *const ZkmlTvRgDesc,
        ch: *const ZkmlTvRgCh,
        d_cols: *const u64,
        stride: u64,
        d_bridge: *const u64,
        bstride: u64,
        d_dmask: *const u8,
        d_c: *const u32,
        d_s_t_tiles: *const c_int,
        tile_shift: u32,
        d_out: *mut u64,
        d_idx: *mut u32,
        ostride: u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        form: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn zkml_tv_rg_tuple_cols_form_dev(d_cols4: *mut u64, form: c_int, stream: *mut c_void) -> c_int;
}

// Compile-time ABI: each binding has exactly the C parameter list above.
#[cfg(feature = "cuda_kernels")]
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<c_int>() == 4 && size_of::<c_longlong>() == 8 && size_of::<c_ulonglong>() == 8);
    assert!(size_of::<usize>() == 8 && size_of::<*mut c_void>() == 8);
    type FoldGain = unsafe extern "C" fn(
        *const ZkmlTvRgDesc, *const ZkmlTvRgCh, *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int,
        u32, *mut u64, *mut u32, u64, *mut c_ulonglong, c_longlong, c_int, c_int, *mut c_void,
    ) -> c_int;
    type Fold = unsafe extern "C" fn(
        *const ZkmlTvRgDesc, *const ZkmlTvRgCh, *const u64, u64, *const u64, u64, *const u8, *const u32, *const c_int,
        u32, *mut u64, *mut u32, u64, *mut c_ulonglong, c_longlong, c_int, *mut c_void,
    ) -> c_int;
    type Accum =
        unsafe extern "C" fn(*const u32, u64, u32, c_longlong, *mut c_ulonglong, *mut c_ulonglong, *mut c_void) -> c_int;
    let _: unsafe extern "C" fn(u32, u32, *mut u64, *mut u64) -> c_int = zkml_tv_rg_layout;
    let _: unsafe extern "C" fn(*const ZkmlTvRgCh, *const c_ulonglong, *mut u64, *mut c_void) -> c_int =
        zkml_tv_rg_build_table_dev;
    let _: FoldGain = zkml_tv_rg_fold_leaves_gain_dev;
    let _: Fold = zkml_tv_rg_fold_leaves_dev;
    let _: Accum = zkml_tv_rg_accum_mult_dev;
    let _: unsafe extern "C" fn(*mut c_ulonglong, *mut c_void) -> c_int = zkml_tv_rg_zero_mult_dev;
    let _: unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> c_int = zkml_tv_rg_scrub_dev;
    let _: unsafe extern "C" fn(*mut u64, *mut c_void) -> c_int = zkml_tv_rg_tuple_cols_dev;
    let _: unsafe extern "C" fn(c_int, u32, u32, *mut u64, *mut u64) -> c_int = zkml_tv_rg_layout_form;
    let _: unsafe extern "C" fn(*const ZkmlTvRgCh, *const c_ulonglong, *mut u64, c_int, *mut c_void) -> c_int =
        zkml_tv_rg_build_table_form_dev;
    let _: FoldGain = zkml_tv_rg_fold_leaves_form_dev;
    let _: unsafe extern "C" fn(*mut u64, c_int, *mut c_void) -> c_int = zkml_tv_rg_tuple_cols_form_dev;
};

/// Secret RG buffers whose R-SC3 scrub failed (sticky, process-wide).
#[cfg(feature = "cuda_kernels")]
static RG_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Count of failed R-SC3 scrubs of this wrapper (sticky).
#[cfg(feature = "cuda_kernels")]
pub fn rg_scrub_failures() -> u64 {
    RG_SCRUB_FAILURES.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda_kernels")]
fn sync_stream0() -> Result<(), String> {
    // SAFETY: a null stream is the legacy default stream.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 { Err(format!("{NAME_RG_STAGE}: stream 0 sync failed (rc={rc})")) } else { Ok(()) }
}

/// Zero a secret buffer on stream 0 and drain; a failure is counted.
#[cfg(feature = "cuda_kernels")]
fn scrub_buf<T: A17DevWord>(b: &mut A17DevBuf<T>) -> Result<(), String> {
    if b.is_empty() {
        return Ok(());
    }
    let bytes = b.len() * std::mem::size_of::<T>();
    // A pending launch error must not read as a failed memset.
    let _ = crate::gpu1to1::k2_ffi::clear_error();
    // SAFETY: `[ptr, ptr + bytes)` is the live allocation of `b`.
    let rc = unsafe { zkml_tv_rg_scrub_dev(b.as_mut_ptr() as *mut c_void, bytes, null_mut()) };
    let sync = sync_stream0();
    if rc != 0 || sync.is_err() {
        RG_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        return Err(format!("{NAME_RG_SCRUB}: scrub of {bytes} B failed (rc={rc}, {sync:?})"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn aligned16<T: A17DevWord>(what: &str, b: &A17DevBuf<T>) -> Result<(), String> {
    if (b.as_ptr() as usize) & 15 != 0 {
        return Err(format!("{NAME_RG_SHAPE}: {what} is not 16-byte aligned"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn need_secret<T: A17DevWord>(what: &str, b: &A17DevBuf<T>) -> Result<(), String> {
    if !b.is_secret() {
        return Err(format!("{NAME_RG_SECRET}: {what} must be a secret buffer"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn stage_rc(what: &str, rc: c_int) -> Result<(), String> {
    if rc != 0 { Err(format!("{NAME_RG_STAGE}: {what} returned {rc}")) } else { Ok(()) }
}

/// The table range `(base, count)` of a leaf kind (`zkml_tv_rg_layout`):
/// kind 0 Range(arg), 1 QBound, 2 Tuple(arg), 3 region 1.
#[cfg(feature = "cuda_kernels")]
pub fn rg_layout(kind: u32, arg: u32) -> Result<(u64, u64), String> {
    let (mut base, mut count) = (0u64, 0u64);
    // SAFETY: both out-pointers are valid; the entry reads host tables only.
    let rc = unsafe { zkml_tv_rg_layout(kind, arg, &mut base, &mut count) };
    if rc != 0 {
        return Err(format!("{NAME_RG_SHAPE}: no table range for kind {kind} arg {arg} (rc={rc})"));
    }
    Ok((base, count))
}

/// The 691 tuple entries (canonical key, v1, v2, v3) from the device (public).
#[cfg(feature = "cuda_kernels")]
pub fn rg_tuple_cols_dev() -> Result<Vec<u64>, String> {
    let mut b = A17DevBuf::<u64>::alloc(4 * RG_NTUPLE, false)?;
    // SAFETY: `b` holds 4 * 691 words.
    stage_rc("tuple_cols", unsafe { zkml_tv_rg_tuple_cols_dev(b.as_mut_ptr(), null_mut()) })?;
    sync_stream0()?;
    let mut out = vec![0u64; 4 * RG_NTUPLE];
    b.download_prefix(&mut out)?;
    Ok(out)
}

/// [`rg_layout`] in the table of `form`: the B.3 forms add Tuple(10), the 64
/// D63 entries after the 691 of T7.
#[cfg(feature = "cuda_kernels")]
pub fn rg_layout_form(form: og::OptForm, kind: u32, arg: u32) -> Result<(u64, u64), String> {
    let (mut base, mut count) = (0u64, 0u64);
    // SAFETY: both out-pointers are valid; the entry reads host tables only.
    let rc = unsafe { zkml_tv_rg_layout_form(rg_form_code(form), kind, arg, &mut base, &mut count) };
    if rc != 0 {
        return Err(format!("{NAME_RG_SHAPE}: no table range for kind {kind} arg {arg} in {form:?} (rc={rc})"));
    }
    Ok((base, count))
}

/// The tuple entries (canonical key, v1, v2, v3) of the table of `form` from
/// the device (public): 691 for T7, 755 for the B.3 forms.
#[cfg(feature = "cuda_kernels")]
pub fn rg_tuple_cols_form_dev(form: og::OptForm) -> Result<Vec<u64>, String> {
    let words = 4 * rg_ntuple(form);
    let mut b = A17DevBuf::<u64>::alloc(words, false)?;
    // SAFETY: `b` holds 4 words per tuple entry of `form`.
    stage_rc("tuple_cols", unsafe { zkml_tv_rg_tuple_cols_form_dev(b.as_mut_ptr(), rg_form_code(form), null_mut()) })?;
    sync_stream0()?;
    let mut out = vec![0u64; words];
    b.download_prefix(&mut out)?;
    Ok(out)
}

/// The cells and bridge words a fold reads: canonical SoA columns inside one
/// secret buffer (a chunk oracle), `stride` words apart.
#[cfg(feature = "cuda_kernels")]
pub struct RgSource<'a> {
    cols: *const u64,
    bridge: *const u64,
    stride: u64,
    bstride: u64,
    n: usize,
    gain: bool,
    form: og::OptForm,
    _b: PhantomData<&'a A17DevBuf<u64>>,
}

#[cfg(feature = "cuda_kernels")]
impl<'a> RgSource<'a> {
    /// Cell column `j` at `buf[cols_at + j * stride ..]` (404 with the gain
    /// tie, else 402), bridge `k` at `buf[bridge_at + k * stride ..]`, `n` rows.
    pub fn from_oracle(
        buf: &'a A17DevBuf<u64>,
        cols_at: usize,
        bridge_at: usize,
        stride: u64,
        n: usize,
        gain: bool,
    ) -> Result<Self, String> {
        need_secret("source", buf)?;
        if n == 0 || n > RG_MAX_N || stride < n as u64 || stride > RG_MAX_STRIDE {
            return Err(format!("{NAME_RG_SHAPE}: source n {n}, stride {stride}"));
        }
        let ncols = if gain { RG_NCELLS_G } else { RG_NCELLS };
        let end = |at: usize, cols: usize| -> Option<usize> {
            (cols - 1).checked_mul(stride as usize)?.checked_add(at)?.checked_add(n)
        };
        let ce = end(cols_at, ncols).ok_or_else(|| format!("{NAME_RG_SHAPE}: cell span overflow"))?;
        let be = end(bridge_at, RG_NBRIDGE).ok_or_else(|| format!("{NAME_RG_SHAPE}: bridge span overflow"))?;
        if ce > buf.len() || be > buf.len() {
            return Err(format!("{NAME_RG_SHAPE}: source spans end at {ce}, {be} past {} words", buf.len()));
        }
        Ok(Self {
            cols: buf.as_ptr().wrapping_add(cols_at),
            bridge: buf.as_ptr().wrapping_add(bridge_at),
            stride,
            bstride: stride,
            n,
            gain,
            form: og::OptForm::T7,
            _b: PhantomData,
        })
    }

    /// The cells and bridge words of a B.3 chunk of `form`: cell column `j`
    /// at `cols[cols_at + j * stride ..]` (`form.n_cells()` columns), bridge
    /// `k` at `bridge[bridge_at + k * bstride ..]` (`form.n_bridge()`), `n` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_form(
        cols: &'a A17DevBuf<u64>,
        cols_at: usize,
        stride: u64,
        bridge: &'a A17DevBuf<u64>,
        bridge_at: usize,
        bstride: u64,
        n: usize,
        form: og::OptForm,
    ) -> Result<Self, String> {
        if form == og::OptForm::T7 {
            return Err(format!("{NAME_RG_SHAPE}: from_parts_form takes a B.3 form; use from_oracle for T7"));
        }
        need_secret("cells", cols)?;
        need_secret("bridge", bridge)?;
        if n == 0 || n > RG_MAX_N {
            return Err(format!("{NAME_RG_SHAPE}: source n {n}"));
        }
        for s in [stride, bstride] {
            if s < n as u64 || s > RG_MAX_STRIDE {
                return Err(format!("{NAME_RG_SHAPE}: source n {n}, stride {s}"));
            }
        }
        let end = |at: usize, k: usize, s: u64| -> Option<usize> { (k - 1).checked_mul(s as usize)?.checked_add(at)?.checked_add(n) };
        let ce = end(cols_at, form.n_cells(), stride).ok_or_else(|| format!("{NAME_RG_SHAPE}: cell span overflow"))?;
        let be = end(bridge_at, form.n_bridge(), bstride).ok_or_else(|| format!("{NAME_RG_SHAPE}: bridge span overflow"))?;
        if ce > cols.len() || be > bridge.len() {
            return Err(format!("{NAME_RG_SHAPE}: source spans end at {ce}, {be} past {}, {} words", cols.len(), bridge.len()));
        }
        Ok(Self {
            cols: cols.as_ptr().wrapping_add(cols_at),
            bridge: bridge.as_ptr().wrapping_add(bridge_at),
            stride,
            bstride,
            n,
            gain: false,
            form,
            _b: PhantomData,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn gain(&self) -> bool {
        self.gain
    }

    pub fn form(&self) -> og::OptForm {
        self.form
    }
}

/// The clip word, the per-tile s_T and the public decay mask of a fold.
#[cfg(feature = "cuda_kernels")]
pub struct RgInputs<'a> {
    pub dmask: Option<&'a A17DevBuf<u8>>,
    pub c: &'a A17DevBuf<u32>,
    pub tiles: &'a A17DevBuf<i32>,
    pub tiles_off: usize,
    pub tile_shift: u32,
}

#[cfg(feature = "cuda_kernels")]
impl RgInputs<'_> {
    fn check(&self, n: usize) -> Result<(), String> {
        need_secret("clip word", self.c)?;
        need_secret("tile scales", self.tiles)?;
        if self.c.is_empty() || self.tile_shift > 31 || n == 0 {
            return Err(format!("{NAME_RG_SHAPE}: clip word or tile shift {}", self.tile_shift));
        }
        let n_tiles = ((n - 1) >> self.tile_shift) + 1;
        let end = self.tiles_off.checked_add(n_tiles).ok_or_else(|| format!("{NAME_RG_SHAPE}: tiles_off"))?;
        if end > self.tiles.len() {
            return Err(format!("{NAME_RG_SHAPE}: {n_tiles} tiles past {}", self.tiles.len()));
        }
        if self.dmask.is_some_and(|d| d.len() < n) {
            return Err(format!("{NAME_RG_SHAPE}: decay mask shorter than {n} rows"));
        }
        Ok(())
    }
}

/// Leaves (6 words per leaf) and table indices of `n_look` lookups x `ostride`
/// rows, both secret; lookup `j` is tree `j` (`ostride` leaves).
#[cfg(feature = "cuda_kernels")]
pub struct RgLeavesDev {
    n_look: usize,
    ostride: u64,
    out: Option<A17DevBuf<u64>>,
    idx: Option<A17DevBuf<u32>>,
    n_bad: A17DevBuf<u64>,
}

#[cfg(feature = "cuda_kernels")]
impl RgLeavesDev {
    pub fn alloc(n_look: usize, ostride: u64, with_out: bool, with_idx: bool) -> Result<Self, String> {
        if n_look == 0 || n_look > RG_MAX_LOOK || !(with_out || with_idx) {
            return Err(format!("{NAME_RG_SHAPE}: {n_look} lookups, outputs {with_out}/{with_idx}"));
        }
        if !ostride.is_power_of_two() || !(RG_MIN_OSTRIDE..=RG_MAX_N as u64).contains(&ostride) {
            return Err(format!("{NAME_RG_SHAPE}: ostride {ostride}"));
        }
        let leaves = n_look.checked_mul(ostride as usize).ok_or_else(|| format!("{NAME_RG_SHAPE}: leaf count"))?;
        let words = leaves.checked_mul(RG_LEAF_WORDS).ok_or_else(|| format!("{NAME_RG_SHAPE}: leaf words"))?;
        let out = if with_out { Some(A17DevBuf::<u64>::alloc(words, true)?) } else { None };
        if let Some(o) = &out {
            aligned16("leaves", o)?;
        }
        let idx = if with_idx { Some(A17DevBuf::<u32>::alloc(leaves, true)?) } else { None };
        Ok(Self { n_look, ostride, out, idx, n_bad: A17DevBuf::<u64>::alloc(1, false)? })
    }

    pub fn n_look(&self) -> usize {
        self.n_look
    }

    pub fn ostride(&self) -> u64 {
        self.ostride
    }

    /// The leaves for `zkml_e1ft_prove_masked` (secret).
    pub fn out(&self) -> Option<&A17DevBuf<u64>> {
        self.out.as_ref()
    }

    pub fn idx(&self) -> Option<&A17DevBuf<u32>> {
        self.idx.as_ref()
    }

    /// The table index of every leaf (no challenges); refuses an off-table leaf.
    pub fn index_pass(&mut self, desc: &RgDesc, src: &RgSource<'_>, inp: &RgInputs<'_>) -> Result<(), String> {
        let bad = self.fold(desc, None, src, inp)?;
        self.refuse_bad(bad)
    }

    /// The leaves `(1, gamma - fold)` after the challenges; refuses an off-table leaf.
    pub fn leaf_pass(
        &mut self,
        desc: &RgDesc,
        ch: &ZkmlTvRgCh,
        src: &RgSource<'_>,
        inp: &RgInputs<'_>,
    ) -> Result<(), String> {
        let bad = self.fold(desc, Some(ch), src, inp)?;
        self.refuse_bad(bad)
    }

    /// [`Self::index_pass`] that keeps off-table leaves (malicious-prover gates).
    #[cfg(any(test, feature = "test-support"))]
    pub fn index_pass_keep_off_table_for_gate_test(
        &mut self,
        desc: &RgDesc,
        src: &RgSource<'_>,
        inp: &RgInputs<'_>,
    ) -> Result<u64, String> {
        self.fold(desc, None, src, inp)
    }

    /// [`Self::leaf_pass`] that keeps off-table leaves (malicious-prover gates).
    #[cfg(any(test, feature = "test-support"))]
    pub fn leaf_pass_keep_off_table_for_gate_test(
        &mut self,
        desc: &RgDesc,
        ch: &ZkmlTvRgCh,
        src: &RgSource<'_>,
        inp: &RgInputs<'_>,
    ) -> Result<u64, String> {
        self.fold(desc, Some(ch), src, inp)
    }

    fn refuse_bad(&mut self, bad: u64) -> Result<(), String> {
        if bad != 0 {
            self.scrub()?;
            return Err(format!("{NAME_RG_REFUSED}: {bad} leaves off their table"));
        }
        Ok(())
    }

    /// One fold launch: the index pass without `ch`, the leaf pass with it.
    fn fold(
        &mut self,
        desc: &RgDesc,
        ch: Option<&ZkmlTvRgCh>,
        src: &RgSource<'_>,
        inp: &RgInputs<'_>,
    ) -> Result<u64, String> {
        if desc.n_look() != self.n_look || desc.gain() != src.gain() || desc.form() != src.form() || src.n() as u64 > self.ostride {
            return Err(format!(
                "{NAME_RG_SHAPE}: descriptor {} lookups (gain {}, {:?}), leaves {} x {}, source {} rows (gain {}, {:?})",
                desc.n_look(),
                desc.gain(),
                desc.form(),
                self.n_look,
                self.ostride,
                src.n(),
                src.gain(),
                src.form()
            ));
        }
        if desc.has_dmask_coef() && inp.dmask.is_none() {
            return Err(format!("{NAME_RG_SHAPE}: the descriptor reads the decay mask and none was given"));
        }
        inp.check(src.n())?;
        let (d_out, d_idx) = match ch {
            Some(_) => {
                let o = self.out.as_mut().ok_or_else(|| format!("{NAME_RG_SHAPE}: leaf pass without leaves"))?;
                o.memset_prefix(o.len(), 0xFF)?;
                (o.as_mut_ptr(), null_mut())
            }
            None => {
                let i = self.idx.as_mut().ok_or_else(|| format!("{NAME_RG_SHAPE}: index pass without indices"))?;
                i.memset_prefix(i.len(), 0xFF)?;
                (null_mut(), i.as_mut_ptr())
            }
        };
        self.n_bad.memset_prefix(1, 0)?;
        let raw = desc.raw();
        let chp = ch.map_or(null(), |c| c as *const ZkmlTvRgCh);
        let dm = inp.dmask.map_or(null(), |d| d.as_ptr());
        let tiles = inp.tiles.as_ptr().wrapping_add(inp.tiles_off);
        let n = src.n() as c_longlong;
        // SAFETY: every span was checked above against its buffer; the kernel
        // refuses overlapping outputs and reads `raw` before it returns.
        let rc = unsafe {
            if src.form() != og::OptForm::T7 {
                zkml_tv_rg_fold_leaves_form_dev(
                    &raw, chp, src.cols, src.stride, src.bridge, src.bstride, dm, inp.c.as_ptr(), tiles,
                    inp.tile_shift, d_out, d_idx, self.ostride, self.n_bad.as_mut_ptr(), n, 0, rg_form_code(src.form()),
                    null_mut(),
                )
            } else if src.gain() {
                zkml_tv_rg_fold_leaves_gain_dev(
                    &raw, chp, src.cols, src.stride, src.bridge, src.bstride, dm, inp.c.as_ptr(), tiles,
                    inp.tile_shift, d_out, d_idx, self.ostride, self.n_bad.as_mut_ptr(), n, 0, 1, null_mut(),
                )
            } else {
                zkml_tv_rg_fold_leaves_dev(
                    &raw, chp, src.cols, src.stride, src.bridge, src.bstride, dm, inp.c.as_ptr(), tiles,
                    inp.tile_shift, d_out, d_idx, self.ostride, self.n_bad.as_mut_ptr(), n, 0, null_mut(),
                )
            }
        };
        if let Err(e) = stage_rc("fold_leaves", rc).and_then(|()| sync_stream0()) {
            let _ = self.scrub();
            return Err(e);
        }
        self.n_bad.read_one(0)
    }

    /// R-SC3: zero the leaves and the indices.
    pub fn scrub(&mut self) -> Result<(), String> {
        let a = self.out.as_mut().map_or(Ok(()), scrub_buf);
        let b = self.idx.as_mut().map_or(Ok(()), scrub_buf);
        a.and(b)
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for RgLeavesDev {
    fn drop(&mut self) {
        let _ = sync_stream0();
        let _ = self.scrub();
    }
}

/// The 2^25 multiplicities (secret); chunks of a step add into them.
#[cfg(feature = "cuda_kernels")]
pub struct RgMultDev {
    mult: A17DevBuf<u64>,
    n_none: A17DevBuf<u64>,
}

#[cfg(feature = "cuda_kernels")]
impl RgMultDev {
    pub fn alloc() -> Result<Self, String> {
        let mut m = Self { mult: A17DevBuf::<u64>::alloc(RG_NTAB, true)?, n_none: A17DevBuf::<u64>::alloc(1, false)? };
        m.zero()?;
        Ok(m)
    }

    pub fn mult(&self) -> &A17DevBuf<u64> {
        &self.mult
    }

    /// `mult = 0`, once per step.
    pub fn zero(&mut self) -> Result<(), String> {
        // SAFETY: `mult` holds 2^25 words.
        let rc = unsafe { zkml_tv_rg_zero_mult_dev(self.mult.as_mut_ptr(), null_mut()) };
        stage_rc("zero_mult", rc).and_then(|()| sync_stream0())
    }

    /// `mult[idx] += 1` for every leaf of `leaves` (first `n` rows); refuses a
    /// leaf off its table and scrubs the multiplicities.
    pub fn accum(&mut self, leaves: &RgLeavesDev, n: usize) -> Result<(), String> {
        let none = self.accum_raw(leaves, n)?;
        if none != 0 {
            self.scrub()?;
            return Err(format!("{NAME_RG_REFUSED}: {none} indices off the table"));
        }
        Ok(())
    }

    /// [`Self::accum`] that keeps off-table indices (malicious-prover gates).
    #[cfg(any(test, feature = "test-support"))]
    pub fn accum_keep_off_table_for_gate_test(&mut self, leaves: &RgLeavesDev, n: usize) -> Result<u64, String> {
        self.accum_raw(leaves, n)
    }

    fn accum_raw(&mut self, leaves: &RgLeavesDev, n: usize) -> Result<u64, String> {
        let idx = leaves.idx().ok_or_else(|| format!("{NAME_RG_SHAPE}: accum without indices"))?;
        if n == 0 || n as u64 > leaves.ostride() {
            return Err(format!("{NAME_RG_SHAPE}: accum of {n} rows, ostride {}", leaves.ostride()));
        }
        self.n_none.memset_prefix(1, 0)?;
        // SAFETY: `idx` holds n_look * ostride words; `mult` 2^25.
        let rc = unsafe {
            zkml_tv_rg_accum_mult_dev(
                idx.as_ptr(),
                leaves.ostride(),
                leaves.n_look() as u32,
                n as c_longlong,
                self.mult.as_mut_ptr(),
                self.n_none.as_mut_ptr(),
                null_mut(),
            )
        };
        if let Err(e) = stage_rc("accum_mult", rc).and_then(|()| sync_stream0()) {
            let _ = self.scrub();
            return Err(e);
        }
        self.n_none.read_one(0)
    }

    /// R-SC3: zero the multiplicities.
    pub fn scrub(&mut self) -> Result<(), String> {
        scrub_buf(&mut self.mult)
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for RgMultDev {
    fn drop(&mut self) {
        let _ = sync_stream0();
        let _ = self.scrub();
    }
}

/// The 2^25 table leaves `(mult, gamma - fold)`, 6 words each (secret).
#[cfg(feature = "cuda_kernels")]
pub struct RgTableDev {
    tab: A17DevBuf<u64>,
}

#[cfg(feature = "cuda_kernels")]
impl RgTableDev {
    pub fn alloc() -> Result<Self, String> {
        let tab = A17DevBuf::<u64>::alloc(RG_LEAF_WORDS * RG_NTAB, true)?;
        aligned16("table", &tab)?;
        Ok(Self { tab })
    }

    /// The table leaves for `zkml_e1ft_prove_masked` (secret).
    pub fn tab(&self) -> &A17DevBuf<u64> {
        &self.tab
    }

    pub fn build(&mut self, ch: &ZkmlTvRgCh, mult: &RgMultDev) -> Result<(), String> {
        self.tab.memset_prefix(self.tab.len(), 0xFF)?;
        // SAFETY: `tab` holds 6 * 2^25 words, 16-byte aligned; `mult` 2^25.
        let rc = unsafe { zkml_tv_rg_build_table_dev(ch, mult.mult().as_ptr(), self.tab.as_mut_ptr(), null_mut()) };
        if let Err(e) = stage_rc("build_table", rc).and_then(|()| sync_stream0()) {
            let _ = self.scrub();
            return Err(e);
        }
        Ok(())
    }

    /// [`Self::build`] for the table of `form`: the B.3 table holds the 755
    /// tuple entries (D63 after the 691 of T7), so T7 indices stay valid.
    pub fn build_form(&mut self, ch: &ZkmlTvRgCh, mult: &RgMultDev, form: og::OptForm) -> Result<(), String> {
        if form == og::OptForm::T7 {
            return self.build(ch, mult);
        }
        self.tab.memset_prefix(self.tab.len(), 0xFF)?;
        // SAFETY: `tab` holds 6 * 2^25 words, 16-byte aligned; `mult` 2^25.
        let rc = unsafe {
            zkml_tv_rg_build_table_form_dev(ch, mult.mult().as_ptr(), self.tab.as_mut_ptr(), rg_form_code(form), null_mut())
        };
        if let Err(e) = stage_rc("build_table_form", rc).and_then(|()| sync_stream0()) {
            let _ = self.scrub();
            return Err(e);
        }
        Ok(())
    }

    /// R-SC3: zero the table leaves.
    pub fn scrub(&mut self) -> Result<(), String> {
        scrub_buf(&mut self.tab)
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for RgTableDev {
    fn drop(&mut self) {
        let _ = sync_stream0();
        let _ = self.scrub();
    }
}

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
assert_not_impl!(RgLeavesDev: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(RgMultDev: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(RgTableDev: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(RgSource<'static>: std::fmt::Debug, Clone);
#[cfg(feature = "cuda_kernels")]
assert_not_impl!(RgInputs<'static>: std::fmt::Debug, Clone);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use zkml_reduction::fasr_next::field::B;
    use zkml_reduction::goldilocks::lift;
    use zkml_reduction::tv::opt_lean_gates::{
        AffineForm, DecayMode, LeanOp, OptLeanCircuit, OptLeanPlacement, RowSet,
    };
    use zkml_reduction::tv::fp32_rne_ref::adam_hyper;

    const K: usize = 6;

    fn circuit(gain: bool) -> OptLeanCircuit {
        let hyper =
            adam_hyper(2, 3e-4f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits(), 0.95f32.to_bits(), 1e-8f32.to_bits())
                .expect("hyper");
        let pubs = og::TvOptLeanPubs::from_device_words(&hyper.words()).expect("8 words");
        let place = OptLeanPlacement::stand_in_tiled(K, 0x8FFF, 15, 2);
        let mode = DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: 32 });
        let mut circ = og::build_opt_lean_circuit(&pubs, &mode, K, &place).expect("circuit");
        if gain {
            let spec = og::build_gain_dyadic_spec(
                K,
                RowSet::Interval { lo: 32, hi: 40 },
                OptLeanPlacement::stand_in_gain_home(K, 0x8FFF),
            )
            .expect("gain spec");
            circ.attach_gain(spec).expect("attach gain");
        }
        circ
    }

    fn form(terms: &[(u16, u64)], k0: u64) -> AffineForm {
        AffineForm { terms: terms.iter().map(|&(a, c)| (a, B::from(c))).collect(), const_offset: B::from(k0), dmask_coef: B::from(0u64) }
    }

    fn spec(kind: RgKind, key: AffineForm, vals: [AffineForm; 3]) -> RgLookupSpec {
        RgLookupSpec { op: LeanOp::UnpW, ref_index: 0, kind, key, vals }
    }

    #[test]
    fn abi_layout_of_ch_and_desc_matches_the_cu() {
        assert_eq!((size_of::<ZkmlTvRgCh>(), align_of::<ZkmlTvRgCh>()), (120, 8));
        assert_eq!((offset_of!(ZkmlTvRgCh, gamma), offset_of!(ZkmlTvRgCh, beta), offset_of!(ZkmlTvRgCh, mu)), (0, 24, 96));
        assert_eq!((size_of::<ZkmlTvRgDesc>(), align_of::<ZkmlTvRgDesc>()), (48, 8));
        let offs = [
            offset_of!(ZkmlTvRgDesc, n_look),
            offset_of!(ZkmlTvRgDesc, n_terms),
            offset_of!(ZkmlTvRgDesc, look),
            offset_of!(ZkmlTvRgDesc, form_ptr),
            offset_of!(ZkmlTvRgDesc, term_atom),
            offset_of!(ZkmlTvRgDesc, term_coef),
            offset_of!(ZkmlTvRgDesc, form_const),
        ];
        assert_eq!(offs, [0, 4, 8, 16, 24, 32, 40]);
    }

    #[test]
    fn constants_match_the_reference() {
        assert_eq!(og::RG_REGION1_ENTRIES, 12_609_948);
        assert_eq!(og::rg_tuple_table_entries().len(), RG_NTUPLE);
        assert_eq!((RG_NATOMS, RG_NATOMS_G, RG_NCELLS_G), (416, 418, 404));
        assert_eq!(RG_NTAB as u64, 2 * RG_R0);
    }

    #[test]
    fn challenge_words_are_the_canonical_coordinates() {
        let x = lift(B::from(7u64)) + E::from(3u64);
        let ch = ZkmlTvRgCh::from_ext(x, [E::from(1u64), E::from(2u64), E::from(3u64)], E::from(0u64) - E::from(1u64));
        assert_eq!(ch.gamma, ext_words(x));
        assert_eq!(ch.gamma, [10, 0, 0]);
        assert_eq!(ch.beta, [[1, 0, 0], [2, 0, 0], [3, 0, 0]]);
        assert_eq!(ch.mu, [0xFFFF_FFFF_0000_0000, 0, 0]);
    }

    #[test]
    fn descriptor_compiles_the_chunk16_circuit() {
        for gain in [false, true] {
            let circ = circuit(gain);
            let d = RgDesc::compile(&circ.lookups, gain).expect("compile");
            let want = if gain { 195 } else { 194 };
            assert_eq!((d.n_look(), d.gain()), (want, gain));
            assert_eq!(d.form_ptr.len(), 4 * want + 1);
            assert!(d.form_ptr.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(*d.form_ptr.last().unwrap() as usize, d.n_terms());
            assert_eq!(d.form_const.len(), 8 * want);
            let mut terms = 0;
            for (j, l) in circ.lookups.iter().enumerate() {
                let (kind, arg, tag) = d.look_words(j).expect("row");
                assert_eq!(u64::from(tag), l.kind.table_tag(), "lookup {j}");
                assert_eq!((kind, arg, tag), rg_kind_words(l.kind).unwrap());
                for (h, f) in std::iter::once(&l.key).chain(l.vals.iter()).enumerate() {
                    let t = d.form_terms(j, h).expect("form");
                    let w: Vec<(u32, u64)> = f.terms.iter().map(|&(a, c)| (u32::from(a), canon(c))).collect();
                    assert_eq!(t, w, "lookup {j} form {h}");
                    terms += t.len();
                }
            }
            assert_eq!(terms, d.n_terms());
            assert!(d.term_atom.iter().all(|&a| (a as usize) < if gain { RG_NATOMS_G } else { RG_NATOMS }));
            let reads_dm = circ.lookups.iter().any(|l| std::iter::once(&l.key).chain(l.vals.iter()).any(|f| canon(f.dmask_coef) != 0));
            assert!(reads_dm, "a MixedDecay chunk has a decay-mask leaf");
            assert_eq!(d.has_dmask_coef(), reads_dm);
        }
        let e = RgDesc::compile(&circuit(true).lookups, false).unwrap_err();
        assert!(e.starts_with(NAME_RG_DESC) && e.contains("atom 41"), "{e}");
    }

    #[test]
    fn descriptor_refuses_malformed_rows() {
        let z = || form(&[], 0);
        let ok = spec(RgKind::Range(8), form(&[(0, 1)], 0), [z(), z(), z()]);
        assert!(!RgDesc::compile(std::slice::from_ref(&ok), false).unwrap().has_dmask_coef());
        let mut dk = ok.clone();
        dk.key.dmask_coef = B::from(3u64);
        assert!(RgDesc::compile(std::slice::from_ref(&dk), false).unwrap().has_dmask_coef());
        let tuple_ok = spec(RgKind::Tuple(RgTag::D49), form(&[(0, 1)], 0), [form(&[(1, 1)], 0), z(), form(&[(2, 3)], 5)]);
        assert!(RgDesc::compile(std::slice::from_ref(&tuple_ok), false).is_ok());
        let many: Vec<(u16, u64)> = (0..17).map(|a| (a, 1)).collect();
        let cases = [
            ("17 key terms", spec(RgKind::Range(8), form(&many, 0), [z(), z(), z()])),
            ("value term on range", spec(RgKind::Range(8), form(&[(0, 1)], 0), [form(&[(1, 1)], 0), z(), z()])),
            ("value const on range", spec(RgKind::QBound, form(&[(0, 1)], 0), [z(), form(&[], 1), z()])),
            ("2-term tuple value", spec(RgKind::Tuple(RgTag::Dc), form(&[(0, 1)], 0), [form(&[(1, 1), (2, 1)], 0), z(), z()])),
            ("atom past the circuit", spec(RgKind::Range(8), form(&[(416, 1)], 0), [z(), z(), z()])),
            ("no block of width 5", spec(RgKind::Range(5), form(&[(0, 1)], 0), [z(), z(), z()])),
        ];
        for (what, s) in &cases {
            let e = RgDesc::compile(std::slice::from_ref(s), false).unwrap_err();
            assert!(e.starts_with(NAME_RG_DESC), "{what}: {e}");
        }
        assert!(RgDesc::compile(&[], false).unwrap_err().starts_with(NAME_RG_DESC));
        let too_many = vec![ok.clone(); RG_MAX_LOOK + 1];
        assert!(RgDesc::compile(&too_many, false).unwrap_err().starts_with(NAME_RG_DESC));
        assert_eq!(RgDesc::compile(&vec![ok; RG_MAX_LOOK], false).unwrap().n_look(), RG_MAX_LOOK);
        let gain_atom = spec(RgKind::Range(8), form(&[(417, 1)], 0), [z(), z(), z()]);
        assert!(RgDesc::compile(std::slice::from_ref(&gain_atom), true).is_ok());
    }

    #[test]
    fn descriptor_compiles_the_b3_circuits_with_d63() {
        use crate::tv::opt_lean_pack_gpu::b3_fix::B3Frame;
        use og::OptForm::{B3Dense, B3Embed, T7};
        let mut d63 = 0usize;
        for (f, want) in [(B3Dense, 220usize), (B3Embed, 251)] {
            let circ = B3Frame::new(f, K, 1).circuit();
            let d = RgDesc::compile_form(&circ.lookups, f).expect("compile");
            assert_eq!((d.n_look(), d.form(), d.gain()), (want, f, false));
            for (j, l) in circ.lookups.iter().enumerate() {
                let (kind, arg, tag) = d.look_words(j).expect("row");
                assert_eq!(u64::from(tag), l.kind.table_tag(), "{f:?} lookup {j}");
                if l.kind == RgKind::Tuple(RgTag::D63) {
                    assert_eq!((kind, arg, tag), (RG_KIND_TUPLE, 10, 35));
                    d63 += 1;
                }
                for (h, x) in std::iter::once(&l.key).chain(l.vals.iter()).enumerate() {
                    let w: Vec<(u32, u64)> = x.terms.iter().map(|&(a, c)| (u32::from(a), canon(c))).collect();
                    assert_eq!(d.form_terms(j, h).expect("form"), w, "{f:?} lookup {j} form {h}");
                }
            }
            assert!(d.term_atom.iter().all(|&a| (a as usize) < f.n_atoms()));
            assert!(RgDesc::compile(&circ.lookups, false).unwrap_err().starts_with(NAME_RG_DESC), "T7 refuses a B.3 record");
            let mut hist = [0usize; 17];
            for j in 0..d.n_look() {
                hist[d.form_terms(j, 0).unwrap().len()] += 1;
            }
            eprintln!("[M] RG_B3_DESC form={f:?} lookups={want} key_terms_hist={hist:?}");
        }
        assert!(d63 >= 2, "each B.3 cast-in core reads D63");
        assert!(rg_kind_words(RgKind::Tuple(RgTag::D63)).unwrap_err().starts_with(NAME_RG_DESC));
        for t in RgTag::ALL {
            assert_eq!(rg_kind_words(RgKind::Tuple(t)), rg_kind_words_form(RgKind::Tuple(t), B3Embed), "{t:?}");
        }
        let t7 = circuit(false);
        assert_eq!(RgDesc::compile_form(&t7.lookups, T7).unwrap(), RgDesc::compile(&t7.lookups, false).unwrap());
        let z = || form(&[], 0);
        let past_dense = spec(RgKind::Range(8), form(&[(475, 1)], 0), [z(), z(), z()]);
        assert!(RgDesc::compile_form(std::slice::from_ref(&past_dense), B3Dense).unwrap_err().contains("atom 475"));
        assert!(RgDesc::compile_form(std::slice::from_ref(&past_dense), B3Embed).is_ok());
        let past_embed = spec(RgKind::Range(8), form(&[(544, 1)], 0), [z(), z(), z()]);
        assert!(RgDesc::compile_form(std::slice::from_ref(&past_embed), B3Embed).unwrap_err().contains("atom 544"));
        let terms = |n: u16| -> Vec<(u16, u64)> { (0..n).map(|a| (a, 1)).collect() };
        let wide = spec(RgKind::Range(8), form(&terms(9), 0), [z(), z(), z()]);
        let cap = spec(RgKind::Range(8), form(&terms(8), 0), [z(), z(), z()]);
        for f in [B3Dense, B3Embed] {
            let e = RgDesc::compile_form(std::slice::from_ref(&wide), f).unwrap_err();
            assert!(e.contains("9 terms, at most 8"), "{f:?}: {e}");
            assert!(RgDesc::compile_form(std::slice::from_ref(&cap), f).is_ok());
        }
        assert!(RgDesc::compile_form(std::slice::from_ref(&wide), T7).is_ok(), "T7 keeps 16 key terms");
    }

    #[cfg(feature = "cuda_kernels")]
    mod gpu {
        use super::*;
        use std::collections::HashMap;
        use zkml_reduction::tv::fp32_rne_ref::AdamHyper;
        use zkml_reduction::tv::opt_lean_ref::{self as lr, ParamIn, StepIn};
        use zkml_reduction::tv::SplitMix;

        const N: usize = 1 << K;
        const OSTRIDE: u64 = 256;
        const DHI: usize = 32;
        const GAIN: (usize, usize) = (32, 40);
        const TILES: [i32; 4] = [5, -3, 0, 0];
        const SHIFT: u32 = 4;
        const GAINS: [f32; 8] = [1.0, 0.875, -0.25, 0.0, 3.5, 1.5e-3, 2.0, 0.5];

        fn device_present() -> bool {
            // SAFETY: no arguments.
            let ok = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !ok {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set but no CUDA device");
                eprintln!("RG_GPU_SKIP no CUDA device");
            }
            ok
        }

        fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
            let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
            let s = if signed { r.below(2) as u32 } else { 0 };
            (s << 31) | (e << 23) | r.below(1 << 23) as u32
        }

        fn centered(x: u64) -> i64 {
            const P: u64 = 0xFFFF_FFFF_0000_0001;
            if x <= (P - 1) / 2 { x as i64 } else { -((P - x) as i64) }
        }

        struct Fix {
            circ: OptLeanCircuit,
            desc: RgDesc,
            c: u32,
            /// The 418 atoms of each row and its decay bit.
            atoms: Vec<Vec<u64>>,
            dmask: Vec<bool>,
            /// The SoA oracle: 404 cell columns, then 10 bridge columns.
            oracle: Vec<u64>,
        }

        fn fixture() -> Fix {
            let hyper: AdamHyper =
                adam_hyper(2, 3e-4f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits(), 0.95f32.to_bits(), 1e-8f32.to_bits())
                    .expect("hyper");
            let c = 0.5f32.to_bits();
            let circ = circuit(true);
            let desc = RgDesc::compile(&circ.lookups, true).expect("desc");
            let mut r = SplitMix(0x5EED_06A7);
            let mut oracle = vec![0u64; (RG_NCELLS_G + RG_NBRIDGE) * N];
            let (mut atoms, mut dmask) = (Vec::with_capacity(N), Vec::with_capacity(N));
            for x in 0..N {
                let st = StepIn { hyper, c, s_t: TILES[x >> SHIFT] };
                let gain = (GAIN.0..GAIN.1).contains(&x);
                let p = if x >= GAIN.1 {
                    ParamIn { w: 0, m: 0, v: 0, g: 0, dmask: false }
                } else {
                    let mut tries = 0;
                    loop {
                        tries += 1;
                        assert!(tries < 4096, "row {x}: no packable draw");
                        let mut p = ParamIn {
                            w: rw(&mut r, 105, 127, true),
                            m: rw(&mut r, 95, 118, true),
                            v: rw(&mut r, 70, 105, false),
                            g: rw(&mut r, 95, 118, true),
                            dmask: x < DHI,
                        };
                        if gain {
                            p.w = GAINS[x - GAIN.0].to_bits();
                        }
                        if lr::pack_param_record(&p, &st).is_ok() {
                            break p;
                        }
                    }
                };
                let rec = lr::pack_param_record(&p, &st).expect("row packs");
                let a = &rec.atoms;
                let mut v = rec.cells.clone();
                v.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field, a.c, a.c_e, a.c_f, a.s_t]);
                if gain {
                    v[og::bridge_atom(og::BR_W8_FIELD)] = og::gain_field(p.w);
                }
                v.extend(og::gain_cells(p.w));
                assert_eq!(v.len(), RG_NATOMS_G);
                assert_eq!(circ.row_dmask(x), p.dmask, "row {x}");
                circ.check_row(x, &|i| B::from(v[i])).unwrap_or_else(|e| panic!("row {x}: {e:?}"));
                for j in 0..RG_NCELLS {
                    oracle[j * N + x] = v[j];
                }
                oracle[RG_NCELLS * N + x] = v[RG_NATOMS];
                oracle[(RG_NCELLS + 1) * N + x] = v[RG_NATOMS + 1];
                for k in 0..RG_NBRIDGE {
                    oracle[(RG_NCELLS_G + k) * N + x] = v[og::bridge_atom(k)];
                }
                atoms.push(v);
                dmask.push(p.dmask);
            }
            Fix { circ, desc, c, atoms, dmask, oracle }
        }

        struct Dev {
            oracle: A17DevBuf<u64>,
            dm: A17DevBuf<u8>,
            c: A17DevBuf<u32>,
            tiles: A17DevBuf<i32>,
        }

        impl Dev {
            fn upload(f: &Fix) -> Dev {
                let mut oracle = A17DevBuf::<u64>::alloc(f.oracle.len(), true).unwrap();
                oracle.upload_prefix(&f.oracle).unwrap();
                let mut dm = A17DevBuf::<u8>::alloc(N, false).unwrap();
                dm.upload_prefix(&f.dmask.iter().map(|&d| u8::from(d)).collect::<Vec<u8>>()).unwrap();
                let mut c = A17DevBuf::<u32>::alloc(1, true).unwrap();
                c.upload_prefix(&[f.c]).unwrap();
                let mut tiles = A17DevBuf::<i32>::alloc(TILES.len(), true).unwrap();
                tiles.upload_prefix(&TILES).unwrap();
                Dev { oracle, dm, c, tiles }
            }

            fn src(&self) -> RgSource<'_> {
                RgSource::from_oracle(&self.oracle, 0, RG_NCELLS_G * N, N as u64, N, true).unwrap()
            }

            fn inputs(&self) -> RgInputs<'_> {
                RgInputs { dmask: Some(&self.dm), c: &self.c, tiles: &self.tiles, tiles_off: 0, tile_shift: SHIFT }
            }
        }

        fn challenges() -> (E, [E; 3], E, ZkmlTvRgCh) {
            let e = |a: u64, b: u64, c: u64| {
                lift(B::from(a)) + E::from_coords(&[B::from(0u64), B::from(b), B::from(c)]).expect("3 coordinates")
            };
            let (g, beta, mu) = (e(0x1234_5678_9ABC, 7, 11), [e(3, 5, 9), e(0xDEAD_BEEF, 1, 2), e(17, 0, 4)], e(99, 98, 97));
            (g, beta, mu, ZkmlTvRgCh::from_ext(g, beta, mu))
        }

        /// Region-1 block offsets of the ranges, from `zkml_tv_rg_layout`.
        fn blocks() -> Vec<(u8, u64)> {
            og::RG_RANGE_WIDTHS[1..].iter().map(|&b| (b, rg_layout(RG_KIND_RANGE, u32::from(b)).unwrap().0 - RG_R0)).collect()
        }

        fn expected_index(l: &RgLookupSpec, atom: &dyn Fn(usize) -> B, dm: bool, blocks: &[(u8, u64)], tuples: &[og::RgTupleEntry]) -> u32 {
            let (key, _) = l.eval(atom, dm);
            let (ok, _) = l.check(atom, dm);
            assert!(ok, "honest leaf off its table");
            let k = canon(key);
            let e = match l.kind {
                RgKind::Range(24) | RgKind::QBound => k,
                RgKind::Range(b) => RG_R0 + blocks.iter().find(|x| x.0 == b).unwrap().1 + k,
                RgKind::Tuple(t) => {
                    let s = centered(k);
                    RG_R0 + RG_TOFF + tuples.iter().position(|x| x.tag == t && x.key == s).unwrap() as u64
                }
            };
            u32::try_from(e).unwrap()
        }

        fn entry(e: u64, blocks: &[(u8, u64)], tuples: &[og::RgTupleEntry]) -> (u64, [u64; 4]) {
            if e < RG_R0 {
                return (24, [e, 0, 0, 0]);
            }
            let r = e - RG_R0;
            if (RG_TOFF..RG_TOFF + tuples.len() as u64).contains(&r) {
                let t = &tuples[(r - RG_TOFF) as usize];
                return (t.table_tag, t.cols);
            }
            for &(b, off) in blocks {
                if (off..off + (1u64 << b)).contains(&r) {
                    return (u64::from(b), [r - off, 0, 0, 0]);
                }
            }
            (24, [0; 4])
        }

        #[test]
        fn layout_matches_the_rust_table_map() {
            let bl = blocks();
            let mut off = 0u64;
            for &(b, o) in &bl {
                if b == 8 {
                    assert_eq!(off, RG_TOFF, "the tuple block sits before width 8");
                    off += og::RG_TUPLE_BLOCK;
                }
                assert_eq!(o, off, "block {b}");
                assert_eq!(rg_layout(RG_KIND_RANGE, u32::from(b)).unwrap().1, 1u64 << b);
                off += 1u64 << b;
            }
            assert_eq!(off, og::RG_REGION1_ENTRIES);
            assert_eq!(rg_layout(RG_KIND_RANGE, 24).unwrap(), (0, RG_R0));
            assert_eq!(rg_layout(RG_KIND_QBOUND, 24).unwrap(), (0, RG_R0));
            assert_eq!(rg_layout(3, 0).unwrap(), (RG_R0, og::RG_REGION1_ENTRIES));
            let tuples = og::rg_tuple_table_entries();
            let mut at = RG_R0 + RG_TOFF;
            for (t, tag) in RgTag::ALL.iter().enumerate() {
                let (base, count) = rg_layout(RG_KIND_TUPLE, t as u32).unwrap();
                assert_eq!((base, count), (at, tuples.iter().filter(|x| x.tag == *tag).count() as u64), "tag {tag:?}");
                at += count;
            }
            assert!(rg_layout(RG_KIND_RANGE, 5).unwrap_err().starts_with(NAME_RG_SHAPE));
            assert!(rg_layout(RG_KIND_TUPLE, 10).is_err());
        }

        #[test]
        fn tuple_cols_match_rg_tuple_table_entries() {
            if !device_present() {
                return;
            }
            let got = rg_tuple_cols_dev().unwrap();
            let want: Vec<u64> = og::rg_tuple_table_entries().iter().flat_map(|e| e.cols).collect();
            assert_eq!(got, want);
        }

        #[test]
        fn layout_form_adds_the_d63_block_and_keeps_t7() {
            use og::OptForm::{B3Dense, B3Embed, T7};
            let tuples = og::rg_tuple_table_entries_b3();
            assert_eq!(tuples.len(), RG_NTUPLE_B3);
            for f in [B3Dense, B3Embed] {
                for &b in og::RG_RANGE_WIDTHS {
                    assert_eq!(rg_layout_form(f, RG_KIND_RANGE, u32::from(b)), rg_layout(RG_KIND_RANGE, u32::from(b)), "width {b}");
                }
                assert_eq!(rg_layout_form(f, RG_KIND_QBOUND, 24), rg_layout(RG_KIND_QBOUND, 24));
                assert_eq!(rg_layout_form(f, 3, 0).unwrap(), (RG_R0, og::RG_REGION1_ENTRIES));
                let mut at = RG_R0 + RG_TOFF;
                for (t, tag) in RgTag::ALL_B3.iter().enumerate() {
                    let (base, count) = rg_layout_form(f, RG_KIND_TUPLE, t as u32).unwrap();
                    assert_eq!((base, count), (at, tuples.iter().filter(|x| x.tag == *tag).count() as u64), "{f:?} tag {tag:?}");
                    if t < RgTag::ALL.len() {
                        assert_eq!(rg_layout(RG_KIND_TUPLE, t as u32).unwrap(), (base, count), "T7 tag {tag:?} keeps its range");
                    }
                    at += count;
                }
                assert_eq!(at, RG_R0 + RG_TOFF + RG_NTUPLE_B3 as u64);
                assert!(rg_layout_form(f, RG_KIND_TUPLE, RG_NTAGS_B3 as u32).is_err());
            }
            assert_eq!(rg_layout_form(B3Dense, RG_KIND_TUPLE, 10).unwrap(), (RG_R0 + RG_TOFF + RG_NTUPLE as u64, 64));
            assert!(rg_layout_form(T7, RG_KIND_TUPLE, 10).is_err());
            let (mut b, mut c) = (0u64, 0u64);
            // SAFETY: valid out-pointers; a bad form returns before a read.
            assert_eq!(unsafe { zkml_tv_rg_layout_form(3, RG_KIND_RANGE, 8, &mut b, &mut c) }, -2);
        }

        #[test]
        fn tuple_cols_b3_match_rg_tuple_table_entries_b3() {
            if !device_present() {
                return;
            }
            let want: Vec<u64> = og::rg_tuple_table_entries_b3().iter().flat_map(|e| e.cols).collect();
            assert_eq!(want.len(), 4 * RG_NTUPLE_B3);
            assert_eq!(rg_tuple_cols_form_dev(og::OptForm::B3Dense).unwrap(), want);
            assert_eq!(rg_tuple_cols_form_dev(og::OptForm::B3Embed).unwrap(), want);
            let t7 = rg_tuple_cols_form_dev(og::OptForm::T7).unwrap();
            assert_eq!(t7, rg_tuple_cols_dev().unwrap());
            assert_eq!(&want[..4 * RG_NTUPLE], &t7[..], "the B.3 block extends the T7 block");
            let mut x = A17DevBuf::<u64>::alloc(4, false).unwrap();
            // SAFETY: a bad form is refused before any launch.
            assert_eq!(unsafe { zkml_tv_rg_tuple_cols_form_dev(x.as_mut_ptr(), 3, null_mut()) }, -2);
            eprintln!("[M] RG_B3_TUPLES entries={RG_NTUPLE_B3} words={} t7_prefix_equal={RG_NTUPLE} mismatches=0", want.len());
        }

        /// The B.3 fold read straight from the GPU pack of each form: leaves
        /// and indices against the CPU twin, then the multiplicities and the
        /// 755-entry table (every D63 entry probed).
        #[test]
        fn b3_leaves_indices_mult_and_table_match_the_cpu_twin() {
            use crate::tv::opt_lean_pack_gpu::{self as olp, b3_fix};
            if !device_present() {
                return;
            }
            let (g, beta, mu, ch) = challenges();
            let (bl, tuples) = (blocks(), og::rg_tuple_table_entries_b3());
            let mut m = RgMultDev::alloc().unwrap();
            let mut hist: HashMap<u32, u64> = HashMap::new();
            let (mut leaves_checked, mut d63_leaves, mut total) = (0usize, 0usize, 0u64);
            for (form, seed) in [(og::OptForm::B3Dense, 0x9B3Du64), (og::OptForm::B3Embed, 0x9B3E)] {
                let f = b3_fix::B3Fix::build(form, K, seed);
                let circ = f.fr.circuit();
                let desc = RgDesc::compile_form(&circ.lookups, form).unwrap();
                let dev = b3_fix::B3Dev::upload(&f.fr, &f.ps);
                let geom = olp::OptLeanB3Geom::dense(form, N, f.fr.shift).unwrap();
                let mut chunk = olp::OptLeanB3ChunkDev::alloc(geom, false).unwrap();
                olp::pack_b3_chunk_dev(&mut chunk, &dev.inputs(), &b3_fix::hyper_of(&f.fr), 0).unwrap();
                let su = N as u64;
                let src = RgSource::from_parts_form(chunk.cols().unwrap(), 0, su, chunk.bridge().unwrap(), 0, su, N, form).unwrap();
                let inp = RgInputs { dmask: Some(&dev.dm), c: &dev.c, tiles: &dev.tiles, tiles_off: 0, tile_shift: f.fr.shift };
                let nl = desc.n_look();
                let mut lv = RgLeavesDev::alloc(nl, OSTRIDE, true, true).unwrap();
                lv.index_pass(&desc, &src, &inp).unwrap();
                lv.leaf_pass(&desc, &ch, &src, &inp).unwrap();
                let mut idx = vec![0u32; nl * OSTRIDE as usize];
                lv.idx().unwrap().download_secret_for_gate_test(&mut idx).unwrap();
                let mut out = vec![0u64; RG_LEAF_WORDS * nl * OSTRIDE as usize];
                lv.out().unwrap().download_secret_for_gate_test(&mut out).unwrap();
                for (j, l) in circ.lookups.iter().enumerate() {
                    for i in 0..OSTRIDE as usize {
                        let at = j * OSTRIDE as usize + i;
                        let leaf = &out[RG_LEAF_WORDS * at..RG_LEAF_WORDS * (at + 1)];
                        if i >= N {
                            assert_eq!((idx[at], leaf), (RG_NONE, &[0, 0, 0, 1, 0, 0][..]), "{form:?} pad ({j}, {i})");
                            continue;
                        }
                        let v = f.atoms(i);
                        let atom = |a: usize| B::from(v[a]);
                        let e = expected_index(l, &atom, f.fr.dmask(i), &bl, &tuples);
                        assert_eq!(idx[at], e, "{form:?} index ({j}, {i})");
                        *hist.entry(e).or_default() += 1;
                        let q = ext_words(g - l.fold(&atom, f.fr.dmask(i), beta, mu));
                        assert_eq!(leaf, &[1, 0, 0, q[0], q[1], q[2]][..], "{form:?} leaf ({j}, {i})");
                        leaves_checked += 1;
                        d63_leaves += usize::from(l.kind == RgKind::Tuple(RgTag::D63));
                    }
                }
                let t7_src = RgSource::from_oracle(chunk.cols().unwrap(), 0, 0, su, N, false).unwrap();
                assert!(lv.index_pass(&desc, &t7_src, &inp).unwrap_err().starts_with(NAME_RG_SHAPE), "form mismatch");
                if form == og::OptForm::B3Dense {
                    let z = || super::form(&[], 0);
                    let key = super::form(&[(11, 0); RG_MAX_KEY_TERMS_B3], 0);
                    let mut wide = RgDesc::compile_form(&[super::spec(RgKind::Range(8), key, [z(), z(), z()])], form).unwrap();
                    let mut lw = RgLeavesDev::alloc(1, OSTRIDE, true, true).unwrap();
                    lw.index_pass(&wide, &src, &inp).expect("8 key terms fold");
                    wide.term_atom.push(11);
                    wide.term_coef.push(0);
                    wide.form_ptr[1..].iter_mut().for_each(|p| *p += 1);
                    assert_eq!(wide.form_terms(0, 0).unwrap().len(), RG_MAX_KEY_TERMS_B3 + 1);
                    let e = lw.index_pass(&wide, &src, &inp).unwrap_err();
                    assert!(e.starts_with(NAME_RG_STAGE) && e.ends_with("returned -2"), "9-term B.3 key: {e}");
                }
                lv.index_pass(&desc, &src, &inp).unwrap();
                m.accum(&lv, N).unwrap();
                total += (nl * N) as u64;
            }
            let mut mult = vec![0u64; RG_NTAB];
            m.mult().download_secret_for_gate_test(&mut mult).unwrap();
            assert_eq!(mult.iter().sum::<u64>(), total);
            for (&e, &cnt) in &hist {
                assert_eq!(mult[e as usize], cnt, "mult[{e}]");
            }
            assert_eq!(mult.iter().filter(|&&x| x != 0).count(), hist.len());

            let d63 = RG_R0 + RG_TOFF + RG_NTUPLE as u64;
            let mut tab = RgTableDev::alloc().unwrap();
            tab.build_form(&ch, &m, og::OptForm::B3Dense).unwrap();
            let mut probe: Vec<u64> = (0..64).map(|u| d63 + u).collect();
            probe.extend([0, 1, RG_R0 - 1, RG_R0 + RG_TOFF, RG_R0 + RG_TOFF + RG_NTUPLE_B3 as u64, RG_NTAB as u64 - 1]);
            for &(b, off) in &bl {
                probe.extend([RG_R0 + off, RG_R0 + off + (1u64 << b) - 1]);
            }
            probe.extend(hist.keys().map(|&e| u64::from(e)));
            let read = |t: &RgTableDev, e: u64| -> Vec<u64> {
                (0..RG_LEAF_WORDS).map(|w| t.tab().read_secret_for_gate_test(RG_LEAF_WORDS * e as usize + w).unwrap()).collect()
            };
            for &e in &probe {
                let (tag, cols) = entry(e, &bl, &tuples);
                let q = ext_words(g - og::rg_fold(tag, cols.map(B::from), beta, mu));
                assert_eq!(read(&tab, e), [mult[e as usize], 0, 0, q[0], q[1], q[2]], "B.3 table entry {e}");
            }
            let mut t7 = RgTableDev::alloc().unwrap();
            t7.build(&ch, &m).unwrap();
            let t7_tuples = og::rg_tuple_table_entries();
            let (tag0, cols0) = entry(d63, &bl, &t7_tuples);
            let q0 = ext_words(g - og::rg_fold(tag0, cols0.map(B::from), beta, mu));
            assert_eq!(read(&t7, d63)[3..], q0[..], "control: the T7 table holds no D63 entry");
            assert_ne!(read(&t7, d63)[3..], read(&tab, d63)[3..], "control: the 2 tables differ at D63 key 0");
            for e in [RG_R0 + RG_TOFF, RG_R0 + RG_TOFF + RG_NTUPLE as u64 - 1, 7, RG_R0 + 5] {
                assert_eq!(read(&t7, e), read(&tab, e), "entry {e} is shared by both tables");
            }
            m.scrub().unwrap();
            tab.scrub().unwrap();
            t7.scrub().unwrap();
            assert_eq!(rg_scrub_failures(), 0);
            eprintln!(
                "[M] RG_B3_FOLD forms=2 rows={N} leaves_checked={leaves_checked} d63_leaves={d63_leaves} distinct_entries={} \
                 table_probes={} d63_probes=64 mismatches=0",
                hist.len(),
                probe.len()
            );
        }

        #[test]
        fn gpu_leaves_indices_mult_and_table_match_the_cpu_twin() {
            if !device_present() {
                return;
            }
            let f = fixture();
            let dev = Dev::upload(&f);
            let (g, beta, mu, ch) = challenges();
            let (bl, tuples) = (blocks(), og::rg_tuple_table_entries());
            let nl = f.desc.n_look();
            let mut lv = RgLeavesDev::alloc(nl, OSTRIDE, true, true).unwrap();
            lv.index_pass(&f.desc, &dev.src(), &dev.inputs()).unwrap();
            lv.leaf_pass(&f.desc, &ch, &dev.src(), &dev.inputs()).unwrap();
            let mut idx = vec![0u32; nl * OSTRIDE as usize];
            lv.idx().unwrap().download_secret_for_gate_test(&mut idx).unwrap();
            let mut out = vec![0u64; RG_LEAF_WORDS * nl * OSTRIDE as usize];
            lv.out().unwrap().download_secret_for_gate_test(&mut out).unwrap();
            let mut hist: HashMap<u32, u64> = HashMap::new();
            for (j, l) in f.circ.lookups.iter().enumerate() {
                for i in 0..OSTRIDE as usize {
                    let at = j * OSTRIDE as usize + i;
                    let leaf = &out[RG_LEAF_WORDS * at..RG_LEAF_WORDS * (at + 1)];
                    if i >= N {
                        assert_eq!((idx[at], leaf), (RG_NONE, &[0, 0, 0, 1, 0, 0][..]), "pad ({j}, {i})");
                        continue;
                    }
                    let atom = |a: usize| B::from(f.atoms[i][a]);
                    let e = expected_index(l, &atom, f.dmask[i], &bl, &tuples);
                    assert_eq!(idx[at], e, "index ({j}, {i})");
                    *hist.entry(e).or_default() += 1;
                    let q = ext_words(g - l.fold(&atom, f.dmask[i], beta, mu));
                    assert_eq!(leaf, &[1, 0, 0, q[0], q[1], q[2]][..], "leaf ({j}, {i})");
                }
            }

            let mut m = RgMultDev::alloc().unwrap();
            m.accum(&lv, N).unwrap();
            let mut mult = vec![0u64; RG_NTAB];
            m.mult().download_secret_for_gate_test(&mut mult).unwrap();
            assert_eq!(mult.iter().sum::<u64>(), (nl * N) as u64);
            for (&e, &cnt) in &hist {
                assert_eq!(mult[e as usize], cnt, "mult[{e}]");
            }
            assert_eq!(mult.iter().filter(|&&x| x != 0).count(), hist.len());

            let mut tab = RgTableDev::alloc().unwrap();
            tab.build(&ch, &m).unwrap();
            let mut probe: Vec<u64> = vec![0, 1, 12_345, RG_R0 - 1, RG_R0 + RG_TOFF + RG_NTUPLE as u64, RG_R0 + og::RG_REGION1_ENTRIES, RG_NTAB as u64 - 1];
            for &(b, off) in &bl {
                probe.extend([RG_R0 + off, RG_R0 + off + (1u64 << b) - 1]);
            }
            probe.extend([0u64, 49, 50, 690].map(|u| RG_R0 + RG_TOFF + u));
            probe.extend(hist.keys().map(|&e| u64::from(e)));
            for e in probe {
                let (tag, cols) = entry(e, &bl, &tuples);
                let q = ext_words(g - og::rg_fold(tag, cols.map(B::from), beta, mu));
                let got: Vec<u64> = (0..RG_LEAF_WORDS)
                    .map(|w| tab.tab().read_secret_for_gate_test(RG_LEAF_WORDS * e as usize + w).unwrap())
                    .collect();
                assert_eq!(got, [mult[e as usize], 0, 0, q[0], q[1], q[2]], "table entry {e}");
            }

            lv.scrub().unwrap();
            lv.out().unwrap().download_secret_for_gate_test(&mut out).unwrap();
            lv.idx().unwrap().download_secret_for_gate_test(&mut idx).unwrap();
            assert!(out.iter().all(|&x| x == 0) && idx.iter().all(|&x| x == 0), "R-SC3 scrub of the leaves");
            m.scrub().unwrap();
            m.mult().download_secret_for_gate_test(&mut mult).unwrap();
            assert!(mult.iter().all(|&x| x == 0), "R-SC3 scrub of the multiplicities");
            tab.scrub().unwrap();
            assert_eq!(tab.tab().read_secret_for_gate_test(RG_LEAF_WORDS * RG_NTAB - 1).unwrap(), 0);
            assert_eq!(rg_scrub_failures(), 0);
        }

        #[test]
        fn off_table_leaf_is_refused_counted_and_scrubbed() {
            if !device_present() {
                return;
            }
            let f = fixture();
            let row = 3usize;
            let (j, a) = f
                .circ
                .lookups
                .iter()
                .enumerate()
                .find_map(|(j, l)| match l.kind {
                    RgKind::Range(b) if b < 24 => l.key.terms.iter().find(|t| (t.0 as usize) < RG_NCELLS).map(|t| (j, t.0 as usize)),
                    _ => None,
                })
                .expect("a range leaf on a cell");
            let mut forged = f.atoms[row].clone();
            forged[a] = [0xFFFF_FFFF_0000_0000u64, 1 << 40, 0xDEAD_BEEF_0000]
                .into_iter()
                .find(|&v| {
                    let mut t = forged.clone();
                    t[a] = v;
                    !f.circ.lookups[j].check(&|i| B::from(t[i]), f.dmask[row]).0
                })
                .expect("an off-table value");
            let want = f.circ.lookups.iter().filter(|l| !l.check(&|i| B::from(forged[i]), f.dmask[row]).0).count() as u64;
            assert!(want >= 1);
            let mut dev = Dev::upload(&f);
            dev.oracle.write_one(a * N + row, forged[a]).unwrap();
            let mut lv = RgLeavesDev::alloc(f.desc.n_look(), OSTRIDE, true, true).unwrap();
            let e = lv.index_pass(&f.desc, &dev.src(), &dev.inputs()).unwrap_err();
            assert!(e.starts_with(NAME_RG_REFUSED), "{e}");
            let mut idx = vec![1u32; f.desc.n_look() * OSTRIDE as usize];
            lv.idx().unwrap().download_secret_for_gate_test(&mut idx).unwrap();
            assert!(idx.iter().all(|&x| x == 0), "a refused index pass scrubs its indices");
            assert_eq!(lv.index_pass_keep_off_table_for_gate_test(&f.desc, &dev.src(), &dev.inputs()).unwrap(), want);
            let (_, _, _, ch) = challenges();
            assert!(lv.leaf_pass(&f.desc, &ch, &dev.src(), &dev.inputs()).unwrap_err().starts_with(NAME_RG_REFUSED));
            assert_eq!(lv.leaf_pass_keep_off_table_for_gate_test(&f.desc, &ch, &dev.src(), &dev.inputs()).unwrap(), want);
            lv.index_pass_keep_off_table_for_gate_test(&f.desc, &dev.src(), &dev.inputs()).unwrap();
            let mut m = RgMultDev::alloc().unwrap();
            assert_eq!(m.accum_keep_off_table_for_gate_test(&lv, N).unwrap(), want);
            assert!(m.accum(&lv, N).unwrap_err().starts_with(NAME_RG_REFUSED));
            assert_eq!(rg_scrub_failures(), 0);
        }

        #[test]
        fn null_decay_mask_is_refused_when_the_descriptor_reads_it() {
            if !device_present() {
                return;
            }
            let f = fixture();
            assert!(f.desc.has_dmask_coef());
            let dev = Dev::upload(&f);
            let src = dev.src();
            let nodm = RgInputs { dmask: None, ..dev.inputs() };
            let (_, _, _, ch) = challenges();
            let mut lv = RgLeavesDev::alloc(f.desc.n_look(), OSTRIDE, true, true).unwrap();
            let refusals = [
                lv.index_pass(&f.desc, &src, &nodm).unwrap_err(),
                lv.leaf_pass(&f.desc, &ch, &src, &nodm).unwrap_err(),
                lv.index_pass_keep_off_table_for_gate_test(&f.desc, &src, &nodm).unwrap_err(),
                lv.leaf_pass_keep_off_table_for_gate_test(&f.desc, &ch, &src, &nodm).unwrap_err(),
            ];
            for (i, e) in refusals.iter().enumerate() {
                assert!(e.starts_with(NAME_RG_SHAPE) && e.contains("decay mask"), "case {i}: {e}");
            }
            let plain: Vec<RgLookupSpec> = f
                .circ
                .lookups
                .iter()
                .filter(|l| std::iter::once(&l.key).chain(l.vals.iter()).all(|x| canon(x.dmask_coef) == 0))
                .cloned()
                .collect();
            assert!(!plain.is_empty() && plain.len() < f.circ.lookups.len());
            let d0 = RgDesc::compile(&plain, true).unwrap();
            assert!(!d0.has_dmask_coef());
            let mut l0 = RgLeavesDev::alloc(d0.n_look(), OSTRIDE, true, true).unwrap();
            l0.index_pass(&d0, &src, &nodm).unwrap();
            l0.leaf_pass(&d0, &ch, &src, &nodm).unwrap();
            lv.index_pass(&f.desc, &src, &dev.inputs()).unwrap();
            assert_eq!(rg_scrub_failures(), 0);
        }

        #[test]
        fn public_and_short_buffers_are_refused() {
            if !device_present() {
                return;
            }
            let f = fixture();
            let dev = Dev::upload(&f);
            let mut public = A17DevBuf::<u64>::alloc(f.oracle.len(), false).unwrap();
            public.upload_prefix(&f.oracle).unwrap();
            let e = RgSource::from_oracle(&public, 0, RG_NCELLS_G * N, N as u64, N, true).err().unwrap();
            assert!(e.starts_with(NAME_RG_SECRET), "{e}");
            let short = [
                RgSource::from_oracle(&dev.oracle, RG_NBRIDGE * N + 1, RG_NCELLS_G * N, N as u64, N, true).err(),
                RgSource::from_oracle(&dev.oracle, 0, RG_NCELLS_G * N + 1, N as u64, N, true).err(),
                RgSource::from_oracle(&dev.oracle, 0, 0, N as u64 - 1, N, true).err(),
                RgSource::from_oracle(&dev.oracle, 0, 0, N as u64, 0, true).err(),
                RgSource::from_oracle(&dev.oracle, usize::MAX, 0, N as u64, N, true).err(),
            ];
            for (i, e) in short.iter().enumerate() {
                assert!(e.as_ref().is_some_and(|e| e.starts_with(NAME_RG_SHAPE)), "case {i}: {e:?}");
            }
            let mut pc = A17DevBuf::<u32>::alloc(1, false).unwrap();
            pc.upload_prefix(&[f.c]).unwrap();
            let mut pt = A17DevBuf::<i32>::alloc(4, false).unwrap();
            pt.upload_prefix(&TILES).unwrap();
            let mut lv = RgLeavesDev::alloc(f.desc.n_look(), OSTRIDE, true, true).unwrap();
            let src = dev.src();
            let bad_c = RgInputs { c: &pc, ..dev.inputs() };
            assert!(lv.index_pass(&f.desc, &src, &bad_c).unwrap_err().starts_with(NAME_RG_SECRET));
            let bad_t = RgInputs { tiles: &pt, ..dev.inputs() };
            assert!(lv.index_pass(&f.desc, &src, &bad_t).unwrap_err().starts_with(NAME_RG_SECRET));
            let past = RgInputs { tiles_off: 1, ..dev.inputs() };
            assert!(lv.index_pass(&f.desc, &src, &past).unwrap_err().starts_with(NAME_RG_SHAPE));
            let plain = RgDesc::compile(&circuit(false).lookups, false).unwrap();
            assert!(lv.index_pass(&plain, &src, &dev.inputs()).unwrap_err().starts_with(NAME_RG_SHAPE));
            assert!(RgLeavesDev::alloc(1, 128, true, false).err().unwrap().starts_with(NAME_RG_SHAPE));
            assert!(RgLeavesDev::alloc(1, 300, true, false).err().unwrap().starts_with(NAME_RG_SHAPE));
            assert!(RgLeavesDev::alloc(0, 256, true, false).err().unwrap().starts_with(NAME_RG_SHAPE));
            assert!(RgLeavesDev::alloc(1, 256, false, false).err().unwrap().starts_with(NAME_RG_SHAPE));
            let mut no_idx = RgLeavesDev::alloc(f.desc.n_look(), OSTRIDE, true, false).unwrap();
            assert!(no_idx.index_pass(&f.desc, &src, &dev.inputs()).unwrap_err().starts_with(NAME_RG_SHAPE));
        }
    }
}
