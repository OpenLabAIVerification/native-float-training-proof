//! Stage B.3 Layer `l` backward prover on the GPU: the device twin of
//! `layer_bwd_oracle::prover::prove` (spec v2.6, sections 2.3, 2.4, 3.1 and
//! 4.2). Author: Deepak Buddha.
//!
//! - Pack, pre-DS ([`pack_layer_o1_gpu`]): the `L12` `P_h` division and the
//!   26 compact casts (`bwd_cast_b3.cu`, then the column copy of
//!   `b3_bzc_gpu.cu`), their `ShiftPair` and power multiplicities
//!   (`bwd_o2_cast_y.cu`), `N8` and VJP Step A (`bwd_norm_b3.cu`) and the
//!   `NormShift` multiplicities (`b3_bzc_gpu.cu`), in place on O1.
//! - Prove, post-DS ([`prove_layer_bwd_gpu`]), in the event order of
//!   `verify_layer_bwd_at`: the statement, the division, every cast, group
//!   and fixed arm ([`prove_bzc_gpu`], virtual atoms built on the device;
//!   an arm off the device plan is refused, there is no host arm), `rho2`,
//!   the O2 `Y` cells, the O2 root, `kappa`, the masked `m_0` reads (device
//!   folds, never in the clear), `b1`, `b2`, `gamma*` and the LogUp
//!   challenges.
//! - Device checks: the leaves of every layer lookup and table
//!   ([`layer_leaves_gpu`]) and the O2 LogUp* identity with its block-table
//!   balances ([`star_check_gpu`]).
//!
//! Gaps (exact; each is owed before a row of record):
//! - G-L2-NORM: `bwd_norm_b3.cu` packs the v2.5 group form (no `C2En`, `Fl`,
//!   `Es` limbs, `ULo`, `Tco` or leg selectors), so the 11 groups and VJP
//!   Step B come packed in O1 from the caller.
//! - Cast grids: a `Grid::Atom` site (1 atom word per tile) reads its
//!   per-tile `int32` grid from the caller's device buffer (D2D, no host).
//! - G-L2-VIRT: `Push` atoms come from the column copy at `t_b` 1 and 2 and
//!   the leaf kernel; exact on the 253 valid codes only.
//! - G-L2-AUX: the arm masks, the `m_0` homes, the `int64` fixed inputs and
//!   `Mr` (the 2^24 range multiplicities) come from the caller.
//!
//! Secrecy (R-SC3): O1, O2, scratch, virtual and leaf buffers are secret and
//! scrubbed. Only proofs, chain words, challenges, the public `P_h` row
//! sums, the masked `m_0` reads, flags and refusal counts reach the host.

use crate::tv::b3_bzc_gpu::BzcHostStatement;
use zkml_reduction::fasr_next::nonneg_div::DIV_STMT;
use zkml_reduction::tv::layer_bwd_oracle::{LayerArm, LayerBwdLayout, Skip};

pub const NAME_LAYER_GPU: &str = "b3 layer backward GPU prover";

/// 1 zero-check of a layer against the device plan limits.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmFit {
    pub arm: LayerArm,
    pub k: usize,
    pub nf: usize,
    pub gates: usize,
    pub virts: usize,
    pub fits: Result<(), String>,
}

/// Every zero-check of `lay` (division first) and whether the GPU plan
/// takes it; host only.
pub fn layer_arm_census(lay: &LayerBwdLayout) -> Result<Vec<ArmFit>, String> {
    let mut v = Vec::new();
    if let Some(d) = &lay.div {
        let st = d.statement()?;
        let fits = BzcHostStatement::from_deg5(&st, &[(DIV_STMT, d.encode())]).map(|_| ());
        v.push(ArmFit { arm: LayerArm::Div, k: st.k, nf: st.nf, gates: st.gates.len(), virts: 0, fits });
    }
    for a in lay.arms(&Skip::default())? {
        let fits = BzcHostStatement::from_bzc(&a.st, &[]).map(|_| ());
        v.push(ArmFit { arm: a.arm, k: a.st.zc.k, nf: a.st.zc.nf, gates: a.st.zc.gates.len(), virts: a.virts.len(), fits });
    }
    Ok(v)
}

#[cfg(feature = "cuda_kernels")]
pub use dev::*;

#[cfg(feature = "cuda_kernels")]
mod dev {
    use super::*;
    use crate::tv::b3_bzc_gpu::{
        bzc_scrub_failures, eval_logup_leaves_gpu, lu_mults_gpu, prove_bzc_gpu, LeafPlanDev, LuChalDev, LuMultsReport,
        ZkmlTvB3CastDst, ZkmlTvB3CastSrc, LEAF_WORDS,
    };
    use crate::tv::deg5_zc_gpu::ZcDevOracle;
    use crate::tv::scale_a17_gpu::{scrub_failures as a17_scrub_failures, A17DevBuf};
    use ark_ff::{Field, One, Zero};
    use std::ffi::c_void;
    use std::os::raw::c_int;
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Instant;
    use zkml_reduction::fasr_next::b1_k17::{m0_of, CastCol, Limbs};
    use zkml_reduction::tv::layer_bwd_oracle::{FixedLayout, PushTable};
    use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
    use zkml_reduction::fasr_next::fs::{absorb_ext, challenges, FsChain, Tag};
    use zkml_reduction::fasr_next::nonneg_div::leaf::{Affine, Lookup, LuChal, TableSpec, Term};
    use zkml_reduction::fasr_next::nonneg_div::{fe, DenomForm, DenomSrc, DivCol, NonnegDivLayout, NonnegDivProof};
    use zkml_reduction::goldilocks::Ext as E;
    use zkml_reduction::tv::deg5_zc::AtomSpec;
    use zkml_reduction::tv::f8_contract::{ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN};
    use zkml_reduction::tv::layer_bwd_oracle::{
        ArmSt, FCol, Grid, LCol, LayerBwdProof, LayerCastLayout, LayerCastReadSchedule, LayerCastReadSlot, LayerConsumerRead,
        Virt, NAME_STAR, O2_LOG_N, O2_SITE_CELLS, ORACLE_VIRTUAL, layer_cast_read_slots,
    };
    use zkml_reduction::wipe::SecretVec;

    const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

    // Transcript tags of the layer argument (spec v2.6 section 4.2).
    const LAYER_STMT: Tag = Tag::new(b"tv/b3/layer_stmt");
    const STAR_RHO2: Tag = Tag::new(b"tv/b3/star_rho2");
    const STAR_O2_ROOT: Tag = Tag::new(b"tv/b3/star_o2_root");
    const STAR_KAPPA: Tag = Tag::new(b"tv/b3/star_kappa");
    const STAR_M0: Tag = Tag::new(b"tv/b3/star_m0");
    const STAR_B1: Tag = Tag::new(b"tv/b3/star_b1");
    const STAR_B2: Tag = Tag::new(b"tv/b3/star_b2");
    const STAR_GAMMA: Tag = Tag::new(b"tv/b3/star_gamma");

    /// Private oracle id of the `Push` pre-tables (never committed).
    const ORACLE_PRE: u32 = 0x00B3_0001;
    const TAG_VIRT: u64 = 0x4C56;
    const TAG_M0: u64 = 0x4C4D;
    const MEMCPY_D2D: c_int = 3;
    /// Words per O2 site in the challenge buffer, then 12 global words.
    const CHAL_SITE: usize = 128;
    const CH_RHO2: usize = 54;
    const CH_B1: usize = 108;
    const CH_B2: usize = 111;
    const SITE_MULT: usize = 72;
    const SHIFT_MULT_LOG: u32 = 6;
    const POW_MULT_LOG: u32 = 3;
    /// Tile columns in `b1_k17` TILE order (2 limbs adds `L1`, `Ineg`).
    const TILE_COLS: [LCol; 18] = [
        LCol::Sig,
        LCol::Vb,
        LCol::Tb,
        LCol::Sw,
        LCol::Eb,
        LCol::Nz,
        LCol::TileMul,
        LCol::Rmo,
        LCol::Af,
        LCol::Am,
        LCol::L0,
        LCol::De,
        LCol::LbEn,
        LCol::AbsVb,
        LCol::Fs,
        LCol::InvVb,
        LCol::L1,
        LCol::Ineg,
    ];
    const FIXED_COLS: [(FCol, usize); 5] = [(FCol::AQ, 0), (FCol::AQLsb, 1), (FCol::ARLo, 3), (FCol::AROne, 4), (FCol::ASOne, 5)];

    pub const FL_CODE_LS: u32 = 1;
    pub const FL_CODE_DEN: u32 = 2;
    pub const FL_CODE_RANGE: u32 = 4;
    pub const FL_SP_LS: u32 = 8;
    pub const FL_PW_LS: u32 = 16;
    pub const FL_BLK_DEN: u32 = 32;
    pub const FL_CANON: u32 = 64;

    static L2_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

    /// Scrub failures of this bridge plus the 2 it calls (0 owed, R-SC3).
    pub fn layer_scrub_failures() -> u64 {
        L2_SCRUB_FAILURES.load(Ordering::Relaxed) + bzc_scrub_failures() + a17_scrub_failures()
    }

    /// Refuses a result while any scrub has failed (R-SC3).
    fn scrubbed() -> Result<(), String> {
        match layer_scrub_failures() {
            0 => Ok(()),
            n => Err(format!("{NAME_LAYER_GPU}: {n} scrub failures (R-SC3)")),
        }
    }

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

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct DivShapeC {
        rows: i64,
        cols: i64,
        priv_den: i32,
        e_bits: i32,
        d_bits: i32,
        d_top: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub(super) struct O2SiteC {
        code_off: i64,
        tile_off: i64,
        tstride: i64,
        log_n: i32,
        tile_log: i32,
        limbs: i32,
        reserved: i32,
    }

    unsafe extern "C" {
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
        fn zkml_tv_b3_div24_pack_dev(
            d_e: *const u64,
            d_p: *mut u64,
            d_cols: *mut u64,
            stride: u64,
            d_den: *mut u64,
            d_dinv: *mut u64,
            d_n_bad: *mut u64,
            d_or_bad: *mut u32,
            shape: DivShapeC,
            mont: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn zkml_tv_b3_cast_scrub_dev(d: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
        fn zkml_tv_b3_norm_fixed_pack_dev(
            d_x: *const i64,
            n: i64,
            sh: c_int,
            q_cap: i64,
            d_out: *mut u64,
            stride: u64,
            d_n_bad: *mut u64,
            stream: *mut c_void,
        ) -> c_int;
        fn zkml_tv_o2_cast_y_scratch(sites: *const O2SiteC, n: c_int, eq: *mut u64, part: *mut u64, fw: *mut u64) -> c_int;
        fn zkml_tv_o2_cast_y_build_dev(
            d_codes: *const u64,
            codes_words: u64,
            sites: *const O2SiteC,
            n: c_int,
            d_chal: *const u64,
            d_eq: *mut u64,
            d_part: *mut u64,
            d_o2: *mut u64,
            o2_base: u64,
            mont: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn zkml_tv_o2_cast_y_mult_dev(
            d_tiles: *const u64,
            tiles_words: u64,
            sites: *const O2SiteC,
            n: c_int,
            d_mult: *mut u64,
            mont: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn zkml_tv_o2_cast_y_check_dev(
            d_codes: *const u64,
            codes_words: u64,
            d_tiles: *const u64,
            tiles_words: u64,
            sites: *const O2SiteC,
            n: c_int,
            d_o2: *const u64,
            o2_base: u64,
            d_mult: *const u64,
            d_chal: *const u64,
            d_eq: *mut u64,
            d_fw: *mut u64,
            d_frac: *mut u64,
            d_site_flags: *mut u32,
            d_n_bad: *mut u64,
            d_or_bad: *mut u32,
            mont: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn zkml_tv_o2_cast_y_scrub_dev(d: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
        fn zkml_tv_b3_cast_expand_dev(s: *const ZkmlTvB3CastSrc, d: *const ZkmlTvB3CastDst, stream: *mut c_void) -> c_int;
        fn zkml_tv_deg5_zc_fold_dev(
            inp: *const u64,
            out: *mut u64,
            r: *const u64,
            n_out: u64,
            ntab: u32,
            in_stride: u64,
            out_stride: u64,
            base_in: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: *mut c_void) -> c_int;
        fn cudaMemcpy2DAsync(
            dst: *mut c_void,
            dpitch: usize,
            src: *const c_void,
            spitch: usize,
            width: usize,
            height: usize,
            kind: c_int,
            stream: *mut c_void,
        ) -> c_int;
    }

    // ---- helpers

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    fn ewords(e: &E) -> [u64; 3] {
        let c = e.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    }

    fn e_of(w: &[u64]) -> Result<E, String> {
        if w.len() != 3 || w.iter().any(|&x| x >= P) {
            return Err(format!("{NAME_LAYER_GPU}: non-canonical value {w:?}"));
        }
        E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).ok_or_else(|| format!("{NAME_LAYER_GPU}: value {w:?}"))
    }

    fn sync0(site: &str) -> Result<(), String> {
        // SAFETY: synchronizes stream 0; no pointer arguments.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
        if rc != 0 {
            return Err(format!("{NAME_LAYER_GPU}::{site}: stream sync failed (rc={rc})"));
        }
        Ok(())
    }

    fn launched(site: &str, rc: c_int) -> Result<(), String> {
        let ran = sync0(site);
        if rc != 0 || ran.is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            let mut why = vec![format!("rc={rc}")];
            why.extend(ran.err());
            return Err(format!("{NAME_LAYER_GPU}::{site}: refused ({})", why.join("; ")));
        }
        Ok(())
    }

    fn secret(what: &str, b: &A17DevBuf<u64>) -> Result<(), String> {
        if !b.is_secret() {
            return Err(format!("{NAME_LAYER_GPU}: {what} buffer is public"));
        }
        Ok(())
    }

    fn span_ok(len: usize, at: u64, n: u64, what: &str) -> Result<(), String> {
        match at.checked_add(n) {
            Some(end) if end <= len as u64 => Ok(()),
            _ => Err(format!("{NAME_LAYER_GPU}: {what} [{at}, +{n}) past {len} cells")),
        }
    }

    fn counter() -> Result<A17DevBuf<u64>, String> {
        let mut b = A17DevBuf::<u64>::alloc(1, false)?;
        b.memset_prefix(1, 0)?;
        Ok(b)
    }

    fn why_word() -> Result<A17DevBuf<u32>, String> {
        let mut b = A17DevBuf::<u32>::alloc(1, false)?;
        b.memset_prefix(1, 0)?;
        Ok(b)
    }

    fn e_buf(e: E) -> Result<A17DevBuf<u64>, String> {
        let mut b = A17DevBuf::<u64>::alloc(3, false)?;
        b.upload_prefix(&ewords(&e))?;
        Ok(b)
    }

    type ScrubFn = unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> c_int;

    /// R-SC3 zeroing of a whole buffer on stream 0, then a drain.
    fn scrub(b: &mut A17DevBuf<u64>, site: &str) -> Result<(), String> {
        scrub_by(zkml_tv_o2_cast_y_scrub_dev, b, site)
    }

    /// As `scrub`, by the zeroing routine of the kernel that owns the buffer.
    fn scrub_by(f: ScrubFn, b: &mut A17DevBuf<u64>, site: &str) -> Result<(), String> {
        let bytes = b.len() * 8;
        if bytes == 0 {
            return Ok(());
        }
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        // SAFETY: the buffer owns `bytes` of live device memory.
        let rc = unsafe { f(b.as_mut_ptr() as *mut c_void, bytes, null_mut()) };
        let ran = sync0(site);
        if rc != 0 || ran.is_err() {
            L2_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_LAYER_GPU}::{site}: scrub failed (rc={rc})"));
        }
        Ok(())
    }

    /// Device copy of `n` words; the caller owns both spans.
    unsafe fn copy_words(dst: *mut u64, src: *const u64, n: usize, site: &str) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: the caller checked both spans of `n` words.
        let rc = unsafe { cudaMemcpyAsync(dst as *mut c_void, src as *const c_void, n * 8, MEMCPY_D2D, null_mut()) };
        launched(site, rc)
    }

    /// Device copy of `n` `int32` words; the caller owns both spans.
    unsafe fn copy_i32(dst: *mut i32, src: *const i32, n: usize, site: &str) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: the caller checked both spans of `n` words.
        let rc = unsafe { cudaMemcpyAsync(dst as *mut c_void, src as *const c_void, n * 4, MEMCPY_D2D, null_mut()) };
        launched(site, rc)
    }

    /// Device copy of `h` rows of `w` words, pitches in words.
    unsafe fn copy_rows(dst: *mut u64, dp: usize, src: *const u64, sp: usize, w: usize, h: usize, site: &str) -> Result<(), String> {
        if w == 0 || h == 0 {
            return Ok(());
        }
        // SAFETY: the caller checked every row of both spans.
        let rc = unsafe { cudaMemcpy2DAsync(dst as *mut c_void, dp * 8, src as *const c_void, sp * 8, w * 8, h, MEMCPY_D2D, null_mut()) };
        launched(site, rc)
    }

    fn zero_chal() -> LuChal {
        LuChal { gamma: E::zero(), mu: E::zero(), beta: E::zero() }
    }

    fn rho2_ok(lay: &LayerBwdLayout, r: &[Vec<E>]) -> bool {
        r.len() == lay.casts.len() && r.iter().zip(&lay.casts).all(|(p, c)| p.len() == c.shape.k())
    }

    /// `base + i O2_SITE_CELLS`, `None` on a wrap.
    fn o2_at(base: u64, i: usize) -> Option<u64> {
        u64::try_from(i).ok()?.checked_mul(O2_SITE_CELLS)?.checked_add(base)
    }

    pub(super) fn o2_base(lay: &LayerBwdLayout) -> Result<u64, String> {
        let base = lay.casts.first().map_or(0, |c| c.y1);
        for (i, c) in lay.casts.iter().enumerate() {
            if o2_at(base, i) != Some(c.y1) {
                return Err(format!("{NAME_STAR}: {:?} Y1 off the packed O2 layout", c.site));
            }
        }
        if !o2_at(base, lay.casts.len()).is_some_and(|end| end <= 1u64 << O2_LOG_N) {
            return Err(format!("{NAME_STAR}: O2 sites past 2^{O2_LOG_N}"));
        }
        Ok(base)
    }

    /// O2 holds all 2^21 cells and every site of `lay` from `base`.
    fn o2_ok(reads: &[LayerCastReadSlot], o2: &A17DevBuf<u64>, base: u64) -> Result<(), String> {
        secret("O2", o2)?;
        if o2.len() < 1usize << O2_LOG_N {
            return Err(format!("{NAME_STAR}: O2 of {} cells, 2^{O2_LOG_N} owed", o2.len()));
        }
        if reads.iter().enumerate().any(|(i, read)| o2_at(base, i) != Some(read.y1)) {
            return Err(format!("{NAME_STAR}: read slots are off the contiguous O2 region"));
        }
        let n = (reads.len() as u64).checked_mul(O2_SITE_CELLS).ok_or_else(|| format!("{NAME_STAR}: O2 site count"))?;
        span_ok(o2.len(), base, n, "O2")
    }

    fn limbs_word(c: &LayerCastLayout) -> i32 {
        if c.shape.limbs == Limbs::Two { 2 } else { 1 }
    }

    fn ntile_cols(c: &LayerCastLayout) -> usize {
        if c.shape.limbs == Limbs::Two { 18 } else { 16 }
    }

    fn cast_col(c: LCol) -> CastCol {
        match c {
            LCol::Code => CastCol::Code,
            LCol::Oh => CastCol::Oh,
            LCol::LLo => CastCol::LLo,
            LCol::LTop => CastCol::LTop,
            LCol::HLo => CastCol::HLo,
            LCol::HTop => CastCol::HTop,
            LCol::Sig => CastCol::Sig,
            LCol::Vb => CastCol::Vb,
            LCol::Tb => CastCol::Tb,
            LCol::Sw => CastCol::Sw,
            LCol::Eb => CastCol::Eb,
            LCol::Nz => CastCol::Nz,
            LCol::TileMul => CastCol::TileMul,
            LCol::Rmo => CastCol::Rmo,
            LCol::Af => CastCol::Af,
            LCol::Am => CastCol::Am,
            LCol::L0 => CastCol::L0,
            LCol::De => CastCol::De,
            LCol::LbEn => CastCol::LbEn,
            LCol::AbsVb => CastCol::AbsVb,
            LCol::Fs => CastCol::Fs,
            LCol::InvVb => CastCol::InvVb,
            LCol::L1 => CastCol::L1,
            LCol::Ineg => CastCol::Ineg,
            LCol::EFloor => CastCol::EFloor,
            LCol::RowNz => CastCol::RowNz,
        }
    }

    // ---- pack, pre-DS

    /// The caller's device inputs of the pack.
    pub struct LayerPackSrc<'a> {
        /// The `int64` words of each fixed arm's `N`, in `lay.fixed` order.
        pub fixed_n: Vec<&'a A17DevBuf<u64>>,
        /// Count the `NormShift` multiplicities on the device.
        pub norm_shift: bool,
        /// Per cast in `lay.casts` order, the grid `atom + g0` of each tile
        /// (row-major tiles) for a `Grid::Atom` site; empty: no atom sites.
        pub grids: Vec<Option<&'a A17DevBuf<i32>>>,
    }

    #[derive(Clone, Debug, Default)]
    pub struct PackMs {
        pub div: f64,
        pub casts: f64,
        pub cast_mults: f64,
        pub fixed: f64,
        pub norm_shift: f64,
        pub total: f64,
    }

    #[derive(Clone, Debug, Default)]
    pub struct LayerPackReport {
        pub div_rows: usize,
        pub casts: usize,
        pub cast_cells: u64,
        pub cast_mult_words: usize,
        pub fixed: usize,
        pub norm_shift: Option<LuMultsReport>,
        pub ms: PackMs,
    }

    /// Packs the device-owned atoms of `lay` in place on O1: the division
    /// columns, every cast column and its 72 multiplicities, `N8` and VJP
    /// Step A, and (with `norm_shift`) the `NormShift` multiplicities.
    pub fn pack_layer_o1_gpu(lay: &LayerBwdLayout, src: &LayerPackSrc<'_>, o1: &mut A17DevBuf<u64>) -> Result<LayerPackReport, String> {
        let t0 = Instant::now();
        secret("O1", o1)?;
        lay.check()?;
        let mut rep = LayerPackReport::default();
        if let Some(d) = &lay.div {
            let t = Instant::now();
            rep.div_rows = pack_div(d, o1)?;
            rep.ms.div = ms(t);
        }
        if !src.grids.is_empty() && src.grids.len() != lay.casts.len() {
            return Err(format!("{NAME_LAYER_GPU}: {} cast grids for {} casts", src.grids.len(), lay.casts.len()));
        }
        let mut sc = CastScratch::new(lay)?;
        for (i, c) in lay.casts.iter().enumerate() {
            let t = Instant::now();
            rep.cast_cells += pack_cast(c, src.grids.get(i).copied().flatten(), o1, &mut sc)?;
            rep.ms.casts += ms(t);
            let t = Instant::now();
            rep.cast_mult_words += cast_mults(c, o1, &mut sc)?;
            rep.ms.cast_mults += ms(t);
            rep.casts += 1;
        }
        sc.scrub()?;
        if src.fixed_n.len() != lay.fixed.len() {
            return Err(format!("{NAME_LAYER_GPU}: {} fixed inputs for {} fixed arms", src.fixed_n.len(), lay.fixed.len()));
        }
        let t = Instant::now();
        for (f, n) in lay.fixed.iter().zip(&src.fixed_n) {
            pack_fixed(f, n, o1)?;
            rep.fixed += 1;
        }
        rep.ms.fixed = ms(t);
        if src.norm_shift {
            let t = Instant::now();
            rep.norm_shift = Some(norm_shift_mults(lay, o1)?);
            rep.ms.norm_shift = ms(t);
        }
        scrubbed()?;
        rep.ms.total = ms(t0);
        Ok(rep)
    }

    fn pack_div(d: &NonnegDivLayout, o1: &mut A17DevBuf<u64>) -> Result<usize, String> {
        let s = d.shape;
        let DenomSrc::Public(rows) = &d.d else {
            return Err(format!("{NAME_LAYER_GPU}: the device division owes a public D"));
        };
        if s.form != DenomForm::Public || d.oracle != ORACLE_LAYER_MAIN {
            return Err(format!("{NAME_LAYER_GPU}: division form {:?} on oracle {}", s.form, d.oracle));
        }
        let (n, nr) = (1usize << s.k, 1usize << s.row_bits);
        let k = s.k as u32;
        for a in [d.e, d.p] {
            if a.oracle != ORACLE_LAYER_MAIN || a.log_size != k {
                return Err(format!("{NAME_LAYER_GPU}: division input {a:?}"));
            }
            span_ok(o1.len(), a.offset, n as u64, "division input")?;
        }
        let cols: Vec<AtomSpec> = [DivCol::RLo, DivCol::SLo, DivCol::POne]
            .into_iter()
            .map(|c| d.col_spec(c).ok_or_else(|| format!("{NAME_LAYER_GPU}: division column {c:?} absent")))
            .collect::<Result<_, _>>()?;
        for a in &cols {
            if a.oracle != ORACLE_LAYER_MAIN || a.log_size != k {
                return Err(format!("{NAME_LAYER_GPU}: division column {a:?}"));
            }
            span_ok(o1.len(), a.offset, n as u64, "division column")?;
        }
        let mut scr = A17DevBuf::<u64>::alloc(3 * n, true)?;
        let mut den = A17DevBuf::<u64>::alloc(nr, false)?;
        let (mut bad, mut why) = (counter()?, why_word()?);
        let shape = DivShapeC { rows: nr as i64, cols: 1i64 << (s.k - s.row_bits as usize), priv_den: 0, e_bits: 32, d_bits: 32, d_top: s.d_top as i32 };
        let base = o1.as_mut_ptr();
        // SAFETY: e, p, columns in O1 (checked); scratch 3 columns of n, sums nr.
        let rc = unsafe {
            zkml_tv_b3_div24_pack_dev(
                base.add(d.e.offset as usize),
                base.add(d.p.offset as usize),
                scr.as_mut_ptr(),
                n as u64,
                den.as_mut_ptr(),
                null_mut(),
                bad.as_mut_ptr(),
                why.as_mut_ptr(),
                shape,
                0,
                null_mut(),
            )
        };
        let packed = launched("division pack", rc).and_then(|_| {
            let nb = bad.read_one(0)?;
            if nb != 0 {
                return Err(format!("{NAME_LAYER_GPU}: division pack refused {nb} rows (why {:#x})", why.read_one(0)?));
            }
            for (j, a) in cols.iter().enumerate() {
                // SAFETY: column j of the scratch and the O1 span hold n words.
                unsafe { copy_words(base.add(a.offset as usize), scr.as_ptr().add(j * n), n, "division column")? };
            }
            let mut got = SecretVec::new(vec![0u64; nr]);
            den.download_prefix(&mut got)?;
            if *got != ***rows {
                return Err(format!("{NAME_LAYER_GPU}: P_h row sums off the public D"));
            }
            Ok(nr)
        });
        let wiped = scrub(&mut scr, "division scratch");
        scrub(&mut den, "division row sums")?;
        wiped?;
        packed
    }

    /// Scratch of the cast pack, sized for the largest site.
    struct CastScratch {
        ecols: A17DevBuf<u64>,
        tcols: A17DevBuf<u64>,
        gcols: A17DevBuf<u64>,
        grid: A17DevBuf<i32>,
        mult: A17DevBuf<u64>,
        bad: A17DevBuf<u64>,
        why: A17DevBuf<u32>,
    }

    impl CastScratch {
        fn new(lay: &LayerBwdLayout) -> Result<Self, String> {
            let (mut ne, mut nt, mut ng) = (1usize, 1usize, 1usize);
            for c in &lay.casts {
                ne = ne.max(c.shape.elem_cols().len() << c.shape.k());
                nt = nt.max(ntile_cols(c) << c.shape.kb());
                ng = ng.max(2usize << c.shape.fl_bits);
            }
            let nt_max = lay.casts.iter().map(|c| 1usize << c.shape.kb()).max().unwrap_or(1);
            Ok(CastScratch {
                ecols: A17DevBuf::alloc(ne, true)?,
                tcols: A17DevBuf::alloc(nt, true)?,
                gcols: A17DevBuf::alloc(ng, true)?,
                grid: A17DevBuf::alloc(nt_max, true)?,
                mult: A17DevBuf::alloc(SITE_MULT, true)?,
                bad: counter()?,
                why: why_word()?,
            })
        }

        fn scrub(&mut self) -> Result<(), String> {
            let f: ScrubFn = zkml_tv_b3_cast_scrub_dev;
            scrub_by(f, &mut self.ecols, "cast element scratch")?;
            scrub_by(f, &mut self.tcols, "cast tile scratch")?;
            scrub_by(f, &mut self.gcols, "cast row scratch")?;
            scrub(&mut self.mult, "cast multiplicity scratch")
        }
    }

    fn pack_cast(c: &LayerCastLayout, grid: Option<&A17DevBuf<i32>>, o1: &mut A17DevBuf<u64>, sc: &mut CastScratch) -> Result<u64, String> {
        let s = c.shape;
        if !(6..=7).contains(&s.n_c) {
            return Err(format!("{NAME_LAYER_GPU}: {:?} tile of 2^{} elements", c.site, s.n_c));
        }
        let (n, nt, ng) = (1usize << s.k(), 1usize << s.kb(), 1usize << s.fl_bits);
        match (c.grid, grid) {
            (Grid::Const(g), None) => {
                let g = i32::try_from(g).map_err(|_| format!("{NAME_LAYER_GPU}: grid {g}"))?;
                sc.grid.upload_prefix(&vec![g; nt])?;
            }
            (Grid::Atom(a, _), Some(src)) => {
                if a.log_size as usize != s.kb() || src.len() < nt || sc.grid.len() < nt {
                    return Err(format!("{NAME_LAYER_GPU}: {:?} grid atom 2^{} or device grid {} words, 2^{} tiles", c.site, a.log_size, src.len(), s.kb()));
                }
                // SAFETY: both buffers hold at least nt words (checked).
                unsafe { copy_i32(sc.grid.as_mut_ptr(), src.as_ptr(), nt, "cast grid")? };
            }
            (Grid::Const(_), Some(_)) => return Err(format!("{NAME_LAYER_GPU}: {:?} constant grid given a device grid", c.site)),
            (Grid::Atom(..), None) => return Err(format!("{NAME_LAYER_GPU}: {:?} grid atom without its device grid", c.site)),
        }
        if c.w.oracle != ORACLE_LAYER_MAIN || c.w.log_size as usize != s.k() {
            return Err(format!("{NAME_LAYER_GPU}: {:?} input {:?}", c.site, c.w));
        }
        span_ok(o1.len(), c.w.offset, n as u64, "cast input")?;
        let mut off = [u64::MAX; 29];
        for &(lc, a) in &c.cols {
            if a.oracle != ORACLE_LAYER_MAIN || a.log_size != s.log_of(lc) {
                return Err(format!("{NAME_LAYER_GPU}: {:?} column {lc:?} at {a:?}", c.site));
            }
            span_ok(o1.len(), a.offset, 1u64 << a.log_size, "cast column")?;
            off[cast_col(lc) as usize] = a.offset;
        }
        sc.bad.memset_prefix(1, 0)?;
        sc.why.memset_prefix(1, 0)?;
        let two = s.limbs == Limbs::Two;
        let shape = CastShapeC {
            rows: 1i64 << s.rbits,
            k: 1i64 << (s.n_c + s.bk),
            tile: 1i32 << s.n_c,
            wgrad: 0,
            group_rows: 1i32 << (s.rbits - s.fl_bits),
            b_bits: if two { 48 } else { 24 },
        };
        // SAFETY: w in O1 (checked); scratch at strides n, nt, ng; grid nt words.
        let rc = unsafe {
            zkml_tv_b3_cast_k17_pack_dev(
                o1.as_ptr().add(c.w.offset as usize),
                sc.grid.as_ptr(),
                sc.ecols.as_mut_ptr(),
                n as u64,
                sc.tcols.as_mut_ptr(),
                nt as u64,
                sc.gcols.as_mut_ptr(),
                ng as u64,
                null_mut(),
                null_mut(),
                sc.bad.as_mut_ptr(),
                sc.why.as_mut_ptr(),
                shape,
                0,
                null_mut(),
            )
        };
        launched("cast pack", rc)?;
        let nb = sc.bad.read_one(0)?;
        if nb != 0 {
            return Err(format!("{NAME_LAYER_GPU}: {:?} cast pack refused {nb} cells (why {:#x})", c.site, sc.why.read_one(0)?));
        }
        let src = ZkmlTvB3CastSrc {
            ecols: sc.ecols.as_ptr(),
            tcols: sc.tcols.as_ptr(),
            gcols: sc.gcols.as_ptr(),
            estride: n as u64,
            tstride: nt as u64,
            gstride: ng as u64,
            n_e: n as u64,
            n_t: nt as u64,
            n_g: ng as u64,
            tsh: s.n_c,
            limbs: limbs_word(c) as u32,
        };
        let dst = ZkmlTvB3CastDst { cells: o1.as_mut_ptr(), off };
        // SAFETY: each set offset spans its column in O1 (checked).
        let rc = unsafe { zkml_tv_b3_cast_expand_dev(&src, &dst, null_mut()) };
        launched("cast column copy", rc)?;
        Ok((c.cols.len() as u64) << s.k())
    }

    /// The 64 `ShiftPair` and 8 power multiplicities of 1 site from its
    /// tile columns, still in the pack scratch.
    fn cast_mults(c: &LayerCastLayout, o1: &mut A17DevBuf<u64>, sc: &mut CastScratch) -> Result<usize, String> {
        let s = c.shape;
        let nt = 1usize << s.kb();
        for (a, lg) in [(c.shift_mult, SHIFT_MULT_LOG), (c.pow_mult, POW_MULT_LOG)] {
            if a.oracle != ORACLE_LAYER_MAIN || a.log_size != lg {
                return Err(format!("{NAME_LAYER_GPU}: {:?} multiplicities at {a:?}", c.site));
            }
            span_ok(o1.len(), a.offset, 1u64 << lg, "cast multiplicities")?;
        }
        let site = O2SiteC { code_off: 0, tile_off: 0, tstride: nt as i64, log_n: s.k() as i32, tile_log: s.n_c as i32, limbs: limbs_word(c), reserved: 0 };
        // SAFETY: tile scratch at stride nt; multiplicity scratch of 72 words.
        let rc = unsafe {
            zkml_tv_o2_cast_y_mult_dev(sc.tcols.as_ptr(), (ntile_cols(c) * nt) as u64, &site, 1, sc.mult.as_mut_ptr(), 0, null_mut())
        };
        launched("cast multiplicities", rc)?;
        let base = o1.as_mut_ptr();
        // SAFETY: both O1 spans checked above; the scratch holds 72 words.
        unsafe {
            copy_words(base.add(c.shift_mult.offset as usize), sc.mult.as_ptr(), 64, "ShiftPair multiplicities")?;
            copy_words(base.add(c.pow_mult.offset as usize), sc.mult.as_ptr().add(64), 8, "power multiplicities")?;
        }
        Ok(SITE_MULT)
    }

    fn pack_fixed(f: &FixedLayout, x: &A17DevBuf<u64>, o1: &mut A17DevBuf<u64>) -> Result<(), String> {
        secret("fixed input", x)?;
        let k = f.shape.k();
        let n = 1usize << k;
        if x.len() < n {
            return Err(format!("{NAME_LAYER_GPU}: {:?} input of {} words, {n} owed", f.site, x.len()));
        }
        let (sh, qcap) = f.shape.step_a();
        let mut out = A17DevBuf::<u64>::alloc(6 * n, true)?;
        let mut bad = counter()?;
        // SAFETY: the input holds n words, the output 6 columns of n.
        let rc = unsafe {
            zkml_tv_b3_norm_fixed_pack_dev(x.as_ptr() as *const i64, n as i64, sh as c_int, qcap, out.as_mut_ptr(), n as u64, bad.as_mut_ptr(), null_mut())
        };
        let done = launched("fixed pack", rc).and_then(|_| {
            let nb = bad.read_one(0)?;
            if nb != 0 {
                return Err(format!("{NAME_LAYER_GPU}: {:?} Step A refused {nb} rows", f.site));
            }
            let base = o1.as_mut_ptr();
            for (fc, j) in FIXED_COLS {
                if let Ok(a) = f.need(fc) {
                    if a.oracle != ORACLE_LAYER_MAIN || a.log_size as usize != k {
                        return Err(format!("{NAME_LAYER_GPU}: {:?} column {fc:?} at {a:?}", f.site));
                    }
                    span_ok(o1.len(), a.offset, n as u64, "fixed column")?;
                    // SAFETY: output column j and the O1 span hold n words.
                    unsafe { copy_words(base.add(a.offset as usize), out.as_ptr().add(j * n), n, "fixed column")? };
                }
            }
            Ok(())
        });
        scrub(&mut out, "fixed scratch")?;
        done
    }

    fn norm_shift_mults(lay: &LayerBwdLayout, o1: &mut A17DevBuf<u64>) -> Result<LuMultsReport, String> {
        let tabs: Vec<TableSpec> = lay.tables().into_iter().filter(|t| lay.shift_tables.iter().any(|s| s.2 == t.mult)).collect();
        let arms = lay.arms(&Skip::default())?;
        let lks: Vec<Lookup> =
            arms.iter().flat_map(|a| a.lookups.iter()).filter(|l| tabs.iter().any(|t| t.tag == l.tag)).cloned().collect();
        let rep = lu_mults_gpu(o1, ORACLE_LAYER_MAIN, &lks, &tabs)?;
        if rep.n_bad != 0 {
            return Err(format!("{NAME_LAYER_GPU}: {} NormShift rows in no table row", rep.n_bad));
        }
        Ok(rep)
    }

    // ---- virtual atoms

    /// The virtual atoms of 1 arm at their statement offsets on `virt`.
    struct VirtDev {
        virt: A17DevBuf<u64>,
        pre: A17DevBuf<u64>,
        tb: A17DevBuf<u64>,
        zero: LuChalDev,
    }

    impl VirtDev {
        fn new(arms: &[ArmSt]) -> Result<Self, String> {
            let (mut cells, mut pre) = (1u64, 1u64);
            for a in arms {
                let k = a.st.zc.k;
                let specs = a.st.zc.layout.atom_specs(k);
                for (i, v) in &a.virts {
                    let s = specs.get(*i).ok_or_else(|| format!("{NAME_LAYER_GPU}: {:?} virtual atom {i} absent", a.arm))?;
                    cells = cells.max(s.offset + (1u64 << s.log_size));
                    if matches!(v, Virt::Push { .. }) {
                        pre = pre.max(4u64 << k);
                    }
                }
            }
            let mut tb = A17DevBuf::<u64>::alloc(6, false)?;
            tb.upload_prefix(&[0, 0, 1, 0, 0, 2])?;
            Ok(VirtDev {
                virt: A17DevBuf::alloc(cells as usize, true)?,
                pre: A17DevBuf::alloc(pre as usize, true)?,
                tb,
                zero: LuChalDev::from_host(&zero_chal())?,
            })
        }

        /// Fills the virtual atoms of `a`; false when it has none.
        fn build(&mut self, a: &ArmSt, o1: &A17DevBuf<u64>) -> Result<bool, String> {
            if a.virts.is_empty() {
                return Ok(false);
            }
            let k = a.st.zc.k;
            let specs = a.st.zc.layout.atom_specs(k);
            let mut lin = Vec::new();
            for (i, v) in &a.virts {
                let s = specs[*i];
                if s.oracle != ORACLE_VIRTUAL || s.log_size as usize != k {
                    return Err(format!("{NAME_LAYER_GPU}: {:?} virtual atom {i} at {s:?}", a.arm));
                }
                match v {
                    Virt::Bcast { col, nj, rib } => self.bcast(o1, *col, *nj, *rib, k, s.offset)?,
                    Virt::Push { code, table, .. } => {
                        let l = self.push_lookup(o1, *code, *table, k)?;
                        let plan = LeafPlanDev::new(&[l], &[], &[ORACLE_PRE])?;
                        leaves_to_virt(&plan, &[&self.pre], &self.zero, &mut self.virt, &[s.offset], k)?;
                    }
                    Virt::Lin(ts) => {
                        let mut f = Affine::konst(E::zero());
                        for (at, c) in ts {
                            if at.oracle != ORACLE_LAYER_MAIN || at.log_size as usize > k {
                                return Err(format!("{NAME_LAYER_GPU}: {:?} linear atom {at:?}", a.arm));
                            }
                            f = f.plus(-fe(*c), *at);
                        }
                        lin.push((s.offset, Lookup { name: "layer virtual lin", k, tag: TAG_VIRT, parts: vec![f] }));
                    }
                }
            }
            if !lin.is_empty() {
                let offs: Vec<u64> = lin.iter().map(|p| p.0).collect();
                let ls: Vec<Lookup> = lin.into_iter().map(|p| p.1).collect();
                let plan = LeafPlanDev::new(&ls, &[], &[ORACLE_LAYER_MAIN])?;
                leaves_to_virt(&plan, &[o1], &self.zero, &mut self.virt, &offs, k)?;
            }
            Ok(true)
        }

        fn bcast(&mut self, o1: &A17DevBuf<u64>, col: AtomSpec, nj: u32, rib: u32, k: usize, off: u64) -> Result<(), String> {
            let nb = (k as u32).checked_sub(nj + rib).ok_or_else(|| format!("{NAME_LAYER_GPU}: broadcast past 2^{k}"))?;
            if col.oracle != ORACLE_LAYER_MAIN || col.log_size != nb + nj {
                return Err(format!("{NAME_LAYER_GPU}: broadcast column {col:?}"));
            }
            span_ok(o1.len(), col.offset, 1u64 << col.log_size, "broadcast column")?;
            span_ok(self.virt.len(), off, 1u64 << k, "virtual atom")?;
            let (w, r, h) = (1usize << nj, 1usize << (nj + rib), 1usize << nb);
            // SAFETY: column and atom spans checked; doublings copy onto unread cells.
            unsafe {
                let dst = self.virt.as_mut_ptr().add(off as usize);
                copy_rows(dst, r, o1.as_ptr().add(col.offset as usize), w, w, h, "broadcast")?;
                for t in 0..rib as usize {
                    copy_rows(dst.add(w << t), r, dst, r, w << t, h, "broadcast doubling")?;
                }
            }
            Ok(())
        }

        /// `A, B, C, D` = `Lo, Hi` at `t_b` 1 and 2 on the pre-tables; the
        /// lookup whose `q` is the table value of each code.
        fn push_lookup(&mut self, o1: &A17DevBuf<u64>, code: AtomSpec, table: PushTable, k: usize) -> Result<Lookup, String> {
            if code.oracle != ORACLE_LAYER_MAIN || code.log_size as usize != k || k > 20 {
                return Err(format!("{NAME_LAYER_GPU}: push code {code:?}"));
            }
            span_ok(o1.len(), code.offset, 1u64 << k, "push code")?;
            let n = 1u64 << k;
            // SAFETY: the code column spans n cells of O1 (checked).
            let codes = unsafe { o1.as_ptr().add(code.offset as usize) };
            for j in 0..2u64 {
                let mut off = [u64::MAX; 29];
                off[CastCol::Lo as usize] = 2 * j * n;
                off[CastCol::Hi as usize] = (2 * j + 1) * n;
                // SAFETY: the tile word sits 3 words into a 6-word buffer.
                let tb = unsafe { self.tb.as_ptr().add(3 * j as usize) };
                let src = ZkmlTvB3CastSrc {
                    ecols: codes,
                    tcols: tb,
                    gcols: tb,
                    estride: n,
                    tstride: 1,
                    gstride: 0,
                    n_e: n,
                    n_t: 1,
                    n_g: 0,
                    tsh: k as u32,
                    limbs: 1,
                };
                let dst = ZkmlTvB3CastDst { cells: self.pre.as_mut_ptr(), off };
                // SAFETY: only Lo and Hi are set, both inside the 4 n pre cells.
                let rc = unsafe { zkml_tv_b3_cast_expand_dev(&src, &dst, null_mut()) };
                launched("push pre-table", rc)?;
            }
            let at = |i: u64| AtomSpec { oracle: ORACLE_PRE, offset: i * n, log_size: k as u32 };
            let (a, b, c, d) = (at(0), at(1), at(2), at(3));
            let one = E::one();
            let two = fe(2);
            let part = match table {
                PushTable::MLo => Affine::konst(E::zero()).plus(one, a).plus(-one, c),
                PushTable::La => Affine::konst(E::zero()).plus(one, c).plus(-two, a),
                PushTable::MHi => Affine::konst(E::zero()).plus(one, b).plus(-one, d),
                PushTable::Ha => Affine::konst(E::zero()).plus(two, b).plus(-one, d),
            };
            Ok(Lookup { name: "layer virtual push", k, tag: TAG_VIRT, parts: vec![part] })
        }

        fn scrub(&mut self) -> Result<(), String> {
            scrub(&mut self.virt, "virtual atoms")?;
            scrub(&mut self.pre, "push pre-tables")
        }
    }

    /// The leaves of `plan` at the zero challenges; coordinate 0 of each
    /// lookup's `q` column (a base value) onto `virt` at its offset.
    fn leaves_to_virt(plan: &LeafPlanDev, bufs: &[&A17DevBuf<u64>], zero: &LuChalDev, virt: &mut A17DevBuf<u64>, offs: &[u64], k: usize) -> Result<(), String> {
        let n = 1usize << k;
        let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * plan.nleaf() as usize, true)?;
        let at: Vec<u64> = plan.lookup_at().to_vec();
        let r = eval_logup_leaves_gpu(plan, bufs, zero, &mut leaves).and_then(|_| {
            if at.len() != offs.len() {
                return Err(format!("{NAME_LAYER_GPU}: {} virtual lookups for {} atoms", at.len(), offs.len()));
            }
            for (&l0, &off) in at.iter().zip(offs) {
                span_ok(leaves.len(), l0 * LEAF_WORDS as u64, (n * LEAF_WORDS) as u64, "leaf rows")?;
                span_ok(virt.len(), off, n as u64, "virtual atom")?;
                // SAFETY: n leaves of 6 words from l0, n cells from off (checked).
                unsafe {
                    copy_rows(virt.as_mut_ptr().add(off as usize), 1, leaves.as_ptr().add(l0 as usize * LEAF_WORDS + 3), LEAF_WORDS, 1, n, "virtual atom")?;
                }
            }
            Ok(())
        });
        scrub(&mut leaves, "virtual leaves")?;
        r
    }

    /// The virtual cells of 1 arm built alone (parity tests only).
    #[cfg(feature = "test-support")]
    pub fn virt_cells_for_test(o1: &A17DevBuf<u64>, a: &ArmSt) -> Result<Vec<u64>, String> {
        let mut vd = VirtDev::new(std::slice::from_ref(a))?;
        let r = vd.build(a, o1).and_then(|_| {
            let mut v = vec![0u64; vd.virt.len()];
            vd.virt.download_secret_for_gate_test(&mut v)?;
            Ok(v)
        });
        vd.scrub()?;
        r
    }

    // ---- prove, post-DS

    /// Test-support forgeries; a record build refuses any set knob.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct LayerForge {
        /// Sends the `m_0` reads without their `kappa m` masks.
        pub m0_clear: bool,
        /// `(site, a, b, t)`: `Y1[a] += t`, `Y1[b] -= t` after the build.
        pub y1_shift: Option<(usize, u8, u8, E)>,
    }

    #[derive(Clone, Debug, Default)]
    pub struct LayerGpuOpts {
        /// The consumer's `rho2` per cast, else drawn.
        pub rho2: Option<Vec<Vec<E>>>,
        /// Runs [`star_check_gpu`] after the draws; refuses a nonzero count.
        pub self_check: bool,
        pub forge: LayerForge,
    }

    #[derive(Clone, Debug, Default)]
    pub struct ProveMs {
        pub div: f64,
        pub virt: f64,
        pub arms: f64,
        /// The device ms of each arm, in proof order.
        pub arm_ms: Vec<(LayerArm, f64)>,
        pub o2_build: f64,
        pub o2_root: f64,
        pub m0: f64,
        pub check: f64,
        pub total: f64,
    }

    /// The proof, the secret O2 cells and every draw a composer needs.
    pub struct LayerGpuProof {
        pub pf: LayerBwdProof,
        pub o2: A17DevBuf<u64>,
        pub rho1: Vec<Vec<E>>,
        pub rho2: Vec<Vec<E>>,
        pub kappas: Vec<E>,
        pub bs: Vec<(E, E)>,
        pub gamma_star: E,
        pub lu: LuChal,
        pub check: Option<StarCheck>,
        pub ms: ProveMs,
    }

    /// The layer prover in the verifier's event order on a packed O1;
    /// `commit_o2` returns the root of the O2 cells it is shown.
    pub fn prove_layer_bwd_gpu<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        o1: &A17DevBuf<u64>,
        opts: &LayerGpuOpts,
        commit_o2: &mut dyn FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String>,
    ) -> Result<LayerGpuProof, String> {
        prove_layer_bwd_gpu_inner(ch, lay, o1, opts, None, commit_o2)
    }

    /// Use the GEMM consumers' committed reads in the layer cast proof.
    pub fn prove_layer_bwd_gpu_for_consumers<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        o1: &A17DevBuf<u64>,
        consumers: &[LayerConsumerRead],
        opts: &LayerGpuOpts,
        commit_o2: &mut dyn FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String>,
    ) -> Result<LayerGpuProof, String> {
        let schedule = LayerCastReadSchedule::for_consumers(lay, consumers)?;
        prove_layer_bwd_gpu_for_schedule(ch, lay, o1, &schedule, opts, commit_o2)
    }

    pub fn prove_layer_bwd_gpu_for_schedule<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        o1: &A17DevBuf<u64>,
        schedule: &LayerCastReadSchedule<'_>,
        opts: &LayerGpuOpts,
        commit_o2: &mut dyn FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String>,
    ) -> Result<LayerGpuProof, String> {
        if opts.rho2.is_some() || opts.forge != LayerForge::default() {
            return Err(format!("{NAME_STAR}: scheduled reads require ordinary layer options"));
        }
        prove_layer_bwd_gpu_inner(ch, lay, o1, opts, Some(schedule), commit_o2)
    }

    fn prove_layer_bwd_gpu_inner<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        o1: &A17DevBuf<u64>,
        opts: &LayerGpuOpts,
        schedule: Option<&LayerCastReadSchedule<'_>>,
        commit_o2: &mut dyn FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String>,
    ) -> Result<LayerGpuProof, String> {
        let t0 = Instant::now();
        lay.check()?;
        secret("O1", o1)?;
        let forged = opts.forge != LayerForge::default();
        if !cfg!(feature = "test-support") && forged {
            return Err(format!("{NAME_LAYER_GPU}: forgery knobs are test-support only"));
        }
        if let Some(r) = &opts.rho2 {
            if !rho2_ok(lay, r) {
                return Err(format!("{NAME_STAR}: consumer points off the casts"));
            }
        }
        let base = o2_base(lay)?;
        let nc = lay.casts.len();
        let legacy_reads = schedule.is_none().then(|| layer_cast_read_slots(lay, &[])).transpose()?;
        let reads = schedule.map(LayerCastReadSchedule::slots).or(legacy_reads.as_deref())
            .ok_or_else(|| format!("{NAME_STAR}: missing read schedule"))?;
        if lay.m0_homes.len() != nc {
            return Err(format!("{NAME_LAYER_GPU}: {} m_0 homes for {nc} casts", lay.m0_homes.len()));
        }
        let arms = lay.arms(&Skip::default())?;
        let mut tm = ProveMs::default();
        ch.absorb(LAYER_STMT, &lay.encode());
        let t = Instant::now();
        let div = match &lay.div {
            Some(d) => {
                let st = d.statement()?;
                let h = BzcHostStatement::from_deg5(&st, &[(DIV_STMT, d.encode())])?;
                let (zc, _) = prove_bzc_gpu(ch, &h, &[ZcDevOracle { oracle: ORACLE_LAYER_MAIN, cells: o1 }])?;
                Some(NonnegDivProof { zc })
            }
            None => None,
        };
        tm.div = ms(t);
        if lay.div.is_some() {
            tm.arm_ms.push((LayerArm::Div, tm.div));
        }
        let mut vd = VirtDev::new(&arms)?;
        let (mut zcs, mut rho1) = (Vec::with_capacity(arms.len()), Vec::with_capacity(nc));
        let proved = (|| -> Result<(), String> {
            for a in &arms {
                let t = Instant::now();
                let has = vd.build(a, o1)?;
                tm.virt += ms(t);
                let t = Instant::now();
                let h = BzcHostStatement::from_bzc(&a.st, &[])
                    .map_err(|why| format!("{NAME_LAYER_GPU}: {:?} off the device plan: {why}", a.arm))?;
                let mut or = vec![ZcDevOracle { oracle: ORACLE_LAYER_MAIN, cells: o1 }];
                if has {
                    or.push(ZcDevOracle { oracle: ORACLE_VIRTUAL, cells: &vd.virt });
                }
                let (pf, out) = prove_bzc_gpu(ch, &h, &or)?;
                let dt = ms(t);
                tm.arms += dt;
                tm.arm_ms.push((a.arm, dt));
                if let LayerArm::Cast(_) = a.arm {
                    rho1.push(out.point);
                }
                zcs.push(pf);
            }
            Ok(())
        })();
        vd.scrub()?;
        proved?;
        let rho1: Vec<_> = reads.iter().map(|slot| rho1[slot.cast_index].clone()).collect();
        let rho2: Vec<Vec<E>> = match (schedule, &opts.rho2) {
            (Some(schedule), _) => schedule.points(ch),
            (None, Some(r)) => {
                absorb_ext(ch, STAR_RHO2, &r.concat());
                r.clone()
            }
            (None, None) => lay.casts.iter().map(|c| challenges(ch, STAR_RHO2, c.shape.k())).collect(),
        };
        let t = Instant::now();
        let mut o2 = A17DevBuf::<u64>::alloc(1usize << O2_LOG_N, true)?;
        o2.memset_prefix(o2.len(), 0)?;
        o2_build(lay, reads, o1, &mut o2, base, &rho1, &rho2)?;
        if let Some((i, a, b, tv)) = opts.forge.y1_shift {
            y1_shift(lay, &mut o2, i, a, b, tv)?;
        }
        tm.o2_build = ms(t);
        let t = Instant::now();
        let o2_root = commit_o2(&o2)?;
        tm.o2_root = ms(t);
        ch.absorb(STAR_O2_ROOT, &o2_root);
        let kappas: Vec<E> = match schedule {
            Some(schedule) => schedule.kappas(ch),
            None => challenges(ch, STAR_KAPPA, nc),
        };
        if kappas.iter().any(|k| k.is_zero()) {
            return Err(format!("{NAME_STAR}: a zero kappa"));
        }
        let t = Instant::now();
        let m0_reads = m0_reads_gpu(reads, o1, &o2, &kappas, !opts.forge.m0_clear)?;
        if let Some(schedule) = schedule {
            schedule.check_reads(&m0_reads)?;
        }
        tm.m0 = ms(t);
        absorb_ext(ch, STAR_M0, &m0_reads);
        let bs: Vec<(E, E)> = reads.iter().map(|_| (E::challenge(ch, STAR_B1), E::challenge(ch, STAR_B2))).collect();
        let gamma_star: E = E::challenge(ch, STAR_GAMMA);
        let lu = LuChal::squeeze(ch);
        let check = if opts.self_check {
            let t = Instant::now();
            let c = star_check_gpu_reads(lay, reads, o1, &o2, &StarChal { rho1: &rho1, rho2: &rho2, bs: &bs, gamma: gamma_star, lu: &lu })?;
            tm.check = ms(t);
            if c.n_bad != 0 && !forged {
                return Err(format!("{NAME_STAR}: device check refused {} cells (flags {:?})", c.n_bad, c.flags));
            }
            Some(c)
        } else {
            None
        };
        let (casts, rest) = zcs.split_at(nc);
        let (norms, fixed) = rest.split_at(lay.norms.len());
        let pf = LayerBwdProof { div, casts: casts.to_vec(), norms: norms.to_vec(), fixed: fixed.to_vec(), o2_root, m0_reads };
        scrubbed()?;
        tm.total = ms(t0);
        Ok(LayerGpuProof { pf, o2, rho1, rho2, kappas, bs, gamma_star, lu, check, ms: tm })
    }

    /// The O2 site records of `lay` (codes on O1 of `o1_len` cells) and the
    /// tile words they gather; checked arithmetic throughout.
    #[cfg(test)]
    pub(super) fn o2_sites(lay: &LayerBwdLayout, o1_len: usize) -> Result<(Vec<O2SiteC>, usize), String> {
        o2_sites_for_reads(lay, &layer_cast_read_slots(lay, &[])?, o1_len)
    }

    fn o2_sites_for_reads(lay: &LayerBwdLayout, reads: &[LayerCastReadSlot], o1_len: usize) -> Result<(Vec<O2SiteC>, usize), String> {
        let mut v = Vec::with_capacity(reads.len());
        let mut tw = 0usize;
        let over = |c: &LayerCastLayout| format!("{NAME_STAR}: {:?} site words overflow", c.site);
        for read in reads {
            let c = &lay.casts[read.cast_index];
            let (k, kb) = (c.shape.k(), c.shape.kb());
            if k > CH_RHO2 / 3 || kb >= usize::BITS as usize {
                return Err(format!("{NAME_STAR}: {:?} of 2^{k} cells past the O2 kernel", c.site));
            }
            let code = c.need(LCol::Code)?;
            if code.oracle != ORACLE_LAYER_MAIN || code.log_size as usize != k {
                return Err(format!("{NAME_STAR}: {:?} code column at {code:?}", c.site));
            }
            span_ok(o1_len, code.offset, 1u64 << k, "cast code")?;
            let nt = 1usize << kb;
            v.push(O2SiteC {
                code_off: i64::try_from(code.offset).map_err(|_| over(c))?,
                tile_off: i64::try_from(tw).map_err(|_| over(c))?,
                tstride: i64::try_from(nt).map_err(|_| over(c))?,
                log_n: k as i32,
                tile_log: c.shape.n_c as i32,
                limbs: limbs_word(c),
                reserved: 0,
            });
            tw = ntile_cols(c).checked_mul(nt).and_then(|w| tw.checked_add(w)).ok_or_else(|| over(c))?;
        }
        Ok((v, tw))
    }

    fn chal_words(reads: &[LayerCastReadSlot], rho1: &[Vec<E>], rho2: &[Vec<E>], bs: Option<(&[(E, E)], E, &LuChal)>) -> Result<Vec<u64>, String> {
        let nc = reads.len();
        let points_fit = |points: &[Vec<E>]| {
            points.len() == nc && points.iter().zip(reads).all(|(p, slot)| p.len() == slot.point_width)
        };
        if !points_fit(rho1) || !points_fit(rho2) || bs.is_some_and(|(values, _, _)| values.len() != nc) {
            return Err(format!("{NAME_STAR}: points off the casts"));
        }
        let mut w = vec![0u64; nc * CHAL_SITE + 12];
        for i in 0..nc {
            for (j, (a, b)) in rho1[i].iter().zip(&rho2[i]).enumerate() {
                w[i * CHAL_SITE + 3 * j..][..3].copy_from_slice(&ewords(a));
                w[i * CHAL_SITE + CH_RHO2 + 3 * j..][..3].copy_from_slice(&ewords(b));
            }
            if let Some((bs, _, _)) = bs {
                w[i * CHAL_SITE + CH_B1..][..3].copy_from_slice(&ewords(&bs[i].0));
                w[i * CHAL_SITE + CH_B2..][..3].copy_from_slice(&ewords(&bs[i].1));
            }
        }
        if let Some((_, g, lu)) = bs {
            let at = nc * CHAL_SITE;
            for (j, e) in [g, lu.gamma, lu.mu, lu.beta].iter().enumerate() {
                w[at + 3 * j..][..3].copy_from_slice(&ewords(e));
            }
        }
        Ok(w)
    }

    fn o2_build(lay: &LayerBwdLayout, reads: &[LayerCastReadSlot], o1: &A17DevBuf<u64>, o2: &mut A17DevBuf<u64>, base: u64, rho1: &[Vec<E>], rho2: &[Vec<E>]) -> Result<(), String> {
        o2_ok(reads, o2, base)?;
        let (sites, _) = o2_sites_for_reads(lay, reads, o1.len())?;
        let n = c_int::try_from(sites.len()).map_err(|_| format!("{NAME_STAR}: site count"))?;
        let (mut eqw, mut pw, mut fw) = (0u64, 0u64, 0u64);
        // SAFETY: reads n sites, writes 3 words.
        let rc = unsafe { zkml_tv_o2_cast_y_scratch(sites.as_ptr(), n, &mut eqw, &mut pw, &mut fw) };
        if rc != 0 {
            return Err(format!("{NAME_LAYER_GPU}: O2 scratch refused the sites (rc={rc})"));
        }
        let mut chal = A17DevBuf::<u64>::alloc(reads.len() * CHAL_SITE + 12, false)?;
        chal.upload_prefix(&chal_words(reads, rho1, rho2, None)?)?;
        let mut eq = A17DevBuf::<u64>::alloc(eqw.max(1) as usize, true)?;
        let mut part = A17DevBuf::<u64>::alloc(pw.max(1) as usize, true)?;
        // SAFETY: codes in O1; eq, part sized by the query; O2 holds 2^21 cells.
        let rc = unsafe {
            zkml_tv_o2_cast_y_build_dev(
                o1.as_ptr(),
                o1.len() as u64,
                sites.as_ptr(),
                n,
                chal.as_ptr(),
                eq.as_mut_ptr(),
                part.as_mut_ptr(),
                o2.as_mut_ptr(),
                base,
                0,
                null_mut(),
            )
        };
        let r = launched("O2 build", rc);
        let w = [scrub(&mut eq, "O2 eq scratch"), scrub(&mut part, "O2 partial scratch")];
        w.into_iter().collect::<Result<Vec<()>, String>>()?;
        r
    }

    #[cfg(feature = "test-support")]
    fn y1_shift(lay: &LayerBwdLayout, o2: &mut A17DevBuf<u64>, i: usize, a: u8, b: u8, t: E) -> Result<(), String> {
        let c = lay.casts.get(i).ok_or_else(|| format!("{NAME_LAYER_GPU}: forge site {i}"))?;
        let tw = ewords(&t);
        for (j, &d) in tw.iter().enumerate() {
            for (code, add) in [(a, true), (b, false)] {
                let at = (c.y1 + 256 * j as u64 + u64::from(code)) as usize;
                let v = B::from(o2.read_secret_for_gate_test(at)?);
                let v = if add { v + B::from(d) } else { v - B::from(d) };
                o2.write_one(at, canon(v))?;
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "test-support"))]
    fn y1_shift(_: &LayerBwdLayout, _: &mut A17DevBuf<u64>, _: usize, _: u8, _: u8, _: E) -> Result<(), String> {
        Err(format!("{NAME_LAYER_GPU}: forgery knobs are test-support only"))
    }

    /// `sum_c m_0(c) Y2(c) + kappa m(home)` per cast: 1 leaf pass (q of
    /// row c is minus the row), q copied by a fold at 1, then 8 halvings.
    fn m0_reads_gpu(reads: &[LayerCastReadSlot], o1: &A17DevBuf<u64>, o2: &A17DevBuf<u64>, kappas: &[E], masked: bool) -> Result<Vec<E>, String> {
        let nc = reads.len();
        if kappas.len() != nc || nc == 0 {
            return Err(format!("{NAME_STAR}: {} kappas for {nc} casts", kappas.len()));
        }
        let x = <E as ChallengeField>::basis(1);
        let xp = [E::one(), x, x * x, x * x * x];
        let m0c: Vec<Arc<Vec<E>>> = (0..3)
            .map(|j| {
                let bj = <E as ChallengeField>::basis(j);
                Arc::new((0..=255u8).map(|c| -(fe(m0_of(c)) * bj)).collect())
            })
            .collect();
        let mut lks = Vec::with_capacity(nc);
        for (i, read) in reads.iter().enumerate() {
            let mut terms: Vec<Term> = (0..3)
                .map(|j| Term::Scaled {
                    col: AtomSpec { oracle: ORACLE_LAYER_CAST_Y, offset: read.y1 + 768 + 256 * j as u64, log_size: 8 },
                    top: 8,
                    coefs: m0c[j].clone(),
                })
                .collect();
            if masked {
                let h = read.home;
                span_ok(o1.len(), h, 256, "m_0 home")?;
                let coefs = (0..256).map(|r| if r < 4 { -(kappas[i] * xp[r]) } else { E::zero() }).collect();
                terms.push(Term::Scaled { col: AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: h, log_size: 8 }, top: 8, coefs: Arc::new(coefs) });
            }
            lks.push(Lookup { name: "layer m_0 read", k: 8, tag: TAG_M0, parts: vec![Affine { c: E::zero(), terms }] });
        }
        let plan = LeafPlanDev::new(&lks, &[], &[ORACLE_LAYER_MAIN, ORACLE_LAYER_CAST_Y])?;
        if plan.lookup_at().iter().enumerate().any(|(j, &a)| a != 256 * j as u64) {
            return Err(format!("{NAME_LAYER_GPU}: m_0 leaves off their rows"));
        }
        let zero = LuChalDev::from_host(&zero_chal())?;
        let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * 256 * nc, true)?;
        let mut a = A17DevBuf::<u64>::alloc(768 * nc, true)?;
        let mut b = A17DevBuf::<u64>::alloc(384 * nc, true)?;
        let mut fin = A17DevBuf::<u64>::alloc(3 * nc, false)?;
        let (r1, rh) = (e_buf(E::one())?, e_buf(fe(2).inverse().ok_or("no 1/2")?)?);
        let fold = |inp: *const u64, out: *mut u64, r: &A17DevBuf<u64>, n_out: u64, is: u64, os: u64| -> Result<(), String> {
            // SAFETY: nc x 2 n_out inputs at stride is, outputs at os; disjoint.
            let rc = unsafe { zkml_tv_deg5_zc_fold_dev(inp, out, r.as_ptr(), n_out, nc as u32, is, os, 0, null_mut()) };
            launched("m_0 fold", rc)
        };
        let done = (|| -> Result<Vec<E>, String> {
            eval_logup_leaves_gpu(&plan, &[o1, o2], &zero, &mut leaves)?;
            fold(leaves.as_ptr(), a.as_mut_ptr(), &r1, 256, (LEAF_WORDS * 256) as u64, 768)?;
            let mut m = 256u64;
            let mut in_a = true;
            while m > 1 {
                let n_out = m / 2;
                let (is, os) = (3 * m, 3 * n_out);
                if n_out == 1 {
                    let src = if in_a { a.as_ptr() } else { b.as_ptr() };
                    fold(src, fin.as_mut_ptr(), &rh, 1, is, 3)?;
                } else if in_a {
                    fold(a.as_ptr(), b.as_mut_ptr(), &rh, n_out, is, os)?;
                } else {
                    fold(b.as_ptr(), a.as_mut_ptr(), &rh, n_out, is, os)?;
                }
                in_a = !in_a;
                m = n_out;
            }
            let mut w = vec![0u64; 3 * nc];
            fin.download_prefix(&mut w)?;
            let s = fe(256);
            w.chunks(3).map(|c| e_of(c).map(|e| e * s)).collect()
        })();
        scrub(&mut leaves, "m_0 leaves")?;
        scrub(&mut a, "m_0 fold")?;
        scrub(&mut b, "m_0 fold")?;
        done
    }

    // ---- device checks

    pub struct StarChal<'c> {
        pub rho1: &'c [Vec<E>],
        pub rho2: &'c [Vec<E>],
        pub bs: &'c [(E, E)],
        pub gamma: E,
        pub lu: &'c LuChal,
    }

    /// Refusal counts, the flags per site, the secret fractions (12 words
    /// per site: `W_N, W_D, T_N, T_D`).
    pub struct StarCheck {
        pub n_bad: u64,
        pub or_bad: u32,
        pub flags: Vec<u32>,
        pub frac: A17DevBuf<u64>,
    }

    /// The O2 LogUp* identity of every cast and its `ShiftPair` and power
    /// balances, on the device from O1 and O2.
    pub fn star_check_gpu(lay: &LayerBwdLayout, o1: &A17DevBuf<u64>, o2: &A17DevBuf<u64>, c: &StarChal<'_>) -> Result<StarCheck, String> {
        lay.check()?;
        star_check_gpu_reads(lay, &layer_cast_read_slots(lay, &[])?, o1, o2, c)
    }

    fn star_check_gpu_reads(lay: &LayerBwdLayout, reads: &[LayerCastReadSlot], o1: &A17DevBuf<u64>, o2: &A17DevBuf<u64>, c: &StarChal<'_>) -> Result<StarCheck, String> {
        secret("O1", o1)?;
        let nc = reads.len();
        if c.bs.len() != nc {
            return Err(format!("{NAME_STAR}: {} b pairs for {nc} casts", c.bs.len()));
        }
        let base = o2_base(lay)?;
        o2_ok(reads, o2, base)?;
        let (sites, tw) = o2_sites_for_reads(lay, reads, o1.len())?;
        let mut tiles = A17DevBuf::<u64>::alloc(tw.max(1), true)?;
        let mut mult = A17DevBuf::<u64>::alloc(SITE_MULT * nc, true)?;
        for (i, read) in reads.iter().enumerate() {
            let cast = &lay.casts[read.cast_index];
            let nt = 1usize << cast.shape.kb();
            for (j, lc) in TILE_COLS[..ntile_cols(cast)].iter().enumerate() {
                let a = cast.need(*lc)?;
                if a.oracle != ORACLE_LAYER_MAIN || a.log_size as usize != cast.shape.kb() {
                    return Err(format!("{NAME_LAYER_GPU}: {:?} tile column {lc:?} at {a:?}", cast.site));
                }
                span_ok(o1.len(), a.offset, nt as u64, "tile column")?;
                // SAFETY: nt words of O1 (checked) into the site's slot.
                unsafe { copy_words(tiles.as_mut_ptr().add(sites[i].tile_off as usize + j * nt), o1.as_ptr().add(a.offset as usize), nt, "tile gather")? };
            }
            for (a, at, n) in [(cast.shift_mult, 0usize, 64usize), (cast.pow_mult, 64, 8)] {
                if a.oracle != ORACLE_LAYER_MAIN || 1usize << a.log_size != n {
                    return Err(format!("{NAME_LAYER_GPU}: {:?} multiplicities at {a:?}", cast.site));
                }
                span_ok(o1.len(), a.offset, n as u64, "cast multiplicities")?;
                // SAFETY: n words of O1 (checked) into the site's 72.
                unsafe { copy_words(mult.as_mut_ptr().add(SITE_MULT * i + at), o1.as_ptr().add(a.offset as usize), n, "multiplicity gather")? };
            }
        }
        let n = c_int::try_from(sites.len()).map_err(|_| format!("{NAME_STAR}: site count"))?;
        let (mut eqw, mut pw, mut fw) = (0u64, 0u64, 0u64);
        // SAFETY: reads n sites, writes 3 words.
        let rc = unsafe { zkml_tv_o2_cast_y_scratch(sites.as_ptr(), n, &mut eqw, &mut pw, &mut fw) };
        if rc != 0 {
            return Err(format!("{NAME_LAYER_GPU}: O2 scratch refused the sites (rc={rc})"));
        }
        let mut chal = A17DevBuf::<u64>::alloc(nc * CHAL_SITE + 12, false)?;
        chal.upload_prefix(&chal_words(reads, c.rho1, c.rho2, Some((c.bs, c.gamma, c.lu)))?)?;
        let mut eq = A17DevBuf::<u64>::alloc(eqw.max(1) as usize, true)?;
        let mut fwb = A17DevBuf::<u64>::alloc(fw.max(1) as usize, true)?;
        let mut frac = A17DevBuf::<u64>::alloc(12 * nc, true)?;
        let mut flags = A17DevBuf::<u32>::alloc(nc, false)?;
        flags.memset_prefix(nc, 0)?;
        let (mut bad, mut why) = (counter()?, why_word()?);
        // SAFETY: codes in O1; O2 2^21; tiles, mult, chal, eq, fw sized above.
        let rc = unsafe {
            zkml_tv_o2_cast_y_check_dev(
                o1.as_ptr(),
                o1.len() as u64,
                tiles.as_ptr(),
                tw as u64,
                sites.as_ptr(),
                n,
                o2.as_ptr(),
                base,
                mult.as_ptr(),
                chal.as_ptr(),
                eq.as_mut_ptr(),
                fwb.as_mut_ptr(),
                frac.as_mut_ptr(),
                flags.as_mut_ptr(),
                bad.as_mut_ptr(),
                why.as_mut_ptr(),
                0,
                null_mut(),
            )
        };
        let r = launched("O2 check", rc).and_then(|_| {
            let mut fl = vec![0u32; nc];
            flags.download_prefix(&mut fl)?;
            Ok(StarCheck { n_bad: bad.read_one(0)?, or_bad: why.read_one(0)?, flags: fl, frac })
        });
        let w = [
            scrub(&mut eq, "O2 check eq"),
            scrub(&mut fwb, "O2 check fw"),
            scrub(&mut tiles, "O2 check tiles"),
            scrub(&mut mult, "O2 check multiplicities"),
        ];
        w.into_iter().collect::<Result<Vec<()>, String>>()?;
        let r = r?;
        scrubbed()?;
        Ok(r)
    }

    /// The lookups and tables whose leaves the composition owes for 1 layer.
    pub fn layer_lookups(lay: &LayerBwdLayout, out_lookups: &[&Lookup], tables: &[TableSpec]) -> (Vec<Lookup>, Vec<TableSpec>) {
        let mut t = tables.to_vec();
        t.push(lay.range_table());
        (out_lookups.iter().map(|l| (*l).clone()).collect(), t)
    }

    /// The leaves of `lookups` then `tables` on O1 at `lu` (6 words each,
    /// `p` then `q`), in [`LeafPlanDev`] order.
    pub fn layer_leaves_gpu(lookups: &[Lookup], tables: &[TableSpec], o1: &A17DevBuf<u64>, lu: &LuChal) -> Result<(LeafPlanDev, A17DevBuf<u64>), String> {
        secret("O1", o1)?;
        let plan = LeafPlanDev::new(lookups, tables, &[ORACLE_LAYER_MAIN])?;
        let words = usize::try_from(plan.nleaf()).ok().and_then(|n| n.checked_mul(LEAF_WORDS)).ok_or("leaf words overflow")?;
        let mut leaves = A17DevBuf::<u64>::alloc(words, true)?;
        eval_logup_leaves_gpu(&plan, &[o1], &LuChalDev::from_host(lu)?, &mut leaves)?;
        scrubbed()?;
        Ok((plan, leaves))
    }

    /// Scrubs a secret buffer the caller is done with (R-SC3).
    pub fn scrub_layer_buf(b: &mut A17DevBuf<u64>, site: &str) -> Result<(), String> {
        scrub(b, site)
    }
}

#[cfg(all(test, feature = "cuda_kernels", feature = "test-support"))]
mod tests {
    use super::*;
    use crate::c2p_gpu::{GpuCommitment, GpuSeed};
    use crate::tv::scale_a17_gpu::A17DevBuf;
    use ark_ff::{Field, One, Zero};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape};
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Instant;
    use zkml_reduction::fasr_next::b1_k17::reference as kr;
    use zkml_reduction::fasr_next::b1_k17::{m0_of, CastShape, Limbs, TIGHT10};
    use zkml_reduction::fasr_next::block_rne_norm as brn;
    use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
    use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, Tag};
    use zkml_reduction::fasr_next::msc::{check_forms_in, eval_term, CellSource, OpeningKind};
    use zkml_reduction::fasr_next::nonneg_div::leaf::check::{balance, SparseCells};
    use zkml_reduction::fasr_next::nonneg_div::leaf::{base_word, Lookup, Table, TableSpec, TAG_RANGE24};
    use zkml_reduction::fasr_next::nonneg_div::prover as dp;
    use zkml_reduction::fasr_next::nonneg_div::{fe, DenomForm, DivShape};
    use zkml_reduction::goldilocks::{lift, Ext as E};
    use zkml_reduction::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO;
    use zkml_reduction::tv::deg5_zc::prover::{check_closings, home_value};
    use zkml_reduction::tv::deg5_zc::{eq_table, AtomSpec};
    use zkml_reduction::tv::f8_contract::{ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN};
    use zkml_reduction::tv::layer_bwd_oracle::prover::{masks, prove as cpu_prove, put_masks, virt_table, Forge};
    use zkml_reduction::tv::layer_bwd_oracle::{
        verify_layer_bwd, verify_layer_bwd_at, CastIn, CastSite, DivIn, FCol, FixedIn, FixedLayout, FixedShape, FixedSite, GroupShape,
        Grid, LCol, LayerBwdMap, LayerBwdProof, LayerCastLayout, LayerCastShape, LayerInputs, LayerOut, LayerShapes, LegIn, LegMode,
        LegShape, MapPlan, NCol, NormGroupLayout, NormSite, StarSite, Virt, LAYER_SCOPE, NAME_STAR, NORM_META, O1_LOG_N, O2_LOG_N,
        O2_SITE_CELLS, THREE_LIMB_N9_N11, UP_BIAS_LOG, UP_STEP_LOG,
    };
    use zkml_reduction::tv::SplitMix;

    const ROOT: Tag = Tag::new(b"tv/b3/layer_test_root");
    const T_END: Tag = Tag::new(b"tv/b3/layer_test_end");
    const TOY_INPUTS: u64 = 1 << 18;
    const TOY_MR: u64 = 1 << 24;
    const GRID: i64 = -20;
    const RES1_OFF: i64 = 3;
    const BLOCK16: [NCol; 16] = [
        NCol::BlkNz,
        NCol::EBlk,
        NCol::Tis0,
        NCol::Edge,
        NCol::Tsig,
        NCol::Xfl,
        NCol::Bmo,
        NCol::C2En,
        NCol::TQ,
        NCol::TRv,
        NCol::TS,
        NCol::TSh,
        NCol::AbsQ,
        NCol::TSlack,
        NCol::Rem,
        NCol::Fl,
    ];
    const ES: [NCol; 3] = [NCol::Es0, NCol::Es1, NCol::Es2];

    fn gpu_present() -> bool {
        // SAFETY: no arguments; reports whether a CUDA device answers.
        let has = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
        if !has {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set, no CUDA device");
            eprintln!("TV_B3_L2_GPU SKIP no CUDA device");
        }
        has
    }

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    fn word(v: i128) -> u64 {
        v.rem_euclid(i128::from(P)) as u64
    }

    fn spec(log: u32, at: u64) -> AtomSpec {
        AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: at, log_size: log }
    }

    fn rne(n: i128, sh: i64) -> i128 {
        if sh <= 0 {
            return n;
        }
        let s = 1i128 << sh;
        let (q, r) = (n.div_euclid(s), n.rem_euclid(s));
        if 2 * r > s || (2 * r == s && q.rem_euclid(2) == 1) { q + 1 } else { q }
    }

    /// Dense O1 and O2 cells as a cell source.
    struct Dense<'a> {
        o1: &'a [u64],
        o2: &'a [u64],
    }

    impl CellSource for Dense<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            let w = match oracle {
                ORACLE_LAYER_MAIN => self.o1.get(idx as usize),
                ORACLE_LAYER_CAST_Y => self.o2.get(idx as usize),
                _ => None,
            };
            B::from(w.copied().unwrap_or(0))
        }
    }

    fn put(o: &mut [u64], a: AtomSpec, v: &[i128]) {
        for (i, &x) in v.iter().enumerate() {
            o[a.offset as usize + i] = word(x);
        }
    }

    fn put_b(o: &mut [u64], a: AtomSpec, v: &[B]) {
        for (i, &x) in v.iter().enumerate() {
            o[a.offset as usize + i] = canon(x);
        }
    }

    fn zero_atom(o: &mut [u64], a: AtomSpec) {
        o[a.offset as usize..(a.offset + (1u64 << a.log_size)) as usize].fill(0);
    }

    /// A test seed of the dense cells (the O1 chain root).
    fn dense_root(oracle: u32, cells: &[u64]) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(oracle.to_le_bytes());
        for (i, &v) in cells.iter().enumerate() {
            if v != 0 {
                h.update((i as u64).to_le_bytes());
                h.update(v.to_le_bytes());
            }
        }
        let mut r = [0u8; 32];
        r.copy_from_slice(&h.finalize());
        r
    }

    /// The nonzero cells of 1 oracle as sparse cells.
    fn sparse(oracle: u32, cells: &[u64]) -> SparseCells {
        let mut s = SparseCells::default();
        for (i, &v) in cells.iter().enumerate() {
            if v != 0 {
                s.map.insert((oracle, i as u64), B::from(v));
            }
        }
        s
    }

    fn chain(root: &[u8; 32]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv-b3-layer-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, root);
        ch
    }

    fn col_of<C: PartialEq + Copy + std::fmt::Debug>(cols: &[(C, AtomSpec)], c: C) -> Result<AtomSpec, String> {
        cols.iter().find(|p| p.0 == c).map(|p| p.1).ok_or_else(|| format!("column {c:?} absent"))
    }

    // ---- host references (ports of the oracle test references)

    /// The device flags: `af` on every active tile at `e_floor` (not only a
    /// lifted one), `am` at `-126`; both pass `af fs = 0`, `am (e_b + 126)`.
    fn at_floor_flags(p: &mut kr::CastPlan) {
        for t in 0..p.tiles.len() {
            let e_floor = p.rows[p.row_of_tile(t)].e_floor;
            let tl = &mut p.tiles[t];
            if tl.nz != 1 {
                continue;
            }
            tl.af = i128::from(tl.e_b == e_floor);
            tl.am = i128::from(tl.e_b == -126);
            tl.lb_en = (1 - tl.af) * (1 - tl.am);
            tl.l0 = tl.lb_en * (tl.s_w * tl.abs_vb - i128::from(TIGHT10) * tl.t_b - 1);
        }
    }

    /// `kr::plan`, with 1-tile rows padded by an inactive zero tile and a
    /// 1-row site by an inactive zero row (the reference wants both >= 1).
    fn plan_padded(ks: CastShape, w: &[i128], g: &[i64]) -> Result<kr::CastPlan, String> {
        let n = 1usize << ks.n_c;
        if ks.rbits == 0 {
            let wp: Vec<i128> = w.iter().copied().chain(std::iter::repeat_n(0, w.len())).collect();
            let gp: Vec<i64> = g.iter().copied().chain(g.iter().copied()).collect();
            let p = plan_padded(CastShape { rbits: 1, ..ks }, &wp, &gp)?;
            let (elems, tiles) = (p.elems[..w.len()].to_vec(), p.tiles[..g.len()].to_vec());
            return Ok(kr::CastPlan { shape: ks, g: g.to_vec(), elems, tiles, rows: p.rows[..1].to_vec() });
        }
        if ks.bk > 0 {
            return kr::plan(ks, w, g);
        }
        let mut wp = vec![0i128; 2 * w.len()];
        for (t, tile) in w.chunks(n).enumerate() {
            wp[2 * t * n..(2 * t + 1) * n].copy_from_slice(tile);
        }
        let gp: Vec<i64> = g.iter().flat_map(|&v| [v, v]).collect();
        let p = kr::plan(CastShape { bk: 1, ..ks }, &wp, &gp)?;
        let elems = p.elems.chunks(n).step_by(2).flatten().cloned().collect();
        let tiles = p.tiles.iter().step_by(2).cloned().collect();
        Ok(kr::CastPlan { shape: ks, g: g.to_vec(), elems, tiles, rows: p.rows })
    }

    fn cast_cells(l: &LayerCastLayout, w: &[i128], g: &[i64], o: &mut [u64]) -> Result<kr::CastPlan, String> {
        let s = l.shape;
        let ks = CastShape { n_c: s.n_c, bk: s.bk + s.rbits - s.fl_bits, rbits: s.fl_bits, limbs: s.limbs };
        let mut p = plan_padded(ks, w, g)?;
        at_floor_flags(&mut p);
        let m24 = (1i128 << 24) - 1;
        let col = |c: LCol| l.need(c);
        let (el, tl) = (&p.elems, &p.tiles);
        put(o, col(LCol::Code)?, &el.iter().map(|e| i128::from(e.c)).collect::<Vec<_>>());
        put(o, col(LCol::Oh)?, &el.iter().map(|e| e.oh).collect::<Vec<_>>());
        match s.limbs {
            Limbs::One => {
                put(o, col(LCol::LTop)?, &el.iter().map(|e| e.l).collect::<Vec<_>>());
                put(o, col(LCol::HTop)?, &el.iter().map(|e| e.h).collect::<Vec<_>>());
            }
            Limbs::Two => {
                let neg: Vec<bool> = (0..el.len()).map(|x| tl[p.tile_of(x)].ineg == 1).collect();
                put(o, col(LCol::LLo)?, &el.iter().zip(&neg).map(|(e, &n)| if n { e.l } else { e.l & m24 }).collect::<Vec<_>>());
                put(o, col(LCol::LTop)?, &el.iter().zip(&neg).map(|(e, &n)| if n { e.w + (1 << 23) } else { e.l >> 24 }).collect::<Vec<_>>());
                put(o, col(LCol::HLo)?, &el.iter().map(|e| e.h & m24).collect::<Vec<_>>());
                put(o, col(LCol::HTop)?, &el.iter().map(|e| e.h >> 24).collect::<Vec<_>>());
            }
        }
        let two = s.limbs == Limbs::Two;
        let tcol = |f: fn(&kr::Tile) -> i128| tl.iter().map(f).collect::<Vec<i128>>();
        let tiles = [
            (LCol::Sig, tcol(|t| t.sig)),
            (LCol::Vb, tcol(|t| t.v_b)),
            (LCol::Tb, tcol(|t| t.t_b)),
            (LCol::Sw, tcol(|t| t.s_w)),
            (LCol::Eb, tcol(|t| t.e_b)),
            (LCol::Nz, tcol(|t| t.nz)),
            (LCol::TileMul, tcol(|t| t.tile_mul)),
            (LCol::Rmo, tcol(|t| t.rmo)),
            (LCol::Af, tcol(|t| t.af)),
            (LCol::Am, tcol(|t| t.am)),
            (LCol::De, tcol(|t| t.de)),
            (LCol::LbEn, tcol(|t| t.lb_en)),
            (LCol::AbsVb, tcol(|t| t.abs_vb)),
            (LCol::Fs, tcol(|t| t.fs)),
        ];
        for (c, v) in tiles {
            put(o, col(c)?, &v);
        }
        let l0 = tcol(|t| t.l0);
        put(o, col(LCol::L0)?, &l0.iter().map(|&v| if two { v & m24 } else { v }).collect::<Vec<_>>());
        if two {
            put(o, col(LCol::L1)?, &l0.iter().map(|&v| v >> 24).collect::<Vec<_>>());
            put(o, col(LCol::Ineg)?, &tcol(|t| t.ineg));
        }
        let inv: Vec<B> = tl.iter().map(|t| B::from(word(t.abs_vb)).inverse().unwrap_or_else(B::zero)).collect();
        put_b(o, col(LCol::InvVb)?, &inv);
        put(o, col(LCol::EFloor)?, &p.rows.iter().map(|r| r.e_floor).collect::<Vec<_>>());
        put(o, col(LCol::RowNz)?, &p.rows.iter().map(|r| r.row_nz).collect::<Vec<_>>());
        Ok(p)
    }

    #[derive(Clone, Debug)]
    struct LegData {
        n: Vec<i128>,
        e: Vec<i64>,
        rnz: Vec<i128>,
        up: Option<Vec<i128>>,
    }

    #[derive(Clone, Debug, Default)]
    struct LegW {
        q: Vec<i128>,
        rv: Vec<i128>,
        sv: Vec<i128>,
        qlsb: Vec<i128>,
        meta: Vec<[i128; 8]>,
        trow: Vec<i128>,
        tco: Vec<i128>,
    }

    #[derive(Clone, Debug, Default)]
    struct NormW {
        legs: Vec<LegW>,
        blk: Vec<[i128; 16]>,
        es: Vec<i128>,
        sel: Vec<Vec<i128>>,
        any: i128,
        e_max: i128,
    }

    fn bi(c: NCol) -> usize {
        BLOCK16.iter().position(|&y| y == c).unwrap_or(usize::MAX)
    }

    /// The honest group: `e_raw` per block, the floor lift, the tight pick.
    fn norm_ref(gs: &GroupShape, d: &[LegData]) -> Result<NormW, String> {
        let (nb, rib, nj) = (gs.nb as usize, gs.rib as usize, gs.nj as usize);
        let k = nb + rib + nj;
        let (n, nblk) = (1usize << k, 1usize << nb);
        let mrow = |m: usize, x: usize| x >> (k - gs.meta_bits(m) as usize);
        let blk_of = |m: usize, r: usize| if gs.legs[m].block_meta { r } else { r >> rib };
        let elems = |b: usize| (b << (rib + nj))..((b + 1) << (rib + nj));
        let key = |m: usize, r: usize, e: i64| -> Option<(i64, [i128; 6])> {
            let mode = gs.legs[m].mode;
            if d[m].rnz[r] == 0 {
                return brn::norm_shift_row(mode.norm(), gs.w_q, brn::SH_SENTINEL).map(|row| (brn::SH_SENTINEL, row));
            }
            let sh = e - d[m].e[r];
            if sh < mode.sh_min() {
                return None;
            }
            brn::norm_shift_row(mode.norm(), gs.w_q, sh.min(63)).map(|row| (sh, row))
        };
        let q_at = |m: usize, x: usize, sh: i64, row: &[i128; 6]| if row[5] == 1 { 0 } else { rne(d[m].n[x], sh) };
        let fits = |b: usize, e: i64| (0..d.len()).all(|m| elems(b).all(|x| key(m, mrow(m, x), e).is_some_and(|(sh, row)| q_at(m, x, sh, &row).abs() <= row[3])));
        let active = |b: usize| -> Vec<(usize, usize)> {
            let mut v = Vec::new();
            for m in 0..d.len() {
                for r in 0..1usize << gs.meta_bits(m) {
                    if blk_of(m, r) == b && d[m].rnz[r] == 1 {
                        v.push((m, r));
                    }
                }
            }
            v
        };
        for m in 0..d.len() {
            if let Some(x) = (0..n).find(|&x| d[m].rnz[mrow(m, x)] == 0 && d[m].n[x] != 0) {
                return Err(format!("leg {m} element {x}: N on an inactive row"));
            }
        }
        let mut e_raw = vec![None; nblk];
        for (b, er) in e_raw.iter_mut().enumerate() {
            let Some(lo) = active(b).iter().map(|&(m, r)| d[m].e[r] + gs.legs[m].mode.sh_min()).max() else {
                continue;
            };
            *er = Some((lo..lo + 256).find(|&e| fits(b, e)).ok_or_else(|| format!("block {b}: no exponent"))?);
        }
        let e_max = e_raw.iter().flatten().max().copied();
        let span = brn::FLOOR_SPAN;
        let e_blk: Vec<i64> = e_raw.iter().map(|e| e.map_or(0, |e| e.max(e_max.unwrap_or(0) - span))).collect();
        let mut legs = Vec::new();
        for m in 0..d.len() {
            let nm = 1usize << gs.meta_bits(m);
            let mut w = LegW { q: vec![0; n], rv: vec![0; n], sv: vec![0; n], qlsb: vec![0; n], meta: vec![[0; 8]; nm], trow: vec![0; 1 << (nb + rib)], tco: vec![0; 1 << (nb + nj)] };
            let mut shs = vec![0i64; nm];
            for r in 0..nm {
                let (sh, row) = key(m, r, e_blk[blk_of(m, r)]).ok_or_else(|| format!("leg {m} row {r}: no key"))?;
                shs[r] = sh;
                let far = sh >= 64;
                w.meta[r] = [row[0], i128::from(far), if far { i128::from(sh - 64) } else { 0 }, row[1], row[2], row[3], row[4], row[5]];
            }
            for x in 0..n {
                let r = mrow(m, x);
                let [_, _, _, s, s_half, qcap, is0, izr] = w.meta[r];
                let q = if izr == 1 { 0 } else { rne(d[m].n[x], shs[r]) };
                if q.abs() > qcap {
                    return Err(format!("leg {m} element {x}: |q| {q} above {qcap}"));
                }
                let qlsb = q.rem_euclid(2);
                let rv = if izr == 1 { 0 } else { d[m].n[x] - q * s + s_half - qlsb * (1 - is0) };
                let sv = s + is0 - 2 * qlsb - rv;
                if rv < 0 || sv < 0 {
                    return Err(format!("leg {m} element {x}: r {rv} s {sv}"));
                }
                (w.q[x], w.qlsb[x], w.rv[x], w.sv[x]) = (q, qlsb, rv, sv);
            }
            legs.push(w);
        }
        let mut out = NormW { legs, blk: vec![[0; 16]; nblk], es: vec![0; nblk], sel: vec![vec![0; nblk]; d.len()], any: i128::from(e_max.is_some()), e_max: e_max.map_or(0, i128::from) };
        let half = 1i128 << (gs.w_q - 1);
        let bmo = (0..nblk).find(|&b| e_raw[b] == Some(e_blk[b]) && e_max == Some(e_blk[b]));
        let trow_at = |m: usize, r: usize| if gs.legs[m].block_meta { r << rib } else { r };
        for b in 0..nblk {
            let Some(er) = e_raw[b] else {
                continue;
            };
            let eb = e_blk[b];
            let act = active(b);
            let mut v = [0i128; 16];
            v[bi(NCol::BlkNz)] = 1;
            v[bi(NCol::EBlk)] = i128::from(eb);
            v[bi(NCol::Xfl)] = i128::from(eb > er);
            v[bi(NCol::Bmo)] = i128::from(bmo == Some(b));
            v[bi(NCol::Fl)] = i128::from(eb - e_max.unwrap_or(0) + span);
            if eb > er {
                let (m, r) = act.iter().copied().find(|&(m, r)| out.legs[m].meta[r][7] == 1).unwrap_or(act[0]);
                out.legs[m].trow[trow_at(m, r)] = 1;
                out.sel[m][b] = 1;
            } else if let Some(&(m, r)) = act.iter().find(|&&(m, r)| eb - d[m].e[r] == gs.legs[m].mode.sh_min()) {
                v[bi(NCol::Tis0)] = 1;
                out.legs[m].trow[trow_at(m, r)] = 1;
                out.sel[m][b] = 1;
            } else {
                let mut found = None;
                'pick: for m in (0..d.len()).filter(|&m| gs.legs[m].tco) {
                    for x in elems(b).filter(|&x| d[m].rnz[mrow(m, x)] == 1) {
                        let lw = &out.legs[m];
                        let (q, rv, s, shh) = (lw.q[x], lw.rv[x], lw.meta[mrow(m, x)][3], lw.meta[mrow(m, x)][4]);
                        let rem = if q < 0 { shh - rv } else { rv - shh };
                        if q.abs() > half || (q.abs() == half && 4 * rem > s) {
                            found = Some((m, x, q, rv, s, shh, rem));
                            break 'pick;
                        }
                    }
                }
                let (m, x, q, rv, s, shh, rem) = found.ok_or_else(|| format!("block {b}: no tight element"))?;
                let edge = i128::from(q.abs() == half);
                for (c, val) in [
                    (NCol::C2En, 1),
                    (NCol::TQ, q),
                    (NCol::TRv, rv),
                    (NCol::TS, s),
                    (NCol::TSh, shh),
                    (NCol::Tsig, i128::from(q < 0)),
                    (NCol::AbsQ, q.abs()),
                    (NCol::Edge, edge),
                    (NCol::TSlack, (1 - edge) * (q.abs() - half - 1)),
                    (NCol::Rem, rem),
                ] {
                    v[bi(c)] = val;
                }
                out.es[b] = edge * (4 * rem - s - 1);
                out.legs[m].trow[x >> nj] = 1;
                out.legs[m].tco[((x >> (rib + nj)) << nj) | (x & ((1 << nj) - 1))] = 1;
                out.sel[m][b] = 1;
            }
            out.blk[b] = v;
        }
        Ok(out)
    }

    fn limbs_of(v: &[i128], i: usize, last: bool) -> Vec<i128> {
        v.iter().map(|&x| if last { x >> (24 * i) } else { (x >> (24 * i)) & ((1 << 24) - 1) }).collect()
    }

    fn norm_cells(l: &NormGroupLayout, d: &[LegData], o: &mut [u64]) -> Result<NormW, String> {
        let gs = &l.shape;
        let w = norm_ref(gs, d)?;
        let n = 1usize << gs.k();
        for (m, (lg, lw)) in l.legs.iter().zip(&w.legs).enumerate() {
            let ls = gs.legs[m];
            let c = |x: NCol| col_of(&lg.cols, x);
            if ls.own_q {
                put(o, c(NCol::Q)?, &lw.q);
            }
            put(o, c(NCol::QLsb)?, &lw.qlsb);
            let rc = ls.mode.r_cols();
            for (i, &col) in rc.iter().enumerate() {
                put(o, c(col)?, &limbs_of(&lw.rv, i, i + 1 == rc.len()));
            }
            for (i, &col) in ls.mode.s_cols().iter().enumerate() {
                put(o, c(col)?, &limbs_of(&lw.sv, i, false));
            }
            if let Some(up) = &d[m].up {
                put(o, c(NCol::ULo)?, &up.iter().map(|&u| (u + (1i128 << UP_BIAS_LOG)).rem_euclid(1 << UP_STEP_LOG)).collect::<Vec<_>>());
            }
            for (j, &col) in NORM_META.iter().enumerate() {
                put(o, c(col)?, &lw.meta.iter().map(|r| r[j]).collect::<Vec<_>>());
            }
            put(o, c(NCol::TRow)?, &lw.trow);
            if ls.tco {
                put(o, c(NCol::Tco)?, &lw.tco);
            }
            if let Some(qo) = lg.q_out {
                put(o, qo, &(0..n).map(|x| w.legs.iter().map(|v| v.q[x]).sum()).collect::<Vec<i128>>());
            }
        }
        for (j, &col) in BLOCK16.iter().enumerate() {
            put(o, l.need(col)?, &w.blk.iter().map(|v| v[j]).collect::<Vec<_>>());
        }
        let ne = gs.es_limbs();
        for (i, &col) in ES[..ne].iter().enumerate() {
            put(o, l.need(col)?, &limbs_of(&w.es, i, i + 1 == ne));
        }
        put(o, l.need(NCol::Any)?, &[w.any]);
        put(o, l.need(NCol::EMax)?, &[w.e_max]);
        for (m, a) in l.leg_sel.iter().enumerate() {
            put(o, *a, &w.sel[m]);
        }
        Ok(w)
    }

    fn fixed_cells(l: &FixedLayout, n: &[i128], u: &[i128], o: &mut [u64]) -> Result<(), String> {
        let k = l.shape.k();
        let (sha, qcap) = l.shape.step_a();
        let sh = i64::from(sha);
        let rows = 1usize << k;
        let mut a: Vec<[i128; 5]> = Vec::with_capacity(rows);
        for &nx in &n[..rows] {
            let q = rne(nx, sh);
            if q.abs() > i128::from(qcap) {
                return Err(format!("step A: |q| {q} above {qcap}"));
            }
            let ql = q.rem_euclid(2);
            let r = nx - q * (1 << sh) + (1 << (sh - 1)) - ql;
            let s = (1i128 << sh) - 2 * ql - r;
            if r < 0 || s < 0 {
                return Err(format!("step A: r {r} s {s}"));
            }
            a.push([q, ql, r, i128::from(r == 1 << 24), i128::from(s == 1 << 24)]);
        }
        for (j, c) in [FCol::AQ, FCol::AQLsb, FCol::ARLo, FCol::AROne, FCol::ASOne].into_iter().enumerate() {
            if let Ok(at) = l.need(c) {
                put(o, at, &a.iter().map(|v| v[j]).collect::<Vec<_>>());
            }
        }
        if let Some(q) = l.q_in {
            put(o, q, &a.iter().map(|v| v[0]).collect::<Vec<_>>());
        }
        if let (FixedShape::Vjp { op_frac, .. }, Some(ua)) = (l.shape, l.u) {
            let f = i64::from(op_frac);
            let qcc = 1i128 << (48 - op_frac);
            let m24 = (1i128 << 24) - 1;
            let mut b: Vec<[i128; 5]> = Vec::with_capacity(rows);
            for (x, av) in a.iter().enumerate() {
                let v = u[ua.cell_of(k, x)] * av[0];
                let bq = rne(v, f);
                let bl = bq.rem_euclid(2);
                let br = v - bq * (1 << f) + (1 << (f - 1)) - bl;
                let (qh, qt) = ((bq + qcc - bl) / 2, (qcc - bl - bq) / 2);
                if br < 0 || qh < 0 || qt < 0 || qh >> 48 != 0 || qt >> 48 != 0 {
                    return Err(format!("step B: row {x}"));
                }
                b.push([bq, bl, br, qh & m24, qt & m24]);
            }
            for (j, c) in [FCol::BQ, FCol::BQLsb, FCol::BRLo, FCol::BHLo, FCol::BKLo].into_iter().enumerate() {
                put(o, l.need(c)?, &b.iter().map(|v| v[j]).collect::<Vec<_>>());
            }
        }
        Ok(())
    }

    /// Honest multiplicities of `lookups` into `tables` on dense cells.
    fn dense_mults(src: &Dense<'_>, lookups: &[&Lookup], tables: &[TableSpec]) -> Result<Vec<(u64, u64)>, String> {
        let idx: Vec<HashMap<Vec<u64>, usize>> = tables
            .iter()
            .map(|t| {
                let mut m = HashMap::new();
                if let Table::Tuple { rows, .. } = &t.table {
                    for i in (0..rows.len()).rev() {
                        m.insert(t.row(i), i);
                    }
                }
                m
            })
            .collect();
        let mut cnt: Vec<Vec<u64>> = tables.iter().map(|t| vec![0u64; 1usize << t.log_rows()]).collect();
        for l in lookups {
            let ti = tables.iter().position(|t| t.tag == l.tag).ok_or_else(|| format!("{}: no table of tag {:#x}", l.name, l.tag))?;
            for x in 0..1usize << l.k {
                let w: Option<Vec<u64>> = l.row_at(src, x).iter().map(|&v| base_word(v)).collect();
                let w = w.ok_or_else(|| format!("{}: row {x} not in the base field", l.name))?;
                let r = match tables[ti].table {
                    Table::Range24 { .. } => (w.len() == 1 && w[0] < 1 << 24).then(|| w[0] as usize),
                    Table::Tuple { .. } => idx[ti].get(&w).copied(),
                };
                let r = r.ok_or_else(|| format!("{}: key off its table at row {x}", l.name))?;
                cnt[ti][r] += 1;
            }
        }
        let mut out = Vec::new();
        for (t, c) in tables.iter().zip(cnt) {
            for (i, v) in c.into_iter().enumerate() {
                out.push((t.mult.offset + i as u64, v));
            }
        }
        Ok(out)
    }

    // ---- fixtures

    struct Bump {
        at: u64,
        hi: u64,
    }

    impl Bump {
        fn at(&mut self, log: u32) -> AtomSpec {
            let n = 1u64 << log;
            let a = self.at.div_ceil(n) * n;
            self.at = a + n;
            assert!(self.at <= self.hi, "inputs past {}", self.hi);
            spec(log, a)
        }
    }

    #[derive(Clone, Debug)]
    struct LegGen {
        a: Vec<i128>,
        b: Option<Vec<i128>>,
        c: Option<Vec<i128>>,
        up: Option<Vec<i128>>,
        e: Vec<i64>,
        e_off: i64,
        rnz: Vec<i128>,
    }

    impl LegGen {
        fn n(&self) -> Vec<i128> {
            (0..self.a.len())
                .map(|x| {
                    let mut v = self.a[x] * self.up.as_ref().map_or(1, |u| u[x]) * self.b.as_ref().map_or(1, |b| b[x]);
                    if let Some(c) = &self.c {
                        v -= 3 * c[x];
                    }
                    v
                })
                .collect()
        }
    }

    struct Gen {
        div_e: Option<Vec<u64>>,
        casts: Vec<Vec<i128>>,
        norms: Vec<Vec<LegGen>>,
        fixed: Vec<(Vec<i128>, Vec<i128>)>,
    }

    struct Fix {
        lay: LayerBwdLayout,
        host: Vec<u64>,
        image: Vec<u64>,
        fixed_n: Vec<Vec<u64>>,
        root: [u8; 32],
        masks: zkml_reduction::tv::layer_bwd_oracle::prover::LayerMasks,
    }

    fn rand_i(r: &mut SplitMix, bits: u32) -> i128 {
        let span = 1u64 << bits;
        i128::from(r.below(2 * span + 1)) - i128::from(span)
    }

    /// Per tile `amax` in `[2^12, 2^hi]`, about 3 in 100 tiles zero, the
    /// last floor group zero when there are 4 or more.
    fn gen_cast(r: &mut SplitMix, s: &LayerCastShape) -> Vec<i128> {
        let (n_c, k) = (s.n_c as usize, s.k());
        let hi = if s.limbs == Limbs::Two { 38 } else { 22 };
        let nt = 1usize << (k - n_c);
        let mut w = vec![0i128; 1 << k];
        let ng = 1usize << s.fl_bits;
        let per_g = (1usize << k) / ng;
        for t in 0..nt {
            if r.below(100) < 3 {
                continue;
            }
            let te = 12 + r.below(hi - 11) as u32;
            for x in t << n_c..(t + 1) << n_c {
                w[x] = rand_i(r, te);
            }
            w[t << n_c] = if r.below(2) == 0 { 1i128 << te } else { -(1i128 << te) };
        }
        if ng >= 4 {
            w[(ng - 1) * per_g..].fill(0);
        }
        w
    }

    fn gen_norms(r: &mut SplitMix, sh: &LayerShapes) -> Vec<Vec<LegGen>> {
        let mut out = Vec::new();
        for (_, g) in &sh.norms {
            let k = g.k();
            let n = 1usize << k;
            let mut legs = Vec::new();
            for (m, ls) in g.legs.iter().enumerate() {
                let mb = g.meta_bits(m) as usize;
                let rows = 1usize << mb;
                let e: Vec<i64> = (0..rows).map(|q| -12 - (q % 3) as i64).collect();
                let rnz: Vec<i128> = (0..rows).map(|q| i128::from(ls.block_meta || q % 41 != 17)).collect();
                let live = |x: usize| rnz[x >> (k - mb)] == 1;
                let (a, up) = if ls.up {
                    let a = (0..n).map(|x| if live(x) { rand_i(r, 9) } else { 0 }).collect();
                    let u = (0..n).map(|_| rand_i(r, 20)).collect();
                    (a, Some(u))
                } else {
                    ((0..n).map(|x| if live(x) { rand_i(r, g.w_q + 10) } else { 0 }).collect(), None)
                };
                legs.push(LegGen { a, b: None, c: None, up, e, e_off: 0, rnz });
            }
            out.push(legs);
        }
        out
    }

    fn gen_fixed(r: &mut SplitMix, sh: &LayerShapes) -> Vec<(Vec<i128>, Vec<i128>)> {
        sh.fixed
            .iter()
            .map(|(_, f)| {
                let n = 1usize << f.k();
                match f {
                    FixedShape::N8 { .. } => ((0..n).map(|_| rand_i(r, 46)).collect(), Vec::new()),
                    FixedShape::Vjp { op_frac, .. } => {
                        let sa = 8 + op_frac;
                        ((0..n).map(|_| rand_i(r, sa + 22)).collect(), (0..n).map(|_| rand_i(r, 16)).collect())
                    }
                }
            })
            .collect()
    }

    fn gen_div(r: &mut SplitMix, sh: &LayerShapes) -> Option<Vec<u64>> {
        sh.div.map(|d| (0..1usize << d.k).map(|_| 1 + r.below(1 << 23)).collect())
    }

    /// The host-complete O1, the image with the device atoms zeroed, the
    /// `int64` fixed inputs, the masks and the root.
    fn build(map: LayerBwdMap, g: &Gen, lo: u64, hi: u64, mr: u64, seed: u64) -> Result<Fix, String> {
        let sh = map.shapes.clone();
        let mut b = Bump { at: lo, hi };
        let mut host = vec![0u64; 1usize << O1_LOG_N];
        let div = match (sh.div, &g.div_e) {
            (Some(d), Some(e)) => {
                let rows: Vec<u64> = e.chunks(1 << (d.k - d.row_bits as usize)).map(|c| c.iter().sum()).collect();
                let (ea, pa) = (b.at(d.k as u32), b.at(d.k as u32));
                put(&mut host, ea, &e.iter().map(|&v| i128::from(v)).collect::<Vec<_>>());
                Some(DivIn { e: ea, p: pa, d: Arc::new(rows) })
            }
            _ => None,
        };
        let mut casts = Vec::new();
        for ((_, s, _), w) in sh.casts.iter().zip(&g.casts) {
            let a = b.at(s.k() as u32);
            put(&mut host, a, w);
            casts.push(CastIn { w: a, grid: Grid::Const(GRID) });
        }
        let mut norms = Vec::new();
        for ((_, gs), legs) in sh.norms.iter().zip(&g.norms) {
            let k = gs.k() as u32;
            let mut v = Vec::new();
            for (m, (ls, lg)) in gs.legs.iter().zip(legs).enumerate() {
                let a = b.at(k);
                put(&mut host, a, &lg.a);
                let mut atoms = vec![a];
                let up = lg.up.as_ref().map(|u| {
                    let s = b.at(k);
                    put(&mut host, s, u);
                    s
                });
                atoms.extend(up);
                if let Some(bb) = &lg.b {
                    let s = b.at(k);
                    put(&mut host, s, bb);
                    atoms.push(s);
                }
                let mut nn = vec![(1i128, atoms)];
                if let Some(cc) = &lg.c {
                    let s = b.at(k);
                    put(&mut host, s, cc);
                    nn.push((-3, vec![s]));
                }
                let mb = gs.meta_bits(m);
                let (ea, ra) = (b.at(mb), b.at(mb));
                put(&mut host, ea, &lg.e.iter().map(|&x| i128::from(x - lg.e_off)).collect::<Vec<_>>());
                put(&mut host, ra, &lg.rnz);
                let q_out = if ls.own_q { None } else { Some(b.at(k)) };
                v.push(LegIn { n: nn, e_in: (ea, lg.e_off), rnz: ra, up, q_out });
            }
            norms.push(v);
        }
        let mut fixed = Vec::new();
        for ((_, f), (n, u)) in sh.fixed.iter().zip(&g.fixed) {
            let k = f.k() as u32;
            let na = b.at(k);
            put(&mut host, na, n);
            fixed.push(match f {
                FixedShape::N8 { .. } => FixedIn { n: na, q_in: Some(b.at(k)), u: None },
                FixedShape::Vjp { .. } => {
                    let ua = b.at(k);
                    put(&mut host, ua, u);
                    FixedIn { n: na, q_in: None, u: Some(ua) }
                }
            });
        }
        let inputs = LayerInputs { div, casts, norms, fixed, range_mult: AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: mr, log_size: 24 } };
        let lay = zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout::new(map, &inputs)?;
        lay.check()?;
        if let (Some(dl), Some(e)) = (&lay.div, &g.div_e) {
            let rows: Vec<u64> = match &inputs.div {
                Some(d) => (*d.d).clone(),
                None => Vec::new(),
            };
            for (a, v) in dp::witness(dl, e, &rows)?.cols {
                put_b(&mut host, a, &v);
            }
        }
        for (i, w) in g.casts.iter().enumerate() {
            let nt = 1usize << lay.casts[i].shape.kb();
            cast_cells(&lay.casts[i], w, &vec![GRID; nt], &mut host)?;
        }
        for (j, legs) in g.norms.iter().enumerate() {
            let d: Vec<LegData> = legs.iter().map(|l| LegData { n: l.n(), e: l.e.clone(), rnz: l.rnz.clone(), up: l.up.clone() }).collect();
            norm_cells(&lay.norms[j], &d, &mut host)?;
        }
        for (j, (n, u)) in g.fixed.iter().enumerate() {
            fixed_cells(&lay.fixed[j], n, u, &mut host)?;
        }
        let arms = lay.arms(&Default::default())?;
        let mut writes = Vec::new();
        {
            let src = Dense { o1: &host, o2: &[] };
            for (i, c) in lay.casts.iter().enumerate() {
                let tabs = c.tables();
                let lks: Vec<&Lookup> = arms[i].lookups.iter().filter(|l| tabs.iter().any(|t| t.tag == l.tag)).collect();
                writes.extend(dense_mults(&src, &lks, &tabs)?);
            }
            let ntabs: Vec<TableSpec> = lay.tables().into_iter().filter(|t| lay.shift_tables.iter().any(|s| s.2 == t.mult)).collect();
            let all: Vec<&Lookup> = arms.iter().flat_map(|a| a.lookups.iter()).collect();
            let lks: Vec<&Lookup> = all.iter().copied().filter(|l| ntabs.iter().any(|t| t.tag == l.tag)).collect();
            writes.extend(dense_mults(&src, &lks, &ntabs)?);
            let mut rl: Vec<Lookup> = all.iter().filter(|l| l.tag == TAG_RANGE24).map(|l| (*l).clone()).collect();
            if let Some(d) = &lay.div {
                rl.extend(d.lookups()?.into_iter().filter(|l| l.tag == TAG_RANGE24));
            }
            let rr: Vec<&Lookup> = rl.iter().collect();
            writes.extend(dense_mults(&src, &rr, &[lay.range_table()])?);
        }
        for (at, v) in writes {
            host[at as usize] = v;
        }
        let m = masks(&lay, &Default::default(), seed)?;
        let mut sc = SparseCells::default();
        put_masks(&lay, &Default::default(), &m, &mut sc)?;
        for (&(o, i), &v) in &sc.map {
            assert_eq!(o, ORACLE_LAYER_MAIN);
            host[i as usize] = canon(v);
        }
        let mut image = host.clone();
        if let Some(d) = &lay.div {
            zero_atom(&mut image, d.p);
            for c in [zkml_reduction::fasr_next::nonneg_div::DivCol::RLo, zkml_reduction::fasr_next::nonneg_div::DivCol::SLo, zkml_reduction::fasr_next::nonneg_div::DivCol::POne] {
                zero_atom(&mut image, d.col_spec(c).ok_or("division column")?);
            }
        }
        for c in &lay.casts {
            for &(_, a) in &c.cols {
                zero_atom(&mut image, a);
            }
            zero_atom(&mut image, c.shift_mult);
            zero_atom(&mut image, c.pow_mult);
        }
        for f in &lay.fixed {
            for fc in [FCol::AQ, FCol::AQLsb, FCol::ARLo, FCol::AROne, FCol::ASOne] {
                if let Ok(a) = f.need(fc) {
                    zero_atom(&mut image, a);
                }
            }
        }
        for s in &lay.shift_tables {
            zero_atom(&mut image, s.2);
        }
        let fixed_n = g.fixed.iter().map(|(n, _)| n.iter().map(|&v| v as i64 as u64).collect()).collect();
        let root = dense_root(ORACLE_LAYER_MAIN, &host);
        Ok(Fix { lay, host, image, fixed_n, root, masks: m })
    }

    fn toy_map() -> Result<LayerBwdMap, String> {
        let c = |s: CastSite| (s, s.nano_shape(), s.nano_floor_l());
        let l2 = LegShape { mode: LegMode::L2, block_meta: false, tco: true, own_q: true, up: false };
        let res1 = LegShape { mode: LegMode::Res1, block_meta: true, tco: false, own_q: false, up: false };
        let g2 = GroupShape { nb: 2, rib: 2, nj: 2, w_q: 6, legs: vec![l2, res1] };
        let g1 = GroupShape { nb: 1, rib: 1, nj: 2, w_q: 6, legs: vec![LegShape { block_meta: true, up: true, ..l2 }] };
        let shapes = LayerShapes {
            div: Some(DivShape { k: 8, row_bits: 2, d_top: 9, form: DenomForm::Public }),
            casts: vec![c(CastSite::L19), c(CastSite::L20), c(CastSite::L29)],
            norms: vec![(NormSite::N4N5, g2), (NormSite::N1b, g1)],
            fixed: vec![(FixedSite::N8, FixedShape::N8 { k: 10 }), (FixedSite::Vjp4, FixedShape::Vjp { k: 2, op_frac: 16 })],
        };
        let taken = vec![(0, TOY_INPUTS), (TOY_MR, 2 * TOY_MR)];
        let plan = MapPlan {
            taken,
            baseline: TOY_INPUTS,
            data_cap: 2 * TOY_MR,
            norm_meta: None,
            cast_row_meta: None,
            floor_l: None,
            o2_base: 0,
            mask_lo: 2 * TOY_MR,
            mask_hi: 2 * TOY_MR + (1 << 20),
        };
        LayerBwdMap::build(0, 0, shapes, plan)
    }

    /// The oracle's toy groups (cases 1, 2, 3, a lift, a far block).
    fn toy_norms() -> Vec<Vec<LegGen>> {
        let z = [0i128; 4];
        let g2_n0 = [
            [1000, -200, 33, 0],
            [-500, 10, 0, 7],
            [300, 300, -300, 1],
            z,
            [100, -7, 3, 0],
            [-90, 0, 0, 1],
            [5, 5, 5, 5],
            [3, 0, -1, 0],
            [1500, -1000, 20, 0],
            [64, -64, 0, 2],
            [7, 7, 7, 7],
            [-1, 0, 1, 0],
            z,
            z,
            z,
            z,
        ]
        .concat();
        let cc: Vec<i128> = (0..64).map(|x| if g2_n0[x] != 0 { x as i128 % 3 - 1 } else { 0 }).collect();
        let aa: Vec<i128> = (0..64).map(|x| g2_n0[x] + 3 * cc[x]).collect();
        let g2_e0 = [[0i64; 4], [-20, -20, -20, -55], [-5; 4], [0; 4]].concat();
        let l0 = LegGen { a: aa, b: Some(vec![1; 64]), c: Some(cc), up: None, e: g2_e0, e_off: 0, rnz: (0..16).map(|r| i128::from(r < 12)).collect() };
        let dd: Vec<i128> = (0..64).map(|x: i128| if x < 48 { x * 37 % 201 - 100 } else { 0 }).collect();
        let l1 = LegGen { a: dd, b: None, c: None, up: None, e: vec![-10, -70, -1, 0], e_off: RES1_OFF, rnz: vec![1, 1, 1, 0] };
        let g1 = LegGen {
            a: vec![10, -3, 4, 1, 2, 2, -1, 0, 1, 2, -1, 3, 0, 1, 1, -2],
            b: None,
            c: None,
            up: Some(vec![100, 50, -20, 7, 30, -40, 9, 5, 5, 10, 7, -20, 3, 30, -64, 1]),
            e: vec![0, -2],
            e_off: 0,
            rnz: vec![1, 1],
        };
        vec![vec![l0, l1], vec![g1]]
    }

    fn toy_fix(seed: u64) -> Result<Fix, String> {
        let map = toy_map()?;
        let mut r = SplitMix(seed);
        let sh = map.shapes.clone();
        let casts = sh.casts.iter().map(|(_, s, _)| gen_cast(&mut r, s)).collect();
        let mut fixed = gen_fixed(&mut r, &sh);
        fixed[1] = (vec![5 * (1 << 24) + (1 << 23), 4 * (1 << 24) + (1 << 23), -123_456_789_012, 777], vec![3, 1 << 20, 12_345, 1]);
        let g = Gen { div_e: gen_div(&mut r, &sh), casts, norms: toy_norms(), fixed };
        build(map, &g, 0, TOY_INPUTS, TOY_MR, 11)
    }

    fn nano_fix(seed: u64) -> Result<Fix, String> {
        let mut last = String::new();
        for t in 0..8u64 {
            let map = LayerBwdMap::nano(0, THREE_LIMB_N9_N11, 8)?;
            let mut r = SplitMix(seed + 977 * t);
            let sh = map.shapes.clone();
            let casts = sh.casts.iter().map(|(_, s, _)| gen_cast(&mut r, s)).collect();
            let g = Gen { div_e: gen_div(&mut r, &sh), casts, norms: gen_norms(&mut r, &sh), fixed: gen_fixed(&mut r, &sh) };
            match build(map, &g, 1 << 24, LAYER_FWD_DATA_NANO, 0, 11 + t) {
                Ok(f) => return Ok(f),
                Err(e) if e.contains("no tight element") || e.contains("no exponent") => last = e,
                Err(e) => return Err(e),
            }
        }
        Err(format!("no honest Nano draw in 8 seeds: {last}"))
    }

    // ---- device flow

    struct Dev {
        o1: A17DevBuf<u64>,
        fixed: Vec<A17DevBuf<u64>>,
    }

    fn upload(f: &Fix, cells: &[u64]) -> Result<Dev, String> {
        let mut o1 = A17DevBuf::<u64>::alloc(cells.len(), true)?;
        o1.upload_prefix(cells)?;
        let mut fixed = Vec::new();
        for n in &f.fixed_n {
            let mut b = A17DevBuf::<u64>::alloc(n.len(), true)?;
            b.upload_prefix(n)?;
            fixed.push(b);
        }
        Ok(Dev { o1, fixed })
    }

    fn pack(f: &Fix, d: &mut Dev) -> Result<LayerPackReport, String> {
        let src = LayerPackSrc { fixed_n: d.fixed.iter().collect(), norm_shift: true, grids: Vec::new() };
        pack_layer_o1_gpu(&f.lay, &src, &mut d.o1)
    }

    fn download(b: &A17DevBuf<u64>) -> Vec<u64> {
        let mut v = vec![0u64; b.len()];
        b.download_secret_for_gate_test(&mut v).unwrap();
        v
    }

    fn first_diff(a: &[u64], b: &[u64]) -> Option<(usize, u64, u64)> {
        a.iter().zip(b).enumerate().find(|(_, (x, y))| x != y).map(|(i, (x, y))| (i, *x, *y))
    }

    /// The atoms and tables of the layout that hold O1 cell `at`.
    fn whose(lay: &LayerBwdLayout, at: u64) -> String {
        let has = |s: &AtomSpec| s.oracle == ORACLE_LAYER_MAIN && s.offset <= at && at < s.offset + (1u64 << s.log_size);
        let mut v = Vec::new();
        for a in lay.arms(&Default::default()).unwrap_or_default() {
            for (i, s) in a.st.zc.layout.atom_specs(a.st.zc.k).iter().enumerate() {
                if has(s) {
                    v.push(format!("{:?} atom {i} at +{}", a.arm, at - s.offset));
                }
            }
        }
        for (j, c) in lay.casts.iter().enumerate() {
            for (col, s) in &c.cols {
                if has(s) {
                    v.push(format!("cast {j} {col:?} of 2^{}", s.log_size));
                }
            }
        }
        for t in lay.tables() {
            if has(&t.mult) {
                v.push(format!("table {:#x} mult at +{}", t.tag, at - t.mult.offset));
            }
        }
        for (i, h) in lay.m0_homes.iter().enumerate() {
            if (*h..h + 4).contains(&at) {
                v.push(format!("m0 home {i}"));
            }
        }
        v.join("; ")
    }

    /// The first `n` cells that differ, each with its owner.
    fn diffs(lay: &LayerBwdLayout, got: &[u64], want: &[u64], n: usize) -> String {
        let all: Vec<usize> = (0..got.len().min(want.len())).filter(|&i| got[i] != want[i]).collect();
        let head: Vec<String> =
            all.iter().take(n).map(|&i| format!("[{i}] got {} want {} ({})", got[i], want[i], whose(lay, i as u64))).collect();
        format!("{} cells differ: {}", all.len(), head.join(" | "))
    }

    fn commit_dense() -> impl FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String> {
        |o2: &A17DevBuf<u64>| {
            let mut v = vec![0u64; o2.len()];
            o2.download_secret_for_gate_test(&mut v)?;
            Ok(sparse(ORACLE_LAYER_CAST_Y, &v).root())
        }
    }

    /// A hiding C2' commitment of a whole device oracle; its root and ms.
    fn c2p_root(seed: &GpuSeed, b: &A17DevBuf<u64>, oracle: u32, log_m: u32) -> Result<([u8; 32], f64), String> {
        let shape = Shape { log_n: b.len().trailing_zeros(), log_m };
        let cfg = CommitCfg { layer: 0, oracle, salted: true, zk: true, zk_e: true };
        let t = Instant::now();
        // SAFETY: `b` holds 2^log_n canonical words on this device, synced.
        let c = unsafe { GpuCommitment::commit_device(seed, b.as_ptr(), shape, cfg, &Params::SETTLED) }
            .map_err(|e| format!("C2' commit of oracle {oracle}: {e:?}"))?;
        Ok((c.root(), ms(t)))
    }

    fn prove_on(f: &Fix, o1: &A17DevBuf<u64>, opts: &LayerGpuOpts) -> Result<(LayerGpuProof, Blake3Chain), String> {
        prove_with(f, o1, opts, &mut commit_dense())
    }

    fn prove_with(
        f: &Fix,
        o1: &A17DevBuf<u64>,
        opts: &LayerGpuOpts,
        commit: &mut dyn FnMut(&A17DevBuf<u64>) -> Result<[u8; 32], String>,
    ) -> Result<(LayerGpuProof, Blake3Chain), String> {
        let mut ch = chain(&f.root);
        let p = prove_layer_bwd_gpu(&mut ch, &f.lay, o1, opts, commit)?;
        Ok((p, ch))
    }

    fn verify(f: &Fix, pf: &LayerBwdProof, rho2: Option<&[Vec<E>]>) -> Result<(LayerOut, Blake3Chain), String> {
        let pf = LayerBwdProof::decode(&pf.encode()).map_err(|r| r.why)?;
        let mut ch = chain(&f.root);
        let out = match rho2 {
            Some(r) => verify_layer_bwd_at(&mut ch, &f.lay, &pf, &LAYER_SCOPE, r),
            None => verify_layer_bwd(&mut ch, &f.lay, &pf),
        }
        .map_err(|r| format!("layer verify: {}", r.why))?;
        Ok((out, ch))
    }

    fn holds(src: &dyn CellSource, c: &zkml_reduction::fasr_next::msc::LinClaim<E>) -> bool {
        c.terms.iter().try_fold(E::zero(), |a, t| eval_term(src, t).map(|v| a + v)) == Some(c.value)
    }

    /// Every zero-check closing and every `m_0` read on the cells.
    fn closings(out: &LayerOut, src: &Dense<'_>) -> Result<usize, String> {
        let mut n = 0;
        for (_, a) in &out.args {
            n += check_closings(src, &a.zc)?;
        }
        for s in &out.stars {
            if !holds(src, &s.m0) {
                return Err(format!("{NAME_STAR}: m_0 read of {:?} off its Y2 cells", s.site));
            }
            n += 1;
        }
        for s in &out.stars {
            check_forms_in(OpeningKind::Layer, std::slice::from_ref(&s.m0))
                .ok_or_else(|| format!("m_0 read of {:?} off the Layer opening forms", s.site))?;
        }
        Ok(n)
    }

    fn star_balance(src: &Dense<'_>, s: &StarSite, g: E) -> Result<(), String> {
        let (e1, e2) = (eq_table(&s.rho1), eq_table(&s.rho2));
        let inv = |d: E| d.inverse().ok_or_else(|| format!("{NAME_STAR}: zero denominator"));
        let mut lhs = E::zero();
        for x in 0..1usize << s.k {
            lhs += (s.b1 * e1[x] + s.b2 * e2[x]) * inv(g - lift(src.cell(s.code.oracle, s.code.offset + x as u64)))?;
        }
        let y = |base: u64, c: u64| (0..3usize).fold(E::zero(), |a, i| a + <E as ChallengeField>::basis(i) * lift(src.cell(ORACLE_LAYER_CAST_Y, base + i as u64 * 256 + c)));
        let mut rhs = E::zero();
        for c in 0..256u64 {
            rhs += (s.b1 * y(s.y1, c) + s.b2 * y(s.y2(), c)) * inv(g - fe(i128::from(c)))?;
        }
        if lhs != rhs {
            return Err(format!("{NAME_STAR}: {:?} balance off 0", s.site));
        }
        Ok(())
    }

    fn home_eval(src: &Dense<'_>, s: &StarSite) -> E {
        let h: [B; 4] = std::array::from_fn(|r| src.cell(ORACLE_LAYER_MAIN, s.home + r as u64));
        s.kappa * home_value(&h)
    }

    /// The masked read equals `sum_x eq(rho2, x) m_0(code x) + kappa m`.
    fn m0_honest(src: &Dense<'_>, s: &StarSite) -> Result<(), String> {
        let code = |x: usize| u8::try_from(canon(src.cell(s.code.oracle, s.code.offset + x as u64))).unwrap_or(0x7F);
        let want = eq_table(&s.rho2).iter().enumerate().fold(E::zero(), |a, (x, &w)| a + w * fe(m0_of(code(x))));
        if want + home_eval(src, s) != s.m0.value {
            return Err(format!("{NAME_STAR}: m_0 read of {:?} off its codes", s.site));
        }
        Ok(())
    }

    /// `sum p / q` of every leaf on the device, in batches of at most 2^25
    /// lookup rows; returns (rows, ms on the device).
    fn leaves_balance(lay: &LayerBwdLayout, out: &LayerOut, o1: &A17DevBuf<u64>) -> Result<(u64, f64), String> {
        let lks: Vec<Lookup> = out.lookups().into_iter().cloned().collect();
        let mut tabs = out.tables.clone();
        tabs.push(lay.range_table());
        let mut batches: Vec<(Vec<Lookup>, Vec<TableSpec>)> = Vec::new();
        let (mut cur, mut rows) = (Vec::new(), 0u64);
        for l in lks {
            let n = 1u64 << l.k;
            if rows + n > 1 << 25 && !cur.is_empty() {
                batches.push((std::mem::take(&mut cur), Vec::new()));
                rows = 0;
            }
            rows += n;
            cur.push(l);
        }
        batches.push((cur, tabs));
        let (mut sum, mut total, mut dev_ms) = (E::zero(), 0u64, 0.0);
        for (ls, ts) in &batches {
            let t = Instant::now();
            let (plan, mut leaves) = layer_leaves_gpu(ls, ts, o1, &out.lu)?;
            dev_ms += ms(t);
            let w = download(&leaves);
            scrub_layer_buf(&mut leaves, "test leaves")?;
            let nl = plan.nleaf() as usize;
            let ev = |i: usize, o: usize| E::from_coords(&[B::from(w[6 * i + o]), B::from(w[6 * i + o + 1]), B::from(w[6 * i + o + 2])]).unwrap();
            let mut acc = vec![E::one(); nl + 1];
            for i in 0..nl {
                acc[i + 1] = acc[i] * ev(i, 3);
            }
            let mut inv = acc[nl].inverse().ok_or("a zero leaf denominator")?;
            for i in (0..nl).rev() {
                let q = ev(i, 3);
                sum += ev(i, 0) * inv * acc[i];
                inv *= q;
            }
            total += nl as u64;
        }
        if !sum.is_zero() {
            return Err("device leaves: LogUp balance off 0".into());
        }
        Ok((total, dev_ms))
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    struct Gate2 {
        closings: usize,
        stars: usize,
        leaves: u64,
        leaf_ms: f64,
        close_ms: f64,
    }

    /// Verify, closings, forms, star balances (host and device), leaves.
    fn check_all(f: &Fix, p: &LayerGpuProof, pch: &mut Blake3Chain, rho2: Option<&[Vec<E>]>, o1: &A17DevBuf<u64>) -> Result<Gate2, String> {
        let (out, mut vch) = verify(f, &p.pf, rho2)?;
        if E::challenge(pch, T_END) != E::challenge(&mut vch, T_END) {
            return Err("prover and verifier transcripts differ".into());
        }
        assert_eq!(out.stars.len(), f.lay.casts.len());
        let o2 = download(&p.o2);
        let src = Dense { o1: &f.host, o2: &o2 };
        let t = Instant::now();
        let n = closings(&out, &src)?;
        for s in &out.stars {
            m0_honest(&src, s)?;
            star_balance(&src, s, out.gamma_star)?;
        }
        let close_ms = ms(t);
        let c = star_check_gpu(&f.lay, o1, &p.o2, &StarChal { rho1: &p.rho1, rho2: &p.rho2, bs: &p.bs, gamma: p.gamma_star, lu: &p.lu })?;
        if c.n_bad != 0 || c.flags.iter().any(|&x| x != 0) {
            return Err(format!("device star check: {} bad, flags {:?}", c.n_bad, c.flags));
        }
        let (leaves, leaf_ms) = leaves_balance(&f.lay, &out, o1)?;
        Ok(Gate2 { closings: n, stars: out.stars.len(), leaves, leaf_ms, close_ms })
    }

    // ---- tests

    #[test]
    fn layer_gpu_census_nano() {
        let map = LayerBwdMap::nano(0, THREE_LIMB_N9_N11, 8).unwrap();
        let mut b = Bump { at: 1 << 24, hi: LAYER_FWD_DATA_NANO };
        let sh = map.shapes.clone();
        let div = sh.div.map(|d| DivIn { e: b.at(d.k as u32), p: b.at(d.k as u32), d: Arc::new(vec![1; 1 << d.row_bits]) });
        let casts = sh.casts.iter().map(|(_, s, _)| CastIn { w: b.at(s.k() as u32), grid: Grid::Const(0) }).collect();
        let mut norms = Vec::new();
        for (_, g) in &sh.norms {
            let k = g.k() as u32;
            let mut legs = Vec::new();
            for (m, ls) in g.legs.iter().enumerate() {
                let a = b.at(k);
                let up = if ls.up { Some(b.at(k)) } else { None };
                let n = vec![(1, up.map_or(vec![a], |u| vec![a, u]))];
                let mb = g.meta_bits(m);
                let (e_in, rnz) = (b.at(mb), b.at(mb));
                let q_out = if ls.own_q { None } else { Some(b.at(k)) };
                legs.push(LegIn { n, e_in: (e_in, 0), rnz, up, q_out });
            }
            norms.push(legs);
        }
        let fixed = sh
            .fixed
            .iter()
            .map(|(_, f)| {
                let k = f.k() as u32;
                match f {
                    FixedShape::N8 { .. } => FixedIn { n: b.at(k), q_in: Some(b.at(k)), u: None },
                    FixedShape::Vjp { .. } => FixedIn { n: b.at(k), q_in: None, u: Some(b.at(k)) },
                }
            })
            .collect();
        let inp = LayerInputs { div, casts, norms, fixed, range_mult: AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: 0, log_size: 24 } };
        let lay = zkml_reduction::tv::layer_bwd_oracle::LayerBwdLayout::new(map, &inp).unwrap();
        let c = layer_arm_census(&lay).unwrap();
        let mut kinds: HashMap<&'static str, usize> = HashMap::new();
        for a in lay.arms(&Default::default()).unwrap() {
            for (_, v) in &a.virts {
                *kinds.entry(match v {
                    Virt::Push { .. } => "push",
                    Virt::Bcast { .. } => "bcast",
                    Virt::Lin(_) => "lin",
                })
                .or_default() += 1;
            }
        }
        let refused: Vec<&ArmFit> = c.iter().filter(|a| a.fits.is_err()).collect();
        for a in &c {
            eprintln!("TV_B3_L2_CENSUS {:?} k={} nf={} gates={} virts={} fits={}", a.arm, a.k, a.nf, a.gates, a.virts, a.fits.is_ok());
        }
        eprintln!("TV_B3_L2_CENSUS zero-checks={} refused={} virt_kinds={kinds:?} casts={} m0_homes={}", c.len(), refused.len(), lay.casts.len(), lay.m0_homes.len());
        assert_eq!(c.len(), 1 + 26 + 11 + 3);
        assert_eq!(lay.casts.len(), 26);
        assert!(refused.is_empty(), "arms off the device plan: {refused:?}");
        let n12 = c.iter().find(|a| matches!(a.arm, LayerArm::Norm(NormSite::N12N14))).unwrap();
        assert!(n12.nf > 64 && n12.fits.is_ok(), "N12N14 nf {}", n12.nf);
    }

    #[test]
    fn layer_gpu_toy_parity() {
        if !gpu_present() {
            return;
        }
        let f = toy_fix(0x7E57_0B31).unwrap();
        let mut d = upload(&f, &f.image).unwrap();
        let rep = pack(&f, &mut d).unwrap();
        let got = download(&d.o1);
        assert!(got == f.host, "device pack off the host O1: {}", diffs(&f.lay, &got, &f.host, 12));
        assert_eq!(rep.casts, 3);
        // virtual atoms against the oracle tables
        let mut sc = SparseCells::default();
        for (i, &v) in f.host.iter().enumerate() {
            if v != 0 {
                sc.map.insert((ORACLE_LAYER_MAIN, i as u64), B::from(v));
            }
        }
        let arms = f.lay.arms(&Default::default()).unwrap();
        let mut vd_checked = 0usize;
        for a in &arms {
            let k = a.st.zc.k;
            if a.virts.is_empty() {
                continue;
            }
            let all = virt_cells_for_test(&d.o1, a).unwrap();
            let specs = a.st.zc.layout.atom_specs(k);
            for (i, v) in &a.virts {
                let want: Vec<u64> = virt_table(v, k, &sc).into_iter().map(canon).collect();
                let s = specs[*i];
                let got = &all[s.offset as usize..(s.offset + (1u64 << k)) as usize];
                assert_eq!(first_diff(got, &want), None, "{:?} virtual {v:?}", a.arm);
                vd_checked += 1;
            }
        }
        assert!(vd_checked > 0);
        // GPU proof bytes equal the CPU oracle prover on the same cells
        let opts = LayerGpuOpts { self_check: true, ..Default::default() };
        let (p, mut pch) = prove_on(&f, &d.o1, &opts).unwrap();
        let mut cch = chain(&f.root);
        let (cpf, co2) = cpu_prove(&mut cch, &f.lay, &Default::default(), &sc, &Forge::default(), &f.masks, None).unwrap();
        assert_eq!(p.pf.encode(), cpf.encode(), "GPU and CPU layer proofs differ");
        let o2 = download(&p.o2);
        for (&(o, i), &v) in &co2.map {
            assert_eq!((o, o2[i as usize]), (ORACLE_LAYER_CAST_Y, canon(v)));
        }
        assert_eq!(o2.iter().filter(|&&v| v != 0).count(), co2.map.len());
        let g = check_all(&f, &p, &mut pch, None, &d.o1).unwrap();
        let mut all = sc.clone();
        for (i, &v) in o2.iter().enumerate() {
            if v != 0 {
                all.map.insert((ORACLE_LAYER_CAST_Y, i as u64), B::from(v));
            }
        }
        let (out, _) = verify(&f, &p.pf, None).unwrap();
        let lks: Vec<Lookup> = out.lookups().into_iter().cloned().collect();
        let mut t = out.tables.clone();
        t.push(f.lay.range_table());
        let rows = balance(&all, &lks, &t, &out.lu).unwrap();
        assert!(rows > 0 && g.closings > 0 && g.leaves > 0);
        assert_eq!(layer_scrub_failures(), 0);
        eprintln!(
            "TV_B3_L2_TOY PASS casts={} virt_atoms={vd_checked} proof_bytes={} closings={} stars={} leaves={} host_balance_rows={rows}",
            rep.casts,
            p.pf.encode().len(),
            g.closings,
            g.stars,
            g.leaves
        );
    }

    #[test]
    fn layer_gpu_toy_controls() {
        if !gpu_present() {
            return;
        }
        let f = toy_fix(0x7E57_0B32).unwrap();
        let mut d = upload(&f, &f.image).unwrap();
        pack(&f, &mut d).unwrap();
        // (a) the m_0 reads sent without their masks
        let opts = LayerGpuOpts { forge: LayerForge { m0_clear: true, ..Default::default() }, ..Default::default() };
        let (p, _) = prove_on(&f, &d.o1, &opts).unwrap();
        let (out, _) = verify(&f, &p.pf, None).expect("the verifier alone passes an unmasked read");
        let o2 = download(&p.o2);
        let e = closings(&out, &Dense { o1: &f.host, o2: &o2 }).unwrap_err();
        assert_eq!(e, format!("{NAME_STAR}: m_0 read of {:?} off its Y2 cells", out.stars[0].site));
        // (a') a moved home cell on an honest proof
        let (p, _) = prove_on(&f, &d.o1, &LayerGpuOpts::default()).unwrap();
        let (out, _) = verify(&f, &p.pf, None).unwrap();
        let o2 = download(&p.o2);
        let mut moved = f.host.clone();
        moved[f.lay.m0_homes[1] as usize] = canon(B::from(moved[f.lay.m0_homes[1] as usize]) + B::one());
        let e = closings(&out, &Dense { o1: &moved, o2: &o2 }).unwrap_err();
        assert_eq!(e, format!("{NAME_STAR}: m_0 read of {:?} off its Y2 cells", out.stars[1].site));
        // (b) a Y1 cell moved between 2 codes of 1 table value
        let opts = LayerGpuOpts { self_check: true, forge: LayerForge { y1_shift: Some((0, 0x7F, 0x80, fe(12_345))), ..Default::default() }, ..Default::default() };
        let (p, _) = prove_on(&f, &d.o1, &opts).unwrap();
        let (out, _) = verify(&f, &p.pf, None).expect("the verifier alone passes the shifted Y1");
        let o2 = download(&p.o2);
        let src = Dense { o1: &f.host, o2: &o2 };
        closings(&out, &src).expect("the shift keeps every closing");
        let e = star_balance(&src, &out.stars[0], out.gamma_star).unwrap_err();
        assert!(e.starts_with(NAME_STAR), "{e}");
        let c = p.check.as_ref().unwrap();
        assert!(c.n_bad > 0 && c.flags[0] & FL_CODE_LS != 0, "device check: {} bad, flags {:?}", c.n_bad, c.flags);
        assert!(c.flags[1..].iter().all(|&x| x == 0));
        assert_eq!(layer_scrub_failures(), 0);
        eprintln!("TV_B3_L2_CONTROLS PASS m0_clear=refused moved_home=refused y1_shift=refused flags0={:#x} n_bad={}", c.flags[0], c.n_bad);
    }

    #[test]
    fn layer_gpu_bounds_refusals() {
        if !gpu_present() {
            return;
        }
        let f = toy_fix(0x7E57_0B34).unwrap();
        let mut d = upload(&f, &f.image).unwrap();
        pack(&f, &mut d).unwrap();
        let (p, _) = prove_on(&f, &d.o1, &LayerGpuOpts::default()).unwrap();
        let sc = |o2: &A17DevBuf<u64>, lay: &LayerBwdLayout| {
            let c = StarChal { rho1: &p.rho1, rho2: &p.rho2, bs: &p.bs, gamma: p.gamma_star, lu: &p.lu };
            star_check_gpu(lay, &d.o1, o2, &c).map(|c| c.n_bad)
        };
        assert_eq!(sc(&p.o2, &f.lay), Ok(0), "honest O2");
        // an undersized or public O2 never reaches the check kernel
        let small = A17DevBuf::<u64>::alloc(1 << 20, true).unwrap();
        let e = sc(&small, &f.lay).unwrap_err();
        assert_eq!(e, format!("{NAME_STAR}: O2 of {} cells, 2^{O2_LOG_N} owed", 1 << 20));
        let open = A17DevBuf::<u64>::alloc(1 << O2_LOG_N, false).unwrap();
        assert_eq!(sc(&open, &f.lay).unwrap_err(), format!("{NAME_LAYER_GPU}: O2 buffer is public"));
        // a Y1 near u64::MAX, a code or multiplicity off O1
        let mut far = f.lay.clone();
        far.casts[1].y1 = u64::MAX - 255;
        assert!(super::dev::o2_base(&far).unwrap_err().contains("off the packed O2 layout"));
        far.casts[0].y1 = u64::MAX - 255 - O2_SITE_CELLS;
        far.casts[1].y1 = u64::MAX - 255;
        far.casts.truncate(2);
        assert!(super::dev::o2_base(&far).unwrap_err().contains("past 2^21"));
        assert!(sc(&p.o2, &far).is_err());
        let mut code = f.lay.clone();
        let at = code.casts[0].cols.iter().position(|c| c.0 == LCol::Code).unwrap();
        code.casts[0].cols[at].1.oracle = ORACLE_LAYER_CAST_Y;
        assert!(super::dev::o2_sites(&code, d.o1.len()).unwrap_err().contains("code column"));
        let past = super::dev::o2_sites(&f.lay, 1 << 10).unwrap_err();
        assert!(past.contains("cast code"), "{past}");
        let mut mult = f.lay.clone();
        mult.casts[2].shift_mult.oracle = ORACLE_LAYER_CAST_Y;
        let shape = "layout off its map and inputs";
        for bad in [&code, &mult] {
            assert!(sc(&p.o2, bad).unwrap_err().contains(shape));
            let mut ch = chain(&f.root);
            let e = prove_layer_bwd_gpu(&mut ch, bad, &d.o1, &LayerGpuOpts::default(), &mut commit_dense()).err().unwrap();
            assert!(e.contains(shape), "{e}");
        }
        assert_eq!(layer_scrub_failures(), 0);
        eprintln!("TV_B3_L2_BOUNDS PASS small_o2=refused public_o2=refused y1_wrap=refused code_oracle=refused code_span=refused mult_oracle=refused");
    }

    #[test]
    fn layer_gpu_nano_one_layer() {
        if !gpu_present() {
            return;
        }
        let t = Instant::now();
        let f = nano_fix(0x7E57_0B33).unwrap();
        let host_ms = ms(t);
        let fits = layer_arm_census(&f.lay).unwrap();
        let mut d = upload(&f, &f.image).unwrap();
        let mut packs = Vec::new();
        let rep = pack(&f, &mut d).unwrap();
        packs.push(rep.ms.clone());
        let got = download(&d.o1);
        assert!(got == f.host, "device pack off the host O1: {}", diffs(&f.lay, &got, &f.host, 12));
        drop(got);
        let r = SplitMix(5).next_u64();
        let mut rr = SplitMix(r);
        let mut draw = || E::from_coords(&[0; 3].map(|_| B::from(rr.next_u64() % P))).unwrap();
        let rho2: Vec<Vec<E>> = f.lay.casts.iter().map(|c| (0..c.shape.k()).map(|_| draw()).collect()).collect();
        let opts = LayerGpuOpts { rho2: Some(rho2.clone()), ..Default::default() };
        let seed = GpuSeed::fresh().unwrap();
        let mut commit = |o2: &A17DevBuf<u64>| c2p_root(&seed, o2, ORACLE_LAYER_CAST_Y, 3).map(|r| r.0);
        let (mut runs, mut o1_c2p) = (Vec::new(), Vec::new());
        let mut last = None;
        for _ in 0..3 {
            let mut d2 = upload(&f, &f.image).unwrap();
            let rep = pack(&f, &mut d2).unwrap();
            packs.push(rep.ms);
            let (o1_root, o1_ms) = c2p_root(&seed, &d2.o1, ORACLE_LAYER_MAIN, 6).unwrap();
            o1_c2p.push(o1_ms);
            let (p, ch) = prove_with(&f, &d2.o1, &opts, &mut commit).unwrap();
            runs.push(p.ms.clone());
            last = Some((p, ch, d2, o1_root));
        }
        let (p, mut pch, d2, o1_root) = last.unwrap();
        let g = check_all(&f, &p, &mut pch, Some(&rho2), &d2.o1).unwrap();
        assert_eq!(g.stars, 26);
        assert_eq!(layer_scrub_failures(), 0);
        let arm_n = p.ms.arm_ms.len();
        assert_eq!(arm_n, 41, "device arms proved");
        assert_eq!(fits.iter().filter(|a| a.fits.is_ok()).count(), 41);
        let t = Instant::now();
        f.lay.check().unwrap();
        let check_ms = ms(t);
        let med = |f: fn(&ProveMs) -> f64| median(&mut runs.iter().map(f).collect::<Vec<_>>());
        let medp = |f: fn(&PackMs) -> f64| median(&mut packs.iter().map(f).collect::<Vec<_>>());
        let (pk, pr) = (medp(|m| m.total), med(|m| m.total));
        let dev_layer = pk + pr;
        let arm_med = |i: usize| median(&mut runs.iter().map(|m| m.arm_ms[i].1).collect::<Vec<_>>());
        let mut kinds: Vec<(String, usize, f64)> = Vec::new();
        for i in 0..arm_n {
            let a = format!("{:?}", p.ms.arm_ms[i].0);
            let kind = a.split('(').next().unwrap_or("").to_string();
            match kinds.iter_mut().find(|k| k.0 == kind) {
                Some(k) => {
                    k.1 += 1;
                    k.2 += arm_med(i);
                }
                None => kinds.push((kind, 1, arm_med(i))),
            }
        }
        let n12 = p.ms.arm_ms.iter().position(|a| matches!(a.0, LayerArm::Norm(NormSite::N12N14))).unwrap();
        let top: Vec<String> = {
            let mut v: Vec<(usize, f64)> = (0..arm_n).map(|i| (i, arm_med(i))).collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            v.iter().take(5).map(|&(i, m)| format!("{:?}={m:.2}", p.ms.arm_ms[i].0)).collect()
        };
        eprintln!(
            "TV_B3_L2_NANO C2' roots: O1 (26, 6) {:02x?} in {:.2} ms (median of 3), O2 (21, 3) {:02x?}",
            &o1_root[..4],
            median(&mut o1_c2p),
            &p.pf.o2_root[..4]
        );
        eprintln!(
            "TV_B3_L2_NANO_ARMS on_gpu={arm_n} n12n14={:.2} by_kind={kinds:.2?} top5={top:?} lay_check={check_ms:.2}",
            arm_med(n12)
        );
        eprintln!(
            "TV_B3_L2_NANO PASS zero_checks={} device_arms={} closings={} stars={} leaves={} o1_cells={} o2_nonzero={}",
            fits.len(),
            fits.iter().filter(|a| a.fits.is_ok()).count(),
            g.closings,
            g.stars,
            g.leaves,
            f.host.len(),
            download(&p.o2).iter().filter(|&&v| v != 0).count()
        );
        eprintln!(
            "TV_B3_L2_NANO_MS pack: div={:.2} casts={:.2} cast_mults={:.2} fixed={:.2} norm_shift={:.2} total={:.2}",
            medp(|m| m.div),
            medp(|m| m.casts),
            medp(|m| m.cast_mults),
            medp(|m| m.fixed),
            medp(|m| m.norm_shift),
            pk
        );
        eprintln!(
            "TV_B3_L2_NANO_MS prove: div={:.2} virt={:.2} arms={:.2} o2_build={:.2} o2_c2p={:.2} m0={:.2} total={:.2}",
            med(|m| m.div),
            med(|m| m.virt),
            med(|m| m.arms),
            med(|m| m.o2_build),
            med(|m| m.o2_root),
            med(|m| m.m0),
            pr
        );
        eprintln!(
            "TV_B3_L2_NANO_MS check: leaves_device={:.2} closings_host={:.2} host_fixture={host_ms:.0} device_layer={dev_layer:.2} x8={:.2} with_leaves={:.2} x8={:.2}",
            g.leaf_ms,
            g.close_ms,
            8.0 * dev_layer,
            dev_layer + g.leaf_ms,
            8.0 * (dev_layer + g.leaf_ms)
        );
    }
}
