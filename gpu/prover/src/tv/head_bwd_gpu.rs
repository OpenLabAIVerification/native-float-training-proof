//! Stage B.3 `O_head_bwd` in the chained step (`--head-b3`, DEV): the
//! prover of `m1_bwd_chain::head_b3`. Oracle 11 holds the 8 arms' cells and
//! masks, 1 masked FT stack per leaf depth and the tie home; [`commit`] runs
//! right after `tv/bwd_stmt` (roots and `F` on the main transcript), [`prove`]
//! after the B.2 head tie (arms, LogUp, FT stacks and the C2' opening of
//! `{11, 12}` on the head chain forked there). Author: Deepak Buddha.

use std::cell::RefCell;
use std::ffi::{c_int, c_longlong, c_ulonglong, c_void};
use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{null, null_mut};
use std::sync::atomic::{compiler_fence, AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ark_ff::{One, Zero};
use rayon::prelude::*;

use crate::c2p_gpu::{open_head_bwd_lin, GpuCommitment, HeadBwdCommit, LinClaim as GLinClaim, LinTerm as GLinTerm};
use crate::gpu1to1::k2_ffi::{clear_error, zkml_1to1_k2_d2h, zkml_1to1_k2_h2d_by, zkml_1to1_k2_sync};
use crate::tv::b3_bzc_gpu::{
    bzc_scrub_failures, cast_expand_gpu, dlogits_gpu, eval_logup_leaves_gpu, hn0_pack_gpu, lu_mults_gpu, prove_bzc_gpu, BzcHostStatement, CastSrcDev,
    DlogitsDev, Hn0Src, LeafPlanDev, LuChalDev, LEAF_WORDS,
};
use crate::tv::deg5_zc_gpu::ZcDevOracle;
use crate::tv::rg_table_gpu::RG_NTAB;
use crate::tv::scale_a17_gpu::{scrub_failures as a17_scrub_failures, A17DevBuf};
use zkml_reduction::fasr_next::b1_k17::reference::{CastPlan, Elem, Row, Tile};
use zkml_reduction::fasr_next::b1_k17::{B1K17Layout, B1K17Proof, GridSrc, Limbs, CAST_STMT};
use zkml_reduction::fasr_next::block_rne_norm::prover as norm_pr;
use zkml_reduction::fasr_next::block_rne_norm::reference::{plan as norm_plan, NBlock, NElem, NRow, NormPlan};
use zkml_reduction::fasr_next::block_rne_norm::{BlockNormProof, NormAtom, NormCol, NormShape, NORM_STMT};
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::field::{canon, embed_i128, ChallengeField, B, P};
use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain};
use zkml_reduction::fasr_next::ft::masked::{ftm_degs, FtmGeom, FtmLayer, FTM_CHILDREN, FTM_LAM, FTM_XI};
use zkml_reduction::fasr_next::ft_stack::masked::{
    ftm_frames, verify_ft_stack_masked, FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof, FTM_ROOTS, FTM_ZETA,
};
use zkml_reduction::fasr_next::ft_stack::Public;
use zkml_reduction::fasr_next::msc::{eval_term, CellSource, LinClaim};
use zkml_reduction::fasr_next::nonneg_div::leaf::{Affine, Lookup, LuChal, Table, TableSpec, Term, TAG_RANGE24};
use zkml_reduction::fasr_next::nonneg_div::prover::DivWitness;
use zkml_reduction::fasr_next::nonneg_div::{DenomForm, DenomSrc, DivCol, NonnegDivProof, DIV_STMT};
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::skel::msc_prove::cell_in_block;
use zkml_reduction::transcript::Transcript;
use zkml_reduction::tv::b3_gemm_ver::B3GemmOut;
use zkml_reduction::tv::b3_head_tail::{HEAD_TAIL_TIES, head_tail_head_home};
use zkml_reduction::tv::b3_ce_denom::CE_DENOM_HEAD_HOME;
use zkml_reduction::tv::b3_hn2_bridge::{HN2_MASK_SPACE, Hn2Claims, Hn2Layout, Hn2Proof, verify_hn2};
use zkml_reduction::tv::b3_hn2_bridge::prover::PreparedHn2;
use zkml_reduction::tv::head_bwd_oracle::HeadSlot;
use zkml_reduction::tv::b3_wgrad_schedule::nano_wgrad_operands;
use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
use zkml_reduction::tv::deg5_zc::{AtomSpec, ZcLayout, ZcPlan};
use zkml_reduction::tv::head_bwd_oracle::prover::HeadWitness;
use zkml_reduction::tv::head_bwd_oracle::{
    eval_h6_grid_tie_value, verify_head_bwd, HeadArm, HeadH6GridTie, HeadShapes, OHeadBwdLayout, OHeadBwdProof,
    HEAD_H6_GRID_TIE_HOME, HEAD_PRF_CORE, HEAD_SLOT_BASE, HEAD_STMT, NANO_DLOGITS_SCALE, ORACLE_HEAD_BWD,
};
use zkml_reduction::tv::m1_bwd_chain::head_b3::{self as hb, HeadB3Wire, HeadStack, HEAD_B3_G_DL, HEAD_B3_SLOT_CELLS, HEAD_B3_TIE_HOME};
use zkml_reduction::tv::b3_trace::{HeadTrace, LegTrace};
use zkml_reduction::wipe::scrub_vec;

pub const NAME_HEAD_B3_GPU: &str = "b3 head GPU prover";
/// `ZKML_HEAD_B3=1`: the `--head-b3` switch of `zkml_prove_to_file`.
pub const HEAD_B3_VAR: &str = "ZKML_HEAD_B3";
/// `ZKML_HEAD_B3_SELFCHECK=1`: evaluate every opened claim on the host first.
pub const HEAD_B3_SELFCHECK_VAR: &str = "ZKML_HEAD_B3_SELFCHECK";
/// `ZKML_HEAD_B3_TAMPER=<kind>`: a forged section for the negative controls.
pub const HEAD_B3_TAMPER_VAR: &str = "ZKML_HEAD_B3_TAMPER";
/// The oracle-11 cells (the C2' data shape `(26, 6)`).
const HEAD_CELLS: usize = 1 << 26;
/// The pad `[2^26 - 2^17, 2^26)` stays 0: the slot ends below it.
const HEAD_PAD: usize = HEAD_CELLS - (1 << 17);
const _: () = assert!(HEAD_SLOT_BASE + HEAD_B3_SLOT_CELLS <= HEAD_PAD as u64);
/// Rows (`S`) and log2 vocabulary of the head.
const ROWS: usize = 256;
const VB: usize = 12;

fn err(m: impl std::fmt::Display) -> String {
    format!("{NAME_HEAD_B3_GPU}: {m}")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Plain words, volatile-zeroed over the whole capacity on drop.
struct Wiped<T: Copy>(Vec<T>);

impl<T: Copy> Drop for Wiped<T> {
    fn drop(&mut self) {
        scrub_vec(&mut self.0);
    }
}

/// Integer-only records: all-zero bytes are a value and nothing inside drops.
///
/// # Safety
/// The implementor holds integer fields only (no pointer, enum or niche).
unsafe trait Plain {}
unsafe impl Plain for u64 {}
unsafe impl Plain for B {}
unsafe impl Plain for Elem {}
unsafe impl Plain for Tile {}
unsafe impl Plain for Row {}
unsafe impl Plain for NRow {}
unsafe impl Plain for NElem {}
unsafe impl Plain for NBlock {}

const ZERO_CHUNK: usize = 4 << 20;

/// Volatile zero of `n` bytes at `p`: word stores, in parallel when large.
///
/// # Safety
/// `[p, p + n)` lies in 1 live allocation that the caller owns.
unsafe fn zero_raw(p: *mut u8, n: usize) {
    let run = |a: usize, len: usize| {
        let head = ((8 - a % 8) % 8).min(len);
        let words = (len - head) / 8;
        for i in 0..head {
            // SAFETY: inside the caller's allocation (as for every store here).
            unsafe { std::ptr::write_volatile((a + i) as *mut u8, 0) };
        }
        for i in 0..words {
            // SAFETY: 8-aligned by the head stores.
            unsafe { std::ptr::write_volatile((a + head + 8 * i) as *mut u64, 0) };
        }
        for i in head + 8 * words..len {
            // SAFETY: as above.
            unsafe { std::ptr::write_volatile((a + i) as *mut u8, 0) };
        }
    };
    let a = p as usize;
    if n >= 2 * ZERO_CHUNK {
        (0..n.div_ceil(ZERO_CHUNK)).into_par_iter().for_each(|c| run(a + c * ZERO_CHUNK, ZERO_CHUNK.min(n - c * ZERO_CHUNK)));
    } else {
        run(a, n);
    }
    compiler_fence(Ordering::SeqCst);
}

/// Volatile zero of the whole capacity of `v` (spare elements too).
fn scrub_plain<T: Plain>(v: &mut Vec<T>) {
    // SAFETY: the capacity of `v` is its own allocation; `T: Plain`.
    unsafe { zero_raw(v.as_mut_ptr() as *mut u8, v.capacity() * std::mem::size_of::<T>()) };
}

/// Secret host state that can zero itself in place.
trait Scrub {
    fn scrub(&mut self);
}

impl<T: Plain, const N: usize> Scrub for [T; N] {
    fn scrub(&mut self) {
        // SAFETY: the array is owned here; `T: Plain`.
        unsafe { zero_raw(self.as_mut_ptr() as *mut u8, std::mem::size_of_val(self)) };
    }
}

impl<T: Scrub> Scrub for Vec<T> {
    fn scrub(&mut self) {
        self.iter_mut().for_each(Scrub::scrub);
    }
}

impl Scrub for ZcMasks {
    fn scrub(&mut self) {
        self.blocks.iter_mut().for_each(scrub_vec);
        scrub_vec(&mut self.homes);
    }
}

impl Scrub for CastPlan {
    fn scrub(&mut self) {
        scrub_vec(&mut self.g);
        scrub_plain(&mut self.elems);
        scrub_plain(&mut self.tiles);
        scrub_plain(&mut self.rows);
    }
}

impl Scrub for NormPlan {
    fn scrub(&mut self) {
        scrub_plain(&mut self.rows);
        scrub_plain(&mut self.elems);
        scrub_plain(&mut self.blocks);
        // SAFETY: plain integer fields of `self`.
        unsafe {
            std::ptr::write_volatile(&mut self.e_max, 0);
            std::ptr::write_volatile(&mut self.any, 0);
        }
        compiler_fence(Ordering::SeqCst);
    }
}

impl Scrub for DivWitness {
    fn scrub(&mut self) {
        self.cols.iter_mut().for_each(|c| scrub_vec(&mut c.1));
    }
}

impl Scrub for HeadWitness {
    fn scrub(&mut self) {
        self.div.scrub();
        self.casts.iter_mut().flat_map(|c| c.cols.iter_mut()).for_each(|c| scrub_vec(&mut c.2));
        self.norms.iter_mut().flat_map(|n| n.cols.iter_mut()).for_each(|c| scrub_vec(&mut c.2));
    }
}

/// Owns a secret and scrubs it on drop: normal exit, `?` return or unwind.
struct Guard<T: Scrub>(T);

impl<T: Scrub> Deref for Guard<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Scrub> DerefMut for Guard<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Scrub> Drop for Guard<T> {
    fn drop(&mut self) {
        self.0.scrub();
    }
}

struct Inputs {
    e: Wiped<u64>,
    d: Wiped<u64>,
    x_final_frac: u32,
    b3: B3Head,
}

/// 1 `HN1` or `HN2` leg of the B3 trace: `n` (row-major), `e_in` and
/// `row_nz` per row, and the block exponents B3 chose.
struct NormIn {
    n: Wiped<i128>,
    e_in: Wiped<i64>,
    rnz: Wiped<i128>,
    e_blk: Wiped<i32>,
    blk_nz: Wiped<u8>,
}

/// The B3 head inputs of the step: the `H6` input and its per-tile grid,
/// `HN1`, `HN2`, and `F` of `HN0`.
struct B3Head {
    w6: Wiped<i128>,
    g6: Wiped<i32>,
    hn: [NormIn; 2],
    u_q14: Wiped<i64>,
    f: i32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Phases {
    witness: f64,
    masks: f64,
    range_mults: f64,
    upload: f64,
    tuple_mults: f64,
    commit: f64,
    wit: WitPhases,
    pad: f64,
}

/// The device witness by site; `synth` (the `HN1`, `HN2` plans) runs on a
/// host thread beside it.
#[derive(Clone, Copy, Debug, Default)]
struct WitPhases {
    div: f64,
    dlogits: f64,
    casts: f64,
    hn0: f64,
    synth: f64,
}

struct Committed {
    f: u32,
    lay: OHeadBwdLayout,
    stacks: Vec<HeadStack>,
    arms: Vec<BzcHostStatement>,
    roots: [[u8; 32]; 2],
    has_wgrad_homes: bool,
    has_bridge_homes: bool,
    has_hn1_masks: bool,
    has_head_tail_homes: bool,
    has_ce_denom_home: bool,
    has_ce_numerator_home: bool,
    hn2_claims: usize,
    commit: HeadBwdCommit<'static>,
    buf: A17DevBuf<u64>,
    dense: Option<HostCells>,
    ph: Phases,
    t_all: f64,
    /// The A17 and bzc scrub failure counts when the commit began.
    scrub0: (u64, u64),
}

thread_local! {
    static INPUTS: RefCell<Option<Inputs>> = const { RefCell::new(None) };
    static COMMITTED: RefCell<Option<Committed>> = const { RefCell::new(None) };
    static H6_HOME: RefCell<Option<Guard<[u64; 4]>>> = const { RefCell::new(None) };
}

static ON: AtomicBool = AtomicBool::new(false);
static SECTION: Mutex<Option<Vec<u8>>> = Mutex::new(None);
static FORGED: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Turn the head section on for this process's proofs.
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::SeqCst);
}

pub fn enabled() -> bool {
    ON.load(Ordering::SeqCst) || std::env::var(HEAD_B3_VAR).ok().as_deref() == Some("1")
}

/// Drop the staged inputs and the kept commitment (before a seed wipe).
pub fn clear_run() {
    INPUTS.with(|c| *c.borrow_mut() = None);
    COMMITTED.with(|c| *c.borrow_mut() = None);
    H6_HOME.with(|c| *c.borrow_mut() = None);
}

/// Stages the 4-word shared mask home for the `H6` `CastGrid` tie on oracle 11.
pub fn stage_h6_grid_home(home: [u64; 4]) -> Result<(), String> {
    if home.iter().any(|&w| w >= P) {
        return Err(err("H6 CastGrid tie home words not canonical"));
    }
    H6_HOME.with(|c| *c.borrow_mut() = Some(Guard(home)));
    Ok(())
}

/// The `.b3h` bytes of the last proof (taken once).
pub fn take_section() -> Option<Vec<u8>> {
    lock(&SECTION).take()
}

/// Error prefix of a B3 head trace off the step or off the head map.
pub const NAME_HEAD_B3_TRACE: &str = "b3 head trace: off the step's head inputs";

fn norm_in(t: &zkml_reduction::tv::b3_trace::NormTrace) -> Result<NormIn, String> {
    let [LegTrace { n, e_in, row_nz, block_meta: false, .. }] = &t.legs[..] else {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: {} is not 1 leg per row", t.site)));
    };
    Ok(NormIn {
        n: Wiped(n.to_vec()),
        e_in: Wiped(e_in.iter().map(|&x| i64::from(x)).collect()),
        rnz: Wiped(row_nz.iter().map(|&x| i128::from(x)).collect()),
        e_blk: Wiped(t.e_blk.to_vec()),
        blk_nz: Wiped(t.blk_nz.to_vec()),
    })
}

/// The B3 head inputs of `tr`: `H2`, `H3` on `HEAD_B3_G_DL` and `H4` on the
/// `HN0` grid, else refused (the head map fixes those grids).
fn b3_head(tr: &HeadTrace) -> Result<B3Head, String> {
    let f = u32::try_from(tr.hn0.f).map_err(|_| err(format!("{NAME_HEAD_B3_TRACE}: F {}", tr.hn0.f)))?;
    let s = HeadShapes::nano(f)?;
    if tr.casts.len() != 4 {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: {} casts", tr.casts.len())));
    }
    let fixed = [HEAD_B3_G_DL, HEAD_B3_G_DL, s.h4_grid()];
    for (c, &g) in tr.casts.iter().zip(&fixed) {
        if c.grid.iter().any(|&x| i64::from(x) != g) {
            return Err(err(format!("{NAME_HEAD_B3_TRACE}: {} grid off its fixed 2^{g}", c.site)));
        }
    }
    let c6 = &tr.casts[3];
    let k6 = s.casts[3].k();
    if c6.site != "H6" || c6.w.len() != 1 << k6 || c6.grid.len() != 1 << s.casts[3].kb() {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: H6 of {} inputs and {} tiles", c6.w.len(), c6.grid.len())));
    }
    let bk_mask = (1usize << s.casts[3].bk) - 1;
    if c6.grid.iter().enumerate().any(|(i, &g)| g != c6.grid[i & bk_mask]) {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: H6 grid varies across rows within a block")));
    }
    Ok(B3Head {
        w6: Wiped(c6.w.iter().map(|&x| i128::from(x)).collect()),
        g6: Wiped(c6.grid.to_vec()),
        hn: [norm_in(&tr.hn1)?, norm_in(&tr.hn2)?],
        u_q14: Wiped(tr.vjp.u.to_vec()),
        f: tr.hn0.f,
    })
}

/// Computes the committed `HeadH6GridTie` from `tr` at Fiat-Shamir `(r_h6, kappa)`.
pub fn prove_h6_grid_tie_from_trace(
    tr: &HeadTrace,
    lay: &OHeadBwdLayout,
    r_h6: &[E],
    kappa: E,
    home_words: &[u64; 4],
) -> Result<HeadH6GridTie, String> {
    let b3 = b3_head(tr)?;
    if home_words.iter().any(|&w| w >= P) {
        return Err(err("H6 CastGrid tie home words not canonical"));
    }
    let GridSrc::Atom(atom, off) = lay.casts[3].grid else {
        return Err(err("H6 CastGrid must be a committed atom"));
    };
    if atom.log_size as usize != lay.casts[3].shape.kb() || b3.g6.0.len() != 1usize << atom.log_size {
        return Err(err(format!("H6 CastGrid len {} off 2^{}", b3.g6.0.len(), atom.log_size)));
    }
    let grid_b = Wiped(
        b3.g6
            .0
            .iter()
            .map(|&g| embed_i128(i128::from(g) - i128::from(off)))
            .collect::<Vec<B>>(),
    );
    let home_b = Guard((*home_words).map(B::from));
    let value = eval_h6_grid_tie_value(&grid_b.0, r_h6, kappa, &home_b)?;
    Ok(HeadH6GridTie {
        r_h6: r_h6.to_vec(),
        kappa,
        value,
        head_home_cell: HEAD_H6_GRID_TIE_HOME,
    })
}

/// The CE numerators `e` (`256 x 4096`) and row sums of the chained witness,
/// and the B3 head trace of the same step; refuses a trace whose `H1`
/// numerators or row sums differ from `e`, `d` on a kept row.
pub fn stage_inputs(e: &[B], d: &[B], x_final_frac: u32, tr: &HeadTrace) -> Result<(), String> {
    *lock(&SECTION) = None;
    lock(&FORGED).clear();
    COMMITTED.with(|c| *c.borrow_mut() = None);
    INPUTS.with(|c| *c.borrow_mut() = None);
    let e = Wiped(e.iter().map(|&x| canon(x)).collect());
    let d = Wiped(d.iter().map(|&x| canon(x)).collect());
    let kept = (ROWS - 1) << VB;
    if tr.div.e.len() != e.0.len() || tr.div.d.len() != d.0.len() || e.0.len() != ROWS << VB {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: H1 of {} cells, the step has {}", tr.div.e.len(), e.0.len())));
    }
    if tr.div.e[..kept] != e.0[..kept] || tr.div.d[..ROWS - 1] != d.0[..ROWS - 1] {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: H1 e or D differ from the step's CE")));
    }
    let b3 = b3_head(tr)?;
    INPUTS.with(|c| *c.borrow_mut() = Some(Inputs { e, d, x_final_frac, b3 }));
    Ok(())
}

fn centered(w: u64) -> i128 {
    if w > P / 2 {
        -i128::from(P - w)
    } else {
        i128::from(w)
    }
}

/// Host cells `[base, base + w.len())` of oracle 11.
struct Img<'a> {
    w: &'a mut [u64],
    base: u64,
}

impl Img<'_> {
    fn span(&mut self, at: u64, n: usize) -> Result<&mut [u64], String> {
        let i = at.checked_sub(self.base).and_then(|i| usize::try_from(i).ok()).filter(|&i| i.checked_add(n).is_some_and(|e| e <= self.w.len()));
        let i = i.ok_or_else(|| err(format!("cells [{at}, +{n}) off the host cells at {}", self.base)))?;
        Ok(&mut self.w[i..i + n])
    }

    /// `v` into `[at, + len)`; joined inputs rewrite a cell only with itself.
    fn put(&mut self, at: u64, v: &[B]) -> Result<(), String> {
        for (i, (c, x)) in self.span(at, v.len())?.iter_mut().zip(v).enumerate() {
            let w = canon(*x);
            if *c != 0 && *c != w {
                return Err(err(format!("cell {} (region {at}) rewritten with another value", at + i as u64)));
            }
            *c = w;
        }
        Ok(())
    }

    fn put_word(&mut self, at: u64, w: u64) -> Result<(), String> {
        self.put(at, &[B::from(w % P)])
    }
}

fn put_masks(img: &mut Img<'_>, lay: &ZcLayout, m: &ZcMasks) -> Result<(), String> {
    for (b, &at) in m.blocks.iter().zip(&lay.blocks) {
        img.put(at, b)?;
    }
    for (h, &at) in m.homes.iter().zip(&lay.homes) {
        img.put(at, &h[..])?;
    }
    Ok(())
}

/// The cells the self-check reads, kept on the host: the mask slot and the
/// `HN0` mirror; a read elsewhere sets `miss`.
struct HostCells {
    slot: Wiped<u64>,
    n0_at: u64,
    n0: Wiped<u64>,
    miss: AtomicBool,
}

impl CellSource for HostCells {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        if oracle != ORACLE_HEAD_BWD {
            return B::zero();
        }
        let at = |base: u64, w: &[u64]| idx.checked_sub(base).and_then(|i| w.get(usize::try_from(i).ok()?).copied());
        match at(HEAD_SLOT_BASE, &self.slot.0).or_else(|| at(self.n0_at, &self.n0.0)) {
            Some(w) => B::from(w),
            None => {
                self.miss.store(true, Ordering::Relaxed);
                B::zero()
            }
        }
    }
}

/// 1 arm's masks from the attempt seed (space = the arm's PRF id).
fn arm_masks(seed: &crate::c2p_gpu::GpuSeed, plan: &ZcPlan, nf: usize, space: u32) -> Result<Guard<ZcMasks>, String> {
    let mut n = 0usize;
    ZcMasks::from_fn(plan, nf, || {
        n += 1;
        B::zero()
    })?;
    let w = Wiped(seed.msc_masks_in(space, 0, 0, n).map_err(|e| err(format!("arm masks {space}: {e:?}")))?);
    if w.0.len() != n {
        return Err(err(format!("arm masks {space}: {} words, want {n}", w.0.len())));
    }
    let mut i = 0usize;
    ZcMasks::from_fn(plan, nf, || {
        let x = B::from(w.0[i] % P);
        i += 1;
        x
    })
    .map(Guard)
}

fn ft_degs(k: usize, depth: usize) -> Result<Vec<usize>, String> {
    let mut degs = ftm_degs(k);
    degs.extend(ftm_degs(k));
    (0..depth).for_each(|j| degs.extend(ftm_degs(k + j)));
    if degs.len() as u64 != ftm_frames(k, depth) {
        return Err(err("R-B frame count"));
    }
    Ok(degs)
}

fn ft_mask_words(s: &HeadStack) -> Result<usize, String> {
    let degs = ft_degs(s.k(), s.depth)?;
    Ok(degs.iter().map(|d| 3 * (d + 1)).sum::<usize>() + 3 * (4 + 4 * s.depth) + 6 * s.n_trees() + 6)
}

/// The R-B, R-F and R-C cells of 1 stack; adds its `c_u` into `csum`.
fn fill_ft(img: &mut Img<'_>, s: &HeadStack, words: &[u64], csum: &mut [B; 3]) -> Result<(), String> {
    let (g, k, depth, t) = (&s.geom, s.k(), s.depth, s.n_trees());
    let mut it = words.iter();
    let mut next = || it.next().copied().ok_or_else(|| err("FT mask words short"));
    for (f, &d) in ft_degs(k, depth)?.iter().enumerate() {
        let at = g.round_cell(f as u64);
        for e in 0..=d {
            for c in 0..3 {
                img.put_word(at + cell_in_block(d, e, c)? as u64, next()?)?;
            }
        }
    }
    for lv in 0..(2 + depth) as u64 {
        for h in 0..if lv < 2 { 2 } else { 4 } {
            for c in 0..3 {
                img.put_word(g.group_cell(lv, h) + c, next()?)?;
            }
        }
    }
    for u in 0..t as u64 {
        for w in 0..2 {
            for c in 0..3u64 {
                let x = next()? % P;
                if w == 0 {
                    csum[c as usize] += B::from(x);
                }
                img.put_word(g.rc_cell(k, u, w, c), x)?;
            }
        }
    }
    for lv in 0..2 {
        for c in 0..3 {
            img.put_word(g.rc_group_cell(k, lv) + c, next()?)?;
        }
    }
    Ok(())
}

/// The plan of 1 traced `HN1` or `HN2` leg; refuses a block exponent or
/// flag off the one B3 chose.
fn trace_norm(shape: NormShape, x: &NormIn, site: &str) -> Result<NormPlan, String> {
    let plan = norm_plan(shape, &x.n.0, &x.e_in.0, &x.rnz.0, &vec![None; 1 << shape.nb])?;
    let same = plan.blocks.len() == x.e_blk.0.len()
        && plan.blocks.iter().zip(&x.e_blk.0).zip(&x.blk_nz.0).all(|((b, &e), &z)| b.blk_nz == i128::from(z) && (z == 0 || b.e_blk == i128::from(e)));
    if !same {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: {site} block exponents off the B3 trace")));
    }
    Ok(plan)
}

// ---- The device witness, the Range24 counts and the pad check

const MEMCPY_D2D: c_int = 3;
/// Range24 lookup rows per leaf batch (`48` B per leaf: 384 MiB).
const RANGE_BATCH: usize = 1 << 23;
/// Keys per lookup run of the counting kernel.
const ACC_N: usize = 1 << 19;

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
    fn zkml_tv_rg_accum_mult_dev(
        d_idx: *const u32,
        istride: u64,
        n_look: u32,
        n: c_longlong,
        d_mult: *mut c_ulonglong,
        d_n_none: *mut c_ulonglong,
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

/// Stream 0 drained after a launch or copy that returned `rc`.
fn sync0(site: &str, rc: c_int) -> Result<(), String> {
    // SAFETY: a stream-0 sync takes no pointers.
    let s = unsafe { zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 || s != 0 {
        let _ = clear_error();
        return Err(err(format!("{site}: rc {rc}, sync {s}")));
    }
    Ok(())
}

/// A public counter word, zeroed.
fn counter() -> Result<A17DevBuf<u64>, String> {
    let mut c = A17DevBuf::<u64>::alloc(1, false)?;
    c.memset_prefix(1, 0)?;
    Ok(c)
}

fn why_word() -> Result<A17DevBuf<u32>, String> {
    let mut w = A17DevBuf::<u32>::alloc(1, false)?;
    w.memset_prefix(1, 0)?;
    Ok(w)
}

/// Cell 0 of `a`: on oracle 11, below the mask slot, of `2^log` cells if set.
fn cells_at(a: &AtomSpec, log: Option<u32>, what: &str) -> Result<usize, String> {
    let end = 1u64.checked_shl(a.log_size).and_then(|n| a.offset.checked_add(n));
    if a.oracle != ORACLE_HEAD_BWD || log.is_some_and(|l| l != a.log_size) || end.is_none_or(|e| e > HEAD_SLOT_BASE) {
        return Err(err(format!("{what} at {a:?}")));
    }
    Ok(a.offset as usize)
}

/// `v` into the cells `[at, + len)` of `buf` (synced).
fn upload_at(buf: &mut A17DevBuf<u64>, at: usize, v: &[u64], what: &str) -> Result<(), String> {
    if at.checked_add(v.len()).is_none_or(|e| e > buf.len()) {
        return Err(err(format!("{what}: cells [{at}, +{}) off oracle 11", v.len())));
    }
    if v.is_empty() {
        return Ok(());
    }
    // SAFETY: `[at, at + len)` lies in `buf` (checked); `v` is live host data.
    let rc = unsafe { zkml_1to1_k2_h2d_by(buf.as_mut_ptr().add(at) as *mut c_void, v.as_ptr() as *const c_void, size_of_val(v), null_mut(), 0) };
    sync0(what, rc)
}

/// `n` words from `src` to `dst` on the device (synced).
///
/// # Safety
/// `[src, + n)` and `[dst, + n)` lie in live device buffers and do not overlap.
unsafe fn copy_d2d(dst: *mut u64, src: *const u64, n: usize, site: &str) -> Result<(), String> {
    // SAFETY: the caller's contract.
    let rc = unsafe { cudaMemcpyAsync(dst as *mut c_void, src as *const c_void, 8 * n, MEMCPY_D2D, null_mut()) };
    sync0(site, rc)
}

/// The canonical word of `v` (`|v| < p`).
fn word(v: i128) -> u64 {
    v.rem_euclid(i128::from(P)) as u64
}

/// 1 cast site from the `2^k` canonical words at `w` on the per-tile grid
/// `g`: the pack kernel into secret scratch, then every committed column
/// into `buf`. `wgrad` reads `w` as the transpose (`k` rows of `2^rbits`).
///
/// # Safety
/// `w` points at `2^k` words of a live device buffer that the expand leaves
/// unwritten.
unsafe fn cast_dev(buf: &mut A17DevBuf<u64>, lay: &B1K17Layout, w: *const u64, g: &[i32], wgrad: bool) -> Result<(), String> {
    let s = lay.shape;
    let two = s.limbs == Limbs::Two;
    let (n_e, n_t, n_g) = (1usize << s.k(), 1usize << s.kb(), 1usize << s.rbits);
    let (nel, ntc) = if two { (6, 18) } else { (4, 16) };
    if g.len() != n_t {
        return Err(err(format!("cast grid of {} tiles for {n_t}", g.len())));
    }
    let mut grid = A17DevBuf::<i32>::alloc(n_t, false)?;
    grid.upload_prefix(g)?;
    let mut ec = A17DevBuf::<u64>::alloc(nel * n_e, true)?;
    let mut tc = A17DevBuf::<u64>::alloc(ntc * n_t, true)?;
    let mut gc = A17DevBuf::<u64>::alloc(2 * n_g, true)?;
    let (mut bad, mut why) = (counter()?, why_word()?);
    let shape = CastShapeC {
        rows: 1i64 << s.rbits,
        k: 1i64 << (s.n_c + s.bk),
        tile: 1i32 << s.n_c,
        wgrad: i32::from(wgrad),
        group_rows: 1,
        b_bits: if two { 48 } else { 24 },
    };
    // SAFETY: `w` by the caller; scratch at strides n_e, n_t, n_g; grid n_t.
    let rc = unsafe {
        zkml_tv_b3_cast_k17_pack_dev(
            w,
            grid.as_ptr(),
            ec.as_mut_ptr(),
            n_e as u64,
            tc.as_mut_ptr(),
            n_t as u64,
            gc.as_mut_ptr(),
            n_g as u64,
            null_mut(),
            null_mut(),
            bad.as_mut_ptr(),
            why.as_mut_ptr(),
            shape,
            0,
            null_mut(),
        )
    };
    sync0("cast pack", rc)?;
    let nb = bad.read_one(0)?;
    if nb != 0 {
        return Err(err(format!("cast pack refused {nb} cells (why {:#x})", why.read_one(0)?)));
    }
    cast_expand_gpu(lay, &CastSrcDev { elem: &ec, tile: &tc, row: &gc, estride: n_e, tstride: n_t, gstride: n_g }, buf)
}

/// The grid atom of 1 cast, if it has one: `g - off` per atom cell; refuses
/// a per-tile grid `g` that the cast's grid source cannot hold.
fn grid_cells(buf: &mut A17DevBuf<u64>, c: &B1K17Layout, g: &[i32]) -> Result<(), String> {
    let kb = c.shape.kb();
    if g.len() != 1 << kb {
        return Err(err(format!("cast grid of {} tiles for 2^{kb}", g.len())));
    }
    match c.grid {
        GridSrc::Const(x) if g.iter().all(|&t| i64::from(t) == x) => Ok(()),
        GridSrc::Const(x) => Err(err(format!("cast grid fixed at {x}, the trace grid differs"))),
        GridSrc::Atom(a, off) => {
            let per = kb.checked_sub(a.log_size as usize).ok_or_else(|| err("cast grid atom above its tiles"))?;
            if g.chunks(1 << per).any(|c| c.iter().any(|&t| t != c[0])) {
                return Err(err(format!("cast grid varies inside 1 of 2^{} atom cells", a.log_size)));
            }
            let v: Vec<u64> = g.iter().step_by(1 << per).map(|&t| word(i128::from(t) - i128::from(off))).collect();
            upload_at(buf, cells_at(&a, None, "cast grid")?, &v, "cast grid")
        }
    }
}

/// `H1`: `p`, `D`, `D^-1` and the 4 limb columns from `e`; refuses unless
/// every row of `e` sums to the staged `D`.
fn div_dev(buf: &mut A17DevBuf<u64>, lay: &OHeadBwdLayout, e: &[u64], d: &[u64]) -> Result<(), String> {
    let dl = &lay.div;
    let s = dl.shape;
    if s.form != DenomForm::Private || dl.e != lay.inputs.ce_e || dl.p != lay.inputs.ce_p {
        return Err(err("H1 is not the private-D division of ce_e into ce_p"));
    }
    let (n, nr) = (1usize << s.k, 1usize << s.row_bits);
    let nc = n >> s.row_bits;
    if e.len() != n || d.len() != nr {
        return Err(err(format!("H1 inputs e {} D {}", e.len(), d.len())));
    }
    let k = s.k as u32;
    let (e_at, p_at) = (cells_at(&dl.e, Some(k), "ce_e")?, cells_at(&dl.p, Some(k), "ce_p")?);
    let DenomSrc::Atom(da) = &dl.d else {
        return Err(err("H1 D is not an atom"));
    };
    let d_at = cells_at(da, Some(s.row_bits), "ce_d")?;
    let col = |c: DivCol, lg: u32| dl.col_spec(c).ok_or_else(|| err(format!("H1 column {c:?} absent"))).and_then(|a| cells_at(&a, Some(lg), "H1 column"));
    let cols = [col(DivCol::RLo, k)?, col(DivCol::RHi, k)?, col(DivCol::SLo, k)?, col(DivCol::POne, k)?];
    let inv_at = col(DivCol::DInv, s.row_bits)?;
    let d_bits = 23 + s.d_top as i32;
    let off = d.par_iter().enumerate().any(|(r, &dr)| e[r * nc..][..nc].iter().map(|&x| u128::from(x)).sum::<u128>() != u128::from(dr));
    if off || d_bits > 32 {
        return Err(err(format!("H1: a row of e off its staged D, or d_bits {d_bits}")));
    }
    upload_at(buf, e_at, e, "ce_e")?;
    let mut scr = A17DevBuf::<u64>::alloc(4 * n, true)?;
    let (mut bad, mut why) = (counter()?, why_word()?);
    let shape = DivShapeC { rows: nr as i64, cols: nc as i64, priv_den: 1, e_bits: 32, d_bits, d_top: s.d_top as i32 };
    let base = buf.as_mut_ptr();
    // SAFETY: e, p (n), D, D^-1 (nr) in `buf` (checked); scratch 4 x n words.
    let rc = unsafe {
        zkml_tv_b3_div24_pack_dev(
            base.add(e_at),
            base.add(p_at),
            scr.as_mut_ptr(),
            n as u64,
            base.add(d_at),
            base.add(inv_at),
            bad.as_mut_ptr(),
            why.as_mut_ptr(),
            shape,
            0,
            null_mut(),
        )
    };
    sync0("H1 pack", rc)?;
    let nb = bad.read_one(0)?;
    if nb != 0 {
        return Err(err(format!("H1 pack refused {nb} rows (why {:#x})", why.read_one(0)?)));
    }
    for (j, &at) in cols.iter().enumerate() {
        // SAFETY: column j of the scratch and the cells at `at` hold n words.
        unsafe { copy_d2d(buf.as_mut_ptr().add(at), scr.as_ptr().add(j * n), n, "H1 column")? };
    }
    Ok(())
}

/// `dlogits[s, v] = mant (ce_p[s, v] - [v = target[s]] 2^24)` (secret).
fn dlogits_dev(buf: &A17DevBuf<u64>, p_at: usize, targets: &[u32]) -> Result<A17DevBuf<u64>, String> {
    if targets.len() != ROWS {
        return Err(err(format!("{} targets for {ROWS} rows", targets.len())));
    }
    let tg: Vec<i32> = targets.iter().map(|&t| if (t as usize) < 1 << VB { t as i32 } else { -1 }).collect();
    let mut td = A17DevBuf::<i32>::alloc(ROWS, false)?;
    td.upload_prefix(&tg)?;
    let mut em = A17DevBuf::<u8>::alloc(ROWS, false)?;
    em.memset_prefix(ROWS, 1)?;
    let mut dl = A17DevBuf::<u64>::alloc(ROWS << VB, true)?;
    let a = DlogitsDev { ce_p: buf, ce_p_at: p_at, targets: &td, em: &em, mant: NANO_DLOGITS_SCALE as u64, rows: ROWS as u32, vbits: VB as u32 };
    let bad = dlogits_gpu(&a, &mut dl, 0)?;
    if bad != 0 {
        return Err(err(format!("{bad} ce_p cells above 2^24")));
    }
    Ok(dl)
}

/// `HN1`, `HN2` from the traced legs.
fn trace_cols(lay: &OHeadBwdLayout, hn: &[NormIn; 2]) -> Result<Vec<(AtomSpec, Wiped<u64>)>, String> {
    let s = lay.map.shapes;
    let mut out = Vec::new();
    for ((l, &shape), (x, site)) in lay.norms[..2].iter().zip(&s.norms[..2]).zip(hn.iter().zip(["HN1", "HN2"])) {
        let plan = Guard(trace_norm(shape, x, site)?);
        let w = norm_pr::witness(l, &plan)?;
        drop(plan);
        for (_, a, mut v) in w.cols {
            out.push((a, Wiped(v.iter().map(|&x| canon(x)).collect())));
            scrub_vec(&mut v);
        }
    }
    Ok(out)
}

/// `H1`, `dlogits`, `H2`, `H3`, `HN0`, `H4`, `H6` on the device; returns
/// the `HN0` mirror words.
#[allow(clippy::too_many_arguments)]
fn device_sites(
    buf: &mut A17DevBuf<u64>,
    lay: &OHeadBwdLayout,
    e: &[u64],
    d: &[u64],
    normed: &[B],
    f: u32,
    targets: &[u32],
    tie_mirror: bool,
    w6: &[i128],
    g6: &[i32],
    wp: &mut WitPhases,
) -> Result<Wiped<u64>, String> {
    let s = lay.map.shapes;
    let t = Instant::now();
    div_dev(buf, lay, e, d)?;
    wp.div = ms(t);

    let t = Instant::now();
    let p_at = cells_at(&lay.div.p, Some(lay.div.shape.k as u32), "ce_p")?;
    let dl = dlogits_dev(buf, p_at, targets)?;
    wp.dlogits = ms(t);

    let t = Instant::now();
    let fixed = |i: usize, g: i64| -> Result<Vec<i32>, String> {
        Ok(vec![i32::try_from(g).map_err(|_| err(format!("cast grid {g}")))?; 1 << s.casts[i].kb()])
    };
    let grids = [fixed(0, HEAD_B3_G_DL)?, fixed(1, HEAD_B3_G_DL)?, fixed(2, s.h4_grid())?, g6.to_vec()];
    for (c, g) in lay.casts.iter().zip(&grids) {
        grid_cells(buf, c, g)?;
    }
    if lay.casts[..2].iter().any(|c| c.w != lay.div.p) {
        return Err(err("an H2 or H3 input does not read the ce_p cells"));
    }
    // SAFETY: `dl` holds the 2^20 dlogits words, apart from `buf`.
    unsafe {
        cast_dev(buf, &lay.casts[0], dl.as_ptr(), &grids[0], false)?;
        cast_dev(buf, &lay.casts[1], dl.as_ptr(), &grids[1], true)?;
    }
    drop(dl);
    let mut t_cast = ms(t);

    // HN0: the O6 mirror `2^F normed^T`.
    let t = Instant::now();
    let h0 = &lay.norms[2];
    let sc = B::from(1u64 << f);
    let mut n0 = Wiped(vec![0u64; 1 << 16]);
    n0.0.par_iter_mut().enumerate().for_each(|(x, w)| *w = canon(normed[((x & 255) << 8) | (x >> 8)] * sc));
    if n0.0.iter().any(|&w| centered(w).unsigned_abs() >= 1u128 << 61) {
        return Err(err(format!("normed_final 2^{f} N off |m| < 2^61")));
    }
    if tie_mirror {
        n0.0[0] = canon(B::from(n0.0[0]) + B::one());
        eprintln!("[B3H] NEGATIVE CONTROL tie_mirror: HN0 mirror cell 0 is 2^F N + 1; only the O6 tie can refuse it");
    }
    upload_at(buf, cells_at(&h0.n, Some(16), "HN0 mirror")?, &n0.0, "HN0 mirror")?;
    let mut n0d = A17DevBuf::<u64>::alloc(n0.0.len(), true)?;
    n0d.upload_prefix(&n0.0)?;
    let bad = hn0_pack_gpu(h0, &Hn0Src { n: &n0d, at: 0, rbits: 8, in_i64: false, transpose: false }, buf)?;
    drop(n0d);
    if bad != 0 {
        return Err(err(format!("HN0 pack refused {bad} cells")));
    }
    wp.hn0 = ms(t);

    let t = Instant::now();
    let q = h0.atoms()?.into_iter().find(|a| a.0 == NormAtom::Col(NormCol::Q)).map(|a| a.1).ok_or_else(|| err("HN0 has no Q"))?;
    let c4 = &lay.casts[2];
    if c4.w != q || !c4.w_read.is_identity() {
        return Err(err("the H4 input is not the HN0 Q cells"));
    }
    let q_ptr = buf.as_ptr().wrapping_add(cells_at(&q, Some(c4.shape.k() as u32), "HN0 Q")?);
    // SAFETY: the 2^16 Q cells of `buf` are no H4 column.
    unsafe { cast_dev(buf, c4, q_ptr, &grids[2], false)? };

    let c6 = &lay.casts[3];
    let k6 = c6.shape.k();
    if w6.len() != 1 << k6 {
        return Err(err(format!("{} H6 inputs for 2^{k6}", w6.len())));
    }
    let mut w6d = A17DevBuf::<u64>::alloc(w6.len(), true)?;
    w6d.upload_prefix(&Wiped(w6.iter().map(|&v| word(v)).collect()).0)?;
    // SAFETY: `w6d` holds the 2^k6 H6 inputs, apart from `buf`.
    unsafe { cast_dev(buf, c6, w6d.as_ptr(), &grids[3], false)? };
    drop(w6d);
    let r6 = &c6.w_read;
    let mut wa = Wiped(vec![0u64; w6.len()]);
    for (x, &w) in w6.iter().enumerate() {
        let dw = w - r6.add_at(x as u64);
        if r6.scale == 0 || dw % r6.scale != 0 {
            return Err(err(format!("H6 input {x} minus its addend is no multiple of {}", r6.scale)));
        }
        wa.0[r6.cell(k6, x)] = word(dw / r6.scale);
    }
    upload_at(buf, cells_at(&c6.w, Some(k6 as u32), "H6 mirror")?, &wa.0, "H6 mirror")?;
    t_cast += ms(t);
    wp.casts = t_cast;
    Ok(n0)
}

/// The witness cells of oracle 11: the device sites, and `HN1`, `HN2`
/// (the traced legs) on a host thread beside them.
#[allow(clippy::too_many_arguments)]
fn witness_dev(
    buf: &mut A17DevBuf<u64>,
    lay: &OHeadBwdLayout,
    e: &[u64],
    d: &[u64],
    normed: &[B],
    f: u32,
    targets: &[u32],
    tie_mirror: bool,
    b3: &B3Head,
) -> Result<(WitPhases, Wiped<u64>), String> {
    if lay.casts.len() != 4 || lay.norms.len() != 3 {
        return Err(err(format!("{} casts and {} norms", lay.casts.len(), lay.norms.len())));
    }
    let mut wp = WitPhases::default();
    std::thread::scope(|sc| {
        let synth = sc.spawn(move || {
            let t = Instant::now();
            trace_cols(lay, &b3.hn).map(|c| (c, ms(t)))
        });
        let dev = device_sites(buf, lay, e, d, normed, f, targets, tie_mirror, &b3.w6.0, &b3.g6.0, &mut wp);
        let syn = synth.join().map_err(|_| err("the HN1, HN2 host thread panicked"))?;
        let n0 = dev?;
        let (cols, t_syn) = syn?;
        wp.synth = t_syn;
        for (a, v) in &cols {
            upload_at(buf, cells_at(a, None, "HN1, HN2 column")?, &v.0, "HN1, HN2 column")?;
        }
        Ok((wp, n0))
    })
}

/// A 1-part Range24 lookup with its form negated: under zero challenges the
/// leaf `q` is then the key itself.
fn neg_lookup(l: &Lookup) -> Result<Lookup, String> {
    let base = |e: &E| e.coords()[1..].iter().all(|c| c.is_zero());
    let neg = |v: &Arc<Vec<E>>| v.iter().all(base).then(|| Arc::new(v.iter().map(|x| -*x).collect::<Vec<E>>()));
    let [a] = &l.parts[..] else {
        return Err(err(format!("range lookup {} of {} parts", l.name, l.parts.len())));
    };
    let mut terms = Vec::with_capacity(a.terms.len());
    for t in &a.terms {
        terms.push(match t {
            Term::Atom(s, c) if base(c) => Some(Term::Atom(*s, -*c)),
            Term::Public { top, vals } => neg(vals).map(|vals| Term::Public { top: *top, vals }),
            Term::Scaled { col, top, coefs } => neg(coefs).map(|coefs| Term::Scaled { col: *col, top: *top, coefs }),
            Term::Atom(..) => None,
        });
    }
    let terms = terms.into_iter().collect::<Option<Vec<_>>>().filter(|_| base(&a.c));
    let terms = terms.ok_or_else(|| err(format!("range lookup {} off the base field", l.name)))?;
    Ok(Lookup { name: l.name, k: l.k, tag: l.tag, parts: vec![Affine { c: -a.c, terms }] })
}

/// Counts of u32 keys below `2^25` (secret); others count in `none`.
struct KeyHist {
    tab: A17DevBuf<u64>,
    none: A17DevBuf<u64>,
}

impl KeyHist {
    fn new() -> Result<Self, String> {
        let mut tab = A17DevBuf::<u64>::alloc(RG_NTAB, true)?;
        tab.memset_prefix(RG_NTAB, 0)?;
        Ok(KeyHist { tab, none: counter()? })
    }

    /// Counts the `n` keys at `key`.
    ///
    /// # Safety
    /// `[key, + n)` lies in a live device buffer apart from the counts.
    unsafe fn add_raw(&mut self, key: *const u32, n: usize) -> Result<(), String> {
        let (full, tail) = (n / ACC_N, n % ACC_N);
        if full > 1024 {
            return Err(err(format!("{n} keys in 1 count")));
        }
        let mut run = |at: usize, n_look: usize, len: usize| {
            // SAFETY: `n_look` runs of `len` keys at stride ACC_N from `at`.
            let rc = unsafe {
                zkml_tv_rg_accum_mult_dev(
                    key.add(at),
                    ACC_N as u64,
                    n_look as u32,
                    len as c_longlong,
                    self.tab.as_mut_ptr() as *mut c_ulonglong,
                    self.none.as_mut_ptr() as *mut c_ulonglong,
                    null_mut(),
                )
            };
            sync0("Range24 count", rc)
        };
        if full > 0 {
            run(0, full, ACC_N)?;
        }
        if tail > 0 {
            run(full * ACC_N, 1, tail)?;
        }
        Ok(())
    }

    fn add(&mut self, keys: &A17DevBuf<u32>, n: usize) -> Result<(), String> {
        if n > keys.len() {
            return Err(err(format!("{n} keys in a buffer of {}", keys.len())));
        }
        // SAFETY: `n` keys of `keys`, a buffer apart from the counts.
        unsafe { self.add_raw(keys.as_ptr(), n) }
    }

    /// The count of key 0 (a public sum of the counts).
    fn zeros(&self) -> Result<u64, String> {
        let mut w = A17DevBuf::<u64>::alloc(1, false)?;
        // SAFETY: word 0 of 2 live buffers.
        unsafe { copy_d2d(w.as_mut_ptr(), self.tab.as_ptr(), 1, "key count")? };
        w.read_one(0)
    }

    fn none(&self) -> Result<u64, String> {
        self.none.read_one(0)
    }
}

/// The u32 at byte `off` of each of `n` leaves into `dst`.
fn leaf_plane(dst: &mut A17DevBuf<u32>, leaves: &A17DevBuf<u64>, off: usize, n: usize) -> Result<(), String> {
    if n > dst.len() || n.checked_mul(LEAF_WORDS).is_none_or(|w| w > leaves.len()) || off + 4 > 8 * LEAF_WORDS {
        return Err(err(format!("leaf plane of {n} at byte {off}")));
    }
    let mut at = 0;
    while at < n {
        let h = (n - at).min(RANGE_BATCH);
        // SAFETY: leaves [at, at + h) and dst [at, at + h) (checked above).
        let rc = unsafe {
            cudaMemcpy2DAsync(
                dst.as_mut_ptr().add(at) as *mut c_void,
                4,
                (leaves.as_ptr().add(at * LEAF_WORDS) as *const u8).add(off) as *const c_void,
                8 * LEAF_WORDS,
                4,
                h,
                MEMCPY_D2D,
                null_mut(),
            )
        };
        sync0("leaf plane", rc)?;
        at += h;
    }
    Ok(())
}

/// The `Mr` counts of every Range24 table, by value, from the device cells;
/// refuses a key at or past `2^24`. Returns the lookup rows per table, summed.
fn range_mults_dev(buf: &mut A17DevBuf<u64>, lus: &[Lookup], tabs: &[TableSpec]) -> Result<u64, String> {
    let rt: Vec<&TableSpec> = tabs.iter().filter(|t| matches!(t.table, Table::Range24 { .. })).collect();
    if rt.is_empty() {
        return Ok(0);
    }
    if let Some(t) = rt.iter().find(|t| t.tag != TAG_RANGE24) {
        return Err(err(format!("Range24 table {} of tag {}", t.name, t.tag)));
    }
    let neg = lus.iter().filter(|l| l.tag == TAG_RANGE24).map(neg_lookup).collect::<Result<Vec<_>, _>>()?;
    let rows1: u64 = neg.iter().map(|l| 1u64 << l.k).sum();
    let (mut mult, mut chk) = (KeyHist::new()?, KeyHist::new()?);
    let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * RANGE_BATCH, true)?;
    let mut lo = A17DevBuf::<u32>::alloc(RANGE_BATCH, true)?;
    let mut hi = A17DevBuf::<u32>::alloc(RANGE_BATCH, true)?;
    let zero = LuChalDev::from_host(&LuChal { gamma: E::zero(), mu: E::zero(), beta: E::zero() })?;
    let mut i = 0;
    while i < neg.len() {
        let (mut j, mut n) = (i, 0usize);
        while j < neg.len() && n + (1usize << neg[j].k) <= RANGE_BATCH {
            n += 1usize << neg[j].k;
            j += 1;
        }
        if j == i {
            return Err(err(format!("range lookup {} of 2^{} rows", neg[i].name, neg[i].k)));
        }
        let plan = LeafPlanDev::new(&neg[i..j], &[], &[ORACLE_HEAD_BWD])?;
        if plan.nleaf() as usize != n {
            return Err(err(format!("{} range leaves for {n} rows", plan.nleaf())));
        }
        eval_logup_leaves_gpu(&plan, &[&*buf], &zero, &mut leaves)?;
        leaf_plane(&mut lo, &leaves, 24, n)?;
        leaf_plane(&mut hi, &leaves, 28, n)?;
        mult.add(&lo, n)?;
        chk.add(&hi, n)?;
        i = j;
    }
    drop((leaves, lo, hi));
    // Each key below 2^24 leaves the counts [2^24, 2^25) and every high half 0.
    // SAFETY: the u32 halves of counts [2^24, 2^25), apart from `chk`.
    unsafe { chk.add_raw(mult.tab.as_ptr().add(1 << 24) as *const u32, 1 << 25)? };
    let want = rows1 + (1u64 << 25);
    let (zeros, off_lo, off_hi) = (chk.zeros()?, mult.none()?, chk.none()?);
    if zeros != want || off_lo != 0 || off_hi != 0 {
        return Err(err(format!("a Range24 key off [0, 2^24): {zeros} zero halves of {want}, {off_lo} + {off_hi} off the counts")));
    }
    drop(chk);
    let mut rows = 0u64;
    for t in rt {
        let at = cells_at(&t.mult, None, "Range24 multiplicities")?;
        if t.mult.log_size < 24 {
            return Err(err(format!("table {} of 2^{} rows", t.name, t.mult.log_size)));
        }
        // SAFETY: 2^24 counts into the table's first 2^24 cells (checked).
        unsafe { copy_d2d(buf.as_mut_ptr().add(at), mult.tab.as_ptr(), 1 << 24, "Range24 multiplicities")? };
        rows += rows1;
    }
    Ok(rows)
}

/// The pad cells are 0: all their u32 halves count as key 0.
fn pad_zero_dev(buf: &A17DevBuf<u64>) -> Result<(), String> {
    let mut h = KeyHist::new()?;
    let n = 2 * (HEAD_CELLS - HEAD_PAD);
    // SAFETY: the pad is the last 2^17 words of `buf`, apart from the counts.
    unsafe { h.add_raw(buf.as_ptr().add(HEAD_PAD) as *const u32, n)? };
    if h.zeros()? != n as u64 || h.none()? != 0 {
        return Err(err("the pad cells [2^26 - 2^17, 2^26) are not 0"));
    }
    Ok(())
}

/// After `tv/bwd_stmt`: the head witness from the staged CE numerators and
/// `normed` (`S x d` rows at frac `F = x_final_frac + final_rf_frac`), masks,
/// multiplicities and the tie home `home6` (the 4 words of the O6 group);
/// commits `{11, 12}` and absorbs `F` and the 2 roots on `t`.
pub fn commit(t: &mut Transcript, normed: &[B], final_rf_frac: u32, home6: &[u64; 4], tokens: &[u32], mant: u32) -> Result<(), String> {
    commit_inner(t, normed, final_rf_frac, home6, tokens, mant, None, None).map(|_| ())
}

pub struct HeadWgradProducer {
    pub layout: OHeadBwdLayout,
    pub roots: [[u8; 32]; 2],
    pub hn2: Option<(Hn2Proof, Hn2Claims)>,
}

// The supervised denominator uses a private mask home. The final row
// has public dummy values, so its additional claim needs no second home.
// The producer builds a fixed-size array with this same length.
pub(super) const CE_HEAD_CLAIMS: usize = 2;

pub struct HeadGradientHomes<'a> {
    pub floor: &'a [B; 4],
    pub scatter: &'a [[B; 4]; 2],
    pub h6: &'a [[B; 4]; zkml_reduction::tv::b3_h6_handoff::H6_TIES],
    pub hn1: &'a [(u64, &'a [B])],
    pub head_tail: Option<&'a [[B; 4]; HEAD_TAIL_TIES]>,
    pub ce_denom: Option<&'a [B; 4]>,
    pub ce_numerator: Option<&'a [B; 4]>,
    pub hn2_home: &'a [B; 4],
    pub step_context: &'a [u8; 32],
    pub br14: &'a [u8; 32],
}

/// Commit the head with the supplied independent H3/H4 operand masks in the
/// order M0_A, TileMul_A, M0_B, TileMul_B.
pub fn commit_with_wgrad(
    t: &mut Transcript,
    normed: &[B],
    final_rf_frac: u32,
    home6: &[u64; 4],
    tokens: &[u32],
    mant: u32,
    homes: &[[B; 4]; 4],
    bridge: HeadGradientHomes<'_>,
) -> Result<HeadWgradProducer, String> {
    commit_inner(t, normed, final_rf_frac, home6, tokens, mant, Some(homes), Some(bridge))?
        .ok_or_else(|| err("missing head wgrad producer"))
}

fn hn2_operand(
    dev: &A17DevBuf<u64>, head: &OHeadBwdLayout, arm: HeadArm,
) -> Result<Wiped<i64>, String> {
    let atom = head.map.spec(HeadSlot::Norm(arm, NormCol::Q))
        .ok_or_else(|| err("HN2 missing existing normalized input column"))?;
    let at = cells_at(&atom, Some(16), "HN2 input")?;
    let mut words = Wiped(vec![0u64; 1 << atom.log_size]);
    // SAFETY: cells_at checked the whole interval in the live head buffer.
    let rc = unsafe { zkml_1to1_k2_d2h(
        words.0.as_mut_ptr().cast(), dev.as_ptr().add(at).cast(), size_of_val(words.0.as_slice()), null_mut(),
    ) };
    sync0("HN2 existing operand copy", rc)?;
    let mut out = Wiped(Vec::with_capacity(words.0.len()));
    for &word in &words.0 {
        if word >= P {
            return Err(err("HN2 input is not canonical Goldilocks"));
        }
        out.0.push(if word > P / 2 { -((P - word) as i64) } else { word as i64 });
    }
    Ok(out)
}

fn prepare_hn2(
    buf: &mut A17DevBuf<u64>,
    head: &OHeadBwdLayout,
    f: u32,
    final_rf_frac: u32,
    u_q14: &[i64],
    shared_home: &[B; 4],
    seed: &crate::c2p_gpu::GpuSeed,
) -> Result<(Hn2Layout, PreparedHn2), String> {
    use zkml_reduction::resident::reduce::masked_arm::block::block_shape;
    use zkml_reduction::tv::f8_contract::ORACLE_BR14;
    let end_layout = crate::skel::v4::end::layout().ok_or_else(|| err("HN2 requires an active BR14 layout"))?;
    let name = format!("rowscale_vec_{}", 2 * end_layout.layers);
    let slot = end_layout.slot(&name, ORACLE_BR14).ok_or_else(|| err("missing final forward row-scale column"))?;
    let rf = AtomSpec { oracle: ORACLE_BR14, offset: slot.offset, log_size: slot.log_size };
    let layout = Hn2Layout::new(head, f, final_rf_frac, rf).map_err(|r| err(r.why))?;
    let q = hn2_operand(buf, head, HeadArm::Hn1)?;
    let x_t = hn2_operand(buf, head, HeadArm::Hn0)?;
    let mut count = 0;
    for statement in &layout.statements {
        let plan = statement.resolve().map_err(|r| err(r.why))?;
        for d in plan.degs {
            let (ne, _) = block_shape(d).map_err(err)?;
            count += (d + 1) << ne;
        }
        count += 4 * statement.nf;
    }
    let words = Wiped(seed.msc_masks_in(HN2_MASK_SPACE, 1, 0, count).map_err(|e| err(format!("HN2 masks: {e:?}")))?);
    if words.0.len() != count {
        return Err(err("HN2 mask draw count"));
    }
    let mut words = words.0.iter().copied();
    let prepared = PreparedHn2::new(&layout, &q.0, &x_t.0, u_q14, shared_home, || {
        B::from(words.next().expect("the HN2 mask schedule has exactly these draws"))
    })?;
    prepared.write_cells(&layout, |at, cells| {
        let words = Wiped(cells.iter().map(|&cell| canon(cell)).collect());
        upload_at(buf, at as usize, &words.0, "HN2 data and proof masks")
    })?;
    Ok((layout, prepared))
}

fn commit_inner(
    t: &mut Transcript,
    normed: &[B],
    final_rf_frac: u32,
    home6: &[u64; 4],
    tokens: &[u32],
    mant: u32,
    wgrad_homes: Option<&[[B; 4]; 4]>,
    bridge_homes: Option<HeadGradientHomes<'_>>,
) -> Result<Option<HeadWgradProducer>, String> {
    let t_all = Instant::now();
    let scrub0 = (a17_scrub_failures(), bzc_scrub_failures());
    let inp = INPUTS.with(|c| c.borrow_mut().take()).ok_or_else(|| err("commit before the chained witness staged its inputs"))?;
    if i128::from(mant) != NANO_DLOGITS_SCALE {
        return Err(err(format!("CE scale mant {mant}, the head fixes {NANO_DLOGITS_SCALE}")));
    }
    let f = inp.x_final_frac + final_rf_frac;
    let targets = hb::head_b3_targets(tokens)?;
    let lay = hb::head_b3_layout(f, targets.clone())?;
    let stacks = hb::head_b3_stacks(&lay)?;
    if inp.e.0.len() != ROWS << VB || inp.d.0.len() != ROWS || normed.len() != 1 << 16 {
        return Err(err(format!("inputs e {} d {} normed {}", inp.e.0.len(), inp.d.0.len(), normed.len())));
    }
    if lay.map.end() > HEAD_SLOT_BASE {
        return Err(err(format!("head map ends at {}, past the mask slot {HEAD_SLOT_BASE}", lay.map.end())));
    }
    let mut ph = Phases::default();
    let kinds = tamper_kinds();
    if wgrad_homes.is_some() && !kinds.is_empty() {
        return Err(err("head wgrad homes require ordinary proof options"));
    }
    let tie_mirror = kinds.iter().any(|k| k == "tie_mirror");
    let mut home6 = Guard(*home6);
    if kinds.iter().any(|k| k == "tie_home") {
        home6[0] = canon(B::from(home6[0]) + B::one());
        eprintln!("[B3H] NEGATIVE CONTROL tie_home: m11 = m6 + 1; only the O6 tie can refuse it");
    }

    // The 2^26 cells on the device, zeroed: the pad stays 0.
    let tu = Instant::now();
    let mut buf = A17DevBuf::<u64>::alloc(HEAD_CELLS, true)?;
    buf.memset_prefix(HEAD_CELLS, 0)?;
    ph.upload = ms(tu);

    // Witness: row 255 is loss-masked (e = [v = 0], D = 1, target 0).
    let tw = Instant::now();
    let Inputs { mut e, mut d, b3, .. } = inp;
    if i64::from(b3.f) != i64::from(f) {
        return Err(err(format!("{NAME_HEAD_B3_TRACE}: HN0 F {} for the step's F {f}", b3.f)));
    }
    e.0[255 << VB..].iter_mut().enumerate().for_each(|(v, x)| *x = u64::from(v == 0));
    d.0[255] = 1;
    let (wit, n0) = witness_dev(&mut buf, &lay, &e.0, &d.0, normed, f, &targets, tie_mirror, &b3)?;
    ph.wit = wit;
    ph.witness = ms(tw);

    // Masks: the 8 arms, the FT stacks (sum c_u = 0), the tie home.
    let tm = Instant::now();
    let seed = crate::skel::attempt::seed()?;
    let mut slot = Wiped(vec![0u64; HEAD_B3_SLOT_CELLS as usize]);
    let mut img = Img { w: &mut slot.0, base: HEAD_SLOT_BASE };
    let div_st = lay.div.statement()?;
    let div_plan = div_st.resolve().map_err(|r| err(r.why))?;
    let m = arm_masks(seed, &div_plan, div_st.nf, HeadArm::Div.prf_id())?;
    put_masks(&mut img, &div_st.layout, &m)?;
    drop(m);
    for (l, a) in lay.casts.iter().zip(HeadArm::CASTS) {
        let st = l.statement()?;
        let plan = st.zc.resolve().map_err(|r| err(r.why))?;
        let m = arm_masks(seed, &plan, st.zc.nf, a.prf_id())?;
        put_masks(&mut img, &st.zc.layout, &m)?;
    }
    for (l, a) in lay.norms.iter().zip(HeadArm::NORMS) {
        let st = l.statement()?;
        let plan = st.zc.resolve().map_err(|r| err(r.why))?;
        let m = arm_masks(seed, &plan, st.zc.nf, a.prf_id())?;
        put_masks(&mut img, &st.zc.layout, &m)?;
    }
    let mut csum = Guard([B::zero(); 3]);
    for (j, st) in stacks.iter().enumerate() {
        let n = ft_mask_words(st)?;
        let words = Wiped(seed.msc_masks_in(HEAD_PRF_CORE, j as u32, 0, n).map_err(|e| err(format!("FT masks {j}: {e:?}")))?);
        if words.0.len() != n {
            return Err(err(format!("FT masks {j}: {} words, want {n}", words.0.len())));
        }
        fill_ft(&mut img, st, &words.0, &mut csum)?;
    }
    let last = stacks.last().ok_or_else(|| err("no FT stack"))?;
    for c in 0..3u64 {
        let x = &mut img.span(last.geom.rc_cell(last.k(), last.n_trees() as u64 - 1, 0, c), 1)?[0];
        *x = canon(B::from(*x) - csum[c as usize]);
    }
    drop(csum);
    if home6.iter().any(|&x| x >= P) {
        return Err(err("O6 home words not canonical"));
    }
    let home_b = Guard((*home6).map(B::from));
    img.put(HEAD_B3_TIE_HOME, &home_b[..])?;
    if let Some(h6_words) = H6_HOME.with(|c| c.borrow_mut().take()) {
        let h6_b = Guard((*h6_words).map(B::from));
        img.put(HEAD_H6_GRID_TIE_HOME, &h6_b[..])?;
    }
    if let Some(homes) = wgrad_homes {
        let operands = nano_wgrad_operands().map_err(|e| err(e.why))?;
        for (i, operand) in operands[..2].iter().enumerate() {
            let (m0, tmul) = operand.head_placements(&lay).map_err(|e| err(e.why))?;
            img.put(m0.home().1, &homes[2 * i])?;
            img.put(tmul.home_cell, &homes[2 * i + 1])?;
        }
    }
    if let Some(homes) = &bridge_homes {
        use zkml_reduction::tv::b3_floor_bridge::HEAD_FLOOR_HOME;
        use zkml_reduction::tv::b3_scatter_bridge::{SCATTER_H6_M0_HOME, SCATTER_H6_TMUL_HOME};
        img.put(HEAD_FLOOR_HOME, homes.floor)?;
        img.put(SCATTER_H6_M0_HOME, &homes.scatter[0])?;
        img.put(SCATTER_H6_TMUL_HOME, &homes.scatter[1])?;
        use zkml_reduction::tv::b3_h6_handoff::H6Part;
        for part in [H6Part::Integer, H6Part::Exponent] {
            img.put(part.head_home(), &homes.h6[part.index()])?;
        }
        for &(at, words) in homes.hn1 {
            img.put(at, words)?;
        }
        if let Some(head_tail) = homes.head_tail {
            for (index, words) in head_tail.iter().enumerate() {
                img.put(head_tail_head_home(index), words)?;
            }
        }
        if let Some(ce) = homes.ce_denom {
            img.put(CE_DENOM_HEAD_HOME, ce)?;
        }
        if let Some(ce) = homes.ce_numerator {
            img.put(zkml_reduction::tv::b3_ce_numerators::scope::SOURCE_HOMES[2], ce)?;
        }
    }
    drop((home_b, home6));
    upload_at(&mut buf, HEAD_SLOT_BASE as usize, &slot.0, "mask slot")?;
    let hn2 = bridge_homes.as_ref().map(|homes| {
        prepare_hn2(&mut buf, &lay, f, final_rf_frac, &b3.u_q14.0, homes.hn2_home, seed)
    }).transpose()?;
    ph.masks = ms(tm);

    let lus = lay.lookups()?;
    let tabs = lay.checked_tables()?;
    let tr = Instant::now();
    let range_rows = range_mults_dev(&mut buf, &lus, &tabs)?;
    ph.range_mults = ms(tr);
    let tt = Instant::now();
    let rep = lu_mults_gpu(&mut buf, ORACLE_HEAD_BWD, &lus, &tabs)?;
    if rep.n_bad != 0 {
        return Err(err(format!("{} lookup rows hold no table tuple", rep.n_bad)));
    }
    ph.tuple_mults = ms(tt);
    let tp = Instant::now();
    pad_zero_dev(&buf)?;
    ph.pad = ms(tp);
    #[cfg(any(test, feature = "test-support"))]
    parity::gate(&buf, &lay, &e.0, &d.0, normed, f, &targets, tie_mirror, &b3, &slot.0, &lus, &tabs)?;
    drop((e, d, b3, lus, tabs));
    // The self-check reads only the c-sum and tie claims: the slot and HN0.
    let keep = std::env::var(HEAD_B3_SELFCHECK_VAR).ok().as_deref() == Some("1");
    let dense = keep.then(|| HostCells { slot, n0_at: lay.norms[2].n.offset, n0, miss: AtomicBool::new(false) });

    let tc = Instant::now();
    // SAFETY: `buf` holds the 2^26 cells of oracle 11 and outlives the commit.
    let commit = unsafe { GpuCommitment::commit_head_bwd_device(seed, buf.as_ptr(), &Params::SETTLED) }.map_err(|e| err(format!("commit {{11, 12}}: {e:?}")))?;
    let roots = [commit.data.root(), commit.mask.root()];
    ph.commit = ms(tc);
    hb::absorb_roots(t, f, &roots);

    let mut arms = vec![BzcHostStatement::from_deg5(&div_st, &[(DIV_STMT, lay.div.encode())])?];
    for l in &lay.casts {
        arms.push(BzcHostStatement::from_bzc(&l.statement()?, &[(CAST_STMT, l.encode())])?);
    }
    for l in &lay.norms {
        arms.push(BzcHostStatement::from_bzc(&l.statement()?, &[(NORM_STMT, l.encode())])?);
    }
    let scrub = (a17_scrub_failures().saturating_sub(scrub0.0), bzc_scrub_failures().saturating_sub(scrub0.1));
    if scrub != (0, 0) {
        return Err(err(format!("R-SC3: {} A17 and {} bzc scrubs failed in the head commit", scrub.0, scrub.1)));
    }
    let w = ph.wit;
    println!(
        "[B3H] commit head_frac_bits={f} n_stacks={} n_trees={} range_rows={range_rows} n_tuple_tables={} tuple_rows={}: witness {:.1} ms masks {:.1} ms \
         range_mults {:.1} ms upload {:.1} ms tuple_mults {:.1} ms commit {:.1} ms total {:.1} ms (device witness: div {:.1} \
         dlogits {:.1} casts {:.1} hn0 {:.1} ms; HN1 HN2 trace plans {:.1} ms; pad {:.1} ms; scrub failures a17 {} bzc {})",
        stacks.len(),
        stacks.iter().map(HeadStack::n_trees).sum::<usize>(),
        rep.tables,
        rep.lookup_rows,
        ph.witness,
        ph.masks,
        ph.range_mults,
        ph.upload,
        ph.tuple_mults,
        ph.commit,
        ms(t_all),
        w.div,
        w.dlogits,
        w.casts,
        w.hn0,
        w.synth,
        ph.pad,
        scrub.0,
        scrub.1
    );
    let t_all = ms(t_all);
    let hn2 = match (hn2, bridge_homes.as_ref()) {
        (Some((layout, prepared)), Some(homes)) => {
            let proof = prepared.prove(&layout, homes.step_context, &roots, homes.br14)?;
            let claims = verify_hn2(&layout, homes.step_context, &roots, homes.br14, &proof).map_err(|r| err(r.why))?;
            Some((proof, claims))
        }
        (None, None) => None,
        _ => return Err(err("HN2 proof and committed homes differ")),
    };
    let hn2_claims = hn2.as_ref().map_or(0, |(_, claims)| claims.head.len());
    let producer = wgrad_homes.map(|_| HeadWgradProducer { layout: lay.clone(), roots, hn2 });
    COMMITTED.with(|c| *c.borrow_mut() = Some(Committed {
        f, lay, stacks, arms, roots, has_wgrad_homes: wgrad_homes.is_some(), has_bridge_homes: bridge_homes.is_some(), has_hn1_masks: bridge_homes.as_ref().is_some_and(|h| !h.hn1.is_empty()),
        has_head_tail_homes: bridge_homes.as_ref().is_some_and(|h| h.head_tail.is_some()),
        has_ce_denom_home: bridge_homes.as_ref().is_some_and(|h| h.ce_denom.is_some()),
        has_ce_numerator_home: bridge_homes.as_ref().is_some_and(|h| h.ce_numerator.is_some()),
        hn2_claims, commit, buf, dense, ph, t_all, scrub0,
    }));
    Ok(producer)
}

// ---- The masked FT stack through the e1ft callback

unsafe extern "C" {
    fn zkml_e1ft_prove_masked(inp: *const MftIn, tx: *const MftTx, stream: *mut c_void, st: *mut MftStats) -> i32;
}

/// `zkml_e1ft_mft_in` of `cuda/e1ft/e1_ft.cu`.
#[repr(C)]
#[allow(dead_code)] // fields read by the C side
struct MftIn {
    t: u32,
    depth: u32,
    leaves: *const u64,
    slot: *const u64,
    slot_cells: u64,
    tail: *const u64,
    tail_cells: u64,
    rb: u64,
    rf: u64,
    rc: u64,
}

/// `zkml_e1ft_mft_stats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MftStats {
    ms_levels: f32,
    ms_ragged: f32,
    ms_deep: f32,
    ms_total: f32,
    dev_b: u64,
    need_b: u64,
    used_b: u64,
    held_b: u64,
    k: u32,
    rounds: u32,
    absorbs: u32,
    squeezes: u32,
    scrubbed: i32,
    scrub_fail: i32,
}

/// `zkml_e1ft_tx`.
#[repr(C)]
#[allow(dead_code)] // fields read by the C side
struct MftTx {
    ctx: *mut c_void,
    absorb: unsafe extern "C" fn(*mut c_void, u32, *const u64, u64) -> i32,
    challenge: unsafe extern "C" fn(*mut c_void, u32, *mut u64) -> i32,
}

struct Unit {
    mu_t: E,
    rounds: Vec<Vec<E>>,
    children: Vec<E>,
}

struct Rec<'a> {
    ch: &'a mut Blake3Chain,
    roots: Vec<E>,
    units: Vec<Unit>,
    err: Option<String>,
}

fn e_of3(w: [u64; 3]) -> Result<E, String> {
    if w.iter().any(|&x| x >= P) {
        return Err(err("a non-canonical E word"));
    }
    E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).ok_or_else(|| err("3 coordinates"))
}

fn e_words(e: E) -> [u64; 3] {
    let c = e.coords();
    [canon(c[0]), canon(c[1]), canon(c[2])]
}

fn words_to_e(w: &[u64]) -> Result<Vec<E>, String> {
    if w.len() % 3 != 0 {
        return Err(format!("{} words, not E values", w.len()));
    }
    w.chunks_exact(3).map(|c| e_of3([c[0], c[1], c[2]])).collect()
}

impl Rec<'_> {
    fn absorb(&mut self, tag: u32, w: &[u64]) -> Result<(), String> {
        let es = words_to_e(w)?;
        let t = match tag {
            2 => SC_ROUND,
            16 => FTM_ROOTS,
            19 => FTM_CHILDREN,
            21 => MSC_MU_T,
            _ => return Err(format!("absorb tag {tag}")),
        };
        self.ch.absorb(t, &ext_bytes(&es));
        match tag {
            16 => self.roots = es,
            21 => {
                let [mu_t] = es[..] else { return Err("mu_t of 1 value".into()) };
                self.units.push(Unit { mu_t, rounds: Vec::new(), children: Vec::new() });
            }
            2 => self.units.last_mut().ok_or("round before mu_t")?.rounds.push(es),
            _ => self.units.last_mut().ok_or("children before mu_t")?.children = es,
        }
        Ok(())
    }

    fn challenge(&mut self, tag: u32) -> Result<[u64; 3], String> {
        let t = match tag {
            3 => SC_CH,
            17 => FTM_ZETA,
            18 => FTM_LAM,
            20 => FTM_XI,
            22 => MSC_EPS,
            _ => return Err(format!("challenge tag {tag}")),
        };
        Ok(e_words(E::challenge(&mut *self.ch, t)))
    }
}

unsafe extern "C" fn cb_absorb(ctx: *mut c_void, tag: u32, w: *const u64, nw: u64) -> i32 {
    // SAFETY: `ctx` is the live `Rec` of `run_ft`; `w` holds `nw` words.
    let r = unsafe { &mut *(ctx as *mut Rec<'_>) };
    let ws: &[u64] = if nw == 0 || w.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(w, nw as usize) } };
    match catch_unwind(AssertUnwindSafe(|| r.absorb(tag, ws))) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            r.err.get_or_insert(e);
            1
        }
        Err(_) => {
            r.err.get_or_insert_with(|| "absorb panicked".into());
            1
        }
    }
}

unsafe extern "C" fn cb_challenge(ctx: *mut c_void, tag: u32, out: *mut u64) -> i32 {
    // SAFETY: `ctx` is the live `Rec` of `run_ft`; `out` holds 3 words.
    let r = unsafe { &mut *(ctx as *mut Rec<'_>) };
    match catch_unwind(AssertUnwindSafe(|| r.challenge(tag))) {
        Ok(Ok(c)) => {
            unsafe { std::slice::from_raw_parts_mut(out, 3) }.copy_from_slice(&c);
            0
        }
        Ok(Err(e)) => {
            r.err.get_or_insert(e);
            1
        }
        Err(_) => {
            r.err.get_or_insert_with(|| "challenge panicked".into());
            1
        }
    }
}

fn run_ft(ch: &mut Blake3Chain, inp: &MftIn) -> Result<(FtmStackProof, MftStats), String> {
    let (t, depth) = (inp.t as usize, inp.depth as usize);
    let mut rec = Rec { ch, roots: Vec::new(), units: Vec::new(), err: None };
    let tx = MftTx { ctx: &mut rec as *mut Rec<'_> as *mut c_void, absorb: cb_absorb, challenge: cb_challenge };
    let mut st = MftStats::default();
    // SAFETY: `inp` spans were sized by the caller; `rec` outlives the call.
    let rc = unsafe { zkml_e1ft_prove_masked(inp, &tx, null_mut(), &mut st) };
    if let Some(e) = rec.err.take() {
        return Err(err(format!("e1ft callback: {e} (rc={rc})")));
    }
    if rc != 0 {
        return Err(err(format!("zkml_e1ft_prove_masked rc={rc} need_B={} dev_B={}", st.need_b, st.dev_b)));
    }
    if st.scrub_fail != 0 {
        return Err(err("e1ft scratch scrub failed"));
    }
    if rec.roots.len() != 2 * t || rec.units.len() != 2 + depth {
        return Err(err(format!("e1ft events: {} roots, {} units", rec.roots.len(), rec.units.len())));
    }
    let broots = rec.roots.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let mut units = rec.units.into_iter();
    let mut level = || -> Result<FtmLevel, String> {
        let u = units.next().ok_or("level unit")?;
        let [x, y, z] = u.children[..] else { return Err("level children".into()) };
        Ok(FtmLevel { mu_t: u.mu_t, rounds: u.rounds, children: [x, y, z] })
    };
    let level_a = level()?;
    let level_b = level()?;
    let layers = units
        .map(|u| {
            let [a, b, c, d] = u.children[..] else { return Err("layer children".to_string()) };
            Ok(FtmLayer { mu_t: u.mu_t, rounds: u.rounds, children: [a, b, c, d] })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((FtmStackProof { broots, level_a, level_b, layers }, st))
}

/// 1 stack on `ch`, checked by the verifier on a copy of the chain before it.
fn stack(ch: &mut Blake3Chain, inp: &MftIn, s: &HeadStack, lu: &LuChal) -> Result<(FtmStackProof, FtmStackOut, MftStats), String> {
    let mut chv = ch.clone();
    let (pr, st) = run_ft(ch, inp)?;
    let bad: RefCell<Option<String>> = RefCell::new(None);
    let leaf = |u: usize, z: &[E]| {
        s.leaf(lu, u, z).unwrap_or_else(|e| {
            bad.borrow_mut().get_or_insert(e);
            FtmLeaf { public: Public::Num(E::zero()), private_const: E::zero(), private_terms: Vec::new() }
        })
    };
    let out = verify_ft_stack_masked(s.n_trees(), s.depth, &s.geom, &pr, &leaf, &mut chv)
        .map_err(|r| err(format!("stack depth {} self-verify: {}: {}", s.depth, r.name, r.why)))?;
    let leaf_err = bad.borrow_mut().take();
    if let Some(e) = leaf_err {
        return Err(err(format!("stack depth {} leaf: {e}", s.depth)));
    }
    if chv.digest() != ch.digest() {
        return Err(err(format!("stack depth {}: host chain differs from the device chain", s.depth)));
    }
    Ok((pr, out, st))
}

pub(super) fn gpu_claim(c: &LinClaim<E>) -> Result<GLinClaim<E>, String> {
    let terms = c
        .terms
        .iter()
        .map(|t| {
            if t.oracle != ORACLE_HEAD_BWD {
                return Err(err(format!("claim term on oracle {}", t.oracle)));
            }
            Ok(GLinTerm { x: 0, offset: t.offset, log_size: t.log_size, point: t.point.clone(), coef: t.coef })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GLinClaim { terms, value: c.value })
}

/// The first opened claim that the committed cells do not satisfy.
fn first_false<S: CellSource + Sync>(src: &S, claims: &[LinClaim<E>]) -> Option<(usize, String)> {
    claims.par_iter().enumerate().find_map_first(|(i, c)| {
        let mut sum = E::zero();
        for t in &c.terms {
            match eval_term(src, t) {
                Some(v) => sum += v,
                None => return Some((i, format!("term at {} 2^{} off its point", t.offset, t.log_size))),
            }
        }
        (sum != c.value).then(|| (i, format!("{} terms, first at {} 2^{}", c.terms.len(), c.terms[0].offset, c.terms[0].log_size)))
    })
}

/// Forged copies of the section (`<kind>` sidecars) for the negative controls.
pub const HEAD_B3_FORGERIES: [&str; 7] = ["root11", "opening", "arm_h2", "arm_h3", "arm_hn0", "ft", "f"];
/// Witness forgeries the tie alone catches: `HN0` mirror cell 0 or `m11`.
pub const HEAD_B3_WITNESS_FORGERIES: [&str; 2] = ["tie_mirror", "tie_home"];

#[cfg(any(test, feature = "test-support"))]
fn tamper_kinds() -> Vec<String> {
    std::env::var(HEAD_B3_TAMPER_VAR).map(|v| v.split(',').map(str::to_string).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

/// Forgeries need a test-support build; elsewhere the variable is ignored.
#[cfg(not(any(test, feature = "test-support")))]
fn tamper_kinds() -> Vec<String> {
    static WARN: std::sync::Once = std::sync::Once::new();
    if std::env::var_os(HEAD_B3_TAMPER_VAR).is_some() {
        WARN.call_once(|| eprintln!("[B3H] {HEAD_B3_TAMPER_VAR} ignored: forged sections need a test-support build"));
    }
    Vec::new()
}

fn forge(w: &HeadB3Wire, kind: &str) -> Result<HeadB3Wire, String> {
    let mut w = w.clone();
    match kind {
        "root11" => w.roots[0][7] ^= 1,
        "opening" => {
            let n = w.opening.len();
            if n == 0 {
                return Err(err("forge opening: empty"));
            }
            w.opening[n / 2] ^= 1;
        }
        "arm_h2" => w.arms.casts[0].zc.rounds[3][1] += E::one(),
        "arm_h3" => w.arms.casts[1].zc.rounds[2][0] += E::one(),
        "arm_hn0" => w.arms.norms[2].zc.rounds[1][1] += E::one(),
        "ft" => w.stacks.last_mut().ok_or_else(|| err("forge ft: no stack"))?.broots[0][0] += E::one(),
        "f" => w.f += 1,
        other => return Err(err(format!("forge {other}: one of {HEAD_B3_FORGERIES:?}"))),
    }
    Ok(w)
}

/// The forged sections of the last proof, by kind (taken once).
pub fn take_forged() -> Vec<(String, Vec<u8>)> {
    std::mem::take(&mut *lock(&FORGED))
}

/// After the B.2 head tie on `t` (open `N(r6) + kappa m6 = fin`): the 8
/// arms, LogUp, the FT stacks and the C2' opening on the forked head chain.
pub fn prove(t: &Transcript, r6: &[E], kappa: E, fin: E) -> Result<(), String> {
    prove_with_wgrad(t, r6, kappa, fin, None, &[])
}

/// Include the four exact H3/H4 operand claims in the same head opening.
pub fn prove_with_wgrad(
    t: &Transcript,
    r6: &[E],
    kappa: E,
    fin: E,
    wgrad: Option<&B3GemmOut>,
    bridge: &[LinClaim<E>],
) -> Result<(), String> {
    let t_all = Instant::now();
    let c = COMMITTED.with(|x| x.borrow_mut().take()).ok_or_else(|| err("head tie before the head commit"))?;
    if c.has_wgrad_homes != wgrad.is_some() {
        return Err(err("head wgrad reductions and committed mask homes differ"));
    }
    let expected = if c.has_bridge_homes { 3 + zkml_reduction::tv::b3_h6_handoff::H6_TIES } else { 0 }
        + 6 * usize::from(c.has_hn1_masks)
        + HEAD_TAIL_TIES * usize::from(c.has_head_tail_homes)
        + CE_HEAD_CLAIMS * usize::from(c.has_ce_denom_home)
        + usize::from(c.has_ce_numerator_home)
        + c.hn2_claims;
    if bridge.len() != expected {
        return Err(err(format!("expected {expected} head gradient bridge claims, received {}", bridge.len())));
    }
    let wgrad_claims = wgrad.map(|out| hb::head_b3_wgrad_claims(&c.lay, out).map_err(|e| err(e.why)))
        .transpose()?;
    let base = hb::head_b3_chain(t);
    let mut hc = base.clone();

    let ta = Instant::now();
    hc.absorb(HEAD_STMT, &c.lay.encode());
    let oracles = [ZcDevOracle { oracle: ORACLE_HEAD_BWD, cells: &c.buf }];
    let mut pfs = Vec::with_capacity(c.arms.len());
    let mut arm_ms = Vec::with_capacity(c.arms.len());
    for h in &c.arms {
        let t1 = Instant::now();
        let (pf, _) = prove_bzc_gpu(&mut hc, h, &oracles)?;
        arm_ms.push(ms(t1));
        pfs.push(pf);
    }
    let lu = LuChal::squeeze(&mut hc);
    if pfs.len() != 8 {
        return Err(err(format!("{} arm proofs", pfs.len())));
    }
    let arms = OHeadBwdProof {
        div: NonnegDivProof { zc: pfs[0].clone() },
        casts: pfs[1..5].iter().map(|z| B1K17Proof { zc: z.clone() }).collect(),
        norms: pfs[5..8].iter().map(|z| BlockNormProof { zc: z.clone() }).collect(),
    };
    let mut hv = base.clone();
    let out = verify_head_bwd(&mut hv, &c.lay, &arms).map_err(|r| err(format!("arm self-verify: {}", r.why)))?;
    if hv.digest() != hc.digest() || out.lu != lu {
        return Err(err("arm chain or LogUp challenges differ from the verifier's"));
    }
    let arms_ms = ms(ta);

    let mut leaf_ms = 0.0;
    let mut ft_ms = 0.0;
    let chal = LuChalDev::from_host(&lu)?;
    let mut prs = Vec::with_capacity(c.stacks.len());
    let mut souts = Vec::with_capacity(c.stacks.len());
    let mut blinded = E::zero();
    let mut ft_lines = Vec::with_capacity(c.stacks.len());
    for s in &c.stacks {
        let tl = Instant::now();
        let plan = LeafPlanDev::new(&s.lookups, &s.tables, &[ORACLE_HEAD_BWD])?;
        let nl = plan.nleaf() as usize;
        if nl != s.n_trees() << s.depth {
            return Err(err(format!("stack depth {}: {nl} leaves for {} trees", s.depth, s.n_trees())));
        }
        let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * nl, true)?;
        eval_logup_leaves_gpu(&plan, &[&c.buf], &chal, &mut leaves)?;
        leaf_ms += ms(tl);
        let tf = Instant::now();
        let g: &FtmGeom = &s.geom;
        let inp = MftIn {
            t: s.n_trees() as u32,
            depth: s.depth as u32,
            leaves: leaves.as_ptr(),
            slot: c.buf.as_ptr().wrapping_add(HEAD_SLOT_BASE as usize),
            slot_cells: HEAD_B3_SLOT_CELLS,
            tail: null(),
            tail_cells: 0,
            rb: g.rb - HEAD_SLOT_BASE,
            rf: g.rf - HEAD_SLOT_BASE,
            rc: g.rc - HEAD_SLOT_BASE,
        };
        let (pr, so, st) = stack(&mut hc, &inp, s, &lu)?;
        drop(leaves);
        ft_ms += ms(tf);
        ft_lines.push(format!("d{}:{}t/{:.1}ms", s.depth, s.n_trees(), st.ms_total));
        blinded += so.blinded_sum;
        prs.push(pr);
        souts.push(so);
    }
    if !blinded.is_zero() {
        return Err(err("the blinded sums of the FT stacks do not total 0"));
    }

    let to = Instant::now();
    let tie = hb::head_b3_tie(&c.lay, c.f, r6, kappa, fin)?;
    let mut claims = hb::head_b3_claims(&out, &c.stacks, &souts, tie);
    if let Some(d) = &c.dense {
        let at = claims.len() - 2;
        if let Some((i, why)) = first_false(d, &claims[at..]) {
            return Err(err(format!("opened claim {} of {} false on the committed cells ({why})", at + i, claims.len())));
        }
        if d.miss.load(Ordering::Relaxed) {
            return Err(err("the self-check read a cell off the kept host cells"));
        }
        println!("[B3H] selfcheck: the c-sum and tie claims hold on the committed cells");
    }
    if let Some(wgrad_claims) = wgrad_claims {
        claims.extend(wgrad_claims);
    }
    claims.extend_from_slice(bridge);
    let lin = claims.iter().map(gpu_claim).collect::<Result<Vec<_>, _>>()?;
    let opening = open_head_bwd_lin(&c.commit, &lin, &Params::SETTLED, &mut hc).map_err(|e| err(format!("C2' opening {{11, 12}}: {e:?}")))?;
    let open_ms = ms(to);

    let wire = HeadB3Wire { f: c.f, roots: c.roots, arms, stacks: prs, opening };
    let mut forged = Vec::new();
    for k in tamper_kinds().iter().filter(|k| !HEAD_B3_WITNESS_FORGERIES.contains(&k.as_str())) {
        let kinds: Vec<&str> = if k == "all" { HEAD_B3_FORGERIES.to_vec() } else { vec![k.as_str()] };
        for k in kinds {
            forged.push((k.to_string(), forge(&wire, k)?.encode()));
        }
    }
    *lock(&FORGED) = forged;
    let bytes = wire.encode();
    let ph = c.ph;
    let commit_ms = c.t_all;
    let scrub0 = c.scrub0;
    drop(c);
    let scrub = (a17_scrub_failures().saturating_sub(scrub0.0), bzc_scrub_failures().saturating_sub(scrub0.1));
    if scrub != (0, 0) {
        return Err(err(format!("R-SC3: {} A17 and {} bzc scrubs failed in the head section", scrub.0, scrub.1)));
    }
    println!(
        "[B3H] prove: arms {arms_ms:.1} ms (Div H2 H3 H4 H6 HN1 HN2 HN0: {:?} ms) leaves {leaf_ms:.1} ms ft {ft_ms:.1} ms [{}] \
         open {open_ms:.1} ms ({} claims) total {:.1} ms; commit {commit_ms:.1} ms (witness {:.1} masks {:.1} range {:.1} upload {:.1} \
         tuple {:.1} c2p {:.1}); section {} B (opening {} B); scrub failures a17 {} bzc {}",
        arm_ms.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>(),
        ft_lines.join(" "),
        claims.len(),
        ms(t_all),
        ph.witness,
        ph.masks,
        ph.range_mults,
        ph.upload,
        ph.tuple_mults,
        ph.commit,
        bytes.len(),
        wire.opening.len(),
        scrub.0,
        scrub.1
    );
    *lock(&SECTION) = Some(bytes);
    Ok(())
}

/// The parity gate (`ZKML_HEAD_B3_PARITY=1`, test-support builds): the
/// device cells against the host planner, cell by cell.
#[cfg(any(test, feature = "test-support"))]
mod parity {
    use super::*;
    use std::collections::BTreeMap;
    use zkml_reduction::fasr_next::b1_k17::reference::plan as cast_plan;
    use zkml_reduction::fasr_next::b1_k17::{AtomKey, CastCol};
    use zkml_reduction::fasr_next::nonneg_div::prover as div_pr;
    use zkml_reduction::tv::head_bwd_oracle::prover as head_pr;

    pub(super) const PARITY_VAR: &str = "ZKML_HEAD_B3_PARITY";

    struct Dense<'a>(&'a [u64]);

    impl CellSource for Dense<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            if oracle != ORACLE_HEAD_BWD {
                return B::zero();
            }
            self.0.get(idx as usize).map_or(B::zero(), |&w| B::from(w))
        }
    }

    fn base_word(e: &E) -> Option<u64> {
        let c = e.coords();
        (c[1].is_zero() && c[2].is_zero()).then(|| canon(c[0]))
    }

    /// The host `Mr` counts of every Range24 table into `dense`, by value.
    fn range_mults(dense: &mut [u64], lus: &[Lookup], tabs: &[TableSpec]) -> Result<u64, String> {
        let mut rows = 0u64;
        for t in tabs.iter().filter(|t| matches!(t.table, Table::Range24 { .. })) {
            let mut cnt = Wiped(vec![0u64; 1usize << t.log_rows()]);
            for l in lus.iter().filter(|l| l.tag == t.tag) {
                let src = Dense(dense);
                // u32::MAX: off the 24-bit range.
                let vals = Wiped(
                    (0..1usize << l.k)
                        .into_par_iter()
                        .map(|x| {
                            let mut w = l.row_at(&src as &dyn CellSource, x);
                            let v = w.first().and_then(base_word).filter(|&v| v < 1 << 24).map_or(u32::MAX, |v| v as u32);
                            scrub_vec(&mut w);
                            v
                        })
                        .collect::<Vec<u32>>(),
                );
                for &v in &vals.0 {
                    if v == u32::MAX {
                        return Err(err(format!("lookup {} off the 24-bit range", l.name)));
                    }
                    cnt.0[v as usize] += 1;
                }
                rows += 1u64 << l.k;
            }
            let at = t.mult.offset as usize;
            let cells = dense.get_mut(at..at + cnt.0.len()).ok_or_else(|| err("range multiplicities off oracle 11"))?;
            if cells.iter().any(|&c| c != 0) {
                return Err(err(format!("table {} multiplicities already written", t.name)));
            }
            cells.copy_from_slice(&cnt.0);
        }
        Ok(rows)
    }

    /// The witness cells of the host planner.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn planner(lay: &OHeadBwdLayout, e: &[u64], d: &[u64], normed: &[B], f: u32, targets: &[u32], tie_mirror: bool, b3: &B3Head) -> Result<Wiped<u64>, String> {
        let s = lay.map.shapes;
        let dw: Guard<DivWitness> = Guard(div_pr::witness(&lay.div, e, d)?);
        let p: Wiped<i128> = Wiped(dw.col(&lay.inputs.ce_p).ok_or_else(|| err("no ce_p column"))?.iter().map(|&b| i128::from(canon(b))).collect());
        drop(dw);
        let mi = NANO_DLOGITS_SCALE;
        let dl2: Wiped<i128> =
            Wiped((0..ROWS << VB).map(|x| mi * (p.0[x] - if targets[x >> VB] as usize == (x & 4095) { 1 << 24 } else { 0 })).collect());
        let dl3: Wiped<i128> = Wiped((0..ROWS << VB).map(|y| dl2.0[((y & 255) << VB) | (y >> 8)]).collect());
        let mut casts: Guard<Vec<CastPlan>> = Guard(Vec::with_capacity(4));
        let mut norms: Guard<Vec<NormPlan>> = Guard(Vec::with_capacity(3));
        casts.push(cast_plan(s.casts[0], &dl2.0, &vec![HEAD_B3_G_DL; 1 << s.casts[0].kb()])?);
        casts.push(cast_plan(s.casts[1], &dl3.0, &vec![HEAD_B3_G_DL; 1 << s.casts[1].kb()])?);
        drop((dl2, dl3, p));
        let sc = B::from(1u64 << f);
        let mut n0: Wiped<i128> = Wiped((0..1usize << 16).map(|x| centered(canon(normed[((x & 255) << 8) | (x >> 8)] * sc))).collect());
        if tie_mirror {
            n0.0[0] += 1;
        }
        norms.push(norm_plan(s.norms[2], &n0.0, &[], &[], &[])?);
        let q: Wiped<i128> = Wiped(norms[0].elems.iter().map(|x| x.q).collect());
        casts.push(cast_plan(s.casts[2], &q.0, &vec![s.h4_grid(); 1 << s.casts[2].kb()])?);
        let g6: Vec<i64> = b3.g6.0.iter().map(|&g| i64::from(g)).collect();
        casts.push(cast_plan(s.casts[3], &b3.w6.0, &g6)?);
        norms.push(trace_norm(s.norms[0], &b3.hn[0], "HN1")?);
        norms.push(trace_norm(s.norms[1], &b3.hn[1], "HN2")?);
        norms.rotate_left(1);
        let w: Guard<HeadWitness> = Guard(head_pr::witness(lay, e, d, &casts, &norms)?);
        drop((n0, q, casts, norms));
        let mut dense = Wiped(vec![0u64; HEAD_CELLS]);
        let mut img = Img { w: &mut dense.0, base: 0 };
        for (a, v) in &w.div.cols {
            img.put(a.offset, v)?;
        }
        for (_, a, v) in w.casts.iter().flat_map(|c| &c.cols) {
            img.put(a.offset, v)?;
        }
        for (_, a, v) in w.norms.iter().flat_map(|n| &n.cols) {
            img.put(a.offset, v)?;
        }
        drop(w);
        Ok(dense)
    }

    /// Exact cells must match; the free flags and the Range24 counts may
    /// differ where the gates allow both; the tuple counts are device-only.
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Exact,
        Free,
        RangeMr,
        TupleMr,
    }

    struct Region {
        at: u64,
        end: u64,
        name: String,
        kind: Kind,
    }

    fn regions(lay: &OHeadBwdLayout, tabs: &[TableSpec]) -> Result<Vec<Region>, String> {
        let mut v = Vec::new();
        let mut add = |a: AtomSpec, name: String, kind: Kind| v.push(Region { at: a.offset, end: a.offset + (1u64 << a.log_size), name, kind });
        add(lay.div.e, "H1 e".into(), Kind::Exact);
        add(lay.div.p, "H1 p".into(), Kind::Exact);
        if let DenomSrc::Atom(a) = &lay.div.d {
            add(*a, "H1 D".into(), Kind::Exact);
        }
        for &c in lay.div.shape.cols() {
            if let Some(a) = lay.div.col_spec(c) {
                add(a, format!("H1 {c:?}"), Kind::Exact);
            }
        }
        for (c, site) in lay.casts.iter().zip(["H2", "H3", "H4", "H6"]) {
            for (key, a) in c.atoms()? {
                let free = matches!(key, AtomKey::Col(CastCol::Af | CastCol::Am | CastCol::LbEn | CastCol::L0 | CastCol::L1));
                add(a, format!("{site} {key:?}"), if free { Kind::Free } else { Kind::Exact });
            }
        }
        for (n, site) in lay.norms.iter().zip(["HN1", "HN2", "HN0"]) {
            for (key, a) in n.atoms()? {
                add(a, format!("{site} {key:?}"), Kind::Exact);
            }
        }
        for t in tabs {
            let kind = if matches!(t.table, Table::Range24 { .. }) { Kind::RangeMr } else { Kind::TupleMr };
            add(t.mult, format!("{} Mr", t.name), kind);
        }
        add(AtomSpec { oracle: ORACLE_HEAD_BWD, offset: HEAD_SLOT_BASE, log_size: 19 }, "mask slot".into(), Kind::Exact);
        Ok(v)
    }

    /// Refuses a differing exact cell or a device Range24 count off the host
    /// count of the device cells.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gate(
        buf: &A17DevBuf<u64>,
        lay: &OHeadBwdLayout,
        e: &[u64],
        d: &[u64],
        normed: &[B],
        f: u32,
        targets: &[u32],
        tie_mirror: bool,
        b3: &B3Head,
        slot: &[u64],
        lus: &[Lookup],
        tabs: &[TableSpec],
    ) -> Result<(), String> {
        if std::env::var(PARITY_VAR).ok().as_deref() != Some("1") {
            return Ok(());
        }
        let t = Instant::now();
        let mut host = planner(lay, e, d, normed, f, targets, tie_mirror, b3)?;
        host.0[HEAD_SLOT_BASE as usize..][..slot.len()].copy_from_slice(slot);
        let host_rows = range_mults(&mut host.0, lus, tabs)?;
        let mut dev = Wiped(vec![0u64; HEAD_CELLS]);
        buf.download_secret_for_gate_test(&mut dev.0)?;
        let regs = regions(lay, tabs)?;
        let diff: Vec<usize> = (0..HEAD_CELLS).into_par_iter().filter(|&i| host.0[i] != dev.0[i]).collect();
        let mut by: BTreeMap<String, u64> = BTreeMap::new();
        let mut n = [0u64; 4];
        for &i in &diff {
            let i = i as u64;
            let hits: Vec<&Region> = regs.iter().filter(|r| r.at <= i && i < r.end).collect();
            let kind = if hits.is_empty() || hits.iter().any(|r| r.kind == Kind::Exact) { Kind::Exact } else { hits[0].kind };
            n[kind as usize] += 1;
            if kind != Kind::TupleMr {
                let name = hits.iter().find(|r| r.kind == kind).map_or_else(|| "unmapped".to_string(), |r| r.name.clone());
                *by.entry(name).or_default() += 1;
            }
        }
        let mut kept = Vec::new();
        for tb in tabs.iter().filter(|t| matches!(t.table, Table::Range24 { .. })) {
            let (a, len) = (tb.mult.offset as usize, 1usize << tb.mult.log_size);
            kept.push((a, Wiped(dev.0[a..a + len].to_vec())));
            dev.0[a..a + len].fill(0);
        }
        let dev_rows = range_mults(&mut dev.0, lus, tabs)?;
        let same = kept.iter().all(|(a, v)| dev.0[*a..*a + v.0.len()] == v.0[..]);
        let line = format!(
            "[B3H] PARITY device vs host planner: {} cells differ ({} exact, {} free flags, {} Range24 Mr, {} tuple Mr skipped) by \
             column {by:?}; device Range24 Mr = host count of the device cells: {same} ({dev_rows} rows, planner {host_rows}); {:.1} ms",
            diff.len(),
            n[0],
            n[1],
            n[2],
            n[3],
            ms(t)
        );
        println!("{line}");
        if n[0] != 0 || !same || dev_rows != host_rows {
            return Err(err(line));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::tv::bwd_e4m3_ref::{run_b3_backward_traced, synth_fwd_witness_for, Dims, RecipeVer, RunOpts, Step};

    fn trace(dims: Dims) -> (Vec<u32>, zkml_reduction::tv::b3_trace::B3Trace) {
        let w = synth_fwd_witness_for(dims, 0xB3_4EAD_0001, Step::One, RecipeVer::V2_6).unwrap();
        (w.tokens.clone(), run_b3_backward_traced(&w, RunOpts::default()).unwrap().1)
    }

    #[test]
    fn nano_trace_stages_the_head_inputs_and_refuses_an_edit() {
        let (tokens, mut tr) = trace(Dims::NANO);
        let b3 = b3_head(&tr.head).unwrap();
        assert_eq!((b3.w6.0.len(), b3.g6.0.len()), (1 << 16, 1 << 9));
        let lay = hb::head_b3_layout(u32::try_from(b3.f).unwrap(), hb::head_b3_targets(&tokens).unwrap()).unwrap();
        let cols = trace_cols(&lay, &b3.hn).unwrap();
        assert!(!cols.is_empty() && cols.iter().all(|(a, v)| v.0.len() == 1 << a.log_size));

        let mut bad = b3_head(&tr.head).unwrap();
        let i = (0..bad.hn[0].blk_nz.0.len()).find(|&i| bad.hn[0].blk_nz.0[i] == 1).unwrap();
        bad.hn[0].e_blk.0[i] += 1;
        let e = trace_cols(&lay, &bad.hn).map(|_| ()).unwrap_err();
        assert!(e.contains(NAME_HEAD_B3_TRACE) && e.contains("HN1 block exponents"), "{e}");

        tr.head.casts[1].grid[0] -= 1;
        let e = b3_head(&tr.head).map(|_| ()).unwrap_err();
        assert!(e.contains(NAME_HEAD_B3_TRACE) && e.contains("grid off its fixed"), "{e}");
        tr.head.casts[1].grid[0] += 1;

        let ev: Vec<B> = tr.head.div.e.iter().map(|&x| B::from(x)).collect();
        let dv: Vec<B> = tr.head.div.d.iter().map(|&x| B::from(x)).collect();
        stage_inputs(&ev, &dv, 0, &tr.head).unwrap();
        assert!(INPUTS.with(|c| c.borrow().is_some()));
        let mut ev2 = ev.clone();
        ev2[7] += B::one();
        let e = stage_inputs(&ev2, &dv, 0, &tr.head).unwrap_err();
        assert!(e.contains("H1 e or D differ"), "{e}");
        assert!(INPUTS.with(|c| c.borrow().is_none()), "a refused stage keeps no inputs");
        clear_run();
    }

    #[test]
    fn micro_trace_is_refused_by_the_nano_head_map() {
        let (_, tr) = trace(Dims::MICRO);
        assert!(b3_head(&tr.head).is_err(), "the head map is the Nano shape");
    }

    #[test]
    fn nano_h6_grid_tie_binds_cast_grid_to_layer0_gx0_and_refuses_forged_shift() {
        use std::collections::BTreeMap;
        use zkml_reduction::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
        use zkml_reduction::fasr_next::msc::check_rows;
        use zkml_reduction::tv::f8_contract::ORACLE_LAYER_MAIN;
        use zkml_reduction::tv::head_bwd_oracle::{
            draw_h6_grid_tie_challenges, verify_h6_grid_tie,
        };

        struct MapCells(BTreeMap<(u32, u64), B>);
        impl MapCells {
            fn put(&mut self, oracle: u32, base: u64, vals: &[B]) {
                for (i, &v) in vals.iter().enumerate() {
                    self.0.insert((oracle, base + i as u64), v);
                }
            }
        }
        impl CellSource for MapCells {
            fn cell(&self, oracle: u32, idx: u64) -> B {
                self.0.get(&(oracle, idx)).copied().unwrap_or(B::zero())
            }
        }

        let (tokens, mut tr) = trace(Dims::NANO);
        let b3 = b3_head(&tr.head).unwrap();
        let lay = hb::head_b3_layout(
            u32::try_from(b3.f).unwrap(),
            hb::head_b3_targets(&tokens).unwrap(),
        )
        .unwrap();
        let GridSrc::Atom(h6_atom, h6_off) = lay.casts[3].grid else {
            panic!("Nano H6 must use committed 512-cell grid atom");
        };
        assert_eq!((h6_atom.oracle, h6_atom.log_size, h6_off), (ORACLE_HEAD_BWD, 9, 0));

        // Verify Nano trace H6 512-cell grid equals col_grid of Layer 0 N15+N16 gx0.e_blk.
        let gx0_eblk = &tr.layers[0].norms[10].e_blk;
        assert_eq!(tr.layers[0].norms[10].site, "N15+N16");
        assert_eq!(gx0_eblk.len(), 2);
        for (i, &g) in b3.g6.0.iter().enumerate() {
            assert_eq!(g, gx0_eblk[i & 1], "H6 grid[{i}] off Layer 0 gx0.e_blk");
        }

        let mut ch = Blake3Chain::new(b"b3-h6-grid-tie-gpu", MODE_H1K3E, FIELD_GF3, &[0x3Cu8; 32]);
        let (r_h6, kappa) = draw_h6_grid_tie_challenges(&mut ch, &lay).unwrap();
        assert_eq!(r_h6.len(), 9);
        let home_words = [19u64, 37, 53, 89];
        let tie = prove_h6_grid_tie_from_trace(&tr.head, &lay, &r_h6, kappa, &home_words).unwrap();

        let gx0_atom = AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: 4096, log_size: 1 };
        let l0_home_cell = 8192u64;
        let claims = verify_h6_grid_tie(&lay, &tie, gx0_atom, ORACLE_LAYER_MAIN, l0_home_cell).unwrap();
        assert!(claims.checked > 0);

        let mut cells = MapCells(BTreeMap::new());
        let h6_b: Vec<B> = b3.g6.0.iter().map(|&g| embed_i128(i128::from(g))).collect();
        let gx0_b: Vec<B> = gx0_eblk.iter().map(|&g| embed_i128(i128::from(g))).collect();
        let home_b = home_words.map(B::from);
        cells.put(ORACLE_HEAD_BWD, h6_atom.offset, &h6_b);
        cells.put(ORACLE_HEAD_BWD, HEAD_H6_GRID_TIE_HOME, &home_b);
        cells.put(ORACLE_LAYER_MAIN, gx0_atom.offset, &gx0_b);
        cells.put(ORACLE_LAYER_MAIN, l0_home_cell, &home_b);
        assert!(
            check_rows(&cells, &[claims.h6_grid_claim.clone(), claims.layer0_gx0_eblk_claim.clone()]).is_some(),
            "honest Nano H6 CastGrid tie must hold on oracle 11 and Layer 0 O1"
        );

        // Positive refusal 1: forged H6 per-tile shift refused at prover staging.
        tr.head.casts[3].grid[35] += 1;
        let e1 = b3_head(&tr.head).map(|_| ()).unwrap_err();
        assert!(e1.contains(NAME_HEAD_B3_TRACE) && e1.contains("H6 grid varies"), "{e1}");
        let e2 = prove_h6_grid_tie_from_trace(&tr.head, &lay, &r_h6, kappa, &home_words).unwrap_err();
        assert!(e2.contains(NAME_HEAD_B3_TRACE), "{e2}");
        tr.head.casts[3].grid[35] -= 1;

        // Positive refusal 2 + paired mutant: malicious prover forges committed CastGrid(H6)[35].
        let mut forged_h6 = h6_b.clone();
        forged_h6[35] += B::one();
        cells.put(ORACLE_HEAD_BWD, h6_atom.offset, &forged_h6);
        assert!(
            check_rows(&cells, &[claims.h6_grid_claim.clone(), claims.layer0_gx0_eblk_claim.clone()]).is_none(),
            "forged CastGrid(H6)[35] must be refused by composed H6 grid tie"
        );
        // Paired mutant omitting h6_grid_claim accepts the forged oracle-11 CastGrid(H6)!
        assert!(
            check_rows(&cells, std::slice::from_ref(&claims.layer0_gx0_eblk_claim)).is_some(),
            "paired mutant skipping h6_grid_claim must accept forged CastGrid(H6)[35]"
        );
        // If malicious prover instead reports forged CastGrid(H6) value, Layer 0 claim refuses!
        let forged_val = eval_h6_grid_tie_value(&forged_h6, &r_h6, kappa, &home_b).unwrap();
        let forged_tie = HeadH6GridTie { value: forged_val, ..tie };
        let forged_claims = verify_h6_grid_tie(&lay, &forged_tie, gx0_atom, ORACLE_LAYER_MAIN, l0_home_cell).unwrap();
        assert!(
            check_rows(&cells, &[forged_claims.h6_grid_claim, forged_claims.layer0_gx0_eblk_claim]).is_none(),
            "forged CastGrid(H6) value must fail Layer 0 gx0.e_blk claim"
        );
    }
}

pub mod ce;
pub(crate) mod x0_fraction;
