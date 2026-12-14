//! Stage B.3 Layer backward of the 8 layers in the chained step
//! (`--b3-layers`, DEV): the prover of `m1_bwd_chain::layers_b3`. Per layer
//! `l`: the host witness of the step's B3 trace `l` (staged by `bwd_engine`;
//! norms, `Mr` and masks from the host), O1 packed on the device with the
//! trace's cast grids, oracle 3 of the FT masks, and the roots of
//! `{1, 3, 4}` on the step transcript right after the head roots; then, on
//! the layer chain forked there, the 41 arms, O2 and the 26 masked `m_0`
//! reads, the LogUp and LogUp* FT stacks and the C2' opening of
//! `{1, 2, 3, 4}`. Author: Deepak Buddha.

use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::os::raw::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{null, null_mut};
use std::sync::atomic::{compiler_fence, AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Instant;

use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

use crate::c2p_gpu::{open_layer_lin, GpuCommitment, GpuSeed, LinClaim as GLinClaim, LinTerm as GLinTerm};
use crate::tv::b3_bzc_gpu::{eval_logup_leaves_gpu, LeafPlanDev, LuChalDev, LEAF_WORDS};
use crate::tv::deg5_zc_gpu::{Kc2HostStatement, Kc2ZcPlanDev, ZcDevOracle};
use crate::tv::layer_bwd_gpu::{
    layer_leaves_gpu, layer_scrub_failures, pack_layer_o1_gpu, prove_layer_bwd_gpu,
    prove_layer_bwd_gpu_for_schedule, LayerForge, LayerGpuOpts, LayerGpuProof, LayerPackSrc, PackMs, ProveMs,
};
use crate::tv::scale_a17_gpu::{scrub_failures as a17_scrub_failures, A17DevBuf};
use zkml_reduction::fasr_next::b1_k17::reference::{self as kr, CastPlan, Elem, Row, Tile};
use zkml_reduction::fasr_next::b1_k17::{CastShape, Limbs, TIGHT10};
use zkml_reduction::fasr_next::block_rne_norm as brn;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{Claim as PClaim, CommitCfg, Shape};
use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain};
use zkml_reduction::fasr_next::ft::masked::{ftm_degs, FtmLayer, FTM_CHILDREN, FTM_LAM, FTM_XI};
use zkml_reduction::fasr_next::ft_stack::masked::{
    ftm_frames, verify_ft_stack_masked, FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof, FTM_ROOTS, FTM_ZETA,
};
use zkml_reduction::fasr_next::ft_stack::Public;
use zkml_reduction::fasr_next::msc::{check_forms_in, CellSource, LinClaim, OpeningKind, N_BOUND_LAYER};
use zkml_reduction::fasr_next::nonneg_div::leaf::{eq_all, Affine, Lookup, LuChal, Term, TAG_RANGE24};
use zkml_reduction::fasr_next::nonneg_div::prover::{self as div_pr, DivWitness};
use zkml_reduction::fasr_next::nonneg_div::DivCol;
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::skel::msc_prove::cell_in_block;
use zkml_reduction::transcript::Transcript;
use zkml_reduction::tv::b3_h6_handoff::{H6Part, H6_TIES};
use zkml_reduction::tv::b3_head_tail::{HEAD_TAIL_LAYER, HEAD_TAIL_TIES, head_tail_layer_home};
use zkml_reduction::tv::b3_interlayer_handoff::link_layer_home;
use crate::tv::b3_interlayer_run::{InterlayerRun, layer_links};
use crate::tv::b3_attention_numerator_run::AttentionNumeratorRun;
use crate::tv::b3_mlp_up_run::MlpUpRun;
use crate::tv::b3_dgrad_run::DgradProver;
use zkml_reduction::tv::b3_dgrad::{DgradLayer, VerifiedDgrads};
use zkml_reduction::tv::b3_attention_numerator::{HEADS_PER_LAYER, layer_mask_offset, probability_transpose_claim};
use zkml_reduction::tv::b3_floor_bridge::layer_floor_home;
use zkml_reduction::tv::b3_gemm_ver::{B3GemmOut, nano_wgrad_scope_rows};
use zkml_reduction::tv::b3_gradient_bridge::FLOOR_HEAD;
use zkml_reduction::tv::b3_mlp_up::layer_home as mlp_up_layer_home;
use zkml_reduction::tv::b3_softmax_vjp::SoftmaxVjp;
use zkml_reduction::tv::b3_rope_vjp::{RopeTables, RopeVjp};
use zkml_reduction::tv::b3_layer_row_scale::{ROW_SCALE_VALUES, layer_row_scale_home};
use zkml_reduction::tv::b3_wgrad_schedule::{nano_layer_wgrad_slots, WgradOperand, WgradOperandSide};
use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
use zkml_reduction::tv::deg5_zc::{AtomSpec, ZcLayout, ZcPlan, ZcProof, ZcStatement};
use zkml_reduction::tv::f8_contract::{ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN};
use zkml_reduction::tv::b3_trace::{CastTrace, LayerTrace, NormTrace};
use zkml_reduction::tv::layer_bwd_oracle::{
    layer_cast_read_slots, verify_layer_bwd_at, verify_layer_bwd_for_schedule, FCol, FixedLayout,
    FixedShape, FixedSite, GroupShape, Grid, LCol, LayerBwdLayout, LayerCastLayout, LayerCastReadSchedule, LayerCastReadSlot,
    LayerOut, NCol, NormGroupLayout, Skip, LAYER_SCOPE, NORM_META, O1_LOG_N, O2_LOG_N, UP_BIAS_LOG, UP_STEP_LOG,
};
use zkml_reduction::tv::b3_swiglu_products as swiglu;
use zkml_reduction::tv::m1_bwd_chain::layers_b3::{self as lb, LayerAdjointWire, LayerB3Wire, LayerStack, LayerTrees, LayersB3Wire};
use zkml_reduction::wipe::{SecretVec, scrub_vec};

pub const NAME_LAYERS_B3_GPU: &str = "b3 layers GPU prover";
/// `ZKML_LAYERS_B3=1`: the `--b3-layers` switch of `zkml_prove_to_file`.
pub const LAYERS_B3_VAR: &str = "ZKML_LAYERS_B3";
/// `ZKML_LAYERS_B3_SELFCHECK=1`: the device LogUp* check of every layer.
pub const LAYERS_B3_SELFCHECK_VAR: &str = "ZKML_LAYERS_B3_SELFCHECK";
/// `ZKML_LAYERS_B3_TAMPER=<kind>`: a forged section for the negative controls.
pub const LAYERS_B3_TAMPER_VAR: &str = "ZKML_LAYERS_B3_TAMPER";
/// `ZKML_LAYERS_B3_PREP=<workers>,<threads>,<ahead>`: the host witness
/// builders that run ahead of the device loop (default `2,<3/4 of cpus>,3`).
pub const LAYERS_B3_PREP_VAR: &str = "ZKML_LAYERS_B3_PREP";
/// `ZKML_LAYERS_B3_PAR_ARMS=0`: the cast, norm and fixed cells in order.
pub const LAYERS_B3_PAR_ARMS_VAR: &str = "ZKML_LAYERS_B3_PAR_ARMS";
/// `ZKML_LAYERS_B3_PINNED=0`: the O1 upload as a plain pageable copy.
pub const LAYERS_B3_PINNED_VAR: &str = "ZKML_LAYERS_B3_PINNED";
/// `ZKML_LAYERS_B3_PARITY=1`: each layer built in order too, byte-compared.
pub const LAYERS_B3_PARITY_VAR: &str = "ZKML_LAYERS_B3_PARITY";
/// Forged copies of the section (`<kind>` sidecars), all on layer 3.
pub const LAYERS_B3_FORGERIES: [&str; 11] =
    ["root_o1", "root_o3", "root_mask", "o2_root", "opening", "arm", "norm_arm", "ft", "ft_star", "m0", "d_rows"];
/// Witness forgeries of layer 3: a `Y1` cell moved, `m_0` reads unmasked.
pub const LAYERS_B3_WITNESS_FORGERIES: [&str; 2] = ["y1_shift", "m0_clear"];
pub const LAYERS_B3_FORGE_LAYER: usize = 3;
const O1_CELLS: usize = 1 << 26;
const O3_LOG_N: u32 = 20;
const O3_CELLS: usize = 1 << O3_LOG_N;
/// The mode-7 pad slot of O1: 2048 pads per row of 64.
const O1_PAD_CELLS: usize = 2048 << 6;
const MEMCPY_D2D: c_int = 3;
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

fn err(m: impl std::fmt::Display) -> String {
    format!("{NAME_LAYERS_B3_GPU}: {m}")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

// ---- R-SC3 host scrubbing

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
unsafe impl Plain for B {}
unsafe impl Plain for Elem {}
unsafe impl Plain for Tile {}
unsafe impl Plain for Row {}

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

/// Volatile zero of 1 integer in place.
fn zero_int<T: Copy + Default>(x: &mut T) {
    // SAFETY: `x` is a live, aligned integer owned by the caller.
    unsafe { std::ptr::write_volatile(x, T::default()) };
    compiler_fence(Ordering::SeqCst);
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

impl Scrub for DivWitness {
    fn scrub(&mut self) {
        self.cols.iter_mut().for_each(|c| scrub_vec(&mut c.1));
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

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static ON: AtomicBool = AtomicBool::new(false);
static SECTION: Mutex<Option<Vec<u8>>> = Mutex::new(None);
static FORGED: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());

/// Turn the layers section on for this process's proofs.
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::SeqCst);
}

pub fn enabled() -> bool {
    ON.load(Ordering::SeqCst) || std::env::var(LAYERS_B3_VAR).ok().as_deref() == Some("1")
}

/// The `.b3l` bytes of the last proof (taken once).
pub fn take_section() -> Option<Vec<u8>> {
    lock(&SECTION).take()
}

/// The forged sections of the last proof, by kind (taken once).
pub fn take_forged() -> Vec<(String, Vec<u8>)> {
    std::mem::take(&mut *lock(&FORGED))
}

struct StagedLayers {
    layers: Vec<LayerTrace>,
    rope: Option<RopeTables>,
}

static STAGED: Mutex<Option<StagedLayers>> = Mutex::new(None);

/// Stage the step's layer traces (`B3Trace::layers`) for the next [`prove`];
/// refuses a count, an order or a trace off the Nano layer map by name.
pub fn stage_layers(layers: Vec<LayerTrace>, rope: Option<RopeTables>) -> Result<(), String> {
    *lock(&STAGED) = None;
    check_staged(&layers)?;
    *lock(&STAGED) = Some(StagedLayers { layers, rope });
    Ok(())
}

fn check_staged(layers: &[LayerTrace]) -> Result<(), String> {
    if layers.len() != lb::LAYERS_B3_N as usize {
        return Err(err(format!("{} layer traces staged, {} owed", layers.len(), lb::LAYERS_B3_N)));
    }
    for (i, lt) in layers.iter().enumerate() {
        if lt.layer != i {
            return Err(err(format!("layer trace {} at position {i}", lt.layer)));
        }
        lt.check_nano_map().map_err(|e| err(format!("layer {i}: trace off the Nano layer map: {e}")))?;
    }
    Ok(())
}

/// Drop the staged layer traces (scrubbed on drop).
pub fn clear_staged() {
    *lock(&STAGED) = None;
}

pub fn staged() -> bool {
    lock(&STAGED).is_some()
}

// ---- The host witness of 1 layer trace (ports of the layer GPU fixtures)

fn word(v: i128) -> u64 {
    v.rem_euclid(i128::from(P)) as u64
}

fn rne(n: i128, sh: i64) -> i128 {
    if sh <= 0 {
        return n;
    }
    let s = 1i128 << sh;
    let (q, r) = (n.div_euclid(s), n.rem_euclid(s));
    if 2 * r > s || (2 * r == s && q.rem_euclid(2) == 1) {
        q + 1
    } else {
        q
    }
}

/// `[at, at + 2^log_size)` of a main-oracle atom.
fn span_of(a: AtomSpec) -> Result<(usize, usize), String> {
    if a.oracle != ORACLE_LAYER_MAIN {
        return Err(err(format!("atom on oracle {}", a.oracle)));
    }
    let at = a.offset as usize;
    Ok((at, at.checked_add(1usize << a.log_size).ok_or_else(|| err(format!("atom at {at} past usize")))?))
}

/// Where the witness writers put O1 cells: the image or 1 writer's view.
trait Cells {
    fn atom(&mut self, a: AtomSpec) -> Result<&mut [u64], String>;
}

impl Cells for [u64] {
    fn atom(&mut self, a: AtomSpec) -> Result<&mut [u64], String> {
        let (lo, hi) = span_of(a)?;
        self.get_mut(lo..hi).ok_or_else(|| err(format!("atom [{lo}, {hi}) off O1")))
    }
}

/// The O1 cells of 1 parallel writer: spans no other view of its batch holds.
struct View<'a> {
    base: *mut u64,
    len: usize,
    own: Vec<(usize, usize)>,
    _o: PhantomData<&'a mut [u64]>,
}

// SAFETY: a view reaches only its own spans, disjoint from every other view.
unsafe impl Send for View<'_> {}

impl Cells for View<'_> {
    fn atom(&mut self, a: AtomSpec) -> Result<&mut [u64], String> {
        let (lo, hi) = span_of(a)?;
        if hi > self.len || !self.own.iter().any(|&(s, e)| s <= lo && hi <= e) {
            return Err(err(format!("atom [{lo}, {hi}) outside its writer's view")));
        }
        // SAFETY: inside the image and inside a span that only this view holds.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.base.add(lo), hi - lo) })
    }
}

/// 1 view of `o` per writer over its atoms; `None` if 2 writers share a cell.
fn views<'a>(o: &'a mut [u64], owns: &[Vec<AtomSpec>]) -> Result<Option<Vec<View<'a>>>, String> {
    let mut merged = Vec::with_capacity(owns.len());
    for atoms in owns {
        let mut s = atoms.iter().map(|&a| span_of(a)).collect::<Result<Vec<_>, String>>()?;
        if s.iter().any(|&(_, hi)| hi > o.len()) {
            return Err(err("a writer's atom off O1"));
        }
        s.sort_unstable();
        let mut m: Vec<(usize, usize)> = Vec::with_capacity(s.len());
        for (lo, hi) in s {
            match m.last_mut() {
                Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                _ => m.push((lo, hi)),
            }
        }
        merged.push(m);
    }
    let mut all: Vec<(usize, usize)> = merged.iter().flatten().copied().collect();
    all.sort_unstable();
    if all.windows(2).any(|w| w[1].0 < w[0].1) {
        return Ok(None);
    }
    let (base, len) = (o.as_mut_ptr(), o.len());
    Ok(Some(merged.into_iter().map(|own| View { base, len, own, _o: PhantomData }).collect()))
}

fn cells_of(o: &mut [u64], a: AtomSpec) -> Result<&mut [u64], String> {
    o.atom(a)
}

/// The values of `v` from the first cell of `a` (at most `2^log_size`).
fn put_it<C: Cells + ?Sized>(o: &mut C, a: AtomSpec, v: impl Iterator<Item = i128>) -> Result<(), String> {
    let cells = o.atom(a)?;
    let n = cells.len();
    for (i, x) in v.enumerate() {
        *cells.get_mut(i).ok_or_else(|| err(format!("more than {n} values for a 2^{} atom", a.log_size)))? = word(x);
    }
    Ok(())
}

fn put_bs<C: Cells + ?Sized>(o: &mut C, a: AtomSpec, v: impl Iterator<Item = B>) -> Result<(), String> {
    let cells = o.atom(a)?;
    let n = cells.len();
    for (i, x) in v.enumerate() {
        *cells.get_mut(i).ok_or_else(|| err(format!("more than {n} values for a 2^{} atom", a.log_size)))? = canon(x);
    }
    Ok(())
}

fn zero_atom(o: &mut [u64], a: AtomSpec) -> Result<(), String> {
    cells_of(o, a)?.fill(0);
    Ok(())
}

/// The device flags: `af` on every active tile at `e_floor` (not only a
/// lifted one), `am` at `-126`; both pass `af fs = 0`, `am (e_b + 126)`.
fn at_floor_flags(p: &mut CastPlan) {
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
fn plan_padded(ks: CastShape, w: &[i128], g: &[i64]) -> Result<Guard<CastPlan>, String> {
    let n = 1usize << ks.n_c;
    if ks.rbits == 0 {
        let mut wp = Wiped(vec![0i128; 2 * w.len()]);
        wp.0[..w.len()].copy_from_slice(w);
        let mut gp = Wiped(Vec::with_capacity(2 * g.len()));
        gp.0.extend_from_slice(g);
        gp.0.extend_from_slice(g);
        let p = plan_padded(CastShape { rbits: 1, ..ks }, &wp.0, &gp.0)?;
        let (elems, tiles) = (p.elems[..w.len()].to_vec(), p.tiles[..g.len()].to_vec());
        return Ok(Guard(CastPlan { shape: ks, g: g.to_vec(), elems, tiles, rows: p.rows[..1].to_vec() }));
    }
    if ks.bk > 0 {
        return kr::plan(ks, w, g).map(Guard);
    }
    let mut wp = Wiped(vec![0i128; 2 * w.len()]);
    for (t, tile) in w.chunks(n).enumerate() {
        wp.0[2 * t * n..(2 * t + 1) * n].copy_from_slice(tile);
    }
    let mut gp = Wiped(Vec::with_capacity(2 * g.len()));
    for &v in g {
        gp.0.push(v);
        gp.0.push(v);
    }
    let p = Guard(kr::plan(CastShape { bk: 1, ..ks }, &wp.0, &gp.0)?);
    let mut out =
        Guard(CastPlan { shape: ks, g: g.to_vec(), elems: Vec::with_capacity(w.len()), tiles: Vec::with_capacity(g.len()), rows: p.rows.clone() });
    for tile in p.elems.chunks(n).step_by(2) {
        out.elems.extend_from_slice(tile);
    }
    for t in p.tiles.iter().step_by(2) {
        out.tiles.push(t.clone());
    }
    Ok(out)
}

/// The cast cells of `w` on the per-tile grid `g`; refuses a floor group
/// whose `row_nz`, or active `e_floor`, is off the trace's `(e_floor, nz)`.
fn cast_cells<C: Cells + ?Sized>(l: &LayerCastLayout, w: &[i128], g: &[i64], want: (&[i32], &[u8]), o: &mut C) -> Result<(), String> {
    let s = l.shape;
    let ks = CastShape { n_c: s.n_c, bk: s.bk + s.rbits - s.fl_bits, rbits: s.fl_bits, limbs: s.limbs };
    let mut p = plan_padded(ks, w, g)?;
    let (fl, nz) = want;
    let off = |(r, (&e, &z)): (&Row, (&i32, &u8))| r.row_nz != i128::from(z) || (z == 1 && r.e_floor != i128::from(e));
    if p.rows.len() != fl.len() || fl.len() != nz.len() || p.rows.iter().zip(fl.iter().zip(nz)).any(off) {
        return Err(err(format!("{:?}: e_floor or row_nz off the trace", l.site)));
    }
    at_floor_flags(&mut p);
    let m24 = (1i128 << 24) - 1;
    let col = |c: LCol| l.need(c);
    let (el, tl) = (&p.elems, &p.tiles);
    put_it(o, col(LCol::Code)?, el.iter().map(|e| i128::from(e.c)))?;
    put_it(o, col(LCol::Oh)?, el.iter().map(|e| e.oh))?;
    match s.limbs {
        Limbs::One => {
            put_it(o, col(LCol::LTop)?, el.iter().map(|e| e.l))?;
            put_it(o, col(LCol::HTop)?, el.iter().map(|e| e.h))?;
        }
        Limbs::Two => {
            let neg = |x: usize| tl[p.tile_of(x)].ineg == 1;
            put_it(o, col(LCol::LLo)?, el.iter().enumerate().map(|(x, e)| if neg(x) { e.l } else { e.l & m24 }))?;
            put_it(o, col(LCol::LTop)?, el.iter().enumerate().map(|(x, e)| if neg(x) { e.w + (1 << 23) } else { e.l >> 24 }))?;
            put_it(o, col(LCol::HLo)?, el.iter().map(|e| e.h & m24))?;
            put_it(o, col(LCol::HTop)?, el.iter().map(|e| e.h >> 24))?;
        }
    }
    let two = s.limbs == Limbs::Two;
    let tiles: [(LCol, fn(&Tile) -> i128); 14] = [
        (LCol::Sig, |t| t.sig),
        (LCol::Vb, |t| t.v_b),
        (LCol::Tb, |t| t.t_b),
        (LCol::Sw, |t| t.s_w),
        (LCol::Eb, |t| t.e_b),
        (LCol::Nz, |t| t.nz),
        (LCol::TileMul, |t| t.tile_mul),
        (LCol::Rmo, |t| t.rmo),
        (LCol::Af, |t| t.af),
        (LCol::Am, |t| t.am),
        (LCol::De, |t| t.de),
        (LCol::LbEn, |t| t.lb_en),
        (LCol::AbsVb, |t| t.abs_vb),
        (LCol::Fs, |t| t.fs),
    ];
    for (c, f) in tiles {
        put_it(o, col(c)?, tl.iter().map(f))?;
    }
    put_it(o, col(LCol::L0)?, tl.iter().map(|t| if two { t.l0 & m24 } else { t.l0 }))?;
    if two {
        put_it(o, col(LCol::L1)?, tl.iter().map(|t| t.l0 >> 24))?;
        put_it(o, col(LCol::Ineg)?, tl.iter().map(|t| t.ineg))?;
    }
    put_bs(o, col(LCol::InvVb)?, tl.iter().map(|t| B::from(word(t.abs_vb)).inverse().unwrap_or_else(B::zero)))?;
    put_it(o, col(LCol::EFloor)?, p.rows.iter().map(|r| r.e_floor))?;
    put_it(o, col(LCol::RowNz)?, p.rows.iter().map(|r| r.row_nz))?;
    Ok(())
}

struct LegData {
    n: Vec<i128>,
    e: Vec<i64>,
    rnz: Vec<i128>,
    up: Option<Vec<i128>>,
}

impl Scrub for LegData {
    fn scrub(&mut self) {
        scrub_vec(&mut self.n);
        scrub_vec(&mut self.e);
        scrub_vec(&mut self.rnz);
        if let Some(u) = &mut self.up {
            scrub_vec(u);
        }
    }
}

#[derive(Default)]
struct LegW {
    q: Vec<i128>,
    rv: Vec<i128>,
    sv: Vec<i128>,
    qlsb: Vec<i128>,
    meta: Vec<[i128; 8]>,
    trow: Vec<i128>,
    tco: Vec<i128>,
}

#[derive(Default)]
struct NormW {
    legs: Vec<LegW>,
    blk: Vec<[i128; 16]>,
    es: Vec<i128>,
    sel: Vec<Vec<i128>>,
    any: i128,
    e_max: i128,
}

impl Scrub for NormW {
    fn scrub(&mut self) {
        for w in &mut self.legs {
            scrub_vec(&mut w.q);
            scrub_vec(&mut w.rv);
            scrub_vec(&mut w.sv);
            scrub_vec(&mut w.qlsb);
            scrub_vec(&mut w.meta);
            scrub_vec(&mut w.trow);
            scrub_vec(&mut w.tco);
        }
        scrub_vec(&mut self.blk);
        scrub_vec(&mut self.es);
        self.sel.iter_mut().for_each(scrub_vec);
        zero_int(&mut self.any);
        zero_int(&mut self.e_max);
    }
}

fn bi(c: NCol) -> usize {
    BLOCK16.iter().position(|&y| y == c).unwrap_or(usize::MAX)
}

/// The honest group: `e_raw` per block, the floor lift, the tight pick.
fn norm_ref(gs: &GroupShape, d: &[LegData]) -> Result<Guard<NormW>, String> {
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
    let fits = |b: usize, e: i64| {
        (0..d.len()).all(|m| elems(b).all(|x| key(m, mrow(m, x), e).is_some_and(|(sh, row)| q_at(m, x, sh, &row).abs() <= row[3])))
    };
    let active = |b: usize| -> Wiped<(usize, usize)> {
        let live = |m: usize, r: usize| blk_of(m, r) == b && d[m].rnz[r] == 1;
        let rows = |m: usize| 0..1usize << gs.meta_bits(m);
        let n_act = (0..d.len()).map(|m| rows(m).filter(|&r| live(m, r)).count()).sum();
        let mut v = Wiped(Vec::with_capacity(n_act));
        for m in 0..d.len() {
            for r in rows(m).filter(|&r| live(m, r)) {
                v.0.push((m, r));
            }
        }
        v
    };
    for m in 0..d.len() {
        if (0..n).any(|x| d[m].rnz[mrow(m, x)] == 0 && d[m].n[x] != 0) {
            return Err(err(format!("leg {m}: N on an inactive row")));
        }
    }
    let mut e_raw = Wiped(vec![0i64; nblk]);
    let mut has = Wiped(vec![0u8; nblk]);
    for b in 0..nblk {
        let act = active(b);
        let Some(lo) = act.0.iter().map(|&(m, r)| d[m].e[r] + gs.legs[m].mode.sh_min()).max() else {
            continue;
        };
        e_raw.0[b] = (lo..lo + 256).find(|&e| fits(b, e)).ok_or_else(|| format!("block {b}: no exponent"))?;
        has.0[b] = 1;
    }
    let e_max = (0..nblk).filter(|&b| has.0[b] == 1).map(|b| e_raw.0[b]).max();
    let span = brn::FLOOR_SPAN;
    let mut e_blk = Wiped(Vec::with_capacity(nblk));
    for b in 0..nblk {
        e_blk.0.push(if has.0[b] == 1 { e_raw.0[b].max(e_max.unwrap_or(0) - span) } else { 0 });
    }
    let mut out = Guard(NormW::default());
    for m in 0..d.len() {
        let nm = 1usize << gs.meta_bits(m);
        out.legs.push(LegW {
            q: vec![0; n],
            rv: vec![0; n],
            sv: vec![0; n],
            qlsb: vec![0; n],
            meta: vec![[0; 8]; nm],
            trow: vec![0; 1 << (nb + rib)],
            tco: vec![0; 1 << (nb + nj)],
        });
        let w = &mut out.legs[m];
        let mut shs = Wiped(vec![0i64; nm]);
        for r in 0..nm {
            let (sh, row) = key(m, r, e_blk.0[blk_of(m, r)]).ok_or_else(|| err(format!("leg {m} row {r}: no key")))?;
            shs.0[r] = sh;
            let far = sh >= 64;
            w.meta[r] = [row[0], i128::from(far), if far { i128::from(sh - 64) } else { 0 }, row[1], row[2], row[3], row[4], row[5]];
        }
        for x in 0..n {
            let r = mrow(m, x);
            let [_, _, _, s, s_half, qcap, is0, izr] = w.meta[r];
            let q = if izr == 1 { 0 } else { rne(d[m].n[x], shs.0[r]) };
            if q.abs() > qcap {
                return Err(err(format!("leg {m} element {x}: |q| above its cap")));
            }
            let qlsb = q.rem_euclid(2);
            let rv = if izr == 1 { 0 } else { d[m].n[x] - q * s + s_half - qlsb * (1 - is0) };
            let sv = s + is0 - 2 * qlsb - rv;
            if rv < 0 || sv < 0 {
                return Err(err(format!("leg {m} element {x}: a negative remainder")));
            }
            (w.q[x], w.qlsb[x], w.rv[x], w.sv[x]) = (q, qlsb, rv, sv);
        }
    }
    out.blk = vec![[0; 16]; nblk];
    out.es = vec![0; nblk];
    out.sel = vec![vec![0; nblk]; d.len()];
    out.any = i128::from(e_max.is_some());
    out.e_max = e_max.map_or(0, i128::from);
    let half = 1i128 << (gs.w_q - 1);
    let bmo = (0..nblk).find(|&b| has.0[b] == 1 && e_raw.0[b] == e_blk.0[b] && e_max == Some(e_blk.0[b]));
    let trow_at = |m: usize, r: usize| if gs.legs[m].block_meta { r << rib } else { r };
    for b in 0..nblk {
        if has.0[b] == 0 {
            continue;
        }
        let er = e_raw.0[b];
        let eb = e_blk.0[b];
        let act = active(b);
        let mut v = Guard([0i128; 16]);
        v[bi(NCol::BlkNz)] = 1;
        v[bi(NCol::EBlk)] = i128::from(eb);
        v[bi(NCol::Xfl)] = i128::from(eb > er);
        v[bi(NCol::Bmo)] = i128::from(bmo == Some(b));
        v[bi(NCol::Fl)] = i128::from(eb - e_max.unwrap_or(0) + span);
        if eb > er {
            let (m, r) = act.0.iter().copied().find(|&(m, r)| out.legs[m].meta[r][7] == 1).unwrap_or(act.0[0]);
            out.legs[m].trow[trow_at(m, r)] = 1;
            out.sel[m][b] = 1;
        } else if let Some(&(m, r)) = act.0.iter().find(|&&(m, r)| eb - d[m].e[r] == gs.legs[m].mode.sh_min()) {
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
        out.blk[b] = *v;
    }
    Ok(out)
}

fn limb(x: i128, i: usize, last: bool) -> i128 {
    if last {
        x >> (24 * i)
    } else {
        (x >> (24 * i)) & ((1 << 24) - 1)
    }
}

unsafe impl Plain for i128 {}

/// The group cells of `d`; refuses a block whose `blk_nz`, or active
/// `e_blk`, is off the trace's `(e_blk, blk_nz)`.
fn norm_cells<C: Cells + ?Sized>(l: &NormGroupLayout, d: &[LegData], want: (&[i32], &[u8]), o: &mut C) -> Result<(), String> {
    let gs = &l.shape;
    let w = norm_ref(gs, d)?;
    let (eb, bz) = want;
    let (ie, iz) = (bi(NCol::EBlk), bi(NCol::BlkNz));
    let off = |(v, (&e, &z)): (&[i128; 16], (&i32, &u8))| v[iz] != i128::from(z) || (z == 1 && v[ie] != i128::from(e));
    if w.blk.len() != eb.len() || eb.len() != bz.len() || w.blk.iter().zip(eb.iter().zip(bz)).any(off) {
        return Err(err(format!("{:?}: e_blk or blk_nz off the trace", l.site)));
    }
    let n = 1usize << gs.k();
    for (m, (lg, lw)) in l.legs.iter().zip(&w.legs).enumerate() {
        let ls = gs.legs[m];
        let c = |x: NCol| lg.cols.iter().find(|p| p.0 == x).map(|p| p.1).ok_or_else(|| err(format!("column {x:?} absent")));
        if ls.own_q {
            put_it(o, c(NCol::Q)?, lw.q.iter().copied())?;
        }
        put_it(o, c(NCol::QLsb)?, lw.qlsb.iter().copied())?;
        let rc = ls.mode.r_cols();
        for (i, &col) in rc.iter().enumerate() {
            let last = i + 1 == rc.len();
            put_it(o, c(col)?, lw.rv.iter().map(|&x| limb(x, i, last)))?;
        }
        for (i, &col) in ls.mode.s_cols().iter().enumerate() {
            put_it(o, c(col)?, lw.sv.iter().map(|&x| limb(x, i, false)))?;
        }
        if let Some(up) = &d[m].up {
            put_it(o, c(NCol::ULo)?, up.iter().map(|&u| (u + (1i128 << UP_BIAS_LOG)).rem_euclid(1 << UP_STEP_LOG)))?;
        }
        for (j, &col) in NORM_META.iter().enumerate() {
            put_it(o, c(col)?, lw.meta.iter().map(|r| r[j]))?;
        }
        put_it(o, c(NCol::TRow)?, lw.trow.iter().copied())?;
        if ls.tco {
            put_it(o, c(NCol::Tco)?, lw.tco.iter().copied())?;
        }
        if let Some(qo) = lg.q_out {
            put_it(o, qo, (0..n).map(|x| w.legs.iter().map(|v| v.q[x]).sum()))?;
        }
    }
    for (j, &col) in BLOCK16.iter().enumerate() {
        put_it(o, l.need(col)?, w.blk.iter().map(|v| v[j]))?;
    }
    let ne = gs.es_limbs();
    for (i, &col) in ES[..ne].iter().enumerate() {
        put_it(o, l.need(col)?, w.es.iter().map(|&x| limb(x, i, i + 1 == ne)))?;
    }
    put_it(o, l.need(NCol::Any)?, std::iter::once(w.any))?;
    put_it(o, l.need(NCol::EMax)?, std::iter::once(w.e_max))?;
    for (m, a) in l.leg_sel.iter().enumerate() {
        put_it(o, *a, w.sel[m].iter().copied())?;
    }
    Ok(())
}

fn fixed_cells<C: Cells + ?Sized>(l: &FixedLayout, n: &[i128], u: &[i128], o: &mut C) -> Result<(), String> {
    let k = l.shape.k();
    let (sha, qcap) = l.shape.step_a();
    let sh = i64::from(sha);
    let rows = 1usize << k;
    let mut a: Wiped<[i128; 5]> = Wiped(Vec::with_capacity(rows));
    for &nx in &n[..rows] {
        let q = rne(nx, sh);
        if q.abs() > i128::from(qcap) {
            return Err(err("step A: |q| above its cap"));
        }
        let ql = q.rem_euclid(2);
        let r = nx - q * (1 << sh) + (1 << (sh - 1)) - ql;
        let s = (1i128 << sh) - 2 * ql - r;
        if r < 0 || s < 0 {
            return Err(err("step A: a negative remainder"));
        }
        a.0.push([q, ql, r, i128::from(r == 1 << 24), i128::from(s == 1 << 24)]);
    }
    for (j, c) in [FCol::AQ, FCol::AQLsb, FCol::ARLo, FCol::AROne, FCol::ASOne].into_iter().enumerate() {
        if let Ok(at) = l.need(c) {
            put_it(o, at, a.0.iter().map(|v| v[j]))?;
        }
    }
    if let Some(q) = l.q_in {
        put_it(o, q, a.0.iter().map(|v| v[0]))?;
    }
    if let (FixedShape::Vjp { op_frac, .. }, Some(ua)) = (l.shape, l.u) {
        let f = i64::from(op_frac);
        let qcc = 1i128 << (48 - op_frac);
        let m24 = (1i128 << 24) - 1;
        let mut b: Wiped<[i128; 5]> = Wiped(Vec::with_capacity(rows));
        for (x, av) in a.0.iter().enumerate() {
            let v = u[ua.cell_of(k, x)] * av[0];
            let bq = rne(v, f);
            let bl = bq.rem_euclid(2);
            let br = v - bq * (1 << f) + (1 << (f - 1)) - bl;
            let (qh, qt) = ((bq + qcc - bl) / 2, (qcc - bl - bq) / 2);
            if br < 0 || qh < 0 || qt < 0 || qh >> 48 != 0 || qt >> 48 != 0 {
                return Err(err(format!("step B: row {x}")));
            }
            b.0.push([bq, bl, br, qh & m24, qt & m24]);
        }
        for (j, c) in [FCol::BQ, FCol::BQLsb, FCol::BRLo, FCol::BHLo, FCol::BKLo].into_iter().enumerate() {
            put_it(o, l.need(c)?, b.0.iter().map(|v| v[j]))?;
        }
    }
    Ok(())
}

/// 1 trace cast as the host writer reads it: inputs, per-tile grid, trace.
struct CastData<'t> {
    w: Wiped<i128>,
    g: Wiped<i64>,
    t: &'t CastTrace,
}

/// 1 trace group as the host writer reads it: the legs and the trace.
struct NormData<'t> {
    legs: Guard<Vec<LegData>>,
    t: &'t NormTrace,
}

/// 1 fixed arm: `N` and, for a VJP, `u` per row.
struct FixedData {
    n: Wiped<i128>,
    u: Wiped<i128>,
}

fn i128s<T: Copy + Into<i128>>(v: &[T]) -> Wiped<i128> {
    Wiped(v.iter().map(|&x| x.into()).collect())
}

/// The cast inputs of trace `t` on layout `c`: shape, limbs and contiguous
/// floor groups checked by site.
fn cast_data<'t>(l: u32, c: &LayerCastLayout, t: &'t CastTrace) -> Result<CastData<'t>, String> {
    let s = c.shape;
    let b = match s.limbs {
        Limbs::One => 24,
        Limbs::Two => 48,
    };
    let site = format!("{:?}", c.site);
    let at = |why: String| err(format!("layer {l} {}: {why}", t.site));
    if site != t.site {
        return Err(at(format!("at the layout's {site}")));
    }
    if t.rows != 1 << s.rbits || t.k != 1 << (s.n_c + s.bk) || t.tile != 1 << s.n_c || t.b_bits != b {
        return Err(at(format!("{} x {} tile {} B {} off the layout", t.rows, t.k, t.tile, t.b_bits)));
    }
    let gsh = s.rbits - s.fl_bits;
    if t.group.iter().enumerate().any(|(r, &g)| g as usize != r >> gsh) {
        return Err(at(format!("floor groups not 2^{gsh} contiguous rows")));
    }
    if !matches!(c.grid, Grid::Atom(a, _) if a.log_size as usize == s.kb()) {
        return Err(at("the layout grid is not 1 atom cell per tile".into()));
    }
    Ok(CastData { w: i128s(&t.w), g: Wiped(t.grid.iter().map(|&x| i64::from(x)).collect()), t })
}

/// The legs of trace group `t` on layout `nl`; `N1b` takes `gh = q(N1)`
/// from `gh` and must hold `N = gh up` (its atom is `gh`).
fn norm_data<'t>(l: u32, nl: &NormGroupLayout, t: &'t NormTrace) -> Result<NormData<'t>, String> {
    let gs = &nl.shape;
    if t.legs.len() != gs.legs.len() || t.e_blk.len() != 1 << gs.nb || t.blk_nz.len() != 1 << gs.nb {
        return Err(err(format!("layer {l} {}: off the layout's {:?}", t.site, nl.site)));
    }
    let mut legs = Guard(Vec::with_capacity(t.legs.len()));
    for (m, lt) in t.legs.iter().enumerate() {
        let up = lt.up.as_ref().map(|u| u.iter().map(|&x| i128::from(x)).collect());
        if up.is_some() != gs.legs[m].up || lt.n.len() != 1 << gs.k() || lt.e_in.len() != 1 << gs.meta_bits(m) {
            return Err(err(format!("layer {l} {} leg {m}: off the layout", t.site)));
        }
        legs.push(LegData {
            n: lt.n.to_vec(),
            e: lt.e_in.iter().map(|&x| i64::from(x)).collect(),
            rnz: lt.row_nz.iter().map(|&x| i128::from(x)).collect(),
            up,
        });
    }
    Ok(NormData { legs, t })
}

/// `gh` of `N1b`: `q` of the `N1` group; refuses a trace with `N != gh up`.
fn n1b_gh(l: u32, n1: &NormData<'_>, n1_lay: &NormGroupLayout, n1b: &NormData<'_>) -> Result<Wiped<i128>, String> {
    let w = norm_ref(&n1_lay.shape, &n1.legs)?;
    let gh = Wiped(w.legs.first().ok_or_else(|| err("N1 without a leg"))?.q.clone());
    let b = n1b.legs.first().ok_or_else(|| err("N1b without a leg"))?;
    let up = b.up.as_ref().ok_or_else(|| err("N1b without up"))?;
    if gh.0.len() != b.n.len() || (0..b.n.len()).any(|x| gh.0[x] * up[x] != b.n[x]) {
        return Err(err(format!("layer {l} N1b: N off q(N1) up")));
    }
    Ok(gh)
}

/// `N8`, `Vjp4`, `Vjp15` of the trace; refuses a Step A `q` or `d1`, or a
/// Step B `coef2`, off its RNE of the trace inputs.
fn fixed_data(l: u32, lay: &[FixedLayout], tr: &LayerTrace) -> Result<Vec<FixedData>, String> {
    let at = |s: &str, why: &str| err(format!("layer {l} {s}: {why}"));
    let mut out = Vec::with_capacity(lay.len());
    for fl in lay {
        let (sha, _) = fl.shape.step_a();
        let sh = i64::from(sha);
        let d = match (fl.site, fl.shape) {
            (FixedSite::N8, FixedShape::N8 { .. }) => {
                if (0..tr.n8.x.len()).any(|x| rne(tr.n8.x[x], sh) != i128::from(tr.n8.q[x])) {
                    return Err(at("N8", "q off RNE(x / 2^24)"));
                }
                FixedData { n: i128s(&tr.n8.x), u: Wiped(Vec::new()) }
            }
            (FixedSite::N8, _) => return Err(at("N8", "not an N8 shape")),
            (site, FixedShape::N8 { .. }) => return Err(at(&format!("{site:?}"), "an N8 shape")),
            (site, FixedShape::Vjp { op_frac, .. }) => {
                let (v, s) = if site == FixedSite::Vjp4 { (&tr.vjp4, "N4") } else { (&tr.vjp15, "N15") };
                if i64::from(op_frac) != i64::from(v.op_frac) {
                    return Err(at(s, "op frac off the layout"));
                }
                let f = i64::from(op_frac);
                for x in 0..v.dot.len() {
                    let d1 = rne(v.dot[x], sh);
                    if d1 != i128::from(v.d1[x]) || rne(i128::from(v.u[x]) * d1, f) != i128::from(v.coef2[x]) {
                        return Err(at(s, "d1 or coef2 off its RNE"));
                    }
                }
                FixedData { n: i128s(&v.dot), u: i128s(&v.u) }
            }
        };
        if d.n.0.iter().any(|&x| i64::try_from(x).is_err()) {
            return Err(at("fixed", "N above int64"));
        }
        out.push(d);
    }
    Ok(out)
}

struct Dense<'a>(&'a [u64]);

impl CellSource for Dense<'_> {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        if oracle != ORACLE_LAYER_MAIN {
            return B::zero();
        }
        self.0.get(idx as usize).map_or(B::zero(), |&w| B::from(w))
    }
}

fn base_u64(e: &E) -> Option<u64> {
    let c = e.coords();
    (c[1].is_zero() && c[2].is_zero()).then(|| canon(c[0]))
}

fn base_of(e: &E) -> Option<B> {
    let c = e.coords();
    (c[1].is_zero() && c[2].is_zero()).then_some(c[0])
}

/// A row form whose constants all lie in the base field: `Affine::at` on
/// `Dense`, computed in `B` (the same value, no `E` and no allocation).
struct BaseRow {
    c: B,
    atoms: Vec<(AtomSpec, B)>,
    publics: Vec<(usize, Vec<B>)>,
    scaled: Vec<(AtomSpec, usize, Vec<B>)>,
}

impl BaseRow {
    fn of(a: &Affine) -> Option<BaseRow> {
        let mut r = BaseRow { c: base_of(&a.c)?, atoms: Vec::new(), publics: Vec::new(), scaled: Vec::new() };
        for t in &a.terms {
            match t {
                Term::Atom(s, c) => r.atoms.push((*s, base_of(c)?)),
                Term::Public { top, vals } => r.publics.push((*top as usize, vals.iter().map(base_of).collect::<Option<_>>()?)),
                Term::Scaled { col, top, coefs } => r.scaled.push((*col, *top as usize, coefs.iter().map(base_of).collect::<Option<_>>()?)),
            }
        }
        Some(r)
    }

    fn at(&self, o: &[u64], k: usize, x: usize) -> B {
        let cell = |oracle: u32, i: u64| if oracle != ORACLE_LAYER_MAIN { B::zero() } else { o.get(i as usize).map_or(B::zero(), |&w| B::from(w)) };
        let mut v = self.c;
        for (a, c) in &self.atoms {
            v += *c * cell(a.oracle, a.offset + a.cell_of(k, x) as u64);
        }
        for (top, vals) in &self.publics {
            v += vals[x >> (k - top)];
        }
        for (col, top, coefs) in &self.scaled {
            v += coefs[x >> (k - top)] * cell(col.oracle, col.offset + x as u64);
        }
        v
    }
}

/// Writes `val(x)` of every row `x` to `out[x]`; false if a row is off the
/// range (`None`).
fn fill_rows(out: &mut [u32], val: impl Fn(usize) -> Option<u32> + Sync) -> bool {
    const CHUNK: usize = 1 << 16;
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .all(|(c, vs)| vs.iter_mut().enumerate().all(|(j, v)| val(c * CHUNK + j).map(|w| *v = w).is_some()))
}

/// Bins per counting task: each task scans every value and counts only its
/// own slice of the table, so no 2 tasks write the same bin.
const MR_SPAN: usize = 1 << 20;

/// Adds 1 to `cnt[v]` for every `v` of `vals` (each below `cnt.len()`).
fn count_vals(vals: &[u32], cnt: &mut [u64]) {
    cnt.par_chunks_mut(MR_SPAN).enumerate().with_max_len(1).for_each(|(p, c)| {
        let (lo, n) = ((p * MR_SPAN) as u32, c.len() as u32);
        for &v in vals {
            let i = v.wrapping_sub(lo);
            if i < n {
                c[i as usize] += 1;
            }
        }
    });
}

/// What [`range_mults`] counted: rows, rows on the base-field form, ms of
/// the row values.
struct MrRows {
    rows: u64,
    base: u64,
    eval: f64,
}

/// `Mr`: the multiplicities of every range lookup of the layer, by value.
fn range_mults(o: &mut [u64], lay: &LayerBwdLayout) -> Result<MrRows, String> {
    let te = Instant::now();
    let lks: Vec<Lookup> = lb::layers_b3_lookups(lay)?.into_iter().filter(|l| l.tag == TAG_RANGE24).collect();
    let mr = lay.range_mult;
    let mut cnt = Wiped(vec![0u64; 1usize << mr.log_size]);
    let lim = (1u64 << 24).min(cnt.0.len() as u64);
    let total = lks.iter().map(|l| 1usize << l.k).sum::<usize>();
    let mut vals = Wiped(vec![0u32; total]);
    let (mut at, mut base) = (0usize, 0u64);
    {
        let src: &[u64] = o;
        for l in &lks {
            let (k, n) = (l.k, 1usize << l.k);
            let out = &mut vals.0[at..at + n];
            let ok = match l.parts.first().and_then(BaseRow::of) {
                Some(f) => {
                    base += n as u64;
                    fill_rows(out, |x| Some(canon(f.at(src, k, x))).filter(|&v| v < lim).map(|v| v as u32))
                }
                None => fill_rows(out, |x| {
                    let mut w = l.row_at(&Dense(src) as &dyn CellSource, x);
                    let v = w.first().and_then(base_u64).filter(|&v| v < lim).map(|v| v as u32);
                    scrub_vec(&mut w);
                    v
                }),
            };
            if !ok {
                return Err(err(format!("lookup {} off the 24-bit range", l.name)));
            }
            at += n;
        }
    }
    let eval = ms(te);
    count_vals(&vals.0, &mut cnt.0);
    drop(vals);
    let cells = cells_of(o, mr)?;
    if cells.len() != cnt.0.len() || cells.iter().any(|&c| c != 0) {
        return Err(err("range multiplicities already written"));
    }
    cells.copy_from_slice(&cnt.0);
    Ok(MrRows { rows: total as u64, base, eval })
}

/// The atoms the device pack writes, zeroed in the host image.
fn zero_device_atoms(o: &mut [u64], lay: &LayerBwdLayout) -> Result<(), String> {
    if let Some(d) = &lay.div {
        zero_atom(o, d.p)?;
        for c in [DivCol::RLo, DivCol::SLo, DivCol::POne] {
            zero_atom(o, d.col_spec(c).ok_or_else(|| err("division column"))?)?;
        }
    }
    for c in &lay.casts {
        for &(_, a) in &c.cols {
            zero_atom(o, a)?;
        }
        zero_atom(o, c.shift_mult)?;
        zero_atom(o, c.pow_mult)?;
    }
    for f in &lay.fixed {
        for fc in [FCol::AQ, FCol::AQLsb, FCol::ARLo, FCol::AROne, FCol::ASOne] {
            if let Ok(a) = f.need(fc) {
                zero_atom(o, a)?;
            }
        }
    }
    for s in &lay.shift_tables {
        zero_atom(o, s.2)?;
    }
    Ok(())
}

/// The host build times of 1 layer (ms) and how its arms were written.
#[derive(Clone, Copy, Debug, Default)]
struct HostMs {
    trace: f64,
    inputs: f64,
    arms: f64,
    arm_max: f64,
    arm_slow: (usize, &'static str),
    writers: usize,
    par: bool,
    mults: f64,
    mr_eval: f64,
    mr_base: u64,
    tail: f64,
}

/// 1 layer's host state: its layout, stacks, O1 image, fixed inputs and
/// the per-tile grid of each cast (layout order).
struct LayerAdjoints {
    softmax: SoftmaxVjp,
    rope: [RopeVjp; 2],
    rms: zkml_reduction::tv::b3_rms_vjp::VjpPlan,
    swiglu: Option<zkml_reduction::tv::deg5_zc::ZcStatement>,
}

struct LayerHost {
    l: u32,
    op_fracs: [u32; 2],
    d_rows: Vec<u64>,
    lay: LayerBwdLayout,
    stacks: Vec<LayerStack>,
    adjoints: Option<LayerAdjoints>,
    o1: Wiped<u64>,
    fixed_n: Vec<Wiped<u64>>,
    grids: Vec<Wiped<i32>>,
    range_rows: u64,
    ms: f64,
    hm: HostMs,
}

/// 1 writer of the cast, norm or fixed cells.
enum Arm<'a> {
    Cast(&'a LayerCastLayout, &'a CastData<'a>),
    Norm(&'a NormGroupLayout, &'a NormData<'a>),
    Fixed(&'a FixedLayout, &'a [i128], &'a [i128]),
}

impl Arm<'_> {
    /// Every atom the writer may put cells in.
    fn own(&self) -> Vec<AtomSpec> {
        match self {
            Arm::Cast(c, _) => c.cols.iter().map(|p| p.1).collect(),
            Arm::Norm(nl, _) => {
                let mut v: Vec<AtomSpec> = nl.cols.iter().map(|p| p.1).chain(nl.leg_sel.iter().copied()).collect();
                for lg in &nl.legs {
                    v.extend(lg.cols.iter().map(|p| p.1).chain(lg.q_out));
                }
                v
            }
            Arm::Fixed(fl, _, _) => fl.cols.iter().map(|p| p.1).chain(fl.q_in).collect(),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Arm::Cast(..) => "cast",
            Arm::Norm(..) => "norm",
            Arm::Fixed(..) => "fixed",
        }
    }

    fn write<C: Cells + ?Sized>(&self, o: &mut C) -> Result<(), String> {
        match *self {
            Arm::Cast(c, d) => cast_cells(c, &d.w.0, &d.g.0, (&d.t.e_floor, &d.t.row_nz), o),
            Arm::Norm(nl, d) => norm_cells(nl, &d.legs, (&d.t.e_blk, &d.t.blk_nz), o),
            Arm::Fixed(fl, n, u) => fixed_cells(fl, n, u, o),
        }
    }
}

static SHARED_WARN: std::sync::Once = std::sync::Once::new();

/// The arm cells: with `par`, 1 task per writer over disjoint views, largest
/// first (in order if 2 writers share a cell); the first failure in order
/// wins. Returns the slowest writer (ms, index) and whether the writers ran
/// apart.
fn arm_cells(arms: &[Arm<'_>], o: &mut [u64], par: bool) -> Result<(f64, usize, bool), String> {
    if par {
        let owns: Vec<Vec<AtomSpec>> = arms.iter().map(Arm::own).collect();
        if let Some(vs) = views(o, &owns)? {
            let mut jobs: Vec<(usize, View<'_>)> = vs.into_iter().enumerate().collect();
            jobs.sort_by_key(|(i, _)| std::cmp::Reverse(owns[*i].iter().map(|a| 1u64 << a.log_size).sum::<u64>()));
            let mut out: Vec<(usize, Result<f64, String>)> = jobs
                .into_par_iter()
                .with_max_len(1)
                .map(|(i, mut v)| {
                    let t = Instant::now();
                    (i, arms[i].write(&mut v).map(|()| ms(t)))
                })
                .collect();
            out.sort_by_key(|p| p.0);
            let mut slowest = (0.0f64, 0usize);
            for (i, r) in out {
                let t = r?;
                if t > slowest.0 {
                    slowest = (t, i);
                }
            }
            return Ok((slowest.0, slowest.1, true));
        }
        SHARED_WARN.call_once(|| eprintln!("[B3L] 2 arm writers share an O1 cell: the arm cells are built in order"));
    }
    for a in arms {
        a.write(o)?;
    }
    Ok((0.0, 0, false))
}

/// The host state of trace `tr`: every input from the trace, every arm
/// cell from those inputs, each refused by site where it is off the trace.
fn host_build(tr: &LayerTrace, par: bool, rope_tables: Option<&RopeTables>) -> Result<LayerHost, String> {
    let mut hm = HostMs::default();
    let tk = Instant::now();
    let l = u32::try_from(tr.layer).map_err(|_| err(format!("layer trace {}", tr.layer)))?;
    tr.check_nano_map().map_err(|e| err(format!("layer {l}: trace off the Nano layer map: {e}")))?;
    let op = |s: &str, f: i32| u32::try_from(f).map_err(|_| err(format!("layer {l} {s}: op frac {f}")));
    let op_fracs = [op("N4", tr.vjp4.op_frac)?, op("N15", tr.vjp15.op_frac)?];
    if tr.op_fracs.normed != tr.vjp4.op_frac || tr.op_fracs.n1 != tr.vjp15.op_frac {
        return Err(err(format!("layer {l}: the VJP op fracs differ from the step's")));
    }
    let d_rows: Vec<u64> = tr.div.d.to_vec();
    let cols = tr.div.e.len() / d_rows.len().max(1);
    let sums = tr.div.e.chunks(cols).map(|c| c.iter().try_fold(0u64, |a, &x| a.checked_add(x)));
    if sums.zip(&d_rows).any(|(s, &d)| s != Some(d)) {
        return Err(err(format!("layer {l} L12: a row sum D off its numerators")));
    }
    let lay = lb::layers_b3_layout_ops(l, &d_rows, op_fracs)?;
    lay.check()?;
    let stacks = lb::layers_b3_stacks(&lay)?;
    if lay.casts.len() != tr.casts.len() || lay.norms.len() != tr.norms.len() || lay.fixed.len() != 3 {
        return Err(err(format!("layer {l}: trace arms off the layout")));
    }
    let dl = lay.div.as_ref().ok_or_else(|| err(format!("layer {l}: no L12 division")))?;
    let casts = lay.casts.iter().zip(&tr.casts).map(|(c, t)| cast_data(l, c, t)).collect::<Result<Vec<_>, _>>()?;
    let norms = lay.norms.iter().zip(&tr.norms).map(|(nl, t)| norm_data(l, nl, t)).collect::<Result<Vec<_>, _>>()?;
    let fixed = fixed_data(l, &lay.fixed, tr)?;
    let n1b = tr.norms.iter().position(|g| g.site == "N1b").ok_or_else(|| err(format!("layer {l}: no N1b")))?;
    let n1 = tr.norms.iter().position(|g| g.site == "N1").ok_or_else(|| err(format!("layer {l}: no N1")))?;
    let gh = n1b_gh(l, &norms[n1], &lay.norms[n1], &norms[n1b])?;
    let grids: Vec<Wiped<i32>> = tr.casts.iter().map(|c| Wiped(c.grid.to_vec())).collect();
    hm.trace = ms(tk);
    let tk = Instant::now();
    let mut o1 = Wiped(vec![0u64; O1_CELLS]);
    put_it(&mut o1.0[..], dl.e, tr.div.e.iter().map(|&v| i128::from(v)))?;
    {
        let dw = Guard(div_pr::witness(dl, &tr.div.e, &d_rows)?);
        for (a, v) in &dw.cols {
            put_bs(&mut o1.0[..], *a, v.iter().copied())?;
        }
    }
    for (c, d) in lay.casts.iter().zip(&casts) {
        put_it(&mut o1.0[..], c.w, d.w.0.iter().copied())?;
        if let Grid::Atom(ga, g0) = c.grid {
            put_it(&mut o1.0[..], ga, d.g.0.iter().map(|&g| i128::from(g) - i128::from(g0)))?;
        }
    }
    for (i, (nl, d)) in lay.norms.iter().zip(&norms).enumerate() {
        for (m, (lg, g)) in nl.legs.iter().zip(d.legs.iter()).enumerate() {
            let a = lg.n.first().and_then(|m| m.1.first()).copied().ok_or_else(|| err("a norm leg without its N atom"))?;
            match &g.up {
                Some(_) if i == n1b && m == 0 => put_it(&mut o1.0[..], a, gh.0.iter().copied())?,
                Some(_) => return Err(err(format!("layer {l} {}: an up leg off N1b", d.t.site))),
                None => put_it(&mut o1.0[..], a, g.n.iter().copied())?,
            }
            if let (Some(ua), Some(u)) = (lg.up, &g.up) {
                put_it(&mut o1.0[..], ua, u.iter().copied())?;
            }
            put_it(&mut o1.0[..], lg.e_in.0, g.e.iter().map(|&x| i128::from(x - lg.e_in.1)))?;
            put_it(&mut o1.0[..], lg.rnz, g.rnz.iter().copied())?;
        }
    }
    for (fl, f) in lay.fixed.iter().zip(&fixed) {
        put_it(&mut o1.0[..], fl.n, f.n.0.iter().copied())?;
        if let Some(ua) = fl.u {
            put_it(&mut o1.0[..], ua, f.u.0.iter().copied())?;
        }
    }
    drop(gh);
    hm.inputs = ms(tk);
    let tk = Instant::now();
    let mut arms = Vec::with_capacity(casts.len() + norms.len() + fixed.len());
    arms.extend(lay.casts.iter().zip(&casts).map(|(c, d)| Arm::Cast(c, d)));
    arms.extend(lay.norms.iter().zip(&norms).map(|(nl, d)| Arm::Norm(nl, d)));
    arms.extend(lay.fixed.iter().zip(&fixed).map(|(fl, f)| Arm::Fixed(fl, f.n.0.as_slice(), f.u.0.as_slice())));
    let slow;
    (hm.arm_max, slow, hm.par) = arm_cells(&arms, &mut o1.0, par)?;
    hm.arm_slow = (slow, arms.get(slow).map_or("", Arm::kind));
    hm.writers = arms.len();
    drop(arms);
    hm.arms = ms(tk);
    drop((casts, norms));
    let tk = Instant::now();
    let mr = range_mults(&mut o1.0, &lay)?;
    let range_rows = mr.rows;
    (hm.mults, hm.mr_eval, hm.mr_base) = (ms(tk), mr.eval, mr.base);
    let tk = Instant::now();
    let adjoints = if let Some(tables) = rope_tables {
        let spec = SoftmaxVjp::nano(&lay).map_err(|r| err(r.why))?;
        // The image holds the full L12 probability and N7 quotient
        // before the device pack rebuilds the L12 column.
        let cols = spec.auxiliary(|at, i| B::from(o1.0[at.offset as usize + i]));
        for (at, col) in [spec.q, spec.prefix, spec.previous].into_iter().zip(&cols) {
            put_bs(&mut o1.0[..], at, col.iter().copied())?;
        }
        let rope = [RopeVjp::nano(&lay, true).map_err(|r| err(r.why))?, RopeVjp::nano(&lay, false).map_err(|r| err(r.why))?];
        for rv in &rope {
            let cols = rv.auxiliary(tables, |at, i| B::from(o1.0[at.offset as usize + i]));
            for (at, col) in rv.aux.into_iter().zip(&cols) {
                put_bs(&mut o1.0[..], at, col.iter().copied())?;
            }
        }
        let rms = zkml_reduction::tv::b3_rms_vjp::VjpPlan::new(&lay).map_err(|r| err(r.why))?;
        for unit in &rms.units {
            let cols = unit.auxiliary(|at, i| B::from(o1.0[at.offset as usize + i]));
            for (at, col) in [unit.x, unit.products].into_iter().zip(&cols) {
                put_bs(&mut o1.0[..], at, col.iter().copied())?;
            }
        }
        Some(LayerAdjoints { softmax: spec, rope, rms, swiglu: None })
    } else {
        None
    };
    zero_device_atoms(&mut o1.0, &lay)?;
    let fixed_n = fixed.iter().map(|f| Wiped(f.n.0.iter().map(|&v| v as i64 as u64).collect())).collect();
    hm.tail = ms(tk);
    Ok(LayerHost { l, op_fracs, d_rows, lay, stacks, adjoints, o1, fixed_n, grids, range_rows, ms: 0.0, hm })
}

/// The host state of trace `tr` (layer `tr.layer`).
fn host_layer(tr: &LayerTrace, par: bool, rope_tables: Option<&RopeTables>) -> Result<LayerHost, String> {
    let t0 = Instant::now();
    let mut h = host_build(tr, par, rope_tables)?;
    h.ms = ms(t0);
    Ok(h)
}

/// `host_layer`; with `parity`, also built in order and byte-compared.
fn host_layer_checked(tr: &LayerTrace, par: bool, parity: bool, rope_tables: Option<&RopeTables>) -> Result<LayerHost, String> {
    let h = host_layer(tr, par, rope_tables)?;
    if parity && h.hm.par {
        let s = host_layer(tr, false, rope_tables)?;
        let same_n = s.fixed_n.len() == h.fixed_n.len() && s.fixed_n.iter().zip(&h.fixed_n).all(|(a, b)| a.0 == b.0);
        let same_g = s.grids.len() == h.grids.len() && s.grids.iter().zip(&h.grids).all(|(a, b)| a.0 == b.0);
        if s.o1.0 != h.o1.0 || s.range_rows != h.range_rows || s.d_rows != h.d_rows || !same_n || !same_g {
            return Err(err(format!("layer {}: the parallel host witness differs from the serial one", h.l)));
        }
        println!("[B3L] layer {}: PARITY parallel = serial host witness ({O1_CELLS} O1 cells, {} range rows)", h.l, h.range_rows);
    }
    Ok(h)
}

// ---- Host states built ahead of the device loop

/// The builders (`ZKML_LAYERS_B3_PREP`) and the switches of the host side.
#[derive(Clone, Copy, Debug)]
struct PrepCfg {
    workers: usize,
    threads: usize,
    ahead: u32,
    par: bool,
    pinned: bool,
    parity: bool,
}

impl PrepCfg {
    fn from_env() -> PrepCfg {
        let cpus = rayon::current_num_threads();
        let mut c = PrepCfg { workers: 2, threads: (cpus * 3 / 4).max(2), ahead: 3, par: true, pinned: true, parity: false };
        if let Ok(v) = std::env::var(LAYERS_B3_PREP_VAR) {
            let f: Vec<Option<usize>> = v.split(',').map(|x| x.trim().parse().ok()).collect();
            if let Some(&Some(w)) = f.first() {
                c.workers = w.clamp(1, lb::LAYERS_B3_N as usize);
            }
            if let Some(&Some(t)) = f.get(1) {
                c.threads = t.clamp(1, 512);
            }
            if let Some(&Some(a)) = f.get(2) {
                c.ahead = a.clamp(1, lb::LAYERS_B3_N as usize) as u32;
            }
        }
        c.ahead = c.ahead.max(c.workers as u32);
        let off = |k: &str| std::env::var(k).ok().as_deref() == Some("0");
        c.par = !off(LAYERS_B3_PAR_ARMS_VAR);
        c.pinned = !off(LAYERS_B3_PINNED_VAR);
        c.parity = parity_enabled();
        c
    }
}

#[cfg(any(test, feature = "test-support"))]
fn parity_enabled() -> bool {
    std::env::var(LAYERS_B3_PARITY_VAR).ok().as_deref() == Some("1")
}

/// Parity double-builds need a test-support build; elsewhere the var is ignored.
#[cfg(not(any(test, feature = "test-support")))]
fn parity_enabled() -> bool {
    static WARN: std::sync::Once = std::sync::Once::new();
    if std::env::var_os(LAYERS_B3_PARITY_VAR).is_some() {
        WARN.call_once(|| eprintln!("[B3L] {LAYERS_B3_PARITY_VAR} ignored: parity check needs a test-support build"));
    }
    false
}

/// Built host states by layer, at most `ahead` layers past the device loop;
/// each builder takes its layer's trace and drops it once built.
struct Prep {
    st: Mutex<PrepSt>,
    cv: Condvar,
    cfg: PrepCfg,
    rope_tables: Option<RopeTables>,
    traces: Mutex<Vec<Option<LayerTrace>>>,
}

struct PrepSt {
    next: u32,
    taken: u32,
    stop: bool,
    ready: Vec<Option<Result<LayerHost, String>>>,
}

impl Prep {
    fn new(cfg: PrepCfg, traces: Vec<LayerTrace>, rope_tables: Option<RopeTables>) -> Prep {
        let ready = (0..lb::LAYERS_B3_N).map(|_| None).collect();
        let traces = Mutex::new(traces.into_iter().map(Some).collect());
        Prep { st: Mutex::new(PrepSt { next: 0, taken: 0, stop: false, ready }), cv: Condvar::new(), cfg, traces, rope_tables }
    }

    fn wait<'a>(&self, g: std::sync::MutexGuard<'a, PrepSt>) -> std::sync::MutexGuard<'a, PrepSt> {
        self.cv.wait(g).unwrap_or_else(|e| e.into_inner())
    }

    /// 1 builder: the next layer inside the window, in layer order, until all
    /// are built or the loop stops; a failed layer stops the layers after it.
    fn work(&self, pool: &rayon::ThreadPool) {
        loop {
            let l = {
                let mut g = lock(&self.st);
                loop {
                    if g.stop || g.next >= lb::LAYERS_B3_N {
                        return;
                    }
                    if g.next < g.taken + self.cfg.ahead {
                        break;
                    }
                    g = self.wait(g);
                }
                g.next += 1;
                g.next - 1
            };
            let (par, parity) = (self.cfg.par, self.cfg.parity);
            let tr = lock(&self.traces).get_mut(l as usize).and_then(Option::take);
            let h = match tr {
                Some(tr) => pool
                    .install(|| catch_unwind(AssertUnwindSafe(|| host_layer_checked(&tr, par, parity, self.rope_tables.as_ref()))))
                    .unwrap_or_else(|_| Err(err(format!("layer {l}: the host witness build panicked")))),
                None => Err(err(format!("layer {l}: no staged trace"))),
            };
            let mut g = lock(&self.st);
            g.stop |= h.is_err();
            g.ready[l as usize] = Some(h);
            self.cv.notify_all();
        }
    }

    /// Layer `l` once built, and the ms the device loop waited for it.
    fn take(&self, l: u32) -> (Result<LayerHost, String>, f64) {
        let t = Instant::now();
        let mut g = lock(&self.st);
        loop {
            if let Some(h) = g.ready[l as usize].take() {
                g.taken = l + 1;
                self.cv.notify_all();
                return (h, ms(t));
            }
            if g.stop && g.next <= l {
                return (Err(err(format!("layer {l}: the host witness builders stopped"))), ms(t));
            }
            g = self.wait(g);
        }
    }

    fn halt(&self) {
        lock(&self.st).stop = true;
        self.cv.notify_all();
    }
}

/// Stops the builders when the device loop ends: normal exit, `?` or unwind.
struct Halt<'a>(&'a Prep);

impl Drop for Halt<'_> {
    fn drop(&mut self) {
        self.0.halt();
    }
}

// ---- Masks from the attempt seed

fn space(l: u32, j: u32) -> u32 {
    lb::LAYERS_B3_PRF.0 + lb::LAYERS_B3_PRF_STRIDE * l + j
}

/// `w mod p` into cell `at`; a mask cell is written once.
fn put_cell(o: &mut [u64], at: u64, w: u64) -> Result<(), String> {
    let c = o.get_mut(at as usize).ok_or_else(|| err(format!("mask cell {at} off its oracle")))?;
    let w = w % P;
    if *c != 0 && *c != w {
        return Err(err(format!("mask cell {at} rewritten with another value")));
    }
    *c = w;
    Ok(())
}

fn put_masks(o: &mut [u64], lay: &ZcLayout, m: &ZcMasks) -> Result<(), String> {
    if lay.oracle != ORACLE_LAYER_MAIN {
        return Err(err(format!("arm masks on oracle {}", lay.oracle)));
    }
    for (b, &at) in m.blocks.iter().zip(&lay.blocks) {
        for (i, x) in b.iter().enumerate() {
            put_cell(o, at + i as u64, canon(*x))?;
        }
    }
    for (h, &at) in m.homes.iter().zip(&lay.homes) {
        for (i, x) in h.iter().enumerate() {
            put_cell(o, at + i as u64, canon(*x))?;
        }
    }
    Ok(())
}

/// 1 arm's masks from the attempt seed (space = the arm's PRF id).
fn arm_masks(seed: &GpuSeed, plan: &ZcPlan, nf: usize, space: u32) -> Result<Guard<ZcMasks>, String> {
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

/// The division and arm masks and the `m_0` homes of layer `l` on O1.
fn layer_masks(
    seed: &GpuSeed,
    l: u32,
    lay: &LayerBwdLayout,
    read_slots: &[LayerCastReadSlot],
    o: &mut [u64],
) -> Result<Wiped<u64>, String> {
    if let Some(d) = &lay.div {
        let st = d.statement()?;
        let plan = st.resolve().map_err(|r| err(r.why))?;
        let m = arm_masks(seed, &plan, st.nf, space(l, 0))?;
        put_masks(o, &st.layout, &m)?;
    }
    let arms = lay.arms(&Skip::default())?;
    if arms.len() as u32 + 1 > lb::LAYERS_B3_PRF_M0 {
        return Err(err(format!("layer {l}: {} arms past the PRF spaces", arms.len())));
    }
    for (j, a) in arms.iter().enumerate() {
        let plan = a.st.zc.resolve().map_err(|r| err(r.why))?;
        let m = arm_masks(seed, &plan, a.st.zc.nf, space(l, 1 + j as u32))?;
        put_masks(o, &a.st.zc.layout, &m)?;
    }
    let homes: Vec<_> = read_slots.iter().map(|s| s.home)
        .chain(read_slots.iter().filter_map(|s| s.tile_home)).collect();
    let n = 4 * homes.len();
    let w = Wiped(seed.msc_masks_in(space(l, lb::LAYERS_B3_PRF_M0), 0, 0, n).map_err(|e| err(format!("m_0 homes: {e:?}")))?);
    if w.0.len() != n {
        return Err(err(format!("m_0 homes: {} words, want {n}", w.0.len())));
    }
    for (i, &h) in homes.iter().enumerate() {
        for r in 0..4 {
            put_cell(o, h + r as u64, w.0[4 * i + r])?;
        }
    }
    Ok(w)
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

fn ft_mask_words(s: &LayerStack) -> Result<usize, String> {
    let degs = ft_degs(s.k(), s.depth)?;
    Ok(degs.iter().map(|d| 3 * (d + 1)).sum::<usize>() + 3 * (4 + 4 * s.depth) + 6 * s.n_trees() + 6)
}

/// The R-B, R-F and R-C cells of 1 stack; adds its `c_u` into `csum`.
fn fill_ft(o3: &mut [u64], s: &LayerStack, words: &[u64], csum: &mut [B; 3]) -> Result<(), String> {
    let (g, k, depth, t) = (&s.geom, s.k(), s.depth, s.n_trees());
    let mut it = words.iter();
    let mut next = || it.next().copied().ok_or_else(|| err("FT mask words short"));
    for (f, &d) in ft_degs(k, depth)?.iter().enumerate() {
        let at = g.round_cell(f as u64);
        for e in 0..=d {
            for c in 0..3 {
                put_cell(o3, at + cell_in_block(d, e, c)? as u64, next()?)?;
            }
        }
    }
    for lv in 0..(2 + depth) as u64 {
        for h in 0..if lv < 2 { 2 } else { 4 } {
            for c in 0..3 {
                put_cell(o3, g.group_cell(lv, h) + c, next()?)?;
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
                put_cell(o3, g.rc_cell(k, u, w, c), x)?;
            }
        }
    }
    for lv in 0..2 {
        for c in 0..3 {
            put_cell(o3, g.rc_group_cell(k, lv) + c, next()?)?;
        }
    }
    Ok(())
}

/// Oracle 3 of layer `l`: every stack's FT masks; the `c_u` of the LogUp
/// and of the LogUp* stacks each sum to 0 (the last tree of each group
/// takes the rest).
fn layer_ft_masks(seed: &GpuSeed, l: u32, stacks: &[LayerStack], o3: &mut [u64]) -> Result<(), String> {
    for star in [false, true] {
        let mut csum = Guard([B::zero(); 3]);
        let mut last = None;
        for (j, s) in stacks.iter().enumerate().filter(|(_, s)| s.star() == star) {
            let n = ft_mask_words(s)?;
            let words = Wiped(seed.msc_masks_in(space(l, lb::LAYERS_B3_PRF_FT), j as u32, 0, n).map_err(|e| err(format!("FT masks {j}: {e:?}")))?);
            if words.0.len() != n {
                return Err(err(format!("FT masks {j}: {} words, want {n}", words.0.len())));
            }
            fill_ft(o3, s, &words.0, &mut csum)?;
            last = Some(s);
        }
        if let Some(s) = last {
            for c in 0..3u64 {
                let at = s.geom.rc_cell(s.k(), s.n_trees() as u64 - 1, 0, c) as usize;
                o3[at] = canon(B::from(o3[at]) - csum[c as usize]);
            }
        }
    }
    Ok(())
}

// ---- The masked FT stack through the e1ft callback

unsafe extern "C" {
    fn zkml_e1ft_prove_masked(inp: *const MftIn, tx: *const MftTx, stream: *mut c_void, st: *mut MftStats) -> i32;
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
fn stack(ch: &mut Blake3Chain, inp: &MftIn, s: &LayerStack, out: &LayerOut) -> Result<(FtmStackProof, FtmStackOut, MftStats), String> {
    let mut chv = ch.clone();
    let (pr, st) = run_ft(ch, inp)?;
    let bad: RefCell<Option<String>> = RefCell::new(None);
    let leaf = |u: usize, z: &[E]| {
        s.leaf(out, u, z).unwrap_or_else(|e| {
            bad.borrow_mut().get_or_insert(e);
            FtmLeaf { public: Public::Num(E::zero()), private_const: E::zero(), private_terms: Vec::new() }
        })
    };
    let o = verify_ft_stack_masked(s.n_trees(), s.depth, &s.geom, &pr, &leaf, &mut chv)
        .map_err(|r| err(format!("stack depth {} self-verify: {}: {}", s.depth, r.name, r.why)))?;
    let leaf_err = bad.borrow_mut().take();
    if let Some(e) = leaf_err {
        return Err(err(format!("stack depth {} leaf: {e}", s.depth)));
    }
    if chv.digest() != ch.digest() {
        return Err(err(format!("stack depth {}: host chain differs from the device chain", s.depth)));
    }
    Ok((pr, o, st))
}

/// Device copy of `h` rows of `w` words, pitches in words.
///
/// # Safety
/// Both spans hold every row the pitches and `h` name.
unsafe fn copy_rows(dst: *mut u64, dp: usize, src: *const u64, sp: usize, w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Ok(());
    }
    // SAFETY: the caller checked every row of both spans.
    let rc = unsafe { cudaMemcpy2DAsync(dst as *mut c_void, dp * 8, src as *const c_void, sp * 8, w * 8, h, MEMCPY_D2D, null_mut()) };
    // SAFETY: synchronizes stream 0; no pointer arguments.
    let ran = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 || ran != 0 {
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        return Err(err(format!("device row copy refused (rc={rc}, sync={ran})")));
    }
    Ok(())
}

/// LogUp* leaves of 1 stack: the denominators of `dens` at `gamma`, the
/// numerators as the `q` of `nums` at zero challenges (`q = -part 0`).
#[allow(clippy::too_many_arguments)]
fn star_pair(
    s: &LayerStack,
    dens: &[Lookup],
    d_slot: u32,
    d_buf: &A17DevBuf<u64>,
    nums: &[Lookup],
    n_slot: u32,
    n_buf: &A17DevBuf<u64>,
    gamma: E,
) -> Result<A17DevBuf<u64>, String> {
    let nl = s.n_trees() << s.depth;
    let pa = LeafPlanDev::new(dens, &[], &[d_slot])?;
    let pb = LeafPlanDev::new(nums, &[], &[n_slot])?;
    if pa.nleaf() as usize != nl || pb.nleaf() as usize != nl {
        return Err(err(format!("LogUp* stack depth {}: {} and {} leaves for {nl}", s.depth, pa.nleaf(), pb.nleaf())));
    }
    let mut a = A17DevBuf::<u64>::alloc(LEAF_WORDS * nl, true)?;
    let mut b = A17DevBuf::<u64>::alloc(LEAF_WORDS * nl, true)?;
    let zero = LuChal { gamma: E::zero(), mu: E::zero(), beta: E::zero() };
    eval_logup_leaves_gpu(&pa, &[d_buf], &LuChalDev::from_host(&LuChal { gamma, ..zero })?, &mut a)?;
    eval_logup_leaves_gpu(&pb, &[n_buf], &LuChalDev::from_host(&zero)?, &mut b)?;
    // SAFETY: `a` and `b` hold `nl` leaves of 6 words; 3-word rows of each.
    unsafe { copy_rows(a.as_mut_ptr(), LEAF_WORDS, b.as_ptr().wrapping_add(3), LEAF_WORDS, 3, nl) }?;
    drop(b);
    Ok(a)
}

/// The leaves of 1 stack on the device, tree-major (6 words each).
fn stack_leaves(s: &LayerStack, out: &LayerOut, o1: &A17DevBuf<u64>, o2: &A17DevBuf<u64>) -> Result<A17DevBuf<u64>, String> {
    let star = |i: usize| out.stars.get(i).ok_or_else(|| err(format!("cast {i} without its LogUp* site")));
    match &s.trees {
        LayerTrees::LogUp { lookups, tables } => {
            let (plan, leaves) = layer_leaves_gpu(lookups, tables, o1, &out.lu)?;
            if plan.nleaf() as usize != s.n_trees() << s.depth {
                return Err(err(format!("stack depth {}: {} leaves for {} trees", s.depth, plan.nleaf(), s.n_trees())));
            }
            Ok(leaves)
        }
        LayerTrees::Code(sites) => {
            let dens = sites
                .iter()
                .map(|&i| Ok(Lookup { name: "b3l_code_den", k: s.depth, tag: 0, parts: vec![Affine::atom(star(i)?.code)] }))
                .collect::<Result<Vec<_>, String>>()?;
            let nums = sites
                .par_iter()
                .map(|&i| {
                    let st = star(i)?;
                    if st.k != s.depth {
                        return Err(err(format!("cast {i} of 2^{} codes in a depth-{} stack", st.k, s.depth)));
                    }
                    let (e1, e2) = (eq_all(&st.rho1), eq_all(&st.rho2));
                    let neg: Vec<E> = e1.iter().zip(&e2).map(|(&a, &b)| -(st.b1 * a + st.b2 * b)).collect();
                    let t = Term::Public { top: s.depth as u32, vals: Arc::new(neg) };
                    Ok(Lookup { name: "b3l_code_num", k: s.depth, tag: 0, parts: vec![Affine { c: E::zero(), terms: vec![t] }] })
                })
                .collect::<Result<Vec<_>, String>>()?;
            star_pair(s, &dens, ORACLE_LAYER_MAIN, o1, &nums, ORACLE_LAYER_MAIN, o1, out.gamma_star)
        }
        LayerTrees::Y(sites) => {
            let cv = Arc::new((0..256u64).map(|c| E::from_base(B::from(c))).collect::<Vec<E>>());
            let mut dens = Vec::with_capacity(sites.len());
            let mut nums = Vec::with_capacity(sites.len());
            for &i in sites {
                let st = star(i)?;
                let t = Term::Public { top: 8, vals: cv.clone() };
                dens.push(Lookup { name: "b3l_y_den", k: 8, tag: 0, parts: vec![Affine { c: E::zero(), terms: vec![t] }] });
                let mut terms = Vec::with_capacity(6);
                for (base, b) in [(st.y1, st.b1), (st.y2(), st.b2)] {
                    for j in 0..3 {
                        let a = AtomSpec { oracle: ORACLE_LAYER_CAST_Y, offset: base + j as u64 * 256, log_size: 8 };
                        terms.push(Term::Atom(a, b * <E as ChallengeField>::basis(j)));
                    }
                }
                nums.push(Lookup { name: "b3l_y_num", k: 8, tag: 0, parts: vec![Affine { c: E::zero(), terms }] });
            }
            star_pair(s, &dens, ORACLE_LAYER_MAIN, o1, &nums, ORACLE_LAYER_CAST_Y, o2, out.gamma_star)
        }
    }
}

fn gpu_claim(c: &LinClaim<E>) -> Result<GLinClaim<E>, String> {
    let terms = c
        .terms
        .iter()
        .map(|t| {
            let x = match t.oracle {
                ORACLE_LAYER_MAIN => 0,
                ORACLE_LAYER_CAST_Y => 1,
                lb::ORACLE_LAYERS_B3_FT => 2,
                o => return Err(err(format!("claim term on oracle {o}"))),
            };
            Ok(GLinTerm { x, offset: t.offset, log_size: t.log_size, point: t.point.clone(), coef: t.coef })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GLinClaim { terms, value: c.value })
}

// ---- Forgeries (test-support builds only)

#[cfg(any(test, feature = "test-support"))]
fn tamper_kinds() -> Vec<String> {
    std::env::var(LAYERS_B3_TAMPER_VAR).map(|v| v.split(',').map(str::to_string).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

/// Forgeries need a test-support build; elsewhere the variable is ignored.
#[cfg(not(any(test, feature = "test-support")))]
fn tamper_kinds() -> Vec<String> {
    static WARN: std::sync::Once = std::sync::Once::new();
    if std::env::var_os(LAYERS_B3_TAMPER_VAR).is_some() {
        WARN.call_once(|| eprintln!("[B3L] {LAYERS_B3_TAMPER_VAR} ignored: forged sections need a test-support build"));
    }
    Vec::new()
}

fn layer_forge(kinds: &[String], l: u32) -> LayerForge {
    let mut f = LayerForge::default();
    if l as usize != LAYERS_B3_FORGE_LAYER {
        return f;
    }
    if kinds.iter().any(|k| k == "y1_shift") {
        f.y1_shift = Some((0, 0x7F, 0x80, E::from_base(B::from(12_345u64))));
        eprintln!("[B3L] NEGATIVE CONTROL y1_shift: layer {l} cast 0 Y1[0x7F] += t, Y1[0x80] -= t; only the star balance can refuse it");
    }
    if kinds.iter().any(|k| k == "m0_clear") {
        f.m0_clear = true;
        eprintln!("[B3L] NEGATIVE CONTROL m0_clear: layer {l} m_0 reads sent without their masks; only the C2' opening can refuse it");
    }
    f
}

fn bump(x: Option<&mut E>, what: &str) -> Result<(), String> {
    *x.ok_or_else(|| err(format!("forge {what}: absent")))? += E::one();
    Ok(())
}

fn forge(w: &LayersB3Wire, kind: &str) -> Result<LayersB3Wire, String> {
    let mut w = w.clone();
    let x = w.layers.get_mut(LAYERS_B3_FORGE_LAYER).ok_or_else(|| err("forge: no layer 3"))?;
    match kind {
        "root_o1" => x.roots[0][7] ^= 1,
        "root_o3" => x.roots[1][7] ^= 1,
        "root_mask" => x.roots[2][7] ^= 1,
        "o2_root" => x.pf.o2_root[5] ^= 1,
        "opening" => {
            let n = x.opening.len();
            if n == 0 {
                return Err(err("forge opening: empty"));
            }
            x.opening[n / 2] ^= 1;
        }
        "arm" => bump(x.pf.casts.get_mut(0).and_then(|z| z.rounds.get_mut(3)).and_then(|r| r.get_mut(1)), kind)?,
        "norm_arm" => bump(x.pf.norms.get_mut(5).and_then(|z| z.rounds.get_mut(1)).and_then(|r| r.get_mut(1)), kind)?,
        "ft" => bump(x.stacks.first_mut().and_then(|s| s.broots.get_mut(0)).map(|r| &mut r[0]), kind)?,
        "ft_star" => bump(x.stacks.last_mut().and_then(|s| s.broots.get_mut(0)).map(|r| &mut r[0]), kind)?,
        "m0" => bump(x.pf.m0_reads.get_mut(2), kind)?,
        "d_rows" => *x.d_rows.get_mut(0).ok_or_else(|| err("forge d_rows: absent"))? += 1,
        other => return Err(err(format!("forge {other}: one of {LAYERS_B3_FORGERIES:?}"))),
    }
    Ok(w)
}

// ---- The section

#[derive(Clone, Copy, Debug, Default)]
struct LayerMs {
    witness: f64,
    wait: f64,
    masks: f64,
    upload: f64,
    pack: f64,
    o3: f64,
    commit: f64,
    arms: f64,
    o2_build: f64,
    o2_commit: f64,
    m0: f64,
    check: f64,
    verify: f64,
    leaves: f64,
    ft: f64,
    open: f64,
    total: f64,
}

impl LayerMs {
    fn add(&mut self, o: &LayerMs) {
        self.witness += o.witness;
        self.wait += o.wait;
        self.masks += o.masks;
        self.upload += o.upload;
        self.pack += o.pack;
        self.o3 += o.o3;
        self.commit += o.commit;
        self.arms += o.arms;
        self.o2_build += o.o2_build;
        self.o2_commit += o.o2_commit;
        self.m0 += o.m0;
        self.check += o.check;
        self.verify += o.verify;
        self.leaves += o.leaves;
        self.ft += o.ft;
        self.open += o.open;
        self.total += o.total;
    }
}

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// H2D of `src` into the head of `dst`: with `pinned`, through the wiped
/// pinned staging ring (pageable if the ring refuses), else pageable.
fn upload(dst: &mut A17DevBuf<u64>, src: &[u64], pinned: bool) -> Result<(), String> {
    if !pinned {
        return dst.upload_prefix(src);
    }
    if src.len() > dst.len() {
        return Err(err(format!("upload of {} words into {}", src.len(), dst.len())));
    }
    if src.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(src);
    // SAFETY: `dst` holds at least `src.len()` words; `src` is live.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(dst.as_mut_ptr() as *mut c_void, src.as_ptr() as *const c_void, bytes, null_mut(), 1)
    };
    if rc != 0 {
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        return Err(err(format!("pinned H2D of {bytes} B refused (rc={rc})")));
    }
    Ok(())
}

/// How the device loop gets its host state up: the staging and where the
/// uploaded O1 image goes to be scrubbed off the device loop's thread.
struct Up<'a> {
    pinned: bool,
    retire: &'a mpsc::Sender<Wiped<u64>>,
}

/// A layer after its producer commitments are fixed, before consumer
/// points are chosen. The commitments drop before their device buffers.
struct CommittedLayer {
    t0: Instant,
    l: u32,
    op_fracs: [u32; 2],
    d_rows: Vec<u64>,
    lay: LayerBwdLayout,
    stacks: Vec<LayerStack>,
    adjoints: Option<LayerAdjoints>,
    range_rows: u64,
    hm: HostMs,
    tm: LayerMs,
    pms: PackMs,
    wgrad_operands: Vec<WgradOperand>,
    read_slots: Vec<LayerCastReadSlot>,
    read_masks: Option<SecretVec<[B; 4]>>,
    dgrad: Option<DgradLayer>,
    o1c: GpuCommitment<'static>,
    o3c: GpuCommitment<'static>,
    mc: GpuCommitment<'static>,
    o1: A17DevBuf<u64>,
    o3: A17DevBuf<u64>,
}

impl CommittedLayer {
    fn roots(&self) -> [[u8; 32]; 3] {
        [self.o1c.root(), self.o3c.root(), self.mc.root()]
    }
}

fn commit_layer(
    seed: &'static GpuSeed,
    h: LayerHost,
    wait: f64,
    with_wgrads: bool,
    floor_pad: Option<&[B; 4]>,
    h6_homes: Option<&[[B; 4]; H6_TIES]>,
    head_tail_homes: Option<&[[B; 4]; HEAD_TAIL_TIES]>,
    interlayer: Option<&InterlayerRun>,
    attention: Option<&AttentionNumeratorRun>,
    row_scales: Option<&[[B; 4]; ROW_SCALE_VALUES]>,
    mlp_up: Option<&MlpUpRun>,
    dgrad: Option<&DgradProver<'_>>,
    forward_operands: bool,
    gate_codes: Option<&[u8]>,
    up: &Up<'_>,
) -> Result<CommittedLayer, String> {
    let t0 = Instant::now();
    let LayerHost { l, op_fracs, d_rows, lay, mut stacks, mut adjoints, o1: mut host, fixed_n, grids, range_rows, ms: wit_ms, hm } = h;
    let lf = lb::layers_b3_field(l);
    let mut tm = LayerMs { witness: wit_ms, wait, ..LayerMs::default() };
    let dgrad_plan = dgrad.map(|dgrad| dgrad.plan(&lay)).transpose()?;
    if dgrad_plan.is_some() && !with_wgrads {
        return Err(err("layer dgrad reductions require the composed read schedule"));
    }
    let (wgrad_operands, read_slots) = if with_wgrads {
        let (operands, default_slots) = nano_layer_wgrad_slots(&lay).map_err(|e| err(e.why))?;
        let slots = dgrad_plan.as_ref().map_or(default_slots, |plan| plan.slots.clone());
        stacks = lb::layers_b3_stacks_for_reads_ex(&lay, &slots, gate_codes.is_some())?;
        (operands, slots)
    } else {
        (Vec::new(), layer_cast_read_slots(&lay, &[])?)
    };

    let tk = Instant::now();
    if let Some(codes) = gate_codes {
        let a = adjoints.as_mut().ok_or_else(|| err("SwiGLU requires the extended layer proof"))?;
        let counts = swiglu::multiplicities(codes).map_err(|r| err(r.why))?;
        let values = swiglu::Branch::Up.table();
        let derivatives = swiglu::Branch::Gate.table();
        put_bs(&mut host.0[..], swiglu::GATE_CODE, codes.iter().map(|&code| B::from(u64::from(code))))?;
        put_bs(&mut host.0[..], swiglu::SILU, codes.iter().map(|&code| values[usize::from(code)]))?;
        put_bs(&mut host.0[..], swiglu::SILU_PRIME, codes.iter().map(|&code| derivatives[usize::from(code)]))?;
        put_bs(&mut host.0[..], swiglu::MULTIPLICITIES, counts.iter().map(|&count| B::from(count)))?;
        a.swiglu = Some(swiglu::statement(&lay).map_err(|r| err(r.why))?);
    }
    if let Some(a) = &adjoints {
        for (slot, st) in std::iter::once((lb::LAYERS_B3_PRF_SOFTMAX, &a.softmax.statement))
            .chain(a.rope.iter().enumerate().map(|(i, r)| (lb::LAYERS_B3_PRF_ROPE + i as u32, &r.statement)))
            .chain(a.rms.units.iter().enumerate().map(|(i, r)| (lb::LAYERS_B3_PRF_RMS + i as u32, &r.statement)))
            .chain(a.swiglu.as_ref().map(|st| (lb::LAYERS_B3_PRF_SWIGLU, st)))
        {
            let plan = st.resolve().map_err(|r| err(r.why))?;
            let masks = arm_masks(seed, &plan, st.nf, space(l, slot))?;
            put_masks(&mut host.0, &st.layout, &masks)?;
        }
    }
    let raw_masks = layer_masks(seed, l, &lay, &read_slots, &mut host.0)?;
    let read_masks = if with_wgrads {
        let n_consumers = read_slots.iter().filter(|slot| slot.consumer.is_some()).count();
        let mut groups = SecretVec::with_capacity(2 * n_consumers);
        for consumer in 0..n_consumers {
            let index = read_slots.iter()
                .position(|slot| slot.consumer == Some(consumer) && slot.tile_home.is_some())
                .ok_or_else(|| err(format!("layer {l}: no mask homes for consumer {consumer}")))?;
            let tile = read_slots.len()
                + read_slots[..index].iter().filter(|s| s.tile_home.is_some()).count();
            for i in [index, tile] {
                groups.push(std::array::from_fn(|k| B::from(raw_masks.0[4 * i + k])));
            }
        }
        Some(groups)
    } else {
        None
    };
    drop(raw_masks);
    if let Some(pad) = floor_pad {
        let home = layer_floor_home(&lay).map_err(|r| err(r.why))?;
        for (i, &word) in pad.iter().enumerate() {
            put_cell(&mut host.0, home + i as u64, canon(word))?;
        }
    }
    if let Some(homes) = h6_homes {
        for part in [H6Part::Integer, H6Part::Exponent] {
            let home = part.layer_home(&lay).map_err(|r| err(r.why))?;
            for (i, &word) in homes[part.index()].iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some(homes) = head_tail_homes {
        for (index, words) in homes.iter().enumerate() {
            let home = head_tail_layer_home(&lay, index).map_err(|r| err(r.why))?;
            for (i, &word) in words.iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some(interlayer) = interlayer {
        for (consumer, side, part) in layer_links(l) {
            let home = link_layer_home(&lay, side, part).map_err(|r| err(r.why))?;
            for (i, &word) in interlayer.home(consumer, side, part).iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some(attention) = attention {
        for (head, pad) in attention.layer_pads(l)?.iter().enumerate() {
            let home = layer_mask_offset(&lay, head).map_err(|r| err(r.why))?;
            for (i, &word) in pad.iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some(homes) = row_scales {
        let start = 2 * l as usize;
        for (norm, pad) in homes[start..start + 2].iter().enumerate() {
            let home = layer_row_scale_home(&lay, norm).map_err(|r| err(r.why))?;
            for (i, &word) in pad.iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some(up) = mlp_up {
        let home = mlp_up_layer_home(&lay).map_err(|r| err(r.why))?;
        for (i, &word) in up.pad(l)?.iter().enumerate() {
            put_cell(&mut host.0, home + i as u64, canon(word))?;
        }
    }
    if forward_operands {
        use zkml_reduction::tv::b3_forward_operands::{b3_home, HOMES_PER_LAYER};
        for index in 0..HOMES_PER_LAYER {
            let home = b3_home(&lay, index).map_err(|r| err(r.why))?;
            for (i, word) in crate::tv::bwd_engine::forward_operand_pad(l, index)?.into_iter().enumerate() {
                put_cell(&mut host.0, home + i as u64, canon(word))?;
            }
        }
    }
    if let Some((dgrad, plan)) = dgrad.zip(dgrad_plan.as_ref()) {
        dgrad.write_o1_masks(l, plan, &mut host.0)?;
    }
    if host.0[O1_CELLS - O1_PAD_CELLS..].iter().any(|&x| x != 0) {
        return Err(err(format!("layer {l}: the O1 pad cells [2^26 - 2^17, 2^26) are not 0")));
    }
    tm.masks = ms(tk);

    let tk = Instant::now();
    let mut o1 = A17DevBuf::<u64>::alloc(O1_CELLS, true)?;
    upload(&mut o1, &host.0, up.pinned)?;
    // A refused send hands `host` back inside the error, scrubbed on drop here.
    let _ = up.retire.send(host);
    let mut fbufs = Vec::with_capacity(fixed_n.len());
    for n in &fixed_n {
        let mut b = A17DevBuf::<u64>::alloc(n.0.len(), true)?;
        upload(&mut b, &n.0, up.pinned)?;
        fbufs.push(b);
    }
    drop(fixed_n);
    let mut gbufs = Vec::with_capacity(grids.len());
    for g in &grids {
        let mut b = A17DevBuf::<i32>::alloc(g.0.len(), true)?;
        b.upload_prefix(&g.0)?;
        gbufs.push(b);
    }
    drop(grids);
    tm.upload = ms(tk);

    let tk = Instant::now();
    let src = LayerPackSrc { fixed_n: fbufs.iter().collect(), norm_shift: true, grids: gbufs.iter().map(Some).collect() };
    let rep = pack_layer_o1_gpu(&lay, &src, &mut o1)?;
    drop(src);
    drop((fbufs, gbufs));
    if let Some(ns) = &rep.norm_shift {
        if ns.n_bad != 0 {
            return Err(err(format!("layer {l}: {} norm rows hold no NormShift tuple", ns.n_bad)));
        }
    }
    tm.pack = ms(tk);
    let pms: PackMs = rep.ms.clone();

    let tk = Instant::now();
    let mut o3h = Wiped(vec![0u64; O3_CELLS]);
    layer_ft_masks(seed, l, &stacks, &mut o3h.0)?;
    let mut o3 = A17DevBuf::<u64>::alloc(O3_CELLS, true)?;
    upload(&mut o3, &o3h.0, up.pinned)?;
    drop(o3h);
    tm.o3 = ms(tk);

    let tk = Instant::now();
    let cfg = |oracle: u32| CommitCfg { layer: lf, oracle, salted: true, zk: true, zk_e: true };
    // SAFETY: `o1` holds the 2^26 canonical O1 cells and outlives the commit.
    let o1c = unsafe { GpuCommitment::commit_device(seed, o1.as_ptr(), Shape { log_n: O1_LOG_N, log_m: 6 }, cfg(ORACLE_LAYER_MAIN), &Params::SETTLED) }
        .map_err(|e| err(format!("layer {l}: commit O1: {e:?}")))?;
    // SAFETY: `o3` holds the 2^20 canonical oracle-3 cells and outlives the commit.
    let o3c = unsafe { GpuCommitment::commit_device(seed, o3.as_ptr(), Shape { log_n: O3_LOG_N, log_m: 3 }, cfg(lb::ORACLE_LAYERS_B3_FT), &Params::SETTLED) }
        .map_err(|e| err(format!("layer {l}: commit oracle 3: {e:?}")))?;
    let mc = GpuCommitment::commit_zk_mask_e(seed, O1_LOG_N - 6, lf, &Params::SETTLED).map_err(|e| err(format!("layer {l}: commit mask: {e:?}")))?;
    tm.commit = ms(tk);
    Ok(CommittedLayer {
        t0, l, op_fracs, d_rows, lay, stacks, adjoints, range_rows, hm, tm, pms, wgrad_operands, read_slots, read_masks,
        dgrad: dgrad_plan, o1c, o3c, mc, o1, o3,
    })
}

fn prove_adjoint(st: &ZcStatement, o1: &A17DevBuf<u64>, ch: &Blake3Chain) -> Result<ZcProof, String> {
    let st = Kc2HostStatement::from_uniform(st)?;
    let oracles = [ZcDevOracle { oracle: ORACLE_LAYER_MAIN, cells: o1 }];
    Kc2ZcPlanDev::from_host(&st, &oracles)?.prove_to_rust_proof(ch).map(|(pf, _)| pf)
}

/// Proves the arms, O2 reads and FT stacks, then opens the layer commitments.
fn prove_layer(
    base: Blake3Chain,
    seed: &'static GpuSeed,
    h: CommittedLayer,
    wgrad_outputs: Option<&[B3GemmOut]>,
    dgrad_opened: Option<VerifiedDgrads>,
    bridge_claims: Vec<LinClaim<E>>,
    rope_tables: Option<&RopeTables>,
    forge: &LayerForge,
    self_check: bool,
) -> Result<(LayerB3Wire, LayerMs), String> {
    let roots = h.roots();
    let CommittedLayer {
        t0, l, op_fracs, d_rows, lay, stacks, adjoints, range_rows, hm, mut tm, pms, wgrad_operands, read_slots,
        read_masks: _, dgrad, o1, o3, o1c, o3c, mc,
    } = h;
    let lf = lb::layers_b3_field(l);
    let cfg = |oracle: u32| CommitCfg { layer: lf, oracle, salted: true, zk: true, zk_e: true };
    let committed_with_wgrads = !wgrad_operands.is_empty();
    if wgrad_outputs.is_some() != committed_with_wgrads {
        return Err(err(format!("layer {l}: wgrad reductions and committed read schedule differ")));
    }
    let scope = nano_wgrad_scope_rows(Some(l)).map_err(|e| err(e.why))?;
    if dgrad.is_some() != dgrad_opened.is_some() {
        return Err(err(format!("layer {l}: dgrad reductions and committed read schedule differ")));
    }
    let reads = wgrad_outputs.map(|out| {
        if out.len() != scope.len() || *forge != LayerForge::default()
            || wgrad_operands.iter().any(|op| !scope.contains(&op.row))
        {
            return Err(err(format!("layer {l}: incomplete or unsupported wgrad proof inputs")));
        }
        let mut reads = wgrad_operands.iter().map(|op| op.layer_read(&out[op.row - scope.start]).map_err(|e| err(e.why)))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(opened) = &dgrad_opened {
            reads.extend(opened.reads.iter().cloned());
        }
        Ok::<_, String>(reads)
    }).transpose()?;
    let schedule = reads.as_ref()
        .map(|reads| LayerCastReadSchedule::with_compiled_slots(&lay, reads, read_slots.clone()))
        .transpose()?;
    let mut ch = base.clone();
    let rho2 = schedule.is_none().then(|| lb::layers_b3_rho2(&mut ch, &lay));
    let opts = LayerGpuOpts { rho2, self_check, forge: forge.clone() };
    let mut o2c: Option<GpuCommitment<'static>> = None;
    let gp: LayerGpuProof = {
        let mut commit_o2 = |o2: &A17DevBuf<u64>| -> Result<[u8; 32], String> {
            // SAFETY: `o2` holds the 2^21 canonical O2 cells, built and synced.
            let c = unsafe { GpuCommitment::commit_device(seed, o2.as_ptr(), Shape { log_n: O2_LOG_N, log_m: 3 }, cfg(ORACLE_LAYER_CAST_Y), &Params::SETTLED) }
                .map_err(|e| err(format!("layer {l}: commit O2: {e:?}")))?;
            let r = c.root();
            o2c = Some(c);
            Ok(r)
        };
        match &schedule {
            Some(schedule) => prove_layer_bwd_gpu_for_schedule(&mut ch, &lay, &o1, schedule, &opts, &mut commit_o2)?,
            None => prove_layer_bwd_gpu(&mut ch, &lay, &o1, &opts, &mut commit_o2)?,
        }
    };
    let o2c = o2c.ok_or_else(|| err(format!("layer {l}: O2 not committed")))?;
    let pm: ProveMs = gp.ms.clone();
    tm.arms = pm.div + pm.virt + pm.arms;
    tm.o2_build = pm.o2_build;
    tm.o2_commit = pm.o2_root;
    tm.m0 = pm.m0;
    tm.check = pm.check;

    let tk = Instant::now();
    let mut vch = base;
    let out = match &schedule {
        Some(schedule) => verify_layer_bwd_for_schedule(&mut vch, &lay, &gp.pf, schedule),
        None => {
            let r2 = lb::layers_b3_rho2(&mut vch, &lay);
            verify_layer_bwd_at(&mut vch, &lay, &gp.pf, &LAYER_SCOPE, &r2)
        }
    }.map_err(|r| err(format!("layer {l}: arm self-verify: {}", r.why)))?;
    if vch.digest() != ch.digest() || out.lu != gp.lu || out.gamma_star != gp.gamma_star {
        return Err(err(format!("layer {l}: arm chain or LogUp challenges differ from the verifier's")));
    }
    tm.verify = ms(tk);

    let mut prs = Vec::with_capacity(stacks.len());
    let mut souts = Vec::with_capacity(stacks.len());
    let (mut lu_sum, mut star_sum) = (E::zero(), E::zero());
    let mut ft_lines = Vec::with_capacity(stacks.len());
    for s in &stacks {
        let tl = Instant::now();
        let leaves = stack_leaves(s, &out, &o1, &gp.o2)?;
        tm.leaves += ms(tl);
        let tf = Instant::now();
        let g = &s.geom;
        let inp = MftIn {
            t: s.n_trees() as u32,
            depth: s.depth as u32,
            leaves: leaves.as_ptr(),
            slot: o3.as_ptr(),
            slot_cells: lb::LAYERS_B3_FT_SLOT,
            tail: null(),
            tail_cells: 0,
            rb: g.rb,
            rf: g.rf,
            rc: g.rc,
        };
        let (pr, so, st) = stack(&mut ch, &inp, s, &out)?;
        drop(leaves);
        tm.ft += ms(tf);
        let kind = match s.trees {
            LayerTrees::LogUp { .. } => "lu",
            LayerTrees::Code(_) => "code",
            LayerTrees::Y(_) => "y",
        };
        ft_lines.push(format!("{kind}{}:{}t/{:.1}ms", s.depth, s.n_trees(), st.ms_total));
        if s.star() {
            star_sum += so.blinded_sum;
        } else {
            lu_sum += so.blinded_sum;
        }
        prs.push(pr);
        souts.push(so);
    }
    if !lu_sum.is_zero() {
        return Err(err(format!("layer {l}: the blinded LogUp sums do not total 0")));
    }
    if !star_sum.is_zero() {
        if forge.y1_shift.is_none() {
            return Err(err(format!("layer {l}: the blinded LogUp* sums do not total 0")));
        }
        eprintln!("[B3L] NEGATIVE CONTROL y1_shift: layer {l} LogUp* sums off 0 as forged");
    }

    let tk = Instant::now();
    let mut claims = lb::layers_b3_claims(&out, &stacks, &souts);
    claims.extend(bridge_claims);
    let adjoints = if let Some(spec) = adjoints {
        let tables = rope_tables.ok_or_else(|| err("no pinned RoPE tables for the layer openings"))?;
        use zkml_reduction::tv::b3_rms_vjp::{VjpPlan, VjpProof};
        let digest = ch.digest();
        let mut rms_chain = VjpPlan::chain(&digest);
        let first = prove_adjoint(&spec.rms.units[0].statement, &o1, &rms_chain)?;
        zkml_reduction::tv::deg5_zc::verify_deg5_zc(&mut rms_chain, &spec.rms.units[0].statement, &first)
            .map_err(|r| err(r.why))?;
        let second = prove_adjoint(&spec.rms.units[1].statement, &o1, &rms_chain)?;
        let rms = VjpProof { checks: [first, second] };
        claims.extend(spec.rms.verify(&digest, &rms).map_err(|r| err(format!("layer {l}: RMSNorm VJP: {}", r.why)))?);
        let softmax = prove_adjoint(&spec.softmax.statement, &o1, &ch)?;
        claims.extend(spec.softmax.verify(&mut ch, &softmax).map_err(|r| err(format!("layer {l}: softmax VJP: {}", r.why)))?);
        let mut prove_rope = |rv: &RopeVjp| {
            let pf = prove_adjoint(&rv.statement, &o1, &ch)?;
            claims.extend(rv.verify(tables, &lay, &mut ch, &pf).map_err(|r| err(format!("layer {l}: RoPE VJP: {}", r.why)))?);
            Ok::<_, String>(pf)
        };
        let rope = [prove_rope(&spec.rope[0])?, prove_rope(&spec.rope[1])?];
        let swiglu = if let Some(st) = spec.swiglu.as_ref() {
            let proof = prove_adjoint(st, &o1, &ch)?;
            claims.extend(swiglu::verify_products(&mut ch, &lay, &proof).map_err(|r| err(r.why))?);
            Some(proof)
        } else {
            None
        };
        Some(LayerAdjointWire { softmax, rope, rms, swiglu })
    } else {
        None
    };
    if let Some((dgrad, opened)) = dgrad.as_ref().zip(dgrad_opened) {
        dgrad.check_stars(&lay, &out.stars, &opened).map_err(|e| err(e.why))?;
        claims.extend(opened.claims);
    }
    if let Some(outputs) = wgrad_outputs {
        for (i, op) in wgrad_operands.iter().enumerate() {
            let (slot, star) = read_slots.iter().zip(&out.stars)
                .find(|(slot, _)| slot.consumer == Some(i))
                .ok_or_else(|| err(format!("layer {l}: missing cast read for consumer {i}")))?;
            let reduction = &outputs[op.row - scope.start];
            op.check_layer_m0(l, star, op.m0(reduction)).map_err(|e| err(e.why))?;
            op.check_layer_tmul(&lay, slot, reduction).map_err(|e| err(e.why))?;
            let tmul = match op.side {
                WgradOperandSide::A => &reduction.tmul_a_claim,
                WgradOperandSide::B => reduction.tmul_b_claim.as_ref()
                    .ok_or_else(|| err(format!("layer {l}: missing tile multiplier claim for consumer {i}")))?,
            };
            claims.push(tmul.clone());
        }
        claims.sort_by_cached_key(LinClaim::encode);
    }
    if check_forms_in(OpeningKind::Layer, &claims).is_none() {
        return Err(err(format!("layer {l}: claims off the Layer opening forms")));
    }
    if claims.len() as u64 + 3 > N_BOUND_LAYER {
        return Err(err(format!("layer {l}: {} claims past the layer bound", claims.len())));
    }
    let lin = claims.iter().map(gpu_claim).collect::<Result<Vec<_>, _>>()?;
    let none: Vec<Vec<PClaim<E>>> = (0..4).map(|_| Vec::new()).collect();
    let opening = open_layer_lin(&[&o1c, &o2c, &o3c, &mc], &none, &lin, &Params::SETTLED, &mut ch)
        .map_err(|e| err(format!("layer {l}: C2' opening {{1, 2, 3, 4}}: {e:?}")))?;
    tm.open = ms(tk);
    let n_terms: usize = claims.iter().map(|c| c.terms.len()).sum();
    let LayerGpuProof { pf, o2, .. } = gp;
    drop((o2c, o3c, mc, o1c));
    drop((o2, o3, o1));
    tm.total = ms(t0) + tm.wait;
    println!(
        "[B3L] layer {l}: witness {:.1} ms (host, step trace: checks {:.1} inputs {:.1} arms {:.1} ({} writers {}, slowest {:.1}: {} {}) mults {:.1} \
         (eval {:.1}, {range_rows} range rows, {} base-field) tail {:.1}) wait {:.1} masks {:.1} upload {:.1} pack {:.1} (div {:.1} casts {:.1} \
         cast_mults {:.1} fixed {:.1} norm_shift {:.1}) o3 {:.1} commit {:.1} arms {:.1} (div {:.1} virt {:.1} bzc {:.1}) o2 {:.1} \
         o2_commit {:.1} m0 {:.1} check {:.1} self-verify {:.1} leaves {:.1} ft {:.1} [{}] open {:.1} ({} claims, {n_terms} terms, {} B) \
         device-side {:.1} ms",
        tm.witness,
        hm.trace,
        hm.inputs,
        hm.arms,
        hm.writers,
        if hm.par { "apart" } else { "in order" },
        hm.arm_max,
        hm.arm_slow.1,
        hm.arm_slow.0,
        hm.mults,
        hm.mr_eval,
        hm.mr_base,
        hm.tail,
        tm.wait,
        tm.masks,
        tm.upload,
        tm.pack,
        pms.div,
        pms.casts,
        pms.cast_mults,
        pms.fixed,
        pms.norm_shift,
        tm.o3,
        tm.commit,
        tm.arms,
        r1(pm.div),
        r1(pm.virt),
        r1(pm.arms),
        tm.o2_build,
        tm.o2_commit,
        tm.m0,
        tm.check,
        tm.verify,
        tm.leaves,
        tm.ft,
        ft_lines.join(" "),
        tm.open,
        claims.len(),
        opening.len(),
        ms(t0)
    );
    Ok((LayerB3Wire { l, op_fracs, roots, d_rows, pf, stacks: prs, opening, adjoints }, tm))
}

/// Right after the head roots on `t`: the 8 layers in order, each with its
/// roots on `t` and its proof on the layer chain forked there.
pub fn prove(t: &mut Transcript) -> Result<(), String> {
    prove_inner(t, None, None, None)
}

type WgradLayerCallback<'a> =
    dyn FnMut(&LayerBwdLayout, &[[u8; 32]; 3], &[[B; 4]]) -> Result<Vec<B3GemmOut>, String> + 'a;

/// Compose each layer with its seven GEMM reductions in canonical row order.
/// The callback runs after the producer roots and before the O2 commitment.
/// Masks are ordered M0_A, TileMul_A, M0_B, TileMul_B for each row.
pub fn prove_with_wgrads(
    t: &mut Transcript,
    make_wgrads: &mut WgradLayerCallback<'_>,
) -> Result<(), String> {
    prove_inner(t, Some(&mut |lay, roots, homes| Ok((make_wgrads(lay, roots, homes)?, Vec::new()))), None, None)
}

type LayerReductions<'a> =
    dyn FnMut(&LayerBwdLayout, &[[u8; 32]; 3], &[[B; 4]]) -> Result<(Vec<B3GemmOut>, Vec<LinClaim<E>>), String> + 'a;

pub struct LayerGradientHomes<'a> {
    pub floors: &'a [[B; 4]; FLOOR_HEAD],
    pub h6: &'a [[B; 4]; H6_TIES],
    pub head_tail: Option<&'a [[B; 4]; HEAD_TAIL_TIES]>,
    pub interlayer: Option<&'a InterlayerRun>,
    pub attention: Option<&'a AttentionNumeratorRun>,
    pub row_scales: Option<&'a [[B; 4]; ROW_SCALE_VALUES]>,
    pub mlp_up: Option<&'a MlpUpRun>,
    pub forward_operands: bool,
}

/// Add a floor-source closing to each existing layer opening. The caller
/// supplies the pad shared with BR14 before each O1 is committed. After the
/// producer roots are fixed, the callback computes the authenticated claim
/// with the rest of that layer's reductions.
pub fn prove_with_gradient_bridges(
    t: &mut Transcript,
    homes: LayerGradientHomes<'_>,
    make: &mut LayerReductions<'_>,
    dgrad: Option<DgradProver<'_>>,
) -> Result<(), String> {
    prove_inner(t, Some(make), Some(homes), dgrad)
}

fn prove_inner(
    t: &mut Transcript,
    mut make_reductions: Option<&mut LayerReductions<'_>>,
    bridge_homes: Option<LayerGradientHomes<'_>>,
    mut dgrad: Option<DgradProver<'_>>,
) -> Result<(), String> {
    let t_all = Instant::now();
    *lock(&SECTION) = None;
    lock(&FORGED).clear();
    let StagedLayers { layers: traces, rope } = lock(&STAGED).take().ok_or_else(|| err("no staged step trace: bwd_engine::witness stages it"))?;
    let up_fracs = traces.iter().map(|layer|
        u32::try_from(layer.op_fracs.up).map_err(|_| err("invalid forward up fraction"))
    ).collect::<Result<Vec<_>, _>>()?;
    let kinds = tamper_kinds();
    if make_reductions.is_some() && !kinds.is_empty() {
        return Err(err("composed layer wgrads require ordinary proof options"));
    }
    let seed = crate::skel::attempt::seed()?;
    let self_check = std::env::var(LAYERS_B3_SELFCHECK_VAR).ok().as_deref() == Some("1");
    let cfg = PrepCfg::from_env();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .stack_size(zkml_reduction::runtime::WORKER_STACK_BYTES)
        .thread_name(|i| format!("b3l-prep{i}"))
        .build()
        .map_err(|e| err(format!("host witness pool: {e}")))?;
    let rope_tables = if bridge_homes.as_ref().is_some_and(|homes| homes.forward_operands) {
        Some(rope.ok_or_else(|| err("no public RoPE tables staged alongside the layer traces"))?)
    } else {
        None
    };
    let gate_codes = if bridge_homes.as_ref().is_some_and(|homes| homes.forward_operands) {
        Some((0..lb::LAYERS_B3_N).map(crate::tv::bwd_engine::swiglu_gate_codes).collect::<Result<Vec<_>, _>>()?)
    } else {
        None
    };
    let prep = Prep::new(cfg, traces, rope_tables);
    let (retire, retired) = mpsc::channel::<Wiped<u64>>();
    let tg = Instant::now();
    let run = std::thread::scope(|sc| -> Result<(Vec<LayerB3Wire>, LayerMs, f64), String> {
        let (prep, pool) = (&prep, &pool);
        let _halt = Halt(prep);
        let retire = retire;
        for _ in 0..cfg.workers {
            sc.spawn(move || prep.work(pool));
        }
        sc.spawn(move || {
            for b in retired {
                pool.install(move || drop(b));
            }
        });
        let up = Up { pinned: cfg.pinned, retire: &retire };
        let mut layers = Vec::with_capacity(lb::LAYERS_B3_N as usize);
        let mut sum = LayerMs::default();
        let mut first_wait = 0.0;
        for l in 0..lb::LAYERS_B3_N {
            let (h, wait) = prep.take(l);
            if l == 0 {
                first_wait = wait;
            }
            let h = h?;
            let f = layer_forge(&kinds, h.l);
            let floor_pad = bridge_homes.as_ref().map(|homes| &homes.floors[l as usize]);
            let h6_homes = bridge_homes.as_ref().filter(|_| l == 0).map(|homes| homes.h6);
            let head_tail_homes = bridge_homes.as_ref().filter(|_| l == HEAD_TAIL_LAYER).and_then(|homes| homes.head_tail);
            let interlayer = bridge_homes.as_ref().and_then(|homes| homes.interlayer);
            let attention = bridge_homes.as_ref().and_then(|homes| homes.attention);
            let row_scales = bridge_homes.as_ref().and_then(|homes| homes.row_scales);
            let mlp_up = bridge_homes.as_ref().and_then(|homes| homes.mlp_up);
            let forward_operands = bridge_homes.as_ref().is_some_and(|homes| homes.forward_operands);
            let codes = gate_codes.as_ref().map(|codes| &codes[l as usize][..]);
            let committed = commit_layer(seed, h, wait, make_reductions.is_some(), floor_pad, h6_homes, head_tail_homes, interlayer, attention, row_scales, mlp_up, dgrad.as_ref(), forward_operands, codes, &up)?;
            let roots = committed.roots();
            lb::absorb_layer_roots(t, l, &roots);
            let base = lb::layers_b3_chain(t);
            let (outputs, mut bridge_claims) = if let Some(make) = make_reductions.as_mut() {
                let read_masks = committed.read_masks.as_deref()
                    .ok_or_else(|| err(format!("layer {l}: no committed wgrad mask homes")))?;
                let wgrad_masks = &read_masks[..2 * committed.wgrad_operands.len()];
                let (outputs, claims) = make(&committed.lay, &roots, wgrad_masks)?;
                (Some(outputs), claims)
            } else {
                (None, Vec::new())
            };
            let expected = usize::from(floor_pad.is_some()) + H6_TIES * usize::from(h6_homes.is_some())
                + HEAD_TAIL_TIES * usize::from(head_tail_homes.is_some())
                + layer_links(l).count() * usize::from(interlayer.is_some())
                + HEADS_PER_LAYER * usize::from(attention.is_some())
                + 2 * usize::from(row_scales.is_some())
                + usize::from(mlp_up.is_some())
                + (zkml_reduction::tv::b3_forward_operands::PER_LAYER
                    // Gate-code join and B.2 derivative join.
                    + zkml_reduction::tv::b3_normed_operands::PER_LAYER + 2) * usize::from(forward_operands);
            if bridge_claims.len() != expected {
                return Err(err(format!("layer {l}: bridge claims and committed homes differ")));
            }
            if row_scales.is_some() {
                let claim = probability_transpose_claim(&committed.lay, &base.digest()).map_err(|r| err(r.why))?;
                bridge_claims.push(claim);
                let claim = zkml_reduction::tv::b3_local_backward::n1_to_n1b_claim(
                    &committed.lay, &base.digest(), up_fracs[l as usize],
                ).map_err(|r| err(r.why))?;
                bridge_claims.push(claim);
                bridge_claims.extend(zkml_reduction::tv::b3_local_backward::cast_transpose_claims(
                    &committed.lay, &base.digest(),
                ).map_err(|r| err(r.why))?);
            }
            let dgrad_opened = if let Some((dgrad, plan)) = dgrad.as_mut().zip(committed.dgrad.as_ref()) {
                let masks = committed.read_masks.as_deref()
                    .ok_or_else(|| err(format!("layer {l}: no committed dgrad mask homes")))?;
                Some(dgrad.prove_layer(&committed.lay, plan, &roots, &masks[2 * committed.wgrad_operands.len()..])?)
            } else {
                None
            };
            if bridge_homes.as_ref().is_some_and(|homes| homes.forward_operands) {
                bridge_claims.extend(zkml_reduction::tv::b3_local_backward::local_adjoint_claims(
                    &committed.lay, &base.digest(),
                ).map_err(|r| err(r.why))?);
            }
            let (w, tm) = prove_layer(
                base, seed, committed, outputs.as_deref(), dgrad_opened, bridge_claims, prep.rope_tables.as_ref(), &f, self_check,
            )?;
            sum.add(&tm);
            layers.push(w);
        }
        Ok((layers, sum, first_wait))
    });
    let (layers, sum, first_wait) = run?;
    let gpu_ms = ms(tg) - sum.wait;
    if layer_scrub_failures() != 0 || a17_scrub_failures() != 0 {
        return Err(err(format!("device scrub failures: layer {} A17 {}", layer_scrub_failures(), a17_scrub_failures())));
    }
    let wire = LayersB3Wire { layers };
    let mut forged = Vec::new();
    for k in kinds.iter().filter(|k| !LAYERS_B3_WITNESS_FORGERIES.contains(&k.as_str())) {
        let ks: Vec<&str> = if k == "all" { LAYERS_B3_FORGERIES.to_vec() } else { vec![k.as_str()] };
        for k in ks {
            forged.push((k.to_string(), forge(&wire, k)?.encode()));
        }
    }
    *lock(&FORGED) = forged;
    let bytes = wire.encode();
    let open_b: usize = wire.layers.iter().map(|w| w.opening.len()).sum();
    println!(
        "[B3L] prove: {} layers; host witness {:.1} ms waited (layer 0 {first_wait:.1}, later {:.1}; built ahead by {} x {} threads, \
         {} ahead, sum {:.1}, arms {}, upload {}); device loop {gpu_ms:.1} ms: masks {:.1} upload {:.1} \
         pack {:.1} o3 {:.1} commit {:.1} arms {:.1} o2 {:.1} o2_commit {:.1} m0 {:.1} check {:.1} self-verify {:.1} leaves {:.1} ft {:.1} \
         open {:.1}; section {} B (openings {open_b} B); total {:.1} ms; scrub failures 0",
        wire.layers.len(),
        sum.wait,
        sum.wait - first_wait,
        cfg.workers,
        cfg.threads,
        cfg.ahead,
        sum.witness,
        if cfg.par { "apart" } else { "in order" },
        if cfg.pinned { "pinned" } else { "pageable" },
        sum.masks,
        sum.upload,
        sum.pack,
        sum.o3,
        sum.commit,
        sum.arms,
        sum.o2_build,
        sum.o2_commit,
        sum.m0,
        sum.check,
        sum.verify,
        sum.leaves,
        sum.ft,
        sum.open,
        bytes.len(),
        ms(t_all)
    );
    *lock(&SECTION) = Some(bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::tv::bwd_e4m3_ref::{run_b3_backward_traced, synth_fwd_witness_for, Dims, RecipeVer, RunOpts, Step};
    use zkml_reduction::wipe::SecretVec;

    const SEED: u64 = 0xB3_1A7E_0003;
    const LABEL: &[u8] = b"tv.b3l.real-trace.test";

    fn gpu_present() -> bool {
        // SAFETY: no arguments; reports whether a CUDA device answers.
        let has = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
        if !has {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set, no CUDA device");
            eprintln!("TV_B3L_REAL SKIP no CUDA device");
        }
        has
    }

    fn nano_layers() -> Vec<LayerTrace> {
        let w = synth_fwd_witness_for(Dims::NANO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let (_, tr) = run_b3_backward_traced(&w, RunOpts::default()).unwrap();
        tr.layers
    }

    #[test]
    fn b3l_prove_refuses_without_a_staged_trace() {
        clear_staged();
        assert!(!staged());
        let e = stage_layers(Vec::new(), None).unwrap_err();
        assert!(e.contains("0 layer traces staged, 8 owed"), "{e}");
        let e = prove(&mut Transcript::new(LABEL)).unwrap_err();
        assert!(e.contains("no staged step trace"), "{e}");
        eprintln!("TV_B3L_STAGE PASS refusals=2 (empty stage, prove without a trace)");
    }

    /// Layer 3 of a real Nano step trace: named refusals of an off trace,
    /// the device grid source, then the proof, its verifier and 4 forgeries.
    #[test]
    fn b3l_real_trace_layer() {
        if !gpu_present() {
            return;
        }
        let mut layers = nano_layers();
        let e = check_staged(&layers[..7]).unwrap_err();
        assert!(e.contains("7 layer traces staged, 8 owed"), "{e}");
        layers.swap(0, 1);
        let e = check_staged(&layers).unwrap_err();
        assert!(e.contains("layer trace 1 at position 0"), "{e}");
        layers.swap(0, 1);
        check_staged(&layers).unwrap();
        let mut lt = layers.swap_remove(LAYERS_B3_FORGE_LAYER);
        drop(layers);

        let mut host_refused = 0usize;
        let mut expect = |lt: &LayerTrace, want: &str| {
            let e = host_layer(lt, true, None).err().unwrap_or_else(|| panic!("{want}: an off trace was built"));
            assert!(e.contains(want), "{want}: {e}");
            host_refused += 1;
        };
        lt.div.d[0] += 1;
        expect(&lt, "L12: a row sum D off its numerators");
        lt.div.d[0] -= 1;
        lt.op_fracs.normed += 1;
        expect(&lt, "the VJP op fracs differ from the step's");
        lt.op_fracs.normed -= 1;
        let short = SecretVec::new(lt.casts[0].w[1..].to_vec());
        let w0 = std::mem::replace(&mut lt.casts[0].w, short);
        expect(&lt, "trace off the Nano layer map");
        lt.casts[0].w = w0;
        lt.n8.q[0] += 1;
        expect(&lt, "N8: q off RNE(x / 2^24)");
        lt.n8.q[0] -= 1;
        lt.vjp4.d1[0] += 1;
        expect(&lt, "N4: d1 or coef2 off its RNE");
        lt.vjp4.d1[0] -= 1;
        let i1b = lt.norms.iter().position(|g| g.site == "N1b").unwrap();
        lt.norms[i1b].legs[0].n[0] += 1;
        expect(&lt, "N1b: N off q(N1) up");
        lt.norms[i1b].legs[0].n[0] -= 1;
        let i6 = lt.norms.iter().position(|g| g.site == "N6").unwrap();
        let b = lt.norms[i6].blk_nz.iter().position(|&z| z == 1).unwrap();
        lt.norms[i6].e_blk[b] += 1;
        expect(&lt, "e_blk or blk_nz off the trace");
        lt.norms[i6].e_blk[b] -= 1;
        let g = lt.casts[0].row_nz.iter().position(|&z| z == 1).unwrap();
        lt.casts[0].e_floor[g] += 1;
        expect(&lt, "e_floor or row_nz off the trace");
        lt.casts[0].e_floor[g] -= 1;

        let h = host_layer_checked(&lt, true, true, None).unwrap();
        let mut words = 0u64;
        for (c, ct) in h.lay.casts.iter().zip(&lt.casts) {
            let at = c.w.offset as usize;
            assert!(ct.w.iter().enumerate().all(|(i, &x)| h.o1.0[at + i] == word(i128::from(x))), "{}: O1 inputs off the trace", ct.site);
            let Grid::Atom(ga, g0) = c.grid else { panic!("{}: a constant grid", ct.site) };
            let ag = ga.offset as usize;
            let off = |(i, &g): (usize, &i32)| h.o1.0[ag + i] != word(i128::from(g) - i128::from(g0));
            assert!(!ct.grid.iter().enumerate().any(off), "{}: O1 grid atom off the trace", ct.site);
            words += (ct.w.len() + ct.grid.len()) as u64;
        }
        let varied = lt.casts.iter().filter(|c| c.grid.iter().any(|&g| g != c.grid[0])).count();
        assert_eq!(h.op_fracs, [lt.vjp4.op_frac as u32, lt.vjp15.op_frac as u32]);
        assert_eq!(h.d_rows, lt.div.d.to_vec());

        let mut o1 = A17DevBuf::<u64>::alloc(O1_CELLS, true).unwrap();
        o1.upload_prefix(&h.o1.0).unwrap();
        let short = A17DevBuf::<i32>::alloc(1, true).unwrap();
        let n = h.lay.casts.len();
        let mut dev_refused = 0usize;
        for (grids, want) in [
            (Vec::new(), "grid atom without its device grid".to_string()),
            (vec![Some(&short)], format!("1 cast grids for {n} casts")),
            (vec![Some(&short); n], "or device grid 1 words".to_string()),
        ] {
            let src = LayerPackSrc { fixed_n: Vec::new(), norm_shift: false, grids };
            let e = pack_layer_o1_gpu(&h.lay, &src, &mut o1).err().unwrap_or_else(|| panic!("{want}: packed"));
            assert!(e.contains(&want), "{want}: {e}");
            dev_refused += 1;
        }
        drop((o1, short));

        let seed: &'static GpuSeed = Box::leak(Box::new(GpuSeed::fresh().unwrap()));
        let (tx, rx) = mpsc::channel::<Wiped<u64>>();
        let up = Up { pinned: false, retire: &tx };
        let mut tp = Transcript::new(LABEL);
        let committed = commit_layer(seed, h, 0.0, false, None, None, None, None, None, None, None, None, false, None, &up).unwrap();
        lb::absorb_layer_roots(&mut tp, committed.l, &committed.roots());
        let base = lb::layers_b3_chain(&tp);
        let (wire, _) = prove_layer(base, seed, committed, None, None, Vec::new(), &LayerForge::default(), true).unwrap();
        drop(rx);
        let sec = LayersB3Wire::decode(&LayersB3Wire { layers: vec![wire] }.encode()).unwrap();
        let wire = &sec.layers[0];
        let mut tv = Transcript::new(LABEL);
        let sum = lb::verify_layer_at(&mut tv, wire).map_err(|r| r.why).unwrap();
        assert_eq!(tv.digest(), tp.digest(), "prover and verifier transcripts differ");
        assert!(sum.arms > 0 && sum.checked > 0 && sum.m0_reads > 0);

        let mut forged = Vec::new();
        let mut f = wire.clone();
        f.op_fracs[0] += 1;
        forged.push(("op_frac", f));
        let mut f = wire.clone();
        f.d_rows[0] += 1;
        forged.push(("d_rows", f));
        let mut f = wire.clone();
        f.roots[0][7] ^= 1;
        forged.push(("root_o1", f));
        let mut f = wire.clone();
        let mid = f.opening.len() / 2;
        f.opening[mid] ^= 1;
        forged.push(("opening", f));
        for (kind, f) in &forged {
            let r = lb::verify_layer_at(&mut Transcript::new(LABEL), f);
            assert!(r.is_err(), "forged {kind} accepted");
        }
        assert_eq!(layer_scrub_failures(), 0);
        assert_eq!(a17_scrub_failures(), 0);
        eprintln!(
            "TV_B3L_REAL PASS layer {} trace words={words} casts with varied grids={varied}/{n} arms={} m0_reads={} checked={} \
             refusals: host {host_refused}/8 device {dev_refused}/3 forged {}/4",
            wire.l,
            sum.arms,
            sum.m0_reads,
            sum.checked,
            forged.len()
        );
    }
}
