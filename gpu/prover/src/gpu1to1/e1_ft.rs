//! Streamed fraction tree (lane E1, `cuda/e1ft/`) as an AK3 engine entry: the
//! same FT batch proof, end point `z` and transcript events as
//! [`dev_ft_by`], with virtual leaves (level 0 never stored) and stored
//! levels from `LS` up (spec v1.3.2 1.5.3).
//!
//! `ZKML_E1_FT`: unset runs [`dev_ft_by`]; `1` runs the streamed FT; `shadow`
//! runs [`dev_ft_by`] on the chain and the streamed FT on a replay of its
//! events, and fails unless proof, `z` and every event are equal. Any other
//! value is refused by name. No path panics: every failure is a named `Err`.

use crate::gpu1to1::ak3::{E3, Eng};
use crate::gpu1to1::ak3_layer::{Fill, Res, dev_ft_by, of_c, to_c};
use std::ffi::c_void;
use zkml_reduction::fasr_next::field::{B, ChallengeField, canon};
use zkml_reduction::fasr_next::fs::{FsChain, Tag, absorb_ext};
use zkml_reduction::fasr_next::ft::{FtBatchProof, FtLayer};
use zkml_reduction::fasr_next::ft_stack::{StackLayer, StackProof};
use zkml_reduction::fasr_next::range;
use zkml_reduction::fasr_next::tags::{FT_BATCH, FT_CHILDREN, FT_LAYER, FT_ROOTS, SC_CH, SC_ROUND};

/// Stored levels from `LS` (the lane default; level `LS - 1` is the peak).
pub const LS: i32 = 4;
/// Largest depth and batch the byte gates cover; larger batches fall back.
pub const DEPTH_MAX: usize = 26;
pub const NT_MAX: usize = 1024;
const TWMAX: usize = 32;
/// Driver flags: 1 forced h(1) pass, 2 self-check, 4 refuse as if the batch
/// did not fit (test), 8 fail after the build, before any absorb (test),
/// 64 plant scrub failure so Owned holds blocks fail-closed (test).
pub(crate) const FL_NOFIT: i32 = 4;
pub(crate) const FL_FAULT: i32 = 8;
/// 32: the eq tables are built on the device (`ZKML_E1FT_EQDEV=1`), same bytes.
pub(crate) const FL_EQDEV: i32 = 32;
#[cfg(test)]
pub(crate) const FL_SCRUB_FAIL: i32 = 64;
const K_R: u32 = 0;
const K_W: u32 = 1;
const K_Y: u32 = 3;
const K_T: u32 = 4;

/// The virtual leaf source of 1 tree (device columns of `2^depth` entries).
pub(crate) enum Leaf {
    /// Range witness: `p = 1`, `q = c - col[x]`, `c = gamma - b mu`.
    R { c: E3, col: *const u64 },
    /// LogUp* witness: `p = sum_k beta_k eq(r_k, x)`, `q = gamma - col[x]`;
    /// `pts[k] = (beta_k, r_k)`, `r_k` coordinate 0 = bit 0 of `x`.
    W { gamma: E3, col: *const u64, pts: Vec<(E3, Vec<E3>)> },
    /// Table with an E column: `p = col[x]` (3 words per entry), `q = gamma - x`.
    Y { gamma: E3, p: *const u64 },
    /// Tagged range table (1.5.5): `p = m[x]`, `q = gamma - val(x) - mu tag(x)`.
    T { gamma: E3, mu: E3, m: *const u64, rt: u32, widths: Vec<u32> },
}

#[repr(C)]
struct TreeC {
    kind: u32,
    nq: u32,
    c: [u64; 3],
    mu: [u64; 3],
    col: *const u64,
    ycol: *const u64,
    beta: *const u64,
    pts: *const u64,
    rt: u32,
    nw: u32,
    wb: [u32; TWMAX],
    woff: [u64; TWMAX],
}

#[repr(C)]
struct TxC {
    ctx: *mut c_void,
    absorb: extern "C" fn(*mut c_void, u32, *const u64, u64) -> i32,
    challenge: extern "C" fn(*mut c_void, u32, *mut u64) -> i32,
}

/// Device memory of 1 call (bytes): FT work peak, live at the build end,
/// auxiliary inputs (eq tables, descriptors), device used before and peak.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub ft_alloc_peak_b: u64,
    pub build_end_live_b: u64,
    pub aux_b: u64,
    pub used_before_b: u64,
    pub used_peak_b: u64,
    pub dev_total_b: u64,
    pub need_b: u64,
    pub free_b: u64,
    pub held_b: u64,
    pub ls: i32,
    pub bad_tree: i32,
    pub scrub_fail: i32,
    pub scrubbed: i32,
    pub allocs: i32,
    pub released: i32,
}

unsafe extern "C" {
    fn zkml_e1ft_prove(
        n: i32,
        t: i32,
        trees: *const TreeC,
        tx: *const TxC,
        ls: i32,
        flags: i32,
        stream: *mut c_void,
        st: *mut Stats,
    ) -> i32;
}

const TG_ROOTS: u32 = 0;
const TG_BATCH: u32 = 1;
const TG_ROUND: u32 = 2;
const TG_CH: u32 = 3;
const TG_CHILDREN: u32 = 4;
const TG_LAYER: u32 = 5;
const TG_STACK: u32 = 6;
const TG_STACK_LAM: u32 = 7;
const TG_UNSTACK: u32 = 8;

// Statement version 4 tags (spec v1.4.4 11.9b); same bytes as D2's tags.rs.
pub(crate) const FT_STACK: Tag = Tag::new(b"ft/stack");
pub(crate) const FT_STACK_LAM: Tag = Tag::new(b"ft/stack_lam");
pub(crate) const FT_UNSTACK: Tag = Tag::new(b"ft/unstack");
/// Driver flag 16: the stacked batch of statement version 4.
pub(crate) const FL_STACKED: i32 = 16;

/// `ZKML_E1_FT`: 0 off (unset), 1 on, 2 shadow (read once); any other value
/// is an `Err` that names it.
pub(crate) fn mode() -> Res<u8> {
    static M: std::sync::OnceLock<Res<u8>> = std::sync::OnceLock::new();
    M.get_or_init(|| parse_mode(std::env::var("ZKML_E1_FT").ok().as_deref())).clone()
}

pub(crate) fn parse_mode(v: Option<&str>) -> Res<u8> {
    match v {
        None => Ok(0),
        Some("1") => Ok(1),
        Some("shadow") => Ok(2),
        Some(o) => Err(format!("E1FT_BAD_FLAG ZKML_E1_FT={o:?}: only unset, 1 or shadow")),
    }
}

/// `ZKML_E1FT_EQDEV`: device eq tables (read once); default on unless set to `0`.
fn eqdev_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| !std::env::var("ZKML_E1FT_EQDEV").is_ok_and(|v| v == "0"))
}

/// Build provenance of the linked FT kernels.
pub(crate) fn build_tag() -> String {
    format!(
        "nvcc={} ptxas_O={} nvcc_bin={}",
        option_env!("ZKML_E1FT_NVCC").unwrap_or("none"),
        option_env!("ZKML_E1FT_PTXAS_O").unwrap_or("none"),
        option_env!("ZKML_E1FT_NVCC_BIN").unwrap_or("none")
    )
}

struct St<'c, C, F> {
    ch: &'c mut F,
    lie: Option<(usize, [C; 2])>,
    roots: Vec<[C; 2]>,
    layers: Vec<FtLayer<C>>,
    rounds: Vec<Vec<C>>,
    r: Vec<C>,
    z: Vec<C>,
    unstack: Vec<C>,
    bad: Option<String>,
    events: usize,
}

fn e3_at(w: &[u64], i: usize) -> E3 {
    [w[3 * i], w[3 * i + 1], w[3 * i + 2]]
}

/// Rc of a callback that failed: the C driver stops and returns it.
const CB_BAD: i32 = 1;

#[cfg(test)]
pub(crate) static INJECT_EVENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Runs a callback body: an `Err` or a panic is stored in the state and
/// becomes a nonzero rc, so nothing unwinds into C and nothing aborts.
fn cb_run<C: ChallengeField, F: FsChain>(ctx: *mut c_void, body: impl FnOnce(&mut St<'_, C, F>) -> Res<()>) -> i32 {
    let go = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: ctx is the St of this call.
        let st = unsafe { &mut *(ctx as *mut St<'_, C, F>) };
        if st.bad.is_some() {
            return Err("e1 ft: event after a failed event".to_string());
        }
        st.events += 1;
        #[cfg(test)]
        if INJECT_EVENT.load(std::sync::atomic::Ordering::SeqCst) == st.events {
            return Err(format!("e1 ft: injected callback error at event {}", st.events));
        }
        body(st)
    }));
    let e = match go {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => "e1 ft: the chain panicked in a callback".to_string(),
    };
    // SAFETY: as above; the closure has ended.
    let st = unsafe { &mut *(ctx as *mut St<'_, C, F>) };
    st.bad.get_or_insert(e);
    CB_BAD
}

extern "C" fn cb_absorb<C: ChallengeField, F: FsChain>(ctx: *mut c_void, tag: u32, w: *const u64, nw: u64) -> i32 {
    cb_run::<C, F>(ctx, |st| {
        // SAFETY: w holds nw words (the C side); nw = 0 may come with null.
        let w: &[u64] = if nw == 0 || w.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(w, nw as usize) } };
        let e: Vec<C> = (0..w.len() / 3).map(|i| to_c(e3_at(w, i))).collect::<Res<_>>()?;
        match tag {
            TG_ROOTS => {
                let mut roots: Vec<[C; 2]> = e.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
                if let Some((t, r)) = st.lie {
                    *roots.get_mut(t).ok_or("e1 ft: lie index past the roots")? = r;
                }
                absorb_ext(st.ch, FT_ROOTS, &roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
                st.roots = roots;
            }
            TG_ROUND => {
                absorb_ext(st.ch, SC_ROUND, &e);
                st.rounds.push(e);
            }
            TG_CHILDREN => {
                absorb_ext(st.ch, FT_CHILDREN, &e);
                let children = e.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
                st.layers.push(FtLayer { rounds: std::mem::take(&mut st.rounds), children });
            }
            TG_UNSTACK => {
                absorb_ext(st.ch, FT_UNSTACK, &e);
                st.unstack = e;
            }
            _ => return Err(format!("e1 ft: bad absorb tag {tag}")),
        }
        Ok(())
    })
}

extern "C" fn cb_challenge<C: ChallengeField, F: FsChain>(ctx: *mut c_void, tag: u32, out: *mut u64) -> i32 {
    // SAFETY: out holds 3 words.
    unsafe { std::ptr::write_bytes(out, 0, 3) };
    cb_run::<C, F>(ctx, |st| {
        let c = match tag {
            TG_BATCH => C::challenge(st.ch, FT_BATCH),
            TG_STACK => C::challenge(st.ch, FT_STACK),
            TG_STACK_LAM => C::challenge(st.ch, FT_STACK_LAM),
            TG_CH => {
                let r = C::challenge(st.ch, SC_CH);
                st.r.push(r);
                r
            }
            TG_LAYER => {
                let xi = C::challenge(st.ch, FT_LAYER);
                let mut z = vec![xi];
                z.append(&mut st.r);
                st.z = z;
                xi
            }
            _ => return Err(format!("e1 ft: bad challenge tag {tag}")),
        };
        let e = of_c(c);
        // SAFETY: 3 words at out.
        unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), out, 3) };
        Ok(())
    })
}

const P: u64 = 0xFFFF_FFFF_0000_0001;

fn canon3(e: &E3) -> bool {
    e.iter().all(|&w| w < P)
}

/// Why the driver would refuse 1 leaf (the checks of `e1_ft.cu` run()).
fn leaf_refusal(l: &Leaf, depth: usize) -> Option<&'static str> {
    match l {
        Leaf::R { c, col } => (!canon3(c)).then_some("r_c_noncanonical").or(col.is_null().then_some("null_column")),
        Leaf::W { gamma, col, pts } => {
            if col.is_null() {
                Some("null_column")
            } else if pts.is_empty() || pts.len() > 4 {
                Some("w_points_not_1_to_4")
            } else if pts.iter().any(|p| p.1.len() != depth) {
                Some("w_point_length_not_depth")
            } else if !canon3(gamma) || pts.iter().any(|p| !canon3(&p.0) || !p.1.iter().all(canon3)) {
                Some("w_noncanonical")
            } else {
                None
            }
        }
        Leaf::Y { gamma, p } => (!canon3(gamma)).then_some("y_noncanonical").or(p.is_null().then_some("null_column")),
        Leaf::T { gamma, mu, m, rt, widths } => {
            if m.is_null() {
                return Some("null_column");
            }
            if !canon3(gamma) || !canon3(mu) {
                return Some("t_noncanonical");
            }
            if *rt as usize + 1 != depth {
                return Some("t_rt_plus_1_not_depth");
            }
            let blocks = range::region1_blocks(*rt, widths);
            if blocks.len() > TWMAX {
                return Some("t_blocks_over_32");
            }
            let mut end = 0u64;
            for (i, &(b, off)) in blocks.iter().enumerate() {
                let ok = b >= 1
                    && b < *rt
                    && (i == 0 || b < blocks[i - 1].0)
                    && off & ((1u64 << b) - 1) == 0
                    && off + (1u64 << b) <= 1u64 << *rt
                    && (i == 0 || off >= end);
                if !ok {
                    return Some("t_layout");
                }
                end = off + (1u64 << b);
            }
            None
        }
    }
}

/// The named reason the streamed FT does not take this batch, if any: the
/// driver's checks plus the gated maxima ([`DEPTH_MAX`], [`NT_MAX`]).
pub(crate) fn refusal(depth: usize, leaves: &[Leaf]) -> Option<&'static str> {
    if depth < (LS as usize) + 2 {
        return Some("depth_below_ls_plus_2");
    }
    if depth > DEPTH_MAX {
        return Some("depth_over_gated_max");
    }
    if leaves.is_empty() {
        return Some("no_trees");
    }
    if leaves.len() > NT_MAX {
        return Some("trees_over_gated_max");
    }
    let table = |l: &Leaf| matches!(l, Leaf::Y { .. } | Leaf::T { .. });
    if leaves.windows(2).any(|w| table(&w[0]) && !table(&w[1])) {
        return Some("table_before_witness");
    }
    leaves.iter().find_map(|l| leaf_refusal(l, depth))
}

fn tree_c(l: &Leaf, depth: usize, flat: &mut Vec<(Vec<u64>, Vec<u64>)>) -> Option<TreeC> {
    let mut t = TreeC {
        kind: 0,
        nq: 0,
        c: [0; 3],
        mu: [0; 3],
        col: std::ptr::null(),
        ycol: std::ptr::null(),
        beta: std::ptr::null(),
        pts: std::ptr::null(),
        rt: 0,
        nw: 0,
        wb: [0; TWMAX],
        woff: [0; TWMAX],
    };
    match l {
        Leaf::R { c, col } => {
            t.kind = K_R;
            t.c = *c;
            t.col = *col;
        }
        Leaf::W { gamma, col, pts } => {
            if pts.is_empty() || pts.len() > 4 || pts.iter().any(|p| p.1.len() != depth) {
                return None;
            }
            t.kind = K_W;
            t.nq = pts.len() as u32;
            t.c = *gamma;
            t.col = *col;
            let beta: Vec<u64> = pts.iter().flat_map(|p| p.0).collect();
            let rs: Vec<u64> = pts.iter().flat_map(|p| p.1.iter().flat_map(|e| *e)).collect();
            flat.push((beta, rs));
            let (b, r) = flat.last()?;
            t.beta = b.as_ptr();
            t.pts = r.as_ptr();
        }
        Leaf::Y { gamma, p } => {
            t.kind = K_Y;
            t.c = *gamma;
            t.ycol = *p;
        }
        Leaf::T { gamma, mu, m, rt, widths } => {
            if *rt as usize + 1 != depth {
                return None;
            }
            let blocks = range::region1_blocks(*rt, widths);
            if blocks.len() > TWMAX {
                return None;
            }
            t.kind = K_T;
            t.c = *gamma;
            t.mu = *mu;
            t.col = *m;
            t.rt = *rt;
            t.nw = blocks.len() as u32;
            for (i, (b, off)) in blocks.into_iter().enumerate() {
                t.wb[i] = b;
                t.woff[i] = off;
            }
        }
    }
    Some(t)
}

/// A point longer than the tree: `eq(r, x)` over the low `depth` bits with the
/// high bits 0 is `eq(r[..depth], x) prod_{k >= depth} (1 - r_k)` (the
/// `dev_ft_by` fill reads the first `2^depth` entries of `eq(r)`).
pub(crate) fn fit_point<C: ChallengeField>(beta: C, r: &[C], depth: usize) -> Option<(E3, Vec<E3>)> {
    if r.len() < depth {
        return None;
    }
    let mut b = beta;
    for &x in &r[depth..] {
        b = b * (C::one() - x);
    }
    Some((of_c(b), r[..depth].iter().map(|&c| of_c(c)).collect()))
}

/// The streamed FT of 1 batch on the chain (`lie` replaces a root, as in
/// [`dev_ft_by`]). The outer `Err` is a named failure (a callback failed, an
/// unsupported leaf); the inner `Err((rc, stats, events))` is a driver refusal
/// or device fault, with the number of chain events the call made.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_ft_stream<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ls: i32,
    flags: i32,
    ch: &mut F,
) -> Res<Result<(FtBatchProof<C>, Vec<C>, Stats), (i32, Stats, usize)>> {
    if flags & FL_STACKED != 0 {
        return Err("e1 ft: flag 16 needs dev_ft_stacked_stream".to_string());
    }
    Ok(stream_run(eng, depth, leaves, lie, ls, flags, ch)?.map(|(p, z, _, s)| (p, z, s)))
}

/// A stacked FT batch (statement version 4, spec 11.9b (a)): the `T` roots,
/// layers `j = k .. N - 1` (each with `j` messages `[t(0), t(2)]` and 1 child
/// set), and the un-stack values (1 per tree).
#[derive(Clone, Debug)]
pub(crate) struct StackedFt<C> {
    pub ft: FtBatchProof<C>,
    pub unstack: Vec<C>,
}

/// The streamed stacked FT of 1 batch on the chain. Returns the proof and
/// the end point `z_N = (zeta_leaf (depth), zeta_tree (k))`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_ft_stacked_stream<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ls: i32,
    flags: i32,
    ch: &mut F,
) -> Res<Result<(StackedFt<C>, Vec<C>, Stats), (i32, Stats, usize)>> {
    Ok(stream_run(eng, depth, leaves, lie, ls, flags | FL_STACKED, ch)?
        .map(|(ft, z, unstack, s)| (StackedFt { ft, unstack }, z, s)))
}

/// The wire form of a stacked batch (D2 `StackProof`): `ft` holds 1 child set
/// per layer.
pub(crate) fn stack_proof<C: ChallengeField>(s: StackedFt<C>) -> Res<StackProof<C>> {
    let StackedFt { ft, unstack } = s;
    let layers = ft
        .layers
        .into_iter()
        .map(|l| match <[[C; 4]; 1]>::try_from(l.children) {
            Ok([children]) => Ok(StackLayer { rounds: l.rounds, children }),
            Err(c) => Err(format!("E1FT_STACK_SHAPE: {} child sets in a stacked layer", c.len())),
        })
        .collect::<Res<Vec<_>>>()?;
    Ok(StackProof { roots: ft.roots, layers, unstack })
}

/// `zeta_leaf` of the end point `z_N = (zeta_leaf (depth), zeta_tree (k))`.
pub(crate) fn leaf_zeta<C: ChallengeField>(mut z: Vec<C>, depth: usize) -> Res<Vec<C>> {
    if z.len() < depth {
        return Err(format!("E1FT_STACK_SHAPE: end point of {} entries at depth {depth}", z.len()));
    }
    z.truncate(depth);
    Ok(z)
}

/// `ceil(log2 T)`, 0 at `T = 1`.
pub(crate) fn stack_k(t: usize) -> usize {
    if t <= 1 { 0 } else { (usize::BITS - (t - 1).leading_zeros()) as usize }
}

/// The stacked FT of 1 version-4 batch (the hook of `dev_ft_e1`): no
/// fallback exists, so every refusal is a named `Err`.
pub(crate) fn dev_ft_e1_stacked<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(StackedFt<C>, Vec<C>)> {
    if leaves.len() != nt {
        return Err(format!("e1 ft: {} leaf sources for {nt} trees", leaves.len()));
    }
    if let Some(why) = refusal(depth, leaves) {
        return Err(format!("E1FT_STACK_REFUSED reason={why} nt={nt} depth={depth}"));
    }
    match dev_ft_stacked_stream(eng, depth, leaves, lie, LS, 0, ch)? {
        Ok((p, z, s)) => {
            eprintln!(
                "[E1-FT-STACK] nt={nt} k={} depth={depth} ls={LS} ft_alloc_peak_B={} build_end_live_B={} aux_B={} \
                 used_peak_B={} need_B={} free_B={} {}",
                stack_k(nt),
                s.ft_alloc_peak_b,
                s.build_end_live_b,
                s.aux_b,
                s.used_peak_b,
                s.need_b,
                s.free_b,
                build_tag()
            );
            Ok((p, z))
        }
        Err((rc, s, ev)) => {
            if s.scrub_fail != 0 {
                return Err(format!("E1FT_SCRUB_FAIL rc={rc}: {} blocks ({} B) not zero-filled, held", s.scrub_fail, s.held_b));
            }
            Err(format!(
                "E1FT_STACK_FAIL rc={rc} nt={nt} depth={depth} events={ev} tree={} need_B={} free_B={}",
                s.bad_tree, s.need_b, s.free_b
            ))
        }
    }
}

static ENGINE: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
static INFLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static MAX_INFLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
thread_local! {
    static IN_STREAM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The engine keeps process-global device state: 1 stream run at a time.
/// Other threads wait; a re-entry from the same thread is a named `Err`.
struct EngineGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl EngineGuard {
    fn enter() -> Res<Self> {
        if IN_STREAM.with(|f| f.get()) {
            return Err("E1FT_REENTRY: a stream run was started inside a stream run".to_string());
        }
        let g = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
        IN_STREAM.with(|f| f.set(true));
        #[cfg(test)]
        {
            use std::sync::atomic::Ordering::SeqCst;
            let n = INFLIGHT.fetch_add(1, SeqCst) + 1;
            MAX_INFLIGHT.fetch_max(n, SeqCst);
        }
        Ok(Self(g))
    }
}

impl Drop for EngineGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        INFLIGHT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        IN_STREAM.with(|f| f.set(false));
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn stream_run<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ls: i32,
    flags: i32,
    ch: &mut F,
) -> Res<Result<(FtBatchProof<C>, Vec<C>, Vec<C>, Stats), (i32, Stats, usize)>> {
    let flags = if eqdev_on() { flags | FL_EQDEV } else { flags };
    stream_run_raw(eng, depth, leaves, lie, ls, flags, ch)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn dev_ft_stream_exact_flags<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ls: i32,
    flags: i32,
    ch: &mut F,
) -> Res<Result<(FtBatchProof<C>, Vec<C>, Vec<C>, Stats), (i32, Stats, usize)>> {
    stream_run_raw(eng, depth, leaves, lie, ls, flags, ch)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn stream_run_raw<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    depth: usize,
    leaves: &[Leaf],
    lie: Option<(usize, [C; 2])>,
    ls: i32,
    flags: i32,
    ch: &mut F,
) -> Res<Result<(FtBatchProof<C>, Vec<C>, Vec<C>, Stats), (i32, Stats, usize)>> {
    if C::DEGREE != 3 {
        return Err("e1 ft: the FT kernels are GF(p^3) only".to_string());
    }
    let _guard = EngineGuard::enter()?;
    let mut flat = Vec::with_capacity(leaves.len());
    let trees: Vec<TreeC> = leaves
        .iter()
        .map(|l| tree_c(l, depth, &mut flat).ok_or_else(|| "e1 ft: unsupported leaf".to_string()))
        .collect::<Res<_>>()?;
    let mut st = St::<C, F> {
        ch,
        lie,
        roots: Vec::new(),
        layers: Vec::new(),
        rounds: Vec::new(),
        r: Vec::new(),
        z: Vec::new(),
        unstack: Vec::new(),
        bad: None,
        events: 0,
    };
    let tx = TxC { ctx: &mut st as *mut St<'_, C, F> as *mut c_void, absorb: cb_absorb::<C, F>, challenge: cb_challenge::<C, F> };
    let mut stats = Stats::default();
    // SAFETY: trees, the W arrays in `flat` and st outlive the call; the
    // columns are device buffers of 2^depth entries owned by the caller.
    let rc = unsafe {
        zkml_e1ft_prove(
            depth as i32,
            trees.len() as i32,
            trees.as_ptr(),
            &tx,
            ls,
            flags,
            eng.stream().raw(),
            &mut stats,
        )
    };
    drop(flat);
    #[cfg(test)]
    {
        *LAST_STATS.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
    }
    if let Some(b) = st.bad.take() {
        return Err(format!("E1FT_CALLBACK rc={rc} events={}: {b}", st.events));
    }
    if rc != 0 {
        return Ok(Err((rc, stats, st.events)));
    }
    Ok(Ok((FtBatchProof { roots: st.roots, layers: st.layers }, st.z, st.unstack, stats)))
}

#[cfg(test)]
pub(crate) static LAST_STATS: std::sync::Mutex<Option<Stats>> = std::sync::Mutex::new(None);

/// Replays a recorded chain: absorbs must equal the record, squeezes return
/// the recorded coordinates.
#[derive(Default)]
pub(crate) struct Replay {
    pub ev: Vec<(bool, Vec<u8>, Vec<u8>)>,
    pub pos: usize,
    pub first_bad: Option<usize>,
}

fn le8(c: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    for (d, s) in a.iter_mut().zip(c) {
        *d = *s;
    }
    u64::from_le_bytes(a)
}

impl Replay {
    fn next(&mut self, absorb: bool, tag: Tag, bytes: Option<&[u8]>) -> Vec<u8> {
        let i = self.pos;
        self.pos += 1;
        let ok = self.ev.get(i).is_some_and(|e| e.0 == absorb && e.1 == tag.bytes() && bytes.map_or(true, |b| b == e.2));
        if !ok && self.first_bad.is_none() {
            self.first_bad = Some(i);
        }
        self.ev.get(i).map(|e| e.2.clone()).unwrap_or_default()
    }
}

impl FsChain for Replay {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        let _ = self.next(true, tag, Some(payload));
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        let w = self.next(false, tag, None);
        let mut v: Vec<B> = w.chunks_exact(8).map(|c| B::from(le8(c))).collect();
        v.resize(k as usize, B::from(0u64));
        v
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        let w = self.next(false, tag, None);
        w.get(..8).map_or(0, |c| le8(c) % n.max(1))
    }
    fn digest(&self) -> [u8; 32] {
        [0; 32]
    }
}

/// Records every event of the chain it wraps.
pub(crate) struct Rec<'a, F: FsChain> {
    pub inner: &'a mut F,
    pub ev: Vec<(bool, Vec<u8>, Vec<u8>)>,
}

impl<F: FsChain> FsChain for Rec<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.ev.push((true, tag.bytes().to_vec(), payload.to_vec()));
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        let v = self.inner.squeeze_coords(tag, k);
        self.ev.push((false, tag.bytes().to_vec(), v.iter().flat_map(|c| canon(*c).to_le_bytes()).collect()));
        v
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        let j = self.inner.index(tag, n);
        self.ev.push((false, tag.bytes().to_vec(), j.to_le_bytes().to_vec()));
        j
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

pub(crate) fn proof_bytes<C: ChallengeField>(p: &FtBatchProof<C>, z: &[C]) -> Vec<u8> {
    use zkml_reduction::fasr_next::fs::ext_bytes;
    let mut b = Vec::new();
    let mut put = |xs: &[C]| {
        b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
        b.extend_from_slice(&ext_bytes(xs));
    };
    put(&p.roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    for l in &p.layers {
        for r in &l.rounds {
            put(r);
        }
        put(&l.children.iter().flat_map(|c| c.iter().copied()).collect::<Vec<_>>());
    }
    put(z);
    b
}

fn kinds(leaves: &[Leaf]) -> String {
    leaves
        .iter()
        .map(|l| match l {
            Leaf::R { .. } => "R".to_string(),
            Leaf::W { pts, .. } => format!("W{}", pts.len()),
            Leaf::Y { .. } => "Y".to_string(),
            Leaf::T { .. } => "T".to_string(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Shadow check of 1 batch: [`dev_ft_by`] on `ch` (its result is returned)
/// and the streamed FT on a replay of its events; `Err` on any difference.
pub(crate) fn shadow<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    leaves: &[Leaf],
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    let d0 = ch.digest();
    let mut rec = Rec { inner: ch, ev: Vec::new() };
    let (pa, za) = dev_ft_by(eng, nt, depth, fill, lie, &mut rec)?;
    let ev = rec.ev;
    let mut rp = Replay { ev, ..Default::default() };
    let (pb, zb, s) = match dev_ft_stream(eng, depth, leaves, lie, LS, 0, &mut rp)? {
        Ok(v) => v,
        Err((rc, s, _)) => {
            return Err(format!(
                "E1FT_SHADOW_FAIL rc={rc} nt={nt} depth={depth} need_B={} free_B={}",
                s.need_b, s.free_b
            ));
        }
    };
    let (ba, bb) = (proof_bytes(&pa, &za), proof_bytes(&pb, &zb));
    let ok = ba == bb && rp.first_bad.is_none() && rp.pos == rp.ev.len();
    eprintln!(
        "E1FT_SHADOW {} nt={nt} depth={depth} ls={LS} events={} proof_B={} ft_alloc_peak_B={} build_end_live_B={} aux_B={} \
         used_peak_B={} chain0={} {} kinds={}",
        if ok { "EQUAL" } else { "DIFF" },
        rp.ev.len(),
        ba.len(),
        s.ft_alloc_peak_b,
        s.build_end_live_b,
        s.aux_b,
        s.used_peak_b,
        hex8(&d0),
        build_tag(),
        kinds(leaves)
    );
    if !ok {
        return Err(format!(
            "E1FT_SHADOW_DIFF nt={nt} depth={depth}: proof equal {}, first bad event {:?}, events {} of {}",
            ba == bb,
            rp.first_bad,
            rp.pos,
            rp.ev.len()
        ));
    }
    Ok((pa, za))
}

pub(crate) fn hex8(b: &[u8; 32]) -> String {
    b[..4].iter().map(|x| format!("{x:02x}")).collect()
}

/// The 1 line of a batch that [`dev_ft_by`] proves while E1 is on.
pub(crate) fn fallback_line(why: &str, nt: usize, depth: usize, kinds: &str) {
    eprintln!("E1FT_FALLBACK reason={why} nt={nt} depth={depth} kinds={kinds} {}", build_tag());
}

/// The FT of 1 batch: [`dev_ft_by`], the streamed FT, or both ([`mode`]).
/// `leaves[t]` is the source of the same tree `fill` writes.
pub(crate) fn dev_ft_e1<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    leaves: &[Leaf],
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    dev_ft_e1_m(mode()?, 0, eng, nt, depth, leaves, fill, lie, ch)
}

/// [`dev_ft_e1`] with the mode and driver flags given. With E1 on, every
/// batch prints 1 line: `[E1-FT]`, `E1FT_SHADOW` or `E1FT_FALLBACK`. A device
/// refusal before any chain event falls back; after one it is an `Err`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_ft_e1_m<C: ChallengeField, F: FsChain>(
    m: u8,
    flags: i32,
    eng: &Eng,
    nt: usize,
    depth: usize,
    leaves: &[Leaf],
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    if leaves.len() != nt {
        return Err(format!("e1 ft: {} leaf sources for {nt} trees", leaves.len()));
    }
    if m == 0 {
        return dev_ft_by(eng, nt, depth, fill, lie, ch);
    }
    if let Some(why) = refusal(depth, leaves) {
        fallback_line(why, nt, depth, &kinds(leaves));
        return dev_ft_by(eng, nt, depth, fill, lie, ch);
    }
    if m == 2 {
        return shadow(eng, nt, depth, leaves, fill, lie, ch);
    }
    match dev_ft_stream(eng, depth, leaves, lie, LS, flags, ch)? {
        Ok((p, z, s)) => {
            eprintln!(
                "[E1-FT] nt={nt} depth={depth} ls={LS} ft_alloc_peak_B={} build_end_live_B={} aux_B={} used_peak_B={} \
                 need_B={} free_B={} {}",
                s.ft_alloc_peak_b,
                s.build_end_live_b,
                s.aux_b,
                s.used_peak_b,
                s.need_b,
                s.free_b,
                build_tag()
            );
            Ok((p, z))
        }
        Err((rc, s, ev)) => {
            if s.scrub_fail != 0 {
                return Err(format!(
                    "E1FT_SCRUB_FAIL rc={rc}: {} blocks ({} B) not zero-filled, held",
                    s.scrub_fail, s.held_b
                ));
            }
            if ev != 0 {
                return Err(format!("e1 ft: device FT failed after {ev} chain events, rc {rc}, tree {}", s.bad_tree));
            }
            let why = match rc {
                2 => "driver_shape_rc2",
                3 => "noncanonical_column_rc3",
                5 => "cuda_error_rc5",
                7 => "no_device_memory_rc7",
                _ => "driver_rc_other",
            };
            fallback_line(&format!("{why} need_B={} free_B={}", s.need_b, s.free_b), nt, depth, &kinds(leaves));
            dev_ft_by(eng, nt, depth, fill, lie, ch)
        }
    }
}
