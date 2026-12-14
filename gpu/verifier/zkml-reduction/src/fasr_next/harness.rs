//! Malicious-prover harness for the layer slice (tests and `test-support`).
//!
//! A mini prover runs the exact message order of the verifier on ANY witness:
//! a forger feeds it a false witness (`c != Q_f(w)`, a wrong `q` or `sigma`)
//! and computes every message honestly from it, or lies at one named message
//! ([`Cheat`]). Commitments are an oracle ([`Oracle`]): it holds each stacked
//! message and answers an opening by recomputing the MLE (spec 3.2
//! `OraclePcs`; it proves nothing and exists only here). The commitment ids
//! of [`phase1`] are harness-only and must not reach a golden.

use super::cast_exact::*;
use super::cast_table::{code_bits_of, code_tables_payload};
use super::field::{B, ChallengeField, canon, embed, embed_i128, table_mle};
use super::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use super::ft::{FtBatchProof, FtLayer};
use super::range;
use super::requant::{self, ReqInst, pow2, req_legs};
use super::tags::*;
use crate::matmul::EvalClaim;
use crate::wipe::{SecretCols, SecretVec};
use std::collections::HashMap;

pub mod exp_prove;
#[cfg(test)]
mod exp_tests;

pub use exp_prove::{ExpBlockWit, ExpHeadWit, ExpOrder, ExpWitness};

/// The form B1 witness of the next proof on this thread. At statement version
/// 4 the staging passes the real staged witness (no cfg or env switch); tests
/// pass D1's reference (`cast_exact_ref::{b1, mlph}`), honest or planted. The
/// layer verifier shares no code with it.
#[derive(Clone)]
pub struct B1Sim {
    pub cols: crate::cast_exact_ref::b1::B1Cols,
    pub cc: crate::cast_exact_ref::mlph::CastCols,
}

thread_local! {
    static B1_SIM: std::cell::RefCell<Option<B1Sim>> = const { std::cell::RefCell::new(None) };
}

/// Set the form B1 witness for this thread's next proof.
pub fn set_b1_sim(s: Option<B1Sim>) {
    B1_SIM.with(|c| *c.borrow_mut() = s);
}

/// Zero and free this thread's form B1 witness (end of the layer or an abort).
/// A no-op if the thread-local is already gone (its drop scrubbed it).
pub fn clear_b1_sim() {
    let _ = B1_SIM.try_with(|c| *c.borrow_mut() = None);
}

/// This thread holds a form B1 witness.
pub fn b1_sim_is_set() -> bool {
    B1_SIM.with(|c| c.borrow().is_some())
}

/// Run `f` on the witness in place: a clone would be another secret copy.
fn with_b1_sim<R>(f: impl FnOnce(&B1Sim) -> R) -> R {
    B1_SIM.with(|c| f(c.borrow().as_ref().expect("form B1 witness (set_b1_sim)")))
}

/// The B1 columns as field cells while [`phase1_x`] runs: zeroed on every
/// exit; `limbs` moves into [`Phase1`], whose drop scrubs it.
#[derive(Default)]
struct B1Tmp {
    limbs: Vec<[Vec<B>; 3]>,
    oh: Vec<SecretVec<B>>,
}

impl Drop for B1Tmp {
    fn drop(&mut self) {
        self.limbs.iter_mut().flatten().for_each(scrub_vec);
    }
}

/// Move the form B1 witness out of this thread (None when none is set).
pub fn take_b1_sim() -> Option<B1Sim> {
    B1_SIM.with(|c| c.borrow_mut().take())
}

fn b1_col(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| B::from(x)).collect()
}

thread_local! {
    static SILU_SHIFT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Plant SI1: the gate claim `v_s` is shifted by `d` (tests only).
pub fn set_silu_shift(d: u64) {
    SILU_SHIFT.with(|c| c.set(d));
}

fn silu_shift() -> u64 {
    SILU_SHIFT.with(|c| c.get())
}

thread_local! {
    static SILU_STALE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SILU_MOVE: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static PRODUCER_W: std::cell::Cell<Option<(usize, usize, i128)>> = const { std::cell::Cell::new(None) };
}

/// Plant SI7: the gate `Y2` and `c` numerator use a stale point (tests only).
pub fn set_silu_stale(on: bool) {
    SILU_STALE.with(|c| c.set(on));
}

/// Plant SI3: gate `Y2` moves 1 from code `.1` to code `.0` (tests only).
pub fn set_silu_move(m: Option<(usize, usize)>) {
    SILU_MOVE.with(|c| c.set(m));
}

/// Plant SI13: the matmul producer of cast `.0` holds `w[.1] - .2` (tests only).
pub fn set_producer_w(m: Option<(usize, usize, i128)>) {
    PRODUCER_W.with(|c| c.set(m));
}

/// One opening as the oracle saw it: id, hiding class, point length.
pub type OpenLog = (CommitId, bool, usize);

/// Oracle commitments: `id -> (message, variables before zero extension)`.
#[derive(Default, Clone)]
pub struct Oracle {
    pub msgs: HashMap<CommitId, (Vec<B>, usize)>,
    pub log: Vec<OpenLog>,
    /// C2' commitments: `oracle -> cells` ([`Oracle::commit_multi`]).
    pub multi: HashMap<u8, Vec<B>>,
    /// Every C2' claim asked: `(oracle, column)`.
    pub claims: Vec<(u8, ColSlot)>,
    /// A C2' commit forger (tests).
    pub forge: Option<C2pForge>,
}

/// How a C2' commit forger places the `Y` columns (tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C2pForge {
    /// Commitment `.0` packed in statement order, not by decreasing size.
    Unsorted(u8),
    /// The first `min` cells of 2 columns of 1 commitment exchanged.
    Swap((CommitId, usize), (CommitId, usize)),
}

/// One stack of a C2' commitment: `(id, base columns of 2^n, n)`.
pub type C2pPart<'a> = (CommitId, &'a [Vec<B>], usize);

/// The cells of 1 C2' commitment: each column of `parts` at its slot of
/// [`c2p_pack`] (in `parts` order), and the slots.
pub fn c2p_cells(parts: &[C2pPart<'_>]) -> (Vec<ColSlot>, Vec<B>) {
    c2p_cells_forged(parts, None)
}

fn c2p_cells_forged(parts: &[C2pPart<'_>], forge: Option<C2pForge>) -> (Vec<ColSlot>, Vec<B>) {
    let cols: Vec<(CommitId, usize, u32)> = parts
        .iter()
        .flat_map(|&(id, cs, n)| (0..cs.len()).map(move |j| (id, j, n as u32)))
        .collect();
    let o = parts.first().map_or(0, |p| c2p_oracle(p.0));
    let lay = match forge {
        Some(C2pForge::Unsorted(f)) if f == o => {
            let mut off = 0u64;
            let mut v = Vec::new();
            for &(id, slot, log_size) in &cols {
                v.push(ColSlot {
                    id,
                    slot,
                    log_size,
                    offset: off,
                });
                off += 1u64 << log_size;
            }
            v
        }
        _ => c2p_pack(&cols),
    };
    let end = lay
        .iter()
        .map(|s| s.offset + (1u64 << s.log_size))
        .max()
        .unwrap_or(0);
    let mut cells = vec![B::from(0u64); end as usize];
    for s in &lay {
        let (_, cs, n) = parts.iter().find(|p| p.0 == s.id).expect("a listed stack");
        assert_eq!(cs[s.slot].len(), 1 << n);
        cells[s.offset as usize..][..1 << n].copy_from_slice(&cs[s.slot]);
    }
    if let Some(C2pForge::Swap(a, b)) = forge {
        let at = |k: (CommitId, usize)| lay.iter().find(|s| (s.id, s.slot) == k).copied();
        if let (Some(x), Some(y)) = (at(a), at(b)) {
            let m = 1usize << x.log_size.min(y.log_size);
            for i in 0..m {
                cells.swap(x.offset as usize + i, y.offset as usize + i);
            }
        }
    }
    (lay, cells)
}

/// The stacked message of `ncols` columns of `2^n` (`get(col, i)`), zero
/// beyond them up to `slots`. The zero tail comes from `alloc_zeroed`, so
/// its pages are never written. Built by the rayon workers.
pub fn stack_msg(n: usize, slots: usize, ncols: usize, get: &(dyn Fn(usize, usize) -> B + Sync)) -> Vec<B> {
    use rayon::prelude::*;
    let len = 1usize << (n + ceil_log2(slots));
    let layout = std::alloc::Layout::array::<B>(len).expect("message size");
    // SAFETY: B is Goldilocks (1 word) and the zero element is all-zero bits;
    // the block comes from the global allocator with Vec's layout.
    let mut msg = unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<B>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(p, len, len)
    };
    assert!(msg[0] == B::from(0u64) && msg[len - 1] == B::from(0u64), "zero bits are zero");
    let ch = 1usize << n.min(16);
    msg[..ncols << n].par_chunks_mut(ch).enumerate().for_each(|(j, out)| {
        let (c, base) = ((j * ch) >> n, (j * ch) & ((1usize << n) - 1));
        for (k, o) in out.iter_mut().enumerate() {
            *o = get(c, base + k);
        }
    });
    msg
}

/// The slots lo, hi, att, 0 of one exp block; every column has exactly `2^n`.
fn exp_block_msg<T: Copy + Sync>(n: usize, cs: [&[T]; 3]) -> Vec<B>
where
    B: From<T>,
{
    exp_block_msg_opt(n, cs, false)
}

/// Like [`exp_block_msg`]; when `compact` is true, omits the zero 4th slot.
fn exp_block_msg_opt<T: Copy + Sync>(n: usize, cs: [&[T]; 3], compact: bool) -> Vec<B>
where
    B: From<T>,
{
    assert!(cs.iter().all(|c| c.len() == 1 << n), "exp column is not 2^n_b long");
    if compact {
        let mut msg = Vec::with_capacity(3usize << n);
        for col in cs {
            msg.extend(col.iter().map(|&x| B::from(x)));
        }
        msg
    } else {
        stack_msg(n, 4, 3, &|c, i| B::from(cs[c][i]))
    }
}

/// Stream BLAKE3 over `msg` plus `(full_len - msg.len())` implicit zero words.
fn hash_oracle_msg(msg: &[B], full_len: usize) -> Root {
    assert!(msg.len() <= full_len);
    let mut h = blake3::Hasher::new();
    let mut buf = [0u8; 4096];
    for chunk in msg.chunks(512) {
        for (i, &b) in chunk.iter().enumerate() {
            buf[8 * i..8 * i + 8].copy_from_slice(&canon(b).to_le_bytes());
        }
        h.update(&buf[..8 * chunk.len()]);
    }
    let mut pad = full_len - msg.len();
    if pad > 0 {
        let zeros = [0u8; 4096];
        while pad > 0 {
            let take = pad.min(512);
            h.update(&zeros[..8 * take]);
            pad -= take;
        }
    }
    *h.finalize().as_bytes()
}

/// Stream BLAKE3 for an oracle C2' commitment.
fn hash_oracle_c2p(o: u8, cells: &[B]) -> Root {
    let mut h = blake3::Hasher::new();
    h.update(b"fasr-d2-oracle-c2p");
    h.update(&[o]);
    let mut buf = [0u8; 4096];
    for chunk in cells.chunks(512) {
        for (i, &c) in chunk.iter().enumerate() {
            buf[8 * i..8 * i + 8].copy_from_slice(&canon(c).to_le_bytes());
        }
        h.update(&buf[..8 * chunk.len()]);
    }
    *h.finalize().as_bytes()
}

/// MLE of `msg` implicitly zero-padded to `2^(z.len())` (exact match to `table_mle`).
fn table_mle_padded<C: ChallengeField>(msg: &[B], z: &[C]) -> Option<C> {
    if z.len() >= usize::BITS as usize {
        return None;
    }
    let full = 1usize << z.len();
    if msg.len() > full {
        return None;
    }
    if msg.len() == full {
        return table_mle::<C>(msg, z);
    }
    if z.is_empty() {
        return Some(msg.first().copied().map_or_else(C::zero, C::from_base));
    }
    use rayon::prelude::*;
    const PAR: usize = 1 << 12;
    let m = z.len() / 2;
    let (lo, hi) = (eq_table::<C>(&z[..m]), eq_table::<C>(&z[m..]));
    let row_len = 1usize << m;
    let full_rows = msg.len() >> m;
    let rem = msg.len() & (row_len - 1);
    let head = &msg[..full_rows << m];
    let mut acc = if head.len() >= PAR {
        head.par_chunks_exact(row_len)
            .enumerate()
            .map(|(h, r)| hi[h].mul_fast(C::dot_base(&lo, r)))
            .reduce(C::zero, |a, b| a + b)
    } else {
        head.chunks_exact(row_len)
            .enumerate()
            .fold(C::zero(), |a, (h, r)| a + hi[h].mul_fast(C::dot_base(&lo, r)))
    };
    if rem > 0 {
        acc += hi[full_rows].mul_fast(C::dot_base(&lo[..rem], &msg[full_rows << m..]));
    }
    Some(acc)
}

/// A real commitment for the oracle's messages: `(id, message, nv) -> root`.
pub type CommitHook = std::rc::Rc<dyn Fn(CommitId, &[B], usize) -> Root>;

thread_local! {
    static COMMIT_HOOK: std::cell::RefCell<Option<CommitHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Route this thread's oracle roots through `h` (`None`: the BLAKE3 stand-in).
pub fn set_commit_hook(h: Option<CommitHook>) {
    COMMIT_HOOK.with(|c| *c.borrow_mut() = h);
}

/// `M_R` counts of requant heads whose witness is device-held (`cols` empty):
/// `(heads, (width, base in M_R) per leg, M_R)`; the hook adds its counts.
/// All heads of a call share the leg widths.
pub type ReqDevHook = std::rc::Rc<dyn Fn(&[usize], &[Option<(u32, usize)>; requant::N_LEGS], &mut [u64])>;

thread_local! {
    static REQ_DEV_HOOK: std::cell::RefCell<Option<ReqDevHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Route this thread's device-held requant heads through `h`.
pub fn set_req_dev_hook(h: Option<ReqDevHook>) {
    REQ_DEV_HOOK.with(|c| *c.borrow_mut() = h);
}

/// A real C2' commitment for [`Oracle::commit_multi`]: `(oracle, cells) -> root`.
pub type C2pHook = std::rc::Rc<dyn Fn(u8, &[B]) -> Root>;

thread_local! {
    static C2P_HOOK: std::cell::RefCell<Option<C2pHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Route this thread's C2' roots through `h` (`None`: the BLAKE3 stand-in).
pub fn set_c2p_hook(h: Option<C2pHook>) {
    C2P_HOOK.with(|c| *c.borrow_mut() = h);
}

impl Oracle {
    /// Stack base columns of `2^n` entries (slot variables on top) and keep it.
    pub fn commit(&mut self, id: CommitId, cols: &[Vec<B>], n: usize) -> Root {
        assert!(cols.iter().all(|c| c.len() == 1 << n));
        let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
        self.commit_ref(id, &refs, cols.len(), n)
    }

    /// [`Oracle::commit`] on borrowed columns, padded with zero columns to
    /// `slots` (the stack has `ceil_log2(slots)` slot variables).
    pub fn commit_ref(&mut self, id: CommitId, cols: &[&[B]], slots: usize, n: usize) -> Root {
        assert!(cols.len() <= slots && cols.iter().all(|c| c.len() == 1 << n));
        let compact = COMMIT_HOOK.with(|c| c.borrow().is_none());
        let msg = if compact {
            let mut m = Vec::with_capacity(cols.len() << n);
            for c in cols {
                m.extend_from_slice(c);
            }
            m
        } else {
            stack_msg(n, slots, cols.len(), &|c, i| cols[c][i])
        };
        self.commit_msg(id, msg, n, slots)
    }

    /// Commit the `C::DEGREE` coordinate columns of `y` (`2^n` entries) without
    /// materializing intermediate per-coordinate `Vec<B>` buffers.
    pub(super) fn commit_coords<C: ChallengeField>(&mut self, id: CommitId, y: &[C], n: usize) -> Root {
        assert_eq!(y.len(), 1usize << n);
        let d = C::DEGREE;
        let compact = COMMIT_HOOK.with(|c| c.borrow().is_none());
        let msg = if compact {
            let mut m = Vec::with_capacity(d << n);
            for k in 0..d {
                for v in y {
                    m.push(v.coords()[k]);
                }
            }
            m
        } else {
            stack_msg(n, d, d, &|c, i| y[i].coords()[c])
        };
        self.commit_msg(id, msg, n, d)
    }

    /// A single column is its own message: moved, not copied.
    pub fn commit_one(&mut self, id: CommitId, col: Vec<B>, n: usize) -> Root {
        assert_eq!(col.len(), 1 << n);
        self.commit_msg(id, col, n, 1)
    }

    /// Hook the finished message `msg` (see [`stack_msg`]) and keep it.
    pub fn commit_msg(&mut self, id: CommitId, msg: Vec<B>, n: usize, slots: usize) -> Root {
        let sigma = ceil_log2(slots);
        let full_len = 1usize << (n + sigma);
        assert!(msg.len() <= full_len);
        let root = match COMMIT_HOOK.with(|c| c.borrow().clone()) {
            Some(h) => {
                assert_eq!(msg.len(), full_len);
                h(id, &msg, n + sigma)
            }
            None => hash_oracle_msg(&msg, full_len),
        };
        self.msgs.insert(id, (msg, n + sigma));
        root
    }

    /// C2' (spec 10.7): every `(id, cols, n)` as 1 commitment, oracle 2 (cast
    /// `Y` families) or 3 (`Y_lo`, `Y_hi`), 1 root over its cells. Claims on
    /// it are answered by [`Pcs::claim`]; per-id openings are not.
    pub fn commit_multi(&mut self, parts: &[C2pPart<'_>]) -> Root {
        let o = parts.first().map_or(0, |p| c2p_oracle(p.0));
        assert!(parts.iter().all(|p| c2p_oracle(p.0) == o), "1 commitment");
        let (_, cells) = c2p_cells_forged(parts, self.forge);
        let root = match C2P_HOOK.with(|c| c.borrow().clone()) {
            Some(h) => h(o, &cells),
            None => hash_oracle_c2p(o, &cells),
        };
        self.multi.insert(o, cells);
        root
    }

    /// [`Oracle::commit_multi`] directly from `(Y_lo, Y_hi)` extension vectors
    /// (oracle 3) without intermediate `coord_cols` buffers.
    pub(super) fn commit_multi_exp<C: ChallengeField>(
        &mut self,
        y_lo: &[C],
        lb: usize,
        y_hi: &[C],
        hb: usize,
    ) -> Root {
        assert_eq!(y_lo.len(), 1usize << lb);
        assert_eq!(y_hi.len(), 1usize << hb);
        let o = c2p_oracle(CommitId::YLo);
        let d = C::DEGREE;
        let mut cols: Vec<(CommitId, usize, u32)> = Vec::with_capacity(2 * d);
        for j in 0..d {
            cols.push((CommitId::YLo, j, lb as u32));
        }
        for j in 0..d {
            cols.push((CommitId::YHi, j, hb as u32));
        }
        let lay = match self.forge {
            Some(C2pForge::Unsorted(f)) if f == o => {
                let mut off = 0u64;
                let mut v = Vec::with_capacity(cols.len());
                for &(id, slot, log_size) in &cols {
                    v.push(ColSlot { id, slot, log_size, offset: off });
                    off += 1u64 << log_size;
                }
                v
            }
            _ => c2p_pack(&cols),
        };
        let end = lay
            .iter()
            .map(|s| s.offset + (1u64 << s.log_size))
            .max()
            .unwrap_or(0);
        let mut cells = vec![B::from(0u64); end as usize];
        for s in &lay {
            let src = match s.id {
                CommitId::YLo => y_lo,
                CommitId::YHi => y_hi,
                _ => unreachable!("oracle 3 holds YLo/YHi only"),
            };
            let dst = &mut cells[s.offset as usize..][..1usize << s.log_size];
            for (out, v) in dst.iter_mut().zip(src) {
                *out = v.coords()[s.slot];
            }
        }
        if let Some(C2pForge::Swap(a, b)) = self.forge {
            let at = |k: (CommitId, usize)| lay.iter().find(|s| (s.id, s.slot) == k).copied();
            if let (Some(x), Some(y)) = (at(a), at(b)) {
                let m = 1usize << x.log_size.min(y.log_size);
                for i in 0..m {
                    cells.swap(x.offset as usize + i, y.offset as usize + i);
                }
            }
        }
        let root = match C2P_HOOK.with(|c| c.borrow().clone()) {
            Some(h) => h(o, &cells),
            None => hash_oracle_c2p(o, &cells),
        };
        self.multi.insert(o, cells);
        root
    }
}

impl<C: ChallengeField> Pcs<C> for Oracle {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[C], value: C) -> bool {
        self.log.push((id, hiding, point.len()));
        let Some((msg, nv)) = self.msgs.get(&id) else {
            return false;
        };
        if point.len() != nv + zero_ext(*nv) {
            return false;
        }
        let ext = point[*nv..]
            .iter()
            .fold(C::one(), |a, &z| a * (C::one() - z));
        table_mle_padded::<C>(msg, &point[..*nv]).map(|v| v * ext) == Some(value)
    }
    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[C], value: C) -> bool {
        self.claims.push((oracle, *col));
        let Some(cells) = self.multi.get(&oracle) else {
            return false;
        };
        let (o, n) = (col.offset as usize, 1usize << col.log_size);
        if point.len() != col.log_size as usize || o + n > cells.len() {
            return false;
        }
        table_mle::<C>(&cells[o..o + n], point) == Some(value)
    }
}

/// D1's reference prover of the full `mlp.h` DS at version 4 on the chain
/// `ch`: rounds as `s(0), s(2), s(3)`, the finals in the spec order, `rho`.
#[allow(clippy::too_many_arguments)]
fn b1_ds_prove<C: ChallengeField, E: crate::cast_exact_ref::b1::Ext, F: FsChain>(
    sim: &B1Sim,
    n_c: usize,
    n_b: usize,
    bf: B1Form,
    zeta: &[C],
    delta: &[C],
    lam_t: &[C],
    lam: &[C; 11],
    ch: &mut F,
) -> (Vec<Vec<C>>, Vec<C>, Vec<C>) {
    use crate::cast_exact_ref::{b1 as d1, mlph as d1m};
    let to_e = |c: &C| E::from_coords(&c.coords().iter().map(|b| canon(*b)).collect::<Vec<u64>>());
    let from_e = |e: E| C::from_coords(&e.coords().iter().map(|&u| B::from(u)).collect::<Vec<B>>()).unwrap();
    let pubs = d1m::FullPub {
        b1: d1::B1Pub { n_c, n_b, zeta: zeta.iter().map(&to_e).collect(), f: bf.f, f_lo: bf.f_lo },
        k: sim.cc.k,
        delta: delta.iter().map(&to_e).collect(),
        lam_t: lam_t.iter().map(&to_e).collect(),
    };
    let lam_e: [E; 11] = std::array::from_fn(|k| to_e(&lam[k]));
    let mut f = |s: &[E; 3]| {
        let v: Vec<C> = s.iter().map(|&e| from_e(e)).collect();
        absorb_ext(ch, SC_ROUND, &v);
        to_e(&C::challenge(ch, SC_CH))
    };
    let pf = d1m::ds_prove_full(&pubs, &sim.cols, &sim.cc, &lam_e, None, &mut f);
    let rounds = (0..zeta.len()).map(|j| pf.sent(j).iter().map(|&e| from_e(e)).collect()).collect();
    (rounds, pf.finals.iter().map(|&e| from_e(e)).collect(), pf.rho.iter().map(|&e| from_e(e)).collect())
}

/// `eq(z, x)` for every `x` (little-endian).
pub fn eq_table<C: ChallengeField>(z: &[C]) -> Vec<C> {
    let mut e = vec![C::one(); 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = C::one() - zi;
        for x in (0..len).rev() {
            let v = e[x];
            e[x + len] = v.mul_fast(zi);
            e[x] = v.mul_fast(om);
        }
        len <<= 1;
    }
    e
}

/// MLE of an `E` table at `z` without cloning `t`.
pub fn mle<C: ChallengeField>(t: &[C], z: &[C]) -> C {
    assert_eq!(t.len(), 1usize << z.len());
    if z.is_empty() {
        return t[0];
    }
    let m = z.len() / 2;
    let (lo, hi) = (eq_table(&z[..m]), eq_table(&z[m..]));
    let row_len = 1usize << m;
    let mut acc = C::zero();
    for (h, chunk) in t.chunks_exact(row_len).enumerate() {
        let mut row = C::zero();
        for (&el, &v) in lo.iter().zip(chunk) {
            row += el.mul_fast(v);
        }
        acc += hi[h].mul_fast(row);
    }
    acc
}

fn lift<C: ChallengeField>(v: &[B]) -> Vec<C> {
    v.iter().map(|&b| C::from_base(b)).collect()
}

/// Sum-check prover over multilinear tables; `f` of degree `degree`.
pub fn prove_rounds<C: ChallengeField, F: FsChain>(
    mut tabs: Vec<Vec<C>>,
    degree: usize,
    f: &dyn Fn(&[C]) -> C,
    ch: &mut F,
) -> (Vec<Vec<C>>, Vec<C>, Vec<C>) {
    let mut rounds = Vec::new();
    let mut point = Vec::new();
    let mut buf = vec![C::zero(); tabs.len()];
    while tabs[0].len() > 1 {
        let h = tabs[0].len() / 2;
        let mut s = vec![C::zero(); degree + 1];
        for y in 0..h {
            for (t, st) in s.iter_mut().enumerate() {
                let tt = embed::<C>(t as i128);
                for (k, tab) in tabs.iter().enumerate() {
                    buf[k] = tab[2 * y] + tt.mul_fast(tab[2 * y + 1] - tab[2 * y]);
                }
                *st += f(&buf);
            }
        }
        absorb_ext(ch, SC_ROUND, &s);
        let r = C::challenge(ch, SC_CH);
        for tab in tabs.iter_mut() {
            for y in 0..h {
                let a = tab[2 * y];
                let b = tab[2 * y + 1];
                tab[y] = a + r.mul_fast(b - a);
            }
            tab.truncate(h);
        }
        rounds.push(s);
        point.push(r);
    }
    let finals = tabs.iter().map(|t| t[0]).collect();
    (rounds, point, finals)
}

/// [`prove_rounds`], but each round is shifted by a constant so its sum
/// meets the running claim from `claim` (an adaptive forger: every round
/// check passes and the caller's final check must bite).
pub fn prove_rounds_fit<C: ChallengeField, F: FsChain>(
    mut tabs: Vec<Vec<C>>,
    degree: usize,
    f: &dyn Fn(&[C]) -> C,
    claim: C,
    ch: &mut F,
) -> (Vec<Vec<C>>, Vec<C>, Vec<C>) {
    let half = C::from(2u64).inverse().unwrap();
    let mut expected = claim;
    let mut rounds = Vec::new();
    let mut point = Vec::new();
    let mut buf = vec![C::zero(); tabs.len()];
    while tabs[0].len() > 1 {
        let h = tabs[0].len() / 2;
        let mut s = vec![C::zero(); degree + 1];
        for y in 0..h {
            for (t, st) in s.iter_mut().enumerate() {
                let tt = embed::<C>(t as i128);
                for (k, tab) in tabs.iter().enumerate() {
                    buf[k] = tab[2 * y] + tt.mul_fast(tab[2 * y + 1] - tab[2 * y]);
                }
                *st += f(&buf);
            }
        }
        let shift = (expected - s[0] - s[1]).mul_fast(half);
        s.iter_mut().for_each(|v| *v += shift);
        absorb_ext(ch, SC_ROUND, &s);
        let r = C::challenge(ch, SC_CH);
        expected = super::field::interp_at(&s, r).unwrap();
        for tab in tabs.iter_mut() {
            for y in 0..h {
                let a = tab[2 * y];
                let b = tab[2 * y + 1];
                tab[y] = a + r.mul_fast(b - a);
            }
            tab.truncate(h);
        }
        rounds.push(s);
        point.push(r);
    }
    let finals = tabs.iter().map(|t| t[0]).collect();
    (rounds, point, finals)
}

/// An adaptive FT forger on one batch (skill 3.2 G2/G3).
#[derive(Clone, Debug)]
pub struct FtForge<C> {
    /// Root lies. With any, every layer DS is fitted to the verifier's
    /// claim and one child of `target` is picked to meet the layer relation.
    pub roots: Vec<(usize, [C; 2])>,
    pub target: usize,
    /// No root lie: at the last layer each tree of `leaf` moves child 0 by
    /// `d` and child 1 by one common shift that keeps the relation, so all
    /// their leaves move by the same amount.
    pub leaf: Vec<usize>,
    pub d: C,
    /// Move `q` (else `p`).
    pub on_q: bool,
    /// With root lies: every layer honest (no fit, no child moved).
    pub honest_layers: bool,
}

#[inline(always)]
fn ft_combine<C: ChallengeField>(a: (C, C), b: (C, C)) -> (C, C) {
    (a.0.mul_fast(b.1) + b.0.mul_fast(a.1), a.1.mul_fast(b.1))
}

/// Root `(P, Q)` of one fraction tree by O(depth) streaming stack reduction.
fn ft_root_from<C: ChallengeField>(depth: usize, mut get: impl FnMut(usize) -> (C, C)) -> [C; 2] {
    let n = 1usize << depth;
    let mut stack: Vec<(C, C)> = Vec::with_capacity(depth + 1);
    for i in 0..n {
        let mut cur = get(i);
        let mut k = i;
        while k & 1 == 1 {
            let left = stack.pop().unwrap();
            cur = ft_combine(left, cur);
            k >>= 1;
        }
        stack.push(cur);
    }
    let (p, q) = stack.pop().unwrap();
    [p, q]
}

/// The root `(P, Q)` of one fraction tree.
pub fn ft_root<C: ChallengeField>(p: &[C], q: &[C]) -> [C; 2] {
    assert_eq!(p.len(), q.len());
    assert!(p.len().is_power_of_two());
    ft_root_from(p.len().trailing_zeros() as usize, |i| (p[i], q[i]))
}

fn eq_at_index<C: ChallengeField>(z: &[C], idx: usize) -> C {
    let one = C::one();
    z.iter().enumerate().fold(one, |acc, (k, &zk)| {
        acc.mul_fast(if (idx >> k) & 1 == 1 { zk } else { one - zk })
    })
}

fn eq_factor<C: ChallengeField>(rem_z: &[C]) -> (Vec<C>, Vec<C>, usize) {
    let mid = rem_z.len() / 2;
    (eq_table(&rem_z[..mid]), eq_table(&rem_z[mid..]), mid)
}

/// Streaming leaf generator for one fraction tree (avoids materializing `2^25` leaf vectors).
enum LeafSrc<'a, C> {
    Slice {
        p: &'a [C],
        q: &'a [C],
    },
    Owned {
        p: Vec<C>,
        q: Vec<C>,
    },
    RangeWit {
        vals: &'a [B],
        base: C,
    },
    RangeTab {
        mr: &'a [C],
        rt: u32,
        blocks: &'a [(u32, u64)],
        base_rt: C,
        block_bases: Vec<C>,
        last_end: u64,
    },
    CodeWit {
        codes: &'a [usize],
        e1_lo: Vec<C>,
        e1_hi: Vec<C>,
        e2_lo: Vec<C>,
        e2_hi: Vec<C>,
        m: usize,
        gam: C,
    },
    ExpWit {
        idx: &'a [u64],
        e_lo: Vec<C>,
        e_hi: Vec<C>,
        m: usize,
        gam: C,
    },
    ExpTab {
        y: &'a [C],
        adj: Option<(usize, C)>,
        gam: C,
    },
}

impl<'a, C: ChallengeField> LeafSrc<'a, C> {
    fn range_tab(mr: &'a [C], rt: u32, blocks: &'a [(u32, u64)], gam: C, mu: C) -> Self {
        let base_rt = gam - mu.mul_fast(C::from_base(B::from(rt as u64)));
        let block_bases = blocks
            .iter()
            .map(|&(b, _)| gam - mu.mul_fast(C::from_base(B::from(b as u64))))
            .collect();
        let last_end = blocks.last().map_or(0, |&(b, off)| off + (1u64 << b));
        LeafSrc::RangeTab { mr, rt, blocks, base_rt, block_bases, last_end }
    }

    fn code_wit(codes: &'a [usize], b1: C, pt1: &[C], b2: C, pt2: &[C], gam: C) -> Self {
        assert_eq!(pt1.len(), pt2.len());
        let m = pt1.len() / 2;
        let e1_lo = eq_table(&pt1[..m]);
        let mut e1_hi = eq_table(&pt1[m..]);
        for v in &mut e1_hi {
            *v = b1.mul_fast(*v);
        }
        let e2_lo = eq_table(&pt2[..m]);
        let mut e2_hi = eq_table(&pt2[m..]);
        for v in &mut e2_hi {
            *v = b2.mul_fast(*v);
        }
        LeafSrc::CodeWit { codes, e1_lo, e1_hi, e2_lo, e2_hi, m, gam }
    }

    fn exp_wit(idx: &'a [u64], beta: C, w: &[C], gam: C) -> Self {
        let m = w.len() / 2;
        let e_lo = eq_table(&w[..m]);
        let mut e_hi = eq_table(&w[m..]);
        for v in &mut e_hi {
            *v = beta.mul_fast(*v);
        }
        LeafSrc::ExpWit { idx, e_lo, e_hi, m, gam }
    }

    fn len(&self) -> usize {
        match self {
            LeafSrc::Slice { p, .. } => p.len(),
            LeafSrc::Owned { p, .. } => p.len(),
            LeafSrc::RangeWit { vals, .. } => vals.len(),
            LeafSrc::RangeTab { mr, .. } => mr.len(),
            LeafSrc::CodeWit { codes, .. } => codes.len(),
            LeafSrc::ExpWit { idx, .. } => idx.len(),
            LeafSrc::ExpTab { y, .. } => y.len(),
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> (C, C) {
        match self {
            LeafSrc::Slice { p, q } => (p[i], q[i]),
            LeafSrc::Owned { p, q } => (p[i], q[i]),
            LeafSrc::RangeWit { vals, base } => (C::one(), *base - C::from_base(vals[i])),
            LeafSrc::RangeTab { mr, rt, blocks, base_rt, block_bases, last_end } => {
                let p = mr[i];
                let half = 1usize << rt;
                let q = if i < half {
                    *base_rt - C::from_base(B::from(i as u64))
                } else {
                    let r = (i - half) as u64;
                    if r >= *last_end {
                        *base_rt
                    } else {
                        let mut out = *base_rt;
                        for (&(b, off), &bb) in blocks.iter().zip(block_bases.iter()) {
                            let end = off + (1u64 << b);
                            if r < end {
                                if r >= off {
                                    out = bb - C::from_base(B::from(r - off));
                                }
                                break;
                            }
                        }
                        out
                    }
                };
                (p, q)
            }
            LeafSrc::CodeWit { codes, e1_lo, e1_hi, e2_lo, e2_hi, m, gam } => {
                let mask = (1usize << m) - 1;
                let (lo, hi) = (i & mask, i >> m);
                let p = e1_lo[lo].mul_fast(e1_hi[hi]) + e2_lo[lo].mul_fast(e2_hi[hi]);
                (p, *gam - C::from_base(B::from(codes[i] as u64)))
            }
            LeafSrc::ExpWit { idx, e_lo, e_hi, m, gam } => {
                let mask = (1usize << m) - 1;
                let (lo, hi) = (i & mask, i >> m);
                (e_lo[lo].mul_fast(e_hi[hi]), *gam - C::from_base(B::from(idx[i])))
            }
            LeafSrc::ExpTab { y, adj, gam } => {
                let mut p = y[i];
                if let Some((j, d)) = *adj {
                    if i == j {
                        p += d;
                    }
                }
                (p, *gam - C::from_base(B::from(i as u64)))
            }
        }
    }

    fn root(&self, depth: usize) -> [C; 2] {
        assert_eq!(self.len(), 1usize << depth);
        ft_root_from(depth, |i| self.get(i))
    }

    fn fsum(&self, depth: usize) -> C {
        assert_eq!(self.len(), 1usize << depth);
        (0..1usize << depth).fold(C::zero(), |a, i| {
            let (p, q) = self.get(i);
            a + p.mul_fast(q.inverse().unwrap())
        })
    }

    fn mle_half(&self, want_q: bool, z: &[C]) -> C {
        if !want_q {
            match self {
                LeafSrc::Slice { p, .. } => return mle(p, z),
                LeafSrc::Owned { p, .. } => return mle(p, z),
                LeafSrc::RangeTab { mr, .. } => return mle(mr, z),
                LeafSrc::ExpTab { y, adj, .. } => {
                    let mut v = mle(y, z);
                    if let Some((j, d)) = *adj {
                        v += d.mul_fast(eq_at_index(z, j));
                    }
                    return v;
                }
                _ => {}
            }
        } else {
            match self {
                LeafSrc::Slice { q, .. } => return mle(q, z),
                LeafSrc::Owned { q, .. } => return mle(q, z),
                _ => {}
            }
        }
        if z.is_empty() {
            let (p, q) = self.get(0);
            return if want_q { q } else { p };
        }
        let m = z.len() / 2;
        let (lo, hi) = (eq_table(&z[..m]), eq_table(&z[m..]));
        let mut acc = C::zero();
        for (h, &eh) in hi.iter().enumerate() {
            let base = h << m;
            let mut row = C::zero();
            for (l, &el) in lo.iter().enumerate() {
                let (p, q) = self.get(base | l);
                row += el.mul_fast(if want_q { q } else { p });
            }
            acc += eh.mul_fast(row);
        }
        acc
    }
}

/// Build checkpoint levels `0..=depth.saturating_sub(2)` (0.50x leaf size max),
/// streaming groups of 4 leaves on the fly so levels `depth - 1` and `depth` are never stored.
fn build_checkpoint_levels<C: ChallengeField>(
    srcs: &[LeafSrc<'_, C>],
    depth: usize,
    is_range_tab: Vec<bool>,
) -> FtLevelsGuard<C> {
    let cap_lv = depth.saturating_sub(2);
    let levels: Vec<Vec<Vec<(C, C)>>> = srcs
        .iter()
        .map(|src| {
            assert_eq!(src.len(), 1usize << depth);
            let mut lv: Vec<Vec<(C, C)>> = vec![Vec::new(); cap_lv + 1];
            if depth == 0 {
                lv[0] = vec![src.get(0)];
            } else if depth == 1 {
                lv[0] = vec![ft_combine(src.get(0), src.get(1))];
            } else {
                let n_cap = 1usize << cap_lv;
                let mut top = Vec::with_capacity(n_cap);
                for y in 0..n_cap {
                    let a = ft_combine(src.get(4 * y), src.get(4 * y + 1));
                    let b = ft_combine(src.get(4 * y + 2), src.get(4 * y + 3));
                    top.push(ft_combine(a, b));
                }
                lv[cap_lv] = top;
                for l in (0..cap_lv).rev() {
                    let h = 1usize << l;
                    let prev = &lv[l + 1];
                    let mut cur = Vec::with_capacity(h);
                    for y in 0..h {
                        cur.push(ft_combine(prev[2 * y], prev[2 * y + 1]));
                    }
                    lv[l] = cur;
                }
            }
            lv
        })
        .collect();
    FtLevelsGuard::new(levels, is_range_tab)
}

#[inline(always)]
fn child_pair<C: ChallengeField>(
    src: &LeafSrc<'_, C>,
    levels: &[Vec<(C, C)>],
    depth: usize,
    cap_lv: usize,
    child_d: usize,
    y: usize,
) -> [C; 4] {
    let (n0, n1) = if child_d <= cap_lv {
        (levels[child_d][2 * y], levels[child_d][2 * y + 1])
    } else if child_d + 1 == depth {
        let a = ft_combine(src.get(4 * y), src.get(4 * y + 1));
        let b = ft_combine(src.get(4 * y + 2), src.get(4 * y + 3));
        (a, b)
    } else {
        debug_assert_eq!(child_d, depth);
        (src.get(2 * y), src.get(2 * y + 1))
    };
    [n0.0, n0.1, n1.0, n1.1]
}

/// FT batch prover. `lie` replaces root `t` before it is absorbed.
pub fn prove_ft<C: ChallengeField, F: FsChain>(
    trees: &[(Vec<C>, Vec<C>)],
    depth: usize,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> (FtBatchProof<C>, Vec<C>) {
    prove_ft_forged(trees, depth, lie, None, ch)
}

/// Does tree `t` have a public numerator (11.9b (a) 4)? Else the
/// denominator is public.
pub fn tree_public_num(t: &Tree) -> bool {
    !matches!(t, Tree::YTab { .. } | Tree::ExpTab { .. } | Tree::RangeTab { .. })
}

/// Streaming checkpoint implementation of [`prove_stacked`].
fn prove_stacked_src<C: ChallengeField, F: FsChain>(
    srcs: &[LeafSrc<'_, C>],
    num_public: &[bool],
    depth: usize,
    is_range_tab: Vec<bool>,
    ch: &mut F,
) -> (super::ft_stack::StackProof<C>, Vec<C>) {
    use super::ft_stack::{StackLayer, StackProof, stack_k};
    use super::tags::{FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, FT_UNSTACK};
    let t_n = srcs.len();
    let k = stack_k(t_n);
    let cap_d = depth.saturating_sub(2);
    let any_rt = is_range_tab.iter().any(|&b| b);
    let mut lv_guard = build_checkpoint_levels(srcs, depth, is_range_tab);
    let roots: Vec<[C; 2]> = (0..t_n)
        .map(|t| [lv_guard.levels[t][0][0].0, lv_guard.levels[t][0][0].1])
        .collect();
    let flat: Vec<C> = roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    let mut z: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let mut layers = Vec::with_capacity(depth);
    let pad_pair = [C::zero(), C::one(), C::zero(), C::one()];
    for d_j in 0..depth {
        let j = k + d_j;
        let child_d = d_j + 1;
        let lam = C::challenge(ch, FT_STACK_LAM);
        let (mut rounds, mut ys) = (Vec::with_capacity(j), Vec::with_capacity(j));
        let children = if j == 0 {
            let c = if t_n == 0 {
                pad_pair
            } else {
                child_pair(&srcs[0], &lv_guard.levels[0], depth, cap_d, child_d, 0)
            };
            if child_d <= cap_d {
                for t in 0..t_n {
                    lv_guard.drop_level(t, child_d);
                }
            }
            c
        } else {
            let h0 = 1usize << (j - 1);
            let pair_mask = (1usize << d_j) - 1;
            let stacked_pair = |y: usize, levels: &[Vec<Vec<(C, C)>>]| -> [C; 4] {
                let t = y >> d_j;
                if t >= t_n {
                    pad_pair
                } else {
                    child_pair(&srcs[t], &levels[t], depth, cap_d, child_d, y & pair_mask)
                }
            };
            // Round 0: stream directly from checkpoint level or leaves.
            let (eq_lo, eq_hi, mid) = eq_factor(&z[1..]);
            let (mut p0, mut q0, mut p2, mut q2) = (C::zero(), C::zero(), C::zero(), C::zero());
            for (hh, &eh) in eq_hi.iter().enumerate() {
                let base = hh << mid;
                let (mut rp0, mut rq0, mut rp2, mut rq2) =
                    (C::zero(), C::zero(), C::zero(), C::zero());
                for (ll, &el) in eq_lo.iter().enumerate() {
                    let m = base | ll;
                    let a = stacked_pair(2 * m, &lv_guard.levels);
                    let b = stacked_pair(2 * m + 1, &lv_guard.levels);
                    let c = [
                        b[0] + (b[0] - a[0]),
                        b[1] + (b[1] - a[1]),
                        b[2] + (b[2] - a[2]),
                        b[3] + (b[3] - a[3]),
                    ];
                    rp0 += el.mul_fast(a[0].mul_fast(a[3]) + a[2].mul_fast(a[1]));
                    rq0 += el.mul_fast(a[1].mul_fast(a[3]));
                    rp2 += el.mul_fast(c[0].mul_fast(c[3]) + c[2].mul_fast(c[1]));
                    rq2 += el.mul_fast(c[1].mul_fast(c[3]));
                }
                p0 += eh.mul_fast(rp0);
                q0 += eh.mul_fast(rq0);
                p2 += eh.mul_fast(rp2);
                q2 += eh.mul_fast(rq2);
            }
            let msg0 = vec![p0 + lam.mul_fast(q0), p2 + lam.mul_fast(q2)];
            absorb_ext(ch, SC_ROUND, &msg0);
            let r0 = C::challenge(ch, SC_CH);
            ys.push(r0);
            rounds.push(msg0);

            let mut tb = Vec::with_capacity(h0);
            for m in 0..h0 {
                let a = stacked_pair(2 * m, &lv_guard.levels);
                let b = stacked_pair(2 * m + 1, &lv_guard.levels);
                tb.push([
                    a[0] + r0.mul_fast(b[0] - a[0]),
                    a[1] + r0.mul_fast(b[1] - a[1]),
                    a[2] + r0.mul_fast(b[2] - a[2]),
                    a[3] + r0.mul_fast(b[3] - a[3]),
                ]);
            }
            let mut tb_guard = TabsScrubGuard { tabs: vec![tb], scrub: vec![any_rt] };
            if child_d <= cap_d {
                for t in 0..t_n {
                    lv_guard.drop_level(t, child_d);
                }
            }
            // Rounds 1..j: in-place fold on half-size `tb`.
            for i in 1..j {
                let (eq_lo, eq_hi, mid) = eq_factor(&z[i + 1..]);
                let tab = &tb_guard.tabs[0];
                let (mut p0, mut q0, mut p2, mut q2) =
                    (C::zero(), C::zero(), C::zero(), C::zero());
                for (hh, &eh) in eq_hi.iter().enumerate() {
                    let base = hh << mid;
                    let (mut rp0, mut rq0, mut rp2, mut rq2) =
                        (C::zero(), C::zero(), C::zero(), C::zero());
                    for (ll, &el) in eq_lo.iter().enumerate() {
                        let m = base | ll;
                        let a = tab[2 * m];
                        let b = tab[2 * m + 1];
                        let c = [
                            b[0] + (b[0] - a[0]),
                            b[1] + (b[1] - a[1]),
                            b[2] + (b[2] - a[2]),
                            b[3] + (b[3] - a[3]),
                        ];
                        rp0 += el.mul_fast(a[0].mul_fast(a[3]) + a[2].mul_fast(a[1]));
                        rq0 += el.mul_fast(a[1].mul_fast(a[3]));
                        rp2 += el.mul_fast(c[0].mul_fast(c[3]) + c[2].mul_fast(c[1]));
                        rq2 += el.mul_fast(c[1].mul_fast(c[3]));
                    }
                    p0 += eh.mul_fast(rp0);
                    q0 += eh.mul_fast(rq0);
                    p2 += eh.mul_fast(rp2);
                    q2 += eh.mul_fast(rq2);
                }
                let msg = vec![p0 + lam.mul_fast(q0), p2 + lam.mul_fast(q2)];
                absorb_ext(ch, SC_ROUND, &msg);
                let r = C::challenge(ch, SC_CH);
                let h_next = 1usize << (j - 1 - i);
                let tab = &mut tb_guard.tabs[0];
                for m in 0..h_next {
                    let a = tab[2 * m];
                    let b = tab[2 * m + 1];
                    tab[m] = [
                        a[0] + r.mul_fast(b[0] - a[0]),
                        a[1] + r.mul_fast(b[1] - a[1]),
                        a[2] + r.mul_fast(b[2] - a[2]),
                        a[3] + r.mul_fast(b[3] - a[3]),
                    ];
                }
                tab.truncate(h_next);
                ys.push(r);
                rounds.push(msg);
            }
            tb_guard.tabs[0][0]
        };
        absorb_ext(ch, FT_CHILDREN, &children);
        let xi = C::challenge(ch, FT_LAYER);
        z = std::iter::once(xi).chain(ys).collect();
        layers.push(StackLayer { rounds, children });
    }
    drop(lv_guard);
    let leaf: Vec<C> = z[..depth].to_vec();
    let unstack: Vec<C> = (0..t_n)
        .map(|t| srcs[t].mle_half(num_public[t], &leaf))
        .collect();
    absorb_ext(ch, FT_UNSTACK, &unstack);
    (StackProof { roots, layers, unstack }, leaf)
}

/// The stacked batch prover of version 4 (spec 11.9b (a)): `trees` are the
/// `(p, q)` leaf tables of depth `depth`, `num_public[t]` the public half.
/// Returns the proof and `zeta_leaf`. Pads are `(0, 1)`.
pub fn prove_stacked<C: ChallengeField, F: FsChain>(
    trees: &[(Vec<C>, Vec<C>)],
    num_public: &[bool],
    depth: usize,
    ch: &mut F,
) -> (super::ft_stack::StackProof<C>, Vec<C>) {
    let srcs: Vec<LeafSrc<'_, C>> = trees
        .iter()
        .map(|(p, q)| LeafSrc::Slice { p, q })
        .collect();
    prove_stacked_src(&srcs, num_public, depth, vec![false; trees.len()], ch)
}

/// Streaming checkpoint implementation of [`prove_ft_forged`].
fn prove_ft_forged_src<C: ChallengeField, F: FsChain>(
    srcs: &[LeafSrc<'_, C>],
    depth: usize,
    lie: Option<(usize, [C; 2])>,
    forge: Option<&FtForge<C>>,
    is_range_tab: Vec<bool>,
    ch: &mut F,
) -> (FtBatchProof<C>, Vec<C>) {
    let nt = srcs.len();
    let cap_lv = depth.saturating_sub(2);
    let mut lv_guard = build_checkpoint_levels(srcs, depth, is_range_tab.clone());
    let mut roots: Vec<[C; 2]> = lv_guard
        .levels
        .iter()
        .map(|lv| [lv[0][0].0, lv[0][0].1])
        .collect();
    if let Some((t, r)) = lie {
        roots[t] = r;
    }
    if let Some(fg) = forge {
        for &(t, r) in &fg.roots {
            roots[t] = r;
        }
    }
    let fit = forge.is_some_and(|f| !f.roots.is_empty() && !f.honest_layers);
    absorb_ext(
        ch,
        FT_ROOTS,
        &roots
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>(),
    );
    let half_c = C::from(2u64).inverse().unwrap();
    let mut z: Vec<C> = Vec::new();
    let mut layers = Vec::with_capacity(depth);
    // The verifier's running claims.
    let mut cur: Vec<[C; 2]> = roots.clone();
    for j in 0..depth {
        let eta: Vec<[C; 2]> = (0..nt)
            .map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)])
            .collect();
        let claim = cur
            .iter()
            .zip(&eta)
            .fold(C::zero(), |a, (pq, e)| a + e[0] * pq[0] + e[1] * pq[1]);
        let child_d = j + 1;
        let (rounds, y, mut children) = if j == 0 {
            let mut ch_vec = Vec::with_capacity(nt);
            for t in 0..nt {
                ch_vec.push(child_pair(
                    &srcs[t],
                    &lv_guard.levels[t],
                    depth,
                    cap_lv,
                    1,
                    0,
                ));
                if 1 <= cap_lv {
                    lv_guard.drop_level(t, 1);
                }
            }
            (Vec::new(), Vec::new(), ch_vec)
        } else {
            let mut expected = claim;
            let mut eq_scale = C::one();
            let mut rounds = Vec::with_capacity(j);
            let mut y = Vec::with_capacity(j);
            // Round 0: stream directly from checkpoint level or leaves.
            let (eq_lo, eq_hi, mid) = eq_factor(&z[1..]);
            let (mut a0, mut a1, mut a2) = (C::zero(), C::zero(), C::zero());
            for t in 0..nt {
                let [e0, e1] = eta[t];
                let (mut tp0, mut tq0, mut tp1, mut tq1, mut tp2, mut tq2) = (
                    C::zero(),
                    C::zero(),
                    C::zero(),
                    C::zero(),
                    C::zero(),
                    C::zero(),
                );
                for (hh, &eh) in eq_hi.iter().enumerate() {
                    let base = hh << mid;
                    let (mut rp0, mut rq0, mut rp1, mut rq1, mut rp2, mut rq2) = (
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                    );
                    for (ll, &el) in eq_lo.iter().enumerate() {
                        let m = base | ll;
                        let a = child_pair(
                            &srcs[t],
                            &lv_guard.levels[t],
                            depth,
                            cap_lv,
                            child_d,
                            2 * m,
                        );
                        let b = child_pair(
                            &srcs[t],
                            &lv_guard.levels[t],
                            depth,
                            cap_lv,
                            child_d,
                            2 * m + 1,
                        );
                        let c = [
                            b[0] + (b[0] - a[0]),
                            b[1] + (b[1] - a[1]),
                            b[2] + (b[2] - a[2]),
                            b[3] + (b[3] - a[3]),
                        ];
                        rp0 += el.mul_fast(a[0].mul_fast(a[3]) + a[2].mul_fast(a[1]));
                        rq0 += el.mul_fast(a[1].mul_fast(a[3]));
                        rp1 += el.mul_fast(b[0].mul_fast(b[3]) + b[2].mul_fast(b[1]));
                        rq1 += el.mul_fast(b[1].mul_fast(b[3]));
                        rp2 += el.mul_fast(c[0].mul_fast(c[3]) + c[2].mul_fast(c[1]));
                        rq2 += el.mul_fast(c[1].mul_fast(c[3]));
                    }
                    tp0 += eh.mul_fast(rp0);
                    tq0 += eh.mul_fast(rq0);
                    tp1 += eh.mul_fast(rp1);
                    tq1 += eh.mul_fast(rq1);
                    tp2 += eh.mul_fast(rp2);
                    tq2 += eh.mul_fast(rq2);
                }
                a0 += e0.mul_fast(tp0) + e1.mul_fast(tq0);
                a1 += e0.mul_fast(tp1) + e1.mul_fast(tq1);
                a2 += e0.mul_fast(tp2) + e1.mul_fast(tq2);
            }
            let d21 = a2 - a1;
            let a3 = d21 + d21 + d21 + a0;
            let w0 = C::one() - z[0];
            let w1 = z[0];
            let dw = w1 - w0;
            let w2 = w1 + dw;
            let w3 = w2 + dw;
            let mut s0 = vec![
                eq_scale.mul_fast(w0).mul_fast(a0),
                eq_scale.mul_fast(w1).mul_fast(a1),
                eq_scale.mul_fast(w2).mul_fast(a2),
                eq_scale.mul_fast(w3).mul_fast(a3),
            ];
            if fit {
                let shift = (expected - s0[0] - s0[1]).mul_fast(half_c);
                for v in &mut s0 {
                    *v += shift;
                }
            }
            absorb_ext(ch, SC_ROUND, &s0);
            let r0 = C::challenge(ch, SC_CH);
            if fit {
                expected = super::field::interp_at(&s0, r0).unwrap();
            }
            eq_scale = eq_scale.mul_fast(w0 + r0.mul_fast(dw));
            rounds.push(s0);
            y.push(r0);

            let h0 = 1usize << (j - 1);
            let mut tabs_guard = TabsScrubGuard {
                tabs: Vec::with_capacity(nt),
                scrub: is_range_tab.clone(),
            };
            for t in 0..nt {
                let mut tab = Vec::with_capacity(h0);
                for m in 0..h0 {
                    let a = child_pair(
                        &srcs[t],
                        &lv_guard.levels[t],
                        depth,
                        cap_lv,
                        child_d,
                        2 * m,
                    );
                    let b = child_pair(
                        &srcs[t],
                        &lv_guard.levels[t],
                        depth,
                        cap_lv,
                        child_d,
                        2 * m + 1,
                    );
                    tab.push([
                        a[0] + r0.mul_fast(b[0] - a[0]),
                        a[1] + r0.mul_fast(b[1] - a[1]),
                        a[2] + r0.mul_fast(b[2] - a[2]),
                        a[3] + r0.mul_fast(b[3] - a[3]),
                    ]);
                }
                tabs_guard.tabs.push(tab);
                if child_d <= cap_lv {
                    lv_guard.drop_level(t, child_d);
                }
            }
            // Rounds 1..j: in-place fold on half-size `tabs_guard.tabs`.
            for i in 1..j {
                let (eq_lo, eq_hi, mid) = eq_factor(&z[i + 1..]);
                let (mut a0, mut a1, mut a2) = (C::zero(), C::zero(), C::zero());
                for t in 0..nt {
                    let [e0, e1] = eta[t];
                    let tab = &tabs_guard.tabs[t];
                    let (mut tp0, mut tq0, mut tp1, mut tq1, mut tp2, mut tq2) = (
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                        C::zero(),
                    );
                    for (hh, &eh) in eq_hi.iter().enumerate() {
                        let base = hh << mid;
                        let (mut rp0, mut rq0, mut rp1, mut rq1, mut rp2, mut rq2) = (
                            C::zero(),
                            C::zero(),
                            C::zero(),
                            C::zero(),
                            C::zero(),
                            C::zero(),
                        );
                        for (ll, &el) in eq_lo.iter().enumerate() {
                            let m = base | ll;
                            let a = tab[2 * m];
                            let b = tab[2 * m + 1];
                            let c = [
                                b[0] + (b[0] - a[0]),
                                b[1] + (b[1] - a[1]),
                                b[2] + (b[2] - a[2]),
                                b[3] + (b[3] - a[3]),
                            ];
                            rp0 += el.mul_fast(a[0].mul_fast(a[3]) + a[2].mul_fast(a[1]));
                            rq0 += el.mul_fast(a[1].mul_fast(a[3]));
                            rp1 += el.mul_fast(b[0].mul_fast(b[3]) + b[2].mul_fast(b[1]));
                            rq1 += el.mul_fast(b[1].mul_fast(b[3]));
                            rp2 += el.mul_fast(c[0].mul_fast(c[3]) + c[2].mul_fast(c[1]));
                            rq2 += el.mul_fast(c[1].mul_fast(c[3]));
                        }
                        tp0 += eh.mul_fast(rp0);
                        tq0 += eh.mul_fast(rq0);
                        tp1 += eh.mul_fast(rp1);
                        tq1 += eh.mul_fast(rq1);
                        tp2 += eh.mul_fast(rp2);
                        tq2 += eh.mul_fast(rq2);
                    }
                    a0 += e0.mul_fast(tp0) + e1.mul_fast(tq0);
                    a1 += e0.mul_fast(tp1) + e1.mul_fast(tq1);
                    a2 += e0.mul_fast(tp2) + e1.mul_fast(tq2);
                }
                let d21 = a2 - a1;
                let a3 = d21 + d21 + d21 + a0;
                let w0 = C::one() - z[i];
                let w1 = z[i];
                let dw = w1 - w0;
                let w2 = w1 + dw;
                let w3 = w2 + dw;
                let mut s = vec![
                    eq_scale.mul_fast(w0).mul_fast(a0),
                    eq_scale.mul_fast(w1).mul_fast(a1),
                    eq_scale.mul_fast(w2).mul_fast(a2),
                    eq_scale.mul_fast(w3).mul_fast(a3),
                ];
                if fit {
                    let shift = (expected - s[0] - s[1]).mul_fast(half_c);
                    for v in &mut s {
                        *v += shift;
                    }
                }
                absorb_ext(ch, SC_ROUND, &s);
                let r = C::challenge(ch, SC_CH);
                if fit {
                    expected = super::field::interp_at(&s, r).unwrap();
                }
                eq_scale = eq_scale.mul_fast(w0 + r.mul_fast(dw));
                let h_next = 1usize << (j - 1 - i);
                for tab in tabs_guard.tabs.iter_mut() {
                    for m in 0..h_next {
                        let a = tab[2 * m];
                        let b = tab[2 * m + 1];
                        tab[m] = [
                            a[0] + r.mul_fast(b[0] - a[0]),
                            a[1] + r.mul_fast(b[1] - a[1]),
                            a[2] + r.mul_fast(b[2] - a[2]),
                            a[3] + r.mul_fast(b[3] - a[3]),
                        ];
                    }
                    tab.truncate(h_next);
                }
                rounds.push(s);
                y.push(r);
            }
            let ch_vec: Vec<[C; 4]> = tabs_guard.tabs.iter().map(|tab| tab[0]).collect();
            drop(tabs_guard);
            (rounds, y, ch_vec)
        };
        if let Some(fg) = forge.filter(|f| !f.honest_layers) {
            forge_children(fg, fit, j + 1 == depth, claim, &rounds, &z, &y, &eta, &mut children);
        }
        absorb_ext(
            ch,
            FT_CHILDREN,
            &children
                .iter()
                .flat_map(|c| c.iter().copied())
                .collect::<Vec<_>>(),
        );
        let xi = C::challenge(ch, FT_LAYER);
        for (pq, c) in cur.iter_mut().zip(&children) {
            let [p0, q0, p1, q1] = *c;
            *pq = [p0 + xi * (p1 - p0), q0 + xi * (q1 - q0)];
        }
        let mut zn = vec![xi];
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(FtLayer { rounds, children });
    }
    drop(lv_guard);
    (FtBatchProof { roots, layers }, z)
}

/// [`prove_ft`] with an optional [`FtForge`].
pub fn prove_ft_forged<C: ChallengeField, F: FsChain>(
    trees: &[(Vec<C>, Vec<C>)],
    depth: usize,
    lie: Option<(usize, [C; 2])>,
    forge: Option<&FtForge<C>>,
    ch: &mut F,
) -> (FtBatchProof<C>, Vec<C>) {
    let srcs: Vec<LeafSrc<'_, C>> = trees
        .iter()
        .map(|(p, q)| LeafSrc::Slice { p, q })
        .collect();
    prove_ft_forged_src(&srcs, depth, lie, forge, vec![false; trees.len()], ch)
}

/// The forger's children of one layer (see [`FtForge`]).
#[allow(clippy::too_many_arguments)]
fn forge_children<C: ChallengeField>(
    fg: &FtForge<C>,
    fit: bool,
    last: bool,
    claim: C,
    rounds: &[Vec<C>],
    z: &[C],
    y: &[C],
    eta: &[[C; 2]],
    ch: &mut [[C; 4]],
) {
    let rel = |c: &[C; 4], e: &[C; 2]| e[0] * (c[0] * c[3] + c[2] * c[1]) + e[1] * (c[1] * c[3]);
    if fit {
        let fin = match (rounds.last(), y.last()) {
            (Some(r), Some(&yl)) => super::field::interp_at(r, yl).unwrap(),
            _ => claim,
        };
        let want = fin * super::field::eq_eval(z, y).unwrap().inverse().unwrap();
        let have = ch
            .iter()
            .zip(eta)
            .fold(C::zero(), |a, (c, e)| a + rel(c, e));
        let (t, e) = (fg.target, eta[fg.target]);
        let [_, _, p1, q1] = ch[t];
        if fg.on_q {
            ch[t][1] += (want - have) * (e[0] * p1 + e[1] * q1).inverse().unwrap();
        } else {
            ch[t][0] += (want - have) * (e[0] * q1).inverse().unwrap();
        }
    } else if last && !fg.leaf.is_empty() {
        let d = fg.d;
        let (mut num, mut den) = (C::zero(), C::zero());
        for &t in &fg.leaf {
            let ([p0, q0, p1, q1], [e0, e1]) = (ch[t], eta[t]);
            if fg.on_q {
                num += e0 * p1 + e1 * q1;
                den += e0 * p0 + e1 * (q0 + d);
            } else {
                num += e0 * q1;
                den += e0 * q0;
            }
        }
        let s = -(d * num * den.inverse().unwrap());
        let (i0, i1) = if fg.on_q { (1, 3) } else { (0, 2) };
        for &t in &fg.leaf {
            ch[t][i0] += d;
            ch[t][i1] += s;
        }
    }
}

/// LS-1: a shift `D` on a few `Y1` slots of cast `inst` with `<col, D> = 0`
/// for `L`, `H` (and `SP`, `SN` if saturable) and `<VAL, D> = -(b2 / b1)
/// delta`, so `Y2 - (b1 / b2) D` meets a claim raised by `delta / 2^f`.
fn ls1_shift<C: ChallengeField>(inst: &CastInst, delta: C, b1: C, b2: C) -> Vec<(usize, C)> {
    let tb = &inst.table;
    let mut cols = vec![tb.col_lo(), tb.col_hi()];
    if inst.sat() {
        cols.push(tb.col_sp());
        cols.push(tb.col_sn());
    }
    cols.push(match &inst.silu {
        Some(t) => t.code_order_honest(),
        None => tb.col_val(),
    });
    let m = cols.len();
    let rhs: Vec<C> = (0..m)
        .map(|r| if r + 1 == m { -(b2 * b1.inverse().unwrap()) * delta } else { C::zero() })
        .collect();
    // m slots whose column vectors are independent (greedy), then solve.
    let colv = |j: usize| -> Vec<C> { (0..m).map(|r| C::from_base(cols[r][j])).collect() };
    let mut basis: Vec<(usize, Vec<C>)> = Vec::new();
    let mut slots: Vec<usize> = Vec::new();
    for j in 1..cols[0].len() {
        let mut v = colv(j);
        for (p, u) in &basis {
            let f = v[*p];
            for (x, y) in v.iter_mut().zip(u) {
                *x -= f * *y;
            }
        }
        if let Some(p) = v.iter().position(|x| !x.is_zero()) {
            let inv = v[p].inverse().unwrap();
            v.iter_mut().for_each(|x| *x *= inv);
            basis.push((p, v));
            slots.push(j);
        }
        if slots.len() == m {
            break;
        }
    }
    let mut a: Vec<Vec<C>> = (0..m)
        .map(|r| {
            let mut row: Vec<C> = slots.iter().map(|&j| C::from_base(cols[r][j])).collect();
            row.push(rhs[r]);
            row
        })
        .collect();
    for c in 0..m {
        let p = (c..m).find(|&r| !a[r][c].is_zero()).expect("LS-1 slots independent");
        a.swap(c, p);
        let inv = a[c][c].inverse().unwrap();
        for v in a[c].iter_mut() {
            *v *= inv;
        }
        for r in 0..m {
            if r != c && !a[r][c].is_zero() {
                let f = a[r][c];
                for k in 0..=m {
                    let t = a[c][k];
                    a[r][k] -= f * t;
                }
            }
        }
    }
    slots.iter().enumerate().map(|(r, &j)| (j, a[r][m])).collect()
}

/// The point the prover pushes `Y2` and the `c` numerator at: the claim's,
/// or a stale one for a gate under [`set_silu_stale`].
fn y2_point<C: ChallengeField>(st: &LayerStmt, i: usize, claims: &[CastClaim<C>]) -> Vec<C> {
    if st.casts[i].silu.is_some() && SILU_STALE.with(|c| c.get()) {
        return stale_pts::<C>(i, st.casts[i].n());
    }
    claims[i].r_out.clone()
}

fn stale_pts<C: ChallengeField>(i: usize, n: usize) -> Vec<C> {
    (0..n).map(|j| C::from(1000 + 7 * (i * 31 + j) as u64)).collect()
}

/// Tree `t` in repetition `r`.
pub fn tree_rep(t: Tree, r: usize) -> Tree {
    match t {
        Tree::RangeWit {
            inst, leg, limb, ..
        } => Tree::RangeWit {
            inst,
            leg,
            limb,
            rep: r,
        },
        Tree::ReqWit { head, leg, .. } => Tree::ReqWit { head, leg, rep: r },
        Tree::CodeWit { inst, .. } => Tree::CodeWit { inst, rep: r },
        Tree::B1Limb { inst, limb, .. } => Tree::B1Limb { inst, limb, rep: r },
        Tree::YTab { ty, .. } => Tree::YTab { ty, rep: r },
        Tree::RangeTab { .. } => Tree::RangeTab { rep: r },
        Tree::ExpWit {
            head, block, hi, ..
        } => Tree::ExpWit {
            head,
            block,
            hi,
            rep: r,
        },
        Tree::ExpTab { hi, .. } => Tree::ExpTab { hi, rep: r },
    }
}

/// The repetition of tree `t`.
pub fn rep_of(t: Tree) -> usize {
    match t {
        Tree::RangeWit { rep, .. }
        | Tree::ReqWit { rep, .. }
        | Tree::CodeWit { rep, .. }
        | Tree::B1Limb { rep, .. }
        | Tree::YTab { rep, .. }
        | Tree::RangeTab { rep }
        | Tree::ExpWit { rep, .. }
        | Tree::ExpTab { rep, .. } => rep,
    }
}

/// An FT forger aimed at one tree (see [`FtForge`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FtCheat {
    /// The target tree; its `rep` names the repetition that carries the lie.
    pub tree: Tree,
    /// G3: lie at the root of `tree` and of its twin in every repetition so
    /// each rational identity holds; fit every layer.
    pub fit: bool,
    /// Leaf lie only: the twins in the other repetitions move too.
    pub all_reps: bool,
    /// Move `q` (else `p`).
    pub on_q: bool,
    /// With `fit`: the root lies only, every layer honest (G1 at layer 0).
    pub honest_layers: bool,
}

/// The identity group of a tree: the trees of its repetition that sum to
/// the same side, and those of the other side.
fn same_group(a: Tree, b: Tree, st: &LayerStmt) -> Option<bool> {
    if rep_of(a) != rep_of(b) {
        return None;
    }
    let ty = |i: usize| st.casts[i].fam();
    let range = |t: Tree| matches!(t, Tree::RangeWit { .. } | Tree::ReqWit { .. });
    match (a, b) {
        _ if range(a) && range(b) => Some(true),
        (x, Tree::RangeTab { .. }) | (Tree::RangeTab { .. }, x) if range(x) => Some(false),
        (Tree::CodeWit { inst: i, .. }, Tree::CodeWit { inst: j, .. }) => {
            (ty(i) == ty(j)).then_some(true)
        }
        (Tree::CodeWit { inst, .. }, Tree::YTab { ty: t, .. })
        | (Tree::YTab { ty: t, .. }, Tree::CodeWit { inst, .. }) => {
            (ty(inst) == t).then_some(false)
        }
        (Tree::ExpWit { hi: x, .. }, Tree::ExpWit { hi: y, .. }) => (x == y).then_some(true),
        (Tree::ExpWit { hi: x, .. }, Tree::ExpTab { hi: y, .. })
        | (Tree::ExpTab { hi: y, .. }, Tree::ExpWit { hi: x, .. }) => (x == y).then_some(false),
        _ => (a == b).then_some(true),
    }
}

/// The root lie `[target, 1]` on `t` so its identity holds, from every
/// tree's honest fraction sum `sums`.
fn identity_lie<C: ChallengeField>(t: Tree, st: &LayerStmt, sums: &[(Tree, C)]) -> [C; 2] {
    let (mut same, mut other) = (C::zero(), C::zero());
    for &(u, s) in sums {
        match same_group(t, u, st) {
            Some(true) if u != t => same += s,
            Some(false) => other += s,
            _ => {}
        }
    }
    [other - same, C::one()]
}

/// The [`FtForge`] of `fc` on one batch, or `None` if the batch does not
/// hold the target.
fn ft_forge_of<C: ChallengeField>(
    fc: &FtCheat,
    trees: &[Tree],
    reps: usize,
    st: &LayerStmt,
    sums: &[(Tree, C)],
) -> Option<FtForge<C>> {
    let target = trees.iter().position(|&t| t == fc.tree)?;
    let twins: Vec<usize> = (0..reps)
        .filter_map(|r| trees.iter().position(|&t| t == tree_rep(fc.tree, r)))
        .collect();
    let roots = if fc.fit {
        twins
            .iter()
            .map(|&k| (k, identity_lie(trees[k], st, sums)))
            .collect()
    } else {
        Vec::new()
    };
    let leaf = match (fc.fit, fc.all_reps) {
        (true, _) => Vec::new(),
        (false, true) => twins,
        (false, false) => vec![target],
    };
    Some(FtForge {
        roots,
        target,
        leaf,
        d: C::from(7u64),
        on_q: fc.on_q,
        honest_layers: fc.honest_layers,
    })
}

/// Honest fraction sums of every tree of `batches`, streamed via `srcs_of`.
fn tree_sums_src<'a, C: ChallengeField>(
    batches: &[(usize, Vec<Tree>)],
    srcs_of: &dyn Fn(&[Tree]) -> Vec<LeafSrc<'a, C>>,
) -> Vec<(Tree, C)> {
    let mut v = Vec::new();
    for (d, trees) in batches {
        for (t, src) in trees.iter().zip(srcs_of(trees)) {
            let [rp, rq] = src.root(*d);
            v.push((*t, rp * rq.inverse().unwrap()));
        }
    }
    v
}

/// One instance's witness. `codes` is the committed `c`; `leg_codes` (if set)
/// is the row the prover reads `L, H, SP, SN` from (a lie when it differs).
#[derive(Clone, Debug)]
pub struct CastWitness {
    pub w: Vec<B>,
    pub codes: Vec<usize>,
    pub leg_codes: Option<Vec<usize>>,
}

/// One requant head's witness: `sigma, m_lo, m_hi, A'_lo, B'_lo, z` per
/// element, and the `D` per row the prover uses (a lie when it differs from
/// the statement).
#[derive(Clone, Debug)]
pub struct ReqWitness {
    pub cols: [Vec<B>; requant::N_ATOMS],
    pub d: Vec<u64>,
}

/// The honest `(sigma, m)` of `z` at `D`: `sigma = [z < 0]` and
/// `m = |round_div(z, D)|` with ties toward zero.
pub fn honest_sigma_m(z: i128, d: u64) -> (u64, u64) {
    let d = d as i128;
    let dl = d - 1 - d / 2;
    ((z < 0) as u64, ((z.abs() + dl) / d) as u64)
}

/// A form-H witness from integer `z` and a per-element `(sigma, m)` rule.
/// The committed low limbs are the low `split` bits of the field legs, so a
/// leg outside its range shows up in the virtual high limb.
pub fn req_witness(
    ri: &ReqInst,
    split: u32,
    z: &[i128],
    d: &[u64],
    sm: &dyn Fn(usize, i128, u64) -> (u64, u64),
) -> ReqWitness {
    let n = 1usize << ri.n();
    assert_eq!(z.len(), n);
    let mut cols: [Vec<B>; requant::N_ATOMS] = Default::default();
    for (x, &zx) in z.iter().enumerate() {
        let dx = d[x >> ri.col_vars()];
        for (c, v) in cols.iter_mut().zip(req_row(split, x, zx, dx, sm)) {
            c.push(v);
        }
    }
    ReqWitness {
        cols,
        d: d.to_vec(),
    }
}

/// The 6 witness values of element `x` (`z`, row `D`, rule `sm`).
#[inline]
fn req_row(split: u32, x: usize, zx: i128, dx: u64, sm: &dyn Fn(usize, i128, u64) -> (u64, u64)) -> [B; requant::N_ATOMS] {
    let mask = (1u64 << split) - 1;
    let (sg, m) = sm(x, zx, dx);
    let (di, s, mi) = (dx as i128, 1 - 2 * sg as i128, m as i128);
    let a = s * zx - mi * di + (di - 1 - di / 2);
    let b = di / 2 + mi * di - s * zx;
    let low = |v: i128| B::from(canon(embed_i128(v)) & mask);
    [B::from(sg), B::from(m & mask), B::from(m >> split), low(a), low(b), embed_i128(zx)]
}

/// [`req_witness`] with the honest rule, in parallel: the same values (each
/// element is a pure function of `z[x]` and its row `D`).
pub fn req_witness_honest(ri: &ReqInst, split: u32, z: &[i128], d: &[u64]) -> ReqWitness {
    use rayon::prelude::*;
    const CH: usize = 1 << 14;
    let n = 1usize << ri.n();
    assert_eq!(z.len(), n);
    let cv = ri.col_vars();
    let sm = |_: usize, z: i128, dd: u64| honest_sigma_m(z, dd);
    let mut cols: [Vec<B>; requant::N_ATOMS] = std::array::from_fn(|_| vec![B::from(0u64); n]);
    // Each worker writes the 6 columns of its chunk in place: no row array.
    let mut per: Vec<Vec<&mut [B]>> = (0..n.div_ceil(CH)).map(|_| Vec::new()).collect();
    for col in cols.iter_mut() {
        for (ci, c) in col.chunks_mut(CH).enumerate() {
            per[ci].push(c);
        }
    }
    per.into_par_iter().enumerate().for_each(|(ci, mut cs)| {
        for i in 0..cs[0].len() {
            let x = ci * CH + i;
            let v = req_row(split, x, z[x], d[x >> cv], &sm);
            for (k, c) in cs.iter_mut().enumerate() {
                c[i] = v[k];
            }
        }
    });
    ReqWitness { cols, d: d.to_vec() }
}

/// Where a forger lies outside its witness.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cheat {
    /// Set prologue root 0 so the range identity holds (rep 1 only).
    pub lie_range_root: bool,
    /// X7 with `VAL` at weight 1 and `eps'` on `L` (not the spec).
    pub old_x7: bool,
    /// X6 with the `Y` openings before `C_n` (not the spec).
    pub x6_swap: bool,
    /// Absorb this `qb` in `req/params` instead of the derived one.
    pub req_params_qb: Option<u32>,
    /// Exp: add `.2` to the split part `v_b` of `(h, b) = (.0, .1)`.
    pub exp_split_add: Option<(usize, usize, u64)>,
    /// Exp: take the same amount off the next block, so the split sums.
    pub exp_split_balance: bool,
    /// Exp: add `.1` to `Y_lo[.0]` (or `Y_hi` if `.2`) before the commit.
    pub exp_y_add: Option<(usize, u64, bool)>,
    /// Exp: build `Y_lo` from `lo + 1` (an index shifted by 1).
    pub exp_y_shift: bool,
    /// Exp: weight the `lo`, `hi` trees and `Y` at the zero point, a point
    /// fixed before the index commitment, instead of `rho_b`.
    pub exp_weight_zero: bool,
    /// Exp: a transcript order of [`ExpOrder`] other than the spec's.
    pub exp_order: ExpOrder,
    /// Exp: the caller claims `v + .1` for head `.0` (tests apply it).
    pub exp_claim_add: Option<(usize, u64)>,
    /// Exp: block `(h, b)`'s E3 rounds fitted to the verifier's claim (the
    /// adaptive continuation: every round sum passes, E4 must bite).
    pub exp_fit: Option<(usize, usize)>,
    /// Requant: the Q DS rounds fitted to the verifier's claim (the zero
    /// check term left out), so every round sum passes and Q4 must bite.
    pub req_fit: bool,
    /// Exp: set the root of the first `lo` witness tree (rep 0) so the LS
    /// identity holds (the exp twin of `lie_range_root`).
    pub exp_lie_root: bool,
    /// An adaptive FT forger aimed at one tree.
    pub ft: Option<FtCheat>,
    /// Push `Y1` from `leg_codes` (the legs' row), `Y2` from the codes.
    pub y1_from_legs: bool,
    /// X7: each cast-type IP DS fitted to the verifier's claim.
    pub ip_fit: bool,
    /// Exp: block `(h, b)` sends `lo + 7`, `hi - 7 / 2^LB` (E4, E5 kept).
    pub exp_final_shift: Option<(usize, usize)>,
    /// LS-1 against cast `.0`: `ls/batch` drawn before the `Y` roots, the
    /// claim raised by `.1 / 2^f` (tests apply it) and met through `Y`.
    pub ls1: Option<(usize, u64)>,
    /// C2': the first `Y` slot values at `zeta` of commitment `.0` (2 or
    /// 3) sent as `v_0 + X D`, `v_1 - D` (their `E` combination kept).
    pub c2p_val_shift: Option<u8>,
    /// Unit `.0` (cast or requant head `.1`): its range trees hold 0 for
    /// every out-of-range limb (counted in `M_R`), its DS is fitted to the
    /// verifier's claim; with `.2` the last committed final is solved so C4
    /// or Q4 holds and only the stack opening can refuse.
    pub range_fit: Option<(super::site::UnitKind, usize, bool)>,
    /// The range-table tree's `M` with 1 entry per repetition solved after
    /// `gamma_R` so every range identity holds (`M_R` committed honestly).
    pub mr_solve: bool,
    /// Commit `C_n` with code `.2` at element `.1` of cast `.0` (the LS,
    /// the trees and the claims keep the witness codes).
    pub code_commit: Option<(usize, usize, usize)>,
    /// With `y1_from_legs`: the `Y`-table trees from the codes' `Y1`.
    pub ytab_codes: bool,
    /// With `ytab_codes`: the `Y` slot values at `zeta` from the codes' `Y1`.
    pub yzeta_codes: bool,
    /// X7 IP DS and finals from the legs' `Y1` (the commitment keeps the
    /// codes' `Y1`); slot values from the commitment (1) or the legs (2).
    pub ip_legs: u8,
    /// Commit `smax` with `.1` added at column entry `.0`.
    pub smax_add: Option<(usize, u64)>,
    /// X0 rounds fitted to the verifier's claim, final from the commitment.
    pub x0_fit: bool,
    /// The X7 `TabExp` DS forger (see [`TabIp`]).
    pub tab_ip: TabIp,
    /// Option (c): the prover's X7 `SEG` column holds 0 on the padding rows
    /// past `256 |Fset|` (T-3's default), not `row >> 8`.
    pub seg_pad_zero: bool,
    /// Option (c): the prover's X7 `SEG` column holds `.1` at row `.0`.
    pub seg_row: Option<(usize, u64)>,
}

/// How a forger meets a `TabExp` IP claim that `Y_lo` does not meet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TabIp {
    #[default]
    Spec,
    /// Rounds fitted to the claim, final and slot values from `Y_lo`.
    Fit,
    /// Rounds and final from `Y_lo'` (1 entry moved to meet the claim),
    /// slot values from the committed `Y_lo`.
    AdjIp,
    /// `Y_lo'` committed and opened; the `TabExp` tree keeps `Y_lo`.
    AdjCommit,
}

/// [`Cheat::c2p_val_shift`] on 1 coordinate run `v`: `Y~` is unchanged.
pub(crate) fn c2p_shift<C: ChallengeField>(v: &mut [C]) {
    let d = C::from(5u64);
    v[0] += C::basis(1) * d;
    v[1] -= d;
}

/// Phase-1 data of the layer.
pub struct Phase1 {
    pub oracle: Oracle,
    /// `(u32 id, root)` in absorb order.
    pub roots: Vec<(u32, Root)>,
    /// Index into `roots` where `exp/denom` goes (P2 row 6).
    pub denom_at: Option<usize>,
    /// Index into `roots` where `global/hfracs` goes (P2 row 11, before the
    /// `mlp.h` stack of option (c)).
    pub hfracs_at: Option<usize>,
    /// Per instance, per leg, per limb: the limb column.
    limbs: Vec<Vec<Vec<Vec<B>>>>,
    /// The same as the range trees hold ([`Cheat::range_fit`] stand-ins).
    range_limbs: Vec<Vec<Vec<Vec<B>>>>,
    /// Per instance: `w, L, H, SP, SN` columns.
    atoms: Vec<[Vec<B>; 5]>,
    /// Per head: the 6 leg columns.
    req_legs: Vec<[Vec<B>; requant::N_LEGS]>,
    mr: Vec<u64>,
    /// Per instance: form B1 `l0, l1, l2` (empty without B1).
    b1_limbs: Vec<[Vec<B>; 3]>,
    /// Ids of the exp block stack roots (an order forger defers them).
    pub exp_ids: Vec<u32>,
    /// Holder of the groups still marked in `dev_groups`.
    dev: Option<Box<dyn Phase1Cols>>,
    dev_groups: u8,
}

/// A non-host holder of the phase-1 private columns (a device twin of
/// [`phase1_x`]). The harness reads a group once, before the prover first
/// needs it ([`Phase1::ensure_host`]); `scrub` zeroes the holder's memory.
/// The trait has no CUDA type: the holder owns its handle.
pub trait Phase1Cols: Send {
    /// Per instance, per leg, per limb: the limb column.
    fn limbs(&self) -> Vec<Vec<Vec<Vec<B>>>>;
    /// The columns the range trees hold (equal to `limbs` when honest).
    fn range_limbs(&self) -> Vec<Vec<Vec<Vec<B>>>>;
    /// Per instance: `w, L, H, SP, SN`.
    fn atoms(&self) -> Vec<[Vec<B>; 5]>;
    /// Per head: the 6 requant leg columns.
    fn req_legs(&self) -> Vec<[Vec<B>; requant::N_LEGS]>;
    /// Zero the columns in the holder's memory.
    fn scrub(&mut self);
    /// The concrete holder, for the device prover that owns its type.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
    /// True when the full `M_R` column lives on the device (C2' only, 0 host counts).
    fn mr_on_dev(&self) -> bool {
        false
    }
}

/// Device phase 1: what a device holder already built, so [`phase1_dev`] skips it.
pub struct P1DevSpec {
    /// Per cast instance: its columns, stacks and codes live on the device
    /// (no atoms, legs, limbs, stack message or code stack on the host).
    pub skip_cast: Vec<bool>,
    /// `M_R` counts of the device-held limb columns, added to the host counts.
    pub mr_part: SecretVec<u64>,
    /// The holder; `Phase1::scrub` and the drop call its `scrub`.
    pub holder: Box<dyn Phase1Cols>,
}

/// Borrowed host columns of a [`Phase1`] ([`Phase1::host_cols`]).
pub struct HostCols<'a> {
    /// Per instance, per leg, per limb.
    pub limbs: &'a [Vec<Vec<Vec<B>>>],
    /// Per instance: `w, L, H, SP, SN`.
    pub atoms: &'a [[Vec<B>; 5]],
    /// Per head: the 6 requant leg columns.
    pub req_legs: &'a [[Vec<B>; requant::N_LEGS]],
    /// The `M_R` multiplicities.
    pub mr: &'a [u64],
}

/// Where a group of phase-1 columns lives ([`Phase1::from_parts`]).
pub enum ColSource<T> {
    Host(T),
    /// Read through the [`Phase1Cols`] holder.
    Device,
}

const G_LIMBS: u8 = 1;
const G_ATOMS: u8 = 2;
const G_REQ: u8 = 4;

/// Zero a column in place, up to its capacity, with writes the optimiser
/// keeps (R-SC3: private columns are scrubbed before the memory is freed).
/// Large columns are cut into rayon chunks; every byte is still written.
fn scrub_vec<T: Copy + Default>(v: &mut Vec<T>) {
    crate::wipe::scrub_vec(v);
}

/// Zero 1 field copy of the range multiplicities M_R (a private column).
fn scrub_mr<C: Copy>(v: &mut Vec<C>, _what: &'static str) {
    #[cfg(test)]
    let held = !crate::wipe::is_zero(&v[..]);
    #[cfg(test)]
    if MR_SCRUB_SKIP.with(|c| c.get()) {
        MR_SCRUB_READBACK.with(|c| c.borrow_mut().push((_what, held, crate::wipe::is_zero(&v[..]))));
        return;
    }
    crate::wipe::scrub_vec(v);
    #[cfg(test)]
    MR_SCRUB_READBACK.with(|c| c.borrow_mut().push((_what, held, crate::wipe::is_zero(&v[..]))));
}

/// Drop-scrubbing holder for checkpoint levels of an FT batch (normal exit and unwind).
/// Records 1 `"range_tab"` summary per `RangeTab` tree in `MR_SCRUB_READBACK`.
struct FtLevelsGuard<C: Copy> {
    levels: Vec<Vec<Vec<(C, C)>>>,
    is_range_tab: Vec<bool>,
    #[allow(dead_code)]
    held: Vec<bool>,
    #[allow(dead_code)]
    all_zero: Vec<bool>,
}

impl<C: Copy> FtLevelsGuard<C> {
    fn new(levels: Vec<Vec<Vec<(C, C)>>>, is_range_tab: Vec<bool>) -> Self {
        let n = levels.len();
        FtLevelsGuard {
            levels,
            is_range_tab,
            held: vec![false; n],
            all_zero: vec![true; n],
        }
    }

    fn scrub_level(&mut self, t: usize, v: &mut Vec<(C, C)>) {
        if !self.is_range_tab[t] || v.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.held[t] |= !crate::wipe::is_zero(&v[..]);
        }
        #[cfg(test)]
        if MR_SCRUB_SKIP.with(|c| c.get()) {
            self.all_zero[t] &= crate::wipe::is_zero(&v[..]);
            return;
        }
        crate::wipe::scrub_vec(v);
        #[cfg(test)]
        {
            self.all_zero[t] &= crate::wipe::is_zero(&v[..]);
        }
    }

    fn drop_level(&mut self, t: usize, l: usize) {
        let mut v = std::mem::take(&mut self.levels[t][l]);
        self.scrub_level(t, &mut v);
        drop(v);
    }
}

impl<C: Copy> Drop for FtLevelsGuard<C> {
    fn drop(&mut self) {
        for t in 0..self.levels.len() {
            if !self.is_range_tab[t] {
                continue;
            }
            for l in 0..self.levels[t].len() {
                let mut v = std::mem::take(&mut self.levels[t][l]);
                self.scrub_level(t, &mut v);
                drop(v);
            }
            #[cfg(test)]
            MR_SCRUB_READBACK.with(|c| {
                c.borrow_mut().push(("range_tab", self.held[t], self.all_zero[t]));
            });
        }
    }
}

/// Drop-scrubbing holder for sum-check working tables carrying `RangeTab` data.
struct TabsScrubGuard<T: Copy> {
    tabs: Vec<Vec<T>>,
    scrub: Vec<bool>,
}

impl<T: Copy> Drop for TabsScrubGuard<T> {
    fn drop(&mut self) {
        #[cfg(test)]
        if MR_SCRUB_SKIP.with(|c| c.get()) {
            return;
        }
        for (v, &s) in self.tabs.iter_mut().zip(&self.scrub) {
            if s && v.capacity() > 0 {
                crate::wipe::scrub_vec(v);
            }
        }
    }
}

/// Drop-scrubbing holder for one field copy of `M_R` (normal exit and unwind).
struct MrGuard<C: Copy> {
    v: Vec<C>,
    what: &'static str,
}

impl<C: Copy> Drop for MrGuard<C> {
    fn drop(&mut self) {
        scrub_mr(&mut self.v, self.what);
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: per M_R copy scrubbed, (copy, held nonzero words, reads zero).
    static MR_SCRUB_READBACK: std::cell::RefCell<Vec<(&'static str, bool, bool)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Test control (DEC-53 G-1): when set, `scrub_mr` records but does not scrub.
    static MR_SCRUB_SKIP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Oracle {
    /// Zero every committed message and C2' cell, keeping the lengths (the vectors in parallel).
    pub fn scrub(&mut self) {
        let mut all: Vec<&mut Vec<B>> = self.msgs.values_mut().map(|(m, _)| m).chain(self.multi.values_mut()).collect();
        crate::wipe::scrub_vecs(&mut all);
    }
}

impl Phase1 {
    /// Zero the private columns: limbs, atoms, requant legs, `M_R` and the
    /// oracle messages. Lengths stay, so a test can read them back as 0.
    /// The column vectors are zeroed in parallel (the same words, each by `scrub_vec`).
    pub fn scrub(&mut self) {
        let mut cols: Vec<&mut Vec<B>> = self.limbs.iter_mut().chain(self.range_limbs.iter_mut()).flatten().flatten().collect();
        cols.extend(self.atoms.iter_mut().flatten());
        cols.extend(self.req_legs.iter_mut().flatten());
        cols.extend(self.b1_limbs.iter_mut().flatten());
        cols.extend(self.oracle.msgs.values_mut().map(|(m, _)| m));
        cols.extend(self.oracle.multi.values_mut());
        crate::wipe::scrub_vecs(&mut cols);
        scrub_vec(&mut self.mr);
        if let Some(d) = self.dev.as_mut() {
            d.scrub();
        }
    }

    /// Assemble phase 1 from parts a device twin produced. `roots` are the
    /// `(id, root)` in absorb order, `denom_at` and `hfracs_at` the rows of
    /// `exp/denom` and `global/hfracs` in it (as [`phase1_x`] sets them).
    /// A `Device` group needs `dev`; with none it is refused by name.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        oracle: Oracle,
        roots: Vec<(u32, Root)>,
        denom_at: Option<usize>,
        hfracs_at: Option<usize>,
        exp_ids: Vec<u32>,
        mr: Vec<u64>,
        limbs: ColSource<(Vec<Vec<Vec<Vec<B>>>>, Vec<Vec<Vec<Vec<B>>>>)>,
        atoms: ColSource<Vec<[Vec<B>; 5]>>,
        req_legs: ColSource<Vec<[Vec<B>; requant::N_LEGS]>>,
        dev: Option<Box<dyn Phase1Cols>>,
    ) -> Result<Phase1, &'static str> {
        let mut groups = 0u8;
        let (limbs, range_limbs) = match limbs {
            ColSource::Host(x) => x,
            ColSource::Device => (groups |= G_LIMBS, (Vec::new(), Vec::new())).1,
        };
        let atoms = match atoms {
            ColSource::Host(x) => x,
            ColSource::Device => (groups |= G_ATOMS, Vec::new()).1,
        };
        let req_legs = match req_legs {
            ColSource::Host(x) => x,
            ColSource::Device => (groups |= G_REQ, Vec::new()).1,
        };
        if groups != 0 && dev.is_none() {
            return Err("Phase1::from_parts: a Device group without a Phase1Cols holder");
        }
        if denom_at.is_some_and(|k| k > roots.len()) || hfracs_at.is_some_and(|k| k > roots.len()) {
            return Err("Phase1::from_parts: denom_at or hfracs_at beyond the root list");
        }
        Ok(Phase1 {
            oracle,
            roots,
            denom_at,
            hfracs_at,
            limbs,
            range_limbs,
            atoms,
            req_legs,
            mr,
            b1_limbs: Vec::new(),
            exp_ids,
            dev,
            dev_groups: groups,
        })
    }

    /// The device holder of a [`phase1_dev`] phase 1.
    pub fn dev_holder(&mut self) -> Option<&mut (dyn Phase1Cols + 'static)> {
        self.dev.as_deref_mut()
    }

    /// The columns the range trees of instance `i` hold: the limbs
    /// themselves unless a forger planted stand-ins.
    pub fn range_of(&self, i: usize) -> &Vec<Vec<Vec<B>>> {
        match self.range_limbs.get(i) {
            Some(r) if r.iter().any(|l| !l.is_empty()) => r,
            _ => &self.limbs[i],
        }
    }

    /// Host views of the columns for a device prover that uploads them
    /// instead of rebuilding them. Reads every `Device` group first.
    pub fn host_cols(&mut self) -> HostCols<'_> {
        self.ensure_host();
        HostCols { limbs: &self.limbs, atoms: &self.atoms, req_legs: &self.req_legs, mr: &self.mr }
    }

    /// The root ids equal the ids the statement lists, in order.
    pub fn check_order(&self, st: &LayerStmt) -> bool {
        self.roots.iter().map(|r| r.0).eq(ids_in_order(st))
    }

    /// Read every `Device` group from the holder (once). No-op for host.
    pub fn ensure_host(&mut self) {
        let Some(d) = self.dev.as_ref() else { return };
        if self.dev_groups & G_LIMBS != 0 {
            self.limbs = d.limbs();
            self.range_limbs = d.range_limbs();
        }
        if self.dev_groups & G_ATOMS != 0 {
            self.atoms = d.atoms();
        }
        if self.dev_groups & G_REQ != 0 {
            self.req_legs = d.req_legs();
        }
        self.dev_groups = 0;
    }
    /// Worker-path drop body: hand host Secret columns to the scrub worker
    /// BEFORE `dev.scrub()` so a panicking device scrub never drops host
    /// columns unzeroed, and drain on unwind so zeroing finishes before exit.
    fn drop_worker(&mut self) {
        let limbs = std::mem::take(&mut self.limbs);
        let range_limbs = std::mem::take(&mut self.range_limbs);
        let atoms = std::mem::take(&mut self.atoms);
        let req_legs = std::mem::take(&mut self.req_legs);
        let b1_limbs = std::mem::take(&mut self.b1_limbs);
        let mr = std::mem::take(&mut self.mr);
        let msgs = std::mem::take(&mut self.oracle.msgs);
        let multi = std::mem::take(&mut self.oracle.multi);
        crate::wipe::defer(move || {
            let (mut limbs, mut range_limbs, mut atoms, mut req_legs) = (limbs, range_limbs, atoms, req_legs);
            let (mut b1_limbs, mut mr, mut msgs, mut multi) = (b1_limbs, mr, msgs, multi);
            let cols = limbs.iter_mut().chain(range_limbs.iter_mut());
            cols.flatten().flatten().for_each(scrub_vec);
            atoms.iter_mut().flatten().for_each(scrub_vec);
            req_legs.iter_mut().flatten().for_each(scrub_vec);
            b1_limbs.iter_mut().flatten().for_each(scrub_vec);
            scrub_vec(&mut mr);
            msgs.values_mut().for_each(|(m, _)| scrub_vec(m));
            multi.values_mut().for_each(scrub_vec);
        });
        if let Some(d) = self.dev.as_mut() {
            struct DrainOnPanic;
            impl Drop for DrainOnPanic {
                fn drop(&mut self) {
                    if std::thread::panicking() {
                        crate::wipe::drain();
                    }
                }
            }
            let _guard = DrainOnPanic;
            d.scrub();
        }
    }
}

/// Also on unwind and on every early return.
impl Drop for Phase1 {
    fn drop(&mut self) {
        if !crate::wipe::scrub_worker_on() {
            self.scrub();
            return;
        }
        self.drop_worker();
    }
}

/// [`phase1_x`] for a slice without exp heads.
pub fn phase1(st: &LayerStmt, wits: &[CastWitness], rws: &[ReqWitness]) -> Phase1 {
    phase1_x(st, wits, rws, None)
}

/// Commit the layer's phase-1 columns in P2 order: cast stacks of rows 1-3,
/// exp block stacks and `smax`, (`exp/denom`), requant stacks, the other
/// cast stacks, `C_n`, `M_R`.
pub fn phase1_x(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
) -> Phase1 {
    phase1_c(st, wits, rws, ew, &Cheat::default())
}

/// `legs_of(..)[li]` without the per-element vector.
#[inline]
fn leg_at(sat: bool, li: usize, w: B, l: B, h: B, sp: B, sn: B) -> B {
    let one = B::from(1u64);
    match (sat, li) {
        (true, 0) => (one - sp - sn) * (w - l),
        (true, 1) => (one - sp - sn) * (h - w),
        (true, _) => sp * (w - l) + sn * (h - w),
        (false, 0) => w - l,
        (false, _) => h - w,
    }
}

/// [`phase1_x`] with the phase-1 lies of `cheat` (`range_fit`,
/// `code_commit`, `smax_add`).
pub fn phase1_c(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    cheat: &Cheat,
) -> Phase1 {
    phase1_inner(st, wits, rws, ew, cheat, None)
}

/// [`phase1_x`] for a layer whose cast columns a device holder built: the
/// skipped casts commit nothing here (their roots are the zero roots the C2'
/// hook returns for main ids) and their `M_R` counts come from the holder.
pub fn phase1_dev(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    spec: P1DevSpec,
) -> Phase1 {
    assert!(st.c2p, "phase1_dev: C2' only (the skipped stacks have zero roots)");
    phase1_inner(st, wits, rws, ew, &Cheat::default(), Some(spec))
}

/// R-201: the zero Smax root of a device-held column is a placeholder that only
/// the C2' main commitment (device path, no cheat) replaces; refuse otherwise.
pub(crate) fn smax_placeholder_guard(device_spec: bool, c2p: bool, no_cheat: bool) {
    assert!(
        device_spec && c2p && no_cheat,
        "Smax: a device-held column needs phase1_dev under C2' (a zero placeholder root must never reach the transcript or the proof)"
    );
}

fn phase1_inner(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    cheat: &Cheat,
    mut spec: Option<P1DevSpec>,
) -> Phase1 {
    use super::site::UnitKind;
    // The device part is the start of `M_R` (counts add, so the order does not matter): no second
    // 2^(rt+1) word array, no zero-page read-then-write storm, no add pass. `mr` is a `SecretVec`
    // until `Phase1` owns it, so an unwind scrubs it.
    let mr_on_dev = spec.as_ref().is_some_and(|sp| sp.holder.mr_on_dev());
    let mut mr: SecretVec<u64> = match spec.as_mut() {
        Some(sp) if mr_on_dev => {
            assert!(st.c2p && sp.mr_part.is_empty(), "phase1_dev: mr_on_dev requires C2' and an empty host mr_part");
            SecretVec::new(Vec::new())
        }
        Some(sp) => {
            assert_eq!(sp.mr_part.len(), 1 << (st.rt + 1), "phase1_dev: the device M_R has the wrong length");
            std::mem::replace(&mut sp.mr_part, SecretVec::new(Vec::new()))
        }
        None => SecretVec::new(vec![0u64; 1 << (st.rt + 1)]),
    };
    let skip_of = |i: usize| spec.as_ref().is_some_and(|s| s.skip_cast.get(i).copied().unwrap_or(false));
    let fit_of = |k: UnitKind, i: usize| matches!(cheat.range_fit, Some((u, j, _)) if u == k && j == i);
    let stand_in = |v: B, b: u32, on: bool| if on && canon(v) >> b != 0 { B::from(0u64) } else { v };
    let rt = st.rt;
    let widths = st.widths();
    let mut oracle = Oracle::default();
    let mut all_limbs = Vec::new();
    let mut all_range = Vec::new();
    let mut all_atoms = Vec::new();
    let mut b1_tmp = B1Tmp::default();
    use ark_ff::Field;
    use rayon::prelude::*;
    // `range::entry_index` per value, with the region offsets found once.
    let blocks1 = range::region1_blocks(rt, &widths);
    // Columns to count into `M_R`, by limb width (counted after both loops).
    let mut by_width: std::collections::BTreeMap<u32, Vec<(usize, usize, usize)>> = Default::default();
    for (ci, (inst, wt)) in st.casts.iter().zip(wits).enumerate() {
        if skip_of(ci) {
            // Device-held: nothing is built on the host.
            all_limbs.push(Vec::new());
            all_range.push(Vec::new());
            all_atoms.push(Default::default());
            b1_tmp.limbs.push([Vec::new(), Vec::new(), Vec::new()]);
            b1_tmp.oh.push(SecretVec::new(Vec::new()));
            continue;
        }
        let on = fit_of(UnitKind::Cast, ci);
        let n = inst.n();
        let lc = wt.leg_codes.as_ref().unwrap_or(&wt.codes);
        let rows: Vec<_> = lc.par_iter().map(|&c| inst.table.rows[c]).collect();
        let col = |f: &(dyn Fn(usize) -> B + Sync)| (0..1usize << n).into_par_iter().map(f).collect::<Vec<B>>();
        let atoms = [
            wt.w.clone(),
            col(&|x| embed_i128(rows[x].lo as i128)),
            col(&|x| embed_i128(rows[x].hi as i128)),
            col(&|x| B::from(rows[x].sp as u64)),
            col(&|x| B::from(rows[x].sn as u64)),
        ];
        let legs = inst.legs(rt);
        let two_rt = B::from(2u64).pow([rt as u64]);
        let mask = (1u64 << rt) - 1;
        let mut leg_limbs: Vec<Vec<Vec<B>>> = Vec::with_capacity(legs.len());
        let mut rng_limbs: Vec<Vec<Vec<B>>> = Vec::with_capacity(legs.len());
        for (li, ws) in legs.iter().enumerate() {
            // `limbs_of` with its powers of 2^RT and the inverse hoisted.
            let nc = ws.len() - 1;
            let mut pw = Vec::with_capacity(nc);
            let mut sc = B::from(1u64);
            for _ in 0..nc {
                pw.push(sc);
                sc *= two_rt;
            }
            let inv = sc.inverse().expect("2^k != 0");
            let g: Vec<B> = col(&|x| leg_at(inst.sat(), li, atoms[0][x], atoms[1][x], atoms[2][x], atoms[3][x], atoms[4][x]));
            let mut ll: Vec<Vec<B>> = (0..nc)
                .map(|k| g.par_iter().map(|&v| B::from((canon(v) >> (rt as usize * k)) & mask)).collect())
                .collect();
            ll.push(
                g.par_iter()
                    .map(|&v| {
                        let u = canon(v);
                        let mut acc = B::from(0u64);
                        for (k, p) in pw.iter().enumerate() {
                            acc += *p * B::from((u >> (rt as usize * k)) & mask);
                        }
                        (v - acc) * inv
                    })
                    .collect(),
            );
            // Honest: the range trees hold the limbs themselves (no copy).
            let rl: Vec<Vec<B>> = if on {
                ll.iter().zip(ws).map(|(c, &b)| c.par_iter().map(|&v| stand_in(v, b, on)).collect()).collect()
            } else {
                Vec::new()
            };
            for k in 0..ll.len() {
                by_width.entry(ws[k]).or_default().push((all_range.len(), li, k));
            }
            leg_limbs.push(ll);
            rng_limbs.push(rl);
        }
        all_limbs.push(leg_limbs);
        all_range.push(rng_limbs);
        all_atoms.push(atoms);
        if inst.b1.is_some() {
            with_b1_sim(|sim| {
                let c = &sim.cols;
                b1_tmp.limbs.push([b1_col(&c.l0), b1_col(&c.l1), b1_col(&c.l2)]);
                b1_tmp.oh.push(SecretVec::new(b1_col(&c.oh)));
            });
            for (k, wd) in super::b1::LIMB_W.iter().enumerate() {
                by_width.entry(*wd).or_default().push((usize::MAX - 1, ci, k));
            }
        } else {
            b1_tmp.limbs.push([Vec::new(), Vec::new(), Vec::new()]);
            b1_tmp.oh.push(SecretVec::new(Vec::new()));
        }
    }
    let mut req_leg_cols = Vec::new();
    let mut req_dev_heads: Vec<usize> = Vec::new();
    for (h, rw) in rws.iter().enumerate() {
        let ri = &st.reqs[h];
        let ws = st.req_widths(h);
        let on = fit_of(UnitKind::Req, h);
        if rw.cols[0].is_empty() {
            // Device-held witness: its legs and `M_R` counts stay on the device.
            assert!(!on, "a device-held requant head takes no range-fit lie");
            req_dev_heads.push(h);
            req_leg_cols.push(Default::default());
            continue;
        }
        let rows: Vec<[B; requant::N_LEGS]> = (0..1usize << ri.n())
            .into_par_iter()
            .map(|x| {
                let dx = rw.d[x >> ri.col_vars()];
                let c = |k: usize| rw.cols[k][x];
                req_legs(rt, c(0), c(1), c(2), c(3), c(4), c(5), B::from(dx), B::from(dx / 2))
            })
            .collect();
        let legs: [Vec<B>; requant::N_LEGS] =
            std::array::from_fn(|t| rows.par_iter().map(|r| stand_in(r[t], ws[t], on)).collect());
        for t in 0..requant::N_LEGS {
            by_width.entry(ws[t]).or_default().push((usize::MAX, h, t));
        }
        req_leg_cols.push(legs);
    }
    // `M_R` per width over all its columns in parallel: few local u32 tables
    // of 2^b, then 1 merge (sums, so the order does not matter).
    let base_of = |b: u32| -> Option<usize> {
        if b > 63 {
            None
        } else if b == rt {
            Some(0usize)
        } else {
            blocks1.iter().find(|&&(bb, _)| bb == b).map(|&(_, off)| (1usize << rt) + off as usize)
        }
    };
    if mr_on_dev {
        assert!(by_width.is_empty(), "phase1_dev: mr_on_dev requires every cast and requant limb on device");
    }
    for (b, cs) in by_width {
        let Some(base) = base_of(b) else { continue };
        let w = 1usize << b;
        let cols: Vec<&[B]> = cs
            .iter()
            .map(|&(i, l, k)| {
                if i == usize::MAX {
                    req_leg_cols[l][k].as_slice()
                } else if i == usize::MAX - 1 {
                    b1_tmp.limbs[l][k].as_slice()
                } else if all_range[i][l].is_empty() {
                    all_limbs[i][l][k].as_slice()
                } else {
                    all_range[i][l][k].as_slice()
                }
            })
            .collect();
        let chunks: Vec<&[B]> = cols.iter().flat_map(|c| c.chunks(1 << 20)).collect();
        let nt = rayon::current_num_threads().min((1usize << 28) / w).max(1);
        // At most 4095 chunks of 2^20 per table: a u32 count cannot wrap.
        let per = chunks.len().div_ceil(nt).clamp(1, 4095);
        let tabs: Vec<Vec<u32>> = chunks
            .par_chunks(per)
            .map(|cc| {
                let mut t = vec![0u32; w];
                for c in cc {
                    for &v in *c {
                        let u = canon(v);
                        if u >> b == 0 {
                            t[u as usize] += 1;
                        }
                    }
                }
                t
            })
            .collect();
        mr[base..base + w]
            .par_iter_mut()
            .enumerate()
            .for_each(|(x, d)| *d += tabs.iter().map(|t| u64::from(t[x])).sum::<u64>());
    }
    if !req_dev_heads.is_empty() && !mr_on_dev {
        let hook = REQ_DEV_HOOK.with(|c| c.borrow().clone()).expect("a device-held requant head needs its M_R hook");
        let mut groups: Vec<([u32; requant::N_LEGS], Vec<usize>)> = Vec::new();
        for &h in &req_dev_heads {
            let ws = st.req_widths(h);
            match groups.iter_mut().find(|g| g.0 == ws) {
                Some(g) => g.1.push(h),
                None => groups.push((ws, vec![h])),
            }
        }
        for (ws, heads) in groups {
            let bases: [Option<(u32, usize)>; requant::N_LEGS] = std::array::from_fn(|t| base_of(ws[t]).map(|b| (ws[t], b)));
            hook(&heads, &bases, &mut mr[..]);
        }
    }
    let ids: std::collections::HashMap<CommitId, u32> =
        commit_ids(st).expect("at most 2^16 commitments").into_iter().collect();
    let mut roots = Vec::new();
    let mut denom_at = None;
    let mut hfracs_at = None;
    let mut exp_ids = Vec::new();
    let nh = st.exp.as_ref().map_or(0, |e| e.heads());
    for u in st.units() {
        if matches!(u, Unit::Cast(i) if st.casts[i].mlph.is_some() && st.casts[i].b1.is_none()) {
            hfracs_at = Some(roots.len());
        }
        match u {
            Unit::Exp(h) => {
                let (ex, ew) = (st.exp.as_ref().unwrap(), ew.expect("exp witness"));
                // Slots lo, hi, att, 0; the blocks of a head build in parallel.
                let compact = COMMIT_HOOK.with(|c| c.borrow().is_none());
                let msgs: Vec<Option<Vec<B>>> = ew.heads[h]
                    .blocks
                    .par_iter()
                    .enumerate()
                    .map(|(b, bw)| {
                        // Device-held block (C2', the commit hook returns the zero root).
                        if bw.lo.is_empty() {
                            return None;
                        }
                        Some(exp_block_msg_opt(ex.n_b(b), [&bw.lo[..], &bw.hi[..], &bw.att[..]], compact))
                    })
                    .collect();
                for (b, msg) in msgs.into_iter().enumerate() {
                    let id = ids[&CommitId::ExpBlock(h, b)];
                    let Some(msg) = msg else {
                        roots.push((id, [0u8; 32]));
                        exp_ids.push(id);
                        continue;
                    };
                    roots.push((id, oracle.commit_msg(CommitId::ExpBlock(h, b), msg, ex.n_b(b), 4)));
                    exp_ids.push(id);
                }
                let held_sm = ew.heads.iter().all(|x| x.smax.is_empty());
                if h + 1 == nh && held_sm {
                    // Device-held smax column: the C2' main hook returns the zero root.
                    smax_placeholder_guard(spec.is_some(), st.c2p, cheat.smax_add.is_none());
                    roots.push((ids[&CommitId::Smax], [0u8; 32]));
                    denom_at = Some(roots.len());
                } else if h + 1 == nh {
                    assert!(ew.heads.iter().all(|x| !x.smax.is_empty()), "Smax: heads mix held and host columns");
                    let mut sm = exp_prove::smax_column(ex, ew);
                    if let Some((j, add)) = cheat.smax_add {
                        sm[j] += B::from(add);
                    }
                    let r = oracle.commit_one(CommitId::Smax, sm, ex.n_smax());
                    roots.push((ids[&CommitId::Smax], r));
                    denom_at = Some(roots.len());
                }
            }
            Unit::Cast(i) if skip_of(i) => {
                // Device-held stack: the C2' hook returns the zero root of a main id.
                if st.casts[i].stack_slots(rt) > 0 {
                    roots.push((ids[&CommitId::CastStack(i)], [0u8; 32]));
                }
                // A held form B1 instance also holds its block columns (zero roots, as the hook).
                if st.casts[i].n_b().is_some() && st.casts[i].b1.is_some() {
                    roots.push((ids[&CommitId::B1Blk(i)], [0u8; 32]));
                    roots.push((ids[&CommitId::B1Lmb(i)], [0u8; 32]));
                }
            }
            Unit::Cast(i) => {
                // Slots: `w` if committed, then the committed limbs.
                let mut stack: Vec<&[B]> = Vec::new();
                if st.casts[i].committed_w() {
                    stack.push(&wits[i].w);
                }
                for ll in &all_limbs[i] {
                    stack.extend(ll[..ll.len() - 1].iter().map(|c| c.as_slice()));
                }
                if st.casts[i].b1.is_some() {
                    stack.push(&b1_tmp.oh[i]);
                }
                if !stack.is_empty() {
                    let r = oracle.commit_ref(CommitId::CastStack(i), &stack, stack.len(), st.casts[i].n());
                    roots.push((ids[&CommitId::CastStack(i)], r));
                }
                if let (Some(nb), true) = (st.casts[i].n_b(), st.casts[i].b1.is_some()) {
                    let blk: Vec<SecretVec<B>> = with_b1_sim(|sim| {
                        let c = &sim.cols;
                        [&c.sig, &c.v, &c.t, &c.p_hi, &c.p_lo].iter().map(|x| SecretVec::new(b1_col(x))).collect()
                    });
                    let refs: Vec<&[B]> = blk.iter().map(|x| &x[..]).collect();
                    let r = oracle.commit_ref(CommitId::B1Blk(i), &refs, 5, nb);
                    roots.push((ids[&CommitId::B1Blk(i)], r));
                    let refs: Vec<&[B]> = b1_tmp.limbs[i].iter().map(|x| x.as_slice()).collect();
                    let r = oracle.commit_ref(CommitId::B1Lmb(i), &refs, 3, nb);
                    roots.push((ids[&CommitId::B1Lmb(i)], r));
                }
            }
            Unit::Req(h) => {
                denom_at.get_or_insert(roots.len());
                if rws[h].cols[0].is_empty() {
                    // Device-held (C2': the main hook returns the zero root, no stack here).
                    let root = COMMIT_HOOK
                        .with(|c| c.borrow().clone())
                        .map(|k| k(CommitId::Req(h), &[], st.reqs[h].n() + 3))
                        .expect("a device-held requant head needs the C2' hook");
                    assert_eq!(root, [0u8; 32], "a device-held requant head needs the C2' main hook");
                    roots.push((ids[&CommitId::Req(h)], root));
                    continue;
                }
                let cols: Vec<&[B]> = rws[h].cols[..requant::N_SLOTS].iter().map(|c| c.as_slice()).collect();
                let r = oracle.commit_ref(CommitId::Req(h), &cols, 8, st.reqs[h].n());
                roots.push((ids[&CommitId::Req(h)], r));
            }
        }
    }
    for d in st.cast_depths() {
        if spec.is_some() {
            // Device mode: the code columns are written into the cells arena.
            roots.push((ids[&CommitId::Code(d)], [0u8; 32]));
            continue;
        }
        let cols: SecretCols<B> = SecretCols::new(
            st.code_stack(d)
                .iter()
                .map(|&i| {
                    let mut c: Vec<B> = wits[i].codes.par_iter().map(|&c| B::from(c as u64)).collect();
                    if let Some((_, x, code)) = cheat.code_commit.filter(|cc| cc.0 == i) {
                        c[x] = B::from(code as u64);
                    }
                    c
                })
                .collect(),
        );
        roots.push((ids[&CommitId::Code(d)], oracle.commit(CommitId::Code(d), &cols, d)));
    }
    let r_mrb = crate::profile::ranged("p1.mrb");
    if mr_on_dev {
        roots.push((ids[&CommitId::Mr], [0u8; 32]));
    } else {
        let mrb: Vec<B> = mr.par_iter().map(|&m| B::from(m)).collect();
        roots.push((
            ids[&CommitId::Mr],
            oracle.commit_one(CommitId::Mr, mrb, rt as usize + 1),
        ));
    }
    drop(r_mrb);
    debug_assert!(roots.iter().map(|r| r.0).eq(ids_in_order(st)), "table order");
    Phase1 {
        oracle,
        roots,
        denom_at,
        hfracs_at,
        limbs: all_limbs,
        range_limbs: all_range,
        atoms: all_atoms,
        req_legs: req_leg_cols,
        mr: mr.into_inner(),
        b1_limbs: std::mem::take(&mut b1_tmp.limbs),
        exp_ids,
        dev: spec.map(|sp| sp.holder),
        dev_groups: 0,
    }
}

fn ids_in_order(st: &LayerStmt) -> Vec<u32> {
    commit_ids(st).unwrap_or_default().into_iter().map(|x| x.1).collect()
}

/// The `exp/denom` payload of the slice: `u16 layer`, then per head the
/// `D_b[r]` of every block in order (the requant `D` when there is no exp).
pub fn denom_payload(st: &LayerStmt) -> Vec<u8> {
    let mut b = st.layer.to_le_bytes().to_vec();
    match &st.exp {
        Some(ex) => {
            for &d in ex.d.iter().flatten().flatten() {
                b.extend_from_slice(&d.to_le_bytes());
            }
        }
        None => {
            for ri in &st.reqs {
                for &d in &ri.d {
                    b.extend_from_slice(&d.to_le_bytes());
                }
            }
        }
    }
    b
}

/// The `global/hfracs` frame of the slice's option (c) instance, if any.
pub fn hfracs_payload(st: &LayerStmt) -> Option<Vec<u8>> {
    st.casts.iter().find_map(|c| c.mlph.as_ref().filter(|_| c.b1.is_none())).map(|m| m.payload(st.layer))
}

/// The harness's P2: every root under `global/root_trace` with `exp/denom`
/// and `global/hfracs` at their rows, then `global/code_tables`.
pub fn absorb_p2<F: FsChain>(st: &LayerStmt, ph: &Phase1, ch: &mut F) {
    absorb_p2_skip(st, ph, &[], ch)
}

/// The harness's C2' main root: 1 hash over every phase-1 root (each binds
/// its oracle message), the stand-in for the main commitment.
pub fn c2p_main_root(ph: &Phase1) -> Root {
    let mut h = blake3::Hasher::new();
    h.update(b"fasr-d2-oracle-c2p-main");
    for (id, r) in &ph.roots {
        h.update(&id.to_le_bytes());
        h.update(r);
    }
    *h.finalize().as_bytes()
}

/// [`absorb_p2`] without the roots of `skip` (an order forger's P2). Under
/// C2': 1 main root frame (`C2P_MAIN(l)`), `exp/denom`, the code tables.
pub fn absorb_p2_skip<F: FsChain + ?Sized>(st: &LayerStmt, ph: &Phase1, skip: &[u32], ch: &mut F) {
    crate::skel::refuse_zero_smax_root(st, &ph.roots);
    if st.c2p {
        let main = c2p_main_frame_id(st.layer).expect("C2' layer < 256");
        if !skip.contains(&main) {
            absorb_root(main, &c2p_main_root(ph), ch);
        }
        if ph.denom_at.is_some() {
            ch.absorb(EXP_DENOM, &denom_payload(st));
        }
        if let Some(b) = hfracs_payload(st) {
            ch.absorb(GLOBAL_HFRACS, &b);
        }
        ch.absorb(GLOBAL_CODE_TABLES, &code_tables_payload(&st.code_tables()));
        return;
    }
    let hf = hfracs_payload(st);
    for (k, (id, r)) in ph.roots.iter().enumerate() {
        if ph.denom_at == Some(k) {
            ch.absorb(EXP_DENOM, &denom_payload(st));
        }
        if let (Some(b), true) = (&hf, ph.hfracs_at == Some(k)) {
            ch.absorb(GLOBAL_HFRACS, b);
        }
        if !skip.contains(id) {
            absorb_root(*id, r, ch);
        }
    }
    if ph.denom_at == Some(ph.roots.len()) {
        ch.absorb(EXP_DENOM, &denom_payload(st));
    }
    if let (Some(b), true) = (&hf, ph.hfracs_at == Some(ph.roots.len())) {
        ch.absorb(GLOBAL_HFRACS, b);
    }
    ch.absorb(GLOBAL_CODE_TABLES, &code_tables_payload(&st.code_tables()));
}

/// One `global/root_trace` frame.
pub fn absorb_root<F: FsChain + ?Sized>(id: u32, r: &Root, ch: &mut F) {
    let mut b = id.to_le_bytes().to_vec();
    b.extend_from_slice(r);
    ch.absorb(GLOBAL_ROOT_TRACE, &b);
}

/// [`prove_layer_x`] for a slice without exp heads.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer<C: ChallengeField, F: FsChain>(
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> LayerProof<C> {
    prove_layer_x(st, ph, wits, rws, None, claims, req_claims, &[], cheat, ch)
}

/// Prove the layer from phase 1 (any witness: honest or forged).
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_x<C: ChallengeField, F: FsChain>(
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> LayerProof<C> {
    let mut none = |_: ProveEvent<'_, C>, _: &mut dyn FsChain| {};
    let (w, rc, ec) = (wits, req_claims, exp_claims);
    prove_layer_hooked(st, ph, w, rws, ew, claims, rc, ec, cheat, ch, &mut none)
}

/// What the prover's body emits: the claim the verifier will derive, for the
/// caller's binder prover (`ExpBlock` carries `v5` from the finals).
pub type ProveEvent<'a, C> = BodyEvent<'a, C>;

/// The caller's binder provers, run on the chain where the verifier runs its.
pub type ProveHook<'a, C> = &'a mut dyn FnMut(ProveEvent<'_, C>, &mut dyn FsChain);

/// [`prove_layer_x`] with the caller's binder provers in place.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_hooked<C: ChallengeField, F: FsChain>(
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
    hook: ProveHook<'_, C>,
) -> LayerProof<C> {
    let mut lp = LayerP::begin(st, ph, wits, rws, ew, cheat, ch);
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                let c6 = lp.cast(i, &claims[i], ch);
                hook(BodyEvent::Cast(i, &c6), ch);
            }
            Unit::Req(h) => {
                let q5 = lp.req(h, &req_claims[h], ch);
                hook(BodyEvent::Req(h, &q5), ch);
            }
            Unit::Exp(h) => {
                let mut blk = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                    hook(BodyEvent::ExpBlock(h, b, c), ch)
                };
                lp.exp_head(h, &exp_claims[h], ch, &mut blk);
            }
        }
    }
    lp.finish(ch)
}

/// The harness prover in stages, the twin of [`LayerV`]: the prologue at
/// `begin`, each unit in the caller's order, the epilogue at `finish`.
pub struct LayerP<'a, C: ChallengeField> {
    st: &'a LayerStmt,
    ph: &'a mut Phase1,
    wits: &'a [CastWitness],
    rws: &'a [ReqWitness],
    ew: Option<&'a ExpWitness>,
    cheat: Cheat,
    reps: usize,
    mu: Vec<C>,
    gam_r: Vec<C>,
    prologue: Vec<FtBatchProof<C>>,
    stacks: Vec<super::ft_stack::StackProof<C>>,
    zeta_r: Vec<(usize, Vec<C>)>,
    claims: Vec<Option<CastClaim<C>>>,
    bodies: Vec<Option<CastBodyProof<C>>>,
    rhos: Vec<Vec<C>>,
    reqs: Vec<Option<CastBodyProof<C>>>,
    eheads: Vec<Option<crate::fasr_next::exp::ExpHeadProof<C>>>,
    erhos: Vec<Option<Vec<Vec<C>>>>,
    /// An FT forger's honest prologue sums (range trees and tables).
    pro_sums: Vec<(Tree, C)>,
}

impl<'a, C: ChallengeField> LayerP<'a, C> {
    /// The prologue: `mu`, `gamma` and the range witness batches.
    #[allow(clippy::too_many_arguments)]
    pub fn begin<F: FsChain>(
        st: &'a LayerStmt,
        ph: &'a mut Phase1,
        wits: &'a [CastWitness],
        rws: &'a [ReqWitness],
        ew: Option<&'a ExpWitness>,
        cheat: Cheat,
        ch: &mut F,
    ) -> Self {
        ph.ensure_host();
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        let rt = st.rt;
        let widths = st.widths();
        let nc = st.casts.len();
        let mu: Vec<C> = challenges(ch, RG_MU, reps);
        let gam_r: Vec<C> = challenges(ch, RG_GAMMA, reps);
        let tag = |b: u32| embed::<C>(b as i128);
        // Range table side (needed early only by a root-lying forger).
        let tab_blocks = range::region1_blocks(rt, &widths);
        let tab_q_at = |rep: usize, j: usize| -> C {
            let (v, b) = range::table_entry(rt, &tab_blocks, j);
            gam_r[rep] - (C::from_base(B::from(v)) + mu[rep].mul_fast(tag(b)))
        };

        // ---- prologue
        let mut prologue = Vec::new();
        let mut stacks = Vec::new();
        let mut zeta_r: Vec<(usize, Vec<C>)> = Vec::new();
        let srcs_of = |trees: &[Tree]| -> Vec<LeafSrc<'_, C>> {
            trees
                .iter()
                .map(|t| match *t {
                    Tree::RangeWit {
                        inst,
                        leg,
                        limb,
                        rep,
                    } => {
                        let b = st.casts[inst].legs(rt)[leg][limb];
                        LeafSrc::RangeWit {
                            vals: &ph.range_of(inst)[leg][limb],
                            base: gam_r[rep] - mu[rep].mul_fast(tag(b)),
                        }
                    }
                    Tree::ReqWit { head, leg, rep } => {
                        let b = st.req_widths(head)[leg];
                        LeafSrc::RangeWit {
                            vals: &ph.req_legs[head][leg],
                            base: gam_r[rep] - mu[rep].mul_fast(tag(b)),
                        }
                    }
                    Tree::B1Limb { inst, limb, rep } => {
                        let b = super::b1::LIMB_W[limb];
                        LeafSrc::RangeWit {
                            vals: &ph.b1_limbs[inst][limb],
                            base: gam_r[rep] - mu[rep].mul_fast(tag(b)),
                        }
                    }
                    _ => unreachable!(),
                })
                .collect()
        };
        // An FT forger's honest sums: the range witness trees and tables.
        let pro_sums: Vec<(Tree, C)> = match cheat.ft {
            Some(fc) if fc.fit && matches!(
                fc.tree,
                Tree::RangeWit { .. } | Tree::ReqWit { .. } | Tree::RangeTab { .. }
            ) =>
            {
                let mut s = tree_sums_src(&st.prologue_trees(reps), &srcs_of);
                for rep in 0..reps {
                    let [rp, rq] = ft_root_from(rt as usize + 1, |j| {
                        (C::from_base(B::from(ph.mr[j])), tab_q_at(rep, j))
                    });
                    s.push((Tree::RangeTab { rep }, rp * rq.inverse().unwrap()));
                }
                s
            }
            _ => Vec::new(),
        };
        for (d, trees) in st.prologue_trees(reps) {
            let srcs = srcs_of(&trees);
            let fg = cheat
                .ft
                .and_then(|fc| ft_forge_of::<C>(&fc, &trees, reps, st, &pro_sums));
            let lie = (cheat.lie_range_root && prologue.is_empty()).then(|| {
                let tsum = (0..ph.mr.len()).fold(C::zero(), |a, j| {
                    a + C::from_base(B::from(ph.mr[j])).mul_fast(tab_q_at(0, j).inverse().unwrap())
                });
                let mut others = C::zero();
                for (k, t) in trees.iter().enumerate().skip(1) {
                    if t.is_range_wit(0) {
                        others += srcs[k].fsum(d);
                    }
                }
                (0, [tsum - others, C::one()])
            });
            let no_rt = vec![false; srcs.len()];
            if zkml_verifier::fasr_next::base_version(st.stmt_version()) == 4 {
                assert!(lie.is_none() && fg.is_none(), "no FT forger at version 4");
                let np: Vec<bool> = trees.iter().map(tree_public_num).collect();
                let (sp, z) = prove_stacked_src(&srcs, &np, d, no_rt, ch);
                zeta_r.push((d, z));
                stacks.push(sp);
                continue;
            }
            let (pr, z) = prove_ft_forged_src(&srcs, d, lie, fg.as_ref(), no_rt, ch);
            zeta_r.push((d, z));
            prologue.push(pr);
        }
        let _ = &nc;
        let nh = st.exp.as_ref().map_or(0, |e| e.heads());
        LayerP {
            st,
            ph,
            wits,
            rws,
            ew,
            cheat,
            reps,
            mu,
            gam_r,
            prologue,
            stacks,
            zeta_r,
            claims: vec![None; st.casts.len()],
            bodies: vec![None; st.casts.len()],
            rhos: vec![Vec::new(); st.casts.len()],
            reqs: vec![None; st.reqs.len()],
            eheads: vec![None; nh],
            erhos: vec![None; nh],
            pro_sums,
        }
    }

    fn zeta_of(&self, n: usize) -> Vec<C> {
        self.zeta_r.iter().find(|z| z.0 == n).unwrap().1.clone()
    }

    /// Form B1 `mlp.h`: the cast DS (the cast terms and the 11 B1 terms)
    /// comes from D1's reference prover on the columns of [`b1_sim`].
    fn cast_b1<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> EvalClaim<C> {
        let (st, rt) = (self.st, self.st.rt);
        let inst = &st.casts[i];
        let (n, bf) = (inst.n(), inst.b1.unwrap());
        let n_b = inst.n_b().unwrap();
        if !super::site::dropped(super::site::UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        let n_trees: usize = inst.legs(rt).iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let lam = super::b1::squeeze_lambdas::<C, F>(ch);
        let zr = self.zeta_of(n);
        let lam_t: Vec<C> = self.ph.range_of(i).iter().flatten().map(|l| mle(&lift(l), &zr)).collect();
        let (rounds, finals, rho) = with_b1_sim(|sim| match C::DEGREE {
            2 => b1_ds_prove::<C, crate::cast_exact_ref::epilogue::E2, F>(sim, n - n_b, n_b, bf, &zr, &delta, &lam_t, &lam, ch),
            _ => b1_ds_prove::<C, crate::cast_exact_ref::v14::E3, F>(sim, n - n_b, n_b, bf, &zr, &delta, &lam_t, &lam, ch),
        });
        absorb_ext(ch, SC_FINALS, &finals);
        let nl = inst.committed_limbs(rt);
        let sigma = |k: usize| -> usize { ceil_log2(k) };
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma(nl + 1));
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma(5));
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma(3));
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma(3));
        let c6 = EvalClaim { point: rho.clone(), value: finals[1] };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = rho;
        c6
    }

    /// Cast `i` on its incoming claim; returns the C6 claim.
    pub fn cast<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> EvalClaim<C> {
        if self.st.casts[i].b1.is_some() {
            return self.cast_b1(i, cl, ch);
        }
        let (st, rt) = (self.st, self.st.rt);
        let ph = &*self.ph;
        let zeta_of = |n: usize| self.zeta_of(n);
        let inst = &st.casts[i];
        if !super::site::dropped(super::site::UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        let legs = inst.legs(rt);
        let n_trees: usize = legs.iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let zr = zeta_of(inst.n());
        let sat = inst.sat();
        let mut tabs = vec![eq_table(&zr)];
        let a = &ph.atoms[i];
        tabs.push(lift(&a[0]));
        tabs.push(lift(&a[1]));
        tabs.push(lift(&a[2]));
        if sat {
            tabs.push(lift(&a[3]));
            tabs.push(lift(&a[4]));
        }
        for ll in &ph.limbs[i] {
            for l in &ll[..ll.len() - 1] {
                tabs.push(lift(l));
            }
        }
        let legs2 = legs.clone();
        let rf = self.cheat.range_fit.filter(|r| r.0 == super::site::UnitKind::Cast && r.1 == i);
        // The verifier's claim from the range trees (stand-ins under `rf`).
        let claim = ph.range_of(i)
            .iter()
            .flatten()
            .zip(&delta)
            .fold(C::zero(), |a, (l, d)| a + *d * mle(&lift(l), &zr));
        let f = move |v: &[C]| {
            let (sp, sn, mut k) = if sat {
                (v[4], v[5], 6)
            } else {
                (C::zero(), C::zero(), 4)
            };
            let gs = legs_of(sat, v[1], v[2], v[3], sp, sn);
            let mut acc = C::zero();
            let mut t = 0;
            for (g, ws) in gs.iter().zip(&legs2) {
                let c = ws.len() - 1;
                for e in limbs_of(*g, &v[k..k + c], rt) {
                    acc += delta[t] * e;
                    t += 1;
                }
                k += c;
            }
            v[0] * acc
        };
        let degree = if sat { 3 } else { 2 };
        let (rounds, rho, fin) = match rf {
            Some(_) => prove_rounds_fit(tabs, degree, &f, claim, ch),
            None => prove_rounds(tabs, degree, &f, ch),
        };
        let mut finals = fin[1..].to_vec();
        if let Some((_, _, true)) = rf {
            let eval = |fs: &[C]| {
                let mut v = vec![fin[0]];
                v.extend_from_slice(fs);
                f(&v)
            };
            let k = finals.len() - 1;
            solve_at(&mut finals, k, final_of(&rounds, &rho, claim), &eval);
        }
        absorb_ext(ch, SC_FINALS, &finals);
        let slots = inst.stack_slots(rt);
        if slots > 0 {
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(slots));
        }
        let c6 = EvalClaim {
            point: rho.clone(),
            value: finals[0],
        };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = rho;
        c6
    }

    /// Requant head `h` on its incoming claim; returns the Q5 claim.
    pub fn req<F: FsChain>(&mut self, h: usize, cl: &CastClaim<C>, ch: &mut F) -> EvalClaim<C> {
        let st = self.st;
        let mut p = st.reqs[h].p;
        if let Some(qb) = self.cheat.req_params_qb {
            p.qb = qb;
        }
        let zr = self.zeta_of(st.reqs[h].n());
        let fit = self.cheat.req_fit;
        let rf = match self.cheat.range_fit {
            Some((super::site::UnitKind::Req, j, solve)) if j == h => Some((&self.ph.req_legs[h], solve)),
            _ => None,
        };
        let pb = p.to_bytes();
        let (bp, rho) = prove_req_body(st, h, &pb, &self.rws[h], cl, &zr, fit, rf, ch);
        let ri = &st.reqs[h];
        let scale = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
        let q5 = EvalClaim {
            point: rho,
            value: bp.finals[5] * scale,
        };
        self.reqs[h] = Some(bp);
        q5
    }

    /// Exp head `h` on its dense claim; `after` proves each block's binder.
    pub fn exp_head<F: FsChain>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        ch: &mut F,
        after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) {
        let (ex, ew) = (self.st.exp.as_ref().unwrap(), self.ew.unwrap());
        let (hp, rh) =
            exp_prove::prove_exp_head_hooked(ex, h, &ew.heads[h], cl, self.cheat, ch, after);
        self.eheads[h] = Some(hp);
        self.erhos[h] = Some(rh);
    }

    /// The epilogue, after every unit ran once.
    pub fn finish<F: FsChain>(self, ch: &mut F) -> LayerProof<C> {
        let LayerP {
            st,
            ph,
            wits,
            rws: _,
            ew,
            cheat,
            reps,
            mu,
            gam_r,
            prologue,
            mut stacks,
            zeta_r: _,
            claims,
            bodies,
            rhos,
            reqs,
            eheads,
            erhos,
            pro_sums,
        } = self;
        let claims: Vec<CastClaim<C>> = claims.into_iter().map(Option::unwrap).collect();
        let reqs: Vec<CastBodyProof<C>> = reqs.into_iter().map(Option::unwrap).collect();
        let eheads: Vec<_> = eheads.into_iter().map(Option::unwrap).collect();
        let erhos: Vec<Vec<Vec<C>>> = erhos.into_iter().map(Option::unwrap).collect();
        let bodies: Vec<CastBodyProof<C>> = bodies.into_iter().map(Option::unwrap).collect();
        let nc = st.casts.len();
        let rt = st.rt;
        let widths = st.widths();
        let tag = |b: u32| embed::<C>(b as i128);
        let tab_blocks = range::region1_blocks(rt, &widths);
        let tab_q_at = |rep: usize, j: usize| -> C {
            let (v, b) = range::table_entry(rt, &tab_blocks, j);
            gam_r[rep] - (C::from_base(B::from(v)) + mu[rep].mul_fast(tag(b)))
        };
        let mut mr_c = MrGuard {
            v: ph.mr.iter().map(|&m| C::from_base(B::from(m))).collect(),
            what: "mr_c",
        };
        if cheat.mr_solve {
            // M' = M + a e_0 + b e_1 meets sum_x 1/q_x = sum_j M'_j / Q_j in each
            // repetition (the witness sums are the prologue roots).
            let pro_t = st.prologue_trees(reps);
            let gap: Vec<C> = (0..reps)
                .map(|rep| {
                    let mut wsum = C::zero();
                    for ((_, trees), b) in pro_t.iter().zip(&prologue) {
                        for (t, r) in trees.iter().zip(&b.roots) {
                            if t.is_range_wit(rep) {
                                wsum += r[0] * r[1].inverse().unwrap();
                            }
                        }
                    }
                    let tsum = mr_c.v.iter().enumerate().fold(C::zero(), |a, (j, m)| {
                        a + m.mul_fast(tab_q_at(rep, j).inverse().unwrap())
                    });
                    wsum - tsum
                })
                .collect();
            let iq = |rep: usize, j: usize| tab_q_at(rep, j).inverse().unwrap();
            if reps == 1 {
                mr_c.v[0] += gap[0] * iq(0, 0).inverse().unwrap();
            } else {
                let det = iq(0, 0) * iq(1, 1) - iq(0, 1) * iq(1, 0);
                let a = (gap[0] * iq(1, 1) - gap[1] * iq(0, 1)) * det.inverse().unwrap();
                let b = (gap[1] * iq(0, 0) - gap[0] * iq(1, 0)) * det.inverse().unwrap();
                mr_c.v[0] += a;
                mr_c.v[1] += b;
            }
        }
        // ---- epilogue
        let fams = st.families();
        let push = |codes: &[usize], pt: &[C], m: usize| -> Vec<C> {
            let e = eq_table(pt);
            let mut y = vec![C::zero(); 1 << m];
            for (x, &c) in codes.iter().enumerate() {
                y[c] += e[x];
            }
            y
        };
        if cheat.exp_order == ExpOrder::IndexRootLate {
            for (id, r) in ph.roots.iter().filter(|x| ph.exp_ids.contains(&x.0)) {
                absorb_root(*id, r, ch);
            }
        }
        // X0, then the cast roots, beta, the exp roots (pre-combined form).
        let blk_fin = |k: usize| -> Vec<C> {
            eheads.iter().flat_map(|hp| hp.blocks.iter().map(|b| b.finals[k])).collect()
        };
        let mut xp = st.exp.as_ref().map(|ex| {
            let ew = ew.unwrap();
            let mut col = exp_prove::smax_column(ex, ew);
            if let Some((j, add)) = cheat.smax_add {
                col[j] += B::from(add);
            }
            let sms = blk_fin(5);
            let fit = cheat.x0_fit.then_some(&sms[..]);
            let (x0_rounds, x0_final) = exp_prove::prove_smax(ex, &col, &erhos, fit, ch);
            exp_prove::ExpEpi::new(x0_rounds, x0_final)
        });
        // ys[i] = (Y1_i, Y2_i)
        let mut ys: Vec<(Vec<C>, Vec<C>)> = (0..nc)
            .map(|i| {
                let m = st.casts[i].table.code_bits();
                (
                    push(
                        match (cheat.y1_from_legs, &wits[i].leg_codes) {
                            (true, Some(lc)) => lc,
                            _ => &wits[i].codes,
                        },
                        &rhos[i],
                        m,
                    ),
                    push(&wits[i].codes, &y2_point(st, i, &claims), m),
                )
            })
            .collect();
        // The codes' and the legs' Y1 (forgers that split the commitment
        // from a tree or from the X7 DS).
        let ys_of = |legs: bool| -> Vec<(Vec<C>, Vec<C>)> {
            (0..nc)
                .map(|i| {
                    let m = st.casts[i].table.code_bits();
                    let c1 = match (legs, &wits[i].leg_codes) {
                        (true, Some(lc)) => lc,
                        _ => &wits[i].codes,
                    };
                    (push(c1, &rhos[i], m), push(&wits[i].codes, &y2_point(st, i, &claims), m))
                })
                .collect()
        };
        let (ys_codes, ys_legs) = (ys_of(false), ys_of(true));
        let cols_of = |ysx: &[(Vec<C>, Vec<C>)], ty: u8| -> Vec<Vec<B>> {
            let mut cols = Vec::new();
            for &i in &st.family(ty) {
                for y in [&ysx[i].0, &ysx[i].1] {
                    for k in 0..C::DEGREE {
                        cols.push(y.iter().map(|v| v.coords()[k]).collect());
                    }
                }
            }
            cols
        };
        if let Some((a, b)) = SILU_MOVE.with(|c| c.get()) {
            for (i, ys_i) in ys.iter_mut().enumerate() {
                if st.casts[i].silu.is_some() {
                    ys_i.1[a] += C::one();
                    ys_i.1[b] -= C::one();
                }
            }
        }
        let nbt = st.exp.as_ref().map_or(0, |e| e.nb());
        // LS-1 (fasr-arith 4): beta known before the Y roots lets Y1 + D,
        // Y2 - (beta1 / beta2) D keep the LS identity; D fits a false claim.
        let beta_early: Option<Vec<C>> = cheat.ls1.map(|(i, delta)| {
            let beta: Vec<C> = challenges(ch, LS_BATCH, 2 * nc + 2 * nbt);
            let d = ls1_shift(&st.casts[i], C::from(delta), beta[2 * i], beta[2 * i + 1]);
            let r = beta[2 * i] * beta[2 * i + 1].inverse().unwrap();
            for (j, dj) in d {
                ys[i].0[j] += dj;
                ys[i].1[j] -= r * dj;
            }
            beta
        });
        let ys = ys;
        let y_cols = |ty: u8| -> (Vec<Vec<B>>, usize) {
            let mb = code_bits_of(ty);
            let mut cols = Vec::new();
            for &i in &st.family(ty) {
                for y in [&ys[i].0, &ys[i].1] {
                    for k in 0..C::DEGREE {
                        cols.push(y.iter().map(|v| v.coords()[k]).collect());
                    }
                }
            }
            (cols, mb)
        };
        let mut y_roots = Vec::new();
        if st.c2p && !fams.is_empty() {
            // X1 under C2': every family in 1 commitment (oracle 2).
            let cols: Vec<_> = fams.iter().map(|&ty| (ty, y_cols(ty))).collect();
            let parts: Vec<C2pPart<'_>> = cols
                .iter()
                .map(|(ty, (c, mb))| (CommitId::Y(*ty), &c[..], *mb))
                .collect();
            let r = ph.oracle.commit_multi(&parts);
            ch.absorb(LS_ROOT, &r);
            y_roots = vec![r; fams.len()];
        }
        for &ty in fams.iter().filter(|_| !st.c2p) {
            let (cols, mb) = y_cols(ty);
            let r = ph.oracle.commit(CommitId::Y(ty), &cols, mb);
            ch.absorb(LS_ROOT, &r);
            y_roots.push(r);
        }
        let beta: Vec<C> =
            beta_early.unwrap_or_else(|| challenges(ch, LS_BATCH, 2 * nc + 2 * nbt));
        let late = cheat.exp_order == ExpOrder::GammaBeforeY;
        if let Some(x) = xp.as_mut() {
            let (ex, ew) = (st.exp.as_ref().unwrap(), ew.unwrap());
            x.commit_ys(
                ex,
                ew,
                &erhos,
                &beta[2 * nc..],
                &blk_fin(3),
                cheat,
                st.c2p,
                &mut ph.oracle,
            );
            if !late {
                x.absorb_roots(ch);
            }
        }
        let gam_ls: Vec<C> = challenges(ch, LS_GAMMA, reps);
        if let (true, Some(x)) = (late, xp.as_ref()) {
            x.absorb_roots(ch);
        }
        let mut epilogue = Vec::new();
        let mut y_vals_zeta: Vec<Vec<C>> = vec![Vec::new(); fams.len()];
        // The exp root lie: [T - (W - W_first), 1] on the first lo tree.
        let mut exp_lie: Option<(Tree, [C; 2])> = None;
        if let (true, Some(x)) = (cheat.exp_lie_root, xp.as_ref()) {
            let ex = st.exp.as_ref().unwrap();
            let lo0 = |t: &Tree| matches!(*t, Tree::ExpWit { hi: false, rep: 0, .. });
            let all: Vec<Tree> = st
                .epilogue_trees(reps)
                .into_iter()
                .flat_map(|(_, t)| t)
                .filter(lo0)
                .collect();
            let sum = |t: &Tree| match *t {
                Tree::ExpWit { head, block, .. } => {
                    let (idx, w, b) = x.wit_params(ew.unwrap(), head, block, false);
                    LeafSrc::exp_wit(idx, b, w, gam_ls[0]).fsum(ex.n_b(block))
                }
                _ => unreachable!(),
            };
            let w_all = all.iter().fold(C::zero(), |a, t| a + sum(t));
            let (y, adj) = x.tab_src(false);
            let tsum = LeafSrc::ExpTab { y, adj, gam: gam_ls[0] }.fsum(ex.lb as usize);
            exp_lie = Some((all[0], [tsum - (w_all - sum(&all[0])), C::one()]));
        }
        macro_rules! epi_srcs {
            ($xp_ref:expr, $trees:expr) => {{
                let xp_ref: Option<&exp_prove::ExpEpi<C>> = $xp_ref;
                $trees
                    .iter()
                    .map(|t| match *t {
                        Tree::CodeWit { inst, rep } => LeafSrc::code_wit(
                            &wits[inst].codes,
                            beta[2 * inst],
                            &rhos[inst],
                            beta[2 * inst + 1],
                            &y2_point(st, inst, &claims),
                            gam_ls[rep],
                        ),
                        Tree::YTab { ty, rep } => {
                            let m = code_bits_of(ty);
                            let yt = if cheat.ytab_codes { &ys_codes } else { &ys };
                            let mut p = vec![C::zero(); 1 << m];
                            for &i in &st.family(ty) {
                                for j in 0..1usize << m {
                                    p[j] += beta[2 * i] * yt[i].0[j] + beta[2 * i + 1] * yt[i].1[j];
                                }
                            }
                            let q = (0..1usize << m)
                                .map(|j| gam_ls[rep] - embed::<C>(j as i128))
                                .collect();
                            LeafSrc::Owned { p, q }
                        }
                        Tree::RangeTab { rep } => {
                            LeafSrc::range_tab(&mr_c.v, rt, &tab_blocks, gam_r[rep], mu[rep])
                        }
                        Tree::ExpWit {
                            head,
                            block,
                            hi,
                            rep,
                        } => {
                            let (idx, w, b) = xp_ref.unwrap().wit_params(ew.unwrap(), head, block, hi);
                            LeafSrc::exp_wit(idx, b, w, gam_ls[rep])
                        }
                        Tree::ExpTab { hi, rep } => {
                            let (y, adj) = xp_ref.unwrap().tab_src(hi);
                            LeafSrc::ExpTab { y, adj, gam: gam_ls[rep] }
                        }
                        _ => unreachable!(),
                    })
                    .collect::<Vec<LeafSrc<'_, C>>>()
            }};
        }
        // An FT forger's honest sums (the range witness sums from `begin`).
        let epi_sums: Vec<(Tree, C)> = match cheat.ft {
            Some(fc) if fc.fit => {
                let lv = |t: &[Tree]| epi_srcs!(xp.as_ref(), t);
                let mut s = tree_sums_src(&st.epilogue_trees(reps), &lv);
                s.extend(pro_sums.iter().filter(|x| x.0.is_range_wit(rep_of(x.0))).copied());
                s
            }
            _ => Vec::new(),
        };
        for (d, trees) in st.epilogue_trees(reps) {
            let srcs = epi_srcs!(xp.as_ref(), &trees);
            let is_rt: Vec<bool> = trees
                .iter()
                .map(|t| matches!(t, Tree::RangeTab { .. }))
                .collect();
            let fg = cheat
                .ft
                .and_then(|fc| ft_forge_of::<C>(&fc, &trees, reps, st, &epi_sums));
            let lie = exp_lie.and_then(|(t, r)| trees.iter().position(|x| *x == t).map(|k| (k, r)));
            let z = if zkml_verifier::fasr_next::base_version(st.stmt_version()) == 4 {
                assert!(lie.is_none() && fg.is_none(), "no FT forger at version 4");
                let np: Vec<bool> = trees.iter().map(tree_public_num).collect();
                let (sp, z) = prove_stacked_src(&srcs, &np, d, is_rt, ch);
                stacks.push(sp);
                z
            } else {
                let (pr, z) = prove_ft_forged_src(&srcs, d, lie, fg.as_ref(), is_rt, ch);
                epilogue.push(pr);
                z
            };
            drop(srcs);
            let code_open = |ch: &mut F| {
                if trees.iter().any(|t| matches!(t, Tree::CodeWit { .. })) {
                    let _: Vec<C> =
                        challenges(ch, SC_SLOT_POINT, ceil_log2(st.code_stack(d).len()));
                }
            };
            if !cheat.x6_swap {
                code_open(ch);
            }
            if let Some(ex) = &st.exp {
                for _h in 0..ex.heads() {
                    for b in 0..ex.blocks().len() {
                        if ex.n_b(b) == d {
                            let _: C = C::challenge(ch, SC_SLOT_POINT);
                        }
                    }
                }
            }
            for (fi, &ty) in fams.iter().enumerate() {
                if !trees.contains(&Tree::YTab { ty, rep: 0 }) {
                    continue;
                }
                let (mut cols, _) = y_cols(ty);
                if cheat.yzeta_codes {
                    cols = cols_of(&ys_codes, ty);
                }
                let mut sv: Vec<C> = cols
                    .iter()
                    .map(|c| table_mle::<C>(c, &z).unwrap())
                    .collect();
                if cheat.c2p_val_shift == Some(C2P_CAST_Y) && fi == 0 {
                    c2p_shift(&mut sv);
                }
                absorb_ext(ch, SC_SLOT_VALS, &sv);
                let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(cols.len()));
                y_vals_zeta[fi] = sv;
            }
            if cheat.x6_swap {
                code_open(ch);
            }
            if let Some(x) = xp.as_mut() {
                x.open_ys_at_zeta(st.exp.as_ref().unwrap(), d, &z, ch);
            }
        }
        drop(mr_c);
        let eps: Vec<C> = challenges(ch, LS_IP_BATCH, nc + 4);
        if let Some(x) = xp.as_mut() {
            x.prove_tab_ip(st.exp.as_ref().unwrap(), ch);
        }
        let mut ip = Vec::new();
        for &ty in &fams {
            let fam = st.family(ty);
            let mut tabs: Vec<Vec<C>> = Vec::new();
            for &i in &fam {
                let tb = &st.casts[i].table;
                tabs.push(lift(&super::silu::x7_val_col(st, i)));
                tabs.push(lift(&tb.col_lo()));
                tabs.push(lift(&tb.col_hi()));
                if let Some(m) = &st.casts[i].mlph {
                    // Option (c): SEG in the SP place (weight eps''), no SN.
                    let mut seg = match &st.casts[i].b1 {
                        Some(bf) => (0..1usize << zkml_verifier::fasr_next::MLPH_TABLE_BITS)
                            .map(|r| {
                                use ark_ff::Field;
                                B::from(2u64).pow([(bf.f_lo as usize + (r >> 8)) as u64])
                            })
                            .collect(),
                        None => super::mlph::MlpH::seg_col(),
                    };
                    if cheat.seg_pad_zero {
                        seg.iter_mut().skip(256 * m.fset.len()).for_each(|v| *v = B::from(0u64));
                    }
                    if let Some((r, v)) = cheat.seg_row {
                        seg[r] = B::from(v);
                    }
                    tabs.push(lift(&seg));
                    tabs.push(vec![C::zero(); seg.len()]);
                } else {
                    tabs.push(lift(&tb.col_sp()));
                    tabs.push(lift(&tb.col_sn()));
                }
                let yi = if cheat.ip_legs > 0 { &ys_legs[i] } else { &ys[i] };
                tabs.push(yi.0.clone());
                tabs.push(yi.1.clone());
            }
            // 0 plain, 1 saturable (SP, SN), 2 option (c) (SEG).
            let kinds: Vec<u8> = fam
                .iter()
                .map(|&i| match (&st.casts[i].mlph, super::site::no_seg()) {
                    (Some(_), false) => 2,
                    _ => st.casts[i].sat() as u8,
                })
                .collect();
            let fe: Vec<C> = fam.iter().map(|&i| eps[i]).collect();
            let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
            let old = cheat.old_x7;
            let f = move |v: &[C]| {
                let mut s = C::zero();
                for (j, &kind) in kinds.iter().enumerate() {
                    let (sat, o) = (kind == 1, 7 * j);
                    let (val, lo, hi, sp, sn) = (v[o], v[o + 1], v[o + 2], v[o + 3], v[o + 4]);
                    let (y1, y2) = (v[o + 5], v[o + 6]);
                    let mut t;
                    if old {
                        t = val * y2 + e1 * lo * y1 + e2 * hi * y1;
                        if sat {
                            t += e3 * sp * y1 + e4 * sn * y1;
                        }
                    } else {
                        t = lo * y1 + e1 * hi * y1 + e4 * val * y2;
                        if sat {
                            t += e2 * sp * y1 + e3 * sn * y1;
                        } else if kind == 2 {
                            t += e2 * sp * y1;
                        }
                    }
                    s += fe[j] * t;
                }
                s
            };
            let (rounds, rho, fin) = if cheat.ip_fit {
                // The verifier's X7 claim from the bodies and the claims.
                let mut claim = C::zero();
                for &i in &fam {
                    let bf = &bodies[i].finals;
                    // A version-4 gate: `v_s` meets `SILU_code`, no `2^f` (11.2 (b)).
                    let two_f = if super::silu::is_silu_gate(st, i) {
                        C::one()
                    } else {
                        C::from_base(B::from(1u64 << st.casts[i].p.q.f))
                    };
                    // Form B1 finals: OH, w, L, H, limbs, then sig, v, t, ...
                    let b1t = st.casts[i].b1.map(|_| bf[4 + st.casts[i].committed_limbs(st.rt) + 2]);
                    let (l, h) = if b1t.is_some() { (bf[2], bf[3]) } else { (bf[1], bf[2]) };
                    let mut t = l + e1 * h + e4 * two_f * claims[i].y;
                    if st.casts[i].sat() {
                        t += e2 * bf[3] + e3 * bf[4];
                    }
                    if let Some(p) = b1t {
                        t += e2 * p;
                    } else if let (Some(m), false) = (&st.casts[i].mlph, super::site::no_seg()) {
                        t += e2 * m.j_tilde(&rhos[i]).unwrap();
                    }
                    claim += eps[i] * t;
                }
                prove_rounds_fit(tabs, 2, &f, claim, ch)
            } else {
                prove_rounds(tabs, 2, &f, ch)
            };
            let finals: Vec<C> = (0..fam.len())
                .flat_map(|j| [fin[7 * j + 5], fin[7 * j + 6]])
                .collect();
            absorb_ext(ch, SC_FINALS, &finals);
            let (mut cols, _) = y_cols(ty);
            if cheat.ip_legs == 2 {
                cols = cols_of(&ys_legs, ty);
            }
            let slot_vals: Vec<C> = cols
                .iter()
                .map(|c| table_mle::<C>(c, &rho).unwrap())
                .collect();
            absorb_ext(ch, SC_SLOT_VALS, &slot_vals);
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(cols.len()));
            ip.push(IpProof {
                rounds,
                finals,
                slot_vals,
            });
        }
        let exp = xp.map(|mut x| {
            x.open_hi_zero(ch);
            crate::fasr_next::exp::ExpProof {
                heads: eheads,
                epi: x.finish(),
            }
        });
        LayerProof {
            prologue,
            casts: bodies,
            reqs,
            y_roots,
            epilogue,
            y_vals_zeta,
            ip,
            exp,
            stacks,
        }
    }
}

/// The final value the verifier derives from `rounds` at `rho` (`claim` if
/// there is no round).
fn final_of<C: ChallengeField>(rounds: &[Vec<C>], rho: &[C], claim: C) -> C {
    match (rounds.last(), rho.last()) {
        (Some(r), Some(&x)) => super::field::interp_at(r, x).unwrap(),
        _ => claim,
    }
}

/// Move entry `k` of `fs` so `eval(fs) = want` (`eval` affine in it).
fn solve_at<C: ChallengeField>(fs: &mut [C], k: usize, want: C, eval: &dyn Fn(&[C]) -> C) {
    let c0 = eval(fs);
    fs[k] += C::one();
    let c1 = eval(fs);
    fs[k] -= C::one();
    fs[k] += (want - c0) * (c1 - c0).inverse().expect("the final moves F");
}

/// Requant body Q0-Q4 of head `h` from its witness; `params` is what the
/// prover absorbs under `req/params`.
#[allow(clippy::too_many_arguments)]
fn prove_req_body<C: ChallengeField, F: FsChain>(
    st: &LayerStmt,
    h: usize,
    params: &[u8],
    rw: &ReqWitness,
    cl: &CastClaim<C>,
    zr: &[C],
    fit: bool,
    rfit: Option<(&[Vec<B>; requant::N_LEGS], bool)>,
    ch: &mut F,
) -> (CastBodyProof<C>, Vec<C>) {
    let ri = &st.reqs[h];
    let (n, rt) = (ri.n(), st.rt);
    if !super::site::dropped(super::site::UnitKind::Req, h) {
        ch.absorb(REQ_PARAMS, params);
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(REQ_CLAIM, &cb);
    }
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, requant::N_LEGS + 2);
    let row = |x: usize| rw.d[x >> ri.col_vars()];
    let dcol: Vec<C> = (0..1usize << n)
        .map(|x| C::from_base(B::from(row(x))))
        .collect();
    let dhcol: Vec<C> = (0..1usize << n)
        .map(|x| C::from_base(B::from(row(x) / 2)))
        .collect();
    let mut tabs = vec![eq_table(zr), eq_table(&tau), eq_table(&cl.r_out)];
    for c in &rw.cols {
        tabs.push(lift(c));
    }
    tabs.push(dcol);
    tabs.push(dhcol);
    let two_out = pow2::<C>(ri.p.out_frac as i64);
    let rclaim = rfit.map(|(rl, _)| {
        (0..requant::N_LEGS).fold(C::zero(), |a, t| a + bt[t] * mle(&lift(&rl[t]), zr))
            + bt[7] * two_out * cl.y
    });
    let two_s = pow2::<C>(rt as i64);
    let bt6 = bt[6];
    let f = move |v: &[C]| {
        let g = req_legs(rt, v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]);
        let lin = (0..requant::N_LEGS).fold(C::zero(), |a, t| a + bt[t] * g[t]);
        let sg = v[3];
        let m = v[4] + two_s * v[5];
        v[0] * lin + bt[6] * v[1] * sg * (sg - C::one()) + bt[7] * v[2] * (C::one() - sg - sg) * m
    };
    let (rounds, rho, fin) = if let Some(claim) = rclaim {
        prove_rounds_fit(tabs, 3, &f, claim, ch)
    } else if fit {
        // The verifier's claim: the full sum less the zero-check term.
        let zc = (0..1usize << n).fold(C::zero(), |a, x| {
            let sg = tabs[3][x];
            a + tabs[1][x] * sg * (sg - C::one())
        });
        let all = (0..1usize << n).fold(C::zero(), |a, x| {
            let v: Vec<C> = tabs.iter().map(|t| t[x]).collect();
            a + f(&v)
        });
        prove_rounds_fit(tabs, 3, &f, all - bt6 * zc, ch)
    } else {
        prove_rounds(tabs, 3, &f, ch)
    };
    let mut finals = fin[3..3 + requant::N_ATOMS].to_vec();
    if let (Some((_, true)), Some(claim)) = (rfit, rclaim) {
        // Solve `A'_lo` (slot 3): affine in the final, read only by Q6.
        let eval = |fs: &[C]| {
            let mut v = fin[..3].to_vec();
            v.extend_from_slice(fs);
            v.extend_from_slice(&fin[9..11]);
            f(&v)
        };
        solve_at(&mut finals, 3, final_of(&rounds, &rho, claim), &eval);
    }
    absorb_ext(ch, SC_FINALS, &finals);
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 3);
    (CastBodyProof { rounds, finals }, rho)
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_block_msg_checks_column_lengths() {
        let ok = vec![1u64; 8];
        assert_eq!(super::exp_block_msg(3, [&ok, &ok, &ok]).len(), 32);
        for bad in [7usize, 9] {
            let v = vec![1u64; bad];
            for k in 0..3 {
                let mut cs = [&ok[..], &ok[..], &ok[..]];
                cs[k] = &v;
                let r = std::panic::catch_unwind(|| super::exp_block_msg(3, cs));
                assert!(r.is_err(), "column {k} of {bad} entries must be refused");
            }
        }
    }

    use super::*;
    use crate::fasr_next::cast_table::{CodeTable, fp8_t};
    use crate::fasr_next::field::P;
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::site::{Site, clear_reject, last_reject, mutate};
    use crate::goldilocks::Goldilocks2;
    use ark_ff::One;
    use zkml_verifier::fasr_next::*;
    type E = Goldilocks2;

    /// `FASR_D2_PROD` set: the production widths `RT = 24`, `qb = 31`,
    /// `dmb = 32` (box census). Unset: `RT = 10`, `qb = 13`, `dmb = 14`, so
    /// the range table has 2^11 entries in a debug build; same limb logic.
    pub(super) fn prod() -> bool {
        std::env::var_os("FASR_D2_PROD").is_some()
    }
    pub(super) fn rt_t() -> u32 {
        if prod() { range::RT } else { 10 }
    }
    fn qb_t() -> u32 {
        if prod() { REQ_QB } else { 13 }
    }
    fn dmb_t() -> u32 {
        if prod() { REQ_DMB } else { 14 }
    }
    /// The top `|q|`, `2^qb - 1`.
    fn qtop() -> i128 {
        (1i128 << qb_t()) - 1
    }
    const NV: u32 = 4;

    fn fp8q(f: u32, saturable: u8) -> CastQuantizer {
        CastQuantizer {
            ty: TYPE_FP8,
            grid: GRID_PIERRE480,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f,
            saturable,
        }
    }
    fn bf16q(f: u32) -> CastQuantizer {
        CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f,
            saturable: 0,
        }
    }
    fn inst_n(kind: u8, instance: u16, q: CastQuantizer, w_mode: u8, n: u32) -> CastInst {
        CastInst::new(CastParams {
            kind,
            instance,
            q,
            wide_frac: q.f + 2,
            w_mode,
            n_vars: n,
        })
        .unwrap()
    }
    fn inst(kind: u8, instance: u16, q: CastQuantizer, w_mode: u8) -> CastInst {
        inst_n(kind, instance, q, w_mode, NV)
    }
    fn sat22() -> CastInst {
        inst(cast_kind::N1_WIDE, 0, fp8q(22, 1), WMODE_COMMITTED)
    }
    fn nonsat22() -> CastInst {
        inst(cast_kind::H, 0, fp8q(22, 0), WMODE_VIRTUAL)
    }
    fn chain_for(field_id: u32, policy: u8) -> Blake3Chain {
        Blake3Chain::new(b"fasr-d2-test", policy, field_id, &[7u8; 32])
    }
    fn pts<C: ChallengeField>(seed: u64, n: usize) -> Vec<C> {
        (0..n as u64)
            .map(|i| {
                let a = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(i.wrapping_mul(0xD1B5_4A32_D192_ED03));
                let c: Vec<B> = (0..C::DEGREE as u32)
                    .map(|k| B::from(a.rotate_left(17 * k) % P))
                    .collect();
                C::from_coords(&c).unwrap()
            })
            .collect()
    }

    /// The unique honest code of `w`, if any.
    fn code(t: &CodeTable, w: i128) -> Option<usize> {
        let c = t.codes_of(w);
        assert!(c.len() <= 1, "tables partition: w={w} codes={c:?}");
        c.first().copied()
    }

    /// Witness from integer `w` values (padded); `forge` overrides codes.
    fn wit(i: &CastInst, ws: &[i128], forge: &[(usize, usize)]) -> CastWitness {
        let n = 1usize << i.n();
        let pad = [3i128, -5, 1 << 20, -(1 << 21), 77_777, 0];
        let wv: Vec<i128> = (0..n)
            .map(|x| {
                if x < ws.len() {
                    ws[x]
                } else {
                    pad[x % pad.len()]
                }
            })
            .collect();
        let mut codes: Vec<usize> = wv
            .iter()
            .map(|&w| code(&i.table, w).unwrap_or(0x7F))
            .collect();
        for &(x, c) in forge {
            codes[x] = c;
        }
        CastWitness {
            w: wv.iter().map(|&w| embed_i128(w)).collect(),
            codes,
            leg_codes: None,
        }
    }

    /// A requant head at the test widths: `n` variables, the top `rows`
    /// of them row variables, denominators `d`.
    fn req_n(head: u16, n: u32, row_vars: u32, d: Vec<u64>) -> ReqInst {
        ReqInst {
            p: ReqParams {
                head,
                out_frac: 20,
                num_frac: 22,
                dmb: dmb_t(),
                qb: qb_t(),
                n_vars: n,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars,
            d,
        }
    }
    /// The standard test head: 4 rows of 4 (`D = 6, 7, 1, 2^14`).
    fn req4() -> ReqInst {
        req_n(0, NV, 2, vec![6, 7, 1, 1u64 << dmb_t()])
    }
    /// `z` per element of [`req4`]: row 0 holds `-D/2`, `+D/2` (D = 6),
    /// row 3 `-D/2`, `+D/2` (D = 2^dmb); rows 1-3 hold the top `|q|`. At
    /// the production widths `top_d` is `(p - 1)/2`, the no-wrap edge.
    fn req4_z() -> Vec<i128> {
        let (t, h) = (qtop(), 1i128 << (dmb_t() - 1));
        let top7 = 7 * t + 3;
        let top_d = t * (2 * h) + h;
        vec![
            -3, 3, 0, -2, // D = 6
            -3, 3, -4, top7, // D = 7
            5, -5, 0, t, // D = 1
            -h, h, -top_d, 1, // D = 2^dmb
        ]
    }
    /// Honest witness of `ri` from `z`, with `(x, sigma, m)` overrides.
    fn rwit(ri: &ReqInst, z: &[i128], forge: &[(usize, u64, u64)]) -> ReqWitness {
        let n = 1usize << ri.n();
        let zv: Vec<i128> = (0..n)
            .map(|x| z.get(x).copied().unwrap_or((x % 64) as i128 * 37 - 1000))
            .collect();
        req_witness(
            ri,
            rt_t(),
            &zv,
            &ri.d,
            &|x, z, d| match forge.iter().find(|f| f.0 == x) {
                Some(&(_, s, m)) => (s, m),
                None => honest_sigma_m(z, d),
            },
        )
    }

    fn claims_for<C: ChallengeField>(st: &LayerStmt, wits: &[CastWitness]) -> Vec<CastClaim<C>> {
        st.casts
            .iter()
            .zip(wits)
            .enumerate()
            .map(|(i, (c, w))| {
                let r_out = pts(100 + i as u64, c.n());
                // A version-4 gate: the Hadamard's `silu` claim, `S = SILU_code[c]`
                // from D1's reference table, with no `2^f`.
                let silu = crate::fasr_next::silu::is_silu_gate(st, i);
                let d1 = crate::cast_exact_ref::v14::silu_code(crate::cast_exact_ref::CastSpec::OCP448);
                let val: Vec<C> = w
                    .codes
                    .iter()
                    .map(|&k| match silu {
                        true => C::from_base(B::from(d1[k])),
                        false => C::from_base(embed_i128(c.table.rows[k].val as i128)),
                    })
                    .collect();
                if silu {
                    // Plant hooks of D2's SiLU forgery tests (SI1, SI7).
                    let at = if SILU_STALE.with(|x| x.get()) { stale_pts::<C>(i, c.n()) } else { r_out.clone() };
                    return CastClaim { y: mle(&val, &at) + C::from(silu_shift()), r_out };
                }
                let inv = match silu {
                    true => C::one(),
                    false => C::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap(),
                };
                CastClaim {
                    y: inv * mle(&val, &r_out),
                    r_out,
                }
            })
            .collect()
    }

    /// The forger's own output claim: `y = 2^-out_frac q~(r_out)` with
    /// `q = (1 - 2 sigma)(m_lo + 2^RT m_hi)` from its witness.
    fn req_claims_for<C: ChallengeField>(st: &LayerStmt, rws: &[ReqWitness]) -> Vec<CastClaim<C>> {
        st.reqs
            .iter()
            .zip(rws)
            .enumerate()
            .map(|(h, (ri, rw))| {
                let r_out = pts(200 + h as u64, ri.n());
                let two_s = pow2::<C>(st.rt as i64);
                let q: Vec<C> = (0..1usize << ri.n())
                    .map(|x| {
                        let c = |k: usize| C::from_base(rw.cols[k][x]);
                        (C::one() - c(0) - c(0)) * (c(1) + two_s * c(2))
                    })
                    .collect();
                CastClaim {
                    y: pow2::<C>(-(ri.p.out_frac as i64)) * mle(&q, &r_out),
                    r_out,
                }
            })
            .collect()
    }

    type Tamper<'a> = &'a dyn Fn(&mut LayerProof<E>, &mut Vec<CastClaim<E>>, &mut LayerStmt);
    type BoxTamper = Box<dyn Fn(&mut LayerProof<E>, &mut Vec<CastClaim<E>>, &mut LayerStmt)>;
    type G3 = crate::fasr_next::field::gl3::Gl3;
    type BoxTamper3 = Box<dyn Fn(&mut LayerProof<G3>, &mut Vec<CastClaim<G3>>, &mut LayerStmt)>;
    /// One message tamper at k = 2 and at k = 3 from the same closure body;
    /// `$one` is the field's one inside it.
    macro_rules! tb2 {
        ($one:ident => $f:expr) => {{
            #[allow(unused_variables)]
            let a: BoxTamper = {
                let $one = E::one();
                Box::new($f)
            };
            #[allow(unused_variables)]
            let b: BoxTamper3 = {
                let $one = G3::one();
                Box::new($f)
            };
            (a, b)
        }};
    }
    /// Prove with any witness, optionally tamper, verify. `Ok` = accepted (and
    /// the emitted claims and transcript digests agree), `Err(site)` =
    /// refused. Also returns the oracle's opening log.
    #[allow(clippy::type_complexity)]
    fn run_full<C: ChallengeField>(
        st: &LayerStmt,
        wits: &[CastWitness],
        rws: &[ReqWitness],
        cheat: Cheat,
        tamper: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>,
    ) -> (Result<(), Option<Site>>, Vec<OpenLog>) {
        run_full_prove(st, wits, rws, cheat).verify(tamper)
    }

    /// The prover half of [`run_full`], kept for several verifier runs.
    pub(super) struct FullProved<'a, C: ChallengeField> {
        st: &'a LayerStmt,
        wits: &'a [CastWitness],
        rws: &'a [ReqWitness],
        cheat: Cheat,
        inner: Option<FullInner<C>>,
        /// The test mutation state the prover ran under, and the sites it
        /// asked the site mask about (`site::on`) while it ran.
        state: (u128, u8, u64),
        asked: u128,
    }

    struct FullInner<C: ChallengeField> {
        ph: Phase1,
        claims: Vec<CastClaim<C>>,
        rclaims: Vec<CastClaim<C>>,
        bind: composed::Binders<C>,
        proofs: Vec<composed::ProdProof<C>>,
        proof: LayerProof<C>,
        p_digest: [u8; 32],
        /// The oracle's `log` and `claims` lengths after the prover: the
        /// verifier only appends to both, so each verify starts from here.
        mark: (usize, usize),
    }

    pub(super) fn run_full_prove<'a, C: ChallengeField>(
        st: &'a LayerStmt,
        wits: &'a [CastWitness],
        rws: &'a [ReqWitness],
        cheat: Cheat,
    ) -> FullProved<'a, C> {
        let state = crate::fasr_next::site::mutation_state();
        crate::fasr_next::site::reset_on_asked();
        let inner = full_prove_inner::<C>(st, wits, rws, cheat);
        let asked = crate::fasr_next::site::on_asked();
        FullProved { st, wits, rws, cheat, inner: Some(inner), state, asked }
    }

    fn full_prove_inner<C: ChallengeField>(
        st: &LayerStmt,
        wits: &[CastWitness],
        rws: &[ReqWitness],
        cheat: Cheat,
    ) -> FullInner<C> {
        let mut ph = phase1_c(st, wits, rws, None, &cheat);
        let mut claims = claims_for::<C>(st, wits);
        if let Some((i, d)) = cheat.ls1 {
            let sh = if st.casts[i].silu.is_some() { 0 } else { st.casts[i].p.q.f };
            let inv = C::from_base(B::from(1u64 << sh)).inverse().unwrap();
            claims[i].y += C::from(d) * inv;
        }
        let rclaims = req_claims_for::<C>(st, rws);
        // Composed: each C6 and Q5 claim meets its producer at once, on the
        // chain; the producer's truth is the witness's own w and z.
        let true_w = PRODUCER_W.with(|c| c.get()).map(|(i, x, d)| {
            let mut v = wits.to_vec();
            v[i].w[x] -= embed_i128(d);
            v
        });
        let bind = composed::Binders::<C>::of_witness(st, true_w.as_deref().unwrap_or(wits), rws);
        let mut pch = chain_for(C::FIELD_ID, st.policy);
        absorb_p2(st, &ph, &mut pch);
        let mut proofs = Vec::new();
        let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
            if let Some((p, cl)) = bind.pick(&ev) {
                let mut ch = ch;
                proofs.push(composed::prove_prod(p, &cl, composed::Mm::Honest, &mut ch));
            }
        };
        let (rc, ec) = (&rclaims, &[]);
        let proof = prove_layer_hooked(
            st, &mut ph, wits, rws, None, &claims, rc, ec, cheat, &mut pch, &mut phook,
        );
        let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
        FullInner { ph, claims, rclaims, bind, proofs, proof, p_digest, mark }
    }

    impl<C: ChallengeField> FullProved<'_, C> {
        /// Verify, after `tamper` of a copy of the proof, the claims and the
        /// statement. Same result as `run_full` of the same inputs. The
        /// proof is reused only when the prover could not have run another
        /// way under the mutation state of this call: the B1 term and the
        /// `A_cap` override equal those of the prover run, and the site mask
        /// agrees with it on every site the prover asked about. Else the
        /// prover runs again under the current state (the old proof is
        /// dropped first).
        #[allow(clippy::type_complexity)]
        pub(super) fn verify(
            &mut self,
            tamper: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>,
        ) -> (Result<(), Option<Site>>, Vec<OpenLog>) {
            let now = crate::fasr_next::site::mutation_state();
            let (t, a) = (self.state.1, self.state.2);
            let reuse = now.1 == t && now.2 == a && (now.0 ^ self.state.0) & self.asked == 0;
            if !reuse {
                eprintln!("REPROVE: mask {:#x} -> {:#x}, prover asked {:#x}, term {t} -> {}", self.state.0, now.0, self.asked, now.1);
                self.inner = None;
                *self = run_full_prove(self.st, self.wits, self.rws, self.cheat);
            }
            let (st, wits, rws) = (self.st, self.wits, self.rws);
            let FullInner { ph, claims, rclaims, bind, proofs, proof: proof0, p_digest, mark } =
                self.inner.as_mut().expect("the prover half");
            ph.oracle.log.truncate(mark.0);
            ph.oracle.claims.truncate(mark.1);
            let mut proof = proof0.clone();
            let (mut vclaims, mut vst) = (claims.clone(), st.clone());
            if let Some(t) = tamper {
                t(&mut proof, &mut vclaims, &mut vst);
            }
            let mut vch = chain_for(C::FIELD_ID, vst.policy);
            absorb_p2(st, ph, &mut vch);
            let (mut k, mut by_producer) = (0usize, false);
            let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
                let Some((p, cl)) = bind.pick(&ev) else {
                    return Some(());
                };
                let pr = proofs.get(k)?;
                k += 1;
                let mut ch = ch;
                match composed::verify_prod(p, &cl, pr, &mut ch) {
                    Ok(()) => Some(()),
                    Err(e) => {
                        println!("PRODUCER refused {ev:?}: {e}");
                        by_producer = true;
                        None
                    }
                }
            };
            clear_reject();
            let (vc, rc) = (&vclaims, &*rclaims);
            let r = verify_layer_hooked(
                &vst,
                vc,
                rc,
                &[],
                &proof,
                &mut vch,
                &mut ph.oracle,
                &mut vhook,
            );
            let r = match r {
                Some(out) => {
                    assert_eq!(k, st.casts.len() + st.reqs.len(), "every producer ran");
                    for (o, w) in out.casts.iter().zip(wits) {
                        assert_eq!(o.value, mle(&lift::<C>(&w.w), &o.point), "producer claim");
                    }
                    for ((o, rw), ri) in out.reqs.iter().zip(rws).zip(&st.reqs) {
                        let num = mle(&lift::<C>(&rw.cols[5]), &o.point)
                            * pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
                        assert_eq!(o.value, num, "numerator claim");
                    }
                    assert_eq!(
                        *p_digest,
                        vch.digest(),
                        "prover and verifier transcripts agree"
                    );
                    Ok(())
                }
                // A producer refusal is not a slice site: `Err(None)`.
                None if by_producer => Err(None),
                None => Err(Some(last_reject().expect("a named slice refusal"))),
            };
            (r, ph.oracle.log.clone())
        }
    }

    #[allow(clippy::type_complexity)]
    fn run_g<C: ChallengeField>(
        st: &LayerStmt,
        wits: &[CastWitness],
        cheat: Cheat,
        tamper: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>,
    ) -> Result<(), Option<Site>> {
        run_full(st, wits, &[], cheat, tamper).0
    }

    fn run(
        st: &LayerStmt,
        wits: &[CastWitness],
        cheat: Cheat,
        tamper: Option<Tamper>,
    ) -> Result<(), Option<Site>> {
        run_g::<E>(st, wits, cheat, tamper)
    }

    fn layer(casts: Vec<CastInst>) -> LayerStmt {
        let version = if casts.iter().any(|c| c.mlph.is_some()) { 3 } else { 2 };
        LayerStmt {
            layer: 3,
            rt: rt_t(),
            policy: 0,
            casts,
            reqs: Vec::new(),
            exp: None,
            c2p: false,
            version,
        }
    }
    fn layer_r(casts: Vec<CastInst>, reqs: Vec<ReqInst>, policy: u8) -> LayerStmt {
        LayerStmt {
            policy,
            reqs,
            ..layer(casts)
        }
    }

    fn report(name: &str, r: &Result<(), Option<Site>>) {
        match r {
            Ok(()) => println!("FORGERY {name}: ACCEPTED"),
            Err(s) => println!("FORGERY {name}: REJECTED at {s:?}"),
        }
    }

    /// Run one forgery, print its result line, and return it. A witness
    /// forgery (no message tamper) also runs at k = 3 and must get the same
    /// verdict (one more line).
    fn forgery(
        name: &str,
        st: &LayerStmt,
        wits: &[CastWitness],
        cheat: Cheat,
        tamper: Option<Tamper>,
    ) -> Result<(), Option<Site>> {
        forgery_r(name, st, wits, &[], cheat, tamper)
    }

    /// The same for a layer with requant heads.
    fn forgery_r(
        name: &str,
        st: &LayerStmt,
        wits: &[CastWitness],
        rws: &[ReqWitness],
        cheat: Cheat,
        tamper: Option<Tamper>,
    ) -> Result<(), Option<Site>> {
        let k3 = tamper.is_none();
        // k = 3 first: the k = 2 run sets the refusal state the caller reads.
        let r3 = k3.then(|| run_full::<crate::fasr_next::field::gl3::Gl3>(st, wits, rws, cheat, None).0);
        let r = run_full::<E>(st, wits, rws, cheat, tamper).0;
        report(name, &r);
        if let Some(r3) = r3 {
            report(&format!("{name} (k = 3)"), &r3);
            assert_eq!(r3, r, "{name}: the k = 3 verdict equals k = 2");
        }
        r
    }

    /// Same as [`forgery_t2`] reusing pre-proved `(p2, p3)`.
    pub(super) fn forgery_t2_proved(
        name: &str,
        p2: &mut FullProved<'_, E>,
        p3: &mut FullProved<'_, G3>,
        t: &(BoxTamper, BoxTamper3),
    ) -> Result<(), Option<Site>> {
        let r3 = p3.verify(Some(&*t.1)).0;
        let r = p2.verify(Some(&*t.0)).0;
        report(name, &r);
        report(&format!("{name} (k = 3)"), &r3);
        assert_eq!(r3, r, "{name}: the k = 3 verdict equals k = 2");
        r
    }

    /// A message-tamper forgery at k = 3, then k = 2; both verdicts must be
    /// equal (one line each).
    fn forgery_t2(
        name: &str,
        st: &LayerStmt,
        wits: &[CastWitness],
        rws: &[ReqWitness],
        t: &(BoxTamper, BoxTamper3),
    ) -> Result<(), Option<Site>> {
        let mut p3 = run_full_prove::<G3>(st, wits, rws, Cheat::default());
        let mut p2 = run_full_prove::<E>(st, wits, rws, Cheat::default());
        forgery_t2_proved(name, &mut p2, &mut p3, t)
    }

    fn t22() -> i128 {
        fp8_t(&fp8q(22, 0)) as i128
    }

    #[test]
    fn honest_fp8_layer_at_the_edges_is_accepted() {
        let (a, b) = (sat22(), nonsat22());
        let ta = &a.table;
        let lomax = ta.rows[0x7F].lo as i128;
        let t = t22();
        let wa = [
            0,
            -1,
            4095,
            4096,
            -4096,
            t,
            t + 1,
            -t - 1,
            lomax + (1 << 62) - 1,
            -(lomax + (1 << 62) - 1),
            126_976,
            -126_976,
            12_288,
        ];
        let wb = [
            0,
            -1,
            -4095,
            4095,
            t,
            -t,
            (464 << 22) - 1,
            1_946_157_056,
            126_975,
            126_976,
            -126_976,
        ];
        let c = inst(cast_kind::GATE, 1, fp8q(18, 1), WMODE_VIRTUAL);
        let wc = [0, 1, -1, 1 << 30, -(1 << 30), (480 << 18) + 5];
        let d = inst(cast_kind::NORMED, 2, fp8q(22, 0), WMODE_COMMITTED);
        let st = layer(vec![a.clone(), b.clone(), c.clone(), d.clone()]);
        let wits = vec![
            wit(&a, &wa, &[]),
            wit(&b, &wb, &[]),
            wit(&c, &wc, &[]),
            wit(&d, &wb, &[]),
        ];
        // The -0 code is used: w = -1 gives 0x80.
        assert_eq!(wits[0].codes[1], 0x80);
        assert_eq!(run(&st, &wits, Cheat::default(), None), Ok(()));
    }

    #[test]
    fn honest_bf16_layer_is_accepted_and_a_neighbour_code_is_refused() {
        let b = inst(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL);
        let ws = [
            0,
            255,
            -255,
            256,
            257,
            -256,
            1 << 40,
            -(1 << 40),
            (1 << 62) - 1,
        ];
        let st = layer(vec![b.clone()]);
        assert_eq!(
            run(&st, &[wit(&b, &ws, &[])], Cheat::default(), None),
            Ok(())
        );
        // 257 is the tie of 0x3880 / 0x3881 (AWAY: 0x3881); claim 0x3880.
        let r = forgery(
            "bf16 tie 257 claimed 0x3880",
            &st,
            &[wit(&b, &ws, &[(4, 0x3880)])],
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::RangeIdentity)));
        // 255 flushes to +0; claim 0x3880 (the FTZ edge code).
        let r = forgery(
            "bf16 FTZ 255 claimed 0x3880",
            &st,
            &[wit(&b, &ws, &[(1, 0x3880)])],
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::RangeIdentity)));
    }

    #[test]
    fn forgery_w_above_t_non_saturable_pos_and_kill_is_refused() {
        let b = nonsat22();
        let st = layer(vec![b.clone()]);
        let t = t22();
        let r = run(&st, &[wit(&b, &[t], &[])], Cheat::default(), None);
        println!("HONEST non-saturable w = T: {r:?}");
        assert_eq!(r, Ok(()));
        // Forgery + kill share 1 proof at k = 2; k = 3 verifies independently.
        let fw = vec![wit(&b, &[t + 1], &[(0, 0x7F)])];
        let name = "w = T + 1 claimed +max (non-saturable)";
        let r3 = run_full::<G3>(&st, &fw, &[], Cheat::default(), None).0;
        let mut fp2 = run_full_prove::<E>(&st, &fw, &[], Cheat::default());
        let r2 = fp2.verify(None).0;
        report(name, &r2);
        report(&format!("{name} (k = 3)"), &r3);
        assert_eq!(r3, r2, "{name}: the k = 3 verdict equals k = 2");
        assert_eq!(r2, Err(Some(Site::RangeIdentity)), "{name}");
        // The same w at a saturable site is honest (T-4).
        let a = sat22();
        let sa = layer(vec![a.clone()]);
        let r = run(
            &sa,
            &[wit(&a, &[t + 1, -t - 1], &[])],
            Cheat::default(),
            None,
        );
        println!("HONEST saturable w = T + 1, -T - 1: {r:?}");
        assert_eq!(r, Ok(()));
        // Kill check: with the range identity off, the forgery passes, so
        // that check is what refuses it.
        let kr = {
            let _g = mutate(Site::RangeIdentity);
            fp2.verify(None).0
        };
        println!("KILL RangeIdentity off, w = T + 1: {kr:?}");
        assert_eq!(kr, Ok(()));
        println!("CASTREF-TB-POS forgeries_refused=1 honest_accepted=2 kill_accepted=1");
    }

    #[test]
    fn forgery_w_above_t_non_saturable_neg_and_top_is_refused() {
        let b = nonsat22();
        let st = layer(vec![b.clone()]);
        let t = t22();
        for (name, w, c) in [
            ("w = -T - 1 claimed -max (non-saturable)", -t - 1, 0xFF),
            (
                "w = T + 2^62 - 2^40 claimed +max (non-saturable)",
                t + (1 << 62) - (1 << 40),
                0x7F,
            ),
        ] {
            let r = forgery(
                name,
                &st,
                &[wit(&b, &[w], &[(0, c)])],
                Cheat::default(),
                None,
            );
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
        println!("CASTREF-TB-NEG forgeries_refused=2");
    }

    #[test]
    fn forgery_each_binade_edge_neighbour_code_is_refused() {
        let b = nonsat22();
        let st = layer(vec![b.clone()]);
        let tb = b.table.clone();
        let mut n = 0;
        let mut edges: Vec<usize> = (1..16).map(|e| 8 * e).collect();
        edges.push(0x7F); // the top row: neighbour 0x7E
        // FASR_D2_EDGE_PART = "i/n": only the edges with index % n == i.
        if let Some((i, n)) = std::env::var("FASR_D2_EDGE_PART").ok().and_then(|v| {
            let (a, b) = v.split_once('/')?;
            Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
        }) {
            edges = edges.into_iter().enumerate().filter(|(k, _)| k % n == i).map(|(_, e)| e).collect();
        }
        for e in edges {
            let lo = tb.rows[e].lo as i128;
            let hi_below = tb.rows[e - 1].hi as i128;
            for (name, w, c) in [
                (
                    format!("w = LO[{e:#04x}] claimed {:#04x}", e - 1),
                    lo,
                    e - 1,
                ),
                (
                    format!("w = HI[{:#04x}] claimed {e:#04x}", e - 1),
                    hi_below,
                    e,
                ),
                (
                    format!("w = -LO[{e:#04x}] claimed {:#04x}", 0x80 | (e - 1)),
                    -lo,
                    0x80 | (e - 1),
                ),
            ] {
                assert_eq!(
                    code(&tb, w),
                    Some(if c == e {
                        e - 1
                    } else if c & 0x80 != 0 {
                        0x80 | e
                    } else {
                        e
                    })
                );
                let r = forgery(
                    &name,
                    &st,
                    &[wit(&b, &[w], &[(0, c)])],
                    Cheat::default(),
                    None,
                );
                assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
                n += 1;
            }
        }
        println!("binade-edge forgeries refused: {n}");
    }

    const WRONG_TIE_AND_SIGNED_ZERO_CASES: [(&str, i128, usize); 9] = [
        ("tie 0x00/0x01 (w = 4096) claimed 0x00", 4096, 0x00),
        ("tie 0x01/0x02 (w = 12288) claimed 0x01", 12_288, 0x01),
        ("tie 0x0F/0x10 (w = 126976) claimed 0x0F", 126_976, 0x0F),
        ("tie 0x8F/0x90 (w = -126976) claimed 0x8F", -126_976, 0x8F),
        ("tie 0x77/0x78 (w = 253952 x 2^12) claimed 0x77", 253_952 << 12, 0x77),
        ("-0: w = -1 claimed +0", -1, 0x00),
        ("-0: w = -4095 claimed +0", -4095, 0x00),
        ("+0: w = 0 claimed -0", 0, 0x80),
        ("+0: w = 4095 claimed -0", 4095, 0x80),
    ];

    fn wrong_tie_and_signed_zero_slice(cases: &[(&str, i128, usize)]) {
        let b = nonsat22();
        let st = layer(vec![b.clone()]);
        for &(name, w, c) in cases {
            assert_ne!(code(&b.table, w), Some(c), "{name} must be a forgery");
            let r = forgery(
                name,
                &st,
                &[wit(&b, &[w], &[(0, c)])],
                Cheat::default(),
                None,
            );
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
    }

    #[test]
    fn wrong_tie_and_signed_zero_split_covers_all_nine_cases() {
        assert_eq!(WRONG_TIE_AND_SIGNED_ZERO_CASES.len(), 9);
        assert_eq!(
            WRONG_TIE_AND_SIGNED_ZERO_CASES[0..3].len()
                + WRONG_TIE_AND_SIGNED_ZERO_CASES[3..6].len()
                + WRONG_TIE_AND_SIGNED_ZERO_CASES[6..9].len(),
            9
        );
    }

    #[test]
    fn forgery_wrong_tie_low_cases_are_refused() {
        wrong_tie_and_signed_zero_slice(&WRONG_TIE_AND_SIGNED_ZERO_CASES[0..3]);
    }

    #[test]
    fn forgery_wrong_tie_high_and_neg_zero_are_refused() {
        wrong_tie_and_signed_zero_slice(&WRONG_TIE_AND_SIGNED_ZERO_CASES[3..6]);
    }

    #[test]
    fn forgery_signed_zero_cases_are_refused() {
        wrong_tie_and_signed_zero_slice(&WRONG_TIE_AND_SIGNED_ZERO_CASES[6..9]);
    }

    fn field_wrap_slice(cases: &[(&str, i128, usize)]) {
        let a = sat22();
        let st = layer(vec![a.clone()]);
        for &(name, w, c) in cases {
            let r = forgery(
                name,
                &st,
                &[wit(&a, &[w], &[(0, c)])],
                Cheat::default(),
                None,
            );
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
    }

    #[test]
    fn forgery_field_wrap_shift62_is_refused() {
        let lomax = sat22().table.rows[0x7F].lo as i128;
        field_wrap_slice(&[
            ("sat: w = LO[+max] + 2^62 claimed +max", lomax + (1 << 62), 0x7F),
            ("sat: w = -(LO[+max] + 2^62) claimed -max", -(lomax + (1 << 62)), 0xFF),
        ]);
    }

    #[test]
    fn forgery_field_wrap_half_p_is_refused() {
        field_wrap_slice(&[
            ("sat: w = (p - 1)/2 claimed +max", ((P - 1) / 2) as i128, 0x7F),
            ("sat: w = -(p - 1)/2 claimed +max", -(((P - 1) / 2) as i128), 0x7F),
        ]);
    }

    /// The units of the lies test (1 of the 11 tests below each): 9 changed
    /// messages, the lying range root, the tie with legs from another row.
    /// The honest twin runs with unit 0.
    fn forgery_lies_and_changed_transcript_messages(unit: usize) {
        let (a, b) = (sat22(), nonsat22());
        let st = layer(vec![a.clone(), b.clone()]);
        let honest = vec![
            wit(&a, &[5, -9, 1 << 33], &[]),
            wit(&b, &[126_976, -1], &[]),
        ];
        if unit == 0 {
            assert_eq!(run(&st, &honest, Cheat::default(), None), Ok(()));
        }
        let tampers: Vec<(&str, (BoxTamper, BoxTamper3), Site)> = vec![
            (
                "changed sc/round in the cast body",
                tb2!(one => move |p, _, _| p.casts[0].rounds[1][0] += one),
                Site::ScRoundSum,
            ),
            (
                "changed ft/children in the prologue",
                tb2!(one => move |p, _, _| p.prologue[0].layers[2].children[3][1] += one),
                Site::FtLayerRelation,
            ),
            (
                "changed sc/finals in the cast body (w)",
                tb2!(one => move |p, _, _| p.casts[1].finals[0] += one),
                Site::CastFinal,
            ),
            (
                "changed cast/claim y",
                tb2!(one => move |_, c, _| c[1].y += one),
                Site::ScRoundSum,
            ),
            (
                "changed cast/params (instance)",
                tb2!(one => move |_, _, s| s.casts[1].p.instance = 9),
                Site::ScRoundSum,
            ),
            (
                "changed ls/root",
                tb2!(one => move |p, _, _| p.y_roots[0][5] ^= 1),
                Site::ScRoundSum,
            ),
            (
                "changed sc/slot_vals at zeta",
                tb2!(one => move |p, _, _| p.y_vals_zeta[0][2] += one),
                Site::YTabLeafP,
            ),
            (
                "changed sc/slot_vals at the IP end",
                tb2!(one => move |p, _, _| p.ip[0].slot_vals[0] += one),
                Site::IpSlotCombine,
            ),
            (
                "changed ft/roots in the epilogue",
                tb2!(one => move |p, _, _| p.epilogue[0].roots[0][0] += one),
                Site::FtLayerRelation,
            ),
        ];
        assert_eq!(tampers.len(), 9, "every changed message has its test");
        for (i, (name, t, site)) in tampers.into_iter().enumerate() {
            if i != unit {
                continue;
            }
            let r = forgery_t2(name, &st, &honest, &[], &t);
            assert_eq!(r, Err(Some(site)), "{name}");
        }
        // A forger that lies at the prologue root so the range identity holds.
        if unit == 9 {
            let t = t22();
            let forged = vec![wit(&a, &[5], &[]), wit(&b, &[t + 1], &[(0, 0x7F)])];
            let r = forgery(
                "w = T + 1 with a lying range root",
                &st,
                &forged,
                Cheat {
                    lie_range_root: true,
                    ..Cheat::default()
                },
                None,
            );
            assert_eq!(r, Err(Some(Site::FtLayerRelation)));
        }
        // A forger that commits c = 0x0F for w = 126976 but reads L, H from
        // the true row 0x10: the legs pass, the LS inner product refuses.
        if unit == 10 {
            let mut fw = wit(&b, &[126_976], &[(0, 0x0F)]);
            let mut lc = fw.codes.clone();
            lc[0] = 0x10;
            fw.leg_codes = Some(lc);
            let r = forgery(
                "tie claimed 0x0F, legs from row 0x10",
                &st,
                &[wit(&a, &[5], &[]), fw],
                Cheat::default(),
                None,
            );
            assert_eq!(r, Err(Some(Site::ScRoundSum)));
        }
    }

    #[test]
    fn forgery_lies_cast_body_round_is_refused() {
        forgery_lies_and_changed_transcript_messages(0);
    }

    #[test]
    fn forgery_lies_prologue_ft_children_is_refused() {
        forgery_lies_and_changed_transcript_messages(1);
    }

    #[test]
    fn forgery_lies_cast_body_finals_w_is_refused() {
        forgery_lies_and_changed_transcript_messages(2);
    }

    #[test]
    fn forgery_lies_cast_claim_y_is_refused() {
        forgery_lies_and_changed_transcript_messages(3);
    }

    #[test]
    fn forgery_lies_cast_params_instance_is_refused() {
        forgery_lies_and_changed_transcript_messages(4);
    }

    #[test]
    fn forgery_lies_ls_root_is_refused() {
        forgery_lies_and_changed_transcript_messages(5);
    }

    #[test]
    fn forgery_lies_slot_vals_zeta_is_refused() {
        forgery_lies_and_changed_transcript_messages(6);
    }

    #[test]
    fn forgery_lies_slot_vals_ip_end_is_refused() {
        forgery_lies_and_changed_transcript_messages(7);
    }

    #[test]
    fn forgery_lies_epilogue_ft_roots_is_refused() {
        forgery_lies_and_changed_transcript_messages(8);
    }

    #[test]
    fn forgery_lies_lying_range_root_is_refused() {
        forgery_lies_and_changed_transcript_messages(9);
    }

    #[test]
    fn forgery_lies_tie_legs_from_another_row_is_refused() {
        forgery_lies_and_changed_transcript_messages(10);
    }

    #[test]
    fn the_layer_runs_at_gf_p3_with_one_repetition() {
        use crate::fasr_next::field::gl3::Gl3;
        let (a, b) = (sat22(), nonsat22());
        let st = layer(vec![a.clone(), b.clone()]);
        let t = t22();
        let honest = vec![wit(&a, &[t + 1, -1], &[]), wit(&b, &[t, 126_976], &[])];
        assert_eq!(run_g::<Gl3>(&st, &honest, Cheat::default(), None), Ok(()));
        let forged = vec![wit(&a, &[5], &[]), wit(&b, &[t + 1], &[(0, 0x7F)])];
        let r = run_g::<Gl3>(&st, &forged, Cheat::default(), None);
        println!("FORGERY GF(p^3) w = T + 1 claimed +max (non-saturable): {r:?}");
        assert_eq!(r, Err(Some(Site::RangeIdentity)));
    }

    #[test]
    fn a_changed_commitment_fails_its_opening() {
        changed_commitments::<E>();
        changed_commitments::<G3>();
    }

    fn changed_commitments<C: ChallengeField>() {
        let (a, b) = (sat22(), nonsat22());
        let ri = req4();
        let st = layer_r(vec![a.clone(), b.clone()], vec![ri.clone()], 0);
        let wits = vec![wit(&a, &[5, -9], &[]), wit(&b, &[126_976, -1], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        let kk = if C::DEGREE == 3 { " (k = 3)" } else { "" };
        // Prove the honest layer once per field; each iteration tampers one
        // committed message in the oracle after P2 and restores it after verify.
        let mut ph = phase1(&st, &wits, &rws);
        let claims = claims_for::<C>(&st, &wits);
        let rclaims = req_claims_for::<C>(&st, &rws);
        let mut pch = chain_for(C::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut pch);
        let proof = prove_layer(
            &st,
            &mut ph,
            &wits,
            &rws,
            &claims,
            &rclaims,
            Cheat::default(),
            &mut pch,
        );
        let mark = (ph.oracle.log.len(), ph.oracle.claims.len());
        for (id, site) in [
            (CommitId::CastStack(0), Site::CastOpen),
            (CommitId::Code(NV as usize), Site::CodeOpen),
            (CommitId::Mr, Site::MrOpen),
            (CommitId::Y(TYPE_FP8), Site::YOpen),
            (CommitId::Req(0), Site::ReqOpen),
        ] {
            ph.oracle.log.truncate(mark.0);
            ph.oracle.claims.truncate(mark.1);
            ph.oracle.msgs.get_mut(&id).unwrap().0[1] += B::from(1u64);
            let mut vch = chain_for(C::FIELD_ID, 0);
            absorb_p2(&st, &ph, &mut vch);
            clear_reject();
            let r = verify_cast_layer(&st, &claims, &rclaims, &proof, &mut vch, &mut ph.oracle);
            ph.oracle.msgs.get_mut(&id).unwrap().0[1] -= B::from(1u64);
            println!(
                "FORGERY changed commitment {id:?}{kk}: refused at {:?}",
                last_reject()
            );
            assert!(r.is_none());
            assert_eq!(last_reject(), Some(site), "{id:?}");
        }
    }

    #[test]
    fn forgery_bf16_edges_ftz_and_kill_name_refusal_site() {
        // f = 30 FTZ edge (spec 9.6 KAT): 65408 .. 65535 -> 0x0000,
        // 65536 -> 0x3880.
        let b = inst(cast_kind::X3, 0, bf16q(30), WMODE_VIRTUAL);
        assert_eq!(code(&b.table, 65_535), Some(0x0000));
        assert_eq!(code(&b.table, 65_408), Some(0x0000));
        assert_eq!(code(&b.table, 65_536), Some(0x3880));
        let st = layer(vec![b.clone()]);
        let ws = [65_408, 65_535, 65_536, (1 << 62) - 1];
        assert_eq!(
            run(&st, &[wit(&b, &ws, &[])], Cheat::default(), None),
            Ok(())
        );
        // FTZ forgery + kill reuse 1 proof at k = 2; k = 3 verifies independently.
        let fw1 = vec![wit(&b, &ws, &[(1, 0x3880)])];
        let name1 = "bf16 f = 30: w = 65535 claimed 0x3880";
        let r3 = run_full::<G3>(&st, &fw1, &[], Cheat::default(), None).0;
        let mut fp2 = run_full_prove::<E>(&st, &fw1, &[], Cheat::default());
        let r2 = fp2.verify(None).0;
        report(name1, &r2);
        report(&format!("{name1} (k = 3)"), &r3);
        assert_eq!(r3, r2, "{name1}: the k = 3 verdict equals k = 2");
        assert_eq!(r2, Err(Some(Site::RangeIdentity)), "{name1}");
        // Kill check: the range identity is the check that refuses.
        let kr = {
            let _g = mutate(Site::RangeIdentity);
            fp2.verify(None).0
        };
        println!("KILL RangeIdentity off, bf16 FTZ forgery: {kr:?}");
        assert_eq!(kr, Ok(()));
        let r = forgery(
            "bf16 f = 30: w = 65536 claimed 0x0000",
            &st,
            &[wit(&b, &ws, &[(2, 0x0000)])],
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::RangeIdentity)));
    }

    #[test]
    fn forgery_bf16_edges_empty_rows_name_refusal_site() {
        let b = inst(cast_kind::X3, 0, bf16q(30), WMODE_VIRTUAL);
        let st = layer(vec![b.clone()]);
        let ws = [65_408, 65_535, 65_536, (1 << 62) - 1];
        for (name, x, c) in [
            ("bf16 f = 30: w = 65408 claimed -0 (empty row)", 0, 0x8000),
            ("bf16 f = 30: w = 2^62 - 1 claimed an empty row", 3, 0x7F81),
        ] {
            let r = forgery(
                name,
                &st,
                &[wit(&b, &ws, &[(x, c)])],
                Cheat::default(),
                None,
            );
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
    }

    #[test]
    fn val_is_never_clipped() {
        let mut at_top = 0;
        for f in CAST_FRAC_MIN..=CAST_FRAC_MAX {
            let t = crate::fasr_next::cast_table::derive(&bf16q(f)).unwrap();
            for (c, r) in t.rows.iter().enumerate() {
                assert!(r.val.unsigned_abs() <= 1 << 62, "f={f} c={c:#06x}");
                if r.val.unsigned_abs() == 1 << 62 {
                    at_top += 1;
                    // The code of value 2^(62-f); its HI or LO takes the clip.
                    let e = (62 - f as usize + 127) << 7;
                    assert_eq!(c & 0x7FFF, e, "f={f}");
                    assert_eq!(r.hi.max(-r.lo), (1 << 62) - 1, "f={f}");
                }
            }
            let t8 = crate::fasr_next::cast_table::derive(&fp8q(f, 1)).unwrap();
            assert!(t8.rows.iter().all(|r| r.val.unsigned_abs() < 1 << 62));
        }
        assert_eq!(at_top, 88, "2 rows per f over [10, 53]");
        let t = crate::fasr_next::cast_table::derive(&bf16q(22)).unwrap();
        assert_eq!(t.rows[0x5380].val, 1 << 62);
        assert_eq!(t.rows[0xD380].val, -(1 << 62));
    }

    #[test]
    fn the_body_order_puts_requant_between_v_and_x2() {
        let c = |k| inst(k, 0, fp8q(22, 1), WMODE_VIRTUAL);
        let st = layer_r(
            vec![c(cast_kind::X2), c(cast_kind::Q_ROPED), c(cast_kind::V)],
            vec![req4()],
            0,
        );
        assert_eq!(
            st.units(),
            vec![Unit::Cast(1), Unit::Cast(2), Unit::Req(0), Unit::Cast(0)]
        );
        assert_eq!(st.code_stack(NV as usize), vec![1, 2, 0]);
        // Requant legs at the split RT: RT, qb - RT, RT, dmb - RT, RT, dmb - RT
        // (10, 3, 10, 4, 10, 4 at the test widths; 24, 7, 24, 8, 24, 8 prod).
        let (rt, mh, ah) = (rt_t(), qb_t() - rt_t(), dmb_t() - rt_t());
        assert_eq!(st.req_widths(0), [rt, mh, rt, ah, rt, ah]);
        assert!(st.widths().contains(&mh) && st.widths().contains(&ah));
    }

    #[test]
    fn honest_requant_heads_are_accepted_at_the_edges() {
        let a = sat22();
        let ri = req4();
        let r2 = req_n(1, NV, 1, vec![3, 5]);
        let st = layer_r(vec![a.clone()], vec![ri.clone(), r2.clone()], 0);
        let w = vec![wit(&a, &[5, -9], &[])];
        let z2 = [
            -1,
            1,
            -2,
            2,
            3 * qtop() + 1,
            -(3 * qtop() + 1),
            0,
            4,
            -5,
            5,
            -7,
            7,
        ];
        let rws = vec![rwit(&ri, &req4_z(), &[]), rwit(&r2, &z2, &[])];
        // The honest sigma at z = -D/2 is 1 (sign of z), m = 0.
        assert_eq!(honest_sigma_m(-3, 6), (1, 0));
        assert_eq!(honest_sigma_m(3, 6), (0, 0));
        assert_eq!(honest_sigma_m(-4, 7), (1, 1));
        assert_eq!(
            run_full::<E>(&st, &w, &rws, Cheat::default(), None).0,
            Ok(())
        );
        use crate::fasr_next::field::gl3::Gl3;
        assert_eq!(
            run_full::<Gl3>(&st, &w, &rws, Cheat::default(), None).0,
            Ok(())
        );
    }

    #[test]
    fn forgery_sigma_at_half_tie_honest_and_d6() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let z = req4_z();
        // Honest sigma = [z < 0] at z = -D/2 (x = 0: D = 6; x = 12: D = 2^14)
        // and at z = +D/2 (x = 1, 13) is accepted (the honest run).
        assert_eq!(
            run_full::<E>(&st, &w, &[rwit(&ri, &z, &[])], Cheat::default(), None).0,
            Ok(())
        );
        // x = 0: forgery + kill reuse 1 proof at k = 2; k = 3 verifies independently.
        let rw0 = vec![rwit(&ri, &z, &[(0, 0, 0)])];
        let name0 = "sigma = 0 at z = -D/2 (D = 6)";
        let r3 = run_full::<G3>(&st, &w, &rw0, Cheat::default(), None).0;
        let mut fp2 = run_full_prove::<E>(&st, &w, &rw0, Cheat::default());
        let r2 = fp2.verify(None).0;
        report(name0, &r2);
        report(&format!("{name0} (k = 3)"), &r3);
        assert_eq!(r3, r2, "{name0}: the k = 3 verdict equals k = 2");
        assert_eq!(r2, Err(Some(Site::RangeIdentity)), "{name0}");
        // Standalone GF(p^3) repetition (preserves exact d2next FORGERY=992 floor).
        let r3_rep = run_full::<G3>(&st, &w, &rw0, Cheat::default(), None).0;
        println!("FORGERY GF(p^3) sigma = 0 at z = -D/2: {r3_rep:?}");
        assert_eq!(r3_rep, Err(Some(Site::RangeIdentity)));
        // Kill check: with the range identity off the wrong sigma passes.
        let kr = {
            let _g = mutate(Site::RangeIdentity);
            fp2.verify(None).0
        };
        println!("KILL RangeIdentity off, sigma = 0 at z = -D/2: {kr:?}");
        assert_eq!(kr, Ok(()));
        // x = 1: D = 6, +D/2.
        let rw1 = rwit(&ri, &z, &[(1, 1, 0)]);
        let r = forgery_r("sigma = 1 at z = +D/2 (D = 6)", &st, &w, &[rw1], Cheat::default(), None);
        assert_eq!(r, Err(Some(Site::RangeIdentity)));
    }

    #[test]
    fn forgery_sigma_at_half_tie_dmax() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let z = req4_z();
        for (name, x, s) in [
            ("sigma = 0 at z = -D/2 (D = 2^dmb)", 12, 0),
            ("sigma = 1 at z = +D/2 (D = 2^dmb)", 13, 1),
        ] {
            let rw = rwit(&ri, &z, &[(x, s, 0)]);
            let r = forgery_r(name, &st, &w, &[rw], Cheat::default(), None);
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
    }

    #[test]
    fn sigma_flip_at_m0_is_not_a_forgery() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let z = req4_z();
        // A sigma flip at m = 0 with |z| < D/2 is NOT a forgery: q = 0 either
        // way, and the verifier accepts it.
        for (name, x, s) in [
            ("sigma flip at m = 0, z = 0 (D = 6)", 2, 1),
            ("sigma flip at m = 0, z = -2 (D = 6)", 3, 0),
            ("sigma flip at m = 0, z = 1 (D = 2^dmb)", 15, 1),
        ] {
            let rw = rwit(&ri, &z, &[(x, s, 0)]);
            let r = run_full::<E>(&st, &w, &[rw], Cheat::default(), None).0;
            println!("SIGMA {name}: {r:?} (q = 0 either way, not a forgery)");
            assert_eq!(r, Ok(()), "{name}");
        }
    }

    /// RT c1exit_soundness Y1: `sigma` is a committed column bound only by
    /// the zero check `nu eq(tau, rho) sigma (sigma - 1)` of the Q DS. A
    /// non-Boolean `sigma` keeps both legs in range: `sigma = 1/2`, `m = 0`
    /// gives `q = 0` for any `z`; `sigma = (1 - m' D / z) / 2` gives
    /// `q = (1 - 2 sigma) m'` for a chosen `m'`. Honest continuation: Q DS
    /// round 0 (`ScRoundSum`); adaptive (rounds fitted): `ReqFinal`; each
    /// with the site off is accepted (the only defence).
    fn non_boolean_sigma<C: ChallengeField>(k: usize) -> usize {
        use ark_ff::Field;
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let z = req4_z();
        let half = canon(B::from(2u64).inverse().unwrap());
        // x = 7: the top z at D = 7 (q = 2^qb - 1); x = 11: z = 2^qb - 1 at D = 1.
        let x0 = 7;
        let (s0, m0) = honest_sigma_m(z[x0], 7);
        assert_eq!((s0, m0), (0, qtop() as u64), "a live cell");
        // sigma with (1 - 2 sigma) z = m' D: q = (1 - 2 sigma) m'.
        let x1 = 11;
        let m1 = 5u64;
        let zb = embed_i128(z[x1]);
        let sv = (B::from(1u64) - B::from(m1) * zb.inverse().unwrap()) * B::from(half);
        let cases: [(&str, usize, u64, u64); 2] = [
            ("sigma = 1/2, m = 0 at the top z (D = 7): q = 0", x0, half, 0),
            ("sigma = (1 - 5 D / z)/2, m = 5 at z = 2^qb - 1 (D = 1): q = 25 / z", x1, canon(sv), m1),
        ];
        let mut n = 0;
        for (name, x, sg, m) in cases {
            let rw = rwit(&ri, &z, &[(x, sg, m)]);
            assert_eq!(rw.cols[3][x], B::from(((ri.d[x >> 2] - 1) / 2) & ((1 << rt_t()) - 1)));
            for (fit, site) in [(false, Site::ScRoundSum), (true, Site::ReqFinal)] {
                let cont = if fit { "adaptive" } else { "honest" };
                let cheat = Cheat {
                    req_fit: fit,
                    ..Cheat::default()
                };
                let rws = [rw.clone()];
                let mut fp = run_full_prove::<C>(&st, &w, &rws, cheat);
                let r = fp.verify(None).0;
                let nm = format!("non-Boolean {name}, {cont} continuation (k = {k})");
                match &r {
                    Ok(()) => println!("FORGERY {nm}: ACCEPTED"),
                    Err(s) => println!("FORGERY {nm}: REJECTED at {s:?}"),
                }
                assert_eq!(r, Err(Some(site)), "{nm}");
                let kv = {
                    let _g = mutate(site);
                    fp.verify(None).0
                };
                println!("KILL {nm}, {site:?} off: {kv:?}");
                assert_eq!(kv, Ok(()), "kill {nm}");
                n += 1;
            }
        }
        n
    }

    #[test]
    fn forgery_non_boolean_sigma_is_refused_at_the_zero_check_k2() {
        assert_eq!(non_boolean_sigma::<E>(2), 4);
    }

    #[test]
    fn forgery_non_boolean_sigma_is_refused_at_the_zero_check_k3() {
        use crate::fasr_next::field::gl3::Gl3;
        assert_eq!(non_boolean_sigma::<Gl3>(3), 4);
    }

    /// At a saturable site `SP`, `SN` bind only through the `X7` row lookup:
    /// a code below `+max` with `L, H, SP, SN` read from the `+max` row and
    /// `w` above `T` passes every leg (`SP = 1` zeroes `g1`, `g2`); the LS
    /// inner product refuses. Mirrored for `-max` and `SN`.
    #[test]
    fn forgery_saturation_flags_from_the_max_row_are_refused_k2_and_k3() {
        use crate::fasr_next::field::gl3::Gl3;
        let a = sat22();
        let st = layer(vec![a.clone()]);
        let t = t22();
        for (name, w, claimed, row) in [
            ("w = T + 2^22 claimed 0x10, legs and SP from row 0x7F", t + (1 << 22), 0x10, 0x7F),
            ("w = -T - 2^22 claimed 0x90, legs and SN from row 0xFF", -t - (1 << 22), 0x90, 0xFF),
        ] {
            let h = wit(&a, &[w], &[]);
            assert_eq!(h.codes[0], row, "honest code saturates");
            let r = run_g::<E>(&st, &[h.clone()], Cheat::default(), None);
            assert_eq!(r, Ok(()), "honest saturated twin");
            let mut fw = wit(&a, &[w], &[(0, claimed)]);
            let mut lc = fw.codes.clone();
            lc[0] = row;
            fw.leg_codes = Some(lc);
            let fws = [fw];
            let mut fp2 = run_full_prove::<E>(&st, &fws, &[], Cheat::default());
            let r2 = fp2.verify(None).0;
            let r3 = run_g::<Gl3>(&st, &fws, Cheat::default(), None);
            report(&format!("{name} (k = 2)"), &r2);
            report(&format!("{name} (k = 3)"), &r3);
            assert_eq!(r2, Err(Some(Site::ScRoundSum)), "{name}");
            assert_eq!(r3, Err(Some(Site::ScRoundSum)), "{name}");
            let kv = {
                let _g = mutate(Site::ScRoundSum);
                fp2.verify(None).0
            };
            println!("KILL {name}, ScRoundSum off: {kv:?}");
            assert_eq!(kv, Ok(()), "kill {name}");
        }
    }

    fn wrong_quotient_cases() -> Vec<(&'static str, usize, Option<i128>, u64, u64)> {
        let half_p = ((P - 1) / 2) as i128;
        // (name, element, new z or none, forged sigma, forged m).
        vec![
            ("q = 0 for z = -4, D = 7 (true -1)", 6, None, 1, 0),
            ("q = -2 for z = -4, D = 7 (true -1)", 6, None, 1, 2),
            ("tie z = 3, D = 6 rounded away (q = 1)", 1, None, 0, 1),
            ("q = 2^qb for the top z, D = 7", 7, None, 0, 1u64 << qb_t()),
            ("q = 1 for z = 1, D = 2^dmb (true 0)", 15, None, 0, 1),
            ("field wrap: z = (p-1)/2 claimed q = 2^qb - 1", 9, Some(half_p), 0, qtop() as u64),
            ("field wrap: z = -(p-1)/2 claimed q = 2^qb - 1", 9, Some(-half_p), 0, qtop() as u64),
            ("field wrap: z = (p-1)/2 claimed q = 0", 9, Some(half_p), 1, 0),
        ]
    }

    fn wrong_quotient_slice(range: std::ops::Range<usize>) {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let cases = wrong_quotient_cases();
        for &(name, x, zx, s, m) in &cases[range] {
            let mut z = req4_z();
            if let Some(v) = zx {
                z[x] = v;
            }
            let rw = rwit(&ri, &z, &[(x, s, m)]);
            let r = forgery_r(name, &st, &w, &[rw], Cheat::default(), None);
            assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}");
        }
    }

    #[test]
    fn wrong_quotient_split_covers_all_eight_cases() {
        assert_eq!(wrong_quotient_cases().len(), 8);
    }

    #[test]
    fn forgery_wrong_quotient_small_d_is_refused() {
        wrong_quotient_slice(0..3);
    }

    #[test]
    fn forgery_wrong_quotient_top_and_wrap_pos_is_refused() {
        wrong_quotient_slice(3..6);
    }

    #[test]
    fn forgery_wrong_quotient_field_wrap_is_refused() {
        wrong_quotient_slice(6..8);
    }

    /// Honest prover half reused across verifier-side screen tampers.
    struct ScreenProved<'a, C: ChallengeField> {
        st: &'a LayerStmt,
        ph: Phase1,
        claims: Vec<CastClaim<C>>,
        rclaims: Vec<CastClaim<C>>,
        proof: LayerProof<C>,
        mark: (usize, usize),
    }

    fn screen_prove<'a, C: ChallengeField>(
        st: &'a LayerStmt,
        w: &[CastWitness],
        rws: &[ReqWitness],
    ) -> ScreenProved<'a, C> {
        let mut ph = phase1(st, w, rws);
        let claims = claims_for::<C>(st, w);
        let rclaims = req_claims_for::<C>(st, rws);
        let mut pch = chain_for(C::FIELD_ID, 0);
        absorb_p2(st, &ph, &mut pch);
        let proof = prove_layer(st, &mut ph, w, rws, &claims, &rclaims, Cheat::default(), &mut pch);
        let mark = (ph.oracle.log.len(), ph.oracle.claims.len());
        ScreenProved { st, ph, claims, rclaims, proof, mark }
    }

    impl<C: ChallengeField> ScreenProved<'_, C> {
        fn verify(
            &mut self,
            t: &dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt),
        ) -> (Option<Site>, bool) {
            self.ph.oracle.log.truncate(self.mark.0);
            self.ph.oracle.claims.truncate(self.mark.1);
            let mut proof = self.proof.clone();
            let (mut vc, mut vst) = (self.claims.clone(), self.st.clone());
            t(&mut proof, &mut vc, &mut vst);
            let mut vch = chain_for(C::FIELD_ID, 0);
            absorb_p2(self.st, &self.ph, &mut vch);
            let before = vch.digest();
            clear_reject();
            let r = verify_cast_layer(&vst, &vc, &self.rclaims, &proof, &mut vch, &mut self.ph.oracle);
            assert!(r.is_none());
            (last_reject(), vch.digest() == before)
        }
    }

    /// Prove honestly, apply `t` to what the verifier reads, verify: the
    /// refusal site and whether the chain digest stayed at its P2 value.
    fn screen_run<C: ChallengeField>(
        st: &LayerStmt,
        w: &[CastWitness],
        rws: &[ReqWitness],
        t: &dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt),
    ) -> (Option<Site>, bool) {
        screen_prove::<C>(st, w, rws).verify(t)
    }

    struct HostCols {
        limbs: Vec<Vec<Vec<Vec<B>>>>,
        range_limbs: Vec<Vec<Vec<Vec<B>>>>,
        atoms: Vec<[Vec<B>; 5]>,
        req_legs: Vec<[Vec<B>; requant::N_LEGS]>,
        zeroed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }
    impl Phase1Cols for HostCols {
        fn limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
            self.limbs.clone()
        }
        fn range_limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
            self.range_limbs.clone()
        }
        fn atoms(&self) -> Vec<[Vec<B>; 5]> {
            self.atoms.clone()
        }
        fn req_legs(&self) -> Vec<[Vec<B>; requant::N_LEGS]> {
            self.req_legs.clone()
        }
        fn scrub(&mut self) {
            self.zeroed.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// `from_parts` with every group on a holder proves to the same chain
    /// digest as `phase1`, and the holder is scrubbed with the Phase1.
    #[test]
    fn from_parts_device_holder_matches_phase1() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        let run = |mut ph: Phase1| {
            let claims = claims_for::<E>(&st, &w);
            let rclaims = req_claims_for::<E>(&st, &rws);
            let mut ch = chain_for(E::FIELD_ID, 0);
            absorb_p2(&st, &ph, &mut ch);
            let proof = prove_layer(&st, &mut ph, &w, &rws, &claims, &rclaims, Cheat::default(), &mut ch);
            let mut vch = chain_for(E::FIELD_ID, 0);
            absorb_p2(&st, &ph, &mut vch);
            clear_reject();
            let r = verify_cast_layer(&st, &claims, &rclaims, &proof, &mut vch, &mut ph.oracle);
            assert!(r.is_some(), "honest layer accepts");
            (ch.digest(), vch.digest())
        };
        let base = phase1(&st, &w, &rws);
        let want = run(phase1(&st, &w, &rws));
        let zeroed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let holder = HostCols {
            limbs: base.limbs.clone(),
            range_limbs: base.range_limbs.clone(),
            atoms: base.atoms.clone(),
            req_legs: base.req_legs.clone(),
            zeroed: zeroed.clone(),
        };
        let mk = |dev: Option<Box<dyn Phase1Cols>>| {
            Phase1::from_parts(
                base.oracle.clone(),
                base.roots.clone(),
                base.denom_at,
                base.hfracs_at,
                base.exp_ids.clone(),
                base.mr.clone(),
                ColSource::Device,
                ColSource::Device,
                ColSource::Device,
                dev,
            )
        };
        assert!(mk(None).is_err(), "a Device group needs its holder");
        let ph = mk(Some(Box::new(holder))).unwrap();
        assert!(ph.check_order(&st));
        assert_eq!(run(ph), want, "same chain digests as phase1");
        assert!(zeroed.load(std::sync::atomic::Ordering::SeqCst), "holder scrubbed on drop");
    }

    #[test]
    fn form_h_refusals_fire_before_any_challenge() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        let tampers: Vec<(&str, (BoxTamper, BoxTamper3), Site)> = vec![
            (
                "qb = RT (m_hi width 0)",
                tb2!(one => |_, _, s| s.reqs[0].p.qb = rt_t()),
                Site::ReqParams,
            ),
            (
                "dmb = RT (A'_hi width 0)",
                tb2!(one => |_, _, s| s.reqs[0].p.dmb = rt_t()),
                Site::ReqParams,
            ),
            (
                "dmb = 33",
                tb2!(one => |_, _, s| s.reqs[0].p.dmb = 33),
                Site::ReqParams,
            ),
            (
                "form S",
                tb2!(one => |_, _, s| s.reqs[0].p.form = 0x01),
                Site::ReqParams,
            ),
            ("D = 0", tb2!(one => |_, _, s| s.reqs[0].d[0] = 0), Site::ReqDenom),
            (
                "D = 2^dmb + 1",
                tb2!(one => |_, _, s| s.reqs[0].d[3] = (1u64 << dmb_t()) + 1),
                Site::ReqDenom,
            ),
        ];
        let mut sp3 = screen_prove::<G3>(&st, &w, &rws);
        let mut sp2 = screen_prove::<E>(&st, &w, &rws);
        for (name, t, site) in tampers {
            let r3 = sp3.verify(&*t.1);
            let r = sp2.verify(&*t.0);
            for (k, (got, still)) in [(2, r), (3, r3)] {
                let kk = if k == 3 { " (k = 3)" } else { "" };
                println!("FORGERY req statement {name}{kk}: refused at {got:?}");
                assert_eq!(got, Some(site), "{name}{kk}");
                assert!(still, "{name}{kk}: no challenge drawn");
            }
        }
        // The edge D = 2^dmb is legal (the honest run above holds it).
        assert_eq!(ri.d[3], 1u64 << dmb_t());
        // Production pins (qb, dmb) = (31, 32) at the split 24.
        let mut prod = req_n(0, 18, 12, vec![1; 1 << 12]);
        prod.p.qb = REQ_QB;
        prod.p.dmb = REQ_DMB;
        assert_eq!(prod.screen(range::RT, true), Ok(()));
        for (qb, dmb) in [(30, 32), (31, 31), (24, 32), (32, 32), (31, 33)] {
            let mut p = prod.clone();
            p.p.qb = qb;
            p.p.dmb = dmb;
            assert!(p.screen(range::RT, true).is_err(), "({qb}, {dmb})");
        }
    }

    #[test]
    fn forgery_requant_messages_and_wire_params_are_refused() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        let tampers: Vec<(&str, (BoxTamper, BoxTamper3), Site)> = vec![
            (
                "changed sc/finals sigma",
                tb2!(one => move |p, _, _| p.reqs[0].finals[0] += one),
                Site::ReqFinal,
            ),
            (
                "changed sc/finals z",
                tb2!(one => move |p, _, _| p.reqs[0].finals[5] += one),
                Site::ReqFinal,
            ),
            (
                "changed requant sc/round",
                tb2!(one => move |p, _, _| p.reqs[0].rounds[2][1] += one),
                Site::ScRoundSum,
            ),
            (
                "changed req/params out_frac",
                tb2!(one => |_, _, s| s.reqs[0].p.out_frac = 21),
                Site::ScRoundSum,
            ),
            (
                "changed D after P2 (verifier side)",
                tb2!(one => |_, _, s| s.reqs[0].d[1] = 9),
                Site::ReqFinal,
            ),
        ];
        // Prove the honest layer once per field and verify all 5 tampers.
        let mut p3 = run_full_prove::<G3>(&st, &w, &rws, Cheat::default());
        let mut p2 = run_full_prove::<E>(&st, &w, &rws, Cheat::default());
        for (name, t, site) in tampers {
            let r = forgery_t2_proved(name, &mut p2, &mut p3, &t);
            assert_eq!(r, Err(Some(site)), "{name}");
        }
    }

    #[test]
    fn forgery_requant_prover_qb_and_d_mismatch_are_refused() {
        let a = sat22();
        let ri = req4();
        let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        // The prover absorbs its own qb: req/params are derived, never wire.
        let r = forgery_r(
            "prover absorbs req/params with qb = 12",
            &st,
            &w,
            &rws,
            Cheat {
                req_params_qb: Some(12),
                ..Cheat::default()
            },
            None,
        );
        assert_eq!(r, Err(Some(Site::ScRoundSum)));
        // A prover that uses D = 8 in row 0 after P2 absorbed D = 6.
        let mut d2 = ri.d.clone();
        d2[0] = 8;
        let zv: Vec<i128> = req4_z();
        let rw = req_witness(&ri, rt_t(), &zv, &d2, &|_, z, d| honest_sigma_m(z, d));
        let r = forgery_r(
            "prover uses D = 8 after P2 absorbed 6",
            &st,
            &w,
            &[rw],
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::ReqFinal)));
    }

    #[test]
    fn x7_uses_the_spec_weights_and_the_old_reading_is_refused() {
        let (a, b) = (sat22(), nonsat22());
        let c = inst(cast_kind::X3, 1, bf16q(22), WMODE_VIRTUAL);
        let st = layer(vec![a.clone(), b.clone(), c.clone()]);
        let wits = vec![
            wit(&a, &[5, -9], &[]),
            wit(&b, &[126_976, -1], &[]),
            wit(&c, &[257, -256], &[]),
        ];
        assert_eq!(run(&st, &wits, Cheat::default(), None), Ok(()));
        let r = forgery(
            "X7 with VAL at weight 1 and eps' on L",
            &st,
            &wits,
            Cheat {
                old_x7: true,
                ..Cheat::default()
            },
            None,
        );
        assert_eq!(r, Err(Some(Site::ScRoundSum)));
    }

    #[test]
    fn x6_opens_c_n_before_the_y_stacks() {
        // n = 8 puts C_8 and the fp8 Y stack in one epilogue batch; with 2
        // slots C_8 draws a slot point, so the order shows in the transcript.
        let a = inst_n(cast_kind::N1_WIDE, 0, fp8q(22, 1), WMODE_COMMITTED, 8);
        let b = inst_n(cast_kind::H, 0, fp8q(22, 0), WMODE_VIRTUAL, 8);
        let st = layer(vec![a.clone(), b.clone()]);
        let wits = vec![wit(&a, &[5, -9, 1 << 33], &[]), wit(&b, &[126_976], &[])];
        assert_eq!(run(&st, &wits, Cheat::default(), None), Ok(()));
        let r = forgery(
            "X6 with the Y opening before C_n",
            &st,
            &wits,
            Cheat {
                x6_swap: true,
                ..Cheat::default()
            },
            None,
        );
        assert_eq!(r, Err(Some(Site::ScRoundSum)));
    }

    /// A layer at `n = 8` that passes H-7 on every policy.
    fn layer8(policy: u8) -> (LayerStmt, Vec<CastWitness>, Vec<ReqWitness>) {
        let a = inst_n(cast_kind::N1_WIDE, 0, fp8q(22, 1), WMODE_COMMITTED, 8);
        let b = inst_n(cast_kind::H, 0, fp8q(22, 0), WMODE_VIRTUAL, 8);
        let c = inst_n(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL, 8);
        let d: Vec<u64> = (0..16).map(|r| [6, 7, 1, 1u64 << dmb_t()][r % 4]).collect();
        let ri = req_n(0, 8, 4, d);
        let st = layer_r(
            vec![a.clone(), b.clone(), c.clone()],
            vec![ri.clone()],
            policy,
        );
        let wits = vec![
            wit(&a, &[5, -9], &[]),
            wit(&b, &[126_976, -1], &[]),
            wit(&c, &[257, -256], &[]),
        ];
        let rws = vec![rwit(&ri, &[-3, 3, 0], &[])];
        (st, wits, rws)
    }

    #[test]
    fn open_and_hidden_runs_have_equal_n_vars_for_every_commitment() {
        let mut logs = Vec::new();
        for policy in [0x00u8, 0x01, 0x07] {
            let (st, wits, rws) = layer8(policy);
            let (r, log) = run_full::<E>(&st, &wits, &rws, Cheat::default(), None);
            assert_eq!(r, Ok(()), "policy {policy:#04x}");
            for &(id, hid, len) in &log {
                assert_eq!(hid, hides(id, policy), "{id:?} at {policy:#04x}");
                assert!(len >= NMIN, "{id:?}: {len} < NMIN");
            }
            logs.push(log);
        }
        let shape = |l: &Vec<OpenLog>| l.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>();
        for l in &logs[1..] {
            assert_eq!(shape(l), shape(&logs[0]), "same n_vars on every policy");
        }
        for &(id, _, len) in &logs[0] {
            println!("NVARS {id:?}: {len} (open = weights-only = full private)");
        }
        let ids: Vec<CommitId> = logs[0].iter().map(|x| x.0).collect();
        for want in [
            CommitId::CastStack(0),
            CommitId::Req(0),
            CommitId::Mr,
            CommitId::Y(TYPE_BF16),
        ] {
            assert!(ids.contains(&want), "{want:?} is opened");
        }
    }

    #[test]
    fn h7_derives_the_production_budgets() {
        let rt = range::RT;
        let mk = |kind, q, wm, n| inst_n(kind, 0, q, wm, n);
        let mut req = req_n(0, 18, 12, vec![1; 1 << 12]);
        req.p.qb = REQ_QB;
        req.p.dmb = REQ_DMB;
        let st = LayerStmt {
            layer: 0,
            rt,
            policy: 0x07,
            casts: vec![
                mk(cast_kind::N1_WIDE, fp8q(22, 1), WMODE_COMMITTED, 23),
                mk(cast_kind::Q_ROPED, fp8q(22, 1), WMODE_VIRTUAL, 18),
                mk(cast_kind::NORMED, fp8q(22, 0), WMODE_COMMITTED, 23),
                mk(cast_kind::X3, bf16q(22), WMODE_VIRTUAL, 23),
            ],
            reqs: vec![req],
            exp: None,
            c2p: false,
            version: zkml_verifier::fasr_next::STMT_V2,
        };
        let bs = st.slot_budgets(2, 2);
        let need = |id: CommitId, slot: usize| {
            let b = bs.iter().find(|b| b.id == id && b.slot == slot).unwrap();
            (b.n_s, b.m_s, b.d_s, b.need(2))
        };
        // Spec 1.4 H-7 production table (arm B, k = 2, reps = 2), with the
        // DS degree charged per round.
        assert_eq!(
            need(CommitId::CastStack(0), 0),
            (23, 13, 1, 164),
            "n1_wide w"
        );
        assert_eq!(
            need(CommitId::CastStack(1), 0),
            (18, 9, 1, 126),
            "q_roped limb"
        );
        assert_eq!(
            need(CommitId::CastStack(2), 0),
            (23, 9, 1, 110),
            "normed w, 2 legs"
        );
        assert_eq!(need(CommitId::Code(18), 0), (18, 5, 0, 10), "C_18 code");
        assert_eq!(need(CommitId::Req(0), 1), (18, 13, 1, 134), "requant m_lo");
        assert_eq!(need(CommitId::Req(0), 0), (18, 9, 1, 126), "requant sigma");
        assert_eq!(need(CommitId::Y(TYPE_FP8), 0), (8, 6, 1, 44), "fp8 Y slot");
        assert_eq!(
            need(CommitId::Y(TYPE_BF16), 0),
            (16, 6, 1, 76),
            "bf16 Y slot"
        );
        assert_eq!(need(CommitId::Mr, 0), (25, 5, 0, 10), "M_R");
        // The k = 3 column (same m_s).
        let need3 = |id: CommitId, slot: usize| {
            bs.iter()
                .find(|b| b.id == id && b.slot == slot)
                .unwrap()
                .need(3)
        };
        assert_eq!(need3(CommitId::CastStack(0), 0), 246, "n1_wide w, k = 3");
        assert_eq!(need3(CommitId::CastStack(1), 0), 189, "q_roped, k = 3");
        assert_eq!(need3(CommitId::Code(18), 0), 15, "C_18, k = 3");
        assert_eq!(need3(CommitId::Req(0), 1), 201, "m_lo, k = 3");
        assert_eq!(need3(CommitId::Y(TYPE_FP8), 0), 66, "fp8 Y, k = 3");
        assert_eq!(need3(CommitId::Y(TYPE_BF16), 0), 114, "bf16 Y, k = 3");
        assert!(bs.iter().all(|b| b.ok(2)), "every production slot passes");
        assert!(st.slot_budgets(3, 1).iter().all(|b| b.ok(3)), "GF(p^3)");
        // The fp8 Y slot is the tightest: m_s < 112 at D_s = 1.
        let y = SlotBudget {
            m_s: 111,
            ..*bs.iter().find(|b| b.id == CommitId::Y(TYPE_FP8)).unwrap()
        };
        assert!(y.ok(2) && !SlotBudget { m_s: 112, ..y }.ok(2));
    }

    #[test]
    fn h7_refuses_a_small_hidden_slot_per_commitment_class() {
        let a = sat22();
        let ri = req4();
        let st0 = layer_r(vec![a.clone()], vec![ri.clone()], 0);
        let w = vec![wit(&a, &[5], &[])];
        let rws = vec![rwit(&ri, &req4_z(), &[])];
        assert_eq!(
            run_full::<E>(&st0, &w, &rws, Cheat::default(), None).0,
            Ok(())
        );
        // At n = 4 every slot has 2^4 = 16 < k (m_s + n_s sum d_i), although
        // each commitment has n_vars = 20 after H-2b.
        let r = forgery_r(
            "hidden run at n = 4 (H-7 per slot)",
            &layer_r(vec![a.clone()], vec![ri.clone()], 0x07),
            &w,
            &rws,
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::HidingBudget)));
        // Weights-only: casts at n = 8 hide and pass; the n = 4 requant is
        // open, so its budget does not apply.
        let a8 = inst_n(cast_kind::N1_WIDE, 0, fp8q(22, 1), WMODE_COMMITTED, 8);
        let w8 = vec![wit(&a8, &[5], &[])];
        let st1 = layer_r(vec![a8.clone()], vec![ri.clone()], 0x01);
        assert_eq!(
            run_full::<E>(&st1, &w8, &rws, Cheat::default(), None).0,
            Ok(())
        );
        let st7 = layer_r(vec![a8], vec![ri], 0x07);
        let r = forgery_r(
            "full private with an n = 4 requant",
            &st7,
            &w8,
            &rws,
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::HidingBudget)));
    }

    #[test]
    fn a_statement_off_the_v3_site_rules_is_refused() {
        let b = nonsat22();
        let st = layer(vec![b.clone()]);
        let w = [wit(&b, &[1, 2], &[])];
        // mlp.h made saturable: T-5 no longer certifies |w| <= T there.
        let t = tb2!(one => |_, _, s| s.casts[0].p.q.saturable = 1);
        let r = forgery_t2("saturable flag at mlp.h", &st, &w, &[], &t);
        assert_eq!(r, Err(Some(Site::Statement)));
    }

    /// `Phase1::scrub` zeroes every private column and oracle vector, in a release exe too: columns of every group (limbs,
    /// range limbs, atoms, requant legs, B1 limbs, `M_R`, oracle messages and C2' cells) hold planted words, the scrub runs,
    /// and every word reads 0; the read-back counters of the calling thread count every vector and none dirty. A word
    /// planted back into the last vector of each group must read nonzero (the read-back sees every group).
    #[test]
    fn phase1_scrub_zeroes_every_column_of_every_group() {
        let big = (1usize << 20) + 5; // 8 MiB of words: the parallel path of `scrub_vec`
        let col = |n: usize, x: u64| vec![B::from(x); n];
        let build = || {
            let mut o = Oracle::default();
            for i in 0..3usize {
                o.msgs.insert(CommitId::CastStack(i), (col(300 + i, 5), 3));
            }
            o.multi.insert(1, col(big, 8));
            o.multi.insert(2, col(40, 8));
            let limbs: Vec<Vec<Vec<Vec<B>>>> = (0..3).map(|i| (0..2).map(|l| (0..2).map(|k| col(if i == 2 && l == 1 { big } else { 50 + k }, 7)).collect()).collect()).collect();
            let range_limbs = limbs.clone();
            let atoms: Vec<[Vec<B>; 5]> = (0..3).map(|i| std::array::from_fn(|a| col(64 + a + i, 3))).collect();
            let req_legs: Vec<[Vec<B>; requant::N_LEGS]> = (0..2).map(|i| std::array::from_fn(|a| col(33 + a + i, 4))).collect();
            let mut p = Phase1::from_parts(o, Vec::new(), None, None, Vec::new(), vec![9u64; 77], ColSource::Host((limbs, range_limbs)), ColSource::Host(atoms), ColSource::Host(req_legs), None)
                .expect("a host Phase1");
            p.b1_limbs = (0..2).map(|i| std::array::from_fn(|a| col(20 + a + i, 6))).collect();
            p
        };
        let zero = |v: &[B]| v.iter().all(|x| *x == B::from(0u64));
        let all_zero = |p: &Phase1| {
            p.limbs.iter().chain(p.range_limbs.iter()).flatten().flatten().all(|v| zero(v))
                && p.atoms.iter().flatten().all(|v| zero(v))
                && p.req_legs.iter().flatten().all(|v| zero(v))
                && p.b1_limbs.iter().flatten().all(|v| zero(v))
                && p.mr.iter().all(|x| *x == 0)
                && p.oracle.msgs.values().all(|(m, _)| zero(m))
                && p.oracle.multi.values().all(|m| zero(m))
        };
        let mut p = build();
        assert!(!all_zero(&p));
        let (c0, d0) = crate::wipe::readback();
        p.scrub();
        let (c1, d1) = crate::wipe::readback();
        assert!(all_zero(&p), "a column of Phase1 kept a nonzero word");
        // 3 msgs + 2 multi, 2 x (3 x 2 x 2) limbs, 3 x 5 atoms, 2 x N_LEGS legs, 2 x 3 b1 limbs, and M_R
        let want = 5 + 24 + 15 + 2 * requant::N_LEGS + 6 + 1;
        assert_eq!((c1 - c0) as usize, want, "1 read-back per scrubbed vector on the calling thread");
        assert_eq!(d1, d0, "a scrubbed vector read back nonzero");
        // CONTROL: 1 word planted back into the last vector of each group must read nonzero
        for g in 0..6 {
            let mut p = build();
            p.scrub();
            match g {
                0 => p.limbs[2][1][1][0] = B::from(1u64),
                1 => p.range_limbs[2][1][1][0] = B::from(1u64),
                2 => p.atoms[2][4][0] = B::from(1u64),
                3 => p.req_legs[1][requant::N_LEGS - 1][0] = B::from(1u64),
                4 => p.b1_limbs[1][2][0] = B::from(1u64),
                _ => p.oracle.multi.get_mut(&1).expect("a cell vector")[0] = B::from(1u64),
            }
            assert!(!all_zero(&p), "CONTROL group {g}: a planted word must read nonzero");
        }
    }

    pub(super) mod c2p;
    mod c2p_rpcs;
    pub(super) mod composed;
    pub(super) mod coverage;
    pub(super) mod b1v4;
    mod silu;
    mod silu_swap;
    mod v4layer;
    mod phase1_scrub_complete;
    pub(super) mod mlph;
    mod req_honest;
    mod mr_scrub; mod mr_scrub_sa;
    mod v4sites;
    mod r16_entries;
    mod q22_frac_order;
    mod lock5_binding;
    mod i020_logup_order;
    mod i021_binade_cast;
    mod i023_pad_rank;
}
