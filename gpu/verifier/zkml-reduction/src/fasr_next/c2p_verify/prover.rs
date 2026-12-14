//! Test-only C2' v0 prover (honest and malicious), written by the verifier
//! author from `verifier_spec_v0.md`. It makes forgeries, far words and the
//! large honest proofs for the verify timing; it is not a reference.

use super::gf::{self, E, F};
use super::merkle;
use super::verify::{
    base_domain, cell_coords, end_base_domain, end_tail_domain, head_base_domain, head_tail_domain, is_hiding, kill,
    mask_log_m, pad_coeffs_of, schedule, schedule_end, schedule_head, tail_domain, tags::*, Claim, Commitment, LinClaim,
    LinTerm, Params, Rule, Schedule, END_LAYER_FIELD, HEAD_LAYER_FIELD, ORACLE_END_MASK, ORACLE_END_MASK_EXT,
    ORACLE_HEAD_MASK, ORACLE_MASK, ORACLE_OPT_IN, ZK_COORDS,
};
use crate::fasr_next::fs::FsChain;
use crate::fasr_next::field::canon;
use std::cell::Cell;

/// Transcript order around round 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// WHIR: root of `g_1`, then the round-0 queries.
    Whir,
    /// Spec v1.3 10.7 as frozen (RED-1): queries, then the root of `g_1`.
    Listed,
}

/// What the prover does wrong.
#[derive(Clone, Debug, PartialEq)]
pub enum Cheat {
    None,
    /// Prove claim `(x, idx)` with `value + 1`; `g_1` encodes `h + delta`,
    /// `delta` zero at the target points and `delta~(r)` set to fit.
    /// Targets: the real queries (`Listed` order) or guessed leaves `0..t0`.
    /// `adaptive`: each later sum-check round moves `s0` to fit the
    /// verifier's running claim (F-C2P-1 adaptive continuation).
    FalseClaim { x: usize, idx: usize, adaptive: bool },
    /// Commit random columns (a word far from the code); `g_1` interpolates
    /// the opened column values at the targets.
    FarWord,
    /// Claim `(x, idx)` + 1 with honest reduction rounds (no `s0` fit): only
    /// the V2 sum check sees it.
    LooseRounds { x: usize, idx: usize },
    /// Claim `(x, idx)` + 1, rounds fitted, honest row values: only V3 sees it.
    HonestRows { x: usize, idx: usize },
    /// H1: claim `(x, idx)` + 1; T2 carries no mask claim, so after `gamma`
    /// the mask value `v_2` moves to cancel it in the batched sum.
    MaskCancels { x: usize, idx: usize },
    /// Root of X from its cells; all else (claims, rounds, opened columns)
    /// from other cells: the first cell of claim `(x, idx)` + 1.
    OtherData { x: usize, idx: usize },
    /// Claim `(x, idx)` + 1; the root of `g_1` is that of `h`; after the
    /// round-0 queries `g_1` is opened as `h + delta`, `delta` 0 at them.
    LateG1 { x: usize, idx: usize },
    /// Claim `(x, idx)` + 1, honest oracles, tail rounds move `s0`; final
    /// message + c at coefficient 0 to fit; honest final rounds.
    FitFinal { x: usize, idx: usize },
    /// Claim `(x, idx)` + 1, honest oracles, tail rounds move `s0`; honest
    /// final message and final rounds.
    ShiftTail { x: usize, idx: usize },
    /// Hiding: an honest proof with a 1-row mask, shape `(ell_max, 0)`.
    OneRowMask,
    /// `O_end`: linear claim `idx` (T2 order) + 1; `loose`: honest
    /// reduction rounds; `honest_rows`: no row value fitted.
    FalseLin { idx: usize, loose: bool, honest_rows: bool },
    /// Linear claims (with `n_lin`) left out of T2 and absorbed late: after
    /// the `gamma` or the `alpha` draw. Needs a non-empty lin list.
    LateLin { at: LateLinAt },
}

/// Where `Cheat::LateLin` absorbs the linear claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LateLinAt {
    AfterGamma,
    AfterAlpha,
}

thread_local! {
    static LAYER_LIN: Cell<bool> = const { Cell::new(false) };
    static DOMAINS: Cell<Option<Domains>> = const { Cell::new(None) };
}

/// Base and tail tree domains a cheating prover uses instead of the honest
/// ones of its opening.
#[derive(Clone, Copy)]
pub struct Domains {
    pub base: fn(u32) -> u32,
    pub tail: fn(u32) -> u32,
}

/// Restores the domain cheat of this thread on drop.
pub struct DomainsGuard(Option<Domains>);

impl Drop for DomainsGuard {
    fn drop(&mut self) {
        DOMAINS.with(|c| c.set(self.0));
    }
}

/// Cheat: commit and open under the domains `d` until the guard drops.
pub fn domains_cheat(d: Domains) -> DomainsGuard {
    DomainsGuard(DOMAINS.with(|c| c.replace(Some(d))))
}

/// Restores the layer-lin flag of this thread on drop.
pub struct LayerLinGuard(bool);

impl Drop for LayerLinGuard {
    fn drop(&mut self) {
        LAYER_LIN.with(|c| c.set(self.0));
    }
}

/// Flag, default off: a layer opening with linear claims writes `n_lin` and
/// the claims in T2 (the `O_end` form). Off: the layer bytes are unchanged.
pub fn layer_lin_on() -> LayerLinGuard {
    LayerLinGuard(LAYER_LIN.with(|c| c.replace(true)))
}

impl Cheat {
    fn false_claim(&self) -> Option<(usize, usize)> {
        match *self {
            Cheat::FalseClaim { x, idx, .. }
            | Cheat::LooseRounds { x, idx }
            | Cheat::HonestRows { x, idx }
            | Cheat::MaskCancels { x, idx }
            | Cheat::LateG1 { x, idx }
            | Cheat::FitFinal { x, idx }
            | Cheat::ShiftTail { x, idx } => Some((x, idx)),
            _ => None,
        }
    }
}

pub fn splitmix(seed: u64, n: usize) -> Vec<F> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            F::reduce(z ^ (z >> 31))
        })
        .collect()
}

/// Gentleman-Sande DIF: natural order in, `out[q] = sum_i a_i w^(i bitrev(q))`.
pub fn ntt_bitrev(a: &mut [F], w: F) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let mut len = n;
    while len > 1 {
        let half = len >> 1;
        let step = w.pow((n / len) as u64);
        let mut tw = Vec::with_capacity(half);
        let mut t = F::ONE;
        for _ in 0..half {
            tw.push(t);
            t = t * step;
        }
        for blk in a.chunks_exact_mut(len) {
            let (lo, hi) = blk.split_at_mut(half);
            for j in 0..half {
                let u = lo[j];
                let v = hi[j];
                lo[j] = u + v;
                hi[j] = (u - v) * tw[j];
            }
        }
        len = half;
    }
}

/// `R(point(d, q))` for every leaf `q < 2^d`, `R` given by its coefficients.
pub fn encode(coeffs: &[F], d: u32) -> Vec<F> {
    let n = 1usize << d;
    assert!(coeffs.len() <= n);
    let sig = gf::coset_shift(d);
    let mut a = vec![F::ZERO; n];
    let mut s = F::ONE;
    for (i, &c) in coeffs.iter().enumerate() {
        a[i] = c * s;
        s = s * sig;
    }
    ntt_bitrev(&mut a, gf::omega(d));
    a
}

fn encode_ext(coeffs: &[E], d: u32) -> Vec<E> {
    let cols: Vec<Vec<F>> =
        (0..3).map(|c| encode(&coeffs.iter().map(|e| e.0[c]).collect::<Vec<_>>(), d)).collect();
    (0..1usize << d).map(|q| E([cols[0][q], cols[1][q], cols[2][q]])).collect()
}

/// `LE u256 of keyed_hash(seed, "fasr.c2p.pad.v1\0" || layer || oracle ||
/// cell) mod p` (hiding_pads_v1 1.2).
pub fn pad_cell(seed: &[u8; 32], layer: u32, oracle: u32, cell: u64) -> F {
    let mut l = [0u8; 32];
    l[..15].copy_from_slice(b"fasr.c2p.pad.v1");
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&cell.to_le_bytes());
    let h = blake3::keyed_hash(seed, &l);
    let two64 = F::reduce(0xFFFF_FFFF);
    h.as_bytes().chunks_exact(8).rev().fold(F::ZERO, |a, c| a * two64 + F::reduce(u64::from_le_bytes(c.try_into().unwrap())))
}

/// Hiding modes: fill the pad slot of every data row from the seed, append
/// the ZK mask and its 3 claims (points only).
pub fn h1_inputs(ins: &[CommitIn], claim_in: &[Vec<ClaimIn>], seed: &[u8; 32]) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    hiding_inputs(ins, claim_in, seed, mask_log_m(ins[0].mode))
}

/// [`h1_inputs`] with a mask of `2^mask_lm` rows. Mode 3: base cells, cell
/// `c` = label `c`. Mode 7: `E` cells, coordinate `t` of cell `c` = label
/// `3 c + t`, stored at `cells[3 c + t]`.
pub fn hiding_inputs(
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    seed: &[u8; 32],
    mask_lm: u32,
) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    hiding_inputs_id(ins, claim_in, seed, mask_lm, ORACLE_MASK)
}

/// [`hiding_inputs`] with the mask as oracle `mask_id` (7 in `O_end`).
pub fn hiding_inputs_id(
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    seed: &[u8; 32],
    mask_lm: u32,
    mask_id: u32,
) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    let mode = ins[0].mode;
    let mut out = ins.to_vec();
    for c in out.iter_mut() {
        let pad = (1u64 << c.log_n) - (pad_coeffs_of(mode, c.oracle) << c.log_m);
        for i in pad..1u64 << c.log_n {
            assert_eq!(c.cells[i as usize], F::ZERO, "pad slot not zero");
            c.cells[i as usize] = pad_cell(seed, c.layer, c.oracle, i);
        }
    }
    let n = ins.iter().map(|c| c.log_n - c.log_m).max().unwrap() + mask_lm;
    let layer = ins[0].layer;
    let coords = (cell_coords(mode, mask_id) as u64) << n;
    out.push(CommitIn {
        log_n: n,
        log_m: mask_lm,
        layer,
        oracle: mask_id,
        mode,
        cells: (0..coords).map(|i| pad_cell(seed, layer, mask_id, i)).collect(),
    });
    let mut cl = claim_in.to_vec();
    cl.push(ZK_COORDS.iter().map(|&c| ClaimIn { offset: 0, log_size: n, point: vec![c; n as usize] }).collect());
    (out, cl)
}

/// `X^t` in `E`.
fn x_pow(t: usize) -> E {
    let mut e = E::ZERO;
    e.0[t] = F::ONE;
    e
}

/// The base-field rows of a commitment and, per row, `(logical row j,
/// weight)`: row `j` of an `E`-cell commitment is `sum_t X^t` sub-row
/// `3 j + t` (the codeword row order of the mode-7 mask).
fn sub_rows(c: &CommitIn) -> (Vec<Vec<F>>, Vec<(usize, E)>) {
    let m = 1usize << c.log_m;
    let w = cell_coords(c.mode, c.oracle);
    let rows = (0..w * m).map(|s| c.cells.iter().skip(s).step_by(w * m).copied().collect()).collect();
    let wts = (0..w * m).map(|s| (s / w, x_pow(s % w))).collect();
    (rows, wts)
}

/// Claim value from the cells of `c`, base or `E` cells.
pub fn claim_value_of(c: &CommitIn, ci: &ClaimIn) -> E {
    if cell_coords(c.mode, c.oracle) == 1 {
        return claim_value(&c.cells, ci);
    }
    let eq = gf::eq_table(&ci.point);
    let base = ci.offset as usize;
    eq.iter().enumerate().fold(E::ZERO, |a, (x, &wv)| {
        let i = 3 * (base + x);
        a + wv * E([c.cells[i], c.cells[i + 1], c.cells[i + 2]])
    })
}

pub fn salt(seed: &[u8; 32], layer: u32, oracle: u32, leaf: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.c2p.salt.v1");
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&leaf.to_le_bytes());
    *blake3::keyed_hash(seed, &l).as_bytes()
}

/// A committed interleaved word: leaf bodies, salts, all tree levels.
struct Tree {
    bodies: Vec<Vec<u8>>,
    salts: Vec<Option<[u8; 32]>>,
    levels: Vec<Vec<[u8; 32]>>,
}

impl Tree {
    fn new(domain: u32, bodies: Vec<Vec<u8>>, salts: Vec<Option<[u8; 32]>>) -> Tree {
        let leaves: Vec<[u8; 32]> = bodies
            .iter()
            .zip(&salts)
            .map(|(b, s)| merkle::leaf_digest(domain, s.as_ref().map(|x| &x[..]), b))
            .collect();
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            levels.push(prev.chunks_exact(2).map(|p| merkle::node_digest(&p[0], &p[1])).collect());
        }
        Tree { bodies, salts, levels }
    }
    fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }
    fn open(&self, q: u64, out: &mut Vec<u8>) {
        if let Some(s) = self.salts[q as usize] {
            out.extend_from_slice(&s);
        }
        out.extend_from_slice(&self.bodies[q as usize]);
        for b in 0..self.levels.len() - 1 {
            out.extend_from_slice(&self.levels[b][((q >> b) ^ 1) as usize]);
        }
    }
}

fn eb(v: &[E]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_bytes()).collect()
}

fn challenge<C: FsChain>(ch: &mut C, tag: crate::fasr_next::fs::Tag) -> E {
    let c = ch.squeeze_coords(tag, 3);
    let f = |i: usize| F::from_canonical(canon(c[i])).unwrap();
    E([f(0), f(1), f(2)])
}

fn univariate_ext(h: &[E], z: E) -> E {
    h.iter().rev().fold(E::ZERO, |acc, &c| acc * z + c)
}

/// Coefficients of `prod (Y - y)` over distinct `ys`.
fn vanishing(ys: &[F]) -> Vec<F> {
    let mut z = vec![F::ONE];
    for &y in ys {
        let mut n = vec![F::ZERO; z.len() + 1];
        for (i, &c) in z.iter().enumerate() {
            n[i + 1] = n[i + 1] + c;
            n[i] = n[i] - c * y;
        }
        z = n;
    }
    z
}

/// Lagrange interpolation through `(ys[i], vs[i])`, distinct `ys`.
fn interpolate(ys: &[F], vs: &[E]) -> Vec<E> {
    let z = vanishing(ys);
    let mut out = vec![E::ZERO; ys.len()];
    for (i, &yi) in ys.iter().enumerate() {
        // z / (Y - yi) by synthetic division.
        let mut q = vec![F::ZERO; ys.len()];
        let mut carry = F::ZERO;
        for k in (0..ys.len()).rev() {
            carry = z[k + 1] + carry * yi;
            q[k] = carry;
        }
        let den = q.iter().rev().fold(F::ZERO, |a, &c| a * yi + c);
        let s = vs[i].mul_base(den.inv());
        for k in 0..ys.len() {
            out[k] = out[k] + s.mul_base(q[k]);
        }
    }
    out
}

/// One honest commitment's private side. In a hiding mode the caller gives
/// the data commitments only, with zero pad slots.
#[derive(Clone)]
pub struct CommitIn {
    pub log_n: u32,
    pub log_m: u32,
    pub layer: u32,
    pub oracle: u32,
    pub mode: u8,
    pub cells: Vec<F>,
}

/// Slot and point of a claim; the value is computed from the cells.
#[derive(Clone)]
pub struct ClaimIn {
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<E>,
}

pub fn claim_value(cells: &[F], c: &ClaimIn) -> E {
    let eq = gf::eq_table(&c.point);
    let base = c.offset as usize;
    eq.iter().enumerate().fold(E::ZERO, |a, (x, &w)| a + w.mul_base(cells[base + x]))
}

/// The public input and the proof bytes.
pub struct Proved {
    pub cs: Vec<Commitment>,
    pub claims: Vec<Vec<Claim>>,
    pub proof: Vec<u8>,
}

fn sc_eval(a: &[E], b: &[E]) -> [E; 3] {
    let mut s = [E::ZERO; 3];
    for x in 0..a.len() / 2 {
        let (a0, a1) = (a[2 * x], a[2 * x + 1]);
        let (b0, b1) = (b[2 * x], b[2 * x + 1]);
        s[0] = s[0] + a0 * b0;
        s[1] = s[1] + a1 * b1;
        let a2 = a1 + a1 - a0;
        let b2 = b1 + b1 - b0;
        s[2] = s[2] + a2 * b2;
    }
    s
}

fn fold_table(t: &mut Vec<E>, r: E) {
    let half = t.len() / 2;
    for x in 0..half {
        t[x] = t[2 * x] + r * (t[2 * x + 1] - t[2 * x]);
    }
    t.truncate(half);
}

/// `W[x] += c * y^x` over the cube of `W`.
fn add_pow(w: &mut [E], c: E, y: E) {
    let mut p = c;
    for v in w.iter_mut() {
        *v = *v + p;
        p = p * y;
    }
}

fn add_pow_base(w: &mut [E], c: E, y: F) {
    let mut p = c;
    for v in w.iter_mut() {
        *v = *v + p;
        p = p.mul_base(y);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove<C: FsChain>(
    ch: &mut C,
    p: &Params,
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    seed: &[u8; 32],
    order: Order,
    cheat: Cheat,
) -> Proved {
    let pre = prove_prefix(ch, p, ins, claim_in, &[], seed, &cheat);
    let tail = prove_tail(ch, p, &pre.s, &pre.word(), seed, order, &cheat, &pre.tail_cfg());
    let mut proof = pre.wire.clone();
    proof.extend_from_slice(&tail);
    Proved { cs: pre.cs, claims: pre.caller, proof }
}

/// 1 linear-claim term: commitment index, slot and point, coefficient.
#[derive(Clone)]
pub struct LinTermIn {
    pub x: usize,
    pub slot: ClaimIn,
    pub coef: E,
}

/// A layer opening with linear claims (flag `layer_lin_on`): same wire as
/// `prove_end` but on a layer field. Test support.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_lin<C: FsChain>(
    ch: &mut C,
    p: &Params,
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    lin: &[Vec<LinTermIn>],
    seed: &[u8; 32],
    order: Order,
    cheat: Cheat,
) -> ProvedEnd {
    assert!(ins[0].layer != END_LAYER_FIELD, "prove_layer_lin is for a layer opening");
    prove_end(ch, p, ins, claim_in, lin, seed, order, cheat)
}

/// The public input and proof bytes of `O_end`.
pub struct ProvedEnd {
    pub cs: Vec<Commitment>,
    pub claims: Vec<Vec<Claim>>,
    pub lin: Vec<LinClaim>,
    pub proof: Vec<u8>,
}

/// `O_end` (v1.4 11.4, 11.6 (b)): data commitments 5, 6 (layer field
/// `0x00010000`), mask 7 in mode 7; single and linear claims.
#[allow(clippy::too_many_arguments)]
pub fn prove_end<C: FsChain>(
    ch: &mut C,
    p: &Params,
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    lin: &[Vec<LinTermIn>],
    seed: &[u8; 32],
    order: Order,
    cheat: Cheat,
) -> ProvedEnd {
    let pre = prove_prefix(ch, p, ins, claim_in, lin, seed, &cheat);
    let tail = prove_tail(ch, p, &pre.s, &pre.word(), seed, order, &cheat, &pre.tail_cfg());
    let mut proof = pre.wire.clone();
    proof.extend_from_slice(&tail);
    ProvedEnd { cs: pre.cs, claims: pre.caller, lin: pre.lin, proof }
}

/// What T1-T6 leave for T7-T11 or a group end.
pub struct Pre {
    pub s: Schedule,
    pub cs: Vec<Commitment>,
    pub caller: Vec<Vec<Claim>>,
    pub lin: Vec<LinClaim>,
    trees: Vec<Tree>,
    stretch: Vec<u32>,
    wts: Vec<Vec<(usize, E)>>,
    m: Vec<usize>,
    pub r: Vec<E>,
    pub alpha: E,
    /// `h = sum_k alpha^k c'_k` on `ell_max` variables.
    pub h: Vec<E>,
    /// The claim `h~(r)` as the row values give it (false under a cheat).
    pub v: E,
    apow: Vec<E>,
    /// Wire items 0-2.
    pub wire: Vec<u8>,
    end: bool,
    salted: bool,
    layer: u32,
}

impl Pre {
    /// `h^(y_q)` from the committed columns (what the verifier reads).
    pub fn col_val(&self, q: u64) -> E {
        let mut v = E::ZERO;
        let mut kk = 0;
        for x in 0..self.cs.len() {
            let b = &self.trees[x].bodies[(q >> self.stretch[x]) as usize];
            let mut row = vec![E::ZERO; self.m[x]];
            for (s, &(j, wt)) in self.wts[x].iter().enumerate() {
                let val = F::reduce(u64::from_le_bytes(b[8 * s..8 * s + 8].try_into().unwrap()));
                row[j] = row[j] + wt.mul_base(val);
            }
            for rj in row {
                v = v + self.apow[kk] * rj;
                kk += 1;
            }
        }
        v
    }
    /// Base openings at the round-0 indices `q0`, per commitment.
    pub fn open_base(&self, q0: &[u64], out: &mut Vec<u8>) {
        for x in 0..self.cs.len() {
            let mut us: Vec<u64> = q0.iter().map(|q| q >> self.stretch[x]).collect();
            us.sort_unstable();
            us.dedup();
            for q in us {
                self.trees[x].open(q, out);
            }
        }
    }
    fn word(&self) -> Word<'_> {
        Word {
            h: self.h.clone(),
            r: self.r.clone(),
            claim: self.v,
            col: Box::new(|q| self.col_val(q)),
            open: Box::new(|q0, out| self.open_base(q0, out)),
        }
    }
    fn tail_cfg(&self) -> TailCfg {
        TailCfg { end: self.end, salted: self.salted, salt_layer: self.layer }
    }
}

/// The word that T7-T11 open, the claim `h~(r) = claim`, and how to read and
/// open its base columns.
pub struct Word<'a> {
    pub h: Vec<E>,
    pub r: Vec<E>,
    pub claim: E,
    pub col: Box<dyn Fn(u64) -> E + 'a>,
    pub open: Box<dyn Fn(&[u64], &mut Vec<u8>) + 'a>,
}

/// Tail labels: `O_end` domains or the layer's, salts of layer `salt_layer`.
pub struct TailCfg {
    pub end: bool,
    pub salted: bool,
    pub salt_layer: u32,
}

/// T2 bytes of 1 claim list (10.7 encoding).
fn t2_list(out: &mut Vec<u8>, l: &[Claim]) {
    out.extend_from_slice(&(l.len() as u32).to_le_bytes());
    for c in l {
        out.extend_from_slice(&c.offset.to_le_bytes());
        out.extend_from_slice(&c.log_size.to_le_bytes());
        out.extend_from_slice(&eb(&c.point));
        out.extend_from_slice(&c.value.to_bytes());
    }
}

/// A linear claim's T2 bytes, written here apart from the verifier's code.
fn lin_bytes(c: &LinClaim) -> Vec<u8> {
    let mut ts: Vec<Vec<u8>> = c
        .terms
        .iter()
        .map(|t| {
            let mut b = Vec::new();
            b.extend_from_slice(&t.oracle.to_le_bytes());
            b.extend_from_slice(&t.offset.to_le_bytes());
            b.extend_from_slice(&t.log_size.to_le_bytes());
            b.extend_from_slice(&eb(&t.point));
            b.extend_from_slice(&t.coef.to_bytes());
            b
        })
        .collect();
    ts.sort();
    let mut out = (ts.len() as u32).to_le_bytes().to_vec();
    for t in ts {
        out.extend_from_slice(&t);
    }
    out.extend_from_slice(&c.value.to_bytes());
    out
}

/// Commit, then T1-T6. `lin` (with `O_end` inputs only): linear claims.
#[allow(clippy::too_many_arguments)]
pub fn prove_prefix<C: FsChain>(
    ch: &mut C,
    p: &Params,
    ins: &[CommitIn],
    claim_in: &[Vec<ClaimIn>],
    lin_in: &[Vec<LinTermIn>],
    seed: &[u8; 32],
    cheat: &Cheat,
) -> Pre {
    let cheat = cheat.clone();
    let end = ins[0].layer == END_LAYER_FIELD;
    let head = ins[0].layer == HEAD_LAYER_FIELD;
    let lin_wire = end || head || (!lin_in.is_empty() && LAYER_LIN.with(Cell::get));
    let late_lin = if let Cheat::LateLin { at } = cheat { Some(at) } else { None };
    assert!(late_lin.is_none() || (lin_wire && !lin_in.is_empty()), "LateLin needs linear claims on the wire");
    let mask_id = if end && ins.iter().any(|c| c.oracle >= ORACLE_OPT_IN) {
        ORACLE_END_MASK_EXT
    } else if end {
        ORACLE_END_MASK
    } else if head {
        ORACLE_HEAD_MASK
    } else {
        ORACLE_MASK
    };
    let h1 = is_hiding(ins[0].mode);
    let owned;
    let (ins, claim_in): (&[CommitIn], &[Vec<ClaimIn>]) = if h1 {
        let lm = if cheat == Cheat::OneRowMask { 0 } else { mask_log_m(ins[0].mode) };
        owned = hiding_inputs_id(ins, claim_in, seed, lm, mask_id);
        (&owned.0, &owned.1)
    } else {
        (ins, claim_in)
    };
    let committed = ins;
    let other;
    let ins: &[CommitIn] = if let Cheat::OtherData { x, idx } = cheat {
        let mut o = ins.to_vec();
        let at = claim_in[x][idx].offset as usize;
        o[x].cells[at] = o[x].cells[at] + F::ONE;
        other = o;
        &other
    } else {
        ins
    };
    let k = ins.len();
    let m: Vec<usize> = ins.iter().map(|c| 1usize << c.log_m).collect();
    let (rows, wts): (Vec<Vec<Vec<F>>>, Vec<Vec<(usize, E)>>) = ins.iter().map(sub_rows).unzip();
    let layer = ins[0].layer;
    let base_dom = |o: u32| match DOMAINS.with(Cell::get) {
        Some(d) => (d.base)(o),
        None if end => end_base_domain(o),
        None if head => head_base_domain(o),
        None => base_domain(o),
    };

    // Commit the base trees.
    let base_tree = |x: usize, c: &CommitIn, rows_x: &[Vec<F>]| -> Tree {
        let ell = c.log_n - c.log_m;
        let d = ell + p.rate0;
        let n = 1usize << d;
        let code: Vec<Vec<F>> = if cheat == Cheat::FarWord && x == 0 {
            (0..rows_x.len()).map(|j| splitmix(0xFA2 + j as u64, n)).collect()
        } else {
            rows_x.iter().map(|r| encode(r, d)).collect()
        };
        let bodies: Vec<Vec<u8>> = (0..n)
            .map(|q| code.iter().flat_map(|col| col[q].to_u64().to_le_bytes()).collect())
            .collect();
        let salts = (0..n as u64).map(|q| (c.mode & 1 == 1).then(|| salt(seed, layer, c.oracle, q))).collect();
        Tree::new(base_dom(c.oracle), bodies, salts)
    };
    let mut cs = Vec::with_capacity(k);
    let mut trees = Vec::with_capacity(k);
    for (x, c) in ins.iter().enumerate() {
        let t = base_tree(x, c, &rows[x]);
        let root = match cheat {
            Cheat::OtherData { x: ox, .. } if ox == x => base_tree(x, &committed[x], &sub_rows(&committed[x]).0).root(),
            _ => t.root(),
        };
        cs.push(Commitment {
            root,
            log_n: c.log_n,
            log_m: c.log_m,
            layer: c.layer,
            oracle: c.oracle,
            mode: c.mode,
        });
        trees.push(t);
    }
    let mut claims: Vec<Vec<Claim>> = claim_in
        .iter()
        .zip(ins)
        .map(|(l, c)| {
            l.iter()
                .map(|ci| Claim {
                    offset: ci.offset,
                    log_size: ci.log_size,
                    point: ci.point.clone(),
                    value: claim_value_of(c, ci),
                })
                .collect()
        })
        .collect();
    let lin_claims: Vec<LinClaim> = lin_in
        .iter()
        .map(|ts| LinClaim {
            terms: ts
                .iter()
                .map(|t| LinTerm {
                    oracle: ins[t.x].oracle,
                    offset: t.slot.offset,
                    log_size: t.slot.log_size,
                    point: t.slot.point.clone(),
                    coef: t.coef,
                })
                .collect(),
            value: ts.iter().fold(E::ZERO, |a, t| a + t.coef * claim_value_of(&ins[t.x], &t.slot)),
        })
        .collect();
    let mut zk_vals: Vec<E> = if h1 { claims[k - 1].iter().map(|c| c.value).collect() } else { Vec::new() };
    let mut false_claim = None;
    if let Some((x, idx)) = cheat.false_claim() {
        claims[x][idx].value = claims[x][idx].value + E::ONE;
        false_claim = Some(claims[x][idx].clone());
        if h1 && x == k - 1 {
            // A false mask value travels in wire item 0 (k order).
            zk_vals[idx] = claims[x][idx].value;
        }
    }
    let mut caller = claims.clone();
    if h1 {
        caller[k - 1].clear();
    }
    // Sizes only: the claim rules are the verifier's to apply.
    let one = Claim { offset: 0, log_size: 0, point: Vec::new(), value: E::ZERO };
    let probe: Vec<Vec<Claim>> =
        cs.iter().map(|c| if h1 && c.oracle == mask_id { Vec::new() } else { vec![one.clone()] }).collect();
    let s = {
        let _a = kill::off_rule(Rule::Scope);
        let _b = kill::off_rule(Rule::MaskShape);
        let _c = kill::off_rule(Rule::SecretClear);
        if end {
            schedule_end(p, &cs, &probe, &[])
        } else if head {
            schedule_head(p, &cs, &probe, &[])
        } else {
            schedule(p, &cs, &probe)
        }
        .expect("valid shapes")
    };
    let mut claims = super::verify::canonical(&claims);
    // Linear claims in T2 order: sorted by their bytes.
    let mut lin_order: Vec<usize> = (0..lin_claims.len()).collect();
    lin_order.sort_by_cached_key(|&i| lin_bytes(&lin_claims[i]));
    let mut lin_claims = lin_claims;
    if let Cheat::FalseLin { idx, .. } = cheat {
        let li = lin_order[idx];
        lin_claims[li].value = lin_claims[li].value + E::ONE;
    }
    let mask_cancels = matches!(cheat, Cheat::MaskCancels { .. });
    let stretch: Vec<u32> = s.ell.iter().map(|&e| s.ell_max - e).collect();
    let ell_max = s.ell_max as usize;
    let nmax = 1usize << ell_max;

    // T1-T3.
    let mut open = Vec::new();
    for v in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood, k as u32] {
        open.extend_from_slice(&v.to_le_bytes());
    }
    for c in &cs {
        open.extend_from_slice(&c.root);
        for v in [c.log_n, c.log_m, c.layer, c.oracle] {
            open.extend_from_slice(&v.to_le_bytes());
        }
        open.push(c.mode);
    }
    ch.absorb(OPEN, &open);
    let mut cl = Vec::new();
    let data_x: Vec<usize> = (0..k).filter(|&x| !(h1 && x == k - 1)).collect();
    for &x in &data_x {
        t2_list(&mut cl, &claims[x]);
    }
    let mut lin_wire_bytes = Vec::new();
    if lin_wire {
        lin_wire_bytes.extend_from_slice(&(lin_claims.len() as u32).to_le_bytes());
        for &i in &lin_order {
            lin_wire_bytes.extend_from_slice(&lin_bytes(&lin_claims[i]));
        }
    }
    if late_lin.is_none() {
        cl.extend_from_slice(&lin_wire_bytes);
    }
    if h1 {
        t2_list(&mut cl, if mask_cancels { &[] } else { &claims[k - 1] });
    }
    ch.absorb(CLAIMS, &cl);
    let gamma = challenge(ch, GAMMA);
    if late_lin == Some(LateLinAt::AfterGamma) {
        ch.absorb(CLAIMS, &lin_wire_bytes);
    }
    // Batch order (T2): data claims, linear claims, mask claims.
    let mut order_list: Vec<(usize, usize)> = Vec::new();
    for &x in &data_x {
        for i in 0..claims[x].len() {
            order_list.push((x, i));
        }
    }
    let n_data: usize = order_list.len();
    if mask_cancels {
        // Batched exponents in T2 order; v_2 (X + X^2) is the mask's last.
        let fc = false_claim.as_ref().unwrap();
        let e_false = order_list.iter().position(|&(x, i)| claims[x][i] == *fc).unwrap() as u64;
        let e_m = (n_data + lin_claims.len() + 2) as u64;
        assert_eq!(claims[k - 1][2].point[0], ZK_COORDS[2]);
        let d = gamma.pow(e_false) * gamma.pow(e_m).inv();
        claims[k - 1][2].value = claims[k - 1][2].value - d;
        zk_vals[2] = zk_vals[2] - d;
    }

    // Reduction tables per weighted slot: G (row mix, low bits), H (high bits).
    let gpow = |i: usize| gamma.pow(i as u64);
    let slot_pair = |x: usize, offset: u64, log_size: u32, point: &[E], w: E| -> (Vec<E>, Vec<E>) {
        let c = &ins[x];
        let lm = c.log_m as usize;
        let ell = (c.log_n - c.log_m) as usize;
        let sx = stretch[x] as usize;
        let a = |v: usize| -> E {
            if v < log_size as usize {
                point[v]
            } else {
                E::from_base(F::reduce((offset >> v) & 1))
            }
        };
        let lo = gf::eq_table(&(0..lm).map(a).collect::<Vec<_>>());
        let hi = gf::eq_table(&(lm..c.log_n as usize).map(a).collect::<Vec<_>>());
        let coef: Vec<E> = wts[x].iter().map(|&(j, wt)| lo[j] * wt).collect();
        let mut g = vec![E::ZERO; nmax];
        let mut h = vec![E::ZERO; nmax];
        for i in 0..1usize << ell {
            let mut v = E::ZERO;
            for (sr, &cf) in rows[x].iter().zip(&coef) {
                v = v + cf.mul_base(sr[i]);
            }
            g[i << sx] = w * v;
            for t in 0..1usize << sx {
                h[(i << sx) | t] = hi[i];
            }
        }
        (g, h)
    };
    let mut pairs: Vec<(Vec<E>, Vec<E>)> = Vec::new();
    let mut values: Vec<E> = Vec::new();
    for &(x, i) in &order_list {
        let c = &claims[x][i];
        pairs.push(slot_pair(x, c.offset, c.log_size, &c.point, gpow(values.len())));
        values.push(c.value);
    }
    for &li in &lin_order {
        let lc = &lin_claims[li];
        for (t, ti) in lc.terms.iter().zip(&lin_in[li]) {
            pairs.push(slot_pair(ti.x, t.offset, t.log_size, &t.point, t.coef * gpow(values.len())));
        }
        values.push(lc.value);
    }
    if h1 {
        for c in &claims[k - 1] {
            pairs.push(slot_pair(k - 1, c.offset, c.log_size, &c.point, gpow(values.len())));
            values.push(c.value);
        }
    }
    let mut red = Vec::with_capacity(ell_max);
    let mut r = Vec::with_capacity(ell_max);
    // A lying prover keeps s0 + s1 = sigma by moving s0.
    let mut sigma = E::ZERO;
    for (i, v) in values.iter().enumerate() {
        sigma = sigma + gpow(i) * *v;
    }
    for _ in 0..ell_max {
        let mut sr = [E::ZERO; 3];
        for (g, h) in &pairs {
            let e = sc_eval(g, h);
            for t in 0..3 {
                sr[t] = sr[t] + e[t];
            }
        }
        if !matches!(cheat, Cheat::LooseRounds { .. } | Cheat::FalseLin { loose: true, .. }) {
            sr[0] = sigma - sr[1];
        }
        ch.absorb(RED_ROUND, &eb(&sr));
        let rb = challenge(ch, RED_CH);
        sigma = gf::interp2(&sr, rb);
        for (g, h) in pairs.iter_mut() {
            fold_table(g, rb);
            fold_table(h, rb);
        }
        red.push(sr);
        r.push(rb);
    }

    // Row values u_(X,j) = row~(r^X); a false claim moves 1 row value.
    let kappa: Vec<E> = (0..k)
        .map(|x| r[..stretch[x] as usize].iter().fold(E::ONE, |a, &rb| a * (E::ONE - rb)))
        .collect();
    let mut u: Vec<E> = Vec::new();
    for x in 0..k {
        let rx = &r[stretch[x] as usize..];
        let mut ux = vec![E::ZERO; m[x]];
        for (sr, &(j, wt)) in rows[x].iter().zip(&wts[x]) {
            let t: Vec<E> = sr.iter().map(|&v| E::from_base(v)).collect();
            ux[j] = ux[j] + wt * gf::mle(&t, rx).unwrap();
        }
        u.extend(ux);
    }
    let honest = pairs.iter().fold(E::ZERO, |a, (g, h)| a + g[0] * h[0]);
    let disc = sigma - honest;
    if disc != E::ZERO && !matches!(cheat, Cheat::HonestRows { .. } | Cheat::FalseLin { honest_rows: true, .. }) {
        // w_(0,0) as the verifier computes it: the slots on commitment 0.
        let c = &ins[0];
        let lm = c.log_m as usize;
        let rx = &r[stretch[0] as usize..];
        let mut w00 = E::ZERO;
        let mut add = |offset: u64, log_size: u32, point: &[E], wgt: E| {
            let a = |v: usize| -> E {
                if v < log_size as usize {
                    point[v]
                } else {
                    E::from_base(F::reduce((offset >> v) & 1))
                }
            };
            let mut t = wgt;
            for v in 0..c.log_n as usize {
                let xv = if v < lm { E::ZERO } else { rx[v - lm] };
                t = t * gf::eq1(a(v), xv);
            }
            w00 = w00 + t;
        };
        let mut i = 0;
        for &(x, ci) in &order_list {
            if x == 0 {
                let c = &claims[x][ci];
                add(c.offset, c.log_size, &c.point, gpow(i));
            }
            i += 1;
        }
        for &li in &lin_order {
            for (t, ti) in lin_claims[li].terms.iter().zip(&lin_in[li]) {
                if ti.x == 0 {
                    add(t.offset, t.log_size, &t.point, t.coef * gpow(i));
                }
            }
            i += 1;
        }
        u[0] = u[0] + disc * (kappa[0] * w00).inv();
    }
    let row_raw = eb(&u);
    ch.absorb(ROW_VALS, &row_raw);
    let alpha = challenge(ch, ALPHA);
    if late_lin == Some(LateLinAt::AfterAlpha) {
        ch.absorb(CLAIMS, &lin_wire_bytes);
    }

    // h = sum_k alpha^k c'_k on ell_max variables.
    let mut h = vec![E::ZERO; nmax];
    let mut apow = Vec::new();
    let mut a = E::ONE;
    for x in 0..k {
        let sx = stretch[x] as usize;
        for j in 0..m[x] {
            for (sr, &(jj, wt)) in rows[x].iter().zip(&wts[x]) {
                if jj != j {
                    continue;
                }
                let aw = a * wt;
                for (i, &v) in sr.iter().enumerate() {
                    h[i << sx] = h[i << sx] + aw.mul_base(v);
                }
            }
            apow.push(a);
            a = a * alpha;
        }
    }
    let mut sigma_alpha = E::ZERO;
    let mut kk = 0;
    for x in 0..k {
        for _ in 0..m[x] {
            sigma_alpha = sigma_alpha + apow[kk] * kappa[x] * u[kk];
            kk += 1;
        }
    }
    // Wire items 0-2; modes 3, 7: item 0 = v_0, v_1, v_2 in k order.
    let mut wire = eb(&zk_vals);
    for sr in &red {
        wire.extend_from_slice(&eb(sr));
    }
    wire.extend_from_slice(&row_raw);
    let lin_t2 = lin_order.iter().map(|&i| lin_claims[i].clone()).collect();
    Pre {
        s,
        cs,
        caller,
        lin: lin_t2,
        trees,
        stretch,
        wts,
        m,
        r,
        alpha,
        h,
        v: sigma_alpha,
        apow,
        wire,
        end,
        salted: ins[0].mode & 1 == 1,
        layer,
    }
}

/// T7-T11 on `w` (10.7); returns wire items 3-8.
#[allow(clippy::too_many_arguments)]
pub fn prove_tail<C: FsChain>(
    ch: &mut C,
    p: &Params,
    s: &Schedule,
    wd: &Word,
    seed: &[u8; 32],
    order: Order,
    cheat: &Cheat,
    cfg: &TailCfg,
) -> Vec<u8> {
    let cheat = cheat.clone();
    let h = &wd.h;
    let r = &wd.r;
    let sigma_alpha = wd.claim;
    let col_val = |q: u64| (wd.col)(q);
    let big_m = s.tails.len();
    let fold = p.fold as usize;
    let nmax = 1usize << s.ell_max;
    let tail_dom = |i: u32| match DOMAINS.with(Cell::get) {
        Some(d) => (d.tail)(i),
        None if cfg.end => end_tail_domain(i),
        None if cfg.salt_layer == HEAD_LAYER_FIELD => head_tail_domain(i),
        None => tail_domain(i),
    };

    // h' = h + delta: delta(y) = F0(q) - h^(y) at targets; delta~(r) fits.
    let make_h1 = |targets: &[u64]| -> Vec<E> {
        if !matches!(cheat, Cheat::FalseClaim { .. } | Cheat::FarWord | Cheat::LateG1 { .. }) {
            return h.clone();
        }
        let mut qs: Vec<u64> = targets.to_vec();
        qs.sort_unstable();
        qs.dedup();
        let ys: Vec<F> = qs.iter().map(|&q| gf::point(s.base_log, q)).collect();
        let vs: Vec<E> = qs.iter().zip(&ys).map(|(&q, &y)| col_val(q) - gf::univariate_at(h, y)).collect();
        assert!(ys.len() < nmax, "too many targets to interpolate");
        let mut delta = interpolate(&ys, &vs);
        delta.resize(nmax, E::ZERO);
        let mut z: Vec<E> = vanishing(&ys).into_iter().map(E::from_base).collect();
        z.resize(nmax, E::ZERO);
        let want = sigma_alpha - gf::mle(h, r).unwrap() - gf::mle(&delta, r).unwrap();
        let c0 = want * gf::mle(&z, r).unwrap().inv();
        h.iter().zip(&delta).zip(&z).map(|((&a, &d), &zz)| a + d + c0 * zz).collect()
    };

    let tail_tree = |i: usize, hi: &[E]| -> (Tree, usize) {
        let (msg, leaf_log) = s.tails[i - 1];
        let width = 1usize << fold;
        let sub = 1usize << (msg as usize - fold);
        let cols: Vec<Vec<E>> = (0..width)
            .map(|t| encode_ext(&(0..sub).map(|ii| hi[t + width * ii]).collect::<Vec<_>>(), leaf_log))
            .collect();
        let n = 1usize << leaf_log;
        let bodies = (0..n).map(|q| cols.iter().flat_map(|c| c[q].to_bytes()).collect()).collect();
        let salts =
            (0..n as u64).map(|q| cfg.salted.then(|| salt(seed, cfg.salt_layer, 0x100 + i as u32, q))).collect();
        (Tree::new(tail_dom(i as u32), bodies, salts), leaf_log as usize)
    };

    let ood = p.ood as usize;
    let mut ood_raw: Vec<u8> = Vec::new();
    let mut tail_roots: Vec<u8> = Vec::new();
    let mut tails: Vec<Tree> = Vec::new();
    let mut cur: Vec<E>;
    let q0: Vec<u64>;
    let mut ood_terms: Vec<(E, E)> = Vec::new();
    let mut absorb_root_ood = |ch: &mut C, t: &Tree, hm: &[E], tail_roots: &mut Vec<u8>| {
        ch.absorb(ROOT, &t.root());
        tail_roots.extend_from_slice(&t.root());
        let zs: Vec<E> = (0..ood).map(|_| challenge(ch, OOD)).collect();
        let ans: Vec<E> = zs.iter().map(|&z| univariate_ext(hm, z)).collect();
        if ood > 0 {
            ch.absorb(OOD_ANS, &eb(&ans));
            ood_raw.extend_from_slice(&eb(&ans));
        }
        zs.into_iter().zip(ans).collect::<Vec<_>>()
    };
    let draw_q0 = |ch: &mut C| -> Vec<u64> { (0..s.t0).map(|_| ch.index(QUERY, 1u64 << s.base_log)).collect() };
    if big_m == 0 {
        let no_tail = matches!(
            cheat,
            Cheat::None
                | Cheat::LooseRounds { .. }
                | Cheat::HonestRows { .. }
                | Cheat::OtherData { .. }
                | Cheat::FitFinal { .. }
                | Cheat::ShiftTail { .. }
                | Cheat::MaskCancels { .. }
                | Cheat::OneRowMask
                | Cheat::FalseLin { .. }
                | Cheat::LateLin { .. }
                | Cheat::FalseClaim { adaptive: true, .. }
        );
        assert!(no_tail, "{cheat:?} needs a tail");
        cur = h.clone();
        if matches!(cheat, Cheat::FitFinal { .. }) {
            let w0 = gf::eq_table(r);
            let have = cur.iter().zip(&w0).fold(E::ZERO, |a, (&c, &wv)| a + c * wv);
            cur[0] = cur[0] + (sigma_alpha - have) * w0[0].inv();
        }
        ch.absorb(FINAL, &eb(&cur));
        q0 = draw_q0(ch);
    } else {
        match order {
            Order::Whir if matches!(cheat, Cheat::LateG1 { .. }) => {
                cur = h.clone();
                let (t, _) = tail_tree(1, &cur);
                ood_terms = absorb_root_ood(ch, &t, &cur, &mut tail_roots);
                q0 = draw_q0(ch);
                cur = make_h1(&q0);
                tails.push(tail_tree(1, &cur).0);
            }
            Order::Whir => {
                let guess: Vec<u64> = (0..s.t0 as u64).collect();
                cur = make_h1(&guess);
                let (t, _) = tail_tree(1, &cur);
                ood_terms = absorb_root_ood(ch, &t, &cur, &mut tail_roots);
                tails.push(t);
                q0 = draw_q0(ch);
            }
            Order::Listed => {
                q0 = draw_q0(ch);
                cur = make_h1(&q0);
                let (t, _) = tail_tree(1, &cur);
                ood_terms = absorb_root_ood(ch, &t, &cur, &mut tail_roots);
                tails.push(t);
            }
        }
    }

    // Weights: eq(r, .) plus the shift terms. `sv`: the verifier's claim.
    let adaptive = matches!(cheat, Cheat::FalseClaim { adaptive: true, .. });
    let adapt_tail = adaptive || matches!(cheat, Cheat::FitFinal { .. } | Cheat::ShiftTail { .. });
    let mut sv = sigma_alpha;
    let mut w = gf::eq_table(r);
    if big_m >= 1 {
        let g = challenge(ch, COMB);
        let mut gp = g;
        for &(z, a) in &ood_terms {
            add_pow(&mut w, gp, z);
            sv = sv + gp * a;
            gp = gp * g;
        }
        for &q in &q0 {
            add_pow_base(&mut w, gp, gf::point(s.base_log, q));
            sv = sv + gp * col_val(q);
            gp = gp * g;
        }
    }

    let mut sct: Vec<[E; 3]> = Vec::new();
    let mut tq: Vec<Vec<u64>> = Vec::new();
    for i in 1..=big_m {
        let mut beta = Vec::new();
        for _ in 0..fold {
            let mut sr = sc_eval(&cur, &w);
            if adapt_tail {
                sr[0] = sv - sr[1];
            }
            ch.absorb(SC_ROUND, &eb(&sr));
            let b = challenge(ch, SC_CH);
            sv = gf::interp2(&sr, b);
            fold_table(&mut cur, b);
            fold_table(&mut w, b);
            sct.push(sr);
            beta.push(b);
        }
        if i < big_m {
            let (t, _) = tail_tree(i + 1, &cur);
            ood_terms = absorb_root_ood(ch, &t, &cur, &mut tail_roots);
            tails.push(t);
        } else {
            if matches!(cheat, Cheat::FitFinal { .. }) {
                // Final message + c at coefficient 0 so that sum cur w = sv.
                let have = cur.iter().zip(&w).fold(E::ZERO, |a, (&c, &wv)| a + c * wv);
                cur[0] = cur[0] + (sv - have) * w[0].inv();
            }
            ch.absorb(FINAL, &eb(&cur));
        }
        let leaf_log = s.tails[i - 1].1;
        let qs: Vec<u64> = (0..s.t_tail).map(|_| ch.index(QUERY, 1u64 << leaf_log)).collect();
        if i < big_m {
            let g = challenge(ch, COMB);
            let mut gp = g;
            for &(z, a) in &ood_terms {
                add_pow(&mut w, gp, z);
                sv = sv + gp * a;
                gp = gp * g;
            }
            for &q in &qs {
                let z = gf::point(leaf_log, q);
                add_pow_base(&mut w, gp, z);
                sv = sv + gp * gf::univariate_at(&cur, z);
                gp = gp * g;
            }
        }
        tq.push(qs);
    }
    let final_msg = cur.clone();
    for _ in 0..s.fm {
        let mut sr = sc_eval(&cur, &w);
        if adaptive {
            sr[0] = sv - sr[1];
        }
        ch.absorb(SC_ROUND, &eb(&sr));
        let b = challenge(ch, SC_CH);
        sv = gf::interp2(&sr, b);
        fold_table(&mut cur, b);
        fold_table(&mut w, b);
        sct.push(sr);
    }

    // Wire items 3-8.
    let mut out = tail_roots;
    out.extend_from_slice(&ood_raw);
    out.extend_from_slice(&eb(&final_msg));
    for sr in &sct {
        out.extend_from_slice(&eb(sr));
    }
    (wd.open)(&q0, &mut out);
    for i in 0..big_m {
        let mut vs = tq[i].clone();
        vs.sort_unstable();
        vs.dedup();
        for q in vs {
            tails[i].open(q, &mut out);
        }
    }
    out
}

/// End-reduction rounds of a group end (E3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum E3m {
    #[default]
    Honest,
    /// Each round moves `s0` to fit the verifier's running claim.
    Adaptive,
    /// Round 0: `s1 + 1`.
    S1Plus1,
    /// Round 0: `s2 + 1`, `s0 + s1` kept; later rounds honest.
    S2Plus1,
}

/// The `w` values of a group end (E4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Wm {
    #[default]
    Honest,
    /// `w_s + 1`.
    Plus1(usize),
    /// `w_a + 1` and `w_b` moved so that the E4 check holds.
    Move(usize, usize),
    /// `w_0` moved so that the E4 check holds (after an adaptive E3).
    Fit,
    /// Listed in descending `l`.
    Desc,
    /// `w_0`, `w_1` solve the E4 check and the `H` claim (needs `delta`
    /// before the values).
    Solve,
}

/// What a group-end prover does wrong.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GCheat {
    pub e3: E3m,
    pub w: Wm,
    /// Squeeze `delta` before `c2p/dvals` (the order of a T-D1 mutant).
    pub delta_first: bool,
    pub beta_desc: bool,
    pub delta_desc: bool,
    /// Layer `s` of the group opens bytes that are not under its root.
    pub bad_open: Option<usize>,
}

fn powers_in(c: E, n: usize, desc: bool) -> Vec<E> {
    let mut v: Vec<E> = (0..n as u64).map(|i| c.pow(i)).collect();
    if desc {
        v.reverse();
    }
    v
}

/// The group end (v1.4.3 11.7 (d) item 3) on the chain of `l_b`, right after
/// its prefix; `pres` in ascending `l`. Returns the group-end wire.
#[allow(clippy::too_many_arguments)]
pub fn prove_group_end<C: FsChain>(
    ch: &mut C,
    p: &Params,
    pres: &[Pre],
    seed: &[u8; 32],
    order: Order,
    tail_cheat: Cheat,
    g: GCheat,
) -> Vec<u8> {
    let n = pres.len();
    let s = &pres[0].s;
    let ell_max = s.ell_max as usize;
    // E1, written here apart from the verifier's code.
    let mut e1 = (n as u32).to_le_bytes().to_vec();
    for pr in pres {
        e1.extend_from_slice(&(pr.cs.len() as u32).to_le_bytes());
        for c in &pr.cs {
            e1.extend_from_slice(&c.root);
            for v in [c.log_n, c.log_m, c.layer, c.oracle] {
                e1.extend_from_slice(&v.to_le_bytes());
            }
            e1.push(c.mode);
        }
        e1.extend_from_slice(&eb(&pr.r));
        e1.extend_from_slice(&pr.alpha.to_bytes());
        e1.extend_from_slice(&pr.v.to_bytes());
    }
    ch.absorb(DEFER, &e1);
    let beta = challenge(ch, BETA);
    let bp = powers_in(beta, n, g.beta_desc);
    let mut claim = pres.iter().zip(&bp).fold(E::ZERO, |a, (pr, &b)| a + b * pr.v);
    // E3 over sum_s beta^s eq(r_s, x) h_s(x).
    let mut ta: Vec<Vec<E>> = pres.iter().map(|pr| pr.h.clone()).collect();
    let mut tb: Vec<Vec<E>> = pres.iter().zip(&bp).map(|(pr, &b)| gf::eq_table(&pr.r).iter().map(|&e| b * e).collect()).collect();
    let mut dred = Vec::new();
    let mut rstar = Vec::with_capacity(ell_max);
    for i in 0..ell_max {
        let mut sr = [E::ZERO; 3];
        for (a, b) in ta.iter().zip(&tb) {
            let e = sc_eval(a, b);
            for t in 0..3 {
                sr[t] = sr[t] + e[t];
            }
        }
        match g.e3 {
            E3m::Adaptive => sr[0] = claim - sr[1],
            E3m::S1Plus1 if i == 0 => sr[1] = sr[1] + E::ONE,
            E3m::S2Plus1 if i == 0 => sr[2] = sr[2] + E::ONE,
            _ => {}
        }
        ch.absorb(DRED_ROUND, &eb(&sr));
        let rs = challenge(ch, DRED_CH);
        claim = gf::interp2(&sr, rs);
        for (a, b) in ta.iter_mut().zip(tb.iter_mut()) {
            fold_table(a, rs);
            fold_table(b, rs);
        }
        dred.push(sr);
        rstar.push(rs);
    }
    let wt: Vec<E> = pres.iter().map(|pr| gf::mle(&pr.h, &rstar).unwrap()).collect();
    let ev: Vec<E> = pres.iter().zip(&bp).map(|(pr, &b)| b * gf::mle(&gf::eq_table(&pr.r), &rstar).unwrap()).collect();
    let mut w = wt.clone();
    let delta_early = g.delta_first.then(|| challenge(ch, DELTA));
    match g.w {
        Wm::Honest | Wm::Desc => {}
        Wm::Plus1(a) => w[a] = w[a] + E::ONE,
        Wm::Move(a, b) => {
            w[a] = w[a] + E::ONE;
            w[b] = w[b] - ev[a] * ev[b].inv();
        }
        Wm::Fit => {
            let have = w.iter().zip(&ev).fold(E::ZERO, |acc, (&x, &e)| acc + x * e);
            w[0] = w[0] + (claim - have) * ev[0].inv();
        }
        Wm::Solve => {
            let dp = powers_in(delta_early.expect("Solve needs delta first"), n, g.delta_desc);
            let have = w.iter().zip(&ev).fold(E::ZERO, |acc, (&x, &e)| acc + x * e);
            let c1 = claim - have;
            // ev0 d0 + ev1 d1 = c1 and dp0 d0 + dp1 d1 = 0.
            let k0 = -(dp[1] * dp[0].inv());
            let d1 = c1 * (ev[1] + ev[0] * k0).inv();
            w[0] = w[0] + k0 * d1;
            w[1] = w[1] + d1;
        }
    }
    let listed: Vec<E> = if g.w == Wm::Desc { w.iter().rev().copied().collect() } else { w.clone() };
    ch.absorb(DVALS, &eb(&listed));
    let delta = match delta_early {
        Some(d) => d,
        None => challenge(ch, DELTA),
    };
    let dp = powers_in(delta, n, g.delta_desc);
    let mut hh = vec![E::ZERO; 1usize << ell_max];
    for (pr, &d) in pres.iter().zip(&dp) {
        for (o, &x) in hh.iter_mut().zip(&pr.h) {
            *o = *o + d * x;
        }
    }
    let sigma = w.iter().zip(&dp).fold(E::ZERO, |a, (&x, &d)| a + d * x);
    let dpc = dp.clone();
    let word = Word {
        h: hh,
        r: rstar,
        claim: sigma,
        col: Box::new(move |q| pres.iter().zip(&dpc).fold(E::ZERO, |a, (pr, &d)| a + d * pr.col_val(q))),
        open: Box::new(move |q0, out| {
            for (si, pr) in pres.iter().enumerate() {
                let at = out.len();
                pr.open_base(q0, out);
                if g.bad_open == Some(si) {
                    // First body value of the first opened leaf + 1.
                    let o = at + if pr.salted { 32 } else { 0 };
                    let v = u64::from_le_bytes(out[o..o + 8].try_into().unwrap());
                    out[o..o + 8].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
                }
            }
        }),
    };
    let cfg = TailCfg { end: false, salted: pres[0].salted, salt_layer: pres[0].layer };
    let tail = prove_tail(ch, p, s, &word, seed, order, &tail_cheat, &cfg);
    let mut out = Vec::new();
    for sr in &dred {
        out.extend_from_slice(&eb(sr));
    }
    out.extend_from_slice(&eb(&listed));
    out.extend_from_slice(&tail);
    out
}

#[cfg(test)]
mod layer_lin_tests {
    use super::*;
    use crate::fasr_next::c2p_verify::tests::Rec;
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_OPEN, SETTLED};
    use crate::fasr_next::fs::Blake3Chain;

    const SEED: [u8; 32] = [9; 32];

    fn pts(seed: u64, n: usize) -> Vec<E> {
        splitmix(seed, 3 * n).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
    }

    fn layer_in() -> Vec<CommitIn> {
        vec![CommitIn { log_n: 10, log_m: 4, layer: 3, oracle: 1, mode: MODE_OPEN, cells: splitmix(0x1A, 1 << 10) }]
    }

    fn lin_in() -> Vec<Vec<LinTermIn>> {
        let term = |s: u64, off: u64| LinTermIn { x: 0, slot: ClaimIn { offset: off, log_size: 6, point: pts(s, 6) }, coef: E::ONE };
        vec![vec![term(1, 0), term(2, 64)], vec![term(3, 128), term(4, 192)]]
    }

    fn run(lin: &[Vec<LinTermIn>], cheat: Cheat) -> (Vec<u8>, Vec<(u8, &'static [u8], Vec<u8>)>) {
        let mut ch = Rec::new(Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32]));
        let single = vec![ClaimIn { offset: 0, log_size: 6, point: pts(5, 6) }];
        let pr = prove_layer_lin_any(&mut ch, &layer_in(), &[single], lin, cheat);
        (pr, ch.ev)
    }

    fn prove_layer_lin_any<C: FsChain>(ch: &mut C, ins: &[CommitIn], cl: &[Vec<ClaimIn>], lin: &[Vec<LinTermIn>], cheat: Cheat) -> Vec<u8> {
        prove_layer_lin(ch, &SETTLED, ins, cl, lin, &SEED, Order::Whir, cheat).proof
    }

    fn claims_events(ev: &[(u8, &'static [u8], Vec<u8>)]) -> Vec<usize> {
        ev.iter().enumerate().filter(|e| e.1 .1 == CLAIMS.bytes() && e.1 .0 == 0xA5).map(|e| e.0).collect()
    }

    fn pos(ev: &[(u8, &'static [u8], Vec<u8>)], tag: &[u8]) -> usize {
        ev.iter().position(|e| e.1 == tag).expect("event")
    }

    #[test]
    fn layer_lin_flag_off_keeps_the_layer_bytes_and_on_writes_n_lin() {
        let lin = lin_in();
        let (off, ev_off) = run(&lin, Cheat::None);
        let _g = layer_lin_on();
        // flag on, no lin claims: the open layer bytes do not move
        let (none_on, _) = run(&[], Cheat::None);
        drop(_g);
        let (none_off, _) = run(&[], Cheat::None);
        assert_eq!(none_on, none_off, "flag on with an empty lin list is the old layer wire");
        let mut ch = Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32]);
        let single = vec![ClaimIn { offset: 0, log_size: 6, point: pts(5, 6) }];
        let plain = prove(&mut ch, &SETTLED, &layer_in(), &[single], &SEED, Order::Whir, Cheat::None).proof;
        assert_eq!(none_off, plain, "layer wire with no lin = prove()");
        // flag off with lin: n_lin is not in T2
        let ce = claims_events(&ev_off);
        assert_eq!(ce.len(), 1);
        let _g = layer_lin_on();
        let (on, ev_on) = run(&lin, Cheat::None);
        assert_ne!(on, off, "the flag changes the bytes of a layer with lin claims");
        let ce_on = claims_events(&ev_on);
        assert_eq!(ce_on.len(), 1);
        let p_off = &ev_off[ce[0]].2;
        let p_on = &ev_on[ce_on[0]].2;
        assert!(p_on.len() > p_off.len(), "T2 grows by n_lin and 2 lin claims");
        let n_lin_at = p_off.len();
        assert_eq!(&p_on[..n_lin_at], &p_off[..], "data section first");
        assert_eq!(u32::from_le_bytes(p_on[n_lin_at..n_lin_at + 4].try_into().unwrap()), 2, "n_lin");
    }

    #[test]
    fn late_lin_absorbs_the_lin_claims_after_gamma_or_alpha() {
        let lin = lin_in();
        let _g = layer_lin_on();
        let (hon, ev_h) = run(&lin, Cheat::None);
        let (g, ev_g) = run(&lin, Cheat::LateLin { at: LateLinAt::AfterGamma });
        let (a, ev_a) = run(&lin, Cheat::LateLin { at: LateLinAt::AfterAlpha });
        assert!(hon != g && hon != a && g != a, "the 3 orders give 3 proofs");
        let lin_bytes_on = &ev_h[claims_events(&ev_h)[0]].2;
        for (ev, tag) in [(&ev_g, GAMMA.bytes()), (&ev_a, ALPHA.bytes())] {
            let ce = claims_events(ev);
            assert_eq!(ce.len(), 2, "T2 list, then the late lin claims");
            assert!(ce[1] > pos(ev, tag), "late claims come after the draw");
            let late = &ev[ce[1]].2;
            assert_eq!(u32::from_le_bytes(late[..4].try_into().unwrap()), 2, "late n_lin");
            assert!(lin_bytes_on.ends_with(late), "late bytes = the honest lin section");
        }
        assert!(claims_events(&ev_g)[1] < pos(&ev_g, ROW_VALS.bytes()), "after gamma = before the rows");
        assert!(claims_events(&ev_a)[1] > pos(&ev_a, ROW_VALS.bytes()), "after alpha = after the rows");
    }

    #[test]
    #[should_panic(expected = "LateLin needs linear claims")]
    fn late_lin_without_lin_claims_is_refused() {
        let _g = layer_lin_on();
        let _ = run(&[], Cheat::LateLin { at: LateLinAt::AfterGamma });
    }
}
