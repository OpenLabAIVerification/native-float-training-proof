//! Masked sum-check (MSC form D) and the linear claim type, statement
//! version 4 (spec v1.4.3 11.6 (b), (d), (e), (g)). Written from the spec
//! text. Tags `msc/*` are a lane proposal: the spec names none.
//!
//! * [`block_terms`]: the closing terms of 1 mask block (1 eq term, or 4 at
//!   `g = -1`).
//! * [`verify_instance`]: M1 to M5 of 1 instance, rounds in form (b) of spec
//!   11.9b (b) (2 E per round); returns the closing claim of (c2) as 1
//!   linear claim.
//! * [`MscLayout`]: the MSC slot of the proof-end layout in use (the slot
//!   base differs between `PE(1, 4096, *)` and `PE(1, 128, *)`).
//! * [`check_forms`], [`check_matches`], [`check_rows`], [`check_clear`]:
//!   the `O_end` side checks of the linear claim list.

use super::c2p_verify;
use super::field::{B, ChallengeField, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::site::{self, Site, check, reject};
use super::tags::{MSC_EPS, MSC_MU_T, MSC_ROOT6, SC_CH, SC_FINALS, SC_ROUND};
use ark_ff::Zero;

pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
pub const ORACLE_MASK: u32 = 7;
/// Mask oracle of a layer opening (10.7).
pub const LAYER_ORACLE_MASK: u32 = 4;
/// First cell of the MSC slot at `PE(1, 4096, 16)` only (a KAT value). The
/// verifier takes the base from [`MscLayout`], never from this constant.
pub const MSC_SLOT_BASE: u64 = 8_912_896;
/// Cells of the MSC slot (`2^18`).
pub const MSC_SLOT_CELLS: u64 = 1 << 18;
/// Cells of 1 block (1 per round).
pub const BLOCK_CELLS: u64 = 16;
/// Degree `d'` of the masks and of the round messages.
pub const MASK_DEGREE: usize = 2;
/// Most variables of a term (a bound for the row-value tensor).
const MAX_LOG: u32 = 26;

/// `(oracle, offset, log_size, point, coef)` of spec 11.6 (b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinTerm<C> {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<C>,
    pub coef: C,
}

impl<C: ChallengeField> LinTerm<C> {
    fn key(&self) -> Vec<u8> {
        self.key_with(0)
    }
    /// [`Self::key`] in a buffer with room for `extra` more bytes.
    fn key_with(&self, extra: usize) -> Vec<u8> {
        let mut o = Vec::with_capacity(16 + 8 * C::DEGREE * self.point.len() + extra);
        o.extend_from_slice(&self.oracle.to_le_bytes());
        o.extend_from_slice(&self.offset.to_le_bytes());
        o.extend_from_slice(&self.log_size.to_le_bytes());
        for p in &self.point {
            put(&mut o, p);
        }
        o
    }
    /// `u32 oracle ++ u64 offset ++ u32 log_size ++ pt ++ coef`, LE.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = self.key_with(8 * C::DEGREE);
        put(&mut o, &self.coef);
        o
    }
}

fn put<C: ChallengeField>(o: &mut Vec<u8>, x: &C) {
    let n = o.len();
    o.resize(n + 8 * C::DEGREE, 0);
    x.write_le(&mut o[n..]);
}

/// A linear claim: `sum_t coef_t <cells, eq(point_t, .)> = value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinClaim<C> {
    pub terms: Vec<LinTerm<C>>,
    pub value: C,
}

impl<C: ChallengeField> LinClaim<C> {
    /// `u32 n_terms ++ terms (as stored) ++ value`.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = (self.terms.len() as u32).to_le_bytes().to_vec();
        for t in &self.terms {
            o.extend_from_slice(&t.encode());
        }
        put(&mut o, &self.value);
        o
    }
    /// Terms sorted by their encoded bytes.
    pub fn canonical(&self) -> Self {
        let mut c = self.clone();
        // the same stable order as `sort_by_key`, 1 encoding per term instead of 2 per comparison
        c.terms.sort_by_cached_key(|t| t.encode());
        c
    }
}

/// The MSC slot of the proof-end layout in use (spec 11.4 (l)): its first
/// cell in oracle 6 and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MscLayout {
    base: u64,
    cells: u64,
}

impl MscLayout {
    /// The slot of `PE(1, seq, layers)`. Refuses at [`Site::MscSlot`] a
    /// layout that is not registered (it has no MSC slot).
    pub fn pe(seq: u32, layers: u32) -> Option<Self> {
        Self::pe_opts(seq, layers, c2p_verify::v4::PeOpts::FWD)
    }
    /// [`Self::pe`] at the slot options `o`: the backward slots move the MSC
    /// slot (Nano M1 at `S = 256`: cell 2,621,440, not 524,288).
    pub fn pe_opts(seq: u32, layers: u32, o: impl Into<c2p_verify::v4::PeOptsEx>) -> Option<Self> {
        let slot = c2p_verify::v4::boundary_slot_table_opts(seq, layers, o)
            .and_then(|t| t.into_iter().find(|s| s.name == "msc"));
        match slot {
            Some(s) => Some(MscLayout { base: s.offset, cells: 1u64 << s.log_size }),
            None => reject(Site::MscSlot),
        }
    }
    /// A slot at an arbitrary place, for tests on small oracles.
    #[cfg(any(test, feature = "test-support"))]
    pub fn test_slot(base: u64, cells: u64) -> Self {
        MscLayout { base, cells }
    }
    /// First cell of the slot.
    pub fn base(&self) -> u64 {
        self.base
    }
    /// Cells of the slot.
    pub fn cells(&self) -> u64 {
        self.cells
    }
}

/// Cell of coefficient `e <= 2`, coordinate `t < 3` of round `j` of the
/// instance whose first proof-wide round is `first_round` (spec 11.6 (e)).
pub fn mask_cell(lay: &MscLayout, first_round: u64, j: u64, e: usize, t: usize) -> u64 {
    const POS: [u64; 3] = [0, 1, 3];
    lay.base + BLOCK_CELLS * (first_round + j) + POS[e] + 4 * t as u64
}

/// What every block term shares, whatever `g` is: `X/(1+X)`, `X^2/(1+X^2)` and
/// `(1+X)(1+X^2)` (spec 11.6 (e)), made once by [`block_consts`].
#[derive(Clone, Copy)]
pub struct BlockConsts<C> {
    z1: C,
    z2: C,
    tail: C,
}

/// The constants of the block terms. `None` for a field of degree other than 3
/// (the same refusal as [`block_terms`]).
pub fn block_consts<C: ChallengeField>() -> Option<BlockConsts<C>> {
    if C::DEGREE != 3 {
        return reject(Site::ProofShape);
    }
    let one = C::one();
    let x = C::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse()?;
    let z2 = x2 * (one + x2).inverse()?;
    let tail = (one + x) * (one + x2);
    Some(BlockConsts { z1, z2, tail })
}

/// The block term of round `j` at cell `offset` (spec 11.6 (e)). `None` for
/// a field of degree other than 3. Sorted by encoded bytes.
pub fn block_terms<C: ChallengeField>(g: C, offset: u64) -> Option<Vec<LinTerm<C>>> {
    block_terms_with(&block_consts()?, g, offset)
}

/// [`block_terms`] with the constants of [`block_consts`] made by the caller.
pub fn block_terms_with<C: ChallengeField>(k: &BlockConsts<C>, g: C, offset: u64) -> Option<Vec<LinTerm<C>>> {
    let one = C::one();
    let BlockConsts { z1, z2, tail } = *k;
    let mk = |p0: C, p1: C, coef: C| LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset,
        log_size: 4,
        point: vec![p0, p1, z1, z2],
        coef,
    };
    let mut v = if site::v141_point() {
        let zg = g * (one + g).inverse()?;
        let zg2 = g * g * (one + g * g).inverse()?;
        vec![mk(zg, zg2, (one + g) * (one + g * g) * tail)]
    } else if (one + g).is_zero() {
        let mut v = Vec::new();
        for b0 in 0..2u32 {
            for b1 in 0..2u32 {
                let pw = (0..b0 + b1).fold(one, |a, _| a * g);
                v.push(mk(C::from_base(B::from(b0 as u64)), C::from_base(B::from(b1 as u64)), pw * tail));
            }
        }
        v
    } else {
        let zg = g * (one + g).inverse()?;
        vec![mk(zg, zg, (one + g) * (one + g) * tail)]
    };
    v.sort_by_cached_key(|t| t.encode());
    Some(v)
}

/// The oracle-6 root context of 1 proof: the root comes before every `mu_t`.
pub struct MscCtx<'a, F: FsChain> {
    ch: &'a mut F,
    pending: Option<[u8; 32]>,
    lay: MscLayout,
}

impl<'a, F: FsChain> MscCtx<'a, F> {
    /// Absorb the oracle-6 root (the `BR14` event of P2).
    pub fn begin(ch: &'a mut F, root6: [u8; 32], lay: MscLayout) -> Self {
        if site::late_root6() {
            return MscCtx { ch, pending: Some(root6), lay };
        }
        ch.absorb(MSC_ROOT6, &root6);
        MscCtx { ch, pending: None, lay }
    }
    /// The oracle-6 root was absorbed by the caller at `BR14` (the port
    /// transcript, spec v1.4.7 E-11): no `msc/root6` frame here.
    pub fn resumed(ch: &'a mut F, lay: MscLayout) -> Self {
        MscCtx { ch, pending: None, lay }
    }
    /// The MSC slot this proof's closing terms are built on.
    pub fn layout(&self) -> MscLayout {
        self.lay
    }
    pub fn chain(&mut self) -> &mut F {
        self.ch
    }
}

/// What the proof sends for 1 masked instance.
#[derive(Clone, Debug)]
pub struct MscProof<C> {
    pub mu_t: C,
    /// `k` messages of `MASK_DEGREE` values in form (b): `s(0), s(2)`
    /// (spec 11.9b (b)); `s(1)` is the running claim less `s(0)`.
    pub rounds: Vec<Vec<C>>,
    /// The activation final `c` (clear).
    pub c: C,
}

/// What the schedule gives for 1 masked instance.
pub struct MscSpec<'a, C> {
    /// Proof-wide index of the instance's first round.
    pub first_round: u64,
    pub k: usize,
    /// The claimed sum `mu`.
    pub mu: C,
    /// Weight slot of oracle 5: offset and variables.
    pub w_offset: u64,
    pub w_log: u32,
    /// The weight point from the sum-check point `g`.
    pub w_point: &'a dyn Fn(&[C]) -> Vec<C>,
}

/// `n` rounds of degree [`MASK_DEGREE`] in form (b) (spec 11.9b (b)): each
/// message is `s(0), s(2)`, `s(1) = claim - s(0)`, so no round-sum check.
fn verify_rounds_b<C: ChallengeField, F: FsChain>(
    claim: C,
    n: usize,
    rounds: &[Vec<C>],
    ch: &mut F,
) -> Option<(Vec<C>, C)> {
    if rounds.len() != n || rounds.iter().any(|r| r.len() != MASK_DEGREE) {
        return reject(Site::ProofShape);
    }
    let mut expected = claim;
    let mut point = Vec::with_capacity(n);
    for rp in rounds {
        absorb_ext(ch, SC_ROUND, rp);
        let evals = [rp[0], expected - rp[0], rp[1]];
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(&evals, r)?;
        point.push(r);
    }
    Some((point, expected))
}

/// M1 to M5 of 1 instance (spec 11.6 (d)): `mu_t` absorbed, `eps` squeezed
/// after it, the chain from `eps mu + mu_t`, and the closing (c2) claim
/// `eps c W~(w) + sum_j <s_j, pw(g_j)> = v`, terms sorted.
pub fn verify_instance<C: ChallengeField, F: FsChain>(
    ctx: &mut MscCtx<'_, F>,
    sp: &MscSpec<'_, C>,
    pf: &MscProof<C>,
) -> Option<LinClaim<C>> {
    verify_instance_pt(ctx, sp, pf).map(|(c, _)| c)
}

/// [`verify_instance`] with the sum-check point `g` (the callers build the
/// activation claim at `g`).
pub fn verify_instance_pt<C: ChallengeField, F: FsChain>(
    ctx: &mut MscCtx<'_, F>,
    sp: &MscSpec<'_, C>,
    pf: &MscProof<C>,
) -> Option<(LinClaim<C>, Vec<C>)> {
    if sp.k == 0 || pf.rounds.len() != sp.k || pf.rounds.iter().any(|r| r.len() != MASK_DEGREE) {
        return reject(Site::ProofShape);
    }
    let end = (sp.first_round as u128 + sp.k as u128) * BLOCK_CELLS as u128;
    check(Site::MscSlot, end <= ctx.lay.cells as u128)?;
    let eps;
    if site::late_mu_t() {
        eps = C::challenge(ctx.ch, MSC_EPS);
        absorb_ext(ctx.ch, MSC_MU_T, &[pf.mu_t]);
    } else {
        absorb_ext(ctx.ch, MSC_MU_T, &[pf.mu_t]);
        eps = C::challenge(ctx.ch, MSC_EPS);
    }
    if let Some(r) = ctx.pending.take() {
        ctx.ch.absorb(MSC_ROOT6, &r);
    }
    let claim0 = eps * sp.mu + pf.mu_t;
    let (g, v) = verify_rounds_b(claim0, sp.k, &pf.rounds, ctx.ch)?;
    absorb_ext(ctx.ch, SC_FINALS, &[pf.c]);
    let mut terms = vec![LinTerm {
        oracle: ORACLE_MODEL,
        offset: sp.w_offset,
        log_size: sp.w_log,
        point: (sp.w_point)(&g),
        coef: eps * pf.c,
    }];
    // made at the first round (the refusal and its reject site are those of `block_terms`)
    let mut kc = None;
    for (j, gj) in g.iter().enumerate() {
        let off = ctx.lay.base + BLOCK_CELLS * (sp.first_round + j as u64);
        if kc.is_none() {
            kc = Some(block_consts::<C>()?);
        }
        terms.extend(block_terms_with(kc.as_ref()?, *gj, off)?);
    }
    Some((LinClaim { terms, value: v }.canonical(), g))
}

/// Refusal names of [`verify_instance_raised`] (Stage B.2 spec 2.5, P1-3).
pub const NAME_RAISED_SHAPE: &str = "raised weight DS shape";
pub const NAME_DROP_RAISE: &str = "backward weight DS without the raised round";
pub const NAME_BOOLEAN_T: &str = "raised round challenge is boolean (kappa = 0)";
pub const NAME_RAISED_MSC: &str = "raised weight DS refused at";

/// What the proof sends for 1 backward weight DS: rounds `0 .. k-1` in form (b) at degree 2
/// (`s(0), s(2)`), round `k - 1` at degree 3 (`s(0), s(2), s(3)`), and the masked final.
#[derive(Clone, Debug)]
pub struct MscRaisedProof<C> {
    pub mu_t: C,
    pub rounds: Vec<Vec<C>>,
    /// `A = c + kappa(g_{k-1}) m`; the clear activation final `c` is never on the wire.
    pub a: C,
}

/// The result of 1 raised instance: the `O_end` claim, the point and `kappa(g_{k-1})`.
#[derive(Clone, Debug)]
pub struct MscRaisedOut<C> {
    pub claim: LinClaim<C>,
    pub g: Vec<C>,
    pub kappa: C,
}

/// The degree-3 sibling of [`verify_instance_pt`]: the same `mu_t`, `eps` and root events,
/// the chain from `eps mu + mu_t`, the last round raised, `A` absorbed under `SC_FINALS`.
/// Closing: `eps A W~(w) + eps 2^-k sum(input) + sum_j <s_j, pw(g_j)> = v`, where `input`
/// are the terms of the mask shift of a masked incoming claim (`mu = true + sum(input)`).
pub fn verify_instance_raised<C: ChallengeField, F: FsChain>(
    ctx: &mut MscCtx<'_, F>,
    sp: &MscSpec<'_, C>,
    input: &[LinTerm<C>],
    pf: &MscRaisedProof<C>,
) -> Result<MscRaisedOut<C>, String> {
    let k = sp.k;
    if k == 0 || pf.rounds.len() != k {
        return Err(format!("{NAME_RAISED_SHAPE}: {} rounds, k {k}", pf.rounds.len()));
    }
    if pf.rounds[k - 1].len() == MASK_DEGREE {
        return Err(format!("{NAME_DROP_RAISE}: round {} has {MASK_DEGREE} values", k - 1));
    }
    if pf.rounds[k - 1].len() != MASK_DEGREE + 1 || pf.rounds[..k - 1].iter().any(|r| r.len() != MASK_DEGREE) {
        return Err(format!("{NAME_RAISED_SHAPE}: round lengths off [2; k - 1] ++ [3]"));
    }
    let end = (sp.first_round as u128 + k as u128) * BLOCK_CELLS as u128;
    if end > ctx.lay.cells as u128 {
        return Err(format!("{NAME_RAISED_SHAPE}: blocks end at {end}, slot of {}", ctx.lay.cells));
    }
    absorb_ext(ctx.ch, MSC_MU_T, &[pf.mu_t]);
    let eps = C::challenge(ctx.ch, MSC_EPS);
    if let Some(r) = ctx.pending.take() {
        ctx.ch.absorb(MSC_ROOT6, &r);
    }
    let fail = |at: &str| format!("{NAME_RAISED_MSC} {at}");
    let mut expected = eps * sp.mu + pf.mu_t;
    let mut g = Vec::with_capacity(k);
    for (j, rp) in pf.rounds.iter().enumerate() {
        absorb_ext(ctx.ch, SC_ROUND, rp);
        let mut evals = vec![rp[0], expected - rp[0]];
        evals.extend_from_slice(&rp[1..]);
        let r = C::challenge(ctx.ch, SC_CH);
        expected = interp_at(&evals, r).ok_or_else(|| fail(&format!("round {j}")))?;
        g.push(r);
    }
    let gt = g[k - 1];
    let kappa = gt * (C::one() - gt);
    if kappa.is_zero() {
        return Err(NAME_BOOLEAN_T.into());
    }
    absorb_ext(ctx.ch, SC_FINALS, &[pf.a]);
    let mut terms = vec![LinTerm { oracle: ORACLE_MODEL, offset: sp.w_offset, log_size: sp.w_log, point: (sp.w_point)(&g), coef: eps * pf.a }];
    if !input.is_empty() {
        let inv = C::from_base(B::from(1u64 << k)).inverse().ok_or_else(|| fail("2^-k"))?;
        terms.extend(input.iter().map(|t| LinTerm { coef: eps * inv * t.coef, ..t.clone() }));
    }
    let kc = block_consts::<C>().ok_or_else(|| fail("block constants"))?;
    for (j, gj) in g.iter().enumerate() {
        let off = ctx.lay.base + BLOCK_CELLS * (sp.first_round + j as u64);
        if j + 1 == k {
            terms.extend(crate::skel::msc_prove::raised_block_terms(*gj, 3, off, ORACLE_BOUNDARY)?);
        } else {
            terms.extend(block_terms_with(&kc, *gj, off).ok_or_else(|| fail(&format!("block terms of round {j}")))?);
        }
    }
    Ok(MscRaisedOut { claim: LinClaim { terms, value: expected }.canonical(), g, kappa })
}

/// Which opening the wire list belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningKind {
    /// `O_end`: data oracles 5, 6, the mask 7.
    End,
    /// A layer opening: data oracles 1, 2, 3, the mask 4.
    Layer,
}

impl OpeningKind {
    fn mask(self) -> u32 {
        match self {
            OpeningKind::End => ORACLE_MASK,
            OpeningKind::Layer => LAYER_ORACLE_MASK,
        }
    }
    fn data(self, o: u32) -> bool {
        match self {
            OpeningKind::End => o == ORACLE_MODEL || o == ORACLE_BOUNDARY,
            OpeningKind::Layer => (1..=3).contains(&o),
        }
    }
}

/// Form checks of the wire list (spec 11.6 (b)), in this order per claim:
/// fewer than 2 terms, a repeated term, a term on the mask, term order;
/// then the order of the claims. Orders are by encoded bytes.
pub fn check_forms<C: ChallengeField>(list: &[LinClaim<C>]) -> Option<()> {
    check_forms_in(OpeningKind::End, list)
}

/// [`check_forms`] for the opening `kind`: the same 4 sites, the oracle set
/// of that opening. An oracle outside the opening is a shape refusal.
pub fn check_forms_in<C: ChallengeField>(kind: OpeningKind, list: &[LinClaim<C>]) -> Option<()> {
    for cl in list {
        check(Site::LinFewTerms, cl.terms.len() >= 2)?;
        let mut keys: Vec<Vec<u8>> = cl.terms.iter().map(|t| t.key()).collect();
        keys.sort();
        check(Site::LinRepeat, keys.windows(2).all(|w| w[0] != w[1]))?;
        check(Site::LinOnMask, cl.terms.iter().all(|t| t.oracle != kind.mask()))?;
        if cl.terms.iter().any(|t| !kind.data(t.oracle) && t.oracle != kind.mask()) {
            return reject(Site::ProofShape);
        }
        let enc: Vec<Vec<u8>> = cl.terms.iter().map(|t| t.encode()).collect();
        check(Site::LinOrder, enc.windows(2).all(|w| w[0] <= w[1]))?;
    }
    let enc: Vec<Vec<u8>> = list.iter().map(|c| c.encode()).collect();
    check(Site::LinOrder, enc.windows(2).all(|w| w[0] <= w[1]))
}

/// The wire list holds exactly the derived claims (as sets of canonical
/// claims; the order is [`check_forms`]'s).
pub fn check_matches<C: ChallengeField>(list: &[LinClaim<C>], derived: &[LinClaim<C>]) -> Option<()> {
    let norm = |v: &[LinClaim<C>]| {
        let mut e: Vec<Vec<u8>> = v.iter().map(|c| c.canonical().encode()).collect();
        e.sort();
        e
    };
    check(Site::LinMatch, norm(list) == norm(derived))
}

/// The oracle-6 base opening must reproduce the root absorbed before `mu_t`.
pub fn check_base_open(absorbed: &[u8; 32], opened: &[u8; 32]) -> Option<()> {
    check(Site::MscBaseOpen, absorbed == opened)
}

/// Opened cells, for the row values.
pub trait CellSource {
    fn cell(&self, oracle: u32, idx: u64) -> B;
}

/// `sum_{x < 2^log} cell[offset + x] eq(point, x)`, variable 0 = bit 0.
pub fn eval_term<C: ChallengeField, S: CellSource + ?Sized>(src: &S, t: &LinTerm<C>) -> Option<C> {
    if t.point.len() != t.log_size as usize || t.log_size > MAX_LOG {
        return reject(Site::ProofShape);
    }
    let one = C::one();
    let mut e = vec![one];
    for (i, z) in t.point.iter().enumerate() {
        let n = 1usize << i;
        e.resize(2 * n, C::zero());
        for x in 0..n {
            let v = e[x];
            e[x + n] = v * *z;
            e[x] = v * (one - *z);
        }
    }
    let mut s = C::zero();
    for (x, w) in e.iter().enumerate() {
        s += w.mul_base(src.cell(t.oracle, t.offset + x as u64));
    }
    Some(s * t.coef)
}

/// Row values: each claim's terms on the opened cells meet its value.
pub fn check_rows<C: ChallengeField, S: CellSource + ?Sized>(src: &S, list: &[LinClaim<C>]) -> Option<()> {
    for cl in list {
        let mut s = C::zero();
        for t in &cl.terms {
            s += eval_term(src, t)?;
        }
        check(Site::LinValue, s == cl.value)?;
    }
    Some(())
}

/// A single claim of `O_end` T2 (oracle, offset, variables).
#[derive(Clone, Debug)]
pub struct SingleClaim<C> {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<C>,
    pub value: C,
}

/// Under a private-weights statement no single claim may touch a weight
/// slot (`weights`: half-open cell ranges of oracle 5).
pub fn check_clear<C>(singles: &[SingleClaim<C>], weights: &[(u64, u64)], private: bool) -> Option<()> {
    if !private {
        return Some(());
    }
    for s in singles {
        let hi = s.offset.saturating_add(1u64.checked_shl(s.log_size).unwrap_or(u64::MAX));
        let hit = s.oracle == ORACLE_MODEL && weights.iter().any(|&(a, b)| s.offset < b && a < hi);
        check(Site::LinInClear, !hit)?;
    }
    Some(())
}

/// A mask group of the layer slot and the claims that must read it (d0 D24
/// MC-8: scalar 1, split pad 2, block 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieGroup {
    pub offset: u64,
    pub len: u64,
    pub reads: u32,
}

/// Layer mask slot of oracle 1 (d0 D17, top-relative): `[2^n - 2^20, 2^n -
/// 2^19)` for an oracle of `log_n` variables; `None` if it does not fit.
pub fn layer_slot(log_n: u32) -> Option<(u64, u64)> {
    let top = 1u64.checked_shl(log_n).filter(|_| (20..64).contains(&log_n))?;
    Some((top - (1 << 20), top - (1 << 19)))
}

/// What a public instance puts in the slot (d0 D14, D24 MC-8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieKind {
    /// 1 MSC block: 16 cells, read by 1 claim.
    Block,
    /// 1 round block of degree 4..=7 (d0 D13): 32 cells, read by 1 claim.
    Block32,
    /// 1 scalar (Z-L7 or E-1 home): 1 aligned 4-cell group, read by 1 claim.
    Scalar,
    /// 1 split pad: 1 aligned 4-cell group, read by 2 claims of its home.
    SplitPad,
}

/// 1 item of the public instance list, at `cell` cells above the slot base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieItem {
    pub kind: TieKind,
    pub cell: u64,
}

/// The group list S_O the verifier derives from the instance list: refuses
/// an empty list, a misaligned scalar or pad, or a group outside the slot.
pub fn groups_from_items(slot: (u64, u64), items: &[TieItem]) -> Option<Vec<TieGroup>> {
    check(Site::CopyTie, !items.is_empty())?;
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        let (len, reads, al) = match it.kind {
            TieKind::Block => (BLOCK_CELLS, 1, 1),
            TieKind::Block32 => (2 * BLOCK_CELLS, 1, 2 * BLOCK_CELLS),
            TieKind::Scalar => (4, 1, 4),
            TieKind::SplitPad => (4, 2, 4),
        };
        check(Site::CopyTie, it.cell % al == 0)?;
        let offset = slot.0.checked_add(it.cell);
        check(Site::CopyTie, offset.is_some_and(|o| o.checked_add(len).is_some_and(|e| e <= slot.1)))?;
        out.push(TieGroup { offset: offset.unwrap_or(0), len, reads });
    }
    Some(out)
}

/// The oracle-1 reads `(offset, log_size)` of a claim.
pub type TieReads = Vec<(u64, u32)>;

/// The first group of `gs` (sorted by offset, every group non-empty and disjoint from the next, as
/// `check_tie_reads` has checked) with `g.offset <= lo && hi <= g.offset + g.len`, for `lo < hi`: only the last
/// group starting at or below `lo` can hold `[lo, hi)`.
fn group_of(gs: &[TieGroup], lo: u64, hi: u64) -> Option<usize> {
    let k = gs.partition_point(|g| g.offset <= lo).checked_sub(1)?;
    (hi <= gs[k].offset + gs[k].len).then_some(k)
}

/// Copy tie of the layer mask slot `[lo, hi)` of oracle 1: every term in the
/// slot lies inside 1 declared group, every group is read by exactly its
/// number of distinct claims, groups do not overlap (MC-8, d0 D14, D17). An
/// empty group list is refused (nothing would be tied).
pub fn check_tie_reads(slot: (u64, u64), groups: &[TieGroup], list: &[TieReads]) -> Option<()> {
    check(Site::CopyTie, !groups.is_empty())?;
    let mut gs = groups.to_vec();
    gs.sort_by_key(|g| g.offset);
    let inside = |g: &TieGroup| g.len > 0 && g.offset >= slot.0 && g.offset.checked_add(g.len).is_some_and(|e| e <= slot.1);
    check(Site::CopyTie, gs.iter().all(inside) && gs.windows(2).all(|w| w[0].offset + w[0].len <= w[1].offset))?;
    let mut n = vec![0u32; gs.len()];
    let mut hit: Vec<usize> = Vec::new();
    for cl in list {
        hit.clear();
        for &(lo, log_size) in cl {
            let hi = lo.saturating_add(1u64.checked_shl(log_size).unwrap_or(u64::MAX));
            if hi <= slot.0 || lo >= slot.1 {
                continue;
            }
            let k = group_of(&gs, lo, hi);
            check(Site::CopyTie, k.is_some())?;
            if let Some(k) = k {
                hit.push(k);
            }
        }
        // each group counts once per claim
        hit.sort_unstable();
        hit.dedup();
        for &k in &hit {
            n[k] += 1;
        }
    }
    check(Site::CopyTie, gs.iter().zip(&n).all(|(g, c)| g.reads == *c))
}

/// [`check_tie_reads`] on a typed list (oracle-1 terms only).
pub fn check_copy_tie<C: ChallengeField>(slot: (u64, u64), groups: &[TieGroup], list: &[LinClaim<C>]) -> Option<()> {
    let reads: Vec<TieReads> = list.iter().map(|c| c.terms.iter().filter(|t| t.oracle == 1).map(|t| (t.offset, t.log_size)).collect()).collect();
    check_tie_reads(slot, groups, &reads)
}

/// A claim as the value tie reads it: `terms` = the canonical bytes without
/// the value, `value` = the value bytes.
pub type TieView = (Vec<u8>, Vec<u8>);

/// The canonical key and value bytes of a claim (terms sorted, as T2 does).
pub fn tie_view<C: ChallengeField>(c: &LinClaim<C>) -> TieView {
    // = `c.canonical().encode()` split at the value, with 1 encoding per term and no copy of the claim
    // (`tie_view_equals_the_canonical_encoding`).
    let mut enc: Vec<Vec<u8>> = c.terms.iter().map(|t| t.encode()).collect();
    enc.sort();
    let mut e = Vec::with_capacity(4 + enc.iter().map(Vec::len).sum::<usize>() + 8 * C::DEGREE);
    e.extend_from_slice(&(enc.len() as u32).to_le_bytes());
    for t in &enc {
        e.extend_from_slice(t);
    }
    put(&mut e, &c.value);
    let cut = e.len() - 8 * C::DEGREE;
    (e[..cut].to_vec(), e[cut..].to_vec())
}

/// The reference form of [`tie_view`] (the claim copied, sorted and encoded).
#[cfg(test)]
fn tie_view_ref<C: ChallengeField>(c: &LinClaim<C>) -> TieView {
    let e = c.canonical().encode();
    let cut = e.len() - 8 * C::DEGREE;
    (e[..cut].to_vec(), e[cut..].to_vec())
}

/// Value equation (d0 D14, D17, D20): every claim that reads the slot has,
/// in the verifier's derived list, exactly 1 claim with the same terms and
/// the same value, and the wire list has no other slot claim. The value is
/// what the opening then checks against the committed copy. `slot_claim`
/// says whether a view reads the slot.
pub fn check_tie_values(slot_claim: &[bool], wire: &[TieView], derived: &[TieView], derived_slot: &[bool]) -> Option<()> {
    check(Site::CopyTie, slot_claim.len() == wire.len() && derived_slot.len() == derived.len())?;
    let wire_slot: Vec<&TieView> = wire.iter().zip(slot_claim).filter(|p| *p.1).map(|p| p.0).collect();
    let der_slot: Vec<&TieView> = derived.iter().zip(derived_slot).filter(|p| *p.1).map(|p| p.0).collect();
    check(Site::CopyTie, !der_slot.is_empty() && wire_slot.len() == der_slot.len())?;
    for d in &der_slot {
        let same = wire_slot.iter().filter(|w| w.0 == d.0).collect::<Vec<_>>();
        check(Site::CopyTie, same.len() == 1 && same[0].1 == d.1)?;
    }
    Some(())
}

/// The same value equation on typed lists.
pub fn check_copy_values<C: ChallengeField>(slot: (u64, u64), wire: &[LinClaim<C>], derived: &[LinClaim<C>]) -> Option<()> {
    let touches = |c: &LinClaim<C>| {
        c.terms.iter().any(|t| {
            let hi = t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
            t.oracle == 1 && hi > slot.0 && t.offset < slot.1
        })
    };
    let w: Vec<bool> = wire.iter().map(touches).collect();
    let d: Vec<bool> = derived.iter().map(touches).collect();
    let wv: Vec<TieView> = wire.iter().map(tie_view).collect();
    let dv: Vec<TieView> = derived.iter().map(tie_view).collect();
    check_tie_values(&w, &wv, &dv, &d)
}

/// An `E` of the C2' verifier as a challenge-field element (same 3 limbs).
fn from_e<C: ChallengeField>(e: &c2p_verify::gf::E) -> Option<C> {
    let b = e.to_bytes();
    let cs: Vec<B> = b.chunks_exact(8).map(|c| B::from(u64::from_le_bytes(c.try_into().unwrap()))).collect();
    C::from_coords(&cs)
}

/// A C2' verifier linear claim as an [`LinClaim`] (`None`: not 3 limbs).
pub fn from_vf<C: ChallengeField>(c: &c2p_verify::verify::LinClaim) -> Option<LinClaim<C>> {
    let mut terms = Vec::with_capacity(c.terms.len());
    for t in &c.terms {
        let point = t.point.iter().map(from_e::<C>).collect::<Option<Vec<C>>>()?;
        terms.push(LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: from_e::<C>(&t.coef)? });
    }
    Some(LinClaim { terms, value: from_e::<C>(&c.value)? })
}

/// Most claims of 1 layer opening (P-MC7 (f'), d0 :265): `2^15`.
pub const N_BOUND_LAYER: u64 = 1 << 15;

/// The layer claim count: `n_claims` (all claims of the opening, linear and
/// mask claims included) is at most [`N_BOUND_LAYER`], and the wire `n_lin`
/// is the schedule's count (E-25 (5)).
pub fn check_layer_count(n_claims: u64, n_lin_wire: usize, n_lin_sched: usize) -> Option<()> {
    check(Site::LayerBound, n_claims <= N_BOUND_LAYER)?;
    check(Site::LayerNLin, n_lin_wire == n_lin_sched)
}

/// The layer linear claims: forms of the layer opening, the match with the
/// derived list, then the copy tie of the derived list.
pub fn check_layer_lin<C: ChallengeField>(
    list: &[LinClaim<C>],
    derived: &[LinClaim<C>],
    slot: (u64, u64),
    groups: &[TieGroup],
) -> Option<()> {
    check_forms_in(OpeningKind::Layer, list)?;
    check_copy_values(slot, list, derived)?;
    check_matches(list, derived)?;
    check_copy_tie(slot, groups, derived)
}

/// The pad slot `[2^log_n - p m, 2^log_n)` of a data commitment of `m` rows
/// (`p` = 256 in mode 3, 512 in mode 7; spec 10.21). `None` if it does not
/// fit.
pub fn pad_slot(log_n: u32, m: u64, p: u64) -> Option<(u64, u64)> {
    let top = 1u64.checked_shl(log_n)?;
    Some((top.checked_sub(p.checked_mul(m)?)?, top))
}

/// "claim on the pad slot": no claim slot (a linear term or a single claim)
/// may meet a pad slot of its oracle. `pads` are `(oracle, lo, hi)`.
pub fn check_pad_slot(terms: &[(u32, u64, u32)], pads: &[(u32, u64, u64)]) -> Option<()> {
    for &(o, off, lg) in terms {
        let hi = off.saturating_add(1u64.checked_shl(lg).unwrap_or(u64::MAX));
        let hit = pads.iter().any(|&(po, a, b)| po == o && off < b && a < hi);
        check(Site::PadSlot, !hit)?;
    }
    Some(())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod layer_tests;
#[cfg(test)]
mod copy_tie_tests;
#[cfg(test)]
mod copy_tie_composed;
#[cfg(test)]
mod copy_tie_tamper;
#[cfg(test)]
mod rcopy_pin;

#[cfg(test)]
mod tie_view_tests {
    use super::*;
    use crate::goldilocks::{Goldilocks2, Goldilocks3};
    use ark_ff::UniformRand;
    use ark_std::rand::{Rng, SeedableRng};

    fn claims<C: ChallengeField + UniformRand>(seed: u64) -> Vec<LinClaim<C>> {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let mut out = Vec::new();
        for n_terms in [0usize, 1, 2, 3, 7, 40] {
            for _ in 0..6 {
                let mut terms: Vec<LinTerm<C>> = (0..n_terms)
                    .map(|_| LinTerm {
                        oracle: rng.gen_range(0..8),
                        offset: rng.r#gen::<u64>() >> rng.gen_range(0..60),
                        log_size: rng.gen_range(0..27),
                        point: (0..rng.gen_range(0..14)).map(|_| C::rand(&mut rng)).collect(),
                        coef: C::rand(&mut rng),
                    })
                    .collect();
                if n_terms > 3 {
                    let d = terms[1].clone();
                    terms.push(d); // a repeated term
                }
                out.push(LinClaim { terms, value: C::rand(&mut rng) });
            }
        }
        out
    }

    #[test]
    fn tie_view_equals_the_canonical_encoding() {
        let mut n = 0;
        for c in claims::<Goldilocks3>(0x6C51) {
            assert_eq!(tie_view(&c), tie_view_ref(&c));
            n += 1;
        }
        for c in claims::<Goldilocks2>(0x6C52) {
            assert_eq!(tie_view(&c), tie_view_ref(&c));
            n += 1;
        }
        assert_eq!(n, 72);
    }

    #[test]
    fn term_encode_is_key_plus_coef() {
        for c in claims::<Goldilocks3>(0x6C53).iter().take(20) {
            for t in &c.terms {
                let mut want = t.key();
                put(&mut want, &t.coef);
                assert_eq!(t.encode(), want);
                assert_eq!(t.encode().len(), 16 + 24 * t.point.len() + 24);
            }
        }
    }
}

#[cfg(test)]
mod tie_reads_tests {
    use super::*;
    use ark_std::rand::{Rng, SeedableRng};

    /// The pre-change body (linear `position`, one `seen` vector per claim).
    fn check_tie_reads_ref(slot: (u64, u64), groups: &[TieGroup], list: &[TieReads]) -> Option<()> {
        check(Site::CopyTie, !groups.is_empty())?;
        let mut gs = groups.to_vec();
        gs.sort_by_key(|g| g.offset);
        let inside = |g: &TieGroup| g.len > 0 && g.offset >= slot.0 && g.offset.checked_add(g.len).is_some_and(|e| e <= slot.1);
        check(Site::CopyTie, gs.iter().all(inside) && gs.windows(2).all(|w| w[0].offset + w[0].len <= w[1].offset))?;
        let mut n = vec![0u32; gs.len()];
        for cl in list {
            let mut seen = vec![false; gs.len()];
            for &(lo, log_size) in cl {
                let hi = lo.saturating_add(1u64.checked_shl(log_size).unwrap_or(u64::MAX));
                if hi <= slot.0 || lo >= slot.1 {
                    continue;
                }
                let k = gs.iter().position(|g| g.offset <= lo && hi <= g.offset + g.len);
                check(Site::CopyTie, k.is_some())?;
                if let Some(k) = k {
                    seen[k] = true;
                }
            }
            for (i, s) in seen.iter().enumerate() {
                n[i] += *s as u32;
            }
        }
        check(Site::CopyTie, gs.iter().zip(&n).all(|(g, c)| g.reads == *c))
    }

    #[test]
    fn check_tie_reads_equals_the_linear_form() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C71);
        let (mut accepted, mut refused) = (0, 0);
        for round in 0..4000u32 {
            let slot = (64u64, 64 + 256);
            // disjoint groups on a grid of 4 cells, some shuffled, some with a wrong read count
            let mut groups = Vec::new();
            let mut at = slot.0;
            while at + 4 <= slot.1 {
                let len = 4u64 * rng.gen_range(1..4u64);
                if at + len > slot.1 {
                    break;
                }
                if rng.gen_range(0..5u32) > 0 {
                    groups.push(TieGroup { offset: at, len, reads: rng.gen_range(1..3u32) });
                }
                at += len + 4 * rng.gen_range(0..2u64);
            }
            if round % 7 == 0 && groups.len() > 1 {
                let l = groups.len();
                groups[l - 1].offset = groups[0].offset; // overlap
            }
            if round % 11 == 0 {
                groups.reverse();
            }
            // claims built to read every group `reads` times, then perturbed in a third of the rounds
            let n_claims = 4usize;
            let mut list: Vec<TieReads> = vec![Vec::new(); n_claims];
            for g in &groups {
                let mut ids: Vec<usize> = (0..n_claims).collect();
                for _ in 0..g.reads.min(n_claims as u32) {
                    let c = ids.swap_remove(rng.gen_range(0..ids.len()));
                    let log = rng.gen_range(0..3u32);
                    let lo = g.offset + rng.gen_range(0..=(g.len - (1u64 << log)));
                    list[c].push((lo, log));
                    if rng.gen_range(0..6u32) == 0 {
                        list[c].push((lo, log)); // the same group twice in 1 claim counts once
                    }
                }
            }
            for cl in list.iter_mut() {
                cl.push((rng.gen_range(400..500u64), rng.gen_range(0..4u32))); // outside the slot: ignored
            }
            if round % 3 == 0 {
                match rng.gen_range(0..4u32) {
                    0 => {
                        let c = rng.gen_range(0..n_claims);
                        if !list[c].is_empty() {
                            list[c].remove(0);
                        }
                    }
                    1 => list[rng.gen_range(0..n_claims)].push((rng.gen_range(64..320u64), rng.gen_range(0..5u32))),
                    2 => list.push(Vec::new()),
                    _ => {
                        let c = rng.gen_range(0..n_claims);
                        list[c].push((slot.1 - 1, 3)); // straddles the end of the slot
                    }
                }
            }
            let (a, b) = (check_tie_reads(slot, &groups, &list), check_tie_reads_ref(slot, &groups, &list));
            assert_eq!(a, b, "round {round}");
            if a.is_some() { accepted += 1 } else { refused += 1 }
        }
        assert!(accepted > 20 && refused > 20, "accepted {accepted} refused {refused}");
    }
}
