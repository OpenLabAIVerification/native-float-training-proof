//! Second-author references for the layer epilogue and the requant screen,
//! from the spec v1.2.2 text only: the X7 inner-product weights (9.5), the
//! X6 opening order (1.8.3, 2.6), the H-7 per-slot budgets (1.4) and the
//! form-H parameter and denominator screen (1.7.1, 9.1).

use super::fs::Chain;
use super::{add_mod, inv_mod, mul_mod, sub_mod, to_field, P, RT, WB};

// ---------------------------------------------------------------------------
// GF(p^2) = GF(p)[X] / (X^2 - 7) (9.1 field id 0x474C0207).

pub const NONRES: u64 = 7;
pub const K2: usize = 2;
pub const NMIN: usize = 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct E2(pub [u64; 2]);

impl E2 {
    pub const ZERO: E2 = E2([0, 0]);
    pub const ONE: E2 = E2([1, 0]);
    /// The generator `X`.
    pub const X: E2 = E2([0, 1]);

    pub fn base(b: u64) -> E2 {
        E2([b % P, 0])
    }
    pub fn add(self, o: E2) -> E2 {
        E2([add_mod(self.0[0], o.0[0]), add_mod(self.0[1], o.0[1])])
    }
    pub fn sub(self, o: E2) -> E2 {
        E2([sub_mod(self.0[0], o.0[0]), sub_mod(self.0[1], o.0[1])])
    }
    pub fn mul(self, o: E2) -> E2 {
        let (a, b) = (self.0, o.0);
        let c0 = add_mod(mul_mod(a[0], b[0]), mul_mod(NONRES, mul_mod(a[1], b[1])));
        let c1 = add_mod(mul_mod(a[0], b[1]), mul_mod(a[1], b[0]));
        E2([c0, c1])
    }
    pub fn scale(self, s: u64) -> E2 {
        E2([mul_mod(self.0[0], s), mul_mod(self.0[1], s)])
    }
    /// Canonical LE bytes: `c0 ++ c1` (9.1).
    pub fn bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.0[0].to_le_bytes());
        b[8..].copy_from_slice(&self.0[1].to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8]) -> Option<E2> {
        let c0 = u64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
        let c1 = u64::from_le_bytes(b.get(8..16)?.try_into().ok()?);
        (c0 < P && c1 < P).then_some(E2([c0, c1]))
    }
}

/// `eq(r, x)` for every `x`; variable 0 is the lowest index bit (1.5).
pub fn eq_ext(r: &[E2]) -> Vec<E2> {
    let mut e = vec![E2::ONE];
    for (i, &ri) in r.iter().enumerate() {
        let mut next = vec![E2::ZERO; e.len() * 2];
        for (x, &v) in e.iter().enumerate() {
            next[x] = v.mul(E2::ONE.sub(ri));
            next[x | (1 << i)] = v.mul(ri);
        }
        e = next;
    }
    e
}

/// MLE of an `E`-valued vector at `r`.
pub fn mle(t: &[E2], r: &[E2]) -> E2 {
    assert_eq!(t.len(), 1 << r.len(), "a table of 2^n entries");
    eq_ext(r).iter().zip(t).fold(E2::ZERO, |a, (e, v)| a.add(e.mul(*v)))
}

/// MLE of a base-field column at `r`.
pub fn mle_base(t: &[u64], r: &[E2]) -> E2 {
    let v: Vec<E2> = t.iter().map(|&x| E2::base(x)).collect();
    mle(&v, r)
}

/// `s(r)` from `s(0), .., s(d)` by Lagrange interpolation on `{0..d}`.
pub fn interp(evals: &[E2], r: E2) -> E2 {
    let d = evals.len();
    let mut acc = E2::ZERO;
    for (j, &ej) in evals.iter().enumerate() {
        let (mut num, mut den) = (E2::ONE, 1u64);
        for m in 0..d {
            if m != j {
                num = num.mul(r.sub(E2::base(m as u64)));
                den = mul_mod(den, to_field(j as i128 - m as i128));
            }
        }
        acc = acc.add(ej.mul(num).scale(inv_mod(den)));
    }
    acc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsRefuse {
    /// Round count or a round of the wrong length (O-5).
    Shape,
    /// `s_i(0) + s_i(1) != claim_i` at round `i`.
    RoundSum(usize),
    /// `F(rho) != claim_n`.
    Final,
}

/// Replays DS rounds (1.5.2): checks each round sum, returns `claim_n`.
pub fn ds_replay(claim: E2, rounds: &[Vec<E2>], chals: &[E2], d: usize) -> Result<E2, DsRefuse> {
    if rounds.len() != chals.len() || rounds.iter().any(|s| s.len() != d + 1) {
        return Err(DsRefuse::Shape);
    }
    let mut c = claim;
    for (i, (s, &r)) in rounds.iter().zip(chals).enumerate() {
        if s[0].add(s[1]) != c {
            return Err(DsRefuse::RoundSum(i));
        }
        c = interp(s, r);
    }
    Ok(c)
}

// ---------------------------------------------------------------------------
// X7: the `ls/ip_batch` coefficients and the per-type inner-product DS (9.5).

/// `eps_i` per cast instance (all `NC`, table order), then `eps', eps'',
/// eps''', eps''''`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IpCoeffs {
    pub eps: Vec<E2>,
    pub e1: E2,
    pub e2: E2,
    pub e3: E2,
    pub e4: E2,
}

impl IpCoeffs {
    /// Splits the `NC + 4` squeezes of `ls/ip_batch` in draw order.
    pub fn split(sq: &[E2], nc: usize) -> Option<IpCoeffs> {
        if sq.len() != nc + 4 {
            return None;
        }
        let t = &sq[nc..];
        Some(IpCoeffs { eps: sq[..nc].to_vec(), e1: t[0], e2: t[1], e3: t[2], e4: t[3] })
    }
}

/// One cast instance as X7 sees it.
#[derive(Clone, Debug)]
pub struct IpInst {
    /// Index in table order over ALL cast instances (selects `eps_i`).
    pub global: usize,
    pub sat: bool,
    pub f: u32,
    /// `L, H, SP, SN, VAL` as field elements, one entry per code.
    pub cols: [Vec<u64>; 5],
}

/// The sink of one instance (1.6.4 C7): `L~, H~, SP~, SN~` at `rho_D` (the
/// C4 finals) and the out claim value `y`.
#[derive(Clone, Copy, Debug)]
pub struct IpSink {
    pub l: E2,
    pub h: E2,
    pub sp: E2,
    pub sn: E2,
    pub y: E2,
}

/// Table-side weights of `Y1_i` and `Y2_i`:
/// `eps_i (L + eps' H + [sat] (eps'' SP + eps''' SN))` and `eps_i eps'''' VAL`.
pub fn x7_weights(c: &IpCoeffs, i: &IpInst) -> (Vec<E2>, Vec<E2>) {
    let ei = c.eps[i.global];
    let [l, h, sp, sn, val] = &i.cols;
    let w1 = (0..l.len())
        .map(|j| {
            let mut t = E2::base(l[j]).add(c.e1.scale(h[j]));
            if i.sat {
                t = t.add(c.e2.scale(sp[j])).add(c.e3.scale(sn[j]));
            }
            ei.mul(t)
        })
        .collect();
    let w2 = val.iter().map(|&v| ei.mul(c.e4).scale(v)).collect();
    (w1, w2)
}

/// Right side: `sum_i eps_i [L~ + eps' H~ + [sat] (eps'' SP~ + eps''' SN~)
/// + eps'''' 2^f y]`.
pub fn x7_rhs(c: &IpCoeffs, insts: &[(&IpInst, IpSink)]) -> E2 {
    insts.iter().fold(E2::ZERO, |acc, (i, s)| {
        let mut t = s.l.add(c.e1.mul(s.h));
        if i.sat {
            t = t.add(c.e2.mul(s.sp)).add(c.e3.mul(s.sn));
        }
        t = t.add(c.e4.mul(s.y).scale(to_field(1i128 << i.f)));
        acc.add(c.eps[i.global].mul(t))
    })
}

/// `F(rho)` from the DS finals `Y1_0, Y2_0, Y1_1, ..` (slot order).
pub fn x7_final(c: &IpCoeffs, insts: &[&IpInst], rho: &[E2], finals: &[E2]) -> Option<E2> {
    if finals.len() != 2 * insts.len() {
        return None;
    }
    let mut acc = E2::ZERO;
    for (k, i) in insts.iter().enumerate() {
        let (w1, w2) = x7_weights(c, i);
        acc = acc.add(mle(&w1, rho).mul(finals[2 * k])).add(mle(&w2, rho).mul(finals[2 * k + 1]));
    }
    Some(acc)
}

/// Left side on the hypercube: `sum_i <w1_i, Y1_i> + <w2_i, Y2_i>`.
pub fn x7_lhs(c: &IpCoeffs, insts: &[&IpInst], y1: &[Vec<E2>], y2: &[Vec<E2>]) -> E2 {
    let dot = |a: &[E2], b: &[E2]| a.iter().zip(b).fold(E2::ZERO, |s, (x, y)| s.add(x.mul(*y)));
    insts.iter().enumerate().fold(E2::ZERO, |acc, (k, i)| {
        let (w1, w2) = x7_weights(c, i);
        acc.add(dot(&w1, &y1[k])).add(dot(&w2, &y2[k]))
    })
}

/// The whole X7 DS of one type: claim, rounds of degree 2, final check.
pub fn x7_check(
    c: &IpCoeffs,
    insts: &[(&IpInst, IpSink)],
    rounds: &[Vec<E2>],
    chals: &[E2],
    finals: &[E2],
) -> Result<(), DsRefuse> {
    let end = ds_replay(x7_rhs(c, insts), rounds, chals, 2)?;
    let only: Vec<&IpInst> = insts.iter().map(|(i, _)| *i).collect();
    let f = x7_final(c, &only, chals, finals).ok_or(DsRefuse::Shape)?;
    if f != end {
        return Err(DsRefuse::Final);
    }
    Ok(())
}

/// `Y~(rho) = sum_coord X^coord v_coord` for one `E` vector (1.5.1).
pub fn recombine(coords: &[E2]) -> E2 {
    assert_eq!(coords.len(), K2);
    coords[0].add(E2::X.mul(coords[1]))
}

// ---------------------------------------------------------------------------
// X6: the opening order after each epilogue FT batch (1.8.3, 2.6).

pub const TYPE_FP8: u8 = 0x01;
pub const TYPE_BF16: u8 = 0x02;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Item {
    Code(usize),
    Exp { h: usize, b: usize },
    Mr,
    YFp8,
    YBf16,
    YLo,
    YHi,
}

/// What the epilogue of one layer holds.
#[derive(Clone, Debug, Default)]
pub struct EpiShape {
    /// Depth `n` of each cast instance, in table order.
    pub cast_depths: Vec<usize>,
    /// `(h, b, n_b)` of each exp block in table order (h, then b).
    pub exp_blocks: Vec<(usize, usize, usize)>,
    pub fp8: bool,
    pub bf16: bool,
    /// `LB`, `HB` when the layer has exp blocks.
    pub lb: Option<usize>,
    pub hb: Option<usize>,
    pub rt: u32,
}

/// Table depth of a cast type: 8 (fp8) or 16 (bf16).
pub fn y_depth(ty: u8) -> usize {
    if ty == TYPE_FP8 { 8 } else { 16 }
}

/// Depths of the epilogue FT batches, increasing (B-1, X5).
pub fn batch_depths(s: &EpiShape) -> Vec<usize> {
    let mut d: Vec<usize> = s.cast_depths.clone();
    d.extend(s.exp_blocks.iter().map(|b| b.2));
    if s.fp8 {
        d.push(8);
    }
    if s.bf16 {
        d.push(16);
    }
    d.extend(s.lb);
    d.extend(s.hb);
    d.push(s.rt as usize + 1);
    d.sort_unstable();
    d.dedup();
    d
}

/// Openings after the batch of depth `n`: `C_n`, exp stacks (h, then b),
/// `M_R`, then fp8 `Y`, bf16 `Y`, `Y_lo`, `Y_hi`; each only at its depth.
pub fn x6_order(s: &EpiShape, n: usize) -> Vec<Item> {
    let mut v = Vec::new();
    if s.cast_depths.contains(&n) {
        v.push(Item::Code(n));
    }
    let mut ex: Vec<(usize, usize)> =
        s.exp_blocks.iter().filter(|b| b.2 == n).map(|b| (b.0, b.1)).collect();
    ex.sort_unstable();
    v.extend(ex.into_iter().map(|(h, b)| Item::Exp { h, b }));
    if n == s.rt as usize + 1 {
        v.push(Item::Mr);
    }
    if s.fp8 && n == 8 {
        v.push(Item::YFp8);
    }
    if s.bf16 && n == 16 {
        v.push(Item::YBf16);
    }
    if s.lb == Some(n) {
        v.push(Item::YLo);
    }
    if s.hb == Some(n) {
        v.push(Item::YHi);
    }
    v
}

/// Every epilogue opening in order: X6 per batch, then the X7 openings
/// (`Y_lo` after the TabExp DS, fp8 `Y`, bf16 `Y`, `Y_hi` at the zero point).
pub fn epilogue_openings(s: &EpiShape) -> Vec<Item> {
    let mut v: Vec<Item> = batch_depths(s).into_iter().flat_map(|n| x6_order(s, n)).collect();
    if s.lb.is_some() {
        v.push(Item::YLo);
    }
    if s.fp8 {
        v.push(Item::YFp8);
    }
    if s.bf16 {
        v.push(Item::YBf16);
    }
    if s.hb.is_some() {
        v.push(Item::YHi);
    }
    v
}

/// `ceil(log2 s)`, 0 for `s <= 1`.
pub fn clog2(s: usize) -> usize {
    if s <= 1 { 0 } else { (usize::BITS - (s - 1).leading_zeros()) as usize }
}

/// Opening point length with H-2b: `max(NMIN, n + sigma)`.
pub fn point_len(n: usize, slots: usize) -> usize {
    (n + clog2(slots)).max(NMIN)
}

/// Transcript events of one X6 or X7 opening under an oracle PCS:
/// `sc/slot_vals` (Y stacks only), then `a` x `sc/slot_point`.
pub fn opening_events(has_slot_vals: bool, a: usize) -> Vec<&'static str> {
    let mut v = Vec::new();
    if has_slot_vals {
        v.push("sc/slot_vals");
    }
    v.extend(std::iter::repeat("sc/slot_point").take(a));
    v
}

// ---------------------------------------------------------------------------
// X6 digest KAT stub (Q9): one batch's opening order as the transcript sees
// it, with a stub root in place of each Ligero opening (C2).

/// Stub root of commitment `id`: `u32 id` LE repeated 8 times.
pub fn x6_stub_root(id: u32) -> [u8; 32] {
    let mut r = [0u8; 32];
    for k in 0..8 {
        r[4 * k..4 * k + 4].copy_from_slice(&id.to_le_bytes());
    }
    r
}

/// The chain after one opening of a stub run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubStep {
    pub id: u32,
    pub a: usize,
    /// Coordinates of the first `sc/slot_point`, if `a > 0`.
    pub first: Option<Vec<u64>>,
    pub state: [u8; 32],
    pub idx: u64,
}

/// Per item in the given order: `a` x `sc/slot_point` (`k` coordinates),
/// then one `ligero/root` absorb of the stub root. `id_a` gives `(id, a)`;
/// `None` refuses the run (an item that sends `slot_vals` is not stubbed).
pub fn x6_stub_run(
    ch: &mut Chain,
    items: &[Item],
    k: u32,
    id_a: impl Fn(&Item) -> Option<(u32, usize)>,
) -> Option<Vec<StubStep>> {
    let mut out = Vec::new();
    for it in items {
        let (id, a) = id_a(it)?;
        let mut first = None;
        for _ in 0..a {
            let c = ch.squeeze_coords("sc/slot_point", k).ok()?;
            first.get_or_insert(c);
        }
        ch.absorb("ligero/root", &x6_stub_root(id)).ok()?;
        out.push(StubStep { id, a, first, state: ch.digest(), idx: ch.idx() });
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// H-7: per-slot evaluation budget of a hiding commitment (1.4).

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Commit {
    /// Cast stack of cast instance `i` (table order).
    Cast(usize),
    /// Code stack `C_n`.
    Code(usize),
    Mr,
    /// Cast `Y` stack of a type.
    Y(u8),
    /// Requant stack of head `h`.
    Req(usize),
    Exp { h: usize, b: usize },
    Smax,
    YLo,
    YHi,
}

/// One cast instance as H-7 sees it.
#[derive(Clone, Copy, Debug)]
pub struct CastDesc {
    pub ty: u8,
    pub f: u32,
    pub sat: bool,
    pub committed_w: bool,
    pub n: usize,
}

impl CastDesc {
    /// Leg widths in leg order `g1, g2` (`R`), then `g3` (`Wb`) if saturable.
    pub fn legs(&self) -> Vec<u32> {
        let r = if self.ty == TYPE_FP8 { self.f + 6 } else { 55 };
        let mut v = vec![r, r];
        if self.sat {
            v.push(WB);
        }
        v
    }
}

/// The layer as H-7 sees it.
#[derive(Clone, Debug, Default)]
pub struct LayerDesc {
    pub rt: u32,
    pub casts: Vec<CastDesc>,
    /// `n` per requant head.
    pub reqs: Vec<usize>,
    /// `(h, b, n_b)` per exp block.
    pub exp: Vec<(usize, usize, usize)>,
    /// `(log2(S H), NB)` of `smax`.
    pub smax: Option<(usize, usize)>,
    pub lb: Option<usize>,
    pub hb: Option<usize>,
}

/// Public DS degrees (1.4: 1.6.4, 1.7.2 Q3, 1.8.2 E3, 1.8.3 X0, X7).
pub const DEG_CAST: usize = 2;
pub const DEG_CAST_SAT: usize = 3;
pub const DEG_REQ: usize = 3;
pub const DEG_EXP: usize = 4;
pub const DEG_X0: usize = 2;
pub const DEG_X7: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub commit: Commit,
    pub slot: usize,
    pub n_s: usize,
    pub m_s: usize,
    /// `|D_s|`, the DS instances with this slot as an atom.
    pub d_s: usize,
    /// `sum_{i in D_s} d_i`.
    pub deg_sum: usize,
}

impl Budget {
    /// `k (m_s + n_s sum_{i in D_s} d_i)`, `k` the extension degree.
    pub fn need(&self, k: usize) -> u128 {
        k as u128 * (self.m_s as u128 + self.n_s as u128 * self.deg_sum as u128)
    }
    /// `need(k) < 2^(n_s)`.
    pub fn ok(&self, k: usize) -> bool {
        self.n_s >= 127 || self.need(k) < 1u128 << self.n_s
    }
}

/// Limbs of a leg of width `b`: `ceil(b / RT)`.
pub fn n_limbs(b: u32, rt: u32) -> usize {
    b.div_ceil(rt) as usize
}

/// Hiding class (1.4): the requant stack is `private && acts`, every other
/// v1 commitment `private` alone; `private` = bit 0 or bit 1.
pub fn hides(c: Commit, policy: u8) -> bool {
    let private = policy & 0b011 != 0;
    let acts = policy & 0b100 != 0;
    match c {
        Commit::Req(_) => private && acts,
        _ => private,
    }
}

/// Every non-zero slot of every v1 commitment of the layer, with
/// `(n_s, m_s, D_s)` by the 1.4 counting rule; `degs` lists `d_i` over `D_s`.
pub fn budgets(d: &LayerDesc, reps: usize) -> Vec<Budget> {
    let tree = 2 * reps;
    let mut out = Vec::new();
    let mut push = |commit, slot, n_s, m_s, degs: &[usize]| {
        let (d_s, deg_sum) = (degs.len(), degs.iter().sum());
        out.push(Budget { commit, slot, n_s, m_s, d_s, deg_sum })
    };
    for (i, c) in d.casts.iter().enumerate() {
        let legs = c.legs();
        let deg = if c.sat { DEG_CAST_SAT } else { DEG_CAST };
        let mut slot = 0;
        if c.committed_w {
            // final at rho_D; the top-limb tree of every leg reads w
            push(Commit::Cast(i), slot, c.n, 1 + tree * legs.len(), &[deg]);
            slot += 1;
        }
        for &b in &legs {
            for _ in 0..n_limbs(b, d.rt) - 1 {
                // final; own tree and the leg's top-limb tree
                push(Commit::Cast(i), slot, c.n, 1 + tree * 2, &[deg]);
                slot += 1;
            }
        }
    }
    let mut depths: Vec<usize> = d.casts.iter().map(|c| c.n).collect();
    depths.sort_unstable();
    depths.dedup();
    for &n in &depths {
        let at = d.casts.iter().filter(|c| c.n == n).count();
        for slot in 0..at {
            // one opening at zeta(n) and the c tree; c is no DS atom
            push(Commit::Code(n), slot, n, 1 + tree, &[]);
        }
    }
    for (h, &n) in d.reqs.iter().enumerate() {
        // sigma, m_lo, m_hi, A'_lo, B'_lo: trees that read each slot
        // (own, and the virtual A'_hi or B'_hi that contain it)
        for (slot, trees) in [2, 3, 3, 2, 2].into_iter().enumerate() {
            push(Commit::Req(h), slot, n, 1 + tree * trees, &[DEG_REQ]);
        }
    }
    for &(h, b, n_b) in &d.exp {
        // lo, hi: final at rho_b, zeta opening, own LS tree; att: final
        push(Commit::Exp { h, b }, 0, n_b, 2 + tree, &[DEG_EXP]);
        push(Commit::Exp { h, b }, 1, n_b, 2 + tree, &[DEG_EXP]);
        push(Commit::Exp { h, b }, 2, n_b, 1, &[DEG_EXP]);
    }
    if let Some((n, nb)) = d.smax {
        push(Commit::Smax, 0, n, nb + 1, &[DEG_X0]);
    }
    for ty in [TYPE_FP8, TYPE_BF16] {
        let ni = d.casts.iter().filter(|c| c.ty == ty).count();
        for slot in 0..2 * ni * K2 {
            // slot_vals at zeta(a) and at the IP end; the table tree
            push(Commit::Y(ty), slot, y_depth(ty), 2 + tree, &[DEG_X7]);
        }
    }
    if let Some(lb) = d.lb {
        for slot in 0..K2 {
            push(Commit::YLo, slot, lb, 2 + tree, &[DEG_X7]);
        }
    }
    if let Some(hb) = d.hb {
        for slot in 0..K2 {
            push(Commit::YHi, slot, hb, 2 + tree, &[]);
        }
    }
    push(Commit::Mr, 0, d.rt as usize + 1, 1 + tree, &[]);
    out
}

/// The first hiding slot that fails H-7 under `policy`, if any.
pub fn h7_refusal(d: &LayerDesc, policy: u8, k: usize, reps: usize) -> Option<Budget> {
    budgets(d, reps).into_iter().find(|b| hides(b.commit, policy) && !b.ok(k))
}

// ---------------------------------------------------------------------------
// Form-H screen (1.7.1 preconditions, 1.7.2 Q0, 9.1), before any challenge.

pub const REQ_FORM_H: u8 = 0x02;
pub const DMB_MAX: u32 = 32;
pub const V1_QB: u32 = 31;
pub const V1_DMB: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenRefuse {
    Form,
    Order,
    /// `split < qb` fails (the `qb - split` limb width would be `<= 0`).
    Qb,
    /// `split < dmb <= 32` fails.
    Dmb,
    /// A high limb wider than one range check (`qb, dmb <= 2 split`).
    LimbFit,
    NoWrap,
    /// The production pin `(qb, dmb, split) = (31, 32, RT)`.
    Pin,
    /// Some `D` outside `[1, 2^dmb]`.
    Denom,
}

/// `(2^qb - 1) 2^dmb + 2^(dmb-1) <= (p-1)/2`, exact (no overflow).
pub fn no_wrap(qb: u32, dmb: u32) -> bool {
    if dmb == 0 || qb + dmb > 64 {
        return false;
    }
    let y = ((1u128 << qb) - 1) * (1u128 << dmb) + (1u128 << (dmb - 1));
    y <= (P as u128 - 1) / 2
}

/// The parameter part: `split < qb`, `split < dmb <= 32`, limb fit, no-wrap.
pub fn screen_params(qb: u32, dmb: u32, split: u32) -> Result<(), ScreenRefuse> {
    if qb <= split {
        return Err(ScreenRefuse::Qb);
    }
    if dmb <= split || dmb > DMB_MAX {
        return Err(ScreenRefuse::Dmb);
    }
    if qb - split > split || dmb - split > split {
        return Err(ScreenRefuse::LimbFit);
    }
    if !no_wrap(qb, dmb) {
        return Err(ScreenRefuse::NoWrap);
    }
    Ok(())
}

/// The whole screen: enumerations, parameters, the pin, every `D`.
pub fn form_h_screen(
    form: u8,
    order: u8,
    qb: u32,
    dmb: u32,
    split: u32,
    pinned: bool,
    d: &[u64],
) -> Result<(), ScreenRefuse> {
    if form != REQ_FORM_H {
        return Err(ScreenRefuse::Form);
    }
    if order != 0x01 && order != 0x02 {
        return Err(ScreenRefuse::Order);
    }
    screen_params(qb, dmb, split)?;
    if pinned && (qb, dmb, split) != (V1_QB, V1_DMB, RT) {
        return Err(ScreenRefuse::Pin);
    }
    if d.iter().any(|&x| x == 0 || x > 1u64 << dmb) {
        return Err(ScreenRefuse::Denom);
    }
    Ok(())
}
