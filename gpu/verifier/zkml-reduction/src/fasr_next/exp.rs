//! LogUp* wide-exp, verifier side (spec v1.2.1 1.8, 2.6).
//!
//! Per head the dense exp claim `(r_e, v)` is split over the causal blocks
//! (`sum_b v_b = v`); each block runs one degree-4 DS (E2-E4) over its
//! committed `lo, hi, att` and the LS values `A = TabExp o lo`,
//! `Bz = Z0 o hi`, and emits the score claim `v5` (E5, spec v1.2.4 9.7 R-g).
//! The epilogue batches the `smax` claims (X0) and runs LogUp* in the
//! pre-combined form: `beta` first, then the roots of `Y_lo` and `Y_hi`
//! (X2-X3). The weight point of
//! every `lo` and `hi` tree is the block's own DS end point `rho_b`, drawn
//! after the block stack root (O-11).
//!
//! Block-local variables: the column bits first, then the row bits, so
//! element `x = r 2^nc + c`. The full matrix point is `(col bits, row bits)`.

use super::cast_exact::{
    CastClaim, CommitId, LayerStmt, NMIN, Pcs, ceil_log2, hides, open_y, zero_ext,
};
use super::field::{B, ChallengeField, canon, eq_eval};
use super::fs::{CTX_PUBLIC_TABLE, FsChain, absorb_ext, challenges, ext_bytes};
use super::site::{Site, UnitKind, check, dropped, reject};
use super::sumcheck::verify_rounds;
use super::tags::*;
use crate::matmul::EvalClaim;

/// Block DS degree: `eq * (1 - mm) * A * Bz`.
pub const EXP_DEGREE: usize = 4;
/// Block DS atoms: `lo, hi, att, A, Bz`; `smax_b~` follows in the frame.
pub const N_EXP_ATOMS: usize = 5;
/// Block stack slots `lo, hi, att, 0`.
pub const N_EXP_SLOTS: usize = 4;
/// `exp/batch` squeezes: `beta_a, beta_d, beta_att, nu_1, nu_2, nu_3`.
pub const N_EXP_BATCH: usize = 6;
/// Largest `D` bound the statement may name (`dmb = 32`).
pub const MAX_D_CAP: u64 = 1 << 32;
/// `CAUSAL_MASK_MAGNITUDE_LOG2`: E5 subtracts `2^26 mm~`.
pub const MASK_LOG2: u32 = 26;

/// The causal cover: `(nr, nc, row_lo)` per block. Block 0 is the square
/// `2^base`; block `k` holds rows `[2^(base+k-1), 2^(base+k))` and the
/// columns `[0, 2^(base+k))`.
pub fn cover(log_s: usize, depth: usize) -> Vec<(usize, usize, usize)> {
    let d = depth.min(log_s.saturating_sub(1));
    let base = log_s - d;
    let mut out = vec![(base, base, 0usize)];
    for k in 1..=d {
        let nr = base + k - 1;
        out.push((nr, nr + 1, 1usize << nr));
    }
    out
}

/// One layer's exp statement. `d[h][b][r]` is `D_b[r]` of head `h`.
#[derive(Clone, Debug)]
pub struct ExpLayer {
    pub log_s: usize,
    pub depth: usize,
    /// Live bits of `lo` (index into `TabExp`).
    pub lb: u32,
    /// Bits of `hi` (index into `Z0`).
    pub hb: u32,
    /// `OFF = 2^span`; `u = lo + 2^LB hi` spans `[0, 2^(span + 1))`.
    pub span: u32,
    /// `frac_bits` of the exp config: E5 scales by `2^-frac`.
    pub frac: u32,
    /// The public `denominator_ceiling`.
    pub max_d: u64,
    /// `TabExp`, `2^LB` base elements (public config; 1 copy shared by layers).
    pub tab: std::sync::Arc<[B]>,
    pub d: Vec<Vec<Vec<u64>>>,
}

impl ExpLayer {
    pub fn heads(&self) -> usize {
        self.d.len()
    }
    pub fn blocks(&self) -> Vec<(usize, usize, usize)> {
        cover(self.log_s, self.depth)
    }
    /// Block variables `nr + nc`.
    pub fn n_b(&self, b: usize) -> usize {
        let (nr, nc, _) = self.blocks()[b];
        nr + nc
    }
    /// Total blocks `NB` of the layer, heads times blocks per head.
    pub fn nb(&self) -> usize {
        self.heads() * self.blocks().len()
    }
    /// `smax` variables: `log2 S` row bits, then the head bits.
    pub fn n_smax(&self) -> usize {
        self.log_s + ceil_log2(self.heads())
    }
    /// `D` of head `h` in row order (the blocks partition the rows).
    pub fn d_rows(&self, h: usize) -> Vec<u64> {
        self.d[h].iter().flatten().copied().collect()
    }
    /// Statement screen before any challenge.
    pub fn screen(&self) -> Option<()> {
        let ok_bits = self.lb >= 1
            && self.lb <= 25
            && self.hb >= 1
            && self.span + 1 == self.lb + self.hb
            && self.span <= 62
            && self.frac <= 62;
        if !ok_bits || self.log_s < 1 || self.heads() == 0 || self.log_s > 30 {
            return reject(Site::Statement);
        }
        if self.tab.len() != 1usize << self.lb {
            return reject(Site::Statement);
        }
        let blocks = self.blocks();
        for (nr, nc, row_lo) in &blocks {
            // The smax sub-cube read needs row_lo aligned to 2^nr.
            if row_lo % (1usize << nr) != 0 || (1usize << nc) != row_lo + (1usize << nr) {
                return reject(Site::Statement);
            }
        }
        for dh in &self.d {
            if dh.len() != blocks.len() || dh.iter().zip(&blocks).any(|(r, b)| r.len() != 1 << b.0)
            {
                return reject(Site::Statement);
            }
        }
        let bad = |d: u64| d == 0 || d > self.max_d;
        if self.max_d > MAX_D_CAP || self.d.iter().flatten().flatten().any(|&d| bad(d)) {
            return reject(Site::ReqDenom);
        }
        Some(())
    }
}

/// The `TabExp` digest of `PD` row 10: `u8 0x01 || u32 LB || TabExp`, each
/// entry a canonical u64 LE, under the public-table context.
pub fn tab_exp_digest(lb: u32, tab: &[B]) -> [u8; 32] {
    let mut b = Vec::with_capacity(5 + 8 * tab.len());
    b.push(0x01);
    b.extend_from_slice(&lb.to_le_bytes());
    for &t in tab {
        b.extend_from_slice(&canon(t).to_le_bytes());
    }
    blake3::derive_key(CTX_PUBLIC_TABLE, &b)
}

/// `(sub_b, w_b)`: the block-local point of a full-matrix point and the
/// public weight `eq(fixed bits, pt)` of the block.
pub fn block_subpoint<C: ChallengeField>(
    log_s: usize,
    blk: (usize, usize, usize),
    pt: &[C],
) -> Option<(Vec<C>, C)> {
    let (nr, nc, row_lo) = blk;
    if pt.len() != 2 * log_s {
        return None;
    }
    let one = C::one();
    let mut sub = pt[..nc].to_vec();
    sub.extend_from_slice(&pt[log_s..log_s + nr]);
    let mut w = one;
    for &x in &pt[nc..log_s] {
        w *= one - x;
    }
    for (k, &x) in pt[log_s + nr..].iter().enumerate() {
        w *= if (row_lo >> (nr + k)) & 1 == 1 {
            x
        } else {
            one - x
        };
    }
    Some((sub, w))
}

/// MLE at `pt` of the block mask `mm(r, c) = [c > row_lo + r]`, by the
/// first differing bit from the top.
pub fn mask_mle<C: ChallengeField>(blk: (usize, usize, usize), pt: &[C]) -> C {
    let (nr, nc, row_lo) = blk;
    let one = C::one();
    let (mut prefix, mut acc) = (one, C::zero());
    for k in (0..nc).rev() {
        let y = pt[k];
        let x = if k < nr {
            pt[nc + k]
        } else if (row_lo >> k) & 1 == 1 {
            one
        } else {
            C::zero()
        };
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y);
    }
    acc
}

/// `sum_r eq(theta, r) D[r]`.
fn d_mle<C: ChallengeField>(theta: &[C], d: &[u64]) -> Option<C> {
    let t: Vec<B> = d.iter().map(|&v| B::from(v)).collect();
    super::field::table_mle(&t, theta)
}

/// The `smax` point of block `b` of head `h` at the block point `rho`.
pub fn smax_point<C: ChallengeField>(ex: &ExpLayer, h: usize, b: usize, rho: &[C]) -> Vec<C> {
    let (nr, nc, row_lo) = ex.blocks()[b];
    let bit = |v: usize, k: usize| {
        if (v >> k) & 1 == 1 {
            C::one()
        } else {
            C::zero()
        }
    };
    let mut pt = rho[nc..nc + nr].to_vec();
    pt.extend((nr..ex.log_s).map(|k| bit(row_lo, k)));
    pt.extend((0..ceil_log2(ex.heads())).map(|k| bit(h, k)));
    pt
}

/// One block's DS and finals `lo, hi, att, A, Bz, smax_b~`.
#[derive(Clone, Debug)]
pub struct ExpBlockProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

/// One head: the split `v_b` and its blocks.
#[derive(Clone, Debug)]
pub struct ExpHeadProof<C> {
    pub split: Vec<C>,
    pub blocks: Vec<ExpBlockProof<C>>,
}

/// The exp part of the epilogue.
#[derive(Clone, Debug)]
pub struct ExpEpiProof<C> {
    /// X0: the `smax` batch DS and its final `smax~(rho_s)`.
    pub x0_rounds: Vec<Vec<C>>,
    pub x0_final: C,
    /// X3: roots of `Y_lo`, then `Y_hi`.
    pub y_lo_root: [u8; 32],
    pub y_hi_root: [u8; 32],
    /// X6: the `k` slot values of `Y_lo` at `zeta(LB)`, `Y_hi` at `zeta(HB)`.
    pub y_lo_zeta: Vec<C>,
    pub y_hi_zeta: Vec<C>,
    /// X7: the `TabExp` DS, its final `Y_lo~(rho_T)` and its slot values.
    pub tab_rounds: Vec<Vec<C>>,
    pub tab_final: C,
    pub y_lo_rho: Vec<C>,
    /// X7: the slot values of `Y_hi` at the zero point.
    pub y_hi_zero: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct ExpProof<C> {
    pub heads: Vec<ExpHeadProof<C>>,
    pub epi: ExpEpiProof<C>,
}

/// What a block leaves for the epilogue.
#[derive(Clone, Debug)]
pub struct BlockOut<C> {
    pub rho: Vec<C>,
    pub lo: C,
    pub hi: C,
    pub a: C,
    pub bz: C,
    pub smax: C,
}

/// The caller's binder of one block's E5 claim, run on the chain right
/// after E5 (spec 9.7 R-f (1): that block's scores matmul).
pub type BlockHook<'a, C> = &'a mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain) -> Option<()>;

/// E1-E6 of head `h`; returns the block outputs and the score claims.
pub fn verify_exp_head<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    h: usize,
    cl: &CastClaim<C>,
    hp: &ExpHeadProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<(Vec<BlockOut<C>>, Vec<EvalClaim<C>>)> {
    verify_exp_head_hooked(ex, policy, h, cl, hp, ch, pcs, &mut |_, _, _| Some(()))
}

/// [`verify_exp_head`] with the block binder `after` in place.
#[allow(clippy::too_many_arguments)]
pub fn verify_exp_head_hooked<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    h: usize,
    cl: &CastClaim<C>,
    hp: &ExpHeadProof<C>,
    ch: &mut F,
    pcs: &mut P,
    after: BlockHook<'_, C>,
) -> Option<(Vec<BlockOut<C>>, Vec<EvalClaim<C>>)> {
    let blocks = ex.blocks();
    if hp.split.len() != blocks.len() || hp.blocks.len() != blocks.len() {
        return reject(Site::ProofShape);
    }
    // Z2-A1 (C1b, part 10): the clear exp split passes at 0xF5 only while on CLEAR_AT_C1B.
    if !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::ExpSplit, "exp split") {
        return reject(Site::Statement);
    }
    // E1: the claim, the split, and the split sum.
    if !dropped(UnitKind::Exp, h) {
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(EXP_CLAIM, &cb);
        absorb_ext(ch, EXP_SPLIT, &hp.split);
    }
    let total = hp.split.iter().fold(C::zero(), |a, &v| a + v);
    check(Site::ExpSplit, total == cl.y)?;
    let two_lb = C::from(1u64 << ex.lb);
    let off = super::requant::pow2::<C>(ex.span as i64);
    let inv2f = super::requant::pow2::<C>(-(ex.frac as i64));
    let m26 = super::requant::pow2::<C>(MASK_LOG2 as i64);
    let mut outs = Vec::with_capacity(blocks.len());
    let mut scores = Vec::with_capacity(blocks.len());
    for (b, (&blk, bp)) in blocks.iter().zip(&hp.blocks).enumerate() {
        let (nr, nc, _) = blk;
        let n = nr + nc;
        // E2: theta_b, tau_b, then the 6 batch coefficients.
        let theta: Vec<C> = challenges(ch, SC_ROW_POINT, nr);
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, N_EXP_BATCH);
        let (ba, bd, batt, n1, n2, n3) = (bt[0], bt[1], bt[2], bt[3], bt[4], bt[5]);
        // E3: the claim from the split part, D_b and the att row sums.
        let claim = ba * hp.split[b] + bd * d_mle(&theta, &ex.d[h][b])? + batt;
        let (rho, fin) = verify_rounds(claim, n, EXP_DEGREE, &bp.rounds, ch)?;
        if bp.finals.len() != N_EXP_ATOMS + 1 {
            return reject(Site::ProofShape);
        }
        // E4: the finals in one frame, smax_b~ last.
        absorb_ext(ch, SC_FINALS, &bp.finals);
        let f = &bp.finals;
        let (lo, hi, att, a, bz, sm) = (f[0], f[1], f[2], f[3], f[4], f[5]);
        let (sub, w) = block_subpoint(ex.log_s, blk, &cl.r_out)?;
        let wb = w * eq_eval(&sub, &rho)?;
        let eqr = eq_eval(&theta, &rho[nc..])?;
        let mm = mask_mle(blk, &rho);
        let one = C::one();
        let want = (ba * wb + bd * eqr) * (one - mm) * a * bz
            + batt * eqr * att
            + eq_eval(&tau, &rho)?
                * (n1 * att * (lo + two_lb * hi) + n2 * att * mm + n3 * (att * att - att));
        check(Site::ExpFinal, want == fin)?;
        let vals = [lo, hi, att, C::zero()];
        let id = CommitId::ExpBlock(h, b);
        open_all(id, policy, &rho, &vals, ch, pcs, Site::ExpOpen)?;
        // E5: v5, the masked scaled block MLE; E6 is the BlockOut below.
        let bracket = sm - lo - two_lb * hi + off * mm;
        let score = EvalClaim {
            point: rho.clone(),
            value: bracket * inv2f - m26 * mm,
        };
        after(b, &score, ch)?;
        scores.push(score);
        outs.push(BlockOut {
            rho,
            lo,
            hi,
            a,
            bz,
            smax: sm,
        });
    }
    Some((outs, scores))
}

/// `sum_j eq(s, j) v_j` over `2^s.len()` slots (missing slots are 0).
pub fn slot_combine<C: ChallengeField>(s: &[C], v: &[C]) -> C {
    let mut acc = C::zero();
    for (j, &vj) in v.iter().enumerate() {
        let mut e = C::one();
        for (b, &sb) in s.iter().enumerate() {
            e *= if (j >> b) & 1 == 1 { sb } else { C::one() - sb };
        }
        acc += e * vj;
    }
    acc
}

/// Open every slot of a stack at `rho` (`a = sigma`).
pub fn open_all<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    let sigma = ceil_log2(vals.len());
    let s: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma);
    let value = slot_combine(&s, vals);
    let mut pt = rho.to_vec();
    pt.extend_from_slice(&s);
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(rho.len() + sigma)));
    check(site, pcs.open(id, hides(id, policy), &pt, value))
}

/// X6 for one block stack at `zeta`: `J = {lo, hi}`, `a = 1`, `pre = 0`.
pub fn open_lo_hi<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    zeta: &[C],
    lo: C,
    hi: C,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let s = C::challenge(ch, SC_SLOT_POINT);
    let value = (C::one() - s) * lo + s * hi;
    let mut pt = zeta.to_vec();
    pt.push(s);
    pt.push(C::zero());
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(zeta.len() + 2)));
    check(
        Site::ExpZetaOpen,
        pcs.open(id, hides(id, policy), &pt, value),
    )
}

/// X0: batch the `smax` claims of every block and open `smax` once.
pub fn verify_smax<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    policy: u8,
    outs: &[Vec<BlockOut<C>>],
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let nb = ex.blocks().len();
    let alpha: Vec<C> = challenges(ch, SC_CLAIM_BATCH, ex.nb());
    let mut claim = C::zero();
    let mut pts = Vec::with_capacity(ex.nb());
    for (h, ho) in outs.iter().enumerate() {
        for (b, bo) in ho.iter().enumerate() {
            claim += alpha[h * nb + b] * bo.smax;
            pts.push(smax_point(ex, h, b, &bo.rho));
        }
    }
    let n = ex.n_smax();
    let (rho, fin) = verify_rounds(claim, n, 2, &ep.x0_rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &[ep.x0_final]);
    let mut g = C::zero();
    for (a, p) in alpha.iter().zip(&pts) {
        g += *a * eq_eval(p, &rho)?;
    }
    check(Site::SmaxFinal, fin == ep.x0_final * g)?;
    let mut pt = rho;
    pt.extend(std::iter::repeat_n(C::zero(), NMIN.saturating_sub(n)));
    let id = CommitId::Smax;
    check(
        Site::SmaxOpen,
        pcs.open(id, hides(id, policy), &pt, ep.x0_final),
    )
}

/// `Y~ = sum_c X^c v_c` of one `E` vector's `k` slot values.
pub fn combine_one<C: ChallengeField>(v: &[C]) -> Option<C> {
    if v.len() != C::DEGREE {
        return reject(Site::ProofShape);
    }
    Some(
        v.iter()
            .enumerate()
            .fold(C::zero(), |a, (i, &x)| a + C::basis(i) * x),
    )
}

/// X7: `<TabExp, Y_lo> = sum_b beta_lo_b A_b` over `LB` variables.
pub fn verify_tab_ip<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    st: &LayerStmt,
    claim: C,
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    let m = ex.lb as usize;
    let (rho, fin) = verify_rounds(claim, m, 2, &ep.tab_rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &[ep.tab_final]);
    let t = super::field::table_mle::<C>(&ex.tab, &rho)?;
    check(Site::ExpIpFinal, fin == t * ep.tab_final)?;
    absorb_ext(ch, SC_SLOT_VALS, &ep.y_lo_rho);
    check(
        Site::ExpIpSlotCombine,
        combine_one(&ep.y_lo_rho)? == ep.tab_final,
    )?;
    open_y(
        CommitId::YLo,
        st,
        &rho,
        &ep.y_lo_rho,
        ch,
        pcs,
        Site::ExpYOpen,
    )
}

/// X7 end: `<Z0, Y_hi> = Y_hi[0] = sum_b beta_hi_b Bz_b`, by an opening at
/// the all-zero point.
pub fn verify_hi_zero<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    ex: &ExpLayer,
    st: &LayerStmt,
    want: C,
    ep: &ExpEpiProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<()> {
    absorb_ext(ch, SC_SLOT_VALS, &ep.y_hi_zero);
    check(Site::ExpHiZero, combine_one(&ep.y_hi_zero)? == want)?;
    let zero = vec![C::zero(); ex.hb as usize];
    open_y(
        CommitId::YHi,
        st,
        &zero,
        &ep.y_hi_zero,
        ch,
        pcs,
        Site::ExpYOpen,
    )
}
