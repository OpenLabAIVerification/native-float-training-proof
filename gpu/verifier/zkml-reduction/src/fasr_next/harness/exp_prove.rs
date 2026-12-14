//! The harness prover's exp part (spec v1.2.1 1.8): E1-E4 per head, X0, the
//! pre-combined pushforwards and their openings. It computes every message
//! from ANY witness, so a forger feeds it a false one or sets a [`Cheat`].

use super::{Cheat, Oracle, TabIp, c2p_shift, eq_table, lift, mle, prove_rounds, prove_rounds_fit};
use crate::fasr_next::cast_exact::{C2P_EXP_Y, CastClaim, CommitId, ceil_log2};
use crate::fasr_next::exp::{self, ExpBlockProof, ExpEpiProof, ExpHeadProof, ExpLayer};
use crate::fasr_next::field::{B, ChallengeField, canon, embed};
use crate::fasr_next::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use crate::fasr_next::tags::*;
use crate::matmul::EvalClaim;

/// Where an order forger moves events (spec order is `Spec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpOrder {
    #[default]
    Spec,
    /// The block stack roots are absorbed after the body, not in P2.
    IndexRootLate,
    /// `Y_lo`, `Y_hi` roots are absorbed after `gamma_LS`.
    GammaBeforeY,
    /// Block 0's row point is drawn before `exp/split` is absorbed.
    RowPointBeforeSplit,
}

/// One block's witness: the committed `lo, hi, att` and the values `A`,
/// `Bz` the prover claims for `TabExp o lo` and `Z0 o hi`.
#[derive(Clone, Debug)]
pub struct ExpBlockWit {
    pub lo: Vec<u64>,
    pub hi: Vec<u64>,
    pub att: Vec<u64>,
    pub a: Vec<B>,
    pub bz: Vec<B>,
}

/// One head: `smax` per row (`S` entries) and its blocks.
#[derive(Clone, Debug)]
pub struct ExpHeadWit {
    pub smax: Vec<B>,
    pub blocks: Vec<ExpBlockWit>,
}

#[derive(Clone, Debug)]
pub struct ExpWitness {
    pub heads: Vec<ExpHeadWit>,
}

/// The public mask column of a block, element `r 2^nc + c`.
pub fn mask_col(blk: (usize, usize, usize)) -> Vec<B> {
    let (nr, nc, row_lo) = blk;
    (0..1usize << (nr + nc))
        .map(|x| B::from(((x & ((1 << nc) - 1)) > row_lo + (x >> nc)) as u64))
        .collect()
}

/// `e = (1 - mm) A Bz` of a block, from the witness.
pub fn block_e(blk: (usize, usize, usize), bw: &ExpBlockWit) -> Vec<B> {
    let one = B::from(1u64);
    mask_col(blk)
        .iter()
        .enumerate()
        .map(|(x, &m)| (one - m) * bw.a[x] * bw.bz[x])
        .collect()
}

/// The dense `S x S` exp matrix of a head, element `col + S row`.
pub fn dense_e(ex: &ExpLayer, hw: &ExpHeadWit) -> Vec<B> {
    let s = 1usize << ex.log_s;
    let mut out = vec![B::from(0u64); s * s];
    for (&blk, bw) in ex.blocks().iter().zip(&hw.blocks) {
        let (nr, nc, row_lo) = blk;
        let e = block_e(blk, bw);
        for r in 0..1usize << nr {
            for c in 0..1usize << nc {
                out[c + s * (row_lo + r)] = e[(r << nc) + c];
            }
        }
    }
    out
}

/// The layer's `smax` column, element `r + S h`, zero padded.
pub fn smax_column(ex: &ExpLayer, ew: &ExpWitness) -> Vec<B> {
    assert!(
        ew.heads.iter().all(|h| !h.smax.is_empty()),
        "Smax: the column is device-held (ZKML_SMAXDEV): it needs the device prover (dev_on, cuda_kernels, field_k3)"
    );
    let s = 1usize << ex.log_s;
    let mut col = vec![B::from(0u64); 1 << ex.n_smax()];
    for (h, hw) in ew.heads.iter().enumerate() {
        col[s * h..s * (h + 1)].copy_from_slice(&hw.smax);
    }
    col
}

/// E1-E4 of head `h`. Returns the proof and `rho_b` per block.
pub fn prove_exp_head<C: ChallengeField, F: FsChain>(
    ex: &ExpLayer,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
) -> (ExpHeadProof<C>, Vec<Vec<C>>) {
    prove_exp_head_hooked(ex, h, hw, cl, cheat, ch, &mut |_, _, _| {})
}

/// The E5 value the verifier derives from block finals `lo, hi, att, A,
/// Bz, smax_b~` at `rho` (spec 9.7 R-g).
pub fn v5_of<C: ChallengeField>(
    ex: &ExpLayer,
    blk: (usize, usize, usize),
    rho: &[C],
    f: &[C],
) -> C {
    let two_lb = C::from(1u64 << ex.lb);
    let off = crate::fasr_next::requant::pow2::<C>(ex.span as i64);
    let inv2f = crate::fasr_next::requant::pow2::<C>(-(ex.frac as i64));
    let m26 = crate::fasr_next::requant::pow2::<C>(exp::MASK_LOG2 as i64);
    let mm = exp::mask_mle(blk, rho);
    (f[5] - f[0] - two_lb * f[1] + off * mm) * inv2f - m26 * mm
}

/// [`prove_exp_head`] with the caller's block binder prover `after`, run
/// right after each block's E4 (spec 9.7 R-f (1)).
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_head_hooked<C: ChallengeField, F: FsChain>(
    ex: &ExpLayer,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> (ExpHeadProof<C>, Vec<Vec<C>>) {
    let blocks = ex.blocks();
    let nb = blocks.len();
    let mut split: Vec<C> = blocks
        .iter()
        .zip(&hw.blocks)
        .map(|(&blk, bw)| {
            let (sub, w) = exp::block_subpoint(ex.log_s, blk, &cl.r_out).unwrap();
            w * mle(&lift(&block_e(blk, bw)), &sub)
        })
        .collect();
    if let Some((hh, b, add)) = cheat.exp_split_add {
        if hh == h {
            split[b] += C::from(add);
            if cheat.exp_split_balance {
                split[(b + 1) % nb] -= C::from(add);
            }
        }
    }
    let drop = crate::fasr_next::site::dropped(crate::fasr_next::site::UnitKind::Exp, h);
    if !drop {
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(EXP_CLAIM, &cb);
    }
    let mut early = (cheat.exp_order == ExpOrder::RowPointBeforeSplit)
        .then(|| challenges::<C, F>(ch, SC_ROW_POINT, blocks[0].0));
    if !drop {
        absorb_ext(ch, EXP_SPLIT, &split);
    }
    let two_lb = C::from(1u64 << ex.lb);
    let mut out = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        let theta: Vec<C> = early
            .take()
            .unwrap_or_else(|| challenges(ch, SC_ROW_POINT, nr));
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, exp::N_EXP_BATCH);
        let (sub, w) = exp::block_subpoint(ex.log_s, blk, &cl.r_out).unwrap();
        let wt: Vec<C> = eq_table(&sub).into_iter().map(|v| v * w).collect();
        let et = eq_table(&theta);
        let eqr: Vec<C> = (0..1usize << n).map(|x| et[x >> nc]).collect();
        let mm = lift::<C>(&mask_col(blk));
        let omm: Vec<C> = mm.iter().map(|&m| C::one() - m).collect();
        let col = |v: &[u64]| v.iter().map(|&x| C::from(x)).collect::<Vec<C>>();
        let tabs = vec![
            wt,
            eqr,
            omm,
            lift(&bw.a),
            lift(&bw.bz),
            col(&bw.att),
            eq_table(&tau),
            col(&bw.lo),
            col(&bw.hi),
            mm,
        ];
        let fit = (cheat.exp_fit == Some((h, b))).then(|| {
            let d_b: Vec<B> = ex.d[h][b].iter().map(|&v| B::from(v)).collect();
            bt[0] * split[b] + bt[1] * mle(&lift(&d_b), &theta) + bt[2]
        });
        let f = move |v: &[C]| {
            let att = v[5];
            (bt[0] * v[0] + bt[1] * v[1]) * v[2] * v[3] * v[4]
                + bt[2] * v[1] * att
                + v[6]
                    * (bt[3] * att * (v[7] + two_lb * v[8])
                        + bt[4] * att * v[9]
                        + bt[5] * (att * att - att))
        };
        let (rounds, rho, fin) = if let Some(claim) = fit {
            prove_rounds_fit(tabs, exp::EXP_DEGREE, &f, claim, ch)
        } else {
            prove_rounds(tabs, exp::EXP_DEGREE, &f, ch)
        };
        assert!(!hw.smax.is_empty(), "Smax: the column is device-held (ZKML_SMAXDEV): it needs the device prover (dev_on, cuda_kernels, field_k3)");
        let sm_col = lift::<C>(&hw.smax[row_lo..row_lo + (1 << nr)]);
        let sm = mle(&sm_col, &rho[nc..]);
        let mut finals = vec![fin[7], fin[8], fin[5], fin[3], fin[4], sm];
        if cheat.exp_final_shift == Some((h, b)) {
            let d = C::from(7u64);
            finals[0] += d;
            finals[1] -= d * two_lb.inverse().unwrap();
        }
        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 2);
        let e5 = EvalClaim {
            point: rho.clone(),
            value: v5_of(ex, blk, &rho, &finals),
        };
        after(b, &e5, ch);
        out.push(ExpBlockProof { rounds, finals });
        rhos.push(rho);
    }
    (ExpHeadProof { split, blocks: out }, rhos)
}

/// X0: the `smax` batch DS over the committed column `col`. Returns its
/// rounds and final. With `fit` (the block `smax_b~` finals in table order)
/// the rounds meet the verifier's claim from them.
pub fn prove_smax<C: ChallengeField, F: FsChain>(
    ex: &ExpLayer,
    col: &[B],
    rhos: &[Vec<Vec<C>>],
    fit: Option<&[C]>,
    ch: &mut F,
) -> (Vec<Vec<C>>, C) {
    let alpha: Vec<C> = challenges(ch, SC_CLAIM_BATCH, ex.nb());
    let n = ex.n_smax();
    let mut g = vec![C::zero(); 1 << n];
    let mut k = 0;
    for (h, rh) in rhos.iter().enumerate() {
        for (b, rho) in rh.iter().enumerate() {
            let e = eq_table(&exp::smax_point(ex, h, b, rho));
            for (gx, ex) in g.iter_mut().zip(e) {
                *gx += alpha[k] * ex;
            }
            k += 1;
        }
    }
    let tabs = vec![lift(col), g];
    let f = |v: &[C]| v[0] * v[1];
    let (rounds, _rho, fin) = match fit {
        Some(sm) => {
            let claim = alpha.iter().zip(sm).fold(C::zero(), |a, (x, y)| a + *x * *y);
            prove_rounds_fit(tabs, 2, &f, claim, ch)
        }
        None => prove_rounds(tabs, 2, &f, ch),
    };
    absorb_ext(ch, SC_FINALS, &[fin[0]]);
    (rounds, fin[0])
}

/// The prover's exp epilogue state.
pub struct ExpEpi<C> {
    p: ExpEpiProof<C>,
    y_lo: Vec<C>,
    y_hi: Vec<C>,
    /// Per block (table order): the weight point and `beta_lo`, `beta_hi`.
    wpt: Vec<(Vec<C>, C, C)>,
    /// C2': `Y_lo`, `Y_hi` share 1 root (oracle 3), absorbed once.
    one_root: bool,
    /// [`Cheat::c2p_val_shift`] on oracle 3: the `Y_lo` values at `zeta`.
    shift: bool,
    /// [`Cheat::tab_ip`], the verifier's X7 `TabExp` claim, and the delta
    /// restoring the true `Y_lo` that `TabExp` keeps under [`TabIp::AdjCommit`].
    ip: TabIp,
    ip_claim: C,
    y_tree_delta: Option<(usize, C)>,
}

/// `(j, delta)` moving 1 entry of `y` so `<tab, y> = claim` (the first nonzero entry).
fn adjust_delta<C: ChallengeField>(tab: &[B], y: &[C], claim: C) -> (usize, C) {
    let ip = tab.iter().zip(y).fold(C::zero(), |a, (&t, &v)| a + v.mul_base(t));
    let j = tab.iter().position(|t| canon(*t) != 0).expect("a nonzero TabExp entry");
    (j, (claim - ip).mul_fast(C::from_base(tab[j]).inverse().unwrap()))
}

fn slot_vals<C: ChallengeField>(y: &[C], z: &[C]) -> Vec<C> {
    assert_eq!(y.len(), 1usize << z.len());
    let d = C::DEGREE;
    assert!(d <= 3);
    if z.is_empty() {
        return y[0].coords().into_iter().map(C::from_base).collect();
    }
    let m = z.len() / 2;
    let (lo, hi) = (eq_table(&z[..m]), eq_table(&z[m..]));
    let row_len = 1usize << m;
    let mut bufs: [Vec<B>; 3] = std::array::from_fn(|k| {
        if k < d { vec![B::from(0u64); row_len] } else { Vec::new() }
    });
    let mut out = vec![C::zero(); d];
    for (h, chunk) in y.chunks_exact(row_len).enumerate() {
        for (l, v) in chunk.iter().enumerate() {
            let cs = v.coords();
            for k in 0..d {
                bufs[k][l] = cs[k];
            }
        }
        let eh = hi[h];
        for k in 0..d {
            out[k] += eh.mul_fast(C::dot_base(&lo, &bufs[k]));
        }
    }
    out
}

impl<C: ChallengeField> ExpEpi<C> {
    pub fn new(x0_rounds: Vec<Vec<C>>, x0_final: C) -> Self {
        ExpEpi {
            p: ExpEpiProof {
                x0_rounds,
                x0_final,
                y_lo_root: [0; 32],
                y_hi_root: [0; 32],
                y_lo_zeta: Vec::new(),
                y_hi_zeta: Vec::new(),
                tab_rounds: Vec::new(),
                tab_final: C::zero(),
                y_lo_rho: Vec::new(),
                y_hi_zero: Vec::new(),
            },
            y_lo: Vec::new(),
            y_hi: Vec::new(),
            wpt: Vec::new(),
            one_root: false,
            shift: false,
            ip: TabIp::Spec,
            ip_claim: C::zero(),
            y_tree_delta: None,
        }
    }

    /// X3: `Y_lo = sum_b beta_lo_b lo_b*(eq_w)` and `Y_hi` likewise, then
    /// commit both (under `c2p` as 1 commitment, oracle 3). `beta` holds
    /// `beta_lo_b, beta_hi_b` per block; `a_fin` the block `A` finals.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_ys(
        &mut self,
        ex: &ExpLayer,
        ew: &ExpWitness,
        rhos: &[Vec<Vec<C>>],
        beta: &[C],
        a_fin: &[C],
        cheat: Cheat,
        c2p: bool,
        oracle: &mut Oracle,
    ) {
        self.ip = cheat.tab_ip;
        self.ip_claim = a_fin
            .iter()
            .enumerate()
            .fold(C::zero(), |acc, (k, a)| acc + beta[2 * k] * *a);
        let (ml, mh) = (1usize << ex.lb, 1usize << ex.hb);
        let mut y_lo = vec![C::zero(); ml];
        let mut y_hi = vec![C::zero(); mh];
        let mut k = 0;
        for (hw, rh) in ew.heads.iter().zip(rhos) {
            for (bw, rho) in hw.blocks.iter().zip(rh) {
                let w = if cheat.exp_weight_zero {
                    vec![C::zero(); rho.len()]
                } else {
                    rho.clone()
                };
                let (bl, bh) = (beta[2 * k], beta[2 * k + 1]);
                let m = w.len() / 2;
                let (e_lo, e_hi) = (eq_table(&w[..m]), eq_table(&w[m..]));
                let row_len = 1usize << m;
                let shift = cheat.exp_y_shift as usize;
                for (h_i, &eh) in e_hi.iter().enumerate() {
                    let base = h_i << m;
                    let eh_l = bl.mul_fast(eh);
                    let eh_h = bh.mul_fast(eh);
                    for (l_i, &el) in e_lo.iter().enumerate().take(row_len) {
                        let x = base + l_i;
                        let lo = bw.lo[x] as usize + shift;
                        y_lo[lo % ml] += eh_l.mul_fast(el);
                        y_hi[bw.hi[x] as usize % mh] += eh_h.mul_fast(el);
                    }
                }
                self.wpt.push((w, bl, bh));
                k += 1;
            }
        }
        if let Some((j, add, hi)) = cheat.exp_y_add {
            let y = if hi { &mut y_hi } else { &mut y_lo };
            y[j] += C::from(add);
        }
        if self.ip == TabIp::AdjCommit {
            let (j, delta) = adjust_delta(&ex.tab, &y_lo, self.ip_claim);
            y_lo[j] += delta;
            self.y_tree_delta = Some((j, -delta));
        }
        if c2p {
            let (lb, hb) = (ex.lb as usize, ex.hb as usize);
            let r = oracle.commit_multi_exp(&y_lo, lb, &y_hi, hb);
            (self.p.y_lo_root, self.p.y_hi_root) = (r, r);
        } else {
            self.p.y_lo_root = oracle.commit_coords(CommitId::YLo, &y_lo, ex.lb as usize);
            self.p.y_hi_root = oracle.commit_coords(CommitId::YHi, &y_hi, ex.hb as usize);
        }
        self.one_root = c2p;
        self.shift = cheat.c2p_val_shift == Some(C2P_EXP_Y);
        self.y_lo = y_lo;
        self.y_hi = y_hi;
    }

    pub fn absorb_roots<F: FsChain>(&self, ch: &mut F) {
        ch.absorb(LS_ROOT, &self.p.y_lo_root);
        if !self.one_root {
            ch.absorb(LS_ROOT, &self.p.y_hi_root);
        }
    }

    /// Borrowed witness-tree parameters `(idx, w, beta)` for streaming FT.
    pub(super) fn wit_params<'a>(
        &'a self,
        ew: &'a ExpWitness,
        h: usize,
        b: usize,
        hi: bool,
    ) -> (&'a [u64], &'a [C], C) {
        let nbh = ew.heads[0].blocks.len();
        let (w, bl, bh) = &self.wpt[h * nbh + b];
        let beta = if hi { *bh } else { *bl };
        let bw = &ew.heads[h].blocks[b];
        let idx = if hi { &bw.hi[..] } else { &bw.lo[..] };
        (idx, w, beta)
    }

    /// Borrowed table-tree numerator slice plus optional single-entry delta.
    pub(super) fn tab_src(&self, hi: bool) -> (&[C], Option<(usize, C)>) {
        if hi {
            (&self.y_hi, None)
        } else {
            (&self.y_lo, self.y_tree_delta)
        }
    }

    /// The `lo` or `hi` witness tree of block `(h, b)`.
    pub fn wit_tree(
        &self,
        ew: &ExpWitness,
        h: usize,
        b: usize,
        hi: bool,
        gamma: C,
    ) -> (Vec<C>, Vec<C>) {
        let (idx, w, beta) = self.wit_params(ew, h, b, hi);
        let p = eq_table(w).into_iter().map(|v| beta * v).collect();
        let q = idx.iter().map(|&i| gamma - embed::<C>(i as i128)).collect();
        (p, q)
    }

    /// The `TabExp` (on `Y_lo`) or `Z0` (on `Y_hi`) table tree.
    pub fn tab_tree(&self, hi: bool, gamma: C) -> (Vec<C>, Vec<C>) {
        let (y, adj) = self.tab_src(hi);
        let mut p = y.to_vec();
        if let Some((j, d)) = adj {
            p[j] += d;
        }
        let q = (0..p.len())
            .map(|j| gamma - embed::<C>(j as i128))
            .collect();
        (p, q)
    }

    /// X6: `Y_lo`, `Y_hi` at `zeta` when the batch has their depth.
    pub fn open_ys_at_zeta<F: FsChain>(&mut self, ex: &ExpLayer, d: usize, z: &[C], ch: &mut F) {
        for hi in [false, true] {
            let (dep, y) = if hi {
                (ex.hb, &self.y_hi)
            } else {
                (ex.lb, &self.y_lo)
            };
            if dep as usize != d {
                continue;
            }
            let mut sv = slot_vals(y, z);
            if self.shift && !hi {
                c2p_shift(&mut sv);
            }
            absorb_ext(ch, SC_SLOT_VALS, &sv);
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
            if hi {
                self.p.y_hi_zeta = sv;
            } else {
                self.p.y_lo_zeta = sv;
            }
        }
    }

    /// X7: the `TabExp` inner-product DS and the `Y_lo` opening.
    pub fn prove_tab_ip<F: FsChain>(&mut self, ex: &ExpLayer, ch: &mut F) {
        let adj = (self.ip == TabIp::AdjIp)
            .then(|| adjust_delta(&ex.tab, &self.y_lo, self.ip_claim));
        let y_at = |idx: usize| -> C {
            let mut v = self.y_lo[idx];
            if let Some((j, d)) = adj {
                if idx == j {
                    v += d;
                }
            }
            v
        };
        let n = ex.tab.len();
        let (rounds, rho, fin1) = if n <= 1 {
            (Vec::new(), Vec::new(), y_at(0))
        } else {
            let h = n / 2;
            let mut s = [C::zero(); 3];
            for x in 0..h {
                let (a0, a1) = (ex.tab[2 * x], ex.tab[2 * x + 1]);
                let a2 = a1 + a1 - a0;
                let (b0, b1) = (y_at(2 * x), y_at(2 * x + 1));
                let b2 = b1 + (b1 - b0);
                s[0] += b0.mul_base(a0);
                s[1] += b1.mul_base(a1);
                s[2] += b2.mul_base(a2);
            }
            let fit = self.ip == TabIp::Fit;
            if fit {
                let half = C::from(2u64).inverse().unwrap();
                let shift = (self.ip_claim - s[0] - s[1]).mul_fast(half);
                for v in &mut s {
                    *v += shift;
                }
            }
            absorb_ext(ch, SC_ROUND, &s);
            let r0 = C::challenge(ch, SC_CH);
            let next_claim = if fit {
                crate::fasr_next::field::interp_at(&s, r0).unwrap()
            } else {
                C::zero()
            };
            let mut t0 = Vec::with_capacity(h);
            let mut t1 = Vec::with_capacity(h);
            for x in 0..h {
                let (a0, a1) = (ex.tab[2 * x], ex.tab[2 * x + 1]);
                let (b0, b1) = (y_at(2 * x), y_at(2 * x + 1));
                t0.push(C::from_base(a0) + r0.mul_base(a1 - a0));
                t1.push(b0 + r0.mul_fast(b1 - b0));
            }
            let f = |v: &[C]| v[0].mul_fast(v[1]);
            let (rest_rounds, rest_rho, fin) = if fit {
                prove_rounds_fit(vec![t0, t1], 2, &f, next_claim, ch)
            } else {
                prove_rounds(vec![t0, t1], 2, &f, ch)
            };
            let mut rounds = Vec::with_capacity(1 + rest_rounds.len());
            rounds.push(s.to_vec());
            rounds.extend(rest_rounds);
            let mut rho = Vec::with_capacity(1 + rest_rho.len());
            rho.push(r0);
            rho.extend(rest_rho);
            (rounds, rho, fin[1])
        };
        absorb_ext(ch, SC_FINALS, &[fin1]);
        let sv = slot_vals(&self.y_lo, &rho);
        // `y_lo` is never read after X7 `slot_vals`.
        self.y_lo = Vec::new();
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.tab_rounds = rounds;
        self.p.tab_final = fin1;
        self.p.y_lo_rho = sv;
    }

    /// X7 end: `Y_hi` at the zero point.
    pub fn open_hi_zero<F: FsChain>(&mut self, ch: &mut F) {
        let sv = self.y_hi[0]
            .coords()
            .into_iter()
            .map(C::from_base)
            .collect::<Vec<C>>();
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.y_hi_zero = sv;
    }

    pub fn finish(self) -> ExpEpiProof<C> {
        self.p
    }
}
