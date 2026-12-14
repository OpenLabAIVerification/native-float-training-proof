//! Prover side of the masked sum-check, form D (spec 11.6 (d), (e)): the
//! chain-free arithmetic of 1 masked instance. The masks are secret: the
//! struct zeroes them at drop (R-SC3) and never prints them.

use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::msc::{block_terms, LinClaim, LinTerm, BLOCK_CELLS, MASK_DEGREE, ORACLE_BOUNDARY, ORACLE_MODEL};
use ark_ff::Zero;

/// Effective coefficients `[e0, e1, e2]` of the mask of 1 round from its
/// 16-cell block: `c_b = sum_t cell(b + 4 t) X^t`, `e0 = c_0`,
/// `e1 = c_1 + c_2`, `e2 = c_3` (cells at position 2 or with `t = 3` carry
/// no value of the degree-2 mask).
pub fn eff_from_block<C: ChallengeField>(c: &[B; 16]) -> [C; 3] {
    let x = C::basis(1);
    let cb = |b: usize| {
        (0..4).fold(C::zero(), |s, t| s + C::from_base(c[b + 4 * t]) * (0..t).fold(C::one(), |a, _| a * x))
    };
    [cb(0), cb(1) + cb(2), cb(3)]
}

/// Effective mask coefficients of 1 round from its 9 base words `[3 e + t]`
/// (device derivation order): `e_e = sum_t w[3 e + t] X^t`.
pub fn eff_from_words<C: ChallengeField>(w: &[u64]) -> [C; 3] {
    let x = C::basis(1);
    let one = |e: usize| {
        (0..3).fold(C::zero(), |s, t| s + C::from_base(B::from(w[3 * e + t])) * (0..t).fold(C::one(), |a, _| a * x))
    };
    [one(0), one(1), one(2)]
}

/// The home scalar `m` of d0 D8 from its 3 words `(a, b, c)`, t in 0..2:
/// `m = sum_t w[t] X^t` in the challenge field (as `eff_from_words`).
pub fn scalar_from_words<C: ChallengeField>(w: &[u64; 3]) -> C {
    let x = C::basis(1);
    (0..3).fold(C::zero(), |s, t| s + C::from_base(B::from(w[t])) * (0..t).fold(C::one(), |a, _| a * x))
}

/// Masked final of a masked atom (d0 D3, D8, D14): `A(r) = V(r) + m kappa(r_t)`,
/// `kappa(Y) = Y (1 - Y)`. `m` is the secret home scalar, an element of the
/// challenge field (3 words), so it masks all coordinates of `V`. It is never
/// logged; the caller scrubs its own copy of `m`.
pub fn masked_final<C: ChallengeField>(v: C, m: C, r_t: C) -> C {
    v + m * (r_t * (C::one() - r_t))
}

/// Rounds `k` of the masked weight sum-checks of a `PE(1, S, layers)` proof, in the
/// order the port prover runs them (P3 head, then layers `L-1 .. 0`: MLP half, then
/// the attention half: per head wo, wq; per KV group wk, wv; then the embed gather): spec 11.6 (a), 755 rounds per layer,
/// 12,108 at 16 layers.
pub fn schedule_ks(layers: u32) -> Vec<usize> {
    let mut v = vec![11]; // unembed
    for _ in 0..layers {
        v.extend([13, 11, 11]); // down, gate, up
        for _ in 0..32 {
            v.extend([6, 11]); // wo(h), wq(h): the head loop
        }
        for _ in 0..8 {
            v.extend([11, 11]); // wk(g), wv(g): the kv-group loop
        }
    }
    v.push(17); // embed gather
    v
}

/// The public dims the masked weight schedule depends on (all log2 except the counts): `layers`,
/// the head counts, and the variable counts of `d`, `d_h`, `d_ff` and the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedDims {
    pub layers: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    /// log2 d_model.
    pub nm: u32,
    /// log2 d_head.
    pub nd: u32,
    /// log2 d_ff.
    pub nf: u32,
    /// log2 vocabulary.
    pub nvocab: u32,
}

impl SchedDims {
    /// The 1B shape of `schedule_ks(layers)`: 32 q heads, 8 groups, 2^11, 2^6, 2^13, 2^17.
    pub const fn one_b(layers: u32) -> Self {
        SchedDims { layers, n_q_heads: 32, n_kv_heads: 8, nm: 11, nd: 6, nf: 13, nvocab: 17 }
    }

    /// Llama Nano 8M (sprint spec 1.1): L = 8, d = 256, H = 4, KV = 1, d_h = 64, f = 1024, V = 4096.
    pub const fn nano() -> Self {
        SchedDims { layers: 8, n_q_heads: 4, n_kv_heads: 1, nm: 8, nd: 6, nf: 10, nvocab: 12 }
    }

    /// Refused by name: a zero count, `n_kv` not dividing `n_q`, a 0-round (k = 0) weight sum-check.
    pub fn check(&self) -> Result<(), String> {
        if self.layers == 0 || self.n_q_heads == 0 || self.n_kv_heads == 0 || self.n_q_heads % self.n_kv_heads != 0 {
            return Err(format!("msc schedule dims: layers {}, heads ({}, {}) are not a shape", self.layers, self.n_q_heads, self.n_kv_heads));
        }
        if [self.nm, self.nd, self.nf, self.nvocab].contains(&0) {
            return Err(format!("msc schedule dims: a weight sum-check with 0 rounds ({}, {}, {}, {})", self.nm, self.nd, self.nf, self.nvocab));
        }
        Ok(())
    }
}

/// Forward weight sum-check rounds `k` of a proof of `dims`, in the order the port prover runs
/// them (the head `unembed`, then per layer `down, gate, up`, per q head `wo(h), wq(h)`, per kv
/// group `wk(g), wv(g)`, then the embed gather). At [`SchedDims::one_b`] this is exactly
/// [`schedule_ks`]. Nano: 804 rounds in 106 instances (spec 1.1).
pub fn schedule_ks_fwd_dims(d: &SchedDims) -> Result<Vec<usize>, String> {
    d.check()?;
    let (nm, nd, nf, nv) = (d.nm as usize, d.nd as usize, d.nf as usize, d.nvocab as usize);
    let mut v = vec![nm]; // unembed
    for _ in 0..d.layers {
        v.extend([nf, nm, nm]); // down, gate, up
        for _ in 0..d.n_q_heads {
            v.extend([nd, nm]); // wo(h), wq(h): the head loop
        }
        for _ in 0..d.n_kv_heads {
            v.extend([nm, nm]); // wk(g), wv(g): the kv-group loop
        }
    }
    v.push(nv); // embed gather
    Ok(v)
}

/// Backward weight sum-check rounds `k` of a proof of `dims` (sprint spec 2.5, bottom-up). Per
/// layer `l = 0 .. L`: `wq^T(h)` k = d_h x H, then `wk^T(g)`, `wv^T(g)` k = d_h per group, then
/// `wo^T(h)` k = log d x H, then `gate^T` k = log d_ff, `up^T` k = log d_ff, `down^T` k = log d;
/// then the head `unembed^T` k = log V. Nano: 780 rounds in 105 instances. The order over the
/// kv groups (`wk^T`, `wv^T` per group) is the same shape as the forward group loop; with 1
/// group it is the spec's order.
pub fn schedule_ks_bwd_dims(d: &SchedDims) -> Result<Vec<usize>, String> {
    d.check()?;
    let (nm, nd, nf, nv) = (d.nm as usize, d.nd as usize, d.nf as usize, d.nvocab as usize);
    let mut v = Vec::new();
    for _ in 0..d.layers {
        v.extend(std::iter::repeat(nd).take(d.n_q_heads as usize)); // wq^T(h)
        for _ in 0..d.n_kv_heads {
            v.extend([nd, nd]); // wk^T(g), wv^T(g)
        }
        v.extend(std::iter::repeat(nm).take(d.n_q_heads as usize)); // wo^T(h)
        v.extend([nf, nf, nm]); // gate^T, up^T, down^T
    }
    v.push(nv); // unembed^T
    Ok(v)
}

/// The proof-wide masked weight schedule of `dims`: the forward list, and with `bwd` the
/// backward list appended after it (so the backward instances number from the forward count:
/// instance 106 is the first backward one at Nano). `bwd = false` is the forward-only M1-fwd row.
pub fn schedule_ks_dims(d: &SchedDims, bwd: bool) -> Result<Vec<usize>, String> {
    let mut v = schedule_ks_fwd_dims(d)?;
    if bwd {
        v.extend(schedule_ks_bwd_dims(d)?);
    }
    Ok(v)
}

/// 1 weight DS of the chained M1 step (Stage B.2 spec 2.5, P1-2), in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdsExecEntry {
    /// Position in the execution order (0 .. 211 at Nano).
    pub inst_id: u32,
    pub is_bwd: bool,
    /// `None` for `unembed`, `unembed_t` and `embed`.
    pub layer: Option<u32>,
    /// The q head (`wq`, `wo`, `wq_t`, `wo_t`) or kv group (`wk`, `wv`, `wk_t`, `wv_t`); else 0.
    pub head: u32,
    pub site: &'static str,
    pub k: usize,
    /// `Some(k - 1)` for a backward instance (degree 3), `None` for a forward one.
    pub raised_round: Option<usize>,
    /// Proof-wide index of the first round; blocks are 16 cells at every degree used here.
    pub first_round: u64,
    /// 0 for a forward instance, [`crate::skel::mask_slot::BWD_WDS_SPACE`] for a backward one.
    pub prf_space: u32,
    /// Counter within `prf_space`: the forward ordinal (0 .. 106) or the backward one (0 .. 105).
    pub prf_inst: u32,
}

impl WdsExecEntry {
    /// The mask degree table: `[2; k]`, or `[2; k - 1] ++ [3]` when raised.
    pub fn degs(&self) -> Vec<usize> {
        let mut v = vec![2; self.k];
        if let Some(t) = self.raised_round {
            v[t] = 3;
        }
        v
    }
}

/// The frozen execution order of the 211 weight DS of `PeOpts::M1_BWD_CHAIN` at Nano: the head
/// `unembed` then `unembed_t`; per layer `l = L-1 .. 0` the forward units in the order of
/// [`schedule_ks_fwd_dims`], then the backward units in the per-layer order of
/// [`schedule_ks_bwd_dims`] (`wq_t(h)`, `wk_t(g)` and `wv_t(g)`, `wo_t(h)`, `gate_t`, `up_t`,
/// `down_t`); then the embed gather. The forward subsequence is the forward list, the backward
/// one the backward list with its layers in P4 order; 1,584 rounds at Nano.
pub fn schedule_ks_m1_exec_dims(d: &SchedDims) -> Result<Vec<WdsExecEntry>, String> {
    d.check()?;
    let (nm, nd, nf, nv) = (d.nm as usize, d.nd as usize, d.nf as usize, d.nvocab as usize);
    let bwd_space = crate::skel::mask_slot::BWD_WDS_SPACE;
    let mut v: Vec<WdsExecEntry> = Vec::new();
    let (mut round, mut n_fwd, mut n_bwd) = (0u64, 0u32, 0u32);
    let mut push = |is_bwd: bool, layer: Option<u32>, head: u32, site: &'static str, k: usize| {
        let (prf_space, prf_inst) = if is_bwd { (bwd_space, n_bwd) } else { (0, n_fwd) };
        if is_bwd {
            n_bwd += 1;
        } else {
            n_fwd += 1;
        }
        let raised_round = is_bwd.then(|| k - 1);
        v.push(WdsExecEntry { inst_id: v.len() as u32, is_bwd, layer, head, site, k, raised_round, first_round: round, prf_space, prf_inst });
        round += k as u64;
    };
    push(false, None, 0, "unembed", nm);
    push(true, None, 0, "unembed_t", nv);
    for l in (0..d.layers).rev() {
        let at = Some(l);
        push(false, at, 0, "down", nf);
        push(false, at, 0, "gate", nm);
        push(false, at, 0, "up", nm);
        for h in 0..d.n_q_heads {
            push(false, at, h, "wo", nd);
            push(false, at, h, "wq", nm);
        }
        for g in 0..d.n_kv_heads {
            push(false, at, g, "wk", nm);
            push(false, at, g, "wv", nm);
        }
        for h in 0..d.n_q_heads {
            push(true, at, h, "wq_t", nd);
        }
        for g in 0..d.n_kv_heads {
            push(true, at, g, "wk_t", nd);
            push(true, at, g, "wv_t", nd);
        }
        for h in 0..d.n_q_heads {
            push(true, at, h, "wo_t", nm);
        }
        push(true, at, 0, "gate_t", nf);
        push(true, at, 0, "up_t", nf);
        push(true, at, 0, "down_t", nm);
    }
    push(false, None, 0, "embed", nv);
    Ok(v)
}

/// Instances of the forward list: `2 + L (3 + 2 H + 2 KV)` (106 at Nano, 1,330 at 1B with 16 layers).
pub fn fwd_instances(layers: u32, n_q: u32, n_kv: u32) -> usize {
    2 + layers as usize * (3 + 2 * n_q as usize + 2 * n_kv as usize)
}

/// Instances of the backward list: `L (3 + 2 H + 2 KV) + 1` (105 at Nano).
pub fn bwd_instances(layers: u32, n_q: u32, n_kv: u32) -> usize {
    1 + layers as usize * (3 + 2 * n_q as usize + 2 * n_kv as usize)
}

fn ev<C: ChallengeField>(s: &[C], t: C) -> C {
    s.iter().rev().fold(C::zero(), |a, &c| a * t + c)
}

fn pow2<C: ChallengeField>(n: usize) -> C {
    C::from_base(B::from(1u64 << n))
}

/// Refusal of a mask degree outside `2 ..= MASK_DEGREE_MAX` (d0 D13: no block form above 7).
pub fn check_degrees(degs: &[usize]) -> Result<(), String> {
    if degs.is_empty() {
        return Err("masked sum-check: an instance with 0 rounds".into());
    }
    if let Some((j, &d)) = degs.iter().enumerate().find(|&(_, &d)| !(2..=MASK_DEGREE_MAX).contains(&d)) {
        return Err(format!("masked sum-check: round {j} degree {d} outside 2..={MASK_DEGREE_MAX} (no block form)"));
    }
    Ok(())
}

/// Refusal text of a raised block whose core terms cannot be formed (a field not GF(p^3)).
pub const CLOSING_RAISED_REFUSED: &str = "masked sum-check closing: raised block terms need GF(p^3)";

/// The raised block (d' 3..=7) of round challenge `g` at cell `offset` in `C`: the core terms
/// of `masked_port::round_block` (checked by `check_block`), on oracle `oracle`.
pub fn raised_block_terms<C: ChallengeField>(g: C, d: usize, offset: u64, oracle: u32) -> Result<Vec<LinTerm<C>>, String> {
    use crate::goldilocks::Ext;
    if C::DEGREE != 3 || <Ext as ChallengeField>::DEGREE != 3 || d < 3 {
        return Err(CLOSING_RAISED_REFUSED.into());
    }
    let to_c = |x: &Ext| C::from_coords(&x.coords()).ok_or_else(|| CLOSING_RAISED_REFUSED.to_string());
    let ge = Ext::from_coords(&g.coords()).ok_or_else(|| CLOSING_RAISED_REFUSED.to_string())?;
    crate::resident::reduce::masked_port::round_block(ge, d, offset)?
        .iter()
        .map(|t| {
            let point = t.point.iter().map(to_c).collect::<Result<Vec<C>, String>>()?;
            Ok(LinTerm { oracle, offset: t.offset, log_size: t.log_size, point, coef: to_c(&t.coef)? })
        })
        .collect()
}

/// Effective coefficients `[e_0 .. e_d]` of the mask of 1 round from its block cells (d0 D13):
/// `e_e = sum_t cell(e, t) X^t`. `d = 2` reads the 16 cells as [`eff_from_block`] (form D);
/// `d = 3` reads 16 cells, `4 ..= 7` 32 cells. Refused by name: a degree off the table, a cell
/// count that is not the block size.
pub fn eff_from_block_d<C: ChallengeField>(d: usize, cells: &[B]) -> Result<Vec<C>, String> {
    let n = block_cells(d)?;
    if cells.len() != n {
        return Err(format!("mask block: {} cells, degree {d} wants {n}", cells.len()));
    }
    if d == 2 {
        let c: &[B; 16] = cells.try_into().expect("16 cells");
        return Ok(eff_from_block::<C>(c).to_vec());
    }
    let x = C::basis(1);
    (0..=d)
        .map(|e| -> Result<C, String> {
            let mut s = C::zero();
            let mut xp = C::one();
            for t in 0..3 {
                s += C::from_base(cells[cell_in_block(d, e, t)?]) * xp;
                xp = xp * x;
            }
            Ok(s)
        })
        .collect()
}

/// Effective coefficients of 1 round of degree `d` from its `3 (d + 1)` base words `[3 e + t]`
/// (device derivation order, d0 D7): `e_e = sum_t w[3 e + t] X^t`.
pub fn eff_from_words_d<C: ChallengeField>(d: usize, w: &[u64]) -> Result<Vec<C>, String> {
    check_degrees(&[d])?;
    if w.len() != 3 * (d + 1) {
        return Err(format!("mask words: {} words, degree {d} wants {}", w.len(), 3 * (d + 1)));
    }
    let x = C::basis(1);
    Ok((0..=d)
        .map(|e| {
            let mut s = C::zero();
            let mut xp = C::one();
            for t in 0..3 {
                s += C::from_base(B::from(w[3 * e + t])) * xp;
                xp = xp * x;
            }
            s
        })
        .collect())
}

/// 1 masked instance of `k` rounds; round `j` has mask degree `d'_j` (d0 D10 table) and sends
/// `d'_j + 1` values (form FULL) or `d'_j` values (form (b), [`MaskedSc::form_b`]).
pub struct MaskedSc<C: ChallengeField> {
    effs: Vec<Vec<C>>,
    eps: C,
    sprev: C,
    j: usize,
}

impl<C: ChallengeField> MaskedSc<C> {
    /// Every round of degree 2 (today's callers): `effs[j] = [e0, e1, e2]`.
    pub fn new(effs: Vec<[C; 3]>, eps: C) -> Self {
        MaskedSc { effs: effs.into_iter().map(|e| e.to_vec()).collect(), eps, sprev: C::zero(), j: 0 }
    }

    /// Round `j` of degree `degs[j]`, `effs[j]` of length `degs[j] + 1`. Refused by name: a
    /// degree off `2 ..= MASK_DEGREE_MAX`, 0 rounds, a mask length off the table.
    pub fn new_d(degs: &[usize], effs: Vec<Vec<C>>, eps: C) -> Result<Self, String> {
        check_degrees(degs)?;
        if effs.len() != degs.len() {
            return Err(format!("masked sum-check: {} masks for {} rounds", effs.len(), degs.len()));
        }
        if let Some((j, e)) = effs.iter().enumerate().find(|&(j, e)| e.len() != degs[j] + 1) {
            return Err(format!("masked sum-check: mask of round {j} has {} coefficients, degree table wants {}", e.len(), degs[j] + 1));
        }
        Ok(MaskedSc { effs, eps, sprev: C::zero(), j: 0 })
    }

    /// Degree `d'_j` of round `j`.
    pub fn degree(&self, j: usize) -> Option<usize> {
        self.effs.get(j).map(|e| e.len() - 1)
    }

    /// `mu_t = sum_b S(b) = 2^(k-1) sum_j (s_j(0) + s_j(1))` (M1).
    pub fn mu_t(effs: &[[C; 3]]) -> C {
        let k = effs.len();
        effs.iter().fold(C::zero(), |s, e| s + pow2::<C>(k - 1) * (ev(e, C::zero()) + ev(e, C::one())))
    }

    /// [`MaskedSc::mu_t`] for masks of any degree.
    pub fn mu_t_d(effs: &[Vec<C>]) -> C {
        let k = effs.len();
        effs.iter().fold(C::zero(), |s, e| s + pow2::<C>(k - 1) * (ev(e, C::zero()) + ev(e, C::one())))
    }

    /// The masked round message `h_j(0 ..= d'_j)` from the unmasked round values
    /// `g_j(0 ..= d'_j)` (M2 to M3): `d'_j + 1` values. Refused by name: `g` length off
    /// `d'_j + 1`, no round left.
    pub fn round_d(&self, g: &[C]) -> Result<Vec<C>, String> {
        let k = self.effs.len();
        let j = self.j;
        let e = self.effs.get(j).ok_or_else(|| format!("masked sum-check: round {j} of {k} is past the end"))?;
        if g.len() != e.len() {
            return Err(format!("masked sum-check: round {j} got {} values, degree {} wants {}", g.len(), e.len() - 1, e.len()));
        }
        let tail: C = (j + 1..k).fold(C::zero(), |s, q| s + ev(&self.effs[q], C::zero()) + ev(&self.effs[q], C::one()));
        Ok(g.iter()
            .enumerate()
            .map(|(t, &gt)| {
                let tt = C::from_base(B::from(t as u64));
                let mut hv = self.eps * gt + pow2::<C>(k - j - 1) * (self.sprev + ev(e, tt));
                if k - j >= 2 {
                    hv += pow2::<C>(k - j - 2) * tail;
                }
                hv
            })
            .collect())
    }

    /// Form (b) of a message: entry 1 is dropped (`s(1)` follows from the running claim), so
    /// `d'_j` values go on the wire (D12; MREF2 `vals[0] + vals[2:]`). Refused by name: fewer than 3 values.
    pub fn form_b(h: &[C]) -> Result<Vec<C>, String> {
        if h.len() < 3 {
            return Err(format!("masked sum-check form (b): {} values, wants at least 3", h.len()));
        }
        Ok(core::iter::once(h[0]).chain(h[2..].iter().copied()).collect())
    }

    /// The degree 2 round (today's callers). Panics when round `j` is not of degree 2.
    pub fn round(&self, g: [C; 3]) -> [C; 3] {
        let h = self.round_d(&g).expect("masked round of degree 2");
        [h[0], h[1], h[2]]
    }

    /// Bind round `j` at the challenge `r` (after the message is absorbed).
    pub fn fold(&mut self, r: C) {
        self.sprev += ev(&self.effs[self.j], r);
        self.j += 1;
    }

    /// The closing claim of (c2) (11.6 (d) M5): `eps c W~(w(g)) + sum_j <s_j, pw(g_j)> = v`,
    /// terms sorted. `msc_base` is the first cell of the MSC slot of the O_end layout
    /// (8,912,896 at 1x4096, 786,432 at 1x128), `first_round` is the proof-wide index of the instance's first
    /// round, `w_offset` and `w_log` the weight slot of oracle 5, `w_point` the
    /// weight point from the sum-check point `g`, `c` the activation final, `v` the
    /// last masked claim.
    pub fn closing(
        eps: C,
        g: &[C],
        c: C,
        v: C,
        msc_base: u64,
        first_round: u64,
        w_offset: u64,
        w_log: u32,
        w_point: &dyn Fn(&[C]) -> Vec<C>,
    ) -> Option<LinClaim<C>> {
        let mut terms = vec![LinTerm { oracle: ORACLE_MODEL, offset: w_offset, log_size: w_log, point: w_point(g), coef: eps * c }];
        for (j, gj) in g.iter().enumerate() {
            terms.extend(block_terms(*gj, msc_base + BLOCK_CELLS * (first_round + j as u64))?);
        }
        Some(LinClaim { terms, value: v }.canonical())
    }

    /// [`MaskedSc::closing`] for rounds of any degree: `block_offsets[j]` is the absolute first
    /// cell of the block of round `j` (from the slot plan), `degs[j]` its degree. A block of
    /// degree 2 gives the terms of `block_terms`; a raised block the degree-aware terms of
    /// [`raised_block_terms`] on the same oracle (MSCDEG layout).
    pub fn closing_d(
        eps: C,
        g: &[C],
        c: C,
        v: C,
        degs: &[usize],
        block_offsets: &[u64],
        w_offset: u64,
        w_log: u32,
        w_point: &dyn Fn(&[C]) -> Vec<C>,
    ) -> Result<LinClaim<C>, String> {
        check_degrees(degs)?;
        if g.len() != degs.len() || block_offsets.len() != degs.len() {
            return Err(format!("masked sum-check closing: {} challenges, {} degrees, {} offsets", g.len(), degs.len(), block_offsets.len()));
        }
        let mut terms = vec![LinTerm { oracle: ORACLE_MODEL, offset: w_offset, log_size: w_log, point: w_point(g), coef: eps * c }];
        for (j, gj) in g.iter().enumerate() {
            if degs[j] != 2 {
                terms.extend(raised_block_terms(*gj, degs[j], block_offsets[j], ORACLE_BOUNDARY)?);
                continue;
            }
            terms.extend(block_terms(*gj, block_offsets[j]).ok_or_else(|| format!("masked sum-check closing: block terms of round {j} refused"))?);
        }
        Ok(LinClaim { terms, value: v }.canonical())
    }
}

impl<C: ChallengeField> Drop for MaskedSc<C> {
    // The masks are the secret; `eps` and the running claim are public transcript values.
    fn drop(&mut self) {
        for e in self.effs.iter_mut() {
            crate::wipe::scrub_vec(e);
        }
    }
}

/// `msc/mu_t` then `msc/eps` on the port transcript `t` through ZKV's `FsChain` view
/// (lead ruling E-11): the same events the verifier's `verify_instance` reads.
pub fn port_mu_t_eps(t: &mut crate::transcript::Transcript, mu_t: crate::goldilocks::Ext) -> crate::goldilocks::Ext {
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T};
    let mut v = crate::fasr_next::tview::TView::new(t);
    absorb_ext(&mut v, MSC_MU_T, &[mu_t]);
    <crate::goldilocks::Ext as ChallengeField>::challenge(&mut v, MSC_EPS)
}

/// 1 masked round on `t` through the view (form (b): `s(0)` and `s(2)`), then its challenge.
pub fn port_round_challenge(t: &mut crate::transcript::Transcript, h: &[crate::goldilocks::Ext; 3]) -> crate::goldilocks::Ext {
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{SC_CH, SC_ROUND};
    let mut v = crate::fasr_next::tview::TView::new(t);
    absorb_ext(&mut v, SC_ROUND, &[h[0], h[2]]);
    <crate::goldilocks::Ext as ChallengeField>::challenge(&mut v, SC_CH)
}

/// Largest mask degree with a block form (d0 D13: 4 to 7 share the 32-cell form).
pub const MASK_DEGREE_MAX: usize = 7;

/// Label of 1 MSC mask cell: `"fasr.sc.mask.v1\0" || u32 space || u32 instance || u64 c`
/// (d0 D7). Space 0 is O_end; `1 + l` is the layer-l slot. `c` is `mask_counter`.
pub fn mask_label_in(space: u32, inst: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.sc.mask.v1\0");
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&inst.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}

/// Label of 1 MSC mask cell of space 0, `c = 3 (j (d' + 1) + e) + t` at every `d' = 2`
/// (spec 11.6 (d); CPU reference of the device kernel).
pub fn mask_label(inst: u32, c: u64) -> [u8; 32] {
    mask_label_in(0, inst, c)
}

/// 1 mask value: the keyed hash of the label as a LE u256 mod p.
pub fn mask_value_in(seed: &[u8; 32], space: u32, inst: u32, c: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &mask_label_in(space, inst, c));
    let p = 18_446_744_069_414_584_321u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

pub fn mask_value(seed: &[u8; 32], inst: u32, c: u64) -> u64 {
    mask_value_in(seed, 0, inst, c)
}

/// The per-round mask degrees `d'_j` of 1 unit (d0 v3 D10, D11): `d` for every round but the
/// coordinates `raised_ts` (1 per masked atom, in atom order), which get `d + 1`. The table is a
/// function of the class and the schedule only (R-SC2). Refused by name: `k == 0`, `d < 2`, a
/// coordinate outside the `k` rounds (fewer coordinates than atoms), the same coordinate for two
/// atoms, `d' > 7`.
pub fn degree_table(d: usize, k: usize, raised_ts: &[usize]) -> Result<Vec<usize>, String> {
    if k == 0 {
        return Err("mask degree table: a unit with 0 rounds".into());
    }
    if d < 2 {
        return Err(format!("mask degree table: round degree {d} below 2"));
    }
    let mut v = vec![d; k];
    let mut hit = vec![false; k];
    for &t in raised_ts {
        if t >= k {
            return Err(format!("mask degree table: raised round {t} outside {k} rounds"));
        }
        if hit[t] {
            return Err(format!("mask degree table: round {t} raised by two atoms"));
        }
        hit[t] = true;
        v[t] = d + 1;
    }
    if let Some(&m) = v.iter().find(|&&x| x > MASK_DEGREE_MAX) {
        return Err(format!("mask degree table: degree {m} has no block form (max {MASK_DEGREE_MAX})"));
    }
    Ok(v)
}

/// A group of masked atoms that shares 1 raised round (d0 v4 D10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskGroup {
    /// 1 masked atom: raise of `+1` (`e_a = 1`).
    Atom,
    /// The children p and q of an FT level on 1 coordinate (terms p'q' and q'q'): raise `+2`.
    FtLevel,
}

/// Coordinate of group `g` in a unit of `k` rounds: `t_g = r_(k-1-g)`, counted from the last
/// fresh coordinate (d0 v4 D10, so a front-padded block never takes a pad coordinate). Refused
/// by name: fewer coordinates than groups (R2).
pub fn group_coord(k: usize, g: usize) -> Result<usize, String> {
    if g >= k {
        return Err(format!("mask degree table: group {g} has no fresh coordinate in {k} rounds"));
    }
    Ok(k - 1 - g)
}

/// Refusal text of a masked coordinate that is a pad coordinate (d0 v5 D10, R2; name PROPOSED in
/// E-25 r2).
pub const R2_NOT_LIVE: &str = "masked coordinate not live";

/// Coordinates of `groups` groups in a block of `n` coordinates whose first `pad` are front pad
/// (dead). Refused by name when a group lands on a dead coordinate: "masked coordinate not live
/// (R2): t_g = {t}" (d0 v5 D10).
pub fn group_coords_live(n: usize, pad: usize, groups: usize) -> Result<Vec<usize>, String> {
    (0..groups)
        .map(|g| {
            let t = group_coord(n, g)?;
            if t < pad {
                return Err(format!("{R2_NOT_LIVE} (R2): t_g = {t}"));
            }
            Ok(t)
        })
        .collect()
}

/// Coordinates of the atoms of a batch of blocks over `n` coordinates (d0 v5 D10): `blocks[b] =
/// (n_b, atoms)` in batch order, atoms numbered block-major, `g` global, `t_g = n - 1 - g`; atom
/// `g` of block `b` is live iff `g <= n_b - 1`. Blocks must go in ascending `n_b` (most padded
/// first); another order puts atoms on pad coordinates and is refused by `R2_NOT_LIVE`.
pub fn batched_group_coords(n: usize, blocks: &[(usize, usize)]) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for (b, &(n_b, atoms)) in blocks.iter().enumerate() {
        if n_b > n {
            return Err(format!("mask degree table: block {b} of {n_b} coordinates above {n}"));
        }
        for _ in 0..atoms {
            let g = out.len();
            let t = group_coord(n, g)?;
            if t < n - n_b {
                return Err(format!("{R2_NOT_LIVE} (R2): t_g = {t}, block {b}, g = {g}"));
            }
            out.push(t);
        }
    }
    Ok(out)
}

/// The per-round degrees `d'_j` of 1 unit under v4 D10: group `g` raises round `k-1-g` by its
/// class (`Atom` +1, `FtLevel` +2: `d'_t = 4` at `d_t = 2`). Refused by name as `degree_table`,
/// and an FT level on a round with `d != 2`.
pub fn degree_table_groups(d: usize, k: usize, groups: &[MaskGroup]) -> Result<Vec<usize>, String> {
    if k == 0 {
        return Err("mask degree table: a unit with 0 rounds".into());
    }
    if d < 2 {
        return Err(format!("mask degree table: round degree {d} below 2"));
    }
    let mut v = vec![d; k];
    for (g, &kind) in groups.iter().enumerate() {
        let t = group_coord(k, g)?;
        v[t] = match kind {
            MaskGroup::Atom => d + 1,
            MaskGroup::FtLevel if d == 2 => 4,
            MaskGroup::FtLevel => {
                return Err(format!("mask degree table: FT level on a round of degree {d}, wants 2"))
            }
        };
    }
    if let Some(&m) = v.iter().find(|&&x| x > MASK_DEGREE_MAX) {
        return Err(format!("mask degree table: degree {m} has no block form (max {MASK_DEGREE_MAX})"));
    }
    Ok(v)
}

/// `D_j = sum over i < j of (d'_i + 1)`: the coefficient index where round `j` starts (d0 D7).
pub fn coeff_start(degs: &[usize], j: usize) -> u64 {
    degs[..j].iter().map(|&d| d as u64 + 1).sum()
}

/// Counter `c = 3 (D_j + e) + t` of coefficient `e`, coordinate `t` of round `j` (d0 D7).
/// Refused by name: `j` outside the table, `e > d'_j`, `t > 2`.
pub fn mask_counter(degs: &[usize], j: usize, e: usize, t: usize) -> Result<u64, String> {
    let d = *degs.get(j).ok_or_else(|| format!("mask counter: round {j} outside {} rounds", degs.len()))?;
    if e > d {
        return Err(format!("mask counter: coefficient {e} above degree {d}"));
    }
    if t > 2 {
        return Err(format!("mask counter: coordinate {t} above 2"));
    }
    Ok(3 * (coeff_start(degs, j) + e as u64) + t as u64)
}

/// Cells of 1 round block (d0 D13): 16 up to degree 3, 32 for 4 to 7.
pub fn block_cells(d: usize) -> Result<usize, String> {
    match d {
        2 | 3 => Ok(16),
        4..=7 => Ok(32),
        _ => Err(format!("mask block: degree {d} has no block form")),
    }
}

/// Cell index inside the block of coefficient `e`, coordinate `t` (d0 D13): degree 2 is form D,
/// `pos = (0, 1, 3)`, t bits 2 and 3; degree 3 `pos = e` with the same t bits; 4 to 7
/// `pos = e`, t bits 3 and 4. Refused by name: `e > d`, `t > 2`, degree off the table.
pub fn cell_in_block(d: usize, e: usize, t: usize) -> Result<usize, String> {
    block_cells(d)?;
    if e > d {
        return Err(format!("mask block: coefficient {e} above degree {d}"));
    }
    if t > 2 {
        return Err(format!("mask block: coordinate {t} above 2"));
    }
    Ok(match d {
        2 => [0, 1, 3][e] + 4 * t,
        3 => e + 4 * t,
        _ => e + 8 * t,
    })
}

/// Degree of the masks and of the round messages (spec 11.6 (d)).
pub const DEGREE: usize = MASK_DEGREE;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::{gl3::Gl3, interp_at};
    use crate::fasr_next::fs::{absorb_ext, Blake3Chain, FsChain};
    use crate::fasr_next::msc::{verify_instance, MscCtx, MscProof, MscSpec};
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};

    type C = Gl3;

    /// ZKKAT KAT v2 (c2p_kat_msc_tview_v2.txt sha 7983e499, chain A_k2, events 0 to 7): (kind, tag, input, digest, challenge).
    #[allow(clippy::type_complexity)]
    #[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
    const KAT_A_K2: [(&str, &str, &str, &str, Option<[&str; 3]>); 8] = [
        ("RAW", "BR14",
         "4641535242523134060000c2a98c2d11000211e801e71ea34e0c63b30e443bc5cc826af6cc91c31fc1c47ff7180000000300000007",
         "ccdfb61646075c1e96a2c20820ac47a72c422414ba2d5d1b706b41e49e3059d6",
         None),
        ("ABSORB", "msc/root6",
         "a5096d73632f726f6f74362000000000000000a98c2d11000211e801e71ea34e0c63b30e443bc5cc826af6cc91c31fc1c47ff7",
         "0efbe4ea36bdb339887e2e36bfafe94bc6c5e3fa868893f1ae41ad6ee94b03c3",
         None),
        ("ABSORB", "msc/mu_t",
         "a5086d73632f6d755f741800000000000000d9a04227b5ea016ab2ba2232e96c8f27e05e6a5e5c5f922d",
         "82d089c9c035b4b7a2fa1f4535858fc1cac1bfd4a5c890aaf4f50dbe2f1a3a96",
         None),
        ("SQUEEZE", "msc/eps",
         "5a076d73632f6570730000000000000000",
         "98b57711acd7aae560755c1f178a0054173c24e0399f2e3d649192958308fe4f",
         Some(["e35f8940f235472a", "a7c98eb7b3ef9db5", "df5aaf30d3658415"])),
        ("ABSORB", "sc/round",
         "a50873632f726f756e643000000000000000254b5278fb5e69592f42f3775cbccc08f220a9e0a615453070a1d274b3f3d26c91b13b34be63caef1e468359764124c3",
         "f3fd317e022da61d465b0b0fc0573727490ecb8d7353121a62a9b9e48392773b",
         None),
        ("SQUEEZE", "sc/ch",
         "5a0573632f63680000000000000000",
         "40a60dc9242ac615aafdda00d601d382b4b7410dee88af07d20a870a77ecf5ee",
         Some(["c67b4769432031b7", "4eeac66e7a979a6c", "6ddc0e70fb2aa7aa"])),
        ("ABSORB", "sc/round",
         "a50873632f726f756e643000000000000000dfce1137eda1cb925da57608a0fd2ad9884e450e1c9480198dc387623839fa9476640b13d222e0e76fc166db7171a748",
         "f57a92d58d24bab81654c53d3f8486aa2ac19245647062d79bcdfd5c9e4ff831",
         None),
        ("SQUEEZE", "sc/ch",
         "5a0573632f63680000000000000000",
         "670afce2d93b127879e695142922546a287c624957fec1151767c8cfd69cd84e",
         Some(["ebd7e13d81f1713c", "6941742c3700753e", "5abfba84377e152b"])),
    ];
    const KAT_A_K2_INIT: &str = "5059ea499d35cc28d47503b1c0239f05243d3b9dee69cd7670d4be09a8e8637f";


    fn rnd(tag: u64, i: u64) -> B {
        B::from(tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i.wrapping_mul(0xD6E8_FEB8_6659_FD93)) % 18_446_744_069_414_584_321)
    }

    const KAT_D2: &str = include_str!("kat_mglue_mask_d2_v1.txt");

    fn kat_seed() -> [u8; 32] {
        core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
    }

    /// Control cut from the route at the base sha (every `d' = 2`, space 0): 108 values.
    #[test]
    fn label_kat_cut_from_the_d2_route_is_byte_equal() {
        let key = kat_seed();
        let degs = vec![2usize; 17];
        let mut n = 0;
        for line in KAT_D2.lines() {
            let f: Vec<u64> = line.split_whitespace().skip(1).map(|x| x.split('=').nth(1).unwrap()).map(|x| if x.len() == 16 { u64::from_str_radix(x, 16).unwrap() } else { x.parse().unwrap() }).collect();
            let (inst, j, e, t, c, v) = (f[0] as u32, f[1] as usize, f[2] as usize, f[3] as usize, f[4], f[5]);
            assert_eq!(mask_counter(&degs, j, e, t).unwrap(), c);
            assert_eq!(mask_value(&key, inst, c), v);
            assert_eq!(mask_value_in(&key, 0, inst, mask_counter(&degs, j, e, t).unwrap()), v);
            n += 1;
        }
        assert_eq!(n, 108);
    }

    #[test]
    fn space_sits_in_bytes_16_to_20_only() {
        let a = mask_label_in(0, 7, 9);
        let b = mask_label_in(5, 7, 9);
        assert_eq!(a, mask_label(7, 9));
        assert_eq!(&b[16..20], &5u32.to_le_bytes());
        assert_eq!((&a[..16], &a[20..]), (&b[..16], &b[20..]));
        let key = kat_seed();
        assert_ne!(mask_value_in(&key, 0, 7, 9), mask_value_in(&key, 5, 7, 9));
    }

    #[test]
    fn counters_are_a_bijection_and_shift_3_per_extra_coefficient() {
        let degs = degree_table(2, 5, &[2]).unwrap();
        assert_eq!(degs, vec![2, 2, 3, 2, 2]);
        let mut seen = Vec::new();
        let total: usize = 3 * degs.iter().map(|d| d + 1).sum::<usize>();
        seen.resize(total, false);
        for j in 0..5 {
            for e in 0..=degs[j] {
                for t in 0..3 {
                    let c = mask_counter(&degs, j, e, t).unwrap() as usize;
                    assert!(!seen[c], "counter {c} twice");
                    seen[c] = true;
                }
            }
        }
        assert!(seen.iter().all(|&x| x) && total == 48);
        // rounds after the raised one shift by 3 against the all-2 counters
        assert_eq!(mask_counter(&degs, 1, 2, 2).unwrap(), mask_counter(&[2; 5], 1, 2, 2).unwrap());
        assert_eq!(mask_counter(&degs, 3, 0, 0).unwrap(), mask_counter(&[2; 5], 3, 0, 0).unwrap() + 3);
        // control: the fixed d'=2 formula disagrees after the raised round
        assert_ne!(mask_counter(&degs, 4, 1, 1).unwrap(), 3 * (4 * 3 + 1) + 1);
    }

    #[test]
    fn degree_table_counter_and_block_refusals_by_name() {
        assert!(degree_table(2, 0, &[]).unwrap_err().contains("0 rounds"));
        assert!(degree_table(1, 3, &[]).unwrap_err().contains("below 2"));
        assert!(degree_table(2, 3, &[3]).unwrap_err().contains("outside 3 rounds"));
        assert!(degree_table(7, 3, &[0]).unwrap_err().contains("no block form"));
        assert!(degree_table(2, 4, &[1, 1]).unwrap_err().contains("raised by two atoms"));
        assert_eq!(degree_table(2, 4, &[0, 3]).unwrap(), vec![3, 2, 2, 3]);
        let degs = degree_table(2, 4, &[]).unwrap();
        assert!(mask_counter(&degs, 4, 0, 0).unwrap_err().contains("outside 4 rounds"));
        assert!(mask_counter(&degs, 0, 3, 0).unwrap_err().contains("above degree 2"));
        assert!(mask_counter(&degs, 0, 0, 3).unwrap_err().contains("above 2"));
        assert!(block_cells(1).is_err() && block_cells(8).is_err());
        assert!(cell_in_block(2, 3, 0).is_err() && cell_in_block(3, 0, 3).is_err() && cell_in_block(9, 0, 0).is_err());
    }

    #[test]
    fn block_cells_are_injective_and_inside_the_block() {
        for d in 2..=MASK_DEGREE_MAX {
            let n = block_cells(d).unwrap();
            assert_eq!(n, if d <= 3 { 16 } else { 32 });
            let mut seen = vec![false; n];
            for e in 0..=d {
                for t in 0..3 {
                    let c = cell_in_block(d, e, t).unwrap();
                    assert!(c < n && !seen[c], "d={d} e={e} t={t} cell {c}");
                    seen[c] = true;
                }
            }
        }
        // degree 2 is today's form D: POS (0,1,3), 4 t
        assert_eq!((0..3).map(|e| cell_in_block(2, e, 2).unwrap()).collect::<Vec<_>>(), vec![8, 9, 11]);
    }

    const KAT_V2: &str = include_str!("kat_mglue_mref_v2.txt");

    /// Separate-author target: MREF's labelled-cell sets of the block forms (d0 v4 D13).
    #[test]
    fn block_cells_equal_the_mref_cell_sets() {
        let mut n = 0;
        for line in KAT_V2.lines().filter(|l| l.starts_with("CELLS")) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let d: usize = f[1].strip_prefix("dprime=").unwrap().parse().unwrap();
            let ncells: usize = f[2].strip_prefix("ncells=").unwrap().parse().unwrap();
            let lab: Vec<usize> = f[3].strip_prefix("labelled=").unwrap().split(',').map(|x| x.parse().unwrap()).collect();
            assert_eq!(block_cells(d).unwrap(), ncells);
            let mut mine: Vec<usize> = (0..=d).flat_map(|e| (0..3).map(move |t| (e, t))).map(|(e, t)| cell_in_block(d, e, t).unwrap()).collect();
            mine.sort();
            assert_eq!(mine, lab, "d' = {d}");
            n += 1;
        }
        assert_eq!(n, 5);
    }

    /// MREF TABLE rows: `d'_t` and the cell counts follow from `d_j` and the raise (+1 atom, +2 FT).
    #[test]
    fn degree_rows_equal_the_mref_table() {
        let mut n = 0;
        for line in KAT_V2.lines().filter(|l| l.starts_with("TABLE")) {
            let get = |k: &str| -> String { line.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap().to_string() };
            let (dj, dpj, dpt): (usize, usize, usize) = (get("d_j=").parse().unwrap(), get("dprime_j=").parse().unwrap(), get("dprime_t=").parse().unwrap());
            let ft = get("class=").starts_with("FT_") || get("class=") == "probe_e2";
            let kind = if ft { MaskGroup::FtLevel } else { MaskGroup::Atom };
            let degs = degree_table_groups(dj, 2, &[kind]).unwrap();
            assert_eq!((degs[0], degs[1]), (dpj, dpt), "{line}");
            let cells_t: usize = get("cells_t=").parse().unwrap();
            assert_eq!(block_cells(dpt).unwrap(), cells_t, "{line}");
            let cells_j = get("cells_j=");
            if cells_j == "formD" {
                assert_eq!(dpj, 2);
            } else {
                assert_eq!(block_cells(dpj).unwrap(), cells_j.parse::<usize>().unwrap());
            }
            n += 1;
        }
        assert_eq!(n, 13);
    }

    /// MREF GROUPS rows: group coordinates from the last round, R2 when one lands on a pad coordinate.
    #[test]
    fn group_coordinates_equal_the_mref_groups() {
        let mut n = 0;
        for line in KAT_V2.lines().filter(|l| l.starts_with("GROUPS")) {
            let get = |k: &str| -> String { line.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap().to_string() };
            let (nn, g): (usize, usize) = (get("n=").parse().unwrap(), get("groups=").parse().unwrap());
            let dead = get("dead=");
            let pad = if dead == "-" { 0 } else { dead.split(',').count() };
            let r = group_coords_live(nn, pad, g);
            if line.contains("result=ok") {
                let want: Vec<usize> = get("t_g=").split(',').map(|x| x.parse().unwrap()).collect();
                assert_eq!(r.unwrap(), want, "{line}");
            } else {
                let e = r.unwrap_err();
                let t = line.split("t_g = ").nth(1).unwrap().split_whitespace().next().unwrap();
                assert!(e.starts_with(R2_NOT_LIVE) && e.ends_with(&format!("t_g = {t}")), "{e} vs {line}");
                assert!(line.contains("R2") && line.contains("not live"), "{line}");
            }
            n += 1;
        }
        assert_eq!(n, 4);
    }

    const KAT_M2: &str = include_str!("kat_mglue_mref2_v1.txt");

    fn kf(line: &str, k: &str) -> String {
        line.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap_or_else(|| panic!("{k} in {line}")).to_string()
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// MREF2 label KAT: every LABEL row is `tag(16) || u32 a || u32 b || u64 c`, its digest is the
    /// BLAKE3 keyed hash (seed = bytes 0..31) of the label and its value the LE u256 of the digest mod p; the mask rows equal
    /// `mask_label_in(space = a, inst = b, c)` and each MASKCTR row equals `mask_counter`.
    #[test]
    fn labels_and_counters_equal_the_mref2_label_kat() {
        let (mut nl, mut nm, mut nc) = (0, 0, 0);
        let mut pending: Option<u64> = None;
        for line in KAT_M2.lines() {
            if line.starts_with("MASKCTR") {
                let degs: Vec<usize> = kf(line, "d'=").split(',').map(|x| x.parse().unwrap()).collect();
                let (j, e, t): (usize, usize, usize) = (kf(line, "j=").parse().unwrap(), kf(line, "e=").parse().unwrap(), kf(line, "t=").parse().unwrap());
                let c: u64 = kf(line, "c=").parse().unwrap();
                assert_eq!(mask_counter(&degs, j, e, t).unwrap(), c, "{line}");
                pending = Some(c);
                nc += 1;
            } else if line.starts_with("LABEL") {
                let f: Vec<&str> = line.split_whitespace().collect();
                let (a, b, c): (u32, u32, u64) = (kf(line, "a=").parse().unwrap(), kf(line, "b=").parse().unwrap(), kf(line, "c=").parse().unwrap());
                let label = hex(&kf(line, "label="));
                assert_eq!(label.len(), 32);
                assert_eq!(&label[16..20], &a.to_le_bytes());
                assert_eq!(&label[20..24], &b.to_le_bytes());
                assert_eq!(&label[24..], &c.to_le_bytes());
                assert!(label[..16].starts_with(f[1].as_bytes()) && label[f[1].len()..16].iter().all(|&x| x == 0), "{line}");
                let key: [u8; 32] = core::array::from_fn(|i| i as u8);
                let dg = blake3::keyed_hash(&key, &label);
                assert_eq!(dg.as_bytes().to_vec(), hex(&kf(line, "digest=")), "{line}");
                let p = 18_446_744_069_414_584_321u128;
                let v = dg.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
                    ((acc << 64) | u64::from_le_bytes(c.try_into().unwrap()) as u128) % p
                }) as u64;
                assert_eq!(format!("{v:016x}"), kf(line, "value="), "{line}");
                if f[1] == "fasr.sc.mask.v1" {
                    assert_eq!(mask_label_in(a, b, c).to_vec(), label, "{line}");
                    assert_eq!(format!("{:016x}", mask_value_in(&key, a, b, c)), kf(line, "value="), "{line}");
                    if let Some(pc) = pending.take() {
                        assert_eq!(pc, c, "{line}");
                    }
                    nm += 1;
                }
                nl += 1;
            }
        }
        assert_eq!((nl, nm, nc), (43, 32, 32), "counts");
    }

    /// d0 v5 D10: the batched exp DS (n = 23, NB = 18, 19, 21, 23, 5 atoms each) puts every atom on a
    /// live coordinate; the reversed order is refused by name (plant).
    #[test]
    fn batched_atoms_are_live_in_ascending_block_order_and_refused_reversed() {
        let ts = batched_group_coords(23, &[(18, 5), (19, 5), (21, 5), (23, 5)]).unwrap();
        assert_eq!(ts, (3..=22).rev().collect::<Vec<usize>>());
        assert_eq!(*ts.last().unwrap(), 3);
        let e = batched_group_coords(23, &[(23, 5), (21, 5), (19, 5), (18, 5)]).unwrap_err();
        assert!(e.starts_with(R2_NOT_LIVE) && e.contains("block 3"), "{e}");
        // a 3-coordinate block over 5 takes atom 3 on r_1, a pad coordinate
        assert!(batched_group_coords(5, &[(3, 4)]).unwrap_err().starts_with(R2_NOT_LIVE));
        // the pad-count form agrees on a single block
        assert_eq!(batched_group_coords(5, &[(3, 3)]).unwrap(), group_coords_live(5, 2, 3).unwrap());
    }

    /// MREF2 DEGTABLE rows and the msc KAT CLASS rows: `d'` per round under the v4 group rule.
    #[test]
    fn degree_tables_equal_the_mref2_rows() {
        let mut n = 0;
        for line in KAT_M2.lines().filter(|l| l.starts_with("DEGTABLE")) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let want: Vec<usize> = f[2].split(',').map(|x| x.parse().unwrap()).collect();
            let groups: Vec<MaskGroup> = match f[1] {
                "weight_raised" => vec![MaskGroup::Atom],
                "ft_level" => vec![MaskGroup::FtLevel],
                "two_atoms" => vec![MaskGroup::Atom; 2],
                "twenty_atoms_23" => vec![MaskGroup::Atom; 20],
                x => panic!("unknown DEGTABLE row {x}"),
            };
            assert_eq!(degree_table_groups(2, want.len(), &groups).unwrap(), want, "{line}");
            n += 1;
        }
        assert_eq!(n, 4);
        let mut m = 0;
        for line in KAT_M2.lines().filter(|l| l.starts_with("CLASS")) {
            let name = line.split_whitespace().nth(1).unwrap();
            let k: usize = kf(line, "k=").parse().unwrap();
            let want: Vec<usize> = kf(line, "dprime=").split(',').map(|x| x.parse().unwrap()).collect();
            let (d, groups): (usize, Vec<MaskGroup>) = match name {
                "weight_msc" | "plain_full" => (2, vec![]),
                "weight_msc_raised" => (2, vec![MaskGroup::Atom]),
                "requant_d3" => (3, vec![MaskGroup::Atom]),
                "exp_e3_d4" => (4, vec![MaskGroup::Atom]),
                "port_d3" => (3, vec![]),
                "ft_level_dt4" => (2, vec![MaskGroup::FtLevel]),
                x => panic!("unknown CLASS row {x}"),
            };
            assert_eq!(degree_table_groups(d, k, &groups).unwrap(), want, "{line}");
            m += 1;
        }
        assert_eq!(m, 7);
    }

    #[test]
    fn schedule_has_the_spec_round_count() {
        assert_eq!(schedule_ks(16).len(), 16 * 83 + 2);
        assert_eq!(schedule_ks(16).iter().sum::<usize>(), 12_108);
        assert_eq!(schedule_ks(1).iter().sum::<usize>(), 755 + 28);
    }

    /// Index of the first instance whose `k` differs (the `MSC schedule mismatch at instance i` site).
    fn first_mismatch(a: &[usize], b: &[usize]) -> Option<usize> {
        a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len())))
    }

    #[test]
    fn schedule_ks_dims_at_1b_equals_schedule_ks() {
        for l in [1u32, 2, 16] {
            let d = SchedDims::one_b(l);
            assert_eq!(schedule_ks_fwd_dims(&d).unwrap(), schedule_ks(l));
            assert_eq!(schedule_ks_dims(&d, false).unwrap(), schedule_ks(l));
            assert_eq!(schedule_ks_fwd_dims(&d).unwrap().len(), fwd_instances(l, 32, 8));
        }
        assert_eq!(fwd_instances(16, 32, 8), 1330);
        // the 1B backward list: per layer 32 wq^T and 8 x (wk^T, wv^T) at 6, 32 wo^T at 11, then 13, 13, 11
        let b = schedule_ks_bwd_dims(&SchedDims::one_b(2)).unwrap();
        assert_eq!(b.len(), bwd_instances(2, 32, 8));
        assert_eq!(b.len(), 2 * 83 + 1);
        assert_eq!(b.iter().sum::<usize>(), 2 * (32 * 6 + 16 * 6 + 32 * 11 + 13 + 13 + 11) + 17);
    }

    #[test]
    fn nano_forward_schedule_is_804_rounds_in_106_instances() {
        let d = SchedDims::nano();
        let f = schedule_ks_fwd_dims(&d).unwrap();
        assert_eq!((f.len(), f.iter().sum::<usize>()), (106, 804));
        assert_eq!(f.len(), fwd_instances(8, 4, 1));
        assert_eq!((f[0], f[105]), (8, 12));
        let layer = [vec![10, 8, 8], [6, 8].repeat(4), vec![8, 8]].concat();
        assert_eq!(layer.iter().sum::<usize>(), 98);
        assert_eq!(layer.len(), 13);
        for l in 0..8 {
            assert_eq!(f[1 + 13 * l..1 + 13 * (l + 1)], layer[..], "layer {l}");
        }
        assert_eq!(schedule_ks_dims(&d, false).unwrap(), f);
    }

    #[test]
    fn nano_backward_schedule_is_780_rounds_in_105_instances_in_the_2_5_order() {
        let d = SchedDims::nano();
        let b = schedule_ks_bwd_dims(&d).unwrap();
        assert_eq!((b.len(), b.iter().sum::<usize>()), (105, 780));
        assert_eq!(b.len(), bwd_instances(8, 4, 1));
        // wq^T x4, wk^T, wv^T (k = 6); wo^T x4 (k = 8); gate^T, up^T (k = 10); down^T (k = 8)
        let layer = [vec![6; 4], vec![6, 6], vec![8; 4], vec![10, 10, 8]].concat();
        assert_eq!((layer.len(), layer.iter().sum::<usize>()), (13, 96));
        for l in 0..8 {
            assert_eq!(b[13 * l..13 * (l + 1)], layer[..], "layer {l}");
        }
        assert_eq!(b[104], 12, "unembed^T closes the list");
        // the proof-wide list: forward, then backward; instance 106 is the first backward one
        let all = schedule_ks_dims(&d, true).unwrap();
        assert_eq!((all.len(), all.iter().sum::<usize>()), (211, 1584));
        assert_eq!(all[..106], schedule_ks_fwd_dims(&d).unwrap()[..]);
        assert_eq!(all[106..], b[..]);
    }

    /// M2-c (sprint spec 3.2): the `wq^T` block (k = 6) and the `wo^T` block (k = 8) swapped is a
    /// schedule mismatch at instance 106. Control: the honest list has none. A swap of `wq^T`
    /// and `wk^T` alone keeps every `k` (all 6), so the k schedule cannot see it: the weight-slot
    /// offset of the closing claim does (recorded here as a finding, not a pass).
    #[test]
    fn m2c_a_swapped_block_is_a_mismatch_at_instance_106() {
        let d = SchedDims::nano();
        let honest = schedule_ks_dims(&d, true).unwrap();
        assert_eq!(first_mismatch(&honest, &honest), None, "control");
        let mut bad = honest.clone();
        for j in 0..4 {
            bad.swap(106 + j, 106 + 6 + j); // wq^T(h) <-> wo^T(h)
        }
        assert_eq!(first_mismatch(&honest, &bad), Some(106));
        let mut kv = honest.clone();
        kv.swap(106, 110); // wq^T(3) <-> wk^T
        assert_eq!(first_mismatch(&honest, &kv), None, "wq^T, wk^T, wv^T all have k = d_h");
    }

    #[test]
    fn schedule_dims_are_refused_by_name() {
        let ok = SchedDims::nano();
        for bad in [
            SchedDims { layers: 0, ..ok },
            SchedDims { n_kv_heads: 0, ..ok },
            SchedDims { n_kv_heads: 3, ..ok },
            SchedDims { nd: 0, ..ok },
            SchedDims { nvocab: 0, ..ok },
        ] {
            assert!(schedule_ks_dims(&bad, true).unwrap_err().starts_with("msc schedule dims"), "{bad:?}");
        }
    }

    /// An honest masked instance built by [`MaskedSc`] verifies under D2's
    /// `verify_instance` (full-round form until the verifier part moves to
    /// form (b)); the closing claim value equals `eps c W(g) + S(g)`.
    #[test]
    fn honest_masked_instance_is_accepted_by_the_separate_verifier() {
        for k in [1usize, 2, 4] {
            let n = 1usize << k;
            let lay0 = crate::fasr_next::msc::MscLayout::pe(4096, 16).expect("layout");
            let a: Vec<B> = (0..n as u64).map(|i| rnd(1, i)).collect();
            let w: Vec<B> = (0..n as u64).map(|i| rnd(2, i)).collect();
            let effs: Vec<[C; 3]> = (0..k as u64)
                .map(|j| {
                    let mut cells = [B::from(0u64); 16];
                    for e in 0..3usize {
                        for t in 0..3usize {
                            cells[(crate::fasr_next::msc::mask_cell(&lay0, 0, 0, e, t) - lay0.base()) as usize] = rnd(3, 9 * j + 3 * e as u64 + t as u64);
                        }
                    }
                    eff_from_block::<C>(&cells)
                })
                .collect();
            let mu: C = a.iter().zip(&w).fold(C::zero(), |s, (&x, &y)| s + C::from_base(x * y));
            let mut ch = Blake3Chain::new(b"msc-test", 0, C::FIELD_ID, &[0u8; 32]);
            let root6 = [7u8; 32];
            ch.absorb(crate::fasr_next::tags::MSC_ROOT6, &root6);
            let mu_t = MaskedSc::<C>::mu_t(&effs);
            absorb_ext(&mut ch, MSC_MU_T, &[mu_t]);
            let eps = C::challenge(&mut ch, MSC_EPS);
            let mut sc = MaskedSc::new(effs.clone(), eps);
            let (mut aa, mut ww): (Vec<C>, Vec<C>) = (a.iter().map(|&x| C::from_base(x)).collect(), w.iter().map(|&x| C::from_base(x)).collect());
            let (mut rounds, mut g, mut v) = (Vec::new(), Vec::new(), C::zero());
            for _ in 0..k {
                let half = aa.len() / 2;
                let mut gv = [C::zero(); 3];
                for (t, gt) in gv.iter_mut().enumerate() {
                    let tt = C::from_base(B::from(t as u64));
                    for p in 0..half {
                        *gt += (aa[2 * p] + tt * (aa[2 * p + 1] - aa[2 * p])) * (ww[2 * p] + tt * (ww[2 * p + 1] - ww[2 * p]));
                    }
                }
                let h = sc.round(gv);
                absorb_ext(&mut ch, SC_ROUND, &[h[0], h[2]]);
                let r = C::challenge(&mut ch, SC_CH);
                v = interp_at(&h, r).unwrap();
                sc.fold(r);
                aa = (0..half).map(|p| aa[2 * p] + r * (aa[2 * p + 1] - aa[2 * p])).collect();
                ww = (0..half).map(|p| ww[2 * p] + r * (ww[2 * p + 1] - ww[2 * p])).collect();
                rounds.push(vec![h[0], h[2]]);
                g.push(r);
            }
            let c = aa[0];
            absorb_ext(&mut ch, SC_FINALS, &[c]);
            // the value of the closing claim: eps c W(g) + sum_j s_j(g_j)
            let sg = g.iter().zip(&effs).fold(C::zero(), |s, (&gj, e)| s + ev(e, gj));
            assert_eq!(v, eps * c * ww[0] + sg, "k = {k}: v = eps F(g) + S(g)");
            let mine = MaskedSc::<C>::closing(eps, &g, c, v, crate::fasr_next::msc::MscLayout::pe(4096, 16).expect("layout").base(), 0, 0, k as u32, &|g: &[C]| g.to_vec()).expect("closing");
            // the verifier on a fresh chain
            let mut vch = Blake3Chain::new(b"msc-test", 0, C::FIELD_ID, &[0u8; 32]);
            let lay = crate::fasr_next::msc::MscLayout::pe(4096, 16).expect("layout");
            let mut ctx = MscCtx::begin(&mut vch, root6, lay);
            let sp = MscSpec { first_round: 0, k, mu, w_offset: 0, w_log: k as u32, w_point: &|g: &[C]| g.to_vec() };
            let pf = MscProof { mu_t, rounds, c };
            let theirs = verify_instance(&mut ctx, &sp, &pf).expect("the verifier accepts");
            assert_eq!(theirs, mine, "k = {k}: the closing claim equals the verifier's");
        }
    }

    fn unhex(h: &str) -> Vec<u8> {
        (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// The KAT init digest binds the challenge field: without field_k3 it differs.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn tview_kat_init_digest_is_bound_to_field_k3() {
        let t = crate::transcript::Transcript::new(b"c2p-kat-c2-tview");
        let d: String = t.digest().iter().map(|b| format!("{b:02x}")).collect();
        assert_ne!(d, KAT_A_K2_INIT, "a k2 build must not reproduce the k3 KAT init");
    }

    /// Byte check against ZKKAT's t-view KAT (chain A_k2, events 0 to 7) through ZKV's view.
    #[cfg(feature = "field_k3")]
    #[test]
    fn tview_equals_the_zkkat_kat() {
        use crate::fasr_next::fs::{FsChain, Tag};
        use crate::fasr_next::tview::TView;
        use crate::goldilocks::Goldilocks;
        let mut t = crate::transcript::Transcript::new(b"c2p-kat-c2-tview");
        assert_eq!(t.digest().iter().map(|b| format!("{b:02x}")).collect::<String>(), KAT_A_K2_INIT, "init digest");
        for (n, (kind, tag, input, digest, ch)) in KAT_A_K2.iter().enumerate() {
            let want = unhex(input);
            let tagb: &'static [u8] = Box::leak(tag.as_bytes().to_vec().into_boxed_slice());
            if n < 2 {
                t.absorb_bytes(&want); // the 2 setup events are the KAT's own bytes
            } else if *kind == "ABSORB" {
                let payload = want[2 + tagb.len() + 8..].to_vec();
                TView::new(&mut t).absorb(Tag::new(tagb), &payload);
            } else {
                let c = TView::new(&mut t).squeeze_coords(Tag::new(tagb), 3);
                let got: Vec<String> = c.iter().map(|x: &Goldilocks| format!("{:016x}", crate::fasr_next::field::canon(*x))).collect();
                assert_eq!(&got[..], &ch.unwrap()[..], "challenge at event {n}");
            }
            let hex: String = t.digest().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(&hex, digest, "digest after event {n} ({tag})");
        }
    }

    #[test]
    fn v4_groups_take_coordinates_from_the_last_round_and_ft_raises_by_2() {
        use MaskGroup::*;
        // 20 atoms on 23 rounds: t_g = 22 - g, the last 20 rounds, never r_0 .. r_2
        let v = degree_table_groups(2, 23, &[Atom; 20]).unwrap();
        assert_eq!(v.iter().filter(|&&x| x == 3).count(), 20);
        assert!(v[..3].iter().all(|&x| x == 2) && v[3..].iter().all(|&x| x == 3));
        assert_eq!(group_coord(23, 0).unwrap(), 22);
        assert_eq!(group_coord(23, 19).unwrap(), 3);
        // FT level: d'_t = 4 at d_t = 2, not 3 (plant ft_plus_one)
        assert_eq!(degree_table_groups(2, 6, &[FtLevel]).unwrap(), vec![2, 2, 2, 2, 2, 4]);
        assert_eq!(degree_table_groups(2, 6, &[FtLevel, Atom]).unwrap(), vec![2, 2, 2, 2, 3, 4]);
        // refusals by name
        assert!(degree_table_groups(2, 3, &[Atom; 4]).unwrap_err().contains("no fresh coordinate"));
        assert!(degree_table_groups(3, 4, &[FtLevel]).unwrap_err().contains("wants 2"));
        assert!(degree_table_groups(7, 4, &[Atom]).unwrap_err().contains("no block form"));
        assert!(degree_table_groups(2, 0, &[]).is_err());
    }

    /// DEV (PROOF still owes the masked-finals reference). By hand, r_t = 2, m = 5,
    /// V = 7: kappa = 2 (1 - 2) = -2, A = 7 + 5 (-2) = -3. kappa(0) = kappa(1) = 0.
    /// With m = (0, 1, 0) = X: A - V = X kappa, coordinates (0, -2, 0), outside the
    /// B-line of kappa = (-2, 0, 0): all 3 coordinates of V are masked.
    #[test]
    fn masked_final_by_hand() {
        let c = |x: u64| C::from_base(B::from(x));
        let m5 = scalar_from_words::<C>(&[5, 0, 0]);
        assert_eq!(m5, c(5));
        let a = masked_final::<C>(c(7), m5, c(2));
        assert_eq!(a, -c(3));
        assert_ne!(a, c(7), "the m kappa term must move the final");
        assert_eq!(masked_final::<C>(c(7), m5, c(0)), c(7));
        assert_eq!(masked_final::<C>(c(7), m5, c(1)), c(7));
        let x = C::basis(1);
        let mx = scalar_from_words::<C>(&[0, 1, 0]);
        assert_eq!(mx, x);
        assert_eq!(masked_final::<C>(c(7), mx, x), c(7) + (x - x * x) * x);
        let d = (masked_final::<C>(c(7), mx, c(2)) - c(7)).coords();
        let k = (c(2) * (c(1) - c(2))).coords();
        let cross = (0..3).any(|i| (0..3).any(|j| d[i] * k[j] != d[j] * k[i]));
        assert!(cross, "A - V must leave the B-line of kappa(r_t)");
    }
}

#[cfg(test)]
#[path = "msc_raised_tests.rs"]
mod raised;
