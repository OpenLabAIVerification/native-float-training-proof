//! Head, loss and embedding backward as a CPU oracle (spec 3.4 "Oracle", 3.6).
//! Author: Deepak Buddha (Lane 6, the separate author).
//!
//! Exact over Goldilocks, from the spec text only (no prover code read):
//!
//! * Targets `tgt = shift(token one-hot) x loss mask` (`S x V`, the oracle-6
//!   slot): row `i` aims at `tokens[i + 1]` and is kept iff `loss_mask[i + 1]`;
//!   row `S - 1` has no target and is always masked.
//! * CE gradient `g_logits = rowmask (P - onehot) * mant` (declared binary
//!   exponent `-shift` from [`CeScale`], FP32 RNE of `1 / N`, no field inverse),
//!   `N = sum rowmask`. The softmax output `P` is an input (the exp and softmax
//!   sites are other units). `N = 0` is refused by name.
//! * Tied embedding `E` (`V x d`): `g_E = scatter(tokens, gx0) + g_logits^T z`
//!   (the input use plus the transposed head part), `z` the head input after
//!   the final norm and its gain. The scatter sorts by `(token, position)` and
//!   sums segments, like a kernel with no atomics.
//! * Norm gains: `y = n gamma` gives `g_n = g gamma` and `g_gamma = sum_rows g n`.
//!
//! The KAT edge cases of the spec are built in ([`kat_inputs`]): pad tokens, a
//! repeated token (scatter collision), position `S - 1`, an all-masked row, a
//! target at the argmax and at the argmin of its row.

use super::bwd_ref::drms;
use super::{digest_hex, gl, Mat, SplitMix};
use crate::skel::v4v::bwd_head::CeScale;

/// A refusal by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadRefusal {
    /// Every row is masked (`N = 0`): the loss has no terms.
    AllMasked,
    /// A token id is not below the vocabulary size.
    TokenOutOfVocab { pos: usize, token: u32 },
    /// A shape does not match.
    Shape(&'static str),
}

/// Planted mutants of the reference (each must change the KAT digests).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HeadCfg {
    /// The target is `tokens[i]`, not `tokens[i + 1]` (no shift).
    pub no_shift: bool,
    /// The loss mask is ignored (every row but `S - 1` counts).
    pub no_mask: bool,
    /// The scale is `1 / S`, not `1 / N`.
    pub n_is_s: bool,
    /// A scatter collision keeps the last row instead of the sum.
    pub scatter_overwrite: bool,
}

impl HeadCfg {
    pub const SPEC: HeadCfg = HeadCfg { no_shift: false, no_mask: false, n_is_s: false, scatter_overwrite: false };
    pub fn mutants() -> Vec<(&'static str, HeadCfg)> {
        let b = Self::SPEC;
        vec![
            ("no_shift", HeadCfg { no_shift: true, ..b }),
            ("no_mask", HeadCfg { no_mask: true, ..b }),
            ("n_is_s", HeadCfg { n_is_s: true, ..b }),
            ("scatter_overwrite", HeadCfg { scatter_overwrite: true, ..b }),
        ]
    }
}

/// The per-row mask after the shift: row `i < S - 1` is kept iff `loss_mask[i + 1]`.
/// `loss_mask` is token-indexed (bit `t` scores token `t`; bit 0 is unused, bit
/// `S - 1` may be on); the verifier's `bwd_head::RowMask::from_tokens` is this map.
pub fn row_mask(cfg: HeadCfg, loss_mask: &[bool]) -> Vec<bool> {
    let s = loss_mask.len();
    (0..s)
        .map(|i| {
            if cfg.no_mask {
                i + 1 < s
            } else if cfg.no_shift {
                loss_mask[i]
            } else {
                i + 1 < s && loss_mask[i + 1]
            }
        })
        .collect()
}

fn target_of(cfg: HeadCfg, tokens: &[u32], i: usize) -> Option<u32> {
    if cfg.no_shift {
        Some(tokens[i])
    } else {
        tokens.get(i + 1).copied()
    }
}

/// The committed `tgt` slot (`S x V`): the shifted one-hot times the row mask.
pub fn tgt_matrix(cfg: HeadCfg, tokens: &[u32], loss_mask: &[bool], vocab: usize) -> Result<Mat, HeadRefusal> {
    if tokens.len() != loss_mask.len() {
        return Err(HeadRefusal::Shape("tokens and loss_mask"));
    }
    if let Some((pos, &token)) = tokens.iter().enumerate().find(|&(_, &t)| t as usize >= vocab) {
        return Err(HeadRefusal::TokenOutOfVocab { pos, token });
    }
    let rm = row_mask(cfg, loss_mask);
    let mut m = Mat::zeros(tokens.len(), vocab);
    for i in 0..tokens.len() {
        if let (true, Some(t)) = (rm[i], target_of(cfg, tokens, i)) {
            m.set(i, t as usize, 1);
        }
    }
    Ok(m)
}

/// The CE gradient and the facts the verifier binds.
#[derive(Clone, Debug)]
pub struct CeGrad {
    /// `S x V`: `rowmask (P - onehot) * scale.mant` (declared exponent `exp2`).
    pub grad: Mat,
    /// `S x V`: the `tgt` slot.
    pub tgt: Mat,
    /// Number of unmasked rows.
    pub n: u64,
    /// FP32 RNE reciprocal [`CeScale`] (`mant * 2^-shift`, never `N^-1 mod p`).
    pub scale: CeScale,
    /// Declared binary exponent of `grad` (`scale.exp2() == -(scale.shift as i32)`).
    pub exp2: i32,
    pub rowmask: Vec<bool>,
}

/// `g_logits = rowmask (P - onehot) * scale.mant` (declared exponent `scale.exp2()`)
/// with the shift, mask, and FP32 RNE [`CeScale`] reciprocal of the spec (no field inverse).
pub fn ce_grad_cfg(cfg: HeadCfg, p: &Mat, tokens: &[u32], loss_mask: &[bool]) -> Result<CeGrad, HeadRefusal> {
    if p.r != tokens.len() {
        return Err(HeadRefusal::Shape("P rows and tokens"));
    }
    let tgt = tgt_matrix(cfg, tokens, loss_mask, p.c)?;
    let rowmask = row_mask(cfg, loss_mask);
    let n = rowmask.iter().filter(|&&m| m).count() as u64;
    if n == 0 {
        return Err(HeadRefusal::AllMasked);
    }
    let denom_n = if cfg.n_is_s { tokens.len() as u64 } else { n };
    let scale = CeScale::of_count(denom_n).ok_or(HeadRefusal::AllMasked)?;
    let mult = u64::from(scale.mant);
    let mut grad = Mat::zeros(p.r, p.c);
    for i in 0..p.r {
        if !rowmask[i] {
            continue;
        }
        for v in 0..p.c {
            grad.set(i, v, gl::mul(gl::sub(p.at(i, v), tgt.at(i, v)), mult));
        }
    }
    Ok(CeGrad { grad, tgt, n, scale, exp2: scale.exp2(), rowmask })
}

pub fn ce_grad(p: &Mat, tokens: &[u32], loss_mask: &[bool]) -> Result<CeGrad, HeadRefusal> {
    ce_grad_cfg(HeadCfg::SPEC, p, tokens, loss_mask)
}

/// `g_z = g_logits E` (`S x d`) for `logits = z E^T`.
pub fn head_dgrad(g_logits: &Mat, e: &Mat) -> Mat {
    g_logits.matmul(e)
}

/// The head part of `g_E`: `g_logits^T z` (`V x d`).
pub fn head_wgrad_t(g_logits: &Mat, z: &Mat) -> Mat {
    g_logits.t().matmul(z)
}

/// The input part of `g_E`: row `v` is the sum of `gx0[i]` over `tokens[i] = v`.
/// Sorts by `(token, position)` and sums segments (no atomics).
pub fn embed_scatter(cfg: HeadCfg, tokens: &[u32], gx0: &Mat, vocab: usize) -> Result<Mat, HeadRefusal> {
    if tokens.len() != gx0.r {
        return Err(HeadRefusal::Shape("tokens and gx0"));
    }
    if let Some((pos, &token)) = tokens.iter().enumerate().find(|&(_, &t)| t as usize >= vocab) {
        return Err(HeadRefusal::TokenOutOfVocab { pos, token });
    }
    let mut order: Vec<usize> = (0..tokens.len()).collect();
    order.sort_by_key(|&i| (tokens[i], i));
    let mut o = Mat::zeros(vocab, gx0.c);
    for &i in &order {
        let t = tokens[i] as usize;
        for j in 0..gx0.c {
            let v = if cfg.scatter_overwrite { gx0.at(i, j) } else { gl::add(o.at(t, j), gx0.at(i, j)) };
            o.set(t, j, v);
        }
    }
    Ok(o)
}

/// `y = n gamma` (row broadcast of the gain).
pub fn gain_fwd(n: &Mat, gamma: &[u64]) -> Mat {
    assert_eq!(n.c, gamma.len(), "gain width");
    Mat::from_fn(n.r, n.c, |i, j| gl::mul(n.at(i, j), gamma[j]))
}

/// `g_n = g gamma`.
pub fn gain_dn(g: &Mat, gamma: &[u64]) -> Mat {
    gain_fwd(g, gamma)
}

/// `g_gamma_j = sum_i g_ij n_ij` (the D-s unit over rows).
pub fn gain_grad(g: &Mat, n: &Mat) -> Vec<u64> {
    assert_eq!((g.r, g.c), (n.r, n.c), "gain_grad shape");
    (0..g.c).map(|j| (0..g.r).fold(0, |a, i| gl::add(a, gl::mul(g.at(i, j), n.at(i, j))))).collect()
}

/// The loss mask of a token list that marks `pad` as not counted.
pub fn loss_mask_from_pad(tokens: &[u32], pad: u32) -> Vec<bool> {
    tokens.iter().map(|&t| t != pad).collect()
}

// ---- the whole head, composed

/// Shape of a head KAT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadDims {
    pub s: usize,
    pub d: usize,
    pub v: usize,
}

impl HeadDims {
    /// Llama Nano 8M: `S = 256`, `d = 256`, `V = 4096`.
    pub const NANO: HeadDims = HeadDims { s: 256, d: 256, v: 4096 };
    pub const SMALL: HeadDims = HeadDims { s: 16, d: 8, v: 32 };
}

/// The pad token id of the KATs.
pub const PAD_ID: u32 = 0;

/// Where the edge cases sit in a KAT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KatInfo {
    pub argmax_row: usize,
    pub argmin_row: usize,
    pub masked_row: usize,
    pub collision_token: u32,
    pub first_pad_pos: usize,
}

/// The inputs of the head backward.
#[derive(Clone, Debug)]
pub struct HeadInputs {
    pub dims: HeadDims,
    pub tokens: Vec<u32>,
    pub loss_mask: Vec<bool>,
    /// `V x d`, the tied embedding.
    pub e: Mat,
    pub gamma: Vec<u64>,
    /// `S x d`: the input of the final norm.
    pub x_l: Mat,
    /// The final norm's row scales.
    pub r: Vec<u64>,
    /// `S x V`: the softmax output of the logits (rows sum to 1).
    pub p: Mat,
    /// `S x d`: the gradient arriving at the embedding output from layer 0.
    pub gx0: Mat,
    pub info: KatInfo,
}

/// The gradients of the head.
#[derive(Clone, Debug)]
pub struct HeadGrads {
    pub g_logits: Mat,
    pub tgt: Mat,
    pub n: u64,
    pub ce_scale: CeScale,
    pub g_z: Mat,
    pub g_gamma: Vec<u64>,
    pub g_n: Mat,
    pub g_x_l: Mat,
    pub drms_dot: Vec<u64>,
    pub g_e_scatter: Mat,
    pub g_e_head: Mat,
    pub g_embedding: Mat,
}

fn fix_sum(p: &mut Mat, row: usize, col: usize) {
    let s = (0..p.c).filter(|&j| j != col).fold(0, |a, j| gl::add(a, p.at(row, j)));
    p.set(row, col, gl::sub(1, s));
}

/// The deterministic KAT inputs of `(dims, seed)` with the spec's edge cases:
/// the last quarter of the tokens is the pad id (their targets are masked),
/// positions 1, 2 and 5 hold 1 token (a scatter collision), position `S/2`
/// is masked (an all-masked row at `S/2 - 1`), row `S - 1` is masked by the
/// shift, row 3 has its target at the argmax of `P` and row 4 at the argmin.
pub fn kat_inputs(dims: HeadDims, seed: u64) -> HeadInputs {
    let HeadDims { s, d, v } = dims;
    assert!(s >= 16 && v >= 8 && d >= 2, "KAT shape");
    let mut r = SplitMix(seed);
    let mut tokens: Vec<u32> = (0..s).map(|_| 1 + r.below(v as u64 - 1) as u32).collect();
    let first_pad_pos = s - s / 4;
    for t in tokens.iter_mut().skip(first_pad_pos) {
        *t = PAD_ID;
    }
    let collision_token = (v - 1) as u32;
    for &i in &[1usize, 2, 5] {
        tokens[i] = collision_token;
    }
    let mut loss_mask = loss_mask_from_pad(&tokens, PAD_ID);
    loss_mask[s / 2] = false;
    let mut p = Mat::zeros(s, v);
    for i in 0..s {
        for j in 1..v {
            p.set(i, j, r.below(7));
        }
        fix_sum(&mut p, i, 0);
    }
    let (argmax_row, argmin_row) = (3usize, 4usize);
    for (row, val) in [(argmax_row, 1000i64), (argmin_row, -1000)] {
        let t = tokens[row + 1] as usize;
        p.set(row, t, gl::from_i64(val));
        fix_sum(&mut p, row, (t + 1) % v);
    }
    let e = r.mat(v, d, 3);
    let gamma = (0..d).map(|_| 1 + r.below(5)).collect();
    let x_l = r.mat(s, d, 3);
    let rr = (0..s).map(|_| 1 + r.below(6)).collect();
    let gx0 = r.mat(s, d, 3);
    let info = KatInfo { argmax_row, argmin_row, masked_row: s / 2 - 1, collision_token, first_pad_pos };
    HeadInputs { dims, tokens, loss_mask, e, gamma, x_l, r: rr, p, gx0, info }
}

fn rows_scaled(x: &Mat, r: &[u64]) -> Mat {
    Mat::from_fn(x.r, x.c, |i, j| gl::mul(x.at(i, j), r[i]))
}

/// The whole head backward: CE gradient, head dgrad, norm-gain gradient, final
/// d-RMSNorm, and the tied embedding gradient (scatter plus the transposed head part).
pub fn head_bwd_cfg(cfg: HeadCfg, i: &HeadInputs) -> Result<HeadGrads, HeadRefusal> {
    let ce = ce_grad_cfg(cfg, &i.p, &i.tokens, &i.loss_mask)?;
    let n_hat = rows_scaled(&i.x_l, &i.r);
    let z = gain_fwd(&n_hat, &i.gamma);
    let g_z = head_dgrad(&ce.grad, &i.e);
    let g_gamma = gain_grad(&g_z, &n_hat);
    let g_n = gain_dn(&g_z, &i.gamma);
    let (g_x_l, drms_dot) = drms(&g_n, &i.x_l, &i.r);
    let g_e_scatter = embed_scatter(cfg, &i.tokens, &i.gx0, i.dims.v)?;
    let g_e_head = head_wgrad_t(&ce.grad, &z);
    let g_embedding = g_e_scatter.add(&g_e_head);
    Ok(HeadGrads {
        g_logits: ce.grad,
        tgt: ce.tgt,
        n: ce.n,
        ce_scale: ce.scale,
        g_z,
        g_gamma,
        g_n,
        g_x_l,
        drms_dot,
        g_e_scatter,
        g_e_head,
        g_embedding,
    })
}

pub fn head_bwd(i: &HeadInputs) -> Result<HeadGrads, HeadRefusal> {
    head_bwd_cfg(HeadCfg::SPEC, i)
}

/// `(name, digest)` of every output of [`head_bwd`] on the KAT of `(dims, seed)`.
pub fn kat_digests_cfg(cfg: HeadCfg, dims: HeadDims, seed: u64) -> Vec<(&'static str, String)> {
    let g = head_bwd_cfg(cfg, &kat_inputs(dims, seed)).expect("KAT inputs are valid");
    let m = |x: &Mat| digest_hex(&x.v);
    vec![
        ("g_logits", m(&g.g_logits)),
        ("tgt", m(&g.tgt)),
        ("n", digest_hex(&[g.n])),
        ("g_z", m(&g.g_z)),
        ("g_gamma", digest_hex(&g.g_gamma)),
        ("g_x_l", m(&g.g_x_l)),
        ("drms_dot", digest_hex(&g.drms_dot)),
        ("g_e_scatter", m(&g.g_e_scatter)),
        ("g_e_head", m(&g.g_e_head)),
        ("g_embedding", m(&g.g_embedding)),
    ]
}

pub fn kat_digests(dims: HeadDims, seed: u64) -> Vec<(&'static str, String)> {
    kat_digests_cfg(HeadCfg::SPEC, dims, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 0x7E57_0001;

    fn small() -> HeadInputs {
        kat_inputs(HeadDims::SMALL, SEED)
    }

    #[test]
    fn the_shift_and_the_row_mask() {
        let lm = [true, true, false, true, true];
        assert_eq!(row_mask(HeadCfg::SPEC, &lm), vec![true, false, true, true, false], "row i keeps lm[i+1]; S-1 is masked");
        let tokens = [9u32, 4, 7, 4, 2];
        let t = tgt_matrix(HeadCfg::SPEC, &tokens, &lm, 10).unwrap();
        assert_eq!(t.at(0, 4), 1, "row 0 aims at tokens[1]");
        assert_eq!(t.at(2, 4), 1, "row 2 aims at tokens[3]");
        assert_eq!(t.at(3, 2), 1, "row 3 aims at tokens[4]");
        for j in 0..10 {
            assert_eq!(t.at(1, j), 0, "row 1 is masked (lm[2] = false)");
            assert_eq!(t.at(4, j), 0, "position S-1 has no target");
        }
        assert_eq!(t.v.iter().sum::<u64>(), 3);
    }

    #[test]
    fn ce_gradient_rows_sum_to_zero_and_masked_rows_vanish() {
        let i = small();
        let ce = ce_grad(&i.p, &i.tokens, &i.loss_mask).unwrap();
        let s = i.dims.s;
        let expect_n = (0..s - 1).filter(|&r| i.loss_mask[r + 1]).count() as u64;
        assert_eq!(ce.n, expect_n);
        let want_scale = CeScale::of_count(expect_n).unwrap();
        assert_eq!(ce.scale, want_scale);
        assert_eq!(ce.exp2, want_scale.exp2());
        let mult = u64::from(ce.scale.mant);
        assert_ne!(mult, gl::inv(ce.n).unwrap(), "CeScale uses FP32 RNE mantissa, never N^-1 mod p");
        for r in 0..s {
            let sum = (0..i.dims.v).fold(0, |a, j| gl::add(a, ce.grad.at(r, j)));
            assert_eq!(sum, 0, "row {r}: P and the one-hot both sum to 1");
            if !ce.rowmask[r] {
                assert!((0..i.dims.v).all(|j| ce.grad.at(r, j) == 0), "masked row {r}");
            }
        }
        // the entry formula
        let (r, tk) = (i.info.argmax_row, i.tokens[i.info.argmax_row + 1] as usize);
        assert_eq!(ce.grad.at(r, tk), gl::mul(gl::sub(i.p.at(r, tk), 1), mult));
        let other = (tk + 2) % i.dims.v;
        assert_eq!(ce.grad.at(r, other), gl::mul(i.p.at(r, other), mult));
    }

    #[test]
    fn ce_grad_n255_uses_fp32_rne_mantissa_and_refuses_field_inverse() {
        let (s, v) = (256usize, 4usize);
        let tokens: Vec<u32> = (0..s as u32).map(|k| k % v as u32).collect();
        let loss_mask = vec![true; s];
        let mut p = Mat::zeros(s, v);
        for r in 0..s {
            p.set(r, 0, 2);
            p.set(r, 1, 3);
            p.set(r, 2, gl::from_i64(-4));
            p.set(r, 3, 0);
        }
        let ce = ce_grad(&p, &tokens, &loss_mask).unwrap();
        assert_eq!(ce.n, 255);
        assert_eq!(ce.scale, CeScale { n: 255, bits: 0x3B80_8081, mant: 8_421_505, shift: 31 });
        assert_eq!(ce.exp2, -31);
        assert_ne!(u64::from(ce.scale.mant), gl::inv(255).unwrap());
        assert_eq!(gl::inv(255).unwrap(), 18_374_403_896_593_350_657);
        let tgt0 = tokens[1] as usize;
        assert_eq!(ce.grad.at(0, tgt0), gl::mul(gl::sub(p.at(0, tgt0), 1), 8_421_505));
        assert!((0..v).all(|j| ce.grad.at(s - 1, j) == 0), "row S-1 masked");
        let ce_s = ce_grad_cfg(HeadCfg { n_is_s: true, ..HeadCfg::SPEC }, &p, &tokens, &loss_mask).unwrap();
        assert_eq!(ce_s.scale, CeScale::of_count(256).unwrap());
        assert_ne!(ce.grad, ce_s.grad);
    }

    #[test]
    fn the_kat_has_every_edge_case() {
        let i = small();
        let (s, v) = (i.dims.s, i.dims.v);
        // pad tokens: a tail of pad ids, whose targets are masked
        assert!(i.tokens[i.info.first_pad_pos..].iter().all(|&t| t == PAD_ID));
        let ce = ce_grad(&i.p, &i.tokens, &i.loss_mask).unwrap();
        for r in i.info.first_pad_pos - 1..s {
            assert!(!ce.rowmask[r], "row {r} aims at a pad target or past the end");
        }
        // a repeated token
        assert_eq!([1usize, 2, 5].iter().filter(|&&p| i.tokens[p] == i.info.collision_token).count(), 3);
        // position S - 1
        assert!(!ce.rowmask[s - 1]);
        // an all-masked row in the middle
        assert!(!ce.rowmask[i.info.masked_row]);
        assert!((0..v).all(|j| ce.grad.at(i.info.masked_row, j) == 0));
        // targets at the argmax and the argmin (signed lifts)
        let lift = |r: usize, j: usize| gl::to_i64(i.p.at(r, j));
        let (ra, rb) = (i.info.argmax_row, i.info.argmin_row);
        let (ta, tb) = (i.tokens[ra + 1] as usize, i.tokens[rb + 1] as usize);
        assert!((0..v).all(|j| lift(ra, ta) >= lift(ra, j)), "argmax");
        assert!((0..v).all(|j| lift(rb, tb) <= lift(rb, j)), "argmin");
        assert!(ce.rowmask[ra] && ce.rowmask[rb]);
    }

    #[test]
    fn refusals_by_name() {
        let i = small();
        let none = vec![false; i.dims.s];
        assert_eq!(ce_grad(&i.p, &i.tokens, &none).unwrap_err(), HeadRefusal::AllMasked);
        let mut bad = i.tokens.clone();
        bad[3] = i.dims.v as u32;
        assert_eq!(ce_grad(&i.p, &bad, &i.loss_mask).unwrap_err(), HeadRefusal::TokenOutOfVocab { pos: 3, token: i.dims.v as u32 });
        assert_eq!(ce_grad(&i.p, &i.tokens[1..], &i.loss_mask[1..]).unwrap_err(), HeadRefusal::Shape("P rows and tokens"));
        assert!(embed_scatter(HeadCfg::SPEC, &bad, &i.gx0, i.dims.v).is_err());
    }

    #[test]
    fn scatter_equals_the_dense_one_hot_product_and_sums_collisions() {
        let i = small();
        let sc = embed_scatter(HeadCfg::SPEC, &i.tokens, &i.gx0, i.dims.v).unwrap();
        let oh = Mat::from_fn(i.dims.s, i.dims.v, |p, t| (i.tokens[p] as usize == t) as u64);
        assert_eq!(sc, oh.t().matmul(&i.gx0), "scatter = O^T gx0");
        let c = i.info.collision_token as usize;
        for j in 0..i.dims.d {
            let want = gl::add(gl::add(i.gx0.at(1, j), i.gx0.at(2, j)), i.gx0.at(5, j));
            assert_eq!(sc.at(c, j), want, "the collision row is the sum of 3");
        }
        // pad positions feed the pad row: masking the loss does not drop the input use
        let pad_rows = (i.info.first_pad_pos..i.dims.s).fold(vec![0u64; i.dims.d], |mut a, p| {
            for (j, x) in a.iter_mut().enumerate() {
                *x = gl::add(*x, i.gx0.at(p, j));
            }
            a
        });
        assert!((0..i.dims.d).all(|j| sc.at(PAD_ID as usize, j) == pad_rows[j]));
        // a token that never occurs has a zero row
        let unused = (0..i.dims.v).find(|t| !i.tokens.contains(&(*t as u32)) && *t != 0).expect("a free id");
        assert!((0..i.dims.d).all(|j| sc.at(unused, j) == 0));
    }

    #[test]
    fn tied_embedding_gradient_is_the_exact_adjoint() {
        let i = small();
        let mut r = SplitMix(SEED + 9);
        let g = head_bwd(&i).unwrap();
        let (s, d, v) = (i.dims.s, i.dims.d, i.dims.v);
        let n_hat = rows_scaled(&i.x_l, &i.r);
        let z = gain_fwd(&n_hat, &i.gamma);
        // linearization of logits = z E^T and x0 = gather(E, tokens), at fixed z and E
        let (dz, de) = (r.mat(s, d, 3), r.mat(v, d, 3));
        let dlogits = dz.matmul(&i.e.t()).add(&z.matmul(&de.t()));
        let dx0 = Mat::from_fn(s, d, |p, j| de.at(i.tokens[p] as usize, j));
        let lhs = gl::add(dlogits.inner(&g.g_logits), dx0.inner(&i.gx0));
        let rhs = gl::add(de.inner(&g.g_embedding), dz.inner(&g.g_z));
        assert_eq!(lhs, rhs, "<dlogits, gL> + <dx0, gx0> = <dE, gE> + <dz, gz>");
        assert_eq!(g.g_embedding, g.g_e_scatter.add(&g.g_e_head));
        assert_eq!((g.g_embedding.r, g.g_embedding.c), (v, d));
        // without the head part (scatter only) the identity breaks
        let rhs_bad = gl::add(de.inner(&g.g_e_scatter), dz.inner(&g.g_z));
        assert_ne!(lhs, rhs_bad);
    }

    #[test]
    fn gain_gradients_are_the_exact_adjoint() {
        let mut r = SplitMix(SEED + 3);
        let (n, g, dn) = (r.mat(6, 5, 4), r.mat(6, 5, 4), r.mat(6, 5, 4));
        let gamma: Vec<u64> = (0..5).map(|_| gl::from_i64(r.signed(4))).collect();
        let dgam: Vec<u64> = (0..5).map(|_| gl::from_i64(r.signed(4))).collect();
        let dy = gain_fwd(&dn, &gamma).add(&Mat::from_fn(6, 5, |i, j| gl::mul(n.at(i, j), dgam[j])));
        let lhs = dy.inner(&g);
        let gg = gain_grad(&g, &n);
        let rhs = gl::add(dn.inner(&gain_dn(&g, &gamma)), (0..5).fold(0, |a, j| gl::add(a, gl::mul(dgam[j], gg[j]))));
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn head_backward_shapes_and_the_dot_slot() {
        let i = small();
        let g = head_bwd(&i).unwrap();
        let (s, d, v) = (i.dims.s, i.dims.d, i.dims.v);
        assert_eq!((g.g_logits.r, g.g_logits.c, g.tgt.r, g.tgt.c), (s, v, s, v));
        assert_eq!((g.g_z.r, g.g_z.c, g.g_x_l.r, g.g_x_l.c), (s, d, s, d));
        assert_eq!((g.g_gamma.len(), g.drms_dot.len()), (d, s));
        // the dot slot is <g_n_i, x_i>
        for r in 0..s {
            let dot = (0..d).fold(0, |a, j| gl::add(a, gl::mul(g.g_n.at(r, j), i.x_l.at(r, j))));
            assert_eq!(g.drms_dot[r], dot);
        }
        // masked rows give zero g_z, so a masked pad row adds nothing to the final-norm gradient
        for r in [i.info.masked_row, s - 1] {
            assert!((0..d).all(|j| g.g_z.at(r, j) == 0 && g.g_x_l.at(r, j) == 0));
        }
    }

    #[test]
    fn every_planted_mutant_changes_the_kat_digests() {
        let base = kat_digests(HeadDims::SMALL, SEED);
        assert_eq!(base, kat_digests(HeadDims::SMALL, SEED), "deterministic");
        for (name, cfg) in HeadCfg::mutants() {
            let m = kat_digests_cfg(cfg, HeadDims::SMALL, SEED);
            let changed: Vec<&str> = base.iter().zip(&m).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
            assert!(!changed.is_empty(), "mutant {name} survived");
            println!("TV_HEAD_MUTANT {name} changes {}", changed.join(","));
        }
        assert_ne!(base, kat_digests(HeadDims::SMALL, SEED + 1));
    }

    /// Pins the SMALL head KAT of seed 0x7E570001.
    #[test]
    fn small_kat_digests_are_pinned() {
        let d = kat_digests(HeadDims::SMALL, SEED);
        let got: Vec<String> = d.iter().map(|(n, h)| format!("{n}={h}")).collect();
        println!("TV_HEAD_SMALL {}", got.join(" "));
        assert_eq!(got.join(" "), PIN_SMALL, "KAT drift: update only with a reviewed change");
    }

    const PIN_SMALL: &str = "g_logits=49713108ecbaa681e0f255e9147969c5 tgt=c01814ab83078e2c848fcb7efb1cedf3 n=da0c4aa9e4579bd06c44d50a9b51f20a g_z=aa69fae358e0703308a64db219a8cd11 g_gamma=24dc67f127daa83a07f79f5910000437 g_x_l=9840dab38e9ff017aa11e80b4b113d98 drms_dot=6b2e941de861521a3bf49113f4fd0134 g_e_scatter=de07ad06d50f0e4d39c0039f80ac46cb g_e_head=db44869da1b4a6c0c3ed5c86fb2979d4 g_embedding=ae774f0609a3c3cadec7f9b29b4f5d93";

    /// Prints the NANO-shape digests (slow; run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn nano_kat_digests_dump() {
        for (n, h) in kat_digests(HeadDims::NANO, SEED) {
            println!("TV_HEAD_NANO {n} {h}");
        }
    }
}
