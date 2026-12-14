//! A3: ungated host model of the side driver (`prove_side_spec`,
//! `prove_layer_spec`) and the pair path (`ftree_gkr_spec`) over the K4 model.
//! It shares no code with `src/logup_ftree.rs`; the transcript calls are the
//! pin's own (`absorb_e`, `absorb_ext4`, `challenge_goldilocks2`).

use crate::gpu1to1::core::{E, S};
use crate::gpu1to1::model::k4::{self as m, MLayer, MLeaf};
use crate::spec_gl as sg;
use zkml_reduction::goldilocks::challenge_goldilocks2;
use zkml_reduction::logup_ftree_verify::{absorb_e, FTreeLayerProof, FTreeSideProof};
use zkml_reduction::sumcheck_ext::Sumcheck3ExtProof;
use zkml_reduction::transcript::Transcript;

pub type Side = (FTreeSideProof, Vec<E>, E, E);

/// The round poly at X = 0..3: `c * L(X) * H(X)`, `L(X) = (1-z) + X(2z-1)`,
/// `H(3) = H(0) - 3H(1) + 3H(2)`.
pub fn round_poly(c: S, z: S, h: [S; 3]) -> [S; 4] {
    let three = |v: S| sg::s_add(v, sg::s_add(v, v));
    let h3 = sg::s_add(h[0], three(sg::s_sub(h[2], h[1])));
    let l0 = sg::s_sub(sg::ONE, z);
    let slope = sg::s_sub(z, l0);
    let mut out = [sg::ZERO; 4];
    let mut l = l0;
    for (x, hv) in [h[0], h[1], h[2], h3].into_iter().enumerate() {
        out[x] = sg::s_mul(c, sg::s_mul(l, hv));
        l = sg::s_add(l, slope);
    }
    out
}

/// `z r + (1-z)(1-r)`.
pub fn eq1(z: S, r: S) -> S {
    let one = sg::ONE;
    sg::s_add(sg::s_mul(z, r), sg::s_mul(sg::s_sub(one, z), sg::s_sub(one, r)))
}

/// Layer `k` operands from layer `k+1` (or the leaf when `k+1 == n`).
pub fn split(tree: &[(Vec<S>, Vec<S>)], leaf: &MLeaf<'_>, k: usize, lam: S) -> MLayer {
    let n = tree.len() - 1;
    let half = 1usize << k;
    let at_leaf = k + 1 == n;
    let ones = at_leaf && leaf.ones();
    let mut ly = MLayer { c0: Vec::new(), b0: Vec::new(), a1: Vec::new(), b1: Vec::new(), ones, lam };
    for x in 0..half {
        let (p0, q0, p1, q1) = if at_leaf {
            (leaf.p(2 * x), leaf.q(2 * x), leaf.p(2 * x + 1), leaf.q(2 * x + 1))
        } else {
            let (p, q) = &tree[k + 1];
            (p[2 * x], q[2 * x], p[2 * x + 1], q[2 * x + 1])
        };
        ly.b0.push(q0);
        ly.b1.push(q1);
        if !ones {
            ly.c0.push(sg::s_add(p0, sg::s_mul(lam, q0)));
            ly.a1.push(p1);
        }
    }
    ly
}

/// == `prove_side_spec` over a built tree whose root `q` is non-zero.
pub fn prove_side_tree(tree: &[(Vec<S>, Vec<S>)], leaf: &MLeaf<'_>, t: &mut Transcript) -> Side {
    let n = tree.len() - 1;
    let (rp, rq) = (tree[0].0[0], tree[0].1[0]);
    let (rp_e, rq_e) = (sg::from_s(rp), sg::from_s(rq));
    absorb_e(t, &[rp_e, rq_e]);
    let (mut cp, mut cq) = (rp, rq);
    let mut z: Vec<S> = Vec::new();
    let mut layers = Vec::with_capacity(n);
    for k in 0..n {
        let lam = sg::to_s(challenge_goldilocks2(t));
        let mut ly = split(tree, leaf, k, lam);
        let suf = m::eq_suffixes(&z);
        let mut c = sg::ONE;
        let mut polys = Vec::with_capacity(k);
        let mut y: Vec<E> = Vec::with_capacity(k);
        for j in 0..k {
            let h = ly.round(&suf[k - 1 - j]);
            let p = round_poly(c, z[j], h);
            let pe = [sg::from_s(p[0]), sg::from_s(p[1]), sg::from_s(p[2]), sg::from_s(p[3])];
            zkml_reduction::sumcheck_form_b::absorb_round4(t, &pe);
            let re = challenge_goldilocks2(t);
            let r = sg::to_s(re);
            c = sg::s_mul(c, eq1(z[j], r));
            ly.fold(r);
            polys.push(pe);
            y.push(re);
        }
        let (fc0, fb0, fa1, fb1) = ly.finals();
        let (fa0, fa1) =
            if ly.ones { (sg::ONE, sg::ONE) } else { (sg::s_sub(fc0, sg::s_mul(lam, fb0)), fa1) };
        let f = [sg::from_s(fa0), sg::from_s(fb0), sg::from_s(fa1), sg::from_s(fb1)];
        absorb_e(t, &f);
        let re = challenge_goldilocks2(t);
        let r = sg::to_s(re);
        cp = sg::s_add(fa0, sg::s_mul(r, sg::s_sub(fa1, fa0)));
        cq = sg::s_add(fb0, sg::s_mul(r, sg::s_sub(fb1, fb0)));
        let mut zn = vec![r];
        zn.extend(y.iter().map(|&v| sg::to_s(v)));
        z = zn;
        layers.push(FTreeLayerProof { sc: Sumcheck3ExtProof { round_polys: polys }, a0: f[0], b0: f[1], a1: f[2], b1: f[3] });
    }
    let ze = z.iter().map(|&v| sg::from_s(v)).collect();
    (FTreeSideProof { root_p: rp_e, root_q: rq_e, layers }, ze, sg::from_s(cp), sg::from_s(cq))
}

/// One side (`prove_ftree_side_at` / `_folded` on a spec arm). `None`: a zero
/// root, transcript untouched. The leaf count must be `2^n >= 2`.
pub fn prove_side(leaf: &MLeaf<'_>, t: &mut Transcript) -> Option<Side> {
    let tree = m::build(leaf);
    if tree[0].1[0] == sg::ZERO {
        return None;
    }
    Some(prove_side_tree(&tree, leaf, t))
}

/// == `ftree_gkr_spec`: both trees, both roots, then witness and table sides.
pub fn prove_pair(w: &MLeaf<'_>, tab: &MLeaf<'_>, t: &mut Transcript) -> Option<(Side, Side)> {
    let (tw, tt) = (m::build(w), m::build(tab));
    if tw[0].1[0] == sg::ZERO || tt[0].1[0] == sg::ZERO {
        return None;
    }
    let a = prove_side_tree(&tw, w, t);
    let b = prove_side_tree(&tt, tab, t);
    Some((a, b))
}

/// Debug text of a side, for exact comparisons (the pin types have no `Eq`).
pub fn side_text(s: &Side) -> String {
    format!("{:?}", s)
}

#[cfg(test)]
mod tests {
    //! Laptop test: the model against the pin entry points, A3 flag off.
    use super::*;
    use crate::gpu1to1::model::k4::{Gen, Owned, Vals};
    use crate::logup_ftree as lf;

    fn base_s(x: u64) -> S {
        std::array::from_fn(|i| if i == 0 { x } else { 0 })
    }

    fn tr(prefix: bool) -> Transcript {
        let mut t = Transcript::new(b"a3-model");
        if prefix {
            absorb_e(&mut t, &[sg::from_s(std::array::from_fn(|i| [5, 9, 13][i]))]);
        }
        t
    }

    fn check(tag: &str, o: &Owned, prefix: bool) {
        let leaf = o.leaf();
        let mut tm = tr(prefix);
        let mine = prove_side(&leaf, &mut tm);
        for gpu in [lf::FTreeGpu::DEFAULT, lf::FTreeGpu::OFF] {
            let mut tp = tr(prefix);
            let alpha = sg::from_s(o.alpha);
            let pin = match o.kind {
                2 => lf::prove_ftree_side_folded(
                    &o.lo,
                    &o.t0,
                    &o.hi,
                    sg::from_s(o.lambda),
                    sg::from_s(o.mu),
                    alpha,
                    &mut tp,
                    gpu,
                ),
                _ => {
                    let vals: Vec<E> = if o.kind == 1 {
                        o.ext.clone()
                    } else {
                        o.base.iter().map(|&b| sg::from_s(base_s(sg::to_u64(b)))).collect()
                    };
                    lf::prove_ftree_side_at(&vals, o.num.as_deref(), alpha, &mut tp, gpu)
                }
            };
            assert_eq!(mine.as_ref().map(side_text), pin.as_ref().map(side_text), "{tag} {gpu:?}: side");
            assert_eq!(tm.digest(), tp.digest(), "{tag} {gpu:?}: digest");
        }
    }

    #[test]
    fn model_side_equals_pin() {
        let mut g = Gen(0xa3);
        for n in [1usize, 2, 3, 8, 12, 13, 14] {
            for (kind, num) in [(0u8, 0u8), (0, 1), (1, 0), (1, 2), (1, 4), (2, 0)] {
                if kind == 2 && num != 0 {
                    continue;
                }
                let vals = [Vals::Random, Vals::Repeats, Vals::AllEqual][n % 3];
                let mut o = Owned::new(&mut g, kind, n, vals, num);
                if n == 3 {
                    o.alpha[1..].fill(0);
                }
                if n == 2 && kind == 2 {
                    o.lambda = sg::ZERO;
                    o.mu = base_s(sg::sub(0, sg::to_u64(o.hi[0])));
                }
                for prefix in [false, true] {
                    check(&format!("n={n} kind={kind} num={num} prefix={prefix}"), &o, prefix);
                }
            }
        }
        let mut o = Owned::new(&mut g, 1, 4, Vals::Random, 3);
        o.alpha = o.src().val(6);
        check("zero root", &o, false);
    }

    #[test]
    fn model_pair_equals_pin() {
        let mut g = Gen(0xa3a3);
        for (nw, nt, kind) in [(1usize, 1usize, 1u8), (3, 2, 0), (8, 12, 1), (13, 2, 0), (12, 13, 1), (14, 1, 1)] {
            for num in [1u8, 2, 3, 4] {
                let w = Owned::new(&mut g, kind, nw, Vals::Repeats, 0);
                let mut tb = Owned::new(&mut g, kind, nt, Vals::Random, num);
                tb.alpha = w.alpha;
                for zero in 0..4 {
                    let (mut w, mut tb) = (w.clone(), tb.clone());
                    match zero {
                        1 => w.alpha = w.src().val(0),
                        2 => w.alpha = tb.src().val(0),
                        3 => w.alpha = w.src().val(1),
                        _ => {}
                    }
                    if zero == 3 {
                        let a = w.alpha;
                        match tb.kind {
                            0 => tb.base[0] = sg::from_u64(a[0]),
                            _ => tb.ext[0] = sg::from_s(a),
                        }
                    }
                    tb.alpha = w.alpha;
                    if kind == 0 && w.alpha[1..].iter().any(|&c| c != 0) {
                        w.alpha[1..].fill(0);
                        tb.alpha[1..].fill(0);
                    }
                    let tag = format!("nw={nw} nt={nt} kind={kind} num={num} zero={zero}");
                    let mut tm = tr(true);
                    let mine = prove_pair(&w.leaf(), &tb.leaf(), &mut tm);
                    let mut tp = tr(true);
                    let (pw, pt) = match kind {
                        0 => (lf::LeafBase::Base(&w.base), lf::LeafBase::Base(&tb.base)),
                        _ => (lf::LeafBase::Ext(&w.ext), lf::LeafBase::Ext(&tb.ext)),
                    };
                    let m_pad = tb.num.clone().unwrap_or_default();
                    let pin = lf::ftree_gkr_spec(pw, pt, &m_pad, sg::from_s(w.alpha), &mut tp, lf::FTreeGpu::DEFAULT);
                    let a = mine.map(|(x, y)| (side_text(&x), side_text(&y)));
                    let b = pin.map(|r| (side_text(&(r.0, r.1, r.2, r.3)), side_text(&(r.4, r.5, r.6, r.7))));
                    assert_eq!(a, b, "{tag}: pair");
                    assert_eq!(tm.digest(), tp.digest(), "{tag}: digest");
                    if zero > 0 {
                        assert!(a.is_none(), "{tag}: zero root expected");
                    }
                }
            }
        }
    }
}
