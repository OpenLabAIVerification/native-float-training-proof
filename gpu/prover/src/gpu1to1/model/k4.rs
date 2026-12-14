//! K4: ungated host model. It shares no code with the pin oracle
//! (`src/logup_ftree.rs`): plain serial loops over `spec_gl` limbs, in the
//! style of the pin's `FtModel`. The laptop test compares the two.

use crate::gpu1to1::core::{B, E, S};
use crate::spec_gl as sg;

/// The leaf source (== `LeafBase`), ungated so the model builds everywhere.
#[derive(Clone, Copy)]
pub enum MSrc<'a> {
    Base(&'a [B]),
    Ext(&'a [E]),
    Folded { lo: &'a [B], t0: &'a [B], hi: &'a [B], lambda: S, mu: S },
}

/// The leaf (== `Leaf`): source, numerators (`None`: all ones), alpha.
#[derive(Clone, Copy)]
pub struct MLeaf<'a> {
    pub src: MSrc<'a>,
    pub num: Option<&'a [B]>,
    pub alpha: S,
}

impl MSrc<'_> {
    pub fn len(&self) -> usize {
        match self {
            MSrc::Base(v) => v.len(),
            MSrc::Ext(v) => v.len(),
            MSrc::Folded { lo, .. } => 2 * lo.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Leaf value `i`, canonical limbs.
    pub fn val(&self, i: usize) -> S {
        match *self {
            MSrc::Base(b) => sg::base_s(sg::to_u64(b[i])),
            MSrc::Ext(e) => sg::to_s(e[i]),
            MSrc::Folded { lo, t0, hi, lambda, mu } => {
                let h = lo.len();
                if i < h {
                    let t = sg::to_u64(t0[i]);
                    let lt = lambda.map(|l| sg::mul(l, t));
                    sg::s_add(sg::base_s(sg::to_u64(lo[i])), lt)
                } else {
                    sg::s_add(sg::base_s(sg::to_u64(hi[i - h])), mu)
                }
            }
        }
    }
}

impl MLeaf<'_> {
    pub fn q(&self, i: usize) -> S {
        sg::s_sub(self.alpha, self.src.val(i))
    }
    pub fn p(&self, i: usize) -> S {
        match self.num {
            None => sg::ONE,
            Some(m) => sg::base_s(sg::to_u64(m[i])),
        }
    }
    pub fn ones(&self) -> bool {
        self.num.is_none()
    }
    /// log2 of the leaf count; `None` unless a power of two and at least 2.
    pub fn log_len(&self) -> Option<usize> {
        let l = self.src.len();
        (l >= 2 && l.is_power_of_two()).then(|| l.trailing_zeros() as usize)
    }
}

/// One tree node from its two children `(p0, q0)`, `(p1, q1)`.
fn node(p0: S, q0: S, p1: S, q1: S) -> (S, S) {
    (sg::s_add(sg::s_mul(p0, q1), sg::s_mul(p1, q0)), sg::s_mul(q0, q1))
}

/// == `build_tree_spec`: `layers[0..n]`, `layers[n]` empty.
#[allow(clippy::type_complexity)]
pub fn build(leaf: &MLeaf<'_>) -> Vec<(Vec<S>, Vec<S>)> {
    let n = leaf.src.len().trailing_zeros() as usize;
    let mut layers: Vec<(Vec<S>, Vec<S>)> = vec![(Vec::new(), Vec::new()); n + 1];
    for k in (0..n).rev() {
        let half = 1usize << k;
        let mut lp = Vec::with_capacity(half);
        let mut lq = Vec::with_capacity(half);
        for x in 0..half {
            let (p, q) = if k + 1 == n {
                let (q0, q1) = (leaf.q(2 * x), leaf.q(2 * x + 1));
                if leaf.ones() {
                    (sg::s_add(q0, q1), sg::s_mul(q0, q1))
                } else {
                    node(leaf.p(2 * x), q0, leaf.p(2 * x + 1), q1)
                }
            } else {
                let (cp, cq) = &layers[k + 1];
                node(cp[2 * x], cq[2 * x], cp[2 * x + 1], cq[2 * x + 1])
            };
            lp.push(p);
            lq.push(q);
        }
        layers[k] = (lp, lq);
    }
    layers
}

/// == `eq_suffixes`: `suf[0] = [1]`, `suf[s]` has length `2^s` for `s < k`.
pub fn eq_suffixes(z: &[S]) -> Vec<Vec<S>> {
    let k = z.len();
    let mut out = vec![vec![sg::ONE]];
    for s in 1..k {
        let zi = z[k - s];
        let one_minus = sg::s_sub(sg::ONE, zi);
        let mut cur = Vec::with_capacity(1 << s);
        for m in 0..(1usize << s) {
            let f = if m & 1 == 1 { zi } else { one_minus };
            cur.push(sg::s_mul(f, out[s - 1][m >> 1]));
        }
        out.push(cur);
    }
    out
}

/// One layer's operands: `c0 = a0 + lam*b0`, `b0`, `a1`, `b1` (the `FtBackend`
/// contract). `ones`: `c0` and `a1` do not exist.
#[derive(Clone)]
pub struct MLayer {
    pub c0: Vec<S>,
    pub b0: Vec<S>,
    pub a1: Vec<S>,
    pub b1: Vec<S>,
    pub ones: bool,
    pub lam: S,
}

/// `v0, v1, v1 + (v1 - v0)`: the operand at X = 0, 1, 2.
fn at3(v: &[S], j: usize) -> [S; 3] {
    let (a, b) = (v[2 * j], v[2 * j + 1]);
    [a, b, sg::s_add(b, sg::s_sub(b, a))]
}

impl MLayer {
    /// `H(X) = sum_j t[j] * G(X, j)` at X = 0, 1, 2, over `t.len()` pairs.
    pub fn round(&self, t: &[S]) -> [S; 3] {
        let mut h = [sg::ZERO; 3];
        for (j, &w) in t.iter().enumerate() {
            let (y0, y1) = (at3(&self.b0, j), at3(&self.b1, j));
            for x in 0..3 {
                let g = if self.ones {
                    let prod = sg::s_mul(y0[x], y1[x]);
                    sg::s_add(sg::s_add(y0[x], y1[x]), sg::s_mul(self.lam, prod))
                } else {
                    let (x0, x1) = (at3(&self.c0, j), at3(&self.a1, j));
                    sg::s_add(sg::s_mul(x0[x], y1[x]), sg::s_mul(x1[x], y0[x]))
                };
                h[x] = sg::s_add(h[x], sg::s_mul(w, g));
            }
        }
        h
    }

    /// `v[i] = v[2i] + r*(v[2i+1] - v[2i])` on every live operand.
    pub fn fold(&mut self, r: S) {
        let f = |v: &Vec<S>| -> Vec<S> {
            (0..v.len() / 2).map(|i| sg::s_add(v[2 * i], sg::s_mul(r, sg::s_sub(v[2 * i + 1], v[2 * i])))).collect()
        };
        self.b0 = f(&self.b0);
        self.b1 = f(&self.b1);
        if !self.ones {
            self.c0 = f(&self.c0);
            self.a1 = f(&self.a1);
        }
    }

    /// `(c0(y), b0(y), a1(y), b1(y))`; `c0`, `a1` are `ONE` on the `ones` path.
    pub fn finals(&self) -> (S, S, S, S) {
        if self.ones {
            (sg::ONE, self.b0[0], sg::ONE, self.b1[0])
        } else {
            (self.c0[0], self.b0[0], self.a1[0], self.b1[0])
        }
    }
}

/// Small deterministic generator for model and device cases (splitmix64).
pub struct Gen(pub u64);

impl Gen {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A canonical limb; one in 8 is an edge value (0, 1, p-1, 2^32, 2^63).
    pub fn limb(&mut self) -> u64 {
        match self.next() % 16 {
            0 => 0,
            1 => 1,
            2 => sg::P - 1,
            3 => 1 << 32,
            4 => 1 << 63,
            _ => sg::canon(self.next()),
        }
    }
    pub fn b(&mut self) -> B {
        sg::from_u64(self.limb())
    }
    pub fn s(&mut self) -> S {
        std::array::from_fn(|_| self.limb())
    }
    pub fn e(&mut self) -> E {
        sg::from_s(self.s())
    }
}

/// Leaf value classes for the case tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vals {
    Random,
    AllEqual,
    Repeats,
}

/// Owned leaf data for one case; `leaf()` borrows it.
#[derive(Clone)]
pub struct Owned {
    pub kind: u8,
    pub base: Vec<B>,
    pub ext: Vec<E>,
    pub lo: Vec<B>,
    pub t0: Vec<B>,
    pub hi: Vec<B>,
    pub lambda: S,
    pub mu: S,
    pub num: Option<Vec<B>>,
    pub alpha: S,
}

impl Owned {
    /// `kind`: 0 Base, 1 Ext, 2 Folded. `n`: log2 leaves. `num`: 0 none,
    /// 1 random, 2 with zeros, 3 all zero but one, 4 all `p-1`.
    pub fn new(g: &mut Gen, kind: u8, n: usize, vals: Vals, num: u8) -> Self {
        let len = 1usize << n;
        let pick = |g: &mut Gen, i: usize, c: B| -> B {
            match vals {
                Vals::Random => g.b(),
                Vals::AllEqual => c,
                Vals::Repeats => {
                    if i % 3 == 0 {
                        c
                    } else {
                        sg::from_u64((g.next() % 5) as u64)
                    }
                }
            }
        };
        let c = g.b();
        let ce = g.e();
        let mut o = Owned {
            kind,
            base: Vec::new(),
            ext: Vec::new(),
            lo: Vec::new(),
            t0: Vec::new(),
            hi: Vec::new(),
            lambda: g.s(),
            mu: g.s(),
            num: None,
            alpha: g.s(),
        };
        match kind {
            0 => o.base = (0..len).map(|i| pick(g, i, c)).collect(),
            1 => {
                o.ext = (0..len)
                    .map(|i| match vals {
                        Vals::Random => g.e(),
                        Vals::AllEqual => ce,
                        Vals::Repeats => {
                            if i % 3 == 0 {
                                ce
                            } else {
                                sg::from_s(std::array::from_fn(|j| g.next() % if j == 0 { 5 } else { 2 }))
                            }
                        }
                    })
                    .collect()
            }
            _ => {
                let h = len / 2;
                o.lo = (0..h).map(|i| pick(g, i, c)).collect();
                o.t0 = (0..h).map(|i| pick(g, i, c)).collect();
                o.hi = (0..h).map(|i| pick(g, i, c)).collect();
            }
        }
        o.num = match num {
            0 => None,
            1 => Some((0..len).map(|_| g.b()).collect()),
            2 => Some((0..len).map(|i| if i % 2 == 0 { sg::from_u64(0) } else { g.b() }).collect()),
            3 => Some((0..len).map(|i| sg::from_u64(u64::from(i == len / 2))).collect()),
            _ => Some(vec![sg::from_u64(sg::P - 1); len]),
        };
        o
    }

    pub fn src(&self) -> MSrc<'_> {
        match self.kind {
            0 => MSrc::Base(&self.base),
            1 => MSrc::Ext(&self.ext),
            _ => MSrc::Folded { lo: &self.lo, t0: &self.t0, hi: &self.hi, lambda: self.lambda, mu: self.mu },
        }
    }

    pub fn leaf(&self) -> MLeaf<'_> {
        MLeaf { src: self.src(), num: self.num.as_deref(), alpha: self.alpha }
    }
}

#[cfg(test)]
mod tests {
    //! Laptop test: the model against the pin oracle.
    use super::*;
    use crate::logup_ftree as lf;

    fn pin_leaf<'a>(o: &'a Owned) -> lf::Leaf<'a> {
        let base = match o.kind {
            0 => lf::LeafBase::Base(&o.base),
            1 => lf::LeafBase::Ext(&o.ext),
            _ => lf::LeafBase::Folded { lo: &o.lo, t0: &o.t0, hi: &o.hi, lambda: o.lambda, mu: o.mu },
        };
        lf::Leaf { base, num: o.num.as_deref(), alpha: o.alpha }
    }

    fn base_s(x: u64) -> S {
        std::array::from_fn(|i| if i == 0 { x } else { 0 })
    }

    fn cases() -> Vec<(String, Owned)> {
        let mut g = Gen(0x4b34_6d6f_64656c);
        let mut v = Vec::new();
        for n in [1usize, 2, 3, 8, 12, 13, 14, 17] {
            for kind in 0..3u8 {
                for num in 0..5u8 {
                    let vals = [Vals::Random, Vals::AllEqual, Vals::Repeats][(n + num as usize) % 3];
                    let mut o = Owned::new(&mut g, kind, n, vals, num);
                    if n == 3 && num == 0 {
                        o.alpha = base_s(g.limb());
                    }
                    if n == 2 && kind == 2 {
                        o.lambda = sg::ZERO;
                        o.mu = base_s(sg::sub(0, sg::to_u64(o.hi[0])));
                    }
                    v.push((format!("n={n} kind={kind} num={num} vals={vals:?}"), o));
                }
            }
        }
        let mut z = Owned::new(&mut g, 0, 4, Vals::Random, 1);
        z.alpha = base_s(sg::to_u64(z.base[5]));
        v.push(("n=4 zero root".into(), z));
        for n in [19usize, 20, 21] {
            let o = Owned::new(&mut g, (n % 3) as u8, n, Vals::Random, (n % 2) as u8);
            v.push((format!("n={n} big"), o));
        }
        v
    }

    #[test]
    fn model_leaf_and_build_equal_pin() {
        for (tag, o) in cases() {
            let (m, p) = (o.leaf(), pin_leaf(&o));
            let len = m.src.len();
            for i in [0, 1, len / 2, len - 1] {
                assert_eq!(m.q(i), p.q(i), "{tag}: q({i})");
                assert_eq!(m.p(i), p.p(i), "{tag}: p({i})");
            }
            let mine = build(&m);
            let pin = lf::build_tree_spec(p);
            assert_eq!(mine.len(), pin.layers.len(), "{tag}: layer count");
            for (k, (a, b)) in mine.iter().zip(&pin.layers).enumerate() {
                assert!(a.0 == b.0 && a.1 == b.1, "{tag}: layer {k}");
            }
            assert!(mine.last().is_some_and(|l| l.0.is_empty() && l.1.is_empty()), "{tag}: layer n");
        }
    }

    #[test]
    fn model_eq_suffixes_equal_pin() {
        let mut g = Gen(7);
        for k in [0usize, 1, 2, 3, 13, 20] {
            let mut z: Vec<S> = (0..k).map(|_| g.s()).collect();
            if k == 3 {
                z[1] = sg::ZERO;
                z[2] = sg::ONE;
            }
            assert_eq!(eq_suffixes(&z), lf::eq_suffixes(&z), "k={k}");
        }
    }

    /// Every round's `H`, fold and finals vs the pin `FtCpu`, at random `r`.
    #[test]
    fn model_layer_equals_pin_ftcpu() {
        use lf::FtBackend;
        let mut g = Gen(11);
        for k in [0usize, 1, 2, 5, 12, 13, 17] {
            for ones in [false, true] {
                let half = 1usize << k;
                let mut v = |_: ()| -> Vec<S> { (0..half).map(|_| g.s()).collect() };
                let (c0, b0, a1, b1) = (v(()), v(()), v(()), v(()));
                let lam = g.s();
                let mut m = MLayer {
                    c0: if ones { Vec::new() } else { c0.clone() },
                    b0: b0.clone(),
                    a1: if ones { Vec::new() } else { a1.clone() },
                    b1: b1.clone(),
                    ones,
                    lam,
                };
                let mut pin = lf::FtCpu {
                    c0: (!ones).then(|| lf::Fold2::new(c0)),
                    b0: lf::Fold2::new(b0),
                    a1: (!ones).then(|| lf::Fold2::new(a1)),
                    b1: lf::Fold2::new(b1),
                    lam,
                };
                let z: Vec<S> = (0..k).map(|_| g.s()).collect();
                let suf = lf::eq_suffixes(&z);
                for j in 0..k {
                    let t = &suf[k - 1 - j];
                    assert_eq!(m.round(t), pin.round(t.len(), t), "k={k} ones={ones} round {j}");
                    let r = g.s();
                    m.fold(r);
                    pin.fold(t.len(), r);
                }
                assert_eq!(m.finals(), pin.finals(), "k={k} ones={ones} finals");
            }
        }
    }
}
