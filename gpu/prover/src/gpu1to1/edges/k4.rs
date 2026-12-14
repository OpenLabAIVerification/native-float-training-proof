//! K4 edge set: fraction-tree engine. A `TreeSpec` makes the `LeafView` in core
//! types: a leaf column (`Base`, `Ext` or the two-slot `Folded`), a numerator
//! column or `None`, `alpha`, and a prior transcript. Oracle: `build_tree_spec`
//! (`src/logup_ftree.rs:989`); the pin `LeafBase::val` and `Leaf::q` are used
//! by the self-test to check the zero-root claims.
#![allow(dead_code)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    Base,
    Ext,
    /// `lo`, `t0`, `hi` of `2^(n-1)` B each; the leaf count is `2^n`.
    Folded,
}
/// The numerator column (`None` is the witness side: all ones).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumKind {
    None,
    Rand,
    Ones,
    /// About half zeros.
    SomeZeros,
    AllZero,
    /// Zero everywhere but one entry (at the last index).
    AllZeroButOne,
    PMinus1,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaKind {
    Rand,
    C1Zero,
    Zero,
    /// Equal to leaf value `j` (`0`, middle or last by `LeafPos`): a zero denominator, root `None`.
    EqualToLeaf(LeafPos),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafPos {
    First,
    Mid,
    Last,
}
impl LeafPos {
    pub fn index(self, leaves: usize) -> usize {
        match self {
            LeafPos::First => 0,
            LeafPos::Mid => leaves / 2,
            LeafPos::Last => leaves - 1,
        }
    }
}
/// `Folded` leaf parameters (`lambda = 0`, `lambda.c1 = 0`, `mu = 0`, `mu =
/// -hi[j]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldKind {
    Plain,
    LambdaZero,
    LambdaC1Zero,
    MuZero,
    /// `mu = -hi[j]` for `j = 0`: the leaf `n + j` is a zero value.
    MuNegHi0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    /// log2 of the leaf count (1..=21; 24 on the box).
    pub n: u32,
    pub leaf: LeafKind,
    pub vals: Fill,
    pub num: NumKind,
    pub alpha: AlphaKind,
    pub fold: FoldKind,
    /// A 1-element prefix absorb before the call (else a fresh transcript).
    pub prefix: bool,
    pub seed: u64,
}

/// The owned operands of a `LeafView`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Leaves {
    Base(Vec<B>),
    Ext(Vec<E>),
    Folded { lo: Vec<B>, t0: Vec<B>, hi: Vec<B>, lambda: [u64; 2], mu: [u64; 2] },
}

impl TreeSpec {
    pub fn leaves(&self) -> usize {
        1usize << self.n
    }
    pub fn build(&self) -> Leaves {
        let n = self.leaves();
        match self.leaf {
            LeafKind::Base => Leaves::Base(fill_b(self.vals, n, self.seed)),
            LeafKind::Ext => Leaves::Ext(fill_e(self.vals, n, self.seed)),
            LeafKind::Folded => {
                let h = n / 2;
                let lo = fill_b(self.vals, h, self.seed);
                let t0 = fill_b(self.vals, h, self.seed.wrapping_add(1));
                let hi = fill_b(self.vals, h, self.seed.wrapping_add(2));
                let mut r = Sm64(self.seed ^ 0xF01D);
                let (mut lambda, mut mu) = (r.next_e(), r.next_e());
                match self.fold {
                    FoldKind::Plain => {}
                    FoldKind::LambdaZero => lambda = [0, 0],
                    FoldKind::LambdaC1Zero => lambda[1] = 0,
                    FoldKind::MuZero => mu = [0, 0],
                    FoldKind::MuNegHi0 => mu = [(P - raw_b(hi[0])) % P, 0],
                }
                Leaves::Folded { lo, t0, hi, lambda, mu }
            }
        }
    }
    /// The numerator column (`2^n` B), or `None`.
    pub fn num_b(&self) -> Option<Vec<B>> {
        let n = self.leaves();
        match self.num {
            NumKind::None => None,
            NumKind::Rand => Some(fill_b(Fill::Rand, n, self.seed ^ 0x77)),
            NumKind::Ones => Some(fill_b(Fill::Ones, n, 0)),
            NumKind::SomeZeros => {
                let mut v = fill_raw_b(Fill::Rand, n, self.seed ^ 0x78);
                for (i, x) in v.iter_mut().enumerate() {
                    if i % 2 == 0 {
                        *x = 0;
                    }
                }
                Some(bs(&v))
            }
            NumKind::AllZero => Some(fill_b(Fill::Zero, n, 0)),
            NumKind::AllZeroButOne => Some(fill_b(Fill::OneAtLast, n, self.seed ^ 0x79)),
            NumKind::PMinus1 => Some(fill_b(Fill::PMinus1, n, 0)),
        }
    }
    /// Every leaf value as E (`Leaf::val`, canonical).
    pub fn leaf_vals(&self) -> Vec<E> {
        match self.build() {
            Leaves::Base(v) => v.into_iter().map(|x| crate::goldilocks::lift(x)).collect(),
            Leaves::Ext(v) => v,
            Leaves::Folded { lo, t0, hi, lambda, mu } => {
                let first = lo.iter().zip(&t0).map(|(&l, &t)| crate::goldilocks::lift(l) + e_of(lambda) * crate::goldilocks::lift(t));
                let second = hi.iter().map(|&h| crate::goldilocks::lift(h) + e_of(mu));
                first.chain(second).collect()
            }
        }
    }
    /// Leaf value `j` as E.
    pub fn leaf_val(&self, j: usize) -> E {
        self.leaf_vals()[j]
    }
    pub fn alpha_e(&self) -> E {
        match self.alpha {
            AlphaKind::Rand => e_of(Sm64(self.seed ^ 0xA1).next_e()),
            AlphaKind::C1Zero => e_of([Sm64(self.seed ^ 0xA2).next_b(), 0]),
            AlphaKind::Zero => e_of([0, 0]),
            AlphaKind::EqualToLeaf(pos) => self.leaf_val(pos.index(self.leaves())),
        }
    }
    /// True when some denominator `alpha - leaf` is zero: the root `q` is zero, the tree build is
    /// `None`, and the transcript digest is unchanged.
    pub fn expect_zero_root(&self) -> bool {
        let a = self.alpha_e();
        self.leaf_vals().contains(&a)
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, usize::from(self.prefix))
    }
}

/// The `n` list (log2 leaves). 13: the pin minimum width; 17: the split half
/// `PAR_MIN_UNZIP`; 20 and 21: either side of the round cap; 24 on the box only.
pub const N_LIST: [u32; 11] = [1, 2, 3, 8, 12, 13, 14, 17, 19, 20, 21];
pub const N_BIG: [u32; 1] = [24];

const VALS: [Fill; 8] =
    [Fill::Rand, Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Const(1 << 32), Fill::Const(1 << 63), Fill::Const(0xABCD), Fill::Edges];

fn spec(n: u32, leaf: LeafKind, vals: Fill, num: NumKind, alpha: AlphaKind, fold: FoldKind, prefix: bool) -> TreeSpec {
    TreeSpec { n, leaf, vals, num, alpha, fold, prefix, seed: SEEDS[0] }
}

fn name(x: &TreeSpec) -> String {
    format!(
        "k4/tree/n{}/{:?}/{}/{:?}/{:?}/{:?}/pre{}",
        x.n, x.leaf, fill_name(x.vals), x.num, x.alpha, x.fold, x.prefix as u8
    )
}

fn push(out: &mut Vec<Case>, x: TreeSpec) {
    let nm = name(&x);
    if !out.iter().any(|c| c.name == nm) {
        out.push(Case { name: nm, class: "tree", spec: x });
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub spec: TreeSpec,
}

fn cases_for(n: u32, out: &mut Vec<Case>) {
    let large = n >= 17;
    for leaf in [LeafKind::Base, LeafKind::Ext, LeafKind::Folded] {
        let vals: &[Fill] = if large { &[Fill::Rand, Fill::PMinus1, Fill::Const(0xABCD)] } else { &VALS };
        for &v in vals {
            for num in [NumKind::None, NumKind::Rand] {
                push(out, spec(n, leaf, v, num, AlphaKind::Rand, FoldKind::Plain, false));
            }
        }
        // numerator classes (table side)
        let nums: &[NumKind] = if large { &[NumKind::Ones, NumKind::AllZeroButOne] } else { &[NumKind::Ones, NumKind::SomeZeros, NumKind::AllZero, NumKind::AllZeroButOne, NumKind::PMinus1] };
        for &num in nums {
            push(out, spec(n, leaf, Fill::Rand, num, AlphaKind::Rand, FoldKind::Plain, false));
        }
        // alpha classes: c1 = 0, zero, and equal to one leaf (zero root)
        for alpha in [AlphaKind::C1Zero, AlphaKind::Zero, AlphaKind::EqualToLeaf(LeafPos::First), AlphaKind::EqualToLeaf(LeafPos::Mid), AlphaKind::EqualToLeaf(LeafPos::Last)] {
            if large && matches!(alpha, AlphaKind::EqualToLeaf(LeafPos::Mid)) {
                continue;
            }
            push(out, spec(n, leaf, Fill::Rand, NumKind::None, alpha, FoldKind::Plain, false));
            push(out, spec(n, leaf, Fill::Rand, NumKind::Rand, alpha, FoldKind::Plain, false));
        }
        // transcript prefix
        push(out, spec(n, leaf, Fill::Rand, NumKind::None, AlphaKind::Rand, FoldKind::Plain, true));
        push(out, spec(n, leaf, Fill::Rand, NumKind::Rand, AlphaKind::Rand, FoldKind::Plain, true));
        // all-zero leaves with alpha = 0 (every denominator is zero)
        push(out, spec(n, leaf, Fill::Zero, NumKind::Rand, AlphaKind::Zero, FoldKind::Plain, false));
    }
    for fold in [FoldKind::LambdaZero, FoldKind::LambdaC1Zero, FoldKind::MuZero, FoldKind::MuNegHi0] {
        push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::None, AlphaKind::Rand, fold, false));
        if !large {
            push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::Rand, AlphaKind::Rand, fold, false));
            push(out, spec(n, LeafKind::Folded, Fill::Rand, NumKind::None, AlphaKind::Rand, fold, true));
        }
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for &n in N_LIST.iter() {
        cases_for(n, &mut out);
    }
    out
}

/// Box only: n = 24 (2^24 leaves, 64 B per leaf of tree).
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for &n in N_BIG.iter() {
        for leaf in [LeafKind::Base, LeafKind::Ext, LeafKind::Folded] {
            for num in [NumKind::None, NumKind::Rand] {
                push(&mut out, spec(n, leaf, Fill::Rand, num, AlphaKind::Rand, FoldKind::Plain, false));
            }
        }
        push(&mut out, spec(n, LeafKind::Ext, Fill::Rand, NumKind::None, AlphaKind::EqualToLeaf(LeafPos::Last), FoldKind::Plain, false));
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use crate::logup_ftree::{Leaf, LeafBase};

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 1000, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        let b = big_cases();
        assert!(!b.is_empty() && b.iter().all(|x| x.spec.n == 24));
        assert!(c.iter().all(|x| x.spec.n <= 21));
    }

    #[test]
    fn covers_every_n_leaf_kind_and_class() {
        let c = cases();
        for n in N_LIST {
            for k in [LeafKind::Base, LeafKind::Ext, LeafKind::Folded] {
                assert!(c.iter().any(|x| x.spec.n == n && x.spec.leaf == k), "n {n} {k:?}");
            }
        }
        for num in [NumKind::None, NumKind::Rand, NumKind::SomeZeros, NumKind::AllZero, NumKind::AllZeroButOne, NumKind::PMinus1] {
            assert!(c.iter().any(|x| x.spec.num == num), "{num:?}");
        }
        for v in VALS {
            assert!(c.iter().any(|x| x.spec.vals == v), "{v:?}");
        }
        for a in [AlphaKind::Rand, AlphaKind::C1Zero, AlphaKind::Zero, AlphaKind::EqualToLeaf(LeafPos::Last)] {
            assert!(c.iter().any(|x| x.spec.alpha == a), "{a:?}");
        }
        for f in [FoldKind::LambdaZero, FoldKind::LambdaC1Zero, FoldKind::MuZero, FoldKind::MuNegHi0] {
            assert!(c.iter().any(|x| x.spec.fold == f && x.spec.leaf == LeafKind::Folded), "{f:?}");
        }
        assert!(c.iter().any(|x| x.spec.prefix) && c.iter().any(|x| !x.spec.prefix));
        assert!(c.iter().any(|x| x.spec.num.eq(&NumKind::None) && x.spec.leaf == LeafKind::Ext));
    }

    #[test]
    fn operands_have_the_pin_shape_and_the_pin_leaf_values() {
        for x in cases().iter().filter(|x| x.spec.n <= 8) {
            let s = &x.spec;
            let n = s.leaves();
            if let Some(m) = s.num_b() {
                assert_eq!(m.len(), n);
            }
            let lv = s.build();
            assert_eq!(lv, s.build());
            let alpha = s.alpha_e();
            let sg = |e: E| crate::spec_gl::to_s(e);
            // the pin's own leaf value and denominator agree with the spec's
            let num = s.num_b();
            let num_ref = num.as_deref();
            let (len, val): (usize, Box<dyn Fn(usize) -> [u64; 2]>) = match &lv {
                Leaves::Base(v) => {
                    assert_eq!(v.len(), n);
                    let leaf = Leaf { base: LeafBase::Base(v), num: num_ref, alpha: sg(alpha) };
                    let q: Vec<[u64; 2]> = (0..n).map(|i| leaf.q(i)).collect();
                    (n, Box::new(move |i| q[i]))
                }
                Leaves::Ext(v) => {
                    assert_eq!(v.len(), n);
                    let leaf = Leaf { base: LeafBase::Ext(v), num: num_ref, alpha: sg(alpha) };
                    let q: Vec<[u64; 2]> = (0..n).map(|i| leaf.q(i)).collect();
                    (n, Box::new(move |i| q[i]))
                }
                Leaves::Folded { lo, t0, hi, lambda, mu } => {
                    assert!(lo.len() == n / 2 && t0.len() == n / 2 && hi.len() == n / 2);
                    let b = LeafBase::Folded { lo, t0, hi, lambda: *lambda, mu: *mu };
                    assert_eq!(b.len(), n);
                    let leaf = Leaf { base: b, num: num_ref, alpha: sg(alpha) };
                    let q: Vec<[u64; 2]> = (0..n).map(|i| leaf.q(i)).collect();
                    (n, Box::new(move |i| q[i]))
                }
            };
            for j in 0..len {
                // q(j) = alpha - leaf(j): zero exactly where the spec says
                assert_eq!(sg(alpha - s.leaf_val(j)), val(j), "{} leaf {j}", x.name);
            }
            let any_zero = (0..len).any(|j| val(j) == [0, 0]);
            assert_eq!(s.expect_zero_root(), any_zero, "{}", x.name);
            if matches!(s.alpha, AlphaKind::EqualToLeaf(_)) {
                assert!(any_zero, "{}", x.name);
            }
            if s.vals == Fill::Rand && s.alpha == AlphaKind::Rand {
                assert!(!any_zero, "{}", x.name);
            }
        }
    }

    #[test]
    fn fold_classes_are_what_they_say() {
        let mk = |fold| TreeSpec { n: 4, leaf: LeafKind::Folded, vals: Fill::Rand, num: NumKind::None, alpha: AlphaKind::Rand, fold, prefix: false, seed: 5 };
        let get = |f| match mk(f).build() {
            Leaves::Folded { hi, lambda, mu, .. } => (hi, lambda, mu),
            _ => unreachable!(),
        };
        assert_eq!(get(FoldKind::LambdaZero).1, [0, 0]);
        assert_eq!(get(FoldKind::LambdaC1Zero).1[1], 0);
        assert_ne!(get(FoldKind::LambdaC1Zero).1[0], 0);
        assert_eq!(get(FoldKind::MuZero).2, [0, 0]);
        let (hi, _, mu) = get(FoldKind::MuNegHi0);
        assert_eq!(mu[1], 0);
        // leaf n/2 + 0 is hi[0] + mu = 0
        let s = mk(FoldKind::MuNegHi0);
        assert_eq!(s.leaf_val(8), e_of([0, 0]));
        assert_eq!((raw_b(hi[0]) + mu[0]) % P, 0);
        // every denominator is non-zero for the Plain kind
        assert_ne!(mk(FoldKind::Plain).leaf_val(8), e_of([0, 0]));
    }

    #[test]
    fn numerators_and_alpha_classes() {
        let s = |num| TreeSpec { n: 5, leaf: LeafKind::Base, vals: Fill::Rand, num, alpha: AlphaKind::Rand, fold: FoldKind::Plain, prefix: false, seed: 5 };
        assert!(s(NumKind::None).num_b().is_none());
        assert!(s(NumKind::AllZero).num_b().unwrap().iter().all(|x| raw_b(*x) == 0));
        let one = s(NumKind::AllZeroButOne).num_b().unwrap();
        assert_eq!(one.iter().filter(|x| raw_b(**x) != 0).count(), 1);
        assert!(s(NumKind::PMinus1).num_b().unwrap().iter().all(|x| raw_b(*x) == P - 1));
        let z = s(NumKind::SomeZeros).num_b().unwrap();
        assert!(z.iter().any(|x| raw_b(*x) == 0) && z.iter().any(|x| raw_b(*x) != 0));
        let a = |alpha| TreeSpec { alpha, ..s(NumKind::None) };
        assert_eq!(raw_e(a(AlphaKind::C1Zero).alpha_e())[1], 0);
        assert_eq!(raw_e(a(AlphaKind::Zero).alpha_e()), [0, 0]);
        assert_eq!(a(AlphaKind::EqualToLeaf(LeafPos::Last)).alpha_e(), a(AlphaKind::Rand).leaf_val(31));
        assert!(a(AlphaKind::EqualToLeaf(LeafPos::Mid)).expect_zero_root() && !a(AlphaKind::Rand).expect_zero_root());
        assert_eq!(LeafPos::Mid.index(8), 4);
        // the prefix changes the transcript, a fresh one does not carry it
        let t0 = TreeSpec { prefix: false, ..s(NumKind::None) }.transcript().digest();
        let t1 = TreeSpec { prefix: true, ..s(NumKind::None) }.transcript().digest();
        assert_ne!(t0, t1);
    }
}
