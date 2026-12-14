#![cfg(test)]
//! K4: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.

use crate::gpu1to1::core::S;
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k4::{self, Fault, LeafSrc, LeafView};
use crate::gpu1to1::model::k4::{self as m, Gen, Owned, Vals};
use crate::logup_ftree as lf;

/// A build case: log2 leaves, leaf kind (0 Base, 1 Ext, 2 Folded), values,
/// numerators (0 none, 1 random, 2 zeros, 3 all zero but one, 4 all p-1),
/// alpha form (0 random, 1 c1 = 0, 2 zero, 3 equal to a leaf: zero root).
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub n: usize,
    pub kind: u8,
    pub vals: Vals,
    pub num: u8,
    pub alpha: u8,
}

const fn c(n: usize, kind: u8, vals: Vals, num: u8, alpha: u8) -> Case {
    Case { n, kind, vals, num, alpha }
}

use Vals::{AllEqual as Q, Random as R, Repeats as P};

/// The cases (`edges::k4` adds its own).
const CASES: &[Case] = &[
    c(1, 0, R, 0, 0), c(1, 1, R, 1, 1), c(1, 2, R, 4, 0),
    c(2, 0, R, 2, 0), c(2, 1, Q, 0, 2), c(2, 2, P, 3, 0),
    c(3, 0, P, 1, 1), c(3, 1, R, 4, 3), c(3, 2, Q, 0, 0),
    c(8, 0, R, 0, 3), c(8, 1, P, 2, 0), c(8, 2, R, 1, 1),
    c(12, 0, Q, 4, 0), c(12, 1, R, 0, 0), c(12, 2, P, 2, 0),
    c(13, 0, R, 1, 0), c(13, 1, R, 3, 1), c(13, 2, R, 0, 0),
    c(14, 0, P, 0, 0), c(14, 1, R, 1, 0), c(14, 2, R, 4, 2),
    c(17, 0, R, 2, 0), c(17, 1, R, 0, 0), c(17, 2, R, 1, 0),
    c(19, 0, R, 0, 0), c(20, 1, R, 1, 0), c(21, 2, R, 0, 0),
    c(24, 0, R, 0, 0),
];

/// Layer cases `(k, ones)`: k = 20 meets the 2^18 round cap, 21 passes it.
const LAYERS: &[(usize, bool)] = &[
    (0, false), (0, true), (1, false), (1, true), (2, true), (5, false), (12, true),
    (13, false), (17, true), (19, false), (20, true), (21, false), (21, true),
];

/// eq suffix lengths `k`.
const EQ_K: &[usize] = &[0, 1, 2, 13, 20];

fn owned(g: &mut Gen, cs: &Case) -> Owned {
    let mut o = Owned::new(g, cs.kind, cs.n, cs.vals, cs.num);
    if cs.kind == 2 && cs.n == 2 {
        o.lambda = [0, 0];
        o.mu = [crate::spec_gl::sub(0, crate::spec_gl::to_u64(o.hi[0])), 0];
    }
    match cs.alpha {
        1 => o.alpha[1] = 0,
        2 => o.alpha = [0, 0],
        3 => o.alpha = o.src().val(1 % o.src().len()),
        _ => {}
    }
    o
}

fn pin_leaf(o: &Owned) -> lf::Leaf<'_> {
    let base = match o.kind {
        0 => lf::LeafBase::Base(&o.base),
        1 => lf::LeafBase::Ext(&o.ext),
        _ => lf::LeafBase::Folded { lo: &o.lo, t0: &o.t0, hi: &o.hi, lambda: o.lambda, mu: o.mu },
    };
    lf::Leaf { base, num: o.num.as_deref(), alpha: o.alpha }
}

fn view(o: &Owned) -> LeafView<'_> {
    let src = match o.kind {
        0 => LeafSrc::Base(&o.base),
        1 => LeafSrc::Ext(&o.ext),
        _ => LeafSrc::Folded { lo: &o.lo, t0: &o.t0, hi: &o.hi, lambda: o.lambda, mu: o.mu },
    };
    LeafView { src, num: o.num.as_deref(), alpha: o.alpha }
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

fn up(v: &[S]) -> DevBuf<S> {
    DevBuf::upload(v, Class::Work).expect("upload")
}

fn layer_case(g: &mut Gen, k: usize, ones: bool) {
    use lf::FtBackend;
    let half = 1usize << k;
    let mut v = || -> Vec<S> { (0..half).map(|_| g.s()).collect() };
    let (c0, b0, a1, b1) = (v(), v(), v(), v());
    let lam = g.s();
    let z: Vec<S> = (0..k).map(|_| g.s()).collect();
    let mut md = m::MLayer {
        c0: if ones { Vec::new() } else { c0.clone() },
        b0: b0.clone(),
        a1: if ones { Vec::new() } else { a1.clone() },
        b1: b1.clone(),
        ones,
        lam,
    };
    let mut pin = lf::FtCpu {
        c0: (!ones).then(|| lf::Fold2::new(c0.clone())),
        b0: lf::Fold2::new(b0.clone()),
        a1: (!ones).then(|| lf::Fold2::new(a1.clone())),
        b1: lf::Fold2::new(b1.clone()),
        lam,
    };
    let (dc0, da1) = if ones { (None, None) } else { (Some(up(&c0)), Some(up(&a1))) };
    let mut dev = k4::LayerDev::init(dc0, up(&b0), da1, up(&b1), lam).expect("init");
    let (ec0, ea1) = if ones { (None, None) } else { (Some(up(&c0)), Some(up(&a1))) };
    let mut deq = k4::LayerDev::init(ec0, up(&b0), ea1, up(&b1), lam).expect("init eq");
    if k > 0 {
        deq.set_eq(&z).expect("set_eq");
    }
    let suf = lf::eq_suffixes(&z);
    let dsuf = k4::eq_suffixes(&z, Stream::main()).expect("eq_suffixes");
    for j in 0..k {
        let t = &suf[k - 1 - j];
        let want = pin.round(t.len(), t);
        assert_eq!(md.round(t), want, "k={k} ones={ones} model round {j}");
        assert_eq!(dev.round(t.len(), &dsuf[k - 1 - j]).expect("round"), want, "k={k} ones={ones} dev round {j}");
        assert_eq!(deq.round_eq(t.len()).expect("round_eq"), want, "k={k} ones={ones} dev eq round {j}");
        let r = g.s();
        md.fold(r);
        pin.fold(t.len(), r);
        dev.fold(t.len(), r).expect("fold");
        deq.fold(t.len(), r).expect("fold eq");
    }
    let want = pin.finals();
    assert_eq!(md.finals(), want, "k={k} ones={ones} model finals");
    assert_eq!(dev.finals().expect("finals"), want, "k={k} ones={ones} dev finals");
    assert_eq!(deq.finals().expect("finals eq"), want, "k={k} ones={ones} dev eq finals");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k4_gk_edges() {
    assert!(!CASES.is_empty(), "k4: no G-K edge cases");
    let mut g = Gen(0x4b34_6465_76);
    for cs in CASES {
        let o = owned(&mut g, cs);
        let want = lf::build_tree_spec(pin_leaf(&o)).layers;
        assert!(m::build(&o.leaf()) == want, "{cs:?}: model build");
        let t = k4::build(&view(&o), Stream::main()).expect("build");
        assert_eq!(t.n(), cs.n, "{cs:?}: n");
        assert_eq!(t.root().expect("root"), (want[0].0[0], want[0].1[0]), "{cs:?}: root");
        let got = t.download().expect("download");
        assert_eq!(got.len(), want.len(), "{cs:?}: layer count");
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(a == b, "{cs:?}: layer {k}");
        }
        if cs.alpha == 3 {
            assert_eq!(want[0].1[0], [0, 0], "{cs:?}: zero root expected");
        }
        eprintln!("k4 edge ok {cs:?}");
    }
    for &k in EQ_K {
        let z: Vec<S> = (0..k).map(|_| g.s()).collect();
        let want = lf::eq_suffixes(&z);
        assert_eq!(m::eq_suffixes(&z), want, "eq k={k}: model");
        let got: Vec<Vec<S>> =
            k4::eq_suffixes(&z, Stream::main()).expect("eq").iter().map(|b| b.download().expect("dl")).collect();
        assert_eq!(got, want, "eq k={k}: device");
        eprintln!("k4 eq ok k={k}");
    }
    for &(k, ones) in LAYERS {
        layer_case(&mut g, k, ones);
        eprintln!("k4 layer ok k={k} ones={ones}");
    }
    let bad: Vec<crate::gpu1to1::core::B> = vec![crate::spec_gl::from_u64(1); 3];
    let lv = LeafView { src: LeafSrc::Base(&bad), num: None, alpha: [5, 0] };
    assert!(matches!(k4::build(&lv, Stream::main()), Err(crate::gpu1to1::core::DevErr::Shape(_))), "shape 3");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k4_gk_fallback() {
    assert!(!CASES.is_empty(), "k4: no G-K fallback cases");
    let mut g = Gen(0x4b34_6662);
    for cs in CASES.iter().filter(|c| c.n <= 13) {
        let o = owned(&mut g, cs);
        let want = lf::build_tree_spec(pin_leaf(&o)).layers;
        for f in [Fault::Upload, Fault::Build, Fault::Download] {
            let before = counts("sub.1to1.k4.build");
            k4::set_fault(f);
            let mut got = Vec::new();
            flags::with(Wp::K4, true, || got = lf::build_tree_spec(pin_leaf(&o)).layers);
            k4::set_fault(Fault::None);
            let after = counts("sub.1to1.k4.build");
            assert!(got == want, "{cs:?} {f:?}: fallback bytes");
            assert_eq!(after.launch_failed, before.launch_failed + 1, "{cs:?} {f:?}: launch_failed");
            assert_eq!(after.device, before.device, "{cs:?} {f:?}: device");
            assert_eq!(crate::gpu1to1::k4_ffi::clear_error(), 0, "{cs:?} {f:?}: stale CUDA error");
        }
    }
    let half = 4usize;
    let v: Vec<S> = (0..half).map(|_| g.s()).collect();
    for f in [Fault::Eq, Fault::Round, Fault::Fold, Fault::Finals] {
        k4::set_fault(f);
        let mut d = k4::LayerDev::init(None, up(&v), None, up(&v), g.s()).expect("init");
        let t = up(&v[..2]);
        let r = match f {
            Fault::Eq => k4::eq_suffixes(&v[..2], Stream::main()).map(|_| ()).and_then(|_| d.set_eq(&v[..2])),
            Fault::Round => d.round(2, &t).map(|_| ()),
            Fault::Fold => d.fold(2, [3, 0]),
            _ => d.fold(2, [3, 0]).and_then(|_| d.fold(1, [5, 0])).and_then(|_| d.finals().map(|_| ())),
        };
        k4::set_fault(Fault::None);
        assert!(r.is_err(), "{f:?}: fault not seen");
        let pending = crate::gpu1to1::k4_ffi::clear_error();
        assert!(!cfg!(feature = "gk_test") || pending != 0, "{f:?}: the fault left no CUDA error");
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k4_census_fires() {
    assert!(!CASES.is_empty(), "k4: no census case");
    let mut g = Gen(0x4b34_6366);
    let o = owned(&mut g, &CASES[15]);
    let want = lf::build_tree_spec(pin_leaf(&o)).layers;
    let before = counts("sub.1to1.k4.build");
    let mut got = Vec::new();
    flags::with(Wp::K4, true, || got = lf::build_tree_spec(pin_leaf(&o)).layers);
    let after = counts("sub.1to1.k4.build");
    assert!(got == want, "census case bytes");
    assert_eq!(after.device, before.device + 1, "device count");
    assert_eq!(after.launch_failed, before.launch_failed, "launch_failed count");
}
