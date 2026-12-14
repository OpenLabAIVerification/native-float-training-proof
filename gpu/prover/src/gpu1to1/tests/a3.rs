#![cfg(test)]
//! A3: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.

use crate::gpu1to1::a3::{self, Step};
use crate::gpu1to1::core::{B, E};
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::k4::{self, Fault, LeafSrc, LeafView};
use crate::gpu1to1::model::a3 as ma;
use crate::gpu1to1::model::k4::{Gen, Owned, Vals};
use crate::logup_ftree as lf;
use crate::spec_gl as sg;
use crate::transcript::Transcript;
use zkml_reduction::logup_ftree_verify::absorb_e;

/// A side case: log2 leaves, kind (1 Ext through H5, 2 Folded through H6),
/// numerators (0 none, 1 random, 2 zeros, 3 all zero but one, 4 all p-1),
/// alpha (0 random, 1 c1 = 0, 2 zero, 3 a leaf value: zero root), prefix.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub n: usize,
    pub kind: u8,
    pub vals: Vals,
    pub num: u8,
    pub alpha: u8,
    pub prefix: bool,
}

const fn c(n: usize, kind: u8, vals: Vals, num: u8, alpha: u8, prefix: bool) -> Case {
    Case { n, kind, vals, num, alpha, prefix }
}

use Vals::{AllEqual as Q, Random as R, Repeats as P};

/// The side cases (`edges::a3` adds its own).
const CASES: &[Case] = &[
    c(1, 1, R, 0, 0, false), c(1, 1, R, 1, 1, true), c(1, 2, R, 0, 0, false),
    c(2, 1, Q, 2, 0, false), c(2, 2, P, 0, 0, true), c(2, 1, R, 0, 3, false),
    c(3, 1, P, 3, 1, false), c(3, 2, R, 0, 2, false), c(3, 1, R, 4, 0, true),
    c(8, 1, R, 0, 0, false), c(8, 2, Q, 0, 0, false), c(8, 1, P, 1, 3, true),
    c(12, 1, R, 4, 0, false), c(12, 2, R, 0, 1, true),
    c(13, 1, R, 0, 0, false), c(13, 2, R, 0, 0, false), c(13, 1, R, 2, 0, true),
    c(14, 1, P, 1, 0, false), c(17, 2, R, 0, 0, false), c(17, 1, R, 3, 0, false),
    c(19, 1, R, 0, 0, false), c(20, 2, R, 0, 0, false), c(21, 1, R, 1, 0, false),
];

/// Pair cases `(n_w, n_t, kind 0 Base | 1 Ext, table num, zero root 0 none |
/// 1 witness | 2 table | 3 both)`.
const PAIRS: &[(usize, usize, u8, u8, u8)] = &[
    (1, 1, 1, 1, 0), (2, 1, 0, 2, 0), (3, 2, 1, 3, 0), (8, 12, 0, 4, 0), (12, 13, 1, 1, 0),
    (13, 2, 0, 2, 0), (14, 12, 1, 3, 0), (17, 13, 0, 1, 0), (20, 12, 1, 2, 0), (21, 2, 0, 1, 0),
    (8, 2, 1, 1, 1), (8, 2, 0, 1, 2), (8, 2, 1, 2, 3),
];

fn owned(g: &mut Gen, cs: &Case) -> Owned {
    let mut o = Owned::new(g, cs.kind, cs.n, cs.vals, if cs.kind == 2 { 0 } else { cs.num });
    if cs.kind == 2 && cs.n == 2 {
        o.lambda = [0, 0];
        o.mu = [sg::sub(0, sg::to_u64(o.hi[0])), 0];
    }
    match cs.alpha {
        1 => o.alpha[1] = 0,
        2 => o.alpha = [0, 0],
        3 => o.alpha = o.src().val(1),
        _ => {}
    }
    o
}

fn tr(prefix: bool) -> Transcript {
    let mut t = Transcript::new(b"a3-gk");
    if prefix {
        absorb_e(&mut t, &[sg::from_s([3, 4])]);
    }
    t
}

fn text<T: std::fmt::Debug>(x: &T) -> String {
    format!("{x:?}")
}

/// The pin side (A3 off) through H5 or H6's host function.
fn pin_side(o: &Owned, t: &mut Transcript, gpu: lf::FTreeGpu) -> Option<a3::Side> {
    let alpha = sg::from_s(o.alpha);
    match o.kind {
        2 => lf::prove_ftree_side_folded(&o.lo, &o.t0, &o.hi, sg::from_s(o.lambda), sg::from_s(o.mu), alpha, t, gpu),
        _ => lf::prove_ftree_side_at(&o.ext, o.num.as_deref(), alpha, t, gpu),
    }
}

/// The twin through the hook function (no flag check).
fn twin_side(o: &Owned, t: &mut Transcript) -> Option<a3::Side> {
    let alpha = sg::from_s(o.alpha);
    match o.kind {
        2 => a3::hook_side_folded(&o.lo, &o.t0, &o.hi, sg::from_s(o.lambda), sg::from_s(o.mu), alpha, t),
        _ => a3::hook_side_at(&o.ext, o.num.as_deref(), alpha, t),
    }
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

struct PairData {
    w: Owned,
    t: Owned,
}

fn pair_data(g: &mut Gen, nw: usize, nt: usize, kind: u8, num: u8, zero: u8) -> PairData {
    let w = Owned::new(g, kind, nw, Vals::Repeats, 0);
    let mut t = Owned::new(g, kind, nt, Vals::Random, num);
    let mut alpha = w.alpha;
    if kind == 0 {
        alpha[1] = 0;
    }
    match zero {
        1 => alpha = w.src().val(1),
        2 => alpha = t.src().val(0),
        3 => {
            alpha = w.src().val(0);
            match kind {
                0 => t.base[1] = sg::from_u64(alpha[0]),
                _ => t.ext[1] = sg::from_s(alpha),
            }
        }
        _ => {}
    }
    let mut w = w;
    w.alpha = alpha;
    t.alpha = alpha;
    PairData { w, t }
}

fn pin_bases(d: &PairData) -> (lf::LeafBase<'_>, lf::LeafBase<'_>) {
    match d.w.kind {
        0 => (lf::LeafBase::Base(&d.w.base), lf::LeafBase::Base(&d.t.base)),
        _ => (lf::LeafBase::Ext(&d.w.ext), lf::LeafBase::Ext(&d.t.ext)),
    }
}

fn views(d: &PairData) -> (LeafView<'_>, LeafView<'_>) {
    let (sw, st) = match d.w.kind {
        0 => (LeafSrc::Base(&d.w.base), LeafSrc::Base(&d.t.base)),
        _ => (LeafSrc::Ext(&d.w.ext), LeafSrc::Ext(&d.t.ext)),
    };
    (LeafView { src: sw, num: None, alpha: d.w.alpha }, LeafView { src: st, num: d.t.num.as_deref(), alpha: d.w.alpha })
}

type PairOut = Option<(lf::FTreeSideProof, Vec<E>, E, E, lf::FTreeSideProof, Vec<E>, E, E)>;

fn pin_pair(d: &PairData, t: &mut Transcript, gpu: lf::FTreeGpu) -> PairOut {
    let (bw, bt) = pin_bases(d);
    let m: &[B] = d.t.num.as_deref().unwrap_or(&[]);
    lf::ftree_gkr_spec(bw, bt, m, sg::from_s(d.w.alpha), t, gpu)
}

/// Twin side, model side and pin side agree; digests agree.
fn side_case(g: &mut Gen, cs: &Case) {
    let o = owned(g, cs);
    let (mut tp, mut tt, mut tm) = (tr(cs.prefix), tr(cs.prefix), tr(cs.prefix));
    let pin = pin_side(&o, &mut tp, lf::FTreeGpu::DEFAULT);
    let twin = twin_side(&o, &mut tt);
    let model = ma::prove_side(&o.leaf(), &mut tm);
    if pin.is_none() {
        assert!(twin.is_none(), "{cs:?}: refusal must be None");
        assert_eq!(tt.digest(), tp.digest(), "{cs:?}: digest after refusal");
    } else {
        assert_eq!(text(&twin), text(&pin), "{cs:?}: side");
        assert_eq!(tt.digest(), tp.digest(), "{cs:?}: digest");
    }
    assert_eq!(text(&model), text(&pin), "{cs:?}: model side");
    assert_eq!(tm.digest(), tp.digest(), "{cs:?}: model digest");
    assert_eq!(crate::gpu1to1::a3_ffi::clear_error(), 0, "{cs:?}: stale CUDA error");
}

fn pair_case(g: &mut Gen, p: &(usize, usize, u8, u8, u8)) {
    let &(nw, nt, kind, num, zero) = p;
    let d = pair_data(g, nw, nt, kind, num, zero);
    let (vw, vt) = views(&d);
    let (mut tp, mut tt, mut to, mut tf) = (tr(true), tr(true), tr(true), tr(true));
    let pin = pin_pair(&d, &mut tp, lf::FTreeGpu::DEFAULT);
    let twin = a3::hook_gkr_pair(&vw, &vt, &mut tt);
    assert!(twin.is_some(), "{p:?}: the twin fell back");
    assert_eq!(text(&twin.flatten()), text(&pin), "{p:?}: pair");
    assert_eq!(tt.digest(), tp.digest(), "{p:?}: digest");
    let mut on = None;
    flags::with(Wp::A3, true, || on = Some(pin_pair(&d, &mut tf, lf::FTreeGpu::DEFAULT)));
    let off = pin_pair(&d, &mut to, lf::FTreeGpu::OFF);
    assert_eq!(text(&on.flatten()), text(&off), "{p:?}: flag on vs OFF arm");
    assert_eq!(tf.digest(), to.digest(), "{p:?}: OFF-arm digest");
    if zero > 0 {
        assert!(pin.is_none(), "{p:?}: zero root expected");
    }
    let mut tm = tr(true);
    let mo = ma::prove_pair(&d.w.leaf(), &d.t.leaf(), &mut tm);
    let mo = mo.map(|(a, b)| (a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3));
    assert_eq!(text(&mo), text(&pin), "{p:?}: model pair");
    eprintln!("a3 pair ok {p:?} n_w={nw} n_t={nt}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a3_gk_edges() {
    assert!(!CASES.is_empty(), "a3: no G-K edge cases");
    let mut g = Gen(0xa3_6564);
    for cs in CASES {
        side_case(&mut g, cs);
        eprintln!("a3 side ok {cs:?}");
    }
    for p in PAIRS {
        pair_case(&mut g, p);
    }
    let bad: Vec<E> = vec![sg::from_s([1, 0]); 3];
    let mut t = tr(false);
    let d0 = t.digest();
    assert!(a3::hook_side_at(&bad, None, sg::from_s([9, 0]), &mut t).is_none(), "shape 3 must fall back");
    assert_eq!(t.digest(), d0, "shape 3 digest");
}

/// Post-write faults: bytes equal the host, census `launch_failed`.
fn post_fault(g: &mut Gen, cs: &Case, f: (Step, u32)) {
    let o = owned(g, cs);
    let (mut tp, mut tt) = (tr(cs.prefix), tr(cs.prefix));
    let pin = pin_side(&o, &mut tp, lf::FTreeGpu::DEFAULT);
    let before = counts("sub.1to1.a3.side");
    a3::set_fault(Some(f));
    let twin = twin_side(&o, &mut tt);
    a3::set_fault(None);
    let after = counts("sub.1to1.a3.side");
    assert_eq!(text(&twin), text(&pin), "{cs:?} {f:?}: resumed side");
    assert_eq!(tt.digest(), tp.digest(), "{cs:?} {f:?}: digest");
    assert_eq!(after.launch_failed, before.launch_failed + 1, "{cs:?} {f:?}: launch_failed");
    assert_eq!(crate::gpu1to1::a3_ffi::clear_error(), 0, "{cs:?} {f:?}: stale CUDA error");
}

/// Pre-write faults: `None`, digest unchanged, no stale CUDA error.
fn pre_fault(g: &mut Gen, cs: &Case, k4f: Fault, a3f: Option<(Step, u32)>) {
    let o = owned(g, cs);
    let mut t = tr(cs.prefix);
    let d0 = t.digest();
    k4::set_fault(k4f);
    a3::set_fault(a3f);
    let twin = twin_side(&o, &mut t);
    k4::set_fault(Fault::None);
    a3::set_fault(None);
    assert!(twin.is_none(), "{cs:?} {k4f:?} {a3f:?}: pre-write fault must give None");
    assert_eq!(t.digest(), d0, "{cs:?} {k4f:?} {a3f:?}: digest");
    assert_eq!(crate::gpu1to1::a3_ffi::clear_error(), 0, "{cs:?} {k4f:?} {a3f:?}: stale CUDA error");
}

/// Pair faults: the twin result equals the pin, digest equal.
fn pair_fault(g: &mut Gen, p: &(usize, usize, u8, u8, u8), k4f: Fault, a3f: Option<(Step, u32)>, pre: bool) {
    let &(nw, nt, kind, num, zero) = p;
    let d = pair_data(g, nw, nt, kind, num, zero);
    let (vw, vt) = views(&d);
    let (mut tp, mut tt) = (tr(true), tr(true));
    let pin = pin_pair(&d, &mut tp, lf::FTreeGpu::DEFAULT);
    let d0 = tt.digest();
    let before = counts("sub.1to1.a3.virtual");
    k4::set_fault(k4f);
    a3::set_fault(a3f);
    let twin = a3::hook_gkr_pair(&vw, &vt, &mut tt);
    k4::set_fault(Fault::None);
    a3::set_fault(None);
    let after = counts("sub.1to1.a3.virtual");
    if !pre {
        assert_eq!(after.launch_failed, before.launch_failed + 1, "{p:?} {k4f:?} {a3f:?}: launch_failed");
    }
    if pre {
        assert!(twin.is_none(), "{p:?} {k4f:?} {a3f:?}: pre-write pair fault must give None");
        assert_eq!(tt.digest(), d0, "{p:?}: digest after pre-write fault");
    } else {
        assert_eq!(text(&twin.flatten()), text(&pin), "{p:?} {k4f:?} {a3f:?}: resumed pair");
        assert_eq!(tt.digest(), tp.digest(), "{p:?} {k4f:?} {a3f:?}: digest");
    }
    assert_eq!(crate::gpu1to1::a3_ffi::clear_error(), 0, "{p:?}: stale CUDA error");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a3_gk_fallback() {
    assert!(!CASES.is_empty(), "a3: no G-K fallback cases");
    let mut g = Gen(0xa3_6662);
    for cs in [c(8, 1, R, 1, 0, true), c(13, 2, R, 0, 0, false), c(3, 1, R, 0, 0, false)] {
        pre_fault(&mut g, &cs, Fault::Upload, None);
        pre_fault(&mut g, &cs, Fault::Build, None);
        pre_fault(&mut g, &cs, Fault::None, Some((Step::Root, 0)));
        let n = cs.n as u32;
        let rounds = n * (n - 1) / 2;
        for f in [
            (Step::Split, 0),
            (Step::Split, n - 1),
            (Step::Eq, n / 2),
            (Step::Round, 0),
            (Step::Round, rounds / 2),
            (Step::Fold, rounds.saturating_sub(1)),
            (Step::Finals, 0),
            (Step::Finals, n - 1),
        ] {
            post_fault(&mut g, &cs, f);
        }
    }
    let p = (12usize, 4usize, 1u8, 2u8, 0u8);
    let wr = 12 * 11 / 2;
    pair_fault(&mut g, &p, Fault::Upload, None, true);
    pair_fault(&mut g, &p, Fault::Build, None, true);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Root, 0)), true);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Root, 1)), true);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Round, wr / 2)), false);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Round, wr)), false);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Finals, 12 + 3)), false);
    pair_fault(&mut g, &p, Fault::None, Some((Step::Split, 12)), false);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a3_census_fires() {
    assert!(!CASES.is_empty(), "a3: no census case");
    let mut g = Gen(0xa3_6366);
    let o = owned(&mut g, &CASES[14]);
    let (mut tp, mut tt) = (tr(false), tr(false));
    let pin = pin_side(&o, &mut tp, lf::FTreeGpu::DEFAULT);
    let before = counts("sub.1to1.a3.side");
    let mut on = None;
    flags::with(Wp::A3, true, || on = Some(pin_side(&o, &mut tt, lf::FTreeGpu::DEFAULT)));
    let after = counts("sub.1to1.a3.side");
    assert_eq!(text(&on.flatten()), text(&pin), "census side bytes");
    assert_eq!(after.device, before.device + 1, "a3.side device");
    assert_eq!(after.launch_failed, before.launch_failed, "a3.side launch_failed");
    let d = pair_data(&mut g, 12, 4, 1, 1, 0);
    let (mut tp, mut tt) = (tr(true), tr(true));
    let pin = pin_pair(&d, &mut tp, lf::FTreeGpu::DEFAULT);
    let before = counts("sub.1to1.a3.virtual");
    let mut on = None;
    flags::with(Wp::A3, true, || on = Some(pin_pair(&d, &mut tt, lf::FTreeGpu::DEFAULT)));
    let after = counts("sub.1to1.a3.virtual");
    assert_eq!(text(&on.flatten()), text(&pin), "census pair bytes");
    assert_eq!(after.device, before.device + 1, "a3.virtual device");
    assert_eq!(after.launch_failed, before.launch_failed, "a3.virtual launch_failed");
}
