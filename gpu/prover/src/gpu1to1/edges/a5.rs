//! A5 edge set: claim batching: H28 `batch_claims`, H29
//! `prove_batch_slots_ext`, H29b `prove_batch_slots_collapsed_ext`.
//! A claim point has `nv` coordinates: the data point `z` (first `n`), then `n_slot_vars` slot bits
//! (each exactly 0 or 1), then zero padding. Oracles: the pin `slot_layout` (decides refusal and holes
//! in the self-test) and `eval_base_at_ext` (the claimed values).
#![allow(dead_code)]
use super::*;
use crate::matmul::EvalClaim;
use zkml_reduction::stark::attn::ext::slot_layout;

/// The pin `eval_base_at_ext`, with the 0-variable case (a single value) done directly.
fn eval_f(f: &[B], point: &[E]) -> E {
    if point.is_empty() {
        crate::goldilocks::lift(f[0])
    } else {
        crate::sumcheck_ext::eval_base_at_ext(f, point)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// 24 claims on 6 distinct `z`, 4 slots each, contiguous (the reference wexp block).
    SixContiguous,
    /// The same claims with `z` interleaved.
    Interleaved,
    /// Every claim names the same slot.
    AllOneSlot,
    /// One slot is never named (a hole).
    UnnamedSlot,
    /// Two identical claims.
    EqualClaims,
    /// A single claim.
    One,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    None,
    /// A slot coordinate equal to 2.
    SlotCoordTwo,
    /// A slot coordinate with `c0 = 1` and `c1 != 0`.
    SlotCoordExt,
    /// A point of the wrong arity.
    WrongArity,
}

/// H29: `f` of `2^n_vars` B, `n_slot_vars` of the `n_vars` coordinates are slot bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpec {
    pub n_vars: usize,
    pub n_slot_vars: usize,
    pub layout: Layout,
    pub refusal: Refusal,
    pub f: Fill,
    /// z with c1 = 0 (base points) instead of full ext points.
    pub base_points: bool,
    pub seed: u64,
}
impl SlotSpec {
    pub fn n(&self) -> usize {
        self.n_vars - self.n_slot_vars
    }
    pub fn f_b(&self) -> Vec<B> {
        fill_b(self.f, 1 << self.n_vars, self.seed)
    }
    fn z(&self, k: usize) -> Vec<E> {
        let fill = if self.base_points { Fill::C1Zero } else { Fill::Rand };
        fill_e(fill, self.n(), self.seed.wrapping_add(100 + k as u64))
    }
    fn slot_bits(&self, s: usize) -> Vec<E> {
        (0..self.n_slot_vars).map(|j| e_of([((s >> j) & 1) as u64, 0])).collect()
    }
    /// `(distinct z index, slot)` of each claim.
    pub fn shape(&self) -> Vec<(usize, usize)> {
        let ns = 1usize << self.n_slot_vars;
        match self.layout {
            Layout::SixContiguous => (0..24).map(|i| (i / 4, (i % 4) % ns)).collect(),
            Layout::Interleaved => (0..24).map(|i| (i % 6, (i / 6) % ns)).collect(),
            Layout::AllOneSlot => (0..6).map(|i| (i, ns - 1)).collect(),
            Layout::UnnamedSlot => (0..(ns.max(2) - 1)).map(|s| (0, s)).collect(),
            Layout::EqualClaims => vec![(0, 0), (0, 0)],
            Layout::One => vec![(0, 0)],
        }
    }
    /// Claims with values from the pin `eval_base_at_ext` of `f` (so an honest case proves).
    pub fn claims(&self) -> Vec<EvalClaim<E>> {
        let f = self.f_b();
        let mut v: Vec<EvalClaim<E>> = self
            .shape()
            .into_iter()
            .map(|(k, s)| {
                let mut point = self.z(k);
                point.extend(self.slot_bits(s));
                let value = eval_f(&f, &point);
                EvalClaim { point, value }
            })
            .collect();
        match self.refusal {
            Refusal::None => {}
            Refusal::SlotCoordTwo if self.n_slot_vars > 0 => v[0].point[self.n()] = e_of([2, 0]),
            Refusal::SlotCoordExt if self.n_slot_vars > 0 => v[0].point[self.n()] = e_of([1, 5]),
            Refusal::WrongArity => v[0].point.push(e_of([0, 0])),
            _ => {}
        }
        v
    }
    pub fn expect_refusal(&self) -> bool {
        self.refusal != Refusal::None && (self.n_slot_vars > 0 || self.refusal == Refusal::WrongArity)
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, 2)
    }
}

/// H29b: `cols` columns of `2^n` B, `n_slot_vars` slot bits, claim points of `nv` coordinates (`nv >= n + n_slot_vars`,
/// zero padding past them), with holes (slots no claim names) or a refused layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollapsedSpec {
    pub n: usize,
    pub n_slot_vars: usize,
    pub cols: usize,
    pub pad: usize,
    pub holes: Holes,
    pub refusal: Refusal,
    pub base_points: bool,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holes {
    None,
    /// A few (one slot of the claimed set missing at one point).
    Few,
    /// Most `(point, slot)` pairs are holes: one claim only.
    Many,
}
impl CollapsedSpec {
    pub fn nv(&self) -> usize {
        self.n + self.n_slot_vars + self.pad
    }
    pub fn cols_b(&self) -> Vec<Vec<B>> {
        (0..self.cols).map(|i| fill_b(Fill::Rand, 1 << self.n, self.seed.wrapping_add(i as u64))).collect()
    }
    pub fn claims(&self) -> Vec<EvalClaim<E>> {
        let ns = 1usize << self.n_slot_vars;
        let cols = self.cols_b();
        let z = |k: usize| fill_e(if self.base_points { Fill::C1Zero } else { Fill::Rand }, self.n, self.seed.wrapping_add(500 + k as u64));
        let named: Vec<(usize, usize)> = match self.holes {
            Holes::None => (0..3).flat_map(|k| (0..self.cols).map(move |s| (k, s))).collect(),
            Holes::Few => (0..3).flat_map(|k| (0..self.cols).filter(move |&s| !(k == 1 && s == self.cols - 1)).map(move |s| (k, s))).collect(),
            Holes::Many => vec![(0, 0)],
        };
        let mut out: Vec<EvalClaim<E>> = named
            .into_iter()
            .map(|(k, s)| {
                let mut point = z(k);
                point.extend((0..self.n_slot_vars).map(|j| e_of([((s >> j) & 1) as u64, 0])));
                point.extend(vec![e_of([0, 0]); self.pad]);
                let value = if s < cols.len() { eval_f(&cols[s], &point[..self.n]) } else { e_of([0, 0]) };
                EvalClaim { point, value }
            })
            .collect();
        let _ = ns;
        match self.refusal {
            Refusal::None => {}
            Refusal::SlotCoordTwo => out[0].point[self.n] = e_of([2, 0]),
            Refusal::SlotCoordExt => out[0].point[self.n] = e_of([1, 5]),
            Refusal::WrongArity => out[0].point.pop().map(|_| ()).unwrap_or(()),
        }
        out
    }
    /// The pin `slot_layout` decision for these claims.
    pub fn layout_is_some(&self) -> bool {
        slot_layout(self.n, self.n_slot_vars, self.cols, self.nv(), &self.claims()).is_some()
    }
}

/// H28 `batch_claims`: claims on one buffer; boolean points are the cheap path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Booleans {
    AllBoolean,
    NoneBoolean,
    /// The first claim is not boolean, the rest are.
    FirstNot,
    /// Boolean points repeated.
    Repeated,
    OneClaim,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufKind {
    Device,
    Host,
    /// Lazy-absent: the host mirror is not there.
    LazyAbsent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSpec {
    pub n_vars: usize,
    pub claims: usize,
    pub booleans: Booleans,
    pub buf: BufKind,
    pub f: Fill,
    pub seed: u64,
}
impl BatchSpec {
    pub fn f_b(&self) -> Vec<B> {
        fill_b(self.f, 1 << self.n_vars, self.seed)
    }
    pub fn claims_e(&self) -> Vec<EvalClaim<E>> {
        let f = self.f_b();
        let n_claims = if self.booleans == Booleans::OneClaim { 1 } else { self.claims };
        (0..n_claims)
            .map(|i| {
                let boolean = match self.booleans {
                    Booleans::AllBoolean | Booleans::Repeated | Booleans::OneClaim => true,
                    Booleans::NoneBoolean => false,
                    Booleans::FirstNot => i > 0,
                };
                let k = if self.booleans == Booleans::Repeated { i % 2 } else { i };
                let point: Vec<E> = if boolean {
                    let mut r = Sm64(self.seed ^ (k as u64 * 977 + 3));
                    (0..self.n_vars).map(|_| e_of([r.next_u64() & 1, 0])).collect()
                } else {
                    fill_e(Fill::Rand, self.n_vars, self.seed.wrapping_add(900 + k as u64))
                };
                let value = eval_f(&f, &point);
                EvalClaim { point, value }
            })
            .collect()
    }
    pub fn is_boolean(point: &[E]) -> bool {
        point.iter().all(|x| *x == e_of([0, 0]) || *x == e_of([1, 0]))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Slots(SlotSpec),
    Collapsed(CollapsedSpec),
    Batch(BatchSpec),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // H29: n_vars 0, 1, 12, 13 (the pin switch), 20 (1M); n_slot_vars 0, 2, = n_vars
    for &n_vars in &[0usize, 1, 2, 4, 12, 13, 16] {
        let mut nsvs = vec![0usize, 2, n_vars];
        nsvs.sort();
        nsvs.dedup();
        for n_slot_vars in nsvs {
            if n_slot_vars > n_vars {
                continue;
            }
            for layout in [Layout::SixContiguous, Layout::Interleaved, Layout::AllOneSlot, Layout::UnnamedSlot, Layout::EqualClaims, Layout::One] {
                for f in [Fill::Rand, Fill::Zero, Fill::PMinus1, Fill::Const(1 << 32)] {
                    if n_vars >= 12 && !matches!(f, Fill::Rand) {
                        continue;
                    }
                    for base_points in [false, true] {
                        if n_vars >= 12 && base_points {
                            continue;
                        }
                        let spec = SlotSpec { n_vars, n_slot_vars, layout, refusal: Refusal::None, f, base_points, seed: s };
                        push(&mut out, format!("a5/slots/nv{n_vars}/ns{n_slot_vars}/{layout:?}/{}/b{}", fill_name(f), base_points as u8), "slots", Kind::Slots(spec));
                    }
                }
            }
            for refusal in [Refusal::SlotCoordTwo, Refusal::SlotCoordExt, Refusal::WrongArity] {
                let spec = SlotSpec { n_vars, n_slot_vars, layout: Layout::SixContiguous, refusal, f: Fill::Rand, base_points: false, seed: s };
                push(&mut out, format!("a5/slots/nv{n_vars}/ns{n_slot_vars}/refuse_{refusal:?}"), "slots", Kind::Slots(spec));
            }
        }
    }
    // H29b: n 10, 16 (23 on the box); n_slot_vars 3; cols 7, 8; holes; nv > n + n_slot_vars; refusals
    for &n in &[10usize, 16] {
        for &cols in &[7usize, 8] {
            for &pad in &[0usize, 3] {
                for holes in [Holes::None, Holes::Few, Holes::Many] {
                    for base_points in [false, true] {
                        let spec = CollapsedSpec { n, n_slot_vars: 3, cols, pad, holes, refusal: Refusal::None, base_points, seed: s };
                        push(&mut out, format!("a5/collapsed/n{n}/c{cols}/pad{pad}/{holes:?}/b{}", base_points as u8), "collapsed", Kind::Collapsed(spec));
                    }
                }
                for refusal in [Refusal::SlotCoordTwo, Refusal::SlotCoordExt, Refusal::WrongArity] {
                    let spec = CollapsedSpec { n, n_slot_vars: 3, cols, pad, holes: Holes::None, refusal, base_points: false, seed: s };
                    push(&mut out, format!("a5/collapsed/n{n}/c{cols}/pad{pad}/refuse_{refusal:?}"), "collapsed", Kind::Collapsed(spec));
                }
            }
        }
    }
    // H28 batch_claims
    for &n_vars in &[1usize, 4, 10, 13] {
        for booleans in [Booleans::AllBoolean, Booleans::NoneBoolean, Booleans::FirstNot, Booleans::Repeated, Booleans::OneClaim] {
            for buf in [BufKind::Device, BufKind::Host, BufKind::LazyAbsent] {
                for f in [Fill::Rand, Fill::PMinus1, Fill::Zero] {
                    if n_vars >= 10 && f != Fill::Rand {
                        continue;
                    }
                    let spec = BatchSpec { n_vars, claims: 5, booleans, buf, f, seed: s };
                    push(&mut out, format!("a5/batch/nv{n_vars}/{booleans:?}/{buf:?}/{}", f.tag()), "batch", Kind::Batch(spec));
                }
            }
        }
    }
    out
}

fn push(out: &mut Vec<Case>, name: String, class: &'static str, kind: Kind) {
    out.push(Case { name, class, kind });
}

/// Box only: `n_vars` 20 and one at 22 or more; collapsed `n = 23`.
pub fn big_cases() -> Vec<Case> {
    let s = SEEDS[0];
    let mut out = Vec::new();
    for &n_vars in &[20usize, 22] {
        for &n_slot_vars in &[0usize, 2] {
            let spec = SlotSpec { n_vars, n_slot_vars, layout: Layout::SixContiguous, refusal: Refusal::None, f: Fill::Rand, base_points: false, seed: s };
            push(&mut out, format!("a5/slots/nv{n_vars}/ns{n_slot_vars}/SixContiguous"), "slots", Kind::Slots(spec));
        }
    }
    for &cols in &[7usize, 8] {
        let spec = CollapsedSpec { n: 23, n_slot_vars: 3, cols, pad: 0, holes: Holes::None, refusal: Refusal::None, base_points: false, seed: s };
        push(&mut out, format!("a5/collapsed/n23/c{cols}"), "collapsed", Kind::Collapsed(spec));
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 500, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        assert!(!big_cases().is_empty());
        for k in ["slots", "collapsed", "batch"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
    }

    #[test]
    fn slot_claims_have_the_pin_layout_and_refusals_are_refused() {
        let mut some = 0;
        let mut none = 0;
        for x in cases() {
            let Kind::Slots(s) = &x.kind else { continue };
            if s.n_vars > 4 {
                continue;
            }
            let claims = s.claims();
            let n_live = 1usize << s.n_slot_vars;
            // `slot_layout(n, n_slot_vars, n_live, nv, claims)` with nv = n_vars
            let lay = slot_layout(s.n(), s.n_slot_vars, n_live, s.n_vars, &claims);
            assert_eq!(lay.is_none(), s.expect_refusal(), "{}", x.name);
            if lay.is_some() { some += 1 } else { none += 1 }
            if s.refusal == Refusal::None {
                assert!(claims.iter().all(|c| c.point.len() == s.n_vars));
            }
        }
        assert!(some > 100 && none > 10, "some {some} none {none}");
        // layouts: 24 claims on 6 points; one named slot; a hole
        let six = SlotSpec { n_vars: 6, n_slot_vars: 2, layout: Layout::SixContiguous, refusal: Refusal::None, f: Fill::Rand, base_points: false, seed: 1 };
        assert_eq!(six.shape().len(), 24);
        let zs: std::collections::BTreeSet<usize> = six.shape().iter().map(|x| x.0).collect();
        assert_eq!(zs.len(), 6);
        let un = SlotSpec { layout: Layout::UnnamedSlot, ..six };
        let named: std::collections::BTreeSet<usize> = un.shape().iter().map(|x| x.1).collect();
        assert!(named.len() < 1 << 2, "a slot no claim names");
    }

    #[test]
    fn collapsed_holes_and_refusals_follow_the_pin() {
        for x in cases() {
            let Kind::Collapsed(s) = &x.kind else { continue };
            if s.n > 10 {
                continue;
            }
            let ok = s.layout_is_some();
            assert_eq!(ok, s.refusal == Refusal::None, "{}", x.name);
            if ok {
                let lay = slot_layout(s.n, s.n_slot_vars, s.cols, s.nv(), &s.claims()).unwrap();
                let _ = lay;
            }
        }
        let c = cases();
        let cs: Vec<&CollapsedSpec> = c.iter().filter_map(|x| if let Kind::Collapsed(s) = &x.kind { Some(s) } else { None }).collect();
        assert!(cs.iter().any(|s| s.pad > 0) && cs.iter().any(|s| s.holes == Holes::Many) && cs.iter().any(|s| s.cols == 7) && cs.iter().any(|s| s.cols == 8));
        assert!(big_cases().iter().any(|x| matches!(&x.kind, Kind::Collapsed(s) if s.n == 23)));
    }

    #[test]
    fn batch_claims_booleans() {
        let c = cases();
        for x in &c {
            let Kind::Batch(b) = &x.kind else { continue };
            if b.n_vars > 4 {
                continue;
            }
            let cl = b.claims_e();
            let flags: Vec<bool> = cl.iter().map(|c| BatchSpec::is_boolean(&c.point)).collect();
            match b.booleans {
                Booleans::AllBoolean | Booleans::Repeated | Booleans::OneClaim => assert!(flags.iter().all(|&f| f)),
                Booleans::NoneBoolean => assert!(flags.iter().all(|&f| !f) || b.n_vars == 1, "{}", x.name),
                Booleans::FirstNot => assert!(!flags[0] || b.n_vars == 1),
            }
            if b.booleans == Booleans::OneClaim {
                assert_eq!(cl.len(), 1);
            }
        }
        let rep = BatchSpec { n_vars: 4, claims: 5, booleans: Booleans::Repeated, buf: BufKind::Host, f: Fill::Rand, seed: 1 }.claims_e();
        assert_eq!(rep[0].point, rep[2].point);
        for k in [BufKind::Device, BufKind::Host, BufKind::LazyAbsent] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Batch(b) if b.buf == k)));
        }
    }
}
