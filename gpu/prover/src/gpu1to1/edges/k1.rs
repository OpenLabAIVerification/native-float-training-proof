//! K1 edge set: generic kernel library. A `Case` is a compact
//! spec: `build()` makes the host operands in core types, `expect_*` is the host model of
//! the result (exact integer or field arithmetic, no device code).
#![allow(dead_code)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    B,
    E,
}

/// Inputs of `map`, `zip`, `scan`, `reduce`, `sum`, `lift`, `zip_base_ext`: two operand
/// vectors of one length. Single-input ops use `a`. Constants come from `consts_b()`/`consts_e()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecSpec {
    pub elem: Elem,
    pub n: usize,
    pub fa: Fill,
    pub fb: Fill,
    pub seed: u64,
}
impl VecSpec {
    pub fn a_b(&self) -> Vec<B> {
        fill_b(self.fa, self.n, self.seed)
    }
    pub fn b_b(&self) -> Vec<B> {
        fill_b(self.fb, self.n, self.seed.wrapping_add(1))
    }
    pub fn a_e(&self) -> Vec<E> {
        fill_e(self.fa, self.n, self.seed)
    }
    pub fn b_e(&self) -> Vec<E> {
        fill_e(self.fb, self.n, self.seed.wrapping_add(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zeros {
    None,
    At0,
    AtLast,
    /// Index 8191, 8192 (the block edge); skipped when n is too short.
    At8191,
    At8192,
    Ends,
    All,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mask {
    NoMask,
    AllZero,
    AllOne,
    /// Mixed 0/1 from the seed.
    Random,
    /// 1 exactly where the input is non-zero, so a zero is never read.
    NonZeroOnly,
}

/// `batch_inverse` input: `x` has zeros at the `zeros` positions and random non-zero values
/// elsewhere; `mask` as given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchInvSpec {
    pub elem: Elem,
    pub n: usize,
    pub zeros: Zeros,
    pub mask: Mask,
    pub seed: u64,
}
impl BatchInvSpec {
    pub fn zero_positions(&self) -> Vec<usize> {
        let n = self.n;
        let mut v: Vec<usize> = match self.zeros {
            Zeros::None => vec![],
            Zeros::At0 => vec![0],
            Zeros::AtLast => vec![n.wrapping_sub(1)],
            Zeros::At8191 => vec![8191],
            Zeros::At8192 => vec![8192],
            Zeros::Ends => vec![0, n.wrapping_sub(1)],
            Zeros::All => (0..n).collect(),
        };
        v.retain(|&i| i < n);
        v.sort();
        v.dedup();
        v
    }
    /// The 0/1 mask, `None` for `Mask::NoMask`.
    pub fn mask_bytes(&self, x_is_zero: &[bool]) -> Option<Vec<u8>> {
        match self.mask {
            Mask::NoMask => None,
            Mask::AllZero => Some(vec![0; self.n]),
            Mask::AllOne => Some(vec![1; self.n]),
            Mask::Random => {
                let mut r = Sm64(self.seed ^ 0x4D41_534B);
                Some((0..self.n).map(|_| (r.next_u64() & 1) as u8).collect())
            }
            Mask::NonZeroOnly => Some(x_is_zero.iter().map(|&z| u8::from(!z)).collect()),
        }
    }
    fn zero_flags(&self) -> Vec<bool> {
        let mut z = vec![false; self.n];
        for i in self.zero_positions() {
            z[i] = true;
        }
        z
    }
    pub fn build_b(&self) -> (Vec<B>, Option<Vec<u8>>) {
        let z = self.zero_flags();
        let mut r = Sm64(self.seed ^ self.n as u64);
        let x: Vec<u64> = z
            .iter()
            .map(|&zero| loop {
                let v = r.next_b();
                if zero {
                    return 0;
                }
                if v != 0 {
                    return v;
                }
            })
            .collect();
        (bs(&x), self.mask_bytes(&z))
    }
    pub fn build_e(&self) -> (Vec<E>, Option<Vec<u8>>) {
        let z = self.zero_flags();
        let mut r = Sm64(self.seed ^ self.n as u64 ^ 0xE2);
        let x: Vec<[u64; 2]> = z
            .iter()
            .map(|&zero| loop {
                let v = r.next_e();
                if zero {
                    return [0, 0];
                }
                if v != [0, 0] {
                    return v;
                }
            })
            .collect();
        (es(&x), self.mask_bytes(&z))
    }
    /// Does the host (and `ZeroPolicy::Error`) see a zero that the mask lets through?
    /// True means `DevErr::Shape("inverse of zero")` under `Error`; `ZeroToZero` never errs.
    pub fn error_policy_fails(&self) -> bool {
        let z = self.zero_flags();
        match self.mask_bytes(&z) {
            None => z.iter().any(|&b| b),
            Some(m) => z.iter().zip(m.iter()).any(|(&zero, &k)| zero && k != 0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keys {
    /// Every key is `k`.
    AllEqual(u32),
    /// Every key is `n_bins - 1`.
    LastBin,
    /// Every bucket is hit once (`n == n_bins`), in a fixed shuffle.
    EveryBucketOnce,
    /// Keys uniform in `0..n_bins`.
    Rand,
    /// Keys in range, except key `n_bins` at the given position (must set `d_err`).
    OneBadAt(usize),
    /// Keys in range, except key `u32::MAX` at the given position.
    OneMaxAt(usize),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistSpec {
    pub n: usize,
    pub n_bins: usize,
    pub keys: Keys,
    pub seed: u64,
}
impl HistSpec {
    /// The key array. Over 2^24 elements this is box only (`big(n)`).
    pub fn build(&self) -> Vec<u32> {
        let (n, nb) = (self.n, self.n_bins);
        let mut r = Sm64(self.seed ^ (n as u64) ^ ((nb as u64) << 32));
        let in_range = |r: &mut Sm64| r.below(nb as u64) as u32;
        match self.keys {
            Keys::AllEqual(k) => vec![k; n],
            Keys::LastBin => vec![(nb - 1) as u32; n],
            Keys::EveryBucketOnce => {
                let mut p: Vec<u32> = (0..n as u32).collect();
                for i in (1..p.len()).rev() {
                    let j = r.below(i as u64 + 1) as usize;
                    p.swap(i, j);
                }
                p
            }
            Keys::Rand => (0..n).map(|_| in_range(&mut r)).collect(),
            Keys::OneBadAt(i) => {
                let mut v: Vec<u32> = (0..n).map(|_| in_range(&mut r)).collect();
                if i < n {
                    v[i] = nb as u32;
                }
                v
            }
            Keys::OneMaxAt(i) => {
                let mut v: Vec<u32> = (0..n).map(|_| in_range(&mut r)).collect();
                if i < n {
                    v[i] = u32::MAX;
                }
                v
            }
        }
    }
    /// A key at or above `n_bins` sets `d_err`; the counts are then not checked.
    pub fn expect_err(&self) -> bool {
        match self.keys {
            Keys::AllEqual(k) => k as usize >= self.n_bins && self.n > 0,
            Keys::OneBadAt(i) | Keys::OneMaxAt(i) => i < self.n,
            _ => false,
        }
    }
    /// The exact counts, or `None` when `expect_err`. Analytic for the all-equal shapes (so the
    /// 2^30 case needs no 4 GiB key array here).
    pub fn expected(&self) -> Option<Vec<u64>> {
        if self.expect_err() {
            return None;
        }
        let mut c = vec![0u64; self.n_bins];
        match self.keys {
            Keys::AllEqual(k) => {
                if self.n > 0 {
                    c[k as usize] = self.n as u64;
                }
            }
            Keys::LastBin => c[self.n_bins - 1] = self.n as u64,
            _ => {
                for k in self.build() {
                    c[k as usize] += 1;
                }
            }
        }
        Some(c)
    }
}

/// Segment sums. `lens` are the segment lengths (offsets are their prefix sums).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegSpec {
    pub elem: Elem,
    pub lens: Vec<usize>,
    pub fill: Fill,
    pub seed: u64,
}
impl SegSpec {
    pub fn total(&self) -> usize {
        self.lens.iter().sum()
    }
    pub fn offsets(&self) -> Vec<u64> {
        let mut o = Vec::with_capacity(self.lens.len() + 1);
        let mut s = 0u64;
        o.push(0);
        for &l in &self.lens {
            s += l as u64;
            o.push(s);
        }
        o
    }
    pub fn vals_b(&self) -> Vec<B> {
        fill_b(self.fill, self.total(), self.seed)
    }
    pub fn vals_e(&self) -> Vec<E> {
        fill_e(self.fill, self.total(), self.seed)
    }
}

/// One segment of `seg_sum_u64_wide`: literal values, or `count` copies of `value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WideSeg {
    Lit(Vec<u64>),
    Rep { value: u64, count: usize },
}
/// Segment sums in a u128 accumulator, refused when a sum passes `u64::MAX`
/// (pin refusal `zkml-reduction/src/committed_wide_exp.rs:2681`, loop `:2648-2682`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegWideSpec {
    pub segs: Vec<WideSeg>,
}
impl SegWideSpec {
    pub fn build(&self) -> (Vec<u64>, Vec<u64>) {
        let mut vals = Vec::new();
        let mut off = vec![0u64];
        for s in &self.segs {
            match s {
                WideSeg::Lit(v) => vals.extend_from_slice(v),
                WideSeg::Rep { value, count } => vals.resize(vals.len() + count, *value),
            }
            off.push(vals.len() as u64);
        }
        (vals, off)
    }
    /// The exact sum of each segment (u128, analytic for `Rep`).
    pub fn sums(&self) -> Vec<u128> {
        self.segs
            .iter()
            .map(|s| match s {
                WideSeg::Lit(v) => v.iter().map(|&x| x as u128).sum(),
                WideSeg::Rep { value, count } => *value as u128 * *count as u128,
            })
            .collect()
    }
    /// `Some(sums)` when every sum fits a u64, `None` when the whole call is refused.
    pub fn expected(&self) -> Option<Vec<u64>> {
        self.sums().into_iter().map(|s| u64::try_from(s).ok()).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdxKind {
    Identity,
    Reverse,
    /// A fixed shuffle: no duplicate.
    Perm,
    /// Random in range: duplicates likely (gather only).
    Rand,
    /// Every index is the same (gather only).
    AllSame,
    /// A permutation with one duplicate (scatter: `DevErr::Shape` in gate mode).
    OneDup,
    /// Index `n_src - 1` everywhere on the last half (gather only).
    LastHeavy,
}
/// `gather`/`scatter`. For gather `n` is the source length and `m` the index count; for
/// scatter `n == m` (the output length is `n`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdxSpec {
    pub elem: Elem,
    pub n: usize,
    pub m: usize,
    pub kind: IdxKind,
    pub seed: u64,
}
impl IdxSpec {
    pub fn idx(&self) -> Vec<u32> {
        let (n, m) = (self.n, self.m);
        let mut r = Sm64(self.seed ^ (n as u64) ^ ((m as u64) << 20));
        let perm = |len: usize, r: &mut Sm64| {
            let mut p: Vec<u32> = (0..len as u32).collect();
            for i in (1..p.len()).rev() {
                let j = r.below(i as u64 + 1) as usize;
                p.swap(i, j);
            }
            p
        };
        match self.kind {
            IdxKind::Identity => (0..m as u32).collect(),
            IdxKind::Reverse => (0..m as u32).map(|i| (n as u32 - 1).wrapping_sub(i) % n.max(1) as u32).collect(),
            IdxKind::Perm => perm(m, &mut r),
            IdxKind::Rand => (0..m).map(|_| r.below(n as u64) as u32).collect(),
            IdxKind::AllSame => vec![(n / 2) as u32; m],
            IdxKind::OneDup => {
                let mut p = perm(m, &mut r);
                if m >= 2 {
                    p[m - 1] = p[0];
                }
                p
            }
            IdxKind::LastHeavy => (0..m).map(|i| if i < m / 2 { (i % n) as u32 } else { (n - 1) as u32 }).collect(),
        }
    }
    pub fn has_dup(&self) -> bool {
        let mut v = self.idx();
        v.sort();
        let l = v.len();
        v.dedup();
        v.len() != l
    }
    pub fn src_b(&self) -> Vec<B> {
        fill_b(Fill::Rand, self.n, self.seed)
    }
    pub fn src_e(&self) -> Vec<E> {
        fill_e(Fill::Rand, self.n, self.seed)
    }
}

/// `counts_to_field`: raw u64 counts, reduced mod p.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountsSpec {
    pub counts: Vec<u64>,
}
impl CountsSpec {
    pub fn expected(&self) -> Vec<B> {
        bs(&self.counts)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Vec(VecSpec),
    BatchInv(BatchInvSpec),
    Hist(HistSpec),
    Seg(SegSpec),
    SegWide(SegWideSpec),
    Gather(IdxSpec),
    Scatter(IdxSpec),
    Counts(CountsSpec),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub op: Op,
}

/// Scalar constants for the `c` argument of `map` and `zip`.
pub fn consts_b() -> Vec<u64> {
    B_EDGES.to_vec()
}
pub fn consts_e() -> Vec<[u64; 2]> {
    vec![[0, 0], [1, 0], [0, 1], [P - 1, P - 1], [P - 1, 0], [0, P - 1], [1 << 32, 1 << 63], [2, 2]]
}

/// Small lengths, the cutoff sizes and the odd lengths.
pub fn lengths_small() -> Vec<usize> {
    let mut v: Vec<usize> = vec![0, 1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 8191, 8192, 8193, (1 << 20) + 7];
    v.extend(CUTOFF_LENGTHS.iter().copied().filter(|&n| !big(n)));
    v.extend(ODD_LENGTHS.iter().copied());
    v.sort();
    v.dedup();
    v
}
/// Box only: the 65,535-block grid edge and 2^24 + 3.
pub fn lengths_big() -> Vec<usize> {
    let mut v = vec![256 * 65535 - 1, 256 * 65535, 256 * 65535 + 1, (1 << 24) + 3];
    v.sort();
    v
}

const PAIRS_B: [(Fill, Fill); 8] = [
    (Fill::Rand, Fill::Rand),
    (Fill::Zero, Fill::Rand),
    (Fill::Rand, Fill::Zero),
    (Fill::PMinus1, Fill::PMinus1),
    (Fill::Edges, Fill::Edges),
    (Fill::OneAtFirst, Fill::Rand),
    (Fill::OneAtLast, Fill::Rand),
    (Fill::Ones, Fill::PMinus1),
];
const PAIRS_E_EXTRA: [(Fill, Fill); 3] =
    [(Fill::C1Zero, Fill::C1Zero), (Fill::C0Zero, Fill::Rand), (Fill::C1Zero, Fill::C0Zero)];

fn vec_cases(out: &mut Vec<Case>, lens: &[usize], pairs_b: &[(Fill, Fill)], with_e_extra: bool) {
    for &n in lens {
        for elem in [Elem::B, Elem::E] {
            let mut pairs = pairs_b.to_vec();
            if elem == Elem::E && with_e_extra {
                pairs.extend_from_slice(&PAIRS_E_EXTRA);
            }
            for (fa, fb) in pairs {
                let seeds: &[u64] = if fa == Fill::Rand && fb == Fill::Rand { seeds_for(n) } else { &SEEDS[..1] };
                for &seed in seeds {
                    out.push(Case {
                        name: format!("k1/vec/{elem:?}/n{n}/{}-{}/s{seed:x}", fa.tag(), fb.tag()),
                        class: "vec",
                        op: Op::Vec(VecSpec { elem, n, fa, fb, seed }),
                    });
                }
            }
        }
    }
}

fn batch_inv_cases(out: &mut Vec<Case>) {
    let lens = [1usize, 2, 3, 31, 32, 33, 1025, 8191, 8192, 8193, (1 << 20) + 7];
    let zs = [Zeros::None, Zeros::At0, Zeros::AtLast, Zeros::At8191, Zeros::At8192, Zeros::Ends, Zeros::All];
    let ms = [Mask::NoMask, Mask::AllZero, Mask::AllOne, Mask::Random, Mask::NonZeroOnly];
    for &n in &lens {
        for elem in [Elem::B, Elem::E] {
            for &zeros in &zs {
                // positions 8191 and 8192 exist only in the long vectors; the rest are dedup'd below
                for &mask in &ms {
                    // keep the 2^20 shape to the cases that matter (one zero at the end, all masks)
                    if n > 8193 && !matches!(zeros, Zeros::None | Zeros::AtLast | Zeros::At0) {
                        continue;
                    }
                    let spec = BatchInvSpec { elem, n, zeros, mask, seed: SEEDS[0] };
                    if matches!(zeros, Zeros::At8191 | Zeros::At8192) && n <= 8191 {
                        continue;
                    }
                    if zeros != Zeros::None && spec.zero_positions().is_empty() {
                        continue;
                    }
                    out.push(Case {
                        name: format!("k1/batch_inv/{elem:?}/n{n}/{zeros:?}/{mask:?}"),
                        class: "batch_inv",
                        op: Op::BatchInv(spec),
                    });
                }
            }
        }
    }
}

fn hist_cases(out: &mut Vec<Case>, big_only: bool) {
    let mut push = |name: String, spec: HistSpec| {
        if (spec.n > (1 << 24) + 3) == big_only {
            out.push(Case { name, class: "hist", op: Op::Hist(spec) });
        }
    };
    let s = SEEDS[0];
    if !big_only {
        for &n_bins in &[1usize, 2, 3, 256, 257, 4096, 65536] {
            for &n in &[0usize, 1, 2, 255, 256, 257, 8193, 100_003] {
                let hi = (n_bins - 1) as u32;
                push(format!("k1/hist/rand/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::Rand, seed: s });
                push(format!("k1/hist/eq0/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::AllEqual(0), seed: s });
                push(format!("k1/hist/eqhi/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::AllEqual(hi), seed: s });
                push(format!("k1/hist/last/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::LastBin, seed: s });
                // key = n_bins: must set d_err, at the first, a middle and the last position
                let mut ats = vec![0usize, n / 2, n.saturating_sub(1)];
                ats.dedup();
                ats.sort();
                ats.dedup();
                for &at in &ats {
                    push(format!("k1/hist/bad/n{n}/b{n_bins}/at{at}"), HistSpec { n, n_bins, keys: Keys::OneBadAt(at), seed: s });
                }
                push(format!("k1/hist/max/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::OneMaxAt(n.saturating_sub(1)), seed: s });
                push(format!("k1/hist/badall/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::AllEqual(n_bins as u32), seed: s });
            }
            // every bucket hit once
            push(format!("k1/hist/once/b{n_bins}"), HistSpec { n: n_bins, n_bins, keys: Keys::EveryBucketOnce, seed: s });
        }
        for &n_bins in &[(1usize << 16) + 1, 1 << 20] {
            push(format!("k1/hist/once/b{n_bins}"), HistSpec { n: n_bins, n_bins, keys: Keys::EveryBucketOnce, seed: s });
        }
        // count limits: all keys equal at the largest laptop shape and its 2^20
        // neighbours
        for &n in &[(1usize << 20) - 1, 1 << 20, (1 << 20) + 7, (1 << 24) + 3] {
            for &n_bins in &[1usize, 4, 1 << 16] {
                push(format!("k1/hist/limit_eq0/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::AllEqual(0), seed: s });
                push(format!("k1/hist/limit_last/n{n}/b{n_bins}"), HistSpec { n, n_bins, keys: Keys::LastBin, seed: s });
            }
        }
        push("k1/hist/limit_rand/n1048583/b1000".into(), HistSpec { n: (1 << 20) + 7, n_bins: 1000, keys: Keys::Rand, seed: s });
    } else {
        // box only: 2^30 keys is 4 GiB of u32; a u32 count would be at 2^30 of 2^32
        for &n_bins in &[1usize, 4, 1 << 16] {
            push(format!("k1/hist/limit_eq0/n2^30/b{n_bins}"), HistSpec { n: 1 << 30, n_bins, keys: Keys::AllEqual(0), seed: s });
            push(format!("k1/hist/limit_last/n2^30/b{n_bins}"), HistSpec { n: 1 << 30, n_bins, keys: Keys::LastBin, seed: s });
        }
        push("k1/hist/limit_eq0/n2^30+3/b2".into(), HistSpec { n: (1 << 30) + 3, n_bins: 2, keys: Keys::AllEqual(1), seed: s });
    }
}

fn seg_cases(out: &mut Vec<Case>) {
    let shapes: Vec<(&str, Vec<usize>)> = vec![
        ("empty_first_last", vec![0, 5, 0, 3, 0]),
        ("empty_first", vec![0, 7, 2]),
        ("empty_last", vec![7, 2, 0]),
        ("all_empty", vec![0, 0, 0, 0]),
        ("no_segments", vec![]),
        ("one_segment_1", vec![1]),
        ("one_segment_255", vec![255]),
        ("one_segment_256", vec![256]),
        ("one_segment_257", vec![257]),
        ("one_segment_8193", vec![8193]),
        ("one_segment_1m", vec![(1 << 20) + 7]),
        ("all_len1_300", vec![1; 300]),
        ("all_len1_70000", vec![1; 70000]),
        ("block_edges", vec![255, 1, 256, 257, 1024, 1025, 8191, 8192, 8193]),
        ("uniform_16x4096", vec![16; 4096]),
        ("uniform_65537x3", vec![3; 65537]),
        ("one_big_many_small", {
            let mut v = vec![1usize; 1000];
            v.push(100_000);
            v.extend(vec![0; 10]);
            v
        }),
    ];
    for (nm, lens) in shapes {
        for elem in [Elem::B, Elem::E] {
            for fill in [Fill::Rand, Fill::PMinus1, Fill::Zero] {
                out.push(Case {
                    name: format!("k1/seg/{elem:?}/{nm}/{}", fill.tag()),
                    class: "seg",
                    op: Op::Seg(SegSpec { elem, lens: lens.clone(), fill, seed: SEEDS[0] }),
                });
            }
        }
    }
}

fn seg_wide_cases(out: &mut Vec<Case>) {
    use WideSeg::{Lit, Rep};
    let m = u64::MAX;
    let t63 = 1u64 << 63;
    let list: Vec<(&str, Vec<WideSeg>)> = vec![
        ("exactly_max", vec![Lit(vec![m])]),
        ("exactly_max_two", vec![Lit(vec![m - 5, 5])]),
        ("exactly_max_halves", vec![Lit(vec![t63, t63 - 1])]),
        ("exactly_2_64", vec![Lit(vec![m, 1])]),
        ("exactly_2_64_halves", vec![Lit(vec![t63, t63])]),
        // a u64 accumulator wraps these to 0, 1 or 2; the later zero must not hide it
        ("wrap_then_zero", vec![Lit(vec![m, 1, 0])]),
        ("many_max_then_zero", vec![Lit(vec![m, m, m, m, 0])]),
        ("2_65_wraps_to_zero", vec![Lit(vec![m, m, 2, 0, 0])]),
        ("max_plus_zeros", vec![Lit(vec![0, m, 0, 0])]),
        ("first_ok_second_refused", vec![Lit(vec![1, 2, 3]), Lit(vec![m, 1])]),
        ("first_refused_second_ok", vec![Lit(vec![m, m]), Lit(vec![1])]),
        ("refused_in_last_segment", vec![Lit(vec![1]), Lit(vec![2]), Lit(vec![m, 1])]),
        ("empty_first_last", vec![Lit(vec![]), Lit(vec![m]), Lit(vec![]), Lit(vec![7, 8]), Lit(vec![])]),
        ("one_segment", vec![Lit(vec![1, 2, 3, 4, 5])]),
        ("all_len1_max", vec![Lit(vec![m]); 40]),
        ("all_len1_mixed", (0..300u64).map(|i| Lit(vec![if i % 7 == 0 { m } else { i }])).collect()),
        ("no_segments", vec![]),
        ("all_empty", vec![Lit(vec![]); 5]),
        // count limits: 2^20 entries of 2^44 sum to exactly 2^64, one fewer fits
        ("rep_2_44_x_2_20_refused", vec![Rep { value: 1 << 44, count: 1 << 20 }]),
        ("rep_2_44_x_2_20_minus1_ok", vec![Rep { value: 1 << 44, count: (1 << 20) - 1 }]),
        ("rep_max_x_1000", vec![Rep { value: m, count: 1000 }]),
        ("rep_max_x_1", vec![Rep { value: m, count: 1 }]),
        ("rep_max_then_ok", vec![Rep { value: m, count: 1 }, Rep { value: 1, count: 1 << 20 }]),
    ];
    for (nm, segs) in list {
        out.push(Case { name: format!("k1/seg_wide/{nm}"), class: "seg_wide", op: Op::SegWide(SegWideSpec { segs }) });
    }
}

fn idx_cases(out: &mut Vec<Case>) {
    let sizes = [1usize, 2, 3, 31, 32, 33, 255, 256, 257, 1025, 8193, 70001, (1 << 20) + 7];
    for &n in &sizes {
        for elem in [Elem::B, Elem::E] {
            for kind in [IdxKind::Identity, IdxKind::Reverse, IdxKind::Perm, IdxKind::Rand, IdxKind::AllSame, IdxKind::LastHeavy] {
                let mut ms = vec![n, n / 2 + 1];
                ms.sort();
                ms.dedup();
                for m in ms {
                    out.push(Case {
                        name: format!("k1/gather/{elem:?}/n{n}/m{m}/{kind:?}"),
                        class: "gather",
                        op: Op::Gather(IdxSpec { elem, n, m, kind, seed: SEEDS[0] }),
                    });
                }
            }
            for kind in [IdxKind::Identity, IdxKind::Reverse, IdxKind::Perm, IdxKind::OneDup] {
                if kind == IdxKind::OneDup && n < 2 {
                    continue;
                }
                out.push(Case {
                    name: format!("k1/scatter/{elem:?}/n{n}/{kind:?}"),
                    class: "scatter",
                    op: Op::Scatter(IdxSpec { elem, n, m: n, kind, seed: SEEDS[0] }),
                });
            }
        }
    }
}

fn counts_cases(out: &mut Vec<Case>) {
    let c1 = vec![0, 1, 2, P - 1, P, P + 1, 1 << 32, 1 << 63, u64::MAX, u64::MAX - 1, P - 2];
    out.push(Case { name: "k1/counts/edges".into(), class: "counts", op: Op::Counts(CountsSpec { counts: c1 }) });
    out.push(Case { name: "k1/counts/empty".into(), class: "counts", op: Op::Counts(CountsSpec { counts: vec![] }) });
    for &n in &[1usize, 255, 256, 257, 8193] {
        let counts = Sm64(SEEDS[0] ^ n as u64).vec_b(n).into_iter().map(|x| x >> (x % 40)).collect();
        out.push(Case { name: format!("k1/counts/rand_n{n}"), class: "counts", op: Op::Counts(CountsSpec { counts }) });
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    vec_cases(&mut out, &lengths_small(), &PAIRS_B, true);
    batch_inv_cases(&mut out);
    hist_cases(&mut out, false);
    seg_cases(&mut out);
    seg_wide_cases(&mut out);
    idx_cases(&mut out);
    counts_cases(&mut out);
    out
}

/// Over 2^24 elements: box tests only (`big(n)`).
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    vec_cases(&mut out, &lengths_big(), &[(Fill::Rand, Fill::Rand), (Fill::PMinus1, Fill::PMinus1)], false);
    hist_cases(&mut out, true);
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use ark_ff::{Field, Zero};

    fn small_ok(c: &Case) -> bool {
        match &c.op {
            Op::Vec(s) => s.n <= (1 << 20) + 7,
            Op::Hist(s) => s.n <= (1 << 24) + 3,
            _ => true,
        }
    }

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 1000, "{}", c.len());
        assert_eq!(c, cases(), "cases() is not deterministic");
        let d = first_dup(&c.iter().map(|x| x.name.clone()).collect::<Vec<_>>());
        assert!(d.is_none(), "duplicate name {d:?}");
        assert!(c.iter().all(small_ok));
        let b = big_cases();
        assert!(!b.is_empty());
        assert!(names_unique(&b.iter().map(|x| x.name.clone()).collect::<Vec<_>>()));
    }

    #[test]
    fn classes_present() {
        let c = cases();
        for k in ["vec", "batch_inv", "hist", "seg", "seg_wide", "gather", "scatter", "counts"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
    }

    #[test]
    fn vec_cases_cover_the_length_list_and_the_cutoffs() {
        let l = lengths_small();
        for n in [0usize, 1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 8191, 8192, 8193, (1 << 20) + 7, 255, 256, 257, 4095, 4096, 4097] {
            assert!(l.contains(&n), "{n}");
        }
        assert!(l.iter().any(|n| n % 256 != 0 && *n > 256));
        assert!(lengths_big().contains(&((1 << 24) + 3)) && lengths_big().iter().all(|&n| n > 1 << 20));
        let c = cases();
        let has = |f: Fill| c.iter().any(|x| matches!(&x.op, Op::Vec(s) if s.fa == f && s.fb == f));
        assert!(has(Fill::PMinus1) && has(Fill::C1Zero));
        assert!(c.iter().any(|x| matches!(&x.op, Op::Vec(s) if s.fa == Fill::Zero && s.elem == Elem::E)));
        // operands build canonical
        for x in c.iter().filter(|x| matches!(&x.op, Op::Vec(s) if s.n == 257)) {
            if let Op::Vec(s) = &x.op {
                assert_eq!(s.a_b().len(), 257);
                assert_eq!(s.b_e().len(), 257);
            }
        }
        assert!(!consts_b().is_empty() && consts_e().iter().all(|x| x[0] < P && x[1] < P));
    }

    #[test]
    fn batch_inverse_spec_matches_the_arkworks_oracle() {
        for x in cases().iter() {
            let Op::BatchInv(s) = &x.op else { continue };
            if s.n > 8193 {
                continue;
            }
            let zp = s.zero_positions();
            let (zeros_seen, mask) = match s.elem {
                Elem::B => {
                    let (v, m) = s.build_b();
                    assert_eq!(v.len(), s.n);
                    ((0..s.n).filter(|&i| v[i].is_zero()).collect::<Vec<_>>(), m)
                }
                Elem::E => {
                    let (v, m) = s.build_e();
                    assert_eq!(v.len(), s.n);
                    ((0..s.n).filter(|&i| v[i].is_zero()).collect::<Vec<_>>(), m)
                }
            };
            assert_eq!(zeros_seen, zp, "{}", x.name);
            if let Some(m) = &mask {
                assert!(m.len() == s.n && m.iter().all(|&b| b <= 1));
            }
            let fails = match &mask {
                None => !zp.is_empty(),
                Some(m) => zp.iter().any(|&i| m[i] != 0),
            };
            assert_eq!(fails, s.error_policy_fails(), "{}", x.name);
        }
    }

    #[test]
    fn batch_inverse_covers_both_outcomes_and_the_block_edge() {
        let c = cases();
        let bi: Vec<&BatchInvSpec> = c.iter().filter_map(|x| if let Op::BatchInv(s) = &x.op { Some(s) } else { None }).collect();
        assert!(bi.iter().any(|s| s.error_policy_fails()));
        assert!(bi.iter().any(|s| !s.error_policy_fails() && !s.zero_positions().is_empty()), "a masked-out zero");
        assert!(bi.iter().any(|s| s.zeros == Zeros::All));
        for z in [Zeros::At0, Zeros::AtLast, Zeros::At8191, Zeros::At8192, Zeros::Ends] {
            assert!(bi.iter().any(|s| s.zeros == z && !s.zero_positions().is_empty()), "{z:?}");
        }
        for m in [Mask::NoMask, Mask::AllZero, Mask::AllOne, Mask::Random, Mask::NonZeroOnly] {
            assert!(bi.iter().any(|s| s.mask == m), "{m:?}");
        }
        // the oracle really inverts every non-zero element
        let (v, _) = BatchInvSpec { elem: Elem::B, n: 64, zeros: Zeros::None, mask: Mask::NoMask, seed: 1 }.build_b();
        assert!(v.iter().all(|x| x.inverse().is_some()));
        let (v, _) = BatchInvSpec { elem: Elem::E, n: 64, zeros: Zeros::None, mask: Mask::NoMask, seed: 1 }.build_e();
        assert!(v.iter().all(|x| x.inverse().is_some()));
    }

    #[test]
    fn histogram_expected_counts_are_exact_and_cover_the_limits() {
        let c = cases();
        let hs: Vec<&HistSpec> = c.iter().filter_map(|x| if let Op::Hist(s) = &x.op { Some(s) } else { None }).collect();
        // analytic counts equal a direct count on every case up to 2^20
        for s in hs.iter().filter(|s| s.n <= (1 << 16)) {
            let keys = s.build();
            assert_eq!(keys.len(), s.n);
            let bad = keys.iter().any(|&k| k as usize >= s.n_bins);
            assert_eq!(bad, s.expect_err(), "{s:?}");
            match s.expected() {
                None => assert!(bad),
                Some(e) => {
                    let mut d = vec![0u64; s.n_bins];
                    for &k in &keys {
                        d[k as usize] += 1;
                    }
                    assert_eq!(e, d, "{s:?}");
                    assert_eq!(e.iter().sum::<u64>(), s.n as u64);
                }
            }
        }
        // the count-limit classes
        let n_big = (1usize << 24) + 3;
        assert!(hs.iter().any(|s| s.n == n_big && matches!(s.keys, Keys::AllEqual(0))), "all keys equal at 2^24 + 3");
        assert!(hs.iter().any(|s| s.n == n_big && s.keys == Keys::LastBin));
        let e = HistSpec { n: n_big, n_bins: 1, keys: Keys::AllEqual(0), seed: 0 }.expected().unwrap();
        assert_eq!(e, vec![n_big as u64]);
        assert!(hs.iter().any(|s| s.keys == Keys::EveryBucketOnce && s.n == s.n_bins && s.n_bins >= 65536));
        assert!(hs.iter().any(|s| s.n_bins == 1 && s.n > 0 && s.keys == Keys::AllEqual(0)), "n_bins = 1");
        assert!(hs.iter().any(|s| s.keys == Keys::LastBin && s.n > 0), "key = n_bins - 1");
        assert!(hs.iter().any(|s| matches!(s.keys, Keys::AllEqual(k) if k as usize == s.n_bins) && s.expect_err()), "key = n_bins");
        assert!(hs.iter().any(|s| matches!(s.keys, Keys::OneMaxAt(_)) && s.expect_err()));
        assert!(hs.iter().any(|s| s.n == 0 && !s.expect_err()));
        // 2^30 is a box case, analytic
        let b = big_cases();
        let b30: Vec<&HistSpec> = b.iter().filter_map(|x| if let Op::Hist(s) = &x.op { Some(s) } else { None }).collect();
        assert!(b30.iter().any(|s| s.n == 1 << 30 && matches!(s.keys, Keys::AllEqual(0))));
        let e = b30.iter().find(|s| s.n == 1 << 30 && s.n_bins == 4).unwrap().expected().unwrap();
        assert_eq!(e.iter().sum::<u64>(), 1 << 30);
        // a bucket count past u32 must be reachable by the analytic model
        let e = HistSpec { n: (1 << 32) + 5, n_bins: 2, keys: Keys::AllEqual(1), seed: 0 }.expected().unwrap();
        assert_eq!(e[1], (1u64 << 32) + 5);
    }

    #[test]
    fn segments_cover_the_l4_shapes() {
        let c = cases();
        let ss: Vec<&SegSpec> = c.iter().filter_map(|x| if let Op::Seg(s) = &x.op { Some(s) } else { None }).collect();
        assert!(ss.iter().any(|s| s.lens.first() == Some(&0) && s.lens.last() == Some(&0) && s.lens.len() > 2), "empty first and last");
        assert!(ss.iter().any(|s| s.lens.len() == 1));
        assert!(ss.iter().any(|s| s.lens.len() > 100 && s.lens.iter().all(|&l| l == 1)), "all segments of length 1");
        assert!(ss.iter().any(|s| s.lens.is_empty()));
        for s in ss.iter().filter(|s| s.total() < 5000) {
            let o = s.offsets();
            assert_eq!(o.len(), s.lens.len() + 1);
            assert!(o.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(*o.last().unwrap() as usize, s.total());
            assert_eq!(s.vals_b().len(), s.total());
        }
    }

    #[test]
    fn wide_segments_follow_the_pin_refusal_rule() {
        let c = cases();
        let ws: Vec<(&String, &SegWideSpec)> = c.iter().filter_map(|x| if let Op::SegWide(s) = &x.op { Some((&x.name, s)) } else { None }).collect();
        let by = |nm: &str| ws.iter().find(|(n, _)| n.ends_with(nm)).unwrap().1;
        assert_eq!(by("exactly_max").expected(), Some(vec![u64::MAX]), "u64::MAX is accepted");
        assert_eq!(by("exactly_2_64").expected(), None, "2^64 is refused");
        assert_eq!(by("wrap_then_zero").expected(), None);
        assert_eq!(by("many_max_then_zero").expected(), None);
        assert_eq!(by("2_65_wraps_to_zero").expected(), None);
        assert_eq!(by("first_ok_second_refused").expected(), None);
        assert_eq!(by("rep_2_44_x_2_20_refused").expected(), None);
        assert!(by("rep_2_44_x_2_20_minus1_ok").expected().is_some());
        assert_eq!(by("empty_first_last").expected(), Some(vec![0, u64::MAX, 0, 15, 0]));
        // the traps are real: a wrapping u64 accumulator would accept the refused cases
        for nm in ["wrap_then_zero", "2_65_wraps_to_zero"] {
            let wrapped: Vec<u64> = by(nm).segs.iter().map(|s| match s {
                WideSeg::Lit(v) => v.iter().fold(0u64, |a, &x| a.wrapping_add(x)),
                WideSeg::Rep { .. } => unreachable!(),
            }).collect();
            assert!(wrapped.iter().all(|&w| w < 10), "{nm}: {wrapped:?}");
        }
        // build() lays the segments out with the right offsets
        let (v, o) = by("empty_first_last").build();
        assert_eq!(o, vec![0, 0, 1, 1, 3, 3]);
        assert_eq!(v, vec![u64::MAX, 7, 8]);
        assert!(ws.iter().any(|(_, s)| s.segs.len() >= 40 && s.segs.iter().all(|g| matches!(g, WideSeg::Lit(l) if l.len() == 1))));
        assert!(ws.iter().any(|(_, s)| s.segs.len() == 1));
    }

    #[test]
    fn index_specs_are_in_range_and_flag_duplicates() {
        let c = cases();
        for x in c.iter() {
            let (s, scatter) = match &x.op {
                Op::Gather(s) => (s, false),
                Op::Scatter(s) => (s, true),
                _ => continue,
            };
            if s.n > 70001 {
                continue;
            }
            let idx = s.idx();
            assert_eq!(idx.len(), s.m, "{}", x.name);
            assert!(idx.iter().all(|&i| (i as usize) < s.n), "{}", x.name);
            if scatter {
                assert_eq!(s.has_dup(), s.kind == IdxKind::OneDup, "{}", x.name);
            }
            assert_eq!(idx, s.idx());
        }
        assert!(c.iter().any(|x| matches!(&x.op, Op::Scatter(s) if s.kind == IdxKind::OneDup)));
    }

    #[test]
    fn counts_reduce_mod_p_and_cover_the_wrap() {
        let c = cases();
        let e = c.iter().find(|x| x.name == "k1/counts/edges").unwrap();
        let Op::Counts(s) = &e.op else { panic!() };
        let r: Vec<u64> = s.expected().into_iter().map(raw_b).collect();
        assert_eq!(&r[3..6], &[P - 1, 0, 1]);
        assert!(s.counts.contains(&u64::MAX));
        assert_eq!(r[8], u64::MAX - P);
    }
}
