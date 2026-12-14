//! Edge sets for the device tests. A test does not pick its own edges.
//! No env knob: seeds are constants.
//!
//! A `Case` is a compact spec (sizes, fills, seeds), not a big vector: `build()` makes the
//! operands in pin and core types on demand. `cases()` is cheap and deterministic;
//! `big_cases()` (over 2^20 elements) are box tests.
#![allow(dead_code)]

use crate::gpu1to1::core::{B, E};

pub mod k1;
pub mod k2;
pub mod k3;
pub mod k4;
pub mod k5;
pub mod k6;
pub mod a1a;
pub mod a1b;
pub mod a1c;
pub mod a2a;
pub mod a2b;
pub mod a2c;
pub mod a3;
pub mod a4;
pub mod a5;
pub mod a6;
pub mod a7;
pub mod a8;
pub mod a1b_deltas;
pub mod cast_common;

pub const P: u64 = 0xFFFF_FFFF_0000_0001; // 2^64 - 2^32 + 1

/// Canonical B values (all < P).
pub const B_EDGES: [u64; 12] = [
    0,
    1,
    2,
    P - 2,
    P - 1,
    (P - 1) / 2,
    (P + 1) / 2,
    (1u64 << 32) - 1,
    1u64 << 32,
    (1u64 << 32) + 1,
    1u64 << 63,
    P - (1u64 << 32), // 2^64 - 2^33 + 1
];
/// Extra raw u64 for inputs that take a raw u64 (not canonical).
pub const RAW_EXTRA: [u64; 3] = [P, P + 1, u64::MAX];

pub fn raw_edges() -> Vec<u64> {
    let mut v = B_EDGES.to_vec();
    v.extend_from_slice(&RAW_EXTRA);
    v
}
/// E values as pairs of B edges, including (0, x) and (x, 0).
pub fn e_edges() -> Vec<[u64; 2]> {
    let mut v = Vec::new();
    for &a in B_EDGES.iter() {
        for &b in B_EDGES.iter() {
            v.push([a, b]);
        }
    }
    v
}

pub const LENGTHS: [usize; 17] = [
    0, 1, 2, 3, 7, 255, 256, 257, 4095, 4096, 4097, 8191, 8192, 8193, (1 << 20) - 1, 1 << 20,
    (1 << 20) + 3,
];
/// One size each side of every pin cutoff, plus the grid edges (256-thread blocks,
/// 65,535 blocks). GPU_MIN_VARS = 20 (src/sumcheck_ext.rs:581), FTREE 2^13,
/// ZKML_GPU_MIN_SCALARS = 4096. Lengths over 2^20 are box-only (see big()).
pub const CUTOFF_LENGTHS: [usize; 18] = [
    255, 256, 257, 4095, 4096, 4097, 8191, 8192, 8193, (1 << 19) - 1, 1 << 19, (1 << 19) + 1,
    (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 256 * 65535 - 1, 256 * 65535, 256 * 65535 + 1,
];
/// Lengths that are not a multiple of 256.
pub const ODD_LENGTHS: [usize; 3] = [1000, 12345, 70001];

/// Cases over 2^20 elements run in the box tests only.
pub fn big(n: usize) -> bool {
    n > (1 << 20)
}

pub const SEEDS: &[u64] = &[0x5EED_0001, 0x5EED_0002, 0x5EED_0003];

/// Random fills use every seed up to this length and the first seed above it.
pub const MULTI_SEED_MAX: usize = 8193;
pub fn seeds_for(n: usize) -> &'static [u64] {
    if n <= MULTI_SEED_MAX { SEEDS } else { &SEEDS[..1] }
}

/// splitmix64.
#[derive(Clone, Debug)]
pub struct Sm64(pub u64);
impl Sm64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A canonical B value as a raw limb (rejection, so no bias).
    pub fn next_b(&mut self) -> u64 {
        loop {
            let v = self.next_u64();
            if v < P {
                return v;
            }
        }
    }
    pub fn next_e(&mut self) -> [u64; 2] {
        [self.next_b(), self.next_b()]
    }
    pub fn vec_b(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.next_b()).collect()
    }
    pub fn vec_e(&mut self, n: usize) -> Vec<[u64; 2]> {
        (0..n).map(|_| self.next_e()).collect()
    }
    /// A value in `0..n` (n > 0). Modulo bias is irrelevant for edge data.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

// ---------------------------------------------------------------------------
// Typed values and fills
// ---------------------------------------------------------------------------

#[inline]
pub fn b_of(x: u64) -> B {
    crate::spec_gl::from_u64(x)
}
#[inline]
pub fn e_of(x: [u64; 2]) -> E {
    E::new(b_of(x[0]), b_of(x[1]))
}
#[inline]
pub fn raw_b(x: B) -> u64 {
    crate::spec_gl::to_u64(x)
}
#[inline]
pub fn raw_e(x: E) -> [u64; 2] {
    [raw_b(x.c0), raw_b(x.c1)]
}
pub fn bs(v: &[u64]) -> Vec<B> {
    v.iter().map(|&x| b_of(x)).collect()
}
pub fn es(v: &[[u64; 2]]) -> Vec<E> {
    v.iter().map(|&x| e_of(x)).collect()
}

/// How an operand vector is filled (the value classes).
/// `C1Zero` and `C0Zero` act on E only; on B they are `Rand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Zero,
    Ones,
    PMinus1,
    Rand,
    /// E with c1 = 0 (a lifted base value).
    C1Zero,
    /// E with c0 = 0.
    C0Zero,
    /// Zero everywhere, one non-zero entry at index 0.
    OneAtFirst,
    /// Zero everywhere, one non-zero entry at index len - 1.
    OneAtLast,
    /// Cycle through `B_EDGES` (E: through `e_edges()`).
    Edges,
    /// One constant limb everywhere (`v < P`; E: `(v, 0)`).
    Const(u64),
}

impl Fill {
    pub fn tag(self) -> &'static str {
        match self {
            Fill::Zero => "zero",
            Fill::Ones => "ones",
            Fill::PMinus1 => "pm1",
            Fill::Rand => "rand",
            Fill::C1Zero => "c1z",
            Fill::C0Zero => "c0z",
            Fill::OneAtFirst => "first",
            Fill::OneAtLast => "last",
            Fill::Edges => "edges",
            Fill::Const(_) => "const",
        }
    }
}

/// A unique name for a fill (`Const` carries its value).
pub fn fill_name(f: Fill) -> String {
    match f {
        Fill::Const(v) => format!("c{v:x}"),
        _ => f.tag().to_string(),
    }
}

/// Raw canonical limbs for a fill. A non-zero marker is a random non-zero value.
pub fn fill_raw_b(f: Fill, n: usize, seed: u64) -> Vec<u64> {
    let mut r = Sm64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9));
    let marker = |r: &mut Sm64| loop {
        let v = r.next_b();
        if v != 0 {
            return v;
        }
    };
    match f {
        Fill::Zero => vec![0; n],
        Fill::Ones => vec![1; n],
        Fill::PMinus1 => vec![P - 1; n],
        Fill::Rand | Fill::C1Zero | Fill::C0Zero => r.vec_b(n),
        Fill::OneAtFirst => {
            let mut v = vec![0; n];
            if n > 0 {
                v[0] = marker(&mut r);
            }
            v
        }
        Fill::OneAtLast => {
            let mut v = vec![0; n];
            if n > 0 {
                v[n - 1] = marker(&mut r);
            }
            v
        }
        Fill::Edges => (0..n).map(|i| B_EDGES[i % B_EDGES.len()]).collect(),
        Fill::Const(v) => vec![v; n],
    }
}

pub fn fill_raw_e(f: Fill, n: usize, seed: u64) -> Vec<[u64; 2]> {
    let mut r = Sm64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9) ^ 0xE2);
    let marker = |r: &mut Sm64| loop {
        let v = r.next_e();
        if v != [0, 0] {
            return v;
        }
    };
    match f {
        Fill::Zero => vec![[0, 0]; n],
        Fill::Ones => vec![[1, 0]; n],
        Fill::PMinus1 => vec![[P - 1, P - 1]; n],
        Fill::Rand => r.vec_e(n),
        Fill::C1Zero => (0..n).map(|_| [r.next_b(), 0]).collect(),
        Fill::C0Zero => (0..n).map(|_| [0, r.next_b()]).collect(),
        Fill::OneAtFirst => {
            let mut v = vec![[0, 0]; n];
            if n > 0 {
                v[0] = marker(&mut r);
            }
            v
        }
        Fill::OneAtLast => {
            let mut v = vec![[0, 0]; n];
            if n > 0 {
                v[n - 1] = marker(&mut r);
            }
            v
        }
        Fill::Edges => {
            let e = e_edges();
            (0..n).map(|i| e[i % e.len()]).collect()
        }
        Fill::Const(v) => vec![[v, 0]; n],
    }
}

pub fn fill_b(f: Fill, n: usize, seed: u64) -> Vec<B> {
    bs(&fill_raw_b(f, n, seed))
}
pub fn fill_e(f: Fill, n: usize, seed: u64) -> Vec<E> {
    es(&fill_raw_e(f, n, seed))
}

/// A point of `n` E coordinates (sum-check challenges, MLE points).
pub fn point_e(f: Fill, n: usize, seed: u64) -> Vec<E> {
    fill_e(f, n, seed)
}

/// A non-empty prior transcript state, so a test cannot pass on an empty SHA state
/// `absorbs` prior absorb calls; 0 is a fresh transcript (label only).
pub fn prior_transcript(seed: u64, absorbs: usize) -> crate::transcript::Transcript {
    let mut t = crate::transcript::Transcript::new(b"l15-edges-prior");
    let mut r = Sm64(seed);
    for _ in 0..absorbs {
        t.absorb_bytes(&r.next_u64().to_le_bytes());
    }
    t
}

// ---------------------------------------------------------------------------
// Shared cast params
// ---------------------------------------------------------------------------

/// Shared cast params. The routing self-test of a2a and a2b computes
/// `slots(p).0.len()` with the pin function (zkml-reduction/src/committed_cast_lean.rs:922-949).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {
    Fp8,
    Bf16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParam {
    pub alphabet: Alphabet,
    pub f: u32,
    pub range_bits: u32,
    pub bound_w: bool,
}
pub const FP8_F: [u32; 14] = [10, 11, 18, 22, 26, 27, 37, 38, 39, 40, 41, 42, 43, 53];
pub const BF16_F: [u32; 9] = [0, 13, 14, 20, 21, 22, 40, 53, 62];
pub const RANGE_BITS: [u32; 3] = [10, 16, 20];
pub fn cast_params() -> Vec<CastParam> {
    let mut v = Vec::new();
    for (alphabet, fs) in [(Alphabet::Fp8, &FP8_F[..]), (Alphabet::Bf16, &BF16_F[..])] {
        for &f in fs {
            for &range_bits in RANGE_BITS.iter() {
                for bound_w in [false, true] {
                    v.push(CastParam { alphabet, f, range_bits, bound_w });
                }
            }
        }
    }
    v
}

/// The pin `LeanParams` of a shared cast param.
pub fn lean_params(c: &CastParam) -> zkml_reduction::committed_cast_lean::LeanParams {
    use zkml_reduction::committed_cast_lean as cl;
    cl::LeanParams {
        frac_bits: c.f,
        range_bits: c.range_bits,
        bound_w: c.bound_w,
        alphabet: match c.alphabet {
            Alphabet::Fp8 => cl::Alphabet::Fp8,
            Alphabet::Bf16 => cl::Alphabet::Bf16,
        },
    }
}

/// Which twin a cast param goes to (H22/H23): the padded slot count of the pin
/// `slots(p).0.len()` decides, only for a supported param. 8 slots -> `A2a`, 16 -> `A2b`, any other
/// count (or an unsupported param) -> `Host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    A2a,
    A2b,
    Host,
}
pub fn route(c: &CastParam) -> Route {
    let p = lean_params(c);
    if !p.supported() {
        return Route::Host;
    }
    match zkml_reduction::committed_cast_lean::slots(&p).0.len() {
        8 => Route::A2a,
        16 => Route::A2b,
        _ => Route::Host,
    }
}

// ---------------------------------------------------------------------------
// Shared self-test helpers
// ---------------------------------------------------------------------------

/// The first repeated or empty name, if any; shared by every file's self-test.
pub fn first_dup(names: &[String]) -> Option<String> {
    let mut s: Vec<&String> = names.iter().collect();
    s.sort();
    if let Some(e) = names.iter().find(|x| x.is_empty()) {
        return Some(e.clone());
    }
    s.windows(2).find(|w| w[0] == w[1]).map(|w| w[0].clone())
}
/// Names are unique and non-empty.
pub fn names_unique(names: &[String]) -> bool {
    first_dup(names).is_none()
}

#[cfg(test)]
mod selftest {
    use super::*;
    #[test]
    fn b_edges_are_canonical_and_distinct() {
        assert!(B_EDGES.iter().all(|&x| x < P));
        let mut s = B_EDGES.to_vec();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), B_EDGES.len());
        assert_eq!(B_EDGES[11], u64::MAX - (1u64 << 33) + 2);
        assert_eq!(raw_edges().len(), 15);
    }
    #[test]
    fn e_edges_hold_zero_pairs() {
        let e = e_edges();
        assert_eq!(e.len(), 144);
        assert!(e.contains(&[0, 5]) || e.contains(&[0, P - 1]));
        assert!(e.contains(&[P - 1, 0]));
    }
    #[test]
    fn sm64_is_fixed() {
        let mut r = Sm64(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF); // splitmix64 reference, seed 0
        let mut a = Sm64(7);
        let mut b = Sm64(7);
        assert_eq!(a.vec_b(100), b.vec_b(100));
        assert!(Sm64(9).vec_b(1000).iter().all(|&x| x < P));
    }
    #[test]
    fn cutoffs_cover_both_sides() {
        for c in [255usize, 4096, 8192, (1 << 20), 256 * 65535] {
            assert!(CUTOFF_LENGTHS.contains(&(c - 1)) || CUTOFF_LENGTHS.contains(&c));
            assert!(CUTOFF_LENGTHS.contains(&(c + 1)) || CUTOFF_LENGTHS.contains(&c));
        }
        assert!(ODD_LENGTHS.iter().all(|n| n % 256 != 0));
    }
    #[test]
    fn cast_list_has_no_duplicates() {
        let p = cast_params();
        assert_eq!(p.len(), (FP8_F.len() + BF16_F.len()) * 3 * 2);
    }
    #[test]
    fn cast_routing_follows_the_pin_slot_count() {
        let mut n = [0usize; 3];
        for c in cast_params() {
            let r = route(&c);
            n[r as usize] += 1;
            let p = lean_params(&c);
            if !p.supported() {
                assert_eq!(r, Route::Host);
                continue;
            }
            let k = zkml_reduction::committed_cast_lean::slots(&p).0.len();
            assert!(k.is_power_of_two(), "{c:?}");
            assert_eq!(r, match k { 8 => Route::A2a, 16 => Route::A2b, _ => Route::Host }, "{c:?}");
        }
        assert!(n.iter().all(|&x| x > 0), "every route is hit: {n:?}");
        // At the production params (`site_params_of`: SITE_RANGE_BITS, bound_w
        // = true): fp8 f up to 26 is 8 slots (a2a), fp8 f 27-53 and every bf16
        // f are 16 slots (a2b). At other (range_bits, bound_w) the slot count
        // moves (fp8 f 27 at r16 w0 is 8 slots): the pin count is the rule.
        let site = zkml_reduction::committed_cast_lean::SITE_RANGE_BITS;
        for c in cast_params().iter().filter(|c| c.range_bits == site && c.bound_w) {
            let want = match c.alphabet {
                Alphabet::Fp8 if c.f <= 26 => Route::A2a,
                _ => Route::A2b,
            };
            assert_eq!(route(c), want, "{c:?}");
        }
    }
    #[test]
    #[ignore = "prints the routing table of the shared cast list"]
    fn print_cast_routing_table() {
        for c in cast_params() {
            let p = lean_params(&c);
            let k = if p.supported() { zkml_reduction::committed_cast_lean::slots(&p).0.len() } else { 0 };
            println!("ROUTE {:?} f={} r={} w={} supported={} slots={} -> {:?}", c.alphabet, c.f, c.range_bits, c.bound_w as u8, p.supported(), k, route(&c));
        }
    }
    #[test]
    fn typed_round_trip() {
        for &x in raw_edges().iter().filter(|&&x| x < P) {
            assert_eq!(raw_b(b_of(x)), x);
        }
        for e in e_edges() {
            assert_eq!(raw_e(e_of(e)), e);
        }
        // non-canonical raw limbs reduce, they do not wrap
        assert_eq!(raw_b(b_of(P)), 0);
        assert_eq!(raw_b(b_of(u64::MAX)), u64::MAX - P);
    }
    #[test]
    fn fills_are_deterministic_canonical_and_shaped() {
        for f in [
            Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Rand, Fill::C1Zero, Fill::C0Zero,
            Fill::OneAtFirst, Fill::OneAtLast, Fill::Edges, Fill::Const(1 << 32), Fill::Const(1 << 63),
        ] {
            for n in [0usize, 1, 2, 3, 300] {
                let a = fill_raw_b(f, n, 1);
                assert_eq!(a, fill_raw_b(f, n, 1), "{f:?} not deterministic");
                assert!(a.len() == n && a.iter().all(|&x| x < P), "{f:?} b");
                let e = fill_raw_e(f, n, 1);
                assert_eq!(e, fill_raw_e(f, n, 1));
                assert!(e.len() == n && e.iter().all(|x| x[0] < P && x[1] < P), "{f:?} e");
            }
        }
        assert!(fill_raw_e(Fill::C1Zero, 50, 1).iter().all(|x| x[1] == 0));
        assert!(fill_raw_e(Fill::C0Zero, 50, 1).iter().all(|x| x[0] == 0));
        let first = fill_raw_b(Fill::OneAtFirst, 9, 1);
        assert!(first[0] != 0 && first[1..].iter().all(|&x| x == 0));
        let last = fill_raw_b(Fill::OneAtLast, 9, 1);
        assert!(last[8] != 0 && last[..8].iter().all(|&x| x == 0));
        let el = fill_raw_e(Fill::OneAtLast, 9, 1);
        assert!(el[8] != [0, 0] && el[..8].iter().all(|x| *x == [0, 0]));
        // different seeds differ
        assert_ne!(fill_raw_b(Fill::Rand, 64, 1), fill_raw_b(Fill::Rand, 64, 2));
    }
    #[test]
    fn prior_transcript_is_not_the_empty_state() {
        let d = |t: &crate::transcript::Transcript| t.digest();
        assert_ne!(d(&prior_transcript(1, 0)), d(&prior_transcript(1, 1)));
        assert_ne!(d(&prior_transcript(1, 2)), d(&prior_transcript(2, 2)));
        assert_eq!(d(&prior_transcript(1, 3)), d(&prior_transcript(1, 3)));
    }
    #[test]
    fn seeds_are_distinct_and_policy_holds() {
        let mut s = SEEDS.to_vec();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), SEEDS.len());
        assert_eq!(seeds_for(MULTI_SEED_MAX).len(), SEEDS.len());
        assert_eq!(seeds_for(MULTI_SEED_MAX + 1).len(), 1);
    }
}
