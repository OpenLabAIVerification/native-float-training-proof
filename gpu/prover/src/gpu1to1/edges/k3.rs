//! K3 edge set: sum-check engine. `cases()` is the union of `cases_sc2()`,
//! `cases_sc3()` and `cases_round0()`; `cases_helpers()` is separate (other
//! functions) and `cases_batched()` only while `prove2_batched` has a caller
//! (its hook was dropped).
//!
//! `log_n` is the number of variables (the operand length is `2^log_n`). Oracles (signatures
//! only): `prove_ext`, `prove`, `prove3_ext`, `prove3_ext_tail`, `prove3_ext_stacked`,
//! `stacked_round0`, `eq_weights`, `fold_ext`, `eval_base_at_ext_multi`, `restrict_base_by_ext`.
//! Cutoffs: `par_min_pairs` = 2^12 pairs (`log_n` 13), `prove_ext_accel` at 2^13 (`log_n` 13).
#![allow(dead_code)]
use super::*;

/// Degree 2, `prove2` (E operands) or `prove2_base` (B operands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sc2Spec {
    pub log_n: u32,
    pub fa: Fill,
    pub fb: Fill,
    pub seed: u64,
    /// Number of prior absorbs in the transcript (`prior_transcript`); never 0 here.
    pub prior: usize,
}
impl Sc2Spec {
    pub fn len(&self) -> usize {
        1usize << self.log_n
    }
    pub fn f_e(&self) -> Vec<E> {
        fill_e(self.fa, self.len(), self.seed)
    }
    pub fn g_e(&self) -> Vec<E> {
        fill_e(self.fb, self.len(), self.seed.wrapping_add(1))
    }
    pub fn f_b(&self) -> Vec<B> {
        fill_b(self.fa, self.len(), self.seed)
    }
    pub fn g_b(&self) -> Vec<B> {
        fill_b(self.fb, self.len(), self.seed.wrapping_add(1))
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, self.prior)
    }
}

/// Degree 3, `prove3`, and `prove3_tail` on the round-0 message and folds of the same operands.
/// `equal` makes all three operands the same vector (`f` is used for `g` and `h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sc3Spec {
    pub log_n: u32,
    pub fills: [Fill; 3],
    pub equal: bool,
    pub seed: u64,
    pub prior: usize,
}
impl Sc3Spec {
    pub fn len(&self) -> usize {
        1usize << self.log_n
    }
    pub fn operands(&self) -> [Vec<E>; 3] {
        let f = fill_e(self.fills[0], self.len(), self.seed);
        if self.equal {
            return [f.clone(), f.clone(), f];
        }
        [f, fill_e(self.fills[1], self.len(), self.seed.wrapping_add(1)), fill_e(self.fills[2], self.len(), self.seed.wrapping_add(2))]
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, self.prior)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Live {
    AllTrue,
    AllFalse,
    Alternating,
    OnlyLast,
}
impl Live {
    pub fn mask(self, s: usize) -> Vec<bool> {
        (0..s)
            .map(|j| match self {
                Live::AllTrue => true,
                Live::AllFalse => false,
                Live::Alternating => j % 2 == 0,
                Live::OnlyLast => j + 1 == s,
            })
            .collect()
    }
}

/// A stacked operand that is never stored: `s` slots of length `n` (a power of two). Row `i`
/// is `(w, [[f_j, g_j]; s])`, the shape of `StackedRow<S>`. A dead slot's `f`, `g` are still
/// random: the engine must read them as zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackedSpec {
    pub s: usize,
    pub n: usize,
    pub live: Live,
    pub wfill: Fill,
    pub seed: u64,
    pub prior: usize,
}
pub type Row = (E, Vec<[E; 2]>);
impl StackedSpec {
    pub fn live_mask(&self) -> Vec<bool> {
        self.live.mask(self.s)
    }
    /// `n` rows. `w` per `wfill`; every `f_j`, `g_j` random non-trivial.
    pub fn rows(&self) -> Vec<Row> {
        let w = fill_e(self.wfill, self.n, self.seed);
        let fg = fill_e(Fill::Rand, self.n * self.s * 2, self.seed.wrapping_add(7));
        (0..self.n)
            .map(|i| (w[i], (0..self.s).map(|j| [fg[(i * self.s + j) * 2], fg[(i * self.s + j) * 2 + 1]]).collect()))
            .collect()
    }
    pub fn total_log(&self) -> u32 {
        (self.s * self.n).trailing_zeros()
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, self.prior)
    }
}

/// `prove2_batched`: `m` instances of `2^log_n`, one shared point, `m` powers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedSpec {
    pub m: usize,
    pub log_n: u32,
    pub seed: u64,
    pub prior: usize,
}
impl BatchedSpec {
    pub fn fs(&self) -> Vec<Vec<E>> {
        (0..self.m).map(|i| fill_e(Fill::Rand, 1 << self.log_n, self.seed + 2 * i as u64)).collect()
    }
    pub fn gs(&self) -> Vec<Vec<E>> {
        (0..self.m).map(|i| fill_e(Fill::Rand, 1 << self.log_n, self.seed + 2 * i as u64 + 1)).collect()
    }
    pub fn powers(&self) -> Vec<E> {
        fill_e(Fill::Rand, self.m, self.seed ^ 0xB0)
    }
}

// ---- helpers ----

/// `eq(point)`: `2^point.len()` weights, bit `i` of the index is `point[i]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EqSpec {
    pub n_pts: usize,
    pub pf: Fill,
    pub seed: u64,
}
impl EqSpec {
    pub fn point(&self) -> Vec<E> {
        point_e(self.pf, self.n_pts, self.seed)
    }
}
/// `fold(x, r)` / `fold_base(x, r)`: `x[2k] + r (x[2k+1] - x[2k])`, `x.len()` even.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldSpec {
    pub base: bool,
    pub len: usize,
    pub xf: Fill,
    pub r: [u64; 2],
    pub seed: u64,
}
impl FoldSpec {
    pub fn x_e(&self) -> Vec<E> {
        fill_e(self.xf, self.len, self.seed)
    }
    pub fn x_b(&self) -> Vec<B> {
        fill_b(self.xf, self.len, self.seed)
    }
    pub fn r_e(&self) -> E {
        e_of(self.r)
    }
}
/// `mle_base(x, points)` (B table, `points.len()` points of `log_n` coordinates) and
/// `mle_ext(x, point)` (E table, one point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MleSpec {
    pub base: bool,
    pub log_n: u32,
    pub n_points: usize,
    pub xf: Fill,
    pub pf: Fill,
    pub seed: u64,
}
impl MleSpec {
    pub fn x_b(&self) -> Vec<B> {
        fill_b(self.xf, 1 << self.log_n, self.seed)
    }
    pub fn x_e(&self) -> Vec<E> {
        fill_e(self.xf, 1 << self.log_n, self.seed)
    }
    pub fn points(&self) -> Vec<Vec<E>> {
        (0..self.n_points).map(|i| point_e(self.pf, self.log_n as usize, self.seed.wrapping_add(100 + i as u64))).collect()
    }
}
/// `restrict(m, eq, rows, cols, collapse_rows)`: `m` is `rows * cols` B, `eq` has `rows`
/// entries when `collapse_rows`, else `cols`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestrictSpec {
    pub rows: usize,
    pub cols: usize,
    pub collapse_rows: bool,
    pub mf: Fill,
    pub ef: Fill,
    pub seed: u64,
}
impl RestrictSpec {
    pub fn m(&self) -> Vec<B> {
        fill_b(self.mf, self.rows * self.cols, self.seed)
    }
    pub fn eq_len(&self) -> usize {
        if self.collapse_rows { self.rows } else { self.cols }
    }
    pub fn eq_e(&self) -> Vec<E> {
        fill_e(self.ef, self.eq_len(), self.seed.wrapping_add(3))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coefs {
    Rand,
    /// The first coefficient is 0.
    FirstZero,
    /// All coefficients are 0.
    AllZero,
    /// Coefficient 1 (E one) on every term.
    Ones,
}
/// `rlc(terms)`: `terms` buffers of `len` E, with a coefficient each. `equal_terms` makes every
/// buffer the same vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlcSpec {
    pub terms: usize,
    pub len: usize,
    pub coefs: Coefs,
    pub equal_terms: bool,
    pub seed: u64,
}
impl RlcSpec {
    pub fn coefs_e(&self) -> Vec<E> {
        let mut c = fill_e(Fill::Rand, self.terms, self.seed ^ 0xC0);
        match self.coefs {
            Coefs::Rand => {}
            Coefs::FirstZero => c[0] = e_of([0, 0]),
            Coefs::AllZero => c.iter_mut().for_each(|x| *x = e_of([0, 0])),
            Coefs::Ones => c.iter_mut().for_each(|x| *x = e_of([1, 0])),
        }
        c
    }
    pub fn buffers(&self) -> Vec<Vec<E>> {
        (0..self.terms)
            .map(|i| fill_e(Fill::Rand, self.len, if self.equal_terms { self.seed } else { self.seed + i as u64 }))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Prove2(Sc2Spec),
    Prove2Base(Sc2Spec),
    Prove3(Sc3Spec),
    /// `prove3_tail` on the round-0 message and folds that the pin builds from the same operands
    /// (`log_n >= 1`).
    Prove3Tail(Sc3Spec),
    Stacked(StackedSpec),
    /// The round-0 kernels `msg` and `fold` on a stacked operand (`n >= 2`).
    Round0(StackedSpec),
    Batched(BatchedSpec),
    Eq(EqSpec),
    Fold(FoldSpec),
    Mle(MleSpec),
    Restrict(RestrictSpec),
    Rlc(RlcSpec),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

/// Numbers of variables of the degree-2/3 cases: 0-3, both sides of the 2^12-pair and 2^13
/// cutoffs (10-13), 16, 20.
pub const LOG_N_SMALL: [u32; 10] = [0, 1, 2, 3, 10, 11, 12, 13, 16, 20];
/// Box only: 2^24 (4 operands of 268 MB).
pub const LOG_N_BIG: [u32; 1] = [24];

const PRIOR: usize = 3;

const FILLS_E: [(Fill, Fill); 9] = [
    (Fill::Rand, Fill::Rand),
    (Fill::Zero, Fill::Rand),
    (Fill::Rand, Fill::Zero),
    (Fill::PMinus1, Fill::PMinus1),
    (Fill::C1Zero, Fill::C1Zero),
    (Fill::C0Zero, Fill::C0Zero),
    (Fill::OneAtFirst, Fill::Rand),
    (Fill::OneAtLast, Fill::Rand),
    (Fill::Ones, Fill::Rand),
];
const FILLS_B: [(Fill, Fill); 7] = [
    (Fill::Rand, Fill::Rand),
    (Fill::Zero, Fill::Rand),
    (Fill::PMinus1, Fill::PMinus1),
    (Fill::OneAtFirst, Fill::Rand),
    (Fill::OneAtLast, Fill::Rand),
    (Fill::Ones, Fill::Rand),
    (Fill::Edges, Fill::Edges),
];
/// Large sizes get a reduced fill list: the classes that change the arithmetic path.
const FILLS_LARGE: [(Fill, Fill); 4] =
    [(Fill::Rand, Fill::Rand), (Fill::PMinus1, Fill::PMinus1), (Fill::C1Zero, Fill::C1Zero), (Fill::OneAtLast, Fill::Rand)];

fn sc2_seeds(log_n: u32, fa: Fill, fb: Fill) -> &'static [u64] {
    if fa == Fill::Rand && fb == Fill::Rand { seeds_for(1usize << log_n) } else { &SEEDS[..1] }
}

fn push_sc2(out: &mut Vec<Case>, logs: &[u32]) {
    for &log_n in logs {
        let large = log_n >= 16;
        for base in [false, true] {
            let list: &[(Fill, Fill)] = if large { &FILLS_LARGE } else if base { &FILLS_B } else { &FILLS_E };
            for &(fa, fb) in list {
                if base && matches!(fa, Fill::C1Zero | Fill::C0Zero) {
                    continue;
                }
                for &seed in sc2_seeds(log_n, fa, fb) {
                    let spec = Sc2Spec { log_n, fa, fb, seed, prior: PRIOR };
                    let (nm, kind) = if base { ("prove2_base", Kind::Prove2Base(spec)) } else { ("prove2", Kind::Prove2(spec)) };
                    out.push(Case { name: format!("k3/{nm}/n{log_n}/{}-{}/s{seed:x}", fa.tag(), fb.tag()), class: nm, kind });
                }
            }
        }
    }
}

/// Degree 2: `prove2`, `prove2_base`.
pub fn cases_sc2() -> Vec<Case> {
    let mut out = Vec::new();
    push_sc2(&mut out, &LOG_N_SMALL);
    out
}

const FILLS3: [([Fill; 3], bool, &str); 12] = [
    ([Fill::Rand, Fill::Rand, Fill::Rand], false, "rand"),
    ([Fill::Zero, Fill::Rand, Fill::Rand], false, "f0"),
    ([Fill::Rand, Fill::Zero, Fill::Rand], false, "g0"),
    ([Fill::Rand, Fill::Rand, Fill::Zero], false, "h0"),
    // one operand all one: the degree drops
    ([Fill::Ones, Fill::Rand, Fill::Rand], false, "f1"),
    ([Fill::Rand, Fill::Ones, Fill::Rand], false, "g1"),
    ([Fill::Rand, Fill::Rand, Fill::Ones], false, "h1"),
    ([Fill::Ones, Fill::Ones, Fill::Rand], false, "fg1"),
    // all three equal
    ([Fill::Rand, Fill::Rand, Fill::Rand], true, "eq3"),
    ([Fill::PMinus1, Fill::PMinus1, Fill::PMinus1], false, "pm1"),
    ([Fill::C1Zero, Fill::C1Zero, Fill::C1Zero], false, "c1z"),
    ([Fill::OneAtLast, Fill::OneAtFirst, Fill::Rand], false, "ends"),
];

fn stacked_list(round0: bool) -> Vec<StackedSpec> {
    let mut v = Vec::new();
    let ns: &[usize] = if round0 { &[2, 4, 8, 64, 1024, 4096, 8192] } else { &[1, 2, 4, 8, 64, 1024, 4096, 8192] };
    for &s in &[1usize, 2, 4, 8] {
        for &n in ns {
            for live in [Live::AllTrue, Live::AllFalse, Live::Alternating, Live::OnlyLast] {
                if s == 1 && matches!(live, Live::Alternating) {
                    continue; // one slot: alternating is all-true
                }
                for wfill in [Fill::Rand, Fill::Ones] {
                    // keep the big n to two live patterns, the rest are not new at that size
                    if n >= 4096 && !matches!(live, Live::AllTrue | Live::OnlyLast) {
                        continue;
                    }
                    if wfill == Fill::Ones && n > 64 {
                        continue;
                    }
                    v.push(StackedSpec { s, n, live, wfill, seed: SEEDS[0], prior: PRIOR });
                }
            }
        }
    }
    // S*n straddles 2^13 and reaches 2^20
    for &s in &[1usize, 8] {
        v.push(StackedSpec { s, n: 1 << 17, live: Live::AllTrue, wfill: Fill::Rand, seed: SEEDS[0], prior: PRIOR });
        v.push(StackedSpec { s, n: 1 << 17, live: Live::OnlyLast, wfill: Fill::Rand, seed: SEEDS[0], prior: PRIOR });
    }
    v
}

fn stacked_name(pfx: &str, x: &StackedSpec) -> String {
    format!("k3/{pfx}/S{}/n{}/{:?}/w{}", x.s, x.n, x.live, x.wfill.tag())
}

/// Degree 3: `prove3`, `prove3_tail`, `prove3_stacked`.
pub fn cases_sc3() -> Vec<Case> {
    let mut out = Vec::new();
    for &log_n in LOG_N_SMALL.iter() {
        let large = log_n >= 16;
        for &(fills, equal, tag) in FILLS3.iter() {
            if large && !matches!(tag, "rand" | "f1" | "eq3" | "pm1" | "c1z") {
                continue;
            }
            let seeds: &[u64] = if tag == "rand" { seeds_for(1usize << log_n) } else { &SEEDS[..1] };
            for &seed in seeds {
                let spec = Sc3Spec { log_n, fills, equal, seed, prior: PRIOR };
                out.push(Case { name: format!("k3/prove3/n{log_n}/{tag}/s{seed:x}"), class: "prove3", kind: Kind::Prove3(spec) });
                if log_n >= 1 && (!large || tag == "rand") && matches!(tag, "rand" | "f1" | "eq3" | "pm1" | "ends" | "h0") {
                    out.push(Case { name: format!("k3/prove3_tail/n{log_n}/{tag}/s{seed:x}"), class: "prove3_tail", kind: Kind::Prove3Tail(spec) });
                }
            }
        }
    }
    for x in stacked_list(false) {
        out.push(Case { name: stacked_name("stacked", &x), class: "stacked", kind: Kind::Stacked(x) });
    }
    out
}

/// Round-0 kernels: `n >= 2`.
pub fn cases_round0() -> Vec<Case> {
    stacked_list(true)
        .into_iter()
        .map(|x| Case { name: stacked_name("round0", &x), class: "round0", kind: Kind::Round0(x) })
        .collect()
}

/// `prove2_batched` (no hook): m = 1, 2, 3, 32 and n = 0, 1, 2, 10; n = 17 is a
/// box case.
pub fn cases_batched() -> Vec<Case> {
    let mut out = Vec::new();
    for &m in &[1usize, 2, 3, 32] {
        for &log_n in &[0u32, 1, 2, 10] {
            out.push(Case {
                name: format!("k3/batched/m{m}/n{log_n}"),
                class: "batched",
                kind: Kind::Batched(BatchedSpec { m, log_n, seed: SEEDS[0], prior: PRIOR }),
            });
        }
    }
    out
}

/// Helpers, one group per function.
pub fn cases_helpers() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // eq: point lengths 0, 1, 2, 3, 10, 11, 12 (PAR_MIN sides), 13, 16, 17, 20; 24 on the box
    for &n_pts in &[0usize, 1, 2, 3, 10, 11, 12, 13, 16, 17, 20] {
        for pf in [Fill::Rand, Fill::C1Zero, Fill::C0Zero, Fill::Zero, Fill::PMinus1, Fill::Ones, Fill::Edges] {
            let large = n_pts >= 16;
            if large && !matches!(pf, Fill::Rand | Fill::C1Zero | Fill::C0Zero) {
                continue;
            }
            out.push(Case { name: format!("k3/eq/n{n_pts}/{}", pf.tag()), class: "eq", kind: Kind::Eq(EqSpec { n_pts, pf, seed: s }) });
        }
    }
    // fold and fold_base: lengths 2, 4, 2^13, 2^20; r = 0, 1, p-1, plus (0,1) and a random E
    let rs: [[u64; 2]; 5] = [[0, 0], [1, 0], [P - 1, 0], [0, 1], Sm64(s).next_e()];
    for base in [false, true] {
        for &len in &[2usize, 4, 8, 1 << 13, 1 << 20] {
            for xf in [Fill::Rand, Fill::Zero, Fill::PMinus1, Fill::C1Zero, Fill::OneAtLast] {
                if base && matches!(xf, Fill::C1Zero) {
                    continue;
                }
                if len >= 1 << 20 && !matches!(xf, Fill::Rand | Fill::PMinus1) {
                    continue;
                }
                for (ri, &r) in rs.iter().enumerate() {
                    let nm = if base { "fold_base" } else { "fold" };
                    out.push(Case {
                        name: format!("k3/{nm}/len{len}/{}/r{ri}", xf.tag()),
                        class: nm,
                        kind: Kind::Fold(FoldSpec { base, len, xf, r, seed: s }),
                    });
                }
            }
        }
    }
    // mle_base: 1, 2, 8 points and n = 0, 1, 10; mle_ext: n = 0, 1, 12
    for &n_points in &[1usize, 2, 8] {
        for &log_n in &[0u32, 1, 10] {
            for pf in [Fill::Rand, Fill::C1Zero, Fill::Zero] {
                out.push(Case {
                    name: format!("k3/mle_base/p{n_points}/n{log_n}/{}", pf.tag()),
                    class: "mle_base",
                    kind: Kind::Mle(MleSpec { base: true, log_n, n_points, xf: Fill::Rand, pf, seed: s }),
                });
            }
        }
    }
    for &log_n in &[0u32, 1, 12] {
        for xf in [Fill::Rand, Fill::Zero, Fill::PMinus1] {
            for pf in [Fill::Rand, Fill::C1Zero, Fill::C0Zero] {
                out.push(Case {
                    name: format!("k3/mle_ext/n{log_n}/{}/{}", xf.tag(), pf.tag()),
                    class: "mle_ext",
                    kind: Kind::Mle(MleSpec { base: false, log_n, n_points: 1, xf, pf, seed: s }),
                });
            }
        }
    }
    // restrict: odd shapes, both axes, eq with c1 = 0
    for &rows in &[1usize, 3, 255, 256, 257] {
        for &cols in &[1usize, 3, 255, 256, 257] {
            for collapse_rows in [false, true] {
                for (ef, mf) in [(Fill::Rand, Fill::Rand), (Fill::C1Zero, Fill::Rand), (Fill::PMinus1, Fill::PMinus1), (Fill::Rand, Fill::Zero)] {
                    out.push(Case {
                        name: format!("k3/restrict/{rows}x{cols}/{}/e{}-m{}", if collapse_rows { "rows" } else { "cols" }, ef.tag(), mf.tag()),
                        class: "restrict",
                        kind: Kind::Restrict(RestrictSpec { rows, cols, collapse_rows, mf, ef, seed: s }),
                    });
                }
            }
        }
    }
    // rlc: 1, 2, 7 terms, a zero coefficient, equal terms
    for &terms in &[1usize, 2, 7] {
        for &len in &[1usize, 2, 255, 256, 257, 8193] {
            for (coefs, equal_terms, tag) in [
                (Coefs::Rand, false, "rand"),
                (Coefs::FirstZero, false, "first0"),
                (Coefs::AllZero, false, "all0"),
                (Coefs::Ones, false, "ones"),
                (Coefs::Rand, true, "equal"),
            ] {
                out.push(Case {
                    name: format!("k3/rlc/t{terms}/len{len}/{tag}"),
                    class: "rlc",
                    kind: Kind::Rlc(RlcSpec { terms, len, coefs, equal_terms, seed: s }),
                });
            }
        }
    }
    out
}

/// The union of the first three groups.
pub fn cases() -> Vec<Case> {
    let mut v = cases_sc2();
    v.extend(cases_sc3());
    v.extend(cases_round0());
    v
}

/// Box only: `log_n` 24, `eq` at 24 points, 2^24 `fold` and the 32 x 2^17 batch.
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    push_sc2(&mut out, &LOG_N_BIG);
    for &log_n in LOG_N_BIG.iter() {
        for &(fills, equal, tag) in FILLS3.iter().filter(|x| matches!(x.2, "rand" | "f1" | "eq3")) {
            let spec = Sc3Spec { log_n, fills, equal, seed: SEEDS[0], prior: PRIOR };
            out.push(Case { name: format!("k3/prove3/n{log_n}/{tag}/s{:x}", SEEDS[0]), class: "prove3", kind: Kind::Prove3(spec) });
        }
    }
    for pf in [Fill::Rand, Fill::C1Zero, Fill::C0Zero] {
        out.push(Case { name: format!("k3/eq/n24/{}", pf.tag()), class: "eq", kind: Kind::Eq(EqSpec { n_pts: 24, pf, seed: SEEDS[0] }) });
    }
    for (m, log_n) in [(32usize, 17u32), (3, 17)] {
        out.push(Case {
            name: format!("k3/batched/m{m}/n{log_n}"),
            class: "batched",
            kind: Kind::Batched(BatchedSpec { m, log_n, seed: SEEDS[0], prior: PRIOR }),
        });
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;

    fn dup(v: &[Case]) -> Option<String> {
        first_dup(&v.iter().map(|x| x.name.clone()).collect::<Vec<_>>())
    }

    #[test]
    fn non_empty_deterministic_unique() {
        for (nm, v) in [
            ("sc2", cases_sc2()),
            ("sc3", cases_sc3()),
            ("round0", cases_round0()),
            ("helpers", cases_helpers()),
            ("batched", cases_batched()),
            ("big", big_cases()),
            ("all", cases()),
        ] {
            assert!(!v.is_empty(), "{nm}");
            assert!(dup(&v).is_none(), "{nm}: duplicate {:?}", dup(&v));
        }
        assert_eq!(cases(), cases());
        assert_eq!(cases_helpers(), cases_helpers());
        // cases() is the union of the first three
        assert_eq!(cases().len(), cases_sc2().len() + cases_sc3().len() + cases_round0().len());
        // the helpers are separate
        assert!(cases().iter().all(|c| c.class != "eq" && c.class != "rlc"));
    }

    #[test]
    fn sc2_has_every_size_both_sides_of_the_cutoffs() {
        let c = cases_sc2();
        for n in [0u32, 1, 2, 3, 10, 11, 12, 13, 16, 20] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove2(s) if s.log_n == n)), "prove2 n{n}");
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove2Base(s) if s.log_n == n)), "prove2_base n{n}");
        }
        // par_min_pairs = 2^12 pairs: log_n 12 has 2^11 pairs, log_n 13 has 2^12
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove2(s) if s.log_n == 12)));
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove2(s) if s.log_n == 13)));
        // every value class
        for f in [Fill::Zero, Fill::PMinus1, Fill::C1Zero, Fill::C0Zero, Fill::OneAtFirst, Fill::OneAtLast, Fill::Rand] {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove2(s) if s.fa == f)), "{f:?}");
        }
        assert!(c.iter().all(|x| match &x.kind {
            Kind::Prove2(s) | Kind::Prove2Base(s) => s.prior > 0,
            _ => false,
        }));
        // 24 is box only
        assert!(c.iter().all(|x| !matches!(&x.kind, Kind::Prove2(s) if s.log_n > 20)));
        assert!(big_cases().iter().any(|x| matches!(&x.kind, Kind::Prove2(s) if s.log_n == 24)));
    }

    #[test]
    fn sc2_operands_are_canonical_with_the_right_shape() {
        for log_n in [0u32, 1, 5] {
            for &(fa, fb) in FILLS_E.iter() {
                let s = Sc2Spec { log_n, fa, fb, seed: 1, prior: 1 };
                let (f, g) = (s.f_e(), s.g_e());
                assert_eq!((f.len(), g.len()), (1usize << log_n, 1usize << log_n));
                assert_eq!(f, s.f_e());
                assert!(f.iter().chain(g.iter()).all(|x| raw_b(x.c0) < P && raw_b(x.c1) < P));
            }
        }
        let s = Sc2Spec { log_n: 4, fa: Fill::C1Zero, fb: Fill::C0Zero, seed: 1, prior: 1 };
        assert!(s.f_e().iter().all(|x| raw_b(x.c1) == 0) && s.g_e().iter().all(|x| raw_b(x.c0) == 0));
        // f and g are different draws
        let r = Sc2Spec { log_n: 6, fa: Fill::Rand, fb: Fill::Rand, seed: 1, prior: 1 };
        assert_ne!(r.f_e(), r.g_e());
    }

    #[test]
    fn sc3_has_the_degree_classes() {
        let c = cases_sc3();
        let s3: Vec<&Sc3Spec> = c.iter().filter_map(|x| if let Kind::Prove3(s) = &x.kind { Some(s) } else { None }).collect();
        assert!(s3.iter().any(|s| s.fills.contains(&Fill::Ones) && !s.equal), "an operand of all one");
        assert!(s3.iter().any(|s| s.equal));
        for n in [0u32, 1, 2, 3, 10, 11, 12, 13, 16, 20] {
            assert!(s3.iter().any(|s| s.log_n == n), "n{n}");
        }
        // the tail needs at least one round
        assert!(c.iter().all(|x| !matches!(&x.kind, Kind::Prove3Tail(s) if s.log_n == 0)));
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Prove3Tail(_))));
        // all three equal really gives equal operands
        let e = Sc3Spec { log_n: 4, fills: [Fill::Rand; 3], equal: true, seed: 3, prior: 1 }.operands();
        assert!(e[0] == e[1] && e[1] == e[2]);
        let d = Sc3Spec { log_n: 4, fills: [Fill::Rand; 3], equal: false, seed: 3, prior: 1 }.operands();
        assert!(d[0] != d[1] && d[1] != d[2]);
        let o = Sc3Spec { log_n: 4, fills: [Fill::Ones, Fill::Rand, Fill::Rand], equal: false, seed: 3, prior: 1 }.operands();
        assert!(o[0].iter().all(|x| raw_e(*x) == [1, 0]));
    }

    #[test]
    fn stacked_covers_s_live_and_n() {
        let c = cases_sc3();
        let st: Vec<&StackedSpec> = c.iter().filter_map(|x| if let Kind::Stacked(s) = &x.kind { Some(s) } else { None }).collect();
        for s in [1usize, 2, 4, 8] {
            assert!(st.iter().any(|x| x.s == s), "S{s}");
        }
        for l in [Live::AllTrue, Live::AllFalse, Live::Alternating, Live::OnlyLast] {
            assert!(st.iter().any(|x| x.live == l), "{l:?}");
        }
        assert!(st.iter().any(|x| x.n == 1), "n = 1 (the materialise path)");
        assert!(st.iter().any(|x| x.n == 2) && st.iter().any(|x| x.n == 4));
        assert!(st.iter().all(|x| x.n.is_power_of_two() && x.s.is_power_of_two()));
        // S*n crosses 2^13 on both sides, and reaches 2^20
        assert!(st.iter().any(|x| x.s * x.n < 1 << 13) && st.iter().any(|x| x.s * x.n >= 1 << 13));
        assert!(st.iter().any(|x| x.s * x.n == 1 << 20));
        // round 0 starts at n = 2
        let r0 = cases_round0();
        assert!(r0.iter().all(|x| matches!(&x.kind, Kind::Round0(s) if s.n >= 2)));
        assert!(r0.iter().any(|x| matches!(&x.kind, Kind::Round0(s) if s.n == 2)));
    }

    #[test]
    fn live_masks_and_rows() {
        assert_eq!(Live::AllTrue.mask(4), vec![true; 4]);
        assert_eq!(Live::AllFalse.mask(4), vec![false; 4]);
        assert_eq!(Live::Alternating.mask(4), vec![true, false, true, false]);
        assert_eq!(Live::OnlyLast.mask(4), vec![false, false, false, true]);
        assert_eq!(Live::OnlyLast.mask(1), vec![true]);
        let x = StackedSpec { s: 4, n: 8, live: Live::Alternating, wfill: Fill::Rand, seed: 9, prior: 1 };
        let rows = x.rows();
        assert_eq!(rows.len(), 8);
        assert!(rows.iter().all(|r| r.1.len() == 4));
        assert_eq!(rows, x.rows());
        // dead slots still hold random data: the engine must ignore it
        assert!(rows.iter().any(|r| r.1[1] != [e_of([0, 0]); 2]));
        assert_eq!(x.total_log(), 5);
    }

    #[test]
    fn helpers_cover_the_part_2b_classes() {
        let c = cases_helpers();
        for k in ["eq", "fold", "fold_base", "mle_base", "mle_ext", "restrict", "rlc"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
        let eq: Vec<&EqSpec> = c.iter().filter_map(|x| if let Kind::Eq(s) = &x.kind { Some(s) } else { None }).collect();
        for n in [0usize, 1, 2, 10, 17, 20] {
            assert!(eq.iter().any(|s| s.n_pts == n), "eq n{n}");
        }
        assert!(eq.iter().any(|s| s.pf == Fill::C1Zero) && eq.iter().any(|s| s.pf == Fill::C0Zero));
        assert!(eq.iter().any(|s| s.n_pts == 11) && eq.iter().any(|s| s.n_pts == 12), "both sides of PAR_MIN");
        assert!(big_cases().iter().any(|x| matches!(&x.kind, Kind::Eq(s) if s.n_pts == 24)));
        let fo: Vec<&FoldSpec> = c.iter().filter_map(|x| if let Kind::Fold(s) = &x.kind { Some(s) } else { None }).collect();
        for l in [2usize, 4, 1 << 13, 1 << 20] {
            assert!(fo.iter().any(|s| s.len == l && s.base) && fo.iter().any(|s| s.len == l && !s.base), "fold len{l}");
        }
        for r in [[0u64, 0], [1, 0], [P - 1, 0]] {
            assert!(fo.iter().any(|s| s.r == r), "{r:?}");
        }
        assert!(fo.iter().all(|s| s.len % 2 == 0 && s.r[0] < P && s.r[1] < P));
        let mb: Vec<&MleSpec> = c.iter().filter_map(|x| if let Kind::Mle(s) = &x.kind { Some(s) } else { None }).collect();
        for p in [1usize, 2, 8] {
            for n in [0u32, 1, 10] {
                assert!(mb.iter().any(|s| s.base && s.n_points == p && s.log_n == n), "mle_base p{p} n{n}");
            }
        }
        for n in [0u32, 1, 12] {
            assert!(mb.iter().any(|s| !s.base && s.log_n == n), "mle_ext n{n}");
        }
        let m = MleSpec { base: true, log_n: 10, n_points: 8, xf: Fill::Rand, pf: Fill::Rand, seed: 1 };
        assert!(m.points().len() == 8 && m.points().iter().all(|p| p.len() == 10));
        assert_ne!(m.points()[0], m.points()[1]);
        assert_eq!(m.x_b().len(), 1024);
    }

    #[test]
    fn restrict_shapes_and_rlc_terms() {
        let c = cases_helpers();
        let rs: Vec<&RestrictSpec> = c.iter().filter_map(|x| if let Kind::Restrict(s) = &x.kind { Some(s) } else { None }).collect();
        for d in [1usize, 3, 255, 256, 257] {
            assert!(rs.iter().any(|s| s.rows == d) && rs.iter().any(|s| s.cols == d), "{d}");
        }
        assert!(rs.iter().any(|s| s.collapse_rows) && rs.iter().any(|s| !s.collapse_rows));
        assert!(rs.iter().any(|s| s.ef == Fill::C1Zero));
        for s in rs.iter().take(60) {
            assert_eq!(s.m().len(), s.rows * s.cols);
            assert_eq!(s.eq_e().len(), if s.collapse_rows { s.rows } else { s.cols });
        }
        let rl: Vec<&RlcSpec> = c.iter().filter_map(|x| if let Kind::Rlc(s) = &x.kind { Some(s) } else { None }).collect();
        for t in [1usize, 2, 7] {
            assert!(rl.iter().any(|s| s.terms == t), "rlc t{t}");
        }
        assert!(rl.iter().any(|s| s.coefs == Coefs::FirstZero) && rl.iter().any(|s| s.equal_terms));
        let z = RlcSpec { terms: 3, len: 5, coefs: Coefs::FirstZero, equal_terms: true, seed: 1 };
        assert_eq!(raw_e(z.coefs_e()[0]), [0, 0]);
        assert_ne!(raw_e(z.coefs_e()[1]), [0, 0]);
        let b = z.buffers();
        assert!(b[0] == b[1] && b[1] == b[2]);
        let nz = RlcSpec { equal_terms: false, ..z };
        assert!(nz.buffers()[0] != nz.buffers()[1]);
    }

    #[test]
    fn batched_has_the_l1_shapes() {
        let c = cases_batched();
        for m in [1usize, 2, 3, 32] {
            for n in [0u32, 1, 2, 10] {
                assert!(c.iter().any(|x| matches!(&x.kind, Kind::Batched(s) if s.m == m && s.log_n == n)), "m{m} n{n}");
            }
        }
        assert!(big_cases().iter().any(|x| matches!(&x.kind, Kind::Batched(s) if s.m == 32 && s.log_n == 17)));
        let b = BatchedSpec { m: 3, log_n: 2, seed: 1, prior: 1 };
        assert!(b.fs().len() == 3 && b.gs().len() == 3 && b.powers().len() == 3);
        assert_ne!(b.fs()[0], b.gs()[0]);
    }
}
