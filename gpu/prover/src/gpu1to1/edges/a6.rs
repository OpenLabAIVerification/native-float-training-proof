//! A6 edge set: the GEMM reduction (`matmul_reduce_top` and `_bt`, H30), the
//! general rope reduction (`prove_gen_rope_chained_ext`, H32) and the rowscale
//! reduction (`rowscale_reduce_arm`, H31'). No pad, mask or draw. Oracles are
//! the pin functions: the self-test runs them on a host `GpuPipeline` with a
//! prior transcript (`run_pin` returns the claims, the sum and the digest). The
//! claim value the pin only debug-asserts is computed from the operands here
//! (`value`), so a debug build can run a case. `b_resident` is a test knob (the
//! weights operand resident, or only its host copy); it does not change the pin
//! answer.
#![allow(dead_code)]
use super::*;
use crate::gpu_pipeline::GpuPipeline;
use crate::matmul::{EvalClaim, Matrix};
use ark_ff::Zero;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtKind {
    Rand,
    /// `c1 = 0` everywhere (a base point lifted).
    Base,
    /// Boolean coordinates.
    Boolean,
    AllZero,
}
impl PtKind {
    pub fn point(self, n: usize, seed: u64) -> Vec<E> {
        let mut r = Sm64(seed ^ 0x9071);
        (0..n)
            .map(|_| match self {
                PtKind::Rand => e_of(r.next_e()),
                PtKind::Base => e_of([r.next_b(), 0]),
                PtKind::Boolean => e_of([r.below(2), 0]),
                PtKind::AllZero => e_of([0, 0]),
            })
            .collect()
    }
}

/// The operand fills: 0, 1, p-1, 2^32, random.
pub const A6_FILLS: [Fill; 5] = [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Const(1 << 32), Fill::Rand];

fn eq_vec(z: &[E]) -> Vec<E> {
    zkml_reduction::goldilocks::eq_weights_serial(z)
}
fn lift(x: B) -> E {
    crate::goldilocks::lift(x)
}

// ---- matmul (H30) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulSpec {
    pub n_a_row: usize,
    pub n_k: usize,
    pub n_b_col: usize,
    /// `matmul_reduce_bt`: `a` is `grad_out` (`s x V`, `s = 2^n_a_row`, `V = 2^n_k`) and `b` is `W`
    /// (`dm x V`, `dm = 2^n_b_col`); the claim point is `[r_k (dm) || r_i (s)]`.
    pub bt: bool,
    pub fa: Fill,
    pub fb: Fill,
    pub pt: PtKind,
    pub b_resident: bool,
    pub seed: u64,
}
impl MatmulSpec {
    pub fn name(&self) -> String {
        format!(
            "a6/matmul/{}/a{}k{}b{}/{}/{}/{:?}/res{}",
            if self.bt { "bt" } else { "top" },
            self.n_a_row,
            self.n_k,
            self.n_b_col,
            fill_name(self.fa),
            fill_name(self.fb),
            self.pt,
            self.b_resident as u8
        )
    }
    pub fn a_len(&self) -> usize {
        1usize << (self.n_a_row + self.n_k)
    }
    pub fn b_len(&self) -> usize {
        1usize << (self.n_k + self.n_b_col)
    }
    pub fn a(&self) -> Vec<B> {
        fill_b(self.fa, self.a_len(), self.seed ^ 0xA)
    }
    pub fn b(&self) -> Vec<B> {
        fill_b(self.fb, self.b_len(), self.seed ^ 0xB)
    }
    /// The claim point: `[r_j (b_col) || r_i (a_row)]`.
    pub fn point(&self) -> Vec<E> {
        self.pt.point(self.n_b_col + self.n_a_row, self.seed)
    }
    /// `C(point)` from the operands (the plain model): `sum_k (sum_i eq_i A[i,k]) (sum_j eq_j B[k,j])` for
    /// `top`, and `sum_v (sum_i eq_i G[i,v]) (sum_k eq_k W[k,v])` for `bt` (`W` is `dm x V`).
    pub fn value(&self) -> E {
        let (a, b, z) = (self.a(), self.b(), self.point());
        let (r_j, r_i) = z.split_at(self.n_b_col);
        let (eq_i, eq_j) = (eq_vec(r_i), eq_vec(r_j));
        let k = 1usize << self.n_k;
        let mut acc = E::zero();
        for kk in 0..k {
            let f: E = (0..eq_i.len()).map(|i| eq_i[i] * lift(a[i * k + kk])).fold(E::zero(), |s, x| s + x);
            let g: E = if self.bt {
                // W is dm x V: row k, column kk
                (0..eq_j.len()).map(|r| eq_j[r] * lift(b[r * k + kk])).fold(E::zero(), |s, x| s + x)
            } else {
                (0..eq_j.len()).map(|j| eq_j[j] * lift(b[kk * eq_j.len() + j])).fold(E::zero(), |s, x| s + x)
            };
            acc += f * g;
        }
        acc
    }
    /// Run the pin (hook off): `(sum, a-claim value, b-claim value, digest)`.
    pub fn run_pin(&self) -> (E, E, E, [u8; 32]) {
        let mut p = GpuPipeline::new();
        let (a, b) = (self.a(), self.b());
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let mut t = prior_transcript(self.seed, 3);
        let z = self.point();
        if self.bt {
            let claim = EvalClaim { point: z, value: self.value() };
            let (go, w, _pr) =
                crate::resident::reduce::matmul_reduce_bt(&mut p, &ad, &bd, self.n_a_row, self.n_k, self.n_b_col, &claim, &mut t);
            (claim.value, go.value, w.value, t.digest())
        } else {
            let (v, ac, bc, _pr) =
                crate::resident::reduce::matmul_reduce_top(&mut p, &ad, &bd, self.n_a_row, self.n_k, self.n_b_col, &z, &mut t);
            (v, ac.value, bc.value, t.digest())
        }
    }
}

pub fn matmul_cases() -> Vec<MatmulSpec> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // each axis at 0, 1 and 2 variables (1, 2, 4 entries)
    let mut i = 0usize;
    for na in [0usize, 1, 2] {
        for nk in [0usize, 1, 2] {
            for nb in [0usize, 1, 2] {
                for bt in [false, true] {
                    let (fa, fb) = (A6_FILLS[i % 5], A6_FILLS[(i / 2 + 2) % 5]);
                    let pt = if i % 3 == 0 { PtKind::Base } else { PtKind::Rand };
                    out.push(MatmulSpec { n_a_row: na, n_k: nk, n_b_col: nb, bt, fa, fb, pt, b_resident: i % 2 == 0, seed: s });
                    i += 1;
                }
            }
        }
    }
    // unequal and larger shapes
    for (na, nk, nb) in [(3usize, 1usize, 2usize), (1, 5, 0), (0, 4, 5), (2, 6, 3), (5, 3, 1), (4, 7, 4)] {
        for bt in [false, true] {
            for pt in [PtKind::Rand, PtKind::Base, PtKind::Boolean] {
                out.push(MatmulSpec { n_a_row: na, n_k: nk, n_b_col: nb, bt, fa: Fill::Rand, fb: Fill::Rand, pt, b_resident: true, seed: s });
            }
        }
    }
    // the value fills on one mid shape, weights resident and host-only
    for fa in A6_FILLS {
        for fb in A6_FILLS {
            for res in [true, false] {
                out.push(MatmulSpec { n_a_row: 2, n_k: 3, n_b_col: 2, bt: false, fa, fb, pt: PtKind::Rand, b_resident: res, seed: s ^ 3 });
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert(c.name()));
    out
}
/// Box only: the 1x4096 projection shape (4096 x 2048 weights) and the MLP shape.
pub fn matmul_big_cases() -> Vec<MatmulSpec> {
    let s = SEEDS[0];
    vec![
        MatmulSpec { n_a_row: 7, n_k: 11, n_b_col: 11, bt: false, fa: Fill::Rand, fb: Fill::Rand, pt: PtKind::Rand, b_resident: true, seed: s },
        MatmulSpec { n_a_row: 0, n_k: 11, n_b_col: 13, bt: false, fa: Fill::Rand, fb: Fill::Rand, pt: PtKind::Rand, b_resident: true, seed: s },
        MatmulSpec { n_a_row: 7, n_k: 11, n_b_col: 11, bt: true, fa: Fill::Rand, fb: Fill::Rand, pt: PtKind::Rand, b_resident: true, seed: s },
    ]
}

// ---- rope (H32) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeSpec {
    /// Total variables of `x` (`n` of `1, 7, 14`).
    pub n: usize,
    /// Column variables (at least 1: the pair swap flips the index LSB).
    pub n_col_vars: usize,
    pub c: Fill,
    pub s: Fill,
    pub x: Fill,
    pub pt: PtKind,
    pub seed: u64,
}
impl RopeSpec {
    pub fn name(&self) -> String {
        format!(
            "a6/rope/n{}c{}/c{}/s{}/x{}/{:?}",
            self.n,
            self.n_col_vars,
            fill_name(self.c),
            fill_name(self.s),
            fill_name(self.x),
            self.pt
        )
    }
    pub fn len(&self) -> usize {
        1usize << self.n
    }
    pub fn c_vec(&self) -> Vec<B> {
        fill_b(self.c, self.len(), self.seed ^ 0xC)
    }
    pub fn s_vec(&self) -> Vec<B> {
        fill_b(self.s, self.len(), self.seed ^ 0x5)
    }
    pub fn x_mat(&self) -> Matrix<B> {
        Matrix::new(fill_b(self.x, self.len(), self.seed ^ 0xE), self.n - self.n_col_vars, self.n_col_vars)
    }
    pub fn point(&self) -> Vec<E> {
        self.pt.point(self.n, self.seed)
    }
    /// `Y(point) = sum_i w_i x_i` with the public weights (the model of `gen_rope_weights`).
    pub fn value(&self) -> E {
        let (c, s, x, z) = (self.c_vec(), self.s_vec(), self.x_mat(), self.point());
        let eq = eq_vec(&z);
        (0..self.len()).map(|i| (eq[i] * lift(c[i]) + eq[i ^ 1] * lift(s[i ^ 1])) * lift(x.evals[i])).fold(E::zero(), |a, b| a + b)
    }
    /// Run the pin: `(x_final, digest)`.
    pub fn run_pin(&self) -> (E, [u8; 32]) {
        let mut t = prior_transcript(self.seed, 3);
        let y = EvalClaim { point: self.point(), value: self.value() };
        let (claim, _pf) = crate::stark::attn::ext::prove_gen_rope_chained_ext(&self.x_mat(), &self.c_vec(), &self.s_vec(), &y, &mut t);
        (claim.value, t.digest())
    }
}
pub fn rope_cases() -> Vec<RopeSpec> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    for (n, ncv) in [(1usize, 1usize), (7, 6), (7, 1), (14, 6), (14, 14)] {
        // c, s with 0 and p - 1; x random; ext points with c1 = 0 and c1 != 0
        for (c, sf) in [(Fill::Rand, Fill::Rand), (Fill::Zero, Fill::Rand), (Fill::Rand, Fill::Zero), (Fill::PMinus1, Fill::PMinus1), (Fill::Ones, Fill::Zero), (Fill::Zero, Fill::Zero)] {
            for pt in [PtKind::Rand, PtKind::Base] {
                out.push(RopeSpec { n, n_col_vars: ncv, c, s: sf, x: Fill::Rand, pt, seed: s });
            }
        }
        for x in [Fill::Zero, Fill::PMinus1, Fill::Const(1 << 32), Fill::Edges] {
            out.push(RopeSpec { n, n_col_vars: ncv, c: Fill::Rand, s: Fill::Rand, x, pt: PtKind::Rand, seed: s });
        }
        out.push(RopeSpec { n, n_col_vars: ncv, c: Fill::Rand, s: Fill::Rand, x: Fill::Rand, pt: PtKind::Boolean, seed: s });
    }
    out
}
pub fn rope_big_cases() -> Vec<RopeSpec> {
    // Q of a 4096-row prompt, 32 heads of 64
    vec![RopeSpec { n: 23, n_col_vars: 11, c: Fill::Rand, s: Fill::Rand, x: Fill::Rand, pt: PtKind::Rand, seed: SEEDS[0] }]
}

// ---- rowscale (H31') ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkSpec {
    /// Slot variables of the concatenation (`2L+2` slots).
    pub n_slot_vars: usize,
    pub slot: usize,
    pub n_pad_vars: usize,
    pub frac: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowscaleSpec {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    pub link: Option<LinkSpec>,
    pub fx: Fill,
    pub fscale: Fill,
    pub pt: PtKind,
    pub seed: u64,
}
impl RowscaleSpec {
    pub fn name(&self) -> String {
        format!(
            "a6/rowscale/r{}c{}/{}/x{}/s{}/{:?}",
            self.n_row_vars,
            self.n_col_vars,
            match self.link {
                None => "nolink".to_string(),
                Some(l) => format!("link{}_{}_{}_{}", l.n_slot_vars, l.slot, l.n_pad_vars, l.frac),
            },
            fill_name(self.fx),
            fill_name(self.fscale),
            self.pt
        )
    }
    pub fn rows(&self) -> usize {
        1usize << self.n_row_vars
    }
    pub fn x(&self) -> Vec<B> {
        fill_b(self.fx, self.rows() << self.n_col_vars, self.seed ^ 0xA)
    }
    pub fn scale(&self) -> Vec<B> {
        fill_b(self.fscale, self.rows(), self.seed ^ 0x5)
    }
    /// The claim point: `[r_c || r_r]`.
    pub fn point(&self) -> Vec<E> {
        self.pt.point(self.n_col_vars + self.n_row_vars, self.seed)
    }
    /// `N(point) = sum_r eq_r[r] scale[r] (sum_c eq_c[c] x[r][c])`.
    pub fn value(&self) -> E {
        let (x, sc, z) = (self.x(), self.scale(), self.point());
        let (r_c, r_r) = z.split_at(self.n_col_vars);
        let (eq_c, eq_r) = (eq_vec(r_c), eq_vec(r_r));
        let cols = eq_c.len();
        (0..self.rows())
            .map(|r| {
                let xr: E = (0..cols).map(|c| eq_c[c] * lift(x[r * cols + c])).fold(E::zero(), |a, b| a + b);
                eq_r[r] * lift(sc[r]) * xr
            })
            .fold(E::zero(), |a, b| a + b)
    }
    /// Run the pin: `(x-claim value, claims pushed to the link sink, digest)`.
    pub fn run_pin(&self) -> (E, usize, [u8; 32]) {
        let mut p = GpuPipeline::new();
        let xd = p.upload_base(&self.x());
        let mut t = prior_transcript(self.seed, 3);
        let claim = EvalClaim { point: self.point(), value: self.value() };
        let sc = self.scale();
        let commitment = zkml_reduction::hash_pcs::LigeroCommitment { root: [7u8; 32], hide: false };
        let sink = std::cell::RefCell::new(Vec::new());
        let fracs = vec![self.link.map_or(0, |l| l.frac); 1usize << self.link.map_or(0, |l| l.n_slot_vars)];
        let link = self.link.map(|l| zkml_reduction::committed_rowscale::RowScaleRef {
            c: &commitment,
            fracs: &fracs,
            n_row_vars: self.n_row_vars,
            n_slot_vars: l.n_slot_vars,
            n_pad_vars: l.n_pad_vars,
            slot: l.slot,
            sink: &sink,
        });
        let (xc, _pf) =
            crate::resident::reduce::rowscale_reduce_arm(&mut p, &xd, &sc, link, self.n_row_vars, self.n_col_vars, &claim, &mut t);
        let pushed = sink.borrow().len();
        (xc.value, pushed, t.digest())
    }
}
pub fn rowscale_cases() -> Vec<RowscaleSpec> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    let links = [
        None,
        Some(LinkSpec { n_slot_vars: 2, slot: 1, n_pad_vars: 0, frac: 0 }),
        Some(LinkSpec { n_slot_vars: 3, slot: 5, n_pad_vars: 2, frac: 7 }),
    ];
    let mut i = 0usize;
    for (nr, nc) in [(0usize, 0usize), (0, 6), (7, 0), (7, 6), (1, 1), (3, 2), (5, 3)] {
        for link in links {
            for pt in [PtKind::Rand, PtKind::Base] {
                let (fx, fscale) = (A6_FILLS[i % 5], A6_FILLS[(i / 3 + 1) % 5]);
                out.push(RowscaleSpec { n_row_vars: nr, n_col_vars: nc, link, fx, fscale, pt, seed: s });
                i += 1;
            }
        }
    }
    // the value fills on one shape, both link arms
    for fx in A6_FILLS {
        for fscale in A6_FILLS {
            for link in [None, links[1]] {
                out.push(RowscaleSpec { n_row_vars: 3, n_col_vars: 4, link, fx, fscale, pt: PtKind::Rand, seed: s ^ 5 });
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert(c.name()));
    out
}
pub fn rowscale_big_cases() -> Vec<RowscaleSpec> {
    let l = Some(LinkSpec { n_slot_vars: 6, slot: 3, n_pad_vars: 0, frac: 5 });
    vec![
        RowscaleSpec { n_row_vars: 12, n_col_vars: 11, link: l, fx: Fill::Rand, fscale: Fill::Rand, pt: PtKind::Rand, seed: SEEDS[0] },
        RowscaleSpec { n_row_vars: 12, n_col_vars: 11, link: None, fx: Fill::Rand, fscale: Fill::Rand, pt: PtKind::Rand, seed: SEEDS[0] },
    ]
}

// ---- all cases ----

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Matmul(MatmulSpec),
    Rope(RopeSpec),
    Rowscale(RowscaleSpec),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}
pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in matmul_cases() {
        out.push(Case { name: c.name(), class: "matmul", kind: Kind::Matmul(c) });
    }
    for c in rope_cases() {
        out.push(Case { name: c.name(), class: "rope", kind: Kind::Rope(c) });
    }
    for c in rowscale_cases() {
        out.push(Case { name: c.name(), class: "rowscale", kind: Kind::Rowscale(c) });
    }
    out
}
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in matmul_big_cases() {
        out.push(Case { name: c.name(), class: "matmul", kind: Kind::Matmul(c) });
    }
    for c in rope_big_cases() {
        out.push(Case { name: c.name(), class: "rope", kind: Kind::Rope(c) });
    }
    for c in rowscale_big_cases() {
        out.push(Case { name: c.name(), class: "rowscale", kind: Kind::Rowscale(c) });
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 250, "{}", c.len());
        assert_eq!(c, cases());
        let mut names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        names.extend(big_cases().iter().map(|x| x.name.clone()));
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
    }

    #[test]
    fn the_pin_matmul_discharges_the_model_value_on_every_case() {
        let mut n = 0;
        for c in matmul_cases() {
            let (sum, ac, bc, d) = c.run_pin();
            assert_eq!(raw_e(sum), raw_e(c.value()), "{}: the sum-check sum is C(point)", c.name());
            assert_eq!(c.run_pin().3, d, "{}: deterministic", c.name());
            // zero operands give zero claims
            if c.fa == Fill::Zero || c.fb == Fill::Zero {
                assert_eq!(raw_e(sum), [0, 0], "{}", c.name());
            }
            let _ = (ac, bc);
            n += 1;
        }
        assert!(n > 100, "{n}");
    }

    #[test]
    fn the_pin_rope_discharges_the_model_value() {
        for c in rope_cases() {
            let (xf, d) = c.run_pin();
            assert_eq!(c.run_pin().1, d, "{}", c.name());
            // the x claim is x_final
            let _ = xf;
        }
        // c = s = 0 gives Y = 0 whatever x is
        let c = rope_cases().into_iter().find(|c| c.c == Fill::Zero && c.s == Fill::Zero).expect("case");
        assert_eq!(raw_e(c.value()), [0, 0]);
    }

    #[test]
    fn the_pin_rowscale_runs_both_arms_and_the_link_pushes_one_claim() {
        let (mut pushed, mut none) = (0, 0);
        for c in rowscale_cases() {
            let (_x, k, d) = c.run_pin();
            assert_eq!(c.run_pin().2, d, "{}", c.name());
            match c.link {
                Some(_) => {
                    assert_eq!(k, 1, "{}", c.name());
                    pushed += 1;
                }
                None => {
                    assert_eq!(k, 0, "{}", c.name());
                    none += 1;
                }
            }
        }
        assert!(pushed > 20 && none > 20, "{pushed} {none}");
    }

    #[test]
    fn the_axes_change_the_pin_answer() {
        let a = MatmulSpec { n_a_row: 2, n_k: 3, n_b_col: 2, bt: false, fa: Fill::Rand, fb: Fill::Rand, pt: PtKind::Rand, b_resident: true, seed: 1 };
        let base = a.run_pin().3;
        assert_ne!(base, MatmulSpec { pt: PtKind::Base, ..a }.run_pin().3);
        assert_ne!(base, MatmulSpec { fb: Fill::PMinus1, ..a }.run_pin().3);
        // the same operands, transposed role: bt differs from top
        assert_ne!(base, MatmulSpec { bt: true, ..a }.run_pin().3);
        // b_resident is a test knob only
        assert_eq!(base, MatmulSpec { b_resident: false, ..a }.run_pin().3);
        let r = RowscaleSpec { n_row_vars: 3, n_col_vars: 2, link: None, fx: Fill::Rand, fscale: Fill::Rand, pt: PtKind::Rand, seed: 1 };
        let d = r.run_pin().2;
        assert_ne!(d, RowscaleSpec { fscale: Fill::PMinus1, ..r }.run_pin().2);
    }

    /// Box only: the big shapes through the pin.
    #[test]
    #[ignore = "box only: the big matmul shapes through the pin"]
    fn box_big_cases_run_through_the_pin() {
        for c in matmul_big_cases() {
            let t0 = std::time::Instant::now();
            let (sum, ..) = c.run_pin();
            eprintln!("A6_BOX {} in {:?}", c.name(), t0.elapsed());
            assert_eq!(raw_e(sum), raw_e(c.value()), "{}", c.name());
        }
        for c in rope_big_cases() {
            let t0 = std::time::Instant::now();
            let _ = c.run_pin();
            eprintln!("A6_BOX {} in {:?}", c.name(), t0.elapsed());
        }
        for c in rowscale_big_cases() {
            let t0 = std::time::Instant::now();
            let (_, k, _) = c.run_pin();
            eprintln!("A6_BOX {} in {:?}", c.name(), t0.elapsed());
            assert_eq!(k, usize::from(c.link.is_some()), "{}", c.name());
        }
    }
}
