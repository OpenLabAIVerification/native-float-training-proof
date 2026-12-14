//! K3: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! Straight-line serial bodies of the degree-2, base and degree-3 rounds, the
//! folds, the stacked round 0, and the engines over a round closure. The device
//! test (`tests/k3.rs`) compares device == model == oracle.

use crate::gpu1to1::core::{B, E};
use ark_ff::Zero;

/// Degree-2 round at X = 0, 1, 2: per pair `(f0 g0, f1 g1, (2 f1 - f0)(2 g1 - g0))`.
pub fn round2(f: &[E], g: &[E]) -> [E; 3] {
    let mut s = [E::zero(); 3];
    let mut k = 0;
    while 2 * k + 1 < f.len() {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        s[0] += f0 * g0;
        s[1] += f1 * g1;
        s[2] += (f1 + f1 - f0) * (g1 + g1 - g0);
        k += 1;
    }
    s
}

/// Base round 0 of `prove`, in B.
pub fn round2_base(f: &[B], g: &[B]) -> [B; 3] {
    let mut s = [B::zero(); 3];
    let mut k = 0;
    while 2 * k + 1 < f.len() {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        s[0] += f0 * g0;
        s[1] += f1 * g1;
        s[2] += (f1 + f1 - f0) * (g1 + g1 - g0);
        k += 1;
    }
    s
}

/// Degree-3 round at X = 0..3: `d = x1 - x0`, `x2 = x1 + d`, `x3 = x2 + d`.
pub fn round3(f: &[E], g: &[E], h: &[E]) -> [E; 4] {
    let mut s = [E::zero(); 4];
    let mut k = 0;
    while 2 * k + 1 < f.len() {
        let a = line4(f[2 * k], f[2 * k + 1]);
        let b = line4(g[2 * k], g[2 * k + 1]);
        let c = line4(h[2 * k], h[2 * k + 1]);
        for x in 0..4 {
            s[x] += a[x] * b[x] * c[x];
        }
        k += 1;
    }
    s
}

/// The line through `(a, b)` at X = 0..3.
pub fn line4(a: E, b: E) -> [E; 4] {
    let d = b - a;
    let x2 = b + d;
    [a, b, x2, x2 + d]
}

/// `x[2k] + r (x[2k+1] - x[2k])`.
pub fn fold(x: &[E], r: E) -> Vec<E> {
    let mut out = Vec::with_capacity(x.len() / 2);
    let mut k = 0;
    while 2 * k + 1 < x.len() {
        out.push(x[2 * k] + r * (x[2 * k + 1] - x[2 * k]));
        k += 1;
    }
    out
}

/// Base to ext fold (round 0 of `prove`).
pub fn fold_base(x: &[B], r: E) -> Vec<E> {
    let mut out = Vec::with_capacity(x.len() / 2);
    let mut k = 0;
    while 2 * k + 1 < x.len() {
        let a = crate::goldilocks::lift(x[2 * k]);
        let b = crate::goldilocks::lift(x[2 * k + 1]);
        out.push(a + r * (b - a));
        k += 1;
    }
    out
}

fn log2_exact(len: usize) -> Option<usize> {
    if len == 0 || !len.is_power_of_two() { None } else { Some(len.trailing_zeros() as usize) }
}

/// Model of `prove_ext`: (sum, round polys, point, f(pt), g(pt)).
pub type Out2 = (E, Vec<[E; 3]>, Vec<E>, E, E);

pub fn prove2(f: &[E], g: &[E], fs: &mut dyn FnMut(&[E; 3]) -> E) -> Option<Out2> {
    if f.len() != g.len() {
        return None;
    }
    let n = log2_exact(f.len())?;
    if n == 0 {
        return Some((f[0] * g[0], Vec::new(), Vec::new(), f[0], g[0]));
    }
    let (mut fc, mut gc) = (f.to_vec(), g.to_vec());
    let (mut rps, mut pt) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let rp = round2(&fc, &gc);
        let r = fs(&rp);
        rps.push(rp);
        pt.push(r);
        fc = fold(&fc, r);
        gc = fold(&gc, r);
    }
    Some((rps[0][0] + rps[0][1], rps, pt, fc[0], gc[0]))
}

/// Model of `prove`: (B sum, round polys, point, f(pt), g(pt)). `n = 0`: `None`
/// (the pin panics there).
pub fn prove2_base(f: &[B], g: &[B], fs: &mut dyn FnMut(&[E; 3]) -> E) -> Option<(B, Out2)> {
    if f.len() != g.len() {
        return None;
    }
    let n = log2_exact(f.len())?;
    if n == 0 {
        return None;
    }
    let b = round2_base(f, g);
    let rp0 = [crate::goldilocks::lift(b[0]), crate::goldilocks::lift(b[1]), crate::goldilocks::lift(b[2])];
    let r0 = fs(&rp0);
    let (mut fc, mut gc) = (fold_base(f, r0), fold_base(g, r0));
    let (mut rps, mut pt) = (vec![rp0], vec![r0]);
    for _ in 1..n {
        let rp = round2(&fc, &gc);
        let r = fs(&rp);
        rps.push(rp);
        pt.push(r);
        fc = fold(&fc, r);
        gc = fold(&gc, r);
    }
    Some((b[0] + b[1], (rps[0][0] + rps[0][1], rps, pt, fc[0], gc[0])))
}

/// Model of `prove3_ext`: (sum, round polys, point, 3 finals).
pub type Out3 = (E, Vec<[E; 4]>, Vec<E>, [E; 3]);

pub fn prove3(f: &[E], g: &[E], h: &[E], fs: &mut dyn FnMut(&[E; 4]) -> E) -> Option<Out3> {
    if f.len() != g.len() || f.len() != h.len() {
        return None;
    }
    let n = log2_exact(f.len())?;
    if n == 0 {
        return Some((E::zero(), Vec::new(), Vec::new(), [f[0], g[0], h[0]]));
    }
    let (mut a, mut b, mut c) = (f.to_vec(), g.to_vec(), h.to_vec());
    let (mut rps, mut pt) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let rp = round3(&a, &b, &c);
        let r = fs(&rp);
        rps.push(rp);
        pt.push(r);
        a = fold(&a, r);
        b = fold(&b, r);
        c = fold(&c, r);
    }
    Some((rps[0][0] + rps[0][1], rps, pt, [a[0], b[0], c[0]]))
}

/// One stacked row: the weight `w` and each slot's `(f, g)`.
pub type Row<const S: usize> = (E, [[E; 2]; S]);

/// Stacked round-0 message (no absorb): sum over pairs of `w(X) sum_j f_j(X) g_j(X)`.
pub fn stacked_msg<const S: usize>(n: usize, live: [bool; S], at: &dyn Fn(usize) -> Row<S>) -> [E; 4] {
    let mut s = [E::zero(); 4];
    for k in 0..n / 2 {
        let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
        let mut fg = [E::zero(); 4];
        for j in 0..S {
            if !live[j] {
                continue;
            }
            let (f, g) = (line4(fa[j][0], fb[j][0]), line4(fa[j][1], fb[j][1]));
            for x in 0..4 {
                fg[x] += f[x] * g[x];
            }
        }
        let w = line4(wa, wb);
        for x in 0..4 {
            s[x] += w[x] * fg[x];
        }
    }
    s
}

/// Stacked round-0 folds: 3 columns (w, f, g), slot-major `j*half + k`; dead slot = 0.
pub fn stacked_fold<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &dyn Fn(usize) -> Row<S>,
    r: E,
) -> [Vec<E>; 3] {
    let half = n / 2;
    let mut out: [Vec<E>; 3] = std::array::from_fn(|_| vec![E::zero(); S * half]);
    let f1 = |a: E, b: E| a + r * (b - a);
    for k in 0..half {
        let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
        for j in 0..S {
            if live[j] {
                out[0][j * half + k] = f1(wa, wb);
                out[1][j * half + k] = f1(fa[j][0], fb[j][0]);
                out[2][j * half + k] = f1(fa[j][1], fb[j][1]);
            }
        }
    }
    out
}

/// The materialised stacked columns (length `S n`, slot-major; dead slot = 0).
pub fn stacked_cols<const S: usize>(n: usize, live: [bool; S], at: &dyn Fn(usize) -> Row<S>) -> [Vec<E>; 3] {
    let mut out: [Vec<E>; 3] = std::array::from_fn(|_| vec![E::zero(); S * n]);
    for i in 0..n {
        let (w, fg) = at(i);
        for j in 0..S {
            if live[j] {
                out[0][j * n + i] = w;
                out[1][j * n + i] = fg[j][0];
                out[2][j * n + i] = fg[j][1];
            }
        }
    }
    out
}

/// Model of `prove3_ext_stacked`: round 0 from the stacked source, then `prove3`'s
/// rounds on the folds; `n < 2` materialises.
pub fn prove3_stacked<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &dyn Fn(usize) -> Row<S>,
    fs: &mut dyn FnMut(&[E; 4]) -> E,
) -> Option<Out3> {
    if n < 2 {
        let c = stacked_cols(n, live, at);
        return prove3(&c[0], &c[1], &c[2], fs);
    }
    let rp0 = stacked_msg(n, live, at);
    let r0 = fs(&rp0);
    let [mut a, mut b, mut c] = stacked_fold(n, live, at, r0);
    let (mut rps, mut pt) = (vec![rp0], vec![r0]);
    while a.len() > 1 {
        let rp = round3(&a, &b, &c);
        let r = fs(&rp);
        rps.push(rp);
        pt.push(r);
        a = fold(&a, r);
        b = fold(&b, r);
        c = fold(&c, r);
    }
    Some((rp0[0] + rp0[1], rps, pt, [a[0], b[0], c[0]]))
}

/// Deterministic test values (splitmix64), shared by the laptop and device
/// test.
pub mod vals {
    use super::{B, E};
    use ark_ff::{One, Zero};

    pub const P: u64 = 0xFFFF_FFFF_0000_0001;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn b(&mut self) -> B {
            B::from(self.next() % P)
        }
        /// Coordinates drawn in order 0, 1, ...
        pub fn e(&mut self) -> E {
            crate::goldilocks::ext_from_coords(std::array::from_fn(|_| self.b()))
        }
    }

    /// Value classes.
    #[derive(Clone, Copy, Debug)]
    pub enum Vals {
        Zero,
        PMinus1,
        C1Zero,
        C0Zero,
        Random,
        OneAt0,
        OneAtLast,
        AllOne,
    }

    pub const ALL: [Vals; 8] =
        [Vals::Zero, Vals::PMinus1, Vals::C1Zero, Vals::C0Zero, Vals::Random, Vals::OneAt0, Vals::OneAtLast, Vals::AllOne];

    pub fn ext(v: Vals, len: usize, seed: u64) -> Vec<E> {
        let mut r = Rng(seed);
        let pm1 = B::from(P - 1);
        (0..len)
            .map(|i| match v {
                Vals::Zero => E::zero(),
                Vals::PMinus1 => crate::goldilocks::ext_from_coords([pm1; crate::goldilocks::EXT_DEGREE]),
                Vals::C1Zero => crate::goldilocks::lift(r.b()),
                Vals::C0Zero => {
                    crate::goldilocks::ext_from_coords(std::array::from_fn(|i| if i == 0 { B::zero() } else { r.b() }))
                }
                Vals::Random => r.e(),
                Vals::OneAt0 => if i == 0 { r.e() } else { E::zero() },
                Vals::OneAtLast => if i + 1 == len { r.e() } else { E::zero() },
                Vals::AllOne => E::one(),
            })
            .collect()
    }

    pub fn base(v: Vals, len: usize, seed: u64) -> Vec<B> {
        let mut r = Rng(seed);
        (0..len)
            .map(|i| match v {
                Vals::Zero | Vals::C0Zero => B::zero(),
                Vals::PMinus1 => B::from(P - 1),
                Vals::C1Zero | Vals::Random => r.b(),
                Vals::OneAt0 => if i == 0 { r.b() } else { B::zero() },
                Vals::OneAtLast => if i + 1 == len { r.b() } else { B::zero() },
                Vals::AllOne => B::one(),
            })
            .collect()
    }

    /// A transcript with a non-empty prior state.
    pub fn transcript(seed: u64) -> crate::transcript::Transcript {
        let mut t = crate::transcript::Transcript::new(b"k3-gk");
        t.absorb_bytes(&seed.to_le_bytes());
        t
    }
}

#[cfg(test)]
mod tests {
    use super::vals::{self, Vals};
    use super::*;
    use crate::sumcheck_ext as sc;

    const NS: [usize; 9] = [0, 1, 2, 3, 10, 11, 12, 13, 16];

    fn fs2(t: &mut crate::transcript::Transcript) -> impl FnMut(&[E; 3]) -> E + '_ {
        move |m| {
            zkml_reduction::sumcheck_form_b::absorb_round3(t, m);
            crate::goldilocks::challenge_goldilocks2(t)
        }
    }
    fn fs3(t: &mut crate::transcript::Transcript) -> impl FnMut(&[E; 4]) -> E + '_ {
        move |m| {
            zkml_reduction::sumcheck_form_b::absorb_round4(t, m);
            crate::goldilocks::challenge_goldilocks2(t)
        }
    }

    #[test]
    fn k3_model_prove2_eq_prove_ext() {
        let mut cases = 0;
        for &n in &NS {
            for (vi, &v) in vals::ALL.iter().enumerate() {
                let f = vals::ext(v, 1 << n, 11 + vi as u64);
                let g = vals::ext(vals::ALL[(vi + 3) % 8], 1 << n, 97 + n as u64);
                let mut t0 = vals::transcript(n as u64);
                let o = sc::prove_ext(&f, &g, &mut t0);
                let mut t1 = vals::transcript(n as u64);
                let m = prove2(&f, &g, &mut fs2(&mut t1)).expect("shape");
                assert_eq!(o.0, m.0, "sum n={n} {v:?}");
                assert_eq!(o.1.round_polys, m.1, "proof n={n} {v:?}");
                assert_eq!(o.2, m.2, "point n={n} {v:?}");
                assert_eq!((o.3, o.4), (m.3, m.4), "finals n={n} {v:?}");
                assert_eq!(t0.digest(), t1.digest(), "digest n={n} {v:?}");
                cases += 1;
            }
        }
        eprintln!("[K3-GK-MODEL] prove2 cases={cases}");
    }

    #[test]
    fn k3_model_prove2_base_eq_prove() {
        let mut cases = 0;
        for &n in NS.iter().filter(|&&n| n > 0) {
            for (vi, &v) in vals::ALL.iter().enumerate() {
                let f = vals::base(v, 1 << n, 5 + vi as u64);
                let g = vals::base(vals::ALL[(vi + 5) % 8], 1 << n, 41 + n as u64);
                let mut t0 = vals::transcript(100 + n as u64);
                let o = sc::prove(&f, &g, &mut t0);
                let mut t1 = vals::transcript(100 + n as u64);
                let (bs, m) = prove2_base(&f, &g, &mut fs2(&mut t1)).expect("shape");
                assert_eq!(o.0, bs, "sum n={n} {v:?}");
                assert_eq!(o.1.round_polys, m.1, "proof n={n} {v:?}");
                assert_eq!(o.2, m.2, "point n={n} {v:?}");
                assert_eq!((o.3, o.4), (m.3, m.4), "finals n={n} {v:?}");
                assert_eq!(t0.digest(), t1.digest(), "digest n={n} {v:?}");
                cases += 1;
            }
        }
        assert!(prove2_base(&[B::zero()], &[B::zero()], &mut |_| E::zero()).is_none());
        eprintln!("[K3-GK-MODEL] prove2_base cases={cases}");
    }

    #[test]
    fn k3_model_prove3_eq_prove3_ext() {
        let mut cases = 0;
        for &n in &NS {
            for (vi, &v) in vals::ALL.iter().enumerate() {
                let f = vals::ext(v, 1 << n, 7 + vi as u64);
                let g = vals::ext(vals::ALL[(vi + 1) % 8], 1 << n, 13 + n as u64);
                let h = if vi % 2 == 0 { f.clone() } else { vals::ext(Vals::AllOne, 1 << n, 0) };
                let mut t0 = vals::transcript(200 + n as u64);
                let o = sc::prove3_ext(&f, &g, &h, &mut t0);
                let mut t1 = vals::transcript(200 + n as u64);
                let m = prove3(&f, &g, &h, &mut fs3(&mut t1)).expect("shape");
                assert_eq!(o.0, m.0, "sum n={n} {v:?}");
                assert_eq!(o.1.round_polys, m.1, "proof n={n} {v:?}");
                assert_eq!(o.2, m.2, "point n={n} {v:?}");
                assert_eq!([o.3, o.4, o.5], m.3, "finals n={n} {v:?}");
                assert_eq!(t0.digest(), t1.digest(), "digest n={n} {v:?}");
                cases += 1;
            }
        }
        eprintln!("[K3-GK-MODEL] prove3 cases={cases}");
    }

    fn stacked_case<const S: usize>(n: usize, live: [bool; S], seed: u64) {
        let mut r = vals::Rng(seed);
        let rows: Vec<Row<S>> =
            (0..n.max(1)).map(|_| (r.e(), std::array::from_fn(|_| [r.e(), r.e()]))).collect();
        let at = |i: usize| rows[i];
        let mut t0 = vals::transcript(seed);
        let o = sc::prove3_ext_stacked(n, live, &at, &mut t0);
        let mut t1 = vals::transcript(seed);
        let m = prove3_stacked(n, live, &at, &mut fs3(&mut t1)).expect("shape");
        assert_eq!(o.0, m.0, "sum S={S} n={n} live={live:?}");
        assert_eq!(o.1.round_polys, m.1, "proof S={S} n={n}");
        assert_eq!(o.2, m.2, "point S={S} n={n}");
        assert_eq!([o.3, o.4, o.5], m.3, "finals S={S} n={n}");
        assert_eq!(t0.digest(), t1.digest(), "digest S={S} n={n}");
    }

    fn masks<const S: usize>() -> Vec<[bool; S]> {
        vec![
            [true; S],
            [false; S],
            std::array::from_fn(|j| j % 2 == 0),
            std::array::from_fn(|j| j + 1 == S),
        ]
    }

    #[test]
    fn k3_model_stacked_eq_prove3_ext_stacked() {
        let mut cases = 0;
        for n in [1usize, 2, 4, 1 << 10] {
            for m in masks::<1>() {
                stacked_case::<1>(n, m, 1 + n as u64);
                cases += 1;
            }
            for m in masks::<2>() {
                stacked_case::<2>(n, m, 2 + n as u64);
                cases += 1;
            }
            for m in masks::<4>() {
                stacked_case::<4>(n, m, 4 + n as u64);
                cases += 1;
            }
            for m in masks::<8>() {
                stacked_case::<8>(n, m, 8 + n as u64);
                cases += 1;
            }
        }
        eprintln!("[K3-GK-MODEL] stacked cases={cases}");
    }

    #[test]
    fn k3_model_folds_eq_pin_folds() {
        for n in [1usize, 2, 5, 13] {
            let x = vals::ext(Vals::Random, 1 << n, n as u64);
            let xb = vals::base(Vals::Random, 1 << n, 3 + n as u64);
            let r = vals::Rng(77).e();
            assert_eq!(fold(&x, r), sc::fold_ext(&x, r), "fold n={n}");
            assert_eq!(fold_base(&xb, r), sc::fold_base_by_ext(&xb, r), "fold_base n={n}");
        }
    }
}
