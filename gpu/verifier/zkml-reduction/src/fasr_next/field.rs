//! Challenge-field abstraction and the small MLE helpers the verifier needs.
//!
//! The witness is base Goldilocks; challenges live in an extension `C` (spec
//! v1.2.1 section 3.1). Every helper that takes two slices checks their
//! lengths and returns `None` on a mismatch (no truncating `zip`).

use super::fs::FsChain;
use super::fs::Tag;
use crate::goldilocks::{Goldilocks, Goldilocks2, Goldilocks3};
use ark_ff::{Field, PrimeField};

/// The base field.
pub type B = Goldilocks;

/// Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// Raw Montgomery limbs of a slice of extension elements, one vector per coordinate.
pub struct LoSoa {
    pub l: [Vec<u64>; 3],
}

/// An extension of Goldilocks used for Fiat-Shamir challenges.
pub trait ChallengeField: Field + Copy + Send + Sync + core::fmt::Debug + 'static {
    /// Extension degree over Goldilocks (2 or 3).
    const DEGREE: usize;
    /// `0x474C_0000 | (k << 8) | 7`.
    const FIELD_ID: u32;
    fn from_base(b: B) -> Self;
    /// Build from exactly `DEGREE` base coordinates.
    fn from_coords(c: &[B]) -> Option<Self>;
    /// The `DEGREE` base coordinates, coordinate 0 first.
    fn coords(&self) -> Vec<B>;
    fn mul_base(self, b: B) -> Self {
        self * Self::from_base(b)
    }
    /// `self * o`. GF(p^3) overrides it with the lazy-reduction product, equal bit for bit
    /// (`goldilocks::mul3_lazy`, tested against the arkworks Karatsuba product).
    #[inline(always)]
    fn mul_fast(self, o: Self) -> Self {
        self * o
    }
    /// The raw limbs of `lo` by coordinate, for [`Self::dot_soa`]; `None`: no fast path.
    fn soa(_lo: &[Self]) -> Option<LoSoa> {
        None
    }
    /// `sum lo[i] * y[i]` for `y[i] < 2^Y_BITS`, from `soa(lo)`.
    fn dot_soa(_s: &LoSoa, _y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        None
    }
    /// `sum lo[i] * row[i]` (equal lengths).
    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        lo.iter().zip(row).fold(Self::zero(), |a, (&e, &t)| a + e.mul_base(t))
    }
    /// `DEGREE * 8` canonical LE bytes.
    fn write_le(&self, out: &mut [u8]) {
        for (i, c) in self.coords().into_iter().enumerate() {
            out[8 * i..8 * i + 8].copy_from_slice(&canon(c).to_le_bytes());
        }
    }
    /// `None` on a limb `>= p` or a bad length.
    fn read_le(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 8 * Self::DEGREE {
            return None;
        }
        let mut c = Vec::with_capacity(Self::DEGREE);
        for ch in bytes.chunks_exact(8) {
            let v = u64::from_le_bytes(ch.try_into().ok()?);
            if v >= P {
                return None;
            }
            c.push(B::from(v));
        }
        Self::from_coords(&c)
    }
    /// One squeeze with `DEGREE` coordinates (spec 2.2).
    fn challenge<F: FsChain>(ch: &mut F, tag: Tag) -> Self {
        Self::from_coords(&ch.squeeze_coords(tag, Self::DEGREE as u32)).expect("DEGREE coordinates")
    }
    /// `X^i`, the basis element of coordinate `i`.
    fn basis(i: usize) -> Self {
        let mut c = vec![B::from(0u64); Self::DEGREE];
        c[i] = B::from(1u64);
        Self::from_coords(&c).expect("DEGREE coordinates")
    }
}

impl ChallengeField for Goldilocks2 {
    const DEGREE: usize = 2;
    const FIELD_ID: u32 = 0x474C_0207;
    fn from_base(b: B) -> Self {
        Goldilocks2::new(b, B::from(0u64))
    }
    fn from_coords(c: &[B]) -> Option<Self> {
        match c {
            [c0, c1] => Some(Goldilocks2::new(*c0, *c1)),
            _ => None,
        }
    }
    fn coords(&self) -> Vec<B> {
        vec![self.c0, self.c1]
    }
    fn mul_base(self, b: B) -> Self {
        self.mul_by_base_prime_field(&b)
    }
    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        crate::goldilocks::dot2_base(lo, row)
    }
    fn soa(lo: &[Self]) -> Option<LoSoa> {
        let col = |f: fn(&Self) -> u64| lo.iter().map(f).collect::<Vec<u64>>();
        Some(LoSoa { l: [col(|x| x.c0.0 .0[0]), col(|x| x.c1.0 .0[0]), Vec::new()] })
    }
    fn dot_soa(s: &LoSoa, y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        Some(crate::goldilocks::dot2_soa(&s.l[0], &s.l[1], y))
    }
}

impl ChallengeField for Goldilocks3 {
    const DEGREE: usize = 3;
    const FIELD_ID: u32 = 0x474C_0307;
    fn from_base(b: B) -> Self {
        Goldilocks3::new(b, B::from(0u64), B::from(0u64))
    }
    fn from_coords(c: &[B]) -> Option<Self> {
        match c {
            [c0, c1, c2] => Some(Goldilocks3::new(*c0, *c1, *c2)),
            _ => None,
        }
    }
    fn coords(&self) -> Vec<B> {
        vec![self.c0, self.c1, self.c2]
    }
    fn mul_base(self, b: B) -> Self {
        self.mul_by_base_prime_field(&b)
    }
    #[inline(always)]
    fn mul_fast(self, o: Self) -> Self {
        crate::goldilocks::mul3_lazy(&self, &o)
    }
    fn dot_base(lo: &[Self], row: &[B]) -> Self {
        crate::goldilocks::dot3_base(lo, row)
    }
    fn soa(lo: &[Self]) -> Option<LoSoa> {
        let col = |f: fn(&Self) -> u64| lo.iter().map(f).collect::<Vec<u64>>();
        Some(LoSoa { l: [col(|x| x.c0.0 .0[0]), col(|x| x.c1.0 .0[0]), col(|x| x.c2.0 .0[0])] })
    }
    fn dot_soa(s: &LoSoa, y: crate::simd_dot::Checked<'_>) -> Option<Self> {
        Some(crate::goldilocks::dot3_soa(&s.l[0], &s.l[1], &s.l[2], y))
    }
}

/// GF(p^3) = Goldilocks[X]/(X^3 - 7) for the generic tests (spec 3.1): the
/// production type `goldilocks::Goldilocks3` under its test-side names.
#[cfg(any(test, feature = "test-support"))]
pub mod gl3 {
    pub use crate::goldilocks::{Goldilocks3 as Gl3, Goldilocks3Config as Gl3Config};
}

/// Canonical `u64` of a base element.
pub fn canon(b: B) -> u64 {
    b.into_bigint().as_ref()[0]
}

/// A signed integer as a base element (the centred map). Callers bound
/// `|v| < 2^63`.
pub fn embed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u128)
    } else {
        -B::from(v.unsigned_abs())
    }
}

/// A signed integer as a challenge-field element.
pub fn embed<C: ChallengeField>(v: i128) -> C {
    C::from_base(embed_i128(v))
}

/// The centred lift of a base element: the `v` with `|v| < p/2` and
/// `v = b mod p`.
pub fn lift_centred(b: B) -> i128 {
    let u = canon(b) as i128;
    if u > (P as i128) / 2 {
        u - P as i128
    } else {
        u
    }
}

/// `eq(a, b)`; `None` if the lengths differ.
pub fn eq_eval<C: ChallengeField>(a: &[C], b: &[C]) -> Option<C> {
    if a.len() != b.len() {
        return None;
    }
    let one = C::one();
    Some(
        a.iter()
            .zip(b)
            .fold(one, |acc, (&x, &y)| acc.mul_fast(x.mul_fast(y) + (one - x).mul_fast(one - y))),
    )
}

/// MLE of the identity table `j -> j` over `z.len()` variables (little-endian).
pub fn id_mle<C: ChallengeField>(z: &[C]) -> C {
    let mut acc = C::zero();
    let mut w = C::one();
    let two = C::from_base(B::from(2u64));
    for &zk in z {
        acc += w * zk;
        w *= two;
    }
    acc
}

/// `eq(z, .)` over the cube, `z[0]` the LSB.
fn eq_table<C: ChallengeField>(z: &[C]) -> Vec<C> {
    let mut v = vec![C::one(); 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = C::one() - zi;
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = e.mul_fast(zi);
            v[i] = e.mul_fast(om);
        }
        len <<= 1;
    }
    v
}

/// Canonical words of public tables, keyed by the table's `Arc` data pointer.
/// The registry holds the `Arc`, so a registered address is never reused.
static CANON: std::sync::Mutex<Vec<(std::sync::Arc<[B]>, crate::simd_dot::SmallWords)>> =
    std::sync::Mutex::new(Vec::new());

/// Register `table` for the small-word fast path. The canonical words are
/// derived from the table here, so they equal it by construction. Ignored if
/// a word is not below `2^Y_BITS`.
pub fn register_small(table: &std::sync::Arc<[B]>) {
    if CANON.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(t, _)| std::sync::Arc::ptr_eq(t, table)) {
        return;
    }
    let words: std::sync::Arc<[u32]> =
        table.iter().map(|&b| u32::try_from(canon(b)).unwrap_or(u32::MAX)).collect();
    register_small_words(table, words);
}

/// [`register_small`] with the words given: `words[i]` must be `canon(table[i])` (clamped to `u32::MAX`), the form
/// the caller derives from the same source as `table`. Crate-private: it trusts the caller's words, so the production
/// callers are pinned by `tcb_scan` (`register_small_words_has_two_production_callers`). Ignored if a word is not below `2^Y_BITS`
/// (`SmallWords::new` checks every word) or if `table.len() != words.len()`.
pub(crate) fn register_small_words(table: &std::sync::Arc<[B]>, words: std::sync::Arc<[u32]>) {
    let mut g = CANON.lock().unwrap_or_else(|e| e.into_inner());
    if g.iter().any(|(t, _)| std::sync::Arc::ptr_eq(t, table)) || words.len() != table.len() {
        return;
    }
    if let Some(w) = crate::simd_dot::SmallWords::new(words) {
        g.push((table.clone(), w));
    }
}

fn canon_of(table: &[B]) -> Option<crate::simd_dot::SmallWords> {
    let g = CANON.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().find(|(t, _)| t.as_ptr() == table.as_ptr() && t.len() == table.len()).map(|(_, c)| c.clone())
}

/// MLE of a public base table at `z` (little-endian: `z[0]` is the LSB).
/// `None` unless `table.len() == 2^z.len()`.
///
/// `sum_t T[t] eq(z, t)` with `eq` split into a low and a high factor: one
/// extension-by-base product per entry, no `2^(n-1)` intermediate vector.
/// A table registered with small canonical words uses exact u128 sums.
pub fn table_mle<C: ChallengeField>(table: &[B], z: &[C]) -> Option<C> {
    if z.len() >= usize::BITS as usize || table.len() != 1usize << z.len() {
        return None;
    }
    use rayon::prelude::*;
    const PAR: usize = 1 << 12;
    if z.is_empty() {
        return table.first().map(|&b| C::from_base(b));
    }
    let m = z.len() / 2;
    let (lo, hi) = (eq_table::<C>(&z[..m]), eq_table::<C>(&z[m..]));
    // registered small canonical words: exact u128 sums (AVX2 when available)
    let fast = canon_of(table).and_then(|c| C::soa(&lo).map(|s| (c, s)));
    let row = |(h, r): (usize, &[B])| -> C {
        if let Some((c, s)) = &fast {
            if let Some(d) = C::dot_soa(s, c.all().slice(h << m..(h + 1) << m)) {
                return hi[h].mul_fast(d);
            }
        }
        hi[h].mul_fast(C::dot_base(&lo, r))
    };
    // The rows add by field addition (exact, commutative): the pooled sum equals the plain one.
    Some(if table.len() >= PAR {
        table.par_chunks_exact(1usize << m).enumerate().map(row).reduce(C::zero, |a, b| a + b)
    } else {
        table.chunks_exact(1usize << m).enumerate().map(row).fold(C::zero(), |a, b| a + b)
    })
}

/// `2^-k` as a base element for `k <= 128` (a table made once: `2^-(k+1) = 2^-k * 2^-1`); `None` above.
pub(crate) fn inv_pow2_base(k: u64) -> Option<B> {
    static T: std::sync::OnceLock<Vec<B>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let half = B::from(2u64).inverse().expect("2 is invertible");
        let mut v = vec![B::from(1u64)];
        for _ in 0..128 {
            let l = *v.last().expect("non-empty");
            v.push(l * half);
        }
        v
    });
    usize::try_from(k).ok().and_then(|k| t.get(k)).copied()
}

/// `1 / prod_{j != i} (i - j)` as base elements, for `d <= 32` points.
pub(crate) fn lagrange_inv(d: usize) -> &'static [B] {
    static T: std::sync::OnceLock<Vec<Vec<B>>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        (0..=32usize)
            .map(|d| {
                (0..d)
                    .map(|i| {
                        let den: i128 = (0..d).filter(|&j| j != i).map(|j| i as i128 - j as i128).product();
                        embed_i128(den).inverse().expect("a Lagrange denominator below 2^113 is nonzero mod p")
                    })
                    .collect()
            })
            .collect()
    });
    &t[d]
}

/// The degree-`evals.len() - 1` polynomial through `(i, evals[i])`, at `r`.
/// `None` for an empty input (never a panic).
pub fn interp_at<C: ChallengeField>(evals: &[C], r: C) -> Option<C> {
    let d = evals.len();
    if d == 0 || d > 32 {
        return None;
    }
    let inv = lagrange_inv(d);
    // `r - j` once per node (d <= 32), not once per (i, j).
    let mut rj = [C::zero(); 32];
    for (j, x) in rj.iter_mut().enumerate().take(d) {
        *x = r - embed::<C>(j as i128);
    }
    let mut out = C::zero();
    for (i, &yi) in evals.iter().enumerate() {
        let mut num = C::one();
        for (j, &x) in rj.iter().enumerate().take(d) {
            if j != i {
                num = num.mul_fast(x);
            }
        }
        out += yi.mul_fast(num).mul_base(inv[i]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    type E = Goldilocks2;

    #[test]
    fn inv_pow2_base_table_and_pow2_equal_the_inverse_form() {
        for k in 0..=128u64 {
            let t = B::from(2u64).pow([k]);
            assert_eq!(inv_pow2_base(k), t.inverse(), "k={k}");
        }
        assert!(inv_pow2_base(129).is_none() && inv_pow2_base(u64::MAX).is_none());
        fn pow2_old<C: ChallengeField>(e: i64) -> C {
            let t = C::from(2u64).pow([e.unsigned_abs()]);
            if e >= 0 { t } else { t.inverse().expect("2^k != 0") }
        }
        for e in -300i64..=300 {
            assert_eq!(super::super::requant::pow2::<Goldilocks3>(e), pow2_old::<Goldilocks3>(e), "e={e}");
            assert_eq!(super::super::requant::pow2::<Goldilocks2>(e), pow2_old::<Goldilocks2>(e), "e={e}");
        }
        for n in 0..=140usize {
            let want = pow2_old::<Goldilocks3>(n as i64).inverse();
            assert_eq!(super::super::b1::c_of::<Goldilocks3>(n), want, "n={n}");
        }
    }

    #[test]
    fn mul_fast_equals_the_plain_product() {
        use ark_ff::UniformRand;
        use ark_std::rand::SeedableRng;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C45);
        for _ in 0..100_000 {
            let (a, b) = (Goldilocks3::rand(&mut rng), Goldilocks3::rand(&mut rng));
            assert_eq!(a.mul_fast(b), a * b);
            let (a, b) = (Goldilocks2::rand(&mut rng), Goldilocks2::rand(&mut rng));
            assert_eq!(a.mul_fast(b), a * b);
        }
    }

    fn interp_old<C: ChallengeField>(evals: &[C], r: C) -> Option<C> {
        let d = evals.len();
        let mut out = C::zero();
        for (i, &yi) in evals.iter().enumerate() {
            let mut num = C::one();
            let mut den: i128 = 1;
            for j in 0..d {
                if j != i {
                    num *= r - embed::<C>(j as i128);
                    den *= i as i128 - j as i128;
                }
            }
            out += yi * num * embed::<C>(den).inverse()?;
        }
        Some(out)
    }

    #[test]
    fn interp_at_equals_the_inversion_per_point_form() {
        let mut seed = 99u64;
        for d in 1..=32usize {
            for _ in 0..4 {
                let ev: Vec<Goldilocks3> = (0..d).map(|_| rand_c(&mut seed)).collect();
                let ev2: Vec<E> = (0..d).map(|_| rand_c(&mut seed)).collect();
                let r3 = rand_c::<Goldilocks3>(&mut seed);
                let r2 = rand_c::<E>(&mut seed);
                assert_eq!(interp_at(&ev, r3), interp_old(&ev, r3), "gf3 d {d}");
                assert_eq!(interp_at(&ev2, r2), interp_old(&ev2, r2), "gf2 d {d}");
            }
            // the points themselves: interpolation returns the values
            let ev: Vec<Goldilocks3> = (0..d).map(|_| rand_c(&mut seed)).collect();
            for (i, y) in ev.iter().enumerate() {
                assert_eq!(interp_at(&ev, embed::<Goldilocks3>(i as i128)), Some(*y));
            }
        }
        assert!(interp_at::<Goldilocks3>(&[], <Goldilocks3 as ark_ff::Zero>::zero()).is_none());
        assert!(interp_at(&vec![<Goldilocks3 as ark_ff::Zero>::zero(); 33], <Goldilocks3 as ark_ff::Zero>::zero()).is_none());
    }

    fn e(c0: u64, c1: u64) -> E {
        E::new(B::from(c0), B::from(c1))
    }

    #[test]
    fn the_length_checked_helpers_refuse_mismatched_inputs() {
        assert!(eq_eval::<E>(&[e(1, 0)], &[]).is_none());
        assert!(table_mle::<E>(&[B::from(1u64); 3], &[e(5, 1), e(7, 2)]).is_none());
        assert!(interp_at::<E>(&[], e(3, 0)).is_none());
    }

    fn table_mle_fold<C: ChallengeField>(table: &[B], z: &[C]) -> C {
        let mut cur: Vec<C> = table.iter().map(|&b| C::from_base(b)).collect();
        for &r in z {
            cur = cur.chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
        }
        cur[0]
    }

    #[test]
    fn table_mle_equals_the_fold_form_at_random_points() {
        let mut st = 0x2545f4914f6cdd1du64;
        let mut nx = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st >> 1
        };
        for n in 0..=14usize {
            let t: Vec<B> = (0..1usize << n).map(|_| B::from(nx())).collect();
            let z: Vec<E> = (0..n).map(|_| e(nx(), nx())).collect();
            assert_eq!(table_mle(&t, &z), Some(table_mle_fold(&t, &z)), "k2 n = {n}");
            use super::gl3::Gl3;
            let z3: Vec<Gl3> = (0..n).map(|_| Gl3::new(B::from(nx()), B::from(nx()), B::from(nx()))).collect();
            assert_eq!(table_mle(&t, &z3), Some(table_mle_fold(&t, &z3)), "k3 n = {n}");
        }
    }

    #[test]
    fn interpolation_and_table_mles_agree_on_the_boolean_cube() {
        let t: Vec<B> = (0..8u64).map(|v| B::from(v * v + 3)).collect();
        for i in 0..8usize {
            let z: Vec<E> = (0..3)
                .map(|k| E::from_base(B::from(((i >> k) & 1) as u64)))
                .collect();
            assert_eq!(table_mle(&t, &z), Some(E::from_base(t[i])));
            assert_eq!(id_mle(&z), E::from_base(B::from(i as u64)));
        }
        let f = |x: E| x * x * e(3, 1) + x * e(2, 0) + e(9, 4);
        let ev: Vec<E> = (0..3u64).map(|x| f(E::from_base(B::from(x)))).collect();
        let r = e(11, 5);
        assert_eq!(interp_at(&ev, r), Some(f(r)));
    }

    #[test]
    fn the_wire_form_is_canonical_and_refuses_a_limb_at_p() {
        let x = e(5, P - 1);
        let mut b = [0u8; 16];
        x.write_le(&mut b);
        assert_eq!(E::read_le(&b), Some(x));
        b[8..16].copy_from_slice(&P.to_le_bytes());
        assert_eq!(E::read_le(&b), None, "limb = p");
        assert_eq!(E::read_le(&b[..15]), None, "short");
        assert_eq!(E::FIELD_ID, 0x474C0207);
        assert_eq!(E::basis(1), e(0, 1));
        assert_eq!(lift_centred(B::from(P - 1)), -1);
    }

    #[test]
    fn the_test_cubic_field_re_derives_its_constants() {
        use super::gl3::{Gl3, Gl3Config};
        use ark_ff::Fp3Config;
        let seven = B::from(7u64);
        let omega = seven.pow([(P - 1) / 3]);
        assert_ne!(omega, B::from(1u64), "7 is not a cube mod p");
        assert_eq!(Gl3Config::FROBENIUS_COEFF_FP3_C1[1], omega);
        assert_eq!(Gl3Config::FROBENIUS_COEFF_FP3_C1[2], omega * omega);
        assert_eq!(Gl3Config::FROBENIUS_COEFF_FP3_C2[1], omega * omega);
        let x = Gl3::basis(1);
        assert_eq!(x * x * x, Gl3::from_base(seven), "X^3 = 7");
        let a = Gl3::from_coords(&[B::from(3u64), B::from(5u64), B::from(11u64)]).unwrap();
        assert_eq!(a * a.inverse().unwrap(), Gl3::from_base(B::from(1u64)));
        assert_eq!(Gl3::FIELD_ID, 0x474C0307);
    }

    fn xs(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn naive_dot<C: ChallengeField>(lo: &[C], row: &[B]) -> C {
        lo.iter().zip(row).fold(C::zero(), |a, (&e, &t)| a + e * C::from_base(t))
    }

    fn dot_kat<C: ChallengeField>(lo: &[C], row: &[B]) {
        assert_eq!(C::dot_base(lo, row), naive_dot(lo, row), "len {}", row.len());
    }

    fn rand_c<C: ChallengeField>(seed: &mut u64) -> C {
        let c: Vec<B> = (0..C::DEGREE).map(|_| B::from(xs(seed))).collect();
        C::from_coords(&c).unwrap()
    }

    fn dot_kats<C: ChallengeField>() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let pm1 = B::from(P - 1);
        // lengths: 0, 1, not a power of 2, and past the 2^20 chunk size
        for n in [0usize, 1, 3, 4097, (1 << 20) + 5, (1 << 21) + 3] {
            let rnd_lo: Vec<C> = (0..n).map(|_| rand_c::<C>(&mut seed)).collect();
            let rnd_t: Vec<B> = (0..n).map(|_| B::from(xs(&mut seed))).collect();
            dot_kat(&rnd_lo, &rnd_t);
            let max_c = C::from_coords(&vec![pm1; C::DEGREE]).unwrap();
            dot_kat(&vec![max_c; n], &vec![pm1; n]);
            dot_kat(&vec![C::zero(); n], &rnd_t);
            dot_kat(&rnd_lo, &vec![B::from(0u64); n]);
        }
    }

    #[test]
    fn dot_base_equals_the_naive_fold_gf3() {
        dot_kats::<Goldilocks3>();
    }

    #[test]
    fn dot_base_equals_the_naive_fold_gf2() {
        dot_kats::<E>();
    }

    #[test]
    fn table_mle_equals_the_fold_form_at_all_max_and_zero_inputs() {
        let mut seed = 77u64;
        for n in [1usize, 2, 5, 13] {
            let pm1 = B::from(P - 1);
            let z: Vec<Goldilocks3> = (0..n).map(|_| rand_c(&mut seed)).collect();
            let zmax: Vec<Goldilocks3> =
                (0..n).map(|_| Goldilocks3::from_coords(&[pm1; 3]).unwrap()).collect();
            let rnd: Vec<B> = (0..1usize << n).map(|_| B::from(xs(&mut seed))).collect();
            for (t, zz) in [
                (&rnd, &z),
                (&vec![pm1; 1 << n], &zmax),
                (&vec![B::from(0u64); 1 << n], &z),
                (&rnd, &zmax),
            ] {
                assert_eq!(table_mle(t, zz).unwrap(), table_mle_fold(t, zz), "n {n}");
            }
        }
    }

    #[test]
    fn a_registered_table_gives_the_same_mle() {
        let mut seed = 4242u64;
        for n in [1usize, 4, 9, 14] {
            let canon: Vec<u64> = (0..1usize << n).map(|_| xs(&mut seed) >> 40).collect(); // < 2^24
            let tb: std::sync::Arc<[B]> = canon.iter().map(|&v| B::from(v)).collect();
            let z: Vec<Goldilocks3> = (0..n).map(|_| rand_c(&mut seed)).collect();
            let before = table_mle(&tb, &z).unwrap();
            register_small(&tb);
            assert!(canon_of(&tb).is_some(), "registered n {n}");
            assert_eq!(table_mle(&tb, &z).unwrap(), before, "n {n}");
            assert_eq!(table_mle(&tb, &z).unwrap(), table_mle_fold(&tb, &z), "fold n {n}");
            // a copy at another address is not registered
            let cp: Vec<B> = tb.to_vec();
            assert!(canon_of(&cp).is_none());
            assert_eq!(table_mle(&cp, &z).unwrap(), before);
            // a table with a word >= 2^Y_BITS is not registered
            let mut big: Vec<u64> = canon.clone();
            big[0] = 1 << crate::simd_dot::Y_BITS;
            let tb2: std::sync::Arc<[B]> = big.iter().map(|&v| B::from(v)).collect();
            register_small(&tb2);
            assert!(canon_of(&tb2).is_none(), "2^Y_BITS");
            // a word that would wrap into range as a u32 is not registered
            let mut wrap = canon.clone();
            wrap[0] = (1u64 << 32) + 5;
            let tb3: std::sync::Arc<[B]> = wrap.iter().map(|&v| B::from(v)).collect();
            register_small(&tb3);
            assert!(canon_of(&tb3).is_none(), "2^32 + 5");
            assert!(canon_of(&tb2).is_none());
        }
    }

    #[test]
    fn register_small_words_equals_register_small() {
        let mut seed = 99u64;
        for n in [1usize, 5, 12] {
            let canon: Vec<u64> = (0..1usize << n).map(|_| xs(&mut seed) >> 40).collect();
            let mk = || -> std::sync::Arc<[B]> { canon.iter().map(|&v| B::from(v)).collect() };
            let words: std::sync::Arc<[u32]> = canon.iter().map(|&v| v as u32).collect();
            let (ta, tb) = (mk(), mk());
            register_small(&ta);
            register_small_words(&tb, words.clone());
            register_small_words(&tb, words.clone()); // a second call changes nothing
            assert!(canon_of(&ta).is_some() && canon_of(&tb).is_some(), "both registered");
            let z: Vec<Goldilocks3> = (0..n).map(|_| rand_c(&mut seed)).collect();
            assert_eq!(table_mle(&ta, &z).unwrap(), table_mle(&tb, &z).unwrap(), "n {n}");
            assert_eq!(table_mle(&tb, &z).unwrap(), table_mle_fold(&tb, &z), "fold n {n}");
            // a length mismatch, or a word at 2^Y_BITS, is refused
            let tc = mk();
            register_small_words(&tc, canon.iter().take(canon.len() - 1).map(|&v| v as u32).collect());
            assert!(canon_of(&tc).is_none(), "length");
            let mut big: Vec<u32> = canon.iter().map(|&v| v as u32).collect();
            big[0] = 1 << crate::simd_dot::Y_BITS;
            let td = mk();
            register_small_words(&td, big.into());
            assert!(canon_of(&td).is_none(), "2^Y_BITS");
            assert_eq!(table_mle(&td, &z).unwrap(), table_mle(&ta, &z).unwrap());
        }
    }
}
