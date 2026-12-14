//! Goldilocks `F` and `E = F[X]/(X^3 - 7)` on plain `u64` limbs.
//!
//! Own arithmetic of the separate verifier: no code is shared with the C2'
//! prover. Every value is canonical (`< P`) at rest.

use core::ops::{Add, Mul, Neg, Sub};

/// `p = 2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `2^64 mod p`.
const EPS: u64 = 0xFFFF_FFFF;

/// A canonical base-field element.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct F(u64);

#[inline(always)]
fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & EPS;
    // 2^96 = -1 and 2^64 = EPS mod p.
    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        t0 = t0.wrapping_sub(EPS);
    }
    let t1 = hi_lo * EPS;
    let (mut t2, carry) = t0.overflowing_add(t1);
    if carry {
        t2 = t2.wrapping_add(EPS);
    }
    if t2 >= P { t2 - P } else { t2 }
}

impl F {
    pub const ZERO: F = F(0);
    pub const ONE: F = F(1);

    /// `None` unless `v < p`.
    pub fn from_canonical(v: u64) -> Option<F> {
        if v < P { Some(F(v)) } else { None }
    }
    /// Reduce any `u64`.
    pub fn reduce(v: u64) -> F {
        F(if v >= P { v - P } else { v })
    }
    pub fn to_u64(self) -> u64 {
        self.0
    }
    pub fn square(self) -> F {
        self * self
    }
    pub fn pow(self, mut e: u64) -> F {
        let mut b = self;
        let mut acc = F::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * b;
            }
            b = b.square();
            e >>= 1;
        }
        acc
    }
    /// `self^(p - 2)`; 0 maps to 0.
    pub fn inv(self) -> F {
        self.pow(P - 2)
    }
}

impl Add for F {
    type Output = F;
    #[inline(always)]
    fn add(self, o: F) -> F {
        let (s, c) = self.0.overflowing_add(o.0);
        let s = if c { s.wrapping_add(EPS) } else { s };
        F(if s >= P { s - P } else { s })
    }
}

impl Sub for F {
    type Output = F;
    #[inline(always)]
    fn sub(self, o: F) -> F {
        let (d, b) = self.0.overflowing_sub(o.0);
        F(if b { d.wrapping_sub(EPS) } else { d })
    }
}

impl Neg for F {
    type Output = F;
    fn neg(self) -> F {
        F::ZERO - self
    }
}

impl Mul for F {
    type Output = F;
    #[inline(always)]
    fn mul(self, o: F) -> F {
        F(reduce128(self.0 as u128 * o.0 as u128))
    }
}

/// `E = F[X]/(X^3 - 7)`, element `c0 + c1 X + c2 X^2`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct E(pub [F; 3]);

const W: F = F(7);

impl E {
    pub const ZERO: E = E([F::ZERO; 3]);
    pub const ONE: E = E([F::ONE, F::ZERO, F::ZERO]);

    pub fn from_base(b: F) -> E {
        E([b, F::ZERO, F::ZERO])
    }
    /// 24 bytes, 3 canonical u64 LE; `None` on a limb `>= p` or a bad length.
    pub fn from_bytes(b: &[u8]) -> Option<E> {
        if b.len() != 24 {
            return None;
        }
        let mut c = [F::ZERO; 3];
        for (i, ch) in b.chunks_exact(8).enumerate() {
            c[i] = F::from_canonical(u64::from_le_bytes(ch.try_into().ok()?))?;
        }
        Some(E(c))
    }
    pub fn to_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        for i in 0..3 {
            out[8 * i..8 * i + 8].copy_from_slice(&self.0[i].0.to_le_bytes());
        }
        out
    }
    #[inline(always)]
    pub fn mul_base(self, b: F) -> E {
        E([self.0[0] * b, self.0[1] * b, self.0[2] * b])
    }
    pub fn square(self) -> E {
        self * self
    }
    pub fn pow(self, mut e: u64) -> E {
        let mut b = self;
        let mut acc = E::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * b;
            }
            b = b.square();
            e >>= 1;
        }
        acc
    }
    /// Inverse by the adjugate of the multiplication matrix; 0 maps to 0.
    pub fn inv(self) -> E {
        let [a0, a1, a2] = self.0;
        let b0 = a0 * a0 - W * a1 * a2;
        let b1 = W * a2 * a2 - a0 * a1;
        let b2 = a1 * a1 - a0 * a2;
        let n = a0 * b0 + W * (a1 * b2 + a2 * b1);
        let ni = n.inv();
        E([b0 * ni, b1 * ni, b2 * ni])
    }
}

impl Add for E {
    type Output = E;
    #[inline(always)]
    fn add(self, o: E) -> E {
        E([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
}

impl Sub for E {
    type Output = E;
    #[inline(always)]
    fn sub(self, o: E) -> E {
        E([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
}

impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E::ZERO - self
    }
}

impl Mul for E {
    type Output = E;
    #[inline(always)]
    fn mul(self, o: E) -> E {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = o.0;
        E([
            a0 * b0 + W * (a1 * b2 + a2 * b1),
            a0 * b1 + a1 * b0 + W * (a2 * b2),
            a0 * b2 + a1 * b1 + a2 * b0,
        ])
    }
}

/// `omega_d = 7^((p - 1) / 2^d)`, `d <= 32`.
pub fn omega(d: u32) -> F {
    F(7).pow((P - 1) >> d)
}

/// `sigma_d = 7^(2^(32 - d))`, `d <= 32`.
pub fn coset_shift(d: u32) -> F {
    F(7).pow(1u64 << (32 - d))
}

/// Reverse the low `d` bits of `q`.
pub fn bitrev(q: u64, d: u32) -> u64 {
    if d == 0 { 0 } else { q.reverse_bits() >> (64 - d) }
}

/// `point(d, q) = sigma_d * omega_d^(bitrev_d(q))`.
pub fn point(d: u32, q: u64) -> F {
    coset_shift(d) * omega(d).pow(bitrev(q, d))
}

/// `interp(s0, s1, s2; r)`: degree 2 through `(0, s0), (1, s1), (2, s2)`.
pub fn interp2(s: &[E; 3], r: E) -> E {
    let one = E::ONE;
    let two = E::from_base(F(2));
    let inv2 = F((P + 1) / 2);
    let rm1 = r - one;
    let rm2 = r - two;
    (s[0] * rm1 * rm2).mul_base(inv2) - s[1] * r * rm2 + (s[2] * r * rm1).mul_base(inv2)
}

/// `eq1(a, x) = a x + (1 - a)(1 - x)`.
#[inline(always)]
pub fn eq1(a: E, x: E) -> E {
    let ax = a * x;
    ax + ax + E::ONE - a - x
}

/// The `2^k` table `eq(beta, t)`, bit `b` of `t` paired with `beta[b]`.
pub fn eq_table(beta: &[E]) -> Vec<E> {
    let mut t = vec![E::ONE];
    for &b in beta {
        // `v (1 - b) = v - v b`: 1 product per entry, not 2
        let hi: Vec<E> = t.iter().map(|&v| v * b).collect();
        let mut n = Vec::with_capacity(2 * t.len());
        n.extend(t.iter().zip(&hi).map(|(&v, &h)| v - h));
        n.extend(hi);
        t = n;
    }
    t
}

/// MLE of a table (variable 0 = bit 0) at `x`; `None` on a bad length.
pub fn mle(table: &[E], x: &[E]) -> Option<E> {
    if table.len() != 1usize.checked_shl(x.len() as u32)? {
        return None;
    }
    let mut t = table.to_vec();
    for &r in x {
        let half = t.len() / 2;
        for i in 0..half {
            t[i] = t[2 * i] + r * (t[2 * i + 1] - t[2 * i]);
        }
        t.truncate(half);
    }
    Some(t[0])
}

/// `sum_i h[i] y^i` (Horner).
pub fn univariate_at(h: &[E], y: F) -> E {
    let mut acc = E::ZERO;
    for &c in h.iter().rev() {
        acc = acc.mul_base(y) + c;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_constants() {
        assert_eq!(omega(4).to_u64(), 0xefff_ffff_0000_0001);
        assert_eq!(omega(4), F(2).pow(156));
        assert_eq!(coset_shift(32), F(7));
        for d in 1..=32 {
            assert_eq!(coset_shift(d).square(), coset_shift(d - 1));
            assert_eq!(omega(d).pow(1u64 << (d - 1)), -F::ONE);
        }
        // c2p_kat_ntt_v0.txt PARAM lines.
        assert_eq!(coset_shift(4).to_u64(), 0xf52dac93873eb7ce);
        assert_eq!(omega(5).to_u64(), 0x00003fffffffc000);
        assert_eq!(coset_shift(5).to_u64(), 0xc878161102d0f705);
        assert_eq!(omega(8).to_u64(), 0xbf79143ce60ca966);
        assert_eq!(coset_shift(8).to_u64(), 0x6402e9b28e42bfe3);
        assert_eq!(omega(25).to_u64(), 0x4bbaf5976ecfefd8);
        assert_eq!(coset_shift(25).to_u64(), 0xa8c0042254470173);
    }

    /// `eq_table` (1 product per entry) against the table of its definition, entry by entry:
    /// `prod_b (bit b of t ? beta[b] : 1 - beta[b])`, and against the first form (2 products).
    #[test]
    fn eq_table_equals_the_definition_and_the_first_form() {
        fn first_form(beta: &[E]) -> Vec<E> {
            let mut t = vec![E::ONE];
            for &b in beta {
                let mut n = Vec::with_capacity(2 * t.len());
                n.extend(t.iter().map(|&v| v * (E::ONE - b)));
                n.extend(t.iter().map(|&v| v * b));
                t = n;
            }
            t
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut rnd = || E([F::reduce(r()), F::reduce(r()), F::reduce(r())]);
        let edge = [E::ZERO, E::ONE, -E::ONE, E::from_base(F(P - 1)), E::from_base(F(2)), E([F::ZERO, F::ONE, F::ZERO])];
        let mut n_checked = 0;
        for n in 0..=8usize {
            for case in 0..40 {
                let beta: Vec<E> = (0..n).map(|i| if case < 6 { edge[(case + i) % edge.len()] } else { rnd() }).collect();
                let t = eq_table(&beta);
                assert_eq!(t.len(), 1 << n);
                assert_eq!(t, first_form(&beta), "n {n} case {case}");
                if n <= 6 {
                    for (i, v) in t.iter().enumerate() {
                        let want = beta.iter().enumerate().fold(E::ONE, |a, (b, z)| a * if (i >> b) & 1 == 1 { *z } else { E::ONE - *z });
                        assert_eq!(*v, want, "n {n} case {case} entry {i}");
                        n_checked += 1;
                    }
                }
            }
        }
        assert!(n_checked > 5000, "{n_checked}");
        // control: a wrong table (beta swapped with 1 - beta) differs
        let beta = [rnd(), rnd(), rnd()];
        let wrong: Vec<E> = beta.iter().map(|&b| E::ONE - b).collect();
        assert_ne!(eq_table(&beta), eq_table(&wrong));
    }

    #[test]
    fn arithmetic() {
        let a = F::reduce(0xdead_beef_1234_5678);
        let b = F(P - 1);
        assert_eq!(a * a.inv(), F::ONE);
        assert_eq!(b * b, F::ONE);
        assert_eq!(((a.0 as u128 * b.0 as u128) % P as u128) as u64, (a * b).0);
        assert_eq!(a + (-a), F::ZERO);
        let x = E([F(3), F(P - 5), F(11)]);
        assert_eq!(x * x.inv(), E::ONE);
        // X^3 = 7.
        let xx = E([F::ZERO, F::ONE, F::ZERO]);
        assert_eq!(xx * xx * xx, E::from_base(F(7)));
        // Point identity: point(d, q)^(2^s) = point(d - s, q >> s).
        for q in [0u64, 1, 5, 77, 1023] {
            assert_eq!(point(10, q).square().square(), point(8, q >> 2));
        }
        let s = [E::from_base(F(4)), E::from_base(F(9)), E::from_base(F(20))];
        for r in 0..3u64 {
            assert_eq!(interp2(&s, E::from_base(F(r))), s[r as usize]);
        }
    }
}
