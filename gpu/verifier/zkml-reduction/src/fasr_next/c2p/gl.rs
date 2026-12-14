//! Canonical `u64` Goldilocks arithmetic, the domain rule and the NTT of the
//! C2' reference. Every value in and out is canonical (`< P`).
//!
//! **Root rule** (the port's, `goldilocks.rs` generator 7): the primitive
//! `2^d`-th root is `omega_d = 7^((p - 1) / 2^d)`. So `omega_4 = 2^156`, not
//! `2^12` (fasr-cuda `recipes/ntt16_check.py`).
//!
//! **Domain rule** (C2' v0): the size-`2^d` evaluation domain is the coset
//! `D_d = sigma_d * <omega_d>` with `sigma_d = 7^(2^(32 - d))`. Then
//! `D_d^2 = D_(d-1)` for every `d`: all domains are squaring images of
//! `7 * <omega_32>`, which lets commitments of different row lengths share
//! round-0 query indices (`pcs` module doc).
//!
//! **Leaf order**: leaf `q` of a size-`2^d` domain holds the point
//! `sigma_d * omega_d^(bitrev_d(q))`.

/// Goldilocks modulus `2^64 - 2^32 + 1`.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// Multiplicative generator (ark-ff `GENERATOR`).
pub const GENERATOR: u64 = 7;
/// `v2(p - 1)`.
pub const TWO_ADICITY: u32 = 32;

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

pub fn pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

/// `a^(p-2)`; `inv(0) = 0` by convention only.
pub fn inv(a: u64) -> u64 {
    pow(a, P - 2)
}

/// Reduce any `u64` into `[0, P)`.
#[inline]
pub fn canon(x: u64) -> u64 {
    if x >= P { x - P } else { x }
}

/// Reverse the low `bits` bits of `q`.
#[inline]
pub fn bitrev(q: u64, bits: u32) -> u64 {
    if bits == 0 {
        return 0;
    }
    q.reverse_bits() >> (64 - bits)
}

/// `omega_d = 7^((p - 1) / 2^d)`, `d <= 32`.
pub fn root(d: u32) -> u64 {
    assert!(d <= TWO_ADICITY, "no 2^{d}-th root in GF(p)");
    pow(GENERATOR, (P - 1) >> d)
}

/// `sigma_d = 7^(2^(32 - d))`, the coset shift of `D_d`.
pub fn shift(d: u32) -> u64 {
    assert!(d <= TWO_ADICITY, "domain 2^{d} over the 2-adicity");
    pow(GENERATOR, 1u64 << (TWO_ADICITY - d))
}

/// The point of leaf `q` in `D_d`: `sigma_d * omega_d^(bitrev_d(q))`.
pub fn point(d: u32, q: u64) -> u64 {
    assert!(q < (1u64 << d), "leaf {q} outside 2^{d}");
    mul(shift(d), pow(root(d), bitrev(q, d)))
}

/// In-place NTT, natural order in and out: `y[k] = sum_j a[j] omega^(jk)`.
pub fn ntt(a: &mut [u64]) {
    let n = a.len();
    assert!(n.is_power_of_two(), "NTT size {n} is not a power of 2");
    let d = n.trailing_zeros();
    for i in 0..n as u64 {
        let j = bitrev(i, d);
        if i < j {
            a.swap(i as usize, j as usize);
        }
    }
    let mut len = 2usize;
    let mut lvl = 1u32;
    while len <= n {
        let w = root(lvl);
        let half = len / 2;
        let mut tw = Vec::with_capacity(half);
        let mut t = 1u64;
        for _ in 0..half {
            tw.push(t);
            t = mul(t, w);
        }
        for blk in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[blk + k];
                let v = mul(a[blk + k + half], tw[k]);
                a[blk + k] = add(u, v);
                a[blk + k + half] = sub(u, v);
            }
        }
        len <<= 1;
        lvl += 1;
    }
}

/// Coset NTT, natural order: `out[k] = R(s * omega_d^k)` for the polynomial
/// with coefficients `coeffs` (zero-padded to `2^d`).
pub fn coset_ntt(coeffs: &[u64], d: u32, s: u64) -> Vec<u64> {
    let n = 1usize << d;
    assert!(coeffs.len() <= n, "{} coefficients do not fit 2^{d}", coeffs.len());
    let mut a = vec![0u64; n];
    let mut sp = 1u64;
    for (j, &c) in coeffs.iter().enumerate() {
        a[j] = mul(c, sp);
        sp = mul(sp, s);
    }
    ntt(&mut a);
    a
}

/// RS encode in leaf order: `out[q] = R(point(d, q))`.
pub fn encode_leaf_order(coeffs: &[u64], d: u32) -> Vec<u64> {
    let nat = coset_ntt(coeffs, d, shift(d));
    (0..1u64 << d).map(|q| nat[bitrev(q, d) as usize]).collect()
}

/// Horner evaluation of the polynomial with `coeffs` at `y`.
pub fn horner(coeffs: &[u64], y: u64) -> u64 {
    coeffs.iter().rev().fold(0u64, |acc, &c| add(mul(acc, y), c))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(a: &[u64]) -> Vec<u64> {
        let d = a.len().trailing_zeros();
        let w = root(d);
        (0..a.len() as u64)
            .map(|k| horner(a, pow(w, k)))
            .collect()
    }

    #[test]
    fn small_roots_follow_the_port_rule() {
        // omega_d = 2^k for d <= 6 (fasr-cuda ntt_radix16.md 1).
        let want = [(1u32, 96u64), (2, 48), (3, 120), (4, 156), (5, 78), (6, 39)];
        for (d, k) in want {
            assert_eq!(root(d), pow(2, k), "omega_{d}");
        }
        assert_ne!(root(4), pow(2, 12), "2^12 is another 16th root");
        assert_eq!(pow(root(32), 1 << 31), P - 1, "omega_32 is primitive");
        for d in 1..=32 {
            assert_eq!(mul(shift(d), shift(d)), shift(d - 1), "sigma_d^2");
        }
        assert_eq!(shift(32), 7);
    }

    #[test]
    fn the_ntt_equals_the_naive_dft_and_the_coset_rule() {
        let mut s = 0x1234_5678u64;
        for d in [0u32, 1, 2, 4, 5, 8, 10] {
            let a: Vec<u64> = (0..1u64 << d)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    canon(s)
                })
                .collect();
            let mut b = a.clone();
            ntt(&mut b);
            assert_eq!(b, naive_dft(&a), "NTT 2^{d}");
            let c = coset_ntt(&a[..a.len() / 2 + 1], d, 7);
            for (k, &ck) in c.iter().enumerate() {
                assert_eq!(ck, horner(&a[..a.len() / 2 + 1], mul(7, pow(root(d), k as u64))));
            }
            let e = encode_leaf_order(&a[..(a.len() / 4).max(1)], d);
            for (q, &eq) in e.iter().enumerate() {
                assert_eq!(eq, horner(&a[..(a.len() / 4).max(1)], point(d, q as u64)));
            }
        }
    }

    #[test]
    fn squaring_maps_leaf_q_to_leaf_q_shifted() {
        // point(d, q)^(2^s) = point(d - s, q >> s): the batching identity.
        for d in [6u32, 9, 12] {
            for s in 0..4u32 {
                for q in [0u64, 1, 5, (1 << d) - 1] {
                    assert_eq!(pow(point(d, q), 1 << s), point(d - s, q >> s), "d {d} s {s} q {q}");
                }
            }
        }
    }
}
