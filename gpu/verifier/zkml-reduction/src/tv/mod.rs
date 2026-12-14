//! Clean-room CPU references of the TV M1 sprint (spec `TV_M1_SPRINT_SPEC.md`
//! 3.6, Lane 6, the separate author). Author: Deepak Buddha.
//!
//! Written from the spec formulas and the verifier-side types only; no prover
//! code (`src/resident/bwd/`, the Lane 1 to 4 files) was read. Each module is a
//! test oracle for a GPU or prover twin that another lane writes:
//!
//! * [`bwd_ref`]: the exact-field backward of 1 Llama Nano 8M layer (dgrad,
//!   wgrad, dsilu, dmul, drms, dsoftmax, rope_vjp) and a deterministic KAT.
//! * [`head_ref`]: the CE gradient (`p - onehot`, next-token shift, target
//!   mask, `1/N`), the tied embedding scatter sum, the norm-gain gradients.
//! * [`fp32_rne_ref`]: integer-only IEEE FP32 add, mul, div, sqrt and cast-in
//!   (RNE, no Inf, no NaN) after spec section 4.
//!
//! The other test oracles are gated: the auditor binary links none of them.
//! [`fp32_rne_ref`] and its field and RNG helpers always compile, because the
//! optimizer verifier recomputes the AdamW hyper words of step `t` with it.
//! This module and its children use `std` only, so a twin author can compile
//! them alone.
//!
//! Not a test oracle: [`m1_wire`], the M1-bwd proof file and its standalone
//! verifier (`tv_m1_verify`), [`m1_bwd_section`], the backward section of
//! the composed step proof (GF(p^3) builds only), and [`dataset_merkle`],
//! the registered dataset root `H_D` and its per-step slot opening.

#[cfg(feature = "field_k3")]
pub mod a17_opt19_arm;
#[cfg(feature = "field_k3")]
pub mod b3_attention_numerator;
#[cfg(feature = "field_k3")]
pub mod b3_gemm_ver;
#[cfg(all(test, feature = "field_k3"))]
mod b3_dgrad_layout_tests;
#[cfg(feature = "field_k3")]
pub mod b3_ce_denom;
#[cfg(feature = "field_k3")]
pub mod b3_ce_numerators;
#[cfg(feature = "field_k3")]
pub mod b3_interlayer_handoff;
#[cfg(feature = "field_k3")]
pub mod b3_wgrad_schedule;
#[cfg(feature = "field_k3")]
pub mod b3_dgrad;
pub mod dataset_merkle;
#[cfg(feature = "field_k3")]
pub mod deg5_zc;
pub mod f8_contract;
#[cfg(feature = "field_k3")]
pub mod f8_step_wire;
#[cfg(feature = "field_k3")]
pub mod run_registration;
#[cfg(feature = "field_k3")]
pub mod head_bwd_oracle;
#[cfg(feature = "field_k3")]
pub mod layer_bwd_oracle;
#[cfg(feature = "field_k3")]
pub mod m1_bwd_chain;
#[cfg(feature = "field_k3")]
pub mod m1_bwd_section;
#[cfg(feature = "field_k3")]
pub mod m1_wire;
#[cfg(feature = "field_k3")]
pub mod opt_lean_gates;

#[cfg(any(test, feature = "test-support"))]
pub mod b3_trace;
#[cfg(any(test, feature = "test-support"))]
pub mod bwd_e4m3_ref;
#[cfg(any(test, feature = "test-support"))]
pub mod bwd_ref;
pub mod fp32_rne_ref;
#[cfg(any(test, feature = "test-support"))]
pub mod head_ref;
#[cfg(any(test, feature = "test-support"))]
pub mod opt_lean_ref;
pub mod recast_a11_ref;
pub mod scale_a17_ref;

pub use base::{digest_hex, gl, Mat, SplitMix};

/// Field, matrix and RNG helpers shared by the references (own code).
mod base {
    /// Goldilocks `p = 2^64 - 2^32 + 1`, canonical `u64` values below `p`.
    pub mod gl {
        pub const P: u64 = 0xFFFF_FFFF_0000_0001;

        /// `x mod p` for any `u128`: `2^64 = 2^32 - 1` and `2^96 = -1` (mod p).
        #[inline]
        pub fn reduce(x: u128) -> u64 {
            let lo = x as u64 as i128;
            let hi = (x >> 64) as u64;
            let (h0, h1) = ((hi & 0xFFFF_FFFF) as i128, (hi >> 32) as i128);
            let mut t = lo + h0 * 0xFFFF_FFFF - h1;
            if t < 0 {
                t += P as i128;
            }
            let p = P as i128;
            while t >= p {
                t -= p;
            }
            t as u64
        }
        #[inline]
        pub fn add(a: u64, b: u64) -> u64 {
            reduce(a as u128 + b as u128)
        }
        #[inline]
        pub fn sub(a: u64, b: u64) -> u64 {
            if a >= b { a - b } else { a + (P - b) }
        }
        #[inline]
        pub fn neg(a: u64) -> u64 {
            if a == 0 { 0 } else { P - a }
        }
        #[inline]
        pub fn mul(a: u64, b: u64) -> u64 {
            reduce(a as u128 * b as u128)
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
        /// `a^-1`; `None` for 0.
        pub fn inv(a: u64) -> Option<u64> {
            (a != 0).then(|| pow(a, P - 2))
        }
        /// A signed integer as a field element.
        pub fn from_i64(v: i64) -> u64 {
            if v >= 0 { v as u64 } else { P - v.unsigned_abs() }
        }
        /// The centered value in `[-(p-1)/2, (p-1)/2]`.
        pub fn to_i64(a: u64) -> i64 {
            if a <= (P - 1) / 2 { a as i64 } else { -((P - a) as i64) }
        }
        /// `2^k` for any `k` in `-63 ..= 63`.
        pub fn pow2(k: i32) -> u64 {
            let two = if k >= 0 { 2 } else { (P + 1) / 2 };
            pow(two, k.unsigned_abs() as u64)
        }
    }

    /// A dense row-major matrix of field elements.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Mat {
        pub r: usize,
        pub c: usize,
        pub v: Vec<u64>,
    }

    impl Mat {
        pub fn zeros(r: usize, c: usize) -> Mat {
            Mat { r, c, v: vec![0; r * c] }
        }
        pub fn from_fn(r: usize, c: usize, mut f: impl FnMut(usize, usize) -> u64) -> Mat {
            let mut v = Vec::with_capacity(r * c);
            for i in 0..r {
                for j in 0..c {
                    v.push(f(i, j));
                }
            }
            Mat { r, c, v }
        }
        /// From signed integers.
        pub fn from_i64(r: usize, c: usize, x: &[i64]) -> Mat {
            assert_eq!(x.len(), r * c, "shape");
            Mat { r, c, v: x.iter().map(|&a| gl::from_i64(a)).collect() }
        }
        #[inline]
        pub fn at(&self, i: usize, j: usize) -> u64 {
            self.v[i * self.c + j]
        }
        #[inline]
        pub fn set(&mut self, i: usize, j: usize, x: u64) {
            self.v[i * self.c + j] = x;
        }
        pub fn t(&self) -> Mat {
            Mat::from_fn(self.c, self.r, |i, j| self.at(j, i))
        }
        /// `self . b`.
        pub fn matmul(&self, b: &Mat) -> Mat {
            assert_eq!(self.c, b.r, "matmul shape");
            let mut o = Mat::zeros(self.r, b.c);
            for i in 0..self.r {
                for k in 0..self.c {
                    let a = self.at(i, k);
                    if a == 0 {
                        continue;
                    }
                    for j in 0..b.c {
                        let x = gl::add(o.v[i * b.c + j], gl::mul(a, b.v[k * b.c + j]));
                        o.v[i * b.c + j] = x;
                    }
                }
            }
            o
        }
        pub fn add(&self, b: &Mat) -> Mat {
            assert_eq!((self.r, self.c), (b.r, b.c), "add shape");
            Mat { r: self.r, c: self.c, v: self.v.iter().zip(&b.v).map(|(&x, &y)| gl::add(x, y)).collect() }
        }
        pub fn sub(&self, b: &Mat) -> Mat {
            assert_eq!((self.r, self.c), (b.r, b.c), "sub shape");
            Mat { r: self.r, c: self.c, v: self.v.iter().zip(&b.v).map(|(&x, &y)| gl::sub(x, y)).collect() }
        }
        pub fn hadamard(&self, b: &Mat) -> Mat {
            assert_eq!((self.r, self.c), (b.r, b.c), "hadamard shape");
            Mat { r: self.r, c: self.c, v: self.v.iter().zip(&b.v).map(|(&x, &y)| gl::mul(x, y)).collect() }
        }
        pub fn scale(&self, k: u64) -> Mat {
            Mat { r: self.r, c: self.c, v: self.v.iter().map(|&x| gl::mul(x, k)).collect() }
        }
        /// `sum_ij self_ij other_ij`.
        pub fn inner(&self, b: &Mat) -> u64 {
            assert_eq!((self.r, self.c), (b.r, b.c), "inner shape");
            self.v.iter().zip(&b.v).fold(0, |a, (&x, &y)| gl::add(a, gl::mul(x, y)))
        }
        /// Columns `[c0, c0 + w)`.
        pub fn cols(&self, c0: usize, w: usize) -> Mat {
            Mat::from_fn(self.r, w, |i, j| self.at(i, c0 + j))
        }
        /// Add `x` into the columns `[c0, c0 + x.c)`.
        pub fn add_cols(&mut self, c0: usize, x: &Mat) {
            assert_eq!(self.r, x.r, "add_cols shape");
            for i in 0..x.r {
                for j in 0..x.c {
                    let k = i * self.c + c0 + j;
                    self.v[k] = gl::add(self.v[k], x.at(i, j));
                }
            }
        }
    }

    /// SplitMix64: the deterministic generator of every KAT here.
    #[derive(Clone, Debug)]
    pub struct SplitMix(pub u64);

    impl SplitMix {
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in `0 .. n` by rejection (no modulo bias).
        pub fn below(&mut self, n: u64) -> u64 {
            assert!(n > 0, "below(0)");
            let zone = u64::MAX - (u64::MAX % n);
            loop {
                let x = self.next_u64();
                if x < zone {
                    return x % n;
                }
            }
        }
        /// Uniform in `-bound ..= bound`.
        pub fn signed(&mut self, bound: u64) -> i64 {
            self.below(2 * bound + 1) as i64 - bound as i64
        }
        /// A matrix of signed integers in `-bound ..= bound`.
        pub fn mat(&mut self, r: usize, c: usize, bound: u64) -> Mat {
            Mat::from_fn(r, c, |_, _| gl::from_i64(self.signed(bound)))
        }
    }

    /// A 128-bit digest of a word list (4 SplitMix-mixed lanes; not a
    /// cryptographic hash: a KAT fingerprint), as 32 hex digits.
    pub fn digest_hex(words: &[u64]) -> String {
        let mut a = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89];
        for (i, &w) in words.iter().enumerate() {
            let k = i & 3;
            let mut z = a[k] ^ w.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            a[k] = z ^ (z >> 31);
            a[(k + 1) & 3] = a[(k + 1) & 3].rotate_left(7) ^ a[k];
        }
        let n = words.len() as u64;
        format!("{:016x}{:016x}", a[0] ^ a[2].rotate_left(13) ^ n, a[1] ^ a[3].rotate_left(29))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn reduce_matches_the_u128_remainder() {
            let mut r = SplitMix(0x7E57_0001);
            let p = gl::P as u128;
            let mut n = 0u64;
            for _ in 0..20_000 {
                let x = ((r.next_u64() as u128) << 64) | r.next_u64() as u128;
                assert_eq!(gl::reduce(x) as u128, x % p);
                n += 1;
            }
            for x in [0u128, 1, p - 1, p, p + 1, u64::MAX as u128, u128::MAX, (p - 1) * (p - 1), 1 << 64, 1 << 96] {
                assert_eq!(gl::reduce(x) as u128, x % p, "{x}");
                n += 1;
            }
            assert!(n > 20_000);
        }

        #[test]
        fn field_laws_and_signed_round_trip() {
            let mut r = SplitMix(5);
            for _ in 0..2_000 {
                let (a, b) = (r.below(gl::P), r.below(gl::P));
                assert_eq!(gl::sub(gl::add(a, b), b), a);
                assert_eq!(gl::add(a, gl::neg(a)), 0);
                if a != 0 {
                    assert_eq!(gl::mul(a, gl::inv(a).unwrap()), 1);
                }
            }
            for v in [0i64, 1, -1, 7, -7, i64::MAX / 2, -(i64::MAX / 2), 123_456_789] {
                assert_eq!(gl::to_i64(gl::from_i64(v)), v);
            }
            assert_eq!(gl::inv(0), None);
            assert_eq!(gl::mul(gl::pow2(-3), 8), 1);
            assert_eq!(gl::pow2(5), 32);
        }

        #[test]
        fn matmul_and_transpose_agree_with_the_definition() {
            let mut r = SplitMix(9);
            let (a, b) = (r.mat(3, 4, 5), r.mat(4, 2, 5));
            let c = a.matmul(&b);
            for i in 0..3 {
                for j in 0..2 {
                    let mut s = 0u64;
                    for k in 0..4 {
                        s = gl::add(s, gl::mul(a.at(i, k), b.at(k, j)));
                    }
                    assert_eq!(c.at(i, j), s);
                }
            }
            assert_eq!(c.t().t(), c);
            assert_eq!(a.inner(&a), a.v.iter().fold(0, |s, &x| gl::add(s, gl::mul(x, x))));
        }

        #[test]
        fn the_digest_moves_with_every_word_and_the_length() {
            let w: Vec<u64> = (0..37).map(|i| i * 3 + 1).collect();
            let d = digest_hex(&w);
            assert_eq!(d.len(), 32);
            assert_eq!(d, digest_hex(&w));
            for i in 0..w.len() {
                let mut x = w.clone();
                x[i] ^= 1;
                assert_ne!(digest_hex(&x), d, "word {i}");
            }
            assert_ne!(digest_hex(&w[..36]), d);
        }
    }
}

#[cfg(feature = "field_k3")]
pub mod b3_wgrad_wire;
#[cfg(feature = "field_k3")]
pub mod b3_floor_bridge;
#[cfg(feature = "field_k3")]
pub mod b3_gradient_bridge;
#[cfg(feature = "field_k3")]
pub mod b3_scatter_bridge;
#[cfg(feature = "field_k3")]
pub mod b3_h6_handoff;
#[cfg(feature = "field_k3")]
pub mod b3_h6_integer;
#[cfg(feature = "field_k3")]
pub mod b3_h6_exponent;
#[cfg(all(feature = "field_k3", any(test, feature = "test-support")))]
pub mod b3_l0_gh;
#[cfg(feature = "field_k3")]
pub mod b3_hn1_bridge;
#[cfg(feature = "field_k3")]
pub mod b3_hn2_bridge;
#[cfg(feature = "field_k3")]
pub mod b3_rms_vjp;
#[cfg(feature = "field_k3")]
pub mod b3_head_tail;
#[cfg(feature = "field_k3")]
pub mod b3_dlogits_a17;
#[cfg(feature = "field_k3")]
pub mod x0_fraction;
#[cfg(feature = "field_k3")]
pub mod b3_vjp_fracs;
#[cfg(feature = "field_k3")]
pub mod b3_layer_row_scale;
#[cfg(feature = "field_k3")]
pub mod b3_local_backward;
#[cfg(feature = "field_k3")]
pub mod b3_softmax_vjp;
#[cfg(feature = "field_k3")]
pub mod b3_rope_vjp;
#[cfg(feature = "field_k3")]
pub mod b3_forward_operands;
#[cfg(feature = "field_k3")]
pub mod b3_normed_operands;
#[cfg(feature = "field_k3")]
pub mod b3_swiglu_products;
#[cfg(feature = "field_k3")]
pub mod b2_silu_prime;
#[cfg(feature = "field_k3")]
pub mod b3_mlp_up;
