//! Bounded private RMSNorm forward/VJP constraints for the original CPU recipe.
//!
//! y=x*r and gx=r*gy-(r^3/N)*sum(gy*x)*x are exact FIELD operations. The row
//! scale uses the original `rsqrt::check_rsqrt_approx` accuracy-band relation,
//! discharged using bounded INTEGER limbs, never just a modular square test.
//! This is not IEEE RMSNorm or proof of a uniquely rounded native rsqrt.
//! Public Profile is an approved fixed profile; deriving it from private values
//! and publishing it is a separate disclosure and is not hidden by this circuit.
use super::arithmetic::{Circuit, Linear, Wire};
use crate::goldilocks::Goldilocks as B;
use crate::stark::norm::{RMSNORM_EPS_MAGNITUDE, RmsNormParams};
use crate::wide;
use ark_ff::{Field, One, PrimeField, Zero};

pub const MAX_ELEMENTS: usize = 256;
pub const MAX_ROWS: usize = 128;
pub const INPUT_MAGNITUDE_BITS: usize = 30;
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub rows: usize,
    pub params: RmsNormParams,
    /// Optional field gain extension. False exactly matches the original CPU
    /// producer, which has no independently trainable normalization gains.
    pub trainable_gains: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    InputDomain,
    ScaleDomain,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        let p = &self.params;
        if self.rows == 0
            || self.rows > MAX_ROWS
            || !self.rows.is_power_of_two()
            || p.n_col > 8
            || !p.is_admissible()
            || self
                .rows
                .checked_mul(1usize << p.n_col)
                .is_none_or(|n| n > MAX_ELEMENTS)
            || p.eps_magnitude != RMSNORM_EPS_MAGNITUDE
            || p.accuracy_bits < crate::rsqrt::MIN_RSQRT_ACCURACY_BITS
            || p.s_mag_bits::<B>() > 62
            || 2 * p.r_frac + p.ms_frac() >= 127
        {
            return Err(Error::Profile);
        }
        Ok(())
    }
    pub fn lengths(&self) -> Result<Vec<usize>, Error> {
        self.validate()?;
        let n = self.rows * (1usize << self.params.n_col);
        let mut out = vec![n, self.rows, n, n, n];
        if self.trainable_gains {
            out.extend([1usize << self.params.n_col; 2]);
        }
        Ok(out)
    }
}
pub struct RowWires {
    pub sum_squares: Wire,
    pub mean_square_magnitude: Wire,
    pub scale_magnitude: Wire,
    pub dot: Wire,
}
pub struct Compiled {
    pub circuit: Circuit,
    /// [input, row-scale, normalized, output-gradient, input-gradient], followed
    /// by [gain, gain-gradient] for the explicit optional gain extension.
    pub groups: Vec<(String, Vec<Wire>)>,
    /// All these auxiliary values remain private circuit witness variables.
    pub row_wires: Vec<RowWires>,
}
#[derive(Clone)]
struct UInt {
    limbs: Vec<Wire>,
}
struct Builder {
    c: Circuit,
}
impl Builder {
    fn new() -> Self {
        Self { c: Circuit::new() }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.alloc(v)
    }
    fn value(&self, w: Wire) -> u64 {
        self.c.witness[w].into_bigint().as_ref()[0]
    }
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.c.assert_product(a, b, c)
    }
    fn zero(&mut self, l: Linear) {
        self.c.assert_zero(l)
    }
    fn constant(&mut self, v: u64) -> Wire {
        let w = self.alloc(B::from(v));
        self.zero(vec![(w, B::one()), (0, -B::from(v))]);
        w
    }
    fn bit(&mut self, v: bool) -> Wire {
        let w = self.alloc(B::from(u64::from(v)));
        self.gate(
            vec![(w, B::one())],
            vec![(w, B::one()), (0, -B::one())],
            vec![],
        );
        w
    }
    fn range(&mut self, v: u64, n: usize) -> (Wire, Vec<Wire>) {
        let w = self.alloc(B::from(v));
        let mut l = vec![(w, -B::one())];
        let mut bits = Vec::new();
        for j in 0..n {
            let b = self.bit((v >> j) & 1 != 0);
            l.push((b, B::from(1u64 << j)));
            bits.push(b)
        }
        self.zero(l);
        (w, bits)
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        let w = self.alloc(self.c.witness[a] * self.c.witness[b]);
        self.gate(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(w, B::one())],
        );
        w
    }
    fn linear(&mut self, l: Linear) -> Wire {
        let v = l.iter().map(|&(w, c)| self.c.witness[w] * c).sum();
        let w = self.alloc(v);
        let mut l = l;
        l.push((w, -B::one()));
        self.zero(l);
        w
    }
    fn nonzero(&mut self, w: Wire) {
        let inv = self.alloc(self.c.witness[w].inverse().unwrap_or(B::zero()));
        self.gate(
            vec![(w, B::one())],
            vec![(inv, B::one())],
            vec![(0, B::one())],
        )
    }
    fn uint(&mut self, v: u128, limbs: usize) -> UInt {
        UInt {
            limbs: (0..limbs)
                .map(|j| {
                    let part = if j < 8 {
                        ((v >> (16 * j)) & 65535) as u64
                    } else {
                        0
                    };
                    self.range(part, 16).0
                })
                .collect(),
        }
    }
    fn uint_constant(&mut self, v: u128, limbs: usize) -> UInt {
        UInt {
            limbs: (0..limbs)
                .map(|j| {
                    let part = if j < 8 {
                        ((v >> (16 * j)) & 65535) as u64
                    } else {
                        0
                    };
                    self.constant(part)
                })
                .collect(),
        }
    }
    fn pad(&mut self, a: &UInt, n: usize) -> UInt {
        let mut a = a.clone();
        let z = self.constant(0);
        a.limbs.resize(n, z);
        a
    }
    fn uint_wire(&mut self, w: Wire, bits: usize) -> UInt {
        let a = self.uint(self.value(w) as u128, bits.div_ceil(16));
        let mut l = vec![(w, -B::one())];
        for (j, &v) in a.limbs.iter().enumerate() {
            l.push((v, wide::pow2::<B>((16 * j) as i32)))
        }
        self.zero(l);
        a
    }
    /// <=8 products below2^32 plus a <=20-bit carry: local integer equations
    /// have magnitude <2^37, strictly below the Goldilocks modulus.
    fn uint_mul(&mut self, a: &UInt, b: &UInt) -> UInt {
        let n = a.limbs.len() + b.limbs.len();
        let mut columns = vec![vec![]; n];
        for (i, &x) in a.limbs.iter().enumerate() {
            for (j, &y) in b.limbs.iter().enumerate() {
                columns[i + j].push(self.mul(x, y))
            }
        }
        let mut carry = self.constant(0);
        let mut out = vec![];
        for column in columns {
            let v = column.iter().map(|&w| self.value(w)).sum::<u64>() + self.value(carry);
            let lo = self.range(v & 65535, 16).0;
            let hi = self.range(v >> 16, 20).0;
            let mut l = column
                .into_iter()
                .map(|w| (w, B::one()))
                .collect::<Vec<_>>();
            l.extend([(carry, B::one()), (lo, -B::one()), (hi, -B::from(65536u64))]);
            self.zero(l);
            out.push(lo);
            carry = hi
        }
        self.zero(vec![(carry, B::one())]);
        UInt { limbs: out }
    }
    fn uint_add4(&mut self, a: &UInt, b: &UInt) -> UInt {
        let a = self.pad(a, 4);
        let b = self.pad(b, 4);
        let mut carry = self.constant(0);
        let mut out = vec![];
        for j in 0..4 {
            let v = self.value(a.limbs[j]) + self.value(b.limbs[j]) + self.value(carry);
            let lo = self.range(v & 65535, 16).0;
            let hi = self.bit(v >> 16 != 0);
            self.zero(vec![
                (a.limbs[j], B::one()),
                (b.limbs[j], B::one()),
                (carry, B::one()),
                (lo, -B::one()),
                (hi, -B::from(65536u64)),
            ]);
            out.push(lo);
            carry = hi
        }
        self.zero(vec![(carry, B::one())]);
        UInt { limbs: out }
    }
    /// Require a>=b with fully range-constrained 16-bit limbs/borrow bits.
    fn at_least(&mut self, a: &UInt, b: &UInt) {
        let n = a.limbs.len().max(b.limbs.len());
        let a = self.pad(a, n);
        let b = self.pad(b, n);
        let mut borrow = self.constant(0);
        for j in 0..n {
            let v = self.value(a.limbs[j]) as i64
                - self.value(b.limbs[j]) as i64
                - self.value(borrow) as i64;
            let lo = self.range((v & 65535) as u64, 16).0;
            let hi = self.bit(v < 0);
            self.zero(vec![
                (a.limbs[j], B::one()),
                (b.limbs[j], -B::one()),
                (borrow, -B::one()),
                (lo, -B::one()),
                (hi, B::from(65536u64)),
            ]);
            borrow = hi
        }
        self.zero(vec![(borrow, B::one())]);
    }
}

/// Compile even all-zero dummy boundary values to obtain the approved topology.
/// Invalid numerical witnesses produce unsatisfied constraints; only malformed
/// dimensions or out-of-domain input/scale encodings return a host error.
pub fn compile(profile: &Profile, values: &[&[B]]) -> Result<Compiled, Error> {
    let lengths = profile.lengths()?;
    if values.len() != lengths.len() || values.iter().zip(&lengths).any(|(v, n)| v.len() != *n) {
        return Err(Error::Length);
    }
    let p = &profile.params;
    let cols = 1usize << p.n_col;
    let mut b = Builder::new();
    let names = [
        "norm-input",
        "norm-row-scale",
        "norm-normalized",
        "norm-output-gradient",
        "norm-input-gradient",
        "norm-gain",
        "norm-gain-gradient",
    ];
    let mut groups = vec![];
    for (name, v) in names.iter().zip(values) {
        let wires = v.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
        groups.push(((*name).to_string(), wires))
    }
    let x = &groups[0].1;
    let scales = &groups[1].1;
    let normalized = &groups[2].1;
    let gy = &groups[3].1;
    let gx = &groups[4].1;
    let mut mags = vec![];
    let mut least_bits = vec![];
    for (&wire, &value) in x.iter().zip(values[0]) {
        let (sign, mag) =
            wide::decompose_exact_dyadic(value, p.in_frac, INPUT_MAGNITUDE_BITS as u32)
                .ok_or(Error::InputDomain)?;
        let (m, bits) = b.range(mag, INPUT_MAGNITUDE_BITS);
        let s = b.bit(sign);
        let sm = b.mul(s, m);
        b.zero(vec![
            (wire, wide::pow2::<B>(p.in_frac as i32)),
            (m, -B::one()),
            (sm, B::from(2u64)),
        ]);
        least_bits.push(bits[0]);
        mags.push(b.uint_wire(m, INPUT_MAGNITUDE_BITS));
    }
    // Original activation_frac chooses the finest dyadic grid admitting30-bit
    // magnitudes. If f>0, some scaled input must be odd; otherwise f-1 is valid.
    if p.in_frac > 0 {
        let mut all_even = b.constant(1);
        for bit in least_bits {
            let one_minus = b.linear(vec![(0, B::one()), (bit, -B::one())]);
            all_even = b.mul(all_even, one_minus)
        }
        b.zero(vec![(all_even, B::one())]);
    }
    let mut rows = vec![];
    for row in 0..profile.rows {
        let mut integer_sum = b.uint_constant(p.eps_magnitude as u128, 4);
        let mut field_squares = vec![];
        for col in 0..cols {
            let i = row * cols + col;
            let square = b.uint_mul(&mags[i], &mags[i]);
            integer_sum = b.uint_add4(&integer_sum, &square);
            field_squares.push(b.mul(x[i], x[i]));
        }
        let ss = b.linear(field_squares.into_iter().map(|w| (w, B::one())).collect());
        let s_value = values[0][row * cols..(row + 1) * cols]
            .iter()
            .map(|v| *v * *v)
            .sum::<B>()
            * wide::pow2::<B>(-(p.n_col as i32))
            + wide::fixed_point_to_field::<B>(false, p.eps_magnitude, p.ms_frac());
        let (s_sign, s_mag) =
            wide::decompose_exact_dyadic(s_value, p.ms_frac(), p.s_mag_bits::<B>())
                .ok_or(Error::InputDomain)?;
        if s_sign {
            return Err(Error::InputDomain);
        }
        let (s, _) = b.range(s_mag, p.s_mag_bits::<B>() as usize);
        b.nonzero(s);
        b.zero(vec![
            (s, B::one()),
            (ss, -wide::pow2::<B>((2 * p.in_frac) as i32)),
            (0, -B::from(p.eps_magnitude)),
        ]);
        let mut int_relation = vec![(s, -B::one())];
        for (j, &w) in integer_sum.limbs.iter().enumerate() {
            int_relation.push((w, wide::pow2::<B>((16 * j) as i32)))
        }
        b.zero(int_relation);
        // integer_sum<2^64 by carries; s<2^62. Force the high two bits zero
        // independently, preventing an equality differing by the field modulus.
        let upper = b.uint_constant((1u128 << p.s_mag_bits::<B>()) - 1, 4);
        b.at_least(&upper, &integer_sum);
        let (rs, rm) =
            wide::decompose_exact_dyadic(values[1][row], p.r_frac, 63).ok_or(Error::ScaleDomain)?;
        if rs {
            return Err(Error::ScaleDomain);
        }
        let (rm_wire, _) = b.range(rm, 63);
        b.nonzero(rm_wire);
        b.zero(vec![
            (scales[row], wide::pow2::<B>(p.r_frac as i32)),
            (rm_wire, -B::one()),
        ]);
        let r_int = b.uint_wire(rm_wire, 63);
        let canonical = b.uint_constant(((B::MODULUS.as_ref()[0] - 1) / 2) as u128, 4);
        b.at_least(&canonical, &r_int);
        let r_squared = b.uint_mul(&r_int, &r_int);
        let product = b.uint_mul(&r_squared, &integer_sum);
        let residual_frac = 2 * p.r_frac + p.ms_frac();
        let slack_bits = residual_frac.saturating_sub(p.accuracy_bits);
        let target = 1u128 << residual_frac;
        let cap = 1u128 << slack_bits;
        let lower = b.uint_constant(target - cap + 1, product.limbs.len());
        let upper = b.uint_constant(target + cap - 1, product.limbs.len());
        b.at_least(&product, &lower);
        b.at_least(&upper, &product);
        let r2 = b.mul(scales[row], scales[row]);
        let r3 = b.mul(r2, scales[row]);
        let mut products = vec![];
        let mut effective = vec![];
        for col in 0..cols {
            let i = row * cols + col;
            let base = b.mul(x[i], scales[row]);
            let y = if profile.trainable_gains {
                b.mul(base, groups[5].1[col])
            } else {
                base
            };
            b.zero(vec![(normalized[i], B::one()), (y, -B::one())]);
            let g = if profile.trainable_gains {
                b.mul(gy[i], groups[5].1[col])
            } else {
                gy[i]
            };
            effective.push(g);
            products.push(b.mul(g, x[i]));
        }
        let dot = b.linear(products.into_iter().map(|w| (w, B::one())).collect());
        let c = b.mul(r3, dot);
        for col in 0..cols {
            let i = row * cols + col;
            let term1 = b.mul(scales[row], effective[col]);
            let term2 = b.mul(c, x[i]);
            b.zero(vec![
                (gx[i], B::one()),
                (term1, -B::one()),
                (term2, wide::pow2::<B>(-(p.n_col as i32))),
            ]);
        }
        rows.push(RowWires {
            sum_squares: ss,
            mean_square_magnitude: s,
            scale_magnitude: rm_wire,
            dot,
        });
    }
    if profile.trainable_gains {
        for col in 0..cols {
            let mut terms = vec![];
            for row in 0..profile.rows {
                let i = row * cols + col;
                let base = b.mul(x[i], scales[row]);
                terms.push(b.mul(gy[i], base))
            }
            let mut relation = terms.into_iter().map(|w| (w, B::one())).collect::<Vec<_>>();
            relation.push((groups[6].1[col], -B::one()));
            b.zero(relation)
        }
    }
    Ok(Compiled {
        circuit: b.c,
        groups,
        row_wires: rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Profile {
        Profile {
            rows: 2,
            params: RmsNormParams {
                n_col: 1,
                in_frac: 0,
                r_frac: 12,
                eps_magnitude: 1,
                accuracy_bits: 8,
            },
            trainable_gains: false,
        }
    }
    fn witness(p: &Profile, x: &[B], gy: &[B], gain: Option<&[B]>) -> Vec<Vec<B>> {
        let cols = 1usize << p.params.n_col;
        let mut r = vec![];
        for row in 0..p.rows {
            let ss = x[row * cols..(row + 1) * cols]
                .iter()
                .map(|v| *v * *v)
                .sum::<B>();
            let s = ss * wide::pow2::<B>(-(p.params.n_col as i32))
                + wide::fixed_point_to_field::<B>(false, 1, p.params.ms_frac());
            let (_, m) =
                wide::decompose_exact_dyadic(s, p.params.ms_frac(), p.params.s_mag_bits::<B>())
                    .unwrap();
            let real = m as f64 * 2f64.powi(-(p.params.ms_frac() as i32));
            let rm = (2f64.powi(p.params.r_frac as i32) / real.sqrt()).round() as u64;
            assert!(p.params.check_rsqrt_at(s, rm, p.params.ms_frac()));
            r.push(wide::fixed_point_to_field::<B>(false, rm, p.params.r_frac));
        }
        let mut y = vec![B::zero(); x.len()];
        let mut gx = y.clone();
        let mut gg = vec![B::zero(); cols];
        for row in 0..p.rows {
            let effective = (0..cols)
                .map(|c| gy[row * cols + c] * gain.map_or(B::one(), |g| g[c]))
                .collect::<Vec<_>>();
            let dot = (0..cols)
                .map(|c| effective[c] * x[row * cols + c])
                .sum::<B>();
            let scale = r[row] * r[row] * r[row] * wide::pow2::<B>(-(p.params.n_col as i32)) * dot;
            for c in 0..cols {
                let i = row * cols + c;
                y[i] = x[i] * r[row] * gain.map_or(B::one(), |g| g[c]);
                gx[i] = r[row] * effective[c] - scale * x[i];
                gg[c] += gy[i] * x[i] * r[row]
            }
        }
        let mut out = vec![x.to_vec(), r, y, gy.to_vec(), gx];
        if let Some(g) = gain {
            out.extend([g.to_vec(), gg])
        }
        out
    }
    #[test]
    fn norm_forward_backward_matches_original_accuracy_band() {
        let p = profile();
        let v = witness(
            &p,
            &[B::from(1u64), B::from(2u64), -B::from(3u64), B::from(4u64)],
            &[B::from(2u64); 4],
            None,
        );
        let c = compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        c.circuit.check().unwrap();
    }
    #[test]
    fn norm_rejects_forged_scale_output_and_backward() {
        let p = profile();
        let v = witness(&p, &[B::from(1u64); 4], &[B::from(2u64); 4], None);
        for role in [1usize, 2, 4] {
            let mut forged = v.clone();
            forged[role][0] += B::one();
            let c = compile(&p, &forged.iter().map(Vec::as_slice).collect::<Vec<_>>());
            assert!(c.is_err() || c.unwrap().circuit.check().is_err());
        }
    }
    #[test]
    fn norm_topology_independent_of_all_private_values() {
        let p = profile();
        let v = witness(&p, &[B::from(1u64); 4], &[B::from(2u64); 4], None);
        let real = compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        let z = p
            .lengths()
            .unwrap()
            .into_iter()
            .map(|n| vec![B::zero(); n])
            .collect::<Vec<_>>();
        let dummy = compile(&p, &z.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        assert_eq!(real.circuit.program, dummy.circuit.program);
        assert!(dummy.circuit.check().is_err());
    }
    #[test]
    fn norm_optional_gains_have_combined_backward_and_parameter_gradient() {
        let mut p = profile();
        p.trainable_gains = true;
        let g = [B::from(2u64), B::from(3u64)];
        let mut v = witness(&p, &[B::from(1u64); 4], &[B::from(2u64); 4], Some(&g));
        compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap()
            .circuit
            .check()
            .unwrap();
        v[6][0] += B::one();
        assert!(
            compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>())
                .unwrap()
                .circuit
                .check()
                .is_err()
        );
    }
    #[test]
    fn norm_signed_fractional_gains_use_the_same_private_column_in_both_passes() {
        let mut p = profile();
        p.trainable_gains = true;
        let half = wide::pow2::<B>(-1);
        let gain = [B::from(3u64) * half, -B::from(2u64)];
        let x = [B::one(), B::from(2u64), -B::from(3u64), B::from(4u64)];
        let gy = [B::from(2u64), -B::one(), B::from(3u64), B::from(5u64)];
        let v = witness(&p, &x, &gy, Some(&gain));
        let r0 = v[1][0];
        let r1 = v[1][1];
        // Explicit expectations distinguish both columns and both rows, and
        // exercise a negative gain and a gain outside the integer grid.
        assert_eq!(
            v[2],
            vec![
                B::from(3u64) * half * r0,
                -B::from(4u64) * r0,
                -B::from(9u64) * half * r1,
                -B::from(8u64) * r1,
            ]
        );
        // dot(gamma*gy,x) is 7 in row 0 and -107/2 in row 1.
        let c0 = r0 * r0 * r0 * B::from(7u64) * half;
        let c1 = -r1 * r1 * r1 * B::from(107u64) * half * half;
        assert_eq!(
            v[4],
            vec![
                B::from(3u64) * r0 - c0,
                B::from(2u64) * r0 - B::from(2u64) * c0,
                B::from(9u64) * half * r1 + B::from(3u64) * c1,
                -B::from(10u64) * r1 - B::from(4u64) * c1,
            ]
        );
        // dL/dgamma sums the ungained normalized inputs across rows. It must
        // not multiply by gamma again and must not mix columns.
        assert_eq!(
            v[6],
            vec![
                B::from(2u64) * r0 - B::from(9u64) * r1,
                -B::from(2u64) * r0 + B::from(20u64) * r1,
            ]
        );
        let c = compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        c.circuit.check().unwrap();
        for role in [2usize, 4, 5, 6] {
            for &wire in &c.groups[role].1 {
                let mut changed = c.circuit.clone();
                changed.witness[wire] += B::one();
                assert!(
                    changed.check().is_err(),
                    "unconstrained gain relation role {role}"
                );
            }
        }
        let zeros = p
            .lengths()
            .unwrap()
            .into_iter()
            .map(|n| vec![B::zero(); n])
            .collect::<Vec<_>>();
        let dummy = compile(&p, &zeros.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        assert_eq!(c.circuit.program, dummy.circuit.program);
        assert_eq!(c.groups, dummy.groups);
        assert!(dummy.circuit.check().is_err());
    }
    #[test]
    fn norm_private_statistics_and_scale_magnitudes_are_constrained() {
        let p = profile();
        let v = witness(&p, &[B::from(1u64); 4], &[B::from(2u64); 4], None);
        let c = compile(&p, &v.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        for w in [
            c.row_wires[0].sum_squares,
            c.row_wires[0].mean_square_magnitude,
            c.row_wires[0].scale_magnitude,
            c.row_wires[0].dot,
        ] {
            let mut bad = c.circuit.clone();
            bad.witness[w] += B::one();
            assert!(bad.check().is_err())
        }
    }
    #[test]
    fn norm_profile_checks_refuse_vacuous_accuracy_and_overflow() {
        let mut p = profile();
        p.params.accuracy_bits = 0;
        assert!(p.validate().is_err());
        p = profile();
        p.params.in_frac = 30;
        assert!(p.validate().is_err());
        p = profile();
        p.params.r_frac = 63;
        assert!(p.validate().is_err());
        p = profile();
        p.params.eps_magnitude = 0;
        assert!(p.validate().is_err());
    }
}
