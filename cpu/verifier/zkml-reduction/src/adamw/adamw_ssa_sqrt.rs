//! Exact arithmetic binary32 square-root certificates.
//! The checked normalized residuals enforce nearest-even rounding.

use crate::adamw_ssa::{Circuit, Linear, Wire, WordWires};
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, PrimeField};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactError {
    Shape,
}

/// Return (normalized mantissa, unbiased exponent, zero). Zero has canonical
/// dummy M=2^23,e=0; its original sign is handled by the circuit separately.
fn normalize(raw: u32) -> Result<(u32, i32, bool), CompactError> {
    let exponent = (raw >> 23) & 255;
    let fraction = raw & 0x007fffff;
    if exponent == 255 || (raw >> 31 != 0 && (exponent != 0 || fraction != 0)) {
        return Err(CompactError::Shape);
    }
    if exponent != 0 {
        return Ok(((1 << 23) | fraction, exponent as i32 - 127, false));
    }
    if fraction == 0 {
        return Ok((1 << 23, 0, true));
    }
    let k = 31 - fraction.leading_zeros();
    Ok((fraction << (23 - k), k as i32 - 149, false))
}

struct Builder<'a> {
    c: &'a mut Circuit,
    zero: Wire,
}
impl<'a> Builder<'a> {
    fn new(c: &'a mut Circuit) -> Self {
        let zero = 1;
        Self { c, zero }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.allocate(v)
    }
    fn value(&self, w: Wire) -> u64 {
        self.c.witness[w].into_bigint().0[0]
    }

    fn linear(&mut self, l: Linear) -> Wire {
        self.c.linear_sum(l)
    }
    fn equal(&mut self, a: Wire, b: Wire) {
        self.c.assert_equal(a, b);
    }
    fn zero(&mut self, w: Wire) {
        self.equal(w, self.zero);
    }
    fn boolean(&mut self, v: bool) -> Wire {
        let w = self.alloc(B::from(v as u64));
        self.c.assert_boolean(w);
        w
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        self.c.product(a, b)
    }
    fn not(&mut self, a: Wire) -> Wire {
        self.linear(vec![(0, B::one()), (a, -B::one())])
    }
    fn packed(bits: &[Wire]) -> Linear {
        bits.iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect()
    }
    fn bits(&mut self, value: u64, n: usize) -> (Wire, Vec<Wire>) {
        let bits: Vec<_> = (0..n)
            .map(|i| self.boolean((value >> i) & 1 != 0))
            .collect();
        let packed = self.linear(Self::packed(&bits));
        (packed, bits)
    }
}

/// Append the exact rounded square-root relation. The enclosing compiler must
/// tie both raw words to their 32 Boolean bits and authenticate wire zero as one.
pub fn append_compact_sqrt(
    c: &mut Circuit,
    a: &WordWires,
    y: &WordWires,
) -> Result<(), CompactError> {
    if a.raw >= c.witness.len()
        || y.raw >= c.witness.len()
        || a.bits.iter().chain(&y.bits).any(|&w| w >= c.witness.len())
    {
        return Err(CompactError::Shape);
    }
    let raw = c.witness[a.raw].into_bigint().0[0] as u32;
    let unsigned = raw & 0x7fffffff;
    // Forbidden inputs still generate a constraint set for rejection tests;
    // the explicit finite/sign constraints below reject these assignments.
    let (m, e) = if unsigned >> 23 == 255 {
        ((1 << 23) | (unsigned & 0x7fffff), 128)
    } else {
        let (m, e, _) = normalize(unsigned)?;
        (m, e)
    };
    let mut b = Builder::new(c);
    let abits = a.bits;
    let ybits = y.bits;
    let mut exp_zero = 0;
    for &bit in &abits[23..31] {
        let not = b.not(bit);
        exp_zero = b.mul(exp_zero, not);
    }
    let normal = b.not(exp_zero);
    let mut all_exp = 0;
    for &bit in &abits[23..31] {
        all_exp = b.mul(all_exp, bit);
    }
    b.zero(all_exp);
    let mut top = [0; 23];
    let mut none = 0;
    for i in (0..23).rev() {
        let t = b.mul(none, abits[i]);
        top[i] = b.mul(t, exp_zero);
        let not = b.not(abits[i]);
        none = b.mul(none, not);
    }
    let zero = b.mul(exp_zero, none);
    let nonzero = b.not(zero);
    let negative = b.mul(abits[31], nonzero);
    b.zero(negative);
    let (mw, mbits) = b.bits(m as u64, 24);
    b.equal(mbits[23], 0);
    let mut normal_eq = vec![(mw, B::one()), (0, -B::from(1u64 << 23))];
    normal_eq.extend(
        Builder::packed(&abits[..23])
            .into_iter()
            .map(|(w, c)| (w, -c)),
    );
    {
        let left_value = b.c.linear_sum(vec![(normal, B::one())]);
        let right_value = b.c.linear_sum(normal_eq);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    for (i, &selector) in top.iter().enumerate() {
        let mut eq = vec![(mw, B::one())];
        eq.extend(
            Builder::packed(&abits[..23])
                .into_iter()
                .map(|(w, c)| (w, -c * B::from(1u64 << (23 - i)))),
        );
        {
            let left_value = b.c.linear_sum(vec![(selector, B::one())]);
            let right_value = b.c.linear_sum(eq);
            let product = b.c.product(left_value, right_value);
            let expected = b.c.linear_sum(vec![]);
            b.c.assert_equal(product, expected);
        }
    }
    {
        let left_value = b.c.linear_sum(vec![(zero, B::one())]);
        let right_value =
            b.c.linear_sum(vec![(mw, B::one()), (0, -B::from(1u64 << 23))]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let (eshift, _) = b.bits((e + 149) as u64, 9);
    let exp = b.linear(Builder::packed(&abits[23..31]));
    let ep22 = b.linear(vec![(exp, B::one()), (0, B::from(22u64))]);
    let normal_e = b.mul(normal, ep22);
    let mut rhs = vec![(normal_e, B::one()), (zero, B::from(149u64))];
    rhs.extend(top.iter().enumerate().map(|(i, &w)| (w, B::from(i as u64))));
    let e_expected = b.linear(rhs);
    b.equal(eshift, e_expected);
    let (qb, _) = b.bits((e.div_euclid(2) + 75) as u64, 8);
    let parity = b.boolean(e.rem_euclid(2) != 0);
    let ep1 = b.linear(vec![(eshift, B::one()), (0, B::one())]);
    let q2p = b.linear(vec![(qb, B::from(2u64)), (parity, B::one())]);
    b.equal(ep1, q2p);
    let out_exp = b.linear(Builder::packed(&ybits[23..31]));
    {
        let left_value = b.c.linear_sum(vec![(nonzero, B::one())]);
        let right_value = b.c.linear_sum(vec![
            (out_exp, B::one()),
            (qb, -B::one()),
            (0, -B::from(52u64)),
        ]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    for &bit in &ybits[..31] {
        {
            let left_value = b.c.linear_sum(vec![(zero, B::one())]);
            let right_value = b.c.linear_sum(vec![(bit, B::one())]);
            let product = b.c.product(left_value, right_value);
            let expected = b.c.linear_sum(vec![]);
            b.c.assert_equal(product, expected);
        }
    }
    b.equal(ybits[31], abits[31]);

    let mut rbits = ybits[..23].to_vec();
    rbits.push(0); // wire0 is the constant1.
    let r = b.linear(Builder::packed(&rbits));
    let u_value = (m as u64) << (23 + e.rem_euclid(2));
    let u = b.alloc(B::from(u_value));
    {
        let left_value = b.c.linear_sum(vec![(mw, B::one())]);
        let right_value = b.c.linear_sum(vec![
            (0, B::from(1u64 << 23)),
            (parity, B::from(1u64 << 23)),
        ]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![(u, B::one())]);
        b.c.assert_equal(product, expected);
    }

    let square = b.mul(r, r);
    // Range bit assignments may truncate a negative/overlarge proposed integer;
    // the independent linear ties below then fail. Host truncation is not proof.
    let square_value = b.value(square) as i128;
    let rv = b.value(r) as i128;
    let l_value = u_value as i128 - square_value + rv - 1;
    let h_value = square_value + rv - u_value as i128;
    let (l, _) = b.bits(l_value as u64, 25);
    let (h, _) = b.bits(h_value as u64, 25);
    let le = b.linear(vec![
        (u, B::one()),
        (square, -B::one()),
        (r, B::one()),
        (0, -B::one()),
    ]);
    b.equal(l, le);
    let he = b.linear(vec![(square, B::one()), (r, B::one()), (u, -B::one())]);
    b.equal(h, he);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_ssa::{LinearGate, Program};
    use ark_ff::Zero;
    fn blank() -> Circuit {
        let mut program = Program::empty(2);
        program.linear.push(LinearGate {
            left: 0,
            right: 0,
            out: 1,
            ca: B::zero(),
            cb: B::zero(),
            constant: B::zero(),
        });
        Circuit {
            witness: vec![B::one(), B::zero()],
            program,
            inputs: vec![],
            outputs: vec![],
        }
    }
    fn word(c: &mut Circuit, raw: u32) -> WordWires {
        let mut b = Builder::new(c);
        let (w, bits) = b.bits(raw as u64, 32);
        WordWires {
            raw: w,
            bits: bits.try_into().unwrap(),
        }
    }
    fn compact(raw: u32, result: u32) -> Circuit {
        let mut c = blank();
        let a = word(&mut c, raw);
        let y = word(&mut c, result);
        append_compact_sqrt(&mut c, &a, &y).unwrap();
        c
    }
    #[test]
    fn compact_exact_finite_domain_and_rejections() {
        let mut topology = None;
        for raw in [
            0, 0x80000000, 1, 2, 3, 0x007fffff, 0x00800000, 0x3f800000, 0x40000000, 0x40800000,
            0x7f7fffff,
        ] {
            let result = crate::adamw_ssa::reference::f32_sqrt(raw).unwrap();
            let c = compact(raw, result);
            c.check().unwrap();
            if let Some(expected) = &topology {
                assert_eq!(&c.program, expected);
            } else {
                topology = Some(c.program.clone());
            }
            let c = compact(raw, result ^ 1);
            assert!(c.check().is_err());
            let c = compact(raw, result ^ 0x80000000);
            assert!(c.check().is_err());
        }
        for raw in [0xbf800000, 0x80000001, 0x7f800000, 0x7fc00000] {
            let c = compact(raw, 0);
            assert!(c.check().is_err());
        }
    }
}
