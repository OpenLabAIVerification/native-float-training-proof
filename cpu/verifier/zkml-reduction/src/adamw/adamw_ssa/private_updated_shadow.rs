//! Constrained initial/updated FP32-master to repository shadow conversions.
//!
//! Matrix proxies are the exact dyadic value of a saturated max-480,
//! half-away E4M3-like shadow, never an assertion that the proxy equals the
//! unquantized optimizer master. Gain proxies use separately versioned RNE
//! quantization to the F20 grid, with |master| < 2048. Raw masters remain FP32
//! in AdamW. The same gadgets now bind W0 as well as W1/W2; an initial proxy is
//! not inferred merely because a later update has a conversion proof. Returned
//! proxy fields are numerical dyadics (1.0 maps to field one), not scaled F40
//! integers. All conversions are private; these gadgets are not proof systems.

use super::{B, Builder, Circuit, CircuitError, RangeMode, Wire, WordWires};
use ark_ff::{Field, One, PrimeField};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpdatedFp8Value {
    pub code: u8,
    pub field_word: u64,
}

#[derive(Clone, Debug)]
pub struct UpdatedShadowWires {
    pub raw: WordWires,
    pub proxy_field: Wire,
    pub code: Option<Wire>,
    pub magnitude: Wire,
    pub selectors: Vec<Wire>,
}

fn builder(circuit: &Circuit) -> Result<Builder, CircuitError> {
    if circuit.witness.first() != Some(&B::one()) {
        return Err(CircuitError::Shape);
    }
    Ok(Builder {
        c: circuit.clone(),
        constants: HashMap::from([(1, 0)]),
        decoded: HashMap::new(),
        range_mode: RangeMode::ByteLookupGkr,
    })
}

fn fp8_magnitudes_f20() -> [u64; 128] {
    std::array::from_fn(|j| {
        let q = crate::fp8::Fp8 {
            sign: false,
            exp: (j >> 3) as u8,
            mantissa: (j & 7) as u8,
        };
        let (_, m, e) = q.dyadic();
        (m as u64) << (20 + e) as u32
    })
}

/// Exact positive binary32 encoding of an F20 integer dyadic. Every midpoint
/// needed below has <=5 significant bits and is exactly representable.
fn exact_positive_f20_bits(m: u64) -> u32 {
    if m == 0 {
        return 0;
    }
    let msb = 63 - m.leading_zeros();
    let exponent = msb as i32 - 20;
    let significand = if msb <= 23 {
        m << (23 - msb)
    } else {
        m >> (msb - 23)
    };
    (((exponent + 127) as u32) << 23) | (significand as u32 & 0x7f_ffff)
}

fn fp8_intervals() -> ([u32; 128], [u32; 128]) {
    let magnitudes = fp8_magnitudes_f20();
    let lower = std::array::from_fn(|j| {
        if j == 0 {
            0
        } else {
            exact_positive_f20_bits((magnitudes[j - 1] + magnitudes[j]) / 2)
        }
    });
    let upper = std::array::from_fn(|j| {
        if j == 127 {
            0x7f7f_ffff
        } else {
            lower[j + 1] - 1
        }
    });
    (lower, upper)
}

/// Integer-only witness helper. All finite binary32 inputs are supported;
/// infinities/NaNs are rejected. Both signed input zeros map to +zero, while a
/// negative nonzero value rounding to zero retains the FP8 negative-zero code.
pub fn updated_fp8_shadow(raw: u32) -> Result<UpdatedFp8Value, CircuitError> {
    let abs = raw & 0x7fff_ffff;
    if abs > 0x7f7f_ffff {
        return Err(CircuitError::Arithmetic(
            "updated FP8 requires finite master",
        ));
    }
    let (lower, _) = fp8_intervals();
    let j = lower
        .partition_point(|&threshold| threshold <= abs)
        .saturating_sub(1);
    let sign = raw >> 31 != 0 && abs != 0;
    let magnitude = B::from(fp8_magnitudes_f20()[j]) * B::from(1u64 << 20).inverse().unwrap();
    Ok(UpdatedFp8Value {
        code: j as u8 | if sign { 128 } else { 0 },
        field_word: (if sign { -magnitude } else { magnitude }).into_bigint().0[0],
    })
}

/// Integer-only RNE-to-F20 helper, with finite |x|<2048. This is a gain
/// execution proxy, not the raw master used by the next optimizer update.
pub fn updated_gain_proxy(raw: u32) -> Result<u64, CircuitError> {
    let exp = (raw >> 23) & 255;
    if exp > 137 {
        return Err(CircuitError::Arithmetic(
            "updated gain master outside |x|<2048",
        ));
    }
    let m = (raw & 0x7f_ffff) | (1 << 23);
    let magnitude = if exp <= 105 {
        0
    } else if exp <= 130 {
        let shift = 130 - exp;
        if shift == 0 {
            m as u64
        } else {
            let q = m >> shift;
            let r = m & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            (q + u32::from(r > half || (r == half && q & 1 == 1))) as u64
        }
    } else {
        (m as u64) << (exp - 130)
    };
    let value = B::from(magnitude) * B::from(1u64 << 20).inverse().unwrap();
    Ok((if raw >> 31 != 0 { -value } else { value })
        .into_bigint()
        .0[0])
}

fn linked_word(b: &mut Builder, raw: &WordWires) -> Result<(), CircuitError> {
    if raw.raw >= b.c.witness.len() || raw.bits.iter().any(|&w| w >= b.c.witness.len()) {
        return Err(CircuitError::Shape);
    }
    Ok(())
}

/// Exact interval constraints in positive binary32 encoding order. Every
/// difference and slack is bounded below 2^33, so field wrap cannot fake an
/// inequality. `raw` must be a constrained WordWires from the optimizer.
pub fn append_updated_fp8(
    circuit: &mut Circuit,
    raw: &WordWires,
    expected_code: u8,
    expected_proxy_field: u64,
) -> Result<UpdatedShadowWires, CircuitError> {
    let mut b = builder(circuit)?;
    let output = append_updated_fp8_builder(&mut b, raw, expected_code, expected_proxy_field)?;
    *circuit = b.c;
    Ok(output)
}

pub(super) fn append_updated_fp8_builder(
    b: &mut Builder,
    raw: &WordWires,
    expected_code: u8,
    expected_proxy_field: u64,
) -> Result<UpdatedShadowWires, CircuitError> {
    if expected_proxy_field >= super::native_numeric::GOLDILOCKS_MODULUS {
        return Err(CircuitError::Arithmetic("updated FP8 noncanonical proxy"));
    }
    linked_word(b, raw)?;
    let raw_value = b.value(raw.raw) as u32;
    let abs_value = raw_value & 0x7fff_ffff;
    let abs = b.linear(
        raw.bits[..31]
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    );
    let (code, code_bits) = b.bits(expected_code as u64, 8);
    let is_zero = b.is_zero(abs);
    let one = b.constant(1);
    let nonzero = b.linear(vec![(one, B::one()), (is_zero, -B::one())]);
    let expected_sign = b.mul(raw.bits[31], nonzero);
    b.equal(code_bits[7], expected_sign);
    let selectors: Vec<_> = (0..128)
        .map(|j| b.boolean(j == (expected_code & 127) as usize))
        .collect();
    let mut sum = selectors.iter().map(|&w| (w, B::one())).collect::<Vec<_>>();
    sum.push((0, -B::one()));
    {
        let left_value = b.c.linear_sum(sum);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let selected_code = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &w)| (w, B::from(j as u64)))
            .collect(),
    );
    {
        let left_value = b.c.linear_sum(vec![
            (selected_code, B::one()),
            (expected_sign, B::from(128u64)),
            (code, -B::one()),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let (lower, upper) = fp8_intervals();
    let lo = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &w)| (w, B::from(lower[j] as u64)))
            .collect(),
    );
    let hi = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &w)| (w, B::from(upper[j] as u64)))
            .collect(),
    );
    let j = (expected_code & 127) as usize;
    let lower_slack = b.bits(abs_value.wrapping_sub(lower[j]) as u64, 32).0;
    let upper_slack = b.bits(upper[j].wrapping_sub(abs_value) as u64, 32).0;
    {
        let left_value = b.c.linear_sum(vec![
            (abs, B::one()),
            (lo, -B::one()),
            (lower_slack, -B::one()),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    {
        let left_value = b.c.linear_sum(vec![
            (hi, B::one()),
            (abs, -B::one()),
            (upper_slack, -B::one()),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let mag_rows = fp8_magnitudes_f20();
    let magnitude = b.linear(
        selectors
            .iter()
            .enumerate()
            .map(|(j, &w)| (w, B::from(mag_rows[j])))
            .collect(),
    );
    let proxy_field = b.alloc(B::from(expected_proxy_field));
    {
        let left_value =
            b.c.linear_sum(vec![(0, B::one()), (expected_sign, -B::from(2u64))]);
        let right_value =
            b.c.linear_sum(vec![(magnitude, B::from(1u64 << 20).inverse().unwrap())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![(proxy_field, B::one())]);
        b.c.assert_equal(product, expected);
    }
    Ok(UpdatedShadowWires {
        raw: raw.clone(),
        proxy_field,
        code: Some(code),
        magnitude,
        selectors,
    })
}

/// RNE integer intervals for the bounded gain grid. q<=2^31 and each branch's
/// scaled product<=2^56; 28-bit interval slack cannot admit a Goldilocks wrap.
pub fn append_updated_gain(
    circuit: &mut Circuit,
    raw: &WordWires,
    expected_proxy_field: u64,
) -> Result<UpdatedShadowWires, CircuitError> {
    let mut b = builder(circuit)?;
    let output = append_updated_gain_builder(&mut b, raw, expected_proxy_field)?;
    *circuit = b.c;
    Ok(output)
}

pub(super) fn append_updated_gain_builder(
    b: &mut Builder,
    raw: &WordWires,
    expected_proxy_field: u64,
) -> Result<UpdatedShadowWires, CircuitError> {
    linked_word(b, raw)?;
    let raw_value = b.value(raw.raw) as u32;
    let exp_value = (raw_value >> 23) & 255;
    let exp = b.linear(
        raw.bits[23..31]
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, B::from(1u64 << i)))
            .collect(),
    );
    let m_value = ((raw_value & 0x7f_ffff) | (1 << 23)) as u64;
    let m = b.linear(
        std::iter::once((0, B::from(1u64 << 23)))
            .chain(
                raw.bits[..23]
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (w, B::from(1u64 << i))),
            )
            .collect(),
    );
    let expected = super::native_numeric::decode_public_dyadic(expected_proxy_field, 20)?;
    let q_value = expected.magnitude;
    let (magnitude, q_bits) = b.bits(q_value, 31);
    let selectors: Vec<_> = std::iter::once(b.boolean(exp_value <= 105))
        .chain((106..=137).map(|e| b.boolean(exp_value == e)))
        .collect();
    let mut sum = selectors.iter().map(|&w| (w, B::one())).collect::<Vec<_>>();
    sum.push((0, -B::one()));
    {
        let left_value = b.c.linear_sum(sum);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let low_value = exp_value.min(105);
    let low_exp = b.bits(low_value as u64, 7).0;
    let low_slack = b.bits((105 - low_value) as u64, 7).0;
    {
        let left_value = b.c.linear_sum(vec![
            (low_exp, B::one()),
            (low_slack, B::one()),
            (0, -B::from(105u64)),
        ]);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    let low_product = b.mul(low_exp, selectors[0]);
    let mut exp_identity = vec![(low_product, B::one()), (exp, -B::one())];
    exp_identity.extend(
        (106u64..=137)
            .zip(selectors[1..].iter())
            .map(|(e, &w)| (w, B::from(e))),
    );
    {
        let left_value = b.c.linear_sum(exp_identity);
        let product = left_value;
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    {
        let left_value = b.c.linear_sum(vec![(magnitude, B::one())]);
        let right_value = b.c.linear_sum(vec![(selectors[0], B::one())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![]);
        b.c.assert_equal(product, expected);
    }
    for e in 106u32..=137 {
        let selector = selectors[(e - 105) as usize];
        if e <= 130 {
            let scale = 1u64 << (130 - e);
            let lower = 2i128 * m_value as i128
                - (2i128 * q_value as i128 - 1) * scale as i128
                - (q_value & 1) as i128;
            let upper = (2i128 * q_value as i128 + 1) * scale as i128
                - (q_value & 1) as i128
                - 2i128 * m_value as i128;
            let lo = b.bits(if e == exp_value { lower as u64 } else { 0 }, 28).0;
            let hi = b.bits(if e == exp_value { upper as u64 } else { 0 }, 28).0;
            {
                let left_value = b.c.linear_sum(vec![
                    (m, B::from(2u64)),
                    (magnitude, -B::from(2 * scale)),
                    (0, B::from(scale)),
                    (q_bits[0], -B::one()),
                    (lo, -B::one()),
                ]);
                let right_value = b.c.linear_sum(vec![(selector, B::one())]);
                let product = b.c.product(left_value, right_value);
                let expected = b.c.linear_sum(vec![]);
                b.c.assert_equal(product, expected);
            }
            {
                let left_value = b.c.linear_sum(vec![
                    (magnitude, B::from(2 * scale)),
                    (0, B::from(scale)),
                    (q_bits[0], -B::one()),
                    (m, -B::from(2u64)),
                    (hi, -B::one()),
                ]);
                let right_value = b.c.linear_sum(vec![(selector, B::one())]);
                let product = b.c.product(left_value, right_value);
                let expected = b.c.linear_sum(vec![]);
                b.c.assert_equal(product, expected);
            }
        } else {
            {
                let left_value = b.c.linear_sum(vec![
                    (magnitude, B::one()),
                    (m, -B::from(1u64 << (e - 130))),
                ]);
                let right_value = b.c.linear_sum(vec![(selector, B::one())]);
                let product = b.c.product(left_value, right_value);
                let expected = b.c.linear_sum(vec![]);
                b.c.assert_equal(product, expected);
            }
        }
    }
    let proxy_field = b.alloc(B::from(expected_proxy_field));
    {
        let left_value =
            b.c.linear_sum(vec![(0, B::one()), (raw.bits[31], -B::from(2u64))]);
        let right_value =
            b.c.linear_sum(vec![(magnitude, B::from(1u64 << 20).inverse().unwrap())]);
        let product = b.c.product(left_value, right_value);
        let expected = b.c.linear_sum(vec![(proxy_field, B::one())]);
        b.c.assert_equal(product, expected);
    }
    Ok(UpdatedShadowWires {
        raw: raw.clone(),
        proxy_field,
        code: None,
        magnitude,
        selectors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn setup(raw: u32) -> (Circuit, WordWires) {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let word = b.word(raw);
        (b.c, word)
    }
    #[test]
    fn fp8_all_midpoints_and_neighbors_match_repository() {
        let (lower, _) = fp8_intervals();
        for threshold in lower.into_iter().skip(1) {
            for abs in [threshold - 1, threshold, threshold + 1] {
                for sign in [0, 0x8000_0000] {
                    let raw = abs | sign;
                    let q = updated_fp8_shadow(raw).unwrap();
                    let expected = crate::fp8::Fp8::quantize(f32::from_bits(raw) as f64);
                    assert_eq!(
                        q.code,
                        (u8::from(expected.sign) << 7) | (expected.exp << 3) | expected.mantissa
                    );
                    let (mut c, w) = setup(raw);
                    append_updated_fp8(&mut c, &w, q.code, q.field_word).unwrap();
                    c.check().unwrap();
                }
            }
        }
    }
    #[test]
    fn fp8_zero_underflow_saturation_and_wrong_code() {
        for raw in [0, 0x8000_0000, 1, 0x8000_0001, 0x7f7f_ffff, 0xff7f_ffff] {
            let q = updated_fp8_shadow(raw).unwrap();
            let (mut c, w) = setup(raw);
            append_updated_fp8(&mut c, &w, q.code, q.field_word).unwrap();
            c.check().unwrap();
        }
        let raw = 0x3f80_1234;
        let q = updated_fp8_shadow(raw).unwrap();
        let (mut c, w) = setup(raw);
        append_updated_fp8(&mut c, &w, q.code ^ 1, q.field_word).unwrap();
        assert!(c.check().is_err());
        for raw in [0x7f80_0000, 0x7fc0_0000] {
            assert!(updated_fp8_shadow(raw).is_err());
            let (mut c, w) = setup(raw);
            append_updated_fp8(&mut c, &w, 127, q.field_word).unwrap();
            assert!(c.check().is_err());
        }
    }
    #[test]
    fn initial_or_updated_fp8_conversion_has_private_value_independent_topology() {
        let mut topology = None;
        for raw in [
            0,
            0x8000_0000,
            1,
            0x8000_0001,
            0x2b00_0000,
            0x3dcc_cccd,
            0xbf80_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
        ] {
            let q = updated_fp8_shadow(raw).unwrap();
            let (mut c, word) = setup(raw);
            let converted = append_updated_fp8(&mut c, &word, q.code, q.field_word).unwrap();
            c.check().unwrap();
            assert_eq!(converted.raw, word);
            assert_eq!(c.witness[converted.proxy_field], B::from(q.field_word));
            if let Some(ref expected) = topology {
                assert_eq!(&c.program, expected);
            } else {
                topology = Some(c.program.clone());
            }
            // Even raw encodings with the same numerical zero proxy remain
            // tied to their exact original bits at the master boundary.
            c.witness[word.raw] += B::one();
            assert!(c.check().is_err());
        }
    }
    #[test]
    fn gain_rne_ties_signed_and_exponent_boundaries() {
        let mut cases = vec![0, 0x8000_0000, 1, 0x8000_0001];
        for e in 104..=138 {
            for mantissa in [0, 1, 0x3f_ffff, 0x40_0000, 0x7f_ffff] {
                for sign in [0, 0x8000_0000] {
                    cases.push(sign | (e << 23) | mantissa);
                }
            }
        }
        for raw in cases {
            let (mut c, w) = setup(raw);
            match updated_gain_proxy(raw) {
                Ok(proxy) => {
                    let host = ((f32::from_bits(raw) as f64) * (1u64 << 20) as f64)
                        .round_ties_even() as i64;
                    let value =
                        B::from(host.unsigned_abs()) * B::from(1u64 << 20).inverse().unwrap();
                    assert_eq!(
                        proxy,
                        (if host < 0 { -value } else { value }).into_bigint().0[0]
                    );
                    append_updated_gain(&mut c, &w, proxy).unwrap();
                    c.check().unwrap();
                }
                Err(_) => {
                    append_updated_gain(&mut c, &w, 0).unwrap();
                    assert!(c.check().is_err());
                }
            }
        }
    }
    #[test]
    fn gain_wrong_rounding_and_wrong_sign_reject() {
        let raw = 0x3f80_0004;
        let proxy = updated_gain_proxy(raw).unwrap();
        let (mut c, w) = setup(raw);
        append_updated_gain(
            &mut c,
            &w,
            (B::from(proxy) + B::from(1u64 << 20).inverse().unwrap())
                .into_bigint()
                .0[0],
        )
        .unwrap();
        assert!(c.check().is_err());
        let (mut c, w) = setup(raw);
        append_updated_gain(&mut c, &w, (-B::from(proxy)).into_bigint().0[0]).unwrap();
        assert!(c.check().is_err());
    }
}
