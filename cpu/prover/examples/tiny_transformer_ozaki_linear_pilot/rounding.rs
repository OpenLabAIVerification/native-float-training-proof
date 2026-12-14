//! Integer-only IEEE rounding and exact error magnitudes. No f64 conversion.

pub fn finite(bits: u32) -> bool {
    bits & 0x7f80_0000 != 0x7f80_0000
}
pub fn flush(bits: u32) -> u32 {
    if bits & 0x7f80_0000 == 0 {
        bits & 0x8000_0000
    } else {
        bits
    }
}
fn right_rne(magnitude: u128, shift: u32) -> u128 {
    if shift == 0 {
        return magnitude;
    }
    if shift > 128 {
        return 0;
    }
    if shift == 128 {
        return u128::from(magnitude > (1u128 << 127));
    }
    let kept = magnitude >> shift;
    let remainder = magnitude & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    kept + u128::from(remainder > half || (remainder == half && kept & 1 != 0))
}
/// RNE of numerator * 2^-scale. Exact cancellation is assigned +0; a negative
/// nonzero number rounded to zero retains its sign. The inputs never use f64.
pub fn dyadic_to_fp32(numerator: i128, scale: u32) -> Result<u32, String> {
    if numerator == 0 {
        return Ok(0);
    }
    let sign = if numerator < 0 { 0x8000_0000 } else { 0 };
    let magnitude = numerator.unsigned_abs();
    let bits = 128 - magnitude.leading_zeros();
    let mut exponent = i64::from(bits) - 1 - i64::from(scale);
    if exponent > 127 {
        return Err("exact dyadic overflows finite FP32".into());
    }
    if exponent >= -126 {
        let mut significand = if bits > 24 {
            right_rne(magnitude, bits - 24)
        } else {
            magnitude << (24 - bits)
        };
        if significand == 1 << 24 {
            significand >>= 1;
            exponent += 1;
        }
        if exponent > 127 {
            return Err("rounded dyadic overflows finite FP32".into());
        }
        Ok(sign | (((exponent + 127) as u32) << 23) | ((significand as u32) & 0x7f_ffff))
    } else {
        let significand = if scale > 149 {
            right_rne(magnitude, scale - 149)
        } else {
            magnitude
                .checked_shl(149 - scale)
                .ok_or("dyadic subnormal shift")?
        };
        if significand > 1 << 23 {
            return Err("dyadic subnormal range".into());
        }
        Ok(sign | significand as u32)
    }
}
pub fn bf16_rne(raw: u32) -> Result<u32, String> {
    if !finite(raw) {
        return Err("BF16 source must be finite".into());
    }
    let high = raw >> 16;
    let low = raw & 0xffff;
    let rounded = (high + u32::from(low > 0x8000 || (low == 0x8000 && high & 1 != 0))) << 16;
    if !finite(rounded) {
        return Err("BF16 overflow".into());
    }
    Ok(rounded)
}
/// Canonical FP32 bits -> exact signed integer on a caller-known dyadic grid.
pub fn to_grid(raw: u32, scale: u32) -> Result<i128, String> {
    if !finite(raw) {
        return Err("nonfinite dyadic operand".into());
    }
    let exponent = (raw >> 23) & 255;
    let fraction = raw & 0x7f_ffff;
    let (significand, power) = if exponent == 0 {
        (fraction, -149i64)
    } else {
        ((1 << 23) | fraction, i64::from(exponent) - 150)
    };
    if significand == 0 {
        return Ok(0);
    }
    let shift = power + i64::from(scale);
    let value = if shift >= 0 {
        let left: u32 = shift.try_into().map_err(|_| "grid shift")?;
        // checked_shl alone checks only the shift amount, not discarded high
        // bits. Check the complete positive-i128 magnitude before shifting.
        if left >= 128 || u128::from(significand) > (i128::MAX as u128 >> left) {
            return Err("dyadic integer range".into());
        }
        u128::from(significand) << left
    } else {
        let right: u32 = (-shift).try_into().map_err(|_| "grid shift")?;
        if right >= 128 || u128::from(significand) & ((1u128 << right) - 1) != 0 {
            return Err("operand is off the known dyadic grid".into());
        }
        u128::from(significand) >> right
    };
    Ok(if raw >> 31 != 0 {
        -(value as i128)
    } else {
        value as i128
    })
}

/// Every finite binary32 word is an integer in units 2^-149, of at most277
/// bits. Five limbs hold the exact difference, even for opposite maxfinites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ErrorMagnitude(pub [u64; 5]); // big-endian for ordinary ordering
impl ErrorMagnitude {
    fn magnitude(raw: u32) -> Self {
        let exponent = (raw >> 23) & 255;
        let value = u64::from(raw & 0x7f_ffff) | if exponent == 0 { 0 } else { 1 << 23 };
        let shift = exponent.saturating_sub(1) as usize;
        let mut out = [0; 5];
        out[4 - shift / 64] = value << (shift % 64);
        if shift % 64 != 0 && shift / 64 + 1 < 5 {
            out[3 - shift / 64] = value >> (64 - shift % 64);
        }
        Self(out)
    }
    pub fn difference(a: u32, b: u32) -> Self {
        debug_assert!(finite(a) && finite(b));
        let mut x = Self::magnitude(a);
        let mut y = Self::magnitude(b);
        if x < y {
            std::mem::swap(&mut x, &mut y);
        }
        let mut out = [0; 5];
        if (a ^ b) >> 31 != 0 {
            let mut carry = 0u128;
            for i in (0..5).rev() {
                let sum = u128::from(x.0[i]) + u128::from(y.0[i]) + carry;
                out[i] = sum as u64;
                carry = sum >> 64;
            }
            debug_assert_eq!(carry, 0);
        } else {
            let mut borrow = false;
            for i in (0..5).rev() {
                let (value, b1) = x.0[i].overflowing_sub(y.0[i]);
                let (value, b2) = value.overflowing_sub(u64::from(borrow));
                out[i] = value;
                borrow = b1 || b2;
            }
            debug_assert!(!borrow);
        }
        Self(out)
    }
    pub fn hex(self) -> String {
        let s = self
            .0
            .iter()
            .map(|v| format!("{v:016x}"))
            .collect::<String>();
        format!(
            "0x{}",
            if s.trim_start_matches('0').is_empty() {
                "0"
            } else {
                s.trim_start_matches('0')
            }
        )
    }
}
