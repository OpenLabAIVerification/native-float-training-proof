//! Integer-only binary32 arithmetic for a CPU proof-backend experiment.
//! Add/multiply reused from the existing arithmetic core; FMA is new.
//! This module does not define stock H100 kernel evaluation or reduction order.
//!
//! Every operation works on raw bit patterns and uses only integer instructions, so
//! the result does not depend on the host FPU, compiler float lowering, FMA
//! contraction or flush-to-zero modes. Semantics:
//!
//! * round to nearest, ties to even;
//! * gradual underflow (subnormal inputs and outputs are exact IEEE values);
//! * NaN or infinite inputs are rejected, and so is any result that would round to
//!   infinity, so no operation ever produces a non-finite value.

// Witness-only copy from the October20 integer model; constraints are in parent module.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithError {
    /// An operand is NaN or infinite, which is outside the supported domain.
    NonFiniteInput,
    /// The correctly rounded result would be infinite.
    Overflow,
    DivisionByZero,
    NegativeSquareRoot,
}

pub const F32_POS_ZERO: u32 = 0x0000_0000;

const SIGN: u32 = 0x8000_0000;
const EXP_MASK: u32 = 0x7F80_0000;
const FRAC_MASK: u32 = 0x007F_FFFF;
const HIDDEN_BIT: u32 = 0x0080_0000;
/// Exponent of the least significant bit of a subnormal (2^-149).
const MIN_LSB_EXP: i32 = -149;

/// A finite binary32 value `sig * 2^lsb_exp` with `sig` normalised to exactly 24 bits.
#[derive(Clone, Copy)]
enum Unpacked {
    Zero { sign: u32 },
    Finite { sign: u32, sig: u32, lsb_exp: i32 },
}

fn unpack(bits: u32) -> Result<Unpacked, ArithError> {
    let sign = bits & SIGN;
    let exp = (bits & EXP_MASK) >> 23;
    let frac = bits & FRAC_MASK;
    match (exp, frac) {
        (0xFF, _) => Err(ArithError::NonFiniteInput),
        (0, 0) => Ok(Unpacked::Zero { sign }),
        (0, _) => {
            // Subnormal: frac * 2^-149. Shift so bit 23 is set, lowering the exponent to match.
            let k = frac.leading_zeros() - 8;
            Ok(Unpacked::Finite {
                sign,
                sig: frac << k,
                lsb_exp: MIN_LSB_EXP - k as i32,
            })
        }
        _ => Ok(Unpacked::Finite {
            sign,
            sig: frac | HIDDEN_BIT,
            lsb_exp: exp as i32 - 150,
        }),
    }
}

/// Round the positive value `(sig + t) * 2^exp2` to binary32, where `t = 0` when
/// `sticky` is false and `0 < t < 1` when it is true. `sig` must be non-zero, and when
/// `sticky` is set the caller must supply at least two bits below the rounding point.
fn round_pack(sign: u32, sig: u64, exp2: i32, sticky: bool) -> Result<u32, ArithError> {
    debug_assert!(sig != 0);
    let msb = 63 - sig.leading_zeros() as i32;
    // The value lies in [2^e, 2^(e+1)). Normal results keep 24 significant bits;
    // results below 2^-126 are quantised to multiples of 2^-149.
    let e = msb + exp2;
    let mut lsb_exp = core::cmp::max(e - 23, MIN_LSB_EXP);
    let shift = lsb_exp - exp2;

    let mut q = if shift <= 0 {
        debug_assert!(!sticky);
        sig << (-shift) as u32
    } else if shift > 64 {
        // sig + t < 2^64 <= 2^(shift - 1): strictly below half of one output ulp.
        0
    } else {
        let shift = shift as u32;
        let wide = sig as u128;
        let kept = (wide >> shift) as u64;
        let rem = wide & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        let round_up = rem > half || (rem == half && (sticky || kept & 1 == 1));
        kept + round_up as u64
    };

    if q == 1 << 24 {
        // Rounding carried into a new binade.
        q >>= 1;
        lsb_exp += 1;
    }
    if q == 0 {
        return Ok(sign);
    }
    if q < 1 << 23 {
        debug_assert_eq!(lsb_exp, MIN_LSB_EXP);
        return Ok(sign | q as u32);
    }
    let biased = lsb_exp + 150;
    if biased >= 0xFF {
        return Err(ArithError::Overflow);
    }
    Ok(sign | (biased as u32) << 23 | (q as u32 & FRAC_MASK))
}

/// binary32 multiplication, round to nearest even.
pub fn f32_mul(a: u32, b: u32) -> Result<u32, ArithError> {
    let (ua, ub) = (unpack(a)?, unpack(b)?);
    let sign = (a ^ b) & SIGN;
    match (ua, ub) {
        (
            Unpacked::Finite {
                sig: sa,
                lsb_exp: ea,
                ..
            },
            Unpacked::Finite {
                sig: sb,
                lsb_exp: eb,
                ..
            },
        ) => round_pack(sign, sa as u64 * sb as u64, ea + eb, false),
        // A zero operand times any finite value is a zero with the XOR of the signs.
        _ => Ok(sign),
    }
}

/// binary32 addition, round to nearest even. An exact zero sum of non-zero operands is +0.
pub fn f32_add(a: u32, b: u32) -> Result<u32, ArithError> {
    let (ua, ub) = (unpack(a)?, unpack(b)?);
    let (x, y) = match (ua, ub) {
        (Unpacked::Zero { sign: sa }, Unpacked::Zero { sign: sb }) => return Ok(sa & sb),
        (Unpacked::Zero { .. }, _) => return Ok(b),
        (_, Unpacked::Zero { .. }) => return Ok(a),
        (
            Unpacked::Finite {
                sign: sa,
                sig: ma,
                lsb_exp: ea,
            },
            Unpacked::Finite {
                sign: sb,
                sig: mb,
                lsb_exp: eb,
            },
        ) => ((sa, ma, ea), (sb, mb, eb)),
    };
    // Both significands have bit 23 set, so (exponent, significand) orders by magnitude.
    let ((s_big, m_big, e_big), (s_small, m_small, e_small)) = if (x.2, x.1) >= (y.2, y.1) {
        (x, y)
    } else {
        (y, x)
    };

    // Give both operands 32 guard bits, then align the smaller one. Bits shifted past
    // the guard bits (only possible when d > 32) collapse into `sticky`.
    let d = (e_big - e_small) as u32;
    let big = (m_big as u64) << 32;
    let wide_small = (m_small as u64) << 32;
    let (small, sticky) = if d >= 64 {
        (0, true)
    } else {
        (wide_small >> d, wide_small & ((1u64 << d) - 1) != 0)
    };
    let exp2 = e_big - 32;

    if s_big == s_small {
        round_pack(s_big, big + small, exp2, sticky)
    } else {
        // With sticky set the true difference is (big - small - 1) + (1 - t).
        let diff = big - small - sticky as u64;
        if diff == 0 && !sticky {
            return Ok(F32_POS_ZERO);
        }
        round_pack(s_big, diff, exp2, sticky)
    }
}

/// Exact magnitude in units of 2^-298. Every finite binary32 product is a
/// multiple of that unit and is smaller than 2^256. Nine limbs cover 576 bits,
/// exceeding the 554 bits required even after adding a finite binary32 value.
/// This deliberately simple reference does not discard guard or sticky bits
/// before cancellation and does not depend on host floating-point instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactMagnitude([u64; 9]);

impl ExactMagnitude {
    const BASE_EXP: i32 = -298;
    const ZERO: Self = Self([0; 9]);

    fn from_dyadic(significand: u64, exponent: i32) -> Self {
        let mut out = Self::ZERO;
        if significand == 0 {
            return out;
        }
        let shift = (exponent - Self::BASE_EXP) as usize;
        debug_assert!(exponent >= Self::BASE_EXP);
        let (limb, bit) = (shift / 64, shift % 64);
        out.0[limb] = significand << bit;
        if bit != 0 {
            out.0[limb + 1] = significand >> (64 - bit);
        }
        out
    }

    fn compare(&self, other: &Self) -> core::cmp::Ordering {
        for i in (0..9).rev() {
            match self.0[i].cmp(&other.0[i]) {
                core::cmp::Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        core::cmp::Ordering::Equal
    }

    fn add(self, other: Self) -> Self {
        let mut out = Self::ZERO;
        let mut carry = false;
        for i in 0..9 {
            let (sum, first) = self.0[i].overflowing_add(other.0[i]);
            let (sum, second) = sum.overflowing_add(carry as u64);
            out.0[i] = sum;
            carry = first || second;
        }
        debug_assert!(!carry, "finite binary32 FMA must fit the exact accumulator");
        out
    }

    /// Exact subtraction, with self >= other.
    fn subtract(self, other: Self) -> Self {
        debug_assert!(self.compare(&other) != core::cmp::Ordering::Less);
        let mut out = Self::ZERO;
        let mut borrow = false;
        for i in 0..9 {
            let (difference, first) = self.0[i].overflowing_sub(other.0[i]);
            let (difference, second) = difference.overflowing_sub(borrow as u64);
            out.0[i] = difference;
            borrow = first || second;
        }
        debug_assert!(!borrow);
        out
    }

    fn highest_bit(&self) -> Option<usize> {
        for i in (0..9).rev() {
            if self.0[i] != 0 {
                return Some(i * 64 + 63 - self.0[i].leading_zeros() as usize);
            }
        }
        None
    }

    fn bit(&self, index: usize) -> bool {
        (self.0[index / 64] >> (index % 64)) & 1 != 0
    }

    /// Whether any bit strictly below `limit` is set.
    fn any_below(&self, limit: usize) -> bool {
        let (whole, bit) = (limit / 64, limit % 64);
        self.0[..whole].iter().any(|&limb| limb != 0)
            || (bit != 0 && self.0[whole] & ((1u64 << bit) - 1) != 0)
    }

    /// Low 64 bits after an exact right shift.
    fn shifted_low(&self, shift: usize) -> u64 {
        let (limb, bit) = (shift / 64, shift % 64);
        let mut value = self.0[limb] >> bit;
        if bit != 0 && limb + 1 < 9 {
            value |= self.0[limb + 1] << (64 - bit);
        }
        value
    }

    fn round_to_f32(self, sign: u32) -> Result<u32, ArithError> {
        let highest = self
            .highest_bit()
            .expect("rounding magnitude must be nonzero");
        let exponent = highest as i32 + Self::BASE_EXP;
        let mut lsb_exp = core::cmp::max(exponent - 23, MIN_LSB_EXP);
        let shift = (lsb_exp - Self::BASE_EXP) as usize;
        debug_assert!(shift > 0);
        let mut kept = self.shifted_low(shift);
        let guard = self.bit(shift - 1);
        let sticky = self.any_below(shift - 1);
        if guard && (sticky || kept & 1 != 0) {
            kept += 1;
        }
        if kept == 1 << 24 {
            kept >>= 1;
            lsb_exp += 1;
        }
        if kept == 0 {
            return Ok(sign);
        }
        if kept < 1 << 23 {
            debug_assert_eq!(lsb_exp, MIN_LSB_EXP);
            return Ok(sign | kept as u32);
        }
        let biased = lsb_exp + 150;
        if biased >= 255 {
            return Err(ArithError::Overflow);
        }
        Ok(sign | (biased as u32) << 23 | (kept as u32 & FRAC_MASK))
    }
}

/// A non-normalized dyadic: subnormal values retain their raw fraction, so
/// every operand has exponent >= -149 and every product has exponent >= -298.
fn raw_dyadic(bits: u32) -> (u32, u32, i32) {
    let exponent = (bits & EXP_MASK) >> 23;
    if exponent == 0 {
        (bits & SIGN, bits & FRAC_MASK, MIN_LSB_EXP)
    } else {
        (
            bits & SIGN,
            (bits & FRAC_MASK) | HIDDEN_BIT,
            exponent as i32 - 150,
        )
    }
}

/// Binary32 fused multiply-add: ONE round-to-nearest, ties-to-even of the
/// exact real value a*b+c. All inputs must be finite. Overflow of the final
/// rounded result is rejected; an overflowing unrounded product can still
/// cancel against c and produce an accepted finite fused result. Gradual
/// underflow and signed zero are preserved. There is no f64 intermediate.
pub fn f32_fma(a: u32, b: u32, c: u32) -> Result<u32, ArithError> {
    f32_fma_with_native_ftz(a, b, c, false)
}

/// Native ARM64 FZ multiplication: exact tiny magnitude is flushed before RNE.
/// Input flushing is an explicit graph operation and is not duplicated here.
pub fn f32_native_mul(a: u32, b: u32) -> Result<u32, ArithError> {
    let (ua, ub) = (unpack(a)?, unpack(b)?);
    let sign = (a ^ b) & SIGN;
    match (ua, ub) {
        (
            Unpacked::Finite {
                sig: sa,
                lsb_exp: ea,
                ..
            },
            Unpacked::Finite {
                sig: sb,
                lsb_exp: eb,
                ..
            },
        ) => {
            let magnitude = sa as u64 * sb as u64;
            let highest = 63 - magnitude.leading_zeros() as i32;
            if highest + ea + eb < -126 {
                Ok(sign)
            } else {
                round_pack(sign, magnitude, ea + eb, false)
            }
        }
        _ => Ok(sign),
    }
}

/// Native ARM64 FZ division; compare the exact ratio before any quotient rounding.
pub fn f32_native_div(a: u32, b: u32) -> Result<u32, ArithError> {
    let (ua, ub) = (unpack(a)?, unpack(b)?);
    let (sb, eb) = match ub {
        Unpacked::Zero { .. } => return Err(ArithError::DivisionByZero),
        Unpacked::Finite { sig, lsb_exp, .. } => (sig, lsb_exp),
    };
    if let Unpacked::Finite {
        sig: sa,
        lsb_exp: ea,
        ..
    } = ua
    {
        let delta = ea - eb + 126;
        // Both normalized significands are in[2^23,2^24). A nonzero
        // exponent difference decides this comparison without a wide shift.
        if delta < 0 || delta == 0 && sa < sb {
            return Ok((a ^ b) & SIGN);
        }
    }
    f32_div(a, b)
}

/// Native fused FZ applies tininess to the exact a*b+c AFTER cancellation.
/// It must not flush the unrounded product separately.
pub fn f32_native_fma(a: u32, b: u32, c: u32) -> Result<u32, ArithError> {
    f32_fma_with_native_ftz(a, b, c, true)
}

fn f32_fma_with_native_ftz(a: u32, b: u32, c: u32, native_ftz: bool) -> Result<u32, ArithError> {
    // Validate ALL operands, including operands irrelevant to a zero product.
    unpack(a)?;
    unpack(b)?;
    unpack(c)?;
    let (sa, ma, ea) = raw_dyadic(a);
    let (sb, mb, eb) = raw_dyadic(b);
    let (sc, mc, ec) = raw_dyadic(c);
    let product_sign = sa ^ sb;
    let product = ExactMagnitude::from_dyadic(ma as u64 * mb as u64, ea + eb);
    let addend = ExactMagnitude::from_dyadic(mc as u64, ec);

    let (magnitude, sign) = if product_sign == sc {
        (product.add(addend), product_sign)
    } else {
        match product.compare(&addend) {
            core::cmp::Ordering::Greater => (product.subtract(addend), product_sign),
            core::cmp::Ordering::Less => (addend.subtract(product), sc),
            // Under RNE, exact cancellation and opposite signed zeros yield +0.
            core::cmp::Ordering::Equal => return Ok(F32_POS_ZERO),
        }
    };
    if magnitude == ExactMagnitude::ZERO {
        // Same-sign zero product and zero addend preserve their shared sign.
        Ok(sign)
    } else if native_ftz && magnitude.highest_bit().unwrap() < 172 {
        // ExactMagnitude units are2^-298, so bit172 is minimum normal2^-126.
        Ok(sign)
    } else {
        magnitude.round_to_f32(sign)
    }
}

/// Binary32 subtraction with a separate rounding, RNE and gradual underflow.
pub fn f32_sub(a: u32, b: u32) -> Result<u32, ArithError> {
    f32_add(a, b ^ SIGN)
}

/// Binary32 division, using an exact integer quotient and a sticky remainder.
/// NaNs, infinities, division by zero and overflow are outside this profile.
pub fn f32_div(a: u32, b: u32) -> Result<u32, ArithError> {
    let (ua, ub) = (unpack(a)?, unpack(b)?);
    let sign = (a ^ b) & SIGN;
    let (sb, eb) = match ub {
        Unpacked::Zero { .. } => return Err(ArithError::DivisionByZero),
        Unpacked::Finite { sig, lsb_exp, .. } => (sig, lsb_exp),
    };
    match ua {
        Unpacked::Zero { .. } => Ok(sign),
        Unpacked::Finite {
            sig: sa,
            lsb_exp: ea,
            ..
        } => {
            // 40 quotient bits leave at least 15 guard bits for a normal result.
            let numerator = (sa as u64) << 40;
            let quotient = numerator / sb as u64;
            let remainder = numerator % sb as u64;
            round_pack(sign, quotient, ea - eb - 40, remainder != 0)
        }
    }
}

/// Integer square root: floor(sqrt(n)), with no floating-point operations.
fn isqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x = 1u128 << ((bits + 1) / 2);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x as u64;
        }
        x = next;
    }
}

/// Binary32 non-negative square root, RNE, including gradual underflow inputs.
/// An 80-bit even scaling gives more than 25 guard bits; the nonzero remainder
/// distinguishes an exact midpoint from a value strictly above it.
pub fn f32_sqrt(a: u32) -> Result<u32, ArithError> {
    match unpack(a)? {
        Unpacked::Zero { sign } => Ok(sign),
        Unpacked::Finite { sign, sig, lsb_exp } => {
            if sign != 0 {
                return Err(ArithError::NegativeSquareRoot);
            }
            let (significand, exponent) = if lsb_exp & 1 != 0 {
                ((sig as u128) << 1, lsb_exp - 1)
            } else {
                (sig as u128, lsb_exp)
            };
            let radicand = significand << 80;
            let root = isqrt_u128(radicand);
            let remainder = radicand - (root as u128) * (root as u128);
            round_pack(0, root, exponent / 2 - 40, remainder != 0)
        }
    }
}
