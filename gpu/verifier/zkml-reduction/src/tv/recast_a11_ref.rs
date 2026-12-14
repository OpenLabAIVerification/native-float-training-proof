//! Training verification, A11 (D9 = new, TV-C10): clean-room integer-only CPU
//! reference and verifier arm for master FP32 -> OCP E4M3 scaled-field re-cast
//! linking `OR14_t.W_fp32` directly to `MR14_t` (`ORACLE_MODEL`).
//! Author: Deepak Buddha
//!
//! Scale sign and range conventions (exact match to `crate::scale::scaled_weight_field`):
//! - Per-tensor export scale exponent `s_T in [-9, 126]` (`A11_MIN_SCALE_SAFE = -9`):
//!   - Scaled value for OCP E4M3 quantization: `y = x * 2^{s_T}`
//!   - Saturation: `|y| >= 448` -> `+-448` (codes `0x7E` / `0xFE`, never NaN `0x7F`/`0xFF`)
//!   - Field embedding (`MR14`): `field = code.to_field() * 2^{-s_T} = scaled_weight_field(code, s_T)`
//!   - Wrap prevention: `s_T >= -9` ensures `9 + s_T >= 0` (`scaled_weight_frac` never clamps)
//!     and `|W| <= 448 * 2^9 = 229,376 << 2^62`, preventing Goldilocks wrap.
//!   - Approximates `x`: `(x * 2^{s_T}) * 2^{-s_T} = x` up to E4M3 RNE rounding.
//! - Zero / underflow sign semantics (exact match to `Fp8::quantize_on(Fp8Grid::Ocp448, ...)`
//!   and `export_llama.py::to_fp8_bytes_ocp448`):
//!   - Exact `-0.0` (`0x8000_0000`) -> E4M3 code `0x00`, Goldilocks field `0`.
//!   - Nonzero negative underflow (e.g. `-2^{-149}` at `s_T = 0`, rounding to magnitude `0`)
//!     -> keeps sign in E4M3 code (`0x80`), Goldilocks field `0`.
//! - Relation to A17 (`crate::tv::scale_a17_ref`): A17 returns `e_T = ceil(log2(amax / 448))`,
//!   so `s_T = -e_T` (`s_t_from_a17_exp`), with `e_T <= 9` (`|W| <= 229,376`).
//! - The 17 RMSNorm gain vectors (4,352 FP32 words on Llama Nano 8M) embed into `MR14`
//!   via exact FP32 -> Goldilocks dyadic conversion `(-1)^s * M * 2^{E - 150} mod p`,
//!   matching `crate::fp32::Fp32::to_field::<Goldilocks>()` bit-for-bit.

use crate::goldilocks::{Goldilocks, from_canon};

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// Montgomery constant `R = 2^64 mod p = 2^32 - 1`.
pub const GOLDILOCKS_EPS: u64 = 0xFFFF_FFFF;
/// Multiplicative inverse of 2 mod p: `(p + 1) / 2`.
pub const GOLDILOCKS_INV2: u64 = 0x7FFF_FFFF_8000_0001;

/// Safe per-tensor scale exponent range `s_T in [-9, 126]`.
/// `s_T >= -9` guarantees `|W| <= 448 * 2^9 = 229,376` and non-clamping `scaled_weight_frac`.
pub const A11_MIN_SCALE_SAFE: i32 = -9;
pub const A11_MIN_SCALE: i32 = A11_MIN_SCALE_SAFE;
pub const A11_MAX_SCALE: i32 = 126;

/// OCP E4M3 max finite magnitude byte (`+448.0`) and forbidden NaN magnitude byte.
pub const OCP_E4M3_MAX_MAG: u8 = 0x7E;
pub const OCP_E4M3_NAN_MAG: u8 = 0x7F;

/// Llama Nano 8M exact parameter and `MR14` cell counts (`L=8, d=256, V=4096`).
pub const NANO_NUM_LAYERS: usize = 8;
pub const NANO_D_MODEL: usize = 256;
pub const NANO_NUM_WEIGHT_TENSORS: usize = 57;
pub const NANO_NUM_NORM_GAINS: usize = 17;
pub const NANO_NORM_GAIN_WORDS: usize = 4_352;
pub const NANO_WEIGHT_WORDS: usize = 8_650_752;
pub const NANO_TOTAL_PARAMS: usize = 8_655_104;
pub const NANO_MR14_CELLS: usize = 9_703_680;

/// Exact A11 re-cast failure reasons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A11Error {
    ScaleRange { s_t: i32 },
    NonFinite { bits: u32 },
    CodeNaN { code: u8 },
    NonCanonicalField { value: u64 },
    SignMismatch { expected: u8, got: u8 },
    ZeroCodeMismatch { got: u8 },
    SaturateFlag { expected: bool, got: bool },
    SaturateCode { code: u8 },
    TieEvenViolation { code: u8 },
    RneBracket { code: u8 },
    FieldCanonMismatch { expected: u64, got: u64 },
    FieldMontMismatch { expected: u64, got: u64 },
    LengthMismatch { expected: usize, got: usize },
}

/// Complete re-cast output record for one FP32 master weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecastRecord {
    /// OCP E4M3 8-bit code (never `0x7F` or `0xFF`; exact `-0.0` -> `0x00`,
    /// nonzero negative underflow -> `0x80`).
    pub code: u8,
    /// True iff `|x * 2^{s_T}| >= 448` (saturated to `+-448`).
    pub saturated: bool,
    /// Canonical Goldilocks element `code.to_field() * 2^{-s_T} mod p` (`< p`).
    pub field_canon: u64,
    /// Arkworks Montgomery Goldilocks limb `(field_canon * R) mod p` (`< p`).
    pub field_mont: u64,
}

/// Exact FP32 -> Goldilocks field output record for one RMSNorm gain word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GainRecord {
    /// Canonical Goldilocks element `(-1)^s * M * 2^{E - 150} mod p` (`< p`).
    pub field_canon: u64,
    /// Arkworks Montgomery Goldilocks limb `(field_canon * R) mod p` (`< p`).
    pub field_mont: u64,
}

/// Convert A17 exponent `e_a17` (`|x| <= 448 * 2^{e_a17}`) to `scale.rs` `s_T`.
#[inline]
pub const fn s_t_from_a17_exp(e_a17: i32) -> i32 {
    -e_a17
}

#[inline]
pub fn validate_scale(s_t: i32) -> Result<(), A11Error> {
    if !(A11_MIN_SCALE_SAFE..=A11_MAX_SCALE).contains(&s_t) {
        return Err(A11Error::ScaleRange { s_t });
    }
    Ok(())
}

/// Exact canonical Goldilocks multiply `(a * b) mod p` for canonical `a, b < p`.
#[inline]
pub const fn gl_mul(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64;
    let hi = (prod >> 64) as u64;
    let hh = hi >> 32;
    let hl = hi & GOLDILOCKS_EPS;
    let (mut t0, borrow) = lo.overflowing_sub(hh);
    if borrow {
        t0 = t0.wrapping_sub(GOLDILOCKS_EPS);
    }
    let t1 = hl * GOLDILOCKS_EPS;
    let (mut r, carry) = t0.overflowing_add(t1);
    if carry {
        r = r.wrapping_add(GOLDILOCKS_EPS);
    }
    if r >= GOLDILOCKS_P {
        r -= GOLDILOCKS_P;
    }
    r
}

/// Exact canonical Goldilocks negation `(-a) mod p` for canonical `a < p`.
#[inline]
pub const fn gl_neg(a: u64) -> u64 {
    if a == 0 { 0 } else { GOLDILOCKS_P - a }
}

/// Exact `2^k mod p` for any signed integer `k` via binary exponentiation.
pub const fn gl_pow2(k: i32) -> u64 {
    let (mut base, mut e) = if k >= 0 {
        (2u64, k as u32)
    } else {
        (GOLDILOCKS_INV2, k.unsigned_abs())
    };
    let mut acc = 1u64;
    while e > 0 {
        if (e & 1) != 0 {
            acc = gl_mul(acc, base);
        }
        base = gl_mul(base, base);
        e >>= 1;
    }
    acc
}

/// Convert canonical `< p` to arkworks Montgomery limb `(x * R) mod p`.
#[inline]
pub const fn gl_to_mont(canon: u64) -> u64 {
    gl_mul(canon, GOLDILOCKS_EPS)
}

/// Per-tensor canonical scale `2^{-9 - s_T} mod p` for E4M3 grid units.
#[inline]
pub const fn scale_factor_canon(s_t: i32) -> u64 {
    gl_pow2(-9 - s_t)
}

/// Per-tensor Montgomery scale `(2^{-9 - s_T} * R) mod p`.
#[inline]
pub const fn scale_factor_mont(s_t: i32) -> u64 {
    gl_to_mont(scale_factor_canon(s_t))
}

/// Base constant `2^{-135} mod p` (canonical) used by device-resident secret-`s_T` kernels:
/// `2^{-9 - s_T} = 2^{-135} * 2^{126 - s_T}` for `s_T in [-9, 126]`.
#[inline]
pub const fn base_m135_canon() -> u64 {
    gl_pow2(-135)
}

/// Base constant `(2^{-135} * R) mod p` (Montgomery) for device-resident secret-`s_T` kernels.
#[inline]
pub const fn base_m135_mont() -> u64 {
    gl_to_mont(base_m135_canon())
}

/// Canonical Goldilocks element for OCP E4M3 `code` at scale `s_T in [-9, 126]`:
/// `code.to_field() * 2^{-s_T} mod p`, matching `scale::scaled_weight_field`.
pub fn code_to_field_canon(code: u8, s_t: i32) -> Result<u64, A11Error> {
    validate_scale(s_t)?;
    if (code & 0x7F) == OCP_E4M3_NAN_MAG {
        return Err(A11Error::CodeNaN { code });
    }
    let sign = (code >> 7) & 1;
    let exp = (code >> 3) & 0xF;
    let man = code & 0x7;
    let grid_int: u64 = if exp == 0 {
        man as u64
    } else {
        (8u64 + (man as u64)) << (exp - 1)
    };
    let pos = gl_mul(grid_int, scale_factor_canon(s_t));
    Ok(if sign != 0 { gl_neg(pos) } else { pos })
}

/// Montgomery Goldilocks limb for OCP E4M3 `code` at scale `s_T in [-9, 126]`.
#[inline]
pub fn code_to_field_mont(code: u8, s_t: i32) -> Result<u64, A11Error> {
    Ok(gl_to_mont(code_to_field_canon(code, s_t)?))
}

/// Arkworks `Goldilocks` element matching `crate::scale::scaled_weight_field`.
#[inline]
pub fn code_to_goldilocks(code: u8, s_t: i32) -> Result<Goldilocks, A11Error> {
    Ok(from_canon(code_to_field_canon(code, s_t)?))
}

/// Exact integer-only FP32 (`u32`) + scale `s_T in [-9, 126]` -> OCP E4M3 + field.
/// Refuses NaN/Inf (`exp == 255`) and out-of-range `s_T`.
pub fn recast_fp32_bits(w_fp32: u32, s_t: i32) -> Result<RecastRecord, A11Error> {
    validate_scale(s_t)?;
    let sign = ((w_fp32 >> 31) & 1) as u8;
    let e_in = (w_fp32 >> 23) & 0xFF;
    let f_in = w_fp32 & 0x007F_FFFF;
    if e_in == 255 {
        return Err(A11Error::NonFinite { bits: w_fp32 });
    }
    // Exact +0.0 and -0.0 both map to code 0x00 and field 0.
    if (w_fp32 & 0x7FFF_FFFF) == 0 {
        return Ok(RecastRecord {
            code: 0x00,
            saturated: false,
            field_canon: 0,
            field_mont: 0,
        });
    }

    // Normalize nonzero finite FP32 to `m_norm * 2^{e_unbiased - 23}` with MSB at bit 23.
    let (m_norm, e_unbiased): (u32, i32) = if e_in == 0 {
        let lz = f_in.leading_zeros() - 8;
        (f_in << lz, -126 - (lz as i32))
    } else {
        ((1u32 << 23) | f_in, (e_in as i32) - 127)
    };
    let frac23 = m_norm & 0x007F_FFFF;
    let e_scaled = e_unbiased + s_t;

    // Saturation: `|y| >= 448 = 1.75 * 2^8`.
    let saturated = e_scaled > 8 || (e_scaled == 8 && frac23 >= 0x0060_0000);
    let (exp_out, man_out): (u8, u8) = if saturated {
        (15, 6)
    } else if e_scaled <= -7 {
        // Subnormal E4M3 grid: units of 2^-9, `|y| / 2^-9 = m_norm / 2^{14 - e_scaled}`.
        let sh = 14 - e_scaled;
        if sh >= 25 {
            (0, 0)
        } else {
            let sh_u = sh as u32;
            let m64 = m_norm as u64;
            let q = (m64 >> sh_u) as u32;
            let half = 1u64 << (sh_u - 1);
            let rem = m64 & ((1u64 << sh_u) - 1);
            let inc = if rem > half || (rem == half && (q & 1) == 1) { 1u32 } else { 0u32 };
            let m_sum = q + inc;
            if m_sum >= 8 { (1, 0) } else { (0, m_sum as u8) }
        }
    } else {
        // Normal E4M3 range: `-6 <= e_scaled <= 8`, round `frac23 / 2^20` ties-to-even.
        let q = frac23 >> 20;
        let rem = frac23 & 0x000F_FFFF;
        let half = 0x0008_0000u32;
        let inc = if rem > half || (rem == half && (q & 1) == 1) { 1u32 } else { 0u32 };
        let m_sum = q + inc;
        let carry = m_sum >> 3;
        let e_out = ((e_scaled + 7) as u32) + carry;
        (e_out as u8, (m_sum & 7) as u8)
    };

    // Nonzero negative underflow keeps sign bit (0x80); field canonicalizes -0 to 0.
    let code = (sign << 7) | (exp_out << 3) | man_out;
    debug_assert_ne!(code & 0x7F, OCP_E4M3_NAN_MAG);
    let grid_int: u64 = if exp_out == 0 {
        man_out as u64
    } else {
        (8u64 + (man_out as u64)) << (exp_out - 1)
    };
    let pos_canon = gl_mul(grid_int, scale_factor_canon(s_t));
    let field_canon = if sign != 0 { gl_neg(pos_canon) } else { pos_canon };
    let field_mont = gl_to_mont(field_canon);

    Ok(RecastRecord { code, saturated, field_canon, field_mont })
}

/// Re-cast using an A17 exponent `e_a17` (`s_T = -e_a17`, requires `e_a17 in [-126, 9]`).
#[inline]
pub fn recast_fp32_from_a17_exp(w_fp32: u32, e_a17: i32) -> Result<RecastRecord, A11Error> {
    recast_fp32_bits(w_fp32, s_t_from_a17_exp(e_a17))
}

/// Re-cast a full FP32 weight tensor to `(codes, field_canon, field_mont)`.
pub fn recast_tensor(
    w_fp32: &[u32],
    s_t: i32,
) -> Result<(Vec<u8>, Vec<u64>, Vec<u64>), A11Error> {
    validate_scale(s_t)?;
    let mut codes = Vec::with_capacity(w_fp32.len());
    let mut canons = Vec::with_capacity(w_fp32.len());
    let mut monts = Vec::with_capacity(w_fp32.len());
    for &w in w_fp32 {
        let r = recast_fp32_bits(w, s_t)?;
        codes.push(r.code);
        canons.push(r.field_canon);
        monts.push(r.field_mont);
    }
    Ok((codes, canons, monts))
}

/// Re-cast a full FP32 weight tensor to `(codes, Vec<Goldilocks>)` matching `MR14`.
pub fn recast_tensor_goldilocks(
    w_fp32: &[u32],
    s_t: i32,
) -> Result<(Vec<u8>, Vec<Goldilocks>), A11Error> {
    let (codes, canons, _) = recast_tensor(w_fp32, s_t)?;
    let cells = canons.into_iter().map(from_canon).collect();
    Ok((codes, cells))
}

/// Exact integer-only FP32 -> Goldilocks dyadic conversion for RMSNorm gains.
/// Value: `(-1)^s * M * 2^{E - 150} mod p`; `-0.0` maps to `0`; NaN/Inf refused.
pub fn gain_fp32_to_field(w_fp32: u32) -> Result<GainRecord, A11Error> {
    let sign = (w_fp32 >> 31) & 1;
    let e_in = (w_fp32 >> 23) & 0xFF;
    let f_in = w_fp32 & 0x007F_FFFF;
    if e_in == 255 {
        return Err(A11Error::NonFinite { bits: w_fp32 });
    }
    let (m24, exp2): (u64, i32) = if e_in == 0 {
        (f_in as u64, -149)
    } else {
        (((1u32 << 23) | f_in) as u64, (e_in as i32) - 150)
    };
    let pos = gl_mul(m24, gl_pow2(exp2));
    let field_canon = if sign != 0 { gl_neg(pos) } else { pos };
    let field_mont = gl_to_mont(field_canon);
    Ok(GainRecord { field_canon, field_mont })
}

/// Convert a slice of FP32 RMSNorm gain words (e.g. 17 x 256 = 4,352 words) to Goldilocks.
pub fn recast_gains_exact(gains_fp32: &[u32]) -> Result<(Vec<u64>, Vec<u64>), A11Error> {
    let mut canons = Vec::with_capacity(gains_fp32.len());
    let mut monts = Vec::with_capacity(gains_fp32.len());
    for &w in gains_fp32 {
        let r = gain_fp32_to_field(w)?;
        canons.push(r.field_canon);
        monts.push(r.field_mont);
    }
    Ok((canons, monts))
}

/// Convert FP32 RMSNorm gains directly to arkworks `Goldilocks` cells for `MR14`.
pub fn recast_gains_goldilocks(gains_fp32: &[u32]) -> Result<Vec<Goldilocks>, A11Error> {
    let (canons, _) = recast_gains_exact(gains_fp32)?;
    Ok(canons.into_iter().map(from_canon).collect())
}

// ============================================================================
// Independent Exact Rational Verifier Arm
// ============================================================================

/// Exact comparison of two positive dyadics `m_a * 2^{e_a}` vs `m_b * 2^{e_b}`
/// with `m_a, m_b in 1..2^24` and `e_a, e_b in [-512, 511]`.
fn cmp_pos_dyadic(m_a: u128, e_a: i32, m_b: u128, e_b: i32) -> std::cmp::Ordering {
    let top_a = (127 - m_a.leading_zeros() as i32) + e_a;
    let top_b = (127 - m_b.leading_zeros() as i32) + e_b;
    match top_a.cmp(&top_b) {
        std::cmp::Ordering::Equal => {
            let d = e_a - e_b;
            if d >= 0 {
                (m_a << (d as u32)).cmp(&m_b)
            } else {
                m_a.cmp(&(m_b << ((-d) as u32)))
            }
        }
        ord => ord,
    }
}

/// Exact Voronoi interval `(mid_lo, mid_hi)` for OCP E4M3 magnitude code `u in 0..=126`.
/// Each endpoint is `(odd_mantissa, exp2)` representing `odd_mantissa * 2^{exp2}`.
fn ocp_e4m3_bracket(u: u8) -> (Option<(u128, i32)>, Option<(u128, i32)>) {
    debug_assert!(u <= OCP_E4M3_MAX_MAG);
    let c_exp = (u >> 3) as i32;
    let c_man = (u & 7) as u128;
    let lo = if u == 0 {
        None
    } else if c_exp == 0 {
        Some((2 * c_man - 1, -10))
    } else if c_man == 0 && c_exp >= 2 {
        Some((31, c_exp - 12))
    } else {
        Some((15 + 2 * c_man, c_exp - 11))
    };
    let hi = if u == OCP_E4M3_MAX_MAG {
        None
    } else if c_exp == 0 {
        Some((2 * c_man + 1, -10))
    } else {
        Some((17 + 2 * c_man, c_exp - 11))
    };
    (lo, hi)
}

#[derive(Clone, Copy)]
struct VerifyKnobs {
    saturate: bool,
    tie_even: bool,
    subnormal: bool,
    sign: bool,
}

const SPEC_KNOBS: VerifyKnobs = VerifyKnobs {
    saturate: true,
    tie_even: true,
    subnormal: true,
    sign: true,
};

fn verify_recast_with_knobs(
    w_fp32: u32,
    s_t: i32,
    rec: &RecastRecord,
    knobs: VerifyKnobs,
) -> Result<(), A11Error> {
    validate_scale(s_t)?;
    let in_sign = ((w_fp32 >> 31) & 1) as u8;
    let e_in = (w_fp32 >> 23) & 0xFF;
    let f_in = w_fp32 & 0x007F_FFFF;
    if e_in == 255 {
        return Err(A11Error::NonFinite { bits: w_fp32 });
    }
    let u = rec.code & 0x7F;
    let c_sign = (rec.code >> 7) & 1;
    if u == OCP_E4M3_NAN_MAG {
        return Err(A11Error::CodeNaN { code: rec.code });
    }
    if rec.field_canon >= GOLDILOCKS_P {
        return Err(A11Error::NonCanonicalField { value: rec.field_canon });
    }
    if rec.field_mont >= GOLDILOCKS_P {
        return Err(A11Error::NonCanonicalField { value: rec.field_mont });
    }

    let in_zero = (w_fp32 & 0x7FFF_FFFF) == 0;
    if knobs.sign {
        let want_sign = if in_zero { 0u8 } else { in_sign };
        if c_sign != want_sign {
            return Err(A11Error::SignMismatch { expected: want_sign, got: c_sign });
        }
    }

    if in_zero {
        if u != 0 {
            return Err(A11Error::ZeroCodeMismatch { got: rec.code });
        }
        if knobs.saturate && rec.saturated {
            return Err(A11Error::SaturateFlag { expected: false, got: true });
        }
    } else {
        let m_in: u128 = if e_in == 0 { f_in as u128 } else { ((1u32 << 23) | f_in) as u128 };
        let exp_y: i32 = (if e_in == 0 { -149 } else { (e_in as i32) - 150 }) + s_t;
        let is_sat = cmp_pos_dyadic(m_in, exp_y, 7, 6) != std::cmp::Ordering::Less;

        if knobs.saturate {
            if rec.saturated != is_sat {
                return Err(A11Error::SaturateFlag { expected: is_sat, got: rec.saturated });
            }
            if is_sat && u != OCP_E4M3_MAX_MAG {
                return Err(A11Error::SaturateCode { code: rec.code });
            }
        }

        let run_bracket = if knobs.saturate { !is_sat } else { !rec.saturated };
        if run_bracket {
            let in_subnormal = cmp_pos_dyadic(m_in, exp_y, 1, -6) == std::cmp::Ordering::Less;
            let skip_sub = !knobs.subnormal && (in_subnormal || (u >> 3) == 0);
            if !skip_sub {
                let is_odd = (u & 1) == 1;
                let (lo, hi) = ocp_e4m3_bracket(u);
                if let Some((ml, el)) = lo {
                    match cmp_pos_dyadic(m_in, exp_y, ml, el) {
                        std::cmp::Ordering::Less => {
                            return Err(A11Error::RneBracket { code: rec.code });
                        }
                        std::cmp::Ordering::Equal if knobs.tie_even && is_odd => {
                            return Err(A11Error::TieEvenViolation { code: rec.code });
                        }
                        _ => {}
                    }
                }
                if let Some((mh, eh)) = hi {
                    match cmp_pos_dyadic(m_in, exp_y, mh, eh) {
                        std::cmp::Ordering::Greater => {
                            return Err(A11Error::RneBracket { code: rec.code });
                        }
                        std::cmp::Ordering::Equal if knobs.tie_even && is_odd => {
                            return Err(A11Error::TieEvenViolation { code: rec.code });
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let want_canon = code_to_field_canon(rec.code, s_t)?;
    if rec.field_canon != want_canon {
        return Err(A11Error::FieldCanonMismatch { expected: want_canon, got: rec.field_canon });
    }
    let want_mont = gl_to_mont(want_canon);
    if rec.field_mont != want_mont {
        return Err(A11Error::FieldMontMismatch { expected: want_mont, got: rec.field_mont });
    }
    Ok(())
}

/// Independent exact verifier arm for one A11 weight re-cast record.
pub fn verify_recast_record(w_fp32: u32, s_t: i32, rec: &RecastRecord) -> Result<(), A11Error> {
    verify_recast_with_knobs(w_fp32, s_t, rec, SPEC_KNOBS)
}

/// Verify a whole weight tensor `(w_fp32, codes, fields_mont)` at scale `s_T in [-9, 126]`.
pub fn verify_recast_tensor(
    w_fp32: &[u32],
    s_t: i32,
    codes: &[u8],
    fields_mont: &[u64],
) -> Result<(), A11Error> {
    validate_scale(s_t)?;
    if codes.len() != w_fp32.len() {
        return Err(A11Error::LengthMismatch { expected: w_fp32.len(), got: codes.len() });
    }
    if fields_mont.len() != w_fp32.len() {
        return Err(A11Error::LengthMismatch { expected: w_fp32.len(), got: fields_mont.len() });
    }
    for i in 0..w_fp32.len() {
        let w = w_fp32[i];
        let e_in = (w >> 23) & 0xFF;
        if e_in == 255 {
            return Err(A11Error::NonFinite { bits: w });
        }
        let in_zero = (w & 0x7FFF_FFFF) == 0;
        let saturated = if in_zero {
            false
        } else {
            let f_in = w & 0x007F_FFFF;
            let m_in: u128 = if e_in == 0 { f_in as u128 } else { ((1u32 << 23) | f_in) as u128 };
            let exp_y = (if e_in == 0 { -149 } else { (e_in as i32) - 150 }) + s_t;
            cmp_pos_dyadic(m_in, exp_y, 7, 6) != std::cmp::Ordering::Less
        };
        let field_canon = code_to_field_canon(codes[i], s_t)?;
        let rec = RecastRecord {
            code: codes[i],
            saturated,
            field_canon,
            field_mont: fields_mont[i],
        };
        verify_recast_record(w, s_t, &rec)?;
    }
    Ok(())
}

/// Independent verifier arm for one RMSNorm gain FP32 -> Goldilocks record.
pub fn verify_gain_record(w_fp32: u32, rec: &GainRecord) -> Result<(), A11Error> {
    if rec.field_canon >= GOLDILOCKS_P {
        return Err(A11Error::NonCanonicalField { value: rec.field_canon });
    }
    if rec.field_mont >= GOLDILOCKS_P {
        return Err(A11Error::NonCanonicalField { value: rec.field_mont });
    }
    let e_in = (w_fp32 >> 23) & 0xFF;
    if e_in == 255 {
        return Err(A11Error::NonFinite { bits: w_fp32 });
    }
    let sign = (w_fp32 >> 31) & 1;
    let f_in = w_fp32 & 0x007F_FFFF;
    let (m24, exp_pos): (u64, u32) = if e_in == 0 {
        (f_in as u64, 0)
    } else {
        (((1u32 << 23) | f_in) as u64, e_in - 1)
    };
    // Check algebraic identity `field_canon * 2^149 == (-1)^s * m24 * 2^{exp_pos} (mod p)`.
    let lhs = gl_mul(rec.field_canon, gl_pow2(149));
    let rhs_pos = gl_mul(m24, gl_pow2(exp_pos as i32));
    let rhs = if sign != 0 { gl_neg(rhs_pos) } else { rhs_pos };
    if lhs != rhs {
        let expected = gl_mul(rhs, gl_pow2(-149));
        return Err(A11Error::FieldCanonMismatch { expected, got: rec.field_canon });
    }
    let want_mont = gl_to_mont(rec.field_canon);
    if rec.field_mont != want_mont {
        return Err(A11Error::FieldMontMismatch { expected: want_mont, got: rec.field_mont });
    }
    Ok(())
}

/// Verify a whole RMSNorm gain tensor `(gains_fp32, fields_mont)`.
pub fn verify_gains_tensor(gains_fp32: &[u32], fields_mont: &[u64]) -> Result<(), A11Error> {
    if fields_mont.len() != gains_fp32.len() {
        return Err(A11Error::LengthMismatch {
            expected: gains_fp32.len(),
            got: fields_mont.len(),
        });
    }
    let inv_r = gl_pow2(-64);
    for (&w, &fm) in gains_fp32.iter().zip(fields_mont.iter()) {
        if fm >= GOLDILOCKS_P {
            return Err(A11Error::NonCanonicalField { value: fm });
        }
        let rec = GainRecord { field_canon: gl_mul(fm, inv_r), field_mont: fm };
        verify_gain_record(w, &rec)?;
    }
    Ok(())
}

/// Test-support mutants, constant-flow CUDA twin mirror, and Llama Nano 8M KATs.
#[cfg(any(test, feature = "test-support"))]
pub mod support {
    use super::*;
    use sha2::{Digest, Sha256};

    /// Four verifier mutants, each removing one load-bearing algebraic check.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum A11Mutant {
        SkipSaturate,
        SkipTieEven,
        SkipSubnormal,
        SkipSign,
    }

    impl A11Mutant {
        pub const ALL: [A11Mutant; 4] = [
            A11Mutant::SkipSaturate,
            A11Mutant::SkipTieEven,
            A11Mutant::SkipSubnormal,
            A11Mutant::SkipSign,
        ];
    }

    pub fn verify_recast_record_mutant(
        w_fp32: u32,
        s_t: i32,
        rec: &RecastRecord,
        mutant: A11Mutant,
    ) -> Result<(), A11Error> {
        let mut knobs = SPEC_KNOBS;
        match mutant {
            A11Mutant::SkipSaturate => knobs.saturate = false,
            A11Mutant::SkipTieEven => knobs.tie_even = false,
            A11Mutant::SkipSubnormal => knobs.subnormal = false,
            A11Mutant::SkipSign => knobs.sign = false,
        }
        verify_recast_with_knobs(w_fp32, s_t, rec, knobs)
    }

    /// Bit-exact Rust mirror of the constant-flow `cuda/tv/recast_a11.cu` formulas,
    /// including device-resident secret `s_T` validation and 8-bit-select scale factor.
    pub mod twin {
        use super::*;

        pub const BAD_NONFINITE: u32 = 1;
        pub const BAD_CODE_NAN: u32 = 2;
        pub const BAD_SIGN: u32 = 4;
        pub const BAD_SAT: u32 = 8;
        pub const BAD_BRACKET: u32 = 16;
        pub const BAD_FIELD: u32 = 32;
        pub const BAD_SCALE: u32 = 64;

        #[inline]
        fn nz32(x: u32) -> u32 {
            (x | 0u32.wrapping_sub(x)) >> 31
        }
        #[inline]
        fn nz64(x: u64) -> u64 {
            (x | 0u64.wrapping_sub(x)) >> 63
        }
        #[inline]
        fn borrow64(a: u64, b: u64) -> u64 {
            ((!a & b) | (!(a ^ b) & a.wrapping_sub(b))) >> 63
        }
        #[inline]
        fn carry64(a: u64, b: u64, s: u64) -> u64 {
            ((a & b) | ((a | b) & !s)) >> 63
        }
        #[inline]
        fn sel32(c: u32, a: u32, b: u32) -> u32 {
            let m = 0u32.wrapping_sub(c & 1);
            (a & m) | (b & !m)
        }
        #[inline]
        fn sel64(c: u64, a: u64, b: u64) -> u64 {
            let m = 0u64.wrapping_sub(c & 1);
            (a & m) | (b & !m)
        }
        #[inline]
        fn smax_cf(a: i32, b: i32) -> i32 {
            let lt = ((a.wrapping_sub(b)) as u32) >> 31;
            a ^ ((a ^ b) & 0i32.wrapping_sub(lt as i32))
        }
        #[inline]
        fn smin_cf(a: i32, b: i32) -> i32 {
            let lt = ((a.wrapping_sub(b)) as u32) >> 31;
            b ^ ((a ^ b) & 0i32.wrapping_sub(lt as i32))
        }

        #[inline]
        pub fn tv_fmul_cf(a: u64, b: u64) -> u64 {
            let p = (a as u128) * (b as u128);
            let lo = p as u64;
            let hi = (p >> 64) as u64;
            let hh = hi >> 32;
            let hl = hi & GOLDILOCKS_EPS;
            let mut t0 = lo.wrapping_sub(hh);
            t0 = t0.wrapping_sub(GOLDILOCKS_EPS & 0u64.wrapping_sub(borrow64(lo, hh)));
            let t1 = hl.wrapping_mul(GOLDILOCKS_EPS);
            let r0 = t0.wrapping_add(t1);
            let mut r = r0.wrapping_add(GOLDILOCKS_EPS & 0u64.wrapping_sub(carry64(t0, t1, r0)));
            r = r.wrapping_sub(GOLDILOCKS_P & 0u64.wrapping_sub(1 ^ borrow64(r, GOLDILOCKS_P)));
            r
        }

        /// Constant-flow validation of secret device `s_T in [-9, 126]`.
        #[inline]
        pub fn validate_scale_cf(s_t_raw: i32) -> (i32, u32) {
            let s64 = s_t_raw as i64;
            let too_lo = (((s64 - (A11_MIN_SCALE_SAFE as i64)) as u64) >> 63) as u32;
            let too_hi = ((((A11_MAX_SCALE as i64) - s64) as u64) >> 63) as u32;
            let bad_scale = too_lo | too_hi;
            let s_t = sel32(bad_scale, 0, s_t_raw as u32) as i32;
            (s_t, bad_scale)
        }

        /// Constant-flow `2^{-9 - s_T} * (mont ? R : 1) = base_m135_f * 2^{126 - s_T} mod p`
        /// via 8 explicit bit-selects on `k = 126 - s_T in [0, 135]`.
        #[inline]
        pub fn dev_scale_factor_cf(s_t: i32, base_m135_f: u64) -> u64 {
            let k = (126 - s_t) as u32;
            let mut p2 = 1u64;
            p2 = sel64(((k >> 0) & 1) as u64, p2 << 1, p2);
            p2 = sel64(((k >> 1) & 1) as u64, p2 << 2, p2);
            p2 = sel64(((k >> 2) & 1) as u64, p2 << 4, p2);
            p2 = sel64(((k >> 3) & 1) as u64, p2 << 8, p2);
            p2 = sel64(((k >> 4) & 1) as u64, p2 << 16, p2);
            p2 = sel64(((k >> 5) & 1) as u64, tv_fmul_cf(p2, 1u64 << 32), p2);
            p2 = sel64(((k >> 6) & 1) as u64, tv_fmul_cf(p2, GOLDILOCKS_EPS), p2);
            p2 = sel64(((k >> 7) & 1) as u64, tv_fmul_cf(p2, GOLDILOCKS_P - (1u64 << 32)), p2);
            tv_fmul_cf(p2, base_m135_f)
        }

        #[inline]
        fn code_to_field_cf(sign: u32, exp: u32, man: u32, scale_f: u64) -> u64 {
            let h8 = nz32(exp);
            let m4 = man | (h8 << 3);
            let e_sh = exp.wrapping_sub(h8);
            let mag = (m4 << e_sh) as u64;
            let pos = tv_fmul_cf(mag, scale_f);
            let neg = GOLDILOCKS_P.wrapping_sub(pos) & 0u64.wrapping_sub(nz64(pos));
            sel64(sign as u64, neg, pos)
        }

        /// Constant-flow twin of `tv_recast_a11_kernel` taking secret `s_t_raw`.
        /// Returns `(code, field_val, is_bad_or_bad_scale)`.
        pub fn recast_fp32_cf(w: u32, s_t_raw: i32, base_m135_f: u64) -> (u8, u64, u32) {
            let (s_t, bad_scale) = validate_scale_cf(s_t_raw);
            let scale_f = dev_scale_factor_cf(s_t, base_m135_f);

            let sign = w >> 31;
            let mag_bits = w & 0x7FFF_FFFF;
            let e_in = (w >> 23) & 0xFF;
            let f_in = w & 0x007F_FFFF;
            let is_bad = 254u32.wrapping_sub(e_in) >> 31;
            let is_zero = (mag_bits.wrapping_sub(1) & !mag_bits) >> 31;
            let h_in = nz32(e_in);
            let m24 = f_in | (h_in << 23);

            let mut x = m24 << 8;
            let mut lz = 0u32;
            let t = (x >> 16).wrapping_sub(1) >> 31; lz += t << 4; x <<= t << 4;
            let t = (x >> 24).wrapping_sub(1) >> 31; lz += t << 3; x <<= t << 3;
            let t = (x >> 28).wrapping_sub(1) >> 31; lz += t << 2; x <<= t << 2;
            let t = (x >> 30).wrapping_sub(1) >> 31; lz += t << 1; x <<= t << 1;
            let t = (x >> 31).wrapping_sub(1) >> 31; lz += t;      x <<= t;

            let m_norm = x >> 8;
            let frac23 = m_norm & 0x007F_FFFF;
            let e_unbiased = (e_in + (1 - h_in)) as i32 - 127 - (lz as i32);
            let e_scaled = e_unbiased + s_t;

            // Normal rounding path.
            let q_nrm = frac23 >> 20;
            let rem_nrm = frac23 & 0x000F_FFFF;
            let gt_nrm = 0x0008_0000u32.wrapping_sub(rem_nrm) >> 31;
            let eq_nrm = 1 - nz32(rem_nrm ^ 0x0008_0000);
            let inc_nrm = gt_nrm | (eq_nrm & (q_nrm & 1));
            let m_sum_nrm = q_nrm + inc_nrm;
            let exp_nrm = ((e_scaled + 7) as u32).wrapping_add(m_sum_nrm >> 3);
            let man_nrm = m_sum_nrm & 7;

            // Subnormal rounding path.
            let sh_c = smin_cf(smax_cf(14 - e_scaled, 21), 25) as u32;
            let m64 = m_norm as u64;
            let q_sub = (m64 >> sh_c) as u32;
            let half_sub = 1u64 << (sh_c - 1);
            let rem_sub = m64 & ((1u64 << sh_c) - 1);
            let gt_sub = (half_sub.wrapping_sub(rem_sub) >> 63) as u32;
            let eq_sub = 1 - (nz64(rem_sub ^ half_sub) as u32);
            let inc_sub = gt_sub | (eq_sub & (q_sub & 1));
            let m_sub = q_sub + inc_sub;
            let exp_sub = m_sub >> 3;
            let man_sub = m_sub & 7;

            let is_sub = ((e_scaled + 6) as u32) >> 31;
            let gt8 = ((8 - e_scaled) as u32) >> 31;
            let eq8 = 1 - nz32((e_scaled - 8) as u32);
            let ge175 = 1 - (frac23.wrapping_sub(0x0060_0000) >> 31);
            let valid = (1 - is_zero) & (1 - is_bad) & (1 - bad_scale);
            let is_sat = (gt8 | (eq8 & ge175)) & valid;

            let exp_ns = sel32(is_sub, exp_sub, exp_nrm);
            let man_ns = sel32(is_sub, man_sub, man_nrm);
            let exp_ok = sel32(is_sat, 15, exp_ns);
            let man_ok = sel32(is_sat, 6, man_ns);
            let m_val = 0u32.wrapping_sub(valid);
            let exp_out = exp_ok & m_val;
            let man_out = man_ok & m_val;
            let sign_out = sign & valid;

            let code = ((sign_out << 7) | (exp_out << 3) | man_out) as u8;
            let field_val = code_to_field_cf(sign_out, exp_out, man_out, scale_f);
            (code, field_val, is_bad | bad_scale)
        }

        #[inline]
        fn pack_dyadic5_cf(v: u32, exp2: i32) -> u64 {
            let mut x = v << 27;
            let mut lz = 0u32;
            let t = (x >> 28).wrapping_sub(1) >> 31; lz += t << 2; x <<= t << 2;
            let t = (x >> 30).wrapping_sub(1) >> 31; lz += t << 1; x <<= t << 1;
            let t = (x >> 31).wrapping_sub(1) >> 31; lz += t;      x <<= t;
            let top = (4 - lz as i32) + exp2;
            let f23 = (x >> 8) & 0x007F_FFFF;
            (((top + 512) as u64) << 23) | (f23 as u64)
        }

        /// Constant-flow twin of `tv_recast_a11_verify_kernel` taking secret `s_t_raw`.
        pub fn verify_recast_cf(
            w: u32,
            s_t_raw: i32,
            base_m135_f: u64,
            code: u8,
            field_val: u64,
        ) -> u32 {
            let (s_t, bad_scale) = validate_scale_cf(s_t_raw);
            let scale_f = dev_scale_factor_cf(s_t, base_m135_f);

            let in_sign = w >> 31;
            let mag_bits = w & 0x7FFF_FFFF;
            let e_in = (w >> 23) & 0xFF;
            let f_in = w & 0x007F_FFFF;
            let is_bad = 254u32.wrapping_sub(e_in) >> 31;
            let is_zero = (mag_bits.wrapping_sub(1) & !mag_bits) >> 31;
            let h_in = nz32(e_in);
            let m24 = f_in | (h_in << 23);

            let mut x = m24 << 8;
            let mut lz = 0u32;
            let t = (x >> 16).wrapping_sub(1) >> 31; lz += t << 4; x <<= t << 4;
            let t = (x >> 24).wrapping_sub(1) >> 31; lz += t << 3; x <<= t << 3;
            let t = (x >> 28).wrapping_sub(1) >> 31; lz += t << 2; x <<= t << 2;
            let t = (x >> 30).wrapping_sub(1) >> 31; lz += t << 1; x <<= t << 1;
            let t = (x >> 31).wrapping_sub(1) >> 31; lz += t;      x <<= t;

            let m_norm = x >> 8;
            let frac23 = m_norm & 0x007F_FFFF;
            let e_unbiased = (e_in + (1 - h_in)) as i32 - 127 - (lz as i32);
            let e_scaled = e_unbiased + s_t;

            let valid = (1 - is_zero) & (1 - is_bad) & (1 - bad_scale);
            let gt8 = ((8 - e_scaled) as u32) >> 31;
            let eq8 = 1 - nz32((e_scaled - 8) as u32);
            let ge175 = 1 - (frac23.wrapping_sub(0x0060_0000) >> 31);
            let is_sat = (gt8 | (eq8 & ge175)) & valid;

            let c_u32 = code as u32;
            let c_sign = c_u32 >> 7;
            let u = c_u32 & 0x7F;
            let c_exp = u >> 3;
            let c_man = u & 7;
            let code_nan = 1 - nz32(u ^ 0x7F);

            let want_sign = in_sign & (1 - is_zero);
            let bad_sign = (c_sign ^ want_sign) & (1 - is_bad) & (1 - bad_scale);
            let bad_zero = is_zero & nz32(u) & (1 - bad_scale);
            let bad_sat = (is_sat & nz32(u ^ 0x7E)) | bad_zero;

            // Exact bracket key comparison when `!is_zero && !is_sat && !is_bad && !code_nan && !bad_scale`.
            let key_y = (((e_scaled + 512) as u64) << 23) | (frac23 as u64);
            let is_u_norm = nz32(c_exp);
            let is_binade = (1 - nz32(c_man)) & (1u32.wrapping_sub(c_exp) >> 31);
            let has_lo = nz32(u);
            let v_lo_sub = sel32(has_lo, (2 * c_man).wrapping_sub(1), 1);
            let v_lo_nrm = sel32(is_binade, 31, 15 + 2 * c_man);
            let e_lo_nrm = (c_exp as i32) - 11 - (is_binade as i32);
            let v_lo = sel32(is_u_norm, v_lo_nrm, v_lo_sub);
            let e_lo = sel32(is_u_norm, e_lo_nrm as u32, (-10i32) as u32) as i32;
            let key_lo = pack_dyadic5_cf(v_lo, e_lo);

            let has_hi = nz32(u ^ 126);
            let v_hi = sel32(is_u_norm, 17 + 2 * c_man, 1 + 2 * c_man);
            let e_hi = sel32(is_u_norm, ((c_exp as i32) - 11) as u32, (-10i32) as u32) as i32;
            let key_hi = pack_dyadic5_cf(v_hi, e_hi);

            let is_odd = (u & 1) as u64;
            let lt_lo = borrow64(key_y, key_lo);
            let eq_lo = 1 - nz64(key_y ^ key_lo);
            let gt_hi = borrow64(key_hi, key_y);
            let eq_hi = 1 - nz64(key_y ^ key_hi);
            let too_lo = (has_lo as u64) & (lt_lo | (eq_lo & is_odd));
            let too_hi = (has_hi as u64) & (gt_hi | (eq_hi & is_odd));
            let check_brk = valid & (1 - is_sat) & (1 - code_nan);
            let bad_bracket = ((too_lo | too_hi) as u32) & check_brk;

            let want_field = code_to_field_cf(c_sign, c_exp, c_man, scale_f);
            let non_canon = 1 - (borrow64(field_val, GOLDILOCKS_P) as u32);
            let field_diff = nz64(field_val ^ want_field) as u32;
            let bad_field = (non_canon | field_diff) & (1 - code_nan) & (1 - is_bad) & (1 - bad_scale);

            (is_bad * BAD_NONFINITE)
                | (code_nan * BAD_CODE_NAN)
                | (bad_sign * BAD_SIGN)
                | (bad_sat * BAD_SAT)
                | (bad_bracket * BAD_BRACKET)
                | (bad_field * BAD_FIELD)
                | (bad_scale * BAD_SCALE)
        }

        /// Constant-flow twin of `tv_recast_a11_gain_one` in `cuda/tv/recast_a11.cu`.
        pub fn gain_fp32_cf(w: u32, pow2_m149_f: u64) -> (u64, u32) {
            let sign = w >> 31;
            let e_in = (w >> 23) & 0xFF;
            let f_in = w & 0x007F_FFFF;
            let is_bad = 254u32.wrapping_sub(e_in) >> 31;
            let h_in = nz32(e_in);
            let m24 = (f_in | (h_in << 23)) as u64;
            let exp_pos = (e_in + (1 - h_in)) - 1;
            let lo5 = exp_pos & 31;
            let b5 = ((exp_pos >> 5) & 1) as u64;
            let b6 = ((exp_pos >> 6) & 1) as u64;
            let b7 = ((exp_pos >> 7) & 1) as u64;

            let mut acc = m24 << lo5;
            acc = sel64(b5, tv_fmul_cf(acc, 1u64 << 32), acc);
            acc = sel64(b6, tv_fmul_cf(acc, GOLDILOCKS_EPS), acc);
            acc = sel64(b7, tv_fmul_cf(acc, GOLDILOCKS_P - (1u64 << 32)), acc);
            let pos = tv_fmul_cf(acc, pow2_m149_f);
            let neg = GOLDILOCKS_P.wrapping_sub(pos) & 0u64.wrapping_sub(nz64(pos));
            let val = sel64(sign as u64, neg, pos) & 0u64.wrapping_sub((1 - is_bad) as u64);
            (val, is_bad)
        }
    }

    /// Deterministic Llama Nano 8M (`8,655,104` params) KAT generator and pinned
    /// SHA-256 digests matching `cuda/tv/recast_a11.cu` (`-DTV_RECAST_A11_MAIN`) bit-for-bit.
    pub mod kat {
        use super::*;

        /// Pinned 3-way parity SHA-256 digests (CPU == H100 SXM == H100 PCIe).
        pub const NANO8M_CODES_SHA256: &str =
            "16e21f9375233ca40dda461f5a372a0dd76f26634b45108fbb37be85abe345db";
        pub const NANO8M_MR14_SHA256: &str =
            "dc51505364eaa7f602a2299f02f0f560417ba1dcc59b2a139755ab6b2d460f15";

        #[inline]
        pub fn splitmix64(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        #[inline]
        pub fn synth_weight_fp32(state: &mut u64, exp_base: u32) -> u32 {
            let r = splitmix64(state);
            let sign = ((r >> 63) as u32) << 31;
            let sel = (r & 0x3FF) as u32;
            if sel == 0 {
                return sign;
            }
            if sel == 1 {
                return sign | (((r >> 10) as u32) & 0x007F_FFFF) | 1;
            }
            let e_off = ((r >> 10) & 7) as u32;
            let exp = (exp_base + e_off).min(254);
            let man = ((r >> 16) as u32) & 0x007F_FFFF;
            sign | (exp << 23) | man
        }

        #[inline]
        pub fn synth_gain_fp32(state: &mut u64) -> u32 {
            let r = splitmix64(state);
            let exp = 126u32 + ((r & 1) as u32);
            let man = ((r >> 8) as u32) & 0x007F_FFFF;
            (exp << 23) | man
        }

        #[derive(Clone, Copy, Debug)]
        pub struct NanoTensorSpec {
            pub len: usize,
            pub is_gain: bool,
            pub s_t: i32,
            pub exp_base: u32,
        }

        /// Exact 74-tensor schedule (`8,655,104` params: 57 weight matrices + 17 gains).
        pub fn llama_nano_8m_schedule() -> Vec<NanoTensorSpec> {
            let mut v = Vec::with_capacity(NANO_NUM_WEIGHT_TENSORS + NANO_NUM_NORM_GAINS);
            v.push(NanoTensorSpec { len: 1_048_576, is_gain: false, s_t: 11, exp_base: 118 });
            for l in 0..NANO_NUM_LAYERS {
                let s_off = (l as i32 % 5) - 2;
                v.push(NanoTensorSpec { len: 262_144, is_gain: false, s_t: 10 + s_off, exp_base: 119 });
                v.push(NanoTensorSpec { len: 262_144, is_gain: false, s_t: 10 + s_off, exp_base: 119 });
                v.push(NanoTensorSpec { len: 262_144, is_gain: false, s_t: 11 + s_off, exp_base: 118 });
                v.push(NanoTensorSpec { len: 65_536, is_gain: false, s_t: 9 + s_off, exp_base: 120 });
                v.push(NanoTensorSpec { len: 65_536, is_gain: false, s_t: 9 + s_off, exp_base: 120 });
                v.push(NanoTensorSpec { len: 16_384, is_gain: false, s_t: 8 + s_off, exp_base: 121 });
                v.push(NanoTensorSpec { len: 16_384, is_gain: false, s_t: 8 + s_off, exp_base: 121 });
                v.push(NanoTensorSpec { len: NANO_D_MODEL, is_gain: true, s_t: 0, exp_base: 127 });
                v.push(NanoTensorSpec { len: NANO_D_MODEL, is_gain: true, s_t: 0, exp_base: 127 });
            }
            v.push(NanoTensorSpec { len: NANO_D_MODEL, is_gain: true, s_t: 0, exp_base: 127 });
            v
        }

        pub const NANO_KAT_SEED: u64 = 0x4131_315F_4E41_4E4Fu64;

        /// Compute SHA-256 over all E4M3 codes (57 weight tensors) and all
        /// Montgomery Goldilocks `MR14` cells (74 tensors, `8,655,104` words).
        pub fn run_llama_nano_8m_kat() -> ([u8; 32], [u8; 32], usize, usize) {
            let sched = llama_nano_8m_schedule();
            let mut rng = NANO_KAT_SEED;
            let mut h_codes = Sha256::new();
            let mut h_mr14 = Sha256::new();
            let mut weight_count = 0usize;
            let mut gain_count = 0usize;
            let b_m135_m = base_m135_mont();

            for spec in &sched {
                if !spec.is_gain {
                    let mut cbuf = vec![0u8; spec.len];
                    let mut fbuf = vec![0u8; spec.len * 8];
                    for i in 0..spec.len {
                        let w = synth_weight_fp32(&mut rng, spec.exp_base);
                        let rec = recast_fp32_bits(w, spec.s_t).expect("finite weight");
                        let (tc, tf, tbad) = twin::recast_fp32_cf(w, spec.s_t, b_m135_m);
                        assert_eq!(tbad, 0);
                        assert_eq!(tc, rec.code);
                        assert_eq!(tf, rec.field_mont);
                        cbuf[i] = rec.code;
                        fbuf[i * 8..(i + 1) * 8].copy_from_slice(&rec.field_mont.to_le_bytes());
                    }
                    h_codes.update(&cbuf);
                    h_mr14.update(&fbuf);
                    weight_count += spec.len;
                } else {
                    let mut fbuf = vec![0u8; spec.len * 8];
                    let pow_m149_m = gl_to_mont(gl_pow2(-149));
                    for i in 0..spec.len {
                        let w = synth_gain_fp32(&mut rng);
                        let rec = gain_fp32_to_field(w).expect("finite gain");
                        let (tf, tbad) = twin::gain_fp32_cf(w, pow_m149_m);
                        assert_eq!(tbad, 0);
                        assert_eq!(tf, rec.field_mont);
                        fbuf[i * 8..(i + 1) * 8].copy_from_slice(&rec.field_mont.to_le_bytes());
                    }
                    h_mr14.update(&fbuf);
                    gain_count += spec.len;
                }
            }

            (h_codes.finalize().into(), h_mr14.finalize().into(), weight_count, gain_count)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::support::{A11Mutant, kat, twin, verify_recast_record_mutant};
    use super::*;
    use crate::dyadic::Dyadic;
    use crate::fp32::Fp32;
    use crate::fp8::{Fp8, Fp8Grid};
    use crate::scale::scaled_weight_field;
    use crate::tv::scale_a17_ref::ue8m0_from_fp32_bits;
    use ark_ff::PrimeField;
    use rayon::prelude::*;

    fn oracle_ocp_e4m3_u128(w_fp32: u32, s_t: i32) -> (u8, bool) {
        let sign = ((w_fp32 >> 31) & 1) as u8;
        let e_in = (w_fp32 >> 23) & 0xFF;
        let f_in = w_fp32 & 0x007F_FFFF;
        assert_ne!(e_in, 255);
        if (w_fp32 & 0x7FFF_FFFF) == 0 {
            return (0x00, false);
        }
        let m_in: u128 = if e_in == 0 { f_in as u128 } else { ((1u32 << 23) | f_in) as u128 };
        let exp_y = (if e_in == 0 { -149 } else { (e_in as i32) - 150 }) + s_t;

        if cmp_pos_dyadic(m_in, exp_y, 7, 6) != std::cmp::Ordering::Less {
            return ((sign << 7) | 0x7E, true);
        }
        let mut lo_u = 0u8;
        let mut hi_u = 126u8;
        while lo_u < hi_u {
            let mid = (lo_u + hi_u) / 2;
            let (_, hi_bound) = ocp_e4m3_bracket(mid);
            let (mh, eh) = hi_bound.unwrap();
            let ord = cmp_pos_dyadic(m_in, exp_y, mh, eh);
            let in_left = match ord {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => (mid & 1) == 0,
                std::cmp::Ordering::Greater => false,
            };
            if in_left {
                hi_u = mid;
            } else {
                lo_u = mid + 1;
            }
        }
        ((sign << 7) | lo_u, false)
    }

    fn hex32(bytes: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for &b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    #[test]
    fn scale_rs_and_fp8_parity_all_254_exps_and_all_136_safe_scales() {
        let mut mantissas: Vec<u32> = vec![
            0x000000, 0x000001, 0x000002, 0x07FFFF, 0x080000, 0x080001,
            0x3FFFFF, 0x400000, 0x400001, 0x57FFFF, 0x580000, 0x580001,
            0x5FFFFF, 0x600000, 0x600001, 0x77FFFF, 0x780000, 0x780001,
            0x7FFFFE, 0x7FFFFF,
        ];
        for q in 0..8u32 {
            let base = q << 20;
            let mid = base + 0x080000;
            for d in [-1i32, 0, 1] {
                if let Some(v) = base.checked_add_signed(d) {
                    if v < (1 << 23) {
                        mantissas.push(v);
                    }
                }
                if let Some(v) = mid.checked_add_signed(d) {
                    if v < (1 << 23) {
                        mantissas.push(v);
                    }
                }
            }
        }
        mantissas.sort_unstable();
        mantissas.dedup();

        let b_m135_c = base_m135_canon();
        let b_m135_m = base_m135_mont();

        // Verify device 8-bit-select scale factor matches host exact power for ALL 136 safe scales.
        for s_t in A11_MIN_SCALE_SAFE..=A11_MAX_SCALE {
            assert_eq!(twin::dev_scale_factor_cf(s_t, b_m135_c), scale_factor_canon(s_t));
            assert_eq!(twin::dev_scale_factor_cf(s_t, b_m135_m), scale_factor_mont(s_t));
        }

        let key_scales = [-9, -6, -1, 0, 1, 6, 12, 64, 126];
        let mut checked = 0u64;
        for &s_t in &key_scales {
            let scale_f64 = 2.0f64.powi(s_t);
            for e_in in 0..255u32 {
                for &f_in in &mantissas {
                    for sign in [0u32, 1u32] {
                        let bits = (sign << 31) | (e_in << 23) | f_in;
                        let rec = recast_fp32_bits(bits, s_t).unwrap();
                        let (oc, osat) = oracle_ocp_e4m3_u128(bits, s_t);
                        assert_eq!((rec.code, rec.saturated), (oc, osat), "oracle bits={bits:#x} s={s_t}");

                        let x_scaled = (f32::from_bits(bits) as f64) * scale_f64;
                        let fp8_ref = Fp8::quantize_on(Fp8Grid::Ocp448, x_scaled);
                        assert_eq!(rec.code as u32, fp8_ref.to_bits(), "fp8 bits={bits:#x} s={s_t}");
                        let swf = scaled_weight_field(&[fp8_ref], s_t)[0];
                        assert_eq!(rec.field_canon, swf.into_bigint().0[0], "canon bits={bits:#x} s={s_t}");
                        assert_eq!(rec.field_mont, swf.0.0[0], "mont bits={bits:#x} s={s_t}");
                        assert_eq!(code_to_goldilocks(rec.code, s_t).unwrap(), swf);

                        verify_recast_record(bits, s_t, &rec).unwrap();
                        let (tc, tf, tbad) = twin::recast_fp32_cf(bits, s_t, b_m135_m);
                        assert_eq!((tc, tf, tbad), (rec.code, rec.field_mont, 0));
                        assert_eq!(twin::verify_recast_cf(bits, s_t, b_m135_m, tc, tf), 0);
                        checked += 1;
                    }
                }
            }
        }

        // Sweep every single safe s_T in -9..=126 across E4M3 bin boundaries.
        for s_t in A11_MIN_SCALE_SAFE..=A11_MAX_SCALE {
            let scale_f64 = 2.0f64.powi(s_t);
            for e_off in -12..=11i32 {
                let e_raw = 127 - s_t + e_off;
                if !(0..=254).contains(&e_raw) {
                    continue;
                }
                for &f_in in &[0u32, 1, 0x080000, 0x580000, 0x5FFFFF, 0x600000, 0x780000, 0x7FFFFF] {
                    for sign in [0u32, 1u32] {
                        let bits = (sign << 31) | ((e_raw as u32) << 23) | f_in;
                        let rec = recast_fp32_bits(bits, s_t).unwrap();
                        let fp8_ref = Fp8::quantize_on(Fp8Grid::Ocp448, (f32::from_bits(bits) as f64) * scale_f64);
                        let swf = scaled_weight_field(&[fp8_ref], s_t)[0];
                        assert_eq!(rec.code as u32, fp8_ref.to_bits());
                        assert_eq!(rec.field_canon, swf.into_bigint().0[0]);
                        assert_eq!(rec.field_mont, swf.0.0[0]);
                        verify_recast_record(bits, s_t, &rec).unwrap();
                        let (tc, tf, tbad) = twin::recast_fp32_cf(bits, s_t, b_m135_m);
                        assert_eq!((tc, tf, tbad), (rec.code, rec.field_mont, 0));
                        assert_eq!(twin::verify_recast_cf(bits, s_t, b_m135_m, tc, tf), 0);
                        checked += 1;
                    }
                }
            }
        }
        // Verify exact -0.0 -> 0x00 and nonzero negative underflow -> 0x80 (both field 0).
        let nz_neg = recast_fp32_bits(0x8000_0000, 0).unwrap();
        assert_eq!((nz_neg.code, nz_neg.field_canon, nz_neg.field_mont), (0x00, 0, 0));
        let uf_neg = recast_fp32_bits(0x8000_0001, 0).unwrap();
        assert_eq!((uf_neg.code, uf_neg.field_canon, uf_neg.field_mont), (0x80, 0, 0));
        assert!(checked > 200_000);
    }

    #[test]
    #[ignore = "exhaustive 2^31 sweep (~5s); run with -- --ignored"]
    fn exhaustive_all_2_to_31_fp32_magnitudes_parity_and_verify() {
        let s_t = 0i32;
        let b_m135_m = base_m135_mont();
        let total: u64 = (0..255u32)
            .into_par_iter()
            .map(|e_in| {
                let mut n = 0u64;
                let base = e_in << 23;
                for f_in in 0..(1u32 << 23) {
                    let bits = base | f_in;
                    let rec = recast_fp32_bits(bits, s_t).unwrap();
                    assert_ne!(rec.code & 0x7F, OCP_E4M3_NAN_MAG);
                    let (tc, tf, tbad) = twin::recast_fp32_cf(bits, s_t, b_m135_m);
                    assert_eq!(tbad, 0);
                    assert_eq!(tc, rec.code);
                    assert_eq!(tf, rec.field_mont);
                    assert_eq!(twin::verify_recast_cf(bits, s_t, b_m135_m, tc, tf), 0);
                    if (f_in & 0xFF) == 0 || (f_in & 0x7FFFF) <= 2 || (f_in & 0x7FFFF) >= 0x7FFFE {
                        let (oc, osat) = oracle_ocp_e4m3_u128(bits, s_t);
                        assert_eq!((rec.code, rec.saturated), (oc, osat));
                        verify_recast_record(bits, s_t, &rec).unwrap();
                        let nbits = bits | 0x8000_0000;
                        let nrec = recast_fp32_bits(nbits, s_t).unwrap();
                        verify_recast_record(nbits, s_t, &nrec).unwrap();
                        let (ntc, ntf, ntbad) = twin::recast_fp32_cf(nbits, s_t, b_m135_m);
                        assert_eq!((ntc, ntf, ntbad), (nrec.code, nrec.field_mont, 0));
                        assert_eq!(twin::verify_recast_cf(nbits, s_t, b_m135_m, ntc, ntf), 0);
                    }
                    n += 1;
                }
                n
            })
            .sum();
        assert_eq!(total, 255u64 * (1u64 << 23));
    }

    #[test]
    fn refuses_all_nan_inf_and_unsafe_scales() {
        let bad_words = [
            0x7F80_0000u32,
            0xFF80_0000u32,
            0x7FC0_0000u32,
            0xFFC0_0001u32,
            0x7F80_0001u32,
            0xFFFF_FFFFu32,
        ];
        let b_m135_m = base_m135_mont();
        for &w in &bad_words {
            assert_eq!(recast_fp32_bits(w, 0), Err(A11Error::NonFinite { bits: w }));
            assert_eq!(gain_fp32_to_field(w), Err(A11Error::NonFinite { bits: w }));
            let (_, _, tbad) = twin::recast_fp32_cf(w, 0, b_m135_m);
            assert_eq!(tbad, 1);
            assert_ne!(twin::verify_recast_cf(w, 0, b_m135_m, 0, 0) & twin::BAD_NONFINITE, 0);
            let (_, gbad) = twin::gain_fp32_cf(w, gl_to_mont(gl_pow2(-149)));
            assert_eq!(gbad, 1);
        }
        // P1-5: s_T < -9 (including -10) and s_T > 126 MUST be refused on CPU and flagged on GPU twin.
        for bad_s in [i32::MIN, -127, -126, -10, 127, i32::MAX] {
            assert_eq!(recast_fp32_bits(0x3F80_0000, bad_s), Err(A11Error::ScaleRange { s_t: bad_s }));
            assert_eq!(code_to_field_canon(0x38, bad_s), Err(A11Error::ScaleRange { s_t: bad_s }));
            let dummy = RecastRecord { code: 0x38, saturated: false, field_canon: 1, field_mont: GOLDILOCKS_EPS };
            assert_eq!(verify_recast_record(0x3F80_0000, bad_s, &dummy), Err(A11Error::ScaleRange { s_t: bad_s }));
            let (tc, tf, tbad) = twin::recast_fp32_cf(0x3F80_0000, bad_s, b_m135_m);
            assert_eq!((tc, tf, tbad), (0, 0, 1));
            assert_ne!(twin::verify_recast_cf(0x3F80_0000, bad_s, b_m135_m, 0x38, GOLDILOCKS_EPS) & twin::BAD_SCALE, 0);
        }
        // Boundary s_T = -9 MUST pass and keep |W| <= 229,376 (exact integer in Goldilocks).
        let r_m9 = recast_fp32_bits(229_376.0f32.to_bits(), -9).unwrap();
        assert_eq!((r_m9.code, r_m9.saturated, r_m9.field_canon), (0x7E, true, 229_376));
        verify_recast_record(229_376.0f32.to_bits(), -9, &r_m9).unwrap();

        assert_eq!(code_to_field_canon(0x7F, 0), Err(A11Error::CodeNaN { code: 0x7F }));
        assert_eq!(code_to_field_canon(0xFF, 0), Err(A11Error::CodeNaN { code: 0xFF }));
        assert_ne!(twin::verify_recast_cf(0x3F80_0000, 0, b_m135_m, 0x7F, 0) & twin::BAD_CODE_NAN, 0);
        assert_ne!(twin::verify_recast_cf(0x3F80_0000, 0, b_m135_m, 0xFF, 0) & twin::BAD_CODE_NAN, 0);
    }

    #[test]
    fn rmsnorm_17_gains_4352_words_exact_and_fp32_parity() {
        let pow_m149_m = gl_to_mont(gl_pow2(-149));
        let corners = [
            0x0000_0000u32,
            0x8000_0000u32,
            0x0000_0001u32,
            0x8000_0001u32,
            0x007F_FFFFu32,
            0x0080_0000u32,
            0x3F80_0000u32,
            0xBF80_0000u32,
            0x3F7F_FFFFu32,
            0x3F80_0001u32,
            0x7F7F_FFFFu32,
            0xFF7F_FFFFu32,
        ];
        for &w in &corners {
            let rec = gain_fp32_to_field(w).unwrap();
            verify_gain_record(w, &rec).unwrap();
            let fp32_ref = Fp32 {
                sign: (w >> 31) != 0,
                exp: (w >> 23) & 0xFF,
                mantissa: w & 0x007F_FFFF,
            };
            let g_ref: Goldilocks = fp32_ref.to_field();
            assert_eq!(rec.field_canon, g_ref.into_bigint().0[0], "gain canon {w:#x}");
            assert_eq!(rec.field_mont, g_ref.0.0[0], "gain mont {w:#x}");
            let (tf, tbad) = twin::gain_fp32_cf(w, pow_m149_m);
            assert_eq!((tf, tbad), (rec.field_mont, 0));
        }
        assert_eq!(gain_fp32_to_field(0x8000_0000).unwrap(), GainRecord { field_canon: 0, field_mont: 0 });
        assert_eq!(gain_fp32_to_field(0x3F80_0000).unwrap().field_canon, 1);
        let mut bad_g = gain_fp32_to_field(0x3F80_0000).unwrap();
        bad_g.field_canon += 1;
        bad_g.field_mont = gl_to_mont(bad_g.field_canon);
        assert!(matches!(verify_gain_record(0x3F80_0000, &bad_g), Err(A11Error::FieldCanonMismatch { .. })));

        let mut rng = 0x4741_494E_5F31_3700u64;
        let gains: Vec<u32> = (0..NANO_NORM_GAIN_WORDS).map(|_| kat::synth_gain_fp32(&mut rng)).collect();
        let (canons, monts) = recast_gains_exact(&gains).unwrap();
        assert_eq!(canons.len(), NANO_NORM_GAIN_WORDS);
        verify_gains_tensor(&gains, &monts).unwrap();
        let gcells = recast_gains_goldilocks(&gains).unwrap();
        for i in 0..NANO_NORM_GAIN_WORDS {
            assert_eq!(gcells[i].0.0[0], monts[i]);
        }
        let mut monts_bad = monts.clone();
        monts_bad[4351] = (monts_bad[4351] + 1) % GOLDILOCKS_P;
        assert!(verify_gains_tensor(&gains, &monts_bad).is_err());
    }

    #[test]
    fn a17_sign_convention_roundtrip_and_mr14_accuracy() {
        let samples = [1e-4f32, -0.0097, 0.01, -0.25, 1.0, -7.25, 448.0, -1000.0, 229_376.0];
        for &x in &samples {
            let bits = x.to_bits();
            let e_a17 = ue8m0_from_fp32_bits(bits & 0x7FFF_FFFF).unwrap().unwrap();
            let s_t = s_t_from_a17_exp(e_a17);
            let rec = recast_fp32_from_a17_exp(bits, e_a17).unwrap();
            assert_eq!(rec, recast_fp32_bits(bits, s_t).unwrap());
            verify_recast_record(bits, s_t, &rec).unwrap();
            let fp8 = Fp8::from_bits(rec.code as u32);
            let approx_x = fp8.dequantize() * 2.0f64.powi(-s_t);
            let rel_err = (approx_x - (x as f64)).abs() / (x as f64).abs();
            assert!(rel_err <= 0.0625, "x={x} e_a17={e_a17} s_t={s_t} approx={approx_x} rel={rel_err}");
        }
    }

    #[test]
    fn verifier_four_mutants_all_killed_by_paired_forgeries() {
        let mk_forged = |code: u8, saturated: bool, s_t: i32| -> RecastRecord {
            let field_canon = code_to_field_canon(code, s_t).unwrap();
            let field_mont = gl_to_mont(field_canon);
            RecastRecord { code, saturated, field_canon, field_mont }
        };

        let w_sat = 500.0f32.to_bits();
        let f_sat = mk_forged(0x7C, true, 0);
        let w_tie = 1.0625f32.to_bits();
        let f_tie = mk_forged(0x39, false, 0);
        let w_sub = (3.25f32 * 2.0f32.powi(-9)).to_bits();
        let f_sub = mk_forged(0x05, false, 0);
        let w_sgn = 1.5f32.to_bits();
        let f_sgn = mk_forged(0xBC, false, 0);

        let pairs: [(A11Mutant, u32, RecastRecord); 4] = [
            (A11Mutant::SkipSaturate, w_sat, f_sat),
            (A11Mutant::SkipTieEven, w_tie, f_tie),
            (A11Mutant::SkipSubnormal, w_sub, f_sub),
            (A11Mutant::SkipSign, w_sgn, f_sgn),
        ];

        let b_m135_m = base_m135_mont();
        for &(m, w, forged) in &pairs {
            let honest = recast_fp32_bits(w, 0).unwrap();
            verify_recast_record(w, 0, &honest).unwrap();
            verify_recast_record_mutant(w, 0, &honest, m).unwrap();
            assert!(verify_recast_record(w, 0, &forged).is_err(), "spec must refuse {m:?}");
            assert!(verify_recast_record_mutant(w, 0, &forged, m).is_ok(), "mutant {m:?} must accept");
            assert_ne!(twin::verify_recast_cf(w, 0, b_m135_m, forged.code, forged.field_mont), 0);
        }
        assert_eq!(A11Mutant::ALL.len(), 4);
    }

    #[test]
    fn llama_nano_8m_kat_digest_and_verify() {
        let sched = kat::llama_nano_8m_schedule();
        assert_eq!(sched.len(), NANO_NUM_WEIGHT_TENSORS + NANO_NUM_NORM_GAINS);
        let w_sum: usize = sched.iter().filter(|s| !s.is_gain).map(|s| s.len).sum();
        let g_sum: usize = sched.iter().filter(|s| s.is_gain).map(|s| s.len).sum();
        assert_eq!(w_sum, NANO_WEIGHT_WORDS);
        assert_eq!(g_sum, NANO_NORM_GAIN_WORDS);
        assert_eq!(w_sum + g_sum, NANO_TOTAL_PARAMS);
        assert_eq!(w_sum + g_sum + sched[0].len, NANO_MR14_CELLS);

        let (codes_sha, mr14_sha, w_cnt, g_cnt) = kat::run_llama_nano_8m_kat();
        assert_eq!((w_cnt, g_cnt), (NANO_WEIGHT_WORDS, NANO_NORM_GAIN_WORDS));
        let codes_hex = hex32(&codes_sha);
        let mr14_hex = hex32(&mr14_sha);
        assert_eq!(codes_hex, kat::NANO8M_CODES_SHA256, "codes_sha256 pin mismatch");
        assert_eq!(mr14_hex, kat::NANO8M_MR14_SHA256, "mr14_sha256 pin mismatch");
        eprintln!("A11_NANO8M_CPU codes_sha256={codes_hex} mr14_sha256={mr14_hex}");
    }
}
