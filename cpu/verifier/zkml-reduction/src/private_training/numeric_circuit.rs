//! Private exact casts for the original simplified FP8/BF16 CPU formats.
//!
//! Both original quantizers use nearest rounding with half ties AWAY from zero;
//! BF16 additionally flushes |x|<2^-14. This is deliberately not a claim about
//! IEEE/native GPU casts. All gates depend only on a fixed public profile, never
//! on the private sign, leading-bit position, rounding branch or output value.
//! Input signed magnitudes are <2^62 at source_frac; this makes their encoding
//! injective over Goldilocks. Powers, shifts and rounding are checked with bits,
//! not an arbitrary half-ULP tolerance or a witness-selected host-only branch.
use super::arithmetic::{Circuit, Linear, Wire};
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks as B;
use crate::wide;
use ark_ff::{One, Zero};

pub const MAGNITUDE_BITS: usize = 62;
pub const MAX_ELEMENTS: usize = 256;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Fp8,
    Bf16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastProfile {
    pub format: Format,
    /// Private source is interpreted as signed_magnitude * 2^-source_frac.
    pub source_frac: u32,
    /// Quantize signed_magnitude * 2^-target_frac, allowing an explicit scale.
    pub target_frac: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    InputDomain,
}
impl CastProfile {
    pub fn validate(&self) -> Result<(), Error> {
        if self.source_frac > 62 || self.target_frac > 62 {
            return Err(Error::Profile);
        }
        Ok(())
    }
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
}
fn decoded(profile: &CastProfile, values: &[B]) -> Result<Vec<(bool, u64)>, Error> {
    profile.validate()?;
    if values.is_empty() || values.len() > MAX_ELEMENTS {
        return Err(Error::Length);
    }
    values
        .iter()
        .map(|&v| {
            wide::decompose_exact_dyadic(v, profile.source_frac, MAGNITUDE_BITS as u32)
                .ok_or(Error::InputDomain)
        })
        .collect()
}
pub fn cast_values(profile: &CastProfile, inputs: &[B]) -> Result<Vec<B>, Error> {
    decoded(profile, inputs)?
        .into_iter()
        .map(|(sign, mag)| {
            Ok(match profile.format {
                Format::Fp8 => {
                    Fp8::quantize_dyadic(sign, mag, -(profile.target_frac as i32)).to_field::<B>()
                }
                Format::Bf16 => {
                    Bf16::quantize_dyadic(sign, mag, -(profile.target_frac as i32)).to_field::<B>()
                }
            })
        })
        .collect()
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
    fn gate(&mut self, a: Linear, b: Linear, c: Linear) {
        self.c.assert_product(a, b, c)
    }
    fn zero(&mut self, l: Linear) {
        self.c.assert_zero(l)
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
    fn linear(&mut self, l: Linear) -> Wire {
        let value = l.iter().map(|&(w, c)| self.c.witness[w] * c).sum();
        let w = self.alloc(value);
        let mut l = l;
        l.push((w, -B::one()));
        self.zero(l);
        w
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
    fn rounded_magnitude(&mut self, bits: &[Wire], shift: i32, leading: usize) -> Wire {
        let mut l = vec![];
        for (j, &bit) in bits.iter().enumerate().take(leading + 1) {
            if j as i32 >= shift {
                l.push((bit, wide::pow2::<B>(j as i32 - shift)))
            }
        }
        // For nonnegative magnitudes, adding the highest discarded bit is
        // exactly round-to-nearest with midpoint ties away from zero.
        if shift > 0 && (shift as usize) <= MAGNITUDE_BITS {
            l.push((bits[shift as usize - 1], B::one()))
        }
        self.linear(l)
    }
    fn candidate(&mut self, p: &CastProfile, bits: &[Wire], leading: usize) -> Wire {
        let exponent = leading as i32 - p.target_frac as i32;
        match p.format {
            Format::Fp8 if exponent > 8 => self.linear(vec![(0, B::from(480u64))]),
            Format::Fp8 if exponent < -6 => {
                let q = self.rounded_magnitude(bits, p.target_frac as i32 - 9, leading);
                self.linear(vec![(q, wide::pow2::<B>(-9))])
            }
            Format::Bf16 if exponent < crate::bf16::FTZ_EXP => self.linear(vec![]),
            format => {
                let mantissa_bits = match format {
                    Format::Fp8 => 3i32,
                    Format::Bf16 => 7i32,
                };
                let shift = leading as i32 - mantissa_bits;
                let q = self.rounded_magnitude(bits, shift, leading);
                let scale = wide::pow2::<B>(exponent - mantissa_bits);
                if format == Format::Fp8 && exponent == 8 {
                    // Only a rounded mantissa of16 would carry beyond the
                    // format's maximum. Clamp16 to15 exactly as quantize_fields.
                    let mut carry = if shift > 0 {
                        bits[shift as usize - 1]
                    } else {
                        self.linear(vec![])
                    };
                    for j in shift.max(0) as usize..=leading {
                        carry = self.mul(carry, bits[j]);
                    }
                    self.linear(vec![(q, scale), (carry, -scale)])
                } else {
                    self.linear(vec![(q, scale)])
                }
            }
        }
    }
}

/// [cast-input, cast-output] are private boundary groups in row-major order.
/// Caller-provided output values are constrained, never merely host-compared.
pub fn compile_cast(profile: &CastProfile, inputs: &[B], outputs: &[B]) -> Result<Compiled, Error> {
    let source = decoded(profile, inputs)?;
    if outputs.len() != inputs.len() {
        return Err(Error::Length);
    }
    let mut b = Builder::new();
    let input = inputs.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
    let output = outputs.iter().map(|&v| b.alloc(v)).collect::<Vec<_>>();
    for (i, (sign, mag)) in source.into_iter().enumerate() {
        let sign = b.bit(sign);
        let mut bits = vec![];
        let mut magnitude = vec![];
        for j in 0..MAGNITUDE_BITS {
            let bit = b.bit((mag >> j) & 1 != 0);
            bits.push(bit);
            magnitude.push((bit, B::from(1u64 << j)))
        }
        let m = b.linear(magnitude);
        let negative = b.mul(sign, m);
        b.zero(vec![
            (input[i], wide::pow2::<B>(profile.source_frac as i32)),
            (m, -B::one()),
            (negative, B::from(2u64)),
        ]);
        let mut higher_zero = 0usize;
        let mut terms = vec![];
        for leading in (0..MAGNITUDE_BITS).rev() {
            let selected = b.mul(higher_zero, bits[leading]);
            let candidate = b.candidate(profile, &bits, leading);
            terms.push(b.mul(selected, candidate));
            let bit_zero = b.linear(vec![(0, B::one()), (bits[leading], -B::one())]);
            higher_zero = b.mul(higher_zero, bit_zero);
        }
        let positive = b.linear(terms.into_iter().map(|w| (w, B::one())).collect());
        let negative = b.mul(sign, positive);
        b.zero(vec![
            (output[i], B::one()),
            (positive, -B::one()),
            (negative, B::from(2u64)),
        ]);
    }
    Ok(Compiled {
        circuit: b.c,
        groups: vec![("cast-input".into(), input), ("cast-output".into(), output)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fields(mags: &[i64], frac: u32) -> Vec<B> {
        mags.iter()
            .map(|&m| wide::fixed_point_to_field(m < 0, m.unsigned_abs(), frac))
            .collect()
    }
    fn check(p: CastProfile, mags: &[i64]) {
        let x = fields(mags, p.source_frac);
        let y = cast_values(&p, &x).unwrap();
        let c = compile_cast(&p, &x, &y).unwrap();
        c.circuit.check().unwrap();
    }
    #[test]
    fn casts_match_original_fp8_normal_subnormal_saturation_and_sign() {
        for f in [0, 5, 9, 12, 25, 62] {
            check(
                CastProfile {
                    format: Format::Fp8,
                    source_frac: f,
                    target_frac: f,
                },
                &[
                    0, 1, -1, 7, 8, 15, 16, 17, 29, 30, 31, 127, -128, 239, 240, 241, 255, 256,
                    257, 464, 479, 480, 481, 1000, 32767,
                ],
            );
        }
    }
    #[test]
    fn casts_match_original_bf16_ftz_rounding_and_carry() {
        for f in [0, 5, 10, 14, 15, 21, 30, 62] {
            check(
                CastProfile {
                    format: Format::Bf16,
                    source_frac: f,
                    target_frac: f,
                },
                &[
                    0, 1, -1, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1028, -1028, 65535,
                    65536,
                ],
            );
        }
    }
    #[test]
    fn cast_midpoint_ties_are_away_not_even() {
        let p = CastProfile {
            format: Format::Fp8,
            source_frac: 5,
            target_frac: 5,
        };
        let x = fields(&[34, -34], 5);
        let y = cast_values(&p, &x).unwrap();
        assert_eq!(y, fields(&[36, -36], 5));
        compile_cast(&p, &x, &y).unwrap().circuit.check().unwrap();
        let p = CastProfile {
            format: Format::Bf16,
            source_frac: 10,
            target_frac: 10,
        };
        let x = fields(&[1028, -1028], 10);
        assert_eq!(cast_values(&p, &x).unwrap(), fields(&[1032, -1032], 10));
    }
    #[test]
    fn cast_explicit_source_target_scale_is_checked() {
        for format in [Format::Fp8, Format::Bf16] {
            check(
                CastProfile {
                    format,
                    source_frac: 20,
                    target_frac: 7,
                },
                &[1, -1, 9, 1000, 200000],
            );
        }
    }
    #[test]
    fn cast_largest_centered_integer_domain_never_wraps() {
        let m = (1i64 << 61) - 1;
        for format in [Format::Fp8, Format::Bf16] {
            check(
                CastProfile {
                    format,
                    source_frac: 0,
                    target_frac: 0,
                },
                &[m, -m],
            );
        }
    }
    #[test]
    fn cast_wrong_outputs_and_input_bits_are_rejected() {
        let p = CastProfile {
            format: Format::Fp8,
            source_frac: 5,
            target_frac: 5,
        };
        let x = fields(&[34, -34], 5);
        let mut y = cast_values(&p, &x).unwrap();
        y[0] += B::one();
        assert!(compile_cast(&p, &x, &y).unwrap().circuit.check().is_err());
        let y = cast_values(&p, &x).unwrap();
        let compiled = compile_cast(&p, &x, &y).unwrap();
        // The sign bit is the first auxiliary witness after the boundary inputs
        // and outputs, independent of the reserved canonical wire count.
        let sign_wire = compiled.groups.iter().flat_map(|g| &g.1).max().unwrap() + 1;
        let mut c = compiled.circuit;
        c.witness[sign_wire] += B::one();
        assert!(c.check().is_err());
    }
    #[test]
    fn cast_topology_is_independent_of_private_branches() {
        for format in [Format::Fp8, Format::Bf16] {
            let p = CastProfile {
                format,
                source_frac: 20,
                target_frac: 20,
            };
            let x = fields(&[1, -32767, 0, 1000000], 20);
            let y = cast_values(&p, &x).unwrap();
            let a = compile_cast(&p, &x, &y).unwrap();
            let z = vec![B::zero(); 4];
            let b = compile_cast(&p, &z, &z).unwrap();
            assert_eq!(a.circuit.program, b.circuit.program);
        }
    }
    #[test]
    fn cast_profile_and_encodings_fail_closed() {
        let p = CastProfile {
            format: Format::Fp8,
            source_frac: 63,
            target_frac: 0,
        };
        assert!(p.validate().is_err());
        let p = CastProfile {
            format: Format::Fp8,
            source_frac: 0,
            target_frac: 0,
        };
        assert!(compile_cast(&p, &[], &[]).is_err());
        assert!(compile_cast(&p, &[B::one()], &[]).is_err());
        assert!(cast_values(&p, &[B::from(1u64 << 62)]).is_err());
    }
}
