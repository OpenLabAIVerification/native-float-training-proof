//! Proof messages for the canonical 57 Nano B3 weight-gradient rows.
//!
//! The version-3 step archive uses this codec for the masked output value,
//! `mu_t`, form-(b) round messages,
//! and masked finals. Row order, round widths and final counts come from
//! `nano_br14_wgrad_rows()` and each row's plan; none is a wire-controlled count.
//! Layouts, output points, mask homes and mask weights are absent. A caller
//! must derive those from its approved schedule/transcript, verify every GEMM,
//! and authenticate every closing claim. Decoding alone verifies no relation.
//!
//! Version 1 is `MAGIC || u32 VERSION || row messages`, all little-endian.
//! Each field element is exactly three canonical Goldilocks limbs. Changing
//! the canonical row table or plan requires an explicit format-version review.

#![forbid(unsafe_code)]

use super::b3_gemm_ver::{B3_GEMM_DEG_MAX, B3GemmProof, Br14TieUnit, NANO_BR14_WGRADS, nano_br14_wgrad_rows};
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Ext as E;
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAGIC: [u8; 8] = *b"TVB3WGRD";
pub const VERSION: u32 = 1;
/// A fixed ceiling in addition to the exact plan-derived length.
pub const MAX_ENCODED_BYTES: usize = 256 * 1024;
const HEADER_BYTES: usize = MAGIC.len() + 4;
const FIELD_BYTES: usize = 24;
const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

/// One row's messages; the enclosing index identifies its canonical row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3WgradMessage {
    /// Masked output value; its point and mask placement are caller-derived.
    pub value: E,
    pub proof: B3GemmProof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3WgradPayload {
    /// Exactly 57 messages, in `nano_br14_wgrad_rows()` order.
    pub units: Vec<B3WgradMessage>,
}

struct Shape {
    rounds: Vec<usize>,
    finals: usize,
}

fn shapes() -> Result<(Vec<Shape>, usize), WireError> {
    let rows = nano_br14_wgrad_rows().map_err(|_| WireError::BadFraming)?;
    if rows.len() != NANO_BR14_WGRADS {
        return Err(WireError::BadFraming);
    }
    let mut result = Vec::with_capacity(NANO_BR14_WGRADS);
    let mut length = HEADER_BYTES;
    for row in rows {
        let plan = row.spec.plan().map_err(|_| WireError::BadFraming)?;
        if !row.spec.kind.is_wgrad()
            || plan.total_rounds != plan.degs.len()
            || plan.degs.iter().any(|&d| d == 0 || d > B3_GEMM_DEG_MAX)
        {
            return Err(WireError::BadFraming);
        }
        let finals = row.spec.kind.n_atoms();
        let fields = plan.degs.iter().try_fold(2usize + finals, |n, &d| {
            n.checked_add(d).ok_or(WireError::BadLength)
        })?;
        length = length
            .checked_add(
                fields
                    .checked_mul(FIELD_BYTES)
                    .ok_or(WireError::BadLength)?,
            )
            .filter(|&n| n <= MAX_ENCODED_BYTES)
            .ok_or(WireError::BadLength)?;
        result.push(Shape {
            rounds: plan.degs,
            finals,
        });
    }
    Ok((result, length))
}

/// Exact encoded size for this format's canonical compiled-in plan.
pub fn encoded_len() -> Result<usize, WireError> {
    shapes().map(|(_, length)| length)
}

fn put_field(bytes: &mut Vec<u8>, value: &E) {
    let mut field = [0u8; FIELD_BYTES];
    value.write_le(&mut field);
    bytes.extend_from_slice(&field);
}

fn get_field(reader: &mut Reader<'_>) -> Result<E, WireError> {
    E::read_le(reader.take(FIELD_BYTES)?).ok_or(WireError::NonCanonical)
}

impl B3WgradPayload {
    fn check_proof(proof: &B3GemmProof, shape: &Shape) -> Result<(), WireError> {
        if proof.finals.len() != shape.finals
            || proof.rounds.len() != shape.rounds.len()
            || proof
                .rounds
                .iter()
                .zip(&shape.rounds)
                .any(|(r, &n)| r.len() != n)
        {
            return Err(WireError::BadLength);
        }
        Ok(())
    }

    fn check_shape(&self, expected: &[Shape]) -> Result<(), WireError> {
        if self.units.len() != expected.len() {
            return Err(WireError::BadLength);
        }
        for (unit, shape) in self.units.iter().zip(expected) {
            Self::check_proof(&unit.proof, shape)?;
        }
        Ok(())
    }

    /// Copies messages only. This does not approve the source units' layouts
    /// or masks; they are deliberately not represented by this format.
    pub fn from_units(units: &[Br14TieUnit]) -> Result<Self, WireError> {
        let (expected, _) = shapes()?;
        if units.len() != expected.len() {
            return Err(WireError::BadLength);
        }
        for (unit, shape) in units.iter().zip(&expected) {
            Self::check_proof(&unit.proof, shape)?;
        }
        let payload = Self {
            units: units
                .iter()
                .map(|unit| B3WgradMessage {
                    value: unit.value,
                    proof: unit.proof.clone(),
                })
                .collect(),
        };
        Ok(payload)
    }

    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        let (expected, length) = shapes()?;
        self.check_shape(&expected)?;
        let mut bytes = Vec::with_capacity(length);
        bytes.extend_from_slice(&MAGIC);
        wire::put_u32(&mut bytes, VERSION);
        for unit in &self.units {
            put_field(&mut bytes, &unit.value);
            put_field(&mut bytes, &unit.proof.mu_t);
            for round in &unit.proof.rounds {
                for field in round {
                    put_field(&mut bytes, field);
                }
            }
            for field in &unit.proof.finals {
                put_field(&mut bytes, field);
            }
        }
        debug_assert_eq!(bytes.len(), length);
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        let (expected, length) = shapes()?;
        // Reject short, appended or oversized bodies before allocating any
        // message vectors. No allocation is sized by an input length prefix.
        if bytes.len() != length || bytes.len() > MAX_ENCODED_BYTES {
            return Err(WireError::BadLength);
        }
        let mut reader = Reader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC || reader.u32()? != VERSION {
            return Err(WireError::BadFraming);
        }
        let mut units = Vec::with_capacity(expected.len());
        for shape in expected {
            let value = get_field(&mut reader)?;
            let mu_t = get_field(&mut reader)?;
            let mut rounds = Vec::with_capacity(shape.rounds.len());
            for width in shape.rounds {
                let mut round = Vec::with_capacity(width);
                for _ in 0..width {
                    round.push(get_field(&mut reader)?);
                }
                rounds.push(round);
            }
            let mut finals = Vec::with_capacity(shape.finals);
            for _ in 0..shape.finals {
                finals.push(get_field(&mut reader)?);
            }
            units.push(B3WgradMessage {
                value,
                proof: B3GemmProof {
                    mu_t,
                    rounds,
                    finals,
                },
            });
        }
        reader.finish()?;
        Ok(Self { units })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::{B, P};

    // Codec data only; these messages are not asserted to satisfy a GEMM.
    fn sample() -> B3WgradPayload {
        let mut n = 0u64;
        let mut field = || {
            n += 1;
            E::from_coords(&[B::from(n), B::from(P - 1), B::from(n + 1)]).unwrap()
        };
        let units = shapes()
            .unwrap()
            .0
            .into_iter()
            .map(|shape| B3WgradMessage {
                value: field(),
                proof: B3GemmProof {
                    mu_t: field(),
                    rounds: shape
                        .rounds
                        .into_iter()
                        .map(|width| (0..width).map(|_| field()).collect())
                        .collect(),
                    finals: (0..shape.finals).map(|_| field()).collect(),
                },
            })
            .collect();
        B3WgradPayload { units }
    }

    #[test]
    fn all_canonical_rows_roundtrip_bit_exactly() {
        let payload = sample();
        assert_eq!(payload.units.len(), 57);
        let bytes = payload.encode().unwrap();
        assert_eq!(bytes.len(), encoded_len().unwrap());
        assert!(bytes.len() <= MAX_ENCODED_BYTES);
        let decoded = B3WgradPayload::decode(&bytes).unwrap();
        assert_eq!(decoded, payload);
        assert_eq!(decoded.encode().unwrap(), bytes);
    }

    #[test]
    fn only_the_exact_plan_derived_length_decodes() {
        let bytes = sample().encode().unwrap();
        for length in [
            0,
            HEADER_BYTES - 1,
            HEADER_BYTES,
            bytes.len() / 2,
            bytes.len() - 1,
        ] {
            assert_eq!(
                B3WgradPayload::decode(&bytes[..length]),
                Err(WireError::BadLength)
            );
        }
        let mut appended = bytes;
        appended.push(0);
        assert_eq!(B3WgradPayload::decode(&appended), Err(WireError::BadLength));
        assert_eq!(
            B3WgradPayload::decode(&vec![0; MAX_ENCODED_BYTES + 1]),
            Err(WireError::BadLength)
        );
    }

    #[test]
    fn encoders_follow_the_canonical_plan() {
        let payload = sample();
        let mut short = payload.clone();
        short.units.pop();
        assert_eq!(short.encode(), Err(WireError::BadLength));
        let mut short = payload.clone();
        short.units[0].proof.rounds.pop();
        assert_eq!(short.encode(), Err(WireError::BadLength));
        let mut short = payload.clone();
        short.units[0].proof.rounds[0].pop();
        assert_eq!(short.encode(), Err(WireError::BadLength));
        let mut short = payload.clone();
        short.units[56].proof.finals.pop();
        assert_eq!(short.encode(), Err(WireError::BadLength));
        assert_eq!(B3WgradPayload::from_units(&[]), Err(WireError::BadLength));
    }

    #[test]
    fn version_and_all_three_field_coordinates_are_canonical() {
        let bytes = sample().encode().unwrap();
        let mut other = bytes.clone();
        other[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert_eq!(B3WgradPayload::decode(&other), Err(WireError::BadFraming));
        let mut other = bytes.clone();
        other[0] ^= 1;
        assert_eq!(B3WgradPayload::decode(&other), Err(WireError::BadFraming));
        for field_start in [
            HEADER_BYTES,
            HEADER_BYTES + FIELD_BYTES,
            bytes.len() - FIELD_BYTES,
        ] {
            for coordinate in 0..3 {
                let mut other = bytes.clone();
                let start = field_start + coordinate * 8;
                other[start..start + 8].copy_from_slice(&P.to_le_bytes());
                assert_eq!(B3WgradPayload::decode(&other), Err(WireError::NonCanonical));
            }
        }
    }
}
