//! Explicit public bounds on two private binary32 learning rates.
//!
//! This is an approval policy, not a change to FP32 AdamW arithmetic and not a
//! claim of learning progress. Choose bounds from the intended run schedule.
//! No production default or universal minimum learning rate is provided.
use super::{B, Builder, WordWires};
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const POLICY_DOMAIN: &[u8] = b"ADAMW-PRIVATE-LEARNING-RATE-POLICY-v1\0";
const ONE: u32 = 0x3f80_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    InvalidBounds,
}

/// Inclusive FP32 encoding bounds, ordered as [[min1,max1],[min2,max2]].
/// The fields are private so malformed bounds cannot bypass `new`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearningRatePolicy {
    bounds: [[u32; 2]; 2],
}

impl LearningRatePolicy {
    /// Require 0 < minimum <= maximum <= 1 for each supported update.
    /// Positive finite binary32 encodings have the same order as their values.
    pub fn new(bounds: [[u32; 2]; 2]) -> Result<Self, PolicyError> {
        zkml_verifier::private_training::LearningRatePolicy::new(bounds)
            .map_err(|_| PolicyError::InvalidBounds)?;
        Ok(Self { bounds })
    }

    pub fn bounds(&self) -> [[u32; 2]; 2] {
        self.bounds
    }

    /// Versioned public encoding. This contains bounds, never private rates.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut bytes = POLICY_DOMAIN.to_vec();
        for word in self.bounds.into_iter().flatten() {
            bytes.extend(word.to_le_bytes());
        }
        bytes
    }

    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.canonical_bytes()).into()
    }

    /// Broad mathematical-domain control for the standalone executor/compiler
    /// tests. This is not a production approval or a normal prover fallback.
    /// Production callers must explicitly choose their run's policy.
    pub fn mathematical_domain_controls() -> Self {
        Self {
            bounds: [[1, ONE]; 2],
        }
    }
}

/// Bind bounds to the existing SHA-committed recipe words, rather than checking
/// separate copies or relying on host validation. Each unsigned slack is 32
/// bits, and each equality has magnitude below 2^33 < Goldilocks p. A rate below
/// the minimum or above the maximum therefore cannot pass by modular wrap.
pub(super) fn constrain(b: &mut Builder, words: [&WordWires; 2], policy: &LearningRatePolicy) {
    for (word, [minimum, maximum]) in words.into_iter().zip(policy.bounds) {
        let raw = b.value(word.raw) as u32;
        let above_minimum = b.bits(raw.wrapping_sub(minimum) as u64, 32).0;
        let below_maximum = b.bits(maximum.wrapping_sub(raw) as u64, 32).0;
        let lower = b.linear(vec![
            (word.raw, B::one()),
            (above_minimum, -B::one()),
            (0, -B::from(minimum as u64)),
        ]);
        b.assert_zero(lower);
        let upper = b.linear(vec![
            (word.raw, B::one()),
            (below_maximum, B::one()),
            (0, -B::from(maximum as u64)),
        ]);
        b.assert_zero(upper);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_ssa::RangeMode;

    fn holds(rates: [u32; 2], policy: &LearningRatePolicy) -> bool {
        let mut b = Builder::new_with_range_mode(RangeMode::ByteLookupGkr);
        let words = rates.map(|raw| b.word(raw));
        constrain(&mut b, [&words[0], &words[1]], policy);
        b.c.check().is_ok()
    }

    #[test]
    fn policies_reject_invalid_positive_finite_intervals() {
        for pair in [
            [0, ONE],
            [0x8000_0000, ONE],
            [ONE, ONE - 1],
            [1, ONE + 1],
            [0x7f80_0000, 0x7f80_0000],
            [0x7fc0_0000, 0x7fc0_0000],
            [0xbf80_0000, 0xbf80_0000],
        ] {
            for step in 0..2 {
                let mut bounds = [[1, ONE]; 2];
                bounds[step] = pair;
                assert_eq!(
                    LearningRatePolicy::new(bounds),
                    Err(PolicyError::InvalidBounds)
                );
            }
        }
        assert!(LearningRatePolicy::new([[1, 1], [ONE, ONE]]).is_ok());
    }

    #[test]
    fn inclusive_bounds_and_one_ulp_violations_are_enforced_in_gates() {
        let bounds = [[0x3980_0000, 0x3b80_0000], [0x3900_0000, 0x3b00_0000]];
        let policy = LearningRatePolicy::new(bounds).unwrap();
        assert!(holds(bounds.map(|pair| pair[0]), &policy));
        assert!(holds(bounds.map(|pair| pair[1]), &policy));
        for step in 0..2 {
            for invalid in [bounds[step][0] - 1, bounds[step][1] + 1, 1] {
                let mut rates = bounds.map(|pair| pair[0]);
                rates[step] = invalid;
                assert!(!holds(rates, &policy), "step {step}, rate {invalid:08x}");
            }
        }
        // Minimum-positive-subnormal remains legitimate only when explicitly
        // approved; there is no hard-coded global FP32 learning-rate floor.
        assert!(holds(
            [1, 1],
            &LearningRatePolicy::mathematical_domain_controls()
        ));
    }

    #[test]
    fn canonical_encoding_and_digest_bind_each_step_and_endpoint() {
        let bounds = [[0x3980_0000, 0x3b80_0000], [0x3900_0000, 0x3b00_0000]];
        let policy = LearningRatePolicy::new(bounds).unwrap();
        let bytes = policy.canonical_bytes();
        assert!(bytes.starts_with(POLICY_DOMAIN));
        assert_eq!(bytes.len(), POLICY_DOMAIN.len() + 16);
        assert_eq!(policy.bounds(), bounds);
        for step in 0..2 {
            for endpoint in 0..2 {
                let mut changed = bounds;
                changed[step][endpoint] += 1;
                let other = LearningRatePolicy::new(changed).unwrap();
                assert_ne!(policy.canonical_bytes(), other.canonical_bytes());
                assert_ne!(policy.digest(), other.digest());
            }
        }
    }
}
