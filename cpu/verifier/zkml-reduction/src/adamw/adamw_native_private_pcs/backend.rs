//! Explicit per-packet authentication strategy. Nothing is inferred from
//! roots, paths, wire bytes, thread state or the presence of frontier data.
use super::{Error, Functional, Proof, Root, multiproof};
use crate::adamw_native_sumcheck::RoundEvaluator;
use crate::{goldilocks::Goldilocks2 as E, transcript::Transcript};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningMode {
    Paths,
    Multiproof,
}

/// One entry per native opening invocation, then one frontier set per root
/// occurrence. The enclosing explicit packet format owns bounded decoding.
#[derive(Clone, Debug, Default)]
pub struct OpeningBundle {
    pub calls: Vec<Vec<multiproof::Frontiers>>,
}

/// Public-plan limits supplied by the enclosing explicit packet container.
#[derive(Clone, Copy)]
pub struct BundleLimits {
    pub max_calls: usize,
    pub max_responses: usize,
    pub max_bytes: usize,
}
impl OpeningBundle {
    /// Exact canonical bundle length, validating all existing encoder limits.
    pub fn encoded_len(
        &self,
        limits: BundleLimits,
    ) -> Result<usize, zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::WireError;
        if self.calls.len() > limits.max_calls {
            return Err(WireError::BadLength);
        }
        let mut total = 16usize;
        let mut responses = 0usize;
        for call in &self.calls {
            if call.is_empty() || call.len() > super::MAX_ROOTS {
                return Err(WireError::BadLength);
            }
            responses = responses
                .checked_add(call.len())
                .ok_or(WireError::BadLength)?;
            total = total.checked_add(8).ok_or(WireError::BadLength)?;
            for f in call {
                if f.original.len() != f.mask.len()
                    || f.mask.len() != f.code_blind.len()
                    || f.original.len() > super::QUERIES * 24
                {
                    return Err(WireError::NonCanonical);
                }
                total = total
                    .checked_add(24)
                    .and_then(|n| n.checked_add(f.original.len().checked_mul(96)?))
                    .ok_or(WireError::BadLength)?;
            }
        }
        if responses > limits.max_responses || total > limits.max_bytes {
            return Err(WireError::BadLength);
        }
        Ok(total)
    }
    /// Append the exact same framing into an enclosing output buffer. Limits
    /// apply to this bundle; the enclosing packet separately bounds its prefix.
    /// Validation and reservation complete before any existing byte is changed.
    pub fn append_to(
        &self,
        out: &mut Vec<u8>,
        limits: BundleLimits,
    ) -> Result<(), zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::{self, WireError};
        let total = self.encoded_len(limits)?;
        let end = out.len().checked_add(total).ok_or(WireError::BadLength)?;
        out.try_reserve(total).map_err(|_| WireError::BadLength)?;
        out.extend_from_slice(b"OP3BND01");
        wire::put_len(out, self.calls.len());
        for call in &self.calls {
            wire::put_len(out, call.len());
            for f in call {
                for hashes in [&f.original, &f.mask, &f.code_blind] {
                    wire::put_len(out, hashes.len());
                    for h in hashes {
                        wire::put_arr32(out, h);
                    }
                }
            }
        }
        debug_assert_eq!(out.len(), end);
        Ok(())
    }
    pub fn to_bytes(
        &self,
        limits: BundleLimits,
    ) -> Result<Vec<u8>, zkml_verifier::wire::WireError> {
        let mut out = Vec::new();
        self.append_to(&mut out, limits)?;
        Ok(out)
    }
    pub fn from_bytes(
        bytes: &[u8],
        limits: BundleLimits,
    ) -> Result<Self, zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::{Reader, WireError};
        fn length(r: &mut Reader<'_>, cap: usize, stride: usize) -> Result<usize, WireError> {
            let n = r.read_len()?;
            if n > cap || n > r.remaining() / stride {
                Err(WireError::BadLength)
            } else {
                Ok(n)
            }
        }
        if bytes.len() > limits.max_bytes {
            return Err(WireError::BadLength);
        }
        let mut r = Reader::new(bytes);
        if r.take(8)? != b"OP3BND01" {
            return Err(WireError::BadFraming);
        }
        let count = length(&mut r, limits.max_calls, 8)?;
        let mut calls = Vec::with_capacity(count);
        let mut responses = 0usize;
        for _ in 0..count {
            let count = length(&mut r, super::MAX_ROOTS, 24)?;
            if count == 0 {
                return Err(WireError::BadLength);
            }
            responses = responses.checked_add(count).ok_or(WireError::BadLength)?;
            if responses > limits.max_responses {
                return Err(WireError::BadLength);
            }
            let mut call = Vec::with_capacity(count);
            for _ in 0..count {
                let mut sets = Vec::with_capacity(3);
                for _ in 0..3 {
                    let n = length(&mut r, super::QUERIES * 24, 32)?;
                    sets.push((0..n).map(|_| r.arr32()).collect::<Result<Vec<_>, _>>()?);
                }
                let [original, mask, code_blind]: [Vec<[u8; 32]>; 3] =
                    sets.try_into().map_err(|_| WireError::BadLength)?;
                if original.len() != mask.len() || mask.len() != code_blind.len() {
                    return Err(WireError::NonCanonical);
                }
                call.push(multiproof::Frontiers {
                    original,
                    mask,
                    code_blind,
                });
            }
            calls.push(call);
        }
        r.finish()?;
        Ok(Self { calls })
    }
}

pub type MultiproofVerifier = fn(
    &[Root],
    &[Functional],
    E,
    &[u8],
    &Proof,
    &[multiproof::Frontiers],
    &mut Transcript,
) -> Result<(), Error>;

/// Trusted local verifier implementation. Neither function is selected by
/// the packet. A callback error rejects the proof.
#[derive(Clone, Copy)]
pub struct VerifierAccelerator {
    pub multiproof: MultiproofVerifier,
    pub sumcheck_rounds: RoundEvaluator,
}

/// The enclosing composition retains its physical-root lifetime Census. This
/// cursor authenticates every native invocation and requires exact consumption.
pub struct VerifierBackend<'a> {
    mode: OpeningMode,
    calls: &'a [Vec<multiproof::Frontiers>],
    next: usize,
    failed: bool,
    accelerator: Option<VerifierAccelerator>,
    #[cfg(test)]
    simulation_oracle: Option<SimulationOracle<'a>>,
}
impl<'a> VerifierBackend<'a> {
    pub fn new(mode: OpeningMode, bundle: &'a OpeningBundle) -> Result<Self, Error> {
        Self::from_calls(mode, &bundle.calls)
    }
    pub fn from_calls(
        mode: OpeningMode,
        calls: &'a [Vec<multiproof::Frontiers>],
    ) -> Result<Self, Error> {
        if mode == OpeningMode::Paths && !calls.is_empty() {
            return Err(Error::Shape);
        }
        Ok(Self {
            mode,
            calls,
            next: 0,
            failed: false,
            accelerator: None,
            #[cfg(test)]
            simulation_oracle: None,
        })
    }
    pub fn accelerated_multiproof(
        bundle: &'a OpeningBundle,
        accelerator: VerifierAccelerator,
    ) -> Result<Self, Error> {
        Self::accelerated_multiproof_from_calls(&bundle.calls, accelerator)
    }
    pub fn accelerated_multiproof_from_calls(
        calls: &'a [Vec<multiproof::Frontiers>],
        accelerator: VerifierAccelerator,
    ) -> Result<Self, Error> {
        let mut backend = Self::from_calls(OpeningMode::Multiproof, calls)?;
        backend.accelerator = Some(accelerator);
        Ok(backend)
    }
    pub(crate) fn sumcheck_evaluator(&self) -> Option<RoundEvaluator> {
        self.accelerator.map(|accelerator| accelerator.sumcheck_rounds)
    }
    /// Test-only mathematical ROM model. Production has no oracle injection.
    #[cfg(test)]
    pub(crate) fn in_programmable_merkle_model(
        mode: OpeningMode,
        bundle: &'a OpeningBundle,
        oracle: &'a mut dyn super::MerkleOracle,
    ) -> Result<Self, Error> {
        let mut result = Self::new(mode, bundle)?;
        result.simulation_oracle = Some(SimulationOracle(oracle));
        Ok(result)
    }
    pub fn mode(&self) -> OpeningMode {
        self.mode
    }
    pub fn calls_used(&self) -> usize {
        self.next
    }
    pub fn verify(
        &mut self,
        roots: &[Root],
        forms: &[Functional],
        claim: E,
        context: &[u8],
        proof: &Proof,
        t: &mut Transcript,
    ) -> Result<(), Error> {
        if self.failed {
            return Err(Error::Shape);
        }
        // This branch and its field/constructor are absent outside cfg(test).
        #[cfg(test)]
        if let Some(oracle) = self.simulation_oracle.as_mut() {
            let result = match self.mode {
                OpeningMode::Paths => super::verify_in_programmable_merkle_model(
                    roots, forms, claim, context, proof, t, oracle,
                ),
                OpeningMode::Multiproof => self.calls.get(self.next).ok_or(Error::Shape)
                    .and_then(|frontiers| multiproof::verify_parts_in_programmable_merkle_model(
                        roots, forms, claim, context, proof, frontiers, t, oracle,
                    )),
            };
            if result.is_err() { self.failed = true; }
            else { self.next = self.next.checked_add(1).ok_or(Error::Shape)?; }
            return result;
        }
        let result = match self.mode {
            OpeningMode::Paths => super::verify(roots, forms, claim, context, proof, t),
            OpeningMode::Multiproof => {
                self.calls
                    .get(self.next)
                    .ok_or(Error::Shape)
                    .and_then(|frontiers| {
                        let verify = self
                            .accelerator
                            .map_or(multiproof::verify_parts as MultiproofVerifier, |accelerator| {
                                accelerator.multiproof
                            });
                        verify(roots, forms, claim, context, proof, frontiers, t)
                    })
            }
        };
        if result.is_err() {
            self.failed = true;
        } else {
            self.next = self.next.checked_add(1).ok_or_else(|| {
                self.failed = true;
                Error::Shape
            })?;
        }
        result
    }
    pub fn finish(self) -> Result<(), Error> {
        if self.failed || (self.mode == OpeningMode::Multiproof && self.next != self.calls.len()) {
            Err(Error::Shape)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::Zero;
    #[test]
    fn opening_bundle_append_keeps_frozen_bytes_prefix_and_backpatch() {
        let limits = BundleLimits {
            max_calls: 2,
            max_responses: 3,
            max_bytes: 4096,
        };
        let one = multiproof::Frontiers {
            original: vec![[1; 32]],
            mask: vec![[2; 32]],
            code_blind: vec![[3; 32]],
        };
        let single = OpeningBundle {
            calls: vec![vec![one.clone()]],
        };
        // Frozen pre-append encoder bytes, including tag and every length.
        let frozen: [u8; 144] = [
            0x4f, 0x50, 0x33, 0x42, 0x4e, 0x44, 0x30, 0x31, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
            0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
            0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
            0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
            0x03, 0x03, 0x03, 0x03,
        ];
        assert_eq!(single.encoded_len(limits).unwrap(), frozen.len());
        assert_eq!(single.to_bytes(limits).unwrap(), frozen);
        for bundle in [
            OpeningBundle::default(),
            single,
            OpeningBundle {
                calls: vec![vec![one.clone(), one.clone()], vec![one]],
            },
        ] {
            let before = bundle.to_bytes(limits).unwrap();
            assert_eq!(bundle.encoded_len(limits).unwrap(), before.len());
            let mut out = vec![0x91, 0x72];
            let length_at = out.len();
            out.extend_from_slice(&[0; 8]);
            let start = out.len();
            bundle.append_to(&mut out, limits).unwrap();
            let n = out.len() - start;
            out[length_at..start].copy_from_slice(&(n as u64).to_le_bytes());
            assert_eq!(&out[..2], &[0x91, 0x72]);
            assert_eq!(
                u64::from_le_bytes(out[length_at..start].try_into().unwrap()),
                before.len() as u64
            );
            assert_eq!(&out[start..], before);
            let exact = BundleLimits {
                max_bytes: before.len(),
                ..limits
            };
            assert_eq!(
                OpeningBundle::from_bytes(&out[start..], exact)
                    .unwrap()
                    .to_bytes(exact)
                    .unwrap(),
                before
            );
            let prefix = out.clone();
            assert!(
                bundle
                    .append_to(
                        &mut out,
                        BundleLimits {
                            max_bytes: before.len() - 1,
                            ..limits
                        }
                    )
                    .is_err()
            );
            assert_eq!(out, prefix);
        }
        let bad = OpeningBundle {
            calls: vec![vec![multiproof::Frontiers {
                original: vec![[1; 32]],
                mask: vec![],
                code_blind: vec![],
            }]],
        };
        let mut out = vec![4, 5, 6];
        assert!(bad.encoded_len(limits).is_err());
        assert!(bad.append_to(&mut out, limits).is_err());
        assert_eq!(out, vec![4, 5, 6]);
    }
    #[test]
    fn opening_bundle_strict_framing_counts_limits_and_eof() {
        let limits = BundleLimits {
            max_calls: 2,
            max_responses: 2,
            max_bytes: 1024,
        };
        let f = multiproof::Frontiers {
            original: vec![[1; 32]],
            mask: vec![[2; 32]],
            code_blind: vec![[3; 32]],
        };
        let bundle = OpeningBundle {
            calls: vec![vec![f]],
        };
        let bytes = bundle.to_bytes(limits).unwrap();
        let decoded = OpeningBundle::from_bytes(&bytes, limits).unwrap();
        assert_eq!(decoded.to_bytes(limits).unwrap(), bytes);
        for end in [0, 7, 15, bytes.len() - 1] {
            assert!(OpeningBundle::from_bytes(&bytes[..end], limits).is_err());
        }
        let mut changed = bytes.clone();
        changed[0] ^= 1;
        assert!(OpeningBundle::from_bytes(&changed, limits).is_err());
        let mut changed = bytes.clone();
        changed.push(0);
        assert!(OpeningBundle::from_bytes(&changed, limits).is_err());
        let mut changed = bytes.clone();
        changed[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(OpeningBundle::from_bytes(&changed, limits).is_err());
        assert!(
            OpeningBundle::from_bytes(
                &bytes,
                BundleLimits {
                    max_calls: 0,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            OpeningBundle::from_bytes(
                &bytes,
                BundleLimits {
                    max_responses: 0,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            OpeningBundle::from_bytes(
                &bytes,
                BundleLimits {
                    max_bytes: bytes.len() - 1,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            bundle
                .to_bytes(BundleLimits {
                    max_responses: 0,
                    ..limits
                })
                .is_err()
        );
        let mut unequal = bundle.clone();
        unequal.calls[0][0].mask.clear();
        assert!(unequal.to_bytes(limits).is_err());
        let empty_call = OpeningBundle {
            calls: vec![vec![]],
        };
        assert!(empty_call.to_bytes(limits).is_err());
    }
    #[test]
    fn backend_mode_cursor_and_poison_are_explicit() {
        let empty = OpeningBundle::default();
        assert!(
            VerifierBackend::new(OpeningMode::Paths, &empty)
                .unwrap()
                .finish()
                .is_ok()
        );
        let extra = OpeningBundle {
            calls: vec![vec![]],
        };
        assert!(VerifierBackend::new(OpeningMode::Paths, &extra).is_err());
        assert!(
            VerifierBackend::new(OpeningMode::Multiproof, &extra)
                .unwrap()
                .finish()
                .is_err()
        );
        let mut backend = VerifierBackend::new(OpeningMode::Multiproof, &empty).unwrap();
        let mut t = Transcript::new(b"explicit-empty-backend-test");
        assert!(
            backend
                .verify(
                    &[],
                    &[],
                    E::zero(),
                    b"",
                    &Proof { responses: vec![] },
                    &mut t
                )
                .is_err()
        );
        assert!(backend.finish().is_err());
    }
}

/// Sized delegation keeps the public production backend type unchanged.
#[cfg(test)]
struct SimulationOracle<'a>(&'a mut dyn super::MerkleOracle);
#[cfg(test)]
impl super::MerkleOracle for SimulationOracle<'_> {
    fn original_leaf(&mut self, column: &[crate::goldilocks::Goldilocks]) -> [u8; 32] {
        self.0.original_leaf(column)
    }
    fn mask_leaf(&mut self, value: &E, nonce: &[u8; super::MASK_NONCE_BYTES]) -> [u8; 32] {
        self.0.mask_leaf(value, nonce)
    }
    fn pair(&mut self, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        self.0.pair(left, right)
    }
}
