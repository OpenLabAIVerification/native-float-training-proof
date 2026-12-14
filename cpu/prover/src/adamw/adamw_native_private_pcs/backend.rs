//! Explicit prover-owned authentication strategy and ordered frontier bundle.
use super::{B, Error, FreshCommitment, Functional, OpeningBundle, OpeningMode, Proof};
use crate::{goldilocks::Goldilocks2 as E, transcript::Transcript};

pub struct ProverBackend {
    mode: OpeningMode,
    cuda: bool,
    bundle: OpeningBundle,
    failed: bool,
    calls: usize,
}
impl ProverBackend {
    pub fn new(mode: OpeningMode) -> Self {
        Self {
            mode,
            cuda: false,
            bundle: OpeningBundle::default(),
            failed: false,
            calls: 0,
        }
    }
    /// Choose the CUDA implementation and the canonical compact proof wire.
    /// An incompatible wire mode or a build without CUDA is an explicit error.
    pub fn cuda(mode: OpeningMode) -> Result<Self, Error> {
        if !cfg!(any(feature = "cuda", feature = "cuda_kernels")) || mode != OpeningMode::Multiproof
        {
            return Err(Error::Encoding);
        }
        Ok(Self {
            cuda: true,
            ..Self::new(mode)
        })
    }
    pub fn is_cuda(&self) -> bool {
        self.cuda
    }
    pub fn commit(&self, values: &[B]) -> Result<FreshCommitment, Error> {
        if self.cuda {
            FreshCommitment::commit_cuda(values)
        } else {
            FreshCommitment::commit(values)
        }
    }
    pub fn mode(&self) -> OpeningMode {
        self.mode
    }
    pub fn call_count(&self) -> usize {
        self.calls
    }
    pub fn bundle(&self) -> &OpeningBundle {
        &self.bundle
    }
    pub fn verifier_since(
        &self,
        start: usize,
    ) -> Result<super::shared::VerifierBackend<'_>, Error> {
        if self.failed || start > self.calls {
            return Err(Error::Shape);
        }
        let calls = match self.mode {
            OpeningMode::Paths => &self.bundle.calls[..],
            OpeningMode::Multiproof => self.bundle.calls.get(start..).ok_or(Error::Shape)?,
        };
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        if self.cuda {
            return super::shared::VerifierBackend::accelerated_multiproof_from_calls(
                calls,
                super::cuda::verifier_accelerator(),
            );
        }
        super::shared::VerifierBackend::from_calls(self.mode, calls)
    }
    pub fn open(
        &mut self,
        states: &[&FreshCommitment],
        forms: &[Functional],
        context: &[u8],
        t: &mut Transcript,
    ) -> Result<(E, Proof), Error> {
        if self.failed {
            return Err(Error::Shape);
        }
        let result = match (self.cuda, self.mode) {
            (false, OpeningMode::Paths) => super::prove(states, forms, context, t),
            (_, OpeningMode::Multiproof) => {
                self.prove_multiproof(states, forms, context, t)
                    .map(|(claim, proof)| {
                        self.bundle.calls.push(proof.frontiers);
                        (claim, proof.data)
                    })
            }
            (true, OpeningMode::Paths) => Err(Error::Encoding),
        };
        if result.is_err() {
            self.failed = true;
        } else {
            self.calls = self.calls.checked_add(1).ok_or_else(|| {
                self.failed = true;
                Error::Shape
            })?;
        }
        result
    }
    fn prove_multiproof(
        &self,
        states: &[&FreshCommitment],
        forms: &[Functional],
        context: &[u8],
        t: &mut Transcript,
    ) -> Result<(E, super::shared::multiproof::Proof), Error> {
        if !self.cuda {
            return super::prove_multiproof(states, forms, context, t);
        }
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            let states = states
                .iter()
                .map(|state| state.cuda_state())
                .collect::<Result<Vec<_>, _>>()?;
            super::cuda::prove_multiproof(&states, forms, context, t).map_err(Error::from)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        Err(Error::Encoding)
    }
    pub fn finish(self) -> Result<OpeningBundle, Error> {
        if self.failed {
            Err(Error::Shape)
        } else {
            Ok(self.bundle)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_selection_refuses_expanded_paths_and_unavailable_cuda() {
        assert!(matches!(
            ProverBackend::cuda(OpeningMode::Paths),
            Err(Error::Encoding)
        ));
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            assert!(matches!(
                ProverBackend::cuda(OpeningMode::Multiproof),
                Err(Error::Encoding)
            ));
            assert!(matches!(
                FreshCommitment::commit_cuda(&[B::from(7u64)]),
                Err(Error::Encoding)
            ));
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn cuda_open_rejects_cpu_root_before_spending_budget() {
        let state = FreshCommitment::commit(&[B::from(7u64)]).unwrap();
        let (rows, columns, _, _) = super::super::shared::geometry(&state.public_root()).unwrap();
        let forms = [Functional {
            row: vec![E::from(1u64); rows],
            column: vec![E::from(1u64); columns],
        }];
        let mut backend = ProverBackend::cuda(OpeningMode::Multiproof).unwrap();
        let mut transcript = Transcript::new(b"reject-mixed-pcs-backend");
        assert!(matches!(
            backend.open(&[&state], &forms, b"reject-mixed-pcs-backend", &mut transcript),
            Err(Error::Context)
        ));
        assert_eq!(state.openings_used(), 0);
        assert!(backend.finish().is_err());
    }
}
