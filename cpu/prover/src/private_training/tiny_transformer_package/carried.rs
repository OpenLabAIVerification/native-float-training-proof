//! Private producer retains both original endpoint allocations through the
//! handoff. Fresh second-step commitments are joined to the first outputs;
//! an allocation or its opening counter is never reconstructed/reset.
use super::*;
use package::carried as shared;

pub struct PreparedChain {
    options: ProofOptions,
    steps: [PreparedPackage; 2],
    linked: bool,
    poisoned: bool,
}
impl PreparedChain {
    pub fn prepare(
        first: model_prover::Prepared,
        second: model_prover::Prepared,
    ) -> Result<Self, Error> {
        Self::prepare_with_codec(first, second, ProofCodec::Legacy)
    }
    pub fn prepare_with_codec(
        first: model_prover::Prepared,
        second: model_prover::Prepared,
        codec: ProofCodec,
    ) -> Result<Self, Error> {
        Self::prepare_with_options(
            first,
            second,
            ProofOptions::new(
                codec,
                zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
            ),
        )
    }
    pub fn prepare_with_options(
        first: model_prover::Prepared,
        second: model_prover::Prepared,
        options: ProofOptions,
    ) -> Result<Self, Error> {
        let expected = shared::Statement {
            steps: [first.expected().clone(), second.expected().clone()],
        };
        expected.validate().map_err(|_| Error::Header)?;
        for (old, new) in shared::state_pairs() {
            if first.words(old).map_err(|_| Error::Endpoints)?
                != second.words(new).map_err(|_| Error::Endpoints)?
            {
                return Err(Error::Endpoints);
            }
        }
        let mut steps = [
            PreparedPackage::prepare_with_options(first, options)?,
            PreparedPackage::prepare_with_options(second, options)?,
        ];
        for (i, s) in steps.iter_mut().enumerate() {
            let extra = shared::extra_openings(&s.plan, i).map_err(|_| Error::Budget)?;
            s.extra_openings = extra[..tiny::role_specs().len()].to_vec();
            s.check_counts()?;
        }
        Ok(Self {
            options,
            steps,
            linked: false,
            poisoned: false,
        })
    }
    pub fn codec(&self) -> ProofCodec {
        self.options.codec
    }
    pub fn options(&self) -> ProofOptions {
        self.options
    }
    pub fn expected(&self) -> shared::Statement {
        shared::Statement {
            steps: self.steps.each_ref().map(|s| s.expected().clone()),
        }
    }
    pub fn headers(&self) -> [package::Header; 2] {
        self.steps.each_ref().map(|s| s.header.clone())
    }
    pub fn step(&self, index: usize) -> Result<&PreparedPackage, Error> {
        self.steps.get(index).ok_or(Error::Order)
    }
    pub fn prove_event(
        &mut self,
        step: usize,
        event: Event,
        observer: &mut impl FnMut(&'static str),
    ) -> Result<Encoded, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.poisoned = true;
        if self.linked || step > 1 {
            return Err(Error::Order);
        }
        let expected = usize::from(self.steps[0].next_event().is_none());
        if expected != step {
            return Err(Error::Order);
        }
        let packet = self.steps[step].prove_event(event, observer)?;
        self.poisoned = false;
        Ok(packet)
    }
    pub fn prove_handoff(&mut self) -> Result<join::Proof, Error> {
        if self.options.native_opening_mode
            != zkml_reduction::adamw_native_private_pcs::OpeningMode::Paths
        {
            return Err(Error::Plan);
        }
        Ok(self.prove_handoff_packet()?.data)
    }
    pub fn prove_handoff_packet(&mut self) -> Result<package::codec::JoinPacket, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.poisoned = true;
        if self.linked {
            return Err(Error::Order);
        }
        if self
            .steps
            .iter()
            .any(|s| s.next_event().is_some() || s.poisoned)
        {
            return Err(Error::Order);
        }
        let plan = shared::carry_plan().map_err(|_| Error::Plan)?;
        let headers = self.headers();
        let statement = shared::carry_statement(&headers).map_err(|_| Error::Header)?;
        let mut states = Vec::new();
        for (old, new) in shared::state_pairs() {
            states.push(
                self.steps[0]
                    .endpoints
                    .state(old)
                    .map_err(|_| Error::Endpoints)?,
            );
            states.push(
                self.steps[1]
                    .endpoints
                    .state(new)
                    .map_err(|_| Error::Endpoints)?,
            );
        }
        let proof = prove_join_packet_with_options(&plan, &statement, &states, self.options)?;
        for s in &self.steps {
            s.check_counts()?;
        }
        self.linked = true;
        self.poisoned = false;
        Ok(proof)
    }
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[path = "carried/concurrent.rs"]
mod concurrent;
