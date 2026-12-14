//! Registered packet adapters for exactly two retained package sessions.
//! Every successful child event imports its physical allocations into the same
//! chain-wide digest set. The full28-root checkpoint equality remains mandatory.
use super::*;

impl<'a> Coordinator<'a> {
    pub fn verify_input_packet(
        &mut self,
        step: usize,
        index: usize,
        packet: &codec::ArgumentPacket,
    ) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_input_packet(index, packet)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }

    pub fn verify_join_packet(
        &mut self,
        step: usize,
        index: usize,
        packet: &codec::JoinPacket,
    ) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_join_packet(index, packet)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }

    pub fn verify_arithmetic_packet(
        &mut self,
        step: usize,
        l: &layout::Layout,
        index: usize,
        packet: &codec::ArgumentPacket,
    ) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_arithmetic_packet(l, index, packet)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }

    pub fn verify_handoff_packet(&mut self, packet: &codec::JoinPacket) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Order);
        }
        self.poisoned = true;
        if self.linked {
            return Err(Error::Order);
        }
        if self
            .steps
            .iter()
            .any(|s| s.poisoned || s.next != s.plan.events.len())
        {
            return Err(Error::Incomplete);
        }
        let plan = carry_plan()?;
        let statement = carry_statement(self.headers)?;
        // The constructor requires both steps' registered choices to agree;
        // both full headers (including Plan identities) bind this statement.
        // Backend.finish inside verify_join rejects unused/missing frontiers.
        self.steps[0]
            .plan
            .options(codec::ProofCodec::Legacy)
            .verify_join(&plan, &statement, packet)
            .map_err(|_| Error::Proof)?;
        if packet.data.opening.responses.len() != statement.roots.len() {
            return Err(Error::Proof);
        }
        for (slot, (root, response)) in statement
            .roots
            .iter()
            .zip(&packet.data.opening.responses)
            .enumerate()
        {
            self.steps[slot % 2]
                .census
                .opening_response(root, response)?;
        }
        // Both independent endpoint allocations remain live. Only equality is
        // proved; no checkpoint tensor root or opening counter is reused/reset.
        self.register(0)?;
        self.register(1)?;
        self.linked = true;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    struct Fixture {
        expected: Statement,
        plans: [Plan; 2],
        headers: [Header; 2],
    }
    fn root(id: usize) -> Root {
        let mut digest = [0x92; 32];
        digest[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest, true),
        }
    }
    fn fixture() -> &'static Fixture {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let kinds = [
                tiny::ExecutionStep::Fresh,
                tiny::ExecutionStep::CarriedSecond,
            ];
            let options =
                codec::ProofOptions::new(codec::ProofCodec::Compact, gkr::MaskProfile::PackedV1)
                    .with_fp32_lowering(
                        crate::private_training::fp32_graph::Fp32Lowering::SharedDecodeV1,
                    )
                    .with_lookup_profile(argument::LookupProfile::CommittedInverseV1)
                    .with_native_opening_mode(pcs::OpeningMode::Multiproof);
            let plans = kinds.map(|step| {
                let recipe =
                    crate::private_training::tiny_transformer_model_graph::recipe_for(step)
                        .unwrap();
                Plan::from_layout_with_options(&layout::plan(&recipe).unwrap(), options).unwrap()
            });
            let steps = std::array::from_fn(|step| {
                tiny::statement_for_step_with_roots(
                    kinds[step],
                    [0x93; 32],
                    &(0..tiny::role_specs().len())
                        .map(|i| root(step * 100_000 + i))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            });
            let headers = std::array::from_fn(|step| {
                Header::new(
                    &steps[step],
                    &plans[step],
                    (0..plans[step].helpers.len())
                        .map(|i| root(step * 100_000 + 10_000 + i))
                        .collect(),
                )
                .unwrap()
            });
            let expected = Statement { steps };
            expected.validate().unwrap();
            Fixture {
                expected,
                plans,
                headers,
            }
        })
    }
    fn empty_packet() -> codec::JoinPacket {
        // Synthetic metadata only; this cannot be accepted as a genuine proof.
        codec::JoinPacket {
            data: join::Proof {
                opening: pcs::Proof {
                    responses: Vec::new(),
                },
            },
            native_frontiers: pcs::OpeningBundle::default(),
        }
    }

    #[test]
    fn registered_handoff_refuses_incomplete_predecessors_and_poisoned_retry() {
        let f = fixture();
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        assert_eq!(
            c.verify_handoff_packet(&empty_packet()),
            Err(Error::Incomplete)
        );
        assert!(!c.linked);
        assert_eq!(c.verify_handoff_packet(&empty_packet()), Err(Error::Order));
        assert!(matches!(c.finish_inventory(), Err(Error::Incomplete)));
    }

    #[test]
    fn registered_step_packet_keeps_chain_order_and_requires_the_real_handoff() {
        let f = fixture();
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        assert_eq!(
            c.verify_join_packet(1, 0, &empty_packet()),
            Err(Error::Order)
        );
        assert_eq!(
            c.verify_join_packet(0, 0, &empty_packet()),
            Err(Error::Order)
        );
        assert!(!c.linked);
        assert_eq!(carry_plan().unwrap().slots.len(), 28);
        assert_eq!(carry_plan().unwrap().pairs.len(), 26_982);
        assert!(matches!(c.finish_inventory(), Err(Error::Incomplete)));
    }

    #[test]
    fn registered_handoff_does_not_link_a_structurally_empty_proof() {
        let f = fixture();
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        // Test-only predecessor cursor priming is metadata, not accepted training.
        // The handoff must still perform real cryptographic verification.
        for step in &mut c.steps {
            step.next = step.plan.events.len();
        }
        let global_before = c.global.len();
        assert_eq!(c.verify_handoff_packet(&empty_packet()), Err(Error::Proof));
        assert_eq!(c.global.len(), global_before);
        assert!(!c.linked);
        assert_eq!(c.verify_handoff_packet(&empty_packet()), Err(Error::Order));
        assert!(matches!(c.finish_inventory(), Err(Error::Incomplete)));
    }
}
