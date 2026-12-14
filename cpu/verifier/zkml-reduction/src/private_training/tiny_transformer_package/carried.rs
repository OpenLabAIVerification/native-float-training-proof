//! Exactly two approved CPU steps and one complete checkpoint word join.
//! Successful package receipts are not inputs to this verifier: every argument
//! and join is verified live. A single global digest inventory spans both steps,
//! future endpoints, and the handoff opening. No zero-knowledge theorem is added.
use super::*;

pub const MAGIC: &[u8; 8] = b"T792CH01";
const DOMAIN: &[u8] = b"MARIN-TINY792-TWO-STEP-CARRY-v1\0";
pub const MAX_STATEMENT_BYTES: usize =
    8 + 2 * (8 + zkml_verifier::tiny_transformer::MAX_STATEMENT_BYTES);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub steps: [tiny::Statement; 2],
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        for (i, st) in self.steps.iter().enumerate() {
            tiny::validate_statement(st).map_err(|_| Error::Statement)?;
            let step = tiny::execution_step(st).map_err(|_| Error::Statement)?;
            if step
                != [
                    tiny::ExecutionStep::Fresh,
                    tiny::ExecutionStep::CarriedSecond,
                ][i]
            {
                return Err(Error::Statement);
            }
        }
        if self.steps[0].run != self.steps[1].run {
            return Err(Error::Statement);
        }
        let mut seen = HashSet::new();
        if self
            .steps
            .iter()
            .flat_map(|s| &s.boundaries)
            .any(|b| !seen.insert(b.root.root))
        {
            return Err(Error::Root);
        }
        Ok(())
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for step in &self.steps {
            wire::put_bytes(&mut out, &step.to_bytes());
        }
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > MAX_STATEMENT_BYTES {
            return Err(Error::Statement);
        }
        let mut r = Reader::new(bytes);
        if r.take(8).map_err(|_| Error::Statement)? != MAGIC {
            return Err(Error::Statement);
        }
        let mut steps = Vec::with_capacity(2);
        for _ in 0..2 {
            let n = r.read_len().map_err(|_| Error::Statement)?;
            if n > zkml_verifier::tiny_transformer::MAX_STATEMENT_BYTES {
                return Err(Error::Statement);
            }
            steps.push(
                tiny::Statement::from_bytes(r.take(n).map_err(|_| Error::Statement)?)
                    .map_err(|_| Error::Statement)?,
            );
        }
        r.finish().map_err(|_| Error::Statement)?;
        let value = Self {
            steps: steps.try_into().map_err(|_| Error::Statement)?,
        };
        value.validate()?;
        Ok(value)
    }
}

/// Complete state required by the next invocation. Tokens/labels may be a new
/// batch and are separately authenticated by each step's token-binding packet.
pub fn state_pairs() -> Vec<(tiny::Role, tiny::Role)> {
    use tiny::Role::*;
    let mut pairs = vec![
        (UpdatedMasters, InitialMasters),
        (NextAdamM, InitialAdamM),
        (NextAdamV, InitialAdamV),
        (NextCounters, InitialCounters),
        (NextLearningRate, InitialLearningRate),
        (NextTrainingKey, InitialTrainingKey),
    ];
    pairs.extend((0..8).map(|m| (RawFp8Overwrite(m), InitialFp8State(m))));
    pairs
}
pub fn carry_plan() -> Result<join::Plan, Error> {
    let specs = tiny::role_specs();
    let mut slots = Vec::new();
    let mut pairs = Vec::new();
    for (old, new) in state_pairs() {
        let words = specs[role_index(old)?].words;
        if specs[role_index(new)?].words != words {
            return Err(Error::Plan);
        }
        let first = slots.len();
        slots.push(join::RootSlot {
            role: format!("step0/{old:?}"),
            words,
        });
        slots.push(join::RootSlot {
            role: format!("step1/{new:?}"),
            words,
        });
        pairs.extend((0..words).map(|i| join::Pair {
            left_slot: first,
            left_index: i,
            right_slot: first + 1,
            right_index: i,
        }));
    }
    let plan = join::Plan { slots, pairs };
    plan.validate().map_err(|_| Error::Plan)?;
    Ok(plan)
}
pub fn carry_statement(headers: &[Header; 2]) -> Result<join::Statement, Error> {
    let expected = Statement {
        steps: headers.each_ref().map(|h| h.statement.clone()),
    };
    expected.validate()?;
    let plan = carry_plan()?;
    let mut roots = Vec::new();
    for (old, new) in state_pairs() {
        roots.push(headers[0].root(RootRef::Boundary(role_index(old)?))?);
        roots.push(headers[1].root(RootRef::Boundary(role_index(new)?))?);
    }
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(expected.to_bytes());
    for header in headers {
        h.update(header.digest());
    }
    join::Statement::new(&plan, roots, h.finalize().to_vec()).map_err(|_| Error::Plan)
}
pub fn extra_openings(plan: &Plan, step: usize) -> Result<Vec<usize>, Error> {
    if step > 1 {
        return Err(Error::Plan);
    }
    let mut extra = vec![0; plan.expected_openings.len()];
    for (old, new) in state_pairs() {
        let i = role_index(if step == 0 { old } else { new })?;
        extra[i] += 1;
        if extra[i] + plan.expected_openings[i] > pcs::MAX_NATIVE_OPENINGS {
            return Err(Error::Budget);
        }
    }
    Ok(extra)
}

/// The two package coordinators retain their own opening counts; every new
/// physical allocation is also reserved in one chain-wide set before acceptance.
/// In particular a step0 mask cannot impersonate a future step1 endpoint.
pub struct Coordinator<'a> {
    steps: [super::Coordinator<'a>; 2],
    headers: &'a [Header; 2],
    global: HashSet<[u8; 32]>,
    linked: bool,
    poisoned: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InventoryReport {
    pub steps: [super::InventoryReport; 2],
    pub handoff_pairs: usize,
    pub handoff_roots: usize,
}
impl<'a> Coordinator<'a> {
    pub fn new(
        expected: &Statement,
        headers: &'a [Header; 2],
        plans: &'a [Plan; 2],
    ) -> Result<Self, Error> {
        expected.validate()?;
        // One registered proof profile governs both steps and their handoff.
        // Individually valid headers cannot authorize a mixed-profile chain.
        if plans[0].options(codec::ProofCodec::Legacy)
            != plans[1].options(codec::ProofCodec::Legacy)
        {
            return Err(Error::Plan);
        }
        let mut steps = [
            super::Coordinator::new(&expected.steps[0], &headers[0], &plans[0])?,
            super::Coordinator::new(&expected.steps[1], &headers[1], &plans[1])?,
        ];
        let mut global = HashSet::new();
        for step in &mut steps {
            for d in step.census.pending_digests.drain(..) {
                if !global.insert(d) {
                    return Err(Error::Root);
                }
            }
        }
        for (i, plan) in plans.iter().enumerate() {
            extra_openings(plan, i)?;
        }
        Ok(Self {
            steps,
            headers,
            global,
            linked: false,
            poisoned: false,
        })
    }
    fn begin(&mut self, step: usize) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Order);
        }
        self.poisoned = true;
        if self.linked || step > 1 {
            return Err(Error::Order);
        }
        let expected = usize::from(self.steps[0].next == self.steps[0].plan.events.len());
        if step != expected {
            return Err(Error::Order);
        }
        Ok(())
    }
    fn register(&mut self, step: usize) -> Result<(), Error> {
        for d in self.steps[step].census.pending_digests.drain(..) {
            if self.global.len() >= MAX_ACCOUNTED_ROOTS || !self.global.insert(d) {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
    pub fn verify_input(
        &mut self,
        step: usize,
        index: usize,
        p: &argument::Proof,
    ) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_input(index, p)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }
    pub fn verify_join(&mut self, step: usize, index: usize, p: &join::Proof) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_join(index, p)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }
    pub fn verify_arithmetic(
        &mut self,
        step: usize,
        l: &layout::Layout,
        index: usize,
        p: &argument::Proof,
    ) -> Result<(), Error> {
        self.begin(step)?;
        self.steps[step].verify_arithmetic(l, index, p)?;
        self.register(step)?;
        self.poisoned = false;
        Ok(())
    }
    pub fn verify_handoff(&mut self, p: &join::Proof) -> Result<(), Error> {
        if self.steps[0]
            .plan
            .options(codec::ProofCodec::Legacy)
            .is_registered_variant()
        {
            self.poisoned = true;
            return Err(Error::Plan);
        }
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
        let st = carry_statement(self.headers)?;
        join::verify(&plan, &st, p).map_err(|_| Error::Proof)?;
        if p.opening.responses.len() != st.roots.len() {
            return Err(Error::Proof);
        }
        for (slot, (root, response)) in st.roots.iter().zip(&p.opening.responses).enumerate() {
            self.steps[slot % 2]
                .census
                .opening_response(root, response)?;
        }
        self.register(0)?;
        self.register(1)?;
        self.linked = true;
        self.poisoned = false;
        Ok(())
    }
    /// Called only after the enclosing stream reader observes actual EOF.
    /// There is no constructor from saved receipts or a claimed success flag.
    pub fn finish_inventory(self) -> Result<InventoryReport, Error> {
        if self.poisoned || !self.linked {
            return Err(Error::Incomplete);
        }
        let [a, b] = self.steps;
        let ea = extra_openings(a.plan, 0)?;
        let eb = extra_openings(b.plan, 1)?;
        let ra = a.census.finish_with_extra(a.plan, a.next, &ea)?;
        let rb = b.census.finish_with_extra(b.plan, b.next, &eb)?;
        let plan = carry_plan()?;
        Ok(InventoryReport {
            steps: [ra, rb],
            handoff_pairs: plan.pairs.len(),
            handoff_roots: plan.slots.len(),
        })
    }
}

#[cfg(test)]
mod carried_accounting_tests {
    use super::*;
    use std::sync::OnceLock;

    fn root(id: usize) -> Root {
        let mut digest = [0xab; 32];
        digest[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest, true),
        }
    }

    struct Fixture {
        expected: Statement,
        plans: [Plan; 2],
        headers: [Header; 2],
    }

    fn fixture() -> &'static Fixture {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let kinds = [
                tiny::ExecutionStep::Fresh,
                tiny::ExecutionStep::CarriedSecond,
            ];
            let plans = kinds.map(|step| {
                let recipe =
                    super::super::super::tiny_transformer_model_graph::recipe_for(step).unwrap();
                Plan::from_layout(&layout::plan(&recipe).unwrap()).unwrap()
            });
            let steps = std::array::from_fn(|step| {
                tiny::statement_for_step_with_roots(
                    kinds[step],
                    [0x79; 32],
                    &(0..tiny::role_specs().len())
                        .map(|index| root(step * 100_000 + index))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            });
            let headers = std::array::from_fn(|step| {
                Header::new(
                    &steps[step],
                    &plans[step],
                    (0..plans[step].helpers.len())
                        .map(|index| root(step * 100_000 + 10_000 + index))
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

    fn empty_join() -> join::Proof {
        // Deliberately not a proof. Every use below must fail before any
        // cryptographic verification or successful event advancement.
        join::Proof {
            opening: pcs::Proof { responses: vec![] },
        }
    }

    #[test]
    fn handoff_covers_fourteen_state_roles_and_all_26982_words() {
        use tiny::Role::*;
        let expected = vec![
            (UpdatedMasters, InitialMasters),
            (NextAdamM, InitialAdamM),
            (NextAdamV, InitialAdamV),
            (NextCounters, InitialCounters),
            (NextLearningRate, InitialLearningRate),
            (NextTrainingKey, InitialTrainingKey),
            (RawFp8Overwrite(0), InitialFp8State(0)),
            (RawFp8Overwrite(1), InitialFp8State(1)),
            (RawFp8Overwrite(2), InitialFp8State(2)),
            (RawFp8Overwrite(3), InitialFp8State(3)),
            (RawFp8Overwrite(4), InitialFp8State(4)),
            (RawFp8Overwrite(5), InitialFp8State(5)),
            (RawFp8Overwrite(6), InitialFp8State(6)),
            (RawFp8Overwrite(7), InitialFp8State(7)),
        ];
        assert_eq!(state_pairs(), expected);
        let plan = carry_plan().unwrap();
        assert_eq!(plan.slots.len(), 28);
        assert_eq!(plan.pairs.len(), 26_982);
        let specs = tiny::role_specs();
        let mut pair_offset = 0;
        for (slot, (old, new)) in expected.into_iter().enumerate() {
            let words = specs[role_index(old).unwrap()].words;
            assert_eq!(words, specs[role_index(new).unwrap()].words);
            assert_eq!(plan.slots[2 * slot].words, words);
            assert_eq!(plan.slots[2 * slot + 1].words, words);
            assert_eq!(plan.slots[2 * slot].role, format!("step0/{old:?}"));
            assert_eq!(plan.slots[2 * slot + 1].role, format!("step1/{new:?}"));
            for word in 0..words {
                assert_eq!(
                    plan.pairs[pair_offset + word],
                    join::Pair {
                        left_slot: 2 * slot,
                        left_index: word,
                        right_slot: 2 * slot + 1,
                        right_index: word,
                    }
                );
            }
            pair_offset += words;
        }
        assert_eq!(pair_offset, plan.pairs.len());
    }

    #[test]
    fn handoff_charges_one_extra_opening_per_state_endpoint_and_enforces_budget() {
        let f = fixture();
        for step in 0..2 {
            let plan = &f.plans[step];
            let extra = extra_openings(plan, step).unwrap();
            assert_eq!(extra.len(), plan.expected_openings.len());
            assert_eq!(extra.iter().sum::<usize>(), 14);
            let endpoints = state_pairs()
                .into_iter()
                .map(|(old, new)| role_index(if step == 0 { old } else { new }).unwrap())
                .collect::<HashSet<_>>();
            for (index, &count) in extra.iter().enumerate() {
                assert_eq!(count, usize::from(endpoints.contains(&index)));
                assert!(plan.expected_openings[index] + count <= pcs::MAX_NATIVE_OPENINGS);
            }
            let mut exhausted = plan.clone();
            exhausted.expected_openings[*endpoints.iter().next().unwrap()] =
                pcs::MAX_NATIVE_OPENINGS;
            assert_eq!(extra_openings(&exhausted, step), Err(Error::Budget));
        }
        assert_eq!(extra_openings(&f.plans[0], 2), Err(Error::Plan));
    }

    #[test]
    fn chain_rejects_changed_profiles_plans_headers_stages_and_run_identity() {
        let f = fixture();
        assert_eq!(
            Statement::from_bytes(&f.expected.to_bytes()).unwrap(),
            f.expected
        );
        let mut wrong = f.expected.clone();
        wrong.steps.swap(0, 1);
        assert!(wrong.validate().is_err());
        let mut wrong = f.expected.clone();
        wrong.steps[1].profile = zkml_verifier::tiny_transformer::PROFILE_DIGEST;
        assert!(wrong.validate().is_err());
        let mut wrong = f.expected.clone();
        wrong.steps[1].run[0] ^= 1;
        assert!(wrong.validate().is_err());
        let mut wrong = f.expected.clone();
        wrong.steps[1].boundaries[0].root.root = wrong.steps[0].boundaries[0].root.root;
        assert_eq!(wrong.validate(), Err(Error::Root));
        let mut encoded = f.expected.to_bytes();
        encoded.push(0);
        assert!(Statement::from_bytes(&encoded).is_err());
        encoded.pop();
        encoded.pop();
        assert!(Statement::from_bytes(&encoded).is_err());

        let mut plans = f.plans.clone();
        plans[1].step = tiny::ExecutionStep::Fresh;
        assert!(Coordinator::new(&f.expected, &f.headers, &plans).is_err());
        let mut headers = f.headers.clone();
        headers.swap(0, 1);
        assert!(Coordinator::new(&f.expected, &headers, &f.plans).is_err());
        let mut headers = f.headers.clone();
        headers[1].graph_sha256[0] ^= 1;
        assert!(Coordinator::new(&f.expected, &headers, &f.plans).is_err());
        let mut headers = f.headers.clone();
        headers[1].helpers[0] = headers[0].helpers[0].clone();
        assert!(matches!(
            Coordinator::new(&f.expected, &headers, &f.plans),
            Err(Error::Root)
        ));
    }

    #[test]
    fn wrong_step_or_wrong_event_poisons_the_entire_chain() {
        let f = fixture();
        for wrong_step in [1, 2] {
            let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
            assert_eq!(
                c.verify_join(wrong_step, 0, &empty_join()),
                Err(Error::Order)
            );
            assert!(c.poisoned);
            assert_eq!(c.steps[0].next, 0);
            assert_eq!(c.steps[1].next, 0);
            assert_eq!(c.verify_join(0, 0, &empty_join()), Err(Error::Order));
            assert!(c.finish_inventory().is_err());
        }
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        // Step zero is right, but WordJoin zero cannot precede Input zero.
        assert_eq!(c.verify_join(0, 0, &empty_join()), Err(Error::Order));
        assert!(c.poisoned && c.steps[0].poisoned);
        assert_eq!(c.steps[0].next, 0);
        assert!(c.finish_inventory().is_err());
    }

    #[test]
    fn missing_or_early_handoff_never_finishes_an_inventory() {
        let f = fixture();
        let c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        assert!(matches!(c.finish_inventory(), Err(Error::Incomplete)));
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        assert_eq!(c.verify_handoff(&empty_join()), Err(Error::Incomplete));
        assert!(c.poisoned && !c.linked);
        assert!(matches!(c.finish_inventory(), Err(Error::Incomplete)));
    }

    #[test]
    fn future_step_endpoints_and_helpers_cannot_be_reallocated_as_masks() {
        let f = fixture();
        let current = f.headers[0].root(RootRef::Boundary(0)).unwrap();
        let future = [
            f.headers[1].root(RootRef::Boundary(0)).unwrap(),
            f.headers[1].root(RootRef::Helper(0)).unwrap(),
        ];
        for (case, (target, mask)) in future
            .iter()
            .flat_map(|target| [(target, true), (target, false)])
            .enumerate()
        {
            let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
            assert!(c.global.contains(&target.commitment.root));
            c.begin(0).unwrap();
            let mut response = pcs::Response {
                mask_root: root(900_000 + 2 * case).commitment.root,
                blended: vec![],
                code_blind_root: root(900_001 + 2 * case).commitment.root,
                code_test: vec![],
                queries: vec![],
            };
            if mask {
                response.mask_root = target.commitment.root;
            } else {
                response.code_blind_root = target.commitment.root;
            }
            // Inject allocation metadata only, as in the base census tests.
            // No proof is verified and neither event cursor is advanced.
            c.steps[0]
                .census
                .opening_response(&current, &response)
                .unwrap();
            assert_eq!(c.register(0), Err(Error::Root));
            assert!(c.poisoned);
            assert_eq!(c.steps[0].next, 0);
            assert_eq!(c.steps[1].next, 0);
            assert_eq!(c.begin(0), Err(Error::Order));
            assert!(c.finish_inventory().is_err());
        }
    }
    /// Only predecessor metadata is primed. This cannot exist in a production
    /// build and does not establish that any preceding training event verified.
    fn prime_predecessor_metadata<'a>(f: &'a Fixture) -> Coordinator<'a> {
        let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        for step in &mut c.steps {
            step.next = step.plan.events.len();
            for account in step.census.accounts.values_mut() {
                account.openings = step.plan.expected_openings[account.endpoint.unwrap()];
            }
        }
        c
    }

    #[test]
    #[ignore = "generate only the targeted genuine handoff fixture with tiny_transformer_handoff_fixture; set TINY792_HANDOFF_FIXTURE"]
    fn genuine_28_root_handoff_reaches_production_success_and_rejects_mutations() {
        use super::super::codec::ProofCodec;
        use std::{fs, path::PathBuf};
        let directory = PathBuf::from(
            std::env::var_os("TINY792_HANDOFF_FIXTURE").expect("TINY792_HANDOFF_FIXTURE required"),
        );
        // Fixture selection is independent verifier/test configuration, never
        // inferred from prover-controlled roots or proof bytes.
        let profile = match std::env::var("TINY792_HANDOFF_MASK_PROFILE") {
            Err(std::env::VarError::NotPresent) => gkr::MaskProfile::SeparateV1,
            Ok(value) if value == "separate" => gkr::MaskProfile::SeparateV1,
            Ok(value) if value == "packed" => gkr::MaskProfile::PackedV1,
            _ => panic!("TINY792_HANDOFF_MASK_PROFILE must be separate or packed"),
        };
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.join("REPORT.json")).unwrap()).unwrap();
        let expected_label = match profile {
            gkr::MaskProfile::SeparateV1 => "separate-v1",
            gkr::MaskProfile::PackedV1 => "packed-v1",
        };
        match report
            .get("mask_profile")
            .and_then(serde_json::Value::as_str)
        {
            Some(label) => assert_eq!(label, expected_label),
            None => assert_eq!(
                profile,
                gkr::MaskProfile::SeparateV1,
                "packed handoff fixture must record its explicit profile"
            ),
        }
        let expected =
            Statement::from_bytes(&fs::read(directory.join("expected.chain")).unwrap()).unwrap();
        let kinds = [
            tiny::ExecutionStep::Fresh,
            tiny::ExecutionStep::CarriedSecond,
        ];
        let plans = kinds.map(|kind| {
            let recipe =
                crate::private_training::tiny_transformer_model_graph::recipe_for(kind).unwrap();
            Plan::from_layout_with_profile(&layout::plan(&recipe).unwrap(), profile).unwrap()
        });
        let headers = std::array::from_fn(|step| {
            Header::from_bytes(
                &fs::read(directory.join(format!("header{step}.bin"))).unwrap(),
                &expected.steps[step],
                &plans[step],
            )
            .unwrap()
        });
        let f = Fixture {
            expected,
            plans,
            headers,
        };
        let plan = carry_plan().unwrap();
        let st = carry_statement(&f.headers).unwrap();
        assert_eq!((plan.slots.len(), plan.pairs.len()), (28, 26982));
        for (codec, file) in [
            (ProofCodec::Legacy, "handoff.legacy"),
            (ProofCodec::Compact, "handoff.compact"),
        ] {
            let bytes = fs::read(directory.join(file)).unwrap();
            assert!(
                bytes.len() <= super::super::frame_limits::join_limit(&plan, &st, codec).unwrap()
            );
            let proof = codec.decode_join(&plan, &st, &bytes).unwrap();
            let mut c = prime_predecessor_metadata(&f);
            c.verify_handoff(&proof).unwrap();
            assert!(c.linked && !c.poisoned);
            assert_eq!(
                c.global.len(),
                c.steps
                    .iter()
                    .map(|s| s.census.digests.len())
                    .sum::<usize>()
            );
            assert_eq!(c.verify_handoff(&proof), Err(Error::Order));
            assert!(c.finish_inventory().is_err()); // duplicate attempt poisons
            let mut c = prime_predecessor_metadata(&f);
            c.verify_handoff(&proof).unwrap();
            let report = c.finish_inventory().unwrap();
            assert_eq!((report.handoff_roots, report.handoff_pairs), (28, 26982));
            assert_eq!(
                report.steps[0].masking_trees + report.steps[1].masking_trees,
                56
            );
            let mut bad = proof.clone();
            bad.opening.responses[0].queries[0].original[0] +=
                crate::goldilocks::Goldilocks::from(1u64);
            let mut c = prime_predecessor_metadata(&f);
            assert_eq!(c.verify_handoff(&bad), Err(Error::Proof));
            assert!(c.finish_inventory().is_err());
            let mut changed = st.clone();
            changed.context[0] ^= 1;
            assert!(join::verify(&plan, &changed, &proof).is_err());
            let mut changed = st.clone();
            changed.roots.swap(0, 1);
            assert!(join::verify(&plan, &changed, &proof).is_err());
            let mut changed_plan = plan.clone();
            changed_plan.pairs[0].right_index = 1;
            assert!(join::verify(&changed_plan, &st, &proof).is_err());
            // A changed header still validates structurally, but its digest
            // changes the actual carry context and the proof cannot be reused.
            let mut changed_f = Fixture {
                expected: f.expected.clone(),
                plans: f.plans.clone(),
                headers: f.headers.clone(),
            };
            changed_f.headers[0].helpers[0] = root(987654);
            let mut c = prime_predecessor_metadata(&changed_f);
            assert_eq!(c.verify_handoff(&proof), Err(Error::Proof));
            assert!(c.finish_inventory().is_err());
            println!(
                "genuine_handoff_codec={} mask_profile={} roots=28 pairs=26982 preceding_training_events_verified=false",
                codec.label(),
                expected_label
            );
        }
    }

    #[test]
    fn chain_rejects_mixed_mask_profiles_even_with_individually_valid_headers() {
        let f = fixture();
        let mut plans = f.plans.clone();
        let recipe = super::super::super::tiny_transformer_model_graph::recipe_for(
            tiny::ExecutionStep::CarriedSecond,
        )
        .unwrap();
        plans[1] = Plan::from_layout_with_profile(
            &layout::plan(&recipe).unwrap(),
            gkr::MaskProfile::PackedV1,
        )
        .unwrap();
        let mut headers = f.headers.clone();
        headers[1] =
            Header::new(&f.expected.steps[1], &plans[1], headers[1].helpers.clone()).unwrap();
        assert!(headers[1].validate(&f.expected.steps[1], &plans[1]).is_ok());
        assert!(matches!(
            Coordinator::new(&f.expected, &headers, &plans),
            Err(Error::Plan)
        ));
    }
}

#[path = "carried/registered.rs"]
mod registered;

#[cfg(test)]
#[path = "carried/registered_handoff_tests.rs"]
mod registered_handoff_tests;
