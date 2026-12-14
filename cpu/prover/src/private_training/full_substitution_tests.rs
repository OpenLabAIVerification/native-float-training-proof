//! Negative controls on GENUINE preserved-baseline packets before deletion.
//!
//! Each selected unchanged packet first verifies under its approved component
//! statement. A second verification substitutes a valid-shaped endpoint while
//! retaining the SAME canonical equations/plan/context and the SAME proof.
//! Rejection must reach the cryptographic boundary-opening check. This is not
//! a parser test, a newly forged proof, or a mutated COMPLETE-chain experiment.
//! No original live commitment is opened, imported, cloned or counter-reset.
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, PrimeField, Zero};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Instant;
use zkml_reduction::adamw_native_private_pcs::Root;
use zkml_reduction::adamw_ssa::native_optimizer_full as numeric;
use zkml_reduction::private_training::{
    argument, fp32_full_layout, full_backward, full_handoff as chain, global_word_join as join,
    native_optimizer_full as optimizer, numeric_step, numerical_gradient,
};

pub(super) const EXPECTED_ARGUMENT_PROOFS: usize = 5;
pub(super) const EXPECTED_JOIN_PROOFS: usize = 12;
pub(super) const EXPECTED_PROOFS: usize = EXPECTED_ARGUMENT_PROOFS + EXPECTED_JOIN_PROOFS;

/// One genuine representative of every argument family, not every instance.
pub(super) fn selected_argument(kind: chain::ArgumentKind) -> bool {
    matches!(
        kind,
        chain::ArgumentKind::Forward(0)
            | chain::ArgumentKind::Conversion { step: 0, index: 0 }
            | chain::ArgumentKind::BackwardPart { step: 0, index: 0 }
            | chain::ArgumentKind::OptimizerState
            | chain::ArgumentKind::OptimizerBatch(0)
    )
}

fn argument_family(kind: chain::ArgumentKind) -> &'static str {
    match kind {
        chain::ArgumentKind::Forward(_) => "Forward",
        chain::ArgumentKind::Conversion { .. } => "Conversion",
        chain::ArgumentKind::BackwardPart { .. } => "BackwardPart",
        chain::ArgumentKind::OptimizerState => "OptimizerState",
        chain::ArgumentKind::OptimizerBatch(_) => "OptimizerBatch",
    }
}

const CASES: [&str; 22] = [
    "zero-private-recipe-state-argument",
    "fabricated-first-gradient-table",
    "same-shape-gradient-roles-swapped",
    "fabricated-updated-execution-checkpoint",
    "stale-initial-execution-checkpoint",
    "first-moment-output-reset-to-zero",
    "initial-raw-masters-replayed-as-updated-masters",
    "zero-private-recipe-state-distribution",
    "forward-anchor-foreign-root",
    "forward-input-foreign-root",
    "conversion-anchor-foreign-root",
    "conversion-raw-input-foreign-root",
    "backward-part-port-foreign-root",
    "optimizer-batch-packed-foreign-root",
    "backward-0-input-foreign-root",
    "backward-1-input-foreign-root",
    "backward-0-parts-foreign-root",
    "backward-1-parts-foreign-root",
    "backward-0-outputs-foreign-root",
    "backward-1-outputs-foreign-root",
    "gradient-1-projection-foreign-root",
    "execution-0-projection-foreign-root",
];
pub(super) const EXPECTED_CASES: usize = CASES.len();

fn foreign_join_case(kind: chain::JoinKind) -> Option<&'static str> {
    match kind {
        chain::JoinKind::BackwardInput(0) => Some(CASES[14]),
        chain::JoinKind::BackwardInput(1) => Some(CASES[15]),
        chain::JoinKind::BackwardParts(0) => Some(CASES[16]),
        chain::JoinKind::BackwardParts(1) => Some(CASES[17]),
        chain::JoinKind::BackwardOutputs(0) => Some(CASES[18]),
        chain::JoinKind::BackwardOutputs(1) => Some(CASES[19]),
        chain::JoinKind::GradientProjection(1) => Some(CASES[20]),
        chain::JoinKind::ExecutionProjection(0) => Some(CASES[21]),
        _ => None,
    }
}

fn require(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(message.into()) }
}
fn root_same(a: &Root, b: &Root) -> bool {
    zkml_reduction::adamw_ssa_gkr::same_root(a, b)
}
fn gradient_pair(values: &[B]) -> Result<(usize, usize), String> {
    require(
        values.len() == numeric::PARAMETERS,
        "gradient precondition length",
    )?;
    let mut ranges = Vec::new();
    let mut start = 0;
    for &len in &numeric::TENSOR_LENGTHS {
        ranges.push(start..start + len);
        start += len;
    }
    for a in 0..ranges.len() {
        for b in a + 1..ranges.len() {
            if ranges[a].len() == ranges[b].len()
                && values[ranges[a].clone()] != values[ranges[b].clone()]
            {
                return Ok((a, b));
            }
        }
    }
    Err("fixture has no unequal same-shaped gradient roles for permutation control".into())
}
fn flip_low_raw_bit(values: &[B]) -> Result<Vec<B>, String> {
    require(!values.is_empty(), "empty raw-gradient vector")?;
    let mut result = values.to_vec();
    let raw = values[0].into_bigint().0[0];
    require(
        raw <= u32::MAX as u64,
        "gradient source is not a raw u32 word",
    )?;
    // A mantissa-bit flip preserves a finite FP32 exponent, unlike addition
    // that might carry into the infinity exponent at the largest finite word.
    require(
        raw as u32 & 0x7f80_0000 != 0x7f80_0000,
        "nonfinite source gradient",
    )?;
    result[0] = B::from(raw ^ 1);
    require(
        result != values,
        "counterfactual gradient must actually differ",
    )?;
    Ok(result)
}

pub(super) struct Controls {
    statement: chain::Statement,
    descriptors: Vec<chain::JoinDescriptor>,
    wrong_gradient: FreshCommitment,
    wrong_checkpoint: FreshCommitment,
    zero_moments: FreshCommitment,
    zero_recipe_state: FreshCommitment,
    pair: (usize, usize),
    changed_checkpoint_words: usize,
    nonzero_moment_words: usize,
    seen: HashSet<&'static str>,
    results: Vec<Value>,
    argument_descriptors: Vec<chain::ArgumentDescriptor>,
    checked_arguments: HashSet<String>,
    checked_joins: HashSet<String>,
    skipped_arguments: HashSet<String>,
    foreign_commitments: Vec<FreshCommitment>,
}

impl Controls {
    /// Supplied values are the driver's actual synthetic execution values, not
    /// verifier approval. They establish that these counterfactual equalities
    /// are false. Only the resulting PUBLIC roots enter negative verification.
    pub(super) fn prepare(
        st: &chain::Statement,
        gradient_values: &[B],
        initial_checkpoint: &[B],
        updated_checkpoint: &[B],
        first_moments: &[B],
    ) -> Result<Self, String> {
        st.validate()
            .map_err(|e| format!("approved baseline statement: {e:?}"))?;
        for values in [
            gradient_values,
            initial_checkpoint,
            updated_checkpoint,
            first_moments,
        ] {
            require(
                values.len() == numeric::PARAMETERS,
                "counterfactual endpoint must contain116 words",
            )?;
        }
        let pair = gradient_pair(gradient_values)?;
        let changed_checkpoint_words = initial_checkpoint
            .iter()
            .zip(updated_checkpoint)
            .filter(|(a, b)| a != b)
            .count();
        let nonzero_moment_words = first_moments.iter().filter(|x| !x.is_zero()).count();
        require(
            changed_checkpoint_words > 0,
            "stale checkpoint must differ numerically from updated checkpoint",
        )?;
        require(
            nonzero_moment_words > 0,
            "zero moment reset must differ from actual carried moments",
        )?;
        require(
            !root_same(&st.optimizer.outputs[6], &st.optimizer.outputs[7]),
            "initial and updated checkpoint roots must differ",
        )?;
        require(
            !root_same(&st.optimizer.inputs[0], &st.optimizer.outputs[4]),
            "initial and updated raw-master roots must differ",
        )?;
        require(
            st.optimizer
                .policy
                .lr_policy
                .bounds()
                .iter()
                .all(|bounds| bounds[0] > 0),
            "zero recipe-state must violate approved positive LR bounds",
        )?;
        let mut altered_checkpoint = updated_checkpoint.to_vec();
        altered_checkpoint[0] += B::one();
        let make = |values: &[B]| {
            FreshCommitment::commit(values)
                .map_err(|e| format!("fresh counterfactual commitment: {e:?}"))
        };
        let controls = Self {
            statement: st.clone(),
            descriptors: chain::join_manifest(st)
                .map_err(|e| format!("approved join manifest: {e:?}"))?,
            wrong_gradient: make(&flip_low_raw_bit(gradient_values)?)?,
            wrong_checkpoint: make(&altered_checkpoint)?,
            zero_moments: make(&vec![B::zero(); numeric::PARAMETERS])?,
            zero_recipe_state: make(&vec![B::zero(); numeric::STATE_WORDS])?,
            pair,
            changed_checkpoint_words,
            nonzero_moment_words,
            seen: HashSet::new(),
            results: Vec::new(),
            argument_descriptors: chain::argument_manifest(st)
                .map_err(|e| format!("approved argument manifest: {e:?}"))?,
            checked_arguments: HashSet::new(),
            checked_joins: HashSet::new(),
            skipped_arguments: HashSet::new(),
            foreign_commitments: Vec::new(),
        };
        for root in [
            &controls.wrong_gradient,
            &controls.wrong_checkpoint,
            &controls.zero_moments,
            &controls.zero_recipe_state,
        ] {
            require(
                root.openings_used() == 0,
                "counterfactual commitment unexpectedly opened",
            )?;
        }
        Ok(controls)
    }

    fn record(
        &mut self,
        name: &'static str,
        key: &str,
        error: &str,
        detail: &str,
        elapsed: f64,
    ) -> Result<(), String> {
        require(
            self.seen.insert(name),
            "substitution case executed more than once",
        )?;
        self.results.push(json!({"case":name,"packet_key":key,
            "genuine_unchanged_proof":true,"positive_original_component_verified":true,
            "approved_equations_or_plan_unchanged":true,"public_context_unchanged":true,
            "altered_endpoint_shape_validated":true,"cryptographic_rejection":true,
            "control_type":"value-or-role-substitution",
            "rejection_stage":error,"detail":detail,"elapsed_seconds":elapsed,
            "parser_control":false,"whole_modified_complete_chain":false}));
        Ok(())
    }

    /// A different, honestly generated commitment of the same physical shape.
    /// Its numerical message need not differ: these controls test root binding,
    /// separately from the original value-guarded counterfactual cases.
    fn foreign_root(&mut self, expected: &Root, forbidden: &[Root]) -> Result<Root, String> {
        zkml_reduction::adamw_native_private_pcs::geometry(expected)
            .map_err(|e| format!("approved endpoint geometry: {e:?}"))?;
        let state = FreshCommitment::commit(&vec![B::zero(); 1usize << expected.variables])
            .map_err(|e| format!("fresh same-shape foreign commitment: {e:?}"))?;
        let root = state.public_root();
        require(
            root.variables == expected.variables
                && root.commitment.hide == expected.commitment.hide,
            "foreign endpoint changed physical geometry or hiding declaration",
        )?;
        require(
            forbidden.iter().all(|old| !root_same(old, &root)),
            "foreign endpoint must be a distinct physical commitment",
        )?;
        require(
            state.openings_used() == 0,
            "foreign endpoint unexpectedly opened",
        )?;
        self.foreign_commitments.push(state);
        Ok(root)
    }

    fn mark_foreign_record(&mut self) -> Result<(), String> {
        let result = self
            .results
            .last_mut()
            .ok_or("foreign control record missing")?;
        result["control_type"] = json!("fresh-same-shape-commitment-identity-substitution");
        result["numerical_message_inequality_asserted"] = json!(false);
        result["foreign_root_provenance"] =
            json!("FreshCommitment::commit; independent fresh pad; never opened");
        Ok(())
    }

    pub(super) fn check_argument(
        &mut self,
        kind: chain::ArgumentKind,
        proof: &argument::Proof,
    ) -> Result<(), String> {
        if !selected_argument(kind) {
            self.skipped_arguments.insert(format!("{kind:?}"));
            return Ok(());
        }
        let start = Instant::now();
        let descriptor = self
            .argument_descriptors
            .iter()
            .find(|d| d.kind == kind)
            .ok_or("canonical argument descriptor missing")?
            .clone();
        require(
            !self.checked_arguments.contains(&descriptor.file),
            "argument representative checked more than once",
        )?;
        let st = self.statement.clone();
        let (c, groups, targets, context) = match kind {
            chain::ArgumentKind::Forward(0) => {
                numeric_step::verify(&st.first_step, proof)
                    .map_err(|e| format!("genuine forward wrapper rejected: {e:?}"))?;
                let (c, groups) = numeric_step::approved(&st.first_step)
                    .map_err(|e| format!("canonical forward compiler: {e:?}"))?;
                let mut targets = st.first_step.base.roots.clone();
                targets.push(st.first_step.anchors.clone());
                (
                    c,
                    groups,
                    targets,
                    numeric_step::context(&st.first_step)
                        .map_err(|e| format!("canonical forward context: {e:?}"))?,
                )
            }
            chain::ArgumentKind::Conversion { step: 0, index: 0 } => {
                full_backward::verify_conversion(&st.first_backward, 0, proof)
                    .map_err(|e| format!("genuine conversion wrapper rejected: {e:?}"))?;
                let a = full_backward::approved(&st.first_backward)
                    .map_err(|e| format!("canonical backward recipe: {e:?}"))?;
                let (c, groups) = numerical_gradient::conversion_circuit(
                    &a.sources,
                    &vec![0; numerical_gradient::SOURCE_COUNT],
                    &vec![0; numerical_gradient::SOURCE_COUNT],
                    0,
                )
                .map_err(|e| format!("canonical conversion compiler: {e:?}"))?;
                (
                    c,
                    groups,
                    full_backward::conversion_targets(&st.first_backward),
                    full_backward::conversion_context(&st.first_backward, 0)
                        .map_err(|e| format!("canonical conversion context: {e:?}"))?,
                )
            }
            chain::ArgumentKind::BackwardPart { step: 0, index: 0 } => {
                full_backward::verify_part(&st.first_backward, 0, proof)
                    .map_err(|e| format!("genuine backward-part wrapper rejected: {e:?}"))?;
                let a = full_backward::approved(&st.first_backward)
                    .map_err(|e| format!("canonical backward recipe: {e:?}"))?;
                let words = a
                    .recipe
                    .graph
                    .eval(&vec![0; numerical_gradient::SOURCE_COUNT])
                    .map_err(|e| format!("canonical backward dummy words: {e:?}"))?;
                let (c, groups) = fp32_full_layout::compile_part(&a.layout, 0, &words)
                    .map_err(|e| format!("canonical backward-part compiler: {e:?}"))?;
                (
                    c,
                    groups,
                    full_backward::part_targets(&st.first_backward, 0)
                        .map_err(|e| format!("canonical backward-part targets: {e:?}"))?,
                    full_backward::part_context(&st.first_backward, 0)
                        .map_err(|e| format!("canonical backward-part context: {e:?}"))?,
                )
            }
            chain::ArgumentKind::OptimizerState => {
                let (c, groups, _) = optimizer::state_circuit(&st.optimizer.policy)
                    .map_err(|e| format!("canonical recipe-state compiler: {e:?}"))?;
                (
                    c,
                    groups,
                    vec![st.optimizer.state.clone()],
                    optimizer::context(&st.optimizer, b"recipe-state")
                        .map_err(|e| format!("canonical state context: {e:?}"))?,
                )
            }
            chain::ArgumentKind::OptimizerBatch(0) => {
                let (_, _, state) = optimizer::state_circuit(&st.optimizer.policy)
                    .map_err(|e| format!("canonical recipe-state compiler: {e:?}"))?;
                let spec = *numeric::batches()
                    .first()
                    .ok_or("optimizer batch missing")?;
                let (c, groups) = optimizer::batch_circuit(spec, &state)
                    .map_err(|e| format!("canonical optimizer-batch compiler: {e:?}"))?;
                (
                    c,
                    groups,
                    vec![st.optimizer.batches[0].clone()],
                    optimizer::context(&st.optimizer, &optimizer::batch_stage(0))
                        .map_err(|e| format!("canonical optimizer-batch context: {e:?}"))?,
                )
            }
            _ => return Err("selected argument has no configured control".into()),
        };
        require(
            targets.len() == descriptor.targets.len()
                && targets
                    .iter()
                    .zip(&descriptor.targets)
                    .all(|(a, b)| root_same(a, b)),
            "canonical argument targets changed",
        )?;
        // The first three families passed their actual wrapper above. These
        // optimizer branches use the same direct verifier as StreamVerifier.
        if matches!(
            kind,
            chain::ArgumentKind::OptimizerState | chain::ArgumentKind::OptimizerBatch(_)
        ) {
            argument::verify(&c.program, &groups, &targets, &context, proof)
                .map_err(|e| format!("genuine original argument rejected: {e:?}"))?;
        }
        let cases = match kind {
            chain::ArgumentKind::Forward(0) => vec![(CASES[8], targets.len() - 1), (CASES[9], 0)],
            chain::ArgumentKind::Conversion { step: 0, index: 0 } => {
                vec![(CASES[10], 0), (CASES[11], 1)]
            }
            chain::ArgumentKind::BackwardPart { step: 0, index: 0 } => vec![(CASES[12], 0)],
            chain::ArgumentKind::OptimizerState => vec![(CASES[0], 0)],
            chain::ArgumentKind::OptimizerBatch(0) => vec![(CASES[13], 0)],
            _ => return Err("selected argument has no configured endpoints".into()),
        };
        for (name, index) in cases {
            let mut wrong = targets.clone();
            wrong[index] = if kind == chain::ArgumentKind::OptimizerState {
                self.zero_recipe_state.public_root()
            } else {
                self.foreign_root(&targets[index], &targets)?
            };
            zkml_reduction::adamw_native_private_pcs::geometry(&wrong[index])
                .map_err(|e| format!("counterfactual argument geometry: {e:?}"))?;
            require(
                wrong[index].variables == targets[index].variables,
                "argument substitution changed geometry",
            )?;
            // Keep the ORIGINAL approved context. Mutating the wrapper statement
            // would also mutate its context and could stop before the PCS join.
            let rejected = argument::verify(&c.program, &groups, &wrong, &context, proof);
            require(
                rejected == Err(argument::Error::Join),
                &format!(
                    "expected cryptographic boundary Join rejection for {name}, got {rejected:?}"
                ),
            )?;
            let detail = if kind == chain::ArgumentKind::OptimizerState {
                "same approved recipe equations and digest; output state replaced by fresh committed zeros, which violate positive LR admission"
            } else {
                "one approved endpoint replaced by a fresh same-shape commitment; exact original program, groups, context and genuine proof retained; numerical message inequality is not asserted"
            };
            self.record(
                name,
                &descriptor.file,
                "argument::Error::Join",
                detail,
                start.elapsed().as_secs_f64(),
            )?;
            if kind != chain::ArgumentKind::OptimizerState {
                self.mark_foreign_record()?;
            }
        }
        self.checked_arguments.insert(descriptor.file);
        Ok(())
    }

    fn negative_join(
        &mut self,
        name: &'static str,
        descriptor: &chain::JoinDescriptor,
        changed: &join::Statement,
        proof: &join::Proof,
        detail: &str,
    ) -> Result<(), String> {
        let start = Instant::now();
        require(
            changed.context == descriptor.statement.context
                && changed.plan_sha256 == descriptor.statement.plan_sha256,
            "negative control must retain approved context and plan",
        )?;
        changed.validate(&descriptor.plan).map_err(|e| {
            format!("negative endpoint failed shape/policy preflight instead of crypto: {e:?}")
        })?;
        let rejection = join::verify(&descriptor.plan, changed, proof);
        require(
            rejection == Err(join::Error::Opening),
            &format!("expected cryptographic Opening rejection for{name}, got {rejection:?}"),
        )?;
        self.record(
            name,
            &descriptor.file,
            "global_word_join::Error::Opening",
            detail,
            start.elapsed().as_secs_f64(),
        )
    }

    pub(super) fn check_join(
        &mut self,
        kind: chain::JoinKind,
        proof: &join::Proof,
    ) -> Result<(), String> {
        let d = self
            .descriptors
            .iter()
            .find(|d| d.kind == kind)
            .ok_or("canonical join descriptor missing")?
            .clone();
        require(
            !self.checked_joins.contains(&d.file),
            "canonical join checked more than once",
        )?;
        join::verify(&d.plan, &d.statement, proof)
            .map_err(|e| format!("genuine original {} proof rejected: {e:?}", d.file))?;
        match kind {
            chain::JoinKind::GradientProjection(0) => {
                let mut wrong = d.statement.clone();
                wrong.table = self.wrong_gradient.public_root();
                self.negative_join(
                    CASES[1],
                    &d,
                    &wrong,
                    proof,
                    "fresh committed gradient changes one actual raw FP32 mantissa bit",
                )?;
                let mut wrong = d.statement.clone();
                wrong.leaves.swap(self.pair.0, self.pair.1);
                self.negative_join(CASES[2],&d,&wrong,proof,"two actual unequal same-shaped parameter-gradient commitments exchange roles; approved index map unchanged")?;
            }
            chain::JoinKind::ExecutionProjection(1) => {
                let mut wrong = d.statement.clone();
                wrong.table = self.wrong_checkpoint.public_root();
                self.negative_join(CASES[3],&d,&wrong,proof,"fresh updated checkpoint changes one actual execution field value; equality is false")?;
                let mut wrong = d.statement.clone();
                wrong.table = self.statement.optimizer.outputs[6].clone();
                self.negative_join(CASES[4],&d,&wrong,proof,"actual initial execution checkpoint substituted for actual first-updated checkpoint; host vectors differ")?;
            }
            chain::JoinKind::OptimizerOutput => {
                let start = numeric::batches().len();
                let mut wrong = d.statement.clone();
                wrong.leaves[start] = self.zero_moments.public_root();
                self.negative_join(CASES[5],&d,&wrong,proof,"fresh committed all-zero first-moment output replaces the actual nonzero first-moment vector; this is a boundary reset control, not a separately forged second-update proof")?;
                let mut wrong = d.statement.clone();
                wrong.leaves[start + 4] = self.statement.optimizer.inputs[0].clone();
                self.negative_join(CASES[6],&d,&wrong,proof,"actual approved initial raw-master commitment replayed at updated raw-master output; changed execution checkpoint and deterministic conversion support the stale-value precondition")?;
            }
            chain::JoinKind::OptimizerInput => {
                let mut wrong = d.statement.clone();
                wrong.leaves[0] = self.zero_recipe_state.public_root();
                self.negative_join(CASES[7],&d,&wrong,proof,"fresh zero recipe/coefficient-state commitment replaces the approved proved private recipe-state input; same distribution map and context")?;
            }
            _ => {
                let name =
                    foreign_join_case(kind).ok_or("canonical join has no configured control")?;
                let mut wrong = d.statement.clone();
                let forbidden = std::iter::once(&wrong.table)
                    .chain(&wrong.leaves)
                    .cloned()
                    .collect::<Vec<_>>();
                let original = wrong
                    .leaves
                    .first()
                    .ok_or("join has no local endpoint")?
                    .clone();
                wrong.leaves[0] = self.foreign_root(&original, &forbidden)?;
                self.negative_join(name, &d, &wrong, proof,
                    "first local endpoint replaced by a fresh same-shape commitment; original public schedule and context retained; numerical message inequality is not asserted")?;
                self.mark_foreign_record()?;
            }
        }
        self.checked_joins.insert(d.file);
        Ok(())
    }

    pub(super) fn summary(&self) -> Value {
        let pending = CASES
            .iter()
            .copied()
            .filter(|x| !self.seen.contains(x))
            .collect::<Vec<_>>();
        let selected = self
            .argument_descriptors
            .iter()
            .filter(|d| selected_argument(d.kind))
            .collect::<Vec<_>>();
        let missing_arguments = selected
            .iter()
            .filter(|d| !self.checked_arguments.contains(&d.file))
            .map(|d| d.file.as_str())
            .collect::<Vec<_>>();
        let missing_joins = self
            .descriptors
            .iter()
            .filter(|d| !self.checked_joins.contains(&d.file))
            .map(|d| d.file.as_str())
            .collect::<Vec<_>>();
        let families = [
            "Forward",
            "Conversion",
            "BackwardPart",
            "OptimizerState",
            "OptimizerBatch",
        ];
        let covered_families = families
            .iter()
            .copied()
            .filter(|family| {
                selected.iter().any(|d| {
                    argument_family(d.kind) == *family && self.checked_arguments.contains(&d.file)
                })
            })
            .collect::<Vec<_>>();
        let missing_families = families
            .iter()
            .copied()
            .filter(|family| !covered_families.contains(family))
            .collect::<Vec<_>>();
        let mut skipped = self.skipped_arguments.iter().collect::<Vec<_>>();
        skipped.sort();
        let complete = pending.is_empty()
            && missing_arguments.is_empty()
            && missing_joins.is_empty()
            && selected.len() == EXPECTED_ARGUMENT_PROOFS
            && self.descriptors.len() == EXPECTED_JOIN_PROOFS;
        json!({"schema":"baseline-full116-genuine-component-substitutions-v2",
            "genuine_packet_based":true,"parser_controls":false,
            "complete":complete,"configured_case_completion":complete,
            "completion_scope":"configured representative argument controls and all canonical direct joins; not all argument instances or modified whole-chain proofs",
            "passed":self.results.len(),"expected":CASES.len(),
            "pending":pending,"results":self.results,
            "expected_genuine_argument_proofs":EXPECTED_ARGUMENT_PROOFS,
            "expected_genuine_join_proofs":EXPECTED_JOIN_PROOFS,
            "expected_genuine_proofs":EXPECTED_PROOFS,
            "argument_instance_scope":"one representative from each of the five argument families",
            "selected_argument_instances":selected.iter().map(|d| d.file.as_str()).collect::<Vec<_>>(),
            "covered_argument_instances":selected.iter().filter(|d| self.checked_arguments.contains(&d.file))
                .map(|d| d.file.as_str()).collect::<Vec<_>>(),
            "missing_argument_instances":missing_arguments,
            "covered_argument_kinds":covered_families,"missing_argument_kinds":missing_families,
            "unselected_argument_instances":self.argument_descriptors.iter().filter(|d| !selected_argument(d.kind))
                .map(|d| d.file.as_str()).collect::<Vec<_>>(),
            "observed_skipped_argument_instances":skipped,
            "covered_join_instances":self.descriptors.iter().filter(|d| self.checked_joins.contains(&d.file))
                .map(|d| d.file.as_str()).collect::<Vec<_>>(),
            "covered_join_kinds":self.descriptors.iter().filter(|d| self.checked_joins.contains(&d.file))
                .map(|d| format!("{:?}", d.kind)).collect::<Vec<_>>(),
            "missing_join_kinds":self.descriptors.iter().filter(|d| !self.checked_joins.contains(&d.file))
                .map(|d| format!("{:?}", d.kind)).collect::<Vec<_>>(),
            "missing_join_instances":missing_joins,
            "preconditions":{"numerically_changed_execution_words":self.changed_checkpoint_words,
                "nonzero_actual_first_moment_words":self.nonzero_moment_words,
                "unequal_same_shape_gradient_roles":[self.pair.0,self.pair.1],
                "initial_and_updated_raw_master_roots_distinct":true,
                "zero_private_recipe_state_violates_positive_lr_bounds":true},
            "fresh_counterfactual_commitments":4+self.foreign_commitments.len(),
            "original_commitment_openings_consumed":0,
            "new_proofs_generated":false,"giant_proof_clones":false,
            "proof_generation_scope":"controls reuse supplied genuine packets; the enclosing harness generates them",
            "whole_modified_complete_chain_tested":false,
            "second_update_reset_moments_forged_proof_generated":false,
            "full_security_guarantee_established":false})
    }
    pub(super) fn finish(&self) -> Result<Value, String> {
        require(
            self.summary()["complete"] == json!(true),
            "mandatory genuine substitutions incomplete",
        )?;
        for root in [
            &self.wrong_gradient,
            &self.wrong_checkpoint,
            &self.zero_moments,
            &self.zero_recipe_state,
        ] {
            require(
                root.openings_used() == 0,
                "negative controls opened a counterfactual state",
            )?;
        }
        require(
            self.foreign_commitments
                .iter()
                .all(|state| state.openings_used() == 0),
            "negative controls opened a foreign commitment",
        )?;
        Ok(self.summary())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn representatives_cover_every_argument_family_without_claiming_every_instance() {
        let selected = [
            chain::ArgumentKind::Forward(0),
            chain::ArgumentKind::Conversion { step: 0, index: 0 },
            chain::ArgumentKind::BackwardPart { step: 0, index: 0 },
            chain::ArgumentKind::OptimizerState,
            chain::ArgumentKind::OptimizerBatch(0),
        ];
        assert_eq!(selected.len(), EXPECTED_ARGUMENT_PROOFS);
        assert!(selected.iter().copied().all(selected_argument));
        assert_eq!(
            selected
                .iter()
                .copied()
                .map(argument_family)
                .collect::<HashSet<_>>()
                .len(),
            5
        );
        for kind in [
            chain::ArgumentKind::Forward(1),
            chain::ArgumentKind::Conversion { step: 1, index: 0 },
            chain::ArgumentKind::Conversion { step: 0, index: 1 },
            chain::ArgumentKind::BackwardPart { step: 1, index: 0 },
            chain::ArgumentKind::BackwardPart { step: 0, index: 1 },
            chain::ArgumentKind::OptimizerBatch(1),
        ] {
            assert!(!selected_argument(kind), "unselected instance {kind:?}");
        }
    }
    #[test]
    fn configured_controls_include_all_twelve_joins_and_distinct_case_names() {
        let joins = [
            chain::JoinKind::BackwardInput(0),
            chain::JoinKind::BackwardInput(1),
            chain::JoinKind::BackwardParts(0),
            chain::JoinKind::BackwardParts(1),
            chain::JoinKind::BackwardOutputs(0),
            chain::JoinKind::BackwardOutputs(1),
            chain::JoinKind::GradientProjection(0),
            chain::JoinKind::GradientProjection(1),
            chain::JoinKind::ExecutionProjection(0),
            chain::JoinKind::ExecutionProjection(1),
            chain::JoinKind::OptimizerInput,
            chain::JoinKind::OptimizerOutput,
        ];
        assert_eq!(joins.len(), EXPECTED_JOIN_PROOFS);
        let additional = joins
            .iter()
            .copied()
            .filter_map(foreign_join_case)
            .collect::<HashSet<_>>();
        assert_eq!(additional.len(), 8);
        assert!(additional.iter().all(|name| CASES[14..].contains(name)));
        assert_eq!(CASES.iter().copied().collect::<HashSet<_>>().len(), 22);
        assert_eq!(EXPECTED_PROOFS, 17);
        assert_eq!(CASES.len(), 7 + 7 + additional.len());
    }
    #[test]
    fn gradient_counterfactual_changes_a_finite_raw_word_without_overflowing_exponent() {
        for raw in [0u32, 0x80000000, 0x7f7fffff, 0xff7fffff, 0x3f800000] {
            let changed = flip_low_raw_bit(&[B::from(raw)]).unwrap();
            assert_eq!(changed[0], B::from(raw ^ 1));
            assert_eq!((raw ^ 1) & 0x7f800000, raw & 0x7f800000);
        }
        assert!(flip_low_raw_bit(&[B::from(0x7f800000u32)]).is_err());
    }
    #[test]
    fn role_swap_requires_unequal_actual_values_and_equal_logical_shapes() {
        let mut values = vec![B::zero(); numeric::PARAMETERS];
        assert!(gradient_pair(&values).is_err());
        values[16] = B::one();
        let pair = gradient_pair(&values).unwrap();
        assert_eq!(
            numeric::TENSOR_LENGTHS[pair.0],
            numeric::TENSOR_LENGTHS[pair.1]
        );
        assert_eq!(pair, (0, 1));
    }
}
