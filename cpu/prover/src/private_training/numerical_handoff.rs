//! Producer for a selected-coordinate private numerical training/AdamW chain.
//!
//! The caller retains the actual boundary allocations and opening counters.
//! Component proofs move into the completed packet; they are never cloned.
//! This is a one-coordinate handoff, not optimizer coverage for all116 masters.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::numerical_handoff as shared;

pub struct Components {
    pub first_step: zkml_reduction::private_training::numeric_step::Proof,
    pub second_step: zkml_reduction::private_training::numeric_step::Proof,
    pub first_gradient: zkml_reduction::private_training::numerical_gradient::Proof,
    pub second_gradient: zkml_reduction::private_training::numerical_gradient::Proof,
    pub optimizer: zkml_reduction::private_training::raw_optimizer::Proof,
}
pub struct LiveProof {
    pub statement: shared::Statement,
    pub proof: shared::Proof,
    pub verified: shared::VerifiedLink,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Root,
    Circuit,
    Replacement,
    Verification,
}
/// Prove the selected tensor's actual sparse replacement. The four states are
/// borrowed in replacement_targets order: before tensor, after tensor, initial
/// optimizer execution proxy, first-update optimizer execution proxy.
pub fn prove_replacement(
    statement: &shared::Statement,
    before: &[B],
    after: &[B],
    states: &[&FreshCommitment],
) -> Result<argument::LiveProof, Error> {
    let expected = shared::replacement_targets(statement).map_err(|_| Error::Statement)?;
    if states.len() != expected.len()
        || expected.iter().zip(states).any(|(root, state)| {
            !zkml_reduction::adamw_ssa_gkr::same_root(root, &state.public_root())
        })
    {
        return Err(Error::Root);
    }
    let (circuit, groups) =
        shared::replacement_circuit(statement, before, after).map_err(|_| Error::Circuit)?;
    circuit.check().map_err(|_| Error::Circuit)?;
    argument::prove(
        &circuit,
        &groups,
        states,
        &shared::context(statement).map_err(|_| Error::Statement)?,
    )
    .map_err(|_| Error::Replacement)
}
/// Consume already proved components without copying their proof messages.
/// Full shared verification includes numerical provenance, checkpoint joins,
/// canonical optimizer rules, and the global native commitment lifetime policy.
pub fn assemble(
    expected: &shared::Scope,
    statement: shared::Statement,
    components: Components,
    replacement: zkml_reduction::private_training::argument::Proof,
) -> Result<LiveProof, Error> {
    let proof = shared::Proof {
        first_step: components.first_step,
        second_step: components.second_step,
        first_gradient: components.first_gradient,
        second_gradient: components.second_gradient,
        optimizer: components.optimizer,
        replacement,
    };
    let verified =
        shared::verify_against(expected, &statement, &proof).map_err(|_| Error::Verification)?;
    Ok(LiveProof {
        statement,
        proof,
        verified,
    })
}
pub fn prove(
    expected: &shared::Scope,
    statement: shared::Statement,
    components: Components,
    before: &[B],
    after: &[B],
    states: &[&FreshCommitment],
) -> Result<LiveProof, Error> {
    if shared::scope_to_bytes(expected) != shared::scope_to_bytes(&statement.scope) {
        return Err(Error::Statement);
    }
    let replacement = prove_replacement(&statement, before, after, states)?;
    assemble(expected, statement, components, replacement.proof)
}

#[cfg(test)]
mod tests {
    //! The ignored proof fixture is explicitly declassified development data.
    //! A host-only fixture test is not evidence of an accepted cryptographic chain.
    use super::*;
    use crate::goldilocks::Goldilocks2 as E;
    use crate::private_training::{
        checkpoint::{self, ExecutionCheckpoint},
        fp32_backward, numeric_step, numerical_gradient, raw_optimizer, step_tests,
    };
    use ark_ff::{One, PrimeField, Zero};
    use sha2::{Digest, Sha256};
    use std::{
        path::{Path, PathBuf},
        time::Instant,
    };
    use zkml_reduction::adamw_ssa::{
        AdamwInput,
        learning_rate_policy::LearningRatePolicy,
        native_optimizer_raw::{self as optimizer, UpdatedProxyKind},
        private_recipe::{LogicalTensorChunk, Recipe, execute_private_recipe_chunk},
        private_updated_shadow::updated_gain_proxy,
    };
    use zkml_reduction::private_training::{
        argument as shared_argument, numeric_step as shared_step,
        numerical_gradient as shared_gradient, raw_optimizer as shared_optimizer,
        step as base_step, step_circuit as step, token_binding_circuit::LabelRule,
    };

    const SELECTED: usize = 10;
    const COORDINATE: usize = 0;
    const RUN: [u8; 32] = [0x71; 32];
    struct Fixture {
        profile: step::Profile,
        first: step::Trace,
        second: step::Trace,
        first_checkpoint: ExecutionCheckpoint,
        second_checkpoint: ExecutionCheckpoint,
        input: AdamwInput,
        recipe: Recipe,
        policy: LearningRatePolicy,
        outputs: Vec<u32>,
    }
    fn selected_gradient(
        profile: &step::Profile,
        trace: &step::Trace,
        checkpoint: &ExecutionCheckpoint,
    ) -> u32 {
        let sources = fp32_backward::collect(profile, trace, checkpoint).unwrap();
        let recipe = zkml_reduction::private_training::fp32_backward::build(profile).unwrap();
        recipe.gradient_words(&sources.fp32_inputs).unwrap()[SELECTED][COORDINATE]
    }
    fn fixture() -> Fixture {
        let (profile, captured) =
            step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let first_checkpoint = ExecutionCheckpoint {
            weights: captured.weights.clone(),
        };
        let ids = captured
            .tokens
            .iter()
            .map(|x| x.into_bigint().0[0] as usize)
            .collect::<Vec<_>>();
        let first = checkpoint::execute(&profile, &first_checkpoint, &ids).unwrap();
        step::compile(&profile, &first)
            .unwrap()
            .circuit
            .check()
            .unwrap();
        let g1 = selected_gradient(&profile, &first, &first_checkpoint);
        let recipe = Recipe {
            beta1: 0.5f32.to_bits(),
            beta2: 0.75f32.to_bits(),
            epsilon: 2f32.powi(-40).to_bits(),
            weight_decay: 0,
            learning_rates: [1f32.to_bits(); 2],
        };
        // An explicit development policy permitting this fixture's private rates.
        // This is neither a recommended training schedule nor a production default.
        let policy = LearningRatePolicy::new([[0.25f32.to_bits(), 1f32.to_bits()]; 2]).unwrap();
        let mut input = AdamwInput {
            weights: vec![1f32.to_bits()],
            gradients: [vec![g1], vec![0]],
        };
        let first_update =
            execute_private_recipe_chunk(&input, &recipe, LogicalTensorChunk::full(4)).unwrap();
        let mut second_checkpoint = ExecutionCheckpoint {
            weights: first_checkpoint.weights.clone(),
        };
        second_checkpoint.weights[SELECTED][COORDINATE] =
            B::from(updated_gain_proxy(first_update[0]).unwrap());
        let second = checkpoint::execute(&profile, &second_checkpoint, &ids).unwrap();
        step::compile(&profile, &second)
            .unwrap()
            .circuit
            .check()
            .unwrap();
        input.gradients[1][0] = selected_gradient(&profile, &second, &second_checkpoint);
        let outputs =
            execute_private_recipe_chunk(&input, &recipe, LogicalTensorChunk::full(4)).unwrap();
        assert_eq!(
            outputs[0], first_update[0],
            "first update cannot depend on the second gradient"
        );
        Fixture {
            profile,
            first,
            second,
            first_checkpoint,
            second_checkpoint,
            input,
            recipe,
            policy,
            outputs,
        }
    }
    #[test]
    fn actual_checkpoint_fixture_changes_head_gain_and_recomputes_the_second_step() {
        let f = fixture();
        assert_eq!(
            f.outputs[0], 0,
            "expected a real zero-valued first master update; do not silently change the fixture"
        );
        assert_eq!(f.first_checkpoint.weights[SELECTED][COORDINATE], B::one());
        assert!(f.second_checkpoint.weights[SELECTED][COORDINATE].is_zero());
        assert_ne!(f.first.norms[2][2], f.second.norms[2][2]);
        assert_ne!(f.first.logits, f.second.logits);
        assert_ne!(f.first.probabilities, f.second.probabilities);
        assert_eq!(f.second.norms[2][5], f.second_checkpoint.weights[SELECTED]);
        let changes = f
            .first_checkpoint
            .weights
            .iter()
            .zip(&f.second_checkpoint.weights)
            .flat_map(|(a, b)| a.iter().zip(b))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(changes, 1);
        assert_eq!(
            f.input.gradients[0][0],
            selected_gradient(&f.profile, &f.first, &f.first_checkpoint)
        );
        assert_eq!(
            f.input.gradients[1][0],
            selected_gradient(&f.profile, &f.second, &f.second_checkpoint)
        );
        assert!(
            f32::from_bits(f.input.gradients[0][0]) > 0.039
                && f32::from_bits(f.input.gradients[0][0]) < 0.040
        );
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|x| format!("{x:02x}")).collect()
    }
    fn save_small(out: &Path, name: &str, bytes: &[u8]) -> serde_json::Value {
        std::fs::write(out.join(name), bytes).unwrap();
        serde_json::json!({"file":name,"bytes":bytes.len(),"sha256":hex(&Sha256::digest(bytes))})
    }
    fn save_argument(out: &Path, name: &str, proof: &shared_argument::Proof) -> serde_json::Value {
        // Exactly one component-sized temporary encoding. Never encode the full
        // multi-gigabyte chain tuple or clone a live proof for replay/tampering.
        let bytes = shared_argument::proof_to_bytes(proof);
        save_small(out, name, &bytes)
    }
    fn save_gradient(
        out: &Path,
        prefix: &str,
        st: &shared_gradient::Statement,
        p: &shared_gradient::Proof,
    ) -> Vec<serde_json::Value> {
        let mut records = vec![save_small(
            out,
            &format!("{prefix}.statement"),
            &shared_gradient::statement_to_bytes(st),
        )];
        // Serialize only this numerical-gradient component, never the aggregate
        // chain. Its conversion Vec is canonical and checked independently.
        let bytes = shared_gradient::proof_to_bytes(p);
        records.push(save_small(out, &format!("{prefix}.proof"), &bytes));
        records
    }
    fn base_values(trace: &step::Trace) -> Vec<Vec<B>> {
        let mut values = vec![trace.tokens.clone()];
        values.extend(trace.weights.clone());
        values.extend(trace.gradients.clone());
        values.push(vec![trace.scalar_loss]);
        values
    }
    fn assert_rejection(
        st: &shared::Statement,
        p: &shared::Proof,
        label: &str,
        rejected: &mut Vec<String>,
    ) {
        assert!(
            shared::verify(st, p).is_err(),
            "altered chain accepted: {label}"
        );
        rejected.push(label.into());
    }
    #[test]
    #[ignore = "genuine complete selected-coordinate private numerical chain; run serially with explicit evidence folder"]
    fn actual_two_step_checkpoint_to_raw_adamw_saved_chain() {
        let out = PathBuf::from(
            std::env::var_os("NUMERICAL_HANDOFF_OUT").expect("explicit fresh evidence directory"),
        );
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::create_dir(&out).expect("never overwrite historical proof evidence");
        let f = fixture();
        assert_eq!(
            f.outputs[0], 0,
            "fixture must actually change the next checkpoint"
        );
        let profile_id = shared::numerical_profile_id(&f.profile).unwrap();
        let recipe =
            raw_optimizer::CommittedRecipe::fresh(f.recipe.clone(), RUN, profile_id, f.policy)
                .unwrap();
        let initial_raw = FreshCommitment::commit(&[B::from(f.input.weights[0])]).unwrap();
        let scope = shared::Scope {
            run: RUN,
            profile: profile_id,
            recipe_commitment: recipe.digest(),
            lr_policy: f.policy,
            selected_role: SELECTED,
            coordinate: COORDINATE,
            expected_initial_raw: initial_raw.public_root(),
            context: b"declassified-ordinary-head-gain0-real-checkpoint-handoff-v1".to_vec(),
        };
        let mut artifacts = vec![save_small(
            &out,
            "approved.scope",
            &shared::scope_to_bytes(&scope),
        )];
        let whole_start = Instant::now();
        let mut timings = serde_json::Map::new();

        let first_roots = numeric_step::commit(&f.profile, &f.first).unwrap();
        let first_st = first_roots
            .statement(
                f.profile.clone(),
                &shared::stage_context(&scope, 0).unwrap(),
            )
            .unwrap();
        let start = Instant::now();
        let first_proof = {
            let live = numeric_step::prove(&first_st, &f.first, &first_roots).unwrap();
            live.proof
        };
        timings.insert(
            "first_forward_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        artifacts.push(save_small(
            &out,
            "first-step.statement",
            &shared_step::statement_to_bytes(&first_st),
        ));
        artifacts.push(save_small(
            &out,
            "first-step.proof",
            &shared_step::proof_to_bytes(&first_proof),
        ));

        let start = Instant::now();
        let first_gradient = numerical_gradient::prove(
            &f.profile,
            SELECTED,
            COORDINATE,
            &shared::gradient_context(&scope, &first_st, 0).unwrap(),
            &f.first,
            &f.first_checkpoint,
            &first_roots.anchors,
        )
        .unwrap();
        timings.insert(
            "first_ieee_gradient_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        assert_eq!(first_gradient.gradient_bits, f.input.gradients[0][0]);
        artifacts.extend(save_gradient(
            &out,
            "first-gradient",
            &first_gradient.statement,
            &first_gradient.proof,
        ));

        // All ten unselected parameter tensors reuse their original allocations.
        // Tokens, old-field-gradient roots, scalar loss and changed tensor have
        // independently fresh states for the actual second execution witness.
        let second_values = base_values(&f.second);
        let own_second = (0..24)
            .map(|index| {
                if (1..12).contains(&index) && index != 1 + SELECTED {
                    None
                } else {
                    Some(FreshCommitment::commit(&second_values[index]).unwrap())
                }
            })
            .collect::<Vec<_>>();
        let compiled = step::compile(&f.profile, &f.second).unwrap();
        let second_anchor =
            FreshCommitment::commit(&shared_step::anchor_values(&f.profile, &compiled).unwrap())
                .unwrap();
        drop(compiled);
        let second_states = (0..24)
            .map(|index| {
                own_second[index]
                    .as_ref()
                    .unwrap_or(&first_roots.base.states[index])
            })
            .collect::<Vec<_>>();
        let second_st = shared_step::Statement {
            base: base_step::Statement {
                profile: f.profile.clone(),
                context: shared::stage_context(&scope, 1).unwrap(),
                roots: second_states
                    .iter()
                    .map(|state| state.public_root())
                    .collect(),
            },
            anchors: second_anchor.public_root(),
            recipe_sha256: first_st.recipe_sha256,
        };
        let mut second_refs = second_states.clone();
        second_refs.push(&second_anchor);
        let start = Instant::now();
        let second_proof = {
            let live =
                numeric_step::prove_with_states(&second_st, &f.second, &second_refs).unwrap();
            live.proof
        };
        timings.insert(
            "second_forward_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        artifacts.push(save_small(
            &out,
            "second-step.statement",
            &shared_step::statement_to_bytes(&second_st),
        ));
        artifacts.push(save_small(
            &out,
            "second-step.proof",
            &shared_step::proof_to_bytes(&second_proof),
        ));
        let start = Instant::now();
        let second_gradient = numerical_gradient::prove(
            &f.profile,
            SELECTED,
            COORDINATE,
            &shared::gradient_context(&scope, &second_st, 1).unwrap(),
            &f.second,
            &f.second_checkpoint,
            &second_anchor,
        )
        .unwrap();
        timings.insert(
            "second_ieee_gradient_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        assert_eq!(second_gradient.gradient_bits, f.input.gradients[1][0]);
        artifacts.extend(save_gradient(
            &out,
            "second-gradient",
            &second_gradient.statement,
            &second_gradient.proof,
        ));

        let prepared = recipe
            .prepare(
                "norm-head-gain",
                &f.input,
                LogicalTensorChunk {
                    logical_tensor_len: 4,
                    global_offset: 0,
                },
                UpdatedProxyKind::GainF20Rne,
            )
            .unwrap();
        let own_optimizer = (0..shared_optimizer::ENDPOINTS)
            .map(|index| {
                if [
                    optimizer::RAW_W0,
                    optimizer::RAW_GRADIENT1,
                    optimizer::RAW_GRADIENT2,
                ]
                .contains(&index)
                {
                    None
                } else {
                    Some(prepared.commit_boundary(index).unwrap())
                }
            })
            .collect::<Vec<_>>();
        let optimizer_states = (0..shared_optimizer::ENDPOINTS)
            .map(|index| match index {
                optimizer::RAW_W0 => &initial_raw,
                optimizer::RAW_GRADIENT1 => &first_gradient.result,
                optimizer::RAW_GRADIENT2 => &second_gradient.result,
                _ => own_optimizer[index].as_ref().unwrap(),
            })
            .collect::<Vec<_>>();
        let optimizer_st = shared_optimizer::Statement {
            approved: prepared.approved().clone(),
            roots: optimizer_states
                .iter()
                .map(|state| state.public_root())
                .collect(),
        };
        let start = Instant::now();
        let optimizer_proof = {
            let live = raw_optimizer::prove_with_roots(&optimizer_st, &prepared, &optimizer_states)
                .unwrap();
            live.proof
        };
        timings.insert(
            "raw_adamw_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        artifacts.push(save_small(
            &out,
            "optimizer.statement",
            &shared_optimizer::statement_to_bytes(&optimizer_st),
        ));
        artifacts.push(save_small(
            &out,
            "optimizer.proof",
            &shared_optimizer::proof_to_bytes(&optimizer_proof),
        ));

        let expected_scope = scope.clone();
        let statement = shared::Statement {
            scope,
            first_step: first_st,
            second_step: second_st,
            first_gradient: first_gradient.statement.clone(),
            second_gradient: second_gradient.statement.clone(),
            optimizer: optimizer_st,
        };
        statement.validate().unwrap();
        let replacement_states = [
            &first_roots.base.states[1 + SELECTED],
            second_states[1 + SELECTED],
            optimizer_states[optimizer::PROXY_W0],
            optimizer_states[optimizer::PROXY_W1],
        ];
        let start = Instant::now();
        let replacement = {
            let live = prove_replacement(
                &statement,
                &f.first.weights[SELECTED],
                &f.second.weights[SELECTED],
                &replacement_states,
            )
            .unwrap();
            live.proof
        };
        timings.insert(
            "checkpoint_replacement_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        artifacts.push(save_argument(&out, "replacement.proof", &replacement));
        artifacts.push(save_small(
            &out,
            "handoff.statement",
            &shared::statement_to_bytes(&statement),
        ));
        // Drop temporary reference lists before moving the gradient proofs; the
        // actual FreshCommitment owners remain alive below with spent counters.
        drop(optimizer_states);
        let start = Instant::now();
        let mut live = assemble(
            &expected_scope,
            statement,
            Components {
                first_step: first_proof,
                second_step: second_proof,
                first_gradient: first_gradient.proof,
                second_gradient: second_gradient.proof,
                optimizer: optimizer_proof,
            },
            replacement,
        )
        .unwrap();
        timings.insert(
            "complete_shared_verification_seconds".into(),
            start.elapsed().as_secs_f64().into(),
        );
        assert_eq!(live.verified.updated_raw_parameters, 1);
        assert_eq!(live.verified.frozen_execution_parameters, 115);
        let converted = live.proof.first_gradient.conversion.len();
        assert_eq!(converted, shared_gradient::CONVERSION_PARTS);
        assert_eq!(first_roots.anchors.openings_used(), 1 + converted);
        assert_eq!(second_anchor.openings_used(), 1 + converted);
        assert_eq!(first_gradient.raw_inputs.openings_used(), converted + 1);
        assert_eq!(second_gradient.raw_inputs.openings_used(), converted + 1);
        assert_eq!(first_gradient.result.openings_used(), 2);
        assert_eq!(second_gradient.result.openings_used(), 2);
        for role in 0..11 {
            assert_eq!(first_roots.base.states[1 + role].openings_used(), 2);
        }
        assert_eq!(second_states[1 + SELECTED].openings_used(), 2);

        // Persist complete honest acceptance before optional expensive negative
        // replays. The explicit bounded-job mode defers those controls to the
        // independent saved-parts verifier; it never skips proof generation or
        // this first complete verify_against call inside assemble().
        let skip_deep =
            std::env::var("NUMERICAL_HANDOFF_SKIP_DEEP_RECHECKS").is_ok_and(|value| value == "1");
        let total = artifacts
            .iter()
            .filter_map(|x| x["bytes"].as_u64())
            .sum::<u64>();
        let mut report = serde_json::json!({
            "schema":"private-selected-coordinate-numerical-handoff-v1","fixture_values_declassified":true,
            "scope":"ordinaryS4D4F2V4;oneheadgaincoordinate;twoAdamWupdates",
            "trusted_scope_file":"approved.scope","chain_statement_file":"handoff.statement",
            "proof_packet_codecs":{"first-step.proof":"numeric_step","second-step.proof":"numeric_step","first-gradient.proof":"numerical_gradient","second-gradient.proof":"numerical_gradient","optimizer.proof":"raw_optimizer","replacement.proof":"argument"},
            "componentwise_saved_evidence":true,"aggregate_proof_tuple_encoded":false,
            "accepted_complete_shared_verifier":true,"updated_raw_parameters":1,"frozen_execution_parameters":115,
            "first_gradient_raw_bits":f.input.gradients[0][0],"second_gradient_raw_bits":f.input.gradients[1][0],
            "first_updated_master_raw_bits":f.outputs[0],"first_checkpoint_gain_changed_to_zero":true,
            "second_forward_recomputed_from_actual_updated_checkpoint":true,
            "all_parameter_optimizer_coverage":false,"stock_gpu_equivalence":false,
            "privacy_status":"conditional nativePCS/maskedGKR/LogUp/ROMcomposition;externalvalidationpending",
            "final_checkpoint_representation":"sparseexecutiondescriptor;notnewpackedroot",
            "first_anchor_openings":first_roots.anchors.openings_used(),"second_anchor_openings":second_anchor.openings_used(),
            "first_raw_inputs_openings":first_gradient.raw_inputs.openings_used(),"second_raw_inputs_openings":second_gradient.raw_inputs.openings_used(),
            "first_gradient_openings":first_gradient.result.openings_used(),"second_gradient_openings":second_gradient.result.openings_used(),
            "total_saved_bytes":total,"timings":&timings,"wall_seconds":whole_start.elapsed().as_secs_f64(),
            "deep_rechecks_skipped":skip_deep,
            "altered_claim_controls_status":if skip_deep {"deferred-to-independent-handoff-checks"} else {"not-yet-completed"},
            "restored_complete_verification_run":false,
            "independent_replay_command":"private_numerical_verify handoff-checks approved.scope handoff.statement .",
            "rejections":[],"artifacts":&artifacts,
        });
        std::fs::write(
            out.join("RESULT.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();

        // Mutate small statement objects or move/restore packet fields; never
        // clone gigabytes of proof data to make a negative control.
        let mut rejected = Vec::new();
        if !skip_deep {
            let mut wrong = live.statement.clone();
            wrong.scope.expected_initial_raw.commitment.root[0] ^= 1;
            assert_rejection(
                &wrong,
                &live.proof,
                "wrong-approved-initial-master",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.optimizer.roots[optimizer::RAW_GRADIENT1] = wrong.second_gradient.result.clone();
            assert_rejection(
                &wrong,
                &live.proof,
                "wrong-gradient-provenance",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.second_step.base.roots[1].commitment.root[0] ^= 1;
            assert_rejection(
                &wrong,
                &live.proof,
                "changed-frozen-execution-tensor",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.second_step.base.roots[1 + SELECTED] =
                wrong.first_step.base.roots[1 + SELECTED].clone();
            assert_rejection(
                &wrong,
                &live.proof,
                "replayed-initial-selected-tensor",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.scope.coordinate = 1;
            assert_rejection(&wrong, &live.proof, "changed-coordinate", &mut rejected);
            let mut wrong = live.statement.clone();
            wrong.optimizer.roots[optimizer::RAW_W1].commitment.root[0] ^= 1;
            assert_rejection(
                &wrong,
                &live.proof,
                "altered-first-raw-master",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.optimizer.roots[optimizer::RAW_M1].commitment.root[0] ^= 1;
            assert_rejection(
                &wrong,
                &live.proof,
                "altered-carried-first-moment",
                &mut rejected,
            );
            let mut wrong = live.statement.clone();
            wrong.scope.profile[0] ^= 1;
            assert_rejection(
                &wrong,
                &live.proof,
                "changed-numerical-profile",
                &mut rejected,
            );
            let removed = live.proof.first_gradient.conversion.pop().unwrap();
            assert_rejection(
                &live.statement,
                &live.proof,
                "missing-source-conversion-part",
                &mut rejected,
            );
            live.proof.first_gradient.conversion.push(removed);
            live.proof
                .first_gradient
                .backward
                .arithmetic
                .linear
                .masked_values[0] += E::one();
            assert_rejection(
                &live.statement,
                &live.proof,
                "altered-ieee-backward-message",
                &mut rejected,
            );
            live.proof
                .first_gradient
                .backward
                .arithmetic
                .linear
                .masked_values[0] -= E::one();
            let bytes = live.proof.optimizer.bytes.take();
            assert_rejection(
                &live.statement,
                &live.proof,
                "missing-optimizer-byte-proof",
                &mut rejected,
            );
            live.proof.optimizer.bytes = bytes;
            let saved = live.proof.replacement.ports.clone();
            live.proof.replacement.ports = live.proof.first_step.ports.clone();
            assert_rejection(
                &live.statement,
                &live.proof,
                "cross-packet-internal-root-alias",
                &mut rejected,
            );
            live.proof.replacement.ports = saved;
            let start = Instant::now();
            shared::verify_against(&expected_scope, &live.statement, &live.proof).unwrap();
            timings.insert(
                "restored_complete_shared_verification_seconds".into(),
                start.elapsed().as_secs_f64().into(),
            );
        }
        report["rejections"] = serde_json::json!(rejected);
        report["timings"] = serde_json::json!(&timings);
        report["wall_seconds"] = whole_start.elapsed().as_secs_f64().into();
        report["restored_complete_verification_run"] = (!skip_deep).into();
        report["altered_claim_controls_status"] = if skip_deep {
            "deferred-to-independent-handoff-checks".into()
        } else {
            "completed".into()
        };
        std::fs::write(
            out.join("RESULT.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("NUMERICAL_HANDOFF_RESULT {report}");
    }
}
