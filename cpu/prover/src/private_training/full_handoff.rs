//! Streaming producer orchestration for the complete private CPU handoff.
//!
//! Numerical execution/commitments are prepared by the component producers.
//! This layer fixes the complete public metadata before any proof challenge,
//! enforces the canonical stage schedule and saves one accepted packet at a
//! time through caller callbacks. It never accumulates a vector of GB proofs.
use crate::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    argument, full_handoff as shared, global_word_join as join,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Metadata,
    Generation,
    Persistence,
    Verification,
    Projection,
}
pub struct Plan {
    pub arguments: Vec<shared::ArgumentDescriptor>,
    pub joins: Vec<shared::JoinDescriptor>,
}
pub fn plan(expected: &shared::Scope, statement: &shared::Statement) -> Result<Plan, Error> {
    // Construct the global lifetime inventory before asking any producer to
    // begin. No partial plan can silently reserve fewer openings or roots.
    shared::StreamVerifier::new(expected, statement).map_err(|_| Error::Statement)?;
    Ok(Plan {
        arguments: shared::argument_manifest(statement).map_err(|_| Error::Statement)?,
        joins: shared::join_manifest(statement).map_err(|_| Error::Statement)?,
    })
}
/// Prove one of the four full-vector/tensor projections using the SAME owned
/// allocations already used by training, backward and optimizer components.
pub fn prove_projection(
    st: &shared::Statement,
    kind: shared::JoinKind,
    table: &FreshCommitment,
    leaves: &[&FreshCommitment],
) -> Result<join::Proof, Error> {
    if !matches!(
        kind,
        shared::JoinKind::GradientProjection(0 | 1) | shared::JoinKind::ExecutionProjection(0 | 1)
    ) {
        return Err(Error::Projection);
    }
    let desc = shared::join_manifest(st)
        .map_err(|_| Error::Statement)?
        .into_iter()
        .find(|d| d.kind == kind)
        .ok_or(Error::Projection)?;
    super::global_word_join::prove(&desc.plan, &desc.statement, table, leaves)
        .map_err(|_| Error::Projection)
}
/// Metadata callback runs first, permitting approved.scope/handoff.statement
/// and the canonical file manifest to be persisted before expensive work.
/// Each packet is independently verified, inventoried, saved, then dropped.
/// Callers may also use plan()+shared::StreamVerifier directly for resumable
/// stage dispatch; saved proof replay never recreates prover opening counters.
#[allow(clippy::too_many_arguments)]
pub fn produce(
    expected: &shared::Scope,
    statement: &shared::Statement,
    mut save_metadata: impl FnMut(&shared::Scope, &shared::Statement, &Plan) -> Result<(), ()>,
    mut generate_argument: impl FnMut(&shared::ArgumentDescriptor) -> Result<argument::Proof, ()>,
    mut generate_join: impl FnMut(&shared::JoinDescriptor) -> Result<join::Proof, ()>,
    mut save_argument: impl FnMut(&shared::ArgumentDescriptor, &argument::Proof) -> Result<(), ()>,
    mut save_join: impl FnMut(&shared::JoinDescriptor, &join::Proof) -> Result<(), ()>,
) -> Result<shared::Verified, Error> {
    let plan = plan(expected, statement)?;
    save_metadata(expected, statement, &plan).map_err(|_| Error::Metadata)?;
    let mut verifier =
        shared::StreamVerifier::new(expected, statement).map_err(|_| Error::Statement)?;
    for desc in &plan.arguments {
        let proof = generate_argument(desc).map_err(|_| Error::Generation)?;
        verifier
            .verify_argument(desc.kind, &proof)
            .map_err(|_| Error::Verification)?;
        save_argument(desc, &proof).map_err(|_| Error::Persistence)?;
    }
    for desc in &plan.joins {
        let proof = generate_join(desc).map_err(|_| Error::Generation)?;
        verifier
            .verify_join(desc.kind, &proof)
            .map_err(|_| Error::Verification)?;
        save_join(desc, &proof).map_err(|_| Error::Persistence)?;
    }
    verifier.finish().map_err(|_| Error::Verification)
}

#[cfg(test)]
mod tests {
    //! Synthetic public-root metadata only. These are NOT cryptographic proofs.
    use super::*;
    use crate::private_training::{full_checkpoint, step_tests};
    use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
    use zkml_reduction::adamw_ssa::{
        learning_rate_policy::LearningRatePolicy, native_optimizer_full as numeric,
    };
    use zkml_reduction::hash_pcs::LigeroCommitment;
    use zkml_reduction::private_training::{
        fp32_full_layout, full_backward, native_optimizer_full as opt, numeric_step, step,
        token_binding_circuit::LabelRule,
    };
    struct Factory(u64);
    impl Factory {
        fn root(&mut self) -> Root {
            self.0 += 1;
            let mut digest = [0; 32];
            digest[..8].copy_from_slice(&self.0.to_le_bytes());
            Root {
                variables: pcs::MIN_VARIABLES,
                commitment: LigeroCommitment::with_hiding(digest, true),
            }
        }
    }
    fn fixture() -> shared::Statement {
        let mut f = Factory(1000);
        let (base, _) = step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let profile = full_checkpoint::full_gain_profile(&base).unwrap();
        let recipe = numeric_step::recipe_for_profile(&profile).unwrap();
        let recipe_sha256 = recipe.digest().unwrap();
        let layout = fp32_full_layout::plan(&recipe).unwrap();
        let scope = shared::Scope {
            run: [1; 32],
            profile: shared::numerical_profile_id(&profile).unwrap(),
            recipe_commitment: [2; 32],
            lr_policy: LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap(),
            initial_raw: f.root(),
            context: b"synthetic-full-chain-metadata".to_vec(),
        };
        let mut forwards = Vec::new();
        let mut backwards = Vec::new();
        for i in 0..2 {
            let forward = numeric_step::Statement {
                base: step::Statement {
                    profile: profile.clone(),
                    context: shared::stage_context(&scope, i).unwrap(),
                    roots: (0..24).map(|_| f.root()).collect(),
                },
                anchors: f.root(),
                recipe_sha256,
            };
            let backward = full_backward::Statement {
                profile: profile.clone(),
                anchor: forward.anchors.clone(),
                raw_inputs: f.root(),
                table: f.root(),
                local_ports: (0..layout.parts.len()).map(|_| f.root()).collect(),
                gradients: (0..11).map(|_| f.root()).collect(),
                context: shared::backward_context(&scope, &forward, i).unwrap(),
                recipe_sha256,
            };
            forwards.push(forward);
            backwards.push(backward);
        }
        let optimizer = opt::Statement {
            policy: numeric::Policy {
                run: scope.run,
                profile: scope.profile,
                recipe_commitment: scope.recipe_commitment,
                lr_policy: scope.lr_policy,
            },
            state: f.root(),
            inputs: vec![scope.initial_raw.clone(), f.root(), f.root()],
            outputs: (0..9).map(|_| f.root()).collect(),
            batches: (0..16).map(|_| f.root()).collect(),
            input_table: f.root(),
            output_table: f.root(),
        };
        shared::Statement {
            scope,
            first_step: forwards.remove(0),
            second_step: forwards.remove(0),
            first_backward: backwards.remove(0),
            second_backward: backwards.remove(0),
            optimizer,
        }
    }
    #[test]
    fn complete_metadata_plan_covers_both_updates_all_tensors_and_four_projection_joins() {
        let st = fixture();
        let plan = plan(&st.scope, &st).unwrap();
        assert_eq!(plan.joins.len(), 12);
        let local = st.first_backward.local_ports.len();
        assert_eq!(plan.arguments.len(), 2 + 2 * (2 + local) + 17);
        let mut names = std::collections::HashSet::new();
        for name in plan
            .arguments
            .iter()
            .map(|d| &d.file)
            .chain(plan.joins.iter().map(|d| &d.file))
        {
            assert!(names.insert(name));
            assert!(!name.contains('/'));
        }
        for kind in [
            shared::JoinKind::GradientProjection(0),
            shared::JoinKind::GradientProjection(1),
            shared::JoinKind::ExecutionProjection(0),
            shared::JoinKind::ExecutionProjection(1),
        ] {
            let j = plan.joins.iter().find(|j| j.kind == kind).unwrap();
            assert_eq!(j.plan.table_len, 116);
            assert_eq!(j.plan.leaves.len(), 11);
            let mut seen = vec![0; 116];
            for leaf in &j.plan.leaves {
                for c in &leaf.cells {
                    seen[c.table] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == 1));
        }
        assert!(
            shared::StreamVerifier::new(&st.scope, &st)
                .unwrap()
                .finish()
                .is_err()
        );
    }
    #[test]
    fn scope_and_complete_manifest_codecs_reject_changed_approval_and_trailing_data() {
        let st = fixture();
        let bytes = shared::statement_to_bytes(&st);
        let decoded = shared::statement_from_bytes(&bytes).unwrap();
        assert_eq!(shared::statement_to_bytes(&decoded), bytes);
        let scope = shared::scope_to_bytes(&st.scope);
        assert_eq!(
            shared::scope_to_bytes(&shared::scope_from_bytes(&scope).unwrap()),
            scope
        );
        let mut wrong = st.scope.clone();
        wrong.run[0] ^= 1;
        assert!(plan(&wrong, &st).is_err());
        let mut wrong = st.clone();
        wrong.optimizer.inputs[0].commitment.root[0] ^= 1;
        assert!(wrong.validate().is_err());
        let mut wrong = st.clone();
        wrong.second_backward.anchor.commitment.root[0] ^= 1;
        assert!(wrong.validate().is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(shared::statement_from_bytes(&trailing).is_err());
    }

    #[test]
    fn public_export_uses_approved_metadata_and_checks_all_final_roots() {
        use super::super::public_export::ApprovedExport;
        use serde_json::json;
        let st = fixture();
        let exports = ApprovedExport::new(&st.scope, &st, [3; 32]).unwrap();
        let manifest = exports.manifest();
        assert_eq!(manifest["export_mode"], "private");
        for key in [
            "fixture",
            "repeated_token_fixture",
            "recipe",
            "tokens",
            "host_first_updated_raw_words_changed",
            "wall_seconds",
        ] {
            assert!(manifest.get(key).is_none());
        }
        let plan = plan(&st.scope, &st).unwrap();
        let mut reply = json!({"ok":true,"event":"complete",
            "argument_count":plan.arguments.len(),"join_count":plan.joins.len(),
            "training_steps":2,"optimizer_updates":2,"parameter_tensors":11,
            "updated_raw_parameters":116,"parameter_update_events":232,
            "future_diagnostic":{"private":"sentinel"}});
        for (name, index) in [
            ("first_raw_weights", 4),
            ("final_raw_weights", 5),
            ("final_execution_weights", 8),
            ("final_first_moments", 2),
            ("final_second_moments", 3),
        ] {
            let root = &st.optimizer.outputs[index];
            reply[name] = json!({"merkle_root":super::super::public_export::hex(&root.commitment.root),
                "variables":root.variables,"hiding":true,"secret_nonce":"sentinel"});
        }
        let clean = exports.completion(&reply).unwrap();
        assert!(!clean.to_string().contains("sentinel"));
        assert!(clean.get("future_diagnostic").is_none());
        assert_eq!(clean["export_mode"], "private");
        for name in [
            "first_raw_weights",
            "final_raw_weights",
            "final_execution_weights",
            "final_first_moments",
            "final_second_moments",
        ] {
            let saved = reply[name]["merkle_root"].clone();
            reply[name]["merkle_root"] = "ff".repeat(32).into();
            assert!(exports.completion(&reply).is_err());
            reply[name]["merkle_root"] = saved;
        }
        reply["parameter_update_events"] = 231.into();
        assert!(exports.completion(&reply).is_err());
        let mut wrong = st.scope.clone();
        wrong.run[0] ^= 1;
        assert!(ApprovedExport::new(&wrong, &st, [3; 32]).is_err());
    }

    #[test]
    fn canonical_join_digest_and_challenge_prefix_headers_are_distinct() {
        // The generic join plan hash and challenge seed share a literal domain.
        // For this approved CPU profile they still have disjoint FIRST headers:
        // plan hashing starts with table_len; the seed starts with context.len().
        // Keep this actual framing premise checked rather than assuming every
        // outside-circuit SHA use has a different domain label.
        let st = fixture();
        for descriptor in plan(&st.scope, &st).unwrap().joins {
            assert_eq!(descriptor.statement.context.len(), 32);
            assert_ne!(
                descriptor.plan.table_len,
                descriptor.statement.context.len(),
                "plan hash / transcript seed header overlap: {:?}",
                descriptor.kind
            );
        }
    }
}
