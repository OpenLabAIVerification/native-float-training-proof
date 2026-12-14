//! Honest-client lifecycle for hidden AdamW recipes. The normal constructor
//! samples one secret OS nonce for the entire run/recipe, then reuses that same
//! commitment across every chunk and both updates. Entropy failure aborts.
//!
//! A verifier can check SHA consistency, not whether the prover sampled its
//! nonce unpredictably. This API makes the ordinary producer fail closed; it
//! cannot establish a global cross-process randomness/reuse guarantee.
use crate::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer::{NativeOptimizerCircuit, UpdatedProxyKind, compile_native_optimizer},
    private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment},
};
use zkml_reduction::adamw_ssa_handoff::ApprovedAdamw;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Entropy,
    Policy,
    Compilation,
    Commitment,
}
/// Secret nonce and settings deliberately have no Clone, Debug or serialization
/// implementation, and no nonce accessor. Public policy is exposed separately.
///
/// ```compile_fail
/// use zkml_proto::adamw_committed_recipe::CommittedRecipe;
/// fn inspect(secret: &CommittedRecipe) { println!("{secret:?}"); }
/// ```
/// ```compile_fail
/// use zkml_proto::adamw_committed_recipe::CommittedRecipe;
/// fn export(secret: &CommittedRecipe) { let _ = secret.nonce; }
/// ```
/// ```compile_fail
/// use zkml_proto::adamw_committed_recipe::CommittedRecipe;
/// let _ = CommittedRecipe::deterministic_for_test;
/// ```
pub struct CommittedRecipe {
    recipe: Recipe,
    nonce: [u8; 32],
    run: [u8; 32],
    profile: [u8; 32],
    digest: [u8; 32],
    lr_policy: LearningRatePolicy,
}
impl CommittedRecipe {
    /// The learning-rate bounds are explicit approved public policy. There is
    /// deliberately no implicit production interval or GPU-profile default.
    pub fn fresh(
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: LearningRatePolicy,
    ) -> Result<Self, Error> {
        Self::with_entropy(recipe, run, profile, lr_policy, |bytes| {
            getrandom::getrandom(bytes).map_err(|_| ())
        })
    }
    fn with_entropy(
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: LearningRatePolicy,
        fill: impl FnOnce(&mut [u8]) -> Result<(), ()>,
    ) -> Result<Self, Error> {
        // Fast honest-client rejection complements, never replaces, the same
        // interval checks in the canonical private arithmetic program.
        if recipe
            .learning_rates
            .iter()
            .zip(lr_policy.bounds())
            .any(|(&raw, [min, max])| raw < min || raw > max)
        {
            return Err(Error::Policy);
        }
        let mut nonce = [0; 32];
        // Never fall back to a fixed nonce, pseudorandom seed or partial buffer.
        if fill(&mut nonce).is_err() {
            nonce.fill(0);
            return Err(Error::Entropy);
        }
        let digest = recipe_commitment(&recipe, nonce, run, profile);
        Ok(Self {
            recipe,
            nonce,
            run,
            profile,
            digest,
            lr_policy,
        })
    }
    /// Explicit deterministic/injected controls exist only in unit-test builds.
    #[cfg(test)]
    pub(crate) fn fresh_with_entropy_for_test(
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: LearningRatePolicy,
        fill: impl FnOnce(&mut [u8]) -> Result<(), ()>,
    ) -> Result<Self, Error> {
        Self::with_entropy(recipe, run, profile, lr_policy, fill)
    }
    #[cfg(test)]
    pub(crate) fn deterministic_for_test(
        recipe: Recipe,
        nonce: [u8; 32],
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: LearningRatePolicy,
    ) -> Result<Self, Error> {
        Self::with_entropy(recipe, run, profile, lr_policy, |bytes| {
            bytes.copy_from_slice(&nonce);
            Ok(())
        })
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn run(&self) -> [u8; 32] {
        self.run
    }
    pub fn profile(&self) -> [u8; 32] {
        self.profile
    }
    pub fn learning_rate_policy(&self) -> LearningRatePolicy {
        self.lr_policy
    }
    pub fn prepare(
        &self,
        parameter: &str,
        input: &AdamwInput,
        sources: &[Vec<u64>; 2],
        chunk: LogicalTensorChunk,
        kind: UpdatedProxyKind,
    ) -> Result<PreparedOptimizer, Error> {
        let policy = ApprovedAdamw::new(
            parameter,
            input.weights.len(),
            chunk,
            kind,
            self.run,
            self.profile,
            self.digest,
            self.lr_policy,
        )
        .map_err(|_| Error::Policy)?;
        let compiled = compile_native_optimizer(
            input,
            sources,
            &self.recipe,
            self.nonce,
            self.run,
            self.profile,
            self.digest,
            chunk,
            kind,
            &self.lr_policy,
        )
        .map_err(|_| Error::Compilation)?;
        compiled
            .compiled
            .circuit
            .check()
            .map_err(|_| Error::Compilation)?;
        Ok(PreparedOptimizer { compiled, policy })
    }
}
/// Only CommittedRecipe can prepare the normal prover input. Fields and raw
/// witness are private; callers cannot supply an unrelated circuit or context.
///
/// ```compile_fail
/// use zkml_proto::adamw_committed_recipe::PreparedOptimizer;
/// fn inspect(prepared: &PreparedOptimizer) { println!("{prepared:?}"); }
/// ```
/// ```compile_fail
/// use zkml_proto::adamw_committed_recipe::PreparedOptimizer;
/// fn export(prepared: &PreparedOptimizer) { let _ = &prepared.compiled; }
/// ```
/// ```compile_fail
/// use zkml_proto::adamw_native_private_pcs::FreshCommitment;
/// use zkml_reduction::adamw_ssa::native_optimizer::NativeOptimizerCircuit;
/// fn bypass(raw: NativeOptimizerCircuit, roots:Vec<FreshCommitment>) {
///     let _ = zkml_proto::adamw_ssa_handoff::prove(raw,roots);
/// }
/// ```
pub struct PreparedOptimizer {
    compiled: NativeOptimizerCircuit,
    policy: ApprovedAdamw,
}
impl PreparedOptimizer {
    pub fn policy(&self) -> &ApprovedAdamw {
        &self.policy
    }
    pub fn commit_boundaries(&self) -> Result<Vec<FreshCommitment>, Error> {
        self.compiled
            .groups
            .iter()
            .map(|g| {
                let values: Vec<_> = g
                    .wires
                    .iter()
                    .map(|&wire| self.compiled.compiled.circuit.witness[wire])
                    .collect();
                FreshCommitment::commit(&values).map_err(|_| Error::Commitment)
            })
            .collect()
    }
    pub(crate) fn into_parts(self) -> (NativeOptimizerCircuit, ApprovedAdamw) {
        (self.compiled, self.policy)
    }
    #[cfg(test)]
    pub(crate) fn compiled_for_test(&self) -> &NativeOptimizerCircuit {
        &self.compiled
    }
}
/// DEVELOPMENT FIXTURE ONLY: broad positive band for provisional CPU tests.
/// This is not an agreed GPU-run policy and is unavailable to production callers.
#[cfg(test)]
pub(crate) fn development_learning_rate_policy_for_test() -> LearningRatePolicy {
    LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap()
}
#[cfg(test)]
mod tests {
    use super::*;
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0x3f000000,
            beta2: 0x3f000000,
            epsilon: 0x3a800000,
            weight_decay: 0,
            learning_rates: [0x3a800000; 2],
        }
    }
    #[test]
    fn entropy_failure_is_fatal_even_after_partial_fill() {
        let r = CommittedRecipe::with_entropy(
            recipe(),
            [2; 32],
            [3; 32],
            development_learning_rate_policy_for_test(),
            |bytes| {
                bytes[..7].fill(9);
                Err(())
            },
        );
        assert!(matches!(r, Err(Error::Entropy)));
    }
    #[test]
    fn one_secret_handle_binds_scope_and_reuses_digest_across_chunks() {
        let mut calls = 0;
        let r = CommittedRecipe::with_entropy(
            recipe(),
            [2; 32],
            [3; 32],
            development_learning_rate_policy_for_test(),
            |bytes| {
                calls += 1;
                bytes.fill(7);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        let input = AdamwInput {
            weights: vec![0x2b000000],
            gradients: [vec![0], vec![0]],
        };
        let a = r
            .prepare(
                "wq",
                &input,
                &[vec![0], vec![0]],
                LogicalTensorChunk {
                    logical_tensor_len: 16,
                    global_offset: 0,
                },
                UpdatedProxyKind::RepoFp8,
            )
            .unwrap();
        let b = r
            .prepare(
                "wq",
                &input,
                &[vec![0], vec![0]],
                LogicalTensorChunk {
                    logical_tensor_len: 16,
                    global_offset: 1,
                },
                UpdatedProxyKind::RepoFp8,
            )
            .unwrap();
        assert_eq!(a.compiled.compiled.recipe_commitment, r.digest());
        assert_eq!(b.compiled.compiled.recipe_commitment, r.digest());
        assert_ne!(a.policy.context().unwrap(), b.policy.context().unwrap());
        assert_eq!(r.run(), [2; 32]);
        assert_eq!(r.profile(), [3; 32]);
    }
    #[test]
    fn ineligible_learning_rate_is_rejected_before_entropy() {
        let policy = development_learning_rate_policy_for_test();
        let bounds = policy.bounds();
        for step in 0..2 {
            for raw in [
                0,
                1,
                bounds[step][0] - 1,
                bounds[step][1] + 1,
                0x8000_0000,
                0x7f80_0000,
            ] {
                let mut r = recipe();
                r.learning_rates[step] = raw;
                let mut entropy_calls = 0;
                let result = CommittedRecipe::with_entropy(r, [2; 32], [3; 32], policy, |_| {
                    entropy_calls += 1;
                    Ok(())
                });
                assert!(matches!(result, Err(Error::Policy)));
                assert_eq!(
                    entropy_calls, 0,
                    "ineligible recipe consumed randomness or reached witness preparation"
                );
            }
        }
    }
    #[test]
    fn fresh_os_handles_create_distinct_commitments() {
        let a = CommittedRecipe::fresh(
            recipe(),
            [2; 32],
            [3; 32],
            development_learning_rate_policy_for_test(),
        )
        .unwrap();
        let b = CommittedRecipe::fresh(
            recipe(),
            [2; 32],
            [3; 32],
            development_learning_rate_policy_for_test(),
        )
        .unwrap();
        assert_ne!(a.digest(), b.digest());
    }
}
