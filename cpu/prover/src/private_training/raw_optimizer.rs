//! Private raw-FP32-gradient AdamW producer on the shared training backend.
//!
//! Recipe settings and nonce remain private. Caller-owned boundary allocations
//! can be reused directly, so a preceding FP32 backward proof and AdamW consume
//! the SAME gradient roots and lifetime opening counters. These wrappers alone
//! do not prove training provenance or whole-model parameter coverage.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use shared::Statement;
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer_raw::{
        ApprovedOptimizer, NativeOptimizerCircuit, UpdatedProxyKind, compile_native_optimizer,
    },
    private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment},
};
use zkml_reduction::private_training::{arithmetic::Circuit, raw_optimizer as shared};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Entropy,
    Policy,
    Compilation,
    Commitment,
    Statement,
    Arithmetic,
}
/// No Clone, Debug, serialization, or nonce accessor. One fresh handle should
/// cover all chunks of the approved run/recipe, including both AdamW updates.
pub struct CommittedRecipe {
    recipe: Recipe,
    nonce: [u8; 32],
    run: [u8; 32],
    profile: [u8; 32],
    digest: [u8; 32],
    lr_policy: LearningRatePolicy,
}
impl CommittedRecipe {
    pub fn fresh(
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: LearningRatePolicy,
    ) -> Result<Self, Error> {
        if recipe
            .learning_rates
            .iter()
            .zip(lr_policy.bounds())
            .any(|(&raw, [min, max])| raw < min || raw > max)
        {
            return Err(Error::Policy);
        }
        let mut nonce = [0; 32];
        if getrandom::getrandom(&mut nonce).is_err() {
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
        chunk: LogicalTensorChunk,
        kind: UpdatedProxyKind,
    ) -> Result<PreparedOptimizer, Error> {
        let approved = ApprovedOptimizer::new(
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
        let expected = approved.rebuild().map_err(|_| Error::Compilation)?;
        if compiled.compiled.circuit.program != expected.program
            || compiled.approved_groups() != expected.groups
        {
            return Err(Error::Compilation);
        }
        let groups = shared::external_groups(&expected.program, &expected.groups)
            .map_err(|_| Error::Compilation)?;
        Ok(PreparedOptimizer {
            compiled,
            approved,
            groups,
        })
    }
}
/// Private compiled witness; only the honest fresh-recipe handle constructs it.
pub struct PreparedOptimizer {
    compiled: NativeOptimizerCircuit,
    approved: ApprovedOptimizer,
    groups: Vec<(String, Vec<usize>)>,
}
impl PreparedOptimizer {
    pub fn approved(&self) -> &ApprovedOptimizer {
        &self.approved
    }
    /// Commit one endpoint, allowing callers to create only the ten endpoints
    /// not already owned by their preceding gradient producer.
    pub fn commit_boundary(&self, index: usize) -> Result<FreshCommitment, Error> {
        let group = self.groups.get(index).ok_or(Error::Commitment)?;
        let values = group
            .1
            .iter()
            .map(|&w| self.compiled.compiled.circuit.witness[w])
            .collect::<Vec<_>>();
        FreshCommitment::commit(&values).map_err(|_| Error::Commitment)
    }
    pub fn commit_boundaries(&self) -> Result<Roots, Error> {
        Ok(Roots {
            states: (0..shared::ENDPOINTS)
                .map(|i| self.commit_boundary(i))
                .collect::<Result<_, _>>()?,
        })
    }
}
pub struct Roots {
    /// Raw moments, masters, gradients and execution proxies in canonical order.
    pub states: Vec<FreshCommitment>,
}
impl Roots {
    pub fn statement(&self, approved: ApprovedOptimizer) -> Statement {
        Statement {
            approved,
            roots: self
                .states
                .iter()
                .map(FreshCommitment::public_root)
                .collect(),
        }
    }
    pub fn openings_used(&self) -> Vec<usize> {
        self.states
            .iter()
            .map(FreshCommitment::openings_used)
            .collect()
    }
}
/// Borrow the actual allocations, retaining their existing counters. No root
/// reconstruction, cloning, re-padding, export/import, or tensor bridge occurs.
pub fn prove_with_roots(
    statement: &Statement,
    prepared: &PreparedOptimizer,
    states: &[&FreshCommitment],
) -> Result<argument::LiveProof, Error> {
    statement.validate().map_err(|_| Error::Statement)?;
    if statement.approved != prepared.approved || states.len() != shared::ENDPOINTS {
        return Err(Error::Statement);
    }
    let actual = Statement {
        approved: prepared.approved.clone(),
        roots: states.iter().map(|s| s.public_root()).collect(),
    };
    if shared::statement_to_bytes(statement) != shared::statement_to_bytes(&actual) {
        return Err(Error::Statement);
    }
    let template = shared::approved(statement).map_err(|_| Error::Compilation)?;
    if template.program != prepared.compiled.compiled.circuit.program
        || template.groups != prepared.groups
    {
        return Err(Error::Compilation);
    }
    let c = &prepared.compiled.compiled.circuit;
    let circuit = Circuit {
        witness: c.witness.clone(),
        program: c.program.clone(),
    };
    argument::prove(&circuit, &prepared.groups, states, &template.context)
        .map_err(|_| Error::Arithmetic)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
    use ark_ff::One;
    use sha2::{Digest, Sha256};
    use std::{path::PathBuf, time::Instant};
    fn policy() -> LearningRatePolicy {
        LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap()
    }
    fn recipe() -> Recipe {
        Recipe {
            beta1: 0.5f32.to_bits(),
            beta2: 0.75f32.to_bits(),
            epsilon: 2f32.powi(-10).to_bits(),
            weight_decay: 0.01f32.to_bits(),
            learning_rates: [2f32.powi(-10).to_bits(), 2f32.powi(-11).to_bits()],
        }
    }
    fn input() -> AdamwInput {
        AdamwInput {
            weights: vec![1.25f32.to_bits()],
            gradients: [vec![1.0e-8f32.to_bits()], vec![(-2.5e-7f32).to_bits()]],
        }
    }
    fn prepared() -> PreparedOptimizer {
        CommittedRecipe::fresh(recipe(), [0x45; 32], [0x67; 32], policy())
            .unwrap()
            .prepare(
                "embedding",
                &input(),
                LogicalTensorChunk::full(16),
                UpdatedProxyKind::RepoFp8,
            )
            .unwrap()
    }
    #[test]
    fn raw_optimizer_producer_keeps_raw_gradient_words_and_omits_only_internal_range_group() {
        let p = prepared();
        assert_eq!(p.groups.len(), shared::ENDPOINTS);
        assert_eq!(p.groups[5].0, "raw-gradient1");
        assert_eq!(p.groups[6].0, "raw-gradient2");
        for (step, index) in [5, 6].into_iter().enumerate() {
            let word = p.groups[index].1[0];
            assert_eq!(
                p.compiled.compiled.circuit.witness[word],
                B::from(input().gradients[step][0])
            );
            assert_eq!(word, p.compiled.raw_gradients[step][0].raw);
        }
        let template = p.approved.rebuild().unwrap();
        assert_eq!(template.program, p.compiled.compiled.circuit.program);
        assert_eq!(template.groups.last().unwrap().0, "range-bytes");
        assert!(!template.program.byte_queries.is_empty());
        assert!(p.groups.iter().all(|(role, _)| role != "range-bytes"));
    }
    #[test]
    fn raw_optimizer_recipe_nonce_is_fresh_and_policy_is_explicit() {
        let a = CommittedRecipe::fresh(recipe(), [1; 32], [2; 32], policy()).unwrap();
        let b = CommittedRecipe::fresh(recipe(), [1; 32], [2; 32], policy()).unwrap();
        assert_ne!(a.digest(), b.digest());
        assert_eq!(a.run(), [1; 32]);
        assert_eq!(a.profile(), [2; 32]);
        let mut invalid = recipe();
        invalid.learning_rates[0] = 1;
        assert!(matches!(
            CommittedRecipe::fresh(invalid, [1; 32], [2; 32], policy()),
            Err(Error::Policy)
        ));
    }
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }
    #[test]
    #[ignore = "genuine private raw-FP32 AdamW component proof; run alone with explicit CPU budget"]
    fn raw_optimizer_saved_proof_reuses_gradient_allocations_and_rejects_altered_claims() {
        let p = prepared();
        let i = input();
        let gradient1 = FreshCommitment::commit(&[B::from(i.gradients[0][0])]).unwrap();
        let gradient2 = FreshCommitment::commit(&[B::from(i.gradients[1][0])]).unwrap();
        let own = (0..shared::ENDPOINTS)
            .map(|index| {
                if index == 5 || index == 6 {
                    None
                } else {
                    Some(p.commit_boundary(index).unwrap())
                }
            })
            .collect::<Vec<_>>();
        let states = (0..shared::ENDPOINTS)
            .map(|index| match index {
                5 => &gradient1,
                6 => &gradient2,
                _ => own[index].as_ref().unwrap(),
            })
            .collect::<Vec<_>>();
        let st = Statement {
            approved: p.approved.clone(),
            roots: states.iter().map(|s| s.public_root()).collect(),
        };
        let start = Instant::now();
        let live = prove_with_roots(&st, &p, &states).unwrap();
        let prove_seconds = start.elapsed().as_secs_f64();
        assert_eq!(gradient1.openings_used(), 1);
        assert_eq!(gradient2.openings_used(), 1);
        let sb = shared::statement_to_bytes(&st);
        let pb = shared::proof_to_bytes(&live.proof);
        let decoded_st = shared::statement_from_bytes(&sb).unwrap();
        let decoded = shared::proof_from_bytes(&pb).unwrap();
        let start = Instant::now();
        shared::verify(&decoded_st, &decoded).unwrap();
        let verify_seconds = start.elapsed().as_secs_f64();
        assert_eq!(shared::proof_to_bytes(&decoded), pb);
        let artifact = std::env::var_os("PRIVATE_RAW_OPTIMIZER_OUTPUT").map(|path| {
            let path = PathBuf::from(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::create_dir(&path)
                .expect("fresh output directory; do not overwrite historical proofs");
            std::fs::write(path.join("optimizer.statement"), &sb).unwrap();
            std::fs::write(path.join("optimizer.proof"), &pb).unwrap();
            path
        });
        let mut rejected = Vec::new();
        for index in 0..shared::ENDPOINTS {
            let mut wrong = decoded_st.clone();
            wrong.roots[index].commitment.root[0] ^= 0x80;
            assert!(shared::verify(&wrong, &decoded).is_err());
            rejected.push(format!("altered-endpoint-root-{index}"));
        }
        let mut wrong = decoded_st.clone();
        wrong.approved.profile[0] ^= 1;
        assert!(shared::verify(&wrong, &decoded).is_err());
        rejected.push("changed-profile".into());
        let mut wrong = decoded_st.clone();
        wrong.approved.lr_policy =
            LearningRatePolicy::new([[0x3900_0000, 0x3b80_0000]; 2]).unwrap();
        assert!(shared::verify(&wrong, &decoded).is_err());
        rejected.push("changed-learning-rate-policy".into());
        let mut bad = decoded.clone();
        bad.bytes = None;
        assert!(shared::verify(&decoded_st, &bad).is_err());
        rejected.push("missing-private-byte-proof".into());
        let mut bad = decoded.clone();
        bad.byte_queries = None;
        assert!(shared::verify(&decoded_st, &bad).is_err());
        rejected.push("missing-byte-query-root".into());
        let mut bad = decoded.clone();
        bad.arithmetic.linear.masked_values[0] += E::one();
        assert!(shared::verify(&decoded_st, &bad).is_err());
        rejected.push("altered-masked-arithmetic-message".into());
        let mut bad = decoded.clone();
        bad.wire_reads.inverses.commitment.root[0] ^= 1;
        assert!(shared::verify(&decoded_st, &bad).is_err());
        rejected.push("altered-wire-logup".into());
        let mut trailing = pb.clone();
        trailing.push(0);
        assert!(shared::proof_from_bytes(&trailing).is_err());
        rejected.push("trailing-proof-byte".into());
        assert!(shared::proof_from_bytes(&pb[..pb.len() - 1]).is_err());
        rejected.push("truncated-proof".into());
        let report = serde_json::json!({
            "schema":"private-raw-fp32-adamw-component-v1","accepted_from_serialized_proof":true,
            "scope":"one coordinate;twoupdates;rawFP32gradients;momentsinitial+0",
            "fixture_values_declassified":true,"training_provenance_verified":false,"all_parameter_coverage":false,
            "stock_gpu_equivalence_established":false,"complete_zk_security_signoff":false,
            "external_endpoint_roots":shared::ENDPOINTS,"private_byte_lookup_included":decoded.bytes.is_some(),
            "proof_bytes":pb.len(),"proof_sha256":hex(&Sha256::digest(&pb)),
            "statement_sha256":hex(&Sha256::digest(&sb)),"prove_and_internal_verify_seconds":prove_seconds,
            "serialized_verify_seconds":verify_seconds,"rejections":rejected,
            "reused_gradient_openings":[gradient1.openings_used(),gradient2.openings_used()],
            "witness_openings":live.witness.witness.openings_used(),"port_openings":live.ports.openings_used(),
        });
        if let Some(path) = artifact {
            std::fs::write(
                path.join("RESULT.json"),
                serde_json::to_vec_pretty(&report).unwrap(),
            )
            .unwrap();
        }
        eprintln!("{report}");
    }
}
