//! Existing CPU producer integration: exact tensors from the original training
//! driver, consumed by the new private indexed relation. The original complete
//! training verifier is not replaced by this test and still reveals values.
use crate::adamw_native_training::actual_original_driver::{self as original, Fixture};
use crate::goldilocks::Goldilocks as B;
use crate::private_training::indexed_embedding as producer;
use crate::resident::model::train_sound as training;
use ark_ff::{Field, One, Zero};
use std::time::Instant;
use zkml_reduction::private_training::indexed_embedding as shared;
use zkml_reduction::private_training::token_binding_circuit::{LabelRule, Shape};

struct Source {
    tokens: Vec<u32>,
    labels: Vec<u32>,
    embedding: Vec<B>,
    input: Vec<B>,
    upstream: Vec<B>,
    scatter: Vec<B>,
    probabilities: Vec<B>,
    logit_gradient: Vec<B>,
    tied_gradient: Vec<B>,
    head_weight_gradient: Vec<B>,
}
impl Source {
    fn inputs(&self) -> producer::Inputs<'_> {
        producer::Inputs {
            tokens: &self.tokens,
            labels: &self.labels,
            embedding: &self.embedding,
            input: &self.input,
            upstream: &self.upstream,
            scatter: &self.scatter,
            probabilities: &self.probabilities,
            logit_gradient: &self.logit_gradient,
        }
    }
}
fn shape() -> Shape {
    Shape {
        sequence: 4,
        logical_vocab: 4,
        label_rule: LabelRule::RowAligned,
    }
}
fn original_source(repeated: bool) -> Source {
    let mut fixture = Fixture::initial();
    if repeated {
        fixture.ids = vec![1, 1, 3, 1];
        // This is the same exact integer-index gather used by Fixture::gather;
        // its helper is private to the original driver module.
        fixture.x0 = fixture
            .ids
            .iter()
            .flat_map(|&id| {
                fixture.emb[id * 4..(id + 1) * 4]
                    .iter()
                    .map(|value| value.to_field::<B>())
            })
            .collect();
    }
    let prepared = original::prepare(&fixture);
    let embedding = fixture
        .emb
        .iter()
        .map(|value| value.to_field::<B>())
        .collect();
    let upstream = prepared.bwd[0].grad_x_h.clone();
    let mut scatter = vec![B::zero(); 16];
    for (i, &id) in fixture.ids.iter().enumerate() {
        for k in 0..4 {
            scatter[id * 4 + k] += upstream[i * 4 + k];
        }
    }
    // Independently reconstruct the original producer's rounded softmax from
    // its actual captured logits. A committed probability input is still an
    // external proof obligation; this test does not make private exp claims.
    let (_, exp, denominators) = training::lm_head_wide_exp(&prepared.fwd.logits, 4, 4);
    assert_eq!(denominators, prepared.hb.sum_exp_int);
    let inverse_scale = B::from(1u64 << 20).inverse().unwrap();
    let probabilities = exp
        .iter()
        .enumerate()
        .map(|(ij, &value)| {
            let quotient = crate::stark::requant_ext::round_div_i128(
                value * (1i128 << 20),
                denominators[ij / 4] as i128,
            );
            B::from(quotient as u64) * inverse_scale
        })
        .collect();
    Source {
        tokens: fixture.ids.iter().map(|&id| id as u32).collect(),
        labels: fixture.ids.iter().map(|&id| id as u32).collect(),
        embedding,
        input: fixture.x0.clone(),
        upstream,
        scatter,
        probabilities,
        logit_gradient: prepared.hb.grad_logits_prod.clone(),
        tied_gradient: prepared.gradients[0].clone(),
        head_weight_gradient: prepared.hb.grad_w_unemb.clone(),
    }
}
/// An independent exact host oracle for the four-index fixture. This is useful
/// producer evidence, not cryptographic proof acceptance.
fn source_relations_hold(source: &Source) -> bool {
    if source.tokens.len() != 4 || source.labels != source.tokens {
        return false;
    }
    let mut scatter = vec![B::zero(); 16];
    for (i, &id) in source.tokens.iter().enumerate() {
        if id >= 4 {
            return false;
        }
        for k in 0..4 {
            if source.input[i * 4 + k] != source.embedding[id as usize * 4 + k] {
                return false;
            }
            scatter[id as usize * 4 + k] += source.upstream[i * 4 + k];
        }
        for j in 0..4 {
            let indicator = if source.labels[i] as usize == j {
                B::one()
            } else {
                B::zero()
            };
            if source.logit_gradient[i * 4 + j] != source.probabilities[i * 4 + j] - indicator {
                return false;
            }
        }
    }
    if scatter != source.scatter {
        return false;
    }
    for v in 0..4 {
        for k in 0..4 {
            if source.tied_gradient[v * 4 + k]
                != source.scatter[v * 4 + k] + source.head_weight_gradient[k * 4 + v]
            {
                return false;
            }
        }
    }
    true
}
#[test]
fn indexed_embedding_actual_producer_tensors_match_ordinary_and_repeated_relations() {
    for repeated in [false, true] {
        let mut source = original_source(repeated);
        assert!(source_relations_hold(&source));
        // Altering the declared scatter must not pass as correct accumulation.
        let honest = source.scatter[4];
        source.scatter[4] += B::one();
        assert!(!source_relations_hold(&source));
        source.scatter[4] = honest;
        source.input[0] += B::one();
        assert!(!source_relations_hold(&source));
        source.input[0] -= B::one();
        source.logit_gradient[0] += B::one();
        assert!(!source_relations_hold(&source));
    }
}

#[test]
#[ignore = "bounded native private indexed training fixture; run explicitly"]
fn indexed_embedding_actual_original_cpu_producer_proof() {
    let source = original_source(true);
    assert!(source_relations_hold(&source));
    let inputs = source.inputs();
    let began = Instant::now();
    let roots = producer::commit(&inputs).expect("fresh original native tensor commitments");
    let statement = roots.statement(shape(), 2, b"actual-original-cpu-producer-row-aligned-v1");
    let prove_started = Instant::now();
    let live = producer::prove(&statement, &inputs, &roots).expect("private indexed proof");
    let prove_seconds = prove_started.elapsed().as_secs_f64();
    let verify_started = Instant::now();
    // No plaintext ID, embedding, input, gradient or probability is supplied.
    shared::verify(&statement, &live.proof).expect("root-only private verifier");
    let verify_seconds = verify_started.elapsed().as_secs_f64();
    let statement_bytes = shared::statement_to_bytes(&statement);
    let proof_bytes = shared::proof_to_bytes(&live.proof);
    let decoded_statement =
        shared::statement_from_bytes(&statement_bytes).expect("canonical public statement");
    let decoded_proof =
        shared::proof_from_bytes(&proof_bytes, false).expect("canonical public proof");
    shared::verify(&decoded_statement, &decoded_proof)
        .expect("saved bytes verify without witnesses");
    let mut rejected = 0usize;
    for role in 0..8 {
        let mut altered = statement.clone();
        let root = match role {
            0 => &mut altered.tokens,
            1 => &mut altered.labels,
            2 => &mut altered.embedding,
            3 => &mut altered.input,
            4 => &mut altered.upstream,
            5 => &mut altered.scatter,
            6 => &mut altered.probabilities,
            7 => &mut altered.logit_gradient,
            _ => unreachable!(),
        };
        root.commitment.root[0] ^= 1;
        assert!(
            shared::verify(&altered, &decoded_proof).is_err(),
            "altered source root {role}"
        );
        rejected += 1;
    }
    let mut altered = decoded_proof.clone();
    altered.arithmetic.arithmetic.linear.sumcheck.rounds[0][0] +=
        crate::goldilocks::Goldilocks2::one();
    assert!(shared::verify(&decoded_statement, &altered).is_err());
    rejected += 1;
    let mut altered = decoded_proof.clone();
    altered.consumers.responses[0].mask_root[0] ^= 1;
    assert!(shared::verify(&decoded_statement, &altered).is_err());
    rejected += 1;
    let mut altered = statement.clone();
    altered.context.push(0xff);
    assert!(shared::verify(&altered, &decoded_proof).is_err());
    rejected += 1;
    let report = serde_json::json!({
        "schema": "private-indexed-existing-producer-ssa-gkr-v2",
        "sequence": 4,
        "logical_vocabulary": 4,
        "model_width": 4,
        "repeated_token_case": true,
        "source": "actual_original_driver::Fixture and prepare",
        "label_rule": "row-aligned-original-training-convention",
        "actual_original_forward_and_backward_witness_produced": true,
        "exact_gather_relation": true,
        "exact_repeated_token_scatter_relation": true,
        "exact_cross_entropy_target_subtraction_relation": true,
        "tied_embedding_gradient_matches_existing_adamw_producer": true,
        "private_component_verifier_received_plaintext_ids": false,
        "private_component_proof_accepted": true,
        "canonical_saved_bytes_independently_replayed": true,
        "altered_claim_rejections": rejected,
        "complete_original_training_proof_generated_or_verified": false,
        "private_softmax_correctness_proved": false,
        "shifted_mean_scalar_loss_proved": false,
        "complete_training_zero_knowledge_claimed": false,
        "native_backend_conditional_security_assumptions_unchanged": true,
        "proving_seconds": prove_seconds,
        "verification_seconds": verify_seconds,
        "total_seconds": began.elapsed().as_secs_f64(),
        "statement_bytes": statement_bytes.len(),
        "proof_bytes": proof_bytes.len(),
    });
    if let Some(path) = std::env::var_os("PRIVATE_INDEXED_OUTPUT") {
        let output = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(
            output.join("actual-producer.statement.bin"),
            statement_bytes,
        )
        .unwrap();
        std::fs::write(output.join("actual-producer.proof.bin"), proof_bytes).unwrap();
        std::fs::write(
            output.join("actual-producer.report.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    println!("PRIVATE_INDEXED_ACTUAL_PRODUCER {report}");
}
