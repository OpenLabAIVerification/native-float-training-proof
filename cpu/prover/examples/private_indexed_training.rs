//! CPU proof fixtures for linked private embedding/target/scatter relations.
//! Token IDs and tensor values are kept in RAM; only public metadata/proofs saved.
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::private_training::indexed_embedding as producer;
use zkml_reduction::private_training::indexed_embedding as shared;
use zkml_reduction::private_training::token_binding_circuit::{LabelRule, Shape};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}
fn random_id(v: usize) -> u32 {
    let mut b = [0; 4];
    getrandom::getrandom(&mut b).expect("OS entropy");
    u32::from_le_bytes(b) % (v as u32)
}
fn run(dir: &Path, name: &str, shape: Shape, model_bits: usize) -> Result<serde_json::Value> {
    let s = shape.sequence;
    let v = shape.storage_vocab().map_err(|e| format!("{e:?}"))?;
    let d = 1 << model_bits;
    eprintln!(
        "Starting linked proof {name}: S={s}, logicalV={}, d={d}",
        shape.logical_vocab
    );
    let mut tokens: Vec<_> = (0..s).map(|_| random_id(shape.logical_vocab)).collect();
    tokens[2] = tokens[0];
    tokens[s - 1] = tokens[0];
    let labels = match shape.label_rule {
        LabelRule::RowAligned => tokens.clone(),
        LabelRule::ShiftedNextToken => tokens[1..].to_vec(),
    };
    // Distinct deterministic field rows plus intentional duplicates. Hidden IDs
    // must remain bound even when two vocabulary rows have the same embedding.
    let mut embedding: Vec<_> = (0..v * d).map(|i| B::from((i % 4093 + 1) as u64)).collect();
    if v > 2 {
        for k in 0..d {
            embedding[d + k] = embedding[k];
        }
    }
    let input: Vec<_> = tokens
        .iter()
        .flat_map(|&id| {
            embedding[id as usize * d..(id as usize + 1) * d]
                .iter()
                .copied()
        })
        .collect();
    let upstream: Vec<_> = (0..s * d).map(|i| B::from((i % 71 + 2) as u64)).collect();
    let mut scatter = vec![B::zero(); v * d];
    for (i, &id) in tokens.iter().enumerate() {
        for k in 0..d {
            scatter[id as usize * d + k] += upstream[i * d + k];
        }
    }
    let mut probabilities = vec![B::zero(); s * v];
    let inv = B::from(shape.logical_vocab as u64).inverse().unwrap();
    for row in probabilities.chunks_exact_mut(v) {
        row[..shape.logical_vocab].fill(inv);
    }
    let mut delta = vec![B::zero(); s * v];
    let nl = labels.len();
    let scale = match shape.label_rule {
        LabelRule::RowAligned => B::one(),
        LabelRule::ShiftedNextToken => B::from(nl as u64).inverse().unwrap(),
    };
    for i in 0..nl {
        for j in 0..v {
            delta[i * v + j] = scale
                * (probabilities[i * v + j]
                    - if j == labels[i] as usize {
                        B::one()
                    } else {
                        B::zero()
                    });
        }
    }
    let inputs = producer::Inputs {
        tokens: &tokens,
        labels: &labels,
        embedding: &embedding,
        input: &input,
        upstream: &upstream,
        scatter: &scatter,
        probabilities: &probabilities,
        logit_gradient: &delta,
    };
    let roots = producer::commit(&inputs).map_err(|e| format!("commit: {e:?}"))?;
    let st = roots.statement(shape, model_bits, name.as_bytes());
    let start = Instant::now();
    let live = producer::prove(&st, &inputs, &roots).map_err(|e| format!("prove: {e:?}"))?;
    let prove_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    shared::verify(&st, &live.proof).map_err(|e| format!("verify: {e:?}"))?;
    let verify_seconds = start.elapsed().as_secs_f64();
    let statement = shared::statement_to_bytes(&st);
    let proof = shared::proof_to_bytes(&live.proof);
    let decoded_st = shared::statement_from_bytes(&statement).map_err(|e| format!("{e}"))?;
    let decoded = shared::proof_from_bytes(&proof, shape.label_rule == LabelRule::ShiftedNextToken)
        .map_err(|e| format!("{e}"))?;
    shared::verify(&decoded_st, &decoded).map_err(|e| format!("saved proof verify: {e:?}"))?;
    if shared::proof_to_bytes(&decoded) != proof {
        return Err("noncanonical proof".into());
    }
    let mut rejections = 0;
    for role in 0..8 {
        let mut bad = st.clone();
        let r = match role {
            0 => &mut bad.tokens,
            1 => &mut bad.labels,
            2 => &mut bad.embedding,
            3 => &mut bad.input,
            4 => &mut bad.upstream,
            5 => &mut bad.scatter,
            6 => &mut bad.probabilities,
            _ => &mut bad.logit_gradient,
        };
        r.commitment.root[0] ^= 1;
        if shared::verify(&bad, &decoded).is_ok() {
            return Err("altered source accepted".into());
        }
        rejections += 1;
    }
    let mut bad = decoded.clone();
    bad.gather.masked[0] += E::one();
    if shared::verify(&decoded_st, &bad).is_ok() {
        return Err("altered masked endpoint accepted".into());
    }
    rejections += 1;
    let mut bad = decoded.clone();
    bad.consumers.responses[0].mask_root[0] ^= 1;
    if shared::verify(&decoded_st, &bad).is_ok() {
        return Err("altered consumer join accepted".into());
    }
    rejections += 1;
    let sub = dir.join(name);
    fs::create_dir_all(&sub)?;
    fs::write(sub.join("expected-public-statement.bin"), &statement)?;
    fs::write(sub.join("linked.proof"), &proof)?;
    let report = serde_json::json!({
     "case":name,"sequence":s,"logical_vocab":shape.logical_vocab,"storage_vocab":v,"model_width":d,
     "label_rule":format!("{:?}",shape.label_rule),"repeated_tokens":true,"accepted":true,
     "embedding_gather_and_scatter_and_target_relations_proved":true,
     "dense_sequence_vocab_selector_allocated":false,"probability_tensor_is_actual_existing_logits_shape":true,
     "synthetic_tensor_fixture":true,"private_softmax_correctness_proved":false,
     "mean_scalar_loss_proved":false,"complete_training_privacy_established":false,
     "proof_bytes":proof.len(),"proof_sha256":hex(&Sha256::digest(&proof)),
     "statement_sha256":hex(&Sha256::digest(&statement)),
     "prove_seconds_excluding_initial_commitments":prove_seconds,"verify_seconds":verify_seconds,
     "altered_claims_rejected":rejections,
     "source_openings":{"tokens":roots.tokens.openings_used(),"labels":roots.labels.openings_used(),
      "embedding":roots.embedding.openings_used(),"input":roots.input.openings_used(),
      "upstream":roots.upstream.openings_used(),"scatter":roots.scatter.openings_used(),
      "probabilities":roots.probabilities.openings_used(),"logit_gradient":roots.logit_gradient.openings_used()},
     "aux_openings":{"operand":live.operand.openings_used(),"folded_upstream":live.folded_upstream.openings_used(),
      "endpoints":live.endpoints.openings_used(),"arithmetic_witness":live.witness.witness.openings_used()},
    });
    fs::write(sub.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    eprintln!(
        "Accepted linked proof {name}: {prove_seconds:.3}s prove, {verify_seconds:.3}s verify, {} bytes",
        proof.len()
    );
    Ok(report)
}
fn main() -> Result<()> {
    let dir: PathBuf = std::env::args_os()
        .nth(1)
        .ok_or("usage: private_indexed_training OUTPUT_DIRECTORY")?
        .into();
    fs::create_dir_all(&dir)?;
    let mut cases = Vec::new();
    for (name, s, v, rule, md) in [
        (
            "sequence4-shifted-mean",
            4,
            10,
            LabelRule::ShiftedNextToken,
            2,
        ),
        (
            "sequence128-shifted-mean",
            128,
            64,
            LabelRule::ShiftedNextToken,
            2,
        ),
        (
            "sequence4-full-vocabulary",
            4,
            128256,
            LabelRule::ShiftedNextToken,
            2,
        ),
    ] {
        cases.push(run(
            &dir,
            name,
            Shape {
                sequence: s,
                logical_vocab: v,
                label_rule: rule,
            },
            md,
        )?);
    }
    let summary = serde_json::json!({"schema":"linked-private-indexed-training-evidence-v1","cpu_only":true,
  "native_backend":true,"cases":cases,"new_masked_inner_product_composition_requires_security_review":true});
    fs::write(
        dir.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
