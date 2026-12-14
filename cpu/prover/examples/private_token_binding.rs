//! Public-only component evidence generator. Secret input IDs and PCS padding
//! are sampled/retained in memory and are never written to output files.
//! This does not prove embedding gather, backward scatter or full training ZK.
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use zkml_proto::private_training::token_binding as producer;
use zkml_reduction::private_training::token_binding as binding;
use zkml_reduction::private_training::token_binding_circuit::{self as circuit, LabelRule, Shape};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn id(v: usize) -> Result<u32> {
    let mut bytes = [0u8; 4];
    getrandom::getrandom(&mut bytes).map_err(|_| "OS entropy unavailable")?;
    Ok(u32::from_le_bytes(bytes) % (v as u32))
}
fn tamper_checks(st: &binding::Statement, p: &binding::Proof) -> Result<usize> {
    let rejected = |s: &binding::Statement, p: &binding::Proof| -> Result<()> {
        if binding::verify(s, p).is_ok() {
            return Err("altered claim accepted".into());
        }
        Ok(())
    };
    let mut count = 0;
    let mut changed = st.clone();
    changed.request.context.push(1);
    rejected(&changed, p)?;
    count += 1;
    let mut changed = st.clone();
    changed.tokens.commitment.root[0] ^= 1;
    rejected(&changed, p)?;
    count += 1;
    let mut changed = st.clone();
    changed.labels.commitment.root[0] ^= 1;
    rejected(&changed, p)?;
    count += 1;
    let mut changed = st.clone();
    changed.selector.commitment.root[0] ^= 1;
    rejected(&changed, p)?;
    count += 1;
    let mut changed = st.clone();
    changed.request.point[0] += zkml_proto::goldilocks::Goldilocks2::one();
    rejected(&changed, p)?;
    count += 1;
    let mut changed = st.clone();
    changed.request.shape.label_rule = match changed.request.shape.label_rule {
        LabelRule::RowAligned => LabelRule::ShiftedNextToken,
        LabelRule::ShiftedNextToken => LabelRule::RowAligned,
    };
    rejected(&changed, p)?;
    count += 1;
    let mut altered = p.clone();
    altered.arithmetic.linear.sumcheck.rounds[0][0] += zkml_proto::goldilocks::Goldilocks2::one();
    rejected(st, &altered)?;
    count += 1;
    let mut altered = p.clone();
    altered.joins[0].responses[0].mask_root[0] ^= 1;
    rejected(st, &altered)?;
    count += 1;
    Ok(count)
}
fn run(output: &Path, name: &str, shape: Shape, repeated: bool) -> Result<serde_json::Value> {
    eprintln!(
        "Starting {name}: sequence {}, logical vocabulary {}",
        shape.sequence, shape.logical_vocab
    );
    let tokens: Vec<_> = (0..shape.sequence)
        .map(|_| id(shape.logical_vocab))
        .collect::<Result<_>>()?;
    let mut tokens = tokens;
    if repeated {
        tokens[2] = tokens[0];
        tokens[shape.sequence - 1] = tokens[0];
    }
    let labels = match shape.label_rule {
        LabelRule::RowAligned => tokens.clone(),
        LabelRule::ShiftedNextToken => tokens[1..].to_vec(),
    };
    let root_start = Instant::now();
    let token_root = producer::commit_ids(&tokens).map_err(|e| format!("token root: {e:?}"))?;
    let label_root = producer::commit_ids(&labels).map_err(|e| format!("label root: {e:?}"))?;
    let commitment_seconds = root_start.elapsed().as_secs_f64();
    let request = binding::standalone_request(
        shape,
        &token_root.public_root(),
        &label_root.public_root(),
        name.as_bytes(),
    )
    .map_err(|e| format!("query: {e:?}"))?;
    let arithmetic = circuit::compile(shape, &request.point, &tokens, &labels)
        .map_err(|e| format!("circuit: {e:?}"))?;
    let index_wires = arithmetic.witness.len();
    let index_gates = arithmetic.program.linear.len() + arithmetic.program.mul.len();
    drop(arithmetic);
    let start = Instant::now();
    let live = producer::prove(request, &tokens, &labels, token_root, label_root)
        .map_err(|e| format!("proving: {e:?}"))?;
    let prove_seconds = start.elapsed().as_secs_f64();
    eprintln!("Proved {name} in {prove_seconds:.3}s; checking saved-byte round trip");
    let statement = binding::statement_to_bytes(&live.statement);
    let proof = binding::proof_to_bytes(&live.proof);
    let decoded_st =
        binding::statement_from_bytes(&statement).map_err(|e| format!("statement codec: {e}"))?;
    let decoded = binding::proof_from_bytes(&proof).map_err(|e| format!("proof codec: {e}"))?;
    if binding::proof_to_bytes(&decoded) != proof {
        return Err("noncanonical proof round trip".into());
    }
    let start = Instant::now();
    binding::verify(&decoded_st, &decoded).map_err(|e| format!("verify: {e:?}"))?;
    let verify_seconds = start.elapsed().as_secs_f64();
    let checks = tamper_checks(&decoded_st, &decoded)?;
    let directory = output.join(name);
    fs::create_dir_all(&directory)?;
    fs::write(directory.join("expected-public-statement.bin"), &statement)?;
    fs::write(directory.join("component.proof"), &proof)?;
    let report = serde_json::json!({
        "case":name,"accepted":true,
        "sequence":shape.sequence,"logical_vocab":shape.logical_vocab,
        "storage_vocab":shape.storage_vocab().map_err(|e|format!("{e:?}"))?,
        "label_rule":format!("{:?}",shape.label_rule),
        "hidden_id_bits":shape.sequence*shape.vocab_bits().map_err(|e|format!("{e:?}"))?,
        "index_circuit_wires":index_wires,"index_circuit_arithmetic_gates":index_gates,
        "boundary_values_use_separate_port_commitment":true,
        "arithmetic_witness_wires":live.proof.arithmetic_statement.wires,
        "arithmetic_chunks":1 + live.proof.extra.len(),
        "arithmetic_gates":live.proof.arithmetic_statement.operations + live.proof.extra.iter().map(|c|c.statement.operations).sum::<usize>(),
        "input_commitment_seconds":commitment_seconds,
        "prove_seconds_excluding_input_commitments":prove_seconds,
        "verify_seconds":verify_seconds,"proof_bytes":proof.len(),
        "proof_sha256":hex(&Sha256::digest(&proof)),
        "statement_bytes":statement.len(),"statement_sha256":hex(&Sha256::digest(&statement)),
        "altered_claims_rejected":checks,
        "tokens_openings_used":live.tokens.openings_used(),
        "labels_openings_used":live.labels.openings_used(),
        "selector_openings_used":live.selector.openings_used(),
        "witness_openings_used":live.witness.witness.openings_used(),
        "dense_sequence_vocabulary_selector_allocated":false,
        "private_ids_and_labels_exported":false,
        "input_ids_sampled_from_os_entropy":true,
        "embedding_gather_or_scatter_proved":false,
        "complete_training_privacy_established":false,
        "security":"conditional masked GKR / private LogUp / Ligero PCS composition assumptions",
    });
    fs::write(
        directory.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    eprintln!(
        "Accepted {name}; rejected {checks} altered claims; {} proof bytes",
        proof.len()
    );
    Ok(report)
}
fn main() -> Result<()> {
    let output:PathBuf=std::env::args_os().nth(1)
        .ok_or("usage: cargo run --profile mutants --example private_token_binding -- OUTPUT_DIRECTORY")?.into();
    fs::create_dir_all(&output)?;
    let mut reports = Vec::new();
    for (name, sequence, logical_vocab, label_rule, repeated) in [
        ("sequence4-row-aligned", 4, 10, LabelRule::RowAligned, false),
        (
            "sequence4-shifted-repeated",
            4,
            10,
            LabelRule::ShiftedNextToken,
            true,
        ),
        (
            "sequence128-full-vocabulary",
            128,
            128256,
            LabelRule::ShiftedNextToken,
            true,
        ),
    ] {
        reports.push(run(
            &output,
            name,
            Shape {
                sequence,
                logical_vocab,
                label_rule,
            },
            repeated,
        )?);
    }
    let summary = serde_json::json!({
        "schema":"private-token-binding-component-evidence-v2",
        "cpu_only":true,"native_backend":true,"rayon_threads":std::env::var("RAYON_NUM_THREADS").ok(),
        "cases":reports,"full_training_integration":false,
        "complete_zero_knowledge_guarantee_established":false,
    });
    fs::write(
        output.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
