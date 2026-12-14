//! Prover for one declared FP32 gradient from a packed private forward anchor.
//! The caller owns/authenticates the anchor with numeric_step. This component
//! supplies bounded conversions and per-operation FP32 backward, not an IEEE
//! forward proof, stock GPU agreement or the complete AdamW chain.
use super::{argument, checkpoint::ExecutionCheckpoint, fp32_backward};
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use ark_ff::PrimeField;
use zkml_reduction::private_training::{numerical_gradient as shared, step_circuit as step};
pub struct LiveProof {
    pub statement: shared::Statement,
    pub proof: shared::Proof,
    /// Same allocation borrowed by both conversion packets and StageB (3 opens).
    pub raw_inputs: FreshCommitment,
    pub result: FreshCommitment,
    /// Prover witness only, never included as a plaintext public statement.
    pub gradient_bits: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Source,
    Selection,
    Commitment,
    Conversion,
    Backward,
    Verification,
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    profile: &step::Profile,
    selected_role: usize,
    coordinate: usize,
    context: &[u8],
    trace: &step::Trace,
    checkpoint: &ExecutionCheckpoint,
    anchor: &FreshCommitment,
) -> Result<LiveProof, Error> {
    let anchor_before = anchor.openings_used();
    let sources = fp32_backward::collect(profile, trace, checkpoint).map_err(|_| Error::Source)?;
    let recipe = zkml_reduction::private_training::fp32_backward::build(profile)
        .map_err(|_| Error::Source)?;
    let selected =
        shared::expanded_graph(&recipe, selected_role, coordinate).map_err(|_| Error::Selection)?;
    let evaluated = selected
        .eval(&sources.fp32_inputs)
        .map_err(|_| Error::Backward)?;
    let gradient_bits = evaluated[selected.outputs[0]];
    let raw_values = sources
        .fp32_inputs
        .iter()
        .map(|&word| B::from(word))
        .collect::<Vec<_>>();
    let raw_inputs = FreshCommitment::commit(&raw_values).map_err(|_| Error::Commitment)?;
    let result =
        FreshCommitment::commit(&[B::from(gradient_bits)]).map_err(|_| Error::Commitment)?;
    let statement = shared::Statement {
        profile: profile.clone(),
        selected_role,
        coordinate,
        anchor: anchor.public_root(),
        raw_inputs: raw_inputs.public_root(),
        result: result.public_root(),
        context: context.to_vec(),
        recipe_sha256: sources.recipe_digest,
    };
    statement.validate().map_err(|_| Error::Selection)?;
    let profiles = shared::source_profiles(&recipe).map_err(|_| Error::Source)?;
    let source_fields = sources
        .field_values
        .iter()
        .map(|v| v.into_bigint().0[0])
        .collect::<Vec<_>>();
    let mut conversion = Vec::with_capacity(shared::CONVERSION_PARTS);
    for part in 0..shared::CONVERSION_PARTS {
        let (c, groups) =
            shared::conversion_circuit(&profiles, &source_fields, &sources.fp32_inputs, part)
                .map_err(|_| Error::Conversion)?;
        c.check().map_err(|_| Error::Conversion)?;
        let live = argument::prove(
            &c,
            &groups,
            &[anchor, &raw_inputs],
            &shared::conversion_context(&statement, part).map_err(|_| Error::Conversion)?,
        )
        .map_err(|_| Error::Conversion)?;
        conversion.push(live.proof);
    }
    let backward = {
        let (c, groups) = shared::backward_circuit(&selected, &sources.fp32_inputs)
            .map_err(|_| Error::Backward)?;
        c.check().map_err(|_| Error::Backward)?;
        let live = argument::prove(
            &c,
            &groups,
            &[&raw_inputs, &result],
            &shared::stage_context(&statement, 1).map_err(|_| Error::Backward)?,
        )
        .map_err(|_| Error::Backward)?;
        live.proof
    };
    let proof = shared::Proof {
        conversion,
        backward,
    };
    shared::verify(&statement, &proof).map_err(|_| Error::Verification)?;
    if raw_inputs.openings_used() != shared::CONVERSION_PARTS + 1
        || result.openings_used() != 1
        || anchor.openings_used() != anchor_before + shared::CONVERSION_PARTS
    {
        return Err(Error::Verification);
    }
    Ok(LiveProof {
        statement,
        proof,
        raw_inputs,
        result,
        gradient_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::{numeric_step, step_tests};
    use zkml_reduction::private_training::{
        fp32_backward as recipe, numeric_step as shared_step, token_binding_circuit::LabelRule,
    };
    #[test]
    fn free_collector_matches_actual_authenticated_forward_wire_views() {
        for repeated in [false, true] {
            let (profile, trace) =
                step_tests::capture_with_gains(repeated, LabelRule::ShiftedNextToken);
            let checkpoint = ExecutionCheckpoint {
                weights: trace.weights.clone(),
            };
            let collected = fp32_backward::collect(&profile, &trace, &checkpoint).unwrap();
            let compiled = step::compile(&profile, &trace).unwrap();
            compiled.circuit.check().unwrap();
            assert_eq!(
                collected.field_values,
                shared_step::anchor_values(&profile, &compiled).unwrap()
            );
            let r = recipe::build(&profile).unwrap();
            let graph = shared::expanded_graph(&r, 10, 0).unwrap();
            let all = r.graph.eval(&collected.fp32_inputs).unwrap();
            let selected = graph.eval(&collected.fp32_inputs).unwrap();
            assert_eq!(all[r.gradients[10].nodes[0]], selected[graph.outputs[0]]);
        }
    }
    #[test]
    fn selected_head_gain_coordinate_zero_argument_shapes_fit_resource_budgets() {
        let (profile, trace) = step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        let sources = fp32_backward::collect(&profile, &trace, &checkpoint).unwrap();
        let recipe = recipe::build(&profile).unwrap();
        let profiles = shared::source_profiles(&recipe).unwrap();
        let fields = sources
            .field_values
            .iter()
            .map(|v| v.into_bigint().0[0])
            .collect::<Vec<_>>();
        for part in 0..shared::CONVERSION_PARTS {
            let (c, groups) =
                shared::conversion_circuit(&profiles, &fields, &sources.fp32_inputs, part).unwrap();
            c.check().unwrap();
            eprintln!(
                "NUMERICAL_GRADIENT_SHAPE stage=conversion part={} sources={} wires={} linear={} mul={} bytes={}",
                part,
                shared::SOURCES_PER_PART,
                c.program.wires,
                c.program.linear.len(),
                c.program.mul.len(),
                c.program.byte_queries.len()
            );
            assert_eq!(groups[0].1.len(), shared::SOURCE_COUNT);
            assert_eq!(groups[1].1.len(), shared::SOURCE_COUNT);
            let chunks = zkml_reduction::private_training::argument::program_chunks(&c.program)
                .expect("canonical176-source conversion part must fit the argument budget");
            eprintln!(
                "NUMERICAL_GRADIENT_SHAPE stage=conversion part={} chunks={}",
                part,
                chunks.len()
            );
            assert!(chunks.len() <= zkml_reduction::private_training::argument::MAX_CHUNKS);
            for index in [
                part * shared::SOURCES_PER_PART,
                (part + 1) * shared::SOURCES_PER_PART - 1,
            ] {
                for group in &groups {
                    let mut changed = c.witness.clone();
                    changed[group.1[index]] += B::from(1u64);
                    assert!(
                        c.program.check(&changed).is_err(),
                        "part{part} omitted source{index} in {}",
                        group.0
                    );
                }
            }
        }
        let graph = shared::expanded_graph(&recipe, 10, 0).unwrap();
        let (c, _) = shared::backward_circuit(&graph, &sources.fp32_inputs).unwrap();
        c.check().unwrap();
        eprintln!(
            "NUMERICAL_GRADIENT_SHAPE stage=backward wires={} linear={} mul={} bytes={}",
            c.program.wires,
            c.program.linear.len(),
            c.program.mul.len(),
            c.program.byte_queries.len()
        );
        let chunks = zkml_reduction::private_training::argument::program_chunks(&c.program)
            .expect("selected IEEE backward must fit the canonical argument budget");
        assert!(chunks.len() <= zkml_reduction::private_training::argument::MAX_CHUNKS);
    }
    #[test]
    #[ignore = "genuine three-packet private selected FP32 gradient; run alone with explicit output folder"]
    fn selected_head_gain_coordinate_zero_saved_private_fp32_gradient_proof() {
        use sha2::{Digest, Sha256};
        use std::time::Instant;
        let out = std::path::PathBuf::from(
            std::env::var_os("NUMERICAL_GRADIENT_OUTPUT").expect("explicit fresh evidence folder"),
        );
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::create_dir(&out).expect("must not overwrite prior evidence");
        let (profile, trace) = step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        let roots = numeric_step::commit(&profile, &trace).unwrap();
        let start = Instant::now();
        let mut live = prove(
            &profile,
            10,
            0,
            b"selected-head-gain0-fp32-v2",
            &trace,
            &checkpoint,
            &roots.anchors,
        )
        .unwrap();
        let prove_seconds = start.elapsed().as_secs_f64();
        assert_eq!(
            live.raw_inputs.openings_used(),
            shared::CONVERSION_PARTS + 1
        );
        assert_eq!(live.result.openings_used(), 1);
        assert_eq!(roots.anchors.openings_used(), shared::CONVERSION_PARTS);
        let start = Instant::now();
        shared::verify(&live.statement, &live.proof).unwrap();
        let verify_seconds = start.elapsed().as_secs_f64();
        let statement = shared::statement_to_bytes(&live.statement);
        let proof = shared::proof_to_bytes(&live.proof);
        let decoded_st = shared::statement_from_bytes(&statement).unwrap();
        let decoded = shared::proof_from_bytes(&proof).unwrap();
        shared::verify(&decoded_st, &decoded).unwrap();
        drop(decoded);
        let mut rejected = 0;
        let mut wrong = live.statement.clone();
        wrong.result.commitment.root[0] ^= 1;
        assert!(shared::verify(&wrong, &live.proof).is_err());
        rejected += 1;
        live.proof.conversion.swap(0, 1);
        assert!(shared::verify(&live.statement, &live.proof).is_err());
        live.proof.conversion.swap(0, 1);
        rejected += 1;
        let missing = live.proof.conversion.pop().unwrap();
        assert!(shared::verify(&live.statement, &live.proof).is_err());
        live.proof.conversion.push(missing);
        rejected += 1;
        let mut wrong = live.statement.clone();
        wrong.coordinate = 1;
        assert!(shared::verify(&wrong, &live.proof).is_err());
        rejected += 1;
        let mut wrong = live.statement.clone();
        wrong.raw_inputs.commitment.root[0] ^= 1;
        assert!(shared::verify(&wrong, &live.proof).is_err());
        rejected += 1;
        live.proof.backward.arithmetic.linear.masked_values[0] +=
            crate::goldilocks::Goldilocks2::from(1u64);
        assert!(shared::verify(&live.statement, &live.proof).is_err());
        live.proof.backward.arithmetic.linear.masked_values[0] -=
            crate::goldilocks::Goldilocks2::from(1u64);
        rejected += 1;
        std::fs::write(out.join("head-gain0.statement.bin"), &statement).unwrap();
        std::fs::write(out.join("head-gain0.proof.bin"), &proof).unwrap();
        let hash = |v: &[u8]| {
            Sha256::digest(v)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let report = serde_json::json!({"schema":"private-selected-fp32-gradient-v2","selected_role":10,"parameter":"norm-head-gain","coordinate":0,"source_fields":352,"conversion_packets":shared::CONVERSION_PARTS,"sources_per_conversion_packet":shared::SOURCES_PER_PART,"gradient_outputs":1,"per_operation_fp32_rne":true,"fused_multiply_add":false,"source_field_to_fp32_conversions_proved":true,"shared_raw_input_allocation":true,"raw_input_openings":live.raw_inputs.openings_used(),"anchor_openings":roots.anchors.openings_used(),"result_openings":live.result.openings_used(),"forward_proof_included":false,"forward_scope":"provisional bounded FIELD recipe; anchor requires separate numeric_step proof","adamw_included":false,"stock_gpu_equivalence":false,"privacy_status":"conditional native PCS/masked-GKR/LogUp composition","prove_seconds":prove_seconds,"verify_seconds":verify_seconds,"statement_bytes":statement.len(),"proof_bytes":proof.len(),"statement_sha256":hash(&statement),"proof_sha256":hash(&proof),"altered_claim_rejections":rejected});
        std::fs::write(
            out.join("head-gain0.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("SELECTED_FP32_GRADIENT_RESULT {report}");
    }
}
