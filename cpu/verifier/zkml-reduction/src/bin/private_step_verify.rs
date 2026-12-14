//! Independent reduction-only verifier for a saved bounded private CPU step.
//!
//! The expected public statement is selected/authenticated by the enclosing
//! auditor. This binary reads only that statement and the proof; it never reads
//! a private trace, checkpoint values, tokens, gradients, optimizer state,
//! adaptive MLP scales or scalar-loss witness.
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::private_training::{step as shared, step_circuit as circuit};

/// Metadata rejects an oversized ordinary file before any data buffer is
/// allocated. The bounded reader additionally handles file growth and special
/// files without trusting a claimed length or allocating from proof headers.
fn read(path: &Path, max: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let file = File::open(path)?;
    let limit = u64::try_from(max)?
        .checked_add(1)
        .ok_or("file limit overflow")?;
    if file.metadata()?.len() >= limit {
        return Err("file size limit".into());
    }
    let mut bytes = Vec::new();
    file.take(limit).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err("file size limit".into());
    }
    Ok(bytes)
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err(
            "usage: private_step_verify EXPECTED_PUBLIC_STATEMENT.bin PRIVATE_STEP.proof".into(),
        );
    }
    let started = Instant::now();
    let statement_bytes = read(Path::new(&args[0]), shared::MAX_STATEMENT_BYTES)?;
    let statement =
        shared::statement_from_bytes(&statement_bytes).map_err(|e| format!("statement: {e}"))?;
    let proof_bytes = read(Path::new(&args[1]), shared::MAX_PROOF_BYTES)?;
    let proof = shared::proof_from_bytes(&proof_bytes).map_err(|e| format!("proof: {e}"))?;
    shared::verify(&statement, &proof).map_err(|e| format!("rejected: {e:?}"))?;
    // Counts derive only from the validated declared profile. Both versions
    // retain eight matrix tensors; version2 explicitly adds all three gains.
    let trainable_gains = statement.profile.norms[0].trainable_gains;
    let parameter_names = circuit::weight_names(&statement.profile);
    let parameter_lengths = circuit::weight_lengths(&statement.profile);
    let parameter_count: usize = parameter_lengths.iter().sum();
    let gain_tensor_count = statement
        .profile
        .norms
        .iter()
        .filter(|n| n.trainable_gains)
        .count();
    println!(
        "{}",
        serde_json::json!({
            "accepted": true,
            "verifier": "shared-reduction-only-private-cpu-training-step",
            "statement_version": if trainable_gains { "PSTEPS04" } else { "PSTEPS03" },
            "public_boundary_roots": statement.roots.len(),
            "expected_public_boundary_roots": 2 * parameter_names.len() + 2,
            "trainable_parameter_tensors": parameter_names.len(),
            "trainable_parameters": parameter_count,
            "trainable_parameter_roles": parameter_names,
            "normalization_gain_tensors": gain_tensor_count,
            "normalization_gain_parameters": parameter_count - circuit::PARAMETER_COUNT,
            "sequence": statement.profile.mlp.sequence,
            "model_width": statement.profile.mlp.width,
            "mlp_width": statement.profile.mlp.ff,
            "logical_vocab": statement.profile.probability.logical_vocab,
            "trainable_matrix_tensors": circuit::WEIGHT_NAMES.len(),
            "trainable_matrix_parameters": circuit::PARAMETER_COUNT,
            "label_rule": format!("{:?}", statement.profile.loss.label_rule),
            "complete_bounded_forward_loss_relation_backward_proved": true,
            "all_eight_matrix_gradients_proved": true,
            "all_declared_parameter_tensor_gradients_proved": true,
            "tied_embedding_and_output_gradient_sum_proved": true,
            "private_token_embedding_and_target_binding_proved": true,
            "private_adaptive_mlp_scale_and_descale_proved": true,
            "runtime_adaptive_h_scales_in_public_profile": false,
            "provisional_cpu_scalar_loss_algorithm_proved": true,
            "stock_cross_entropy_or_derivative_of_scalar_algorithm_claimed": false,
            "plaintext_trace_or_tensor_witness_read": false,
            "shared_rust_sumcheck_and_ligero_pcs_backend": true,
            "privacy_status": "experimental; conditional native PCS and transcript-composition assumptions",
            "conditional_logup_gkr_composition_assumptions": true,
            "arithmetic_backend": "direct-gates-GKR-with-private-LogUp-wire-consistency",
            "r1cs_backend_used": false,
            "unconditional_complete_zk_guarantee_established": false,
            "stock_gpu_equivalence_established": false,
            "optimizer_update_proved_by_this_artifact": false,
            "trainable_normalization_gains_proved": trainable_gains,
            "trainable_normalization_gains_verified": trainable_gains,
            "million_parameter_scale_proved": false,
            "statement_bytes": statement_bytes.len(),
            "proof_bytes": proof_bytes.len(),
            "verify_seconds_including_decode": started.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}
