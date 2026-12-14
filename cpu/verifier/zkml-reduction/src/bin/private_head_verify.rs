//! Independent shared-reduction verifier for a saved private output-head slice.
//!
//! The EXPECTED public statement is an enclosing-verifier input, not a statement
//! trusted merely because it accompanied a proof. No plaintext token IDs, model
//! tensors, probability denominators or other witnesses are read by this binary.
//! Acceptance covers the six linked head components only. It is not evidence of
//! complete training, scalar log-loss, GPU equivalence or unconditional ZK.
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::private_training::head as shared;
use zkml_reduction::private_training::token_binding_circuit::LabelRule;

/// Refuse an oversized ordinary file before allocating a buffer. The bounded
/// reader additionally catches file growth and special files without trusting
/// their reported metadata size; no unchecked length controls a Vec allocation.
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
            "usage: private_head_verify EXPECTED_PUBLIC_STATEMENT.bin PRIVATE_HEAD.proof".into(),
        );
    }
    let started = Instant::now();
    let statement_bytes = read(Path::new(&args[0]), shared::MAX_STATEMENT_BYTES)?;
    let statement =
        shared::statement_from_bytes(&statement_bytes).map_err(|e| format!("statement: {e}"))?;
    let proof_bytes = read(Path::new(&args[1]), shared::MAX_PROOF_BYTES)?;
    let proof = shared::proof_from_bytes(
        &proof_bytes,
        statement.shape.label_rule == LabelRule::ShiftedNextToken,
    )
    .map_err(|e| format!("proof: {e}"))?;
    // This calls all six child verifiers against statements reconstructed from
    // the expected aggregate roots/profile. There is no child-statement input.
    shared::verify(&statement, &proof).map_err(|e| format!("rejected: {e:?}"))?;
    println!(
        "{}",
        serde_json::json!({
            "accepted": true,
            "verifier": "shared-reduction-only-private-output-head",
            "linked_components_verified": 6,
            "sequence": statement.shape.sequence,
            "logical_vocab": statement.shape.logical_vocab,
            "storage_vocab": statement.probability_profile.storage_vocab,
            "model_width": 1usize << statement.model_bits,
            "label_rule": format!("{:?}", statement.shape.label_rule),
            "public_probability_profile": {
                "digit_bits": statement.probability_profile.config.digit_bits,
                "num_digits": statement.probability_profile.config.num_digits,
                "frac_bits": statement.probability_profile.config.frac_bits,
                "out_frac_bits": statement.probability_profile.config.out_frac_bits,
                "probability_frac_bits": 20,
                "quotient_rounding": "nearest-ties-toward-zero",
            },
            "private_embedding_selection_proved": true,
            "private_repeated_token_scatter_proved": true,
            "private_cross_entropy_target_subtraction_proved": true,
            "private_fixed_profile_probability_relation_proved": true,
            "private_head_forward_field_matmul_proved": true,
            "private_head_activation_backward_field_matmul_proved": true,
            "private_head_weight_backward_field_matmul_proved": true,
            "private_tied_gradient_sum_and_transpose_proved": true,
            "plaintext_ids_or_training_tensors_read": false,
            "probability_denominators_or_table_indices_read": false,
            "decoder_or_rmsnorm_proved": false,
            "scalar_loss_proved": false,
            "adamw_proved": false,
            "stock_gpu_equivalence_established": false,
            "complete_training_provenance_or_zk_established": false,
            "conditional_logup_gkr_composition_assumptions": true,
            "arithmetic_backend": "direct-gates-GKR-with-private-LogUp-wire-consistency",
            "r1cs_backend_used": false,
            "statement_bytes": statement_bytes.len(),
            "proof_bytes": proof_bytes.len(),
            "verify_seconds_including_decode": started.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}
