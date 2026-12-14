//! Independent private indexed training verifier. The expected source statement
//! must come from the enclosing verifier; this binary does not authenticate a
//! model checkpoint, softmax proof or complete training provenance on its own.
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::private_training::indexed_embedding as shared;
use zkml_reduction::private_training::token_binding_circuit::LabelRule;
fn read(path: &Path, max: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err("file size limit".into());
    }
    Ok(bytes)
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err(
            "usage: private_indexed_training_verify EXPECTED_PUBLIC_STATEMENT.bin LINKED.proof"
                .into(),
        );
    }
    let start = Instant::now();
    let st = shared::statement_from_bytes(&read(Path::new(&args[0]), shared::MAX_STATEMENT_BYTES)?)
        .map_err(|e| format!("statement: {e}"))?;
    let p = shared::proof_from_bytes(
        &read(Path::new(&args[1]), shared::MAX_PROOF_BYTES)?,
        st.shape.label_rule == LabelRule::ShiftedNextToken,
    )
    .map_err(|e| format!("proof: {e}"))?;
    shared::verify(&st, &p).map_err(|e| format!("rejected: {e:?}"))?;
    println!(
        "{}",
        serde_json::json!({
         "accepted":true,"sequence":st.shape.sequence,"logical_vocab":st.shape.logical_vocab,
         "label_rule":format!("{:?}",st.shape.label_rule),
         "private_embedding_selection_proved":true,"private_repeated_token_scatter_proved":true,
         "private_cross_entropy_target_subtraction_proved":true,
         "plaintext_ids_or_training_tensors_read":false,
         "private_softmax_or_scalar_loss_proved":false,
         "complete_training_provenance_or_zk_established":false,
         "verify_seconds_including_decode":start.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}
