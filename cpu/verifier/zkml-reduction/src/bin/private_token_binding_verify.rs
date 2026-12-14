//! Independent compact-token component verifier, linked only to reduction.
//! The expected public statement must be authenticated by the enclosing verifier;
//! a prover-supplied statement file alone does not prove training provenance.
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::private_training::token_binding as binding;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn read(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("file size limit".into());
    }
    Ok(bytes)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err(
            "usage: private_token_binding_verify EXPECTED_PUBLIC_STATEMENT.bin COMPONENT.proof"
                .into(),
        );
    }
    let start = Instant::now();
    let statement =
        binding::statement_from_bytes(&read(Path::new(&args[0]), binding::MAX_STATEMENT_BYTES)?)
            .map_err(|e| format!("statement decoding: {e}"))?;
    let proof = binding::proof_from_bytes(&read(Path::new(&args[1]), binding::MAX_PROOF_BYTES)?)
        .map_err(|e| format!("proof decoding: {e}"))?;
    binding::verify(&statement, &proof).map_err(|e| format!("verification rejected: {e:?}"))?;
    println!(
        "{}",
        serde_json::json!({
            "accepted":true,
            "component":"private ordered token/label binding and compact selector evaluation",
            "sequence":statement.request.shape.sequence,
            "logical_vocab":statement.request.shape.logical_vocab,
            "verify_seconds_including_decode":start.elapsed().as_secs_f64(),
            "plaintext_token_or_label_file_read":false,
            "embedding_gather_or_scatter_proved":false,
            "complete_training_privacy_established":false,
            "security":"conditional masked GKR / private LogUp / Ligero PCS assumptions",
        })
    );
    Ok(())
}
