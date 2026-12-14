//! Reduction-only auditor for an independently supplied expected conversion
//! statement and saved proof. No private words, runtime handles or Marin imports.
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::private_training::fp8_conversion as shared;
#[path = "support/resource_metrics.rs"]
mod resource_metrics;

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
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 && !(args.len() == 4 && args[2] == "--metrics") {
        return Err(
            "usage: private_fp8_conversion_verify EXPECTED_STATEMENT.bin CONVERSION.proof [--metrics PHASES.json]".into(),
        );
    }
    let start = Instant::now();
    let metrics = if args.len() == 4 {
        Some(resource_metrics::PhaseSampler::new()?)
    } else {
        None
    };
    let phase = |name: &str| {
        if let Some(ref metrics) = metrics {
            metrics.begin(name);
        }
    };
    phase("statement-read-and-validation");
    let statement_bytes = read(Path::new(&args[0]), shared::MAX_STATEMENT_BYTES)?;
    let st = shared::statement_from_bytes(&statement_bytes)?;
    phase("proof-file-read");
    let proof_bytes = read(Path::new(&args[1]), shared::MAX_PROOF_BYTES)?;
    let proof_len = proof_bytes.len();
    phase("proof-decode");
    let proof = shared::proof_from_bytes(&proof_bytes)?;
    phase("release-encoded-proof-buffer");
    drop(proof_bytes);
    phase("approved-program-and-cryptographic-verification");
    let full_tensor = st.scope.count == 512 && st.scope.first_coordinate == 0;
    if full_tensor {
        shared::verify_full_tensor(&st, &proof)
    } else {
        shared::verify(&st, &proof)
    }
    .map_err(|e| format!("rejected: {e:?}"))?;
    let verify_seconds_including_decode = start.elapsed().as_secs_f64();
    if let Some(metrics) = metrics {
        std::fs::write(
            Path::new(&args[3]),
            serde_json::to_vec_pretty(&metrics.finish())?,
        )?;
    }
    println!(
        "{}",
        serde_json::json!({
            "accepted":true,
            "verifier":"reduction-only-approved-compiled-cpu-conversion-v1",
            "coordinates":st.scope.count,
            "full_512_tensor_conversion_verified":full_tensor,
            "first_coordinate":st.scope.first_coordinate,
            "relation":"private raw FP32 -> BF16 RNE -> standard E4M3FN at unit scale; |master|<=0.5",
            "public_tensor_roots":3,
            "proof_bytes":proof_len,
            "verify_seconds_including_decode":verify_seconds_including_decode,
            "private_tensor_words_read":false,
            "full_layer_forward_backward_adamw_proved":false,
            "gpu_equivalence_established":false,
            "security_status":"conditional on existing native PCS, masking, private LogUp and transcript-composition assumptions; no aggregate security theorem",
        })
    );
    Ok(())
}
