//! Independent, witness-free verifier for saved private byte LogUp/GKR proofs.
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;
use zkml_reduction::adamw::adamw_logup_gkr as lookup;

fn read_bounded(path: &Path, maximum: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    if length > maximum as u64 {
        return Err(format!("{} exceeds the file-size limit", path.display()));
    }
    // Retain a hard limit even if another process grows the file after stat.
    let mut out = Vec::with_capacity((length as usize).min(1 << 20));
    file.take(maximum as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    if out.len() > maximum {
        return Err(format!("{} exceeds the file-size limit", path.display()));
    }
    Ok(out)
}
fn main() {
    let mut expect_reject = false;
    let mut paths = Vec::new();
    for arg in std::env::args().skip(1) {
        if arg == "--expect-reject" {
            if expect_reject {
                eprintln!("duplicate --expect-reject");
                std::process::exit(2);
            }
            expect_reject = true;
        } else {
            paths.push(arg);
        }
    }
    if paths.len() != 2 {
        eprintln!("usage: native_adamw_logup_verify STATEMENT PROOF [--expect-reject]");
        std::process::exit(2);
    }
    let started = Instant::now();
    let statement_bytes = match read_bounded(Path::new(&paths[0]), 4224) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    };
    let proof_bytes = match read_bounded(Path::new(&paths[1]), lookup::MAX_PROOF_BYTES) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    };
    let result = (|| {
        let statement = lookup::statement_from_bytes(&statement_bytes)
            .map_err(|e| format!("statement decoding rejected: {e:?}"))?;
        let proof = lookup::from_bytes(&proof_bytes)
            .map_err(|e| format!("proof decoding rejected: {e:?}"))?;
        let verification_started = Instant::now();
        lookup::verify(&statement, &proof)
            .map_err(|e| format!("proof verification rejected: {e:?}"))?;
        Ok::<_, String>((
            statement.queries,
            verification_started.elapsed().as_secs_f64(),
        ))
    })();
    let accepted = result.is_ok();
    let expected_outcome = if expect_reject { !accepted } else { accepted };
    let report = match result {
        Ok((queries, verification_seconds)) => serde_json::json!({
            "schema": "native-private-byte-logup-gkr-independent-verification-v1",
            "accepted": true, "queries": queries,
            "verification_seconds": verification_seconds,
            "read_decode_and_verify_seconds": started.elapsed().as_secs_f64(),
            "proof_bytes": proof_bytes.len(), "expected_rejection": expect_reject,
            "expected_outcome": expected_outcome,
            "training_provenance_verified": false,
            "statement_policy_approved_by_cli": false,
            "privacy_status": "conditional native PCS/masked-sumcheck/ROM composition; formal/external cryptographic review remains open"
        }),
        Err(error) => serde_json::json!({
            "schema": "native-private-byte-logup-gkr-independent-verification-v1",
            "accepted": false, "error": error,
            "read_decode_and_verify_seconds": started.elapsed().as_secs_f64(),
            "proof_bytes": proof_bytes.len(), "expected_rejection": expect_reject,
            "expected_outcome": expected_outcome,
            "training_provenance_verified": false,
            "statement_policy_approved_by_cli": false
        }),
    };
    println!(
        "{}",
        serde_json::to_string(&report).expect("public JSON report")
    );
    if !expected_outcome {
        std::process::exit(1);
    }
}
