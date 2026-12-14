//! Independent replay of the versioned provisional CPU numerical statements.
//! The statement path is the caller-selected public claim, not a private witness.
use ark_ff::One;
use std::{env, fs, path::Path, process};
use zkml_reduction::private_training::{
    numeric_step, numerical_gradient, numerical_handoff, raw_optimizer,
};
fn read(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let path = Path::new(path);
    let len = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > limit as u64 {
        return Err("artifact exceeds the selected schema limit".into());
    }
    fs::read(path).map_err(|e| e.to_string())
}
fn handoff_checks(
    approved: &numerical_handoff::Scope,
    st: &numerical_handoff::Statement,
    proof: &mut numerical_handoff::Proof,
) -> Result<Vec<&'static str>, String> {
    use zkml_reduction::adamw_ssa::native_optimizer_raw as optimizer;
    use zkml_reduction::goldilocks::Goldilocks2 as E;
    let mut rejected = Vec::new();
    let reject = |claim: &numerical_handoff::Statement,
                  p: &numerical_handoff::Proof,
                  name: &'static str,
                  results: &mut Vec<&'static str>|
     -> Result<(), String> {
        if numerical_handoff::verify_against(approved, claim, p).is_ok() {
            return Err(format!("negative control accepted: {name}"));
        }
        results.push(name);
        Ok(())
    };
    let mut bad = st.clone();
    bad.scope.expected_initial_raw.commitment.root[0] ^= 1;
    reject(&bad, proof, "unapproved-initial-master", &mut rejected)?;
    let mut bad = st.clone();
    bad.optimizer.roots[optimizer::RAW_GRADIENT1] = bad.second_gradient.result.clone();
    reject(&bad, proof, "wrong-gradient-provenance", &mut rejected)?;
    let mut bad = st.clone();
    bad.second_step.base.roots[1].commitment.root[0] ^= 1;
    reject(&bad, proof, "changed-frozen-tensor", &mut rejected)?;
    let mut bad = st.clone();
    bad.second_step.base.roots[1 + bad.scope.selected_role] =
        bad.first_step.base.roots[1 + bad.scope.selected_role].clone();
    reject(&bad, proof, "replayed-initial-checkpoint", &mut rejected)?;
    let mut bad = st.clone();
    bad.scope.coordinate ^= 1;
    reject(&bad, proof, "changed-coordinate", &mut rejected)?;
    let mut bad = st.clone();
    bad.optimizer.roots[optimizer::RAW_W1].commitment.root[0] ^= 1;
    reject(&bad, proof, "altered-first-updated-master", &mut rejected)?;
    let mut bad = st.clone();
    bad.optimizer.roots[optimizer::RAW_M1].commitment.root[0] ^= 1;
    reject(&bad, proof, "altered-carried-moment", &mut rejected)?;
    let mut bad = st.clone();
    bad.scope.profile[0] ^= 1;
    reject(&bad, proof, "unapproved-numerical-profile", &mut rejected)?;
    let removed = proof
        .first_gradient
        .conversion
        .pop()
        .ok_or("missing valid conversion packet")?;
    let result = reject(st, proof, "missing-source-conversion-part", &mut rejected);
    proof.first_gradient.conversion.push(removed);
    result?;
    proof.first_gradient.conversion.swap(0, 1);
    let result = reject(
        st,
        proof,
        "reordered-source-conversion-parts",
        &mut rejected,
    );
    proof.first_gradient.conversion.swap(0, 1);
    result?;
    proof
        .first_gradient
        .backward
        .arithmetic
        .linear
        .masked_values[0] += E::one();
    let result = reject(st, proof, "altered-ieee-backward-message", &mut rejected);
    proof
        .first_gradient
        .backward
        .arithmetic
        .linear
        .masked_values[0] -= E::one();
    result?;
    let bytes = proof.optimizer.bytes.take();
    let result = reject(st, proof, "missing-optimizer-byte-lookup", &mut rejected);
    proof.optimizer.bytes = bytes;
    result?;
    let previous = proof.replacement.ports.clone();
    proof.replacement.ports = proof.first_step.ports.clone();
    let result = reject(st, proof, "cross-packet-helper-alias", &mut rejected);
    proof.replacement.ports = previous;
    result?;
    numerical_handoff::verify_against(approved, st, proof)
        .map_err(|e| format!("restored proof failed: {e:?}"))?;
    Ok(rejected)
}
fn run() -> Result<(), String> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str) == Some("handoff")
        || args.first().map(String::as_str) == Some("handoff-parts")
        || args.first().map(String::as_str) == Some("handoff-checks")
    {
        if args.len() != 4 {
            return Err(
                "usage: private_numerical_verify handoff <approved-scope> <statement> <proof>"
                    .into(),
            );
        }
        let approved = numerical_handoff::scope_from_bytes(&read(
            &args[1],
            numerical_handoff::MAX_SCOPE_BYTES,
        )?)
        .map_err(|e| format!("approved scope: {e:?}"))?;
        let statement = numerical_handoff::statement_from_bytes(&read(
            &args[2],
            numerical_handoff::MAX_STATEMENT_BYTES,
        )?)
        .map_err(|e| format!("statement: {e:?}"))?;
        if numerical_handoff::scope_to_bytes(&approved)
            != numerical_handoff::scope_to_bytes(&statement.scope)
        {
            return Err("statement differs from the independently approved scope".into());
        }
        statement
            .validate()
            .map_err(|e| format!("statement policy: {e:?}"))?;
        let mut proof = if args[0] == "handoff-parts" || args[0] == "handoff-checks" {
            let folder = Path::new(&args[3]);
            let component = |name: &str, limit: usize| -> Result<Vec<u8>, String> {
                read(
                    folder.join(name).to_str().ok_or("non-UTF8 artifact path")?,
                    limit,
                )
            };
            numerical_handoff::Proof {
                first_step: numeric_step::proof_from_bytes(&component(
                    "first-step.proof",
                    numeric_step::MAX_PROOF_BYTES,
                )?)
                .map_err(|e| format!("first step: {e:?}"))?,
                second_step: numeric_step::proof_from_bytes(&component(
                    "second-step.proof",
                    numeric_step::MAX_PROOF_BYTES,
                )?)
                .map_err(|e| format!("second step: {e:?}"))?,
                first_gradient: numerical_gradient::proof_from_bytes(&component(
                    "first-gradient.proof",
                    numerical_gradient::MAX_PROOF_BYTES,
                )?)
                .map_err(|e| format!("first gradient: {e:?}"))?,
                second_gradient: numerical_gradient::proof_from_bytes(&component(
                    "second-gradient.proof",
                    numerical_gradient::MAX_PROOF_BYTES,
                )?)
                .map_err(|e| format!("second gradient: {e:?}"))?,
                optimizer: raw_optimizer::proof_from_bytes(&component(
                    "optimizer.proof",
                    raw_optimizer::MAX_PROOF_BYTES,
                )?)
                .map_err(|e| format!("optimizer: {e:?}"))?,
                replacement: zkml_reduction::private_training::argument::proof_from_bytes(
                    &component(
                        "replacement.proof",
                        zkml_reduction::private_training::argument::MAX_PROOF_BYTES,
                    )?,
                )
                .map_err(|e| format!("replacement: {e:?}"))?,
            }
        } else {
            let bytes = read(&args[3], numerical_handoff::MAX_PROOF_BYTES)?;
            numerical_handoff::proof_from_bytes(&bytes).map_err(|e| format!("proof: {e:?}"))?
        };
        let verified = numerical_handoff::verify_against(&approved, &statement, &proof)
            .map_err(|e| format!("verification: {e:?}"))?;
        println!(
            "VERIFIED handoff: two training steps, two FP32 AdamW updates, {} selected raw master, {} frozen execution coordinates; native GPU equivalence is not asserted",
            verified.updated_raw_parameters, verified.frozen_execution_parameters
        );
        if args[0] == "handoff-checks" {
            let rejected = handoff_checks(&approved, &statement, &mut proof)?;
            println!(
                "{}",
                serde_json::json!({"schema":"independent-numerical-handoff-controls-v1","accepted_original_and_restored":true,"rejected":rejected,"rejected_count":rejected.len()})
            );
        }
        return Ok(());
    }
    if args.len() != 3 {
        return Err("usage: private_numerical_verify <step|gradient|optimizer> <approved-statement> <proof>".into());
    }
    match args[0].as_str() {
        "step" => {
            let sb = read(&args[1], numeric_step::MAX_STATEMENT_BYTES)?;
            let pb = read(&args[2], numeric_step::MAX_PROOF_BYTES)?;
            let st =
                numeric_step::statement_from_bytes(&sb).map_err(|e| format!("statement: {e:?}"))?;
            let proof = numeric_step::proof_from_bytes(&pb).map_err(|e| format!("proof: {e:?}"))?;
            drop(pb);
            numeric_step::verify(&st, &proof).map_err(|e| format!("verification: {e:?}"))?;
        }
        "gradient" => {
            let sb = read(&args[1], numerical_gradient::MAX_STATEMENT_BYTES)?;
            let pb = read(&args[2], numerical_gradient::MAX_PROOF_BYTES)?;
            let st = numerical_gradient::statement_from_bytes(&sb)
                .map_err(|e| format!("statement: {e:?}"))?;
            let proof =
                numerical_gradient::proof_from_bytes(&pb).map_err(|e| format!("proof: {e:?}"))?;
            drop(pb);
            numerical_gradient::verify(&st, &proof).map_err(|e| format!("verification: {e:?}"))?;
        }
        "optimizer" => {
            let sb = read(&args[1], raw_optimizer::MAX_STATEMENT_BYTES)?;
            let pb = read(&args[2], raw_optimizer::MAX_PROOF_BYTES)?;
            let st = raw_optimizer::statement_from_bytes(&sb)
                .map_err(|e| format!("statement: {e:?}"))?;
            let proof =
                raw_optimizer::proof_from_bytes(&pb).map_err(|e| format!("proof: {e:?}"))?;
            drop(pb);
            raw_optimizer::verify(&st, &proof).map_err(|e| format!("verification: {e:?}"))?;
        }
        _ => return Err("unknown numerical proof schema".into()),
    }
    println!(
        "VERIFIED {}: declared provisional CPU relation; native GPU equivalence is not asserted",
        args[0]
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("REJECTED: {error}");
        process::exit(1);
    }
}
