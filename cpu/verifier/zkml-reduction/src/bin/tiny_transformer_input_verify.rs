//! Verifier-only replay of one approved tiny-transformer input component.
//! The statement file is the auditor's independently approved expected context;
//! it is not extracted from the proof. Acceptance is never a whole-model claim.
use std::{fs::File, io::Read, path::Path};
use zkml_reduction::private_training::{
    argument, tiny_transformer as tiny,
    tiny_transformer_inputs::{self as input, Component},
};

fn bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() > limit {
        return Err("input exceeds canonical byte budget".into());
    }
    Ok(bytes)
}

fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: tiny_transformer_input_verify COMPONENT EXPECTED_STATEMENT PROOF; COMPONENT = tokens | fresh-optimizer | fresh-fp8:0..7 | training-key".into());
    }
    let name = args[0].to_str().ok_or("component must be UTF-8")?;
    let component = match name {
        "tokens" => Component::TokenBinding,
        "fresh-optimizer" => Component::FreshOptimizer,
        "training-key" => Component::TrainingKeySplit,
        name if name.starts_with("fresh-fp8:") => {
            let module = name[10..].parse::<u8>().map_err(|_| "FP8 module index")?;
            if module >= 8 {
                return Err("FP8 module index".into());
            }
            Component::FreshFp8(module)
        }
        _ => return Err("unknown approved input component".into()),
    };
    let statement_bytes = bounded(
        Path::new(&args[1]),
        zkml_verifier::tiny_transformer::MAX_STATEMENT_BYTES,
    )?;
    let statement = tiny::Statement::from_bytes(&statement_bytes)
        .map_err(|error| format!("expected statement: {error:?}"))?;
    tiny::validate_statement(&statement).map_err(|error| format!("profile: {error:?}"))?;
    let bytes = bounded(Path::new(&args[2]), argument::MAX_PROOF_BYTES)?;
    let proof = argument::proof_from_bytes(&bytes).map_err(|error| format!("decode: {error:?}"))?;
    input::verify(&statement, component, &proof)
        .map_err(|error| format!("component verification: {error:?}"))?;
    println!(
        "{}",
        serde_json::json!({
            "accepted_component": name,
            "proof_bytes": bytes.len(),
            "whole_transformer": "not verified by this component command"
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Rejected: {error}");
        std::process::exit(1);
    }
}
