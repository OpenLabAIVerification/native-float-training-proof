//! Independent actual-byte Reader for one fixed private numerical pilot.
//! EXPECTED comes from the trusted recorder; the proof selects no Graph/Program.
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io::Read,
    path::Path,
};
use zkml_reduction::private_training::{
    deepseek_private_numerical_pilot as pilots,
    deepseek_trace_binding::{
        self as common,
        coordinator::{stream_io, streaming},
    },
};

const MAX_EXPECTED_BYTES: u64 = 4u64 << 20;
const MAX_PROOF_BYTES: u64 = 1u64 << 30;
#[cfg(target_os = "macos")]
const SAFE_FLAGS: i32 = 0x100 | 4;
#[cfg(target_os = "linux")]
const SAFE_FLAGS: i32 = 0x20000 | 0x800;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
compile_error!("private pilot verifier supports reviewed macOS/Linux file rules only");

fn open(path: &Path, cap: u64, private: bool) -> Result<File, String> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(SAFE_FLAGS)
        .open(path)
        .map_err(|_| "private pilot Reader safe open")?;
    let m = file
        .metadata()
        .map_err(|_| "private pilot Reader file metadata")?;
    // SAFETY: geteuid has no arguments and does not access caller memory.
    let uid = unsafe { geteuid() };
    if !m.is_file()
        || m.len() > cap
        || m.nlink() != 1
        || (private && (m.uid() != uid || m.mode() & 0o777 != 0o600))
        || (!private && (m.uid() != 0 && m.uid() != uid || m.mode() & 0o022 != 0))
    {
        return Err("private pilot Reader file policy/cap".into());
    }
    Ok(file)
}

fn mode(args: &[OsString]) -> Result<bool, String> {
    match args {
        [_, second] => Ok(second == "--plan"),
        _ => Err("private pilot Reader requires EXPECTED PROOF or EXPECTED --plan".into()),
    }
}

fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let plan_only = mode(&args)?;
    let mut bytes = Vec::new();
    open(Path::new(&args[0]), MAX_EXPECTED_BYTES, false)?
        .take(MAX_EXPECTED_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "private pilot Reader expected read")?;
    if bytes.len() as u64 > MAX_EXPECTED_BYTES {
        return Err("private pilot Reader expected byte cap".into());
    }
    let expected: Value =
        serde_json::from_slice(&bytes).map_err(|_| "private pilot Reader expected JSON")?;
    let pilot = pilots::from_expected(&expected)?;
    let schedule = pilot.statement.schedule()?;
    let preflight = streaming::admit(
        &pilot.statement,
        &schedule,
        &streaming::Limits {
            max_total_bytes: MAX_PROOF_BYTES,
            max_events: 128,
        },
    )?;
    let expected_digest = common::sha(&common::canonical(&expected)?);
    if plan_only {
        println!(
            "{}",
            json!({"schema":"tiny792-private-bounded-numerical-pilot-plan-v1",
            "planning_only":true,"metadata":pilot.metadata,"approved_expected_sha256":expected_digest,
            "events":preflight.events,"maximum_frame_bytes":preflight.maximum_frame_bytes,
            "total_stream_byte_upper_bound":preflight.total_bound,
            "partial_relation_verified":false,"whole_training_verified":false,
            "end_to_end_zero_knowledge_claim":false})
        );
        return Ok(());
    }
    let file = open(Path::new(&args[1]), MAX_PROOF_BYTES, true)?;
    let proof_bytes = file
        .metadata()
        .map_err(|_| "private pilot Reader proof size")?
        .len();
    if proof_bytes == 0 {
        return Err("private pilot Reader empty proof".into());
    }
    let s = &pilot.statement;
    let receipt = stream_io::verify_reader(s, file)?;
    if receipt["verified"] != true
        || receipt["actual_stream_bytes_verified"] != true
        || receipt["proof_bytes"] != proof_bytes
        || receipt["events_verified"] != preflight.events
        || receipt["arithmetic_packets_verified"] != s.plan.parts.len()
        || receipt["anchors_verified"] != s.anchors.len()
    {
        return Err("private pilot Reader incomplete actual-byte receipt".into());
    }
    println!(
        "{}",
        json!({"schema":"tiny792-private-bounded-numerical-pilot-reader-result-v1",
        "scope":"one-fixed-partial-numerical-relation-against-original-registration-roots",
        "partial_relation_only":true,"partial_relation_verified":true,
        "independent_verification":true,"actual_stream_bytes_verified":true,
        "physical_EOF_verified":true,"metadata":pilot.metadata,
        "approved_expected_sha256":expected_digest,"proof_bytes":proof_bytes,
        "proof_sha256":receipt["proof_sha256"],"events_verified":receipt["events_verified"],
        "arithmetic_packets_verified":s.plan.parts.len(),"anchors_verified":s.anchors.len(),
        "whole_training_verified":false,"full_step_verified":false,"whole_chain_verified":false,
        "all_trace_verified":false,"end_to_end_zero_knowledge_claim":false})
    );
    Ok(())
}

fn main() {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let public_plan = mode(&args) == Ok(true);
    if let Err(error) = run() {
        if public_plan {
            // Planning reads public geometry/history only, never proof bytes
            // or private words. Keep admission failures reviewable before
            // opening any original commitment. Proof errors stay redacted.
            eprintln!("bounded private numerical pilot plan rejected: {error}");
        } else {
            eprintln!("bounded private numerical pilot verification rejected");
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(xs: &[&str]) -> Vec<OsString> {
        xs.iter().map(OsString::from).collect()
    }
    #[test]
    fn planning_requires_explicit_exact_two_argument_mode() {
        assert!(mode(&args(&["expected", "--plan"])).unwrap());
        assert!(!mode(&args(&["expected", "proof"])).unwrap());
        assert!(mode(&args(&[])).is_err());
        assert!(mode(&args(&["expected"])).is_err());
        assert!(mode(&args(&["expected", "proof", "--plan"])).is_err());
    }
}
