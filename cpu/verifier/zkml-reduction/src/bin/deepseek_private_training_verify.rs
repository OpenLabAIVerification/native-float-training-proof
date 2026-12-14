//! Independent private126 verifier. EXPECTED is the verifier's own approved
//! recorder history; the proof supplies no expected Program or acceptance flag.
//! Use '-' for a streamed proof and close the input: physical EOF is mandatory.
use serde_json::{Value, json};
use std::{
    fs::OpenOptions,
    io::{self, Read},
    path::Path,
};
use zkml_reduction::private_training::deepseek_private_training_stream as training;

#[cfg(target_os = "macos")]
const SAFE_FLAGS: i32 = 0x100 | 4;
#[cfg(target_os = "linux")]
const SAFE_FLAGS: i32 = 0x20000 | 0x800;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
compile_error!("private training verifier safe files support reviewed macOS/Linux flags only");
fn regular(path: &Path, cap: u64) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(SAFE_FLAGS)
        .open(path)
        .map_err(|_| "private training verifier safe file open")?;
    let metadata = file
        .metadata()
        .map_err(|_| "private training verifier file metadata")?;
    if !metadata.is_file() || metadata.len() > cap {
        return Err("private training verifier regular-file cap".into());
    }
    Ok(file)
}
fn expected(path: &Path) -> Result<Value, String> {
    let mut raw = Vec::new();
    regular(path, 4 << 20)?
        .take((4 << 20) + 1)
        .read_to_end(&mut raw)
        .map_err(|_| "private training expected read")?;
    if raw.len() > 4 << 20 {
        return Err("private training expected cap".into());
    }
    serde_json::from_slice(&raw).map_err(|_| "private training expected JSON".into())
}
fn run() -> Result<(), String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .map_err(|_| "private training verifier four-worker pool")?;
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err("usage: deepseek_private_training_verify APPROVED_EXPECTED.json PROOF_OR_DASH_OR_--plan".into());
    }
    let approved = expected(Path::new(&args[0]))?;
    if args[1] == "--plan" {
        println!("{}", training::planning_report(&approved)?);
        return Ok(());
    }
    let receipt = if args[1] == "-" {
        training::verify_reader(&approved, io::stdin().lock())?
    } else {
        training::verify_reader(
            &approved,
            regular(Path::new(&args[1]), training::MAX_STREAM_BYTES)?,
        )?
    };
    // Avoid materializing/printing hundreds of MiB of public audit lists. The
    // complete native audit already ran inside the actual-byte Reader. This is
    // a bounded summary of its result, not an independently accepted receipt.
    println!(
        "{}",
        json!({"schema":"tiny792-private126-required-training-reader-summary-v1","scope":receipt["scope"],"relation_id":receipt["relation_id"],"expected_sha256":receipt["expected_sha256"],"graph_sha256":receipt["graph_sha256"],"plan_sha256":receipt["plan_sha256"],"proof_sha256":receipt["proof_sha256"],"proof_bytes":receipt["proof_bytes"],"required_components":126,"required_interfaces_closed":receipt["required_interfaces_closed"],"events_verified":receipt["events_verified"],"arithmetic_packets_verified":receipt["arithmetic_packets_verified"],"anchors_verified":receipt["anchors_verified"],"opening_charge_items":receipt["opening_charges"].as_array().ok_or("private complete opening audit")?.len(),"auxiliary_digest_items":receipt["auxiliary_digests"].as_array().ok_or("private complete auxiliary audit")?.len(),"reserved_digest_items":receipt["reserved_digests"].as_array().ok_or("private complete reserved audit")?.len(),"audit_bounds":receipt["audit_bounds"],"independent_verification":true,"actual_stream_bytes_verified":true,"physical_EOF_verified":true,"declared_training_relation_verified":true,"whole_training_verified":true,"full_step_verified":true,"whole_chain_verified":true,"all_trace_verified":false,"raw_code_and_i64_capture_bridge_verified":false,"seed_to_w0_verified":false,"end_to_end_zero_knowledge_claim":false})
    );
    Ok(())
}
fn main() {
    if let Err(reason) = run() {
        // --plan never reads a proof or private witness map. Its diagnostics
        // are fixed-policy/public-control census failures, needed to review
        // admission before registration/training. Proof errors stay redacted.
        if std::env::args_os().nth(2).is_some_and(|a| a == "--plan") {
            eprintln!("public private126 plan rejected: {reason}");
        } else {
            eprintln!("complete private training verification rejected");
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn regular_file_reader_rejects_links_fifo_and_oversize() {
        use std::os::unix::fs::symlink;
        use std::{
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };
        let root = std::env::temp_dir().join(format!(
            "private-full-reader-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let file = root.join("public-synthetic");
        fs::write(&file, b"{}").unwrap();
        assert!(regular(&file, 2).is_ok());
        assert!(regular(&file, 1).is_err());
        let link = root.join("link");
        symlink(&file, &link).unwrap();
        assert!(regular(&link, 100).is_err());
        assert!(regular(&root, 100).is_err());
        let fifo = root.join("fifo");
        let result = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(result.success());
        assert!(regular(&fifo, 100).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
