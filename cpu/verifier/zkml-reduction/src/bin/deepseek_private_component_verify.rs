//! Bounded actual-byte verifier, with no access to prover allocation handles.
//! The expected file is supplied by the verifier from its own recorder history.
use std::{fs::OpenOptions, io::Read, path::Path};
use serde_json::{json, Value};
use zkml_reduction::private_training::{
    deepseek_private_data::bindings::{self as data, Check},
    deepseek_private_registration::{self as registry, RegistryAuthority},
    deepseek_private_state::bindings::PrivateStateBindings,
    deepseek_trace_binding::{self as common, coordinator::{stream_io, streaming::Limits}},
};

#[cfg(target_os = "macos")]
const SAFE_READ_FLAGS: i32 = 0x100 | 4;
#[cfg(target_os = "linux")]
const SAFE_READ_FLAGS: i32 = 0x20000 | 0x800;

fn open(path: &Path, cap: u64) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = OpenOptions::new().read(true).custom_flags(SAFE_READ_FLAGS).open(path)
        .map_err(|_| "bounded verifier file open")?;
    let m = file.metadata().map_err(|_| "bounded verifier metadata")?;
    if !m.is_file() || m.len() > cap { return Err("bounded verifier regular-file cap".into()); }
    Ok(file)
}
fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v[key].as_str().ok_or_else(|| "bounded verifier expected field".into())
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 { return Err("bounded verifier requires approved expected and proof files".into()); }
    let mut bytes = Vec::new();
    open(Path::new(&args[0]), 4 << 20)?.take((4 << 20) + 1).read_to_end(&mut bytes)
        .map_err(|_| "bounded verifier expected read")?;
    if bytes.len() > 4 << 20 { return Err("bounded verifier expected cap".into()); }
    let expected: Value = serde_json::from_slice(&bytes).map_err(|_| "bounded verifier expected JSON")?;
    let family = text(&expected, "family")?;
    let selector = match family { "state" => "component", "dataset" => "check", _ => return Err("bounded verifier family".into()) };
    registry::exact(&expected, &["schema", "authority", "registration", "records", "whole_training_verified", "end_to_end_zero_knowledge_claim", "family", selector, "limits"])?;
    if expected["schema"] != "tiny792-private-approved-history-v1"
        || expected["whole_training_verified"] != false || expected["end_to_end_zero_knowledge_claim"] != false
        || expected["limits"] != json!({"max_total_bytes":8u64 << 30,"max_events":128}) {
        return Err("bounded verifier expected claim scope".into());
    }
    let a = &expected["authority"];
    registry::exact(a, &["registration_digest", "record_digests"])?;
    let pins = a["record_digests"].as_array().ok_or("bounded verifier authority")?.iter()
        .map(|v| v.as_str().map(str::to_owned).ok_or_else(|| "bounded verifier record pin".to_owned()))
        .collect::<Result<Vec<_>, _>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(text(a, "registration_digest")?, &pins)?;
    let accepted = registry::accepted_run(&authority, &expected["registration"], &expected["records"])?;
    let limits = Limits { max_total_bytes: 8 << 30, max_events: 128 };
    let selected = text(&expected, selector)?;
    let statement = match family {
        "state" => {
            if !["private-state.initialization", "private-state.counters.step1", "private-state.counters.step2",
                "private-state.lr.step1", "private-state.lr.step2", "private-state.rng.step1", "private-state.rng.step2"].contains(&selected) {
                return Err("bounded verifier state selection".into());
            }
            PrivateStateBindings::from_accepted(&accepted)?.statement(selected, limits)?
        }
        "dataset" => {
            let check = match selected { "first-byte-octal" => Check::FirstByteOctalPilot, "loader" => Check::LoaderPilot,
                _ => return Err("bounded verifier dataset selection".into()) };
            data::statement(&accepted, check, limits)?.statement
        }
        _ => unreachable!(),
    };
    let file = open(Path::new(&args[1]), 8 << 30)?;
    let proof_bytes = file.metadata().map_err(|_| "bounded verifier proof metadata")?.len();
    let receipt = stream_io::verify_reader(&statement, file)?;
    println!("{}", json!({"schema":"tiny792-private-component-reader-result-v1", "family":family,
        "selector":selected, "proof_bytes":proof_bytes, "component_verified":true, "reader_receipt":receipt,
        "approved_history_digest":common::sha(&common::canonical(&expected)?),
        "whole_training_verified":false, "end_to_end_zero_knowledge_claim":false}));
    Ok(())
}
fn main() {
    if run().is_err() {
        eprintln!("bounded private component verification rejected");
        std::process::exit(1);
    }
}
