//! Private numerical/structural check, never cryptographic training acceptance.
//! Expected authority is supplied from the independent recorder; private words
//! remain prover-side. Output contains counts/public Program geometry only.
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::OpenOptions,
    io::Read,
    path::Path,
};
use zkml_reduction::private_training::{
    deepseek_private_registration::{self as registry, RegistryAuthority},
    deepseek_private_training as factory,
    deepseek_trace_binding::{self as common, coordinator::streaming::Limits},
    tiny_transformer_layout::Shape,
};
#[cfg(target_os = "macos")]
const SAFE_FLAGS: i32 = 0x100 | 4;
#[cfg(target_os = "linux")]
const SAFE_FLAGS: i32 = 0x20000 | 0x800;

fn all_packets_requested(args: &[OsString]) -> Result<bool, String> {
    match args {
        [_, _] => Ok(false),
        [_, private, flag] if private != "--metadata" && flag == "--all-packets" => Ok(true),
        _ => Err("private training checker requires EXPECTED PRIVATE_MESSAGES [--all-packets], or EXPECTED --metadata".into()),
    }
}

fn report_progress(completed: usize, total: usize) -> bool {
    let stride = total.div_ceil(32).max(1);
    completed == 0 || completed == total || completed % stride == 0
}
fn read(path: &Path, cap: usize, private: bool) -> Result<Value, String> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(SAFE_FLAGS)
        .open(path)
        .map_err(|_| "private training input safe open")?;
    let m = f
        .metadata()
        .map_err(|_| "private training input metadata")?;
    if !m.is_file()
        || m.len() > cap as u64
        || private && (m.mode() & 0o777 != 0o600 || m.nlink() != 1)
    {
        return Err("private training input policy/cap".into());
    }
    let mut raw = Vec::new();
    f.take(cap as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|_| "private training input read")?;
    if raw.len() > cap {
        return Err("private training input cap".into());
    }
    serde_json::from_slice(&raw).map_err(|_| "private training input JSON".into())
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let all_packets = all_packets_requested(&args)?;
    let expected = read(Path::new(&args[0]), 4 << 20, false)?;
    let a = &expected["authority"];
    registry::exact(a, &["registration_digest", "record_digests"])?;
    let text = |v: &Value| {
        v.as_str()
            .map(str::to_owned)
            .ok_or_else(|| "private training approved digest".to_owned())
    };
    let pins = a["record_digests"]
        .as_array()
        .ok_or("private training approved records")?
        .iter()
        .map(text)
        .collect::<Result<Vec<_>, _>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        &text(&a["registration_digest"])?,
        &pins,
    )?;
    let accepted =
        registry::accepted_run(&authority, &expected["registration"], &expected["records"])?;
    let limits = Limits {
        max_total_bytes: 1 << 41,
        max_events: 1 << 20,
    };
    if args[1] == "--metadata" {
        let prepared = factory::components(&accepted, limits)?;
        let mut parts = Vec::new();
        for (id, s) in &prepared.items {
            let n = s.plan.parts.len();
            for part in BTreeSet::from([0, n / 2, n - 1]) {
                let (c, ports) = s.compile_packet(part, &s.controls)?;
                c.check()
                    .map_err(|_| "private factory public control constraints")?;
                let shape = Shape::of(&c.program);
                parts.push(json!({"component":id,"part":part,"ports":ports.len(),"shape":{"wires":shape.wires,"linear":shape.linear,"mul":shape.mul,"bytes":shape.bytes},"Program_sha256":c.program.digest().iter().map(|b|format!("{b:02x}")).collect::<String>()}));
            }
        }
        println!(
            "{}",
            json!({"schema":"tiny792-private126-public-component-census-v1","metadata_only":true,"component_census":prepared.census,"coverage":prepared.coverage,"public_control_packet_samples":parts,"whole_training_verified":false,"full_chain_run":false})
        );
        return Ok(());
    }
    let private = read(Path::new(&args[1]), 64 << 20, true)?;
    registry::exact(&private, &["schema", "roots"])?;
    if private["schema"] != "tiny792-private-root-messages-v1" {
        return Err("private training root map schema".into());
    }
    let raw = private["roots"]
        .as_object()
        .ok_or("private training root map")?;
    if raw.len() != 43 {
        return Err("private training exact43 original inventory".into());
    }
    let mut words = BTreeMap::new();
    for (root, row) in raw {
        common::unhex(root)?;
        let row = row.as_array().ok_or("private training raw words")?;
        if row.len() != 16384 {
            return Err("private training original message geometry".into());
        }
        words.insert(
            root.clone(),
            row.iter()
                .map(|w| {
                    u32::try_from(w.as_u64().ok_or("private training raw u32")?)
                        .map_err(|_| "private training raw u32 range".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let bundle = factory::build(&accepted, limits)?;
    let actual = bundle
        .statement
        .originals
        .iter()
        .map(|o| {
            let root = common::root_json(&o.root);
            words
                .get(
                    root["root"]
                        .as_str()
                        .ok_or("private training root encoding")?,
                )
                .cloned()
                .ok_or_else(|| "private training required original absent".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let numeric = if all_packets {
        bundle.check_original_words_all_packets(&actual, &mut |completed, total| {
            if report_progress(completed, total) {
                eprintln!("private numerical all-packets {completed}/{total}");
            }
        })?
    } else {
        bundle.check_original_words(&actual)?
    };
    println!(
        "{}",
        json!({"schema":"tiny792-private126-bound-numerical-result-v1","numerical":numeric,"component_census":bundle.component_census,"coverage":bundle.coverage,"whole_training_verified":false,"full_chain_run":false,"end_to_end_zero_knowledge_claim":false})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }
    #[test]
    fn exhaustive_check_is_explicit_and_metadata_cannot_claim_it() {
        assert!(!all_packets_requested(&args(&["expected", "private"])).unwrap());
        assert!(!all_packets_requested(&args(&["expected", "--metadata"])).unwrap());
        assert!(all_packets_requested(&args(&["expected", "private", "--all-packets"])).unwrap());
        for invalid in [
            vec![],
            vec!["expected"],
            vec!["expected", "private", "--unknown"],
            vec!["expected", "--metadata", "--all-packets"],
            vec!["expected", "private", "--all-packets", "--all-packets"],
        ] {
            assert!(all_packets_requested(&args(&invalid)).is_err());
        }
    }
    #[test]
    fn progress_is_bounded_and_includes_start_and_finish() {
        for total in [0, 1, 2, 31, 32, 33, 9952, 65536] {
            let points = (0..=total)
                .filter(|&done| report_progress(done, total))
                .collect::<Vec<_>>();
            assert!(points.len() <= 34);
            assert_eq!(points.first(), Some(&0));
            assert_eq!(points.last(), Some(&total));
        }
    }
}
fn main() {
    if run().is_err() {
        eprintln!("private complete numerical/metadata check rejected");
        std::process::exit(1);
    }
}
