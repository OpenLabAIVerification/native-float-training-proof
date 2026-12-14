//! Public run-evidence helpers. These never supply proof-verifier acceptance.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Component, Path},
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn atomic_json(path: &Path, value: &Value) -> Result<(), String> {
    let pending = path.with_extension("pending.json");
    let bytes = serde_json::to_vec_pretty(value).map_err(|_| "evidence encoding")?;
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&pending)
        .map_err(|_| "reserve pending evidence")?;
    use std::io::Write;
    file.write_all(&bytes)
        .map_err(|_| "write pending evidence")?;
    file.sync_all().map_err(|_| "sync pending evidence")?;
    fs::rename(pending, path).map_err(|_| "publish evidence".into())
}

pub fn failure(out: &Path, codec: &str, reason: &str, timeout: bool) -> Result<(), String> {
    atomic_json(
        &out.join("FAILURE.json"),
        &json!({"proof_codec":codec,
        "failed":true,"whole_chain_verified":false,"whole_stream_verified":false,
        "reason":reason,"timeout":timeout,"resume_allowed":false}),
    )
}

pub fn failure_with_options(
    out: &Path,
    options: zkml_reduction::private_training::tiny_transformer_package::codec::ProofOptions,
    reason: &str,
    timeout: bool,
) -> Result<(), String> {
    atomic_json(
        &out.join("FAILURE.json"),
        &options.receipt(json!({
            "failed":true,"whole_chain_verified":false,"whole_stream_verified":false,
            "reason":reason,"timeout":timeout,"resume_allowed":false
        })),
    )
}

pub fn finalize_manifest(out: &Path, name: &str, receipt: &Value) -> Result<(), String> {
    let path = out.join(name);
    if out.join("FAILURE.json").exists() {
        return Err("cannot finalize failed stream".into());
    }
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(&path).map_err(|_| "manifest read")?)
            .map_err(|_| "manifest JSON")?;
    if manifest.get("complete") == Some(&Value::Bool(true)) {
        return Err("manifest already finalized".into());
    }
    for field in ["proof_codec", "mask_profile"] {
        if let Some(expected) = manifest.get(field) {
            if receipt.get(field) != Some(expected) {
                return Err("final receipt proof configuration mismatch".into());
            }
        }
    }
    let chain = receipt.get("whole_chain_verified") == Some(&Value::Bool(true));
    let fresh = receipt.get("whole_stream_verified") == Some(&Value::Bool(true));
    if !(chain || fresh) {
        return Err("successful independent receipt required".into());
    }
    manifest["complete"] = json!(true);
    if chain {
        manifest["whole_chain_verified"] = json!(true);
    }
    if fresh {
        manifest["whole_stream_verified"] = json!(true);
    }
    manifest["completion_evidence"] = json!(
        "independent final receipt, EOF and successful verifier exit; producer exit is recorded separately by launcher"
    );
    manifest["final_receipt_canonical_json_sha256"] = json!(hex(&Sha256::digest(
        serde_json::to_vec(receipt).map_err(|_| "receipt JSON")?
    )));
    atomic_json(&path, &manifest)
}

/// The trusted local launcher obtains completeness from Cargo's top-level .d
/// files. This runtime check binds exact binaries and every listed source byte;
/// it cannot detect an omitted row in an attacker-authored inventory. Neither
/// this check nor the launcher is a cryptographic build attestation.
pub fn source_manifest(producer: &Path, verifier: &Path) -> Result<Value, String> {
    let path = std::env::var_os("TINY792_SOURCE_MANIFEST")
        .ok_or("use recorded-stream launcher: source closure missing")?;
    let root = std::env::var_os("TINY792_SOURCE_ROOT").ok_or("source repository root missing")?;
    load_source_manifest(Path::new(&path), Path::new(&root), producer, verifier)
}
fn load_source_manifest(
    path: &Path,
    root: &Path,
    producer: &Path,
    verifier: &Path,
) -> Result<Value, String> {
    if fs::metadata(path)
        .map_err(|_| "source manifest metadata")?
        .len()
        > 2 << 20
    {
        return Err("source manifest too large".into());
    }
    let value: Value = serde_json::from_slice(&fs::read(path).map_err(|_| "source manifest read")?)
        .map_err(|_| "source manifest JSON")?;
    if value["schema"] != "cargo-top-level-dep-info-source-closure-v1" {
        return Err("source closure schema".into());
    }
    let inputs = value["inputs"].as_array().ok_or("source closure inputs")?;
    if inputs.len() != 2 {
        return Err("source closure binary inventory".into());
    }
    for (role, binary) in [("producer", producer), ("verifier", verifier)] {
        let rows = inputs
            .iter()
            .filter(|v| v["role"] == role)
            .collect::<Vec<_>>();
        if rows.len() != 1
            || rows[0]["binary_sha256"]
                != hex(&Sha256::digest(
                    fs::read(binary).map_err(|_| "binary read")?,
                ))
        {
            return Err("source closure binary digest".into());
        }
    }
    let root = root.canonicalize().map_err(|_| "source root")?;
    let rows = value["files"].as_array().ok_or("source closure files")?;
    if rows.is_empty() {
        return Err("empty source closure".into());
    }
    let mut seen = std::collections::HashSet::new();
    for row in rows {
        let name = row["path"].as_str().ok_or("source path")?;
        if !seen.insert(name)
            || Path::new(name)
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err("source path inventory".into());
        }
        let file = root
            .join(name)
            .canonicalize()
            .map_err(|_| "source dependency missing")?;
        if !file.starts_with(&root) {
            return Err("source path escaped repository".into());
        }
        let bytes = fs::read(file).map_err(|_| "source dependency read")?;
        if row["bytes"].as_u64() != Some(bytes.len() as u64)
            || row["sha256"] != hex(&Sha256::digest(bytes))
        {
            return Err("source dependency changed after build inventory".into());
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn directory(label: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("tiny792-evidence-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        path
    }
    #[test]
    fn source_inventory_binds_binaries_and_exact_dependency_bytes() {
        let out = directory("source-closure");
        fs::write(out.join("producer"), b"p").unwrap();
        fs::write(out.join("verifier"), b"v").unwrap();
        fs::write(out.join("input.rs"), b"source").unwrap();
        let good = json!({"schema":"cargo-top-level-dep-info-source-closure-v1",
            "inputs":[{"role":"producer","binary_sha256":hex(&Sha256::digest(b"p"))},
                      {"role":"verifier","binary_sha256":hex(&Sha256::digest(b"v"))}],
            "files":[{"path":"input.rs","bytes":6,"sha256":hex(&Sha256::digest(b"source"))}]});
        let path = out.join("manifest.json");
        fs::write(&path, serde_json::to_vec(&good).unwrap()).unwrap();
        load_source_manifest(&path, &out, &out.join("producer"), &out.join("verifier")).unwrap();
        for bad in [
            {
                let mut v = good.clone();
                v["inputs"][0]["binary_sha256"] = json!("wrong");
                v
            },
            {
                let mut v = good.clone();
                v["files"][0]["path"] = json!("../input.rs");
                v
            },
            {
                let mut v = good.clone();
                v["files"][0]["sha256"] = json!("wrong");
                v
            },
            {
                let mut v = good.clone();
                v["files"] = json!([]);
                v
            },
            {
                let mut v = good.clone();
                v["files"]
                    .as_array_mut()
                    .unwrap()
                    .push(good["files"][0].clone());
                v
            },
        ] {
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(
                load_source_manifest(&path, &out, &out.join("producer"), &out.join("verifier"))
                    .is_err()
            );
        }
        fs::write(&path, serde_json::to_vec(&good).unwrap()).unwrap();
        fs::write(out.join("input.rs"), b"changed").unwrap();
        assert!(
            load_source_manifest(&path, &out, &out.join("producer"), &out.join("verifier"))
                .is_err()
        );
        fs::remove_dir_all(out).unwrap();
    }
    #[test]
    fn final_manifest_requires_success_and_preserves_failure() {
        let out = directory("finalize");
        fs::write(out.join("MANIFEST.json"), b"{\"complete\":false}").unwrap();
        assert!(
            finalize_manifest(
                &out,
                "MANIFEST.json",
                &json!({"whole_chain_verified":false})
            )
            .is_err()
        );
        finalize_manifest(&out, "MANIFEST.json", &json!({"whole_chain_verified":true})).unwrap();
        let v: Value =
            serde_json::from_slice(&fs::read(out.join("MANIFEST.json")).unwrap()).unwrap();
        assert_eq!(v["complete"], true);
        assert!(
            finalize_manifest(&out, "MANIFEST.json", &json!({"whole_chain_verified":true}))
                .is_err()
        );
        fs::remove_dir_all(out).unwrap();
        let out = directory("timeout");
        fs::write(out.join("MANIFEST.json"), b"{\"complete\":false}").unwrap();
        failure(&out, "legacy", "stage timeout", true).unwrap();
        assert!(
            finalize_manifest(&out, "MANIFEST.json", &json!({"whole_chain_verified":true}))
                .is_err()
        );
        let v: Value =
            serde_json::from_slice(&fs::read(out.join("FAILURE.json")).unwrap()).unwrap();
        assert_eq!(v["timeout"], true);
        assert_eq!(v["whole_chain_verified"], false);
        fs::remove_dir_all(out).unwrap();
    }
}

#[cfg(test)]
mod packed_evidence_tests {
    use super::*;
    use zkml_reduction::{
        adamw_logup_gkr::MaskProfile,
        private_training::tiny_transformer_package::codec::{ProofCodec, ProofOptions},
    };
    #[test]
    fn finalization_and_failure_markers_retain_exact_proof_configuration() {
        let out =
            std::env::temp_dir().join(format!("tiny792-packed-evidence-{}", std::process::id()));
        fs::create_dir(&out).unwrap();
        let selected = ProofOptions::new(ProofCodec::Compact, MaskProfile::PackedV1);
        let manifest = selected.receipt(json!({"complete":false}));
        fs::write(
            out.join("MANIFEST.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        for bad in [
            json!({"whole_chain_verified":true}),
            ProofOptions::new(ProofCodec::Compact, MaskProfile::SeparateV1)
                .receipt(json!({"whole_chain_verified":true})),
            ProofOptions::new(ProofCodec::Legacy, MaskProfile::PackedV1)
                .receipt(json!({"whole_chain_verified":true})),
        ] {
            assert!(finalize_manifest(&out, "MANIFEST.json", &bad).is_err());
        }
        finalize_manifest(
            &out,
            "MANIFEST.json",
            &selected.receipt(json!({"whole_chain_verified":true})),
        )
        .unwrap();
        let finished: Value =
            serde_json::from_slice(&fs::read(out.join("MANIFEST.json")).unwrap()).unwrap();
        assert_eq!(finished["complete"], true);
        assert_eq!(finished["mask_profile"], "packed-v1");
        failure_with_options(&out, selected, "bounded pilot stopped", false).unwrap();
        let failed: Value =
            serde_json::from_slice(&fs::read(out.join("FAILURE.json")).unwrap()).unwrap();
        assert_eq!(failed["mask_profile"], "packed-v1");
        assert_eq!(failed["proof_codec"], "compact-v4");
        assert_eq!(failed["whole_chain_verified"], false);
        fs::remove_dir_all(out).unwrap();
    }
}
