//! Witness-free verifier for the approved one-coordinate direct-SSA AdamW
//! development fixture. Public roots are caller-supplied claims: this binary
//! does not authenticate any training producer or claim stock-GPU equivalence.
use serde_json::Value;
use std::{fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::{
    adamw_logup_gkr as bytes, adamw_native_private_pcs as pcs, adamw_pcs_wire,
    adamw_ssa::{
        learning_rate_policy::LearningRatePolicy, native_optimizer::UpdatedProxyKind,
        private_recipe::LogicalTensorChunk,
    },
    adamw_ssa_gkr as kernels, adamw_ssa_handoff as shared, adamw_ssa_layout as layout,
    adamw_wire_logup as wiring,
    hash_pcs::LigeroCommitment,
};
type Result<T> = std::result::Result<T, String>;
const SCHEMA: &str = "ssa-adamw-component-v2";
/// The policy file is an independent verifier input, never implicitly approved
/// from the prover's metadata. This component CLI does not approve a whole run.
fn approved_policy(path: &Path) -> Result<LearningRatePolicy> {
    let v: Value = serde_json::from_slice(&read_bounded(path, 4096)?)
        .map_err(|e| format!("approved learning-rate policy: {e}"))?;
    if v["schema"] != "adamw-learning-rate-policy-v1" {
        return Err("unsupported approved learning-rate policy schema".into());
    }
    policy_bounds(&v["learning_rate_bounds"])
}
fn policy_bounds(v: &Value) -> Result<LearningRatePolicy> {
    let steps = v
        .as_array()
        .ok_or("two learning-rate bound pairs required")?;
    if steps.len() != 2 {
        return Err("two learning-rate bound pairs required".into());
    }
    let mut bounds = [[0u32; 2]; 2];
    for (step, pair) in steps.iter().enumerate() {
        let pair = pair.as_array().ok_or("learning-rate bound pair")?;
        if pair.len() != 2 {
            return Err("learning-rate bound pair".into());
        }
        for (end, value) in pair.iter().enumerate() {
            bounds[step][end] = u32::try_from(value.as_u64().ok_or("raw FP32 bound encoding")?)
                .map_err(|_| "raw FP32 bound encoding")?;
        }
    }
    LearningRatePolicy::new(bounds).map_err(|_| "invalid approved learning-rate bounds".into())
}
fn check_metadata_policy(public: &Value, expected: LearningRatePolicy) -> Result<()> {
    if policy_bounds(&public["learning_rate_bounds"])? != expected
        || word(&public["learning_rate_policy_sha256"])? != expected.digest()
    {
        return Err(
            "proof metadata does not match the independently approved learning-rate policy".into(),
        );
    }
    Ok(())
}
fn read_bounded(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let n = f.metadata().map_err(|e| e.to_string())?.len();
    if n > maximum as u64 {
        return Err(format!("{} exceeds file-size limit", path.display()));
    }
    let mut b = Vec::with_capacity((n as usize).min(1 << 20));
    f.take(maximum as u64 + 1)
        .read_to_end(&mut b)
        .map_err(|e| e.to_string())?;
    if b.len() > maximum {
        return Err("file-size limit".into());
    }
    Ok(b)
}
fn word(v: &Value) -> Result<[u8; 32]> {
    let s = v.as_str().ok_or("expected canonical lowercase hex")?;
    if s.len() != 64
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("expected canonical lowercase 32-byte hex".into());
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
    }
    Ok(out)
}
fn root(v: &Value, variables: usize) -> Result<pcs::Root> {
    if v["variables"] != variables || v["hide"] != true {
        return Err("root geometry/hiding policy".into());
    }
    let r = pcs::Root {
        variables,
        commitment: LigeroCommitment::with_hiding(word(&v["root"])?, true),
    };
    pcs::geometry(&r).map_err(|e| format!("root geometry: {e:?}"))?;
    Ok(r)
}
fn fixture(v: &Value) -> Result<(UpdatedProxyKind, &'static str, [u8; 32], [u8; 32], [u8; 32])> {
    if v["schema"] != SCHEMA || v["parameters"] != 1 || v["updates"] != 2 || v["local_len"] != 1 {
        return Err("unsupported direct-SSA development schema/shape".into());
    }
    let (kind, label) = match v["case"].as_str() {
        Some("matrix-fp8") => (UpdatedProxyKind::RepoFp8, "matrix-fp8"),
        Some("gain-f20") => (UpdatedProxyKind::GainF20Rne, "gain-f20"),
        _ => return Err("unsupported development case".into()),
    };
    let logical = v["logical_tensor_len"]
        .as_u64()
        .ok_or("logical tensor length")?;
    let offset = v["global_offset"].as_u64().ok_or("global offset")?;
    if logical == 0 || logical > (1 << 20) || offset >= logical {
        return Err("bounded logical tensor/chunk".into());
    }
    let parameter = v["parameter"].as_str().ok_or("parameter identity")?;
    if parameter.is_empty()
        || parameter.len() > 128
        || !parameter.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err("parameter identity".into());
    }
    let (run, profile, digest) = (
        word(&v["run"])?,
        word(&v["profile"])?,
        word(&v["recipe_commitment"])?,
    );
    if run != [2; 32] || profile != [3; 32] {
        return Err("not the pinned development run/profile".into());
    }
    Ok((kind, label, run, profile, digest))
}
fn verify_folder(path: &Path, lr_policy: LearningRatePolicy) -> Result<Value> {
    let started = Instant::now();
    let public: Value = serde_json::from_slice(&read_bounded(&path.join("metadata.json"), 65536)?)
        .map_err(|e| format!("metadata: {e}"))?;
    let (kind, label, run, profile, digest) = fixture(&public)?;
    check_metadata_policy(&public, lr_policy)?;
    let chunk = LogicalTensorChunk {
        logical_tensor_len: public["logical_tensor_len"].as_u64().unwrap() as usize,
        global_offset: public["global_offset"].as_u64().unwrap() as usize,
    };
    let parameter = public["parameter"].as_str().unwrap();
    let policy =
        shared::ApprovedAdamw::new(parameter, 1, chunk, kind, run, profile, digest, lr_policy)
            .map_err(|e| format!("approved policy: {e:?}"))?;
    let expected = policy
        .rebuild()
        .map_err(|e| format!("approved template: {e:?}"))?;
    let program = &expected.program;
    let l = &expected.layout;
    let targets = public["targets"].as_array().ok_or("missing target roots")?;
    if targets.len() != 15 || targets.len() != l.slots.len() {
        return Err("target root count".into());
    }
    let targets = targets
        .iter()
        .zip(&l.slots)
        .map(|(v, g)| {
            if v["role"] != g.role {
                return Err("target role/order".into());
            }
            let n = g
                .source_indices
                .len()
                .max(1 << pcs::MIN_VARIABLES)
                .next_power_of_two()
                .trailing_zeros() as usize;
            root(v, n)
        })
        .collect::<Result<Vec<_>>>()?;
    let ports = root(&public["ports"], l.variables)?;
    let statement = kernels::statement_from_bytes(
        program,
        &read_bounded(&path.join("statement.bin"), pcs::MAX_CONTEXT + 160)?,
    )
    .map_err(|e| format!("statement decoding: {e:?}"))?;
    let arithmetic = kernels::from_bytes(
        program,
        &read_bounded(&path.join("arithmetic.bin"), kernels::MAX_PROOF_BYTES)?,
    )
    .map_err(|e| format!("arithmetic decoding: {e:?}"))?;
    let wire_reads = wiring::from_bytes(&read_bounded(
        &path.join("wire_reads.bin"),
        wiring::MAX_PROOF_BYTES,
    )?)
    .map_err(|e| format!("wire-read decoding: {e:?}"))?;
    let port_reads = wiring::from_bytes(&read_bounded(
        &path.join("port_reads.bin"),
        wiring::MAX_PROOF_BYTES,
    )?)
    .map_err(|e| format!("port-read decoding: {e:?}"))?;
    let join = adamw_pcs_wire::joint_from_bytes(
        &read_bounded(&path.join("join.bin"), adamw_pcs_wire::MAX_PACKET_BYTES)?,
        layout::joint_root_count(&l),
    )
    .map_err(|e| format!("boundary join decoding: {e:?}"))?;
    let bytes = bytes::from_bytes(&read_bounded(
        &path.join("bytes.bin"),
        bytes::MAX_PROOF_BYTES,
    )?)
    .map_err(|e| format!("byte-membership decoding: {e:?}"))?;
    let packet = shared::Proof {
        statement,
        arithmetic,
        ports,
        wire_reads,
        port_reads,
        join,
        bytes,
    };
    let verification = Instant::now();
    shared::verify_adamw(&policy, &targets, &packet)
        .map_err(|e| format!("complete SSA verification: {e:?}"))?;
    Ok(serde_json::json!({
        "schema":"ssa-adamw-independent-verification-v2","accepted":true,"case":label,"parameters":1,"updates":2,"boundary_groups":15,
        "linear_gates":program.linear.len(),"multiplication_gates":program.mul.len(),"wires":program.wires,"byte_queries":program.byte_queries.len(),
        "verification_seconds":verification.elapsed().as_secs_f64(),"read_compile_decode_verify_seconds":started.elapsed().as_secs_f64(),
        "direct_typed_ssa":true,"r1cs_used":false,"masked_native_arithmetic_verified":true,"private_indexed_wire_reads_verified":true,
        "private_boundary_reads_verified":true,"boundary_commitment_join_verified":true,"private_byte_logup_gkr_verified":true,
        "raw_fp32_masters_without_f40":true,"training_provenance_verified":false,"stock_gpu_equivalence_verified":false,
        "learning_rate_policy_verified":true,"learning_rate_policy_source":"independent --policy input; expected bounds, not proof metadata approval",
        "learning_rate_bounds":lr_policy.bounds(),"learning_rate_policy_sha256":public["learning_rate_policy_sha256"],
        "actual_learning_rates_private":true,"learning_or_weight_change_guaranteed":false,
        "statement_policy":"pinned one-coordinate development component; caller-supplied boundary roots",
        "privacy_status":"conditional native PCS/masked-sumcheck/ROM composition; complete external cryptographic sign-off remains open"
    }))
}
pub fn main() {
    let mut paths = Vec::new();
    let mut expect_reject = false;
    let mut policy_path = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        if a == "--expect-reject" {
            if expect_reject {
                eprintln!("duplicate --expect-reject");
                std::process::exit(2);
            }
            expect_reject = true;
        } else if a == "--policy" {
            if policy_path.is_some() {
                eprintln!("duplicate --policy");
                std::process::exit(2);
            }
            policy_path = args.next();
            if policy_path.is_none() {
                eprintln!("--policy requires an independently approved JSON file");
                std::process::exit(2);
            }
        } else if a.to_string_lossy().starts_with("--") {
            eprintln!("unknown option");
            std::process::exit(2);
        } else {
            paths.push(a);
        }
    }
    if paths.len() != 1 || policy_path.is_none() {
        eprintln!(
            "usage: native_adamw_component_verify COMPONENT_FOLDER --policy APPROVED_POLICY.json [--expect-reject] (alias: ssa_adamw_verify)"
        );
        std::process::exit(2);
    }
    let result = approved_policy(Path::new(policy_path.as_ref().unwrap()))
        .and_then(|policy| verify_folder(Path::new(&paths[0]), policy));
    let accepted = result.is_ok();
    let expected = accepted != expect_reject;
    let mut report = match result {
        Ok(v) => v,
        Err(error) => {
            serde_json::json!({"schema":"ssa-adamw-independent-verification-v2","accepted":false,"error":error,"training_provenance_verified":false,"stock_gpu_equivalence_verified":false})
        }
    };
    report["expected_rejection"] = Value::Bool(expect_reject);
    report["expected_outcome"] = Value::Bool(expected);
    println!("{}", serde_json::to_string(&report).expect("public report"));
    if !expected {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn policy_decoder_rejects_missing_malformed_and_invalid_fp32_bounds() {
        for v in [
            serde_json::json!(null),
            serde_json::json!([]),
            serde_json::json!([[1, 2]]),
            serde_json::json!([[1, 2], [1]]),
            serde_json::json!([[0, 2], [1, 2]]),
            serde_json::json!([[-1, 2], [1, 2]]),
            serde_json::json!([[1.5, 2], [1, 2]]),
            serde_json::json!([["1", 2], [1, 2]]),
            serde_json::json!([[4294967296u64, 4294967296u64], [1, 2]]),
            serde_json::json!([[0x7f800000u32, 0x7f800000u32], [1, 2]]),
        ] {
            assert!(policy_bounds(&v).is_err());
        }
        assert!(policy_bounds(&serde_json::json!([[1, 2], [3, 4]])).is_ok());
    }
    #[test]
    fn proof_metadata_cannot_approve_or_relabel_a_more_permissive_policy() {
        let expected = LearningRatePolicy::new([[0x39800000, 0x3b800000]; 2]).unwrap();
        let hex = |word: &[u8]| word.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let mut v = serde_json::json!({"learning_rate_bounds":expected.bounds(),
            "learning_rate_policy_sha256":hex(&expected.digest())});
        check_metadata_policy(&v, expected).unwrap();
        v["learning_rate_bounds"] =
            serde_json::json!(LearningRatePolicy::mathematical_domain_controls().bounds());
        assert!(check_metadata_policy(&v, expected).is_err());
        v["learning_rate_policy_sha256"] = serde_json::json!(hex(
            &LearningRatePolicy::mathematical_domain_controls().digest()
        ));
        assert!(check_metadata_policy(&v, expected).is_err());
        v["learning_rate_bounds"] = serde_json::json!(expected.bounds());
        assert!(check_metadata_policy(&v, expected).is_err());
        assert!(check_metadata_policy(&serde_json::json!({}), expected).is_err());
    }
}
