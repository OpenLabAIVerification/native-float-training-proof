//! Public-only replay of one metadata argument and four neutral PCS openings.
//! Authenticate EXPECTED.statement independently. This verifies metadata and
//! the standalone opening-budget exercise, not a full training proof bundle.
#[path = "support/resource_metrics.rs"]
mod resource_metrics;
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Instant,
};
use zkml_reduction::{
    adamw_pcs_wire,
    goldilocks::Goldilocks2 as E,
    private_training::{
        argument, compiled_layer as layer, compiled_metadata as metadata,
        compiled_metadata_budget as budget,
    },
};
type AnyError = Box<dyn Error>;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn read(path: &Path, max: usize) -> Result<Vec<u8>, AnyError> {
    let f = File::open(path)?;
    if f.metadata()?.len() > max as u64 {
        return Err("file size limit".into());
    }
    let mut b = Vec::new();
    f.take(max as u64 + 1).read_to_end(&mut b)?;
    if b.len() > max {
        return Err("file size limit".into());
    }
    Ok(b)
}
fn main() -> Result<(), AnyError> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: compiled_metadata_verify EXPECTED.statement PROOF_DIRECTORY FRESH_RESULT.json"
                .into(),
        );
    }
    if Path::new(&args[2]).exists() {
        return Err("result must be fresh".into());
    }
    let start = Instant::now();
    let metrics = resource_metrics::PhaseSampler::new()?;
    metrics.begin("statement-validation");
    let bytes = read(Path::new(&args[0]), layer::MAX_STATEMENT_BYTES)?;
    let st = layer::statement_from_bytes(&bytes)?;
    let statement_sha = hex(&Sha256::digest(&bytes));
    let folder = Path::new(&args[1]);
    let mut census = budget::inventory(&st).map_err(|e| format!("inventory: {e:?}"))?;
    let mut neutral = Vec::new();
    let mut rejected = Vec::new();
    for index in 0..budget::NEUTRAL_OPENINGS {
        metrics.begin(&format!("neutral-{index}:read-decode-verify"));
        let data = read(
            &folder.join(format!("neutral-{index}.proof")),
            adamw_pcs_wire::MAX_PACKET_BYTES,
        )?;
        let hash = hex(&Sha256::digest(&data));
        let len = data.len();
        let mut p = adamw_pcs_wire::joint_from_bytes(&data, 1)?;
        drop(data);
        budget::verify_neutral(&st, index, &p)
            .map_err(|e| format!("neutral verification: {e:?}"))?;
        let wrong = (index + 1) % budget::NEUTRAL_OPENINGS;
        if budget::verify_neutral(&st, wrong, &p).is_ok() {
            return Err("neutral accepted under wrong indexed context".into());
        }
        rejected.push(format!("neutral-{index}:wrong-index"));
        let original = p.responses[0].queries[0].original[0];
        p.responses[0].queries[0].original[0] += zkml_reduction::goldilocks::Goldilocks::one();
        if budget::verify_neutral(&st, index, &p).is_ok() {
            return Err("altered original query accepted under zero-row functional".into());
        }
        p.responses[0].queries[0].original[0] = original;
        rejected.push(format!("neutral-{index}:altered-original-query"));
        neutral.push(serde_json::json!({"index":index,"accepted":true,"proof_bytes":len,"proof_sha256":hash}));
    }
    metrics.begin("metadata-read");
    let data = read(&folder.join("metadata.proof"), argument::MAX_PROOF_BYTES)?;
    let proof_sha = hex(&Sha256::digest(&data));
    let proof_bytes = data.len();
    metrics.begin("metadata-decode");
    let mut p = argument::proof_from_bytes(&data).map_err(|e| format!("decode: {e:?}"))?;
    drop(data);
    metrics.begin("metadata-approved-verification");
    let timer = Instant::now();
    metadata::verify(&st, &p).map_err(|e| format!("metadata: {e:?}"))?;
    let main_verify = timer.elapsed().as_secs_f64();
    budget::record_metadata(&st, &p, &mut census).map_err(|e| format!("census: {e:?}"))?;
    metrics.begin("metadata-rejection-controls");
    let mut changed = st.clone();
    changed.run[0] ^= 1;
    if metadata::verify(&changed, &p).is_ok() {
        return Err("changed run accepted".into());
    }
    rejected.push("metadata:changed-run".into());
    let (program, groups) = metadata::approved().map_err(|e| format!("approved: {e:?}"))?;
    let context = metadata::context(&st).map_err(|e| format!("context: {e:?}"))?;
    // Each wrong boundary is another genuine committed tensor root. Direct
    // checks retain the original context to exercise the boundary joins too.
    for role in metadata::ROLES {
        let mut changed = st.clone();
        let donor = layer::Role::MasterFp32 as usize;
        let old = changed.boundaries[role as usize].root.clone();
        changed.boundaries[role as usize].root = changed.boundaries[donor].root.clone();
        changed.boundaries[donor].root = old;
        if metadata::verify(&changed, &p).is_ok() {
            return Err("genuine substituted metadata root accepted".into());
        }
        let roots =
            metadata::expected_roots(&changed).map_err(|e| format!("changed roots: {e:?}"))?;
        if argument::verify(&program, &groups, &roots, &context, &p) != Err(argument::Error::Join) {
            return Err("substituted metadata root did not fail its join".into());
        }
        rejected.push(format!(
            "metadata:substituted-{}-context-and-direct-join",
            layer::role_spec(role).name
        ));
    }
    let saved = p.bytes.take().ok_or("missing byte proof")?;
    if metadata::verify(&st, &p).is_ok() {
        return Err("missing byte proof accepted".into());
    }
    p.bytes = Some(saved);
    rejected.push("metadata:missing-private-byte-proof".into());
    let saved = p.arithmetic.linear.masked_values[0];
    p.arithmetic.linear.masked_values[0] += E::one();
    if metadata::verify(&st, &p).is_ok() {
        return Err("altered masked arithmetic accepted".into());
    }
    p.arithmetic.linear.masked_values[0] = saved;
    rejected.push("metadata:altered-masked-arithmetic".into());
    let mut wrong_program = program.clone();
    wrong_program.linear[0].constant += zkml_reduction::goldilocks::Goldilocks::one();
    let roots = metadata::expected_roots(&st).map_err(|e| format!("roots: {e:?}"))?;
    if argument::verify(&wrong_program, &groups, &roots, &context, &p).is_ok() {
        return Err("unapproved program accepted".into());
    }
    rejected.push("metadata:unapproved-program".into());
    metadata::verify(&st, &p).map_err(|e| format!("restored proof: {e:?}"))?;
    census.finish().map_err(|_| "incomplete inventory")?;
    if layer::verify_full_layer(&st) != Err(layer::Error::ProofBundleRequired) {
        return Err("statement-only full layer not fail closed".into());
    }
    drop(p);
    metrics.begin("final-receipt");
    let result = serde_json::json!({"accepted":true,"metadata_proof_accepted":true,"neutral_opening_proofs_accepted":neutral,"statement_sha256":statement_sha,"metadata_proof_bytes":proof_bytes,"metadata_proof_sha256":proof_sha,"main_metadata_verify_seconds":main_verify,"total_seconds_including_io_decode_and_controls":start.elapsed().as_secs_f64(),"rejected_controls":rejected,"private_tensor_words_read":false,"standalone_inventory_finished":true,"expected_scale_openings":5,"metadata_boundary_groups":6,"complete_layer_proved":false,"prefix_or_adamw_verified_in_this_run":false,"security":"existing conditional native PCS/masking/private LogUp/Fiat-Shamir assumptions; no new aggregate theorem"});
    let phases = metrics.finish();
    let phase_path = Path::new(&args[2]).with_extension("phases.json");
    if phase_path.exists() {
        return Err("phase output must be fresh".into());
    }
    fs::write(phase_path, serde_json::to_vec_pretty(&phases)?)?;
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[2])?;
    f.write_all(&serde_json::to_vec_pretty(&result)?)?;
    f.sync_all()?;
    println!("{result}");
    Ok(())
}
