//! Public-only49-packet verifier for the frozen complete CPU linear component.
//! Authenticate EXPECTED.statement independently. All40 arithmetic arguments,
//! nine joins, terminal metadata, EOF and one complete inventory are required.
//! No private tensor input or prover allocation is imported by this binary.
#[path = "support/resource_metrics.rs"]
mod resource_metrics;
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::{File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    path::Path,
    time::Instant,
};
use zkml_reduction::{
    goldilocks::Goldilocks2 as E,
    private_training::{
        argument, compiled_complete as complete, compiled_layer as layer,
        compiled_metadata as metadata, compiled_optimizer as optimizer, compiled_prefix as prefix,
        global_word_join as join,
    },
};
type AnyError = Box<dyn Error>;
const MAX_LINE: usize = 16 * 1024;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn line(reader: &mut impl BufRead) -> Result<String, AnyError> {
    let mut bytes = Vec::new();
    (&mut *reader)
        .take((MAX_LINE + 1) as u64)
        .read_until(b'\n', &mut bytes)?;
    if bytes.is_empty() || bytes.len() > MAX_LINE || bytes.last() != Some(&b'\n') {
        return Err("missing/oversized stream frame".into());
    }
    Ok(String::from_utf8(bytes)?)
}
fn save_json(path: &Path, value: &serde_json::Value) -> Result<(), AnyError> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(&serde_json::to_vec_pretty(value)?)?;
    file.sync_all()?;
    Ok(())
}
fn swapped(st: &complete::Statement, role: layer::Role) -> complete::Statement {
    let mut changed = st.clone();
    let donor = if role == layer::Role::MasterFp32 {
        layer::Role::NextMasterFp32
    } else {
        layer::Role::MasterFp32
    };
    let original = changed.layer.boundaries[role as usize].root.clone();
    changed.layer.boundaries[role as usize].root =
        changed.layer.boundaries[donor as usize].root.clone();
    changed.layer.boundaries[donor as usize].root = original;
    changed
}
fn argument_controls(
    st: &complete::Statement,
    index: usize,
    proof: &mut argument::Proof,
) -> Result<Vec<String>, AnyError> {
    let kind = complete::packet_kind(index).map_err(|e| format!("kind: {e:?}"))?;
    let last_batch = complete::OPTIMIZER_ARITHMETIC_PACKETS - 1;
    if !(index <= prefix::STAGES.len() + 1
        || index == last_batch
        || index == complete::METADATA_PACKET)
    {
        return Ok(Vec::new());
    }
    let mut rejected = Vec::new();
    let mut changed = st.clone();
    changed.layer.run[0] ^= 1;
    if complete::verify_argument(&changed, index, proof).is_ok() {
        return Err("changed run accepted".into());
    }
    rejected.push("changed-run".into());
    let approved =
        complete::approved_argument(st, index).map_err(|e| format!("approved: {e:?}"))?;
    let substitutions = match kind {
        complete::PacketKind::Metadata => metadata::ROLES
            .into_iter()
            .map(|role| (layer::role_spec(role).name.to_owned(), swapped(st, role)))
            .collect::<Vec<_>>(),
        complete::PacketKind::OptimizerBatch(batch) => {
            let mut changed = st.clone();
            changed.batches.swap(batch, if batch == 0 { 1 } else { 0 });
            vec![(format!("batch-{batch:03}"), changed)]
        }
        complete::PacketKind::Prefix(stage) => {
            let role = prefix::roles(stage).map_err(|e| format!("roles: {e:?}"))?[0];
            vec![(layer::role_spec(role).name.to_owned(), swapped(st, role))]
        }
        complete::PacketKind::Norm => vec![(
            "norm".to_owned(),
            swapped(st, layer::Role::GradientNormFp32),
        )],
        _ => return Err("argument control on join".into()),
    };
    for (label, changed) in substitutions {
        if complete::verify_argument(&changed, index, proof).is_ok() {
            return Err("genuine substituted root/context accepted".into());
        }
        rejected.push(format!("substituted-{label}-context"));
        let roots =
            complete::argument_roots(&changed, index).map_err(|e| format!("roots: {e:?}"))?;
        if argument::verify(
            &approved.program,
            &approved.groups,
            &roots,
            &approved.context,
            proof,
        ) != Err(argument::Error::Join)
        {
            return Err("genuine substituted root did not fail direct boundary join".into());
        }
        rejected.push(format!("substituted-{label}-direct-join"));
    }
    if kind == complete::PacketKind::Norm {
        let mut changed = st.clone();
        changed.batches.swap(0, 1);
        if complete::verify_argument(&changed, index, proof).is_ok() {
            return Err("norm accepted under changed auxiliary roots".into());
        }
        rejected.push("norm-binds-all-auxiliary-roots".into());
    }
    let saved = proof.bytes.take().ok_or("expected private byte argument")?;
    if complete::verify_argument(st, index, proof).is_ok() {
        return Err("missing byte proof accepted".into());
    }
    proof.bytes = Some(saved);
    rejected.push("missing-private-byte-proof".into());
    let saved = proof.arithmetic.linear.masked_values[0];
    proof.arithmetic.linear.masked_values[0] += E::one();
    if complete::verify_argument(st, index, proof).is_ok() {
        return Err("altered masked arithmetic accepted".into());
    }
    proof.arithmetic.linear.masked_values[0] = saved;
    rejected.push("altered-masked-arithmetic".into());
    let mut wrong = approved.program.clone();
    wrong.linear[0].constant += zkml_reduction::goldilocks::Goldilocks::one();
    if argument::verify(
        &wrong,
        &approved.groups,
        &approved.roots,
        &approved.context,
        proof,
    )
    .is_ok()
    {
        return Err("unapproved program accepted".into());
    }
    rejected.push("unapproved-program".into());
    if let complete::PacketKind::OptimizerBatch(batch) = kind {
        let other = prefix::STAGES.len() + 1 + if batch == 0 { 1 } else { 0 };
        if complete::verify_argument(st, other, proof).is_ok() {
            return Err("wrong coordinate batch accepted".into());
        }
        rejected.push("wrong-coordinate-batch".into());
    }
    complete::verify_argument(st, index, proof).map_err(|e| format!("restored proof: {e:?}"))?;
    Ok(rejected)
}
fn join_controls(
    st: &complete::Statement,
    index: usize,
    proof: &join::Proof,
) -> Result<Vec<String>, AnyError> {
    let mut changed = st.clone();
    match complete::packet_kind(index).map_err(|e| format!("kind: {e:?}"))? {
        complete::PacketKind::SnapshotJoin => {
            let a = layer::Role::NextAdamM as usize;
            let b = layer::Role::NextAdamV as usize;
            let old = changed.layer.boundaries[a].root.clone();
            changed.layer.boundaries[a].root = changed.layer.boundaries[b].root.clone();
            changed.layer.boundaries[b].root = old;
            if complete::verify_join(&changed, index, proof).is_ok() {
                return Err("snapshot accepted moment substitution".into());
            }
            let mut direct =
                optimizer::snapshot_statement(st).map_err(|e| format!("snapshot: {e:?}"))?;
            direct.leaves.swap(5, 6);
            if join::verify(
                &complete::join_plan(index).map_err(|e| format!("plan: {e:?}"))?,
                &direct,
                proof,
            )
            .is_ok()
            {
                return Err("snapshot accepted direct leaf reorder".into());
            }
            Ok(vec![
                "snapshot-genuine-moment-root-substitution".into(),
                "snapshot-direct-reordered-leaves".into(),
            ])
        }
        complete::PacketKind::PageJoin(page) => {
            let first = page * (optimizer::PAGE_WIDTH / optimizer::BATCH_WIDTH);
            changed.batches.swap(first, first + 1);
            if complete::verify_join(&changed, index, proof).is_ok() {
                return Err("page accepted batch substitution".into());
            }
            let mut direct =
                optimizer::page_statement(st, page).map_err(|e| format!("page: {e:?}"))?;
            direct.leaves.swap(0, 1);
            if join::verify(
                &complete::join_plan(index).map_err(|e| format!("plan: {e:?}"))?,
                &direct,
                proof,
            )
            .is_ok()
            {
                return Err("page accepted direct leaf reorder".into());
            }
            Ok(vec![
                "page-genuine-batch-substitution".into(),
                "page-direct-reordered-leaves".into(),
            ])
        }
        _ => Err("join control on argument".into()),
    }
}
fn main() -> Result<(), AnyError> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: compiled_complete_stream_verify EXPECTED.statement RECEIPTS.jsonl FRESH_RESULT.json".into());
    }
    if Path::new(&args[2]).exists() || Path::new(&args[2]).with_extension("phases.json").exists() {
        return Err("result/phase output must be fresh".into());
    }
    let f = File::open(&args[0])?;
    if f.metadata()?.len() > optimizer::MAX_STATEMENT_BYTES as u64 {
        return Err("statement size".into());
    }
    let mut bytes = Vec::new();
    f.take(optimizer::MAX_STATEMENT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > optimizer::MAX_STATEMENT_BYTES {
        return Err("statement size".into());
    }
    let statement_sha = hex(&Sha256::digest(&bytes));
    let st = optimizer::statement_from_bytes(&bytes)?;
    let mut verifier =
        complete::Verifier::new(st.clone()).map_err(|e| format!("complete inventory: {e:?}"))?;
    let mut receipts = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    let metrics = resource_metrics::PhaseSampler::new()?;
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = io::stdout().lock();
    writeln!(
        output,
        "{}",
        serde_json::json!({"ready":true,"statement_sha256":statement_sha,"expected_packets":complete::TOTAL_PACKETS,"arithmetic_packets":complete::ARITHMETIC_PACKETS,"join_packets":complete::JOIN_PACKETS,"complete_layer_proved":false})
    )?;
    output.flush()?;
    let timer = Instant::now();
    let mut records = Vec::new();
    for index in 0..complete::TOTAL_PACKETS {
        let kind = complete::packet_kind(index).map_err(|e| format!("kind: {e:?}"))?;
        metrics.begin(&format!("packet-{index:03}:read"));
        let header: serde_json::Value = serde_json::from_str(&line(&mut input)?)?;
        if header.as_object().is_none_or(|x| x.len() != 3)
            || header["packet"].as_u64() != Some(index as u64)
        {
            return Err("wrong packet order/header".into());
        }
        let len = usize::try_from(header["bytes"].as_u64().ok_or("missing proof length")?)?;
        let claimed_sha = header["sha256"]
            .as_str()
            .ok_or("missing public proof digest")?;
        let max = if kind.is_argument() {
            argument::MAX_PROOF_BYTES
        } else {
            join::MAX_PROOF_BYTES
        };
        if len == 0 || len > max {
            return Err("proof size".into());
        }
        let reading = Instant::now();
        let mut payload = vec![0u8; len];
        input.read_exact(&mut payload)?;
        let sha = hex(&Sha256::digest(&payload));
        if sha != claimed_sha {
            return Err("proof digest mismatch".into());
        }
        let read_seconds = reading.elapsed().as_secs_f64();
        metrics.begin(&format!("packet-{index:03}:decode"));
        let decoding = Instant::now();
        let (verify_seconds, decode_seconds, controls) = if kind.is_argument() {
            let mut proof =
                argument::proof_from_bytes(&payload).map_err(|e| format!("decode: {e:?}"))?;
            drop(payload);
            let decoded = decoding.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:verify"));
            let checking = Instant::now();
            verifier
                .accept_argument(index, &proof)
                .map_err(|e| format!("argument{index}: {e:?}"))?;
            let verified = checking.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:rejection-controls"));
            let controls = argument_controls(&st, index, &mut proof)?;
            drop(proof);
            (verified, decoded, controls)
        } else {
            let plan = complete::join_plan(index).map_err(|e| format!("plan: {e:?}"))?;
            let proof = join::proof_from_bytes(&plan, &payload)
                .map_err(|e| format!("join decode: {e:?}"))?;
            drop(payload);
            let decoded = decoding.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:verify"));
            let checking = Instant::now();
            verifier
                .accept_join(index, &proof)
                .map_err(|e| format!("join{index}: {e:?}"))?;
            let verified = checking.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:rejection-controls"));
            let controls = join_controls(&st, index, &proof)?;
            drop(proof);
            (verified, decoded, controls)
        };
        metrics.begin(&format!("packet-{index:03}:accepted"));
        let record = serde_json::json!({"packet":index,"kind":format!("{kind:?}"),"accepted":true,"proof_bytes":len,"proof_sha256":sha,"seconds_read_and_hash":read_seconds,"seconds_decode_and_release_bytes":decode_seconds,"seconds_verify":verify_seconds,"rejected_controls":controls});
        writeln!(receipts, "{record}")?;
        receipts.flush()?;
        receipts.sync_all()?;
        writeln!(output, "{record}")?;
        output.flush()?;
        records.push(record);
    }
    let finish: serde_json::Value = serde_json::from_str(&line(&mut input)?)?;
    if finish.as_object().is_none_or(|x| x.len() != 1) || finish["finish"] != true {
        return Err("missing final stream command".into());
    }
    // Producer must close its stdin pipe after flushing finish, BEFORE waiting
    // for the final ACK. Any trailing byte is a framing failure, not another proof.
    let mut trailing = [0u8; 1];
    if input.read(&mut trailing)? != 0 {
        return Err("trailing bytes after finish".into());
    }
    verifier
        .finish()
        .map_err(|e| format!("complete inventory/coverage: {e:?}"))?;
    let result = serde_json::json!({"schema":"compiled-cpu-complete-layer-stream-v1","accepted":true,"statement_sha256":statement_sha,"packets":complete::TOTAL_PACKETS,"arithmetic_packets":complete::ARITHMETIC_PACKETS,"join_packets":complete::JOIN_PACKETS,"coordinates":512,"batch_width":optimizer::BATCH_WIDTH,"records":records,"full_inventory_finished":true,"metadata_proved":true,"complete_layer_proved":true,"private_values_read":false,"proof_bytes_retained":false,"eof_after_finish_checked":true,"total_seconds_including_controls_and_producer_waiting":timer.elapsed().as_secs_f64(),"scope":"one frozen bounded512-coordinate compiled CPU linear layer, fixed synthetic objective and one fresh optimizer step; not a complete transformer","native_binary_refinement_proved":false,"security":"existing conditional native PCS/masking/private LogUp/Fiat-Shamir assumptions; no new aggregate soundness/ZK theorem or chain-level bits claim"});
    let phases = metrics.finish();
    save_json(&Path::new(&args[2]).with_extension("phases.json"), &phases)?;
    save_json(Path::new(&args[2]), &result)?;
    writeln!(
        output,
        "{}",
        serde_json::json!({"finished":true,"accepted":true,"packets":complete::TOTAL_PACKETS,"arithmetic_packets":complete::ARITHMETIC_PACKETS,"join_packets":complete::JOIN_PACKETS,"metadata_proved":true,"complete_layer_proved":true})
    )?;
    output.flush()?;
    Ok(())
}
