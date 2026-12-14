//! Declassified development run: complete retained compiled CPU FP8 linear layer.
//! Every numerical stage, optimizer join and terminal metadata update shares
//! the original private endpoint allocations and cumulative opening counters.
//! Proofs travel over an anonymous pipe to an independent verifier. Only public
//! statements, hashes, verification receipts and resource records are retained.
#[path = "../../verifier/zkml-reduction/src/bin/support/resource_metrics.rs"]
mod resource_metrics;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    error::Error,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::Instant,
};
use zkml_proto::private_training::{compiled_complete as producer, compiled_prefix};
use zkml_reduction::private_training::{
    argument, compiled_layer as layer, compiled_optimizer as shared, global_word_join as join,
};
type AnyError = Box<dyn Error>;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
struct Auditor {
    child: Child,
    input: Option<BufWriter<ChildStdin>>,
    output: BufReader<ChildStdout>,
    complete: bool,
}
impl Drop for Auditor {
    fn drop(&mut self) {
        if !self.complete {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
impl Auditor {
    fn read(&mut self) -> Result<serde_json::Value, AnyError> {
        let mut bytes = Vec::new();
        (&mut self.output)
            .take((1 << 20) + 1)
            .read_until(b'\n', &mut bytes)?;
        if bytes.is_empty() || bytes.len() > 1 << 20 || bytes.last() != Some(&b'\n') {
            return Err("independent verifier exited or sent malformed receipt".into());
        }
        Ok(serde_json::from_slice(&bytes)?)
    }
    fn spawn(executable: &Path, folder: &Path, statement_sha: &str) -> Result<Self, AnyError> {
        let stderr = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(folder.join("verifier.stderr"))?;
        let mut child = Command::new(executable)
            .arg(folder.join("expected.statement"))
            .arg(folder.join("VERIFIER_RECEIPTS.jsonl"))
            .arg(folder.join("VERIFIER_RESULT.json"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr))
            .spawn()?;
        let input = BufWriter::new(child.stdin.take().ok_or("verifier stdin")?);
        let output = BufReader::new(child.stdout.take().ok_or("verifier stdout")?);
        let mut result = Self {
            child,
            input: Some(input),
            output,
            complete: false,
        };
        let ready = result.read()?;
        if ready["ready"] != true
            || ready["statement_sha256"] != statement_sha
            || ready["expected_packets"].as_u64() != Some(producer::TOTAL_PACKETS as u64)
        {
            return Err("verifier did not approve the expected public statement/protocol".into());
        }
        Ok(result)
    }
    fn packet(
        &mut self,
        index: usize,
        bytes: &[u8],
        sha: &str,
    ) -> Result<serde_json::Value, AnyError> {
        let input = self.input.as_mut().ok_or("closed verifier stream")?;
        writeln!(
            input,
            "{}",
            serde_json::json!({"packet":index,"bytes":bytes.len(),"sha256":sha})
        )?;
        input.write_all(bytes)?;
        input.flush()?;
        let ack = self.read()?;
        if ack["accepted"] != true
            || ack["packet"].as_u64() != Some(index as u64)
            || ack["proof_bytes"].as_u64() != Some(bytes.len() as u64)
            || ack["proof_sha256"] != sha
        {
            return Err("independent verifier rejected or acknowledged a different packet".into());
        }
        Ok(ack)
    }
    fn finish(&mut self) -> Result<(), AnyError> {
        let input = self.input.as_mut().ok_or("closed verifier stream")?;
        writeln!(input, "{}", serde_json::json!({"finish":true}))?;
        input.flush()?;
        // EOF is part of the complete protocol: close the write side before
        // waiting for the verifier's final acceptance, so trailing frames fail.
        drop(self.input.take());
        let ack = self.read()?;
        if ack["finished"] != true
            || ack["accepted"] != true
            || ack["packets"].as_u64() != Some(producer::TOTAL_PACKETS as u64)
            || ack["arithmetic_packets"].as_u64() != Some(40)
            || ack["join_packets"].as_u64() != Some(9)
            || ack["metadata_proved"] != true
            || ack["complete_layer_proved"] != true
        {
            return Err("incomplete independent verification".into());
        }
        let status = self.child.wait()?;
        if !status.success() {
            return Err("independent verifier exit failure".into());
        }
        self.complete = true;
        Ok(())
    }
}
fn main() -> Result<(), AnyError> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let prepare_only = args.len() == 4 && args[3] == "--prepare-only";
    if args.len() != 3 && !prepare_only {
        return Err("usage: compiled_complete_stream FROZEN_ROLE_WORDS.json FRESH_OUTPUT_DIRECTORY VERIFIER_BINARY [--prepare-only]".into());
    }
    let f = File::open(&args[0])?;
    if f.metadata()?.len() > 1 << 20 {
        return Err("fixture size".into());
    }
    let mut fixture = Vec::new();
    f.take((1 << 20) + 1).read_to_end(&mut fixture)?;
    if fixture.len() > 1 << 20
        || hex(&Sha256::digest(&fixture))
            != "aa076e92105dbdb2a59ef2b20f5f11bd3c3bc3b8fdbf7701a959e20d4e0fd889"
    {
        return Err("not the explicitly declassified frozen fixture".into());
    }
    let map: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&fixture)?;
    if map.len() != layer::ROLE_COUNT {
        return Err("fixture roles".into());
    }
    let values = layer::ROLES
        .into_iter()
        .map(|role| {
            map.get(layer::role_spec(role).name)
                .cloned()
                .ok_or("missing role")
        })
        .collect::<Result<compiled_prefix::Values, _>>()?;
    let folder = Path::new(&args[1]);
    fs::create_dir(folder)?;
    let metrics = resource_metrics::PhaseSampler::new()?;
    metrics.begin("commit-all-retained-endpoints");
    let mut live =
        producer::LiveComplete::commit([0x79; 32], values).map_err(|e| format!("commit: {e:?}"))?;
    let encoded = shared::statement_to_bytes(live.statement());
    let sha = hex(&Sha256::digest(&encoded));
    fs::write(folder.join("expected.statement"), &encoded)?;
    fs::write(
        folder.join("STARTED.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"schema":"compiled-cpu-complete-layer-stream-start-v1","statement_sha256":sha,"batch_width":shared::BATCH_WIDTH,"coordinates":512,"arithmetic_packets":producer::ARITHMETIC_PACKETS,"all_packets":producer::TOTAL_PACKETS,"proof_bytes_will_be_retained":false,"source_fixture_explicitly_declassified":true,"private_values_exported":false,"completion_requires_independent_final_receipt":true}),
        )?,
    )?;
    if prepare_only {
        let phases = metrics.finish();
        fs::write(
            folder.join("PREPARE_PHASES.json"),
            serde_json::to_vec_pretty(&phases)?,
        )?;
        println!(
            "{}",
            serde_json::json!({"prepared_public_statement":true,"statement_sha256":sha,"cryptographic_proofs_generated":false,"complete_layer_proved":false})
        );
        return Ok(());
    }
    let mut auditor = Auditor::spawn(Path::new(&args[2]), folder, &sha)?;
    let mut manifest = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(folder.join("PACKETS.jsonl"))?;
    let started = Instant::now();
    let mut records = Vec::new();
    let mut proof_bytes = 0usize;
    for index in 0..producer::TOTAL_PACKETS {
        eprintln!(
            "COMPLETE_LAYER_STREAM_PACKET {index}/{} started",
            producer::TOTAL_PACKETS
        );
        let timer = Instant::now();
        let (bytes, prove_seconds, serialize_seconds) =
            if index < producer::LEADING_ARITHMETIC_PACKETS || index == producer::METADATA_PACKET {
                let live_proof = if index == producer::METADATA_PACKET {
                    live.prove_metadata(&mut |phase| {
                        metrics.begin(&format!("packet-{index:03}:{phase}"))
                    })
                } else {
                    live.prove_arithmetic(index, &mut |phase| {
                        metrics.begin(&format!("packet-{index:03}:{phase}"))
                    })
                }
                .map_err(|e| format!("arithmetic{index}: {e:?}"))?;
                let proof = live_proof.proof;
                let proving = timer.elapsed().as_secs_f64();
                metrics.begin(&format!("packet-{index:03}:serialization"));
                let encoding = Instant::now();
                let bytes = argument::proof_to_bytes(&proof);
                if bytes.len() > argument::MAX_PROOF_BYTES {
                    return Err("arithmetic proof exceeds codec cap".into());
                }
                let serialized = encoding.elapsed().as_secs_f64();
                drop(proof);
                (bytes, proving, serialized)
            } else {
                metrics.begin(&format!("packet-{index:03}:native-indexed-join"));
                let proof = if index == producer::LEADING_ARITHMETIC_PACKETS {
                    live.prove_snapshot_join()
                } else {
                    live.prove_page_join(index - producer::LEADING_ARITHMETIC_PACKETS - 1)
                }
                .map_err(|e| format!("join{index}: {e:?}"))?;
                let proving = timer.elapsed().as_secs_f64();
                metrics.begin(&format!("packet-{index:03}:serialization"));
                let encoding = Instant::now();
                let bytes = join::proof_to_bytes(&proof);
                let serialized = encoding.elapsed().as_secs_f64();
                drop(proof);
                (bytes, proving, serialized)
            };
        metrics.begin(&format!(
            "packet-{index:03}:hash-and-independent-verification"
        ));
        let packet_sha = hex(&Sha256::digest(&bytes));
        let len = bytes.len();
        let verification = auditor.packet(index, &bytes, &packet_sha)?;
        drop(bytes);
        proof_bytes = proof_bytes
            .checked_add(len)
            .ok_or("aggregate byte count overflow")?;
        let record = serde_json::json!({"packet":index,"proof_bytes":len,"proof_sha256":packet_sha,"producer_seconds_including_internal_checks":prove_seconds,
            "serialization_seconds":serialize_seconds,"independent_verifier":verification,"bytes_retained":false});
        writeln!(manifest, "{record}")?;
        manifest.flush()?;
        manifest.sync_all()?;
        records.push(record);
        eprintln!(
            "COMPLETE_LAYER_STREAM_PACKET {index}/{} accepted bytes={len} producer_seconds={prove_seconds:.3}",
            producer::TOTAL_PACKETS
        );
    }
    if !live.complete() {
        return Err("producer incomplete".into());
    }
    live.check_final_counters()
        .map_err(|e| format!("retained counter mismatch: {e:?}"))?;
    let counters = live
        .opening_counters()
        .map_err(|e| format!("counters: {e:?}"))?;
    metrics.begin("independent-composition-finish");
    auditor.finish()?;
    metrics.begin("release-retained-private-states");
    drop(live);
    let phases = metrics.finish();
    fs::write(
        folder.join("PRODUCER_PHASES.json"),
        serde_json::to_vec_pretty(&phases)?,
    )?;
    let result = serde_json::json!({"schema":"compiled-cpu-complete-layer-stream-v1","producer_complete":true,"independent_verifier_accepted":true,
        "statement_sha256":sha,"coordinates":512,"batch_width":shared::BATCH_WIDTH,"packets":records,"aggregate_proof_bytes_generated_and_verified":proof_bytes,
        "total_seconds":started.elapsed().as_secs_f64(),"all_original_private_endpoint_counters_retained":true,"actual_counters":counters.iter().map(|(root,n)|serde_json::json!({"root":hex(root),"openings":n})).collect::<Vec<_>>(),
        "proof_bytes_retained":false,"public_manifest_is_not_a_replayable_proof_bundle":true,"private_values_exported":false,
        "complete_layer_proved":true,"metadata_proved":true,"all_eight_numerical_stages_proved":true,"arithmetic_packets":40,"join_packets":9,
        "security":"existing conditional native PCS/masking/private LogUp/Fiat-Shamir assumptions; no new aggregate soundness/ZK theorem"});
    fs::write(
        folder.join("PRODUCER_RESULT.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "{}",
        serde_json::json!({"complete":true,"independent_verifier_accepted":true,"complete_layer_proved":true,"metadata_proved":true,"coordinates":512,"packets":producer::TOTAL_PACKETS,"aggregate_proof_bytes":proof_bytes})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn values() -> compiled_prefix::Values {
        layer::ROLES
            .into_iter()
            .map(|role| {
                let raw = match role {
                    layer::Role::InitialScalesFp32 | layer::Role::OverwriteScalesFp32 => {
                        0x3f80_0000
                    }
                    layer::Role::ComputeScalesBf16 => 0x3f80,
                    layer::Role::NextAdamCount => 1,
                    _ => 0,
                };
                vec![raw; layer::role_spec(role).words]
            })
            .collect()
    }
    #[test]
    fn cannot_skip_arithmetic_metadata_or_join_steps_or_finish_a_partial_run() {
        let mut live = producer::LiveComplete::commit([0x81; 32], values()).unwrap();
        let before = shared::statement_to_bytes(live.statement());
        assert!(matches!(
            live.prove_arithmetic(1, &mut |_| {}),
            Err(producer::Error::Order)
        ));
        assert!(matches!(
            live.prove_snapshot_join(),
            Err(producer::Error::Order)
        ));
        assert!(matches!(
            live.prove_page_join(0),
            Err(producer::Error::Order)
        ));
        assert!(matches!(
            live.check_final_counters(),
            Err(producer::Error::Order)
        ));
        assert!(matches!(
            live.prove_metadata(&mut |_| {}),
            Err(producer::Error::Order)
        ));
        assert!(!live.complete());
        assert_eq!(live.next_packet(), 0);
        assert_eq!(before, shared::statement_to_bytes(live.statement()));
    }
    #[test]
    fn failed_initial_constraint_poison_is_retained_in_optimizer_handoff() {
        let mut v = values();
        v[layer::Role::InitialAdamM as usize][17] = 1;
        let mut live = producer::LiveComplete::commit([0x82; 32], v).unwrap();
        assert!(matches!(
            live.prove_arithmetic(0, &mut |_| {}),
            Err(producer::Error::Proof)
        ));
        assert!(matches!(
            live.prove_arithmetic(0, &mut |_| {}),
            Err(producer::Error::Poisoned)
        ));
        assert!(!live.complete());
        assert_eq!(live.next_packet(), 0);
    }
}
