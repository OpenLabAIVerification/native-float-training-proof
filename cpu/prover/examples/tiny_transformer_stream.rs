//! Produce and independently verify one fresh tiny792 package in bounded
//! ordered frames. No proof payload or private fixture words are saved.
//!
//! Every event, including its independent acknowledgement, has a 30-minute
//! watchdog. A failure is final: the output directory remains reserved and
//! cannot be resumed or reused with new hiding allocations.
#[cfg(all(test, feature = "tiny-transformer-negative-tests"))]
#[path = "tiny_transformer_stream/genuine_negative.rs"]
mod genuine_negative;

#[path = "tiny_transformer_stream/concurrent_cli.rs"]
mod concurrent_cli;
#[path = "tiny_transformer_stream/evidence.rs"]
mod evidence;
use concurrent_cli::ArithmeticSchedule;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Component, Path},
    process::{Child, ChildStdin, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};
use zkml_proto::private_training::{
    tiny_transformer_model as endpoints,
    tiny_transformer_package::{Encoded, Event, Kind, PreparedPackage, RootRef},
};
use zkml_reduction::private_training::{
    tiny_transformer::{self as tiny, Binding, BindingValue, Role},
    tiny_transformer_model_graph as model,
    tiny_transformer_package::codec::{ProofCodec, ProofOptions},
};

#[cfg(all(test, feature = "tiny-transformer-negative-tests"))]
const MAGIC: &[u8; 8] = b"T792ST01";
const WORKERS: usize = 4;
const STAGE_LIMIT: Duration = Duration::from_secs(30 * 60);
const MAX_ACK_BYTES: usize = 1 << 20;
const MAX_HEADER_BYTES: usize = 1 << 20;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn create(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|_| "create public output file".into())
}
fn save(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = create(path)?;
    file.write_all(bytes)
        .map_err(|_| "write public output".to_string())?;
    file.flush().map_err(|_| "flush public output".into())
}
fn log(file: &mut File, value: &Value) -> Result<(), String> {
    serde_json::to_writer(&mut *file, value).map_err(|_| "encode public log".to_string())?;
    file.write_all(b"\n")
        .map_err(|_| "write public log".to_string())?;
    file.flush().map_err(|_| "flush public log".into())
}
fn bounded_file(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let mut data = Vec::new();
    File::open(path)
        .map_err(|_| "open fixture file".to_string())?
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|_| "read fixture file".to_string())?;
    if data.len() > limit {
        return Err("fixture file length".into());
    }
    Ok(data)
}
fn relative_path(path: &Path) -> bool {
    path.components().next().is_some()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

/// Load every native leaf, including aliased return views, without replacing a
/// captured output by a value computed by our graph. The three internal roles
/// are explicitly derived and remain subject to their arithmetic proofs.
fn capture(
    directory: &Path,
    manifest_name: &str,
    bindings: Vec<Binding>,
    roles: &mut HashMap<Role, Vec<Option<u32>>>,
) -> Result<(), String> {
    let manifest: Value =
        serde_json::from_slice(&bounded_file(&directory.join(manifest_name), 1 << 20)?)
            .map_err(|_| "fixture manifest encoding".to_string())?;
    if manifest["byte_order"].as_str() != Some("little") {
        return Err("fixture byte order".into());
    }
    let leaves = manifest["leaves"].as_array().ok_or("fixture leaves")?;
    if leaves.len() != bindings.len() {
        return Err("fixture leaf inventory".into());
    }
    let mut seen = HashSet::new();
    for binding in bindings {
        let matching = leaves
            .iter()
            .filter(|leaf| leaf["path"].as_str() == Some(binding.path.as_str()))
            .collect::<Vec<_>>();
        if matching.len() != 1 || !seen.insert(binding.path.clone()) {
            return Err("fixture leaf alias".into());
        }
        let leaf = matching[0];
        let shape = binding
            .shape
            .iter()
            .map(|&n| Value::from(n))
            .collect::<Vec<_>>();
        if leaf["dtype"].as_str() != Some(binding.dtype) || leaf["shape"].as_array() != Some(&shape)
        {
            return Err("fixture leaf type or shape".into());
        }
        let count = binding
            .shape
            .iter()
            .try_fold(1usize, |n, &dimension| n.checked_mul(dimension))
            .ok_or("fixture shape overflow")?;
        let length = count.checked_mul(4).ok_or("fixture byte overflow")?;
        if leaf["bytes"].as_u64() != Some(length as u64) {
            return Err("fixture leaf byte count".into());
        }
        let name = Path::new(leaf["file"].as_str().ok_or("fixture filename")?);
        if !relative_path(name) || name.components().count() != 1 {
            return Err("fixture filename".into());
        }
        let bytes = bounded_file(&directory.join(name), length)?;
        if bytes.len() != length
            || leaf["sha256"].as_str() != Some(hex(&Sha256::digest(&bytes)).as_str())
        {
            return Err("fixture leaf integrity".into());
        }
        let words = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        match binding.value {
            BindingValue::Committed(view) => {
                let cells = roles.get_mut(&view.role).ok_or("fixture role")?;
                let end = view.offset.checked_add(view.words).ok_or("fixture view")?;
                let target = cells.get_mut(view.offset..end).ok_or("fixture view")?;
                if words.len() != target.len() {
                    return Err("fixture role word count".into());
                }
                for (cell, word) in target.iter_mut().zip(words) {
                    if cell.is_some_and(|old| old != word) {
                        return Err("fixture aliased views disagree".into());
                    }
                    *cell = Some(word);
                }
            }
            BindingValue::PublicFp32(expected) => {
                if words != expected {
                    return Err("fixture public metadata".into());
                }
            }
        }
    }
    Ok(())
}
fn fixture_words(fixture: &Path) -> Result<Vec<Vec<u32>>, String> {
    let specs = tiny::role_specs();
    let mut roles = specs
        .iter()
        .map(|spec| (spec.role, vec![None; spec.words]))
        .collect::<HashMap<_, _>>();
    capture(
        &fixture.join("initial"),
        "tree.json",
        tiny::initial_bindings(),
        &mut roles,
    )?;
    capture(
        &fixture.join("repetition-00"),
        "outputs.json",
        tiny::return_bindings(),
        &mut roles,
    )?;
    let tokens = roles
        .get(&Role::Tokens)
        .ok_or("fixture token role")?
        .iter()
        .map(|&v| v.ok_or("fixture token word"))
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.len() != 4 {
        return Err("fixture token length".into());
    }
    let labels = roles.get_mut(&Role::Labels).ok_or("fixture label role")?;
    if labels.len() != 4 || labels.iter().any(Option::is_some) {
        return Err("fixture label inventory".into());
    }
    for (i, label) in labels.iter_mut().enumerate() {
        *label = Some(tokens[(i + 1) % 4]);
    }
    let recipe = model::recipe().map_err(|_| "fixture numerical recipe")?;
    let mut inputs = vec![0; model::INPUT_WORDS];
    for (role, ids) in &recipe.inputs.groups {
        let words = roles.get(role).ok_or("fixture numerical source role")?;
        if ids.len() != words.len() {
            return Err("fixture numerical source shape".into());
        }
        for (&id, &word) in ids.iter().zip(words) {
            *inputs.get_mut(id).ok_or("fixture numerical source index")? =
                word.ok_or("missing native numerical source")?;
        }
    }
    let values = recipe
        .graph
        .eval(&inputs)
        .map_err(|_| "fixture numerical evaluation")?;
    for (role, ids) in &recipe.outputs {
        let cells = roles.get_mut(role).ok_or("fixture numerical output role")?;
        if cells.len() != ids.len() {
            return Err("fixture numerical output shape".into());
        }
        for (cell, &id) in cells.iter_mut().zip(ids) {
            let value = *values.get(id).ok_or("fixture numerical output index")?;
            match *cell {
                Some(captured) if captured == value => (),
                Some(_) => {
                    return Err("captured native output differs from numerical recipe".into());
                }
                None if matches!(role, Role::GradientNorm | Role::ClippedGradients) => {
                    *cell = Some(value)
                }
                None => return Err("missing captured native numerical output".into()),
            }
        }
    }
    specs
        .iter()
        .map(|spec| {
            roles[&spec.role]
                .iter()
                .map(|&v| v.ok_or("missing native role word".to_string()))
                .collect()
        })
        .collect()
}

/// Own the child separately from its pipes so an independent watchdog can
/// kill it even while the main thread is blocked writing or reading a frame.
struct VerifierChild {
    state: Arc<Mutex<Option<Child>>>,
}
impl VerifierChild {
    fn wait(&self) -> Result<ExitStatus, String> {
        loop {
            // Release the state lock between polls: a child that closes its
            // stdout and then stalls must remain killable by the watchdog.
            let status = self
                .state
                .lock()
                .map_err(|_| "verifier state".to_string())?
                .as_mut()
                .ok_or("missing verifier")?
                .try_wait()
                .map_err(|_| "wait for verifier".to_string())?;
            if let Some(status) = status {
                return Ok(status);
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
}
impl Drop for VerifierChild {
    fn drop(&mut self) {
        // Reaping must not hold the watchdog's mutex. If kill/wait stalls, the
        // watchdog can still acquire the empty slot and terminate this failed
        // producer instead of waiting on the same lock forever.
        let child = self.state.lock().ok().and_then(|mut state| state.take());
        if let Some(mut child) = child {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}
enum WatchdogCommand {
    Arm(String),
    Stop,
}
struct Watchdog {
    tx: mpsc::Sender<WatchdogCommand>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Watchdog {
    fn new(
        child: Arc<Mutex<Option<Child>>>,
        output: std::path::PathBuf,
        options: ProofOptions,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let mut stage = None;
            loop {
                let message = if stage.is_some() {
                    rx.recv_timeout(STAGE_LIMIT)
                } else {
                    rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                };
                match message {
                    Ok(WatchdogCommand::Arm(next)) => stage = Some(next),
                    Ok(WatchdogCommand::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        eprintln!(
                            "Stream stage exceeded 30 minutes: {}",
                            stage.as_deref().unwrap_or("unknown")
                        );
                        if let Ok(mut state) = child.lock() {
                            if let Some(child) = state.as_mut() {
                                let _ = child.kill();
                            }
                        }
                        let _ = evidence::failure_with_options(
                            &output,
                            options,
                            "stream stage timeout",
                            true,
                        );
                        std::process::exit(124);
                    }
                }
            }
        });
        Self {
            tx,
            handle: Some(handle),
        }
    }
    fn arm(&self, label: String) -> Result<(), String> {
        self.tx
            .send(WatchdogCommand::Arm(label))
            .map_err(|_| "watchdog stopped".into())
    }
}
impl Drop for Watchdog {
    fn drop(&mut self) {
        let _ = self.tx.send(WatchdogCommand::Stop);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
fn ack(reader: &mut impl BufRead) -> Result<Value, String> {
    let mut line = Vec::new();
    reader
        .take(MAX_ACK_BYTES as u64 + 1)
        .read_until(b'\n', &mut line)
        .map_err(|_| "read verifier acknowledgement".to_string())?;
    if line.len() > MAX_ACK_BYTES || !line.ends_with(b"\n") {
        return Err("verifier acknowledgement length or EOF".into());
    }
    let value: Value = serde_json::from_slice(&line)
        .map_err(|_| "verifier acknowledgement encoding".to_string())?;
    if !value.is_object() {
        return Err("verifier acknowledgement object".into());
    }
    Ok(value)
}
fn label(event: Event) -> (u8, usize, &'static str) {
    match event {
        Event::Input(i) => (0, i, "input"),
        Event::WordJoin(i) => (1, i, "word-join"),
        Event::Arithmetic(i) => (2, i, "arithmetic"),
    }
}
fn kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Input => "input",
        Kind::WordJoin => "word-join",
        Kind::Arithmetic => "arithmetic",
    }
}
#[cfg(test)]
fn header_ack(value: &Value, events: usize) -> Result<(), String> {
    header_ack_with_codec(value, events, ProofCodec::Legacy)
}
fn header_ack_with_codec(value: &Value, events: usize, codec: ProofCodec) -> Result<(), String> {
    header_ack_with_options(
        value,
        events,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn header_ack_with_options(
    value: &Value,
    events: usize,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(value)?;
    if value["header_accepted"] != true
        || value["expected_events"].as_u64() != Some(events as u64)
        || value["whole_stream_verified"] != false
    {
        return Err("verifier header acknowledgement mismatch".into());
    }
    Ok(())
}
#[cfg(test)]
fn event_ack(value: &Value, ordinal: usize, encoded: &Encoded, digest: &str) -> Result<(), String> {
    event_ack_with_codec(value, ordinal, encoded, digest, ProofCodec::Legacy)
}
fn event_ack_with_codec(
    value: &Value,
    ordinal: usize,
    encoded: &Encoded,
    digest: &str,
    codec: ProofCodec,
) -> Result<(), String> {
    event_ack_with_options(
        value,
        ordinal,
        encoded,
        digest,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn event_ack_with_options(
    value: &Value,
    ordinal: usize,
    encoded: &Encoded,
    digest: &str,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(value)?;
    if value["verified_event"].as_u64() != Some(ordinal as u64)
        || value["kind"].as_str() != Some(kind(encoded.kind))
        || value["index"].as_u64() != Some(encoded.index as u64)
        || value["proof_bytes"].as_u64() != Some(encoded.bytes.len() as u64)
        || value["proof_sha256"].as_str() != Some(digest)
        || value["whole_stream_verified"] != false
        || !value["verification_seconds"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v >= 0.0)
    {
        return Err("verifier event acknowledgement mismatch".into());
    }
    Ok(())
}
#[cfg(test)]
fn final_ack(value: &Value, events: usize, roots: usize) -> Result<(), String> {
    final_ack_with_codec(value, events, roots, ProofCodec::Legacy)
}
fn final_ack_with_codec(
    value: &Value,
    events: usize,
    roots: usize,
    codec: ProofCodec,
) -> Result<(), String> {
    final_ack_with_options(
        value,
        events,
        roots,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn final_ack_with_options(
    value: &Value,
    events: usize,
    roots: usize,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(value)?;
    if value["whole_stream_verified"] != true
        || value["verified_events"].as_u64() != Some(events as u64)
        || value["endpoint_roots"].as_u64() != Some(roots as u64)
        || ["tensor_roots", "native_openings", "masking_trees"]
            .iter()
            .any(|key| !value[*key].as_u64().is_some_and(|n| n > 0))
        || value["scope"].as_str()
            != Some(
                "one pinned fresh tiny CPU step; conditional native PCS/masking/ROM assumptions",
            )
        || value["aggregate_100_bit_theorem"].as_str()
            != Some("not established by this verification record")
    {
        return Err("verifier final receipt mismatch".into());
    }
    Ok(())
}
fn frame(writer: &mut ChildStdin, event: Event, encoded: &Encoded) -> Result<(), String> {
    let (tag, index, name) = label(event);
    if kind(encoded.kind) != name || encoded.index != index {
        return Err("producer event mismatch".into());
    }
    writer
        .write_all(&[tag])
        .and_then(|_| writer.write_all(&(index as u64).to_le_bytes()))
        .and_then(|_| writer.write_all(&(encoded.bytes.len() as u64).to_le_bytes()))
        .and_then(|_| writer.write_all(&encoded.bytes))
        .and_then(|_| writer.flush())
        .map_err(|_| "send proof frame".into())
}

fn run(
    output: &Path,
    native_root: &Path,
    fixture_name: &str,
    verifier_bin: &Path,
    options: ProofOptions,
    arithmetic_schedule: ArithmeticSchedule,
) -> Result<(), String> {
    arithmetic_schedule.ensure_supported()?;
    let started = Instant::now();
    let sources = options.receipt(evidence::source_manifest(
        &std::env::current_exe().map_err(|_| "producer path")?,
        verifier_bin,
    )?);
    let source_bytes = serde_json::to_vec_pretty(&sources).map_err(|_| "source encoding")?;
    save(&output.join("SOURCE_MANIFEST.json"), &source_bytes)?;
    let child_state = Arc::new(Mutex::new(None));
    let watchdog = Watchdog::new(Arc::clone(&child_state), output.to_path_buf(), options);
    watchdog.arm("fresh package preparation".into())?;
    let _child_guard = VerifierChild {
        state: Arc::clone(&child_state),
    };
    let words = fixture_words(&native_root.join(fixture_name))?;
    // This public run identifier contains no witness/entropy material. Hiding
    // commitment randomness is generated and retained solely inside the PCS.
    let mut run = Sha256::new();
    run.update(b"TINY792-SERIAL-STREAM-PUBLIC-FIXTURE-v1\0");
    run.update(tiny::NATIVE_ARTIFACTS_DIGEST);
    run.update(fixture_name.as_bytes());
    let prepared = endpoints::prepare(run.finalize().into(), words)
        .map_err(|_| "native endpoint preparation")?;
    let mut package = PreparedPackage::prepare_with_options(prepared, options)
        .map_err(|_| "package preparation")?;
    let options = package.options();
    let expected_bytes = package.expected().to_bytes();
    let header_bytes = package.header().to_bytes();
    if header_bytes.len() > MAX_HEADER_BYTES {
        return Err("header length".into());
    }
    save(&output.join("expected-statement.bin"), &expected_bytes)?;
    save(&output.join("header.bin"), &header_bytes)?;
    let graph_derived_roles = [Role::Labels, Role::GradientNorm, Role::ClippedGradients];
    let provenance = json!({
        "proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),
        "header_sha256":hex(&Sha256::digest(&header_bytes)),
        "native_captured_boundary_roles":tiny::role_specs().iter().filter(|spec| !graph_derived_roles.contains(&spec.role)).map(|spec| format!("{:?}", spec.role)).collect::<Vec<_>>(),
        "graph_derived_boundary_roles":graph_derived_roles.iter().map(|role| format!("{role:?}")).collect::<Vec<_>>(),
        "labels":"next-token offset one with wrap; independently cross-checked against the canonical numerical graph",
        "internal_role_status":"Labels, GradientNorm and ClippedGradients are internal graph-derived boundaries, not captured native return arrays; their proof events remain mandatory",
        "captured_outputs":"every available native output is checked exactly and never replaced by a graph-derived value"
    });
    save(
        &output.join("HEADER_METADATA.json"),
        &serde_json::to_vec_pretty(&provenance).map_err(|_| "header metadata encoding")?,
    )?;
    let event_schedule = package.plan().events.clone();
    let events = event_schedule.len();
    let endpoint_roots = package.plan().expected_openings.len();
    let manifest = json!({
        "proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),
        "source_manifest_sha256":hex(&Sha256::digest(&source_bytes)),
        "complete":false,
        "scope":"one pinned fresh tiny CPU step; stream is incomplete until the independent final receipt and successful verifier exit",
        "fixture":fixture_name,"expected_events":events,"endpoint_roots":endpoint_roots,"helper_roots":package.plan().helpers.len(),
        "statement_sha256":hex(&Sha256::digest(&expected_bytes)),"header_sha256":hex(&Sha256::digest(&header_bytes)),
        "graph_sha256":hex(&package.layout().graph_sha256),"layout_sha256":hex(&package.layout().digest()),"plan_sha256":hex(&package.plan().digest()),
        "arithmetic_schedule":arithmetic_schedule.label(),
        "rayon_workers":WORKERS,"per_stage_timeout_seconds":STAGE_LIMIT.as_secs(),"proof_payloads_saved":false,
        "preparation_seconds":started.elapsed().as_secs_f64(),"helper_preparation_seconds":package.preparation_seconds(),"whole_stream_verified":false,
        "boundary_provenance":provenance
    });
    save(
        &output.join("PUBLIC_MANIFEST.json"),
        &serde_json::to_vec_pretty(&manifest).map_err(|_| "manifest encoding")?,
    )?;
    let mut public_log = create(&output.join("events.jsonl"))?;
    let mut stages = create(&output.join("stages.jsonl"))?;
    let stderr = create(&output.join("verifier.stderr.log"))?;
    let mut child = Command::new(verifier_bin)
        .arg(output.join("expected-statement.bin"))
        .args(options.cli_args())
        .env("RAYON_NUM_THREADS", WORKERS.to_string())
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|_| "start independent verifier")?;
    let mut writer = child.stdin.take().ok_or("verifier input pipe")?;
    let mut reader = BufReader::new(child.stdout.take().ok_or("verifier output pipe")?);
    *child_state.lock().map_err(|_| "verifier state")? = Some(child);
    watchdog.arm("independent header verification".into())?;
    writer
        .write_all(options.fresh_magic())
        .and_then(|_| writer.write_all(&(header_bytes.len() as u64).to_le_bytes()))
        .and_then(|_| writer.write_all(&header_bytes))
        .and_then(|_| writer.flush())
        .map_err(|_| "send public header")?;
    let acknowledgement = ack(&mut reader)?;
    header_ack_with_options(&acknowledgement, events, options)?;
    let acknowledgement = options.receipt(acknowledgement);
    log(&mut public_log, &acknowledgement)?;
    drop(header_bytes);
    drop(expected_bytes);
    // One extra public payload may wait for the first pair member's ack.
    // No producer call occurs while that pending payload remains unsubmitted.
    let mut pending: VecDeque<(Event, Encoded)> = VecDeque::new();
    for (ordinal, &event) in event_schedule.iter().enumerate() {
        let (_, index, name) = label(event);
        watchdog.arm(format!("event {ordinal} {name}/{index}"))?;
        let event_started = Instant::now();
        let mut stage_failure = false;
        let encoded = if let Some((queued_event, encoded)) = pending.pop_front() {
            if queued_event != event {
                return Err("pending producer event mismatch".into());
            }
            encoded
        } else {
            if package.next_event() != Some(event) {
                return Err("producer event order or early EOF".into());
            }
            if arithmetic_schedule.pair_at(&event_schedule, ordinal) {
                #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
                {
                    use zkml_proto::private_training::tiny_transformer_package::concurrent::PairMode;
                    log(
                        &mut stages,
                        &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"ordinal":ordinal,"kind":"arithmetic-pair","index":index,"stage":"pair-construction-start","whole_stream_verified":false}),
                    )?;
                    let pair = package
                        .prove_next_arithmetic_pair(PairMode::Parallel)
                        .map_err(|_| {
                            format!(
                                "events {ordinal}/{} paired proving failed; package poisoned",
                                ordinal + 1
                            )
                        })?;
                    log(
                        &mut stages,
                        &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"ordinal":ordinal,"kind":"arithmetic-pair","index":index,"stage":"pair-construction-return","compilation_seconds":pair.compilation_seconds,"construction_makespan_seconds":pair.construction_makespan_seconds,"elapsed_seconds":event_started.elapsed().as_secs_f64(),"whole_stream_verified":false}),
                    )?;
                    let [first, second] = pair.packets;
                    pending.push_back((event_schedule[ordinal + 1], second));
                    first
                }
                #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
                {
                    return Err("paired arithmetic construction requires the CPU build".into());
                }
            } else {
                package.prove_event(event, &mut |stage| {
                    eprintln!("STREAM_EVENT {ordinal} {name}/{index} {stage}");
                    if log(&mut stages, &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"ordinal":ordinal,"kind":name,"index":index,"stage":stage,"elapsed_seconds":event_started.elapsed().as_secs_f64(),"whole_stream_verified":false})).is_err() { stage_failure = true; }
                }).map_err(|_| format!("event {ordinal} proving failed; package poisoned"))?
            }
        };
        if stage_failure {
            return Err("public stage log failed; package cannot resume".into());
        }
        let digest = hex(&Sha256::digest(&encoded.bytes));
        let sending = Instant::now();
        frame(&mut writer, event, &encoded)?;
        let acknowledgement = ack(&mut reader)?;
        event_ack_with_options(&acknowledgement, ordinal, &encoded, &digest, options)?;
        let acknowledgement = options.receipt(acknowledgement);
        let root_counts = encoded
            .root_counts
            .iter()
            .map(|count| {
                let (class, slot) = match count.root {
                    RootRef::Boundary(i) => ("boundary", i),
                    RootRef::Helper(i) => ("helper", i),
                };
                json!({"class":class,"slot":slot,"used":count.used,"planned":count.planned})
            })
            .collect::<Vec<_>>();
        log(
            &mut public_log,
            &json!({
                "proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"ordinal":ordinal,"kind":name,"index":index,"proof_bytes":encoded.bytes.len(),"proof_sha256":digest,
                "compilation_seconds":encoded.timings.compilation_seconds,"proving_with_self_checks_seconds":encoded.timings.proving_with_self_checks_seconds,
                "serialization_seconds":encoded.timings.serialization_seconds,"producer_seconds":encoded.timings.total_seconds,
                "send_and_independent_ack_seconds":sending.elapsed().as_secs_f64(),"event_seconds":event_started.elapsed().as_secs_f64(),
                "independent_ack":acknowledgement,"root_counts":root_counts,"whole_stream_verified":false
            }),
        )?;
        // At most one already-constructed pair member waits for its own ack.
        // No new construction starts until that public payload is drained.
        drop(encoded);
    }
    if !pending.is_empty() || package.next_event().is_some() {
        return Err("producer has trailing events".into());
    }
    watchdog.arm("independent final inventory and child exit".into())?;
    drop(writer);
    let receipt = ack(&mut reader)?;
    final_ack_with_options(&receipt, events, endpoint_roots, options)?;
    let mut extra = [0u8; 1];
    if reader.read(&mut extra).map_err(|_| "read verifier EOF")? != 0 {
        return Err("verifier trailing output".into());
    }
    if !_child_guard.wait()?.success() {
        return Err("independent verifier failed".into());
    }
    let receipt = options.receipt(receipt);
    // This is the sole successful record. Host checks and per-event self
    // verification never supply whole_stream_verified=true.
    save(
        &output.join("VERIFIED.json"),
        &serde_json::to_vec_pretty(&receipt).map_err(|_| "receipt encoding")?,
    )?;
    log(&mut public_log, &receipt)?;
    evidence::finalize_manifest(output, "PUBLIC_MANIFEST.json", &receipt)?;
    println!("{receipt}");
    Ok(())
}
fn main() {
    let raw_args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (args, options, arithmetic_schedule) = match concurrent_cli::parse(&raw_args).and_then(
        |(args, schedule)| {
            schedule.ensure_supported()?;
            let (args, options) = ProofOptions::parse_cli(&args, 4)?;
            Ok((args.to_vec(), options, schedule))
        },
    ) {
        Ok(value) => value,
        Err(error) => {
            eprintln!(
                "usage: tiny_transformer_stream NATIVE_ROOT FIXTURE VERIFIER_BIN OUTPUT_DIR [--codec legacy|compact] [--mask-profile separate|packed] [--arithmetic-schedule serial|pair]: {error}"
            );
            std::process::exit(1);
        }
    };
    let Some(fixture) = args[1].to_str() else {
        eprintln!("Invalid fixture name");
        std::process::exit(1);
    };
    if !relative_path(Path::new(fixture)) {
        eprintln!("Invalid fixture name");
        std::process::exit(1);
    }
    let output = Path::new(&args[3]);
    if std::fs::create_dir(output).is_err() {
        eprintln!("Output directory must be new and its parent must exist");
        std::process::exit(1);
    }
    if rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build_global()
        .is_err()
    {
        eprintln!("Cannot initialize four proof workers");
        std::process::exit(1);
    }
    if let Err(error) = run(
        output,
        Path::new(&args[0]),
        fixture,
        Path::new(&args[2]),
        options,
        arithmetic_schedule,
    ) {
        let _ = save(&output.join("FAILURE.json"), &serde_json::to_vec_pretty(&json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"arithmetic_schedule":arithmetic_schedule.label(),"failed":true,"whole_stream_verified":false,"reason":error,"resume_allowed":false})).unwrap_or_default());
        eprintln!("Stream failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_proto::private_training::tiny_transformer_package::Timings;

    #[test]
    fn event_ack_binds_each_framed_field_and_never_accepts_early_success() {
        let encoded = Encoded {
            bytes: vec![1, 2, 3],
            kind: Kind::WordJoin,
            index: 7,
            root_counts: vec![],
            timings: Timings::default(),
        };
        let digest = hex(&Sha256::digest(&encoded.bytes));
        let valid = json!({"verified_event":12,"kind":"word-join","index":7,"proof_bytes":3,"proof_sha256":digest,"verification_seconds":0.1,"whole_stream_verified":false});
        event_ack(&valid, 12, &encoded, &digest).unwrap();
        for (field, bad) in [
            ("verified_event", json!(13)),
            ("kind", json!("input")),
            ("index", json!(8)),
            ("proof_bytes", json!(4)),
            ("proof_sha256", json!("00")),
            ("verification_seconds", json!(-1)),
            ("whole_stream_verified", json!(true)),
        ] {
            let mut changed = valid.clone();
            changed[field] = bad;
            assert!(
                event_ack(&changed, 12, &encoded, &digest).is_err(),
                "{field}"
            );
        }
    }
    #[test]
    fn acknowledgements_are_bounded_complete_json_lines() {
        assert!(ack(&mut &b"{}\n"[..]).is_ok());
        for bad in [&b"{}"[..], &b"[]\n"[..], &b"bad\n"[..], &b""[..]] {
            assert!(ack(&mut &bad[..]).is_err());
        }
        assert!(ack(&mut vec![b'x'; MAX_ACK_BYTES + 1].as_slice()).is_err());
        assert!(!relative_path(Path::new("../fixture")));
        assert!(!relative_path(Path::new("/fixture")));
        assert!(relative_path(Path::new("ordinary-final-001")));
    }
    #[test]
    fn accepted_header_followed_by_child_eof_is_not_a_receipt() {
        let mut reader =
            &b"{\"header_accepted\":true,\"expected_events\":2,\"whole_stream_verified\":false}\n"
                [..];
        header_ack(&ack(&mut reader).unwrap(), 2).unwrap();
        assert!(ack(&mut reader).is_err());
    }
    #[test]
    fn final_receipt_requires_independent_complete_inventory_schema() {
        let receipt = json!({"whole_stream_verified":true,"verified_events":234,"endpoint_roots":261,"tensor_roots":300,"native_openings":1000,"masking_trees":2000,"scope":"one pinned fresh tiny CPU step; conditional native PCS/masking/ROM assumptions","aggregate_100_bit_theorem":"not established by this verification record"});
        final_ack(&receipt, 234, 261).unwrap();
        for field in [
            "whole_stream_verified",
            "verified_events",
            "endpoint_roots",
            "tensor_roots",
            "native_openings",
            "masking_trees",
            "scope",
            "aggregate_100_bit_theorem",
        ] {
            let mut changed = receipt.clone();
            changed.as_object_mut().unwrap().remove(field);
            assert!(final_ack(&changed, 234, 261).is_err(), "{field}");
        }
        assert!(final_ack(&receipt, 233, 261).is_err());
        assert!(final_ack(&receipt, 234, 260).is_err());
        assert!(
            header_ack(
                &json!({"header_accepted":true,"expected_events":234,"whole_stream_verified":true}),
                234
            )
            .is_err()
        );
    }
    #[test]
    #[ignore = "requires TINY_TRANSFORMER_NATIVE_ROOT with canonical raw fixtures; no commitments or proofs"]
    fn exact_native_fixture_loader_covers_all_roles_without_repairing_captured_outputs() {
        let native = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").unwrap();
        let specs = tiny::role_specs();
        for name in ["ordinary-final-001", "repeated-final-001"] {
            let words = fixture_words(&Path::new(&native).join(name)).unwrap();
            assert_eq!(words.len(), specs.len());
            assert!(
                words
                    .iter()
                    .zip(&specs)
                    .all(|(words, spec)| words.len() == spec.words)
            );
            let tokens = &words[specs
                .iter()
                .position(|spec| spec.role == Role::Tokens)
                .unwrap()];
            let labels = &words[specs
                .iter()
                .position(|spec| spec.role == Role::Labels)
                .unwrap()];
            assert_eq!(labels, &[tokens[1], tokens[2], tokens[3], tokens[0]]);
            println!(
                "{name}: all {} endpoint roles loaded; captured graph outputs checked, three internal roles derived; no commitments or proofs",
                specs.len()
            );
        }
    }
}

#[cfg(test)]
mod codec_ack_tests {
    use super::*;
    #[test]
    fn compact_header_event_and_final_acknowledgements_require_matching_codec() {
        let header =
            json!({"header_accepted":true,"expected_events":2,"whole_stream_verified":false});
        header_ack(&header, 2).unwrap();
        assert!(header_ack_with_codec(&header, 2, ProofCodec::Compact).is_err());
        header_ack_with_codec(
            &ProofCodec::Compact.receipt(header.clone()),
            2,
            ProofCodec::Compact,
        )
        .unwrap();
        assert!(
            header_ack_with_codec(&ProofCodec::Legacy.receipt(header), 2, ProofCodec::Compact)
                .is_err()
        );
        let encoded = Encoded {
            bytes: vec![1, 2, 3],
            kind: Kind::WordJoin,
            index: 7,
            root_counts: vec![],
            timings: zkml_proto::private_training::tiny_transformer_package::Timings::default(),
        };
        let digest = hex(&Sha256::digest(&encoded.bytes));
        let event = json!({"verified_event":12,"kind":"word-join","index":7,"proof_bytes":3,
            "proof_sha256":digest,"verification_seconds":0.1,"whole_stream_verified":false});
        event_ack(&event, 12, &encoded, &digest).unwrap();
        assert!(event_ack_with_codec(&event, 12, &encoded, &digest, ProofCodec::Compact).is_err());
        let event = ProofCodec::Compact.receipt(event);
        event_ack_with_codec(&event, 12, &encoded, &digest, ProofCodec::Compact).unwrap();
        assert!(event_ack(&event, 12, &encoded, &digest).is_err());
        let final_record = json!({"whole_stream_verified":true,"verified_events":2,"endpoint_roots":3,
            "tensor_roots":4,"native_openings":5,"masking_trees":6,
            "scope":"one pinned fresh tiny CPU step; conditional native PCS/masking/ROM assumptions",
            "aggregate_100_bit_theorem":"not established by this verification record"});
        final_ack(&final_record, 2, 3).unwrap();
        assert!(final_ack_with_codec(&final_record, 2, 3, ProofCodec::Compact).is_err());
        let final_record = ProofCodec::Compact.receipt(final_record);
        final_ack_with_codec(&final_record, 2, 3, ProofCodec::Compact).unwrap();
        assert!(final_ack(&final_record, 2, 3).is_err());
    }
}

#[cfg(test)]
mod packed_ack_tests {
    use super::*;
    use zkml_reduction::adamw_logup_gkr::MaskProfile;
    #[test]
    fn fresh_header_event_and_final_acknowledgements_bind_the_mask_profile() {
        let encoded = Encoded {
            bytes: vec![1, 2, 3],
            kind: Kind::WordJoin,
            index: 7,
            root_counts: vec![],
            timings: zkml_proto::private_training::tiny_transformer_package::Timings::default(),
        };
        let digest = hex(&Sha256::digest(&encoded.bytes));
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let selected = ProofOptions::new(codec, MaskProfile::PackedV1);
            let separate = ProofOptions::new(codec, MaskProfile::SeparateV1);
            let records = [
                json!({"header_accepted":true,"expected_events":2,"whole_stream_verified":false}),
                json!({"verified_event":12,"kind":"word-join","index":7,"proof_bytes":3,
                    "proof_sha256":digest,"verification_seconds":0.1,"whole_stream_verified":false}),
                json!({"whole_stream_verified":true,"verified_events":2,"endpoint_roots":3,
                    "tensor_roots":4,"native_openings":5,"masking_trees":6,
                    "scope":"one pinned fresh tiny CPU step; conditional native PCS/masking/ROM assumptions",
                    "aggregate_100_bit_theorem":"not established by this verification record"}),
            ];
            for (stage, record) in records.iter().enumerate() {
                let check = |v: &Value, options| match stage {
                    0 => header_ack_with_options(v, 2, options),
                    1 => event_ack_with_options(v, 12, &encoded, &digest, options),
                    _ => final_ack_with_options(v, 2, 3, options),
                };
                assert!(check(record, selected).is_err());
                assert!(check(&separate.receipt(record.clone()), selected).is_err());
                let stamped = selected.receipt(record.clone());
                check(&stamped, selected).unwrap();
                assert!(check(&stamped, separate).is_err());
                for invalid in [
                    None,
                    Some(json!("separate-v1")),
                    Some(json!(null)),
                    Some(json!(1)),
                ] {
                    let mut changed = stamped.clone();
                    if let Some(value) = invalid {
                        changed["mask_profile"] = value;
                    } else {
                        changed.as_object_mut().unwrap().remove("mask_profile");
                    }
                    assert!(check(&changed, selected).is_err());
                }
            }
        }
    }
}
