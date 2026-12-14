//! Two consecutive native CPU steps, verified serially with a full checkpoint
//! join. Public fixture diagnostics only; no proof payloads are retained.
#[path = "tiny_transformer_stream/concurrent_cli.rs"]
mod concurrent_cli;
#[path = "tiny_transformer_stream/evidence.rs"]
mod evidence;
use concurrent_cli::ArithmeticSchedule;
#[path = "tiny_transformer_stream/carried_fixture.rs"]
mod fixture;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};
use zkml_proto::private_training::{
    tiny_transformer_model as endpoints,
    tiny_transformer_package::{Encoded, Event, Kind, carried::PreparedChain},
};
use zkml_reduction::private_training::{
    tiny_transformer::{self as tiny, ExecutionStep},
    tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
    tiny_transformer_package::{
        self as package, carried,
        codec::{ProofCodec, ProofOptions},
    },
};
const STAGE_LIMIT: Duration = Duration::from_secs(30 * 60);
const MAX_ACK_BYTES: usize = 1 << 20;
fn hex(v: &[u8]) -> String {
    v.iter().map(|b| format!("{b:02x}")).collect()
}
fn save(path: &Path, data: &[u8]) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_all(data).map_err(|e| e.to_string())?;
    f.flush().map_err(|e| e.to_string())
}
fn put(w: &mut impl Write, n: usize) -> Result<(), String> {
    w.write_all(&(n as u64).to_le_bytes())
        .map_err(|e| e.to_string())
}
fn frame(
    w: &mut impl Write,
    step: usize,
    tag: u8,
    index: usize,
    payload: &[u8],
) -> Result<(), String> {
    w.write_all(&[step as u8, tag]).map_err(|e| e.to_string())?;
    put(w, index)?;
    put(w, payload.len())?;
    w.write_all(payload).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}
fn record(w: &mut impl Write, v: &Value) -> Result<(), String> {
    serde_json::to_writer(&mut *w, v).map_err(|e| e.to_string())?;
    w.write_all(b"\n").map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}
fn label(e: Event) -> (u8, usize) {
    match e {
        Event::Input(i) => (0, i),
        Event::WordJoin(i) => (1, i),
        Event::Arithmetic(i) => (2, i),
    }
}
#[cfg(test)]
fn check_ack(
    v: &Value,
    step: usize,
    tag: u8,
    index: usize,
    size: usize,
    hash: &str,
) -> Result<(), String> {
    check_ack_with_codec(v, step, tag, index, size, hash, ProofCodec::Legacy)
}
fn check_ack_with_codec(
    v: &Value,
    step: usize,
    tag: u8,
    index: usize,
    size: usize,
    hash: &str,
    codec: ProofCodec,
) -> Result<(), String> {
    check_ack_with_options(
        v,
        step,
        tag,
        index,
        size,
        hash,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn check_ack_with_options(
    v: &Value,
    step: usize,
    tag: u8,
    index: usize,
    size: usize,
    hash: &str,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(v)?;
    if v["step"].as_u64() != Some(step as u64)
        || v["tag"].as_u64() != Some(tag as u64)
        || v["index"].as_u64() != Some(index as u64)
        || v["proof_bytes"].as_u64() != Some(size as u64)
        || v["proof_sha256"].as_str() != Some(hash)
        || v["whole_chain_verified"].as_bool() != Some(false)
    {
        return Err("verifier event acknowledgement mismatch".into());
    }
    Ok(())
}
fn check_header_ack(v: &Value, events: usize, codec: ProofCodec) -> Result<(), String> {
    check_header_ack_with_options(
        v,
        events,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn check_header_ack_with_options(
    v: &Value,
    events: usize,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(v)?;
    if v["headers_accepted"] != true
        || v["events"].as_u64() != Some(events as u64)
        || v["whole_chain_verified"] != false
    {
        return Err("chain header acknowledgement mismatch".into());
    }
    Ok(())
}
fn check_final_ack(
    v: &Value,
    manifest: &Value,
    events: usize,
    codec: ProofCodec,
) -> Result<(), String> {
    check_final_ack_with_options(
        v,
        manifest,
        events,
        ProofOptions::new(
            codec,
            zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
        ),
    )
}
fn check_final_ack_with_options(
    v: &Value,
    manifest: &Value,
    events: usize,
    options: ProofOptions,
) -> Result<(), String> {
    options.check_receipt(v)?;
    if v["whole_chain_verified"] != true
        || v["training_steps"] != 2
        || v["verified_events"].as_u64() != Some(events as u64)
        || v["handoff_pairs"] != 26982
        || v["handoff_roots"] != 28
        || v["expected_chain_sha256"] != manifest["expected_chain_sha256"]
        || v["header_sha256"] != manifest["header_sha256"]
    {
        return Err("complete chain receipt mismatch".into());
    }
    Ok(())
}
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
                        // This path bypasses normal error unwinding; retain a
                        // public failure marker before terminating the producer.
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

fn publish_receipt(out: &Path, receipt: &Value) -> Result<(), String> {
    let pending = out.join("VERIFIED.pending.json");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pending)
        .map_err(|e| e.to_string())?;
    file.write_all(&serde_json::to_vec_pretty(receipt).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    if out.join("VERIFIED.json").exists() {
        return Err("success receipt already exists".into());
    }
    fs::rename(pending, out.join("VERIFIED.json")).map_err(|e| e.to_string())
}
fn check(native: &Path) -> Result<Value, String> {
    let mut results = Vec::new();
    for name in ["ordinary", "repeated-token"] {
        let mut all = Vec::new();
        for step in [ExecutionStep::Fresh, ExecutionStep::CarriedSecond] {
            let words = fixture::load_step(&native.join(name), step)?;
            let recipe = model::recipe_for(step).map_err(|e| format!("recipe: {e:?}"))?;
            let l = layout::plan(&recipe).map_err(|e| format!("layout: {e:?}"))?;
            let p = package::Plan::from_layout(&l).map_err(|e| format!("plan: {e:?}"))?;
            results.push(json!({"fixture":name,"step":format!("{step:?}"),"native_word_comparison":true,"graph_sha256":hex(&recipe.graph.digest().map_err(|e|format!("graph: {e:?}"))?),"layout_sha256":hex(&l.digest()),"plan_sha256":hex(&p.digest()),"nodes":recipe.graph.nodes.len(),"parts":l.parts.len(),"pages":l.page_count,"events":p.events.len()}));
            all.push(words);
        }
        for (old, new) in carried::state_pairs() {
            let oi = tiny::role_specs()
                .iter()
                .position(|s| s.role == old)
                .unwrap();
            let ni = tiny::role_specs()
                .iter()
                .position(|s| s.role == new)
                .unwrap();
            if all[0][oi] != all[1][ni] {
                return Err(format!("{name} checkpoint {old:?}->{new:?} differs"));
            }
        }
    }
    Ok(json!({"native_comparison_and_full_handoff":true,"proof_generated":false,"results":results}))
}
fn run(
    native: &Path,
    name: &str,
    out: &Path,
    verifier: &Path,
    options: ProofOptions,
    arithmetic_schedule: ArithmeticSchedule,
) -> Result<(), String> {
    arithmetic_schedule.ensure_supported()?;
    if !["ordinary", "repeated-token"].contains(&name) {
        return Err("unknown public fixture".into());
    }
    fs::create_dir(out).map_err(|e| format!("reserve output directory: {e}"))?;
    let result = run_inner(native, name, out, verifier, options, arithmetic_schedule);
    if let Err(error) = &result {
        let _=save(&out.join("FAILURE.json"),&serde_json::to_vec_pretty(&json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"arithmetic_schedule":arithmetic_schedule.label(),"failed":true,"whole_chain_verified":false,"reason":error,"resume_allowed":false})).unwrap());
    }
    result
}
fn run_inner(
    native: &Path,
    name: &str,
    out: &Path,
    verifier: &Path,
    options: ProofOptions,
    arithmetic_schedule: ArithmeticSchedule,
) -> Result<(), String> {
    arithmetic_schedule.ensure_supported()?;
    let started = Instant::now();
    let sources = options.receipt(evidence::source_manifest(
        &std::env::current_exe().map_err(|_| "producer path")?,
        verifier,
    )?);
    let source_bytes = serde_json::to_vec_pretty(&sources).map_err(|_| "source encoding")?;
    save(&out.join("SOURCE_MANIFEST.json"), &source_bytes)?;
    let child_state = Arc::new(Mutex::new(None));
    let watchdog = Watchdog::new(Arc::clone(&child_state), out.to_path_buf(), options);
    let child_guard = VerifierChild {
        state: Arc::clone(&child_state),
    };
    watchdog.arm("carried package preparation".into())?;
    let first = fixture::load_step(&native.join(name), ExecutionStep::Fresh)?;
    let second = fixture::load_step(&native.join(name), ExecutionStep::CarriedSecond)?;
    let mut h = Sha256::new();
    h.update(b"TINY792-TWO-STEP-PUBLIC-FIXTURE-v1\0");
    h.update(zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST);
    h.update(name.as_bytes());
    let run: [u8; 32] = h.finalize().into();
    let first = endpoints::prepare_for(ExecutionStep::Fresh, run, first)
        .map_err(|e| format!("first endpoints: {e:?}"))?;
    let second = endpoints::prepare_for(ExecutionStep::CarriedSecond, run, second)
        .map_err(|e| format!("second endpoints: {e:?}"))?;
    let mut chain = PreparedChain::prepare_with_options(first, second, options)
        .map_err(|e| format!("chain preparation: {e:?}"))?;
    let options = chain.options();
    let expected = chain.expected();
    let headers = chain.headers();
    let events = (0..2)
        .map(|i| chain.step(i).unwrap().plan().events.len())
        .sum::<usize>()
        + 1;
    save(&out.join("expected.chain"), &expected.to_bytes())?;
    for (i, header) in headers.iter().enumerate() {
        save(&out.join(format!("step-{i}.header")), &header.to_bytes())?;
    }
    let producer_binary =
        fs::read(std::env::current_exe().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let producer_sha = hex(&Sha256::digest(producer_binary));
    let header_sha = headers.iter().map(|h| hex(&h.digest())).collect::<Vec<_>>();
    let plan_sha = (0..2)
        .map(|i| hex(&chain.step(i).unwrap().plan().digest()))
        .collect::<Vec<_>>();
    let layout_sha = (0..2)
        .map(|i| hex(&chain.step(i).unwrap().layout().digest()))
        .collect::<Vec<_>>();
    let graph_sha = headers
        .iter()
        .map(|h| hex(&h.graph_sha256))
        .collect::<Vec<_>>();
    let binary = fs::read(verifier).map_err(|e| e.to_string())?;
    let event_schedule = (0..2)
        .flat_map(|step| {
            chain
                .step(step)
                .unwrap()
                .plan()
                .events
                .iter()
                .map(move |&event| {
                    let (tag, index) = label(event);
                    json!([step, tag, index])
                })
        })
        .chain(std::iter::once(json!([2, 3, 0])))
        .collect::<Vec<_>>();
    let manifest = json!({"event_schedule":event_schedule,"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"arithmetic_schedule":arithmetic_schedule.label(),"version":"tiny792-two-step-native-cpu-chain-v1","fixture":name,"architecture_public":true,"public_development_fixture":true,"expected_chain_sha256":hex(&Sha256::digest(expected.to_bytes())),"verifier_binary_sha256":hex(&Sha256::digest(binary)),"native_approval_sha256":hex(&zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST),"producer_binary_sha256":producer_sha,"source_manifest_sha256":hex(&Sha256::digest(&source_bytes)),"header_sha256":header_sha,"graph_sha256":graph_sha,"layout_sha256":layout_sha,"plan_sha256":plan_sha,"workers":4,"stage_timeout_seconds":STAGE_LIMIT.as_secs(),"expected_events":events,"handoff_pairs":carried::carry_plan().map_err(|e|format!("carry plan: {e:?}"))?.pairs.len(),"proof_payloads":"streamed to independent verifier and discarded","zero_knowledge_claim":false,"aggregate_100_bit_claim":false,"complete":false});
    save(
        &out.join("MANIFEST.json"),
        &serde_json::to_vec_pretty(&manifest).unwrap(),
    )?;
    let mut log = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out.join("events.jsonl"))
        .map_err(|e| e.to_string())?;
    let stderr = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out.join("verifier.stderr.log"))
        .map_err(|e| e.to_string())?;
    let mut child = Command::new(verifier)
        .arg(out.join("expected.chain"))
        .args(options.cli_args())
        .env("RAYON_NUM_THREADS", "4")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut writer = child.stdin.take().ok_or("verifier input pipe")?;
    let mut reader = BufReader::new(child.stdout.take().ok_or("verifier output pipe")?);
    *child_state.lock().map_err(|_| "child state")? = Some(child);
    writer
        .write_all(options.chain_magic())
        .map_err(|e| e.to_string())?;
    for header in &headers {
        let bytes = header.to_bytes();
        put(&mut writer, bytes.len())?;
        writer.write_all(&bytes).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    let header_ack = ack(&mut reader)?;
    check_header_ack_with_options(&header_ack, events, options)?;
    record(&mut log, &options.receipt(header_ack))?;
    for step in 0..2 {
        let schedule = chain
            .step(step)
            .map_err(|e| format!("step: {e:?}"))?
            .plan()
            .events
            .clone();
        let mut pending: VecDeque<(Event, Encoded)> = VecDeque::new();
        for (ordinal, &event) in schedule.iter().enumerate() {
            let (tag, index) = label(event);
            watchdog.arm(format!("step{step} tag{tag} packet{index}"))?;
            let packet = if let Some((queued_event, packet)) = pending.pop_front() {
                if queued_event != event {
                    return Err("pending carried producer event mismatch".into());
                }
                packet
            } else {
                if chain
                    .step(step)
                    .map_err(|e| format!("step: {e:?}"))?
                    .next_event()
                    != Some(event)
                {
                    return Err("carried producer event order or early EOF".into());
                }
                if arithmetic_schedule.pair_at(&schedule, ordinal) {
                    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
                    {
                        use zkml_proto::private_training::tiny_transformer_package::concurrent::PairMode;
                        record(
                            &mut log,
                            &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"step":step,"ordinal":ordinal,"stage":"pair-construction-start","index":index,"whole_chain_verified":false}),
                        )?;
                        let pair = chain
                            .prove_next_arithmetic_pair(step, PairMode::Parallel)
                            .map_err(|e| format!("prove step{step} pair {index}: {e:?}"))?;
                        record(
                            &mut log,
                            &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"step":step,"ordinal":ordinal,"stage":"pair-construction-return","index":index,"compilation_seconds":pair.compilation_seconds,"construction_makespan_seconds":pair.construction_makespan_seconds,"whole_chain_verified":false}),
                        )?;
                        let [first, second] = pair.packets;
                        pending.push_back((schedule[ordinal + 1], second));
                        first
                    }
                    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
                    {
                        return Err("paired arithmetic construction requires the CPU build".into());
                    }
                } else {
                    chain
                        .prove_event(step, event, &mut |stage| {
                            eprintln!("step{step} packet{index}: {stage}")
                        })
                        .map_err(|e| format!("prove step{step} {event:?}: {e:?}"))?
                }
            };
            let packet_tag = match packet.kind {
                Kind::Input => 0,
                Kind::WordJoin => 1,
                Kind::Arithmetic => 2,
            };
            if packet_tag != tag || packet.index != index {
                return Err("carried producer packet does not match its event".into());
            }
            let hash = hex(&Sha256::digest(&packet.bytes));
            let size = packet.bytes.len();
            frame(&mut writer, step, tag, index, &packet.bytes)?;
            let ack = ack(&mut reader)?;
            check_ack_with_options(&ack, step, tag, index, size, &hash, options)?;
            record(
                &mut log,
                &json!({"proof_codec":options.codec.label(),"mask_profile":options.mask_profile_label(),"verification":options.receipt(ack),"compilation_seconds":packet.timings.compilation_seconds,"proving_with_self_checks_seconds":packet.timings.proving_with_self_checks_seconds,"serialization_seconds":packet.timings.serialization_seconds,"total_seconds":packet.timings.total_seconds,"root_counts":packet.root_counts.iter().map(|c|json!({"root":format!("{:?}",c.root),"used":c.used,"planned":c.planned})).collect::<Vec<_>>()}),
            )?;
            drop(packet);
        }
        if !pending.is_empty()
            || chain
                .step(step)
                .map_err(|e| format!("step: {e:?}"))?
                .next_event()
                .is_some()
        {
            return Err("carried producer has trailing events".into());
        }
    }
    watchdog.arm("complete checkpoint handoff".into())?;
    let proof = chain
        .prove_handoff_packet()
        .map_err(|e| format!("prove handoff: {e:?}"))?;
    let payload = chain
        .options()
        .encode_join(&proof)
        .map_err(|e| format!("handoff encode: {e:?}"))?;
    drop(proof);
    let hash = hex(&Sha256::digest(&payload));
    let size = payload.len();
    frame(&mut writer, 2, 3, 0, &payload)?;
    drop(payload);
    let acknowledgement = ack(&mut reader)?;
    check_ack_with_options(&acknowledgement, 2, 3, 0, size, &hash, options)?;
    record(&mut log, &options.receipt(acknowledgement))?;
    drop(writer);
    watchdog.arm("chain EOF and final receipt".into())?;
    let mut receipt = ack(&mut reader)?;
    check_final_ack_with_options(&receipt, &manifest, events, options)?;
    let mut extra = [0u8; 1];
    if reader.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing verifier output".into());
    }
    if !child_guard.wait()?.success() {
        return Err("independent chain verifier failed".into());
    }
    receipt = options.receipt(receipt);
    receipt["total_seconds"] = json!(started.elapsed().as_secs_f64());
    record(&mut log, &receipt)?;
    publish_receipt(out, &receipt)?;
    evidence::finalize_manifest(out, "MANIFEST.json", &receipt)?;
    println!("{receipt}");
    drop(watchdog);
    Ok(())
}
fn main() {
    let raw_args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let result = (|| {
        let (args, arithmetic_schedule) = concurrent_cli::parse(&raw_args)?;
        arithmetic_schedule.ensure_supported()?;
        let checking = args.first().is_some_and(|arg| arg == "--check");
        let (args, options) = ProofOptions::parse_cli(&args, if checking { 2 } else { 4 })?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global()
            .map_err(|_| "cannot initialize four proof workers".to_string())?;
        if checking {
            check(Path::new(&args[1])).map(|value| println!("{}", options.receipt(value)))
        } else {
            run(
                Path::new(&args[0]),
                &args[1].to_string_lossy(),
                Path::new(&args[2]),
                Path::new(&args[3]),
                options,
                arithmetic_schedule,
            )
        }
    })();
    if let Err(e) = result {
        eprintln!(
            "Carried chain failed: {e}; usage: tiny_transformer_carried_stream --check NATIVE_ROOT | NATIVE_ROOT ordinary|repeated-token OUTPUT NEW_VERIFIER_BINARY [--codec legacy|compact] [--mask-profile separate|packed] [--arithmetic-schedule serial|pair]"
        );
        std::process::exit(1);
    }
}

#[cfg(test)]
mod codec_ack_tests {
    use super::*;
    #[test]
    fn carried_compact_acknowledgements_bind_codec_at_each_stage() {
        let header = json!({"headers_accepted":true,"events":3,"whole_chain_verified":false});
        check_header_ack(&header, 3, ProofCodec::Legacy).unwrap();
        assert!(check_header_ack(&header, 3, ProofCodec::Compact).is_err());
        check_header_ack(
            &ProofCodec::Compact.receipt(header.clone()),
            3,
            ProofCodec::Compact,
        )
        .unwrap();
        assert!(
            check_header_ack(&ProofCodec::Compact.receipt(header), 3, ProofCodec::Legacy).is_err()
        );
        let event = json!({"step":1,"tag":2,"index":3,"proof_bytes":4,"proof_sha256":"ab","whole_chain_verified":false});
        check_ack(&event, 1, 2, 3, 4, "ab").unwrap();
        assert!(check_ack_with_codec(&event, 1, 2, 3, 4, "ab", ProofCodec::Compact).is_err());
        let event = ProofCodec::Compact.receipt(event);
        check_ack_with_codec(&event, 1, 2, 3, 4, "ab", ProofCodec::Compact).unwrap();
        assert!(check_ack(&event, 1, 2, 3, 4, "ab").is_err());
        let manifest =
            json!({"expected_chain_sha256":"expected","header_sha256":["first","second"]});
        let receipt = json!({"whole_chain_verified":true,"training_steps":2,"verified_events":3,
            "handoff_pairs":26982,"handoff_roots":28,"expected_chain_sha256":"expected",
            "header_sha256":["first","second"]});
        check_final_ack(&receipt, &manifest, 3, ProofCodec::Legacy).unwrap();
        assert!(check_final_ack(&receipt, &manifest, 3, ProofCodec::Compact).is_err());
        let mut receipt = ProofCodec::Compact.receipt(receipt);
        check_final_ack(&receipt, &manifest, 3, ProofCodec::Compact).unwrap();
        assert!(check_final_ack(&receipt, &manifest, 3, ProofCodec::Legacy).is_err());
        receipt["header_sha256"] = json!(["other", "second"]);
        assert!(check_final_ack(&receipt, &manifest, 3, ProofCodec::Compact).is_err());
    }
}

#[cfg(test)]
mod packed_ack_tests {
    use super::*;
    use zkml_reduction::adamw_logup_gkr::MaskProfile;
    #[test]
    fn carried_header_event_handoff_and_final_acknowledgements_bind_profile() {
        let manifest =
            json!({"expected_chain_sha256":"expected","header_sha256":["first","second"]});
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let selected = ProofOptions::new(codec, MaskProfile::PackedV1);
            let separate = ProofOptions::new(codec, MaskProfile::SeparateV1);
            let records = [
                json!({"headers_accepted":true,"events":3,"whole_chain_verified":false}),
                json!({"step":1,"tag":2,"index":3,"proof_bytes":4,"proof_sha256":"ab","whole_chain_verified":false}),
                json!({"step":2,"tag":3,"index":0,"proof_bytes":4,"proof_sha256":"ab","whole_chain_verified":false}),
                json!({"whole_chain_verified":true,"training_steps":2,"verified_events":3,
                    "handoff_pairs":26982,"handoff_roots":28,"expected_chain_sha256":"expected",
                    "header_sha256":["first","second"]}),
            ];
            for (stage, record) in records.iter().enumerate() {
                let check = |v: &Value, options| match stage {
                    0 => check_header_ack_with_options(v, 3, options),
                    1 => check_ack_with_options(v, 1, 2, 3, 4, "ab", options),
                    2 => check_ack_with_options(v, 2, 3, 0, 4, "ab", options),
                    _ => check_final_ack_with_options(v, &manifest, 3, options),
                };
                assert!(check(record, selected).is_err());
                assert!(check(&separate.receipt(record.clone()), selected).is_err());
                let stamped = selected.receipt(record.clone());
                check(&stamped, selected).unwrap();
                assert!(check(&stamped, separate).is_err());
                let mut missing = stamped.clone();
                missing.as_object_mut().unwrap().remove("mask_profile");
                assert!(check(&missing, selected).is_err());
                let mut changed = stamped;
                changed["mask_profile"] = json!("separate-v1");
                assert!(check(&changed, selected).is_err());
            }
        }
    }
}
