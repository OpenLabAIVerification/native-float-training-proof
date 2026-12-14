//! Explicitly invoked all116-parameter proof run with a separate verifier.
//! Fixtures are public test data; this is not a private-data training runner.
//! FULL_STREAM_EXPORT defaults to private artifact formatting. The explicit
//! value declassified-benchmark permits fixture/host/timing diagnostics.
//! Public metadata and receipts
//! persist; only this run's newly created temporary proof file is removed, and
//! only after the independent verifier acknowledges its exact hash and length.
use super::{
    full_backward, full_checkpoint, full_handoff, native_optimizer_full as optimizer, numeric_step,
    public_export::{self, ApprovedExport, Mode},
    step_tests,
};
use ark_ff::PrimeField;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use zkml_reduction::adamw_ssa::{
    learning_rate_policy::LearningRatePolicy,
    native_optimizer_full::{FullInput, OUTPUT_GROUPS, PARAMETERS},
    private_recipe::Recipe,
};
use zkml_reduction::private_training::{
    argument,
    fp32_backward::{SourceKind, source_bits},
    full_backward as shared_backward, full_handoff as shared, global_word_join as join,
    token_binding_circuit::LabelRule,
};

fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}
fn new_file(path: &Path, bytes: &[u8]) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .unwrap_or_else(|e| panic!("create NEW evidence file {}: {e}", path.display()));
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
}
fn stage(mode: Mode, out: &Path, index: usize, key: &str, kind: &str, status: &str, started: u64) {
    let mut image = json!({"schema":"full116-proof-stage-v1","index":index,"key":key,"kind":kind,
        "status":status,"packet_watchdog_seconds":1800});
    if mode == Mode::DeclassifiedBenchmark {
        image["packet_started_unix_seconds"] = started.into();
        image["updated_unix_seconds"] = now().into();
    }
    let pending = out.join("STAGE.json.new");
    std::fs::write(&pending, serde_json::to_vec_pretty(&image).unwrap()).unwrap();
    std::fs::rename(pending, out.join("STAGE.json")).unwrap();
}

struct Peer {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    receipts: File,
    finished: bool,
    mode: Mode,
}
impl Peer {
    fn start(
        mode: Mode,
        binary: &Path,
        scope: &Path,
        statement: &Path,
        pending: &Path,
        out: &Path,
        scope_hash: &str,
        statement_hash: &str,
        arguments: usize,
        joins: usize,
    ) -> Self {
        let stderr = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out.join("verifier.stderr.log"))
            .unwrap();
        let mut child = Command::new(binary)
            .arg(scope)
            .arg(statement)
            .arg(pending)
            .env("RAYON_NUM_THREADS", "4")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr))
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let receipts = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out.join("receipts.jsonl"))
            .unwrap();
        let mut peer = Self {
            child,
            input,
            output,
            receipts,
            finished: false,
            mode,
        };
        let ready = peer.response();
        assert_eq!(ready["event"], "ready");
        assert_eq!(ready["argument_count"].as_u64(), Some(arguments as u64));
        assert_eq!(ready["join_count"].as_u64(), Some(joins as u64));
        assert_eq!(ready["approved_scope_sha256"], scope_hash);
        assert_eq!(ready["statement_sha256"], statement_hash);
        peer.record(&ready);
        peer
    }
    fn raw_response(&mut self) -> Value {
        let mut line = String::new();
        let count = self
            .output
            .read_line(&mut line)
            .expect("read independent verifier reply");
        assert!(count > 0, "independent verifier EOF before acceptance");
        assert!(count <= 65536, "unexpected oversized verifier reply");
        serde_json::from_str(&line).expect("verifier stdout must be JSONL")
    }
    fn response(&mut self) -> Value {
        let value = self.raw_response();
        if value["ok"] != true && self.mode == Mode::Private {
            panic!("independent verifier rejected");
        }
        assert_eq!(value["ok"], true, "independent verifier rejected: {value}");
        value
    }
    fn record(&mut self, value: &Value) {
        let public = if self.mode == Mode::Private {
            public_export::receipt(value).expect("public-only verifier receipt")
        } else {
            value.clone()
        };
        serde_json::to_writer(&mut self.receipts, &public).unwrap();
        self.receipts.write_all(b"\n").unwrap();
        self.receipts.flush().unwrap();
        self.receipts.sync_all().unwrap();
    }
    fn request(&mut self, value: &Value) -> Value {
        serde_json::to_writer(&mut self.input, value).unwrap();
        self.input.write_all(b"\n").unwrap();
        self.input.flush().unwrap();
        self.response()
    }
    fn packet(&mut self, op: &str, index: usize, key: &str, sha: &str, bytes: usize) -> Value {
        let reply = self.request(&json!({"op":op,"index":index,"path":key,"sha256":sha}));
        assert_eq!(reply["event"], op);
        assert_eq!(reply["index"].as_u64(), Some(index as u64));
        assert_eq!(reply["key"], key);
        assert_eq!(reply["sha256"], sha);
        assert_eq!(reply["bytes"].as_u64(), Some(bytes as u64));
        self.record(&reply);
        reply
    }
    fn finish(&mut self, arguments: usize, joins: usize) -> Value {
        let reply = self.request(&json!({"op":"finish"}));
        assert_eq!(reply["event"], "complete");
        assert_eq!(reply["argument_count"].as_u64(), Some(arguments as u64));
        assert_eq!(reply["join_count"].as_u64(), Some(joins as u64));
        for (key, want) in [
            ("training_steps", 2),
            ("optimizer_updates", 2),
            ("parameter_tensors", 11),
            ("updated_raw_parameters", 116),
            ("parameter_update_events", 232),
        ] {
            assert_eq!(
                reply[key].as_u64(),
                Some(want),
                "wrong final acceptance field {key}"
            );
        }
        self.record(&reply);
        let status = self.child.wait().unwrap();
        assert!(
            status.success(),
            "verifier failed after complete reply: {status}"
        );
        self.finished = true;
        reply
    }
    fn reject_incomplete(&mut self) -> Value {
        serde_json::to_writer(&mut self.input, &json!({"op":"finish"})).unwrap();
        self.input.write_all(b"\n").unwrap();
        self.input.flush().unwrap();
        let reply = self.raw_response();
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["event"], "error");
        assert!(reply["error"].as_str().unwrap().contains("incomplete"));
        self.record(&reply);
        let status = self.child.wait().unwrap();
        assert!(!status.success());
        self.finished = true;
        reply
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn temporary_packet(pending: &Path, key: &str, bytes: &[u8]) -> (PathBuf, String) {
    assert_eq!(
        Path::new(key).components().count(),
        1,
        "canonical manifest key must be one file name"
    );
    assert!(!Path::new(key).is_absolute());
    let path = pending.join(key);
    new_file(&path, bytes);
    (path, hash(bytes))
}

#[test]
#[ignore = "genuine complete all116 private chain; requires explicit fresh folder and independent verifier executable"]
fn full_training_adamw_streamed_all116() {
    run_full_training_adamw_streamed_all116(requested_repeated_fixture(false));
}

#[test]
#[ignore = "genuine repeated-token all116 private chain; requires an explicit fresh folder and independent verifier executable"]
fn full_training_adamw_streamed_all116_repeated_tokens() {
    run_full_training_adamw_streamed_all116(requested_repeated_fixture(true));
}

fn requested_repeated_fixture(require_repeated: bool) -> bool {
    match std::env::var("FULL_STREAM_CASE").as_deref() {
        Ok("repeated") => true,
        Ok("ordinary") if !require_repeated => false,
        Err(std::env::VarError::NotPresent) => require_repeated,
        _ => panic!(
            "FULL_STREAM_CASE must be ordinary or repeated; the repeated-token test cannot select ordinary"
        ),
    }
}

struct BaselineFixture {
    profile: zkml_reduction::private_training::step_circuit::Profile,
    initial: Vec<Vec<u32>>,
    ids: Vec<usize>,
    recipe: Recipe,
    policy: LearningRatePolicy,
}

fn baseline_fixture(repeated: bool) -> BaselineFixture {
    // Token choices change the fixture, never the fixed numerical profile or
    // optimizer recipe already exercised by the accepted ordinary baseline.
    let (base, fixture) = step_tests::capture_with_gains(repeated, LabelRule::ShiftedNextToken);
    let profile = full_checkpoint::full_gain_profile(&base).unwrap();
    let initial = fixture
        .weights
        .iter()
        .enumerate()
        .map(|(role, tensor)| {
            tensor
                .iter()
                .map(|&value| {
                    source_bits(
                        if role < 8 {
                            SourceKind::Fp8
                        } else {
                            SourceKind::ExactDyadic { frac: 20, bits: 22 }
                        },
                        value,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let ids = fixture
        .tokens
        .iter()
        .map(|x| x.into_bigint().0[0] as usize)
        .collect::<Vec<_>>();
    if repeated {
        assert_eq!(ids, [1, 1, 3, 1]);
    }
    let recipe = Recipe {
        beta1: 0.5f32.to_bits(),
        beta2: 0.75f32.to_bits(),
        epsilon: 2f32.powi(-40).to_bits(),
        weight_decay: 0.01f32.to_bits(),
        learning_rates: [2f32.powi(-16).to_bits(), 2f32.powi(-17).to_bits()],
    };
    let policy =
        LearningRatePolicy::new([[2f32.powi(-20).to_bits(), 2f32.powi(-12).to_bits()]; 2]).unwrap();
    BaselineFixture {
        profile,
        initial,
        ids,
        recipe,
        policy,
    }
}

#[test]
#[ignore = "host-only repeated-token checkpoint and circuit resource preflight; no commitments or proofs"]
fn repeated_training_checkpoint_preflight_all116() {
    let BaselineFixture {
        profile,
        initial,
        ids,
        recipe,
        ..
    } = baseline_fixture(true);
    let ordinary = baseline_fixture(false);
    assert_eq!(
        shared::numerical_profile_id(&profile).unwrap(),
        shared::numerical_profile_id(&ordinary.profile).unwrap(),
        "repeated tokens must not select a different public numerical profile"
    );
    let executed = full_checkpoint::execute_pair(&profile, initial, [&ids, &ids], &recipe).unwrap();
    let next_masters = executed
        .optimizer_outputs
        .iter()
        .zip(full_checkpoint::LENGTHS)
        .map(|(values, n)| values[..n].to_vec())
        .collect::<Vec<_>>();
    let next_execution = full_checkpoint::execution_checkpoint(&next_masters).unwrap();
    assert_eq!(next_execution.weights, executed.execution[1].weights);
    assert_eq!(executed.first.tokens, executed.second.tokens);
    for role in 8..11 {
        assert_ne!(
            executed.execution[0].weights[role], executed.execution[1].weights[role],
            "normalization gain {role} must be recomputed after the actual first update"
        );
    }
    for (step, trace) in [&executed.first, &executed.second].into_iter().enumerate() {
        assert_eq!(trace.weights, executed.execution[step].weights);
        let compiled =
            zkml_reduction::private_training::step_circuit::compile(&profile, trace).unwrap();
        compiled.circuit.check().unwrap();
        let chunks =
            zkml_reduction::private_training::argument::program_chunks(&compiled.circuit.program)
                .unwrap();
        assert!(chunks.len() <= 3);
        assert_eq!(executed.gradients[step].len(), 11);
        assert_eq!(
            executed.gradients[step].iter().map(Vec::len).sum::<usize>(),
            PARAMETERS
        );
        for (gradient, len) in executed.gradients[step]
            .iter()
            .zip(full_checkpoint::LENGTHS)
        {
            assert_eq!(gradient.len(), len);
        }
        eprintln!(
            "BASELINE_REPEATED_PREFLIGHT step={step} parameters={PARAMETERS} tensors=11 chunks={} wires={}",
            chunks.len(),
            compiled.circuit.program.wires
        );
    }
}

fn run_full_training_adamw_streamed_all116(repeated: bool) {
    let export_setting = std::env::var("FULL_STREAM_EXPORT");
    let mode = match &export_setting {
        Ok(value) => Mode::from_setting(Some(value)),
        Err(std::env::VarError::NotPresent) => Mode::from_setting(None),
        Err(_) => Err(public_export::Error::Configuration),
    }
    .expect("FULL_STREAM_EXPORT must be private or declassified-benchmark");
    let benchmark = mode == Mode::DeclassifiedBenchmark;
    assert!(
        rayon::current_num_threads() <= 4,
        "run with RAYON_NUM_THREADS=4 and one proof job at a time"
    );
    let out = PathBuf::from(
        std::env::var_os("FULL_STREAM_OUT").expect("explicit new evidence directory"),
    );
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::create_dir(&out).expect("fresh run only; do not overwrite historical evidence");
    let pending = out.join("pending");
    std::fs::create_dir(&pending).unwrap();
    let binary = PathBuf::from(
        std::env::var_os("FULL_STREAM_VERIFY_BIN").expect("prebuilt independent verifier path"),
    )
    .canonicalize()
    .unwrap();
    assert!(binary.is_file());
    let start = Instant::now();
    stage(
        mode,
        &out,
        0,
        "host-fixture",
        "preparation",
        "running",
        now(),
    );
    let BaselineFixture {
        profile,
        initial,
        ids,
        recipe,
        policy,
    } = baseline_fixture(repeated);
    let fixture_name = if repeated {
        "repeated-token"
    } else {
        "ordinary"
    };
    let executed = full_checkpoint::execute_pair(&profile, initial, [&ids, &ids], &recipe).unwrap();
    let flatten = |v: &[Vec<u32>]| v.iter().flatten().copied().collect::<Vec<_>>();
    let expected_w1 = executed
        .optimizer_outputs
        .iter()
        .zip(full_checkpoint::LENGTHS)
        .flat_map(|(v, n)| v[..n].iter().copied())
        .collect::<Vec<_>>();
    let expected_w2 = executed
        .optimizer_outputs
        .iter()
        .zip(full_checkpoint::LENGTHS)
        .flat_map(|(v, n)| v[3 * n..4 * n].iter().copied())
        .collect::<Vec<_>>();
    let initial_flat = flatten(&executed.initial_masters);
    let changed1 = initial_flat
        .iter()
        .zip(&expected_w1)
        .filter(|(a, b)| a != b)
        .count();
    let changed2 = expected_w1
        .iter()
        .zip(&expected_w2)
        .filter(|(a, b)| a != b)
        .count();
    if benchmark {
        if repeated {
            assert!(changed1 > 0);
        } else {
            assert_eq!(changed1, PARAMETERS);
        }
        assert!(changed2 > 0);
    }
    let gain_changes = (8..11)
        .filter(|&role| {
            executed.initial_masters[role]
                .iter()
                .zip(&executed.optimizer_outputs[role])
                .any(|(a, b)| a != b)
        })
        .count();
    if benchmark {
        assert_eq!(gain_changes, 3);
    }
    let gain_changes_second = (8..11)
        .filter(|&role| {
            let n = full_checkpoint::LENGTHS[role];
            executed.optimizer_outputs[role][..n] != executed.optimizer_outputs[role][3 * n..4 * n]
        })
        .count();
    let profile_id = shared::numerical_profile_id(&profile).unwrap();
    let run_id = if benchmark {
        if repeated { [0x82; 32] } else { [0x81; 32] }
    } else {
        let mut run = [0u8; 32];
        getrandom::getrandom(&mut run).expect("fresh public run identity entropy");
        run
    };
    let prepared = optimizer::Prepared::fresh(
        FullInput {
            raw_weights: initial_flat,
            gradients: [
                flatten(&executed.gradients[0]),
                flatten(&executed.gradients[1]),
            ],
        },
        recipe,
        run_id,
        profile_id,
        policy,
    )
    .unwrap();
    let input_states = prepared.commit_inputs().unwrap();
    let input_refs = input_states.iter().collect::<Vec<_>>();
    let opt_roots = prepared.commit().unwrap();
    assert!(
        opt_roots.raw_updated_weights(1).unwrap() == expected_w1,
        "first raw checkpoint mismatch"
    );
    assert!(
        opt_roots.raw_updated_weights(2).unwrap() == expected_w2,
        "second raw checkpoint mismatch"
    );
    for index in 0..2 {
        assert!(
            opt_roots.execution_values(index).unwrap()
                == executed.execution[index]
                    .weights
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            "execution checkpoint mismatch"
        );
    }
    let first_roots = numeric_step::commit(&profile, &executed.first).unwrap();
    let second_roots = numeric_step::commit(&profile, &executed.second).unwrap();
    let scope = shared::Scope {
        run: prepared.policy().run,
        profile: profile_id,
        recipe_commitment: prepared.policy().recipe_commitment,
        lr_policy: policy,
        initial_raw: input_states[0].public_root(),
        context: if !benchmark {
            b"fresh-private-full116-two-training-steps-two-native-AdamW-updates-v1".to_vec()
        } else if repeated {
            b"declassified-full116-repeated-token-two-training-steps-two-native-AdamW-updates-v1"
                .to_vec()
        } else {
            b"declassified-full116-two-training-steps-two-native-AdamW-updates-v1".to_vec()
        },
    };
    let first_st = first_roots
        .statement(profile.clone(), &shared::stage_context(&scope, 0).unwrap())
        .unwrap();
    let second_st = second_roots
        .statement(profile.clone(), &shared::stage_context(&scope, 1).unwrap())
        .unwrap();
    let first_backward = full_backward::prepare(
        &profile,
        &shared::backward_context(&scope, &first_st, 0).unwrap(),
        &executed.first,
        &executed.execution[0],
        &first_roots.anchors,
    )
    .unwrap();
    let second_backward = full_backward::prepare(
        &profile,
        &shared::backward_context(&scope, &second_st, 1).unwrap(),
        &executed.second,
        &executed.execution[1],
        &second_roots.anchors,
    )
    .unwrap();
    for role in 0..11 {
        assert!(
            first_backward.gradient_words(role).unwrap() == executed.gradients[0][role],
            "first gradient checkpoint mismatch"
        );
        assert!(
            second_backward.gradient_words(role).unwrap() == executed.gradients[1][role],
            "second gradient checkpoint mismatch"
        );
    }
    let statement = shared::Statement {
        scope: scope.clone(),
        first_step: first_st,
        second_step: second_st,
        first_backward: first_backward.statement().clone(),
        second_backward: second_backward.statement().clone(),
        optimizer: opt_roots
            .statement(prepared.policy().clone(), &input_refs)
            .unwrap(),
    };
    let plan = full_handoff::plan(&scope, &statement).unwrap();
    let substitutions_requested = match std::env::var("FULL_STREAM_SUBSTITUTIONS").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("FULL_STREAM_SUBSTITUTIONS must be 0 or 1"),
    };
    assert!(
        !substitutions_requested || benchmark,
        "substitution diagnostics require FULL_STREAM_EXPORT=declassified-benchmark"
    );
    let mut substitution_controls = if substitutions_requested {
        use crate::goldilocks::Goldilocks as B;
        let gradient = executed.gradients[0]
            .iter()
            .flatten()
            .map(|&word| B::from(word))
            .collect::<Vec<_>>();
        let initial_checkpoint = executed.execution[0]
            .weights
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let updated_checkpoint = executed.execution[1]
            .weights
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let first_moments = executed
            .optimizer_outputs
            .iter()
            .zip(full_checkpoint::LENGTHS)
            .flat_map(|(values, n)| values[n..2 * n].iter().copied())
            .map(B::from)
            .collect::<Vec<_>>();
        Some(
            super::full_substitution_tests::Controls::prepare(
                &statement,
                &gradient,
                &initial_checkpoint,
                &updated_checkpoint,
                &first_moments,
            )
            .expect("prepare genuine committed-endpoint substitutions"),
        )
    } else {
        None
    };
    assert_eq!(first_backward.part_count(), second_backward.part_count());
    let expected_arguments = 2
        + 2 * (zkml_reduction::private_training::numerical_gradient::CONVERSION_PARTS
            + first_backward.part_count())
        + 1
        + opt_roots.batches.len();
    assert_eq!(plan.arguments.len(), expected_arguments);
    assert_eq!(plan.joins.len(), 12);
    let scope_bytes = shared::scope_to_bytes(&scope);
    let statement_bytes = shared::statement_to_bytes(&statement);
    let scope_path = out.join("approved.scope");
    let statement_path = out.join("full.statement");
    new_file(&scope_path, &scope_bytes);
    new_file(&statement_path, &statement_bytes);
    let binary_hash = hash(&std::fs::read(&binary).unwrap());
    let exports = ApprovedExport::new(
        &scope,
        &statement,
        Sha256::digest(std::fs::read(&binary).unwrap()).into(),
    )
    .expect("public metadata must match approved scope");
    let manifest = if !benchmark {
        exports.manifest()
    } else {
        json!({"schema":"full116-independent-stream-manifest-v1","fixture_values_declassified":true,
        "fixture":fixture_name,"repeated_token_fixture":repeated,"substitution_controls_requested":substitutions_requested,
        "approved_scope_file":"approved.scope","statement_file":"full.statement","approved_scope_sha256":hash(&scope_bytes),"statement_sha256":hash(&statement_bytes),
        "independent_verifier_binary_sha256":binary_hash,"argument_count":plan.arguments.len(),"join_count":plan.joins.len(),
        "arguments":plan.arguments.iter().enumerate().map(|(i,d)|json!({"index":i,"key":d.file,"kind":format!("{:?}",d.kind),"codec":"private_training::argument"})).collect::<Vec<_>>(),
        "joins":plan.joins.iter().enumerate().map(|(i,d)|json!({"index":i,"key":d.file,"kind":format!("{:?}",d.kind),"codec":"private_training::global_word_join"})).collect::<Vec<_>>(),
        "temporary_file_policy":"create_new; one packet; delete only after matching independent ACK; never delete historical evidence",
        "complete_proof_bundle_retained":false,"replay_requires_regeneration":true,
        "semantics":"bounded provisional FIELD forward; declared per-operation FP32 backward and native AdamW; stockGPU agreement unproved"})
    };
    new_file(
        &out.join("manifest.json"),
        &serde_json::to_vec_pretty(&manifest).unwrap(),
    );
    // Both run modes use the exact same canonical packet producers.
    let prove_argument = |kind: shared::ArgumentKind| match kind {
        shared::ArgumentKind::Forward(0) => {
            numeric_step::prove(&statement.first_step, &executed.first, &first_roots)
                .unwrap()
                .proof
        }
        shared::ArgumentKind::Forward(1) => {
            numeric_step::prove(&statement.second_step, &executed.second, &second_roots)
                .unwrap()
                .proof
        }
        shared::ArgumentKind::Conversion { step: 0, index } => {
            first_backward.prove_conversion(index).unwrap()
        }
        shared::ArgumentKind::Conversion { step: 1, index } => {
            second_backward.prove_conversion(index).unwrap()
        }
        shared::ArgumentKind::BackwardPart { step: 0, index } => {
            first_backward.prove_part(index).unwrap()
        }
        shared::ArgumentKind::BackwardPart { step: 1, index } => {
            second_backward.prove_part(index).unwrap()
        }
        shared::ArgumentKind::OptimizerState => {
            optimizer::prove_state(&statement.optimizer, &prepared, &opt_roots.state)
                .unwrap()
                .proof
        }
        shared::ArgumentKind::OptimizerBatch(index) => {
            optimizer::prove_batch(
                &statement.optimizer,
                &prepared,
                index,
                &opt_roots.batches[index],
            )
            .unwrap()
            .proof
        }
        _ => panic!("noncanonical argument kind"),
    };
    let prove_join = |kind: shared::JoinKind| match kind {
        shared::JoinKind::BackwardInput(0) => first_backward
            .prove_join(shared_backward::JoinKind::Input)
            .unwrap(),
        shared::JoinKind::BackwardInput(1) => second_backward
            .prove_join(shared_backward::JoinKind::Input)
            .unwrap(),
        shared::JoinKind::BackwardParts(0) => first_backward
            .prove_join(shared_backward::JoinKind::Parts)
            .unwrap(),
        shared::JoinKind::BackwardParts(1) => second_backward
            .prove_join(shared_backward::JoinKind::Parts)
            .unwrap(),
        shared::JoinKind::BackwardOutputs(0) => first_backward
            .prove_join(shared_backward::JoinKind::Outputs)
            .unwrap(),
        shared::JoinKind::BackwardOutputs(1) => second_backward
            .prove_join(shared_backward::JoinKind::Outputs)
            .unwrap(),
        shared::JoinKind::OptimizerInput => {
            optimizer::prove_input(&statement.optimizer, &opt_roots, &input_refs).unwrap()
        }
        shared::JoinKind::OptimizerOutput => {
            optimizer::prove_output(&statement.optimizer, &opt_roots).unwrap()
        }
        shared::JoinKind::GradientProjection(0) => full_handoff::prove_projection(
            &statement,
            kind,
            &input_states[1],
            &first_backward.gradient_states(),
        )
        .unwrap(),
        shared::JoinKind::GradientProjection(1) => full_handoff::prove_projection(
            &statement,
            kind,
            &input_states[2],
            &second_backward.gradient_states(),
        )
        .unwrap(),
        shared::JoinKind::ExecutionProjection(0) => full_handoff::prove_projection(
            &statement,
            kind,
            &opt_roots.outputs[6],
            &first_roots.base.states[1..12].iter().collect::<Vec<_>>(),
        )
        .unwrap(),
        shared::JoinKind::ExecutionProjection(1) => full_handoff::prove_projection(
            &statement,
            kind,
            &opt_roots.outputs[7],
            &second_roots.base.states[1..12].iter().collect::<Vec<_>>(),
        )
        .unwrap(),
        _ => panic!("noncanonical join kind"),
    };
    let component_only = match std::env::var("FULL_STREAM_SUBSTITUTION_COMPONENT_ONLY").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("FULL_STREAM_SUBSTITUTION_COMPONENT_ONLY must be 0 or 1"),
    };
    if component_only {
        assert!(
            substitutions_requested,
            "component-only mode requires FULL_STREAM_SUBSTITUTIONS=1"
        );
        assert!(
            !std::env::var("FULL_STREAM_METADATA_ONLY").is_ok_and(|value| value == "1"),
            "component-only and metadata-only modes are mutually exclusive"
        );
        let controls = substitution_controls.as_mut().unwrap();
        let mut prove_seconds = 0.0;
        let mut generated = 0usize;
        for descriptor in plan
            .arguments
            .iter()
            .filter(|descriptor| super::full_substitution_tests::selected_argument(descriptor.kind))
        {
            let started = now();
            stage(
                mode,
                &out,
                generated,
                &descriptor.file,
                "argument-control",
                "proving",
                started,
            );
            let clock = Instant::now();
            let proof = prove_argument(descriptor.kind);
            prove_seconds += clock.elapsed().as_secs_f64();
            controls
                .check_argument(descriptor.kind, &proof)
                .expect("genuine argument endpoint substitution controls");
            drop(proof);
            generated += 1;
            new_file(
                &out.join(format!("component-control-{generated:02}.json")),
                &serde_json::to_vec_pretty(&controls.summary()).unwrap(),
            );
            stage(
                mode,
                &out,
                generated - 1,
                &descriptor.file,
                "argument-control",
                "accepted-original-and-rejected-substitutions",
                started,
            );
        }
        assert_eq!(
            generated,
            super::full_substitution_tests::EXPECTED_ARGUMENT_PROOFS
        );
        assert_eq!(
            plan.joins.len(),
            super::full_substitution_tests::EXPECTED_JOIN_PROOFS
        );
        for descriptor in &plan.joins {
            let started = now();
            stage(
                mode,
                &out,
                generated,
                &descriptor.file,
                "join-control",
                "proving",
                started,
            );
            let clock = Instant::now();
            let proof = prove_join(descriptor.kind);
            prove_seconds += clock.elapsed().as_secs_f64();
            controls
                .check_join(descriptor.kind, &proof)
                .expect("genuine canonical join endpoint substitution controls");
            drop(proof);
            generated += 1;
            new_file(
                &out.join(format!("component-control-{generated:02}.json")),
                &serde_json::to_vec_pretty(&controls.summary()).unwrap(),
            );
            stage(
                mode,
                &out,
                generated - 1,
                &descriptor.file,
                "join-control",
                "accepted-original-and-rejected-substitutions",
                started,
            );
        }
        let results = controls
            .finish()
            .expect("all configured genuine component substitutions passed");
        assert_eq!(generated, super::full_substitution_tests::EXPECTED_PROOFS);
        assert_eq!(
            results["passed"].as_u64(),
            Some(super::full_substitution_tests::EXPECTED_CASES as u64)
        );
        let mut openings = vec![opt_roots.state.openings_used()];
        openings.extend(opt_roots.batches.iter().map(|state| state.openings_used()));
        openings.extend(opt_roots.outputs.iter().map(|state| state.openings_used()));
        openings.extend(input_states.iter().map(|state| state.openings_used()));
        openings.extend(first_roots.openings_used());
        openings.extend(second_roots.openings_used());
        for backward in [&first_backward, &second_backward] {
            openings.push(backward.raw_inputs().openings_used());
            openings.push(backward.table().openings_used());
            for index in 0..backward.part_count() {
                openings.push(backward.local_port(index).unwrap().openings_used());
            }
            openings.extend(
                backward
                    .gradient_states()
                    .iter()
                    .map(|state| state.openings_used()),
            );
        }
        openings.push(opt_roots.input_table.openings_used());
        openings.push(opt_roots.output_table.openings_used());
        assert!(
            openings
                .iter()
                .all(|&n| n <= zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS)
        );
        let report = json!({"schema":"baseline-full116-genuine-substitution-component-run-v2",
            "fixture_values_declassified":true,"fixture":fixture_name,"repeated_token_fixture":repeated,
            "component_controls":results,"accepted_complete_proof":false,
            "independent_full_chain_verification":false,"independent_verifier_process_started":false,
            "genuine_component_proofs_generated":generated,"positive_original_component_checks":generated,
            "temporary_proof_files_created":0,"proof_files_deleted":0,"historical_files_deleted":false,
            "complete_proof_bundle_retained":false,"component_proof_bytes_retained":false,
            "source_opening_census_max":openings.iter().max(),
            "approved_scope_sha256":hash(&scope_bytes),"statement_sha256":hash(&statement_bytes),
            "proving_and_internal_verification_seconds":prove_seconds,"wall_seconds":start.elapsed().as_secs_f64(),
            "qualification":"Five representative argument packets (one per kind) and all twelve canonical joins checked against correct endpoints and configured substituted commitments; not every argument instance, complete-chain acceptance or a zero-knowledge theorem"});
        new_file(
            &out.join("component-controls.RESULT.json"),
            &serde_json::to_vec_pretty(&report).unwrap(),
        );
        stage(
            mode,
            &out,
            generated,
            "component-controls",
            "component-control",
            "component-only-complete",
            now(),
        );
        eprintln!("FULL116_GENUINE_SUBSTITUTION_COMPONENTS {report}");
        return;
    }
    let mut peer = Peer::start(
        mode,
        &binary,
        &scope_path,
        &statement_path,
        &pending,
        &out,
        &hash(&scope_bytes),
        &hash(&statement_bytes),
        plan.arguments.len(),
        plan.joins.len(),
    );
    if std::env::var("FULL_STREAM_METADATA_ONLY").is_ok_and(|value| value == "1") {
        stage(
            mode,
            &out,
            0,
            "preflight-incomplete-session",
            "preflight",
            "awaiting-expected-rejection",
            now(),
        );
        let rejection = peer.reject_incomplete();
        let report = if !benchmark {
            json!({
                "schema":"private-training-public-preflight-v1", "export_mode":"private",
                "approved_scope_sha256":hash(&scope_bytes), "statement_sha256":hash(&statement_bytes),
                "accepted_complete_proof":false, "independent_incomplete_session_rejected":public_export::receipt(&rejection).unwrap(),
                "argument_proofs_generated":0, "join_proofs_generated":0,
                "argument_count":plan.arguments.len(), "join_count":plan.joins.len()
            })
        } else {
            json!({"schema":"full116-stream-metadata-preflight-v1","preflight_success":true,
            "fixture":fixture_name,"repeated_token_fixture":repeated,"substitution_controls_requested":substitutions_requested,
            "actual_full_checkpoint_and_all116_identities_checked":true,
            "independent_verifier_ready_accepted_metadata":true,"independent_incomplete_session_rejected":rejection,
            "accepted_complete_proof":false,"argument_proofs_generated":0,"join_proofs_generated":0,
            "argument_count":plan.arguments.len(),"join_count":plan.joins.len(),
            "arithmetic_parts_each_backward":first_backward.part_count(),
            "host_first_updated_raw_words_changed":changed1,"host_second_updated_raw_words_changed":changed2,
            "host_gain_tensors_changed":gain_changes,"wall_seconds":start.elapsed().as_secs_f64()})
        };
        new_file(
            &out.join("preflight.RESULT.json"),
            &serde_json::to_vec_pretty(&report).unwrap(),
        );
        stage(
            mode,
            &out,
            0,
            "metadata-preflight",
            "preflight",
            "metadata-preflight-complete",
            now(),
        );
        eprintln!("FULL116_STREAM_METADATA_PREFLIGHT {report}");
        return;
    }
    let mut streamed_bytes = 0u64;
    let mut deleted = 0usize;
    let mut prover_seconds = 0.0;
    let mut independent_seconds = 0.0;
    for (index, desc) in plan.arguments.iter().enumerate() {
        let started = now();
        stage(
            mode, &out, index, &desc.file, "argument", "proving", started,
        );
        let clock = Instant::now();
        let proof = prove_argument(desc.kind);
        prover_seconds += clock.elapsed().as_secs_f64();
        if let Some(controls) = &mut substitution_controls {
            controls
                .check_argument(desc.kind, &proof)
                .expect("genuine arithmetic packet substitution controls");
            let temporary = out.join("substitution-controls.PROGRESS.json.new");
            std::fs::write(
                &temporary,
                serde_json::to_vec_pretty(&controls.summary()).unwrap(),
            )
            .unwrap();
            std::fs::rename(temporary, out.join("substitution-controls.PROGRESS.json")).unwrap();
        }
        stage(
            mode,
            &out,
            index,
            &desc.file,
            "argument",
            "serializing",
            started,
        );
        let bytes = argument::proof_to_bytes(&proof);
        drop(proof);
        let length = bytes.len();
        let (path, sha) = temporary_packet(&pending, &desc.file, &bytes);
        drop(bytes);
        stage(
            mode,
            &out,
            index,
            &desc.file,
            "argument",
            "awaiting-independent-ack",
            started,
        );
        let ack = peer.packet("argument", index, &desc.file, &sha, length);
        independent_seconds += ack["verify_seconds"].as_f64().unwrap();
        // create_new succeeded in this fresh directory, and exact hash/length/
        // key acceptance is durably recorded above before this NEW-file unlink.
        std::fs::remove_file(&path).unwrap();
        deleted += 1;
        streamed_bytes += length as u64;
        stage(
            mode,
            &out,
            index,
            &desc.file,
            "argument",
            "accepted-and-new-temp-deleted",
            started,
        );
    }
    for (index, desc) in plan.joins.iter().enumerate() {
        let started = now();
        let stage_index = plan.arguments.len() + index;
        stage(
            mode,
            &out,
            stage_index,
            &desc.file,
            "join",
            "proving",
            started,
        );
        let clock = Instant::now();
        let proof = prove_join(desc.kind);
        prover_seconds += clock.elapsed().as_secs_f64();
        if let Some(controls) = &mut substitution_controls {
            controls
                .check_join(desc.kind, &proof)
                .expect("genuine gradient/checkpoint/optimizer-state substitutions");
            let temporary = out.join("substitution-controls.PROGRESS.json.new");
            std::fs::write(
                &temporary,
                serde_json::to_vec_pretty(&controls.summary()).unwrap(),
            )
            .unwrap();
            std::fs::rename(temporary, out.join("substitution-controls.PROGRESS.json")).unwrap();
        }
        stage(
            mode,
            &out,
            stage_index,
            &desc.file,
            "join",
            "serializing",
            started,
        );
        let bytes = join::proof_to_bytes(&proof);
        drop(proof);
        let length = bytes.len();
        let (path, sha) = temporary_packet(&pending, &desc.file, &bytes);
        drop(bytes);
        stage(
            mode,
            &out,
            stage_index,
            &desc.file,
            "join",
            "awaiting-independent-ack",
            started,
        );
        let ack = peer.packet("join", index, &desc.file, &sha, length);
        independent_seconds += ack["verify_seconds"].as_f64().unwrap();
        std::fs::remove_file(&path).unwrap();
        deleted += 1;
        streamed_bytes += length as u64;
        stage(
            mode,
            &out,
            stage_index,
            &desc.file,
            "join",
            "accepted-and-new-temp-deleted",
            started,
        );
    }
    stage(
        mode,
        &out,
        plan.arguments.len() + plan.joins.len(),
        "finish",
        "session",
        "awaiting-final-acceptance",
        now(),
    );
    let final_ack = peer.finish(plan.arguments.len(), plan.joins.len());
    let substitution_results = substitution_controls.as_ref().map(|controls| {
        let result = controls
            .finish()
            .expect("all required genuine substitution controls executed");
        new_file(
            &out.join("substitution-controls.RESULT.json"),
            &serde_json::to_vec_pretty(&result).unwrap(),
        );
        result
    });
    assert_eq!(std::fs::read_dir(&pending).unwrap().count(), 0);
    let mut counts = Vec::new();
    counts.extend(first_roots.openings_used());
    counts.extend(second_roots.openings_used());
    for backward in [&first_backward, &second_backward] {
        counts.push(backward.raw_inputs().openings_used());
        counts.push(backward.table().openings_used());
        for index in 0..backward.part_count() {
            counts.push(backward.local_port(index).unwrap().openings_used());
        }
        for root in backward.gradient_states() {
            counts.push(root.openings_used());
        }
    }
    counts.push(opt_roots.state.openings_used());
    counts.extend(opt_roots.batches.iter().map(|r| r.openings_used()));
    counts.extend(opt_roots.outputs.iter().map(|r| r.openings_used()));
    counts.extend(input_states.iter().map(|r| r.openings_used()));
    counts.extend([
        opt_roots.input_table.openings_used(),
        opt_roots.output_table.openings_used(),
    ]);
    assert!(
        counts
            .iter()
            .all(|&n| n <= zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS)
    );
    let nonzero_moments = (0..2)
        .map(|update| {
            executed
                .optimizer_outputs
                .iter()
                .zip(full_checkpoint::LENGTHS)
                .map(|(v, n)| {
                    let offset = if update == 0 { n } else { 4 * n };
                    v[offset..offset + 2 * n]
                        .iter()
                        .filter(|&&w| w & 0x7fff_ffff != 0)
                        .count()
                })
                .sum::<usize>()
        })
        .collect::<Vec<_>>();
    let report = if !benchmark {
        exports
            .completion(&final_ack)
            .expect("public completion roots/counts match approval")
    } else {
        json!({"schema":"full116-private-training-adamw-stream-result-v1","fixture_values_declassified":true,
            "fixture":fixture_name,"repeated_token_fixture":repeated,"substitution_controls_requested":substitutions_requested,
            "substitution_controls":substitution_results,
            "accepted_by_separate_persistent_verifier":true,"independent_final_ack":final_ack,
            "training_steps":2,"optimizer_updates":2,"parameter_tensors":11,"updated_raw_parameters":116,
            "parameter_update_events":232,"frozen_execution_parameters":0,
            "host_first_updated_raw_words_changed":changed1,"host_second_updated_raw_words_changed":changed2,"host_gain_tensors_changed":gain_changes,
            "host_gain_tensors_changed_each_update":[gain_changes,gain_changes_second],
            "second_step_recomputed_after_actual_first_update":true,
            "host_nonzero_moment_words_each_update":nonzero_moments,"all116_gradient_word_identities_checked_before_proving":true,
            "retained_endpoint_opening_census_max":counts.iter().max(),"retained_endpoint_opening_census_roots":counts.len(),
            "canonical_internal_witness_opening_max":5,"native_opening_cap":5,
            "argument_packets":plan.arguments.len(),"join_packets":plan.joins.len(),"streamed_proof_bytes":streamed_bytes,
            "new_temporary_proof_files_deleted_after_matching_ack":deleted,"historical_files_deleted":false,
            "complete_proof_bundle_retained":false,"retained_evidence":["approved.scope","full.statement","manifest.json","receipts.jsonl","verifier.stderr.log","full.RESULT.json"],
            "replay_requires_regeneration":true,"stock_gpu_agreement_established":false,
            "privacy_security":"conditional nativePCS/maskedGKR/LogUp/FiatShamir;notexternalcryptographicsecuritysignoff",
            "proving_and_internal_verification_seconds":prover_seconds,"wall_seconds":start.elapsed().as_secs_f64(),
            "independent_packet_verification_seconds":independent_seconds,
            "optimizer_output_groups":OUTPUT_GROUPS,
        })
    };
    new_file(
        &out.join("full.RESULT.json"),
        &serde_json::to_vec_pretty(&report).unwrap(),
    );
    stage(
        mode,
        &out,
        plan.arguments.len() + plan.joins.len(),
        "finish",
        "session",
        "complete",
        now(),
    );
    eprintln!("FULL116_STREAM_COMPLETE {report}");
}
