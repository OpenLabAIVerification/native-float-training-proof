//! Opt-in negative tests against fresh allocations and actual proof verifiers.
//! This test verifies a genuine prefix, never substitutes metadata for an
//! accepted proof, and never reports a complete package from that prefix.
use super::*;
use std::{fmt::Debug, io};
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    private_training::tiny_transformer_inputs as input_prover,
};
use zkml_reduction::private_training::{
    argument, tiny_transformer_inputs as inputs, tiny_transformer_layout as layout,
    tiny_transformer_package as package, tiny_transformer_word_join as join,
};

// Include the production reader itself. Its test entry always takes the normal
// path; it does not enable the optional live negative-test probe harness.
#[allow(dead_code)]
#[path = "../../../verifier/zkml-reduction/src/bin/tiny_transformer_stream_verify.rs"]
mod production_reader;

/// Borrow payload slices instead of constructing a multi-GB concatenated
/// stream. A selected authenticated byte can be flipped while copying into the
/// production reader, leaving the original canonical payload unchanged.
struct Segmented<'a> {
    parts: Vec<(&'a [u8], Option<usize>)>,
    part: usize,
    offset: usize,
}
impl<'a> Segmented<'a> {
    fn new(parts: Vec<(&'a [u8], Option<usize>)>) -> Self {
        Self {
            parts,
            part: 0,
            offset: 0,
        }
    }
}
impl Read for Segmented<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        while self.part < self.parts.len() {
            let (bytes, flip) = self.parts[self.part];
            if self.offset == bytes.len() {
                self.part += 1;
                self.offset = 0;
                continue;
            }
            let count = out.len().min(bytes.len() - self.offset);
            out[..count].copy_from_slice(&bytes[self.offset..self.offset + count]);
            if let Some(flip) = flip {
                if (self.offset..self.offset + count).contains(&flip) {
                    out[flip - self.offset] ^= 1;
                }
            }
            self.offset += count;
            return Ok(count);
        }
        Ok(0)
    }
}
fn prefix(header: &package::Header) -> Vec<u8> {
    let bytes = header.to_bytes();
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&bytes);
    out
}
fn frame_header(event: Event, bytes: usize) -> Vec<u8> {
    let (tag, index, _) = label(event);
    let mut out = vec![tag];
    out.extend_from_slice(&(index as u64).to_le_bytes());
    out.extend_from_slice(&(bytes as u64).to_le_bytes());
    out
}
fn require_error<T, E: Debug + PartialEq>(result: Result<T, E>, expected: E) -> String {
    match result {
        Err(error) => {
            assert_eq!(error, expected);
            format!("{error:?}")
        }
        Ok(_) => panic!("negative case unexpectedly accepted"),
    }
}
struct Evidence {
    cases: Vec<Value>,
    events: Vec<Value>,
    log: File,
    started: Instant,
}
impl Evidence {
    fn case(
        &mut self,
        name: &str,
        class: &str,
        error: String,
        started: Instant,
    ) -> Result<(), String> {
        let value = json!({"case":name,"category":class,"rejected":true,"observed_error":error,"seconds":started.elapsed().as_secs_f64(),"whole_stream_verified":false});
        eprintln!("GENUINE_NEGATIVE_CASE {name} {class}");
        log(&mut self.log, &value)?;
        self.cases.push(value);
        Ok(())
    }
    fn reader_case(
        &mut self,
        name: &str,
        class: &str,
        expected: &tiny::Statement,
        parts: Vec<(&[u8], Option<usize>)>,
        error_fragment: &str,
        verified: &[usize],
    ) -> Result<(), String> {
        let started = Instant::now();
        let mut receipts = Vec::new();
        let error =
            production_reader::verify_for_test(expected, &mut Segmented::new(parts), |value| {
                receipts.push(value);
                Ok(())
            })
            .unwrap_err();
        assert!(
            error.contains(error_fragment),
            "unexpected reader rejection: {error}"
        );
        assert!(
            receipts
                .iter()
                .all(|value| value["whole_stream_verified"] != true)
        );
        assert_eq!(
            receipts
                .iter()
                .filter_map(|value| value["verified_event"].as_u64().map(|n| n as usize))
                .collect::<Vec<_>>(),
            verified
        );
        assert_eq!(
            receipts
                .first()
                .and_then(|value| value["header_accepted"].as_bool()),
            Some(true)
        );
        let value = json!({"case":name,"category":class,"rejected":true,"observed_error":error,"verified_event_ordinals":verified,"production_reader_receipts":receipts,"seconds":started.elapsed().as_secs_f64(),"whole_stream_verified":false});
        eprintln!("GENUINE_NEGATIVE_READER {name} {class}");
        log(&mut self.log, &value)?;
        self.cases.push(value);
        Ok(())
    }
    fn event(
        &mut self,
        ordinal: usize,
        encoded: &Encoded,
        verification_seconds: f64,
    ) -> Result<(), String> {
        let value = json!({"valid_prefix_event":ordinal,"kind":kind(encoded.kind),"index":encoded.index,"proof_bytes":encoded.bytes.len(),"proof_sha256":hex(&Sha256::digest(&encoded.bytes)),"proving_with_self_checks_seconds":encoded.timings.proving_with_self_checks_seconds,"compilation_seconds":encoded.timings.compilation_seconds,"serialization_seconds":encoded.timings.serialization_seconds,"independent_verification_seconds":verification_seconds,"maximum_endpoint_openings_used":encoded.root_counts.iter().map(|count|count.used).max().unwrap_or(0),"whole_stream_verified":false});
        log(&mut self.log, &value)?;
        self.events.push(value);
        Ok(())
    }
}
fn poison_retry_input(
    evidence: &mut Evidence,
    name: &str,
    coordinator: &mut package::Coordinator<'_>,
    index: usize,
    valid: &argument::Proof,
) -> Result<(), String> {
    let started = Instant::now();
    let error = require_error(
        coordinator.verify_input(index, valid),
        package::Error::Order,
    );
    assert!(coordinator.fork_for_negative_test().is_err());
    evidence.case(name, "order/poison", error, started)
}
fn mutate_auth(proof: &mut argument::Proof) {
    // Change one authentication sibling, preserving every field length, root,
    // gate descriptor, context and opening inventory.
    proof.arithmetic.constant.responses[0].queries[0].original_path[0][0] ^= 1;
}
fn input_cases(
    evidence: &mut Evidence,
    before: &package::Coordinator<'_>,
    expected: &tiny::Statement,
    index: usize,
    proof: &mut argument::Proof,
) -> Result<(), String> {
    let component = inputs::COMPONENTS[index];
    let (program, groups) = inputs::approved(component).map_err(|_| "input program")?;
    let targets = inputs::targets(expected, component).map_err(|_| "input targets")?;
    let context = inputs::context(expected, component).map_err(|_| "input context")?;
    let started = Instant::now();
    proof.arithmetic_statement.context[0] ^= 1;
    require_error(
        argument::verify(&program, &groups, &targets, &context, proof),
        argument::Error::Context,
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "input snapshot")?;
    let error = require_error(bad.verify_input(index, proof), package::Error::Proof);
    proof.arithmetic_statement.context[0] ^= 1;
    evidence.case(
        &format!("input{index}_changed_context"),
        "metadata/context",
        error,
        started,
    )?;
    poison_retry_input(
        evidence,
        &format!("input{index}_context_failure_poison_retry"),
        &mut bad,
        index,
        proof,
    )?;

    let started = Instant::now();
    mutate_auth(proof);
    require_error(
        argument::verify(&program, &groups, &targets, &context, proof),
        argument::Error::Kernel,
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "input snapshot")?;
    let error = require_error(bad.verify_input(index, proof), package::Error::Proof);
    mutate_auth(proof);
    evidence.case(
        &format!("input{index}_native_authentication_sibling"),
        "crypto/native-authentication",
        error,
        started,
    )?;
    poison_retry_input(
        evidence,
        &format!("input{index}_crypto_failure_poison_retry"),
        &mut bad,
        index,
        proof,
    )?;

    let started = Instant::now();
    let old = std::mem::replace(
        &mut proof.arithmetic.linear.algebra,
        proof.arithmetic_statement.witness.clone(),
    );
    require_error(
        argument::verify(&program, &groups, &targets, &context, proof),
        argument::Error::Commitment,
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "input snapshot")?;
    let error = require_error(bad.verify_input(index, proof), package::Error::Root);
    proof.arithmetic.linear.algebra = old;
    evidence.case(
        &format!("input{index}_tensor_root_alias"),
        "census/root-alias",
        error,
        started,
    )?;
    poison_retry_input(
        evidence,
        &format!("input{index}_census_failure_poison_retry"),
        &mut bad,
        index,
        proof,
    )
}

fn reader_cases(
    evidence: &mut Evidence,
    expected: &tiny::Statement,
    header: &package::Header,
    input0: &[u8],
    input1: &[u8],
) -> Result<(), String> {
    let prefix = prefix(header);
    let zero = frame_header(Event::Input(0), input0.len());
    let one = frame_header(Event::Input(1), input1.len());
    let two = frame_header(Event::Input(2), input1.len());
    evidence.reader_case(
        "reader_accepted_input0_then_eof",
        "framing/truncation",
        expected,
        vec![(&prefix, None), (&zero, None), (input0, None)],
        "truncated stream",
        &[0],
    )?;
    evidence.reader_case(
        "reader_accepted_input0_then_truncated_genuine_input1",
        "framing/truncation",
        expected,
        vec![
            (&prefix, None),
            (&zero, None),
            (input0, None),
            (&one, None),
            (&input1[..input1.len() - 1], None),
        ],
        "truncated stream",
        &[0],
    )?;
    evidence.reader_case(
        "reader_accepted_input0_then_duplicate_input0",
        "order/duplicate",
        expected,
        vec![
            (&prefix, None),
            (&zero, None),
            (input0, None),
            (&zero, None),
            (input0, None),
        ],
        "event 1 order",
        &[0],
    )?;
    evidence.reader_case(
        "reader_accepted_input0_then_reordered_genuine_input1",
        "order/reorder",
        expected,
        vec![
            (&prefix, None),
            (&zero, None),
            (input0, None),
            (&two, None),
            (input1, None),
        ],
        "event 1 order",
        &[0],
    )?;
    evidence.reader_case(
        "reader_accepted_inputs0_1_then_duplicate_genuine_input1",
        "order/duplicate",
        expected,
        vec![
            (&prefix, None),
            (&zero, None),
            (input0, None),
            (&one, None),
            (input1, None),
            (&one, None),
            (input1, None),
        ],
        "event 2 order",
        &[0, 1],
    )?;
    let offset = production_reader::authenticated_corruption_offset_for_test(input1)?;
    assert!(offset < input1.len());
    evidence.reader_case(
        "reader_accepted_input0_then_authenticated_corruption_input1",
        "crypto/native-authentication",
        expected,
        vec![
            (&prefix, None),
            (&zero, None),
            (input0, None),
            (&one, None),
            (input1, Some(offset)),
        ],
        "input 1: Proof",
        &[0],
    )
}

fn arithmetic_cases(
    evidence: &mut Evidence,
    before: &package::Coordinator<'_>,
    header: &package::Header,
    plan: &package::Plan,
    layout: &layout::Layout,
    proof: &mut argument::Proof,
) -> Result<(), String> {
    let (program, groups) = layout::approved_part(layout, 0).map_err(|_| "arithmetic program")?;
    let targets = vec![
        header
            .root(RootRef::Helper(layout.page_count))
            .map_err(|_| "arithmetic target")?,
    ];
    let context = package::event_context(header, plan, Event::Arithmetic(0))
        .map_err(|_| "arithmetic context")?;
    let started = Instant::now();
    proof.arithmetic_statement.context[0] ^= 1;
    require_error(
        argument::verify(&program, &groups, &targets, &context, proof),
        argument::Error::Context,
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "arithmetic snapshot")?;
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Proof,
    );
    proof.arithmetic_statement.context[0] ^= 1;
    evidence.case(
        "arithmetic0_changed_context",
        "metadata/context",
        error,
        started,
    )?;
    let started = Instant::now();
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Order,
    );
    assert!(bad.fork_for_negative_test().is_err());
    evidence.case(
        "arithmetic0_context_failure_poison_retry",
        "order/poison",
        error,
        started,
    )?;

    let started = Instant::now();
    mutate_auth(proof);
    require_error(
        argument::verify(&program, &groups, &targets, &context, proof),
        argument::Error::Kernel,
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "arithmetic snapshot")?;
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Proof,
    );
    mutate_auth(proof);
    evidence.case(
        "arithmetic0_native_authentication_sibling",
        "crypto/native-authentication",
        error,
        started,
    )?;
    let started = Instant::now();
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Order,
    );
    evidence.case(
        "arithmetic0_crypto_failure_poison_retry",
        "order/poison",
        error,
        started,
    )?;

    let started = Instant::now();
    let old = std::mem::replace(
        &mut proof.arithmetic.linear.algebra,
        proof.arithmetic_statement.witness.clone(),
    );
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "arithmetic snapshot")?;
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Root,
    );
    proof.arithmetic.linear.algebra = old;
    evidence.case(
        "arithmetic0_tensor_root_alias",
        "census/root-alias",
        error,
        started,
    )?;

    let started = Instant::now();
    let mut bad = before
        .fork_for_negative_test()
        .map_err(|_| "arithmetic snapshot")?;
    let error = require_error(
        bad.verify_arithmetic(layout, 1, proof),
        package::Error::Order,
    );
    evidence.case(
        "arithmetic1_reordered_before_arithmetic0",
        "order/reorder",
        error,
        started,
    )?;
    let started = Instant::now();
    let error = require_error(
        bad.verify_arithmetic(layout, 0, proof),
        package::Error::Order,
    );
    evidence.case(
        "arithmetic_reorder_poison_retry",
        "order/poison",
        error,
        started,
    )
}

#[test]
fn segmented_stream_flips_only_one_borrowed_byte_and_handles_empty_parts() {
    let first = [1, 2, 3];
    let last = [4, 5, 6];
    let mut reader = Segmented::new(vec![
        (&[], None),
        (&first, Some(1)),
        (&[], None),
        (&last, None),
    ]);
    let mut output = Vec::new();
    let mut byte = [0; 1];
    while reader.read(&mut byte).unwrap() != 0 {
        output.push(byte[0]);
    }
    assert_eq!(output, [1, 3, 3, 4, 5, 6]);
    assert_eq!(first, [1, 2, 3]);
    let mut reader = Segmented::new(vec![(&first, Some(2))]);
    let mut output = Vec::new();
    reader.read_to_end(&mut output).unwrap();
    assert_eq!(output, [1, 2, 2]);
}

#[test]
#[ignore = "real serial proofs: requires explicit root coordination, TINY_TRANSFORMER_NATIVE_ROOT and a new TINY_TRANSFORMER_NEGATIVE_OUTPUT"]
fn genuine_component_prefix_and_production_reader_negatives() -> Result<(), String> {
    let native = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").ok_or("missing native root")?;
    let output = std::env::var_os("TINY_TRANSFORMER_NEGATIVE_OUTPUT")
        .ok_or("missing public evidence output")?;
    let output = Path::new(&output);
    std::fs::create_dir(output).map_err(|_| "negative evidence output must be new")?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build_global()
        .map_err(|_| "four-worker pool already initialized; run this ignored test alone")?;
    let watchdog = Watchdog::new(
        Arc::new(Mutex::new(None)),
        output.to_path_buf(),
        ProofOptions::default(),
    );
    watchdog.arm("genuine negative fresh package preparation".into())?;
    let mut evidence = Evidence {
        cases: Vec::new(),
        events: Vec::new(),
        log: create(&output.join("cases.jsonl"))?,
        started: Instant::now(),
    };
    let fixture = "ordinary-final-001";
    let words = fixture_words(&Path::new(&native).join(fixture))?;
    let specs = tiny::role_specs();
    let role_index = |role| specs.iter().position(|spec| spec.role == role).unwrap();
    let token_words = words[role_index(Role::Tokens)].clone();
    let label_words = words[role_index(Role::Labels)].clone();
    let run: [u8; 32] =
        Sha256::digest(b"TINY792-GENUINE-NEGATIVE-PREFIX-PUBLIC-FIXTURE-v1\0").into();
    let prepared = endpoints::prepare(run, words).map_err(|_| "fresh native endpoints")?;
    let mut producer = PreparedPackage::prepare(prepared).map_err(|_| "fresh native package")?;
    let expected = producer.expected().clone();
    let header = producer.header().clone();
    let plan = producer.plan().clone();
    // Layout is independently rebuilt, not imported from any proof packet.
    let recipe = model::recipe().map_err(|_| "negative public recipe")?;
    let approved_layout = layout::plan(&recipe).map_err(|_| "negative public layout")?;
    assert_eq!(approved_layout.digest(), producer.layout().digest());
    save(&output.join("expected-statement.bin"), &expected.to_bytes())?;
    save(&output.join("header.bin"), &header.to_bytes())?;
    let mut canonical = package::Coordinator::new(&expected, &header, &plan)
        .map_err(|_| "canonical coordinator")?;
    let initial = canonical
        .fork_for_negative_test()
        .map_err(|_| "initial snapshot")?;

    // All changed roots below are actual fresh hiding allocations. They are
    // isolated negative-test controls, never claimed to form a foreign package.
    let foreign_tokens =
        FreshCommitment::commit(&token_words.iter().copied().map(B::from).collect::<Vec<_>>())
            .map_err(|_| "foreign token allocation")?;
    let foreign_labels =
        FreshCommitment::commit(&label_words.iter().copied().map(B::from).collect::<Vec<_>>())
            .map_err(|_| "foreign label allocation")?;
    let mut foreign_expected = expected.clone();
    foreign_expected.run[0] ^= 1;
    foreign_expected.boundaries[role_index(Role::Tokens)]
        .root
        .root = foreign_tokens.public_root().commitment.root;
    foreign_expected.boundaries[role_index(Role::Labels)]
        .root
        .root = foreign_labels.public_root().commitment.root;
    tiny::validate_statement(&foreign_expected).map_err(|_| "foreign real statement")?;
    watchdog.arm("genuine negative isolated foreign TokenBinding proof".into())?;
    let foreign_started = Instant::now();
    let live = input_prover::prove_with_observer(
        &foreign_expected,
        inputs::Component::TokenBinding,
        &[&token_words, &label_words],
        &[&foreign_tokens, &foreign_labels],
        &mut |stage| eprintln!("GENUINE_NEGATIVE_FOREIGN_TOKEN {stage}"),
    )
    .map_err(|_| "foreign token proof")?;
    inputs::verify(
        &foreign_expected,
        inputs::Component::TokenBinding,
        &live.proof,
    )
    .map_err(|_| "foreign token independent verification")?;
    let mut foreign_payload = Some(argument::proof_to_bytes(&live.proof));
    drop(live);
    let foreign_seconds = foreign_started.elapsed().as_secs_f64();
    let foreign_hash = hex(&Sha256::digest(foreign_payload.as_ref().unwrap()));

    let last = plan.helpers.len() - 1;
    assert!(
        !plan.joins[0].roots.contains(&RootRef::Helper(last)),
        "last helper must be unrelated to join0's opened roots"
    );
    let replacement = FreshCommitment::commit(&vec![B::from(0u32); plan.helpers[last].words])
        .map_err(|_| "replacement actual helper allocation")?;
    let mut changed_header = header.clone();
    changed_header.helpers[last] = replacement.public_root();
    changed_header
        .validate(&expected, &plan)
        .map_err(|_| "changed helper header")?;
    let mut changed_helper = package::Coordinator::new(&expected, &changed_header, &plan)
        .map_err(|_| "changed helper coordinator")?;
    let mut previous: Option<Encoded> = None;
    let mut ordinal = 0;
    loop {
        let event = producer
            .next_event()
            .ok_or("missing genuine prefix event")?;
        let (_, index, name) = label(event);
        watchdog.arm(format!("genuine prefix event {ordinal} {name}/{index}"))?;
        let encoded = producer
            .prove_event(event, &mut |stage| {
                eprintln!("GENUINE_PREFIX_STAGE {ordinal} {name}/{index} {stage}")
            })
            .map_err(|_| format!("genuine prefix proof {ordinal}"))?;
        let before = canonical
            .fork_for_negative_test()
            .map_err(|_| "genuine prefix snapshot")?;
        let verifying = Instant::now();
        match event {
            Event::Input(index) => {
                let mut proof = argument::proof_from_bytes(&encoded.bytes)
                    .map_err(|_| "genuine input decode")?;
                canonical
                    .verify_input(index, &proof)
                    .map_err(|_| format!("genuine input{index} verify"))?;
                changed_helper
                    .verify_input(index, &proof)
                    .map_err(|_| format!("unchanged input{index} under changed last helper"))?;
                let verification_seconds = verifying.elapsed().as_secs_f64();
                if index <= 1 {
                    input_cases(&mut evidence, &before, &expected, index, &mut proof)?;
                }
                if index == 0 {
                    let (program, groups) = inputs::approved(inputs::Component::TokenBinding)
                        .map_err(|_| "token template")?;
                    let mut changed_run = expected.clone();
                    changed_run.run[0] ^= 1;
                    let started = Instant::now();
                    let context = inputs::context(&changed_run, inputs::Component::TokenBinding)
                        .map_err(|_| "changed run context")?;
                    let targets = inputs::targets(&changed_run, inputs::Component::TokenBinding)
                        .map_err(|_| "changed run targets")?;
                    let error = require_error(
                        argument::verify(&program, &groups, &targets, &context, &proof),
                        argument::Error::Context,
                    );
                    let changed = package::Header::new(&changed_run, &plan, header.helpers.clone())
                        .map_err(|_| "changed run header")?;
                    let mut coordinator = package::Coordinator::new(&changed_run, &changed, &plan)
                        .map_err(|_| "changed run coordinator")?;
                    require_error(coordinator.verify_input(0, &proof), package::Error::Proof);
                    evidence.case(
                        "input0_changed_expected_run",
                        "metadata/context",
                        error,
                        started,
                    )?;
                    let mut changed_boundary = expected.clone();
                    changed_boundary.boundaries[role_index(Role::Tokens)]
                        .root
                        .root = foreign_tokens.public_root().commitment.root;
                    let started = Instant::now();
                    let context =
                        inputs::context(&changed_boundary, inputs::Component::TokenBinding)
                            .map_err(|_| "changed real boundary context")?;
                    let targets =
                        inputs::targets(&changed_boundary, inputs::Component::TokenBinding)
                            .map_err(|_| "changed real boundary targets")?;
                    let error = require_error(
                        argument::verify(&program, &groups, &targets, &context, &proof),
                        argument::Error::Context,
                    );
                    let changed =
                        package::Header::new(&changed_boundary, &plan, header.helpers.clone())
                            .map_err(|_| "changed real boundary header")?;
                    let mut coordinator =
                        package::Coordinator::new(&changed_boundary, &changed, &plan)
                            .map_err(|_| "changed real boundary coordinator")?;
                    require_error(coordinator.verify_input(0, &proof), package::Error::Proof);
                    evidence.case(
                        "input0_changed_expected_actual_boundary_root",
                        "metadata/context",
                        error,
                        started,
                    )?;

                    let payload = foreign_payload.take().ok_or("missing foreign proof")?;
                    let mut foreign =
                        argument::proof_from_bytes(&payload).map_err(|_| "foreign token decode")?;
                    let context = inputs::context(&expected, inputs::Component::TokenBinding)
                        .map_err(|_| "canonical token context")?;
                    let targets = inputs::targets(&expected, inputs::Component::TokenBinding)
                        .map_err(|_| "canonical token targets")?;
                    let started = Instant::now();
                    let error = require_error(
                        argument::verify(&program, &groups, &targets, &context, &foreign),
                        argument::Error::Context,
                    );
                    evidence.case(
                        "foreign_same_component_unrewritten_context",
                        "metadata/context",
                        error,
                        started,
                    )?;
                    foreign.arithmetic_statement.context =
                        argument::chunk_context(&program, &groups, &context, 0)
                            .map_err(|_| "rewrite expected token context")?;
                    assert!(foreign.extra.is_empty());
                    let started = Instant::now();
                    let error = require_error(
                        argument::verify(&program, &groups, &targets, &context, &foreign),
                        argument::Error::Kernel,
                    );
                    let mut bad = before
                        .fork_for_negative_test()
                        .map_err(|_| "foreign token snapshot")?;
                    require_error(bad.verify_input(0, &foreign), package::Error::Proof);
                    evidence.case(
                        "foreign_same_component_context_rewritten_native_rejection",
                        "crypto/foreign-statement-transcript",
                        error,
                        started,
                    )?;
                    poison_retry_input(
                        &mut evidence,
                        "foreign_native_failure_poison_retry",
                        &mut bad,
                        0,
                        &proof,
                    )?;
                    drop(foreign);
                    drop(payload);

                    let prefix = prefix(&header);
                    let frame = frame_header(Event::Input(0), encoded.bytes.len());
                    let offset = production_reader::authenticated_corruption_offset_for_test(
                        &encoded.bytes,
                    )?;
                    assert!(offset < encoded.bytes.len());
                    evidence.reader_case(
                        "reader_genuine_input0_authenticated_corruption_locator",
                        "crypto/native-authentication",
                        &expected,
                        vec![
                            (&prefix, None),
                            (&frame, None),
                            (&encoded.bytes, Some(offset)),
                        ],
                        "input 0: Proof",
                        &[],
                    )?;
                }
                if index == 1 {
                    let previous = previous.as_ref().ok_or("missing genuine input0")?;
                    assert_eq!(previous.index, 0);
                    let token_proof = argument::proof_from_bytes(&previous.bytes)
                        .map_err(|_| "previous genuine input0 decode")?;
                    let started = Instant::now();
                    let mut bad = initial
                        .fork_for_negative_test()
                        .map_err(|_| "initial snapshot")?;
                    // The incoming packet's genuine native port opening has
                    // a different response arity. The Coordinator rejects it
                    // in its census before low-level context verification.
                    assert_ne!(
                        proof.joins[0].responses.len(),
                        token_proof.joins[0].responses.len()
                    );
                    let error = require_error(bad.verify_input(0, &proof), package::Error::Proof);
                    evidence.case(
                        "genuine_input1_substituted_for_input0",
                        "census/component-port-shape",
                        error,
                        started,
                    )?;
                    poison_retry_input(
                        &mut evidence,
                        "input1_for_input0_poison_retry",
                        &mut bad,
                        0,
                        &token_proof,
                    )?;
                    let started = Instant::now();
                    let mut bad = before
                        .fork_for_negative_test()
                        .map_err(|_| "input1 snapshot")?;
                    let error =
                        require_error(bad.verify_input(1, &token_proof), package::Error::Root);
                    evidence.case(
                        "genuine_input0_substituted_for_input1",
                        "census/reused-proof-roots",
                        error,
                        started,
                    )?;
                    poison_retry_input(
                        &mut evidence,
                        "input0_for_input1_poison_retry",
                        &mut bad,
                        1,
                        &proof,
                    )?;
                    let started = Instant::now();
                    let mut bad = before
                        .fork_for_negative_test()
                        .map_err(|_| "input1 snapshot")?;
                    let error =
                        require_error(bad.verify_input(0, &token_proof), package::Error::Order);
                    evidence.case(
                        "duplicate_genuine_input0_after_accepted_input0",
                        "order/duplicate",
                        error,
                        started,
                    )?;
                    poison_retry_input(
                        &mut evidence,
                        "duplicate_input_poison_retry",
                        &mut bad,
                        1,
                        &proof,
                    )?;
                    let started = Instant::now();
                    let mut bad = before
                        .fork_for_negative_test()
                        .map_err(|_| "input1 snapshot")?;
                    let error = require_error(bad.verify_input(2, &proof), package::Error::Order);
                    evidence.case(
                        "reordered_input2_before_input1",
                        "order/reorder",
                        error,
                        started,
                    )?;
                    poison_retry_input(
                        &mut evidence,
                        "reordered_input_poison_retry",
                        &mut bad,
                        1,
                        &proof,
                    )?;
                    drop(token_proof);
                    // The production reader decodes its own current packet;
                    // this already verified decoded Input1 is no longer needed.
                    drop(proof);
                    reader_cases(
                        &mut evidence,
                        &expected,
                        &header,
                        &previous.bytes,
                        &encoded.bytes,
                    )?;
                }
                evidence.event(ordinal, &encoded, verification_seconds)?;
            }
            Event::WordJoin(index) => {
                let statement = canonical
                    .join_statement(index)
                    .map_err(|_| "genuine join statement")?;
                let mut proof =
                    join::proof_from_bytes(&plan.joins[index].plan, &statement, &encoded.bytes)
                        .map_err(|_| "genuine join decode")?;
                canonical
                    .verify_join(index, &proof)
                    .map_err(|_| format!("genuine join{index} verify"))?;
                let verification_seconds = verifying.elapsed().as_secs_f64();
                if index == 0 {
                    assert_eq!(changed_helper.verified_events(), inputs::COMPONENTS.len());
                    let changed = changed_helper
                        .join_statement(0)
                        .map_err(|_| "changed helper join statement")?;
                    assert_ne!(changed.context, statement.context);
                    assert!(
                        changed
                            .roots
                            .iter()
                            .zip(&statement.roots)
                            .all(|(a, b)| zkml_reduction::adamw_ssa_gkr::same_root(a, b))
                    );
                    let started = Instant::now();
                    let error = require_error(
                        join::verify(&plan.joins[0].plan, &changed, &proof),
                        join::Error::Opening,
                    );
                    require_error(changed_helper.verify_join(0, &proof), package::Error::Proof);
                    evidence.case(
                        "unrelated_actual_last_helper_changed_all_inputs_accepted_join0_rejected",
                        "crypto/full-header-transcript",
                        error,
                        started,
                    )?;
                    let started = Instant::now();
                    let error =
                        require_error(changed_helper.verify_join(0, &proof), package::Error::Order);
                    assert!(changed_helper.fork_for_negative_test().is_err());
                    evidence.case(
                        "changed_helper_join_failure_poison_retry",
                        "order/poison",
                        error,
                        started,
                    )?;
                    let started = Instant::now();
                    proof.opening.responses[0].queries[0].original_path[0][0] ^= 1;
                    require_error(
                        join::verify(&plan.joins[0].plan, &statement, &proof),
                        join::Error::Opening,
                    );
                    let mut bad = before
                        .fork_for_negative_test()
                        .map_err(|_| "join0 snapshot")?;
                    let error = require_error(bad.verify_join(0, &proof), package::Error::Proof);
                    proof.opening.responses[0].queries[0].original_path[0][0] ^= 1;
                    evidence.case(
                        "join0_native_authentication_sibling",
                        "crypto/native-authentication",
                        error,
                        started,
                    )?;
                    let started = Instant::now();
                    let error = require_error(bad.verify_join(0, &proof), package::Error::Order);
                    evidence.case(
                        "join0_crypto_failure_poison_retry",
                        "order/poison",
                        error,
                        started,
                    )?;
                }
                evidence.event(ordinal, &encoded, verification_seconds)?;
            }
            Event::Arithmetic(0) => {
                let mut proof = argument::proof_from_bytes(&encoded.bytes)
                    .map_err(|_| "genuine arithmetic0 decode")?;
                canonical
                    .verify_arithmetic(&approved_layout, 0, &proof)
                    .map_err(|_| "genuine arithmetic0 verify")?;
                let verification_seconds = verifying.elapsed().as_secs_f64();
                arithmetic_cases(
                    &mut evidence,
                    &before,
                    &header,
                    &plan,
                    &approved_layout,
                    &mut proof,
                )?;
                let started = Instant::now();
                let mut bad = canonical
                    .fork_for_negative_test()
                    .map_err(|_| "post arithmetic0 snapshot")?;
                let error = require_error(
                    bad.verify_arithmetic(&approved_layout, 0, &proof),
                    package::Error::Order,
                );
                evidence.case(
                    "duplicate_genuine_arithmetic0_after_accepted_arithmetic0",
                    "order/duplicate",
                    error,
                    started,
                )?;
                let started = Instant::now();
                let error = require_error(
                    canonical
                        .fork_for_negative_test()
                        .map_err(|_| "incomplete snapshot")?
                        .finish_inventory(),
                    package::Error::Incomplete,
                );
                evidence.case(
                    "genuine_valid_prefix_cannot_finish_whole_inventory",
                    "order/incomplete",
                    error,
                    started,
                )?;
                evidence.event(ordinal, &encoded, verification_seconds)?;
                drop(proof);
                drop(encoded);
                break;
            }
            Event::Arithmetic(_) => return Err("unexpected arithmetic prefix order".into()),
        }
        // Only this current payload and the immediate predecessor survive the
        // loop boundary. No full genuine prefix is retained or saved.
        previous = Some(encoded);
        ordinal += 1;
    }
    drop(previous);
    assert!(foreign_payload.is_none());
    let prefix_events = inputs::COMPONENTS.len() + plan.joins.len() + 1;
    assert_eq!(canonical.verified_events(), prefix_events);
    assert_eq!(evidence.events.len(), prefix_events);
    assert!(prefix_events < plan.events.len());
    let categories = evidence
        .cases
        .iter()
        .filter_map(|value| value["category"].as_str())
        .collect::<std::collections::BTreeSet<_>>();
    let result = json!({
        "scope":"genuine fresh canonical ordinary-fixture component prefix; not a complete transformer package or aggregate security theorem",
        "fixture":fixture,"all_endpoint_roots_are_actual_fresh_allocations":true,"endpoint_roots":plan.expected_openings.len(),"helper_roots":plan.helpers.len(),
        "plan_sha256":hex(&plan.digest()),"layout_sha256":hex(&approved_layout.digest()),"header_sha256":hex(&header.digest()),
        "verified_prefix_events":canonical.verified_events(),"mandatory_total_events":plan.events.len(),"valid_inputs":inputs::COMPONENTS.len(),"valid_word_joins":plan.joins.len(),"valid_arithmetic_parts":1,
        "foreign_component":{"component":"TokenBinding","scope":"isolated component under another genuine35-root statement, not a foreign complete package","proof_sha256":foreign_hash,"proving_serializing_and_independent_verification_seconds":foreign_seconds,"fresh_target_openings":[foreign_tokens.openings_used(),foreign_labels.openings_used()]},
        "negative_cases":evidence.cases.len(),"categories":categories,"cases":evidence.cases,"valid_events":evidence.events,"elapsed_seconds":evidence.started.elapsed().as_secs_f64(),
        "proof_payloads_saved":false,"retained_payload_limit":"current and previous only; production reader allocates its current bounded frame",
        "remaining":["genuine final233/234 incomplete and last-frame mutations during the separately coordinated repeated-fixture full run"],
        "whole_stream_verified":false,"aggregate_100_bit_theorem":"not established by these tests"
    });
    save(
        &output.join("RESULT.json"),
        &serde_json::to_vec_pretty(&result).map_err(|_| "negative result encoding")?,
    )?;
    println!(
        "Genuine negative prefix: {} actual verified events, {} negative cases; no whole-stream success",
        prefix_events, result["negative_cases"]
    );
    Ok(())
}

/// Isolate the complete35-boundary context promise: TokenBinding opens neither
/// InitialMasters root, and both statements retain the exact same target roots.
/// The replacement commits the same captured words with a new genuine pad.
#[test]
#[ignore = "one real TokenBinding proof: requires root coordination, TINY_TRANSFORMER_NATIVE_ROOT and a new TINY_TRANSFORMER_UNRELATED_BOUNDARY_OUTPUT"]
fn genuine_unrelated_boundary_context_binding() -> Result<(), String> {
    let native = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").ok_or("missing native root")?;
    let output = std::env::var_os("TINY_TRANSFORMER_UNRELATED_BOUNDARY_OUTPUT")
        .ok_or("missing unrelated boundary evidence output")?;
    let output = Path::new(&output);
    std::fs::create_dir(output).map_err(|_| "unrelated boundary output must be new")?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build_global()
        .map_err(|_| "four-worker pool already initialized; run this ignored test alone")?;
    let watchdog = Watchdog::new(
        Arc::new(Mutex::new(None)),
        output.to_path_buf(),
        ProofOptions::default(),
    );
    watchdog.arm("genuine unrelated boundary preparation and TokenBinding proof".into())?;
    let mut evidence = Evidence {
        cases: Vec::new(),
        events: Vec::new(),
        log: create(&output.join("cases.jsonl"))?,
        started: Instant::now(),
    };
    let fixture = "ordinary-final-001";
    let words = fixture_words(&Path::new(&native).join(fixture))?;
    let specs = tiny::role_specs();
    let masters_index = specs
        .iter()
        .position(|spec| spec.role == Role::InitialMasters)
        .ok_or("initial masters role")?;
    let masters = words[masters_index]
        .iter()
        .copied()
        .map(B::from)
        .collect::<Vec<_>>();
    let run: [u8; 32] =
        Sha256::digest(b"TINY792-GENUINE-UNRELATED-BOUNDARY-PUBLIC-FIXTURE-v1\0").into();
    let prepared =
        endpoints::prepare(run, words).map_err(|_| "fresh unrelated boundary endpoints")?;
    let mut producer =
        PreparedPackage::prepare(prepared).map_err(|_| "fresh unrelated boundary package")?;
    let expected = producer.expected().clone();
    let header = producer.header().clone();
    let plan = producer.plan().clone();
    let replacement =
        FreshCommitment::commit(&masters).map_err(|_| "actual replacement master allocation")?;
    drop(masters);
    let replacement_root = replacement.public_root();
    let mut changed = expected.clone();
    assert_ne!(
        changed.boundaries[masters_index].root.root,
        replacement_root.commitment.root
    );
    changed.boundaries[masters_index].root.root = replacement_root.commitment.root;
    let changed_header = package::Header::new(&changed, &plan, header.helpers.clone())
        .map_err(|_| "changed unrelated boundary header")?;
    let component = inputs::Component::TokenBinding;
    assert!(
        !inputs::expected_roles(component)
            .map_err(|_| "token roles")?
            .contains(&Role::InitialMasters)
    );
    let targets = inputs::targets(&expected, component).map_err(|_| "original token targets")?;
    let changed_targets =
        inputs::targets(&changed, component).map_err(|_| "changed token targets")?;
    assert_eq!(targets.len(), changed_targets.len());
    assert!(
        targets
            .iter()
            .zip(&changed_targets)
            .all(|(a, b)| zkml_reduction::adamw_ssa_gkr::same_root(a, b))
    );
    let original_context = inputs::context(&expected, component).map_err(|_| "original context")?;
    let changed_context = inputs::context(&changed, component).map_err(|_| "changed context")?;
    assert_ne!(original_context, changed_context);
    save(&output.join("expected-statement.bin"), &expected.to_bytes())?;
    save(&output.join("header.bin"), &header.to_bytes())?;
    save(&output.join("changed-statement.bin"), &changed.to_bytes())?;
    save(
        &output.join("changed-header.bin"),
        &changed_header.to_bytes(),
    )?;
    let mut canonical = package::Coordinator::new(&expected, &header, &plan)
        .map_err(|_| "unrelated boundary canonical coordinator")?;
    assert_eq!(producer.next_event(), Some(Event::Input(0)));
    let encoded = producer
        .prove_event(Event::Input(0), &mut |stage| {
            eprintln!("GENUINE_UNRELATED_BOUNDARY_TOKEN {stage}")
        })
        .map_err(|_| "unrelated boundary genuine token proof")?;
    let verifying = Instant::now();
    let mut proof = argument::proof_from_bytes(&encoded.bytes)
        .map_err(|_| "unrelated boundary genuine proof decode")?;
    canonical
        .verify_input(0, &proof)
        .map_err(|_| "original genuine token must verify first")?;
    evidence.event(0, &encoded, verifying.elapsed().as_secs_f64())?;
    let (program, groups) =
        inputs::approved(component).map_err(|_| "unrelated boundary token program")?;
    let started = Instant::now();
    let low = require_error(
        argument::verify(
            &program,
            &groups,
            &changed_targets,
            &changed_context,
            &proof,
        ),
        argument::Error::Context,
    );
    let mut bad = package::Coordinator::new(&changed, &changed_header, &plan)
        .map_err(|_| "changed unrelated boundary coordinator")?;
    let error = require_error(bad.verify_input(0, &proof), package::Error::Proof);
    evidence.case(
        "unrelated_actual_initial_masters_root_changed_with_identical_token_targets",
        "metadata/complete-statement-context",
        format!("argument:{low}; coordinator:{error}"),
        started,
    )?;
    poison_retry_input(
        &mut evidence,
        "unrelated_boundary_context_failure_poison_retry",
        &mut bad,
        0,
        &proof,
    )?;

    // Also bypass the top-level string comparison by coherently rewriting its
    // expected chunk context; the genuine old transcript still fails natively.
    let original_chunk_context = std::mem::replace(
        &mut proof.arithmetic_statement.context,
        argument::chunk_context(&program, &groups, &changed_context, 0)
            .map_err(|_| "changed expected chunk context")?,
    );
    assert!(proof.extra.is_empty());
    let started = Instant::now();
    let low = require_error(
        argument::verify(
            &program,
            &groups,
            &changed_targets,
            &changed_context,
            &proof,
        ),
        argument::Error::Kernel,
    );
    let mut bad = package::Coordinator::new(&changed, &changed_header, &plan)
        .map_err(|_| "rewritten unrelated boundary coordinator")?;
    let error = require_error(bad.verify_input(0, &proof), package::Error::Proof);
    proof.arithmetic_statement.context = original_chunk_context;
    evidence.case(
        "unrelated_boundary_expected_context_rewritten_native_rejection",
        "crypto/complete-statement-transcript",
        format!("argument:{low}; coordinator:{error}"),
        started,
    )?;
    poison_retry_input(
        &mut evidence,
        "unrelated_boundary_native_failure_poison_retry",
        &mut bad,
        0,
        &proof,
    )?;
    let started = Instant::now();
    let error = require_error(
        canonical
            .fork_for_negative_test()
            .map_err(|_| "unrelated boundary valid snapshot")?
            .finish_inventory(),
        package::Error::Incomplete,
    );
    evidence.case(
        "unrelated_boundary_single_genuine_component_cannot_finish_inventory",
        "order/incomplete",
        error,
        started,
    )?;
    let original_master_count = encoded
        .root_counts
        .iter()
        .find(|count| count.root == RootRef::Boundary(masters_index))
        .ok_or("master opening count")?
        .used;
    assert_eq!(original_master_count, 0);
    assert_eq!(replacement.openings_used(), 0);
    assert_eq!(canonical.verified_events(), 1);
    let result = json!({
        "scope":"one genuine TokenBinding regression for an unrelated boundary; not a complete transformer package or aggregate security theorem",
        "fixture":fixture,"all_original_endpoint_roots_are_actual_fresh_allocations":true,"original_boundary_roots":specs.len(),"original_endpoint_roots":plan.expected_openings.len(),
        "changed_role":"InitialMasters","replacement_is_actual_fresh_allocation_of_identical_native_words":true,"token_and_label_target_roots_unchanged":true,
        "original_master_root":hex(&expected.boundaries[masters_index].root.root),"replacement_master_root":hex(&replacement_root.commitment.root),"replacement_root_openings":replacement.openings_used(),"original_master_root_openings":original_master_count,
        "original_header_sha256":hex(&header.digest()),"changed_header_sha256":hex(&changed_header.digest()),"original_statement_sha256":hex(&Sha256::digest(expected.to_bytes())),"changed_statement_sha256":hex(&Sha256::digest(changed.to_bytes())),
        "genuine_valid_events":canonical.verified_events(),"negative_cases":evidence.cases.len(),"cases":evidence.cases,"valid_events":evidence.events,"elapsed_seconds":evidence.started.elapsed().as_secs_f64(),
        "proof_payloads_saved":false,"whole_stream_verified":false,"aggregate_100_bit_theorem":"not established by these tests"
    });
    drop(proof);
    drop(encoded);
    save(
        &output.join("RESULT.json"),
        &serde_json::to_vec_pretty(&result).map_err(|_| "unrelated boundary result encoding")?,
    )?;
    println!(
        "Genuine unrelated boundary regression: one real accepted TokenBinding, {} expected rejections; no whole-stream success",
        result["negative_cases"]
    );
    Ok(())
}
