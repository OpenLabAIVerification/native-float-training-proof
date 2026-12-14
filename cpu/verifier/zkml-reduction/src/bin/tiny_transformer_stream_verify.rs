//! Verifier-only, one-packet-at-a-time tiny-transformer stream reader.
//! The expected public statement is supplied independently of the stream.
//! Successful event verification is reported only after the actual component
//! checks; structural metadata alone cannot complete the coordinator.
use package::codec::{ProofCodec, ProofOptions};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::Path,
    time::Instant,
};
use zkml_reduction::adamw_logup_gkr::MaskProfile;
use zkml_reduction::private_training::{
    argument, tiny_transformer as tiny, tiny_transformer_layout as layout,
    tiny_transformer_model_graph as model, tiny_transformer_package as package,
    tiny_transformer_word_join as join,
};

const MAGIC: &[u8; 8] = b"T792ST01";
const MAX_HEADER_BYTES: usize = 1 << 20;
const NEGATIVE_EVIDENCE_ENV: &str = "TINY_TRANSFORMER_NEGATIVE_EVIDENCE_FILE";
#[cfg(feature = "tiny-transformer-negative-tests")]
#[path = "tiny_transformer_stream_verify/negative.rs"]
mod negative;
fn bytes(reader: &mut impl Read, size: usize) -> Result<Vec<u8>, String> {
    // Length prefixes are untrusted. Grow only as bytes actually arrive, with
    // fallible allocation, rather than allocating a claimed multi-GB body up
    // front. The caller separately enforces the protocol's payload limit.
    let mut out = Vec::new();
    let mut chunk = [0u8; 65_536];
    while out.len() < size {
        let wanted = (size - out.len()).min(chunk.len());
        let count = reader
            .read(&mut chunk[..wanted])
            .map_err(|e| e.to_string())?;
        if count == 0 {
            return Err("truncated stream".into());
        }
        out.try_reserve(count)
            .map_err(|_| "stream allocation".to_string())?;
        out.extend_from_slice(&chunk[..count]);
    }
    Ok(out)
}
fn integer(reader: &mut impl Read) -> Result<usize, String> {
    let raw = bytes(reader, 8)?;
    usize::try_from(u64::from_le_bytes(raw.try_into().unwrap()))
        .map_err(|_| "integer overflow".into())
}
fn bounded_file(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let mut file = File::open(path)
        .map_err(|e| e.to_string())?
        .take(limit as u64 + 1);
    let mut result = Vec::new();
    file.read_to_end(&mut result).map_err(|e| e.to_string())?;
    if result.len() > limit {
        return Err("expected statement length".into());
    }
    Ok(result)
}
fn label(event: package::Event) -> (u8, usize, &'static str) {
    match event {
        package::Event::Input(i) => (0, i, "input"),
        package::Event::WordJoin(i) => (1, i, "word-join"),
        package::Event::Arithmetic(i) => (2, i, "arithmetic"),
    }
}
fn emit(value: serde_json::Value) -> Result<(), String> {
    println!("{}", value);
    io::stdout().flush().map_err(|e| e.to_string())
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (args, options) = ProofOptions::parse_cli(&args, 1).map_err(|error| format!(
        "usage: tiny_transformer_stream_verify EXPECTED_STATEMENT [--codec legacy|compact] [--mask-profile separate|packed] < FRAMED_STREAM: {error}"
    ))?;
    let expected = tiny::Statement::from_bytes(&bounded_file(
        Path::new(&args[0]),
        zkml_verifier::tiny_transformer::MAX_STATEMENT_BYTES,
    )?)
    .map_err(|e| format!("statement: {e:?}"))?;
    tiny::validate_statement(&expected).map_err(|e| format!("profile: {e:?}"))?;
    let evidence = std::env::var_os(NEGATIVE_EVIDENCE_ENV);
    negative_options_policy(options, evidence.is_some())?;
    #[cfg(not(feature = "tiny-transformer-negative-tests"))]
    if evidence.is_some() {
        return Err("negative-test evidence requested without the opt-in feature".into());
    }
    #[cfg(feature = "tiny-transformer-negative-tests")]
    if let Some(path) = evidence {
        let mut harness = negative::Harness::new(Path::new(&path))?;
        return verify_stream_impl(
            &expected,
            &mut BufReader::new(io::stdin().lock()),
            emit,
            options,
            Some(&mut harness),
        );
    }
    verify_stream_with_options(
        &expected,
        &mut BufReader::new(io::stdin().lock()),
        emit,
        options,
    )
}
fn negative_options_policy(options: ProofOptions, evidence_requested: bool) -> Result<(), String> {
    if evidence_requested && options != ProofOptions::default() {
        return Err(
            "selected proof options are unsupported by the legacy negative-evidence harness".into(),
        );
    }
    Ok(())
}
fn verify_stream(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
) -> Result<(), String> {
    verify_stream_with_options(expected, reader, emit, ProofOptions::default())
}
fn verify_stream_with_options(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    options: ProofOptions,
) -> Result<(), String> {
    #[cfg(feature = "tiny-transformer-negative-tests")]
    {
        verify_stream_impl(expected, reader, emit, options, None)
    }
    #[cfg(not(feature = "tiny-transformer-negative-tests"))]
    {
        verify_stream_impl(expected, reader, emit, options)
    }
}

/// Decode and verify exactly one canonical frame. All production and negative
/// test paths use these same ordering, options, census and cryptographic checks.
struct Frame {
    tag: u8,
    index: usize,
    payload: Vec<u8>,
    hash: String,
}
fn read_frame(
    reader: &mut impl Read,
    ordinal: usize,
    event: package::Event,
    limit: usize,
) -> Result<Frame, String> {
    let (expected_tag, expected_index, _) = label(event);
    let tag = bytes(reader, 1)?[0];
    let index = integer(reader)?;
    if tag != expected_tag || index != expected_index {
        return Err(format!("event {ordinal} order"));
    }
    let size = integer(reader)?;
    if size > limit {
        return Err(format!("event {ordinal} payload length"));
    }
    let payload = bytes(reader, size)?;
    let hash = Sha256::digest(&payload)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(Frame {
        tag,
        index,
        payload,
        hash,
    })
}
// Retained for the explicitly legacy-only feature-gated negative harness.
fn verify_payload(
    frame: Frame,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
) -> Result<serde_json::Value, String> {
    verify_payload_with_options(
        frame,
        ordinal,
        event,
        coordinator,
        layout,
        plan,
        ProofOptions::default(),
    )
}
fn verify_payload_with_options(
    frame: Frame,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
    options: ProofOptions,
) -> Result<serde_json::Value, String> {
    if plan.options(options.codec) != options {
        return Err("argument mask profile does not match the approved plan".into());
    }
    let (tag, index, name) = label(event);
    if frame.tag != tag || frame.index != index {
        return Err(format!("event {ordinal} order"));
    }
    let Frame { payload, hash, .. } = frame;
    let size = payload.len();
    let started = Instant::now();
    match event {
        package::Event::Input(i) => {
            let proof = options
                .decode_argument(&payload)
                .map_err(|e| format!("input decode: {e:?}"))?;
            drop(payload);
            coordinator
                .verify_input_packet(i, &proof)
                .map_err(|e| format!("input {i}: {e:?}"))?;
        }
        package::Event::WordJoin(i) => {
            let expected = coordinator
                .join_statement(i)
                .map_err(|e| format!("join context: {e:?}"))?;
            let proof = options
                .decode_join(&plan.joins[i].plan, &expected, &payload)
                .map_err(|e| format!("join decode: {e:?}"))?;
            drop(payload);
            coordinator
                .verify_join_packet(i, &proof)
                .map_err(|e| format!("join {i}: {e:?}"))?;
        }
        package::Event::Arithmetic(i) => {
            let proof = options
                .decode_argument(&payload)
                .map_err(|e| format!("arithmetic decode: {e:?}"))?;
            drop(payload);
            coordinator
                .verify_arithmetic_packet(layout, i, &proof)
                .map_err(|e| format!("arithmetic {i}: {e:?}"))?;
        }
    }
    Ok(options.receipt(
        serde_json::json!({"verified_event":ordinal,"kind":name,"index":index,"proof_bytes":size,"proof_sha256":hash,"verification_seconds":started.elapsed().as_secs_f64(),"whole_stream_verified":false}),
    ))
}
fn verify_frame(
    reader: &mut impl Read,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
) -> Result<serde_json::Value, String> {
    verify_frame_with_options(
        reader,
        ordinal,
        event,
        coordinator,
        layout,
        plan,
        ProofOptions::default(),
    )
}
fn verify_frame_with_options(
    reader: &mut impl Read,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
    options: ProofOptions,
) -> Result<serde_json::Value, String> {
    let limit = coordinator
        .frame_limit(layout, event, options.codec)
        .map_err(|e| format!("frame plan: {e:?}"))?;
    let frame = read_frame(reader, ordinal, event, limit)?;
    verify_payload_with_options(frame, ordinal, event, coordinator, layout, plan, options)
}
fn finish_stream(
    reader: &mut impl Read,
    coordinator: package::Coordinator<'_>,
) -> Result<serde_json::Value, String> {
    finish_stream_with_options(reader, coordinator, ProofOptions::default())
}
fn finish_stream_with_options(
    reader: &mut impl Read,
    coordinator: package::Coordinator<'_>,
    options: ProofOptions,
) -> Result<serde_json::Value, String> {
    let mut extra = [0u8; 1];
    if reader.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing stream bytes".into());
    }
    let inventory = coordinator
        .finish_inventory()
        .map_err(|e| format!("incomplete inventory: {e:?}"))?;
    Ok(options.receipt(serde_json::json!({
        "whole_stream_verified":true,"verified_events":inventory.verified_events,
        "endpoint_roots":inventory.endpoint_roots,"tensor_roots":inventory.tensor_roots,
        "native_openings":inventory.native_openings,"masking_trees":inventory.masking_trees,
        "scope":"one pinned fresh tiny CPU step; conditional native PCS/masking/ROM assumptions",
        "aggregate_100_bit_theorem":"not established by this verification record"
    })))
}
fn verify_stream_impl(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    mut emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    options: ProofOptions,
    #[cfg(feature = "tiny-transformer-negative-tests")] mut probes: Option<&mut negative::Harness>,
) -> Result<(), String> {
    #[cfg(feature = "tiny-transformer-negative-tests")]
    negative_options_policy(options, probes.is_some())?;
    tiny::validate_statement(expected).map_err(|e| format!("profile: {e:?}"))?;
    if tiny::execution_step(expected).map_err(|e| format!("step: {e:?}"))?
        != tiny::ExecutionStep::Fresh
    {
        return Err("carried step requires the two-step chain verifier".into());
    }
    let recipe = model::recipe().map_err(|e| format!("model: {e:?}"))?;
    let layout = layout::plan_with_planner(&recipe, options.packet_planner, options.fp32_lowering).map_err(|e| format!("layout: {e:?}"))?;
    let plan = package::Plan::from_layout_with_options(&layout, options)
        .map_err(|e| format!("plan: {e:?}"))?;
    if bytes(reader, 8)? != options.fresh_magic() {
        return Err("stream magic".into());
    }
    let header_len = integer(reader)?;
    if header_len > MAX_HEADER_BYTES {
        return Err("header length".into());
    }
    let header = package::Header::from_bytes(&bytes(reader, header_len)?, expected, &plan)
        .map_err(|e| format!("header: {e:?}"))?;
    let mut coordinator = package::Coordinator::new(expected, &header, &plan)
        .map_err(|e| format!("coordinator: {e:?}"))?;
    emit(
        options.receipt(serde_json::json!({"header_accepted":true,"expected_events":plan.events.len(),"whole_stream_verified":false})),
    )?;
    for (ordinal, &event) in plan.events.iter().enumerate() {
        #[cfg(feature = "tiny-transformer-negative-tests")]
        if let Some(harness) = probes.as_deref_mut() {
            let limit = coordinator
                .frame_limit(&layout, event, options.codec)
                .map_err(|e| format!("frame plan: {e:?}"))?;
            let frame = read_frame(reader, ordinal, event, limit)?;
            harness.before_frame(ordinal, event, &frame, &coordinator, &layout, &plan)?;
            emit(verify_payload_with_options(
                frame,
                ordinal,
                event,
                &mut coordinator,
                &layout,
                &plan,
                options,
            )?)?;
            continue;
        }
        emit(verify_frame_with_options(
            reader,
            ordinal,
            event,
            &mut coordinator,
            &layout,
            &plan,
            options,
        )?)?;
    }
    #[cfg(feature = "tiny-transformer-negative-tests")]
    if let Some(harness) = probes.as_deref_mut() {
        harness.after_all(&coordinator)?;
        harness.finish()?;
    }
    #[allow(unused_mut)]
    let mut receipt = finish_stream_with_options(reader, coordinator, options)?;
    #[cfg(feature = "tiny-transformer-negative-tests")]
    if let Some(harness) = probes.as_deref() {
        receipt["negative_tests"] = harness.summary();
    }
    emit(receipt)
}
/// Test-only entry to the exact production reader; no reduced event plan or
/// pre-approved-prefix shortcut is introduced.
#[cfg(test)]
pub(crate) fn verify_for_test(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
) -> Result<(), String> {
    verify_stream(expected, reader, emit)
}
/// Explicit-mode entry to the same unreduced approved production plan.
#[cfg(test)]
pub(crate) fn verify_for_test_with_options(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    options: ProofOptions,
) -> Result<(), String> {
    verify_stream_with_options(expected, reader, emit, options)
}
#[cfg(all(test, feature = "tiny-transformer-negative-tests"))]
pub(crate) fn authenticated_corruption_offset_for_test(payload: &[u8]) -> Result<usize, String> {
    negative::authenticated_corruption_offset(payload)
}
fn main() {
    if let Err(error) = run() {
        eprintln!("Stream rejected: {error}");
        std::process::exit(1);
    }
}

fn negative_codec_policy(codec: ProofCodec, evidence_requested: bool) -> Result<(), String> {
    negative_options_policy(
        ProofOptions::new(codec, MaskProfile::SeparateV1),
        evidence_requested,
    )
}
fn verify_stream_with_codec(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    codec: ProofCodec,
) -> Result<(), String> {
    verify_stream_with_options(
        expected,
        reader,
        emit,
        ProofOptions::new(codec, MaskProfile::SeparateV1),
    )
}
fn verify_payload_with_codec(
    frame: Frame,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
    codec: ProofCodec,
) -> Result<serde_json::Value, String> {
    verify_payload_with_options(
        frame,
        ordinal,
        event,
        coordinator,
        layout,
        plan,
        ProofOptions::new(codec, MaskProfile::SeparateV1),
    )
}
fn verify_frame_with_codec(
    reader: &mut impl Read,
    ordinal: usize,
    event: package::Event,
    coordinator: &mut package::Coordinator<'_>,
    layout: &layout::Layout,
    plan: &package::Plan,
    codec: ProofCodec,
) -> Result<serde_json::Value, String> {
    verify_frame_with_options(
        reader,
        ordinal,
        event,
        coordinator,
        layout,
        plan,
        ProofOptions::new(codec, MaskProfile::SeparateV1),
    )
}
fn finish_stream_with_codec(
    reader: &mut impl Read,
    coordinator: package::Coordinator<'_>,
    codec: ProofCodec,
) -> Result<serde_json::Value, String> {
    finish_stream_with_options(
        reader,
        coordinator,
        ProofOptions::new(codec, MaskProfile::SeparateV1),
    )
}
#[cfg(test)]
pub(crate) fn verify_for_test_with_codec(
    expected: &tiny::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    codec: ProofCodec,
) -> Result<(), String> {
    verify_stream_with_codec(expected, reader, emit, codec)
}

#[cfg(test)]
mod tests {
    fn first_frame_limit(codec: ProofCodec) -> usize {
        use zkml_reduction::private_training::tiny_transformer_inputs as inputs;
        let (p, groups) = inputs::approved(inputs::Component::TokenBinding).unwrap();
        package::frame_limits::argument_limit(
            layout::Shape::of(&p),
            &groups.iter().map(|(_, g)| g.len()).collect::<Vec<_>>(),
            codec,
        )
        .unwrap()
    }

    use super::*;
    use std::io::Cursor;
    use zkml_reduction::{
        adamw_native_private_pcs::{self as pcs, Root},
        hash_pcs::LigeroCommitment,
    };

    // Synthetic roots test framing and routing only; they are never treated as
    // accepted proofs or private-run evidence.
    fn root(index: usize) -> Root {
        let mut digest = [0xa5; 32];
        digest[..8].copy_from_slice(&(index as u64 + 1).to_le_bytes());
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest, true),
        }
    }
    fn fixture() -> (tiny::Statement, Vec<u8>) {
        let expected =
            tiny::statement_with_roots([0x79; 32], &(0..35).map(root).collect::<Vec<_>>()).unwrap();
        let recipe = model::recipe().unwrap();
        let layout = layout::plan(&recipe).unwrap();
        let plan = package::Plan::from_layout(&layout).unwrap();
        let header = package::Header::new(
            &expected,
            &plan,
            (35..35 + plan.helpers.len()).map(root).collect(),
        )
        .unwrap()
        .to_bytes();
        let mut prefix = MAGIC.to_vec();
        prefix.extend_from_slice(&(header.len() as u64).to_le_bytes());
        prefix.extend_from_slice(&header);
        (expected, prefix)
    }
    fn reject(expected: &tiny::Statement, stream: Vec<u8>, reason: &str) {
        let mut receipts = Vec::new();
        let error = verify_stream(expected, &mut Cursor::new(stream), |value| {
            receipts.push(value);
            Ok(())
        })
        .unwrap_err();
        assert!(error.contains(reason), "unexpected error: {error}");
        assert!(receipts.iter().all(|v| v["whole_stream_verified"] != true));
        assert!(receipts.iter().all(|v| v.get("verified_event").is_none()));
    }
    #[test]
    fn incomplete_malformed_and_unproved_streams_never_complete() {
        let (expected, prefix) = fixture();
        reject(&expected, b"BADMAGIC".to_vec(), "magic");
        let mut oversized = MAGIC.to_vec();
        oversized.extend_from_slice(&(MAX_HEADER_BYTES as u64 + 1).to_le_bytes());
        reject(&expected, oversized, "header length");
        reject(&expected, prefix.clone(), "truncated stream");
        for (tag, index) in [(2u8, 0u64), (0, 1)] {
            let mut stream = prefix.clone();
            stream.push(tag);
            stream.extend_from_slice(&index.to_le_bytes());
            reject(&expected, stream, "event 0 order");
        }
        let mut oversized = prefix.clone();
        oversized.push(0);
        oversized.extend_from_slice(&0u64.to_le_bytes());
        oversized.extend_from_slice(&(argument::MAX_PROOF_BYTES as u64 + 1).to_le_bytes());
        reject(&expected, oversized, "payload length");
        let mut truncated = prefix.clone();
        truncated.push(0);
        truncated.extend_from_slice(&0u64.to_le_bytes());
        truncated.extend_from_slice(&(first_frame_limit(ProofCodec::Legacy) as u64).to_le_bytes());
        reject(&expected, truncated, "truncated stream");
        let mut unproved = prefix.clone();
        unproved.push(0);
        unproved.extend_from_slice(&0u64.to_le_bytes());
        unproved.extend_from_slice(&0u64.to_le_bytes());
        reject(&expected, unproved, "input decode");
        let mut different = expected;
        different.run[0] ^= 1;
        reject(&different, prefix, "header");
    }
    #[test]
    fn bounded_reader_checks_received_data_before_allocating_claimed_length() {
        let mut short = Cursor::new(vec![1, 2, 3]);
        assert_eq!(
            bytes(&mut short, usize::MAX).unwrap_err(),
            "truncated stream"
        );
        assert_eq!(short.position(), 3);
        assert_eq!(
            bytes(&mut Cursor::new(vec![1, 2, 3]), 2).unwrap(),
            vec![1, 2]
        );
    }
    fn prefix_for_codec(prefix: &[u8], codec: ProofCodec) -> Vec<u8> {
        let mut result = prefix.to_vec();
        result[..8].copy_from_slice(codec.fresh_magic());
        result
    }
    fn input_frame(mut prefix: Vec<u8>, payload: &[u8]) -> Vec<u8> {
        prefix.push(0);
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        prefix.extend_from_slice(payload);
        prefix
    }
    fn reject_with_codec(
        expected: &tiny::Statement,
        stream: &[u8],
        codec: ProofCodec,
        reason: &str,
    ) {
        let mut receipts = Vec::new();
        let error = verify_for_test_with_codec(
            expected,
            &mut Cursor::new(stream),
            |receipt| {
                receipts.push(receipt);
                Ok(())
            },
            codec,
        )
        .unwrap_err();
        assert!(
            error.contains(reason),
            "unexpected {codec:?} error: {error}"
        );
        assert!(receipts.iter().all(|r| r["whole_stream_verified"] != true));
        assert!(receipts.iter().all(|r| r.get("verified_event").is_none()));
        assert!(receipts.iter().all(|r| r["proof_codec"] == codec.label()));
    }
    fn mixed_argument(codec: ProofCodec, native_mismatch: bool) -> Vec<u8> {
        use zkml_reduction::adamw_ssa_gkr as kernel;
        // Correct typed statement and outer prefix, deliberately wrong nested
        // mode. This is a decoder-routing fixture, never a valid proof.
        let statement = kernel::Statement {
            shape_sha256: [3; 32],
            context: b"synthetic mixed-codec context".to_vec(),
            witness: root(9000),
            operands: root(9001),
            wires: 2,
            operations: 1,
        };
        let (outer, matching_kernel, other_kernel, other_native) = match codec {
            ProofCodec::Legacy => (b"PTRNGK01", b"AWSAGK01", b"AWSAGK04", b"OP3NPJ04"),
            ProofCodec::Compact => (b"PTRNGK04", b"AWSAGK04", b"AWSAGK01", b"OP3NPJ03"),
        };
        let mut out = outer.to_vec();
        out.extend_from_slice(&1u64.to_le_bytes());
        let statement = kernel::statement_to_bytes(&statement);
        out.extend_from_slice(&(statement.len() as u64).to_le_bytes());
        out.extend_from_slice(&statement);
        let body = if native_mismatch {
            let mut native = other_native.to_vec();
            native.extend_from_slice(&0u64.to_le_bytes());
            let mut kernel = matching_kernel.to_vec();
            kernel.extend_from_slice(&(native.len() as u64).to_le_bytes());
            kernel.extend_from_slice(&native);
            kernel
        } else {
            other_kernel.to_vec()
        };
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(&body);
        assert!(matches!(
            codec.decode_argument(&out),
            Err(zkml_verifier::wire::WireError::BadFraming)
        ));
        out
    }

    #[test]
    fn configured_fresh_modes_reject_wrong_magic_mixed_nested_proofs_and_incomplete_prefixes() {
        let (expected, legacy_prefix) = fixture();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let prefix = prefix_for_codec(&legacy_prefix, codec);
            reject_with_codec(&expected, &prefix, codec, "truncated stream");
            let other = if codec == ProofCodec::Legacy {
                ProofCodec::Compact
            } else {
                ProofCodec::Legacy
            };
            reject_with_codec(
                &expected,
                &prefix_for_codec(&prefix, other),
                codec,
                "stream magic",
            );
            let wrong_outer = match other {
                ProofCodec::Legacy => b"PTRNGK01",
                ProofCodec::Compact => b"PTRNGK04",
            };
            reject_with_codec(
                &expected,
                &input_frame(prefix.clone(), wrong_outer),
                codec,
                "input decode: BadFraming",
            );
            for native in [false, true] {
                reject_with_codec(
                    &expected,
                    &input_frame(prefix.clone(), &mixed_argument(codec, native)),
                    codec,
                    "input decode: BadFraming",
                );
            }
        }
    }

    #[test]
    fn compact_fresh_frames_retain_caps_order_and_incremental_truncation_checks() {
        let (expected, legacy_prefix) = fixture();
        let codec = ProofCodec::Compact;
        let prefix = prefix_for_codec(&legacy_prefix, codec);
        let mut large_header = codec.fresh_magic().to_vec();
        large_header.extend_from_slice(&(MAX_HEADER_BYTES as u64 + 1).to_le_bytes());
        reject_with_codec(&expected, &large_header, codec, "header length");
        for (tag, index) in [(2u8, 0u64), (0, 1)] {
            let mut wrong = prefix.clone();
            wrong.push(tag);
            wrong.extend_from_slice(&index.to_le_bytes());
            reject_with_codec(&expected, &wrong, codec, "event 0 order");
        }
        for (size, error) in [
            (first_frame_limit(codec) + 1, "payload length"),
            (first_frame_limit(codec), "truncated stream"),
        ] {
            let mut stream = prefix.clone();
            stream.push(0);
            stream.extend_from_slice(&0u64.to_le_bytes());
            stream.extend_from_slice(&(size as u64).to_le_bytes());
            reject_with_codec(&expected, &stream, codec, error);
        }
    }

    #[test]
    fn both_fresh_modes_require_eof_and_actual_completed_inventory() {
        let (expected, prefix) = fixture();
        let recipe = model::recipe().unwrap();
        let l = layout::plan(&recipe).unwrap();
        let plan = package::Plan::from_layout(&l).unwrap();
        let header = package::Header::from_bytes(&prefix[16..], &expected, &plan).unwrap();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let coordinator = package::Coordinator::new(&expected, &header, &plan).unwrap();
            assert!(
                finish_stream_with_codec(&mut Cursor::new([]), coordinator, codec)
                    .unwrap_err()
                    .contains("incomplete inventory")
            );
            let coordinator = package::Coordinator::new(&expected, &header, &plan).unwrap();
            assert_eq!(
                finish_stream_with_codec(&mut Cursor::new([1]), coordinator, codec).unwrap_err(),
                "trailing stream bytes"
            );
        }
    }

    #[test]
    fn verifier_cli_requires_explicit_known_trailing_codec_and_legacy_negative_harness() {
        use std::ffi::OsString;
        let args = |values: &[&str]| values.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(
            ProofCodec::parse_cli(&args(&["expected"]), 1).unwrap().1,
            ProofCodec::Legacy
        );
        assert_eq!(
            ProofCodec::parse_cli(&args(&["expected", "--codec", "compact"]), 1)
                .unwrap()
                .1,
            ProofCodec::Compact
        );
        for invalid in [
            args(&[]),
            args(&["expected", "--codec"]),
            args(&["expected", "--unknown", "compact"]),
            args(&["expected", "--codec", "auto"]),
            args(&["expected", "--codec", "compact", "--codec", "legacy"]),
        ] {
            assert!(ProofCodec::parse_cli(&invalid, 1).is_err());
        }
        assert!(negative_codec_policy(ProofCodec::Legacy, true).is_ok());
        assert!(negative_codec_policy(ProofCodec::Compact, false).is_ok());
        assert!(
            negative_codec_policy(ProofCodec::Compact, true)
                .unwrap_err()
                .contains("legacy negative-evidence harness")
        );
    }

    #[test]
    #[cfg(feature = "tiny-transformer-negative-tests")]
    fn compact_negative_evidence_is_rejected_before_any_stream_receipt() {
        let (expected, _) = fixture();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "tiny792-codec-negative-{}-{unique}.jsonl",
            std::process::id()
        ));
        let mut harness = negative::Harness::new(&path).unwrap();
        let mut receipts = Vec::new();
        let result = verify_stream_impl(
            &expected,
            &mut Cursor::new([]),
            |value| {
                receipts.push(value);
                Ok(())
            },
            ProofOptions::new(ProofCodec::Compact, MaskProfile::SeparateV1),
            Some(&mut harness),
        );
        drop(harness);
        std::fs::remove_file(path).unwrap();
        assert!(
            result
                .unwrap_err()
                .contains("legacy negative-evidence harness")
        );
        assert!(receipts.is_empty());
    }
    fn fixture_with_options(
        options: ProofOptions,
    ) -> (tiny::Statement, layout::Layout, package::Plan, Vec<u8>) {
        let expected =
            tiny::statement_with_roots([0x79; 32], &(0..35).map(root).collect::<Vec<_>>()).unwrap();
        let layout = layout::plan(&model::recipe().unwrap()).unwrap();
        let plan = package::Plan::from_layout_with_options(&layout, options).unwrap();
        let header = package::Header::new(
            &expected,
            &plan,
            (35..35 + plan.helpers.len()).map(root).collect(),
        )
        .unwrap();
        let encoded = header.to_bytes();
        let mut prefix = options.fresh_magic().to_vec();
        prefix.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
        prefix.extend_from_slice(&encoded);
        (expected, layout, plan, prefix)
    }
    fn reject_with_options(
        expected: &tiny::Statement,
        data: &[u8],
        options: ProofOptions,
        reason: &str,
        header: bool,
    ) {
        let mut receipts = Vec::new();
        let error = verify_stream_with_options(
            expected,
            &mut Cursor::new(data),
            |value| {
                receipts.push(value);
                Ok(())
            },
            options,
        )
        .unwrap_err();
        assert!(error.contains(reason), "{options:?}: {error}");
        assert_eq!(receipts.len(), usize::from(header));
        for receipt in receipts {
            assert_eq!(receipt["whole_stream_verified"], false);
            assert!(receipt.get("verified_event").is_none());
            assert_eq!(receipt["proof_codec"], options.codec.label());
            assert_eq!(receipt["mask_profile"], options.mask_profile_label());
        }
    }
    #[test]
    fn selected_fresh_profile_binds_headers_magics_decoders_and_incomplete_prefixes() {
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            for profile in [MaskProfile::SeparateV1, MaskProfile::PackedV1] {
                let options = ProofOptions::new(codec, profile);
                let (expected, _, _, prefix) = fixture_with_options(options);
                reject_with_options(&expected, &prefix, options, "truncated stream", true);
                let other_profile = if profile == MaskProfile::PackedV1 {
                    MaskProfile::SeparateV1
                } else {
                    MaskProfile::PackedV1
                };
                let mut bad_magic = prefix.clone();
                bad_magic[..8]
                    .copy_from_slice(ProofOptions::new(codec, other_profile).fresh_magic());
                reject_with_options(&expected, &bad_magic, options, "stream magic", false);
                let (_, _, _, mut bad_plan) =
                    fixture_with_options(ProofOptions::new(codec, other_profile));
                bad_plan[..8].copy_from_slice(options.fresh_magic());
                reject_with_options(&expected, &bad_plan, options, "header:", false);
                // An explicit packed stream cannot authorize a separate argument (or vice versa).
                let wrong_outer = match (codec, other_profile) {
                    (ProofCodec::Legacy, MaskProfile::SeparateV1) => b"PTRNGK01",
                    (ProofCodec::Compact, MaskProfile::SeparateV1) => b"PTRNGK04",
                    (ProofCodec::Legacy, MaskProfile::PackedV1) => b"PTRNGP01",
                    (ProofCodec::Compact, MaskProfile::PackedV1) => b"PTRNGP04",
                };
                let mut bad = prefix.clone();
                bad.push(0);
                bad.extend_from_slice(&0u64.to_le_bytes());
                bad.extend_from_slice(&8u64.to_le_bytes());
                bad.extend_from_slice(wrong_outer);
                reject_with_options(&expected, &bad, options, "input decode: BadFraming", true);
            }
        }
    }
    #[test]
    fn packed_fresh_frames_keep_plan_limits_and_legacy_probe_refusal() {
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let options = ProofOptions::new(codec, MaskProfile::PackedV1);
            assert!(negative_options_policy(options, true).is_err());
            assert!(negative_options_policy(options, false).is_ok());
            let (expected, layout, plan, prefix) = fixture_with_options(options);
            let header_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap()) as usize;
            let header =
                package::Header::from_bytes(&prefix[16..16 + header_len], &expected, &plan)
                    .unwrap();
            let cap =
                package::frame_limits::event_limit(&layout, &plan, &header, plan.events[0], codec)
                    .unwrap();
            assert!(cap < argument::MAX_PROOF_BYTES);
            for (size, reason) in [(cap + 1, "payload length"), (cap, "truncated stream")] {
                let mut data = prefix.clone();
                data.push(0);
                data.extend_from_slice(&0u64.to_le_bytes());
                data.extend_from_slice(&(size as u64).to_le_bytes());
                reject_with_options(&expected, &data, options, reason, true);
            }
        }
    }
}
