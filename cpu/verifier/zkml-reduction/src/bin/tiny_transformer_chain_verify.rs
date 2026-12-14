//! Independent streaming verification of both tiny792 CPU steps and their full
//! carried checkpoint. Expected roots/context come from a separate public file.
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
    tiny_transformer_model_graph as model,
    tiny_transformer_package::{self as package, carried},
    tiny_transformer_word_join as join,
};
const MAGIC: &[u8; 8] = b"T792CS01";
fn bytes(r: &mut impl Read, n: usize) -> Result<Vec<u8>, String> {
    let mut result = Vec::new();
    let mut chunk = [0u8; 65536];
    while result.len() < n {
        let want = (n - result.len()).min(chunk.len());
        let got = r.read(&mut chunk[..want]).map_err(|e| e.to_string())?;
        if got == 0 {
            return Err("truncated chain".into());
        }
        result.try_reserve(got).map_err(|_| "chain allocation")?;
        result.extend_from_slice(&chunk[..got]);
    }
    Ok(result)
}
fn integer(r: &mut impl Read) -> Result<usize, String> {
    usize::try_from(u64::from_le_bytes(bytes(r, 8)?.try_into().unwrap()))
        .map_err(|_| "length overflow".into())
}
fn label(e: package::Event) -> (u8, usize) {
    match e {
        package::Event::Input(i) => (0, i),
        package::Event::WordJoin(i) => (1, i),
        package::Event::Arithmetic(i) => (2, i),
    }
}
fn frame(
    r: &mut impl Read,
    step: usize,
    tag: u8,
    index: usize,
    limit: usize,
) -> Result<Vec<u8>, String> {
    if bytes(r, 1)?[0] as usize != step || bytes(r, 1)?[0] != tag || integer(r)? != index {
        return Err("chain frame order".into());
    }
    let n = integer(r)?;
    if n > limit {
        return Err("chain frame size".into());
    }
    bytes(r, n)
}
// Keep the EOF gate and completion operation together: partial receipts must
// never become a whole-chain success before both checks have succeeded.
fn finish_after_eof(
    r: &mut impl Read,
    finish: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let mut extra = [0u8; 1];
    if r.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing chain bytes".into());
    }
    finish()
}
fn decode_handoff_with_codec(
    headers: &[package::Header; 2],
    payload: &[u8],
    codec: ProofCodec,
) -> Result<join::Proof, String> {
    let plan = carried::carry_plan().map_err(|e| format!("carry plan: {e:?}"))?;
    let st = carried::carry_statement(headers).map_err(|e| format!("carry statement: {e:?}"))?;
    codec
        .decode_join(&plan, &st, payload)
        .map_err(|e| format!("carry decode: {e:?}"))
}
fn emit(v: serde_json::Value) -> Result<(), String> {
    println!("{v}");
    io::stdout().flush().map_err(|e| e.to_string())
}
fn verify(
    expected: &carried::Statement,
    r: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
) -> Result<(), String> {
    verify_with_codec(expected, r, emit, ProofCodec::Legacy)
}
fn verify_with_options(
    expected: &carried::Statement,
    r: &mut impl Read,
    mut emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    options: ProofOptions,
) -> Result<(), String> {
    let mut emit = |receipt| emit(options.receipt(receipt));
    expected
        .validate()
        .map_err(|e| format!("expected: {e:?}"))?;
    let recipes = [
        model::recipe_for(tiny::ExecutionStep::Fresh).map_err(|e| format!("fresh model: {e:?}"))?,
        model::recipe_for(tiny::ExecutionStep::CarriedSecond)
            .map_err(|e| format!("carried model: {e:?}"))?,
    ];
    let layouts = [
        layout::plan_with_planner(&recipes[0], options.packet_planner, options.fp32_lowering).map_err(|e| format!("fresh layout: {e:?}"))?,
        layout::plan_with_planner(&recipes[1], options.packet_planner, options.fp32_lowering).map_err(|e| format!("carried layout: {e:?}"))?,
    ];
    let plans = [
        package::Plan::from_layout_with_options(&layouts[0], options)
            .map_err(|e| format!("fresh plan: {e:?}"))?,
        package::Plan::from_layout_with_options(&layouts[1], options)
            .map_err(|e| format!("carried plan: {e:?}"))?,
    ];
    if bytes(r, 8)? != options.chain_magic() {
        return Err("chain magic".into());
    }
    let mut hs = Vec::new();
    for i in 0..2 {
        let n = integer(r)?;
        if n > 1 << 20 {
            return Err("chain header size".into());
        }
        hs.push(
            package::Header::from_bytes(&bytes(r, n)?, &expected.steps[i], &plans[i])
                .map_err(|e| format!("header {i}: {e:?}"))?,
        );
    }
    let headers: [package::Header; 2] = hs.try_into().map_err(|_| "header count")?;
    let mut coordinator = carried::Coordinator::new(expected, &headers, &plans)
        .map_err(|e| format!("chain: {e:?}"))?;
    emit(
        serde_json::json!({"headers_accepted":true,"events":plans.iter().map(|p|p.events.len()).sum::<usize>()+1,"whole_chain_verified":false}),
    )?;
    for step in 0..2 {
        for &event in &plans[step].events {
            let (tag, index) = label(event);
            let limit = package::frame_limits::event_limit(
                &layouts[step],
                &plans[step],
                &headers[step],
                event,
                options.codec,
            )
            .map_err(|e| format!("frame plan: {e:?}"))?;
            let payload = frame(r, step, tag, index, limit)?;
            let size = payload.len();
            let hash = Sha256::digest(&payload)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            let started = Instant::now();
            match event {
                package::Event::Input(i) => {
                    let p = options
                        .decode_argument(&payload)
                        .map_err(|e| format!("input decode: {e:?}"))?;
                    drop(payload);
                    coordinator
                        .verify_input_packet(step, i, &p)
                        .map_err(|e| format!("step{step} input{i}: {e:?}"))?;
                }
                package::Event::Arithmetic(i) => {
                    let p = options
                        .decode_argument(&payload)
                        .map_err(|e| format!("arithmetic decode: {e:?}"))?;
                    drop(payload);
                    coordinator
                        .verify_arithmetic_packet(step, &layouts[step], i, &p)
                        .map_err(|e| format!("step{step} arithmetic{i}: {e:?}"))?;
                }
                package::Event::WordJoin(i) => {
                    let spec = &plans[step].joins[i];
                    let st = join::Statement::new(
                        &spec.plan,
                        spec.roots
                            .iter()
                            .map(|&r| headers[step].root(r))
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|e| format!("join roots: {e:?}"))?,
                        package::event_context(&headers[step], &plans[step], event)
                            .map_err(|e| format!("join context: {e:?}"))?,
                    )
                    .map_err(|e| format!("join statement: {e:?}"))?;
                    let p = options
                        .decode_join(&spec.plan, &st, &payload)
                        .map_err(|e| format!("join decode: {e:?}"))?;
                    drop(payload);
                    coordinator
                        .verify_join_packet(step, i, &p)
                        .map_err(|e| format!("step{step} join{i}: {e:?}"))?;
                }
            }
            emit(
                serde_json::json!({"step":step,"tag":tag,"index":index,"proof_bytes":size,"proof_sha256":hash,"verification_seconds":started.elapsed().as_secs_f64(),"whole_chain_verified":false}),
            )?;
        }
    }
    let carry_plan = carried::carry_plan().map_err(|e| format!("carry plan: {e:?}"))?;
    let carry_statement =
        carried::carry_statement(&headers).map_err(|e| format!("carry statement: {e:?}"))?;
    let carry_limit =
        package::frame_limits::join_limit_with_options(&carry_plan, &carry_statement, options)
            .map_err(|e| format!("carry frame limit: {e:?}"))?;
    let payload = frame(r, 2, 3, 0, carry_limit)?;
    let size = payload.len();
    let hash = Sha256::digest(&payload)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let started = Instant::now();
    let p = options
        .decode_join(&carry_plan, &carry_statement, &payload)
        .map_err(|e| format!("handoff decode: {e:?}"))?;
    drop(payload);
    coordinator
        .verify_handoff_packet(&p)
        .map_err(|e| format!("handoff: {e:?}"))?;
    drop(p);
    emit(
        serde_json::json!({"step":2,"tag":3,"index":0,"proof_bytes":size,"proof_sha256":hash,"verification_seconds":started.elapsed().as_secs_f64(),"whole_chain_verified":false}),
    )?;
    finish_after_eof(r, || {
        let inventory = coordinator
            .finish_inventory()
            .map_err(|e| format!("incomplete chain inventory: {e:?}"))?;
        emit(
            serde_json::json!({"whole_chain_verified":true,"expected_chain_sha256":Sha256::digest(expected.to_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>(),"header_sha256":headers.iter().map(|h|h.digest().iter().map(|b|format!("{b:02x}")).collect::<String>()).collect::<Vec<_>>(),"training_steps":2,"handoff_pairs":inventory.handoff_pairs,"handoff_roots":inventory.handoff_roots,"verified_events":inventory.steps.iter().map(|s|s.verified_events).sum::<usize>()+1,"native_openings":inventory.steps.iter().map(|s|s.native_openings).sum::<usize>(),"masking_trees":inventory.steps.iter().map(|s|s.masking_trees).sum::<usize>(),"scope":"two pinned tiny CPU steps under stated native PCS/masking/ROM assumptions; zero knowledge and aggregate 100-bit claims are not established"}),
        )
    })
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (args, options) = ProofOptions::parse_cli(&args, 1).map_err(|error| format!(
        "usage: tiny_transformer_chain_verify EXPECTED_CHAIN [--codec legacy|compact] [--mask-profile separate|packed] < STREAM: {error}"
    ))?;
    if options != ProofOptions::default()
        && std::env::var_os("TINY_TRANSFORMER_NEGATIVE_EVIDENCE_FILE").is_some()
    {
        return Err(
            "selected proof options are unsupported by the legacy negative-evidence harness".into(),
        );
    }
    let mut file = File::open(Path::new(&args[0]))
        .map_err(|e| e.to_string())?
        .take(carried::MAX_STATEMENT_BYTES as u64 + 1);
    let mut data = Vec::new();
    file.read_to_end(&mut data).map_err(|e| e.to_string())?;
    let expected =
        carried::Statement::from_bytes(&data).map_err(|e| format!("expected chain: {e:?}"))?;
    verify_with_options(
        &expected,
        &mut BufReader::new(io::stdin().lock()),
        emit,
        options,
    )
}
/// Legacy-compatible entry to the exact, unreduced production chain reader.
#[cfg(test)]
pub(crate) fn verify_for_test(
    expected: &carried::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
) -> Result<(), String> {
    verify(expected, reader, emit)
}
#[cfg(test)]
pub(crate) fn verify_for_test_with_codec(
    expected: &carried::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    codec: ProofCodec,
) -> Result<(), String> {
    verify_with_codec(expected, reader, emit, codec)
}
fn main() {
    if let Err(e) = run() {
        eprintln!("Chain rejected: {e}");
        std::process::exit(1);
    }
}

fn verify_with_codec(
    expected: &carried::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    codec: ProofCodec,
) -> Result<(), String> {
    verify_with_options(
        expected,
        reader,
        emit,
        ProofOptions::new(codec, MaskProfile::SeparateV1),
    )
}
#[cfg(test)]
pub(crate) fn verify_for_test_with_options(
    expected: &carried::Statement,
    reader: &mut impl Read,
    emit: impl FnMut(serde_json::Value) -> Result<(), String>,
    options: ProofOptions,
) -> Result<(), String> {
    verify_with_options(expected, reader, emit, options)
}

#[cfg(test)]
mod stream_guard_tests {
    use super::*;
    use std::{cell::Cell, io::Cursor, sync::OnceLock};
    use zkml_reduction::{adamw_native_private_pcs as pcs, hash_pcs::LigeroCommitment};

    fn encoded_frame(step: u8, tag: u8, index: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![step, tag];
        out.extend_from_slice(&index.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn frame_order_size_and_truncation_guards_are_independent() {
        assert_eq!(
            frame(
                &mut Cursor::new(encoded_frame(1, 2, 3, &[4, 5])),
                1,
                2,
                3,
                2
            ),
            Ok(vec![4, 5])
        );
        for encoded in [
            encoded_frame(0, 2, 3, &[]),
            encoded_frame(1, 1, 3, &[]),
            encoded_frame(1, 2, 4, &[]),
        ] {
            assert_eq!(
                frame(&mut Cursor::new(encoded), 1, 2, 3, 2),
                Err("chain frame order".into())
            );
        }
        assert_eq!(
            frame(
                &mut Cursor::new(encoded_frame(1, 2, 3, &[4, 5, 6])),
                1,
                2,
                3,
                2
            ),
            Err("chain frame size".into())
        );
        let encoded = encoded_frame(1, 2, 3, &[4, 5]);
        for end in [0, 1, 2, 9, 17, 19] {
            assert_eq!(
                frame(&mut Cursor::new(&encoded[..end]), 1, 2, 3, 2),
                Err("truncated chain".into())
            );
        }
        // The length is not used for a single huge allocation. A tiny stream
        // with a huge declaration is rejected on EOF after reading its bytes.
        assert_eq!(
            bytes(&mut Cursor::new([1, 2, 3]), usize::MAX),
            Err("truncated chain".into())
        );
    }

    #[test]
    fn event_labels_pin_the_stream_wire_order() {
        assert_eq!(label(package::Event::Input(3)), (0, 3));
        assert_eq!(label(package::Event::WordJoin(4)), (1, 4));
        assert_eq!(label(package::Event::Arithmetic(5)), (2, 5));
    }

    #[test]
    fn eof_guard_precedes_completion_and_propagates_incomplete_inventory() {
        let completed = Cell::new(false);
        assert_eq!(
            finish_after_eof(&mut Cursor::new([1]), || {
                completed.set(true);
                Ok(())
            }),
            Err("trailing chain bytes".into())
        );
        assert!(!completed.get());
        struct ReadError;
        impl Read for ReadError {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::other("read failure"))
            }
        }
        assert_eq!(
            finish_after_eof(&mut ReadError, || {
                completed.set(true);
                Ok(())
            }),
            Err("read failure".into())
        );
        assert!(!completed.get());
        assert_eq!(
            finish_after_eof(&mut Cursor::new([]), || {
                Err("incomplete chain inventory".into())
            }),
            Err("incomplete chain inventory".into())
        );
        assert_eq!(
            finish_after_eof(&mut Cursor::new([]), || {
                completed.set(true);
                Ok(())
            }),
            Ok(())
        );
        assert!(completed.get());
    }

    struct Fixture {
        expected: carried::Statement,
        plans: [package::Plan; 2],
        layouts: [layout::Layout; 2],
        headers: [package::Header; 2],
        prefix: Vec<u8>,
    }
    fn root(id: usize) -> pcs::Root {
        let mut digest = [0xac; 32];
        digest[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
        pcs::Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest, true),
        }
    }
    fn fixture() -> &'static Fixture {
        static FIXTURE: OnceLock<Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            // Public plans and headers only. These roots have no prover data,
            // and none of these tests can accept a training proof.
            let kinds = [
                tiny::ExecutionStep::Fresh,
                tiny::ExecutionStep::CarriedSecond,
            ];
            let layouts =
                kinds.map(|step| layout::plan(&model::recipe_for(step).unwrap()).unwrap());
            let plans = layouts
                .each_ref()
                .map(|l| package::Plan::from_layout(l).unwrap());
            let steps = std::array::from_fn(|step| {
                tiny::statement_for_step_with_roots(
                    kinds[step],
                    [0x79; 32],
                    &(0..tiny::role_specs().len())
                        .map(|index| root(step * 100_000 + index))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            });
            let headers = std::array::from_fn(|step| {
                package::Header::new(
                    &steps[step],
                    &plans[step],
                    (0..plans[step].helpers.len())
                        .map(|index| root(step * 100_000 + 10_000 + index))
                        .collect(),
                )
                .unwrap()
            });
            let expected = carried::Statement { steps };
            expected.validate().unwrap();
            let mut prefix = MAGIC.to_vec();
            for header in &headers {
                let encoded = header.to_bytes();
                prefix.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
                prefix.extend_from_slice(&encoded);
            }
            Fixture {
                expected,
                plans,
                layouts,
                headers,
                prefix,
            }
        })
    }
    fn assert_no_success(expected: &carried::Statement, data: &[u8], error_prefix: &str) {
        let mut receipts = Vec::new();
        let result = verify(expected, &mut Cursor::new(data), |receipt| {
            receipts.push(receipt);
            Ok(())
        });
        assert!(result.unwrap_err().starts_with(error_prefix));
        assert!(receipts.iter().all(|r| r["whole_chain_verified"] == false));
    }

    #[test]
    fn headers_unproved_payloads_and_eof_never_emit_chain_success() {
        let f = fixture();
        assert_no_success(&f.expected, &f.prefix, "truncated chain");
        let (tag, index) = label(f.plans[0].events[0]);
        let mut unproved = f.prefix.clone();
        unproved.extend_from_slice(&encoded_frame(0, tag, index as u64, &[]));
        assert_no_success(&f.expected, &unproved, "input decode:");
        let mut wrong_run = f.expected.clone();
        for step in &mut wrong_run.steps {
            step.run[0] ^= 1;
        }
        assert_no_success(&wrong_run, &f.prefix, "header 0:");
    }

    #[test]
    fn eof_alone_cannot_finish_the_actual_empty_chain_inventory() {
        let f = fixture();
        let coordinator = carried::Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
        assert!(
            finish_after_eof(&mut Cursor::new([]), || {
                coordinator
                    .finish_inventory()
                    .map(|_| ())
                    .map_err(|e| format!("{e:?}"))
            })
            .is_err()
        );
    }
    fn prefix_for_codec(prefix: &[u8], codec: ProofCodec) -> Vec<u8> {
        let mut result = prefix.to_vec();
        result[..8].copy_from_slice(codec.chain_magic());
        result
    }
    fn reject_with_codec(
        expected: &carried::Statement,
        bytes: &[u8],
        codec: ProofCodec,
        reason: &str,
    ) {
        let mut receipts = Vec::new();
        let error = verify_for_test_with_codec(
            expected,
            &mut Cursor::new(bytes),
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
        assert!(receipts.iter().all(|r| r["whole_chain_verified"] == false));
        assert!(receipts.iter().all(|r| r["proof_codec"] == codec.label()));
        assert!(receipts.iter().all(|r| r.get("step").is_none()));
    }
    fn mixed_argument(codec: ProofCodec, native_mismatch: bool) -> Vec<u8> {
        use zkml_reduction::adamw_ssa_gkr as kernel;
        let statement = kernel::Statement {
            shape_sha256: [3; 32],
            context: b"synthetic mixed chain-codec context".to_vec(),
            witness: root(900000),
            operands: root(900001),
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
    fn configured_chain_modes_reject_wrong_magic_mixed_packets_and_incomplete_prefixes() {
        let f = fixture();
        let (tag, index) = label(f.plans[0].events[0]);
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let prefix = prefix_for_codec(&f.prefix, codec);
            reject_with_codec(&f.expected, &prefix, codec, "truncated chain");
            let other = if codec == ProofCodec::Legacy {
                ProofCodec::Compact
            } else {
                ProofCodec::Legacy
            };
            reject_with_codec(
                &f.expected,
                &prefix_for_codec(&prefix, other),
                codec,
                "chain magic",
            );
            let wrong_outer = match other {
                ProofCodec::Legacy => b"PTRNGK01",
                ProofCodec::Compact => b"PTRNGK04",
            };
            let mut bytes = prefix.clone();
            bytes.extend_from_slice(&encoded_frame(0, tag, index as u64, wrong_outer));
            reject_with_codec(&f.expected, &bytes, codec, "input decode: BadFraming");
            for native in [false, true] {
                let mut bytes = prefix.clone();
                bytes.extend_from_slice(&encoded_frame(
                    0,
                    tag,
                    index as u64,
                    &mixed_argument(codec, native),
                ));
                reject_with_codec(&f.expected, &bytes, codec, "input decode: BadFraming");
            }
        }
    }

    #[test]
    fn compact_chain_preserves_header_payload_caps_order_and_truncation() {
        let f = fixture();
        let codec = ProofCodec::Compact;
        let prefix = prefix_for_codec(&f.prefix, codec);
        let mut large = codec.chain_magic().to_vec();
        large.extend_from_slice(&((1u64 << 20) + 1).to_le_bytes());
        reject_with_codec(&f.expected, &large, codec, "chain header size");
        let mut wrong_order = prefix.clone();
        wrong_order.push(1); // first event must be step0
        reject_with_codec(&f.expected, &wrong_order, codec, "chain frame order");
        let limit = package::frame_limits::event_limit(
            &f.layouts[0],
            &f.plans[0],
            &f.headers[0],
            package::Event::Input(0),
            codec,
        )
        .unwrap();
        assert!(limit < argument::MAX_PROOF_BYTES);
        for (length, error) in [(limit + 1, "chain frame size"), (limit, "truncated chain")] {
            let mut bytes = prefix.clone();
            bytes.extend_from_slice(&[0, 0]);
            bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.extend_from_slice(&(length as u64).to_le_bytes());
            reject_with_codec(&f.expected, &bytes, codec, error);
        }
    }

    #[test]
    fn every_public_event_has_its_own_bounded_frame_budget() {
        let f = fixture();
        for step in 0..2 {
            for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
                let mut input = Vec::new();
                let mut arithmetic = Vec::new();
                let mut joins = Vec::new();
                for &event in &f.plans[step].events {
                    let cap = package::frame_limits::event_limit(
                        &f.layouts[step],
                        &f.plans[step],
                        &f.headers[step],
                        event,
                        codec,
                    )
                    .unwrap();
                    assert!(cap > 0);
                    match event {
                        package::Event::Input(_) => {
                            assert!(cap < argument::MAX_PROOF_BYTES);
                            input.push(cap);
                        }
                        package::Event::Arithmetic(_) => {
                            assert!(cap < argument::MAX_PROOF_BYTES);
                            arithmetic.push(cap);
                        }
                        package::Event::WordJoin(_) => {
                            assert!(cap <= join::MAX_PROOF_BYTES);
                            joins.push(cap);
                        }
                    }
                }
                println!(
                    "step={step} codec={} input_max={} arithmetic_max={} join_max={}",
                    codec.label(),
                    input.iter().max().unwrap(),
                    arithmetic.iter().max().unwrap(),
                    joins.iter().max().unwrap()
                );
            }
        }
        assert!(
            package::frame_limits::event_limit(
                &f.layouts[0],
                &f.plans[0],
                &f.headers[0],
                package::Event::Arithmetic(usize::MAX),
                ProofCodec::Legacy
            )
            .is_err()
        );
        assert!(
            package::frame_limits::event_limit(
                &f.layouts[1],
                &f.plans[0],
                &f.headers[0],
                package::Event::Input(0),
                ProofCodec::Legacy
            )
            .is_err()
        );
    }

    #[test]
    fn handoff_decoder_uses_configured_mode_without_fallback_or_advancing_chain() {
        let f = fixture();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let (matching_outer, other_outer, other_native) = match codec {
                ProofCodec::Legacy => (b"TTWJPR01", b"TTWJPR04", b"OP3NPJ04"),
                ProofCodec::Compact => (b"TTWJPR04", b"TTWJPR01", b"OP3NPJ03"),
            };
            // Legacy WordJoin first enforces its exact expanded byte length;
            // these deliberately short decoder-routing fixtures stop there.
            // Compact reaches the configured magic check before shape parsing.
            let expected_error = match codec {
                ProofCodec::Legacy => "carry decode: BadLength",
                ProofCodec::Compact => "carry decode: BadFraming",
            };
            assert_eq!(
                decode_handoff_with_codec(&f.headers, other_outer, codec)
                    .err()
                    .unwrap(),
                expected_error
            );
            let mut native = other_native.to_vec();
            native.extend_from_slice(&0u64.to_le_bytes());
            let mut mixed = matching_outer.to_vec();
            mixed.extend_from_slice(&(native.len() as u64).to_le_bytes());
            mixed.extend_from_slice(&native);
            assert_eq!(
                decode_handoff_with_codec(&f.headers, &mixed, codec)
                    .err()
                    .unwrap(),
                expected_error
            );
            let coordinator = carried::Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
            assert!(coordinator.finish_inventory().is_err());
        }
    }

    #[test]
    fn chain_cli_defaults_legacy_and_rejects_unknown_or_ambiguous_codec_flags() {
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
        for input in [
            args(&["expected", "--codec"]),
            args(&["expected", "--unknown", "compact"]),
            args(&["expected", "--codec", "auto"]),
            args(&["expected", "--codec", "compact", "--codec", "legacy"]),
        ] {
            assert!(ProofCodec::parse_cli(&input, 1).is_err());
        }
    }
    fn fixture_with_options(
        options: ProofOptions,
    ) -> ([package::Plan; 2], [package::Header; 2], Vec<u8>) {
        let f = fixture();
        let plans = f
            .layouts
            .each_ref()
            .map(|l| package::Plan::from_layout_with_options(l, options).unwrap());
        let headers = std::array::from_fn(|step| {
            package::Header::new(
                &f.expected.steps[step],
                &plans[step],
                f.headers[step].helpers.clone(),
            )
            .unwrap()
        });
        let mut prefix = options.chain_magic().to_vec();
        for header in &headers {
            let encoded = header.to_bytes();
            prefix.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
            prefix.extend_from_slice(&encoded);
        }
        (plans, headers, prefix)
    }
    fn reject_with_options(data: &[u8], options: ProofOptions, reason: &str, header: bool) {
        let mut receipts = Vec::new();
        let error = verify_with_options(
            &fixture().expected,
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
            assert_eq!(receipt["whole_chain_verified"], false);
            assert!(receipt.get("step").is_none());
            assert_eq!(receipt["proof_codec"], options.codec.label());
            assert_eq!(receipt["mask_profile"], options.mask_profile_label());
        }
    }
    #[test]
    fn selected_chain_profile_binds_both_headers_magics_and_argument_decoders() {
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            for profile in [MaskProfile::SeparateV1, MaskProfile::PackedV1] {
                let options = ProofOptions::new(codec, profile);
                let (plans, _, prefix) = fixture_with_options(options);
                reject_with_options(&prefix, options, "truncated chain", true);
                let other = if profile == MaskProfile::PackedV1 {
                    MaskProfile::SeparateV1
                } else {
                    MaskProfile::PackedV1
                };
                let other_options = ProofOptions::new(codec, other);
                let mut wrong_magic = prefix.clone();
                wrong_magic[..8].copy_from_slice(other_options.chain_magic());
                reject_with_options(&wrong_magic, options, "chain magic", false);
                let (_, _, mut wrong_plan) = fixture_with_options(other_options);
                wrong_plan[..8].copy_from_slice(options.chain_magic());
                reject_with_options(&wrong_plan, options, "header 0:", false);
                let wrong_outer = match (codec, other) {
                    (ProofCodec::Legacy, MaskProfile::SeparateV1) => b"PTRNGK01",
                    (ProofCodec::Compact, MaskProfile::SeparateV1) => b"PTRNGK04",
                    (ProofCodec::Legacy, MaskProfile::PackedV1) => b"PTRNGP01",
                    (ProofCodec::Compact, MaskProfile::PackedV1) => b"PTRNGP04",
                };
                let (tag, index) = label(plans[0].events[0]);
                let mut wrong_arg = prefix.clone();
                wrong_arg.extend_from_slice(&encoded_frame(0, tag, index as u64, wrong_outer));
                reject_with_options(&wrong_arg, options, "input decode: BadFraming", true);
            }
        }
    }
    #[test]
    fn packed_chain_rejects_a_single_separate_header_and_retains_caps_and_handoff_binding() {
        let f = fixture();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let options = ProofOptions::new(codec, MaskProfile::PackedV1);
            let (plans, headers, prefix) = fixture_with_options(options);
            let mut mixed = options.chain_magic().to_vec();
            for header in [&headers[0], &f.headers[1]] {
                let bytes = header.to_bytes();
                mixed.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                mixed.extend_from_slice(&bytes);
            }
            reject_with_options(&mixed, options, "header 1:", false);
            let cap = package::frame_limits::event_limit(
                &f.layouts[0],
                &plans[0],
                &headers[0],
                plans[0].events[0],
                codec,
            )
            .unwrap();
            assert!(cap < argument::MAX_PROOF_BYTES);
            for (size, reason) in [(cap + 1, "chain frame size"), (cap, "truncated chain")] {
                let mut data = prefix.clone();
                data.extend_from_slice(&[0, 0]);
                data.extend_from_slice(&0u64.to_le_bytes());
                data.extend_from_slice(&(size as u64).to_le_bytes());
                reject_with_options(&data, options, reason, true);
            }
            assert_ne!(
                carried::carry_statement(&headers).unwrap().context,
                carried::carry_statement(&f.headers).unwrap().context
            );
            let coordinator = carried::Coordinator::new(&f.expected, &headers, &plans).unwrap();
            assert!(coordinator.finish_inventory().is_err());
        }
    }
}
