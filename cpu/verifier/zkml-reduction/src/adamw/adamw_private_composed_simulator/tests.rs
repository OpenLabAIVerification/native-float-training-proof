//! Synthetic comparison worlds only. No real private fixture is opened.
use super::*;
use crate::{
    adamw_ssa::{LinearGate, MulGate, Program},
    private_training::{
        argument, deepseek_trace_binding, tiny_transformer_package::codec::ArgumentPacket,
    },
};
use serde_json::json;

fn program() -> Program {
    Program {
        wires: 4,
        linear: vec![
            LinearGate {
                left: 0,
                right: 0,
                out: 1,
                ca: B::zero(),
                cb: B::zero(),
                constant: B::zero(),
            },
            LinearGate {
                left: 2,
                right: 0,
                out: 3,
                ca: B::from(2u64),
                cb: B::zero(),
                constant: B::one(),
            },
        ],
        mul: vec![MulGate {
            left: 0,
            right: 2,
            out: 2,
        }],
        byte_queries: vec![2],
    }
}

/// Honest test setup is outside every simulator API. Only its public root
/// enters the model. The source message and row pads are not returned.
fn honestly_given_source(seed: u64, synthetic_value: u64) -> Root {
    use crate::hash_pcs::{hash_col, hash_pair, rs_encode_to};
    let mut rng = StdRng::seed_from_u64(seed);
    let mut root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([0; 32], true),
    };
    let (rows, columns, encoded, pad) = pcs::geometry(&root).unwrap();
    let code = (0..rows)
        .map(|i| {
            let mut row = vec![B::zero(); columns];
            if i == 0 {
                row[0] = B::from(synthetic_value);
            }
            row.extend((0..pad).map(|_| B::rand(&mut rng)));
            rs_encode_to(&row, encoded)
        })
        .collect::<Vec<_>>();
    let mut nodes = (0..encoded)
        .map(|j| hash_col(&code.iter().map(|r| r[j]).collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    while nodes.len() > 1 {
        nodes = nodes
            .chunks_exact(2)
            .map(|p| hash_pair(&p[0], &p[1]))
            .collect();
    }
    root.commitment.root = nodes[0];
    root
}

#[test]
fn composed_public_only_rounds_replay_production_sha_sumcheck() {
    for n in [1, 2, 9, 16] {
        let mut rng = StdRng::seed_from_u64(0x73696d726f756e64 + n as u64);
        let mut a = Transcript::new(b"PUBLIC-SYNTHETIC-SIMULATOR-ROUND-TEST");
        let claim = E::rand(&mut rng);
        let (proof, result) =
            algebra::rounds(n, 9, kernel::KERNEL_CONTEXT, claim, &mut a, &mut rng).unwrap();
        let mut b = Transcript::new(b"PUBLIC-SYNTHETIC-SIMULATOR-ROUND-TEST");
        let actual = sc::verify(
            claim,
            sc::Parameters {
                variables: n,
                degree: 9,
            },
            kernel::KERNEL_CONTEXT,
            &proof,
            &mut b,
        )
        .unwrap();
        assert_eq!(actual, result);
        assert_eq!(challenge_goldilocks2(&mut a), challenge_goldilocks2(&mut b));
    }
}

/// This is a full generic arithmetic packet, not a full transformer run.
/// It exercises every kernel family used by the private126 factory and its
/// actual Compact+Multiproof framing through the production verification code.
#[test]
fn composed_packet_simulator_runs_all_current_kernels_and_shared_pcs() {
    let started = std::time::Instant::now();
    let program = program();
    for x in [11u64, 29] {
        program
            .check(&[B::one(), B::zero(), B::from(x), B::from(2 * x + 1)])
            .unwrap();
    }
    let source = honestly_given_source(0x5055424c49435352, 11);
    let mut sim = Simulator::new(0x5055424c49435349, pcs::OpeningMode::Multiproof);
    let prior_input = b"PUBLIC-UNRELATED-ORACLE-PREFIX".to_vec();
    let prior_answer = [0x39; 32];
    sim.pcs
        .import_public_history(&[(prior_input.clone(), prior_answer)])
        .unwrap();
    sim.adopt_unopened(&source).unwrap();
    let groups = vec![("synthetic-private-source".into(), vec![2])];
    let context = b"PUBLIC-APPROVED-PRIVATE-PACKET-SIMULATION-v1";
    let options = deepseek_trace_binding::options();
    let proof = packet::simulate(
        &mut sim,
        &program,
        &groups,
        &[source.clone()],
        context,
        options,
    )
    .unwrap();
    assert_eq!(sim.native_calls, 19);
    assert_eq!(proof.native_frontiers.calls.len(), 19);
    packet::verify(
        &mut sim,
        &program,
        &groups,
        &[source.clone()],
        context,
        &proof,
        options,
    )
    .unwrap();
    // Exact production codec, including current native frontier envelope.
    let bytes = options.encode_argument(&proof).unwrap();
    let decoded = options.decode_argument(&bytes).unwrap();
    packet::verify(
        &mut sim,
        &program,
        &groups,
        &[source.clone()],
        context,
        &decoded,
        options,
    )
    .unwrap();
    let mut census =
        crate::private_training::deepseek_trace_binding::coordinator::Census::default();
    census.reserve(program.digest()).unwrap();
    census.allocate(&source, true).unwrap();
    census
        .arithmetic(&program, &groups, &source, &decoded)
        .unwrap();
    assert!(options.decode_argument(&bytes[..bytes.len() - 1]).is_err());
    let mut bad = decoded.clone();
    if let argument::ProfiledProof::CommittedInverse(p) = &mut bad.data {
        p.arithmetic.linear.masked_values[0] += E::one();
    } else {
        panic!("wrong simulation profile");
    }
    assert!(
        packet::verify(
            &mut sim,
            &program,
            &groups,
            &[source.clone()],
            context,
            &bad,
            options
        )
        .is_err()
    );
    // Mathematical ROM objects are deliberately not immutable-Keccak proofs.
    assert!(
        options
            .verify_argument(&program, &groups, &[source.clone()], context, &decoded)
            .is_err()
    );
    let mut bad_frontier = decoded.clone();
    bad_frontier.native_frontiers.calls[0][0].original[0][0] ^= 1;
    assert!(
        packet::verify(
            &mut sim,
            &program,
            &groups,
            &[source.clone()],
            context,
            &bad_frontier,
            options
        )
        .is_err()
    );
    // One global ledger across two later joins/handoff-like calls. Repeated
    // physical roots in one joint each spend a separate original occurrence.
    let mut form = pcs::coefficient_functional(&source, &[E::one()]).unwrap();
    let other = form.clone();
    form.column[0] = -form.column[0];
    for slot in 0..2 {
        let label = format!("PUBLIC-SYNTHETIC-SHARED-JOIN-{slot}");
        let mut t = Transcript::new_from_label(label.as_bytes());
        let before = sim.bundle.calls.len();
        let p = sim
            .open(
                &[source.clone(), source.clone()],
                &[other.clone(), form.clone()],
                E::zero(),
                b"public-zero-join",
                &mut t,
            )
            .unwrap();
        census
            .native(&[source.clone(), source.clone()], &p)
            .unwrap();
        let bundle = pcs::OpeningBundle {
            calls: sim.bundle.calls[before..].to_vec(),
        };
        let mut verify = Transcript::new_from_label(label.as_bytes());
        let mut backend = pcs::VerifierBackend::in_programmable_merkle_model(
            pcs::OpeningMode::Multiproof,
            &bundle,
            &mut sim.pcs.oracle,
        )
        .unwrap();
        backend
            .verify(
                &[source.clone(), source.clone()],
                &[other.clone(), form.clone()],
                E::zero(),
                b"public-zero-join",
                &p,
                &mut verify,
            )
            .unwrap();
        backend.finish().unwrap();
        assert_eq!(
            challenge_goldilocks2(&mut t),
            challenge_goldilocks2(&mut verify)
        );
    }
    assert_eq!(sim.pcs.openings().iter().copied().max(), Some(5));
    assert_eq!(
        census.receipt()["opening_charges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["openings"].as_u64().unwrap())
            .max(),
        Some(5)
    );
    assert_eq!(sim.pcs.public_query(prior_input), prior_answer);
    let count = sim.native_calls;
    let mut t = Transcript::new(b"PUBLIC-SYNTHETIC-SIXTH-OPENING-REFUSAL");
    assert!(
        sim.open(
            &[source.clone()],
            &[other],
            E::zero(),
            b"public-zero-join",
            &mut t
        )
        .is_err()
    );
    assert_eq!(sim.native_calls, count);
    assert!(sim.poisoned);
    println!(
        "{}",
        json!({"schema":"tiny792-private-composed-simulator-targeted-v1", "honest_private_inputs_to_simulator":0,
        "generic_packets_simulated":1,"native_calls":count,"max_physical_root_openings":5,
        "simulated_semantic_roots":sim.pcs.root_count(),"programmed_keccak_inputs":sim.pcs.programmed(),
        "oracle_reads":sim.pcs.oracle_reads(),"production_sha_programming":false,
        "production_arithmetic_and_lookup_verification":true,"compact_multiproof_codec":true,
        "production_global_physical_census":true,"public_oracle_prefix_preserved":true,
        "shared_original_root_zero_joins":2,"immutable_keccak_rejects_simulated_packet":true,
        "altered_terminal_rejected":true,"altered_frontier_rejected":true,"truncated_packet_rejected":true,
        "whole_transformer_run":false,"elapsed_ms":started.elapsed().as_millis()})
    );
}

#[test]
fn composed_simulator_refuses_known_root_preimage_without_rewriting_history() {
    let mut sim = Simulator::new(0x4b4e4f574e505245, pcs::OpeningMode::Paths);
    let input = vec![0x71; 64];
    let answer = [0x72; 32];
    sim.pcs
        .import_public_history(&[(input.clone(), answer)])
        .unwrap();
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(answer, true),
    };
    sim.adopt_unopened(&root).unwrap();
    let form = pcs::coefficient_functional(&root, &[E::one()]).unwrap();
    let mut t = Transcript::new(b"PUBLIC-KNOWN-PREIMAGE-REFUSAL");
    assert!(
        sim.open(&[root], &[form], E::zero(), b"public-context", &mut t)
            .is_err()
    );
    assert_eq!(sim.pcs.public_query(input), answer);
    assert!(sim.poisoned);
}

#[test]
fn native_current_pad_retains_896_dimensions_after_five_openings() {
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([1; 32], true),
    };
    let (rows, _, _, pad) = pcs::geometry(&root).unwrap();
    assert!(rows >= 2);
    assert_eq!(pad, 6 * 896);
    assert_eq!(pad - pcs::MAX_NATIVE_OPENINGS * pcs::QUERIES, 896);
}
