//! Finding 1 regression: a genuinely proved weaker relation is still not AdamW.
//! The low-level composer in this cfg(test) module is deliberately unavailable
//! through the sealed production producer. No private witness/recipe is saved.
use crate::adamw_committed_recipe::{CommittedRecipe, development_learning_rate_policy_for_test};
use crate::adamw_native_private_pcs::{self as prover_pcs, FreshCommitment};
use crate::adamw_ssa_gkr as prover_kernels;
use crate::goldilocks::Goldilocks as B;
use crate::transcript::Transcript;
use ark_ff::{Field, PrimeField, Zero};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    native_optimizer::{NativeOptimizerCircuit, UpdatedProxyKind},
    private_recipe::{LogicalTensorChunk, Recipe},
};
use zkml_reduction::adamw_ssa_gkr as kernels;
use zkml_reduction::adamw_ssa_handoff::{self as shared, ApprovedAdamw};
use zkml_reduction::adamw_ssa_layout::{self as layout, Layout};
use zkml_reduction::adamw_wire_logup as wiring;

struct WeakFixture {
    compiled: NativeOptimizerCircuit,
    policy: ApprovedAdamw,
    layout: Layout,
}
fn weak_fixture() -> WeakFixture {
    let recipe = Recipe {
        beta1: 0x3f000000,
        beta2: 0x3f000000,
        epsilon: 0x3a800000,
        weight_decay: 0,
        learning_rates: [0x3a800000; 2],
    };
    let secret = CommittedRecipe::fresh(
        recipe,
        [2; 32],
        [3; 32],
        development_learning_rate_policy_for_test(),
    )
    .unwrap();
    let prepared = secret
        .prepare(
            "matrix-fp8",
            &AdamwInput {
                weights: vec![0x3fa00000],
                gradients: [vec![0x3e000000], vec![0x3e800000]],
            },
            &[
                vec![B::from(8u64).inverse().unwrap().into_bigint().0[0]],
                vec![B::from(4u64).inverse().unwrap().into_bigint().0[0]],
            ],
            LogicalTensorChunk::full(1),
            UpdatedProxyKind::RepoFp8,
        )
        .unwrap();
    let policy = prepared.policy().clone();
    let mut compiled = prepared.compiled_for_test().clone();
    compiled.compiled.circuit.check().unwrap();
    let canonical = policy.rebuild().unwrap();
    assert_eq!(compiled.compiled.circuit.program, canonical.program);
    // Claim raw masters 2 and 3 despite the actual positive-gradient AdamW
    // updates starting from 1.25. Keep their raw bit decompositions consistent;
    // all other derived numerical witnesses remain those of the honest run.
    for (output, group, raw) in [(0usize, 7usize, 0x40000000u32), (3, 8, 0x40400000)] {
        let word = compiled.compiled.circuit.outputs[output].clone();
        assert_eq!(word.raw, compiled.groups[group].wires[0]);
        compiled.compiled.circuit.witness[word.raw] = B::from(raw as u64);
        for (bit, wire) in word.bits.iter().enumerate() {
            compiled.compiled.circuit.witness[*wire] = B::from(((raw >> bit) & 1) as u64);
        }
    }
    assert!(
        compiled.compiled.circuit.check().is_err(),
        "canonical AdamW accepted forged raw masters"
    );
    // This is the malicious statement: only the canonical zero-wire relation
    // and byte membership remain. Wire count, byte queries and all 15 port
    // maps are retained, so the attack is not merely a swapped role/layout.
    compiled.compiled.circuit.program.linear.truncate(1);
    compiled.compiled.circuit.program.mul.clear();
    compiled.compiled.circuit.check().unwrap();
    assert_eq!(
        compiled.compiled.circuit.program.wires,
        canonical.program.wires
    );
    assert_eq!(
        compiled.compiled.circuit.program.byte_queries,
        canonical.program.byte_queries
    );
    assert_ne!(
        compiled.compiled.circuit.program.digest(),
        canonical.program.digest()
    );
    let groups: Vec<_> = compiled
        .groups
        .iter()
        .map(|g| (g.role.to_string(), g.wires.clone()))
        .collect();
    let l = layout::plan(compiled.compiled.circuit.program.wires, &groups).unwrap();
    assert_eq!(l, canonical.layout);
    WeakFixture {
        compiled,
        policy,
        layout: l,
    }
}

#[test]
fn canonical_policy_rejects_satisfiable_weakened_adamw_template() {
    let f = weak_fixture();
    let program = &f.compiled.compiled.circuit.program;
    let make_root = |variables, id| Root {
        variables,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding([id; 32], true),
    };
    let st = kernels::Statement {
        shape_sha256: program.digest(),
        context: f.policy.context().unwrap(),
        witness: make_root(
            program.wires.next_power_of_two().trailing_zeros() as usize,
            11,
        ),
        operands: make_root(pcs::MIN_VARIABLES, 12),
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    };
    kernels::validate(program, &st).unwrap();
    assert!(f.policy.preflight_statement(&st).is_err());
    // Fake roots here test cheap authority rejection only. The ignored test
    // below separately produces real commitments and all constituent proofs.
}

#[test]
#[ignore = "genuine weaker-relation proof; sole proof job, max4threads; optional FINDING1_WEAK_PACKET_OUT"]
fn valid_weakened_packet_is_rejected_by_approved_adamw() {
    let f = weak_fixture();
    let program = &f.compiled.compiled.circuit.program;
    let values = &f.compiled.compiled.circuit.witness;
    let context = f.policy.context().unwrap();
    let boundaries: Vec<_> = f
        .compiled
        .groups
        .iter()
        .map(|g| {
            let v: Vec<_> = g.wires.iter().map(|&i| values[i]).collect();
            FreshCommitment::commit(&v).unwrap()
        })
        .collect();
    let targets: Vec<_> = boundaries
        .iter()
        .map(FreshCommitment::public_root)
        .collect();
    let port_values = layout::values(&f.layout, values).unwrap();
    let ports = FreshCommitment::commit(&port_values).unwrap();
    let started = std::time::Instant::now();
    let (st, arithmetic, live) = prover_kernels::prove(program, values, &context).unwrap();
    let port_root = ports.public_root();
    let wst = shared::wire_statement(program, &st, &port_root, &f.layout).unwrap();
    let operands = kernels::operand_values(program, values).unwrap();
    let wire_reads =
        crate::adamw_wire_logup::prove(&wst, values, &operands, &live.witness, &live.operands)
            .unwrap();
    let pst = shared::port_statement(program, &st, &port_root, &f.layout).unwrap();
    let port_reads =
        crate::adamw_wire_logup::prove(&pst, values, &port_values, &live.witness, &ports).unwrap();
    let mut t = Transcript::new(b"ADAMW-SSA-BOUNDARY-HANDOFF-v1");
    let (z, k) = layout::bind_and_challenges(
        &f.layout,
        &port_root,
        &targets,
        st.shape_sha256,
        &context,
        &mut t,
    )
    .unwrap();
    let (roots, forms) = layout::joint_forms(&f.layout, &port_root, &targets, &z, k).unwrap();
    let mut available = vec![&ports];
    available.extend(boundaries.iter());
    let states: Vec<_> = roots
        .iter()
        .map(|root| {
            available
                .iter()
                .copied()
                .find(|s| kernels::same_root(root, &s.public_root()))
                .unwrap()
        })
        .collect();
    let (claim, join) =
        prover_pcs::prove(&states, &forms, b"ssa-optimizer-boundary-equality", &mut t).unwrap();
    assert!(claim.is_zero());
    let bst = shared::byte_statement(program, &st, &port_root, &f.layout, &targets).unwrap();
    let mut byte_values: Vec<_> = program.byte_queries.iter().map(|&i| values[i]).collect();
    byte_values.resize(bst.queries, B::zero());
    let bytes = crate::adamw_logup_gkr::prove(&bst, &byte_values, &boundaries[14]).unwrap();
    let packet = shared::Proof {
        statement: st,
        arithmetic,
        ports: port_root,
        wire_reads,
        port_reads,
        join,
        bytes,
    };
    let proving_seconds = started.elapsed().as_secs_f64();
    let verified = std::time::Instant::now();
    // Every constituent is independently accepted under the weaker program.
    // No production arbitrary-program AdamW verifier is exposed for this test.
    zkml_reduction::adamw::adamw_ssa_root_policy::validate(&packet, &targets).unwrap();
    kernels::verify(program, &packet.statement, &packet.arithmetic).unwrap();
    wiring::verify(&wst, &packet.wire_reads).unwrap();
    wiring::verify(&pst, &packet.port_reads).unwrap();
    shared::verify_join(&f.layout, &targets, &packet).unwrap();
    zkml_reduction::adamw_logup_gkr::verify(&bst, &packet.bytes).unwrap();
    let weak_relation_verification_seconds = verified.elapsed().as_secs_f64();
    assert!(matches!(
        shared::verify_adamw(&f.policy, &targets, &packet),
        Err(shared::Error::Program)
    ));
    let report = serde_json::json!({
        "schema":"finding1-genuine-weaker-ssa-regression-v1",
        "genuinely_proved_weaker_relation":true,"approved_adamw_accepted":false,
        "canonical_authority_rejection":"program digest/topology mismatch",
        "arithmetic_verified":true,"indexed_operand_reads_verified":true,
        "indexed_boundary_reads_verified":true,"boundary_join_verified":true,
        "byte_membership_verified":true,"physical_root_policy_verified":true,
        "forged_raw_w1_bits":"40000000","forged_raw_w2_bits":"40400000",
        "linear_gates":program.linear.len(),"multiplication_gates":program.mul.len(),
        "wires":program.wires,"byte_queries":program.byte_queries.len(),
        "proving_seconds":proving_seconds,"weaker_relation_verification_seconds":weak_relation_verification_seconds,
        "training_provenance_verified":false,"stock_gpu_equivalence_verified":false,
        "privacy_status":"conditional native composition; this packet intentionally does not prove AdamW"
    });
    if let Some(path) = std::env::var_os("FINDING1_WEAK_PACKET_OUT") {
        let proof = crate::adamw_ssa_handoff::NativeOptimizerProof {
            policy: f.policy.clone(),
            packet,
            layout: f.layout.clone(),
            targets,
        };
        super::adamw_ssa_component_tests::save_fixture(
            std::path::Path::new(&path),
            "matrix-fp8",
            &proof,
            &report,
        );
    }
    println!("finding1_genuine_weaker_packet {report}");
}
