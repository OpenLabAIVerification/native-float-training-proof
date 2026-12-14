//! A bounded mixed Machine+Graph execution, not the126-component training run.
use super::*;
use crate::private_training::{
    arithmetic::Circuit,
    deepseek_trace_binding::{
        Origin,
        coordinator::{self as c, machine::ApprovedMachine},
        planner::{Part, Plan},
    },
    fp32_graph::{Graph, Op},
    tiny_transformer_layout::Shape,
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct RawCopy {
    public_control_evaluations: AtomicUsize,
    nonpublic_evaluations: AtomicUsize,
}
impl ApprovedMachine for RawCopy {
    fn identity(&self) -> Result<Value, String> {
        Ok(json!({"schema":"PUBLIC-SYNTHETIC-u32-copy-v1"}))
    }
    fn plan(&self) -> Result<Plan, String> {
        Ok(Plan {
            graph_sha256: "21".repeat(32),
            policy_sha256: "22".repeat(32),
            inputs: 1,
            nodes: 2,
            outputs: vec![1],
            parts: vec![Part {
                first: 1,
                end: 2,
                sources: vec![0],
                ports: vec![0, 1],
                estimated: Shape {
                    wires: 256,
                    linear: 256,
                    mul: 128,
                    bytes: 0,
                },
            }],
        })
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok(vec![0])
    }
    fn evaluate(&self, inputs: &[u32]) -> Result<Vec<u32>, String> {
        if inputs.len() != 1 {
            return Err("synthetic copy input geometry".into());
        }
        if inputs == [0] {
            self.public_control_evaluations
                .fetch_add(1, Ordering::SeqCst);
        } else {
            self.nonpublic_evaluations.fetch_add(1, Ordering::SeqCst);
            return Err("synthetic simulator attempted nonpublic source evaluation".into());
        }
        Ok(vec![inputs[0], inputs[0]])
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        if part != 0 || cells.len() != 2 {
            return Err("synthetic copy packet geometry".into());
        }
        let mut circuit = Circuit::new();
        let input = circuit.alloc(B::from(cells[0]));
        let output = circuit.alloc(B::from(cells[1]));
        let mut range = vec![(input, -B::one())];
        for bit in 0..32 {
            let wire = circuit.alloc(B::from((cells[0] >> bit) & 1));
            circuit.assert_product(
                vec![(wire, B::one())],
                vec![(wire, B::one()), (0, -B::one())],
                vec![],
            );
            range.push((wire, B::from(1u64 << bit)));
        }
        circuit.assert_zero(range);
        circuit.assert_zero(vec![(output, B::one()), (input, -B::one())]);
        Ok((circuit, vec![input, output]))
    }
}
fn limits() -> c::streaming::Limits {
    c::streaming::Limits {
        max_total_bytes: 1 << 36,
        max_events: 128,
    }
}
fn anchors(output: usize, output_index: usize) -> Vec<c::Anchor> {
    vec![
        c::Anchor {
            id: "source".into(),
            node: 0,
            origin: 0,
            index: 0,
        },
        c::Anchor {
            id: "result".into(),
            node: output,
            origin: 0,
            index: output_index,
        },
    ]
}

#[test]
fn composed_generic_mixed_statement_uses_production_writer_reader_and_global_census() {
    let started = std::time::Instant::now();
    // Opaque root already independently recorded, with no disclosed opening.
    // The public numerical constraints allow a row such as
    // [1.0f32_bits,0,1.0_bits]. That row is NOT constructed, evaluated or passed
    // to the simulator; this guarded test evaluator permits public controls only.
    let origin = Origin {
        root: Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding([0xed; 32], true),
        },
        prefix: vec![],
        label: "PUBLIC-SYNTHETIC-shared-source".into(),
    };
    let mut graph = Graph::new(1);
    let result = graph.operation(Op::Sub, 0, Some(0), None);
    graph.outputs = vec![result];
    let graph_statement = c::Statement::new_streaming(
        &graph,
        vec![origin.clone()],
        anchors(result, 1),
        &[0],
        json!({"scope":"PUBLIC-SYNTHETIC-graph"}),
        limits(),
    )
    .unwrap();
    let raw = Arc::new(RawCopy {
        public_control_evaluations: AtomicUsize::new(0),
        nonpublic_evaluations: AtomicUsize::new(0),
    });
    let machine_statement = c::Statement::new_machine_streaming(
        raw.clone(),
        vec![origin],
        anchors(1, 2),
        json!({"scope":"PUBLIC-SYNTHETIC-machine"}),
        limits(),
    )
    .unwrap();
    let ids = vec!["graph".to_owned(), "raw-copy".to_owned()];
    let s = c::Statement::new_bundle_streaming(
        &ids,
        vec![
            (ids[0].clone(), graph_statement),
            (ids[1].clone(), machine_statement),
        ],
        json!({"scope":"PUBLIC-SYNTHETIC-mixed-bundle"}),
        limits(),
    )
    .unwrap();
    assert_eq!(
        s.originals.len(),
        1,
        "shared physical root must be deduplicated"
    );
    let public_evaluated_before = raw.public_control_evaluations.load(Ordering::SeqCst);
    assert_eq!(raw.nonpublic_evaluations.load(Ordering::SeqCst), 0);
    // Public reproducible TEST seed for the full-width generic constructor;
    // the theorem's simulator uses fresh secret randomness instead.
    let mut sim = Simulator::from_seed([0x7b; 32], pcs::OpeningMode::Multiproof);
    let (bytes, written) = statement::simulate(&mut sim, &s, Vec::<u8>::new()).unwrap();
    // Statement::schedule/validate and Writer admission rebuild this machine
    // through evaluate(public_control_inputs). Those are approved public words,
    // not an honest source/capture query. The nonpublic counter is the invariant.
    assert!(raw.public_control_evaluations.load(Ordering::SeqCst) > public_evaluated_before);
    assert_eq!(raw.nonpublic_evaluations.load(Ordering::SeqCst), 0);
    let read = statement::verify(&mut sim, &s, bytes.as_slice()).unwrap();
    assert_eq!(
        raw.nonpublic_evaluations.load(Ordering::SeqCst),
        0,
        "simulator and independent Reader must not evaluate nonpublic source words"
    );
    assert_eq!(read["verified"], true);
    assert_eq!(written["proof_sha256"], read["proof_sha256"]);
    assert_eq!(read["arithmetic_packets_verified"], s.plan.parts.len());
    assert_eq!(
        read["whole_training_verified"], false,
        "generic simulator is not a transformer acceptance claim"
    );
    assert!(
        sim.pcs
            .openings()
            .iter()
            .all(|&n| n <= pcs::MAX_NATIVE_OPENINGS)
    );
    // The actual production Reader enforces physical EOF, expected statement
    // identity and strict frame decoding under the same global oracle history.
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(statement::verify(&mut sim, &s, extra.as_slice()).is_err());
    assert!(statement::verify(&mut sim, &s, &bytes[..bytes.len() - 1]).is_err());
    let mut changed = s.clone();
    changed.binding["registered_binding"]["scope"] = json!("other-run");
    assert!(statement::verify(&mut sim, &changed, bytes.as_slice()).is_err());
    assert!(
        c::stream_io::verify_reader(&s, bytes.as_slice()).is_err(),
        "scope exit restores immutable Keccak"
    );
    assert_eq!(raw.nonpublic_evaluations.load(Ordering::SeqCst), 0);
    eprintln!(
        "COMPOSED_STATEMENT_MODEL {}",
        json!({"arithmetic_packets":s.plan.parts.len(),
        "native_calls":sim.native_calls,"semantic_roots":sim.pcs.root_count(),
        "max_openings":sim.pcs.openings().iter().copied().max(),"proof_bytes":bytes.len(),
        "oracle_reads":sim.pcs.oracle_reads(),"programmed_keccak":sim.pcs.programmed(),
        "public_control_evaluations":raw.public_control_evaluations.load(Ordering::SeqCst),
        "nonpublic_source_evaluations":raw.nonpublic_evaluations.load(Ordering::SeqCst),
        "wall_seconds":started.elapsed().as_secs_f64(),"full_training_run":false})
    );
}

#[test]
fn composed_oracle_scope_restores_immutable_hashing_after_panic() {
    let mut oracle = pcs_model::Oracle::new(912);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        oracle_scope::run(&mut oracle, || panic!("PUBLIC-SYNTHETIC-scope-unwind"))
    }));
    assert!(result.is_err());
    let mut transcript = Transcript::new(b"PUBLIC-SYNTHETIC-no-active-model");
    assert!(
        oracle_scope::native(
            &[],
            &[],
            E::zero(),
            b"",
            &pcs::Proof { responses: vec![] },
            &mut transcript
        )
        .is_none()
    );
}
