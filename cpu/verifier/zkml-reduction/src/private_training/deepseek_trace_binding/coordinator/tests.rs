//! Synthetic metadata fixtures, NOT valid PCS proofs or source provenance.
use super::*;
use crate::{
    hash_pcs::LigeroCommitment,
    private_training::{deepseek_exact_fp8::optimizer_fp32, fp32_graph::Op},
};
fn original() -> Origin {
    Origin {
        root: Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding([91; 32], true),
        },
        prefix: vec![100; 24],
        label: "SYNTHETIC-NOT-PROOF-VALID".into(),
    }
}
fn statement() -> Statement {
    let mut g = Graph::new(2);
    let mid = g.operation(Op::Add, 0, Some(1), None);
    let out = g.operation(Op::Sub, mid, Some(1), None);
    g.outputs = vec![out];
    Statement::new(
        &g,
        vec![original()],
        vec![
            Anchor {
                id: "x".into(),
                node: 0,
                origin: 0,
                index: 24,
            },
            Anchor {
                id: "y".into(),
                node: 1,
                origin: 0,
                index: 25,
            },
            Anchor {
                id: "mid".into(),
                node: mid,
                origin: 0,
                index: 26,
            },
            Anchor {
                id: "out".into(),
                node: out,
                origin: 0,
                index: 27,
            },
        ],
        &[0, 0],
        json!({"scope":"SYNTHETIC-metadata-only"}),
    )
    .unwrap()
}
#[test]
fn canonical_anchor_inventory_and_fixed_one_mutations_reject() {
    let s = statement();
    s.validate().unwrap();
    let mut bad = s.clone();
    bad.anchors.push(bad.anchors[0].clone());
    assert!(bad.validate().is_err());
    let mut bad = s.clone();
    bad.anchors.remove(0);
    assert!(bad.validate().is_err());
    let mut bad = s.clone();
    bad.anchors.pop();
    assert!(bad.validate().is_err());
    let mut bad = s.clone();
    bad.graph.nodes[bad.one] = Node::Const { bits: 0 };
    assert!(bad.validate().is_err());
    let mut bad = s.clone();
    bad.plan.parts[0].ports.pop();
    assert!(bad.validate().is_err());
}
#[test]
fn internal_anchor_and_context_changes_are_bound_to_header() {
    let s = statement();
    let roots = vec![Root {
        variables: 15,
        commitment: LigeroCommitment::with_hiding([92; 32], true),
    }];
    let ctx = s.context(&roots).unwrap();
    let mut changed = s.clone();
    changed.anchors[2].index = 28;
    assert_ne!(ctx, changed.context(&roots).unwrap());
    let mut changed = s.clone();
    changed.anchors.remove(2);
    assert_ne!(ctx, changed.context(&roots).unwrap());
    let mut changed = s.clone();
    changed.binding["scope"] = json!("other-context");
    assert_ne!(ctx, changed.context(&roots).unwrap());
}
#[test]
fn full_optimizer_plan_is_rejected_before_program_materialization() {
    let n = 792;
    let recipe = optimizer_fp32::recipe(0, &vec![true; n]).unwrap();
    let mut anchors = (0..recipe.graph.input_len)
        .map(|i| Anchor {
            id: format!("in{i}"),
            node: i,
            origin: 0,
            index: i,
        })
        .collect::<Vec<_>>();
    for (i, &node) in recipe.graph.outputs.iter().enumerate() {
        anchors.push(Anchor {
            id: format!("out{i}"),
            node,
            origin: 0,
            index: recipe.graph.input_len + i,
        });
    }
    let mut controls = vec![0; recipe.graph.input_len];
    controls[4 * n + 3] = 0.0006f32.to_bits();
    let error = match Statement::new(
        &recipe.graph,
        vec![original()],
        anchors,
        &controls,
        json!({"scope":"metadata-only"}),
    ) {
        Ok(_) => panic!("unbounded optimizer coordinator admitted"),
        Err(e) => e,
    };
    assert!(error.contains("bounded coordinator"), "{error}");
}
#[test]
fn malformed_artifact_frames_fail_without_programs() {
    let s = statement();
    for b in [
        Vec::new(),
        b"BADMAGIC".to_vec(),
        b"DCGRPF01".to_vec(),
        [b"DCGRPF01".as_slice(), &u64::MAX.to_le_bytes()].concat(),
    ] {
        assert!(codec::from_bytes(&s, &b).is_err());
    }
}

#[test]
fn public_anchor_count_boundary() {
    let s = statement();
    let mut anchors = s.anchors.clone();
    for i in anchors.len()..MAX_ANCHORS {
        anchors.push(Anchor {
            id: format!("extra{i}"),
            node: 0,
            origin: 0,
            index: 100 + i,
        });
    }
    let mut approved = s.graph.clone();
    approved.nodes.pop();
    assert!(
        Statement::new(
            &approved,
            s.originals.clone(),
            anchors.clone(),
            &[0, 0],
            s.binding.clone()
        )
        .is_ok()
    );
    anchors.push(Anchor {
        id: "above-cap".into(),
        node: 0,
        origin: 0,
        index: 1000,
    });
    assert!(Statement::new(&approved, s.originals, anchors, &[0, 0], s.binding).is_err());
}
#[test]
fn public_schedule_event_budget_boundary() {
    let below = Schedule {
        anchor_batches: vec![
            Batch {
                anchors: vec![],
                pools: vec![0, 1],
            },
            Batch {
                anchors: vec![],
                pools: vec![0, 1],
            },
        ],
        arithmetic_pools: vec![vec![2, 3], vec![2, 3]],
        consumers: vec![2, 2, 2, 2],
    };
    admit_schedule(&below).unwrap();
    let mut above = below.clone();
    above.arithmetic_pools[0].push(4);
    above.arithmetic_pools[1].push(4);
    above.consumers.push(2);
    assert!(admit_schedule(&above).is_err());
    let mut above = below.clone();
    above.consumers[0] = 5;
    assert!(admit_schedule(&above).is_err());
}

#[test]
fn receipt_exports_only_actual_unique_reserved_digests() {
    let mut census = Census::default();
    census.reserve([2; 32]).unwrap();
    census.reserve([1; 32]).unwrap();
    census.reserve([2; 32]).unwrap();
    let root = Root {
        variables: 15,
        commitment: LigeroCommitment::with_hiding([3; 32], true),
    };
    census.allocate(&root, true).unwrap();
    let receipt = census.receipt();
    assert_eq!(
        receipt["reserved_digests"],
        json!(["01".repeat(32), "02".repeat(32)])
    );
    assert_eq!(receipt["auxiliary_digests"], json!([]));
    assert!(census.reserve([3; 32]).is_err());
    assert!(
        census
            .allocate(
                &Root {
                    variables: 15,
                    commitment: LigeroCommitment::with_hiding([1; 32], true)
                },
                false
            )
            .is_err()
    );
}

#[test]
fn role_ordered_hybrid_uses_approved_variant_digest() {
    use crate::private_training::deepseek_trace_binding::projection::ProjectionPlan;
    let recipe = ProjectionPlan::toy_hybrid().unwrap();
    let output = recipe.outputs[0];
    let anchors = vec![
        Anchor {
            id: "SYNTHETIC-source0".into(),
            node: 0,
            origin: 0,
            index: 24,
        },
        Anchor {
            id: "SYNTHETIC-source1".into(),
            node: 1,
            origin: 0,
            index: 25,
        },
        Anchor {
            id: "SYNTHETIC-output".into(),
            node: output,
            origin: 0,
            index: 26,
        },
    ];
    let s = Statement::new_projection_streaming(
        recipe,
        vec![original()],
        anchors,
        &[0, 0],
        json!({"SYNTHETIC":true}),
        streaming::Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
    .unwrap();
    assert!(
        s.plan
            .parts
            .iter()
            .any(|p| p.sources.windows(2).any(|w| w[0] >= w[1]))
    );
    assert!(s.plan.digest().is_err());
    let approved = s.packet_plan_digest().unwrap();
    assert_eq!(s.public_json().unwrap()["packet_plan_sha256"], approved);
}
