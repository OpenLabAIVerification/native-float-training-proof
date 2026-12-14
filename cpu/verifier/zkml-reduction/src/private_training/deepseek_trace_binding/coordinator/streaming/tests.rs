//! Metadata-only fixtures: fabricated digests are not PCS proofs.
use super::*;
use crate::{
    hash_pcs::LigeroCommitment,
    private_training::{deepseek_exact_fp8::optimizer_fp32, fp32_graph::Op},
};
fn root() -> Origin {
    Origin {
        root: Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding([109; 32], true),
        },
        prefix: Vec::new(),
        label: "SYNTHETIC-NOT-PROOF-VALID".into(),
    }
}
#[test]
fn full792_optimizer_has_capacity_safe_streamed_census_without_programs() {
    let recipe = optimizer_fp32::recipe(0, &vec![true; 792]).unwrap();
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
    controls[4 * 792 + 3] = 0.0006f32.to_bits();
    let limits = Limits {
        max_total_bytes: 1 << 40,
        max_events: 1 << 20,
    };
    let s = Statement::new_streaming(
        &recipe.graph,
        vec![root()],
        anchors.clone(),
        &controls,
        json!({"scope":"synthetic-public-census-only"}),
        limits,
    )
    .unwrap();
    let schedule = s.schedule().unwrap();
    let pre = admit(&s, &schedule, s.streaming.as_ref().unwrap()).unwrap();
    assert!(s.plan.parts.len() > MAX_ARITHMETIC_PACKETS);
    assert!(pre.events > MAX_EVENTS);
    assert!(pre.total_bound > 0);
    assert!(
        Statement::new_streaming(
            &recipe.graph,
            vec![root()],
            anchors.clone(),
            &controls,
            s.binding.clone(),
            Limits {
                max_total_bytes: pre.total_bound - 1,
                max_events: pre.events
            }
        )
        .is_err()
    );
    assert!(
        Statement::new_streaming(
            &recipe.graph,
            vec![root()],
            anchors,
            &controls,
            s.binding.clone(),
            Limits {
                max_total_bytes: pre.total_bound,
                max_events: pre.events - 1
            }
        )
        .is_err()
    );
}
#[test]
fn tree_count_census_matches_exact_fourway_plan() {
    for n in [0, 1, 2, 3, 4, 5, 17, 64, 792, 4096] {
        let (i, c) = tree_stats(n).unwrap();
        if n == 0 {
            assert_eq!((i, c), (0, 0));
            continue;
        }
        let tree = crate::private_training::deepseek_trace_binding::planner::view_tree(n).unwrap();
        assert_eq!(i, tree.iter().filter(|v| !v.children.is_empty()).count());
        assert_eq!(c, tree.iter().map(|v| v.children.len()).sum::<usize>());
    }
    assert!(tree_stats(65537).is_err());
}
#[test]
fn streaming_limits_and_old_vec_api_fail_closed() {
    let mut g = Graph::new(1);
    let a = g.operation(Op::Add, 0, Some(0), None);
    g.outputs = vec![a];
    let anchors = vec![
        Anchor {
            id: "in".into(),
            node: 0,
            origin: 0,
            index: 0,
        },
        Anchor {
            id: "out".into(),
            node: a,
            origin: 0,
            index: 1,
        },
    ];
    let s = Statement::new_streaming(
        &g,
        vec![root()],
        anchors,
        &[0],
        json!({"scope":"synthetic"}),
        Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
    .unwrap();
    assert!(
        super::super::verify(
            &s,
            &Proof {
                scratch: vec![],
                events: vec![]
            }
        )
        .is_err()
    );
    let pre = admit(&s, &s.schedule().unwrap(), s.streaming.as_ref().unwrap()).unwrap();
    assert!(pre.maximum_frame_bytes > 0);
    assert!(pre.arithmetic_bounds[0] > 0);
}

#[test]
fn fixed_hybrid_full_projection_plans_share_one_cell_inventory() {
    use crate::private_training::deepseek_trace_binding::projection::ProjectionPlan;
    for p in [0, 4, 6] {
        let recipe = ProjectionPlan::for_projection(p).unwrap();
        let mut anchors = (0..recipe.source_words)
            .map(|i| Anchor {
                id: format!("in{i}"),
                node: i,
                origin: 0,
                index: i,
            })
            .collect::<Vec<_>>();
        for (i, &node) in recipe.outputs.iter().enumerate() {
            anchors.push(Anchor {
                id: format!("out{i}"),
                node,
                origin: 0,
                index: recipe.source_words + i,
            });
        }
        let controls = vec![0; recipe.source_words];
        let s = Statement::new_projection_streaming(
            recipe,
            vec![root()],
            anchors,
            &controls,
            json!({"scope":"SYNTHETIC-hybrid-plan-only"}),
            Limits {
                max_total_bytes: 1 << 40,
                max_events: 1 << 20,
            },
        )
        .unwrap();
        s.validate().unwrap();
        let pre = admit(&s, &s.schedule().unwrap(), s.streaming.as_ref().unwrap()).unwrap();
        assert!(s.is_hybrid());
        assert!(s.plan.parts.len() > 2);
        assert!(pre.events > s.plan.parts.len());
        assert_eq!(s.plan.parts.last().unwrap().end, s.controls.len());
        for part in &s.plan.parts {
            assert!(part.estimated.supported());
            assert!(part.ports.len() < ROW);
        }
    }
}
#[test]
fn small_hybrid_programs_and_private_shape_are_checked() {
    use crate::private_training::deepseek_trace_binding::projection::ProjectionPlan;
    let recipe = ProjectionPlan::toy_hybrid().unwrap();
    let mid = recipe.stages[0].outputs[0];
    let out = recipe.outputs[0];
    let anchors = vec![
        Anchor {
            id: "in0".into(),
            node: 0,
            origin: 0,
            index: 0,
        },
        Anchor {
            id: "in1".into(),
            node: 1,
            origin: 0,
            index: 1,
        },
        Anchor {
            id: "used-cast".into(),
            node: mid,
            origin: 0,
            index: 2,
        },
        Anchor {
            id: "out".into(),
            node: out,
            origin: 0,
            index: 3,
        },
    ];
    let s = Statement::new_projection_streaming(
        recipe,
        vec![root()],
        anchors,
        &[0, 0],
        json!({"scope":"SYNTHETIC-hybrid-program-test"}),
        Limits {
            max_total_bytes: 1 << 30,
            max_events: 32,
        },
    )
    .unwrap();
    let values = s
        .evaluate_inputs(&[2f32.to_bits(), 3f32.to_bits()])
        .unwrap();
    assert_eq!(values[out], 6f32.to_bits());
    for p in 0..s.plan.parts.len() {
        let (c, w) = s.compile_packet(p, &values).unwrap();
        c.check().unwrap();
        let (template, tw) = s.compile_packet(p, &s.controls).unwrap();
        assert_eq!(c.program, template.program);
        assert_eq!(w, tw);
        assert_eq!(w.len(), s.plan.parts[p].ports.len());
    }
    assert!(ProjectionPlan::for_projection(7).is_err());
    let mut bad = s.clone();
    bad.plan.parts[1].ports[0] = 0;
    assert!(bad.validate().is_err());
}

#[test]
fn failed_streamed_event_poison_is_permanent() {
    use crate::private_training::deepseek_trace_binding::coordinator::stream_io::{Sink, Writer};
    let mut g = Graph::new(1);
    let out = g.operation(Op::Add, 0, Some(0), None);
    g.outputs = vec![out];
    let s = Statement::new_streaming(
        &g,
        vec![root()],
        vec![
            Anchor {
                id: "input".into(),
                node: 0,
                origin: 0,
                index: 0,
            },
            Anchor {
                id: "output".into(),
                node: out,
                origin: 0,
                index: 1,
            },
        ],
        &[0],
        json!({"scope":"SYNTHETIC-poison-control"}),
        Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
    .unwrap();
    let scratch = vec![Root {
        variables: 15,
        commitment: LigeroCommitment::with_hiding([111; 32], true),
    }];
    let bad = Event::Anchor {
        batch: 0,
        proof: pcs::multiproof::Proof {
            data: pcs::Proof { responses: vec![] },
            frontiers: vec![],
        },
    };
    let mut verifier = Verifier::new(&s, &scratch).unwrap();
    assert!(verifier.consume(&bad).is_err());
    let error = match verifier.consume(&bad) {
        Err(e) => e,
        Ok(_) => panic!("poisoned verifier resumed"),
    };
    assert!(error.contains("poisoned"));
    assert!(verifier.finish().is_err());
    let mut writer = Writer::new(&s, std::io::sink()).unwrap();
    writer.begin(&scratch).unwrap();
    assert!(writer.emit(bad).is_err());
    assert!(writer.finish().is_err());
}
#[test]
fn retained_view_census_accounts_for_temporary_children() {
    let mut g = Graph::new(1);
    let out = g.operation(Op::Add, 0, Some(0), None);
    g.outputs = vec![out];
    let s = Statement::new_streaming(
        &g,
        vec![root()],
        vec![
            Anchor {
                id: "input".into(),
                node: 0,
                origin: 0,
                index: 0,
            },
            Anchor {
                id: "output".into(),
                node: out,
                origin: 0,
                index: 1,
            },
        ],
        &[0],
        json!({"scope":"SYNTHETIC-view-memory"}),
        Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
    .unwrap();
    let schedule = s.schedule().unwrap();
    assert_eq!(schedule.consumers, vec![1, 2]);
    assert_eq!(retained_view_bound(&s, &schedule).unwrap(), 68);
}

#[test]
fn zero_prefix_multpage_anchor_does_not_open_unused_one_page() {
    use ark_ff::Zero;
    let inputs = 128;
    let mut g = Graph::new(inputs);
    for i in 0..inputs {
        g.assert_equal(i, i);
    }
    let mut last = 0;
    for _ in 0..17000 {
        last = g.assert_equal(last, last);
    }
    g.outputs = vec![last];
    let mut anchors = (0..inputs)
        .map(|i| Anchor {
            id: format!("source-{i}"),
            node: i,
            origin: 0,
            index: i,
        })
        .collect::<Vec<_>>();
    anchors.push(Anchor {
        id: "last-output".into(),
        node: last,
        origin: 0,
        index: inputs,
    });
    for prefix in [Vec::new(), vec![0; 24]] {
        let mut original = root();
        original.prefix = prefix;
        let s = Statement::new_streaming(
            &g,
            vec![original],
            anchors.clone(),
            &vec![0; inputs],
            json!({"scope":"SYNTHETIC-zero-prefix-two-page-regression"}),
            Limits {
                max_total_bytes: 1 << 40,
                max_events: 1 << 20,
            },
        )
        .unwrap();
        assert!(s.one >= ROW);
        let schedule = s.schedule().unwrap();
        assert_eq!(schedule.anchor_batches[0].pools, vec![0, 1]);
        assert!(
            !schedule.anchor_batches[0]
                .pools
                .contains(&(s.originals.len() + s.one / ROW))
        );
        let actual_roots = vec![
            s.originals[0].root.clone(),
            Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([112; 32], true),
            },
        ];
        let (forms, _, _) = super::super::anchor_statement_approved(
            &s,
            &schedule,
            0,
            &schedule.anchor_batches[0].pools,
            &actual_roots,
            b"synthetic-public-functional-only",
        )
        .unwrap();
        assert_eq!(forms.len(), 2);
        assert!(forms.iter().all(|f| f.column.iter().any(|c| !c.is_zero())));
    }
}
