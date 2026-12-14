//! Metadata-only negatives. Fabricated commitment digests and response structs
//! are NOT proof-valid; genuine serialized-bundle controls run separately.
use super::*;
use crate::{hash_pcs::LigeroCommitment, private_training::fp32_graph::Op};
fn component(name: &str, digest: u8, prefix: Vec<u32>) -> Statement {
    let mut graph = Graph::new(1);
    let out = graph.operation(Op::Add, 0, Some(0), None);
    graph.outputs = vec![out];
    Statement::new_streaming(
        &graph,
        vec![Origin {
            root: Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([digest; 32], true),
            },
            prefix,
            label: "SYNTHETIC-shared-name".into(),
        }],
        vec![
            Anchor {
                id: "source".into(),
                node: 0,
                origin: 0,
                index: 0,
            },
            Anchor {
                id: "claim".into(),
                node: out,
                origin: 0,
                index: 1,
            },
        ],
        &[0],
        json!({"scope":"SYNTHETIC-metadata-only","component":name}),
        streaming::Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
    .unwrap()
}
fn bundle(ids: &[String], components: Vec<(String, Statement)>) -> Result<Statement, String> {
    Statement::new_bundle_streaming(
        ids,
        components,
        json!({"scope":"SYNTHETIC-bundle-context"}),
        streaming::Limits {
            max_total_bytes: 1 << 30,
            max_events: 64,
        },
    )
}
#[test]
fn required_ids_missing_duplicate_reorder_and_substitution_refuse() {
    let ids = vec!["first".to_owned(), "second".to_owned()];
    assert!(
        bundle(
            &ids,
            vec![(ids[0].clone(), component("first", 123, vec![]))]
        )
        .is_err()
    );
    assert!(
        bundle(
            &ids,
            vec![
                (ids[0].clone(), component("first", 123, vec![])),
                (ids[0].clone(), component("second", 123, vec![]))
            ]
        )
        .is_err()
    );
    assert!(
        bundle(
            &ids,
            vec![
                (ids[1].clone(), component("second", 123, vec![])),
                (ids[0].clone(), component("first", 123, vec![]))
            ]
        )
        .is_err()
    );
    assert!(
        bundle(
            &ids,
            vec![
                (ids[0].clone(), component("first", 123, vec![])),
                ("other".into(), component("second", 123, vec![]))
            ]
        )
        .is_err()
    );
}
#[test]
fn context_changes_bind_scope_order_and_required_intermediate() {
    let ids = vec!["first".to_owned(), "second".to_owned()];
    let a = component("first", 123, vec![]);
    let b = component("second", 123, vec![]);
    let original = bundle(
        &ids,
        vec![(ids[0].clone(), a.clone()), (ids[1].clone(), b.clone())],
    )
    .unwrap();
    let scratch = vec![Root {
        variables: 15,
        commitment: LigeroCommitment::with_hiding([124; 32], true),
    }];
    let ctx = original.context(&scratch).unwrap();
    let mut changed = original.clone();
    changed.binding["registered_binding"]["scope"] = json!("other-run");
    assert_ne!(ctx, changed.context(&scratch).unwrap());
    let reversed = vec![ids[1].clone(), ids[0].clone()];
    let swapped = bundle(&reversed, vec![(ids[1].clone(), b), (ids[0].clone(), a)]).unwrap();
    assert_ne!(ctx, swapped.context(&scratch).unwrap());
    let mut missing = original.clone();
    missing.anchors.retain(|a| !a.id.ends_with("/claim"));
    assert!(missing.validate().is_err());
    let mut changed = original.clone();
    changed.anchors[1].index = 2;
    assert_ne!(ctx, changed.context(&scratch).unwrap());
}
#[test]
fn same_root_prefix_conflict_refuses_and_same_name_distinct_roots_stay_distinct() {
    let ids = vec!["first".to_owned(), "second".to_owned()];
    assert!(
        bundle(
            &ids,
            vec![
                (ids[0].clone(), component("first", 123, vec![])),
                (ids[1].clone(), component("second", 123, vec![0; 24]))
            ]
        )
        .is_err()
    );
    let s = bundle(
        &ids,
        vec![
            (ids[0].clone(), component("first", 123, vec![])),
            (ids[1].clone(), component("second", 124, vec![])),
        ],
    )
    .unwrap();
    assert_eq!(s.originals.len(), 2);
}
#[test]
fn original_scratch_alias_refuses_before_any_native_verification() {
    let ids = vec!["first".to_owned(), "second".to_owned()];
    let s = bundle(
        &ids,
        vec![
            (ids[0].clone(), component("first", 123, vec![])),
            (ids[1].clone(), component("second", 123, vec![])),
        ],
    )
    .unwrap();
    let alias = vec![s.originals[0].root.clone()];
    assert!(streaming::Verifier::new(&s, &alias).is_err());
}
#[test]
fn actual_count_audit_rejects_sixth_opening_and_auxiliary_alias() {
    let root = Root {
        variables: 15,
        commitment: LigeroCommitment::with_hiding([123; 32], true),
    };
    let mut census = Census::default();
    census.allocate(&root, true).unwrap();
    for n in 1..=5u8 {
        let p = pcs::Proof {
            responses: vec![pcs::Response {
                mask_root: [n; 32],
                blended: vec![],
                code_blind_root: [n + 64; 32],
                code_test: vec![],
                queries: vec![],
            }],
        };
        census.native(&[root.clone()], &p).unwrap();
    }
    let sixth = pcs::Proof {
        responses: vec![pcs::Response {
            mask_root: [6; 32],
            blended: vec![],
            code_blind_root: [70; 32],
            code_test: vec![],
            queries: vec![],
        }],
    };
    assert!(census.native(&[root.clone()], &sixth).is_err());
    let mut census = Census::default();
    census.allocate(&root, true).unwrap();
    let alias = pcs::Proof {
        responses: vec![pcs::Response {
            mask_root: root.commitment.root,
            blended: vec![],
            code_blind_root: [71; 32],
            code_test: vec![],
            queries: vec![],
        }],
    };
    assert!(census.native(&[root], &alias).is_err());
}
