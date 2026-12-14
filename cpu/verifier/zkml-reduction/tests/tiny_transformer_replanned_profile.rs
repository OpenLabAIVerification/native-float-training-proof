//! Public planner/registration/frame contracts only; no cryptographic proving.
//! All roots are SYNTHETIC METADATA fixtures. They commit no witness and provide
//! no valid opening, arithmetic proof, checkpoint provenance or training proof.
use serde_json::{Value, json};
use std::{ffi::OsString, sync::OnceLock};
use zkml_reduction::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, OpeningMode, Root},
    hash_pcs::LigeroCommitment,
    private_training::{
        argument::{self, LookupProfile},
        fp32_graph::Fp32Lowering,
        tiny_transformer::{self as tiny, ExecutionStep},
        tiny_transformer_inputs as inputs,
        tiny_transformer_layout::{self as layout, PacketPlanner, shared_cost},
        tiny_transformer_model_graph as model,
        tiny_transformer_package::{
            self as package, Coordinator, Event, Header, Plan,
            codec::{ProofCodec, ProofOptions},
            frame_limits,
        },
        tiny_transformer_word_join as join,
    },
};

struct Canonical {
    old: layout::Layout,
    new: layout::Layout,
}
fn canonical() -> &'static [Canonical; 2] {
    static DATA: OnceLock<[Canonical; 2]> = OnceLock::new();
    DATA.get_or_init(|| {
        [ExecutionStep::Fresh, ExecutionStep::CarriedSecond].map(|step| {
            let recipe = model::recipe_for(step).unwrap();
            Canonical {
                old: layout::plan(&recipe).unwrap(),
                new: layout::plan_with_planner(
                    &recipe,
                    PacketPlanner::SharedDecodeCostV1,
                    Fp32Lowering::SharedDecodeV1,
                )
                .unwrap(),
            }
        })
    })
}
fn selected(codec: ProofCodec) -> ProofOptions {
    ProofOptions::new(codec, MaskProfile::PackedV1)
        .with_fp32_lowering(Fp32Lowering::SharedDecodeV1)
        .with_packet_planner(PacketPlanner::SharedDecodeCostV1)
        .with_lookup_profile(LookupProfile::CommittedInverseV1)
        .with_native_opening_mode(OpeningMode::Multiproof)
}
fn conservative_shared(codec: ProofCodec) -> ProofOptions {
    selected(codec).with_packet_planner(PacketPlanner::ConservativeV1)
}
fn argv(values: &[&str]) -> Vec<OsString> {
    values.iter().map(OsString::from).collect()
}
/// A distinct digest with valid geometry is only metadata, never a commitment
/// constructed from witness words. Never use these roots as proof evidence.
fn synthetic_metadata_root(index: usize) -> Root {
    let mut bytes = [0xd9; 32];
    bytes[..8].copy_from_slice(&(index as u64 + 1).to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(bytes, true),
    }
}
fn synthetic_metadata_header(l: &layout::Layout, p: &Plan) -> Header {
    let expected = tiny::statement_for_step_with_roots(
        l.step,
        [0xda; 32],
        &(0..tiny::role_specs().len())
            .map(synthetic_metadata_root)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    Header::new(
        &expected,
        p,
        (0..p.helpers.len())
            .map(|i| synthetic_metadata_root(10_000 + i))
            .collect(),
    )
    .unwrap()
}

#[test]
fn planner_cli_is_explicit_compatible_unique_and_order_independent() {
    for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
        for expected in [
            ProofOptions::default(),
            conservative_shared(codec),
            selected(codec),
            ProofOptions::new(codec, MaskProfile::SeparateV1)
                .with_fp32_lowering(Fp32Lowering::SharedDecodeV1)
                .with_packet_planner(PacketPlanner::SharedDecodeCostV1),
        ] {
            let mut args = argv(&["independent-positional"]);
            args.extend(expected.cli_args().into_iter().map(OsString::from));
            let (positional, actual) = ProofOptions::parse_cli(&args, 1).unwrap();
            assert_eq!(positional, &args[..1]);
            assert_eq!(actual, expected);
            let mut reversed = argv(&["independent-positional"]);
            for pair in args[1..].chunks_exact(2).rev() {
                reversed.extend_from_slice(pair);
            }
            assert_eq!(ProofOptions::parse_cli(&reversed, 1).unwrap().1, expected);
        }
    }
    let explicit_default = argv(&[
        "input",
        "--packet-planner",
        "conservative",
        "--fp32-lowering",
        "independent",
    ]);
    assert_eq!(
        ProofOptions::parse_cli(&explicit_default, 1).unwrap().1,
        ProofOptions::default()
    );
    for bad in [
        argv(&[]),
        argv(&["input", "--packet-planner"]),
        argv(&["input", "--packet-planner", "auto"]),
        argv(&["input", "--packet-planner", "shared-cost"]),
        argv(&[
            "input",
            "--packet-planner",
            "shared-cost",
            "--fp32-lowering",
            "independent",
        ]),
        argv(&[
            "input",
            "--packet-planner",
            "shared-cost",
            "--packet-planner",
            "shared-cost",
            "--fp32-lowering",
            "shared",
        ]),
        argv(&[
            "input",
            "--packet-planner",
            "conservative",
            "--packet-planner",
            "shared-cost",
            "--fp32-lowering",
            "shared",
        ]),
        argv(&[
            "input",
            "--packet-planner",
            "shared-cost",
            "--fp32-lowering",
            "shared",
            "--fp32-lowering",
            "shared",
        ]),
        argv(&[
            "input",
            "--packet-planner",
            "shared-cost",
            "--fp32-lowering",
            "shared",
            "--lookup-profile",
            "inverse",
        ]),
    ] {
        assert!(ProofOptions::parse_cli(&bad, 1).is_err(), "{bad:?}");
    }
    assert!(ProofOptions::parse_cli(&[], usize::MAX).is_err());
    assert!(
        ProofOptions::default()
            .with_packet_planner(PacketPlanner::SharedDecodeCostV1)
            .validate()
            .is_err()
    );
}

#[test]
fn conservative_default_identity_context_and_wire_magics_are_preserved() {
    let old_options = ProofOptions::default();
    let explicit = old_options
        .with_packet_planner(PacketPlanner::ConservativeV1)
        .with_fp32_lowering(Fp32Lowering::IndependentV1);
    assert_eq!(old_options, explicit);
    assert!(!explicit.is_registered_variant());
    assert_eq!(
        explicit.bind_context(b"historical-context"),
        b"historical-context"
    );
    assert_eq!(explicit.fresh_magic(), b"T792ST01");
    assert_eq!(explicit.chain_magic(), b"T792CS01");
    assert!(!explicit.cli_args().contains(&"--packet-planner"));
    assert!(
        !explicit
            .receipt(json!({}))
            .as_object()
            .unwrap()
            .contains_key("packet_planner")
    );
    for fixture in canonical() {
        let recipe = model::recipe_for(fixture.old.step).unwrap();
        let rebuilt = layout::plan_with_planner(
            &recipe,
            PacketPlanner::ConservativeV1,
            Fp32Lowering::IndependentV1,
        )
        .unwrap();
        assert_eq!(fixture.old, rebuilt);
        let shared_boundaries = layout::plan_with_planner(
            &recipe,
            PacketPlanner::ConservativeV1,
            Fp32Lowering::SharedDecodeV1,
        )
        .unwrap();
        assert_eq!(fixture.old, shared_boundaries);
        let implicit_plan = Plan::from_layout(&fixture.old).unwrap();
        let explicit_plan = Plan::from_layout_with_options(&fixture.old, explicit).unwrap();
        assert_eq!(implicit_plan.digest(), explicit_plan.digest());
        assert_eq!(implicit_plan.events, explicit_plan.events);
        assert_eq!(
            implicit_plan.expected_openings,
            explicit_plan.expected_openings
        );
        let implicit_header = synthetic_metadata_header(&fixture.old, &implicit_plan);
        let explicit_header = synthetic_metadata_header(&fixture.old, &explicit_plan);
        assert_eq!(implicit_header.to_bytes(), explicit_header.to_bytes());
        for event in [Event::Input(0), Event::WordJoin(0), Event::Arithmetic(0)] {
            assert_eq!(
                package::event_context(&implicit_header, &implicit_plan, event).unwrap(),
                package::event_context(&explicit_header, &explicit_plan, event).unwrap()
            );
        }
    }
}

#[test]
fn selected_planner_changes_layout_plan_header_context_and_rejects_mixed_authority() {
    let before = conservative_shared(ProofCodec::Compact);
    let after = selected(ProofCodec::Compact);
    assert_ne!(
        before.bind_context(b"same caller"),
        after.bind_context(b"same caller")
    );
    for fixture in canonical() {
        assert_eq!(fixture.old.graph_sha256, fixture.new.graph_sha256);
        assert_eq!(fixture.old.sources, fixture.new.sources);
        assert_eq!(fixture.old.outputs, fixture.new.outputs);
        assert_eq!(fixture.old.graph_nodes, fixture.new.graph_nodes);
        assert_eq!(fixture.old.page_count, fixture.new.page_count);
        assert_ne!(fixture.old.digest(), fixture.new.digest());
        let old_plan = Plan::from_layout_with_options(&fixture.old, before).unwrap();
        let new_plan = Plan::from_layout_with_options(&fixture.new, after).unwrap();
        assert_ne!(old_plan.digest(), new_plan.digest());
        assert_eq!(new_plan.options(ProofCodec::Compact), after);
        assert!(Plan::from_layout(&fixture.new).is_err());
        assert!(Plan::from_layout_with_profile(&fixture.new, MaskProfile::PackedV1).is_err());
        assert!(Plan::from_layout_with_options(&fixture.new, before).is_err());
        assert!(Plan::from_layout_with_options(&fixture.old, after).is_err());
        let old_header = synthetic_metadata_header(&fixture.old, &old_plan);
        let new_header = synthetic_metadata_header(&fixture.new, &new_plan);
        assert_eq!(old_header.statement, new_header.statement);
        assert_ne!(old_header.digest(), new_header.digest());
        assert_ne!(
            package::event_context(&old_header, &old_plan, Event::Arithmetic(0)).unwrap(),
            package::event_context(&new_header, &new_plan, Event::Arithmetic(0)).unwrap()
        );
        assert!(
            Header::from_bytes(&old_header.to_bytes(), &new_header.statement, &new_plan).is_err()
        );
        assert!(
            Header::from_bytes(&new_header.to_bytes(), &old_header.statement, &old_plan).is_err()
        );
        assert!(Coordinator::new(&new_header.statement, &old_header, &new_plan).is_err());
        assert!(Coordinator::new(&old_header.statement, &new_header, &old_plan).is_err());
        Header::from_bytes(&new_header.to_bytes(), &new_header.statement, &new_plan).unwrap();
        // Root metadata can initialize bookkeeping, but can never complete it.
        let session = Coordinator::new(&new_header.statement, &new_header, &new_plan).unwrap();
        assert_eq!(session.verified_events(), 0);
        assert!(session.finish_inventory().is_err());
        assert!(tiny::require_complete_proof(&new_header.statement).is_err());
        let mut mixed = new_header.clone();
        mixed.layout_sha256 = old_header.layout_sha256;
        assert!(mixed.validate(&new_header.statement, &new_plan).is_err());
        let mut mixed = new_header.clone();
        mixed.plan_sha256 = old_header.plan_sha256;
        assert!(mixed.validate(&new_header.statement, &new_plan).is_err());
        let mut mixed = new_header.clone();
        mixed.graph_sha256[0] ^= 1;
        assert!(mixed.validate(&new_header.statement, &new_plan).is_err());
        let mut stale_plan = new_plan.clone();
        stale_plan.packet_planner = PacketPlanner::ConservativeV1;
        assert_ne!(stale_plan.digest(), new_plan.digest());
        assert!(stale_plan.validate().is_err());
        assert!(package::event_context(&new_header, &stale_plan, Event::Arithmetic(0)).is_err());
        let mut stale_plan = new_plan.clone();
        stale_plan.fp32_lowering = Fp32Lowering::IndependentV1;
        assert!(stale_plan.validate().is_err());
        let mut stale_plan = new_plan.clone();
        stale_plan.layout_sha256 = old_plan.layout_sha256;
        assert!(stale_plan.validate().is_err());
    }
}

#[test]
fn receipt_requires_selected_planner_and_keeps_absent_legacy_field_compatible() {
    let after = selected(ProofCodec::Compact);
    let before = conservative_shared(ProofCodec::Compact);
    let receipt = after.receipt(json!({"whole_chain_verified":false}));
    assert_eq!(
        receipt["packet_planner"],
        PacketPlanner::SharedDecodeCostV1.label()
    );
    after.check_receipt(&receipt).unwrap();
    assert!(before.check_receipt(&receipt).is_err());
    let old_receipt = before.receipt(json!({}));
    assert!(old_receipt.get("packet_planner").is_none());
    before.check_receipt(&old_receipt).unwrap();
    assert!(after.check_receipt(&old_receipt).is_err());
    ProofOptions::default().check_receipt(&json!({})).unwrap();
    for replacement in [
        None,
        Some(json!("conservative-node-cost-v1")),
        Some(json!("unknown")),
        Some(Value::Null),
        Some(json!(false)),
        Some(json!(12)),
    ] {
        let mut changed = receipt.clone();
        let object = changed.as_object_mut().unwrap();
        match replacement {
            Some(value) => {
                object.insert("packet_planner".into(), value);
            }
            None => {
                object.remove("packet_planner");
            }
        }
        assert!(after.check_receipt(&changed).is_err());
    }
    for malformed in [Value::Null, json!(false), json!(12), json!([]), json!({})] {
        let mut changed = old_receipt.clone();
        changed
            .as_object_mut()
            .unwrap()
            .insert("packet_planner".into(), malformed);
        assert!(before.check_receipt(&changed).is_err());
    }
    let mut explicit_old = old_receipt;
    explicit_old.as_object_mut().unwrap().insert(
        "packet_planner".into(),
        json!(PacketPlanner::ConservativeV1.label()),
    );
    before.check_receipt(&explicit_old).unwrap();
}

#[test]
fn every_selected_fresh_and_carried_event_has_public_frames_and_unchanged_caps() {
    for fixture in canonical() {
        let l = &fixture.new;
        let p = Plan::from_layout_with_options(l, selected(ProofCodec::Compact)).unwrap();
        let h = synthetic_metadata_header(l, &p);
        let session = Coordinator::new(&h.statement, &h, &p).unwrap();
        assert!(p.helpers.len() <= package::MAX_HELPERS);
        assert!(
            p.expected_openings
                .iter()
                .all(|&n| n > 0 && n <= pcs::MAX_NATIVE_OPENINGS)
        );
        assert!(
            p.helpers
                .iter()
                .all(|spec| spec.words > 0 && spec.words <= layout::PAGE_WORDS)
        );
        let mut arithmetic = 0;
        let mut joins = 0;
        let mut input = 0;
        for &event in &p.events {
            for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
                let bound = session.frame_limit(l, event, codec).unwrap();
                let cap = if matches!(event, Event::WordJoin(_)) {
                    join::MAX_PROOF_BYTES
                } else {
                    argument::MAX_PROOF_BYTES
                };
                assert!(bound > 0 && bound <= cap, "{event:?} {codec:?}");
            }
            match event {
                Event::Input(i) => {
                    assert!(i < inputs::components_for(l.step).len());
                    input += 1;
                }
                Event::WordJoin(i) => {
                    joins += 1;
                    let spec = &p.joins[i];
                    spec.plan.validate().unwrap();
                    assert!(spec.roots.len() <= pcs::MAX_ROOTS);
                    assert!(spec.plan.pairs.len() <= join::MAX_PAIRS);
                }
                Event::Arithmetic(i) => {
                    arithmetic += 1;
                    let part = &l.parts[i];
                    assert!(part.estimated.supported());
                    assert!(part.estimated.wires <= shared_cost::MAX_WITNESS_WORDS);
                    assert!(part.estimated.kernel_chunks() <= argument::MAX_CHUNKS);
                    assert!(part.port_nodes.len() <= layout::MAX_PORT_WORDS);
                    assert_eq!(
                        part.port_nodes.len(),
                        part.input_nodes.len() + part.end_node - part.first_node
                    );
                    assert!(
                        part.port_map()
                            .iter()
                            .all(|w| w.page < l.page_count && w.offset < layout::PAGE_WORDS)
                    );
                    let geometry =
                        shared_cost::inverse_geometry(part.estimated, part.port_nodes.len())
                            .unwrap();
                    assert!(geometry.witness_native_openings <= pcs::MAX_NATIVE_OPENINGS);
                    assert!(geometry.port_native_openings <= pcs::MAX_NATIVE_OPENINGS);
                }
            }
        }
        assert_eq!(input, inputs::components_for(l.step).len());
        assert_eq!(joins, p.joins.len());
        assert_eq!(arithmetic, l.parts.len());
        assert!(
            frame_limits::event_limit(
                l,
                &p,
                &h,
                Event::Arithmetic(l.parts.len()),
                ProofCodec::Compact
            )
            .is_err()
        );
        assert!(
            frame_limits::event_limit(
                &fixture.old,
                &p,
                &h,
                Event::Arithmetic(0),
                ProofCodec::Compact
            )
            .is_err()
        );
        assert_eq!(session.verified_events(), 0); // Bounds never verify an event.
    }
}

#[test]
fn sealed_shape_mutations_are_rejected_before_frame_admission() {
    for fixture in canonical() {
        let p =
            Plan::from_layout_with_options(&fixture.new, selected(ProofCodec::Compact)).unwrap();
        let h = synthetic_metadata_header(&fixture.new, &p);
        for dimension in 0..4 {
            let mut changed = fixture.new.clone();
            let shape = &mut changed.parts[0].estimated;
            match dimension {
                0 => shape.wires += 1,
                1 => shape.linear += 1,
                2 => shape.mul += 1,
                _ => shape.bytes += 1,
            }
            assert!(changed.validate().is_err());
            assert!(
                Plan::from_layout_with_options(&changed, selected(ProofCodec::Compact)).is_err()
            );
            assert!(
                frame_limits::event_limit(
                    &changed,
                    &p,
                    &h,
                    Event::Arithmetic(0),
                    ProofCodec::Compact
                )
                .is_err()
            );
        }
        let mut changed = fixture.new.clone();
        changed.planner = PacketPlanner::ConservativeV1;
        assert!(changed.validate().is_err());
        assert!(Plan::from_layout(&changed).is_err());
    }
}

#[test]
fn first_changed_region_is_a_bounded_identical_numerical_span() {
    for fixture in canonical() {
        assert_eq!(
            fixture.old.parts[0].first_node,
            fixture.new.parts[0].first_node
        );
        assert_eq!(fixture.old.parts[0].end_node, fixture.new.parts[0].end_node);
        let selected = shared_cost::legacy_regions(fixture.old.parts.len())
            .into_iter()
            .skip(1)
            .find_map(|old| {
                let first = fixture.old.parts[old.start].first_node;
                let end = fixture.old.parts[old.end - 1].end_node;
                let new = fixture
                    .new
                    .parts
                    .iter()
                    .filter(|p| p.first_node >= first && p.end_node <= end)
                    .collect::<Vec<_>>();
                let old_ends = fixture.old.parts[old.clone()]
                    .iter()
                    .map(|p| p.end_node)
                    .collect::<Vec<_>>();
                let new_ends = new.iter().map(|p| p.end_node).collect::<Vec<_>>();
                (old_ends != new_ends).then_some((old, new, first, end))
            })
            .expect("the bounded region helper requires an actually changed region");
        let (old, new, first, end) = selected;
        assert!(old.len() <= 4);
        assert!(!new.is_empty() && new.len() <= 6);
        let mut cursor = first;
        for part in new {
            assert_eq!(part.first_node, cursor);
            cursor = part.end_node;
        }
        assert_eq!(cursor, end);
        // The proof helper must compile and verify all packets covering this
        // interval in each arm. This metadata test runs no packet Program.
    }
}
