//! Public-plan/context audit only. Synthetic roots are metadata and prove no
//! opening, checkpoint provenance, numerical execution or training statement.
//! Run as a NEW isolated integration test; no production source change.
use std::collections::BTreeSet;
use zkml_reduction::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, OpeningMode, Root},
    hash_pcs::LigeroCommitment,
    private_training::{
        argument::LookupProfile,
        fp32_graph::Fp32Lowering,
        tiny_transformer::{self as tiny, ExecutionStep},
        tiny_transformer_layout::{self as layout, PacketPlanner},
        tiny_transformer_model_graph as model,
        tiny_transformer_package::{
            self as package, Event, Header, Plan, carried,
            codec::{ProofCodec, ProofOptions},
        },
        tiny_transformer_word_join as join,
    },
};
fn root(step: usize, index: usize) -> Root {
    let mut digest = [0xe3; 32];
    digest[..8].copy_from_slice(&((step * 100_000 + index + 1) as u64).to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(digest, true),
    }
}
fn header(step: usize, layout: &layout::Layout, plan: &Plan) -> Header {
    let statement = tiny::statement_for_step_with_roots(
        layout.step,
        [0xe4; 32],
        &(0..tiny::role_specs().len())
            .map(|i| root(step, i))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    Header::new(
        &statement,
        plan,
        (0..plan.helpers.len())
            .map(|i| root(step, 10_000 + i))
            .collect(),
    )
    .unwrap()
}
#[test]
fn all_current_public_wordjoin_plan_prefixes_and_typed_event_contexts_are_disjoint() {
    let recipes = [ExecutionStep::Fresh, ExecutionStep::CarriedSecond]
        .map(|step| model::recipe_for(step).unwrap());
    let mut unique_schedules = BTreeSet::new();
    let mut profile_checks = 0;
    for planner in [
        PacketPlanner::ConservativeV1,
        PacketPlanner::SharedDecodeCostV1,
    ] {
        let layouts = recipes
            .each_ref()
            .map(|r| layout::plan_with_planner(r, planner, Fp32Lowering::SharedDecodeV1).unwrap());
        for lowering in [Fp32Lowering::IndependentV1, Fp32Lowering::SharedDecodeV1] {
            if planner.validate_lowering(lowering).is_err() {
                continue;
            }
            for mask in [MaskProfile::SeparateV1, MaskProfile::PackedV1] {
                for inverse in [false, true] {
                    if inverse && mask != MaskProfile::PackedV1 {
                        continue;
                    }
                    for native in [OpeningMode::Paths, OpeningMode::Multiproof] {
                        let options = ProofOptions::new(ProofCodec::Legacy, mask)
                            .with_packet_planner(planner)
                            .with_fp32_lowering(lowering)
                            .with_native_opening_mode(native)
                            .with_lookup_profile(if inverse {
                                LookupProfile::CommittedInverseV1
                            } else {
                                LookupProfile::FractionTree(mask)
                            });
                        options.validate().unwrap();
                        let plans = layouts
                            .each_ref()
                            .map(|l| Plan::from_layout_with_options(l, options).unwrap());
                        let headers =
                            std::array::from_fn(|step| header(step, &layouts[step], &plans[step]));
                        let mut events = 1; // Mandatory handoff.
                        let mut word_joins = 1;
                        for step in 0..2 {
                            events += plans[step].events.len();
                            word_joins += plans[step].joins.len();
                            for spec in &plans[step].joins {
                                let bytes = join::plan_to_bytes(&spec.plan);
                                assert!(bytes.starts_with(b"TTWJPL01"));
                                let digest = join::plan_digest(&spec.plan).unwrap();
                                // WordJoin plan hashing and challenge seeding
                                // share DOMAIN. The former appends TTWJPL01;
                                // the latter appends this fixed public digest.
                                // Digest excludes every private/endpoint/root
                                // value, so this test covers arbitrary roots.
                                assert!(!digest.starts_with(b"TTWJPL01"));
                                unique_schedules.insert(digest);
                            }
                            // Fixed-size tag/index after two fixed-size hashes
                            // is injective for every valid Header/Plan digest.
                            // Check the complete current public event schedule
                            // without repeatedly hashing synthetic headers.
                            let mut suffixes = BTreeSet::new();
                            for &event in &plans[step].events {
                                let (tag, index) = match event {
                                    Event::Input(i) => (0u8, i),
                                    Event::WordJoin(i) => (1u8, i),
                                    Event::Arithmetic(i) => (2u8, i),
                                };
                                let mut suffix = vec![tag];
                                suffix.extend((index as u64).to_le_bytes());
                                assert!(suffixes.insert(suffix));
                            }
                            let mut contexts = BTreeSet::new();
                            for event in [
                                Event::Input(0),
                                Event::Input(1),
                                Event::WordJoin(0),
                                Event::Arithmetic(0),
                            ] {
                                assert!(
                                    contexts.insert(
                                        package::event_context(&headers[step], &plans[step], event)
                                            .unwrap()
                                    )
                                );
                            }
                            let compact = ProofOptions {
                                codec: ProofCodec::Compact,
                                ..options
                            };
                            assert_eq!(plans[step].options(ProofCodec::Compact), compact);
                            assert_eq!(
                                Plan::from_layout_with_options(&layouts[step], compact)
                                    .unwrap()
                                    .digest(),
                                plans[step].digest()
                            );
                        }
                        let handoff = carried::carry_plan().unwrap();
                        assert_eq!((handoff.slots.len(), handoff.pairs.len()), (28, 26_982));
                        assert!(
                            !join::plan_digest(&handoff)
                                .unwrap()
                                .starts_with(b"TTWJPL01")
                        );
                        unique_schedules.insert(join::plan_digest(&handoff).unwrap());
                        assert_eq!(events, 434);
                        assert_eq!(word_joins, 34);
                        // Both headers bind the handoff; no receipt grants it.
                        let carry_statement = carried::carry_statement(&headers).unwrap();
                        assert_eq!(carry_statement.roots.len(), 28);
                        assert_ne!(
                            package::event_context(&headers[0], &plans[0], Event::Arithmetic(0))
                                .unwrap(),
                            package::event_context(&headers[1], &plans[1], Event::Arithmetic(0))
                                .unwrap()
                        );
                        profile_checks += 1;
                    }
                }
            }
        }
    }
    assert_eq!(profile_checks, 18); // Codec is checked as a compatible transport.
    eprintln!(
        "public prefix audit: profiles={profile_checks}, unique_wordjoin_schedules={}, events_per_chain=434, wordjoins_per_chain=34",
        unique_schedules.len()
    );
}
