//! Genuine normal JoinPacket adapter checks, not a complete training proof.
use ark_ff::One;
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    private_training::tiny_transformer_package as producer,
};
use zkml_reduction::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, OpeningMode},
    private_training::{
        argument::LookupProfile,
        fp32_graph::Fp32Lowering,
        tiny_transformer_package::codec::{ProofCodec, ProofOptions},
        tiny_transformer_word_join::{self as join, Pair, Plan, RootSlot, Statement},
    },
};

#[test]
#[ignore = "genuine native proofs; run only in the coordinated serial proof slot"]
fn registered_join_both_codecs_modes_strict_profiles_frontiers_and_lifetime_cap() {
    let plan = Plan {
        slots: vec![
            RootSlot {
                role: "parent".into(),
                words: 3,
            },
            RootSlot {
                role: "copy".into(),
                words: 3,
            },
        ],
        pairs: (0..3)
            .map(|i| Pair {
                left_slot: 0,
                left_index: i,
                right_slot: 1,
                right_index: i,
            })
            .collect(),
    };
    let values = [B::from(5u64), B::from(8u64), B::from(13u64)];
    for mode in [OpeningMode::Paths, OpeningMode::Multiproof] {
        let options = ProofOptions::new(ProofCodec::Legacy, MaskProfile::PackedV1)
            .with_fp32_lowering(Fp32Lowering::SharedDecodeV1)
            .with_lookup_profile(LookupProfile::CommittedInverseV1)
            .with_native_opening_mode(mode);
        let parent = FreshCommitment::commit(&values).unwrap();
        let child = FreshCommitment::commit(&values).unwrap();
        let expected = Statement::new(
            &plan,
            vec![parent.public_root(), child.public_root()],
            options.bind_context(b"approved-registered-join-v1"),
        )
        .unwrap();
        let packet =
            producer::prove_join_packet_with_options(&plan, &expected, &[&parent, &child], options)
                .unwrap();
        assert_eq!((parent.openings_used(), child.openings_used()), (1, 1));
        assert_eq!(
            packet.native_frontiers.calls.len(),
            usize::from(mode == OpeningMode::Multiproof)
        );
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let selected = ProofOptions { codec, ..options };
            let bytes = selected.encode_join(&packet).unwrap();
            let parsed = selected.decode_join(&plan, &expected, &bytes).unwrap();
            selected.verify_join(&plan, &expected, &parsed).unwrap();
            assert_eq!(selected.encode_join(&parsed).unwrap(), bytes);
            let wrong_codec = ProofOptions {
                codec: if codec == ProofCodec::Legacy {
                    ProofCodec::Compact
                } else {
                    ProofCodec::Legacy
                },
                ..selected
            };
            assert!(wrong_codec.decode_join(&plan, &expected, &bytes).is_err());
            let wrong_mode = selected.with_native_opening_mode(if mode == OpeningMode::Paths {
                OpeningMode::Multiproof
            } else {
                OpeningMode::Paths
            });
            assert!(wrong_mode.decode_join(&plan, &expected, &bytes).is_err());
            assert!(wrong_mode.verify_join(&plan, &expected, &parsed).is_err());
            assert!(
                selected
                    .decode_join(&plan, &expected, &bytes[..bytes.len() - 1])
                    .is_err()
            );
            let mut extra = bytes.clone();
            extra.push(0);
            assert!(selected.decode_join(&plan, &expected, &extra).is_err());
            let mut changed = expected.clone();
            changed.context.push(0);
            assert!(selected.verify_join(&plan, &changed, &parsed).is_err());
            let wrong_profile =
                selected.with_lookup_profile(LookupProfile::FractionTree(MaskProfile::PackedV1));
            let changed = Statement::new(
                &plan,
                expected.roots.clone(),
                wrong_profile.bind_context(b"approved-registered-join-v1"),
            )
            .unwrap();
            assert!(wrong_profile.verify_join(&plan, &changed, &parsed).is_err());
            let mut changed = parsed.clone();
            changed.data.opening.responses[0].queries[0].mask_nonce[0] ^= 1;
            let changed = selected
                .decode_join(&plan, &expected, &selected.encode_join(&changed).unwrap())
                .unwrap();
            assert!(selected.verify_join(&plan, &expected, &changed).is_err());
            if mode == OpeningMode::Multiproof {
                assert!(
                    parsed
                        .data
                        .opening
                        .responses
                        .iter()
                        .flat_map(|r| &r.queries)
                        .all(|q| q.original_path.is_empty()
                            && q.mask_path.is_empty()
                            && q.code_blind_path.is_empty())
                );
                let mut changed = parsed.clone();
                changed.native_frontiers.calls[0][0].original[0][0] ^= 1;
                let changed = selected
                    .decode_join(&plan, &expected, &selected.encode_join(&changed).unwrap())
                    .unwrap();
                assert!(selected.verify_join(&plan, &expected, &changed).is_err());
                let mut missing = parsed.clone();
                missing.native_frontiers.calls.clear();
                let missing = selected
                    .decode_join(&plan, &expected, &selected.encode_join(&missing).unwrap())
                    .unwrap();
                assert!(selected.verify_join(&plan, &expected, &missing).is_err());
                let mut unused = parsed.clone();
                unused
                    .native_frontiers
                    .calls
                    .push(unused.native_frontiers.calls[0].clone());
                assert!(selected.encode_join(&unused).is_err());
                assert!(selected.verify_join(&plan, &expected, &unused).is_err());
            }
        }
        let mut bad_values = values;
        bad_values[1] += B::one();
        let bad = FreshCommitment::commit(&bad_values).unwrap();
        let false_expected = Statement::new(
            &plan,
            vec![parent.public_root(), bad.public_root()],
            expected.context.clone(),
        )
        .unwrap();
        assert!(
            producer::prove_join_packet_with_options(
                &plan,
                &false_expected,
                &[&parent, &bad],
                options
            )
            .is_err()
        );
        assert_eq!((parent.openings_used(), bad.openings_used()), (2, 1));
        while parent.openings_used() < pcs::MAX_NATIVE_OPENINGS {
            producer::prove_join_packet_with_options(&plan, &expected, &[&parent, &child], options)
                .unwrap();
        }
        let before = child.openings_used();
        assert!(
            producer::prove_join_packet_with_options(&plan, &expected, &[&parent, &child], options)
                .is_err()
        );
        assert_eq!(parent.openings_used(), pcs::MAX_NATIVE_OPENINGS);
        assert_eq!(child.openings_used(), before);
        println!(
            "registered_join_mode={mode:?} codecs=2 root_count=2 pairs=3 native_cap=5 whole_training_verified=false"
        );
    }
}
