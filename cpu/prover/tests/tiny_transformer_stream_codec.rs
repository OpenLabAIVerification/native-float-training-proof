//! Genuine join proof through the same selected decoder used by normal streams.
//! This is a component check, not acceptance of a complete training chain.
use ark_ff::One;
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B,
    private_training::tiny_transformer_word_join as producer,
};
use zkml_reduction::private_training::{
    tiny_transformer_package::codec::ProofCodec,
    tiny_transformer_word_join::{self as join, Pair, Plan, RootSlot, Statement},
};

#[test]
fn normal_stream_join_codec_preserves_genuine_proof_and_existing_checks() {
    let left = FreshCommitment::commit(&[B::from(3u64), B::from(5u64), B::from(7u64)]).unwrap();
    let right = FreshCommitment::commit(&[B::from(9u64), B::from(3u64), B::from(5u64)]).unwrap();
    let plan = Plan {
        slots: vec![
            RootSlot {
                role: "before".into(),
                words: 3,
            },
            RootSlot {
                role: "after".into(),
                words: 3,
            },
        ],
        pairs: vec![
            Pair {
                left_slot: 0,
                left_index: 0,
                right_slot: 1,
                right_index: 1,
            },
            Pair {
                left_slot: 0,
                left_index: 1,
                right_slot: 1,
                right_index: 2,
            },
        ],
    };
    let expected = Statement::new(
        &plan,
        vec![left.public_root(), right.public_root()],
        b"normal-stream-join-codec-v1".to_vec(),
    )
    .unwrap();
    let proof = producer::prove(&plan, &expected, &[&left, &right]).unwrap();
    let legacy = ProofCodec::Legacy.encode_join(&proof);
    let compact = ProofCodec::Compact.encode_join(&proof);
    assert!(compact.len() < legacy.len());
    assert_eq!(legacy, join::proof_to_bytes(&proof));
    assert_eq!(compact, join::proof_to_compact_bytes(&proof));
    for (codec, encoded) in [
        (ProofCodec::Legacy, &legacy),
        (ProofCodec::Compact, &compact),
    ] {
        let decoded = codec.decode_join(&plan, &expected, encoded).unwrap();
        join::verify(&plan, &expected, &decoded).unwrap();
        assert_eq!(ProofCodec::Legacy.encode_join(&decoded), legacy);
        let other = if codec == ProofCodec::Legacy {
            ProofCodec::Compact
        } else {
            ProofCodec::Legacy
        };
        assert!(other.decode_join(&plan, &expected, encoded).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(codec.decode_join(&plan, &expected, &trailing).is_err());
        assert!(
            codec
                .decode_join(&plan, &expected, &encoded[..encoded.len() - 1])
                .is_err()
        );
    }
    // A canonical byte encoding never replaces the existing cryptographic check.
    let mut bad = proof.clone();
    bad.opening.responses[0].queries[0].original[0] += B::one();
    let bytes = ProofCodec::Compact.encode_join(&bad);
    let parsed = ProofCodec::Compact
        .decode_join(&plan, &expected, &bytes)
        .unwrap();
    assert!(join::verify(&plan, &expected, &parsed).is_err());
    assert_eq!(left.openings_used(), 1);
    assert_eq!(right.openings_used(), 1);
}
