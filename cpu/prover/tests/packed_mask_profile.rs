//! Explicitly invoked genuine profile/codec controls, separate from benchmarks.
use ark_ff::{One, Zero};
use zkml_proto::{
    adamw_logup_gkr as prover,
    adamw_native_private_pcs::FreshCommitment,
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
};
use zkml_reduction::{
    adamw_logup_gkr::{self as verifier, MaskProfile, Proof},
    adamw_pcs_wire::PcsEncoding,
};
fn encode_decode(proof: &Proof, encoding: PcsEncoding) -> Proof {
    let raw = verifier::to_bytes_with_profile(proof, encoding, MaskProfile::PackedV1);
    verifier::from_bytes_with_profile(&raw, encoding, MaskProfile::PackedV1).unwrap()
}
#[test]
#[ignore = "explicit bounded real proof; run serially with other proving jobs stopped"]
fn genuine_packed_byte_profile_rejects_layout_transcript_alias_and_opening_mutations() {
    let values = [B::from(3u64), B::from(17u64), B::from(255u64), B::zero()];
    let state = FreshCommitment::commit(&values).unwrap();
    let st = verifier::Statement {
        queries: 4,
        query_root: state.public_root(),
        context: b"packed-byte-genuine-controls-v1".to_vec(),
    };
    let proof = prover::prove_with_profile(&st, &values, &state, MaskProfile::PackedV1).unwrap();
    verifier::verify_with_profile(&st, &proof, MaskProfile::PackedV1).unwrap();
    assert_eq!(state.openings_used(), 1);
    // The established entry point remains a separate-root protocol, and its
    // byte encodings agree exactly with explicitly selecting SeparateV1.
    let separate = prover::prove(&st, &values, &state).unwrap();
    verifier::verify(&st, &separate).unwrap();
    assert!(verifier::verify_with_profile(&st, &separate, MaskProfile::PackedV1).is_err());
    for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
        let bytes = verifier::to_bytes_with_pcs_encoding(&separate, encoding);
        assert_eq!(
            bytes,
            verifier::to_bytes_with_profile(&separate, encoding, MaskProfile::SeparateV1)
        );
        let old = verifier::from_bytes_with_pcs_encoding(&bytes, encoding).unwrap();
        verifier::verify(&st, &old).unwrap();
        assert!(
            verifier::from_bytes_with_profile(&bytes, encoding, MaskProfile::PackedV1).is_err()
        );
    }
    drop(separate);
    let outside_values = [B::from(256u64), B::zero(), B::zero(), B::zero()];
    let outside_state = FreshCommitment::commit(&outside_values).unwrap();
    let outside_statement = verifier::Statement {
        query_root: outside_state.public_root(),
        ..st.clone()
    };
    assert!(matches!(
        prover::prove_with_profile(
            &outside_statement,
            &outside_values,
            &outside_state,
            MaskProfile::PackedV1
        ),
        Err(verifier::Error::OutsideTable)
    ));
    let relations = 1 + proof.witness_relations.len() + proof.table_relations.len();
    for p in std::iter::once(&proof.root_relation)
        .chain(&proof.witness_relations)
        .chain(&proof.table_relations)
    {
        assert!(verifier::same_root(&p.algebra, &p.additive));
        assert_eq!(p.mask_sum_open.responses.len(), 1);
    }
    for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
        let bytes = verifier::to_bytes_with_profile(&proof, encoding, MaskProfile::PackedV1);
        let restored =
            verifier::from_bytes_with_profile(&bytes, encoding, MaskProfile::PackedV1).unwrap();
        verifier::verify_with_profile(&st, &restored, MaskProfile::PackedV1).unwrap();
        assert!(verifier::from_bytes_with_pcs_encoding(&bytes, encoding).is_err());
        assert!(verifier::verify(&st, &restored).is_err());
        let other_encoding = if encoding == PcsEncoding::LegacyV3 {
            PcsEncoding::CompactV4
        } else {
            PcsEncoding::LegacyV3
        };
        assert!(
            verifier::from_bytes_with_profile(&bytes, other_encoding, MaskProfile::PackedV1)
                .is_err()
        );
        let marker = bytes.windows(8).position(|x| x == b"GKRPMK01").unwrap();
        for offset in [0, 8, 16, 24, 32] {
            let mut bad = bytes.clone();
            bad[marker + offset] ^= 1;
            assert!(
                verifier::from_bytes_with_profile(&bad, encoding, MaskProfile::PackedV1).is_err()
            );
        }
        let mut truncated = bytes;
        truncated.pop();
        assert!(
            verifier::from_bytes_with_profile(&truncated, encoding, MaskProfile::PackedV1).is_err()
        );
    }
    let mut changed_context = st.clone();
    changed_context.context.push(7);
    assert!(
        verifier::verify_with_profile(&changed_context, &proof, MaskProfile::PackedV1).is_err()
    );
    // Every semantic mutation is re-encoded canonically and successfully parsed
    // before verification, so incidental malformed syntax cannot explain refusal.
    for change in 0..9 {
        let mut bad = proof.clone();
        match change {
            0 => bad.root_relation.mask_sum += E::one(),
            1 => bad.root_relation.additive_at += E::one(),
            2 => bad.root_relation.masked_values[0] += E::one(),
            3 => bad.root_relation.sumcheck.rounds[0][0] += E::one(),
            4 => bad.root_relation.terminal_open.responses[0].queries[0].original[0] += B::one(),
            5 => {
                bad.root_relation.algebra.commitment.root[0] ^= 1;
                bad.root_relation.additive = bad.root_relation.algebra.clone();
            }
            6 => {
                bad.table_relations[0].algebra = bad.root_relation.algebra.clone();
                bad.table_relations[0].additive = bad.root_relation.algebra.clone();
            }
            7 => {
                bad.root_relation.algebra = st.query_root.clone();
                bad.root_relation.additive = st.query_root.clone();
            }
            8 => bad.leaf_open.responses[0].queries[0].code_blind += E::one(),
            _ => unreachable!(),
        }
        let bad = encode_decode(&bad, PcsEncoding::CompactV4);
        assert!(
            verifier::verify_with_profile(&st, &bad, MaskProfile::PackedV1).is_err(),
            "mutation{change}"
        );
    }
    let mut bad = proof.clone();
    bad.root_relation.additive = st.query_root.clone();
    assert!(verifier::verify_with_profile(&st, &bad, MaskProfile::PackedV1).is_err());
    let mut bad = proof.clone();
    bad.root_relation.mask_sum_open.responses.clear();
    assert!(verifier::verify_with_profile(&st, &bad, MaskProfile::PackedV1).is_err());
    let mut bad = proof.clone();
    let duplicate = bad.root_relation.mask_sum_open.responses[0].clone();
    bad.root_relation.mask_sum_open.responses.push(duplicate);
    assert!(verifier::verify_with_profile(&st, &bad, MaskProfile::PackedV1).is_err());
    // The fresh-state native counter enforces five; packed relations assert their
    // own single helper receives exactly two physical occurrences during proving.
    assert_eq!(
        zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS,
        5
    );
    eprintln!(
        "genuine packedbyte:relations={relations},semantic_mutations=9,profile=packed-v1,no_training_step=true"
    );
}
