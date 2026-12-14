//! Genuine native opening test, explicitly opt-in to keep proof jobs serial.
use ark_ff::One;
use zkml_proto::{
    adamw_native_private_pcs::{self as prover, FreshCommitment},
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
};
use zkml_reduction::{
    adamw_native_private_pcs::{self as native, multiproof},
    adamw_pcs_wire as wire,
    transcript::Transcript,
};
const LABEL: &[u8] = b"genuine-native-multiproof-regression-v1";
#[test]
#[ignore = "genuine opening; run serially with other proof jobs stopped"]
fn genuine_native_multiproof_keeps_same_statement_lifetime_and_rejects_tampering() {
    let state =
        FreshCommitment::commit(&(1..=64).map(|i| B::from(i as u64)).collect::<Vec<_>>()).unwrap();
    let root = state.public_root();
    let form = native::mle_functional(
        &root,
        &(0..root.variables)
            .map(|i| E::new(B::from((i + 2) as u64), B::from((i + 3) as u64)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let (claim, proof) = prover::prove(
        &[&state],
        &[form.clone()],
        b"joint-hidden-message",
        &mut Transcript::new(LABEL),
    )
    .unwrap();
    assert_eq!(state.openings_used(), 1);
    let roots = vec![root];
    let forms = vec![form];
    let m = multiproof::from_legacy(&roots, &proof).unwrap();
    let bytes = multiproof::to_bytes(&roots, &m).unwrap();
    let restored = multiproof::from_bytes(&roots, &bytes).unwrap();
    let mut old = Transcript::new(LABEL);
    let mut new = Transcript::new(LABEL);
    native::verify(
        &roots,
        &forms,
        claim,
        b"joint-hidden-message",
        &proof,
        &mut old,
    )
    .unwrap();
    let stats = multiproof::verify_with_stats(
        &roots,
        &forms,
        claim,
        b"joint-hidden-message",
        &restored,
        &mut new,
    )
    .unwrap();
    assert_eq!(
        zkml_reduction::goldilocks::challenge_goldilocks2(&mut old),
        zkml_reduction::goldilocks::challenge_goldilocks2(&mut new)
    );
    assert_eq!(state.openings_used(), 1);
    assert_eq!(stats.query_occurrences, native::QUERIES);
    assert!(stats.parent_hashes < 3 * native::QUERIES * 15);
    for encoding in [wire::PcsEncoding::LegacyV3, wire::PcsEncoding::CompactV4] {
        let data = wire::joint_to_bytes_with_encoding(&proof, encoding);
        assert!(multiproof::from_bytes(&roots, &data).is_err())
    }
    assert!(wire::joint_from_bytes(&bytes, 1).is_err());
    assert!(wire::joint_from_compact_bytes(&bytes, 1).is_err());
    for mode in 0..8 {
        let mut bad = m.clone();
        match mode {
            0 => bad.frontiers[0].original[0][0] ^= 1,
            1 => bad.frontiers[0].mask[0][0] ^= 1,
            2 => bad.frontiers[0].code_blind[0][0] ^= 1,
            3 => bad.data.responses[0].queries[0].original[0] += B::one(),
            4 => bad.data.responses[0].queries[0].mask += E::one(),
            5 => bad.data.responses[0].queries[0].code_blind_nonce[0] ^= 1,
            6 => bad.data.responses[0].code_test[0] += E::one(),
            _ => bad.data.responses[0].mask_root[0] ^= 1,
        };
        let encoded = multiproof::to_bytes(&roots, &bad).unwrap();
        let parsed = multiproof::from_bytes(&roots, &encoded).unwrap();
        assert!(
            multiproof::verify(
                &roots,
                &forms,
                claim,
                b"joint-hidden-message",
                &parsed,
                &mut Transcript::new(LABEL)
            )
            .is_err(),
            "mutation={mode}"
        );
    }
    assert!(
        multiproof::verify(
            &roots,
            &forms,
            claim + E::one(),
            b"joint-hidden-message",
            &m,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
    assert!(
        multiproof::verify(
            &roots,
            &forms,
            claim,
            b"different-context",
            &m,
            &mut Transcript::new(LABEL)
        )
        .is_err()
    );
    assert_eq!(state.openings_used(), 1);
}
