//! Genuine composed inverse/native-multiproof coverage, not a training proof.
use ark_ff::{One, Zero};
use zkml_proto::{
    adamw::adamw_committed_inverse_logup as prover,
    adamw_native_private_pcs::FreshCommitment,
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
};
use zkml_reduction::{
    adamw::adamw_committed_inverse_logup::{self as inverse, multiproof as multi},
    adamw_pcs_wire::PcsEncoding,
};
#[test]
#[ignore = "small genuine combined proofs; run sequentially with other proving jobs stopped"]
fn genuine_inverse_native_multiproof_adapter_preserves_relation_and_rejects_mutations() {
    for values in [
        vec![B::from(255u64)],
        vec![B::from(3u64), B::from(17u64), B::from(255u64), B::zero()],
    ] {
        let state = FreshCommitment::commit(&values).unwrap();
        let st = inverse::Statement {
            queries: values.len(),
            query_root: state.public_root(),
            context: b"bounded-inverse-native-multiproof-v1".to_vec(),
        };
        let p = prover::prove(&st, &values, &state).unwrap();
        inverse::verify(&st, &p).unwrap();
        let before = state.openings_used();
        let p = multi::from_legacy(&st, p).unwrap();
        assert_eq!(before, 1);
        assert_eq!(state.openings_used(), before);
        for opening in [
            &p.inner.mask_sum_open,
            &p.inner.terminal_open,
            &p.inner.balance_open,
        ] {
            assert!(opening.responses.iter().flat_map(|r| &r.queries).all(|q| {
                q.original_path.is_empty() && q.mask_path.is_empty() && q.code_blind_path.is_empty()
            }));
        }
        assert_eq!(
            multi::opening_charges(&st, &p)
                .unwrap()
                .iter()
                .map(|x| x.1)
                .sum::<usize>(),
            6
        );
        multi::verify(&st, &p).unwrap();
        let bytes = multi::to_bytes(&st, &p).unwrap();
        let decoded = multi::from_bytes(&st, &bytes).unwrap();
        assert_eq!(multi::to_bytes(&st, &decoded).unwrap(), bytes);
        multi::verify(&st, &decoded).unwrap();
        assert!(inverse::from_bytes(&st, &bytes, PcsEncoding::LegacyV3).is_err());
        assert!(inverse::from_bytes(&st, &bytes, PcsEncoding::CompactV4).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(multi::from_bytes(&st, &trailing).is_err());
        assert!(multi::from_bytes(&st, &bytes[..bytes.len() - 1]).is_err());
        let mut semantic = p.clone();
        semantic.inner.masked_query += E::one();
        let altered = multi::to_bytes(&st, &semantic).unwrap();
        let parsed = multi::from_bytes(&st, &altered).unwrap();
        assert!(multi::verify(&st, &parsed).is_err());
        let mut auth = p.clone();
        auth.frontiers[0][0].original[0][0] ^= 1;
        let altered = multi::to_bytes(&st, &auth).unwrap();
        let parsed = multi::from_bytes(&st, &altered).unwrap();
        assert!(multi::verify(&st, &parsed).is_err());
        let mut wrong = st.clone();
        wrong.context.push(1);
        assert!(multi::verify(&wrong, &p).is_err());
        let mut extra = p.clone();
        extra.frontiers[0][0].mask.push([0x79; 32]);
        assert!(multi::to_bytes(&st, &extra).is_err());
        assert!(multi::verify(&st, &extra).is_err());
        let mut absent = p.clone();
        absent.inner.terminal_open.responses.pop();
        assert!(multi::verify(&st, &absent).is_err());
        let mut paths = p.clone();
        paths.inner.mask_sum_open.responses[0].queries[0]
            .mask_path
            .push([0; 32]);
        assert!(multi::to_bytes(&st, &paths).is_err());
        assert!(multi::verify(&st, &paths).is_err());
        assert_eq!(state.openings_used(), before);
    }
}
