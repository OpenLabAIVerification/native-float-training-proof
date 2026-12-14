//! Genuine opening proofs exercise the compact codec without changing verification.
use ark_ff::{One, Zero};
use zkml_proto::{
    adamw_native_private_pcs::{self as prover, FreshCommitment},
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
    transcript::Transcript,
};
use zkml_reduction::{
    adamw_native_private_pcs::{self as pcs, Proof},
    adamw_pcs_wire as wire,
    proof_codec::{put_b, put_e},
};

const CONTEXT: &[u8] = b"native-compact-codec-genuine-v1";
const FS: &[u8] = b"native-compact-codec-genuine-fs-v1";

// Independent frozen v3 encoder: the compact implementation must not silently
// change legacy bytes, field order, query occurrences, nonces or path ordering.
fn legacy_oracle(proof: &Proof) -> Vec<u8> {
    let mut out = b"OP3NPJ03".to_vec();
    let length = |out: &mut Vec<u8>, n: usize| out.extend_from_slice(&(n as u64).to_le_bytes());
    length(&mut out, proof.responses.len());
    for response in &proof.responses {
        out.extend_from_slice(&response.mask_root);
        out.extend_from_slice(&response.code_blind_root);
        length(&mut out, response.blended.len());
        for &x in &response.blended {
            put_e(&mut out, x);
        }
        length(&mut out, response.code_test.len());
        for &x in &response.code_test {
            put_e(&mut out, x);
        }
        length(&mut out, response.queries.len());
        for q in &response.queries {
            length(&mut out, q.index);
            length(&mut out, q.original.len());
            for &x in &q.original {
                put_b(&mut out, x);
            }
            length(&mut out, q.original_path.len());
            for h in &q.original_path {
                out.extend_from_slice(h);
            }
            put_e(&mut out, q.mask);
            out.extend_from_slice(&q.mask_nonce);
            length(&mut out, q.mask_path.len());
            for h in &q.mask_path {
                out.extend_from_slice(h);
            }
            put_e(&mut out, q.code_blind);
            out.extend_from_slice(&q.code_blind_nonce);
            length(&mut out, q.code_blind_path.len());
            for h in &q.code_blind_path {
                out.extend_from_slice(h);
            }
        }
    }
    out
}

#[test]
fn genuine_two_root_compact_opening_preserves_legacy_bytes_and_all_verifier_checks() {
    let a = FreshCommitment::commit(&[B::from(3u64), B::from(5u64), B::from(7u64)]).unwrap();
    let large: Vec<_> = (0..1usize << (pcs::MIN_VARIABLES + 1))
        .map(|i| B::from((i % 89 + 1) as u64))
        .collect();
    let b = FreshCommitment::commit(&large).unwrap();
    let roots = [a.public_root(), b.public_root()];
    let forms = [
        pcs::coefficient_functional(&roots[0], &[E::one(), E::from(2u64), E::from(3u64)]).unwrap(),
        pcs::mle_functional(&roots[1], &vec![E::zero(); roots[1].variables]).unwrap(),
    ];
    let (claim, proof) =
        prover::prove(&[&a, &b], &forms, CONTEXT, &mut Transcript::new(FS)).unwrap();
    assert_eq!(claim, E::from(35u64));
    let legacy = wire::joint_to_bytes(&proof);
    assert_eq!(legacy, legacy_oracle(&proof));
    let compact = wire::joint_to_compact_bytes(&proof);
    assert!(compact.len() < legacy.len());
    let decoded = wire::joint_from_compact_bytes(&compact, roots.len()).unwrap();
    assert_eq!(wire::joint_to_bytes(&decoded), legacy);
    assert_eq!(
        wire::joint_legacy_encoded_len(&decoded).unwrap(),
        legacy.len()
    );
    assert_eq!(wire::joint_to_compact_bytes(&decoded), compact);
    assert_eq!(
        pcs::verify(
            &roots,
            &forms,
            claim,
            CONTEXT,
            &decoded,
            &mut Transcript::new(FS)
        ),
        Ok(())
    );
    assert_eq!(a.openings_used(), 1);
    assert_eq!(b.openings_used(), 1);
    assert!(
        pcs::verify(
            &roots,
            &forms,
            claim + E::one(),
            CONTEXT,
            &decoded,
            &mut Transcript::new(FS)
        )
        .is_err()
    );
    assert!(
        pcs::verify(
            &roots,
            &forms,
            claim,
            b"other-context",
            &decoded,
            &mut Transcript::new(FS)
        )
        .is_err()
    );

    // Re-encode each altered object canonically. Refusal must come from the
    // unchanged verifier rather than incidental malformed dictionary syntax.
    for change in 0..8 {
        let mut bad = decoded.clone();
        let r = &mut bad.responses[0];
        match change {
            0 => r.queries[0].original[0] += B::one(),
            1 => r.queries[0].mask_nonce[0] ^= 1,
            2 => r.queries[0].code_blind_nonce[0] ^= 1,
            3 => r.queries[0].mask += E::one(),
            4 => r.queries[0].code_blind += E::one(),
            5 => r.queries[0].index ^= 1,
            6 => r.queries[0].original_path[0][0] ^= 1,
            7 => r.queries[0].mask_path[0][0] ^= 1,
            _ => unreachable!(),
        }
        let bytes = wire::joint_to_compact_bytes(&bad);
        let bad = wire::joint_from_compact_bytes(&bytes, roots.len()).unwrap();
        assert!(
            pcs::verify(
                &roots,
                &forms,
                claim,
                CONTEXT,
                &bad,
                &mut Transcript::new(FS)
            )
            .is_err(),
            "tampering case {change}"
        );
    }
    assert!(!claim.is_zero());
    eprintln!(
        "genuine opening: legacy_bytes={} compact_bytes={}",
        legacy.len(),
        compact.len()
    );
}
