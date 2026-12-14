//! Genuine indexed lookup across native message rows. Public counts have rank
//! greater than one, so the weighted-inverse relation is essential here.
use ark_ff::{One, Zero};
use zkml_proto::{
    adamw::adamw_committed_inverse_wire_logup as producer,
    adamw_native_private_pcs::{FreshCommitment, ProverBackend},
    goldilocks::Goldilocks as B,
};
use zkml_reduction::{
    adamw::adamw_committed_inverse_wire_logup as shared,
    adamw_native_private_pcs::{self as pcs, OpeningMode},
    adamw_pcs_wire::PcsEncoding,
};

#[test]
#[ignore = "genuine multirow committed-inverse lookup; execute explicitly and serially"]
fn genuine_indexed_inverse_with_nonseparable_multirow_reference_counts() {
    const WIRES: usize = 32_769;
    const PADDED: usize = 65_536;
    const COLUMNS: usize = 16_384;
    let witness = (0..WIRES)
        .map(|i| B::from(i as u64 + 11))
        .collect::<Vec<_>>();
    let reads = vec![0usize, 16_383, 16_384, 32_768];
    let operands = reads.iter().map(|&id| witness[id]).collect::<Vec<_>>();
    assert!(operands.windows(2).all(|p| p[0] != p[1]));

    for mode in [OpeningMode::Paths, OpeningMode::Multiproof] {
        // Keep these original allocations/counters throughout the whole case.
        let source = FreshCommitment::commit(&witness).unwrap();
        let operand = FreshCommitment::commit(&operands).unwrap();
        let statement = shared::Statement {
            wires: WIRES,
            reads: reads.clone(),
            witness: source.public_root(),
            operands: operand.public_root(),
            context: b"approved-indexed-inverse-multirow-v1".to_vec(),
        };
        assert_eq!(shared::dimensions(&statement).unwrap(), (16, 2));
        let counts = statement.reference_counts().unwrap();
        assert_eq!(counts.len(), PADDED);
        assert_eq!(counts.iter().sum::<u64>(), reads.len() as u64);
        assert!(counts[WIRES..].iter().all(|&count| count == 0));
        // A nonzero 2x2 minor across the first two logical table rows proves
        // these public weights cannot be one separable row/column functional.
        let minor = B::from(counts[0]) * B::from(counts[COLUMNS + COLUMNS - 1])
            - B::from(counts[COLUMNS - 1]) * B::from(counts[COLUMNS]);
        assert_eq!(minor, -B::one());
        assert!(!minor.is_zero());

        let mut backend = ProverBackend::new(mode);
        let proof = producer::prove_with_backend(
            &statement,
            &witness,
            &operands,
            &source,
            &operand,
            &mut backend,
        )
        .unwrap();
        assert_eq!(backend.call_count(), 5);
        let bundle = backend.finish().unwrap();
        assert_eq!(source.openings_used(), 1);
        assert_eq!(operand.openings_used(), 1);
        assert!(source.openings_used() <= pcs::MAX_NATIVE_OPENINGS);
        assert!(operand.openings_used() <= pcs::MAX_NATIVE_OPENINGS);
        assert_eq!(proof.table_variables, 16);
        assert_eq!(proof.query_variables, 2);
        let (rows, columns, _, _) = pcs::geometry(&proof.table.inverse).unwrap();
        assert!(rows > 2, "table inverse must exercise multiple native rows");
        assert_eq!(columns, COLUMNS);
        let charges = shared::opening_charges(&statement, &proof).unwrap();
        assert_eq!(charges.iter().map(|(_, count)| *count).sum::<usize>(), 10);
        assert!(
            charges
                .iter()
                .all(|(_, count)| *count <= pcs::MAX_NATIVE_OPENINGS)
        );
        for root in [
            &proof.query.inverse,
            &proof.query.mask,
            &proof.table.inverse,
            &proof.table.mask,
        ] {
            assert_eq!(
                charges
                    .iter()
                    .find(|(r, _)| r.commitment.root == root.commitment.root)
                    .unwrap()
                    .1,
                2
            );
        }

        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            let encoded = shared::to_bytes(&proof, encoding);
            let decoded = shared::from_bytes(&encoded, encoding).unwrap();
            assert_eq!(shared::to_bytes(&decoded, encoding), encoded);
            let mut verifier = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            shared::verify_with_backend(&statement, &decoded, &mut verifier).unwrap();
            verifier.finish().unwrap();
            assert_eq!(
                source.openings_used(),
                1,
                "verification cannot reset/spend live source state"
            );
            assert_eq!(operand.openings_used(), 1);
        }
    }
}
