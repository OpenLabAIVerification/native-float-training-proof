//! Terminal-specific byte lookup regression with genuine native commitments.
//!
//! A query256 and frequency0=1 are deliberately inconsistent. The inverse1/alpha
//! makes the later joint balance valid. A sumcheck constructed for query0 must
//! still be rejected when its terminal authenticates the actual query256.
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::rand::{SeedableRng, rngs::StdRng};
use zkml_proto::{
    adamw::adamw_committed_inverse_logup as producer,
    adamw_native_private_pcs::{FreshCommitment, ProverBackend},
    adamw_native_private_sumcheck::{AdditiveMask, prove_folded},
    goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift},
};
use zkml_reduction::{
    adamw::adamw_committed_inverse_logup as inverse,
    adamw_gkr_encoding::extension_coefficients,
    adamw_gkr_masking as masking, adamw_logup_gkr as old,
    adamw_native_private_pcs::{self as pcs, OpeningMode},
    adamw_native_sumcheck::{Parameters, Proof as SumcheckProof},
    adamw_pcs_wire::PcsEncoding,
    goldilocks::eq_eval,
};

fn extension_commitment(values: &[E]) -> FreshCommitment {
    let packed = extension_coefficients::pack(values, 1 << (pcs::MIN_VARIABLES - 1)).unwrap();
    FreshCommitment::commit(&packed).unwrap()
}
fn coefficient(a: &[E], offset: usize, x: E) -> E {
    a[3 * offset] + x * (a[3 * offset + 1] + x * a[3 * offset + 2])
}
fn statement(source: &FreshCommitment) -> inverse::Statement {
    inverse::Statement {
        queries: 1,
        query_root: source.public_root(),
        context: b"byte-terminal-equation-regression-v1".to_vec(),
    }
}

#[test]
fn byte_terminal_honest_control_uses_complete_native_authentication() {
    let values = [B::from(255u64)];
    let source = FreshCommitment::commit(&values).unwrap();
    let statement = statement(&source);
    let mut prover = ProverBackend::new(OpeningMode::Multiproof);
    let proof = producer::prove_with_backend(&statement, &values, &source, &mut prover).unwrap();
    let bundle = prover.finish().unwrap();
    let mut verifier = pcs::VerifierBackend::new(OpeningMode::Multiproof, &bundle).unwrap();
    inverse::verify_with_backend(&statement, &proof, &mut verifier).unwrap();
    verifier.finish().unwrap();
    assert_eq!(source.openings_used(), 1);
}

#[test]
fn byte_terminal_equation_rejects_coherent_out_of_table_query() {
    for mode in [OpeningMode::Paths, OpeningMode::Multiproof] {
        // Public invalid values only; no training capture or private fixture.
        let query = B::from(256u64);
        let source = FreshCommitment::commit(&[query]).unwrap();
        let statement = statement(&source);
        let mut frequencies = vec![B::zero(); old::TABLE_SIZE];
        frequencies[0] = B::one();
        let multiplicities = FreshCommitment::commit(&frequencies).unwrap();
        let (mut transcript, alpha) =
            inverse::seed(&statement, &multiplicities.public_root()).unwrap();
        assert!(!alpha.c1.is_zero());
        let false_inverse = alpha.inverse().unwrap();
        assert_ne!(false_inverse, (alpha - lift(query)).inverse().unwrap());
        let inverses = extension_commitment(&[false_inverse]);
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).unwrap();
        let mut rng = StdRng::from_seed(seed);
        let n = inverse::variables(&statement).unwrap();
        assert_eq!(n, 1);
        let algebra = (0..inverse::ALGEBRA_COEFFICIENTS)
            .map(|_| E::rand(&mut rng))
            .collect::<Vec<_>>();
        let additive = AdditiveMask {
            constant: E::rand(&mut rng),
            coefficients: (0..n)
                .map(|_| (0..=inverse::DEGREE).map(|_| E::rand(&mut rng)).collect())
                .collect(),
        };
        let coefficients = algebra
            .iter()
            .copied()
            .chain(std::iter::once(additive.constant))
            .chain(additive.coefficients.iter().flatten().copied())
            .collect::<Vec<_>>();
        assert_eq!(coefficients.len(), inverse::coefficient_count(n).unwrap());
        let mask = extension_commitment(&coefficients);
        let empty = || pcs::Proof { responses: vec![] };
        let mut proof = inverse::Proof {
            multiplicities: multiplicities.public_root(),
            inverses: inverses.public_root(),
            mask: mask.public_root(),
            mask_sum: E::zero(),
            mask_sum_open: empty(),
            sumcheck: SumcheckProof { rounds: vec![] },
            masked_query: E::zero(),
            masked_inverse: E::zero(),
            additive_at: E::zero(),
            terminal_open: empty(),
            balance_open: empty(),
        };
        let tau = inverse::inverse_challenges(&statement, &proof, &mut transcript).unwrap();
        let mut backend = ProverBackend::new(mode);
        let (mask_sum, mask_sum_open) = backend
            .open(
                &[&mask],
                &[inverse::mask_cube_form(&statement, &proof).unwrap()],
                inverse::MASK_SUM_CONTEXT,
                &mut transcript,
            )
            .unwrap();
        assert_eq!(mask_sum, additive.boolean_cube_sum().unwrap());
        proof.mask_sum = mask_sum;
        proof.mask_sum_open = mask_sum_open;
        let rho = masking::nonzero_challenge(&mut transcript);
        let scaled = AdditiveMask {
            constant: additive.constant * rho,
            coefficients: additive
                .coefficients
                .iter()
                .map(|row| row.iter().map(|value| *value * rho).collect())
                .collect(),
        };
        // The public folded prover gives an ordinary sumcheck with a valid
        // Boolean sum. The production verifier must connect it to actual256.
        let (sumcheck, terminal) = prove_folded(
            rho * mask_sum,
            Parameters {
                variables: n,
                degree: inverse::DEGREE,
            },
            inverse::SUMCHECK_CONTEXT,
            &mut transcript,
            vec![vec![E::zero(); 2], vec![false_inverse; 2], eq_weights(&tau)],
            &scaled,
            |values, x, _| {
                let q = values[0] + masking::z(x) * coefficient(&algebra, 0, x);
                let h = values[1] + masking::z(x) * coefficient(&algebra, 1, x);
                values[2] * ((alpha - q) * h - E::one())
            },
        )
        .unwrap();
        assert!(!masking::z(terminal.point[0]).is_zero());
        proof.sumcheck = sumcheck;
        proof.masked_query = lift(query)
            + masking::z(terminal.point[0]) * coefficient(&algebra, 0, terminal.point[0]);
        proof.masked_inverse = false_inverse
            + masking::z(terminal.point[0]) * coefficient(&algebra, 1, terminal.point[0]);
        proof.additive_at = additive.evaluate(&terminal.point).unwrap();
        assert_ne!(
            terminal.value,
            eq_eval(&tau, &terminal.point)
                * ((alpha - proof.masked_query) * proof.masked_inverse - E::one())
                + rho * proof.additive_at,
            "instance must exercise the terminal equation"
        );
        inverse::absorb_terminals(&proof, &mut transcript);
        let k = masking::nonzero_challenge(&mut transcript);
        let (_, forms) = inverse::terminal_forms(&statement, &proof, &terminal.point, k).unwrap();
        let (claim, terminal_open) = backend
            .open(
                &[&source, &inverses, &mask],
                &forms,
                inverse::TERMINAL_CONTEXT,
                &mut transcript,
            )
            .unwrap();
        assert_eq!(claim, inverse::terminal_claim(&proof, k));
        proof.terminal_open = terminal_open;
        let (_, forms) = inverse::balance_forms(&statement, &proof, alpha).unwrap();
        let (balance, balance_open) = backend
            .open(
                &[&inverses, &multiplicities],
                &forms,
                inverse::BALANCE_CONTEXT,
                &mut transcript,
            )
            .unwrap();
        assert!(
            balance.is_zero(),
            "later balance authentication must be valid"
        );
        proof.balance_open = balance_open;
        assert_eq!(backend.call_count(), 3);
        let bundle = backend.finish().unwrap();
        inverse::validate_inventory(&statement, &proof).unwrap();
        assert_eq!(source.openings_used(), 1);
        assert_eq!(multiplicities.openings_used(), 1);
        assert_eq!(inverses.openings_used(), 2);
        assert_eq!(mask.openings_used(), 2);
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            let encoded = inverse::to_bytes(&proof, encoding);
            let decoded = inverse::from_bytes(&statement, &encoded, encoding).unwrap();
            assert_eq!(inverse::to_bytes(&decoded, encoding), encoded);
            let mut verifier = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            let result = inverse::verify_with_backend(&statement, &decoded, &mut verifier);
            // Under deletion of only the terminal equation, this finishes all
            // genuine openings and the exact Error::Terminal assertion fails.
            if result.is_ok() {
                verifier.finish().unwrap();
            }
            assert_eq!(result, Err(inverse::Error::Terminal));
        }
        assert_eq!(
            source.openings_used(),
            1,
            "verification spends no prover openings"
        );
    }
}
