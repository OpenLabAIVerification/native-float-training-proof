//! Experimental committed-inverse byte LogUp prover. This does not replace the
//! approved fraction-tree profile or claim whole-step/chain acceptance.
pub use crate::adamw_native_private_sumcheck::inverse::InverseProverExecution;
use crate::{
    adamw_native_private_pcs::{self as native, FreshCommitment},
    adamw_native_private_sumcheck::{AdditiveMask, inverse::prove_byte_inverse_folded},
    goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift},
};
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use shared::{Error, Proof, Statement};
use zkml_reduction::{
    adamw::adamw_committed_inverse_logup as shared, adamw_gkr_encoding::extension_coefficients,
    adamw_gkr_masking as masking, adamw_logup_gkr as old, adamw_native_private_pcs as pcs,
    adamw_native_sumcheck::Parameters,
};

fn entropy() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
fn commit_extension(v: &[E], backend: &native::ProverBackend) -> Result<FreshCommitment, Error> {
    let values =
        extension_coefficients::pack(v, 1 << (pcs::MIN_VARIABLES - 1)).map_err(|_| Error::Shape)?;
    backend.commit(&values).map_err(|_| Error::Commitment)
}
fn fresh_mask(n: usize, rng: &mut impl ark_std::rand::Rng) -> AdditiveMask {
    AdditiveMask {
        constant: E::rand(rng),
        coefficients: (0..n)
            .map(|_| (0..=shared::DEGREE).map(|_| E::rand(rng)).collect())
            .collect(),
    }
}
fn scaled(g: &AdditiveMask, rho: E) -> AdditiveMask {
    AdditiveMask {
        constant: g.constant * rho,
        coefficients: g
            .coefficients
            .iter()
            .map(|v| v.iter().map(|x| *x * rho).collect())
            .collect(),
    }
}
fn coefficient(a: &[E], slot: usize, x: E) -> E {
    a[slot * 3] + x * (a[slot * 3 + 1] + x * a[slot * 3 + 2])
}
fn open_error(e: pcs::Error) -> Error {
    if e == pcs::Error::OpeningBudget {
        Error::OpeningBudget
    } else {
        Error::Commitment
    }
}
/// The source commitment remains the exact caller-owned allocation/counter.
/// Each call spends one native source opening; other enclosing uses must share
/// the same existing lifetime, not reconstruct a commitment from its root.
pub fn prove(st: &Statement, values: &[B], state: &FreshCommitment) -> Result<Proof, Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let proof = prove_with_backend(st, values, state, &mut backend)?;
    backend.finish().map_err(open_error)?;
    Ok(proof)
}
pub fn prove_with_backend(
    st: &Statement,
    values: &[B],
    state: &FreshCommitment,
    backend: &mut native::ProverBackend,
) -> Result<Proof, Error> {
    prove_with_backend_and_execution(st, values, state, backend, InverseProverExecution::Prepared)
}
/// Prover-only execution selection for matched runs in the same executable.
/// Roots, fresh entropy, transcript ordering and the proof format are unchanged.
pub fn prove_with_backend_and_execution(
    st: &Statement,
    values: &[B],
    state: &FreshCommitment,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<Proof, Error> {
    if values
        .iter()
        .any(|v| v.into_bigint().as_ref()[0] >= old::TABLE_SIZE as u64)
    {
        return Err(Error::OutsideTable);
    }
    let mut multiplicities = vec![B::zero(); old::TABLE_SIZE];
    for value in values {
        multiplicities[value.into_bigint().as_ref()[0] as usize] += B::one()
    }
    construct_with_backend(st, values, state, &multiplicities, true, backend, execution)
        .map(|(p, _)| p)
}
fn construct(
    st: &Statement,
    values: &[B],
    state: &FreshCommitment,
    multiplicities: &[B],
    require_zero_balance: bool,
) -> Result<(Proof, E), Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result = construct_with_backend(
        st,
        values,
        state,
        multiplicities,
        require_zero_balance,
        &mut backend,
        InverseProverExecution::Prepared,
    )?;
    backend.finish().map_err(open_error)?;
    Ok(result)
}
fn construct_with_backend(
    st: &Statement,
    values: &[B],
    state: &FreshCommitment,
    multiplicities: &[B],
    require_zero_balance: bool,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<(Proof, E), Error> {
    let n = shared::variables(st)?;
    let logical = shared::logical_variables(st)?;
    if values.len() != st.queries
        || multiplicities.len() != old::TABLE_SIZE
        || !old::same_root(&state.public_root(), &st.query_root)
    {
        return Err(Error::Shape);
    }
    let source_before = state.openings_used();
    if source_before >= pcs::MAX_NATIVE_OPENINGS {
        return Err(Error::OpeningBudget);
    }
    // Frequency commitment is fixed BEFORE alpha; inverse and mask allocations
    // are fixed AFTER alpha but BEFORE tau. No challenge grinding fallback.
    let mult = backend
        .commit(multiplicities)
        .map_err(|_| Error::Commitment)?;
    let (mut t, alpha) = shared::seed(st, &mult.public_root())?;
    let mut iv = values.iter().map(|x| alpha - lift(*x)).collect::<Vec<_>>();
    shared::invert_nonzero(&mut iv)?;
    let inverse = commit_extension(&iv, backend)?;
    let mut rng = entropy()?;
    let a = (0..shared::ALGEBRA_COEFFICIENTS)
        .map(|_| E::rand(&mut rng))
        .collect::<Vec<_>>();
    let g = fresh_mask(n, &mut rng);
    let coefs = a
        .iter()
        .copied()
        .chain(std::iter::once(g.constant))
        .chain(g.coefficients.iter().flatten().copied())
        .collect::<Vec<_>>();
    if coefs.len() != shared::coefficient_count(n)? {
        return Err(Error::Shape);
    }
    let mask = commit_extension(&coefs, backend)?;
    let empty = || pcs::Proof { responses: vec![] };
    let mut p = Proof {
        multiplicities: mult.public_root(),
        inverses: inverse.public_root(),
        mask: mask.public_root(),
        mask_sum: E::zero(),
        mask_sum_open: empty(),
        sumcheck: zkml_reduction::adamw_native_sumcheck::Proof { rounds: vec![] },
        masked_query: E::zero(),
        masked_inverse: E::zero(),
        additive_at: E::zero(),
        terminal_open: empty(),
        balance_open: empty(),
    };
    let tau = shared::inverse_challenges(st, &p, &mut t)?;
    let (sum, sum_open) = backend
        .open(
            &[&mask],
            &[shared::mask_cube_form(st, &p)?],
            shared::MASK_SUM_CONTEXT,
            &mut t,
        )
        .map_err(open_error)?;
    if sum != g.boolean_cube_sum().map_err(|_| Error::Sumcheck)? {
        return Err(Error::Terminal);
    }
    p.mask_sum = sum;
    p.mask_sum_open = sum_open;
    let rho = masking::nonzero_challenge(&mut t);
    let mut queries = values.iter().copied().map(lift).collect::<Vec<_>>();
    let mut inverses = iv.clone();
    if logical == 0 {
        queries.push(queries[0]);
        inverses.push(inverses[0]);
    }
    let tables = vec![queries.clone(), inverses.clone(), eq_weights(&tau)];
    let (proof, out) = prove_byte_inverse_folded(
        execution,
        rho * sum,
        Parameters {
            variables: n,
            degree: shared::DEGREE,
        },
        shared::SUMCHECK_CONTEXT,
        &mut t,
        tables,
        &scaled(&g, rho),
        alpha,
        &a,
    )
    .map_err(|_| Error::Sumcheck)?;
    if masking::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    p.sumcheck = proof;
    p.masked_query = crate::sumcheck_ext::eval_ext_mle(&queries, &out.point)
        + masking::z(out.point[0]) * coefficient(&a, 0, out.point[0]);
    p.masked_inverse = crate::sumcheck_ext::eval_ext_mle(&inverses, &out.point)
        + masking::z(out.point[0]) * coefficient(&a, 1, out.point[0]);
    p.additive_at = g.evaluate(&out.point).map_err(|_| Error::Sumcheck)?;
    shared::absorb_terminals(&p, &mut t);
    let k = masking::nonzero_challenge(&mut t);
    let (_, forms) = shared::terminal_forms(st, &p, &out.point, k)?;
    let (claim, opening) = backend
        .open(
            &[state, &inverse, &mask],
            &forms,
            shared::TERMINAL_CONTEXT,
            &mut t,
        )
        .map_err(open_error)?;
    if claim != shared::terminal_claim(&p, k) {
        return Err(Error::Terminal);
    }
    p.terminal_open = opening;
    let (_, forms) = shared::balance_forms(st, &p, alpha)?;
    let (balance, balance_open) = backend
        .open(&[&inverse, &mult], &forms, shared::BALANCE_CONTEXT, &mut t)
        .map_err(open_error)?;
    if require_zero_balance && !balance.is_zero() {
        return Err(Error::BalanceOpening);
    }
    p.balance_open = balance_open;
    if state.openings_used() != source_before + 1
        || inverse.openings_used() != 2
        || mult.openings_used() != 1
        || mask.openings_used() != 2
    {
        return Err(Error::OpeningBudget);
    }
    shared::validate_inventory(st, &p)?;
    Ok((p, balance))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::adamw_pcs_wire::PcsEncoding;
    fn statement(values: &[B], state: &FreshCommitment) -> Statement {
        Statement {
            queries: values.len(),
            query_root: state.public_root(),
            context: b"bounded-committed-inverse-adversarial-v1".to_vec(),
        }
    }
    #[test]
    fn inverse_prover_rejects_nonbyte_queries_without_spending_source() {
        let state = FreshCommitment::commit(&[B::from(256u64)]).unwrap();
        let st = statement(&[B::from(256u64)], &state);
        assert!(matches!(
            prove(&st, &[B::from(256u64)], &state),
            Err(Error::OutsideTable)
        ));
        assert_eq!(state.openings_used(), 0);
    }
    #[test]
    #[ignore = "bounded genuine inverse proofs; run sequentially with other proof jobs stopped"]
    fn genuine_committed_inverse_proof_rejects_coherent_false_membership_and_tampering() {
        // N=1 exercises the fixed dummy variable; N=4 matches the old PackedV1 pilot.
        for values in [
            vec![B::from(255u64)],
            vec![B::from(3u64), B::from(17u64), B::from(255u64), B::zero()],
        ] {
            let state = FreshCommitment::commit(&values).unwrap();
            let st = statement(&values, &state);
            let p = prove(&st, &values, &state).unwrap();
            shared::verify(&st, &p).unwrap();
            assert_eq!(state.openings_used(), 1);
            assert_eq!(
                shared::opening_charges(&st, &p)
                    .unwrap()
                    .iter()
                    .map(|x| x.1)
                    .sum::<usize>(),
                6
            );
            for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
                let bytes = shared::to_bytes(&p, encoding);
                let restored = shared::from_bytes(&st, &bytes, encoding).unwrap();
                assert_eq!(shared::to_bytes(&restored, encoding), bytes);
                shared::verify(&st, &restored).unwrap();
                let other = if encoding == PcsEncoding::LegacyV3 {
                    PcsEncoding::CompactV4
                } else {
                    PcsEncoding::LegacyV3
                };
                assert!(shared::from_bytes(&st, &bytes, other).is_err());
                let mut trailing = bytes.clone();
                trailing.push(0);
                assert!(shared::from_bytes(&st, &trailing, encoding).is_err());
                assert!(shared::from_bytes(&st, &bytes[..bytes.len() - 1], encoding).is_err());
                // Canonical semantic mutations parse first, then cryptographically reject.
                for mode in 0..5 {
                    let mut bad = p.clone();
                    match mode {
                        0 => bad.masked_query += E::one(),
                        1 => bad.masked_inverse += E::one(),
                        2 => bad.additive_at += E::one(),
                        3 => bad.mask_sum += E::one(),
                        _ => bad.sumcheck.rounds[0][0] += E::one(),
                    }
                    let altered = shared::to_bytes(&bad, encoding);
                    let decoded = shared::from_bytes(&st, &altered, encoding).unwrap();
                    assert!(shared::verify(&st, &decoded).is_err());
                }
            }
            let mut wrong = st.clone();
            wrong.context.push(1);
            assert!(shared::verify(&wrong, &p).is_err());
            let mut alias = p.clone();
            alias.mask = alias.inverses.clone();
            assert_eq!(shared::verify(&st, &alias), Err(Error::Commitment));
            let mut metadata = p.clone();
            metadata.mask.variables += 1;
            assert_eq!(shared::verify(&st, &metadata), Err(Error::Commitment));
            let mut missing = p.clone();
            missing.terminal_open.responses.pop();
            assert_eq!(shared::verify(&st, &missing), Err(Error::OpeningBudget));
            let mut duplicate = p.clone();
            duplicate
                .balance_open
                .responses
                .push(duplicate.balance_open.responses[0].clone());
            assert_eq!(shared::verify(&st, &duplicate), Err(Error::OpeningBudget));
            let mut reused = p.clone();
            reused.balance_open.responses[0].mask_root =
                reused.mask_sum_open.responses[0].code_blind_root;
            assert_eq!(shared::verify(&st, &reused), Err(Error::Commitment));
        }
        // Fully coherent false witness: authenticate query=256, commit frequency(0)=1
        // BEFORE alpha, construct all correct inverse masks/authentications, then a
        // genuine native proof of the actual nonzero balance. Its serialized object
        // is canonical; fixed-zero verifier reaches and rejects BalanceOpening.
        let bad_values = [B::from(256u64)];
        let state = FreshCommitment::commit(&bad_values).unwrap();
        let st = statement(&bad_values, &state);
        let mut frequencies = vec![B::zero(); 256];
        frequencies[0] = B::one();
        let (false_proof, balance) =
            construct(&st, &bad_values, &state, &frequencies, false).unwrap();
        assert!(!balance.is_zero());
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            let bytes = shared::to_bytes(&false_proof, encoding);
            let canonical = shared::from_bytes(&st, &bytes, encoding).unwrap();
            assert_eq!(shared::verify(&st, &canonical), Err(Error::BalanceOpening));
        }
    }
}
