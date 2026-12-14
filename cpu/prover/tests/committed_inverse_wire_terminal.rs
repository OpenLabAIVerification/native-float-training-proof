//! Pin the indexed inverse terminal equation with genuine hiding PCS openings.
//!
//! The invalid public fixture commits witness7 and operand8, while both inverse
//! helpers use1/(alpha-7). Their zero balance and every joint PCS opening are
//! coherent. The sumcheck is valid for7, but its terminal must be checked against
//! the authenticated operand8. Removing that equation must make this test fail.
//! No production prover/verifier bypass or full training run is used.
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use zkml_proto::{
    adamw_native_private_pcs::{FreshCommitment, ProverBackend},
    adamw_native_private_sumcheck::{AdditiveMask, prove_folded},
};
use zkml_reduction::{
    adamw::{adamw_committed_inverse_logup as byte, adamw_committed_inverse_wire_logup as wire},
    adamw_gkr_encoding::extension_coefficients,
    adamw_gkr_masking as mask,
    adamw_native_private_pcs::{self as pcs, OpeningMode},
    adamw_native_sumcheck::{self as sumcheck, Parameters},
    adamw_pcs_wire::PcsEncoding,
    goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_eval, eq_weights, lift},
    transcript::Transcript,
};

struct LiveRelation {
    inverse: FreshCommitment,
    mask: FreshCommitment,
    inverse_value: E,
    a: Vec<E>,
    g: AdditiveMask,
}

fn commit_extension(values: &[E]) -> FreshCommitment {
    let message = extension_coefficients::pack(values, 1 << (pcs::MIN_VARIABLES - 1)).unwrap();
    FreshCommitment::commit(&message).unwrap()
}

fn prepare(inverse_value: E) -> (wire::RelationProof, LiveRelation) {
    let inverse = commit_extension(&[inverse_value]);
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).unwrap();
    let mut rng = ark_std::rand::rngs::StdRng::from_seed(seed);
    let a = (0..6).map(|_| E::rand(&mut rng)).collect::<Vec<_>>();
    let g = AdditiveMask {
        constant: E::rand(&mut rng),
        coefficients: vec![(0..=wire::DEGREE).map(|_| E::rand(&mut rng)).collect()],
    };
    let coefficients = a
        .iter()
        .copied()
        .chain(std::iter::once(g.constant))
        .chain(g.coefficients.iter().flatten().copied())
        .collect::<Vec<_>>();
    assert_eq!(coefficients.len(), byte::coefficient_count(1).unwrap());
    let masking = commit_extension(&coefficients);
    let empty = || pcs::Proof { responses: vec![] };
    let proof = wire::RelationProof {
        inverse: inverse.public_root(),
        mask: masking.public_root(),
        mask_sum: E::zero(),
        mask_open: empty(),
        sumcheck: sumcheck::Proof { rounds: vec![] },
        masked_value: E::zero(),
        masked_inverse: E::zero(),
        additive_at: E::zero(),
        terminal_open: empty(),
    };
    let live = LiveRelation {
        inverse,
        mask: masking,
        inverse_value,
        a,
        g,
    };
    (proof, live)
}

fn coefficient(a: &[E], slot: usize, x: E) -> E {
    a[3 * slot] + x * (a[3 * slot + 1] + x * a[3 * slot + 2])
}

#[allow(clippy::too_many_arguments)]
fn complete_relation(
    st: &wire::Statement,
    p: &mut wire::RelationProof,
    live: &LiveRelation,
    actual_source: &FreshCommitment,
    actual_word: B,
    table: bool,
    rho: E,
    alpha: E,
    transcript: &mut Transcript,
    backend: &mut ProverBackend,
) {
    // A one-wire/one-read statement has logical dimension0. Sumcheck duplicates
    // that value into one variable, exactly as the normal prover does.
    let logical = 0;
    let tau = wire::relation_challenges(logical, table, transcript).unwrap();
    let (sum, opening) = backend
        .open(
            &[&live.mask],
            &[wire::cube_form(logical, p).unwrap()],
            wire::MASK_CONTEXT,
            transcript,
        )
        .unwrap();
    assert_eq!(sum, live.g.boolean_cube_sum().unwrap());
    p.mask_sum = sum;
    p.mask_open = opening;
    let lambda = mask::nonzero_challenge(transcript);
    let (ids, rhs) = wire::public_tables(st, table).unwrap();
    assert_eq!(ids, [E::zero()]);
    assert_eq!(rhs, [E::one()]);
    let folded_value = E::from(7u64);
    let tables = vec![
        vec![folded_value; 2],
        vec![live.inverse_value; 2],
        eq_weights(&tau),
        vec![ids[0]; 2],
        vec![rhs[0]; 2],
    ];
    let scaled_mask = AdditiveMask {
        constant: lambda * live.g.constant,
        coefficients: live
            .g
            .coefficients
            .iter()
            .map(|row| row.iter().map(|x| lambda * x).collect())
            .collect(),
    };
    // All sumcheck rounds and Fiat-Shamir challenges are genuine. Its fake
    // value7 matches the common inverse; no verifier-proof field is edited.
    let (proof, terminal) = prove_folded(
        lambda * sum,
        Parameters {
            variables: 1,
            degree: wire::DEGREE,
        },
        wire::SUMCHECK_CONTEXT,
        transcript,
        tables,
        &scaled_mask,
        |v, x, _| {
            let value = v[0] + mask::z(x) * coefficient(&live.a, 0, x);
            let inverse = v[1] + mask::z(x) * coefficient(&live.a, 1, x);
            v[2] * ((alpha - rho * v[3] - value) * inverse - v[4])
        },
    )
    .unwrap();
    assert!(!mask::z(terminal.point[0]).is_zero());
    p.sumcheck = proof;
    // The authenticated terminal uses the ACTUAL committed source, which is8
    // for the invalid query. Its joint PCS proof remains perfectly valid.
    let z = mask::z(terminal.point[0]);
    p.masked_value = lift(actual_word) + z * coefficient(&live.a, 0, terminal.point[0]);
    p.masked_inverse = live.inverse_value + z * coefficient(&live.a, 1, terminal.point[0]);
    p.additive_at = live.g.evaluate(&terminal.point).unwrap();
    let authenticated_equation = eq_eval(&tau, &terminal.point)
        * ((alpha - p.masked_value) * p.masked_inverse - E::one())
        + lambda * p.additive_at;
    assert_eq!(
        terminal.value == authenticated_equation,
        actual_word == B::from(7u64)
    );
    wire::absorb_terminal(p, transcript);
    let k = mask::nonzero_challenge(transcript);
    let (_, forms) =
        wire::terminal_forms(&actual_source.public_root(), logical, p, &terminal.point, k).unwrap();
    let (claim, opening) = backend
        .open(
            &[actual_source, &live.inverse, &live.mask],
            &forms,
            wire::TERMINAL_CONTEXT,
            transcript,
        )
        .unwrap();
    assert_eq!(claim, wire::terminal_claim(p, k));
    p.terminal_open = opening;
}

fn fixture(operand: u64) -> (wire::Statement, wire::Proof) {
    let witness = FreshCommitment::commit(&[B::from(7u64)]).unwrap();
    let operands = FreshCommitment::commit(&[B::from(operand)]).unwrap();
    let statement = wire::Statement {
        wires: 1,
        reads: vec![0],
        witness: witness.public_root(),
        operands: operands.public_root(),
        context: b"committed-inverse-wire-terminal-regression-v1".to_vec(),
    };
    assert_eq!(wire::dimensions(&statement).unwrap(), (0, 0));
    let (mut transcript, rho, alpha) = wire::seed(&statement).unwrap();
    // Query and table helpers have identical values, hence genuine joint zero
    // balance even when the actual committed operand differs from witness7.
    let h = (alpha - E::from(7u64)).inverse().unwrap();
    let (query, qlive) = prepare(h);
    let (table, tlive) = prepare(h);
    let mut proof = wire::Proof {
        table_variables: 0,
        query_variables: 0,
        query,
        table,
        balance_open: pcs::Proof { responses: vec![] },
    };
    wire::bind_helpers(&statement, &proof, &mut transcript).unwrap();
    let mut backend = ProverBackend::new(OpeningMode::Paths);
    complete_relation(
        &statement,
        &mut proof.query,
        &qlive,
        &operands,
        B::from(operand),
        false,
        rho,
        alpha,
        &mut transcript,
        &mut backend,
    );
    complete_relation(
        &statement,
        &mut proof.table,
        &tlive,
        &witness,
        B::from(7u64),
        true,
        rho,
        alpha,
        &mut transcript,
        &mut backend,
    );
    let (_, forms) = wire::balance_forms(&proof).unwrap();
    let (balance, opening) = backend
        .open(
            &[&qlive.inverse, &tlive.inverse],
            &forms,
            wire::BALANCE_CONTEXT,
            &mut transcript,
        )
        .unwrap();
    assert_eq!(
        balance,
        E::zero(),
        "the invalid example must NOT fail at balance"
    );
    proof.balance_open = opening;
    assert_eq!(backend.call_count(), 5);
    backend.finish().unwrap();
    assert_eq!(witness.openings_used(), 1);
    assert_eq!(operands.openings_used(), 1);
    for state in [&qlive.inverse, &qlive.mask, &tlive.inverse, &tlive.mask] {
        assert_eq!(state.openings_used(), 2);
        assert!(state.openings_used() <= pcs::MAX_NATIVE_OPENINGS);
    }
    wire::validate_inventory(&statement, &proof).unwrap();
    let bytes = wire::to_bytes(&proof, PcsEncoding::CompactV4);
    let decoded = wire::from_bytes(&bytes, PcsEncoding::CompactV4).unwrap();
    (statement, decoded)
}

#[test]
fn wire_terminal_check_rejects_coherent_false_read_with_valid_joint_openings() {
    let (honest, proof) = fixture(7);
    wire::verify(&honest, &proof).unwrap();
    drop(proof);
    let (invalid, proof) = fixture(8);
    assert_eq!(wire::verify(&invalid, &proof), Err(wire::Error::Terminal));
}
