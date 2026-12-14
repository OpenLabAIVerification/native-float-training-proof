//! Prover for committed-inverse indexed reads, with public weighted table inverse.
pub use crate::adamw_native_private_sumcheck::inverse::InverseProverExecution;
use crate::{
    adamw_native_private_pcs::{self as native, FreshCommitment},
    adamw_native_private_sumcheck::{AdditiveMask, inverse::prove_indexed_inverse_folded},
    goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift},
};
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use shared::{Error, Proof, RelationProof, Statement};
use zkml_reduction::{
    adamw::adamw_committed_inverse_logup as byte,
    adamw::adamw_committed_inverse_wire_logup as shared,
    adamw_gkr_encoding::extension_coefficients, adamw_gkr_masking as mask, adamw_logup_gkr as old,
    adamw_native_private_pcs as pcs, adamw_native_sumcheck::Parameters,
};
struct LiveRelation {
    inverse: FreshCommitment,
    mask: FreshCommitment,
    values: Vec<E>,
    a: Vec<E>,
    g: AdditiveMask,
}
fn entropy() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
fn commit(v: &[E], backend: &native::ProverBackend) -> Result<FreshCommitment, Error> {
    let msg =
        extension_coefficients::pack(v, 1 << (pcs::MIN_VARIABLES - 1)).map_err(|_| Error::Shape)?;
    backend.commit(&msg).map_err(|_| Error::Commitment)
}
fn open_error(e: pcs::Error) -> Error {
    if e == pcs::Error::OpeningBudget {
        Error::OpeningBudget
    } else {
        Error::Commitment
    }
}
fn coefficient(a: &[E], slot: usize, x: E) -> E {
    a[3 * slot] + x * (a[3 * slot + 1] + x * a[3 * slot + 2])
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
fn prepare(
    st: &Statement,
    values: &[B],
    table: bool,
    rho: E,
    alpha: E,
    backend: &native::ProverBackend,
) -> Result<(RelationProof, LiveRelation), Error> {
    let (nw, nr) = shared::dimensions(st)?;
    let logical = if table { nw } else { nr };
    let n = logical.max(1);
    let (ids, rhs) = shared::public_tables(st, table)?;
    if values.len() != ids.len() {
        return Err(Error::Shape);
    }
    let mut inverses = values
        .iter()
        .zip(&ids)
        .map(|(value, id)| alpha - rho * *id - lift(*value))
        .collect::<Vec<_>>();
    byte::invert_nonzero(&mut inverses)?;
    for (inverse, count) in inverses.iter_mut().zip(&rhs) {
        *inverse *= *count
    }
    let inverse = commit(&inverses, backend)?;
    let mut rng = entropy()?;
    let a = (0..6).map(|_| E::rand(&mut rng)).collect::<Vec<_>>();
    let g = AdditiveMask {
        constant: E::rand(&mut rng),
        coefficients: (0..n)
            .map(|_| (0..=shared::DEGREE).map(|_| E::rand(&mut rng)).collect())
            .collect(),
    };
    let coefs = a
        .iter()
        .copied()
        .chain(std::iter::once(g.constant))
        .chain(g.coefficients.iter().flatten().copied())
        .collect::<Vec<_>>();
    if coefs.len() != byte::coefficient_count(n)? {
        return Err(Error::Shape);
    }
    let masking = commit(&coefs, backend)?;
    let empty = || pcs::Proof { responses: vec![] };
    Ok((
        RelationProof {
            inverse: inverse.public_root(),
            mask: masking.public_root(),
            mask_sum: E::zero(),
            mask_open: empty(),
            sumcheck: zkml_reduction::adamw_native_sumcheck::Proof { rounds: vec![] },
            masked_value: E::zero(),
            masked_inverse: E::zero(),
            additive_at: E::zero(),
            terminal_open: empty(),
        },
        LiveRelation {
            inverse,
            mask: masking,
            values: inverses,
            a,
            g,
        },
    ))
}
fn prove_relation(
    st: &Statement,
    p: &mut RelationProof,
    live: &LiveRelation,
    values: &[B],
    source: &FreshCommitment,
    table: bool,
    rho: E,
    alpha: E,
    t: &mut crate::transcript::Transcript,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<(), Error> {
    let (nw, nr) = shared::dimensions(st)?;
    let logical = if table { nw } else { nr };
    let n = logical.max(1);
    let tau = shared::relation_challenges(logical, table, t)?;
    let (sum, opening) = backend
        .open(
            &[&live.mask],
            &[shared::cube_form(logical, p)?],
            shared::MASK_CONTEXT,
            t,
        )
        .map_err(open_error)?;
    if sum != live.g.boolean_cube_sum().map_err(|_| Error::Sumcheck)? {
        return Err(Error::Terminal);
    }
    p.mask_sum = sum;
    p.mask_open = opening;
    let lambda = mask::nonzero_challenge(t);
    let (mut ids, mut rhs) = shared::public_tables(st, table)?;
    let mut vals = values.iter().copied().map(lift).collect::<Vec<_>>();
    let mut inverses = live.values.clone();
    if logical == 0 {
        vals.push(vals[0]);
        inverses.push(inverses[0]);
        ids.push(ids[0]);
        rhs.push(rhs[0])
    }
    let tables = vec![vals.clone(), inverses.clone(), eq_weights(&tau), ids, rhs];
    let (proof, out) = prove_indexed_inverse_folded(
        execution,
        lambda * sum,
        Parameters {
            variables: n,
            degree: shared::DEGREE,
        },
        shared::SUMCHECK_CONTEXT,
        t,
        tables,
        &scaled(&live.g, lambda),
        alpha,
        rho,
        &live.a,
    )
    .map_err(|_| Error::Sumcheck)?;
    if mask::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    p.sumcheck = proof;
    p.masked_value = crate::sumcheck_ext::eval_ext_mle(&vals, &out.point)
        + mask::z(out.point[0]) * coefficient(&live.a, 0, out.point[0]);
    p.masked_inverse = crate::sumcheck_ext::eval_ext_mle(&inverses, &out.point)
        + mask::z(out.point[0]) * coefficient(&live.a, 1, out.point[0]);
    p.additive_at = live.g.evaluate(&out.point).map_err(|_| Error::Sumcheck)?;
    shared::absorb_terminal(p, t);
    let k = mask::nonzero_challenge(t);
    let (_, forms) = shared::terminal_forms(&source.public_root(), logical, p, &out.point, k)?;
    let (claim, opening) = backend
        .open(
            &[source, &live.inverse, &live.mask],
            &forms,
            shared::TERMINAL_CONTEXT,
            t,
        )
        .map_err(open_error)?;
    if claim != shared::terminal_claim(p, k) {
        return Err(Error::Terminal);
    }
    p.terminal_open = opening;
    Ok(())
}
fn audit(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    check_values: bool,
) -> Result<Vec<B>, Error> {
    let (nw, _) = shared::dimensions(st)?;
    if (witness.len() != st.wires && witness.len() != 1usize << nw)
        || operands.len() != st.reads.len()
        || witness.iter().skip(st.wires).any(|x| !x.is_zero())
    {
        return Err(Error::Shape);
    }
    if check_values
        && st
            .reads
            .iter()
            .zip(operands)
            .any(|(&id, v)| witness[id] != *v)
    {
        return Err(Error::Terminal);
    }
    let mut w = witness.to_vec();
    w.resize(1usize << nw, B::zero());
    Ok(w)
}
pub fn prove(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
) -> Result<Proof, Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let p = prove_with_backend(
        st,
        witness,
        operands,
        witness_state,
        operand_state,
        &mut backend,
    )?;
    backend.finish().map_err(open_error)?;
    Ok(p)
}
pub fn prove_with_backend(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
    backend: &mut native::ProverBackend,
) -> Result<Proof, Error> {
    prove_with_backend_and_execution(
        st,
        witness,
        operands,
        witness_state,
        operand_state,
        backend,
        InverseProverExecution::Prepared,
    )
}
/// Prover-only execution selection for matched runs in the same executable.
/// It does not alter native opening lifetimes or the mathematical statement.
pub fn prove_with_backend_and_execution(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<Proof, Error> {
    construct(
        st,
        witness,
        operands,
        witness_state,
        operand_state,
        true,
        backend,
        execution,
    )
    .map(|(p, _)| p)
}
fn construct(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
    require_valid: bool,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<(Proof, E), Error> {
    if !old::same_root(&st.witness, &witness_state.public_root())
        || !old::same_root(&st.operands, &operand_state.public_root())
    {
        return Err(Error::Commitment);
    }
    let padded = audit(st, witness, operands, require_valid)?;
    let wb = witness_state.openings_used();
    let ob = operand_state.openings_used();
    if wb >= pcs::MAX_NATIVE_OPENINGS || ob >= pcs::MAX_NATIVE_OPENINGS {
        return Err(Error::OpeningBudget);
    }
    let (nw, nr) = shared::dimensions(st)?;
    let (mut t, rho, alpha) = shared::seed(st)?;
    let (query, ql) = prepare(st, operands, false, rho, alpha, backend)?;
    let (table, tl) = prepare(st, &padded, true, rho, alpha, backend)?;
    let mut p = Proof {
        table_variables: nw,
        query_variables: nr,
        query,
        table,
        balance_open: pcs::Proof { responses: vec![] },
    };
    shared::bind_helpers(st, &p, &mut t)?;
    prove_relation(
        st,
        &mut p.query,
        &ql,
        operands,
        operand_state,
        false,
        rho,
        alpha,
        &mut t,
        backend,
        execution,
    )?;
    prove_relation(
        st,
        &mut p.table,
        &tl,
        &padded,
        witness_state,
        true,
        rho,
        alpha,
        &mut t,
        backend,
        execution,
    )?;
    let (_, forms) = shared::balance_forms(&p)?;
    let (balance, opening) = backend
        .open(
            &[&ql.inverse, &tl.inverse],
            &forms,
            shared::BALANCE_CONTEXT,
            &mut t,
        )
        .map_err(open_error)?;
    if require_valid && !balance.is_zero() {
        return Err(Error::BalanceOpening);
    }
    p.balance_open = opening;
    if witness_state.openings_used() != wb + 1
        || operand_state.openings_used() != ob + 1
        || ql.inverse.openings_used() != 2
        || tl.inverse.openings_used() != 2
        || ql.mask.openings_used() != 2
        || tl.mask.openings_used() != 2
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
    #[test]
    fn indexed_inverse_audit_checks_padding_and_wrong_values() {
        let w = FreshCommitment::commit(&[B::from(7u64)]).unwrap();
        let o = FreshCommitment::commit(&[B::from(8u64)]).unwrap();
        let st = Statement {
            wires: 1,
            reads: vec![0],
            witness: w.public_root(),
            operands: o.public_root(),
            context: b"audit".to_vec(),
        };
        assert_eq!(
            prove(&st, &[B::from(7u64)], &[B::from(8u64)], &w, &o).err(),
            Some(Error::Terminal)
        );
        assert_eq!(w.openings_used(), 0);
        assert_eq!(o.openings_used(), 0)
    }
    #[test]
    #[ignore = "genuine committed-inverse indexed proof; execute serially"]
    fn genuine_indexed_inverse_and_coherent_false_read() {
        for (witness, reads) in [
            (vec![B::from(7u64)], vec![0]),
            (
                vec![B::from(13u64), B::from(5u64), B::from(7u64)],
                vec![2, 0, 2, 1],
            ),
        ] {
            let operands = reads.iter().map(|&i| witness[i]).collect::<Vec<_>>();
            let w = FreshCommitment::commit(&witness).unwrap();
            let o = FreshCommitment::commit(&operands).unwrap();
            let st = Statement {
                wires: witness.len(),
                reads,
                witness: w.public_root(),
                operands: o.public_root(),
                context: b"genuine-inverse-wire-v1".to_vec(),
            };
            let p = prove(&st, &witness, &operands, &w, &o).unwrap();
            shared::verify(&st, &p).unwrap();
            assert_eq!(w.openings_used(), 1);
            assert_eq!(o.openings_used(), 1);
            for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
                let bytes = shared::to_bytes(&p, encoding);
                let decoded = shared::from_bytes(&bytes, encoding).unwrap();
                assert_eq!(shared::to_bytes(&decoded, encoding), bytes);
                shared::verify(&st, &decoded).unwrap();
                let mut bad = p.clone();
                bad.query.masked_inverse += E::one();
                let parsed =
                    shared::from_bytes(&shared::to_bytes(&bad, encoding), encoding).unwrap();
                assert!(shared::verify(&st, &parsed).is_err());
                let mut tail = bytes.clone();
                tail.push(0);
                assert!(shared::from_bytes(&tail, encoding).is_err());
                assert!(shared::from_bytes(&bytes[..bytes.len() - 1], encoding).is_err());
            }
            let mut wrong = st.clone();
            wrong.context.push(1);
            assert!(shared::verify(&wrong, &p).is_err());
            let mut missing = p.clone();
            missing.query.terminal_open.responses.pop();
            assert_eq!(shared::verify(&st, &missing), Err(Error::OpeningBudget));
            let mut alias = p.clone();
            alias.table.mask = alias.query.inverse.clone();
            assert_eq!(shared::verify(&st, &alias), Err(Error::Commitment));
        }
        // Both inverse equations are valid for the committed wrong read; only balance fails.
        let witness = [B::from(7u64)];
        let operands = [B::from(8u64)];
        let w = FreshCommitment::commit(&witness).unwrap();
        let o = FreshCommitment::commit(&operands).unwrap();
        let st = Statement {
            wires: 1,
            reads: vec![0],
            witness: w.public_root(),
            operands: o.public_root(),
            context: b"coherent-false-indexed-read-v1".to_vec(),
        };
        let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
        let (p, balance) = construct(
            &st,
            &witness,
            &operands,
            &w,
            &o,
            false,
            &mut backend,
            InverseProverExecution::Prepared,
        )
        .unwrap();
        assert!(!balance.is_zero());
        backend.finish().unwrap();
        let bytes = shared::to_bytes(&p, PcsEncoding::CompactV4);
        let decoded = shared::from_bytes(&bytes, PcsEncoding::CompactV4).unwrap();
        assert_eq!(shared::verify(&st, &decoded), Err(Error::BalanceOpening));
    }
}
