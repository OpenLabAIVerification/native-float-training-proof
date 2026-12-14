//! Explicit committed-inverse indexed SSA lookup. Public reference counts are
//! folded into the table inverse relation; only a joint zero balance is opened.
pub use crate::adamw_wire_logup::Statement;
use crate::{
    adamw::adamw_committed_inverse_logup as byte,
    adamw_gkr_masking as mask, adamw_logup_gkr as old,
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    adamw_native_sumcheck::{self as sc, Parameters},
    adamw_pcs_wire::PcsEncoding,
    goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval, eq_weights},
    proof_codec::{get_e, put_e},
    transcript::Transcript,
};
use ark_ff::{Field, One, PrimeField, Zero};
pub use byte::Error;
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_VARIABLES: usize = 22;
pub const MAX_PROOF_BYTES: usize = 256 << 20;
pub const DEGREE: usize = byte::DEGREE;
pub const PROFILE: &str = "committed-inverse-indexed-wire-v1";
pub const MASK_CONTEXT: &[u8] = b"CINV-WIRE-MASK-CUBE-v1";
pub const SUMCHECK_CONTEXT: &[u8] = b"CINV-WIRE-INVERSE-RELATION-v1";
pub const TERMINAL_CONTEXT: &[u8] = b"CINV-WIRE-JOINT-TERMINAL-v1";
pub const BALANCE_CONTEXT: &[u8] = b"CINV-WIRE-JOINT-ZERO-BALANCE-v1";
#[derive(Clone)]
pub struct RelationProof {
    pub inverse: Root,
    pub mask: Root,
    pub mask_sum: E,
    pub mask_open: pcs::Proof,
    pub sumcheck: sc::Proof,
    pub masked_value: E,
    pub masked_inverse: E,
    pub additive_at: E,
    pub terminal_open: pcs::Proof,
}
#[derive(Clone)]
pub struct Proof {
    pub table_variables: usize,
    pub query_variables: usize,
    pub query: RelationProof,
    pub table: RelationProof,
    pub balance_open: pcs::Proof,
}
pub fn dimensions(st: &Statement) -> Result<(usize, usize), Error> {
    let (nw, nr) = st.dimensions().map_err(|_| Error::Shape)?;
    if nw > MAX_VARIABLES || nr > MAX_VARIABLES {
        return Err(Error::Shape);
    }
    Ok((nw, nr))
}
fn root_shape(r: &Root, n: usize) -> Result<(), Error> {
    if r.variables != n || r.commitment.root == [0; 32] || pcs::geometry(r).is_err() {
        return Err(Error::Commitment);
    }
    Ok(())
}
/// Same public pole exclusion as indexed fraction-tree LogUp, with a new domain.
/// Nonbase rho makes (id,value) compression injective for all base-field values.
pub fn seed(st: &Statement) -> Result<(Transcript, E, E), Error> {
    dimensions(st)?;
    let mut t = Transcript::new(b"ADAMW-COMMITTED-INVERSE-INDEXED-WIRE-v1");
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    for v in [st.wires, st.reads.len()] {
        t.absorb_bytes(&(v as u64).to_le_bytes())
    }
    for &id in &st.reads {
        t.absorb_bytes(&(id as u64).to_le_bytes())
    }
    old::bind_root(&mut t, &st.witness);
    old::bind_root(&mut t, &st.operands);
    let rho = loop {
        let r = challenge_goldilocks2(&mut t);
        if !r.c1.is_zero() {
            break r;
        }
    };
    let inv = rho.c1.inverse().ok_or(Error::DegenerateChallenge)?;
    let alpha = loop {
        let a = challenge_goldilocks2(&mut t);
        if (a.c1 * inv).into_bigint().0[0] >= st.wires as u64 {
            break a;
        }
    };
    Ok((t, rho, alpha))
}
pub fn public_tables(st: &Statement, table: bool) -> Result<(Vec<E>, Vec<E>), Error> {
    let (nw, _) = dimensions(st)?;
    if table {
        let counts = st.reference_counts().map_err(|_| Error::Shape)?;
        Ok((
            (0..1usize << nw)
                .map(|id| E::from(if id < st.wires { id as u64 } else { 0 }))
                .collect(),
            counts.into_iter().map(E::from).collect(),
        ))
    } else {
        Ok((
            st.reads.iter().map(|&id| E::from(id as u64)).collect(),
            vec![E::one(); st.reads.len()],
        ))
    }
}
pub fn public_at(values: &[E], point: &[E]) -> Result<E, Error> {
    if values.len() != 1usize << point.len() {
        return Err(Error::Shape);
    }
    Ok(values
        .iter()
        .zip(eq_weights(point))
        .map(|(v, w)| *v * w)
        .sum())
}
pub fn bind_helpers(st: &Statement, p: &Proof, t: &mut Transcript) -> Result<(), Error> {
    let (nw, nr) = dimensions(st)?;
    if p.table_variables != nw || p.query_variables != nr {
        return Err(Error::Shape);
    }
    t.absorb_bytes(b"query-then-weighted-table;two-half-E;A6-G1+10n;all-helpers-before-tau");
    for (logical, r) in [(nr, &p.query), (nw, &p.table)] {
        root_shape(&r.inverse, old::extension_variables(logical))?;
        root_shape(&r.mask, pcs::MIN_VARIABLES)?;
        t.absorb_bytes(&(logical as u64).to_le_bytes());
        old::bind_root(t, &r.inverse);
        old::bind_root(t, &r.mask);
    }
    Ok(())
}
pub fn relation_challenges(
    logical: usize,
    table: bool,
    t: &mut Transcript,
) -> Result<Vec<E>, Error> {
    if logical > MAX_VARIABLES {
        return Err(Error::Shape);
    }
    t.absorb_bytes(if table {
        b"weighted-table-inverse"
    } else {
        b"query-inverse"
    });
    Ok((0..logical.max(1))
        .map(|_| challenge_goldilocks2(t))
        .collect())
}
fn weights(n: usize, a: &[E], g: &[E]) -> Result<Vec<E>, Error> {
    if a.len() != 6 || g.len() + 6 != byte::coefficient_count(n)? {
        return Err(Error::Shape);
    }
    Ok(a.iter().chain(g).copied().collect())
}
pub fn cube_form(logical: usize, p: &RelationProof) -> Result<Functional, Error> {
    let g = mask::additive_basis(logical.max(1), DEGREE, None).map_err(|_| Error::Shape)?;
    mask::coefficient_form(&p.mask, &weights(logical.max(1), &[E::zero(); 6], &g)?)
        .map_err(|_| Error::Shape)
}
pub fn terminal_forms(
    source: &Root,
    logical: usize,
    p: &RelationProof,
    r: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let n = logical.max(1);
    if r.len() != n {
        return Err(Error::Shape);
    }
    let basis = [E::one(), r[0], r[0] * r[0]];
    let mut a = vec![E::zero(); 6];
    for j in 0..3 {
        a[j] = mask::z(r[0]) * basis[j];
        a[j + 3] = k * a[j]
    }
    let mut g = mask::additive_basis(n, DEGREE, Some(r)).map_err(|_| Error::Shape)?;
    for x in &mut g {
        *x *= k * k
    }
    Ok((
        vec![source.clone(), p.inverse.clone(), p.mask.clone()],
        vec![
            old::base_form(source, &r[..logical], E::one()).map_err(|_| Error::Shape)?,
            old::extension_form(&p.inverse, &r[..logical], k).map_err(|_| Error::Shape)?,
            mask::coefficient_form(&p.mask, &weights(n, &a, &g)?).map_err(|_| Error::Shape)?,
        ],
    ))
}
pub fn terminal_claim(p: &RelationProof, k: E) -> E {
    p.masked_value + k * p.masked_inverse + k * k * p.additive_at
}
pub fn absorb_terminal(p: &RelationProof, t: &mut Transcript) {
    mask::absorb_claims(
        t,
        b"CINV-WIRE-HIDDEN-TERMINALS-v1",
        &[p.masked_value, p.masked_inverse, p.additive_at],
    )
}
/// Table helper already contains count/denominator. These midpoint functionals
/// compute the exact two logical sums even when native geometry has many rows.
pub fn balance_forms(p: &Proof) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let half = E::from(2u64).inverse().ok_or(Error::Shape)?;
    Ok((
        vec![p.query.inverse.clone(), p.table.inverse.clone()],
        vec![
            old::extension_form(
                &p.query.inverse,
                &vec![half; p.query_variables],
                E::from(1u64 << p.query_variables),
            )
            .map_err(|_| Error::Shape)?,
            old::extension_form(
                &p.table.inverse,
                &vec![half; p.table_variables],
                -E::from(1u64 << p.table_variables),
            )
            .map_err(|_| Error::Shape)?,
        ],
    ))
}
fn validate_helpers(p: &Proof) -> Result<(), Error> {
    if p.query_variables > MAX_VARIABLES || p.table_variables > MAX_VARIABLES {
        return Err(Error::Shape);
    }
    for (logical, r) in [(p.query_variables, &p.query), (p.table_variables, &p.table)] {
        root_shape(&r.inverse, old::extension_variables(logical))?;
        root_shape(&r.mask, pcs::MIN_VARIABLES)?;
        if r.mask_open.responses.len() != 1 || r.terminal_open.responses.len() != 3 {
            return Err(Error::OpeningBudget);
        }
        if r.sumcheck.rounds.len() != logical.max(1)
            || r.sumcheck.rounds.iter().any(|r| r.len() != DEGREE + 1)
        {
            return Err(Error::Shape);
        }
    }
    if p.balance_open.responses.len() != 2 {
        return Err(Error::OpeningBudget);
    }
    Ok(())
}
pub fn validate_inventory(st: &Statement, p: &Proof) -> Result<(), Error> {
    let (nw, nr) = dimensions(st)?;
    if (nw, nr) != (p.table_variables, p.query_variables) {
        return Err(Error::Shape);
    }
    validate_helpers(p)?;
    root_shape(&st.witness, nw.max(pcs::MIN_VARIABLES))?;
    root_shape(&st.operands, nr.max(pcs::MIN_VARIABLES))?;
    let mut seen = HashSet::new();
    for r in [
        &st.witness,
        &st.operands,
        &p.query.inverse,
        &p.query.mask,
        &p.table.inverse,
        &p.table.mask,
    ] {
        if !seen.insert(r.commitment.root) {
            return Err(Error::Commitment);
        }
    }
    for open in [
        &p.query.mask_open,
        &p.query.terminal_open,
        &p.table.mask_open,
        &p.table.terminal_open,
        &p.balance_open,
    ] {
        for r in &open.responses {
            for h in [r.mask_root, r.code_blind_root] {
                if h == [0; 32] || !seen.insert(h) {
                    return Err(Error::Commitment);
                }
            }
        }
    }
    Ok(())
}
pub fn opening_charges(st: &Statement, p: &Proof) -> Result<Vec<(Root, usize)>, Error> {
    validate_inventory(st, p)?;
    Ok(vec![
        (st.operands.clone(), 1),
        (st.witness.clone(), 1),
        (p.query.inverse.clone(), 2),
        (p.query.mask.clone(), 2),
        (p.table.inverse.clone(), 2),
        (p.table.mask.clone(), 2),
    ])
}
fn verify_relation(
    st: &Statement,
    p: &RelationProof,
    table: bool,
    rho: E,
    alpha: E,
    t: &mut Transcript,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let (nw, nr) = dimensions(st)?;
    let logical = if table { nw } else { nr };
    let source = if table { &st.witness } else { &st.operands };
    let tau = relation_challenges(logical, table, t)?;
    backend
        .verify(
            &[p.mask.clone()],
            &[cube_form(logical, p)?],
            p.mask_sum,
            MASK_CONTEXT,
            &p.mask_open,
            t,
        )
        .map_err(|_| Error::MaskOpening)?;
    let lambda = mask::nonzero_challenge(t);
    let out = sc::verify_with_round_evaluator(
        lambda * p.mask_sum,
        Parameters {
            variables: logical.max(1),
            degree: DEGREE,
        },
        SUMCHECK_CONTEXT,
        &p.sumcheck,
        t,
        backend.sumcheck_evaluator(),
    )
    .map_err(|_| Error::Sumcheck)?;
    if mask::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    let (ids, rhs) = public_tables(st, table)?;
    let id_at = public_at(&ids, &out.point[..logical])?;
    let rhs_at = public_at(&rhs, &out.point[..logical])?;
    if out.value
        != eq_eval(&tau, &out.point)
            * ((alpha - rho * id_at - p.masked_value) * p.masked_inverse - rhs_at)
            + lambda * p.additive_at
    {
        return Err(Error::Terminal);
    }
    absorb_terminal(p, t);
    let k = mask::nonzero_challenge(t);
    let (roots, forms) = terminal_forms(source, logical, p, &out.point, k)?;
    backend
        .verify(
            &roots,
            &forms,
            terminal_claim(p, k),
            TERMINAL_CONTEXT,
            &p.terminal_open,
            t,
        )
        .map_err(|_| Error::TerminalOpening)
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend = pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle)
        .map_err(|_| Error::Commitment)?;
    verify_with_backend(st, p, &mut backend)?;
    backend.finish().map_err(|_| Error::Commitment)
}
pub fn verify_with_backend(
    st: &Statement,
    p: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    validate_inventory(st, p)?;
    let (mut t, rho, alpha) = seed(st)?;
    bind_helpers(st, p, &mut t)?;
    verify_relation(st, &p.query, false, rho, alpha, &mut t, backend)?;
    verify_relation(st, &p.table, true, rho, alpha, &mut t, backend)?;
    let (roots, forms) = balance_forms(p)?;
    backend
        .verify(
            &roots,
            &forms,
            E::zero(),
            BALANCE_CONTEXT,
            &p.balance_open,
            &mut t,
        )
        .map_err(|_| Error::BalanceOpening)
}
fn magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    match encoding {
        PcsEncoding::LegacyV3 => b"AWCWI001",
        PcsEncoding::CompactV4 => b"AWCWI004",
    }
}
fn put_relation(out: &mut Vec<u8>, p: &RelationProof, encoding: PcsEncoding) {
    old::put_root(out, &p.inverse);
    old::put_root(out, &p.mask);
    put_e(out, p.mask_sum);
    old::put_joint_with_pcs_encoding(out, &p.mask_open, encoding);
    wire::put_len(out, p.sumcheck.rounds.len());
    for round in &p.sumcheck.rounds {
        wire::put_len(out, round.len());
        for &x in round {
            put_e(out, x)
        }
    }
    for x in [p.masked_value, p.masked_inverse, p.additive_at] {
        put_e(out, x)
    }
    old::put_joint_with_pcs_encoding(out, &p.terminal_open, encoding);
}
fn get_relation(
    r: &mut Reader<'_>,
    logical: usize,
    encoding: PcsEncoding,
) -> Result<RelationProof, WireError> {
    let inverse = old::get_root(r)?;
    let mask = old::get_root(r)?;
    let mask_sum = get_e(r)?;
    let mask_open = old::get_joint_with_pcs_encoding(r, 1, encoding)?;
    if old::bounded_len(r, MAX_VARIABLES, 8 + 16 * (DEGREE + 1))? != logical.max(1) {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(logical.max(1));
    for _ in 0..logical.max(1) {
        if old::bounded_len(r, DEGREE + 1, 16)? != DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..=DEGREE)
                .map(|_| get_e(r))
                .collect::<Result<Vec<_>, _>>()?,
        )
    }
    Ok(RelationProof {
        inverse,
        mask,
        mask_sum,
        mask_open,
        sumcheck: sc::Proof { rounds },
        masked_value: get_e(r)?,
        masked_inverse: get_e(r)?,
        additive_at: get_e(r)?,
        terminal_open: old::get_joint_with_pcs_encoding(r, 3, encoding)?,
    })
}
pub fn to_bytes(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = magic(encoding).to_vec();
    wire::put_usize(&mut out, p.table_variables);
    wire::put_usize(&mut out, p.query_variables);
    put_relation(&mut out, &p.query, encoding);
    put_relation(&mut out, &p.table, encoding);
    old::put_joint_with_pcs_encoding(&mut out, &p.balance_open, encoding);
    out
}
pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    let mut lengths = vec![32 + 2 * (82 + 16 + 48 + 16)];
    for r in [&p.query, &p.table] {
        lengths.push(old::sumcheck_legacy_encoded_len(&r.sumcheck)?);
        lengths.push(crate::adamw_pcs_wire::joint_legacy_encoded_len(
            &r.mask_open,
        )?);
        lengths.push(crate::adamw_pcs_wire::joint_legacy_encoded_len(
            &r.terminal_open,
        )?)
    }
    lengths.push(crate::adamw_pcs_wire::joint_legacy_encoded_len(
        &p.balance_open,
    )?);
    old::sum_legacy_lengths(lengths)
}
pub fn from_bytes(bytes: &[u8], encoding: PcsEncoding) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != magic(encoding) {
        return Err(WireError::BadFraming);
    }
    let table_variables = r.usize()?;
    let query_variables = r.usize()?;
    if table_variables > MAX_VARIABLES || query_variables > MAX_VARIABLES {
        return Err(WireError::BadLength);
    }
    let query = get_relation(&mut r, query_variables, encoding)?;
    let table = get_relation(&mut r, table_variables, encoding)?;
    let balance_open = old::get_joint_with_pcs_encoding(&mut r, 2, encoding)?;
    r.finish()?;
    let p = Proof {
        table_variables,
        query_variables,
        query,
        table,
        balance_open,
    };
    validate_helpers(&p).map_err(|_| WireError::NonCanonical)?;
    if legacy_encoded_len(&p)? > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    Ok(p)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_pcs::LigeroCommitment;
    fn st(wires: usize, reads: Vec<usize>) -> Statement {
        Statement {
            wires,
            reads,
            witness: Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([1; 32], true),
            },
            operands: Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([2; 32], true),
            },
            context: b"inverse-wire-test".to_vec(),
        }
    }
    #[test]
    fn public_poles_and_reference_counts_are_input_independent() {
        for s in [st(1, vec![0]), st(3, vec![2, 0, 2, 1])] {
            let (_, rho, alpha) = seed(&s).unwrap();
            assert!(!rho.c1.is_zero());
            let inv = rho.c1.inverse().unwrap();
            assert!((alpha.c1 * inv).into_bigint().0[0] >= s.wires as u64);
            for id in 0..s.wires {
                for v in [0u64, 1, 256, u64::MAX - 1] {
                    assert!(!(alpha - rho * E::from(id as u64) - E::from(v)).is_zero())
                }
            }
            let (ids, counts) = public_tables(&s, true).unwrap();
            assert_eq!(ids.len(), s.wires.next_power_of_two());
            assert_eq!(
                counts.iter().copied().sum::<E>(),
                E::from(s.reads.len() as u64)
            );
        }
    }
}
