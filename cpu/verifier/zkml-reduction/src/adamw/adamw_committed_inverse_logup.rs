//! Experimental committed-inverse byte LogUp, separate from the fraction-tree
//! protocols and normal training streams. One masked inverse relation and one
//! joint zero-balance opening replace the committed fraction-tree layers.
//! No individual inverse sum, histogram evaluation or source-only terminal is
//! disclosed. This module does not assert training provenance or end-to-end ZK.
use crate::{
    adamw_gkr_masking as mask, adamw_logup_gkr as old,
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    adamw_native_sumcheck::{self as sc, Parameters},
    adamw_pcs_wire::PcsEncoding,
    goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval},
    proof_codec::{get_e, put_e},
    transcript::Transcript,
};
use ark_ff::{Field, One, Zero};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};

pub use old::Statement;
pub const DEGREE: usize = 9;
pub const ALGEBRA_COEFFICIENTS: usize = 6;
pub const MAX_QUERY_VARIABLES: usize = 22;
pub const MAX_PROOF_BYTES: usize = 128 << 20;
pub const PROFILE: &str = "committed-inverse-byte-v1";
pub const MASK_SUM_CONTEXT: &[u8] = b"CINV-BYTE-MASK-CUBE-v1";
pub const SUMCHECK_CONTEXT: &[u8] = b"CINV-BYTE-MASKED-INVERSE-v1";
pub const TERMINAL_CONTEXT: &[u8] = b"CINV-BYTE-JOINT-TERMINAL-v1";
pub const BALANCE_CONTEXT: &[u8] = b"CINV-BYTE-ZERO-BALANCE-v1";

#[derive(Clone)]
pub struct Proof {
    pub multiplicities: Root,
    pub inverses: Root,
    /// One packed coefficient root: A[6] followed by G[1+10*n].
    pub mask: Root,
    pub mask_sum: E,
    pub mask_sum_open: pcs::Proof,
    pub sumcheck: sc::Proof,
    pub masked_query: E,
    pub masked_inverse: E,
    pub additive_at: E,
    pub terminal_open: pcs::Proof,
    pub balance_open: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Commitment,
    Entropy,
    OutsideTable,
    Sumcheck,
    Terminal,
    MaskOpening,
    TerminalOpening,
    BalanceOpening,
    OpeningBudget,
    DegenerateChallenge,
}

pub fn logical_variables(st: &Statement) -> Result<usize, Error> {
    let n = st.variables().map_err(|_| Error::Shape)?;
    if n > MAX_QUERY_VARIABLES {
        return Err(Error::Shape);
    }
    Ok(n)
}
pub fn variables(st: &Statement) -> Result<usize, Error> {
    Ok(logical_variables(st)?.max(1))
}
pub fn coefficient_count(n: usize) -> Result<usize, Error> {
    if !(1..=MAX_QUERY_VARIABLES).contains(&n) {
        return Err(Error::Shape);
    }
    Ok(ALGEBRA_COEFFICIENTS + 1 + (DEGREE + 1) * n)
}
fn root_shape(root: &Root, variables: usize) -> Result<(), Error> {
    if root.variables != variables
        || root.commitment.root == [0; 32]
        || pcs::geometry(root).is_err()
    {
        return Err(Error::Commitment);
    }
    Ok(())
}
/// Immutable source and multiplicity roots precede alpha. Alpha is outside the
/// base field, so no denominator alpha-w can be zero for ANY base-field query.
pub fn seed(st: &Statement, multiplicities: &Root) -> Result<(Transcript, E), Error> {
    let logical = logical_variables(st)?;
    root_shape(&st.query_root, logical.max(pcs::MIN_VARIABLES))?;
    root_shape(multiplicities, pcs::MIN_VARIABLES)?;
    if old::same_root(&st.query_root, multiplicities)
        || st.query_root.commitment.root == multiplicities.commitment.root
    {
        return Err(Error::Commitment);
    }
    let mut t = Transcript::new(b"ADAMW-COMMITTED-INVERSE-BYTE-v1");
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    t.absorb_bytes(&(st.queries as u64).to_le_bytes());
    t.absorb_bytes(b"canonical-byte-table:0..255;field-multiplicities-before-alpha;inverse-pointwise-then-joint-zero-balance");
    old::bind_root(&mut t, &st.query_root);
    old::bind_root(&mut t, multiplicities);
    let alpha = loop {
        let a = challenge_goldilocks2(&mut t);
        if !a.c1.is_zero() {
            break a;
        }
    };
    Ok((t, alpha))
}
pub fn inverse_challenges(st: &Statement, p: &Proof, t: &mut Transcript) -> Result<Vec<E>, Error> {
    let n = variables(st)?;
    let logical = logical_variables(st)?;
    root_shape(&p.inverses, old::extension_variables(logical))?;
    root_shape(&p.mask, pcs::MIN_VARIABLES)?;
    t.absorb_bytes(b"committed-inverse-layout:v1;two-half-E;A6-then-G1+10n");
    for count in [
        st.queries,
        logical,
        n,
        ALGEBRA_COEFFICIENTS,
        coefficient_count(n)?,
    ] {
        t.absorb_bytes(&(count as u64).to_le_bytes())
    }
    old::bind_root(t, &p.inverses);
    old::bind_root(t, &p.mask);
    Ok((0..n).map(|_| challenge_goldilocks2(t)).collect())
}
fn mask_weights(n: usize, algebra: &[E], g: &[E]) -> Result<Vec<E>, Error> {
    if algebra.len() != ALGEBRA_COEFFICIENTS
        || g.len() != coefficient_count(n)? - ALGEBRA_COEFFICIENTS
    {
        return Err(Error::Shape);
    }
    Ok(algebra.iter().chain(g).copied().collect())
}
pub fn mask_cube_form(st: &Statement, p: &Proof) -> Result<Functional, Error> {
    let n = variables(st)?;
    let g = mask::additive_basis(n, DEGREE, None).map_err(|_| Error::Shape)?;
    mask::coefficient_form(
        &p.mask,
        &mask_weights(n, &[E::zero(); ALGEBRA_COEFFICIENTS], &g)?,
    )
    .map_err(|_| Error::Shape)
}
pub fn terminal_forms(
    st: &Statement,
    p: &Proof,
    r: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let n = variables(st)?;
    let logical = logical_variables(st)?;
    if r.len() != n {
        return Err(Error::Shape);
    }
    let basis = [E::one(), r[0], r[0] * r[0]];
    let mut a = vec![E::zero(); ALGEBRA_COEFFICIENTS];
    for j in 0..3 {
        a[j] = mask::z(r[0]) * basis[j];
        a[3 + j] = k * mask::z(r[0]) * basis[j];
    }
    let mut g = mask::additive_basis(n, DEGREE, Some(r)).map_err(|_| Error::Shape)?;
    for x in &mut g {
        *x *= k * k
    }
    let forms = vec![
        old::base_form(&st.query_root, &r[..logical], E::one()).map_err(|_| Error::Shape)?,
        old::extension_form(&p.inverses, &r[..logical], k).map_err(|_| Error::Shape)?,
        mask::coefficient_form(&p.mask, &mask_weights(n, &a, &g)?).map_err(|_| Error::Shape)?,
    ];
    Ok((
        vec![st.query_root.clone(), p.inverses.clone(), p.mask.clone()],
        forms,
    ))
}
pub fn terminal_claim(p: &Proof, k: E) -> E {
    p.masked_query + k * p.masked_inverse + k * k * p.additive_at
}
pub fn absorb_terminals(p: &Proof, t: &mut Transcript) {
    mask::absorb_claims(
        t,
        b"CINV-BYTE-HIDDEN-TERMINALS-v1",
        &[p.masked_query, p.masked_inverse, p.additive_at],
    );
}
/// sum of inverse query entries minus private table-frequency dot public inverse
/// table. Both terms share ONE zero-valued native claim; neither is disclosed.
/// Montgomery batch inversion preserves exact field values and transcript
/// messages. Screen zero first: ark_ff otherwise leaves zero entries unchanged.
/// No mutation occurs on refusal; poles remain explicit protocol errors.
pub fn invert_nonzero(values: &mut [E]) -> Result<(), Error> {
    if values.iter().any(|x| x.is_zero()) {
        return Err(Error::DegenerateChallenge);
    }
    ark_ff::batch_inversion(values);
    Ok(())
}
pub fn balance_forms(
    st: &Statement,
    p: &Proof,
    alpha: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    if alpha.c1.is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    let logical = logical_variables(st)?;
    let half = E::from(2u64).inverse().ok_or(Error::Shape)?;
    let fi = old::extension_form(
        &p.inverses,
        &vec![half; logical],
        E::from(st.queries as u64),
    )
    .map_err(|_| Error::Shape)?;
    let mut weights = (0..old::TABLE_SIZE)
        .map(|i| alpha - E::from(i as u64))
        .collect::<Vec<_>>();
    invert_nonzero(&mut weights)?;
    for weight in &mut weights {
        *weight = -*weight
    }
    let fm = pcs::coefficient_functional(&p.multiplicities, &weights).map_err(|_| Error::Shape)?;
    Ok((
        vec![p.inverses.clone(), p.multiplicities.clone()],
        vec![fi, fm],
    ))
}
/// Structural allocation/charge audit only; callers still need verify().
/// Every physical root and per-response mask/code-blinder digest is disjoint.
pub fn validate_inventory(st: &Statement, p: &Proof) -> Result<(), Error> {
    let logical = logical_variables(st)?;
    root_shape(&st.query_root, logical.max(pcs::MIN_VARIABLES))?;
    root_shape(&p.multiplicities, pcs::MIN_VARIABLES)?;
    root_shape(&p.inverses, old::extension_variables(logical))?;
    root_shape(&p.mask, pcs::MIN_VARIABLES)?;
    let mut seen = HashSet::new();
    for r in [&st.query_root, &p.multiplicities, &p.inverses, &p.mask] {
        if !seen.insert(r.commitment.root) {
            return Err(Error::Commitment);
        }
    }
    for (proof, count) in [
        (&p.mask_sum_open, 1),
        (&p.terminal_open, 3),
        (&p.balance_open, 2),
    ] {
        if proof.responses.len() != count {
            return Err(Error::OpeningBudget);
        }
        for response in &proof.responses {
            for digest in [response.mask_root, response.code_blind_root] {
                if digest == [0; 32] || !seen.insert(digest) {
                    return Err(Error::Commitment);
                }
            }
        }
    }
    Ok(())
}
/// One source opening, one multiplicity opening, two inverse openings and two
/// mask openings. The enclosing application must add its other source uses.
pub fn opening_charges(st: &Statement, p: &Proof) -> Result<Vec<(Root, usize)>, Error> {
    validate_inventory(st, p)?;
    Ok(vec![
        (st.query_root.clone(), 1),
        (p.multiplicities.clone(), 1),
        (p.inverses.clone(), 2),
        (p.mask.clone(), 2),
    ])
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    verify_core(st, p, None, |roots, forms, claim, context, opening, t, _| {
        pcs::verify(roots, forms, claim, context, opening, t)
    })
}
/// Explicit native authentication backend; the caller must finish its ordered bundle.
pub fn verify_with_backend(
    st: &Statement,
    p: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    verify_core(st, p, backend.sumcheck_evaluator(), |roots, forms, claim, context, opening, t, _| {
        backend.verify(roots, forms, claim, context, opening, t)
    })
}
/// The algebraic protocol is shared by both authentication representations.
/// A backend must authenticate exactly the supplied native messages and evolve
/// the same transcript; this is internal, not an application callback authority.
fn verify_core<Open>(
    st: &Statement,
    p: &Proof,
    evaluate: Option<sc::RoundEvaluator>,
    mut open: Open,
) -> Result<(), Error>
where
    Open: FnMut(
        &[Root],
        &[Functional],
        E,
        &[u8],
        &pcs::Proof,
        &mut Transcript,
        usize,
    ) -> Result<(), pcs::Error>,
{
    validate_inventory(st, p)?;
    let (mut t, alpha) = seed(st, &p.multiplicities)?;
    let tau = inverse_challenges(st, p, &mut t)?;
    open(
        &[p.mask.clone()],
        &[mask_cube_form(st, p)?],
        p.mask_sum,
        MASK_SUM_CONTEXT,
        &p.mask_sum_open,
        &mut t,
        0,
    )
    .map_err(|_| Error::MaskOpening)?;
    let rho = mask::nonzero_challenge(&mut t);
    let out = sc::verify_with_round_evaluator(
        rho * p.mask_sum,
        Parameters {
            variables: variables(st)?,
            degree: DEGREE,
        },
        SUMCHECK_CONTEXT,
        &p.sumcheck,
        &mut t,
        evaluate,
    )
    .map_err(|_| Error::Sumcheck)?;
    if mask::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    if out.value
        != eq_eval(&tau, &out.point) * ((alpha - p.masked_query) * p.masked_inverse - E::one())
            + rho * p.additive_at
    {
        return Err(Error::Terminal);
    }
    absorb_terminals(p, &mut t);
    let k = mask::nonzero_challenge(&mut t);
    let (roots, forms) = terminal_forms(st, p, &out.point, k)?;
    open(
        &roots,
        &forms,
        terminal_claim(p, k),
        TERMINAL_CONTEXT,
        &p.terminal_open,
        &mut t,
        1,
    )
    .map_err(|_| Error::TerminalOpening)?;
    let (roots, forms) = balance_forms(st, p, alpha)?;
    open(
        &roots,
        &forms,
        E::zero(),
        BALANCE_CONTEXT,
        &p.balance_open,
        &mut t,
        2,
    )
    .map_err(|_| Error::BalanceOpening)
}
fn magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    match encoding {
        PcsEncoding::LegacyV3 => b"AWCINV01",
        PcsEncoding::CompactV4 => b"AWCINV04",
    }
}
pub fn to_bytes(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = magic(encoding).to_vec();
    for r in [&p.multiplicities, &p.inverses, &p.mask] {
        old::put_root(&mut out, r)
    }
    put_e(&mut out, p.mask_sum);
    old::put_joint_with_pcs_encoding(&mut out, &p.mask_sum_open, encoding);
    wire::put_len(&mut out, p.sumcheck.rounds.len());
    for round in &p.sumcheck.rounds {
        wire::put_len(&mut out, round.len());
        for &x in round {
            put_e(&mut out, x)
        }
    }
    for x in [p.masked_query, p.masked_inverse, p.additive_at] {
        put_e(&mut out, x)
    }
    old::put_joint_with_pcs_encoding(&mut out, &p.terminal_open, encoding);
    old::put_joint_with_pcs_encoding(&mut out, &p.balance_open, encoding);
    out
}
/// Exact bounded data length without allocating an expanded legacy payload.
pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    old::sum_legacy_lengths([
        8 + 123 + 16 + 8 + 3 * 16 + 16,
        old::sumcheck_legacy_encoded_len(&p.sumcheck)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.mask_sum_open)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.terminal_open)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.balance_open)?,
    ])
}
pub fn from_bytes(st: &Statement, bytes: &[u8], encoding: PcsEncoding) -> Result<Proof, WireError> {
    let n = variables(st).map_err(|_| WireError::NonCanonical)?;
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != magic(encoding) {
        return Err(WireError::BadFraming);
    }
    let multiplicities = old::get_root(&mut r)?;
    let inverses = old::get_root(&mut r)?;
    let mask = old::get_root(&mut r)?;
    let mask_sum = get_e(&mut r)?;
    let mask_sum_open = old::get_joint_with_pcs_encoding(&mut r, 1, encoding)?;
    if old::bounded_len(&mut r, MAX_QUERY_VARIABLES, 8 + (DEGREE + 1) * 16)? != n {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        if old::bounded_len(&mut r, DEGREE + 1, 16)? != DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..=DEGREE)
                .map(|_| get_e(&mut r))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let masked_query = get_e(&mut r)?;
    let masked_inverse = get_e(&mut r)?;
    let additive_at = get_e(&mut r)?;
    let terminal_open = old::get_joint_with_pcs_encoding(&mut r, 3, encoding)?;
    let balance_open = old::get_joint_with_pcs_encoding(&mut r, 2, encoding)?;
    r.finish()?;
    let p = Proof {
        multiplicities,
        inverses,
        mask,
        mask_sum,
        mask_sum_open,
        sumcheck: sc::Proof { rounds },
        masked_query,
        masked_inverse,
        additive_at,
        terminal_open,
        balance_open,
    };
    validate_inventory(st, &p).map_err(|_| WireError::NonCanonical)?;
    let expanded = old::sum_legacy_lengths([
        8 + 123 + 16 + 8 + 3 * 16 + 16,
        old::sumcheck_legacy_encoded_len(&p.sumcheck)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.mask_sum_open)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.terminal_open)?,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.balance_open)?,
    ])?;
    if expanded > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{goldilocks::eq_weights, hash_pcs::LigeroCommitment};
    fn root(id: u8, n: usize) -> Root {
        Root {
            variables: n,
            commitment: LigeroCommitment::with_hiding([id; 32], true),
        }
    }
    #[test]
    fn inverse_profile_shape_context_and_poles_are_explicit() {
        for count in [1, 2, 4, 256, 1 << 22] {
            let st = Statement {
                queries: count,
                query_root: root(
                    1,
                    ((count as usize).trailing_zeros() as usize).max(pcs::MIN_VARIABLES),
                ),
                context: b"test".to_vec(),
            };
            let (_, alpha) = seed(&st, &root(2, 15)).unwrap();
            assert!(!alpha.c1.is_zero());
            for value in [0u64, 1, 255, 256, u32::MAX as u64] {
                assert!(!(alpha - E::from(value)).is_zero())
            }
        }
        let st = Statement {
            queries: 1,
            query_root: root(1, 15),
            context: b"test".to_vec(),
        };
        let p = Proof {
            multiplicities: root(2, 15),
            inverses: root(3, 15),
            mask: root(4, 15),
            mask_sum: E::zero(),
            mask_sum_open: pcs::Proof { responses: vec![] },
            sumcheck: sc::Proof { rounds: vec![] },
            masked_query: E::zero(),
            masked_inverse: E::zero(),
            additive_at: E::zero(),
            terminal_open: pcs::Proof { responses: vec![] },
            balance_open: pcs::Proof { responses: vec![] },
        };
        assert!(matches!(
            balance_forms(&st, &p, E::zero()),
            Err(Error::DegenerateChallenge)
        ));
        assert!(coefficient_count(0).is_err());
        assert!(coefficient_count(23).is_err());
    }
    #[test]
    fn inverse_sum_functional_matches_dense_two_half_encoding() {
        let u = E::new(B::zero(), B::one());
        for n in [0, 1, 2, 8, 14, 15] {
            let count = 1usize << n;
            let iroot = root(3, old::extension_variables(n));
            let point = vec![E::from(2u64).inverse().unwrap(); n];
            let f = old::extension_form(&iroot, &point, E::from(count as u64)).unwrap();
            let (rows, cols, _, _) = pcs::geometry(&iroot).unwrap();
            assert_eq!(f.row.len(), rows);
            assert_eq!(f.column.len(), cols);
            let values = (0..count)
                .map(|j| E::new(B::from(j as u64 + 1), B::from((j as u64) * 3 + 2)))
                .collect::<Vec<_>>();
            let msg =
                crate::adamw_gkr_encoding::extension_coefficients::pack(&values, 1 << 14).unwrap();
            let actual = (0..rows)
                .flat_map(|a| (0..cols).map(move |b| (a, b)))
                .map(|(a, b)| f.row[a] * f.column[b] * E::new(msg[a * cols + b], B::zero()))
                .sum::<E>();
            assert_eq!(actual, values.iter().copied().sum::<E>());
            assert!(!u.is_zero());
        }
    }
    #[test]
    fn pointwise_relation_has_expected_boolean_zero_and_weighted_detection() {
        let alpha = E::new(B::from(7u64), B::one());
        let q = [E::from(3u64), E::from(255u64)];
        let tau = [E::from(19u64)];
        let eq = eq_weights(&tau);
        let good = q
            .iter()
            .map(|x| (alpha - x).inverse().unwrap())
            .collect::<Vec<_>>();
        let sum = (0..2)
            .map(|i| eq[i] * ((alpha - q[i]) * good[i] - E::one()))
            .sum::<E>();
        assert!(sum.is_zero());
        let bad = good[0] + E::one();
        assert!(!(eq[0] * ((alpha - q[0]) * bad - E::one())).is_zero());
    }
    #[test]
    fn batch_nonzero_inversion_matches_scalar_and_refuses_poles() {
        for n in [0usize, 1, 2, 256, 1024] {
            let mut values = (0..n)
                .map(|i| E::new(B::from(i as u64 + 1), B::from((3 * i + 7) as u64)))
                .collect::<Vec<_>>();
            let scalar = values
                .iter()
                .map(|x| x.inverse().unwrap())
                .collect::<Vec<_>>();
            invert_nonzero(&mut values).unwrap();
            assert_eq!(values, scalar);
        }
        let mut values = vec![E::one(), E::zero(), E::from(2u64)];
        let unchanged = values.clone();
        assert_eq!(invert_nonzero(&mut values), Err(Error::DegenerateChallenge));
        assert_eq!(values, unchanged);
        let alpha = E::new(B::from(9u64), B::one());
        let rho = E::new(B::from(3u64), B::from(2u64));
        let ids = [0u64, 1, 1, 2];
        let vals = [7u64, 5, 5, 11];
        let counts = [0u64, 2, 0, 3];
        let mut weighted = ids
            .iter()
            .zip(vals)
            .map(|(&id, v)| alpha - rho * E::from(id) - E::from(v))
            .collect::<Vec<_>>();
        let scalar = weighted
            .iter()
            .zip(counts)
            .map(|(d, c)| E::from(c) * d.inverse().unwrap())
            .collect::<Vec<_>>();
        invert_nonzero(&mut weighted).unwrap();
        for (v, c) in weighted.iter_mut().zip(counts) {
            *v *= E::from(c)
        }
        assert_eq!(weighted, scalar);
    }
    #[test]
    fn strict_inverse_codec_rejects_wrong_tags_and_lengths() {
        let st = Statement {
            queries: 4,
            query_root: root(1, 15),
            context: b"test".to_vec(),
        };
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            assert!(from_bytes(&st, b"AWLPGP04", encoding).is_err());
            assert!(from_bytes(&st, magic(encoding), encoding).is_err());
        }
    }
}

/// Explicit native positional multiproof authentication of the SAME committed-
/// inverse algebraic protocol. This is not a normal training stream mode.
#[path = "adamw_committed_inverse_logup/multiproof.rs"]
pub mod multiproof;
