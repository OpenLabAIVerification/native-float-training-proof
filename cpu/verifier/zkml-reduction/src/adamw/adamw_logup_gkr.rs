//! Private committed-layer LogUp/GKR for the canonical byte table.
//!
//! Fraction-tree layers are committed, unlike the helper-free public GKR arm.
//! Every node relation is reduced by a masked structured sumcheck; raw root
//! fractions, child evaluations, query values and frequencies are never sent.
//! Privacy retains the experimental native PCS/Libra/ROM composition premises.
use crate::adamw_gkr_masking::{self as masking, z};
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_native_sumcheck::{self as sc, Parameters};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

pub const DEGREE: usize = 9;
pub const MAX_QUERY_VARIABLES: usize = 22;
pub const TABLE_VARIABLES: usize = 8;
pub const TABLE_SIZE: usize = 1 << TABLE_VARIABLES;
pub const ALGEBRA_COEFFICIENTS: usize = 18;
pub const LAYER_CONTEXT: &[u8] = b"ADAMW-PRIVATE-LOGUP-GKR-LAYER-v1";
pub const MASK_CONTEXT: &[u8] = b"ADAMW-PRIVATE-LOGUP-GKR-MASK-v1";
pub const AUTH_CONTEXT: &[u8] = b"ADAMW-PRIVATE-LOGUP-GKR-AUTH-v1";
pub const LEAF_CONTEXT: &[u8] = b"ADAMW-PRIVATE-LOGUP-GKR-LEAVES-v1";

/// Proof protocol, selected by the verifier's public API, never inferred from
/// proof values or the transport dictionary tag. SeparateV1 remains default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskProfile {
    SeparateV1,
    PackedV1,
}
impl MaskProfile {
    pub fn mask_context(self) -> &'static [u8] {
        match self {
            Self::SeparateV1 => MASK_CONTEXT,
            Self::PackedV1 => b"packed-gkr-mask-cube-v1",
        }
    }
    pub fn layer_context(self) -> &'static [u8] {
        match self {
            Self::SeparateV1 => LAYER_CONTEXT,
            Self::PackedV1 => b"ADAMW-PRIVATE-GKR-PACKED-MASK-v1",
        }
    }
    pub fn auth_context(self) -> &'static [u8] {
        match self {
            Self::SeparateV1 => AUTH_CONTEXT,
            Self::PackedV1 => b"packed-gkr-terminal-v1",
        }
    }
}
/// Canonical A[18] followed by G[1+10*n]. This is one two-row physical
/// commitment; unused columns have zero functional weights, not asserted values.
pub fn packed_coefficient_count(n: usize) -> Result<usize, Error> {
    if !(1..=23).contains(&n) {
        return Err(Error::Shape);
    }
    Ok(ALGEBRA_COEFFICIENTS + 1 + (DEGREE + 1) * n)
}
pub fn packed_weights(n: usize, algebra: &[E], additive: &[E]) -> Result<Vec<E>, Error> {
    let count = packed_coefficient_count(n)?;
    if algebra.len() != ALGEBRA_COEFFICIENTS || additive.len() != count - ALGEBRA_COEFFICIENTS {
        return Err(Error::Shape);
    }
    Ok(algebra.iter().chain(additive).copied().collect())
}
fn packed_mask_form(p: &RelationProof, n: usize) -> Result<Functional, Error> {
    let basis = masking::additive_basis(n, DEGREE, None).map_err(|_| Error::Shape)?;
    let weights = packed_weights(n, &[E::zero(); ALGEBRA_COEFFICIENTS], &basis)?;
    masking::coefficient_form(&p.additive, &weights).map_err(|_| Error::Shape)
}

#[derive(Clone)]
pub struct Statement {
    /// Power-of-two logical length, including public zero padding.
    pub queries: usize,
    pub query_root: Root,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct LayerRoots {
    pub p: Root,
    pub q: Root,
}
#[derive(Clone)]
pub struct RelationProof {
    pub algebra: Root,
    pub additive: Root,
    pub mask_sum: E,
    pub mask_sum_open: pcs::Proof,
    pub sumcheck: sc::Proof,
    pub masked_values: [E; 6],
    pub additive_at: E,
    pub terminal_open: pcs::Proof,
}
#[derive(Clone)]
pub struct Proof {
    pub multiplicities: Root,
    /// Layer 0 is the root; the last layer contains leaves.
    pub witness_layers: Vec<LayerRoots>,
    pub table_layers: Vec<LayerRoots>,
    pub inverses: Root,
    pub root_relation: RelationProof,
    pub witness_relations: Vec<RelationProof>,
    pub table_relations: Vec<RelationProof>,
    pub leaf_open: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Commitment,
    Entropy,
    Sumcheck,
    Terminal,
    Opening,
    OpeningBudget,
    DegenerateChallenge,
    OutsideTable,
}
impl Statement {
    pub fn variables(&self) -> Result<usize, Error> {
        if self.queries == 0
            || !self.queries.is_power_of_two()
            || self.queries > 1 << MAX_QUERY_VARIABLES
            || self.context.is_empty()
            || self.context.len() > pcs::MAX_CONTEXT
        {
            return Err(Error::Shape);
        }
        let n = self.queries.trailing_zeros() as usize;
        validate_root(&self.query_root, n.max(pcs::MIN_VARIABLES))?;
        Ok(n)
    }
}
pub fn same_root(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
pub fn validate_root(root: &Root, variables: usize) -> Result<(), Error> {
    if root.variables != variables || pcs::geometry(root).is_err() {
        return Err(Error::Commitment);
    }
    Ok(())
}
pub fn extension_variables(logical: usize) -> usize {
    logical.max(pcs::MIN_VARIABLES - 1) + 1
}
pub fn bind_root(t: &mut Transcript, root: &Root) {
    t.absorb_bytes(&(root.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(root.commitment.hide)]);
    t.absorb_bytes(&root.commitment.root);
}
pub fn seed(st: &Statement, multiplicities: &Root) -> Result<(Transcript, E), Error> {
    seed_with_profile(st, multiplicities, MaskProfile::SeparateV1)
}
pub fn seed_with_profile(
    st: &Statement,
    multiplicities: &Root,
    profile: MaskProfile,
) -> Result<(Transcript, E), Error> {
    st.variables()?;
    validate_root(multiplicities, pcs::MIN_VARIABLES)?;
    let mut t = Transcript::new(match profile {
        MaskProfile::SeparateV1 => b"ADAMW-PRIVATE-BYTE-LOGUP-GKR-v1",
        MaskProfile::PackedV1 => b"ADAMW-PRIVATE-BYTE-LOGUP-PACKED-v1",
    });
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    t.absorb_bytes(&(st.queries as u64).to_le_bytes());
    // Canonical verifier-owned table identity; no caller-authored table.
    t.absorb_bytes(b"ordered-byte-table:0..255;zero-padded-query-column");
    bind_root(&mut t, &st.query_root);
    bind_root(&mut t, multiplicities);
    let alpha = loop {
        let a = challenge_goldilocks2(&mut t);
        // All query and table leaves are in the base field. This prevents
        // zero denominators even for a malicious out-of-range base query.
        if !a.c1.is_zero() {
            break a;
        }
    };
    Ok((t, alpha))
}
pub fn bind_layers(t: &mut Transcript, layers: &[LayerRoots]) {
    t.absorb_bytes(&(layers.len() as u64).to_le_bytes());
    for r in layers {
        bind_root(t, &r.p);
        bind_root(t, &r.q);
    }
}
#[derive(Clone)]
pub enum Relation {
    Tree {
        variables: usize,
        parent: LayerRoots,
        child: LayerRoots,
    },
    Root {
        witness: LayerRoots,
        table: LayerRoots,
        inverses: Root,
    },
}
impl Relation {
    pub fn variables(&self) -> usize {
        match self {
            Self::Tree { variables, .. } => (*variables).max(1),
            Self::Root { .. } => 1,
        }
    }
    pub fn bind(&self, t: &mut Transcript) {
        match self {
            Self::Tree {
                variables,
                parent,
                child,
            } => {
                t.absorb_bytes(b"fraction-tree-layer");
                t.absorb_bytes(&(*variables as u64).to_le_bytes());
                for r in [&parent.p, &parent.q, &child.p, &child.q] {
                    bind_root(t, r);
                }
            }
            Self::Root {
                witness,
                table,
                inverses,
            } => {
                t.absorb_bytes(b"hidden-root-cross-product-and-nonzero");
                for r in [&witness.p, &witness.q, &table.p, &table.q, inverses] {
                    bind_root(t, r);
                }
            }
        }
    }
    pub fn evaluate(&self, v: &[E; 6], lambda: E) -> E {
        match self {
            Self::Tree { .. } => v[0] - v[2] * v[5] - v[4] * v[3] + lambda * (v[1] - v[3] * v[5]),
            Self::Root { .. } => {
                v[0] * v[3] - v[2] * v[1]
                    + lambda * (v[1] * v[4] - E::one())
                    + lambda * lambda * (v[3] * v[5] - E::one())
            }
        }
    }
    /// The six committed views evaluated by a terminal challenge. A zero-width
    /// tree level uses a dummy sumcheck variable; its views remain constant.
    pub fn views(&self, point: &[E]) -> Result<Vec<(Root, Vec<E>)>, Error> {
        if point.len() != self.variables() {
            return Err(Error::Shape);
        }
        Ok(match self {
            Self::Tree {
                variables,
                parent,
                child,
            } => {
                let p = point[..*variables].to_vec();
                let mut left = vec![E::zero()];
                left.extend_from_slice(&p);
                let mut right = vec![E::one()];
                right.extend_from_slice(&p);
                vec![
                    (parent.p.clone(), p.clone()),
                    (parent.q.clone(), p),
                    (child.p.clone(), left.clone()),
                    (child.q.clone(), left),
                    (child.p.clone(), right.clone()),
                    (child.q.clone(), right),
                ]
            }
            Self::Root {
                witness,
                table,
                inverses,
            } => vec![
                (witness.p.clone(), vec![]),
                (witness.q.clone(), vec![]),
                (table.p.clone(), vec![]),
                (table.q.clone(), vec![]),
                (inverses.clone(), vec![E::zero()]),
                (inverses.clone(), vec![E::one()]),
            ],
        })
    }
}
pub fn extension_form(root: &Root, point: &[E], scale: E) -> Result<Functional, Error> {
    if root.variables < pcs::MIN_VARIABLES || point.len() >= root.variables {
        return Err(Error::Shape);
    }
    let mut p = point.to_vec();
    p.resize(root.variables - 1, E::zero());
    p.push(E::new(B::zero(), B::one()));
    masking::mle_form(root, &p, scale).map_err(|_| Error::Opening)
}
pub fn base_form(root: &Root, point: &[E], scale: E) -> Result<Functional, Error> {
    masking::mle_form(root, point, scale).map_err(|_| Error::Opening)
}
/// Merge repeated root views before opening so each physical root is charged
/// once. These regular GKR views have a common row vector and differing columns.
pub fn merge_forms(
    entries: Vec<(Root, Functional)>,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let mut roots: Vec<Root> = vec![];
    let mut forms: Vec<Functional> = vec![];
    for (root, form) in entries {
        if let Some(i) = roots.iter().position(|r| same_root(r, &root)) {
            if forms[i].row != form.row || forms[i].column.len() != form.column.len() {
                return Err(Error::Shape);
            }
            for (a, b) in forms[i].column.iter_mut().zip(form.column) {
                *a += b;
            }
        } else {
            roots.push(root);
            forms.push(form);
        }
    }
    Ok((roots, forms))
}
pub fn terminal_forms(
    relation: &Relation,
    p: &RelationProof,
    r: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    terminal_forms_with_profile(relation, p, r, k, MaskProfile::SeparateV1)
}
pub fn terminal_forms_with_profile(
    relation: &Relation,
    p: &RelationProof,
    r: &[E],
    k: E,
    profile: MaskProfile,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let views = relation.views(r)?;
    let mut entries = vec![];
    let mut power = E::one();
    let mut weights = vec![E::zero(); ALGEBRA_COEFFICIENTS];
    let basis = [E::one(), r[0], r[0] * r[0]];
    for (i, (root, point)) in views.into_iter().enumerate() {
        entries.push((root.clone(), extension_form(&root, &point, power)?));
        for j in 0..3 {
            weights[3 * i + j] = power * z(r[0]) * basis[j];
        }
        power *= k;
    }
    let mut g = masking::additive_basis(r.len(), DEGREE, Some(r)).map_err(|_| Error::Shape)?;
    for v in &mut g {
        *v *= power;
    }
    match profile {
        MaskProfile::SeparateV1 => {
            entries.push((
                p.algebra.clone(),
                masking::coefficient_form(&p.algebra, &weights).map_err(|_| Error::Shape)?,
            ));
            entries.push((
                p.additive.clone(),
                masking::coefficient_form(&p.additive, &g).map_err(|_| Error::Shape)?,
            ));
        }
        MaskProfile::PackedV1 => {
            if !same_root(&p.algebra, &p.additive) {
                return Err(Error::Commitment);
            }
            let weights = packed_weights(r.len(), &weights, &g)?;
            entries.push((
                p.algebra.clone(),
                masking::coefficient_form(&p.algebra, &weights).map_err(|_| Error::Shape)?,
            ));
        }
    }
    merge_forms(entries)
}
pub fn absorb_terminals(t: &mut Transcript, p: &RelationProof) {
    masking::absorb_claims(t, b"private-gkr-terminals", &p.masked_values);
    masking::absorb_claims(t, b"private-gkr-additive", &[p.additive_at]);
}
pub fn terminal_claim(p: &RelationProof, k: E) -> E {
    let mut power = E::one();
    let mut sum = E::zero();
    for v in p.masked_values {
        sum += power * v;
        power *= k;
    }
    sum + power * p.additive_at
}
pub fn relation_challenges(
    relation: &Relation,
    p: &RelationProof,
    t: &mut Transcript,
) -> Result<(Vec<E>, E), Error> {
    relation_challenges_with_profile(relation, p, t, MaskProfile::SeparateV1)
}
pub fn relation_challenges_with_profile(
    relation: &Relation,
    p: &RelationProof,
    t: &mut Transcript,
    profile: MaskProfile,
) -> Result<(Vec<E>, E), Error> {
    validate_root(&p.algebra, pcs::MIN_VARIABLES)?;
    validate_root(&p.additive, pcs::MIN_VARIABLES)?;
    if profile == MaskProfile::PackedV1 {
        let count = packed_coefficient_count(relation.variables())?;
        if !same_root(&p.algebra, &p.additive) {
            return Err(Error::Commitment);
        }
        let views = relation.views(&vec![E::zero(); relation.variables()])?;
        if views
            .iter()
            .any(|(r, _)| r.commitment.root == p.algebra.commitment.root)
        {
            return Err(Error::Commitment);
        }
        t.absorb_bytes(b"packed-mask-layout:A18-then-G1+10n;two-half-E;v1");
        for number in [relation.variables(), ALGEBRA_COEFFICIENTS, count] {
            t.absorb_bytes(&(number as u64).to_le_bytes());
        }
    }
    relation.bind(t);
    bind_root(t, &p.algebra);
    if profile == MaskProfile::SeparateV1 {
        bind_root(t, &p.additive);
    }
    let tau = (0..relation.variables())
        .map(|_| challenge_goldilocks2(t))
        .collect();
    let lambda = masking::nonzero_challenge(t);
    Ok((tau, lambda))
}
pub fn verify_relation(
    relation: &Relation,
    p: &RelationProof,
    t: &mut Transcript,
) -> Result<(), Error> {
    verify_relation_with_profile(relation, p, t, MaskProfile::SeparateV1)
}
pub fn verify_relation_with_profile(
    relation: &Relation,
    p: &RelationProof,
    t: &mut Transcript,
    profile: MaskProfile,
) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_relation_with_profile_and_backend(relation, p, t, profile, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_relation_with_profile_and_backend(
    relation: &Relation,
    p: &RelationProof,
    t: &mut Transcript,
    profile: MaskProfile,

    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let (tau, lambda) = relation_challenges_with_profile(relation, p, t, profile)?;
    let f = if profile == MaskProfile::PackedV1 {
        packed_mask_form(p, relation.variables())?
    } else {
        masking::coefficient_form(
            &p.additive,
            &masking::additive_basis(relation.variables(), DEGREE, None)
                .map_err(|_| Error::Shape)?,
        )
        .map_err(|_| Error::Shape)?
    };
    backend
        .verify(
            &[p.additive.clone()],
            &[f],
            p.mask_sum,
            profile.mask_context(),
            &p.mask_sum_open,
            t,
        )
        .map_err(|_| Error::Opening)?;
    let rho = masking::nonzero_challenge(t);
    let out = sc::verify(
        rho * p.mask_sum,
        Parameters {
            variables: relation.variables(),
            degree: DEGREE,
        },
        profile.layer_context(),
        &p.sumcheck,
        t,
    )
    .map_err(|_| Error::Sumcheck)?;
    if z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    if out.value
        != eq_eval(&tau, &out.point) * relation.evaluate(&p.masked_values, lambda)
            + rho * p.additive_at
    {
        return Err(Error::Terminal);
    }
    absorb_terminals(t, p);
    let k = masking::nonzero_challenge(t);
    let (roots, forms) = terminal_forms_with_profile(relation, p, &out.point, k, profile)?;
    backend
        .verify(
            &roots,
            &forms,
            terminal_claim(p, k),
            profile.auth_context(),
            &p.terminal_open,
            t,
        )
        .map_err(|_| Error::Opening)
}
/// Authenticate all leaf equations with one zero-disclosure linear opening.
pub fn leaf_forms(
    st: &Statement,
    p: &Proof,
    alpha: E,
    t: &mut Transcript,
) -> Result<(Vec<Root>, Vec<Functional>, E), Error> {
    let n = st.variables()?;
    let rw: Vec<E> = (0..n).map(|_| challenge_goldilocks2(t)).collect();
    let rt: Vec<E> = (0..TABLE_VARIABLES)
        .map(|_| challenge_goldilocks2(t))
        .collect();
    let k = masking::nonzero_challenge(t);
    let w = p.witness_layers.last().ok_or(Error::Shape)?;
    let tab = p.table_layers.last().ok_or(Error::Shape)?;
    let weights = [E::one(), k, k * k, k * k * k];
    // Pw=1; Qw+query=alpha; Pt=m; Qt=alpha-public_table.
    let entries = vec![
        (w.p.clone(), extension_form(&w.p, &rw, weights[0])?),
        (w.q.clone(), extension_form(&w.q, &rw, weights[1])?),
        (
            st.query_root.clone(),
            base_form(&st.query_root, &rw, weights[1])?,
        ),
        (tab.p.clone(), extension_form(&tab.p, &rt, weights[2])?),
        (
            p.multiplicities.clone(),
            base_form(&p.multiplicities, &rt, -weights[2])?,
        ),
        (tab.q.clone(), extension_form(&tab.q, &rt, weights[3])?),
    ];
    // The MLE of table[i]=i is simply sum_j 2^j*r_j.
    let table_at: E = rt
        .iter()
        .enumerate()
        .map(|(i, r)| *r * E::from(1u64 << i))
        .sum();
    let claim = E::one() + k * alpha + k * k * k * (alpha - table_at);
    let (roots, forms) = merge_forms(entries)?;
    Ok((roots, forms, claim))
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    verify_with_profile(st, p, MaskProfile::SeparateV1)
}
pub fn verify_with_profile(st: &Statement, p: &Proof, profile: MaskProfile) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_with_profile_and_backend(st, p, profile, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_with_profile_and_backend(
    st: &Statement,
    p: &Proof,
    profile: MaskProfile,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    if profile == MaskProfile::PackedV1
        && st.query_root.commitment.root == p.multiplicities.commitment.root
    {
        return Err(Error::Commitment);
    }
    validate_profile_roots(
        profile,
        &p.witness_layers,
        &p.table_layers,
        &p.inverses,
        &p.root_relation,
        &p.witness_relations,
        &p.table_relations,
        &[&st.query_root, &p.multiplicities],
    )?;
    let n = st.variables()?;
    if p.witness_layers.len() != n + 1
        || p.table_layers.len() != TABLE_VARIABLES + 1
        || p.witness_relations.len() != n
        || p.table_relations.len() != TABLE_VARIABLES
    {
        return Err(Error::Shape);
    }
    for layers in [&p.witness_layers, &p.table_layers] {
        for (k, r) in layers.iter().enumerate() {
            validate_root(&r.p, extension_variables(k))?;
            validate_root(&r.q, extension_variables(k))?;
        }
    }
    validate_root(&p.inverses, pcs::MIN_VARIABLES)?;
    let (mut t, alpha) = seed_with_profile(st, &p.multiplicities, profile)?;
    bind_layers(&mut t, &p.witness_layers);
    bind_layers(&mut t, &p.table_layers);
    bind_root(&mut t, &p.inverses);
    let root = Relation::Root {
        witness: p.witness_layers[0].clone(),
        table: p.table_layers[0].clone(),
        inverses: p.inverses.clone(),
    };
    verify_relation_with_profile_and_backend(&root, &p.root_relation, &mut t, profile, backend)?;
    for (layers, proofs) in [
        (&p.witness_layers, &p.witness_relations),
        (&p.table_layers, &p.table_relations),
    ] {
        for (k, proof) in proofs.iter().enumerate() {
            let relation = Relation::Tree {
                variables: k,
                parent: layers[k].clone(),
                child: layers[k + 1].clone(),
            };
            verify_relation_with_profile_and_backend(&relation, proof, &mut t, profile, backend)?;
        }
    }
    let (roots, forms, claim) = leaf_forms(st, p, alpha, &mut t)?;
    backend
        .verify(&roots, &forms, claim, LEAF_CONTEXT, &p.leaf_open, &mut t)
        .map_err(|_| Error::Opening)
}

/// New-profile ownership rule: one mask allocation per relation, never a
/// source allocation or another relation's mask. References are not allocations.
pub fn validate_profile_roots(
    profile: MaskProfile,
    witness: &[LayerRoots],
    table: &[LayerRoots],
    inverse: &Root,
    root_relation: &RelationProof,
    witness_relations: &[RelationProof],
    table_relations: &[RelationProof],
    external: &[&Root],
) -> Result<(), Error> {
    if profile == MaskProfile::SeparateV1 {
        return Ok(());
    }
    let mut seen = std::collections::HashSet::new();
    let mut source_metadata = std::collections::HashMap::new();
    for root in external {
        let metadata = (root.variables, root.commitment.hide);
        if source_metadata
            .insert(root.commitment.root, metadata)
            .is_some_and(|prior| prior != metadata)
        {
            return Err(Error::Commitment);
        }
        seen.insert(root.commitment.root);
    }
    for root in witness
        .iter()
        .chain(table)
        .flat_map(|x| [&x.p, &x.q])
        .chain(std::iter::once(inverse))
    {
        if !seen.insert(root.commitment.root) {
            return Err(Error::Commitment);
        }
    }
    for relation in std::iter::once(root_relation)
        .chain(witness_relations)
        .chain(table_relations)
    {
        if !same_root(&relation.algebra, &relation.additive)
            || !seen.insert(relation.algebra.commitment.root)
        {
            return Err(Error::Commitment);
        }
    }
    Ok(())
}

// Canonical bounded wire encoding. Framing never authenticates the expected
// statement: callers must retain their approved Statement and call verify.
pub const MAX_PROOF_BYTES: usize = 1 << 30;
const MAGIC: &[u8; 8] = b"AWLPGK01";
const COMPACT_MAGIC: &[u8; 8] = b"AWLPGK04";
fn proof_magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    proof_magic_with_profile(encoding, MaskProfile::SeparateV1)
}
fn proof_magic_with_profile(encoding: PcsEncoding, profile: MaskProfile) -> &'static [u8; 8] {
    if profile == MaskProfile::PackedV1 {
        return match encoding {
            PcsEncoding::LegacyV3 => b"AWLPGP01",
            PcsEncoding::CompactV4 => b"AWLPGP04",
        };
    }
    match encoding {
        PcsEncoding::LegacyV3 => MAGIC,
        PcsEncoding::CompactV4 => COMPACT_MAGIC,
    }
}
const STATEMENT_MAGIC: &[u8; 8] = b"AWLPGS01";
use crate::adamw_pcs_wire::PcsEncoding;
use crate::proof_codec::{get_e, put_e};
use zkml_verifier::wire::{self, Reader, WireError};

/// Allocation-free checked accounting of the unchanged expanded legacy format.
pub(crate) struct LegacyBudget {
    used: usize,
    limit: usize,
}
impl LegacyBudget {
    pub(crate) fn new(initial: usize, limit: usize) -> Result<Self, WireError> {
        let mut value = Self { used: 0, limit };
        value.add(initial)?;
        Ok(value)
    }
    pub(crate) fn add(&mut self, bytes: usize) -> Result<(), WireError> {
        self.used = self.used.checked_add(bytes).ok_or(WireError::BadLength)?;
        if self.used > self.limit {
            return Err(WireError::BadLength);
        }
        Ok(())
    }
    pub(crate) fn total(self) -> usize {
        self.used
    }
}
pub(crate) fn sum_legacy_lengths(
    parts: impl IntoIterator<Item = usize>,
) -> Result<usize, WireError> {
    let mut budget = LegacyBudget::new(0, usize::MAX)?;
    for part in parts {
        budget.add(part)?;
    }
    Ok(budget.total())
}
pub(crate) fn sumcheck_legacy_encoded_len(p: &sc::Proof) -> Result<usize, WireError> {
    let mut size = LegacyBudget::new(8, usize::MAX)?;
    for round in &p.rounds {
        size.add(8)?;
        size.add(round.len().checked_mul(16).ok_or(WireError::BadLength)?)?;
    }
    Ok(size.total())
}
pub(crate) fn relation_legacy_encoded_len(p: &RelationProof) -> Result<usize, WireError> {
    sum_legacy_lengths([
        82,
        16,
        8,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.mask_sum_open)?,
        sumcheck_legacy_encoded_len(&p.sumcheck)?,
        96,
        16,
        8,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.terminal_open)?,
    ])
}
pub(crate) fn layers_legacy_encoded_len(layers: &[LayerRoots]) -> Result<usize, WireError> {
    sum_legacy_lengths([8, layers.len().checked_mul(82).ok_or(WireError::BadLength)?])
}
pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    let mut size = LegacyBudget::new(114, usize::MAX)?;
    size.add(layers_legacy_encoded_len(&p.witness_layers)?)?;
    size.add(layers_legacy_encoded_len(&p.table_layers)?)?;
    size.add(relation_legacy_encoded_len(&p.root_relation)?)?;
    for relation in p.witness_relations.iter().chain(&p.table_relations) {
        size.add(relation_legacy_encoded_len(relation)?)?;
    }
    size.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(
        &p.leaf_open,
    )?)?;
    Ok(size.total())
}

pub(crate) fn bounded_len(
    r: &mut Reader<'_>,
    maximum: usize,
    stride: usize,
) -> Result<usize, WireError> {
    let n = r.read_len()?;
    if stride == 0 || n > maximum || n > r.remaining() / stride {
        return Err(WireError::BadLength);
    }
    Ok(n)
}
pub(crate) fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
pub(crate) fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = r.arr32()?;
    let value = Root {
        variables,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding(root, hide),
    };
    pcs::geometry(&value).map_err(|_| WireError::NonCanonical)?;
    Ok(value)
}
/// Append a length-prefixed child without retaining an intermediate buffer.
/// The closure is an internal encoder and must append rather than truncate.
pub(crate) fn put_length_prefixed(out: &mut Vec<u8>, append: impl FnOnce(&mut Vec<u8>)) {
    let prefix = out.len();
    let end = prefix.checked_add(8).expect("length prefix offset");
    out.extend_from_slice(&[0; 8]);
    let start = out.len();
    append(out);
    let bytes = out.len().checked_sub(start).expect("encoder only appends");
    let bytes = u64::try_from(bytes).expect("wire length fits u64");
    out.get_mut(prefix..end)
        .expect("reserved length prefix")
        .copy_from_slice(&bytes.to_le_bytes());
}
pub(crate) fn put_joint(out: &mut Vec<u8>, proof: &pcs::Proof) {
    put_joint_with_pcs_encoding(out, proof, PcsEncoding::LegacyV3);
}
pub(crate) fn put_joint_with_pcs_encoding(
    out: &mut Vec<u8>,
    proof: &pcs::Proof,
    encoding: PcsEncoding,
) {
    match encoding {
        PcsEncoding::LegacyV3 => {
            wire::put_bytes(out, &crate::adamw_pcs_wire::joint_to_bytes(proof))
        }
        PcsEncoding::CompactV4 => put_length_prefixed(out, |out| {
            crate::adamw_pcs_wire::joint_append_with_encoding(out, proof, encoding)
        }),
    }
}
pub(crate) fn get_joint(r: &mut Reader<'_>, roots: usize) -> Result<pcs::Proof, WireError> {
    get_joint_with_pcs_encoding(r, roots, PcsEncoding::LegacyV3)
}
pub(crate) fn get_joint_with_pcs_encoding(
    r: &mut Reader<'_>,
    roots: usize,
    encoding: PcsEncoding,
) -> Result<pcs::Proof, WireError> {
    let n = bounded_len(r, crate::adamw_pcs_wire::MAX_PACKET_BYTES, 1)?;
    crate::adamw_pcs_wire::joint_from_bytes_with_encoding(r.take(n)?, roots, encoding)
}
pub(crate) fn put_relation(out: &mut Vec<u8>, p: &RelationProof) {
    put_relation_with_pcs_encoding(out, p, PcsEncoding::LegacyV3);
}
pub(crate) fn put_relation_with_pcs_encoding(
    out: &mut Vec<u8>,
    p: &RelationProof,
    encoding: PcsEncoding,
) {
    put_relation_with_profile(out, p, encoding, MaskProfile::SeparateV1)
}
pub(crate) fn put_relation_with_profile(
    out: &mut Vec<u8>,
    p: &RelationProof,
    encoding: PcsEncoding,
    profile: MaskProfile,
) {
    if profile == MaskProfile::PackedV1 {
        assert!(
            same_root(&p.algebra, &p.additive),
            "packed encoder requires one physical helper"
        );
        let n = p.sumcheck.rounds.len();
        assert!(
            packed_coefficient_count(n).is_ok(),
            "packed relation dimension"
        );
        out.extend_from_slice(b"GKRPMK01");
        for v in [
            n,
            ALGEBRA_COEFFICIENTS,
            ALGEBRA_COEFFICIENTS,
            1 + (DEGREE + 1) * n,
        ] {
            wire::put_usize(out, v);
        }
    }
    put_root(out, &p.algebra);
    if profile == MaskProfile::SeparateV1 {
        put_root(out, &p.additive);
    }
    put_e(out, p.mask_sum);
    put_joint_with_pcs_encoding(out, &p.mask_sum_open, encoding);
    wire::put_len(out, p.sumcheck.rounds.len());
    for round in &p.sumcheck.rounds {
        wire::put_len(out, round.len());
        for &v in round {
            put_e(out, v);
        }
    }
    for v in p.masked_values {
        put_e(out, v);
    }
    put_e(out, p.additive_at);
    put_joint_with_pcs_encoding(out, &p.terminal_open, encoding);
}
pub(crate) fn get_relation(
    r: &mut Reader<'_>,
    variables: usize,
    terminal_roots: usize,
) -> Result<RelationProof, WireError> {
    get_relation_with_pcs_encoding(r, variables, terminal_roots, PcsEncoding::LegacyV3)
}
pub(crate) fn get_relation_with_pcs_encoding(
    r: &mut Reader<'_>,
    variables: usize,
    terminal_roots: usize,
    encoding: PcsEncoding,
) -> Result<RelationProof, WireError> {
    get_relation_with_profile(
        r,
        variables,
        terminal_roots,
        encoding,
        MaskProfile::SeparateV1,
    )
}
pub(crate) fn get_relation_with_profile(
    r: &mut Reader<'_>,
    variables: usize,
    terminal_roots: usize,
    encoding: PcsEncoding,
    profile: MaskProfile,
) -> Result<RelationProof, WireError> {
    if profile == MaskProfile::PackedV1 {
        packed_coefficient_count(variables).map_err(|_| WireError::NonCanonical)?;
        if r.take(8)? != b"GKRPMK01" {
            return Err(WireError::BadFraming);
        }
        for v in [
            variables,
            ALGEBRA_COEFFICIENTS,
            ALGEBRA_COEFFICIENTS,
            1 + (DEGREE + 1) * variables,
        ] {
            if r.usize()? != v {
                return Err(WireError::NonCanonical);
            }
        }
    }
    let algebra = get_root(r)?;
    let additive = if profile == MaskProfile::PackedV1 {
        algebra.clone()
    } else {
        get_root(r)?
    };
    validate_root(&algebra, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    validate_root(&additive, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    let mask_sum = get_e(r)?;
    let mask_sum_open = get_joint_with_pcs_encoding(r, 1, encoding)?;
    let count = bounded_len(
        r,
        if profile == MaskProfile::PackedV1 {
            23
        } else {
            MAX_QUERY_VARIABLES
        },
        8 + (DEGREE + 1) * 16,
    )?;
    if count != variables {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(count);
    for _ in 0..count {
        let width = bounded_len(r, DEGREE + 1, 16)?;
        if width != DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..width)
                .map(|_| get_e(r))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let masked_values = [
        get_e(r)?,
        get_e(r)?,
        get_e(r)?,
        get_e(r)?,
        get_e(r)?,
        get_e(r)?,
    ];
    let additive_at = get_e(r)?;
    let count = terminal_roots
        .checked_sub(usize::from(profile == MaskProfile::PackedV1))
        .ok_or(WireError::BadLength)?;
    let terminal_open = get_joint_with_pcs_encoding(r, count, encoding)?;
    Ok(RelationProof {
        algebra,
        additive,
        mask_sum,
        mask_sum_open,
        sumcheck: sc::Proof { rounds },
        masked_values,
        additive_at,
        terminal_open,
    })
}
pub(crate) fn put_layers(out: &mut Vec<u8>, layers: &[LayerRoots]) {
    wire::put_len(out, layers.len());
    for layer in layers {
        put_root(out, &layer.p);
        put_root(out, &layer.q);
    }
}
pub(crate) fn get_layers(
    r: &mut Reader<'_>,
    exact: Option<usize>,
) -> Result<Vec<LayerRoots>, WireError> {
    let count = bounded_len(r, MAX_QUERY_VARIABLES + 1, 82)?;
    if count == 0 || exact.is_some_and(|expected| count != expected) {
        return Err(WireError::BadLength);
    }
    let mut layers = Vec::with_capacity(count);
    for k in 0..count {
        let p = get_root(r)?;
        let q = get_root(r)?;
        validate_root(&p, extension_variables(k)).map_err(|_| WireError::NonCanonical)?;
        validate_root(&q, extension_variables(k)).map_err(|_| WireError::NonCanonical)?;
        layers.push(LayerRoots { p, q });
    }
    Ok(layers)
}
pub fn to_bytes(proof: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(proof, PcsEncoding::LegacyV3)
}
pub fn to_compact_bytes(proof: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(proof, PcsEncoding::CompactV4)
}
pub fn to_bytes_with_pcs_encoding(proof: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    append_with_pcs_encoding(&mut out, proof, encoding);
    out
}
pub(crate) fn append_with_pcs_encoding(out: &mut Vec<u8>, proof: &Proof, encoding: PcsEncoding) {
    append_with_profile(out, proof, encoding, MaskProfile::SeparateV1)
}
pub fn to_bytes_with_profile(
    proof: &Proof,
    encoding: PcsEncoding,
    profile: MaskProfile,
) -> Vec<u8> {
    let mut out = Vec::new();
    append_with_profile(&mut out, proof, encoding, profile);
    out
}
pub(crate) fn append_with_profile(
    out: &mut Vec<u8>,
    proof: &Proof,
    encoding: PcsEncoding,
    profile: MaskProfile,
) {
    out.extend_from_slice(proof_magic_with_profile(encoding, profile));
    put_root(out, &proof.multiplicities);
    put_layers(out, &proof.witness_layers);
    put_layers(out, &proof.table_layers);
    put_root(out, &proof.inverses);
    put_relation_with_profile(out, &proof.root_relation, encoding, profile);
    wire::put_len(out, proof.witness_relations.len());
    for p in &proof.witness_relations {
        put_relation_with_profile(out, p, encoding, profile);
    }
    wire::put_len(out, proof.table_relations.len());
    for p in &proof.table_relations {
        put_relation_with_profile(out, p, encoding, profile);
    }
    put_joint_with_pcs_encoding(out, &proof.leaf_open, encoding);
}
pub fn from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(bytes, PcsEncoding::LegacyV3)
}
pub fn from_compact_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(bytes, PcsEncoding::CompactV4)
}
pub fn from_bytes_with_pcs_encoding(
    bytes: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    from_bytes_with_profile(bytes, encoding, MaskProfile::SeparateV1)
}
pub fn from_bytes_with_profile(
    bytes: &[u8],
    encoding: PcsEncoding,
    profile: MaskProfile,
) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != proof_magic_with_profile(encoding, profile) {
        return Err(WireError::BadFraming);
    }
    let mut expanded = LegacyBudget::new(114, MAX_PROOF_BYTES)?;
    let multiplicities = get_root(&mut r)?;
    validate_root(&multiplicities, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    let witness_layers = get_layers(&mut r, None)?;
    expanded.add(layers_legacy_encoded_len(&witness_layers)?)?;
    let table_layers = get_layers(&mut r, Some(TABLE_VARIABLES + 1))?;
    expanded.add(layers_legacy_encoded_len(&table_layers)?)?;
    let inverses = get_root(&mut r)?;
    validate_root(&inverses, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    let root_relation = get_relation_with_profile(&mut r, 1, 7, encoding, profile)?;
    expanded.add(relation_legacy_encoded_len(&root_relation)?)?;
    let nw = bounded_len(&mut r, MAX_QUERY_VARIABLES, 1)?;
    if nw + 1 != witness_layers.len() {
        return Err(WireError::BadLength);
    }
    let witness_relations = (0..nw)
        .map(|k| {
            let relation = get_relation_with_profile(&mut r, k.max(1), 6, encoding, profile)?;
            expanded.add(relation_legacy_encoded_len(&relation)?)?;
            Ok(relation)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let nt = bounded_len(&mut r, TABLE_VARIABLES, 1)?;
    if nt != TABLE_VARIABLES {
        return Err(WireError::BadLength);
    }
    let table_relations = (0..nt)
        .map(|k| {
            let relation = get_relation_with_profile(&mut r, k.max(1), 6, encoding, profile)?;
            expanded.add(relation_legacy_encoded_len(&relation)?)?;
            Ok(relation)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let leaf_open = get_joint_with_pcs_encoding(&mut r, 6, encoding)?;
    expanded.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(&leaf_open)?)?;
    r.finish()?;
    Ok(Proof {
        multiplicities,
        witness_layers,
        table_layers,
        inverses,
        root_relation,
        witness_relations,
        table_relations,
        leaf_open,
    })
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_usize(&mut out, st.queries);
    put_root(&mut out, &st.query_root);
    wire::put_bytes(&mut out, &st.context);
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > pcs::MAX_CONTEXT + 128 {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let queries = r.usize()?;
    let query_root = get_root(&mut r)?;
    let n = bounded_len(&mut r, pcs::MAX_CONTEXT, 1)?;
    let context = r.take(n)?.to_vec();
    r.finish()?;
    let st = Statement {
        queries,
        query_root,
        context,
    };
    st.variables().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}

#[cfg(test)]
mod wire_tests {
    use super::*;
    #[test]
    fn private_logup_codec_rejects_unbounded_lengths_and_trailing_statement_bytes() {
        assert!(from_bytes(b"AWLPGK01").is_err());
        assert!(from_bytes(b"BADMAGIC").is_err());
        let st = Statement {
            queries: 4,
            query_root: Root {
                variables: pcs::MIN_VARIABLES,
                commitment: crate::hash_pcs::LigeroCommitment::with_hiding([1; 32], true),
            },
            context: b"context".to_vec(),
        };
        let bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(decoded.queries, 4);
        assert!(same_root(&decoded.query_root, &st.query_root));
        let mut trailing = bytes;
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        let mut giant = STATEMENT_MAGIC.to_vec();
        giant.extend(u64::MAX.to_le_bytes());
        assert!(statement_from_bytes(&giant).is_err());
    }
}

#[cfg(test)]
mod compact_expanded_size_tests {
    use super::*;
    #[test]
    fn checked_expanded_legacy_budget_enforces_caps_and_overflow_without_allocation() {
        let mut exact = LegacyBudget::new(3, 5).unwrap();
        exact.add(2).unwrap();
        assert!(matches!(exact.add(1), Err(WireError::BadLength)));
        assert!(matches!(LegacyBudget::new(6, 5), Err(WireError::BadLength)));
        let mut overflow = LegacyBudget::new(usize::MAX, usize::MAX).unwrap();
        assert!(matches!(overflow.add(1), Err(WireError::BadLength)));
        assert!(matches!(
            sum_legacy_lengths([usize::MAX, 1]),
            Err(WireError::BadLength)
        ));
    }
}

#[cfg(test)]
mod compact_buffer_tests {
    use super::*;
    #[test]
    fn compact_backpatch_matches_frozen_length_prefixed_copy_on_existing_buffers() {
        for prefix in [0usize, 1, 23] {
            for length in [0usize, 1, 8, 257, 65537] {
                let payload: Vec<u8> = (0..length).map(|i| (i % 251) as u8).collect();
                let mut expected = vec![0xa5; prefix];
                // Frozen old allocate-and-copy primitive, no append helper.
                wire::put_bytes(&mut expected, &payload);
                let mut actual = vec![0xa5; prefix];
                put_length_prefixed(&mut actual, |out| out.extend_from_slice(&payload));
                assert_eq!(actual, expected);
            }
        }
        let mut expected_child = b"child".to_vec();
        wire::put_bytes(&mut expected_child, b"grandchild");
        let mut expected = b"caller prefix".to_vec();
        wire::put_bytes(&mut expected, &expected_child);
        let mut actual = b"caller prefix".to_vec();
        put_length_prefixed(&mut actual, |out| {
            out.extend_from_slice(b"child");
            put_length_prefixed(out, |out| out.extend_from_slice(b"grandchild"));
        });
        assert_eq!(actual, expected);
    }
}

#[cfg(test)]
#[path = "adamw_logup_gkr/packed_tests.rs"]
mod packed_tests;
