//! Prover for private committed-layer byte LogUp/GKR.
//! Uses the original native PCS and masked structured sumcheck. No whole-tree
//! R1CS, clear multiplicities or public fraction-tree evaluation claims.
use crate::adamw_native_private_pcs::{self as native, FreshCommitment};
use crate::adamw_native_private_sumcheck::{AdditiveMask, LogupEvaluator, prove_logup_folded};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use crate::transcript::Transcript;
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use zkml_reduction::adamw::adamw_logup_gkr::{
    self as shared, Error, LayerRoots, Proof, Relation, RelationProof, Statement,
};
use zkml_reduction::adamw_gkr_encoding::extension_coefficients as packed;
use zkml_reduction::adamw_gkr_masking as masking;
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Functional, Root};
use zkml_reduction::adamw_native_sumcheck::{Parameters, Proof as SumcheckProof};

fn entropy() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
fn opening_error(e: pcs::Error) -> Error {
    if e == pcs::Error::OpeningBudget {
        Error::OpeningBudget
    } else {
        Error::Opening
    }
}
pub(crate) fn commit_extension(
    values: &[E],
    backend: &native::ProverBackend,
) -> Result<FreshCommitment, Error> {
    let msg = packed::pack(values, 1 << (pcs::MIN_VARIABLES - 1)).map_err(|_| Error::Shape)?;
    backend.commit(&msg).map_err(|_| Error::Commitment)
}
fn fresh_additive(n: usize, rng: &mut impl ark_std::rand::Rng) -> AdditiveMask {
    AdditiveMask {
        constant: E::rand(rng),
        coefficients: (0..n)
            .map(|_| (0..=shared::DEGREE).map(|_| E::rand(rng)).collect())
            .collect(),
    }
}
fn scaled(g: &AdditiveMask, s: E) -> AdditiveMask {
    AdditiveMask {
        constant: g.constant * s,
        coefficients: g
            .coefficients
            .iter()
            .map(|v| v.iter().map(|a| *a * s).collect())
            .collect(),
    }
}
fn empty_relation(algebra: Root, additive: Root) -> RelationProof {
    RelationProof {
        algebra,
        additive,
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: SumcheckProof { rounds: vec![] },
        masked_values: [E::zero(); 6],
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    }
}
pub(crate) fn open_roots(
    roots: &[Root],
    forms: &[Functional],
    states: &[&FreshCommitment],
    context: &[u8],
    t: &mut Transcript,
) -> Result<(E, pcs::Proof), Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result = open_roots_with_backend(roots, forms, states, context, t, &mut backend)?;
    backend.finish().map_err(opening_error)?;
    Ok(result)
}
pub(crate) fn open_roots_with_backend(
    roots: &[Root],
    forms: &[Functional],
    states: &[&FreshCommitment],
    context: &[u8],
    t: &mut Transcript,
    backend: &mut native::ProverBackend,
) -> Result<(E, pcs::Proof), Error> {
    let ordered: Vec<&FreshCommitment> = roots
        .iter()
        .map(|root| {
            states
                .iter()
                .copied()
                .find(|s| shared::same_root(root, &s.public_root()))
                .ok_or(Error::Commitment)
        })
        .collect::<Result<_, _>>()?;
    backend
        .open(&ordered, forms, context, t)
        .map_err(opening_error)
}
fn coefficient(c: &[E], i: usize, x: E) -> E {
    c[3 * i] + x * (c[3 * i + 1] + x * c[3 * i + 2])
}

/// Six virtual source tables are directly authenticated against regular views
/// of the original layer commitments. Node kernels are verifier-owned.
pub(crate) fn prove_relation(
    relation: &Relation,
    tables: [Vec<E>; 6],
    sources: [&FreshCommitment; 6],
    t: &mut Transcript,
) -> Result<RelationProof, Error> {
    prove_relation_with_profile(
        relation,
        tables,
        sources,
        t,
        shared::MaskProfile::SeparateV1,
    )
}
pub(crate) fn prove_relation_with_profile(
    relation: &Relation,
    tables: [Vec<E>; 6],
    sources: [&FreshCommitment; 6],
    t: &mut Transcript,
    profile: shared::MaskProfile,
) -> Result<RelationProof, Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result = prove_relation_with_profile_and_backend(
        relation,
        tables,
        sources,
        t,
        profile,
        &mut backend,
    )?;
    backend.finish().map_err(opening_error)?;
    Ok(result)
}
pub(crate) fn prove_relation_with_profile_and_backend(
    relation: &Relation,
    tables: [Vec<E>; 6],
    sources: [&FreshCommitment; 6],
    t: &mut Transcript,
    profile: shared::MaskProfile,
    backend: &mut native::ProverBackend,
) -> Result<RelationProof, Error> {
    let n = relation.variables();
    let length = 1usize << n;
    if tables.iter().any(|v| v.len() != length) {
        return Err(Error::Shape);
    }
    let mut rng = entropy()?;
    let coefficients: Vec<E> = (0..shared::ALGEBRA_COEFFICIENTS)
        .map(|_| E::rand(&mut rng))
        .collect();
    let g = fresh_additive(n, &mut rng);
    let gc: Vec<E> = std::iter::once(g.constant)
        .chain(g.coefficients.iter().flatten().copied())
        .collect();
    let packed_values;
    let algebra = match profile {
        shared::MaskProfile::SeparateV1 => commit_extension(&coefficients, backend)?,
        shared::MaskProfile::PackedV1 => {
            packed_values = shared::packed_weights(n, &coefficients, &gc)?;
            commit_extension(&packed_values, backend)?
        }
    };
    let additive = if profile == shared::MaskProfile::SeparateV1 {
        Some(commit_extension(&gc, backend)?)
    } else {
        None
    };
    let additive_state = additive.as_ref().unwrap_or(&algebra);
    let mut p = empty_relation(algebra.public_root(), additive_state.public_root());
    let (tau, lambda) = shared::relation_challenges_with_profile(relation, &p, t, profile)?;
    let basis = masking::additive_basis(n, shared::DEGREE, None).map_err(|_| Error::Shape)?;
    let mask_weights = match profile {
        shared::MaskProfile::SeparateV1 => basis,
        shared::MaskProfile::PackedV1 => {
            shared::packed_weights(n, &[E::zero(); shared::ALGEBRA_COEFFICIENTS], &basis)?
        }
    };
    let mask_form =
        masking::coefficient_form(&p.additive, &mask_weights).map_err(|_| Error::Shape)?;
    let (sum, sum_open) = backend
        .open(&[additive_state], &[mask_form], profile.mask_context(), t)
        .map_err(opening_error)?;
    if sum != g.boolean_cube_sum().map_err(|_| Error::Sumcheck)? {
        return Err(Error::Terminal);
    }
    p.mask_sum = sum;
    p.mask_sum_open = sum_open;
    let rho = masking::nonzero_challenge(t);
    let mut inputs = tables.to_vec();
    inputs.push(eq_weights(&tau));
    let evaluator = LogupEvaluator::new(relation, lambda, &coefficients).ok_or(Error::Shape)?;
    let (proof, out) = prove_logup_folded(
        rho * sum,
        Parameters {
            variables: n,
            degree: shared::DEGREE,
        },
        profile.layer_context(),
        t,
        inputs,
        &scaled(&g, rho),
        &evaluator,
    )
    .map_err(|_| Error::Sumcheck)?;
    if masking::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    p.sumcheck = proof;
    for (i, table) in tables.iter().enumerate() {
        p.masked_values[i] = crate::sumcheck_ext::eval_ext_mle(table, &out.point)
            + masking::z(out.point[0]) * coefficient(&coefficients, i, out.point[0]);
    }
    p.additive_at = g.evaluate(&out.point).map_err(|_| Error::Sumcheck)?;
    shared::absorb_terminals(t, &p);
    let k = masking::nonzero_challenge(t);
    let (roots, forms) = shared::terminal_forms_with_profile(relation, &p, &out.point, k, profile)?;
    let mut states = sources.to_vec();
    states.push(&algebra);
    states.extend(additive.iter());
    let (claim, opening) =
        open_roots_with_backend(&roots, &forms, &states, profile.auth_context(), t, backend)?;
    if profile == shared::MaskProfile::PackedV1 && algebra.openings_used() != 2 {
        return Err(Error::OpeningBudget);
    }
    if claim != shared::terminal_claim(&p, k) {
        return Err(Error::Terminal);
    }
    p.terminal_open = opening;
    Ok(p)
}
pub(crate) struct LiveLayer {
    pub(crate) p: Vec<E>,
    pub(crate) q: Vec<E>,
    pub(crate) pc: FreshCommitment,
    pub(crate) qc: FreshCommitment,
}
impl LiveLayer {
    pub(crate) fn roots(&self) -> LayerRoots {
        LayerRoots {
            p: self.pc.public_root(),
            q: self.qc.public_root(),
        }
    }
}
pub(crate) fn tree(
    p: Vec<E>,
    q: Vec<E>,
    backend: &native::ProverBackend,
) -> Result<Vec<LiveLayer>, Error> {
    if p.is_empty() || !p.len().is_power_of_two() || p.len() != q.len() {
        return Err(Error::Shape);
    }
    let mut raw = vec![(p, q)];
    while raw.last().unwrap().0.len() > 1 {
        let (p, q) = raw.last().unwrap();
        let count = p.len() / 2;
        let np = (0..count)
            .map(|i| p[2 * i] * q[2 * i + 1] + p[2 * i + 1] * q[2 * i])
            .collect();
        let nq = (0..count).map(|i| q[2 * i] * q[2 * i + 1]).collect();
        raw.push((np, nq));
    }
    raw.reverse();
    raw.into_iter()
        .map(|(p, q)| {
            let pc = commit_extension(&p, backend)?;
            let qc = commit_extension(&q, backend)?;
            Ok(LiveLayer { p, q, pc, qc })
        })
        .collect()
}
pub(crate) fn tree_tables(k: usize, parent: &LiveLayer, child: &LiveLayer) -> [Vec<E>; 6] {
    let mut values = [
        parent.p.clone(),
        parent.q.clone(),
        child.p.iter().step_by(2).copied().collect(),
        child.q.iter().step_by(2).copied().collect(),
        child.p.iter().skip(1).step_by(2).copied().collect(),
        child.q.iter().skip(1).step_by(2).copied().collect(),
    ];
    if k == 0 {
        for v in &mut values {
            v.push(v[0]);
        }
    }
    values
}

/// Prove all supplied base-field query entries belong to the byte table. The
/// same query_root must be privately joined to the approved AdamW wire list by
/// the enclosing verifier. This API alone is not a training provenance proof.
pub fn prove(
    st: &Statement,
    query_values: &[B],
    query_state: &FreshCommitment,
) -> Result<Proof, Error> {
    prove_with_profile(
        st,
        query_values,
        query_state,
        shared::MaskProfile::SeparateV1,
    )
}
pub fn prove_with_profile(
    st: &Statement,
    query_values: &[B],
    query_state: &FreshCommitment,
    profile: shared::MaskProfile,
) -> Result<Proof, Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result =
        prove_with_profile_and_backend(st, query_values, query_state, profile, &mut backend)?;
    backend.finish().map_err(opening_error)?;
    Ok(result)
}
pub fn prove_with_profile_and_backend(
    st: &Statement,
    query_values: &[B],
    query_state: &FreshCommitment,
    profile: shared::MaskProfile,

    backend: &mut native::ProverBackend,
) -> Result<Proof, Error> {
    let n = st.variables()?;
    if query_values.len() != st.queries
        || !shared::same_root(&st.query_root, &query_state.public_root())
    {
        return Err(Error::Shape);
    }
    let mut counts = vec![0u64; shared::TABLE_SIZE];
    for value in query_values {
        let integer = value.into_bigint().0[0];
        if integer >= shared::TABLE_SIZE as u64 {
            return Err(Error::OutsideTable);
        }
        counts[integer as usize] += 1;
    }
    let m_values: Vec<B> = counts.iter().map(|v| B::from(*v)).collect();
    let m = backend.commit(&m_values).map_err(|_| Error::Commitment)?;
    let (mut transcript, alpha) = shared::seed_with_profile(st, &m.public_root(), profile)?;
    let witness = tree(
        vec![E::one(); st.queries],
        query_values.iter().map(|v| alpha - lift(*v)).collect(),
        backend,
    )?;
    let table = tree(
        m_values.iter().copied().map(lift).collect(),
        (0..shared::TABLE_SIZE)
            .map(|i| alpha - E::from(i as u64))
            .collect(),
        backend,
    )?;
    if witness[0].p[0] * table[0].q[0] != table[0].p[0] * witness[0].q[0] {
        return Err(Error::Terminal);
    }
    let inv_values = [
        witness[0].q[0].inverse().ok_or(Error::Terminal)?,
        table[0].q[0].inverse().ok_or(Error::Terminal)?,
    ];
    let inverses = commit_extension(&inv_values, backend)?;
    let w_roots: Vec<_> = witness.iter().map(LiveLayer::roots).collect();
    let t_roots: Vec<_> = table.iter().map(LiveLayer::roots).collect();
    shared::bind_layers(&mut transcript, &w_roots);
    shared::bind_layers(&mut transcript, &t_roots);
    shared::bind_root(&mut transcript, &inverses.public_root());
    let root_relation = Relation::Root {
        witness: w_roots[0].clone(),
        table: t_roots[0].clone(),
        inverses: inverses.public_root(),
    };
    let root_values = [
        witness[0].p[0],
        witness[0].q[0],
        table[0].p[0],
        table[0].q[0],
        inv_values[0],
        inv_values[1],
    ];
    let root = prove_relation_with_profile_and_backend(
        &root_relation,
        root_values.map(|v| vec![v; 2]),
        [
            &witness[0].pc,
            &witness[0].qc,
            &table[0].pc,
            &table[0].qc,
            &inverses,
            &inverses,
        ],
        &mut transcript,
        profile,
        backend,
    )?;
    let mut witness_proofs = Vec::with_capacity(n);
    let mut table_proofs = Vec::with_capacity(shared::TABLE_VARIABLES);
    for (layers, output) in [(&witness, &mut witness_proofs), (&table, &mut table_proofs)] {
        for k in 0..layers.len() - 1 {
            let (parent, child) = (&layers[k], &layers[k + 1]);
            let relation = Relation::Tree {
                variables: k,
                parent: parent.roots(),
                child: child.roots(),
            };
            output.push(prove_relation_with_profile_and_backend(
                &relation,
                tree_tables(k, parent, child),
                [
                    &parent.pc, &parent.qc, &child.pc, &child.qc, &child.pc, &child.qc,
                ],
                &mut transcript,
                profile,
                backend,
            )?);
        }
    }
    let mut proof = Proof {
        multiplicities: m.public_root(),
        witness_layers: w_roots,
        table_layers: t_roots,
        inverses: inverses.public_root(),
        root_relation: root,
        witness_relations: witness_proofs,
        table_relations: table_proofs,
        leaf_open: pcs::Proof { responses: vec![] },
    };
    let (roots, forms, expected) = shared::leaf_forms(st, &proof, alpha, &mut transcript)?;
    let w = witness.last().ok_or(Error::Shape)?;
    let tab = table.last().ok_or(Error::Shape)?;
    let (claim, opening) = open_roots_with_backend(
        &roots,
        &forms,
        &[&w.pc, &w.qc, query_state, &tab.pc, &m, &tab.qc],
        shared::LEAF_CONTEXT,
        &mut transcript,
        backend,
    )?;
    if claim != expected {
        return Err(Error::Terminal);
    }
    proof.leaf_open = opening;
    // Each live root participates in at most two layer authentications plus a
    // leaf/root join. The original atomic counters enforce the limit too.
    for layer in witness.iter().chain(&table) {
        if layer.pc.openings_used() > pcs::MAX_NATIVE_OPENINGS
            || layer.qc.openings_used() > pcs::MAX_NATIVE_OPENINGS
        {
            return Err(Error::OpeningBudget);
        }
    }
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fraction_tree_node_formula_and_zero_width_views() {
        let a = E::from(3u64);
        let b = E::from(5u64);
        let c = E::from(7u64);
        let d = E::from(11u64);
        assert_eq!(a * d + c * b, E::from(68u64));
        assert_eq!(b * d, E::from(55u64));
        let raw = vec![B::from(0u64), B::from(255u64), B::from(7u64), B::from(7u64)];
        let alpha = E::new(B::from(2u64), B::one());
        let denominator: Vec<_> = raw.iter().map(|v| alpha - lift(*v)).collect();
        assert!(denominator.iter().all(|d| !d.is_zero()));
    }
    #[test]
    #[ignore = "native private LogUp/GKR proof; run explicitly, one proof job"]
    fn native_private_byte_lookup_proves_and_rejects_altered_claims() {
        let values = vec![B::from(0u64), B::from(255u64), B::from(7u64), B::from(7u64)];
        let source = FreshCommitment::commit(&values).unwrap();
        let st = Statement {
            queries: values.len(),
            query_root: source.public_root(),
            context: b"private-byte-lookup-test".to_vec(),
        };
        let started = std::time::Instant::now();
        let p = prove(&st, &values, &source).unwrap();
        let proving_seconds = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        shared::verify(&st, &p).unwrap();
        let verification_seconds = started.elapsed().as_secs_f64();
        let bytes = shared::to_bytes(&p);
        let proof_bytes = bytes.len();
        let artifact_directory =
            std::env::var_os("ADAMW_LOGUP_ARTIFACT_DIR").map(std::path::PathBuf::from);
        if let Some(directory) = &artifact_directory {
            std::fs::create_dir_all(directory).unwrap();
            std::fs::write(
                directory.join("lookup.statement"),
                shared::statement_to_bytes(&st),
            )
            .unwrap();
            std::fs::write(directory.join("lookup.proof"), &bytes).unwrap();
        }
        let started = std::time::Instant::now();
        let decoded = shared::from_bytes(&bytes).unwrap();
        shared::verify(&st, &decoded).unwrap();
        let replay_seconds = started.elapsed().as_secs_f64();
        let mut trailing = bytes;
        trailing.push(0);
        assert!(shared::from_bytes(&trailing).is_err());
        let mut bad = p.clone();
        bad.root_relation.masked_values[0] += E::one();
        assert!(shared::verify(&st, &bad).is_err());
        let mut bad = p.clone();
        bad.table_relations[1].masked_values[2] += E::one();
        assert!(shared::verify(&st, &bad).is_err());
        let mut bad = st.clone();
        bad.context.push(1);
        assert!(shared::verify(&bad, &p).is_err());
        assert_eq!(source.openings_used(), 1);
        let report = serde_json::json!({
            "schema": "native-private-byte-logup-gkr-component-v1",
            "queries": values.len(), "table_rows": shared::TABLE_SIZE,
            "synthetic_public_fixture": true,
            "proof_accepted": true, "saved_bytes_replay_accepted": true,
            "proving_seconds": proving_seconds, "verification_seconds": verification_seconds,
            "decode_and_replay_seconds": replay_seconds, "proof_bytes": proof_bytes,
            "query_root_openings": source.openings_used(),
            "altered_claim_rejections": {
                "root_terminal": true, "child_terminal": true,
                "execution_context": true, "trailing_bytes": true
            },
            "whole_tree_r1cs": false, "fraction_tree_layers_committed": true,
            "raw_root_fractions_public": false, "raw_query_values_public": false,
            "raw_multiplicities_public": false,
            "training_provenance_verified": false,
            "privacy_status": "conditional native PCS, masked-sumcheck and random-oracle composition; formal/external cryptographic review remains open"
        });
        if let Some(directory) = &artifact_directory {
            std::fs::write(
                directory.join("lookup.report.json"),
                serde_json::to_vec_pretty(&report).unwrap(),
            )
            .unwrap();
        }
        println!("{}", serde_json::to_string(&report).unwrap());
    }
}
