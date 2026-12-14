//! Private LogUp/GKR wiring for a verifier-owned typed arithmetic execution.
//! No R1CS circuit, sparse matrix or public private-wire evaluation is used.
use super::adamw_logup_gkr as kernels;
use crate::adamw_native_private_pcs::{self as native, FreshCommitment};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, lift};
use ark_ff::{Field, One, Zero};
use zkml_reduction::adamw::adamw_logup_gkr as gkr;
use zkml_reduction::adamw::adamw_wire_logup::{self as shared, Error, Proof, Statement};
use zkml_reduction::adamw_native_private_pcs as pcs;

fn audit_values(st: &Statement, witness: &[B], operands: &[B]) -> Result<Vec<B>, Error> {
    let (nw, _) = st.dimensions()?;
    let size = 1 << nw;
    if (witness.len() != st.wires && witness.len() != size)
        || operands.len() != st.reads.len()
        || witness.iter().skip(st.wires).any(|v| !v.is_zero())
    {
        return Err(Error::Shape);
    }
    if st
        .reads
        .iter()
        .zip(operands)
        .any(|(&id, value)| witness[id] != *value)
    {
        return Err(Error::Terminal);
    }
    let mut padded = witness.to_vec();
    padded.resize(size, B::zero());
    Ok(padded)
}

/// The caller supplies live fresh original PCS allocations for the canonical
/// witness and the canonical operand list. The enclosing verifier must approve
/// the public read schedule and independently prove arithmetic row kernels.
pub fn prove(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
) -> Result<Proof, Error> {
    prove_with_profile(
        st,
        witness,
        operands,
        witness_state,
        operand_state,
        gkr::MaskProfile::SeparateV1,
    )
}
pub fn prove_with_profile(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
    profile: gkr::MaskProfile,
) -> Result<Proof, Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result = prove_with_profile_and_backend(
        st,
        witness,
        operands,
        witness_state,
        operand_state,
        profile,
        &mut backend,
    )?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn prove_with_profile_and_backend(
    st: &Statement,
    witness: &[B],
    operands: &[B],
    witness_state: &FreshCommitment,
    operand_state: &FreshCommitment,
    profile: gkr::MaskProfile,

    backend: &mut native::ProverBackend,
) -> Result<Proof, Error> {
    if !gkr::same_root(&st.witness, &witness_state.public_root())
        || !gkr::same_root(&st.operands, &operand_state.public_root())
    {
        return Err(Error::Commitment);
    }
    let padded = audit_values(st, witness, operands)?;
    let (mut t, rho, alpha) = shared::seed_with_profile(st, profile)?;
    let counts = st.reference_counts()?;
    let query = kernels::tree(
        vec![E::one(); operands.len()],
        st.reads
            .iter()
            .zip(operands)
            .map(|(&id, value)| alpha - rho * E::from(id as u64) - lift(*value))
            .collect(),
        backend,
    )?;
    let table = kernels::tree(
        counts.iter().map(|v| E::from(*v)).collect(),
        padded
            .iter()
            .enumerate()
            .map(|(id, value)| {
                alpha - rho * E::from(if id < st.wires { id as u64 } else { 0 }) - lift(*value)
            })
            .collect(),
        backend,
    )?;
    if query[0].p[0] * table[0].q[0] != table[0].p[0] * query[0].q[0] {
        return Err(Error::Terminal);
    }
    let inverse_values = [
        query[0].q[0].inverse().ok_or(Error::Terminal)?,
        table[0].q[0].inverse().ok_or(Error::Terminal)?,
    ];
    let inverses = kernels::commit_extension(&inverse_values, backend)?;
    let query_roots: Vec<_> = query.iter().map(|l| l.roots()).collect();
    let table_roots: Vec<_> = table.iter().map(|l| l.roots()).collect();
    gkr::bind_layers(&mut t, &query_roots);
    gkr::bind_layers(&mut t, &table_roots);
    gkr::bind_root(&mut t, &inverses.public_root());
    let root_relation = gkr::Relation::Root {
        witness: query_roots[0].clone(),
        table: table_roots[0].clone(),
        inverses: inverses.public_root(),
    };
    let root_values = [
        query[0].p[0],
        query[0].q[0],
        table[0].p[0],
        table[0].q[0],
        inverse_values[0],
        inverse_values[1],
    ];
    let root = kernels::prove_relation_with_profile_and_backend(
        &root_relation,
        root_values.map(|v| vec![v; 2]),
        [
            &query[0].pc,
            &query[0].qc,
            &table[0].pc,
            &table[0].qc,
            &inverses,
            &inverses,
        ],
        &mut t,
        profile,
        backend,
    )?;
    let mut query_proofs = vec![];
    let mut table_proofs = vec![];
    for (layers, proofs) in [(&query, &mut query_proofs), (&table, &mut table_proofs)] {
        for k in 0..layers.len() - 1 {
            let (parent, child) = (&layers[k], &layers[k + 1]);
            let relation = gkr::Relation::Tree {
                variables: k,
                parent: parent.roots(),
                child: child.roots(),
            };
            proofs.push(kernels::prove_relation_with_profile_and_backend(
                &relation,
                kernels::tree_tables(k, parent, child),
                [
                    &parent.pc, &parent.qc, &child.pc, &child.qc, &child.pc, &child.qc,
                ],
                &mut t,
                profile,
                backend,
            )?);
        }
    }
    let mut proof = Proof {
        witness_layers: query_roots,
        table_layers: table_roots,
        inverses: inverses.public_root(),
        root_relation: root,
        witness_relations: query_proofs,
        table_relations: table_proofs,
        leaf_open: pcs::Proof { responses: vec![] },
    };
    let (roots, forms, expected) = shared::leaf_forms(st, &proof, rho, alpha, &mut t)?;
    let q = query.last().ok_or(Error::Shape)?;
    let table_leaf = table.last().ok_or(Error::Shape)?;
    let (claim, opening) = kernels::open_roots_with_backend(
        &roots,
        &forms,
        &[
            &q.pc,
            &q.qc,
            operand_state,
            &table_leaf.pc,
            &table_leaf.qc,
            witness_state,
        ],
        shared::LEAF_CONTEXT,
        &mut t,
        backend,
    )?;
    if claim != expected {
        return Err(Error::Terminal);
    }
    proof.leaf_open = opening;
    for layer in query.iter().chain(&table) {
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
    fn synthetic() -> (Statement, Vec<B>, Vec<B>) {
        let root = |tag| pcs::Root {
            variables: pcs::MIN_VARIABLES,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([tag; 32], true),
        };
        let st = Statement {
            wires: 3,
            reads: vec![2, 0, 2, 1],
            witness: root(1),
            operands: root(2),
            context: b"fixed-wire-test".to_vec(),
        };
        (
            st,
            vec![B::from(13u64), B::from(5u64), B::from(7u64)],
            vec![B::from(7u64), B::from(13u64), B::from(7u64), B::from(5u64)],
        )
    }
    #[test]
    fn public_wire_ids_check_values_and_zero_padding() {
        let (st, w, operands) = synthetic();
        let padded = audit_values(&st, &w, &operands).unwrap();
        assert_eq!(padded.len(), 4);
        assert!(padded[3].is_zero());
        let mut changed = operands.clone();
        changed[1] += B::one();
        assert!(audit_values(&st, &w, &changed).is_err());
        let mut changed_ids = st.clone();
        changed_ids.reads[0] = 1;
        assert!(audit_values(&changed_ids, &w, &operands).is_err());
        let mut missing = operands;
        missing.pop();
        assert!(audit_values(&st, &w, &missing).is_err());
        let mut bad_pad = padded;
        bad_pad[3] = B::one();
        assert!(audit_values(&st, &bad_pad, &changed).is_err());
    }
    #[test]
    #[ignore = "real private indexed wire LogUp/GKR proof; run explicitly and serially"]
    fn native_private_wire_lookup_proves_and_rejects_changes() {
        let (mut st, w, operands) = synthetic();
        let z = FreshCommitment::commit(&w).unwrap();
        let o = FreshCommitment::commit(&operands).unwrap();
        st.witness = z.public_root();
        st.operands = o.public_root();
        let start = std::time::Instant::now();
        let p = prove(&st, &w, &operands, &z, &o).unwrap();
        let proving_seconds = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        shared::verify(&st, &p).unwrap();
        let verification_seconds = start.elapsed().as_secs_f64();
        let bytes = shared::to_bytes(&p);
        let decoded = shared::from_bytes(&bytes).unwrap();
        shared::verify(&st, &decoded).unwrap();
        let mut bad = st.clone();
        bad.reads[0] = 1;
        assert!(shared::verify(&bad, &p).is_err());
        let mut bad = st.clone();
        bad.context.push(1);
        assert!(shared::verify(&bad, &p).is_err());
        let mut bad = st.clone();
        bad.reads.truncate(2);
        assert!(shared::verify(&bad, &p).is_err());
        let mut bad = p.clone();
        bad.root_relation.masked_values[0] += E::one();
        assert!(shared::verify(&st, &bad).is_err());
        if let Some(directory) = std::env::var_os("ADAMW_WIRE_LOGUP_ARTIFACT_DIR") {
            let path = std::path::PathBuf::from(directory);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("wire.statement"), shared::statement_to_bytes(&st)).unwrap();
            std::fs::write(path.join("wire.proof"), &bytes).unwrap();
            let report = serde_json::json!({"schema":"native-private-ssa-wire-logup-gkr-v1","wires":st.wires,
                "reads":st.reads.len(),"proof_bytes":bytes.len(),"proving_seconds":proving_seconds,
                "verification_seconds":verification_seconds,"saved_bytes_verified":true,"rejection_controls":4,
                "witness_root_openings":z.openings_used(),"operand_root_openings":o.openings_used(),
                "program_arithmetic_verified":false,"privacy_status":"conditional native PCS/masked-sumcheck/ROM composition; formal external review open"});
            std::fs::write(
                path.join("wire.report.json"),
                serde_json::to_vec_pretty(&report).unwrap(),
            )
            .unwrap();
        }
    }
}
