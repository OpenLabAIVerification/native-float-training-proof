//! Live-allocation producer for canonical public-index private word joins.
//! Only native PCS aggregate-zero proofs leave this module; no private tensor
//! values or ordinary per-root evaluations are part of the public packet.
use crate::adamw_native_private_pcs::{self as pcs, FreshCommitment};
use crate::goldilocks::Goldilocks2 as E;
use ark_ff::Zero;
use zkml_reduction::private_training::global_word_join::{
    self as shared, Error, Plan, Proof, Statement,
};

pub fn prove(
    plan: &Plan,
    st: &Statement,
    table: &FreshCommitment,
    leaves: &[&FreshCommitment],
) -> Result<Proof, Error> {
    st.validate(plan)?;
    let roots = leaves.iter().map(|s| s.public_root()).collect::<Vec<_>>();
    if !shared::same_statement_roots(st, &table.public_root(), &roots) {
        return Err(Error::Root);
    }
    let batches = shared::batch_count(plan)?;
    if table
        .openings_used()
        .checked_add(batches)
        .is_none_or(|n| n > zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS)
        || leaves.iter().any(|s| {
            s.openings_used() >= zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS
        })
    {
        return Err(Error::Budget);
    }
    let mut joins = Vec::with_capacity(batches);
    for batch in 0..batches {
        let (expected, forms, mut transcript) = shared::parameters(plan, st, batch)?;
        let start = batch * shared::BATCH_SIZE;
        let end = (start + shared::BATCH_SIZE).min(leaves.len());
        let mut states = vec![table];
        states.extend_from_slice(&leaves[start..end]);
        if states.len() != expected.len() {
            return Err(Error::Shape);
        }
        let (claim, proof) =
            pcs::prove(&states, &forms, shared::opening_context(), &mut transcript)
                .map_err(|_| Error::Opening)?;
        if claim != E::zero() {
            return Err(Error::Claim);
        }
        joins.push(proof);
    }
    let proof = Proof { joins };
    shared::verify(plan, st, &proof)?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use shared::{Cell, Leaf};
    #[test]
    #[ignore = "real native PCS indexed aggregate proof; run explicitly and serially"]
    fn indexed_public_schedule_proves_and_rejects_altered_claims() {
        let table_values = vec![B::zero(), B::from(7u64), B::from(11u64), B::from(13u64)];
        let values = [
            vec![B::from(13u64), B::from(99u64), B::from(7u64)],
            vec![B::from(11u64)],
        ];
        let plan = Plan {
            table_len: 4,
            zero: Some(0),
            leaves: vec![
                Leaf {
                    role: "chunk-a".into(),
                    local_len: 3,
                    cells: vec![Cell { local: 0, table: 3 }, Cell { local: 2, table: 1 }],
                },
                Leaf {
                    role: "output".into(),
                    local_len: 1,
                    cells: vec![Cell { local: 0, table: 2 }],
                },
            ],
        };
        let table = FreshCommitment::commit(&table_values).unwrap();
        let leaves = values
            .iter()
            .map(|v| FreshCommitment::commit(v).unwrap())
            .collect::<Vec<_>>();
        let st = Statement::new(
            &plan,
            table.public_root(),
            leaves.iter().map(FreshCommitment::public_root).collect(),
            b"declassified public-index test fixture".to_vec(),
        )
        .unwrap();
        let proof = prove(&plan, &st, &table, &leaves.iter().collect::<Vec<_>>()).unwrap();
        shared::verify(&plan, &st, &proof).unwrap();
        assert_eq!(table.openings_used(), 1);
        assert!(leaves.iter().all(|s| s.openings_used() == 1));
        let packet = shared::proof_to_bytes(&proof);
        shared::verify(
            &plan,
            &st,
            &shared::proof_from_bytes(&plan, &packet).unwrap(),
        )
        .unwrap();
        let mut changed = st.clone();
        changed.context.push(1);
        assert!(shared::verify(&plan, &changed, &proof).is_err());
        let mut changed = st.clone();
        changed.leaves.swap(0, 1);
        assert!(shared::verify(&plan, &changed, &proof).is_err());
        let mut wrong = plan.clone();
        wrong.leaves[0].cells[0].table = 2;
        let wrong_st = Statement::new(
            &wrong,
            st.table.clone(),
            st.leaves.clone(),
            st.context.clone(),
        )
        .unwrap();
        assert!(shared::verify(&wrong, &wrong_st, &proof).is_err());
    }
}
