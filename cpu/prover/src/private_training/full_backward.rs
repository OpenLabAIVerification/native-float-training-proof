//! Live private producer for all116 declared per-operation FP32 gradients.
//!
//! Individual packet methods permit sequential proof generation/export without
//! retaining a monolithic multi-gigabyte proof. The enclosing verifier must
//! verify every canonical packet/join and finish its complete opening inventory.
//! Forward provenance belongs to numeric_step; this remains the provisional
//! bounded CPU recipe rather than a claim about stock GPU training.
use super::{argument, checkpoint::ExecutionCheckpoint, fp32_backward, global_word_join};
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use ark_ff::PrimeField;
use zkml_reduction::private_training::{
    argument::Proof as ArgumentProof, fp32_full_layout as layout, full_backward as shared,
    global_word_join as shared_join, numerical_gradient, step_circuit as step,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Source,
    Layout,
    Commitment,
    Conversion,
    Part,
    Join,
    Verification,
    Selection,
}
/// Private witness and live original PCS allocations. This has no automatic
/// serialization, cloning or debug implementation. Every proof method borrows
/// the same endpoint allocations and therefore the same lifetime counters.
pub struct Prepared<'a> {
    statement: shared::Statement,
    anchor: &'a FreshCommitment,
    raw_inputs: FreshCommitment,
    table: FreshCommitment,
    local_ports: Vec<FreshCommitment>,
    gradients: Vec<FreshCommitment>,
    fields: Vec<u64>,
    input_words: Vec<u32>,
    node_words: Vec<u32>,
    approved: shared::Approved,
}
pub fn prepare<'a>(
    profile: &step::Profile,
    context: &[u8],
    trace: &step::Trace,
    checkpoint: &ExecutionCheckpoint,
    anchor: &'a FreshCommitment,
) -> Result<Prepared<'a>, Error> {
    let collected =
        fp32_backward::collect(profile, trace, checkpoint).map_err(|_| Error::Source)?;
    let recipe = zkml_reduction::private_training::fp32_backward::build(profile)
        .map_err(|_| Error::Source)?;
    let l = layout::plan(&recipe).map_err(|_| Error::Layout)?;
    let node_words = recipe
        .graph
        .eval(&collected.fp32_inputs)
        .map_err(|_| Error::Source)?;
    let raw_values = collected
        .fp32_inputs
        .iter()
        .map(|&v| B::from(v))
        .collect::<Vec<_>>();
    let raw_inputs = FreshCommitment::commit(&raw_values).map_err(|_| Error::Commitment)?;
    let table =
        FreshCommitment::commit(&layout::table_values(&l, &node_words).map_err(|_| Error::Layout)?)
            .map_err(|_| Error::Commitment)?;
    let local_ports = (0..l.parts.len())
        .map(|index| {
            FreshCommitment::commit(
                &layout::port_values(&l, index, &node_words).map_err(|_| Error::Layout)?,
            )
            .map_err(|_| Error::Commitment)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let gradients = recipe
        .gradients
        .iter()
        .map(|gradient| {
            let values = gradient
                .nodes
                .iter()
                .map(|&node| B::from(node_words[node]))
                .collect::<Vec<_>>();
            FreshCommitment::commit(&values).map_err(|_| Error::Commitment)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let statement = shared::Statement {
        profile: profile.clone(),
        anchor: anchor.public_root(),
        raw_inputs: raw_inputs.public_root(),
        table: table.public_root(),
        local_ports: local_ports
            .iter()
            .map(FreshCommitment::public_root)
            .collect(),
        gradients: gradients.iter().map(FreshCommitment::public_root).collect(),
        context: context.to_vec(),
        recipe_sha256: collected.recipe_digest,
    };
    let approved = shared::approved(&statement).map_err(|_| Error::Layout)?;
    let fields = collected
        .field_values
        .iter()
        .map(|value| value.into_bigint().0[0])
        .collect();
    Ok(Prepared {
        statement,
        anchor,
        raw_inputs,
        table,
        local_ports,
        gradients,
        fields,
        input_words: collected.fp32_inputs,
        node_words,
        approved,
    })
}
impl Prepared<'_> {
    pub fn statement(&self) -> &shared::Statement {
        &self.statement
    }
    pub fn raw_inputs(&self) -> &FreshCommitment {
        &self.raw_inputs
    }
    pub fn table(&self) -> &FreshCommitment {
        &self.table
    }
    pub fn local_port(&self, index: usize) -> Result<&FreshCommitment, Error> {
        self.local_ports.get(index).ok_or(Error::Selection)
    }
    pub fn gradient(&self, role: usize) -> Result<&FreshCommitment, Error> {
        self.gradients.get(role).ok_or(Error::Selection)
    }
    pub fn gradient_states(&self) -> Vec<&FreshCommitment> {
        self.gradients.iter().collect()
    }
    /// Prover-private optimizer witness, not a public output or export file.
    pub fn gradient_words(&self, role: usize) -> Result<Vec<u32>, Error> {
        let g = self
            .approved
            .recipe
            .gradients
            .get(role)
            .ok_or(Error::Selection)?;
        Ok(g.nodes.iter().map(|&node| self.node_words[node]).collect())
    }
    pub fn part_count(&self) -> usize {
        self.local_ports.len()
    }
    pub fn prove_conversion(&self, index: usize) -> Result<ArgumentProof, Error> {
        let (c, groups) = numerical_gradient::conversion_circuit(
            &self.approved.sources,
            &self.fields,
            &self.input_words,
            index,
        )
        .map_err(|_| Error::Conversion)?;
        c.check().map_err(|_| Error::Conversion)?;
        let live = argument::prove(
            &c,
            &groups,
            &[self.anchor, &self.raw_inputs],
            &shared::conversion_context(&self.statement, index).map_err(|_| Error::Conversion)?,
        )
        .map_err(|_| Error::Conversion)?;
        Ok(live.proof)
    }
    pub fn prove_part(&self, index: usize) -> Result<ArgumentProof, Error> {
        let (c, groups) = layout::compile_part(&self.approved.layout, index, &self.node_words)
            .map_err(|_| Error::Part)?;
        c.check().map_err(|_| Error::Part)?;
        let live = argument::prove(
            &c,
            &groups,
            &[self.local_port(index)?],
            &shared::part_context(&self.statement, index).map_err(|_| Error::Part)?,
        )
        .map_err(|_| Error::Part)?;
        Ok(live.proof)
    }
    pub fn prove_join(&self, kind: shared::JoinKind) -> Result<shared_join::Proof, Error> {
        let (plan, statement) = shared::join(&self.statement, kind).map_err(|_| Error::Join)?;
        let leaves = match kind {
            shared::JoinKind::Input => vec![&self.raw_inputs],
            shared::JoinKind::Parts => self.local_ports.iter().collect(),
            shared::JoinKind::Outputs => self.gradients.iter().collect(),
        };
        global_word_join::prove(&plan, &statement, &self.table, &leaves).map_err(|_| Error::Join)
    }
    /// Convenience for small fixtures with enough memory. Large runs should
    /// call individual methods, save each packet and drop it before the next.
    pub fn prove(&self) -> Result<shared::Proof, Error> {
        let conversion = (0..numerical_gradient::CONVERSION_PARTS)
            .map(|i| self.prove_conversion(i))
            .collect::<Result<Vec<_>, _>>()?;
        let parts = (0..self.part_count())
            .map(|i| self.prove_part(i))
            .collect::<Result<Vec<_>, _>>()?;
        let input_join = self.prove_join(shared::JoinKind::Input)?;
        let parts_join = self.prove_join(shared::JoinKind::Parts)?;
        let output_join = self.prove_join(shared::JoinKind::Outputs)?;
        let proof = shared::Proof {
            conversion,
            parts,
            input_join,
            parts_join,
            output_join,
        };
        shared::verify(&self.statement, &proof).map_err(|_| Error::Verification)?;
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::{numeric_step, step_tests};
    use zkml_reduction::private_training::{
        argument_root_policy, token_binding_circuit::LabelRule,
    };
    #[test]
    fn prepared_full_backward_binds_all116_raw_gradient_words_and_canonical_ports() {
        let (profile, trace) = step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        let roots = numeric_step::commit(&profile, &trace).unwrap();
        let prepared = prepare(
            &profile,
            b"all116-backward-host-fixture",
            &trace,
            &checkpoint,
            &roots.anchors,
        )
        .unwrap();
        let st = prepared.statement();
        st.validate().unwrap();
        assert_eq!(st.gradients.len(), 11);
        let input = fp32_backward::collect(&profile, &trace, &checkpoint).unwrap();
        let all = prepared
            .approved
            .recipe
            .gradient_words(&input.fp32_inputs)
            .unwrap();
        for (role, expected) in all.iter().enumerate() {
            assert_eq!(prepared.gradient_words(role).unwrap(), *expected);
        }
        assert_eq!(all.iter().map(Vec::len).sum::<usize>(), 116);
        assert!(prepared.gradient(11).is_err());
        assert!(prepared.local_port(prepared.part_count()).is_err());
        let targets = shared::argument_targets(st).unwrap();
        let charges = shared::join_charges(st).unwrap();
        // Host inventory construction proves no cryptographic claim. It checks
        // the complete expected endpoint census before loading proof packets.
        argument_root_policy::CompositionInventory::new(&targets, &charges).unwrap();
        let bytes = shared::statement_to_bytes(st);
        let decoded = shared::statement_from_bytes(&bytes).unwrap();
        assert_eq!(bytes, shared::statement_to_bytes(&decoded));
        for kind in [
            shared::JoinKind::Input,
            shared::JoinKind::Parts,
            shared::JoinKind::Outputs,
        ] {
            let (plan, _) = shared::join(st, kind).unwrap();
            let table =
                layout::table_values(&prepared.approved.layout, &prepared.node_words).unwrap();
            let values = match kind {
                shared::JoinKind::Input => {
                    vec![prepared.input_words.iter().map(|&v| B::from(v)).collect()]
                }
                shared::JoinKind::Parts => (0..prepared.part_count())
                    .map(|i| {
                        layout::port_values(&prepared.approved.layout, i, &prepared.node_words)
                            .unwrap()
                    })
                    .collect(),
                shared::JoinKind::Outputs => all
                    .iter()
                    .map(|g| g.iter().map(|&v| B::from(v)).collect())
                    .collect(),
            };
            shared_join::check_values(&plan, &table, &values).unwrap();
            let mut wrong = values;
            wrong[0][0] += B::from(1u64);
            assert!(shared_join::check_values(&plan, &table, &wrong).is_err());
        }
        assert_eq!(prepared.raw_inputs.openings_used(), 0);
        assert_eq!(roots.anchors.openings_used(), 0);
        assert!(
            prepared
                .local_ports
                .iter()
                .chain(&prepared.gradients)
                .all(|state| state.openings_used() == 0)
        );
    }
}
