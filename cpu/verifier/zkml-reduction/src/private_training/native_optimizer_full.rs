//! Full116-parameter AdamW composition. Every public root is a hiding commitment.
//! One recipe state, sixteen canonical numerical batches and two public-index
//! PCS joins authenticate both updates without repeating private-recipe SHA.
//! This component still requires independent training-gradient/checkpoint joins.
use super::{argument, arithmetic, global_word_join as join};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::{AdamwInput, native_optimizer_full as numeric};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub use numeric::Policy;
#[derive(Clone)]
pub struct Statement {
    pub policy: Policy,
    pub state: Root,
    /// W0,G1,G2, each containing all116 raw FP32 words in canonical tensor order.
    pub inputs: Vec<Root>,
    /// M1,V1,M2,V2,W1,W2,proxyW0,proxyW1,proxyW2, each full116.
    pub outputs: Vec<Root>,
    pub batches: Vec<Root>,
    pub input_table: Root,
    pub output_table: Root,
}
pub struct Proof {
    pub state: argument::Proof,
    pub batches: Vec<argument::Proof>,
    pub input: join::Proof,
    pub output: join::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Policy,
    Shape,
    Root,
    State,
    Batch,
    Join,
    Composition,
}
impl Statement {
    pub fn all_roots(&self) -> Vec<Root> {
        std::iter::once(&self.state)
            .chain(&self.inputs)
            .chain(&self.outputs)
            .chain(&self.batches)
            .chain([&self.input_table, &self.output_table])
            .cloned()
            .collect()
    }
    pub fn validate(&self) -> Result<(), Error> {
        if self.inputs.len() != 3
            || self.outputs.len() != numeric::OUTPUT_GROUPS
            || self.batches.len() != numeric::batches().len()
        {
            return Err(Error::Shape);
        }
        let mut seen = HashSet::new();
        for root in self.all_roots() {
            if root.variables != pcs::MIN_VARIABLES
                || pcs::geometry(&root).is_err()
                || !seen.insert(root.commitment.root)
            {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
pub fn context(st: &Statement, stage: &[u8]) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut h = Sha256::new();
    h.update(numeric::VERSION);
    h.update(statement_to_bytes(st));
    h.update((stage.len() as u64).to_le_bytes());
    h.update(stage);
    Ok(h.finalize().to_vec())
}
pub fn batch_stage(index: usize) -> Vec<u8> {
    format!("batch-{index:02}").into_bytes()
}
pub fn input_plan() -> join::Plan {
    let mut leaves = Vec::new();
    leaves.push(join::Leaf {
        role: "recipe-state".into(),
        local_len: numeric::STATE_WORDS,
        cells: (0..numeric::STATE_WORDS)
            .map(|i| join::Cell { local: i, table: i })
            .collect(),
    });
    for k in 0..3 {
        leaves.push(join::Leaf {
            role: format!("full-input-{k}"),
            local_len: numeric::PARAMETERS,
            cells: (0..numeric::PARAMETERS)
                .map(|i| join::Cell {
                    local: i,
                    table: numeric::STATE_WORDS + k * numeric::PARAMETERS + i,
                })
                .collect(),
        });
    }
    for spec in numeric::batches() {
        let mut cells = (0..numeric::STATE_WORDS)
            .map(|i| join::Cell { local: i, table: i })
            .collect::<Vec<_>>();
        for (input, role) in [4, 5, 6].into_iter().enumerate() {
            for i in 0..spec.len {
                cells.push(join::Cell {
                    local: spec.packed_index(role, i).unwrap(),
                    table: numeric::STATE_WORDS
                        + input * numeric::PARAMETERS
                        + spec.global_offset
                        + i,
                });
            }
        }
        leaves.push(join::Leaf {
            role: format!("batch-{:02}", spec.index),
            local_len: spec.packed_len(),
            cells,
        });
    }
    join::Plan {
        table_len: numeric::STATE_WORDS + 3 * numeric::PARAMETERS,
        zero: None,
        leaves,
    }
}
pub fn output_plan() -> join::Plan {
    let mut leaves = Vec::new();
    for spec in numeric::batches() {
        let mut cells = Vec::new();
        for (output, &role) in numeric::OUTPUT_TO_BATCH.iter().enumerate() {
            for i in 0..spec.len {
                cells.push(join::Cell {
                    local: spec.packed_index(role, i).unwrap(),
                    table: output * numeric::PARAMETERS + spec.global_offset + i,
                });
            }
        }
        leaves.push(join::Leaf {
            role: format!("batch-{:02}", spec.index),
            local_len: spec.packed_len(),
            cells,
        });
    }
    for k in 0..numeric::OUTPUT_GROUPS {
        leaves.push(join::Leaf {
            role: format!("full-output-{k}"),
            local_len: numeric::PARAMETERS,
            cells: (0..numeric::PARAMETERS)
                .map(|i| join::Cell {
                    local: i,
                    table: k * numeric::PARAMETERS + i,
                })
                .collect(),
        });
    }
    join::Plan {
        table_len: numeric::OUTPUT_GROUPS * numeric::PARAMETERS,
        zero: None,
        leaves,
    }
}
pub fn input_statement(st: &Statement) -> Result<join::Statement, Error> {
    st.validate()?;
    let leaves = std::iter::once(&st.state)
        .chain(&st.inputs)
        .chain(&st.batches)
        .cloned()
        .collect();
    join::Statement::new(
        &input_plan(),
        st.input_table.clone(),
        leaves,
        context(st, b"input-distributor")?,
    )
    .map_err(|_| Error::Join)
}
pub fn output_statement(st: &Statement) -> Result<join::Statement, Error> {
    st.validate()?;
    let leaves = st.batches.iter().chain(&st.outputs).cloned().collect();
    join::Statement::new(
        &output_plan(),
        st.output_table.clone(),
        leaves,
        context(st, b"output-assembler")?,
    )
    .map_err(|_| Error::Join)
}
fn direct(c: crate::adamw_ssa::Circuit) -> arithmetic::Circuit {
    arithmetic::Circuit {
        witness: c.witness,
        program: c.program,
    }
}
pub fn state_circuit(
    policy: &Policy,
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>, Vec<u32>), Error> {
    let state = numeric::template_state(policy).map_err(|_| Error::State)?;
    let groups = state.groups();
    let values = state.values();
    Ok((direct(state.compiled.circuit), groups, values))
}
pub fn batch_circuit(
    spec: numeric::BatchSpec,
    state: &[u32],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    batch_circuit_mode(spec, state, false)
}
pub fn batch_circuit_raw_float(
    spec: numeric::BatchSpec,
    state: &[u32],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    batch_circuit_mode(spec, state, true)
}
fn batch_circuit_mode(
    spec: numeric::BatchSpec,
    state: &[u32],
    raw_float: bool,
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    let compile = if raw_float {
        numeric::compile_batch_raw_float
    } else {
        numeric::compile_batch
    };
    let c = compile(
        spec,
        state,
        &AdamwInput {
            weights: vec![0; spec.len],
            gradients: [vec![0; spec.len], vec![0; spec.len]],
        },
    )
    .map_err(|_| Error::Batch)?;
    let groups = c.argument_groups();
    Ok((direct(c.circuit), groups))
}
pub fn opening_charges(st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    st.validate()?;
    let mut charges = vec![(st.state.clone(), 1)];
    charges.extend(st.batches.iter().cloned().map(|r| (r, 1)));
    charges.extend(
        join::opening_charges(&input_plan(), &input_statement(st)?).map_err(|_| Error::Join)?,
    );
    charges.extend(
        join::opening_charges(&output_plan(), &output_statement(st)?).map_err(|_| Error::Join)?,
    );
    join::check_opening_budget(&charges).map_err(|_| Error::Composition)?;
    Ok(charges)
}
pub fn verify_against(expected: &Policy, st: &Statement, p: &Proof) -> Result<(), Error> {
    verify_against_mode(expected, st, p, false)
}
pub fn verify_against_raw_float(expected: &Policy, st: &Statement, p: &Proof) -> Result<(), Error> {
    verify_against_mode(expected, st, p, true)
}
fn verify_against_mode(
    expected: &Policy,
    st: &Statement,
    p: &Proof,
    raw_float: bool,
) -> Result<(), Error> {
    if expected != &st.policy {
        return Err(Error::Policy);
    }
    st.validate()?;
    if p.batches.len() != st.batches.len() {
        return Err(Error::Shape);
    }
    let endpoints = std::iter::once(vec![st.state.clone()])
        .chain(st.batches.iter().cloned().map(|r| vec![r]))
        .collect::<Vec<_>>();
    let packets = std::iter::once(&p.state)
        .chain(&p.batches)
        .zip(&endpoints)
        .map(|(p, r)| (p, r.as_slice()))
        .collect::<Vec<_>>();
    let mut direct_charges =
        join::opening_charges(&input_plan(), &input_statement(st)?).map_err(|_| Error::Join)?;
    direct_charges.extend(
        join::opening_charges(&output_plan(), &output_statement(st)?).map_err(|_| Error::Join)?,
    );
    super::argument_root_policy::validate_composition_with_charges(&packets, &direct_charges)
        .map_err(|_| Error::Composition)?;
    opening_charges(st)?;
    let (state_c, groups, state) = state_circuit(expected)?;
    argument::verify(
        &state_c.program,
        &groups,
        &[st.state.clone()],
        &context(st, b"recipe-state")?,
        &p.state,
    )
    .map_err(|_| Error::State)?;
    join::verify(&input_plan(), &input_statement(st)?, &p.input).map_err(|_| Error::Join)?;
    for (spec, proof) in numeric::batches().into_iter().zip(&p.batches) {
        let (c, groups) = batch_circuit_mode(spec, &state, raw_float)?;
        argument::verify(
            &c.program,
            &groups,
            &[st.batches[spec.index].clone()],
            &context(st, &batch_stage(spec.index))?,
            proof,
        )
        .map_err(|_| Error::Batch)?;
    }
    join::verify(&output_plan(), &output_statement(st)?, &p.output).map_err(|_| Error::Join)?;
    Ok(())
}
fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    Ok(root)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PFULLO01".to_vec();
    for d in [
        &st.policy.run,
        &st.policy.profile,
        &st.policy.recipe_commitment,
    ] {
        wire::put_arr32(&mut out, d);
    }
    for w in st.policy.lr_policy.bounds().into_iter().flatten() {
        out.extend(w.to_le_bytes());
    }
    for r in st.all_roots() {
        put_root(&mut out, &r);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != b"PFULLO01" {
        return Err(WireError::BadFraming);
    }
    let run = r.arr32()?;
    let profile = r.arr32()?;
    let recipe_commitment = r.arr32()?;
    let mut bounds = [[0; 2]; 2];
    for pair in &mut bounds {
        for w in pair {
            *w = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
        }
    }
    let lr_policy = crate::adamw_ssa::learning_rate_policy::LearningRatePolicy::new(bounds)
        .map_err(|_| WireError::NonCanonical)?;
    let policy = Policy {
        run,
        profile,
        recipe_commitment,
        lr_policy,
    };
    let state = get_root(&mut r)?;
    let inputs = (0..3)
        .map(|_| get_root(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = (0..numeric::OUTPUT_GROUPS)
        .map(|_| get_root(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let batches = (0..numeric::batches().len())
        .map(|_| get_root(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let input_table = get_root(&mut r)?;
    let output_table = get_root(&mut r)?;
    r.finish()?;
    let st = Statement {
        policy,
        state,
        inputs,
        outputs,
        batches,
        input_table,
        output_table,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_optimizer_join_maps_cover_every_global_coordinate_and_recipe_copy() {
        let i = input_plan();
        let o = output_plan();
        i.validate().unwrap();
        o.validate().unwrap();
        assert_eq!(i.leaves.len(), 20);
        assert_eq!(o.leaves.len(), 25);
        assert_eq!(i.table_len, 370);
        assert_eq!(o.table_len, 1044);
        let mut counts = vec![0; 1044];
        for leaf in &o.leaves[..16] {
            for cell in &leaf.cells {
                counts[cell.table] += 1;
            }
        }
        assert!(counts.iter().all(|&n| n == 1));
        for leaf in &i.leaves[4..] {
            assert_eq!(
                &leaf.cells[..22],
                &(0..22)
                    .map(|n| join::Cell { local: n, table: n })
                    .collect::<Vec<_>>()
            );
        }
    }
}
