//! Private endpoint preparation for the pinned tiny-transformer proof package.
//! Owns live hiding commitments so downstream components cannot reset their
//! opening counters. Numerical/input preflights are honest-client checks, not
//! verifier acceptance or substitutes for the eventual arithmetic proofs.
use crate::{adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B};
use zkml_reduction::private_training::{
    tiny_transformer::{self as tiny, Role},
    tiny_transformer_inputs as input, tiny_transformer_model_graph as model,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Run,
    Inputs,
    Numerical,
    Output,
    Commitment,
    Statement,
}

/// No Debug/Clone/serialization implementation: fields include private values
/// and the original PCS allocations with their live opening counters.
pub struct Prepared {
    expected: tiny::Statement,
    words: Vec<Vec<u32>>,
    states: Vec<FreshCommitment>,
    values: Vec<u32>,
}
impl Prepared {
    pub fn expected(&self) -> &tiny::Statement {
        &self.expected
    }
    pub fn words(&self, role: Role) -> Result<&[u32], Error> {
        Ok(&self.words[index(role)?])
    }
    pub fn state(&self, role: Role) -> Result<&FreshCommitment, Error> {
        Ok(&self.states[index(role)?])
    }
    /// Prover-only witness words for canonical numerical packet compilation.
    pub fn numerical_values(&self) -> &[u32] {
        &self.values
    }
    pub fn openings_used(&self) -> Vec<(Role, usize)> {
        tiny::role_specs()
            .iter()
            .zip(&self.states)
            .map(|(spec, state)| (spec.role, state.openings_used()))
            .collect()
    }
}
fn index(role: Role) -> Result<usize, Error> {
    tiny::role_specs()
        .iter()
        .position(|spec| spec.role == role)
        .ok_or(Error::Shape)
}

/// `words` has exactly the approved 35 role vectors, in `role_specs()` order.
/// The caller supplies native return values; every numerical return is checked
/// against the graph before commitments are allocated. No output is silently
/// repaired to match the proof recipe.
pub fn prepare(run: [u8; 32], words: Vec<Vec<u32>>) -> Result<Prepared, Error> {
    prepare_for(tiny::ExecutionStep::Fresh, run, words)
}
pub fn prepare_for(
    step: tiny::ExecutionStep,
    run: [u8; 32],
    words: Vec<Vec<u32>>,
) -> Result<Prepared, Error> {
    if run == [0; 32] {
        return Err(Error::Run);
    }
    let specs = tiny::role_specs();
    if words.len() != specs.len()
        || words
            .iter()
            .zip(&specs)
            .any(|(words, spec)| words.len() != spec.words)
    {
        return Err(Error::Shape);
    }
    for &component in input::components_for(step) {
        let roles = input::expected_roles(component).map_err(|_| Error::Inputs)?;
        let selected = roles
            .iter()
            .map(|&role| Ok(words[index(role)?].as_slice()))
            .collect::<Result<Vec<_>, Error>>()?;
        let compiled = input::compile(component, &selected).map_err(|_| Error::Inputs)?;
        compiled.circuit.check().map_err(|_| Error::Inputs)?;
    }
    let recipe = model::recipe_for(step).map_err(|_| Error::Numerical)?;
    let mut inputs = vec![0; model::INPUT_WORDS];
    for (role, ids) in &recipe.inputs.groups {
        for (&id, &value) in ids.iter().zip(&words[index(*role)?]) {
            inputs[id] = value;
        }
    }
    let values = recipe.graph.eval(&inputs).map_err(|_| Error::Numerical)?;
    for (role, ids) in &recipe.outputs {
        if ids
            .iter()
            .map(|&id| values[id])
            .ne(words[index(*role)?].iter().copied())
        {
            return Err(Error::Output);
        }
    }
    let states = words
        .iter()
        .map(|words| {
            FreshCommitment::commit(&words.iter().copied().map(B::from).collect::<Vec<_>>())
                .map_err(|_| Error::Commitment)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let roots = states
        .iter()
        .map(FreshCommitment::public_root)
        .collect::<Vec<_>>();
    let expected =
        tiny::statement_for_step_with_roots(step, run, &roots).map_err(|_| Error::Statement)?;
    Ok(Prepared {
        expected,
        words,
        states,
        values,
    })
}
