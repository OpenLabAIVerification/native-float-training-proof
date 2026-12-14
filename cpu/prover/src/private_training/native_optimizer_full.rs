//! Staged native producer for all116 raw FP32 AdamW coordinates.
//! Recipe SHA is proved once; each canonical batch owns its fresh packed root.
//! Staged APIs let the caller save completed components without cloning proofs
//! or requiring one uninterrupted monolithic proof-generation job.
use super::{argument, global_word_join as join};
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use ark_ff::Zero;
use zkml_reduction::adamw_ssa::{native_optimizer_full as numeric, private_recipe::Recipe};
use zkml_reduction::private_training::{arithmetic::Circuit, native_optimizer_full as shared};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Entropy,
    Policy,
    Shape,
    Compilation,
    Commitment,
    Statement,
    Proof,
    Verification,
}
/// No nonce accessor, Debug, Clone or serialization. The sole recipe-state
/// witness contains the original private SHA opening and constrained coefficients.
pub struct Prepared {
    policy: numeric::Policy,
    input: numeric::FullInput,
    state: numeric::StateCircuit,
    state_values: Vec<u32>,
    raw_float: bool,
}
impl Prepared {
    pub fn fresh(
        input: numeric::FullInput,
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy,
    ) -> Result<Self, Error> {
        Self::fresh_mode(input, recipe, run, profile, lr_policy, false)
    }
    pub fn fresh_raw_float(
        input: numeric::FullInput,
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy,
    ) -> Result<Self, Error> {
        Self::fresh_mode(input, recipe, run, profile, lr_policy, true)
    }
    fn fresh_mode(
        input: numeric::FullInput,
        recipe: Recipe,
        run: [u8; 32],
        profile: [u8; 32],
        lr_policy: zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy,
        raw_float: bool,
    ) -> Result<Self, Error> {
        input.validate().map_err(|_| Error::Shape)?;
        if recipe
            .learning_rates
            .iter()
            .zip(lr_policy.bounds())
            .any(|(&v, [a, b])| v < a || v > b)
        {
            return Err(Error::Policy);
        }
        let mut nonce = [0; 32];
        if getrandom::getrandom(&mut nonce).is_err() {
            nonce.fill(0);
            return Err(Error::Entropy);
        }
        let policy = numeric::Policy {
            run,
            profile,
            recipe_commitment: zkml_reduction::adamw_ssa::private_recipe::recipe_commitment(
                &recipe, nonce, run, profile,
            ),
            lr_policy,
        };
        let state =
            numeric::compile_state(&recipe, nonce, &policy).map_err(|_| Error::Compilation)?;
        state
            .compiled
            .circuit
            .check()
            .map_err(|_| Error::Compilation)?;
        nonce.fill(0);
        let state_values = state.values();
        Ok(Self {
            policy,
            input,
            state,
            state_values,
            raw_float,
        })
    }
    pub fn policy(&self) -> &numeric::Policy {
        &self.policy
    }
    pub fn commit_inputs(&self) -> Result<Vec<FreshCommitment>, Error> {
        std::iter::once(&self.input.raw_weights)
            .chain(&self.input.gradients)
            .map(|v| {
                FreshCommitment::commit(&v.iter().map(|&x| B::from(x)).collect::<Vec<_>>())
                    .map_err(|_| Error::Commitment)
            })
            .collect()
    }
    pub fn commit(&self) -> Result<Roots, Error> {
        let state = FreshCommitment::commit(
            &self
                .state_values
                .iter()
                .map(|&x| B::from(x))
                .collect::<Vec<_>>(),
        )
        .map_err(|_| Error::Commitment)?;
        let mut batches = Vec::new();
        let mut outputs = vec![vec![B::zero(); numeric::PARAMETERS]; numeric::OUTPUT_GROUPS];
        let mut covered = vec![false; numeric::PARAMETERS];
        for spec in numeric::batches() {
            let compile = if self.raw_float {
                numeric::compile_batch_raw_float
            } else {
                numeric::compile_batch
            };
            let c = compile(
                spec,
                &self.state_values,
                &self.input.batch(spec).map_err(|_| Error::Shape)?,
            )
            .map_err(|_| Error::Compilation)?;
            c.circuit.check().map_err(|_| Error::Compilation)?;
            for local in 0..spec.len {
                let global = spec.global_offset + local;
                if covered[global] {
                    return Err(Error::Shape);
                }
                covered[global] = true;
                for (out, &role) in numeric::OUTPUT_TO_BATCH.iter().enumerate() {
                    outputs[out][global] = c.circuit.witness[c.groups[role][local]];
                }
            }
            batches
                .push(FreshCommitment::commit(&c.packed_values()).map_err(|_| Error::Commitment)?);
        }
        if !covered.iter().all(|&x| x) {
            return Err(Error::Shape);
        }
        let output_roots = outputs
            .iter()
            .map(|v| FreshCommitment::commit(v).map_err(|_| Error::Commitment))
            .collect::<Result<Vec<_>, _>>()?;
        let mut inputs = self
            .state_values
            .iter()
            .map(|&x| B::from(x))
            .collect::<Vec<_>>();
        inputs.extend(
            std::iter::once(&self.input.raw_weights)
                .chain(&self.input.gradients)
                .flatten()
                .map(|&x| B::from(x)),
        );
        let input_table = FreshCommitment::commit(&inputs).map_err(|_| Error::Commitment)?;
        let output_table =
            FreshCommitment::commit(&outputs.iter().flatten().copied().collect::<Vec<_>>())
                .map_err(|_| Error::Commitment)?;
        Ok(Roots {
            state,
            batches,
            outputs: output_roots,
            input_table,
            output_table,
            output_values: outputs,
            raw_float: self.raw_float,
        })
    }
}
/// Live allocations are owned exactly once. Public roots may be referenced by
/// training and optimizer proofs; these handles preserve all spent counters.
pub struct Roots {
    pub state: FreshCommitment,
    pub batches: Vec<FreshCommitment>,
    pub outputs: Vec<FreshCommitment>,
    pub input_table: FreshCommitment,
    pub output_table: FreshCommitment,
    output_values: Vec<Vec<B>>,
    raw_float: bool,
}
impl Roots {
    pub fn statement(
        &self,
        policy: numeric::Policy,
        inputs: &[&FreshCommitment],
    ) -> Result<shared::Statement, Error> {
        if inputs.len() != 3 {
            return Err(Error::Shape);
        }
        let st = shared::Statement {
            policy,
            state: self.state.public_root(),
            inputs: inputs.iter().map(|r| r.public_root()).collect(),
            outputs: self
                .outputs
                .iter()
                .map(FreshCommitment::public_root)
                .collect(),
            batches: self
                .batches
                .iter()
                .map(FreshCommitment::public_root)
                .collect(),
            input_table: self.input_table.public_root(),
            output_table: self.output_table.public_root(),
        };
        st.validate().map_err(|_| Error::Statement)?;
        Ok(st)
    }
    /// Private prover/executor data, never part of a public statement or report.
    /// Index0,1,2 denotes initial/first-update/second-update execution proxies.
    pub fn execution_values(&self, step: usize) -> Result<&[B], Error> {
        if self.raw_float {
            return Err(Error::Shape);
        }
        self.output_values
            .get(6 + step)
            .filter(|_| step < 3)
            .map(Vec::as_slice)
            .ok_or(Error::Shape)
    }
    pub fn raw_updated_weights(&self, step: usize) -> Result<Vec<u32>, Error> {
        use ark_ff::PrimeField;
        let role = match step {
            1 => 4,
            2 => 5,
            _ => return Err(Error::Shape),
        };
        Ok(self.output_values[role]
            .iter()
            .map(|v| v.into_bigint().0[0] as u32)
            .collect())
    }
}
fn check(st: &shared::Statement, p: &Prepared) -> Result<(), Error> {
    st.validate().map_err(|_| Error::Statement)?;
    if st.policy != p.policy {
        return Err(Error::Policy);
    }
    Ok(())
}
pub fn prove_state(
    st: &shared::Statement,
    p: &Prepared,
    root: &FreshCommitment,
) -> Result<argument::LiveProof, Error> {
    check(st, p)?;
    if !zkml_reduction::adamw_ssa_gkr::same_root(&st.state, &root.public_root()) {
        return Err(Error::Statement);
    }
    let c = &p.state.compiled.circuit;
    let circuit = Circuit {
        witness: c.witness.clone(),
        program: c.program.clone(),
    };
    argument::prove(
        &circuit,
        &p.state.groups(),
        &[root],
        &shared::context(st, b"recipe-state").map_err(|_| Error::Statement)?,
    )
    .map_err(|_| Error::Proof)
}
pub fn prove_batch(
    st: &shared::Statement,
    p: &Prepared,
    index: usize,
    root: &FreshCommitment,
) -> Result<argument::LiveProof, Error> {
    check(st, p)?;
    let spec = *numeric::batches().get(index).ok_or(Error::Shape)?;
    if !zkml_reduction::adamw_ssa_gkr::same_root(&st.batches[index], &root.public_root()) {
        return Err(Error::Statement);
    }
    let compile = if p.raw_float {
        numeric::compile_batch_raw_float
    } else {
        numeric::compile_batch
    };
    let c = compile(
        spec,
        &p.state_values,
        &p.input.batch(spec).map_err(|_| Error::Shape)?,
    )
    .map_err(|_| Error::Compilation)?;
    let groups = c.argument_groups();
    let circuit = Circuit {
        witness: c.circuit.witness,
        program: c.circuit.program,
    };
    argument::prove(
        &circuit,
        &groups,
        &[root],
        &shared::context(st, &shared::batch_stage(index)).map_err(|_| Error::Statement)?,
    )
    .map_err(|_| Error::Proof)
}
pub fn prove_input(
    st: &shared::Statement,
    roots: &Roots,
    inputs: &[&FreshCommitment],
) -> Result<zkml_reduction::private_training::global_word_join::Proof, Error> {
    if inputs.len() != 3 {
        return Err(Error::Shape);
    }
    let leaves = std::iter::once(&roots.state)
        .chain(inputs.iter().copied())
        .chain(&roots.batches)
        .collect::<Vec<_>>();
    join::prove(
        &shared::input_plan(),
        &shared::input_statement(st).map_err(|_| Error::Statement)?,
        &roots.input_table,
        &leaves,
    )
    .map_err(|_| Error::Proof)
}
pub fn prove_output(
    st: &shared::Statement,
    roots: &Roots,
) -> Result<zkml_reduction::private_training::global_word_join::Proof, Error> {
    let leaves = roots
        .batches
        .iter()
        .chain(&roots.outputs)
        .collect::<Vec<_>>();
    join::prove(
        &shared::output_plan(),
        &shared::output_statement(st).map_err(|_| Error::Statement)?,
        &roots.output_table,
        &leaves,
    )
    .map_err(|_| Error::Proof)
}
pub struct LiveProof {
    pub statement: shared::Statement,
    pub proof: shared::Proof,
}
pub fn assemble(
    expected: &numeric::Policy,
    statement: shared::Statement,
    proof: shared::Proof,
) -> Result<LiveProof, Error> {
    shared::verify_against(expected, &statement, &proof).map_err(|_| Error::Verification)?;
    Ok(LiveProof { statement, proof })
}
pub fn assemble_raw_float(
    expected: &numeric::Policy,
    statement: shared::Statement,
    proof: shared::Proof,
) -> Result<LiveProof, Error> {
    shared::verify_against_raw_float(expected, &statement, &proof)
        .map_err(|_| Error::Verification)?;
    Ok(LiveProof { statement, proof })
}
/// Convenience orchestration. For long jobs use the individual stage functions,
/// save each returned packet, and call assemble only after every stage exists.
pub fn prove(p: &Prepared, roots: &Roots, inputs: &[&FreshCommitment]) -> Result<LiveProof, Error> {
    let st = roots.statement(p.policy.clone(), inputs)?;
    let state = prove_state(&st, p, &roots.state)?.proof;
    let input = prove_input(&st, roots, inputs)?;
    let mut batches = Vec::new();
    for (index, root) in roots.batches.iter().enumerate() {
        batches.push(prove_batch(&st, p, index, root)?.proof);
    }
    let output = prove_output(&st, roots)?;
    let assemble = if p.raw_float {
        assemble_raw_float
    } else {
        assemble
    };
    assemble(
        &p.policy,
        st,
        shared::Proof {
            state,
            batches,
            input,
            output,
        },
    )
}
