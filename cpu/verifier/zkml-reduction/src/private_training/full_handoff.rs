//! Streaming verifier for the bounded two-update, 116-parameter CPU recipe.
//!
//! Authenticated provisional FIELD forwards feed the declared per-operation FP32
//! backward recipe (including straight-through cast adjoints) and FP32 AdamW
//! batches. All 11 unique tensors participate; no coordinate is frozen or
//! substituted by an unproved gradient. Components are checked one packet at a time.
//!
//! Commitment openings use `adamw_native_private_pcs`: a distinct masked joint
//! linear-functional opening argument over the existing Ligero-style RS/Keccak
//! commitment format, not the legacy `LigeroPcs::verify` opening path. This
//! version fixes exactly 896 queries through
//! `zkml_verifier::private_training::PCS_QUERIES`; the legacy inference
//! `MIN_PCS_QUERIES` floor does not select this path's parameters.
//!
//! Native opening/masking/LogUp/ROM soundness and privacy remain conditional on
//! their own security and composition assumptions. Neither stock GPU equivalence
//! nor native forward/backward equivalence is established here.
use super::{
    argument, argument_root_policy::CompositionInventory, fp32_backward, fp32_full_layout,
    full_backward, global_word_join as join, native_optimizer_full as optimizer, numeric_step,
    numerical_gradient, step, step_circuit,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::{
    learning_rate_policy::LearningRatePolicy, native_optimizer_full as numeric,
};
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use zkml_verifier::private_training as boundary;
use zkml_verifier::wire::{self, WireError};

pub use boundary::{MAX_SCOPE_BYTES, MAX_STATEMENT_BYTES, VERSION};
#[derive(Clone)]
pub struct Scope {
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
    /// Independently approved commitment to ALL116 initial raw FP32 words.
    pub initial_raw: Root,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Statement {
    pub scope: Scope,
    pub first_step: numeric_step::Statement,
    pub second_step: numeric_step::Statement,
    pub first_backward: full_backward::Statement,
    pub second_backward: full_backward::Statement,
    pub optimizer: optimizer::Statement,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Scope,
    Profile,
    Context,
    Root,
    Backward,
    Optimizer,
    Manifest,
    Composition,
    Argument,
    Join,
    Incomplete,
    Reader,
}
fn same(a: &Root, b: &Root) -> bool {
    crate::adamw_ssa_gkr::same_root(a, b)
}
fn profile_bytes(p: &step_circuit::Profile) -> Result<Vec<u8>, Error> {
    p.validate().map_err(|_| Error::Profile)?;
    numeric_step::recipe_for_profile(p).map_err(|_| Error::Profile)?;
    Ok(step::statement_to_bytes(&step::Statement {
        profile: p.clone(),
        context: Vec::new(),
        roots: Vec::new(),
    }))
}
pub fn numerical_profile_id(p: &step_circuit::Profile) -> Result<[u8; 32], Error> {
    let recipe = numeric_step::recipe_for_profile(p).map_err(|_| Error::Profile)?;
    let layout = fp32_full_layout::plan(&recipe).map_err(|_| Error::Profile)?;
    let mut h = Sha256::new();
    h.update(VERSION);
    h.update(profile_bytes(p)?);
    h.update(fp32_backward::VERSION);
    h.update(recipe.digest().map_err(|_| Error::Profile)?);
    h.update(layout.digest());
    h.update(numeric::VERSION);
    h.update(join::plan_digest(&optimizer::input_plan()).map_err(|_| Error::Manifest)?);
    h.update(join::plan_digest(&optimizer::output_plan()).map_err(|_| Error::Manifest)?);
    Ok(h.finalize().into())
}
impl Scope {
    /// Public data only: the dependency-free auditor boundary cannot contain a
    /// witness, a field implementation, or a prover handle.
    pub fn public_scope(&self) -> boundary::Scope {
        boundary::Scope {
            run: self.run,
            profile: self.profile,
            recipe_commitment: self.recipe_commitment,
            lr_policy: boundary::LearningRatePolicy::new(self.lr_policy.bounds())
                .expect("validated learning-rate policy"),
            initial_raw: boundary::Root {
                variables: self.initial_raw.variables,
                hide: self.initial_raw.commitment.hide,
                root: self.initial_raw.commitment.root,
            },
            context: self.context.clone(),
        }
    }

    pub fn from_public(s: &boundary::Scope) -> Result<Self, WireError> {
        s.validate()?;
        let scope = Self {
            run: s.run,
            profile: s.profile,
            recipe_commitment: s.recipe_commitment,
            lr_policy: LearningRatePolicy::new(s.lr_policy.bounds())
                .map_err(|_| WireError::NonCanonical)?,
            initial_raw: Root {
                variables: s.initial_raw.variables,
                commitment: LigeroCommitment::with_hiding(s.initial_raw.root, s.initial_raw.hide),
            },
            context: s.context.clone(),
        };
        scope.validate().map_err(|_| WireError::NonCanonical)?;
        Ok(scope)
    }

    pub fn validate(&self) -> Result<(), Error> {
        self.public_scope().validate().map_err(|_| Error::Scope)?;
        if pcs::geometry(&self.initial_raw).is_err() {
            return Err(Error::Scope);
        }
        Ok(())
    }
}
pub fn stage_context(s: &Scope, index: usize) -> Result<Vec<u8>, Error> {
    s.validate()?;
    if index > 1 {
        return Err(Error::Context);
    }
    let mut h = Sha256::new();
    h.update(VERSION);
    h.update(b"forward");
    h.update(scope_to_bytes(s));
    h.update([index as u8]);
    Ok(h.finalize().to_vec())
}
pub fn backward_context(
    s: &Scope,
    forward: &numeric_step::Statement,
    index: usize,
) -> Result<Vec<u8>, Error> {
    forward.validate().map_err(|_| Error::Profile)?;
    let mut h = Sha256::new();
    h.update(VERSION);
    h.update(b"backward");
    h.update(stage_context(s, index)?);
    h.update(numeric_step::statement_to_bytes(forward));
    Ok(h.finalize().to_vec())
}
impl Statement {
    /// Re-express every public field through the canonical, dependency-free
    /// statement codec. Existing bytes are preserved, including transcript inputs.
    pub fn public_statement(&self) -> Result<boundary::Statement, WireError> {
        boundary::Statement::from_bytes(&statement_to_bytes(self))
    }

    /// Convert approved public data to arithmetic-side views. The nested
    /// reductions still check recipe digests, circuit layouts and PCS geometry;
    /// structural validation in the boundary does not replace those checks.
    pub fn from_public(st: &boundary::Statement) -> Result<Self, WireError> {
        st.validate()?;
        let converted = Self {
            scope: Scope::from_public(&st.scope)?,
            first_step: numeric_step::statement_from_bytes(&st.first_step.to_bytes())?,
            second_step: numeric_step::statement_from_bytes(&st.second_step.to_bytes())?,
            first_backward: full_backward::statement_from_bytes(&st.first_backward.to_bytes())?,
            second_backward: full_backward::statement_from_bytes(&st.second_backward.to_bytes())?,
            optimizer: optimizer::statement_from_bytes(&st.optimizer.to_bytes())?,
        };
        converted.validate().map_err(|_| WireError::NonCanonical)?;
        Ok(converted)
    }

    fn forward(&self, index: usize) -> Result<&numeric_step::Statement, Error> {
        match index {
            0 => Ok(&self.first_step),
            1 => Ok(&self.second_step),
            _ => Err(Error::Manifest),
        }
    }
    fn backward(&self, index: usize) -> Result<&full_backward::Statement, Error> {
        match index {
            0 => Ok(&self.first_backward),
            1 => Ok(&self.second_backward),
            _ => Err(Error::Manifest),
        }
    }
    pub fn validate(&self) -> Result<(), Error> {
        // Applies equally to decoded files and callers constructing native views
        // directly. No alternate entry point bypasses the public boundary policy.
        self.public_statement().map_err(|_| Error::Profile)?;
        self.scope.validate()?;
        if profile_bytes(&self.first_step.base.profile)?
            != profile_bytes(&self.second_step.base.profile)?
        {
            return Err(Error::Profile);
        }
        for index in 0..2 {
            let f = self.forward(index)?;
            let b = self.backward(index)?;
            f.validate().map_err(|_| Error::Profile)?;
            b.validate().map_err(|_| Error::Backward)?;
            if numerical_profile_id(&f.base.profile)? != self.scope.profile
                || f.base.context != stage_context(&self.scope, index)?
            {
                return Err(Error::Context);
            }
            if profile_bytes(&b.profile)? != profile_bytes(&f.base.profile)?
                || b.recipe_sha256 != f.recipe_sha256
                || !same(&b.anchor, &f.anchors)
                || b.context != backward_context(&self.scope, f, index)?
            {
                return Err(Error::Backward);
            }
            if f.base.roots.len() != 24 || b.gradients.len() != 11 {
                return Err(Error::Root);
            }
        }
        self.optimizer.validate().map_err(|_| Error::Optimizer)?;
        let p = &self.optimizer.policy;
        if p.run != self.scope.run
            || p.profile != self.scope.profile
            || p.recipe_commitment != self.scope.recipe_commitment
            || p.lr_policy != self.scope.lr_policy
            || !same(&self.optimizer.inputs[0], &self.scope.initial_raw)
        {
            return Err(Error::Optimizer);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgumentKind {
    Forward(usize),
    Conversion { step: usize, index: usize },
    BackwardPart { step: usize, index: usize },
    OptimizerState,
    OptimizerBatch(usize),
}
#[derive(Clone)]
pub struct ArgumentDescriptor {
    pub kind: ArgumentKind,
    pub file: String,
    pub targets: Vec<Root>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinKind {
    BackwardInput(usize),
    BackwardParts(usize),
    BackwardOutputs(usize),
    OptimizerInput,
    OptimizerOutput,
    GradientProjection(usize),
    ExecutionProjection(usize),
}
#[derive(Clone)]
pub struct JoinDescriptor {
    pub kind: JoinKind,
    pub file: String,
    pub plan: join::Plan,
    pub statement: join::Statement,
}
fn context(st: &Statement, kind: JoinKind) -> Result<Vec<u8>, Error> {
    let mut h = Sha256::new();
    h.update(VERSION);
    h.update(statement_to_bytes(st));
    h.update(format!("{kind:?}").as_bytes());
    Ok(h.finalize().to_vec())
}
pub fn argument_manifest(st: &Statement) -> Result<Vec<ArgumentDescriptor>, Error> {
    st.validate()?;
    let mut out = Vec::new();
    for index in 0..2 {
        let f = st.forward(index)?;
        let mut targets = f.base.roots.clone();
        targets.push(f.anchors.clone());
        out.push(ArgumentDescriptor {
            kind: ArgumentKind::Forward(index),
            file: format!("step-{index}.argument"),
            targets,
        });
    }
    for index in 0..2 {
        let b = st.backward(index)?;
        for part in 0..numerical_gradient::CONVERSION_PARTS {
            out.push(ArgumentDescriptor {
                kind: ArgumentKind::Conversion {
                    step: index,
                    index: part,
                },
                file: format!("backward-{index}-conversion-{part:02}.argument"),
                targets: full_backward::conversion_targets(b),
            });
        }
        for part in 0..b.local_ports.len() {
            out.push(ArgumentDescriptor {
                kind: ArgumentKind::BackwardPart {
                    step: index,
                    index: part,
                },
                file: format!("backward-{index}-part-{part:03}.argument"),
                targets: full_backward::part_targets(b, part).map_err(|_| Error::Backward)?,
            });
        }
    }
    out.push(ArgumentDescriptor {
        kind: ArgumentKind::OptimizerState,
        file: "optimizer-state.argument".into(),
        targets: vec![st.optimizer.state.clone()],
    });
    for (index, root) in st.optimizer.batches.iter().enumerate() {
        out.push(ArgumentDescriptor {
            kind: ArgumentKind::OptimizerBatch(index),
            file: format!("optimizer-batch-{index:02}.argument"),
            targets: vec![root.clone()],
        });
    }
    Ok(out)
}
fn projection(st: &Statement, kind: JoinKind) -> Result<JoinDescriptor, Error> {
    let (table, leaves, prefix) = match kind {
        JoinKind::GradientProjection(0) => (
            st.optimizer.inputs[1].clone(),
            st.first_backward.gradients.clone(),
            "gradient-0",
        ),
        JoinKind::GradientProjection(1) => (
            st.optimizer.inputs[2].clone(),
            st.second_backward.gradients.clone(),
            "gradient-1",
        ),
        JoinKind::ExecutionProjection(0) => (
            st.optimizer.outputs[6].clone(),
            st.first_step.base.roots[1..12].to_vec(),
            "execution-0",
        ),
        JoinKind::ExecutionProjection(1) => (
            st.optimizer.outputs[7].clone(),
            st.second_step.base.roots[1..12].to_vec(),
            "execution-1",
        ),
        _ => return Err(Error::Manifest),
    };
    let mut offset = 0;
    let mut roles = Vec::new();
    for (role, &len) in numeric::TENSOR_LENGTHS.iter().enumerate() {
        roles.push(join::Leaf {
            role: format!("{prefix}/{}", numeric::TENSOR_NAMES[role]),
            local_len: len,
            cells: (0..len)
                .map(|local| join::Cell {
                    local,
                    table: offset + local,
                })
                .collect(),
        });
        offset += len;
    }
    if offset != 116 {
        return Err(Error::Manifest);
    }
    let plan = join::Plan {
        table_len: 116,
        zero: None,
        leaves: roles,
    };
    let statement =
        join::Statement::new(&plan, table, leaves, context(st, kind)?).map_err(|_| Error::Join)?;
    Ok(JoinDescriptor {
        kind,
        file: format!("{prefix}-projection.join"),
        plan,
        statement,
    })
}
pub fn join_manifest(st: &Statement) -> Result<Vec<JoinDescriptor>, Error> {
    st.validate()?;
    let mut out = Vec::new();
    for index in 0..2 {
        for (local, kind) in [
            (
                full_backward::JoinKind::Input,
                JoinKind::BackwardInput(index),
            ),
            (
                full_backward::JoinKind::Parts,
                JoinKind::BackwardParts(index),
            ),
            (
                full_backward::JoinKind::Outputs,
                JoinKind::BackwardOutputs(index),
            ),
        ] {
            let (plan, statement) =
                full_backward::join(st.backward(index)?, local).map_err(|_| Error::Join)?;
            let suffix = match local {
                full_backward::JoinKind::Input => "input",
                full_backward::JoinKind::Parts => "parts",
                full_backward::JoinKind::Outputs => "outputs",
            };
            out.push(JoinDescriptor {
                kind,
                file: format!("backward-{index}-{suffix}.join"),
                plan,
                statement,
            });
        }
    }
    out.push(JoinDescriptor {
        kind: JoinKind::OptimizerInput,
        file: "optimizer-input.join".into(),
        plan: optimizer::input_plan(),
        statement: optimizer::input_statement(&st.optimizer).map_err(|_| Error::Join)?,
    });
    out.push(JoinDescriptor {
        kind: JoinKind::OptimizerOutput,
        file: "optimizer-output.join".into(),
        plan: optimizer::output_plan(),
        statement: optimizer::output_statement(&st.optimizer).map_err(|_| Error::Join)?,
    });
    for kind in [
        JoinKind::GradientProjection(0),
        JoinKind::GradientProjection(1),
        JoinKind::ExecutionProjection(0),
        JoinKind::ExecutionProjection(1),
    ] {
        out.push(projection(st, kind)?);
    }
    Ok(out)
}
pub struct Verified {
    pub parameter_tensors: usize,
    pub updated_raw_parameters: usize,
    pub first_raw_weights: Root,
    pub final_raw_weights: Root,
    pub final_execution_weights: Root,
    pub final_first_moments: Root,
    pub final_second_moments: Root,
}
/// Once a packet fails, the verifier remains poisoned. Finish is possible only
/// after every canonical argument and every direct join has been accepted once.
pub struct StreamVerifier {
    statement: Statement,
    arguments: Vec<ArgumentDescriptor>,
    joins: Vec<JoinDescriptor>,
    inventory: CompositionInventory,
    next: usize,
    seen: Vec<bool>,
    poisoned: bool,
}
impl StreamVerifier {
    pub fn new(expected: &Scope, st: &Statement) -> Result<Self, Error> {
        expected.validate()?;
        st.validate()?;
        if scope_to_bytes(expected) != scope_to_bytes(&st.scope) {
            return Err(Error::Scope);
        }
        let arguments = argument_manifest(st)?;
        let joins = join_manifest(st)?;
        let mut extra = Vec::new();
        for j in &joins {
            extra.extend(
                join::opening_charges(&j.plan, &j.statement).map_err(|_| Error::Composition)?,
            );
        }
        let targets = arguments
            .iter()
            .map(|a| a.targets.clone())
            .collect::<Vec<_>>();
        let inventory =
            CompositionInventory::new(&targets, &extra).map_err(|_| Error::Composition)?;
        let seen = vec![false; joins.len()];
        Ok(Self {
            statement: st.clone(),
            arguments,
            joins,
            inventory,
            next: 0,
            seen,
            poisoned: false,
        })
    }
    pub fn next_argument(&self) -> Option<&ArgumentDescriptor> {
        self.arguments.get(self.next)
    }
    pub fn joins(&self) -> &[JoinDescriptor] {
        &self.joins
    }
    pub fn verify_argument(
        &mut self,
        kind: ArgumentKind,
        proof: &argument::Proof,
    ) -> Result<(), Error> {
        if self.poisoned || self.arguments.get(self.next).is_none_or(|a| a.kind != kind) {
            self.poisoned = true;
            return Err(Error::Manifest);
        }
        self.poisoned = true;
        match kind {
            ArgumentKind::Forward(index) => {
                numeric_step::verify(self.statement.forward(index)?, proof)
                    .map_err(|_| Error::Argument)?
            }
            ArgumentKind::Conversion { step, index } => {
                full_backward::verify_conversion(self.statement.backward(step)?, index, proof)
                    .map_err(|_| Error::Argument)?
            }
            ArgumentKind::BackwardPart { step, index } => {
                full_backward::verify_part(self.statement.backward(step)?, index, proof)
                    .map_err(|_| Error::Argument)?
            }
            ArgumentKind::OptimizerState => {
                let (c, groups, _) = optimizer::state_circuit(&self.statement.optimizer.policy)
                    .map_err(|_| Error::Optimizer)?;
                argument::verify(
                    &c.program,
                    &groups,
                    &[self.statement.optimizer.state.clone()],
                    &optimizer::context(&self.statement.optimizer, b"recipe-state")
                        .map_err(|_| Error::Optimizer)?,
                    proof,
                )
                .map_err(|_| Error::Argument)?;
            }
            ArgumentKind::OptimizerBatch(index) => {
                let (_, _, state) = optimizer::state_circuit(&self.statement.optimizer.policy)
                    .map_err(|_| Error::Optimizer)?;
                let spec = *numeric::batches().get(index).ok_or(Error::Manifest)?;
                let (c, groups) =
                    optimizer::batch_circuit(spec, &state).map_err(|_| Error::Optimizer)?;
                argument::verify(
                    &c.program,
                    &groups,
                    &[self.statement.optimizer.batches[index].clone()],
                    &optimizer::context(&self.statement.optimizer, &optimizer::batch_stage(index))
                        .map_err(|_| Error::Optimizer)?,
                    proof,
                )
                .map_err(|_| Error::Argument)?;
            }
        }
        self.inventory
            .record_packet(proof, &self.arguments[self.next].targets)
            .map_err(|_| Error::Composition)?;
        self.next += 1;
        self.poisoned = false;
        Ok(())
    }
    pub fn verify_join(&mut self, kind: JoinKind, proof: &join::Proof) -> Result<(), Error> {
        if self.poisoned || self.next != self.arguments.len() {
            self.poisoned = true;
            return Err(Error::Incomplete);
        }
        self.poisoned = true;
        let index = self
            .joins
            .iter()
            .position(|j| j.kind == kind)
            .ok_or(Error::Manifest)?;
        if self.seen[index] {
            return Err(Error::Manifest);
        }
        let j = &self.joins[index];
        join::verify(&j.plan, &j.statement, proof).map_err(|_| Error::Join)?;
        self.seen[index] = true;
        self.poisoned = false;
        Ok(())
    }
    pub fn finish(self) -> Result<Verified, Error> {
        if self.poisoned || self.next != self.arguments.len() || self.seen.iter().any(|&s| !s) {
            return Err(Error::Incomplete);
        }
        self.inventory.finish().map_err(|_| Error::Composition)?;
        let out = &self.statement.optimizer.outputs;
        Ok(Verified {
            parameter_tensors: 11,
            updated_raw_parameters: 116,
            first_raw_weights: out[4].clone(),
            final_raw_weights: out[5].clone(),
            final_execution_weights: out[8].clone(),
            final_first_moments: out[2].clone(),
            final_second_moments: out[3].clone(),
        })
    }
}
/// Readers supply public saved packets only. Each proof drops before the next
/// is decoded; this API neither needs prover state nor retains a GB proof Vec.
pub fn verify_stream(
    expected: &Scope,
    st: &Statement,
    mut read_argument: impl FnMut(&ArgumentDescriptor) -> Result<argument::Proof, Error>,
    mut read_join: impl FnMut(&JoinDescriptor) -> Result<join::Proof, Error>,
) -> Result<Verified, Error> {
    let mut verifier = StreamVerifier::new(expected, st)?;
    while let Some(desc) = verifier.next_argument().cloned() {
        let proof = read_argument(&desc)?;
        verifier.verify_argument(desc.kind, &proof)?;
    }
    let joins = verifier.joins().to_vec();
    for desc in joins {
        let proof = read_join(&desc)?;
        verifier.verify_join(desc.kind, &proof)?;
    }
    verifier.finish()
}

pub fn scope_to_bytes(s: &Scope) -> Vec<u8> {
    s.public_scope().to_bytes()
}
pub fn scope_from_bytes(bytes: &[u8]) -> Result<Scope, WireError> {
    Scope::from_public(&boundary::Scope::from_bytes(bytes)?)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PFHSTS01".to_vec();
    wire::put_bytes(&mut out, &scope_to_bytes(&st.scope));
    wire::put_bytes(&mut out, &numeric_step::statement_to_bytes(&st.first_step));
    wire::put_bytes(&mut out, &numeric_step::statement_to_bytes(&st.second_step));
    wire::put_bytes(
        &mut out,
        &full_backward::statement_to_bytes(&st.first_backward),
    );
    wire::put_bytes(
        &mut out,
        &full_backward::statement_to_bytes(&st.second_backward),
    );
    wire::put_bytes(&mut out, &optimizer::statement_to_bytes(&st.optimizer));
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    Statement::from_public(&boundary::Statement::from_bytes(bytes)?)
}
