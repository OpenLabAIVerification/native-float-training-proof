//! Witness-free verification of two full original training proofs and a native
//! AdamW update of ONE raw-master coordinate, with every other execution weight frozen.
//! The existing training transcript remains public; local privacy is conditional.
use crate::adamw_native_training::{self as training, Binding, MATRIX_ROLES, WeightBoundary};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroPcs;
use crate::resident::model::train_sound as tr;
use crate::shard_bind::TokenOpening;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Functional, Root};
use zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy;
use zkml_reduction::adamw_ssa_handoff::Proof as OptimizerPacket;
pub const OPTIMIZER_ROLES: [&str; 15] = [
    "raw-m1",
    "raw-v1",
    "raw-m2",
    "raw-v2",
    "raw-w0",
    "numeric-rounded-g1",
    "numeric-rounded-g2",
    "raw-w1",
    "raw-w2",
    "proxy-w1",
    "proxy-w2",
    "source-gradient1-f20",
    "source-gradient2-f20",
    "proxy-w0",
    "range-bytes",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Scope,
    Context,
    Shape,
    Root,
    Training,
    Optimizer,
    Coordinate,
    Freeze,
}
/// Verifier-approved policy, never trusted solely from a prover's manifest.
pub struct ApprovedSelection {
    pub parameter_index: usize,
    pub coordinate: usize,
    pub profile: [u8; 32],
    pub run: [u8; 32],
    pub recipe_commitment: [u8; 32],
    /// Independently approved public bounds, shared by both hidden rate words.
    pub lr_policy: LearningRatePolicy,
}
pub struct TrainingRef<'a> {
    pub binding: &'a Binding,
    pub commitments: &'a tr::TrainStepCommitments,
    pub public: &'a tr::TrainStepPublic<'a>,
    pub tokens: &'a TokenOpening<'a>,
    pub proof: &'a training::Proof,
}
pub struct OptimizerRef<'a> {
    pub targets: &'a [Root],
    pub packet: &'a OptimizerPacket,
    pub chunk: zkml_reduction::adamw_ssa::private_recipe::LogicalTensorChunk,
    pub local_len: usize,
    pub proxy_kind: zkml_reduction::adamw_ssa::native_optimizer::UpdatedProxyKind,
}
pub struct VerifiedLink {
    pub parameter_index: usize,
    pub coordinate: usize,
    pub final_weights: Vec<Root>,
    pub final_raw_master: Root,
}

/// Construct public policy from the enclosing verifier's approved scope.
/// Shared verification alone rebuilds the arithmetic program and source maps.
pub(crate) fn approved_optimizer_policy(
    parameter: &str,
    local_len: usize,
    chunk: zkml_reduction::adamw_ssa::private_recipe::LogicalTensorChunk,
    kind: zkml_reduction::adamw_ssa::native_optimizer::UpdatedProxyKind,
    run: [u8; 32],
    profile: [u8; 32],
    recipe_commitment: [u8; 32],
    lr_policy: LearningRatePolicy,
) -> Result<zkml_reduction::adamw_ssa_handoff::ApprovedAdamw, Error> {
    zkml_reduction::adamw_ssa_handoff::ApprovedAdamw::new(
        parameter,
        local_len,
        chunk,
        kind,
        run,
        profile,
        recipe_commitment,
        lr_policy,
    )
    .map_err(|_| Error::Optimizer)
}
/// Reject a caller-authored relation before examining any cryptographic proof.
/// The template is rebuilt by this verifier; no program or wire map is accepted
/// through `OptimizerRef`. A self-consistent digest of a weaker program is not
/// an approved AdamW statement.
pub(crate) fn canonical_optimizer_preflight(
    approved: &zkml_reduction::adamw_ssa_handoff::CanonicalTemplate,
    expected_context: &[u8],
    targets: &[Root],
    statement: &zkml_reduction::adamw_ssa_gkr::Statement,
    ports: &Root,
) -> Result<(), Error> {
    if statement.context != expected_context || approved.context != expected_context {
        return Err(Error::Context);
    }
    zkml_reduction::adamw_ssa_gkr::validate(&approved.program, statement)
        .map_err(|_| Error::Optimizer)?;
    if targets.len() != OPTIMIZER_ROLES.len()
        || approved.layout.slots.len() != OPTIMIZER_ROLES.len()
        || approved
            .layout
            .slots
            .iter()
            .zip(OPTIMIZER_ROLES)
            .any(|(s, r)| s.role != r)
    {
        return Err(Error::Shape);
    }
    let mut t = Transcript::new(b"ADAMW-SSA-CANONICAL-PREFLIGHT-v1");
    zkml_reduction::adamw_ssa_layout::bind_and_challenges(
        &approved.layout,
        ports,
        targets,
        statement.shape_sha256,
        expected_context,
        &mut t,
    )
    .map_err(|_| Error::Root)?;
    Ok(())
}
fn logical_len(b: &Binding, parameter: usize) -> Result<usize, Error> {
    b.validate().map_err(|_| Error::Shape)?;
    let d = b.dims;
    let n = match parameter {
        0 => d.n_vocab_vars.checked_add(d.n_model_vars),
        1..=4 => d.n_model_vars.checked_add(d.n_dim_vars),
        5..=7 => d.n_model_vars.checked_add(d.n_ff_vars),
        _ => None,
    }
    .ok_or(Error::Scope)?;
    1usize
        .checked_shl(u32::try_from(n).map_err(|_| Error::Shape)?)
        .ok_or(Error::Shape)
}
impl ApprovedSelection {
    pub fn context(&self, b: &Binding) -> Result<Vec<u8>, Error> {
        let len = logical_len(b, self.parameter_index)?;
        if self.coordinate >= len {
            return Err(Error::Scope);
        }
        let role = MATRIX_ROLES[self.parameter_index];
        zkml_reduction::adamw_ssa::native_optimizer::shared_context(
            role,
            zkml_reduction::adamw_ssa::private_recipe::LogicalTensorChunk {
                logical_tensor_len: len,
                global_offset: self.coordinate,
            },
            1,
            zkml_reduction::adamw_ssa::native_optimizer::UpdatedProxyKind::RepoFp8,
            self.run,
            self.profile,
            self.recipe_commitment,
            &self.lr_policy,
        )
        .map_err(|_| Error::Context)
    }
}
#[derive(Clone, Copy)]
pub struct CoordinatePair<'a> {
    pub local: &'a Root,
    pub full: &'a Root,
    pub index: usize,
}
pub fn coordinate_parameters(
    pairs: &[CoordinatePair<'_>],
    context: &[u8],
) -> Result<(Vec<Root>, Vec<Functional>, Transcript), Error> {
    if pairs.is_empty() || pairs.len() > pcs::MAX_ROOTS / 2 || context.len() > pcs::MAX_CONTEXT {
        return Err(Error::Shape);
    }
    let mut t = Transcript::new(b"OP3-NATIVE-ACTUAL-TRAINING-ADAMW-COORDINATE-v1");
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    t.absorb_bytes(&(pairs.len() as u64).to_le_bytes());
    for p in pairs {
        pcs::geometry(p.local).map_err(|_| Error::Root)?;
        pcs::geometry(p.full).map_err(|_| Error::Root)?;
        if p.index
            >= 1usize
                .checked_shl(p.full.variables as u32)
                .ok_or(Error::Shape)?
        {
            return Err(Error::Scope);
        }
        t.absorb_bytes(&(p.index as u64).to_le_bytes());
        for r in [p.local, p.full] {
            t.absorb_bytes(&(r.variables as u64).to_le_bytes());
            t.absorb_bytes(&[u8::from(r.commitment.hide)]);
            t.absorb_bytes(&r.commitment.root);
        }
    }
    let k = loop {
        let x = challenge_goldilocks2(&mut t);
        if !x.is_zero() {
            break x;
        }
    };
    let mut power = E::one();
    let mut roots = vec![];
    let mut forms = vec![];
    for p in pairs {
        for (r, index, scale) in [(p.local, 0usize, power), (p.full, p.index, -power)] {
            let point: Vec<_> = (0..r.variables)
                .map(|i| {
                    if (index >> i) & 1 == 1 {
                        E::one()
                    } else {
                        E::zero()
                    }
                })
                .collect();
            let mut f = pcs::mle_functional(r, &point).map_err(|_| Error::Root)?;
            for x in &mut f.column {
                *x *= scale;
            }
            roots.push(r.clone());
            forms.push(f);
        }
        power *= k;
    }
    Ok((roots, forms, t))
}
pub fn verify_coordinate_join(
    pairs: &[CoordinatePair<'_>],
    context: &[u8],
    proof: &pcs::Proof,
) -> Result<(), Error> {
    let (roots, forms, mut t) = coordinate_parameters(pairs, context)?;
    pcs::verify(&roots, &forms, E::zero(), context, proof, &mut t).map_err(|_| Error::Coordinate)
}
fn variables(b: &Binding) -> Vec<usize> {
    let d = b.dims;
    vec![
        d.n_vocab_vars + d.n_model_vars,
        d.n_model_vars + d.n_dim_vars,
        d.n_model_vars + d.n_dim_vars,
        d.n_model_vars + d.n_dim_vars,
        d.n_model_vars + d.n_dim_vars,
        d.n_model_vars + d.n_ff_vars,
        d.n_model_vars + d.n_ff_vars,
        d.n_model_vars + d.n_ff_vars,
    ]
}
pub fn sparse_statements(
    scope: &ApprovedSelection,
    first: &Binding,
    second: &Binding,
    targets: &[Root],
    final_selected: &Root,
) -> Result<[crate::adamw_native_sparse_update::Statement; 2], Error> {
    let context = scope.context(first)?;
    second.validate().map_err(|_| Error::Shape)?;
    if targets.len() != OPTIMIZER_ROLES.len()
        || first.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || second.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || first.dims != second.dims
        || first.step != 0
        || second.step != 1
        || first.context != context
        || second.context != context
    {
        return Err(Error::Scope);
    }
    let p = scope.parameter_index;
    let vs = variables(first);
    let mut c1 = context.clone();
    c1.extend(b"\0sparse-first-update-v1");
    let mut c2 = context;
    c2.extend(b"\0sparse-second-update-v1");
    Ok([
        crate::adamw_native_sparse_update::Statement {
            before: first.weights.clone(),
            after: second.weights.clone(),
            logical_variables: vs.clone(),
            selected_tensor: p,
            index: scope.coordinate,
            local_before: targets[13].clone(),
            local_after: targets[9].clone(),
            context: c1,
        },
        crate::adamw_native_sparse_update::Statement {
            before: vec![second.weights[p].clone()],
            after: vec![final_selected.clone()],
            logical_variables: vec![vs[p]],
            selected_tensor: 0,
            index: scope.coordinate,
            local_before: targets[9].clone(),
            local_after: targets[10].clone(),
            context: c2,
        },
    ])
}
/// Every input is public proof data or approved policy; no witness/executor is
/// used. This version rebuilds the canonical raw-master compiler template.
/// `expected_initial_raw` must come from the caller's fixed checkpoint manifest;
/// equality authenticates commitment identity, not external checkpoint provenance.
#[allow(clippy::too_many_arguments)]
pub fn verify_two_update_link(
    scope: &ApprovedSelection,
    pcs_original: &LigeroPcs,
    first: TrainingRef<'_>,
    second: TrainingRef<'_>,
    expected_initial_raw: &Root,
    optimizer: OptimizerRef<'_>,
    final_selected: &Root,
    coordinate_proof: &pcs::Proof,
    first_freeze: &crate::adamw_native_sparse_update::Proof,
    second_freeze: &crate::adamw_native_sparse_update::Proof,
) -> Result<VerifiedLink, Error> {
    training::require_execution_carriers(
        first.binding,
        second.binding,
        std::slice::from_ref(expected_initial_raw),
    )
    .map_err(|_| Error::Scope)?;
    let context = scope.context(first.binding)?;
    if optimizer.chunk.logical_tensor_len != logical_len(first.binding, scope.parameter_index)?
        || optimizer.chunk.global_offset != scope.coordinate
        || optimizer.local_len != 1
        || optimizer.proxy_kind
            != zkml_reduction::adamw_ssa::native_optimizer::UpdatedProxyKind::RepoFp8
    {
        return Err(Error::Shape);
    }
    if first.binding.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || second.binding.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || first.binding.dims != second.binding.dims
        || first.binding.step != 0
        || second.binding.step != 1
        || first.binding.context != context
        || second.binding.context != context
        || optimizer.packet.statement.context != context
    {
        return Err(Error::Context);
    }
    if optimizer.targets.len() != OPTIMIZER_ROLES.len()
        || !training::same_root(&optimizer.targets[4], expected_initial_raw)
    {
        return Err(Error::Shape);
    }
    pcs::geometry(final_selected).map_err(|_| Error::Root)?;
    if final_selected.variables < variables(first.binding)[scope.parameter_index] {
        return Err(Error::Shape);
    }
    let policy = approved_optimizer_policy(
        MATRIX_ROLES[scope.parameter_index],
        optimizer.local_len,
        optimizer.chunk,
        optimizer.proxy_kind,
        scope.run,
        scope.profile,
        scope.recipe_commitment,
        scope.lr_policy,
    )?;
    let approved = policy
        .preflight_statement(&optimizer.packet.statement)
        .map_err(|_| Error::Optimizer)?;
    canonical_optimizer_preflight(
        &approved,
        &context,
        optimizer.targets,
        &optimizer.packet.statement,
        &optimizer.packet.ports,
    )?;
    training::verify(
        first.binding,
        pcs_original,
        first.commitments,
        first.public,
        first.tokens,
        first.proof,
    )
    .map_err(|_| Error::Training)?;
    training::verify(
        second.binding,
        pcs_original,
        second.commitments,
        second.public,
        second.tokens,
        second.proof,
    )
    .map_err(|_| Error::Training)?;
    zkml_reduction::adamw_ssa_handoff::verify_adamw(&policy, optimizer.targets, optimizer.packet)
        .map_err(|_| Error::Optimizer)?;
    let p = scope.parameter_index;
    let pairs = [
        CoordinatePair {
            local: &optimizer.targets[13],
            full: &first.binding.weights[p],
            index: scope.coordinate,
        },
        CoordinatePair {
            local: &optimizer.targets[11],
            full: &first.binding.gradients[p],
            index: scope.coordinate,
        },
        CoordinatePair {
            local: &optimizer.targets[12],
            full: &second.binding.gradients[p],
            index: scope.coordinate,
        },
        CoordinatePair {
            local: &optimizer.targets[9],
            full: &second.binding.weights[p],
            index: scope.coordinate,
        },
        CoordinatePair {
            local: &optimizer.targets[10],
            full: final_selected,
            index: scope.coordinate,
        },
    ];
    verify_coordinate_join(&pairs, &context, coordinate_proof)?;
    let [s1, s2] = sparse_statements(
        scope,
        first.binding,
        second.binding,
        optimizer.targets,
        final_selected,
    )?;
    crate::adamw_native_sparse_update::verify(&s1, first_freeze).map_err(|_| Error::Freeze)?;
    crate::adamw_native_sparse_update::verify(&s2, second_freeze).map_err(|_| Error::Freeze)?;
    let mut final_weights = second.binding.weights.clone();
    final_weights[p] = final_selected.clone();
    Ok(VerifiedLink {
        parameter_index: p,
        coordinate: scope.coordinate,
        final_weights,
        final_raw_master: optimizer.targets[8].clone(),
    })
}

#[cfg(test)]
mod canonical_policy_tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use zkml_reduction::adamw_ssa::{
        AdamwInput, LinearGate, MulGate,
        native_optimizer::{UpdatedProxyKind, compile_native_optimizer, shared_context},
        private_recipe::{LogicalTensorChunk, Recipe, recipe_commitment},
    };
    use zkml_reduction::adamw_ssa_gkr as kernels;

    fn synthetic_root(variables: usize, tag: u8) -> Root {
        Root {
            variables,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([tag; 32], true),
        }
    }

    /// Host policy regression, not a generated cryptographic proof. The weaker
    /// relation is genuinely satisfiable by forged W1/W2 and has its own valid
    /// self-consistent digest, counts, byte memberships and root geometry.
    #[test]
    fn canonical_policy_rejects_satisfiable_weakened_adamw_relation_before_crypto() {
        let (run, profile, nonce) = ([2; 32], [3; 32], [7; 32]);
        let recipe = Recipe {
            beta1: 0x3f000000,
            beta2: 0x3f000000,
            epsilon: 0x3a800000,
            weight_decay: 0,
            learning_rates: [0x3a800000; 2],
        };
        let digest = recipe_commitment(&recipe, nonce, run, profile);
        let lr_policy = crate::adamw_committed_recipe::development_learning_rate_policy_for_test();
        let chunk = LogicalTensorChunk::full(1);
        let kind = UpdatedProxyKind::RepoFp8;
        let c = compile_native_optimizer(
            &AdamwInput {
                weights: vec![0x3f800000],
                gradients: [vec![0], vec![0]],
            },
            &[vec![0], vec![0]],
            &recipe,
            nonce,
            run,
            profile,
            digest,
            chunk,
            kind,
            &lr_policy,
        )
        .unwrap();
        c.compiled.circuit.check().unwrap();
        let original = &c.compiled.circuit.program;
        let mut forged = c.compiled.circuit.witness.clone();
        for role in [7, 8] {
            let wire = c.groups[role].wires[0];
            assert!(!original.byte_queries.contains(&wire));
            forged[wire] = B::zero();
        }
        assert!(original.check(&forged).is_err());
        let mut weak = original.clone();
        // Keep all public counts and byte-query IDs. Replace every arithmetic
        // gate with the satisfied zero-wire identity instead of merely
        // corrupting an honest proof's shape digest.
        for gate in weak.linear.iter_mut().skip(1) {
            *gate = LinearGate {
                left: 1,
                right: 1,
                out: 1,
                ca: B::zero(),
                cb: B::zero(),
                constant: B::zero(),
            };
        }
        for gate in &mut weak.mul {
            *gate = MulGate {
                left: 1,
                right: 1,
                out: 1,
            };
        }
        assert!(weak.shape_ok());
        weak.check(&forged).unwrap();
        assert_ne!(weak.digest(), original.digest());
        let context =
            shared_context("w_embed", chunk, 1, kind, run, profile, digest, &lr_policy).unwrap();
        let nw = weak.wires.next_power_of_two().trailing_zeros() as usize;
        let no = kernels::trace_variables(&weak).unwrap() + 3;
        let mut statement = kernels::Statement {
            shape_sha256: weak.digest(),
            context,
            witness: synthetic_root(nw.max(pcs::MIN_VARIABLES), 11),
            operands: synthetic_root(no.max(pcs::MIN_VARIABLES), 12),
            wires: weak.wires,
            operations: weak.linear.len() + weak.mul.len(),
        };
        // The weak statement really matches the weak relation; rejection below
        // must come from canonical AdamW policy, not malformed serialization.
        kernels::validate(&weak, &statement).unwrap();
        let policy =
            approved_optimizer_policy("w_embed", 1, chunk, kind, run, profile, digest, lr_policy)
                .unwrap();
        assert!(policy.preflight_statement(&statement).is_err());
        statement.shape_sha256 = original.digest();
        policy.preflight_statement(&statement).unwrap();
    }
}
