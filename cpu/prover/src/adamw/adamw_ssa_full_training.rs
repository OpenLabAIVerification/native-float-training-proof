//! Exhaustive native CPU AdamW for the existing original training recipe.
//! Canonical chunks cover every matrix coordinate. Original training remains
//! public; security status is documented in the versioned native argument.
use crate::adamw_native_training::{self as training, Binding, MATRIX_ROLES, WeightBoundary};
use crate::adamw_ssa_training_chain::{
    OPTIMIZER_ROLES, OptimizerRef, TrainingRef, approved_optimizer_policy,
    canonical_optimizer_preflight,
};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroPcs;
use crate::resident::model::forward::ModelDims;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Functional, Root};
use zkml_reduction::adamw_ssa::learning_rate_policy::LearningRatePolicy;
use zkml_reduction::adamw_ssa::native_optimizer::UpdatedProxyKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Scope,
    Context,
    Root,
    Training,
    Optimizer,
    Packing,
}
pub struct ApprovedRun {
    pub profile: [u8; 32],
    pub run: [u8; 32],
    pub recipe_commitment: [u8; 32],
    /// One verifier-approved rate policy applies to every parameter chunk.
    pub lr_policy: LearningRatePolicy,
    pub chunk_variables: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpec {
    pub parameter: usize,
    pub offset: usize,
    pub len: usize,
    pub logical_tensor_len: usize,
}
pub struct ChunkRef<'a> {
    pub spec: ChunkSpec,
    pub optimizer: OptimizerRef<'a>,
}
pub struct VerifiedFullLink {
    /// Execution-proxy tensors consumed by the original training wrapper.
    pub final_weights: Vec<Root>,
    pub final_execution_weights: Vec<Root>,
    /// Raw binary32 W2 chunks, in the same canonical order as `ApprovedRun::plan`.
    /// These are optimizer state, not the rounded execution-weight tensors.
    pub final_raw_masters: Vec<Root>,
    pub updated_parameters: usize,
    pub chunks: usize,
}
pub fn logical_arities(d: ModelDims) -> Result<[usize; 8], Error> {
    if d.n_layers != 1
        || d.n_q_heads != 1
        || d.n_kv_heads != 1
        || d.n_dim_vars != d.n_model_vars
        || d.n_s_vars > 10
    {
        return Err(Error::Scope);
    }
    let e = d
        .n_vocab_vars
        .checked_add(d.n_model_vars)
        .ok_or(Error::Shape)?;
    let a = d
        .n_model_vars
        .checked_add(d.n_dim_vars)
        .ok_or(Error::Shape)?;
    let m = d
        .n_model_vars
        .checked_add(d.n_ff_vars)
        .ok_or(Error::Shape)?;
    let arities = [e, a, a, a, a, m, m, m];
    if arities.iter().any(|&n| n > pcs::MAX_VARIABLES) {
        return Err(Error::Shape);
    }
    Ok(arities)
}
impl ApprovedRun {
    pub fn plan(&self, dims: ModelDims) -> Result<Vec<ChunkSpec>, Error> {
        if self.chunk_variables != 0 {
            return Err(Error::Shape);
        }
        let mut out = vec![];
        for (parameter, arity) in logical_arities(dims)?.into_iter().enumerate() {
            let logical_tensor_len = 1usize << arity;
            let len = 1usize << self.chunk_variables.min(arity);
            if logical_tensor_len / len + 1 > pcs::MAX_ROOTS {
                return Err(Error::Shape);
            }
            for offset in (0..logical_tensor_len).step_by(len) {
                out.push(ChunkSpec {
                    parameter,
                    offset,
                    len,
                    logical_tensor_len,
                });
            }
        }
        Ok(out)
    }
    pub fn context(&self, d: ModelDims) -> Result<Vec<u8>, Error> {
        let plan = self.plan(d)?;
        let mut c = b"SSA-ALL-MATRIX-ADAMW-TRAINING-v2-RAW-MASTER-EXECUTION-CARRIER\0".to_vec();
        c.extend(self.profile);
        c.extend(self.run);
        c.extend(self.recipe_commitment);
        let lr_policy = self.lr_policy.canonical_bytes();
        c.extend((lr_policy.len() as u64).to_le_bytes());
        c.extend(lr_policy);
        for n in [
            d.n_layers,
            d.n_s_vars,
            d.n_model_vars,
            d.n_ff_vars,
            d.n_dim_vars,
            d.n_q_heads,
            d.n_kv_heads,
            d.n_vocab_vars,
            self.chunk_variables,
            plan.len(),
        ] {
            c.extend((n as u64).to_le_bytes());
        }
        for s in plan {
            for n in [s.parameter, s.offset, s.len, s.logical_tensor_len] {
                c.extend((n as u64).to_le_bytes());
            }
        }
        if c.len() > pcs::MAX_CONTEXT {
            return Err(Error::Context);
        }
        Ok(c)
    }
    pub fn chunk_context(&self, s: ChunkSpec) -> Result<Vec<u8>, Error> {
        if s.parameter >= 8
            || s.len == 0
            || s.len > 64
            || s.offset
                .checked_add(s.len)
                .is_none_or(|v| v > s.logical_tensor_len)
        {
            return Err(Error::Scope);
        }
        let role = MATRIX_ROLES[s.parameter];
        zkml_reduction::adamw_ssa::native_optimizer::shared_context(
            role,
            zkml_reduction::adamw_ssa::private_recipe::LogicalTensorChunk {
                logical_tensor_len: s.logical_tensor_len,
                global_offset: s.offset,
            },
            s.len,
            UpdatedProxyKind::RepoFp8,
            self.run,
            self.profile,
            self.recipe_commitment,
            &self.lr_policy,
        )
        .map_err(|_| Error::Context)
    }
}
#[derive(Clone)]
pub struct TensorJoinStatement {
    pub full: Root,
    pub chunks: Vec<Root>,
    pub logical_variables: usize,
    pub chunk_variables: usize,
    pub context: Vec<u8>,
}
fn bind_root(t: &mut Transcript, r: &Root) {
    t.absorb_bytes(&(r.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(r.commitment.hide)]);
    t.absorb_bytes(&r.commitment.root);
}
fn scaled_mle(r: &Root, point: &[E], scale: E) -> Result<Functional, Error> {
    let mut p = point.to_vec();
    if p.len() > r.variables {
        return Err(Error::Shape);
    }
    p.resize(r.variables, E::zero());
    let mut f = pcs::mle_functional(r, &p).map_err(|_| Error::Root)?;
    for a in &mut f.column {
        *a *= scale;
    }
    Ok(f)
}
/// full(z)=sum_i chi_i(z_high)*chunk_i(z_low), one private aggregate opening.
/// All roots/shape/context bind before z, and every index occurs exactly once.
pub fn tensor_join_parameters(
    st: &TensorJoinStatement,
) -> Result<(Vec<Root>, Vec<Functional>, Transcript), Error> {
    if st.context.is_empty()
        || st.context.len() > pcs::MAX_CONTEXT
        || st.logical_variables > pcs::MAX_VARIABLES
        || st.chunk_variables > 6
        || st.chunk_variables > st.logical_variables
        || st.full.variables < st.logical_variables
    {
        return Err(Error::Shape);
    }
    let expected = 1usize << (st.logical_variables - st.chunk_variables);
    if st.chunks.len() != expected || expected + 1 > pcs::MAX_ROOTS {
        return Err(Error::Shape);
    }
    pcs::geometry(&st.full).map_err(|_| Error::Root)?;
    if st
        .chunks
        .iter()
        .any(|r| r.variables != pcs::MIN_VARIABLES || pcs::geometry(r).is_err())
    {
        return Err(Error::Root);
    }
    let mut t = Transcript::new(b"OP3-NATIVE-ALL-MATRIX-TENSOR-PACKING-v1");
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    for n in [st.logical_variables, st.chunk_variables, st.chunks.len()] {
        t.absorb_bytes(&(n as u64).to_le_bytes());
    }
    bind_root(&mut t, &st.full);
    for r in &st.chunks {
        bind_root(&mut t, r);
    }
    let z: Vec<_> = (0..st.logical_variables)
        .map(|_| challenge_goldilocks2(&mut t))
        .collect();
    let mut roots = vec![st.full.clone()];
    let mut forms = vec![scaled_mle(&st.full, &z, -E::one())?];
    for (i, r) in st.chunks.iter().enumerate() {
        let scale = z[st.chunk_variables..]
            .iter()
            .enumerate()
            .fold(E::one(), |v, (b, x)| {
                v * if (i >> b) & 1 == 1 { *x } else { E::one() - x }
            });
        roots.push(r.clone());
        forms.push(scaled_mle(r, &z[..st.chunk_variables], scale)?);
    }
    Ok((roots, forms, t))
}
pub fn verify_tensor_join(st: &TensorJoinStatement, p: &pcs::Proof) -> Result<(), Error> {
    let (roots, forms, mut t) = tensor_join_parameters(st)?;
    pcs::verify(&roots, &forms, E::zero(), &st.context, p, &mut t).map_err(|_| Error::Packing)
}
pub fn prove_tensor_join(
    st: &TensorJoinStatement,
    full: &crate::adamw_native_private_pcs::FreshCommitment,
    chunks: &[&crate::adamw_native_private_pcs::FreshCommitment],
) -> Result<pcs::Proof, Error> {
    let (roots, forms, mut t) = tensor_join_parameters(st)?;
    let mut states = vec![full];
    states.extend(chunks);
    if states.len() != roots.len()
        || states.iter().zip(&roots).any(|(s, r)| {
            let x = s.public_root();
            x.variables != r.variables
                || x.commitment.root != r.commitment.root
                || x.commitment.hide != r.commitment.hide
        })
    {
        return Err(Error::Root);
    }
    let (claim, p) = crate::adamw_native_private_pcs::prove(&states, &forms, &st.context, &mut t)
        .map_err(|_| Error::Packing)?;
    if !claim.is_zero() {
        return Err(Error::Packing);
    }
    Ok(p)
}
pub const PACKING_ROLES: [(usize, &str); 5] = [
    (13, "initial-execution-proxy"),
    (11, "first-source-gradient"),
    (12, "second-source-gradient"),
    (9, "first-updated-execution-proxy"),
    (10, "second-updated-execution-proxy"),
];
pub fn packing_statements(
    scope: &ApprovedRun,
    first: &Binding,
    second: &Binding,
    chunks: &[ChunkRef<'_>],
    final_weights: &[Root],
) -> Result<Vec<TensorJoinStatement>, Error> {
    first.validate().map_err(|_| Error::Shape)?;
    second.validate().map_err(|_| Error::Shape)?;
    if first.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || second.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || first.dims != second.dims
    {
        return Err(Error::Scope);
    }
    let plan = scope.plan(first.dims)?;
    if chunks.len() != plan.len()
        || final_weights.len() != 8
        || chunks.iter().zip(&plan).any(|(c, s)| c.spec != *s)
    {
        return Err(Error::Scope);
    }
    let arities = logical_arities(first.dims)?;
    let base = scope.context(first.dims)?;
    let mut out = vec![];
    for parameter in 0..8 {
        let members: Vec<_> = chunks
            .iter()
            .filter(|c| c.spec.parameter == parameter)
            .collect();
        for &(role, name) in &PACKING_ROLES {
            let full = match role {
                13 => &first.weights[parameter],
                11 => &first.gradients[parameter],
                12 => &second.gradients[parameter],
                9 => &second.weights[parameter],
                10 => &final_weights[parameter],
                _ => unreachable!(),
            };
            let mut context = base.clone();
            context.extend((parameter as u64).to_le_bytes());
            context.extend((name.len() as u64).to_le_bytes());
            context.extend(name.as_bytes());
            let local = members
                .iter()
                .map(|c| c.optimizer.targets.get(role).cloned().ok_or(Error::Shape))
                .collect::<Result<Vec<_>, _>>()?;
            out.push(TensorJoinStatement {
                full: full.clone(),
                chunks: local,
                logical_variables: arities[parameter],
                chunk_variables: scope.chunk_variables.min(arities[parameter]),
                context,
            });
        }
    }
    Ok(out)
}
/// Verify complete canonical coverage using verifier-reconstructed constraints
/// and wire maps. `expected_initial_raw` fixes the raw checkpoint identity in
/// canonical chunk order; obtaining or approving that checkpoint is the caller's
/// responsibility. Original training consumes proved execution proxies, while
/// raw binary32 state continuity is established inside each optimizer proof.
pub fn verify_two_update_link(
    scope: &ApprovedRun,
    original_pcs: &LigeroPcs,
    first: TrainingRef<'_>,
    second: TrainingRef<'_>,
    expected_initial_raw: &[Root],
    chunks: &[ChunkRef<'_>],
    final_weights: &[Root],
    packing: &[pcs::Proof],
) -> Result<VerifiedFullLink, Error> {
    training::require_execution_carriers(first.binding, second.binding, expected_initial_raw)
        .map_err(|_| Error::Scope)?;
    first.binding.validate().map_err(|_| Error::Shape)?;
    second.binding.validate().map_err(|_| Error::Shape)?;
    let context = scope.context(first.binding.dims)?;
    let plan = scope.plan(first.binding.dims)?;
    if first.binding.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || second.binding.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || first.binding.dims != second.binding.dims
        || first.binding.step != 0
        || second.binding.step != 1
        || first.binding.context != context
        || second.binding.context != context
        || chunks.len() != plan.len()
        || expected_initial_raw.len() != plan.len()
        || final_weights.len() != 8
        || packing.len() != 40
    {
        return Err(Error::Context);
    }
    for ((c, s), expected_raw) in chunks.iter().zip(&plan).zip(expected_initial_raw) {
        let o = &c.optimizer;
        let local = scope.chunk_context(*s)?;
        if c.spec != *s
            || o.chunk.logical_tensor_len != s.logical_tensor_len
            || o.chunk.global_offset != s.offset
            || o.local_len != s.len
            || o.proxy_kind != UpdatedProxyKind::RepoFp8
            || o.packet.statement.context != local
            || o.targets.len() != OPTIMIZER_ROLES.len()
            || !training::same_root(&o.targets[4], expected_raw)
        {
            return Err(Error::Scope);
        }
    }
    let statements =
        packing_statements(scope, first.binding, second.binding, chunks, final_weights)?;
    for st in &statements {
        tensor_join_parameters(st)?;
    }
    // Each public policy is derived from the canonical coverage plan. No
    // caller-authored program or port layout enters this linked verifier.
    let mut policies = Vec::with_capacity(chunks.len());
    for c in chunks {
        let o = &c.optimizer;
        let local = scope.chunk_context(c.spec)?;
        let policy = approved_optimizer_policy(
            MATRIX_ROLES[c.spec.parameter],
            c.spec.len,
            zkml_reduction::adamw_ssa::private_recipe::LogicalTensorChunk {
                logical_tensor_len: c.spec.logical_tensor_len,
                global_offset: c.spec.offset,
            },
            UpdatedProxyKind::RepoFp8,
            scope.run,
            scope.profile,
            scope.recipe_commitment,
            scope.lr_policy,
        )
        .map_err(|_| Error::Optimizer)?;
        let approved = policy
            .preflight_statement(&o.packet.statement)
            .map_err(|_| Error::Optimizer)?;
        canonical_optimizer_preflight(
            &approved,
            &local,
            o.targets,
            &o.packet.statement,
            &o.packet.ports,
        )
        .map_err(|_| Error::Optimizer)?;
        policies.push(policy);
    }
    // Every packet has passed the verifier-owned arithmetic/map preflight
    // before any original-training or optimizer cryptographic verification.
    for r in [&first, &second] {
        training::verify(
            r.binding,
            original_pcs,
            r.commitments,
            r.public,
            r.tokens,
            r.proof,
        )
        .map_err(|_| Error::Training)?;
    }
    for (c, policy) in chunks.iter().zip(&policies) {
        let o = &c.optimizer;
        zkml_reduction::adamw_ssa_handoff::verify_adamw(policy, o.targets, o.packet)
            .map_err(|_| Error::Optimizer)?;
    }
    for (st, p) in statements.iter().zip(packing) {
        verify_tensor_join(st, p)?;
    }
    Ok(VerifiedFullLink {
        final_weights: final_weights.to_vec(),
        final_execution_weights: final_weights.to_vec(),
        final_raw_masters: chunks
            .iter()
            .map(|c| c.optimizer.targets[8].clone())
            .collect(),
        updated_parameters: plan.iter().map(|s| s.len).sum(),
        chunks: plan.len(),
    })
}
