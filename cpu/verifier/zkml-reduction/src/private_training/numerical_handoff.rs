//! Selected-coordinate private CPU training -> raw-FP32 AdamW handoff.
//!
//! Two authenticated provisional forward steps feed two per-operation IEEE
//! backward proofs and one two-update AdamW proof. Only ONE raw master is
//! updated; the other 115 EXECUTION coordinates remain fixed. This is neither
//! an all-parameter optimizer proof nor a claim about their raw master states.
//! Final state is an explicit sparse checkpoint descriptor, not a newly packed
//! full-tensor Merkle root. Native PCS/masking/LogUp/ROM premises remain assumed.
use super::{
    argument, arithmetic, fp32_backward, numeric_step, numerical_gradient, raw_optimizer, step,
    step_circuit as circuit,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::{
    learning_rate_policy::LearningRatePolicy,
    native_optimizer_raw::{self as optimizer, UpdatedProxyKind},
};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_SCOPE_BYTES: usize = 512;
pub const MAX_STATEMENT_BYTES: usize = 2 * numeric_step::MAX_STATEMENT_BYTES
    + 2 * numerical_gradient::MAX_STATEMENT_BYTES
    + raw_optimizer::MAX_STATEMENT_BYTES
    + 1024;
pub const MAX_PROOF_BYTES: usize = 2 * numeric_step::MAX_PROOF_BYTES
    + 2 * numerical_gradient::MAX_PROOF_BYTES
    + raw_optimizer::MAX_PROOF_BYTES
    + argument::MAX_PROOF_BYTES
    + 128;
const MAX_CONTEXT: usize = 128;
#[derive(Clone)]
pub struct Scope {
    pub run: [u8; 32],
    /// SHA256 of the COMPLETE canonical profile and both numerical versions.
    pub profile: [u8; 32],
    /// Hiding commitment to the private AdamW hyperparameters, not graph digest.
    pub recipe_commitment: [u8; 32],
    pub lr_policy: LearningRatePolicy,
    pub selected_role: usize,
    pub coordinate: usize,
    /// Independently approved committed raw checkpoint coordinate. This fixes
    /// checkpoint identity, not externally approved provenance by itself.
    pub expected_initial_raw: Root,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Statement {
    pub scope: Scope,
    pub first_step: numeric_step::Statement,
    pub second_step: numeric_step::Statement,
    pub first_gradient: numerical_gradient::Statement,
    pub second_gradient: numerical_gradient::Statement,
    pub optimizer: raw_optimizer::Statement,
}
#[derive(Clone)]
pub struct Proof {
    pub first_step: numeric_step::Proof,
    pub second_step: numeric_step::Proof,
    pub first_gradient: numerical_gradient::Proof,
    pub second_gradient: numerical_gradient::Proof,
    pub optimizer: raw_optimizer::Proof,
    pub replacement: argument::Proof,
}
pub struct VerifiedLink {
    pub selected_role: usize,
    pub coordinate: usize,
    pub updated_raw_parameters: usize,
    pub frozen_execution_parameters: usize,
    /// Base for the final sparse execution checkpoint: override only the chosen
    /// coordinate with final_execution_coordinate; no packed-root claim.
    pub final_checkpoint_base: Vec<Root>,
    pub final_raw_master: Root,
    pub final_execution_coordinate: Root,
    pub final_first_moment: Root,
    pub final_second_moment: Root,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Scope,
    Profile,
    Context,
    Selection,
    Root,
    Recipe,
    Gradient,
    Optimizer,
    Composition,
    Training,
    Replacement,
    Trace,
}
fn same(a: &Root, b: &Root) -> bool {
    crate::adamw_ssa_gkr::same_root(a, b)
}
fn role_length(role: usize) -> Result<usize, Error> {
    match role {
        0..=7 => Ok(circuit::WEIGHT_LENGTHS[role]),
        8..=10 => Ok(4),
        _ => Err(Error::Selection),
    }
}
fn profile_bytes(profile: &circuit::Profile) -> Result<Vec<u8>, Error> {
    profile.validate().map_err(|_| Error::Profile)?;
    if !profile.mlp.private_h_scales {
        return Err(Error::Profile);
    }
    numeric_step::recipe_for_profile(profile)?;
    // Every omitted shape/rope/private-scale placeholder is fixed by validation.
    // Roots/context are absent so the image identifies numerical policy only.
    Ok(step::statement_to_bytes(&step::Statement {
        profile: profile.clone(),
        context: vec![],
        roots: vec![],
    }))
}
pub fn numerical_profile_id(profile: &circuit::Profile) -> Result<[u8; 32], Error> {
    let image = profile_bytes(profile)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-CPU-SELECTED-IEEE-HANDOFF-NUMERICAL-PROFILE-v1\0");
    h.update((image.len() as u64).to_le_bytes());
    h.update(image);
    h.update(fp32_backward::VERSION);
    h.update(
        numeric_step::recipe_for_profile(profile)?
            .digest()
            .map_err(|_| Error::Recipe)?,
    );
    h.update(optimizer::NATIVE_OPTIMIZER_BOUNDARY_VERSION);
    Ok(h.finalize().into())
}
impl From<numeric_step::Error> for Error {
    fn from(_: numeric_step::Error) -> Self {
        Self::Profile
    }
}
impl Scope {
    pub fn validate(&self) -> Result<(), Error> {
        if self.context.len() > MAX_CONTEXT || self.coordinate >= role_length(self.selected_role)? {
            return Err(Error::Scope);
        }
        if self.expected_initial_raw.variables != pcs::MIN_VARIABLES
            || pcs::geometry(&self.expected_initial_raw).is_err()
        {
            return Err(Error::Root);
        }
        Ok(())
    }
}
pub fn stage_context(scope: &Scope, index: usize) -> Result<Vec<u8>, Error> {
    scope.validate()?;
    if index > 1 {
        return Err(Error::Context);
    }
    let mut h = Sha256::new();
    h.update(b"PRIVATE-NUMERICAL-HANDOFF-FORWARD-STAGE-v1\0");
    h.update(scope_to_bytes(scope));
    h.update([index as u8]);
    Ok(h.finalize().to_vec())
}
pub fn gradient_context(
    scope: &Scope,
    forward: &numeric_step::Statement,
    index: usize,
) -> Result<Vec<u8>, Error> {
    forward.validate().map_err(|_| Error::Training)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-NUMERICAL-HANDOFF-BACKWARD-STAGE-v1\0");
    h.update(stage_context(scope, index)?);
    h.update(numeric_step::statement_to_bytes(forward));
    Ok(h.finalize().to_vec())
}
impl Statement {
    /// All linkage, role, policy and context checks precede cryptographic work.
    pub fn validate(&self) -> Result<(), Error> {
        self.scope.validate()?;
        for forward in [&self.first_step, &self.second_step] {
            forward.validate().map_err(|_| Error::Training)?;
            if forward.base.roots.len() != 24
                || numerical_profile_id(&forward.base.profile)? != self.scope.profile
            {
                return Err(Error::Profile);
            }
        }
        if profile_bytes(&self.first_step.base.profile)?
            != profile_bytes(&self.second_step.base.profile)?
        {
            return Err(Error::Profile);
        }
        let names = circuit::weight_names(&self.first_step.base.profile);
        for (index, (forward, gradient)) in [
            (&self.first_step, &self.first_gradient),
            (&self.second_step, &self.second_gradient),
        ]
        .into_iter()
        .enumerate()
        {
            gradient.validate().map_err(|_| Error::Gradient)?;
            if forward.base.context != stage_context(&self.scope, index)?
                || gradient.context != gradient_context(&self.scope, forward, index)?
            {
                return Err(Error::Context);
            }
            if gradient.selected_role != self.scope.selected_role
                || gradient.coordinate != self.scope.coordinate
                || profile_bytes(&gradient.profile)? != profile_bytes(&forward.base.profile)?
                || gradient.recipe_sha256 != forward.recipe_sha256
                || !same(&gradient.anchor, &forward.anchors)
            {
                return Err(Error::Gradient);
            }
        }
        self.optimizer.validate().map_err(|_| Error::Optimizer)?;
        let approved = &self.optimizer.approved;
        let kind = if self.scope.selected_role < 8 {
            UpdatedProxyKind::RepoFp8
        } else {
            UpdatedProxyKind::GainF20Rne
        };
        if approved.parameter != names[self.scope.selected_role]
            || approved.local_len != 1
            || approved.chunk.logical_tensor_len != role_length(self.scope.selected_role)?
            || approved.chunk.global_offset != self.scope.coordinate
            || approved.proxy_kind != kind
            || approved.run != self.scope.run
            || approved.profile != self.scope.profile
            || approved.recipe_commitment != self.scope.recipe_commitment
            || approved.lr_policy != self.scope.lr_policy
        {
            return Err(Error::Optimizer);
        }
        if !same(
            &self.scope.expected_initial_raw,
            &self.optimizer.roots[optimizer::RAW_W0],
        ) || !same(
            &self.first_gradient.result,
            &self.optimizer.roots[optimizer::RAW_GRADIENT1],
        ) || !same(
            &self.second_gradient.result,
            &self.optimizer.roots[optimizer::RAW_GRADIENT2],
        ) {
            return Err(Error::Root);
        }
        // Reuse the very same allocations for all ten unselected tensors. This
        // freezes 115 logical execution coordinates once the selected tensor's
        // internal sparse replacement is additionally verified below.
        for role in 0..11 {
            if role != self.scope.selected_role
                && !same(
                    &self.first_step.base.roots[1 + role],
                    &self.second_step.base.roots[1 + role],
                )
            {
                return Err(Error::Root);
            }
        }
        let selected = [
            &self.first_step.base.roots[1 + self.scope.selected_role],
            &self.second_step.base.roots[1 + self.scope.selected_role],
            &self.optimizer.roots[optimizer::PROXY_W0],
            &self.optimizer.roots[optimizer::PROXY_W1],
        ];
        for (i, root) in selected.iter().enumerate() {
            if selected[..i]
                .iter()
                .any(|old| old.commitment.root == root.commitment.root)
            {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
/// Fixed four-group arithmetic statement: authenticates BOTH selected scalar
/// values, while every other coordinate in that same tensor is unchanged.
pub fn replacement_circuit(
    st: &Statement,
    before: &[B],
    after: &[B],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    st.validate()?;
    let len = role_length(st.scope.selected_role)?;
    let index = st.scope.coordinate;
    if before.len() != len || after.len() != len {
        return Err(Error::Trace);
    }
    let mut c = arithmetic::Circuit::new();
    let before = before.iter().map(|&x| c.alloc(x)).collect::<Vec<_>>();
    let after = after.iter().map(|&x| c.alloc(x)).collect::<Vec<_>>();
    let local_before = c.alloc(c.witness[before[index]]);
    let local_after = c.alloc(c.witness[after[index]]);
    c.assert_zero(vec![(before[index], B::one()), (local_before, -B::one())]);
    c.assert_zero(vec![(after[index], B::one()), (local_after, -B::one())]);
    for i in 0..len {
        if i != index {
            c.assert_zero(vec![(after[i], B::one()), (before[i], -B::one())]);
        }
    }
    Ok((
        c,
        vec![
            ("selected-before-tensor".into(), before),
            ("selected-after-tensor".into(), after),
            ("optimizer-proxy-w0".into(), vec![local_before]),
            ("optimizer-proxy-w1".into(), vec![local_after]),
        ],
    ))
}
pub fn replacement_targets(st: &Statement) -> Result<Vec<Root>, Error> {
    st.validate()?;
    Ok(vec![
        st.first_step.base.roots[1 + st.scope.selected_role].clone(),
        st.second_step.base.roots[1 + st.scope.selected_role].clone(),
        st.optimizer.roots[optimizer::PROXY_W0].clone(),
        st.optimizer.roots[optimizer::PROXY_W1].clone(),
    ])
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-NUMERICAL-HANDOFF-COMPLETE-STATEMENT-v1\0");
    h.update(statement_to_bytes(st));
    Ok(h.finalize().to_vec())
}
/// Verifier front door: approval is supplied independently of the packet.
/// Parsing a self-contained statement alone does not approve its run, policy,
/// selected checkpoint identity or numerical profile.
pub fn verify_against(
    expected_scope: &Scope,
    st: &Statement,
    p: &Proof,
) -> Result<VerifiedLink, Error> {
    expected_scope.validate()?;
    st.scope.validate()?;
    if scope_to_bytes(expected_scope) != scope_to_bytes(&st.scope) {
        return Err(Error::Scope);
    }
    verify(st, p)
}
/// Relation verifier. Production callers should use verify_against with their
/// independently approved scope rather than approve a prover-supplied scope.
pub fn verify(st: &Statement, p: &Proof) -> Result<VerifiedLink, Error> {
    st.validate()?;
    let mut first = st.first_step.base.roots.clone();
    first.push(st.first_step.anchors.clone());
    let mut second = st.second_step.base.roots.clone();
    second.push(st.second_step.anchors.clone());
    let g1a = [
        st.first_gradient.anchor.clone(),
        st.first_gradient.raw_inputs.clone(),
    ];
    let g1b = [
        st.first_gradient.raw_inputs.clone(),
        st.first_gradient.result.clone(),
    ];
    let g2a = [
        st.second_gradient.anchor.clone(),
        st.second_gradient.raw_inputs.clone(),
    ];
    let g2b = [
        st.second_gradient.raw_inputs.clone(),
        st.second_gradient.result.clone(),
    ];
    let targets = replacement_targets(st)?;
    if p.first_gradient.conversion.len() != numerical_gradient::CONVERSION_PARTS
        || p.second_gradient.conversion.len() != numerical_gradient::CONVERSION_PARTS
    {
        return Err(Error::Gradient);
    }
    // Each fixed partition authenticates the SAME complete source roots. Count
    // every opening before checking any packet; never reset counters at a stage
    // boundary. With two conversion parts the anchor/input budgets are 3/5.
    let mut packets: Vec<(&argument::Proof, &[Root])> = vec![
        (&p.first_step, first.as_slice()),
        (&p.second_step, second.as_slice()),
    ];
    packets.extend(
        p.first_gradient
            .conversion
            .iter()
            .map(|packet| (packet, g1a.as_slice())),
    );
    packets.push((&p.first_gradient.backward, g1b.as_slice()));
    packets.extend(
        p.second_gradient
            .conversion
            .iter()
            .map(|packet| (packet, g2a.as_slice())),
    );
    packets.push((&p.second_gradient.backward, g2b.as_slice()));
    packets.push((&p.optimizer, st.optimizer.roots.as_slice()));
    packets.push((&p.replacement, targets.as_slice()));
    super::argument_root_policy::validate_composition(&packets).map_err(|_| Error::Composition)?;
    numeric_step::verify(&st.first_step, &p.first_step).map_err(|_| Error::Training)?;
    numeric_step::verify(&st.second_step, &p.second_step).map_err(|_| Error::Training)?;
    numerical_gradient::verify(&st.first_gradient, &p.first_gradient)
        .map_err(|_| Error::Gradient)?;
    numerical_gradient::verify(&st.second_gradient, &p.second_gradient)
        .map_err(|_| Error::Gradient)?;
    raw_optimizer::verify(&st.optimizer, &p.optimizer).map_err(|_| Error::Optimizer)?;
    let zeros = vec![B::zero(); role_length(st.scope.selected_role)?];
    let (c, groups) = replacement_circuit(st, &zeros, &zeros)?;
    argument::verify(&c.program, &groups, &targets, &context(st)?, &p.replacement)
        .map_err(|_| Error::Replacement)?;
    Ok(VerifiedLink {
        selected_role: st.scope.selected_role,
        coordinate: st.scope.coordinate,
        updated_raw_parameters: 1,
        frozen_execution_parameters: 115,
        final_checkpoint_base: st.second_step.base.roots[1..12].to_vec(),
        final_raw_master: st.optimizer.roots[optimizer::RAW_W2].clone(),
        final_execution_coordinate: st.optimizer.roots[optimizer::PROXY_W2].clone(),
        final_first_moment: st.optimizer.roots[optimizer::RAW_M2].clone(),
        final_second_moment: st.optimizer.roots[optimizer::RAW_V2].clone(),
    })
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
fn blob<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn scope_to_bytes(s: &Scope) -> Vec<u8> {
    let mut out = b"PNHSCO01".to_vec();
    for x in [&s.run, &s.profile, &s.recipe_commitment] {
        wire::put_arr32(&mut out, x);
    }
    for pair in s.lr_policy.bounds() {
        for word in pair {
            out.extend(word.to_le_bytes());
        }
    }
    wire::put_usize(&mut out, s.selected_role);
    wire::put_usize(&mut out, s.coordinate);
    put_root(&mut out, &s.expected_initial_raw);
    wire::put_bytes(&mut out, &s.context);
    out
}
pub fn scope_from_bytes(data: &[u8]) -> Result<Scope, WireError> {
    if data.len() > MAX_SCOPE_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PNHSCO01" {
        return Err(WireError::BadFraming);
    }
    let run = r.arr32()?;
    let profile = r.arr32()?;
    let recipe_commitment = r.arr32()?;
    let mut bounds = [[0u32; 2]; 2];
    for pair in &mut bounds {
        for word in pair {
            *word = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
        }
    }
    let lr_policy = LearningRatePolicy::new(bounds).map_err(|_| WireError::NonCanonical)?;
    let selected_role = r.usize()?;
    let coordinate = r.usize()?;
    let expected_initial_raw = get_root(&mut r)?;
    let context = blob(&mut r, MAX_CONTEXT)?.to_vec();
    r.finish()?;
    let s = Scope {
        run,
        profile,
        recipe_commitment,
        lr_policy,
        selected_role,
        coordinate,
        expected_initial_raw,
        context,
    };
    s.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(s)
}
pub fn statement_to_bytes(s: &Statement) -> Vec<u8> {
    let mut out = b"PNHSTS01".to_vec();
    wire::put_bytes(&mut out, &scope_to_bytes(&s.scope));
    wire::put_bytes(&mut out, &numeric_step::statement_to_bytes(&s.first_step));
    wire::put_bytes(&mut out, &numeric_step::statement_to_bytes(&s.second_step));
    wire::put_bytes(
        &mut out,
        &numerical_gradient::statement_to_bytes(&s.first_gradient),
    );
    wire::put_bytes(
        &mut out,
        &numerical_gradient::statement_to_bytes(&s.second_gradient),
    );
    wire::put_bytes(&mut out, &raw_optimizer::statement_to_bytes(&s.optimizer));
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PNHSTS01" {
        return Err(WireError::BadFraming);
    }
    let scope = scope_from_bytes(blob(&mut r, MAX_SCOPE_BYTES)?)?;
    let first_step =
        numeric_step::statement_from_bytes(blob(&mut r, numeric_step::MAX_STATEMENT_BYTES)?)?;
    let second_step =
        numeric_step::statement_from_bytes(blob(&mut r, numeric_step::MAX_STATEMENT_BYTES)?)?;
    let first_gradient = numerical_gradient::statement_from_bytes(blob(
        &mut r,
        numerical_gradient::MAX_STATEMENT_BYTES,
    )?)?;
    let second_gradient = numerical_gradient::statement_from_bytes(blob(
        &mut r,
        numerical_gradient::MAX_STATEMENT_BYTES,
    )?)?;
    let optimizer =
        raw_optimizer::statement_from_bytes(blob(&mut r, raw_optimizer::MAX_STATEMENT_BYTES)?)?;
    r.finish()?;
    let st = Statement {
        scope,
        first_step,
        second_step,
        first_gradient,
        second_gradient,
        optimizer,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
/// Convenience tuple codec; large runs should save individual component packets
/// instead of temporarily duplicating many gigabytes in one contiguous buffer.
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = b"PNHPRF01".to_vec();
    wire::put_bytes(&mut out, &numeric_step::proof_to_bytes(&p.first_step));
    wire::put_bytes(&mut out, &numeric_step::proof_to_bytes(&p.second_step));
    wire::put_bytes(
        &mut out,
        &numerical_gradient::proof_to_bytes(&p.first_gradient),
    );
    wire::put_bytes(
        &mut out,
        &numerical_gradient::proof_to_bytes(&p.second_gradient),
    );
    wire::put_bytes(&mut out, &raw_optimizer::proof_to_bytes(&p.optimizer));
    wire::put_bytes(&mut out, &argument::proof_to_bytes(&p.replacement));
    out
}
pub fn proof_from_bytes(data: &[u8]) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PNHPRF01" {
        return Err(WireError::BadFraming);
    }
    let first_step = numeric_step::proof_from_bytes(blob(&mut r, numeric_step::MAX_PROOF_BYTES)?)?;
    let second_step = numeric_step::proof_from_bytes(blob(&mut r, numeric_step::MAX_PROOF_BYTES)?)?;
    let first_gradient =
        numerical_gradient::proof_from_bytes(blob(&mut r, numerical_gradient::MAX_PROOF_BYTES)?)?;
    let second_gradient =
        numerical_gradient::proof_from_bytes(blob(&mut r, numerical_gradient::MAX_PROOF_BYTES)?)?;
    let optimizer = raw_optimizer::proof_from_bytes(blob(&mut r, raw_optimizer::MAX_PROOF_BYTES)?)?;
    let replacement = argument::proof_from_bytes(blob(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(Proof {
        first_step,
        second_step,
        first_gradient,
        second_gradient,
        optimizer,
        replacement,
    })
}

#[cfg(test)]
mod tests {
    //! Host-only statement and canonical-gate tests; no proof is generated here.
    use super::super::{
        attention_circuit as a, head_probability_circuit as hp, loss_circuit as loss,
        mlp_circuit as m, norm_circuit as n, token_binding_circuit::LabelRule,
    };
    use super::*;
    use crate::adamw_ssa::private_recipe::LogicalTensorChunk;
    fn profile() -> circuit::Profile {
        circuit::Profile {
            attention: a::Profile {
                sequence: 4,
                features: 4,
                n1_frac: 10,
                rope_out_frac: 21,
                v_pre_frac: 12,
                requant_frac: 13,
                attn_frac: 20,
                head_domain: true,
                rope: crate::rope::RopeConfig::llama(2, 2, 0),
            },
            mlp: m::Profile {
                sequence: 4,
                width: 4,
                ff: 2,
                private_h_scales: true,
                gate_frac: 20,
                h_frac: 25,
                h_operand_frac: 0,
                h_block: 8,
                h_block_fracs: vec![],
                x2_frac: 10,
                out_frac: 4,
                out_shift: 0,
                x3_frac: 12,
            },
            norms: std::array::from_fn(|i| n::Profile {
                rows: 4,
                trainable_gains: true,
                params: crate::stark::norm::RmsNormParams {
                    n_col: 2,
                    in_frac: [4, 10, 10][i],
                    r_frac: [6, 6, 7][i],
                    eps_magnitude: 1,
                    accuracy_bits: 8,
                },
            }),
            probability: hp::Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: crate::wide_exp::WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 21,
                    out_frac_bits: 30,
                },
            },
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule: LabelRule::ShiftedNextToken,
            },
        }
    }
    fn root(tag: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([tag; 32], true),
        }
    }
    fn statement_for(role: usize, coordinate: usize) -> Statement {
        let profile = profile();
        let scope = Scope {
            run: [1; 32],
            profile: numerical_profile_id(&profile).unwrap(),
            recipe_commitment: [3; 32],
            lr_policy: LearningRatePolicy::new([[0.25f32.to_bits(), 1f32.to_bits()]; 2]).unwrap(),
            selected_role: role,
            coordinate,
            expected_initial_raw: root(120),
            context: b"independent approval test only".to_vec(),
        };
        let recipe_sha256 = numeric_step::recipe_for_profile(&profile)
            .unwrap()
            .digest()
            .unwrap();
        let first_step = numeric_step::Statement {
            base: step::Statement {
                profile: profile.clone(),
                context: stage_context(&scope, 0).unwrap(),
                roots: (1..=24).map(root).collect(),
            },
            anchors: root(99),
            recipe_sha256,
        };
        let mut second_step = numeric_step::Statement {
            base: step::Statement {
                profile: profile.clone(),
                context: stage_context(&scope, 1).unwrap(),
                roots: (25..=48).map(root).collect(),
            },
            anchors: root(100),
            recipe_sha256,
        };
        for i in 0..11 {
            if i != role {
                second_step.base.roots[1 + i] = first_step.base.roots[1 + i].clone();
            }
        }
        let gradient =
            |forward: &numeric_step::Statement, index, raw, result| numerical_gradient::Statement {
                profile: profile.clone(),
                selected_role: role,
                coordinate,
                anchor: forward.anchors.clone(),
                raw_inputs: root(raw),
                result: root(result),
                context: gradient_context(&scope, forward, index).unwrap(),
                recipe_sha256,
            };
        let first_gradient = gradient(&first_step, 0, 101, 102);
        let second_gradient = gradient(&second_step, 1, 103, 104);
        let names = circuit::weight_names(&profile);
        let approved = optimizer::ApprovedOptimizer::new(
            &names[role],
            1,
            LogicalTensorChunk {
                logical_tensor_len: role_length(role).unwrap(),
                global_offset: coordinate,
            },
            if role < 8 {
                UpdatedProxyKind::RepoFp8
            } else {
                UpdatedProxyKind::GainF20Rne
            },
            scope.run,
            scope.profile,
            scope.recipe_commitment,
            scope.lr_policy,
        )
        .unwrap();
        let mut roots: Vec<_> = (105..117).map(root).collect();
        roots[optimizer::RAW_W0] = scope.expected_initial_raw.clone();
        roots[optimizer::RAW_GRADIENT1] = first_gradient.result.clone();
        roots[optimizer::RAW_GRADIENT2] = second_gradient.result.clone();
        Statement {
            scope,
            first_step,
            second_step,
            first_gradient,
            second_gradient,
            optimizer: raw_optimizer::Statement { approved, roots },
        }
    }
    #[test]
    fn independent_scope_and_complete_statement_codecs_are_canonical() {
        let st = statement_for(10, 0);
        st.validate().unwrap();
        let scope = scope_to_bytes(&st.scope);
        assert_eq!(scope_to_bytes(&scope_from_bytes(&scope).unwrap()), scope);
        let packet = statement_to_bytes(&st);
        assert_eq!(
            statement_to_bytes(&statement_from_bytes(&packet).unwrap()),
            packet
        );
        let mut trailing = packet;
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        let mut scope_trailing = scope;
        scope_trailing.push(0);
        assert!(scope_from_bytes(&scope_trailing).is_err());
    }
    #[test]
    fn approval_mutations_change_context_or_fail_link_validation() {
        let st = statement_for(10, 0);
        for mutation in 0..7 {
            let mut changed = st.clone();
            match mutation {
                0 => changed.scope.run[0] ^= 1,
                1 => changed.scope.profile[0] ^= 1,
                2 => changed.scope.recipe_commitment[0] ^= 1,
                3 => {
                    changed.scope.lr_policy =
                        LearningRatePolicy::new([[0.5f32.to_bits(), 1f32.to_bits()]; 2]).unwrap()
                }
                4 => changed.scope.coordinate = 1,
                5 => changed.scope.expected_initial_raw = root(121),
                _ => changed.scope.context.push(1),
            }
            assert_ne!(scope_to_bytes(&st.scope), scope_to_bytes(&changed.scope));
            assert_ne!(
                stage_context(&st.scope, 0).unwrap(),
                stage_context(&changed.scope, 0).unwrap()
            );
            assert!(changed.validate().is_err(), "mutation{mutation}");
        }
    }
    #[test]
    fn roots_profiles_and_step_order_cannot_be_substituted() {
        let st = statement_for(10, 0);
        for mutation in 0..8 {
            let mut changed = st.clone();
            match mutation {
                0 => changed.second_step.base.roots[1] = root(121),
                1 => changed.first_gradient.result = root(121),
                2 => changed.second_gradient.anchor = root(121),
                3 => {
                    changed.optimizer.roots[optimizer::PROXY_W0] =
                        changed.optimizer.roots[optimizer::PROXY_W1].clone()
                }
                4 => std::mem::swap(&mut changed.first_step, &mut changed.second_step),
                5 => {
                    changed.first_step.base.profile.norms[0]
                        .params
                        .accuracy_bits += 1
                }
                6 => changed.first_gradient.context.push(1),
                _ => changed.optimizer.approved.proxy_kind = UpdatedProxyKind::RepoFp8,
            }
            assert!(changed.validate().is_err(), "mutation{mutation}");
        }
        let mut different = profile();
        different.norms[0].params.accuracy_bits += 1;
        assert_ne!(
            numerical_profile_id(&profile()).unwrap(),
            numerical_profile_id(&different).unwrap()
        );
    }
    #[test]
    fn sparse_replacement_authenticates_both_scalars_and_freezes_other_coordinates() {
        for (role, index) in [(0, 7), (10, 0)] {
            let st = statement_for(role, index);
            let before = (0..role_length(role).unwrap())
                .map(|i| B::from(i as u64 + 1))
                .collect::<Vec<_>>();
            let mut after = before.clone();
            after[index] = B::zero();
            let (c, groups) = replacement_circuit(&st, &before, &after).unwrap();
            c.check().unwrap();
            assert_eq!(groups.len(), 4);
            assert_eq!(c.witness[groups[2].1[0]], before[index]);
            assert_eq!(c.witness[groups[3].1[0]], after[index]);
            for group in &groups {
                for &wire in &group.1 {
                    let mut altered = c.witness.clone();
                    altered[wire] += B::one();
                    assert!(c.program.check(&altered).is_err());
                }
            }
            let (dummy, dummy_groups) = replacement_circuit(
                &st,
                &vec![B::zero(); before.len()],
                &vec![B::zero(); before.len()],
            )
            .unwrap();
            assert_eq!(c.program, dummy.program);
            assert_eq!(groups, dummy_groups);
            let other = (index + 1) % after.len();
            after[other] += B::one();
            assert!(replacement_circuit(&st, &before, &after)
                .unwrap()
                .0
                .check()
                .is_err());
        }
    }
}
