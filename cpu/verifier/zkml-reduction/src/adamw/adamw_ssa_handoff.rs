//! Complete direct-SSA AdamW component verification. No R1CS fallback.
//! Expected program, source maps and boundary roots belong to the enclosing
//! verifier; this component alone does not establish training provenance.
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::Program;
use crate::adamw_ssa::{
    AdamwInput,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer::{
        NATIVE_OPTIMIZER_BOUNDARY_ROLES, UpdatedProxyKind, compile_native_optimizer, shared_context,
    },
    private_recipe::{LogicalTensorChunk, Recipe},
};
use crate::adamw_ssa_gkr::{self as kernels, Statement};
use crate::adamw_ssa_layout::{self as layout, Layout};
use crate::adamw_wire_logup as wiring;
use crate::goldilocks::Goldilocks2 as E;
use crate::transcript::Transcript;
use ark_ff::Zero;
use sha2::{Digest, Sha256};
#[derive(Clone)]
pub struct Proof {
    pub statement: Statement,
    pub arithmetic: kernels::Proof,
    pub ports: Root,
    pub wire_reads: wiring::Proof,
    pub port_reads: wiring::Proof,
    pub join: pcs::Proof,
    pub bytes: crate::adamw_logup_gkr::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Context,
    Shape,
    Program,
    Kernel,
    Wiring,
    Ports,
    Join,
    Bytes,
}
/// Public policy approved by the enclosing verifier, never adopted solely
/// because a prover supplied it. Equations and wire maps are deliberately absent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedAdamw {
    pub parameter: String,
    pub local_len: usize,
    pub chunk: LogicalTensorChunk,
    pub proxy_kind: UpdatedProxyKind,
    pub run: [u8; 32],
    pub profile: [u8; 32],
    pub recipe_commitment: [u8; 32],
    /// Independently approved public bounds; the actual two rates stay private.
    pub lr_policy: LearningRatePolicy,
}
/// Verifier-generated arithmetic and boundary map. Dummy private witness values
/// used during reconstruction are discarded, never supplied as proof evidence.
pub struct CanonicalTemplate {
    pub program: Program,
    pub layout: Layout,
    pub context: Vec<u8>,
}
impl ApprovedAdamw {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        parameter: &str,
        local_len: usize,
        chunk: LogicalTensorChunk,
        proxy_kind: UpdatedProxyKind,
        run: [u8; 32],
        profile: [u8; 32],
        recipe_commitment: [u8; 32],
        lr_policy: LearningRatePolicy,
    ) -> Result<Self, Error> {
        let policy = Self {
            parameter: parameter.into(),
            local_len,
            chunk,
            proxy_kind,
            run,
            profile,
            recipe_commitment,
            lr_policy,
        };
        policy.context()?;
        Ok(policy)
    }
    pub fn context(&self) -> Result<Vec<u8>, Error> {
        // This bounded proof implementation supports one coordinate per packet.
        // Enlarging the public policy must not silently exceed the kernel cap.
        if self.local_len != 1 {
            return Err(Error::Shape);
        }
        shared_context(
            &self.parameter,
            self.chunk,
            self.local_len,
            self.proxy_kind,
            self.run,
            self.profile,
            self.recipe_commitment,
            &self.lr_policy,
        )
        .map_err(|_| Error::Context)
    }
    pub fn rebuild(&self) -> Result<CanonicalTemplate, Error> {
        let context = self.context()?;
        let input = AdamwInput {
            weights: vec![0x3f800000; self.local_len],
            gradients: [vec![0; self.local_len], vec![0; self.local_len]],
        };
        let recipe = Recipe {
            beta1: 0x3f000000,
            beta2: 0x3f000000,
            epsilon: 0x3a800000,
            weight_decay: 0,
            learning_rates: [0x3a800000; 2],
        };
        // Zero here is a topology-only placeholder, not the nonce of any proof.
        // Do not check this dummy witness against the approved recipe digest.
        let c = compile_native_optimizer(
            &input,
            &[vec![0; self.local_len], vec![0; self.local_len]],
            &recipe,
            [0; 32],
            self.run,
            self.profile,
            self.recipe_commitment,
            self.chunk,
            self.proxy_kind,
            &self.lr_policy,
        )
        .map_err(|_| Error::Program)?;
        if c.groups.len() != NATIVE_OPTIMIZER_BOUNDARY_ROLES.len()
            || c.groups
                .iter()
                .zip(NATIVE_OPTIMIZER_BOUNDARY_ROLES)
                .any(|(g, r)| g.role != r)
        {
            return Err(Error::Shape);
        }
        let groups: Vec<_> = c
            .groups
            .iter()
            .map(|g| (g.role.to_string(), g.wires.clone()))
            .collect();
        let program = c.compiled.circuit.program;
        let layout = layout::plan(program.wires, &groups).map_err(|_| Error::Shape)?;
        kernels::trace_variables(&program).map_err(|_| Error::Shape)?;
        Ok(CanonicalTemplate {
            program,
            layout,
            context,
        })
    }
    /// Cheap canonical relation/geometry rejection before cryptographic work.
    pub fn preflight_statement(&self, st: &Statement) -> Result<CanonicalTemplate, Error> {
        let expected = self.rebuild()?;
        if st.context != expected.context {
            return Err(Error::Context);
        }
        kernels::validate(&expected.program, st).map_err(|_| Error::Program)?;
        Ok(expected)
    }
}
/// Approved AdamW entry point. Callers provide public policy and committed
/// boundary claims, never equations or source-wire maps.
pub fn verify_adamw(policy: &ApprovedAdamw, targets: &[Root], p: &Proof) -> Result<(), Error> {
    let expected = policy.preflight_statement(&p.statement)?;
    verify_expected_program(
        &expected.program,
        &expected.layout,
        targets,
        &expected.context,
        p,
    )
}
fn context(label: &[u8], st: &Statement, ports: &Root, layout: &Layout) -> Result<Vec<u8>, Error> {
    let mut h = Sha256::new();
    h.update(b"ADAMW-SSA-COMPONENT-COMPOSITION-v1\0");
    h.update(label);
    h.update((st.context.len() as u64).to_le_bytes());
    h.update(&st.context);
    h.update(st.shape_sha256);
    for r in [&st.witness, &st.operands, ports] {
        h.update((r.variables as u64).to_le_bytes());
        h.update([u8::from(r.commitment.hide)]);
        h.update(r.commitment.root);
    }
    h.update(layout::layout_digest(layout).map_err(|_| Error::Shape)?);
    Ok(h.finalize().to_vec())
}
pub fn wire_statement(
    program: &Program,
    st: &Statement,
    ports: &Root,
    l: &Layout,
) -> Result<wiring::Statement, Error> {
    Ok(wiring::Statement {
        wires: program.wires,
        reads: kernels::canonical_reads(program).map_err(|_| Error::Shape)?,
        witness: st.witness.clone(),
        operands: st.operands.clone(),
        context: context(b"arithmetic-operands", st, ports, l)?,
    })
}
pub fn port_statement(
    program: &Program,
    st: &Statement,
    ports: &Root,
    l: &Layout,
) -> Result<wiring::Statement, Error> {
    Ok(wiring::Statement {
        wires: program.wires,
        reads: layout::reads(l).map_err(|_| Error::Shape)?,
        witness: st.witness.clone(),
        operands: ports.clone(),
        context: context(b"boundary-ports", st, ports, l)?,
    })
}
pub fn byte_statement(
    program: &Program,
    st: &Statement,
    ports: &Root,
    l: &Layout,
    targets: &[Root],
) -> Result<crate::adamw_logup_gkr::Statement, Error> {
    if targets.len() != 15
        || l.slots.len() != 15
        || l.slots[14].role != "range-bytes"
        || l.slots[14].source_indices != program.byte_queries
    {
        return Err(Error::Shape);
    }
    Ok(crate::adamw_logup_gkr::Statement {
        queries: l.slots[14].local_len.next_power_of_two(),
        query_root: targets[14].clone(),
        context: context(b"byte-membership", st, ports, l)?,
    })
}
pub fn verify_join(l: &Layout, targets: &[Root], p: &Proof) -> Result<(), Error> {
    let mut t = Transcript::new(b"ADAMW-SSA-BOUNDARY-HANDOFF-v1");
    let (z, k) = layout::bind_and_challenges(
        l,
        &p.ports,
        targets,
        p.statement.shape_sha256,
        &p.statement.context,
        &mut t,
    )
    .map_err(|_| Error::Shape)?;
    let (roots, forms) =
        layout::joint_forms(l, &p.ports, targets, &z, k).map_err(|_| Error::Shape)?;
    pcs::verify(
        &roots,
        &forms,
        E::zero(),
        b"ssa-optimizer-boundary-equality",
        &p.join,
        &mut t,
    )
    .map_err(|_| Error::Join)
}
pub(crate) fn verify_expected_program(
    program: &Program,
    l: &Layout,
    targets: &[Root],
    expected_context: &[u8],
    p: &Proof,
) -> Result<(), Error> {
    if p.statement.context != expected_context
        || !expected_context.starts_with(b"NATIVE-ADAMW-SSA-GKR-HANDOFF-v2")
    {
        return Err(Error::Context);
    }
    if !program.shape_ok() || program.wires != l.original_wires {
        return Err(Error::Program);
    }
    let approved: Vec<_> = l
        .slots
        .iter()
        .map(|s| (s.role.clone(), s.source_indices.clone()))
        .collect();
    if layout::plan(program.wires, &approved).map_err(|_| Error::Shape)? != *l {
        return Err(Error::Shape);
    }
    if kernels::same_root(&p.ports, &p.statement.witness)
        || kernels::same_root(&p.ports, &p.statement.operands)
    {
        return Err(Error::Ports);
    }
    crate::adamw::adamw_ssa_root_policy::validate(p, targets).map_err(|_| Error::Ports)?;
    kernels::verify(program, &p.statement, &p.arithmetic).map_err(|_| Error::Kernel)?;
    wiring::verify(
        &wire_statement(program, &p.statement, &p.ports, l)?,
        &p.wire_reads,
    )
    .map_err(|_| Error::Wiring)?;
    wiring::verify(
        &port_statement(program, &p.statement, &p.ports, l)?,
        &p.port_reads,
    )
    .map_err(|_| Error::Ports)?;
    verify_join(l, targets, p)?;
    crate::adamw_logup_gkr::verify(
        &byte_statement(program, &p.statement, &p.ports, l, targets)?,
        &p.bytes,
    )
    .map_err(|_| Error::Bytes)
}
