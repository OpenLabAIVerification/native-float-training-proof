//! Direct SSA, masked arithmetic kernels, indexed LogUp wiring and native PCS.
use crate::adamw_committed_recipe::PreparedOptimizer;
use crate::adamw_native_private_pcs::{self as native_pcs, FreshCommitment};
use crate::adamw_ssa_gkr::{self as kernel, LiveWitness};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::adamw_native_private_pcs::Root;
use zkml_reduction::adamw_ssa_handoff as shared;
use zkml_reduction::adamw_ssa_layout::{self as layout, Layout};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Kernel,
    Commitment,
    Wire,
    Port,
    Join,
    Byte,
}
pub struct NativeOptimizerProof {
    pub policy: shared::ApprovedAdamw,
    pub packet: shared::Proof,
    pub layout: Layout,
    pub targets: Vec<Root>,
}
pub struct LiveOptimizer {
    pub proof: NativeOptimizerProof,
    pub boundaries: Vec<FreshCommitment>,
    // The arithmetic allocation contains the recipe nonce. Keep it private:
    // FreshCommitment's native-parts export must not become a nonce accessor.
    _witness: LiveWitness,
    _ports: FreshCommitment,
}
fn progress(stage: &str) {
    if std::env::var_os("SSA_ADAMW_PROGRESS").is_some() {
        eprintln!("SSA_ADAMW_STAGE {stage}");
    }
}
/// Prove only a freshly prepared, scope-bound private recipe. Raw circuits and
/// caller-selected contexts are not accepted by the normal producer API.
pub fn prove(
    prepared: PreparedOptimizer,
    boundaries: Vec<FreshCommitment>,
) -> Result<LiveOptimizer, Error> {
    let (c, policy) = prepared.into_parts();
    let context = policy.context().map_err(|_| Error::Context)?;
    if boundaries.len() != 15 || c.groups.len() != 15 {
        return Err(Error::Shape);
    }
    c.compiled.circuit.check().map_err(|_| Error::Shape)?;
    let program = &c.compiled.circuit.program;
    let values = &c.compiled.circuit.witness;
    let approved: Vec<_> = c
        .groups
        .iter()
        .map(|g| (g.role.to_string(), g.wires.clone()))
        .collect();
    let l = layout::plan(values.len(), &approved).map_err(|_| Error::Shape)?;
    let canonical = policy.rebuild().map_err(|_| Error::Shape)?;
    if canonical.program.digest() != program.digest()
        || canonical.layout != l
        || canonical.context != context
    {
        return Err(Error::Shape);
    }
    drop(canonical);
    let port_values = layout::values(&l, values).map_err(|_| Error::Port)?;
    let ports = FreshCommitment::commit(&port_values).map_err(|_| Error::Commitment)?;
    progress("kernel");
    let (st, arithmetic, witness) =
        kernel::prove(program, values, &context).map_err(|_| Error::Kernel)?;
    let targets: Vec<_> = boundaries
        .iter()
        .map(FreshCommitment::public_root)
        .collect();
    let port_root = ports.public_root();
    let wst = shared::wire_statement(program, &st, &port_root, &l).map_err(|_| Error::Wire)?;
    let operands = kernel::operand_values(program, values).map_err(|_| Error::Wire)?;
    progress("arithmetic-wire-logup");
    let wire_reads = crate::adamw_wire_logup::prove(
        &wst,
        values,
        &operands,
        &witness.witness,
        &witness.operands,
    )
    .map_err(|_| Error::Wire)?;
    let pst = shared::port_statement(program, &st, &port_root, &l).map_err(|_| Error::Port)?;
    progress("boundary-wire-logup");
    let port_reads =
        crate::adamw_wire_logup::prove(&pst, values, &port_values, &witness.witness, &ports)
            .map_err(|_| Error::Port)?;
    progress("boundary-pcs-join");
    let mut t = Transcript::new(b"ADAMW-SSA-BOUNDARY-HANDOFF-v1");
    let (z, k) =
        layout::bind_and_challenges(&l, &port_root, &targets, st.shape_sha256, &context, &mut t)
            .map_err(|_| Error::Join)?;
    let (roots, forms) =
        layout::joint_forms(&l, &port_root, &targets, &z, k).map_err(|_| Error::Join)?;
    let mut available = vec![&ports];
    available.extend(boundaries.iter());
    let states: Vec<_> = roots
        .iter()
        .map(|r| {
            available
                .iter()
                .copied()
                .find(|s| zkml_reduction::adamw_ssa_gkr::same_root(r, &s.public_root()))
                .ok_or(Error::Join)
        })
        .collect::<Result<_, _>>()?;
    let (claim, join) =
        native_pcs::prove(&states, &forms, b"ssa-optimizer-boundary-equality", &mut t)
            .map_err(|_| Error::Join)?;
    if claim != E::zero() {
        return Err(Error::Join);
    }
    let bst =
        shared::byte_statement(program, &st, &port_root, &l, &targets).map_err(|_| Error::Byte)?;
    let mut bv: Vec<_> = program.byte_queries.iter().map(|&i| values[i]).collect();
    bv.resize(bst.queries, B::zero());
    progress("byte-logup");
    let bytes =
        crate::adamw_logup_gkr::prove(&bst, &bv, &boundaries[14]).map_err(|_| Error::Byte)?;
    let packet = shared::Proof {
        statement: st,
        arithmetic,
        ports: port_root,
        wire_reads,
        port_reads,
        join,
        bytes,
    };
    progress("complete-component-verification");
    shared::verify_adamw(&policy, &targets, &packet).map_err(|_| Error::Shape)?;
    Ok(LiveOptimizer {
        proof: NativeOptimizerProof {
            policy,
            packet,
            layout: l,
            targets,
        },
        boundaries,
        _witness: witness,
        _ports: ports,
    })
}
