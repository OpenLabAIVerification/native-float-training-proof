//! Approved six-packet prefix of the frozen compiled CPU linear layer.
//!
//! These are domain/initial-state, all512 master conversions and input
//! quantization, forward GEMM, scalar loss and custom backward proofs. They do
//! NOT establish AdamW results. Every packet uses its verifier-owned program/context.
//! The streaming inventory reserves all known future endpoint uses up front;
//! that reservation is opening-budget accounting, not proof of future stages
//! or a new aggregate soundness/zero-knowledge theorem.
use super::{
    argument, argument_root_policy::CompositionInventory, compiled_backward, compiled_forward,
    compiled_initial, compiled_input, compiled_layer as layer, compiled_loss,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use layer::{Role, Stage, Statement};

pub const STAGES: [Stage; 6] = [
    Stage::FreshDomainAndComputeState,
    Stage::MasterConversion,
    Stage::InputAndSeedQuantization,
    Stage::ForwardDot,
    Stage::SyntheticLoss,
    Stage::CustomBackward,
];
pub const MAX_PROOF_BYTES: usize = 2 << 30;
pub const FILES: [&str; 6] = [
    "initial.proof",
    "masters.proof",
    "inputs.proof",
    "forward.proof",
    "loss.proof",
    "backward.proof",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Stage,
    Roles,
    Inventory,
    Proof,
    Size,
}

/// Canonical ordered external roles; no prover-supplied maps are accepted.
pub fn roles(stage: Stage) -> Result<Vec<Role>, Error> {
    if !STAGES.contains(&stage) {
        return Err(Error::Stage);
    }
    let contract = layer::stage_contract(stage);
    let mut roles = Vec::new();
    for port in contract.inputs.iter().chain(&contract.outputs) {
        let spec = layer::role_spec(port.view.role);
        if port.view.offset != 0 || port.view.words != spec.words || roles.contains(&port.view.role)
        {
            return Err(Error::Roles);
        }
        roles.push(port.view.role);
    }
    Ok(roles)
}
pub fn roots(st: &Statement, stage: Stage) -> Result<Vec<Root>, Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    roles(stage)?
        .into_iter()
        .map(|role| layer::root(st, role).cloned().map_err(|_| Error::Statement))
        .collect()
}

/// Boundary counts for the entire DECLARED eight-stage plan, including the
/// two stages whose arithmetic proofs are not implemented. Each role appears
/// once in a stage's canonical target list, including intentional later reuse.
pub fn planned_openings() -> Result<[usize; layer::ROLE_COUNT], Error> {
    let mut counts = [0usize; layer::ROLE_COUNT];
    for stage in layer::STAGES {
        let contract = layer::stage_contract(stage);
        let mut seen = Vec::new();
        for port in contract.inputs.iter().chain(&contract.outputs) {
            if seen.contains(&port.view.role) {
                return Err(Error::Roles);
            }
            seen.push(port.view.role);
            counts[port.view.role as usize] += 1;
        }
    }
    if counts
        .iter()
        .any(|&n| n == 0 || n > pcs::MAX_NATIVE_OPENINGS)
    {
        return Err(Error::Inventory);
    }
    Ok(counts)
}

pub fn inventory(st: &Statement) -> Result<CompositionInventory, Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    let expected = STAGES
        .into_iter()
        .map(|stage| roots(st, stage))
        .collect::<Result<Vec<_>, _>>()?;
    let mut current = [0usize; layer::ROLE_COUNT];
    for stage in STAGES {
        for role in roles(stage)? {
            current[role as usize] += 1;
        }
    }
    let planned = planned_openings()?;
    let extra = layer::ROLES
        .into_iter()
        .filter_map(|role| {
            let count = planned[role as usize] - current[role as usize];
            (count > 0).then(|| (st.boundaries[role as usize].root.clone(), count))
        })
        .collect::<Vec<_>>();
    CompositionInventory::new(&expected, &extra).map_err(|_| Error::Inventory)
}

/// Arithmetic and commitment verification only; a caller composing packets
/// must additionally record every packet in the one predeclared inventory and
/// require inventory.finish(). A single packet is never a complete prefix.
pub fn verify_packet(st: &Statement, stage: Stage, proof: &argument::Proof) -> Result<(), Error> {
    if !STAGES.contains(&stage) {
        return Err(Error::Stage);
    }
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    match stage {
        Stage::FreshDomainAndComputeState => {
            compiled_initial::verify(st, proof).map_err(|_| Error::Proof)
        }
        Stage::MasterConversion => {
            layer::verify_full_master_conversion(st, proof).map_err(|_| Error::Proof)
        }
        Stage::InputAndSeedQuantization => {
            compiled_input::verify(st, proof).map_err(|_| Error::Proof)
        }
        Stage::ForwardDot => compiled_forward::verify(st, proof).map_err(|_| Error::Proof),
        Stage::SyntheticLoss => compiled_loss::verify(st, proof).map_err(|_| Error::Proof),
        Stage::CustomBackward => compiled_backward::verify(st, proof).map_err(|_| Error::Proof),
        _ => Err(Error::Stage),
    }
}

/// The generic argument codec is intentionally not a self-authorizing packet
/// type. The expected stage/order comes from STAGES/FILES, while approved
/// programs and stage contexts supply cryptographic binding.
pub fn proof_to_bytes(proof: &argument::Proof) -> Result<Vec<u8>, Error> {
    let encoded = argument::proof_to_bytes(proof);
    if encoded.len() > MAX_PROOF_BYTES {
        return Err(Error::Size);
    }
    Ok(encoded)
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<argument::Proof, Error> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(Error::Size);
    }
    argument::proof_from_bytes(bytes).map_err(|_| Error::Proof)
}
/// Check expected stage and statement before decoding untrusted proof bytes.
/// Streaming composition callers should retain the decoded packet long enough
/// to record its internal roots in their single CompositionInventory as well.
pub fn verify_packet_bytes(st: &Statement, stage: Stage, bytes: &[u8]) -> Result<(), Error> {
    roots(st, stage)?;
    verify_packet(st, stage, &proof_from_bytes(bytes)?)
}
