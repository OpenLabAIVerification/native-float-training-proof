//! Standalone metadata proof and retained-opening-budget exercise.
//! Four genuine zero-row native openings precede the metadata argument on
//! the SAME scale commitment. They exercise lifetime accounting, not four
//! training proofs. Full-layer composition and aggregate security stay separate.
use super::{
    argument, argument_root_policy::CompositionInventory, compiled_layer as layer,
    compiled_metadata as metadata,
};
use crate::goldilocks::Goldilocks2 as E;
use crate::{
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    transcript::Transcript,
};
use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};

pub const NEUTRAL_OPENINGS: usize = 4;
const TRANSCRIPT: &[u8] = b"COMPILED-CPU-METADATA-RETAINED-BUDGET-v1";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Index,
    Shape,
    Proof,
    Inventory,
}

pub fn scale_root(st: &layer::Statement) -> Result<Root, Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok(layer::root(st, layer::Role::ComputeScalesBf16)
        .map_err(|_| Error::Statement)?
        .clone())
}
pub fn neutral_context(st: &layer::Statement, index: usize) -> Result<Vec<u8>, Error> {
    if index >= NEUTRAL_OPENINGS {
        return Err(Error::Index);
    }
    let mut h = Sha256::new();
    h.update(TRANSCRIPT);
    h.update(metadata::context(st).map_err(|_| Error::Statement)?);
    h.update((index as u64).to_le_bytes());
    Ok(h.finalize().to_vec())
}
pub fn transcript() -> Transcript {
    Transcript::new(TRANSCRIPT)
}
pub fn neutral_form(st: &layer::Statement) -> Result<Functional, Error> {
    let (rows, columns, _, _) = pcs::geometry(&scale_root(st)?).map_err(|_| Error::Shape)?;
    let mut column = vec![E::zero(); columns];
    column[0] = E::one();
    Ok(Functional {
        row: vec![E::zero(); rows],
        column,
    })
}
pub fn verify_neutral(st: &layer::Statement, index: usize, p: &pcs::Proof) -> Result<(), Error> {
    pcs::verify(
        &[scale_root(st)?],
        &[neutral_form(st)?],
        E::zero(),
        &neutral_context(st, index)?,
        p,
        &mut transcript(),
    )
    .map_err(|_| Error::Proof)
}
pub fn inventory(st: &layer::Statement) -> Result<CompositionInventory, Error> {
    let roots = metadata::expected_roots(st).map_err(|_| Error::Statement)?;
    CompositionInventory::new(&[roots.to_vec()], &[(scale_root(st)?, NEUTRAL_OPENINGS)])
        .map_err(|_| Error::Inventory)
}
pub fn record_metadata(
    st: &layer::Statement,
    p: &argument::Proof,
    census: &mut CompositionInventory,
) -> Result<(), Error> {
    let roots = metadata::expected_roots(st).map_err(|_| Error::Statement)?;
    census
        .record_packet(p, &roots)
        .map_err(|_| Error::Inventory)
}
