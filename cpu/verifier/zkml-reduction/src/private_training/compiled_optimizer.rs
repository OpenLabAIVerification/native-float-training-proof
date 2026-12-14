//! Canonical multi-packet layout for the frozen CPU clipping/AdamW stage.
//!
//! This module owns layouts, expected roots, contexts and cumulative opening
//! accounting. Numerical norm/batch verification belongs to the approved
//! arithmetic modules. An inventory is not a verifier: acceptance additionally
//! requires every arithmetic packet and every canonical snapshot/page join.
//! No numerical descriptor or eight-stage layer profile is changed here.
use super::{
    argument_root_policy::CompositionInventory, compiled_layer as layer, compiled_prefix as prefix,
    global_word_join as join,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use zkml_verifier::wire::{self, Reader, WireError};

pub const BATCH_WIDTH: usize = 16;
pub const PAGE_WIDTH: usize = 64;
pub const PAGE_COUNT: usize = layer::N * layer::K / PAGE_WIDTH;
pub const BATCH_COUNT: usize = layer::N * layer::K / BATCH_WIDTH;
pub const VECTOR_ROLES: [layer::Role; 9] = [
    layer::Role::MasterFp32,
    layer::Role::WeightGradientFp32,
    layer::Role::InitialAdamM,
    layer::Role::InitialAdamV,
    layer::Role::ClippedGradientFp32,
    layer::Role::NextAdamM,
    layer::Role::NextAdamV,
    layer::Role::ReturnedUpdateFp32,
    layer::Role::NextMasterFp32,
];
pub const SCALAR_ROLES: [layer::Role; 3] = [
    layer::Role::GradientNormFp32,
    layer::Role::InitialAdamCount,
    layer::Role::NextAdamCount,
];
pub const SNAPSHOT_WORDS: usize = VECTOR_ROLES.len() * layer::N * layer::K + SCALAR_ROLES.len();
pub const PAGE_WORDS: usize = VECTOR_ROLES.len() * PAGE_WIDTH + SCALAR_ROLES.len();
pub const BATCH_WORDS: usize = VECTOR_ROLES.len() * BATCH_WIDTH + SCALAR_ROLES.len();
const MAGIC: &[u8; 8] = b"CPUOPT01";
const ROOT_BYTES: usize = 8 + 1 + 32;
pub const MAX_STATEMENT_BYTES: usize =
    40 + layer::MAX_STATEMENT_BYTES + ROOT_BYTES * (1 + PAGE_COUNT + BATCH_COUNT);
const MAX_TAG_BYTES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Shape,
    Root,
    Plan,
    Index,
    Context,
    Inventory,
    Values,
    Proof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSpec {
    pub index: usize,
    pub page: usize,
    pub first_coordinate: usize,
    pub count: usize,
}

#[derive(Clone)]
pub struct Statement {
    pub layer: layer::Statement,
    pub snapshot: Root,
    pub pages: Vec<Root>,
    pub batches: Vec<Root>,
}

fn layout_width(width: usize) -> Result<(), Error> {
    if ![1, 2, 4, 8, 16].contains(&width)
        || PAGE_WIDTH % width != 0
        || PAGE_COUNT != 8
        || SNAPSHOT_WORDS != 4611
        || PAGE_WORDS != 579
    {
        return Err(Error::Shape);
    }
    Ok(())
}

pub fn batches() -> Vec<BatchSpec> {
    (0..BATCH_COUNT)
        .map(|index| BatchSpec {
            index,
            page: index * BATCH_WIDTH / PAGE_WIDTH,
            first_coordinate: index * BATCH_WIDTH,
            count: BATCH_WIDTH,
        })
        .collect()
}

pub fn batch_spec(index: usize) -> Result<BatchSpec, Error> {
    layout_width(BATCH_WIDTH)?;
    if index >= BATCH_COUNT {
        return Err(Error::Index);
    }
    Ok(BatchSpec {
        index,
        page: index * BATCH_WIDTH / PAGE_WIDTH,
        first_coordinate: index * BATCH_WIDTH,
        count: BATCH_WIDTH,
    })
}

impl Statement {
    pub fn new(
        layer: layer::Statement,
        snapshot: Root,
        pages: Vec<Root>,
        batches: Vec<Root>,
    ) -> Result<Self, Error> {
        let st = Self {
            layer,
            snapshot,
            pages,
            batches,
        };
        validate_statement(&st)?;
        Ok(st)
    }
}

pub fn validate_statement(st: &Statement) -> Result<(), Error> {
    layout_width(BATCH_WIDTH)?;
    layer::validate_statement(&st.layer).map_err(|_| Error::Statement)?;
    if st.pages.len() != PAGE_COUNT || st.batches.len() != BATCH_COUNT {
        return Err(Error::Shape);
    }
    let mut seen = HashSet::new();
    for root in st
        .layer
        .boundaries
        .iter()
        .map(|boundary| &boundary.root)
        .chain(std::iter::once(&st.snapshot))
        .chain(&st.pages)
        .chain(&st.batches)
    {
        if root.variables != pcs::MIN_VARIABLES
            || pcs::geometry(root).is_err()
            || !seen.insert(root.commitment.root)
        {
            return Err(Error::Root);
        }
    }
    Ok(())
}

pub fn snapshot_plan() -> Result<join::Plan, Error> {
    layout_width(BATCH_WIDTH)?;
    let vector_words = layer::N * layer::K;
    let mut leaves = Vec::with_capacity(12 + PAGE_COUNT);
    for (block, role) in VECTOR_ROLES.into_iter().enumerate() {
        leaves.push(join::Leaf {
            role: layer::role_spec(role).name.to_owned(),
            local_len: vector_words,
            cells: (0..vector_words)
                .map(|local| join::Cell {
                    local,
                    table: block * vector_words + local,
                })
                .collect(),
        });
    }
    for (scalar, role) in SCALAR_ROLES.into_iter().enumerate() {
        leaves.push(join::Leaf {
            role: layer::role_spec(role).name.to_owned(),
            local_len: 1,
            cells: vec![join::Cell {
                local: 0,
                table: VECTOR_ROLES.len() * vector_words + scalar,
            }],
        });
    }
    for page in 0..PAGE_COUNT {
        let mut cells = Vec::with_capacity(PAGE_WORDS);
        for block in 0..VECTOR_ROLES.len() {
            cells.extend((0..PAGE_WIDTH).map(|coordinate| join::Cell {
                local: block * PAGE_WIDTH + coordinate,
                table: block * vector_words + page * PAGE_WIDTH + coordinate,
            }));
        }
        cells.extend((0..SCALAR_ROLES.len()).map(|scalar| join::Cell {
            local: VECTOR_ROLES.len() * PAGE_WIDTH + scalar,
            table: VECTOR_ROLES.len() * vector_words + scalar,
        }));
        leaves.push(join::Leaf {
            role: format!("compiled-optimizer-page-{page:02}"),
            local_len: PAGE_WORDS,
            cells,
        });
    }
    let plan = join::Plan {
        table_len: SNAPSHOT_WORDS,
        zero: None,
        leaves,
    };
    plan.validate().map_err(|_| Error::Plan)?;
    if join::batch_count(&plan).map_err(|_| Error::Plan)? != 1 {
        return Err(Error::Plan);
    }
    Ok(plan)
}

fn page_plan_width(page: usize, width: usize) -> Result<join::Plan, Error> {
    layout_width(width)?;
    if page >= PAGE_COUNT {
        return Err(Error::Index);
    }
    let per_page = PAGE_WIDTH / width;
    let leaves = (0..per_page)
        .map(|local_batch| {
            let mut cells = Vec::with_capacity(VECTOR_ROLES.len() * width + SCALAR_ROLES.len());
            for block in 0..VECTOR_ROLES.len() {
                cells.extend((0..width).map(|coordinate| join::Cell {
                    local: block * width + coordinate,
                    table: block * PAGE_WIDTH + local_batch * width + coordinate,
                }));
            }
            cells.extend((0..SCALAR_ROLES.len()).map(|scalar| join::Cell {
                local: VECTOR_ROLES.len() * width + scalar,
                table: VECTOR_ROLES.len() * PAGE_WIDTH + scalar,
            }));
            join::Leaf {
                role: format!(
                    "compiled-optimizer-batch-{:03}",
                    page * per_page + local_batch
                ),
                local_len: VECTOR_ROLES.len() * width + SCALAR_ROLES.len(),
                cells,
            }
        })
        .collect();
    let plan = join::Plan {
        table_len: PAGE_WORDS,
        zero: None,
        leaves,
    };
    plan.validate().map_err(|_| Error::Plan)?;
    Ok(plan)
}

pub fn page_plan(page: usize) -> Result<join::Plan, Error> {
    page_plan_width(page, BATCH_WIDTH)
}

/// A digest supplied by a prover never authorizes a different coordinate map.
pub fn validate_snapshot_plan(plan: &join::Plan) -> Result<(), Error> {
    if plan != &snapshot_plan()? {
        return Err(Error::Plan);
    }
    Ok(())
}
pub fn validate_page_plan(page: usize, plan: &join::Plan) -> Result<(), Error> {
    if plan != &page_plan(page)? {
        return Err(Error::Plan);
    }
    Ok(())
}

/// The tag is verifier-owned. All auxiliary roots and canonical plans bind
/// before challenges; no auxiliary commitment may be introduced later.
pub fn context(st: &Statement, tag: &[u8]) -> Result<Vec<u8>, Error> {
    validate_statement(st)?;
    if tag.is_empty() || tag.len() > MAX_TAG_BYTES {
        return Err(Error::Context);
    }
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-CLIP-ADAMW-MULTIPACKET-v1\0");
    hash.update((tag.len() as u64).to_le_bytes());
    hash.update(tag);
    hash.update(statement_to_bytes(st));
    for value in [
        BATCH_WIDTH,
        PAGE_WIDTH,
        PAGE_COUNT,
        SNAPSHOT_WORDS,
        PAGE_WORDS,
    ] {
        hash.update((value as u64).to_le_bytes());
    }
    hash.update(join::plan_digest(&snapshot_plan()?).map_err(|_| Error::Plan)?);
    for page in 0..PAGE_COUNT {
        hash.update(join::plan_digest(&page_plan(page)?).map_err(|_| Error::Plan)?);
    }
    Ok(hash.finalize().to_vec())
}

pub fn batch_context(st: &Statement, index: usize) -> Result<Vec<u8>, Error> {
    let spec = batch_spec(index)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-CLIP-ADAMW-BATCH-v1\0");
    hash.update(context(st, b"arithmetic-batch")?);
    for value in [spec.index, spec.page, spec.first_coordinate, spec.count] {
        hash.update((value as u64).to_le_bytes());
    }
    Ok(hash.finalize().to_vec())
}

/// The norm arithmetic is identical to the standalone component, but its
/// composition namespace additionally fixes every optimizer snapshot/page/batch
/// root before Fiat-Shamir challenges are derived.
pub fn norm_context(st: &Statement) -> Result<Vec<u8>, Error> {
    let standalone = super::compiled_norm::context(&st.layer).map_err(|_| Error::Statement)?;
    let envelope = context(st, b"norm")?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-OPTIMIZER-COMPOSED-NORM-CONTEXT-v1\0");
    hash.update(standalone);
    hash.update(envelope);
    Ok(hash.finalize().to_vec())
}

pub fn approved_batch(
    index: usize,
) -> Result<(crate::adamw_ssa::Program, Vec<(String, Vec<usize>)>), Error> {
    let spec = batch_spec(index)?;
    crate::adamw_ssa::compiled_optimizer::approved(
        crate::adamw_ssa::compiled_optimizer::BatchSpec {
            first_coordinate: spec.first_coordinate,
            count: spec.count,
        },
    )
    .map_err(|_| Error::Proof)
}

/// One approved component only. Complete acceptance also requires every other
/// packet, all canonical joins, and the shared lifetime inventory.
pub fn verify_norm(st: &Statement, proof: &super::argument::Proof) -> Result<(), Error> {
    let (program, groups) = super::compiled_norm::approved().map_err(|_| Error::Proof)?;
    super::argument::verify(
        &program,
        &groups,
        &norm_roots(st)?,
        &norm_context(st)?,
        proof,
    )
    .map_err(|_| Error::Proof)
}

pub fn verify_batch(
    st: &Statement,
    index: usize,
    proof: &super::argument::Proof,
) -> Result<(), Error> {
    let (program, groups) = approved_batch(index)?;
    super::argument::verify(
        &program,
        &groups,
        &[batch_root(st, index)?.clone()],
        &batch_context(st, index)?,
        proof,
    )
    .map_err(|_| Error::Proof)
}

pub fn norm_roots(st: &Statement) -> Result<[Root; 2], Error> {
    validate_statement(st)?;
    Ok([
        st.layer.boundaries[layer::Role::WeightGradientFp32 as usize]
            .root
            .clone(),
        st.layer.boundaries[layer::Role::GradientNormFp32 as usize]
            .root
            .clone(),
    ])
}
pub fn batch_root(st: &Statement, index: usize) -> Result<&Root, Error> {
    validate_statement(st)?;
    batch_spec(index)?;
    st.batches.get(index).ok_or(Error::Index)
}

pub fn snapshot_statement(st: &Statement) -> Result<join::Statement, Error> {
    validate_statement(st)?;
    let mut leaves = VECTOR_ROLES
        .into_iter()
        .chain(SCALAR_ROLES)
        .map(|role| st.layer.boundaries[role as usize].root.clone())
        .collect::<Vec<_>>();
    leaves.extend(st.pages.iter().cloned());
    join::Statement::new(
        &snapshot_plan()?,
        st.snapshot.clone(),
        leaves,
        context(st, b"snapshot-join")?,
    )
    .map_err(|_| Error::Plan)
}
pub fn page_statement(st: &Statement, page: usize) -> Result<join::Statement, Error> {
    validate_statement(st)?;
    let plan = page_plan(page)?;
    let per_page = PAGE_WIDTH / BATCH_WIDTH;
    let leaves = st.batches[page * per_page..(page + 1) * per_page].to_vec();
    let tag = format!("page-join-{page:02}");
    join::Statement::new(
        &plan,
        st.pages[page].clone(),
        leaves,
        context(st, tag.as_bytes())?,
    )
    .map_err(|_| Error::Plan)
}
pub fn verify_snapshot_join(st: &Statement, proof: &join::Proof) -> Result<(), Error> {
    join::verify(&snapshot_plan()?, &snapshot_statement(st)?, proof).map_err(|_| Error::Proof)
}
pub fn verify_page_join(st: &Statement, page: usize, proof: &join::Proof) -> Result<(), Error> {
    join::verify(&page_plan(page)?, &page_statement(st, page)?, proof).map_err(|_| Error::Proof)
}

/// Canonical arithmetic packet order: six existing packets, norm, then every
/// coordinate batch. Numerical verification is an additional caller obligation.
pub fn expected_packets(st: &Statement) -> Result<Vec<Vec<Root>>, Error> {
    validate_statement(st)?;
    let mut expected = prefix::STAGES
        .into_iter()
        .map(|stage| prefix::roots(&st.layer, stage).map_err(|_| Error::Statement))
        .collect::<Result<Vec<_>, _>>()?;
    expected.push(norm_roots(st)?.to_vec());
    expected.extend(st.batches.iter().cloned().map(|root| vec![root]));
    Ok(expected)
}

/// Actual direct-join charges, excluding the still-unproved metadata stage.
pub fn join_opening_charges(st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    let mut charges = join::opening_charges(&snapshot_plan()?, &snapshot_statement(st)?)
        .map_err(|_| Error::Inventory)?;
    for page in 0..PAGE_COUNT {
        charges.extend(
            join::opening_charges(&page_plan(page)?, &page_statement(st, page)?)
                .map_err(|_| Error::Inventory)?,
        );
    }
    Ok(charges)
}

pub fn extra_opening_charges(st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    let mut charges = join_opening_charges(st)?;
    // Reserve every future endpoint before any arithmetic helper is inspected.
    let metadata = layer::stage_contract(layer::Stage::QuantizationStateOverwrite);
    let mut seen = HashSet::new();
    for port in metadata.inputs.iter().chain(&metadata.outputs) {
        if !seen.insert(port.view.role) {
            return Err(Error::Plan);
        }
        charges.push((st.layer.boundaries[port.view.role as usize].root.clone(), 1));
    }
    Ok(charges)
}

/// Full lifetime counts, including the one reserved future metadata packet.
pub fn opening_charges(st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    let mut counts: HashMap<[u8; 32], (Root, usize)> = HashMap::new();
    for (root, count) in expected_packets(st)?
        .into_iter()
        .flatten()
        .map(|root| (root, 1))
        .chain(extra_opening_charges(st)?)
    {
        let entry = counts.entry(root.commitment.root).or_insert((root, 0));
        entry.1 = entry.1.checked_add(count).ok_or(Error::Inventory)?;
    }
    let mut charges = counts.into_values().collect::<Vec<_>>();
    charges.sort_by_key(|(root, _)| root.commitment.root);
    join::check_opening_budget(&charges).map_err(|_| Error::Inventory)?;
    Ok(charges)
}

/// Must be kept across the entire stream and finished only after every
/// canonical arithmetic packet AND snapshot/page join has been verified.
/// finish() itself checks the arithmetic census, not those cryptographic joins.
pub fn inventory(st: &Statement) -> Result<CompositionInventory, Error> {
    CompositionInventory::new(&expected_packets(st)?, &extra_opening_charges(st)?)
        .map_err(|_| Error::Inventory)
}

pub fn pack_snapshot(values: &[Vec<u32>]) -> Result<Vec<u32>, Error> {
    if values.len() != layer::ROLE_COUNT {
        return Err(Error::Values);
    }
    let mut packed = Vec::with_capacity(SNAPSHOT_WORDS);
    for role in VECTOR_ROLES.into_iter().chain(SCALAR_ROLES) {
        let words = &values[role as usize];
        if words.len() != layer::role_spec(role).words {
            return Err(Error::Values);
        }
        packed.extend_from_slice(words);
    }
    Ok(packed)
}
pub fn pack_page(snapshot: &[u32], page: usize) -> Result<Vec<u32>, Error> {
    if snapshot.len() != SNAPSHOT_WORDS {
        return Err(Error::Values);
    }
    page_plan(page)?;
    let mut words = Vec::with_capacity(PAGE_WORDS);
    for block in 0..VECTOR_ROLES.len() {
        let first = block * layer::N * layer::K + page * PAGE_WIDTH;
        words.extend_from_slice(&snapshot[first..first + PAGE_WIDTH]);
    }
    words.extend_from_slice(&snapshot[VECTOR_ROLES.len() * layer::N * layer::K..]);
    Ok(words)
}
pub fn pack_batch(page_words: &[u32], spec: BatchSpec) -> Result<Vec<u32>, Error> {
    if page_words.len() != PAGE_WORDS || spec != batch_spec(spec.index)? {
        return Err(Error::Values);
    }
    let local_first = spec.first_coordinate - spec.page * PAGE_WIDTH;
    let mut words = Vec::with_capacity(BATCH_WORDS);
    for block in 0..VECTOR_ROLES.len() {
        let first = block * PAGE_WIDTH + local_first;
        words.extend_from_slice(&page_words[first..first + spec.count]);
    }
    words.extend_from_slice(&page_words[VECTOR_ROLES.len() * PAGE_WIDTH..]);
    Ok(words)
}

fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn read_root(reader: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = reader.usize()?;
    let hide = reader.bool()?;
    let digest = reader.arr32()?;
    Ok(Root {
        variables,
        commitment: LigeroCommitment::with_hiding(digest, hide),
    })
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    wire::put_usize(&mut bytes, BATCH_WIDTH);
    wire::put_bytes(&mut bytes, &layer::statement_to_bytes(&st.layer));
    put_root(&mut bytes, &st.snapshot);
    wire::put_len(&mut bytes, st.pages.len());
    for root in &st.pages {
        put_root(&mut bytes, root);
    }
    wire::put_len(&mut bytes, st.batches.len());
    for root in &st.batches {
        put_root(&mut bytes, root);
    }
    bytes
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(bytes);
    if reader.take(8)? != MAGIC {
        return Err(WireError::BadFraming);
    }
    if reader.usize()? != BATCH_WIDTH {
        return Err(WireError::NonCanonical);
    }
    let layer_len = reader.read_len()?;
    if layer_len > layer::MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let layer = layer::statement_from_bytes(reader.take(layer_len)?)?;
    let snapshot = read_root(&mut reader)?;
    if reader.read_len()? != PAGE_COUNT {
        return Err(WireError::BadLength);
    }
    let mut pages = Vec::with_capacity(PAGE_COUNT);
    for _ in 0..PAGE_COUNT {
        pages.push(read_root(&mut reader)?);
    }
    if reader.read_len()? != BATCH_COUNT {
        return Err(WireError::BadLength);
    }
    let mut batches = Vec::with_capacity(BATCH_COUNT);
    for _ in 0..BATCH_COUNT {
        batches.push(read_root(&mut reader)?);
    }
    reader.finish()?;
    Statement::new(layer, snapshot, pages, batches).map_err(|_| WireError::NonCanonical)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_pilot_widths_fit_direct_join_root_budgets() {
        for width in [1, 2, 4, 8, 16] {
            let plan = page_plan_width(0, width).unwrap();
            // One additional page opening comes from the snapshot bridge.
            assert!(join::batch_count(&plan).unwrap() + 1 <= pcs::MAX_NATIVE_OPENINGS);
            assert_eq!(plan.leaves.len(), PAGE_WIDTH / width);
        }
        assert!(page_plan_width(0, 3).is_err());
    }
}
