//! Canonical separate boundary ports for the private SSA training argument.
//!
//! This module adds no arithmetic gates. A private indexed-wire proof must
//! authenticate EVERY port cell against `reads(layout)`, including all storage
//! padding through the canonical zero wire. The verifier reconstructs this
//! layout from its approved stage circuit; a prover-supplied layout is never
//! authority for source indices or tensor ordering.
//!
//! Native PCS format, geometry and lifetime caps are unchanged. Small tensor
//! blocks use the original 2^15 geometry; larger byte-query blocks retain their
//! natural geometry. Distinct source geometries in one batch each consume one
//! opening of the same port root. Freshness across packets remains an external
//! lifetime obligation, not something this packet-local check can establish.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_ssa::Wire;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_weights};
use crate::hash_pcs::lc_split;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

pub const BLOCK_VARIABLES: usize = pcs::MIN_VARIABLES;
pub const BLOCK_LEN: usize = 1 << BLOCK_VARIABLES;
pub const MAX_ROLES: usize = 26;
pub const BATCH_SIZE: usize = 9;
/// One authenticated leaf opening connects the separate ports to source wires.
pub const PORT_WIRING_OPENINGS: usize = 1;
pub const MAX_LAYOUT_VARIABLES: usize = crate::adamw_wire_logup::MAX_VARIABLES;
pub const ZERO_WIRE: Wire = 1;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub role: String,
    pub local_len: usize,
    pub start: usize,
    pub source_indices: Vec<Wire>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Number of wires in the UNCHANGED source arithmetic trace.
    pub original_wires: usize,
    pub variables: usize,
    pub columns: usize,
    /// Exact power-of-two length of the independent port vector.
    pub final_wires: usize,
    pub slots: Vec<Slot>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    TooLarge,
    Role,
    Source,
    Constant,
    Commitment,
    Context,
    Challenge,
    RootLimit,
}
fn natural_block_arity(local_len: usize) -> usize {
    (usize::BITS - (local_len.max(BLOCK_LEN) - 1).leading_zeros()) as usize
}
fn natural_block_len(local_len: usize) -> usize {
    local_len
        .max(BLOCK_LEN)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}
pub fn block_len(layout: &Layout) -> usize {
    layout
        .slots
        .iter()
        .map(|s| natural_block_len(s.local_len))
        .max()
        .unwrap_or(BLOCK_LEN)
}
fn source_arities(slots: &[Slot]) -> Vec<usize> {
    let mut arities = Vec::new();
    for slot in slots {
        let arity = natural_block_arity(slot.local_len);
        if !arities.contains(&arity) {
            arities.push(arity);
        }
    }
    arities
}
fn required_port_openings(slots: &[Slot]) -> usize {
    PORT_WIRING_OPENINGS
        + slots
            .chunks(BATCH_SIZE)
            .map(|batch| source_arities(batch).len())
            .sum::<usize>()
}
/// Total lifetime charge for this packet's port root, including indexed wiring.
pub fn port_openings(layout: &Layout) -> Result<usize, Error> {
    validate(layout)?;
    Ok(required_port_openings(&layout.slots))
}
pub fn batch_count(layout: &Layout) -> Result<usize, Error> {
    validate(layout)?;
    Ok(layout.slots.len().div_ceil(BATCH_SIZE))
}
fn batch_range(layout: &Layout, index: usize) -> Result<std::ops::Range<usize>, Error> {
    validate(layout)?;
    let start = index.checked_mul(BATCH_SIZE).ok_or(Error::Shape)?;
    if start >= layout.slots.len() {
        return Err(Error::Shape);
    }
    Ok(start..start.saturating_add(BATCH_SIZE).min(layout.slots.len()))
}
pub fn joint_root_count(layout: &Layout, index: usize) -> Result<usize, Error> {
    let range = batch_range(layout, index)?;
    Ok(source_arities(&layout.slots[range.clone()]).len() + range.len())
}
fn align(n: usize, b: usize) -> Option<usize> {
    n.checked_add(b - 1).map(|v| v / b * b)
}

pub fn plan(original_wires: usize, approved: &[(String, Vec<Wire>)]) -> Result<Layout, Error> {
    if original_wires <= ZERO_WIRE
        || original_wires > 1usize << crate::adamw_wire_logup::MAX_VARIABLES
        || approved.is_empty()
        || approved.len() > MAX_ROLES
    {
        return Err(Error::Shape);
    }
    let mut roles = HashSet::new();
    for (role, indices) in approved {
        if role.is_empty()
            || role.len() > 128
            || !role.bytes().all(|b| b.is_ascii_graphic())
            || !roles.insert(role.as_str())
        {
            return Err(Error::Role);
        }
        if indices.is_empty() || indices.len() > 1usize << MAX_LAYOUT_VARIABLES {
            return Err(Error::Shape);
        }
        if indices.iter().any(|&i| i >= original_wires) {
            return Err(Error::Source);
        }
    }
    for variables in BLOCK_VARIABLES..=MAX_LAYOUT_VARIABLES {
        let columns = 1usize << lc_split(variables, pcs::QUERIES);
        let mut end = 0usize;
        let mut slots = Vec::with_capacity(approved.len());
        for (role, indices) in approved {
            let storage = natural_block_len(indices.len());
            let start = align(end, columns.max(storage)).ok_or(Error::TooLarge)?;
            end = start.checked_add(storage).ok_or(Error::TooLarge)?;
            slots.push(Slot {
                role: role.clone(),
                local_len: indices.len(),
                start,
                source_indices: indices.clone(),
            });
        }
        if end > 1usize << MAX_LAYOUT_VARIABLES
            || end.next_power_of_two().trailing_zeros() as usize != variables
        {
            continue;
        }
        if required_port_openings(&slots) > pcs::MAX_NATIVE_OPENINGS
            || slots
                .chunks(BATCH_SIZE)
                .any(|batch| source_arities(batch).len() + batch.len() > pcs::MAX_ROOTS)
        {
            return Err(Error::RootLimit);
        }
        return Ok(Layout {
            original_wires,
            variables,
            columns,
            final_wires: 1usize << variables,
            slots,
        });
    }
    Err(Error::TooLarge)
}
pub fn validate(layout: &Layout) -> Result<(), Error> {
    if layout.slots.is_empty()
        || layout.slots.len() > MAX_ROLES
        || layout
            .slots
            .iter()
            .any(|s| s.source_indices.len() > 1usize << MAX_LAYOUT_VARIABLES || s.role.len() > 128)
    {
        return Err(Error::Shape);
    }
    let approved: Vec<_> = layout
        .slots
        .iter()
        .map(|s| (s.role.clone(), s.source_indices.clone()))
        .collect();
    if plan(layout.original_wires, &approved)? != *layout {
        return Err(Error::Shape);
    }
    Ok(())
}
/// Canonical read IDs, including every gap, slot filler and trailing port cell.
/// Arithmetic frontend must establish source wire 1 equals zero.
pub fn reads(layout: &Layout) -> Result<Vec<Wire>, Error> {
    validate(layout)?;
    if layout.variables > crate::adamw_wire_logup::MAX_VARIABLES {
        return Err(Error::TooLarge);
    }
    let mut out = vec![ZERO_WIRE; layout.final_wires];
    for slot in &layout.slots {
        out[slot.start..slot.start + slot.local_len].copy_from_slice(&slot.source_indices);
    }
    Ok(out)
}
pub fn values(layout: &Layout, witness: &[B]) -> Result<Vec<B>, Error> {
    validate(layout)?;
    if witness.len() != layout.original_wires {
        return Err(Error::Shape);
    }
    if witness.first() != Some(&B::one()) || witness.get(ZERO_WIRE) != Some(&B::zero()) {
        return Err(Error::Constant);
    }
    Ok(reads(layout)?.into_iter().map(|id| witness[id]).collect())
}
pub fn layout_digest(layout: &Layout) -> Result<[u8; 32], Error> {
    validate(layout)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-TRAINING-SSA-SEPARATE-PORT-LAYOUT-v1\0");
    for n in [
        layout.original_wires,
        layout.variables,
        layout.columns,
        layout.final_wires,
        layout.slots.len(),
        BATCH_SIZE,
        PORT_WIRING_OPENINGS,
    ] {
        h.update((n as u64).to_le_bytes());
    }
    h.update((ZERO_WIRE as u64).to_le_bytes());
    for slot in &layout.slots {
        h.update((slot.role.len() as u64).to_le_bytes());
        h.update(slot.role.as_bytes());
        h.update((slot.local_len as u64).to_le_bytes());
        h.update((slot.start as u64).to_le_bytes());
        for id in &slot.source_indices {
            h.update((*id as u64).to_le_bytes());
        }
    }
    Ok(h.finalize().into())
}

fn root_key(root: &Root) -> [u8; 32] {
    // A relabelled geometry must not create a new physical opening budget.
    root.commitment.root
}
/// Packet-local opening census. Target charges here cover the tensor joins;
/// an optional byte lookup adds its own leaf opening to its distinct query root.
/// The complete packet root policy must also reject helper/source aliases.
fn validate_alias_budget(layout: &Layout, ports: &Root, targets: &[Root]) -> Result<(), Error> {
    let initial = required_port_openings(&layout.slots);
    if initial > pcs::MAX_NATIVE_OPENINGS {
        return Err(Error::RootLimit);
    }
    let mut counts = vec![(root_key(ports), initial)];
    for target in targets {
        let key = root_key(target);
        if let Some((_, count)) = counts.iter_mut().find(|(digest, _)| *digest == key) {
            *count += 1;
            if *count > pcs::MAX_NATIVE_OPENINGS {
                return Err(Error::RootLimit);
            }
        } else {
            counts.push((key, 1));
        }
    }
    Ok(())
}
fn roots_ok(layout: &Layout, ports: &Root, targets: &[Root]) -> Result<(), Error> {
    validate(layout)?;
    if targets.len() != layout.slots.len() {
        return Err(Error::Shape);
    }
    if ports.variables != layout.variables
        || pcs::geometry(ports).map_err(|_| Error::Commitment)?.1 != layout.columns
    {
        return Err(Error::Commitment);
    }
    for (slot, target) in layout.slots.iter().zip(targets) {
        if target.variables != natural_block_arity(slot.local_len) || pcs::geometry(target).is_err()
        {
            return Err(Error::Commitment);
        }
    }
    validate_alias_budget(layout, ports, targets)
}
pub fn bind_and_challenges(
    layout: &Layout,
    ports: &Root,
    targets: &[Root],
    shape: [u8; 32],
    context: &[u8],
    batch_index: usize,
    t: &mut Transcript,
) -> Result<(Vec<E>, E), Error> {
    roots_ok(layout, ports, targets)?;
    let range = batch_range(layout, batch_index)?;
    if context.len() > pcs::MAX_CONTEXT {
        return Err(Error::Context);
    }
    t.absorb_bytes(b"PRIVATE-TRAINING-SSA-PORT-BOUNDARY-JOIN-v1\0");
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    t.absorb_bytes(&shape);
    t.absorb_bytes(&layout_digest(layout)?);
    for n in [
        BATCH_SIZE,
        layout.slots.len().div_ceil(BATCH_SIZE),
        batch_index,
        range.start,
        range.end,
        joint_root_count(layout, batch_index)?,
        required_port_openings(&layout.slots),
    ] {
        t.absorb_bytes(&(n as u64).to_le_bytes());
    }
    // Every expected tensor root is fixed before EVERY batch's challenges.
    for root in std::iter::once(ports).chain(targets) {
        t.absorb_bytes(&(root.variables as u64).to_le_bytes());
        t.absorb_bytes(&[u8::from(root.commitment.hide)]);
        t.absorb_bytes(&root.commitment.root);
    }
    let variables = layout.slots[range]
        .iter()
        .map(|slot| natural_block_arity(slot.local_len))
        .max()
        .ok_or(Error::Shape)?;
    let z = (0..variables).map(|_| challenge_goldilocks2(t)).collect();
    let kappa = loop {
        let k = challenge_goldilocks2(t);
        if !k.is_zero() {
            break k;
        }
    };
    Ok((z, kappa))
}
pub fn joint_forms(
    layout: &Layout,
    ports: &Root,
    targets: &[Root],
    batch_index: usize,
    z: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    roots_ok(layout, ports, targets)?;
    let range = batch_range(layout, batch_index)?;
    let slots = &layout.slots[range.clone()];
    let expected_variables = slots
        .iter()
        .map(|slot| natural_block_arity(slot.local_len))
        .max()
        .ok_or(Error::Shape)?;
    if z.len() != expected_variables {
        return Err(Error::Shape);
    }
    if k.is_zero() {
        return Err(Error::Challenge);
    }
    let (rows, columns, _, _) = pcs::geometry(ports).map_err(|_| Error::Commitment)?;
    let column_variables = columns.trailing_zeros() as usize;
    let arities = source_arities(slots);
    let mut source_forms: Vec<Functional> = arities
        .iter()
        .map(|&arity| {
            let mut cp = z[..arity.min(column_variables)].to_vec();
            cp.resize(column_variables, E::zero());
            Functional {
                row: vec![E::zero(); rows],
                column: eq_weights(&cp),
            }
        })
        .collect();
    let mut power = E::one();
    let mut roots = vec![ports.clone(); arities.len()];
    let mut target_forms = Vec::with_capacity(slots.len());
    for (slot, target) in slots.iter().zip(&targets[range]) {
        let arity = natural_block_arity(slot.local_len);
        let source_group = arities
            .iter()
            .position(|&a| a == arity)
            .ok_or(Error::Shape)?;
        let block_point = &z[..arity];
        let weights = eq_weights(&block_point[arity.min(column_variables)..]);
        let row = slot.start / columns;
        if row.checked_add(weights.len()).is_none_or(|end| end > rows) {
            return Err(Error::Shape);
        }
        for (offset, weight) in weights.iter().enumerate() {
            source_forms[source_group].row[row + offset] += power * weight;
        }
        let mut form = pcs::mle_functional(target, block_point).map_err(|_| Error::Commitment)?;
        for value in &mut form.column {
            *value *= -power;
        }
        target_forms.push(form);
        roots.push(target.clone());
        power *= k;
    }
    let mut forms = source_forms;
    forms.extend(target_forms);
    Ok((roots, forms))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn approved(n: usize) -> Vec<(String, Vec<Wire>)> {
        (0..n).map(|i| (format!("role-{i}"), vec![i + 2])).collect()
    }
    fn root(variables: usize, tag: u8) -> Root {
        Root {
            variables,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([tag; 32], true),
        }
    }
    fn roots(layout: &Layout) -> (Root, Vec<Root>) {
        (
            root(layout.variables, 1),
            layout
                .slots
                .iter()
                .enumerate()
                .map(|(i, slot)| root(natural_block_arity(slot.local_len), i as u8 + 2))
                .collect(),
        )
    }
    fn evaluate(f: &Functional, values: &[B], columns: usize) -> E {
        values
            .chunks_exact(columns)
            .enumerate()
            .fold(E::zero(), |sum, (r, row)| {
                sum + row.iter().enumerate().fold(E::zero(), |s, (c, value)| {
                    s + f.row[r] * f.column[c] * crate::goldilocks::lift(*value)
                })
            })
    }
    fn witness(n: usize) -> Vec<B> {
        let mut values: Vec<_> = (0..n).map(|i| B::from(i as u64 + 19)).collect();
        values[0] = B::one();
        values[1] = B::zero();
        values
    }
    #[test]
    fn twenty_four_roles_use_separate_ports_and_three_bounded_joins() {
        let layout = plan(100, &approved(24)).unwrap();
        assert_eq!(batch_count(&layout), Ok(3));
        assert_eq!(port_openings(&layout), Ok(4));
        assert_eq!(
            (0..3)
                .map(|i| joint_root_count(&layout, i).unwrap())
                .collect::<Vec<_>>(),
            vec![10, 10, 7]
        );
        let source = witness(100);
        let copy = source.clone();
        let values = values(&layout, &source).unwrap();
        let ids = reads(&layout).unwrap();
        assert_eq!(source, copy);
        assert_eq!(ids.len(), layout.final_wires);
        for (value, id) in values.iter().zip(ids) {
            assert_eq!(*value, source[id]);
        }
        for slot in &layout.slots {
            assert!(
                values[slot.start + slot.local_len..slot.start + natural_block_len(slot.local_len)]
                    .iter()
                    .all(|v| v.is_zero())
            );
        }
        let last = layout.slots.last().unwrap();
        assert!(
            values[last.start + natural_block_len(last.local_len)..]
                .iter()
                .all(|v| v.is_zero())
        );
        assert_eq!(layout.original_wires, source.len());
    }
    #[test]
    fn every_batch_matches_the_expected_native_tensor_values() {
        let layout = plan(100, &approved(24)).unwrap();
        let source = witness(100);
        let values = values(&layout, &source).unwrap();
        let (port_root, targets) = roots(&layout);
        for batch in 0..batch_count(&layout).unwrap() {
            let mut transcript = Transcript::new(b"step-layout-test");
            let (z, k) = bind_and_challenges(
                &layout,
                &port_root,
                &targets,
                [7; 32],
                b"run",
                batch,
                &mut transcript,
            )
            .unwrap();
            let (joined, forms) = joint_forms(&layout, &port_root, &targets, batch, &z, k).unwrap();
            assert_eq!(joined.len(), joint_root_count(&layout, batch).unwrap());
            let mut total = evaluate(&forms[0], &values, layout.columns);
            let range = batch_range(&layout, batch).unwrap();
            for (j, slot) in layout.slots[range.clone()].iter().enumerate() {
                let mut target = vec![B::zero(); natural_block_len(slot.local_len)];
                for (dest, id) in target.iter_mut().zip(&slot.source_indices) {
                    *dest = source[*id];
                }
                let target_columns = pcs::geometry(&targets[range.start + j]).unwrap().1;
                let original = evaluate(&forms[j + 1], &target, target_columns);
                total += original;
                target[0] += B::one();
                assert_ne!(evaluate(&forms[j + 1], &target, target_columns), original);
            }
            assert!(total.is_zero());
        }
    }
    #[test]
    fn later_batch_and_context_are_bound_before_first_batch_challenges() {
        let layout = plan(100, &approved(24)).unwrap();
        let (ports, targets) = roots(&layout);
        let challenge = |targets: &[Root], shape, context: &[u8], batch| {
            bind_and_challenges(
                &layout,
                &ports,
                targets,
                shape,
                context,
                batch,
                &mut Transcript::new(b"step-layout-test"),
            )
            .unwrap()
        };
        let first = challenge(&targets, [7; 32], b"run", 0);
        let mut changed = targets.clone();
        changed[23] = root(BLOCK_VARIABLES, 90);
        assert_ne!(first, challenge(&changed, [7; 32], b"run", 0));
        assert_ne!(first, challenge(&targets, [8; 32], b"run", 0));
        assert_ne!(first, challenge(&targets, [7; 32], b"other", 0));
        assert_ne!(first, challenge(&targets, [7; 32], b"run", 1));
        let mut swapped = targets;
        swapped.swap(0, 1);
        assert_ne!(first, challenge(&swapped, [7; 32], b"run", 0));
    }
    #[test]
    fn mixed_byte_geometry_counts_every_port_opening() {
        let mut groups = approved(25);
        groups[24].1 = vec![2; BLOCK_LEN + 1];
        let layout = plan(100, &groups).unwrap();
        assert_eq!(port_openings(&layout), Ok(5));
        assert_eq!(joint_root_count(&layout, 2), Ok(9));
        let (ports, targets) = roots(&layout);
        let mut transcript = Transcript::new(b"step-layout-test");
        let (z, k) =
            bind_and_challenges(&layout, &ports, &targets, [0; 32], b"", 2, &mut transcript)
                .unwrap();
        let (roots, forms) = joint_forms(&layout, &ports, &targets, 2, &z, k).unwrap();
        assert_eq!(roots.len(), 9);
        assert_eq!(forms.len(), 9);
        assert_eq!(roots[0].commitment.root, roots[1].commitment.root);
        // A third source geometry would exhaust the same physical port root.
        groups.push(("another-byte-width".into(), vec![2; 2 * BLOCK_LEN + 1]));
        assert_eq!(plan(100, &groups), Err(Error::RootLimit));
    }
    #[test]
    fn malformed_map_padding_or_source_geometry_never_changes_the_approved_layout() {
        let layout = plan(100, &approved(24)).unwrap();
        let mut bad = layout.clone();
        bad.slots[0].start += 1;
        assert!(validate(&bad).is_err());
        let mut bad = layout.clone();
        bad.slots[0].source_indices[0] = 100;
        assert!(validate(&bad).is_err());
        let mut changed = layout.clone();
        changed.slots[0].source_indices[0] += 1;
        assert_ne!(
            layout_digest(&layout).unwrap(),
            layout_digest(&changed).unwrap()
        );
        let mut bad_source = witness(100);
        bad_source[1] = B::one();
        assert_eq!(values(&layout, &bad_source), Err(Error::Constant));
        let (ports, mut targets) = roots(&layout);
        targets[0].variables += 1;
        assert!(matches!(
            joint_forms(&layout, &ports, &targets, 0, &vec![E::zero(); 15], E::one()),
            Err(Error::Commitment)
        ));
        assert!(joint_root_count(&layout, 3).is_err());
        assert_eq!(plan(100, &approved(27)), Err(Error::Shape));
        let mut duplicate = approved(2);
        duplicate[1].0 = duplicate[0].0.clone();
        assert_eq!(plan(100, &duplicate), Err(Error::Role));
    }
    #[test]
    fn physical_root_aliases_cannot_bypass_the_five_opening_cap() {
        let layout = plan(100, &approved(24)).unwrap();
        let (ports, mut targets) = roots(&layout);
        targets[0] = ports.clone();
        // Its geometry is invalid as a small target independently of accounting.
        assert!(roots_ok(&layout, &ports, &targets).is_err());
        let (ports, mut targets) = roots(&layout);
        for i in 1..6 {
            targets[i] = targets[0].clone();
        }
        assert_eq!(roots_ok(&layout, &ports, &targets), Err(Error::RootLimit));
    }
}
