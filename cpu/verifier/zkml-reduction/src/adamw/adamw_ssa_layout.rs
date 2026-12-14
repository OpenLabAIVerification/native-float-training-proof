//! Separate public boundary-port layout for native SSA AdamW.
//! The core wire trace is unchanged. A private indexed-wire argument connects
//! this padded port vector to the canonical source indices, including zero-wire
//! reads for ALL logical/storage padding. This module adds no arithmetic gates.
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
pub const MAX_ROLES: usize = 16;
pub const MAX_LAYOUT_VARIABLES: usize = pcs::MAX_VARIABLES;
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
fn source_arities(layout: &Layout) -> Vec<usize> {
    let mut arities = Vec::new();
    for slot in &layout.slots {
        let arity = natural_block_arity(slot.local_len);
        if !arities.contains(&arity) {
            arities.push(arity);
        }
    }
    arities
}
pub fn joint_root_count(layout: &Layout) -> usize {
    source_arities(layout).len() + layout.slots.len()
}
fn align(n: usize, b: usize) -> Option<usize> {
    n.checked_add(b - 1).map(|v| v / b * b)
}

pub fn plan(original_wires: usize, approved: &[(String, Vec<Wire>)]) -> Result<Layout, Error> {
    if original_wires <= ZERO_WIRE
        || original_wires > 1usize << super::adamw_wire_logup::MAX_VARIABLES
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
    let arities: HashSet<_> = approved
        .iter()
        .map(|(_, v)| natural_block_arity(v.len()))
        .collect();
    if arities.len() > pcs::MAX_NATIVE_OPENINGS.saturating_sub(2)
        || arities.len() + approved.len() > pcs::MAX_ROOTS
    {
        return Err(Error::RootLimit);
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
    if layout.variables > super::adamw_wire_logup::MAX_VARIABLES {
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
    h.update(b"ADAMW-SSA-SEPARATE-BOUNDARY-PORT-LAYOUT-v1\0");
    for n in [
        layout.original_wires,
        layout.variables,
        layout.columns,
        layout.final_wires,
        layout.slots.len(),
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
fn roots_ok(layout: &Layout, witness: &Root, targets: &[Root]) -> Result<(), Error> {
    validate(layout)?;
    if targets.len() != layout.slots.len() {
        return Err(Error::Shape);
    }
    if source_arities(layout).len() > pcs::MAX_NATIVE_OPENINGS.saturating_sub(2)
        || joint_root_count(layout) > pcs::MAX_ROOTS
    {
        return Err(Error::RootLimit);
    }
    if witness.variables != layout.variables {
        return Err(Error::Commitment);
    }
    if pcs::geometry(witness).map_err(|_| Error::Commitment)?.1 != layout.columns {
        return Err(Error::Commitment);
    }
    for (slot, target) in layout.slots.iter().zip(targets) {
        let variables = natural_block_arity(slot.local_len);
        if target.variables != variables || pcs::geometry(target).is_err() {
            return Err(Error::Commitment);
        }
    }
    Ok(())
}
pub fn bind_and_challenges(
    layout: &Layout,
    witness: &Root,
    targets: &[Root],
    shape: [u8; 32],
    context: &[u8],
    t: &mut Transcript,
) -> Result<(Vec<E>, E), Error> {
    roots_ok(layout, witness, targets)?;
    if context.len() > 4096 {
        return Err(Error::Context);
    }
    t.absorb_bytes(b"ADAMW-SSA-SEPARATE-PORT-BOUNDARY-JOIN-v1\0");
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    t.absorb_bytes(&shape);
    t.absorb_bytes(&layout_digest(layout)?);
    t.absorb_bytes(&(joint_root_count(layout) as u64).to_le_bytes());
    for r in std::iter::repeat_n(witness, source_arities(layout).len()).chain(targets) {
        t.absorb_bytes(&(r.variables as u64).to_le_bytes());
        t.absorb_bytes(&[u8::from(r.commitment.hide)]);
        t.absorb_bytes(&r.commitment.root);
    }
    let z = (0..block_len(layout).trailing_zeros() as usize)
        .map(|_| challenge_goldilocks2(t))
        .collect();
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
    witness: &Root,
    targets: &[Root],
    z: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    roots_ok(layout, witness, targets)?;
    if z.len() != block_len(layout).trailing_zeros() as usize {
        return Err(Error::Shape);
    }
    if k.is_zero() {
        return Err(Error::Challenge);
    }
    let (rows, columns, _, _) = pcs::geometry(witness).map_err(|_| Error::Commitment)?;
    let column_variables = columns.trailing_zeros() as usize;
    let arities = source_arities(layout);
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
    let mut roots = vec![witness.clone(); arities.len()];
    let mut target_forms = Vec::with_capacity(targets.len());
    for (slot, target) in layout.slots.iter().zip(targets) {
        let arity = natural_block_arity(slot.local_len);
        let source_group = arities
            .iter()
            .position(|&candidate| candidate == arity)
            .ok_or(Error::Shape)?;
        let block_point = &z[..arity];
        let block_row_weights = eq_weights(&block_point[arity.min(column_variables)..]);
        let row = slot.start / columns;
        if row
            .checked_add(block_row_weights.len())
            .is_none_or(|end| end > rows)
        {
            return Err(Error::Shape);
        }
        for (offset, weight) in block_row_weights.iter().enumerate() {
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
    fn evaluate(f: &Functional, values: &[B], columns: usize) -> E {
        let mut sum = E::zero();
        for (r, row) in values.chunks_exact(columns).enumerate() {
            for (c, value) in row.iter().enumerate() {
                sum += f.row[r] * f.column[c] * crate::goldilocks::lift(*value);
            }
        }
        sum
    }
    #[test]
    fn separate_ports_cover_every_padding_cell_without_growing_core() {
        let layout = plan(100, &approved(15)).unwrap();
        assert_eq!(layout.slots[0].start, 0);
        assert_eq!(layout.final_wires, 1 << layout.variables);
        assert_eq!(layout.original_wires, 100);
        assert_eq!(joint_root_count(&layout), 16);
        let mut witness: Vec<_> = (0..100).map(|i| B::from(i as u64 + 19)).collect();
        witness[0] = B::one();
        witness[1] = B::zero();
        let copy = witness.clone();
        let port_values = values(&layout, &witness).unwrap();
        let ids = reads(&layout).unwrap();
        assert_eq!(port_values.len(), layout.final_wires);
        assert_eq!(ids.len(), port_values.len());
        assert_eq!(witness, copy);
        for (value, id) in port_values.iter().zip(ids) {
            assert_eq!(*value, witness[id]);
        }
        for slot in &layout.slots {
            assert_eq!(port_values[slot.start], witness[slot.source_indices[0]]);
            assert!(
                port_values
                    [slot.start + slot.local_len..slot.start + natural_block_len(slot.local_len)]
                    .iter()
                    .all(|v| v.is_zero())
            );
        }
        let last = layout.slots.last().unwrap();
        assert!(
            port_values[last.start + natural_block_len(last.local_len)..]
                .iter()
                .all(|v| v.is_zero())
        );
        let mut bad = layout.clone();
        bad.slots[0].start += 1;
        assert!(validate(&bad).is_err());
        let mut bad = layout.clone();
        bad.slots[0].source_indices[0] = 100;
        assert!(validate(&bad).is_err());
        let mut bad = layout.clone();
        bad.slots[0].source_indices[0] += 1;
        assert_ne!(
            layout_digest(&layout).unwrap(),
            layout_digest(&bad).unwrap()
        );
        let mut bad = copy;
        bad[1] = B::one();
        assert_eq!(values(&layout, &bad), Err(Error::Constant));
    }
    #[test]
    fn port_join_matches_separate_native_target_roots() {
        let layout = plan(8, &approved(3)).unwrap();
        let witness = vec![
            B::one(),
            B::zero(),
            B::from(11u64),
            B::from(13u64),
            B::from(17u64),
            B::zero(),
            B::zero(),
            B::zero(),
        ];
        let ports = values(&layout, &witness).unwrap();
        let source = root(layout.variables, 1);
        let targets: Vec<_> = layout
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| root(natural_block_arity(s.local_len), i as u8 + 2))
            .collect();
        let z: Vec<_> = (0..block_len(&layout).trailing_zeros())
            .map(|i| E::from(i as u64 + 3))
            .collect();
        let (_, forms) = joint_forms(&layout, &source, &targets, &z, E::from(7u64)).unwrap();
        let mut total = evaluate(&forms[0], &ports, layout.columns);
        for (i, slot) in layout.slots.iter().enumerate() {
            let mut target = vec![B::zero(); natural_block_len(slot.local_len)];
            target[0] = witness[slot.source_indices[0]];
            let columns = pcs::geometry(&targets[i]).unwrap().1;
            total += evaluate(&forms[i + 1], &target, columns);
        }
        assert!(total.is_zero());
        assert!(joint_forms(&layout, &source, &targets, &z, E::zero()).is_err());
    }
    #[test]
    fn natural_blocks_and_root_opening_limits_remain_explicit() {
        let mut a = approved(14);
        a[0].1 = vec![2; BLOCK_LEN + 1];
        let layout = plan(100, &a).unwrap();
        assert_eq!(joint_root_count(&layout), 16);
        assert_eq!(block_len(&layout), 2 * BLOCK_LEN);
        a.push(("role-extra".into(), vec![3]));
        let fifteen = plan(100, &a).unwrap();
        assert_eq!(joint_root_count(&fifteen), 17);
        assert!(joint_root_count(&fifteen) <= pcs::MAX_ROOTS);
        // Root count 32 permits mixed block widths; the independent lifetime
        // opening budget still limits how many source functionals are used.
        let many_arities: Vec<_> = (0..4)
            .map(|i| {
                (
                    format!("width-{i}"),
                    vec![
                        2;
                        if i == 0 {
                            1
                        } else {
                            (BLOCK_LEN << (i - 1)) + 1
                        }
                    ],
                )
            })
            .collect();
        assert_eq!(plan(100, &many_arities), Err(Error::RootLimit));
        assert_eq!(plan(1, &approved(1)), Err(Error::Shape));
        let mut duplicate = approved(2);
        duplicate[1].0 = duplicate[0].0.clone();
        assert_eq!(plan(100, &duplicate), Err(Error::Role));
    }
}
