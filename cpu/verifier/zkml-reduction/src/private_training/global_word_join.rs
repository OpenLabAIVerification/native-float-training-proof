//! Bounded private indexed joins for PUBLIC, verifier-owned word schedules.
//!
//! Each batch checks the approved aggregate-zero relation using the joint PCS
//! linear-functional opening, without publishing separate per-root evaluation
//! claims. The opening proof still publishes sampled columns of the original
//! padded RS codewords and their Merkle authentication paths. Privacy of those
//! columns relies on fresh secret Ligero padding and cumulative opening limits;
//! fresh opening masks and code blinders protect the additional response vectors
//! under the stated joint privacy assumptions.
//!
//! Logical words lie in the first native message row. Arbitrary
//! indexed projections therefore become coefficient functionals without a new
//! lookup root or an additional LogUp argument. Arithmetic, FP32 legality and
//! authority for the read schedule must be established by the enclosing proof.
//!
//! All expected roots, maps and context bind before a fresh multilinear test.
//! Conditional on binding to base-field messages, a nonzero difference vector
//! has a nonzero multilinear extension. For b batches, each containing at most
//! d=ceil(log2(number of equalities)) variables, the algebraic test error is at
//! most sum(d)/|Goldilocks2| by Schwartz-Zippel (before PCS/Fiat-Shamir errors).
//! This is not an unconditional native PCS/ZK or random-oracle theorem. Physical
//! root opening counts are charged across batches and must also be counted with
//! all enclosing arithmetic/input/output proofs. No counter is reset here.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{challenge_goldilocks2, eq_weights, Goldilocks as B, Goldilocks2 as E};
use crate::hash_pcs::LigeroCommitment;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_TABLE_WORDS: usize = 1 << 14;
pub const MAX_LOCAL_WORDS: usize = 1024;
pub const BATCH_SIZE: usize = pcs::MAX_ROOTS - 1;
pub const MAX_LEAVES: usize = 4 * BATCH_SIZE;
pub const MAX_EQUALITIES: usize = MAX_LEAVES * MAX_LOCAL_WORDS + 1;
pub const MAX_CONTEXT: usize = 1024;
pub const MAX_STATEMENT_BYTES: usize = 8 + 32 + 41 * (MAX_LEAVES + 1) + MAX_CONTEXT + 64;
pub const MAX_PROOF_BYTES: usize = 4 * crate::adamw_pcs_wire::MAX_PACKET_BYTES + 64;
const DOMAIN: &[u8] = b"PRIVATE-TRAINING-PUBLIC-INDEX-WORD-JOIN-v1\0";
const OPEN_CONTEXT: &[u8] = b"private-training-public-index-word-equality-v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub local: usize,
    pub table: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub role: String,
    /// Logical prefix of the local committed message, not physical RS padding.
    pub local_len: usize,
    /// Explicit selected positions. Other local words are outside this join;
    /// their numerical/arithmetic constraints belong to their native proof.
    pub cells: Vec<Cell>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub table_len: usize,
    /// Optional approved constant table[index]=0, checked in the first batch.
    pub zero: Option<usize>,
    pub leaves: Vec<Leaf>,
}
#[derive(Clone)]
pub struct Statement {
    pub plan_sha256: [u8; 32],
    pub table: Root,
    pub leaves: Vec<Root>,
    pub context: Vec<u8>,
}
#[derive(Clone, Debug)]
pub struct Proof {
    pub joins: Vec<pcs::Proof>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Plan,
    Shape,
    Position,
    Role,
    Root,
    Context,
    Budget,
    Opening,
    Claim,
}
impl Plan {
    pub fn validate(&self) -> Result<(), Error> {
        if self.table_len == 0
            || self.table_len > MAX_TABLE_WORDS
            || self.leaves.is_empty()
            || self.leaves.len() > MAX_LEAVES
            || self.zero.is_some_and(|i| i >= self.table_len)
        {
            return Err(Error::Shape);
        }
        let mut roles = HashSet::new();
        let mut equalities = usize::from(self.zero.is_some());
        for leaf in &self.leaves {
            if leaf.role.is_empty()
                || leaf.role.len() > 128
                || !leaf.role.bytes().all(|b| b.is_ascii_graphic())
                || !roles.insert(leaf.role.as_str())
            {
                return Err(Error::Role);
            }
            if leaf.local_len == 0
                || leaf.local_len > MAX_LOCAL_WORDS
                || leaf.cells.is_empty()
                || leaf.cells.len() > leaf.local_len
            {
                return Err(Error::Shape);
            }
            let mut local = HashSet::new();
            for cell in &leaf.cells {
                if cell.local >= leaf.local_len
                    || cell.table >= self.table_len
                    || !local.insert(cell.local)
                {
                    return Err(Error::Position);
                }
            }
            equalities = equalities
                .checked_add(leaf.cells.len())
                .ok_or(Error::Shape)?;
        }
        if equalities > MAX_EQUALITIES {
            return Err(Error::Shape);
        }
        Ok(())
    }
}
pub fn plan_digest(plan: &Plan) -> Result<[u8; 32], Error> {
    plan.validate()?;
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update((plan.table_len as u64).to_le_bytes());
    h.update([u8::from(plan.zero.is_some())]);
    if let Some(i) = plan.zero {
        h.update((i as u64).to_le_bytes());
    }
    h.update((plan.leaves.len() as u64).to_le_bytes());
    for leaf in &plan.leaves {
        h.update((leaf.role.len() as u64).to_le_bytes());
        h.update(leaf.role.as_bytes());
        h.update((leaf.local_len as u64).to_le_bytes());
        h.update((leaf.cells.len() as u64).to_le_bytes());
        for cell in &leaf.cells {
            h.update((cell.local as u64).to_le_bytes());
            h.update((cell.table as u64).to_le_bytes());
        }
    }
    Ok(h.finalize().into())
}
pub fn batch_count(plan: &Plan) -> Result<usize, Error> {
    plan.validate()?;
    Ok(plan.leaves.len().div_ceil(BATCH_SIZE))
}
fn range(plan: &Plan, batch: usize) -> Result<std::ops::Range<usize>, Error> {
    let count = batch_count(plan)?;
    if batch >= count {
        return Err(Error::Shape);
    }
    let start = batch * BATCH_SIZE;
    Ok(start..(start + BATCH_SIZE).min(plan.leaves.len()))
}
fn same(a: &Root, b: &Root) -> bool {
    crate::adamw_ssa_gkr::same_root(a, b)
}
impl Statement {
    pub fn new(
        plan: &Plan,
        table: Root,
        leaves: Vec<Root>,
        context: Vec<u8>,
    ) -> Result<Self, Error> {
        let st = Self {
            plan_sha256: plan_digest(plan)?,
            table,
            leaves,
            context,
        };
        st.validate(plan)?;
        Ok(st)
    }
    pub fn validate(&self, plan: &Plan) -> Result<(), Error> {
        if self.plan_sha256 != plan_digest(plan)? || self.leaves.len() != plan.leaves.len() {
            return Err(Error::Plan);
        }
        if self.context.is_empty() || self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let mut seen = HashSet::new();
        for root in std::iter::once(&self.table).chain(&self.leaves) {
            if root.variables != pcs::MIN_VARIABLES
                || pcs::geometry(root).is_err()
                || !seen.insert(root.commitment.root)
            {
                return Err(Error::Root);
            }
            let (rows, columns, _, _) = pcs::geometry(root).map_err(|_| Error::Root)?;
            if rows != 2 || columns < MAX_TABLE_WORDS {
                return Err(Error::Root);
            }
        }
        check_opening_budget(&opening_charges_unchecked(plan, self)?)
    }
}
fn opening_charges_unchecked(plan: &Plan, st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    let mut out = vec![(st.table.clone(), batch_count(plan)?)];
    out.extend(st.leaves.iter().cloned().map(|root| (root, 1)));
    Ok(out)
}
/// Incremental charges introduced by this join. Enclosing composition must add
/// these to the charges from every producer/consumer of each same allocation.
pub fn opening_charges(plan: &Plan, st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    st.validate(plan)?;
    opening_charges_unchecked(plan, st)
}
/// Merge by physical Merkle digest; relabelling geometry cannot buy a budget.
pub fn check_opening_budget(charges: &[(Root, usize)]) -> Result<(), Error> {
    let mut counts: HashMap<[u8; 32], (usize, bool, usize)> = HashMap::new();
    for (root, charge) in charges {
        pcs::geometry(root).map_err(|_| Error::Root)?;
        let entry =
            counts
                .entry(root.commitment.root)
                .or_insert((root.variables, root.commitment.hide, 0));
        if entry.0 != root.variables || entry.1 != root.commitment.hide {
            return Err(Error::Root);
        }
        entry.2 = entry.2.checked_add(*charge).ok_or(Error::Budget)?;
        if entry.2 > pcs::MAX_NATIVE_OPENINGS {
            return Err(Error::Budget);
        }
    }
    Ok(())
}
fn bind_root(t: &mut Transcript, r: &Root) {
    t.absorb_bytes(&(r.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(r.commitment.hide)]);
    t.absorb_bytes(&r.commitment.root);
}
/// Reconstruct a private aggregate zero relation. The expected plan is supplied
/// by the verifier; a parsed plan digest is never authority for a read schedule.
pub fn parameters(
    plan: &Plan,
    st: &Statement,
    batch: usize,
) -> Result<(Vec<Root>, Vec<Functional>, Transcript), Error> {
    st.validate(plan)?;
    let range = range(plan, batch)?;
    let mut t = Transcript::new(DOMAIN);
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    t.absorb_bytes(&st.plan_sha256);
    for n in [
        plan.table_len,
        plan.leaves.len(),
        batch,
        batch_count(plan)?,
        range.start,
        range.end,
    ] {
        t.absorb_bytes(&(n as u64).to_le_bytes());
    }
    // Fix ALL roots before EVERY batch's challenge, including later batches.
    bind_root(&mut t, &st.table);
    for root in &st.leaves {
        bind_root(&mut t, root);
    }
    let n = plan.leaves[range.clone()]
        .iter()
        .map(|l| l.cells.len())
        .sum::<usize>()
        + usize::from(batch == 0 && plan.zero.is_some());
    let variables = n.max(2).next_power_of_two().trailing_zeros() as usize;
    t.absorb_bytes(&(n as u64).to_le_bytes());
    t.absorb_bytes(&(variables as u64).to_le_bytes());
    let point = (0..variables)
        .map(|_| challenge_goldilocks2(&mut t))
        .collect::<Vec<_>>();
    let weights = eq_weights(&point);
    let mut source = vec![E::zero(); plan.table_len];
    let mut offset = 0;
    if batch == 0 {
        if let Some(index) = plan.zero {
            source[index] += weights[offset];
            offset += 1;
        }
    }
    let mut forms = Vec::with_capacity(range.len() + 1);
    let mut roots = vec![st.table.clone()];
    for (leaf, root) in plan.leaves[range.clone()].iter().zip(&st.leaves[range]) {
        let mut target = vec![E::zero(); leaf.local_len];
        for cell in &leaf.cells {
            let coefficient = weights[offset];
            offset += 1;
            source[cell.table] += coefficient;
            target[cell.local] -= coefficient;
        }
        forms.push(pcs::coefficient_functional(root, &target).map_err(|_| Error::Root)?);
        roots.push(root.clone());
    }
    if offset != n {
        return Err(Error::Shape);
    }
    forms.insert(
        0,
        pcs::coefficient_functional(&st.table, &source).map_err(|_| Error::Root)?,
    );
    Ok((roots, forms, t))
}
pub fn verify(plan: &Plan, st: &Statement, p: &Proof) -> Result<(), Error> {
    st.validate(plan)?;
    if p.joins.len() != batch_count(plan)? {
        return Err(Error::Shape);
    }
    for (batch, proof) in p.joins.iter().enumerate() {
        let (roots, forms, mut t) = parameters(plan, st, batch)?;
        pcs::verify(&roots, &forms, E::zero(), OPEN_CONTEXT, proof, &mut t)
            .map_err(|_| Error::Opening)?;
    }
    Ok(())
}
/// Host fixture consistency only; this neither produces nor verifies a proof.
pub fn check_values(plan: &Plan, table: &[B], leaves: &[Vec<B>]) -> Result<(), Error> {
    plan.validate()?;
    if table.len() != plan.table_len || leaves.len() != plan.leaves.len() {
        return Err(Error::Shape);
    }
    if plan.zero.is_some_and(|i| !table[i].is_zero()) {
        return Err(Error::Claim);
    }
    for (leaf, values) in plan.leaves.iter().zip(leaves) {
        if values.len() != leaf.local_len {
            return Err(Error::Shape);
        }
        for cell in &leaf.cells {
            if values[cell.local] != table[cell.table] {
                return Err(Error::Claim);
            }
        }
    }
    Ok(())
}
fn root_put(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn blob<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PGWJST01".to_vec();
    wire::put_arr32(&mut out, &st.plan_sha256);
    root_put(&mut out, &st.table);
    wire::put_len(&mut out, st.leaves.len());
    for root in &st.leaves {
        root_put(&mut out, root);
    }
    wire::put_bytes(&mut out, &st.context);
    out
}
pub fn statement_from_bytes(plan: &Plan, data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PGWJST01" {
        return Err(WireError::BadFraming);
    }
    let plan_sha256 = r.arr32()?;
    let read_root = |r: &mut Reader<'_>| -> Result<Root, WireError> {
        let variables = r.usize()?;
        let hide = r.bool()?;
        let root = r.arr32()?;
        Ok(Root {
            variables,
            commitment: LigeroCommitment::with_hiding(root, hide),
        })
    };
    let table = read_root(&mut r)?;
    let n = r.read_len()?;
    if n != plan.leaves.len() || n > MAX_LEAVES || n > r.remaining() / 41 {
        return Err(WireError::BadLength);
    }
    let leaves = (0..n)
        .map(|_| read_root(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let context = blob(&mut r, MAX_CONTEXT)?.to_vec();
    r.finish()?;
    let st = Statement {
        plan_sha256,
        table,
        leaves,
        context,
    };
    st.validate(plan).map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = b"PGWJPR01".to_vec();
    wire::put_len(&mut out, p.joins.len());
    for join in &p.joins {
        wire::put_bytes(&mut out, &crate::adamw_pcs_wire::joint_to_bytes(join));
    }
    out
}
pub fn proof_from_bytes(plan: &Plan, data: &[u8]) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PGWJPR01" {
        return Err(WireError::BadFraming);
    }
    let n = r.read_len()?;
    if n != batch_count(plan).map_err(|_| WireError::NonCanonical)? {
        return Err(WireError::BadLength);
    }
    let joins = (0..n)
        .map(|batch| {
            let roots = 1 + range(plan, batch)
                .map_err(|_| WireError::NonCanonical)?
                .len();
            crate::adamw_pcs_wire::joint_from_bytes(
                blob(&mut r, crate::adamw_pcs_wire::MAX_PACKET_BYTES)?,
                roots,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    r.finish()?;
    Ok(Proof { joins })
}
/// Exact roots demanded by the approved statement; useful for live producer
/// checks without exposing any committed private word.
pub fn same_statement_roots(st: &Statement, table: &Root, leaves: &[Root]) -> bool {
    same(&st.table, table)
        && st.leaves.len() == leaves.len()
        && st.leaves.iter().zip(leaves).all(|(a, b)| same(a, b))
}
pub fn opening_context() -> &'static [u8] {
    OPEN_CONTEXT
}

#[cfg(test)]
mod tests {
    //! These inspect canonical plans and linear forms, not proof soundness.
    use super::*;
    use crate::goldilocks::lift;
    fn root(tag: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([tag; 32], true),
        }
    }
    fn fixture(n: usize) -> (Plan, Statement, Vec<B>, Vec<Vec<B>>) {
        let table = (0..MAX_TABLE_WORDS.min(2 * n + 3))
            .map(|i| B::from(i as u64))
            .collect::<Vec<_>>();
        let leaves = (0..n)
            .map(|i| Leaf {
                role: format!("chunk-{i}"),
                local_len: 4,
                cells: vec![
                    Cell {
                        local: 0,
                        table: 2 * i + 1,
                    },
                    Cell {
                        local: 3,
                        table: 2 * i + 2,
                    },
                ],
            })
            .collect::<Vec<_>>();
        let plan = Plan {
            table_len: table.len(),
            zero: Some(0),
            leaves,
        };
        let values = (0..n)
            .map(|i| {
                vec![
                    table[2 * i + 1],
                    B::from(900u64),
                    B::from(901u64),
                    table[2 * i + 2],
                ]
            })
            .collect::<Vec<_>>();
        let st = Statement::new(
            &plan,
            root(1),
            (0..n).map(|i| root(i as u8 + 2)).collect(),
            b"canonical indexed join fixture".to_vec(),
        )
        .unwrap();
        (plan, st, table, values)
    }
    fn evaluate(form: &Functional, values: &[B]) -> E {
        assert_eq!(form.row.len(), 2);
        assert!(form.row[1].is_zero());
        form.row[0]
            * form
                .column
                .iter()
                .zip(values)
                .map(|(c, v)| *c * lift(*v))
                .sum::<E>()
    }
    #[test]
    fn indexed_forms_join_selected_positions_without_exposing_other_cells() {
        let (plan, st, table, values) = fixture(36);
        check_values(&plan, &table, &values).unwrap();
        assert_eq!(batch_count(&plan).unwrap(), 2);
        for batch in 0..2 {
            let (_, forms, _) = parameters(&plan, &st, batch).unwrap();
            let r = range(&plan, batch).unwrap();
            let sum = evaluate(&forms[0], &table)
                + forms[1..]
                    .iter()
                    .zip(&values[r.clone()])
                    .map(|(f, v)| evaluate(f, v))
                    .sum::<E>();
            assert!(sum.is_zero());
            for (offset, leaf) in plan.leaves[r.clone()].iter().enumerate() {
                for cell in &leaf.cells {
                    let mut changed = values[r.start + offset].clone();
                    changed[cell.local] += B::one();
                    let delta = evaluate(&forms[1 + offset], &changed)
                        - evaluate(&forms[1 + offset], &values[r.start + offset]);
                    assert!(!delta.is_zero());
                }
            }
        }
        let mut changed = values.clone();
        changed[0][1] += B::one();
        check_values(&plan, &table, &changed).unwrap(); // intentionally unselected
        changed[0][0] += B::one();
        assert_eq!(check_values(&plan, &table, &changed), Err(Error::Claim));
        let mut bad_zero = table.clone();
        bad_zero[0] = B::one();
        assert_eq!(check_values(&plan, &bad_zero, &values), Err(Error::Claim));
    }
    #[test]
    fn public_map_roles_context_and_every_later_root_bind_before_queries() {
        let (plan, st, _, _) = fixture(36);
        let (_, base, _) = parameters(&plan, &st, 0).unwrap();
        let mut changed = st.clone();
        changed.context.push(1);
        assert_ne!(parameters(&plan, &changed, 0).unwrap().1, base);
        let mut later = st.clone();
        later.leaves[35] = root(120);
        assert_ne!(parameters(&plan, &later, 0).unwrap().1, base);
        let mut map = plan.clone();
        map.leaves[35].cells[0].table += 1;
        assert_ne!(plan_digest(&plan).unwrap(), plan_digest(&map).unwrap());
        assert_eq!(st.validate(&map), Err(Error::Plan));
        map = plan.clone();
        map.leaves[0].role.push('x');
        assert_ne!(plan_digest(&plan).unwrap(), plan_digest(&map).unwrap());
        map = plan.clone();
        map.zero = None;
        assert_ne!(plan_digest(&plan).unwrap(), plan_digest(&map).unwrap());
    }
    #[test]
    fn physical_root_census_includes_all_batches_and_external_consumers() {
        let (plan, st, _, _) = fixture(36);
        let mut charges = opening_charges(&plan, &st).unwrap();
        assert_eq!(charges[0].1, 2);
        charges.push((st.table.clone(), 3));
        check_opening_budget(&charges).unwrap();
        charges.push((st.table.clone(), 1));
        assert_eq!(check_opening_budget(&charges), Err(Error::Budget));
        let (plan, st, _, _) = fixture(94);
        let mut charges = opening_charges(&plan, &st).unwrap();
        assert_eq!(charges[0].1, 4);
        charges.push((st.table.clone(), 2));
        assert_eq!(check_opening_budget(&charges), Err(Error::Budget));
        let mut aliases = st.clone();
        aliases.leaves[0] = aliases.table.clone();
        assert_eq!(aliases.validate(&plan), Err(Error::Root));
        let mut aliases = st;
        aliases.leaves[1] = aliases.leaves[0].clone();
        assert_eq!(aliases.validate(&plan), Err(Error::Root));
    }
    #[test]
    fn first_row_bounds_maps_and_codecs_fail_closed() {
        let (plan, st, _, _) = fixture(2);
        let bytes = statement_to_bytes(&st);
        assert_eq!(
            statement_to_bytes(&statement_from_bytes(&plan, &bytes).unwrap()),
            bytes
        );
        let mut trailing = bytes;
        trailing.push(0);
        assert!(statement_from_bytes(&plan, &trailing).is_err());
        let mut bad = plan.clone();
        bad.table_len = MAX_TABLE_WORDS + 1;
        assert!(bad.validate().is_err());
        bad = plan.clone();
        bad.leaves[0].local_len = MAX_LOCAL_WORDS + 1;
        assert!(bad.validate().is_err());
        bad = plan.clone();
        bad.leaves[0].cells[1].local = bad.leaves[0].cells[0].local;
        assert_eq!(bad.validate(), Err(Error::Position));
        bad = plan.clone();
        bad.leaves[0].cells[0].table = bad.table_len;
        assert_eq!(bad.validate(), Err(Error::Position));
        let mut hidden = st.clone();
        hidden.table.commitment.hide = false;
        assert_eq!(hidden.validate(&plan), Err(Error::Root));
        let mut geometry = st;
        geometry.table.variables += 1;
        assert_eq!(geometry.validate(&plan), Err(Error::Root));
        assert!(proof_from_bytes(&plan, b"PGWJPR01\0\0\0\0").is_err());
        let mut p = Plan {
            table_len: 1044,
            zero: None,
            leaves: vec![Leaf {
                role: "optimizer-output".into(),
                local_len: 116,
                cells: (0..116)
                    .map(|i| Cell {
                        local: i,
                        table: 928 + i,
                    })
                    .collect(),
            }],
        };
        p.validate().unwrap();
        p.leaves[0].cells[115].table = 1044;
        assert!(p.validate().is_err());
    }
}
