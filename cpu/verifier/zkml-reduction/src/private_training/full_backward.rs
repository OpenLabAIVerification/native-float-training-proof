//! Complete116-output per-operation FP32 backward on authenticated CPU leaves.
//!
//! The two bounded source conversions are proved once. Every arithmetic node
//! belongs to a canonical bounded local packet; private indexed PCS projection
//! joins authenticate all local input/output words against one global table.
//! This is the declared provisional FIELD-forward/FP32-backward recipe, not a
//! stock GPU execution claim or an unconditional native PCS/ZK theorem.
use super::{
    argument, argument_root_policy, arithmetic, fp32_backward, fp32_full_layout as layout,
    global_word_join as join, numerical_gradient, step, step_circuit,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_CONTEXT: usize = 1024;
pub const MAX_STATEMENT_BYTES: usize =
    step::MAX_STATEMENT_BYTES + MAX_CONTEXT + (layout::MAX_PARTS + 14) * 41 + 256;
pub const MAX_PROOF_BYTES: usize = (layout::MAX_PARTS + numerical_gradient::CONVERSION_PARTS)
    * argument::MAX_PROOF_BYTES
    + 3 * join::MAX_PROOF_BYTES
    + 1024;
#[derive(Clone)]
pub struct Statement {
    pub profile: step_circuit::Profile,
    pub anchor: Root,
    pub raw_inputs: Root,
    /// Index0 is canonical raw+0; graph node i occupies table index i+1.
    pub table: Root,
    pub local_ports: Vec<Root>,
    /// Canonical11 raw-binary32 gradient tensors; tied embeddings appear once.
    pub gradients: Vec<Root>,
    pub context: Vec<u8>,
    pub recipe_sha256: [u8; 32],
}
#[derive(Clone)]
pub struct Proof {
    pub conversion: Vec<argument::Proof>,
    pub parts: Vec<argument::Proof>,
    pub input_join: join::Proof,
    pub parts_join: join::Proof,
    pub output_join: join::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Recipe,
    Layout,
    Context,
    Root,
    Conversion,
    Part,
    Join,
    Composition,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinKind {
    Input,
    Parts,
    Outputs,
}
pub struct Approved {
    pub recipe: fp32_backward::Recipe,
    pub layout: layout::Layout,
    pub sources: Vec<crate::adamw_ssa::native_numeric::SourceProfile>,
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        let recipe = fp32_backward::build(&self.profile).map_err(|_| Error::Profile)?;
        let l = layout::plan(&recipe).map_err(|_| Error::Layout)?;
        if recipe.digest().map_err(|_| Error::Recipe)? != self.recipe_sha256 {
            return Err(Error::Recipe);
        }
        if self.context.is_empty() || self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        if self.local_ports.len() != l.parts.len() || self.gradients.len() != 11 {
            return Err(Error::Layout);
        }
        let mut seen = HashSet::new();
        for r in [&self.anchor, &self.raw_inputs, &self.table]
            .into_iter()
            .chain(&self.local_ports)
            .chain(&self.gradients)
        {
            if r.variables != pcs::MIN_VARIABLES
                || pcs::geometry(r).is_err()
                || !seen.insert(r.commitment.root)
            {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
pub fn approved(st: &Statement) -> Result<Approved, Error> {
    st.validate()?;
    let recipe = fp32_backward::build(&st.profile).map_err(|_| Error::Profile)?;
    let sources = numerical_gradient::source_profiles(&recipe).map_err(|_| Error::Recipe)?;
    let layout = layout::plan(&recipe).map_err(|_| Error::Layout)?;
    Ok(Approved {
        recipe,
        layout,
        sources,
    })
}
fn context(st: &Statement, domain: &[u8], index: usize) -> Result<Vec<u8>, Error> {
    let a = approved(st)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-CPU-FULL-FP32-BACKWARD-v1\0");
    h.update((domain.len() as u64).to_le_bytes());
    h.update(domain);
    h.update((index as u64).to_le_bytes());
    h.update(statement_to_bytes(st));
    h.update(a.layout.digest());
    Ok(h.finalize().to_vec())
}
pub fn conversion_context(st: &Statement, index: usize) -> Result<Vec<u8>, Error> {
    if index >= numerical_gradient::CONVERSION_PARTS {
        return Err(Error::Conversion);
    }
    context(st, b"source-conversion", index)
}
pub fn part_context(st: &Statement, index: usize) -> Result<Vec<u8>, Error> {
    if index >= st.local_ports.len() {
        return Err(Error::Part);
    }
    context(st, b"arithmetic-part", index)
}
pub fn conversion_targets(st: &Statement) -> Vec<Root> {
    vec![st.anchor.clone(), st.raw_inputs.clone()]
}
pub fn part_targets(st: &Statement, index: usize) -> Result<Vec<Root>, Error> {
    Ok(vec![st.local_ports.get(index).ok_or(Error::Part)?.clone()])
}
/// Every arithmetic packet's approved external endpoints, in conversion/part
/// order. The enclosing chain can inventory these without loading all packets.
pub fn argument_targets(st: &Statement) -> Result<Vec<Vec<Root>>, Error> {
    st.validate()?;
    let mut targets = (0..numerical_gradient::CONVERSION_PARTS)
        .map(|_| conversion_targets(st))
        .collect::<Vec<_>>();
    for i in 0..st.local_ports.len() {
        targets.push(part_targets(st, i)?);
    }
    Ok(targets)
}
/// Rebuild all public word projections. No map supplied by the proof packet is
/// accepted as numerical authority.
pub fn join(st: &Statement, kind: JoinKind) -> Result<(join::Plan, join::Statement), Error> {
    let a = approved(st)?;
    let (zero, leaves, roots, domain) = match kind {
        JoinKind::Input => (
            Some(0),
            vec![join::Leaf {
                role: "raw-forward-inputs".into(),
                local_len: a.layout.source_words,
                cells: (0..a.layout.source_words)
                    .map(|i| join::Cell {
                        local: i,
                        table: i + 1,
                    })
                    .collect(),
            }],
            vec![st.raw_inputs.clone()],
            b"input-join".as_slice(),
        ),
        JoinKind::Parts => (
            None,
            a.layout
                .parts
                .iter()
                .enumerate()
                .map(|(index, p)| join::Leaf {
                    role: format!("fp32-part-{index:03}"),
                    local_len: p.read_ids.len(),
                    cells: p
                        .read_ids
                        .iter()
                        .enumerate()
                        .map(|(local, &table)| join::Cell { local, table })
                        .collect(),
                })
                .collect(),
            st.local_ports.clone(),
            b"parts-join".as_slice(),
        ),
        JoinKind::Outputs => (
            None,
            a.layout
                .gradient_reads
                .iter()
                .zip(&a.recipe.gradients)
                .map(|(ids, g)| join::Leaf {
                    role: g.name.clone(),
                    local_len: g.len,
                    cells: ids
                        .iter()
                        .enumerate()
                        .map(|(local, &table)| join::Cell { local, table })
                        .collect(),
                })
                .collect(),
            st.gradients.clone(),
            b"outputs-join".as_slice(),
        ),
    };
    let plan = join::Plan {
        table_len: a.layout.graph_nodes + 1,
        zero,
        leaves,
    };
    let statement = join::Statement::new(&plan, st.table.clone(), roots, context(st, domain, 0)?)
        .map_err(|_| Error::Join)?;
    Ok((plan, statement))
}
pub fn join_charges(st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    let mut out = Vec::new();
    for kind in [JoinKind::Input, JoinKind::Parts, JoinKind::Outputs] {
        let (plan, statement) = join(st, kind)?;
        out.extend(join::opening_charges(&plan, &statement).map_err(|_| Error::Join)?);
    }
    join::check_opening_budget(&out).map_err(|_| Error::Composition)?;
    Ok(out)
}
pub fn verify_conversion(st: &Statement, index: usize, p: &argument::Proof) -> Result<(), Error> {
    let a = approved(st)?;
    let (c, groups) =
        numerical_gradient::conversion_circuit(&a.sources, &vec![0; 352], &vec![0; 352], index)
            .map_err(|_| Error::Conversion)?;
    argument::verify(
        &c.program,
        &groups,
        &conversion_targets(st),
        &conversion_context(st, index)?,
        p,
    )
    .map_err(|_| Error::Conversion)
}
pub fn verify_part(st: &Statement, index: usize, p: &argument::Proof) -> Result<(), Error> {
    let a = approved(st)?;
    let words = a
        .recipe
        .graph
        .eval(&vec![0; 352])
        .map_err(|_| Error::Recipe)?;
    let (c, groups) = layout::compile_part(&a.layout, index, &words).map_err(|_| Error::Part)?;
    argument::verify(
        &c.program,
        &groups,
        &part_targets(st, index)?,
        &part_context(st, index)?,
        p,
    )
    .map_err(|_| Error::Part)
}
pub fn verify_join(st: &Statement, kind: JoinKind, p: &join::Proof) -> Result<(), Error> {
    let (plan, statement) = join(st, kind)?;
    join::verify(&plan, &statement, p).map_err(|_| Error::Join)
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    st.validate()?;
    if p.conversion.len() != numerical_gradient::CONVERSION_PARTS
        || p.parts.len() != st.local_ports.len()
    {
        return Err(Error::Layout);
    }
    let targets = argument_targets(st)?;
    let packets = p
        .conversion
        .iter()
        .chain(&p.parts)
        .zip(&targets)
        .map(|(proof, roots)| (proof, roots.as_slice()))
        .collect::<Vec<_>>();
    argument_root_policy::validate_composition_with_charges(&packets, &join_charges(st)?)
        .map_err(|_| Error::Composition)?;
    for (index, proof) in p.conversion.iter().enumerate() {
        verify_conversion(st, index, proof)?;
    }
    for (index, proof) in p.parts.iter().enumerate() {
        verify_part(st, index, proof)?;
    }
    verify_join(st, JoinKind::Input, &p.input_join)?;
    verify_join(st, JoinKind::Parts, &p.parts_join)?;
    verify_join(st, JoinKind::Outputs, &p.output_join)
}
fn profile_bytes(p: &step_circuit::Profile) -> Vec<u8> {
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([0; 32], true),
    };
    step::statement_to_bytes(&step::Statement {
        profile: p.clone(),
        context: vec![],
        roots: vec![root; 24],
    })
}
fn root_put(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn root_get(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    Ok(Root {
        variables,
        commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
    })
}
fn blob<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PFBWST01".to_vec();
    wire::put_bytes(&mut out, &profile_bytes(&st.profile));
    for root in [&st.anchor, &st.raw_inputs, &st.table] {
        root_put(&mut out, root);
    }
    wire::put_len(&mut out, st.local_ports.len());
    for root in &st.local_ports {
        root_put(&mut out, root);
    }
    wire::put_len(&mut out, st.gradients.len());
    for root in &st.gradients {
        root_put(&mut out, root);
    }
    wire::put_bytes(&mut out, &st.context);
    wire::put_arr32(&mut out, &st.recipe_sha256);
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PFBWST01" {
        return Err(WireError::BadFraming);
    }
    let image = blob(&mut r, step::MAX_STATEMENT_BYTES)?;
    let embedded = step::statement_from_bytes(image)?;
    if image != profile_bytes(&embedded.profile) {
        return Err(WireError::NonCanonical);
    }
    let anchor = root_get(&mut r)?;
    let raw_inputs = root_get(&mut r)?;
    let table = root_get(&mut r)?;
    let count = r.read_len()?;
    if count == 0 || count > layout::MAX_PARTS || count > r.remaining() / 41 {
        return Err(WireError::BadLength);
    }
    let local_ports = (0..count)
        .map(|_| root_get(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    if r.read_len()? != 11 {
        return Err(WireError::BadLength);
    }
    let gradients = (0..11)
        .map(|_| root_get(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let context = blob(&mut r, MAX_CONTEXT)?.to_vec();
    let recipe_sha256 = r.arr32()?;
    r.finish()?;
    let st = Statement {
        profile: embedded.profile,
        anchor,
        raw_inputs,
        table,
        local_ports,
        gradients,
        context,
        recipe_sha256,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
/// Convenience only: large runs should save individual packets and verify them
/// sequentially, rather than duplicate their buffers in one aggregate encoding.
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = b"PFBWPR01".to_vec();
    for packets in [&p.conversion, &p.parts] {
        wire::put_len(&mut out, packets.len());
        for proof in packets {
            wire::put_bytes(&mut out, &argument::proof_to_bytes(proof));
        }
    }
    for proof in [&p.input_join, &p.parts_join, &p.output_join] {
        wire::put_bytes(&mut out, &join::proof_to_bytes(proof));
    }
    out
}
pub fn proof_from_bytes(st: &Statement, data: &[u8]) -> Result<Proof, WireError> {
    st.validate().map_err(|_| WireError::NonCanonical)?;
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PFBWPR01" {
        return Err(WireError::BadFraming);
    }
    let mut read_packets = |expected: usize| -> Result<Vec<argument::Proof>, WireError> {
        if r.read_len()? != expected {
            return Err(WireError::BadLength);
        }
        (0..expected)
            .map(|_| argument::proof_from_bytes(blob(&mut r, argument::MAX_PROOF_BYTES)?))
            .collect()
    };
    let conversion = read_packets(numerical_gradient::CONVERSION_PARTS)?;
    let parts = read_packets(st.local_ports.len())?;
    let mut proofs = Vec::new();
    for kind in [JoinKind::Input, JoinKind::Parts, JoinKind::Outputs] {
        let (plan, _) = join(st, kind).map_err(|_| WireError::NonCanonical)?;
        proofs.push(join::proof_from_bytes(
            &plan,
            blob(&mut r, join::MAX_PROOF_BYTES)?,
        )?);
    }
    r.finish()?;
    let output_join = proofs.pop().unwrap();
    let parts_join = proofs.pop().unwrap();
    let input_join = proofs.pop().unwrap();
    Ok(Proof {
        conversion,
        parts,
        input_join,
        parts_join,
        output_join,
    })
}
