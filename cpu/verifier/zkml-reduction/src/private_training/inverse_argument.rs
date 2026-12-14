//! Complete generic arithmetic argument under explicit committed-inverse lookups.
use super::{argument as old_argument, step_layout as layout};
use crate::{
    adamw::adamw_committed_inverse_logup as lookup,
    adamw::adamw_committed_inverse_wire_logup as wiring,
    adamw_native_private_pcs::{self as pcs, Root},
    adamw_pcs_wire::PcsEncoding,
    adamw_ssa::Program,
    adamw_ssa_gkr as kernel,
    goldilocks::Goldilocks2 as E,
    transcript::Transcript,
};
use ark_ff::Zero;
use old_argument::{
    Error, all_targets, approved_groups, byte_statement, chunk_context, port_statement,
    program_chunks, wire_statement,
};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};
#[derive(Clone)]
pub struct ArithmeticChunk {
    pub statement: kernel::Statement,
    pub arithmetic: kernel::Proof,
    pub wire_reads: wiring::Proof,
}
#[derive(Clone)]
pub struct Proof {
    pub arithmetic_statement: kernel::Statement,
    pub arithmetic: kernel::Proof,
    pub wire_reads: wiring::Proof,
    pub extra: Vec<ArithmeticChunk>,
    pub ports: Root,
    pub port_reads: wiring::Proof,
    pub joins: Vec<pcs::Proof>,
    pub byte_queries: Option<Root>,
    pub bytes: Option<lookup::Proof>,
}
pub fn verify(
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    context: &[u8],
    p: &Proof,
) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend = pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle)
        .map_err(|_| Error::Commitment)?;
    verify_with_backend(program, groups, targets, context, p, &mut backend)?;
    backend.finish().map_err(|_| Error::Commitment)
}
pub fn verify_with_backend(
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    context: &[u8],
    p: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let chunks = program_chunks(program)?;
    if targets.len() != groups.len() || p.extra.len() + 1 != chunks.len() {
        return Err(Error::Shape);
    }
    if p.bytes.is_some() != p.byte_queries.is_some()
        || p.bytes.is_some() != !program.byte_queries.is_empty()
    {
        return Err(Error::Bytes);
    }
    let groups = approved_groups(program, groups)?;
    let l = layout::plan(program.wires, &groups).map_err(|_| Error::Ports)?;
    let target_roots = all_targets(targets, p.byte_queries.as_ref());
    validate_inventory(p, targets).map_err(|_| Error::Commitment)?;
    if p.joins.len() != layout::batch_count(&l).map_err(|_| Error::Shape)? {
        return Err(Error::Shape);
    }
    let external_groups = &groups[..targets.len()];
    for (index, part) in chunks.iter().enumerate() {
        let (st, arithmetic, reads) = if index == 0 {
            (&p.arithmetic_statement, &p.arithmetic, &p.wire_reads)
        } else {
            let a = &p.extra[index - 1];
            (&a.statement, &a.arithmetic, &a.wire_reads)
        };
        if st.context != chunk_context(program, external_groups, context, index)?
            || !kernel::same_root(&st.witness, &p.arithmetic_statement.witness)
        {
            return Err(Error::Context);
        }
        if index == 0 {
            kernel::verify_with_backend(part, st, arithmetic, backend)
        } else {
            kernel::verify_shared_witness_with_backend(part, st, arithmetic, backend)
        }
        .map_err(|_| Error::Kernel)?;
        wiring::verify_with_backend(
            &wire_statement(program, part, &l, st, &p.ports)?,
            reads,
            backend,
        )
        .map_err(|_| Error::Wiring)?;
    }
    wiring::verify_with_backend(
        &port_statement(program, &l, &p.arithmetic_statement, &p.ports)?,
        &p.port_reads,
        backend,
    )
    .map_err(|_| Error::Ports)?;
    for (batch, join) in p.joins.iter().enumerate() {
        let mut tr = Transcript::new(old_argument::BOUNDARY_DOMAIN);
        let (z, k) = layout::bind_and_challenges(
            &l,
            &p.ports,
            &target_roots,
            program.digest(),
            context,
            batch,
            &mut tr,
        )
        .map_err(|_| Error::Shape)?;
        let (roots, forms) = layout::joint_forms(&l, &p.ports, &target_roots, batch, &z, k)
            .map_err(|_| Error::Shape)?;
        backend
            .verify(
                &roots,
                &forms,
                E::zero(),
                b"private-training-gkr-boundary-equality",
                join,
                &mut tr,
            )
            .map_err(|_| Error::Join)?;
    }
    if let (Some(root), Some(proof)) = (&p.byte_queries, &p.bytes) {
        lookup::verify_with_backend(
            &byte_statement(program, &l, &p.arithmetic_statement, &p.ports, root)?,
            proof,
            backend,
        )
        .map_err(|_| Error::Bytes)?;
    }
    Ok(())
}
/// Newly allocated tensor roots, excluding externally approved endpoint roots.
pub fn helper_roots(p: &Proof) -> Result<Vec<&Root>, Error> {
    if p.extra.len() >= old_argument::MAX_CHUNKS || p.bytes.is_some() != p.byte_queries.is_some() {
        return Err(Error::Shape);
    }
    let mut roots = vec![
        &p.arithmetic_statement.witness,
        &p.arithmetic_statement.operands,
        &p.ports,
    ];
    if let Some(root) = &p.byte_queries {
        roots.push(root)
    }
    for k in [&p.arithmetic.linear, &p.arithmetic.mul] {
        roots.push(&k.algebra);
        roots.push(&k.additive)
    }
    fn wiring<'a>(p: &'a wiring::Proof, out: &mut Vec<&'a Root>) {
        for r in [&p.query, &p.table] {
            out.push(&r.inverse);
            out.push(&r.mask)
        }
    }
    wiring(&p.wire_reads, &mut roots);
    wiring(&p.port_reads, &mut roots);
    for chunk in &p.extra {
        if !kernel::same_root(&chunk.statement.witness, &p.arithmetic_statement.witness)
            || chunk.statement.wires != p.arithmetic_statement.wires
            || !chunk.arithmetic.constant.responses.is_empty()
        {
            return Err(Error::Shape);
        }
        roots.push(&chunk.statement.operands);
        for k in [&chunk.arithmetic.linear, &chunk.arithmetic.mul] {
            roots.push(&k.algebra);
            roots.push(&k.additive)
        }
        wiring(&chunk.wire_reads, &mut roots);
    }
    if let Some(b) = &p.bytes {
        roots.extend([&b.multiplicities, &b.inverses, &b.mask]);
    }
    Ok(roots)
}
pub fn native_openings(p: &Proof) -> Vec<&pcs::Proof> {
    fn kernel<'a>(p: &'a kernel::Proof, out: &mut Vec<&'a pcs::Proof>) {
        if !p.constant.responses.is_empty() {
            out.push(&p.constant)
        }
        for k in [&p.linear, &p.mul] {
            out.push(&k.mask_sum_open);
            out.push(&k.terminal_open)
        }
    }
    fn wiring<'a>(p: &'a wiring::Proof, out: &mut Vec<&'a pcs::Proof>) {
        for r in [&p.query, &p.table] {
            out.push(&r.mask_open);
            out.push(&r.terminal_open)
        }
        out.push(&p.balance_open)
    }
    let mut out = Vec::new();
    kernel(&p.arithmetic, &mut out);
    wiring(&p.wire_reads, &mut out);
    for c in &p.extra {
        kernel(&c.arithmetic, &mut out);
        wiring(&c.wire_reads, &mut out)
    }
    wiring(&p.port_reads, &mut out);
    out.extend(p.joins.iter());
    if let Some(b) = &p.bytes {
        out.extend([&b.mask_sum_open, &b.terminal_open, &b.balance_open]);
    }
    out
}
pub fn validate_inventory(p: &Proof, targets: &[Root]) -> Result<(), Error> {
    if targets.is_empty()
        || targets.len() + usize::from(p.byte_queries.is_some()) > layout::MAX_ROLES
    {
        return Err(Error::Shape);
    }
    let mut seen = HashSet::new();
    for root in targets.iter().chain(helper_roots(p)?) {
        pcs::geometry(root).map_err(|_| Error::Commitment)?;
        if root.commitment.root == [0; 32] || !seen.insert(root.commitment.root) {
            return Err(Error::Commitment);
        }
    }
    // Response mask/code-blinder trees are physical allocations too, globally disjoint.
    for open in native_openings(p) {
        for r in &open.responses {
            for h in [r.mask_root, r.code_blind_root] {
                if h == [0; 32] || !seen.insert(h) {
                    return Err(Error::Commitment);
                }
            }
        }
    }
    Ok(())
}
fn magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    match encoding {
        PcsEncoding::LegacyV3 => b"PTRNCI01",
        PcsEncoding::CompactV4 => b"PTRNCI04",
    }
}
fn take<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
/// Encode the same data values by appending once into the caller's destination.
/// Existing destination bytes are preserved. This is a trusted-value encoder;
/// parsing/verification still enforce canonical shapes and approved relations.
pub fn append_to(out: &mut Vec<u8>, p: &Proof, encoding: PcsEncoding) {
    out.extend_from_slice(magic(encoding));
    old_argument::put_arithmetic(out, &p.arithmetic_statement, &p.arithmetic, encoding);
    wire::put_bytes(out, &wiring::to_bytes(&p.wire_reads, encoding));
    wire::put_len(out, p.extra.len());
    for c in &p.extra {
        old_argument::put_arithmetic(out, &c.statement, &c.arithmetic, encoding);
        wire::put_bytes(out, &wiring::to_bytes(&c.wire_reads, encoding));
    }
    old_argument::put_root(out, &p.ports);
    wire::put_bytes(out, &wiring::to_bytes(&p.port_reads, encoding));
    wire::put_len(out, p.joins.len());
    for join in &p.joins {
        crate::adamw_logup_gkr::put_joint_with_pcs_encoding(out, join, encoding)
    }
    wire::put_bool(out, p.byte_queries.is_some());
    if let (Some(root), Some(bytes)) = (&p.byte_queries, &p.bytes) {
        old_argument::put_root(out, root);
        wire::put_usize(
            out,
            p.bytes
                .as_ref()
                .map(|b| 1usize << b.sumcheck.rounds.len())
                .unwrap_or(0),
        );
        wire::put_bytes(out, &lookup::to_bytes(bytes, encoding))
    }
}
pub fn to_bytes(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    append_to(&mut out, p, encoding);
    out
}

pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    let mut size = crate::adamw_logup_gkr::LegacyBudget::new(66, usize::MAX)?;
    size.add(old_argument::arithmetic_legacy_encoded_len(
        &p.arithmetic_statement,
        &p.arithmetic,
    )?)?;
    size.add(8 + wiring::legacy_encoded_len(&p.wire_reads)?)?;
    for c in &p.extra {
        size.add(old_argument::arithmetic_legacy_encoded_len(
            &c.statement,
            &c.arithmetic,
        )?)?;
        size.add(8 + wiring::legacy_encoded_len(&c.wire_reads)?)?
    }
    size.add(8 + wiring::legacy_encoded_len(&p.port_reads)?)?;
    for j in &p.joins {
        size.add(8 + crate::adamw_pcs_wire::joint_legacy_encoded_len(j)?)?
    }
    if let (Some(_), Some(bytes)) = (&p.byte_queries, &p.bytes) {
        size.add(57 + lookup::legacy_encoded_len(bytes)?)?
    }
    Ok(size.total())
}
pub fn from_bytes(bytes: &[u8], encoding: PcsEncoding) -> Result<Proof, WireError> {
    if bytes.len() > old_argument::MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != magic(encoding) {
        return Err(WireError::BadFraming);
    }
    let (arithmetic_statement, arithmetic) = old_argument::get_arithmetic(&mut r, encoding)?;
    let wire_reads = wiring::from_bytes(take(&mut r, wiring::MAX_PROOF_BYTES)?, encoding)?;
    let n = r.read_len()?;
    if n >= old_argument::MAX_CHUNKS {
        return Err(WireError::BadLength);
    }
    let mut extra = Vec::with_capacity(n);
    for _ in 0..n {
        let (statement, arithmetic) = old_argument::get_arithmetic(&mut r, encoding)?;
        let wire_reads = wiring::from_bytes(take(&mut r, wiring::MAX_PROOF_BYTES)?, encoding)?;
        extra.push(ArithmeticChunk {
            statement,
            arithmetic,
            wire_reads,
        })
    }
    let ports = old_argument::get_root(&mut r)?;
    let port_reads = wiring::from_bytes(take(&mut r, wiring::MAX_PROOF_BYTES)?, encoding)?;
    let count = r.read_len()?;
    if !(1..=3).contains(&count) {
        return Err(WireError::BadLength);
    }
    let mut joins = Vec::with_capacity(count);
    for _ in 0..count {
        let b = take(&mut r, crate::adamw_pcs_wire::MAX_PACKET_BYTES)?;
        let mut peek = Reader::new(b);
        peek.take(8)?;
        let n = peek.read_len()?;
        joins.push(crate::adamw_pcs_wire::joint_from_bytes_with_encoding(
            b, n, encoding,
        )?)
    }
    let (byte_queries, bytes) = if r.bool()? {
        let root = old_argument::get_root(&mut r)?;
        let queries = r.usize()?;
        if queries < 2
            || !queries.is_power_of_two()
            || queries > 1usize << lookup::MAX_QUERY_VARIABLES
        {
            return Err(WireError::BadLength);
        }
        let st = lookup::Statement {
            queries,
            query_root: root.clone(),
            context: b"parser-only-unapproved".to_vec(),
        };
        (
            Some(root),
            Some(lookup::from_bytes(
                &st,
                take(&mut r, lookup::MAX_PROOF_BYTES)?,
                encoding,
            )?),
        )
    } else {
        (None, None)
    };
    r.finish()?;
    let p = Proof {
        arithmetic_statement,
        arithmetic,
        wire_reads,
        extra,
        ports,
        port_reads,
        joins,
        byte_queries,
        bytes,
    };
    if legacy_encoded_len(&p)? > old_argument::MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    Ok(p)
}

/// Exact semantic native source order, independent of any claimed census.
/// Callers must run the mathematical verifier too; this is an inventory walk.
pub fn opening_roots<'a>(
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    p: &'a Proof,
) -> Result<Vec<(Vec<Root>, &'a pcs::Proof)>, Error> {
    let chunks = program_chunks(program)?;
    if chunks.len() != p.extra.len() + 1
        || targets.len() != groups.len()
        || p.bytes.is_some() != p.byte_queries.is_some()
        || p.bytes.is_some() != !program.byte_queries.is_empty()
    {
        return Err(Error::Shape);
    }
    let l = layout::plan(program.wires, &approved_groups(program, groups)?)
        .map_err(|_| Error::Ports)?;
    let all = all_targets(targets, p.byte_queries.as_ref());
    if p.joins.len() != layout::batch_count(&l).map_err(|_| Error::Shape)? {
        return Err(Error::Shape);
    }
    let mut out = Vec::new();
    fn add<'a>(
        out: &mut Vec<(Vec<Root>, &'a pcs::Proof)>,
        roots: Vec<Root>,
        p: &'a pcs::Proof,
    ) -> Result<(), Error> {
        if roots.len() != p.responses.len() {
            return Err(Error::Commitment);
        }
        out.push((roots, p));
        Ok(())
    }
    fn kernel<'a>(
        out: &mut Vec<(Vec<Root>, &'a pcs::Proof)>,
        st: &kernel::Statement,
        p: &'a kernel::Proof,
        primary: bool,
    ) -> Result<(), Error> {
        if primary {
            add(out, vec![st.witness.clone()], &p.constant)?
        } else if !p.constant.responses.is_empty() {
            return Err(Error::Shape);
        }
        for k in [&p.linear, &p.mul] {
            add(out, vec![k.additive.clone()], &k.mask_sum_open)?;
            add(
                out,
                vec![st.operands.clone(), k.algebra.clone(), k.additive.clone()],
                &k.terminal_open,
            )?
        }
        Ok(())
    }
    fn wiring<'a>(
        out: &mut Vec<(Vec<Root>, &'a pcs::Proof)>,
        st: &wiring::Statement,
        p: &'a wiring::Proof,
    ) -> Result<(), Error> {
        wiring::validate_inventory(st, p).map_err(|_| Error::Wiring)?;
        for (source, r) in [(&st.operands, &p.query), (&st.witness, &p.table)] {
            add(out, vec![r.mask.clone()], &r.mask_open)?;
            add(
                out,
                vec![source.clone(), r.inverse.clone(), r.mask.clone()],
                &r.terminal_open,
            )?
        }
        add(
            out,
            vec![p.query.inverse.clone(), p.table.inverse.clone()],
            &p.balance_open,
        )
    }
    kernel(&mut out, &p.arithmetic_statement, &p.arithmetic, true)?;
    wiring(
        &mut out,
        &wire_statement(program, &chunks[0], &l, &p.arithmetic_statement, &p.ports)?,
        &p.wire_reads,
    )?;
    for (index, c) in p.extra.iter().enumerate() {
        if !kernel::same_root(&c.statement.witness, &p.arithmetic_statement.witness) {
            return Err(Error::Shape);
        }
        kernel(&mut out, &c.statement, &c.arithmetic, false)?;
        wiring(
            &mut out,
            &wire_statement(program, &chunks[index + 1], &l, &c.statement, &p.ports)?,
            &c.wire_reads,
        )?
    }
    wiring(
        &mut out,
        &port_statement(program, &l, &p.arithmetic_statement, &p.ports)?,
        &p.port_reads,
    )?;
    for (batch, proof) in p.joins.iter().enumerate() {
        let start = batch * layout::BATCH_SIZE;
        let end = (start + layout::BATCH_SIZE).min(l.slots.len());
        let mut arities = Vec::new();
        for (slot, root) in l.slots[start..end].iter().zip(&all[start..end]) {
            let vars = slot
                .local_len
                .max(layout::BLOCK_LEN)
                .next_power_of_two()
                .trailing_zeros() as usize;
            if root.variables != vars {
                return Err(Error::Shape);
            }
            if !arities.contains(&vars) {
                arities.push(vars)
            }
        }
        let mut roots = vec![p.ports.clone(); arities.len()];
        roots.extend_from_slice(&all[start..end]);
        add(&mut out, roots, proof)?
    }
    if let (Some(root), Some(b)) = (&p.byte_queries, &p.bytes) {
        let st = byte_statement(program, &l, &p.arithmetic_statement, &p.ports, root)?;
        lookup::validate_inventory(&st, b).map_err(|_| Error::Bytes)?;
        add(&mut out, vec![b.mask.clone()], &b.mask_sum_open)?;
        add(
            &mut out,
            vec![root.clone(), b.inverses.clone(), b.mask.clone()],
            &b.terminal_open,
        )?;
        add(
            &mut out,
            vec![b.inverses.clone(), b.multiplicities.clone()],
            &b.balance_open,
        )?
    }
    Ok(out)
}
/// Exact charges for each locally fresh tensor; no root is imported as fresh.
pub fn allocations(p: &Proof) -> Result<Vec<(Root, Option<usize>)>, Error> {
    let mut out = vec![
        (
            p.arithmetic_statement.witness.clone(),
            Some(p.extra.len() + 3),
        ),
        (p.arithmetic_statement.operands.clone(), Some(3)),
        (p.ports.clone(), None),
    ];
    if let Some(root) = &p.byte_queries {
        out.push((root.clone(), Some(2)))
    }
    fn kernel(p: &kernel::Proof, out: &mut Vec<(Root, Option<usize>)>) {
        for k in [&p.linear, &p.mul] {
            out.push((k.algebra.clone(), Some(1)));
            out.push((k.additive.clone(), Some(2)))
        }
    }
    fn wiring(p: &wiring::Proof, out: &mut Vec<(Root, Option<usize>)>) {
        for r in [&p.query, &p.table] {
            out.push((r.inverse.clone(), Some(2)));
            out.push((r.mask.clone(), Some(2)))
        }
    }
    kernel(&p.arithmetic, &mut out);
    wiring(&p.wire_reads, &mut out);
    wiring(&p.port_reads, &mut out);
    for c in &p.extra {
        out.push((c.statement.operands.clone(), Some(3)));
        kernel(&c.arithmetic, &mut out);
        wiring(&c.wire_reads, &mut out)
    }
    if let Some(b) = &p.bytes {
        out.extend([
            (b.multiplicities.clone(), Some(1)),
            (b.inverses.clone(), Some(2)),
            (b.mask.clone(), Some(2)),
        ]);
    }
    helper_roots(p)?;
    Ok(out)
}
