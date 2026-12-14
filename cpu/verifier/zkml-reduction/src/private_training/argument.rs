//! Generic private arithmetic argument: direct gates, GKR kernels, indexed
//! LogUp wire authentication and native hiding PCS boundary joins.
//! Component verifiers must reconstruct their expected Program and groups;
//! parsing a packet does not approve an arithmetic relation.
use super::step_layout as layout;
use crate::adamw_logup_gkr as lookup;
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_pcs_wire::PcsEncoding;
use crate::adamw_ssa::{Program, Wire};
use crate::adamw_ssa_gkr as kernel;
use crate::adamw_wire_logup as wiring;
use crate::goldilocks::Goldilocks2 as E;
use crate::hash_pcs::LigeroCommitment;
use crate::transcript::Transcript;
use ark_ff::Zero;
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CHUNKS: usize = pcs::MAX_NATIVE_OPENINGS - 2;
pub const MAX_PROOF_BYTES: usize = 8usize << 30;
pub const BOUNDARY_DOMAIN: &[u8] = b"PRIVATE-TRAINING-GKR-PORT-JOINS-v1";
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Program,
    Kernel,
    Wiring,
    Ports,
    Join,
    Bytes,
}
/// Every gate is included exactly once, apart from the redundant canonical
/// zero gate in each chunk. All chunks use one common private wire commitment.
pub fn program_chunks(program: &Program) -> Result<Vec<Program>, Error> {
    if !program.shape_ok() {
        return Err(Error::Program);
    }
    let limit = (1usize << kernel::MAX_TRACE_VARIABLES) - 1;
    let body = &program.linear[1..];
    let count = body.len().max(program.mul.len()).max(1).div_ceil(limit);
    if count > MAX_CHUNKS {
        return Err(Error::Shape);
    }
    let mut chunks = Vec::with_capacity(count);
    for i in 0..count {
        let mut p = Program::empty(program.wires);
        p.linear.push(program.linear[0].clone());
        let start = (i * limit).min(body.len());
        let end = ((i + 1) * limit).min(body.len());
        p.linear.extend_from_slice(&body[start..end]);
        let start = (i * limit).min(program.mul.len());
        let end = ((i + 1) * limit).min(program.mul.len());
        p.mul.extend_from_slice(&program.mul[start..end]);
        kernel::trace_variables(&p).map_err(|_| Error::Shape)?;
        chunks.push(p);
    }
    Ok(chunks)
}
pub fn approved_groups(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
) -> Result<Vec<(String, Vec<Wire>)>, Error> {
    if groups.iter().any(|(name, _)| name == "range-bytes") {
        return Err(Error::Shape);
    }
    let mut out = groups.to_vec();
    if !program.byte_queries.is_empty() {
        out.push(("range-bytes".into(), program.byte_queries.clone()));
    }
    Ok(out)
}
pub fn chunk_context(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    context: &[u8],
    index: usize,
) -> Result<Vec<u8>, Error> {
    if context.is_empty() || context.len() > pcs::MAX_CONTEXT {
        return Err(Error::Context);
    }
    let chunks = program_chunks(program)?;
    if index >= chunks.len() {
        return Err(Error::Shape);
    }
    let l = layout::plan(program.wires, &approved_groups(program, groups)?)
        .map_err(|_| Error::Shape)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-TRAINING-SSA-GKR-CANONICAL-CHUNK-v1\0");
    h.update((context.len() as u64).to_le_bytes());
    h.update(context);
    h.update(program.digest());
    h.update(layout::layout_digest(&l).map_err(|_| Error::Shape)?);
    h.update((chunks.len() as u64).to_le_bytes());
    h.update((index as u64).to_le_bytes());
    Ok(h.finalize().to_vec())
}
fn component_context(
    program: &Program,
    l: &layout::Layout,
    st: &kernel::Statement,
    ports: &Root,
    label: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut h = Sha256::new();
    h.update(b"PRIVATE-TRAINING-GKR-COMPOSITION-v1\0");
    h.update(label);
    h.update(program.digest());
    h.update(&st.context);
    h.update(st.shape_sha256);
    for root in [&st.witness, &st.operands, ports] {
        h.update((root.variables as u64).to_le_bytes());
        h.update([u8::from(root.commitment.hide)]);
        h.update(root.commitment.root);
    }
    h.update(layout::layout_digest(l).map_err(|_| Error::Shape)?);
    Ok(h.finalize().to_vec())
}
pub fn wire_statement(
    program: &Program,
    part: &Program,
    l: &layout::Layout,
    st: &kernel::Statement,
    ports: &Root,
) -> Result<wiring::Statement, Error> {
    Ok(wiring::Statement {
        wires: program.wires,
        reads: kernel::canonical_reads(part).map_err(|_| Error::Shape)?,
        witness: st.witness.clone(),
        operands: st.operands.clone(),
        context: component_context(program, l, st, ports, b"arithmetic-reads")?,
    })
}
pub fn port_statement(
    program: &Program,
    l: &layout::Layout,
    st: &kernel::Statement,
    ports: &Root,
) -> Result<wiring::Statement, Error> {
    Ok(wiring::Statement {
        wires: program.wires,
        reads: layout::reads(l).map_err(|_| Error::Shape)?,
        witness: st.witness.clone(),
        operands: ports.clone(),
        context: component_context(program, l, st, ports, b"boundary-reads")?,
    })
}
pub fn byte_statement(
    program: &Program,
    l: &layout::Layout,
    st: &kernel::Statement,
    ports: &Root,
    query_root: &Root,
) -> Result<lookup::Statement, Error> {
    if program.byte_queries.is_empty() {
        return Err(Error::Bytes);
    }
    Ok(lookup::Statement {
        queries: program.byte_queries.len().max(2).next_power_of_two(),
        query_root: query_root.clone(),
        context: component_context(program, l, st, ports, b"byte-membership")?,
    })
}
pub fn all_targets(targets: &[Root], byte_queries: Option<&Root>) -> Vec<Root> {
    let mut roots = targets.to_vec();
    if let Some(root) = byte_queries {
        roots.push(root.clone());
    }
    roots
}
/// Low-level verifier for a caller-owned canonical Program. The public training,
/// head and token entry points independently build that Program from policy.
pub fn verify(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    context: &[u8],
    p: &Proof,
) -> Result<(), Error> {
    verify_with_profile(
        program,
        groups,
        targets,
        context,
        p,
        lookup::MaskProfile::SeparateV1,
    )
}
pub fn verify_with_profile(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    context: &[u8],
    p: &Proof,
    profile: lookup::MaskProfile,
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
    super::argument_root_policy::validate_with_profile(p, targets, profile)
        .map_err(|_| Error::Commitment)?;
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
            kernel::verify(part, st, arithmetic)
        } else {
            kernel::verify_shared_witness(part, st, arithmetic)
        }
        .map_err(|_| Error::Kernel)?;
        wiring::verify_with_profile(
            &wire_statement(program, part, &l, st, &p.ports)?,
            reads,
            profile,
        )
        .map_err(|_| Error::Wiring)?;
    }
    wiring::verify_with_profile(
        &port_statement(program, &l, &p.arithmetic_statement, &p.ports)?,
        &p.port_reads,
        profile,
    )
    .map_err(|_| Error::Ports)?;
    for (batch, join) in p.joins.iter().enumerate() {
        let mut tr = Transcript::new(BOUNDARY_DOMAIN);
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
        pcs::verify(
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
        lookup::verify_with_profile(
            &byte_statement(program, &l, &p.arithmetic_statement, &p.ports, root)?,
            proof,
            profile,
        )
        .map_err(|_| Error::Bytes)?;
    }
    Ok(())
}
pub(crate) fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
}
pub(crate) fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let digest = r.arr32()?;
    let root = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(digest, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    Ok(root)
}
fn take_bytes<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub(crate) fn put_arithmetic(
    out: &mut Vec<u8>,
    st: &kernel::Statement,
    p: &kernel::Proof,
    encoding: PcsEncoding,
) {
    wire::put_usize(out, p.linear.sumcheck.rounds.len());
    wire::put_bytes(out, &kernel::statement_to_bytes(st));
    match encoding {
        PcsEncoding::LegacyV3 => wire::put_bytes(out, &kernel::to_bytes(p)),
        PcsEncoding::CompactV4 => lookup::put_length_prefixed(out, |out| {
            kernel::append_with_pcs_encoding(out, p, encoding)
        }),
    }
}
pub(crate) fn get_arithmetic(
    r: &mut Reader<'_>,
    encoding: PcsEncoding,
) -> Result<(kernel::Statement, kernel::Proof), WireError> {
    let n = r.usize()?;
    if !(kernel::MIN_TRACE_VARIABLES..=kernel::MAX_TRACE_VARIABLES).contains(&n) {
        return Err(WireError::BadLength);
    }
    let st = kernel::decode_statement(take_bytes(r, pcs::MAX_CONTEXT + 160)?)?;
    let p = kernel::decode_proof_with_pcs_encoding(
        n,
        take_bytes(r, kernel::MAX_PROOF_BYTES)?,
        encoding,
    )?;
    Ok((st, p))
}
pub(crate) fn arithmetic_legacy_encoded_len(
    st: &kernel::Statement,
    p: &kernel::Proof,
) -> Result<usize, WireError> {
    lookup::sum_legacy_lengths([170, st.context.len(), kernel::legacy_encoded_len(p)?])
}
/// Exact expanded V3 transport length, without allocating a legacy payload.
pub fn proof_legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    let mut size = lookup::LegacyBudget::new(66, usize::MAX)?;
    size.add(arithmetic_legacy_encoded_len(
        &p.arithmetic_statement,
        &p.arithmetic,
    )?)?;
    size.add(8)?;
    size.add(wiring::legacy_encoded_len(&p.wire_reads)?)?;
    for extra in &p.extra {
        size.add(arithmetic_legacy_encoded_len(
            &extra.statement,
            &extra.arithmetic,
        )?)?;
        size.add(8)?;
        size.add(wiring::legacy_encoded_len(&extra.wire_reads)?)?;
    }
    size.add(8)?;
    size.add(wiring::legacy_encoded_len(&p.port_reads)?)?;
    for join in &p.joins {
        size.add(8)?;
        size.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(join)?)?;
    }
    if let (Some(_), Some(bytes)) = (&p.byte_queries, &p.bytes) {
        size.add(49)?;
        size.add(lookup::legacy_encoded_len(bytes)?)?;
    }
    Ok(size.total())
}
fn proof_magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    proof_magic_with_profile(encoding, lookup::MaskProfile::SeparateV1)
}
fn proof_magic_with_profile(
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) -> &'static [u8; 8] {
    if profile == lookup::MaskProfile::PackedV1 {
        return match encoding {
            PcsEncoding::LegacyV3 => b"PTRNGP01",
            PcsEncoding::CompactV4 => b"PTRNGP04",
        };
    }
    match encoding {
        PcsEncoding::LegacyV3 => b"PTRNGK01",
        PcsEncoding::CompactV4 => b"PTRNGK04",
    }
}
/// Established legacy encoding remains the production default.
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    proof_to_bytes_with_pcs_encoding(p, PcsEncoding::LegacyV3)
}
/// Opt-in compact transport of the same complete arithmetic proof values.
/// Every nested opening uses CompactV4; verification and transcripts are unchanged.
pub fn proof_to_compact_bytes(p: &Proof) -> Vec<u8> {
    proof_to_bytes_with_pcs_encoding(p, PcsEncoding::CompactV4)
}
fn put_wiring(out: &mut Vec<u8>, p: &wiring::Proof, encoding: PcsEncoding) {
    match encoding {
        PcsEncoding::LegacyV3 => wire::put_bytes(out, &wiring::to_bytes(p)),
        PcsEncoding::CompactV4 => lookup::put_length_prefixed(out, |out| {
            wiring::append_with_pcs_encoding(out, p, encoding)
        }),
    }
}
fn put_lookup(out: &mut Vec<u8>, p: &lookup::Proof, encoding: PcsEncoding) {
    match encoding {
        PcsEncoding::LegacyV3 => wire::put_bytes(out, &lookup::to_bytes(p)),
        PcsEncoding::CompactV4 => lookup::put_length_prefixed(out, |out| {
            lookup::append_with_pcs_encoding(out, p, encoding)
        }),
    }
}
fn put_wiring_with_profile(
    out: &mut Vec<u8>,
    p: &wiring::Proof,
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) {
    lookup::put_length_prefixed(out, |out| {
        wiring::append_with_profile(out, p, encoding, profile)
    });
}
fn put_lookup_with_profile(
    out: &mut Vec<u8>,
    p: &lookup::Proof,
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) {
    lookup::put_length_prefixed(out, |out| {
        lookup::append_with_profile(out, p, encoding, profile)
    });
}
pub fn proof_to_bytes_with_pcs_encoding(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    proof_append_with_pcs_encoding(&mut out, p, encoding);
    out
}
pub(crate) fn proof_append_with_pcs_encoding(out: &mut Vec<u8>, p: &Proof, encoding: PcsEncoding) {
    proof_append_with_profile(out, p, encoding, lookup::MaskProfile::SeparateV1)
}
pub fn proof_to_bytes_with_profile(
    p: &Proof,
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) -> Vec<u8> {
    let mut out = Vec::new();
    proof_append_with_profile(&mut out, p, encoding, profile);
    out
}
pub fn proof_append_with_profile(
    out: &mut Vec<u8>,
    p: &Proof,
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) {
    out.extend_from_slice(proof_magic_with_profile(encoding, profile));
    put_arithmetic(out, &p.arithmetic_statement, &p.arithmetic, encoding);
    put_wiring_with_profile(out, &p.wire_reads, encoding, profile);
    wire::put_len(out, p.extra.len());
    for extra in &p.extra {
        put_arithmetic(out, &extra.statement, &extra.arithmetic, encoding);
        put_wiring_with_profile(out, &extra.wire_reads, encoding, profile);
    }
    put_root(out, &p.ports);
    put_wiring_with_profile(out, &p.port_reads, encoding, profile);
    wire::put_len(out, p.joins.len());
    for join in &p.joins {
        lookup::put_joint_with_pcs_encoding(out, join, encoding);
    }
    wire::put_bool(out, p.byte_queries.is_some());
    if let (Some(root), Some(bytes)) = (&p.byte_queries, &p.bytes) {
        put_root(out, root);
        put_lookup_with_profile(out, bytes, encoding, profile);
    }
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    proof_from_bytes_with_pcs_encoding(bytes, PcsEncoding::LegacyV3)
}
pub fn proof_from_compact_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    proof_from_bytes_with_pcs_encoding(bytes, PcsEncoding::CompactV4)
}
pub fn proof_from_bytes_with_pcs_encoding(
    bytes: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    proof_from_bytes_with_profile(bytes, encoding, lookup::MaskProfile::SeparateV1)
}
pub fn proof_from_bytes_with_profile(
    bytes: &[u8],
    encoding: PcsEncoding,
    profile: lookup::MaskProfile,
) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != proof_magic_with_profile(encoding, profile) {
        return Err(WireError::BadFraming);
    }
    let mut expanded = lookup::LegacyBudget::new(66, MAX_PROOF_BYTES)?;
    let (arithmetic_statement, arithmetic) = get_arithmetic(&mut r, encoding)?;
    expanded.add(arithmetic_legacy_encoded_len(
        &arithmetic_statement,
        &arithmetic,
    )?)?;
    let wire_reads = wiring::from_bytes_with_profile(
        take_bytes(&mut r, wiring::MAX_PROOF_BYTES)?,
        encoding,
        profile,
    )?;
    expanded.add(8)?;
    expanded.add(wiring::legacy_encoded_len(&wire_reads)?)?;
    let count = r.read_len()?;
    if count >= MAX_CHUNKS {
        return Err(WireError::BadLength);
    }
    let mut extra = Vec::with_capacity(count);
    for _ in 0..count {
        let (statement, arithmetic) = get_arithmetic(&mut r, encoding)?;
        expanded.add(arithmetic_legacy_encoded_len(&statement, &arithmetic)?)?;
        let wire_reads = wiring::from_bytes_with_profile(
            take_bytes(&mut r, wiring::MAX_PROOF_BYTES)?,
            encoding,
            profile,
        )?;
        expanded.add(8)?;
        expanded.add(wiring::legacy_encoded_len(&wire_reads)?)?;
        extra.push(ArithmeticChunk {
            statement,
            arithmetic,
            wire_reads,
        });
    }
    let ports = get_root(&mut r)?;
    pcs::geometry(&ports).map_err(|_| WireError::NonCanonical)?;
    let port_reads = wiring::from_bytes_with_profile(
        take_bytes(&mut r, wiring::MAX_PROOF_BYTES)?,
        encoding,
        profile,
    )?;
    expanded.add(8)?;
    expanded.add(wiring::legacy_encoded_len(&port_reads)?)?;
    let count = r.read_len()?;
    if !(1..=3).contains(&count) {
        return Err(WireError::BadLength);
    }
    let mut joins = Vec::with_capacity(count);
    for _ in 0..count {
        let bytes = take_bytes(&mut r, crate::adamw_pcs_wire::MAX_PACKET_BYTES)?;
        let mut peek = Reader::new(bytes);
        peek.take(8)?;
        let roots = peek.read_len()?;
        let join = crate::adamw_pcs_wire::joint_from_bytes_with_encoding(bytes, roots, encoding)?;
        expanded.add(8)?;
        expanded.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(&join)?)?;
        joins.push(join);
    }
    let (byte_queries, bytes) = if r.bool()? {
        let root = get_root(&mut r)?;
        pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
        (
            Some(root),
            Some(lookup::from_bytes_with_profile(
                take_bytes(&mut r, lookup::MAX_PROOF_BYTES)?,
                encoding,
                profile,
            )?),
        )
    } else {
        (None, None)
    };
    if let Some(bytes) = &bytes {
        expanded.add(49)?;
        expanded.add(lookup::legacy_encoded_len(bytes)?)?;
    }
    r.finish()?;
    Ok(Proof {
        arithmetic_statement,
        arithmetic,
        wire_reads,
        extra,
        ports,
        port_reads,
        joins,
        byte_queries,
        bytes,
    })
}

#[cfg(test)]
#[path = "argument_tests.rs"]
mod tests;

#[cfg(test)]
mod context_guard_regression_tests {
    use super::*;
    use crate::adamw_native_sumcheck;
    use crate::adamw_ssa::LinearGate;
    use crate::goldilocks::Goldilocks as B;

    // These are structurally well-formed inventories, not cryptographic proofs.
    // The matching-context control must reach the deliberately empty kernel;
    // the changed-context case must stop at the earlier Context guard itself.
    struct Factory(u64);
    impl Factory {
        fn root(&mut self) -> Root {
            self.0 += 1;
            let mut digest = [0; 32];
            digest[..8].copy_from_slice(&self.0.to_le_bytes());
            Root {
                variables: pcs::MIN_VARIABLES,
                commitment: LigeroCommitment::with_hiding(digest, true),
            }
        }
        fn relation(&mut self) -> lookup::RelationProof {
            lookup::RelationProof {
                algebra: self.root(),
                additive: self.root(),
                mask_sum: E::zero(),
                mask_sum_open: empty(),
                sumcheck: adamw_native_sumcheck::Proof { rounds: vec![] },
                masked_values: [E::zero(); 6],
                additive_at: E::zero(),
                terminal_open: empty(),
            }
        }
        fn kernel(&mut self) -> kernel::KernelProof {
            kernel::KernelProof {
                algebra: self.root(),
                additive: self.root(),
                mask_sum: E::zero(),
                mask_sum_open: empty(),
                sumcheck: adamw_native_sumcheck::Proof { rounds: vec![] },
                masked_values: [E::zero(); 4],
                additive_at: E::zero(),
                terminal_open: empty(),
            }
        }
        fn layers(&mut self) -> Vec<lookup::LayerRoots> {
            vec![lookup::LayerRoots {
                p: self.root(),
                q: self.root(),
            }]
        }
        fn wiring(&mut self) -> wiring::Proof {
            wiring::Proof {
                witness_layers: self.layers(),
                table_layers: self.layers(),
                inverses: self.root(),
                root_relation: self.relation(),
                witness_relations: vec![],
                table_relations: vec![],
                leaf_open: empty(),
            }
        }
        fn packet(&mut self, program: &Program, context: Vec<u8>) -> Proof {
            Proof {
                arithmetic_statement: kernel::Statement {
                    shape_sha256: program.digest(),
                    context,
                    witness: self.root(),
                    operands: self.root(),
                    wires: program.wires,
                    operations: program.linear.len().max(program.mul.len()),
                },
                arithmetic: kernel::Proof {
                    constant: empty(),
                    linear: self.kernel(),
                    mul: self.kernel(),
                },
                wire_reads: self.wiring(),
                extra: vec![],
                ports: self.root(),
                port_reads: self.wiring(),
                joins: vec![empty()],
                byte_queries: None,
                bytes: None,
            }
        }
    }
    fn empty() -> pcs::Proof {
        pcs::Proof { responses: vec![] }
    }
    #[test]
    fn context_guard_rejects_before_the_deliberately_invalid_kernel() {
        let mut program = Program::empty(2);
        program.linear.push(LinearGate {
            left: 0,
            right: 0,
            out: 1,
            ca: B::zero(),
            cb: B::zero(),
            constant: B::zero(),
        });
        assert!(program.shape_ok());
        let groups = vec![("output".to_string(), vec![0])];
        let caller_context = b"context-guard-regression";
        let mut factory = Factory(0);
        let mut packet = factory.packet(
            &program,
            chunk_context(&program, &groups, caller_context, 0).unwrap(),
        );
        let targets = vec![factory.root()];
        assert!(super::super::argument_root_policy::validate(&packet, &targets).is_ok());
        assert_eq!(
            verify(&program, &groups, &targets, caller_context, &packet),
            Err(Error::Kernel)
        );
        packet.arithmetic_statement.context[0] ^= 1;
        assert_eq!(
            verify(&program, &groups, &targets, caller_context, &packet),
            Err(Error::Context)
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupProfile {
    FractionTree(lookup::MaskProfile),
    CommittedInverseV1,
}
#[derive(Clone)]
pub enum ProfiledProof {
    FractionTree(Proof),
    CommittedInverse(super::inverse_argument::Proof),
}
pub fn verify_fraction_with_backend(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    context: &[u8],
    p: &Proof,
    profile: lookup::MaskProfile,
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
    super::argument_root_policy::validate_with_profile(p, targets, profile)
        .map_err(|_| Error::Commitment)?;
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
        wiring::verify_with_profile_and_backend(
            &wire_statement(program, part, &l, st, &p.ports)?,
            reads,
            profile,
            backend,
        )
        .map_err(|_| Error::Wiring)?;
    }
    wiring::verify_with_profile_and_backend(
        &port_statement(program, &l, &p.arithmetic_statement, &p.ports)?,
        &p.port_reads,
        profile,
        backend,
    )
    .map_err(|_| Error::Ports)?;
    for (batch, join) in p.joins.iter().enumerate() {
        let mut tr = Transcript::new(BOUNDARY_DOMAIN);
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
        lookup::verify_with_profile_and_backend(
            &byte_statement(program, &l, &p.arithmetic_statement, &p.ports, root)?,
            proof,
            profile,
            backend,
        )
        .map_err(|_| Error::Bytes)?;
    }
    Ok(())
}
pub fn verify_profiled_with_backend(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    context: &[u8],
    p: &ProfiledProof,
    profile: LookupProfile,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    match (profile, p) {
        (LookupProfile::FractionTree(mask), ProfiledProof::FractionTree(p)) => {
            verify_fraction_with_backend(program, groups, targets, context, p, mask, backend)
        }
        (LookupProfile::CommittedInverseV1, ProfiledProof::CommittedInverse(p)) => {
            super::inverse_argument::verify_with_backend(
                program, groups, targets, context, p, backend,
            )
        }
        _ => Err(Error::Context),
    }
}
pub fn verify_profiled(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    context: &[u8],
    p: &ProfiledProof,
    profile: LookupProfile,
) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend = pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle)
        .map_err(|_| Error::Commitment)?;
    verify_profiled_with_backend(program, groups, targets, context, p, profile, &mut backend)?;
    backend.finish().map_err(|_| Error::Commitment)
}
/// Append an explicitly selected argument data profile without allocating a
/// complete inner payload first. A mismatched typed selector leaves out intact.
pub fn proof_append_with_lookup_profile(
    out: &mut Vec<u8>,
    p: &ProfiledProof,
    encoding: PcsEncoding,
    profile: LookupProfile,
) -> Result<(), WireError> {
    match (profile, p) {
        (LookupProfile::FractionTree(mask), ProfiledProof::FractionTree(p)) => {
            proof_append_with_profile(out, p, encoding, mask)
        }
        (LookupProfile::CommittedInverseV1, ProfiledProof::CommittedInverse(p)) => {
            super::inverse_argument::append_to(out, p, encoding)
        }
        _ => return Err(WireError::NonCanonical),
    }
    Ok(())
}
pub fn proof_to_bytes_with_lookup_profile(
    p: &ProfiledProof,
    encoding: PcsEncoding,
    profile: LookupProfile,
) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    proof_append_with_lookup_profile(&mut out, p, encoding, profile)?;
    Ok(out)
}

pub fn proof_from_bytes_with_lookup_profile(
    bytes: &[u8],
    encoding: PcsEncoding,
    profile: LookupProfile,
) -> Result<ProfiledProof, WireError> {
    match profile {
        LookupProfile::FractionTree(mask) => {
            proof_from_bytes_with_profile(bytes, encoding, mask).map(ProfiledProof::FractionTree)
        }
        LookupProfile::CommittedInverseV1 => super::inverse_argument::from_bytes(bytes, encoding)
            .map(ProfiledProof::CommittedInverse),
    }
}
pub fn profiled_ports(p: &ProfiledProof) -> &Root {
    match p {
        ProfiledProof::FractionTree(p) => &p.ports,
        ProfiledProof::CommittedInverse(p) => &p.ports,
    }
}
pub fn profiled_arithmetic_statement(p: &ProfiledProof) -> &kernel::Statement {
    match p {
        ProfiledProof::FractionTree(p) => &p.arithmetic_statement,
        ProfiledProof::CommittedInverse(p) => &p.arithmetic_statement,
    }
}

pub fn profiled_allocations(
    p: &ProfiledProof,
    profile: LookupProfile,
) -> Result<Vec<(Root, Option<usize>)>, Error> {
    match (profile, p) {
        (LookupProfile::FractionTree(mask), ProfiledProof::FractionTree(p)) => {
            super::argument_root_policy::helper_roots_with_profile(p, mask)
                .map(|roots| roots.into_iter().map(|r| (r.clone(), None)).collect())
                .map_err(|_| Error::Commitment)
        }
        (LookupProfile::CommittedInverseV1, ProfiledProof::CommittedInverse(p)) => {
            super::inverse_argument::allocations(p)
        }
        _ => Err(Error::Context),
    }
}
/// Inverse-only exact opening inventory; fraction-tree callers retain the old walker.
pub fn profiled_inverse_opening_roots<'a>(
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    p: &'a ProfiledProof,
    profile: LookupProfile,
) -> Result<Vec<(Vec<Root>, &'a pcs::Proof)>, Error> {
    match (profile, p) {
        (LookupProfile::CommittedInverseV1, ProfiledProof::CommittedInverse(p)) => {
            super::inverse_argument::opening_roots(program, groups, targets, p)
        }
        _ => Err(Error::Context),
    }
}
