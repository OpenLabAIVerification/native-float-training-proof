//! Private indexed consistency for a verifier-owned SSA wire/read schedule.
//!
//! This proves operands[i] = witness[reads[i]], not program correctness by
//! itself. Public reference counts replace private histograms. The original
//! native masked fraction-tree kernels authenticate every lookup relation.
use super::adamw_logup_gkr as gkr;
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_weights};
use crate::transcript::Transcript;
use ark_ff::{Field, One, PrimeField, Zero};
pub use gkr::{Error, LayerRoots, RelationProof};

pub const MAX_VARIABLES: usize = gkr::MAX_QUERY_VARIABLES;
pub const LEAF_CONTEXT: &[u8] = b"ADAMW-PRIVATE-SSA-WIRE-LOGUP-LEAVES-v1";
#[derive(Clone)]
pub struct Statement {
    pub wires: usize,
    /// Canonical verifier-owned source IDs; includes fixed ID-0 padding reads.
    pub reads: Vec<usize>,
    pub witness: Root,
    pub operands: Root,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Proof {
    pub witness_layers: Vec<LayerRoots>,
    pub table_layers: Vec<LayerRoots>,
    pub inverses: Root,
    pub root_relation: RelationProof,
    pub witness_relations: Vec<RelationProof>,
    pub table_relations: Vec<RelationProof>,
    pub leaf_open: pcs::Proof,
}
impl Statement {
    pub fn dimensions(&self) -> Result<(usize, usize), Error> {
        if self.wires == 0
            || self.wires > 1 << MAX_VARIABLES
            || self.reads.is_empty()
            || !self.reads.len().is_power_of_two()
            || self.reads.len() > 1 << MAX_VARIABLES
            || self.reads.iter().any(|&id| id >= self.wires)
            || self.context.is_empty()
            || self.context.len() > pcs::MAX_CONTEXT
        {
            return Err(Error::Shape);
        }
        let nw = self.wires.next_power_of_two().trailing_zeros() as usize;
        let nr = self.reads.len().trailing_zeros() as usize;
        gkr::validate_root(&self.witness, nw.max(pcs::MIN_VARIABLES))?;
        gkr::validate_root(&self.operands, nr.max(pcs::MIN_VARIABLES))?;
        Ok((nw, nr))
    }
    pub fn reference_counts(&self) -> Result<Vec<u64>, Error> {
        let (nw, _) = self.dimensions()?;
        let mut counts = vec![0u64; 1 << nw];
        for &id in &self.reads {
            counts[id] += 1;
        }
        Ok(counts)
    }
}
pub fn seed(st: &Statement) -> Result<(Transcript, E, E), Error> {
    seed_with_profile(st, gkr::MaskProfile::SeparateV1)
}
pub fn seed_with_profile(
    st: &Statement,
    profile: gkr::MaskProfile,
) -> Result<(Transcript, E, E), Error> {
    st.dimensions()?;
    let mut t = Transcript::new(match profile {
        gkr::MaskProfile::SeparateV1 => b"ADAMW-PRIVATE-SSA-INDEXED-WIRE-LOGUP-v1",
        gkr::MaskProfile::PackedV1 => b"ADAMW-PRIVATE-SSA-WIRE-LOGUP-PACKED-v1",
    });
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    t.absorb_bytes(&(st.wires as u64).to_le_bytes());
    t.absorb_bytes(&(st.reads.len() as u64).to_le_bytes());
    for &id in &st.reads {
        t.absorb_bytes(&(id as u64).to_le_bytes());
    }
    gkr::bind_root(&mut t, &st.witness);
    gkr::bind_root(&mut t, &st.operands);
    // A non-base rho makes the pair compression exactly injective for base
    // IDs and values. Both source commitments are fixed before this challenge.
    let rho = loop {
        let x = challenge_goldilocks2(&mut t);
        if !x.c1.is_zero() {
            break x;
        }
    };
    let imag_inverse = rho.c1.inverse().ok_or(Error::DegenerateChallenge)?;
    let alpha = loop {
        let x = challenge_goldilocks2(&mut t);
        let id = (x.c1 * imag_inverse).into_bigint().0[0];
        // Public IDs of padding table leaves are 0 too. This excludes every
        // possible leaf pole without fixing either extension coordinate.
        if id >= st.wires as u64 {
            break x;
        }
    };
    Ok((t, rho, alpha))
}
fn public_mle(values: &[usize], point: &[E]) -> E {
    values
        .iter()
        .zip(eq_weights(point))
        .map(|(&v, w)| E::from(v as u64) * w)
        .sum()
}
pub fn leaf_forms(
    st: &Statement,
    p: &Proof,
    rho: E,
    alpha: E,
    t: &mut Transcript,
) -> Result<(Vec<Root>, Vec<Functional>, E), Error> {
    let (nw, nr) = st.dimensions()?;
    let r: Vec<_> = (0..nr).map(|_| challenge_goldilocks2(t)).collect();
    let s: Vec<_> = (0..nw).map(|_| challenge_goldilocks2(t)).collect();
    let k = crate::adamw_gkr_masking::nonzero_challenge(t);
    let query = p.witness_layers.last().ok_or(Error::Shape)?;
    let table = p.table_layers.last().ok_or(Error::Shape)?;
    let entries = vec![
        (
            query.p.clone(),
            gkr::extension_form(&query.p, &r, E::one())?,
        ),
        (query.q.clone(), gkr::extension_form(&query.q, &r, k)?),
        (st.operands.clone(), gkr::base_form(&st.operands, &r, k)?),
        (table.p.clone(), gkr::extension_form(&table.p, &s, k * k)?),
        (
            table.q.clone(),
            gkr::extension_form(&table.q, &s, k * k * k)?,
        ),
        (
            st.witness.clone(),
            gkr::base_form(&st.witness, &s, k * k * k)?,
        ),
    ];
    let counts = st.reference_counts()?;
    let table_ids: Vec<_> = (0..1usize << nw)
        .map(|id| if id < st.wires { id } else { 0 })
        .collect();
    let counts_at: E = counts
        .iter()
        .zip(eq_weights(&s))
        .map(|(&v, w)| E::from(v) * w)
        .sum();
    let read_ids_at = public_mle(&st.reads, &r);
    let table_ids_at = public_mle(&table_ids, &s);
    let claim = E::one()
        + k * (alpha - rho * read_ids_at)
        + k * k * counts_at
        + k * k * k * (alpha - rho * table_ids_at);
    let (roots, forms) = gkr::merge_forms(entries)?;
    Ok((roots, forms, claim))
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    verify_with_profile(st, p, gkr::MaskProfile::SeparateV1)
}
pub fn verify_with_profile(
    st: &Statement,
    p: &Proof,
    profile: gkr::MaskProfile,
) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_with_profile_and_backend(st, p, profile, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_with_profile_and_backend(
    st: &Statement,
    p: &Proof,
    profile: gkr::MaskProfile,

    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    gkr::validate_profile_roots(
        profile,
        &p.witness_layers,
        &p.table_layers,
        &p.inverses,
        &p.root_relation,
        &p.witness_relations,
        &p.table_relations,
        &[&st.witness, &st.operands],
    )?;
    let (nw, nr) = st.dimensions()?;
    if p.witness_layers.len() != nr + 1
        || p.table_layers.len() != nw + 1
        || p.witness_relations.len() != nr
        || p.table_relations.len() != nw
    {
        return Err(Error::Shape);
    }
    for layers in [&p.witness_layers, &p.table_layers] {
        for (k, layer) in layers.iter().enumerate() {
            gkr::validate_root(&layer.p, gkr::extension_variables(k))?;
            gkr::validate_root(&layer.q, gkr::extension_variables(k))?;
        }
    }
    gkr::validate_root(&p.inverses, pcs::MIN_VARIABLES)?;
    let (mut t, rho, alpha) = seed_with_profile(st, profile)?;
    gkr::bind_layers(&mut t, &p.witness_layers);
    gkr::bind_layers(&mut t, &p.table_layers);
    gkr::bind_root(&mut t, &p.inverses);
    let root = gkr::Relation::Root {
        witness: p.witness_layers[0].clone(),
        table: p.table_layers[0].clone(),
        inverses: p.inverses.clone(),
    };
    gkr::verify_relation_with_profile_and_backend(
        &root,
        &p.root_relation,
        &mut t,
        profile,
        backend,
    )?;
    for (layers, proofs) in [
        (&p.witness_layers, &p.witness_relations),
        (&p.table_layers, &p.table_relations),
    ] {
        for (k, proof) in proofs.iter().enumerate() {
            let relation = gkr::Relation::Tree {
                variables: k,
                parent: layers[k].clone(),
                child: layers[k + 1].clone(),
            };
            gkr::verify_relation_with_profile_and_backend(
                &relation, proof, &mut t, profile, backend,
            )?;
        }
    }
    let (roots, forms, claim) = leaf_forms(st, p, rho, alpha, &mut t)?;
    backend
        .verify(&roots, &forms, claim, LEAF_CONTEXT, &p.leaf_open, &mut t)
        .map_err(|_| Error::Opening)
}

use crate::adamw_pcs_wire::PcsEncoding;
use zkml_verifier::wire::{self, Reader, WireError};
const MAGIC: &[u8; 8] = b"AWWLPG01";
const COMPACT_MAGIC: &[u8; 8] = b"AWWLPG04";
fn proof_magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    proof_magic_with_profile(encoding, gkr::MaskProfile::SeparateV1)
}
fn proof_magic_with_profile(encoding: PcsEncoding, profile: gkr::MaskProfile) -> &'static [u8; 8] {
    if profile == gkr::MaskProfile::PackedV1 {
        return match encoding {
            PcsEncoding::LegacyV3 => b"AWWLPP01",
            PcsEncoding::CompactV4 => b"AWWLPP04",
        };
    }
    match encoding {
        PcsEncoding::LegacyV3 => MAGIC,
        PcsEncoding::CompactV4 => COMPACT_MAGIC,
    }
}
const STATEMENT_MAGIC: &[u8; 8] = b"AWWLPS01";
pub const MAX_PROOF_BYTES: usize = gkr::MAX_PROOF_BYTES;
pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    let mut size = gkr::LegacyBudget::new(73, usize::MAX)?;
    size.add(gkr::layers_legacy_encoded_len(&p.witness_layers)?)?;
    size.add(gkr::layers_legacy_encoded_len(&p.table_layers)?)?;
    size.add(gkr::relation_legacy_encoded_len(&p.root_relation)?)?;
    for relation in p.witness_relations.iter().chain(&p.table_relations) {
        size.add(gkr::relation_legacy_encoded_len(relation)?)?;
    }
    size.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(
        &p.leaf_open,
    )?)?;
    Ok(size.total())
}
pub fn to_bytes(p: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(p, PcsEncoding::LegacyV3)
}
pub fn to_compact_bytes(p: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(p, PcsEncoding::CompactV4)
}
pub fn to_bytes_with_pcs_encoding(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    append_with_pcs_encoding(&mut out, p, encoding);
    out
}
pub(crate) fn append_with_pcs_encoding(out: &mut Vec<u8>, p: &Proof, encoding: PcsEncoding) {
    append_with_profile(out, p, encoding, gkr::MaskProfile::SeparateV1)
}
pub fn to_bytes_with_profile(
    p: &Proof,
    encoding: PcsEncoding,
    profile: gkr::MaskProfile,
) -> Vec<u8> {
    let mut out = Vec::new();
    append_with_profile(&mut out, p, encoding, profile);
    out
}
pub(crate) fn append_with_profile(
    out: &mut Vec<u8>,
    p: &Proof,
    encoding: PcsEncoding,
    profile: gkr::MaskProfile,
) {
    out.extend_from_slice(proof_magic_with_profile(encoding, profile));
    gkr::put_layers(out, &p.witness_layers);
    gkr::put_layers(out, &p.table_layers);
    gkr::put_root(out, &p.inverses);
    gkr::put_relation_with_profile(out, &p.root_relation, encoding, profile);
    wire::put_len(out, p.witness_relations.len());
    for relation in &p.witness_relations {
        gkr::put_relation_with_profile(out, relation, encoding, profile);
    }
    wire::put_len(out, p.table_relations.len());
    for relation in &p.table_relations {
        gkr::put_relation_with_profile(out, relation, encoding, profile);
    }
    gkr::put_joint_with_pcs_encoding(out, &p.leaf_open, encoding);
}
pub fn from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(bytes, PcsEncoding::LegacyV3)
}
pub fn from_compact_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(bytes, PcsEncoding::CompactV4)
}
pub fn from_bytes_with_pcs_encoding(
    bytes: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    from_bytes_with_profile(bytes, encoding, gkr::MaskProfile::SeparateV1)
}
pub fn from_bytes_with_profile(
    bytes: &[u8],
    encoding: PcsEncoding,
    profile: gkr::MaskProfile,
) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != proof_magic_with_profile(encoding, profile) {
        return Err(WireError::BadFraming);
    }
    let mut expanded = gkr::LegacyBudget::new(73, MAX_PROOF_BYTES)?;
    let witness_layers = gkr::get_layers(&mut r, None)?;
    expanded.add(gkr::layers_legacy_encoded_len(&witness_layers)?)?;
    let table_layers = gkr::get_layers(&mut r, None)?;
    expanded.add(gkr::layers_legacy_encoded_len(&table_layers)?)?;
    let inverses = gkr::get_root(&mut r)?;
    gkr::validate_root(&inverses, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    let root_relation = gkr::get_relation_with_profile(&mut r, 1, 7, encoding, profile)?;
    expanded.add(gkr::relation_legacy_encoded_len(&root_relation)?)?;
    let nr = gkr::bounded_len(&mut r, MAX_VARIABLES, 1)?;
    if nr + 1 != witness_layers.len() {
        return Err(WireError::BadLength);
    }
    let witness_relations = (0..nr)
        .map(|k| {
            let relation = gkr::get_relation_with_profile(&mut r, k.max(1), 6, encoding, profile)?;
            expanded.add(gkr::relation_legacy_encoded_len(&relation)?)?;
            Ok(relation)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let nw = gkr::bounded_len(&mut r, MAX_VARIABLES, 1)?;
    if nw + 1 != table_layers.len() {
        return Err(WireError::BadLength);
    }
    let table_relations = (0..nw)
        .map(|k| {
            let relation = gkr::get_relation_with_profile(&mut r, k.max(1), 6, encoding, profile)?;
            expanded.add(gkr::relation_legacy_encoded_len(&relation)?)?;
            Ok(relation)
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The two supplied source roots may coincide for an identity schedule.
    // The verifier reconstructs/merges its canonical leaf forms independently.
    let size = gkr::bounded_len(&mut r, crate::adamw_pcs_wire::MAX_PACKET_BYTES, 1)?;
    let leaf_bytes = r.take(size)?;
    let mut peek = Reader::new(leaf_bytes);
    peek.take(8)?;
    let roots = peek.read_len()?;
    if roots == 0 || roots > pcs::MAX_ROOTS {
        return Err(WireError::BadLength);
    }
    let leaf_open =
        crate::adamw_pcs_wire::joint_from_bytes_with_encoding(leaf_bytes, roots, encoding)?;
    expanded.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(&leaf_open)?)?;
    r.finish()?;
    Ok(Proof {
        witness_layers,
        table_layers,
        inverses,
        root_relation,
        witness_relations,
        table_relations,
        leaf_open,
    })
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_usize(&mut out, st.wires);
    wire::put_len(&mut out, st.reads.len());
    for &id in &st.reads {
        wire::put_usize(&mut out, id);
    }
    gkr::put_root(&mut out, &st.witness);
    gkr::put_root(&mut out, &st.operands);
    wire::put_bytes(&mut out, &st.context);
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    const MAX_STATEMENT: usize = (1 << MAX_VARIABLES) * 8 + pcs::MAX_CONTEXT + 256;
    if bytes.len() > MAX_STATEMENT {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let wires = r.usize()?;
    let count = gkr::bounded_len(&mut r, 1 << MAX_VARIABLES, 8)?;
    if count == 0 || !count.is_power_of_two() {
        return Err(WireError::BadLength);
    }
    let reads = (0..count)
        .map(|_| r.usize())
        .collect::<Result<Vec<_>, _>>()?;
    let witness = gkr::get_root(&mut r)?;
    let operands = gkr::get_root(&mut r)?;
    let size = gkr::bounded_len(&mut r, pcs::MAX_CONTEXT, 1)?;
    let context = r.take(size)?.to_vec();
    r.finish()?;
    let st = Statement {
        wires,
        reads,
        witness,
        operands,
        context,
    };
    st.dimensions().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn root() -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([7; 32], true),
        }
    }
    fn statement() -> Statement {
        Statement {
            wires: 3,
            reads: vec![2, 0, 2, 1],
            witness: root(),
            operands: root(),
            context: b"fixed-public-program".to_vec(),
        }
    }
    #[test]
    fn fixed_ids_counts_and_challenge_poles() {
        let st = statement();
        assert_eq!(st.reference_counts().unwrap(), vec![1, 1, 2, 0]);
        let (_, rho, alpha) = seed(&st).unwrap();
        assert!(!rho.c1.is_zero());
        for id in 0..st.wires {
            let pole_imag = (rho * E::from(id as u64)).c1;
            assert_ne!(alpha.c1, pole_imag);
        }
        let a = rho * E::from(1u64) + E::from(7u64);
        let b = rho * E::from(2u64) + E::from(7u64);
        assert_ne!(a, b);
        let mut changed = st.clone();
        changed.reads[0] = 1;
        assert_ne!(seed(&st).unwrap().1, seed(&changed).unwrap().1);
        changed.reads[0] = 3;
        assert!(changed.dimensions().is_err());
        let mut missing = st;
        missing.reads.pop();
        assert!(missing.dimensions().is_err());
    }
    #[test]
    fn statement_codec_is_bounded_and_exact() {
        let st = statement();
        let bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(decoded.reads, st.reads);
        let mut trailing = bytes;
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        assert!(from_bytes(b"AWWLPG01").is_err());
        let mut malicious = STATEMENT_MAGIC.to_vec();
        malicious.extend(1u64.to_le_bytes());
        malicious.extend(u64::MAX.to_le_bytes());
        assert!(statement_from_bytes(&malicious).is_err());
    }
}
