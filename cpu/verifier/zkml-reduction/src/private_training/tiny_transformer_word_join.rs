//! Public, verifier-owned first-row word equality schedules for native PCS.
//!
//! One joint opening proves only sum_i r^i*(left_i-right_i)=0, without separate
//! private per-root evaluation claims. All roots, the complete plan digest and
//! full context bind before r. Conditional on committed base-field words and
//! native PCS/Fiat-Shamir assumptions, a false scheduled equality vector gives
//! a nonzero polynomial of degree at most pairs.len()-1. This is not an aggregate
//! 100-bit soundness/privacy theorem. Unmentioned words, storage padding, float
//! legality and authority for the schedule belong to the enclosing verifier.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroCommitment;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_ROOTS: usize = pcs::MAX_ROOTS;
pub const MAX_WORDS: usize = 1 << 14;
pub const MAX_PAIRS: usize = 1 << 20;
pub const MAX_ROLE_BYTES: usize = 128;
pub const MAX_CONTEXT: usize = pcs::MAX_CONTEXT;
pub const MAX_PLAN_BYTES: usize = 8 + 8 + MAX_ROOTS * (8 + MAX_ROLE_BYTES + 8) + 8 + MAX_PAIRS * 32;
pub const MAX_STATEMENT_BYTES: usize = 8 + 32 + 8 + MAX_ROOTS * 41 + 8 + MAX_CONTEXT;
pub const MAX_PROOF_BYTES: usize = crate::adamw_pcs_wire::MAX_PACKET_BYTES + 16;
pub const DOMAIN: &[u8] = b"MARIN-TINY792-PUBLIC-WORD-EQUALITY-v1\0";
const OPEN_CONTEXT: &[u8] = b"tiny792-private-word-equality-one-joint-zero-v1";
const CHALLENGE_ATTEMPTS: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootSlot {
    pub role: String,
    pub words: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub left_slot: usize,
    pub left_index: usize,
    pub right_slot: usize,
    pub right_index: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub slots: Vec<RootSlot>,
    pub pairs: Vec<Pair>,
}
#[derive(Clone)]
pub struct Statement {
    pub plan_sha256: [u8; 32],
    pub roots: Vec<Root>,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Proof {
    pub opening: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Plan,
    Shape,
    Role,
    Index,
    Root,
    Context,
    Challenge,
    Budget,
    Claim,
    Opening,
}

impl Plan {
    pub fn validate(&self) -> Result<(), Error> {
        if self.slots.is_empty()
            || self.slots.len() > MAX_ROOTS
            || self.pairs.is_empty()
            || self.pairs.len() > MAX_PAIRS
        {
            return Err(Error::Shape);
        }
        let mut names = HashSet::new();
        for slot in &self.slots {
            if slot.role.is_empty()
                || slot.role.len() > MAX_ROLE_BYTES
                || !slot.role.bytes().all(|b| b.is_ascii_graphic())
                || !names.insert(slot.role.as_str())
            {
                return Err(Error::Role);
            }
            if slot.words == 0 || slot.words > MAX_WORDS {
                return Err(Error::Shape);
            }
        }
        let mut used = vec![false; self.slots.len()];
        for pair in &self.pairs {
            let left = self.slots.get(pair.left_slot).ok_or(Error::Index)?;
            let right = self.slots.get(pair.right_slot).ok_or(Error::Index)?;
            if pair.left_index >= left.words
                || pair.right_index >= right.words
                || (pair.left_slot == pair.right_slot && pair.left_index == pair.right_index)
            {
                return Err(Error::Index);
            }
            used[pair.left_slot] = true;
            used[pair.right_slot] = true;
        }
        if used.iter().any(|used| !used) {
            return Err(Error::Plan);
        }
        Ok(())
    }
}
pub fn plan_digest(plan: &Plan) -> Result<[u8; 32], Error> {
    plan.validate()?;
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(plan_to_bytes(plan));
    Ok(h.finalize().into())
}
impl Statement {
    pub fn new(plan: &Plan, roots: Vec<Root>, context: Vec<u8>) -> Result<Self, Error> {
        let value = Self {
            plan_sha256: plan_digest(plan)?,
            roots,
            context,
        };
        value.validate(plan)?;
        Ok(value)
    }
    pub fn validate(&self, plan: &Plan) -> Result<(), Error> {
        if self.plan_sha256 != plan_digest(plan)? {
            return Err(Error::Plan);
        }
        if self.roots.len() != plan.slots.len() {
            return Err(Error::Shape);
        }
        if self.context.is_empty() || self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let mut roots = HashSet::new();
        for root in &self.roots {
            if root.variables != pcs::MIN_VARIABLES
                || !root.commitment.hide
                || root.commitment.root == [0; 32]
                || !roots.insert(root.commitment.root)
            {
                return Err(Error::Root);
            }
            let (rows, columns, _, _) = pcs::geometry(root).map_err(|_| Error::Root)?;
            if rows != 2 || columns != MAX_WORDS {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
pub fn opening_context() -> &'static [u8] {
    OPEN_CONTEXT
}
/// Incremental charges for the complete composition inventory. Every physical
/// root is charged once, even when its column functional happens to be zero.
pub fn opening_charges(plan: &Plan, st: &Statement) -> Result<Vec<(Root, usize)>, Error> {
    st.validate(plan)?;
    Ok(st.roots.iter().cloned().map(|root| (root, 1)).collect())
}

/// Rebuild coefficients only from the independently expected public schedule.
/// Zero r and globally zero functionals are rejected/rederived, at most128
/// attempts; per-root zero functionals remain valid native PCS operands.
pub fn parameters(plan: &Plan, st: &Statement) -> Result<(Vec<Functional>, Transcript), Error> {
    st.validate(plan)?;
    let mut transcript = Transcript::new(DOMAIN);
    transcript.absorb_bytes(&st.plan_sha256);
    transcript.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    transcript.absorb_bytes(&st.context);
    transcript.absorb_bytes(&(st.roots.len() as u64).to_le_bytes());
    transcript.absorb_bytes(&(plan.pairs.len() as u64).to_le_bytes());
    for root in &st.roots {
        transcript.absorb_bytes(&(root.variables as u64).to_le_bytes());
        transcript.absorb_bytes(&[u8::from(root.commitment.hide)]);
        transcript.absorb_bytes(&root.commitment.root);
    }
    for _ in 0..CHALLENGE_ATTEMPTS {
        let r = challenge_goldilocks2(&mut transcript);
        if r.is_zero() {
            continue;
        }
        let mut coefficients = plan
            .slots
            .iter()
            .map(|slot| vec![E::zero(); slot.words])
            .collect::<Vec<_>>();
        let mut coefficient = E::one();
        for pair in &plan.pairs {
            coefficients[pair.left_slot][pair.left_index] += coefficient;
            coefficients[pair.right_slot][pair.right_index] -= coefficient;
            coefficient *= r;
        }
        let forms = st
            .roots
            .iter()
            .zip(coefficients)
            .map(|(root, coefficients)| {
                pcs::coefficient_functional(root, &coefficients).map_err(|_| Error::Root)
            })
            .collect::<Result<Vec<_>, _>>()?;
        match pcs::validate(&st.roots, &forms, OPEN_CONTEXT) {
            Ok(()) => return Ok((forms, transcript)),
            Err(pcs::Error::ZeroFunctional) => continue,
            Err(_) => return Err(Error::Root),
        }
    }
    Err(Error::Challenge)
}

/// Diagnostic only: private witness consistency is not a proof verifier.
pub fn check_values(plan: &Plan, words: &[&[B]]) -> Result<(), Error> {
    plan.validate()?;
    if words.len() != plan.slots.len()
        || words
            .iter()
            .zip(&plan.slots)
            .any(|(words, slot)| words.len() != slot.words)
    {
        return Err(Error::Shape);
    }
    if plan.pairs.iter().any(|pair| {
        words[pair.left_slot][pair.left_index] != words[pair.right_slot][pair.right_index]
    }) {
        return Err(Error::Claim);
    }
    Ok(())
}

fn proof_shape(st: &Statement, proof: &Proof) -> Result<(), Error> {
    proof_shape_with_mode(st, proof, pcs::OpeningMode::Paths)
}
fn proof_shape_with_mode(
    st: &Statement,
    proof: &Proof,
    mode: pcs::OpeningMode,
) -> Result<(), Error> {
    if proof.opening.responses.len() != st.roots.len() {
        return Err(Error::Shape);
    }
    for (root, response) in st.roots.iter().zip(&proof.opening.responses) {
        let (rows, columns, encoded, pad) = pcs::geometry(root).map_err(|_| Error::Root)?;
        let depth = encoded.trailing_zeros() as usize;
        if response.blended.len() != columns + pad
            || response.code_test.len() != columns + pad
            || response.queries.len() != pcs::QUERIES
            || response.queries.iter().any(|q| {
                q.index >= encoded
                    || q.original.len() != rows
                    || q.original_path.len()
                        != if mode == pcs::OpeningMode::Paths {
                            depth
                        } else {
                            0
                        }
                    || q.mask_path.len()
                        != if mode == pcs::OpeningMode::Paths {
                            depth
                        } else {
                            0
                        }
                    || q.code_blind_path.len()
                        != if mode == pcs::OpeningMode::Paths {
                            depth
                        } else {
                            0
                        }
            })
        {
            return Err(Error::Shape);
        }
    }
    Ok(())
}
pub fn verify(plan: &Plan, expected: &Statement, proof: &Proof) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    verify_with_backend(plan, expected, proof, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)
}
pub fn verify_with_backend(
    plan: &Plan,
    expected: &Statement,
    proof: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let (forms, mut transcript) = parameters(plan, expected)?;
    proof_shape_with_mode(expected, proof, backend.mode())?;
    backend
        .verify(
            &expected.roots,
            &forms,
            E::zero(),
            OPEN_CONTEXT,
            &proof.opening,
            &mut transcript,
        )
        .map_err(|_| Error::Opening)
}

pub fn plan_to_bytes(plan: &Plan) -> Vec<u8> {
    let mut out = b"TTWJPL01".to_vec();
    wire::put_len(&mut out, plan.slots.len());
    for slot in &plan.slots {
        wire::put_bytes(&mut out, slot.role.as_bytes());
        wire::put_usize(&mut out, slot.words);
    }
    wire::put_len(&mut out, plan.pairs.len());
    for pair in &plan.pairs {
        for index in [
            pair.left_slot,
            pair.left_index,
            pair.right_slot,
            pair.right_index,
        ] {
            wire::put_usize(&mut out, index);
        }
    }
    out
}
fn length(reader: &mut Reader<'_>, maximum: usize, stride: usize) -> Result<usize, WireError> {
    let n = reader.read_len()?;
    if n > maximum || n > reader.remaining() / stride {
        return Err(WireError::BadLength);
    }
    Ok(n)
}
fn blob<'a>(reader: &mut Reader<'a>, maximum: usize) -> Result<&'a [u8], WireError> {
    let n = length(reader, maximum, 1)?;
    reader.take(n)
}
pub fn plan_from_bytes(data: &[u8]) -> Result<Plan, WireError> {
    if data.len() > MAX_PLAN_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(data);
    if reader.take(8)? != b"TTWJPL01" {
        return Err(WireError::BadFraming);
    }
    let n = length(&mut reader, MAX_ROOTS, 17)?;
    let mut slots = Vec::with_capacity(n);
    for _ in 0..n {
        let role = std::str::from_utf8(blob(&mut reader, MAX_ROLE_BYTES)?)
            .map_err(|_| WireError::NonCanonical)?
            .to_owned();
        let words = reader.usize()?;
        slots.push(RootSlot { role, words });
    }
    let n = length(&mut reader, MAX_PAIRS, 32)?;
    let mut pairs = Vec::with_capacity(n);
    for _ in 0..n {
        pairs.push(Pair {
            left_slot: reader.usize()?,
            left_index: reader.usize()?,
            right_slot: reader.usize()?,
            right_index: reader.usize()?,
        });
    }
    reader.finish()?;
    let plan = Plan { slots, pairs };
    plan.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(plan)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"TTWJST01".to_vec();
    wire::put_arr32(&mut out, &st.plan_sha256);
    wire::put_len(&mut out, st.roots.len());
    for root in &st.roots {
        wire::put_usize(&mut out, root.variables);
        wire::put_bool(&mut out, root.commitment.hide);
        wire::put_arr32(&mut out, &root.commitment.root);
    }
    wire::put_bytes(&mut out, &st.context);
    out
}
pub fn statement_from_bytes(plan: &Plan, data: &[u8]) -> Result<Statement, WireError> {
    plan.validate().map_err(|_| WireError::NonCanonical)?;
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(data);
    if reader.take(8)? != b"TTWJST01" {
        return Err(WireError::BadFraming);
    }
    let plan_sha256 = reader.arr32()?;
    let n = length(&mut reader, MAX_ROOTS, 41)?;
    if n != plan.slots.len() {
        return Err(WireError::BadLength);
    }
    let mut roots = Vec::with_capacity(n);
    for _ in 0..n {
        let variables = reader.usize()?;
        let hide = reader.bool()?;
        let digest = reader.arr32()?;
        roots.push(Root {
            variables,
            commitment: LigeroCommitment::with_hiding(digest, hide),
        });
    }
    let context = blob(&mut reader, MAX_CONTEXT)?.to_vec();
    reader.finish()?;
    let st = Statement {
        plan_sha256,
        roots,
        context,
    };
    st.validate(plan).map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
/// Exact native payload size for the expected fixed geometry. At32 roots it is
/// 67,013,392bytes, within the existing64MiB native decoder's unchanged bound.
pub fn native_proof_bytes(plan: &Plan, st: &Statement) -> Result<usize, Error> {
    st.validate(plan)?;
    let mut total = 16usize;
    for root in &st.roots {
        let (rows, columns, encoded, pad) = pcs::geometry(root).map_err(|_| Error::Root)?;
        let depth = encoded.trailing_zeros() as usize;
        let query = 8 + 8 + rows * 8 + 3 * (8 + depth * 32) + 2 * (16 + pcs::MASK_NONCE_BYTES);
        total = total
            .checked_add(64 + 24 + 2 * (columns + pad) * 16 + pcs::QUERIES * query)
            .ok_or(Error::Shape)?;
    }
    if total > crate::adamw_pcs_wire::MAX_PACKET_BYTES {
        return Err(Error::Shape);
    }
    Ok(total)
}
use crate::adamw_pcs_wire::PcsEncoding;
fn proof_magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    match encoding {
        PcsEncoding::LegacyV3 => b"TTWJPR01",
        PcsEncoding::CompactV4 => b"TTWJPR04",
    }
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    proof_to_bytes_with_pcs_encoding(proof, PcsEncoding::LegacyV3)
}
pub fn proof_to_compact_bytes(proof: &Proof) -> Vec<u8> {
    proof_to_bytes_with_pcs_encoding(proof, PcsEncoding::CompactV4)
}
pub fn proof_to_bytes_with_pcs_encoding(proof: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    proof_append_with_pcs_encoding(&mut out, proof, encoding);
    out
}
pub(crate) fn proof_append_with_pcs_encoding(
    out: &mut Vec<u8>,
    proof: &Proof,
    encoding: PcsEncoding,
) {
    out.extend_from_slice(proof_magic(encoding));
    crate::adamw_logup_gkr::put_joint_with_pcs_encoding(out, &proof.opening, encoding);
}
pub fn proof_from_bytes(
    plan: &Plan,
    expected: &Statement,
    data: &[u8],
) -> Result<Proof, WireError> {
    proof_from_bytes_with_pcs_encoding(plan, expected, data, PcsEncoding::LegacyV3)
}
pub fn proof_from_compact_bytes(
    plan: &Plan,
    expected: &Statement,
    data: &[u8],
) -> Result<Proof, WireError> {
    proof_from_bytes_with_pcs_encoding(plan, expected, data, PcsEncoding::CompactV4)
}
pub fn proof_from_bytes_with_pcs_encoding(
    plan: &Plan,
    expected: &Statement,
    data: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    proof_from_bytes_with_opening_mode(plan, expected, data, encoding, pcs::OpeningMode::Paths)
}
pub fn proof_from_bytes_with_opening_mode(
    plan: &Plan,
    expected: &Statement,
    data: &[u8],
    encoding: PcsEncoding,
    mode: pcs::OpeningMode,
) -> Result<Proof, WireError> {
    let mut expected_size =
        native_proof_bytes(plan, expected).map_err(|_| WireError::NonCanonical)?;
    if mode == pcs::OpeningMode::Multiproof {
        let path_bytes = expected.roots.iter().try_fold(0usize, |n, root| {
            let depth = pcs::geometry(root)
                .map_err(|_| WireError::NonCanonical)?
                .2
                .trailing_zeros() as usize;
            n.checked_add(pcs::QUERIES * 3 * depth * 32)
                .ok_or(WireError::BadLength)
        })?;
        expected_size = expected_size
            .checked_sub(path_bytes)
            .ok_or(WireError::BadLength)?;
    }
    if data.len() > MAX_PROOF_BYTES
        || (encoding == PcsEncoding::LegacyV3 && data.len() != expected_size + 16)
    {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(data);
    if reader.take(8)? != proof_magic(encoding) {
        return Err(WireError::BadFraming);
    }
    let payload = blob(&mut reader, crate::adamw_pcs_wire::MAX_PACKET_BYTES)?;
    if encoding == PcsEncoding::LegacyV3 && payload.len() != expected_size {
        return Err(WireError::BadLength);
    }
    let proof = Proof {
        opening: crate::adamw_pcs_wire::joint_from_bytes_with_encoding(
            payload,
            expected.roots.len(),
            encoding,
        )?,
    };
    reader.finish()?;
    if crate::adamw_pcs_wire::joint_legacy_encoded_len(&proof.opening)? != expected_size {
        return Err(WireError::BadLength);
    }
    proof_shape_with_mode(expected, &proof, mode).map_err(|_| WireError::NonCanonical)?;
    Ok(proof)
}

#[cfg(test)]
mod compact_codec_tests {
    use super::*;
    use ark_ff::Zero;
    #[test]
    fn compact_word_join_roundtrip_preserves_exact_legacy_geometry_and_version() {
        // Exact geometry, synthetic values/paths only: not an accepted proof.
        let plan = Plan {
            slots: vec![RootSlot {
                role: "codec".into(),
                words: 2,
            }],
            pairs: vec![Pair {
                left_slot: 0,
                left_index: 0,
                right_slot: 0,
                right_index: 1,
            }],
        };
        let root = Root {
            variables: pcs::MIN_VARIABLES,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([7; 32], true),
        };
        let expected = Statement {
            plan_sha256: plan_digest(&plan).unwrap(),
            roots: vec![root.clone()],
            context: b"codec-only".to_vec(),
        };
        let (rows, columns, encoded, pad) = pcs::geometry(&root).unwrap();
        let path = vec![[9; 32]; encoded.trailing_zeros() as usize];
        let query = pcs::Query {
            index: 0,
            original: vec![B::zero(); rows],
            original_path: path.clone(),
            mask: E::zero(),
            mask_nonce: [0; pcs::MASK_NONCE_BYTES],
            mask_path: path.clone(),
            code_blind: E::zero(),
            code_blind_nonce: [0; pcs::MASK_NONCE_BYTES],
            code_blind_path: path,
        };
        let proof = Proof {
            opening: pcs::Proof {
                responses: vec![pcs::Response {
                    mask_root: [2; 32],
                    blended: vec![E::zero(); columns + pad],
                    code_blind_root: [3; 32],
                    code_test: vec![E::zero(); columns + pad],
                    queries: vec![query; pcs::QUERIES],
                }],
            },
        };
        let legacy = proof_to_bytes(&proof);
        assert_eq!(
            legacy.len(),
            native_proof_bytes(&plan, &expected).unwrap() + 16
        );
        assert_eq!(
            proof_to_bytes(&proof_from_bytes(&plan, &expected, &legacy).unwrap()),
            legacy
        );
        let compact = proof_to_compact_bytes(&proof);
        let decoded = proof_from_compact_bytes(&plan, &expected, &compact).unwrap();
        assert_eq!(proof_to_bytes(&decoded), legacy);
        assert_eq!(proof_to_compact_bytes(&decoded), compact);
        assert!(proof_from_bytes(&plan, &expected, &compact).is_err());
        assert!(proof_from_compact_bytes(&plan, &expected, &legacy).is_err());
        let mut mixed = compact.clone();
        mixed[23] = b'3';
        assert!(proof_from_compact_bytes(&plan, &expected, &mixed).is_err());
        let mut oversized = compact.clone();
        oversized[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(proof_from_compact_bytes(&plan, &expected, &oversized).is_err());
        let mut trailing = compact;
        trailing.push(0);
        assert!(proof_from_compact_bytes(&plan, &expected, &trailing).is_err());
    }
}
