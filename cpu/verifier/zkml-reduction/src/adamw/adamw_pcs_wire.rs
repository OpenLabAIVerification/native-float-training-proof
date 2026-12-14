//! Bounded codec for native joint PCS openings. No arithmetic proof backend.
use crate::adamw_native_private_pcs::{self as pcs, Query, Response, Root};
use crate::hash_pcs::LigeroCommitment;
use crate::proof_codec::{get_b, get_e, put_b, put_e};
use std::collections::{HashMap, HashSet, hash_map::Entry};
use zkml_verifier::wire::{self, Reader, WireError};
const JOINT_MAGIC: &[u8; 8] = b"OP3NPJ03";
const COMPACT_JOINT_MAGIC: &[u8; 8] = b"OP3NPJ04";
pub const MAX_PACKET_BYTES: usize = 64 << 20;
const MAX_PATH_NODES: usize = 24;
const MAX_DICTIONARY_NODES: usize = 3 * pcs::QUERIES * MAX_PATH_NODES;
// Each accepted path is bounded before allocation. Even when every digest is
// distinct, its dictionary index fits the fixed-width little-endian reference.
const _: () = assert!(MAX_DICTIONARY_NODES <= u16::MAX as usize + 1);

/// Explicit transport choice only. The compact decoder reconstructs the SAME
/// Proof/Response/Query fields, including all 896 query occurrences and paths.
/// Roots, entropy, transcript binding and cryptographic verification do not
/// depend on this choice. Legacy entry points remain byte-identical v3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PcsEncoding {
    #[default]
    LegacyV3,
    CompactV4,
}
impl PcsEncoding {
    fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::LegacyV3 => JOINT_MAGIC,
            Self::CompactV4 => COMPACT_JOINT_MAGIC,
        }
    }
}
fn length(r: &mut Reader<'_>, maximum: usize, stride: usize) -> Result<usize, WireError> {
    let n = r.read_len()?;
    if n > maximum || n > r.remaining() / stride {
        return Err(WireError::BadLength);
    }
    Ok(n)
}
fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = r.arr32()?;
    let value = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(root, hide),
    };
    pcs::geometry(&value).map_err(|_| WireError::NonCanonical)?;
    Ok(value)
}
fn put_joint(out: &mut Vec<u8>, p: &pcs::Proof) {
    wire::put_len(out, p.responses.len());
    for response in &p.responses {
        wire::put_arr32(out, &response.mask_root);
        wire::put_arr32(out, &response.code_blind_root);
        wire::put_len(out, response.blended.len());
        for &x in &response.blended {
            put_e(out, x);
        }
        wire::put_len(out, response.code_test.len());
        for &x in &response.code_test {
            put_e(out, x);
        }
        wire::put_len(out, response.queries.len());
        for q in &response.queries {
            wire::put_usize(out, q.index);
            wire::put_len(out, q.original.len());
            for &x in &q.original {
                put_b(out, x);
            }
            wire::put_len(out, q.original_path.len());
            for h in &q.original_path {
                wire::put_arr32(out, h);
            }
            put_e(out, q.mask);
            out.extend_from_slice(&q.mask_nonce);
            wire::put_len(out, q.mask_path.len());
            for h in &q.mask_path {
                wire::put_arr32(out, h);
            }
            put_e(out, q.code_blind);
            out.extend_from_slice(&q.code_blind_nonce);
            wire::put_len(out, q.code_blind_path.len());
            for h in &q.code_blind_path {
                wire::put_arr32(out, h);
            }
        }
    }
}
fn get_path(r: &mut Reader<'_>) -> Result<Vec<[u8; 32]>, WireError> {
    let n = length(r, 24, 32)?;
    (0..n).map(|_| r.arr32()).collect()
}
fn get_joint(r: &mut Reader<'_>, expected: usize) -> Result<pcs::Proof, WireError> {
    let n = length(r, pcs::MAX_ROOTS, 40)?;
    if n != expected {
        return Err(WireError::BadLength);
    }
    let mut responses = Vec::with_capacity(n);
    for _ in 0..n {
        let mask_root = r.arr32()?;
        let code_blind_root = r.arr32()?;
        let nv = length(r, 1 << 18, 16)?;
        let blended = (0..nv).map(|_| get_e(r)).collect::<Result<_, _>>()?;
        let nt = length(r, 1 << 18, 16)?;
        let code_test = (0..nt).map(|_| get_e(r)).collect::<Result<_, _>>()?;
        let nq = length(r, pcs::QUERIES, 64)?;
        if nq != pcs::QUERIES {
            return Err(WireError::BadLength);
        }
        let mut queries = Vec::with_capacity(nq);
        for _ in 0..nq {
            let index = r.usize()?;
            if index >= (1 << 20) {
                return Err(WireError::BadLength);
            }
            let nc = length(r, 1 << 12, 8)?;
            let original = (0..nc).map(|_| get_b(r)).collect::<Result<_, _>>()?;
            let original_path = get_path(r)?;
            let mask = get_e(r)?;
            let mask_nonce = r
                .take(pcs::MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            let mask_path = get_path(r)?;
            let code_blind = get_e(r)?;
            let code_blind_nonce = r
                .take(pcs::MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            let code_blind_path = get_path(r)?;
            queries.push(Query {
                index,
                original,
                original_path,
                mask,
                mask_nonce,
                mask_path,
                code_blind,
                code_blind_nonce,
                code_blind_path,
            });
        }
        responses.push(Response {
            mask_root,
            blended,
            code_blind_root,
            code_test,
            queries,
        });
    }
    Ok(pcs::Proof { responses })
}
pub fn joint_to_bytes(proof: &pcs::Proof) -> Vec<u8> {
    joint_to_bytes_with_encoding(proof, PcsEncoding::LegacyV3)
}
pub fn joint_from_bytes(bytes: &[u8], expected_roots: usize) -> Result<pcs::Proof, WireError> {
    joint_from_bytes_with_encoding(bytes, expected_roots, PcsEncoding::LegacyV3)
}

/// Encode a transport version explicitly; v3 is still the production default.
/// Like the legacy encoder this serializes an already constructed proof, not
/// untrusted bytes. Compact input must obey the admitted query/path bounds.
pub fn joint_to_bytes_with_encoding(proof: &pcs::Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    joint_append_with_encoding(&mut out, proof, encoding);
    out
}
/// Append the same complete framed encoding without an intermediate byte Vec.
/// Existing destination bytes are preserved, including an outer length prefix.
/// This is an encoder-only helper; mathematical and byte verifiers are unchanged.
pub(crate) fn joint_append_with_encoding(
    out: &mut Vec<u8>,
    proof: &pcs::Proof,
    encoding: PcsEncoding,
) {
    out.extend_from_slice(encoding.magic());
    match encoding {
        PcsEncoding::LegacyV3 => put_joint(out, proof),
        PcsEncoding::CompactV4 => put_compact_joint(out, proof),
    }
}
pub fn joint_from_bytes_with_encoding(
    bytes: &[u8],
    expected_roots: usize,
    encoding: PcsEncoding,
) -> Result<pcs::Proof, WireError> {
    if bytes.len() > MAX_PACKET_BYTES || expected_roots == 0 || expected_roots > pcs::MAX_ROOTS {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != encoding.magic() {
        return Err(WireError::BadFraming);
    }
    let p = match encoding {
        PcsEncoding::LegacyV3 => get_joint(&mut r, expected_roots)?,
        PcsEncoding::CompactV4 => get_compact_joint(&mut r, expected_roots)?,
    };
    r.finish()?;
    Ok(p)
}

pub fn joint_to_compact_bytes(proof: &pcs::Proof) -> Vec<u8> {
    joint_to_bytes_with_encoding(proof, PcsEncoding::CompactV4)
}
pub fn joint_from_compact_bytes(
    bytes: &[u8],
    expected_roots: usize,
) -> Result<pcs::Proof, WireError> {
    joint_from_bytes_with_encoding(bytes, expected_roots, PcsEncoding::CompactV4)
}

/// Exact legacy wire length without allocating its byte representation. Outer
/// codecs use this to retain their historical expanded-size admission limits.
pub fn joint_legacy_encoded_len(proof: &pcs::Proof) -> Result<usize, WireError> {
    fn add(total: &mut usize, count: usize, stride: usize) -> Result<(), WireError> {
        let bytes = count.checked_mul(stride).ok_or(WireError::BadLength)?;
        *total = total.checked_add(bytes).ok_or(WireError::BadLength)?;
        Ok(())
    }
    let mut total = 16usize; // magic and response count
    for response in &proof.responses {
        add(&mut total, 1, 88)?; // roots, vector lengths and query count
        add(&mut total, response.blended.len(), 16)?;
        add(&mut total, response.code_test.len(), 16)?;
        add(&mut total, response.queries.len(), 104)?;
        for query in &response.queries {
            add(&mut total, query.original.len(), 8)?;
            for path in [
                &query.original_path,
                &query.mask_path,
                &query.code_blind_path,
            ] {
                add(&mut total, path.len(), 32)?;
            }
        }
    }
    Ok(total)
}

fn put_compact_path(
    out: &mut Vec<u8>,
    path: &[[u8; 32]],
    references: &[[u8; 2]],
    cursor: &mut usize,
) {
    wire::put_len(out, path.len());
    let end = *cursor + path.len();
    // These are the same canonical little-endian u16 references as before.
    // The first traversal cached them in exactly this path/query order.
    out.extend_from_slice(references[*cursor..end].as_flattened());
    *cursor = end;
}
fn put_compact_joint(out: &mut Vec<u8>, p: &pcs::Proof) {
    wire::put_len(out, p.responses.len());
    for response in &p.responses {
        wire::put_arr32(out, &response.mask_root);
        wire::put_arr32(out, &response.code_blind_root);
        wire::put_len(out, response.blended.len());
        for &x in &response.blended {
            put_e(out, x);
        }
        wire::put_len(out, response.code_test.len());
        for &x in &response.code_test {
            put_e(out, x);
        }
        // Validate the existing encoder bounds before reserving the temporary
        // reference cache. At most 64,512 references (129,024 bytes) are held.
        assert!(response.queries.len() <= pcs::QUERIES);
        let reference_count = response
            .queries
            .iter()
            .flat_map(|query| {
                [
                    &query.original_path,
                    &query.mask_path,
                    &query.code_blind_path,
                ]
            })
            .map(|path| {
                assert!(path.len() <= MAX_PATH_NODES);
                path.len()
            })
            .sum();
        let mut references = Vec::with_capacity(reference_count);
        // The measured baseline repeatedly grew both containers. Reserve at
        // most the public path-occurrence bound for this response, avoiding
        // growth/rehashing; all three temporaries are dropped each response.
        let mut table = Vec::with_capacity(reference_count);
        let mut indices = HashMap::with_capacity(reference_count);
        // First appearance and query traversal remain original/mask/blinder.
        // Entry avoids contains+insert on new nodes; the cached references avoid
        // hashing every digest again during output. The hasher is unchanged.
        for query in &response.queries {
            for path in [
                &query.original_path,
                &query.mask_path,
                &query.code_blind_path,
            ] {
                for &node in path {
                    let reference = match indices.entry(node) {
                        Entry::Occupied(entry) => *entry.get(),
                        Entry::Vacant(entry) => {
                            let reference =
                                u16::try_from(table.len()).expect("bounded path dictionary");
                            table.push(node);
                            entry.insert(reference);
                            reference
                        }
                    };
                    references.push(reference.to_le_bytes());
                }
            }
        }
        wire::put_len(out, table.len());
        out.extend_from_slice(table.as_slice().as_flattened());
        wire::put_len(out, response.queries.len());
        let mut cursor = 0;
        for q in &response.queries {
            wire::put_usize(out, q.index);
            wire::put_len(out, q.original.len());
            for &x in &q.original {
                put_b(out, x);
            }
            put_compact_path(out, &q.original_path, &references, &mut cursor);
            put_e(out, q.mask);
            out.extend_from_slice(&q.mask_nonce);
            put_compact_path(out, &q.mask_path, &references, &mut cursor);
            put_e(out, q.code_blind);
            out.extend_from_slice(&q.code_blind_nonce);
            put_compact_path(out, &q.code_blind_path, &references, &mut cursor);
        }
        debug_assert_eq!(cursor, references.len());
    }
}

fn get_compact_path(
    r: &mut Reader<'_>,
    table: &[[u8; 32]],
    introduced: &mut usize,
    expanded: &mut LegacySizeBudget,
) -> Result<Vec<[u8; 32]>, WireError> {
    let n = length(r, MAX_PATH_NODES, 2)?;
    // Charge the EXPANDED v3 digest bytes before allocating this path.
    expanded.charge(n * 32)?;
    let mut path = Vec::with_capacity(n);
    for _ in 0..n {
        let bytes = r.take(2)?;
        let index = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        // Restricted-growth references enforce first-appearance ordering.
        if index > *introduced {
            return Err(WireError::NonCanonical);
        }
        let node = *table.get(index).ok_or(WireError::NonCanonical)?;
        if index == *introduced {
            *introduced += 1;
        }
        path.push(node);
    }
    Ok(path)
}
/// A compact packet cannot admit an object whose legacy representation exceeds
/// the existing packet cap. Charges are derived only from checked decoded
/// lengths, not a prover's size claim; every expansion is charged before reserve.
struct LegacySizeBudget(usize);
impl LegacySizeBudget {
    fn charge(&mut self, bytes: usize) -> Result<(), WireError> {
        self.0 = self.0.checked_add(bytes).ok_or(WireError::BadLength)?;
        if self.0 > MAX_PACKET_BYTES {
            return Err(WireError::BadLength);
        }
        Ok(())
    }
}
fn get_compact_joint(r: &mut Reader<'_>, expected: usize) -> Result<pcs::Proof, WireError> {
    let n = length(r, pcs::MAX_ROOTS, 40)?;
    if n != expected {
        return Err(WireError::BadLength);
    }
    // Legacy framing magic and response count.
    let mut expanded = LegacySizeBudget(16);
    let mut responses = Vec::with_capacity(n);
    for _ in 0..n {
        // Two roots, two vector lengths and one query count in legacy v3.
        expanded.charge(64 + 3 * 8)?;
        let mask_root = r.arr32()?;
        let code_blind_root = r.arr32()?;
        let nv = length(r, 1 << 18, 16)?;
        expanded.charge(nv * 16)?;
        let blended = (0..nv).map(|_| get_e(r)).collect::<Result<_, _>>()?;
        let nt = length(r, 1 << 18, 16)?;
        expanded.charge(nt * 16)?;
        let code_test = (0..nt).map(|_| get_e(r)).collect::<Result<_, _>>()?;
        // Check BOTH the public path-node budget and bytes/32 BEFORE reserve.
        let nodes = length(r, MAX_DICTIONARY_NODES, 32)?;
        let mut table = Vec::with_capacity(nodes);
        let mut seen = HashSet::with_capacity(nodes);
        for _ in 0..nodes {
            let node = r.arr32()?;
            if !seen.insert(node) {
                return Err(WireError::NonCanonical);
            }
            table.push(node);
        }
        // Every query has at least 104 encoded bytes even with empty vectors.
        let nq = length(r, pcs::QUERIES, 104)?;
        if nq != pcs::QUERIES {
            return Err(WireError::BadLength);
        }
        // Index, original length, three path lengths, two E values and nonces.
        expanded.charge(nq * 104)?;
        let mut queries = Vec::with_capacity(nq);
        let mut introduced = 0;
        for _ in 0..nq {
            let index = r.usize()?;
            if index >= (1 << 20) {
                return Err(WireError::BadLength);
            }
            let nc = length(r, 1 << 12, 8)?;
            expanded.charge(nc * 8)?;
            let original = (0..nc).map(|_| get_b(r)).collect::<Result<_, _>>()?;
            let original_path = get_compact_path(r, &table, &mut introduced, &mut expanded)?;
            let mask = get_e(r)?;
            let mask_nonce = r
                .take(pcs::MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            let mask_path = get_compact_path(r, &table, &mut introduced, &mut expanded)?;
            let code_blind = get_e(r)?;
            let code_blind_nonce = r
                .take(pcs::MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            let code_blind_path = get_compact_path(r, &table, &mut introduced, &mut expanded)?;
            queries.push(Query {
                index,
                original,
                original_path,
                mask,
                mask_nonce,
                mask_path,
                code_blind,
                code_blind_nonce,
                code_blind_path,
            });
        }
        // No unreferenced digest is allowed to create another byte spelling.
        if introduced != table.len() {
            return Err(WireError::NonCanonical);
        }
        responses.push(Response {
            mask_root,
            blended,
            code_blind_root,
            code_test,
            queries,
        });
    }
    Ok(pcs::Proof { responses })
}

#[cfg(test)]
#[path = "adamw_pcs_wire_compact_tests.rs"]
mod compact_tests;
