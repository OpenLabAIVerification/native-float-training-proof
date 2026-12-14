//! Explicit native positional Merkle multiproof for existing joint PCS openings.
//!
//! The data, roots, transcript/query sequence, RS tests and aggregate equation
//! are unchanged. Authentication hashes each required parent only once instead
//! of expanding and checking 896 separate paths. This is not tree merging.
use super::*;
use crate::proof_codec::{get_b, get_e, put_b, put_e};
use std::collections::{BTreeMap, BTreeSet};
use zkml_verifier::wire::{self, Reader, WireError};

const MAGIC: &[u8; 8] = b"OP3NPM01";
pub const MAX_PACKET_BYTES: usize = crate::adamw_pcs_wire::MAX_PACKET_BYTES;
const MAX_FRONTIER: usize = QUERIES * 24;
type Hash = [u8; 32];

#[derive(Clone, Debug)]
pub struct Frontiers {
    pub original: Vec<Hash>,
    pub mask: Vec<Hash>,
    pub code_blind: Vec<Hash>,
}
/// Every Query retains its original occurrence/order and leaf data. Its three
/// path vectors are empty by construction and required empty by the verifier.
#[derive(Clone, Debug)]
pub struct Proof {
    pub data: super::Proof,
    pub frontiers: Vec<Frontiers>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuthenticationStats {
    pub responses: usize,
    pub query_occurrences: usize,
    pub leaf_hashes: usize,
    pub parent_hashes: usize,
    pub frontier_hashes: usize,
}
#[derive(Clone, Copy)]
enum Kind {
    Original,
    Mask,
    CodeBlind,
}
fn leaf(q: &Query, kind: Kind) -> Hash {
    match kind {
        Kind::Original => hash_col(&q.original),
        Kind::Mask => hash_private_mask_leaf(&q.mask, &q.mask_nonce),
        Kind::CodeBlind => hash_private_mask_leaf(&q.code_blind, &q.code_blind_nonce),
    }
}
fn same_leaf(a: &Query, b: &Query, kind: Kind) -> bool {
    match kind {
        Kind::Original => a.original == b.original,
        Kind::Mask => a.mask == b.mask && a.mask_nonce == b.mask_nonce,
        Kind::CodeBlind => a.code_blind == b.code_blind && a.code_blind_nonce == b.code_blind_nonce,
    }
}
fn unique_indices(queries: &[Query], encoded: usize) -> Result<BTreeSet<usize>, Error> {
    if queries.len() != QUERIES || queries.iter().any(|q| q.index >= encoded) {
        return Err(Error::Shape);
    }
    Ok(queries.iter().map(|q| q.index).collect())
}
/// Canonical order is height first, then ascending missing-sibling position.
/// Positions are derived from all query indices; they are never supplied on wire.
fn positions(indices: &BTreeSet<usize>, depth: usize) -> Vec<(usize, usize)> {
    let mut active = indices.clone();
    let mut result = Vec::new();
    for height in 0..depth {
        for &index in &active {
            if !active.contains(&(index ^ 1)) {
                result.push((height, index ^ 1));
            }
        }
        active = active.into_iter().map(|i| i >> 1).collect();
    }
    result
}
/// Canonical live-tree node coordinates for direct proof generation. This
/// utility returns positions only; it neither authenticates a proof nor changes
/// the transcript query sequence. Duplicate occurrences remain in the proof.
pub fn frontier_positions(indices: &[usize], encoded: usize) -> Result<Vec<(usize, usize)>, Error> {
    if !encoded.is_power_of_two()
        || encoded.trailing_zeros() as usize > MAX_VARIABLES + 1
        || indices.len() != QUERIES
        || indices.iter().any(|&i| i >= encoded)
    {
        return Err(Error::Shape);
    }
    Ok(positions(
        &indices.iter().copied().collect(),
        encoded.trailing_zeros() as usize,
    ))
}
fn leaves(queries: &[Query], kind: Kind) -> Result<BTreeMap<usize, Hash>, Error> {
    let mut first = BTreeMap::<usize, usize>::new();
    let mut result = BTreeMap::new();
    for (i, query) in queries.iter().enumerate() {
        if let Some(&earlier) = first.get(&query.index) {
            if !same_leaf(query, &queries[earlier], kind) {
                return Err(Error::Merkle);
            }
        } else {
            first.insert(query.index, i);
            result.insert(query.index, leaf(query, kind));
        }
    }
    Ok(result)
}
/// The optional known map is used only for checked legacy conversion; ordinary
/// verification keeps just two tree levels, never expanded per-query paths.
fn authenticate_tree(
    queries: &[Query],
    kind: Kind,
    depth: usize,
    frontier: &[Hash],
    root: Hash,
    mut known: Option<&mut BTreeMap<(usize, usize), Hash>>,
) -> Result<AuthenticationStats, Error> {
    let mut current = leaves(queries, kind)?;
    let expected = positions(&current.keys().copied().collect(), depth);
    if frontier.len() != expected.len() {
        return Err(Error::Merkle);
    }
    let mut stats = AuthenticationStats {
        leaf_hashes: current.len(),
        frontier_hashes: frontier.len(),
        ..Default::default()
    };
    if let Some(map) = known.as_mut() {
        map.extend(current.iter().map(|(&i, &h)| ((0, i), h)));
        map.extend(expected.iter().copied().zip(frontier.iter().copied()));
    }
    let mut cursor = 0;
    for height in 0..depth {
        let mut next = BTreeMap::new();
        for (&index, hash) in &current {
            if next.contains_key(&(index >> 1)) {
                continue;
            }
            let sibling = if let Some(sibling) = current.get(&(index ^ 1)) {
                *sibling
            } else {
                if expected.get(cursor) != Some(&(height, index ^ 1)) {
                    return Err(Error::Merkle);
                }
                let value = frontier[cursor];
                cursor += 1;
                value
            };
            let parent = if index & 1 == 0 {
                crate::hash_pcs::hash_pair(hash, &sibling)
            } else {
                crate::hash_pcs::hash_pair(&sibling, hash)
            };
            next.insert(index >> 1, parent);
            stats.parent_hashes += 1;
        }
        if let Some(map) = known.as_mut() {
            map.extend(next.iter().map(|(&i, &h)| ((height + 1, i), h)));
        }
        current = next;
    }
    if cursor != frontier.len() || current.len() != 1 || current.get(&0) != Some(&root) {
        return Err(Error::Merkle);
    }
    Ok(stats)
}
fn add(stats: &mut AuthenticationStats, x: AuthenticationStats) {
    stats.responses += x.responses;
    stats.query_occurrences += x.query_occurrences;
    stats.leaf_hashes += x.leaf_hashes;
    stats.parent_hashes += x.parent_hashes;
    stats.frontier_hashes += x.frontier_hashes;
}
fn path(q: &Query, kind: Kind) -> &[Hash] {
    match kind {
        Kind::Original => &q.original_path,
        Kind::Mask => &q.mask_path,
        Kind::CodeBlind => &q.code_blind_path,
    }
}
fn compress_tree(
    queries: &[Query],
    kind: Kind,
    encoded: usize,
    root: Hash,
) -> Result<Vec<Hash>, Error> {
    let depth = encoded.trailing_zeros() as usize;
    let indices = unique_indices(queries, encoded)?;
    let mut nodes = BTreeMap::new();
    for q in queries {
        let p = path(q, kind);
        if p.len() != depth {
            return Err(Error::Shape);
        }
        for (height, &hash) in p.iter().enumerate() {
            let key = (height, (q.index >> height) ^ 1);
            if nodes.insert(key, hash).is_some_and(|old| old != hash) {
                return Err(Error::Merkle);
            }
        }
    }
    let frontier = positions(&indices, depth)
        .iter()
        .map(|key| nodes.get(key).copied().ok_or(Error::Merkle))
        .collect::<Result<Vec<_>, _>>()?;
    let mut known = BTreeMap::new();
    authenticate_tree(queries, kind, depth, &frontier, root, Some(&mut known))?;
    // All original siblings, including ones omitted because another queried
    // branch determines them, must equal their unique authenticated values.
    if nodes
        .iter()
        .any(|(key, value)| known.get(key) != Some(value))
    {
        return Err(Error::Merkle);
    }
    Ok(frontier)
}
/// Exact size of the canonical legacy expansion, derived entirely from approved
/// geometry and all 896 query occurrences, without constructing any paths.
/// Keep the existing CompactV4 expanded-object admission cap in this profile.
pub fn legacy_expanded_len(roots: &[Root]) -> Result<usize, WireError> {
    if roots.is_empty() || roots.len() > MAX_ROOTS {
        return Err(WireError::BadLength);
    }
    let mut total = 16usize;
    for root in roots {
        let (rows, columns, encoded, pad) = geometry(root).map_err(|_| WireError::NonCanonical)?;
        let depth = encoded.trailing_zeros() as usize;
        let query_bytes = 104usize
            .checked_add(rows.checked_mul(8).ok_or(WireError::BadLength)?)
            .and_then(|n| n.checked_add(depth.checked_mul(96)?))
            .ok_or(WireError::BadLength)?;
        let response = columns
            .checked_add(pad)
            .and_then(|n| n.checked_mul(32))
            .and_then(|n| n.checked_add(88))
            .and_then(|n| n.checked_add(QUERIES.checked_mul(query_bytes)?))
            .ok_or(WireError::BadLength)?;
        total = total.checked_add(response).ok_or(WireError::BadLength)?;
        if total > MAX_PACKET_BYTES {
            return Err(WireError::BadLength);
        }
    }
    Ok(total)
}

/// Checked conversion of the same existing proof. It neither calls the prover
/// nor spends/resets any opening. Even redundant legacy siblings are checked.
pub fn from_legacy(roots: &[Root], proof: &super::Proof) -> Result<Proof, Error> {
    legacy_expanded_len(roots).map_err(|_| Error::Shape)?;
    if roots.is_empty() || roots.len() > MAX_ROOTS || roots.len() != proof.responses.len() {
        return Err(Error::Shape);
    }
    let mut data = Vec::with_capacity(roots.len());
    let mut frontiers = Vec::with_capacity(roots.len());
    for (root, response) in roots.iter().zip(&proof.responses) {
        let (rows, columns, encoded, pad) = geometry(root)?;
        if response.blended.len() != columns + pad
            || response.code_test.len() != columns + pad
            || response.queries.iter().any(|q| q.original.len() != rows)
        {
            return Err(Error::Shape);
        }
        frontiers.push(Frontiers {
            original: compress_tree(
                &response.queries,
                Kind::Original,
                encoded,
                root.commitment.root,
            )?,
            mask: compress_tree(&response.queries, Kind::Mask, encoded, response.mask_root)?,
            code_blind: compress_tree(
                &response.queries,
                Kind::CodeBlind,
                encoded,
                response.code_blind_root,
            )?,
        });
        data.push(Response {
            mask_root: response.mask_root,
            blended: response.blended.clone(),
            code_blind_root: response.code_blind_root,
            code_test: response.code_test.clone(),
            queries: response
                .queries
                .iter()
                .map(|q| Query {
                    index: q.index,
                    original: q.original.clone(),
                    original_path: Vec::new(),
                    mask: q.mask,
                    mask_nonce: q.mask_nonce,
                    mask_path: Vec::new(),
                    code_blind: q.code_blind,
                    code_blind_nonce: q.code_blind_nonce,
                    code_blind_path: Vec::new(),
                })
                .collect(),
        });
    }
    Ok(Proof {
        data: super::Proof { responses: data },
        frontiers,
    })
}
struct Authentication<'a> {
    frontiers: &'a [Frontiers],
    next: usize,
    stats: AuthenticationStats,
}
impl QueryAuthentication for Authentication<'_> {
    fn paths_shape_ok(&self, q: &Query, _depth: usize) -> bool {
        q.original_path.is_empty() && q.mask_path.is_empty() && q.code_blind_path.is_empty()
    }
    fn begin_response(&mut self, root: &Root, response: &Response) -> Result<(), Error> {
        let frontier = self.frontiers.get(self.next).ok_or(Error::Shape)?;
        let depth = geometry(root)?.2.trailing_zeros() as usize;
        for (kind, hashes, expected) in [
            (Kind::Original, &frontier.original, root.commitment.root),
            (Kind::Mask, &frontier.mask, response.mask_root),
            (
                Kind::CodeBlind,
                &frontier.code_blind,
                response.code_blind_root,
            ),
        ] {
            add(
                &mut self.stats,
                authenticate_tree(&response.queries, kind, depth, hashes, expected, None)?,
            );
        }
        self.next += 1;
        self.stats.responses += 1;
        self.stats.query_occurrences += response.queries.len();
        Ok(())
    }
    fn query(
        &mut self,
        _root: &Root,
        _response: &Response,
        _query: &Query,
        _index: usize,
    ) -> Result<(), Error> {
        Ok(())
    }
}
pub fn verify(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
) -> Result<(), Error> {
    verify_with_stats(roots, forms, claim, context, proof, t).map(|_| ())
}
pub fn verify_with_stats(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
) -> Result<AuthenticationStats, Error> {
    verify_parts_with_stats(
        roots,
        forms,
        claim,
        context,
        &proof.data,
        &proof.frontiers,
        t,
    )
}
/// Borrow the pathless native data and canonical frontier vectors without
/// copying them into a temporary owned multiproof. This is the same explicit
/// authentication profile as verify(), not an interchangeable callback.
pub fn verify_parts(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    data: &super::Proof,
    frontiers: &[Frontiers],
    t: &mut Transcript,
) -> Result<(), Error> {
    verify_parts_with_stats(roots, forms, claim, context, data, frontiers, t).map(|_| ())
}
pub fn verify_parts_with_stats(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    data: &super::Proof,
    frontiers: &[Frontiers],
    t: &mut Transcript,
) -> Result<AuthenticationStats, Error> {
    #[cfg(test)]
    if let Some(result) = super::private_composed_simulator::oracle_scope::multiproof(
        roots, forms, claim, context, data, frontiers, t,
    ) {
        return result;
    }
    legacy_expanded_len(roots).map_err(|_| Error::Shape)?;
    if frontiers.len() != roots.len() {
        return Err(Error::Shape);
    }
    let mut auth = Authentication {
        frontiers,
        next: 0,
        stats: Default::default(),
    };
    super::verify_authenticated(roots, forms, claim, context, data, t, &mut auth)?;
    if auth.next != frontiers.len() {
        return Err(Error::Shape);
    }
    Ok(auth.stats)
}

fn shape(roots: &[Root], proof: &Proof) -> Result<(), WireError> {
    shape_parts(roots, &proof.data, &proof.frontiers)
}
/// Exact same canonical bytes, borrowing the two portions of a multiproof.
pub fn encoded_len(roots: &[Root], proof: &Proof) -> Result<usize, WireError> {
    encoded_len_parts(roots, &proof.data, &proof.frontiers)
}
pub fn to_bytes(roots: &[Root], proof: &Proof) -> Result<Vec<u8>, WireError> {
    to_bytes_parts(roots, &proof.data, &proof.frontiers)
}
fn shape_parts(
    roots: &[Root],
    data: &super::Proof,
    frontiers: &[Frontiers],
) -> Result<(), WireError> {
    if roots.is_empty()
        || roots.len() > MAX_ROOTS
        || data.responses.len() != roots.len()
        || frontiers.len() != roots.len()
    {
        return Err(WireError::BadLength);
    }
    legacy_expanded_len(roots)?;
    for ((root, r), f) in roots.iter().zip(&data.responses).zip(frontiers) {
        let (rows, columns, encoded, pad) = geometry(root).map_err(|_| WireError::NonCanonical)?;
        if r.blended.len() != columns + pad
            || r.code_test.len() != columns + pad
            || r.queries.len() != QUERIES
            || r.queries.iter().any(|q| {
                q.index >= encoded
                    || q.original.len() != rows
                    || !q.original_path.is_empty()
                    || !q.mask_path.is_empty()
                    || !q.code_blind_path.is_empty()
            })
        {
            return Err(WireError::NonCanonical);
        }
        let count = positions(
            &r.queries.iter().map(|q| q.index).collect(),
            encoded.trailing_zeros() as usize,
        )
        .len();
        if [&f.original, &f.mask, &f.code_blind]
            .iter()
            .any(|h| h.len() != count)
        {
            return Err(WireError::NonCanonical);
        }
    }
    Ok(())
}
pub fn encoded_len_parts(
    roots: &[Root],
    data: &super::Proof,
    frontiers: &[Frontiers],
) -> Result<usize, WireError> {
    shape_parts(roots, data, frontiers)?;
    let mut total = 16usize;
    for (r, f) in data.responses.iter().zip(frontiers) {
        let mut add = |n: usize, stride: usize| -> Result<(), WireError> {
            total = total
                .checked_add(n.checked_mul(stride).ok_or(WireError::BadLength)?)
                .ok_or(WireError::BadLength)?;
            if total > MAX_PACKET_BYTES {
                return Err(WireError::BadLength);
            }
            Ok(())
        };
        add(1, 88)?;
        add(r.blended.len() + r.code_test.len(), 16)?;
        add(r.queries.len(), 80)?;
        for q in &r.queries {
            add(q.original.len(), 8)?
        }
        add(3, 8)?;
        add(f.original.len() + f.mask.len() + f.code_blind.len(), 32)?;
    }
    Ok(total)
}
pub fn to_bytes_parts(
    roots: &[Root],
    data: &super::Proof,
    frontiers: &[Frontiers],
) -> Result<Vec<u8>, WireError> {
    let size = encoded_len_parts(roots, data, frontiers)?;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(MAGIC);
    wire::put_len(&mut out, data.responses.len());
    for (r, f) in data.responses.iter().zip(frontiers) {
        wire::put_arr32(&mut out, &r.mask_root);
        wire::put_arr32(&mut out, &r.code_blind_root);
        for v in [&r.blended, &r.code_test] {
            wire::put_len(&mut out, v.len());
            for &x in v {
                put_e(&mut out, x)
            }
        }
        wire::put_len(&mut out, r.queries.len());
        for q in &r.queries {
            wire::put_usize(&mut out, q.index);
            wire::put_len(&mut out, q.original.len());
            for &x in &q.original {
                put_b(&mut out, x)
            }
            put_e(&mut out, q.mask);
            out.extend_from_slice(&q.mask_nonce);
            put_e(&mut out, q.code_blind);
            out.extend_from_slice(&q.code_blind_nonce);
        }
        for v in [&f.original, &f.mask, &f.code_blind] {
            wire::put_len(&mut out, v.len());
            for h in v {
                wire::put_arr32(&mut out, h)
            }
        }
    }
    if out.len() != size {
        return Err(WireError::BadLength);
    }
    Ok(out)
}
fn exact(r: &mut Reader<'_>, expected: usize, stride: usize) -> Result<(), WireError> {
    if r.read_len()? != expected || expected > r.remaining() / stride {
        return Err(WireError::BadLength);
    }
    Ok(())
}
pub fn from_bytes(roots: &[Root], bytes: &[u8]) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PACKET_BYTES || roots.is_empty() || roots.len() > MAX_ROOTS {
        return Err(WireError::BadLength);
    }
    legacy_expanded_len(roots)?;
    let mut reader = Reader::new(bytes);
    if reader.take(8)? != MAGIC {
        return Err(WireError::BadFraming);
    }
    if reader.read_len()? != roots.len() {
        return Err(WireError::BadLength);
    }
    let mut data = Vec::with_capacity(roots.len());
    let mut frontiers = Vec::with_capacity(roots.len());
    for root in roots {
        let (rows, columns, encoded, pad) = geometry(root).map_err(|_| WireError::NonCanonical)?;
        let mask_root = reader.arr32()?;
        let code_blind_root = reader.arr32()?;
        exact(&mut reader, columns + pad, 16)?;
        let blended = (0..columns + pad)
            .map(|_| get_e(&mut reader))
            .collect::<Result<Vec<_>, _>>()?;
        exact(&mut reader, columns + pad, 16)?;
        let code_test = (0..columns + pad)
            .map(|_| get_e(&mut reader))
            .collect::<Result<Vec<_>, _>>()?;
        exact(&mut reader, QUERIES, 80 + 8 * rows)?;
        let mut queries = Vec::with_capacity(QUERIES);
        for _ in 0..QUERIES {
            let index = reader.usize()?;
            if index >= encoded {
                return Err(WireError::NonCanonical);
            }
            exact(&mut reader, rows, 8)?;
            let original = (0..rows)
                .map(|_| get_b(&mut reader))
                .collect::<Result<Vec<_>, _>>()?;
            let mask = get_e(&mut reader)?;
            let mask_nonce = reader
                .take(MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            let code_blind = get_e(&mut reader)?;
            let code_blind_nonce = reader
                .take(MASK_NONCE_BYTES)?
                .try_into()
                .map_err(|_| WireError::BadLength)?;
            queries.push(Query {
                index,
                original,
                original_path: Vec::new(),
                mask,
                mask_nonce,
                mask_path: Vec::new(),
                code_blind,
                code_blind_nonce,
                code_blind_path: Vec::new(),
            });
        }
        let count = positions(
            &queries.iter().map(|q| q.index).collect(),
            encoded.trailing_zeros() as usize,
        )
        .len();
        if count > MAX_FRONTIER {
            return Err(WireError::BadLength);
        }
        let mut get_frontier = || -> Result<Vec<Hash>, WireError> {
            exact(&mut reader, count, 32)?;
            (0..count).map(|_| reader.arr32()).collect()
        };
        let original = get_frontier()?;
        let mask = get_frontier()?;
        let code_blind = get_frontier()?;
        frontiers.push(Frontiers {
            original,
            mask,
            code_blind,
        });
        data.push(Response {
            mask_root,
            blended,
            code_blind_root,
            code_test,
            queries,
        });
    }
    reader.finish()?;
    let proof = Proof {
        data: super::Proof { responses: data },
        frontiers,
    };
    shape(roots, &proof)?;
    Ok(proof)
}

#[cfg(test)]
#[path = "multiproof_tests.rs"]
mod tests;

#[cfg(test)]
mod generation_position_tests {
    use super::*;
    #[test]
    fn direct_frontier_positions_keep_occurrences_and_use_canonical_order() {
        let indices = vec![0; QUERIES];
        assert_eq!(
            frontier_positions(&indices, 16).unwrap(),
            vec![(0, 1), (1, 1), (2, 1), (3, 1)]
        );
        assert_eq!(indices.len(), QUERIES);
        assert!(frontier_positions(&indices[..QUERIES - 1], 16).is_err());
        assert!(frontier_positions(&indices, 15).is_err());
        let mut outside = indices;
        outside[0] = 16;
        assert!(frontier_positions(&outside, 16).is_err());
    }
}

/// Same production verifier equations/transcript, with test-only ROM hashing.
#[cfg(test)]
pub(crate) fn verify_parts_in_programmable_merkle_model(
    roots: &[Root], forms: &[Functional], claim: E, context: &[u8],
    data: &super::Proof, frontiers: &[Frontiers], t: &mut Transcript,
    oracle: &mut impl super::MerkleOracle,
) -> Result<(), Error> {
    struct ModelAuthentication<'a, O: super::MerkleOracle> {
        frontiers: &'a [Frontiers], next: usize, oracle: &'a mut O,
    }
    fn tree_in_model(
        queries: &[Query], kind: Kind, depth: usize, frontier: &[Hash], root: Hash,
        oracle: &mut impl super::MerkleOracle,
    ) -> Result<(), Error> {
        let mut current = BTreeMap::new();
        let mut first = BTreeMap::new();
        for (i, q) in queries.iter().enumerate() {
            if let Some(&prior) = first.get(&q.index) {
                if !same_leaf(q, &queries[prior], kind) { return Err(Error::Merkle); }
            } else {
                first.insert(q.index, i);
                let h = match kind {
                    Kind::Original => oracle.original_leaf(&q.original),
                    Kind::Mask => oracle.mask_leaf(&q.mask, &q.mask_nonce),
                    Kind::CodeBlind => oracle.mask_leaf(&q.code_blind, &q.code_blind_nonce),
                };
                current.insert(q.index, h);
            }
        }
        let expected = positions(&current.keys().copied().collect(), depth);
        if expected.len() != frontier.len() { return Err(Error::Merkle); }
        let mut cursor = 0;
        for height in 0..depth {
            let mut next = BTreeMap::new();
            for (&index, hash) in &current {
                if next.contains_key(&(index >> 1)) { continue; }
                let sibling = if let Some(v) = current.get(&(index ^ 1)) { *v }
                else {
                    if expected.get(cursor) != Some(&(height, index ^ 1)) { return Err(Error::Merkle); }
                    let value = frontier[cursor]; cursor += 1; value
                };
                let h = if index & 1 == 0 { oracle.pair(hash, &sibling) }
                    else { oracle.pair(&sibling, hash) };
                next.insert(index >> 1, h);
            }
            current = next;
        }
        if cursor != frontier.len() || current.len() != 1 || current.get(&0) != Some(&root) {
            return Err(Error::Merkle);
        }
        Ok(())
    }
    impl<O: super::MerkleOracle> super::QueryAuthentication for ModelAuthentication<'_, O> {
        fn paths_shape_ok(&self, q: &Query, _: usize) -> bool {
            q.original_path.is_empty() && q.mask_path.is_empty() && q.code_blind_path.is_empty()
        }
        fn begin_response(&mut self, root: &Root, response: &Response) -> Result<(), Error> {
            let f = self.frontiers.get(self.next).ok_or(Error::Shape)?;
            let depth = geometry(root)?.2.trailing_zeros() as usize;
            for (kind, values, label) in [
                (Kind::Original, &f.original, root.commitment.root),
                (Kind::Mask, &f.mask, response.mask_root),
                (Kind::CodeBlind, &f.code_blind, response.code_blind_root),
            ] { tree_in_model(&response.queries, kind, depth, values, label, self.oracle)?; }
            self.next += 1;
            Ok(())
        }
        fn query(&mut self, _: &Root, _: &Response, _: &Query, _: usize) -> Result<(), Error> { Ok(()) }
    }
    legacy_expanded_len(roots).map_err(|_| Error::Shape)?;
    if frontiers.len() != roots.len() { return Err(Error::Shape); }
    let mut auth = ModelAuthentication { frontiers, next: 0, oracle };
    super::verify_authenticated(roots, forms, claim, context, data, t, &mut auth)?;
    if auth.next != frontiers.len() { return Err(Error::Shape); }
    Ok(())
}
