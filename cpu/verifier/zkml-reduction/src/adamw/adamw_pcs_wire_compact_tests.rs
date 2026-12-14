//! Transport-only fixtures: synthetic messages are not accepted training proofs.
use super::*;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use ark_ff::{One, Zero};

fn digest(id: usize) -> [u8; 32] {
    let mut bytes = [0xa7; 32];
    bytes[..8].copy_from_slice(&(id as u64).to_le_bytes());
    bytes
}
fn fixture(responses: usize) -> pcs::Proof {
    let queries = (0..pcs::QUERIES)
        .map(|i| Query {
            index: i % 32768,
            original: vec![B::from(i as u64 + 1), B::from(19u64)],
            original_path: vec![digest(i % 5 + 1), digest(100)],
            mask: E::from(i as u64 + 2),
            mask_nonce: [3; pcs::MASK_NONCE_BYTES],
            mask_path: vec![digest(2), digest(i % 7 + 200)],
            code_blind: E::from(i as u64 + 4),
            code_blind_nonce: [5; pcs::MASK_NONCE_BYTES],
            code_blind_path: vec![digest(100), digest(3)],
        })
        .collect::<Vec<_>>();
    pcs::Proof {
        responses: (0..responses)
            .map(|i| Response {
                mask_root: digest(1000 + i),
                blended: vec![E::from(7u64), E::from(11u64)],
                code_blind_root: digest(2000 + i),
                code_test: vec![E::from(13u64)],
                queries: queries.clone(),
            })
            .collect(),
    }
}
// Frozen pre-optimization CompactV4 encoder. This deliberately retains the
// original two-pass contains/insert/lookup algorithm and field order. It calls
// neither the native compact encoder nor its append/path/cache helpers.
fn frozen_compact_v4_oracle(proof: &pcs::Proof) -> Vec<u8> {
    fn len(out: &mut Vec<u8>, n: usize) {
        out.extend_from_slice(&(n as u64).to_le_bytes());
    }
    fn path(out: &mut Vec<u8>, values: &[[u8; 32]], dictionary: &HashMap<[u8; 32], u16>) {
        len(out, values.len());
        for value in values {
            out.extend_from_slice(&dictionary[value].to_le_bytes());
        }
    }
    let mut out = b"OP3NPJ04".to_vec();
    len(&mut out, proof.responses.len());
    for response in &proof.responses {
        out.extend_from_slice(&response.mask_root);
        out.extend_from_slice(&response.code_blind_root);
        len(&mut out, response.blended.len());
        for &value in &response.blended {
            put_e(&mut out, value);
        }
        len(&mut out, response.code_test.len());
        for &value in &response.code_test {
            put_e(&mut out, value);
        }
        let mut table = Vec::new();
        let mut dictionary = HashMap::new();
        for query in &response.queries {
            for values in [
                &query.original_path,
                &query.mask_path,
                &query.code_blind_path,
            ] {
                for &value in values {
                    if !dictionary.contains_key(&value) {
                        let index = u16::try_from(table.len()).unwrap();
                        dictionary.insert(value, index);
                        table.push(value);
                    }
                }
            }
        }
        len(&mut out, table.len());
        for value in &table {
            out.extend_from_slice(value);
        }
        len(&mut out, response.queries.len());
        for query in &response.queries {
            len(&mut out, query.index);
            len(&mut out, query.original.len());
            for &value in &query.original {
                put_b(&mut out, value);
            }
            path(&mut out, &query.original_path, &dictionary);
            put_e(&mut out, query.mask);
            out.extend_from_slice(&query.mask_nonce);
            path(&mut out, &query.mask_path, &dictionary);
            put_e(&mut out, query.code_blind);
            out.extend_from_slice(&query.code_blind_nonce);
            path(&mut out, &query.code_blind_path, &dictionary);
        }
    }
    out
}

fn read_len(bytes: &[u8], offset: usize) -> usize {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize
}
fn write_len(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
struct Offsets {
    blended_length: usize,
    dictionary_length: usize,
    dictionary: usize,
    nodes: usize,
    query_count: usize,
    first_query: usize,
    original_length: usize,
    path_length: usize,
    first_reference: usize,
}
fn offsets(bytes: &[u8]) -> Offsets {
    let blended_length = 16 + 64;
    let nt = blended_length + 8 + read_len(bytes, blended_length) * 16;
    let dictionary_length = nt + 8 + read_len(bytes, nt) * 16;
    let nodes = read_len(bytes, dictionary_length);
    let dictionary = dictionary_length + 8;
    let query_count = dictionary + nodes * 32;
    let first_query = query_count + 8;
    let original_length = first_query + 8;
    let path_length = original_length + 8 + read_len(bytes, original_length) * 8;
    Offsets {
        blended_length,
        dictionary_length,
        dictionary,
        nodes,
        query_count,
        first_query,
        original_length,
        path_length,
        first_reference: path_length + 8,
    }
}
fn rejection(bytes: &[u8], expected: usize) -> WireError {
    match joint_from_compact_bytes(bytes, expected) {
        Err(error) => error,
        Ok(_) => panic!("malformed compact fixture decoded"),
    }
}

#[test]
fn compact_round_trip_preserves_every_legacy_field_and_defaults() {
    for count in [1, 2, pcs::MAX_ROOTS] {
        let proof = fixture(count);
        let legacy = joint_to_bytes(&proof);
        let mut oracle = JOINT_MAGIC.to_vec();
        put_joint(&mut oracle, &proof);
        assert_eq!(legacy, oracle);
        assert_eq!(
            legacy,
            joint_to_bytes_with_encoding(&proof, PcsEncoding::LegacyV3)
        );
        assert_eq!(joint_legacy_encoded_len(&proof).unwrap(), legacy.len());
        let compact = joint_to_compact_bytes(&proof);
        assert_eq!(compact, frozen_compact_v4_oracle(&proof));
        assert!(compact.len() < legacy.len());
        let decoded = joint_from_compact_bytes(&compact, count).unwrap();
        assert_eq!(joint_to_bytes(&decoded), legacy);
        assert_eq!(joint_to_compact_bytes(&decoded), compact);
        assert_eq!(joint_legacy_encoded_len(&decoded).unwrap(), legacy.len());
        let old_decoded = joint_from_bytes(&legacy, count).unwrap();
        assert_eq!(joint_to_bytes(&old_decoded), legacy);
        assert_eq!(rejection(&legacy, count), WireError::BadFraming);
        assert!(matches!(
            joint_from_bytes(&compact, count),
            Err(WireError::BadFraming)
        ));
    }
    let empty = pcs::Proof { responses: vec![] };
    assert_eq!(
        joint_to_bytes(&empty),
        [JOINT_MAGIC.as_slice(), &0u64.to_le_bytes()].concat()
    );
    assert_eq!(
        joint_to_compact_bytes(&empty),
        [COMPACT_JOINT_MAGIC.as_slice(), &0u64.to_le_bytes()].concat()
    );
    assert_eq!(joint_legacy_encoded_len(&empty), Ok(16));
}

#[test]
fn compact_dictionary_rejects_duplicate_and_unused_entries() {
    let bytes = joint_to_compact_bytes(&fixture(1));
    let p = offsets(&bytes);
    assert!(p.nodes > 1);
    let mut duplicate = bytes.clone();
    let first = duplicate[p.dictionary..p.dictionary + 32].to_vec();
    duplicate[p.dictionary + 32..p.dictionary + 64].copy_from_slice(&first);
    assert_eq!(rejection(&duplicate, 1), WireError::NonCanonical);
    let mut unused = bytes.clone();
    unused.splice(p.query_count..p.query_count, digest(99999));
    write_len(&mut unused, p.dictionary_length, p.nodes as u64 + 1);
    assert_eq!(rejection(&unused, 1), WireError::NonCanonical);
}

#[test]
fn compact_dictionary_rejects_first_use_reordering_and_invalid_references() {
    let bytes = joint_to_compact_bytes(&fixture(1));
    let p = offsets(&bytes);
    assert_eq!(
        &bytes[p.first_reference..p.first_reference + 2],
        &0u16.to_le_bytes()
    );
    for reference in [1u16, p.nodes as u16, u16::MAX] {
        let mut invalid = bytes.clone();
        invalid[p.first_reference..p.first_reference + 2].copy_from_slice(&reference.to_le_bytes());
        assert_eq!(rejection(&invalid, 1), WireError::NonCanonical);
    }
    // A first reference of zero still fails when the table itself is empty.
    let mut empty = bytes.clone();
    empty.drain(p.dictionary..p.query_count);
    write_len(&mut empty, p.dictionary_length, 0);
    assert_eq!(rejection(&empty, 1), WireError::NonCanonical);
}

#[test]
fn compact_dictionary_scope_restarts_for_each_response() {
    let bytes = joint_to_compact_bytes(&fixture(2));
    let p = offsets(&bytes);
    let response_bytes = (bytes.len() - 16) / 2;
    let second_reference = p.first_reference + response_bytes;
    assert_eq!(
        &bytes[second_reference..second_reference + 2],
        &0u16.to_le_bytes()
    );
    let mut reordered = bytes;
    reordered[second_reference..second_reference + 2].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(rejection(&reordered, 2), WireError::NonCanonical);
}

#[test]
fn compact_decoder_bounds_lengths_indices_queries_and_roots_before_expansion() {
    let bytes = joint_to_compact_bytes(&fixture(1));
    let p = offsets(&bytes);
    for (offset, value) in [
        (8, (pcs::MAX_ROOTS + 1) as u64),
        (p.blended_length, (1u64 << 18) + 1),
        (p.dictionary_length, u64::MAX),
        (p.dictionary_length, (MAX_DICTIONARY_NODES + 1) as u64),
        (p.query_count, (pcs::QUERIES - 1) as u64),
        (p.query_count, (pcs::QUERIES + 1) as u64),
        (p.original_length, (1u64 << 12) + 1),
        (p.path_length, (MAX_PATH_NODES + 1) as u64),
        (p.first_query, 1u64 << 20),
    ] {
        let mut invalid = bytes.clone();
        write_len(&mut invalid, offset, value);
        assert_eq!(
            rejection(&invalid, 1),
            WireError::BadLength,
            "offset={offset} value={value}"
        );
    }
    assert_eq!(rejection(&bytes, 0), WireError::BadLength);
    assert_eq!(rejection(&bytes, pcs::MAX_ROOTS + 1), WireError::BadLength);
    assert_eq!(rejection(&bytes, 2), WireError::BadLength);
}

#[test]
fn compact_decoder_rejects_truncation_and_trailing_bytes() {
    let bytes = joint_to_compact_bytes(&fixture(1));
    let p = offsets(&bytes);
    let mut cuts = (0..256).collect::<Vec<_>>();
    cuts.extend((0..bytes.len()).step_by(997));
    cuts.extend([
        p.dictionary_length,
        p.dictionary,
        p.query_count,
        p.first_query,
        p.original_length,
        p.path_length,
        p.first_reference,
    ]);
    cuts.extend(bytes.len() - 32..bytes.len());
    cuts.sort_unstable();
    cuts.dedup();
    for cut in cuts {
        assert!(
            joint_from_compact_bytes(&bytes[..cut], 1).is_err(),
            "truncation at {cut}"
        );
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert_eq!(rejection(&trailing, 1), WireError::TrailingBytes);
}

#[test]
fn compact_fixed_width_references_cover_the_entire_admitted_node_budget() {
    let mut proof = fixture(1);
    for (query_index, query) in proof.responses[0].queries.iter_mut().enumerate() {
        for (which, path) in [
            &mut query.original_path,
            &mut query.mask_path,
            &mut query.code_blind_path,
        ]
        .into_iter()
        .enumerate()
        {
            *path = (0..MAX_PATH_NODES)
                .map(|level| digest((query_index * 3 + which) * MAX_PATH_NODES + level))
                .collect();
        }
    }
    let bytes = joint_to_compact_bytes(&proof);
    assert_eq!(bytes, frozen_compact_v4_oracle(&proof));
    assert_eq!(offsets(&bytes).nodes, MAX_DICTIONARY_NODES);
    let decoded = joint_from_compact_bytes(&bytes, 1).unwrap();
    assert_eq!(joint_to_bytes(&decoded), joint_to_bytes(&proof));
    assert_eq!(joint_to_compact_bytes(&decoded), bytes);
}

#[test]
fn compact_compression_cannot_bypass_the_legacy_expanded_packet_cap() {
    // Repeated synthetic paths compress well, but 31 such full responses exceed
    // the legacy 64 MiB cap. No full legacy byte buffer is constructed here.
    let mut proof = fixture(31);
    for response in &mut proof.responses {
        for query in &mut response.queries {
            query.original_path = vec![digest(1); MAX_PATH_NODES];
            query.mask_path = vec![digest(1); MAX_PATH_NODES];
            query.code_blind_path = vec![digest(1); MAX_PATH_NODES];
        }
    }
    assert!(joint_legacy_encoded_len(&proof).unwrap() > MAX_PACKET_BYTES);
    let compact = joint_to_compact_bytes(&proof);
    assert!(compact.len() < MAX_PACKET_BYTES);
    assert_eq!(rejection(&compact, 31), WireError::BadLength);
}

#[test]
fn compact_round_trip_keeps_context_bound_native_transcript_challenges() {
    use crate::{goldilocks::challenge_goldilocks2, transcript::Transcript};
    let proof = fixture(1);
    let decoded = joint_from_compact_bytes(&joint_to_compact_bytes(&proof), 1).unwrap();
    let challenge = |p: &pcs::Proof, context: &[u8]| {
        // Structurally admitted statement, synthetic response. This checks
        // transcript inputs only; it does not assert a valid PCS/training proof.
        let root = Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest(5000), true),
        };
        let (rows, columns, _, _) = pcs::geometry(&root).unwrap();
        let mut column = vec![E::zero(); columns];
        column[0] = E::one();
        let form = pcs::Functional {
            row: vec![E::one(); rows],
            column,
        };
        let mut t = Transcript::new(b"compact-codec-transcript-regression");
        pcs::bind_statement(&[root.clone()], &[form], E::zero(), context, &mut t).unwrap();
        pcs::bind_masks(
            &[p.responses[0].mask_root],
            &[p.responses[0].code_blind_root],
            &[root],
            &mut t,
        )
        .unwrap();
        pcs::bind_responses(&p.responses, &mut t);
        challenge_goldilocks2(&mut t)
    };
    assert_eq!(
        challenge(&proof, b"first context"),
        challenge(&decoded, b"first context")
    );
    assert_ne!(
        challenge(&proof, b"first context"),
        challenge(&decoded, b"second context")
    );
}

#[test]
fn compact_frozen_oracle_covers_empty_and_mixed_length_paths() {
    let mut proof = fixture(2);
    for response in &mut proof.responses {
        for (i, query) in response.queries.iter_mut().enumerate() {
            for (which, values) in [
                &mut query.original_path,
                &mut query.mask_path,
                &mut query.code_blind_path,
            ]
            .into_iter()
            .enumerate()
            {
                *values = (0..(i + 7 * which) % (MAX_PATH_NODES + 1))
                    .map(|level| digest((i + level + which) % 37))
                    .collect();
            }
        }
    }
    let compact = joint_to_compact_bytes(&proof);
    assert_eq!(compact, frozen_compact_v4_oracle(&proof));
    let decoded = joint_from_compact_bytes(&compact, 2).unwrap();
    assert_eq!(joint_to_bytes(&decoded), joint_to_bytes(&proof));
    let empty = pcs::Proof { responses: vec![] };
    assert_eq!(
        joint_to_compact_bytes(&empty),
        frozen_compact_v4_oracle(&empty)
    );
}

#[test]
fn native_append_preserves_prefix_and_independent_prior_wire_bytes() {
    for proof in [fixture(2), pcs::Proof { responses: vec![] }] {
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            let expected = match encoding {
                PcsEncoding::LegacyV3 => {
                    let mut out = JOINT_MAGIC.to_vec();
                    put_joint(&mut out, &proof);
                    out
                }
                PcsEncoding::CompactV4 => frozen_compact_v4_oracle(&proof),
            };
            // The prefix represents an already written outer header/length.
            // This append test does not treat concatenated frames as one proof.
            let prefix = b"existing-parent-bytes-and-length";
            let mut out = prefix.to_vec();
            joint_append_with_encoding(&mut out, &proof, encoding);
            assert_eq!(&out[..prefix.len()], prefix);
            assert_eq!(&out[prefix.len()..], expected.as_slice());
        }
    }
}
