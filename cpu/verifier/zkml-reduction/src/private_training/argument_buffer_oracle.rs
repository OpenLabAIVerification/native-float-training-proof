//! Frozen allocation-and-copy transport oracle from the pre-buffer baseline.
//! Test only. Intentionally does not call append helpers or production proof
//! serializers. Both native formats and all nested proof bodies are written
//! independently, so two wrappers sharing the new implementation are not the
//! evidence for byte preservation. Statement schemas and scalar writers are
//! unchanged primitives, not optimization targets.
use super::*;
use crate::adamw_logup_gkr as lookup;
use crate::adamw_pcs_wire::PcsEncoding;
use crate::proof_codec::{put_b, put_e};
use std::collections::HashMap;
use zkml_verifier::wire;

fn root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
}
fn path(out: &mut Vec<u8>, hashes: &[[u8; 32]]) {
    wire::put_len(out, hashes.len());
    for hash in hashes {
        wire::put_arr32(out, hash);
    }
}
fn compact_path(out: &mut Vec<u8>, hashes: &[[u8; 32]], indices: &HashMap<[u8; 32], u16>) {
    wire::put_len(out, hashes.len());
    for hash in hashes {
        out.extend_from_slice(&indices[hash].to_le_bytes());
    }
}
fn native(p: &pcs::Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = match encoding {
        PcsEncoding::LegacyV3 => b"OP3NPJ03".to_vec(),
        PcsEncoding::CompactV4 => b"OP3NPJ04".to_vec(),
    };
    wire::put_len(&mut out, p.responses.len());
    for response in &p.responses {
        wire::put_arr32(&mut out, &response.mask_root);
        wire::put_arr32(&mut out, &response.code_blind_root);
        wire::put_len(&mut out, response.blended.len());
        for &value in &response.blended {
            put_e(&mut out, value);
        }
        wire::put_len(&mut out, response.code_test.len());
        for &value in &response.code_test {
            put_e(&mut out, value);
        }
        let mut table = Vec::new();
        let mut indices = HashMap::new();
        if encoding == PcsEncoding::CompactV4 {
            for query in &response.queries {
                for hashes in [
                    &query.original_path,
                    &query.mask_path,
                    &query.code_blind_path,
                ] {
                    for &hash in hashes {
                        if !indices.contains_key(&hash) {
                            let index = u16::try_from(table.len()).unwrap();
                            indices.insert(hash, index);
                            table.push(hash);
                        }
                    }
                }
            }
            wire::put_len(&mut out, table.len());
            for hash in &table {
                wire::put_arr32(&mut out, hash);
            }
        }
        wire::put_len(&mut out, response.queries.len());
        for query in &response.queries {
            wire::put_usize(&mut out, query.index);
            wire::put_len(&mut out, query.original.len());
            for &value in &query.original {
                put_b(&mut out, value);
            }
            if encoding == PcsEncoding::LegacyV3 {
                path(&mut out, &query.original_path);
            } else {
                compact_path(&mut out, &query.original_path, &indices);
            }
            put_e(&mut out, query.mask);
            out.extend_from_slice(&query.mask_nonce);
            if encoding == PcsEncoding::LegacyV3 {
                path(&mut out, &query.mask_path);
            } else {
                compact_path(&mut out, &query.mask_path, &indices);
            }
            put_e(&mut out, query.code_blind);
            out.extend_from_slice(&query.code_blind_nonce);
            if encoding == PcsEncoding::LegacyV3 {
                path(&mut out, &query.code_blind_path);
            } else {
                compact_path(&mut out, &query.code_blind_path, &indices);
            }
        }
    }
    out
}
fn opening(out: &mut Vec<u8>, p: &pcs::Proof, encoding: PcsEncoding) {
    wire::put_bytes(out, &native(p, encoding));
}
fn rounds(out: &mut Vec<u8>, proof: &crate::adamw_native_sumcheck::Proof) {
    wire::put_len(out, proof.rounds.len());
    for round in &proof.rounds {
        wire::put_len(out, round.len());
        for &value in round {
            put_e(out, value);
        }
    }
}
fn kernel_body(out: &mut Vec<u8>, p: &kernel::KernelProof, encoding: PcsEncoding) {
    root(out, &p.algebra);
    root(out, &p.additive);
    put_e(out, p.mask_sum);
    opening(out, &p.mask_sum_open, encoding);
    rounds(out, &p.sumcheck);
    for value in p.masked_values {
        put_e(out, value);
    }
    put_e(out, p.additive_at);
    opening(out, &p.terminal_open, encoding);
}
fn arithmetic(p: &kernel::Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = match encoding {
        PcsEncoding::LegacyV3 => b"AWSAGK01".to_vec(),
        PcsEncoding::CompactV4 => b"AWSAGK04".to_vec(),
    };
    opening(&mut out, &p.constant, encoding);
    kernel_body(&mut out, &p.linear, encoding);
    kernel_body(&mut out, &p.mul, encoding);
    out
}
fn layers(out: &mut Vec<u8>, layers: &[lookup::LayerRoots]) {
    wire::put_len(out, layers.len());
    for layer in layers {
        root(out, &layer.p);
        root(out, &layer.q);
    }
}
fn relation(out: &mut Vec<u8>, p: &lookup::RelationProof, encoding: PcsEncoding) {
    root(out, &p.algebra);
    root(out, &p.additive);
    put_e(out, p.mask_sum);
    opening(out, &p.mask_sum_open, encoding);
    rounds(out, &p.sumcheck);
    for value in p.masked_values {
        put_e(out, value);
    }
    put_e(out, p.additive_at);
    opening(out, &p.terminal_open, encoding);
}
fn indexed_wire(p: &wiring::Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = match encoding {
        PcsEncoding::LegacyV3 => b"AWWLPG01".to_vec(),
        PcsEncoding::CompactV4 => b"AWWLPG04".to_vec(),
    };
    layers(&mut out, &p.witness_layers);
    layers(&mut out, &p.table_layers);
    root(&mut out, &p.inverses);
    relation(&mut out, &p.root_relation, encoding);
    wire::put_len(&mut out, p.witness_relations.len());
    for p in &p.witness_relations {
        relation(&mut out, p, encoding);
    }
    wire::put_len(&mut out, p.table_relations.len());
    for p in &p.table_relations {
        relation(&mut out, p, encoding);
    }
    opening(&mut out, &p.leaf_open, encoding);
    out
}
fn bytes_lookup(p: &lookup::Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = match encoding {
        PcsEncoding::LegacyV3 => b"AWLPGK01".to_vec(),
        PcsEncoding::CompactV4 => b"AWLPGK04".to_vec(),
    };
    root(&mut out, &p.multiplicities);
    layers(&mut out, &p.witness_layers);
    layers(&mut out, &p.table_layers);
    root(&mut out, &p.inverses);
    relation(&mut out, &p.root_relation, encoding);
    wire::put_len(&mut out, p.witness_relations.len());
    for p in &p.witness_relations {
        relation(&mut out, p, encoding);
    }
    wire::put_len(&mut out, p.table_relations.len());
    for p in &p.table_relations {
        relation(&mut out, p, encoding);
    }
    opening(&mut out, &p.leaf_open, encoding);
    out
}
fn statement(st: &kernel::Statement) -> Vec<u8> {
    let mut out = b"AWSAGS01".to_vec();
    wire::put_arr32(&mut out, &st.shape_sha256);
    wire::put_bytes(&mut out, &st.context);
    root(&mut out, &st.witness);
    root(&mut out, &st.operands);
    wire::put_usize(&mut out, st.wires);
    wire::put_usize(&mut out, st.operations);
    out
}
fn arithmetic_field(
    out: &mut Vec<u8>,
    st: &kernel::Statement,
    p: &kernel::Proof,
    encoding: PcsEncoding,
) {
    wire::put_usize(out, p.linear.sumcheck.rounds.len());
    wire::put_bytes(out, &statement(st));
    wire::put_bytes(out, &arithmetic(p, encoding));
}
pub(super) fn complete(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = match encoding {
        PcsEncoding::LegacyV3 => b"PTRNGK01".to_vec(),
        PcsEncoding::CompactV4 => b"PTRNGK04".to_vec(),
    };
    arithmetic_field(&mut out, &p.arithmetic_statement, &p.arithmetic, encoding);
    wire::put_bytes(&mut out, &indexed_wire(&p.wire_reads, encoding));
    wire::put_len(&mut out, p.extra.len());
    for extra in &p.extra {
        arithmetic_field(&mut out, &extra.statement, &extra.arithmetic, encoding);
        wire::put_bytes(&mut out, &indexed_wire(&extra.wire_reads, encoding));
    }
    root(&mut out, &p.ports);
    wire::put_bytes(&mut out, &indexed_wire(&p.port_reads, encoding));
    wire::put_len(&mut out, p.joins.len());
    for join in &p.joins {
        opening(&mut out, join, encoding);
    }
    wire::put_bool(&mut out, p.byte_queries.is_some());
    if let (Some(root_value), Some(bytes)) = (&p.byte_queries, &p.bytes) {
        root(&mut out, root_value);
        wire::put_bytes(&mut out, &bytes_lookup(bytes, encoding));
    }
    out
}
