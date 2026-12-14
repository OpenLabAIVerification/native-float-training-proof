//! Host-only composition regressions. Synthetic codec packets below are NOT
//! cryptographic proofs and are never treated as successful verification.
use crate::adamw_logup_gkr::{LayerRoots, RelationProof};
use crate::adamw_native_private_pcs::{self as pcs, Query, Response, Root};
use crate::adamw_native_sumcheck;
use crate::adamw_ssa::{LinearGate, MulGate, Program};
use crate::adamw_ssa_gkr::{self as kernel, KernelProof};
use crate::adamw_wire_logup as wiring;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use crate::hash_pcs::LigeroCommitment;
use crate::private_training::argument::*;
use crate::private_training::{argument_root_policy, arithmetic::Circuit};
use ark_ff::{One, Zero};

fn small_program() -> Program {
    let mut c = Circuit::new();
    let x = c.alloc(B::from(2u64));
    let y = c.alloc(B::from(3u64));
    let affine = c.alloc(B::from(14u64));
    let product = c.alloc(B::from(28u64));
    let result = c.alloc(B::from(25u64));
    c.program.linear.push(LinearGate {
        left: x,
        right: y,
        out: affine,
        ca: B::from(2u64),
        cb: B::from(3u64),
        constant: B::one(),
    });
    c.program.mul.push(MulGate {
        left: affine,
        right: x,
        out: product,
    });
    c.program.linear.push(LinearGate {
        left: product,
        right: y,
        out: result,
        ca: B::one(),
        cb: -B::one(),
        constant: B::zero(),
    });
    c.check().unwrap();
    c.program
}
fn groups() -> Vec<(String, Vec<usize>)> {
    vec![("inputs".into(), vec![2, 3]), ("result".into(), vec![6])]
}
fn large_program(multiplications: usize) -> Program {
    let mut p = small_program();
    p.mul = (0..multiplications)
        .map(|i| {
            // Use global wire IDs beyond the reserved constant pair in every
            // chunk. The test detects accidental chunk-local renumbering.
            if i % 2 == 0 {
                MulGate {
                    left: 2,
                    right: 3,
                    out: 4,
                }
            } else {
                MulGate {
                    left: 5,
                    right: 2,
                    out: 6,
                }
            }
        })
        .collect();
    p
}
#[test]
fn canonical_chunks_preserve_each_gate_once_and_global_wire_ids() {
    let p = small_program();
    let chunks = program_chunks(&p).unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0], p);

    let p = large_program((1 << kernel::MAX_TRACE_VARIABLES) + 3);
    let chunks = program_chunks(&p).unwrap();
    assert_eq!(chunks.len(), 2);
    let body = chunks
        .iter()
        .flat_map(|c| c.linear.iter().skip(1))
        .cloned()
        .collect::<Vec<_>>();
    let multiplications = chunks
        .iter()
        .flat_map(|c| &c.mul)
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(body, p.linear[1..]);
    assert_eq!(multiplications, p.mul);
    for c in &chunks {
        assert_eq!(c.wires, p.wires);
        assert_eq!(c.linear[0], p.linear[0]);
        assert!(c.shape_ok());
        assert!(kernel::trace_variables(c).is_ok());
        assert!(c.byte_queries.is_empty());
    }
    assert_eq!(
        chunks[1].mul[0],
        p.mul[(1 << kernel::MAX_TRACE_VARIABLES) - 1]
    );
}
#[test]
fn canonical_partition_enforces_the_shared_witness_opening_budget() {
    assert_eq!(MAX_CHUNKS, 3);
    let per_chunk = (1 << kernel::MAX_TRACE_VARIABLES) - 1;
    let p = large_program(MAX_CHUNKS * per_chunk + 1);
    assert!(p.shape_ok());
    assert!(matches!(program_chunks(&p), Err(Error::Shape)));
    let mut p = small_program();
    p.linear.clear();
    assert!(matches!(program_chunks(&p), Err(Error::Program)));
    let mut p = small_program();
    p.linear[0].constant = B::one();
    assert!(matches!(program_chunks(&p), Err(Error::Program)));
}
#[test]
fn private_byte_obligations_survive_partition_and_cannot_be_overridden() {
    let mut p = small_program();
    p.byte_queries = vec![2, 4, 2];
    let public = groups();
    let approved = approved_groups(&p, &public).unwrap();
    assert_eq!(&approved[..public.len()], public.as_slice());
    assert_eq!(
        approved.last().unwrap(),
        &("range-bytes".into(), p.byte_queries.clone())
    );
    // Partitioned arithmetic kernels intentionally omit membership obligations:
    // they remain GLOBAL and must get their own authenticated private lookup.
    assert!(program_chunks(&p)
        .unwrap()
        .iter()
        .all(|c| c.byte_queries.is_empty()));
    assert_eq!(p.byte_queries, vec![2, 4, 2]);
    for queries in [vec![], vec![6], p.byte_queries.clone()] {
        let mut overwritten = public.clone();
        overwritten.push(("range-bytes".into(), queries));
        assert!(matches!(
            approved_groups(&p, &overwritten),
            Err(Error::Shape)
        ));
    }
    let mut without_membership = p.clone();
    without_membership.byte_queries.clear();
    let mut hidden = public.clone();
    hidden.push(("range-bytes".into(), vec![2]));
    assert!(matches!(
        approved_groups(&without_membership, &hidden),
        Err(Error::Shape)
    ));
    assert_ne!(
        chunk_context(&p, &public, b"approved-run", 0).unwrap(),
        chunk_context(&without_membership, &public, b"approved-run", 0).unwrap()
    );
}
#[test]
fn chunk_context_binds_global_program_group_names_maps_order_and_run() {
    let p = small_program();
    let public = groups();
    let expected = chunk_context(&p, &public, b"approved-run", 0).unwrap();
    assert_eq!(
        expected,
        chunk_context(&p, &public, b"approved-run", 0).unwrap()
    );
    let mut changed_program = p.clone();
    changed_program.linear[1].constant += B::one();
    assert_ne!(
        expected,
        chunk_context(&changed_program, &public, b"approved-run", 0).unwrap()
    );
    let mut renamed = public.clone();
    renamed[0].0.push('2');
    assert_ne!(
        expected,
        chunk_context(&p, &renamed, b"approved-run", 0).unwrap()
    );
    let mut remapped = public.clone();
    remapped[0].1.swap(0, 1);
    assert_ne!(
        expected,
        chunk_context(&p, &remapped, b"approved-run", 0).unwrap()
    );
    let mut reordered = public.clone();
    reordered.swap(0, 1);
    assert_ne!(
        expected,
        chunk_context(&p, &reordered, b"approved-run", 0).unwrap()
    );
    assert_ne!(
        expected,
        chunk_context(&p, &public, b"other-run", 0).unwrap()
    );
    assert!(matches!(
        chunk_context(&p, &public, b"", 0),
        Err(Error::Context)
    ));
    assert!(matches!(
        chunk_context(&p, &public, &vec![0; pcs::MAX_CONTEXT + 1], 0),
        Err(Error::Context)
    ));
    assert!(matches!(
        chunk_context(&p, &public, b"approved-run", 1),
        Err(Error::Shape)
    ));
}
#[test]
fn chunk_index_is_bound_even_when_the_same_global_wires_are_shared() {
    let p = large_program((1 << kernel::MAX_TRACE_VARIABLES) + 1);
    let public = groups();
    let first = chunk_context(&p, &public, b"approved-run", 0).unwrap();
    let second = chunk_context(&p, &public, b"approved-run", 1).unwrap();
    assert_ne!(first, second);
    // A change in chunk TWO must also change chunk ONE's context. Binding only
    // each local program would leave the joint global computation unspecified.
    let mut changed = p;
    changed.mul.last_mut().unwrap().left = 6;
    assert_ne!(
        first,
        chunk_context(&changed, &public, b"approved-run", 0).unwrap()
    );
}

/// Produces STRUCTURALLY parseable but cryptographically meaningless packets.
/// Unique placeholder roots let the rejection test reach approved-program
/// checking, rather than merely failing the separate root-alias policy.
struct CodecFactory(u64);
impl CodecFactory {
    fn root(&mut self) -> Root {
        self.0 += 1;
        let mut digest = [0; 32];
        digest[..8].copy_from_slice(&self.0.to_le_bytes());
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(digest, true),
        }
    }
    fn opening(&mut self, roots: usize) -> pcs::Proof {
        pcs::Proof {
            responses: (0..roots)
                .map(|_| {
                    let mask_root = self.root().commitment.root;
                    let code_blind_root = self.root().commitment.root;
                    Response {
                        mask_root,
                        code_blind_root,
                        blended: vec![],
                        code_test: vec![],
                        queries: vec![
                            Query {
                                index: 0,
                                original: vec![],
                                original_path: vec![],
                                mask: E::zero(),
                                mask_nonce: [0; pcs::MASK_NONCE_BYTES],
                                mask_path: vec![],
                                code_blind: E::zero(),
                                code_blind_nonce: [0; pcs::MASK_NONCE_BYTES],
                                code_blind_path: vec![],
                            };
                            pcs::QUERIES
                        ],
                    }
                })
                .collect(),
        }
    }
    fn kernel(&mut self, variables: usize) -> KernelProof {
        KernelProof {
            algebra: self.root(),
            additive: self.root(),
            mask_sum: E::zero(),
            mask_sum_open: self.opening(1),
            sumcheck: adamw_native_sumcheck::Proof {
                rounds: vec![vec![E::zero(); kernel::DEGREE + 1]; variables],
            },
            masked_values: [E::zero(); 4],
            additive_at: E::zero(),
            terminal_open: self.opening(3),
        }
    }
    fn relation(&mut self) -> RelationProof {
        RelationProof {
            algebra: self.root(),
            additive: self.root(),
            mask_sum: E::zero(),
            mask_sum_open: self.opening(1),
            sumcheck: adamw_native_sumcheck::Proof {
                rounds: vec![vec![E::zero(); crate::adamw_logup_gkr::DEGREE + 1]],
            },
            masked_values: [E::zero(); 6],
            additive_at: E::zero(),
            terminal_open: self.opening(7),
        }
    }
    fn wiring(&mut self) -> wiring::Proof {
        wiring::Proof {
            witness_layers: vec![LayerRoots {
                p: self.root(),
                q: self.root(),
            }],
            table_layers: vec![LayerRoots {
                p: self.root(),
                q: self.root(),
            }],
            inverses: self.root(),
            root_relation: self.relation(),
            witness_relations: vec![],
            table_relations: vec![],
            leaf_open: self.opening(1),
        }
    }
    fn packet(&mut self, program: &Program, public: &[(String, Vec<usize>)]) -> (Proof, Vec<Root>) {
        let variables = kernel::trace_variables(program).unwrap();
        let p = Proof {
            arithmetic_statement: kernel::Statement {
                // Deliberately not the canonical verifier-owned shape digest.
                shape_sha256: [0xa5; 32],
                context: chunk_context(program, public, b"approved-run", 0).unwrap(),
                witness: self.root(),
                operands: self.root(),
                wires: program.wires,
                operations: program.linear.len() + program.mul.len(),
            },
            arithmetic: kernel::Proof {
                constant: self.opening(1),
                linear: self.kernel(variables),
                mul: self.kernel(variables),
            },
            wire_reads: self.wiring(),
            extra: vec![],
            ports: self.root(),
            port_reads: self.wiring(),
            joins: vec![self.opening(public.len() + 1)],
            byte_queries: None,
            bytes: None,
        };
        let targets = public.iter().map(|_| self.root()).collect();
        (p, targets)
    }
}
#[test]
fn parsing_a_packet_does_not_approve_its_claimed_computation() {
    let program = small_program();
    let public = groups();
    let (p, targets) = CodecFactory(0).packet(&program, &public);
    let mut encoded = proof_to_bytes(&p);
    let decoded = proof_from_bytes(&encoded).expect("structural packet parsing only");
    assert_eq!(decoded.arithmetic_statement.shape_sha256, [0xa5; 32]);
    assert_ne!(decoded.arithmetic_statement.shape_sha256, program.digest());
    assert_eq!(argument_root_policy::validate(&decoded, &targets), Ok(()));
    assert_eq!(
        verify(&program, &public, &targets, b"approved-run", &decoded),
        Err(Error::Kernel)
    );
    encoded.push(0);
    assert!(proof_from_bytes(&encoded).is_err());
}

#[test]
fn compact_complete_packet_roundtrip_preserves_legacy_values_and_rejects_mixed_versions() {
    // Structural codec fixtures only: these packets deliberately do not prove
    // the claimed computation. The genuine matched-packet pilot is separate.
    use crate::adamw_logup_gkr as lookup;
    use crate::adamw_pcs_wire::PcsEncoding;
    fn relation(f: &mut CodecFactory, variables: usize, roots: usize) -> RelationProof {
        let mut p = f.relation();
        p.sumcheck.rounds = vec![vec![E::zero(); lookup::DEGREE + 1]; variables];
        p.terminal_open = f.opening(roots);
        p
    }
    let program = small_program();
    let public = groups();
    let mut f = CodecFactory(0);
    let (mut p, targets) = f.packet(&program, &public);
    let mut shared = p.arithmetic.clone();
    shared.constant.responses.clear();
    p.extra.push(ArithmeticChunk {
        statement: p.arithmetic_statement.clone(),
        arithmetic: shared,
        wire_reads: f.wiring(),
    });
    p.byte_queries = Some(f.root());
    p.bytes = Some(lookup::Proof {
        multiplicities: f.root(),
        witness_layers: vec![LayerRoots {
            p: f.root(),
            q: f.root(),
        }],
        table_layers: (0..=lookup::TABLE_VARIABLES)
            .map(|_| LayerRoots {
                p: f.root(),
                q: f.root(),
            })
            .collect(),
        inverses: f.root(),
        root_relation: relation(&mut f, 1, 7),
        witness_relations: vec![],
        table_relations: (0..lookup::TABLE_VARIABLES)
            .map(|k| relation(&mut f, k.max(1), 6))
            .collect(),
        leaf_open: f.opening(6),
    });
    // Exercise actual dictionary first-use/reuse patterns in the independent
    // frozen oracle, not only empty synthetic paths.
    let response = &mut p.arithmetic.constant.responses[0];
    response.blended = vec![E::from(3u64), E::from(5u64)];
    response.code_test = vec![E::from(7u64)];
    for (i, query) in response.queries.iter_mut().enumerate() {
        query.index = i % 31;
        query.original = vec![B::from((i % 17) as u64)];
        let a = [(i % 7) as u8; 32];
        let b = [((i + 1) % 7) as u8; 32];
        query.original_path = vec![a, b, a];
        query.mask_path = vec![b, a];
        query.code_blind_path = vec![a, b];
        query.mask = E::from((i % 19) as u64);
    }
    assert_eq!(
        kernel::legacy_encoded_len(&p.arithmetic).unwrap(),
        kernel::to_bytes(&p.arithmetic).len()
    );
    assert_eq!(
        wiring::legacy_encoded_len(&p.wire_reads).unwrap(),
        wiring::to_bytes(&p.wire_reads).len()
    );
    assert_eq!(
        lookup::legacy_encoded_len(p.bytes.as_ref().unwrap()).unwrap(),
        lookup::to_bytes(p.bytes.as_ref().unwrap()).len()
    );
    let legacy = proof_to_bytes(&p);
    assert_eq!(
        legacy,
        frozen_buffer_oracle::complete(&p, PcsEncoding::LegacyV3)
    );
    assert_eq!(&legacy[..8], b"PTRNGK01");
    assert_eq!(legacy.len(), proof_legacy_encoded_len(&p).unwrap());
    let old = proof_from_bytes(&legacy).unwrap();
    assert_eq!(proof_to_bytes(&old), legacy);
    let compact = proof_to_compact_bytes(&p);
    assert_eq!(
        compact,
        frozen_buffer_oracle::complete(&p, PcsEncoding::CompactV4)
    );
    for (encoding, expected) in [
        (PcsEncoding::LegacyV3, &legacy),
        (PcsEncoding::CompactV4, &compact),
    ] {
        let mut destination = b"existing caller prefix".to_vec();
        let prefix_len = destination.len();
        proof_append_with_pcs_encoding(&mut destination, &p, encoding);
        assert_eq!(&destination[..prefix_len], b"existing caller prefix");
        assert_eq!(&destination[prefix_len..], expected);
    }
    assert_eq!(&compact[..8], b"PTRNGK04");
    let decoded = proof_from_compact_bytes(&compact).unwrap();
    assert_eq!(proof_to_compact_bytes(&decoded), compact);
    assert_eq!(proof_to_bytes(&decoded), legacy);
    assert_eq!(proof_legacy_encoded_len(&decoded).unwrap(), legacy.len());
    assert!(decoded.extra[0].arithmetic.constant.responses.is_empty());
    assert!(argument_root_policy::validate(&decoded, &targets).is_err());
    // Ordinary and shared arithmetic chunks, wire lookups, byte lookups and
    // direct PCS joins all have strict nested mode bindings.
    assert!(proof_from_bytes(&compact).is_err());
    assert!(proof_from_compact_bytes(&legacy).is_err());
    for magic in [b"AWSAGK04", b"AWWLPG04", b"AWLPGK04", b"OP3NPJ04"] {
        let offset = compact.windows(8).position(|bytes| bytes == magic).unwrap();
        let mut mixed = compact.clone();
        mixed[offset + 7] = if magic == b"OP3NPJ04" { b'3' } else { b'1' };
        assert!(
            proof_from_compact_bytes(&mixed).is_err(),
            "nested {magic:?}"
        );
    }
    let mut relabelled = legacy.clone();
    relabelled[..8].copy_from_slice(b"PTRNGK04");
    assert!(proof_from_compact_bytes(&relabelled).is_err());
    // The first statement blob length is checked before its allocation/read.
    let mut oversized = compact.clone();
    oversized[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        proof_from_compact_bytes(&oversized),
        Err(WireError::BadLength)
    ));
    let mut bad_variables = compact.clone();
    bad_variables[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        proof_from_compact_bytes(&bad_variables),
        Err(WireError::BadLength)
    ));
    let mut trailing = compact.clone();
    trailing.push(0);
    assert!(proof_from_compact_bytes(&trailing).is_err());
    assert!(proof_from_compact_bytes(&compact[..compact.len() - 1]).is_err());
    assert_eq!(
        proof_to_bytes_with_pcs_encoding(&p, PcsEncoding::LegacyV3),
        legacy
    );
    assert_eq!(
        proof_to_bytes_with_pcs_encoding(&p, PcsEncoding::CompactV4),
        compact
    );
    // The decoder still does not approve a relation: this fixture remains
    // rejected by the unchanged verifier despite successful codec round trips.
    assert!(verify(&program, &public, &targets, b"approved-run", &decoded).is_err());
}

#[path = "argument_buffer_oracle.rs"]
mod frozen_buffer_oracle;
