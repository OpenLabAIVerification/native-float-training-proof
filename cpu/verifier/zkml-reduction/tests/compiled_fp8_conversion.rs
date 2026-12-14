//! Fast host/constraint tests for the approved conversion component.
//!
//! Placeholder Merkle digests below test statement framing and policy only.
//! They are not commitments with known openings and are never accepted proofs.

use ark_ff::PrimeField;
use conversion::{Error, Scope, Statement};
use serde_json::Value;
use sha2::{Digest, Sha256};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
use zkml_reduction::adamw_ssa::fp8_conversion as fp8;
use zkml_reduction::goldilocks::Goldilocks as B;
use zkml_reduction::hash_pcs::LigeroCommitment;
use zkml_reduction::private_training::fp8_conversion as conversion;

const MASTER: [u32; 8] = [
    0xbe8e_d526,
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x3d80_8000,
    0x3e88_0000,
    0x3e88_0001,
];
const BF16: [u32; 8] = [
    0xbe8f_0000,
    0,
    0x8000_0000,
    0,
    0x8000_0000,
    0x3d80_0000,
    0x3e88_0000,
    0x3e88_0000,
];
const FP8: [u8; 8] = [0xa9, 0, 0x80, 0, 0x80, 0x18, 0x28, 0x28];

fn scope(count: usize) -> Scope {
    Scope {
        profile: conversion::CPU_PROFILE,
        run: [0x31; 32],
        first_coordinate: 0,
        count,
    }
}

fn root(tag: u8) -> Root {
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([tag; 32], true),
    }
}

fn statement(count: usize) -> Statement {
    Statement {
        scope: scope(count),
        roots: [root(0x11), root(0x22), root(0x33)],
    }
}

fn sorted_json(value: Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries = object.into_iter().collect::<Vec<_>>();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, sorted_json(value)))
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(values.into_iter().map(sorted_json).collect()),
        value => value,
    }
}

#[test]
fn public_profile_matches_the_frozen_sorted_compact_cpu_reference() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/marin_fp8_cpu/CPU_REFERENCE.json");
    let bytes = std::fs::read(path).expect("frozen CPU reference JSON");
    let value: Value = serde_json::from_slice(&bytes).expect("valid CPU reference JSON");
    let canonical = serde_json::to_vec(&sorted_json(value)).unwrap();
    assert!(
        canonical.is_ascii(),
        "the current Python sorted-compact profile is ASCII JSON"
    );
    let digest: [u8; 32] = Sha256::digest(canonical).into();
    assert_eq!(digest, conversion::CPU_PROFILE);
}

#[test]
fn approved_scope_bounds_and_profile_are_enforced() {
    for (first_coordinate, count) in [
        (0, 1),
        (0, 8),
        (504, 8),
        (511, 1),
        (0, 128),
        (384, 128),
        (0, 512),
    ] {
        let mut value = scope(count);
        value.first_coordinate = first_coordinate;
        assert_eq!(value.validate(), Ok(()));
    }
    for (first_coordinate, count) in [
        (0, 0),
        (0, conversion::MAX_WORDS + 1),
        (505, 8),
        (385, 128),
        (1, 512),
        (512, 1),
        (usize::MAX, 1),
        (usize::MAX - 1, 8),
    ] {
        let mut value = scope(count);
        value.first_coordinate = first_coordinate;
        assert_eq!(value.validate(), Err(Error::Shape));
        assert!(conversion::approved(&value).is_err());
    }
    let mut value = scope(1);
    value.profile[0] ^= 1;
    assert_eq!(value.validate(), Err(Error::Profile));
    assert!(conversion::approved(&value).is_err());
    assert!(conversion::compile(&[]).is_err());
    assert!(conversion::compile(&vec![0; conversion::MAX_WORDS + 1]).is_err());
}

#[test]
fn statement_codec_round_trips_and_binds_ordered_public_claim_fields() {
    let st = statement(8);
    st.validate().unwrap();
    let encoded = conversion::statement_to_bytes(&st);
    assert!(encoded.len() <= conversion::MAX_STATEMENT_BYTES);
    let decoded = conversion::statement_from_bytes(&encoded).unwrap();
    assert_eq!(decoded.scope, st.scope);
    assert_eq!(conversion::statement_to_bytes(&decoded), encoded);
    for (actual, expected) in decoded.roots.iter().zip(&st.roots) {
        assert_eq!(actual.variables, expected.variables);
        assert_eq!(actual.commitment.hide, expected.commitment.hide);
        assert_eq!(actual.commitment.root, expected.commitment.root);
    }

    let original = conversion::context(&st).unwrap();
    let mut changed = st.clone();
    changed.scope.run[0] ^= 1;
    assert_ne!(conversion::context(&changed).unwrap(), original);
    let mut changed = st.clone();
    changed.scope.first_coordinate = 8;
    assert_ne!(conversion::context(&changed).unwrap(), original);
    let mut changed = st.clone();
    changed.scope.count = 1;
    assert_ne!(conversion::context(&changed).unwrap(), original);
    let mut changed = st.clone();
    changed.roots.swap(0, 1);
    assert_ne!(conversion::context(&changed).unwrap(), original);
    for role in 0..3 {
        let mut changed = st.clone();
        changed.roots[role].commitment.root[0] ^= 0x80;
        assert_ne!(conversion::context(&changed).unwrap(), original);
    }
}

#[test]
fn statement_codec_rejects_invalid_roots_scopes_and_noncanonical_framing() {
    let st = statement(8);
    let encoded = conversion::statement_to_bytes(&st);
    for end in 0..encoded.len() {
        assert!(conversion::statement_from_bytes(&encoded[..end]).is_err());
    }
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(conversion::statement_from_bytes(&trailing).is_err());
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 1;
    assert!(conversion::statement_from_bytes(&bad_magic).is_err());
    let mut bad_bool = encoded.clone();
    let first_root_hide = 8 + 32 + 32 + 8 + 8 + 8;
    assert_eq!(bad_bool[first_root_hide], 1);
    bad_bool[first_root_hide] = 2;
    assert!(conversion::statement_from_bytes(&bad_bool).is_err());
    assert!(
        conversion::statement_from_bytes(&vec![0; conversion::MAX_STATEMENT_BYTES + 1]).is_err()
    );

    for role in 0..3 {
        let mut changed = st.clone();
        changed.roots[role].commitment.hide = false;
        assert_eq!(changed.validate(), Err(Error::Root));
        assert!(
            conversion::statement_from_bytes(&conversion::statement_to_bytes(&changed)).is_err()
        );
        for variables in [
            pcs::MIN_VARIABLES - 1,
            pcs::MIN_VARIABLES + 1,
            pcs::MAX_VARIABLES + 1,
        ] {
            let mut changed = st.clone();
            changed.roots[role].variables = variables;
            assert_eq!(changed.validate(), Err(Error::Root));
            assert!(
                conversion::statement_from_bytes(&conversion::statement_to_bytes(&changed))
                    .is_err()
            );
        }
    }
    for (left, right) in [(0, 1), (0, 2), (1, 2)] {
        let mut changed = st.clone();
        changed.roots[right] = changed.roots[left].clone();
        assert_eq!(changed.validate(), Err(Error::Root));
        assert!(
            conversion::statement_from_bytes(&conversion::statement_to_bytes(&changed)).is_err()
        );
    }
    let mut changed = st.clone();
    changed.scope.profile[0] ^= 1;
    assert!(conversion::statement_from_bytes(&conversion::statement_to_bytes(&changed)).is_err());
    for count in [0, conversion::MAX_WORDS + 1] {
        let mut changed = st.clone();
        changed.scope.count = count;
        assert!(
            conversion::statement_from_bytes(&conversion::statement_to_bytes(&changed)).is_err()
        );
    }
}

#[test]
fn canonical_program_and_private_boundary_maps_do_not_depend_on_values() {
    let compiled = conversion::compile(&MASTER).unwrap();
    let (program, groups) = conversion::approved(&scope(MASTER.len())).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    assert_eq!(compiled.bf16_words, BF16);
    assert_eq!(compiled.fp8_codes, FP8);
    // Expanding the admitted batch limit must not alter saved8-word equations.
    assert_eq!(
        program.digest(),
        [
            0xb7, 0xfd, 0x69, 0xd9, 0x66, 0xb2, 0x0d, 0x69, 0x6c, 0xf4, 0xce, 0x84, 0x63, 0x5b,
            0x9d, 0x7a, 0xa1, 0xbd, 0xa0, 0x7f, 0xda, 0xc9, 0x57, 0xec, 0x72, 0x15, 0x3a, 0xf9,
            0xe2, 0x21, 0xe0, 0x98,
        ]
    );
    assert_eq!(
        groups
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>(),
        conversion::ROLES
    );
    for (index, (_, wires)) in groups.iter().enumerate() {
        assert_eq!(wires.len(), MASTER.len());
        let expected = match index {
            0 => MASTER.to_vec(),
            1 => BF16.to_vec(),
            2 => FP8.iter().map(|&word| word as u32).collect(),
            _ => unreachable!(),
        };
        let actual = wires
            .iter()
            .map(|&wire| compiled.circuit.witness[wire].into_bigint().0[0] as u32)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
    for value in [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3d80_8000,
        0xbd80_8000,
        0x3e88_0001,
        0xbe88_0001,
        0x3f00_0000,
        0xbf00_0000,
    ] {
        let other = conversion::compile(&[value; 8]).unwrap();
        assert_eq!(
            other.circuit.program, program,
            "private value {value:08x} changed the program"
        );
        assert_eq!(other.groups, groups);
    }
}

#[test]
fn batch128_uses_the_same_numerical_rules_and_matches_structural_forecast() {
    assert_eq!(conversion::MAX_WORDS, 512);
    assert_eq!(conversion::LAYER_WEIGHTS, 512);
    assert_eq!(conversion::MAX_PROOF_BYTES, 2usize << 30);
    let masters = (0..128)
        .map(|i| {
            if i < MASTER.len() {
                MASTER[i]
            } else {
                // Exact, deterministic dyadics in[-0.5,0.5], in addition to
                // the signed-zero, tiny-master and rounding cases above.
                (((i * 73 % 257) as f32 - 128.0) / 256.0).to_bits()
            }
        })
        .collect::<Vec<_>>();
    let compiled = conversion::compile(&masters).unwrap();
    let (program, groups) = conversion::approved(&scope(128)).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    compiled.circuit.check().unwrap();
    let expected_bf16 = masters
        .iter()
        .map(|&raw| {
            // Integer RNE oracle for these finite, bounded raw FP32 words.
            raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) & 0xffff_0000
        })
        .collect::<Vec<_>>();
    let expected_fp8 = expected_bf16
        .iter()
        .map(|&raw| fp8::e4m3fn_rne(raw).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(compiled.bf16_words, expected_bf16);
    assert_eq!(compiled.fp8_codes, expected_fp8);
    for (role, (_, wires)) in groups.iter().enumerate() {
        assert_eq!(wires.len(), 128);
        for (i, &wire) in wires.iter().enumerate() {
            let expected = match role {
                0 => masters[i],
                1 => expected_bf16[i],
                2 => expected_fp8[i] as u32,
                _ => unreachable!(),
            };
            assert_eq!(compiled.circuit.witness[wire], B::from(expected));
        }
    }
    let dimensions = conversion::preflight(&compiled).unwrap();
    assert_eq!(dimensions.count, 128);
    assert_eq!(dimensions.wires, 125_570);
    assert_eq!(dimensions.linear_gates, 97_665);
    assert_eq!(dimensions.multiplication_gates, 36_096);
    assert_eq!(dimensions.byte_queries, 1_536);
    assert_eq!(dimensions.arithmetic_chunks, 1);
    assert_eq!(dimensions.trace_variables, 17);
    assert_eq!(dimensions.operand_read_cells, 1 << 20);
    assert_eq!(dimensions.port_variables, 17);
    assert_eq!(dimensions.port_cells, 1 << 17);
    assert_eq!(dimensions.boundary_groups, 4);
    assert_eq!(dimensions.maximum_boundary_joint_roots, 5);
    assert_eq!(dimensions.port_openings, 2);
    assert!(conversion::compile(&vec![0; 513]).is_err());
}

#[test]
fn full_tensor_scope_requires_all512_coordinates_and_canonical_full_roots() {
    let run = [0x51; 32];
    let full = Scope::full_tensor(run);
    assert_eq!(full.profile, conversion::CPU_PROFILE);
    assert_eq!(full.run, run);
    assert_eq!(full.first_coordinate, 0);
    assert_eq!(full.count, 512);
    assert_eq!(full.validate_full_tensor(), Ok(()));
    let mut st = statement(512);
    st.scope = full.clone();
    st.validate_full_tensor().unwrap();
    let encoded = conversion::statement_to_bytes(&st);
    let decoded = conversion::statement_from_bytes(&encoded).unwrap();
    decoded.validate_full_tensor().unwrap();
    assert_eq!(decoded.scope, full);
    assert_eq!(decoded.roots.len(), 3);
    for count in [1, 8, 128, 511] {
        let mut partial = st.clone();
        partial.scope.count = count;
        partial.validate().unwrap();
        assert_eq!(partial.scope.validate_full_tensor(), Err(Error::Shape));
        assert_eq!(partial.validate_full_tensor(), Err(Error::Shape));
    }
    for (first_coordinate, count) in [(1, 511), (384, 128), (1, 512), (0, 513)] {
        let mut wrong = full.clone();
        wrong.first_coordinate = first_coordinate;
        wrong.count = count;
        assert_eq!(wrong.validate_full_tensor(), Err(Error::Shape));
    }
}

#[test]
fn full512_canonical_template_outputs_and_preflight_match_the_frozen_rules() {
    let masters = (0..512)
        .map(|i| {
            if i < MASTER.len() {
                MASTER[i]
            } else {
                // Deterministic exact dyadics plus the eight captured corner
                // cases, including FP32 subnormals retained in master words.
                (((i * 73 % 257) as f32 - 128.0) / 256.0).to_bits()
            }
        })
        .collect::<Vec<_>>();
    let compiled = conversion::compile(&masters).unwrap();
    let full = Scope::full_tensor([0x51; 32]);
    let (program, groups) = conversion::approved(&full).unwrap();
    assert_eq!(compiled.circuit.program, program);
    assert_eq!(compiled.groups, groups);
    compiled.circuit.check().unwrap();
    let expected_bf16 = masters
        .iter()
        .map(|&raw| raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) & 0xffff_0000)
        .collect::<Vec<_>>();
    let expected_fp8 = expected_bf16
        .iter()
        .map(|&raw| fp8::e4m3fn_rne(raw).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(compiled.bf16_words, expected_bf16);
    assert_eq!(compiled.fp8_codes, expected_fp8);
    assert_eq!(groups.len(), 3);
    for (role, (_, wires)) in groups.iter().enumerate() {
        assert_eq!(wires.len(), 512);
        for (i, &wire) in wires.iter().enumerate() {
            let expected = match role {
                0 => masters[i],
                1 => expected_bf16[i],
                2 => expected_fp8[i] as u32,
                _ => unreachable!(),
            };
            assert_eq!(compiled.circuit.witness[wire], B::from(expected));
        }
    }
    let dimensions = conversion::preflight(&compiled).unwrap();
    assert_eq!(dimensions.count, 512);
    assert_eq!(dimensions.wires, 502_274);
    assert_eq!(dimensions.linear_gates, 390_657);
    assert_eq!(dimensions.multiplication_gates, 144_384);
    assert_eq!(dimensions.byte_queries, 6_144);
    assert_eq!(dimensions.arithmetic_chunks, 1);
    assert_eq!(dimensions.trace_variables, 19);
    assert_eq!(dimensions.operand_read_cells, 1 << 22);
    assert_eq!(dimensions.port_variables, 17);
    assert_eq!(dimensions.port_cells, 1 << 17);
    assert_eq!(dimensions.boundary_groups, 4);
    assert_eq!(dimensions.maximum_boundary_joint_roots, 5);
    assert_eq!(dimensions.port_openings, 2);
    assert!(conversion::compile(&vec![0; 513]).is_err());
}

#[test]
fn two_stage_rounding_preserves_tiny_masters_and_differs_from_direct_fp8() {
    let compiled = conversion::compile(&MASTER).unwrap();
    // The last raw master lies just above an FP8 midpoint. BF16 first rounds
    // it back onto that midpoint, whose even FP8 neighbor has code 0x28.
    assert_eq!(fp8::e4m3fn_rne(MASTER[7]).unwrap(), 0x29);
    assert_eq!(compiled.bf16_words[7], 0x3e88_0000);
    assert_eq!(compiled.fp8_codes[7], 0x28);
    for i in [3, 4] {
        let wire = compiled.groups[0].1[i];
        assert_eq!(compiled.circuit.witness[wire], B::from(MASTER[i]));
    }
    assert_eq!(compiled.bf16_words[3], 0);
    assert_eq!(compiled.bf16_words[4], 0x8000_0000);
    assert_eq!(compiled.fp8_codes[3], 0);
    assert_eq!(compiled.fp8_codes[4], 0x80);
}

#[test]
fn boundary_word_tampering_cannot_bypass_the_constraints() {
    let compiled = conversion::compile(&MASTER).unwrap();
    compiled.circuit.check().unwrap();
    for coordinate in 0..MASTER.len() {
        for mask in [1u32, 0x0001_0000, 0x8000_0000] {
            let mut changed = compiled.circuit.clone();
            let wire = compiled.groups[1].1[coordinate];
            changed.witness[wire] = B::from(BF16[coordinate] ^ mask);
            assert!(
                changed.check().is_err(),
                "BF16 coordinate {coordinate}, mask {mask:08x}"
            );
        }
        for wrong in [FP8[coordinate] ^ 1, FP8[coordinate] ^ 0x80, 0x7f, 0xff] {
            let mut changed = compiled.circuit.clone();
            let wire = compiled.groups[2].1[coordinate];
            changed.witness[wire] = B::from(wrong as u32);
            assert!(
                changed.check().is_err(),
                "FP8 coordinate {coordinate}, wrong code {wrong:02x}"
            );
        }
        let mut changed = compiled.circuit.clone();
        let wire = compiled.groups[0].1[coordinate];
        changed.witness[wire] = B::from(MASTER[coordinate] ^ 1);
        assert!(
            changed.check().is_err(),
            "raw master coordinate {coordinate}"
        );
    }
}

#[test]
fn original_master_domain_rejects_out_of_bound_and_nonfinite_words() {
    for magnitude in [
        0x3f00_0001u32,
        0x3f80_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7fc0_0000,
    ] {
        for sign in [0, 0x8000_0000] {
            assert!(
                conversion::compile(&[magnitude | sign]).is_err(),
                "out-of-domain master {:08x}",
                magnitude | sign
            );
        }
    }
    for raw in [0, 0x8000_0000, 1, 0x8000_0001, 0x3f00_0000, 0xbf00_0000] {
        conversion::compile(&[raw])
            .unwrap()
            .circuit
            .check()
            .unwrap();
    }
}

#[test]
fn malformed_short_proof_packets_are_rejected_without_being_approved() {
    for data in [
        b"".as_slice(),
        b"PFCVPR01".as_slice(),
        b"PFCVPR00".as_slice(),
    ] {
        assert!(conversion::proof_from_bytes(data).is_err());
    }
    for length in [0u64, 1, 8, u64::MAX] {
        let mut packet = b"PFCVPR01".to_vec();
        packet.extend_from_slice(&length.to_le_bytes());
        if length == 8 {
            packet.extend_from_slice(b"PTRNGK01");
        }
        assert!(conversion::proof_from_bytes(&packet).is_err());
    }
    let mut bad_inner_magic = b"PFCVPR01".to_vec();
    bad_inner_magic.extend_from_slice(&8u64.to_le_bytes());
    bad_inner_magic.extend_from_slice(b"PTRNGK00");
    assert!(conversion::proof_from_bytes(&bad_inner_magic).is_err());
}
