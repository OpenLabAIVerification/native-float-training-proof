//! The container 8 writer of the prover (`put_f6_refs`, `put_layer_v4`):
//! the bytes parse with the verifier's parser, with nothing left over, and a
//! stacked FT batch survives the wire.

use super::tests::{f6_of, stmt};
use super::*;
use crate::fasr_next::ft_stack::{StackLayer, StackProof};
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Ext;
use zkml_verifier::wire::Reader;

fn e(i: u64) -> Ext {
    Ext::from_base(crate::goldilocks::Goldilocks::from(i))
}

fn stack(seed: u64) -> StackProof<Ext> {
    StackProof {
        roots: (0..3).map(|t| [e(seed + t), e(seed + 10 + t)]).collect(),
        layers: (0..2)
            .map(|j| StackLayer {
                rounds: (0..j + 2).map(|r| vec![e(seed + 20 + r), e(seed + 30 + r)]).collect(),
                children: [e(seed + 40 + j), e(seed + 41), e(seed + 42), e(seed + 43)],
            })
            .collect(),
        unstack: vec![e(seed + 50), e(seed + 51), e(seed + 52)],
    }
}

fn bytes_of(p: &crate::fasr_next::cast_exact::LayerProof<Ext>) -> Vec<u8> {
    let mut w = Vec::new();
    crate::skel::put_layer_v4(&mut w, p);
    w
}

#[test]
fn stacks_round_trip_and_an_empty_list_costs_the_length_only() {
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let mut f = f6_of(&st, vec![vec![1, 2, 3]], [9; 32], [8; 32], None, vec![5; 7]);
    let plain = bytes_of(&f.entries[0].proof);
    f.entries[0].proof.stacks = vec![stack(1), stack(100)];
    let with = bytes_of(&f.entries[0].proof);
    assert!(with.len() > plain.len());
    let mut r = Reader::new(&with);
    let back = crate::skel::get_layer_v4(&mut r).expect("decode");
    assert_eq!(r.remaining(), 0);
    assert_eq!(back.stacks.len(), 2);
    assert_eq!(bytes_of(&back), with, "re-encoding is byte-equal");
    assert_eq!((back.stacks[1].roots.len(), back.stacks[1].layers.len(), back.stacks[1].unstack.len()), (3, 2, 3));
}

#[test]
fn the_writer_output_parses_with_the_verifiers_parser_and_nothing_is_left() {
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let mut f = f6_of(&st, vec![vec![1, 2, 3, 4]], [9; 32], [8; 32], None, vec![5; 40]);
    f.entries[0].proof.stacks = vec![stack(7)];
    let es: Vec<&FullSection> = f.entries.iter().collect();
    let b = put_f6_refs(f.n_g, &es, &f.model_root, &f.boundary_root, None, &f.end_wire);
    assert_eq!(b, put_f6(&f), "the writer of the prover is the writer of the tests");
    assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()), 8, "section first u32 is 8");
    let p = parse_f6(&b, &st).unwrap_or_else(|e| panic!("{}", e.line()));
    assert_eq!((p.entries.len(), p.n_g, p.model_root, p.boundary_root, p.end_wire.len()), (1, 1, [9; 32], [8; 32], 40));
    assert_eq!(p.entries[0].proof.stacks.len(), 1);
    assert_eq!(decode_f6_entries(&b).unwrap().len(), 1);
    // 1 byte more, or 1 byte less, is refused by name
    let mut long = b.clone();
    long.push(0);
    assert!(parse_f6(&long, &st).err().expect("refused").why.contains(NAME_LEFT));
    assert!(parse_f6(&b[..b.len() - 1], &st).is_err());
}

#[test]
fn the_section_first_u32_of_a_version_3_section_is_not_8() {
    use crate::skel::full::{FULL_VERSION, FULL_VERSION_C2P, FULL_VERSION_C2P_H, FULL_VERSION_H, FULL_VERSION_MULTI};
    let v = [FULL_VERSION, FULL_VERSION_C2P, FULL_VERSION_H, FULL_VERSION_C2P_H, FULL_VERSION_MULTI, FORMAT_V4];
    assert_eq!(v, [3, 4, 5, 6, 7, 8]);
}
