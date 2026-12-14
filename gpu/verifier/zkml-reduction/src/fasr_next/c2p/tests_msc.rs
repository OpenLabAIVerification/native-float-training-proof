//! KAT-MSC1 and the checks of the MSC block (form D), written from spec
//! v1.4.1 11.6 (e) and the T1 text of `RSND/p_msc_deg.txt` 6.

use super::msc::*;
use super::tests::{SEED, e3, splitmix};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{B, ChallengeField, canon};
use ark_ff::{One, Zero};
use sha2::{Digest as _, Sha256};
use std::fmt::Write as _;

type E = Gl3;

fn eg(a: u64, b: u64, c: u64) -> E {
    E::from_coords(&[B::from(a), B::from(b), B::from(c)]).unwrap()
}

fn ehex(x: E) -> String {
    let c = x.coords();
    format!("({:016x},{:016x},{:016x})", canon(c[0]), canon(c[1]), canon(c[2]))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The 3 values of `g` of KAT-MSC1: the RSND sample, `-1` (4-term rule) and
/// a generic value with large limbs.
fn kat_gs() -> [(&'static str, E); 3] {
    let minus1 = E::zero() - E::one();
    [
        ("g_sample", eg(3, 1, 4)),
        ("g_minus1", minus1),
        ("g_generic", eg(0xDEAD_BEEF, 0xCAFE_BABE, 0x0123_4567_89AB_CDEF)),
    ]
}

pub(super) const SPEC_MSC1: &str = "c2p-kat msc1 v1 (RPCS, MSC block form D; spec v1.4.1 11.6 (e) with the \
     RSND/p_msc_deg.txt 6 T1 text and skeptic fixes Y1, Y2, Y4)";

/// The text of `c2p_kat_msc1_v1.txt`.
pub(super) fn msc1_kat() -> String {
    let mut o = String::new();
    let mut l = |s: String| writeln!(o, "{s}").unwrap();
    l(format!("# C2' KAT-MSC1: the block term of the masked sum-check, form D"));
    l(format!("# version: {SPEC_MSC1}"));
    l("# E = GF(p)[X]/(X^3 - 7), p = 2^64 - 2^32 + 1. An E value is (c0,c1,c2), each a canonical u64 as 16 hex".into());
    l("#   digits; its bytes are the 3 limbs, each u64 little-endian, c0 first.".into());
    l("# eq(z, b) = prod_k (z_k if b_k = 1 else 1 - z_k) over the 4 block variables; variable 0 = block index bit 0".into());
    l("#   (cell index i = pos + 4 t: pos = i & 3 in bits 0-1, t = i >> 2 in bits 2-3).".into());
    l("# pos(e) = (0, 1, 3) for e = 0, 1, 2. Weight of cell i = g^popcount(pos) X^t (so 1, g, g, g^2 on pos 0..3).".into());
    l("# 1 + g != 0: 1 term, point (zg, zg, z1, z2), zg = g * (1 + g)^-1 (field inverse), z1 = X/(1 + X),".into());
    l("#   z2 = X^2/(1 + X^2), coef = (1 + g)^2 (1 + X)(1 + X^2).".into());
    l("# 1 + g = 0 (g = -1): 4 terms at (b0, b1, z1, z2), coef = g^(b0 + b1) (1 + X)(1 + X^2); each is its own term and".into());
    l("#   n_terms counts them. TERM lines list them in (b0,b1) order; SORTED lines list the same terms sorted by".into());
    l("#   their encoded bytes (u32 oracle=6 ++ u64 block offset ++ u32 log_size=4 ++ 4 points ++ coef, LE),".into());
    l("#   as 11.6 (b) sorts them, for the block at proof-wide round 0 (offset 8912896).".into());
    l("# W i: weight of cell i from the spec formula (direct) and from the sum of the terms (terms); they must be equal.".into());
    l(format!("CONST X3=7 one_plus_X={} one_plus_X2={}", ehex(E::one() + gen_x::<E>()), ehex(E::one() + gen_x::<E>() * gen_x::<E>())));
    for (name, g) in kat_gs() {
        let terms = block_terms(g);
        let direct = block_weights_direct(g);
        let from_terms = block_weights_from_terms(&terms);
        assert_eq!(direct, from_terms, "{name}: terms give the spec weights");
        l(format!("G name={name} g={} one_plus_g={} terms={}", ehex(g), ehex(E::one() + g), terms.len()));
        for (n, t) in terms.iter().enumerate() {
            let pt: Vec<String> = t.point.iter().map(|p| ehex(*p)).collect();
            l(format!("TERM {name} n={n} point=[{}] coef={}", pt.join(","), ehex(t.coef)));
        }
        let mut sorted: Vec<(Vec<u8>, usize)> =
            terms.iter().enumerate().map(|(n, t)| (term_bytes(6, MSC_SLOT_OFFSET, t), n)).collect();
        sorted.sort();
        for (rank, (b, n)) in sorted.iter().enumerate() {
            l(format!("SORTED {name} rank={rank} term={n} bytes={}", hex(b)));
        }
        for i in 0..16 {
            l(format!("W {name} i={i} pos={} t={} direct={} terms={}", i & 3, i >> 2, ehex(direct[i]), ehex(from_terms[i])));
        }
    }
    // Cell map of 1 instance at k = 17 (the embed gather), instance id 5,
    // first proof-wide round 100.
    let (inst, first, k) = (5u32, 100u64, 17u32);
    l(format!("# CELLMAP: instance id {inst}, first proof-wide round {first}, k = {k}; 153 labelled cells in 17 blocks."));
    l("# cell = 8912896 + 16 (first + j) + pos(e) + 4 t; label (kind fasr.sc.mask.v1, a = 0, b = inst, c) with".into());
    l("#   c = 3 (3 j + e) + t (a counter, not the cell offset). Cells at pos 2 or t = 3 are 0 and have no label.".into());
    l("# label bytes: kind[16] = 'fasr.sc.mask.v1' ++ 0x00, then u32 a, u32 b, u64 c, all LE (same layout as the".into());
    l("#   pad label, kind swapped); value = keyed_hash(seed, label) as LE u256 mod p. SEED = bytes 0..31.".into());
    let cells = instance_cells(first, k);
    assert_eq!(cells.len(), 153);
    l(format!("CELLMAP inst={inst} first_round={first} k={k} cells={} blocks={}", cells.len(), k));
    for c in &cells {
        let v = mask_cell(&SEED, inst, c.label_c);
        l(format!("CELL j={} e={} t={} cell={} block={} in_block={} c={} value={:016x}", c.round, c.e, c.t, c.cell, (c.cell - MSC_SLOT_OFFSET) / 16, (c.cell - MSC_SLOT_OFFSET) % 16, c.label_c, v));
    }
    let mut zero_cells = Vec::new();
    for j in [0u32, 16] {
        let b = block_offset(first + j as u64);
        let labelled: Vec<u64> = cells.iter().filter(|c| c.round == j).map(|c| c.cell).collect();
        for i in 0..16u64 {
            if !labelled.contains(&(b + i)) {
                zero_cells.push(format!("{}", b + i));
            }
        }
    }
    l(format!("ZEROCELLS rounds=0,16 count={} cells={}", zero_cells.len(), zero_cells.join(",")));
    // A 2-instance schedule: the blocks follow in schedule order.
    l("# SCHEDULE: instances (id 0, k = 11), (id 1, k = 6), (id 2, k = 17): first rounds are the running sums.".into());
    let mut run = 0u64;
    for (id, kk) in [(0u32, 11u32), (1, 6), (2, 17)] {
        let cs = instance_cells(run, kk);
        l(format!("INSTANCE id={id} k={kk} first_round={run} first_cell={} last_cell={} labels=0..{}", cs[0].cell, cs.last().unwrap().cell, cs.len() - 1));
        run += kk as u64;
    }
    l(format!("ROUNDS total={run} slot_end_cell={}", block_offset(run)));
    o
}

fn sha(s: &str) -> String {
    hex(&Sha256::digest(s.as_bytes()))
}

const MSC1_SHA256: &str = "c6833afdf9b62f3ff1ceb5e971e356ec60dbf8b51f954d6be1847f195965d577";

#[test]
fn kat_msc1_regenerates_to_its_pinned_sha256() {
    let t = msc1_kat();
    assert_eq!(sha(&t), MSC1_SHA256, "KAT-MSC1 bytes moved");
}

#[test]
#[ignore = "writes the KAT-MSC1 file to $C2P_KAT_DIR"]
fn write_kat_msc1() {
    let dir = std::path::PathBuf::from(std::env::var("C2P_KAT_DIR").expect("set C2P_KAT_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("c2p_kat_msc1_v1.txt"), msc1_kat()).unwrap();
}

/// The RSND sample at g = (3, 1, 4), written in `RSND/p_msc_deg.txt` 5.
#[test]
fn the_weights_at_the_rsnd_sample_match_its_printed_values() {
    let w = block_weights_direct(eg(3, 1, 4));
    assert_eq!(w[0], eg(1, 0, 0));
    assert_eq!(w[1], eg(3, 1, 4));
    assert_eq!(w[2], eg(3, 1, 4));
    assert_eq!(w[3], eg(0x41, 0x76, 0x19));
    assert_eq!(w[5], eg(0x1c, 0x3, 0x1));
    assert_eq!(w[15], eg(0x1c7, 0x33a, 0xaf));
    let wt = block_weights_from_terms(&block_terms(eg(3, 1, 4)));
    assert_eq!(wt, w);
}

#[test]
fn g_minus_1_takes_the_4_term_rule_and_every_other_g_takes_1_term() {
    let m1 = E::zero() - E::one();
    let t = block_terms(m1);
    assert_eq!(t.len(), 4);
    assert_eq!(block_weights_from_terms(&t), block_weights_direct(m1));
    // weights at g = -1: 1, -1, -1, 1 on positions 0..3 (times X^t)
    let w = block_weights_direct(m1);
    assert_eq!(w[0], E::one());
    assert_eq!(w[1], m1);
    assert_eq!(w[2], m1);
    assert_eq!(w[3], E::one());
    assert_eq!(block_terms(eg(5, 0, 0)).len(), 1);
    // the v1.4.1 bad value g^2 = -1 (g = 2^48) now takes 1 term
    let g48 = E::from_base(B::from(1u64 << 48));
    assert_eq!(g48 * g48, m1, "2^96 = -1 mod p");
    assert_eq!(block_terms(g48).len(), 1);
    assert_eq!(block_weights_from_terms(&block_terms(g48)), block_weights_direct(g48));
}

#[test]
fn the_terms_equal_the_formula_for_random_g_and_the_term_has_degree_2_in_g() {
    let mut rng = 0x4D53_4331u64;
    for _ in 0..40 {
        let g = e3(&mut rng);
        assert_eq!(block_weights_from_terms(&block_terms(g)), block_weights_direct(g));
    }
    // Any 16 cells, including pos 2 and t = 3: c0 + g (c1 + c2) + g^2 c3.
    let x = gen_x::<E>();
    for _ in 0..10 {
        let mut cells = [E::zero(); 16];
        for c in cells.iter_mut() {
            *c = e3(&mut rng);
        }
        let cb = |b: usize| -> E { (0..4).fold(E::zero(), |a, t| a + cells[b + 4 * t] * (0..t).fold(E::one(), |p, _| p * x)) };
        // note: cells hold E values here, so c_b uses E cell values times X^t
        let f = |g: E| block_value(&cells, &block_terms(g));
        for gi in [3u64, 9, 1234567] {
            let g = E::from_base(B::from(gi));
            assert_eq!(f(g), cb(0) + g * (cb(1) + cb(2)) + g * g * cb(3));
        }
        // third finite difference at 0, 1, 2, 3 is 0 (degree <= 2)
        let v: Vec<E> = (0..4u64).map(|i| f(E::from_base(B::from(i)))).collect();
        let three = E::from_base(B::from(3u64));
        assert_eq!(v[3] - three * v[2] + three * v[1] - v[0], E::zero());
        // and at g = -1 the 4 terms give the same function value
        let m1 = E::zero() - E::one();
        assert_eq!(f(m1), cb(0) - (cb(1) + cb(2)) + cb(3));
    }
}

#[test]
fn eq_at_uses_variable_0_as_index_bit_0_like_the_crate_eq_table() {
    let mut rng = 77u64;
    let z: Vec<E> = (0..4).map(|_| e3(&mut rng)).collect();
    let tab = crate::goldilocks::eq_weights_serial(&z);
    for (b, t) in tab.iter().enumerate() {
        assert_eq!(*t, eq_at(&z, b));
    }
}

#[test]
fn the_cell_map_at_k_17_has_153_labelled_cells_in_17_aligned_blocks() {
    let cells = instance_cells(100, 17);
    assert_eq!(cells.len(), 153);
    let mut offs: Vec<u64> = cells.iter().map(|c| c.cell).collect();
    offs.sort();
    offs.dedup();
    assert_eq!(offs.len(), 153, "distinct cells");
    let mut labels: Vec<u64> = cells.iter().map(|c| c.label_c).collect();
    labels.sort();
    assert_eq!(labels, (0..153).collect::<Vec<u64>>(), "labels 0..152, c < 3 k (d' + 1)");
    for c in &cells {
        let blk = c.cell - MSC_SLOT_OFFSET;
        assert_eq!(blk / 16, 100 + c.round as u64);
        let ib = blk % 16;
        assert!([0, 1, 3].contains(&(ib & 3)) && (ib >> 2) < 3, "pos in (0,1,3), t < 3");
        assert_eq!(ib & 3, MSC_POS[c.e as usize] as u64);
        assert_eq!(ib >> 2, c.t as u64);
    }
    // 12,108 rounds fit the 2^18 slot: 193,728 cells, spare 68,416
    let end = block_offset(12_108);
    assert_eq!(end - MSC_SLOT_OFFSET, 193_728);
    assert_eq!(MSC_SLOT_CELLS - 193_728, 68_416);
    assert_eq!(MSC_SLOT_OFFSET % MSC_SLOT_CELLS, 8_912_896 % MSC_SLOT_CELLS);
    assert_eq!(MSC_SLOT_OFFSET % (1 << 18), 0, "the MSC slot is aligned to its size");
    let _ = splitmix;
}

#[test]
fn a_zero_cell_is_free_and_does_not_raise_the_degree() {
    // A non-zero value at pos 2 only moves the coefficient of g; at t = 3 it
    // adds 7 x value to coordinate 0 of c_b.
    let mut cells = [E::zero(); 16];
    cells[2] = eg(11, 0, 0);
    let f = |g: E| block_value(&cells, &block_terms(g));
    let g = eg(9, 2, 5);
    assert_eq!(f(g), g * eg(11, 0, 0));
    let mut cells2 = [E::zero(); 16];
    cells2[12] = eg(1, 0, 0);
    let g0 = block_value(&cells2, &block_terms(g));
    let x = gen_x::<E>();
    assert_eq!(g0, x * x * x, "t = 3: X^3 = 7 times the cell");
}

/// The literal KAT rows of spec v1.4.3 11.6 (e) (written there from the
/// frozen text, sha 8ed22e66), checked against the implementation.
#[test]
fn the_v143_literal_rows_match() {
    let p = 0xFFFF_FFFF_0000_0001u64;
    let g = eg(3, 1, 4);
    let t = block_terms(g);
    assert_eq!(t.len(), 1);
    assert_eq!(
        t[0].point,
        vec![
            eg(0x6674189bd241ce40, 0x65eb22819bafbfcd, 0xc0111ec286d241cf),
            eg(0x6674189bd241ce40, 0x65eb22819bafbfcd, 0xc0111ec286d241cf),
            eg(0x1fffffffe0000001, 0xdfffffff20000001, 0x1fffffffe0000000),
            eg(0x9eb851eae6666668, 0x570a3d704ccccccd, 0x6147ae141999999a),
        ]
    );
    assert_eq!(t[0].coef, eg(0x66f, 0x4ef, 0x1c8));
    let w: [(u64, u64, u64); 16] = [
        (1, 0, 0), (3, 1, 4), (3, 1, 4), (0x41, 0x76, 0x19), (0, 1, 0), (0x1c, 3, 1), (0x1c, 3, 1), (0xaf, 0x41, 0x76),
        (0, 0, 1), (7, 0x1c, 3), (7, 0x1c, 3), (0x33a, 0xaf, 0x41), (7, 0, 0), (0x15, 7, 0x1c), (0x15, 7, 0x1c), (0x1c7, 0x33a, 0xaf),
    ];
    let want: Vec<E> = w.iter().map(|&(a, b, c)| eg(a, b, c)).collect();
    assert_eq!(block_weights_from_terms(&t).to_vec(), want);
    assert_eq!(block_weights_direct(g).to_vec(), want);
    // g = -1: the 4 terms in encoded-byte order (b0, b1) = (0,0), (0,1), (1,0), (1,1)
    let m1 = eg(p - 1, 0, 0);
    let t = block_terms(m1);
    let mut keyed: Vec<(Vec<u8>, &EqTerm<E>)> = t.iter().map(|x| (term_bytes(6, MSC_SLOT_OFFSET, x), x)).collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    let coefs: Vec<E> = vec![eg(8, 1, 1), eg(p - 8, p - 1, p - 1), eg(p - 8, p - 1, p - 1), eg(8, 1, 1)];
    let bits = [(0u64, 0u64), (0, 1), (1, 0), (1, 1)];
    for (i, (_, x)) in keyed.iter().enumerate() {
        assert_eq!(x.coef, coefs[i], "term {i} coefficient");
        assert_eq!(x.point[0], eg(bits[i].0, 0, 0));
        assert_eq!(x.point[1], eg(bits[i].1, 0, 0));
    }
    let w: [(u64, u64, u64); 16] = [
        (1, 0, 0), (p - 1, 0, 0), (p - 1, 0, 0), (1, 0, 0), (0, 1, 0), (0, p - 1, 0), (0, p - 1, 0), (0, 1, 0),
        (0, 0, 1), (0, 0, p - 1), (0, 0, p - 1), (0, 0, 1), (7, 0, 0), (p - 7, 0, 0), (p - 7, 0, 0), (7, 0, 0),
    ];
    let want: Vec<E> = w.iter().map(|&(a, b, c)| eg(a, b, c)).collect();
    assert_eq!(block_weights_from_terms(&t).to_vec(), want);
}
