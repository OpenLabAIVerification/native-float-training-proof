//! The MSC block of oracle 6 (spec v1.4.1 11.6 (e) with the adopted form D;
//! lemma P-MSC, `RSND/p_msc_deg.txt` 6 T1; skeptic fixes Y1, Y2, Y4).
//!
//! * A block is 16 aligned cells of the MSC slot, 1 per sum-check round.
//!   Cell index `pos(e) + 4 t`, `pos = (0, 1, 3)`, coordinate `t` in bits 2
//!   and 3. The cells at position 2 or with `t = 3` are 0 and carry no label.
//! * `eq(z, b) = prod_k (z_k if b_k else 1 - z_k)`, variable 0 = index bit 0.
//! * The term of round `j` is `c_0 + g (c_1 + c_2) + g^2 c_3`, `c_b = sum_t
//!   cell(b + 4 t) X^t`: weight `g^popcount(b) X^t` on cell `b + 4 t`.
//!   `1 + g != 0`: 1 eq term at `(z_g, z_g, z_1, z_2)`, `z_g = g/(1 + g)`
//!   (field inverse), `z_1 = X/(1 + X)`, `z_2 = X^2/(1 + X^2)`, coefficient
//!   `(1 + g)^2 (1 + X)(1 + X^2)`. `1 + g = 0`: 4 terms at the Boolean points
//!   `(b_0, b_1, z_1, z_2)` with coefficient `g^(b_0 + b_1) (1 + X)(1 + X^2)`,
//!   listed here in `(b_0, b_1)` order `(0,0), (1,0), (0,1), (1,1)`; the claim
//!   encoding sorts them by their bytes (11.6 (b)). So 1 or 4 terms per round
//!   by the transcript; the byte format has no fixed count.

use crate::fasr_next::field::{B, ChallengeField, canon};

/// First cell of the MSC slot in oracle 6 at `PE(1, 4096, 16)` (11.4 (c)).
/// Other layouts place the slot elsewhere: use [`msc_slot_base`] and the
/// `_at` functions (B10); this constant stays the 4096 x 16 value.
pub const MSC_SLOT_OFFSET: u64 = 8_912_896;
/// Cells of 1 block.
pub const MSC_BLOCK: u64 = 16;
/// Cells of the MSC slot.
pub const MSC_SLOT_CELLS: u64 = 1 << 18;
/// Block position of coefficient `e < 3`.
pub const MSC_POS: [usize; 3] = [0, 1, 3];
/// Coefficients per round (`d' + 1`) and coordinates per coefficient.
pub const MSC_COEFFS: usize = 3;
pub const MSC_COORDS: usize = 3;
/// Kind of a mask cell label (11.6 (d)).
pub const MSC_TAG: &[u8; 16] = b"fasr.sc.mask.v1\0";

/// `X`, the generator of `E` over `F_p` (`X^3 = 7`).
pub fn gen_x<E: ChallengeField>() -> E {
    E::basis(1)
}

fn one<E: ChallengeField>() -> E {
    E::one()
}

/// 1 eq term on the 4 variables of a block.
#[derive(Clone, Debug, PartialEq)]
pub struct EqTerm<E> {
    pub point: Vec<E>,
    pub coef: E,
}

/// `eq(z, b)` with variable 0 = bit 0 of `b`.
pub fn eq_at<E: ChallengeField>(z: &[E], b: usize) -> E {
    z.iter().enumerate().fold(one::<E>(), |acc, (k, zk)| acc * if (b >> k) & 1 == 1 { *zk } else { one::<E>() - *zk })
}

fn bool_e<E: ChallengeField>(b: usize) -> E {
    if b == 1 { one() } else { E::zero() }
}

/// The terms of the block of a round with challenge `g`: 1, or 4 if `1 + g = 0`.
pub fn block_terms<E: ChallengeField>(g: E) -> Vec<EqTerm<E>> {
    let x = gen_x::<E>();
    let (x1, x2) = (one::<E>() + x, one::<E>() + x * x);
    let z1 = x * x1.inverse().expect("1 + X != 0");
    let z2 = x * x * x2.inverse().expect("1 + X^2 != 0");
    let tail = x1 * x2;
    let opg = one::<E>() + g;
    match opg.inverse() {
        Some(inv) => {
            let zg = g * inv;
            vec![EqTerm { point: vec![zg, zg, z1, z2], coef: opg * opg * tail }]
        }
        None => [(0, 0), (1, 0), (0, 1), (1, 1)]
            .into_iter()
            .map(|(b0, b1)| {
                let gp = (0..b0 + b1).fold(one::<E>(), |a, _| a * g);
                EqTerm { point: vec![bool_e(b0), bool_e(b1), z1, z2], coef: gp * tail }
            })
            .collect(),
    }
}

/// The weight of each of the 16 cells as the spec text gives it:
/// `g^popcount(pos) X^t` on cell `pos + 4 t`.
pub fn block_weights_direct<E: ChallengeField>(g: E) -> [E; 16] {
    let x = gen_x::<E>();
    let mut w = [E::zero(); 16];
    for (i, wi) in w.iter_mut().enumerate() {
        let (pos, t) = (i & 3, i >> 2);
        let gp = (0..(pos as u32).count_ones()).fold(one::<E>(), |a, _| a * g);
        *wi = (0..t).fold(gp, |a, _| a * x);
    }
    w
}

/// The weights the terms give: `sum_terms coef eq(point, i)` per cell.
pub fn block_weights_from_terms<E: ChallengeField>(terms: &[EqTerm<E>]) -> [E; 16] {
    let mut w = [E::zero(); 16];
    for (i, wi) in w.iter_mut().enumerate() {
        *wi = terms.iter().fold(E::zero(), |a, t| a + t.coef * eq_at(&t.point, i));
    }
    w
}

/// `<s_j, pw(g)>` for the 16 cells of a block, from the weights.
pub fn block_value<E: ChallengeField>(cells: &[E; 16], terms: &[EqTerm<E>]) -> E {
    let w = block_weights_from_terms(terms);
    cells.iter().zip(&w).fold(E::zero(), |a, (c, wi)| a + *c * *wi)
}

/// The encoded bytes of 1 term of a linear claim on oracle 6 at the block
/// at `block_offset` (11.6 (b): `u32 oracle ++ u64 offset ++ u32 log_size ++
/// pt ++ coef`), the sort key of the terms.
pub fn term_bytes<E: ChallengeField>(oracle: u32, block_offset: u64, t: &EqTerm<E>) -> Vec<u8> {
    let mut v = oracle.to_le_bytes().to_vec();
    v.extend_from_slice(&block_offset.to_le_bytes());
    v.extend_from_slice(&(t.point.len() as u32).to_le_bytes());
    for p in t.point.iter().chain(std::iter::once(&t.coef)) {
        for c in p.coords() {
            v.extend_from_slice(&canon(c).to_le_bytes());
        }
    }
    v
}

/// One labelled cell of an instance (a cell with `e < 3`, `t < 3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MscCell {
    /// Round `j` of the instance.
    pub round: u32,
    pub e: u32,
    pub t: u32,
    /// Cell offset in oracle 6.
    pub cell: u64,
    /// The label index `c = 3 (j (d' + 1) + e) + t` (a counter, not an offset).
    pub label_c: u64,
}

/// The first cell of the block of the proof-wide round index `round_idx`.
pub fn block_offset(round_idx: u64) -> u64 {
    block_offset_at(MSC_SLOT_OFFSET, round_idx)
}

/// [`block_offset`] for an MSC slot that starts at `base` (B10).
pub fn block_offset_at(base: u64, round_idx: u64) -> u64 {
    base + MSC_BLOCK * round_idx
}

/// First cell of the MSC slot of `PE(1, seq, layers)` in oracle 6 (11.4 (c),
/// (l)): the cells of every slot that sorts before `msc` (larger, or equal
/// size and listed earlier). `bwd` adds the Nano backward slots (see
/// [`super::oend::BwdSlots`]). `None` if the layout is not registered, or
/// takes no backward slots (1B). At `(4096, 16)` this is [`MSC_SLOT_OFFSET`];
/// at Nano `(256, L)` it is 524,288 forward and 2,621,440 with `bwd`; at
/// `(8192, 8)` it is 2,621,440 forward.
pub fn msc_slot_base(seq: u32, layers: u32, bwd: super::oend::BwdSlots) -> Option<u64> {
    msc_slot_base_ex(seq, layers, bwd, false)
}

/// [`msc_slot_base`] with the Stage B.2 chained slots when `chain` (Nano
/// `(256, 8)`: 4,718,592). `None` for `chain` without `bwd`.
pub fn msc_slot_base_ex(seq: u32, layers: u32, bwd: super::oend::BwdSlots, chain: bool) -> Option<u64> {
    use super::oend::{boundary_slots_geo_ex, nano_registered, OendGeo};
    let ok_1b = matches!((seq, layers), (4096, 1..=16) | (128, 1 | 2 | 3 | 4 | 16));
    let nano = nano_registered(seq, layers);
    if !(ok_1b || nano) || (ok_1b && bwd.is_some()) || (chain && bwd.is_none()) {
        return None;
    }
    boundary_slots_geo_ex(seq, layers, &OendGeo::of_seq(seq), bwd, chain).into_iter().find(|s| s.name == "msc").map(|s| s.offset)
}

/// The labelled cells of 1 instance of `k` rounds whose first round is the
/// proof-wide round `first_round` (blocks follow in schedule order, 1 per
/// round): `3 k (d' + 1)` ... that is `9 k` cells.
pub fn instance_cells(first_round: u64, k: u32) -> Vec<MscCell> {
    instance_cells_at(MSC_SLOT_OFFSET, first_round, k)
}

/// [`instance_cells`] for an MSC slot that starts at `slot_base` (B10).
pub fn instance_cells_at(slot_base: u64, first_round: u64, k: u32) -> Vec<MscCell> {
    let mut v = Vec::new();
    for j in 0..k {
        let base = block_offset_at(slot_base, first_round + j as u64);
        for e in 0..MSC_COEFFS as u32 {
            for t in 0..MSC_COORDS as u32 {
                v.push(MscCell {
                    round: j,
                    e,
                    t,
                    cell: base + MSC_POS[e as usize] as u64 + 4 * t as u64,
                    label_c: 3 * (j as u64 * MSC_COEFFS as u64 + e as u64) + t as u64,
                });
            }
        }
    }
    v
}

/// The 32-byte label of 1 mask cell: `MSC_TAG || u32 a || u32 b || u64 c`
/// (LE), `a = 0` (bits 16-31 reserved), `b` the proof-wide instance id.
pub fn mask_label(inst: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(MSC_TAG);
    l[16..20].copy_from_slice(&0u32.to_le_bytes());
    l[20..24].copy_from_slice(&inst.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}

/// 1 mask cell value from the per-proof seed (as `merkle::pad_cell`).
pub fn mask_cell(seed: &[u8; 32], inst: u32, c: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &mask_label(inst, c));
    let p = super::gl::P as u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// The 16 cells of the block of round `j` of instance `inst`, as base
/// values (cell `pos + 4 t`; zero cells are 0).
pub fn block_cells(seed: &[u8; 32], inst: u32, j: u32) -> [u64; 16] {
    let mut out = [0u64; 16];
    for e in 0..MSC_COEFFS as u32 {
        for t in 0..MSC_COORDS as u32 {
            let c = 3 * (j as u64 * MSC_COEFFS as u64 + e as u64) + t as u64;
            out[MSC_POS[e as usize] + 4 * t as usize] = mask_cell(seed, inst, c);
        }
    }
    out
}

/// An `E` value of the 3 coordinates of coefficient `e`.
pub fn coeff_e<E: ChallengeField>(cells: &[u64; 16], e: usize) -> E {
    let c: Vec<B> = (0..3).map(|t| B::from(cells[MSC_POS[e] + 4 * t])).collect();
    E::from_coords(&c).expect("3 coordinates")
}

#[cfg(test)]
mod nano_base_tests {
    use super::*;
    use crate::fasr_next::c2p::oend::{boundary_slots_pe, nano_registered};

    #[test]
    fn the_1b_slot_base_is_the_constant_and_the_at_functions_equal_the_fixed_ones() {
        assert_eq!(msc_slot_base(4096, 16, None), Some(MSC_SLOT_OFFSET));
        for l in 1..=16 {
            assert_eq!(msc_slot_base(4096, l, None), Some(MSC_SLOT_OFFSET), "L {l}");
        }
        let at = |s: u32, l: u32| boundary_slots_pe(s, l).into_iter().find(|x| x.name == "msc").unwrap().offset;
        assert_eq!(msc_slot_base(128, 1, None), Some(at(128, 1)));
        assert_eq!(block_offset_at(MSC_SLOT_OFFSET, 12_108), block_offset(12_108));
        assert_eq!(instance_cells_at(MSC_SLOT_OFFSET, 100, 17), instance_cells(100, 17));
        assert_eq!(msc_slot_base(4096, 16, Some(true)), None, "no 1B backward layout");
    }

    #[test]
    fn the_nano_slot_base_is_the_hand_derived_value() {
        for l in [1u32, 2, 8] {
            assert_eq!(msc_slot_base(256, l, None), Some(524_288), "forward S = 256 L {l}");
            assert_eq!(msc_slot_base(256, l, Some(true)), Some(2_621_440), "M1 S = 256 L {l}");
            assert_eq!(msc_slot_base(256, l, Some(false)), Some(2_621_440), "C3 S = 256 L {l}");
        }
        assert_eq!(msc_slot_base(8192, 8, None), Some(2_621_440));
        assert_eq!(msc_slot_base(8192, 8, Some(true)), Some((1 << 25) + (1 << 21) + (1 << 20) + (1 << 19)));
        for (s, l) in [(256u32, 3u32), (8192, 1), (64, 1)] {
            assert!(!nano_registered(s, l));
            assert_eq!(msc_slot_base(s, l, None), None);
        }
        // the 1,584 + 39 round blocks and 2,156 scalar cells fit the slot
        assert!(1_584 * MSC_BLOCK + 624 + 2_156 <= MSC_SLOT_CELLS);
        assert_eq!(block_offset_at(524_288, 804) - 524_288, 804 * 16);
    }

    /// Stage B.2 spec 3.2 (author: Deepak Buddha): `dlogits` and `ce_probs`
    /// (2 x 2^20) sort before `msc`; the 2^16 chained slots sort after it.
    #[test]
    fn the_chained_slot_base_is_the_spec_value() {
        for l in [1u32, 2, 8] {
            assert_eq!(msc_slot_base_ex(256, l, Some(true), true), Some(4_718_592), "chain S = 256 L {l}");
            assert_eq!(msc_slot_base_ex(256, l, Some(false), true), Some(4_718_592), "chain C3 L {l}");
            assert_eq!(msc_slot_base_ex(256, l, Some(true), false), msc_slot_base(256, l, Some(true)), "Stage A stays");
        }
        assert_eq!(msc_slot_base_ex(256, 8, None, true), None, "chain needs bwd");
        assert_eq!(msc_slot_base_ex(4096, 16, Some(true), true), None);
        // S = 8192: tgt, dlogits, ce_probs 2^25; x0, grad_x_1..8, normed_final 2^21
        assert_eq!(msc_slot_base_ex(8192, 8, Some(true), true), Some(3 * (1 << 25) + 10 * (1 << 21) + (1 << 20) + (1 << 19)));
    }
}
