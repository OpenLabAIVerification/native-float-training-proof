//! The semantic A17 guard on the exact-field Nano backward logit gradient.
//!
//! The operand is BR14's committed `dlogits` in token-major, vocabulary-minor
//! order. The guard centers each Goldilocks word as a signed integer, rounds
//! it to FP32, and applies K1-7 to 128 vocabulary entries at a time.
//! Its candidate scales and activity flags are discarded by the trainer.
//!
//! The pass predicate is total on the committed field domain. The centered
//! magnitude is at most (p - 1) / 2 < 2^63, so RNE cannot produce Inf or NaN.
//! Each nonzero tile has a defined raw exponent in [-8, 55], inside UE8M0's
//! admitted range. Clamping active tiles to max(raw, row_max - 6) puts all
//! active scales within six binades. Zero tiles have scale and activity zero.
//! The verifier uses this argument after authenticating the BR14 root. The
//! resulting check establishes the pass predicate. Certifying the GPU's
//! particular execution and its internal tile choices is a separate relation.

use crate::fasr_next::c2p_verify::v4::{BoundarySlot, PeOpts, PeOptsEx, boundary_slot_table_opts};
use crate::fasr_next::c2p_verify::verify::MODE_H1K3E;
use crate::fasr_next::field::P;
use crate::skel::v4v::{Refused, V4Site, V4Verifier};

use super::b3_gemm_ver::{BR14_B3_BASE, BR14_LOG_N, NANO_BR14_WGRADS};
use super::scale_a17_ref::{
    CLAMP_BINADES_PER_OP, MAX_PRODUCT_SPREAD_BINADES, TILE, UE8M0_MAX_EXP, UE8M0_MIN_EXP,
};

#[path = "b3_dlogits_a17_exact.rs"]
pub mod exact;

pub const DLOGITS_ROWS: usize = 256;
pub const DLOGITS_VOCAB: usize = 4096;
pub const DLOGITS_LOG_LEN: u32 = (DLOGITS_ROWS * DLOGITS_VOCAB).ilog2();
const DLOGITS_CENTER_MAX: u64 = (P - 1) / 2;
const DLOGITS_RAW_MIN: i32 = -8;
const DLOGITS_RAW_MAX: i32 = 55;

/// Integer cutoff at the exact RNE midpoint after 448 * 2^e.
/// That float has an even significand and its next word is 2^(e-15) away.
const fn integer_cutoff(e: i32) -> u128 {
    let midpoint = (448u128 << 16) + 1;
    if e >= 16 {
        midpoint << (e - 16)
    } else {
        midpoint >> (16 - e)
    }
}

fn upper_magnitude(e: i32) -> u64 {
    integer_cutoff(e).min(u128::from(DLOGITS_CENTER_MAX)) as u64
}

const _: () = {
    assert!(DLOGITS_ROWS.is_power_of_two() && DLOGITS_VOCAB.is_power_of_two());
    assert!(DLOGITS_VOCAB % TILE == 0);
    assert!(DLOGITS_CENTER_MAX < 1 << 63);
    assert!(UE8M0_MIN_EXP <= DLOGITS_RAW_MIN && DLOGITS_RAW_MAX <= UE8M0_MAX_EXP);
    assert!(integer_cutoff(DLOGITS_RAW_MIN - 1) == 0 && integer_cutoff(DLOGITS_RAW_MIN) >= 1);
    assert!(DLOGITS_CENTER_MAX as u128 <= integer_cutoff(DLOGITS_RAW_MAX));
    assert!(2 * CLAMP_BINADES_PER_OP <= MAX_PRODUCT_SPREAD_BINADES);
};

fn refuse(why: &str) -> Refused {
    Refused {
        site: V4Site::Statement,
        why: format!("Nano dlogits A17 guard: {why}"),
    }
}

fn operand(shape: (u32, u32, u32), opts: PeOptsEx) -> Result<BoundarySlot, Refused> {
    let (batch, seq, layers) = shape;
    if batch != 1 || seq as usize != DLOGITS_ROWS || layers != 8 || opts != PeOpts::M1_BWD_CHAIN {
        return Err(refuse("expected the Nano chained training layout"));
    }
    let slot = boundary_slot_table_opts(seq, layers, opts)
        .and_then(|table| table.into_iter().find(|s| s.name == "dlogits"))
        .ok_or_else(|| refuse("the chained layout has no dlogits slot"))?;
    let len = 1u64 << DLOGITS_LOG_LEN;
    if slot.log_size != DLOGITS_LOG_LEN
        || !slot.private
        || slot.offset % len != 0
        || slot
            .offset
            .checked_add(len)
            .is_none_or(|end| end > BR14_B3_BASE)
    {
        return Err(refuse("unexpected dlogits slot encoding"));
    }
    Ok(slot)
}

/// Discharge the exact-field operand's A17 pass predicate after the private
/// Nano proof-end has authenticated the step's BR14 root.
pub fn verify_committed_dlogits_guard(
    v: &V4Verifier,
    expected_br14: [u8; 32],
) -> Result<(), Refused> {
    let root = v.boundary_record();
    if root.root != expected_br14
        || root.log_n != BR14_LOG_N
        || root.mode != MODE_H1K3E
        || !v.st.hiding.weights()
        || v.br14_wgrad_end_opened() != 2 * NANO_BR14_WGRADS
    {
        return Err(refuse("the private Nano BR14 opening has not passed"));
    }
    operand(v.st.shape, v.pe_opts_ex())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::{B, canon};
    use crate::tv::scale_a17_ref::{compute_a17_row, tile_amax_bits, verify_a17_row};

    /// The optimized exact relation needs one FP32 rounding per tile:
    /// max_i |RNE32(center(x_i))| = RNE32(max_i |center(x_i)|).
    /// Centered positive and negative integers produce equal magnitudes.
    fn centered_magnitude(x: B) -> u64 {
        let x = canon(x);
        x.min(P - x)
    }

    fn rne_magnitude(x: u64) -> u32 {
        if x == 0 {
            return 0;
        }
        let mut exp = x.ilog2();
        let mut sig = if exp <= 23 {
            x << (23 - exp)
        } else {
            let shift = exp - 23;
            let q = x >> shift;
            let rem = x & ((1 << shift) - 1);
            let half = 1 << (shift - 1);
            q + u64::from(rem > half || (rem == half && q & 1 != 0))
        };
        if sig == 1 << 24 {
            sig >>= 1;
            exp += 1;
        }
        ((127 + exp) << 23) | (sig as u32 & 0x007f_ffff)
    }

    /// Largest centered magnitude whose FP32 RNE is <= 448 * 2^e.
    /// The threshold has an even significand. Include the midpoint between
    /// it and the next representable value (a gap of 2^(e-15)).
    fn raw_exponent(m: u64) -> i32 {
        if m == 0 {
            return 0;
        }
        (DLOGITS_RAW_MIN..=DLOGITS_RAW_MAX)
            .find(|&e| m <= upper_magnitude(e))
            .expect("every centered magnitude is in the A17 range")
    }

    /// Independent reproduction of the exact host conversion in the guard.
    fn native_guard_word(x: B) -> u32 {
        let x = canon(x);
        let signed = if x > P / 2 {
            -((P - x) as i64)
        } else {
            x as i64
        };
        (signed as f32).to_bits()
    }

    #[test]
    fn centered_a17_exact_thresholds_match_the_fp32_guard() {
        let mut sample = vec![0, 1, DLOGITS_CENTER_MAX - 1, DLOGITS_CENTER_MAX];
        for e in DLOGITS_RAW_MIN - 1..=DLOGITS_RAW_MAX {
            let x = upper_magnitude(e);
            sample.extend(x.saturating_sub(2)..=x.saturating_add(2).min(DLOGITS_CENTER_MAX));
        }
        for e in 23..=62 {
            let x = 1u64 << e;
            let even_tie = x + (1 << (e - 23)) / 2;
            let odd_tie = even_tie + (1 << (e - 23));
            sample.extend([x - 1, x, x + 1, even_tie, odd_tie]);
        }
        for abs in sample {
            for x in [B::from(abs), B::from(if abs == 0 { 0 } else { P - abs })] {
                let native = native_guard_word(x) & 0x7fff_ffff;
                assert_eq!(rne_magnitude(centered_magnitude(x)), native);
                assert_eq!(
                    raw_exponent(abs),
                    super::super::scale_a17_ref::e_raw_unclamped(native)
                        .unwrap()
                        .unwrap_or(0)
                );
            }
        }
    }

    #[test]
    fn nano_a17_guard_shape_and_tile_maxima_match_the_mirror() {
        let slot = operand((1, DLOGITS_ROWS as u32, 8), PeOpts::M1_BWD_CHAIN).unwrap();
        assert_eq!(1usize << slot.log_size, DLOGITS_ROWS * DLOGITS_VOCAB);
        let n = DLOGITS_ROWS * DLOGITS_VOCAB;
        let tiles_per_row = DLOGITS_VOCAB / TILE;
        let values: Vec<_> = (0..n)
            .map(|i| {
                let row = i / DLOGITS_VOCAB;
                let tile = i / TILE % tiles_per_row;
                let lane = i % TILE;
                let abs = if row % 19 == 0 || tile % 11 == 0 {
                    0
                } else if lane % 9 == 0 {
                    let e = DLOGITS_RAW_MIN + ((row * 7 + tile * 17) % 64) as i32;
                    upper_magnitude(e)
                        .saturating_add((lane % 3) as u64)
                        .min(DLOGITS_CENTER_MAX)
                } else {
                    ((row + 1) * (lane + tile)) as u64
                };
                B::from(if abs == 0 || i % 2 == 0 { abs } else { P - abs })
            })
            .collect();
        let mirror: Vec<_> = values.iter().copied().map(native_guard_word).collect();
        let reference_max = tile_amax_bits(&mirror, DLOGITS_ROWS, DLOGITS_VOCAB, 1).unwrap();
        let maxima: Vec<_> = values
            .chunks_exact(TILE)
            .map(|tile| tile.iter().copied().map(centered_magnitude).max().unwrap())
            .collect();
        assert_eq!(maxima.len(), DLOGITS_ROWS * tiles_per_row);
        for (row, reference) in maxima
            .chunks_exact(tiles_per_row)
            .zip(reference_max.chunks_exact(tiles_per_row))
        {
            let raw: Vec<_> = row.iter().copied().map(raw_exponent).collect();
            let flags: Vec<u8> = row.iter().map(|&max| u8::from(max != 0)).collect();
            let max = raw
                .iter()
                .zip(&flags)
                .filter_map(|(&e, &nz)| (nz != 0).then_some(e))
                .max();
            let scales: Vec<_> = raw
                .iter()
                .zip(&flags)
                .map(|(&e, &nz)| {
                    if nz == 0 {
                        0
                    } else {
                        e.max(max.unwrap() - CLAMP_BINADES_PER_OP)
                    }
                })
                .collect();
            assert!(
                row.iter()
                    .zip(reference)
                    .all(|(&m, &w)| rne_magnitude(m) == w)
            );
            let witness = compute_a17_row(reference).unwrap();
            assert_eq!(witness.e_raw, raw);
            assert_eq!(witness.nz, flags);
            assert_eq!(witness.e_max, max);
            assert_eq!(witness.e_clamped, scales);
            assert!(verify_a17_row(reference, &scales, &flags).unwrap() <= CLAMP_BINADES_PER_OP);
        }
    }
}
