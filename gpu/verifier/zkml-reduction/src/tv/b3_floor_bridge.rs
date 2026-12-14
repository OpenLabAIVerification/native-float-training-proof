//! Canonical producer reads for the Nano floor-exponent boundary.
//!
//! The optimizer's block format places floor vectors in the order used by
//! its gradient reconstruction. A producer opening reads the individual
//! authenticated cast columns with the corresponding subcube weights.
//! Unused cells of each physical BR14 floor block therefore evaluate as zero.

use ark_ff::{One, Zero};

use crate::fasr_next::b1_k17::CastCol;
use crate::fasr_next::field::B;
#[cfg(any(test, feature = "test-support"))]
use crate::fasr_next::field::embed_i128;
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};
#[cfg(any(test, feature = "test-support"))]
use crate::wipe::SecretVec;

use super::b3_gemm_ver::home_value;
use super::b3_gradient_bridge::{FLOOR_BLOCK_CELLS, FLOOR_BLOCK_LOG, floor_block};
#[cfg(any(test, feature = "test-support"))]
use super::b3_gradient_bridge::{FLOOR_BLOCKS, FLOOR_HEAD};
#[cfg(any(test, feature = "test-support"))]
use super::b3_trace::{B3Trace, CastTrace};
use super::b3_wgrad_schedule::nano_layer_wgrad_slots;
use super::deg5_zc::{AtomSpec, eq_table};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::head_bwd_oracle::{
    HEAD_RF_BASE, HEAD_RS_BASE, HeadArm, HeadSlot, OHeadBwdLayout, ORACLE_HEAD_BWD,
};
use super::layer_bwd_oracle::{CastSite, LCol, LayerBwdLayout};

/// Canonical part offsets in each optimizer-ordered layer floor block.
/// The optimizer shares the L24 floor across gate/up and L26 across Q/K/V.
pub const LAYER_FLOOR_PARTS: [(CastSite, u64); 11] = [
    (CastSite::L4, 0),
    (CastSite::L6, 1024),
    (CastSite::L23, 2048),
    (CastSite::L17, 3072),
    (CastSite::L9, 3328),
    (CastSite::L2, 3584),
    (CastSite::L26, 4352),
    (CastSite::L25, 4608),
    (CastSite::L24, 4864),
    (CastSite::L19, 6656),
    (CastSite::L21, 6720),
];

/// (cast, offset, log size) in the optimizer-ordered head floor block.
pub const HEAD_FLOOR_PARTS: [(HeadArm, u64, u32); 3] = [
    (HeadArm::H3, 0, 12),
    (HeadArm::H4, 4096, 8),
    (HeadArm::H6, 4352, 8),
];

/// The next home after the head tie, the H6 grid tie and four GEMM homes.
pub const HEAD_FLOOR_HOME: u64 = HEAD_RS_BASE + 24;
const _: () = assert!(HEAD_FLOOR_HOME + 4 <= HEAD_RF_BASE);

fn refusal(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Shape,
        why: format!("Nano floor source: {}", why.into()),
    }
}

/// First unused four-cell home after the GEMM consumer reads.
pub fn layer_floor_home(lay: &LayerBwdLayout) -> Result<u64, Refused> {
    let (_, reads) = nano_layer_wgrad_slots(lay)?;
    let home = reads
        .iter()
        .flat_map(|r| std::iter::once(r.home).chain(r.tile_home))
        .max()
        .and_then(|offset| offset.checked_add(4))
        .ok_or_else(|| refusal("missing preceding mask homes"))?;
    if home % 4 != 0
        || home
            .checked_add(4)
            .is_none_or(|end| end > lay.map.plan.mask_hi)
    {
        return Err(refusal("floor mask home outside the layer mask range"));
    }
    Ok(home)
}

fn public_subcube_weight(offset: u64, log_size: u32, point: &[E]) -> E {
    point
        .iter()
        .enumerate()
        .skip(log_size as usize)
        .fold(E::one(), |coef, (j, &r)| {
            coef * if (offset >> j) & 1 == 1 {
                r
            } else {
                E::one() - r
            }
        })
}

fn checked_part_end(offset: u64, log_size: u32, previous_end: u64) -> Result<u64, Refused> {
    if log_size > FLOOR_BLOCK_LOG {
        return Err(refusal("floor vector is wider than a floor block"));
    }
    let size = 1 << log_size;
    let end = offset
        .checked_add(size)
        .ok_or_else(|| refusal("floor span overflow"))?;
    if offset < previous_end || offset % size != 0 || end > FLOOR_BLOCK_CELLS {
        return Err(refusal(
            "floor subcubes must be aligned, disjoint and inside the block",
        ));
    }
    Ok(end)
}

fn source_claim<const N: usize>(
    columns: [Result<(u64, u32, AtomSpec), Refused>; N],
    oracle: u32,
    home: u64,
    point: &[E],
    lambda: E,
    value: E,
) -> Result<LinClaim<E>, Refused> {
    if point.len() != FLOOR_BLOCK_LOG as usize || lambda.is_zero() {
        return Err(refusal("wrong opening point or zero mask weight"));
    }
    let mut terms = Vec::with_capacity(N + 1);
    let mut end = 0;
    for column in columns {
        let (offset, log_size, source) = column?;
        end = checked_part_end(offset, log_size, end)?;
        if source.oracle != oracle || source.log_size != log_size {
            return Err(refusal(
                "producer floor column has the wrong oracle or width",
            ));
        }
        let coef = public_subcube_weight(offset, log_size, point);
        terms.push(LinTerm {
            oracle,
            offset: source.offset,
            log_size,
            point: point[..log_size as usize].to_vec(),
            coef,
        });
    }
    terms.push(home_term(oracle, home, lambda)?);
    Ok(LinClaim { terms, value }.canonical())
}

pub fn layer_floor_source_claim(
    lay: &LayerBwdLayout,
    point: &[E],
    lambda: E,
    value: E,
) -> Result<LinClaim<E>, Refused> {
    floor_block(Some(lay.map.layer))?;
    let columns = LAYER_FLOOR_PARTS.map(|(site, offset)| {
        let col = lay
            .casts
            .iter()
            .find(|cast| cast.site == site)
            .ok_or_else(|| refusal(format!("missing layer cast {site:?}")))?
            .need(LCol::EFloor)
            .map_err(refusal)?;
        Ok((offset, site.nano_shape().fl_bits, col))
    });
    source_claim(
        columns,
        ORACLE_LAYER_MAIN,
        layer_floor_home(lay)?,
        point,
        lambda,
        value,
    )
}

pub fn head_floor_source_claim(
    lay: &OHeadBwdLayout,
    point: &[E],
    lambda: E,
    value: E,
) -> Result<LinClaim<E>, Refused> {
    let columns = HEAD_FLOOR_PARTS.map(|(arm, offset, log_size)| {
        lay.map
            .spec(HeadSlot::Cast(arm, CastCol::EFloor))
            .map(|col| (offset, log_size, col))
            .ok_or_else(|| refusal(format!("missing head cast {arm:?}")))
    });
    source_claim(
        columns,
        ORACLE_HEAD_BWD,
        HEAD_FLOOR_HOME,
        point,
        lambda,
        value,
    )
}

/// Pack the physical BR14 floor blocks using the captured producer floors in
/// their optimizer order. Unused and padded cells remain zero.
#[cfg(any(test, feature = "test-support"))]
pub fn pack_floor_blocks(trace: &B3Trace) -> Result<SecretVec<B>, Refused> {
    if trace.layers.len() != FLOOR_HEAD
        || trace
            .layers
            .iter()
            .enumerate()
            .any(|(index, layer)| layer.layer != index)
    {
        return Err(refusal("expected eight Nano layers in canonical order"));
    }
    let mut packed = SecretVec::new(vec![B::zero(); FLOOR_BLOCKS * FLOOR_BLOCK_CELLS as usize]);
    let blocks = packed.chunks_exact_mut(FLOOR_BLOCK_CELLS as usize);
    for (index, dst) in blocks.enumerate() {
        if index == FLOOR_HEAD {
            let parts = HEAD_FLOOR_PARTS
                .into_iter()
                .map(|(arm, offset, log)| (format!("{arm:?}"), offset, log));
            pack_block(dst, &trace.head.casts, parts)?;
        } else {
            let parts = LAYER_FLOOR_PARTS
                .into_iter()
                .map(|(site, offset)| (format!("{site:?}"), offset, site.nano_shape().fl_bits));
            pack_block(dst, &trace.layers[index].casts, parts)?;
        }
    }
    Ok(packed)
}

#[cfg(any(test, feature = "test-support"))]
fn pack_block(
    dst: &mut [B],
    casts: &[CastTrace],
    parts: impl Iterator<Item = (String, u64, u32)>,
) -> Result<(), Refused> {
    let mut end = 0;
    for (name, offset, log) in parts {
        end = checked_part_end(offset, log, end)?;
        let floor = casts
            .iter()
            .find(|cast| cast.site == name)
            .ok_or_else(|| refusal(format!("missing captured cast {name}")))?;
        let dest = &mut dst[offset as usize..end as usize];
        if dest.len() != floor.e_floor.len() || dest.len() != floor.row_nz.len() {
            return Err(refusal(format!("captured floor size differs for {name}")));
        }
        for ((cell, &exponent), &active) in dest
            .iter_mut()
            .zip(floor.e_floor.iter())
            .zip(floor.row_nz.iter())
        {
            if active > 1 || (active == 0 && exponent != 0) {
                return Err(refusal(format!("invalid zero-row floor for {name}")));
            }
            *cell = embed_i128(i128::from(exponent));
        }
    }
    Ok(())
}

/// Honest prover evaluation of one packed block and its already-committed pad.
pub fn masked_floor_value(
    block: &[B],
    point: &[E],
    lambda: E,
    mask: &[B; 4],
) -> Result<E, Refused> {
    if block.len() != FLOOR_BLOCK_CELLS as usize
        || point.len() != FLOOR_BLOCK_LOG as usize
        || lambda.is_zero()
    {
        return Err(refusal("wrong floor block, point or mask weight"));
    }
    let visible = block
        .iter()
        .zip(eq_table(point))
        .fold(E::zero(), |sum, (&word, weight)| sum + lift(word) * weight);
    Ok(visible + lambda * home_value(mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::eval_term;
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::b3_gradient_bridge::{
        floor_br14_home, floor_br14_offset, floor_end_claim, floor_point,
    };
    use crate::tv::b3_trace::{CAST_SITES, HEAD_CASTS};
    use crate::tv::f8_contract::ORACLE_BR14;
    use crate::tv::layer_bwd_oracle::LayerBwdMap;
    use crate::tv::m1_bwd_chain::{
        head_b3::head_b3_layout,
        layers_b3::{LAYERS_B3_THREE_LIMB, layers_b3_layout},
    };

    #[test]
    fn floor_source_reads_all_nano_optimizer_spans_with_zero_padding() {
        for block in 0..FLOOR_BLOCKS {
            let (parts, producer_home, claim_builder): (
                Vec<_>,
                _,
                Box<dyn Fn(&[E], E, E) -> LinClaim<E>>,
            ) = if block == FLOOR_HEAD {
                let layout = head_b3_layout(8, vec![0; 256]).unwrap();
                let parts = HEAD_FLOOR_PARTS.map(|(arm, offset, log)| {
                    let col = layout
                        .map
                        .spec(HeadSlot::Cast(arm, CastCol::EFloor))
                        .unwrap();
                    let index = HeadArm::CASTS.iter().position(|&site| site == arm).unwrap();
                    (HEAD_CASTS[index], offset, log, col)
                });
                (
                    parts.to_vec(),
                    (ORACLE_HEAD_BWD, HEAD_FLOOR_HOME),
                    Box::new(move |point, lambda, value| {
                        head_floor_source_claim(&layout, point, lambda, value).unwrap()
                    }),
                )
            } else {
                let layer = block as u32;
                let map = LayerBwdMap::nano(layer, LAYERS_B3_THREE_LIMB, 8).unwrap();
                let rows = map.shapes.div.map_or(0, |d| 1 << d.row_bits);
                let layout = layers_b3_layout(layer, &vec![1; rows]).unwrap();
                let parts = LAYER_FLOOR_PARTS.map(|(site, offset)| {
                    let col = layout
                        .casts
                        .iter()
                        .find(|cast| cast.site == site)
                        .unwrap()
                        .need(LCol::EFloor)
                        .unwrap();
                    (
                        CAST_SITES[site.id() as usize],
                        offset,
                        site.nano_shape().fl_bits,
                        col,
                    )
                });
                let home = layer_floor_home(&layout).unwrap();
                (
                    parts.to_vec(),
                    (ORACLE_LAYER_MAIN, home),
                    Box::new(move |point, lambda, value| {
                        layer_floor_source_claim(&layout, point, lambda, value).unwrap()
                    }),
                )
            };

            let mut packed = vec![B::zero(); FLOOR_BLOCK_CELLS as usize];
            let mut columns = CellRegions::default();
            let mut expected = packed.clone();
            let mut casts = Vec::new();
            for (part, &(site, offset, log, col)) in parts.iter().enumerate() {
                let len = 1 << log;
                let row_nz: Vec<u8> = (0..len)
                    .map(|i| u8::from((i + block + part) % 7 != 0))
                    .collect();
                let floors: Vec<i32> = row_nz
                    .iter()
                    .enumerate()
                    .map(|(i, &nz)| {
                        if nz == 0 {
                            0
                        } else {
                            ((i + block + part) % 31) as i32 - 15
                        }
                    })
                    .collect();
                let words: Vec<B> = floors.iter().map(|&e| embed_i128(i128::from(e))).collect();
                let start = offset as usize;
                expected[start..start + len].copy_from_slice(&words);
                columns.0.push((col.oracle, col.offset, words));
                casts.push(CastTrace {
                    site,
                    rows: 0,
                    k: 0,
                    tile: 0,
                    b_bits: 0,
                    w: SecretVec::new(Vec::new()),
                    grid: SecretVec::new(Vec::new()),
                    group: Vec::new(),
                    e_floor: SecretVec::new(floors),
                    row_nz: SecretVec::new(row_nz),
                });
            }
            pack_block(
                &mut packed,
                &casts,
                parts
                    .iter()
                    .map(|&(site, offset, log, _)| (site.to_owned(), offset, log)),
            )
            .unwrap();
            assert_eq!(packed, expected, "floor block {block}");

            let mask = [
                B::from(41u64),
                B::from(43u64),
                B::from(47u64),
                B::from(53u64),
            ];
            let roots = [[17; 32]; 3];
            let roots = if block == FLOOR_HEAD {
                &roots[..2]
            } else {
                &roots[..]
            };
            let (point, lambda) = floor_point(&[11; 32], &[13; 32], block, roots).unwrap();
            let value = masked_floor_value(&packed, &point, lambda, &mask).unwrap();
            let (oracle, home) = producer_home;
            columns.0.push((oracle, home, mask.to_vec()));
            let end = floor_end_claim(block, &point, lambda, value).unwrap();
            columns
                .0
                .push((ORACLE_BR14, floor_br14_offset(block).unwrap(), packed));
            columns
                .0
                .push((ORACLE_BR14, floor_br14_home(block).unwrap(), mask.to_vec()));
            for claim in [claim_builder(&point, lambda, value), end] {
                let opened = claim
                    .terms
                    .iter()
                    .map(|term| eval_term(&columns, term).unwrap())
                    .sum::<E>();
                assert_eq!(opened, claim.value, "floor block {block}");
            }
        }
    }
}
