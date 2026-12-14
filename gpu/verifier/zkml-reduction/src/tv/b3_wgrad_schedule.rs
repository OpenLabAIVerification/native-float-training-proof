//! Canonical consumers of the Nano B3 weight-gradient operand openings.

use ark_ff::{One, Zero};

use super::b3_gemm_ver::{
    B3ColPlacement, B3GemmOut, B3M0Claim, B3M0Placement, B3OperandSrc, NANO_BR14_WGRADS,
    nano_br14_wgrad_rows,
};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::head_bwd_oracle::{
    HEAD_H6_GRID_TIE_HOME, HEAD_RF_BASE, HeadArm, HeadSlot, OHeadBwdLayout, ORACLE_HEAD_BWD,
};
use super::layer_bwd_oracle::{
    LCol, LayerBwdLayout, LayerCastReadSlot, LayerConsumerRead, StarSite, layer_cast_read_slots,
    m0_claim,
};
use crate::fasr_next::b1_k17::CastCol;
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::{Refused, V4Site};

const NAME: &str = "B3 weight-gradient producer schedule";
/// Four 4-cell homes for the head wgrad, after the head and H6 tie homes.
const HEAD_WGRAD_HOME: u64 = HEAD_H6_GRID_TIE_HOME + 4;
const _: () = assert!(HEAD_WGRAD_HOME + 16 <= HEAD_RF_BASE);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgradOperandSide {
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgradOperand {
    pub row: usize,
    pub side: WgradOperandSide,
    pub source: B3OperandSrc,
    pub point_width: usize,
    /// Zero-based read of this same producer, within canonical wgrad order.
    pub occurrence: usize,
}

impl WgradOperand {
    pub fn m0(self, output: &B3GemmOut) -> &B3M0Claim {
        match self.side {
            WgradOperandSide::A => &output.m0_a,
            WgradOperandSide::B => &output.m0_b,
        }
    }

    pub fn layer_read(self, output: &B3GemmOut) -> Result<LayerConsumerRead, Refused> {
        let read = self.m0(output);
        match self.source {
            B3OperandSrc::LayerCast { site, .. }
                if read.rho2.len() == self.point_width && !read.kappa.is_zero() =>
            {
                Ok(LayerConsumerRead {
                    site,
                    rho2: read.rho2.clone(),
                    kappa: read.kappa,
                    value: read.value,
                })
            }
            _ => Err(Refused {
                site: V4Site::Shape,
                why: format!(
                    "{NAME}: row {} {:?}: not a scheduled layer cast read",
                    self.row, self.side
                ),
            }),
        }
    }

    pub fn layer_placements(
        self,
        lay: &LayerBwdLayout,
        slot: &LayerCastReadSlot,
    ) -> Result<(B3M0Placement, B3ColPlacement), Refused> {
        let refuse = |why| Refused {
            site: V4Site::Shape,
            why,
        };
        let wrong = || {
            refuse(format!(
                "{NAME}: row {} {:?}: not a scheduled layer cast slot",
                self.row, self.side
            ))
        };
        let cast = lay.casts.get(slot.cast_index).ok_or_else(wrong)?;
        if self.source
            != (B3OperandSrc::LayerCast {
                layer: lay.map.layer,
                site: cast.site,
            })
            || self.point_width != slot.point_width
        {
            return Err(wrong());
        }
        let home_cell = slot.tile_home.ok_or_else(wrong)?;
        let tile = cast.need(LCol::TileMul).map_err(refuse)?;
        Ok((
            B3M0Placement::LayerO2Y2 {
                y1: slot.y1,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell: slot.home,
            },
            B3ColPlacement {
                oracle: tile.oracle,
                offset: tile.offset,
                home_oracle: ORACLE_LAYER_MAIN,
                home_cell,
            },
        ))
    }

    pub fn check_layer_tmul(
        self,
        lay: &LayerBwdLayout,
        slot: &LayerCastReadSlot,
        output: &B3GemmOut,
    ) -> Result<(), Refused> {
        let (_, placement) = self.layer_placements(lay, slot)?;
        let refuse = || Refused {
            site: V4Site::Input,
            why: format!(
                "{NAME}: row {} {:?}: tile multiplier claim differs from the scheduled read",
                self.row, self.side
            ),
        };
        let (claim, kappa_index) = match self.side {
            WgradOperandSide::A => (&output.tmul_a_claim, 1),
            WgradOperandSide::B => (output.tmul_b_claim.as_ref().ok_or_else(refuse)?, 3),
        };
        let &kappa = output
            .kappas
            .get(kappa_index)
            .filter(|k| !k.is_zero())
            .ok_or_else(refuse)?;
        let log_size = lay.casts[slot.cast_index].shape.kb();
        let rho2 = &self.m0(output).rho2;
        let n = rho2.len().checked_sub(log_size).ok_or_else(refuse)?;
        let data = LinTerm {
            oracle: placement.oracle,
            offset: placement.offset,
            log_size: log_size as u32,
            point: rho2[n..].to_vec(),
            coef: E::one(),
        };
        let home = home_term(placement.home_oracle, placement.home_cell, kappa)?;
        let want = LinClaim {
            terms: vec![data, home],
            value: claim.value,
        }
        .canonical();
        if claim.canonical() != want {
            return Err(refuse());
        }
        Ok(())
    }

    /// The head proof's TYPE_FP8 lookup authenticates the M0 column against
    /// the cast code, and its cast arm authenticates the tile multiplier.
    /// Commit fresh masks in these homes and include both resulting claims
    /// in that head's C2' opening.
    pub fn head_placements(
        self,
        head: &OHeadBwdLayout,
    ) -> Result<(B3M0Placement, B3ColPlacement), Refused> {
        let refuse = |why| Refused {
            site: V4Site::Shape,
            why: format!("{NAME}: row {} {:?}: {why}", self.row, self.side),
        };
        let (arm, home) = match (self.row, self.side, self.source, self.occurrence) {
            (0, WgradOperandSide::A, B3OperandSrc::HeadCast { arm: HeadArm::H3 }, 0) => {
                (HeadArm::H3, HEAD_WGRAD_HOME)
            }
            (0, WgradOperandSide::B, B3OperandSrc::HeadCast { arm: HeadArm::H4 }, 0) => {
                (HeadArm::H4, HEAD_WGRAD_HOME + 8)
            }
            _ => return Err(refuse("only H3 and H4 produce the scheduled head operands")),
        };
        let m0 = head
            .map
            .spec(HeadSlot::Cast(arm, CastCol::M0))
            .ok_or_else(|| refuse("the head layout owes the M0 column"))?;
        let tmul = head
            .map
            .spec(HeadSlot::Cast(arm, CastCol::TileMul))
            .ok_or_else(|| refuse("the head layout owes the tile multiplier column"))?;
        if m0.log_size as usize != self.point_width
            || m0.oracle != ORACLE_HEAD_BWD
            || tmul.oracle != ORACLE_HEAD_BWD
        {
            return Err(refuse(
                "the head cast columns do not match the GEMM operand",
            ));
        }
        Ok((
            B3M0Placement::DirectCol {
                oracle: m0.oracle,
                offset: m0.offset,
                home_oracle: ORACLE_HEAD_BWD,
                home_cell: home,
            },
            B3ColPlacement {
                oracle: tmul.oracle,
                offset: tmul.offset,
                home_oracle: ORACLE_HEAD_BWD,
                home_cell: home + 4,
            },
        ))
    }

    /// Route the two head GEMM finals to their exact C2' opening columns.
    pub fn check_head_claims(
        self,
        lay: &OHeadBwdLayout,
        output: &B3GemmOut,
    ) -> Result<[LinClaim<E>; 2], Refused> {
        let (m0, tile) = self.head_placements(lay)?;
        let wrong = || Refused {
            site: V4Site::Input,
            why: format!("{NAME}: head {:?}: GEMM finals differ from the scheduled opening", self.side),
        };
        let B3M0Placement::DirectCol { oracle, offset, home_oracle, home_cell } = m0 else {
            return Err(wrong());
        };
        let read = self.m0(output);
        let (tmul, m0_index, tile_index) = match self.side {
            WgradOperandSide::A => (&output.tmul_a_claim, 0, 1),
            WgradOperandSide::B => (output.tmul_b_claim.as_ref().ok_or_else(wrong)?, 2, 3),
        };
        if read.rho2.len() != self.point_width
            || read.kappa.is_zero()
            || output.kappas.get(m0_index) != Some(&read.kappa)
        {
            return Err(wrong());
        }
        let m0_data = LinTerm {
            oracle, offset, log_size: self.point_width as u32,
            point: read.rho2.clone(), coef: E::one(),
        };
        let m0_home = home_term(home_oracle, home_cell, read.kappa)?;
        let want_m0 = LinClaim { terms: vec![m0_data, m0_home], value: read.value }.canonical();
        let arm = match self.source {
            B3OperandSrc::HeadCast { arm } => arm,
            _ => return Err(wrong()),
        };
        let tile_log = lay.map.spec(HeadSlot::Cast(arm, CastCol::TileMul)).ok_or_else(wrong)?.log_size;
        let tile_start = read.rho2.len().checked_sub(tile_log as usize).ok_or_else(wrong)?;
        let &kappa = output.kappas.get(tile_index).filter(|k| !k.is_zero()).ok_or_else(wrong)?;
        let tile_data = LinTerm {
            oracle: tile.oracle, offset: tile.offset, log_size: tile_log,
            point: read.rho2[tile_start..].to_vec(), coef: E::one(),
        };
        let tile_home = home_term(tile.home_oracle, tile.home_cell, kappa)?;
        let want_tile = LinClaim { terms: vec![tile_data, tile_home], value: tmul.value }.canonical();
        if read.claim.canonical() != want_m0 || tmul.canonical() != want_tile {
            return Err(wrong());
        }
        Ok([want_m0, want_tile])
    }

    /// Check that this GEMM final names the exact masked read produced by a
    /// layer's cast relation. The caller must still verify the layer opening
    /// containing this star and its LogUp* relation.
    pub fn check_layer_m0(
        self,
        layer: u32,
        star: &StarSite,
        consumer: &B3M0Claim,
    ) -> Result<(), Refused> {
        let refuse = |why| Refused {
            site: V4Site::Input,
            why: format!("{NAME}: row {} {:?}: {why}", self.row, self.side),
        };
        if self.source
            != (B3OperandSrc::LayerCast {
                layer,
                site: star.site,
            })
        {
            return Err(refuse("the opening belongs to a different cast producer"));
        }
        if star.k != self.point_width
            || consumer.rho2.len() != self.point_width
            || consumer.rho2 != star.rho2
        {
            return Err(refuse("the producer did not use the GEMM consumer point"));
        }
        if consumer.kappa.is_zero()
            || consumer.kappa != star.kappa
            || consumer.value != star.m0.value
        {
            return Err(refuse(
                "the producer did not use the GEMM mask weight and masked final",
            ));
        }
        let want = m0_claim(star.y1, star.home, consumer.kappa, consumer.value)?;
        if consumer.claim.canonical() != want || star.m0.canonical() != want {
            return Err(refuse(
                "the masked read does not refer to the scheduled Y2 cells and home",
            ));
        }
        Ok(())
    }
}

/// One entry per GEMM operand, ordered by canonical BR14 row and side A then B.
pub fn nano_wgrad_operands() -> Result<Vec<WgradOperand>, Refused> {
    let rows = nano_br14_wgrad_rows()?;
    let mut operands: Vec<WgradOperand> = Vec::with_capacity(2 * NANO_BR14_WGRADS);
    for (row, info) in rows.iter().enumerate() {
        let spec = &info.spec;
        for (side, source, width) in [
            (WgradOperandSide::A, spec.op_a, spec.a_m0_log_size()),
            (WgradOperandSide::B, spec.op_b, spec.b_m0_log_size()),
        ] {
            if matches!(source, B3OperandSrc::Mr14Weight { .. }) {
                return Err(Refused {
                    site: V4Site::Shape,
                    why: format!("{NAME}: row {row} {side:?} must come from a cast producer"),
                });
            }
            let occurrence = operands
                .iter()
                .filter(|prior| prior.source == source)
                .count();
            operands.push(WgradOperand {
                row,
                side,
                source,
                point_width: width as usize,
                occurrence,
            });
        }
    }
    Ok(operands)
}

/// The ordered Nano consumers and precommit locations for one layer.
pub fn nano_layer_wgrad_slots(
    lay: &LayerBwdLayout,
) -> Result<(Vec<WgradOperand>, Vec<LayerCastReadSlot>), Refused> {
    let mut consumers = Vec::new();
    let mut sites = Vec::new();
    for request in nano_wgrad_operands()? {
        if let B3OperandSrc::LayerCast { layer, site } = request.source {
            if layer == lay.map.layer {
                consumers.push(request);
                sites.push(site);
            }
        }
    }
    let refuse = |why| Refused {
        site: V4Site::Shape,
        why,
    };
    let slots = layer_cast_read_slots(lay, &sites).map_err(refuse)?;
    if consumers.len() != 14
        || slots.iter().any(|slot| {
            slot.consumer
                .is_some_and(|i| slot.point_width != consumers[i].point_width)
        })
    {
        return Err(refuse(format!(
            "{NAME}: layer {} does not match the Nano GEMM geometry",
            lay.map.layer
        )));
    }
    Ok((consumers, slots))
}

/// Derive the head row's physical locations from the head layout.
pub fn nano_head_wgrad_layout(head: &OHeadBwdLayout) -> Result<super::b3_gemm_ver::B3GemmLayout, Refused> {
    let operands = nano_wgrad_operands()?;
    nano_wgrad_layout(0, operands[0].head_placements(head)?, operands[1].head_placements(head)?)
}

/// Derive the seven local GEMM layouts from the layer's cast schedule.
pub fn nano_layer_wgrad_layouts(lay: &LayerBwdLayout) -> Result<Vec<super::b3_gemm_ver::B3GemmLayout>, Refused> {
    let (operands, slots) = nano_layer_wgrad_slots(lay)?;
    let mut by_consumer = vec![None; operands.len()];
    for slot in &slots {
        if let Some(index) = slot.consumer {
            by_consumer[index] = Some(operands[index].layer_placements(lay, slot)?);
        }
    }
    let bad = || Refused { site: V4Site::Shape, why: format!("{NAME}: missing layer mask home") };
    operands.chunks_exact(2).zip(by_consumer.chunks_exact(2)).map(|(requests, pair)| {
        nano_wgrad_layout(requests[0].row, pair[0].clone().ok_or_else(bad)?, pair[1].clone().ok_or_else(bad)?)
    }).collect()
}

fn nano_wgrad_layout(
    row: usize,
    (m0_a, tmul_a): (B3M0Placement, B3ColPlacement),
    (m0_b, tmul_b): (B3M0Placement, B3ColPlacement),
) -> Result<super::b3_gemm_ver::B3GemmLayout, Refused> {
    use super::b3_gemm_ver::{B3GemmLayout, nano_br14_wgrad_mask_slots};
    use super::f8_contract::ORACLE_BR14;
    let rows = nano_br14_wgrad_rows()?;
    let masks = nano_br14_wgrad_mask_slots()?;
    let spec = &rows[row].spec;
    let layout = B3GemmLayout {
        mask_oracle: ORACLE_BR14,
        blocks: masks[row].blocks.clone(),
        out_offset: rows[row].offset,
        m0_a, tmul_a, m0_b, tmul_b: Some(tmul_b),
        weight_scale: E::one(),
    };
    layout.check(spec, &spec.plan()?)?;
    Ok(layout)
}

/// Fork for one source. O2 depends on this fork's read points and is
/// authenticated later as part of the layer opening.
pub fn nano_wgrad_chain(
    step_context: &[u8; 32],
    layer: Option<u32>,
    producer_roots: &[[u8; 32]],
) -> crate::fasr_next::fs::Blake3Chain {
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
    let mut chain = Blake3Chain::new(b"tv/b3/wgrad-source-v1", MODE_H1K3E, FIELD_GF3, step_context);
    chain.absorb(Tag::new(b"b3/wgrad/source-index"), &layer.unwrap_or(u32::MAX).to_le_bytes());
    for root in producer_roots {
        chain.absorb(Tag::new(b"b3/wgrad/producer-root"), root);
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::super::layer_bwd_oracle::{CastSite, LayerBwdMap, O2_SITE_CELLS};
    use super::super::m1_bwd_chain::head_b3::head_b3_layout;
    use super::super::m1_bwd_chain::layers_b3::{
        LAYERS_B3_THREE_LIMB, LayerTrees, layers_b3_layout, layers_b3_stacks,
        layers_b3_stacks_for_reads,
    };
    use super::*;
    use crate::fasr_next::b1_k17::TAG_TYPE_FP8;
    use crate::fasr_next::nonneg_div::leaf::Affine;

    #[test]
    fn nano_wgrad_consumer_schedules_include_each_shared_cast_read() {
        let operands = nano_wgrad_operands().unwrap();
        assert_eq!(operands.len(), 114);
        assert_eq!(
            operands[0].source,
            B3OperandSrc::HeadCast { arm: HeadArm::H3 }
        );
        assert_eq!(
            operands[1].source,
            B3OperandSrc::HeadCast { arm: HeadArm::H4 }
        );
        for (row, pair) in operands.chunks_exact(2).enumerate() {
            assert_eq!((pair[0].row, pair[0].side), (row, WgradOperandSide::A));
            assert_eq!((pair[1].row, pair[1].side), (row, WgradOperandSide::B));
        }
        for layer in 0..8 {
            let local: Vec<_> = operands.iter().filter(|operand| {
                matches!(operand.source, B3OperandSrc::LayerCast { layer: actual, .. } if actual == layer)
            }).collect();
            assert_eq!(local.len(), 14);
            for (site, expected) in [
                (CastSite::L24, &[0, 1][..]),
                (CastSite::L26, &[0, 1, 2][..]),
            ] {
                let occurrences: Vec<_> = local
                    .iter()
                    .filter(|operand| operand.source == B3OperandSrc::LayerCast { layer, site })
                    .map(|operand| operand.occurrence)
                    .collect();
                assert_eq!(occurrences, expected);
            }
            assert_eq!(
                local
                    .iter()
                    .filter(|operand| operand.occurrence != 0)
                    .count(),
                3
            );
        }
    }

    #[test]
    fn nano_wgrad_extra_layer_reads_have_canonical_disjoint_locations() {
        for layer in 0..8 {
            let map = LayerBwdMap::nano(layer, LAYERS_B3_THREE_LIMB, 8).unwrap();
            let rows = map.shapes.div.map_or(0, |d| 1 << d.row_bits);
            let lay = layers_b3_layout(layer, &vec![1; rows]).unwrap();
            let (requests, slots) = nano_layer_wgrad_slots(&lay).unwrap();
            assert_eq!(nano_layer_wgrad_layouts(&lay).unwrap().len(), 7);
            assert_eq!((requests.len(), slots.len()), (14, 29));
            assert_eq!(
                slots.iter().filter(|slot| slot.consumer.is_some()).count(),
                requests.len()
            );
            let extras = &slots[lay.casts.len()..];
            assert_eq!(
                extras
                    .iter()
                    .map(|s| lay.casts[s.cast_index].site)
                    .collect::<Vec<_>>(),
                [CastSite::L24, CastSite::L26, CastSite::L26,]
            );
            assert!(slots.windows(2).all(|pair| {
                pair[0].y1 + O2_SITE_CELLS <= pair[1].y1 && pair[0].home + 4 <= pair[1].home
            }));
            let mut tile_homes: Vec<_> = slots.iter().filter_map(|slot| slot.tile_home).collect();
            tile_homes.sort_unstable();
            assert!(tile_homes.windows(2).all(|pair| pair[0] + 4 == pair[1]));
            assert_eq!(tile_homes[0], slots.last().unwrap().home + 4);
            assert!(tile_homes.last().unwrap() + 4 <= lay.map.plan.mask_hi);
            for slot in &slots {
                if let Some(i) = slot.consumer {
                    requests[i].layer_placements(&lay, slot).unwrap();
                }
            }

            for (stacks, count) in [
                (layers_b3_stacks(&lay).unwrap(), 26),
                (layers_b3_stacks_for_reads(&lay, &slots).unwrap(), 29),
            ] {
                let mut code = Vec::new();
                let mut y = Vec::new();
                for stack in stacks {
                    match stack.trees {
                        LayerTrees::LogUp { .. } => {}
                        LayerTrees::Code(indices) => {
                            assert!(indices.iter().all(|&i| stack.depth == slots[i].point_width));
                            code.extend(indices);
                        }
                        LayerTrees::Y(indices) => y.extend(indices),
                    }
                }
                code.sort_unstable();
                assert_eq!(code, (0..count).collect::<Vec<_>>());
                assert_eq!(y, code);
            }
        }
    }

    #[test]
    fn nano_wgrad_head_placements_use_the_cast_columns_and_distinct_homes() {
        let head = head_b3_layout(8, vec![0; 256]).unwrap();
        nano_head_wgrad_layout(&head).unwrap();
        let operands = nano_wgrad_operands().unwrap();
        let lookups = head.lookups().unwrap();
        for (request, arm, home) in [
            (operands[0], HeadArm::H3, HEAD_WGRAD_HOME),
            (operands[1], HeadArm::H4, HEAD_WGRAD_HOME + 8),
        ] {
            let (m0, tmul) = request.head_placements(&head).unwrap();
            let spec = |col| head.map.spec(HeadSlot::Cast(arm, col)).unwrap();
            let expected_lookup = [
                Affine::atom(spec(CastCol::Code)),
                Affine::atom(spec(CastCol::M0)),
            ];
            assert!(
                lookups
                    .iter()
                    .any(|lookup| lookup.tag == TAG_TYPE_FP8 && lookup.parts == expected_lookup)
            );
            assert_eq!(
                m0,
                B3M0Placement::DirectCol {
                    oracle: ORACLE_HEAD_BWD,
                    offset: spec(CastCol::M0).offset,
                    home_oracle: ORACLE_HEAD_BWD,
                    home_cell: home,
                }
            );
            assert_eq!(
                tmul,
                B3ColPlacement {
                    oracle: ORACLE_HEAD_BWD,
                    offset: spec(CastCol::TileMul).offset,
                    home_oracle: ORACLE_HEAD_BWD,
                    home_cell: home + 4,
                }
            );
        }
        assert!(operands[2].head_placements(&head).is_err());
    }
}
