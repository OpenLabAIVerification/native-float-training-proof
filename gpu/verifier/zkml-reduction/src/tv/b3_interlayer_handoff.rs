//! Authenticate the seven inter-layer B.3 gradient handoffs through BR14.
//!
//! Layer (l+1)'s N15+N16 integer sum and block exponents must be the
//! inputs of layer (l)'s L1 cast. The extended composition also binds the
//! source block activity to the N5 residual input through that same handoff.
//! The two sides authenticate one fixed BR14
//! mirror using independent challenges and mask homes. The challenges are
//! drawn only after the BR14 and relevant layer commitments are fixed.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_floor_bridge::layer_floor_home;
use super::b3_gemm_ver::{BR14_PAD_START, home_value};
use super::b3_gradient_bridge::{HEAD_GRADIENT_BR14_LIMIT, SCATTER_CHANNEL_LOG, SCATTER_TOKEN_LOG};
use super::b3_h6_handoff::H6_TIES;
use super::b3_head_tail::HEAD_TAIL_TIES;
use super::deg5_zc::{AtomSpec, eq_table};
use super::f8_contract::{N_LAYERS, ORACLE_BR14, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{CastSite, Grid, LayerBwdLayout, NCol, NormSite};

const BLOCK_LOG: usize = 1;
const TOKEN_IN_BLOCK_LOG: usize = SCATTER_TOKEN_LOG - BLOCK_LOG;
const CHANNEL_TILE_LOG: usize = 1;
const GRID_LOG: usize = SCATTER_TOKEN_LOG + CHANNEL_TILE_LOG;
const WORD_LOG: usize = SCATTER_TOKEN_LOG + SCATTER_CHANNEL_LOG;
const WORDS: u64 = 1 << WORD_LOG;
const EXPONENTS: u64 = 1 << BLOCK_LOG;
pub const LINKS: u32 = N_LAYERS as u32 - 1;
pub const INTERLAYER_VALUES: usize = LINKS as usize * 4;
pub const INTERLAYER_BASE: u64 = 30 << 20;
const EXPONENT_BASE: u64 = INTERLAYER_BASE + LINKS as u64 * WORDS;
const HOME_BASE: u64 = (EXPONENT_BASE + LINKS as u64 * EXPONENTS).next_multiple_of(4);
pub const INTERLAYER_LIMIT: u64 = HOME_BASE + 4 * INTERLAYER_VALUES as u64;
// The existing gap before the inter-layer mirrors keeps every BR14 span at
// its original offset for archived proofs.
const ACTIVITY_BASE: u64 = INTERLAYER_BASE - LINKS as u64 * EXPONENTS;
const _: () =
    assert!(ACTIVITY_BASE.is_multiple_of(EXPONENTS) && HEAD_GRADIENT_BR14_LIMIT <= ACTIVITY_BASE);
const _: () = assert!(INTERLAYER_LIMIT <= BR14_PAD_START);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkSide {
    Producer,
    Consumer,
}

impl LinkSide {
    pub const ALL: [Self; 2] = [Self::Producer, Self::Consumer];

    pub const fn index(self) -> usize {
        match self {
            Self::Producer => 0,
            Self::Consumer => 1,
        }
    }

    fn layer(self, consumer: u32) -> u32 {
        consumer + u32::from(self == Self::Producer)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkPart {
    Integer,
    Exponent,
}

impl LinkPart {
    pub const ALL: [Self; 2] = [Self::Integer, Self::Exponent];

    pub const fn index(self) -> usize {
        match self {
            Self::Integer => 0,
            Self::Exponent => 1,
        }
    }
}

fn refused(site: V4Site, why: &str) -> Refused {
    Refused {
        site,
        why: format!("Nano inter-layer gradient handoff: {why}"),
    }
}

fn slot(consumer: u32) -> Result<u64, Refused> {
    if consumer >= LINKS {
        return Err(refused(V4Site::Shape, "invalid lower layer"));
    }
    Ok(u64::from(consumer))
}

pub const fn link_value_index(consumer: u32, side: LinkSide, part: LinkPart) -> usize {
    consumer as usize * 4 + 2 * side.index() + part.index()
}

pub fn link_column(consumer: u32, part: LinkPart) -> Result<AtomSpec, Refused> {
    let i = slot(consumer)?;
    let (offset, log_size) = match part {
        LinkPart::Integer => (INTERLAYER_BASE + i * WORDS, WORD_LOG),
        LinkPart::Exponent => (EXPONENT_BASE + i * EXPONENTS, BLOCK_LOG),
    };
    Ok(AtomSpec::column(ORACLE_BR14, offset, log_size))
}

pub fn link_activity_column(consumer: u32) -> Result<AtomSpec, Refused> {
    let i = slot(consumer)?;
    Ok(AtomSpec::column(
        ORACLE_BR14,
        ACTIVITY_BASE + i * EXPONENTS,
        BLOCK_LOG,
    ))
}

pub fn link_br14_home(consumer: u32, side: LinkSide, part: LinkPart) -> Result<u64, Refused> {
    slot(consumer)?;
    Ok(HOME_BASE + 4 * link_value_index(consumer, side, part) as u64)
}

pub fn link_layer_home(
    layout: &LayerBwdLayout,
    side: LinkSide,
    part: LinkPart,
) -> Result<u64, Refused> {
    let base = layer_floor_home(layout)? + 4 * (1 + H6_TIES + HEAD_TAIL_TIES) as u64;
    let at = base + 4 * (2 * side.index() + part.index()) as u64;
    if at + 4 > layout.map.plan.mask_hi {
        return Err(refused(
            V4Site::Shape,
            "mask home outside layer reservation",
        ));
    }
    Ok(at)
}

pub struct LinkOpening {
    consumer: u32,
    side: LinkSide,
    part: LinkPart,
    point: Vec<E>,
    grid_point: Vec<E>,
    lambda: E,
    activity: Option<E>,
    pub value: E,
}

pub fn link_opening(
    context: &[u8; 32],
    br14_root: &[u8; 32],
    layer_roots: &[[u8; 32]; 3],
    consumer: u32,
    side: LinkSide,
    part: LinkPart,
    value: E,
) -> Result<LinkOpening, Refused> {
    make_opening(
        context,
        br14_root,
        layer_roots,
        consumer,
        side,
        part,
        value,
        false,
    )
}

/// Version 8 uses the exponent opening to carry an independently weighted
/// block flag. The roots are fixed before either coefficient is drawn.
pub fn link_opening_with_activity(
    context: &[u8; 32],
    br14_root: &[u8; 32],
    layer_roots: &[[u8; 32]; 3],
    consumer: u32,
    side: LinkSide,
    part: LinkPart,
    value: E,
) -> Result<LinkOpening, Refused> {
    make_opening(
        context,
        br14_root,
        layer_roots,
        consumer,
        side,
        part,
        value,
        true,
    )
}

fn make_opening(
    context: &[u8; 32],
    br14_root: &[u8; 32],
    layer_roots: &[[u8; 32]; 3],
    consumer: u32,
    side: LinkSide,
    part: LinkPart,
    value: E,
    include_activity: bool,
) -> Result<LinkOpening, Refused> {
    slot(consumer)?;
    let col = link_column(consumer, part)?;
    let mut chain = Blake3Chain::new(b"tv/b3/inter-layer/v1", MODE_H1K3E, FIELD_GF3, context);
    let with_activity = include_activity && part == LinkPart::Exponent;
    if with_activity {
        chain.absorb(Tag::new(b"inter-layer/profile"), b"exponent-and-activity");
    }
    chain.absorb(Tag::new(b"inter-layer/consumer"), &consumer.to_le_bytes());
    chain.absorb(
        Tag::new(b"inter-layer/leg"),
        &[side.index() as u8, part.index() as u8],
    );
    chain.absorb(Tag::new(b"inter-layer/br14"), br14_root);
    for root in layer_roots {
        chain.absorb(Tag::new(b"inter-layer/layer-root"), root);
    }
    let point: Vec<E> = challenges(
        &mut chain,
        Tag::new(b"inter-layer/point"),
        col.log_size as usize,
    );
    let grid_point = if (side, part) == (LinkSide::Consumer, LinkPart::Exponent) {
        // L1 grid has low channel-tile bits, then the bits inside a token
        // block, then the same high block bit as the compact exponent.
        let mut full: Vec<E> = challenges(
            &mut chain,
            Tag::new(b"inter-layer/grid"),
            GRID_LOG - BLOCK_LOG,
        );
        full.extend_from_slice(&point);
        full
    } else {
        Vec::new()
    };
    let lambda = E::challenge(&mut chain, Tag::new(b"inter-layer/mask"));
    if lambda.is_zero() {
        return Err(refused(V4Site::Input, "zero masking challenge"));
    }
    let activity = if with_activity {
        let beta = E::challenge(&mut chain, Tag::new(b"inter-layer/activity"));
        if beta.is_zero() {
            return Err(refused(V4Site::Input, "zero activity coefficient"));
        }
        Some(beta)
    } else {
        None
    };
    Ok(LinkOpening {
        consumer,
        side,
        part,
        point,
        grid_point,
        lambda,
        activity,
        value,
    })
}

pub fn link_value(opening: &LinkOpening, br14_words: &[B], pad: &[B; 4]) -> Result<E, Refused> {
    link_value_with_activity(opening, br14_words, None, pad)
}

pub fn link_value_with_activity(
    opening: &LinkOpening,
    br14_words: &[B],
    activity: Option<&[B]>,
    pad: &[B; 4],
) -> Result<E, Refused> {
    let eq = eq_table(&opening.point);
    if br14_words.len() != eq.len()
        || opening.activity.is_some() != activity.is_some()
        || activity.is_some_and(|words| words.len() != eq.len())
    {
        return Err(refused(V4Site::Shape, "mirror column has the wrong length"));
    }
    let eval = |words: &[B]| -> E {
        words
            .iter()
            .zip(&eq)
            .map(|(&word, &weight)| lift(word) * weight)
            .sum()
    };
    let mut data = eval(br14_words);
    if let Some((coef, activity)) = opening.activity.zip(activity) {
        data += coef * eval(activity);
    }
    Ok(data + opening.lambda * home_value(pad))
}

fn layer_columns(
    layout: &LayerBwdLayout,
    opening: &LinkOpening,
) -> Result<(Vec<AtomSpec>, i64), Refused> {
    if layout.map.layer != opening.side.layer(opening.consumer) {
        return Err(refused(
            V4Site::Shape,
            "layer does not belong to this handoff",
        ));
    }
    let wrong = |msg| refused(V4Site::Shape, msg);
    let (data, size, shift) = if opening.side == LinkSide::Producer {
        let group = layout
            .norms
            .iter()
            .find(|g| g.site == NormSite::N15N16)
            .filter(|g| {
                g.shape.nb as usize == BLOCK_LOG
                    && g.shape.rib as usize == TOKEN_IN_BLOCK_LOG
                    && g.shape.nj as usize == SCATTER_CHANNEL_LOG
            })
            .ok_or_else(|| wrong("missing canonical N15+N16 group"))?;
        match opening.part {
            LinkPart::Integer => {
                if group.legs.len() != 2 {
                    return Err(wrong("N15+N16 must have both integer legs"));
                }
                let q = group
                    .legs
                    .iter()
                    .map(|leg| {
                        leg.cols
                            .iter()
                            .find_map(|&(col, atom)| (col == NCol::Q).then_some(atom))
                            .ok_or_else(|| wrong("missing committed N15 or N16 integer column"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (q, WORD_LOG, 0)
            }
            LinkPart::Exponent => {
                let exp = group
                    .need(NCol::EBlk)
                    .map_err(|_| wrong("missing N15+N16 block exponent"))?;
                (vec![exp], BLOCK_LOG, 0)
            }
        }
    } else {
        let cast = layout
            .casts
            .iter()
            .find(|c| c.site == CastSite::L1)
            .filter(|c| {
                c.shape.rbits as usize == SCATTER_TOKEN_LOG
                    && (c.shape.n_c + c.shape.bk) as usize == SCATTER_CHANNEL_LOG
                    && c.shape.bk as usize == CHANNEL_TILE_LOG
            })
            .ok_or_else(|| wrong("missing canonical L1 cast"))?;
        match opening.part {
            LinkPart::Integer => (vec![cast.w], WORD_LOG, 0),
            LinkPart::Exponent => {
                let Grid::Atom(grid, shift) = cast.grid else {
                    return Err(wrong("missing L1 committed exponent grid"));
                };
                (vec![grid], GRID_LOG, shift)
            }
        }
    };
    let width = 1u64 << size;
    if data.iter().any(|column| {
        column.oracle != ORACLE_LAYER_MAIN
            || column.log_size as usize != size
            || column.offset % width != 0
            || column
                .offset
                .checked_add(width)
                .is_none_or(|end| end > layout.map.plan.data_cap)
    }) {
        return Err(wrong("invalid layer data column for the handoff"));
    }
    Ok((data, shift))
}

/// Open the local layer and the common BR14 mirror, in that order. Both
/// statements use the same challenge against their committed mask cells.
pub fn link_claims(
    layout: &LayerBwdLayout,
    opening: &LinkOpening,
) -> Result<(LinClaim<E>, LinClaim<E>), Refused> {
    let (columns, shift) = layer_columns(layout, opening)?;
    let (consumer, side, part) = (opening.consumer, opening.side, opening.part);
    let mirror = link_column(consumer, part)?;
    let term = |col: AtomSpec, point: &[E]| LinTerm {
        oracle: col.oracle,
        offset: col.offset,
        log_size: col.log_size,
        point: point.to_vec(),
        coef: E::one(),
    };
    let local_point = if opening.grid_point.is_empty() {
        &opening.point
    } else {
        &opening.grid_point
    };
    let mut local_terms: Vec<_> = columns
        .into_iter()
        .map(|col| term(col, local_point))
        .collect();
    let mut mirror_terms = vec![term(mirror, &opening.point)];
    if let Some(coef) = opening.activity {
        let (site, missing) = if side == LinkSide::Producer {
            (NormSite::N15N16, "missing N15+N16 activity")
        } else {
            (NormSite::N4N5, "missing N5 residual activity")
        };
        let group = layout
            .norms
            .iter()
            .find(|g| g.site == site)
            .ok_or_else(|| refused(V4Site::Shape, missing))?;
        let local = if side == LinkSide::Producer {
            group.need(NCol::BlkNz).ok()
        } else {
            group.legs.get(1).map(|leg| leg.rnz)
        }
        .filter(|a| a.oracle == ORACLE_LAYER_MAIN && a.log_size as usize == BLOCK_LOG)
        .ok_or_else(|| refused(V4Site::Shape, missing))?;
        let activity_term = |col| LinTerm {
            coef,
            ..term(col, &opening.point)
        };
        local_terms.push(activity_term(local));
        mirror_terms.push(activity_term(link_activity_column(consumer)?));
    }
    local_terms.push(home_term(
        ORACLE_LAYER_MAIN,
        link_layer_home(layout, side, part)?,
        opening.lambda,
    )?);
    let local = LinClaim {
        terms: local_terms,
        value: opening.value - lift(embed_i128(i128::from(shift))),
    }
    .canonical();
    mirror_terms.push(home_term(
        mirror.oracle,
        link_br14_home(consumer, side, part)?,
        opening.lambda,
    )?);
    let mirror = LinClaim {
        terms: mirror_terms,
        value: opening.value,
    }
    .canonical();
    Ok((local, mirror))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::check_rows;
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout;

    #[test]
    fn nano_interlayer_handoffs_authenticate_layer_and_mirror_layouts() {
        let layers: Vec<_> = (0..N_LAYERS as u32)
            .map(|l| layers_b3_layout(l, &[1; 4 * 256]).unwrap())
            .collect();
        let integers: Vec<B> = (0..WORDS)
            .map(|i| embed_i128(i128::from((i * 73 % 25_007) as i64 - 12_500)))
            .collect();
        let exponents = [-17_i64, 0].map(|exp| embed_i128(i128::from(exp)));
        let activity = [B::one(), B::zero()];
        for extended in [false, true] {
            for consumer in 0..LINKS {
                for side in LinkSide::ALL {
                    let l = side.layer(consumer);
                    let layout = &layers[l as usize];
                    for part in LinkPart::ALL {
                        let mut opening = make_opening(
                            &[3; 32],
                            &[11; 32],
                            &[[17 + l as u8; 32]; 3],
                            consumer,
                            side,
                            part,
                            E::zero(),
                            extended,
                        )
                        .unwrap();
                        let pad = [41, 47, 59, 61].map(|value| B::from(value + u64::from(l)));
                        let words: &[B] = match part {
                            LinkPart::Integer => &integers,
                            LinkPart::Exponent => &exponents,
                        };
                        let flags =
                            (extended && part == LinkPart::Exponent).then_some(&activity[..]);
                        opening.value =
                            link_value_with_activity(&opening, words, flags, &pad).unwrap();
                        let (a, b) = link_claims(layout, &opening).unwrap();
                        let data = match (side, part) {
                            (LinkSide::Consumer, LinkPart::Exponent) => exponents
                                .iter()
                                .flat_map(|&exp| {
                                    std::iter::repeat_n(
                                        exp,
                                        (1 << TOKEN_IN_BLOCK_LOG) * (1 << CHANNEL_TILE_LOG),
                                    )
                                })
                                .collect(),
                            _ => words.to_vec(),
                        };
                        let (sources, shift) = layer_columns(layout, &opening).unwrap();
                        assert_eq!(shift, 0);
                        let mirror = link_column(consumer, part).unwrap();
                        let mut cells = CellRegions(vec![
                            (
                                ORACLE_LAYER_MAIN,
                                link_layer_home(layout, side, part).unwrap(),
                                pad.to_vec(),
                            ),
                            (mirror.oracle, mirror.offset, words.to_vec()),
                            (
                                mirror.oracle,
                                link_br14_home(consumer, side, part).unwrap(),
                                pad.to_vec(),
                            ),
                        ]);
                        match sources.as_slice() {
                            [source] => cells.0.push((source.oracle, source.offset, data)),
                            [a, b] => {
                                let split: Vec<_> =
                                    (0..WORDS).map(|i| B::from(i * i % 2039)).collect();
                                let other = data.iter().zip(&split).map(|(&q, &p)| q - p).collect();
                                cells.0.push((a.oracle, a.offset, split));
                                cells.0.push((b.oracle, b.offset, other));
                            }
                            _ => panic!("unexpected source inventory"),
                        }
                        if let Some(flags) = flags {
                            let activity = link_activity_column(consumer).unwrap();
                            let source = match side {
                                LinkSide::Producer => layout
                                    .norms
                                    .iter()
                                    .find(|g| g.site == NormSite::N15N16)
                                    .unwrap()
                                    .need(NCol::BlkNz)
                                    .unwrap(),
                                LinkSide::Consumer => {
                                    layout
                                        .norms
                                        .iter()
                                        .find(|g| g.site == NormSite::N4N5)
                                        .unwrap()
                                        .legs[1]
                                        .rnz
                                }
                            };
                            cells
                                .0
                                .push((activity.oracle, activity.offset, flags.to_vec()));
                            cells.0.push((source.oracle, source.offset, flags.to_vec()));
                        }
                        assert!(check_rows(&cells, &[a, b]).is_some());
                    }
                }
            }
        }
    }
}
