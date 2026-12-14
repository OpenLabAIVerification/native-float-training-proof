//! Authenticated handoff from the Nano head's HN2 normalizer to layer 7 L1.

use ark_ff::{One, Zero};

use crate::fasr_next::block_rne_norm::NormCol;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
#[cfg(any(test, feature = "test-support"))]
use crate::fasr_next::field::B;
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_floor_bridge::layer_floor_home;
#[cfg(any(test, feature = "test-support"))]
use super::b3_gemm_ver::home_value;
use super::deg5_zc::AtomSpec;
#[cfg(any(test, feature = "test-support"))]
use super::deg5_zc::eq_table;
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::head_bwd_oracle::{
    HEAD_DATA_CEIL, HEAD_RS_BASE, HeadArm, HeadSlot, OHeadBwdLayout, ORACLE_HEAD_BWD,
};
use super::layer_bwd_oracle::{CastSite, Grid, LayerBwdLayout, NormSite};

pub const HEAD_TAIL_LAYER: u32 = 7;
pub const HEAD_TAIL_TIES: usize = 2;
const HEAD_HOME: u64 = HEAD_RS_BASE + 60;
const TOKEN_LOG: usize = 8;
const CHANNEL_LOG: usize = 8;
const TILE_LOG: usize = 7;
const BLOCK_LOG: usize = 7;
const WORD_LOG: usize = TOKEN_LOG + CHANNEL_LOG;
const GRID_LOG: usize = TOKEN_LOG + CHANNEL_LOG - TILE_LOG;
const BLOCK_POINT_OFFSET: usize = GRID_LOG - (TOKEN_LOG - BLOCK_LOG);
const _: () = assert!(HEAD_HOME + 4 * HEAD_TAIL_TIES as u64 <= HEAD_RS_BASE + 256);

pub struct HeadTailContext {
    pub step: [u8; 32],
    pub br14: [u8; 32],
    pub head_roots: [[u8; 32]; 2],
    pub layer_roots: [[u8; 32]; 3],
}

pub struct HeadTailClaims {
    pub head: [LinClaim<E>; HEAD_TAIL_TIES],
    pub layer: [LinClaim<E>; HEAD_TAIL_TIES],
}

fn refused(site: V4Site, why: &str) -> Refused {
    Refused {
        site,
        why: format!("Nano HN2 to layer 7: {why}"),
    }
}

pub fn head_tail_head_home(index: usize) -> u64 {
    HEAD_HOME + 4 * index as u64
}

pub fn head_tail_layer_home(layer: &LayerBwdLayout, index: usize) -> Result<u64, Refused> {
    let at = layer_floor_home(layer)? + 4 + 4 * index as u64;
    if index >= HEAD_TAIL_TIES
        || layer.map.layer != HEAD_TAIL_LAYER
        || at + 4 > layer.map.plan.mask_hi
    {
        return Err(refused(
            V4Site::Shape,
            "layer mask home lies outside the reserved range",
        ));
    }
    Ok(at)
}

fn point(
    context: &HeadTailContext,
    index: usize,
    width: usize,
    with_activity: bool,
) -> Result<(Vec<E>, E, Option<E>), Refused> {
    let mut c = Blake3Chain::new(b"tv/b3/hn2-l7/v1", MODE_H1K3E, FIELD_GF3, &context.step);
    if with_activity {
        c.absorb(Tag::new(b"hn2-l7/profile"), b"exponent-and-activity");
    }
    c.absorb(Tag::new(b"hn2-l7/part"), &[index as u8]);
    c.absorb(Tag::new(b"hn2-l7/br14"), &context.br14);
    for root in &context.head_roots {
        c.absorb(Tag::new(b"hn2-l7/head"), root);
    }
    for root in &context.layer_roots {
        c.absorb(Tag::new(b"hn2-l7/layer7"), root);
    }
    let point = challenges(&mut c, Tag::new(b"hn2-l7/point"), width);
    let lambda = E::challenge(&mut c, Tag::new(b"hn2-l7/mask"));
    if lambda.is_zero() {
        return Err(refused(V4Site::Input, "zero mask coefficient"));
    }
    let beta = if with_activity {
        let beta = E::challenge(&mut c, Tag::new(b"hn2-l7/activity"));
        if beta.is_zero() {
            return Err(refused(V4Site::Input, "zero activity coefficient"));
        }
        Some(beta)
    } else {
        None
    };
    Ok((point, lambda, beta))
}

fn ensure_column(a: AtomSpec, oracle: u32, width: usize, cap: u64) -> Result<AtomSpec, Refused> {
    let len = 1u64 << width;
    if a.oracle != oracle
        || a.log_size != width as u32
        || a.offset % len != 0
        || a.offset.checked_add(len).is_none_or(|end| end > cap)
    {
        return Err(refused(
            V4Site::Shape,
            "handoff column has the wrong extent",
        ));
    }
    Ok(a)
}

fn head_column(head: &OHeadBwdLayout, col: NormCol, width: usize) -> Result<AtomSpec, Refused> {
    head.map
        .spec(HeadSlot::Norm(HeadArm::Hn2, col))
        .ok_or_else(|| refused(V4Site::Shape, "missing HN2 normalizer column"))
        .and_then(|a| ensure_column(a, ORACLE_HEAD_BWD, width, HEAD_DATA_CEIL))
}

fn claim(
    a: AtomSpec,
    point: Vec<E>,
    home: u64,
    lambda: E,
    value: E,
) -> Result<LinClaim<E>, Refused> {
    Ok(LinClaim {
        terms: vec![
            LinTerm {
                oracle: a.oracle,
                offset: a.offset,
                log_size: a.log_size,
                point,
                coef: E::one(),
            },
            home_term(a.oracle, home, lambda)?,
        ],
        value,
    }
    .canonical())
}

/// Both openings authenticate a single blinded value for each equality.
/// HN2 and L1 store integer words in token-major order. For the exponent,
/// L1 repeats the block word for each token and each channel tile.
pub fn head_tail_claims(
    head: &OHeadBwdLayout,
    layer: &LayerBwdLayout,
    context: &HeadTailContext,
    values: &[E; HEAD_TAIL_TIES],
) -> Result<HeadTailClaims, Refused> {
    tail_claims(head, layer, context, values, false)
}

pub fn head_tail_claims_with_activity(
    head: &OHeadBwdLayout,
    layer: &LayerBwdLayout,
    context: &HeadTailContext,
    values: &[E; HEAD_TAIL_TIES],
) -> Result<HeadTailClaims, Refused> {
    tail_claims(head, layer, context, values, true)
}

fn tail_claims(
    head: &OHeadBwdLayout,
    layer: &LayerBwdLayout,
    context: &HeadTailContext,
    values: &[E; HEAD_TAIL_TIES],
    with_activity: bool,
) -> Result<HeadTailClaims, Refused> {
    let l1 = layer
        .casts
        .iter()
        .find(|cast| cast.site == CastSite::L1)
        .ok_or_else(|| refused(V4Site::Shape, "missing layer 7 L1 cast"))?;
    let Grid::Atom(grid, grid_offset) = l1.grid else {
        return Err(refused(V4Site::Shape, "L1 has no committed grid"));
    };
    if l1.shape.rbits as usize != TOKEN_LOG
        || (l1.shape.n_c + l1.shape.bk) as usize != CHANNEL_LOG
        || l1.shape.n_c as usize != TILE_LOG
    {
        return Err(refused(V4Site::Shape, "unexpected L1 tile or axis order"));
    }
    let l1_words = ensure_column(l1.w, ORACLE_LAYER_MAIN, WORD_LOG, layer.map.plan.data_cap)?;
    let l1_grid = ensure_column(grid, ORACLE_LAYER_MAIN, GRID_LOG, layer.map.plan.data_cap)?;
    let (q, lambda_q, _) = point(context, 0, WORD_LOG, false)?;
    let (g, lambda_g, beta) = point(context, 1, GRID_LOG, with_activity)?;
    let block_point = g[BLOCK_POINT_OFFSET..].to_vec();
    let mut head_claims = [
        claim(
            head_column(head, NormCol::Q, WORD_LOG)?,
            q.clone(),
            head_tail_head_home(0),
            lambda_q,
            values[0],
        )?,
        claim(
            head_column(head, NormCol::EBlk, TOKEN_LOG - BLOCK_LOG)?,
            block_point.clone(),
            head_tail_head_home(1),
            lambda_g,
            values[1],
        )?,
    ];
    let mut layer_claims = [
        claim(
            l1_words,
            q,
            head_tail_layer_home(layer, 0)?,
            lambda_q,
            values[0],
        )?,
        claim(
            l1_grid,
            g,
            head_tail_layer_home(layer, 1)?,
            lambda_g,
            values[1] - lift(embed_i128(i128::from(grid_offset))),
        )?,
    ];
    if let Some(coef) = beta {
        let producer = head_column(head, NormCol::BlkNz, TOKEN_LOG - BLOCK_LOG)?;
        let consumer = layer
            .norms
            .iter()
            .find(|g| g.site == NormSite::N4N5)
            .and_then(|g| g.legs.get(1))
            .map(|n5| n5.rnz)
            .ok_or_else(|| refused(V4Site::Shape, "missing layer 7 residual block activity"))?;
        let consumer = ensure_column(
            consumer,
            ORACLE_LAYER_MAIN,
            TOKEN_LOG - BLOCK_LOG,
            layer.map.plan.data_cap,
        )?;
        for (claims, at) in [(&mut head_claims, producer), (&mut layer_claims, consumer)] {
            claims[1].terms.push(LinTerm {
                oracle: at.oracle,
                offset: at.offset,
                log_size: at.log_size,
                point: block_point.clone(),
                coef,
            });
            claims[1] = claims[1].canonical();
        }
    }
    Ok(HeadTailClaims {
        head: head_claims,
        layer: layer_claims,
    })
}

/// Evaluate the masked L1 trace in the semantic signed representation. The
/// layer claim accounts separately for the packed grid's constant offset.
#[cfg(any(test, feature = "test-support"))]
pub fn head_tail_values(
    context: &HeadTailContext,
    words: &[i64],
    grid: &[i32],
    homes: &[[B; 4]; HEAD_TAIL_TIES],
) -> Result<[E; HEAD_TAIL_TIES], Refused> {
    head_tail_values_with_activity(context, words, grid, None, homes)
}

#[cfg(any(test, feature = "test-support"))]
pub fn head_tail_values_with_activity(
    context: &HeadTailContext,
    words: &[i64],
    grid: &[i32],
    activity: Option<&[u8]>,
    homes: &[[B; 4]; HEAD_TAIL_TIES],
) -> Result<[E; HEAD_TAIL_TIES], Refused> {
    if words.len() != 1 << WORD_LOG
        || grid.len() != 1 << GRID_LOG
        || activity.is_some_and(|rows| {
            rows.len() != 1 << (TOKEN_LOG - BLOCK_LOG) || rows.iter().any(|&a| a > 1)
        })
    {
        return Err(refused(
            V4Site::Shape,
            "the L1 trace does not match the Nano extent",
        ));
    }
    let (q, q_mask, _) = point(context, 0, WORD_LOG, false)?;
    let (g, g_mask, beta) = point(context, 1, GRID_LOG, activity.is_some())?;
    let words = words
        .iter()
        .zip(eq_table(&q))
        .map(|(&w, weight)| lift(embed_i128(i128::from(w))) * weight)
        .sum::<E>();
    let mut grid = grid
        .iter()
        .zip(eq_table(&g))
        .map(|(&exp, weight)| lift(embed_i128(i128::from(exp))) * weight)
        .sum::<E>();
    if let Some((activity, beta)) = activity.zip(beta) {
        let flags: E = activity
            .iter()
            .zip(eq_table(&g[BLOCK_POINT_OFFSET..]))
            .map(|(&flag, w)| lift(B::from(u64::from(flag))) * w)
            .sum();
        grid += beta * flags;
    }
    Ok([
        words + q_mask * home_value(&homes[0]),
        grid + g_mask * home_value(&homes[1]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::verify::{SETTLED, schedule_head};
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::layer_bwd_oracle::LayerBwdMap;
    use crate::tv::m1_bwd_chain::{
        head_b3::{head_b3_c2p, head_b3_gf, head_b3_layout},
        layers_b3::{LAYERS_B3_THREE_LIMB, layers_b3_layout},
    };

    #[test]
    fn hn2_to_layer7_opens_signed_words_and_repeated_exponents() {
        let map = LayerBwdMap::nano(HEAD_TAIL_LAYER, LAYERS_B3_THREE_LIMB, 8).unwrap();
        let rows = 1 << map.shapes.div.unwrap().row_bits;
        let layer = layers_b3_layout(HEAD_TAIL_LAYER, &vec![1; rows]).unwrap();
        let head = head_b3_layout(24, vec![1; 1 << TOKEN_LOG]).unwrap();
        let context = HeadTailContext {
            step: [1; 32],
            br14: [2; 32],
            head_roots: [[3; 32], [4; 32]],
            layer_roots: [[5; 32], [6; 32], [7; 32]],
        };
        let words: Vec<i64> = (0..1usize << WORD_LOG)
            .map(|i| {
                if i < 1 << (WORD_LOG - 1) {
                    ((i * 103 + i / 256 * 97) % 7919) as i64 - 3960
                } else {
                    0
                }
            })
            .collect();
        let exps = [-11i32, 0];
        let grid: Vec<i32> = (0..1usize << GRID_LOG)
            .map(|i| exps[i / (1 << BLOCK_POINT_OFFSET)])
            .collect();
        let homes = [[9, 13, 16, 17], [19, 23, 27, 33]].map(|row| row.map(B::from));
        let flags = [1, 0];
        for extended in [false, true] {
            let values = head_tail_values_with_activity(
                &context,
                &words,
                &grid,
                extended.then_some(&flags[..]),
                &homes,
            )
            .unwrap();
            let claims = tail_claims(&head, &layer, &context, &values, extended).unwrap();
            let l1 = layer.casts.iter().find(|c| c.site == CastSite::L1).unwrap();
            let Grid::Atom(grid_slot, grid_offset) = l1.grid else {
                panic!("expected committed L1 grid")
            };
            let head_words = head_column(&head, NormCol::Q, WORD_LOG).unwrap();
            let head_exp = head_column(&head, NormCol::EBlk, 1).unwrap();
            let producer = head_column(&head, NormCol::BlkNz, 1).unwrap();
            let consumer = layer
                .norms
                .iter()
                .find(|g| g.site == NormSite::N4N5)
                .unwrap()
                .legs[1]
                .rnz;
            let activity = flags.map(|flag| B::from(u64::from(flag))).to_vec();
            let cells = |ws: &[i64]| {
                ws.iter()
                    .map(|&w| embed_i128(i128::from(w)))
                    .collect::<Vec<_>>()
            };
            assert!(
                check_rows(
                    &CellRegions(vec![
                        (ORACLE_HEAD_BWD, head_words.offset, cells(&words)),
                        (producer.oracle, producer.offset, activity.clone()),
                        (
                            ORACLE_HEAD_BWD,
                            head_exp.offset,
                            exps.map(|v| embed_i128(i128::from(v))).to_vec()
                        ),
                        (ORACLE_HEAD_BWD, head_tail_head_home(0), homes[0].to_vec()),
                        (ORACLE_HEAD_BWD, head_tail_head_home(1), homes[1].to_vec()),
                    ]),
                    &claims.head
                )
                .is_some()
            );
            assert!(
                check_rows(
                    &CellRegions(vec![
                        (ORACLE_LAYER_MAIN, l1.w.offset, cells(&words)),
                        (consumer.oracle, consumer.offset, activity),
                        (
                            ORACLE_LAYER_MAIN,
                            grid_slot.offset,
                            grid.iter()
                                .map(|&g| embed_i128(i128::from(g) - i128::from(grid_offset)))
                                .collect()
                        ),
                        (
                            ORACLE_LAYER_MAIN,
                            head_tail_layer_home(&layer, 0).unwrap(),
                            homes[0].to_vec()
                        ),
                        (
                            ORACLE_LAYER_MAIN,
                            head_tail_layer_home(&layer, 1).unwrap(),
                            homes[1].to_vec()
                        ),
                    ]),
                    &claims.layer
                )
                .is_some()
            );
            let (_, roots) = head_b3_c2p(&context.head_roots);
            let head = claims
                .head
                .iter()
                .map(head_b3_gf)
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            schedule_head(&SETTLED, &roots, &[Vec::new(), Vec::new()], &head).unwrap();
            let mut layer_claims = claims.layer;
            layer_claims.sort_by_cached_key(LinClaim::encode);
            assert!(check_forms_in(OpeningKind::Layer, &layer_claims).is_some());
        }
    }
}
