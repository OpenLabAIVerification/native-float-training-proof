//! Bind the L12 division numerators to the forward P4 exponential claims.
//!
//! B.3 opens each head at an independent point drawn after its layer roots
//! and BR14. The forward proof later opens the same BR14 mirror at the
//! point drawn by P4. The two point schedules need not coincide.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::DivShape;
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gemm_ver::{BR14_PAD_START, home_value};
use super::b3_interlayer_handoff::{INTERLAYER_LIMIT, LinkPart, LinkSide, link_layer_home};
use super::f8_contract::B3_PROBABILITY_FRAC as P_FRAC;
use super::deg5_zc::eq_table;
use super::f8_contract::{N_LAYERS, N_Q_HEADS, ORACLE_BR14, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{CastSite, Grid, LayerBwdLayout};

pub const SEQUENCE: usize = 256;
pub const HEADS_PER_LAYER: usize = N_Q_HEADS;
pub const NUMERATOR_HEADS: usize = N_LAYERS * HEADS_PER_LAYER;
const AXIS_BITS: usize = SEQUENCE.ilog2() as usize;
const HEAD_BITS: usize = 2 * AXIS_BITS;
const BLOCK_BITS: usize = 6;
pub const BLOCK_WIDTH: usize = 1 << BLOCK_BITS;
pub const BLOCK_CELLS: usize = BLOCK_WIDTH * BLOCK_WIDTH;
pub const BLOCKS_PER_AXIS: usize = SEQUENCE / BLOCK_WIDTH;
const BLOCKS_PER_HEAD: usize = BLOCKS_PER_AXIS * (BLOCKS_PER_AXIS + 1) / 2;
pub const MIRROR_CELLS: usize = BLOCKS_PER_HEAD * BLOCK_CELLS;
// The scale-selection stream reserves the first 16 cells after inter-layer
// handoffs. Keep the mirror aligned after that reservation.
pub const ATTENTION_BR14_BASE: u64 = (INTERLAYER_LIMIT + 16).next_multiple_of(BLOCK_CELLS as u64);
const ATTENTION_BR14_MASKS: u64 = ATTENTION_BR14_BASE + (NUMERATOR_HEADS * MIRROR_CELLS) as u64;
pub const ATTENTION_BR14_LIMIT: u64 = ATTENTION_BR14_MASKS + (4 * NUMERATOR_HEADS) as u64;
const _: () = assert!(ATTENTION_BR14_LIMIT <= BR14_PAD_START);

fn refused(site: V4Site, why: &str) -> Refused {
    Refused {
        site,
        why: format!("Nano attention numerators: {why}"),
    }
}

pub fn head_index(layer: u32, head: usize) -> Result<usize, Refused> {
    if layer as usize >= N_LAYERS || head >= HEADS_PER_LAYER {
        return Err(refused(V4Site::Shape, "layer or head outside Nano"));
    }
    Ok(layer as usize * HEADS_PER_LAYER + head)
}

pub fn mirror_offset(index: usize) -> u64 {
    ATTENTION_BR14_BASE + (index * MIRROR_CELLS) as u64
}

pub fn mask_offset(index: usize) -> u64 {
    ATTENTION_BR14_MASKS + 4 * index as u64
}

pub fn layer_mask_offset(layout: &LayerBwdLayout, head: usize) -> Result<u64, Refused> {
    head_index(layout.map.layer, head)?;
    let at =
        link_layer_home(layout, LinkSide::Consumer, LinkPart::Exponent)? + 4 * (1 + head as u64);
    if at + 4 > layout.map.plan.mask_hi {
        return Err(refused(
            V4Site::Shape,
            "mask cell outside layer reservation",
        ));
    }
    Ok(at)
}

pub fn causal_blocks() -> impl Iterator<Item = (usize, usize)> {
    (0..BLOCKS_PER_AXIS).flat_map(|row| (0..=row).map(move |col| (row, col)))
}

/// Forward P4 uses little-endian coordinates `[key || query]`, as does
/// a fixed head slice of L12. Wholly masked blocks expand to zero. The
/// diagonal squares deliberately include their individually masked cells.
fn split(point: &[E]) -> Result<(Vec<E>, Vec<E>, Vec<E>), Refused> {
    if point.len() != HEAD_BITS {
        return Err(refused(V4Site::Shape, "expected [key || query] point"));
    }
    let (key, query) = point.split_at(AXIS_BITS);
    let inner = key[..BLOCK_BITS]
        .iter()
        .chain(&query[..BLOCK_BITS])
        .copied()
        .collect();
    Ok((
        inner,
        eq_table(&key[BLOCK_BITS..]),
        eq_table(&query[BLOCK_BITS..]),
    ))
}

fn mirror_terms(index: usize, point: &[E]) -> Result<Vec<LinTerm<E>>, Refused> {
    let (inner, key, query) = split(point)?;
    Ok(causal_blocks()
        .enumerate()
        .filter_map(|(block, (row, col))| {
            let coef = query[row] * key[col];
            (!coef.is_zero()).then(|| LinTerm {
                oracle: ORACLE_BR14,
                offset: mirror_offset(index) + (block * BLOCK_CELLS) as u64,
                log_size: (2 * BLOCK_BITS) as u32,
                point: inner.clone(),
                coef,
            })
        })
        .collect())
}

/// This value is already disclosed by the forward proof itself. O_end
/// reuses it to authenticate the BR14 mirror without revealing a second
/// evaluation or using an additional mask home.
pub fn forward_claim(
    layer: u32,
    head: usize,
    point: &[E],
    value: E,
) -> Result<LinClaim<E>, Refused> {
    let terms = mirror_terms(head_index(layer, head)?, point)?;
    if terms.len() < 2 {
        return Err(refused(V4Site::Input, "degenerate forward opening point"));
    }
    Ok(LinClaim { terms, value }.canonical())
}

pub struct SourceOpening {
    pub layer: u32,
    pub head: usize,
    point: Vec<E>,
    lambda: E,
    pub value: E,
}

pub fn source_opening(
    step: &[u8; 32],
    br14: &[u8; 32],
    layer_roots: &[[u8; 32]; 3],
    layer: u32,
    head: usize,
    value: E,
) -> Result<SourceOpening, Refused> {
    head_index(layer, head)?;
    let mut fs = Blake3Chain::new(b"tv/b3/attention-numerator/v1", MODE_H1K3E, FIELD_GF3, step);
    fs.absorb(Tag::new(b"attention-numerator/layer"), &layer.to_le_bytes());
    fs.absorb(
        Tag::new(b"attention-numerator/head"),
        &(head as u32).to_le_bytes(),
    );
    fs.absorb(Tag::new(b"attention-numerator/br14"), br14);
    for root in layer_roots {
        fs.absorb(Tag::new(b"attention-numerator/layer-root"), root);
    }
    let point = challenges(&mut fs, Tag::new(b"attention-numerator/point"), HEAD_BITS);
    let lambda = E::challenge(&mut fs, Tag::new(b"attention-numerator/mask"));
    if lambda.is_zero() {
        return Err(refused(V4Site::Input, "zero masking challenge"));
    }
    Ok(SourceOpening {
        layer,
        head,
        point,
        lambda,
        value,
    })
}

impl SourceOpening {
    /// Evaluate the already packed mirror and its committed mask.
    pub fn evaluate(&self, mirror: &[B], pad: &[B; 4]) -> Result<E, Refused> {
        if mirror.len() != MIRROR_CELLS {
            return Err(refused(V4Site::Shape, "wrong mirror size"));
        }
        let (inner, key, query) = split(&self.point)?;
        let coeffs = eq_table(&inner);
        let eval: E = causal_blocks()
            .zip(mirror.chunks_exact(BLOCK_CELLS))
            .map(|((row, col), square)| {
                let sum: E = square
                    .iter()
                    .zip(&coeffs)
                    .map(|(&word, &w)| lift(word) * w)
                    .sum();
                query[row] * key[col] * sum
            })
            .sum();
        Ok(eval + self.lambda * home_value(pad))
    }

    /// Both openings authenticate the same masked evaluation. A prover's
    /// difference in the committed masks is also detected probabilistically
    /// because the independent multiplier follows both commitments.
    pub fn claims(&self, layout: &LayerBwdLayout) -> Result<(LinClaim<E>, LinClaim<E>), Refused> {
        if layout.map.layer != self.layer {
            return Err(refused(V4Site::Shape, "opening is for another layer"));
        }
        let div = layout
            .div
            .as_ref()
            .filter(|div| div.shape == DivShape::LAYER_P_H)
            .ok_or_else(|| refused(V4Site::Shape, "missing canonical L12 division"))?;
        if div.e.oracle != ORACLE_LAYER_MAIN
            || div.e.log_size as usize != HEAD_BITS + N_Q_HEADS.ilog2() as usize
        {
            return Err(refused(V4Site::Shape, "wrong L12 numerator column"));
        }
        let index = head_index(self.layer, self.head)?;
        let source = LinClaim {
            terms: vec![
                LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: div.e.offset + ((self.head as u64) << HEAD_BITS),
                    log_size: HEAD_BITS as u32,
                    point: self.point.clone(),
                    coef: E::one(),
                },
                home_term(
                    ORACLE_LAYER_MAIN,
                    layer_mask_offset(layout, self.head)?,
                    self.lambda,
                )?,
            ],
            value: self.value,
        }
        .canonical();
        let mut terms = mirror_terms(index, &self.point)?;
        if terms.is_empty() {
            return Err(refused(V4Site::Input, "degenerate backward opening point"));
        }
        terms.push(home_term(ORACLE_BR14, mask_offset(index), self.lambda)?);
        let mirror = LinClaim {
            terms,
            value: self.value,
        }
        .canonical();
        Ok((source, mirror))
    }
}

/// L12 emits Q24 probabilities with `[key || query || head]` bits; the
/// value-gradient cast L13 reads their transpose and a fixed Q24 grid.
/// Its equality opening draws after O1 through the layer chain. The
/// separately sampled grid weight keeps the two equalities independent.
pub fn probability_transpose_claim(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
) -> Result<LinClaim<E>, Refused> {
    let word_log = (HEAD_BITS + N_Q_HEADS.ilog2() as usize) as u32;
    let probability = layout
        .div
        .as_ref()
        .filter(|d| {
            d.shape == DivShape::LAYER_P_H
                && d.p.oracle == ORACLE_LAYER_MAIN
                && d.p.log_size == word_log
        })
        .map(|d| d.p)
        .ok_or_else(|| refused(V4Site::Shape, "missing L12 probability column"))?;
    let cast = layout
        .casts
        .iter()
        .find(|c| {
            c.site == CastSite::L13 && c.w.oracle == ORACLE_LAYER_MAIN && c.w.log_size == word_log
        })
        .ok_or_else(|| refused(V4Site::Shape, "missing L13 probability cast"))?;
    let Grid::Atom(grid, grid_offset) = cast.grid else {
        return Err(refused(V4Site::Shape, "missing L13 probability grid"));
    };
    if grid.oracle != ORACLE_LAYER_MAIN || grid.log_size as usize != cast.shape.kb() {
        return Err(refused(V4Site::Shape, "wrong L13 probability grid layout"));
    }
    let mut fs = Blake3Chain::new(
        b"tv/b3/attention-probability-transpose/v1",
        MODE_H1K3E,
        FIELD_GF3,
        layer_chain,
    );
    fs.absorb(
        Tag::new(b"probability-transpose/layer"),
        &layout.map.layer.to_le_bytes(),
    );
    let point: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"probability-transpose/point"),
        word_log as usize,
    );
    let transposed = point[AXIS_BITS..HEAD_BITS]
        .iter()
        .chain(&point[..AXIS_BITS])
        .chain(&point[HEAD_BITS..])
        .copied()
        .collect();
    let grid_point = challenges(
        &mut fs,
        Tag::new(b"probability-transpose/grid"),
        grid.log_size as usize,
    );
    let weight = E::challenge(&mut fs, Tag::new(b"probability-transpose/grid-weight"));
    if weight.is_zero() {
        return Err(refused(V4Site::Input, "zero L13 grid challenge"));
    }
    let terms = vec![
        LinTerm {
            oracle: probability.oracle,
            offset: probability.offset,
            log_size: word_log,
            point,
            coef: E::one(),
        },
        LinTerm {
            oracle: cast.w.oracle,
            offset: cast.w.offset,
            log_size: word_log,
            point: transposed,
            coef: -E::one(),
        },
        LinTerm {
            oracle: grid.oracle,
            offset: grid.offset,
            log_size: grid.log_size,
            point: grid_point,
            coef: weight,
        },
    ];
    let fixed = i128::from(P_FRAC) + i128::from(grid_offset);
    Ok(LinClaim {
        terms,
        value: -weight * lift(embed_i128(fixed)),
    }
    .canonical())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::{CellSource, OpeningKind, check_forms_in, check_rows};

    struct Cells<'a>([(u32, u64, &'a [B]); 4]);

    impl CellSource for Cells<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            self.0
                .iter()
                .filter(|span| span.0 == oracle)
                .find_map(|&(_, base, words)| {
                    let at = idx.checked_sub(base)? as usize;
                    words.get(at).copied()
                })
                .unwrap_or_else(B::zero)
        }
    }

    #[test]
    fn packed_causal_heads_evaluate_as_dense_key_query_order() {
        let coordinate = |row, col| B::from((28 * row + 67 * col + 1) as u64);
        let dense: Vec<_> = (0..SEQUENCE)
            .flat_map(|row| {
                (0..SEQUENCE).map(move |col| {
                    if col <= row {
                        coordinate(row, col)
                    } else {
                        B::zero()
                    }
                })
            })
            .collect();
        let mut mirror = Vec::with_capacity(MIRROR_CELLS);
        for (row, col) in causal_blocks() {
            for q in row * BLOCK_WIDTH..(row + 1) * BLOCK_WIDTH {
                let at = q * SEQUENCE + col * BLOCK_WIDTH;
                mirror.extend_from_slice(&dense[at..at + BLOCK_WIDTH]);
            }
        }
        let mut opening = source_opening(
            &[1; 32],
            &[2; 32],
            &[[3; 32], [4; 32], [5; 32]],
            0,
            0,
            E::zero(),
        )
        .unwrap();
        let zero_mask = [B::zero(); 4];
        let expected: E = dense
            .iter()
            .zip(eq_table(&opening.point))
            .map(|(&word, w)| lift(word) * w)
            .sum();
        assert_eq!(opening.evaluate(&mirror, &zero_mask).unwrap(), expected);
        let pad = [B::from(11u64), B::from(12u64), B::from(42u64), B::zero()];
        opening.value = opening.evaluate(&mirror, &pad).unwrap();
        assert_eq!(opening.value - opening.lambda * home_value(&pad), expected);
        let layout = crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout(
            0,
            &vec![1u64; HEADS_PER_LAYER * SEQUENCE],
        )
        .unwrap();
        let (layer, end) = opening.claims(&layout).unwrap();
        assert_eq!(layer.value, end.value);
        assert_eq!(end.terms.len(), BLOCKS_PER_HEAD + 1);
        let cells = Cells([
            (
                ORACLE_LAYER_MAIN,
                layout.div.as_ref().unwrap().e.offset,
                &dense,
            ),
            (
                ORACLE_LAYER_MAIN,
                layer_mask_offset(&layout, 0).unwrap(),
                &pad,
            ),
            (ORACLE_BR14, mirror_offset(0), &mirror),
            (ORACLE_BR14, mask_offset(0), &pad),
        ]);
        let mut fs = Blake3Chain::new(b"tv/nano/attn/test/late", MODE_H1K3E, FIELD_GF3, &[9; 32]);
        let late = challenges(&mut fs, Tag::new(b"test/forward/point"), HEAD_BITS);
        assert_ne!(opening.point, late);
        let late_expected: E = dense
            .iter()
            .zip(eq_table(&late))
            .map(|(&word, w)| lift(word) * w)
            .sum();
        let fwd = forward_claim(0, 0, &late, late_expected).unwrap();
        assert_eq!(fwd.terms.len(), BLOCKS_PER_HEAD);
        let layer_claims = [layer];
        let mut end_claims = [end, fwd];
        end_claims.sort_by_cached_key(LinClaim::encode);
        assert!(check_forms_in(OpeningKind::Layer, &layer_claims).is_some());
        assert!(check_forms_in(OpeningKind::End, &end_claims).is_some());
        assert!(check_rows(&cells, &layer_claims).is_some());
        assert!(check_rows(&cells, &end_claims).is_some());
    }

    #[test]
    fn every_nano_head_uses_its_own_l12_slice_and_br14_blocks() {
        let d = vec![1; HEADS_PER_LAYER * SEQUENCE];
        for layer in 0..N_LAYERS as u32 {
            let layout = crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout(layer, &d).unwrap();
            let column = layout.div.as_ref().unwrap().e;
            for head in 0..HEADS_PER_LAYER {
                let index = head_index(layer, head).unwrap();
                let opening = source_opening(
                    &[1; 32],
                    &[2; 32],
                    &[[3; 32]; 3],
                    layer,
                    head,
                    E::from(4u64),
                )
                .unwrap();
                let (l12, mirror) = opening.claims(&layout).unwrap();
                let (data, mask) = l12
                    .terms
                    .iter()
                    .partition::<Vec<_>, _>(|t| t.log_size == HEAD_BITS as u32);
                assert_eq!(data.len(), 1);
                assert_eq!(data[0].offset, column.offset + ((head as u64) << HEAD_BITS));
                assert_eq!(mask.len(), 1);
                assert_eq!(mask[0].offset, layer_mask_offset(&layout, head).unwrap());
                let base = mirror_offset(index);
                assert!(mirror.terms.iter().any(|t| t.offset == mask_offset(index)
                    && t.coef == mask[0].coef
                    && t.point == mask[0].point));
                let mut locations: Vec<_> = mirror
                    .terms
                    .iter()
                    .filter(|t| t.log_size != 2)
                    .map(|t| t.offset)
                    .collect();
                locations.sort_unstable();
                assert_eq!(
                    locations,
                    (0..BLOCKS_PER_HEAD)
                        .map(|b| base + (b * BLOCK_CELLS) as u64)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn l12_probabilities_open_the_transposed_q24_cast_operand() {
        let layout = crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout(
            3,
            &[1; HEADS_PER_LAYER * SEQUENCE],
        )
        .unwrap();
        let division = layout.div.as_ref().unwrap();
        let cast = layout
            .casts
            .iter()
            .find(|c| c.site == CastSite::L13)
            .unwrap();
        let Grid::Atom(grid, offset) = cast.grid else {
            panic!("missing L13 grid")
        };
        let width = SEQUENCE * SEQUENCE;
        let mut q24 = vec![B::zero(); HEADS_PER_LAYER * width];
        let mut transposed = q24.clone();
        for head in 0..HEADS_PER_LAYER {
            for query in 0..SEQUENCE {
                for key in 0..=query {
                    let v = B::from((1 + 101 * head + 313 * query + 503 * key) as u64);
                    q24[head * width + query * SEQUENCE + key] = v;
                    transposed[head * width + key * SEQUENCE + query] = v;
                }
            }
        }
        let grid_cells =
            vec![embed_i128(-i128::from(P_FRAC) - i128::from(offset)); 1 << grid.log_size];
        let cells = Cells([
            (ORACLE_LAYER_MAIN, division.p.offset, &q24),
            (ORACLE_LAYER_MAIN, cast.w.offset, &transposed),
            (ORACLE_LAYER_MAIN, grid.offset, &grid_cells),
            (ORACLE_BR14, 0, &[]),
        ]);
        let claim = probability_transpose_claim(&layout, &[15; 32]).unwrap();
        assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
        assert!(check_rows(&cells, &[claim]).is_some());
    }
}
