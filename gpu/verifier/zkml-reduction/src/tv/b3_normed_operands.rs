//! Match the quantized MLP and attention inputs used by the Nano backward casts.

use ark_ff::{One, Zero};
use zkml_verifier::fasr_next::cast_kind;

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::full::ColClaim;
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::bwd_layer::LAYER_DATA_CEIL_NANO;
use crate::skel::v4v::{Refused, V4Site};
use crate::wipe::SecretVec;

use super::b3_forward_operands;
use super::b3_gemm_ver::home_value;
use super::b3_vjp_fracs::E4M3_FRAC;
use super::deg5_zc::eq_table;
use super::f8_contract::{N_LAYERS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{
    CastSite, FixedShape, FixedSite, Grid, LayerBwdLayout, VJP_FRAC_MAX, VJP_FRAC_MIN,
};

pub const PER_LAYER: usize = 2;
pub type Values = [[E; PER_LAYER]; N_LAYERS];
pub const AXIS_LOG: usize = 8;
pub const WORD_LOG: usize = 2 * AXIS_LOG;
pub const CELLS: usize = 1 << WORD_LOG;
pub const B2_COPY_BASE: u64 = LAYER_DATA_CEIL_NANO - (PER_LAYER as u64 + 1) * CELLS as u64;
pub const B2_COPY_END: u64 = B2_COPY_BASE + PER_LAYER as u64 * CELLS as u64;

const _: () = assert!(B2_COPY_BASE % CELLS as u64 == 0);
const _: () = assert!(B2_COPY_END <= b3_forward_operands::B2_FORWARD_BASE);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Normed,
    N1,
}

pub const OPERANDS: [Operand; PER_LAYER] = [Operand::Normed, Operand::N1];

impl Operand {
    pub const fn index(self) -> usize {
        match self {
            Self::Normed => 0,
            Self::N1 => 1,
        }
    }

    pub const fn cast_site(self) -> CastSite {
        match self {
            Self::Normed => CastSite::L24,
            Self::N1 => CastSite::L26,
        }
    }

    pub const fn pad_index(self) -> usize {
        b3_forward_operands::PER_LAYER + self.index()
    }
}

pub fn operand_for_cast(kind: u8, instance: u16) -> Option<Operand> {
    match (kind, instance) {
        (cast_kind::NORMED, 0) => Some(Operand::Normed),
        (cast_kind::N1_WIDE, 0) => Some(Operand::N1),
        _ => None,
    }
}

pub const fn b2_slot(operand: Operand) -> (u64, u32) {
    (
        B2_COPY_BASE + operand.index() as u64 * CELLS as u64,
        WORD_LOG as u32,
    )
}

pub fn b2_home(operand: Operand) -> u64 {
    b3_forward_operands::b2_home(operand.pad_index())
}

pub fn b3_home(layout: &LayerBwdLayout, operand: Operand) -> Result<u64, Refused> {
    b3_forward_operands::b3_home(layout, operand.pad_index())
}

pub fn refuse(why: &str) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano B3 normalized operand: {why}"),
    }
}

/// The public evaluation already established by the P4 cast. Its opening in
/// B.2 binds the mirror to the actual FP8 output used by the projections.
pub fn forward_opening(operand: Operand, point: &[E], value: E) -> Result<ColClaim, Refused> {
    if point.len() != WORD_LOG {
        return Err(refuse("incorrect P4 cast output point"));
    }
    let (offset, log_size) = b2_slot(operand);
    Ok((offset, log_size, point.to_vec(), value))
}

/// The two P4 cast output evaluations for the current layer.
#[derive(Default)]
pub struct P4Openings {
    claims: [Option<(u32, ColClaim)>; PER_LAYER],
}

impl P4Openings {
    pub fn record(
        &mut self,
        layer: u32,
        operand: Operand,
        point: &[E],
        value: E,
    ) -> Result<(), Refused> {
        let slot = &mut self.claims[operand.index()];
        if slot.is_some() {
            return Err(refuse("duplicate P4 cast evaluation"));
        }
        *slot = Some((layer, forward_opening(operand, point, value)?));
        Ok(())
    }

    pub fn take_layer(&mut self, layer: u32, required: bool) -> Result<Vec<ColClaim>, Refused> {
        let claims = std::mem::take(&mut self.claims);
        if !required && claims.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        if !required {
            return Err(refuse("unexpected P4 cast evaluations"));
        }
        claims
            .into_iter()
            .map(|claim| {
                claim
                    .filter(|(l, _)| *l == layer)
                    .map(|(_, claim)| claim)
                    .ok_or_else(|| refuse("missing P4 cast evaluation for current layer"))
            })
            .collect()
    }
}

/// Represent the signed [feature, token] B.3 word matrix as the unscaled FP8
/// output values in [token, feature] order. The per-tensor shift belongs to
/// the separate B.3 grid column.
pub fn mirror(words: &[i64]) -> Result<SecretVec<B>, Refused> {
    if words.len() != CELLS {
        return Err(refuse("incorrect backward word count"));
    }
    let width = 1 << AXIS_LOG;
    let factor = crate::wide::pow2::<B>(-(E4M3_FRAC as i32));
    let mut values = SecretVec::with_capacity(CELLS);
    for token in 0..width {
        for feature in 0..width {
            values.push(embed_i128(i128::from(words[feature * width + token])) * factor);
        }
    }
    Ok(values)
}

pub fn masked_value(words: &[B], pad: &[B; 4], point: &[E], mask: E) -> Result<E, Refused> {
    if words.len() != CELLS || point.len() != WORD_LOG {
        return Err(refuse("incorrect mirror or opening point"));
    }
    Ok(words
        .iter()
        .zip(eq_table(point))
        .map(|(&word, weight)| lift(word) * weight)
        .sum::<E>()
        + mask * home_value(pad))
}

pub struct Context<'a> {
    /// The step digest fixes the B.2 O1 roots.
    pub step: &'a [u8; 32],
    pub br14: &'a [u8; 32],
    /// B.3 layer roots fixed before the common point.
    pub roots: &'a [[u8; 32]; 3],
}

pub struct Join {
    pub forward: LinClaim<E>,
    pub backward: LinClaim<E>,
    pub value: E,
}

/// Build both joins from the fractions used by the layer's proved VJP arms.
pub fn layer_joins(
    ctx: &Context<'_>,
    layout: &LayerBwdLayout,
    mut value: impl FnMut(Operand, &[E], E) -> Result<E, Refused>,
) -> Result<[Join; PER_LAYER], Refused> {
    let mut make = |operand, site| {
        let frac = layout
            .fixed
            .iter()
            .find_map(|fixed| match fixed.shape {
                FixedShape::Vjp { op_frac, .. } if fixed.site == site => Some(op_frac),
                _ => None,
            })
            .ok_or_else(|| refuse("missing VJP fraction in layer layout"))?;
        join(ctx, layout, operand, frac, |point, mask| {
            value(operand, point, mask)
        })
    };
    Ok([
        make(Operand::Normed, FixedSite::Vjp4)?,
        make(Operand::N1, FixedSite::Vjp15)?,
    ])
}

pub fn join(
    ctx: &Context<'_>,
    layout: &LayerBwdLayout,
    operand: Operand,
    frac: u32,
    value: impl FnOnce(&[E], E) -> Result<E, Refused>,
) -> Result<Join, Refused> {
    if !(VJP_FRAC_MIN..=VJP_FRAC_MAX).contains(&frac)
        || (operand == Operand::N1 && i64::from(frac) != E4M3_FRAC)
    {
        return Err(refuse("incorrect operand fraction"));
    }
    let cast = layout
        .casts
        .iter()
        .find(|cast| cast.site == operand.cast_site())
        .ok_or_else(|| refuse("missing backward cast"))?;
    let Grid::Atom(grid, bias) = cast.grid else {
        return Err(refuse("missing committed backward grid"));
    };
    if cast.w.oracle != ORACLE_LAYER_MAIN
        || grid.oracle != ORACLE_LAYER_MAIN
        || cast.w.log_size as usize != WORD_LOG
        || cast.shape.rbits as usize != AXIS_LOG
        || grid.log_size as usize != cast.shape.kb()
    {
        return Err(refuse("incorrect backward cast geometry"));
    }

    let mut fs = Blake3Chain::new(b"tv/b3/normed-operand/v1", MODE_H1K3E, FIELD_GF3, ctx.step);
    fs.absorb(Tag::new(b"b3-normed/br14"), ctx.br14);
    for root in ctx.roots {
        fs.absorb(Tag::new(b"b3-normed/root"), root);
    }
    fs.absorb(
        Tag::new(b"b3-normed/layer"),
        &layout.map.layer.to_le_bytes(),
    );
    fs.absorb(Tag::new(b"b3-normed/operand"), &[operand.index() as u8]);
    fs.absorb(Tag::new(b"b3-normed/frac"), &frac.to_le_bytes());
    let point: Vec<E> = challenges(&mut fs, Tag::new(b"b3-normed/point"), WORD_LOG);
    let mask = E::challenge(&mut fs, Tag::new(b"b3-normed/mask"));
    let grid_weight = E::challenge(&mut fs, Tag::new(b"b3-normed/grid-weight"));
    if mask.is_zero() || grid_weight.is_zero() {
        return Err(refuse("degenerate opening challenges"));
    }
    let value = value(&point, mask)?;
    let (features, tokens) = point.split_at(AXIS_LOG);
    let transposed = tokens.iter().chain(features).copied().collect();
    let (offset, log_size) = b2_slot(operand);
    let forward = LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset,
                log_size,
                point,
                coef: E::one(),
            },
            home_term(ORACLE_LAYER_MAIN, b2_home(operand), mask)?,
        ],
        value,
    };
    let backward = LinClaim {
        terms: vec![
            LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: cast.w.offset,
                log_size,
                point: transposed,
                coef: lift(crate::wide::pow2::<B>(-(E4M3_FRAC as i32))),
            },
            home_term(ORACLE_LAYER_MAIN, b3_home(layout, operand)?, mask)?,
            LinTerm {
                oracle: grid.oracle,
                offset: grid.offset,
                log_size: grid.log_size,
                point: challenges(
                    &mut fs,
                    Tag::new(b"b3-normed/grid-point"),
                    grid.log_size as usize,
                ),
                coef: grid_weight,
            },
        ],
        value: value + grid_weight * lift(embed_i128(-i128::from(frac) - i128::from(bias))),
    };
    Ok(Join {
        forward: forward.canonical(),
        backward: backward.canonical(),
        value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn normalized_p4_requires_both_cast_outputs_once_in_fixed_order() {
        let mut openings = P4Openings::default();
        let point = vec![E::one(); WORD_LOG];
        let n1 = E::from(5u64);
        let normed = E::from(9u64);

        assert!(openings.take_layer(0, false).unwrap().is_empty());
        assert!(openings.take_layer(0, true).is_err());
        openings.record(1, Operand::N1, &point, n1).unwrap();
        assert!(openings.record(1, Operand::N1, &point, n1).is_err());
        assert!(openings.take_layer(1, true).is_err());

        openings.record(1, Operand::N1, &point, n1).unwrap();
        openings.record(1, Operand::Normed, &point, normed).unwrap();
        let claims = openings.take_layer(1, true).unwrap();
        assert_eq!(
            claims,
            vec![
                forward_opening(Operand::Normed, &point, normed).unwrap(),
                forward_opening(Operand::N1, &point, n1).unwrap(),
            ]
        );
    }

    #[test]
    fn normed_and_n1_bind_the_p4_opening_to_transposed_b3_words_and_grid() {
        let layout = layers_b3_layout_ops(6, &[1; 1024], [13, 9]).unwrap();
        let ctx = Context {
            step: &[6; 32],
            br14: &[7; 32],
            roots: &[[8; 32]; 3],
        };
        let width = 1 << AXIS_LOG;
        let pad = [
            B::from(31u64),
            B::from(11u64),
            B::from(3u64),
            B::from(19u64),
        ];
        for (operand, frac) in OPERANDS.into_iter().zip([13, 9]) {
            let word = |t: usize, f: usize| ((t * 41 + f * 7 + operand.index()) % 31) as i64 - 15;
            let b3_words = (0..width)
                .flat_map(|f| (0..width).map(move |t| word(t, f)))
                .collect::<Vec<_>>();
            let forward = mirror(&b3_words).unwrap();
            let scale = crate::wide::pow2::<B>(-(E4M3_FRAC as i32));
            for token in 0..width {
                for feature in 0..width {
                    assert_eq!(
                        forward[token * width + feature],
                        embed_i128(i128::from(word(token, feature))) * scale
                    );
                }
            }
            let mut fs = Blake3Chain::new(b"tv/test/normed-p4", MODE_H1K3E, FIELD_GF3, &[2; 32]);
            let point = challenges(&mut fs, Tag::new(b"test/normed-p4/point"), WORD_LOG);
            let p4_value = masked_value(&forward, &[B::zero(); 4], &point, E::zero()).unwrap();
            let (offset, log_size, late_point, late_value) =
                forward_opening(operand, &point, p4_value).unwrap();
            assert_eq!((offset, log_size), b2_slot(operand));
            assert_eq!(late_point, point);
            let late = LinClaim {
                terms: vec![LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset,
                    log_size,
                    point: late_point,
                    coef: E::one(),
                }],
                value: late_value,
            };

            let joined = join(&ctx, &layout, operand, frac, |point, mask| {
                masked_value(&forward, &pad, point, mask)
            })
            .unwrap();
            let cast = layout
                .casts
                .iter()
                .find(|cast| cast.site == operand.cast_site())
                .unwrap();
            let Grid::Atom(grid, bias) = cast.grid else {
                panic!("Nano uses grid atoms")
            };
            let grid_cells =
                vec![embed_i128(-i128::from(frac) - i128::from(bias)); 1 << grid.log_size];
            let fwd_cells = CellRegions(vec![
                (ORACLE_LAYER_MAIN, offset, forward.to_vec()),
                (ORACLE_LAYER_MAIN, b2_home(operand), pad.to_vec()),
            ]);
            assert!(check_rows(&fwd_cells, &[late]).is_some());
            let bwd_cells = CellRegions(vec![
                (
                    ORACLE_LAYER_MAIN,
                    cast.w.offset,
                    b3_words
                        .iter()
                        .map(|&w| embed_i128(i128::from(w)))
                        .collect(),
                ),
                (ORACLE_LAYER_MAIN, grid.offset, grid_cells),
                (
                    ORACLE_LAYER_MAIN,
                    b3_home(&layout, operand).unwrap(),
                    pad.to_vec(),
                ),
            ]);
            for (claim, cells) in [(joined.forward, fwd_cells), (joined.backward, bwd_cells)] {
                assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
                assert!(check_rows(&cells, &[claim]).is_some());
            }
        }
    }
}
