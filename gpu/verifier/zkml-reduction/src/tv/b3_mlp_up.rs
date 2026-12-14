//! Match the B.3 N1b multiplier to the authenticated P4 MLP Up activation.
//!
//! The existing BR14 opening bridges the two layer schedules. An early
//! opening binds the N1b column to its masked BR14 mirror. The existing
//! forward Up claim then binds the same mirror at the P4 challenge.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gemm_ver::{BR14_B3_BASE, BR14_WGRAD_MASK_BASE, home_value};
use super::b3_layer_row_scale::layer_row_scale_home;
use super::b3_vjp_fracs::E4M3_FRAC;
use super::deg5_zc::eq_table;
use super::f8_contract::{MR14_TIE_END, N_LAYERS, ORACLE_BR14, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{LayerBwdLayout, NormSite};

pub const UP_VALUES: usize = N_LAYERS;
const WORD_LOG: usize = 18;
const HALF_LOG: usize = WORD_LOG - 1;
pub const UP_LAYER_CELLS: usize = 1 << WORD_LOG;
const HALF_CELLS: u64 = 1 << HALF_LOG;
// Opt19 opens its final gradient chunk at the padded 2^19-cell width.
pub const UP_BR14_BASE: u64 = BR14_B3_BASE + MR14_TIE_END;
const MASK_BASE: u64 = UP_BR14_BASE + (UP_VALUES * UP_LAYER_CELLS) as u64;
pub const UP_BR14_LIMIT: u64 = MASK_BASE + (4 * UP_VALUES) as u64;
const _: () = assert!(UP_BR14_BASE % HALF_CELLS == 0);
const _: () = assert!(UP_BR14_LIMIT <= BR14_WGRAD_MASK_BASE);

fn refuse(why: &str) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano MLP up bridge: {why}"),
    }
}

fn layer_index(layer: u32) -> Result<usize, Refused> {
    let index = layer as usize;
    if index >= UP_VALUES {
        return Err(refuse("layer is outside Nano"));
    }
    Ok(index)
}

pub fn mirror_home(layer: u32) -> Result<u64, Refused> {
    Ok(MASK_BASE + 4 * layer_index(layer)? as u64)
}

pub fn layer_home(layout: &LayerBwdLayout) -> Result<u64, Refused> {
    let at = layer_row_scale_home(layout, 1)? + 4;
    if at + 4 > layout.map.plan.mask_hi {
        return Err(refuse("mask home outside the layer reservation"));
    }
    Ok(at)
}

fn mirror_terms(layer: u32, point: &[E]) -> Result<[LinTerm<E>; 2], Refused> {
    let index = layer_index(layer)?;
    let (last, inner) = point
        .split_last()
        .filter(|(_, inner)| inner.len() == HALF_LOG)
        .ok_or_else(|| refuse("wrong Up evaluation point"))?;
    if last.is_zero() || last.is_one() {
        return Err(refuse("degenerate Up opening point"));
    }
    let base = UP_BR14_BASE + (index * UP_LAYER_CELLS) as u64;
    let half = |offset, coef| LinTerm {
        oracle: ORACLE_BR14,
        offset,
        log_size: HALF_LOG as u32,
        point: inner.to_vec(),
        coef,
    };
    Ok([half(base, E::one() - last), half(base + HALF_CELLS, *last)])
}

/// P4's Up is the unshifted field activation. The backward extractor
/// represents it as an integer on 2^-(9 + frac(W_up)).
pub fn forward_claim(
    layer: u32,
    weight_frac: u32,
    point: &[E],
    value: E,
) -> Result<LinClaim<E>, Refused> {
    let shift = i32::try_from(weight_frac)
        .ok()
        .and_then(|w| w.checked_add(E4M3_FRAC as i32))
        .filter(|&f| f <= 60)
        .ok_or_else(|| refuse("Up mantissa fraction outside the capture domain"))?;
    let factor = lift(crate::wide::pow2::<B>(shift));
    Ok(LinClaim {
        terms: mirror_terms(layer, point)?.to_vec(),
        value: value * factor,
    }
    .canonical())
}

pub struct SourceOpening {
    layer: u32,
    point: Vec<E>,
    mask: E,
    pub value: E,
}

pub fn source_opening(
    step: &[u8; 32],
    br14: &[u8; 32],
    layer_roots: &[[u8; 32]; 3],
    layer: u32,
    value: E,
) -> Result<SourceOpening, Refused> {
    layer_index(layer)?;
    let mut fs = Blake3Chain::new(b"tv/b3/mlp-up/v1", MODE_H1K3E, FIELD_GF3, step);
    fs.absorb(Tag::new(b"mlp-up/layer"), &layer.to_le_bytes());
    fs.absorb(Tag::new(b"mlp-up/br14"), br14);
    for root in layer_roots {
        fs.absorb(Tag::new(b"mlp-up/layer-root"), root);
    }
    let point = challenges(&mut fs, Tag::new(b"mlp-up/point"), WORD_LOG);
    let mask = E::challenge(&mut fs, Tag::new(b"mlp-up/mask"));
    if mask.is_zero() {
        return Err(refuse("zero masking challenge"));
    }
    Ok(SourceOpening {
        layer,
        point,
        mask,
        value,
    })
}

impl SourceOpening {
    pub fn evaluate(&self, words: &[B], pad: &[B; 4]) -> Result<E, Refused> {
        if words.len() != UP_LAYER_CELLS {
            return Err(refuse("wrong Up mirror cell count"));
        }
        let value: E = words
            .iter()
            .zip(eq_table(&self.point))
            .map(|(&word, weight)| lift(word) * weight)
            .sum();
        Ok(value + self.mask * home_value(pad))
    }

    pub fn claims(&self, layout: &LayerBwdLayout) -> Result<(LinClaim<E>, LinClaim<E>), Refused> {
        if layout.map.layer != self.layer {
            return Err(refuse("opening is for another layer"));
        }
        let up = layout
            .norms
            .iter()
            .find(|norm| norm.site == NormSite::N1b)
            .and_then(|norm| norm.legs.first())
            .and_then(|leg| leg.up)
            .filter(|up| up.oracle == ORACLE_LAYER_MAIN && up.log_size as usize == WORD_LOG)
            .ok_or_else(|| refuse("missing N1b Up column"))?;
        let source = LinClaim {
            terms: vec![
                LinTerm {
                    oracle: up.oracle,
                    offset: up.offset,
                    log_size: up.log_size,
                    point: self.point.clone(),
                    coef: E::one(),
                },
                home_term(ORACLE_LAYER_MAIN, layer_home(layout)?, self.mask)?,
            ],
            value: self.value,
        };
        let mut terms = mirror_terms(self.layer, &self.point)?.to_vec();
        terms.push(home_term(ORACLE_BR14, mirror_home(self.layer)?, self.mask)?);
        let end = LinClaim {
            terms,
            value: self.value,
        };
        Ok((source.canonical(), end.canonical()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::embed_i128;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn n1b_up_and_forward_up_open_the_same_integer_mirror() {
        let layer = 6;
        let layout = layers_b3_layout_ops(layer, &[1; 1024], [12, 9]).unwrap();
        let w_frac = 17;
        let words: Vec<_> = (0..UP_LAYER_CELLS)
            .map(|i| embed_i128((i % 1024 * 35 + i / 1024 * 119) as i128 - 19170))
            .collect();
        let pad = [
            B::from(31u64),
            B::from(11u64),
            B::from(3u64),
            B::from(19u64),
        ];
        let mut early =
            source_opening(&[6; 32], &[7; 32], &[[8; 32]; 3], layer, E::zero()).unwrap();
        early.value = early.evaluate(&words, &pad).unwrap();
        let (b3, br14) = early.claims(&layout).unwrap();
        let up = layout
            .norms
            .iter()
            .find(|n| n.site == NormSite::N1b)
            .unwrap()
            .legs[0]
            .up
            .unwrap();
        let cells = CellRegions(vec![
            (ORACLE_LAYER_MAIN, up.offset, words.clone()),
            (
                ORACLE_LAYER_MAIN,
                layer_home(&layout).unwrap(),
                pad.to_vec(),
            ),
            (
                ORACLE_BR14,
                UP_BR14_BASE + layer as u64 * UP_LAYER_CELLS as u64,
                words.clone(),
            ),
            (ORACLE_BR14, mirror_home(layer).unwrap(), pad.to_vec()),
        ]);
        let mut fs = Blake3Chain::new(b"test/mlp-up/p4", MODE_H1K3E, FIELD_GF3, &[14; 32]);
        let point = challenges(&mut fs, Tag::new(b"test/mlp-up/point"), WORD_LOG);
        assert_ne!(early.point, point);
        let inverse = crate::wide::pow2::<B>(-(w_frac as i32 + E4M3_FRAC as i32));
        let p4_value = words
            .iter()
            .zip(eq_table(&point))
            .map(|(&up, w)| lift(up * inverse) * w)
            .sum();
        let late = forward_claim(layer, w_frac, &point, p4_value).unwrap();
        assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&b3)).is_some());
        assert!(check_rows(&cells, &[b3]).is_some());
        let mut end = [br14, late];
        end.sort_by_cached_key(LinClaim::encode);
        assert!(check_forms_in(OpeningKind::End, &end).is_some());
        assert!(check_rows(&cells, &end).is_some());
    }
}
