//! Bind the two backward RMSNorm row-scale operands to the forward BR14 slots.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::v4::{PeOptsEx, boundary_slot_table_opts};
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, Goldilocks as B, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_attention_numerator::{ATTENTION_BR14_LIMIT, HEADS_PER_LAYER, layer_mask_offset};
use super::b3_gemm_ver::BR14_PAD_START;
use super::f8_contract::B3_RECIPROCAL_RMS_FRAC as K_RF;
use super::f8_contract::{N_LAYERS, ORACLE_BR14, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{FixedSite, LayerBwdLayout};

pub const ROW_SCALE_VALUES: usize = 2 * N_LAYERS;
pub const ROW_SCALE_END: u64 = ATTENTION_BR14_LIMIT + 4 * ROW_SCALE_VALUES as u64;
const _: () = assert!(ROW_SCALE_END <= BR14_PAD_START);
const ROW_LOG: u32 = 8;

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: why.into(),
    }
}

pub fn row_scale_home(index: usize) -> u64 {
    ATTENTION_BR14_LIMIT + 4 * index as u64
}

pub fn layer_row_scale_home(layout: &LayerBwdLayout, norm: usize) -> Result<u64, Refused> {
    if norm >= 2 {
        return Err(refuse("unexpected layer row scale index"));
    }
    let home = layer_mask_offset(layout, HEADS_PER_LAYER - 1)? + 4 * (1 + norm as u64);
    if home + 4 > layout.map.plan.mask_hi {
        return Err(refuse("layer row scale mask outside layer geometry"));
    }
    Ok(home)
}

pub fn row_scale_point(
    step: &[u8; 32],
    br14: &[u8; 32],
    roots: &[[u8; 32]; 3],
    index: usize,
) -> Result<(Vec<E>, E), Refused> {
    if index >= ROW_SCALE_VALUES {
        return Err(refuse("unexpected forward row scale index"));
    }
    let mut t = Blake3Chain::new(b"tv/b3/layer-row-scale", MODE_H1K3E, FIELD_GF3, step);
    t.absorb(Tag::new(b"row-scale/br14"), br14);
    for root in roots {
        t.absorb(Tag::new(b"row-scale/layer"), root);
    }
    t.absorb(Tag::new(b"row-scale/index"), &(index as u32).to_le_bytes());
    let mut p = challenges::<E, _>(&mut t, Tag::new(b"row-scale/point"), ROW_LOG as usize + 1);
    let mask = p
        .pop()
        .ok_or_else(|| refuse("missing row scale opening mask"))?;
    if mask.is_zero() {
        return Err(refuse("zero row scale opening mask"));
    }
    Ok((p, mask))
}

/// The same dyadic is expressed in forward mantissa units and backward Q14.
pub fn row_scale_factor(frac: u32) -> Result<E, Refused> {
    if frac > 60 {
        return Err(refuse(
            "forward row scale fraction outside the pinned domain",
        ));
    }
    Ok(lift(crate::wide::pow2::<B>(K_RF as i32 - frac as i32)))
}

pub fn row_scale_claims(
    layout: &LayerBwdLayout,
    opts: PeOptsEx,
    norm: usize,
    frac: u32,
    point: &[E],
    mask: E,
    value: E,
) -> Result<[LinClaim<E>; 2], Refused> {
    let site = match norm {
        0 => FixedSite::Vjp15,
        1 => FixedSite::Vjp4,
        _ => return Err(refuse("unexpected layer norm for row scale")),
    };
    let index = 2 * layout.map.layer as usize + norm;
    if index >= ROW_SCALE_VALUES || point.len() != ROW_LOG as usize || mask.is_zero() {
        return Err(refuse("invalid row scale opening point"));
    }
    let bwd = layout
        .fixed
        .iter()
        .find(|arm| arm.site == site)
        .and_then(|arm| arm.u)
        .filter(|u| u.oracle == ORACLE_LAYER_MAIN && u.log_size == ROW_LOG)
        .ok_or_else(|| refuse("missing VJP row scale operand"))?;
    let name = format!("rowscale_vec_{index}");
    let fwd = boundary_slot_table_opts(1 << ROW_LOG, N_LAYERS as u32, opts)
        .and_then(|slots| {
            slots
                .into_iter()
                .find(|slot| slot.name == name && slot.log_size == ROW_LOG)
        })
        .ok_or_else(|| refuse("missing forward row scale slot"))?;
    let claim = |oracle, offset, coef, home| -> Result<_, Refused> {
        let data = LinTerm {
            oracle,
            offset,
            log_size: ROW_LOG,
            point: point.to_vec(),
            coef,
        };
        Ok(LinClaim {
            terms: vec![data, home_term(oracle, home, mask)?],
            value,
        }
        .canonical())
    };
    Ok([
        claim(
            ORACLE_LAYER_MAIN,
            bwd.offset,
            E::one(),
            layer_row_scale_home(layout, norm)?,
        )?,
        claim(
            ORACLE_BR14,
            fwd.offset,
            row_scale_factor(frac)?,
            row_scale_home(index),
        )?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::B;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::goldilocks::lift;
    use crate::tv::b3_gemm_ver::{CellRegions, home_value};
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn all_vjp_row_scales_open_forward_units_and_backward_q14() {
        for opts in PeOptsEx::CHAIN_SETS {
            let slots = boundary_slot_table_opts(256, N_LAYERS as u32, opts).unwrap();
            for layer in 0..N_LAYERS as u32 {
                let layout = layers_b3_layout_ops(layer, &[1; 1024], [6, 5]).unwrap();
                for (norm, site) in [FixedSite::Vjp15, FixedSite::Vjp4].into_iter().enumerate() {
                    let index = 2 * layer as usize + norm;
                    let frac = [12, K_RF, 17][index % 3];
                    let bwd = layout
                        .fixed
                        .iter()
                        .find(|arm| arm.site == site)
                        .unwrap()
                        .u
                        .unwrap();
                    let fwd = slots
                        .iter()
                        .find(|slot| slot.name == format!("rowscale_vec_{index}"))
                        .unwrap();
                    let home = [
                        B::from((index + 1) as u64),
                        B::from(21u64),
                        B::from(33u64),
                        B::zero(),
                    ];
                    let exact: Vec<_> = (0..256)
                        .map(|row| ((index + 1) * 404 + 4 * row) as u64)
                        .collect();
                    let backward: Vec<_> = exact.iter().copied().map(B::from).collect();
                    let forward = exact
                        .iter()
                        .map(|&q14| {
                            B::from(if frac < K_RF {
                                q14 >> (K_RF - frac)
                            } else {
                                q14 << (frac - K_RF)
                            })
                        })
                        .collect();
                    let (point, mask) =
                        row_scale_point(&[1; 32], &[3; 32], &[[4; 32]; 3], index).unwrap();
                    let raw: E = backward
                        .iter()
                        .zip(eq_table(&point))
                        .map(|(&u, w)| lift(u) * w)
                        .sum();
                    let [source, end] = row_scale_claims(
                        &layout,
                        opts,
                        norm,
                        frac,
                        &point,
                        mask,
                        raw + mask * home_value(&home),
                    )
                    .unwrap();
                    let rows = CellRegions(vec![
                        (ORACLE_LAYER_MAIN, bwd.offset, backward),
                        (
                            ORACLE_LAYER_MAIN,
                            layer_row_scale_home(&layout, norm).unwrap(),
                            home.to_vec(),
                        ),
                        (ORACLE_BR14, fwd.offset, forward),
                        (ORACLE_BR14, row_scale_home(index), home.to_vec()),
                    ]);
                    assert!(
                        check_forms_in(OpeningKind::Layer, std::slice::from_ref(&source)).is_some()
                    );
                    assert!(check_forms_in(OpeningKind::End, std::slice::from_ref(&end)).is_some());
                    assert!(check_rows(&rows, &[source, end]).is_some());
                }
            }
        }
    }
}
