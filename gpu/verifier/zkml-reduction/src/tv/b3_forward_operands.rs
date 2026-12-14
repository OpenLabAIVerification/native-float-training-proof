//! Binding the B.3 cast inputs to authenticated B.2 forward views.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::bwd_graph::View;
use crate::skel::v4v::bwd_layer::{BwdCol, LAYER_DATA_CEIL_NANO, bwd_col_slot};
use crate::skel::v4v::{Refused, V4Site};

use super::f8_contract::{N_LAYERS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{CastSite, Grid, LayerBwdLayout};

pub const PER_LAYER: usize = 11;
pub const GRID_COUNT: usize = 5;
pub const HOMES_PER_LAYER: usize = 16;
const SEQ_LOG: usize = 8;
const HEAD_LOG: usize = 6;
const MLP_LOG: usize = 10;
pub const B2_FORWARD_END: u64 = LAYER_DATA_CEIL_NANO;
pub const B2_FORWARD_BASE: u64 = B2_FORWARD_END - 4 * HOMES_PER_LAYER as u64;

#[derive(Clone, Copy, Debug)]
pub struct Operand {
    pub site: CastSite,
    pub view: View,
    head: usize,
    width: usize,
    grid: usize,
}

impl Operand {
    const fn new(site: CastSite, view: View, head: usize, width: usize, grid: usize) -> Self {
        Self { site, view, head, width, grid }
    }
}

// H, AV, Q, K, V are the five common B.3 grids for these views.
pub const OPERANDS: [Operand; PER_LAYER] = [
    Operand::new(CastSite::L23, View::HOp, 0, MLP_LOG, 0),
    Operand::new(CastSite::L25, View::Oh(0), 0, HEAD_LOG, 1),
    Operand::new(CastSite::L25, View::Oh(1), 1, HEAD_LOG, 1),
    Operand::new(CastSite::L25, View::Oh(2), 2, HEAD_LOG, 1),
    Operand::new(CastSite::L25, View::Oh(3), 3, HEAD_LOG, 1),
    Operand::new(CastSite::L28, View::Q(0), 0, HEAD_LOG, 2),
    Operand::new(CastSite::L28, View::Q(1), 1, HEAD_LOG, 2),
    Operand::new(CastSite::L28, View::Q(2), 2, HEAD_LOG, 2),
    Operand::new(CastSite::L28, View::Q(3), 3, HEAD_LOG, 2),
    Operand::new(CastSite::L27, View::K(0), 0, HEAD_LOG, 3),
    Operand::new(CastSite::L29, View::V(0), 0, HEAD_LOG, 4),
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardOperandPayload {
    pub frac: [u8; GRID_COUNT],
    pub values: [[E; PER_LAYER]; N_LAYERS],
    pub gate_codes: [E; N_LAYERS],
}

pub const WIRE_BYTES: usize = GRID_COUNT + N_LAYERS * (PER_LAYER + 1) * 24;

impl ForwardOperandPayload {
    pub fn encode(&self) -> Result<Vec<u8>, zkml_verifier::wire::WireError> {
        if self.frac.iter().any(|&f| f > 62) {
            return Err(zkml_verifier::wire::WireError::NonCanonical);
        }
        let mut out = Vec::with_capacity(WIRE_BYTES);
        out.extend_from_slice(&self.frac);
        for layer in &self.values {
            out.extend(crate::fasr_next::fs::ext_bytes(layer));
        }
        out.extend(crate::fasr_next::fs::ext_bytes(&self.gate_codes));
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::WireError;
        if bytes.len() != WIRE_BYTES {
            return Err(WireError::BadLength);
        }
        let (fracs, words) = bytes.split_at(GRID_COUNT);
        if fracs.iter().any(|&f| f > 62) {
            return Err(WireError::NonCanonical);
        }
        let mut values = [[E::zero(); PER_LAYER]; N_LAYERS];
        let mut gate_codes = [E::zero(); N_LAYERS];
        for (out, encoded) in values.iter_mut().flatten().chain(&mut gate_codes).zip(words.chunks_exact(24)) {
            *out = E::read_le(encoded).ok_or(WireError::NonCanonical)?;
        }
        Ok(Self { frac: fracs.try_into().map_err(|_| WireError::BadLength)?, values, gate_codes })
    }
}

pub fn b2_home(index: usize) -> u64 {
    B2_FORWARD_BASE + 4 * index as u64
}

pub fn b3_home(lay: &LayerBwdLayout, index: usize) -> Result<u64, Refused> {
    let base = super::b3_mlp_up::layer_home(lay)? + 4;
    let at = base + 4 * index as u64;
    if index >= HOMES_PER_LAYER || at + 4 > lay.map.plan.mask_hi {
        return Err(refuse("backward forward-operand mask outside O1"));
    }
    Ok(at)
}

fn refuse(why: &str) -> Refused {
    Refused { site: V4Site::Input, why: format!("Nano B3 forward operand: {why}") }
}

pub struct Context<'a> {
    pub step: &'a [u8; 32],
    pub br14: &'a [u8; 32],
    pub roots: &'a [[u8; 32]; 3],
    pub geo: &'a PeGeo,
    pub h_shift: i32,
    pub common: &'a [u8; GRID_COUNT],
}

pub struct Join {
    pub forward: LinClaim<E>,
    pub backward: LinClaim<E>,
    pub value: E,
}

/// The step digest already fixes the Stage B.2 O1 roots. Draw the point
/// after B.3 O1, with independent masking and grid challenges.
pub fn join(
    ctx: &Context<'_>, layout: &LayerBwdLayout, index: usize,
    value: impl FnOnce(&[E], E) -> Result<E, Refused>,
) -> Result<Join, Refused> {
    let op = OPERANDS.get(index).ok_or_else(|| refuse("unexpected operand"))?;
    let layer = layout.map.layer;
    let frac = i32::from(ctx.common[op.grid]);
    let shift = if op.site == CastSite::L23 { ctx.h_shift } else { 0 };
    let exponent = shift - frac;
    if frac > 62 || !(-62..=62).contains(&exponent) {
        return Err(refuse("operand grid outside the exponent domain"));
    }
    let factor = lift(crate::wide::pow2::<B>(exponent));
    let mut fs = Blake3Chain::new(b"tv/b3/forward-operand/v1", MODE_H1K3E, FIELD_GF3, ctx.step);
    fs.absorb(Tag::new(b"b3-forward/br14"), ctx.br14);
    for root in ctx.roots {
        fs.absorb(Tag::new(b"b3-forward/root"), root);
    }
    fs.absorb(Tag::new(b"b3-forward/layer"), &layer.to_le_bytes());
    fs.absorb(Tag::new(b"b3-forward/operand"), &(index as u32).to_le_bytes());
    fs.absorb(Tag::new(b"b3-forward/grids"), ctx.common);
    let log = (op.width + SEQ_LOG) as u32;
    let point: Vec<E> = challenges(&mut fs, Tag::new(b"b3-forward/point"), log as usize);
    let mask = E::challenge(&mut fs, Tag::new(b"b3-forward/mask"));
    let grid_weight = E::challenge(&mut fs, Tag::new(b"b3-forward/grid-weight"));
    if mask.is_zero() || grid_weight.is_zero() {
        return Err(refuse("degenerate opening challenges"));
    }
    let cast = layout.casts.iter().find(|cast| cast.site == op.site)
        .ok_or_else(|| refuse("missing backward operand cast"))?;
    let Grid::Atom(grid, offset) = cast.grid else {
        return Err(refuse("missing committed backward operand grid"));
    };
    let grouped = matches!(op.site, CastSite::L25 | CastSite::L28);
    let backward_offset = cast.w.offset + op.head as u64 * (1 << log);
    if cast.w.oracle != ORACLE_LAYER_MAIN || grid.oracle != ORACLE_LAYER_MAIN
        || cast.w.log_size != log + 2 * u32::from(grouped)
        || grid.log_size as usize != cast.shape.kb()
    {
        return Err(refuse("unexpected backward cast geometry"));
    }
    let backward_point = if op.site == CastSite::L29 {
        point.clone()
    } else {
        point[op.width..].iter().chain(&point[..op.width]).copied().collect()
    };
    let source = bwd_col_slot(ctx.geo, layer, BwdCol::View(op.view))
        .map_err(|_| refuse("missing forward view"))?;
    if source.log_size != log {
        return Err(refuse("forward view geometry differs from the cast"));
    }
    let value = value(&point, mask)?;
    let term = |offset, point, coef| LinTerm { oracle: ORACLE_LAYER_MAIN, offset, log_size: log, point, coef };
    let forward = LinClaim {
        terms: vec![term(source.offset, point, E::one()), home_term(ORACLE_LAYER_MAIN, b2_home(index), mask)?],
        value,
    };
    let backward = LinClaim {
        terms: vec![
            term(backward_offset, backward_point, factor),
            home_term(ORACLE_LAYER_MAIN, b3_home(layout, index)?, mask)?,
            LinTerm {
                oracle: grid.oracle, offset: grid.offset, log_size: grid.log_size,
                point: challenges(&mut fs, Tag::new(b"b3-forward/grid"), grid.log_size as usize),
                coef: grid_weight,
            },
        ],
        value: value + grid_weight * lift(embed_i128(-i128::from(frac) - i128::from(offset))),
    };
    Ok(Join { forward: forward.canonical(), backward: backward.canonical(), value })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in};
    use crate::skel::v4v::bwd_layer::{LAYER_FWD_DATA_NANO, bwd_col_slots};
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn nano_forward_operand_joins_keep_head_axes_and_exact_grid() {
        let geo = PeGeo::of_shape((1, 256, N_LAYERS as u32)).unwrap();
        let common = [16, 23, 19, 21, 15];
        let mut values = [[E::zero(); PER_LAYER]; N_LAYERS];
        for (layer, row) in values.iter_mut().enumerate() {
            let l = layer as u32;
            let layout = layers_b3_layout_ops(l, &[1; 1024], [8, 9]).unwrap();
            let h_shift = layer as i32 - 3;
            let ctx = Context { step: &[4; 32], br14: &[3; 32], roots: &[[55; 32]; 3], geo: &geo, h_shift, common: &common };
            let b2_cols = bwd_col_slots(&geo, l, LAYER_FWD_DATA_NANO).unwrap();
            assert!(b2_cols.iter().all(|s| s.offset + (1 << s.log_size) <= super::super::b3_normed_operands::B2_COPY_BASE));
            for (index, op) in OPERANDS.iter().enumerate() {
                let opening = join(&ctx, &layout, index, |point, _| Ok(point[3])).unwrap();
                let source = bwd_col_slot(&geo, l, BwdCol::View(op.view)).unwrap();
                let b2 = opening.forward.terms.iter().find(|term| term.offset == source.offset).unwrap();
                let cast = layout.casts.iter().find(|c| c.site == op.site).unwrap();
                let b3_offset = cast.w.offset + (op.head << (op.width + SEQ_LOG)) as u64;
                let b3 = opening.backward.terms.iter().find(|term| term.offset == b3_offset).unwrap();
                assert_eq!(b2.coef, E::one());
                let expected_shift = if index == 0 { h_shift } else { 0 };
                assert_eq!(b3.coef, lift(crate::wide::pow2(expected_shift - i32::from(common[op.grid]))));
                if index == 10 {
                    assert_eq!(b2.point, b3.point);
                } else {
                    assert_eq!(b2.point[..op.width], b3.point[SEQ_LOG..]);
                    assert_eq!(b2.point[op.width..], b3.point[..SEQ_LOG]);
                }
                assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&opening.forward)).is_some());
                assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&opening.backward)).is_some());
                row[index] = opening.value;
            }
        }
        let payload = ForwardOperandPayload { frac: common, values, gate_codes: [E::one(); N_LAYERS] };
        assert_eq!(ForwardOperandPayload::decode(&payload.encode().unwrap()).unwrap(), payload);
    }
}
