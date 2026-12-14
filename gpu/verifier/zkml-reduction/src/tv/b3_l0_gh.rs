//! Canonical operands and closures for the first ordinary Nano dgrad.
//!
//! Layer 0's down-projection input gradient is the contraction of the L1
//! cast and the down matrix in MR14 training order. The result is the raw
//! signed numerator consumed by N1. The layer opening owns the L1 code read,
//! its tile multiplier, and the N1 numerator. The proof-end opening owns
//! the MR14 down read and its private BR14 mask home.

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site};
use ark_ff::{One, Zero};

use super::b3_gemm_ver::{
    B3GemmLayout, B3GemmOut, B3GemmPlan, B3GemmProof, B3GemmSpec, B3M0Placement, B3OperandSrc,
    B3OutClaim, B3OutMask, BR14_PAD_START, mr14_weight_offset, nano_layer_gemm_table,
    pack_mask_cells, pow2_e, verify_b3_gemm_unit,
};
use super::b3_mlp_up::layer_home;
use super::b3_wgrad_schedule::{WgradOperand, WgradOperandSide, nano_layer_wgrad_slots};
use super::deg5_zc::AtomSpec;
use super::f8_contract::{ORACLE_BR14, ORACLE_LAYER_MAIN, ORACLE_MR14, TensorKind};
use super::layer_bwd_oracle::{
    CastSite, LCol, LayerBwdLayout, LayerCastReadSlot, LayerConsumerRead, NormSite,
};

/// Candidate BR14 mask home immediately after the loss source masks.
pub const GH_BR14_HOME: u64 = super::b3_ce_numerators::scope::SOURCE_HOMES[1] + 4;
const _: () = assert!(GH_BR14_HOME + 4 <= BR14_PAD_START);
pub fn gh_spec() -> Result<(B3GemmSpec, B3GemmPlan), Refused> {
    let spec = nano_layer_gemm_table(0)
        .into_iter()
        .find(|spec| spec.name == "l0.gh")
        .ok_or_else(|| refuse("missing l0.gh table row"))?;
    let plan = spec.plan()?;
    Ok((spec, plan))
}

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Shape,
        why: format!("Nano l0.gh: {}", why.into()),
    }
}

pub struct GhLayout {
    pub spec: B3GemmSpec,
    pub gemm: B3GemmLayout,
    pub out_home: u64,
    down_frac: u32,
    read: WgradOperand,
    read_slot: LayerCastReadSlot,
}

#[derive(Clone, Copy, Debug)]
pub struct GhContext {
    pub step: [u8; 32],
    pub mr14: [u8; 32],
    pub br14: [u8; 32],
    pub o1: [u8; 32],
}

pub struct GhClaims {
    pub layer: [LinClaim<E>; 6],
    pub model: LinClaim<E>,
    pub l1: LayerConsumerRead,
}

impl GhLayout {
    pub fn new(layer: &LayerBwdLayout, down_frac: u32) -> Result<Self, Refused> {
        if layer.map.layer != 0 || down_frac > 135 {
            return Err(refuse(
                "layer or down-weight fraction outside the declared range",
            ));
        }
        let (spec, plan) = gh_spec()?;
        let (consumers, slots) = nano_layer_wgrad_slots(layer)?;
        let read = WgradOperand {
            row: consumers.len(),
            side: WgradOperandSide::A,
            source: B3OperandSrc::LayerCast {
                layer: 0,
                site: CastSite::L1,
            },
            point_width: spec.a_m0_log_size() as usize,
            occurrence: 0,
        };
        // L1 has an unused base O2 read. Extending its read does not require
        // moving any of the existing wgrad, floor, or row-scale homes.
        let mut read_slot = slots
            .into_iter()
            .find(|slot| {
                layer.casts[slot.cast_index].site == CastSite::L1 && slot.consumer.is_none()
            })
            .ok_or_else(|| refuse("no independent L1 cast slot"))?;
        let tile_home = layer_home(layer)? + 4;
        read_slot.tile_home = Some(tile_home);
        let (blocks, homes, limit) = pack_mask_cells(tile_home + 4, &plan.degs, 1)?;
        if limit > layer.map.plan.mask_hi {
            return Err(refuse("round blocks exceed the reserved O1 mask region"));
        }
        let (m0_a, tmul_a) = read.layer_placements(layer, &read_slot)?;
        let out = layer
            .norms
            .iter()
            .find(|norm| norm.site == NormSite::N1)
            .and_then(|norm| norm.legs.first())
            .and_then(|leg| match leg.n.as_slice() {
                [(1, atoms)] if atoms.len() == 1 => Some(atoms[0]),
                _ => None,
            })
            .filter(|atom| atom.oracle == ORACLE_LAYER_MAIN && atom.log_size == spec.out_log_size())
            .ok_or_else(|| refuse("N1 has no canonical GEMM numerator"))?;
        let (weight, log) = mr14_weight_offset(TensorKind::Down, 0, false)?;
        if log != spec.b_m0_log_size() {
            return Err(refuse("MR14 down matrix has the wrong length"));
        }
        let gemm = B3GemmLayout {
            mask_oracle: ORACLE_LAYER_MAIN,
            blocks,
            out_offset: out.offset,
            m0_a,
            tmul_a,
            m0_b: B3M0Placement::DirectCol {
                oracle: ORACLE_MR14,
                offset: weight,
                home_oracle: ORACLE_BR14,
                home_cell: GH_BR14_HOME,
            },
            tmul_b: None,
            weight_scale: pow2_e(down_frac as usize),
        };
        gemm.check(&spec, &plan)?;
        Ok(Self {
            spec,
            gemm,
            out_home: homes[0],
            down_frac,
            read,
            read_slot,
        })
    }

    /// C2 O2 follows the GEMM's consumer point. Bind the upstream roots
    /// first, including the root that owns the raw N1 numerator.
    pub fn output_challenge(
        &self,
        context: &GhContext,
        value: E,
    ) -> Result<(Blake3Chain, B3OutClaim, Vec<E>), Refused> {
        let mut chain = Blake3Chain::new(b"tv/b3/l0/gh-v1", MODE_H1K3E, FIELD_GF3, &context.step);
        chain.absorb(Tag::new(b"l0/gh/mr14"), &context.mr14);
        chain.absorb(Tag::new(b"l0/gh/br14"), &context.br14);
        chain.absorb(Tag::new(b"l0/gh/o1"), &context.o1);
        chain.absorb(Tag::new(b"l0/gh/down-frac"), &self.down_frac.to_le_bytes());
        let point = challenges(
            &mut chain,
            Tag::new(b"l0/gh/out"),
            self.spec.out_log_size() as usize,
        );
        let rows = challenges(
            &mut chain,
            Tag::new(b"l0/gh/rows"),
            self.spec.log_m as usize,
        );
        let kappa = E::challenge(&mut chain, Tag::new(b"l0/gh/out-mask"));
        if kappa.is_zero() {
            return Err(refuse("zero N1 output masking coefficient"));
        }
        let claim = B3OutClaim {
            point,
            value,
            mask_home: Some(B3OutMask::same_oracle(
                ORACLE_LAYER_MAIN,
                self.out_home,
                kappa,
            )),
        };
        Ok((chain, claim, rows))
    }

    fn row_metadata(
        &self,
        layer: &LayerBwdLayout,
        rows: &[E],
    ) -> Result<[LinClaim<E>; 2], Refused> {
        let leg = layer
            .norms
            .iter()
            .find(|norm| norm.site == NormSite::N1)
            .and_then(|norm| norm.legs.first())
            .ok_or_else(|| refuse("missing N1 row metadata"))?;
        let l1 = &layer.casts[self.read_slot.cast_index];
        let floor = l1.need(LCol::EFloor).map_err(refuse)?;
        let active = l1.need(LCol::RowNz).map_err(refuse)?;
        let expected = self.spec.log_m;
        if [leg.e_in.0, leg.rnz, floor, active]
            .iter()
            .any(|col| col.oracle != ORACLE_LAYER_MAIN || col.log_size != expected)
        {
            return Err(refuse("N1 and L1 row metadata differ in shape"));
        }
        let difference = |l: AtomSpec, r: AtomSpec, value| {
            let terms = [(l, E::one()), (r, -E::one())]
                .into_iter()
                .map(|(col, coef)| LinTerm {
                    oracle: col.oracle,
                    offset: col.offset,
                    log_size: col.log_size,
                    point: rows.to_vec(),
                    coef,
                })
                .collect();
            LinClaim { terms, value }.canonical()
        };
        // Raw N1 exponent + decode offset = L1 floor - 9 - frac(down).
        let shift = -9 - i128::from(self.down_frac) - i128::from(leg.e_in.1);
        Ok([
            difference(leg.e_in.0, floor, lift(embed_i128(shift))),
            difference(leg.rnz, active, E::zero()),
        ])
    }

    /// Produce the closures the enclosing verifier must authenticate. L1's
    /// O2 read must be consumed by the cast's own LogUp* proof.
    pub fn verify(
        &self,
        layer: &LayerBwdLayout,
        context: &GhContext,
        value: E,
        proof: &B3GemmProof,
    ) -> Result<GhClaims, Refused> {
        let (mut chain, claim, rows) = self.output_challenge(context, value)?;
        let out = verify_b3_gemm_unit(&self.spec, &self.gemm, &claim, &mut chain, proof)?;
        self.claims(layer, &rows, out)
    }

    fn claims(
        &self,
        layer: &LayerBwdLayout,
        rows: &[E],
        out: B3GemmOut,
    ) -> Result<GhClaims, Refused> {
        self.read.check_layer_tmul(layer, &self.read_slot, &out)?;
        let l1 = self.read.layer_read(&out)?;
        let [exponent, active] = self.row_metadata(layer, rows)?;
        Ok(GhClaims {
            layer: [
                out.sigma_claim,
                out.out_lin_claim,
                out.m0_a.claim,
                out.tmul_a_claim,
                exponent,
                active,
            ],
            model: out.m0_b.claim,
            l1,
        })
    }
}
