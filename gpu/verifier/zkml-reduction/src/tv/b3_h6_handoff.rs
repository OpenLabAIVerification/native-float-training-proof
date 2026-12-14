//! The layer-0 `N15+N16` output consumed by the Nano head's H6 cast.
//!
//! The packed gradient is token-major in layer 0, feature-major in H6.
//! The two normalizer block exponents repeat across all 256 H6 channels.
//! Each side opens the same masked evaluation (adjusting for the grid
//! encoding offset). The verifier derives independent points for the two
//! equalities from the actual committed roots.

use ark_ff::Zero;

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};

use super::b3_floor_bridge::layer_floor_home;
use super::head_bwd_oracle::{HEAD_RF_BASE, HEAD_RS_BASE};
use super::layer_bwd_oracle::LayerBwdLayout;

pub const H6_INTEGER_HOME: u64 = HEAD_RS_BASE + 40;
pub const H6_EXPONENT_HOME: u64 = HEAD_RS_BASE + 44;
const _: () = assert!(H6_EXPONENT_HOME + 4 <= HEAD_RF_BASE);

pub const H6_TIES: usize = 2;
pub const H6_INTEGER_LOG: usize = 16;
pub const H6_EXPONENT_LOG: usize = 9;
pub const H6_DRAW_SPACE: u32 = 0x42334836;

#[derive(Clone, Copy)]
pub enum H6Part {
    Integer,
    Exponent,
}

impl H6Part {
    pub fn index(self) -> usize {
        match self {
            Self::Integer => 0,
            Self::Exponent => 1,
        }
    }

    pub fn head_home(self) -> u64 {
        match self {
            Self::Integer => H6_INTEGER_HOME,
            Self::Exponent => H6_EXPONENT_HOME,
        }
    }

    pub fn layer_home(self, layer: &LayerBwdLayout) -> Result<u64, Refused> {
        let home = layer_floor_home(layer)? + 4 + 4 * self.index() as u64;
        if layer.map.layer != 0 || home + 4 > layer.map.plan.mask_hi {
            return Err(refuse(
                V4Site::Shape,
                "layer-0 mask home outside the scheduled slot",
            ));
        }
        Ok(home)
    }
}

pub struct H6Opening {
    pub point: Vec<E>,
    pub lambda: E,
    pub value: E,
}

pub(super) fn refuse(site: V4Site, why: &str) -> Refused {
    Refused {
        site,
        why: format!("Nano layer 0 to H6: {why}"),
    }
}

/// Bind both oracle inventories before drawing the opening point and mask weight.
/// Layer roots are O1, O3, PCS mask, the same early roots used by the GEMM ties.
pub fn h6_opening(
    part: H6Part,
    context: &[u8; 32],
    br14_root: &[u8; 32],
    head_roots: &[[u8; 32]; 2],
    layer_roots: &[[u8; 32]; 3],
    value: E,
) -> Result<H6Opening, Refused> {
    let (label, width): (&[u8], _) = match part {
        H6Part::Integer => (b"tv/b3/h6-integer-v1", H6_INTEGER_LOG),
        H6Part::Exponent => (b"tv/b3/h6-exponent-v1", H6_EXPONENT_LOG),
    };
    let mut chain = Blake3Chain::new(label, MODE_H1K3E, FIELD_GF3, context);
    chain.absorb(Tag::new(b"h6/br14"), br14_root);
    for root in head_roots {
        chain.absorb(Tag::new(b"h6/head-root"), root);
    }
    for root in layer_roots {
        chain.absorb(Tag::new(b"h6/layer0-root"), root);
    }
    let point = challenges(&mut chain, Tag::new(b"h6/point"), width);
    let lambda = E::challenge(&mut chain, Tag::new(b"h6/mask-coefficient"));
    if lambda.is_zero() {
        return Err(refuse(V4Site::Input, "zero mask coefficient"));
    }
    Ok(H6Opening {
        point,
        lambda,
        value,
    })
}
