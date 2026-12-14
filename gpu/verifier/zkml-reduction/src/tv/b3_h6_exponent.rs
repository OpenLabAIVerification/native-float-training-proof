//! The H6 cast grid is the layer-0 output exponent repeated over channels.

use crate::fasr_next::b1_k17::GridSrc;
use crate::fasr_next::field::{B, embed_i128};
use crate::fasr_next::msc::LinClaim;
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use crate::wipe::SecretVec;

use super::b3_h6_handoff::{H6_EXPONENT_LOG, H6Opening, H6Part, refuse};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::head_bwd_oracle::{
    HeadH6GridTie, OHeadBwdLayout, eval_h6_grid_tie_value, verify_h6_grid_tie,
};
use super::layer_bwd_oracle::{LayerBwdLayout, NCol, NormSite};

const TOKEN_BLOCK_LOG: usize = 1;

/// Open the final layer-0 block exponents and the matching H6 cast grid.
pub fn exponent_claims(
    layer: &LayerBwdLayout,
    head: &OHeadBwdLayout,
    opening: &H6Opening,
) -> Result<(LinClaim<E>, LinClaim<E>), Refused> {
    let home = H6Part::Exponent.layer_home(layer)?;
    let source = layer
        .norms
        .iter()
        .find(|group| group.site == NormSite::N15N16)
        .and_then(|group| group.need(NCol::EBlk).ok())
        .filter(|atom| {
            atom.oracle == ORACLE_LAYER_MAIN && atom.log_size as usize == TOKEN_BLOCK_LOG
        })
        .ok_or_else(|| refuse(V4Site::Shape, "missing layer-0 N15+N16 block exponents"))?;
    head_grid_offset(head)?;
    let tie = HeadH6GridTie {
        r_h6: opening.point.clone(),
        kappa: opening.lambda,
        value: opening.value,
        head_home_cell: H6Part::Exponent.head_home(),
    };
    let claims = verify_h6_grid_tie(head, &tie, source, source.oracle, home)?;
    Ok((claims.layer0_gx0_eblk_claim, claims.h6_grid_claim))
}

/// Evaluate the H6 grid in the committed representation. The producer opens
/// the unshifted block exponents, so the shared helper adjusts its claim value
/// by the grid's encoding offset.
pub fn exponent_value(
    grid: &[i32],
    head: &OHeadBwdLayout,
    opening: &H6Opening,
    home: &[B; 4],
) -> Result<E, Refused> {
    if grid.len() != 1 << H6_EXPONENT_LOG || opening.point.len() != H6_EXPONENT_LOG {
        return Err(refuse(V4Site::Shape, "wrong H6 grid or opening size"));
    }
    let off = head_grid_offset(head)?;
    let words = SecretVec::new(
        grid.iter()
            .map(|&exp| embed_i128(i128::from(exp) - i128::from(off)))
            .collect(),
    );
    eval_h6_grid_tie_value(&words, &opening.point, opening.lambda, home)
        .map_err(|why| refuse(V4Site::Input, &why))
}

fn head_grid_offset(head: &OHeadBwdLayout) -> Result<i64, Refused> {
    if let Some(cast) = head.casts.get(3)
        && cast.shape.bk as usize == TOKEN_BLOCK_LOG
        && cast.shape.kb() == H6_EXPONENT_LOG
        && let GridSrc::Atom(atom, off) = cast.grid
        && atom.log_size as usize == H6_EXPONENT_LOG
    {
        return Ok(off);
    }
    Err(refuse(
        V4Site::Shape,
        "H6 grid is not a committed two-block grid",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::Zero;

    use crate::fasr_next::msc::check_rows;
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::b3_h6_handoff::h6_opening;
    use crate::tv::layer_bwd_oracle::LayerBwdMap;
    use crate::tv::m1_bwd_chain::{
        head_b3::head_b3_layout,
        layers_b3::{LAYERS_B3_THREE_LIMB, layers_b3_layout},
    };

    #[test]
    fn layer_zero_exponent_claims_open_both_nano_commitments() {
        let map = LayerBwdMap::nano(0, LAYERS_B3_THREE_LIMB, 8).unwrap();
        let rows = 1 << map.shapes.div.unwrap().row_bits;
        let layer = layers_b3_layout(0, &vec![1; rows]).unwrap();
        let head = head_b3_layout(8, vec![0; 256]).unwrap();
        let source = layer
            .norms
            .iter()
            .find(|g| g.site == NormSite::N15N16)
            .unwrap()
            .need(NCol::EBlk)
            .unwrap();
        let GridSrc::Atom(dest, off) = head.casts[3].grid else {
            panic!("canonical H6 grid must be committed");
        };
        let part = H6Part::Exponent;
        let home = [17u64, 31, 57, 87].map(B::from);
        for exponents in [[-19, -7], [-19, 0], [0, 0]] {
            let grid: Vec<_> = (0..256).flat_map(|_| exponents).collect();
            let mut opening = h6_opening(
                part,
                &[1; 32],
                &[2; 32],
                &[[3; 32], [4; 32]],
                &[[5; 32], [6; 32], [7; 32]],
                E::zero(),
            )
            .unwrap();
            opening.value = exponent_value(&grid, &head, &opening, &home).unwrap();
            let (layer_claim, head_claim) = exponent_claims(&layer, &head, &opening).unwrap();
            let source_words = exponents.map(|e| embed_i128(i128::from(e)));
            let dest_words = grid
                .iter()
                .map(|&e| embed_i128(i128::from(e) - i128::from(off)))
                .collect();
            let mut cells = CellRegions::default();
            cells.0.extend([
                (source.oracle, source.offset, source_words.to_vec()),
                (
                    source.oracle,
                    part.layer_home(&layer).unwrap(),
                    home.to_vec(),
                ),
                (dest.oracle, dest.offset, dest_words),
                (dest.oracle, part.head_home(), home.to_vec()),
            ]);
            assert!(check_rows(&cells, &[layer_claim, head_claim]).is_some());
        }
    }
}
