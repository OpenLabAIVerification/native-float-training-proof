//! Bind H6's signed integer input to the output of layer 0's last normalizer.

use ark_ff::{One, Zero};

use crate::fasr_next::field::{B, embed_i128};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gemm_ver::home_value;
use super::b3_gradient_bridge::{SCATTER_CHANNEL_LOG, SCATTER_TOKEN_LOG};
use super::b3_h6_handoff::{H6_INTEGER_LOG, H6Opening, H6Part, refuse};
use super::deg5_zc::{AtomSpec, eq_table};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::head_bwd_oracle::{HEAD_DATA_CEIL, HeadArm, HeadInput, OHeadBwdLayout, ORACLE_HEAD_BWD};
use super::layer_bwd_oracle::{LayerBwdLayout, NormSite};

const INTEGER_CELLS: usize = 1 << H6_INTEGER_LOG;
const _: () = assert!(H6_INTEGER_LOG == SCATTER_CHANNEL_LOG + SCATTER_TOKEN_LOG);

fn check_opening(opening: &H6Opening) -> Result<(), Refused> {
    if opening.point.len() != H6_INTEGER_LOG || opening.lambda.is_zero() {
        return Err(refuse(V4Site::Input, "invalid H6 integer opening"));
    }
    Ok(())
}

fn check_column(column: AtomSpec, oracle: u32, data_end: u64) -> Result<(), Refused> {
    let width = INTEGER_CELLS as u64;
    if column.oracle != oracle
        || column.log_size as usize != H6_INTEGER_LOG
        || column.offset % width != 0
        || column
            .offset
            .checked_add(width)
            .is_none_or(|end| end > data_end)
    {
        return Err(refuse(V4Site::Shape, "invalid H6 integer column"));
    }
    Ok(())
}

/// Build the layer-0 and head openings, in that order. Low coordinates are
/// channels in the source and tokens in the head's transposed copy.
pub fn integer_claims(
    layer: &LayerBwdLayout,
    head: &OHeadBwdLayout,
    opening: &H6Opening,
) -> Result<(LinClaim<E>, LinClaim<E>), Refused> {
    check_opening(opening)?;
    let part = H6Part::Integer;
    let layer_home = part.layer_home(layer)?;
    let source = layer
        .norms
        .iter()
        .find(|norm| {
            norm.site == NormSite::N15N16
                && (norm.shape.nb + norm.shape.rib) as usize == SCATTER_TOKEN_LOG
                && norm.shape.nj as usize == SCATTER_CHANNEL_LOG
        })
        .and_then(|norm| norm.legs.get(1))
        .and_then(|leg| leg.q_out)
        .ok_or_else(|| refuse(V4Site::Shape, "missing layer-0 N15+N16 q_out"))?;
    check_column(source, ORACLE_LAYER_MAIN, layer.map.plan.data_cap)?;

    let target = head
        .map
        .input_spec(HeadInput::CastW(HeadArm::H6))
        .ok_or_else(|| refuse(V4Site::Shape, "missing H6 integer input"))?;
    check_column(target, ORACLE_HEAD_BWD, HEAD_DATA_CEIL)?;
    let h6_index = HeadArm::CASTS.len() - 1;
    if head.casts.get(h6_index).is_none_or(|cast| {
        cast.w != target
            || cast.w_read != Default::default()
            || (cast.shape.n_c + cast.shape.bk) as usize != SCATTER_TOKEN_LOG
            || cast.shape.rbits as usize != SCATTER_CHANNEL_LOG
    }) || head.inputs.cast_w[h6_index] != target
    {
        return Err(refuse(
            V4Site::Shape,
            "H6 does not read its raw integer input",
        ));
    }

    let claim = |column: AtomSpec, point: Vec<E>, home| -> Result<LinClaim<E>, Refused> {
        let data = LinTerm {
            oracle: column.oracle,
            offset: column.offset,
            log_size: column.log_size,
            point,
            coef: E::one(),
        };
        Ok(LinClaim {
            terms: vec![data, home_term(column.oracle, home, opening.lambda)?],
            value: opening.value,
        }
        .canonical())
    };
    let (tokens, channels) = opening.point.split_at(SCATTER_TOKEN_LOG);
    let layer_point = channels.iter().chain(tokens).copied().collect();
    Ok((
        claim(source, layer_point, layer_home)?,
        claim(target, opening.point.clone(), part.head_home())?,
    ))
}

/// Evaluate the prover's H6 words while keeping the published scalar masked.
pub fn integer_value(words: &[i64], opening: &H6Opening, home: &[B; 4]) -> Result<E, Refused> {
    check_opening(opening)?;
    if words.len() != INTEGER_CELLS {
        return Err(refuse(V4Site::Shape, "invalid H6 integer witness length"));
    }
    let value = words
        .iter()
        .zip(eq_table(&opening.point))
        .fold(E::zero(), |acc, (&word, weight)| {
            acc + weight * lift(embed_i128(i128::from(word)))
        });
    Ok(value + opening.lambda * home_value(home))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::msc::eval_term;
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::b3_h6_handoff::h6_opening;
    use crate::tv::layer_bwd_oracle::LayerBwdMap;
    use crate::tv::m1_bwd_chain::{
        head_b3::head_b3_layout,
        layers_b3::{LAYERS_B3_THREE_LIMB, layers_b3_layout},
    };

    #[test]
    fn h6_integer_openings_agree_on_signed_transpose() {
        let map = LayerBwdMap::nano(0, LAYERS_B3_THREE_LIMB, 8).unwrap();
        let rows = map.shapes.div.map_or(0, |div| 1 << div.row_bits);
        let layer = layers_b3_layout(0, &vec![1; rows]).unwrap();
        let head = head_b3_layout(8, vec![0; 256]).unwrap();
        let token_count = 1 << SCATTER_TOKEN_LOG;
        let channel_count = 1 << SCATTER_CHANNEL_LOG;
        let word = |token: usize, channel: usize| {
            ((token * (token + 3) * 97 + channel * (token + 7) * 103 + channel * 13) % 4093) as i64
                - 2046
        };
        let layer_words: Vec<i64> = (0..token_count)
            .flat_map(|token| (0..channel_count).map(move |channel| word(token, channel)))
            .collect();
        let head_words: Vec<i64> = (0..channel_count)
            .flat_map(|channel| (0..token_count).map(move |token| word(token, channel)))
            .collect();
        assert_ne!(layer_words, head_words);
        let part = H6Part::Integer;
        let mut opening = h6_opening(
            part,
            &[11; 32],
            &[13; 32],
            &[[17; 32]; 2],
            &[[19; 32]; 3],
            E::zero(),
        )
        .unwrap();
        let mask = [41u64, 43, 47, 53].map(B::from);
        opening.value = integer_value(&head_words, &opening, &mask).unwrap();
        let (layer_claim, head_claim) = integer_claims(&layer, &head, &opening).unwrap();
        let signed_cells = |words: Vec<i64>| {
            words
                .into_iter()
                .map(|w| embed_i128(i128::from(w)))
                .collect()
        };
        let layer_q_out = layer.norms.last().unwrap().legs[1].q_out.unwrap();
        let head_q_in = head.inputs.cast_w[3];
        let cells = CellRegions(vec![
            (
                ORACLE_LAYER_MAIN,
                layer_q_out.offset,
                signed_cells(layer_words),
            ),
            (ORACLE_HEAD_BWD, head_q_in.offset, signed_cells(head_words)),
            (
                ORACLE_LAYER_MAIN,
                part.layer_home(&layer).unwrap(),
                mask.to_vec(),
            ),
            (ORACLE_HEAD_BWD, part.head_home(), mask.to_vec()),
        ]);
        for claim in [&layer_claim, &head_claim] {
            assert_eq!(claim.terms.len(), 2);
            let result: E = claim
                .terms
                .iter()
                .map(|term| eval_term(&cells, term).unwrap())
                .sum();
            assert_eq!(result, opening.value);
        }
    }
}
