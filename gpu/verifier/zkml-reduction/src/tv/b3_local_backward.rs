//! Exact links between backward proof arms in the same Nano layer opening.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site};

use super::b3_vjp_fracs::E4M3_FRAC;
use super::deg5_zc::AtomSpec;
use super::f8_contract::{B3_RECIPROCAL_RMS_FRAC, N_Q_HEADS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{
    CastSite, Grid, LayerBwdLayout, LayerCastLayout, LegLayout, NCol, NormGroupLayout, NormSite,
};

const ROW_BLOCK_LOG: u32 = 1;
const MLP_WIDE_LOG: u32 = 18;
const TOKEN_LOG: u32 = 8;
const HEAD_LOG: u32 = N_Q_HEADS.ilog2();
const HEAD_DIM_LOG: u32 = 6;
const MODEL_LOG: u32 = HEAD_LOG + HEAD_DIM_LOG;
const ATTENTION_SCORE_ADJOINT_SHIFT: i128 = -27;
const CAST_TRANSPOSES: [(CastSite, CastSite); 8] = [
    (CastSite::L1, CastSite::L2),
    (CastSite::L3, CastSite::L4),
    (CastSite::L5, CastSite::L6),
    (CastSite::L8, CastSite::L9),
    (CastSite::L14, CastSite::L15),
    (CastSite::L16, CastSite::L17),
    (CastSite::L18, CastSite::L19),
    (CastSite::L20, CastSite::L21),
];

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano backward layer operands: {}", why.into()),
    }
}

fn group(layout: &LayerBwdLayout, site: NormSite) -> Result<&NormGroupLayout, Refused> {
    layout
        .norms
        .iter()
        .find(|group| {
            group.site == site
                && group.legs.len() == 1
                && group.shape.nb == ROW_BLOCK_LOG
                && group.shape.k() == MLP_WIDE_LOG as usize
        })
        .ok_or_else(|| refuse(format!("missing canonical {site:?} group")))
}

fn term(atom: AtomSpec, point: &[E], coef: E) -> Result<LinTerm<E>, Refused> {
    if atom.oracle != ORACLE_LAYER_MAIN || atom.log_size as usize != point.len() {
        return Err(refuse("normalizer opening is outside its layer shape"));
    }
    Ok(LinTerm {
        oracle: atom.oracle,
        offset: atom.offset,
        log_size: atom.log_size,
        point: point.to_vec(),
        coef,
    })
}

/// N1b multiplies the normalized N1 integer gradient by the forward up
/// mantissa. Bind the gradient, block nonzero flag and shifted exponent to
/// their N1 producers in one opening of the already committed layer.
pub fn n1_to_n1b_claim(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
    up_frac: u32,
) -> Result<LinClaim<E>, Refused> {
    let n1 = group(layout, NormSite::N1)?;
    let b = &group(layout, NormSite::N1b)?.legs[0];
    let produced_q = n1.legs[0]
        .cols
        .iter()
        .find_map(|&(column, atom)| (column == NCol::Q).then_some(atom))
        .ok_or_else(|| refuse("missing N1 integer quotient"))?;
    let [(1, factors)] = b.n.as_slice() else {
        return Err(refuse("unexpected N1b multiplication"));
    };
    let [gh, up] = factors.as_slice() else {
        return Err(refuse("unexpected N1b operands"));
    };
    if b.up != Some(*up) || up == gh {
        return Err(refuse("missing independent N1b up operand"));
    }
    let nz = n1.need(NCol::BlkNz).map_err(refuse)?;
    let exp = n1.need(NCol::EBlk).map_err(refuse)?;

    let mut fs = Blake3Chain::new(b"tv/b3/n1-to-n1b/v1", MODE_H1K3E, FIELD_GF3, layer_chain);
    fs.absorb(
        Tag::new(b"n1-to-n1b/layer"),
        &layout.map.layer.to_le_bytes(),
    );
    fs.absorb(Tag::new(b"n1-to-n1b/up-frac"), &up_frac.to_le_bytes());
    let words: Vec<E> = challenges(&mut fs, Tag::new(b"n1-to-n1b/words"), MLP_WIDE_LOG as usize);
    let meta: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"n1-to-n1b/block"),
        ROW_BLOCK_LOG as usize,
    );
    let nz_weight = E::challenge(&mut fs, Tag::new(b"n1-to-n1b/nonzero"));
    let exp_weight = E::challenge(&mut fs, Tag::new(b"n1-to-n1b/exponent"));
    if nz_weight.is_zero() || exp_weight.is_zero() {
        return Err(refuse("zero metadata coefficient"));
    }
    let terms = vec![
        term(produced_q, &words, E::one())?,
        term(*gh, &words, -E::one())?,
        term(nz, &meta, nz_weight)?,
        term(b.rnz, &meta, -nz_weight)?,
        term(exp, &meta, exp_weight)?,
        term(b.e_in.0, &meta, -exp_weight)?,
    ];
    // The N1b trace stores its input exponent after subtracting the
    // layout's affine offset. Multiplication by the up mantissa then
    // shifts the N1 value scale by -up_frac.
    let shift = i128::from(up_frac) + i128::from(b.e_in.1);
    let value = exp_weight * lift(embed_i128(shift));
    Ok(LinClaim { terms, value }.canonical())
}

/// These cast pairs read the same signed gradient words. The transposed
/// casts tile the token axis, so compare grid values at independently
/// drawn feature and low token coordinates, holding only the token block
/// and any explicitly stacked head coordinate in common.
pub fn cast_transpose_claims(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
) -> Result<Vec<LinClaim<E>>, Refused> {
    CAST_TRANSPOSES
        .iter()
        .map(|&(a, b)| cast_transpose_claim(layout, layer_chain, a, b))
        .collect()
}

fn cast_transpose_claim(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
    a_site: CastSite,
    b_site: CastSite,
) -> Result<LinClaim<E>, Refused> {
    let (a, b) = (cast(layout, a_site)?, cast(layout, b_site)?);
    let features = a.shape.n_c + a.shape.bk;
    let stacked = u32::from(matches!(a_site, CastSite::L10 | CastSite::L14)) * HEAD_LOG;
    if (a.shape.rbits, b.shape.rbits, b.shape.n_c, b.shape.bk)
        != (
            TOKEN_LOG + stacked,
            features + stacked,
            TOKEN_LOG - ROW_BLOCK_LOG,
            ROW_BLOCK_LOG,
        )
    {
        return Err(refuse(format!(
            "cast transpose geometry {a_site:?} to {b_site:?}"
        )));
    }
    let (Grid::Atom(a_grid, a_offset), Grid::Atom(b_grid, b_offset)) = (a.grid, b.grid) else {
        return Err(refuse("missing cast transpose grid"));
    };
    let mut fs = Blake3Chain::new(
        b"tv/b3/local-cast-transpose/v1",
        MODE_H1K3E,
        FIELD_GF3,
        layer_chain,
    );
    fs.absorb(
        Tag::new(b"local-cast-transpose/layer"),
        &layout.map.layer.to_le_bytes(),
    );
    fs.absorb(
        Tag::new(b"local-cast-transpose/site"),
        &a_site.id().to_le_bytes(),
    );
    let feature: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/feature"),
        features as usize,
    );
    let token: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/token"),
        TOKEN_LOG as usize,
    );
    let heads: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/head"),
        stacked as usize,
    );
    let a_point: Vec<_> = feature
        .iter()
        .chain(&token)
        .chain(&heads)
        .copied()
        .collect();
    let b_point: Vec<_> = token
        .iter()
        .chain(&feature)
        .chain(&heads)
        .copied()
        .collect();

    let low_tokens: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/row-in-block"),
        (TOKEN_LOG - ROW_BLOCK_LOG) as usize,
    );
    let a_tile: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/feature-tile"),
        a.shape.bk as usize,
    );
    let b_row: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/feature-row"),
        features as usize,
    );
    let block: Vec<E> = challenges(
        &mut fs,
        Tag::new(b"local-cast-transpose/token-block"),
        ROW_BLOCK_LOG as usize,
    );
    let a_grid_point: Vec<_> = a_tile
        .iter()
        .chain(&low_tokens)
        .chain(&block)
        .chain(&heads)
        .copied()
        .collect();
    let b_grid_point: Vec<_> = block.iter().chain(&b_row).chain(&heads).copied().collect();
    let weight = E::challenge(&mut fs, Tag::new(b"local-cast-transpose/grid-weight"));
    if weight.is_zero() {
        return Err(refuse("zero cast transpose grid coefficient"));
    }
    let terms = vec![
        term(a.w, &a_point, E::one())?,
        term(b.w, &b_point, -E::one())?,
        term(a_grid, &a_grid_point, weight)?,
        term(b_grid, &b_grid_point, -weight)?,
    ];
    let value = weight * lift(embed_i128(i128::from(b_offset) - i128::from(a_offset)));
    Ok(LinClaim { terms, value }.canonical())
}

fn cast(layout: &LayerBwdLayout, site: CastSite) -> Result<&LayerCastLayout, Refused> {
    layout
        .casts
        .iter()
        .find(|c| c.site == site)
        .ok_or_else(|| refuse(format!("missing cast {site:?}")))
}

fn local_norm(layout: &LayerBwdLayout, site: NormSite) -> Result<&NormGroupLayout, Refused> {
    layout
        .norms
        .iter()
        .find(|n| n.site == site && n.shape.nb == ROW_BLOCK_LOG)
        .ok_or_else(|| refuse(format!("missing token-block normalizer {site:?}")))
}

fn quotient(leg: &LegLayout) -> Result<AtomSpec, Refused> {
    leg.cols
        .iter()
        .find_map(|&(col, atom)| (col == NCol::Q).then_some(atom))
        .ok_or_else(|| refuse("missing committed quotient"))
}

fn leg_input(leg: &LegLayout) -> Result<AtomSpec, Refused> {
    match leg.n.as_slice() {
        [(1, factors)] if factors.len() == 1 => Ok(factors[0]),
        _ => Err(refuse("unexpected linear leg input")),
    }
}

fn grid(cast: &LayerCastLayout) -> Result<(AtomSpec, i64), Refused> {
    match cast.grid {
        Grid::Atom(atom, offset) => Ok((atom, offset)),
        _ => Err(refuse("missing committed cast grid")),
    }
}

fn local_chain(layer_chain: &[u8; 32], domain: &'static [u8]) -> Blake3Chain {
    Blake3Chain::new(domain, MODE_H1K3E, FIELD_GF3, layer_chain)
}

fn point(chain: &mut Blake3Chain, tag: &'static [u8], bits: u32) -> Vec<E> {
    challenges(chain, Tag::new(tag), bits as usize)
}

fn join_points(parts: &[&[E]]) -> Vec<E> {
    parts
        .iter()
        .flat_map(|point| point.iter().copied())
        .collect()
}

/// Match a row-major cast use of a token-block exponent, holding only the
/// token block in common. The other grid coordinates are independent, which
/// also checks the broadcast across tiles, rows in the block and query heads.
fn cast_grid_terms(
    chain: &mut Blake3Chain,
    producer: &NormGroupLayout,
    consumer: &LayerCastLayout,
    shift: i128,
    coef: E,
) -> Result<([LinTerm<E>; 2], E), Refused> {
    let (grid, offset) = grid(consumer)?;
    let n = grid.log_size;
    let heads = consumer
        .shape
        .rbits
        .checked_sub(TOKEN_LOG)
        .filter(|&h| h == 0 || h == HEAD_LOG)
        .ok_or_else(|| refuse("cast grid is off the Nano token axis"))?;
    if n != consumer.shape.bk + TOKEN_LOG + heads {
        return Err(refuse("cast grid does not have the canonical axes"));
    }
    let tile = point(chain, b"grid/tile-and-row", n - heads - ROW_BLOCK_LOG);
    let block = point(chain, b"grid/token-block", ROW_BLOCK_LOG);
    let head = point(chain, b"grid/head", heads);
    let eblk = producer.need(NCol::EBlk).map_err(refuse)?;
    Ok((
        [
            term(eblk, &block, coef)?,
            term(grid, &join_points(&[&tile, &block, &head]), -coef)?,
        ],
        coef * lift(embed_i128(i128::from(offset) - shift)),
    ))
}

pub(super) fn cast_grid_claim(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
    from: NormSite,
    to: CastSite,
    shift: i128,
) -> Result<LinClaim<E>, Refused> {
    let mut chain = local_chain(layer_chain, b"tv/b3/local-adjoint-cast-grid/v1");
    chain.absorb(Tag::new(b"grid/consumer"), &to.id().to_le_bytes());
    let (terms, value) = cast_grid_terms(
        &mut chain,
        local_norm(layout, from)?,
        cast(layout, to)?,
        shift,
        E::one(),
    )?;
    Ok(LinClaim {
        terms: terms.into(),
        value,
    }
    .canonical())
}

fn norm_to_cast(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
    from: NormSite,
    to: CastSite,
) -> Result<LinClaim<E>, Refused> {
    let norm = local_norm(layout, from)?;
    let cast = cast(layout, to)?;
    let mut chain = local_chain(layer_chain, b"tv/b3/local-adjoint-norm-cast/v1");
    chain.absorb(Tag::new(b"norm-cast/consumer"), &to.id().to_le_bytes());
    let token_inner = point(
        &mut chain,
        b"norm-cast/token-inner",
        TOKEN_LOG - ROW_BLOCK_LOG,
    );
    let block = point(&mut chain, b"norm-cast/block", ROW_BLOCK_LOG);
    let feature = point(
        &mut chain,
        b"norm-cast/feature",
        if from == NormSite::N4N5 {
            MODEL_LOG
        } else {
            HEAD_DIM_LOG
        },
    );
    let mut terms = Vec::new();
    let consumer = match from {
        NormSite::N4N5 => {
            let q = norm
                .legs
                .get(1)
                .and_then(|leg| leg.q_out)
                .ok_or_else(|| refuse("missing N4+N5 quotient sum"))?;
            let p = join_points(&[&feature, &token_inner, &block]);
            terms.push(term(q, &p, E::one())?);
            p
        }
        NormSite::N6 => {
            let head = point(&mut chain, b"norm-cast/head", HEAD_LOG);
            let q = quotient(&norm.legs[0])?;
            // N6 uses [token, head, channel], L10 uses [head, token, channel].
            terms.push(term(
                q,
                &join_points(&[&feature, &head, &token_inner, &block]),
                E::one(),
            )?);
            join_points(&[&feature, &token_inner, &block, &head])
        }
        NormSite::N11 => {
            let q = quotient(&norm.legs[0])?;
            // N11 packs [token block, head, token in block, channel]. The
            // sole KV head receives the sum of the four Q-head quotients.
            for h in 0..N_Q_HEADS {
                let head: Vec<_> = (0..HEAD_LOG)
                    .map(|i| E::from(((h >> i) & 1) as u64))
                    .collect();
                terms.push(term(
                    q,
                    &join_points(&[&feature, &token_inner, &head, &block]),
                    E::one(),
                )?);
            }
            join_points(&[&feature, &token_inner, &block])
        }
        _ => return Err(refuse("unknown normalizer-to-cast relation")),
    };
    terms.push(term(cast.w, &consumer, -E::one())?);
    let coef = E::challenge(&mut chain, Tag::new(b"norm-cast/grid-coefficient"));
    if coef.is_zero() {
        return Err(refuse("zero norm-to-cast grid coefficient"));
    }
    let (grid_terms, value) = cast_grid_terms(&mut chain, norm, cast, 0, coef)?;
    terms.extend(grid_terms);
    Ok(LinClaim { terms, value }.canonical())
}

/// Authenticate the inputs to local residual additions, and the VJP
/// metadata. The masked step handoffs authenticate the N5 activity flag in the operand archive.
fn residual_and_vjp_claims(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
) -> Result<[LinClaim<E>; 4], Refused> {
    let gattn = local_norm(layout, NormSite::N4N5)?;
    let bottom = local_norm(layout, NormSite::N15N16)?;
    let gout = cast(layout, CastSite::L1)?;
    let (gout_grid, gout_grid_offset) = grid(gout)?;
    let mut chain = local_chain(layer_chain, b"tv/b3/local-adjoint-residual/v1");
    let n5 = &gattn.legs[1];
    let n16 = &bottom.legs[1];
    let point5 = point(&mut chain, b"residual/n5-words", TOKEN_LOG + MODEL_LOG);
    let point16 = point(&mut chain, b"residual/n16-words", TOKEN_LOG + MODEL_LOG);
    let block5 = point(&mut chain, b"residual/n5-block", ROW_BLOCK_LOG);
    let block16 = point(&mut chain, b"residual/n16-block", ROW_BLOCK_LOG);
    let low_grid = point(
        &mut chain,
        b"residual/n5-tile-and-row",
        gout_grid.log_size - ROW_BLOCK_LOG,
    );
    let beta5 = E::challenge(&mut chain, Tag::new(b"residual/n5-exponent"));
    let beta16 = E::challenge(&mut chain, Tag::new(b"residual/n16-exponent"));
    let gamma16 = E::challenge(&mut chain, Tag::new(b"residual/n16-activity"));
    if [beta5, beta16, gamma16].iter().any(Zero::is_zero) {
        return Err(refuse("zero residual metadata coefficient"));
    }
    let n5_claim = LinClaim {
        terms: vec![
            term(gout.w, &point5, E::one())?,
            term(leg_input(n5)?, &point5, -E::one())?,
            term(gout_grid, &join_points(&[&low_grid, &block5]), beta5)?,
            term(n5.e_in.0, &block5, -beta5)?,
        ],
        value: beta5
            * lift(embed_i128(
                i128::from(n5.e_in.1) - i128::from(gout_grid_offset),
            )),
    }
    .canonical();
    let n16_claim = LinClaim {
        terms: vec![
            term(
                n5.q_out
                    .ok_or_else(|| refuse("missing N4+N5 quotient sum"))?,
                &point16,
                E::one(),
            )?,
            term(leg_input(n16)?, &point16, -E::one())?,
            term(gattn.need(NCol::EBlk).map_err(refuse)?, &block16, beta16)?,
            term(n16.e_in.0, &block16, -beta16)?,
            term(gattn.need(NCol::BlkNz).map_err(refuse)?, &block16, gamma16)?,
            term(n16.rnz, &block16, -gamma16)?,
        ],
        value: beta16 * lift(embed_i128(i128::from(n16.e_in.1))),
    }
    .canonical();
    let mut vjp_meta = |producer: NormSite, input: &LegLayout| {
        let source = local_norm(layout, producer)?;
        let block = point(&mut chain, b"residual/vjp-block", ROW_BLOCK_LOG);
        let low = point(
            &mut chain,
            b"residual/vjp-row-in-block",
            TOKEN_LOG - ROW_BLOCK_LOG,
        );
        let row = join_points(&[&low, &block]);
        let beta = E::challenge(&mut chain, Tag::new(b"residual/vjp-activity"));
        if beta.is_zero() {
            return Err(refuse("zero VJP metadata coefficient"));
        }
        let shift = i128::from(B3_RECIPROCAL_RMS_FRAC) + i128::from(input.e_in.1);
        Ok(LinClaim {
            terms: vec![
                term(source.need(NCol::EBlk).map_err(refuse)?, &block, E::one())?,
                term(input.e_in.0, &row, -E::one())?,
                term(source.need(NCol::BlkNz).map_err(refuse)?, &block, beta)?,
                term(input.rnz, &row, -beta)?,
            ],
            value: lift(embed_i128(shift)),
        }
        .canonical())
    };
    Ok([
        n5_claim,
        n16_claim,
        vjp_meta(NormSite::N2N3, &gattn.legs[0])?,
        vjp_meta(NormSite::N12N14, &bottom.legs[0])?,
    ])
}

/// Same-commitment adjoint dependencies for the extended Nano layer proof.
pub fn local_adjoint_claims(
    layout: &LayerBwdLayout,
    layer_chain: &[u8; 32],
) -> Result<Vec<LinClaim<E>>, Refused> {
    use CastSite::*;
    use NormSite::*;
    let mut claims = vec![
        norm_to_cast(layout, layer_chain, N4N5, L8)?,
        norm_to_cast(layout, layer_chain, N6, L10)?,
        cast_transpose_claim(layout, layer_chain, L10, L11)?,
        norm_to_cast(layout, layer_chain, N11, L20)?,
        cast_grid_claim(layout, layer_chain, N1b, L3, -i128::from(E4M3_FRAC))?,
        cast_grid_claim(layout, layer_chain, N1, L5, -i128::from(E4M3_FRAC))?,
        cast_grid_claim(layout, layer_chain, N7, L14, ATTENTION_SCORE_ADJOINT_SHIFT)?,
    ];
    claims.extend(residual_and_vjp_claims(layout, layer_chain)?);
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::B;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;
    use std::collections::BTreeMap;

    #[test]
    fn n1_to_n1b_opening_uses_real_column_layout_and_scale() {
        let layout = layers_b3_layout_ops(5, &[1; 1024], [8, 9]).unwrap();
        let from = group(&layout, NormSite::N1).unwrap();
        let to = &group(&layout, NormSite::N1b).unwrap().legs[0];
        let q = from.legs[0]
            .cols
            .iter()
            .find(|&&(id, _)| id == NCol::Q)
            .unwrap()
            .1;
        let gh = to.n[0].1[0];
        let nz = from.need(NCol::BlkNz).unwrap();
        let e = from.need(NCol::EBlk).unwrap();
        let up_frac = 23;
        let words: Vec<_> = (0..1 << MLP_WIDE_LOG)
            .map(|i| {
                embed_i128(if i < 1 << (MLP_WIDE_LOG - ROW_BLOCK_LOG) {
                    (i * 17 % 4093) as i128 - 1949
                } else {
                    0
                })
            })
            .collect();
        let block_exp = [11, 0];
        let live = [1, 0];
        let block_input = block_exp.map(|x| x - i128::from(up_frac) - i128::from(to.e_in.1));
        let rows = CellRegions(vec![
            (ORACLE_LAYER_MAIN, q.offset, words.clone()),
            (ORACLE_LAYER_MAIN, gh.offset, words),
            (ORACLE_LAYER_MAIN, nz.offset, live.map(embed_i128).to_vec()),
            (
                ORACLE_LAYER_MAIN,
                to.rnz.offset,
                live.map(embed_i128).to_vec(),
            ),
            (
                ORACLE_LAYER_MAIN,
                e.offset,
                block_exp.map(embed_i128).to_vec(),
            ),
            (
                ORACLE_LAYER_MAIN,
                to.e_in.0.offset,
                block_input.map(embed_i128).to_vec(),
            ),
        ]);
        let claim = n1_to_n1b_claim(&layout, &[11; 32], up_frac).unwrap();
        assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
        assert!(check_rows(&rows, &[claim]).is_some());
    }

    #[test]
    fn paired_layer_casts_share_words_and_token_block_scales() {
        let layout = layers_b3_layout_ops(1, &[1; 1024], [9, 9]).unwrap();
        for (a_site, b_site) in CAST_TRANSPOSES {
            let find = |site| layout.casts.iter().find(|c| c.site == site).unwrap();
            let (a, b) = (find(a_site), find(b_site));
            let cols = 1usize << (a.shape.n_c + a.shape.bk);
            let rows = 1usize << TOKEN_LOG;
            let heads = (1 << a.shape.rbits) / rows;
            let mut a_words = Vec::with_capacity(heads * rows * cols);
            let mut b_words = vec![embed_i128(0); heads * rows * cols];
            let mut scales_a = Vec::new();
            let mut scales_b = Vec::new();
            let (Grid::Atom(ga, a_offset), Grid::Atom(gb, b_offset)) = (a.grid, b.grid) else {
                panic!("missing grids");
            };
            for h in 0..heads {
                let e = |block| (h * 11 + block * 3) as i128 - 19;
                for row in 0..rows {
                    for col in 0..cols {
                        let word = embed_i128((h * 193 + row * 31 + col * 17) as i128 - 3912);
                        a_words.push(word);
                        b_words[(h * cols + col) * rows + row] = word;
                    }
                    let block = row >> (TOKEN_LOG - ROW_BLOCK_LOG);
                    scales_a.extend(std::iter::repeat_n(
                        embed_i128(e(block) - i128::from(a_offset)),
                        1 << a.shape.bk,
                    ));
                }
                for _ in 0..cols {
                    scales_b.extend(
                        (0..1 << ROW_BLOCK_LOG)
                            .map(|block| embed_i128(e(block) - i128::from(b_offset))),
                    );
                }
            }
            assert_eq!(scales_a.len(), 1 << ga.log_size);
            assert_eq!(scales_b.len(), 1 << gb.log_size);
            let cells = CellRegions(vec![
                (ORACLE_LAYER_MAIN, a.w.offset, a_words),
                (ORACLE_LAYER_MAIN, b.w.offset, b_words),
                (ORACLE_LAYER_MAIN, ga.offset, scales_a),
                (ORACLE_LAYER_MAIN, gb.offset, scales_b),
            ]);
            let claim = cast_transpose_claim(&layout, &[14; 32], a_site, b_site).unwrap();
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
            assert!(
                check_rows(&cells, &[claim]).is_some(),
                "{a_site:?} to {b_site:?}"
            );
        }
    }

    #[test]
    fn local_adjoint_claims_follow_real_layer_axes_and_grid_shifts() {
        use CastSite::*;
        use NormSite::*;
        let layout = layers_b3_layout_ops(4, &[1; 1024], [9, 9]).unwrap();
        let mut cols = BTreeMap::<u64, Vec<B>>::new();
        let mut put = |a: AtomSpec, words: Vec<i128>| {
            assert_eq!(words.len(), 1 << a.log_size);
            let words: Vec<_> = words.into_iter().map(embed_i128).collect();
            if let Some(prior) = cols.insert(a.offset, words.clone()) {
                assert_eq!(prior, words);
            }
        };
        let grid_words = |site: CastSite, exponent: [i128; 2], shift: i128, transposed: bool| {
            let c = cast(&layout, site).unwrap();
            let (g, offset) = grid(c).unwrap();
            let words = (0..1usize << g.log_size)
                .map(|i| {
                    let block = if transposed {
                        i % 2
                    } else {
                        ((i >> c.shape.bk) / 128) % 2
                    };
                    exponent[block] + shift - i128::from(offset)
                })
                .collect();
            (g, words)
        };
        let model_q: Vec<i128> = (0..256 * 256)
            .map(|i| (i as i128 * 71 % 20031) - 8089)
            .collect();
        let gout_q: Vec<i128> = (0..256 * 256)
            .map(|i| (i as i128 * 11 % 20013) - 9214)
            .collect();
        let norm4 = local_norm(&layout, N4N5).unwrap();
        let norm15 = local_norm(&layout, N15N16).unwrap();
        let n5 = &norm4.legs[1];
        let n16 = &norm15.legs[1];
        let (gout_e, attn_e) = ([-17, 13], [-15, 0]);
        let vjp_input = [
            (N2N3, [-23, 0], [1, 0], &norm4.legs[0]),
            (N12N14, [-21, 13], [1, 1], &norm15.legs[0]),
        ];
        put(cast(&layout, L1).unwrap().w, gout_q.clone());
        put(leg_input(n5).unwrap(), gout_q);
        put(
            n5.e_in.0,
            gout_e.map(|e| e - i128::from(n5.e_in.1)).to_vec(),
        );
        let (a, words) = grid_words(L1, gout_e, 0, false);
        put(a, words);
        put(n5.q_out.unwrap(), model_q.clone());
        put(cast(&layout, L8).unwrap().w, model_q.clone());
        put(leg_input(n16).unwrap(), model_q);
        put(norm4.need(NCol::EBlk).unwrap(), attn_e.to_vec());
        put(norm4.need(NCol::BlkNz).unwrap(), vec![1, 0]);
        put(
            n16.e_in.0,
            attn_e.map(|e| e - i128::from(n16.e_in.1)).to_vec(),
        );
        put(n16.rnz, vec![1, 0]);
        let (a, words) = grid_words(L8, attn_e, 0, false);
        put(a, words);

        for (source, e, active, dest) in vjp_input {
            let producer = local_norm(&layout, source).unwrap();
            put(producer.need(NCol::EBlk).unwrap(), e.to_vec());
            put(producer.need(NCol::BlkNz).unwrap(), active.to_vec());
            put(
                dest.e_in.0,
                e.into_iter()
                    .flat_map(|n| {
                        std::iter::repeat_n(
                            n - i128::from(B3_RECIPROCAL_RMS_FRAC) - i128::from(dest.e_in.1),
                            128,
                        )
                    })
                    .collect(),
            );
            put(
                dest.rnz,
                active
                    .into_iter()
                    .flat_map(|x| std::iter::repeat_n(x, 128))
                    .collect(),
            );
        }
        for (norm, c, e, shift) in [
            (N1b, L3, [-14, 2], -9),
            (N1, L5, [-9, 7], -9),
            (N7, L14, [-20, 1], -27),
        ] {
            put(
                local_norm(&layout, norm).unwrap().need(NCol::EBlk).unwrap(),
                e.to_vec(),
            );
            let (a, words) = grid_words(c, e, shift, false);
            put(a, words);
        }

        let n6 = local_norm(&layout, N6).unwrap();
        let n11 = local_norm(&layout, N11).unwrap();
        let weight = |h: usize, t: usize, c: usize| (h * 11 + t * 71 + c * 91) as i128 - 971;
        let head_words: Vec<_> = (0..256 * 256)
            .map(|i| weight(i / 64 % 4, i / 256, i % 64))
            .collect();
        put(quotient(&n6.legs[0]).unwrap(), head_words);
        put(
            cast(&layout, L10).unwrap().w,
            (0..4 * 256 * 64)
                .map(|i| weight(i / (256 * 64), i / 64 % 256, i % 64))
                .collect(),
        );
        put(
            cast(&layout, L11).unwrap().w,
            (0..4 * 256 * 64)
                .map(|i| weight(i / (256 * 64), i % 256, i / 256 % 64))
                .collect(),
        );
        let e6 = [-12, 29];
        put(n6.need(NCol::EBlk).unwrap(), e6.to_vec());
        let (a, words) = grid_words(L10, e6, 0, false);
        put(a, words);
        let (a, words) = grid_words(L11, e6, 0, true);
        put(a, words);
        put(
            quotient(&n11.legs[0]).unwrap(),
            (0..4 * 256 * 64)
                .map(|i| {
                    weight(
                        i / (128 * 64) % 4,
                        (i / (4 * 128 * 64)) * 128 + i / 64 % 128,
                        i % 64,
                    )
                })
                .collect(),
        );
        put(
            cast(&layout, L20).unwrap().w,
            (0..256 * 64)
                .map(|i| (0..4).map(|h| weight(h, i / 64, i % 64)).sum())
                .collect(),
        );
        let e11 = [-8, 4];
        put(n11.need(NCol::EBlk).unwrap(), e11.to_vec());
        let (a, words) = grid_words(L20, e11, 0, false);
        put(a, words);

        let regions = CellRegions(
            cols.into_iter()
                .map(|(offset, words)| (ORACLE_LAYER_MAIN, offset, words))
                .collect(),
        );
        for (i, claim) in local_adjoint_claims(&layout, &[17; 32])
            .unwrap()
            .into_iter()
            .enumerate()
        {
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
            assert!(
                check_rows(&regions, &[claim]).is_some(),
                "local adjoint claim {i}"
            );
        }
    }
}
