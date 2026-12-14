//! Authenticate the exact-field B.2 derivative through B.3's checked
//! `(gate code, SiLU, SiLU')` lookup.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::bwd_layer::{BwdCol, bwd_col_slot};
use crate::skel::v4v::{Refused, V4Site};

use super::b3_forward_operands::{HOMES_PER_LAYER, b2_home, b3_home};
use super::b3_swiglu_products::{CODE_HOME, SILU_PRIME, WORD_LOG};
use super::f8_contract::{N_LAYERS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::LayerBwdLayout;

pub const DERIVATIVE_HOME: usize = CODE_HOME + 1;
const _: () = assert!(DERIVATIVE_HOME < HOMES_PER_LAYER);

pub struct DerivativeJoin {
    pub b2: LinClaim<E>,
    pub b3: LinClaim<E>,
}

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano B.2 SiLU derivative: {}", why.into()),
    }
}

/// Both columns are token-major `[256, 1024]` and contain the raw
/// Goldilocks encoding of the E4M3 derivative. The B.2 roots enter the
/// step transcript before this challenge. The B.3 roots are absorbed here.
pub fn derivative_join(
    step: &[u8; 32],
    br14: &[u8; 32],
    roots: &[[u8; 32]; 3],
    geo: &PeGeo,
    layout: &LayerBwdLayout,
    evaluate: impl FnOnce(&[E], E) -> Result<E, Refused>,
) -> Result<DerivativeJoin, Refused> {
    let layer = layout.map.layer;
    if !geo.nano || geo.layers as usize != N_LAYERS || layer as usize >= N_LAYERS {
        return Err(refuse("invalid layer geometry"));
    }
    let source = bwd_col_slot(geo, layer, BwdCol::BwdDsiluPrime).map_err(refuse)?;
    if source.log_size != WORD_LOG {
        return Err(refuse("wrong derivative shape"));
    }
    let mut fs = Blake3Chain::new(b"tv/b2/silu-prime/v1", MODE_H1K3E, FIELD_GF3, step);
    fs.absorb(Tag::new(b"b2-silu-prime/br14"), br14);
    for root in roots {
        fs.absorb(Tag::new(b"b2-silu-prime/root"), root);
    }
    fs.absorb(Tag::new(b"b2-silu-prime/layer"), &layer.to_le_bytes());
    let point: Vec<E> = challenges(&mut fs, Tag::new(b"b2-silu-prime/point"), WORD_LOG as usize);
    let mask = E::challenge(&mut fs, Tag::new(b"b2-silu-prime/mask"));
    if mask.is_zero() {
        return Err(refuse("degenerate masking challenge"));
    }
    let value = evaluate(&point, mask)?;
    let claim = |offset, home| -> Result<LinClaim<E>, Refused> {
        Ok(LinClaim {
            terms: vec![
                LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset,
                    log_size: WORD_LOG,
                    point: point.clone(),
                    coef: E::one(),
                },
                home_term(ORACLE_LAYER_MAIN, home, mask)?,
            ],
            value,
        }
        .canonical())
    };
    Ok(DerivativeJoin {
        b2: claim(source.offset, b2_home(DERIVATIVE_HOME))?,
        b3: claim(SILU_PRIME.offset, b3_home(layout, DERIVATIVE_HOME)?)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dyadic::Dyadic;
    use crate::fasr_next::field::B;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::fp8::Fp8;
    use crate::goldilocks::lift;
    use crate::resident::mlp::sound::{fp8_of_rank, silu_index, silu_prime_public_table};
    use crate::tv::b3_gemm_ver::{CellRegions, home_value};
    use crate::tv::b3_swiglu_products::{Branch, WORDS};
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn derivative_table_matches_the_exact_field_consumer() {
        let _grid = crate::fp8::Fp8GridOverride::set(crate::fp8::Fp8Grid::Ocp448);
        let b2 = silu_prime_public_table::<Fp8>();
        let b3 = Branch::Gate.table();
        for (code, value) in b3.into_iter().enumerate() {
            let rank = crate::fasr_next::silu::rank_of_code(code);
            assert_eq!(value, b2[rank]);
            if code & 0x7f != 0x7f {
                let gate = fp8_of_rank(rank).to_field::<B>();
                for shift in [-3, 0, 4] {
                    let scaled = gate * crate::wide::pow2::<B>(shift);
                    assert_eq!(value, b2[silu_index(scaled, 18, i64::from(shift))]);
                }
            }
        }
    }

    #[test]
    fn derivative_join_reads_the_same_masked_evaluation_on_both_layouts() {
        let geo = PeGeo::of_shape((1, 256, 8)).unwrap();
        let layer = 7;
        let layout = layers_b3_layout_ops(layer, &[1; 1024], [13, 9]).unwrap();
        let source = bwd_col_slot(&geo, layer, BwdCol::BwdDsiluPrime).unwrap();
        let table = Branch::Gate.table();
        let words = (0..WORDS)
            .map(|i| table[(i % 126) as usize])
            .collect::<Vec<_>>();
        let pad = [5u64, 11, 17, 29].map(B::from);
        let joined = derivative_join(
            &[1; 32],
            &[2; 32],
            &[[3; 32]; 3],
            &geo,
            &layout,
            |point, mask| {
                let value = words
                    .iter()
                    .zip(eq_table(point))
                    .map(|(&w, q)| lift(w) * q)
                    .sum::<E>();
                Ok(value + mask * home_value(&pad))
            },
        )
        .unwrap();
        let b2 = CellRegions(vec![
            (ORACLE_LAYER_MAIN, source.offset, words.clone()),
            (ORACLE_LAYER_MAIN, b2_home(DERIVATIVE_HOME), pad.to_vec()),
        ]);
        let b3 = CellRegions(vec![
            (ORACLE_LAYER_MAIN, SILU_PRIME.offset, words),
            (
                ORACLE_LAYER_MAIN,
                b3_home(&layout, DERIVATIVE_HOME).unwrap(),
                pad.to_vec(),
            ),
        ]);
        for (cells, claim) in [(&b2, joined.b2), (&b3, joined.b3)] {
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
            assert!(check_rows(cells, std::slice::from_ref(&claim)).is_some());
        }
    }
}
