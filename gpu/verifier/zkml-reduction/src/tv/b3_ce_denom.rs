//! Equality of the B.2 and B.3 cross-entropy denominators on the supervised
//! rows. B.3 uses a dummy denominator on the final loss-masked row.

use ark_ff::{One, Zero};
use crate::fasr_next::c2p_verify::v4::{PeOpts, boundary_slot_table_opts};
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gemm_ver::home_value;
use super::b3_gradient_bridge::GRADIENT_BR14_LIMIT;
use super::deg5_zc::{AtomSpec, eq_table};
use super::f8_contract::ORACLE_BR14;
use super::head_bwd_oracle::{HEAD_RS_BASE, OHeadBwdLayout, ORACLE_HEAD_BWD};

pub const CE_DENOM_HEAD_HOME: u64 = HEAD_RS_BASE + 68;
pub const CE_DENOM_BR14_HOME: u64 = GRADIENT_BR14_LIMIT + 8;
pub const CE_DENOM_MASK_SPACE: u32 = 0x4233_4345;
const ROW_LOG: u32 = 8;
const ROWS: usize = 1 << ROW_LOG;

fn refuse(why: &str) -> Refused {
    Refused { site: V4Site::Input, why: format!("Nano CE denominator join: {why}") }
}

pub struct CeDenomContext {
    pub step: [u8; 32],
    pub br14: [u8; 32],
    pub head_roots: [[u8; 32]; 2],
}

pub struct CeDenomClaims {
    pub head: LinClaim<E>,
    pub end: LinClaim<E>,
}

impl CeDenomContext {
    fn point(&self) -> Result<(Vec<E>, E), Refused> {
        let mut chain = Blake3Chain::new(b"tv/b3/ce-denom", MODE_H1K3E, FIELD_GF3, &self.step);
        chain.absorb(Tag::new(b"ce-denom/br14"), &self.br14);
        for root in &self.head_roots {
            chain.absorb(Tag::new(b"ce-denom/head"), root);
        }
        let point: Vec<E> = challenges(&mut chain, Tag::new(b"ce-denom/rows"), ROW_LOG as usize);
        let last = point.iter().copied().product::<E>();
        let lambda = E::challenge(&mut chain, Tag::new(b"ce-denom/mask"));
        if last.is_zero() || lambda.is_zero() || point.iter().all(|x| x.is_one()) {
            return Err(refuse("degenerate row point or mask challenge"));
        }
        Ok((point, lambda))
    }

    pub fn masked_value(&self, denominator: &[B], home: &[B; 4]) -> Result<E, Refused> {
        if denominator.len() != ROWS {
            return Err(refuse("invalid row count"));
        }
        let (point, lambda) = self.point()?;
        let value = denominator[..ROWS - 1]
            .iter()
            .zip(eq_table(&point))
            .map(|(&word, coef)| lift(word) * coef)
            .sum::<E>();
        Ok(value + lambda * home_value(home))
    }

    /// The supervised joins deliberately skip the last row. B.3 still reads it
    /// when forming dlogits. Open the public dummy numerator e_0 and denominator
    /// 1 together, at a fresh vocabulary point after both head roots are fixed.
    /// With target zero, the proved Q24 division then gives zero gradient.
    pub fn masked_row(&self, head: &OHeadBwdLayout) -> Result<LinClaim<E>, Refused> {
        const VOCAB_LOG: u32 = 12;
        let e = head.inputs.ce_e;
        let d = head.inputs.ce_d;
        if e.oracle != ORACLE_HEAD_BWD || e.log_size != ROW_LOG + VOCAB_LOG
            || d.oracle != ORACLE_HEAD_BWD || d.log_size != ROW_LOG
            || head.inputs.targets.len() != ROWS || head.inputs.targets.last() != Some(&0)
        {
            return Err(refuse("invalid masked row layout or target"));
        }
        let mut fs = Blake3Chain::new(b"tv/b3/ce-masked-row/v1", MODE_H1K3E, FIELD_GF3, &self.step);
        fs.absorb(Tag::new(b"ce-masked/br14"), &self.br14);
        for root in &self.head_roots {
            fs.absorb(Tag::new(b"ce-masked/head"), root);
        }
        let mut point: Vec<E> = challenges(&mut fs, Tag::new(b"ce-masked/vocab"), VOCAB_LOG as usize);
        let beta = E::challenge(&mut fs, Tag::new(b"ce-masked/denom"));
        if beta.is_zero() || point.iter().any(|x| x.is_zero() || x.is_one()) {
            return Err(refuse("degenerate masked row challenge"));
        }
        let first = point.iter().map(|&x| E::one() - x).product::<E>();
        let row = vec![E::one(); ROW_LOG as usize];
        point.extend_from_slice(&row);
        let value = first + beta;
        #[cfg(all(test, feature = "field_k3", feature = "stmt_dev"))]
        let value = crate::nano_boundary_tests::expected_masked_row(value, beta, &point[..VOCAB_LOG as usize]);
        Ok(LinClaim {
            value,
            terms: vec![
                LinTerm { oracle: e.oracle, offset: e.offset, log_size: e.log_size, point, coef: E::one() },
                LinTerm { oracle: d.oracle, offset: d.offset, log_size: d.log_size, point: row, coef: beta },
            ],
        }.canonical())
    }

    pub fn claims(&self, head: &OHeadBwdLayout, value: E) -> Result<CeDenomClaims, Refused> {
        let (point, lambda) = self.point()?;
        let last = point.iter().copied().product::<E>();
        if head.inputs.ce_d.oracle != ORACLE_HEAD_BWD || head.inputs.ce_d.log_size != ROW_LOG {
            return Err(refuse("invalid B.3 column"));
        }
        let boundary = boundary_slot_table_opts(ROWS as u32, 8, PeOpts::M1_BWD_CHAIN)
            .and_then(|slots| slots.into_iter().find(|s| s.name == "ce_denom"))
            .filter(|s| s.log_size == ROW_LOG && s.private)
            .ok_or_else(|| refuse("invalid B.2 column"))?;
        let br = AtomSpec { oracle: ORACLE_BR14, offset: boundary.offset, log_size: boundary.log_size };
        let claim = |a: AtomSpec, mask| {
            let term = |at: Vec<E>, coef| LinTerm {
                oracle: a.oracle, offset: a.offset, log_size: a.log_size, point: at, coef,
            };
            Ok::<_, Refused>(LinClaim {
                value,
                terms: vec![
                    term(point.clone(), E::one()),
                    term(vec![E::one(); ROW_LOG as usize], -last),
                    home_term(a.oracle, mask, lambda)?,
                ],
            }.canonical())
        };
        Ok(CeDenomClaims { head: claim(head.inputs.ce_d, CE_DENOM_HEAD_HOME)?, end: claim(br, CE_DENOM_BR14_HOME)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::m1_bwd_chain::head_b3::head_b3_layout;

    #[test]
    fn masked_row_requires_public_dummy_distribution_and_unit_denominator() {
        let head = head_b3_layout(24, vec![0; ROWS]).unwrap();
        let mut c = CeDenomContext { step: [1; 32], br14: [2; 32], head_roots: [[3; 32], [4; 32]] };
        let claim = c.masked_row(&head).unwrap();
        assert_eq!(claim.terms.len(), 2);
        let e = claim.terms.iter().find(|t| t.offset == head.inputs.ce_e.offset).unwrap();
        let d = claim.terms.iter().find(|t| t.offset == head.inputs.ce_d.offset).unwrap();
        assert_eq!(e.point[12..], [E::one(); 8]);
        assert_eq!(d.point, vec![E::one(); 8]);
        let weights = eq_table(&e.point[..12]);
        assert_eq!(weights.len(), 4096);
        let evaluate = |token: usize, denom: E| e.coef * weights[token] + d.coef * denom;
        assert_eq!(evaluate(0, E::one()), claim.value);
        assert_ne!(evaluate(0, E::one() + E::one()), claim.value);
        for token in 1..4096 {
            assert_ne!(evaluate(token, E::one()), claim.value);
        }
        c.head_roots[1][0] ^= 1;
        assert_ne!(c.masked_row(&head).unwrap().value, claim.value);
        assert!(c.masked_row(&head_b3_layout(24, vec![1; ROWS]).unwrap()).is_err());
    }

    #[test]
    fn nano_ce_denominators_join_only_supervised_rows() {
        let head = head_b3_layout(24, vec![1; ROWS]).unwrap();
        let c = CeDenomContext { step: [1; 32], br14: [2; 32], head_roots: [[3; 32], [4; 32]] };
        let home = [B::from(3u64), B::from(5u64), B::from(9u64), B::from(10u64)];
        let b2: Vec<_> = (0..ROWS).map(|i| B::from(65_536 + i as u64 * 23)).collect();
        let mut b3 = b2.clone();
        b3[ROWS - 1] = B::one();
        let value = c.masked_value(&b2, &home).unwrap();
        assert_eq!(c.masked_value(&b3, &home).unwrap(), value);
        let claims = c.claims(&head, value).unwrap();
        for (claim, words, pad) in [
            (claims.head, &b3, CE_DENOM_HEAD_HOME),
            (claims.end, &b2, CE_DENOM_BR14_HOME),
        ] {
            let actual: E = claim.terms.iter().map(|t| {
                let column = if t.offset == pad { &home[..] } else { &words[..] };
                t.coef * eq_table(&t.point).into_iter().zip(column).map(|(w, &x)| w * lift(x)).sum::<E>()
            }).sum();
            assert_eq!(actual, claim.value);
        }
    }
}
