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
