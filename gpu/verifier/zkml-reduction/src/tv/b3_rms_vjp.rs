//! Bind the Nano N4/N15 RMSNorm VJP numerators to their existing RNE arms and operands.

use ark_ff::{Field, One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::B;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{Rd, encode_zc, read_zc};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use crate::wipe::SecretVec;

use super::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement, verify_deg5_zc};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::layer_bwd_oracle::{CastSite, FCol, FixedSite, LayerBwdLayout, NCol, NormSite};

pub const ROW_LOG: usize = 8;
pub const WORD_LOG: usize = 2 * ROW_LOG;
pub const WIDTH: usize = 1 << ROW_LOG;
pub const WORDS: usize = 1 << WORD_LOG;
pub const RMS_VJP_DATA_START: u64 = (1 << 25) + (1 << 21);
pub const RMS_VJP_MASK_START: u64 = RMS_VJP_DATA_START + 4 * WORDS as u64;
const MASK_STRIDE: u64 = 1024;
pub const RMS_VJP_END: u64 = RMS_VJP_MASK_START + 2 * MASK_STRIDE;

const MAGIC: &[u8; 8] = b"TVB3VP01";

fn refused(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Shape,
        why: format!("Nano layer RMSNorm VJP: {}", why.into()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VjpProof {
    pub checks: [ZcProof; 2],
}

impl VjpProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for proof in &self.checks {
            out.extend(encode_zc(proof));
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Rd::new(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return None;
        }
        let checks = [read_zc(&mut r)?, read_zc(&mut r)?];
        r.done().then_some(Self { checks })
    }
}

/// Each unit keeps the original quotient columns in the statement. Only the
/// transposed operand and its elementwise dot products occupy scratch cells.
pub struct VjpUnit {
    pub statement: ZcStatement,
    pub quotients: Vec<AtomSpec>,
    pub x: AtomSpec,
    pub x_transposed: AtomSpec,
    pub products: AtomSpec,
    pub dot: AtomSpec,
    pub u: AtomSpec,
    pub coef: AtomSpec,
    pub numerator: AtomSpec,
}

pub struct VjpPlan {
    pub units: [VjpUnit; 2],
}

impl VjpPlan {
    pub fn new(layout: &LayerBwdLayout) -> Result<Self, Refused> {
        if RMS_VJP_END > layout.map.plan.data_cap {
            return Err(refused(
                "auxiliary bank falls outside the layer data region",
            ));
        }
        let build = |index: u64, source, destination, cast, fixed| -> Result<VjpUnit, Refused> {
            let norm = |site| {
                layout
                    .norms
                    .iter()
                    .find(|g| g.site == site)
                    .ok_or_else(|| refused("missing normalizer"))
            };
            let quotients: Vec<_> = norm(source)?
                .legs
                .iter()
                .map(|leg| {
                    leg.cols
                        .iter()
                        .find_map(|(column, atom)| (*column == NCol::Q).then_some(*atom))
                        .ok_or_else(|| refused("missing source quotient"))
                })
                .collect::<Result<_, _>>()?;
            let dest = norm(destination)?
                .legs
                .first()
                .ok_or_else(|| refused("missing consumer leg"))?;
            let [(1, atoms)] = dest.n.as_slice() else {
                return Err(refused("consumer requires a single numerator"));
            };
            let [numerator] = atoms.as_slice() else {
                return Err(refused("consumer numerator must be contiguous"));
            };
            let x_transposed = layout
                .casts
                .iter()
                .find(|c| c.site == cast)
                .ok_or_else(|| refused("missing authenticated cast operand"))?
                .w;
            let rounding = layout
                .fixed
                .iter()
                .find(|f| f.site == fixed)
                .ok_or_else(|| refused("missing fixed-point rounding arms"))?;
            let (dot, u, coef) = (
                rounding.n,
                rounding
                    .u
                    .ok_or_else(|| refused("missing reciprocal RMS row scale"))?,
                rounding.need(FCol::BQ).map_err(refused)?,
            );
            let good =
                |a: &AtomSpec, log| a.oracle == ORACLE_LAYER_MAIN && a.log_size == log as u32;
            if quotients.len() != 2 + index as usize
                || quotients
                    .iter()
                    .chain([&x_transposed, numerator])
                    .any(|a| !good(a, WORD_LOG))
                || [&dot, &u, &coef].into_iter().any(|a| !good(a, ROW_LOG))
            {
                return Err(refused("unexpected VJP operand geometry"));
            }
            let base = RMS_VJP_DATA_START + 2 * WORDS as u64 * index;
            let x = AtomSpec::column(ORACLE_LAYER_MAIN, base, WORD_LOG);
            let products = AtomSpec::column(ORACLE_LAYER_MAIN, base + WORDS as u64, WORD_LOG);
            let n_q = quotients.len();
            let mut product = Gate::new().term(-E::one(), &[(n_q + 1, 1)]);
            let mut vjp = Gate::new()
                .term(-E::one(), &[(n_q, 1), (n_q + 3, 1)])
                .term(-E::one(), &[(n_q + 4, 1)]);
            for i in 0..n_q {
                product = product.term(E::one(), &[(i, 1), (n_q, 1)]);
                vjp = vjp.term(E::one(), &[(i, 1), (n_q + 2, 1)]);
            }
            let atoms = quotients
                .iter()
                .copied()
                .chain([x, products, u, coef, *numerator])
                .collect();
            let mask = RMS_VJP_MASK_START + index * MASK_STRIDE;
            let statement = ZcStatement::with_atoms(
                ORACLE_LAYER_MAIN,
                mask,
                WORD_LOG,
                atoms,
                vec![product, vjp],
                MaskPlan::Last,
            )
            .map_err(refused)?
            .kc2();
            if statement
                .layout
                .homes
                .last()
                .is_none_or(|home| home + 4 > mask + MASK_STRIDE)
            {
                return Err(refused("VJP masks exceed the auxiliary bank"));
            }
            Ok(VjpUnit {
                statement,
                quotients,
                x,
                x_transposed,
                products,
                dot,
                u,
                coef,
                numerator: *numerator,
            })
        };
        Ok(Self {
            units: [
                build(
                    0,
                    NormSite::N2N3,
                    NormSite::N4N5,
                    CastSite::L24,
                    FixedSite::Vjp4,
                )?,
                build(
                    1,
                    NormSite::N12N14,
                    NormSite::N15N16,
                    CastSite::L26,
                    FixedSite::Vjp15,
                )?,
            ],
        })
    }

    pub fn chain(layer_chain: &[u8; 32]) -> Blake3Chain {
        Blake3Chain::new(
            b"tv/b3/layer-rms-vjp/v1",
            MODE_H1K3E,
            FIELD_GF3,
            layer_chain,
        )
    }

    pub fn verify(
        &self,
        layer_chain: &[u8; 32],
        proof: &VjpProof,
    ) -> Result<Vec<LinClaim<E>>, Refused> {
        let mut c = Self::chain(layer_chain);
        let mut claims = Vec::new();
        for (unit, proof) in self.units.iter().zip(&proof.checks) {
            let close = verify_deg5_zc(&mut c, &unit.statement, proof)?;
            claims.push(close.sigma_claim);
            claims.extend(close.atom_claims);
        }
        for unit in &self.units {
            claims.extend(unit.links(&mut c)?);
        }
        Ok(claims)
    }
}

impl VjpUnit {
    /// Populate O1 scratch after its original quotient and cast columns
    /// have been built. The second column holds one product per feature.
    pub fn auxiliary(&self, cell: impl Fn(AtomSpec, usize) -> B) -> [SecretVec<B>; 2] {
        let mut x = SecretVec::with_capacity(WORDS);
        let mut products = SecretVec::with_capacity(WORDS);
        for token in 0..WIDTH {
            for feature in 0..WIDTH {
                let i = token * WIDTH + feature;
                let operand = cell(self.x_transposed, feature * WIDTH + token);
                let gradient: B = self.quotients.iter().map(|&q| cell(q, i)).sum();
                x.push(operand);
                products.push(gradient * operand);
            }
        }
        [x, products]
    }

    fn links(&self, c: &mut Blake3Chain) -> Result<[LinClaim<E>; 2], Refused> {
        let point = challenges(c, Tag::new(b"vjp/x"), WORD_LOG);
        let transposed = [&point[ROW_LOG..], &point[..ROW_LOG]].concat();
        let row = challenges(c, Tag::new(b"vjp/dot"), ROW_LOG);
        let half = E::from(2u64)
            .inverse()
            .ok_or_else(|| refused("field has characteristic two"))?;
        let averaged = [&[half; ROW_LOG], row.as_slice()].concat();
        let term = |atom: AtomSpec, point: &[E], coef| LinTerm {
            oracle: atom.oracle,
            offset: atom.offset,
            log_size: atom.log_size,
            point: point.to_vec(),
            coef,
        };
        Ok([
            LinClaim {
                terms: vec![
                    term(self.x, &point, E::one()),
                    term(self.x_transposed, &transposed, -E::one()),
                ],
                value: E::zero(),
            }
            .canonical(),
            LinClaim {
                terms: vec![
                    term(self.dot, &row, E::one()),
                    term(self.products, &averaged, -E::from(WIDTH as u64)),
                ],
                value: E::zero(),
            }
            .canonical(),
        ])
    }
}
