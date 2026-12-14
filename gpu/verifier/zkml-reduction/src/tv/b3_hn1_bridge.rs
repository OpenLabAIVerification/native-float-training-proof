//! Authenticate the input of the head's HN1 normalizer.
//!
//! The canonical B3 degree-three reduction reads the H2 cast from the head
//! commitment and the unembedding from MR14. The normalizer also reads the
//! row activity and the exponent fixed by those operands. These are checked
//! in the same head opening as the raw signed GEMM output.
use ark_ff::{One, Zero};
use zkml_verifier::wire::{Reader, WireError};

use crate::fasr_next::b1_k17::CastCol;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::{ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site};

use super::b3_gemm_ver::{
    B3ColPlacement, B3GemmLayout, B3GemmPlan, B3GemmProof, B3GemmSpec, B3M0Placement, B3OperandSrc,
    B3OutClaim, B3OutMask, mr14_weight_offset, nano_head_gemm_table, pack_mask_cells, pow2_e,
    verify_b3_gemm_unit,
};
use super::b3_gradient_bridge::GRADIENT_BR14_LIMIT;
use super::deg5_zc::AtomSpec;
use super::f8_contract::{ORACLE_BR14, ORACLE_MR14};
use super::head_bwd_oracle::{HEAD_RS_BASE, OHeadBwdLayout, ORACLE_HEAD_BWD};

const MAGIC: &[u8; 8] = b"TVB3HN1!";
const FIELD_BYTES: usize = 24;
pub const MAX_HN1_BYTES: usize = 4096;
pub const HN1_MODEL_HOME: u64 = GRADIENT_BR14_LIMIT;
pub const HN1_A_M0_HOME: u64 = HEAD_RS_BASE + 48;
pub const HN1_A_TILE_HOME: u64 = HEAD_RS_BASE + 52;
pub const HN1_OUT_HOME: u64 = HEAD_RS_BASE + 56;
const HN1_ROUND_BASE: u64 = HEAD_RS_BASE + 256;
const HN1_ROUND_LIMIT: u64 = HEAD_RS_BASE + 1024;

#[derive(Clone, Copy, Debug)]
pub struct Hn1Context {
    pub step: [u8; 32],
    pub br14: [u8; 32],
    pub mr14: [u8; 32],
    pub head_roots: [[u8; 32]; 2],
    pub w_unemb_frac: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hn1Message {
    pub value: E,
    pub proof: B3GemmProof,
}

pub struct Hn1Claims {
    pub head: Vec<LinClaim<E>>,
    pub model: LinClaim<E>,
}

fn refuse(site: V4Site, why: &str) -> Refused {
    Refused {
        site,
        why: format!("Nano HN1 input: {why}"),
    }
}

pub fn hn1_spec() -> Result<(B3GemmSpec, B3GemmPlan), Refused> {
    let spec = nano_head_gemm_table()
        .into_iter()
        .find(|spec| spec.name == "head.gnf")
        .ok_or_else(|| refuse(V4Site::Statement, "missing head.gnf GEMM"))?;
    let plan = spec.plan()?;
    Ok((spec, plan))
}

pub fn hn1_round_cells(plan: &B3GemmPlan) -> Result<Vec<u64>, Refused> {
    let (blocks, _, end) = pack_mask_cells(HN1_ROUND_BASE, &plan.degs, 0)?;
    if end > HN1_ROUND_LIMIT {
        return Err(refuse(
            V4Site::Shape,
            "round blocks exceed reserved head cells",
        ));
    }
    Ok(blocks)
}

fn head_column(spec: Option<AtomSpec>, log_size: u32) -> Result<AtomSpec, Refused> {
    spec.filter(|s| s.oracle == ORACLE_HEAD_BWD && s.log_size == log_size)
        .ok_or_else(|| refuse(V4Site::Shape, "invalid head column layout"))
}

pub fn hn1_layout(
    head: &OHeadBwdLayout,
    frac: u32,
    spec: &B3GemmSpec,
    plan: &B3GemmPlan,
) -> Result<B3GemmLayout, Refused> {
    if frac > 135 {
        return Err(refuse(
            V4Site::Shape,
            "unembedding fraction outside the declared range",
        ));
    }
    let [h2, ..] = head.casts.as_slice() else {
        return Err(refuse(V4Site::Shape, "missing H2 layout"));
    };
    let [norm, ..] = head.norms.as_slice() else {
        return Err(refuse(V4Site::Shape, "missing HN1 layout"));
    };
    let B3OperandSrc::Mr14Weight {
        kind, layer, unemb, ..
    } = spec.op_b
    else {
        return Err(refuse(
            V4Site::Statement,
            "expected the committed unembedding",
        ));
    };
    let (weight, weight_log) = mr14_weight_offset(kind, layer, unemb)?;
    if weight_log != spec.b_m0_log_size() {
        return Err(refuse(
            V4Site::Shape,
            "unembedding table has the wrong length",
        ));
    }
    let m0_a = head_column(h2.col_spec(CastCol::M0), spec.a_m0_log_size())?;
    let tmul_a = head_column(h2.col_spec(CastCol::TileMul), spec.a_tmul_log_size())?;
    let out = head_column(Some(norm.n), spec.out_log_size())?;
    let layout = B3GemmLayout {
        mask_oracle: ORACLE_HEAD_BWD,
        blocks: hn1_round_cells(plan)?,
        out_offset: out.offset,
        m0_a: B3M0Placement::DirectCol {
            oracle: m0_a.oracle,
            offset: m0_a.offset,
            home_oracle: ORACLE_HEAD_BWD,
            home_cell: HN1_A_M0_HOME,
        },
        tmul_a: B3ColPlacement {
            oracle: tmul_a.oracle,
            offset: tmul_a.offset,
            home_oracle: ORACLE_HEAD_BWD,
            home_cell: HN1_A_TILE_HOME,
        },
        m0_b: B3M0Placement::DirectCol {
            oracle: ORACLE_MR14,
            offset: weight,
            home_oracle: ORACLE_BR14,
            home_cell: HN1_MODEL_HOME,
        },
        tmul_b: None,
        weight_scale: pow2_e(frac as usize),
    };
    layout.check(spec, plan)?;
    Ok(layout)
}

pub fn hn1_challenge(
    context: &Hn1Context,
    spec: &B3GemmSpec,
    value: E,
) -> Result<(Blake3Chain, Vec<E>, B3OutClaim), Refused> {
    let mut chain = Blake3Chain::new(b"tv/b3/hn1-input-v1", MODE_H1K3E, FIELD_GF3, &context.step);
    chain.absorb(Tag::new(b"hn1/mr14"), &context.mr14);
    chain.absorb(Tag::new(b"hn1/br14"), &context.br14);
    for root in &context.head_roots {
        chain.absorb(Tag::new(b"hn1/head-root"), root);
    }
    chain.absorb(Tag::new(b"hn1/w-frac"), &context.w_unemb_frac.to_le_bytes());
    let point = challenges(
        &mut chain,
        Tag::new(b"hn1/out"),
        spec.out_log_size() as usize,
    );
    let rho = challenges(&mut chain, Tag::new(b"hn1/rows"), spec.log_m as usize);
    let lambda = E::challenge(&mut chain, Tag::new(b"hn1/mask"));
    if lambda.is_zero() {
        return Err(refuse(V4Site::Input, "zero output masking coefficient"));
    }
    let mask_home = Some(B3OutMask::same_oracle(
        ORACLE_HEAD_BWD,
        HN1_OUT_HOME,
        lambda,
    ));
    Ok((
        chain,
        rho,
        B3OutClaim {
            point,
            value,
            mask_home,
        },
    ))
}

/// Check the exponent and row activity consumed by HN1, on the same O11
/// root as the H2 cast and normalizer. The field equality uses the raw
/// exponent mirror plus its pinned decoding offset.
fn metadata_claims(
    head: &OHeadBwdLayout,
    context: &Hn1Context,
    rho: &[E],
    rows_log: u32,
) -> Result<[LinClaim<E>; 2], Refused> {
    let [h2, ..] = head.casts.as_slice() else {
        return Err(refuse(V4Site::Shape, "missing H2 layout"));
    };
    let [norm, ..] = head.norms.as_slice() else {
        return Err(refuse(V4Site::Shape, "missing HN1 layout"));
    };
    let (norm_exp, offset) = norm
        .e_in
        .ok_or_else(|| refuse(V4Site::Shape, "missing HN1 exponent"))?;
    let floor = head_column(h2.col_spec(CastCol::EFloor), rows_log)?;
    let cast_active = head_column(h2.col_spec(CastCol::RowNz), rows_log)?;
    let norm_exp = head_column(Some(norm_exp), rows_log)?;
    let norm_active = head_column(norm.row_nz, rows_log)?;

    let difference = |lhs: AtomSpec, rhs: AtomSpec, value| {
        LinClaim {
            terms: [lhs, rhs]
                .into_iter()
                .zip([E::one(), -E::one()])
                .map(|(a, coef)| LinTerm {
                    oracle: a.oracle,
                    offset: a.offset,
                    log_size: a.log_size,
                    point: rho.to_vec(),
                    coef,
                })
                .collect(),
            value,
        }
        .canonical()
    };
    // H2.EFloor + (9 - frac) - 18 is the source exponent of the raw integer dot.
    // raw_norm_exp + offset = H2.EFloor - 9 - frac.
    let exponent_shift = -9 - i128::from(context.w_unemb_frac) - i128::from(offset);
    Ok([
        difference(norm_exp, floor, lift(embed_i128(exponent_shift))),
        difference(norm_active, cast_active, E::zero()),
    ])
}

pub fn verify_hn1(
    head: &OHeadBwdLayout,
    context: &Hn1Context,
    message: &Hn1Message,
) -> Result<Hn1Claims, Refused> {
    let (spec, plan) = hn1_spec()?;
    let layout = hn1_layout(head, context.w_unemb_frac, &spec, &plan)?;
    let (mut chain, rho, output) = hn1_challenge(context, &spec, message.value)?;
    let gemm = verify_b3_gemm_unit(&spec, &layout, &output, &mut chain, &message.proof)?;
    let mut head_claims = vec![
        gemm.sigma_claim,
        gemm.out_lin_claim,
        gemm.m0_a.claim,
        gemm.tmul_a_claim,
    ];
    head_claims.extend(metadata_claims(head, context, &rho, spec.log_m)?);
    Ok(Hn1Claims {
        head: head_claims,
        model: gemm.m0_b.claim,
    })
}

fn codec_shape() -> Result<(Vec<usize>, usize, usize), WireError> {
    let (spec, plan) = hn1_spec().map_err(|_| WireError::BadFraming)?;
    let finals = spec.kind.n_atoms();
    let count = 2 + finals + plan.degs.iter().sum::<usize>();
    let size = MAGIC.len() + FIELD_BYTES * count;
    if size > MAX_HN1_BYTES {
        return Err(WireError::BadLength);
    }
    Ok((plan.degs, finals, size))
}

impl Hn1Message {
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        let (widths, finals, size) = codec_shape()?;
        if self.proof.finals.len() != finals
            || self.proof.rounds.len() != widths.len()
            || self
                .proof
                .rounds
                .iter()
                .zip(&widths)
                .any(|(r, &n)| r.len() != n)
        {
            return Err(WireError::BadLength);
        }
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(MAGIC);
        let mut field = [0; FIELD_BYTES];
        for value in [&self.value, &self.proof.mu_t]
            .into_iter()
            .chain(self.proof.rounds.iter().flatten())
            .chain(&self.proof.finals)
        {
            value.write_le(&mut field);
            out.extend_from_slice(&field);
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        let (widths, n_finals, size) = codec_shape()?;
        if bytes.len() != size {
            return Err(WireError::BadLength);
        }
        let mut reader = Reader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC {
            return Err(WireError::BadFraming);
        }
        let mut get = || E::read_le(reader.take(FIELD_BYTES)?).ok_or(WireError::NonCanonical);
        let value = get()?;
        let mu_t = get()?;
        let rounds = widths
            .into_iter()
            .map(|n| (0..n).map(|_| get()).collect::<Result<_, _>>())
            .collect::<Result<_, _>>()?;
        let finals = (0..n_finals).map(|_| get()).collect::<Result<_, _>>()?;
        Ok(Self {
            value,
            proof: B3GemmProof {
                mu_t,
                rounds,
                finals,
            },
        })
    }
}
