//! Masked equality between the H6 cast and the embedding-gradient slot of BR14.
//!
//! For each channel and position H6 supplies a mantissa and a tile multiplier.
//! The public token at that position selects the destination vocabulary index.

use ark_ff::{Field, One, Zero};
use zkml_verifier::wire::WireError;

use crate::fasr_next::b1_k17::CastCol;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{FsChain, Tag, absorb_ext, ext_bytes};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::tags::SC_FINALS;
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port as mp;
use crate::skel::v4v::{
    Refused, V4Site,
    bwd::home_term,
    masked_arm::{MaskedUnit, verify_unit},
};

use super::b3_gemm_ver::pow2_e;
use super::b3_gradient_bridge::{
    BR14_SCATTER_ROUND_BASE, SCATTER_BR14_HOME, SCATTER_CHANNEL_LOG, SCATTER_TILE_LOG,
    SCATTER_TOKEN_LOG, SCATTER_VOCAB_LOG, scatter_chain, scatter_end_claim,
};
use super::deg5_zc::eq_table;
use super::f8_contract::ORACLE_BR14;
use super::head_bwd_oracle::{
    HEAD_RF_BASE, HEAD_RS_BASE, HeadArm, HeadSlot, OHeadBwdLayout, ORACLE_HEAD_BWD,
};

pub const SCATTER_H6_M0_HOME: u64 = HEAD_RS_BASE + 32;
pub const SCATTER_H6_TMUL_HOME: u64 = HEAD_RS_BASE + 36;
const _: () = assert!(SCATTER_H6_TMUL_HOME + 4 <= HEAD_RF_BASE);

pub const SCATTER_ROUNDS: usize = SCATTER_TOKEN_LOG + SCATTER_CHANNEL_LOG;
// The relation needs degree four on a raised round. Degree seven includes
// every coefficient of the 32-cell committed round mask.
pub const SCATTER_ROUND_DEGREE: usize = 7;
pub const SCATTER_ROUND_BLOCK: usize = 32;
pub const SCATTER_MASK_EXP_LOG: usize = 3;
pub const SCATTER_RAISED_ROUNDS: [usize; 2] = [0, SCATTER_TILE_LOG];

const FIELD_BYTES: usize = 24;
pub const SCATTER_PROOF_BYTES: usize = FIELD_BYTES * (4 + SCATTER_ROUNDS * SCATTER_ROUND_DEGREE);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B3ScatterProof {
    pub value: E,
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub finals: [E; 2],
}

impl B3ScatterProof {
    fn valid_rounds(&self) -> bool {
        self.rounds.len() == SCATTER_ROUNDS
            && self
                .rounds
                .iter()
                .all(|row| row.len() == SCATTER_ROUND_DEGREE)
    }

    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if !self.valid_rounds() {
            return Err(WireError::BadLength);
        }
        let mut out = Vec::with_capacity(SCATTER_PROOF_BYTES);
        out.extend(ext_bytes(&[self.value, self.mu_t]));
        for row in &self.rounds {
            out.extend(ext_bytes(row));
        }
        out.extend(ext_bytes(&self.finals));
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() != SCATTER_PROOF_BYTES {
            return Err(WireError::BadLength);
        }
        let fields: Vec<E> = bytes
            .chunks_exact(FIELD_BYTES)
            .map(|word| E::read_le(word).ok_or(WireError::NonCanonical))
            .collect::<Result<_, _>>()?;
        let last = fields.len() - 2;
        Ok(Self {
            value: fields[0],
            mu_t: fields[1],
            rounds: fields[2..last]
                .chunks_exact(SCATTER_ROUND_DEGREE)
                .map(<[E]>::to_vec)
                .collect(),
            finals: [fields[last], fields[last + 1]],
        })
    }
}

pub struct ScatterClaims {
    /// Masked terminal openings of H6 mantissas and tile multipliers.
    pub head: [LinClaim<E>; 2],
    /// Masked BR14 scatter value and the sum of round masks.
    pub end: [LinClaim<E>; 2],
}

fn refuse(site: V4Site, why: impl std::fmt::Display) -> Refused {
    Refused {
        site,
        why: format!("Nano embedding scatter: {why}"),
    }
}

pub fn scatter_weights(tokens: &[u32], point: &[E]) -> Result<(Vec<E>, Vec<E>), Refused> {
    if tokens.len() != 1 << SCATTER_TOKEN_LOG
        || point.len() != SCATTER_VOCAB_LOG + SCATTER_CHANNEL_LOG
        || tokens.iter().any(|&t| t >= 1 << SCATTER_VOCAB_LOG)
    {
        return Err(refuse(V4Site::Shape, "invalid batch or output point"));
    }
    let (vocab_point, channel_point) = point.split_at(SCATTER_VOCAB_LOG);
    let vocab = eq_table(vocab_point);
    let position = tokens.iter().map(|&t| vocab[t as usize]).collect();
    Ok((position, eq_table(channel_point)))
}

pub fn absorb_scatter_output<F: FsChain>(chain: &mut F, tokens: &[u32], value: E) {
    let tokens: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    chain.absorb(Tag::new(b"gradient/scatter-tokens"), &tokens);
    absorb_ext(chain, Tag::new(b"gradient/scatter-output"), &[value]);
}

pub fn verify_scatter(
    context: &[u8; 32],
    br14_root: &[u8; 32],
    head_roots: &[[u8; 32]; 2],
    tokens: &[u32],
    head: &OHeadBwdLayout,
    proof: &B3ScatterProof,
) -> Result<ScatterClaims, Refused> {
    if !proof.valid_rounds() {
        return Err(refuse(V4Site::Shape, "invalid round schedule"));
    }
    let (mut chain, output_point, lambda) = scatter_chain(context, br14_root, head_roots)?;
    let (position_weights, channel_weights) = scatter_weights(tokens, &output_point)?;
    absorb_scatter_output(&mut chain, tokens, proof.value);
    let unit = MaskedUnit {
        mu_t: Some(proof.mu_t),
        rounds: &proof.rounds,
        finals: &proof.finals,
    };
    let phi = |point: &[E], finals: &[E]| {
        let (position_point, channel_point) = point.split_at(SCATTER_TOKEN_LOG);
        let mle = |values: &[E], at: &[E]| {
            values
                .iter()
                .zip(eq_table(at))
                .map(|(v, w)| *v * w)
                .sum::<E>()
        };
        mle(&position_weights, position_point)
            * mle(&channel_weights, channel_point)
            * finals[0]
            * finals[1]
    };
    let out = verify_unit(
        &mut chain,
        true,
        proof.value,
        &[SCATTER_ROUND_DEGREE; SCATTER_ROUNDS],
        &SCATTER_RAISED_ROUNDS,
        &unit,
        phi,
    )?;
    if out.eps.is_zero() {
        return Err(refuse(V4Site::Input, "zero sumcheck coefficient"));
    }
    absorb_ext(&mut chain, SC_FINALS, &proof.finals);

    let mut sigma_terms = Vec::new();
    let mut cache = None;
    for (round, &r) in out.point.iter().enumerate() {
        let at = BR14_SCATTER_ROUND_BASE + (round * SCATTER_ROUND_BLOCK) as u64;
        let terms = mp::round_block_with(&mut cache, r, SCATTER_ROUND_DEGREE, at)
            .map_err(|why| refuse(V4Site::Shape, why))?;
        sigma_terms.extend(terms.into_iter().map(|t| LinTerm {
            oracle: ORACLE_BR14,
            ..t
        }));
    }
    let volume_inv = pow2_e(SCATTER_ROUNDS)
        .inverse()
        .ok_or_else(|| refuse(V4Site::Shape, "noninvertible scatter size"))?;
    sigma_terms.push(home_term(
        ORACLE_BR14,
        SCATTER_BR14_HOME,
        out.eps * lambda * volume_inv,
    )?);

    let head_claim = |i: usize, col, low_skip: usize, home| -> Result<LinClaim<E>, Refused> {
        let point = &out.point[low_skip..];
        let spec = head
            .map
            .spec(HeadSlot::Cast(HeadArm::H6, col))
            .filter(|spec| spec.oracle == ORACLE_HEAD_BWD && spec.log_size as usize == point.len())
            .ok_or_else(|| refuse(V4Site::Shape, "invalid H6 cast column layout"))?;
        let data = LinTerm {
            oracle: spec.oracle,
            offset: spec.offset,
            log_size: spec.log_size,
            point: point.to_vec(),
            coef: E::one(),
        };
        let pad = home_term(spec.oracle, home, out.kappas[i])?;
        Ok(LinClaim {
            terms: vec![data, pad],
            value: proof.finals[i],
        }
        .canonical())
    };

    Ok(ScatterClaims {
        head: [
            head_claim(0, CastCol::M0, 0, SCATTER_H6_M0_HOME)?,
            head_claim(1, CastCol::TileMul, SCATTER_TILE_LOG, SCATTER_H6_TMUL_HOME)?,
        ],
        end: [
            scatter_end_claim(&output_point, lambda, proof.value)?,
            LinClaim {
                terms: sigma_terms,
                value: out.sigma,
            }
            .canonical(),
        ],
    })
}
