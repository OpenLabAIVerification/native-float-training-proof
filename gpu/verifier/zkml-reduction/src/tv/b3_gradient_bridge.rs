//! The shared Nano backward/optimizer boundary, after the GEMM bindings.
//!
//! BR14 holds nine optimizer-ordered floor blocks and separate mask homes.
//! The scatter data keeps its existing feature-major BR14 location. Each
//! producer fork binds the step context, BR14, and the early producer roots
//! before choosing its point and independent masking challenge.

use ark_ff::{One, Zero};

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};

use super::b3_gemm_ver::{BR14_PAD_START, BR14_WGRAD_MASK_LIMIT, br14_b3_scatter_offset};
use super::b3_attention_numerator::NUMERATOR_HEADS;
use super::b3_layer_row_scale::ROW_SCALE_VALUES;
use super::b3_h6_handoff::H6_TIES;
use super::b3_interlayer_handoff::INTERLAYER_VALUES;
use super::b3_scatter_bridge::{B3ScatterProof, SCATTER_PROOF_BYTES};
use super::f8_contract::ORACLE_BR14;

pub const FLOOR_BLOCK_LOG: u32 = 13;
pub const FLOOR_BLOCK_CELLS: u64 = 1 << FLOOR_BLOCK_LOG;
pub const FLOOR_BLOCKS: usize = 9;
pub const FLOOR_HEAD: usize = 8;
pub const FLOOR_BR14_BASE: u64 = 29 << 20;
pub const FLOOR_BR14_HOMES: u64 = FLOOR_BR14_BASE + FLOOR_BLOCKS as u64 * FLOOR_BLOCK_CELLS;
pub const SCATTER_BR14_HOME: u64 = FLOOR_BR14_HOMES + 4 * FLOOR_BLOCKS as u64;
pub const BR14_SCATTER_ROUND_BASE: u64 = (SCATTER_BR14_HOME + 4).next_multiple_of(32);
pub const GRADIENT_BR14_LIMIT: u64 = BR14_SCATTER_ROUND_BASE + 16 * 32;
pub const HEAD_GRADIENT_BR14_LIMIT: u64 = GRADIENT_BR14_LIMIT + 12;
pub const BR14_BRIDGE_CLAIMS: usize = FLOOR_BLOCKS + 2;

pub const SCATTER_TOKEN_LOG: usize = 8;
pub const SCATTER_CHANNEL_LOG: usize = 8;
pub const SCATTER_VOCAB_LOG: usize = 12;
pub const SCATTER_TILE_LOG: usize = 7;

const _: () = assert!(BR14_WGRAD_MASK_LIMIT <= FLOOR_BR14_BASE);
const _: () = assert!(FLOOR_BR14_BASE % FLOOR_BLOCK_CELLS == 0);
const _: () = assert!(HEAD_GRADIENT_BR14_LIMIT <= BR14_PAD_START);

pub const NAME: &str = "Nano gradient bridge";
const BRIDGE_MAGIC: &[u8; 8] = b"TVB3JOIN";
const FIELD_BYTES: usize = 24;
const BRIDGE_BASE_BYTES: usize = BRIDGE_MAGIC.len() + (FLOOR_BLOCKS + H6_TIES) * FIELD_BYTES + SCATTER_PROOF_BYTES;
const HN1_MAGIC: &[u8; 8] = b"TVH1GNF1";
const JOINED_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF2";
const EXTENDED_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF3";
const OPERANDS_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF4";
const B2_SILU_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF5";
const GNF_A17_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF6";
const MASKED_ROW_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF8";
const X0_FRAC_HEAD_MAGIC: &[u8; 8] = b"TVH1GNF7";
const JOINED_BACKWARD_BYTES: usize = (3 + INTERLAYER_VALUES) * FIELD_BYTES;
const ATTENTION_NUMERATOR_BYTES: usize = NUMERATOR_HEADS * FIELD_BYTES;
const ROW_SCALE_BYTES: usize = ROW_SCALE_VALUES * FIELD_BYTES;
const MLP_UP_BYTES: usize = super::f8_contract::N_LAYERS * FIELD_BYTES;
const MAX_A17_BYTES: usize = 16 * 1024 * 1024;
const MAX_GNF_A17_BYTES: usize = MAX_A17_BYTES / 4;
const MAX_X0_FRAC_BYTES: usize = crate::tv::x0_fraction::MAX_PROOF_BYTES;
const MAX_LOSS_BYTES: usize = super::b3_ce_numerators::scope::MAX_PROOF_BYTES;
const MAX_DGRAD_BYTES: usize = 4 << 20;
const NORMED_BYTES: usize = 2 * super::f8_contract::N_LAYERS * FIELD_BYTES;
const B2_SILU_BYTES: usize = super::f8_contract::N_LAYERS * FIELD_BYTES;
const MAX_HN1_MESSAGE: usize = 4096;
const MAX_HN2_MESSAGE: usize = 64 * 1024;
pub const MAX_BRIDGE_BYTES: usize =
    BRIDGE_BASE_BYTES + HN1_MAGIC.len() + 4 + MAX_HN1_MESSAGE + MAX_HN2_MESSAGE + JOINED_BACKWARD_BYTES
        + ATTENTION_NUMERATOR_BYTES + ROW_SCALE_BYTES + MLP_UP_BYTES + MAX_A17_BYTES + MAX_LOSS_BYTES + 12
        + super::b3_forward_operands::WIRE_BYTES + NORMED_BYTES + MAX_DGRAD_BYTES + B2_SILU_BYTES
        + MAX_GNF_A17_BYTES + MAX_X0_FRAC_BYTES + 8;

/// Opening geometry comes from the fixed producer inventory. The wire
/// carries only the masked floor and H6 values and the scatter proof messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradientBridgePayload {
    pub floors: [E; FLOOR_BLOCKS],
    pub h6_values: [E; H6_TIES],
    pub scatter: Vec<u8>,
    pub head_norms: Option<HeadNormMessages>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadNormMessages {
    pub hn1: Vec<u8>,
    pub hn2: Vec<u8>,
    pub joined: Option<JoinedBackwardMessages>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinedBackwardMessages {
    pub head_tail: [E; 2],
    pub ce_denom: E,
    pub interlayer: [E; INTERLAYER_VALUES],
    pub attention_numerators: Option<[E; NUMERATOR_HEADS]>,
    pub a17_scales: Option<Vec<u8>>,
    pub row_scales: Option<[E; ROW_SCALE_VALUES]>,
    pub loss_numerators: Option<Vec<u8>>,
    pub up_values: Option<[E; super::f8_contract::N_LAYERS]>,
    pub dgrad: Option<super::b3_dgrad::B3DgradPayload>,
    pub forward_operands: Option<super::b3_forward_operands::ForwardOperandPayload>,
    pub normed_operands: Option<[[E; 2]; super::f8_contract::N_LAYERS]>,
    pub b2_silu_prime: Option<[E; super::f8_contract::N_LAYERS]>,
    pub gnf_a17: Option<Vec<u8>>,
    pub x0_frac: Option<Vec<u8>>,
}

impl GradientBridgePayload {
    pub fn attention_numerators(&self) -> Option<&[E; NUMERATOR_HEADS]> {
        self.head_norms.as_ref()?.joined.as_ref()?.attention_numerators.as_ref()
    }

    pub fn a17_scales(&self) -> Option<&[u8]> {
        self.head_norms.as_ref()?.joined.as_ref()?.a17_scales.as_deref()
    }

    pub fn row_scales(&self) -> Option<&[E; ROW_SCALE_VALUES]> {
        self.head_norms.as_ref()?.joined.as_ref()?.row_scales.as_ref()
    }

    pub fn loss_numerators(&self) -> Option<&[u8]> {
        self.head_norms.as_ref()?.joined.as_ref()?.loss_numerators.as_deref()
    }

    pub fn up_values(&self) -> Option<&[E; super::f8_contract::N_LAYERS]> {
        self.head_norms.as_ref()?.joined.as_ref()?.up_values.as_ref()
    }

    pub fn dgrad(&self) -> Option<&super::b3_dgrad::B3DgradPayload> {
        self.head_norms.as_ref()?.joined.as_ref()?.dgrad.as_ref()
    }

    pub fn forward_operands(&self) -> Option<&super::b3_forward_operands::ForwardOperandPayload> {
        self.head_norms.as_ref()?.joined.as_ref()?.forward_operands.as_ref()
    }

    pub fn normed_operands(&self) -> Option<&[[E; 2]; super::f8_contract::N_LAYERS]> {
        self.head_norms.as_ref()?.joined.as_ref()?.normed_operands.as_ref()
    }

    pub fn b2_silu_prime(&self) -> Option<&[E; super::f8_contract::N_LAYERS]> {
        self.head_norms.as_ref()?.joined.as_ref()?.b2_silu_prime.as_ref()
    }

    pub fn gnf_a17(&self) -> Option<&[u8]> {
        self.head_norms.as_ref()?.joined.as_ref()?.gnf_a17.as_deref()
    }

    pub fn masked_row(&self) -> bool {
        self.forward_operands().is_some_and(|op| op.legacy_frac.is_none())
    }

    pub fn x0_frac(&self) -> Option<&[u8]> {
        self.head_norms.as_ref()?.joined.as_ref()?.x0_frac.as_deref()
    }

    pub fn encode(&self) -> Result<Vec<u8>, zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::WireError;
        B3ScatterProof::decode(&self.scatter)?;
        let mut out = Vec::with_capacity(BRIDGE_BASE_BYTES);
        out.extend_from_slice(BRIDGE_MAGIC);
        out.extend(crate::fasr_next::fs::ext_bytes(&self.floors));
        out.extend(crate::fasr_next::fs::ext_bytes(&self.h6_values));
        out.extend_from_slice(&self.scatter);
        if let Some(head) = &self.head_norms {
            if !(1..=MAX_HN1_MESSAGE).contains(&head.hn1.len()) ||
                !(1..=MAX_HN2_MESSAGE).contains(&head.hn2.len()) {
                return Err(zkml_verifier::wire::WireError::BadLength);
            }
            let kind = if let Some(joined) = &head.joined {
                if self.masked_row() && joined.x0_frac.is_none() {
                    return Err(WireError::BadFraming);
                }
                let operand_flags = (joined.dgrad.is_some(), joined.forward_operands.is_some(), joined.normed_operands.is_some());
                match (joined.attention_numerators.is_some(), joined.a17_scales.is_some(), joined.row_scales.is_some(), joined.loss_numerators.is_some(), joined.up_values.is_some()) {
                    (true, true, true, true, true) if operand_flags == (true, true, true) => {
                        match (joined.b2_silu_prime.is_some(), joined.gnf_a17.is_some(), joined.x0_frac.is_some()) {
                            (true, true, true) if self.masked_row() => MASKED_ROW_HEAD_MAGIC,
                            (true, true, true) => X0_FRAC_HEAD_MAGIC,
                            (true, true, false) => GNF_A17_HEAD_MAGIC,
                            (true, false, false) => B2_SILU_HEAD_MAGIC,
                            (false, false, false) => OPERANDS_HEAD_MAGIC,
                            _ => return Err(WireError::BadFraming),
                        }
                    }
                    (true, true, true, true, true) if operand_flags == (false, false, false) && joined.b2_silu_prime.is_none() && joined.gnf_a17.is_none() && joined.x0_frac.is_none() => EXTENDED_HEAD_MAGIC,
                    (false, false, false, false, false) if operand_flags == (false, false, false) && joined.b2_silu_prime.is_none() && joined.gnf_a17.is_none() && joined.x0_frac.is_none() => JOINED_HEAD_MAGIC,
                    _ => return Err(zkml_verifier::wire::WireError::BadFraming),
                }
            } else {
                HN1_MAGIC
            };
            out.extend_from_slice(kind);
            out.extend_from_slice(&(head.hn1.len() as u32).to_le_bytes());
            out.extend_from_slice(&head.hn1);
            out.extend_from_slice(&head.hn2);
            if let Some(joined) = &head.joined {
                out.extend(crate::fasr_next::fs::ext_bytes(&joined.head_tail));
                out.extend(crate::fasr_next::fs::ext_bytes(&[joined.ce_denom]));
                out.extend(crate::fasr_next::fs::ext_bytes(&joined.interlayer));
                if let Some(attention) = &joined.attention_numerators {
                    out.extend(crate::fasr_next::fs::ext_bytes(attention));
                }
                if let Some(scales) = &joined.a17_scales {
                    if !(1..=MAX_A17_BYTES).contains(&scales.len()) {
                        return Err(zkml_verifier::wire::WireError::BadLength);
                    }
                    out.extend(crate::fasr_next::fs::ext_bytes(joined.row_scales.as_ref().expect("validated row scales")));
                    out.extend(crate::fasr_next::fs::ext_bytes(joined.up_values.as_ref().expect("validated MLP Up")));
                    out.extend_from_slice(scales);
                    out.extend_from_slice(&(scales.len() as u32).to_le_bytes());
                }
                if let Some(loss) = &joined.loss_numerators {
                    if !(1..=MAX_LOSS_BYTES).contains(&loss.len()) {
                        return Err(zkml_verifier::wire::WireError::BadLength);
                    }
                    out.extend_from_slice(loss);
                    out.extend_from_slice(&(loss.len() as u32).to_le_bytes());
                }
                if let (Some(dgrad), Some(forward), Some(normed)) = (
                    joined.dgrad.as_ref(), joined.forward_operands.as_ref(), joined.normed_operands.as_ref(),
                ) {
                    let encoded = dgrad.encode()?;
                    if !(1..=MAX_DGRAD_BYTES).contains(&encoded.len()) {
                        return Err(zkml_verifier::wire::WireError::BadLength);
                    }
                    out.extend(forward.encode()?);
                    for layer in normed {
                        out.extend(crate::fasr_next::fs::ext_bytes(layer));
                    }
                    out.extend_from_slice(&encoded);
                    out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                }
                if let Some(values) = &joined.b2_silu_prime {
                    out.extend(crate::fasr_next::fs::ext_bytes(values));
                }
                if let Some(proof) = &joined.gnf_a17 {
                    if !(1..=MAX_GNF_A17_BYTES).contains(&proof.len()) {
                        return Err(WireError::BadLength);
                    }
                    out.extend_from_slice(proof);
                    out.extend_from_slice(&(proof.len() as u32).to_le_bytes());
                }
                if let Some(proof) = &joined.x0_frac {
                    if !(1..=MAX_X0_FRAC_BYTES).contains(&proof.len()) {
                        return Err(WireError::BadLength);
                    }
                    out.extend_from_slice(proof);
                    out.extend_from_slice(&(proof.len() as u32).to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, zkml_verifier::wire::WireError> {
        use zkml_verifier::wire::WireError;
        let start = BRIDGE_MAGIC.len();
        let stop = start + (FLOOR_BLOCKS + H6_TIES) * FIELD_BYTES;
        if !(BRIDGE_BASE_BYTES..=MAX_BRIDGE_BYTES).contains(&bytes.len()) {
            return Err(WireError::BadLength);
        }
        if &bytes[..start] != BRIDGE_MAGIC {
            return Err(WireError::BadFraming);
        }
        let mut floors = [E::zero(); FLOOR_BLOCKS];
        let mut h6_values = [E::zero(); H6_TIES];
        for (word, field) in floors.iter_mut().chain(&mut h6_values).zip(bytes[start..stop].chunks_exact(FIELD_BYTES)) {
            *word = E::read_le(field).ok_or(WireError::NonCanonical)?;
        }
        let scatter = &bytes[stop..BRIDGE_BASE_BYTES];
        B3ScatterProof::decode(scatter)?;
        let head_norms = if bytes.len() == BRIDGE_BASE_BYTES {
            None
        } else {
            let extension = &bytes[BRIDGE_BASE_BYTES..];
            let masked_row = extension.starts_with(MASKED_ROW_HEAD_MAGIC);
            let has_x0_frac = masked_row || extension.starts_with(X0_FRAC_HEAD_MAGIC);
            let has_gnf_a17 = has_x0_frac || extension.starts_with(GNF_A17_HEAD_MAGIC);
            let has_b2_silu = has_gnf_a17 || extension.starts_with(B2_SILU_HEAD_MAGIC);
            let has_operands = has_b2_silu || extension.starts_with(OPERANDS_HEAD_MAGIC);
            let (extension, x0_frac) = if has_x0_frac {
                let (body, proof) = split_trailer(extension, MAX_X0_FRAC_BYTES)?;
                (body, Some(proof.to_vec()))
            } else {
                (extension, None)
            };
            let (extension, gnf_a17) = if has_gnf_a17 {
                let (body, proof) = split_trailer(extension, MAX_GNF_A17_BYTES)?;
                (body, Some(proof.to_vec()))
            } else {
                (extension, None)
            };
            let (extension, b2_silu_prime) = if has_b2_silu {
                let start = extension.len().checked_sub(B2_SILU_BYTES)
                    .filter(|&start| start >= B2_SILU_HEAD_MAGIC.len())
                    .ok_or(WireError::BadLength)?;
                let (body, tail) = extension.split_at(start);
                let mut values = [E::zero(); super::f8_contract::N_LAYERS];
                for (value, word) in values.iter_mut().zip(tail.chunks_exact(FIELD_BYTES)) {
                    *value = E::read_le(word).ok_or(WireError::NonCanonical)?;
                }
                (body, Some(values))
            } else {
                (extension, None)
            };
            let (extension, dgrad, forward_operands, normed_operands) = if has_operands {
                let (body, dgrad) = split_trailer(extension, MAX_DGRAD_BYTES)?;
                let forward_bytes = if masked_row {
                    super::b3_forward_operands::BOUND_WIRE_BYTES
                } else {
                    super::b3_forward_operands::WIRE_BYTES
                };
                let tail_bytes = forward_bytes + NORMED_BYTES;
                let pos = body.len().checked_sub(tail_bytes).ok_or(WireError::BadLength)?;
                let (body, tail) = body.split_at(pos);
                let (forward, normed) = tail.split_at(forward_bytes);
                let mut normed_values = [[E::zero(); 2]; super::f8_contract::N_LAYERS];
                for (out, word) in normed_values.iter_mut().flatten().zip(normed.chunks_exact(FIELD_BYTES)) {
                    *out = E::read_le(word).ok_or(WireError::NonCanonical)?;
                }
                (body, Some(super::b3_dgrad::B3DgradPayload::decode(dgrad)?),
                    Some(super::b3_forward_operands::ForwardOperandPayload::decode(forward)?), Some(normed_values))
            } else {
                (extension, None, None, None)
            };
            let extended = has_operands || extension.starts_with(EXTENDED_HEAD_MAGIC);
            let (extension, loss_numerators) = if extended {
                let (body, loss) = split_trailer(extension, MAX_LOSS_BYTES)?;
                (body, Some(loss.to_vec()))
            } else {
                (extension, None)
            };
            let (extension, a17_scales) = if extended {
                let (body, scales) = split_trailer(extension, MAX_A17_BYTES)?;
                (body, Some(scales.to_vec()))
            } else {
                (extension, None)
            };
            let joined = extension.strip_prefix(EXTENDED_HEAD_MAGIC)
                .or_else(|| extension.strip_prefix(OPERANDS_HEAD_MAGIC))
                .or_else(|| extension.strip_prefix(B2_SILU_HEAD_MAGIC))
                .or_else(|| extension.strip_prefix(GNF_A17_HEAD_MAGIC))
                .or_else(|| extension.strip_prefix(X0_FRAC_HEAD_MAGIC))
                .or_else(|| extension.strip_prefix(MASKED_ROW_HEAD_MAGIC))
                .or_else(|| extension.strip_prefix(JOINED_HEAD_MAGIC));
            let (message, joined) = if let Some(message) = joined {
                let attention_bytes = if extended { ATTENTION_NUMERATOR_BYTES } else { 0 };
                let row_scale_bytes = if extended { ROW_SCALE_BYTES } else { 0 };
                let up_bytes = if extended { MLP_UP_BYTES } else { 0 };
                let tail_bytes = JOINED_BACKWARD_BYTES + attention_bytes + row_scale_bytes + up_bytes;
                let end = message.len().checked_sub(tail_bytes).ok_or(WireError::BadLength)?;
                let (body, tail) = message.split_at(end);
                let (joined_fields, fields) = tail.split_at(JOINED_BACKWARD_BYTES);
                let (attention_fields, fields) = fields.split_at(attention_bytes);
                let (row_scale_fields, up_fields) = fields.split_at(row_scale_bytes);
                let mut words = [E::zero(); 3];
                let mut interlayer = [E::zero(); INTERLAYER_VALUES];
                for (word, field) in words.iter_mut().chain(&mut interlayer).zip(joined_fields.chunks_exact(FIELD_BYTES)) {
                    *word = E::read_le(field).ok_or(WireError::NonCanonical)?;
                }
                let attention_numerators = if extended {
                    let mut values = [E::zero(); NUMERATOR_HEADS];
                    for (word, field) in values.iter_mut().zip(attention_fields.chunks_exact(FIELD_BYTES)) {
                        *word = E::read_le(field).ok_or(WireError::NonCanonical)?;
                    }
                    Some(values)
                } else {
                    None
                };
                let [integer, exponent, ce_denom] = words;
                let row_scales = if extended {
                    let mut values = [E::zero(); ROW_SCALE_VALUES];
                    for (word, field) in values.iter_mut().zip(row_scale_fields.chunks_exact(FIELD_BYTES)) {
                        *word = E::read_le(field).ok_or(WireError::NonCanonical)?;
                    }
                    Some(values)
                } else {
                    None
                };
                let up_values = if extended {
                    let mut values = [E::zero(); super::f8_contract::N_LAYERS];
                    for (word, field) in values.iter_mut().zip(up_fields.chunks_exact(FIELD_BYTES)) {
                        *word = E::read_le(field).ok_or(WireError::NonCanonical)?;
                    }
                    Some(values)
                } else {
                    None
                };
                (body, Some(JoinedBackwardMessages {
                    head_tail: [integer, exponent], ce_denom, interlayer, attention_numerators, a17_scales, row_scales, loss_numerators, up_values,
                    dgrad, forward_operands, normed_operands, b2_silu_prime, gnf_a17, x0_frac,
                }))
            } else {
                (extension.strip_prefix(HN1_MAGIC).ok_or(WireError::BadFraming)?, None)
            };
            let len = u32::from_le_bytes(message.get(..4).ok_or(WireError::BadLength)?.try_into()
                .map_err(|_| WireError::BadLength)?) as usize;
            let (hn1, hn2) = message[4..].split_at_checked(len).ok_or(WireError::BadLength)?;
            if !(1..=MAX_HN1_MESSAGE).contains(&hn1.len()) || !(1..=MAX_HN2_MESSAGE).contains(&hn2.len()) {
                return Err(WireError::BadLength);
            }
            Some(HeadNormMessages { hn1: hn1.to_vec(), hn2: hn2.to_vec(), joined })
        };
        Ok(Self { floors, h6_values, scatter: scatter.to_vec(), head_norms })
    }
}

fn split_trailer(bytes: &[u8], max: usize) -> Result<(&[u8], &[u8]), zkml_verifier::wire::WireError> {
    use zkml_verifier::wire::WireError;
    let stop = bytes.len().checked_sub(4).ok_or(WireError::BadLength)?;
    let n = u32::from_le_bytes(bytes[stop..].try_into().map_err(|_| WireError::BadLength)?) as usize;
    if !(1..=max).contains(&n) {
        return Err(WireError::BadLength);
    }
    let end = stop.checked_sub(n).filter(|&end| end >= HN1_MAGIC.len()).ok_or(WireError::BadLength)?;
    Ok((&bytes[..end], &bytes[end..stop]))
}

pub fn floor_block(scope: Option<u32>) -> Result<usize, Refused> {
    match scope {
        Some(l) if l < FLOOR_HEAD as u32 => Ok(l as usize),
        None => Ok(FLOOR_HEAD),
        _ => Err(Refused { site: V4Site::Shape, why: format!("{NAME}: invalid floor producer") }),
    }
}

pub fn floor_br14_offset(block: usize) -> Result<u64, Refused> {
    if block >= FLOOR_BLOCKS {
        return Err(Refused { site: V4Site::Shape, why: format!("{NAME}: invalid floor block {block}") });
    }
    Ok(FLOOR_BR14_BASE + block as u64 * FLOOR_BLOCK_CELLS)
}

pub fn floor_br14_home(block: usize) -> Result<u64, Refused> {
    floor_br14_offset(block)?;
    Ok(FLOOR_BR14_HOMES + 4 * block as u64)
}

fn producer_chain(
    label: &'static [u8],
    context: &[u8; 32],
    root: &[u8; 32],
    block: usize,
    producer_roots: &[[u8; 32]],
) -> Result<Blake3Chain, Refused> {
    if producer_roots.len() != if block == FLOOR_HEAD { 2 } else { 3 } {
        return Err(Refused { site: V4Site::Shape, why: format!("{NAME}: invalid producer root schedule") });
    }
    let mut chain = Blake3Chain::new(label, MODE_H1K3E, FIELD_GF3, context);
    chain.absorb(Tag::new(b"gradient/br14"), root);
    chain.absorb(Tag::new(b"gradient/block"), &(block as u32).to_le_bytes());
    for root in producer_roots {
        chain.absorb(Tag::new(b"gradient/producer"), root);
    }
    Ok(chain)
}

fn masked_point(chain: &mut Blake3Chain, n: usize) -> Result<(Vec<E>, E), Refused> {
    let point = challenges(chain, Tag::new(b"gradient/point"), n);
    let lambda = E::challenge(chain, Tag::new(b"gradient/mask-coefficient"));
    if lambda.is_zero() {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME}: zero mask coefficient") });
    }
    Ok((point, lambda))
}

/// Each side opens the same masked evaluation. The homes are fixed before
/// the independent lambda, so differing source or mask polynomials cannot
/// cancel at the verifier's point except with the binding error.
pub fn floor_point(
    context: &[u8; 32], root: &[u8; 32], block: usize, producer_roots: &[[u8; 32]],
) -> Result<(Vec<E>, E), Refused> {
    floor_br14_offset(block)?;
    let mut chain = producer_chain(b"tv/b3/floor-br14-v1", context, root, block, producer_roots)?;
    masked_point(&mut chain, FLOOR_BLOCK_LOG as usize)
}

pub fn floor_end_claim(block: usize, point: &[E], lambda: E, value: E) -> Result<LinClaim<E>, Refused> {
    bridge_claim(floor_br14_offset(block)?, FLOOR_BLOCK_LOG, floor_br14_home(block)?, point, lambda, value)
}

/// BR14 scatter storage is [channel, vocabulary]. The low coordinates
/// select a token ID, and the high coordinates select its channel.
pub fn scatter_chain(
    context: &[u8; 32], root: &[u8; 32], producer_roots: &[[u8; 32]; 2],
) -> Result<(Blake3Chain, Vec<E>, E), Refused> {
    let mut chain = producer_chain(b"tv/b3/scatter-br14-v1", context, root, FLOOR_HEAD, producer_roots)?;
    let (point, lambda) = masked_point(&mut chain, SCATTER_VOCAB_LOG + SCATTER_CHANNEL_LOG)?;
    Ok((chain, point, lambda))
}

pub fn scatter_end_claim(point: &[E], lambda: E, value: E) -> Result<LinClaim<E>, Refused> {
    let (offset, log) = br14_b3_scatter_offset()?;
    bridge_claim(offset, log, SCATTER_BR14_HOME, point, lambda, value)
}

fn bridge_claim(
    offset: u64, log_size: u32, home: u64, point: &[E], lambda: E, value: E,
) -> Result<LinClaim<E>, Refused> {
    if point.len() != log_size as usize || lambda.is_zero() {
        return Err(Refused { site: V4Site::Shape, why: format!("{NAME}: invalid opening point or mask weight") });
    }
    let data = LinTerm { oracle: ORACLE_BR14, offset, log_size, point: point.to_vec(), coef: E::one() };
    let pad = home_term(ORACLE_BR14, home, lambda)?;
    Ok(LinClaim { terms: vec![data, pad], value }.canonical())
}
